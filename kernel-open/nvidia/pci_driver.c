// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/limits.h>
#include <linux/list.h>
#include <linux/pm.h>
#include <linux/pm_runtime.h>
#include <linux/power_supply.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/suspend.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "dma_adapter.h"
#include "dmabuf_p2p.h"
#include "pci_adapter.h"
#include "pci_driver.h"
#include "entry_gate.h"
#include "platform_driver.h"
#include "sriov_reveal.h"
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "hwmon_adapter.h"
#include "acpi_power_adapter.h"
#include "uvm_node.h"
extern bool nv_rs_pci_admitted(u8 class, u32 subclass, u16 vendor, u16 device,
                               u16 subvendor, u16 subdevice, bool named);
extern int nv_rs_gpu_pm_suspend_begin(void *storage, u32 action,
                                      bool runtime_was_active, u32 *out_gpu_id);
extern void nv_rs_gpu_pm_suspend_rollback(void *storage);
extern int nv_rs_gpu_pm_resume_begin(void *storage, u32 *out_flags,
                                     u32 *out_gpu_id);
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern void nv_rs_gpu_pm_resume_fail(void *storage);
extern bool nv_rs_gpu_pm_is_suspended(const void *storage);
extern bool nv_rs_gpu_pm_is_runtime_suspended(const void *storage);
extern bool nv_rs_gpu_pm_has_resume_failed(const void *storage);
extern bool nv_rs_gpu_is_diagnostic_only(const void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active,
                                        const bool *worker_parked);
extern int nv_rs_gpu_pm_runtime_resume_begin(void *storage, u32 *out_flags);
extern void nv_rs_gpu_pm_runtime_resume_finish(void *storage);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern bool nv_rs_ga10x_gsp_alive(u32 gpu_id);
extern bool nv_rs_ga10x_sleep_quiesce(u32 gpu_id);
extern bool nv_rs_ga10x_sleep_supported(u32 gpu_id);
extern bool nv_rs_ga10x_sleep_end(u32 gpu_id);
extern void nv_rs_ga10x_sleep_reserve(u32 gpu_id, bool reserve);
extern int nv_rs_ga10x_sleep_save(u32 gpu_id, bool hibernate);
extern int nv_rs_ga10x_sleep_restore(u32 gpu_id, bool powered);
extern void nv_rs_ga10x_sleep_discard(u32 gpu_id);
extern bool nv_rs_ga10x_asleep(u32 gpu_id);
extern int nv_rs_gpu_pm_suspend_cleanup(u32 gpu_id, bool removing);
extern void nv_rs_gpu_pm_mark_suspend_teardown_skipped(u32 gpu_id);
extern void nv_rs_gpu_pm_forget_heap_zero(u32 gpu_id);
extern u32 nv_rs_gpu_pm_quarantine_state(u32 gpu_id);
extern int nv_rs_gpu_pm_retry_retained_cleanup(u32 gpu_id);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);
extern bool nv_rs_modeset_dma_note_gpu_quiescence(u32 gpu_id, bool quiesced);

#define NV_RS_PM_ACTION_HIBERNATE 0u
#define NV_RS_PM_ACTION_STANDBY   1u
#define NV_RS_PM_RESUME_RESTART_RUNTIME (1u << 1)
#define NV_RS_PM_RESUME_FROM_SYSTEM     (1u << 2)
#define NV_RS_PM_QUARANTINE_NONE             0u
#define NV_RS_PM_QUARANTINE_PERMANENT        2u
#define NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS 3u
#ifdef NV_RS_PCI_TEST_EDU
static char *pci_target = "";
#else
static char *pci_target = "*";
#endif
module_param(pci_target, charp, 0400);
MODULE_PARM_DESC(pci_target, "Explicit BDF (or comma-separated BDF list, or * [default]) for ownership/bring-up; empty acquires no GPUs");
/* stock divergence SD-83: opt-in, and only while no client has the GPU open. */
static bool rtd3_enable = false;
module_param(rtd3_enable, bool, 0444);
MODULE_PARM_DESC(rtd3_enable, "Opt-in runtime PM (RTD3 / D3cold) autosuspend for mobile dGPUs (default: 0)");
static unsigned int rtd3_delay_ms = 500;
module_param(rtd3_delay_ms, uint, 0444);
MODULE_PARM_DESC(rtd3_delay_ms, "RTD3 autosuspend idle delay in ms when rtd3_enable=1 (default: 500)");

/* stock divergence SD-170 */
static int s2idle_keep_gpu;
module_param(s2idle_keep_gpu, int, 0644);
MODULE_PARM_DESC(s2idle_keep_gpu, "Leave the GPU powered during suspend-to-idle, so the programs on it survive: 1 = on AC power if a CUDA program uses it, 2 = whatever uses it, and refuse S3 (default: 0)");
/* stock divergence SD-190 */
static bool sleep_save_vram = false;
module_param(sleep_save_vram, bool, 0644);
MODULE_PARM_DESC(sleep_save_vram, "Save the video memory and the GSP-RM state of a GPU that a CUDA program uses to system memory during suspend and hibernation, so the program survives (GB20x, 580; experimental; default: 0)");

static inline bool nv_rs_rtd3_active(void)
{
    return rtd3_enable && rtd3_delay_ms <= (unsigned int)INT_MAX;
}

static u32 nv_rs_pdev_gpu_id(struct pci_dev *pdev)
{
    if (!pdev || !pdev->bus)
        return 0;
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

static bool nv_rs_pci_target_matches(const char *target, const char *bdf)
{
    size_t bdf_len;
    const char *p;

    if (!target || !target[0] || !bdf)
        return false;
    if (target[0] == '*' && target[1] == '\0')
        return true;
    bdf_len = strlen(bdf);
    p = target;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);
        if (tok_len == bdf_len && strncmp(p, bdf, bdf_len) == 0)
            return true;
        if (!comma)
            break;
        p = comma + 1;
    }
    return false;
}
/* Register reads for the RM API device node: the locked BAR0 read of the PCI lease. The
 * node only reads (rmapi_node.h); the lease reference taken at probe is dropped by it. */
static int nv_rs_pci_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(cookie, offset, value);
}
static void nv_rs_pci_rmapi_release(void *cookie)
{
    nv_rs_pci_put(cookie);
}
#ifdef CONFIG_PCI_IOV
static struct pci_driver nv_rs_driver;
static struct workqueue_struct *nv_rs_sriov_wq;
static DEFINE_MUTEX(nv_rs_sriov_guard_lock);
static LIST_HEAD(nv_rs_sriov_disabling_list);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_sriov_drain_wq);

struct nv_rs_sriov_disable_work {
    struct delayed_work dwork;
    struct list_head node;
    struct pci_dev *pdev;
};

static bool nv_rs_sriov_disabling_empty(void)
{
    bool empty;

    mutex_lock(&nv_rs_sriov_guard_lock);
    empty = list_empty(&nv_rs_sriov_disabling_list);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return empty;
}

static void nv_rs_sriov_drain_and_destroy_wq(void)
{
    if (!nv_rs_sriov_wq)
        return;
    /* Wait for all tracked deferred VF teardowns (including any armed 10 ms
     * delayed_work retry timers) to complete and unlink themselves before
     * calling destroy_workqueue(), since destroy_workqueue() on Linux 6.6
     * does not drain timer-pending delayed work. */
    wait_event(nv_rs_sriov_drain_wq, nv_rs_sriov_disabling_empty());
    destroy_workqueue(nv_rs_sriov_wq);
    nv_rs_sriov_wq = NULL;
}

static bool nv_rs_sriov_teardown_pending(const struct pci_dev *pdev)
{
    struct nv_rs_sriov_disable_work *dw;
    bool pending = false;

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_for_each_entry(dw, &nv_rs_sriov_disabling_list, node) {
        if (dw->pdev == pdev) {
            pending = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return pending;
}
#endif

static int nv_rs_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct nv_rs_gpu_owner *owner;
    struct nv_rs_pci *lease;
    struct nv_rs_probe_info info;
    int error;
    (void)id;
    if (!nv_rs_pci_target_matches(pci_target, pci_name(pdev))) return -ENODEV;
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_teardown_pending(pdev)) {
        dev_info(&pdev->dev,
                 "deferring PF probe while prior deferred SR-IOV teardown is in progress\n");
        return -EBUSY;
    }
#endif
    if (!nv_rs_pci_admitted((pdev->class >> 16) & 0xff,
            (pdev->class >> 8) & 0xff, pdev->vendor, pdev->device,
            pdev->subsystem_vendor, pdev->subsystem_device,
            strcmp(pci_target, "*") != 0)) {
        dev_info(&pdev->dev,
                 "nvdriver: pci_admitted rejected class=0x%02x subclass=0x%02x vendor=0x%04x device=0x%04x subsys=0x%04x:0x%04x\n",
                 (pdev->class >> 16) & 0xff, (pdev->class >> 8) & 0xff,
                 pdev->vendor, pdev->device,
                 pdev->subsystem_vendor, pdev->subsystem_device);
        return -ENODEV;
    }
    /* Stock 580.178.04 nv_pci_probe ignores VFs unless built as a vGPU host. A VF shares
     * its PF's bus, and often its slot: the GPU ID, which leaves out the function. */
    if (pdev->is_virtfn) {
        dev_info(&pdev->dev, "nvdriver: ignoring probe of SR-IOV virtual function\n");
        return -ENODEV;
    }
    error = nv_rs_pci_open(pdev, &lease);
    if (error) return error;
    nv_rs_sriov_maybe_unhide_msix(pdev);
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_is_armed() && nv_rs_sriov_is_target_dev(pdev) && !pdev->is_physfn) {
        dev_warn(&pdev->dev,
                 "sriov_reveal: SR-IOV is uninitialized on this device (is_physfn=0); "
                 "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
    }
#endif
    error = nv_rs_pci_read32(lease, 0, &info.boot0);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 4, &info.boot1);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 0xa00, &info.boot42);
    if (error) goto fail_lease;
    if (info.boot0 == U32_MAX || info.boot42 == U32_MAX ||
        (info.boot0 >> 20) == 0xbadU || (info.boot42 >> 20) == 0xbadU) {
        error = -ENODEV; goto fail_lease;
    }
    info.vendor = pdev->vendor; info.device = pdev->device;
    info.subvendor = pdev->subsystem_vendor; info.subdevice = pdev->subsystem_device;
    error = nv_rs_gpu_owner_create(lease, &info, &owner);
    if (error) goto fail_lease;
    if (nv_rs_acpi_power_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register ACPI power notifier\n");
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        nv_rs_acpi_power_unregister(pdev);
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
    pci_set_drvdata(pdev, owner);
#ifdef CONFIG_PM_SLEEP
    /* Honor nv_rs_pmops_prepare()'s return value in pci_pm_prepare() so a
     * failed system resume can disable direct_complete while cleanly
     * runtime-suspended GPUs still preserve direct_complete. */
    dev_pm_set_driver_flags(&pdev->dev, DPM_FLAG_SMART_PREPARE);
#endif
    /* RM API inventory (NV_ESC_CARD_INFO, probed ids). Failure only hides the GPU there. */
    error = nv_rs_rmapi_node_gpu_add_owned(pdev, info.boot0, owner);
    if (error < 0)
        dev_warn(&pdev->dev, "not listed on the RM API control node (%d)\n", error);
    else {
        if (nv_rs_pci_get(lease) &&
            nv_rs_rmapi_node_gpu_reader(pdev, nv_rs_pci_rmapi_read32, nv_rs_pci_rmapi_release, lease))
            nv_rs_pci_put(lease);
        nv_rs_rmapi_node_gpu_runtime(pdev, owner);
    }
    if (nv_rs_hwmon_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register /sys/class/hwmon sensor node\n");
    dev_info(&pdev->dev,
             nv_rs_runtime_engines()
                 ? "Rust PCI/DMA preparation complete; runtime engines armed for first open\n"
                 : "Rust PCI/DMA preparation complete; runtime_engines=0 (engine initialization and CUDA disabled)\n");
#ifdef CONFIG_PM
    /* Without rtd3_enable runtime PM stays off: probe keeps local_pci_probe's usage reference and
     * never allows runtime PM. A runtime suspend forgets the client heap zero, so RTD3 re-zeroes
     * the whole heap (~95 GiB on GB202) per resume. */
    if (nv_rs_rtd3_active()) {
        nv_rs_rmapi_set_rtd3_enabled(nv_rs_pdev_gpu_id(pdev), true);
        pm_runtime_set_autosuspend_delay(&pdev->dev, (int)rtd3_delay_ms);
        pm_runtime_use_autosuspend(&pdev->dev);
        pm_runtime_mark_last_busy(&pdev->dev);
        pm_runtime_allow(&pdev->dev);
        pm_runtime_put_autosuspend(&pdev->dev);
        dev_info(&pdev->dev, "RTD3 runtime PM armed (autosuspend=%u ms, d3cold_allowed=%u)\n",
                 rtd3_delay_ms, pdev->d3cold_allowed ? 1u : 0u);
    } else if (rtd3_enable) {
        dev_warn(&pdev->dev,
                 "invalid rtd3_delay_ms=%u (> INT_MAX); leaving RTD3 runtime PM disabled\n",
                 rtd3_delay_ms);
    }
#endif
    return 0;
fail_lease:
    nv_rs_pci_mark_removed(lease);
    nv_rs_pci_put(lease);
    return error;
}
#ifdef CONFIG_PCI_IOV
static void nv_rs_sriov_disable_work_fn(struct work_struct *work)
{
    struct nv_rs_sriov_disable_work *dw =
        container_of(to_delayed_work(work), struct nv_rs_sriov_disable_work, dwork);
    struct pci_dev *pdev = dw->pdev;
    bool should_disable;

    /* Acquire device_lock without blocking so we never stall the workqueue or
     * ABBA-deadlock with concurrent PF removal (pci_rescan_remove_lock ->
     * device_lock). If device_lock is busy (e.g., nv_rs_remove() is still
     * unwinding inside device_release_driver() after clearing pdev->driver),
     * requeue this work item and keep dw->node on nv_rs_sriov_disabling_list
     * until we acquire device_lock and decide whether disable is needed.
     * Never hold device_lock across pci_disable_sriov()/sriov_del_vfs(). */
    if (!device_trylock(&pdev->dev)) {
        queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, msecs_to_jiffies(10));
        return;
    }

    should_disable = !pdev->driver && pdev->is_physfn && pci_num_vf(pdev) > 0;
    device_unlock(&pdev->dev);

    if (should_disable) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "leaving %d assigned SR-IOV VF(s) enabled after PF unbind\n",
                     pci_num_vf(pdev));
        } else {
            pci_disable_sriov(pdev);
        }
    }

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_del(&dw->node);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    wake_up_all(&nv_rs_sriov_drain_wq);

    pci_dev_put(pdev);
    kfree(dw);
}
#endif

static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);

    /* A GPU unplugged during system sleep gets no resume callback: without this its closed gate would never open. */
    nv_rs_gate_open(&pdev->dev);
    if (!owner) return;
#ifdef CONFIG_PM
    if (nv_rs_rtd3_active()) {
        pm_runtime_get_sync(&pdev->dev);
        pm_runtime_forbid(&pdev->dev);
        pm_runtime_dont_use_autosuspend(&pdev->dev);
    }
#endif
#ifdef CONFIG_PCI_IOV
    if (pdev->is_physfn && pci_num_vf(pdev) > 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "removing PF with %d assigned VFs enabled; leaving assigned VFs intact\n",
                     pci_num_vf(pdev));
        } else if (nv_rs_sriov_wq) {
            /* Defer pci_disable_sriov() to nv_rs_sriov_wq while recording pdev on
             * nv_rs_sriov_disabling_list BEFORE returning so rebind cannot race
             * teardown and neither .remove() nor the worker holds device_lock
             * across pci_disable_sriov()/sriov_del_vfs(). */
            struct nv_rs_sriov_disable_work *dw = kzalloc(sizeof(*dw), GFP_KERNEL);
            if (dw) {
                INIT_DELAYED_WORK(&dw->dwork, nv_rs_sriov_disable_work_fn);
                INIT_LIST_HEAD(&dw->node);
                dw->pdev = pci_dev_get(pdev);
                mutex_lock(&nv_rs_sriov_guard_lock);
                list_add_tail(&dw->node, &nv_rs_sriov_disabling_list);
                queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, 0);
                mutex_unlock(&nv_rs_sriov_guard_lock);
            } else {
                dev_warn(&pdev->dev,
                         "failed to queue deferred SR-IOV disable for %d unassigned VFs; disable via sriov_numvfs=0 after rebind\n",
                         pci_num_vf(pdev));
            }
        }
    }
#endif
    /* No engines/IRQs are active during current preparation. Future runtime
     * must quiesce them before this final driver-reference handoff. */
    nv_rs_open_trace("remove-enter");
    nv_rs_acpi_power_unregister(pdev);
    nv_rs_hwmon_unregister(pdev);
    /* Block new diagnostic /dev/nvidia-rs-<bdf> opens and join any in-flight
     * diagnostic open before tearing down RMAPI/GA10x state so a diagnostic
     * open in BOOTING cannot publish ACTIVE via LeaveActive after ga10x::end. */
    nv_rs_gpu_owner_unregister_open(owner);
    /* Removed while it sleeps: drops what was saved, so that the teardown below finds the GPU. */
    if (nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev)))
        (void)nv_rs_ga10x_sleep_restore(nv_rs_pdev_gpu_id(pdev), false);
    nv_rs_ga10x_sleep_reserve(nv_rs_pdev_gpu_id(pdev), false);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
#ifdef CONFIG_PM
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        /* Wait for any in-flight runtime PM callback to return before canceling
         * deferred runtime-PM error recovery so it cannot be re-scheduled. */
        pm_runtime_barrier(&pdev->dev);
        if (lease) {
            nv_rs_pci_pm_runtime_err_stop(lease);
            nv_rs_pci_put(lease);
        }
    }
#endif
    /* Ensure any runtime worker and any remaining diagnostic GA10x or native
     * GSP-RM session are torn down under nv_rs_rmapi_node_lock BEFORE
     * nv_rs_gpu_owner_remove() retires PCI access. */
    {
        int stop_err = nv_rs_gpu_owner_runtime_stop(owner);
        u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
        int clean_err = nv_rs_gpu_pm_suspend_cleanup(gpu_id, true);
        if (stop_err)
            dev_warn(&pdev->dev,
                     "runtime worker teardown reported error during remove (%d)\n",
                     stop_err);
        if (clean_err)
            dev_warn(&pdev->dev,
                     "final GSP/GA10x teardown reported error during remove (%d)\n",
                     clean_err);
        /* A teardown that failed may have left the firmware able to keep writing through the
         * ctxdmas it still owns.  Parked display buffers of this GPU must then not be returned to
         * the allocator, including by the drain that runs when this module unloads. */
        (void)nv_rs_modeset_dma_note_gpu_quiescence(gpu_id, clean_err == 0);
    }
#ifndef NV_RS_PCI_TEST_EDU
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

        if (lease) {
            if (!nv_rs_rmapi_defer_pci_dma_unmap(lease))
                nv_rs_rmapi_unmap_pci_dma(lease);
            nv_rs_pci_put(lease);
        }
    }
#endif
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

        if (lease) {
            nv_rs_pci_pm_holds_retire_all(lease);
            nv_rs_pci_put(lease);
        }
    }
    nv_rs_gpu_owner_remove(owner);
    nv_rs_open_trace("remove-exit");
}

#ifdef CONFIG_PCI_IOV
static int nv_rs_sriov_configure(struct pci_dev *pdev, int num_vfs)
{
    int error;
    int max_vfs;

    if (num_vfs < 0)
        return -EINVAL;
    if (num_vfs == 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev, "cannot disable SR-IOV while VFs are assigned\n");
            return -EBUSY;
        }
        pci_disable_sriov(pdev);
        return 0;
    }

    if (!pdev->is_physfn) {
        dev_err(&pdev->dev,
                "SR-IOV is uninitialized on this device (is_physfn=0); "
                "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
        return -ENODEV;
    }

    max_vfs = nv_rs_sriov_effective_limit(pdev);
    if (max_vfs < 0) {
        dev_err(&pdev->dev,
                "failed to verify SR-IOV capability layout/InitialVFs (%d); refusing to enable VFs\n",
                max_vfs);
        return max_vfs;
    }
    if (max_vfs > 0 && num_vfs > max_vfs) {
        dev_err(&pdev->dev,
                "requested %d VFs exceeds effective SR-IOV limit %d (ARI=%d)\n",
                num_vfs, max_vfs,
                (pdev->bus && pci_ari_enabled(pdev->bus)) ? 1 : 0);
        return -ERANGE;
    }

    error = pci_enable_sriov(pdev, num_vfs);
    if (error)
        return error;
    return pci_num_vf(pdev);
}
#endif

#ifdef CONFIG_PM
static bool nv_rs_pm_runtime_can_retry(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner;
    void *gpu;

    if (!pdev)
        return false;
    if (nv_rs_gpu_pm_quarantine_state(nv_rs_pdev_gpu_id(pdev)) ==
        NV_RS_PM_QUARANTINE_PERMANENT)
        return false;
    owner = pci_get_drvdata(pdev);
    if (!owner)
        return false;
    gpu = nv_rs_gpu_owner_state(owner);
    return nv_rs_gpu_pm_is_runtime_suspended(gpu) ||
           nv_rs_gpu_pm_is_suspended(gpu);
}

static void nv_rs_pm_return_to_d3hot(struct pci_dev *pdev, bool disable_device)
{
    int pm_err;

    pci_clear_master(pdev);
    if (nv_rs_pci_save_state_master_disabled(pdev))
        dev_warn(&pdev->dev, "PM rollback could not save PCI state with Bus Master disabled\n");
    if (disable_device && pci_is_enabled(pdev))
        pci_disable_device(pdev);
    pm_err = pci_set_power_state(pdev, PCI_D3hot);
    if (pm_err || READ_ONCE(pdev->current_state) != PCI_D3hot) {
        dev_warn(&pdev->dev,
                 "PM rollback to D3hot did not complete (err=%d, state=%d); device left with bus mastering disabled\n",
                 pm_err, (int)READ_ONCE(pdev->current_state));
    }
}

static void nv_rs_pm_flush_runtime_err_recovery(struct nv_rs_gpu_owner *owner)
{
    struct nv_rs_pci *lease;

    if (!owner)
        return;
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease)
        return;
    nv_rs_pci_pm_runtime_err_flush(lease);
    nv_rs_pci_put(lease);
}

static void nv_rs_pm_schedule_runtime_err_recovery(struct nv_rs_gpu_owner *owner,
                                                   u32 gpu_id)
{
    struct nv_rs_pci *lease;

    if (!owner ||
        nv_rs_gpu_pm_quarantine_state(gpu_id) == NV_RS_PM_QUARANTINE_PERMANENT)
        return;
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease)
        return;
    nv_rs_pci_pm_runtime_err_schedule(lease, nv_rs_pm_runtime_can_retry);
    nv_rs_pci_put(lease);
}

static void nv_rs_pm_mark_runtime_suspended_for_retry(struct device *dev,
                                                      u32 gpu_id)
{
    int err;

    if (nv_rs_gpu_pm_quarantine_state(gpu_id) == NV_RS_PM_QUARANTINE_PERMANENT)
        return;

    /* System resume runs with runtime PM disabled by the PM core
     * (dpm_prepare / __device_suspend incremented disable_depth). Wrap with
     * pm_runtime_disable()/pm_runtime_enable() so this helper is also safe if
     * invoked outside dpm_resume(). Reconciling to RPM_SUSPENDED ensures a
     * device that was RPM_ACTIVE at system suspend invokes
     * nv_rs_pmops_runtime_resume() on the very next pm_runtime_resume_and_get()
     * with no async window, while preserving RPM_SUSPENDED (and clearing any
     * stale runtime_error) if the device was already runtime-suspended. */
    pm_runtime_disable(dev);
    err = pm_runtime_set_suspended(dev);
    pm_runtime_enable(dev);
    if (err) {
        dev_warn(dev,
                 "failed to reconcile runtime PM state to RPM_SUSPENDED after system resume failure (%d)\n",
                 err);
    }
}

static int nv_rs_pm_enter_d3hot(struct pci_dev *pdev, bool runtime)
{
    pci_power_t state;
    int error;

    pci_clear_master(pdev);
    error = nv_rs_pci_save_state_master_disabled(pdev);
    if (pci_is_enabled(pdev))
        pci_disable_device(pdev);
    if (error)
        return error;
    /* A runtime suspend leaves the power state to the PCI core, as stock's callback does: with the
     * configuration not marked saved, pci_pm_runtime_suspend() saves it, arms wake-up and enters
     * the state that the platform, the bridge and d3cold_allowed permit (D3cold or D3hot). */
    if (runtime) {
        pdev->state_saved = false;
        return 0;
    }
    error = pci_set_power_state(pdev, PCI_D3hot);
    if (error)
        return error;

    state = READ_ONCE(pdev->current_state);
    if (state != PCI_D3hot)
        dev_warn(&pdev->dev,
                 "PM suspend did not reach D3hot (state=%d); device left with bus mastering disabled\n",
                 (int)state);

    /* A device left in D0 is already quiesced. Resume still restores PCI
     * configuration and verifies the device before enabling Bus Master. */
    return state == PCI_D3hot || state == PCI_D0 ? 0 : -EIO;
}

static int nv_rs_pm_suspend_alive(struct pci_dev *pdev,
                                  struct nv_rs_gpu_owner *owner, u32 gpu_id,
                                  bool runtime)
{
    struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
    int stop_err, clean_err;

    stop_err = nv_rs_gpu_owner_runtime_stop(owner);
    clean_err = nv_rs_gpu_pm_suspend_cleanup(gpu_id, false);
    if (stop_err)
        dev_warn(&pdev->dev, "runtime worker teardown reported error during PM suspend (%d)\n",
                 stop_err);
    if (clean_err)
        dev_warn(&pdev->dev, "diagnostic session cleanup reported error during PM suspend (%d)\n",
                 clean_err);

    nv_rs_pci_advance_suspend_dma_gen(lease);
    nv_rs_pci_put(lease);
    return nv_rs_pm_enter_d3hot(pdev, runtime);
}

static int nv_rs_pm_suspend_lost(struct pci_dev *pdev,
                                 struct nv_rs_gpu_owner *owner, u32 gpu_id,
                                 bool runtime)
{
    struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

    dev_warn(&pdev->dev, "GPU appears lost during PM suspend; skipping engine teardown\n");
    nv_rs_pci_revoke_bus_master_for_suspend(lease);
    nv_rs_pci_put(lease);
    nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
    if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000))
        dev_warn(&pdev->dev, "runtime worker did not retire during lost-GPU PM suspend\n");
    return nv_rs_pm_enter_d3hot(pdev, runtime);
}

static int nv_rs_pm_do_resume(struct device *dev);

/* Faithful 580.178.04 S3/S4 & RTD3 power-management lifecycle matching
 * nvidia/nv.c (nv_pmops_*, nvidia_suspend/resume, nvidia_transition_dynamic_power)
 * and nv-kernel.o_binary (rm_power_management @ 0x6ee4bd0,
 * rm_transition_dynamic_power @ 0x6ee4ee0). */
static int nv_rs_pm_do_suspend(struct device *dev, u32 action)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id = 0;
    int decision, error;
    bool diagnostic_locked, lost;

    if (!owner)
        return 0;
    nv_rs_pm_flush_runtime_err_recovery(owner);
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_suspend_begin(gpu, action,
                                          nv_rs_gpu_owner_runtime_active(owner), &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0) {
        nv_rs_gpu_pm_forget_heap_zero(gpu_id);
        if (action == NV_RS_PM_ACTION_STANDBY && nv_rs_pci_save_state_master_disabled(pdev)) {
            nv_rs_pm_do_resume(dev);
            return -EIO;
        }
        return 0;
    }

    diagnostic_locked = nv_rs_gpu_owner_trylock_diagnostic_open(owner);
    if (!diagnostic_locked && nv_rs_gpu_pm_verify_alive(gpu) == 0) {
        nv_rs_gpu_pm_suspend_rollback(gpu);
        return -EBUSY;
    }

    nv_rs_modeset_notify_suspend(gpu_id);
    lost = !diagnostic_locked || nv_rs_gpu_pm_verify_alive(gpu) != 0;
    nv_rs_rmapi_revoke_runtime_userd(gpu_id, lost);
    error = lost ? nv_rs_pm_suspend_lost(pdev, owner, gpu_id, false)
                 : nv_rs_pm_suspend_alive(pdev, owner, gpu_id, false);

    if (error)
        nv_rs_pm_do_resume(dev);
    if (diagnostic_locked)
        nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return error ? -EIO : 0;
}

/* Keep Bus Master disabled through resume's BAR0 and quarantine checks.
 * Restore it through the PCI lease after clearing suspend DMA revocation. */
static int nv_rs_pm_power_on_and_verify(struct device *dev,
                                        struct pci_dev *pdev,
                                        struct nv_rs_gpu_owner *owner,
                                        void *gpu,
                                        u32 gpu_id,
                                        u32 quarantine_state,
                                        bool *out_was_revoked)
{
    struct nv_rs_pci *lease;
    bool was_revoked = false;
    int error;

    if (out_was_revoked)
        *out_was_revoked = false;

    if (quarantine_state == NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS) {
        nv_rs_pm_return_to_d3hot(pdev, false);
        return -EBUSY;
    }

    pci_set_power_state(pdev, PCI_D0);
    pci_restore_state(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d)\n", error);
        nv_rs_pm_return_to_d3hot(pdev, false);
        return -EIO;
    }
    pci_clear_master(pdev);
    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d)\n", error);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    if (nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
        dev_err(dev,
                "PM resume quarantine verification failed (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    lease = nv_rs_gpu_owner_pci_get(owner);
    if (!lease) {
        dev_err(dev,
                "PCI lease unavailable on PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, true);
        return -EIO;
    }
    if (nv_rs_pci_is_suspend_dma_revoked(lease)) {
        if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0) ||
            nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
            nv_rs_pci_put(lease);
            dev_err(dev,
                    "PM resume cannot clear suspend DMA revocation (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                    gpu_id);
            nv_rs_pm_return_to_d3hot(pdev, true);
            return -EIO;
        }
    }
    /* A diagnostic-only GPU keeps Bus Master off, so its DMA stays revoked too. */
    if (!nv_rs_gpu_is_diagnostic_only(gpu)) {
        was_revoked = nv_rs_pci_clear_suspend_dma_revoked(lease);
        error = nv_rs_pci_bus_master(lease, true);
        if (error) {
            if (was_revoked)
                nv_rs_pci_revoke_bus_master_for_suspend(lease);
            nv_rs_pci_put(lease);
            dev_err(dev,
                    "PM resume Bus Master restore via PCI lease failed (gpu_id=0x%08x, err=%d); leaving device in D3hot with bus mastering disabled\n",
                    gpu_id, error);
            nv_rs_pm_return_to_d3hot(pdev, true);
            return -EIO;
        }
    }
    nv_rs_pci_put(lease);
    if (out_was_revoked)
        *out_was_revoked = was_revoked;
    return 0;
}

static int nv_rs_pm_do_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id = 0;
    u32 quarantine_state;
    bool was_revoked = false;
    int decision, error;

    if (!owner)
        return 0;
    nv_rs_pm_flush_runtime_err_recovery(owner);
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_resume_begin(gpu, &flags, &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0)
        return 0;

    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, false);
        nv_rs_gpu_pm_resume_fail(gpu);
        dev_err(dev,
                "refusing PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        return -EIO;
    }
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        bool suspend_revoked = lease && nv_rs_pci_is_suspend_dma_revoked(lease);
        if (lease)
            nv_rs_pci_put(lease);
        if (suspend_revoked) {
            /* Never re-enable Bus Master or clear lost-device state while a
             * pre-suspend runtime worker that missed the suspend stop deadline
             * has not yet retired and been joined. */
            if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0)) {
                dev_warn(dev,
                         "pre-suspend runtime worker still active on PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                         gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_gpu_pm_resume_fail(gpu);
                nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
                return -EIO;
            }
            quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
            if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
                nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_gpu_pm_resume_fail(gpu);
                dev_err(dev,
                        "refusing PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                        gpu_id);
                return -EIO;
            }
        }
    }

    error = nv_rs_pm_power_on_and_verify(dev, pdev, owner, gpu, gpu_id,
                                         quarantine_state, &was_revoked);
    if (error) {
        /* Preserve suspended / pending-resume state (never clear PM flags) and
         * reconcile Linux runtime PM to RPM_SUSPENDED (when retryable) so either
         * a subsequent system resume or the very next runtime PM wakeup retries
         * power-on instead of returning AlreadyRunning / Noop while in D3hot. */
        nv_rs_gpu_pm_resume_fail(gpu);
        nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
        return -EIO;
    }

    nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
    if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        if (lease)
            nv_rs_pci_pm_resume_enter(lease);
        error = nv_rs_gpu_owner_runtime_start(owner);
        if (error && was_revoked && lease)
            nv_rs_pci_revoke_bus_master_for_suspend(lease);
        if (lease) {
            nv_rs_pci_pm_resume_leave(lease);
            nv_rs_pci_put(lease);
        }
        if (error) {
            dev_err(dev, "runtime engine bring-up failed on PM resume (%d)\n", error);
            nv_rs_pm_return_to_d3hot(pdev, true);
            nv_rs_gpu_pm_resume_fail(gpu);
            nv_rs_pm_mark_runtime_suspended_for_retry(dev, gpu_id);
            return -EIO;
        }
    }

    if (was_revoked)
        nv_rs_rmapi_engine_events_later();
    nv_rs_gpu_pm_resume_finish(gpu);
    /* Hardware is back in D0 and PmState is active; reconcile Linux runtime PM
     * to RPM_ACTIVE so a subsequent suspend does not direct_complete-skip a
     * running GPU if an earlier failed resume had marked it RPM_SUSPENDED. */
    pm_runtime_disable(dev);
    (void)pm_runtime_set_active(dev);
    pm_runtime_enable(dev);
    /* Notify modeset after GPU and runtime engines are restored (nv.c:4590). */
    nv_rs_modeset_notify_resume(gpu_id);
    return 0;
}

/* nv_rs_gate_timeouts() when the devices were prepared for the current sleep attempt. */
static unsigned int nv_rs_pm_gate_timeouts;

/* Initialised, and not powered down by this driver, also not with its state saved (sleep_save_vram): during a system
 * sleep, a GPU that stays on. */
static bool nv_rs_pm_running(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    return !nv_rs_gpu_pm_is_suspended(nv_rs_gpu_owner_state(owner)) && nv_rs_gpu_owner_runtime_active(owner) &&
           !nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev));
}

/* The GSP-RM that holds the programs' state is still the one that was booted, and the GPU answers. In this order: the
 * second test takes the operation mutex, which the runtime worker of a GPU without GSP-RM holds until it is stopped. */
static bool nv_rs_pm_session_alive(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    return nv_rs_ga10x_gsp_alive(nv_rs_pdev_gpu_id(pdev)) &&
           nv_rs_gpu_pm_verify_alive(nv_rs_gpu_owner_state(owner)) == 0;
}

static int nv_rs_pm_save_state(struct pci_dev *pdev)
{
    int error = pci_save_state(pdev);

    if (error)
        pdev->state_saved = false; /* set before the part that failed */
    return error;
}

/* The state a suspend in progress leads to; PM_SUSPEND_ON in a hibernation. */
static suspend_state_t nv_rs_pm_target(void)
{
#ifdef CONFIG_SUSPEND
    return pm_suspend_target_state;
#else
    return PM_SUSPEND_ON;
#endif
}

#ifdef CONFIG_PM_SLEEP
static int nv_rs_pmops_prepare(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;

    /* every device is prepared, one after another, before the first one suspends */
    nv_rs_pm_gate_timeouts = nv_rs_gate_timeouts();
    if (!owner)
        return 1;
    /* No device is suspended yet: a sleep that is refused here costs nothing. */
    if (READ_ONCE(s2idle_keep_gpu) == 2 && nv_rs_pm_target() > PM_SUSPEND_TO_IDLE && nv_rs_pm_running(pdev, owner) &&
        nv_rs_pm_session_alive(pdev, owner)) {
        dev_warn(dev, "s2idle_keep_gpu=2: only suspend-to-idle keeps the programs on this GPU; sleep refused\n");
        return -EBUSY;
    }
    /* The noirq phase saves the PCI state of a GPU that stays on, when other GPUs are torn down already. An error (no
     * buffer for it) is there from the start, so try it now. */
    if (READ_ONCE(s2idle_keep_gpu) && nv_rs_pm_running(pdev, owner)) {
        int error = nv_rs_pm_save_state(pdev);

        if (error)
            return error;
        pdev->state_saved = false;
    }
    gpu = nv_rs_gpu_owner_state(owner);
    /* With DPM_FLAG_SMART_PREPARE set at probe, returning 0 forces
     * pci_pm_prepare() to disable direct_complete so a GPU whose prior system
     * resume failed (and was marked RPM_SUSPENDED for runtime retry) still
     * executes suspend/resume callbacks on the next suspend-to-idle cycle.
     * Returning 1 lets pci_pm_prepare() fall through to pci_dev_keep_suspended()
     * so cleanly runtime-suspended GPUs preserve direct_complete. */
    if (nv_rs_gpu_pm_has_resume_failed(gpu) || nv_rs_gpu_pm_is_suspended(gpu))
        return 0;
    return 1;
}
#endif

/* Whether this suspend leaves the GPU running (s2idle_keep_gpu): suspend-to-idle does not cut its power, and a
 * teardown would end the programs that use it. */
static bool nv_rs_pm_stays_on(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    int keep = READ_ONCE(s2idle_keep_gpu);

    return keep && nv_rs_pm_target() == PM_SUSPEND_TO_IDLE && nv_rs_pm_running(pdev, owner) &&
           (keep == 2 ||
            (power_supply_is_system_supplied() > 0 && /* a desktop has no AC adapter device and counts as supplied */
             nv_rs_uvm_gpu_in_use(nv_rs_pdev_gpu_id(pdev)))) &&
           nv_rs_pm_session_alive(pdev, owner);
}

/* Not while video memory is exported to another device, which could use its addresses during the sleep: only the teardown
 * takes them back. */
static bool nv_rs_pm_can_save(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    return READ_ONCE(sleep_save_vram) && !nv_rs_dmabuf_any_live() && nv_rs_pm_running(pdev, owner) &&
           nv_rs_uvm_gpu_in_use(nv_rs_pdev_gpu_id(pdev)) &&
           nv_rs_pm_session_alive(pdev, owner) && nv_rs_ga10x_sleep_supported(nv_rs_pdev_gpu_id(pdev));
}

/* Saves the video memory and the GSP-RM state of a GPU that a program uses (sleep_save_vram). When this fails the GPU is
 * torn down as in every other suspend. */
static bool nv_rs_pm_saved(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner, bool hibernate)
{
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
    int error;

    if (!nv_rs_pm_can_save(pdev, owner))
        return false;
    nv_rs_modeset_notify_suspend(gpu_id);
    error = nv_rs_ga10x_sleep_save(gpu_id, hibernate);
    if (error) {
        /* the teardown stops the display again, unless it is refused and the GPU runs on */
        nv_rs_modeset_notify_resume(gpu_id);
        dev_warn(&pdev->dev, "video memory not saved (%d): the sleep ends the programs that use the GPU\n", error);
    }
    return error == 0;
}

static int nv_rs_pm_power_on_saved(struct device *dev, struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    return nv_rs_pm_power_on_and_verify(dev, pdev, owner, nv_rs_gpu_owner_state(owner), nv_rs_pdev_gpu_id(pdev),
                                        NV_RS_PM_QUARANTINE_NONE, NULL);
}

/* With the GPU powered on: what was saved returns, or the GPU starts anew without its programs. */
static int nv_rs_pm_restore_saved(struct device *dev, struct pci_dev *pdev)
{
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);

    if (nv_rs_ga10x_sleep_restore(gpu_id, true) == 0) {
        nv_rs_modeset_notify_resume(gpu_id);
        return 0;
    }
    dev_err(dev, "the saved GPU state did not return: restarting the GPU without its programs\n");
    if (nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY))
        return -EIO;
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

/* The counterpart of nv_rs_pm_saved(). A GPU that does not power on is left asleep: a teardown now would take it for lost
 * and quarantine it until a reboot. The entry gate opens once the GPU is back. If it is not, nv_rs_pmops_complete() tries
 * again and opens it. */
static int nv_rs_pm_resume_saved(struct device *dev, struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    int error = nv_rs_pm_power_on_saved(dev, pdev, owner);

    if (!error)
        error = nv_rs_pm_restore_saved(dev, pdev);
    if (!error)
        nv_rs_gate_open(dev);
    return error;
}

static void nv_rs_pm_restart_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_pm_restart_work, nv_rs_pm_restart_fn);

static void nv_rs_pm_restart_later(void)
{
    queue_delayed_work(system_freezable_wq, &nv_rs_pm_restart_work, msecs_to_jiffies(5000));
}

/* A hibernation image was made while a GPU was saved: the GPU stays off while it is written. The image itself has this
 * unset. */
static bool nv_rs_pm_image_made;

/* The second try. After it the programs' state is given up, because they run on, and the GPU is restarted when it powers
 * on. */
static void nv_rs_pm_resume_last(struct device *dev, struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);

    if (nv_rs_pm_resume_saved(dev, pdev, owner) == 0 || !nv_rs_ga10x_asleep(gpu_id))
        return;
    dev_err(dev, "the GPU does not power on: its programs are lost, and it is tried again until it does\n");
    nv_rs_ga10x_sleep_discard(gpu_id);
    nv_rs_rmapi_fail_user_mappings(gpu_id);
    nv_rs_pm_restart_later();
}

#ifdef CONFIG_PM_SLEEP
/* All devices are back and the user tasks still frozen, so nobody waits at the gate for the second try. The PM core calls
 * this after .thaw too, before the image is written. */
static void nv_rs_pmops_complete(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);

    if (!owner)
        return;
    if (nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev))) {
        if (nv_rs_pm_image_made)
            return;
        nv_rs_pm_resume_last(dev, pdev, owner);
    }
    nv_rs_gate_open(dev);
}
#endif

/* Restarts a GPU whose channels a failed restore left off, because an open of the diagnostic node held it and its teardown
 * was refused. False when the GPU is still held. The caller holds the device's lock and opens the gate afterwards. */
static bool nv_rs_pm_restart_blocked(struct device *dev, struct nv_rs_gpu_owner *owner, bool wait)
{
    if (nv_rs_ga10x_sleep_end(nv_rs_pdev_gpu_id(to_pci_dev(dev))))
        return true;
    if ((wait && !nv_rs_gpu_owner_wait_diagnostic_open(owner, 5000)) || nv_rs_gate_close(dev, NV_RS_GATE_DRAIN_MS) ||
        nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY))
        return false;
    if (nv_rs_pm_do_resume(dev))
        dev_err(dev, "the GPU did not start again after the sleep\n");
    return true;
}

/* The same for a GPU that did not power on after a sleep. The gate, which all GPUs share, closes only once it does. */
static bool nv_rs_pm_restart_asleep(struct device *dev, struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    if (nv_rs_pm_power_on_saved(dev, pdev, owner))
        return false;
    if (nv_rs_gate_close(dev, NV_RS_GATE_DRAIN_MS)) {
        nv_rs_pm_return_to_d3hot(pdev, true);
        return false;
    }
    return nv_rs_pm_restore_saved(dev, pdev) == 0;
}

static int nv_rs_pm_restart_one(struct device *dev, void *blocked)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner;

    device_lock(dev);
    owner = pci_get_drvdata(pdev);
    if (owner) {
        if (nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev)) ? !nv_rs_pm_restart_asleep(dev, pdev, owner)
                                                        : !nv_rs_pm_restart_blocked(dev, owner, false))
            *(bool *)blocked = true;
        nv_rs_gate_open(dev);
    }
    device_unlock(dev);
    return 0;
}

/* Tries until every GPU is back. The next sleep cancels it before it prepares the GPUs. */
static void nv_rs_pm_restart_fn(struct work_struct *work)
{
    bool blocked = false;

    (void)work;
    if (driver_for_each_device(&nv_rs_driver.driver, NULL, &blocked, nv_rs_pm_restart_one) || blocked)
        nv_rs_pm_restart_later();
}

/* Around a sleep, while the programs are not frozen. Before it: allocates the memory for what will be saved, and lets
 * the GPU work of the programs end. After it: gives the programs the GPU back in case the sleep stopped before the GPU's
 * turn. A hibernation that fails after its snapshot has not resumed a saved GPU either (nv_rs_pmops_thaw).
 * The kernel does not tell yet which suspend it will be, so this also runs before one that leaves the GPU powered
 * (s2idle_keep_gpu). */
static int nv_rs_pm_quiesce(struct device *dev, void *prepare)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
    struct nv_rs_gpu_owner *owner;

    device_lock(dev);
    owner = pci_get_drvdata(pdev);
    if (owner && !prepare) {
        if (nv_rs_ga10x_asleep(gpu_id)) {
            /* neither .restore nor .complete has tried it after an image was made: two tries here */
            if (!nv_rs_pm_image_made)
                nv_rs_pm_restart_later();
            else if (nv_rs_pm_resume_saved(dev, pdev, owner) && nv_rs_ga10x_asleep(gpu_id))
                nv_rs_pm_resume_last(dev, pdev, owner);
        }
        nv_rs_ga10x_sleep_reserve(gpu_id, false);
        /* A failed restore whose teardown was refused, because a diagnostic open held the GPU: once more after that. */
        if (!nv_rs_ga10x_asleep(gpu_id) && !nv_rs_pm_restart_blocked(dev, owner, true)) {
            dev_err(dev, "the GPU is not restarted yet: the programs that use it stay blocked meanwhile\n");
            nv_rs_pm_restart_later();
        }
    } else if (owner && nv_rs_pm_can_save(pdev, owner)) {
        nv_rs_ga10x_sleep_reserve(gpu_id, true);
        if (!nv_rs_ga10x_sleep_quiesce(gpu_id)) {
            nv_rs_ga10x_sleep_reserve(gpu_id, false); /* another GPU may use it */
            dev_warn(dev, "the GPU did not get idle: a sleep that powers it off ends the programs that use it\n");
        }
    }
    if (!prepare)
        nv_rs_gate_open(dev);
    device_unlock(dev);
    return 0;
}

static int nv_rs_pm_notify(struct notifier_block *block, unsigned long event, void *data)
{
    bool prepare = event == PM_SUSPEND_PREPARE || event == PM_HIBERNATION_PREPARE;
    int error;

    (void)block;
    (void)data;
    if (prepare)
        cancel_delayed_work_sync(&nv_rs_pm_restart_work);
    else if (event != PM_POST_SUSPEND && event != PM_POST_HIBERNATION)
        return NOTIFY_DONE;
    error = driver_for_each_device(&nv_rs_driver.driver, NULL, prepare ? &nv_rs_driver : NULL, nv_rs_pm_quiesce);
    nv_rs_pm_image_made = false;
    return notifier_from_errno(error);
}

static struct notifier_block nv_rs_pm_notifier = { .notifier_call = nv_rs_pm_notify };

/* System sleep closes the entry gate from here until the resume, as stock holds nv_system_pm_lock for writing (with a
 * bounded wait: stock divergence SD-39). The callbacks run after user tasks are frozen: closing it earlier (a PM
 * notifier) could leave a task asleep at the gate that another one waits for uninterruptibly, and the freezer would
 * give up. */
static int nv_rs_pm_system_suspend(struct device *dev, u32 action)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    int error = nv_rs_gate_close(dev, NV_RS_GATE_DRAIN_MS);

    if (error) {
        dev_warn(dev, "system sleep refused: a call into the driver did not finish in %u ms (%d)\n",
                 NV_RS_GATE_DRAIN_MS, error);
        return error;
    }
    /* Another GPU suspending in parallel gave up, so the machine stays awake: keep the programs' work on this one. */
    if (nv_rs_gate_timeouts() != nv_rs_pm_gate_timeouts) {
        nv_rs_gate_open(dev);
        dev_warn(dev, "system sleep refused: it was refused for another GPU\n");
        return -EBUSY;
    }
    /* It did not power on after the last sleep and is still off. Without a good copy of its configuration the PCI core
     * takes one itself. */
    if (owner && nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev))) {
        if (nv_rs_pci_save_state_master_disabled(pdev))
            dev_warn(dev, "the PCI configuration of the GPU that is off could not be saved\n");
        return 0;
    }
    /* The gate stays closed meanwhile. */
    if (action == NV_RS_PM_ACTION_STANDBY && owner && nv_rs_pm_stays_on(pdev, owner)) {
        dev_info(dev, "programs use the GPU: it stays powered during suspend-to-idle\n");
        return 0;
    }
    if (owner && nv_rs_pm_saved(pdev, owner, action == NV_RS_PM_ACTION_HIBERNATE)) {
        error = nv_rs_pm_enter_d3hot(pdev, false);
        if (error)
            (void)nv_rs_pm_resume_saved(dev, pdev, owner);
        return error;
    }
    error = nv_rs_pm_do_suspend(dev, action);
    if (error)
        nv_rs_gate_open(dev);
    return error;
}

/* Opens the gate whatever the resume returns: the calls then find the GPU as it is, instead of sleeping for ever. */
static int nv_rs_pm_system_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    int error;

    if (owner && nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev)))
        return nv_rs_pm_resume_saved(dev, pdev, owner);
    error = nv_rs_pm_do_resume(dev);

    nv_rs_gate_open(dev);
    return error ? -EIO : 0;
}

static int nv_rs_pmops_suspend(struct device *dev)
{
    return nv_rs_pm_system_suspend(dev, NV_RS_PM_ACTION_STANDBY);
}

/* With its state saved, the PCI core leaves a device and its bridge in D0. pci_pm_resume() writes a saved state back,
 * which switches MSI off and on under the running GPU, so it exists only between these two: a sleep that is given up
 * after .suspend has none. */
static int nv_rs_pmops_suspend_noirq(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);

    return owner && nv_rs_pm_running(pdev, owner) ? nv_rs_pm_save_state(pdev) : 0;
}

static int nv_rs_pmops_resume_noirq(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);

    if (owner && nv_rs_pm_running(pdev, owner))
        pdev->state_saved = false;
    return 0;
}

static int nv_rs_pmops_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);

    /* A GPU that stayed on needs no resume, unless it was lost meanwhile: then it ends as in a suspend. */
    if (owner && nv_rs_pm_running(pdev, owner) && !nv_rs_pm_session_alive(pdev, owner)) {
        dev_err(dev, "the GPU did not stay powered during suspend-to-idle\n");
        if (nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY)) {
            nv_rs_gate_open(dev);
            return -EIO;
        }
    }
    return nv_rs_pm_system_resume(dev);
}

/* Before a snapshot of the system memory, which then has the saved video memory in it. The kernel that loads an image
 * calls this too; in a test_resume its GPU is still off. */
static int nv_rs_pmops_freeze(struct device *dev)
{
    return nv_rs_pm_system_suspend(dev, NV_RS_PM_ACTION_HIBERNATE);
}

/* The image is written now, or the snapshot failed. A hibernation that fails from here on gets no other callback before
 * user tasks run: a saved GPU stays off, with the gate closed, until nv_rs_pm_quiesce() wakes it. */
static int nv_rs_pmops_thaw(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);

    if (pci_get_drvdata(pdev) && nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev)))
        nv_rs_pm_image_made = true;
    else
        nv_rs_gate_open(dev);
    return 0;
}

static int nv_rs_pmops_poweroff(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_restore(struct device *dev)
{
    return nv_rs_pm_system_resume(dev);
}

static int nv_rs_pmops_runtime_resume(struct device *dev);

static int nv_rs_pmops_runtime_suspend(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id;
    int decision, error = 0;

    if (!owner)
        return 0;
    if (nv_rs_ga10x_asleep(nv_rs_pdev_gpu_id(pdev)))
        return -EBUSY; /* off since a sleep, until nv_rs_pm_restart_fn() brings it back */
    if (!nv_rs_gpu_owner_trylock_diagnostic_open(owner))
        return -EBUSY;

    gpu = nv_rs_gpu_owner_state(owner);
    gpu_id = nv_rs_pdev_gpu_id(pdev);
    decision = nv_rs_gpu_pm_runtime_suspend(gpu, nv_rs_gpu_owner_runtime_active(owner),
                                            nv_rs_gpu_owner_runtime_pm_parked(owner));
    if (decision == 1) {
        if (nv_rs_gpu_pm_verify_alive(gpu)) {
            nv_rs_rmapi_revoke_runtime_userd(gpu_id, true);
            error = nv_rs_pm_suspend_lost(pdev, owner, gpu_id, true);
        } else {
            error = nv_rs_pm_suspend_alive(pdev, owner, gpu_id, true);
        }
        if (error)
            error = nv_rs_pmops_runtime_resume(dev) ? -EIO : -EBUSY;
    } else if (decision < 0) {
        error = decision == -EAGAIN ? -EAGAIN : -EIO;
    }
    nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return error;
}

static int nv_rs_pmops_runtime_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id;
    u32 quarantine_state;
    int decision, error;

    if (!owner)
        return 0;
    gpu_id = nv_rs_pdev_gpu_id(pdev);
    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        nv_rs_pm_return_to_d3hot(pdev, false);
        dev_err(dev,
                "refusing runtime PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                gpu_id);
        return -EIO;
    }
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        bool suspend_revoked = lease && nv_rs_pci_is_suspend_dma_revoked(lease);
        if (lease)
            nv_rs_pci_put(lease);
        if (suspend_revoked) {
            if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0)) {
                dev_warn(dev,
                         "pre-suspend runtime worker still active on runtime PM resume (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                         gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
                return -EIO;
            }
            quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
            if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
                nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
                nv_rs_pm_return_to_d3hot(pdev, false);
                dev_err(dev,
                        "refusing runtime PM resume for permanently DMA-quarantined GSP session (gpu_id=0x%08x); leaving device in D3hot with bus mastering disabled\n",
                        gpu_id);
                return -EIO;
            }
        }
    }
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_runtime_resume_begin(gpu, &flags);
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        bool was_revoked = false;
        error = nv_rs_pm_power_on_and_verify(dev, pdev, owner, gpu, gpu_id,
                                             quarantine_state, &was_revoked);
        if (error) {
            /* Keep runtime-suspended state and restart_runtime intent intact when
             * power-on, retained-DMA recovery, BAR0 liveness, or lease verification
             * fails (device is back in D3hot with bus mastering disabled) and schedule
             * post-callback PM runtime error recovery so a later runtime resume invokes
             * this callback again. */
            nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
            return -EIO;
        }
        if (was_revoked || (flags & NV_RS_PM_RESUME_FROM_SYSTEM))
            nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start(owner);
            if (error && was_revoked && lease)
                nv_rs_pci_revoke_bus_master_for_suspend(lease);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            if (error) {
                dev_err(dev, "runtime engine bring-up failed on runtime PM resume (%d)\n",
                        error);
                nv_rs_pm_return_to_d3hot(pdev, true);
                nv_rs_pm_schedule_runtime_err_recovery(owner, gpu_id);
                return -EIO;
            }
        }
        if (was_revoked)
            nv_rs_rmapi_engine_events_later();
        nv_rs_gpu_pm_runtime_resume_finish(gpu);
        if (flags & NV_RS_PM_RESUME_FROM_SYSTEM)
            nv_rs_modeset_notify_resume(gpu_id);
    }
    return 0;
}

static const struct dev_pm_ops nv_rs_pm_ops = {
#ifdef CONFIG_PM_SLEEP
    .prepare         = nv_rs_pmops_prepare,
    .complete        = nv_rs_pmops_complete,
#endif
    .suspend         = nv_rs_pmops_suspend,
    .resume          = nv_rs_pmops_resume,
    .suspend_noirq   = nv_rs_pmops_suspend_noirq,
    .resume_noirq    = nv_rs_pmops_resume_noirq,
    .freeze          = nv_rs_pmops_freeze,
    .thaw            = nv_rs_pmops_thaw,
    .poweroff        = nv_rs_pmops_poweroff,
    .restore         = nv_rs_pmops_restore,
    .runtime_suspend = nv_rs_pmops_runtime_suspend,
    .runtime_resume  = nv_rs_pmops_runtime_resume,
};
#endif /* CONFIG_PM */

/* Match stock 580.178.04 nv_pci_shutdown (nvidia/nv-pci.c:786-816): detach
 * modeset first (nvidia_modeset_remove), keep Bus Master enabled while the
 * bounded runtime-worker stop cleanly unloads any active GSP session, then
 * clear Bus Master Enable once the stop completes or its deadline expires. */
extern bool nv_rs_modeset_unregister_gpu(u32 gpu_id);
static void nv_rs_shutdown(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner) {
        /* shutdown does not wait for modeset opens: stock nv_pci_shutdown calls nv_pci_remove_helper with
         * block_if_gpu_in_use = false (615.71.09 nv-pci.c:2739, 2985) */
        (void)nv_rs_modeset_unregister_gpu(nv_rs_pdev_gpu_id(pdev));
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 3000);
    }
    pci_clear_master(pdev);
    udelay(1);
}

static pci_ers_result_t nv_rs_aer_error_detected(struct pci_dev *pdev,
                                                 pci_channel_state_t state)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    bool worker_stopped = true;
    dev_err(&pdev->dev, "nvidia_rs: PCIe AER error detected (state=%d)\n", state);
    /* Contain DMA immediately before waiting on the runtime worker, bound the
     * wait so PCIe AER receives the recovery decision promptly, and reassert
     * Bus Master clear afterward in case an in-flight bring-up re-enabled it. */
    pci_clear_master(pdev);
    if (owner) {
        nv_rs_gpu_owner_set_aer_recovering(owner, true);
        if (nv_rs_gpu_owner_trylock_diagnostic_open(owner)) {
            nv_rs_gpu_owner_unlock_diagnostic_open(owner);
        } else {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);

            nv_rs_pci_revoke_bus_master_for_suspend(lease);
            nv_rs_pci_put(lease);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(nv_rs_pdev_gpu_id(pdev));
        }
        worker_stopped = nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    }
    pci_clear_master(pdev);
    if (state == pci_channel_io_perm_failure)
        return PCI_ERS_RESULT_DISCONNECT;
    /* Refuse slot reset if the runtime worker did not retire before the
     * deadline so the PCI core never resets the device while the worker can
     * still issue MMIO or re-enable Bus Master. */
    if (!worker_stopped) {
        dev_err(&pdev->dev,
                "nvidia_rs: runtime worker did not retire during AER; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    return PCI_ERS_RESULT_NEED_RESET;
}

static DECLARE_WAIT_QUEUE_HEAD(nv_rs_aer_boot_wait);

void nv_rs_pci_notify_boot_ended(void)
{
    wake_up_all(&nv_rs_aer_boot_wait);
}

static pci_ers_result_t nv_rs_aer_slot_reset(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    u32 gpu_id = nv_rs_pdev_gpu_id(pdev);
    u32 quarantine_state;

    /* An admitted diagnostic open can still be on its way to reserving a boot slot. */
    if (!owner || !nv_rs_gpu_owner_wait_diagnostic_open(owner, 10000)) {
        pci_clear_master(pdev);
        dev_err(&pdev->dev, "nvidia_rs: diagnostic open did not retire during AER slot_reset; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state == NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS) {
        pci_clear_master(pdev);
        if (!wait_event_timeout(nv_rs_aer_boot_wait,
                                (quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id)) !=
                                    NV_RS_PM_QUARANTINE_BOOT_IN_PROGRESS,
                                msecs_to_jiffies(10000))) {
            dev_err(&pdev->dev,
                    "nvidia_rs: GA10x boot did not retire during AER slot_reset (gpu_id=0x%08x); disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }
    }

    if (quarantine_state == NV_RS_PM_QUARANTINE_PERMANENT) {
        u16 cmd;

        pci_clear_master(pdev);
        if (pci_read_config_word(pdev, PCI_COMMAND, &cmd) ||
            cmd == U16_MAX || (cmd & PCI_COMMAND_MASTER)) {
            dev_err(&pdev->dev,
                    "nvidia_rs: could not confirm Bus Master disabled on AER slot_reset; disconnecting device\n");
            return PCI_ERS_RESULT_DISCONNECT;
        }
        nv_rs_gpu_pm_retry_retained_cleanup(gpu_id);
        dev_err(&pdev->dev,
                "nvidia_rs: refusing AER slot_reset for permanently DMA-quarantined GSP session (gpu_id=0x%08x); disconnecting device\n",
                gpu_id);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    if (pci_enable_device_mem(pdev)) {
        pci_clear_master(pdev);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    pci_clear_master(pdev);

    quarantine_state = nv_rs_gpu_pm_quarantine_state(gpu_id);
    if (quarantine_state != NV_RS_PM_QUARANTINE_NONE) {
        pci_disable_device(pdev);
        dev_err(&pdev->dev,
                "nvidia_rs: AER slot_reset found DMA quarantine (gpu_id=0x%08x, state=%u); disconnecting device\n",
                gpu_id, quarantine_state);
        return PCI_ERS_RESULT_DISCONNECT;
    }

    {
        void *gpu = nv_rs_gpu_owner_state(owner);
        struct nv_rs_pci *lease;

        if (nv_rs_gpu_pm_verify_alive(gpu) != 0) {
            pci_clear_master(pdev);
            if (pci_is_enabled(pdev))
                pci_disable_device(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: GPU BAR0 PMC_BOOT_0 verification failed on AER slot_reset (gpu_id=0x%08x); preserving DMA revocation and disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }

        lease = nv_rs_gpu_owner_pci_get(owner);
        if (!lease) {
            pci_clear_master(pdev);
            if (pci_is_enabled(pdev))
                pci_disable_device(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: PCI lease unavailable on AER slot_reset (gpu_id=0x%08x); keeping bus mastering disabled and disconnecting device\n",
                    gpu_id);
            return PCI_ERS_RESULT_DISCONNECT;
        }
        {
            bool diagnostic_only = nv_rs_gpu_is_diagnostic_only(nv_rs_gpu_owner_state(owner));
            bool was_revoked = false;
            int bm_err;

            if (nv_rs_pci_is_suspend_dma_revoked(lease)) {
                if (!nv_rs_gpu_owner_runtime_stop_bounded(owner, 0) ||
                    nv_rs_gpu_pm_quarantine_state(gpu_id) != NV_RS_PM_QUARANTINE_NONE) {
                    nv_rs_pci_put(lease);
                    pci_clear_master(pdev);
                    if (pci_is_enabled(pdev))
                        pci_disable_device(pdev);
                    dev_err(&pdev->dev,
                            "nvidia_rs: AER slot_reset cannot clear suspend DMA revocation (gpu_id=0x%08x); keeping bus mastering disabled and disconnecting device\n",
                            gpu_id);
                    return PCI_ERS_RESULT_DISCONNECT;
                }
                /* A diagnostic-only GPU keeps Bus Master off, so its DMA stays revoked too. */
                if (!diagnostic_only)
                    was_revoked = nv_rs_pci_clear_suspend_dma_revoked(lease);
            }
            if (!diagnostic_only) {
                bm_err = nv_rs_pci_bus_master(lease, true);
                if (bm_err) {
                    if (was_revoked)
                        nv_rs_pci_revoke_bus_master_for_suspend(lease);
                    nv_rs_pci_put(lease);
                    pci_clear_master(pdev);
                    if (pci_is_enabled(pdev))
                        pci_disable_device(pdev);
                    dev_err(&pdev->dev,
                            "nvidia_rs: AER slot_reset Bus Master restore via PCI lease failed (gpu_id=0x%08x, err=%d); disconnecting device\n",
                            gpu_id, bm_err);
                    return PCI_ERS_RESULT_DISCONNECT;
                }
            }
            nv_rs_pci_put(lease);
            if (was_revoked)
                nv_rs_rmapi_engine_events_later();
        }
    }

    return PCI_ERS_RESULT_RECOVERED;
}

static void nv_rs_aer_resume(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner) {
        /* Reclaim any runtime worker whose stop timed out during error_detected
         * and retired while the PCIe slot was being reset. */
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
        nv_rs_gpu_owner_set_aer_recovering(owner, false);
    }
    dev_info(&pdev->dev, "nvidia_rs: PCIe AER resume complete\n");
}

static const struct pci_error_handlers nv_rs_err_handlers = {
    .error_detected = nv_rs_aer_error_detected,
    .slot_reset     = nv_rs_aer_slot_reset,
    .resume         = nv_rs_aer_resume,
};

static const struct pci_device_id nv_rs_ids[] = {
    { .vendor = 0x10de, .device = PCI_ANY_ID, .subvendor = PCI_ANY_ID,
      .subdevice = PCI_ANY_ID, .class = PCI_BASE_CLASS_DISPLAY << 16,
      .class_mask = 0xff0000 },
    {0}
};
/* No MODULE_DEVICE_TABLE: do not autoload/compete for devices by product list. */
/* `echo 0000:01:00.0 > /sys/bus/pci/drivers/nvidia_rs/release_retained`: resets an unbound GPU by FLR and then frees
 * the memory that failed teardowns kept from it, whose module pins make rmmod fail (stock divergence SD-49). Root
 * asks for it by name; the driver never resets a GPU for this on its own. The quarantine of the slot itself lasts
 * until the module is reloaded. */
static ssize_t release_retained_store(struct device_driver *driver, const char *buf, size_t count)
{
    struct device *dev = bus_find_device_by_name(&pci_bus_type, NULL, buf);
    struct pci_dev *pdev;
    unsigned int freed = 0;
    int error;

    if (!dev)
        return -ENODEV;
    pdev = to_pci_dev(dev);
    /* Any PCI function can be named here: one that nothing was kept for, or another driver's, is not even woken.
     * Asked again under the device lock. */
    if (!nv_rs_has_retained(dev)) {
        error = -ENOENT;
        goto out;
    }
    /* With an upstream bridge that may sleep, nothing read from the GPU could be trusted. */
    error = pm_runtime_resume_and_get(dev);
    if (error)
        goto out;
    /* Not pci_dev_lock(): Linux 5.15 does not export it. */
    if (!pci_dev_trylock(pdev)) {
        error = -EBUSY;
        goto out_put;
    }
#ifdef CONFIG_PCI_IOV
    /* The FLR would take the virtual functions down with it. */
    if (pci_num_vf(pdev) > 0 || nv_rs_sriov_teardown_pending(pdev))
        error = -EBUSY;
    else
#endif
        error = nv_rs_has_retained(dev) ? nv_rs_pci_flr_unbound(pdev) : -ENOENT;
    /* The display buffers parked for this GPU go back when the module unloads, as after a confirmed stop. Recorded
     * before anything is freed, because a second write finds nothing kept and could not make up for it. */
    if (!error && !nv_rs_modeset_dma_note_gpu_quiescence(nv_rs_pdev_gpu_id(pdev), true))
        error = -ENOSPC;
    if (!error)
        freed = nv_rs_free_retained(dev);
    pci_dev_unlock(pdev);
out_put:
    pm_runtime_put_noidle(dev);
out:
    if (error)
        dev_warn(dev, "nvidia_rs: release_retained refused or failed (%d); nothing was freed\n", error);
    else
        dev_info(dev, "nvidia_rs: FLR done, %u retained sets freed; reload nvidia_rs before binding this GPU again\n",
                 freed);
    put_device(dev);
    return error ? error : count;
}
static DRIVER_ATTR_WO(release_retained);
static struct attribute *nv_rs_driver_attrs[] = { &driver_attr_release_retained.attr, NULL };
ATTRIBUTE_GROUPS(nv_rs_driver);

static struct pci_driver nv_rs_driver = {
    .name = "nvidia_rs", .id_table = nv_rs_ids,
    .probe = nv_rs_probe, .remove = nv_rs_remove,
#ifdef CONFIG_PCI_IOV
    .sriov_configure = nv_rs_sriov_configure,
#endif
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
    .groups = nv_rs_driver_groups,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_wq = alloc_ordered_workqueue("nv_rs_sriov", 0);
    if (!nv_rs_sriov_wq)
        return -ENOMEM;
#endif
    error = nv_rs_gpu_owner_queue_init();
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        return error;
    }
    nv_rs_acpi_power_init();
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
        nv_rs_gsp_clk_override_exit();
        nv_rs_laptop_tgp_exit();
        nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    error = nv_rs_platform_driver_register();
    if (error) {
        nv_rs_rmapi_stop_backing_reclaim();
        pci_unregister_driver(&nv_rs_driver);
        nv_rs_gsp_clk_override_exit();
        nv_rs_laptop_tgp_exit();
        nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        nv_rs_pci_ro_exit();
        return error;
    }
#ifdef CONFIG_PM
    (void)register_pm_notifier(&nv_rs_pm_notifier); /* cannot fail */
#endif
    return 0;
}
void nv_rs_pci_driver_unregister(void)
{
#ifdef CONFIG_PM
    (void)unregister_pm_notifier(&nv_rs_pm_notifier);
    cancel_delayed_work_sync(&nv_rs_pm_restart_work);
#endif
    nv_rs_rmapi_stop_backing_reclaim();
    nv_rs_platform_driver_unregister();
    pci_unregister_driver(&nv_rs_driver);
    nv_rs_gsp_clk_override_exit();
    nv_rs_laptop_tgp_exit();
    nv_rs_acpi_power_exit();
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_drain_and_destroy_wq();
#endif
    /* External GPU leases and active/unrestored GV100 P0/VOLT recovery slots
     * pin THIS_MODULE so rmmod returns -EBUSY until the same die rebinds with
     * verified restoration or completes a verified cold reset (a permanently
     * removed die keeps the pin until host reboot). PCI DMA also pins the module
     * until the function is unbound and any retained DMA drains or disconnects. */
    nv_rs_gpu_owner_queue_destroy();
    nv_rs_pci_ro_exit();
}
