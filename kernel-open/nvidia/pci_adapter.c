// SPDX-License-Identifier: MIT
/* Linux ownership/access adapter. GPU algorithms and ordering live in Rust. */
#ifdef NV_RS_PCI_HOST_FIXTURE
#include "pci_mock.h"
#else
#include <linux/pci.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/version.h>
#include <generated/utsrelease.h>
#include <linux/bitops.h>
#include <linux/string.h>
#include <linux/io.h>
#include <linux/io-64-nonatomic-lo-hi.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/spinlock.h>
#include <linux/kref.h>
#include <linux/atomic.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/pm_runtime.h>
#include <linux/workqueue.h>
#include <linux/vgaarb.h>
#ifdef NV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE
#include <asm/video.h>
#endif
#endif
#include "pci_adapter.h"
#include "nv_rs_trace_emit.h"

/* Linux resource index of GPU BAR `bar`: 0 is BAR0 (registers), 1 is BAR1 (the video memory
 * aperture), 2 is BAR3 (the instance memory window). A 64-bit BAR takes two resource slots, so the
 * index of a later BAR depends on the width of the BARs before it. Most boards have a 32-bit BAR0
 * (BAR1 is resource 1, BAR3 is resource 3). RTX PRO 6000 Blackwell Server Edition has a 64-bit
 * BAR0, so there BAR1 is resource 2 and BAR3 is resource 4. */
int nv_rs_pci_bar_index(struct pci_dev *pdev, unsigned int bar)
{
    int i = 0;

    while (bar--)
        i += (pci_resource_flags(pdev, i) & IORESOURCE_MEM_64) ? 2 : 1;
    return i;
}

#if (!defined(NV_RS_PCI_HOST_FIXTURE) || defined(NV_RS_PCI_TEST_REBAR)) && !defined(NV_RS_PCI_TEST_EDU)
#if !defined(NV_RS_PCI_HOST_FIXTURE)
#include "sriov_reveal.h"
#endif

static void nv_rs_pci_restore_cleared_bar_metadata(struct pci_dev *pdev, int bar,
                                                   const struct resource *saved)
{
    struct resource *r = &pdev->resource[bar];
    resource_size_t size = resource_size(saved);

    if (r->flags != 0 || !(saved->flags & IORESOURCE_MEM) || size == 0)
        return;

    r->flags = (saved->flags & ~IORESOURCE_BUSY) | IORESOURCE_UNSET;
    r->start = 0;
    r->end = size - 1;
}

/* Try every released PF BAR even if the first assignment fails. Check the resource
 * tree after VF metadata restoration before deciding whether to roll back. */
static void nv_rs_pci_reassign_moved_bars(struct pci_dev *pdev, int bar1, int bar3,
                                          bool release_bar3)
{
    int rc1 = pci_assign_resource(pdev, bar1);
    int rc3 = release_bar3 ? pci_assign_resource(pdev, bar3) : 0;

    if (rc1 || rc3)
        dev_dbg(&pdev->dev, "SR-IOV BAR reassignment returned BAR1=%d BAR3=%d (BAR3 released=%d)\n",
                rc1, rc3, release_bar3);
}

static void nv_rs_pci_assign_rebar_resources(struct pci_dev *pdev,
                                             int bar1, const struct resource *orig_bar1,
                                             int bar3, const struct resource *orig_bar3)
{
    pci_assign_unassigned_bus_resources(pdev->bus);

    /* Failed assignment can clear the BAR's flags, start and size. Restore its size and flags,
     * marked unassigned for rollback. Keep IORESOURCE_MEM_64 so later BAR indices stay correct. */
    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar1, orig_bar1);
    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar3, orig_bar3);
}

static void nv_rs_pci_set_saved_rebar_size(struct resource *saved, int size)
{
    /* ReBAR size n decodes 1 MiB << n. */
    saved->end = saved->start + ((resource_size_t)1 << (size + 20)) - 1;
}

static bool enable_resizable_bar = true;
#ifndef NV_RS_PCI_HOST_FIXTURE
module_param(enable_resizable_bar, bool, 0444);
MODULE_PARM_DESC(enable_resizable_bar, "Automatically resize PCIe BAR1 to the largest supported ReBAR aperture (default: 1; skipped on primary boot display or framebuffer-claimed BAR1)");
#endif

bool nv_rs_pci_resizable_bar_enabled(void)
{
    return enable_resizable_bar;
}

static bool nv_rs_pci_is_primary_display(struct pci_dev *pdev)
{
#if defined(NV_RS_HAVE_VIDEO_IS_PRIMARY_DEVICE) && IS_ENABLED(CONFIG_VIDEO)
    if (video_is_primary_device(&pdev->dev))
        return true;
#endif
    return vga_default_device() == pdev;
}

#if !defined(NV_RS_PCI_HOST_FIXTURE)
#if !defined(NV_RS_PCI_HOST_FIXTURE) && defined(CONFIG_PCI_IOV)
struct nv_rs_vf_bar_snap {
    unsigned long flags;
    resource_size_t size;
    bool populated;
};

static bool nv_rs_pci_capture_vf_bar_snaps(struct pci_dev *pdev,
                                           struct nv_rs_vf_bar_snap *vf_snaps)
{
    bool any_populated = false;
    int iov_idx;

    memset(vf_snaps, 0, sizeof(*vf_snaps) * PCI_SRIOV_NUM_BARS);
    if (!pdev->is_physfn || !pci_find_ext_capability(pdev, PCI_EXT_CAP_ID_SRIOV) ||
        pci_sriov_get_totalvfs(pdev) <= 0)
        return false;
    for (iov_idx = 0; iov_idx < PCI_SRIOV_NUM_BARS; iov_idx++) {
        struct resource *r = &pdev->resource[PCI_IOV_RESOURCES + iov_idx];
        resource_size_t sz = resource_size(r);

        if (r->flags == 0 || sz == 0)
            continue;
        any_populated = true;
        vf_snaps[iov_idx].flags = r->flags;
        vf_snaps[iov_idx].size = sz;
        vf_snaps[iov_idx].populated = true;
    }
    return any_populated;
}

static void nv_rs_pci_restore_cleared_vf_bars(struct pci_dev *pdev,
                                              const struct nv_rs_vf_bar_snap *vf_snaps)
{
    int iov_idx;

    for (iov_idx = 0; iov_idx < PCI_SRIOV_NUM_BARS; iov_idx++) {
        int resno = PCI_IOV_RESOURCES + iov_idx;
        struct resource *r = &pdev->resource[resno];

        if (!vf_snaps[iov_idx].populated || r->flags != 0)
            continue;
        if ((vf_snaps[iov_idx].flags & IORESOURCE_MEM) && vf_snaps[iov_idx].size != 0) {
            r->flags = (vf_snaps[iov_idx].flags & ~IORESOURCE_BUSY) | IORESOURCE_UNSET;
            r->start = 0;
            r->end = vf_snaps[iov_idx].size - 1;
        }
    }
}
#endif

static bool nv_rs_pci_bar_is_assigned(const struct pci_dev *pdev, int bar)
{
    const struct resource *r = &pdev->resource[bar];

    return (r->flags & IORESOURCE_MEM) != 0 &&
           !(r->flags & IORESOURCE_UNSET) &&
           r->parent != NULL &&
           r->start != 0 &&
           resource_size(r) != 0;
}
#endif
#else
bool nv_rs_pci_resizable_bar_enabled(void)
{
    return false;
}
#endif
#if (!defined(NV_RS_PCI_HOST_FIXTURE) || defined(NV_RS_PCI_TEST_RELAXED_ORDERING)) && !defined(NV_RS_PCI_TEST_EDU)
static unsigned int enable_pcie_relaxed_ordering;
#ifndef NV_RS_PCI_HOST_FIXTURE
static int nv_rs_relaxed_ordering_param_set(const char *val, const struct kernel_param *kp)
{
    unsigned int parsed = 0;
    int rc = kstrtouint(val, 0, &parsed);

    if (rc)
        return rc;
    if (parsed > 2u)
        return -EINVAL;
    *(unsigned int *)kp->arg = parsed;
    return 0;
}

static const struct kernel_param_ops nv_rs_relaxed_ordering_param_ops = {
    .set = nv_rs_relaxed_ordering_param_set,
    .get = param_get_uint,
};

module_param_cb(enable_pcie_relaxed_ordering, &nv_rs_relaxed_ordering_param_ops,
                &enable_pcie_relaxed_ordering, 0444);
MODULE_PARM_DESC(enable_pcie_relaxed_ordering,
                 "PCIe Relaxed Ordering mode (alias: NVreg_EnablePCIERelaxedOrderingMode; 0=off/stock default, 1=enable when topology allows, 2=force-enable)");
module_param_cb(NVreg_EnablePCIERelaxedOrderingMode, &nv_rs_relaxed_ordering_param_ops,
                &enable_pcie_relaxed_ordering, 0444);
MODULE_PARM_DESC(NVreg_EnablePCIERelaxedOrderingMode,
                 "PCIe Relaxed Ordering mode (0=off/stock default, 1=enable when topology allows, 2=force-enable)");
#endif

u32 nv_rs_pci_relaxed_ordering_mode(void)
{
    return enable_pcie_relaxed_ordering <= 2u ? enable_pcie_relaxed_ordering : 0u;
}
#else
u32 nv_rs_pci_relaxed_ordering_mode(void)
{
    return 0;
}
#endif
struct nv_rs_ro_pending;
struct nv_rs_pci {
    struct pci_dev *pdev;
    void __iomem *bar0;
    resource_size_t length;
    resource_size_t bar0_physical;
    void __iomem *bar2;
    resource_size_t bar2_length;
    void __iomem *bar1;
    resource_size_t bar1_length;
    void __iomem *bar1_wc;
    resource_size_t bar1_wc_length;
    struct mutex access;
    raw_spinlock_t timer_irq;
    raw_spinlock_t fifo_irq;
    raw_spinlock_t fifo_context_irq;
    raw_spinlock_t pmu_mutex_irq;
    raw_spinlock_t pmu_dmem_irq;
    /* Serializes the NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE(_PDB) command issuer (CPU-RM's
     * kgmmuCommitTlbInvalidate under its GPU lock, and the HMM invalidation callback without the RM API lock).
     * A mutex, not an IRQ-saving spinlock: the wait for the busy bit can last the 200 ms hardware timeout, and
     * local interrupts must not stay masked that long. All callers run in process context. */
    struct mutex mmu_invalidate_lock;
    struct kref refs;
    bool removed;
    bool suspend_dma_revoked;
    u64 suspend_dma_gen;
    struct nv_rs_pci *next_retained;
    bool retained_dma;
    bool dma_module_pin;
    bool devinit_dma_retained;
    bool removed_dma_drained;
    unsigned int dma_bits;
    unsigned int dma_users;
    bool dma_widen_warned;
    bool relaxed_ordering_changed;
    bool relaxed_ordering_was_enabled;
    bool relaxed_ordering_active;
    struct nv_rs_ro_pending *ro_pending_slot;
#ifndef NV_RS_PCI_HOST_FIXTURE
    struct list_head live_node;
    struct list_head pm_holds;
    bool pm_holds_retired;
    struct task_struct *pm_resuming_task;
    struct task_struct *pm_resuming_rt_task;
#ifdef CONFIG_PM
    struct work_struct pm_runtime_err_work;
    struct mutex pm_runtime_err_lock;
    atomic_t pm_runtime_err_stopping;
    atomic_t pm_runtime_err_seq;
    atomic_t pm_runtime_err_done_seq;
    bool (*pm_runtime_err_can_retry)(struct pci_dev *pdev);
#endif
#endif
};
static int nv_rs_pci_quiesce_function(struct pci_dev *pdev);

#if (!defined(NV_RS_PCI_HOST_FIXTURE) || defined(NV_RS_PCI_TEST_RELAXED_ORDERING)) && !defined(NV_RS_PCI_TEST_EDU)
/* Unbounded per-device deferred restore list. Each entry holds pci_dev_get(pdev)
 * so Linux cannot free or reuse the struct pci_dev address across hotplug while a
 * failed release-time RELAX_EN clear is still pending. Entries are preallocated
 * before mutating PCI_EXP_DEVCTL so release never loses restoration ownership. */
struct nv_rs_ro_pending {
    struct nv_rs_ro_pending *next;
    struct pci_dev *pdev;
};

static DEFINE_MUTEX(ro_pending_lock);
static struct nv_rs_ro_pending *ro_pending_head;

static void nv_rs_pci_ro_pending_drop(struct nv_rs_ro_pending *entry)
{
    if (!entry)
        return;
    if (entry->pdev)
        pci_dev_put(entry->pdev);
    kfree(entry);
}

static void nv_rs_pci_ro_pending_push(struct nv_rs_ro_pending *entry)
{
    struct nv_rs_ro_pending **pp;

    if (!entry || !entry->pdev) {
        kfree(entry);
        return;
    }
    mutex_lock(&ro_pending_lock);
    pp = &ro_pending_head;
    while (*pp) {
        struct nv_rs_ro_pending *cur = *pp;

        if (cur->pdev == entry->pdev) {
            mutex_unlock(&ro_pending_lock);
            nv_rs_pci_ro_pending_drop(entry);
            return;
        }
        if (pci_dev_is_disconnected(cur->pdev)) {
            *pp = cur->next;
            nv_rs_pci_ro_pending_drop(cur);
            continue;
        }
        pp = &cur->next;
    }
    entry->next = ro_pending_head;
    ro_pending_head = entry;
    mutex_unlock(&ro_pending_lock);
}

static struct nv_rs_ro_pending *nv_rs_pci_ro_pending_take(struct pci_dev *pdev)
{
    struct nv_rs_ro_pending **pp;
    struct nv_rs_ro_pending *found = NULL;

    if (!pdev)
        return NULL;
    mutex_lock(&ro_pending_lock);
    pp = &ro_pending_head;
    while (*pp) {
        struct nv_rs_ro_pending *cur = *pp;

        if (cur->pdev == pdev) {
            *pp = cur->next;
            cur->next = NULL;
            found = cur;
            continue;
        }
        if (pci_dev_is_disconnected(cur->pdev)) {
            *pp = cur->next;
            nv_rs_pci_ro_pending_drop(cur);
            continue;
        }
        pp = &cur->next;
    }
    mutex_unlock(&ro_pending_lock);
    return found;
}

static int nv_rs_pci_clear_relaxed_ordering_with_retry(struct pci_dev *pdev);

void nv_rs_pci_ro_exit(void)
{
    struct nv_rs_ro_pending *head;

    mutex_lock(&ro_pending_lock);
    head = ro_pending_head;
    ro_pending_head = NULL;
    mutex_unlock(&ro_pending_lock);
    while (head) {
        struct nv_rs_ro_pending *next = head->next;
        struct pci_dev *pdev = head->pdev;

        if (pdev) {
            device_lock(&pdev->dev);
            if (pdev->driver != NULL) {
                dev_warn(&pdev->dev,
                         "nvidia_rs: skipping unload PCI_EXP_DEVCTL_RELAX_EN restore because another driver owns device\n");
            } else if (!pci_is_pcie(pdev) || pci_dev_is_disconnected(pdev)) {
                dev_warn(&pdev->dev,
                         "nvidia_rs: skipping unload PCI_EXP_DEVCTL_RELAX_EN restore on disconnected/non-PCIe device\n");
            } else {
                int rc = nv_rs_pci_clear_relaxed_ordering_with_retry(pdev);
                if (rc == 0) {
                    dev_info(&pdev->dev,
                             "nvidia_rs: restored deferred PCI_EXP_DEVCTL_RELAX_EN on module unload\n");
                } else {
                    dev_warn(&pdev->dev,
                             "nvidia_rs: final unload PCI_EXP_DEVCTL_RELAX_EN restore failed (%d); dropping reference\n",
                             rc);
                }
            }
            device_unlock(&pdev->dev);
        }
        nv_rs_pci_ro_pending_drop(head);
        head = next;
    }
}

static int nv_rs_pci_clear_relaxed_ordering_with_retry(struct pci_dev *pdev)
{
    int rc = pcie_capability_clear_word(pdev, PCI_EXP_DEVCTL, PCI_EXP_DEVCTL_RELAX_EN);
    if (rc != 0)
        rc = pcie_capability_clear_word(pdev, PCI_EXP_DEVCTL, PCI_EXP_DEVCTL_RELAX_EN);
    return rc;
}

static bool nv_rs_pci_upstream_forbids_relaxed_ordering(struct pci_dev *pdev)
{
    struct pci_dev *cur = pdev;
    unsigned int depth = 0;

    while (cur) {
        if (cur->dev_flags & PCI_DEV_FLAGS_NO_RELAXED_ORDERING)
            return true;
        if (!cur->bus || !cur->bus->self || cur->bus->self == cur)
            return false;
        if (++depth >= 32u) {
            /* Conservative fail-closed: an unchecked ancestor past depth 32 could carry
             * PCI_DEV_FLAGS_NO_RELAXED_ORDERING; reject mode 1 while mode 2 still overrides. */
            return true;
        }
        cur = cur->bus->self;
    }
    return false;
}

static void nv_rs_pci_retry_pending_clear(struct pci_dev *pdev,
                                          struct nv_rs_ro_pending *pending)
{
    int rc;

    if (!pending)
        return;
    if (!pci_is_pcie(pdev) || pci_dev_is_disconnected(pdev)) {
        nv_rs_pci_ro_pending_drop(pending);
        return;
    }
    rc = nv_rs_pci_clear_relaxed_ordering_with_retry(pdev);
    if (rc != 0) {
        nv_rs_pci_ro_pending_push(pending);
        dev_warn(&pdev->dev,
                 "nvidia_rs: deferred PCI_EXP_DEVCTL_RELAX_EN restore still failed (%d)\n",
                 rc);
    } else {
        nv_rs_pci_ro_pending_drop(pending);
        dev_info(&pdev->dev,
                 "nvidia_rs: cleared stale PCI_EXP_DEVCTL_RELAX_EN from prior failed release\n");
    }
}

static void nv_rs_pci_configure_relaxed_ordering(struct nv_rs_pci *p)
{
    struct pci_dev *pdev = p->pdev;
    struct nv_rs_ro_pending *pending = nv_rs_pci_ro_pending_take(pdev);
    u16 devctl = 0;
    u16 readback = 0;
    int rc;

    if (enable_pcie_relaxed_ordering == 0 || enable_pcie_relaxed_ordering > 2u) {
        if (enable_pcie_relaxed_ordering > 2u) {
            dev_warn(&pdev->dev,
                     "nvidia_rs: ignoring unsupported PCIe Relaxed Ordering mode=%u (valid: 0..2)\n",
                     enable_pcie_relaxed_ordering);
        }
        if (pending)
            nv_rs_pci_retry_pending_clear(pdev, pending);
        return;
    }
    if (!pci_is_pcie(pdev)) {
        nv_rs_pci_ro_pending_drop(pending);
        dev_info(&pdev->dev,
                 "nvidia_rs: PCIe Relaxed Ordering requested (mode=%u) on non-PCIe device; skipping\n",
                 enable_pcie_relaxed_ordering);
        return;
    }
    if (enable_pcie_relaxed_ordering != 2u &&
        nv_rs_pci_upstream_forbids_relaxed_ordering(pdev)) {
        dev_warn(&pdev->dev,
                 "nvidia_rs: PCIe Relaxed Ordering skipped (PCI_DEV_FLAGS_NO_RELAXED_ORDERING quirk; set NVreg_EnablePCIERelaxedOrderingMode=2 to override)\n");
        if (pending)
            nv_rs_pci_retry_pending_clear(pdev, pending);
        return;
    }
    rc = pcie_capability_read_word(pdev, PCI_EXP_DEVCTL, &devctl);
    if (rc != 0 || devctl == 0xffffu) {
        if (pending)
            nv_rs_pci_ro_pending_push(pending);
        dev_warn(&pdev->dev,
                 "nvidia_rs: failed to read PCI_EXP_DEVCTL for Relaxed Ordering (%d, devctl=0x%04x)\n",
                 rc, devctl);
        return;
    }
    if (devctl & PCI_EXP_DEVCTL_RELAX_EN) {
        if (pending) {
            /* Bit remained set from our own earlier failed release clear, not firmware.
             * Release the pending-list pci_dev ref (lease already holds one) and retain
             * the preallocated node for this lease's release path. */
            pci_dev_put(pending->pdev);
            pending->pdev = NULL;
            pending->next = NULL;
            p->ro_pending_slot = pending;
            p->relaxed_ordering_changed = true;
            p->relaxed_ordering_was_enabled = false;
            p->relaxed_ordering_active = true;
            dev_info(&pdev->dev,
                     "nvidia_rs: retaining restoration ownership of stale PCIe Relaxed Ordering bit (mode=%u)\n",
                     enable_pcie_relaxed_ordering);
        } else {
            p->relaxed_ordering_was_enabled = true;
            p->relaxed_ordering_active = true;
            dev_info(&pdev->dev,
                     "nvidia_rs: PCIe Relaxed Ordering already enabled in DEVCTL (mode=%u)\n",
                     enable_pcie_relaxed_ordering);
        }
        return;
    }
    if (pending) {
        pci_dev_put(pending->pdev);
        pending->pdev = NULL;
        pending->next = NULL;
    } else {
        pending = kzalloc(sizeof(*pending), GFP_KERNEL);
        if (!pending) {
            dev_warn(&pdev->dev,
                     "nvidia_rs: failed to reserve PCIe Relaxed Ordering recovery slot; skipping\n");
            return;
        }
    }
    rc = pcie_capability_set_word(pdev, PCI_EXP_DEVCTL, PCI_EXP_DEVCTL_RELAX_EN);
    if (rc != 0) {
        kfree(pending);
        dev_warn(&pdev->dev,
                 "nvidia_rs: failed to set PCI_EXP_DEVCTL_RELAX_EN (%d)\n",
                 rc);
        return;
    }
    rc = pcie_capability_read_word(pdev, PCI_EXP_DEVCTL, &readback);
    if (rc != 0 || readback == 0xffffu) {
        /* Set succeeded but readback failed or returned all-ones: retain restoration
         * responsibility so release still clears RELAX_EN if config access recovers,
         * without claiming confirmed active. */
        p->ro_pending_slot = pending;
        p->relaxed_ordering_changed = true;
        p->relaxed_ordering_was_enabled = false;
        dev_warn(&pdev->dev,
                 "nvidia_rs: PCI_EXP_DEVCTL_RELAX_EN set succeeded but verification read failed (%d, devctl=0x%04x); will restore on release\n",
                 rc, readback);
        return;
    }
    if (readback & PCI_EXP_DEVCTL_RELAX_EN) {
        p->ro_pending_slot = pending;
        p->relaxed_ordering_changed = true;
        p->relaxed_ordering_was_enabled = false;
        p->relaxed_ordering_active = true;
        dev_info(&pdev->dev,
                 "nvidia_rs: enabled PCIe Relaxed Ordering in DEVCTL (mode=%u)\n",
                 enable_pcie_relaxed_ordering);
    } else {
        kfree(pending);
        dev_warn(&pdev->dev,
                 "nvidia_rs: PCI_EXP_DEVCTL_RELAX_EN readback did not stick (devctl=0x%04x)\n",
                 readback);
    }
}

static void nv_rs_pci_restore_relaxed_ordering(struct nv_rs_pci *p)
{
    struct nv_rs_ro_pending *slot = p->ro_pending_slot;
    int rc;

    p->ro_pending_slot = NULL;
    if (!p->relaxed_ordering_changed) {
        kfree(slot);
        return;
    }
    if (!pci_dev_is_disconnected(p->pdev) && !p->relaxed_ordering_was_enabled) {
        rc = nv_rs_pci_clear_relaxed_ordering_with_retry(p->pdev);
        if (rc != 0) {
            if (slot) {
                slot->pdev = pci_dev_get(p->pdev);
                nv_rs_pci_ro_pending_push(slot);
                slot = NULL;
            }
            dev_warn(&p->pdev->dev,
                     "nvidia_rs: failed to restore PCI_EXP_DEVCTL_RELAX_EN on release (%d); deferred to next open\n",
                     rc);
        } else {
            nv_rs_pci_ro_pending_drop(nv_rs_pci_ro_pending_take(p->pdev));
        }
    }
    kfree(slot);
    p->relaxed_ordering_changed = false;
    p->relaxed_ordering_active = false;
}

bool nv_rs_pci_relaxed_ordering_active(struct nv_rs_pci *p)
{
    return p != NULL && p->relaxed_ordering_active;
}
#else
static void nv_rs_pci_configure_relaxed_ordering(struct nv_rs_pci *p) { (void)p; }
static void nv_rs_pci_restore_relaxed_ordering(struct nv_rs_pci *p) { (void)p; }
bool nv_rs_pci_relaxed_ordering_active(struct nv_rs_pci *p) { (void)p; return false; }
void nv_rs_pci_ro_exit(void) {}
#endif

/* Track the old lease until its BAR0 claim is released. */
static DEFINE_MUTEX(retained_lock);
static struct nv_rs_pci *retained_pci;
#ifndef NV_RS_PCI_HOST_FIXTURE
/* Protects nv_rs_pci_live_list, p->pm_holds, p->pm_holds_retired, and hold->{pci,active}. */
static DEFINE_SPINLOCK(nv_rs_pci_pm_hold_lock);
static LIST_HEAD(nv_rs_pci_live_list);

static struct nv_rs_pci *nv_rs_pci_get_by_pdev(struct pci_dev *pdev)
{
    struct nv_rs_pci *p, *found = NULL;
    unsigned long flags;

    if (!pdev)
        return NULL;
    spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
    list_for_each_entry(p, &nv_rs_pci_live_list, live_node) {
        if (p->pdev == pdev && nv_rs_pci_get(p)) {
            found = p;
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
    return found;
}
#endif

static void nv_rs_pci_track_retained_dma_locked(struct nv_rs_pci *p)
{
    if (p->retained_dma)
        return;
    p->retained_dma = true;
    mutex_lock(&retained_lock);
    p->next_retained = retained_pci;
    retained_pci = p;
    mutex_unlock(&retained_lock);
}

static void nv_rs_pci_release(struct kref *ref)
{
    struct nv_rs_pci *p = container_of(ref, struct nv_rs_pci, refs);
    bool pinned = p->dma_module_pin;
#ifndef NV_RS_PCI_HOST_FIXTURE
    {
        unsigned long flags;

        spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
        if (!list_empty(&p->live_node))
            list_del_init(&p->live_node);
        spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
    }
#endif
    /* Retained DMA was drained or disconnected. A new driver may own MASTER. */
    if (!p->removed_dma_drained && !pci_dev_is_disconnected(p->pdev))
        pci_clear_master(p->pdev);
    if (p->bar2) pci_iounmap(p->pdev, p->bar2);
    if (p->bar1_wc) iounmap(p->bar1_wc);
    if (p->bar1) pci_iounmap(p->pdev, p->bar1);
    pci_iounmap(p->pdev, p->bar0);
    nv_rs_pci_restore_relaxed_ordering(p);
    pci_disable_device(p->pdev);
    pci_release_region(p->pdev, 0);
    if (p->retained_dma) {
        struct nv_rs_pci **link;
        mutex_lock(&retained_lock);
        for (link = &retained_pci; *link; link = &(*link)->next_retained) {
            if (*link == p) {
                *link = p->next_retained;
                break;
            }
        }
        mutex_unlock(&retained_lock);
        dev_info(&p->pdev->dev, "%s DMA cleanup complete; BAR0 released\n",
                 p->devinit_dma_retained ? "Devinit" : "Retained");
    }
    pci_dev_put(p->pdev);
    kfree(p);
    if (pinned)
        module_put(THIS_MODULE);
}
bool nv_rs_pci_get(struct nv_rs_pci *p)
{
    return p && kref_get_unless_zero(&p->refs);
}
void nv_rs_pci_put(struct nv_rs_pci *p)
{
    if (p) kref_put(&p->refs, nv_rs_pci_release);
}
struct device *nv_rs_pci_device(struct nv_rs_pci *p)
{
    return p ? &p->pdev->dev : NULL;
}
void *nv_rs_pci_pdev(struct nv_rs_pci *p)
{
    return p ? (void *)p->pdev : NULL;
}
bool nv_rs_pci_is_removed(struct nv_rs_pci *p)
{
    return !p || READ_ONCE(p->removed) || pci_dev_is_disconnected(p->pdev);
}
int nv_rs_pci_bar0_info(struct nv_rs_pci *p,u64 *mapped,u64 *physical,u64 *bytes)
{
    if (!p || !mapped || !physical || !bytes) return -EINVAL;
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    /* Do not pair a stale CPU mapping with freshly rebased Linux metadata. */
    if (!p->bar0 || p->bar0_physical != pci_resource_start(p->pdev, 0) ||
        p->length != pci_resource_len(p->pdev, 0)) return -EIO;
    *mapped=(u64)(unsigned long)p->bar0;
    *physical=p->bar0_physical;
    *bytes=p->length;
    return 0;
}
#if defined(CONFIG_PM) || defined(NV_RS_PCI_HOST_FIXTURE)
enum nv_rs_pm_disabled_action {
    NV_RS_PM_DISABLED_NORESUME = 0,
    NV_RS_PM_DISABLED_RETRY = 1,
    NV_RS_PM_DISABLED_EAGAIN = -EAGAIN,
    NV_RS_PM_DISABLED_ENODEV = -ENODEV,
};

static inline int nv_rs_pci_pm_runtime_disabled_action(bool recovery_in_flight,
                                                       bool retried,
                                                       bool stopping)
{
    if (recovery_in_flight)
        return retried ? NV_RS_PM_DISABLED_EAGAIN : NV_RS_PM_DISABLED_RETRY;
    if (stopping)
        return NV_RS_PM_DISABLED_ENODEV;
    return NV_RS_PM_DISABLED_NORESUME;
}
#endif
#ifndef NV_RS_PCI_HOST_FIXTURE
bool nv_rs_pci_is_suspended(struct nv_rs_pci *p)
{
    if (nv_rs_pci_is_removed(p))
        return true;
    return READ_ONCE(p->pdev->current_state) != PCI_D0 ||
           !pci_is_enabled(p->pdev);
}

void nv_rs_pci_pm_resume_enter(struct nv_rs_pci *p)
{
    if (!p)
        return;
    smp_store_release(&p->pm_resuming_rt_task, NULL);
    smp_store_release(&p->pm_resuming_task, current);
}

void nv_rs_pci_pm_resume_leave(struct nv_rs_pci *p)
{
    if (!p)
        return;
    smp_store_release(&p->pm_resuming_rt_task, NULL);
    smp_store_release(&p->pm_resuming_task, NULL);
}

bool nv_rs_pci_is_pm_resuming_current(struct nv_rs_pci *p)
{
    return p && smp_load_acquire(&p->pm_resuming_task) == current;
}

bool nv_rs_pci_is_pm_resume_caller(struct nv_rs_pci *p)
{
    if (!p)
        return false;
    return smp_load_acquire(&p->pm_resuming_task) == current ||
           smp_load_acquire(&p->pm_resuming_rt_task) == current;
}

void nv_rs_pci_pm_resume_set_rt_task(struct nv_rs_pci *p, struct task_struct *task)
{
    if (!p)
        return;
    smp_store_release(&p->pm_resuming_rt_task, task);
}

#ifdef CONFIG_PM
static bool nv_rs_pci_pm_runtime_err_pending(struct nv_rs_pci *p)
{
    return !atomic_read(&p->pm_runtime_err_stopping) &&
           atomic_read(&p->pm_runtime_err_seq) !=
               atomic_read(&p->pm_runtime_err_done_seq);
}

static void nv_rs_pci_pm_runtime_err_work_fn(struct work_struct *work)
{
    struct nv_rs_pci *p =
        container_of(work, struct nv_rs_pci, pm_runtime_err_work);
    struct device *dev = &p->pdev->dev;
    bool (*can_retry)(struct pci_dev *);

    mutex_lock(&p->pm_runtime_err_lock);
    while (!atomic_read(&p->pm_runtime_err_stopping) &&
           !nv_rs_pci_is_removed(p)) {
        int target = atomic_read(&p->pm_runtime_err_seq);
        if (target == atomic_read(&p->pm_runtime_err_done_seq))
            break;
        /* Wait until nv_rs_pmops_runtime_resume() has returned and the PM core
         * has recorded dev->power.runtime_error, then clear runtime_error while
         * keeping RPM_SUSPENDED so the next runtime resume retries — even if the
         * device refused D3hot and remained in D0 with Bus Master cleared and
         * PCI disabled. */
        pm_runtime_disable(dev);
        can_retry = READ_ONCE(p->pm_runtime_err_can_retry);
        if (!atomic_read(&p->pm_runtime_err_stopping) &&
            !nv_rs_pci_is_removed(p) &&
            (!can_retry || can_retry(p->pdev))) {
            int err = pm_runtime_set_suspended(dev);
            if (err)
                dev_warn(dev,
                         "failed to clear runtime PM error state (%d)\n",
                         err);
        }
        pm_runtime_enable(dev);
        /* Publish completion of `target` only after pm_runtime_enable() finishes
         * so concurrent nv_rs_pci_power_get() callers flush this worker rather
         * than observing the temporary pm_runtime_disable() window. */
        smp_mb__before_atomic();
        atomic_set(&p->pm_runtime_err_done_seq, target);
    }
    mutex_unlock(&p->pm_runtime_err_lock);
}

void nv_rs_pci_pm_runtime_err_schedule(struct nv_rs_pci *p,
                                       bool (*can_retry)(struct pci_dev *pdev))
{
    if (!p || atomic_read(&p->pm_runtime_err_stopping) || nv_rs_pci_is_removed(p))
        return;
    WRITE_ONCE(p->pm_runtime_err_can_retry, can_retry);
    smp_wmb();
    atomic_inc(&p->pm_runtime_err_seq);
    smp_mb__after_atomic();
    if (atomic_read(&p->pm_runtime_err_stopping) || nv_rs_pci_is_removed(p))
        return;
    schedule_work(&p->pm_runtime_err_work);
}

void nv_rs_pci_pm_runtime_err_flush(struct nv_rs_pci *p)
{
    if (!p)
        return;
    flush_work(&p->pm_runtime_err_work);
}

void nv_rs_pci_pm_runtime_err_stop(struct nv_rs_pci *p)
{
    if (!p)
        return;
    mutex_lock(&p->pm_runtime_err_lock);
    atomic_set(&p->pm_runtime_err_stopping, 1);
    mutex_unlock(&p->pm_runtime_err_lock);
    cancel_work_sync(&p->pm_runtime_err_work);
}
#else
void nv_rs_pci_pm_runtime_err_schedule(struct nv_rs_pci *p,
                                       bool (*can_retry)(struct pci_dev *pdev))
{
    (void)p;
    (void)can_retry;
}

void nv_rs_pci_pm_runtime_err_flush(struct nv_rs_pci *p)
{
    (void)p;
}

void nv_rs_pci_pm_runtime_err_stop(struct nv_rs_pci *p)
{
    (void)p;
}
#endif

/* Temporary access reference for a sleepable adapter operation. The caller
 * pins this PCI owner and drains its operation before removal. A PCI resume
 * may sleep, so it runs outside the BAR-access mutex. Only the active PM/RTD3
 * resume task (or the runtime kthread it synchronously spawns while waiting on
 * `runtime_ready`) may take the non-blocking refcount bypass; every concurrent
 * caller waits in `pm_runtime_resume_and_get()` until resume finishes. */
int nv_rs_pci_power_get(struct nv_rs_pci *p)
{
    struct device *dev;
    int error = 0;

    if (nv_rs_pci_is_removed(p))
        return -ENODEV;
    dev = &p->pdev->dev;
    if (!nv_rs_pci_is_pm_resume_caller(p)) {
#ifdef CONFIG_PM
        bool retried = false;

retry_power_get:
        {
            int err_seq = atomic_read(&p->pm_runtime_err_seq);
            int done_seq;

            if (nv_rs_pci_pm_runtime_err_pending(p))
                flush_work(&p->pm_runtime_err_work);
            done_seq = atomic_read(&p->pm_runtime_err_done_seq);
            smp_rmb();
            if (pm_runtime_enabled(dev)) {
                error = pm_runtime_resume_and_get(dev);
                if (error) {
                    if (!retried &&
                        (error == -EACCES || error == -EINVAL) &&
                        (nv_rs_pci_pm_runtime_err_pending(p) ||
                         atomic_read(&p->pm_runtime_err_seq) != err_seq)) {
                        retried = true;
                        goto retry_power_get;
                    }
                    return error;
                }
            } else {
                bool recovery_in_flight;
                int action;

                smp_rmb();
                recovery_in_flight =
                    nv_rs_pci_pm_runtime_err_pending(p) ||
                    atomic_read(&p->pm_runtime_err_seq) != err_seq ||
                    atomic_read(&p->pm_runtime_err_done_seq) != done_seq;
                action = nv_rs_pci_pm_runtime_disabled_action(
                    recovery_in_flight, retried,
                    atomic_read(&p->pm_runtime_err_stopping) != 0);
                if (action == NV_RS_PM_DISABLED_RETRY) {
                    retried = true;
                    goto retry_power_get;
                }
                if (action < 0)
                    return action;
                pm_runtime_get_noresume(dev);
            }
        }
#else
        if (pm_runtime_enabled(dev)) {
            error = pm_runtime_resume_and_get(dev);
            if (error)
                return error;
        } else {
            pm_runtime_get_noresume(dev);
        }
#endif
    } else {
        pm_runtime_get_noresume(dev);
    }

    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        error = -ENODEV;
    else if (READ_ONCE(p->pdev->current_state) != PCI_D0 || !pci_is_enabled(p->pdev))
        error = -EIO;
    mutex_unlock(&p->access);

    if (error)
        pm_runtime_put_noidle(dev);
    return error;
}

void nv_rs_pci_power_put(struct nv_rs_pci *p)
{
    /* A synchronous operation must not invoke an idle callback while it holds
     * the GPU operation mutex. The lifecycle owner controls idle scheduling. */
    pm_runtime_put_noidle(&p->pdev->dev);
}

int nv_rs_pci_dev_power_get_if_active(struct pci_dev *pdev)
{
    if (!pdev)
        return -ENODEV;
#ifdef NV_RS_PM_GET_IF_ACTIVE_HAS_IGN_USAGE
    return pm_runtime_get_if_active(&pdev->dev, true);
#else
    return pm_runtime_get_if_active(&pdev->dev);
#endif
}

bool nv_rs_pci_dev_pm_may_need_wake(struct pci_dev *pdev)
{
#ifdef CONFIG_PM
    struct nv_rs_pci *p;
    bool recovering = false;

    if (!pdev)
        return false;
    if (pm_runtime_enabled(&pdev->dev))
        return true;
    p = nv_rs_pci_get_by_pdev(pdev);
    if (p) {
        recovering = nv_rs_pci_pm_runtime_err_pending(p);
        smp_rmb();
        recovering = recovering || pm_runtime_enabled(&pdev->dev);
        nv_rs_pci_put(p);
    }
    return recovering;
#else
    (void)pdev;
    return false;
#endif
}

void nv_rs_pci_dev_power_put_autosuspend(struct pci_dev *pdev)
{
    if (!pdev)
        return;
    pm_runtime_mark_last_busy(&pdev->dev);
    pm_runtime_put_autosuspend(&pdev->dev);
}

void nv_rs_pci_power_put_autosuspend(struct nv_rs_pci *p)
{
    if (!p || !p->pdev)
        return;
    nv_rs_pci_dev_power_put_autosuspend(p->pdev);
}

void nv_rs_pci_power_get_noresume(struct nv_rs_pci *p)
{
    if (!p || !p->pdev)
        return;
    pm_runtime_get_noresume(&p->pdev->dev);
}
#endif

#ifndef NV_RS_PCI_HOST_FIXTURE
/* The caller has a reference to `p` for the call. The hold takes none: the unbind retires every
 * hold before the binding gives up its own reference, so an active hold's `pci` is always valid. */
int nv_rs_pci_pm_hold_acquire(struct nv_rs_pci *p, struct nv_rs_pci_pm_hold *hold)
{
    unsigned long flags;
    int error;

    if (!p || !hold)
        return -EINVAL;
    INIT_LIST_HEAD(&hold->node);
    hold->pci = NULL;
    hold->active = false;
    error = nv_rs_pci_power_get(p);
    if (error)
        return error;
    spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
    if (p->pm_holds_retired) {
        spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
        nv_rs_pci_power_put(p);
        return -ENODEV;
    }
    hold->pci = p;
    hold->active = true;
    list_add_tail(&hold->node, &p->pm_holds);
    spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
    return 0;
}

void nv_rs_pci_pm_hold_release(struct nv_rs_pci_pm_hold *hold)
{
    unsigned long flags;

    if (!hold)
        return;
    spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
    if (hold->active && hold->pci) {
        /* Under the lock (it only queues the suspend): the unbind takes it to retire the holds,
         * so this reference is back before the PCI device can be bound again. */
        nv_rs_pci_power_put_autosuspend(hold->pci);
        hold->active = false;
        hold->pci = NULL;
        list_del_init(&hold->node);
    }
    spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
}

void nv_rs_pci_pm_holds_retire_all(struct nv_rs_pci *p)
{
    struct nv_rs_pci_pm_hold *hold, *tmp;
    unsigned long flags;

    if (!p)
        return;
    spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
    p->pm_holds_retired = true;
    if (!list_empty(&p->live_node))
        list_del_init(&p->live_node);
    list_for_each_entry_safe(hold, tmp, &p->pm_holds, node) {
        hold->active = false;
        hold->pci = NULL;
        list_del_init(&hold->node);
        nv_rs_pci_power_put(p);
    }
    spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
}
#endif

void nv_rs_pci_mark_removed(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    WRITE_ONCE(p->removed, true);
    /* Record quiescence while this binding still owns the function. */
    if (p->retained_dma && !p->removed_dma_drained && !pci_dev_is_disconnected(p->pdev)) {
        int error = nv_rs_pci_quiesce_function(p->pdev);
        WRITE_ONCE(p->removed_dma_drained, !error);
        if (error)
            dev_warn(&p->pdev->dev, "Retained DMA drain failed during removal (%d); this PCI function remains pinned, and unbind alone did not drain DMA\n", error);
    }
    mutex_unlock(&p->access);
#ifndef NV_RS_PCI_HOST_FIXTURE
    nv_rs_pci_pm_runtime_err_stop(p);
#endif
}
/* Probe holds the device lock and the PCI core has resumed the function.
 * Give an earlier binding its drain opportunity before taking BAR0 or
 * changing the device's resources. Its worker still owns DMA teardown. */
static int nv_rs_pci_recover_retained(struct pci_dev *pdev)
{
    struct nv_rs_pci *old;
    int error = 0;

    mutex_lock(&retained_lock);
    for (old = retained_pci; old; old = old->next_retained) {
        if (old->pdev == pdev) {
            if (!nv_rs_pci_get(old)) {
                mutex_unlock(&retained_lock);
                return -EAGAIN;
            }
            break;
        }
    }
    mutex_unlock(&retained_lock);
    if (!old)
        return 0;

    mutex_lock(&old->access);
    if (!old->removed)
        error = -EBUSY;
    else if (!old->removed_dma_drained && !pci_dev_is_disconnected(pdev)) {
        error = nv_rs_pci_quiesce_function(old->pdev);
        if (!error)
            WRITE_ONCE(old->removed_dma_drained, true);
    }
    mutex_unlock(&old->access);
    nv_rs_pci_put(old);
    return error ? error : -EAGAIN;
}
int nv_rs_pci_open(struct pci_dev *pdev, struct nv_rs_pci **out)
{
    struct nv_rs_pci *p;
    int error;
    if (!out) return -EINVAL;
    *out = NULL;
    /* Refuse to steal hardware from another driver or open unclaimed BARs. */
    if (!pdev || !pdev->driver || strcmp(pdev->driver->name, "nvidia_rs"))
        return -EPERM;
#ifdef NV_RS_PCI_TEST_EDU
    /* Guest-test build only. Production never admits this emulated device. */
    if (pdev->vendor != 0x1234 || pdev->device != 0x11e8) return -ENODEV;
#else
    if (pdev->vendor != 0x10de || (pdev->class >> 16) != PCI_BASE_CLASS_DISPLAY ||
        (((pdev->class >> 8) & 0xff) != 0 && ((pdev->class >> 8) & 0xff) != 2))
        return -ENODEV;
#endif
    error = nv_rs_pci_recover_retained(pdev);
    if (error) return error;
    if (!(pci_resource_flags(pdev, 0) & IORESOURCE_MEM) ||
        !pci_resource_start(pdev, 0) || pci_resource_len(pdev, 0) < 0xa04)
        return -ENXIO;
#if (!defined(NV_RS_PCI_HOST_FIXTURE) || defined(NV_RS_PCI_TEST_REBAR)) && !defined(NV_RS_PCI_TEST_EDU)
    /* Unlock Resizable BAR1 automatically (enabled by default, no GeForce/product-tier gate).
     * Mirrors Linux PCI ReBAR expansion before pci_enable_device_mem() / BAR1 mapping,
     * but refuses to disable PCI_COMMAND_MEMORY or release BAR1 when the GPU is the primary
     * boot display device or a child resource (e.g. simpledrm/efifb framebuffer) claims BAR1/BAR3. */
    if (enable_resizable_bar) {
        bool skip_rebar = false;
        bool sriov_layout_err = false;
#if !defined(NV_RS_PCI_HOST_FIXTURE)
        int reveal_target = nv_rs_sriov_is_verified_reveal_target(pdev);

        skip_rebar = pdev->is_physfn || reveal_target > 0;
#ifdef CONFIG_PCI_ATS
        if (pdev->sriov != NULL)
            skip_rebar = true;
#endif
        if (!skip_rebar && reveal_target < 0) {
            sriov_layout_err = true;
            dev_warn(&pdev->dev,
                     "nvidia_rs: failed to read GA10x SR-IOV capability layout (%d); skipping BAR1 ReBAR expansion\n",
                     reveal_target);
        }
#endif
        if (sriov_layout_err) {
            /* Layout verification failed transiently on a matched GA10x target;
             * avoid growing BAR1 into bridge window space that VF BARs may need. */
        } else if (skip_rebar) {
#if !defined(NV_RS_PCI_HOST_FIXTURE)
            const int bar1 = nv_rs_pci_bar_index(pdev, 1);
            const int bar3 = nv_rs_pci_bar_index(pdev, 2);
            const int target_bar1_size = 8; /* 256 MiB (1 MiB << 8) */
            bool had_bar1 = nv_rs_pci_bar_is_assigned(pdev, bar1);
            resource_size_t bar1_len = had_bar1 ? pci_resource_len(pdev, bar1) : 0;
            int old_size = bar1_len ? pci_rebar_bytes_to_size(bar1_len) : -1;
            u64 possible_sizes = bar1_len ? pci_rebar_get_possible_sizes(pdev, bar1) : 0;
            bool target_supported = (possible_sizes & BIT_ULL(target_bar1_size)) != 0;
            struct pci_host_bridge *host = pci_find_host_bridge(pdev->bus);
            bool active_vfs = false;

#ifdef CONFIG_PCI_IOV
            if (pdev->is_physfn && pci_num_vf(pdev) > 0)
                active_vfs = true;
#endif
            if (active_vfs) {
                pr_info("nvidia_rs: %s: PF has enabled VFs on rebind; preserving existing PCI BAR/bridge layout\n",
                        pci_name(pdev));
            } else {
#ifdef CONFIG_PCI_IOV
                struct nv_rs_vf_bar_snap vf_snaps[PCI_SRIOV_NUM_BARS];
                bool any_vf_populated = nv_rs_pci_capture_vf_bar_snaps(pdev, vf_snaps);
                bool vf_bars_assigned = any_vf_populated;
                int vf_idx;

                /* Firmware that already placed every VF BAR beside a large BAR1 leaves
                 * nothing for a shrink to free, and the shrink costs the peer BAR1 window. */
                for (vf_idx = 0; vf_idx < PCI_SRIOV_NUM_BARS; vf_idx++)
                    if (vf_snaps[vf_idx].populated &&
                        !nv_rs_pci_bar_is_assigned(pdev, PCI_IOV_RESOURCES + vf_idx))
                        vf_bars_assigned = false;
#else
                const bool vf_bars_assigned = false;
#endif
                pr_info("nvidia_rs: %s: skipping BAR1 ReBAR expansion on SR-IOV PF/target device to preserve VF BAR1/BAR3 bridge windows\n",
                        pci_name(pdev));

                if (vf_bars_assigned) {
                    dev_info(&pdev->dev,
                             "nvidia_rs: SR-IOV VF BARs already assigned; keeping firmware BAR1 size\n");
                } else if (had_bar1 &&
                    old_size > target_bar1_size &&
                    target_supported &&
                    (!host || !host->preserve_config)) {
                    if (nv_rs_pci_is_primary_display(pdev) ||
                        pdev->resource[bar1].child != NULL ||
                        pdev->resource[bar3].child != NULL) {
                        dev_info(&pdev->dev,
                                 "nvdriver: skipping SR-IOV BAR1 shrink on active primary/framebuffer GPU\n");
                    } else {
                        u16 cmd = 0;
                        int r;
                        struct resource orig_bar1 = pdev->resource[bar1];
                        struct resource orig_bar3 = pdev->resource[bar3];
                        bool release_bar3 = nv_rs_pci_bar_is_assigned(pdev, bar3);
                        bool resized = false;
                        bool bars_ok;

                        if (pci_read_config_word(pdev, PCI_COMMAND, &cmd) != PCIBIOS_SUCCESSFUL) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: failed to read PCI_COMMAND; skipping SR-IOV BAR1 shrink\n");
                        } else if (pci_write_config_word(pdev, PCI_COMMAND,
                                                         cmd & ~PCI_COMMAND_MEMORY) != PCIBIOS_SUCCESSFUL) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: failed to disable PCI_COMMAND_MEMORY; skipping SR-IOV BAR1 shrink\n");
                        } else {
                            pci_release_resource(pdev, bar1);
                            if (release_bar3)
                                pci_release_resource(pdev, bar3);
#if defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
                            r = pci_resize_resource(pdev, bar1, target_bar1_size, 0);
#else
                            r = pci_resize_resource(pdev, bar1, target_bar1_size);
#endif
                            if (r == 0)
                                resized = true;
                            /* Reassign only this PF's moved BARs so sibling devices and
                             * unassigned VF BARs are not disturbed during shrink; restore
                             * any VF BAR metadata that pci_resize_resource() may have cleared. */
                            nv_rs_pci_reassign_moved_bars(pdev, bar1, bar3, release_bar3);
#ifdef CONFIG_PCI_IOV
                            nv_rs_pci_restore_cleared_vf_bars(pdev, vf_snaps);
#endif
                            bars_ok = nv_rs_pci_bar_is_assigned(pdev, 0) &&
                                      nv_rs_pci_bar_is_assigned(pdev, bar1) &&
                                      (!release_bar3 || nv_rs_pci_bar_is_assigned(pdev, bar3));
                            if (!bars_ok) {
                                /* Linux 6.18+ can zero a BAR's flags on failed assignment;
                                 * restore saved resource metadata before rollback reassignment. */
                                if (release_bar3)
                                    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar3, &orig_bar3);
                                if (resized) {
                                    int restore_rc;
#if !defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) && LINUX_VERSION_CODE < KERNEL_VERSION(6, 19, 0)
                                    /* The 3-argument pci_resize_resource() returns -EBUSY if
                                     * BAR1 is currently assigned; release moved BARs first. */
                                    if (pdev->resource[bar1].parent != NULL)
                                        pci_release_resource(pdev, bar1);
                                    if (release_bar3 && pdev->resource[bar3].parent != NULL)
                                        pci_release_resource(pdev, bar3);
#endif
                                    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar1, &orig_bar1);
#if defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
                                    restore_rc = pci_resize_resource(pdev, bar1, old_size, 0);
#else
                                    restore_rc = pci_resize_resource(pdev, bar1, old_size);
#endif
                                    if (restore_rc != 0)
                                        dev_warn(&pdev->dev,
                                                 "nvidia_rs: failed to restore original BAR1 size (%d)\n",
                                                 restore_rc);
                                    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar1, &orig_bar1);
                                    if (release_bar3)
                                        nv_rs_pci_restore_cleared_bar_metadata(pdev, bar3, &orig_bar3);
                                } else {
                                    nv_rs_pci_restore_cleared_bar_metadata(pdev, bar1, &orig_bar1);
                                }
                                nv_rs_pci_reassign_moved_bars(pdev, bar1, bar3, release_bar3);
#ifdef CONFIG_PCI_IOV
                                nv_rs_pci_restore_cleared_vf_bars(pdev, vf_snaps);
#endif
                                bars_ok = nv_rs_pci_bar_is_assigned(pdev, 0) &&
                                          nv_rs_pci_bar_is_assigned(pdev, bar1) &&
                                          (!release_bar3 || nv_rs_pci_bar_is_assigned(pdev, bar3));
                            }
                            if (!bars_ok) {
                                dev_err(&pdev->dev,
                                        "nvidia_rs: required PF BAR remained unassigned after SR-IOV BAR1 shrink recovery (rc=%d); failing probe\n",
                                        r);
                                return -ENOSPC;
                            }
                            if (pci_write_config_word(pdev, PCI_COMMAND, cmd) != PCIBIOS_SUCCESSFUL) {
                                dev_err(&pdev->dev,
                                        "nvidia_rs: failed to restore PCI_COMMAND (0x%04x) after SR-IOV BAR1 shrink; failing probe\n",
                                        cmd);
                                return -EIO;
                            }
                            if (resized &&
                                pci_resource_len(pdev, bar1) == ((resource_size_t)1ULL << (target_bar1_size + 20))) {
                                pr_info("nvidia_rs: %s: shrank PF BAR1 to 256 MiB for SR-IOV (rc=%d)\n",
                                        pci_name(pdev), r);
                            } else {
                                dev_warn(&pdev->dev,
                                         "nvidia_rs: SR-IOV BAR1 shrink rolled back to %llu MiB (rc=%d)\n",
                                         (unsigned long long)(pci_resource_len(pdev, bar1) >> 20), r);
                            }
                        }
                    }
                }
#ifdef CONFIG_PCI_IOV
                if (pdev->is_physfn && pdev->bus && pdev->bus->self) {
                    struct pci_dev *bridge = pdev->bus->self;
                    int sriov_cap = pci_find_ext_capability(pdev, PCI_EXT_CAP_ID_SRIOV);
                    u16 total_vfs = (u16)pci_sriov_get_totalvfs(pdev);
                    bool need_mem = false;
                    bool need_pref = false;
                    int iov_idx;

                    if (sriov_cap && total_vfs > 0) {
                        for (iov_idx = 0; iov_idx < PCI_SRIOV_NUM_BARS; iov_idx++) {
                            if (!vf_snaps[iov_idx].populated)
                                continue;
                            if (nv_rs_pci_bar_is_assigned(pdev, PCI_IOV_RESOURCES + iov_idx))
                                continue;
                            if (vf_snaps[iov_idx].flags & IORESOURCE_PREFETCH)
                                need_pref = true;
                            else if (vf_snaps[iov_idx].flags & IORESOURCE_MEM)
                                need_mem = true;
                        }
                        if (!any_vf_populated) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: SR-IOV PF has no VF BAR resources populated by PCI core; "
                                     "VF enablement requires PCI core SR-IOV initialization during bring-up\n");
                        }
                    }
                    if (need_mem || need_pref) {
                        if (host && host->preserve_config) {
                            pr_warn("nvidia_rs: %s: unassigned SR-IOV VF BARs (mem=%d pref=%d) cannot be repaired while host bridge preserve_config is set\n",
                                    pci_name(pdev), need_mem ? 1 : 0, need_pref ? 1 : 0);
                        } else if (nv_rs_pci_is_primary_display(pdev) ||
                                   pdev->resource[bar1].child != NULL ||
                                   pdev->resource[bar3].child != NULL) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: unassigned SR-IOV VF BARs (mem=%d pref=%d) skipped on active primary/framebuffer GPU\n",
                                     need_mem ? 1 : 0, need_pref ? 1 : 0);
                        } else {
                            bool had_bar1_before = nv_rs_pci_bar_is_assigned(pdev, bar1);
                            bool had_bar3_before = nv_rs_pci_bar_is_assigned(pdev, bar3);
                            unsigned int pending_mem = 0;
                            unsigned int pending_pref = 0;

                            /* Assign only this PF's own unassigned VF BARs into existing
                             * free space on pdev->bus via pci_assign_resource(); never
                             * touch sibling devices, subordinate buses, or bridge windows. */
                            for (iov_idx = 0; iov_idx < PCI_SRIOV_NUM_BARS; iov_idx++) {
                                int resno = PCI_IOV_RESOURCES + iov_idx;
                                int assign_rc;

                                if (!vf_snaps[iov_idx].populated ||
                                    nv_rs_pci_bar_is_assigned(pdev, resno))
                                    continue;
                                assign_rc = pci_assign_resource(pdev, resno);
                                if (assign_rc != 0 || !nv_rs_pci_bar_is_assigned(pdev, resno)) {
                                    /* Restore cleared VF BAR metadata so a subsequent probe
                                     * can still see and retry the unassigned VF BAR. */
                                    nv_rs_pci_restore_cleared_vf_bars(pdev, vf_snaps);
                                    if (vf_snaps[iov_idx].flags & IORESOURCE_PREFETCH)
                                        pending_pref++;
                                    else if (vf_snaps[iov_idx].flags & IORESOURCE_MEM)
                                        pending_mem++;
                                }
                            }

                            if (!nv_rs_pci_bar_is_assigned(pdev, 0) ||
                                (had_bar1_before && !nv_rs_pci_bar_is_assigned(pdev, bar1)) ||
                                (had_bar3_before && !nv_rs_pci_bar_is_assigned(pdev, bar3))) {
                                dev_err(&pdev->dev,
                                        "nvidia_rs: required PF BAR became unassigned during VF BAR assignment; failing probe\n");
                                return -ENOSPC;
                            }

                            if (pending_mem > 0 || pending_pref > 0) {
                                dev_warn(&pdev->dev,
                                         "nvidia_rs: %u non-prefetch / %u prefetch SR-IOV VF BAR(s) still unassigned in bridge %s windows; "
                                         "deferring occupied bridge-window resize until PCI hierarchy is quiesced\n",
                                         pending_mem, pending_pref, pci_name(bridge));
                            }
                        }
                    }
                }
#endif
            }
#endif
        } else {
            const int bar1 = nv_rs_pci_bar_index(pdev, 1);
            const int bar3 = nv_rs_pci_bar_index(pdev, 2);
            resource_size_t bar1_len = pci_resource_len(pdev, bar1);
            unsigned long sizes = bar1_len ? pci_rebar_get_possible_sizes(pdev, bar1) : 0;
            if (sizes != 0) {
                int requested = fls(sizes) - 1;
                int old_size = pci_rebar_bytes_to_size(bar1_len);
                struct pci_host_bridge *host = pci_find_host_bridge(pdev->bus);
                if (old_size >= 0 && requested > old_size && (!host || !host->preserve_config)) {
                    if (nv_rs_pci_is_primary_display(pdev) ||
                        pdev->resource[bar1].child != NULL ||
                        pdev->resource[bar3].child != NULL) {
                        dev_info(&pdev->dev,
                                 "nvdriver: skipping BAR1 ReBAR resize on active primary/framebuffer GPU\n");
                    } else {
                        u16 cmd = 0;
                        int r;
                        struct resource orig_bar1 = pdev->resource[bar1], orig_bar3 = pdev->resource[bar3];
                        bool release_bar3 = pci_resource_len(pdev, bar3) != 0 &&
                                            !(pci_resource_flags(pdev, bar3) & IORESOURCE_UNSET);
                        bool resized = false;

                        if (pci_read_config_word(pdev, PCI_COMMAND, &cmd) != PCIBIOS_SUCCESSFUL) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: failed to read PCI_COMMAND; skipping BAR1 ReBAR resize\n");
                        } else if (pci_write_config_word(pdev, PCI_COMMAND,
                                                         cmd & ~PCI_COMMAND_MEMORY) != PCIBIOS_SUCCESSFUL) {
                            dev_warn(&pdev->dev,
                                     "nvidia_rs: failed to disable PCI_COMMAND_MEMORY; skipping BAR1 ReBAR resize\n");
                        } else {
                            pci_release_resource(pdev, bar1);
                            if (release_bar3)
                                pci_release_resource(pdev, bar3);
                            for (;;) {
#if defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
                                r = pci_resize_resource(pdev, bar1, requested, 0);
#else
                                r = pci_resize_resource(pdev, bar1, requested);
#endif
                                if (r == 0) {
                                    resized = (requested != old_size);
                                    break;
                                }
                                if (r == -ENOSPC && requested > old_size) {
                                    clear_bit(requested, &sizes);
                                    if (sizes == 0)
                                        break;
                                    requested = fls(sizes) - 1;
                                    if (requested <= old_size)
                                        break;
                                    continue;
                                }
                                break;
                            }
                            if (resized)
                                nv_rs_pci_set_saved_rebar_size(&orig_bar1, requested);
                            nv_rs_pci_assign_rebar_resources(pdev, bar1, &orig_bar1, bar3, &orig_bar3);
                            if ((pci_resource_flags(pdev, bar1) & IORESOURCE_UNSET) ||
                                (release_bar3 && (pci_resource_flags(pdev, bar3) & IORESOURCE_UNSET))) {
                                if (resized) {
#if !defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) && LINUX_VERSION_CODE < KERNEL_VERSION(6, 19, 0)
                                    /* The 3-argument pci_resize_resource() returns -EBUSY if
                                     * BAR1 is currently assigned; release moved BARs first. */
                                    if (!(pci_resource_flags(pdev, bar1) & IORESOURCE_UNSET))
                                        pci_release_resource(pdev, bar1);
                                    if (release_bar3 && !(pci_resource_flags(pdev, bar3) & IORESOURCE_UNSET))
                                        pci_release_resource(pdev, bar3);
#endif
#if defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
                                    r = pci_resize_resource(pdev, bar1, old_size, 0);
#else
                                    r = pci_resize_resource(pdev, bar1, old_size);
#endif
                                    /* A reset BAR1 must come back at the size the ReBAR register holds. */
                                    if (r == 0)
                                        nv_rs_pci_set_saved_rebar_size(&orig_bar1, old_size);
                                    else
                                        dev_warn(&pdev->dev,
                                                 "nvdriver: failed to restore original BAR1 size (%d)\n", r);
                                    nv_rs_pci_assign_rebar_resources(pdev, bar1, &orig_bar1, bar3, &orig_bar3);
                                }
                                if (pci_resource_flags(pdev, bar1) & IORESOURCE_UNSET)
                                    dev_warn(&pdev->dev,
                                             "nvdriver: BAR1 remained unassigned after ReBAR resize attempt\n");
                            }
                            if (pci_write_config_word(pdev, PCI_COMMAND, cmd) != PCIBIOS_SUCCESSFUL) {
                                dev_err(&pdev->dev,
                                        "nvidia_rs: failed to restore PCI_COMMAND (0x%04x) after BAR1 ReBAR resize; failing probe\n",
                                        cmd);
                                return -EIO;
                            }
                        }
                    }
                }
            }
        }
    }
#endif
    p = kzalloc(sizeof(*p), GFP_KERNEL);
    if (!p) return -ENOMEM;
    p->pdev = pci_dev_get(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) goto fail_reference;
    error = pci_request_region(pdev, 0, "nvidia_rs");
    if (error) goto fail_enable;
    p->length = pci_resource_len(pdev, 0);
    p->bar0_physical = pci_resource_start(pdev, 0);
    p->bar0 = pci_iomap(pdev, 0, 0);
    if (!p->bar0) { error = -ENOMEM; goto fail_region; }
    /* Matches original probe's conservative initial addressability. A chip/HAL
     * must request a proven wider mask before wider DMA addresses are used. */
    error = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
    if (error) goto fail_mapping;
    p->dma_bits = 32;
    /* as the original probe (620.73.04 nv-pci.c:1277): DMA segments of a scatterlist may be as long as the mapping needs */
    dma_set_max_seg_size(&pdev->dev, U32_MAX);
    nv_rs_pci_configure_relaxed_ordering(p);
    mutex_init(&p->access);
#if !defined(NV_RS_PCI_HOST_FIXTURE) && defined(CONFIG_PM)
    INIT_WORK(&p->pm_runtime_err_work, nv_rs_pci_pm_runtime_err_work_fn);
    mutex_init(&p->pm_runtime_err_lock);
    atomic_set(&p->pm_runtime_err_stopping, 0);
    atomic_set(&p->pm_runtime_err_seq, 0);
    atomic_set(&p->pm_runtime_err_done_seq, 0);
    p->pm_runtime_err_can_retry = NULL;
#endif
#ifndef NV_RS_PCI_HOST_FIXTURE
    INIT_LIST_HEAD(&p->live_node);
    INIT_LIST_HEAD(&p->pm_holds);
    p->pm_holds_retired = false;
#endif
    raw_spin_lock_init(&p->timer_irq);
    raw_spin_lock_init(&p->fifo_irq);
    raw_spin_lock_init(&p->fifo_context_irq);
    raw_spin_lock_init(&p->pmu_mutex_irq);
    raw_spin_lock_init(&p->pmu_dmem_irq);
    mutex_init(&p->mmu_invalidate_lock);
    kref_init(&p->refs);
#ifndef NV_RS_PCI_HOST_FIXTURE
    {
        unsigned long flags;

        spin_lock_irqsave(&nv_rs_pci_pm_hold_lock, flags);
        list_add_tail(&p->live_node, &nv_rs_pci_live_list);
        spin_unlock_irqrestore(&nv_rs_pci_pm_hold_lock, flags);
    }
#endif
    *out = p;
    return 0;
fail_mapping:
    pci_iounmap(pdev, p->bar0);
fail_region:
    pci_release_region(pdev, 0);
fail_enable:
    pci_disable_device(pdev);
fail_reference:
    pci_dev_put(p->pdev);
    kfree(p);
    return error;
}
int nv_rs_pci_negotiate_dma(struct nv_rs_pci *p, unsigned int bits)
{
    int error;
    if (!p || bits < 32 || bits > 64) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->dma_users && bits != p->dma_bits) error = -EBUSY;
    else {
        error = dma_set_mask_and_coherent(&p->pdev->dev, DMA_BIT_MASK(bits));
        if (!error) p->dma_bits = bits;
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_dma_acquire(struct nv_rs_pci *p, unsigned int bits)
{
    int error = 0;
    if (!p || bits < 32 || bits > 64) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->dma_users == UINT_MAX) error = -EOVERFLOW;
    else if (p->dma_users && p->dma_bits != bits) error = -EBUSY;
    else {
        if (p->dma_bits != bits)
            error = dma_set_mask_and_coherent(&p->pdev->dev, DMA_BIT_MASK(bits));
        if (!error) { p->dma_bits = bits; p->dma_users++; }
    }
    mutex_unlock(&p->access);
    return error;
}
/* Raises the device's streaming DMA mask (dma_map_page and friends) while DMA leases exist. The coherent mask and the
 * lease width (dma_bits) stay as they are: every DMA context and coherent allocation made under the narrower width,
 * and every later 32-bit lease, keep working, and a streaming address handed out under the old mask stays valid under
 * the wider one. A GPU's probe keeps a 32-bit lease for its lifetime; with the streaming mask left at 32 bits every
 * client page above 4 GiB that the DMA API maps for the GPU is bounced through swiotlb (the GPU's writes never reach
 * the page the CPU reads), or behind a translating IOMMU takes its IOVA from the 4 GiB below the mask until that runs
 * out. Never lowers the mask. Says so in the kernel log when it raises it, and once per device when it cannot (the
 * per-page callers have no way to report it). */
int nv_rs_pci_widen_dma(struct nv_rs_pci *p, unsigned int bits)
{
    int error = 0;
    if (!p || bits < 32 || bits > 64) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (dma_get_mask(&p->pdev->dev) < DMA_BIT_MASK(bits)) {
        error = dma_set_mask(&p->pdev->dev, DMA_BIT_MASK(bits));
        if (!error)
            dev_info(&p->pdev->dev,
                     "streaming DMA mask raised to %u bits (DMA leases and the coherent mask stay at %u)\n",
                     bits, p->dma_bits);
        else if (!p->dma_widen_warned) {
            p->dma_widen_warned = true;
            dev_warn(&p->pdev->dev,
                     "streaming DMA mask not raised to %u bits (error %d): client pages stay limited to the old mask "
                     "(swiotlb bounce buffers, or a small IOVA space behind an IOMMU)\n", bits, error);
        }
    }
    mutex_unlock(&p->access);
    return error;
}
void nv_rs_pci_dma_release(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (!WARN_ON_ONCE(!p->dma_users)) p->dma_users--;
    mutex_unlock(&p->access);
}
void nv_rs_pci_advance_suspend_dma_gen(struct nv_rs_pci *p)
{
    mutex_lock(&p->access);
    p->suspend_dma_gen++;
    mutex_unlock(&p->access);
}

void nv_rs_pci_revoke_bus_master_for_suspend(struct nv_rs_pci *p)
{
    if (!p)
        return;
    mutex_lock(&p->access);
    p->suspend_dma_gen++;
    WRITE_ONCE(p->suspend_dma_revoked, true);
    if (!READ_ONCE(p->removed))
        pci_clear_master(p->pdev);
    mutex_unlock(&p->access);
}
bool nv_rs_pci_clear_suspend_dma_revoked(struct nv_rs_pci *p)
{
    bool was_revoked;
    if (!p)
        return false;
    mutex_lock(&p->access);
    was_revoked = p->suspend_dma_revoked;
    p->suspend_dma_gen++;
    WRITE_ONCE(p->suspend_dma_revoked, false);
    mutex_unlock(&p->access);
    return was_revoked;
}
bool nv_rs_pci_is_suspend_dma_revoked(struct nv_rs_pci *p)
{
    return p && READ_ONCE(p->suspend_dma_revoked);
}
u64 nv_rs_pci_suspend_dma_gen(struct nv_rs_pci *p)
{
    u64 generation;
    if (!p)
        return 0;
    mutex_lock(&p->access);
    generation = p->suspend_dma_gen;
    mutex_unlock(&p->access);
    return generation;
}
static int nv_rs_pci_bus_master_locked(struct nv_rs_pci *p, bool enable)
{
    int error = 0;

    if (nv_rs_pci_is_removed(p)) {
        error = -ENODEV;
    } else if (enable && READ_ONCE(p->suspend_dma_revoked)) {
        error = -EACCES;
    } else if (enable) {
        u16 cmd;

        /* Acquire the pin before enabling DMA. A failed readback can still
         * leave mastering enabled, so keep it through PCI lease retirement. */
        if (!p->dma_module_pin) {
            if (!try_module_get(THIS_MODULE))
                return -ENODEV;
            p->dma_module_pin = true;
            dev_info(&p->pdev->dev, "DMA ownership pins nvidia_rs; unbind this GPU before unloading\n");
        }
        pci_set_master(p->pdev);
        if (pci_read_config_word(p->pdev, PCI_COMMAND, &cmd) ||
            cmd == U16_MAX || !(cmd & PCI_COMMAND_MASTER))
            error = -EIO;
    } else {
        pci_clear_master(p->pdev);
        {
            u16 cmd = 0;
            if (pci_read_config_word(p->pdev, PCI_COMMAND, &cmd) != 0 ||
                cmd == U16_MAX || (cmd & PCI_COMMAND_MASTER) != 0) {
                error = -EIO;
            } else if (pci_is_pcie(p->pdev)) {
                u16 devsta = 0;
                unsigned int poll;
                int rc;
                for (poll = 0; poll < 500; poll++) {
                    if (pcie_capability_read_word(p->pdev, PCI_EXP_DEVSTA, &devsta) != 0)
                        break;
                    if (!(devsta & PCI_EXP_DEVSTA_TRPND))
                        break;
                    udelay(100);
                }
                rc = pcie_capability_read_word(p->pdev, PCI_EXP_DEVSTA, &devsta);
                if (rc != 0 || devsta == U16_MAX) {
                    error = -EIO;
                } else if ((devsta & PCI_EXP_DEVSTA_TRPND) != 0) {
                    error = -EBUSY;
                }
            }
        }
    }
    return error;
}
int nv_rs_pci_bus_master(struct nv_rs_pci *p, bool enable)
{
    int error;

    if (!p)
        return -EINVAL;
    mutex_lock(&p->access);
    error = nv_rs_pci_bus_master_locked(p, enable);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bus_master_disable_for_gen(struct nv_rs_pci *p, u64 expected_gen)
{
    int error = -ESTALE;

    if (!p)
        return -EINVAL;
    mutex_lock(&p->access);
    if (p->suspend_dma_gen == expected_gen)
        error = nv_rs_pci_bus_master_locked(p, false);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_save_state_master_disabled(struct pci_dev *pdev)
{
    u16 command;
    int error = -EIO;

    if (!pci_read_config_word(pdev, PCI_COMMAND, &command) &&
        command != U16_MAX && !(command & PCI_COMMAND_MASTER))
        error = pci_save_state(pdev);
    if (!error && (pdev->saved_config_space[PCI_COMMAND / 4] & PCI_COMMAND_MASTER))
        error = -EIO;
    if (error)
        pdev->state_saved = false;
    return error;
}

static int nv_rs_pci_quiesce_function(struct pci_dev *pdev)
{
    u16 command, status;

    if (!pci_is_pcie(pdev))
        return -ENODEV;
    pci_clear_master(pdev);
    if (pci_read_config_word(pdev, PCI_COMMAND, &command) ||
        command == U16_MAX || (command & PCI_COMMAND_MASTER))
        return -EIO;
    if (!pci_wait_for_pending_transaction(pdev))
        return NV_RS_FAIL("nvidia_rs", -ETIMEDOUT, "DMA transactions still pending after bus mastering was cleared");
    if (pcie_capability_read_word(pdev, PCI_EXP_DEVSTA, &status) ||
        status == U16_MAX || (status & PCI_EXP_DEVSTA_TRPND))
        return -EIO;
    return 0;
}

#ifndef NV_RS_PCI_TEST_EDU
/* The rule for each GPU family is in Rust, with the chip tables (ga10x_gsp.rs). */
extern bool nv_rs_gsp_after_reset_regs(u32 boot0, u32 boot42, u32 (*regs)[5]);
extern int nv_rs_gsp_after_reset(u32 boot0, u32 boot42, const u32 (*values)[5]);

/* 0 only if BAR0 shows no sign of a GSP-RM: WPR2 clear and the GSP RISC-V core not active, read once the GSP
 * falcon has halted and the GPU's own boot has completed, as stock waits after an FLR (gpuWaitForGfwBootComplete_TU102),
 * for at most `wait_ms`. -EOPNOTSUPP: no rule for this GPU. */
static int nv_rs_pci_gsp_state(struct pci_dev *pdev, void __iomem *bar0, const char *when,
                               unsigned int wait_ms)
{
    u32 boot0 = readl(bar0), boot42 = readl(bar0 + 0xa00), regs[5], v[5];
    unsigned int i, ms;
    int error;

    (void)when; /* the host fixtures compile the logs away */
    if (boot0 == U32_MAX) {
        dev_warn(&pdev->dev, "nvidia_rs: %s: BAR0 reads all ones\n", when);
        return -ENODEV;
    }
    if (!nv_rs_gsp_after_reset_regs(boot0, boot42, &regs))
        return -EOPNOTSUPP;
    for (ms = 0;; ms += 10) {
        for (i = 0; i < 5; ++i)
            v[i] = readl(bar0 + regs[i]);
        error = nv_rs_gsp_after_reset(boot0, boot42, &v);
        if (error != -EAGAIN || ms >= wait_ms)
            break;
        msleep(10);
    }
    dev_info(&pdev->dev, "nvidia_rs: %s: WPR2 hi 0x%08x, GSP core status 0x%08x, falcon 0x%08x, GFW boot 0x%08x: %s\n",
             when, v[3], v[4], v[0], v[2], error ? "GSP-RM may still run" : "no sign of GSP-RM");
    return error == -EAGAIN ? -ETIMEDOUT : error;
}

/* NV_PBUS_SW_SCRATCH(30), the same on Turing, Ampere and Ada (gpuReadPBusScratch_TU102). Bit 0 is stock's
 * GPU_RESET_REQUIRED (gpuSetResetScratchBit_GP100). Stock never clears it, and while it is set reports that the GPU
 * needs a reset, so it must not stay behind. */
#define NV_RS_PBUS_SW_SCRATCH30 0x1478
#define NV_RS_GPU_RESET_REQUIRED 0x1U

static bool nv_rs_pci_scratch_readable(u32 value)
{
    return value != U32_MAX && (value >> 20) != 0xbad;
}

static const char *nv_rs_pci_witness_result(u32 set, u32 after)
{
    if (!nv_rs_pci_scratch_readable(set) || !(set & NV_RS_GPU_RESET_REQUIRED))
        return "could not be set";
    if (!nv_rs_pci_scratch_readable(after))
        return "unreadable after the reset";
    return after & NV_RS_GPU_RESET_REQUIRED ? "survived" : "cleared";
}

/* Logs whether the FLR cleared the mark set before it, and takes back a mark that is ours. Only a log line: nobody has
 * verified that an FLR clears this register, so the release must not depend on it. */
static void nv_rs_pci_finish_witness(struct pci_dev *pdev, void __iomem *scratch, u32 before, u32 set)
{
    u32 after = pci_device_is_present(pdev) ? readl(scratch) : U32_MAX;
    const char *result = nv_rs_pci_witness_result(set, after);

    (void)result; /* the host fixtures compile the logs away */
    dev_info(&pdev->dev, "nvidia_rs: reset witness: %s (scratch 30: 0x%08x, set 0x%08x, after the reset 0x%08x)\n",
             result, before, set, after);
    if (!nv_rs_pci_scratch_readable(before) || (before & NV_RS_GPU_RESET_REQUIRED))
        return; /* not written */
    if (nv_rs_pci_scratch_readable(after)) {
        if (!(after & NV_RS_GPU_RESET_REQUIRED))
            return;
        /* Only our bit: the reset may have changed the others. */
        writel(after & ~NV_RS_GPU_RESET_REQUIRED, scratch);
        after = readl(scratch);
    }
    if (!nv_rs_pci_scratch_readable(after) || (after & NV_RS_GPU_RESET_REQUIRED))
        dev_warn(&pdev->dev, "nvidia_rs: the reset mark may still be set (scratch 30: 0x%08x): the stock driver would report that this GPU needs a reset\n",
                 after);
}

/* Function-level reset of a GPU without a driver. 0 only if the reset completed, the function then answers with bus
 * mastering off and no transaction pending, and BAR0 shows no sign of GSP-RM. That proves the reset only if WPR2 was
 * set before it; otherwise it is a consistency check, because the registers may have read the same before. The config
 * checks alone prove nothing: they held before the reset too, and firmware that survived would write to its old
 * addresses as soon as the next driver turns mastering on. FLR only: pci_reset_function() may fall back to a bus
 * reset. The caller holds the device lock (pci_dev_trylock()) and keeps the function runtime-resumed. */
int nv_rs_pci_flr_unbound(struct pci_dev *pdev)
{
    void __iomem *bar0, *scratch;
    u32 before, set;
    u16 pmcsr;
    int error;

    if (pdev->driver)
        return -EBUSY;
    if (pcie_reset_flr(pdev, true) || pci_resource_len(pdev, 0) < SZ_2M)
        return -EOPNOTSUPP;
    /* A refused resume leaves the function in D3hot; its state can only be saved and restored in D0. A function
     * without No_Soft_Reset loses it on the way there: nothing valid would be left to save. */
    if (pdev->pm_cap) {
        if (pci_read_config_word(pdev, pdev->pm_cap + PCI_PM_CTRL, &pmcsr) || pmcsr == U16_MAX)
            return -EIO;
        if ((pmcsr & PCI_PM_CTRL_STATE_MASK) && !(pmcsr & PCI_PM_CTRL_NO_SOFT_RESET))
            return -EOPNOTSUPP;
    }
    error = pci_set_power_state(pdev, PCI_D0);
    if (error)
        return error;
    pci_clear_master(pdev);
    error = pci_enable_device_mem(pdev);
    if (error)
        return error;
    bar0 = pci_iomap(pdev, 0, 0);
    if (!bar0) {
        error = -ENOMEM;
        goto disable;
    }
    /* A GPU that cannot be identified or has no rule is not reset. Any other state is what the reset is for. */
    error = nv_rs_pci_gsp_state(pdev, bar0, "before the FLR", 0);
    if (error == -ENODEV || error == -EOPNOTSUPP)
        goto unmap;
    error = nv_rs_pci_save_state_master_disabled(pdev);
    if (error)
        goto unmap;
    scratch = bar0 + NV_RS_PBUS_SW_SCRATCH30;
    before = readl(scratch);
    if (nv_rs_pci_scratch_readable(before) && !(before & NV_RS_GPU_RESET_REQUIRED))
        writel(before | NV_RS_GPU_RESET_REQUIRED, scratch);
    set = readl(scratch);
    error = pcie_reset_flr(pdev, false);
    pci_restore_state(pdev);
    if (!error)
        error = nv_rs_pci_quiesce_function(pdev);
    if (!error)
        error = nv_rs_pci_gsp_state(pdev, bar0, "after the FLR", 4000);
    nv_rs_pci_finish_witness(pdev, scratch, before, set);
unmap:
    pci_iounmap(pdev, bar0);
disable:
    pci_disable_device(pdev);
    return error;
}
#endif

static int nv_rs_pci_quiesce_dma_context(struct nv_rs_pci *p, bool retained)
{
    int error;

    if (!p)
        return -EINVAL;
    mutex_lock(&p->access);
    if (pci_dev_is_disconnected(p->pdev))
        error = 0;
    else if (p->removed) {
        mutex_unlock(&p->access);
        return retained ? nv_rs_pci_drain_removed_dma(p) : -ENODEV;
    } else {
        error = nv_rs_pci_quiesce_function(p->pdev);
        if (error && retained)
            nv_rs_pci_track_retained_dma_locked(p);
    }
    mutex_unlock(&p->access);
    return error;
}

int nv_rs_pci_quiesce_dma(struct nv_rs_pci *p)
{
    return nv_rs_pci_quiesce_dma_context(p, false);
}

int nv_rs_pci_quiesce_retained_dma(struct nv_rs_pci *p)
{
    return nv_rs_pci_quiesce_dma_context(p, true);
}

void nv_rs_pci_retain_removed_dma(struct nv_rs_pci *p)
{
    kref_get(&p->refs);
    mutex_lock(&p->access);
    nv_rs_pci_track_retained_dma_locked(p);
    mutex_unlock(&p->access);
}

void nv_rs_pci_retain_devinit_dma(struct nv_rs_pci *p)
{
    mutex_lock(&p->access);
    if (!p->devinit_dma_retained) {
        /* Devinit can inherit Bus Master. The first-open lease pins the module
         * until its PCI lease takes over responsibility for retained DMA. */
        if (!p->dma_module_pin) {
            __module_get(THIS_MODULE);
            p->dma_module_pin = true;
        }
        p->devinit_dma_retained = true;
        nv_rs_pci_track_retained_dma_locked(p);
        dev_warn(&p->pdev->dev, "Devinit DMA retained on this PCI function; unbind this function before unloading and verify Devinit DMA cleanup complete; unbind may not drain DMA\n");
    }
    mutex_unlock(&p->access);
}
int nv_rs_pci_drain_removed_dma(struct nv_rs_pci *p)
{
    int error = -EBUSY;

    if (!READ_ONCE(p->removed))
        return -EBUSY;
    if (READ_ONCE(p->removed_dma_drained) || pci_dev_is_disconnected(p->pdev))
        return 0;

    /* remove() can run under the device lock. Never wait for it here.
     * Retry only on the unbound function, excluding probe and removal. */
    if (device_trylock(&p->pdev->dev)) {
        if (!p->pdev->driver) {
            mutex_lock(&p->access);
            error = nv_rs_pci_quiesce_function(p->pdev);
            if (!error)
                WRITE_ONCE(p->removed_dma_drained, true);
            mutex_unlock(&p->access);
        }
        device_unlock(&p->pdev->dev);
    }
    return error;
}

int nv_rs_pci_function_present(struct nv_rs_pci *p, u32 domain, u32 bus,
                               u32 slot, u32 function, bool *present)
{
    struct pci_dev *target;
    int error = 0;
    if (!present) return -EINVAL;
    *present = false;
    /* Linux takes a signed int domain, an 8-bit bus and PCI_DEVFN(slot,fn).
     * Validate before casts/macros: malformed addresses must never alias a BDF. */
    if (!p || domain > INT_MAX || bus > 255 || slot > 31 || function > 7)
        return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else {
        target = pci_get_domain_bus_and_slot((int)domain, bus,
                                             PCI_DEVFN(slot, function));
        if (target) {
            *present = !pci_dev_is_disconnected(target);
            pci_dev_put(target);
        }
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_read_config32(struct nv_rs_pci *p, u32 domain, u32 bus,
                           u32 slot, u32 function, u32 offset, u32 *value)
{
    struct pci_dev *target;
    int error = 0;
    u32 result = 0;
    if (!value) return -EINVAL;
    *value = 0;
    if (!p || domain > INT_MAX || bus > 255 || slot > 31 || function > 7 ||
        (offset & 3)) return -EINVAL;
    if (offset > 0xffc) return -ERANGE;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) { error = -ENODEV; goto unlock; }
    target = pci_get_domain_bus_and_slot((int)domain, bus, PCI_DEVFN(slot, function));
    if (!target) { error = -ENOENT; goto unlock; }
    if (pci_dev_is_disconnected(target)) error = -ENODEV;
    else if (pci_read_config_dword(target, offset, &result) != PCIBIOS_SUCCESSFUL)
        error = -EIO;
    else *value = result;
    pci_dev_put(target);
unlock:
    mutex_unlock(&p->access);
    return error;
}
static int nv_rs_pci_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->length < 4 || offset > p->length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar0 + offset);
    else *value = readl(p->bar0 + offset);
    mutex_unlock(&p->access);
    return error;
}
/* Direct bring-up only: map the first `bytes` of the BAR2 aperture (PCI
 * resource 3 on these GPUs). Uncached, not write-combined, so no flush is
 * needed after a store. The mapping is dropped by unmap or with the lease. */
int nv_rs_pci_bar2_map(struct nv_rs_pci *p, u64 bytes)
{
    if (!p || !bytes || (bytes & 0xfff)) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    int error = 0;
    int bar3 = nv_rs_pci_bar_index(p->pdev, 2);
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->bar2) error = -EBUSY;
    else if (!(pci_resource_flags(p->pdev, bar3) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, bar3) || pci_resource_len(p->pdev, bar3) < bytes)
        error = -ENXIO;
    else {
        p->bar2 = pci_iomap(p->pdev, bar3, bytes);
        if (!p->bar2) error = -ENOMEM;
        else p->bar2_length = bytes;
    }
    mutex_unlock(&p->access);
    return error;
#endif
}
void nv_rs_pci_bar2_unmap(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (p->bar2) pci_iounmap(p->pdev, p->bar2);
    p->bar2 = NULL;
    p->bar2_length = 0;
    mutex_unlock(&p->access);
}
static int nv_rs_pci_bar2_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (!p->bar2) error = -ENXIO;
    else if (p->bar2_length < 4 || offset > p->bar2_length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar2 + offset);
    else *value = readl(p->bar2 + offset);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar2_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_bar2_access(p, offset, value, false);
}
int nv_rs_pci_bar2_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_bar2_access(p, offset, &value, true);
}
/* Direct bring-up only: the BAR1 aperture (resource 1, or 2 after a 64-bit BAR0).
 * `bytes` reports its PCI size. `map` maps `bytes` of it from `offset`,
 * uncached like the BAR2 window; accesses are relative to that window. The
 * mapping is dropped by unmap or with the lease. */
int nv_rs_pci_bar1_bytes(struct nv_rs_pci *p, u64 *bytes)
{
    if (!p || !bytes) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    if (!(pci_resource_flags(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) & IORESOURCE_MEM) || !pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)))
        return -ENXIO;
    *bytes = pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1));
    return 0;
#endif
}
int nv_rs_pci_bar1_map(struct nv_rs_pci *p, u64 offset, u64 bytes)
{
    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    int error = 0;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->bar1) error = -EBUSY;
    else if (!(pci_resource_flags(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) || pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) < bytes ||
             offset > pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) - bytes)
        error = -ENXIO;
    else {
        p->bar1 = pci_iomap_range(p->pdev, nv_rs_pci_bar_index(p->pdev, 1), offset, bytes);
        if (!p->bar1) error = -ENOMEM;
        else p->bar1_length = bytes;
    }
    mutex_unlock(&p->access);
    return error;
#endif
}
void nv_rs_pci_bar1_unmap(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (p->bar1) pci_iounmap(p->pdev, p->bar1);
    p->bar1 = NULL;
    p->bar1_length = 0;
    mutex_unlock(&p->access);
}
static int nv_rs_pci_bar1_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (!p->bar1) error = -ENXIO;
    else if (p->bar1_length < 4 || offset > p->bar1_length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar1 + offset);
    else *value = readl(p->bar1 + offset);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar1_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_bar1_access(p, offset, value, false);
}
int nv_rs_pci_bar1_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_bar1_access(p, offset, &value, true);
}
int nv_rs_pci_bar1_zero_wc(struct nv_rs_pci *p, u64 offset, u64 bytes)
{
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
    u64 pos = 0;
    resource_size_t bar1_start = 0;
    int err = 0;
#endif
    if (!p || ((offset | bytes) & 3))
        return -EINVAL;
    if (bytes == 0)
        return 0;
#if defined(NV_RS_PCI_HOST_FIXTURE) || defined(NV_RS_PCI_TEST_EDU)
    return -ENODEV;
#else
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        err = -ENODEV;
    else if (!(pci_resource_flags(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) ||
             bytes > pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) ||
             offset > pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) - bytes)
        err = -ENXIO;
    else
        bar1_start = pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1));
    mutex_unlock(&p->access);
    if (err)
        return err;
    while (pos < bytes) {
        u64 want = min_t(u64, bytes - pos, 64ULL << 20);
        resource_size_t phys = bar1_start + offset + pos;
        void __iomem *map;
        u64 off = 0;

        mutex_lock(&p->access);
        if (nv_rs_pci_is_removed(p)) {
            mutex_unlock(&p->access);
            return -ENODEV;
        }
        mutex_unlock(&p->access);
        map = ioremap_wc(phys, (unsigned long)want);
        if (!map && want > (2ULL << 20)) {
            want = min_t(u64, bytes - pos, 2ULL << 20);
            map = ioremap_wc(phys, (unsigned long)want);
        }
        if (!map)
            return -ENOMEM;
        while (off < want) {
            u64 sub_end = min_t(u64, want, off + (2ULL << 20));
            char __iomem *dst = (char __iomem *)map;

            mutex_lock(&p->access);
            if (nv_rs_pci_is_removed(p)) {
                mutex_unlock(&p->access);
                iounmap(map);
                return -ENODEV;
            }
            while (off + 32 <= sub_end) {
                writeq(0, dst + off);
                writeq(0, dst + off + 8);
                writeq(0, dst + off + 16);
                writeq(0, dst + off + 24);
                off += 32;
            }
            while (off + 8 <= sub_end) {
                writeq(0, dst + off);
                off += 8;
            }
            while (off + 4 <= sub_end) {
                writel(0, dst + off);
                off += 4;
            }
            nv_rs_pci_context_wc_flush();
            mutex_unlock(&p->access);
            if (off < want)
                cond_resched();
        }
        iounmap(map);
        pos += want;
        if (pos < bytes)
            cond_resched();
    }
    return 0;
#endif
}
/* Zeroes BAR1 [offset, offset + bytes) through a mapping of its own. The read makes sure the writes have arrived. */
int nv_rs_pci_bar1_zero(struct nv_rs_pci *p, u64 offset, u64 bytes)
{
#if defined(NV_RS_PCI_TEST_EDU) || defined(NV_RS_PCI_HOST_FIXTURE)
    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
    return -ENODEV;
#else
    void __iomem *va;

    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    if (!(pci_resource_flags(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) & IORESOURCE_MEM) ||
        !pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) || pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) < bytes ||
        offset > pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) - bytes)
        return -ENXIO;
    va = ioremap_wc(pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) + offset, bytes);
    if (!va) return -ENOMEM;
    memset_io(va, 0, bytes);
    nv_rs_pci_context_wc_flush();
    (void)readl((char __iomem *)va + bytes - 4);
    iounmap(va);
    cond_resched();
    return 0;
#endif
}
int nv_rs_pci_bar1_wc_map(struct nv_rs_pci *p, u64 offset, u64 bytes)
{
#if defined(NV_RS_PCI_TEST_EDU) || defined(NV_RS_PCI_HOST_FIXTURE)
    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
    return -ENODEV;
#else
    int error = 0;

    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->bar1_wc) error = -EBUSY;
    else if (!(pci_resource_flags(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) || pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) < bytes ||
             offset > pci_resource_len(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) - bytes)
        error = -ENXIO;
    else {
        p->bar1_wc = ioremap_wc(pci_resource_start(p->pdev, nv_rs_pci_bar_index(p->pdev, 1)) + offset, bytes);
        if (!p->bar1_wc) error = -ENOMEM;
        else p->bar1_wc_length = bytes;
    }
    mutex_unlock(&p->access);
    return error;
#endif
}
void nv_rs_pci_bar1_wc_unmap(struct nv_rs_pci *p)
{
    if (!p) return;
#if !defined(NV_RS_PCI_TEST_EDU) && !defined(NV_RS_PCI_HOST_FIXTURE)
    mutex_lock(&p->access);
    if (p->bar1_wc) iounmap(p->bar1_wc);
    p->bar1_wc = NULL;
    p->bar1_wc_length = 0;
    mutex_unlock(&p->access);
#endif
}
int nv_rs_pci_bar1_wc_read64(struct nv_rs_pci *p, u64 rel_off, u64 *value)
{
    if (!p || !value || (rel_off & 7)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (p->bar1_wc_length < 8 || rel_off > p->bar1_wc_length - 8) return -ERANGE;
    {
        char __iomem *src = (char __iomem *)p->bar1_wc + rel_off;
        u32 lo = readl(src);
        u32 hi = readl(src + 4);
        *value = (u64)lo | ((u64)hi << 32);
    }
    return 0;
}
/*
 * `count` consecutive 64-bit words of the BAR1 WC window into `vals`, in one copy. Over PCIe a copy costs about one
 * uncached read per 64-byte line rather than one per word. Words are not read atomically; the caller is the only
 * writer of what it reads.
 */
int nv_rs_pci_bar1_wc_read_block(struct nv_rs_pci *p, u64 rel_off, u64 *vals, u32 count)
{
    if (!p || !vals || (rel_off & 7)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (!count) return 0;
    if (rel_off > p->bar1_wc_length || (u64)count * 8 > p->bar1_wc_length - rel_off)
        return -ERANGE;
#ifdef NV_RS_PCI_HOST_FIXTURE
    {
        u32 i;
        char __iomem *src = (char __iomem *)p->bar1_wc + rel_off;
        for (i = 0; i < count; i++)
            vals[i] = (u64)readl(src + (u64)i * 8) | ((u64)readl(src + (u64)i * 8 + 4) << 32);
    }
#else
    memcpy_fromio(vals, (char __iomem *)p->bar1_wc + rel_off, (size_t)count * 8);
#endif
    return 0;
}
static inline void nv_rs_pci_write_pte64(u64 pte, void __iomem *dst)
{
#if !defined(NV_RS_PCI_HOST_FIXTURE) && defined(CONFIG_64BIT)
    /* Single atomic 64-bit MMIO store so live MMU PTEs never tear across DWORDS. */
    writeq_relaxed(pte, dst);
#else
    writel_relaxed((u32)pte, dst);
    writel_relaxed((u32)(pte >> 32), (char __iomem *)dst + 4);
#endif
}
/*
 * 64-bit BAR1 WC PTE write/zero with a single trailing WC flush.
 * Non-tearing per PTE on native 64-bit kernel builds (`CONFIG_64BIT`, via
 * `writeq_relaxed`); the 32-bit/host-fixture `writel_relaxed` fallback emits
 * two 32-bit stores and is not atomic across DWORDs.
 */
static int nv_rs_pci_bar1_wc_write64_common(struct nv_rs_pci *p, u64 rel_off,
                                            const u64 *vals, u32 count, bool zero)
{
    u32 i;
    char __iomem *dst;
    if (!p || (!zero && !vals) || (rel_off & 7)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (!count) return 0;
    if (rel_off > p->bar1_wc_length || (u64)count * 8 > p->bar1_wc_length - rel_off)
        return -ERANGE;
    dst = (char __iomem *)p->bar1_wc + rel_off;
    for (i = 0; i < count; i++)
        nv_rs_pci_write_pte64(zero ? 0 : vals[i], dst + (u64)i * 8);
    nv_rs_pci_context_wc_flush();
    return 0;
}
int nv_rs_pci_bar1_wc_write64(struct nv_rs_pci *p, u64 rel_off, u64 value)
{
    return nv_rs_pci_bar1_wc_write64_common(p, rel_off, &value, 1, false);
}
int nv_rs_pci_bar1_wc_write64_batch(struct nv_rs_pci *p, u64 rel_off,
                                    const u64 *vals, u32 count)
{
    return nv_rs_pci_bar1_wc_write64_common(p, rel_off, vals, count, false);
}
int nv_rs_pci_bar1_wc_zero64_batch(struct nv_rs_pci *p, u64 rel_off, u32 count)
{
    return nv_rs_pci_bar1_wc_write64_common(p, rel_off, NULL, count, true);
}
int nv_rs_pci_bar1_wc_write_words(struct nv_rs_pci *p, u64 rel_off, const u32 *words, u32 count)
{
    u32 i;
    if (!p || !words || (rel_off & 3)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (rel_off > p->bar1_wc_length || (u64)count * 4 > p->bar1_wc_length - rel_off)
        return -ERANGE;
    {
        char __iomem *dst = (char __iomem *)p->bar1_wc + rel_off;
        for (i = 0; i < count; i++)
            writel_relaxed(words[i], dst + 4 * i);
        nv_rs_pci_context_wc_flush();
    }
    return 0;
}
int nv_rs_pci_bar1_wc_fill32(struct nv_rs_pci *p, u64 rel_off, u32 value, u32 count)
{
    u32 i;
    if (!p || (rel_off & 3)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (rel_off > p->bar1_wc_length || (u64)count * 4 > p->bar1_wc_length - rel_off)
        return -ERANGE;
    {
        char __iomem *dst = (char __iomem *)p->bar1_wc + rel_off;
        for (i = 0; i < count; i++)
            writel_relaxed(value, dst + 4 * i);
        nv_rs_pci_context_wc_flush();
    }
    return 0;
}
int nv_rs_pci_bar1_wc_write_vram_ptes(struct nv_rs_pci *p, u64 rel_off, u64 phys_start,
                                      u64 step_bytes, u64 flags, u32 count)
{
    u32 i;
    if (!p || (rel_off & 7)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (rel_off > p->bar1_wc_length || (u64)count * 8 > p->bar1_wc_length - rel_off)
        return -ERANGE;
    {
        char __iomem *dst = (char __iomem *)p->bar1_wc + rel_off;
        for (i = 0; i < count; i++) {
            u64 pa = phys_start + (u64)i * step_bytes;
            u64 pte = (pa >> 4) | flags;
            nv_rs_pci_write_pte64(pte, dst + 8 * i);
        }
        nv_rs_pci_context_wc_flush();
    }
    return 0;
}
int nv_rs_pci_bar1_wc_write_sysmem_ptes(struct nv_rs_pci *p, u64 rel_off, const u64 *dmas,
                                        u64 flags, u32 count)
{
    u32 i;
    if (!p || !dmas || (rel_off & 7)) return -EINVAL;
    if (nv_rs_pci_is_removed(p) || !p->bar1_wc) return -ENODEV;
    if (rel_off > p->bar1_wc_length || (u64)count * 8 > p->bar1_wc_length - rel_off)
        return -ERANGE;
    {
        char __iomem *dst = (char __iomem *)p->bar1_wc + rel_off;
        for (i = 0; i < count; i++) {
            u64 pte = (dmas[i] >> 4) | flags;
            nv_rs_pci_write_pte64(pte, dst + 8 * i);
        }
        nv_rs_pci_context_wc_flush();
    }
    return 0;
}
int nv_rs_pci_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_access(p, offset, value, false);
}
int nv_rs_pci_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_access(p, offset, &value, true);
}
int nv_rs_pci_write32_unless_suspend_revoked(struct nv_rs_pci *p, u64 offset, u32 value)
{
    int error = 0;
    if (!p || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        error = -ENODEV;
    else if (READ_ONCE(p->suspend_dma_revoked))
        error = -EIO;
    else if (p->length < 4 || offset > p->length - 4)
        error = -ERANGE;
    else
        writel(value, p->bar0 + offset);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_call_unless_suspend_revoked(struct nv_rs_pci *p,
                                          void (*fn)(void *),
                                          void *ctx)
{
    int error = 0;
    if (!p)
        return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        error = -ENODEV;
    else if (READ_ONCE(p->suspend_dma_revoked))
        error = -EIO;
    else if (fn)
        fn(ctx);
    mutex_unlock(&p->access);
    return error;
}
static int nv_rs_pci_store_u32_release_if_dma_live(struct nv_rs_pci *p, u32 *dst,
                                                   u32 value, const u64 *generation)
{
    int error = 0;
    if (!p || !dst)
        return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        error = -ENODEV;
    else if (p->suspend_dma_revoked)
        error = -EIO;
    else if (generation && *generation != p->suspend_dma_gen)
        error = -ESTALE;
    else
#ifdef NV_RS_PCI_HOST_FIXTURE
        __atomic_store_n(dst, value, __ATOMIC_RELEASE);
#else
        smp_store_release(dst, value);
#endif
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_store_u32_release_unless_suspend_revoked(struct nv_rs_pci *p,
                                                       u32 *dst, u32 value)
{
    return nv_rs_pci_store_u32_release_if_dma_live(p, dst, value, NULL);
}
int nv_rs_pci_store_u32_release_for_gen(struct nv_rs_pci *p, u32 *dst,
                                       u32 value, u64 generation)
{
    return nv_rs_pci_store_u32_release_if_dma_live(p, dst, value, &generation);
}
int nv_rs_pci_bar0_read64(struct nv_rs_pci *p, u64 offset, u64 *value)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (p->length < 8 || offset > p->length - 8)
        error = -ERANGE;
    else {
        char __iomem *src = (char __iomem *)p->bar0 + offset;
        u32 lo = readl(src);
        u32 hi = readl(src + 4);
        *value = (u64)lo | ((u64)hi << 32);
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar0_write64(struct nv_rs_pci *p, u64 offset, u64 value)
{
    int error = 0;
    if (!p || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (p->length < 8 || offset > p->length - 8)
        error = -ERANGE;
    else {
        char __iomem *dst = (char __iomem *)p->bar0 + offset;
        writel((u32)value, dst);
        writel((u32)(value >> 32), dst + 4);
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar0_is_zero64(struct nv_rs_pci *p, u64 offset, u32 count, bool *all_zero)
{
    u32 i;
    int error = 0;
    if (!p || !all_zero || (offset & 3)) return -EINVAL;
    *all_zero = true;
    if (count == 0) return 0;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (offset > p->length || (u64)count * 8 > p->length - offset)
        error = -ERANGE;
    else {
        char __iomem *src = (char __iomem *)p->bar0 + offset;
        for (i = 0; i < count; i++) {
            if (readl(src + 8 * i) != 0 || readl(src + 8 * i + 4) != 0) {
                *all_zero = false;
                break;
            }
        }
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar0_fill32(struct nv_rs_pci *p, u64 offset, u32 value, u32 count)
{
    u32 i;
    int error = 0;
    if (!p || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (offset > p->length || (u64)count * 4 > p->length - offset)
        error = -ERANGE;
    else {
        char __iomem *dst = (char __iomem *)p->bar0 + offset;
        for (i = 0; i < count; i++) {
            writel(value, dst + 4 * i);
#ifndef NV_RS_PCI_HOST_FIXTURE
            if ((i & 0xffff) == 0xffff)
                cond_resched();
#endif
        }
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar0_write_vram_ptes(struct nv_rs_pci *p, u64 offset, u64 phys_start,
                                   u64 step_bytes, u64 flags, u32 count)
{
    u32 i;
    int error = 0;
    if (!p || (offset & 7)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (offset > p->length || (u64)count * 8 > p->length - offset)
        error = -ERANGE;
    else {
        char __iomem *dst = (char __iomem *)p->bar0 + offset;
        for (i = 0; i < count; i++) {
            u64 pa = phys_start + (u64)i * step_bytes;
            u64 pte = (pa >> 4) | flags;
            nv_rs_pci_write_pte64(pte, dst + 8 * i);
        }
        wmb();
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar0_write_sysmem_ptes(struct nv_rs_pci *p, u64 offset, const u64 *dmas,
                                     u64 flags, u32 count)
{
    u32 i;
    int error = 0;
    if (!p || !dmas || (offset & 7)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0)
        error = -ENODEV;
    else if (offset > p->length || (u64)count * 8 > p->length - offset)
        error = -ERANGE;
    else {
        char __iomem *dst = (char __iomem *)p->bar0 + offset;
        for (i = 0; i < count; i++) {
            u64 pte = (dmas[i] >> 4) | flags;
            nv_rs_pci_write_pte64(pte, dst + 8 * i);
        }
        wmb();
    }
    mutex_unlock(&p->access);
    return error;
}
/* Explicit readback for a caller-selected safe register, never unconditional
 * offset-zero reads after writes: register side effects are chip-specific. */
int nv_rs_pci_flush32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(p, offset, value);
}

/* BAR mappings remain alive under the IRQ owner's lease. Lifecycle contract:
 * mask, synchronize and close IRQs before mark_removed/drop. Control register
 * RMWs still require chip-specific locking by the HAL. */
static int nv_rs_pci_irq_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    if (!p || !value || (offset & 3)) return -EINVAL;
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    if (p->length < 4 || offset > p->length - 4) return -ERANGE;
    if (write) writel(*value, p->bar0 + offset);
    else *value = readl(p->bar0 + offset);
    return 0;
}
int nv_rs_pci_read32_irq(struct nv_rs_pci *p, u64 offset, u32 *value)
{ return nv_rs_pci_irq_access(p, offset, value, false); }
int nv_rs_pci_write32_irq(struct nv_rs_pci *p, u64 offset, u32 value)
{ return nv_rs_pci_irq_access(p, offset, &value, true); }

unsigned long nv_rs_pci_timer_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->timer_irq, flags);
    return flags;
}

void nv_rs_pci_timer_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->timer_irq, flags);
}

unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->fifo_irq, flags);
    return flags;
}

void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->fifo_irq, flags);
}

void nv_rs_pci_context_wc_flush(void)
{
#if defined(CONFIG_X86_64) || (defined(NV_RS_PCI_HOST_FIXTURE) && defined(__x86_64__))
    __asm__ __volatile__("sfence" ::: "memory");
#elif defined(CONFIG_ARM64) || (defined(NV_RS_PCI_HOST_FIXTURE) && defined(__aarch64__))
    __asm__ __volatile__("dsb st" ::: "memory");
#elif defined(NV_RS_PCI_HOST_FIXTURE)
    __sync_synchronize();
#else
    wmb();
#endif
}

unsigned long nv_rs_pci_context_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->fifo_context_irq, flags);
    return flags;
}

void nv_rs_pci_context_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->fifo_context_irq, flags);
}

unsigned long nv_rs_pci_pmu_mutex_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->pmu_mutex_irq, flags);
    return flags;
}

void nv_rs_pci_pmu_mutex_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->pmu_mutex_irq, flags);
}


unsigned long nv_rs_pci_pmu_dmem_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->pmu_dmem_irq, flags);
    return flags;
}

void nv_rs_pci_pmu_dmem_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->pmu_dmem_irq, flags);
}

void nv_rs_pci_mmu_invalidate_lock(struct nv_rs_pci *p)
{
    mutex_lock(&p->mmu_invalidate_lock);
}

void nv_rs_pci_mmu_invalidate_unlock(struct nv_rs_pci *p)
{
    mutex_unlock(&p->mmu_invalidate_lock);
}
