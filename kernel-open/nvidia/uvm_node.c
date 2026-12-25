// SPDX-License-Identifier: MIT
/* Character-device adapter for /dev/nvidia-rs-uvm. User memory is copied here;
 * all UVM ioctl and VA-space rules live in Rust (src/nvidia/src/uvm). */
#include <linux/atomic.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/errno.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/fs_struct.h>
#include <linux/log2.h>
#include <linux/memcontrol.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/namei.h>
#include <linux/numa.h>
#include <linux/pid.h>
#include <linux/pid_namespace.h>
#include <linux/rcupdate.h>
#include <linux/pci.h>
#include <linux/proc_fs.h>
#include <linux/rwsem.h>
#include <linux/sched.h>
#include <linux/sched/mm.h>
#include <linux/sched/task.h>
#include <linux/seq_file.h>
#include <linux/spinlock.h>
#include <linux/wait.h>
#include <linux/slab.h>
#include <linux/swiotlb.h>
#include <linux/sysfs.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#include "gpu_bridge.h"
#include "gpu_owner.h"
#include "dmabuf_p2p.h"
#include "entry_gate.h"
#include "nv_rs_vm_flags.h"
#include "nv_rs_wq.h"
#include "rmapi_node.h"
#include "uvm_node.h"
#include "hmm_adapter.h"

#define NV_RS_UVM_MAP_EXTERNAL_ALLOCATION 0x21
#define NV_RS_UVM_MIGRATE 0x33u
/* nv_rs_uvm_file_ioctl's return for a UVM_MIGRATE over pageable memory (uvm_api_migrate's UVM_API_RANGE_TYPE_CDMM):
 * the checks under the locks passed, and the migration, to the CPU or to the GPU, runs after them
 * (nv_rs_uvm_hmm_migrate_api); the same values as uvm_node.rs's PAGEABLE_MIGRATE_CPU / _GPU */
#define NV_RS_UVM_PAGEABLE_MIGRATE_CPU 2
#define NV_RS_UVM_PAGEABLE_MIGRATE_GPU 3
struct nv_rs_external_map_diagnostic {
    const char *stage;
    s32 gpu_minor;
    u64 mapped_bytes;
};

#define NV_RS_UVM_REGISTER_GPU 0x25
#define NV_RS_UVM_INITIALIZE 0x30000001
#define NV_RS_UVM_MM_INITIALIZE 0x4b

extern size_t nv_rs_uvm_file_size(void);
extern void nv_rs_uvm_set_module_config(u32 bits);
extern size_t nv_rs_uvm_file_align(void);
extern const void *nv_rs_uvm_file_template(void);
extern int nv_rs_uvm_file_init(void *file);
extern int nv_rs_uvm_route_size(u32 command, size_t *size);
extern int nv_rs_uvm_route_status_offset(u32 command, size_t *offset);
extern int nv_rs_uvm_file_route_size(const void *file, u32 command, size_t *size);
extern int nv_rs_uvm_file_route_status_offset(const void *file, u32 command, size_t *offset);
extern int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length,
                                bool mm_same, void *mm_other, bool mm_live,
                                struct nv_rs_external_map_diagnostic *diagnostic, bool rm_lock_held);
extern int nv_rs_uvm_file_tools_copy(void *file, u32 command, u8 *block, size_t length);
extern u64 nv_rs_uvm_file_semaphore_serial(void *file, u64 addr);
extern u32 nv_rs_uvm_file_semaphore_release(void *file, u64 addr, u32 payload, u64 serial);
extern bool nv_rs_uvm_file_mm_enabled(void *file);
extern bool nv_rs_uvm_file_pageable_access(void *file);
extern bool nv_rs_uvm_file_is_mm(void *file);
extern void nv_rs_uvm_file_mm_shutdown(void *file);
/* VMA kinds, as managed_range_kind_at() returns them. The value 1 is unused: it stays free for
 * managed ranges that are populated by CPU faults, which this driver does not have. */
#define NV_RS_UVM_VMA_SEMAPHORE 0u
#define NV_RS_UVM_VMA_EAGER     2u

extern int nv_rs_uvm_file_mmap(void *file, void *vma, u64 start, u64 end,
                               u64 offset, bool shared_rw, bool same_mm, u8 *kind_out);
extern bool nv_rs_uvm_file_vma_closed(void *file, u64 start, u64 end, bool exiting,
                                      u64 *enclosing_start, u64 *enclosing_end);
extern int nv_rs_uvm_file_vma_split(void *file, u64 boundary);
extern void nv_rs_uvm_file_vma_unsplit(void *file, u64 boundary);
extern int nv_rs_uvm_file_vma_remap_cpu(void *file, void *vma, u64 start, u64 end);
extern void nv_rs_uvm_file_release(void *file);
extern void nv_rs_uvm_node_cleanup(void);
extern void nv_rs_uvm_retire_gpu_page_trees(struct device *dev);
extern void nv_rs_uvm_vid_area_lost(u32 gpu_id);
extern bool nv_rs_uvm_gpu_has_va_space(u32 gpu_id);
extern bool nv_rs_uvm_drain_deferred_frees(void);
/* the R620 replayable buffers whose pushes need no BAR0 window, without the RM API node lock (uvm_r620.rs) */
extern u32 nv_rs_uvm_service_r620(bool uvm_held);
extern u32 nv_rs_uvm_service_replayable_faults(bool legacy, u32 *pages_mapped_out,
                                               u32 *replays_out,
                                               u32 *cancelled_gpu_id_out,
                                               u64 *cancelled_inst_ptr_out,
                                               u64 *cancelled_va_out);
extern u32 nv_rs_rmapi_rc_recover_fault(u32 gpu_id, u64 inst_ptr, u32 xid_code,
                                        bool mmu_already_cancelled, u32 *ch_out, u32 *tsg_out,
                                        u32 *diag_out, bool *retry_out);
extern void nv_rs_rmapi_requeue_replayable_cancelled(u32 gpu_id, u64 inst_ptr, u64 page_va);

static DEFINE_MUTEX(nv_rs_uvm_lock);
static unsigned int nv_rs_uvm_proc_live;
/* The last unlocked lookup's result (a registration's, or nv_rs_uvm_proc_reap's before it
 * publishes), used under nv_rs_uvm_lock. */
static bool nv_rs_uvm_proc_exists;
/* A stock nvidia_uvm is loading or loaded: leave driver/nvidia-uvm to it. */
static bool nv_rs_uvm_proc_yield;
/* Bumped under nv_rs_uvm_lock whenever the built-in tree is created or removed, so a
 * registration can tell that its unlocked lookup raced with a tree change. */
static unsigned int nv_rs_uvm_proc_gen;

/* Entries taken out of use under nv_rs_uvm_lock and not removed yet: a bit per slot, and the
 * old tree. proc_remove waits for the readers of an info file or a link, and a reader keeps
 * the entry while it copies to its user buffer, which can fault for as long as userspace
 * wants (userfaultfd, FUSE). So no proc_remove runs under nv_rs_uvm_lock or the RM node lock:
 * nv_rs_uvm_proc_reap_work removes them with no driver lock held. Until it is done a dying
 * slot keeps its data for the old info file and its names stay taken, so nothing publishes
 * while a removal is pending (nv_rs_uvm_procfs_add_gpu). A GPU registered meanwhile is retained
 * without entries, and the work publishes it once the removal is done
 * (nv_rs_uvm_proc_publish_deferred): no registration waits for a reader. */
static u32 nv_rs_uvm_proc_dying;
static struct proc_dir_entry *nv_rs_uvm_proc_dying_root;
#define NV_RS_UVM_PROCFS_SLOTS 32 /* uvm::gpu_slots::PARENT_SLOTS */
/* The lowest slot whose GPU nv_rs_uvm_procfs_add_gpu put off because a removal was pending;
 * NV_RS_UVM_PROCFS_SLOTS when none was. */
static u32 nv_rs_uvm_proc_deferred_from = NV_RS_UVM_PROCFS_SLOTS;

static bool nv_rs_uvm_proc_reap_pending(void)
{
    return READ_ONCE(nv_rs_uvm_proc_dying) || READ_ONCE(nv_rs_uvm_proc_dying_root);
}

/* Whether driver/nvidia-uvm already exists in the global procfs tree (for example from a
 * loaded nvidia-uvm.ko). Every procfs mount shows the same proc_dir_entry tree, so look it
 * up from PID 1's root rather than the caller's, which a chroot or mount namespace can hide.
 * Not init_task's: from Linux 7.3 that is a private nullfs root, not the host's. The root is
 * taken as proc_root_link does (task_lock, then get_fs_root on task->fs).
 * May block on path lookup: call it with no driver locks held. */
static bool nv_rs_uvm_proc_tree_exists(void)
{
    struct task_struct *init;
    struct path root, existing;
    bool have_root = false;
    int err;

    rcu_read_lock();
    init = pid_task(find_pid_ns(1, &init_pid_ns), PIDTYPE_PID);
    if (init)
        get_task_struct(init);
    rcu_read_unlock();
    if (!init)
        return false;
    task_lock(init);
    if (init->fs) {
        get_fs_root(init->fs, &root);
        have_root = true;
    }
    task_unlock(init);
    put_task_struct(init);
    if (!have_root)
        return false;
    err = vfs_path_lookup(root.dentry, root.mnt, "proc/driver/nvidia-uvm", 0, &existing);
    path_put(&root);
    if (err)
        return false;
    path_put(&existing);
    return true;
}

/* Acquire the RM node lock before nv_rs_uvm_lock when changing GPU state. It protects the
 * GPU's RM objects and GSP-RM's RPC channel. The fault worker trylocks both in this order.
 * The kernel calls our .mmap and vm_ops->close under mmap_lock. The RM ioctl pins user
 * pages before acquiring the RM node lock. The stock UVM bridge waits for the node lock
 * during page directory unset and channel stop with both rm_api and nv_rs_uvm_lock released. */
void nv_rs_rmapi_node_lock(void);
int nv_rs_rmapi_node_lock_interruptible(void);
int nv_rs_rmapi_node_trylock(void);
void nv_rs_rmapi_node_unlock(void);

bool nv_rs_uvm_drain_deferred_work(void);
extern void nv_rs_uvm_queue_backing_reclaim(bool retry);

static int nv_rs_uvm_take_node_lock(bool interruptible)
{
    if (interruptible)
        return nv_rs_rmapi_node_lock_interruptible();
    nv_rs_rmapi_node_lock();
    return 0;
}

/* Both locks, in the order above. A managed mmap can hold nv_rs_uvm_lock for seconds, so wait for it without
 * the RM node lock: holding that one meanwhile would stop every RM ioctl of every process. After a few lost
 * races, wait with it held so that the caller always gets through. */
static int nv_rs_uvm_lock_with_node(bool interruptible)
{
    u32 tries;

    for (tries = 0; tries < 8; tries++) {
        if (nv_rs_uvm_take_node_lock(interruptible))
            return -ERESTARTSYS;
        if (mutex_trylock(&nv_rs_uvm_lock))
            return 0;
        nv_rs_rmapi_node_unlock();
        if (!interruptible)
            mutex_lock(&nv_rs_uvm_lock);
        else if (mutex_lock_interruptible(&nv_rs_uvm_lock))
            return -ERESTARTSYS;
        mutex_unlock(&nv_rs_uvm_lock);
    }
    if (nv_rs_uvm_take_node_lock(interruptible))
        return -ERESTARTSYS;
    if (!interruptible) {
        mutex_lock(&nv_rs_uvm_lock);
    } else if (mutex_lock_interruptible(&nv_rs_uvm_lock)) {
        nv_rs_rmapi_node_unlock();
        return -ERESTARTSYS;
    }
    return 0;
}

bool nv_rs_uvm_drain_deferred_work(void)
{
    bool pending;

    nv_rs_uvm_lock_with_node(false);
    pending = nv_rs_uvm_drain_deferred_frees();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    return pending;
}

static void nv_rs_uvm_drain_work_fn(struct work_struct *work)
{
    (void)work;
    if (nv_rs_uvm_drain_deferred_work())
        nv_rs_uvm_queue_backing_reclaim(true);
}

static DECLARE_WORK(nv_rs_uvm_drain_work, nv_rs_uvm_drain_work_fn);

void nv_rs_uvm_schedule_deferred_drain(void)
{
    schedule_work(&nv_rs_uvm_drain_work);
}
/* Why the fault poll worker runs: the legacy fault rings (GV100 and the managed ranges on demand) and the GA10x
 * R620 replayable buffers registered with GSP-RM (`uvm_r620`, counted in `nv_rs_uvm_fault_poll_r620_count`). The
 * worker runs while either is set, so a stop meant for the legacy rings (a ring disabled, stock nvidia-uvm.ko
 * taking the interrupt) does not strand a buffer GSP-RM still writes. Changed only under
 * `nv_rs_uvm_fault_poll_mutex`, a leaf lock the worker never takes. */
#define NV_RS_UVM_FAULT_POLL_LEGACY 1
#define NV_RS_UVM_FAULT_POLL_R620 2
static atomic_t nv_rs_uvm_fault_poll_active = ATOMIC_INIT(0);
static DEFINE_MUTEX(nv_rs_uvm_fault_poll_mutex);
/* Held by the worker across one pass and its fault recovery, under the RM API node lock, with the legacy reason read
 * inside it: a legacy stop that leaves the worker running for R620 takes it once after clearing the reason, so no pass
 * that saw the reason set is still in flight when the stop returns (stock nvidia-uvm.ko may own the ring next). */
static DEFINE_MUTEX(nv_rs_uvm_fault_legacy_mutex);
static u32 nv_rs_uvm_fault_poll_r620_count;
/* The R620 fault service mutex (the core's Lock::FaultService, stock's per-GPU ISR lock, UVM_LOCK_ORDER_ISR): below
 * the RM API node lock and nv_rs_uvm_lock, above the UVM kernel channel's producer mutex. uvm_r620.rs publishes what
 * the servicer needs of a GPU under it and runs every pass under it, so the worker's R620 pass needs no RM API node
 * lock. Nothing that holds it waits for the worker or makes an RPC. */
static DEFINE_MUTEX(nv_rs_uvm_r620_fault_mutex);
void nv_rs_uvm_r620_fault_lock(void);
void nv_rs_uvm_r620_fault_unlock(void);

void nv_rs_uvm_r620_fault_lock(void)
{
    mutex_lock(&nv_rs_uvm_r620_fault_mutex);
}

void nv_rs_uvm_r620_fault_unlock(void)
{
    mutex_unlock(&nv_rs_uvm_r620_fault_mutex);
}
/* Set at module exit: the worker is never queued again, whatever is unregistered after. */
static bool nv_rs_uvm_fault_poll_closed;
static void nv_rs_uvm_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_fault_work, nv_rs_uvm_fault_work_fn);
static const struct file_operations nv_rs_uvm_fops;

/* Zeroed 4 KiB sysmem page helpers for the 5-level GPU page-table tree
 * (streaming-mapped under the widened DMA mask) and UVM semaphore pools,
 * plus 16 KiB coherent contiguous ring for GV100 replayable faults. */
void *nv_rs_uvm_dev_get(u32 gpu_id);
void nv_rs_uvm_dev_put(void *dev_ptr);
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out,
                                    bool *coherent_out);
void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent);
int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out);
void nv_rs_uvm_free_pt_page(void *cpu_ptr);
int nv_rs_uvm_alloc_fault_ring(u32 gpu_id, u64 *dma_out, void **cpu_out,
                               void **dev_out, u32 *entries_out);
void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, u64 dma_addr);
u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr);
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr);
void nv_rs_uvm_fault_poll_start(void);
void nv_rs_uvm_fault_poll_stop(void);
void nv_rs_uvm_fault_poll_r620(bool on);
void nv_rs_uvm_write64_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                               bool coherent, u32 offset, u64 val);
void nv_rs_uvm_write64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                     bool coherent, u32 first_offset,
                                     const u64 *vals, u32 count);
void nv_rs_uvm_zero64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent, u32 first_offset, u32 count);
void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val);
int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr);
int nv_rs_uvm_alloc_insert_pages(void *vma_ptr, u64 addr, void **cpu_out, u32 count);
void *nv_rs_uvm_kvzalloc(size_t size);
void nv_rs_uvm_kvfree(void *ptr);
void nv_rs_uvm_cond_resched(void);
void nv_rs_uvm_tools_lock(void);
void nv_rs_uvm_tools_unlock(void);
size_t nv_rs_uvm_copy_to_user(u64 user, const void *src, size_t len);
size_t nv_rs_uvm_copy_from_user(void *dst, u64 user, size_t len);

/* HMM H3b-3: the pageable pages the R620 fault service deferred, resolved with the locks dropped (below the handle) */
static void nv_rs_uvm_hmm_pass(void);

static void nv_rs_uvm_fault_work_fn(struct work_struct *work)
{
    int active = atomic_read(&nv_rs_uvm_fault_poll_active);
    u32 pass;
    (void)work;
    if (!active)
        return;
    /* Drain queued cancelled-fault recoveries across channels/GPUs within the same
     * worker tick (bounded to 16 passes, dropping locks between passes so teardown
     * and concurrent RM ioctls are never starved). */
    for (pass = 0; pass < 16u; pass++) {
        u32 mapped = 0;
        u32 replays = 0;
        u32 raw = 0;
        u32 cancelled_gpu_id = 0;
        u64 cancelled_inst_ptr = 0;
        u64 cancelled_va = 0;
        bool has_cancelled = false;

        if (!atomic_read(&nv_rs_uvm_fault_poll_active))
            break;
        /* only tried: the RM API side may stop this worker while it holds the lock (same order as elsewhere) */
        if (!nv_rs_rmapi_node_trylock())
            break;
        {
            u32 chid = 0, tsg_id = 0, diag[3] = {0, 0, 0}, notified = 0;
            bool legacy;
            bool retry = false;

            mutex_lock(&nv_rs_uvm_fault_legacy_mutex);
            legacy = (atomic_read(&nv_rs_uvm_fault_poll_active) & NV_RS_UVM_FAULT_POLL_LEGACY) != 0;
            if (mutex_trylock(&nv_rs_uvm_lock)) {
                raw = nv_rs_uvm_service_replayable_faults(legacy, &mapped, &replays,
                                                          &cancelled_gpu_id,
                                                          &cancelled_inst_ptr,
                                                          &cancelled_va);
                mutex_unlock(&nv_rs_uvm_lock);
            }
            has_cancelled = (cancelled_inst_ptr != 0 || cancelled_gpu_id != 0);
            if (cancelled_inst_ptr != 0) {
                /* ReplayableFaultRing already flushed REPLAY_CANCEL_GLOBAL in hardware before
                 * surfacing this identity, so channel recovery must not issue another global
                 * all-VA MMU cancel or clear unrelated pending HUB faults. */
                notified = nv_rs_rmapi_rc_recover_fault(cancelled_gpu_id, cancelled_inst_ptr,
                                                        31, true, &chid, &tsg_id, diag, &retry);
                if (retry) {
                    nv_rs_rmapi_requeue_replayable_cancelled(cancelled_gpu_id,
                                                             cancelled_inst_ptr,
                                                             cancelled_va);
                }
            }
            mutex_unlock(&nv_rs_uvm_fault_legacy_mutex);
            nv_rs_rmapi_node_unlock();
            if (raw > 0) {
                pr_info("nvidia_rs: UVM replayable fault batch serviced: raw=%u mapped=%u replays=%u\n",
                        raw, mapped, replays);
            }
            if (retry)
                break;
            if (cancelled_inst_ptr != 0) {
                pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): 31, Channel %08x, TSG %u, FaultVA 0x%llx (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
                       (cancelled_gpu_id >> 16) & 0xffffu, (cancelled_gpu_id >> 8) & 0xffu,
                       cancelled_gpu_id & 0xffu,
                       chid, tsg_id, (unsigned long long)cancelled_va,
                       (unsigned long long)cancelled_inst_ptr, notified,
                       diag[0], diag[1], diag[2]);
            } else if (cancelled_gpu_id != 0) {
                pr_err("NVRM: Xid (PCI:%04x:%02x:%02x.0): 31, unattributable replayable MMU fault, FaultVA 0x%llx (inst=0x0)\n",
                       (cancelled_gpu_id >> 16) & 0xffffu, (cancelled_gpu_id >> 8) & 0xffu,
                       cancelled_gpu_id & 0xffu,
                       (unsigned long long)cancelled_va);
            }
        }
        if (!has_cancelled)
            break;
    }
    /* The R620 buffers whose pushes need no BAR0 window, with the RM API node lock dropped: a pass may wait for its
     * pushes (4 s each at most) without holding up RM API callers. nv_rs_uvm_lock is only tried, for a GPU in mode 3,
     * which is left for a later round without it (stock divergence SD-175). */
    if (atomic_read(&nv_rs_uvm_fault_poll_active) & NV_RS_UVM_FAULT_POLL_R620) {
        bool uvm_held = mutex_trylock(&nv_rs_uvm_lock);
        u32 raw = nv_rs_uvm_service_r620(uvm_held);

        if (uvm_held)
            mutex_unlock(&nv_rs_uvm_lock);
        if (raw > 0)
            pr_info("nvidia_rs: UVM replayable fault batch serviced: raw=%u mapped=0 replays=0\n", raw);
    }
    if (atomic_read(&nv_rs_uvm_fault_poll_active))
        nv_rs_uvm_hmm_pass();
    if (atomic_read(&nv_rs_uvm_fault_poll_active))
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_fault_work, 1);
}

/* Caller holds `nv_rs_uvm_fault_poll_mutex`. The worker is queued while a reason is set and cancelled (waiting for
 * a running pass) once none is. */
static void nv_rs_uvm_fault_poll_set_locked(int active)
{
    if (nv_rs_uvm_fault_poll_closed)
        active = 0;
    atomic_set(&nv_rs_uvm_fault_poll_active, active);
    if (active)
        queue_delayed_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_fault_work, 1);
    else
        cancel_delayed_work_sync(&nv_rs_uvm_fault_work);
}

/* The legacy fault rings want the worker. */
void nv_rs_uvm_fault_poll_start(void)
{
    mutex_lock(&nv_rs_uvm_fault_poll_mutex);
    nv_rs_uvm_fault_poll_set_locked(atomic_read(&nv_rs_uvm_fault_poll_active) |
                                    NV_RS_UVM_FAULT_POLL_LEGACY);
    mutex_unlock(&nv_rs_uvm_fault_poll_mutex);
}

/* The legacy fault rings no longer want the worker: it stops unless an R620 buffer is still registered, and then
 * passes without the legacy rings. Either way no pass that may service them is in flight on return: the cancel
 * waits for a running one, or, with the worker kept for R620, `nv_rs_uvm_fault_legacy_mutex` does. */
void nv_rs_uvm_fault_poll_stop(void)
{
    mutex_lock(&nv_rs_uvm_fault_poll_mutex);
    nv_rs_uvm_fault_poll_set_locked(atomic_read(&nv_rs_uvm_fault_poll_active) &
                                    ~NV_RS_UVM_FAULT_POLL_LEGACY);
    if (atomic_read(&nv_rs_uvm_fault_poll_active)) {
        mutex_lock(&nv_rs_uvm_fault_legacy_mutex);
        mutex_unlock(&nv_rs_uvm_fault_legacy_mutex);
    }
    mutex_unlock(&nv_rs_uvm_fault_poll_mutex);
}

/* One GA10x R620 replayable buffer registered with GSP-RM (`on`), or unregistered: the worker runs while any is. */
void nv_rs_uvm_fault_poll_r620(bool on)
{
    int active;

    mutex_lock(&nv_rs_uvm_fault_poll_mutex);
    if (on)
        nv_rs_uvm_fault_poll_r620_count++;
    else if (nv_rs_uvm_fault_poll_r620_count > 0)
        nv_rs_uvm_fault_poll_r620_count--;
    active = atomic_read(&nv_rs_uvm_fault_poll_active) & ~NV_RS_UVM_FAULT_POLL_R620;
    if (nv_rs_uvm_fault_poll_r620_count > 0)
        active |= NV_RS_UVM_FAULT_POLL_R620;
    nv_rs_uvm_fault_poll_set_locked(active);
    mutex_unlock(&nv_rs_uvm_fault_poll_mutex);
}

/* A DMA-leaked GPU's R620 reference: drop it without waiting for the worker (a pass may still be waiting on an
 * invalidation that cannot finish without quiescence). The worker sees the reason cleared on its next check. */
void nv_rs_uvm_fault_poll_r620_abandon(void)
{
    int active;

    mutex_lock(&nv_rs_uvm_fault_poll_mutex);
    if (nv_rs_uvm_fault_poll_r620_count > 0)
        nv_rs_uvm_fault_poll_r620_count--;
    active = atomic_read(&nv_rs_uvm_fault_poll_active) & ~NV_RS_UVM_FAULT_POLL_R620;
    if (nv_rs_uvm_fault_poll_r620_count > 0)
        active |= NV_RS_UVM_FAULT_POLL_R620;
    atomic_set(&nv_rs_uvm_fault_poll_active, active);
    mutex_unlock(&nv_rs_uvm_fault_poll_mutex);
}

/* Module exit: the worker stops whatever still wants it. */
static void nv_rs_uvm_fault_poll_shutdown(void)
{
    mutex_lock(&nv_rs_uvm_fault_poll_mutex);
    nv_rs_uvm_fault_poll_closed = true;
    nv_rs_uvm_fault_poll_set_locked(0);
    mutex_unlock(&nv_rs_uvm_fault_poll_mutex);
}

/* Mirrors `UvmCpuDmaRecord` in `src/nvidia/src/rmapi/alloc_registry.rs`. */
struct nv_rs_uvm_cpu_dma_record {
    void *cpu_ptr;
    struct page *page;
    u32 gpu_id;
    struct device *dev;
    u64 dma;
};

extern bool nv_rs_uvm_dma_find(void *cpu_ptr, u32 gpu_id, u64 *dma_out);
extern int nv_rs_uvm_dma_cached_prefix(void *const *cpu_pages, u32 gpu_id, u64 first_dma, u32 count);
extern int nv_rs_uvm_dma_insert(void *cpu_ptr, struct page *page, u32 gpu_id,
                                struct device *dev, u64 dma, u64 *existing_dma_out);
extern bool nv_rs_uvm_dma_pop_cpu(void *cpu_ptr, struct nv_rs_uvm_cpu_dma_record *out);
extern u32 nv_rs_uvm_dma_detach_dev(struct device *dev);
extern u32 nv_rs_uvm_dma_pop_detached_batch(u32 *head,
                                          struct nv_rs_uvm_cpu_dma_record *out, u32 capacity);
extern u32 nv_rs_uvm_dma_pop_batch(struct nv_rs_uvm_cpu_dma_record *out, u32 capacity);
extern void nv_rs_uvm_dma_release_storage(void);

/* Leaf mutex serializing Rust's `UvmCpuDmaLedger` (never acquires uvm or rmapi locks). */
static DEFINE_MUTEX(nv_rs_uvm_cpu_dma_lock);

void *nv_rs_uvm_dev_get(u32 gpu_id)
{
    struct device *dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev)
        nv_rs_rmapi_gpu_negotiate_dma(gpu_id, nv_rs_rmapi_gpu_dma_bits(gpu_id));
    return dev;
}

void nv_rs_uvm_dev_put(void *dev_ptr)
{
    if (dev_ptr)
        put_device(dev_ptr);
}

/* The highest address `dev` reaches by direct streaming DMA (its mask, clipped to the bus limit). */
static u64 nv_rs_uvm_dma_limit(struct device *dev)
{
    u64 mask = dma_get_mask(dev);

    return dev->bus_dma_limit ? min(mask, dev->bus_dma_limit) : mask;
}

/* Whether a streaming dma_map_page of the page at `phys` reaches it directly: swiotlb would otherwise bounce it
 * (swiotlb=force, confidential computing, or a page above the device's direct DMA limit), and the device would then see
 * a copy that nothing here syncs. */
bool nv_rs_uvm_dma_maps_directly(struct device *dev, u64 phys)
{
    return !is_swiotlb_force_bounce(dev) && phys + PAGE_SIZE - 1 <= nv_rs_uvm_dma_limit(dev);
}

int nv_rs_uvm_alloc_pt_page_for_dev(void *dev_ptr, u64 *dma_out, void **cpu_out,
                                    bool *coherent_out)
{
    struct device *dev = dev_ptr;
    struct page *page;
    dma_addr_t dma = 0;
    void *cpu;

    if (!dma_out || !cpu_out || !coherent_out)
        return -EINVAL;
    *coherent_out = false;
    if (dev) {
        u64 limit = nv_rs_uvm_dma_limit(dev);

        /* Prefer normal-memory streaming DMA under the widened DMA mask rather
         * than dma_alloc_coherent(). Probe keeps coherent_dma_mask at 32 bits
         * for 32-bit DMA leases, so coherent page-table pages pull from
         * ZONE_DMA32 and exhaust it under large multi-GPU cudaHostRegister
         * mappings. Skip streaming DMA whenever swiotlb could bounce the page
         * (swiotlb=force, confidential computing, or a page above the device's
         * direct DMA limit), because dma_sync_single_for_device() copies into
         * a bounce buffer with memcpy (which is not guaranteed atomic for 8B
         * GPU PTE/PDE updates) and fall back to dma_alloc_coherent() instead. */
        if (limit > DMA_BIT_MASK(32)) {
            page = alloc_page(GFP_KERNEL | __GFP_ZERO);
            if (!page)
                return -ENOMEM;
            if (nv_rs_uvm_dma_maps_directly(dev, (u64)PFN_PHYS(page_to_pfn(page)))) {
                dma = dma_map_page(dev, page, 0, PAGE_SIZE, DMA_TO_DEVICE);
                if (!dma_mapping_error(dev, dma)) {
                    *dma_out = (u64)dma;
                    *cpu_out = page_address(page);
                    *coherent_out = false;
                    return 0;
                }
            }
            __free_page(page);
        }

        cpu = dma_alloc_coherent(dev, PAGE_SIZE, &dma, GFP_KERNEL);
        if (!cpu)
            return -ENOMEM;
        memset(cpu, 0, PAGE_SIZE);
        *dma_out = (u64)dma;
        *cpu_out = cpu;
        *coherent_out = true;
        return 0;
    }
    return nv_rs_uvm_alloc_pt_page(dma_out, cpu_out);
}

void nv_rs_uvm_free_pt_page_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent)
{
    struct device *dev = dev_ptr;
    if (!cpu_ptr)
        return;
    if (dev) {
        if (coherent) {
            dma_free_coherent(dev, PAGE_SIZE, cpu_ptr, (dma_addr_t)dma_addr);
        } else {
            dma_unmap_page(dev, (dma_addr_t)dma_addr, PAGE_SIZE, DMA_TO_DEVICE);
            __free_page(virt_to_page(cpu_ptr));
        }
    } else {
        free_page((unsigned long)cpu_ptr);
    }
}

int nv_rs_uvm_alloc_fault_ring(u32 gpu_id, u64 *dma_out, void **cpu_out,
                               void **dev_out, u32 *entries_out)
{
    struct device *dev;
    dma_addr_t dma = 0;
    void *cpu;
    struct page *p;

    if (!dma_out || !cpu_out || !dev_out || !entries_out)
        return -EINVAL;
    dev = nv_rs_uvm_dev_get(gpu_id);
    if (dev) {
        cpu = dma_alloc_coherent(dev, 4 * PAGE_SIZE, &dma, GFP_KERNEL);
        if (!cpu) {
            put_device(dev);
            return -ENOMEM;
        }
        memset(cpu, 0, 4 * PAGE_SIZE);
        *dma_out = (u64)dma;
        *cpu_out = cpu;
        *dev_out = dev;
        *entries_out = (4 * PAGE_SIZE) / 32;
        return 0;
    }
    /* Order 2 = 4 pages = 16 KiB = 512 x 32-byte NVC369_BUF_ENTRY slots. */
    p = alloc_pages(GFP_KERNEL_ACCOUNT | __GFP_ZERO, 2);
    if (!p)
        return -ENOMEM;
    *dma_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    *dev_out = NULL;
    *entries_out = (4 * PAGE_SIZE) / 32;
    return 0;
}

void nv_rs_uvm_free_fault_ring(void *dev_ptr, void *cpu_ptr, u64 dma_addr)
{
    struct device *dev = dev_ptr;
    if (!cpu_ptr) {
        if (dev)
            put_device(dev);
        return;
    }
    if (dev) {
        dma_free_coherent(dev, 4 * PAGE_SIZE, cpu_ptr, (dma_addr_t)dma_addr);
        put_device(dev);
    } else {
        __free_pages(virt_to_page(cpu_ptr), 2);
    }
}

u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr)
{
    if (!cpu_ptr)
        return 0;
    return (u64)PFN_PHYS(page_to_pfn(virt_to_page(cpu_ptr)));
}

u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu_ptr)
{
    struct device *dev;
    struct page *page;
    dma_addr_t dma;
    u64 existing = 0;
    int rc;

    if (!cpu_ptr)
        return 0;

    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    if (nv_rs_uvm_dma_find(cpu_ptr, gpu_id, &existing)) {
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        return existing;
    }
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);

    page = virt_to_page(cpu_ptr);
    dev = nv_rs_uvm_dev_get(gpu_id);
    if (!dev)
        return (u64)PFN_PHYS(page_to_pfn(page));
    /* Hold a page reference across the lifetime of the DMA mapping so concurrent
     * page release cannot reuse the page before dma_unmap_page() completes. */
    get_page(page);
    dma = dma_map_page(dev, page, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
    if (dma_mapping_error(dev, dma)) {
        put_page(page);
        put_device(dev);
        return 0;
    }

    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    rc = nv_rs_uvm_dma_insert(cpu_ptr, page, gpu_id, dev, (u64)dma, &existing);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    if (rc == 0)
        return (u64)dma;

    dma_unmap_page(dev, dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
    put_page(page);
    put_device(dev);
    return rc == 1 ? existing : 0;
}

/* Read-only batch of already mapped pages, never creates a DMA mapping.
 * The outer fault-service locks retain the existing range/engine lifetime;
 * this leaf mutex is acquired in the same order as cpu_to_dma(). */
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count);
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count)
{
    int matched;
    if (!cpu_pages || !count || count > 32 || !cpu_pages[0])
        return -1;
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    matched = nv_rs_uvm_dma_cached_prefix(cpu_pages, gpu_id, first_dma, count);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    return matched;
}

static void nv_rs_uvm_unmap_cpu_dma(void *cpu_ptr)
{
    struct nv_rs_uvm_cpu_dma_record rec;

    if (!cpu_ptr)
        return;
    for (;;) {
        bool found;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        found = nv_rs_uvm_dma_pop_cpu(cpu_ptr, &rec);
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!found)
            break;
        dma_unmap_page(rec.dev, (dma_addr_t)rec.dma, PAGE_SIZE, DMA_BIDIRECTIONAL);
        put_page(rec.page);
        put_device(rec.dev);
    }
}

void nv_rs_uvm_unmap_gpu_dev(struct device *dev)
{
    struct nv_rs_uvm_cpu_dma_record records[16] = {};
    u32 dead_head;

    if (!dev)
        return;
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    dead_head = nv_rs_uvm_dma_detach_dev(dev);
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
    while (dead_head) {
        u32 count, i;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        count = nv_rs_uvm_dma_pop_detached_batch(&dead_head, records, ARRAY_SIZE(records));
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!count)
            break;
        for (i = 0; i < count; i++) {
            dma_unmap_page(records[i].dev, (dma_addr_t)records[i].dma,
                           PAGE_SIZE, DMA_BIDIRECTIONAL);
            put_page(records[i].page);
            put_device(records[i].dev);
        }
    }
}

void nv_rs_uvm_retire_pci_dma(struct device *dev)
{
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_retire_gpu_page_trees(dev);
    nv_rs_uvm_unmap_gpu_dev(dev);
    mutex_unlock(&nv_rs_uvm_lock);
}

static void nv_rs_uvm_hmm_gpu_evict(u32 gpu_id);

/* GA10x end (ga10x.rs) calls this under the RM API node lock, before the GPU's kernel-side video memory allocator
 * and its BAR1 window go, at removal and before a suspend's teardown: the GPU's HMM device pages go back to system
 * memory first, while it can still copy (uvm_hmm_unregister_gpu, nv_rs_uvm_hmm_gpu_evict), then page trees with
 * tables there stop using them (same rmapi -> uvm order as elsewhere). */
void nv_rs_uvm_vid_area_ending(u32 gpu_id)
{
    nv_rs_uvm_hmm_gpu_evict(gpu_id);
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_vid_area_lost(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
}

bool nv_rs_uvm_gpu_in_use(u32 gpu_id)
{
    bool in_use;

    mutex_lock(&nv_rs_uvm_lock);
    in_use = nv_rs_uvm_gpu_has_va_space(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
    return in_use;
}

void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u32)) {
        smp_wmb();
        WRITE_ONCE(*(u32 *)((u8 *)cpu_ptr + offset), val);
    }
}

/* UVM kernel memory is charged to the caller's memory cgroup, as stock nvidia-uvm does
 * (uvm_mem.c NV_UVM_GFP_FLAGS_ACCOUNT). */
void *nv_rs_uvm_kvzalloc(size_t size)
{
    return kvzalloc(size, GFP_KERNEL_ACCOUNT);
}

/* Budget for eagerly allocated UVM kernel pages (semaphore pools, managed mmap ranges):
 * half of RAM, like the RM sysmem budget on a runtime engine. */
u64 nv_rs_uvm_eager_budget_bytes(void)
{
    return ((u64)totalram_pages() << PAGE_SHIFT) / 2;
}

void nv_rs_uvm_kvfree(void *ptr)
{
    kvfree(ptr);
}

void nv_rs_uvm_cond_resched(void)
{
    cond_resched();
}

/* The UVM tools commands that copy to or from user memory (nv_rs_uvm_file_tools_copy) run with no
 * lock held and take nv_rs_uvm_lock only around each look at the VA space, as stock uvm_tools.c
 * drops the VA space lock around its user copies: a user page fault under nv_rs_uvm_lock would
 * invert the order nv_rs_uvm_mmap takes (mmap_lock, then nv_rs_uvm_lock). */
void nv_rs_uvm_tools_lock(void)
{
    mutex_lock(&nv_rs_uvm_lock);
}

void nv_rs_uvm_tools_unlock(void)
{
    mutex_unlock(&nv_rs_uvm_lock);
}

/* Bytes not copied, as copy_to_user / copy_from_user. */
size_t nv_rs_uvm_copy_to_user(u64 user, const void *src, size_t len)
{
    return copy_to_user(u64_to_user_ptr(user), src, len);
}

size_t nv_rs_uvm_copy_from_user(void *dst, u64 user, size_t len)
{
    return copy_from_user(dst, u64_to_user_ptr(user), len);
}

int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out)
{
    struct page *p;
    if (!phys_out || !cpu_out)
        return -EINVAL;
    p = alloc_page(GFP_KERNEL_ACCOUNT | __GFP_ZERO);
    if (!p)
        return -ENOMEM;
    *phys_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    return 0;
}

void nv_rs_uvm_free_pt_page(void *cpu_ptr)
{
    if (!cpu_ptr)
        return;
    nv_rs_uvm_unmap_cpu_dma(cpu_ptr);
    free_page((unsigned long)cpu_ptr);
}

void nv_rs_uvm_write64_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                               bool coherent, u32 offset, u64 val)
{
    struct device *dev = dev_ptr;

    if (!cpu_ptr || offset > PAGE_SIZE - sizeof(u64))
        return;
    if (dev && !coherent)
        dma_sync_single_for_cpu(dev, (dma_addr_t)(dma_addr + offset),
                                sizeof(u64), DMA_TO_DEVICE);
    smp_wmb();
    WRITE_ONCE(*(u64 *)((u8 *)cpu_ptr + offset), val);
    if (dev && !coherent)
        dma_sync_single_for_device(dev, (dma_addr_t)(dma_addr + offset),
                                   sizeof(u64), DMA_TO_DEVICE);
}

static void nv_rs_uvm_store64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                            bool coherent, u32 first_offset,
                                            const u64 *vals, u32 count)
{
    struct device *dev = dev_ptr;
    size_t bytes;
    u64 *dst;
    u32 i;

    if (!cpu_ptr || count == 0 || count > PAGE_SIZE / sizeof(u64))
        return;
    bytes = (size_t)count * sizeof(u64);
    if (first_offset > PAGE_SIZE - bytes || (first_offset & (sizeof(u64) - 1)) != 0)
        return;
    if (dev && !coherent)
        dma_sync_single_for_cpu(dev, (dma_addr_t)(dma_addr + first_offset),
                                bytes, DMA_TO_DEVICE);
    smp_wmb();
    dst = (u64 *)((u8 *)cpu_ptr + first_offset);
    if (vals) {
        for (i = 0; i < count; i++)
            WRITE_ONCE(dst[i], vals[i]);
    } else {
        for (i = 0; i < count; i++)
            WRITE_ONCE(dst[i], 0);
    }
    smp_wmb();
    if (dev && !coherent)
        dma_sync_single_for_device(dev, (dma_addr_t)(dma_addr + first_offset),
                                   bytes, DMA_TO_DEVICE);
}

void nv_rs_uvm_write64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                     bool coherent, u32 first_offset,
                                     const u64 *vals, u32 count)
{
    if (!vals)
        return;
    nv_rs_uvm_store64_batch_for_dev(dev_ptr, cpu_ptr, dma_addr, coherent,
                                    first_offset, vals, count);
}

void nv_rs_uvm_zero64_batch_for_dev(void *dev_ptr, void *cpu_ptr, u64 dma_addr,
                                    bool coherent, u32 first_offset, u32 count)
{
    nv_rs_uvm_store64_batch_for_dev(dev_ptr, cpu_ptr, dma_addr, coherent,
                                    first_offset, NULL, count);
}

/*
 * The VA space's mm (HMM H2, 615 uvm_va_space_mm.c / uvm.c), for a VA space with an mm association
 * (nv_rs_uvm_file_mm_enabled):
 * - UVM_INITIALIZE keeps the creating mm in the VA-space file's handle with a reference on the structure (mmgrab,
 *   uvm_va_space_mm_register);
 * - UVM_MM_INITIALIZE on a second file takes a user reference on it (mmget_not_zero) and holds the VA-space file
 *   (fget), so that file outlives it;
 * - closing that mm file shuts the VA space down (nv_rs_uvm_file_mm_shutdown), then drops the structure
 *   reference, the user reference and the file (uvm_release_mm: mmdrop in uvm_va_space_mm_unregister, mmput,
 *   fput), with no lock held: mmput can tear the mm down, and that closes this module's VMAs;
 * - a VA-space file closed without an mm file drops the structure reference (uvm_va_space_destroy for
 *   UVM_VA_SPACE_MM_STATE_UNINITIALIZED).
 * mm and mm_uvm_file change under nv_rs_uvm_lock.
 *
 * HMM H3a: other users of the mm (the pageable-fault service, H3b) retain it with nv_rs_uvm_mm_retain while it is
 * bound (uvm_va_space_mm_retain, uvm_va_space_mm.c:241-268) and release it with nv_rs_uvm_mm_release; closing the mm
 * file stops new retainers, then waits for the last one before the mm goes (uvm_va_space_mm_shutdown's
 * last_retainer_wait_queue, :424-426). mm_alive and mm_retained change under mm_lock.
 */
struct nv_rs_uvm_handle {
    void *state;
    /* Per-file address_space (stock uvm_open, uvm.c:152-177) so unmap_mapping_range
     * never zaps PTEs of another /dev/nvidia-uvm open sharing the same offset. */
    struct address_space *mapping;
    /* Leaf rw_semaphore, as vma_wrapper->lock in stock uvm_cpu_insert_page: serializes
     * restoring vma->vm_page_prot from vma->vm_flags against concurrent inserts. */
    struct rw_semaphore vma_prot_lock;
    /* VA-space file: the mm the UVM_INITIALIZE that created the VA space grabbed; NULL once its mm file released
     * it, as uvm_release_mm clears va_space_mm.mm (uvm.c:245) */
    struct mm_struct *mm;
    /* mm file: the VA-space file it holds */
    struct file *mm_uvm_file;
    /* VA-space file: the mm is bound (UVM_VA_SPACE_MM_STATE_ALIVE) and how many hold it */
    spinlock_t mm_lock;
    bool mm_alive;
    unsigned int mm_retained;
    wait_queue_head_t mm_wait;
    /* VA-space file: __mmu_notifier_register succeeded on the mm (pageable access only) */
    bool mm_notifier;
    /* on nv_rs_uvm_handles, under nv_rs_uvm_lock: the fault worker finds the file of a deferred page by its state */
    struct list_head link;
    /* VA-space file: the HMM blocks of its mm. Only the fault worker adds one, while it retains the mm; they go
     * when the mm file's release has seen the last retainer leave, before the mm does. */
    struct list_head hmm_blocks;
};

/* Page protection for the CPU PTEs of a UVM VMA: vm_get_page_prot() as in stock, and on x86
 * _PAGE_DIRTY for writable PTEs, which saves the hardware dirty-bit update on the first CPU write
 * to each page (stock divergence SD-78). Dirty without _PAGE_RW marks a shadow stack on x86 (pfn_pte() warns about it), so
 * a read-only protection never gets it. */
static pgprot_t nv_rs_uvm_page_prot(vm_flags_t flags)
{
    pgprot_t prot = vm_get_page_prot(flags);

#ifdef CONFIG_X86
    if (pgprot_val(prot) & _PAGE_RW)
        prot = __pgprot(pgprot_val(prot) | _PAGE_DIRTY);
#endif
    return prot;
}

/* Sets vma->vm_page_prot to nv_rs_uvm_page_prot(vma->vm_flags) and returns handle->vma_prot_lock
 * held for reading, for the caller to keep across vm_insert_page(). Same lock sequence as stock
 * uvm_cpu_insert_page. The value has to be derived anew for every insert: x86 pgprot_modify()
 * keeps _PAGE_DIRTY, so mprotect(PROT_READ) leaves it in vm_page_prot without _PAGE_RW. */
static struct rw_semaphore *nv_rs_uvm_vma_prot_read_lock(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    struct rw_semaphore *lock = handle ? &handle->vma_prot_lock : NULL;
    pgprot_t target_prot = nv_rs_uvm_page_prot(vma->vm_flags);

    if (!lock)
        return NULL;
    down_read(lock);
    if (pgprot_val(vma->vm_page_prot) != pgprot_val(target_prot)) {
        up_read(lock);
        down_write(lock);
        if (pgprot_val(vma->vm_page_prot) != pgprot_val(target_prot))
            vma->vm_page_prot = target_prot;
        downgrade_write(lock);
    }
    return lock;
}

int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr)
{
    struct vm_area_struct *vma = vma_ptr;
    struct rw_semaphore *prot_lock;
    struct page *page;
    int rc;

    if (!vma || !cpu_ptr)
        return -EINVAL;
    page = virt_to_page(cpu_ptr);
    prot_lock = nv_rs_uvm_vma_prot_read_lock(vma);
    rc = vm_insert_page(vma, (unsigned long)addr, page);
    if (prot_lock)
        up_read(prot_lock);
    return rc;
}

/* Most pages one nv_rs_uvm_alloc_insert_pages call takes (the Rust caller's chunk). */
#define NV_RS_UVM_INSERT_BATCH 64u

/* Up to this size a mapping is filled from single pages: they come from the per-CPU lists, while splitting
 * blocks and merging them again costs more than it saves (measured on a TU102 at 2 and 4 MiB; blocks win at 16). */
#define NV_RS_UVM_SINGLE_PAGES_MAX (8ul << 20)

/* `count` zeroed order-0 pages into cpu_out (all NULL on entry), inserted at `addr`. A mapping over
 * NV_RS_UVM_SINGLE_PAGES_MAX takes high-order blocks. They are split, so each page is freed on its own by
 * nv_rs_uvm_free_pt_page(); a block that is not free at once is not waited for (no reclaim or compaction),
 * a smaller one is taken. On error the pages already in cpu_out stay the caller's. */
int nv_rs_uvm_alloc_insert_pages(void *vma_ptr, u64 addr, void **cpu_out, u32 count)
{
    struct vm_area_struct *vma = vma_ptr;
    struct page *pages[NV_RS_UVM_INSERT_BATCH];
    struct rw_semaphore *prot_lock;
    bool blocks;
    u32 done = 0, i;
    int rc = 0;

    if (!vma || !cpu_out || !count || count > NV_RS_UVM_INSERT_BATCH)
        return -EINVAL;
    blocks = vma->vm_end - vma->vm_start > NV_RS_UVM_SINGLE_PAGES_MAX;
    while (done < count) {
        unsigned int order = blocks ? ilog2(count - done) : 0;
        struct page *head = NULL;

        for (; order > 0; order--) {
            head = alloc_pages(((GFP_KERNEL_ACCOUNT | __GFP_ZERO) & ~__GFP_DIRECT_RECLAIM) | __GFP_NOWARN,
                               order);
            if (head) {
                split_page(head, order);
                break;
            }
        }
        if (!head)
            head = alloc_page(GFP_KERNEL_ACCOUNT | __GFP_ZERO);
        if (!head)
            return -ENOMEM;
        for (i = 0; i < (1u << order); i++, done++) {
            pages[done] = head + i;
            cpu_out[done] = page_address(head + i);
        }
    }
    prot_lock = nv_rs_uvm_vma_prot_read_lock(vma);
#ifdef NV_RS_HAVE_VM_INSERT_PAGES
    {
        unsigned long remaining = count;

        rc = vm_insert_pages(vma, (unsigned long)addr, pages, &remaining);
        if (!rc && remaining)
            rc = -EAGAIN;
    }
#else
    for (i = 0; i < count && !rc; i++)
        rc = vm_insert_page(vma, (unsigned long)addr + i * PAGE_SIZE, pages[i]);
#endif
    if (prot_lock)
        up_read(prot_lock);
    return rc;
}

static LIST_HEAD(nv_rs_uvm_handles);

struct mm_struct *nv_rs_uvm_mm_retain(struct nv_rs_uvm_handle *va)
{
    struct mm_struct *mm = NULL;

    if (!va)
        return NULL;
    spin_lock(&va->mm_lock);
    if (va->mm_alive && va->mm) {
        va->mm_retained++;
        mm = va->mm;
    }
    spin_unlock(&va->mm_lock);
    return mm;
}

void nv_rs_uvm_mm_release(struct nv_rs_uvm_handle *va)
{
    if (!va)
        return;
    spin_lock(&va->mm_lock);
    if (!WARN_ON(va->mm_retained == 0))
        va->mm_retained--;
    /* woken under mm_lock: the mm file's release sees no retainer only through nv_rs_uvm_mm_unretained, which takes
     * the same lock, so it cannot go on (and its fput free va) before this wake_up is done with va */
    if (va->mm_retained == 0 && !va->mm_alive)
        wake_up(&va->mm_wait);
    spin_unlock(&va->mm_lock);
}

static bool nv_rs_uvm_mm_unretained(struct nv_rs_uvm_handle *va)
{
    bool none;

    spin_lock(&va->mm_lock);
    none = va->mm_retained == 0;
    spin_unlock(&va->mm_lock);
    return none;
}

bool nv_rs_uvm_vma_is_managed(struct vm_area_struct *vma)
{
    return vma && vma->vm_file && vma->vm_file->f_op == &nv_rs_uvm_fops;
}

#define NV_RS_HMM_BLOCK_SIZE (2ull << 20)
#define NV_RS_HMM_BLOCK_PAGES (NV_RS_HMM_BLOCK_SIZE >> PAGE_SHIFT)

/* A uvm_va_block_t of an HMM range for one GPU (hmm_va_block_find_create, uvm_hmm.c [OGKM 615]): the 2 MiB-aligned
 * block around the fault clipped to its VMA and to the blocks beside it, with the MMU interval notifier over it and
 * the pages the GPU maps where the CPU has them (H3; migration is H4). */
/* Where one page's 4 KiB GPU PTE is (uvm_node.rs HmmPteSlot, opaque here). */
struct nv_rs_hmm_pte_slot {
    u64 words[8];
};

struct nv_rs_hmm_block {
    struct list_head link;
    u64 start;
    u64 end;
    u32 gpu_id;
    /* the GPU VA space (its tree's key in the fault buffer's instance table) the pages are mapped in */
    u64 va_space;
    /* the mm the block serves, only compared (nv_rs_uvm_hmm_addr_busy, nv_rs_uvm_hmm_retire_others) */
    const void *mm;
    struct nv_rs_hmm_notifier *notifier;
    /* the device every dma below is mapped for, NULL until the first */
    void *dev;
    /* by the page's place in its 2 MiB-aligned block: the hmm pfn, its dma address and, while the GPU maps it, where
     * its PTE is (HMM H3c: the invalidation clears it). All change under nv_rs_hmm_lock. */
    u64 pfn[NV_RS_HMM_BLOCK_PAGES];
    u64 dma[NV_RS_HMM_BLOCK_PAGES];
    struct nv_rs_hmm_pte_slot slot[NV_RS_HMM_BLOCK_PAGES];
    DECLARE_BITMAP(mapped, NV_RS_HMM_BLOCK_PAGES);
    /* pages the GPU may still translate to although their PTE or TLB entry could not be retired: their page is
     * referenced (nv_rs_hmm_pfn_get) and their dma kept until the tree goes (nv_rs_uvm_hmm_tree_gone) */
    DECLARE_BITMAP(held, NV_RS_HMM_BLOCK_PAGES);
    /* by page, the dma and hmm pfn a new PTE replaced while its TLB invalidate was not confirmed: referenced and
     * mapped until the page's next confirmed retirement or the tree's end drops them with the page */
    u64 stale_dma[NV_RS_HMM_BLOCK_PAGES];
    u64 stale_pfn[NV_RS_HMM_BLOCK_PAGES];
    /* by page, the hmm pfn of the device page that names this block (its zone_device_data, HMM H4), kept apart from
     * pfn[], which a retirement clears while the page stays in video memory: the block's release unlinks every one
     * (nv_rs_uvm_hmm_blocks_free). A device page is recorded at one page of a block at most (nv_rs_uvm_hmm_link);
     * an entry whose page has gone or names another block since is stale, and unlinking it does nothing. Under
     * nv_rs_hmm_lock. */
    u64 dev_pfn[NV_RS_HMM_BLOCK_PAGES];
    /* the tree's GPU VA space is kept whole or held (an unconfirmed channel stop): its pages are held instead of
     * unmapped by the normal retire/teardown paths (nv_rs_uvm_hmm_tree_held); a CPU invalidation still clears the
     * page's PTE and confirms the TLB invalidate before returning (nv_rs_uvm_hmm_retire_sync) */
    bool kept;
    /* a CPU invalidation callback is retiring pages of this block and drops nv_rs_hmm_lock between retries, so the
     * fault worker requeues its pages rather than mapping them meanwhile (nv_rs_uvm_hmm_invalidate) */
    unsigned int invalidating;
    /* the tree lost its video memory before its GPU's DMA was confirmed stopped: its pages are held until
     * nv_rs_uvm_hmm_gpu_quiesced */
    bool lost;
    /* nv_rs_uvm_hmm_blocks_free moved the block to the orphans while its notifier is being removed: a scan may drop
     * its pages but not free it (retire_link is that release's own list) */
    bool retiring;
    struct list_head retire_link;
    /* nv_rs_uvm_hmm_blocks_free: the pages it cleared, waiting for the one TLB invalidate of their GPU */
    DECLARE_BITMAP(releasing, NV_RS_HMM_BLOCK_PAGES);
};

extern bool nv_rs_uvm_hmm_clear_pte(const struct nv_rs_hmm_pte_slot *slot, u32 gpu_id);
extern bool nv_rs_uvm_hmm_tlb_invalidate(u32 gpu_id);
extern bool nv_rs_uvm_hmm_gpu_ending(u32 gpu_id);
extern void nv_rs_uvm_hmm_prepare(u32 gpu_id, u64 va_space, u64 address);

/* Page i's stale page (nv_rs_uvm_hmm_page_replaced) goes: the GPU's translation to it is retired. Under
 * nv_rs_hmm_lock. */
static void nv_rs_uvm_hmm_stale_drop(struct nv_rs_hmm_block *block, u64 i)
{
    if (block->stale_dma[i])
        nv_rs_hmm_dma_unmap(block->dev, block->stale_dma[i]);
    nv_rs_hmm_pfn_put(block->stale_pfn[i]);
    block->stale_dma[i] = 0;
    block->stale_pfn[i] = 0;
}

/* Page i's PTE now points at a new page, but its TLB invalidate was not confirmed: the page it replaced (`dma`,
 * `pfn`) stays referenced and mapped as page i's stale page until the next confirmed retirement of page i. A page is
 * not replaced again while it has one (nv_rs_uvm_hmm_map retires it first), so an older one is only met when that
 * order is broken, and then kept for good rather than reused. Under nv_rs_hmm_lock. */
static void nv_rs_uvm_hmm_page_replaced(struct nv_rs_hmm_block *block, u64 i, u64 dma, u64 pfn)
{
    nv_rs_hmm_pfn_get(pfn);
    if (block->stale_dma[i] || block->stale_pfn[i]) {
        /* leaked: referenced and mapped with nothing left to release them */
        return;
    }
    block->stale_dma[i] = dma;
    block->stale_pfn[i] = pfn;
}

/* Page i of block: its dma unmapped and forgotten, and a hold on it dropped. The caller holds nv_rs_hmm_lock, and the
 * GPU no longer translates to it. */
static void nv_rs_uvm_hmm_page_drop(struct nv_rs_hmm_block *block, u64 i)
{
    clear_bit(i, block->mapped);
    if (block->dma[i])
        nv_rs_hmm_dma_unmap(block->dev, block->dma[i]);
    if (test_and_clear_bit(i, block->held))
        nv_rs_hmm_pfn_put(block->pfn[i]);
    block->dma[i] = 0;
    block->pfn[i] = 0;
    nv_rs_uvm_hmm_stale_drop(block, i);
}

/* Page i of block stays allocated and DMA-mapped while the GPU may still translate to it: the CPU side may unmap,
 * migrate or free it now, and only the reference keeps it from being reused (a leak until the tree goes, never a
 * reuse). The caller holds nv_rs_hmm_lock. */
static void nv_rs_uvm_hmm_page_hold(struct nv_rs_hmm_block *block, u64 i)
{
    if (!test_and_set_bit(i, block->held))
        nv_rs_hmm_pfn_get(block->pfn[i]);
}

/* The first half of retiring pages [first, last] of block: the recorded PTEs cleared into `cleared`, and a page whose
 * PTE could not be cleared, or a page of a kept tree, held. True when a TLB invalidate must follow. The CPU
 * invalidation path does not use this: it clears even a kept tree's PTEs and retries until confirmed
 * (nv_rs_uvm_hmm_retire_sync). */
static bool nv_rs_uvm_hmm_retire_clear(struct nv_rs_hmm_block *block, u64 first, u64 last, unsigned long *cleared)
{
    bool any = false;
    u64 i;

    for (i = first; i <= last; i++) {
        if (!test_bit(i, block->mapped))
            continue;
        if (block->kept || !nv_rs_uvm_hmm_clear_pte(&block->slot[i], block->gpu_id)) {
            nv_rs_uvm_hmm_page_hold(block, i);
            continue;
        }
        set_bit(i, cleared);
        any = true;
    }
    return any;
}

/* The second half, once the TLB invalidate after the clears answered `flushed`: the cleared pages and the unmapped ones
 * dropped, or, when it failed, the cleared pages held (the GPU may still translate to them). */
static void nv_rs_uvm_hmm_retire_finish(struct nv_rs_hmm_block *block, u64 first, u64 last,
                                        const unsigned long *cleared, bool flushed)
{
    u64 i;

    for (i = first; i <= last; i++) {
        if (test_bit(i, cleared) && !flushed) {
            clear_bit(i, block->mapped);
            nv_rs_uvm_hmm_page_hold(block, i);
        } else if (test_bit(i, cleared) ||
                   (!test_bit(i, block->mapped) && !test_bit(i, block->held) && block->dma[i])) {
            nv_rs_uvm_hmm_page_drop(block, i);
        }
    }
}

/* The GPU side of retiring pages [first, last] of block (hmm_invalidate's unmap, uvm_hmm.c [OGKM 615]), with
 * nv_rs_hmm_lock held: the recorded PTEs cleared, one TLB invalidate of the GPU, then the pages' dma unmapped. A page
 * whose PTE could not be cleared, or whose clear the TLB invalidate did not confirm, or a page of a kept tree, is held
 * instead (nv_rs_uvm_hmm_page_hold): the caller may let the CPU side reuse the range once this returns. */
static bool nv_rs_uvm_hmm_retire(struct nv_rs_hmm_block *block, u64 first, u64 last)
{
    DECLARE_BITMAP(cleared, NV_RS_HMM_BLOCK_PAGES);
    bool flushed = true, confirmed;
    u64 i;

    bitmap_zero(cleared, NV_RS_HMM_BLOCK_PAGES);
    last = min_t(u64, last, NV_RS_HMM_BLOCK_PAGES - 1);
    if (nv_rs_uvm_hmm_retire_clear(block, first, last, cleared)) {
        flushed = nv_rs_uvm_hmm_tlb_invalidate(block->gpu_id);
        if (!flushed)
            pr_err_ratelimited("nvidia_rs: UVM: HMM invalidate: TLB invalidate of GPU %x failed; pages kept\n",
                               block->gpu_id);
    }
    nv_rs_uvm_hmm_retire_finish(block, first, last, cleared, flushed);
    /* confirmed: no page of the range is left mapped (a PTE that could not be cleared, or a kept tree's) and every
     * clear was flushed */
    confirmed = flushed && !block->kept;
    for (i = first; i <= last && confirmed; i++)
        confirmed = !test_bit(i, block->mapped);
    return confirmed;
}

/* One attempt at the GPU side of a CPU invalidation of pages [first, last] of block, under nv_rs_hmm_lock: every
 * recorded PTE in the range is cleared (also for a kept tree: holding its page does not stop a GPU write while the
 * CPU changes the page's mapping, e.g. for COW) and one TLB invalidate of the GPU confirmed. Pages stay referenced
 * and DMA-mapped (held) while confirmation is pending. True when the range has no mapped PTE and its TLB invalidate
 * is confirmed (or was not needed). */
static bool nv_rs_uvm_hmm_retire_pass(struct nv_rs_hmm_block *block, u64 first, u64 last)
{
    DECLARE_BITMAP(cleared, NV_RS_HMM_BLOCK_PAGES);
    bool flush_needed = false, mapped_left = false;
    u64 i;

    bitmap_zero(cleared, NV_RS_HMM_BLOCK_PAGES);
    for (i = first; i <= last; i++) {
        if (!test_bit(i, block->mapped))
            continue;
        if (!nv_rs_uvm_hmm_clear_pte(&block->slot[i], block->gpu_id)) {
            nv_rs_uvm_hmm_page_hold(block, i);
            mapped_left = true;
            continue;
        }
        set_bit(i, cleared);
    }
    for (i = first; i <= last; i++) {
        if (test_bit(i, cleared) || test_bit(i, block->held) || block->stale_dma[i] ||
            block->stale_pfn[i])
            flush_needed = true;
    }
    if (!flush_needed)
        return !mapped_left;
    if (!nv_rs_uvm_hmm_tlb_invalidate(block->gpu_id)) {
        /* not confirmed: a cleared page is held (reference and dma stay) until a retry answers */
        for (i = first; i <= last; i++) {
            if (test_bit(i, cleared)) {
                clear_bit(i, block->mapped);
                nv_rs_uvm_hmm_page_hold(block, i);
            }
        }
        return false;
    }
    for (i = first; i <= last; i++) {
        if (test_bit(i, cleared))
            clear_bit(i, block->mapped);
        if (test_bit(i, cleared) ||
            (!test_bit(i, block->mapped) &&
             (test_bit(i, block->held) || block->stale_dma[i] || block->stale_pfn[i])))
            nv_rs_uvm_hmm_page_drop(block, i);
    }
    for (i = first; i <= last; i++) {
        if (test_bit(i, block->mapped))
            return false;
    }
    return true;
}

/* hmm_invalidate's GPU side (uvm_hmm.c [OGKM 615]: the block's pages in the range unmapped from every GPU, and the
 * unmap waited for, before the callback returns): the recorded PTEs cleared, one TLB invalidate of the GPU, then the
 * pages' dma unmapped. Called by the notifier (hmm_adapter.c) under nv_rs_hmm_lock, without the UVM or RM API lock:
 * the PTE writes and the invalidate need neither (nv_rs_uvm_hmm_clear_pte, nv_rs_uvm_hmm_tlb_invalidate). Does not
 * return while the GPU may still translate to a page of the range that is not held. When an attempt is not confirmed
 * it drops nv_rs_hmm_lock while it sleeps and retries; block->invalidating keeps the fault worker from mapping pages of
 * the block meanwhile, and the callback is running on its notifier so block stays alive until it returns
 * (mmu_interval_notifier_remove waits for it). Once the GPU's end has begun no attempt can be confirmed any more (its
 * record is no longer published): the callback stops waiting, as stock's uvm_tracker_wait ends on the global fatal
 * error rather than spinning on (uvm_tracker.c [OGKM 615]), and the pages stay held, referenced and DMA-mapped, so a
 * GPU access that may still come reaches a page nobody reuses. They go when the GPU's DMA is confirmed stopped
 * (nv_rs_uvm_hmm_gpu_quiesced), or never. The wait thus never depends on nv_rs_uvm_hmm_gpu_quiesced, whose
 * nv_rs_uvm_lock a task that reclaims into this callback may hold. */
void nv_rs_uvm_hmm_invalidate(u64 cookie, u64 start, u64 end)
{
    struct nv_rs_hmm_block *block = (struct nv_rs_hmm_block *)(uintptr_t)cookie;
    u64 first, last;

    if (!block)
        return;
    start = max(start, block->start);
    end = min(end, block->end);
    if (start >= end)
        return;
    first = (start - (block->start & ~(NV_RS_HMM_BLOCK_SIZE - 1))) >> PAGE_SHIFT;
    last = (end - 1 - (block->start & ~(NV_RS_HMM_BLOCK_SIZE - 1))) >> PAGE_SHIFT;
    block->invalidating++;
    while (!nv_rs_uvm_hmm_retire_pass(block, first, last)) {
        if (nv_rs_uvm_hmm_gpu_ending(block->gpu_id)) {
            pr_err_ratelimited("nvidia_rs: UVM: HMM invalidate: GPU %x is ending; pages kept until its DMA stop is confirmed\n",
                               block->gpu_id);
            break;
        }
        nv_rs_hmm_unlock();
        msleep(1);
        nv_rs_hmm_lock();
    }
    block->invalidating--;
}

/* The GPU side of a CPU fault that moves the device page at `address` of block back to system memory (H4d, the unmap of
 * every mapped processor uvm_va_block_make_resident_copy does before it copies), under nv_rs_hmm_lock: one attempt,
 * as a CPU invalidation's (nv_rs_uvm_hmm_retire_pass: the PTE cleared also for a kept tree, whose held page would not
 * stop a GPU write). True when no GPU PTE of the page is left and its TLB invalidate is confirmed: only then may the
 * caller copy the page. Otherwise the page is held and the caller leaves it where it is. Unlike
 * nv_rs_uvm_hmm_invalidate it never drops nv_rs_hmm_lock: the fault does not run on the block's notifier, so a release
 * (nv_rs_uvm_hmm_blocks_free) could free the block while the lock is dropped. */
bool nv_rs_uvm_hmm_cpu_fault_retire(void *cookie, u64 address)
{
    struct nv_rs_hmm_block *block = cookie;
    u64 page;

    if (address < block->start || address >= block->end)
        return true;
    page = (address - (block->start & ~(NV_RS_HMM_BLOCK_SIZE - 1))) >> PAGE_SHIFT;
    return nv_rs_uvm_hmm_retire_pass(block, page, page);
}

/* No lock that the notifier's invalidate takes may be held: mmu_interval_notifier_remove waits for it. */
/* Blocks of closed files that still hold pages the GPU may translate to (nv_rs_uvm_hmm_blocks_free): kept until their
 * tree goes (nv_rs_uvm_hmm_tree_gone) or unload. Under nv_rs_hmm_lock. */
static LIST_HEAD(nv_rs_hmm_orphans);

/* Whether block still holds a page (held, or a stale page of an unconfirmed replacement). */
static bool nv_rs_uvm_hmm_block_keeps(const struct nv_rs_hmm_block *block)
{
    u64 i;

    if (!bitmap_empty(block->held, NV_RS_HMM_BLOCK_PAGES))
        return true;
    for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
        if (block->stale_dma[i] || block->stale_pfn[i])
            return true;
    }
    return false;
}

/* GPUs whose blocks one release retires at once: their TLB invalidates (a GPU beyond these gets none, and its cleared
 * pages are held) */
#define NV_RS_UVM_HMM_RELEASE_GPUS 32

static void nv_rs_uvm_hmm_blocks_free(struct nv_rs_uvm_handle *va)
{
    static struct {
        u32 gpu_id;
        bool used;
        bool flushed;
    } gpus[NV_RS_UVM_HMM_RELEASE_GPUS];
    struct nv_rs_hmm_block *block, *next;
    LIST_HEAD(blocks);
    u32 g;
    u64 i;
    bool keeps;

    /* uvm_hmm_va_space_destroy: the GPU unmaps every page first, as an invalidation does, while the blocks are still
     * on the file's list, so that a tree that goes or is kept meanwhile (nv_rs_uvm_hmm_tree_gone / _held, both under
     * nv_rs_hmm_lock) is seen; a page the GPU may still translate to (a kept tree, a failed TLB invalidate) keeps its
     * reference and dma until its tree goes or its GPU's DMA is confirmed stopped (the block then stays an orphan).
     * The blocks move to the orphans under the same lock, none with a slot still mapped: none is written again. */
    nv_rs_hmm_lock();
    /* three passes: every block's PTEs cleared, then one TLB invalidate per GPU that had any cleared (after the last of
     * its clears, so it covers them all), then each block's pages dropped or held as its GPU's invalidate answered */
    for (g = 0; g < NV_RS_UVM_HMM_RELEASE_GPUS; g++)
        gpus[g].used = false;
    list_for_each_entry(block, &va->hmm_blocks, link) {
        /* a device page still in the mm no longer names this block: its CPU fault finds no GPU PTE to retire (H4d).
         * By dev_pfn, which outlives the PTE records the retirement below and earlier ones clear */
        for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++)
            nv_rs_hmm_pfn_unlink(block->dev_pfn[i], block);
        bitmap_zero(block->releasing, NV_RS_HMM_BLOCK_PAGES);
        if (!nv_rs_uvm_hmm_retire_clear(block, 0, NV_RS_HMM_BLOCK_PAGES - 1, block->releasing))
            continue;
        for (g = 0; g < NV_RS_UVM_HMM_RELEASE_GPUS && gpus[g].used && gpus[g].gpu_id != block->gpu_id; g++)
            ;
        if (g < NV_RS_UVM_HMM_RELEASE_GPUS && !gpus[g].used) {
            gpus[g].used = true;
            gpus[g].gpu_id = block->gpu_id;
            gpus[g].flushed = false;
        }
    }
    for (g = 0; g < NV_RS_UVM_HMM_RELEASE_GPUS && gpus[g].used; g++)
        gpus[g].flushed = nv_rs_uvm_hmm_tlb_invalidate(gpus[g].gpu_id);
    list_for_each_entry(block, &va->hmm_blocks, link) {
        bool flushed = false;

        for (g = 0; g < NV_RS_UVM_HMM_RELEASE_GPUS && gpus[g].used; g++) {
            if (gpus[g].gpu_id == block->gpu_id)
                flushed = gpus[g].flushed;
        }
        nv_rs_uvm_hmm_retire_finish(block, 0, NV_RS_HMM_BLOCK_PAGES - 1, block->releasing, flushed);
        /* from here on no slot of the block is written: clear mapped only for the pages whose PTE this release
         * cleared (retire_clear set their releasing bit); a held page whose PTE could not be cleared (or a kept
         * tree's) keeps mapped set, so a concurrent CPU invalidation before the notifier goes clears its PTE first */
        for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
            if (test_bit(i, block->releasing))
                clear_bit(i, block->mapped);
        }
        /* the release's own list, while the block moves to the orphans below */
        block->retiring = true;
        list_add_tail(&block->retire_link, &blocks);
    }
    /* the blocks stay where the scans of a tree's loss, retirement and the GPU's quiescence find them
     * (nv_rs_uvm_hmm_tree_lost / _tree_gone / _gpu_quiesced walk the orphans), marked retiring so that none frees a
     * block whose notifier is still registered */
    list_splice_tail_init(&va->hmm_blocks, &nv_rs_hmm_orphans);
    nv_rs_hmm_unlock();
    /* mmu_interval_notifier_remove waits for a running invalidate, which takes nv_rs_hmm_lock: after it is dropped */
    list_for_each_entry_safe(block, next, &blocks, retire_link) {
        list_del(&block->retire_link);
        nv_rs_hmm_notifier_remove(block->notifier);
        nv_rs_hmm_lock();
        block->notifier = NULL;
        block->retiring = false;
        for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
            if (block->dma[i] && !test_bit(i, block->held) && !test_bit(i, block->mapped)) {
                nv_rs_hmm_dma_unmap(block->dev, block->dma[i]);
                block->dma[i] = 0;
                block->pfn[i] = 0;
            }
        }
        /* a page the GPU may still translate to stays held: the block that records it stays an orphan, where its
         * tree's retirement (nv_rs_uvm_hmm_tree_gone), its GPU's quiescence or unload lets it go, rather than with
         * the file */
        keeps = nv_rs_uvm_hmm_block_keeps(block);
        if (!keeps)
            list_del(&block->link);
        nv_rs_hmm_unlock();
        if (!keeps)
            kvfree(block);
    }
}

/* Every page of an orphan block goes: its tree is gone, its GPU's DMA stopped, or the module unloads. A block still
 * retiring (its notifier being removed, nv_rs_uvm_hmm_blocks_free) keeps its memory: that release frees it, now
 * without pages. Under nv_rs_hmm_lock. */
static void nv_rs_uvm_hmm_orphan_free(struct nv_rs_hmm_block *block)
{
    u64 i;

    for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
        if (block->dma[i] || test_bit(i, block->held) || block->stale_dma[i] || block->stale_pfn[i])
            nv_rs_uvm_hmm_page_drop(block, i);
    }
    block->lost = false;
    if (block->retiring)
        return;
    list_del(&block->link);
    kvfree(block);
}

/* Unload (nv_rs_uvm_node_exit, after every tree went): the orphans left, if any, go too, as the trees' own held
 * memory does there. */
static void nv_rs_uvm_hmm_orphans_free(void)
{
    struct nv_rs_hmm_block *block, *next;

    nv_rs_hmm_lock();
    list_for_each_entry_safe(block, next, &nv_rs_hmm_orphans, link)
        nv_rs_uvm_hmm_orphan_free(block);
    nv_rs_hmm_unlock();
}

/* HMM H3c: the tree (gpu_id, va_space) is destroyed or lost its video memory (uvm_node.rs): the GPU no longer walks
 * its tables, so every block page mapped in it forgets its PTE slot and its dma, and a held page is let go. The
 * caller holds nv_rs_uvm_lock, which keeps the handle list. */
void nv_rs_uvm_hmm_tree_gone(u32 gpu_id, u64 va_space)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block, *next;
    u64 i;

    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link) {
            if (block->gpu_id != gpu_id || block->va_space != va_space)
                continue;
            for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
                if (block->dma[i] || test_bit(i, block->mapped) || test_bit(i, block->held) ||
                    block->stale_dma[i] || block->stale_pfn[i])
                    nv_rs_uvm_hmm_page_drop(block, i);
            }
            block->kept = false;
        }
    }
    /* and the pages the closed files' blocks still held for it */
    list_for_each_entry_safe(block, next, &nv_rs_hmm_orphans, link) {
        if (block->gpu_id == gpu_id && block->va_space == va_space)
            nv_rs_uvm_hmm_orphan_free(block);
    }
    nv_rs_hmm_unlock();
}

/* The tree (gpu_id, va_space) lost its video memory (uvm_node.rs lose_vid_area, at GA10x end before the GPU's
 * teardown): its PTE slots are not written again (the tables are gone), but the GPU has not been shown to have stopped
 * yet, so every page a block recorded for it stays held with its DMA mapping (nv_rs_uvm_hmm_page_hold) until the GPU's
 * DMA is confirmed stopped (nv_rs_uvm_hmm_gpu_quiesced); without that confirmation they stay held. The caller holds
 * nv_rs_uvm_lock, which keeps the handle list. */
static void nv_rs_uvm_hmm_block_lost(struct nv_rs_hmm_block *block)
{
    u64 i;

    for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
        if (block->dma[i] || test_bit(i, block->mapped))
            nv_rs_uvm_hmm_page_hold(block, i);
        clear_bit(i, block->mapped);
    }
    block->kept = false;
    block->lost = true;
}

void nv_rs_uvm_hmm_tree_lost(u32 gpu_id, u64 va_space)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block;

    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link) {
            if (block->gpu_id == gpu_id && block->va_space == va_space)
                nv_rs_uvm_hmm_block_lost(block);
        }
    }
    list_for_each_entry(block, &nv_rs_hmm_orphans, link) {
        if (block->gpu_id == gpu_id && block->va_space == va_space)
            nv_rs_uvm_hmm_block_lost(block);
    }
    nv_rs_hmm_unlock();
}

/* GA10x end confirmed the GPU's DMA stopped (ga10x.rs, next to rmapi_node::on_ga10x_dma_quiesced): no translation
 * of this GPU can be used any more, so every block of it drops its pages now (also a kept tree's, and pages a CPU
 * invalidation callback was waiting to retire: its retry then finds nothing left), orphans left without pages go with
 * them, and so do the pages its unconfirmed HMM copies kept (nv_rs_hmm_kept_release). Called under the RM API node
 * lock; takes nv_rs_uvm_lock for the handle list. */
void nv_rs_uvm_hmm_gpu_quiesced(u32 gpu_id)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block, *next;
    u64 i;

    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link) {
            if (block->gpu_id != gpu_id)
                continue;
            for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
                if (test_bit(i, block->mapped))
                    (void)nv_rs_uvm_hmm_clear_pte(&block->slot[i], block->gpu_id);
                if (block->dma[i] || test_bit(i, block->mapped) || test_bit(i, block->held) ||
                    block->stale_dma[i] || block->stale_pfn[i])
                    nv_rs_uvm_hmm_page_drop(block, i);
            }
            block->lost = false;
            block->kept = false;
        }
    }
    list_for_each_entry_safe(block, next, &nv_rs_hmm_orphans, link) {
        if (block->gpu_id == gpu_id)
            nv_rs_uvm_hmm_orphan_free(block);
    }
    nv_rs_hmm_unlock();
    mutex_unlock(&nv_rs_uvm_lock);
    /* and the system pages its unconfirmed HMM copies kept (H4) */
    nv_rs_hmm_kept_release(gpu_id);
}

/* The tree (gpu_id, va_space) keeps its GPU VA space whole or holds it (an unconfirmed channel stop, uvm_node.rs
 * hold_gpu_va_space / keep_gpu_va_space): its PTEs are not changed from now on, so the blocks mapped in it hold their
 * pages instead of unmapping them, until the tree goes. The caller holds nv_rs_uvm_lock. */
void nv_rs_uvm_hmm_tree_held(u32 gpu_id, u64 va_space)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block;

    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link) {
            if (block->gpu_id == gpu_id && block->va_space == va_space)
                block->kept = true;
        }
    }
    nv_rs_hmm_unlock();
}

/* The pages [first, last] of block that [start, end] (inclusive) covers, when block is one of the tree (gpu_id,
 * va_space) and overlaps it. */
static bool nv_rs_uvm_hmm_block_span(const struct nv_rs_hmm_block *block, u32 gpu_id, u64 va_space, u64 start,
                                     u64 end, u64 *first, u64 *last)
{
    u64 base = block->start & ~(NV_RS_HMM_BLOCK_SIZE - 1);

    if (block->gpu_id != gpu_id || block->va_space != va_space || end < block->start || start >= block->end)
        return false;
    *first = (max(start, block->start) - base) >> PAGE_SHIFT;
    *last = (min(end, block->end - 1) - base) >> PAGE_SHIFT;
    return true;
}

/* A VA range is about to hold [start, end] (inclusive) of the VA space the tree (gpu_id, va_space) belongs to: pages
 * the pageable-fault service mapped there are retired first (nv_rs_uvm_hmm_retire), as stock reclaims the HMM blocks
 * a new range overlaps before inserting it (uvm_va_range_initialize_reclaim -> uvm_hmm_va_block_reclaim), so the
 * range never shares an address with a live pageable translation. True when that is confirmed: every PTE there
 * cleared, and a TLB invalidate that covers them answered (also for a page held from an earlier unconfirmed
 * retirement). False leaves the blocks as they are (a held page keeps its slot, for the next retirement to retry):
 * the range is not created. The caller holds nv_rs_uvm_lock (a UVM ioctl), which keeps the handle list and the trees.
 * The RM API node lock is not needed, and UVM_CREATE_EXTERNAL_RANGE comes without it: the PTE writes and the TLB
 * invalidate are those of nv_rs_uvm_hmm_invalidate, under nv_rs_hmm_lock, which a GPU's end waits for before its record
 * is freed (nv_rs_uvm_gpu_unpublished). */
/* nv_rs_uvm_hmm_range_taken's first pass over one block: the block's pages of the range retired, *confirmed cleared
 * when a retirement is not confirmed, *held set when a page of the range is still held from an earlier one. */
static void nv_rs_uvm_hmm_span_retire(struct nv_rs_hmm_block *block, u32 gpu_id, u64 va_space, u64 start, u64 end,
                                      bool *confirmed, bool *held)
{
    u64 first, last, i;

    if (!nv_rs_uvm_hmm_block_span(block, gpu_id, va_space, start, end, &first, &last))
        return;
    if (!nv_rs_uvm_hmm_retire(block, first, last))
        *confirmed = false;
    for (i = first; i <= last; i++) {
        if (test_bit(i, block->held) || block->stale_dma[i] || block->stale_pfn[i])
            *held = true;
    }
}

/* Once the extra invalidate answered: the block's held pages of the range go (reference, DMA mapping, stale page).
 * A lost tree's stay held until its GPU's DMA is confirmed stopped (nv_rs_uvm_hmm_gpu_quiesced). Whether any page of
 * the block was looked at (it covers the range and its tree is not lost). */
static bool nv_rs_uvm_hmm_span_drop(struct nv_rs_hmm_block *block, u32 gpu_id, u64 va_space, u64 start, u64 end)
{
    u64 first, last, i;

    if (block->lost || !nv_rs_uvm_hmm_block_span(block, gpu_id, va_space, start, end, &first, &last))
        return false;
    for (i = first; i <= last; i++) {
        if (!test_bit(i, block->mapped) &&
            (test_bit(i, block->held) || block->stale_dma[i] || block->stale_pfn[i]))
            nv_rs_uvm_hmm_page_drop(block, i);
    }
    return true;
}

bool nv_rs_uvm_hmm_range_taken(u32 gpu_id, u64 va_space, u64 start, u64 end)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block, *next;
    bool confirmed = true, held = false;

    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link)
            nv_rs_uvm_hmm_span_retire(block, gpu_id, va_space, start, end, &confirmed, &held);
    }
    /* blocks of closed files that still hold pages of this tree are held just the same */
    list_for_each_entry(block, &nv_rs_hmm_orphans, link)
        nv_rs_uvm_hmm_span_retire(block, gpu_id, va_space, start, end, &confirmed, &held);
    /* a page held from an earlier retirement whose TLB invalidate failed may still be translated: one more
     * invalidate, after every retirement above, must answer before the range may take the address */
    if (confirmed && held)
        confirmed = nv_rs_uvm_hmm_tlb_invalidate(gpu_id);
    if (confirmed && held) {
        list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
            list_for_each_entry(block, &handle->hmm_blocks, link)
                nv_rs_uvm_hmm_span_drop(block, gpu_id, va_space, start, end);
        }
        /* and the closed files' blocks: an orphan of the range left without any page is freed (a retiring block is
         * freed by its release) */
        list_for_each_entry_safe(block, next, &nv_rs_hmm_orphans, link) {
            if (nv_rs_uvm_hmm_span_drop(block, gpu_id, va_space, start, end) && !block->retiring &&
                !nv_rs_uvm_hmm_block_keeps(block)) {
                list_del(&block->link);
                kvfree(block);
            }
        }
    }
    nv_rs_hmm_unlock();
    return confirmed;
}

/* GA10x end (ga10x.rs), right after the GPU's record left its slot: an HMM invalidation that got the record before
 * holds nv_rs_hmm_lock until it is done with it, so taking the lock once waits for it before the record is freed;
 * later ones find no GPU (their TLB invalidate fails, and their pages are held). */
void nv_rs_uvm_gpu_unpublished(u32 gpu_id)
{
    (void)gpu_id;
    nv_rs_hmm_lock();
    nv_rs_hmm_unlock();
}

/* A new block, charged to the memory cgroup of the process whose mm it serves: the fault worker allocates it, and
 * GFP_KERNEL_ACCOUNT alone would charge the worker (uvm_mem.c's rule: UVM kernel memory goes to its user). */
static struct nv_rs_hmm_block *nv_rs_uvm_hmm_block_alloc(struct mm_struct *mm)
{
    struct nv_rs_hmm_block *block;
#if IS_ENABLED(CONFIG_MEMCG)
    struct mem_cgroup *memcg = get_mem_cgroup_from_mm(mm), *old = set_active_memcg(memcg);

    block = kvzalloc(sizeof(*block), GFP_KERNEL_ACCOUNT);
    set_active_memcg(old);
    mem_cgroup_put(memcg);
#else
    block = kvzalloc(sizeof(*block), GFP_KERNEL_ACCOUNT);
#endif
    return block;
}

/* The block of gpu_id that covers addr, created over the hole around it when there is none (uvm_hmm.c's
 * uvm_range_tree_find_hole_in). The caller holds the mmap_lock for read and retains the mm. */
static struct nv_rs_hmm_block *nv_rs_uvm_hmm_block(struct nv_rs_uvm_handle *va, struct mm_struct *mm, u32 gpu_id,
                                                   u64 va_space, u64 addr, u64 vm_start, u64 vm_end)
{
    struct nv_rs_hmm_block *block, *found = NULL;
    u64 start = max(vm_start, addr & ~(NV_RS_HMM_BLOCK_SIZE - 1));
    u64 end = min(vm_end, (addr & ~(NV_RS_HMM_BLOCK_SIZE - 1)) + NV_RS_HMM_BLOCK_SIZE);

    /* only this worker adds blocks, but nv_rs_uvm_hmm_tree_gone walks the list under nv_rs_hmm_lock */
    nv_rs_hmm_lock();
    list_for_each_entry(block, &va->hmm_blocks, link) {
        /* a GPU VA space registered again on this file has a new tree: the old one's blocks are not reused */
        if (block->gpu_id != gpu_id || block->va_space != va_space)
            continue;
        if (addr >= block->start && addr < block->end) {
            found = block;
            break;
        }
        if (block->end <= addr)
            start = max(start, block->end);
        else if (block->start > addr)
            end = min(end, block->start);
    }
    nv_rs_hmm_unlock();
    if (found)
        return found;
    /* mmu_interval_notifier_insert under the mmap_lock needs the notifier registered at UVM_INITIALIZE
     * (uvm_va_space_mm_register), as in the module */
    if (!READ_ONCE(va->mm_notifier) || start >= end)
        return NULL;
    block = nv_rs_uvm_hmm_block_alloc(mm);
    if (!block)
        return NULL;
    block->start = start;
    block->end = end;
    block->gpu_id = gpu_id;
    block->va_space = va_space;
    block->mm = mm;
    if (nv_rs_hmm_notifier_insert(mm, start, end - start, (u64)(uintptr_t)block, &block->notifier)) {
        kvfree(block);
        return NULL;
    }
    nv_rs_hmm_lock();
    list_add(&block->link, &va->hmm_blocks);
    nv_rs_hmm_unlock();
    return block;
}

extern void nv_rs_uvm_file_refuse_pageable(void *file);

/* The mm's MMU notifier could not be registered for the VA space of `va`: it no longer advertises or services
 * pageable access (uvm_node.rs). Takes nv_rs_uvm_lock; called with none of our locks held. */
static void nv_rs_uvm_refuse_pageable(struct nv_rs_uvm_handle *va)
{
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_refuse_pageable(va->state);
    mutex_unlock(&nv_rs_uvm_lock);
}

/* One deferred page through the worker's pass. */
struct nv_rs_uvm_deferred {
    /* the VA-space file with its mm retained; NULL when it has no live mm (the page fails) */
    struct nv_rs_uvm_handle *va;
    struct mm_struct *mm;
    struct nv_rs_hmm_block *block;
    u32 gpu_id;
    u64 va_space;
    u64 addr;
    bool write;
    /* the VA space lets its pageable memory move: no UVM_INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS */
    bool migrations;
    /* 0: pfn and seq hold the page; -EBUSY: queued again; other: the page fails */
    int err;
    u64 pfn;
    unsigned long seq;
    /* a dma the new page replaced, unmapped after the pass (nv_rs_uvm_hmm_resolved invalidated the TLB) */
    u64 stale;
    /* H4c: the GPU's device memory, a pre-allocated page of it (`vid`, held until a migration takes it), the
     * migration's state, and whether the migration answered the page (mapped there, not in the pass) */
    struct nv_rs_hmm_devmem *devmem;
    struct nv_rs_hmm_migration *mig;
    u64 vid;
    bool vid_held;
    bool migrated;
};

/* the deferred pages of one pass: at most the Rust side's table (hmm_faults::DEFERRED_PAGES) */
#define NV_RS_UVM_HMM_PASS_MAX 64
static struct nv_rs_uvm_deferred nv_rs_uvm_hmm_work[NV_RS_UVM_HMM_PASS_MAX];

extern bool nv_rs_uvm_hmm_next(void **state, u32 *gpu_id, u64 *va_space, u64 *address, bool *write,
                               bool *migrations);
/* uvm_node.rs: HMM_NOT_MAPPED, HMM_MAPPED, or HMM_WRITTEN (the PTE is in the table, its TLB invalidate not
 * confirmed) */
#define NV_RS_HMM_NOT_MAPPED 0u
#define NV_RS_HMM_MAPPED 1u
#define NV_RS_HMM_WRITTEN 2u
extern u32 nv_rs_uvm_hmm_resolved(u32 gpu_id, u64 va_space, u64 address, bool write, u64 dma, bool video,
                                  bool writable, bool requeue, struct nv_rs_hmm_pte_slot *slot);
extern void nv_rs_uvm_hmm_requeue_resolving(void);
extern bool nv_rs_uvm_hmm_pending(void);

/* Under nv_rs_uvm_lock: each deferred page's VA-space file with its mm retained (uvm_va_space_mm_or_current_retain),
 * so the file stays until the pass releases it. */
static u32 nv_rs_uvm_hmm_collect(void)
{
    u32 n = 0;

    while (n < NV_RS_UVM_HMM_PASS_MAX) {
        struct nv_rs_uvm_deferred *d = &nv_rs_uvm_hmm_work[n];
        struct nv_rs_uvm_handle *handle;
        void *state = NULL;

        memset(d, 0, sizeof(*d));
        if (!nv_rs_uvm_hmm_next(&state, &d->gpu_id, &d->va_space, &d->addr, &d->write, &d->migrations))
            break;
        list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
            if (handle->state == state) {
                d->mm = nv_rs_uvm_mm_retain(handle);
                if (d->mm)
                    d->va = handle;
                break;
            }
        }
        n++;
    }
    return n;
}

/* HMM H4c: migration to the faulting GPU's video memory (uvm_hmm_va_block_service_locked). Off until the CPU side
 * (H4d, migrate_to_ram) and the teardown of device pages (H4e) exist: before H4d a CPU access to a migrated page would
 * get SIGBUS. Pageable faults then keep H3's mapping of the system page. */
static bool nv_rs_uvm_hmm_migration;
module_param_named(uvm_hmm_migration, nv_rs_uvm_hmm_migration, bool, 0444);
MODULE_PARM_DESC(uvm_hmm_migration,
                 "HMM: migrate pageable memory to the faulting GPU (stock always does; nvidia_rs bring-up, default off)");

extern u64 nv_rs_uvm_hmm_vram_bytes(u32 gpu_id);

/* Each GPU's device-private pages (uvm_devmem.c), set up at its first migration. When the GPU goes they go back to
 * system memory and the device is retired (nv_rs_uvm_hmm_gpu_evict): a retired device keeps its slot, never found for
 * a GPU again, until its last root goes (nv_rs_uvm_hmm_roots_release), so a GPU bound later at the same gpu_id sets up
 * its own. */
#define NV_RS_UVM_DEVMEM_GPUS 32
static struct {
    u32 gpu_id;
    struct nv_rs_hmm_devmem *devmem;
} nv_rs_uvm_devmem[NV_RS_UVM_DEVMEM_GPUS];
static DEFINE_MUTEX(nv_rs_uvm_devmem_mutex);

/* Slot i's empty roots go back to the RM video allocator, a retired device's too: after a suspend its GPU and their
 * RM objects are still there, and after a removal the objects went with the GPU, so giving them back finds nothing. A
 * retired device of a GPU whose DMA is quarantined keeps its roots (nv_rs_uvm_hmm_vram_roots_held): their RM objects
 * were kept reserved, and go once its stop is confirmed. A retired device without roots goes back to the ranges kept
 * for reuse and frees its slot. Under the RM API node lock and the device mutex. */
static void nv_rs_uvm_hmm_slot_release(u32 i)
{
    struct nv_rs_hmm_devmem *devmem = nv_rs_uvm_devmem[i].devmem;
    u64 offset;
    u32 handle;
    bool dead;

    if (!devmem)
        return;
    dead = nv_rs_hmm_devmem_dead(devmem);
    if (dead && nv_rs_uvm_hmm_vram_roots_held(nv_rs_uvm_devmem[i].gpu_id))
        return;
    while (nv_rs_hmm_devmem_take_empty_root(devmem, &offset, &handle))
        nv_rs_uvm_hmm_vram_root_free(nv_rs_uvm_devmem[i].gpu_id, handle);
    if (dead && !nv_rs_hmm_devmem_has_roots(devmem)) {
        nv_rs_hmm_devmem_put(devmem);
        nv_rs_uvm_devmem[i].devmem = NULL;
    }
}

/* Before video memory of `gpu_id` is taken for HMM again (a new device after a suspend, or a new root): the emptied
 * roots of its retired devices go back first, so that a root whose last device page went back to system memory only
 * after the GPU's end (the CPU access to a page that could not move then) does not keep its video memory from the
 * GPU's new device until a VA space ends. `keep`, the device a caller still uses, stays. Under the RM API node lock
 * and the device mutex. */
static void nv_rs_uvm_hmm_dead_roots_release(u32 gpu_id, const struct nv_rs_hmm_devmem *keep)
{
    u32 i;

    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++) {
        if (nv_rs_uvm_devmem[i].devmem && nv_rs_uvm_devmem[i].devmem != keep &&
            nv_rs_uvm_devmem[i].gpu_id == gpu_id && nv_rs_hmm_devmem_dead(nv_rs_uvm_devmem[i].devmem))
            nv_rs_uvm_hmm_slot_release(i);
    }
}

/* The device memory of `gpu_id`, set up on first use over its client heap, after its retired devices' empty roots
 * went back (nv_rs_uvm_hmm_dead_roots_release). Sleeps; called without the UVM lock and mmap_lock. NULL when it cannot
 * be set up now (the RM API lock busy, no heap, no device-private support). The RM API node lock comes before the
 * device mutex, so it is only tried here. */
static struct nv_rs_hmm_devmem *nv_rs_uvm_devmem_get(u32 gpu_id)
{
    struct nv_rs_hmm_devmem *devmem = NULL;
    u32 i, free_slot = NV_RS_UVM_DEVMEM_GPUS;
    u64 bytes;

    mutex_lock(&nv_rs_uvm_devmem_mutex);
    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++) {
        if (nv_rs_uvm_devmem[i].devmem && nv_rs_uvm_devmem[i].gpu_id == gpu_id &&
            !nv_rs_hmm_devmem_dead(nv_rs_uvm_devmem[i].devmem)) {
            devmem = nv_rs_uvm_devmem[i].devmem;
            goto out;
        }
    }
    if (!nv_rs_rmapi_node_trylock())
        goto out;
    nv_rs_uvm_hmm_dead_roots_release(gpu_id, NULL);
    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS && free_slot == NV_RS_UVM_DEVMEM_GPUS; i++) {
        if (!nv_rs_uvm_devmem[i].devmem)
            free_slot = i;
    }
    bytes = free_slot == NV_RS_UVM_DEVMEM_GPUS ? 0 : nv_rs_uvm_hmm_vram_bytes(gpu_id);
    nv_rs_rmapi_node_unlock();
    if (!bytes || nv_rs_hmm_devmem_get(gpu_id, bytes, &devmem)) {
        devmem = NULL;
        goto out;
    }
    nv_rs_uvm_devmem[free_slot].gpu_id = gpu_id;
    nv_rs_uvm_devmem[free_slot].devmem = devmem;
out:
    mutex_unlock(&nv_rs_uvm_devmem_mutex);
    return devmem;
}

/* Whether `block` (a device page's zone_device_data) is one of the VA space `ctx`'s blocks. The list does not change
 * meanwhile: the mm file's release runs this after the last retainer, so the worker adds no block. */
static bool nv_rs_uvm_hmm_block_of(void *block, void *ctx)
{
    struct nv_rs_uvm_handle *va = ctx;
    struct nv_rs_hmm_block *b;

    if (!block)
        return false;
    list_for_each_entry(b, &va->hmm_blocks, link) {
        if ((void *)b == block)
            return true;
    }
    return false;
}

/* Whether block `b` of `mm` over `addr` has its PTE there, or a held or stale page the GPU may still translate to. */
static bool nv_rs_uvm_hmm_block_busy(const struct nv_rs_hmm_block *b, const void *mm, u64 addr)
{
    u64 i = (addr >> PAGE_SHIFT) & (NV_RS_HMM_BLOCK_PAGES - 1);

    if (b->mm != mm || addr < b->start || addr >= b->end)
        return false;
    return test_bit(i, b->mapped) || test_bit(i, b->held) || b->stale_dma[i] || b->stale_pfn[i];
}

/* Whether a CPU invalidation of `addr` in `mm` would wait for a GPU: some block over it, of any file on the mm or a
 * closed one, is busy there (nv_rs_uvm_hmm_invalidate retries until that GPU's TLB invalidate is confirmed or its DMA
 * stops). Under nv_rs_uvm_lock, which keeps the handle list, and nv_rs_hmm_lock. */
static bool nv_rs_uvm_hmm_addr_busy(const void *mm, u64 addr)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *b;

    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(b, &handle->hmm_blocks, link) {
            if (nv_rs_uvm_hmm_block_busy(b, mm, addr))
                return true;
        }
    }
    list_for_each_entry(b, &nv_rs_hmm_orphans, link) {
        if (nv_rs_uvm_hmm_block_busy(b, mm, addr))
            return true;
    }
    return false;
}

/* Whether the address of device page `hmm_pfn`, which names `block`, is busy (nv_rs_uvm_hmm_addr_busy): evicting it
 * then would have the CPU invalidation in migrate_device_range wait for that GPU's quiescence while the eviction holds
 * locks the quiescence needs (nv_rs_uvm_lock; at GPU removal the RM API node lock too). Without a record of the page
 * its address is not known here; the block does not map it then. Under nv_rs_uvm_lock and nv_rs_hmm_lock. */
static bool nv_rs_uvm_hmm_page_busy(const struct nv_rs_hmm_block *block, u64 hmm_pfn)
{
    u64 i;

    for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
        if (block->dev_pfn[i] == hmm_pfn)
            return nv_rs_uvm_hmm_addr_busy(block->mm,
                                           (block->start & ~(NV_RS_HMM_BLOCK_SIZE - 1)) + (i << PAGE_SHIFT));
    }
    return false;
}

/* The VA space's end evicts the device pages of its blocks (nv_rs_uvm_hmm_evict), except one whose address is busy:
 * the block's release unlinks it (nv_rs_uvm_hmm_blocks_free). */
static bool nv_rs_uvm_hmm_va_evictable(void *block, u64 hmm_pfn, void *ctx)
{
    return nv_rs_uvm_hmm_block_of(block, ctx) && !nv_rs_uvm_hmm_page_busy(block, hmm_pfn);
}

/* GPU removal evicts every device page a block holds (nv_rs_uvm_hmm_gpu_evict), except one whose address is busy. A
 * page no block holds (its VA space ended without it moving back) has no address known here, so it is not evicted
 * under the RM API node lock either: its next CPU access gets a zeroed page (nv_rs_hmm_devmem_migrate_to_ram). */
static bool nv_rs_uvm_hmm_gpu_evictable(void *block, u64 hmm_pfn, void *ctx)
{
    (void)ctx;
    return block && !nv_rs_uvm_hmm_page_busy(block, hmm_pfn);
}

/* Every device's empty roots go back (nv_rs_uvm_hmm_slot_release). The RM API node lock comes before the device mutex,
 * so the device mutex is never held while waiting for the node lock: a GPU teardown holding that lock can wait for the
 * fault worker, which may wait for the device mutex in nv_rs_uvm_devmem_get. Called with no lock held. */
static void nv_rs_uvm_hmm_roots_release(void)
{
    u32 i;

    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_devmem_mutex);
    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++)
        nv_rs_uvm_hmm_slot_release(i);
    mutex_unlock(&nv_rs_uvm_devmem_mutex);
    nv_rs_rmapi_node_unlock();
}

/* Tries of an eviction before the device pages left are given up. Stock retries until done (uvm_hmm.c:340-368): its
 * pages always move in the end, while here a page whose address a GPU may still translate is skipped, and the RM API
 * node lock or a page lock can be busy for a while (stock divergence SD-114). */
#define NV_RS_UVM_HMM_EVICT_TRIES 1000

/* uvm_hmm_unregister_gpu at the VA space's end (uvm_hmm.c:322-375): its GPU PTEs retired first (a device page then
 * holds no translation the GPU may use), then its device pages back to system memory before its blocks go, then the
 * emptied roots go back. Retried as stock (a device-private page cannot be pinned), up to NV_RS_UVM_HMM_EVICT_TRIES: a
 * page left then stays in video memory, unlinked from the blocks, until a CPU access or its GPU's removal moves it.
 * No lock is held; takes the device mutex, then nv_rs_uvm_lock for the handle list. */
static void nv_rs_uvm_hmm_evict(struct nv_rs_uvm_handle *va)
{
    struct nv_rs_hmm_block *block;
    u32 i, left, tries = 0;

    if (list_empty(&va->hmm_blocks))
        return;
    nv_rs_hmm_lock();
    list_for_each_entry(block, &va->hmm_blocks, link)
        nv_rs_uvm_hmm_retire(block, 0, NV_RS_HMM_BLOCK_PAGES - 1);
    nv_rs_hmm_unlock();
    do {
        left = 0;
        mutex_lock(&nv_rs_uvm_devmem_mutex);
        mutex_lock(&nv_rs_uvm_lock);
        for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++) {
            if (nv_rs_uvm_devmem[i].devmem)
                left += nv_rs_hmm_devmem_evict(nv_rs_uvm_devmem[i].devmem, nv_rs_uvm_hmm_va_evictable, va, false);
        }
        mutex_unlock(&nv_rs_uvm_lock);
        mutex_unlock(&nv_rs_uvm_devmem_mutex);
        if (left)
            msleep(1);
    } while (left && ++tries < NV_RS_UVM_HMM_EVICT_TRIES);
    if (left)
        pr_warn("nvidia_rs: UVM: HMM: %u device pages could not go back to system memory; left in video memory\n",
                left);
    nv_rs_uvm_hmm_roots_release();
}

/* uvm_hmm_unregister_gpu at GPU removal (uvm_va_space_unregister_gpu for each VA space, uvm_hmm.c:322-375), from GA10x
 * end while the GPU can still copy, before its video memory and client objects go (nv_rs_uvm_vid_area_ending, under
 * the RM API node lock; also before a suspend's teardown, which loses video memory): the GPU's HMM PTEs are retired,
 * every device page of the GPU goes back to system memory (a zeroed page when the copy fails, as stock), the emptied
 * roots go back, and the device is retired (nv_rs_hmm_devmem_set_dead): no migration, CPU fault or root allocation
 * uses its video memory again. A page that cannot move now (its address busy, see nv_rs_uvm_hmm_page_busy, or still
 * busy after NV_RS_UVM_HMM_EVICT_TRIES) stays, and its next CPU access gets a zeroed page. Takes the device mutex, then
 * nv_rs_uvm_lock. */
static void nv_rs_uvm_hmm_gpu_evict(u32 gpu_id)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *block;
    struct nv_rs_hmm_devmem *devmem = NULL;
    u32 i, left = 0, tries = 0, root_handle;
    u64 offset;

    mutex_lock(&nv_rs_uvm_devmem_mutex);
    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++) {
        if (nv_rs_uvm_devmem[i].devmem && nv_rs_uvm_devmem[i].gpu_id == gpu_id &&
            !nv_rs_hmm_devmem_dead(nv_rs_uvm_devmem[i].devmem)) {
            devmem = nv_rs_uvm_devmem[i].devmem;
            break;
        }
    }
    if (!devmem) {
        mutex_unlock(&nv_rs_uvm_devmem_mutex);
        return;
    }
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_hmm_lock();
    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(block, &handle->hmm_blocks, link) {
            if (block->gpu_id == gpu_id)
                nv_rs_uvm_hmm_retire(block, 0, NV_RS_HMM_BLOCK_PAGES - 1);
        }
    }
    nv_rs_hmm_unlock();
    do {
        left = nv_rs_hmm_devmem_evict(devmem, nv_rs_uvm_hmm_gpu_evictable, NULL, true);
        if (left)
            msleep(1);
    } while (left && ++tries < NV_RS_UVM_HMM_EVICT_TRIES);
    mutex_unlock(&nv_rs_uvm_lock);
    if (left)
        pr_warn("nvidia_rs: UVM: HMM: GPU %x goes with %u device pages not moved back to system memory\n", gpu_id,
                left);
    while (nv_rs_hmm_devmem_take_empty_root(devmem, &offset, &root_handle))
        nv_rs_uvm_hmm_vram_root_free(gpu_id, root_handle);
    nv_rs_hmm_devmem_set_dead(devmem);
    if (!nv_rs_hmm_devmem_has_roots(devmem)) {
        nv_rs_hmm_devmem_put(devmem);
        nv_rs_uvm_devmem[i].devmem = NULL;
    }
    mutex_unlock(&nv_rs_uvm_devmem_mutex);
}

/* uvm_devmem_deinit at module unload: every VA space is gone, so the roots are empty and the ranges are kept for
 * nv_rs_hmm_devmem_exit. */
static void nv_rs_uvm_hmm_devmem_release(void)
{
    u32 i;

    nv_rs_uvm_hmm_roots_release();
    mutex_lock(&nv_rs_uvm_devmem_mutex);
    for (i = 0; i < NV_RS_UVM_DEVMEM_GPUS; i++) {
        if (nv_rs_uvm_devmem[i].devmem)
            nv_rs_hmm_devmem_put(nv_rs_uvm_devmem[i].devmem);
        nv_rs_uvm_devmem[i].devmem = NULL;
    }
    mutex_unlock(&nv_rs_uvm_devmem_mutex);
}

/* Before mmap_lock: the GPU's device memory and a free page of it (uvm_va_block_populate_pages_gpu: stock pre-allocates
 * the destination before migrate_vma_setup locks the source). A new 2 MiB root comes from the RM video allocator when
 * every root is full, after the emptied roots of the GPU's retired devices went back
 * (nv_rs_uvm_hmm_dead_roots_release): its record is allocated first, so that once the video memory is, the root joins
 * the device or goes back under the same hold of the RM API lock, which also sees whether the GPU went meanwhile.
 * Nothing held on failure: the page keeps H3's path. */
static void nv_rs_uvm_hmm_prealloc(struct nv_rs_uvm_deferred *d)
{
    struct nv_rs_hmm_root *root;
    u64 offset = 0;
    u32 handle = 0;
    int err;

    d->devmem = nv_rs_uvm_devmem_get(d->gpu_id);
    if (!d->devmem)
        return;
    d->mig = nv_rs_hmm_migration_alloc();
    if (!d->mig)
        return;
    if (nv_rs_hmm_devmem_alloc_page(d->devmem, &d->vid)) {
        root = nv_rs_hmm_root_alloc();
        if (!root)
            return;
        if (!nv_rs_rmapi_node_trylock()) {
            nv_rs_hmm_root_free(root);
            return;
        }
        mutex_lock(&nv_rs_uvm_devmem_mutex);
        nv_rs_uvm_hmm_dead_roots_release(d->gpu_id, d->devmem);
        mutex_unlock(&nv_rs_uvm_devmem_mutex);
        err = nv_rs_hmm_devmem_dead(d->devmem) ? -ENODEV : nv_rs_uvm_hmm_vram_root_alloc(d->gpu_id, &offset, &handle);
        if (!err && nv_rs_hmm_devmem_add_root(d->devmem, root, offset, handle)) {
            nv_rs_uvm_hmm_vram_root_free(d->gpu_id, handle);
            err = -EINVAL;
        }
        nv_rs_rmapi_node_unlock();
        if (err) {
            nv_rs_hmm_root_free(root);
            return;
        }
        if (nv_rs_hmm_devmem_alloc_page(d->devmem, &d->vid))
            return;
    }
    d->vid_held = true;
}

/* The device page at video memory `vid` of `devmem` now names page `page` of `block`, whether or not the GPU maps it
 * yet (H4d: a CPU fault on it retires that PTE; the block's release unlinks it), and an older record of the same page
 * in the block goes, so the page has one address here (nv_rs_uvm_hmm_page_busy). Under nv_rs_hmm_lock. */
static void nv_rs_uvm_hmm_link(struct nv_rs_hmm_block *block, u64 page, struct nv_rs_hmm_devmem *devmem, u64 vid)
{
    u64 pfn = nv_rs_hmm_devmem_hmm_pfn(devmem, vid), i;

    for (i = 0; i < NV_RS_HMM_BLOCK_PAGES; i++) {
        if (block->dev_pfn[i] == pfn)
            block->dev_pfn[i] = 0;
    }
    block->dev_pfn[page] = pfn;
    nv_rs_hmm_devmem_set_block(devmem, vid, block);
}

/* Before the page at `addr` of `block` moves: every other block over it in the mm, of another GPU or of another file
 * on the mm, stops translating it, as stock's uvm_va_block_make_resident_copy unmaps every mapped processor before the
 * copy (uvm_va_block.c:4792-4804). The notifier skips the driver's own migration (hmm_invalidate's owner filter,
 * uvm_hmm.c:447-449), so nothing else retires them. True when every retirement is confirmed; a page whose retirement
 * is not is held (nv_rs_uvm_hmm_retire) and the caller does not copy it. The faulting block's own mapping of the page
 * is the caller's (nv_rs_uvm_hmm_migrate). Under nv_rs_uvm_lock, which keeps the handle list, and nv_rs_hmm_lock. */
static bool nv_rs_uvm_hmm_retire_others(const struct nv_rs_hmm_block *block, u64 addr)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_hmm_block *b;
    u64 i = (addr >> PAGE_SHIFT) & (NV_RS_HMM_BLOCK_PAGES - 1);
    bool confirmed = true;

    list_for_each_entry(handle, &nv_rs_uvm_handles, link) {
        list_for_each_entry(b, &handle->hmm_blocks, link) {
            if (b != block && b->mm == block->mm && addr >= b->start && addr < b->end &&
                !nv_rs_uvm_hmm_retire(b, i, i))
                confirmed = false;
        }
    }
    return confirmed;
}

/* uvm_hmm_va_block_service_locked for the page, under mmap_lock: a system page this block's GPU maps already stays in
 * system memory and H3 answers it, while a device page of this block's (_SAME) is mapped again where it is; otherwise
 * every other block's translation of it retired and confirmed (nv_rs_uvm_hmm_retire_others; one that is not keeps the
 * page in system memory, held there), the copy to the pre-allocated device page, migrate_vma_pages, the device page
 * linked to the block whether or not the GPU maps it, the video page mapped on the GPU (nv_rs_uvm_hmm_resolved, which
 * also invalidates the TLB, so a system page H3 had mapped is no longer reached), and only then migrate_vma_finalize
 * (uvm_hmm_gpu_fault_finalize_and_map), so no GPU maps a released page. The RM API and UVM locks come before mmap_lock,
 * so they are only tried here (reports/hmm-rea §13.2): busy, the page is queued again. Nothing isolated, a GPU that
 * went (nv_rs_hmm_devmem_dead) or a failed copy leaves the page to H3's system mapping; a copy the GPU may still
 * complete keeps its source page and its destination's video memory (nv_rs_hmm_migrate_keep). Sets d->migrated when the
 * page was answered here. */
static void nv_rs_uvm_hmm_migrate(struct nv_rs_uvm_deferred *d, bool writable)
{
    struct nv_rs_hmm_block *block = d->block;
    u64 page = (d->addr >> PAGE_SHIFT) & (NV_RS_HMM_BLOCK_PAGES - 1);
    u64 vid = d->vid, src = 0, stale = 0, old_pfn;
    void *dev = NULL;
    u32 res;
    int what, err;
    bool held;

    /* a held page stays where it is until its tree goes (nv_rs_uvm_hmm_page_hold), and a block a CPU invalidation is
     * retiring is not mapped into meanwhile (nv_rs_uvm_hmm_map queues the page again); both under nv_rs_hmm_lock */
    nv_rs_hmm_lock();
    held = test_bit(page, block->held) || block->invalidating;
    nv_rs_hmm_unlock();
    if (held)
        return;
    what = nv_rs_hmm_migrate_setup(d->mig, d->devmem, d->mm, d->addr, block);
    if (what < 0)
        return;
    if (what == NV_RS_HMM_MIGRATE_NONE)
        goto finalize;
    if (what == NV_RS_HMM_MIGRATE_SAME) {
        vid = nv_rs_hmm_migrate_same_offset(d->mig, d->devmem);
    } else {
        /* the page is the migration's now: if it does not move, migrate_vma_finalize gives it back (page_free) */
        nv_rs_hmm_migrate_dst(d->mig, d->devmem, vid);
        d->vid_held = false;
        src = nv_rs_hmm_migrate_src_dma(d->mig, d->gpu_id, &dev);
        /* the copy is not submitted without the records that keep both pages if it is not confirmed */
        if (!src || !nv_rs_hmm_migrate_reserve_keep(d->mig))
            goto drop;
    }
    if (!nv_rs_rmapi_node_trylock()) {
        d->err = -EBUSY;
        goto drop;
    }
    if (!mutex_trylock(&nv_rs_uvm_lock)) {
        nv_rs_rmapi_node_unlock();
        d->err = -EBUSY;
        goto drop;
    }
    /* its GPU went since the device memory was found: its gpu_id may name another GPU by now (checked under the RM API
     * lock, which the removal holds) */
    if (nv_rs_hmm_devmem_dead(d->devmem)) {
        mutex_unlock(&nv_rs_uvm_lock);
        nv_rs_rmapi_node_unlock();
        goto drop;
    }
    /* as nv_rs_uvm_hmm_map: a page whose earlier replacement is still unconfirmed is not replaced again before a TLB
     * invalidate retires that one; while it fails the page stays where it is and its fault waits for the next pass */
    nv_rs_hmm_lock();
    /* A translation that is not confirmed gone may still take a GPU write the copy would miss: the page stays in system
     * memory. This block's own GPU mapping of the system page (H3, perhaps with an invalidate still unconfirmed) is
     * not retired here: an unconfirmed retire would hold the page, and H3 does not map a held page, so the fault
     * would fail; H3 answers it instead, mapping the page where it is. A device page of this block (_SAME) is not
     * copied: its own mapping (a video PTE, perhaps with an invalidate still unconfirmed) is written again below, as
     * fill_dst_pfn's same_devmem case leaves the page where it is (uvm_hmm.c:2141-2149 [OGKM 615]); H3's
     * hmm_range_fault would move it back to system memory instead. Another block's that is not confirmed is held
     * (not -EBUSY: a kept tree's never confirms). */
    if ((what == NV_RS_HMM_MIGRATE_COPY && test_bit(page, block->mapped)) ||
        !nv_rs_uvm_hmm_retire_others(block, d->addr)) {
        nv_rs_hmm_unlock();
        mutex_unlock(&nv_rs_uvm_lock);
        nv_rs_rmapi_node_unlock();
        goto drop;
    }
    if (block->stale_dma[page] || block->stale_pfn[page]) {
        if (!nv_rs_uvm_hmm_tlb_invalidate(block->gpu_id)) {
            nv_rs_hmm_unlock();
            mutex_unlock(&nv_rs_uvm_lock);
            nv_rs_rmapi_node_unlock();
            d->err = -EBUSY;
            goto drop;
        }
        nv_rs_uvm_hmm_stale_drop(block, page);
    }
    nv_rs_hmm_unlock();
    err = what == NV_RS_HMM_MIGRATE_COPY ? nv_rs_uvm_hmm_copy(d->gpu_id, vid, true, src, false, PAGE_SIZE) : 0;
    if (err) {
        if (err == -ETIMEDOUT) {
            /* the GPU may still read the source and write the destination: both are kept, before the RM API lock goes
             * so that a teardown taking it next releases them */
            nv_rs_hmm_migrate_keep(d->mig, d->gpu_id, dev, src);
            src = 0;
        }
        mutex_unlock(&nv_rs_uvm_lock);
        nv_rs_rmapi_node_unlock();
        goto drop;
    }
    /* the kernel may still decline the move: then finalize gives the destination back itself */
    if (what == NV_RS_HMM_MIGRATE_COPY && !nv_rs_hmm_migrate_commit(d->mig)) {
        mutex_unlock(&nv_rs_uvm_lock);
        nv_rs_rmapi_node_unlock();
        goto finalize;
    }
    /* the PTE table exists before nv_rs_hmm_lock is taken: no allocation under it (H3c) */
    nv_rs_uvm_hmm_prepare(d->gpu_id, d->va_space, d->addr);
    nv_rs_hmm_lock();
    if (test_bit(page, block->held)) {
        /* held since the check above (an invalidation whose TLB invalidate failed): the page moves all the same, and
         * the hold's reference keeps the system page until its tree goes; the PTE and its record stay untouched */
        res = nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, false, NULL);
    } else if (block->invalidating) {
        /* an invalidation started since: the page moves, its fault waits for the pass after the invalidation */
        res = nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, true, NULL);
        if (test_bit(page, block->mapped))
            nv_rs_uvm_hmm_retire(block, page, page);
    } else {
        res = nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, vid, true, writable, false,
                                     &block->slot[page]);
        /* the page moves all the same: a GPU mapping of the system page H3 made goes before finalize frees it */
        if (res == NV_RS_HMM_NOT_MAPPED && test_bit(page, block->mapped))
            nv_rs_uvm_hmm_retire(block, page, page);
    }
    /* the page is in video memory now, mapped or not: it names this block, so that a CPU fault on it retires this
     * PTE and the block's release unlinks it */
    nv_rs_uvm_hmm_link(block, page, d->devmem, vid);
    if (res != NV_RS_HMM_NOT_MAPPED) {
        old_pfn = block->pfn[page];
        set_bit(page, block->mapped);
        stale = block->dma[page];
        block->dma[page] = 0;
        /* the device page, so that a hold on it (nv_rs_uvm_hmm_page_hold) keeps its video memory from reuse */
        block->pfn[page] = nv_rs_hmm_devmem_hmm_pfn(d->devmem, vid);
        if (stale && res == NV_RS_HMM_WRITTEN) {
            /* the GPU may still translate to the system page H3 had mapped: it outlives finalize, tracked as the
             * page's stale page until a confirmed retirement */
            nv_rs_uvm_hmm_page_replaced(block, page, stale, old_pfn);
            stale = 0;
        } else if (res == NV_RS_HMM_MAPPED) {
            nv_rs_uvm_hmm_stale_drop(block, page);
        }
    }
    nv_rs_hmm_unlock();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    d->migrated = true;
    goto finalize;
drop:
    /* nothing copied: migrate_vma_finalize must not install the uncopied device page */
    if (what == NV_RS_HMM_MIGRATE_COPY)
        nv_rs_hmm_migrate_drop_dst(d->mig);
finalize:
    nv_rs_hmm_migrate_finalize(d->mig);
    if (src)
        nv_rs_hmm_dma_unmap(dev, src);
    if (stale)
        nv_rs_hmm_dma_unmap(block->dev, stale);
}

/* Without the UVM and RM API locks: hmm_range_fault on the page (hmm_make_resident_cpu, uvm_hmm.c), under the mm's
 * mmap_lock taken first (uvm_va_space_mm.h's lock order); with migration on, a page that may move goes to the GPU
 * first (H4c, residency as block_select_processor_residency without policy: the faulting GPU unless
 * uvm_hmm_must_use_sysmem). */
static void nv_rs_uvm_hmm_fault(struct nv_rs_uvm_deferred *d)
{
    u64 vm_start = 0, vm_end = 0;
    bool writable = false, io_pfnmap = false;

    if (!d->va) {
        d->err = -ESRCH;
        return;
    }
    /* uvm_va_space_mm_register's __mmu_notifier_register, if UVM_INITIALIZE did not do it (no GPU serviced pageable
     * faults yet then, or it failed): pageable access may have come on since, and blocks need it; none of our locks
     * is held here (it takes the mmap_lock for write). The worker must not sleep on the mmap_lock: a CPU invalidation
     * callback holds it while it waits for the GPU to retire, and GPU teardown stops this worker before reporting
     * quiescence; -EBUSY requeues the page instead. */
    if (!READ_ONCE(d->va->mm_notifier)) {
        int nrc = nv_rs_hmm_register_mm_try(d->mm);
        if (nrc == -EBUSY) {
            d->err = -EBUSY;
            return;
        }
        if (!nrc) {
            WRITE_ONCE(d->va->mm_notifier, true);
        } else {
            /* no notifier, no block: the VA space stops advertising pageable access, and the page fails */
            nv_rs_uvm_refuse_pageable(d->va);
            d->err = -ENOMEM;
            return;
        }
    }
    /* pageable.migrations_enabled: the module switch (stock's uvm_disable_sam_migration) and the VA space's opt-out
     * (uvm_va_space_init_pageable_migrations_enabled); without it the page stays in system memory
     * (uvm_hmm_must_use_sysmem, uvm_hmm.c:4027-4028) */
    if (nv_rs_uvm_hmm_migration && d->migrations)
        nv_rs_uvm_hmm_prealloc(d);
    if (!mmap_read_trylock(d->mm)) {
        d->err = -EBUSY;
        goto release;
    }
    d->err = nv_rs_hmm_vma_check(d->mm, d->addr, &vm_start, &vm_end, &writable, &io_pfnmap);
    if (!d->err && (io_pfnmap || (d->write && !writable)))
        d->err = -EFAULT;
    if (!d->err) {
        d->block = nv_rs_uvm_hmm_block(d->va, d->mm, d->gpu_id, d->va_space, d->addr, vm_start, vm_end);
        if (!d->block)
            d->err = -ENOMEM;
    }
    if (!d->err && d->vid_held && !nv_rs_hmm_must_use_sysmem(d->mm, d->addr))
        nv_rs_uvm_hmm_migrate(d, writable);
    if (!d->err && !d->migrated)
        d->err = nv_rs_hmm_range_fault(d->block->notifier, d->addr, 1, d->write, &d->pfn, &d->seq);
    mmap_read_unlock(d->mm);
release:
    if (d->vid_held) {
        nv_rs_hmm_devmem_free_page(d->devmem, d->vid);
        d->vid_held = false;
    }
    nv_rs_hmm_migration_free(d->mig);
    d->mig = NULL;
}

/* Under both locks and nv_rs_hmm_lock, the page unchanged since hmm_range_fault: its dma for the GPU, then the GPU PTE
 * (nv_rs_uvm_hmm_resolved). A dma the new page replaced is returned for the caller to unmap, only once the TLB
 * invalidate after the new PTE was confirmed; when it was not, the replaced page is held (the GPU may still translate
 * to it), and when the PTE was not written at all the old page stays as it was. */
static u64 nv_rs_uvm_hmm_map(struct nv_rs_uvm_deferred *d)
{
    struct nv_rs_hmm_block *block = d->block;
    u64 page, dma = 0, old_dma, old_pfn;
    void *dev = NULL;
    bool fresh = false;
    u32 res;

    /* the mm file's release started: the VA space is shut down (UVM_VA_SPACE_MM_STATE_RELEASED) */
    if (d->err || !d->va || !block || !READ_ONCE(d->va->mm_alive)) {
        nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, false, NULL);
        return 0;
    }
    /* a CPU invalidation callback is retiring this block and has dropped nv_rs_hmm_lock between retries: do not
     * map into it meanwhile, queue the page for the pass after it finishes */
    if (block->invalidating) {
        nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, true, NULL);
        return 0;
    }
    page = (d->addr >> PAGE_SHIFT) & (NV_RS_HMM_BLOCK_PAGES - 1);
    /* a held page is not replaced: its dma and reference stay until the tree goes */
    if (test_bit(page, block->held)) {
        nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, false, NULL);
        return 0;
    }
    /* a page whose earlier replacement is still unconfirmed is not replaced again before that one is retired: a TLB
     * invalidate first, and while it fails the page waits for the next pass */
    if ((block->stale_dma[page] || block->stale_pfn[page]) && block->pfn[page] != d->pfn) {
        if (!nv_rs_uvm_hmm_tlb_invalidate(block->gpu_id)) {
            nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, true, NULL);
            return 0;
        }
        nv_rs_uvm_hmm_stale_drop(block, page);
    }
    old_dma = block->dma[page];
    old_pfn = block->pfn[page];
    if (old_dma && old_pfn == d->pfn) {
        dma = old_dma;
        old_dma = 0;
    } else {
        dma = nv_rs_hmm_dma_map(block->gpu_id, d->pfn, &dev);
        fresh = dma != 0;
        /* every page of a block is mapped for its one GPU's device */
        if (dma && !block->dev)
            block->dev = dev;
    }
    res = nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, dma, false,
                                 nv_rs_hmm_pfn_writable(d->pfn), false, &block->slot[page]);
    if (res == NV_RS_HMM_NOT_MAPPED) {
        /* nothing written: the old PTE, if any, still points at the old page, which stays; the new dma goes */
        if (fresh)
            nv_rs_hmm_dma_unmap(block->dev, dma);
        return 0;
    }
    set_bit(page, block->mapped);
    block->dma[page] = dma;
    block->pfn[page] = d->pfn;
    /* a confirmed invalidate after this PTE also retires what an earlier unconfirmed one left */
    if (res == NV_RS_HMM_MAPPED)
        nv_rs_uvm_hmm_stale_drop(block, page);
    if (old_dma && res == NV_RS_HMM_WRITTEN) {
        /* the GPU may still translate to the replaced page: it stays referenced and mapped until page's next
         * confirmed retirement */
        nv_rs_uvm_hmm_page_replaced(block, page, old_dma, old_pfn);
        return 0;
    }
    return old_dma;
}

/* After the worker's fault passes: hmm_range_fault for each deferred page without the locks, then, with them, the
 * pages mapped and answered. A page that changed meanwhile is queued again; when a lock is busy, every taken page is
 * queued again by the next pass's collect. The GPU's next fault on an answered page is replayed or cancelled. */
static void nv_rs_uvm_hmm_pass(void)
{
    u32 i, n = 0;

    if (!mutex_trylock(&nv_rs_uvm_lock))
        return;
    /* pages an earlier pass took but did not answer (its second-stage locks were busy) are queued again first, so
     * the pending check sees them */
    nv_rs_uvm_hmm_requeue_resolving();
    if (nv_rs_uvm_hmm_pending())
        n = nv_rs_uvm_hmm_collect();
    mutex_unlock(&nv_rs_uvm_lock);
    if (!n)
        return;
    for (i = 0; i < n; i++)
        nv_rs_uvm_hmm_fault(&nv_rs_uvm_hmm_work[i]);
    /* only tried, as the fault passes do: the RM API side may stop this worker while it holds the lock */
    if (nv_rs_rmapi_node_trylock()) {
        if (mutex_trylock(&nv_rs_uvm_lock)) {
            /* the PTE tables exist before nv_rs_hmm_lock is taken: no allocation under it (H3c) */
            for (i = 0; i < n; i++) {
                struct nv_rs_uvm_deferred *d = &nv_rs_uvm_hmm_work[i];

                if (!d->err && !d->migrated)
                    nv_rs_uvm_hmm_prepare(d->gpu_id, d->va_space, d->addr);
            }
            nv_rs_hmm_lock();
            for (i = 0; i < n; i++) {
                struct nv_rs_uvm_deferred *d = &nv_rs_uvm_hmm_work[i];

                /* a page the migration answered is mapped already (H4c) */
                if (d->migrated)
                    continue;
                if (d->err == -EBUSY || (!d->err && nv_rs_hmm_read_retry(d->block->notifier, d->seq))) {
                    nv_rs_uvm_hmm_resolved(d->gpu_id, d->va_space, d->addr, d->write, 0, false, false, true, NULL);
                    continue;
                }
                d->stale = nv_rs_uvm_hmm_map(d);
            }
            nv_rs_hmm_unlock();
            mutex_unlock(&nv_rs_uvm_lock);
        }
        nv_rs_rmapi_node_unlock();
    }
    for (i = 0; i < n; i++) {
        struct nv_rs_uvm_deferred *d = &nv_rs_uvm_hmm_work[i];

        if (d->stale)
            nv_rs_hmm_dma_unmap(d->block->dev, d->stale);
        if (d->va)
            nv_rs_uvm_mm_release(d->va);
    }
}
static int nv_rs_uvm_open(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle;
    int err;
    if (nv_rs_uvm_file_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_uvm_file_size() > 4 * 1024 * 1024)
        return -EINVAL;
    handle = kzalloc(sizeof(*handle), GFP_KERNEL_ACCOUNT);
    if (!handle)
        return -ENOMEM;
    init_rwsem(&handle->vma_prot_lock);
    spin_lock_init(&handle->mm_lock);
    init_waitqueue_head(&handle->mm_wait);
    INIT_LIST_HEAD(&handle->link);
    INIT_LIST_HEAD(&handle->hmm_blocks);
    handle->state = kvmalloc(nv_rs_uvm_file_size(), GFP_KERNEL_ACCOUNT);
    if (!handle->state) {
        kfree(handle);
        return -ENOMEM;
    }
    handle->mapping = kzalloc(sizeof(*handle->mapping), GFP_KERNEL_ACCOUNT);
    if (!handle->mapping) {
        kvfree(handle->state);
        kfree(handle);
        return -ENOMEM;
    }
    address_space_init_once(handle->mapping);
    handle->mapping->host = inode;
    handle->mapping->a_ops = inode->i_mapping->a_ops;
    memcpy(handle->state, nv_rs_uvm_file_template(), nv_rs_uvm_file_size());
    nv_rs_rmapi_node_lock();
    err = nv_rs_uvm_file_init(handle->state);
    nv_rs_rmapi_node_unlock();
    if (err) {
        kfree(handle->mapping);
        kvfree(handle->state);
        kfree(handle);
        return err;
    }
    file->f_mapping = handle->mapping;
    mutex_lock(&nv_rs_uvm_lock);
    list_add(&handle->link, &nv_rs_uvm_handles);
    mutex_unlock(&nv_rs_uvm_lock);
    file->private_data = handle;
    return 0;
}

static int nv_rs_uvm_release(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct mm_struct *mm = NULL;
    (void)inode;
    if (!handle)
        return 0;
    nv_rs_uvm_lock_with_node(false);
    if (handle->mm_uvm_file) {
        /* uvm_release_mm: the VA space is shut down before its mm goes */
        struct nv_rs_uvm_handle *va = handle->mm_uvm_file->private_data;

        nv_rs_uvm_file_mm_shutdown(va->state);
        /* UVM_VA_SPACE_MM_STATE_RELEASED: no new retainers */
        spin_lock(&va->mm_lock);
        va->mm_alive = false;
        spin_unlock(&va->mm_lock);
        mm = va->mm;
        va->mm = NULL;
    } else {
        /* a VA space whose mm was never bound (uvm_va_space_destroy) */
        mm = handle->mm;
        handle->mm = NULL;
    }
    nv_rs_uvm_file_release(handle->state);
    list_del(&handle->link);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    if (handle->mm_uvm_file) {
        struct nv_rs_uvm_handle *va = handle->mm_uvm_file->private_data;

        /* the last retainer is done with the mm before it goes (uvm_va_space_mm_shutdown), and so are the HMM blocks
         * on it (uvm_hmm_va_space_destroy) */
        wait_event(va->mm_wait, nv_rs_uvm_mm_unretained(va));
        /* uvm_hmm_unregister_gpu: device pages back to system memory first (H4e) */
        nv_rs_uvm_hmm_evict(va);
        nv_rs_uvm_hmm_blocks_free(va);
        /* uvm_va_space_mm_unregister's mmdrop, then uvm_release_mm's mmput and fput */
        if (mm) {
            mmdrop(mm);
            mmput(mm);
        }
        fput(handle->mm_uvm_file);
    } else if (mm) {
        mmdrop(mm);
    }
    if (handle->mapping) {
        file->f_mapping = NULL;
        kfree(handle->mapping);
    }
    kvfree(handle->state);
    kfree(handle);
    return 0;
}

/* nvidia_rs extension (not in NVIDIA's UVM ABI): export the video memory behind a CUDA device pointer as a
 * dma-buf fd. libcuda's own cuMemGetHandleForAddressRange(DMA_BUF_FD) refuses this GPU in user space
 * (CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED=0) before asking the kernel; this asks the kernel directly. Issued on
 * the process's own /dev/nvidia-uvm VA-space fd (the one libcuda opened): [va, va + size) must lie inside one
 * cuMemAlloc / cuMemMap external mapping of it, page aligned, and the memory's RM client must belong to rm_fd
 * (an RM file the caller holds, as for NV_ESC_EXPORT_TO_DMABUF_FD). status is the NV_STATUS (0 = fd is valid). */
#define NV_RS_UVM_EXPORT_DMABUF 0x4e520001u
struct nv_rs_uvm_export_dmabuf_params {
    u64 va;     /* IN: CUDA device pointer */
    u64 size;   /* IN: bytes */
    u32 flags;  /* IN: bit 0 = the dma-buf may be mmap()ed by the CPU (write-combined BAR1); others 0 */
    s32 fd;     /* OUT */
    u32 status; /* OUT */
    s32 rm_fd;  /* IN: the RM control (or device) fd whose client owns the memory, as UVM's rmCtrlFd */
};
extern int nv_rs_uvm_file_external_object(void *file, u64 va, u64 len, u32 *client, u32 *object,
                                          u64 *offset);
extern int nv_rs_rmapi_export_dmabuf_object(int rm_fd, u32 h_client, u32 h_memory, u64 offset,
                                            u64 size, bool allow_mmap, u32 *status_out,
                                            struct nv_rs_dmabuf_pending *pending);

static long nv_rs_uvm_export_dmabuf(struct nv_rs_uvm_handle *handle, unsigned long arg)
{
    struct nv_rs_uvm_export_dmabuf_params p;
    struct nv_rs_dmabuf_pending pending = { 0 };
    u32 client = 0, object = 0;
    u64 offset = 0;
    int rc;

    if (!handle)
        return -EBADFD;
    if (copy_from_user(&p, (void __user *)arg, sizeof(p)))
        return -EFAULT;
    p.fd = -1;
    p.status = 0;
    if (p.flags & ~1u) {
        p.status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
        goto out;
    }
    /* the lookup only reads this file's VA space; the export resolves the memory again under
     * the RM API lock, so a mapping that changes in between exports memory the caller still
     * owns or fails */
    if (mutex_lock_interruptible(&nv_rs_uvm_lock))
        return -ERESTARTSYS;
    rc = nv_rs_uvm_file_external_object(handle->state, p.va, p.size, &client, &object, &offset);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc != 0) {
        p.status = 0x0000001eu; /* NV_ERR_INVALID_ADDRESS: no external mapping covers [va, va + size) */
    } else {
        rc = nv_rs_rmapi_export_dmabuf_object(p.rm_fd, client, object, offset, p.size,
                                              p.flags & 1u, &p.status, &pending);
        if (rc == -ERESTARTSYS)
            return rc; /* a signal, not a bad argument: restart the call */
        if (rc >= 0)
            p.fd = rc;
    }
    if (p.status != 0)
        pr_info_ratelimited("nvidia_rs: UVM export dmabuf va=0x%llx size=0x%llx (client 0x%x memory 0x%x offset 0x%llx): status 0x%x\n",
                            p.va, p.size, client, object, offset, p.status);
out:
    /* the fd is installed only once the reply carrying it has arrived */
    if (copy_to_user((void __user *)arg, &p, sizeof(p))) {
        nv_rs_dmabuf_publish_fd(&pending, false);
        return -EFAULT;
    }
    nv_rs_dmabuf_publish_fd(&pending, true);
    return 0;
}

/*
 * Returns false ONLY for UVM ioctls that either:
 * (a) are strictly host VA-space metadata/query operations and never touch RM
 *     handles, GSP-RM, GPU teardown, page tables, or rmapi_node state (protected
 *     by nv_rs_uvm_lock alone, while drain_deferred_tlb_and_frees(false) does
 *     nothing when no flush is owed and no range is pending, tries non-blocking
 *     flush_gpu_tlb_trylock otherwise, and returns 1 to escalate through the
 *     two-phase RM-lock path ONLY if the calling file itself still owns an
 *     unconfirmed deferred TLB flush or pending_free range (one that waits
 *     only for a held page tree does not count: this lock cannot lift the
 *     hold) so unrelated files never wait on another owner's flush failure), or
 * (b) use the two-phase try_ioctl_without_rm() fast path (0x1f, 0x22, 0x42, and
 *     0x17/0x49 until the VA space has the table they fill: that allocation can
 *     enter direct reclaim and wait for a GPU that is ending, whose end holds
 *     the RM lock and then takes nv_rs_uvm_lock),
 *     which completes RM-free cases (empty UVM_FREE after UVM_UNMAP_EXTERNAL,
 *     no-op/invalid UVM_UNMAP_EXTERNAL, migratable UVM_SET_RANGE_GROUP) under
 *     nv_rs_uvm_lock alone and returns 1 with zero state mutation when RM lock
 *     is needed (so nv_rs_uvm_ioctl drops nv_rs_uvm_lock and re-acquires
 *     both through nv_rs_uvm_lock_with_node).
 *
 * [S] 580.178.04 & 620.73.04 OGKM evidence (zero uvm_rm_locked_call /
 * uvm_va_space_down_read_rm / nvUvmInterface* calls; va_space lock only):
 * - 0x30000001 UVM_INITIALIZE / 0x4b UVM_MM_INITIALIZE: uvm.c:1003-1004 (va_space.rs: the VA space's own
 *   fields; nv_rs_uvm_ioctl's mmget_not_zero/mmgrab and handle fields need nv_rs_uvm_lock only. The shutdown that
 *   ends the association stops channels and runs in nv_rs_uvm_release, under both locks)
 * - 0x17/0x18/0x28/0x29 range-group metadata: uvm_range_group.c:88,140,470
 * - 0x27 pageable mem access: uvm.c:989 (va_space.rs: the VA space's flag and an atomic count)
 * - 0x2a..0x2d, 0x2f policy updates: uvm_policy.c:322-501, 692-697, 949-961
 * - 0x36/0x37 system-wide atomics: uvm_policy.c:963 (va_space.rs: gpu flag only)
 * - 0x45 clean up zombie resources: uvm_va_range.c:745 (va_space.rs: no-op)
 * - 0x47 populate pageable: uvm_populate_pageable.c:183 (va_space.rs: bounds check)
 * - 0x48 validate VA range: uvm_va_range.c:762-776
 * - 0x49 create external range: uvm_map_external.c:590-626 (va_space.rs: insert only; the pageable pages it takes
 *   the addresses from are retired under nv_rs_hmm_lock, as the CPU invalidation callback does)
 * - 0x4a map external sparse: uvm_map_external.c:1171 (va_space.rs: range/gpu check)
 * - 0x50 discard (flags != 1): uvm_policy.c:1059 (no GPU PTE unmap when flags != 1)
 * - 0x51 query residency: 620.73.04 uvm_va_range.c:1215 (va_space / no RM calls)
 * - 0x33 migrate (length == 0): uvm_migrate.c:878 (validation + host semaphore only)
 * - 0x01..0x14, 0x23, 0x38..0x40, 0x43, 0x4c, 0x4d, 0x4f, 0x7ff: tools/MPS/legacy VA
 *
 * RM/GPU/page-table opcodes — 0x19..0x1e, 0x21, 0x25, 0x26, 0x2e, 0x33 (length > 0),
 * 0x35, 0x41, 0x44, 0x46 (looks the GPU up in the RM API node's table to ask whether it still services pageable
 * faults), 0x4e (stock uvm_va_range_device_p2p.c:515 calls RM), 0x50 (flags == 1), and 0x52..0x55 (dma-buf) —
 * always acquire nv_rs_rmapi_node_lock up front.
 */
/* errno_to_nv_status (uvm_common.c:81-147 [OGKM 615]) */
static u32 nv_rs_uvm_errno_status(int err)
{
    switch (err < 0 ? -err : err) {
    case 0:
        return 0x00u; /* NV_OK */
    case E2BIG:
    case EINVAL:
        return 0x1fu; /* NV_ERR_INVALID_ARGUMENT */
    case EACCES:
        return 0x1du; /* NV_ERR_INVALID_ACCESS_TYPE */
    case EADDRINUSE:
    case EADDRNOTAVAIL:
        return 0x68u; /* NV_ERR_UVM_ADDRESS_IN_USE */
    case EFAULT:
        return 0x1eu; /* NV_ERR_INVALID_ADDRESS */
    case EOVERFLOW:
        return 0x5bu; /* NV_ERR_OUT_OF_RANGE */
    case EINTR:
    case EBUSY:
    case EAGAIN:
        return 0x03u; /* NV_ERR_BUSY_RETRY */
    case ENXIO:
    case ENODEV:
        return 0x4bu; /* NV_ERR_MODULE_LOAD_FAILED */
    case ENOMEM:
        return 0x51u; /* NV_ERR_NO_MEMORY */
    case EPERM:
        return 0x1bu; /* NV_ERR_INSUFFICIENT_PERMISSIONS */
    case ESRCH:
        return 0x5eu; /* NV_ERR_PID_NOT_FOUND */
    case ETIMEDOUT:
        return 0x65u; /* NV_ERR_TIMEOUT */
    case EEXIST:
        return 0x17u; /* NV_ERR_IN_USE */
    case ENOSYS:
    case EOPNOTSUPP:
        return 0x56u; /* NV_ERR_NOT_SUPPORTED */
    case ENOENT:
        return 0x53u; /* NV_ERR_NO_VALID_PATH */
    case EIO:
        return 0x60u; /* NV_ERR_RC_ERROR */
    case ENODATA:
        return 0x57u; /* NV_ERR_OBJECT_NOT_FOUND */
    default:
        return 0xffffu; /* NV_ERR_GENERIC */
    }
}

/* UVM_MIGRATE_PARAMS (ioctl.rs route 0x33: 0x50 bytes, rmStatus at 0x48) */
#define NV_RS_UVM_MIGRATE_PARAMS_SIZE 0x50
#define NV_RS_UVM_MIGRATE_STATUS 0x48

/* HMM H4f-1: the rest of uvm_api_migrate for a UVM_API_RANGE_TYPE_CDMM range (uvm_migrate.c:991-1031 [OGKM 615]), with
 * neither the RM API node lock nor nv_rs_uvm_lock held: the mmap_lock comes first (uvm_va_space_mm.h's lock order),
 * and a device page's migrate_to_ram takes the RM API node lock. The VA space's mm is retained as
 * uvm_va_space_mm_or_current_retain_lock does it; then the type check's VMA half (uvm_is_valid_vma_range), and the
 * migration (uvm_migrate's single HMM pass, uvm_hmm_migrate_ranges): to the CPU when the destination is the CPU or
 * pageable migrations are off (uvm_migrate.c:992-995; nvidia_rs's pageable.migrations_enabled is uvm_hmm_migration).
 * A GPU destination with migration on is not moved here yet: its VMAs get the same checks, without a page populated
 * (a page already in the GPU's memory stays there), and its pages move at their first GPU fault until H4f-2 (stock
 * divergence SD-172, which also lists what may change between the checks and this, and that the semaphore then
 * signals the accepted request, not GPU residency). HMM migration is synchronous (uvm_hmm.c:3316-3318), so the
 * semaphore of an asynchronous one is released after it, if it went well (uvm_migrate.c:1024-1031), and only in the
 * pool allocation the ioctl checked (sema_serial, read before its locks went): a pool freed since gives
 * NV_ERR_INVALID_ADDRESS, also when another one took its place. The status replaces the one the ioctl wrote. */
static int nv_rs_uvm_hmm_migrate_api(struct nv_rs_uvm_handle *handle, u8 *buf, size_t size, bool to_gpu,
                                     u64 sema_serial)
{
    struct mm_struct *mm;
    u64 base, length, sema;
    u32 flags, payload, st;
    int err;

    if (size < NV_RS_UVM_MIGRATE_PARAMS_SIZE)
        return -EINVAL;
    memcpy(&base, buf, sizeof(base));
    memcpy(&length, buf + 8, sizeof(length));
    memcpy(&flags, buf + 32, sizeof(flags));
    memcpy(&sema, buf + 40, sizeof(sema));
    memcpy(&payload, buf + 48, sizeof(payload));
    mm = nv_rs_uvm_mm_retain(handle);
    if (!mm) {
        err = -EFAULT;
    } else {
        mmap_read_lock(mm);
        if (!nv_rs_hmm_vma_range_valid(mm, base, length))
            err = -EFAULT;
        else if (!to_gpu || !nv_rs_uvm_hmm_migration)
            err = nv_rs_hmm_make_resident_cpu(mm, base, length);
        else
            err = nv_rs_hmm_vma_eligible_range(mm, base, length);
        mmap_read_unlock(mm);
        nv_rs_uvm_mm_release(handle);
    }
    st = nv_rs_uvm_errno_status(err);
    /* UVM_MIGRATE_FLAG_ASYNC is bit 0 */
    if (st == 0 && (flags & 1) && sema) {
        mutex_lock(&nv_rs_uvm_lock);
        st = nv_rs_uvm_file_semaphore_release(handle->state, sema, payload, sema_serial);
        mutex_unlock(&nv_rs_uvm_lock);
    }
    memcpy(buf + NV_RS_UVM_MIGRATE_STATUS, &st, sizeof(st));
    return 0;
}

/* Under nv_rs_uvm_lock, before the ioctl drops it: which pool allocation holds the semaphore (semaphoreAddress at 0x28)
 * of a deferred pageable UVM_MIGRATE, for nv_rs_uvm_hmm_migrate_api's release; 0 without one. */
static u64 nv_rs_uvm_hmm_migrate_serial(struct nv_rs_uvm_handle *handle, const u8 *buf, size_t size)
{
    u64 sema;

    if (size < NV_RS_UVM_MIGRATE_PARAMS_SIZE)
        return 0;
    memcpy(&sema, buf + 40, sizeof(sema));
    return sema ? nv_rs_uvm_file_semaphore_serial(handle->state, sema) : 0;
}

static bool nv_rs_uvm_cmd_needs_rm_lock(unsigned int cmd, const u8 *buf, size_t size)
{
    switch (cmd) {
    case NV_RS_UVM_INITIALIZE:
    case NV_RS_UVM_MM_INITIALIZE:
    case 0x01: /* UVM_RESERVE_VA */
    case 0x02: /* UVM_RELEASE_VA */
    case 0x03: /* UVM_REGION_COMMIT */
    case 0x04: /* UVM_REGION_DECOMMIT */
    case 0x05: /* UVM_REGION_SET_STREAM */
    case 0x06: /* UVM_SET_STREAM_RUNNING */
    case 0x07: /* UVM_SET_STREAM_STOPPED */
    case 0x09: /* UVM_RUN_TEST */
    case 0x0a: /* UVM_ADD_SESSION */
    case 0x0b: /* UVM_REMOVE_SESSION */
    case 0x0c: /* UVM_ENABLE_COUNTERS */
    case 0x0d: /* UVM_MAP_COUNTER */
    case 0x0e: /* UVM_CREATE_EVENT_QUEUE */
    case 0x0f: /* UVM_REMOVE_EVENT_QUEUE */
    case 0x10: /* UVM_MAP_EVENT_QUEUE */
    case 0x11: /* UVM_EVENT_CTRL */
    case 0x12: /* UVM_REGISTER_MPS_SERVER */
    case 0x13: /* UVM_REGISTER_MPS_CLIENT */
    case 0x14: /* UVM_GET_GPU_UUID_TABLE */
    case 0x17: /* UVM_CREATE_RANGE_GROUP (two-phase: escalates to allocate its tables) */
    case 0x18: /* UVM_DESTROY_RANGE_GROUP */
    case 0x1f: /* UVM_SET_RANGE_GROUP (two-phase: escalates if non-migratable) */
    case 0x22: /* UVM_FREE (two-phase: escalates if active maps/sempool/sked) */
    case 0x23: /* UVM_MEM_MAP */
    case 0x27: /* UVM_PAGEABLE_MEM_ACCESS */
    case 0x28: /* UVM_PREVENT_MIGRATION_RANGE_GROUPS */
    case 0x29: /* UVM_ALLOW_MIGRATION_RANGE_GROUPS */
    case 0x2a: /* UVM_SET_PREFERRED_LOCATION */
    case 0x2b: /* UVM_UNSET_PREFERRED_LOCATION */
    case 0x2c: /* UVM_ENABLE_READ_DUPLICATION */
    case 0x2d: /* UVM_DISABLE_READ_DUPLICATION */
    case 0x2f: /* UVM_UNSET_ACCESSED_BY (never calls RM / managed_prefetch_gpu) */
    case 0x36: /* UVM_ENABLE_SYSTEM_WIDE_ATOMICS */
    case 0x37: /* UVM_DISABLE_SYSTEM_WIDE_ATOMICS */
    case 0x38: /* UVM_TOOLS_INIT_EVENT_TRACKER */
    case 0x39: /* UVM_TOOLS_SET_NOTIFICATION_THRESHOLD */
    case 0x3a: /* UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS */
    case 0x3b: /* UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS */
    case 0x3c: /* UVM_TOOLS_ENABLE_COUNTERS */
    case 0x3d: /* UVM_TOOLS_DISABLE_COUNTERS */
    case 0x3e: /* UVM_TOOLS_READ_PROCESS_MEMORY */
    case 0x3f: /* UVM_TOOLS_WRITE_PROCESS_MEMORY */
    case 0x40: /* UVM_TOOLS_GET_PROCESSOR_UUID_TABLE */
    case 0x42: /* UVM_UNMAP_EXTERNAL (two-phase: escalates if maps overlap) */
    case 0x43: /* UVM_TOOLS_FLUSH_EVENTS */
    case 0x45: /* UVM_CLEAN_UP_ZOMBIE_RESOURCES */
    case 0x47: /* UVM_POPULATE_PAGEABLE */
    case 0x48: /* UVM_VALIDATE_VA_RANGE */
    case 0x49: /* UVM_CREATE_EXTERNAL_RANGE (two-phase: escalates to allocate its table) */
    case 0x4a: /* UVM_MAP_EXTERNAL_SPARSE */
    case 0x4c: /* UVM_TOOLS_INIT_EVENT_TRACKER_V2 */
    case 0x4d: /* UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2 */
    case 0x4f: /* UVM_CLEAR_ALL_ACCESS_COUNTERS */
    case 0x51: /* UVM_QUERY_RESIDENCY */
    case 0x7ff: /* UVM_IS_8_SUPPORTED */
        return false;
    case NV_RS_UVM_MIGRATE:
        if (size >= 16) {
            u64 len;
            memcpy(&len, buf + 8, sizeof(len));
            return len != 0;
        }
        return true;
    case 0x50: /* UVM_DISCARD: only flags==1 (UVM_DISCARD_FLAGS_UNMAP) touches GPU PTEs */
        if (size >= 24) {
            u64 flags;
            memcpy(&flags, buf + 16, sizeof(flags));
            return flags == 1;
        }
        return true;
    default:
        return true;
    }
}

static int nv_rs_uvm_lock_ioctl_interruptible(bool need_rm_lock)
{
    if (need_rm_lock)
        return nv_rs_uvm_lock_with_node(true);
    return mutex_lock_interruptible(&nv_rs_uvm_lock) ? -ERESTARTSYS : 0;
}

static long nv_rs_uvm_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct file *target_file = NULL;
    struct nv_rs_uvm_handle *other_handle = NULL;
    struct mm_struct *put_mm = NULL;
    struct mm_struct *register_mm = NULL;
    void *mm_other = NULL;
    bool mm_same = false;
    bool proc_checked = false, proc_exists = false;
    unsigned int proc_gen = 0;
    bool need_rm_lock, was_mm, had_mm_association;
    bool log_runtime, have_status = false;
    size_t size = 0, status_off = 0;
    u8 stack_buf[128];
    u8 *buf = NULL;
    int route, rc = 0;
    u64 sema_serial = 0;
    struct nv_rs_external_map_diagnostic diagnostic = { 0 };

    if (!handle)
        return -EBADFD;
    if (cmd == NV_RS_UVM_EXPORT_DMABUF)
        return nv_rs_uvm_export_dmabuf(handle, arg);
    route = nv_rs_uvm_file_route_size(handle->state, cmd, &size);
    if (route < 0)
        return route;
    if (route == 1)
        return 0;
    buf = size <= sizeof(stack_buf) ? stack_buf : kvmalloc(size ? size : 1, GFP_KERNEL_ACCOUNT);
    if (!buf)
        return -ENOMEM;
    if (size && copy_from_user(buf, (void __user *)arg, size)) {
        if (buf != stack_buf)
            kvfree(buf);
        return -EFAULT;
    }
    if (unlikely(cmd == NV_RS_UVM_MM_INITIALIZE) && size >= 4) {
        s32 target_fd;
        memcpy(&target_fd, buf, sizeof(target_fd));
        target_file = fget(target_fd);
        if (target_file && target_file->f_op == &nv_rs_uvm_fops) {
            struct nv_rs_uvm_handle *other = target_file->private_data;
            if (other == handle)
                mm_same = true;
            else if (other) {
                mm_other = other->state;
                other_handle = other;
            }
        }
    }
    need_rm_lock = nv_rs_uvm_cmd_needs_rm_lock(cmd, buf, size);
    for (;;) {
        if (nv_rs_uvm_lock_ioctl_interruptible(need_rm_lock))
            goto out_interrupted;
        if (cmd == NV_RS_UVM_REGISTER_GPU && !nv_rs_uvm_proc_live) {
            if (!proc_checked || proc_gen != nv_rs_uvm_proc_gen) {
                /* Path lookup can block, so drop both locks for it. If the built-in tree is
                 * created or removed meanwhile, the result may describe that tree: look again. */
                proc_gen = nv_rs_uvm_proc_gen;
                mutex_unlock(&nv_rs_uvm_lock);
                if (need_rm_lock)
                    nv_rs_rmapi_node_unlock();
                proc_exists = nv_rs_uvm_proc_tree_exists();
                proc_checked = true;
                continue;
            }
            nv_rs_uvm_proc_exists = proc_exists;
        }
        /* uvm_api_mm_initialize: a user reference on the VA space's mm, kept only if the call binds it. It is taken
         * once: the second pass keeps the one of the first (other_handle->mm only ever goes from NULL to one mm and
         * back, and the VA space refuses every later bind once it is back). */
        if (!put_mm && other_handle && other_handle->mm && mmget_not_zero(other_handle->mm))
            put_mm = other_handle->mm;
        /* Read again in each pass: another thread can bind or initialize this file while no lock is held. */
        was_mm = nv_rs_uvm_file_is_mm(handle->state);
        had_mm_association = nv_rs_uvm_file_mm_enabled(handle->state);
        rc = nv_rs_uvm_file_ioctl(handle->state, cmd, buf, size, mm_same, mm_other, put_mm != NULL,
                                  &diagnostic, need_rm_lock);
        if (rc != 1 || need_rm_lock)
            break;
        /* Two-phase escalation: the first pass changed nothing. Drop nv_rs_uvm_lock before taking
         * nv_rs_rmapi_node_lock to preserve strict RM -> UVM lock order. */
        mutex_unlock(&nv_rs_uvm_lock);
        need_rm_lock = true;
    }
    if (cmd == NV_RS_UVM_MM_INITIALIZE && put_mm && !was_mm && nv_rs_uvm_file_is_mm(handle->state)) {
        /* bound: this file now holds the user reference and the VA-space file */
        spin_lock(&other_handle->mm_lock);
        other_handle->mm_alive = true;
        spin_unlock(&other_handle->mm_lock);
        handle->mm_uvm_file = target_file;
        target_file = NULL;
        put_mm = NULL;
    }
    /* uvm_va_space_mm_register, once, by the UVM_INITIALIZE that created the VA space: a repeated one on the
     * same file answers from the existing VA space and registers nothing (uvm_api_initialize) */
    if (cmd == NV_RS_UVM_INITIALIZE && !had_mm_association && current->mm &&
        nv_rs_uvm_file_mm_enabled(handle->state)) {
        mmgrab(current->mm);
        handle->mm = current->mm;
        register_mm = nv_rs_uvm_file_pageable_access(handle->state) ? current->mm : NULL;
    }
    /* the pool allocation a deferred pageable UVM_MIGRATE checked its semaphore in */
    if (rc == NV_RS_UVM_PAGEABLE_MIGRATE_CPU || rc == NV_RS_UVM_PAGEABLE_MIGRATE_GPU)
        sema_serial = nv_rs_uvm_hmm_migrate_serial(handle, buf, size);
    /* Resolve the per-file layout under the lock, then read the final status after tools copy. */
    log_runtime = nv_rs_runtime_engines();
    if (log_runtime)
        have_status = nv_rs_uvm_file_route_status_offset(handle->state, cmd, &status_off) == 0 &&
                      status_off + sizeof(u32) <= size;
    mutex_unlock(&nv_rs_uvm_lock);
    if (need_rm_lock)
        nv_rs_rmapi_node_unlock();
    /* an unbound user reference and the target file go with no lock held */
    if (put_mm)
        mmput(put_mm);
    /* uvm_va_space_mm_register's __mmu_notifier_register for pageable access, with none of our locks held (it takes
     * the mmap_lock for write); without it the pageable-fault service leaves this VA space's faults alone */
    if (register_mm) {
        int nrc = nv_rs_hmm_register_mm(register_mm);

        WRITE_ONCE(handle->mm_notifier, nrc == 0);
        if (nrc)
            nv_rs_uvm_refuse_pageable(handle);
        if (nrc)
            pr_warn_ratelimited("nvidia_rs: UVM: mmu notifier registration failed (%d); no pageable faults for this VA space\n",
                                nrc);
    }
    if (target_file)
        fput(target_file);
    /* the tools commands that move data through user memory finish here, outside both locks */
    if (rc == 0)
        rc = nv_rs_uvm_file_tools_copy(handle->state, cmd, buf, size);
    /* and a UVM_MIGRATE over pageable memory, which takes the mmap_lock */
    if (rc == NV_RS_UVM_PAGEABLE_MIGRATE_CPU || rc == NV_RS_UVM_PAGEABLE_MIGRATE_GPU)
        rc = nv_rs_uvm_hmm_migrate_api(handle, buf, size, rc == NV_RS_UVM_PAGEABLE_MIGRATE_GPU, sema_serial);
    if (log_runtime) {
        u32 rm_st = 0;
        if (have_status)
            memcpy(&rm_st, buf + status_off, sizeof(rm_st));
        /* Skip benign NV_WARN_* status codes (0x10000..=0x1ffff, e.g.
         * NV_WARN_NOTHING_TO_DO 0x10006 from UVM_MM_INITIALIZE when HMM is off)
         * when the ioctl itself succeeded. */
        if (rc != 0 || (rm_st != 0 && (rm_st < 0x10000u || rm_st > 0x1ffffu))) {
            u64 a0 = 0, a1 = 0;
            if (size >= 8)
                memcpy(&a0, buf, sizeof(a0));
            if (size >= 16)
                memcpy(&a1, buf + 8, sizeof(a1));
            if (cmd == NV_RS_UVM_MAP_EXTERNAL_ALLOCATION) {
                if (diagnostic.stage)
                    pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x stage=%s gpu_minor=%d mapped_bytes=%llu requested_bytes=%llu\n",
                                        cmd, rc, rm_st, diagnostic.stage, diagnostic.gpu_minor,
                                        diagnostic.mapped_bytes, a1);
                else
                    pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x requested_bytes=%llu\n",
                                        cmd, rc, rm_st, a1);
            } else
                pr_info_ratelimited("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x a0=0x%llx a1=0x%llx\n",
                    cmd, rc, rm_st, (unsigned long long)a0, (unsigned long long)a1);
        }
    }
    if (rc == 0 && size && copy_to_user((void __user *)arg, buf, size))
        rc = -EFAULT;
    if (buf != stack_buf)
        kvfree(buf);
    return rc;

out_interrupted:
    if (put_mm)
        mmput(put_mm);
    if (target_file)
        fput(target_file);
    if (buf != stack_buf)
        kvfree(buf);
    return -ERESTARTSYS;
}

/* Enters the gate (entry_gate.h) around the ioctl; .release below does the same. .mmap runs under mmap_lock and .open
 * under misc_mtx, where nobody may sleep for the gate; .open sets up host memory only. */
static long nv_rs_uvm_ioctl_entry(struct file *file, unsigned int cmd, unsigned long arg)
{
    long result = nv_rs_gate_enter();

    if (result)
        return result;
    result = nv_rs_uvm_ioctl(file, cmd, arg);
    nv_rs_gate_exit();
    return result;
}

#ifdef CONFIG_COMPAT
static long nv_rs_uvm_compat_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    return nv_rs_uvm_ioctl_entry(file, cmd, (unsigned long)compat_ptr(arg));
}
#endif

static vm_fault_t nv_rs_uvm_vm_fault_sigbus(struct vm_fault *vmf)
{
    (void)vmf;
    return VM_FAULT_SIGBUS;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops_disabled = {
    .fault = nv_rs_uvm_vm_fault_sigbus,
};
static const struct vm_operations_struct nv_rs_uvm_vm_ops;
static const struct vm_operations_struct nv_rs_uvm_vm_ops_eager;

static void nv_rs_uvm_zap_file_va_span(struct vm_area_struct *vma, u64 full_start, u64 full_end)
{
    /* unmap_mapping_range() treats holelen == 0 as "unmap to EOF"; skip empty spans. */
    if (!vma || !vma->vm_file || !vma->vm_file->f_mapping || full_start >= full_end)
        return;
    if (full_start <= (u64)vma->vm_start) {
        u64 vma_off = (u64)vma->vm_pgoff << PAGE_SHIFT;
        u64 delta = (u64)vma->vm_start - full_start;
        if (vma_off >= delta)
            unmap_mapping_range(vma->vm_file->f_mapping, (loff_t)(vma_off - delta),
                                full_end - full_start, 1);
    }
}

static void nv_rs_uvm_zap_vma_file_range(struct vm_area_struct *vma)
{
    if (vma)
        nv_rs_uvm_zap_file_va_span(vma, (u64)vma->vm_start, (u64)vma->vm_end);
}

/*
 * Per-VMA ownership context stored in `vma->vm_private_data`, one for each VMA and never shared,
 * as stock's uvm_vma_wrapper_t (uvm_va_range.h). `.open(new_vma)` reads the copied parent `ctx` to
 * locate `original`, while `.close(vma)` verifies `ctx->vma == vma` so an un-opened rollback copy
 * (e.g. Linux 6.1 `__split_vma` error rollback) never frees or tears down the parent VMA's live
 * context. `split_boundary` is the address where `.open(vma)` split the Rust range (0 for the VMA
 * of `mmap`), for the rollback.
 */
struct nv_rs_uvm_vma_ctx {
    struct vm_area_struct *vma;
    u64 split_boundary;
};

static struct nv_rs_uvm_vma_ctx *nv_rs_uvm_vma_ctx_alloc(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_vma_ctx *ctx = kzalloc(sizeof(*ctx), GFP_KERNEL_ACCOUNT);

    if (ctx)
        ctx->vma = vma;
    return ctx;
}

static void nv_rs_uvm_detach_vma(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_vma_ctx *ctx = vma->vm_private_data;

    vma->vm_ops = &nv_rs_uvm_vm_ops_disabled;
    vma->vm_private_data = NULL;
    if (ctx && ctx->vma == vma)
        kfree(ctx);
}

static void nv_rs_uvm_disable_vma(struct vm_area_struct *vma)
{
    nv_rs_uvm_zap_vma_file_range(vma);
    nv_rs_uvm_detach_vma(vma);
}

/* `exiting`: .close from exit_mmap(). Rust then keeps the managed ranges, so nothing can hit OOM. */
static void nv_rs_uvm_close_vma_range_locked(struct nv_rs_uvm_handle *handle,
                                             struct vm_area_struct *vma, bool exiting)
{
    u64 full_start = 0, full_end = 0;
    bool closed;

    if (!handle || !vma)
        return;
    mutex_lock(&nv_rs_uvm_lock);
    closed = nv_rs_uvm_file_vma_closed(handle->state, (u64)vma->vm_start,
                                       (u64)vma->vm_end, exiting, &full_start, &full_end);
    mutex_unlock(&nv_rs_uvm_lock);
    if (!closed && full_start < full_end) {
        /*
         * `vma` covers only a part of a Rust range, and there is no memory to split it. .open splits
         * the range at every new VMA edge or disables both VMAs, so a VMA covers whole ranges and no
         * close should get here (stock asserts the same in uvm_destroy_vma_managed). Linux does not
         * retry .close: retire the whole span, which needs no allocation. Zap it first, other VMAs in
         * it may still map its pages. They are not changed, munmap() may hold mmap_lock for read
         * only: their faults get SIGBUS and their own .close finds no range, unless another process
         * that shares the file has mapped the offsets again (that .close then retires the new range).
         */
        nv_rs_uvm_zap_file_va_span(vma, full_start, full_end);
        mutex_lock(&nv_rs_uvm_lock);
        nv_rs_uvm_file_vma_closed(handle->state, full_start, full_end, false, NULL, NULL);
        mutex_unlock(&nv_rs_uvm_lock);
    }
}

static void nv_rs_uvm_disable_forked_vma(struct vm_area_struct *vma,
                                         struct vm_area_struct *original,
                                         struct nv_rs_uvm_handle *handle)
{
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 9, 0)
    bool had_wipeonfork = (vma->vm_flags & VM_WIPEONFORK) != 0;
#endif

    /*
     * Preserve the parent's CPU PTEs while ensuring the forked child cannot inherit
     * usable PTEs. On Linux >= 6.9, dup_mmap() calls vm_ops->open(child) BEFORE
     * inserting child into f_mapping->i_mmap and BEFORE testing VM_WIPEONFORK to
     * decide whether to run copy_page_range(). Setting VM_WIPEONFORK here skips
     * copy_page_range() even if userspace cleared both VM_DONTCOPY (MADV_DOFORK)
     * and VM_WIPEONFORK (MADV_KEEPONFORK), without ever calling unmap_mapping_range()
     * on the parent's mapping.
     */
    nv_rs_vm_flags_set(vma, VM_WIPEONFORK);
    nv_rs_uvm_detach_vma(vma);

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 9, 0)
    /*
     * Pre-6.9 dup_mmap() inserted child into f_mapping->i_mmap and ran
     * copy_page_range() before vm_ops->open(). If VM_WIPEONFORK was still set,
     * copy_page_range() was already skipped and the parent stays untouched; only
     * when userspace cleared both VM_DONTCOPY and VM_WIPEONFORK must we zap the
     * shared file offset range and re-populate the parent VMA (stock uvm.c:611-624).
     */
    if (!had_wipeonfork && vma->vm_file && vma->vm_file->f_mapping && vma->vm_start < vma->vm_end) {
        nv_rs_uvm_zap_vma_file_range(vma);
        if (handle && original && original->vm_mm &&
            original->vm_ops != &nv_rs_uvm_vm_ops_disabled) {
            int rc;
            mutex_lock(&nv_rs_uvm_lock);
            rc = nv_rs_uvm_file_vma_remap_cpu(handle->state, original,
                                              (u64)original->vm_start,
                                              (u64)original->vm_end);
            mutex_unlock(&nv_rs_uvm_lock);
            if (rc) {
                nv_rs_uvm_disable_vma(original);
                nv_rs_uvm_close_vma_range_locked(handle, original, false);
            }
        }
    }
#else
    (void)original;
    (void)handle;
#endif
}

static bool nv_rs_uvm_vma_open_prepare(struct vm_area_struct *vma,
                                       struct vm_area_struct **orig_out,
                                       struct nv_rs_uvm_handle **handle_out)
{
    struct nv_rs_uvm_vma_ctx *orig_ctx = vma->vm_private_data;
    struct vm_area_struct *original = orig_ctx ? orig_ctx->vma : NULL;
    struct nv_rs_uvm_handle *handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    bool is_fork = !original || vma->vm_mm != original->vm_mm;

    vma->vm_private_data = NULL;
    if (is_fork) {
        nv_rs_uvm_disable_forked_vma(vma, original, handle);
        return false;
    }
    *orig_out = original;
    *handle_out = handle;
    return true;
}

static void nv_rs_uvm_vma_open_semaphore(struct vm_area_struct *vma)
{
    struct vm_area_struct *original;
    struct nv_rs_uvm_handle *handle;

    if (!nv_rs_uvm_vma_open_prepare(vma, &original, &handle))
        return;
    /*
     * Stock 580.178.04 parity (kernel-open/nvidia-uvm/uvm.c:577-635,
     * uvm_vm_open_semaphore_pool): semaphore pool VMAs cannot be split or moved.
     * On any same-mm .open() (mprotect/munmap split or mremap move), stock
     * disables both origin_vma and vma (uvm_vm_ops_disabled) and unmaps CPU
     * user PTEs (uvm_mem_unmap_cpu_user), leaving the SemaphorePool VA range
     * alive for UVM_FREE while clearing cpu_mapped. Revoke CPU PTEs across both
     * pieces BEFORE clearing cpu_mapped in Rust so neither UVM_FREE retirement
     * nor a concurrent mmap on a shared handle can observe cpu_mapped == false
     * while any CPU PTE is still live.
     */
    nv_rs_uvm_disable_vma(vma);
    nv_rs_uvm_disable_vma(original);
    nv_rs_uvm_close_vma_range_locked(handle, original, false);
}

static void nv_rs_uvm_vma_open_eager(struct vm_area_struct *vma)
{
    struct vm_area_struct *original;
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_uvm_vma_ctx *new_ctx;
    u64 boundary;
    int rc;

    if (!nv_rs_uvm_vma_open_prepare(vma, &original, &handle))
        return;
    if (!handle ||
        vma->vm_start < original->vm_start || vma->vm_end > original->vm_end ||
        (vma->vm_start == original->vm_start && vma->vm_end == original->vm_end) ||
        (vma->vm_start != original->vm_start && vma->vm_end != original->vm_end)) {
        /*
         * Non-split same-mm .open() (e.g. mremap move via copy_vma()): new `vma` has no
         * CPU PTEs yet (move_page_tables() runs after .open()). Detach `vma` to disabled
         * ops WITHOUT calling unmap_mapping_range(), which operates by file offset and
         * would zap the still-live `original` VMA even if move_page_tables() fails and
         * rolls back. Once move_page_tables() commits, Linux invokes
         * original->vm_ops->mremap(new_vma) -> nv_rs_uvm_vma_mremap_eager(), which
         * revokes transferred PTEs BEFORE do_vmi_munmap(old) runs (so even a partial-move
         * source-unmap OOM that skips original->close() leaves zero accessible PTEs).
         */
        nv_rs_uvm_detach_vma(vma);
        return;
    }
    boundary = (vma->vm_start == original->vm_start) ? (u64)vma->vm_end : (u64)vma->vm_start;
    new_ctx = nv_rs_uvm_vma_ctx_alloc(vma);
    if (!new_ctx) {
        rc = -ENOMEM;
    } else {
        mutex_lock(&nv_rs_uvm_lock);
        rc = nv_rs_uvm_file_vma_split(handle->state, boundary);
        mutex_unlock(&nv_rs_uvm_lock);
    }
    if (rc) {
        /*
         * Stock 580.178.04 parity (kernel-open/nvidia-uvm/uvm.c:371-394,
         * 470-492, uvm_vm_open_managed -> uvm_vm_open_failure): Linux's
         * vm_ops->open() returns void and offers no fallible pre-split
         * reservation hook. When splitting fails (ctx OOM, range table
         * full, or backing pointer-array OOM), nv_rs_uvm_file_vma_split()
         * leaves both VaSpace and MANAGED_RANGES unmodified. Disable both
         * VMAs and tear down `original`'s full unsplit range (needing zero
         * extra allocations or splits). VMAs split off earlier have their
         * own ctx and range and keep working.
         */
        kfree(new_ctx);
        nv_rs_uvm_disable_vma(original);
        nv_rs_uvm_disable_vma(vma);
        nv_rs_uvm_close_vma_range_locked(handle, original, false);
        return;
    }
    new_ctx->split_boundary = boundary;
    vma->vm_private_data = new_ctx;
}

static int nv_rs_uvm_vma_mremap_eager(struct vm_area_struct *new_vma)
{
    /*
     * Linux move_vma() invokes source->vm_ops->mremap(new_vma) strictly AFTER
     * move_page_tables() succeeds and strictly BEFORE do_vmi_munmap() tears down the
     * source interval (mm/mremap.c across Linux 5.15 through 7.x). Zap the transferred
     * file-offset range here so even if a partial move's source VMA split hits OOM
     * (preventing source->vm_ops->close()), the detached destination VMA cannot retain
     * accessible CPU PTEs.
     */
    nv_rs_uvm_zap_vma_file_range(new_vma);
    return 0;
}

static void nv_rs_uvm_vma_close(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle;
    struct nv_rs_uvm_vma_ctx *ctx;
    u64 split_boundary;
    bool exiting;

    if (!vma)
        return;
    ctx = vma->vm_private_data;
    vma->vm_private_data = NULL;
    if (!ctx || ctx->vma != vma)
        return;
    split_boundary = ctx->split_boundary;
    kfree(ctx);

    handle = vma->vm_file ? vma->vm_file->private_data : NULL;
    if (handle && vma->vm_start == vma->vm_end) {
        /*
         * Only a failed split closes an empty VMA: Linux 6.1 and 6.2 __split_vma() calls .open,
         * then vma_adjust() can fail in mas_preallocate(), and the new VMA is emptied and closed.
         * The original VMA still covers both halves, so undo the split .open committed; repeated
         * failures would otherwise fill the fixed-size Rust range table. Linux 6.3 and later
         * preallocates before .open. stock divergence SD-90.
         */
        mutex_lock(&nv_rs_uvm_lock);
        nv_rs_uvm_file_vma_unsplit(handle->state, split_boundary);
        mutex_unlock(&nv_rs_uvm_lock);
    } else if (handle) {
        /*
         * mm_users is 0 only in exit_mmap() (process exit, or the old mm of an exec), which has
         * already unmapped every CPU page of the mm. An mm file (UVM_MM_INITIALIZE) holds a
         * user reference until nv_rs_uvm_release() has shut the VA space down; that release may run
         * in another process, so current->mm says nothing here. Without an mm file, or after a stop
         * that was not confirmed, the GPU may still use the managed ranges: they stay until the
         * VA-space file closes, in every case.
         * stock divergence SD-81.
         */
        exiting = atomic_read(&vma->vm_mm->mm_users) == 0;
        /* Zap PTEs at this VMA's per-file offset so a moved mremap() VMA sharing vm_pgoff
         * cannot retain copied writable CPU PTEs after the old VMA closes (stock uvm.c:353-357). */
        if (!exiting)
            nv_rs_uvm_zap_vma_file_range(vma);
        nv_rs_uvm_close_vma_range_locked(handle, vma, exiting);
    }
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops = {
    .open = nv_rs_uvm_vma_open_semaphore,
    .close = nv_rs_uvm_vma_close,
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

static const struct vm_operations_struct nv_rs_uvm_vm_ops_eager = {
    .open = nv_rs_uvm_vma_open_eager,
    .close = nv_rs_uvm_vma_close,
    .mremap = nv_rs_uvm_vma_mremap_eager,
    .fault = nv_rs_uvm_vm_fault_sigbus,
};

static int nv_rs_uvm_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct nv_rs_uvm_vma_ctx *ctx;
    bool shared_rw;
    u8 kind = NV_RS_UVM_VMA_SEMAPHORE;
    int rc;

    if (!handle)
        return -EBADFD;
    ctx = nv_rs_uvm_vma_ctx_alloc(vma);
    if (!ctx)
        return -ENOMEM;

    shared_rw = (vma->vm_flags & (VM_SHARED | VM_READ | VM_WRITE)) ==
                (VM_SHARED | VM_READ | VM_WRITE);
    /* VM_WIPEONFORK from the start: stock divergence SD-77 */
    nv_rs_vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY | VM_WIPEONFORK);
    vma->vm_ops = &nv_rs_uvm_vm_ops;
    vma->vm_private_data = ctx;

    if (mutex_lock_interruptible(&nv_rs_uvm_lock)) {
        vma->vm_ops = NULL;
        vma->vm_private_data = NULL;
        kfree(ctx);
        return -ERESTARTSYS;
    }
    /* uvm_mmap: with an mm association every vma must come from the VA space's mm (va_space_mm.mm != current->mm
     * -> -EOPNOTSUPP, uvm.c:782-788). handle->mm is NULL once the mm file released it, as stock's va_space_mm.mm
     * (uvm.c:245), so every mapping is refused from then on, and a freed mm's address is never compared. Without an
     * association the Rust side ignores this, and an mm file is refused there first (-EBADFD). */
    rc = nv_rs_uvm_file_mmap(handle->state, vma, (u64)vma->vm_start,
                             (u64)vma->vm_end,
                             (u64)vma->vm_pgoff << PAGE_SHIFT,
                             shared_rw, handle->mm && handle->mm == current->mm, &kind);
    mutex_unlock(&nv_rs_uvm_lock);
    if (rc == 0) {
        if (kind == NV_RS_UVM_VMA_EAGER)
            vma->vm_ops = &nv_rs_uvm_vm_ops_eager;
    } else {
        vma->vm_ops = NULL;
        vma->vm_private_data = NULL;
        kfree(ctx);
    }
    if (nv_rs_runtime_engines() && rc != 0)
        pr_info("nvidia_rs: rt UVM mmap [0x%lx, 0x%lx) off=0x%lx rc=%d\n",
                vma->vm_start, vma->vm_end, vma->vm_pgoff << PAGE_SHIFT, rc);
    return rc;
}

static int nv_rs_uvm_release_entry(struct inode *inode, struct file *file)
{
    int result;

    nv_rs_gate_enter_release();
    result = nv_rs_uvm_release(inode, file);
    nv_rs_gate_exit();
    return result;
}

static const struct file_operations nv_rs_uvm_fops = {
    .owner = THIS_MODULE,
    .open = nv_rs_uvm_open,
    .release = nv_rs_uvm_release_entry,
    .mmap = nv_rs_uvm_mmap,
    .unlocked_ioctl = nv_rs_uvm_ioctl_entry,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_uvm_compat_ioctl,
#endif
    /* Match stock 580.178.04 uvm_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};

static struct miscdevice nv_rs_uvm_device = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "nvidia-rs-uvm",
    .fops = &nv_rs_uvm_fops,
};

/* /proc/driver/nvidia-uvm: the entries stock nvidia-uvm creates without uvm_enable_debug_procfs
 * (uvm_procfs.c, uvm_gpu.c init_parent_procfs_dir / init_procfs_dirs / init_procfs_files).
 * Rust (uvm::procfs, kernel/uvm_node.rs) chooses the GPU ids and names and counts retains, under
 * nv_rs_uvm_lock; this file only owns the entries and the values the info file prints, so the
 * info reader takes no UVM lock (stock's reader only trylocks its PM lock).
 *
 * Stock creates driver/nvidia-uvm, gpus and cpu at load. Here the tree exists only while the
 * built-in UVM retains a GPU, and never when the directory already exists: made at load, it
 * would make a later stock nvidia-uvm.ko (bridge mode) fail uvm_procfs_init and not load.
 * A GPU whose entries are skipped (a foreign tree owns the path) or fail is still registered;
 * Rust offers it to nv_rs_uvm_procfs_add_gpu again on later registrations. A GPU that finds
 * all NV_RS_UVM_PROCFS_SLOTS parent slots taken is not registered (NV_ERR_INSUFFICIENT_RESOURCES).
 *
 * A stock nvidia-uvm.ko loaded later (stock NVIDIA kept for another GPU) fails uvm_procfs_init,
 * and so its load, if the name is taken. A module notifier therefore removes the built-in tree
 * while nvidia_uvm is coming up, before its init runs, and keeps the path free until it is gone
 * or its load failed; the retained GPUs become pending and are published again by a later
 * registration. A load that was already past that point when the notifier was registered is
 * found in /sys/module before the tree is made (nv_rs_uvm_stock_uvm_present). */
#define NV_RS_UVM_PROCFS_INFO_MAX 320 /* uvm::procfs::INFO_TEXT_MAX */
#define NV_RS_UVM_PROCFS_DIR_MODE (S_IFDIR | S_IRUGO | S_IXUGO) /* NV_CREATE_PROC_DIR */

/* uvm::procfs::EntryNames */
struct nv_rs_uvm_procfs_names {
    char parent_dir[48];
    char gpu_dir[16];
    char id_link[16];
    char instance_link[48];
    char link_target[64];
};

struct nv_rs_uvm_procfs_gpu {
    struct proc_dir_entry *parent_dir;
    struct proc_dir_entry *gpu_dir;
    struct proc_dir_entry *id_link;
    struct proc_dir_entry *instance_link;
    u8 uuid[16];
    u32 id_value;
    int numa_node;
    atomic64_t retained;
};

extern size_t nv_rs_uvm_procfs_format_info(u32 id_value, const u8 *uuid, u64 retained_count,
                                           int closest_cpu_numa_node, char *out, size_t cap);
int nv_rs_uvm_procfs_add_gpu(u32 slot, u32 id_value, u32 gpu_id, const u8 *uuid, u64 retained,
                             const struct nv_rs_uvm_procfs_names *names);
void nv_rs_uvm_procfs_set_retained(u32 slot, u64 count);
void nv_rs_uvm_procfs_remove_gpu(u32 slot);

static struct proc_dir_entry *nv_rs_uvm_proc_root;
static struct proc_dir_entry *nv_rs_uvm_proc_gpus;
static struct nv_rs_uvm_procfs_gpu nv_rs_uvm_proc_gpu[NV_RS_UVM_PROCFS_SLOTS];

static void nv_rs_uvm_proc_reap(struct work_struct *work);
static DECLARE_WORK(nv_rs_uvm_proc_reap_work, nv_rs_uvm_proc_reap);
extern void nv_rs_uvm_procfs_publish_pending(u32 from);

/* GPUs were put off by a removal that is done, and the path is not left to a stock nvidia_uvm.
 * Called with nv_rs_uvm_lock held. */
static bool nv_rs_uvm_proc_publish_due(void)
{
    return nv_rs_uvm_proc_deferred_from < NV_RS_UVM_PROCFS_SLOTS &&
           !nv_rs_uvm_proc_reap_pending() && !nv_rs_uvm_proc_yield;
}

/* The GPUs registered while entries were being removed, published by nv_rs_uvm_proc_reap
 * once nothing is: what their registration would have done, under the same locks and after
 * the same lookup for a foreign tree (ours is gone when none is live). `gen` is the tree
 * generation after the removal; if the tree changed since and none is live, the lookup may
 * be stale, and whatever changed it publishes or defers again.
 *
 * The scan starts at the first GPU that was put off, and the request is taken before it runs.
 * When a publication fails, the removal of its partial entries is pending for the rest of the
 * scan, so every later GPU is put off again and asks for the next run, from its own slot on.
 * The GPU that failed is before that slot: it is left to the next registration, so that a
 * persistent failure cannot keep the work busy, and each run tries each GPU at most once. */
static void nv_rs_uvm_proc_publish_deferred(unsigned int gen)
{
    bool exists = nv_rs_uvm_proc_tree_exists();

    nv_rs_uvm_lock_with_node(false);
    if (nv_rs_uvm_proc_publish_due() && (nv_rs_uvm_proc_live || gen == nv_rs_uvm_proc_gen)) {
        u32 from = nv_rs_uvm_proc_deferred_from;

        if (!nv_rs_uvm_proc_live)
            nv_rs_uvm_proc_exists = exists;
        nv_rs_uvm_proc_deferred_from = NV_RS_UVM_PROCFS_SLOTS;
        nv_rs_uvm_procfs_publish_pending(from);
    }
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
}

/* Removes the entries that were dying when it started, then frees their slots, then publishes
 * the GPUs put off meanwhile. Only this work touches a dying slot, so its entry pointers are
 * read without the lock. */
static void nv_rs_uvm_proc_reap(struct work_struct *work)
{
    struct proc_dir_entry *root;
    unsigned int gen;
    bool publish;
    u32 dying, slot;

    (void)work;
    mutex_lock(&nv_rs_uvm_lock);
    dying = nv_rs_uvm_proc_dying;
    root = nv_rs_uvm_proc_dying_root;
    mutex_unlock(&nv_rs_uvm_lock);
    for (slot = 0; slot < NV_RS_UVM_PROCFS_SLOTS; slot++) {
        struct nv_rs_uvm_procfs_gpu *gpu = &nv_rs_uvm_proc_gpu[slot];

        if (!(dying & BIT(slot)))
            continue;
        proc_remove(gpu->instance_link);
        proc_remove(gpu->id_link);
        proc_remove(gpu->parent_dir);
    }
    proc_remove(root);
    mutex_lock(&nv_rs_uvm_lock);
    for (slot = 0; slot < NV_RS_UVM_PROCFS_SLOTS; slot++)
        if (dying & BIT(slot))
            memset(&nv_rs_uvm_proc_gpu[slot], 0, sizeof(nv_rs_uvm_proc_gpu[slot]));
    WRITE_ONCE(nv_rs_uvm_proc_dying, nv_rs_uvm_proc_dying & ~dying);
    if (nv_rs_uvm_proc_dying_root == root)
        WRITE_ONCE(nv_rs_uvm_proc_dying_root, NULL);
    gen = ++nv_rs_uvm_proc_gen;
    /* With a removal still pending, the run it queued publishes. */
    publish = nv_rs_uvm_proc_publish_due();
    mutex_unlock(&nv_rs_uvm_lock);
    if (publish)
        nv_rs_uvm_proc_publish_deferred(gen);
}

/* deinit_procfs_files, deinit_procfs_dirs and deinit_parent_procfs_dir of the GPU in `slot`,
 * deferred to nv_rs_uvm_proc_reap. Called with nv_rs_uvm_lock held. */
static void nv_rs_uvm_proc_detach_gpu(u32 slot)
{
    WRITE_ONCE(nv_rs_uvm_proc_dying, nv_rs_uvm_proc_dying | BIT(slot));
    queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_proc_reap_work);
}

/* gpu_info_print_common, non-debug part. */
static int nv_rs_uvm_proc_gpu_info_show(struct seq_file *m, void *v)
{
    const struct nv_rs_uvm_procfs_gpu *gpu = m->private;
    char text[NV_RS_UVM_PROCFS_INFO_MAX];
    size_t len;

    (void)v;
    len = nv_rs_uvm_procfs_format_info(gpu->id_value, gpu->uuid, atomic64_read(&gpu->retained),
                                       gpu->numa_node, text, sizeof(text));
    seq_write(m, text, len);
    return 0;
}

/* uvm_procfs_exit, deferred to nv_rs_uvm_proc_reap. Called with nv_rs_uvm_lock held. */
static void nv_rs_uvm_proc_root_remove(void)
{
    if (nv_rs_uvm_proc_root) {
        WRITE_ONCE(nv_rs_uvm_proc_dying_root, nv_rs_uvm_proc_root);
        queue_work(NV_RS_SYSTEM_DFL_WQ, &nv_rs_uvm_proc_reap_work);
    }
    nv_rs_uvm_proc_root = NULL;
    nv_rs_uvm_proc_gpus = NULL;
    nv_rs_uvm_proc_gen++;
}

/* Whether a stock nvidia_uvm is loading or loaded: a live or coming module of that name in
 * module_kset (/sys/module, reached through our own module's kobject; the uvm_sysfs_compat
 * symlink is not a kset member). The module notifier is registered before the UVM device, so
 * it sees every load whose MODULE_STATE_COMING notification comes later. A load that was
 * notified earlier adds its kobject after that notification and before its init, which makes
 * /proc/driver/nvidia-uvm; this lookup finds it from then on. That leaves only a load still
 * between those two steps when the first GPU registers, so the startup of a mixed-driver host
 * (stock nvidia_uvm next to nvidia_rs) is safe without serializing the module loads unless
 * that window is hit. Called with nv_rs_uvm_lock held: a GOING notification takes it too, and
 * the state is GOING before that notification, so a module that is going away is never taken
 * for a coming one. kset_find_obj only takes a spinlock, and its reference keeps the module
 * (and so mk->mod) alive until kobject_put. */
static bool nv_rs_uvm_stock_uvm_present(void)
{
    struct kset *modules = THIS_MODULE->mkobj.kobj.kset;
    struct kobject *kobj;
    bool present = false;

    if (!modules)
        return false;
    kobj = kset_find_obj(modules, "nvidia_uvm");
    if (kobj) {
        struct module_kobject *mk = container_of(kobj, struct module_kobject, kobj);

        present = mk->mod && READ_ONCE(mk->mod->state) != MODULE_STATE_GOING;
        kobject_put(kobj);
    }
    return present;
}

/* uvm_procfs_init */
static int nv_rs_uvm_proc_root_create(void)
{
    if (nv_rs_uvm_proc_exists || nv_rs_uvm_proc_yield || nv_rs_uvm_stock_uvm_present()) {
        pr_info_once("nvidia_rs: /proc/driver/nvidia-uvm belongs to another driver; skipping built-in UVM procfs\n");
        return 0;
    }
    nv_rs_uvm_proc_root = proc_mkdir_mode("driver/nvidia-uvm", NV_RS_UVM_PROCFS_DIR_MODE, NULL);
    if (!nv_rs_uvm_proc_root)
        return -ENOMEM;
    nv_rs_uvm_proc_gen++;
    nv_rs_uvm_proc_gpus = proc_mkdir_mode("gpus", NV_RS_UVM_PROCFS_DIR_MODE, nv_rs_uvm_proc_root);
    if (!nv_rs_uvm_proc_gpus ||
        !proc_mkdir_mode("cpu", NV_RS_UVM_PROCFS_DIR_MODE, nv_rs_uvm_proc_root)) {
        nv_rs_uvm_proc_root_remove();
        return -ENOMEM;
    }
    return 0;
}

/* Last release of the GPU in `slot`, or a failed nv_rs_uvm_procfs_add_gpu: its entries, and the
 * tree after the last one, are removed by nv_rs_uvm_proc_reap. Until then a reader of its info
 * file sees retained_count 0, as stock's does while its remove_gpu runs (uvm_gpu_release_locked
 * drops the count first). Called with nv_rs_uvm_lock held. */
void nv_rs_uvm_procfs_remove_gpu(u32 slot)
{
    if (slot >= NV_RS_UVM_PROCFS_SLOTS || (nv_rs_uvm_proc_dying & BIT(slot)))
        return;
    atomic64_set(&nv_rs_uvm_proc_gpu[slot].retained, 0);
    nv_rs_uvm_proc_detach_gpu(slot);
    if (nv_rs_uvm_proc_live && --nv_rs_uvm_proc_live == 0)
        nv_rs_uvm_proc_root_remove();
}

extern void nv_rs_uvm_procfs_unpublish_all(void);

/* A module is coming up or going away. For nvidia_uvm (stock), step aside before its init runs
 * and take the path back only after it is gone. The notifier runs in the loader's context, with
 * no UVM lock held, and returns only once the built-in entries are removed, so that the path
 * is free when its init runs; it waits for that with no driver lock held. It has to wait:
 * proc_remove finds an entry by name under its parent, so a removal still to come after the
 * stock tree exists would remove that tree, and before ours is gone the stock proc_mkdir
 * fails. */
static int nv_rs_uvm_proc_module_event(struct notifier_block *nb, unsigned long event,
                                       void *data)
{
    struct module *mod = data;
    bool reap = false;
    u32 slot;

    if (strcmp(mod->name, "nvidia_uvm") != 0)
        return NOTIFY_DONE;
    if (event != MODULE_STATE_COMING && event != MODULE_STATE_GOING)
        return NOTIFY_DONE;
    mutex_lock(&nv_rs_uvm_lock);
    if (event == MODULE_STATE_GOING) {
        nv_rs_uvm_proc_yield = false;
    } else if (!nv_rs_uvm_proc_yield) {
        nv_rs_uvm_proc_yield = true;
        if (nv_rs_uvm_proc_live) {
            /* A published slot has its parent directory. */
            for (slot = 0; slot < NV_RS_UVM_PROCFS_SLOTS; slot++)
                if (nv_rs_uvm_proc_gpu[slot].parent_dir && !(nv_rs_uvm_proc_dying & BIT(slot)))
                    nv_rs_uvm_proc_detach_gpu(slot);
            nv_rs_uvm_proc_live = 0;
            nv_rs_uvm_proc_root_remove();
            nv_rs_uvm_procfs_unpublish_all();
            pr_info("nvidia_rs: nvidia_uvm is loading; built-in /proc/driver/nvidia-uvm removed\n");
        }
        reap = nv_rs_uvm_proc_reap_pending();
    }
    mutex_unlock(&nv_rs_uvm_lock);
    if (reap)
        flush_work(&nv_rs_uvm_proc_reap_work);
    return NOTIFY_DONE;
}

static struct notifier_block nv_rs_uvm_proc_module_nb = {
    .notifier_call = nv_rs_uvm_proc_module_event,
};

/* First retain of a GPU (add_gpu), or a later try for one that has none: GPU-<uuid>/0 with its
 * info file and the gpus/<id> and gpus/GI-<uuid> symlinks. `retained` is its retained_count,
 * set before info exists. Nonzero when the entries do not exist: 1 when a foreign tree owns
 * the path or removed entries are still being removed (nv_rs_uvm_proc_reap publishes the GPU
 * after that), a negative errno
 * when an entry could not be made, after undoing the rest. Neither fails the GPU
 * registration, and only a published GPU counts as live. gpu_id is the device that has `uuid`
 * at this call (Rust looks it up again for a later try), which gives closest_cpu_numa_node.
 * Called with nv_rs_uvm_lock held. */
int nv_rs_uvm_procfs_add_gpu(u32 slot, u32 id_value, u32 gpu_id, const u8 *uuid, u64 retained,
                             const struct nv_rs_uvm_procfs_names *names)
{
    struct nv_rs_uvm_procfs_gpu *gpu;
    struct device *dev;

    if (slot >= NV_RS_UVM_PROCFS_SLOTS || !uuid || !names)
        return -EINVAL;
    if (nv_rs_uvm_proc_reap_pending()) {
        if (slot < nv_rs_uvm_proc_deferred_from)
            nv_rs_uvm_proc_deferred_from = slot;
        return 1;
    }
    if (nv_rs_uvm_proc_live == 0) {
        int err = nv_rs_uvm_proc_root_create();

        if (err) {
            pr_warn_once("nvidia_rs: cannot create /proc/driver/nvidia-uvm (%d); GPU registration continues without built-in UVM procfs\n",
                         err);
            return err;
        }
        if (!nv_rs_uvm_proc_gpus)
            return 1;
    }
    nv_rs_uvm_proc_live++;
    gpu = &nv_rs_uvm_proc_gpu[slot];
    memcpy(gpu->uuid, uuid, sizeof(gpu->uuid));
    gpu->id_value = id_value;
    atomic64_set(&gpu->retained, (s64)retained);
    /* closest_cpu_numa_node: dev_to_node(), or numa_mem_id() for an integrated GPU without one. */
    gpu->numa_node = NUMA_NO_NODE;
    dev = nv_rs_rmapi_gpu_device_get(gpu_id);
    if (dev) {
        gpu->numa_node = dev_to_node(dev);
        if (gpu->numa_node == NUMA_NO_NODE && !dev_is_pci(dev))
            gpu->numa_node = numa_mem_id();
        put_device(dev);
    }
    gpu->parent_dir = proc_mkdir_mode(names->parent_dir, NV_RS_UVM_PROCFS_DIR_MODE,
                                      nv_rs_uvm_proc_gpus);
    if (gpu->parent_dir)
        gpu->gpu_dir = proc_mkdir_mode(names->gpu_dir, NV_RS_UVM_PROCFS_DIR_MODE, gpu->parent_dir);
    if (gpu->gpu_dir)
        gpu->id_link = proc_symlink(names->id_link, nv_rs_uvm_proc_gpus, names->link_target);
    if (gpu->id_link)
        gpu->instance_link = proc_symlink(names->instance_link, nv_rs_uvm_proc_gpus,
                                          names->link_target);
    if (gpu->instance_link &&
        proc_create_single_data("info", 0444, gpu->gpu_dir, nv_rs_uvm_proc_gpu_info_show, gpu))
        return 0;
    nv_rs_uvm_procfs_remove_gpu(slot);
    pr_warn_once("nvidia_rs: cannot create the /proc/driver/nvidia-uvm entries of a GPU; GPU registration continues without them\n");
    return -ENOMEM;
}

/* retained_count of the GPU in `slot` after another retain or a release that is not the last. */
void nv_rs_uvm_procfs_set_retained(u32 slot, u64 count)
{
    if (slot < NV_RS_UVM_PROCFS_SLOTS)
        atomic64_set(&nv_rs_uvm_proc_gpu[slot].retained, (s64)count);
}

/* Stock 580.178.04 nvidia-uvm option (uvm_mmu.c:70-97): unset = video memory with a system memory fallback,
 * sys = system memory. vid keeps the fallback here: tables made under .mmap cannot reach the video memory
 * allocator. Other values keep the default, as in stock. */
static char *uvm_page_table_location;
module_param(uvm_page_table_location, charp, 0444);
MODULE_PARM_DESC(uvm_page_table_location,
                 "Set the location for UVM-allocated page tables. Choices are: vid, sys.");

bool nv_rs_uvm_pt_location_vid(void);
bool nv_rs_uvm_pt_location_vid(void)
{
    return !uvm_page_table_location || strcmp(uvm_page_table_location, "sys") != 0;
}

static bool uvm_sysfs_compat = true;
module_param(uvm_sysfs_compat, bool, 0444);
MODULE_PARM_DESC(uvm_sysfs_compat,
                 "Expose /sys/module/nvidia_uvm for built-in UVM when nvidia_rs owns major 195 (default 1; set 0 to disable)");
static bool nv_rs_sysfs_nvidia_uvm_linked;
static bool nv_rs_uvm_proc_module_nb_registered;

/*
 * The stock open module's switches for the VA space's mm and HMM (OGKM 615.71.09 uvm_va_space_mm.c:159,
 * uvm_hmm.c:29), same names, types and defaults, but parameters of nvidia_rs, whose integrated UVM replaces
 * nvidia_uvm: a setting is written `options nvidia_rs <name>=<value>`, and an `options nvidia_uvm ...` line does not
 * reach it (the module it names is not loaded). /sys/module/nvidia_rs/parameters/<name> shows the value in effect.
 * They count only with a 6xx driver profile, and only for what the kernel side implements (uvm_node.rs:
 * hmm_support): uvm_enable_va_space_mm since H2, uvm_disable_hmm since H3 (pageable memory access, while a GPU
 * services its faults in mode 3).
 */
static int uvm_enable_va_space_mm = 1;
module_param(uvm_enable_va_space_mm, int, 0444);
MODULE_PARM_DESC(uvm_enable_va_space_mm,
                 "Set to 0 to disable UVM from using mmu_notifiers to create an association between a UVM VA space "
                 "and a process. This will also disable pageable memory access via either ATS or HMM. "
                 "(nvidia_rs: set as options nvidia_rs; an options nvidia_uvm line does not reach it)");
static bool uvm_disable_hmm;
module_param(uvm_disable_hmm, bool, 0444);
MODULE_PARM_DESC(uvm_disable_hmm, "Force-disable HMM functionality in the UVM driver. Default: false. "
                 "(nvidia_rs: set as options nvidia_rs; an options nvidia_uvm line does not reach it)");

/* ModuleConfig bits (nv_rs_core::uvm::va_space). */
#define NV_RS_UVM_CFG_MMU_NOTIFIERS      0x1u
#define NV_RS_UVM_CFG_CONFIG_HMM         0x2u
#define NV_RS_UVM_CFG_ENABLE_VA_SPACE_MM 0x4u
#define NV_RS_UVM_CFG_DISABLE_HMM        0x8u

static u32 nv_rs_uvm_module_config(void)
{
    u32 bits = 0;

    /* UVM_CAN_USE_MMU_NOTIFIERS() (uvm_linux.h:121-125) */
    if (IS_ENABLED(CONFIG_MMU_NOTIFIER))
        bits |= NV_RS_UVM_CFG_MMU_NOTIFIERS;
    /* UVM_IS_CONFIG_HMM() (uvm_linux.h:90-94); migrate_device_range() probed by kernel-open/compat_probes.mk */
#if defined(CONFIG_HMM_MIRROR) && defined(CONFIG_DEVICE_PRIVATE) && defined(NV_RS_HAVE_MIGRATE_DEVICE_RANGE)
    /* nvidia_rs's pageable-fault service maps 4 KiB host pages (hmm_range_fault on one PAGE_SIZE page, a 4 KiB GPU
     * PTE): on a kernel with bigger pages it does not advertise HMM at all */
    if (PAGE_SIZE == 4096)
        bits |= NV_RS_UVM_CFG_CONFIG_HMM;
#endif
    if (uvm_enable_va_space_mm)
        bits |= NV_RS_UVM_CFG_ENABLE_VA_SPACE_MM;
    if (uvm_disable_hmm)
        bits |= NV_RS_UVM_CFG_DISABLE_HMM;
    return bits;
}

int nv_rs_uvm_node_init(void)
{
    struct kobject *module = &THIS_MODULE->mkobj.kobj;
    int status;

    nv_rs_uvm_device.mode = nv_rs_device_file_initial_mode();
    nv_rs_uvm_set_module_config(nv_rs_uvm_module_config());
    /* Before the device exists, so no GPU registration runs unwatched; a stock nvidia_uvm
     * notified earlier is found by nv_rs_uvm_stock_uvm_present. */
    nv_rs_uvm_proc_module_nb_registered = register_module_notifier(&nv_rs_uvm_proc_module_nb) == 0;
    if (!nv_rs_uvm_proc_module_nb_registered)
        pr_warn("nvidia_rs: cannot watch for nvidia_uvm; a later stock nvidia_uvm load may fail while built-in UVM holds /proc/driver/nvidia-uvm\n");
    status = misc_register(&nv_rs_uvm_device);
    if (status) {
        if (nv_rs_uvm_proc_module_nb_registered) {
            unregister_module_notifier(&nv_rs_uvm_proc_module_nb);
            nv_rs_uvm_proc_module_nb_registered = false;
        }
        return status;
    }

    /* CUDA probes initstate before asking nvidia-modprobe to load stock UVM. */
    if (uvm_sysfs_compat && nv_rs_rmapi_owns_standard_nodes() && module->parent)
        nv_rs_sysfs_nvidia_uvm_linked =
            sysfs_create_link_nowarn(module->parent, module, "nvidia_uvm") == 0;
    return 0;
}

static void nv_rs_uvm_drain_cpu_dma_ht(void)
{
    struct nv_rs_uvm_cpu_dma_record records[16] = {};

    for (;;) {
        u32 count, i;

        mutex_lock(&nv_rs_uvm_cpu_dma_lock);
        count = nv_rs_uvm_dma_pop_batch(records, ARRAY_SIZE(records));
        mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
        if (!count)
            break;
        for (i = 0; i < count; i++) {
            dma_unmap_page(records[i].dev, (dma_addr_t)records[i].dma,
                           PAGE_SIZE, DMA_BIDIRECTIONAL);
            put_page(records[i].page);
            put_device(records[i].dev);
        }
    }
    mutex_lock(&nv_rs_uvm_cpu_dma_lock);
    nv_rs_uvm_dma_release_storage();
    mutex_unlock(&nv_rs_uvm_cpu_dma_lock);
}

void nv_rs_uvm_node_exit(void)
{
    if (nv_rs_sysfs_nvidia_uvm_linked) {
        sysfs_remove_link(THIS_MODULE->mkobj.kobj.parent, "nvidia_uvm");
        nv_rs_sysfs_nvidia_uvm_linked = false;
    }
    nv_rs_uvm_fault_poll_shutdown();
    misc_deregister(&nv_rs_uvm_device);
    cancel_work_sync(&nv_rs_uvm_drain_work);
    nv_rs_rm_api_lock();
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_node_cleanup();
    nv_rs_uvm_hmm_orphans_free();
    nv_rs_uvm_proc_root_remove();
    /* Nothing is published from here on. */
    nv_rs_uvm_proc_deferred_from = NV_RS_UVM_PROCFS_SLOTS;
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    nv_rs_rm_api_unlock();
    /* The procfs removals queued above, with no driver lock held. Nothing queues more now. */
    flush_work(&nv_rs_uvm_proc_reap_work);
    /* Only now is driver/nvidia-uvm free: until here a stock nvidia_uvm coming up waits in the
     * notifier for the removal above instead of failing its proc_mkdir. */
    if (nv_rs_uvm_proc_module_nb_registered) {
        unregister_module_notifier(&nv_rs_uvm_proc_module_nb);
        nv_rs_uvm_proc_module_nb_registered = false;
    }
    cancel_work_sync(&nv_rs_uvm_drain_work);
    nv_rs_uvm_drain_cpu_dma_ht();
    /* uvm_devmem_deinit, uvm_devmem_exit: the device-private ranges go with the module */
    nv_rs_uvm_hmm_devmem_release();
    nv_rs_hmm_devmem_exit();
}
