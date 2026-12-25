"""Built-in UVM procfs entries are removed with no driver lock held.

proc_remove waits for the readers of an info file or a link, and a reader's user copy can fault
for as long as userspace wants. The uvm_node.c functions run on the host against a fixture whose
proc_remove fails when nv_rs_uvm_lock or the RM node lock is held, and whose work queue runs only
when flushed. A GPU registered while a removal is pending does not wait for it: the work
publishes the GPU once the removal is done.

The second program drives REGISTER_GPU through nv_rs_uvm_ioctl while the reap work runs on a
thread of its own and is held inside proc_remove, as by a reader stuck in its user copy.
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kernel-open/nvidia/uvm_node.c"


def definition(source, pattern, name):
    match = re.search(pattern, source)
    if match is None:
        raise AssertionError(f"{name} not found in {SOURCE}")
    return match.group()


def function(source, name):
    return definition(
        source,
        rf"(?m)^(?:static )?(?:bool|int|long|void) {name}\([^)]*\)\n\{{[\s\S]*?\n\}}",
        name,
    )


def struct(source, name):
    return definition(source, rf"(?m)^struct {name} \{{[\s\S]*?\n\}};", name)


def define(source, name):
    return definition(source, rf"(?m)^#define {name} .*$", name)


FIXTURE = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;
typedef struct { s64 counter; } atomic64_t;
static void atomic64_set(atomic64_t *v, s64 value) { v->counter = value; }
#define BIT(n) (1UL << (n))
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define EINVAL 22
#define ENOMEM 12
#define ERESTARTSYS 512
#define NUMA_NO_NODE (-1)
#define NOTIFY_DONE 0
#define S_IFDIR 0040000
#define S_IRUGO 0444
#define S_IXUGO 0111
#define pr_info(...) ((void)0)
#define pr_info_once(...) ((void)0)
#define pr_warn_once(...) ((void)0)
#define NV_RS_UVM_PROCFS_DIR_MODE (S_IFDIR | S_IRUGO | S_IXUGO)
enum { MODULE_STATE_LIVE, MODULE_STATE_COMING, MODULE_STATE_GOING };
struct kobject { struct kobject *parent; };
struct module_kobject { struct kobject kobj; };
struct module { const char *name; struct module_kobject mkobj; };
static struct module this_module = { .name = "nvidia_rs" };
#define THIS_MODULE (&this_module)
struct notifier_block { int unused; };
struct seq_file;
struct device { int node; };

/* The driver locks the calling thread holds. */
static _Thread_local bool locked, rm_locked;
struct mutex { pthread_mutex_t m; };
static struct mutex nv_rs_uvm_lock = { PTHREAD_MUTEX_INITIALIZER };
static pthread_mutex_t rm_node_lock = PTHREAD_MUTEX_INITIALIZER;
static void mutex_lock(struct mutex *lock)
{
    assert(lock == &nv_rs_uvm_lock && !locked);
    pthread_mutex_lock(&lock->m);
    locked = true;
}
static int mutex_lock_interruptible(struct mutex *lock) { mutex_lock(lock); return 0; }
static int mutex_trylock(struct mutex *lock)
{
    assert(lock == &nv_rs_uvm_lock && !locked);
    if (pthread_mutex_trylock(&lock->m))
        return 0;
    locked = true;
    return 1;
}
static void mutex_unlock(struct mutex *lock)
{
    assert(lock == &nv_rs_uvm_lock && locked);
    locked = false;
    pthread_mutex_unlock(&lock->m);
}
/* Taken before nv_rs_uvm_lock. */
static void nv_rs_rmapi_node_lock(void)
{
    assert(!locked && !rm_locked);
    pthread_mutex_lock(&rm_node_lock);
    rm_locked = true;
}
static int nv_rs_rmapi_node_lock_interruptible(void) { nv_rs_rmapi_node_lock(); return 0; }
static void nv_rs_rmapi_node_unlock(void)
{
    assert(rm_locked);
    rm_locked = false;
    pthread_mutex_unlock(&rm_node_lock);
}
/* Taken before the RM node lock. */
static void nv_rs_rm_api_lock(void) { assert(!locked && !rm_locked); }
static void nv_rs_rm_api_unlock(void) {}

/* The reap work's checkpoint: while hold_removal is set, proc_remove waits there, as it waits
 * for a reader stuck in its user copy, until the test clears it. */
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_changed = PTHREAD_COND_INITIALIZER;
static bool hold_removal, removal_held;

struct proc_dir_entry { int unused; };
static struct proc_dir_entry entries[128];
static unsigned made, removed, created_info;
/* How many of the next proc_symlink calls fail (UINT_MAX: all of them). */
static unsigned fail_symlinks;
static s64 info_retained;
static struct proc_dir_entry *make(void) { assert(made < 128); return &entries[made++]; }
static struct proc_dir_entry *proc_mkdir_mode(const char *name, unsigned mode, struct proc_dir_entry *parent)
{
    (void)name; (void)mode; (void)parent;
    return make();
}
static struct proc_dir_entry *proc_symlink(const char *name, struct proc_dir_entry *parent, const char *dest)
{
    (void)name; (void)parent; (void)dest;
    if (!fail_symlinks)
        return make();
    if (fail_symlinks != UINT_MAX)
        fail_symlinks--;
    return NULL;
}
/* Waits for the entry's readers: never with the UVM lock or the RM node lock. */
static void proc_remove(struct proc_dir_entry *entry)
{
    assert(!locked && !rm_locked);
    pthread_mutex_lock(&gate);
    if (hold_removal) {
        removal_held = true;
        pthread_cond_broadcast(&gate_changed);
        while (hold_removal)
            pthread_cond_wait(&gate_changed, &gate);
        removal_held = false;
    }
    if (entry)
        removed++;
    pthread_mutex_unlock(&gate);
}
/* A path lookup, with no driver lock held: whether a foreign driver/nvidia-uvm exists. */
static bool foreign;
static unsigned lookups;
static bool nv_rs_uvm_proc_tree_exists(void) { assert(!locked && !rm_locked); lookups++; return foreign; }

/* The work runs when it is flushed, on the flushing thread. A flush while another thread runs
 * it waits for that run, as flush_work does. */
struct work_struct { void (*func)(struct work_struct *); bool queued, running; };
#define NV_RS_SYSTEM_DFL_WQ 0
static pthread_mutex_t work_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t work_done = PTHREAD_COND_INITIALIZER;
static bool queue_work(int wq, struct work_struct *work)
{
    (void)wq;
    pthread_mutex_lock(&work_lock);
    work->queued = true;
    pthread_mutex_unlock(&work_lock);
    return true;
}
static void flush_work(struct work_struct *work)
{
    assert(!locked && !rm_locked);
    pthread_mutex_lock(&work_lock);
    while (work->running)
        pthread_cond_wait(&work_done, &work_lock);
    while (work->queued) {
        work->queued = false;
        work->running = true;
        pthread_mutex_unlock(&work_lock);
        work->func(work);
        pthread_mutex_lock(&work_lock);
        work->running = false;
        pthread_cond_broadcast(&work_done);
    }
    pthread_mutex_unlock(&work_lock);
}
static void cancel_work_sync(struct work_struct *work) { assert(!work->queued && !work->running); }
static struct device the_device = { .node = 1 };
static struct device *nv_rs_rmapi_gpu_device_get(u32 gpu_id) { (void)gpu_id; return &the_device; }
static void put_device(struct device *dev) { (void)dev; }
static int dev_to_node(struct device *dev) { return dev->node; }
static bool dev_is_pci(struct device *dev) { (void)dev; return true; }
static int numa_mem_id(void) { return 0; }
static bool nv_rs_uvm_stock_uvm_present(void) { return false; }
static unsigned unpublished;
static void nv_rs_uvm_procfs_unpublish_all(void) { assert(locked); unpublished++; }

static unsigned int nv_rs_uvm_proc_live, nv_rs_uvm_proc_gen;
static bool nv_rs_uvm_proc_exists, nv_rs_uvm_proc_yield;
static u32 nv_rs_uvm_proc_dying;
static struct proc_dir_entry *nv_rs_uvm_proc_dying_root;
static struct proc_dir_entry *nv_rs_uvm_proc_root, *nv_rs_uvm_proc_gpus;
"""

AFTER_STRUCTS = r"""
static struct nv_rs_uvm_procfs_gpu nv_rs_uvm_proc_gpu[NV_RS_UVM_PROCFS_SLOTS];
static void nv_rs_uvm_proc_reap(struct work_struct *work);
static struct work_struct nv_rs_uvm_proc_reap_work = { .func = nv_rs_uvm_proc_reap };
static int nv_rs_uvm_proc_gpu_info_show(struct seq_file *m, void *v) { (void)m; (void)v; return 0; }
static void *proc_create_single_data(const char *name, unsigned mode, struct proc_dir_entry *parent,
                                     int (*show)(struct seq_file *, void *), void *data)
{
    (void)name; (void)mode; (void)parent; (void)show;
    created_info++;
    /* Readable from here on: the count must already be the GPU's. */
    info_retained = ((struct nv_rs_uvm_procfs_gpu *)data)->retained.counter;
    return make();
}
void nv_rs_uvm_procfs_remove_gpu(u32 slot);
void nv_rs_uvm_procfs_publish_pending(u32 from);

/* nv_rs_uvm_node_exit */
static bool nv_rs_sysfs_nvidia_uvm_linked, nv_rs_uvm_proc_module_nb_registered;
static struct notifier_block nv_rs_uvm_proc_module_nb;
static unsigned unregistered;
static int unregister_module_notifier(struct notifier_block *nb)
{
    /* Only once the built-in tree is gone: no entry is live, dying or queued for removal. */
    assert(nb == &nv_rs_uvm_proc_module_nb && !locked && !rm_locked);
    assert(!nv_rs_uvm_proc_root && !nv_rs_uvm_proc_live && !nv_rs_uvm_proc_dying);
    assert(!nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_reap_work.queued);
    unregistered++;
    return 0;
}
static void sysfs_remove_link(struct kobject *dir, const char *name) { (void)dir; (void)name; }
static void nv_rs_uvm_fault_poll_shutdown(void) {}
struct miscdevice { int unused; };
static struct miscdevice nv_rs_uvm_device;
static void misc_deregister(struct miscdevice *dev) { assert(dev == &nv_rs_uvm_device); }
static struct work_struct nv_rs_uvm_drain_work;
static void nv_rs_uvm_drain_cpu_dma_ht(void) {}
static void nv_rs_uvm_hmm_orphans_free(void) { }
/* H4's device-private ranges go at the end of nv_rs_uvm_node_exit, with no driver lock held */
static void nv_rs_uvm_hmm_devmem_release(void) { assert(!locked && !rm_locked); }
static void nv_rs_hmm_devmem_exit(void) { assert(!locked && !rm_locked); }
/* nv_rs_uvm_node_cleanup releases the GPU in this slot (its last retain). */
static u32 exit_release_slot = NV_RS_UVM_PROCFS_SLOTS;
static void nv_rs_uvm_node_cleanup(void)
{
    assert(locked && rm_locked);
    nv_rs_uvm_procfs_remove_gpu(exit_release_slot);
}
"""

MODEL = r"""
static const struct nv_rs_uvm_procfs_names names;
static const u8 uuid[16] = { 1 };
/* The Rust side: the retained_count of each GPU retained without entries. */
static u64 pending[NV_RS_UVM_PROCFS_SLOTS];
/* Publication scans, and the add_gpu calls each GPU got from them. */
static unsigned publications, tries[NV_RS_UVM_PROCFS_SLOTS];

/* procfs_publish_pending: every pending GPU from slot `from` on, with its current count. */
static void scan(u32 from)
{
    u32 slot;

    assert(locked);
    for (slot = from; slot < NV_RS_UVM_PROCFS_SLOTS; slot++) {
        if (!pending[slot])
            continue;
        tries[slot]++;
        if (nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, pending[slot], &names) == 0)
            pending[slot] = 0;
    }
}

/* nv_rs_uvm_procfs_publish_pending: under both locks. */
void nv_rs_uvm_procfs_publish_pending(u32 from)
{
    assert(locked && rm_locked);
    publications++;
    scan(from);
}

static void remove_gpu(u32 slot)
{
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(slot);
    mutex_unlock(&nv_rs_uvm_lock);
}
"""

CHECKS = r"""
/* The first retain of the GPU in `slot`, as REGISTER_GPU makes it. */
static int add(u32 slot, u64 retained)
{
    int rc;

    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    rc = nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, retained, &names);
    pending[slot] = rc ? retained : 0;
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    return rc;
}

int main(void)
{
    struct module stock = { .name = "nvidia_uvm" };
    struct proc_dir_entry *old_dir;
    unsigned before, gen, gone, scans;

    /* A GPU first published with two retains shows two as soon as info exists. */
    assert(add(0, 2) == 0 && info_retained == 2);
    assert(add(1, 1) == 0 && info_retained == 1);
    assert(nv_rs_uvm_proc_live == 2 && nv_rs_uvm_proc_root);

    /* The last release under the UVM lock only takes the entries out of use: the info data
     * stays for running readers, and the slot is not reused until they are removed. Its
     * retained_count reads 0 from here on. */
    old_dir = nv_rs_uvm_proc_gpu[0].parent_dir;
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(removed == 0 && nv_rs_uvm_proc_dying == BIT(0) && nv_rs_uvm_proc_reap_work.queued);
    assert(nv_rs_uvm_proc_gpu[0].id_value == 1 && nv_rs_uvm_proc_gpu[0].parent_dir == old_dir);
    assert(nv_rs_uvm_proc_gpu[0].retained.counter == 0);
    /* A second removal of a dying slot is ignored. */
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(nv_rs_uvm_proc_live == 1);
    mutex_unlock(&nv_rs_uvm_lock);

    /* A registration meanwhile does not wait for the removal: its GPU, here in the dying slot,
     * is retained without entries, and the old entries and their data stay as they are. */
    before = created_info;
    assert(add(0, 3) == 1 && pending[0] == 3 && nv_rs_uvm_proc_deferred_from == 0);
    assert(created_info == before && nv_rs_uvm_proc_gpu[0].parent_dir == old_dir);
    gen = nv_rs_uvm_proc_gen;
    flush_work(&nv_rs_uvm_proc_reap_work);
    /* The work removes the old entries with no lock held, then publishes the GPU under both
     * locks with its count. */
    assert(removed == 3 && !nv_rs_uvm_proc_dying && nv_rs_uvm_proc_gen != gen);
    assert(publications == 1 && !pending[0]);
    assert(nv_rs_uvm_proc_deferred_from == NV_RS_UVM_PROCFS_SLOTS);
    assert(created_info == before + 1 && info_retained == 3 && nv_rs_uvm_proc_live == 2);
    assert(nv_rs_uvm_proc_gpu[0].parent_dir && nv_rs_uvm_proc_gpu[0].parent_dir != old_dir);

    /* A removal that put nothing off publishes nothing. */
    remove_gpu(0);
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 6 && publications == 1);

    /* The last GPU takes the tree with it, also after the locks are dropped. */
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(1);
    assert(nv_rs_uvm_proc_live == 0 && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_dying_root);
    mutex_unlock(&nv_rs_uvm_lock);
    /* A registration in between does not make a second tree next to the dying one (which its
     * own lookup found). The work makes the new tree once the old one is gone, after looking
     * again for a foreign one. */
    nv_rs_uvm_proc_exists = true;
    assert(add(2, 1) == 1 && !nv_rs_uvm_proc_root && removed == 6);
    before = lookups;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 10 && !nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_dying);
    assert(lookups == before + 1 && !nv_rs_uvm_proc_exists && nv_rs_uvm_proc_root);
    assert(publications == 2 && !pending[2] && nv_rs_uvm_proc_live == 1);

    /* A foreign tree that appeared meanwhile keeps the GPU pending. */
    remove_gpu(2);
    assert(add(4, 1) == 1);
    foreign = true;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 14 && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_exists);
    assert(publications == 3 && pending[4] == 1);
    assert(nv_rs_uvm_proc_deferred_from == NV_RS_UVM_PROCFS_SLOTS);
    foreign = false;
    nv_rs_uvm_proc_exists = false;
    pending[4] = 0;

    /* A publication that fails after a removal queues the removal of its partial entries, and
     * the GPUs after it in the same scan are put off again. The next run starts at the first
     * of those and publishes them; the GPU that failed is left to the next registration. */
    assert(add(5, 1) == 0);
    remove_gpu(5);
    assert(add(6, 1) == 1 && add(7, 1) == 1 && nv_rs_uvm_proc_deferred_from == 6);
    fail_symlinks = 1;
    scans = publications;
    before = created_info;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(!nv_rs_uvm_proc_reap_work.queued && publications == scans + 2);
    assert(tries[6] == 1 && pending[6] == 1);
    assert(tries[7] == 2 && !pending[7] && created_info == before + 1 && info_retained == 1);
    assert(!nv_rs_uvm_proc_reap_pending() && nv_rs_uvm_proc_live == 1 && nv_rs_uvm_proc_root);
    assert(nv_rs_uvm_proc_deferred_from == NV_RS_UVM_PROCFS_SLOTS);
    pending[6] = 0;

    /* A persistent failure ends: each run tries each GPU once, and a run that puts nothing off
     * asks for no other. */
    remove_gpu(7);
    assert(add(8, 1) == 1 && add(9, 1) == 1);
    fail_symlinks = UINT_MAX;
    scans = publications;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(!nv_rs_uvm_proc_reap_work.queued && publications == scans + 2);
    assert(tries[8] == 1 && tries[9] == 2 && pending[8] == 1 && pending[9] == 1);
    assert(!nv_rs_uvm_proc_reap_pending() && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_live == 0);
    assert(nv_rs_uvm_proc_deferred_from == NV_RS_UVM_PROCFS_SLOTS);
    fail_symlinks = 0;
    pending[8] = pending[9] = 0;

    /* A stock nvidia_uvm coming up: the notifier returns once the tree is removed, and it
     * removes it with no driver lock held. Nothing is published for the GPUs it unpublished. */
    assert(add(3, 1) == 0 && nv_rs_uvm_proc_live == 1);
    gone = removed;
    before = publications;
    assert(nv_rs_uvm_proc_module_event(NULL, MODULE_STATE_COMING, &stock) == NOTIFY_DONE);
    assert(!locked && nv_rs_uvm_proc_yield && unpublished == 1);
    assert(!nv_rs_uvm_proc_reap_work.queued && removed == gone + 4 && publications == before);
    assert(!nv_rs_uvm_proc_root && !nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_dying);
    assert(nv_rs_uvm_proc_live == 0 && nv_rs_uvm_proc_gpu[3].id_value == 0);
    assert(nv_rs_uvm_proc_module_event(NULL, MODULE_STATE_GOING, &stock) == NOTIFY_DONE);
    assert(!nv_rs_uvm_proc_yield);

    /* Node exit keeps the notifier until its tree is removed: a stock nvidia_uvm coming up
     * meanwhile waits in it for the path instead of failing its proc_mkdir. */
    assert(add(10, 1) == 0 && nv_rs_uvm_proc_live == 1);
    nv_rs_uvm_proc_module_nb_registered = true;
    exit_release_slot = 10;
    gone = removed;
    nv_rs_uvm_node_exit();
    assert(unregistered == 1 && !nv_rs_uvm_proc_module_nb_registered && removed == gone + 4);
    return 0;
}
"""

IOCTL_FIXTURE = r"""
#define __user
#define unlikely(x) (x)
#define GFP_KERNEL_ACCOUNT 0
#define EBADFD 77
#define EFAULT 14
#define pr_info_ratelimited(...) ((void)0)
struct file_operations { int unused; };
static const struct file_operations nv_rs_uvm_fops;
struct file { void *private_data; const struct file_operations *f_op; };
struct mm_struct { int unused; };
static struct { struct mm_struct *mm; } *current = &(__typeof__(*current)){ 0 };
static bool mmget_not_zero(struct mm_struct *mm) { (void)mm; abort(); }
static void mmput(struct mm_struct *mm) { (void)mm; abort(); }
static void mmgrab(struct mm_struct *mm) { (void)mm; abort(); }
static bool nv_rs_uvm_file_is_mm(const void *file) { (void)file; return false; }
static bool nv_rs_uvm_file_mm_enabled(const void *file) { (void)file; return false; }
/* only a UVM_INITIALIZE that binds an mm gets here */
#define pr_warn_ratelimited(...) ((void)0)
static bool nv_rs_uvm_file_pageable_access(const void *file) { (void)file; abort(); }
static int nv_rs_hmm_register_mm(struct mm_struct *mm) { (void)mm; abort(); }
static void nv_rs_uvm_refuse_pageable(struct nv_rs_uvm_handle *handle) { (void)handle; abort(); }
static struct file *fget(int fd) { (void)fd; return NULL; }
static void fput(struct file *file) { (void)file; }
static void *kvmalloc(size_t size, int flags) { (void)flags; return malloc(size); }
static void kvfree(void *buf) { free(buf); }
static unsigned long copy_from_user(void *to, const void *from, unsigned long n)
{
    memcpy(to, from, n);
    return 0;
}
static unsigned long copy_to_user(void *to, const void *from, unsigned long n)
{
    memcpy(to, from, n);
    return 0;
}
static bool nv_rs_runtime_engines(void) { return false; }
static long nv_rs_uvm_export_dmabuf(struct nv_rs_uvm_handle *handle, unsigned long arg)
{
    (void)handle; (void)arg;
    abort();
}
/* REGISTER_GPU's parameters here: the slot Rust gives the GPU, in the first byte. */
#define REGISTER_PARAMS 16
static int nv_rs_uvm_file_route_size(const void *file, u32 command, size_t *size)
{
    (void)file;
    assert(command == NV_RS_UVM_REGISTER_GPU);
    *size = REGISTER_PARAMS;
    return 0;
}
static int nv_rs_uvm_file_route_status_offset(const void *file, u32 command, size_t *offset)
{
    (void)file; (void)command; (void)offset;
    return -1;
}
static int nv_rs_uvm_file_tools_copy(void *file, u32 command, u8 *block, size_t length)
{
    (void)file; (void)command; (void)block; (void)length;
    return 0;
}
/* only for a pageable UVM_MIGRATE, which this fixture's ioctl never defers */
static int nv_rs_uvm_hmm_migrate_api(struct nv_rs_uvm_handle *handle, u8 *buf, size_t size, bool to_gpu,
                                     u64 serial)
{
    (void)handle; (void)buf; (void)size; (void)to_gpu; (void)serial;
    abort();
}
static u64 nv_rs_uvm_hmm_migrate_serial(struct nv_rs_uvm_handle *handle, const u8 *buf, size_t size)
{
    (void)handle; (void)buf; (void)size;
    abort();
}
/* REGISTER_GPU's retain_gpu -> retain_parent_slot: the pending GPUs first, then the new one. */
static unsigned registrations;
static int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length, bool mm_same,
                                void *mm_other, bool mm_live,
                                struct nv_rs_external_map_diagnostic *diagnostic, bool rm_lock_held)
{
    u32 slot = block[0];

    (void)file; (void)mm_same; (void)mm_other; (void)mm_live; (void)diagnostic;
    assert(command == NV_RS_UVM_REGISTER_GPU && length == REGISTER_PARAMS);
    assert(rm_lock_held && locked && rm_locked);
    registrations++;
    scan(0);
    pending[slot] = nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, 1, &names) ? 1 : 0;
    return 0;
}
"""

IOCTL_CHECKS = r"""
static long register_gpu(struct file *file, u8 slot)
{
    u8 params[REGISTER_PARAMS] = { slot };

    return nv_rs_uvm_ioctl(file, NV_RS_UVM_REGISTER_GPU, (unsigned long)params);
}

static void *run_reap_work(void *arg)
{
    (void)arg;
    flush_work(&nv_rs_uvm_proc_reap_work);
    return NULL;
}

static void registration_waited(int sig)
{
    static const char msg[] = "REGISTER_GPU waited for the held procfs removal\n";

    (void)sig;
    if (write(2, msg, sizeof(msg) - 1) < 0)
        _exit(2);
    _exit(1);
}

int main(void)
{
    struct nv_rs_uvm_handle handle = { 0 };
    struct file file = { .private_data = &handle };
    struct proc_dir_entry *old_dir;
    pthread_t reaper;
    bool held, dying;
    unsigned before;

    /* A GPU registers through the ioctl and gets its entries. */
    assert(register_gpu(&file, 0) == 0 && registrations == 1);
    assert(created_info == 1 && nv_rs_uvm_proc_live == 1 && nv_rs_uvm_proc_root);
    old_dir = nv_rs_uvm_proc_gpu[0].parent_dir;
    /* Its last release: the entries and the tree are left to the reap work, and Rust frees the
     * slot. */
    remove_gpu(0);
    assert(nv_rs_uvm_proc_live == 0 && nv_rs_uvm_proc_reap_work.queued);

    /* The work runs on a thread of its own and stops at the checkpoint in its first
     * proc_remove. */
    hold_removal = true;
    assert(pthread_create(&reaper, NULL, run_reap_work, NULL) == 0);
    pthread_mutex_lock(&gate);
    while (!removal_held)
        pthread_cond_wait(&gate_changed, &gate);
    pthread_mutex_unlock(&gate);
    mutex_lock(&nv_rs_uvm_lock);
    dying = nv_rs_uvm_proc_reap_pending() && (nv_rs_uvm_proc_dying & BIT(0));
    mutex_unlock(&nv_rs_uvm_lock);
    assert(dying);

    /* The next GPU registers through the ioctl and gets the freed slot. REGISTER_GPU returns
     * while the removal is still held; one that waited for it never returns, and the alarm
     * fails the test. */
    before = created_info;
    signal(SIGALRM, registration_waited);
    alarm(5);
    assert(register_gpu(&file, 0) == 0);
    alarm(0);
    pthread_mutex_lock(&gate);
    held = removal_held;
    pthread_mutex_unlock(&gate);
    mutex_lock(&nv_rs_uvm_lock);
    dying = nv_rs_uvm_proc_reap_pending() && (nv_rs_uvm_proc_dying & BIT(0));
    mutex_unlock(&nv_rs_uvm_lock);
    assert(held && dying && registrations == 2 && pending[0] == 1);
    assert(created_info == before && nv_rs_uvm_proc_gpu[0].parent_dir == old_dir);
    assert(nv_rs_uvm_proc_deferred_from == 0);

    /* Released, the work finishes the removal and then publishes the GPU. */
    pthread_mutex_lock(&gate);
    hold_removal = false;
    pthread_cond_broadcast(&gate_changed);
    pthread_mutex_unlock(&gate);
    assert(pthread_join(reaper, NULL) == 0);
    assert(!nv_rs_uvm_proc_reap_pending() && !nv_rs_uvm_proc_reap_work.queued);
    assert(!pending[0] && created_info == before + 1 && info_retained == 1);
    assert(nv_rs_uvm_proc_live == 1 && nv_rs_uvm_proc_root);
    assert(nv_rs_uvm_proc_gpu[0].parent_dir && nv_rs_uvm_proc_gpu[0].parent_dir != old_dir);
    assert(nv_rs_uvm_proc_deferred_from == NV_RS_UVM_PROCFS_SLOTS);
    return 0;
}
"""


def procfs_program(source):
    return (
        FIXTURE,
        function(source, "nv_rs_uvm_take_node_lock"),
        function(source, "nv_rs_uvm_lock_with_node"),
        define(source, "NV_RS_UVM_PROCFS_SLOTS"),
        definition(source, r"(?m)^static u32 nv_rs_uvm_proc_deferred_from = .*;$",
                   "nv_rs_uvm_proc_deferred_from"),
        struct(source, "nv_rs_uvm_procfs_names"),
        struct(source, "nv_rs_uvm_procfs_gpu"),
        AFTER_STRUCTS,
        function(source, "nv_rs_uvm_proc_reap_pending"),
        function(source, "nv_rs_uvm_proc_publish_due"),
        function(source, "nv_rs_uvm_proc_publish_deferred"),
        function(source, "nv_rs_uvm_proc_reap"),
        function(source, "nv_rs_uvm_proc_detach_gpu"),
        function(source, "nv_rs_uvm_proc_root_remove"),
        function(source, "nv_rs_uvm_proc_root_create"),
        function(source, "nv_rs_uvm_procfs_remove_gpu"),
        function(source, "nv_rs_uvm_proc_module_event"),
        function(source, "nv_rs_uvm_procfs_add_gpu"),
        function(source, "nv_rs_uvm_node_exit"),
        MODEL,
    )


def build_and_run(pieces, name):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{name}.c"
        binary = Path(tmp) / name
        src.write_text("\n".join(pieces))
        subprocess.run(
            [os.environ.get("CC", "cc"), "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-parameter", "-Wno-unused-function", src, "-o", binary],
            check=True,
        )
        subprocess.run([binary], check=True, timeout=10)


class DeferredRemoveTest(unittest.TestCase):
    def test_proc_remove_runs_without_driver_locks(self):
        source = SOURCE.read_text(encoding="utf-8")
        build_and_run(procfs_program(source) + (CHECKS,), "uvm-procfs-deferred-remove")

    def test_register_gpu_ioctl_does_not_wait_for_a_held_removal(self):
        source = SOURCE.read_text(encoding="utf-8")
        build_and_run(
            procfs_program(source) + (
                define(source, "NV_RS_UVM_MAP_EXTERNAL_ALLOCATION"),
                struct(source, "nv_rs_external_map_diagnostic"),
                define(source, "NV_RS_UVM_REGISTER_GPU"),
                define(source, "NV_RS_UVM_INITIALIZE"),
                define(source, "NV_RS_UVM_MM_INITIALIZE"),
                define(source, "NV_RS_UVM_EXPORT_DMABUF"),
                define(source, "NV_RS_UVM_MIGRATE"),
                define(source, "NV_RS_UVM_PAGEABLE_MIGRATE_CPU"),
                define(source, "NV_RS_UVM_PAGEABLE_MIGRATE_GPU"),
                "struct rw_semaphore { int unused; };",
                "struct list_head { struct list_head *next, *prev; };",
                "typedef struct { int unused; } spinlock_t;",
                "typedef struct { int unused; } wait_queue_head_t;",
                "static void spin_lock(spinlock_t *lock) { (void)lock; }",
                "static void spin_unlock(spinlock_t *lock) { (void)lock; }",
                struct(source, "nv_rs_uvm_handle"),
                IOCTL_FIXTURE,
                function(source, "nv_rs_uvm_cmd_needs_rm_lock"),
                function(source, "nv_rs_uvm_lock_ioctl_interruptible"),
                function(source, "nv_rs_uvm_ioctl"),
                IOCTL_CHECKS,
            ),
            "uvm-procfs-register-ioctl",
        )


if __name__ == "__main__":
    unittest.main()
