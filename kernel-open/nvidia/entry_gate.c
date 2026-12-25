// SPDX-License-Identifier: MIT
/* The gate described in entry_gate.h, built as the block layer freezes a request queue (blk_queue_enter,
 * blk_mq_freeze_queue): a percpu_ref counts the tasks inside; killing it stops new ones, and resurrecting it undoes
 * that at any time, which an rwsem's writer or synchronize_srcu() cannot. */
#ifndef NV_RS_GATE_HOST_FIXTURE
#include <linux/jiffies.h>
#include <linux/lockdep.h>
#include <linux/mutex.h>
#include <linux/percpu-refcount.h>
#include <linux/rcupdate.h>
#include <linux/sched/signal.h>
#include <linux/wait.h>
#endif
#include "entry_gate.h"

/* One slot per GPU (NV_RS_RMAPI_MAX_GPUS). */
#define NV_RS_GATE_CLOSERS 32

static struct percpu_ref nv_rs_gate_ref;
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_gate_open_wq);  /* entries wait for the gate */
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_gate_empty_wq); /* a closer waits for the tasks inside */
static bool nv_rs_gate_closed;
static DEFINE_MUTEX(nv_rs_gate_lock); /* the closers; held while one drains */
static const void *nv_rs_gate_closers[NV_RS_GATE_CLOSERS];
static unsigned int nv_rs_gate_closer_count;
static unsigned int nv_rs_gate_timeout_count;
#ifdef CONFIG_DEBUG_LOCK_ALLOC
/* Lets lockdep see the gate as a lock: a task that sleeps here holding a lock the closer takes is reported. */
static struct lock_class_key nv_rs_gate_key;
static struct lockdep_map nv_rs_gate_map = STATIC_LOCKDEP_MAP_INIT("nv_rs_entry_gate", &nv_rs_gate_key);
#endif

static void nv_rs_gate_empty(struct percpu_ref *ref)
{
    (void)ref;
    wake_up_all(&nv_rs_gate_empty_wq);
}

int nv_rs_gate_init(void)
{
    return percpu_ref_init(&nv_rs_gate_ref, nv_rs_gate_empty, PERCPU_REF_ALLOW_REINIT, GFP_KERNEL);
}

void nv_rs_gate_destroy(void)
{
    rcu_barrier(); /* a kill's switch to atomic mode uses the reference from an RCU callback */
    percpu_ref_exit(&nv_rs_gate_ref);
}

int nv_rs_gate_enter(void)
{
    might_sleep();
    while (!percpu_ref_tryget_live(&nv_rs_gate_ref)) {
        /* pairs with the release in nv_rs_gate_reopen(): once it reads false, the reference is live again */
        if (wait_event_interruptible(nv_rs_gate_open_wq, !smp_load_acquire(&nv_rs_gate_closed)))
            return -ERESTARTSYS;
    }
    rwsem_acquire_read(&nv_rs_gate_map, 0, 0, _RET_IP_);
    return 0;
}

int nv_rs_gate_try_enter(void)
{
    if (!percpu_ref_tryget_live(&nv_rs_gate_ref))
        return -EAGAIN;
    rwsem_acquire_read(&nv_rs_gate_map, 0, 1, _RET_IP_);
    return 0;
}

void nv_rs_gate_enter_release(void)
{
    might_sleep();
    while (!percpu_ref_tryget_live(&nv_rs_gate_ref))
        wait_event(nv_rs_gate_open_wq, !smp_load_acquire(&nv_rs_gate_closed));
    rwsem_acquire_read(&nv_rs_gate_map, 0, 0, _RET_IP_);
}

void nv_rs_gate_exit(void)
{
    rwsem_release(&nv_rs_gate_map, _RET_IP_);
    percpu_ref_put(&nv_rs_gate_ref);
}

static void nv_rs_gate_reopen(void)
{
    percpu_ref_resurrect(&nv_rs_gate_ref);
    smp_store_release(&nv_rs_gate_closed, false);
    wake_up_all(&nv_rs_gate_open_wq);
}

/* The slot of `closer`, else a free one (NULL when `closer` is NULL), else NV_RS_GATE_CLOSERS. */
static unsigned int nv_rs_gate_slot(const void *closer)
{
    unsigned int i;

    for (i = 0; i < NV_RS_GATE_CLOSERS && nv_rs_gate_closers[i] != closer; i++)
        ;
    return i;
}

int nv_rs_gate_close(const void *closer, unsigned int timeout_ms)
{
    /* from here, not from the lock: devices suspending in parallel wait for the same tasks, one after another */
    const unsigned long deadline = jiffies + msecs_to_jiffies(timeout_ms);
    unsigned long now;
    unsigned int slot;
    int result = 0;

    might_sleep();
    if (!closer)
        return -EINVAL;
    mutex_lock(&nv_rs_gate_lock);
    if (nv_rs_gate_slot(closer) < NV_RS_GATE_CLOSERS)
        goto out; /* this closer already holds it */
    slot = nv_rs_gate_slot(NULL);
    if (slot == NV_RS_GATE_CLOSERS) {
        result = -ENOSPC;
        goto out;
    }
    if (nv_rs_gate_closer_count == 0) {
        rwsem_acquire(&nv_rs_gate_map, 0, 0, _RET_IP_);
        WRITE_ONCE(nv_rs_gate_closed, true);
        percpu_ref_kill(&nv_rs_gate_ref);
        now = jiffies;
        if (!wait_event_timeout(nv_rs_gate_empty_wq, percpu_ref_is_zero(&nv_rs_gate_ref),
                                time_before(now, deadline) ? deadline - now : 0)) {
            nv_rs_gate_reopen();
            nv_rs_gate_timeout_count++;
            result = -EBUSY;
        }
        rwsem_release(&nv_rs_gate_map, _RET_IP_);
        if (result)
            goto out;
    }
    nv_rs_gate_closers[slot] = closer;
    nv_rs_gate_closer_count++;
out:
    mutex_unlock(&nv_rs_gate_lock);
    return result;
}

unsigned int nv_rs_gate_timeouts(void)
{
    unsigned int count;

    mutex_lock(&nv_rs_gate_lock);
    count = nv_rs_gate_timeout_count;
    mutex_unlock(&nv_rs_gate_lock);
    return count;
}

void nv_rs_gate_open(const void *closer)
{
    unsigned int slot;

    if (!closer)
        return;
    mutex_lock(&nv_rs_gate_lock);
    slot = nv_rs_gate_slot(closer);
    if (slot < NV_RS_GATE_CLOSERS) {
        nv_rs_gate_closers[slot] = NULL;
        if (--nv_rs_gate_closer_count == 0)
            nv_rs_gate_reopen();
    }
    mutex_unlock(&nv_rs_gate_lock);
}
