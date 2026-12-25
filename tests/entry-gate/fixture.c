// SPDX-License-Identifier: MIT
/* Host test of kernel-open/nvidia/entry_gate.c: the file as shipped, over a mutex/condvar percpu_ref and wait queue.
 * Threads enter, leave, close and open; the test checks who sleeps, who gets in and what a timeout leaves behind. */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define ERESTARTSYS 512
#define GFP_KERNEL 0
#define PERCPU_REF_ALLOW_REINIT 4
#define might_sleep() do { } while (0)
#define rcu_barrier() do { } while (0)
#define _RET_IP_ 0
#define rwsem_acquire_read(map, a, b, ip) do { } while (0)
#define rwsem_acquire(map, a, b, ip) do { } while (0)
#define rwsem_release(map, ip) do { } while (0)
#define WRITE_ONCE(x, v) __atomic_store_n(&(x), (v), __ATOMIC_SEQ_CST)
#define smp_load_acquire(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define smp_store_release(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define msecs_to_jiffies(ms) (ms)
#define jiffies ((unsigned long)(now_ms() + clock_skip))
#define time_before(a, b) ((long)((a) - (b)) < 0)

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

struct mutex { pthread_mutex_t m; };
#define DEFINE_MUTEX(name) struct mutex name = { PTHREAD_MUTEX_INITIALIZER }
static atomic_long clock_skip; /* ms by which a test moved the gate's clock forward */
static atomic_int lock_calls;
static void mutex_lock(struct mutex *m) { lock_calls++; pthread_mutex_lock(&m->m); }
static void mutex_unlock(struct mutex *m) { pthread_mutex_unlock(&m->m); }

/* one lock and condition for every queue; a wake-up is a broadcast, a signal is a flag of the sleeping thread */
static pthread_mutex_t world = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static int wakes; /* wake-ups so far, under `world` */
static int drains; /* closers that found a task inside and slept, so far, under `world` */
static _Thread_local int *my_sleep; /* `wakes` when this thread last found its gate closed and slept, under `world` */
static _Thread_local atomic_bool *my_signal;
typedef int wait_queue_head_t;
#define DECLARE_WAIT_QUEUE_HEAD(name) wait_queue_head_t name
static void wake_up_all(wait_queue_head_t *q)
{
    (void)q;
    pthread_mutex_lock(&world);
    wakes++;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&world);
}
static long now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000 + t.tv_nsec / 1000000; }
/* Sleeps until a wake-up; false after `ms`. The caller holds `world` since it checked its condition, and a wake-up
 * takes `world` after the change, so none is lost. */
static bool sleep_until_woken(long ms)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += ms / 1000;
    t.tv_nsec += ms % 1000 * 1000000;
    if (t.tv_nsec >= 1000000000) { t.tv_nsec -= 1000000000; t.tv_sec++; }
    return pthread_cond_timedwait(&changed, &world, &t) == 0;
}
/* no polling: a wake-up the gate forgets fails the test */
#define WOKEN() do { if (my_sleep) *my_sleep = wakes; CHECK(sleep_until_woken(10000)); } while (0)
#define wait_event(q, cond) do { (void)(q); pthread_mutex_lock(&world); \
    while (!(cond)) WOKEN(); \
    pthread_mutex_unlock(&world); } while (0)
#define wait_event_interruptible(q, cond) ({ \
    int r_ = 0; (void)(q); pthread_mutex_lock(&world); \
    while (!(cond)) { if (my_signal && *my_signal) { r_ = -ERESTARTSYS; break; } WOKEN(); } \
    pthread_mutex_unlock(&world); r_; })
#define wait_event_timeout(q, cond, ms) ({ \
    long end_ = now_ms() + (ms), left_; bool c_, slept_ = false; (void)(q); pthread_mutex_lock(&world); \
    while (!(c_ = (cond)) && (left_ = end_ - now_ms()) > 0) { \
        if (!slept_) { slept_ = true; drains++; } \
        sleep_until_woken(left_); \
    } \
    pthread_mutex_unlock(&world); c_ ? 1L : 0L; })

struct percpu_ref { pthread_mutex_t m; long count; bool dead, live; void (*release)(struct percpu_ref *); };
static int init_result;
static int percpu_ref_init(struct percpu_ref *r, void (*release)(struct percpu_ref *), unsigned flags, int gfp)
{
    (void)gfp;
    CHECK(flags == PERCPU_REF_ALLOW_REINIT);
    if (init_result)
        return init_result;
    pthread_mutex_init(&r->m, NULL);
    r->count = 1; r->dead = false; r->live = true; r->release = release;
    return 0;
}
static void percpu_ref_exit(struct percpu_ref *r) { CHECK(r->live && !r->dead && r->count == 1); r->live = false; }
static bool percpu_ref_tryget_live(struct percpu_ref *r)
{
    pthread_mutex_lock(&r->m);
    bool ok = !r->dead;
    if (ok) r->count++;
    pthread_mutex_unlock(&r->m);
    return ok;
}
static void percpu_ref_put(struct percpu_ref *r)
{
    pthread_mutex_lock(&r->m);
    CHECK(r->count > 0);
    bool zero = --r->count == 0;
    pthread_mutex_unlock(&r->m);
    if (zero) r->release(r);
}
static void percpu_ref_kill(struct percpu_ref *r)
{
    pthread_mutex_lock(&r->m); CHECK(!r->dead); r->dead = true; pthread_mutex_unlock(&r->m);
    percpu_ref_put(r);
}
static bool percpu_ref_is_zero(struct percpu_ref *r)
{
    pthread_mutex_lock(&r->m); bool z = r->count == 0; pthread_mutex_unlock(&r->m);
    return z;
}
static void percpu_ref_resurrect(struct percpu_ref *r)
{
    pthread_mutex_lock(&r->m); CHECK(r->dead); r->dead = false; r->count++; pthread_mutex_unlock(&r->m);
}

#define NV_RS_GATE_HOST_FIXTURE
#include "../../kernel-open/nvidia/entry_gate.c"

static int gpu_a, gpu_b;
static atomic_int inside, max_inside_closed;
static atomic_bool working; /* a closer works on the hardware alone */

struct entry { pthread_t t; int sleep; atomic_bool signal; bool release; atomic_int result; };
static void *one_entry(void *arg)
{
    struct entry *e = arg;
    int r = 0;
    my_signal = &e->signal;
    my_sleep = &e->sleep;
    if (e->release) nv_rs_gate_enter_release();
    else r = nv_rs_gate_enter();
    if (!r) nv_rs_gate_exit();
    e->result = r ? r : 1;
    return NULL;
}
static void start(struct entry *e, bool release)
{
    e->sleep = -1; e->signal = false; e->release = release; e->result = 0;
    CHECK(!pthread_create(&e->t, NULL, one_entry, e));
}
/* until the task has looked at the gate since the last wake-up and sleeps; one that got in never does, and this fails */
static void until_asleep(struct entry *e)
{
    for (long end = now_ms() + 5000;; usleep(500)) {
        pthread_mutex_lock(&world);
        bool sleeping = e->sleep == wakes;
        pthread_mutex_unlock(&world);
        if (sleeping) return;
        CHECK(now_ms() < end);
    }
}

/* until `count` closers have slept in their drain; one that does not wait for the task inside never does */
static void until_drains(int count)
{
    for (long end = now_ms() + 5000;; usleep(500)) {
        pthread_mutex_lock(&world);
        bool reached = drains >= count;
        pthread_mutex_unlock(&world);
        if (reached) return;
        CHECK(now_ms() < end);
    }
}

static void test_basic(void)
{
    CHECK(nv_rs_gate_enter() == 0);
    CHECK(nv_rs_gate_close(&gpu_a, 30) == -EBUSY); /* somebody is inside: the gate is as before */
    CHECK(nv_rs_gate_enter() == 0);
    nv_rs_gate_exit();
    nv_rs_gate_exit();
    CHECK(nv_rs_gate_try_enter() == 0);
    nv_rs_gate_exit();
    CHECK(nv_rs_gate_close(&gpu_a, 1000) == 0);
    CHECK(nv_rs_gate_try_enter() == -EAGAIN); /* closed: it does not sleep */
    nv_rs_gate_open(&gpu_a);
    CHECK(nv_rs_gate_close(NULL, 30) == -EINVAL);
    nv_rs_gate_open(NULL);
    nv_rs_gate_open(&gpu_a); /* holds nothing after the failed close */
    CHECK(nv_rs_gate_enter() == 0);
    nv_rs_gate_exit();
}
static void test_sleepers(void)
{
    struct entry call, killed, release;
    CHECK(nv_rs_gate_close(&gpu_a, 1000) == 0);
    start(&call, false); start(&killed, false); start(&release, true);
    until_asleep(&call); until_asleep(&killed); until_asleep(&release);
    killed.signal = release.signal = true;
    wake_up_all(NULL); /* a signal wakes its task */
    pthread_join(killed.t, NULL);
    CHECK(killed.result == -ERESTARTSYS);
    until_asleep(&call); until_asleep(&release); /* a release does not look at signals */
    CHECK(call.result == 0 && release.result == 0);
    nv_rs_gate_open(&gpu_a);
    pthread_join(call.t, NULL); pthread_join(release.t, NULL);
    CHECK(call.result == 1 && release.result == 1);
}
static void test_closers(void)
{
    struct entry e;
    CHECK(nv_rs_gate_close(&gpu_a, 1000) == 0);
    CHECK(nv_rs_gate_close(&gpu_a, 1000) == 0); /* counts once */
    CHECK(nv_rs_gate_close(&gpu_b, 1000) == 0);
    start(&e, false);
    until_asleep(&e);
    nv_rs_gate_open(&gpu_a);
    nv_rs_gate_open(&gpu_a);
    wake_up_all(NULL);
    until_asleep(&e); /* b still holds it */
    CHECK(e.result == 0);
    nv_rs_gate_open(&gpu_b);
    pthread_join(e.t, NULL);
    CHECK(e.result == 1);

    char many[NV_RS_GATE_CLOSERS + 1];
    for (int i = 0; i < NV_RS_GATE_CLOSERS; i++) CHECK(nv_rs_gate_close(&many[i], 1000) == 0);
    CHECK(nv_rs_gate_close(&many[NV_RS_GATE_CLOSERS], 1000) == -ENOSPC);
    for (int i = 0; i <= NV_RS_GATE_CLOSERS; i++) nv_rs_gate_open(&many[i]);
    CHECK(nv_rs_gate_enter() == 0);
    nv_rs_gate_exit();
}
static atomic_bool patient_done;
static void *patient_close(void *closer)
{
    int result = nv_rs_gate_close(closer, 5000);
    patient_done = true;
    return (void *)(long)result;
}
static void *one_close(void *closer) { return (void *)(long)nv_rs_gate_close(closer, 400); }
/* A closer that comes while another one drains gets the gate after that one gave up and the task inside left; it can
 * tell from the count. */
static void test_late_closer(void)
{
    pthread_t first, t;
    void *result;
    unsigned before = nv_rs_gate_timeouts();
    int slept = drains; /* no closer runs */
    CHECK(nv_rs_gate_enter() == 0);
    CHECK(!pthread_create(&first, NULL, one_close, &gpu_a));
    until_drains(slept + 1);
    CHECK(!pthread_create(&t, NULL, patient_close, &gpu_b));
    CHECK(!pthread_join(first, &result) && (long)result == -EBUSY);
    until_drains(slept + 2);
    CHECK(!patient_done); /* it waits for the task inside */
    nv_rs_gate_exit();
    CHECK(!pthread_join(t, &result) && (long)result == 0 && nv_rs_gate_timeouts() == before + 1);
    nv_rs_gate_open(&gpu_b);
    CHECK(nv_rs_gate_close(&gpu_a, 1000) == 0 && nv_rs_gate_timeouts() == before + 1);
    nv_rs_gate_open(&gpu_a);
}
/* Two closers at once with somebody inside: a closer's timeout runs from its call on, also while it waits for the
 * gate's lock. Both reach the lock, their timeouts pass, and then neither may wait for the task inside. */
static void test_shared_timeout(void)
{
    pthread_t t[2];
    void *result;
    CHECK(nv_rs_gate_enter() == 0);
    mutex_lock(&nv_rs_gate_lock);
    int calls = lock_calls, slept = drains; /* no closer runs */
    CHECK(!pthread_create(&t[0], NULL, one_close, &gpu_a) && !pthread_create(&t[1], NULL, one_close, &gpu_b));
    for (long end = now_ms() + 5000; lock_calls < calls + 2; usleep(500)) CHECK(now_ms() < end);
    clock_skip += 400;
    mutex_unlock(&nv_rs_gate_lock);
    for (int i = 0; i < 2; i++) CHECK(!pthread_join(t[i], &result) && (long)result == -EBUSY);
    CHECK(drains == slept);
    nv_rs_gate_exit();
    CHECK(nv_rs_gate_enter() == 0);
    nv_rs_gate_exit();
}
static atomic_bool stop;
static atomic_long entered;
static void *hammer(void *arg)
{
    unsigned seed = (unsigned)(size_t)arg;
    while (!stop) {
        if (rand_r(&seed) & 1) nv_rs_gate_enter_release();
        else CHECK(nv_rs_gate_enter() == 0);
        inside++;
        if (working) max_inside_closed++;
        if (!(rand_r(&seed) % 64)) usleep(200);
        if (working) max_inside_closed++;
        inside--;
        nv_rs_gate_exit();
        entered++;
    }
    return NULL;
}
static void test_stress(void)
{
    pthread_t t[8];
    int closes = 0, busy = 0;
    for (size_t i = 0; i < 8; i++) CHECK(!pthread_create(&t[i], NULL, hammer, (void *)(i + 1)));
    for (long end = now_ms() + 1500; now_ms() < end;) {
        int r = nv_rs_gate_close(&gpu_a, closes % 7 ? 1000 : 0);
        CHECK(r == 0 || r == -EBUSY);
        if (r) { busy++; closes++; continue; }
        working = true;
        CHECK(inside == 0);
        usleep(100);
        CHECK(inside == 0);
        working = false;
        long before = entered;
        nv_rs_gate_open(&gpu_a);
        /* mostly close again at once, but now and then somebody must get in first (or alarm() ends the test);
         * each of the 8 threads may still have to count an entry from before the close */
        if (++closes % 4 == 0) while (entered <= before + 8) usleep(50);
    }
    stop = true;
    for (int i = 0; i < 8; i++) pthread_join(t[i], NULL);
    CHECK(max_inside_closed == 0 && closes - busy > 20);
    printf("stress: %d closes (%d timed out), %ld entries\n", closes, busy, (long)entered);
}
int main(void)
{
    alarm(60);
    init_result = -ENOMEM;
    CHECK(nv_rs_gate_init() == -ENOMEM);
    init_result = 0;
    CHECK(nv_rs_gate_init() == 0);
    test_basic();
    test_sleepers();
    test_closers();
    test_shared_timeout();
    test_late_closer();
    test_stress();
    nv_rs_gate_destroy();
    puts("entry_gate.c host fixture: PASS");
    return 0;
}
