"""Offline host-compiled tests for RM-backed 0x00da semsurf waiters and signaling."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests/vm") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe  # noqa: E402

MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^;]*?\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is None:
        raise AssertionError(f"function not found: {signature_prefix}")
    return match.group(0)


class ModesetSemSurfRmTests(unittest.TestCase):
    def test_rm_backed_and_local_semsurf_lifecycle(self) -> None:
        source = MODESET_C.read_text(encoding="utf-8")
        fns = "\n\n".join(
            extract_function(source, sig)
            for sig in (
                "static void kms_semsurf_waiter_put(",
                "static void kms_semsurf_rm_callback_ex(",
                "static void kms_semsurf_destroy(",
                "static int kms_semsurf_read(",
                "static void kms_semsurf_link_local(",
                "static void kms_semsurf_unlink_local(",
                "static void kms_semsurf_publish_unlock(",
                "static int kms_semsurf_signal(",
                "static int kms_semsurf_arm(",
                "int nv_rs_kms_semsurf_advance(",
                "static int kms_semsurf_register_waiter(",
                "static bool kms_semsurf_cancel_waiter(",
                "bool nv_rs_kms_semsurf_cancel_advances(",
            )
        )

        harness = (
            r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef void (*nv_rs_kms_semsurf_cb_t)(void *ctx);

#define GFP_KERNEL 0
#define NV_KMS_H_DEVICE    0x00080001U
#define NV_KMS_H_SUBDEVICE 0x00080002U
#define NV_SEMSURF_CMD_REGISTER_WAITER   0x00da0003U
#define NV_SEMSURF_CMD_SET_VALUE         0x00da0004U
#define NV_SEMSURF_CMD_UNREGISTER_WAITER 0x00da0005U
#define NV_ERR_NO_MEMORY 0x51U
#define NV_ERR_BUSY_RETRY                0x00000003U
#define NV_RM_STATUS_ALREADY_SIGNALLED   0x0000007bU

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->next = h; n->prev = h->prev; h->prev->next = n; h->prev = n;
}
static inline void list_del_init(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static inline void list_splice_init(struct list_head *l, struct list_head *h) {
    if (l->next == l) return;
    l->next->prev = h; l->prev->next = h->next;
    h->next->prev = l->prev; h->next = l->next;
    INIT_LIST_HEAD(l);
}
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
static unsigned visits;
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, typeof(*pos), member), \
         n = container_of(pos->member.next, typeof(*pos), member); \
         &pos->member != (head) && (++visits, 1); \
         pos = n, n = container_of(n->member.next, typeof(*n), member))

typedef int spinlock_t;
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)
typedef struct { int v; } refcount_t;
static inline void refcount_set(refcount_t *r, int v) { r->v = v; }
static inline void refcount_inc(refcount_t *r) { r->v++; }
static inline bool refcount_dec_and_test(refcount_t *r) { assert(r->v > 0); return --r->v == 0; }
typedef struct { long v; } atomic_long_t;
#define ATOMIC_LONG_INIT(x) { (x) }
static inline long atomic_long_inc_return(atomic_long_t *a) { return ++a->v; }
static int live_allocs;
static void *kzalloc(size_t sz, int gfp) { (void)gfp; live_allocs++; return calloc(1, sz); }
static void kfree(void *p) { if (p) { live_allocs--; free(p); } }
static void kvfree(void *p) { free(p); }
typedef int32_t s32;
enum { NV_RS_SEMSURF_WAITER_REGISTER, NV_RS_SEMSURF_WAITER_FIRE, NV_RS_SEMSURF_SET_VALUE };
static void nv_rs_trace_semsurf(u32 kind, u64 obj, u64 index, u64 a, u64 b, s32 status)
{ (void)kind; (void)obj; (void)index; (void)a; (void)b; (void)status; }

struct nv_rs_kms_device { int dummy; };
struct nv_rs_rm_kernel_cb_ex {
    void (*func)(void *arg, void *data, u32 h_event, u32 data_val, u32 status);
    void *arg;
};
struct nv_rs_kms_semsurf_waiter {
    struct list_head link;
    struct nv_rs_kms_semsurf *ss;
    struct nv_rs_rm_kernel_cb_ex kcb;
    refcount_t refs;
    unsigned long id;
    u64 index;
    u64 wait_value;
    u64 post;
    nv_rs_kms_semsurf_cb_t cb;
    void *ctx;
    bool armed;
    bool rm_backed;
};
static atomic_long_t nv_rs_kms_waiter_id_gen = ATOMIC_LONG_INIT(0);
struct nv_rs_kms_semsurf {
    spinlock_t lock;
    u64 *values;
    u64 count;
    u32 rm_client;
    u32 rm_semsurf_handle;
    u32 rm_sem_mem_handle;
    u32 rm_max_mem_handle;
    struct list_head waiters;
    struct nv_rs_kms_semsurf_waiter *last_advance;
};

static u32 next_ctrl_rc;
static unsigned claimed_writes, retry_sleeps;
static void usleep_range(unsigned lo, unsigned hi) { assert(lo && hi >= lo); retry_sleeps++; }
static int next_read_rc;
static u64 rm_slots[8];
static u32 last_ctrl_cmd, last_ctrl_size;
static u64 last_ctrl_words[4];
static u32 free_order[8];
static int free_count;

static u32 kms_rm_control(u32 h_client, u32 h_object, u32 cmd, void *params, u32 size)
{
    assert(h_client == 0xc1d00001U && h_object == 0x000b0001U);
    last_ctrl_cmd = cmd;
    last_ctrl_size = size;
    memset(last_ctrl_words, 0, sizeof(last_ctrl_words));
    memcpy(last_ctrl_words, params, size <= sizeof(last_ctrl_words) ? size : sizeof(last_ctrl_words));
    if (cmd == NV_SEMSURF_CMD_SET_VALUE && next_ctrl_rc == 0U && last_ctrl_words[0] < 8ULL)
        rm_slots[last_ctrl_words[0]] = last_ctrl_words[1];
    if (cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER && claimed_writes) {
        claimed_writes--;
        return NV_ERR_BUSY_RETRY;
    }
    return next_ctrl_rc;
}

static int nv_rs_modeset_read_semsurf(u32 h_client, u32 h_semsurf, u64 index, u64 *out_value)
{
    assert(h_client == 0xc1d00001U && h_semsurf == 0x000b0001U);
    if (next_read_rc != 0)
        return next_read_rc;
    if (index >= 8ULL)
        return -EINVAL;
    *out_value = rm_slots[index];
    return 0;
}

static void kms_rm_free(u32 h_client, u32 h_parent, u32 h_obj)
{
    (void)h_client; (void)h_parent;
    free_order[free_count++] = h_obj;
}

"""
            + fns
            + r"""

static int cb_fired;
static void *cb_ctx_seen;
static void test_cb(void *ctx) { cb_fired++; cb_ctx_seen = ctx; }

int main(void)
{
    struct nv_rs_kms_device dev = { 0 };
    struct nv_rs_kms_semsurf *ss = kzalloc(sizeof(*ss), GFP_KERNEL);
    ss->values = calloc(4, sizeof(u64));
    ss->count = 4;
    ss->rm_client = 0xc1d00001U;
    ss->rm_semsurf_handle = 0x000b0001U;
    ss->rm_sem_mem_handle = 0x000b0002U;
    ss->rm_max_mem_handle = 0x000b0003U;
    INIT_LIST_HEAD(&ss->waiters);

    /* 1. REGISTER_WAITER -> NV_OK (0) then simulated GPU IRQ fires kcb.func. */
    struct nv_rs_kms_semsurf_waiter *w = NULL;
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 2, 42, test_cb, (void *)0x1234, &w) == 0);
    assert(w != NULL);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER && last_ctrl_size == 32U);
    assert(last_ctrl_words[0] == 2ULL && last_ctrl_words[1] == 42ULL && last_ctrl_words[2] == 0ULL);
    struct nv_rs_rm_kernel_cb_ex *kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    assert(kcb && kcb->func == kms_semsurf_rm_callback_ex);
    kcb->func(kcb->arg, NULL, 0, 0, 0);
    assert(cb_fired == 1 && cb_ctx_seen == (void *)0x1234);

    /* 2. REGISTER_WAITER -> NV_ERR_ALREADY_SIGNALLED (0x7b) returns 1 and frees waiter. */
    w = (void *)0xdead;
    next_ctrl_rc = NV_RM_STATUS_ALREADY_SIGNALLED;
    assert(kms_semsurf_register_waiter(ss, 2, 42, test_cb, NULL, &w) == 1);
    assert(w == NULL);

    /* 3. REGISTER_WAITER -> NV_OK, then CANCEL succeeds via 0x00da0005. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 3, 99, test_cb, (void *)0x5678, &w) == 0);
    assert(kms_semsurf_cancel_waiter(ss, w) == true);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER && last_ctrl_size == 24U);
    assert(last_ctrl_words[0] == 3ULL && last_ctrl_words[1] == 99ULL);

    /* 4. CANCEL racing with in-flight callback (0x00da0005 returns 0x57): returns false,
     *    waiter stays alive until callback executes without UAF. */
    next_ctrl_rc = 0U;
    assert(kms_semsurf_register_waiter(ss, 1, 7, test_cb, (void *)0x9999, &w) == 0);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    next_ctrl_rc = 0x57U;
    assert(kms_semsurf_cancel_waiter(ss, w) == false);
    kcb->func(kcb->arg, NULL, 0, 0, 0);
    assert(cb_fired == 2 && cb_ctx_seen == (void *)0x9999);

    /* 5. SET_VALUE (0x00da0004) forwards to RM, kms_semsurf_read reads RM backing,
     *    and BUSY_RETRY maps to -EAGAIN. */
    next_ctrl_rc = 0U;
    next_read_rc = 0;
    assert(kms_semsurf_signal(ss, 2, 100) == 0);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_SET_VALUE && last_ctrl_size == 16U);
    assert(last_ctrl_words[0] == 2ULL && last_ctrl_words[1] == 100ULL);
    u64 v = 1;
    assert(kms_semsurf_read(ss, 2, &v) == 0 && v == 100ULL);
    assert(kms_semsurf_read(ss, 0, &v) == 0 && v == 0ULL);
    /* RM-backed read consults RM even past local ss->count (ss->count == 4). */
    rm_slots[6] = 777ULL;
    assert(kms_semsurf_read(ss, 6, &v) == 0 && v == 777ULL);
    /* A failed RM read reports its errno, not a zero value. */
    next_read_rc = -EAGAIN;
    assert(kms_semsurf_read(ss, 2, &v) == -EAGAIN);
    /* Busy RM locks: the diagnostic read does not wait. */
    next_read_rc = -EBUSY;
    assert(kms_semsurf_read(ss, 2, &v) == -EBUSY);
    next_read_rc = 0;
    next_ctrl_rc = NV_ERR_BUSY_RETRY;
    assert(kms_semsurf_signal(ss, 2, 101) == -EAGAIN);

    /* Imported waits must register the pair, even if the input fence is ready. */
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == -EAGAIN);
    next_ctrl_rc = 0U;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_REGISTER_WAITER && last_ctrl_size == 32U);
    assert(last_ctrl_words[0] == 2 && last_ctrl_words[1] == 101);
    assert(last_ctrl_words[2] == 102 && last_ctrl_words[3] != 0);
    u64 cookie = last_ctrl_words[3];
    next_ctrl_rc = 0x51;
    assert(!nv_rs_kms_semsurf_cancel_advances(ss));
    claimed_writes = 2;
    next_ctrl_rc = 0;
    assert(nv_rs_kms_semsurf_cancel_advances(ss));
    assert(last_ctrl_cmd == NV_SEMSURF_CMD_UNREGISTER_WAITER);
    assert(last_ctrl_words[0] == 2 && last_ctrl_words[1] == 101);
    assert(last_ctrl_words[2] == cookie);
    assert(!claimed_writes && retry_sleeps == 2);

    /* A completed write may still have a callback in flight. */
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    kcb = (struct nv_rs_rm_kernel_cb_ex *)(uintptr_t)last_ctrl_words[3];
    claimed_writes = 1;
    next_ctrl_rc = 0x57U;
    assert(nv_rs_kms_semsurf_cancel_advances(ss));
    assert(!claimed_writes && retry_sleeps == 3);
    kcb->func(kcb->arg, NULL, 0, 0, 0);
    assert(ss->waiters.next == &ss->waiters);
    next_ctrl_rc = NV_ERR_NO_MEMORY;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == -ENOMEM);
    next_ctrl_rc = NV_RM_STATUS_ALREADY_SIGNALLED;
    assert(nv_rs_kms_semsurf_advance(ss, 2, 101, 102) == 0);
    next_ctrl_rc = 0;
    assert(rm_slots[2] == 100);
    assert(nv_rs_kms_semsurf_advance(ss, 2, 102, 102) == -EINVAL);
    assert(nv_rs_kms_semsurf_advance(ss, 2, 103, 102) == -EINVAL);

    /* 5b. Non-RM local surface continues to use ss->values directly. */
    struct nv_rs_kms_semsurf *local = kzalloc(sizeof(*local), GFP_KERNEL);
    local->values = calloc(2, sizeof(u64));
    local->count = 2;
    INIT_LIST_HEAD(&local->waiters);
    assert(kms_semsurf_signal(local, 1, 55) == 0);
    assert(kms_semsurf_read(local, 1, &v) == 0 && v == 55ULL);
    assert(kms_semsurf_read(local, 2, &v) == -EINVAL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 56, 57) == 0);
    assert(kms_semsurf_read(local, 1, &v) == 0 && v == 55ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 55, 56) == 0);
    assert(kms_semsurf_read(local, 1, &v) == 0 && v == 57ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 58, 59) == 0);
    assert(nv_rs_kms_semsurf_cancel_advances(local));
    assert(kms_semsurf_signal(local, 1, 58) == 0);
    assert(kms_semsurf_read(local, 1, &v) == 0 && v == 58ULL);
    assert(nv_rs_kms_semsurf_advance(local, 1, 55, 57) == 0);
    assert(kms_semsurf_read(local, 1, &v) == 0 && v == 58ULL);
    visits = 0;
    for (u64 i = 20000; i; --i)
        assert(nv_rs_kms_semsurf_advance(local, 0, i, i + 1) == 0);
    assert(visits <= 20000);
    visits = 0;
    assert(nv_rs_kms_semsurf_advance(local, 0, 0, 1) == 0);
    assert(visits == 40000); /* once to publish and once to release */
    assert(kms_semsurf_read(local, 0, &v) == 0 && v == 20001);
    assert(!local->last_advance);
    visits = 0;
    for (u64 i = 20002; i <= 40001; ++i)
        assert(nv_rs_kms_semsurf_advance(local, 0, i, i + 1) == 0);
    assert(visits == 0);
    assert(kms_semsurf_signal(local, 0, 20002) == 0);
    assert(kms_semsurf_read(local, 0, &v) == 0 && v == 40002 && !local->last_advance);
    assert(nv_rs_kms_semsurf_advance(local, 0, 40003, 40004) == 0);
    assert(nv_rs_kms_semsurf_advance(local, 1, 60, 61) == 0);
    assert(kms_semsurf_signal(local, 0, 40003) == 0);
    assert(local->last_advance && local->last_advance->index == 1);
    assert(nv_rs_kms_semsurf_cancel_advances(local) && !local->last_advance);
    kms_semsurf_destroy(&dev, local);

    /* 6. Destroy frees rm_semsurf_handle FIRST before memory handles and leaks 0 allocations. */
    kms_semsurf_destroy(&dev, ss);
    assert(free_count == 3);
    assert(free_order[0] == 0x000b0001U);
    assert(live_allocs == 0);
    return 0;
}
"""
        )

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_semsurf_rm"
            subprocess.run(
                [*cc_cmd(), "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input=harness,
                text=True,
                check=True,
            )
            run_probe(exe, "modeset_semsurf_rm", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
