#!/usr/bin/env python3
"""Compiled-C test of the sequence numbers of nvidia_rs_drm.c's fences.

The kernel merges the fences of one context into the latest one (dma_fence_dedup_array(), __dma_fence_is_later()). Both
constructors are taken from the driver source, and the fence that is left has to be the one with the highest semaphore
value, whatever the order of creation: with dma_fence_init64() and with dma_fence_ops::use_64bit_seqno (before 6.17).
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drm_master_lifecycle import DRM_SOURCE, cc_cmd, extract_function, run_probe  # noqa: E402

STUBS = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef struct { int v; } spinlock_t;
typedef struct { int v; } atomic_t;
struct list_head { int unused; };
struct work_struct { int unused; };
struct delayed_work { struct work_struct work; };
struct dma_fence_ops;
struct dma_fence { int refs; bool signaled, seqno64; u64 context, seqno; };
struct dma_fence_ops {
	const char *(*get_driver_name)(struct dma_fence *fence);
	const char *(*get_timeline_name)(struct dma_fence *fence);
	void (*release)(struct dma_fence *fence);
#ifndef NV_RS_HAVE_DMA_FENCE_INIT64
	bool use_64bit_seqno;
#endif
};
struct drm_gem_object { int refs; };
struct nv_rs_kms_semsurf { int unused; };
struct nv_rs_kms_semsurf_waiter { int unused; };
struct nv_rs_kms_memory { void *kmap_addr; bool is_vidmem; };
enum { NV_RS_GEM_FENCE_CTX = 1, NV_RS_GEM_PRIME_FENCE_CTX };
struct nv_rs_gem_object {
	struct drm_gem_object base;
	int kind;
	struct nv_rs_kms_memory *kms_mem;
	struct nv_rs_kms_semsurf *semsurf;
	u64 fence_ctx_id, fence_sem_index, fence_ctx_gen;
	atomic_t fence_signal_err;
	bool fence_ctx_closing;
};

#define THIS_MODULE NULL
#define GFP_KERNEL 0
#define ERR_PTR(e) ((void *)(intptr_t)(e))
#define READ_ONCE(x) (x)
#define jiffies 0UL
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
#define try_module_get(m) ((void)(m), true)
#define module_put(m) ((void)(m))
#define kzalloc(size, gfp) calloc(1, size)
#define spin_lock_init(l) ((l)->v = 0)
#define spin_lock_irqsave(l, f) ((l)->v++, (f) = 0)
#define spin_unlock_irqrestore(l, f) ((l)->v--, (void)(f))
#define INIT_LIST_HEAD(l) ((l)->unused = 0)
#define INIT_WORK(w, fn) ((w)->unused = 0, (void)(fn))
#define INIT_DELAYED_WORK(w, fn) INIT_WORK(&(w)->work, fn)
#define atomic_read(a) ((a)->v)
#define atomic_xchg(a, n) ((a)->v = (n))
#define list_add_tail(n, l) ((void)(n), (void)(l))
#define queue_delayed_work(wq, w, d) ((void)(wq), (void)(w), (void)(d), true)
#define schedule_delayed_work(w, d) queue_delayed_work(NULL, w, d)
#define cancel_delayed_work_sync(w) ((void)(w), true)

static void drm_gem_object_get(struct drm_gem_object *o) { o->refs++; }
static void dma_fence_get(struct dma_fence *f) { f->refs++; }
static void dma_fence_put(struct dma_fence *f) { f->refs--; }
static void dma_fence_signal(struct dma_fence *f) { f->signaled = true; }
/* Only the function of the kernel that is built for exists. */
#ifdef NV_RS_HAVE_DMA_FENCE_INIT64
static void dma_fence_init64(struct dma_fence *f, const struct dma_fence_ops *ops, spinlock_t *lock, u64 context,
			     u64 seqno)
{
	(void)ops;
	(void)lock;
	*f = (struct dma_fence){ .refs = 1, .seqno64 = true, .context = context, .seqno = seqno };
}
#else
static void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops, spinlock_t *lock, u64 context,
			   u64 seqno)
{
	(void)lock;
	*f = (struct dma_fence){ .refs = 1, .seqno64 = ops->use_64bit_seqno, .context = context, .seqno = seqno };
}
#endif

static const char *nv_rs_fence_driver_name(struct dma_fence *f) { (void)f; return ""; }
static const char *nv_rs_fence_timeline_name(struct dma_fence *f) { (void)f; return ""; }
static void nv_rs_fence_release(struct dma_fence *f) { (void)f; }
static void nv_rs_fence_release_work(struct work_struct *w) { (void)w; }
static void nv_rs_semsurf_timeout_work(struct work_struct *w) { (void)w; abort(); }
static void nv_rs_prime_poll_work(struct work_struct *w) { (void)w; }
static void nv_rs_semsurf_waiter_fired(void *ctx) { (void)ctx; }
static void *nv_rs_fence_wq = &nv_rs_fence_wq;
static spinlock_t nv_rs_active_fences_lock;
static struct list_head nv_rs_active_fences;

static int register_waiter(struct nv_rs_kms_semsurf *ss, u64 index, u64 value, void (*fn)(void *), void *ctx,
			   struct nv_rs_kms_semsurf_waiter **out)
{
	static struct nv_rs_kms_semsurf_waiter waiter;

	(void)ss; (void)index; (void)value; (void)fn; (void)ctx;
	*out = &waiter;
	return 0;
}
static bool cancel_waiter(struct nv_rs_kms_semsurf *ss, struct nv_rs_kms_semsurf_waiter *w)
{
	(void)ss; (void)w;
	return true;
}
static struct {
	__typeof__(&register_waiter) semsurf_register_waiter;
	__typeof__(&cancel_waiter) semsurf_cancel_waiter;
} nv_kms = { register_waiter, cancel_waiter };

enum nv_rs_prime_sem_read { NV_RS_PRIME_SEM_READ, NV_RS_PRIME_SEM_GONE };
static enum nv_rs_prime_sem_read nv_rs_prime_fence_read_sem(struct nv_rs_gem_object *c, u32 *out)
{
	(void)c;
	*out = 0;
	return NV_RS_PRIME_SEM_READ;
}

enum { NV_RS_SEMSURF_FENCE_CREATE };
static void nv_rs_trace_semsurf(u32 kind, u64 obj, u64 index, u64 a, u64 b, int status)
{
	(void)kind; (void)obj; (void)index; (void)a; (void)b; (void)status;
}
struct nv_rs_semsurf_fence;
static void nv_rs_semsurf_force_complete(struct nv_rs_semsurf_fence *nf, bool expired)
{
	(void)nf; (void)expired;
	abort(); /* no waiter registration fails here */
}
"""

MAIN = r"""
/* __dma_fence_is_later() */
static bool is_later(const struct dma_fence *a, const struct dma_fence *b)
{
	assert(a->context == b->context && a->seqno64 == b->seqno64);
	return a->seqno64 ? a->seqno > b->seqno : (int32_t)((u32)a->seqno - (u32)b->seqno) > 0;
}

int main(void)
{
	static struct nv_rs_kms_semsurf ss;
	static struct nv_rs_kms_memory mem = { &mem, false };
	static struct nv_rs_gem_object sem = { .kind = NV_RS_GEM_FENCE_CTX, .semsurf = &ss, .fence_ctx_id = 7 };
	static struct nv_rs_gem_object prime = { .kind = NV_RS_GEM_PRIME_FENCE_CTX, .kms_mem = &mem, .fence_ctx_id = 8 };
	/* high value first; the last two differ in the upper half or by more than half of the lower one */
	static const u64 values[][2] = { { 10, 5 }, { 0x100000001ULL, 0xfffffff0ULL }, { 0xf0000000ULL, 1 } };

	for (int i = 0; i < 3; i++) {
		struct dma_fence *high = nv_rs_create_semsurf_fence(&sem, values[i][0], 0);
		struct dma_fence *low = nv_rs_create_semsurf_fence(&sem, values[i][1], 0);

		assert(!high->signaled && !low->signaled && high->context == 7);
		assert(is_later(high, low) && !is_later(low, high));
		if (values[i][0] > UINT32_MAX)
			continue;
		low = nv_rs_create_prime_fence(&prime, (u32)values[i][1]);
		high = nv_rs_create_prime_fence(&prime, (u32)values[i][0]);
		assert(!high->signaled && !low->signaled && high->context == 8);
		assert(is_later(high, low) && !is_later(low, high));
		high = nv_rs_create_prime_fence(&prime, (u32)values[i][0]);
		low = nv_rs_create_prime_fence(&prime, (u32)values[i][1]);
		assert(is_later(high, low) && !is_later(low, high));
	}
	return 0;
}
"""


class DrmFenceSeqnoTest(unittest.TestCase):
    def test_the_latest_fence_waits_for_the_highest_value(self) -> None:
        source = DRM_SOURCE.read_text(encoding="utf-8")
        parts = [
            re.search(r"^struct nv_rs_semsurf_fence \{.*?^\};", source, re.M | re.S)[0],
            re.search(r"^#define NV_RS_SEMSURF_FENCE_MAX_TIMEOUT_MS .*$", source, re.M)[0],
            re.search(r"^static const struct dma_fence_ops nv_rs_semsurf_fence_ops = \{.*?^\};", source, re.M | re.S)[0],
            extract_function(source, "static void nv_rs_semsurf_fence_init("),
            extract_function(source, "static struct dma_fence *nv_rs_create_prime_fence("),
            extract_function(source, "static struct dma_fence *nv_rs_create_semsurf_fence("),
        ]
        code = STUBS + "\n".join(parts) + MAIN
        for define in ([], ["-DNV_RS_HAVE_DMA_FENCE_INIT64"]):
            with self.subTest(define=define), tempfile.TemporaryDirectory() as tmp:
                src, binary = Path(tmp) / "test.c", Path(tmp) / "fence_seqno"
                src.write_text(code, encoding="utf-8")
                build = [*cc_cmd(), "-std=gnu11", "-Wall", "-Wextra", "-Werror", *define]
                subprocess.run([*build, str(src), "-o", str(binary)], check=True, timeout=60)
                run_probe(binary, f"drm_fence_seqno ({' '.join(define) or 'default'})", timeout=60)


if __name__ == "__main__":
    unittest.main()
