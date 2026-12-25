#!/usr/bin/env python3
"""Offline regression test for 0x0040 NVOS02 flags and dynamic BAR1 rollback ordering in nvidia_rs_modeset.c."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import available_cc_cmds
else:
    from cc_helper import available_cc_cmds

REPO_ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = REPO_ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


class TestModeset0x40Nvos02Flags(unittest.TestCase):
    def test_modeset_0x0040_nvos02_flags_and_dyn_bar1_lifecycle(self) -> None:
        """kms_alloc_memory must ask the CLASS_VIDEO constructor for contiguous VIDMEM
        in `attr` so 0x0040 + nv_rs_modeset_bar1_map handles >= 1080p dumb FBs on
        non-ReBAR hybrid dynamic BAR1, preserves static 1:1 BAR1 on ReBAR GPUs, enforces
        #1272 bar1_unmap-before-RM_FREE ordering on all rollback and free paths, skips freeing
        h_mem while an unconfirmed h_ctx still references it, defensively unmaps zero-phys
        cookies, and leaks zero handles, slots, or BAR1 cookies."""
        source = MODESET_SOURCE.read_text(encoding="utf-8")
        alloc_fn = extract_function(
            source, "static struct nv_rs_kms_memory *kms_alloc_memory("
        )
        self.assertNotIn("0x00008000U", alloc_fn)
        self.assertIn("u32 alloc_flags = 0U;", alloc_fn)

        # Verify #1272 ordering in the !ctx_ok rollback path: bar1_unmap before RM_FREE.
        rollback_block = alloc_fn[
            alloc_fn.index("if (!ctx_ok && dev->caps.window_channel_class < 0xc97eU)") : alloc_fn.index(
                "mutex_lock(&nv_rs_kms_lock);"
            )
        ]
        self.assertLess(
            rollback_block.index("nv_rs_modeset_bar1_unmap("),
            rollback_block.index("kms_rm_free_confirmed("),
        )

        funcs = "\n".join(
            [
                extract_function(source, "static bool kms_rm_free_done("),
                extract_function(source, "static bool kms_rm_free_confirmed("),
                extract_function(source, "static void kms_rm_free("),
                extract_function(source, "static void kms_init_mem_entry_sync("),
                extract_function(source, "static void kms_destroy_mem_entry_sync("),
                extract_function(source, "static bool kms_release_entry_rm_handles("),
                extract_function(source, "static void kms_retain_mem_entry("),
                extract_function(source, "static void kms_release_retained_mem_list("),
                extract_function(source, "static void kms_free_memory_entry("),
                extract_function(source, "static bool kms_bind_fb_ctxdma("),
                extract_function(source, "static struct nv_rs_kms_memory *kms_alloc_memory("),
                extract_function(source, "static void kms_free_memory("),
            ]
        )

        harness = (
            r"""
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t atomic64_t;
#define __iomem
#define __force
#define GFP_KERNEL 0
#define __GFP_ZERO 0
#define __GFP_NOWARN 0
#define MAX_ORDER 10U
#define NV_RS_KMS_ALLOC_FORCE_SYSMEM (1U << 31)
#define PAGE_SHIFT 12
#define PAGE_SIZE 4096ULL
#define PAGE_ALIGN(x) (((x) + PAGE_SIZE - 1ULL) & ~(PAGE_SIZE - 1ULL))
#define NV_RS_KMS_MAX_HEADS 2
#define NV_KMS_H_DEVICE 0x80001U
#define NV_KMS_H_SUBDEVICE 0x80002U
#define NV_KMS_H_CORE_CH 0x80020U
#define NV_KMS_H_WIN_CH_BASE 0x80030U
#define NV_KMS_H_FB_MEM_BASE 0x80080U
#define NV_KMS_H_FB_CTX_BASE 0x80090U
#define READ_ONCE(x) (x)
static int kms_fail_calls;
static u32 kms_fail_rc;
static int nv_rs_test_kms_fail(int rc, const char *fmt, ...)
{
    (void)fmt;
    kms_fail_calls++;
    kms_fail_rc = (u32)rc;
    return rc;
}
#define kms_fail(rc, ...) nv_rs_test_kms_fail((rc), __VA_ARGS__)
#define kzalloc(sz, fl) calloc(1, (sz))
#define kvcalloc(n, sz, fl) calloc((n), (sz))
#define kfree free
#define kvfree free
#define atomic64_inc_return(p) (++(*(p)))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))

struct mutex { int dummy; };
static inline void mutex_init(struct mutex *m) { m->dummy = 0; }
static inline void mutex_destroy(struct mutex *m) { (void)m; }
static inline void mutex_lock(struct mutex *m) { (void)m; }
static inline void mutex_unlock(struct mutex *m) { (void)m; }

typedef struct { int dummy; } spinlock_t;
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)

struct list_head { struct list_head *next, *prev; };
static inline void INIT_LIST_HEAD(struct list_head *h) { h->next = h; h->prev = h; }
static inline bool list_empty(const struct list_head *h) { return h->next == h; }
static inline void list_add_tail(struct list_head *n, struct list_head *h) {
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static inline void list_del(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev;
}
static inline void list_del_init(struct list_head *e) { list_del(e); INIT_LIST_HEAD(e); }
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

struct ida { u32 used_mask; };
static int live_ida_slots = 0;
static inline void ida_init(struct ida *ida) { ida->used_mask = 0U; }
static inline int ida_alloc_range(struct ida *ida, unsigned int min, unsigned int max, int gfp) {
    unsigned int id;
    (void)gfp;
    for (id = min; id <= max && id < 32U; id++) {
        if (!(ida->used_mask & (1U << id))) {
            ida->used_mask |= (1U << id);
            live_ida_slots++;
            return (int)id;
        }
    }
    return -ENOSPC;
}
static inline void ida_free(struct ida *ida, unsigned int id) {
    if (id < 32U && (ida->used_mask & (1U << id))) {
        ida->used_mask &= ~(1U << id);
        live_ida_slots--;
    }
}

struct page { int dummy; };
struct sg_table { int dummy; };
struct device { int dummy; };
struct nv_rs_modeset_vram_alloc {
    u64 vram_offset; u64 bar1_phys; u64 size; u64 token;
    u8 pte_kind; u8 bar1_mappable; u8 pad[6];
};
struct nv_rs_kms_memory {
    u64 handle_id; u64 size; u32 page_count;
    u8 block_linear; u8 compressible; u8 is_vidmem; u8 no_scanout;
    u64 vram_offset; u64 vram_token; u64 bar1_phys; u64 bar1_cookie;
    bool bar1_revoked; bool bar1_zap_done;
    struct mutex bar1_lock; struct mutex bar1_revoke_lock;
    struct list_head bar1_revokers;
    u32 rm_mem_handle; u32 rm_ctxdma_handle;
    struct page **pages; void *kmap_addr; u64 sysmem_pin_token; u32 refcount;
};
struct nv_rs_kms_mem_entry {
    struct list_head link;
    struct nv_rs_kms_memory mem;
    u64 export_token;
    u32 fb_slot;
    u8 scanout_vram_valid;
    u32 unconfirmed_ctxdma_handle;
    struct sg_table *sysmem_dma_sgt;
    struct device *sysmem_dma_dev;
    bool exported;    bool disowned;
    bool dma_unconfirmed;
    bool rm_pending;
    bool consumer_held;
};
static spinlock_t nv_rs_kms_disowned_lock;
struct nv_rs_kms_gpu_caps { u64 bar1_phys; u32 generic_page_kind; u32 window_channel_class; };
struct nv_rs_kms_device {
    u32 gpu_id; u32 h_client;
    bool rm_open; bool rm_disp_ready; bool hw_channels_ready;
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_gpu_caps caps;
    struct list_head mem_list;
    spinlock_t retained_mem_lock;
    struct list_head retained_mem_list;
    u64 bar1_revoke_epoch;
    struct ida fb_slot_ida;
};

enum mock_ev {
    EV_BAR1_MAP = 1,
    EV_BAR1_UNMAP = 2,
    EV_GSP_REG = 3,
    EV_CTX_ALLOC = 4,
    EV_CTX_BIND = 5,
    EV_RM_FREE_CTX = 6,
    EV_RM_FREE_MEM = 7,
    EV_VRAM_ALLOC = 8,
};

static struct mutex nv_rs_kms_lock;
static atomic64_t nv_rs_kms_handle_gen = 1;
static u32 max_alloc_mb = 256;

static int ev_log[64];
static int ev_len = 0;
static void push_ev(int ev) { if (ev_len < 64) ev_log[ev_len++] = ev; }
static void reset_evs(void) { ev_len = 0; }
static int find_ev(int ev) {
    for (int i = 0; i < ev_len; i++) if (ev_log[i] == ev) return i;
    return -1;
}

static u32 last_alloc_flags = 0xffffffffU;
static u32 last_alloc_owner = 0U;
static u32 last_gsp_reg_pte_kind = 0xffffffffU;
static u64 last_gsp_reg_phys = 0ULL;
static u64 last_gsp_reg_size = 0ULL;
static u64 mock_vram_off = 0x10000000ULL;
static u64 mock_static_bar1_limit = 0x06a00000ULL;
static u64 mock_bar1_base = 0xd0000000ULL;
static u64 mock_next_cookie = 0x100000001ULL;
static u64 mock_next_token = 0x7000ULL;
static int live_rm_mem = 0;
static int live_rm_ctx = 0;
static int live_bar1_cookies = 0;
static int live_vram_tokens = 0;
static u32 last_vram_free_gpu = 0U;
static int bar1_map_calls = 0;
static int vram_alloc_calls = 0;
static int gsp_reg_calls = 0;
static bool mock_fail_rm_alloc = false;
static bool mock_fail_ctx_alloc = false;
static bool mock_fail_ctx_bind = false;
static bool mock_bar1_map_zero_phys = false;
static bool mock_bump_revoke_in_bar1_map = false;
static struct nv_rs_kms_device *mock_active_dev = NULL;
static u32 mock_rm_free_mem_rc = 0U;
static u32 mock_rm_free_ctx_rc = 0U;

static void kms_zap_mem_bar1_revokers(struct nv_rs_kms_memory *m) { m->bar1_revoked = true; }
static void kms_release_sysmem_dma(struct nv_rs_kms_mem_entry *e) { (void)e; }
static void kms_release_sysmem_pages(struct nv_rs_kms_mem_entry *e) {
    /* Each entry owns the array; the pages themselves are static. */
    kvfree(e->mem.pages);
    e->mem.pages = NULL;
}
static void iounmap(void __iomem *p) { (void)p; }
static void vunmap(void *p) { (void)p; }
static int kms_attach_sysmem_rm_handle(struct nv_rs_kms_device *d, struct nv_rs_kms_mem_entry *e) {
    (void)d; (void)e; return 0;
}
static struct page mock_page = { 0 };
static struct page *alloc_page(int fl) { (void)fl; return &mock_page; }
static struct page *alloc_pages(int fl, unsigned int order) { (void)fl; (void)order; return NULL; }
static void split_page(struct page *p, unsigned int order) { (void)p; (void)order; }
static void __free_page(struct page *p) { (void)p; }
static unsigned int get_order(unsigned long size) {
    unsigned int order = 0;
    unsigned long pages = (size + PAGE_SIZE - 1ULL) >> PAGE_SHIFT;
    while ((1UL << order) < pages) order++;
    return order;
}

/* Faithful model of node.rs -> CLASS_VIDEO, which takes mp's attr as sent,
 * + memory::video_request() (PAGE_2M for >= 2 MiB, PAGE_64K otherwise). */
static u32 kms_rm_alloc_sized(u32 h_root, u32 h_parent, u32 h_new, u32 h_class,
                              void *params, u32 params_size) {
    u8 *mp = (u8 *)params;
    u32 owner = 0, flags = 0, attr = 0;
    u64 req_size = 0, page = 65536ULL, granted_size = 0;
    (void)h_root; (void)h_parent; (void)h_new;
    if (h_class != 0x0040U || !mp || params_size < 128U)
        return 0x3aU; /* NV_ERR_INVALID_PARAM_STRUCT */
    if (mock_fail_rm_alloc)
        return 0x51U; /* NV_ERR_NO_MEMORY */
    memcpy(&owner, mp + 0x00, 4);
    memcpy(&flags, mp + 0x08, 4);
    memcpy(&attr, mp + 0x18, 4);
    memcpy(&req_size, mp + 0x40, 8);
    last_alloc_owner = owner;
    last_alloc_flags = flags;
    if (owner == 0U || owner == 0xffffffffU)
        return 0x39U; /* NV_ERR_INVALID_OWNER */
    /* Must request contiguous VIDMEM: LOCATION 0, PHYSICALITY 2. */
    if (((attr >> 25) & 0xfU) != 8U)
        return 0x29U;
    if (req_size == 0ULL)
        return 0x1fU;
    if (req_size >= (2ULL << 20))
        page = (2ULL << 20);
    granted_size = (req_size + page - 1ULL) & ~(page - 1ULL);
    memcpy(mp + 0x40, &granted_size, 8);
    memcpy(mp + 0x50, &mock_vram_off, 8);
    live_rm_mem++;
    return 0U;
}

static int nv_rs_modeset_query_rm_mem(u32 h_client, u32 h_mem,
                                      struct nv_rs_modeset_vram_alloc *out) {
    (void)h_client; (void)h_mem;
    memset(out, 0, sizeof(*out));
    out->vram_offset = mock_vram_off;
    if (mock_vram_off + (16ULL << 20) <= mock_static_bar1_limit) {
        out->bar1_phys = mock_bar1_base + mock_vram_off;
        out->bar1_mappable = 1;
    }
    return 0;
}

static int nv_rs_modeset_vram_bar1_info(u32 gpu_id, u64 vram_off, u64 size, u64 *out_phys) {
    (void)gpu_id;
    *out_phys = 0;
    if (vram_off + size <= mock_static_bar1_limit) {
        *out_phys = mock_bar1_base + vram_off;
        return 0;
    }
    return -ERANGE;
}

static int nv_rs_modeset_bar1_map(u32 gpu_id, u64 vram_off, u64 size,
                                  u64 *out_phys, u64 *out_cookie) {
    (void)gpu_id; (void)vram_off; (void)size;
    bar1_map_calls++;
    push_ev(EV_BAR1_MAP);
    if (mock_bump_revoke_in_bar1_map && mock_active_dev)
        mock_active_dev->bar1_revoke_epoch++;
    *out_cookie = mock_next_cookie++;
    live_bar1_cookies++;
    *out_phys = mock_bar1_map_zero_phys ? 0ULL : (mock_bar1_base + 0x06a00000ULL);
    return 0;
}

static void nv_rs_modeset_bar1_unmap(u32 gpu_id, u64 cookie) {
    (void)gpu_id;
    if (cookie != 0ULL) {
        live_bar1_cookies--;
        push_ev(EV_BAR1_UNMAP);
    }
}

static u32 nv_rs_modeset_gsp_register_mem(u32 gpu_id, u32 h_client, u32 h_dev,
                                          u32 h_mem, u32 h_class, u64 phys,
                                          u64 size, u32 pte_kind, u32 flags) {
    (void)gpu_id; (void)h_client; (void)h_dev; (void)h_mem; (void)h_class; (void)flags;
    gsp_reg_calls++;
    last_gsp_reg_phys = phys;
    last_gsp_reg_size = size;
    last_gsp_reg_pte_kind = pte_kind;
    push_ev(EV_GSP_REG);
    return 0U;
}

static u32 nv_rs_modeset_gsp_alloc_ctxdma(u32 gpu_id, u32 h_client, u32 h_dev,
                                          u32 h_sub, u32 h_ctx, u32 h_mem,
                                          u32 flags, u64 off, u64 lim) {
    (void)gpu_id; (void)h_client; (void)h_dev; (void)h_sub;
    (void)h_ctx; (void)h_mem; (void)flags; (void)off; (void)lim;
    push_ev(EV_CTX_ALLOC);
    if (mock_fail_ctx_alloc)
        return 0x1aU;
    live_rm_ctx++;
    return 0U;
}

static u32 nv_rs_modeset_gsp_bind_ctxdma(u32 gpu_id, u32 h_client, u32 h_ch, u32 h_ctx) {
    (void)gpu_id; (void)h_client; (void)h_ch; (void)h_ctx;
    push_ev(EV_CTX_BIND);
    if (mock_fail_ctx_bind)
        return 0x40U;
    return 0U;
}

static u32 kms_rm_free_status(u32 h_root, u32 h_parent, u32 h_old) {
    (void)h_root; (void)h_parent;
    if (h_old >= NV_KMS_H_FB_CTX_BASE) {
        push_ev(EV_RM_FREE_CTX);
        if (mock_rm_free_ctx_rc == 0U || mock_rm_free_ctx_rc == 0x57U)
            live_rm_ctx--;
        return mock_rm_free_ctx_rc;
    }
    push_ev(EV_RM_FREE_MEM);
    if (mock_rm_free_mem_rc == 0U || mock_rm_free_mem_rc == 0x57U)
        live_rm_mem--;
    return mock_rm_free_mem_rc;
}

static int nv_rs_modeset_vram_alloc(u32 gpu_id, u64 sz, u64 al, u32 fl,
                                    struct nv_rs_modeset_vram_alloc *va) {
    (void)gpu_id; (void)al; (void)fl;
    vram_alloc_calls++;
    push_ev(EV_VRAM_ALLOC);
    va->vram_offset = 0x06200000ULL;
    va->size = sz;
    va->token = mock_next_token++;
    va->bar1_phys = mock_bar1_base + va->vram_offset;
    va->pte_kind = 0U;
    live_vram_tokens++;
    live_rm_mem++; /* simulates gsp_register_mem ownership for fallback handle */
    return 0;
}

static void nv_rs_modeset_vram_free(u32 gpu_id, u64 token) {
    last_vram_free_gpu = gpu_id;
    if (token != 0ULL)
        live_vram_tokens--;
}
"""
            + "\n"
            + funcs
            + r"""
int run_tests(void) {
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_memory *mem;
    u64 size_1440p = 2560ULL * 1440ULL * 4ULL; /* 14.0625 MiB -> 16 MiB at 2 MiB page */
    u64 size_1080p = 1920ULL * 1080ULL * 4ULL; /* 7.91 MiB -> 8 MiB at 2 MiB page */

    memset(&dev, 0, sizeof(dev));
    INIT_LIST_HEAD(&dev.mem_list);
    INIT_LIST_HEAD(&dev.retained_mem_list);
    ida_init(&dev.fb_slot_ida);
    dev.gpu_id = 0x2900U;
    dev.h_client = 0xc1d00001U;
    dev.rm_open = true;
    dev.rm_disp_ready = true;
    dev.hw_channels_ready = true;
    dev.win_ready[0] = true;
    dev.caps.bar1_phys = mock_bar1_base;
    dev.caps.generic_page_kind = 6U;
    dev.caps.window_channel_class = 0xc57eU; /* TU106 */
    mock_active_dev = &dev;

    /* 1. Non-ReBAR hybrid dynamic BAR1 (TU106) 2560x1440 dumb FB (> 7.69 MiB static prefix):
     *    must use 0x0040 with NVOS02 flags=0 + nv_rs_modeset_bar1_map + C57E ctxdma,
     *    never falling through to static-prefix nv_rs_modeset_vram_alloc or sysmem. */
    reset_evs();
    mock_vram_off = 0x10000000ULL;
    mock_static_bar1_limit = 0x06a00000ULL;
    mem = kms_alloc_memory(&dev, size_1440p, 0, 0, 0);
    if (!mem) return 1;
    if (last_alloc_flags != 0U || last_alloc_owner != 0x4b4d5300U) return 2;
    if (vram_alloc_calls != 0 || bar1_map_calls != 1) return 3;
    if (!mem->is_vidmem || mem->vram_token != 0ULL) return 4;
    if (mem->vram_offset != 0x10000000ULL || mem->size != (16ULL << 20)) return 5;
    if (mem->bar1_phys != mock_bar1_base + 0x06a00000ULL || mem->bar1_cookie == 0ULL) return 6;
    if (mem->rm_mem_handle == 0U || mem->rm_ctxdma_handle == 0U) return 7;
    if (last_gsp_reg_phys != 0x10000000ULL || last_gsp_reg_size != (16ULL << 20) ||
        last_gsp_reg_pte_kind != 0U)
        return 8;
    if (live_bar1_cookies != 1 || live_rm_mem != 1 || live_rm_ctx != 1 || live_ida_slots != 1)
        return 9;

    /* Free must unmap BAR1 BEFORE RM_FREE(ctx) and RM_FREE(mem) and leak nothing. */
    reset_evs();
    kms_free_memory(&dev, mem);
    if (find_ev(EV_BAR1_UNMAP) < 0 || find_ev(EV_RM_FREE_CTX) < 0 || find_ev(EV_RM_FREE_MEM) < 0)
        return 10;
    if (!(find_ev(EV_BAR1_UNMAP) < find_ev(EV_RM_FREE_CTX) &&
          find_ev(EV_RM_FREE_CTX) < find_ev(EV_RM_FREE_MEM)))
        return 11;
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 || live_ida_slots != 0)
        return 12;

    /* 2. ReBAR static 1:1 BAR1 (AD102 0xc77e): qinfo.bar1_phys != 0, never calls bar1_map. */
    reset_evs();
    dev.caps.window_channel_class = 0xc77eU;
    mock_vram_off = 0x20000000ULL;
    mock_static_bar1_limit = 0x600000000ULL; /* 24 GiB ReBAR */
    bar1_map_calls = 0;
    mem = kms_alloc_memory(&dev, size_1080p, 0, 0, 0);
    if (!mem) return 13;
    if (bar1_map_calls != 0 || mem->bar1_cookie != 0ULL) return 14;
    if (mem->bar1_phys != mock_bar1_base + 0x20000000ULL || mem->vram_offset != 0x20000000ULL)
        return 15;
    kms_free_memory(&dev, mem);
    if (find_ev(EV_BAR1_UNMAP) >= 0) return 16;
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 || live_ida_slots != 0)
        return 17;

    /* 3. !ctx_ok rollback with dynamic BAR1: must unmap bar1_cookie BEFORE RM_FREE(h_mem) (#1272). */
    reset_evs();
    dev.caps.window_channel_class = 0xc57eU;
    mock_vram_off = 0x10000000ULL;
    mock_static_bar1_limit = 0x06a00000ULL;
    mock_fail_ctx_alloc = true;
    mem = kms_alloc_memory(&dev, size_1440p, 0, 0, 0);
    mock_fail_ctx_alloc = false;
    if (mem != NULL) return 18;
    if (find_ev(EV_BAR1_UNMAP) < 0 || find_ev(EV_RM_FREE_MEM) < 0) return 19;
    if (!(find_ev(EV_BAR1_UNMAP) < find_ev(EV_RM_FREE_MEM))) return 20;
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 || live_ida_slots != 0)
        return 21;

    /* 4. !ctx_ok rollback when bind fails AND RM refuses RM_FREE(h_ctx):
     *    bar1_cookie is STILL unmapped immediately, h_mem is NOT freed while h_ctx stays live,
     *    and fb_slot_ida retains the slot instead of reusing it. */
    reset_evs();
    mock_fail_ctx_bind = true;
    mock_rm_free_ctx_rc = 0x40U; /* NV_ERR_INVALID_STATE */
    mem = kms_alloc_memory(&dev, size_1440p, 0, 0, 0);
    mock_fail_ctx_bind = false;
    mock_rm_free_ctx_rc = 0U;
    if (mem != NULL) return 22;
    if (find_ev(EV_BAR1_UNMAP) < 0 || find_ev(EV_RM_FREE_CTX) < 0) return 23;
    if (find_ev(EV_RM_FREE_MEM) >= 0) return 24;
    if (live_bar1_cookies != 0 || live_rm_ctx != 1 || live_rm_mem != 1 || live_ida_slots != 1)
        return 25;
    /* Reset mock counters after intentional retained-handle check. */
    live_rm_ctx = 0;
    live_rm_mem = 0;
    ida_init(&dev.fb_slot_ida);
    live_ida_slots = 0;

    /* 5. Concurrent bar1_revoke_epoch race during nv_rs_modeset_bar1_map:
     *    must unmap bar1_cookie BEFORE kms_free_memory_entry frees h_ctx/h_mem. */
    reset_evs();
    mock_bump_revoke_in_bar1_map = true;
    mem = kms_alloc_memory(&dev, size_1440p, 0, 0, 0);
    mock_bump_revoke_in_bar1_map = false;
    if (mem != NULL) return 26;
    if (find_ev(EV_BAR1_UNMAP) < 0 || find_ev(EV_RM_FREE_CTX) < 0 || find_ev(EV_RM_FREE_MEM) < 0)
        return 27;
    if (!(find_ev(EV_BAR1_UNMAP) < find_ev(EV_RM_FREE_CTX) &&
          find_ev(EV_RM_FREE_CTX) < find_ev(EV_RM_FREE_MEM)))
        return 28;
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 || live_ida_slots != 0)
        return 29;

    /* 6. Defensive cookie cleanup if bar1_map returns 0 with bar1_phys == 0 && bar1_cookie != 0. */
    reset_evs();
    mock_bar1_map_zero_phys = true;
    vram_alloc_calls = 0;
    mem = kms_alloc_memory(&dev, 65536ULL, 0, 0, 0);
    mock_bar1_map_zero_phys = false;
    if (!mem || vram_alloc_calls != 1) return 30;
    if (live_bar1_cookies != 0) return 31;
    kms_free_memory(&dev, mem);
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 ||
        live_ida_slots != 0 || live_vram_tokens != 0)
        return 32;

    /* 7. Blackwell C9+ (window_channel_class >= 0xc97e) + block_linear=1:
     *    succeeds via 0x0040 + bar1_map without gsp_register_mem or ctxdma, cleans up cleanly. */
    reset_evs();
    dev.caps.window_channel_class = 0xca7eU;
    gsp_reg_calls = 0;
    mem = kms_alloc_memory(&dev, size_1440p, 1, 0, 0);
    if (!mem) return 33;
    if (gsp_reg_calls != 0 || mem->rm_ctxdma_handle != 0U || mem->rm_mem_handle == 0U)
        return 34;
    if (!mem->block_linear || !mem->is_vidmem || mem->bar1_cookie == 0ULL) return 35;
    kms_free_memory(&dev, mem);
    if (live_bar1_cookies != 0 || live_rm_mem != 0 || live_rm_ctx != 0 || live_ida_slots != 0)
        return 36;
    if (!list_empty(&dev.mem_list) || !list_empty(&dev.retained_mem_list))
        return 37;

    /* 8. A refused free reports its RM status; an object that is already absent is no failure. */
    kms_fail_calls = 0;
    mock_rm_free_mem_rc = 0x57U;
    kms_rm_free(1U, NV_KMS_H_DEVICE, NV_KMS_H_FB_MEM_BASE);
    if (kms_fail_calls != 0) return 38;
    mock_rm_free_mem_rc = 0x40U;
    kms_rm_free(1U, NV_KMS_H_DEVICE, NV_KMS_H_FB_MEM_BASE);
    mock_rm_free_mem_rc = 0U;
    if (kms_fail_calls != 1 || kms_fail_rc != 0x40U) return 39;

    /* 9. Video memory of nv_rs_modeset_vram_alloc stays allocated on the retained list while the free of
     *    its memory object or ctxdma is refused, at the free of the framebuffer (0, 1) and in the rollback of
     *    its allocation (2, 3). It is freed once the client's free is confirmed. */
    dev.caps.window_channel_class = 0xc57eU;
    mock_fail_rm_alloc = true;
    for (int i = 0; i < 4; i++) {
        u32 *rc = (i & 1) ? &mock_rm_free_ctx_rc : &mock_rm_free_mem_rc;

        mock_fail_ctx_bind = i >= 2;
        if (i >= 2)
            *rc = 0x40U;
        mem = kms_alloc_memory(&dev, 65536ULL, 0, 0, 0);
        if ((mem != NULL) != (i < 2)) return 40;
        *rc = 0x40U;
        if (mem)
            kms_free_memory(&dev, mem);
        *rc = 0U;
        if (live_vram_tokens != 1 || list_empty(&dev.retained_mem_list)) return 41 + i;
        /* its handles may still exist in GSP-RM, so the slot they are numbered by stays taken too */
        if (live_ida_slots != i + 1) return 45;
        last_vram_free_gpu = 0U;
        kms_release_retained_mem_list(&dev.retained_mem_list, dev.gpu_id);
        if (live_vram_tokens != 0 || last_vram_free_gpu != dev.gpu_id) return 46;
        if (!list_empty(&dev.retained_mem_list) || !list_empty(&dev.mem_list)) return 47;
    }
    mock_fail_ctx_bind = false;
    mock_fail_rm_alloc = false;

    /* 10. A 0x0040 object has no such memory of its own: a refused free leaves nothing on the list. */
    mem = kms_alloc_memory(&dev, size_1440p, 0, 0, 0);
    if (!mem || mem->vram_token != 0ULL) return 48;
    mock_rm_free_mem_rc = 0x40U;
    kms_free_memory(&dev, mem);
    mock_rm_free_mem_rc = 0U;
    if (!list_empty(&dev.retained_mem_list)) return 49;

    /* 11. Requesting compressible=1 must report compressible=0 on all 3 uncompressed paths:
     *     0x0040 RM VIDMEM, nv_rs_modeset_vram_alloc fallback, and sysmem fallback. */
    dev.caps.window_channel_class = 0xc57eU;
    mock_vram_off = 0x10000000ULL;
    mock_static_bar1_limit = 0x06a00000ULL;
    mock_fail_rm_alloc = false;
    mem = kms_alloc_memory(&dev, size_1440p, 1, 1, 0);
    if (!mem || !mem->is_vidmem || mem->compressible != 0) return 50;
    kms_free_memory(&dev, mem);

    mock_fail_rm_alloc = true;
    mem = kms_alloc_memory(&dev, 65536ULL, 1, 1, 0);
    mock_fail_rm_alloc = false;
    if (!mem || !mem->is_vidmem || mem->vram_token == 0ULL || mem->compressible != 0) return 51;
    kms_free_memory(&dev, mem);

    mem = kms_alloc_memory(&dev, 65536ULL, 1, 1, 1U /* NO_SCANOUT -> sysmem */);
    if (!mem || mem->is_vidmem || mem->compressible != 0) return 52;
    kms_free_memory(&dev, mem);

    return 0;
}
"""
        )
        for idx, compiler in enumerate(available_cc_cmds()):
            with tempfile.TemporaryDirectory() as tmp:
                lib_path = Path(tmp) / f"modeset_0x40_dyn_bar1_{idx}.so"
                subprocess.run(
                    [
                        *compiler,
                        "-shared",
                        "-fPIC",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-x",
                        "c",
                        "-",
                        "-o",
                        str(lib_path),
                    ],
                    input=harness,
                    text=True,
                    check=True,
                )
                lib = ctypes.CDLL(str(lib_path))
                lib.run_tests.restype = ctypes.c_int
                self.assertEqual(lib.run_tests(), 0, f"failed with {compiler}")

    def test_gem_alloc_nvkms_writes_back_compressible(self) -> None:
        drm_source = (REPO_ROOT / "kernel-open/nvidia-drm/nvidia_rs_drm.c").read_text(encoding="utf-8")
        alloc_ioctl = extract_function(
            drm_source, "static int nv_rs_ioctl_gem_alloc_nvkms_memory("
        )
        handle_pos = alloc_ioctl.find("ret = drm_gem_handle_create(file_priv, &nv_gem->base, &p->handle);")
        writeback_pos = alloc_ioctl.find(
            "p->compressible = nv_gem->kms_mem ? nv_gem->kms_mem->compressible : 0;"
        )
        self.assertGreater(handle_pos, 0)
        self.assertGreater(writeback_pos, handle_pos)
        self.assertIn("if (ret == 0)", alloc_ioctl[handle_pos:writeback_pos])


if __name__ == "__main__":
    unittest.main()
