"""Compiled-C test: a retained session's scanout backings survive a modeset unload.

A failed root free retains the session, the unload-time retry fails too, and nvidia_rs_modeset unloads.
The backings on the session's retained-memory list (pages, RM page pin, DMA mapping, video memory) must then belong
to the core module, which releases them only on a confirmed client free, on the GPU's stop verdict, or
at nvidia_rs exit for a GPU confirmed stopped.  The harness compiles the real
kms_park_retained_mem_list() from nvidia_rs_modeset.c together with the real park, reclaim,
release-client and drain functions from modeset_iface_exports.c.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe

ROOT = Path(__file__).resolve().parents[2]
MODESET_SOURCE = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
ABI_HEADER = ROOT / "kernel-open/nvidia-modeset/nv_rs_kms_abi.h"
EXPORTS_SOURCE = ROOT / "kernel-open/nvidia/modeset_iface_exports.c"


def extract_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start) + len(end_marker)
    return source[start:end]


def extract_function(source: str, signature: str) -> str:
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2]


MOCK = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_first_entry(head, type, member) list_entry((head)->next, type, member)
#define list_next_entry(pos, member) list_entry((pos)->member.next, __typeof__(*(pos)), member)
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = list_first_entry(head, __typeof__(*pos), member), n = list_next_entry(pos, member); \
         &pos->member != (head); pos = n, n = list_next_entry(n, member))
static void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static bool list_empty(const struct list_head *l) { return l->next == l; }
static void list_add_tail(struct list_head *n, struct list_head *h)
{
    n->prev = h->prev; n->next = h; h->prev->next = n; h->prev = n;
}
static void list_del(struct list_head *e)
{
    e->prev->next = e->next; e->next->prev = e->prev; e->next = e->prev = NULL;
}
static void list_del_init(struct list_head *e)
{
    e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e);
}
static void list_splice_init(struct list_head *from, struct list_head *to)
{
    if (list_empty(from))
        return;
    from->next->prev = to->prev; to->prev->next = from->next;
    from->prev->next = to; to->prev = from->prev;
    INIT_LIST_HEAD(from);
}
static unsigned int list_count(const struct list_head *h)
{
    unsigned int n = 0;
    const struct list_head *p;

    for (p = h->next; p != h; p = p->next)
        n++;
    return n;
}

struct page;
struct device { int refs; };
struct sg_table { int nents; };
enum dma_data_direction { DMA_TO_DEVICE = 1 };

static int mutex_depth;
#define mutex_lock(m) ((void)(m), assert(mutex_depth == 0), mutex_depth++)
#define mutex_unlock(m) ((void)(m), mutex_depth--)
static int spin_depth;
#define spin_lock_irqsave(l, f) ((void)(l), (f) = 0, spin_depth++)
#define spin_unlock_irqrestore(l, f) ((void)(l), (void)(f), spin_depth--)
#define pr_info(...) ((void)0)
#define pr_warn(...) ((void)0)
#define pr_err(...) ((void)0)
static int warn_count;
#define WARN_ON_ONCE(c) ((c) ? (warn_count++, 1) : 0)

static int nv_rs_retained_dma_lock;
static int nv_rs_kms_disowned_lock;
static LIST_HEAD(nv_rs_retained_dma_list);

static unsigned int unmap_calls, sg_free_calls, put_device_calls, put_page_calls, kvfree_calls;
static unsigned int destroy_sync_calls, dma_free_calls, op_calls;
static u64 released_pins[16];
static unsigned int released_pin_count;
static struct device mock_dev;

static void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
                              enum dma_data_direction dir, unsigned long attrs)
{
    assert(dev == &mock_dev && sgt && dir == DMA_TO_DEVICE && attrs == 0);
    unmap_calls++;
}
static void sg_free_table(struct sg_table *sgt) { assert(sgt); sg_free_calls++; }
static void put_device(struct device *dev) { assert(dev == &mock_dev && dev->refs > 0); dev->refs--; put_device_calls++; }
static void put_page(struct page *p) { assert(p); put_page_calls++; }
static void kvfree(void *p) { assert(p); kvfree_calls++; free(p); }
static void kfree(void *p) { free(p); }
static void nv_rs_rmapi_os_release_kms_pages(u64 token)
{
    assert(token && released_pin_count < 16);
    released_pins[released_pin_count++] = token;
}

/* Video memory freed so far, as GPU << 32 | token. */
static u64 freed_vram[8];
static unsigned int freed_vram_count;
static void nv_rs_modeset_vram_free(u32 gpu_id, u64 token)
{
    assert(mutex_depth == 0 && token && freed_vram_count < 8);
    freed_vram[freed_vram_count++] = (u64)gpu_id << 32 | token;
}

/* Stop verdicts: consumed by the reclaimer, only read by the drain. */
static u32 quiesced_gpu[4];
static bool nv_rs_dma_gpu_quiesced(u32 gpu_id)
{
    for (unsigned int i = 0; i < 4; i++)
        if (quiesced_gpu[i] == gpu_id)
            return true;
    return false;
}
static bool nv_rs_dma_gpu_take_quiesced(u32 gpu_id)
{
    for (unsigned int i = 0; i < 4; i++) {
        if (quiesced_gpu[i] == gpu_id) {
            quiesced_gpu[i] = 0;
            return true;
        }
    }
    return false;
}

/* The firmware's answer to the root free, per client; anything not listed is refused. */
static u32 free_ok_client[4];
static u32 free_missing_client;
static u32 op_clients[16];
"""

FREE_OP = r"""
static void nv_rs_modeset_op(void *sp, void *ops_cmd)
{
    struct nv_rs_rm_free_cmd *cmd = ops_cmd;

    assert(sp == NULL && cmd->op == NV_RS_RM_OP_FREE && cmd->h_root == cmd->h_old);
    assert(op_calls < 16);
    op_clients[op_calls++] = cmd->h_root;
    cmd->status = 0x1fU;
    for (unsigned int i = 0; i < 4; i++)
        if (free_ok_client[i] && free_ok_client[i] == cmd->h_root)
            cmd->status = 0;
    if (free_missing_client && free_missing_client == cmd->h_root)
        cmd->status = 0x57U;
}

static void nv_rs_modeset_dma_free(struct nv_rs_modeset_dma_buf *buf)
{
    assert(buf->os_handle);
    free(buf->os_handle);
    buf->os_handle = NULL;
    dma_free_calls++;
}
"""

ENTRY = r"""
struct nv_rs_kms_memory {
    u32 page_count;
    u64 vram_token;
    u64 sysmem_pin_token;
    struct page **pages;
};

struct nv_rs_kms_mem_entry {
    struct list_head link;
    struct nv_rs_kms_memory mem;
    struct sg_table *sysmem_dma_sgt;
    struct device *sysmem_dma_dev;
    bool dma_unconfirmed;
    bool rm_pending;
    bool consumer_held;
    struct nv_rs_modeset_sysmem_park park;
};

static void kms_destroy_mem_entry_sync(struct nv_rs_kms_mem_entry *entry)
{
    assert(entry);
    destroy_sync_calls++;
}
"""

CASES = r"""
static char page_cookie[64];

static struct nv_rs_kms_mem_entry *make_entry(struct list_head *session, u32 pages, u64 pin,
                                              bool unconfirmed, bool held)
{
    struct nv_rs_kms_mem_entry *e = calloc(1, sizeof(*e));

    assert(e);
    e->mem.page_count = pages;
    e->mem.pages = calloc(pages, sizeof(*e->mem.pages));
    assert(e->mem.pages);
    for (u32 i = 0; i < pages; i++)
        e->mem.pages[i] = (struct page *)&page_cookie[i];
    e->mem.sysmem_pin_token = pin;
    e->sysmem_dma_sgt = calloc(1, sizeof(*e->sysmem_dma_sgt));
    assert(e->sysmem_dma_sgt);
    e->sysmem_dma_dev = &mock_dev;
    mock_dev.refs++;
    e->dma_unconfirmed = unconfirmed;
    e->rm_pending = unconfirmed;
    e->consumer_held = held;
    INIT_LIST_HEAD(&e->link);
    list_add_tail(&e->link, session);
    return e;
}

/* Unloads with one entry of video memory, which has no pages, pin or DMA mapping. */
static void park_vram(u64 token, u32 gpu_id, u32 h_client)
{
    LIST_HEAD(session);
    struct nv_rs_kms_mem_entry *e = calloc(1, sizeof(*e));

    assert(e);
    e->mem.vram_token = token;
    list_add_tail(&e->link, &session);
    kms_park_retained_mem_list(&session, gpu_id, h_client);
    assert(list_empty(&session));
}

static void park_dma_buf(u32 gpu_id, u32 h_client)
{
    struct nv_rs_retained_dma *r = calloc(1, sizeof(*r));

    assert(r);
    r->buf.os_handle = malloc(1);
    r->gpu_id = gpu_id;
    r->h_client = h_client;
    list_add_tail(&r->link, &nv_rs_retained_dma_list);
}

static bool pin_released(u64 token)
{
    for (unsigned int i = 0; i < released_pin_count; i++)
        if (released_pins[i] == token)
            return true;
    return false;
}

int main(void)
{
    const u32 gpu_a = 0x0100U, gpu_b = 0x0200U;
    LIST_HEAD(session_c1);
    LIST_HEAD(session_c2);
    LIST_HEAD(session_c3);
    struct nv_rs_kms_mem_entry *held;

    /* Unload with every retained free refused so far: c1 holds a confirmed-path entry, an entry
     * disowned by DRM (no consumer left) and a parked notifier buffer; c2 and c3 one entry each. */
    make_entry(&session_c1, 2, 0x11, false, false);
    make_entry(&session_c1, 1, 0x12, true, false);
    held = make_entry(&session_c1, 1, 0x13, true, true);
    make_entry(&session_c2, 3, 0x21, false, false);
    make_entry(&session_c3, 1, 0x31, false, false);
    park_dma_buf(gpu_a, 0xc1);

    kms_park_retained_mem_list(&session_c1, gpu_a, 0xc1);
    kms_park_retained_mem_list(&session_c2, gpu_a, 0xc2);
    kms_park_retained_mem_list(&session_c3, gpu_b, 0xc3);
    assert(list_empty(&session_c1) && list_empty(&session_c2) && list_empty(&session_c3));
    /* Nothing is released at unload: the firmware may still read through the refused ctxdma. */
    assert(unmap_calls == 0 && put_page_calls == 0 && released_pin_count == 0 && kvfree_calls == 0);
    assert(list_count(&nv_rs_retained_sysmem_list) == 4);
    assert(destroy_sync_calls == 4);
    /* An entry that still claims a DRM consumer is neither parked nor freed under it. */
    assert(warn_count == 1 && held->mem.pages && held->sysmem_dma_sgt && list_empty(&held->link));
    assert(mutex_depth == 0 && spin_depth == 0);

    /* The next open of GPU A retries and the firmware refuses again: everything stays parked, one
     * free per client although c1 has both a buffer and backings. */
    assert(nv_rs_modeset_dma_reclaim(gpu_a) == 0);
    assert(op_calls == 2 && op_clients[0] == 0xc1 && op_clients[1] == 0xc2);
    assert(unmap_calls == 0 && put_page_calls == 0 && dma_free_calls == 0);
    assert(list_count(&nv_rs_retained_sysmem_list) == 4 && list_count(&nv_rs_retained_dma_list) == 1);

    /* Then the free of c1 is confirmed: its buffer and both backings go, mapping, pages and pin. */
    free_ok_client[0] = 0xc1;
    assert(nv_rs_modeset_dma_reclaim(gpu_a) == 3);
    assert(op_calls == 4);
    assert(dma_free_calls == 1 && list_empty(&nv_rs_retained_dma_list));
    assert(unmap_calls == 2 && sg_free_calls == 2 && put_device_calls == 2);
    assert(put_page_calls == 3 && kvfree_calls == 2);
    assert(released_pin_count == 2 && pin_released(0x11) && pin_released(0x12));
    assert(list_count(&nv_rs_retained_sysmem_list) == 2);

    /* A client already gone answers OBJECT_NOT_FOUND, which settles it as well. */
    free_missing_client = 0xc2;
    assert(nv_rs_modeset_dma_reclaim(gpu_a) == 1);
    assert(op_calls == 5 && op_clients[4] == 0xc2);
    assert(put_page_calls == 6 && pin_released(0x21));

    /* GPU B's teardown confirmed the firmware stopped: its backing goes without asking the firmware. */
    quiesced_gpu[0] = gpu_b;
    assert(nv_rs_modeset_dma_reclaim(gpu_b) == 1);
    assert(op_calls == 5 && pin_released(0x31) && quiesced_gpu[0] == 0);
    assert(list_empty(&nv_rs_retained_sysmem_list));

    /* A free confirmed by another path releases the client's backings directly. */
    {
        LIST_HEAD(session_c4);

        make_entry(&session_c4, 1, 0x41, false, false);
        kms_park_retained_mem_list(&session_c4, gpu_a, 0xc4);
        nv_rs_modeset_dma_release_client(gpu_a, 0xc5);
        assert(list_count(&nv_rs_retained_sysmem_list) == 1);
        nv_rs_modeset_dma_release_client(gpu_a, 0xc4);
        assert(list_empty(&nv_rs_retained_sysmem_list) && op_calls == 5 && pin_released(0x41));
    }

    /* nvidia_rs exit: a backing of a GPU confirmed stopped is released, its pin left alone because
     * the RM node has already destroyed the allocation; one of an unconfirmed GPU stays allocated. */
    {
        LIST_HEAD(session_c6);
        LIST_HEAD(session_c7);
        unsigned int pins_before, pages_before;

        make_entry(&session_c6, 2, 0x61, false, false);
        make_entry(&session_c7, 1, 0x71, false, false);
        kms_park_retained_mem_list(&session_c6, gpu_b, 0xc6);
        kms_park_retained_mem_list(&session_c7, gpu_a, 0xc7);
        quiesced_gpu[1] = gpu_b;
        pins_before = released_pin_count;
        pages_before = put_page_calls;
        nv_rs_modeset_dma_drain();
        assert(list_empty(&nv_rs_retained_sysmem_list));
        assert(released_pin_count == pins_before && put_page_calls == pages_before + 2);
        assert(op_calls == 5 && mutex_depth == 0);
    }

    /* Video memory follows the same evidence: a refused free keeps it, a confirmed one frees it. */
    {
        const u64 on_a = (u64)gpu_a << 32, on_b = (u64)gpu_b << 32;
        unsigned int unmaps_before = unmap_calls, pages_before = put_page_calls;

        park_vram(0x81, gpu_a, 0xc8);
        assert(nv_rs_modeset_dma_reclaim(gpu_a) == 0 && freed_vram_count == 0);
        assert(list_count(&nv_rs_retained_sysmem_list) == 1);
        free_ok_client[1] = 0xc8;
        assert(nv_rs_modeset_dma_reclaim(gpu_a) == 1);
        assert(freed_vram_count == 1 && freed_vram[0] == (on_a | 0x81));

        park_vram(0x82, gpu_a, 0xc9);
        nv_rs_modeset_dma_release_client(gpu_a, 0xc9);
        assert(freed_vram_count == 2 && freed_vram[1] == (on_a | 0x82));

        /* GPU B's stop verdict from above is still there. */
        park_vram(0x83, gpu_b, 0xca);
        assert(nv_rs_modeset_dma_reclaim(gpu_b) == 1);
        assert(freed_vram_count == 3 && freed_vram[2] == (on_b | 0x83));

        /* At nvidia_rs exit the RM node is gone, and the memory with it. */
        quiesced_gpu[1] = gpu_b;
        park_vram(0x84, gpu_b, 0xcb);
        nv_rs_modeset_dma_drain();
        assert(freed_vram_count == 3 && list_empty(&nv_rs_retained_sysmem_list));
        assert(unmap_calls == unmaps_before && put_page_calls == pages_before);
    }

    assert(warn_count == 1 && spin_depth == 0);
    return 0;
}
"""


class UnloadRetainedBackingTests(unittest.TestCase):
    def test_failed_free_then_unload_parks_backings_until_confirmed_teardown(self):
        modeset = MODESET_SOURCE.read_text()
        header = ABI_HEADER.read_text()
        exports = EXPORTS_SOURCE.read_text()

        dma_buf = extract_block(header, "struct nv_rs_modeset_dma_buf {", "\n};\n")
        park_record = extract_block(header, "struct nv_rs_modeset_sysmem_park {", "\n};\n")
        free_cmd = extract_block(header, "#define NV_RS_RM_OP_FREE", "\n};\n")
        retained_dma = extract_block(exports, "struct nv_rs_retained_dma {", "\n};\n")
        sysmem_list = "static LIST_HEAD(nv_rs_retained_sysmem_list);"
        self.assertIn(sysmem_list, exports)
        exported = "\n".join(
            extract_function(exports, signature)
            for signature in (
                "static void nv_rs_sysmem_park_release(struct nv_rs_modeset_sysmem_park *p, bool release_pin)\n{",
                "void nv_rs_modeset_sysmem_park(struct nv_rs_modeset_sysmem_park *p, u32 gpu_id, u32 h_client)\n{",
                "u32 nv_rs_modeset_dma_reclaim(u32 gpu_id)\n{",
                "void nv_rs_modeset_dma_release_client(u32 gpu_id, u32 h_client)\n{",
                "void nv_rs_modeset_dma_drain(void)\n{",
            )
        )
        park = extract_function(
            modeset,
            "static void kms_park_retained_mem_list(struct list_head *list, u32 gpu_id, u32 h_client)\n{",
        )
        # The unload loop must hand the session's list over before it frees the session.
        exit_fn = extract_function(modeset, "static void __exit nv_rs_modeset_exit(void)\n{")
        handoff = exit_fn.index("kms_park_retained_mem_list(&s->retained_mem_list, s->gpu_id, s->h_client);")
        self.assertLess(handoff, exit_fn.index("kfree(s);", handoff))

        program = "\n".join(
            (MOCK, dma_buf, park_record, free_cmd, retained_dma, sysmem_list, FREE_OP,
             exported, ENTRY, park, CASES)
        )
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(
                [*cc_cmd(), "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", str(probe)],
                input=program, text=True, check=True,
            )
            run_probe(probe, "modeset_unload_retained_backing", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
