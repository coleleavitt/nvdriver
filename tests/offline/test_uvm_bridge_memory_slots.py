from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_VM_TESTS = str(ROOT / "tests/vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402
BRIDGE = ROOT / "kernel-open/uvm_bridge/uvm_bridge.c"


class BridgeMemorySlotsTest(unittest.TestCase):
    def run_bridge_fixture(self, items, fixture, main):
        source = BRIDGE.read_text()
        bridge = "\n".join(re.search(item, source, re.S).group() for item in items)
        out = ROOT / "target/pci-bridge"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=out) as work:
            src = Path(tmp) / "bridge-slots.c"
            binary = Path(work) / "bridge-slots"
            src.write_text(fixture + bridge + main)
            subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", src, "-o", binary],
                check=True,
            )
            run_probe(binary, f"uvm_bridge_memory_slots:{self._testMethodName}")

    def test_void_free_releases_all_bridge_slots(self):
        items = (
            r"#define NV_RS_BRIDGE_MAX_MEM_ALLOCS[^\n]+",
            r"struct nv_rs_bridge_mem \{.*?\n\};",
            r"static struct nv_rs_bridge_mem g_bridge_mems\[.*?;",
            r"static int bridge_mem_insert\(.*?\n\}",
            r"static void bridge_mem_remove\(.*?\n\}",
            r"void nvUvmInterfaceMemoryFree\(.*?\n\}",
        )
        fixture = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>

typedef uint64_t u64, UvmGpuPointer, uvmGpuAddressSpaceHandle;
#define h2u(x) (x)
#define mutex_lock(x) ((void)0)
#define mutex_unlock(x) ((void)0)

static unsigned frees;
static void nv_rs_uvm_iface_memory_free(u64 vas, u64 va)
{
    assert(vas == 1 && va != 0);
    ++frees;
}
static void kvfree(void *ptr) { free(ptr); }
static void free_pages_exact(void *ptr, size_t size) { assert(size); free(ptr); }
"""
        main = r"""
int main(void)
{
    for (int round = 0; round < 2; ++round) {
        for (u64 i = 1; i <= NV_RS_BRIDGE_MAX_MEM_ALLOCS; ++i) {
            void *ptr = malloc(1);
            assert(ptr && bridge_mem_insert(1, i, ptr, 1, false) == 0);
        }
        for (u64 i = 1; i <= NV_RS_BRIDGE_MAX_MEM_ALLOCS; ++i)
            nvUvmInterfaceMemoryFree(1, i);
    }
    assert(frees == 2 * NV_RS_BRIDGE_MAX_MEM_ALLOCS);
}
"""
        self.run_bridge_fixture(items, fixture, main)

    def test_channel_pages_are_freed_only_after_confirmed_teardown(self):
        items = (
            r"#define MAX_BRIDGE_GPUS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_DEVS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_VAS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_TSGS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_MEM_ALLOCS[^\n]+",
            r"#define NV_RS_BRIDGE_MAX_CHANNELS[^\n]+",
            r"struct nv_rs_bridge_gpu \{.*?static atomic_t g_pbdma_poll_active[^\n]+",
            r"static void bridge_handle_map_del\(.*?\n\}",
            r"static struct nv_rs_bridge_chan \*bridge_chan_reserve\(.*?\n\}",
            r"static void bridge_chan_free_pages\(.*?\n\}",
            r"static struct nv_rs_bridge_chan_pages bridge_chan_detach_locked\(.*?\n\}",
            r"static void bridge_chan_free\(.*?\n\}",
            r"enum \{\s*NV_RS_BRIDGE_CHANNEL_ACTIVE\s*=\s*[^}]+\};",
            r"static void bridge_chan_handoff_retiring\(.*?\n\}",
            r"static inline u64 h2u\([^\n]+",
            r"NV_STATUS nvUvmInterfaceSessionDestroy\(.*?\n\}",
            r"void nvUvmInterfaceDeviceDestroy\(.*?\n\}",
            r"void nvUvmInterfaceAddressSpaceDestroy\(.*?\n\}",
            r"void nvUvmInterfaceTsgDestroy\(.*?\n\}",
            r"static inline void \*u2h\([^\n]+",
            r"NV_STATUS nvUvmInterfaceChannelAllocate\(.*?\n\}",
            r"void nvUvmInterfaceChannelDestroy\(.*?\n\}",
            r"static void __exit nv_rs_uvm_bridge_exit\(.*?\n\}",
        )
        fixture = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64, UvmGpuPointer;
typedef uint32_t u32, NV_STATUS, NvU32, NvNotification, NvProcessorUuid;
typedef uint8_t u8;
typedef void *uvmGpuSessionHandle, *uvmGpuDeviceHandle, *uvmGpuAddressSpaceHandle,
             *uvmGpuTsgHandle, *uvmGpuChannelHandle;
typedef int atomic_t;
typedef struct { unsigned numGpFifoEntries; } UvmGpuChannelAllocParams;
typedef struct {
    volatile unsigned *gpGet, *gpPut, *workSubmissionOffset;
    UvmGpuPointer *gpFifoEntries;
    unsigned numGpFifoEntries, channelClassNum, hwRunlistId, hwChannelId, workSubmissionToken;
    NvNotification *errorNotifier;
} UvmGpuChannelInfo;

#define PAGE_SIZE 4096
#define PAGE_ALIGN(x) (((x) + PAGE_SIZE - 1) & ~(size_t)(PAGE_SIZE - 1))
#define check_mul_overflow __builtin_mul_overflow
#define GFP_KERNEL 0
#define __GFP_ZERO 0
#define NV_OK 0
#define NV_ERR_INVALID_ARGUMENT 0x1f
#define NV_ERR_INVALID_STATE 0x40
#define ARRAY_SIZE(x) (sizeof(x) / sizeof(*(x)))
#define DEFINE_MUTEX(x) bool x
#define mutex_lock(x) do { assert(!*(x)); *(x) = true; } while (0)
#define mutex_unlock(x) do { assert(*(x)); *(x) = false; } while (0)
#define ATOMIC_INIT(x) (x)
#define atomic_set(x, value) (*(x) = (value))
#define cancel_delayed_work_sync(x) ((void)0)
#define UVM_TRACE(...) ((void)0)
#define __exit

enum { CHANNEL_MISSING, CHANNEL_ACTIVE, CHANNEL_RETIRING };
static u64 tracked_handle;
static u8 channel_state;
static bool filter_failed;
static unsigned page_frees;
static unsigned filter_calls;
static unsigned handoffs;
static unsigned release_calls;
static bool g_bridge_lock;
static u64 handed_handle[2];
static size_t handed_pages[2][4];
static u64 allocate_handle;
static u32 allocate_status = NV_ERR_INVALID_STATE;
static size_t allocated_pages[4];

static void *alloc_pages_exact(size_t size, unsigned flags)
{
    assert(flags == 0);
    return calloc(1, size);
}
static uintptr_t virt_to_phys(void *ptr) { return (uintptr_t)ptr; }
static int bridge_handle_map_get(const void *map, size_t count, u64 handle)
{
    assert(map && count && handle);
    return 0;
}
static void bridge_gpu_set_bar0(int index, u64 bar0) { assert(index == 0 && bar0); }

static u32 nv_rs_uvm_iface_channel_allocate(u64 tsg, const UvmGpuChannelAllocParams *params,
                                           u64 userd_phys, u64 gpfifo_phys, u64 gpfifo_bytes,
                                           u64 *channel, u32 *runlist, u32 *chid, u64 *bar0)
{
    assert(tsg == 1 && params->numGpFifoEntries == 1024);
    assert(userd_phys && gpfifo_phys && gpfifo_bytes == 8192 && runlist && chid && bar0);
    allocated_pages[0] = userd_phys;
    allocated_pages[1] = PAGE_SIZE;
    allocated_pages[2] = gpfifo_phys;
    allocated_pages[3] = gpfifo_bytes;
    *channel = allocate_handle;
    return allocate_status;
}

static void kvfree(void *ptr) { free(ptr); }
static void free_pages_exact(void *ptr, size_t size)
{
    assert(size == 4096 || size == 8192);
    ++page_frees;
    free(ptr);
}

static u32 nv_rs_uvm_iface_retain_channel_pages(u64 handle, size_t userd_cpu, size_t userd_size,
                                               size_t gpfifo_cpu, size_t gpfifo_size)
{
    assert(!g_bridge_lock);
    if (handle != tracked_handle || channel_state == CHANNEL_MISSING) {
        free_pages_exact((void *)userd_cpu, userd_size);
        free_pages_exact((void *)gpfifo_cpu, gpfifo_size);
        return NV_OK;
    }
    assert(handoffs < ARRAY_SIZE(handed_pages));
    handed_handle[handoffs] = handle;
    handed_pages[handoffs][0] = userd_cpu;
    handed_pages[handoffs][1] = userd_size;
    handed_pages[handoffs][2] = gpfifo_cpu;
    handed_pages[handoffs++][3] = gpfifo_size;
    return NV_OK;
}

static void nv_rs_uvm_iface_release_session_completions(void)
{
    assert(!g_bridge_lock && page_frees == 3 && handoffs == 1);
    ++release_calls;
}

static u32 nv_rs_uvm_iface_filter_live_channels(const u64 *handles, size_t count, u8 *live_out)
{
    ++filter_calls;
    if (filter_failed)
        return NV_ERR_INVALID_STATE;
    for (size_t i = 0; i < count; ++i) {
        assert(handles[i] != 0);
        live_out[i] = handles[i] == tracked_handle ? channel_state : CHANNEL_MISSING;
    }
    return NV_OK;
}

static u32 nv_rs_uvm_iface_channel_destroy(u64 channel)
{
    assert(channel == tracked_handle && channel_state == CHANNEL_ACTIVE);
    channel_state = CHANNEL_RETIRING;
    return NV_ERR_INVALID_STATE;
}

static u32 parent_destroy_outcome = CHANNEL_MISSING;

static u32 retire_parent(u64 parent)
{
    assert(parent == 1);
    channel_state = parent_destroy_outcome;
    return parent_destroy_outcome == CHANNEL_RETIRING ? NV_ERR_INVALID_STATE : NV_OK;
}

static void nv_rs_uvm_iface_memory_free(u64 vas, u64 va)
{
    (void)vas;
    (void)va;
    abort();
}

static u32 nv_rs_uvm_iface_tsg_destroy(u64 tsg) { return retire_parent(tsg); }
static u32 nv_rs_uvm_iface_address_space_destroy(u64 va) { return retire_parent(va); }
static void nv_rs_uvm_iface_device_destroy(u64 dev) { retire_parent(dev); }
static u32 nv_rs_uvm_iface_session_destroy(u64 session) { return retire_parent(session); }
"""
        main = r"""
static struct nv_rs_bridge_chan *publish_channel(u64 handle)
{
    struct nv_rs_bridge_chan *bc = bridge_chan_reserve();
    assert(bc && bc->used && bc->handle == 0);
    assert(!bc->pages.userd_cpu && !bc->pages.gpfifo_cpu);
    bc->pages = (struct nv_rs_bridge_chan_pages) {
        .userd_cpu   = malloc(4096),
        .userd_size  = 4096,
        .gpfifo_cpu  = malloc(8192),
        .gpfifo_size = 8192,
    };
    assert(bc->pages.userd_cpu && bc->pages.gpfifo_cpu);
    bc->handle = handle;
    return bc;
}

static void assert_handoff(unsigned index, u64 handle, struct nv_rs_bridge_chan_pages pages)
{
    assert(handed_handle[index] == handle);
    assert(handed_pages[index][0] == (size_t)pages.userd_cpu);
    assert(handed_pages[index][1] == pages.userd_size);
    assert(handed_pages[index][2] == (size_t)pages.gpfifo_cpu);
    assert(handed_pages[index][3] == pages.gpfifo_size);
}

static void assert_slot_cleared(const struct nv_rs_bridge_chan *bc)
{
    assert(!bc->used && bc->handle == 0);
    assert(!bc->pages.userd_cpu && !bc->pages.gpfifo_cpu);
    assert(!bc->pages.userd_size && !bc->pages.gpfifo_size);
}

static void destroy_session(uvmGpuSessionHandle session)
{
    u32 expected = parent_destroy_outcome == CHANNEL_RETIRING ? NV_ERR_INVALID_STATE : NV_OK;
    assert(nvUvmInterfaceSessionDestroy(session) == expected);
}

int main(void)
{
    void (*const destroy_parent[])(void *) = {
        nvUvmInterfaceTsgDestroy,
        nvUvmInterfaceAddressSpaceDestroy,
        nvUvmInterfaceDeviceDestroy,
        destroy_session,
    };
    void *parent = (void *)(uintptr_t)1;

    tracked_handle = 2;
    channel_state = CHANNEL_ACTIVE;
    struct nv_rs_bridge_chan *bc = publish_channel(tracked_handle);
    struct nv_rs_bridge_chan_pages retiring_pages = bc->pages;
    bridge_chan_handoff_retiring();
    assert(NV_RS_BRIDGE_CHANNEL_ACTIVE == (int)CHANNEL_ACTIVE);
    assert(filter_calls == 1 && handoffs == 0 && page_frees == 0);
    assert(bc->used && bc->handle == tracked_handle);
    nvUvmInterfaceChannelDestroy((void *)(uintptr_t)tracked_handle);
    assert(filter_calls == 2 && handoffs == 1 && page_frees == 0);
    assert_handoff(0, tracked_handle, retiring_pages);
    assert_slot_cleared(bc);
    bridge_chan_free_pages(retiring_pages);

    parent_destroy_outcome = CHANNEL_MISSING;
    for (size_t i = 0; i < ARRAY_SIZE(destroy_parent); ++i) {
        channel_state = CHANNEL_ACTIVE;
        bc = publish_channel(tracked_handle);
        page_frees = filter_calls = handoffs = 0;
        destroy_parent[i](parent);
        assert(filter_calls == 1 && handoffs == 0 && page_frees == 2);
        assert_slot_cleared(bc);
    }

    parent_destroy_outcome = CHANNEL_RETIRING;
    for (size_t i = 0; i < ARRAY_SIZE(destroy_parent); ++i) {
        channel_state = CHANNEL_ACTIVE;
        bc = publish_channel(tracked_handle);
        struct nv_rs_bridge_chan_pages retiring_pages = bc->pages;
        page_frees = filter_calls = handoffs = 0;
        destroy_parent[i](parent);
        assert(filter_calls == 1 && handoffs == 1 && page_frees == 0);
        assert_handoff(0, tracked_handle, retiring_pages);
        assert_slot_cleared(bc);
        bridge_chan_free_pages(retiring_pages);
    }
    parent_destroy_outcome = CHANNEL_MISSING;

    for (unsigned i = 0; i < 3; ++i) {
        const UvmGpuChannelAllocParams params = { .numGpFifoEntries = 1024 };
        UvmGpuChannelInfo info = { .hwChannelId = 99 };
        uvmGpuChannelHandle channel = (void *)(uintptr_t)99;

        allocate_handle = i == 0 ? 0 : tracked_handle;
        channel_state = i == 2 ? CHANNEL_RETIRING : CHANNEL_MISSING;
        page_frees = filter_calls = handoffs = 0;
        assert(nvUvmInterfaceChannelAllocate(parent, &params, &channel, &info) == NV_ERR_INVALID_STATE);
        assert(channel == (void *)(uintptr_t)99 && info.hwChannelId == 99);
        assert(filter_calls == 0);
        assert_slot_cleared(&g_bridge_chans[0]);
        if (channel_state == CHANNEL_RETIRING) {
            assert(handoffs == 1 && handed_handle[0] == allocate_handle && page_frees == 0);
            assert(memcmp(handed_pages[0], allocated_pages, sizeof(allocated_pages)) == 0);
            free_pages_exact((void *)handed_pages[0][0], handed_pages[0][1]);
            free_pages_exact((void *)handed_pages[0][2], handed_pages[0][3]);
        } else {
            assert(handoffs == 0);
        }
        assert(page_frees == 2);
    }

    const UvmGpuChannelAllocParams params = { .numGpFifoEntries = 1024 };
    UvmGpuChannelInfo info = {};
    uvmGpuChannelHandle channel = NULL;
    channel_state = CHANNEL_ACTIVE;
    struct nv_rs_bridge_chan *live_slot = publish_channel(tracked_handle);
    struct nv_rs_bridge_chan *retired_slot = publish_channel(3);
    for (size_t i = 2; i < ARRAY_SIZE(g_bridge_chans); ++i)
        assert(bridge_chan_reserve() == &g_bridge_chans[i]);
    assert(bridge_chan_reserve() == NULL);
    allocate_handle = 4;
    allocate_status = NV_OK;
    page_frees = filter_calls = 0;
    assert(nvUvmInterfaceChannelAllocate(parent, &params, &channel, &info) == NV_OK);
    assert(channel == (void *)(uintptr_t)4);
    assert(filter_calls == 1 && page_frees == 2);
    assert(live_slot->used && live_slot->handle == tracked_handle);
    assert(retired_slot->used && retired_slot->handle == 4);
    for (size_t i = 2; i < ARRAY_SIZE(g_bridge_chans); ++i)
        assert(g_bridge_chans[i].used && g_bridge_chans[i].handle == 0);
    bridge_chan_free(tracked_handle);
    bridge_chan_free(4);
    memset(g_bridge_chans, 0, sizeof(g_bridge_chans));

    for (unsigned i = 0; i < 2; ++i) {
        channel_state = CHANNEL_ACTIVE;
        filter_failed = i != 0;
        struct nv_rs_bridge_chan *live = publish_channel(tracked_handle);
        struct nv_rs_bridge_chan *reserved = bridge_chan_reserve();
        struct nv_rs_bridge_chan *dead = publish_channel(3);
        reserved->pages.userd_cpu = malloc(4096);
        reserved->pages.userd_size = 4096;
        assert(reserved->pages.userd_cpu);
        struct nv_rs_bridge_chan_pages live_pages = live->pages;
        assert(reserved && reserved->used && reserved->handle == 0);
        page_frees = filter_calls = handoffs = release_calls = 0;

        nv_rs_uvm_bridge_exit();
        assert(filter_calls == 1 && release_calls == 1);
        assert(page_frees == 3 && handoffs == 1);
        assert_handoff(0, tracked_handle, live_pages);
        assert_slot_cleared(live);
        assert_slot_cleared(reserved);
        assert_slot_cleared(dead);

        bridge_chan_free_pages(live_pages);
    }
}
"""
        self.run_bridge_fixture(items, fixture, main)


if __name__ == "__main__":
    unittest.main()
