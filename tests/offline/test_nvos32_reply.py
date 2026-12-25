"""Exercise the NVOS32 reply pin before RM publishes an allocation."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_VM_TESTS = str(Path(__file__).resolve().parents[1] / "vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import cc_cmd, run_probe  # noqa: E402


SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia/rmapi_node.c"


class DescriptorReply(unittest.TestCase):
    def test_rejected_import_does_not_require_pinnable_reply(self):
        text = SOURCE.read_text()
        begin = text.index("        pp.status = nv_rs_rmapi_os_lock_user_pages", text.index("static long nv_rs_rmapi_ioctl("))
        end = text.index("\n    }", begin)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "admission"
            subprocess.run(
                [*cc_cmd(), "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                check=True, text=True, input=ADMISSION.replace("ADMIT", text[begin:end]),
            )
            run_probe(exe, "nvos32_reply_admission")

    def test_copy_across_pages_and_partial_pin(self):
        text = SOURCE.read_text()
        begin = text.index("struct nv_rs_desc_reply {")
        end = text.index("\n}\n", text.index("static bool nv_rs_desc_reply_copy(", begin)) + 3
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "reply"
            subprocess.run(
                [*cc_cmd(), "-Wall", "-Werror", "-x", "c", "-", "-o", str(exe)],
                check=True, text=True, input=FIXTURE.replace("HELPERS", text[begin:end]),
            )
            run_probe(exe, "nvos32_reply_copy")


FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <string.h>
typedef unsigned char u8;
#define __user
#define PAGE_SIZE 4096UL
#define PAGE_MASK (~(PAGE_SIZE - 1))
#define FOLL_WRITE 1
#define access_ok(ptr, size) ((ptr) != NULL)
#define offset_in_page(ptr) ((ptr) & ~PAGE_MASK)
#define DIV_ROUND_UP(x, n) (((x) + (n) - 1) / (n))
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (a) : (b))
struct page { u8 data[PAGE_SIZE]; };
static struct page mem[2], replacement;
static int remap = -1, dirty_count;
static long available, pins;
static int lock_depth;
#define mmap_read_lock(mm) do { assert(lock_depth == 0); ++lock_depth; } while (0)
#define mmap_read_unlock(mm) do { assert(lock_depth == 1); --lock_depth; } while (0)
static long nv_rs_pin_user_pages(unsigned long start, unsigned count, int flags, struct page **pages)
{
    assert(lock_depth == 1);
    assert(flags == FOLL_WRITE && start == PAGE_SIZE && count <= 2);
    if (available < 0)
        return available;
    long got = available < count ? available : count;
    pins += got;
    for (int i = 0; i < got; i++)
        pages[i] = i == remap ? &replacement : &mem[i];
    return got;
}
static void unpin_user_pages(struct page **pages, unsigned count)
{
    assert(!lock_depth);
    assert(pages[0] && pins >= count);
    pins -= count;
}
static bool discard;
static long copy_to_user_nofault(void *user, const void *src, size_t n)
{
    size_t offset = (unsigned long)user & ~PAGE_MASK;
    size_t first = min_t(size_t, n, PAGE_SIZE - offset);
    assert(lock_depth == 1);
    if (discard)
        return -EFAULT;
    memcpy(mem[0].data + offset, src, first);
    if (n > first)
        memcpy(mem[1].data, (const u8 *)src + first, n - first);
    dirty_count++;
    return 0;
}
HELPERS
int main(void)
{
    struct nv_rs_desc_reply out = {0};
    u8 block[0xb8];
    memset(block, 0x5a, sizeof(block));
    void *cross = (void *)(2 * PAGE_SIZE - 4);
    for (available = -1; available < 2; available++) {
        assert(nv_rs_desc_reply_pin(&out, cross, sizeof(block)) == -EFAULT);
        assert(!lock_depth && !pins && !out.count);
    }
    assert(nv_rs_desc_reply_pin(&out, cross, sizeof(block)) == 0 && out.count == 2);
    assert(nv_rs_desc_reply_copy(&out, cross, block, sizeof(block)));
    assert(!pins && !out.count);
    assert(!memcmp(mem[0].data + PAGE_SIZE - 4, block, 4));
    assert(!memcmp(mem[1].data, block + 4, sizeof(block) - 4));
    assert(!mem[0].data[PAGE_SIZE - 5] && !mem[1].data[sizeof(block) - 4]);
    assert(nv_rs_desc_reply_pin(&out, (void *)PAGE_SIZE, sizeof(block)) == 0 && out.count == 1);
    assert(nv_rs_desc_reply_copy(&out, (void *)PAGE_SIZE, block, sizeof(block)));
    assert(!memcmp(mem[0].data, block, sizeof(block)) && !pins && !out.count);
    assert(dirty_count == 2);
    memset(mem, 0, sizeof(mem));
    assert(!nv_rs_desc_reply_pin(&out, cross, sizeof(block)));
    discard = true;
    assert(!nv_rs_desc_reply_copy(&out, cross, block, sizeof(block)));
    assert(!lock_depth && !pins && !out.count && dirty_count == 2);
    discard = false;
    for (int fault = -2; fault < 2; fault++) {
        available = 2;
        remap = -1;
        assert(!nv_rs_desc_reply_pin(&out, cross, sizeof(block)));
        if (fault < 0)
            available = fault == -2 ? -EFAULT : 1;
        else
            remap = fault;
        assert(!nv_rs_desc_reply_copy(&out, cross, block, sizeof(block)));
        assert(!lock_depth && !pins && !out.count && dirty_count == 2);
        assert(!mem[0].data[PAGE_SIZE - 4] && !mem[1].data[0] && !replacement.data[0]);
    }
    return 0;
}
"""

ADMISSION = r"""
#include <assert.h>
#define NV_RS_STATUS_INVALID_ADDRESS 0x1e
struct { int command, size; } request;
struct { int address, pages, writable, token, status; } pp;
static int desc_reply, user, backing_status, reply_status, reply_calls;
static int nv_rs_rmapi_os_lock_user_pages(int a, int p, int w, int *token)
{
    *token = backing_status ? 0 : 123;
    return backing_status;
}
static int nv_rs_desc_reply_pin(int *reply, int user, int size)
{
    ++reply_calls;
    return reply_status;
}
static void admit(void)
{
ADMIT
}
int main(void)
{
    request.command = 0x4a;
    reply_status = -1;
    backing_status = 0x51;
    admit();
    assert(pp.status == 0x51 && !reply_calls && !pp.token);
    backing_status = 0;
    admit();
    assert(pp.status == NV_RS_STATUS_INVALID_ADDRESS && reply_calls == 1);
    /* A refused reply leaves the token owned by ioctl cleanup, not RM. */
    assert(pp.token == 123);
    reply_status = 0;
    admit();
    assert(!pp.status && reply_calls == 2 && pp.token == 123);
    request.command = 0x27;
    admit();
    assert(!pp.status && reply_calls == 2);
    return 0;
}
"""

if __name__ == "__main__":
    unittest.main()
