"""Offline check of /proc/driver/nvidia/gpus/<bdf>/information UUID reporting.

Compiles nv_rs_proc_gpu_info_show directly from kernel-open/nvidia/rmapi_node.c
against mock kernel helpers and verifies that before first open (when
nv_rs_rmapi_gpu_uuid returns 0) it prints the stock placeholder
`GPU-????????-????-????-????-????????????` rather than synthesizing a
temporary UUID that changes on first open (Refs #1812).
"""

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
SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"


FIXTURE = r"""
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef struct { int counter; } atomic_t;
#define atomic_read(a) ((a)->counter)
#define spin_lock_irqsave(lock, flags) ((void)(lock), (flags) = 0)
#define spin_unlock_irqrestore(lock, flags) ((void)(lock), (void)(flags))
#define mutex_unlock(lock) ((void)(lock))

static unsigned int hweight64(u64 w)
{
    unsigned int c = 0;
    while (w) {
        c += (unsigned int)(w & 1ULL);
        w >>= 1;
    }
    return c;
}

struct pci_dev {
    u16 vendor;
    u16 device;
    u16 subsystem_vendor;
    u16 subsystem_device;
    u32 irq;
    u64 dma_mask;
    bool pcie;
};
static bool pci_is_pcie(struct pci_dev *pdev) { return pdev->pcie; }

struct nv_rs_rmapi_gpu_node {
    bool live;
    bool is_platform;
    struct pci_dev *pdev;
    u16 device_id;
    u32 irq;
    u8 dma_bits;
    u32 gpu_id;
    int minor_index;
    atomic_t tensor_fp32_rate;
    char bdf[32];
};

static int nv_rs_rmapi_gpu_dev_lock;
static int nv_rs_rmapi_lock;
static void *nv_rs_rmapi_state = (void *)1;
static void nv_rs_rmapi_lock_acquire(void) {}

static bool mock_have_uuid;
static u8 mock_uuid[16] = {
    0x15, 0x75, 0x0d, 0xb7, 0xbd, 0xde, 0x09, 0xd3,
    0x6b, 0xba, 0x01, 0xfd, 0x90, 0x85, 0xa3, 0x63,
};

static int nv_rs_rmapi_gpu_vbios_version(void *state, u32 gpu_id, u32 *rev, u32 *oem)
{
    (void)state;
    (void)gpu_id;
    (void)rev;
    (void)oem;
    return 0;
}

static int nv_rs_rmapi_gpu_uuid(void *state, u32 gpu_id, u8 *out_uuid)
{
    (void)state;
    (void)gpu_id;
    if (!mock_have_uuid)
        return 0;
    memcpy(out_uuid, mock_uuid, 16);
    return 1;
}

static const char *nv_rs_device_name(u16 did, u16 svid, u16 sdid, size_t *out_len)
{
    static const char name[] = "Tesla V100-SXM2-32GB";
    (void)did;
    (void)svid;
    (void)sdid;
    *out_len = sizeof(name) - 1;
    return name;
}

static bool nv_rs_live_pci_irq(void) { return true; }
static const char *nv_rs_tensor_fp32_rate_str(int rate) { (void)rate; return "stock"; }

struct seq_file { void *private; char buf[4096]; size_t len; };
static void seq_puts(struct seq_file *m, const char *s)
{
    size_t n = strlen(s);
    size_t avail = sizeof(m->buf) - m->len;
    if (n > avail)
        n = avail;
    memcpy(m->buf + m->len, s, n);
    m->len += n;
}
__attribute__((format(printf, 2, 3)))
static void seq_printf(struct seq_file *m, const char *fmt, ...)
{
    va_list ap;
    size_t avail = sizeof(m->buf) - m->len;
    int written;
    if (avail == 0)
        return;
    va_start(ap, fmt);
    written = vsnprintf(m->buf + m->len, avail, fmt, ap);
    va_end(ap);
    if (written > 0)
        m->len += (size_t)written < avail ? (size_t)written : (avail - 1);
}
"""

MAIN = r"""
static void show(struct nv_rs_rmapi_gpu_node *node)
{
    struct seq_file m = { .private = node };
    nv_rs_proc_gpu_info_show(&m, NULL);
    fwrite(m.buf, 1, m.len, stdout);
    fputs("\x1e", stdout);
}

int main(void)
{
    struct pci_dev pdev = {
        .vendor = 0x10de,
        .device = 0x1db5,
        .subsystem_vendor = 0x10de,
        .subsystem_device = 0x1249,
        .irq = 42,
        .dma_mask = (1ULL << 47) - 1ULL,
        .pcie = true,
    };
    struct nv_rs_rmapi_gpu_node node = {
        .live = true,
        .pdev = &pdev,
        .gpu_id = 0x00000100u,
        .minor_index = 0,
        .bdf = "0000:01:00.0",
    };

    /* 0: live PCI GPU before first open (RM has not populated hardware UUID yet) */
    mock_have_uuid = false;
    show(&node);

    /* 1: same GPU after first open (RM populated hardware UUID) */
    mock_have_uuid = true;
    show(&node);

    /* 2: removed / offline GPU */
    node.live = false;
    show(&node);
    return 0;
}
"""


def _extract_function(src: str, name: str) -> str:
    m = re.search(rf"^[^\n]*\b{re.escape(name)}\s*\([^\n]*\n\{{", src, re.M)
    if not m:
        raise AssertionError(f"function {name} not found in {SOURCE}")
    i = m.end() - 1
    depth = 0
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : i + 1]
        i += 1
    raise AssertionError(f"unterminated function {name} in {SOURCE}")


class ProcfsGpuInfoTests(unittest.TestCase):
    def test_uuid_placeholder_before_first_open_and_real_uuid_after(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        fn_src = _extract_function(src, "nv_rs_proc_gpu_info_show")
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "fixture.c"
            exe_path = Path(td) / "fixture"
            c_path.write_text(f"{FIXTURE}\n{fn_src}\n{MAIN}\n", encoding="utf-8")
            subprocess.run(
                [*cc_cmd(), "-Wall", "-Wextra", "-Werror", "-Wno-trigraphs", str(c_path), "-o", str(exe_path)],
                check=True,
            )
            out = run_probe(exe_path, "rmapi_procfs_gpu_info", capture_output=True, text=True).stdout

        blocks = [b for b in out.split("\x1e") if b]
        self.assertEqual(len(blocks), 3)

        self.assertIn("GPU UUID: \t GPU-????????-????-????-????-????????????\n", blocks[0])
        self.assertIn("GPU UUID: \t GPU-15750db7-bdde-09d3-6bba-01fd9085a363\n", blocks[1])
        self.assertIn("GPU UUID: \t GPU-????????-????-????-????-????????????\n", blocks[2])


if __name__ == "__main__":
    unittest.main()
