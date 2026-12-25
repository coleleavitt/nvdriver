"""Offline behavioral check for the BAR1 WC block read (`nv_rs_pci_bar1_wc_read_block`).

Extracts the function from `kernel-open/nvidia/pci_adapter.c`, compiles it against instrumented `memcpy_fromio`
and `readl` stubs (the kernel build and the `NV_RS_PCI_HOST_FIXTURE` build), and checks argument and bounds
refusals, empty reads, the copied values at the end of the window, and that the kernel build makes one copy.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_VM_TESTS = str(ROOT / "tests/vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import run_probe  # noqa: E402
SOURCE = ROOT / "kernel-open/nvidia/pci_adapter.c"

HARNESS = r"""
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;
#define __iomem

struct nv_rs_pci {
    void __iomem *bar1_wc;
    u64 bar1_wc_length;
    bool removed;
};

static bool nv_rs_pci_is_removed(const struct nv_rs_pci *p)
{
    return p->removed;
}

static unsigned int g_copies;
static size_t g_copied_bytes;
static unsigned int g_readl_calls;

__attribute__((unused)) static void memcpy_fromio(void *to, const volatile void __iomem *from, size_t n)
{
    g_copies++;
    g_copied_bytes += n;
    memcpy(to, (const void *)from, n);
}

__attribute__((unused)) static u32 readl(const volatile void __iomem *addr)
{
    u32 v;
    g_readl_calls++;
    memcpy(&v, (const void *)addr, sizeof v);
    return v;
}

/* PRODUCTION_SLICE */

#define WORDS 64u

static int fail(const char *what)
{
    fprintf(stderr, "%s (copies %u, bytes %zu, readl %u)\n", what, g_copies, g_copied_bytes, g_readl_calls);
    return 1;
}

static void reset(void)
{
    g_copies = 0;
    g_copied_bytes = 0;
    g_readl_calls = 0;
}

int main(void)
{
    static u64 window[WORDS];
    u64 out[9];
    struct nv_rs_pci p = { window, sizeof window, false };
    u32 i;

    for (i = 0; i < WORDS; i++)
        window[i] = 0x1111000000000000ULL * (i & 0xf) + 0x0000000100000001ULL * i;

    /* 1. Bad arguments and a gone device are refused before any read. */
    reset();
    if (nv_rs_pci_bar1_wc_read_block(NULL, 0, out, 1) != -EINVAL) return fail("null pci");
    if (nv_rs_pci_bar1_wc_read_block(&p, 0, NULL, 1) != -EINVAL) return fail("null vals");
    if (nv_rs_pci_bar1_wc_read_block(&p, 4, out, 1) != -EINVAL) return fail("unaligned offset");
    p.removed = true;
    if (nv_rs_pci_bar1_wc_read_block(&p, 0, out, 1) != -ENODEV) return fail("removed");
    p.removed = false;
    p.bar1_wc = NULL;
    if (nv_rs_pci_bar1_wc_read_block(&p, 0, out, 1) != -ENODEV) return fail("no window");
    p.bar1_wc = window;
    if (g_copies || g_readl_calls) return fail("refusals read");

    /* 2. An empty read succeeds without reading. */
    if (nv_rs_pci_bar1_wc_read_block(&p, 0, out, 0) != 0 || g_copies || g_readl_calls) return fail("empty read");

    /* 3. Reads past the window are refused. */
    if (nv_rs_pci_bar1_wc_read_block(&p, sizeof window + 8, out, 1) != -ERANGE) return fail("offset past end");
    if (nv_rs_pci_bar1_wc_read_block(&p, sizeof window - 8 * 8, out, 9) != -ERANGE) return fail("count past end");
    if (g_copies || g_readl_calls) return fail("range refusals read");

    /* 4. The last nine words of the window come back in order, and nothing after them is touched. */
    out[8] = 0;
    memset(out, 0xa5, sizeof out);
    if (nv_rs_pci_bar1_wc_read_block(&p, sizeof window - 8 * 8, out, 8) != 0) return fail("end read");
    for (i = 0; i < 8; i++)
        if (out[i] != window[WORDS - 8 + i]) return fail("end read value");
    if (out[8] != 0xa5a5a5a5a5a5a5a5ULL) return fail("wrote past count");
#ifdef NV_RS_PCI_HOST_FIXTURE
    if (g_copies || g_readl_calls != 16) return fail("fixture reads");
#else
    if (g_copies != 1 || g_copied_bytes != 64 || g_readl_calls) return fail("one copy");
#endif
    return 0;
}
"""


class PciBar1WcReadBlockTests(unittest.TestCase):
    def _extract_production_slice(self) -> str:
        text = SOURCE.read_text(encoding="utf-8")
        match = re.search(r"^int nv_rs_pci_bar1_wc_read_block\(.*?^\}", text, re.M | re.S)
        self.assertIsNotNone(match, "failed to extract nv_rs_pci_bar1_wc_read_block")
        return match.group(0)

    def test_production_bar1_wc_read_block_kernel_and_fixture(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("no C compiler")
        harness = HARNESS.replace("/* PRODUCTION_SLICE */", self._extract_production_slice())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bar1_wc_read_block.c"
            source.write_text(harness, encoding="utf-8")
            for label, extra_flags in (("kernel", []), ("host_fixture", ["-DNV_RS_PCI_HOST_FIXTURE"])):
                with self.subTest(mode=label):
                    binary = Path(directory) / f"bar1_wc_read_block_{label}"
                    subprocess.run(
                        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", *extra_flags, source, "-o", binary],
                        check=True,
                    )
                    run_probe(binary, f"pci_bar1_wc_read_block ({label})")


if __name__ == "__main__":
    unittest.main()
