"""Offline behavioral check for BAR1 WC 64-bit batched PTE writes/zeros.

Extracts `nv_rs_pci_write_pte64`, `nv_rs_pci_bar1_wc_write64_common`,
`nv_rs_pci_bar1_wc_write64`, `nv_rs_pci_bar1_wc_write64_batch`, and
`nv_rs_pci_bar1_wc_zero64_batch` directly from `kernel-open/nvidia/pci_adapter.c`,
compiles them against instrumented MMIO/WC-flush stubs (both `CONFIG_64BIT`
atomic 64-bit `writeq_relaxed` and 32-bit `writel_relaxed` fallback paths),
and verifies empty no-ops, error/bounds rejection, exact-boundary stores,
stride/value integrity, and a single trailing WC flush per batch.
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

static unsigned int g_writeq_calls;
static unsigned int g_writel_calls;
static unsigned int g_flush_calls;
static unsigned int g_stores_before_last_flush;
static unsigned int g_total_stores;
static int g_last_op; /* 1 = store, 2 = flush */

static void reset_counters(void)
{
    g_writeq_calls = 0;
    g_writel_calls = 0;
    g_flush_calls = 0;
    g_stores_before_last_flush = 0;
    g_total_stores = 0;
    g_last_op = 0;
}

static void __attribute__((unused)) writeq_relaxed(u64 val, void __iomem *dst)
{
    memcpy(dst, &val, sizeof(val));
    g_writeq_calls++;
    g_total_stores++;
    g_last_op = 1;
}

static void __attribute__((unused)) writel_relaxed(u32 val, void __iomem *dst)
{
    memcpy(dst, &val, sizeof(val));
    g_writel_calls++;
    g_total_stores++;
    g_last_op = 1;
}

static void nv_rs_pci_context_wc_flush(void)
{
    g_flush_calls++;
    g_stores_before_last_flush = g_total_stores;
    g_last_op = 2;
}

/* PRODUCTION_SLICE */

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main(void)
{
    /* Guard sentinels before and after the 8-entry (64-byte) mapped window. */
    const u64 GUARD = 0xfeedfacecafebeefULL;
    const u64 INIT = 0x5555aaaa12345678ULL;
    u64 backing[10];
    struct nv_rs_pci pci;
    const u64 vals[4] = {
        0x11110001aaaa0001ULL,
        0x22220002bbbb0002ULL,
        0x33330003cccc0003ULL,
        0x44440004dddd0004ULL,
    };
    const u64 boundary_vals[2] = {
        0x8888777766665555ULL,
        0x9999aaaabbbbccccULL,
    };
    int rc;

    for (int i = 0; i < 10; i++)
        backing[i] = INIT;
    backing[0] = GUARD;
    backing[9] = GUARD;

    pci.bar1_wc = &backing[1];
    pci.bar1_wc_length = 8 * sizeof(u64); /* 64 bytes */
    pci.removed = false;

    /* 1. Empty batches succeed with zero stores and zero flushes. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_write64_batch(&pci, 0, vals, 0);
    CHECK(rc == 0, "empty write64_batch must return 0");
    CHECK(g_total_stores == 0 && g_flush_calls == 0, "empty write64_batch must not store/flush");

    rc = nv_rs_pci_bar1_wc_zero64_batch(&pci, 0, 0);
    CHECK(rc == 0, "empty zero64_batch must return 0");
    CHECK(g_total_stores == 0 && g_flush_calls == 0, "empty zero64_batch must not store/flush");

    /* 2. Null, unaligned, removed, unmapped, and out-of-range inputs fail cleanly. */
    CHECK(nv_rs_pci_bar1_wc_write64_batch(NULL, 0, vals, 1) == -EINVAL, "NULL pci");
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 0, NULL, 1) == -EINVAL, "NULL vals");
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 0, NULL, 0) == -EINVAL, "NULL vals count 0");
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 4, vals, 1) == -EINVAL, "unaligned write");
    CHECK(nv_rs_pci_bar1_wc_zero64_batch(&pci, 4, 1) == -EINVAL, "unaligned zero");

    pci.removed = true;
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 0, vals, 1) == -ENODEV, "removed pci");
    CHECK(nv_rs_pci_bar1_wc_zero64_batch(&pci, 0, 1) == -ENODEV, "removed pci zero");
    pci.removed = false;

    pci.bar1_wc = NULL;
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 0, vals, 1) == -ENODEV, "unmapped bar1_wc");
    pci.bar1_wc = &backing[1];

    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 64, vals, 1) == -ERANGE, "at end");
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 72, vals, 1) == -ERANGE, "past end");
    CHECK(nv_rs_pci_bar1_wc_write64_batch(&pci, 48, vals, 4) == -ERANGE, "partial OOB write");
    CHECK(nv_rs_pci_bar1_wc_zero64_batch(&pci, 56, 2) == -ERANGE, "partial OOB zero");
    CHECK(nv_rs_pci_bar1_wc_zero64_batch(&pci, 0, UINT32_MAX) == -ERANGE, "u32 max overflow");
    CHECK(g_total_stores == 0 && g_flush_calls == 0, "rejected calls must not store/flush");
    for (int i = 1; i <= 8; i++)
        CHECK(backing[i] == INIT, "rejected calls must not modify window");

    /* 3. Multi-entry write64_batch writes exact strides/values with ONE trailing flush. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_write64_batch(&pci, 16, vals, 4);
    CHECK(rc == 0, "multi-entry write64_batch");
    CHECK(backing[1] == INIT && backing[2] == INIT, "prefix untouched");
    for (int i = 0; i < 4; i++)
        CHECK(backing[3 + i] == vals[i], "multi-entry values match");
    CHECK(backing[7] == INIT && backing[8] == INIT, "suffix untouched");
    CHECK(g_flush_calls == 1, "write64_batch must flush exactly once");
    CHECK(g_last_op == 2, "flush must be trailing");
#ifdef CONFIG_64BIT
    CHECK(g_writeq_calls == 4 && g_writel_calls == 0, "64-bit path uses 4 writeq_relaxed");
    CHECK(g_stores_before_last_flush == 4, "flush happens after all 4 stores");
#else
    CHECK(g_writeq_calls == 0 && g_writel_calls == 8, "32-bit path uses 8 writel_relaxed");
    CHECK(g_stores_before_last_flush == 8, "flush happens after all 8 DWORD stores");
#endif

    /* 4. Multi-entry zero64_batch clears only targeted entries with ONE trailing flush. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_zero64_batch(&pci, 24, 2);
    CHECK(rc == 0, "multi-entry zero64_batch");
    CHECK(backing[3] == vals[0], "left neighbor preserved");
    CHECK(backing[4] == 0 && backing[5] == 0, "targeted slice zeroed");
    CHECK(backing[6] == vals[3], "right neighbor preserved");
    CHECK(g_flush_calls == 1 && g_last_op == 2, "zero64_batch single trailing flush");
#ifdef CONFIG_64BIT
    CHECK(g_writeq_calls == 2 && g_writel_calls == 0, "64-bit zero uses 2 writeq_relaxed");
    CHECK(g_stores_before_last_flush == 2, "flush after 2 zero stores");
#else
    CHECK(g_writeq_calls == 0 && g_writel_calls == 4, "32-bit zero uses 4 writel_relaxed");
    CHECK(g_stores_before_last_flush == 4, "flush after 4 DWORD zero stores");
#endif

    /* 5. Exact end-of-window boundary succeeds without touching trailing guard. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_write64_batch(&pci, 48, boundary_vals, 2);
    CHECK(rc == 0, "exact boundary write64_batch");
    CHECK(backing[7] == boundary_vals[0] && backing[8] == boundary_vals[1], "boundary values");
    CHECK(backing[0] == GUARD && backing[9] == GUARD, "guards untouched");
    CHECK(g_flush_calls == 1 && g_last_op == 2, "boundary single trailing flush");

    /* 6. Scalar write64 writes one entry and flushes once. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_write64(&pci, 0, 0x0123456789abcdefULL);
    CHECK(rc == 0, "scalar write64");
    CHECK(backing[1] == 0x0123456789abcdefULL, "scalar value");
    CHECK(g_flush_calls == 1 && g_last_op == 2, "scalar single trailing flush");
#ifdef CONFIG_64BIT
    CHECK(g_writeq_calls == 1 && g_writel_calls == 0, "scalar 64-bit store count");
#else
    CHECK(g_writeq_calls == 0 && g_writel_calls == 2, "scalar 32-bit store count");
#endif

    /* 7. Exact boundary zero64_batch clears the final two entries cleanly. */
    reset_counters();
    rc = nv_rs_pci_bar1_wc_zero64_batch(&pci, 48, 2);
    CHECK(rc == 0, "exact boundary zero64_batch");
    CHECK(backing[7] == 0 && backing[8] == 0, "boundary cleared");
    CHECK(backing[0] == GUARD && backing[9] == GUARD, "guards still untouched");
    CHECK(g_flush_calls == 1 && g_last_op == 2, "boundary zero single trailing flush");

    return 0;
}
"""


class PciBar1WcWrite64BatchTests(unittest.TestCase):
    def _extract_production_slice(self) -> str:
        text = SOURCE.read_text(encoding="utf-8")
        match = re.search(
            r"^static inline void nv_rs_pci_write_pte64\(.*?"
            r"^int nv_rs_pci_bar1_wc_zero64_batch\(.*?^\}",
            text,
            re.M | re.S,
        )
        self.assertIsNotNone(match, "failed to extract BAR1 WC write64 batch helpers")
        return match.group(0)

    def test_production_bar1_wc_write64_batch_64bit_and_32bit(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("no C compiler")
        harness = HARNESS.replace("/* PRODUCTION_SLICE */", self._extract_production_slice())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bar1_wc_batch.c"
            source.write_text(harness, encoding="utf-8")
            for label, extra_flags in (
                ("config_64bit", ["-DCONFIG_64BIT"]),
                ("fallback_32bit", []),
            ):
                with self.subTest(mode=label):
                    binary = Path(directory) / f"bar1_wc_batch_{label}"
                    subprocess.run(
                        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", *extra_flags, source, "-o", binary],
                        check=True,
                    )
                    run_probe(binary, f"pci_bar1_wc_write64_batch ({label})")


if __name__ == "__main__":
    unittest.main()
