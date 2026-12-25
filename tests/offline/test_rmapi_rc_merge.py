"""The deferred RC ring's merge of requests for one instance (kernel-open/nvidia/rmapi_node.c).

An Xid 31 request is one Pascal MMU fault record (VA_HI:VA_LO in ex_mask:detail, INFO in
warp_esr), so merging keeps the first record whole: OR-ing the address words of two faults would
report an address neither had. The other Xids keep their merge rules.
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
SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
/* REQ */
/* MERGE */
static int check(const char *what, struct nv_rs_pgraph_rc_req s, u32 ex, u32 det, u32 esr)
{
    if (s.ex_mask == ex && s.detail == det && s.warp_esr == esr)
        return 0;
    printf("%s: got %x %x %x want %x %x %x\n", what, s.ex_mask, s.detail, s.warp_esr, ex, det, esr);
    return 1;
}
int main(void)
{
    int bad = 0;
    struct nv_rs_pgraph_rc_req mmu = { .xid_code = 31, .ex_mask = 1, .detail = 0x4000, .warp_esr = 0x80 };
    nv_rs_pgraph_rc_merge_slot(&mmu, 2, 0x8000, 0x10100);
    bad |= check("xid31 keeps the first fault", mmu, 1, 0x4000, 0x80);
    struct nv_rs_pgraph_rc_req gr = { .xid_code = 13, .ex_mask = 1, .detail = 0, .warp_esr = 0 };
    nv_rs_pgraph_rc_merge_slot(&gr, 2, 0x55, 0x66);
    bad |= check("xid13 ORs the mask, fills empty words", gr, 3, 0x55, 0x66);
    struct nv_rs_pgraph_rc_req ecc = { .xid_code = 32, .ex_mask = 1, .detail = 1, .warp_esr = 1 };
    nv_rs_pgraph_rc_merge_slot(&ecc, 2, 2, 2);
    bad |= check("xid32 ORs every word", ecc, 3, 3, 3);
    return bad;
}
"""


class RcMergeTests(unittest.TestCase):
    def test_merge_rules(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("no C compiler")
        text = SOURCE.read_text()
        req = re.search(r"^struct nv_rs_pgraph_rc_req \{.*?^\};", text, re.M | re.S)
        merge = re.search(r"^static void nv_rs_pgraph_rc_merge_slot\(.*?^\}", text, re.M | re.S)
        self.assertIsNotNone(req)
        self.assertIsNotNone(merge)
        harness = HARNESS.replace("/* REQ */", req.group()).replace("/* MERGE */", merge.group())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "merge.c"
            binary = Path(directory) / "merge"
            source.write_text(harness)
            subprocess.run([cc, "-std=c11", "-Wall", "-Werror", source, "-o", binary], check=True)
            run_probe(binary, "rmapi_rc_merge")


if __name__ == "__main__":
    unittest.main()
