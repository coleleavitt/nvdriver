"""Host C test of `nv_rs_rmapi_profiling_ctrl` in kernel-open/nvidia/rmapi_node.c.

The control that clears the NVLink error counters (0x20803051) is not a profiling control:
stock 580.178.04 refuses it to a caller without administrator rights.
"""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "kernel-open/nvidia/rmapi_node.c").read_text()


class ProfilingControls(unittest.TestCase):
    def test_clearing_nvlink_counters_needs_an_administrator(self):
        body = re.search(
            r"^static bool nv_rs_rmapi_profiling_ctrl\(u32 cmd\)\n\{.*?^\}\n", SOURCE, re.M | re.S
        )
        self.assertIsNotNone(body)
        self.assertRegex(
            SOURCE,
            r"if \(nv_rs_rmapi_profiling_ctrl\(\*\(u32 \*\)\(top \+ 8\)\)\)\s+admin = true;",
        )
        program = (
            "#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
            "typedef uint32_t u32;\n" + body[0] + "int main(int c, char **v) {\n"
            "    for (int i = 1; i < c; i++)\n"
            "        putchar(nv_rs_rmapi_profiling_ctrl(strtoul(v[i], 0, 16)) ? '1' : '0');\n"
            "    return 0;\n}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "t.c").write_text(program)
            subprocess.run(
                ["cc", "-Wall", "-Werror", "-o", path / "t", path / "t.c"], check=True, timeout=60
            )
            # clear counters; a profiler object; an unrelated control
            commands = ["20803051", "b0cc0101", "20801201"]
            out = subprocess.run(
                [path / "t", *commands], check=True, capture_output=True, text=True, timeout=60
            )
        self.assertEqual(out.stdout, "010")


if __name__ == "__main__":
    unittest.main()
