"""Run the kernel ACR unload and cleanup over the core unload with a scripted PMU."""

from pathlib import Path
import re
import unittest

if __package__:
    from ._pmu_bringup_harness import BRINGUP_RS, compile_and_run
else:
    from _pmu_bringup_harness import BRINGUP_RS, compile_and_run

TRAITS = ("RegisterIo", "clock_gating::Services", "flcn::Io", "acr_wpr_region::Services",
          "acr_load::Services", "inputs::FlushServices", "acr_unload::Services")
FUNCTIONS = ("error_code", "unsupported_code", "status_code", "log_regions", "run_unload",
             "unload_step", "cleanup")
BLOCKS = ("pub(crate) struct AcrIo<'a> {", "impl AcrIo<'_> {", "unsafe fn slice<'a>(",
          "unsafe fn unload_buffers<'a>(",
          *(f"impl {name} for AcrIo<'_> {{" for name in TRAITS),
          *(f"fn {name}(" for name in FUNCTIONS))
CONSTANTS = r"^(?:pub\(crate\) )?const (?:NOTE_|SERVICE_|PMU_|PCI_|PAGE|GRANTS)\w*: [^;]*;"


class AcrUnloadImageTests(unittest.TestCase):
    def test_image_is_freed_only_unpublished_or_after_a_confirmed_stop(self):
        source = BRINGUP_RS.with_name("acr_bringup.rs").read_text(encoding="utf-8")
        parts = re.findall(CONSTANTS, source, re.M)
        for marker in BLOCKS:
            self.assertEqual(source.count("\n" + marker), 1, marker)
            start = source.index("\n" + marker)
            parts.append(source[start:source.index("\n}", start) + 2])
        # The unload never touches BAR2.
        code = re.sub(r"crate::bar2_io::\w+\(.*\)\n", "unreachable!()\n", "\n".join(parts))
        fixture = Path(__file__).with_suffix(".rs").read_text(encoding="utf-8")
        compile_and_run(fixture.replace("/* PRODUCTION */", code), "acr_unload_image")
