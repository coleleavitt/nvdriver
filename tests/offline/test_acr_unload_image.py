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
             "unload_step", "hand_back_fan", "preos_up", "cleanup", "setup_flush_page")
BLOCKS = ("pub(crate) struct AcrIo<'a> {", "impl AcrIo<'_> {", "unsafe fn slice<'a>(",
          "unsafe fn unload_buffers<'a>(",
          "#[derive(Clone, Copy, PartialEq, Eq)]\n#[cfg_attr(nv_rs_edu_guest, allow(dead_code))]\nenum Preos {",
          *(f"impl {name} for AcrIo<'_> {{" for name in TRAITS),
          *(f"fn {name}(" for name in FUNCTIONS))
CONSTANTS = r"^(?:pub\(crate\) )?const (?:NOTE_|SERVICE_|PMU_|PCI_|PAGE|GRANTS|PREOS_|SCRATCH)\w*: [^;]*;"


class AcrUnloadImageTests(unittest.TestCase):
    def test_fan_is_handed_back_whatever_the_level_returned(self):
        source = BRINGUP_RS.with_name("acr_bringup.rs").read_text(encoding="utf-8")
        execute = source[source.index("\nfn execute("):]
        # After the PMU mappings (released or kept), before the cleanup, and under no condition.
        order = [execute.index(call) for call in (
            "level.after_unload(&mut io, prepared, pmu_stopped)",
            "\n    let preos = hand_back_fan(&mut io, prepared, unload, &mut falcon, pmu_stopped);",
            "\n    let cleaned = cleanup(")]
        self.assertEqual(order, sorted(order))

    def test_kernel_unload_hand_back_and_cleanup(self):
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
