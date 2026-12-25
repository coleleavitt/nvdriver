"""Record the memory clock writes of a GV100 open, from the HBM start through its teardown."""

from pathlib import Path
import unittest

if __package__:
    from ._pmu_bringup_harness import BRINGUP_RS, ROOT, compile_and_run
else:
    from _pmu_bringup_harness import BRINGUP_RS, ROOT, compile_and_run

FUNCTIONS = ("runtime_hbm_startup", "runtime_hbm_teardown", "log_hbm_outcome")


def item(source: str, marker: str) -> str:
    start = source.index(marker)
    return source[start:source.index("\n}", start) + 2]


class HbmFailedFanStartTests(unittest.TestCase):
    def test_memory_clock_writes(self):
        bringup = BRINGUP_RS.read_text(encoding="utf-8")
        chunks = [item(bringup, f"fn {name}(") for name in FUNCTIONS]
        # Reuse the core's model of the memory clock registers.
        core = (ROOT / "src/nvidia/src/gpu/hbm_clock.rs").read_text(encoding="utf-8")
        core = "\n".join(line.removeprefix("    ") for line in core[core.index("mod tests {"):].splitlines())
        chunks += [item(core, marker) for marker in (
            "struct MockGv100 {", "impl MockGv100 {", "impl RegisterIo for MockGv100 {")]
        harness = Path(__file__).with_suffix(".rs").read_text(encoding="utf-8")
        compile_and_run(
            harness.replace("/* PRODUCTION */", "\n\n".join(chunks)),
            "hbm_failed_fan_start",
            test_args=("--test-threads=1",),
        )


if __name__ == "__main__":
    unittest.main()
