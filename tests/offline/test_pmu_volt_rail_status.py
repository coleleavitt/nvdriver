"""Exercise verbatim GV100 VOLT_RAIL status and load callers with scripted IO."""

from pathlib import Path
import re
import unittest

if __package__:
    from ._pmu_bringup_harness import BRINGUP_RS, compile_and_run
else:
    from _pmu_bringup_harness import BRINGUP_RS, compile_and_run

FUNCTIONS = [
    "pmu_write_copy_out",
    "pmu_send_built",
    "pmu_status_record",
    "runtime_pmu_power_poll_status",
    "pmu_power_read",
    "pmu_check_input_limits",
    "pmu_log_halt_icd",
    "pmu_handle_halted_cpuctl",
    "pmu_handle_if_halted",
    "pmu_stage_volt_group",
    "pmu_encode_rpc_status",
    "pmu_finish_rpc_status",
    "pmu_acquire_fixed_surface",
    "pmu_acquire_voltage_authority",
    "read_vid0_pwm_pair",
    "pmu_read_vid_pwm",
    "pmu_exec_boardobjgrp_rpc",
    "pmu_exec_unit_grp_rpc",
    "pmu_exec_volt_grp_rpc",
    "runtime_pmu_therm_load",
    "pmu_fan_session_open",
    "pmu_fan_group_set",
    "runtime_pmu_fan_start",
    "pmu_fan_start_commands",
    "pmu_fan_load_on",
    "teardown_gv100_pmu_fan",
    "pmu_surface_at",
    "pmu_read_claimed_surface",
    "runtime_pmu_volt_rail_status",
    "pmu_transport_unavailable",
    "pmu_volt_transport_state",
    "pmu_volt_transport_is_clean",
    "pmu_volt_transport_clean",
    "pmu_volt_transport_flags",
    "pmu_volt_entry_debt_if_usable",
    "pmu_volt_raw_status",
    "pmu_exec_volt_rpc_strict",
    "pmu_exec_volt_set_strict",
    "runtime_pmu_volt_get_live_uv_status",
    "runtime_pmu_volt_sample_verified_status",
    "pmu_volt_interval_strictly_straddles",
    "pmu_volt_cached_uv_eligible",
    "runtime_pmu_volt_ensure_for_ndiv",
    "runtime_pmu_volt_step_live",
    "runtime_pmu_volt_ask",
    "runtime_pmu_volt_load",
    "runtime_pmu_volt_init_and_scale",
    "runtime_pmu_volt_restore_to",
]


def extract_production(bringup_path: Path) -> str:
    source = bringup_path.read_text(encoding="utf-8")
    chunks = []
    for name in dict.fromkeys((*FUNCTIONS, "pmu_send_built")):
        marker = f"fn {name}("
        start = source.index(marker)
        end = source.index("\n}", start) + 2
        body = source[start:end]
        body = body.replace("io.parts.fixed.surface_bytes", "io.surface.len() as u64")
        body = body.replace("crate::clock::", "clock::")
        body = body.replace("fan_cooler_words(io.registers)", "fan_cooler_words(&mut io.registers)")
        if name in ("pmu_read_vid_pwm", "runtime_pmu_volt_sample_verified_status"):
            # The host fixture owns its registers. The kernel PmuIo borrows them.
            body = body.replace("read_vid0_pwm_pair(io.registers)", "read_vid0_pwm_pair(&mut io.registers)")
        body = body.replace(
            "field!(io, transport).has_failed()",
            "io.state.transport.borrow().has_failed()",
        )
        body = body.replace(
            "field!(io, volt_pacing).due(",
            "io.state.volt_pacing.borrow().due(",
        )
        body = re.sub(r"unsafe \{\s*(nv_rs_[^}]*?);\s*\};", r"\1;", body, flags=re.S)
        body = re.sub(r"unsafe \{\s*(nv_rs_[^}]*?)\s*\}", r"\1", body, flags=re.S)
        if name in ("pmu_volt_cached_uv_eligible", "runtime_pmu_volt_ensure_for_ndiv"):
            body = body.replace("parts_ptr: *mut Parts<'_>", "parts_ptr: &State")
        if name == "runtime_pmu_volt_ensure_for_ndiv":
            # The host fixture owns the session IO. Replace the kernel projection
            # while exercising the caller's cache and retained-voltage decisions.
            body = body.replace("regs: &mut LockedGpuRegisters", "io: &mut PmuIo<'_, '_>")
            body = body.replace("crate::gpu::", "gpu::")
            start_io = body.index("let mut pio = PmuIo {")
            end_io = body.index("\n        };", start_io) + len("\n        };")
            body = body[:start_io] + "let pio = io;" + body[end_io:]
            body = body.replace("runtime_pmu_volt_step_live(&mut pio,", "runtime_pmu_volt_step_live(pio,")
        chunks.append(body)
    start = source.index("fn pmu_unload_step(")
    start = source.index("    let mut io = PmuIo { registers, parts };\n", start)
    entry = source[source.index("\n", start):source.index("    let state =", start)]
    chunks.append("fn unload_entry(io: &mut PmuIo<'_, '_>) {" + entry + "}")
    # The whole unload. The fixture's PmuIo is borrowed, not built here.
    whole = source[start:source.index("\n}", start) + 2].split("\n", 1)[1]
    chunks.append(f"fn pmu_unload_step(io: &mut PmuIo<'_, '_>) -> Unloaded {{\n{whole}".replace("&mut io", "io"))
    start = source.index("impl fan_cooler::PmuFanIo for PmuIo")
    identity = "#[allow(unused_unsafe)]\n" + source[start:source.index("\n}", start) + 2]
    own = "unsafe { &raw const (*self.parts.persist.as_ptr()).transport }"
    chunks.append(identity.replace(own, "self.state.transport.as_ptr()"))
    assert "(&raw mut (*place).fan).write(None);" in source
    assert "(&raw mut (*place).therm_loaded).write(false);" in source
    # A failed fan start raises no clock and skips the runtime. Its error then takes the way of a failed CE set-up.
    for check in ("if runtime_result.is_err() {\n        return false;\n    }\n    if nvlink_ready {",
                  "if runtime_result.is_ok() { req_gpc } else { 0 },", "live_volt_uv,\n" + " " * 36 + "runtime_result.is_ok(),",
                  "if goes_on { init_hbm_snap.ndiv } else { 0 },"):
        assert source.count(check) == 1, check
    no_fan = "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\nenum NoFanSession {"
    for marker in ("#[derive(Clone, Copy, Default)]\nstruct Unloaded {", "struct FanSession {", no_fan):
        start = source.index(marker)
        chunks.append(source[start:source.index("\n}", start) + 2])
    start = source.index("    if field!(io, fan).is_none() {")
    chunks.append("fn startup_end(io: &mut PmuIo<'_, '_>) {\n" + source[start:source.index("    if let Some((mask", start)] + "}")

    # The fan start in the start-up, up to the point where the image is dropped.
    start = source.index("    if !runtime_pmu_fan_start(io) {")
    tail = source[start:source.index("    if let Some((mask", start)].replace("unsafe { nv_rs_v100_pmu_power() }", "true")
    chunks.append(
        "fn startup_fan(io: &mut PmuIo<'_, '_>, has_ina3221: bool, st: &mut StartP0,\n"
        "    runtime_result: &mut Result<(), crate::bar1_bringup::RuntimeHoldError>) -> Option<(u32, u16, usize)> {\n" + tail + "power }"
    )

    # Reuse the core's BAR2 model to exercise real map/release/claim state.
    bar2 = (bringup_path.parent.parent / "src/gpu/pmu_bar2_tests.rs").read_text(encoding="utf-8")
    start = bar2.index("fn v100_plan(")
    chunks.append(bar2[start:bar2.index("\n}", start) + 2])
    start = bar2.index("struct Quiet {")
    end = bar2.index("\n}", bar2.index("impl Io for Quiet", start)) + 2
    chunks.append(bar2[start:end].replace("impl Io for Quiet", "impl pmu_bar2::Io for Quiet"))
    return "\n\n".join(chunks) + "\n"


class VoltRailStatusCallerTests(unittest.TestCase):
    def test_volt_rail_status_callers(self):
        production = extract_production(BRINGUP_RS)
        # The start-up stores the limits, and the tick gives the governor what they make of the limit.
        source = " ".join(BRINGUP_RS.read_text(encoding="utf-8").split())
        self.assertIn("*field!(io, input_limits) = input_limits;", source)
        check = "tick_limit_mw = pmu_check_input_limits(&mut pio, tick_limit_mw, mw);"
        self.assertIn("mw = pmu_power_read(&mut pio)?; " + check, source)
        self.assertIn("power_cap_gov.tick(tick_limit_mw, new_gpc, hw_power_mw)", source)
        harness = Path(__file__).with_suffix(".rs").read_text(encoding="utf-8")
        compile_and_run(
            harness.replace("/* PRODUCTION */", production),
            "volt_rail_status",
            test_args=("--test-threads=1",),
        )

    def test_fan_parameter_default_and_step_names(self):
        owner = (Path(__file__).parents[2] / "kernel-open/nvidia/gpu_owner.c").read_text(encoding="utf-8")
        self.assertIn("static bool v100_fan_control = true;\nmodule_param(v100_fan_control, bool, 0444);", owner)
        steps = owner[owner.index("void nv_rs_fan_start_log("):].split("steps[] = {", 1)[1].split("}", 1)[0]
        names = "v100_fan_control=0|no VBIOS tables|unknown fan tables|THERM groups|cooler group|policy group|FAN_LOAD"
        self.assertEqual(re.findall(r'"(.*?)"', steps), names.split("|"))


if __name__ == "__main__":
    unittest.main()
