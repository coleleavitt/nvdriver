#!/usr/bin/env python3
"""Pass criteria of bring-up levels 8 and 9 and of the BAR1 option, from the notes a run logged.

tools/run_hardware_first_open.py calls `failures` with the decoded notes of the ACR level
(`acr`, names of ACR_NOTES) and of the PMU level (`pmu`, names of PMU_NOTES); every string it
returns fails the run. `python3 tools/bringup_verdict.py --check` runs the cases below, which
need no hardware.

Rules (reports/bringup-level8-9-code-review.md, findings F4 and F5): at `--bringup 8` or 9 a
run passes only when the requested level logged its completed stage. Missing notes, a refusal
and "not run" fail, and so does a clearing run (stage 00080001), which did not make the load
that was asked for. Independently of the stage, each of these fails: the alarm note; a region
not read as clear at the end of the level's cleanup or after the final restore, once the level
got as far as its gate; cleanup bits that are absent or incomplete after any register write of
the level; system memory that was kept or leaked; a SEC2 that a failed load left neither
halted nor confirmed stopped.
"""
import re
import sys

ACR_COMPLETED, ACR_UNLOAD_ONLY = 0x00080000, 0x00080001
PMU_COMPLETED = 0x00090000
STAGE_WORDS = {0xffff0002: "refused", 0xffff0003: "not run", 0xffff0004: "failed",
               ACR_UNLOAD_ONLY: "unload only"}
ACR_CLEANUP, PMU_CLEANUP = "00000007", "0000003f"
BUS_ERROR_WORD = 0xffffffff
_HEX32_RE = re.compile(r"^(?:0[xX])?[0-9a-fA-F]{1,8}$")


def _parse_hex32(value):
    """Parse an unsigned 32-bit hex note string, or return None if malformed."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not _HEX32_RE.fullmatch(stripped):
        return None
    return int(stripped, 16)


def _register_value(text):
    value = _parse_hex32(text)
    if value is None or value == BUS_ERROR_WORD or value >> 20 == 0xbad:
        return None
    return value


def outcome(notes, completed):
    """`completed`, `refused`, `not run`, `failed`, `unload only`, `missing`, `invalid` or `unknown`."""
    if not notes or "stage" not in notes:
        return "missing"
    stage = _parse_hex32(notes["stage"])
    if stage is None:
        return "invalid"
    if stage == completed:
        return "completed"
    return STAGE_WORDS.get(stage, "unknown")


def failures(level, acr, pmu, regions_cleared_after_unload):
    """Reasons why a run at `level` did not pass; empty for levels below 8."""
    if level < 8:
        return []
    found = []
    acr = acr or {}
    pmu = pmu or {}
    result = outcome(acr, ACR_COMPLETED)
    acr_completed = result == "completed"
    if not acr_completed:
        found.append(f"LEVEL 8 (ACR load and unload) DID NOT COMPLETE: {result}")
    if "unload_failed_or_regions_still_set" in acr:
        found.append("LEVEL 8: ALARM NOTE 414300ff (unload failed, SEC2 not confirmed stopped, "
                     "or a region reads as set)")
    reached_gate = "region_set_at_entry" in acr
    wrote = reached_gate and any(name in acr for name in (
        "load_status", "unload_status", "pci_command_with_bus_mastering"))
    # A truncated log can retain a completion note after losing earlier markers.
    if acr_completed or reached_gate:
        for name, meaning in (("region_set_at_end", "at the end of the level's cleanup"),
                              ("region_set_after_restore", "after the final restore")):
            if acr.get(name) != "00000000":
                found.append(f"LEVEL 8: REGIONS NOT CONFIRMED CLEAR {meaning.upper()} "
                             f"({name} is {acr.get(name)})")
        if (acr_completed or "load_status" in acr) and regions_cleared_after_unload is not True:
            found.append("LEVEL 8: A LOAD WAS NOT FOLLOWED BY AN UNLOAD THAT LEFT THE REGIONS "
                         "CLEAR")
    if (acr_completed or wrote) and acr.get("cleanup_bits") != ACR_CLEANUP:
        found.append(f"LEVEL 8: CLEANUP INCOMPLETE (cleanup_bits {acr.get('cleanup_bits')}, "
                     f"expected {ACR_CLEANUP})")
    for name in ("load_unsupported_branch", "unload_unsupported_branch"):
        if name in acr:
            found.append(f"LEVEL 8: STOPPED AT AN ORIGINAL BRANCH THE CORE DOES NOT IMPLEMENT "
                         f"({name} {acr[name]}"
                         f"{': ' + acr[name + '_meaning'] if name + '_meaning' in acr else ''})")
    if "system_memory_leaked" in acr:
        found.append(f"LEVEL 8: SYSTEM MEMORY LEFT ALLOCATED ({acr['system_memory_leaked']}: "
                     "bit 0 image, bit 1 flush page, bit 2 DMA context and PCI reference, bit 3 PreOS image)")
    if "sec2_stop" in acr:
        sec2_stop = _register_value(acr["sec2_stop"])
        if sec2_stop is None or (sec2_stop & 5) != 5:
            found.append(f"LEVEL 8: SEC2 NOT CONFIRMED STOPPED AFTER A FAILED LOAD "
                         f"(sec2_stop {acr['sec2_stop']})")
    if level >= 9:
        result = outcome(pmu, PMU_COMPLETED)
        if result != "completed":
            found.append(f"LEVEL 9 (PMU, SEC2, FECS and GPCCS start) DID NOT COMPLETE: {result}")
        started = any(name in pmu for name in ("pmu_load_status", "pmu_state_word",
                                               "instance_block_fill_status"))
        if (result == "completed" or started) and pmu.get("cleanup_bits") != PMU_CLEANUP:
            found.append(f"LEVEL 9: CLEANUP INCOMPLETE (cleanup_bits {pmu.get('cleanup_bits')}, "
                         f"expected {PMU_CLEANUP})")
        if "system_memory_kept" in pmu:
            found.append(f"LEVEL 9: SYSTEM MEMORY NOT FREED BY THE LEVEL "
                         f"({pmu['system_memory_kept']}); the ACR cleanup says what became of it")
        if "start_budget_spent_before_step" in pmu:
            found.append("LEVEL 9: THE TIME BUDGET OF THE STARTS WAS SPENT BEFORE STEP "
                         f"{pmu['start_budget_spent_before_step']}")
    return found


# The BAR1 option (module parameter bringup_bar1, src/nvidia/kernel/bar1_bringup.rs).
BAR1_WORD_BAR1, BAR1_WORD_BAR2, BAR1_WORD_PRAMIN = "b1a50001", "b2a50002", "b3a50003"


def bar1_failures(requested, bar1):
    """Reasons why a run with the BAR1 option did not pass; empty when it was not asked for.

    `bar1` holds the decoded notes 4231xxxx (names of BAR1_NOTES in
    tools/run_hardware_first_open.py). The option passes only when: its result note is 0;
    the bring-up status is 0; 0x1704 read back with bit 31 set after the bind and the bind
    status had bits 1:0 clear; the word written through BAR1 was read through BAR2 and the
    word written through BAR2 was read through BAR1; the mapping was removed and the space
    destroyed with status 0; and 0x1704 read back with bit 31 clear after the unbind. The
    two PRAMIN comparisons are reported, not judged: the original brackets its own
    PRAMIN/BAR2 test with the level-2 cache service, which this driver does not implement.
    """
    if not requested:
        return []
    bar1 = bar1 or {}
    if "result" not in bar1:
        stage = bar1.get("stages", ["none"])[-1] if bar1.get("stages") else "none"
        return [f"BAR1 OPTION DID NOT RUN TO ITS RESULT NOTE (last stage {stage})"]
    found = []
    if bar1["result"] != "00000000":
        found.append(f"BAR1 OPTION FAILED: result {bar1['result']} "
                     "(1 inputs, 2 bring-up, 3 mapping, 4 comparison, 5 teardown)")
    if bar1.get("init_status") != "00000000":
        found.append(f"BAR1: BRING-UP STATUS {bar1.get('init_status')}")
    block = bar1.get("block_1704_after_bind")
    block_val = _register_value(block)
    if block_val is None or not (block_val & 0x80000000):
        found.append(f"BAR1: 0x1704 AFTER THE BIND IS {block}")
    status = bar1.get("bind_status_1710")
    status_val = _register_value(status)
    if status_val is None or (status_val & 3):
        found.append(f"BAR1: BIND STATUS 0x1710 IS {status}")
    if bar1.get("written_through_bar1_read_through_bar2") != BAR1_WORD_BAR1:
        found.append("BAR1: THE WORD WRITTEN THROUGH BAR1 WAS NOT READ THROUGH BAR2 "
                     f"({bar1.get('written_through_bar1_read_through_bar2')})")
    if bar1.get("written_through_bar2_read_through_bar1") != BAR1_WORD_BAR2:
        found.append("BAR1: THE WORD WRITTEN THROUGH BAR2 WAS NOT READ THROUGH BAR1 "
                     f"({bar1.get('written_through_bar2_read_through_bar1')})")
    for name in ("unmap_status", "destroy_status"):
        if bar1.get(name) != "00000000":
            found.append(f"BAR1: {name.upper()} IS {bar1.get(name)}")
    after = bar1.get("block_1704_after_unbind")
    after_val = _register_value(after)
    if after_val is None or (after_val & 0x80000000):
        found.append(f"BAR1: 0x1704 AFTER THE UNBIND IS {after} (BAR1 MAY STILL BE BOUND TO "
                     "A DESTROYED ADDRESS SPACE)")
    return found


def bar1_pramin_agrees(bar1):
    """Whether both PRAMIN comparisons were equal; None when one is missing."""
    values = (bar1 or {}).get("written_through_bar1_read_through_pramin"), (bar1 or {}).get(
        "written_through_pramin_read_through_bar1")
    if None in values:
        return None
    return values == (BAR1_WORD_BAR1, BAR1_WORD_PRAMIN)


def check():
    good_bar1 = {"stages": ["00020000", "00030000", "00040000", "00050000", "00060000",
                            "00070000", "00080000"], "result": "00000000",
                 "init_status": "00000000", "block_1704_after_bind": "807fffa0",
                 "bind_status_1710": "00000000",
                 "written_through_bar1_read_through_bar2": "b1a50001",
                 "written_through_bar2_read_through_bar1": "b2a50002",
                 "written_through_bar1_read_through_pramin": "b1a50001",
                 "written_through_pramin_read_through_bar1": "b3a50003",
                 "unmap_status": "00000000", "destroy_status": "00000000",
                 "block_1704_after_unbind": "007fffa0"}
    bar1_cases = [
        ("not requested", False, {}, 0),
        ("passed", True, good_bar1, 0),
        ("requested, no notes", True, {}, 1),
        ("not run", True, {"stages": ["ffff0000"]}, 1),
        ("PRAMIN disagreeing is not judged", True,
         {**good_bar1, "written_through_bar1_read_through_pramin": "00000000"}, 0),
        ("BAR1 to BAR2 unequal", True,
         {**good_bar1, "result": "00000004",
          "written_through_bar1_read_through_bar2": "00000000"}, 2),
        ("bind timed out", True,
         {"stages": ["00020000", "00030001", "00080000"], "result": "00000002",
          "init_status": "00000065", "block_1704_after_bind": "807fffa0",
          "bind_status_1710": "00000001", "block_1704_after_unbind": "007fffa0"}, 7),
        ("still bound afterwards", True,
         {**good_bar1, "result": "00000005", "block_1704_after_unbind": "807fffa0"}, 2),
        ("bus error readback on 0x1704 after bind", True,
         {**good_bar1, "block_1704_after_bind": "ffffffff"}, 1),
        ("malformed hex notes fail instead of raising", True,
         {**good_bar1, "block_1704_after_bind": "not-hex",
          "bind_status_1710": "zzzz", "block_1704_after_unbind": "100000000"}, 3),
    ]
    for name, requested, notes, expected in bar1_cases:
        found = bar1_failures(requested, notes)
        assert len(found) == expected, (name, found)
    assert bar1_pramin_agrees(good_bar1) is True and bar1_pramin_agrees({}) is None
    good_acr = {"stage": "00080000", "region_set_at_entry": "00000000",
                "pci_command_with_bus_mastering": "00100506", "load_status": "00000000",
                "unload_status": "00000000", "cleanup_bits": "00000007",
                "region_set_at_end": "00000000", "region_set_after_restore": "00000000"}
    good_pmu = {"stage": "00090000", "pmu_load_status": "00000000", "cleanup_bits": "0000003f"}
    cases = [
        ("level 7 is not judged here", 7, {}, {}, None, 0),
        ("level 8 completed", 8, good_acr, {}, True, 0),
        ("level 9 completed", 9, good_acr, good_pmu, True, 0),
        ("no notes at all", 8, {}, {}, None, 1),
        ("refused before any write", 8, {"stage": "ffff0002"}, {}, None, 1),
        ("not run", 8, {"stage": "ffff0003"}, {}, None, 1),
        ("level 9 refused in prepare: the ACR level did not run either", 9,
         {"stage": "ffff0002"}, {"stage": "ffff0002", "refusal": "6"}, None, 2),
        ("level 9 notes missing", 9, good_acr, {}, True, 1),
        ("level 8 completion note alone", 8, {"stage": "00080000"}, {}, None, 4),
        ("level 9 completion note alone", 9, good_acr, {"stage": "00090000"}, True, 1),
        ("level 8 gate and load markers missing", 8,
         {key: value for key, value in good_acr.items()
          if key not in ("region_set_at_entry", "load_status", "pci_command_with_bus_mastering")},
         {}, None, 1),
        # F4: region set at entry, cleared, cleanup incomplete.
        ("unload only with incomplete cleanup", 8,
         {**good_acr, "stage": "00080001", "region_set_at_entry": "00000001",
          "cleanup_bits": "00000005"}, {}, True, 2),
        ("unload only, clean: still not the level that was asked for", 8,
         {**good_acr, "stage": "00080001", "region_set_at_entry": "00000001"}, {}, True, 1),
        ("cleanup note absent after writes", 8,
         {key: value for key, value in good_acr.items() if key != "cleanup_bits"}, {}, True, 1),
        # F1: clear after the load, set at the end.
        ("region set at the end of cleanup", 8,
         {**good_acr, "stage": "ffff0004", "region_set_at_end": "00000001",
          "unload_failed_or_regions_still_set": "dead0007"}, {}, True, 3),
        ("region set after the final restore", 8,
         {**good_acr, "region_set_after_restore": "00000001",
          "unload_failed_or_regions_still_set": "dead0007"}, {}, True, 2),
        ("final check missing", 8,
         {key: value for key, value in good_acr.items()
          if key != "region_set_after_restore"}, {}, True, 1),
        ("load without a confirmed clear", 8, good_acr, {}, None, 1),
        ("SEC2 not confirmed stopped", 8,
         {**good_acr, "stage": "ffff0004", "load_status": "00000065", "sec2_stop": "00000001",
          "unload_failed_or_regions_still_set": "dead0007"}, {}, None, 4),
        ("SEC2 stopped after a failed load is still a failed level", 8,
         {**good_acr, "stage": "ffff0004", "load_status": "00000065", "sec2_stop": "00000007"},
         {}, None, 2),
        ("load stopped at an unimplemented branch", 8,
         {**good_acr, "stage": "ffff0002", "load_status": "80000001",
          "load_unsupported_branch": "00000002"}, {}, None, 3),
        ("the PMU stop wait timing out is not by itself a failure", 8,
         {**good_acr, "pmu_stop_wait_status": "00000065"}, {}, True, 0),
        ("memory leaked", 8, {**good_acr, "stage": "ffff0004", "cleanup_bits": "00000003",
                              "system_memory_leaked": "00000004"}, {}, True, 3),
        ("level 9 teardown incomplete", 9, good_acr,
         {**good_pmu, "stage": "ffff0004", "cleanup_bits": "0000000f",
          "system_memory_kept": "00000003"}, True, 3),
        ("level 9 out of budget", 9, good_acr,
         {**good_pmu, "stage": "ffff0004", "start_budget_spent_before_step": "00000008"},
         True, 2),
        ("malformed stage fails cleanly", 8, {**good_acr, "stage": "not-hex"}, {}, True, 1),
        ("bus error sec2_stop is not treated as stopped", 8,
         {**good_acr, "sec2_stop": "ffffffff"}, {}, True, 1),
        ("malformed sec2_stop fails cleanly", 8,
         {**good_acr, "sec2_stop": "xyz"}, {}, True, 1),
    ]
    for name, level, acr, pmu, cleared, expected in cases:
        found = failures(level, acr, pmu, cleared)
        assert len(found) == expected, (name, found)
    assert outcome({"stage": "12345678"}, ACR_COMPLETED) == "unknown"
    assert outcome({"stage": "not-hex"}, ACR_COMPLETED) == "invalid"
    print(f"bringup verdict: {len(cases) + len(bar1_cases)} cases passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        print(__doc__)
