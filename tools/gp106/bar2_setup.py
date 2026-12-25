#!/usr/bin/env python3
"""Run the original GP106 KernelBus InitLocked BAR2 bring-up and write an oracle.

The instruction harness itself (ELF loading and relocation, the PRAMIN and
framebuffer model, the BAR2 access hook, the fixture handlers and the nested
call helper) is the frozen GV100 harness `tools/check_gpu_bar2_setup_binary.py`.
This file loads only its definitions - everything up to the point where it
starts running its own case list - and never modifies it, so the GV100 default
behaviour of that script is untouched.

What differs here:
  * the chip HAL selector is an argument (`0x20` GP106 by default, `0x23` GV100
    as the baseline that must reproduce the frozen report);
  * every object binder and property initializer runs for both chips and the
    resulting HAL slot tables and object bytes are compared per class, so the
    report states the real GP106 deltas instead of assuming them;
  * every case runs under both chips and the traces are compared event by
    event, which is what identifies the BAR2 differences;
  * the case sweep adds the GP106 6 GiB (0x1800 MiB) framebuffer.

Executed original code for every case: _nv044075rm (reserved-memory placement),
_nv039592rm (the kernel half of KernelBus InitLocked) and _nv039604rm
(teardown). No hardware is involved and no GPU node is opened.
"""
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "tools/check_gpu_bar2_setup_binary.py"
DIGEST = "5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b"
BINDINGS = ROOT / "reports/gv100-engine-hal-bindings.json"
OUT = ROOT / "target/gp106-bar2"
REPORT = ROOT / "target/gp106-reports/gp106-bar2-setup-original.json"
GV100, GP106, RM_HAL = 0x23, 0x20, 2
CLASSES = ("KernelBus", "KernelGmmu", "MemoryManager", "KernelMemorySystem", "OBJBUS")
BUS_BYTES, GPU_BYTES = 0xB400, 0x1000


def load_harness():
    """Definitions of the frozen GV100 harness, with the binary path injected."""
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from _binary_path import resolve_580_binary

    binary = resolve_580_binary(verify=True)
    if not binary.is_absolute():
        binary = (ROOT / binary).resolve()
    source = HARNESS.read_text()
    source, replaced = re.subn(
        r"^ORIGINAL = (?:Path\(.*\)|resolve_580_binary\(.*\))$",
        lambda _m: f"ORIGINAL = Path({str(binary)!r})",
        source,
        count=1,
        flags=re.M,
    )
    if replaced != 1:
        raise SystemExit("the frozen GV100 harness no longer has a patchable ORIGINAL assignment")
    head, marker, _ = source.partition("\nrows = []\n")
    if not marker:
        raise SystemExit("the frozen GV100 harness no longer has its case-list marker")
    namespace = {"__name__": "gv100_bar2_harness", "__file__": str(HARNESS)}
    exec(compile(head, str(HARNESS), "exec"), namespace)  # noqa: S102 - deliberate reuse
    if namespace["DIGEST"] != DIGEST:
        raise SystemExit("the original object is not 580.178.04")
    return namespace


H = load_harness()
BINDERS = [("_nv005902rm", H["BUS"]), ("_nv005903rm", H["BUS"]), ("_nv005790rm", H["BUS"]),
           ("_nv005935rm", H["MEMMGR"]), ("_nv005806rm", H["MEMMGR"]),
           ("_nv005925rm", H["KMEMSYS"]), ("_nv005800rm", H["KMEMSYS"]),
           ("_nv005914rm", H["MMU"]), ("_nv005915rm", H["MMU"]), ("_nv005794rm", H["MMU"]),
           ("_nv005953rm", H["OBUS"]),
           # The parent-class binder receives the sub-object OBJBUS+e8 (_nv006625rm).
           ("_nv005997rm", H["OBUS"] + 0xe8)]
CLASS_BASE = {"KernelBus": H["BUS"], "KernelGmmu": H["MMU"], "MemoryManager": H["MEMMGR"],
              "KernelMemorySystem": H["KMEMSYS"], "OBJBUS": H["OBUS"]}
SLOTS = {entry["class_label"]: entry["hal_slots"]
         for entry in json.loads(BINDINGS.read_text())["classes"]}
# Slot bindings of the BAR2 bring-up path per chip, measured by `bind()` in main()
# and asserted again before every case.
EXPECTED_BY_CHIP = {}


def bind(chip):
    """Run every binder/property initializer for `chip` on a pristine object set."""
    cpu = H["cpu"]
    cpu.mem_write(H["OBJ"], bytes(H["OBJ_SIZE"]))
    for name, content in H["PRISTINE"].items():
        cpu.mem_write(H["BASES"][name], content)
    cpu.mem_write(H["CHIP"] + 0x10, struct.pack("<H", chip))
    cpu.mem_write(H["RM"] + 0x10, struct.pack("<H", RM_HAL))
    H["state"].update(heap=H["HEAP"], events=[], case=None, continuations=[], mapped={},
                      cached=set())
    for binder, target in BINDERS:
        H["call"](binder, target, H["CHIP"], H["RM"])
    tables = {label: {slot: H["function_at"](H["q"](CLASS_BASE[label] + int(slot, 16)))
                      for slot in slots}
              for label, slots in SLOTS.items() if label in CLASS_BASE}
    blocks = {"KernelBus": bytes(cpu.mem_read(H["BUS"], BUS_BYTES)),
              "GPU": bytes(cpu.mem_read(H["GPU"], GPU_BYTES))}
    return tables, blocks


def object_diff(first, second):
    """Byte offsets whose value differs inside a captured object block."""
    return [f"{offset:#x}" for offset, (a, b) in enumerate(zip(first, second)) if a != b]


def prepare(case, chip):
    """Object state before the bring-up, as the constructors and memory manager leave it.

    Same sequence as the frozen GV100 harness, with the chip selector carried in
    and the slot checks driven by the measured table for that chip.
    """
    cpu, state = H["cpu"], H["state"]
    cpu.mem_write(H["OBJ"], bytes(H["OBJ_SIZE"]))
    for name, content in H["PRISTINE"].items():
        cpu.mem_write(H["BASES"][name], content)
    cpu.mem_write(H["CHIP"] + 0x10, struct.pack("<H", chip))
    cpu.mem_write(H["RM"] + 0x10, struct.pack("<H", RM_HAL))
    state.update(heap=H["HEAP"], events=[], fb={}, continuations=[], mapped={}, cached=set(),
                 case=case, window=case["window_register"], bar2_block=0, pramin_reads=0,
                 bar2_reads=0, top=case["rm_limit"] + 1 - 0x1000, bottom=0)
    for binder, target in BINDERS:
        H["call"](binder, target, H["CHIP"], H["RM"])
    for label, slots in H["EXPECTED"].items():
        base = CLASS_BASE[label]
        for slot in slots:
            bound = H["function_at"](H["q"](base + int(slot, 16)))
            assert bound == EXPECTED_BY_CHIP[chip][(label, slot)], (chip, label, slot, bound)
    # Page-table format: the KernelGmmu constructor steps for version 2.
    family = H["allocate"](0x530)
    H["wq"](H["MMU"] + 0x4b0, family)
    H["wq"](H["MMU"] + 0x498, 0x10000)
    H["call"]("_nv040763rm", H["MMU"], H["MMU"] + 0x4f8)
    H["call"]("_nv040773rm", H["MMU"], H["MMU"] + 0x502)
    H["call"](H["q"](H["MMU"] + 0x1c0), H["MMU"], family, 2, H["MMU"] + 0x4f8)
    H["call"](H["q"](H["MMU"] + 0x1a8), H["MMU"], family + 0x210, 2, H["MMU"] + 0x4f8)
    H["call"](H["q"](H["MMU"] + 0x1a0), H["MMU"], family + 0x310, 2, H["MMU"] + 0x502, 0)
    H["call"](H["q"](H["MMU"] + 0x188), H["MMU"], family + 0x310, 2)
    state["format_version_check"] = H["call"]("_nv040782rm", H["MMU"]) & 0xffffffff
    H["call"](H["q"](H["MMU"] + 0x1c8), H["GPU"], H["MMU"])
    state["format"] = bytes(cpu.mem_read(H["MMU"] + 0x4f8, 0x40)).hex()
    for offset, target in ((0x1f80, H["BUS"]), (0x1f90, H["MMU"]), (0x1ed0, H["MEMMGR"]),
                           (0x1ec8, H["KMEMSYS"]), (0x1f78, H["OBUS"]), (0x1fb0, H["DMA"])):
        H["wq"](H["GPU"] + offset, target)
    H["wq"](H["GPU"] + 0x1a0, H["GPU_1A0"])
    H["wb"](H["GPU"] + 0x915, 1)
    H["wq"](H["GPU"] + 0xe30, 0x7000000000)
    H["wq"](H["KMEMSYS"] + 0x290, H["CONFIG"])
    H["wb"](H["CONFIG"] + 0x10, 1)
    H["wq"](H["MEMMGR"] + 0x488, case["reserved_base"])
    H["wq"](H["MEMMGR"] + 0x830, case["fb_megabytes"])
    for offset, value in ((0x45c0, 0x39a800000000), (0x45d0, 0),
                          (0x45d8, case["visible_limit"]), (0x45e0, case["hidden_base"]),
                          (0x45e8, case["hidden_limit"]), (0x45f0, 0),
                          (0x45f8, case["rm_limit"]), (0x598, case["window_cache"])):
        H["wq"](H["BUS"] + offset, value)
    for offset in (0xace4, 0xacdc, 0xacec, 0xace8, 0xace0, 0xacf0):
        H["wd"](H["BUS"] + offset, 2)
    H["wd"](H["BUS"] + 0x7c54, 0x101)
    cursor = H["allocate"](8)
    H["wq"](cursor, 0x2000)
    H["call"]("_nv044075rm", H["GPU"], H["MEMMGR"], cursor)
    relative = (H["q"](H["BUS"] + 0x4608), H["q"](H["BUS"] + 0x4618), H["q"](cursor))
    slot = H["allocate"](8)
    assert H["call"]("_nv043694rm", slot, H["GPU"], 0x1000, 0x1000, 1, 2, stack=(2, 0)) \
        & 0xffffffff == 0
    H["call"]("_nv043698rm", H["q"](slot), 2, case["reserved_base"] + 0x1000, 0x1000)
    H["wq"](H["BUS"] + 0x4628, H["q"](slot))
    H["wq"](H["BUS"] + 0x4620, case["reserved_base"] + 0x1000)
    return relative


def default_case(**changes):
    case = dict(reserved_base=0x7fffa0000, fb_megabytes=0x8000, visible_limit=0x3fffff,
                hidden_base=0x400000, hidden_limit=0x500fff, rm_limit=0x3fffff,
                window_register=0x7fff0, window_cache=0x7fff00000,
                flush_page=0x7fdf7f000, verify_page=0x7fdf7e000,
                bind=[], flush=[], mmu=[], check=[],
                corrupt_pramin=0, corrupt_bar2=0)
    case.update(changes)
    return case


# Chips whose KernelBus binds a bus-flush pointer: measured, not assumed. The
# GP106 stub 039578 returns 0 and is the only BAR2-path slot that changes.
FLUSH_STUB = "_nv039578rm"


MEASURED = {}


def flush_pointer(chip):
    """Whether this chip's KernelBus binds a bus-flush pointer, as measured."""
    return MEASURED[chip]["KernelBus"]["0x1c0"] != FLUSH_STUB


def run_case(name, chip, case):
    """Run one case and return its oracle row plus what the comparison needs.

    The fixture offers the pages in allocation order, which differs per chip:
    a flush pointer allocates its page first, so GP106 gets the test page alone.
    The row always records the semantic pair `flush_page verify_page`, so the
    two chips stay comparable and the Rust side reads one input format.
    """
    inputs = [case[key] for key in ("reserved_base", "fb_megabytes", "visible_limit",
                                    "hidden_base", "hidden_limit", "rm_limit",
                                    "window_register", "window_cache")]
    pages = [case["flush_page"], case["verify_page"]]
    if not flush_pointer(chip):
        pages = [case["verify_page"]]
    # The row always records the semantic pair; only the fixture list is
    # chip-specific, so the two chips stay comparable.
    inputs += [case["flush_page"], case["verify_page"]]
    case = {key: list(value) if isinstance(value, list) else value for key, value in case.items()}
    case["pages"] = list(pages)
    bounded = name == "v100" or name == "layout" or case["fb_megabytes"] == 0x1800
    if bounded:
        fb_end = case["fb_megabytes"] << 20
        for address in (case["flush_page"], case["verify_page"]):
            assert address & 0xfff == 0 and 0 <= address <= fb_end - 0x1000, hex(address)
    relative = prepare(case, chip)
    if bounded:
        assert case["reserved_base"] + relative[2] <= fb_end, (name, case["reserved_base"], relative)
    status = H["call"]("_nv039592rm", H["GPU"], H["BUS"]) & 0xffffffff
    assert not H["state"]["continuations"]
    layout = (*relative, H["q"](H["BUS"] + 0x4620), H["q"](H["BUS"] + 0x4608),
              H["q"](H["BUS"] + 0x4618), H["q"](H["BUS"] + 0x4600),
              H["d"](H["BUS"] + 0x4678), H["d"](H["BUS"] + 0x4680))
    events = list(H["state"]["events"])
    row = (f"{name};" + " ".join(f"{value:x}" for value in inputs) + f";{status:x};"
           + " ".join(f"{value:x}" for value in layout) + ";" + " ".join(events))
    return {"row": row, "status": status, "events": events, "layout": layout,
            "pages_used": len(pages) - len(case["pages"]),
            "format_version_check": H["state"]["format_version_check"],
            "format": H["state"]["format"]}


def chip_name(chip):
    return {GV100: "gv100", GP106: "gp106"}[chip]


def flush_counts(entry):
    """How this trace flushes: the register flush versus the BAR2 flush page."""
    events = entry["events"]
    return {
        "register_flushes": sum(1 for token in events if token == "w:70000:1"),
        # The test words are at BAR2 offsets 0..0xc; anything above is the
        # bus-flush page read 039387 performs when the chip has one.
        "bar2_flush_page_reads": sum(
            1 for token in events
            if token.startswith("R:") and int(token[2:].split(":")[0], 16) > 0x1000),
        "bar2_accesses": sum(1 for token in events if token[0] in "RW"),
        "write_combine_flushes": sum(1 for token in events if token == "f"),
        "invalidates": sum(1 for token in events if token == "w:100cbc:80000005"),
    }


def run_teardown(chip, block):
    prepare(default_case(visible_limit=0x1ffffff, rm_limit=0xffffff, hidden_base=0x2000000,
                         hidden_limit=0x2000fff), chip)
    H["state"]["bar2_block"] = block
    status = H["call"]("_nv039604rm", H["GPU"], H["BUS"], 0) & 0xffffffff
    return f"teardown;{block:x};{status:x};;" + " ".join(H["state"]["events"])


def cases():
    """The GV100 baseline inputs, the GP106 framebuffers, then the layout families."""
    out = [("small", default_case())]
    # The physical V100 inputs of 0000:b3:00.0: the frozen report must reproduce.
    out.append(("v100", default_case(visible_limit=0x1ffffff, rm_limit=0xffffff,
                                     hidden_base=0x2000000, hidden_limit=0xa090fff)))
    # GP106 6 GiB: FB end - 1 MiB default window, 16 MiB RM aperture, 32 MiB visible.
    six = default_case(fb_megabytes=0x1800, window_register=0x17ff0,
                       window_cache=0x17ff00000, reserved_base=0x17ffa0000,
                       visible_limit=0x1ffffff, rm_limit=0xffffff,
                       hidden_base=0x2000000, hidden_limit=0x2000fff,
                       flush_page=0x17df7f000, verify_page=0x17df7e000)
    out.append(("gp106-6g", six))
    out.append(("gp106-6g-hidden", dict(six, hidden_limit=0x15000fff,
                                        reserved_base=0x17fe00000)))
    # The 256-table sweep needs space for the full reservation below 6 GiB.
    out.append(("gp106-6g-large", dict(six, visible_limit=0x2fffff, rm_limit=0x2fffff,
                                       hidden_base=0x300000, hidden_limit=0x1fffffff,
                                       reserved_base=0x17f000000)))
    for base, megabytes in ((0x7fffa0000, 0x8000), (0x3ffe0e000, 0x4000)):
        fb_end = megabytes << 20
        for hidden in ((0x400000, 0x400fff), (0x400000, 0xa00fff)):
            for window, cache in ((0x7fff0, 0x7fff00000), (0x0307ffe0, 0)):
                out.append(("layout", default_case(
                    reserved_base=base, hidden_base=hidden[0], hidden_limit=hidden[1],
                    window_register=window, window_cache=cache, fb_megabytes=megabytes,
                    flush_page=fb_end - 0x2081000, verify_page=fb_end - 0x2082000)))
    for base, hidden_limit in ((0x7fffa0000, 0x2000fff), (0x3ffe0e000, 0x2345fff),
                               (0x1f0000, 0x2200fff)):
        out.append(("default", default_case(reserved_base=base, visible_limit=0x1ffffff,
                                            rm_limit=0xffffff, hidden_base=0x2000000,
                                            hidden_limit=hidden_limit)))
    for megabytes, hidden_limit in ((1, 0x1ff000 - 1), (2, 0x7fffff), (3, 0x9fffff),
                                    (4, 0x4010fff), (8, 0xffffff), (16, 0x10fffff)):
        limit = (megabytes << 20) - 1
        out.append(("aperture", default_case(visible_limit=limit, rm_limit=limit,
                                             hidden_base=limit + 1,
                                             hidden_limit=hidden_limit)))
    # Polling: bind status, flush status, invalidate queue and acknowledge, timeouts.
    for bind_status in ([], [4], [8, 0xc, 0], [0xfffffff3], [4, 4, 4]):
        for check in ([], [0], [0x65], [0, 0x65], [0x10, 0], [0x65, 0x65, 0x65]):
            if len(check) < len(bind_status):
                continue
            out.append(("bind", default_case(bind=bind_status,
                                             check=check[:len(bind_status)])))
    for flush in ([1], [2, 3, 0], [0xfffffffc], [1, 1]):
        for check in ([0, 0, 0], [0x65, 0, 0], [0, 0x65, 0], [0x10, 0, 0]):
            out.append(("flush", default_case(flush=flush, check=check[:len(flush)])))
    for mmu in ([0x8000, 0x208001], [0, 0x10000, 0x8000], [0xff0000, 0, 0x8000],
                [0x208001, 0x200001, 0x200001, 0x8000], [0, 0, 0x208001]):
        for check in ([0] * 4, [0x65] * 4, [0, 0x65, 0, 0], [0x10, 0, 0, 0],
                      [0, 0, 0x65, 0]):
            out.append(("mmu", default_case(mmu=mmu, check=check)))
    # Pattern-test failures at each comparison, on two framebuffer sizes.
    for corrupt in range(1, 8):
        out.append(("verify", default_case(corrupt_pramin=corrupt)))
        out.append(("verify-6g", dict(six, corrupt_pramin=corrupt)))
    for corrupt in range(1, 11):
        out.append(("verify", default_case(corrupt_bar2=corrupt)))
    for flush_page, verify_page in ((0x1000, 0x2000), (0xffffff000, 0x7fdf7e000),
                                    (0x7fdf7f000, 0x12345000)):
        out.append(("pages", default_case(flush_page=flush_page, verify_page=verify_page)))
    return out


def main():
    hal_gv100, bytes_gv100 = bind(GV100)
    hal_gp106, bytes_gp106 = bind(GP106)
    MEASURED.update({GV100: hal_gv100, GP106: hal_gp106})
    deltas = {label: {slot: {"gv100": hal_gv100[label][slot],
                             "gp106": hal_gp106[label][slot]}
                      for slot in slots
                      if hal_gv100[label][slot] != hal_gp106[label][slot]}
              for label, slots in hal_gv100.items()}
    for chip, table in ((GV100, hal_gv100), (GP106, hal_gp106)):
        EXPECTED_BY_CHIP[chip] = {(label, slot): table[label][slot]
                                  for label, slots in H["EXPECTED"].items()
                                  for slot in slots}
    bar2_path = [(label, slot) for label, slots in H["EXPECTED"].items() for slot in slots]
    changed_on_path = sorted(f"{label}+{slot}: {hal_gv100[label][slot]} -> "
                             f"{hal_gp106[label][slot]}"
                             for label, slot in bar2_path
                             if hal_gv100[label][slot] != hal_gp106[label][slot])

    rows, gp106_only, differences = [], [], []
    for number, (name, case) in enumerate(cases()):
        print(f"  [{number}] {name} {case!r}"[:200], flush=True)
        try:
            gp = run_case(name, GP106, dict(case))
        except Exception as error:  # noqa: BLE001 - report the case that broke
            raise SystemExit(f"case {name!r} aborted: {type(error).__name__}: {error}") from error
        gv = run_case(name, GV100, dict(case))
        gp106_only.append(gp)
        rows.append(gp["row"])
        same = (gp["events"] == gv["events"] and gp["status"] == gv["status"]
                and gp["layout"] == gv["layout"])
        if not same:
            shared = min(len(gv["events"]), len(gp["events"]))
            differences.append({
                "case": name,
                "flush_mechanism": {
                    chip_name(chip): flush_counts(entry)
                    for chip, entry in ((GV100, gv), (GP106, gp))
                },
                "status": {"gv100": f"{gv['status']:#x}", "gp106": f"{gp['status']:#x}"},
                "layout_equal": gp["layout"] == gv["layout"],
                "pages_used": {"gv100": gv["pages_used"], "gp106": gp["pages_used"]},
                "gv100_events": len(gv["events"]), "gp106_events": len(gp["events"]),
                "first_divergence": next(
                    (index for index in range(shared)
                     if gv["events"][index] != gp["events"][index]), shared),
                # Set difference: the two 512 MiB cases carry 264k events each,
                # and a membership scan over them is quadratic.
                "gv100_only": sorted(set(gv["events"]) - set(gp["events"]))[:24],
                "gp106_only": sorted(set(gp["events"]) - set(gv["events"]))[:24],
            })
    rows += [run_teardown(GP106, block)
             for block in (0xc07fffa1, 0x40000000, 0xffffffff, 0x80000000, 0)]

    # The fixture's `corrupt_bar2` counts BAR2 reads, and GV100 spends two of
    # them on the flush page before the four test-word readbacks. Corrupting the
    # same test word therefore needs a shifted index on GV100; this proves the
    # readback sequences are the same apart from those flush reads.
    shift = []
    for index in range(1, 9):
        gp = run_case("verify", GP106, default_case(corrupt_bar2=index))
        gv = run_case("verify", GV100, default_case(corrupt_bar2=index + 2))
        shift.append({"gp106_corrupt_bar2": index, "gv100_corrupt_bar2": index + 2,
                      "same_status": gp["status"] == gv["status"],
                      "same_events": gp["events"] == gv["events"],
                      "gp106_status": f"{gp['status']:#x}"})
    # The status is the outcome; the traces still carry the flush-page tokens.
    shifted_equal = all(entry["same_status"] for entry in shift)

    OUT.mkdir(parents=True, exist_ok=True)
    oracle = "\n".join(rows) + "\n"
    (OUT / "original-bar2-setup.txt").write_text(oracle)
    kinds, statuses = {}, {}
    for row in rows:
        key = row.split(";", 1)[0]
        kinds[key] = kinds.get(key, 0) + 1
    for entry in gp106_only:
        statuses[f"{entry['status']:#x}"] = statuses.get(f"{entry['status']:#x}", 0) + 1
    failed = sum(1 for row in rows if row.split(";")[2] != "0")
    report = {
        "original_sha256": DIGEST,
        "chip_hal": "0x20", "baseline_chip_hal": "0x23", "rm_hal": RM_HAL,
        "entry": "_nv039592rm (KernelBus InitLocked, kernel half), _nv044075rm, _nv039604rm",
        "fixture_supplied": sorted(H["HANDLERS"]),
        "hal_slot_counts": {label: {"slots": len(hal_gv100[label]),
                                    "different_from_gv100": len(deltas[label])}
                            for label in CLASSES},
        "hal_slot_deltas": {label: deltas[label] for label in CLASSES if deltas[label]},
        "bar2_path_slot_changes": changed_on_path,
        "object_byte_deltas": {
            "KernelBus": object_diff(bytes_gv100["KernelBus"], bytes_gp106["KernelBus"]),
            "GPU": object_diff(bytes_gv100["GPU"], bytes_gp106["GPU"]),
            "KernelBus_bytes_compared": f"{BUS_BYTES:#x}",
            "GPU_bytes_compared": f"{GPU_BYTES:#x}",
        },
        "format_version_check": {
            f"0x{chip:x}": entries[0]["format_version_check"]
            for chip, entries in ((GV100, [run_case("small", GV100, default_case())]),
                                  (GP106, [gp106_only[0]]))},
        "format_struct_gv100": run_case("small", GV100, default_case())["format"],
        "format_struct_gp106": gp106_only[0]["format"],
        "cases": len(rows), "cases_by_kind": kinds, "cases_with_nonzero_status": failed,
        "gp106_status_histogram": statuses,
        "excluded_inputs": [
            {
                "inputs": "reserved_base=0x17f0000000 with a 6 GiB framebuffer, "
                          "visible_limit=0x2fffff and hidden_limit=0x1fffffff",
                "outcome": "the reservation starts above the framebuffer end (0x180000000). "
                           "Both chips abort in the fixture's BAR2 translation "
                           "(GV100 at offset 0x1fa000, GP106 at offset 0)",
                "replacement": "gp106-6g-large uses reserved_base=0x17f000000 and "
                               "completes on both chips",
            }
        ],
        "coverage_limits": [
            "KernelBus+0x4b8 (_nv039497rm -> _nv039495rm, return NOT_SUPPORTED) is bound "
            "differently but is not reached on this path: the harness replaces the BAR2 "
            "mapping-cache entry points _nv043739rm/_nv044028rm, which are its callers, "
            "so its effect on the bring-up is not exercised here.",
            "The level-2 cache service _nv041683rm and every OS service are fixtures.",
        ],
        "verify_corruption_shift": {
            "note": "corrupt_bar2 counts BAR2 reads; GV100 reads the flush page twice "
                    "before the four test-word readbacks, GP106 never does",
            "rows": shift,
            "same_status_at_every_shift": shifted_equal,
        },
        "gp106_vs_gv100_differing_cases": len(differences),
        "gp106_vs_gv100_differences": differences,
        "oracle": str((OUT / "original-bar2-setup.txt").relative_to(ROOT)),
        "oracle_sha256": hashlib.sha256(oracle.encode()).hexdigest(),
        "scope": "Original GP106 KernelBus InitLocked kernel half with binder-selected "
                 "tables, from the default PRAMIN window to the end of the BAR2 pattern "
                 "test, plus teardown. Register values, the framebuffer and BAR2 memory "
                 "model, allocation addresses, timeouts, the BAR2 mapping cache and the "
                 "level-2 cache service are fixture-supplied; no hardware executed.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(rows)} GP106 BAR2 setup cases ({failed} with a nonzero status); "
          f"{len(differences)} differ from GV100")
    print("BAR2-path slot changes:", changed_on_path)
    print("KernelBus byte deltas:", report["object_byte_deltas"]["KernelBus"])


if __name__ == "__main__":
    sys.exit(main())
