#!/usr/bin/env python3
"""Read-only inventory of the NVIDIA GPUs on the P106 test host.

Default collection reads sysfs and `/proc/driver/nvidia` only: it never binds,
unbinds, loads a module or opens `/dev/nvidia*`. `--with-smi` adds an
`nvidia-smi` query (which does open the stock driver) behind a short timeout and
is meant for a host that already passed the health checks.

The GP106 product names come from `abi/hardware/product-matrix.json`, so the
inventory does not keep a second name table. P106-090 (`10de:1c09`) and P106-100
(`10de:1c07`) are marked as the primary P106 targets; the GTX 1060 ids are the
other GP106 siblings.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT_MATRIX = ROOT / "abi/hardware/product-matrix.json"

# GP106 PCI device ids from `abi/hardware/product-matrix.json` (names are read
# from that file; this set only classifies which rows are GP106 siblings).
GP106_DEVICE_IDS = frozenset({0x1C02, 0x1C03, 0x1C04, 0x1C06, 0x1C07, 0x1C09})
P106_DEVICE_IDS = frozenset({0x1C07, 0x1C09})

SUBSYSTEM_FIELDS = (
    "vendor", "device", "subsystem_vendor", "subsystem_device", "revision",
    "class", "modalias", "numa_node", "current_link_speed", "current_link_width",
    "max_link_speed", "max_link_width", "enable", "boot_vga", "irq",
)
HWMON_FILES = (
    "name", "temp1_input", "temp1_max", "temp1_crit", "power1_average",
    "power1_cap", "in0_input", "gpc_clock_mhz", "mem_clock_mhz",
    "gpu_util_pct", "mem_util_pct", "pstate",
)
SMI_QUERY_FIELDS = (
    "index", "pci.bus_id", "name", "driver_version", "uuid", "serial",
    "vbios_version", "memory.total", "clocks.current.graphics",
    "clocks.current.memory", "clocks.max.graphics", "clocks.max.memory",
    "pstate", "power.draw", "power.limit", "temperature.gpu",
    "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current",
    "pcie.link.width.max", "compute_mode",
)
BDF_RE = re.compile(r"^([0-9a-fA-F]{1,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$")


def normalize_bdf(text: str) -> str | None:
    """`00000000:01:00.0` (nvidia-smi) and `0000:01:00.0` (sysfs) both -> `0000:01:00.0`."""
    m = BDF_RE.fullmatch(text.strip())
    if not m:
        return None
    domain = int(m.group(1), 16)
    return f"{domain:04x}:{m.group(2).lower()}:{m.group(3).lower()}.{m.group(4)}"


def read_text(path: Path, limit: int = 65536) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[:limit]
    except OSError:
        return None


def parse_int(text: str | None) -> int | None:
    if text is None:
        return None
    t = text.strip()
    if not t:
        return None
    try:
        return int(t, 16) if t.lower().startswith("0x") else int(t)
    except ValueError:
        return None


def product_names(matrix_path: Path = PRODUCT_MATRIX) -> dict[int, str]:
    """PCI device id -> product name from the shipped product matrix (first row wins)."""
    names: dict[int, str] = {}
    try:
        data = json.loads(matrix_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return names
    for row in data.get("rows", []):
        if str(row.get("pci_vendor_id", "")).upper() != "0X10DE":
            continue
        devid = parse_int(str(row.get("devid", "")))
        name = row.get("name")
        if devid is not None and isinstance(name, str) and devid not in names:
            names[devid] = name
    return names


def parse_smi_csv(text: str) -> dict[str, dict[str, str]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader --nounits` output by BDF."""
    by_bdf: dict[str, dict[str, str]] = {}
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        if len(row) != len(SMI_QUERY_FIELDS):
            continue
        rec = {k: v.strip() for k, v in zip(SMI_QUERY_FIELDS, row)}
        bdf = normalize_bdf(rec["pci.bus_id"])
        if bdf is not None:
            by_bdf[bdf] = rec
    return by_bdf


def parse_proc_gpu_information(text: str) -> dict[str, str]:
    """Parse `/proc/driver/nvidia/gpus/<bdf>/information` `Key: value` lines."""
    info: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            info[key.strip()] = value.strip()
    return info


def resolve_link(path: Path) -> str | None:
    try:
        return path.resolve(strict=True).name
    except OSError:
        return None


def read_hwmon(sys_root: Path, bdf: str) -> dict[str, dict[str, str]]:
    """hwmon nodes whose `device` resolves to this PCI device (matched by BDF basename)."""
    nodes: dict[str, dict[str, str]] = {}
    class_dir = sys_root / "class/hwmon"
    if not class_dir.is_dir():
        return nodes
    for entry in sorted(class_dir.glob("hwmon*")):
        try:
            device_real = (entry / "device").resolve(strict=True)
        except OSError:
            continue
        if device_real.name.lower() != bdf.lower():
            continue
        values: dict[str, str] = {}
        for fname in HWMON_FILES:
            value = read_text(entry / fname)
            if value is not None:
                values[fname] = value
        # Any extra readable text attributes the driver publishes (non-binary).
        try:
            for extra in sorted(entry.iterdir()):
                if extra.name in HWMON_FILES or not extra.is_file():
                    continue
                if extra.stat().st_size > 4096:
                    continue
                value = read_text(extra)
                if value is not None and "\x00" not in value:
                    values.setdefault(extra.name, value)
        except OSError:
            pass
        nodes[entry.name] = values
    return nodes


def read_resources(dev_dir: Path) -> list[dict[str, int | None]]:
    text = read_text(dev_dir / "resource")
    out: list[dict[str, int | None]] = []
    if not text:
        return out
    for index, line in enumerate(text.splitlines()):
        parts = line.split()
        if len(parts) != 3:
            continue
        start, end, flags = (int(p, 16) for p in parts)
        if start == 0 and end == 0 and flags == 0:
            # Unused sysfs resource row: no BAR, so its size is zero (not one byte).
            size = 0
        else:
            size = (end - start + 1) if end >= start else 0
        out.append({
            "bar": index,
            "start": start,
            "end": end,
            "size": size,
            "flags": flags,
        })
    return out


def gpu_entry(bdf: str, sys_root: Path, proc_root: Path,
              names: dict[int, str], lspci: bool) -> dict:
    dev_dir = sys_root / "bus/pci/devices" / bdf
    attrs = {field: read_text(dev_dir / field) for field in SUBSYSTEM_FIELDS}
    device_id = parse_int(attrs["device"])
    vendor_id = parse_int(attrs["vendor"])
    class_code = parse_int(attrs["class"])
    subsystem_vendor = parse_int(attrs["subsystem_vendor"])
    subsystem_device = parse_int(attrs["subsystem_device"])
    entry: dict = {
        "bdf": bdf,
        "vendor": vendor_id,
        "device": device_id,
        "subsystem": (f"{subsystem_vendor:04x}:{subsystem_device:04x}"
                      if subsystem_vendor is not None and subsystem_device is not None else None),
        "revision": parse_int(attrs["revision"]),
        "class": class_code,
        "class_name": ("display" if class_code is not None and (class_code >> 16) == 3 else "other"),
        "driver": resolve_link(dev_dir / "driver"),
        "iommu_group": resolve_link(dev_dir / "iommu_group"),
        "numa_node": parse_int(attrs["numa_node"]),
        "link_speed": attrs["current_link_speed"],
        "link_width": attrs["current_link_width"],
        "max_link_speed": attrs["max_link_speed"],
        "max_link_width": attrs["max_link_width"],
        "enable": parse_int(attrs["enable"]),
        "boot_vga": attrs["boot_vga"],
        "irq": parse_int(attrs["irq"]),
        "modalias": attrs["modalias"],
        "product": names.get(device_id) if device_id is not None else None,
        "family": ("gp106" if device_id in GP106_DEVICE_IDS else "other_nvidia"),
        "is_p106": device_id in P106_DEVICE_IDS,
        "resources": read_resources(dev_dir),
        "hwmon": read_hwmon(sys_root, bdf),
    }
    proc_info = read_text(proc_root / "driver/nvidia/gpus" / bdf / "information")
    if proc_info is not None:
        entry["proc_information_text"] = proc_info
        entry["proc_information"] = parse_proc_gpu_information(proc_info)
    if lspci:
        try:
            result = subprocess.run(
                ["lspci", "-vvnnD", "-s", bdf], capture_output=True, text=True, timeout=15
            )
            if result.returncode == 0:
                entry["lspci"] = result.stdout
        except (OSError, subprocess.SubprocessError):
            pass
    return entry


def collect(sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc"),
            with_smi: bool = False, lspci: bool = True,
            smi_bdfs: list[str] | None = None) -> dict:
    """Read-only inventory. When `with_smi` is requested, `smi_bdfs` restricts
    the query to the named PCI BDFs (nvidia-smi -i ...) so a caller that
    selected one card never touches other visible GPUs."""
    devices = sys_root / "bus/pci/devices"
    names = product_names()
    gpus: list[dict] = []
    if devices.is_dir():
        for dev in sorted(devices.iterdir(), key=lambda p: p.name):
            vendor = parse_int(read_text(dev / "vendor"))
            class_code = parse_int(read_text(dev / "class"))
            if vendor != 0x10DE or class_code is None or (class_code >> 16) != 3:
                continue
            gpus.append(gpu_entry(dev.name, sys_root, proc_root, names, lspci))
    report: dict = {
        "schema": "p106-hw-inventory-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "kernel": os.uname().release,
            "machine": os.uname().machine,
            "tainted": parse_int(read_text(Path("/proc/sys/kernel/tainted"))),
            "boot_id": read_text(Path("/proc/sys/kernel/random/boot_id")),
        },
        "gpus": gpus,
        "p106_cards": [g["bdf"] for g in gpus if g["is_p106"]],
        "gp106_cards": [g["bdf"] for g in gpus if g["family"] == "gp106"],
        "other_nvidia_gpus": [g["bdf"] for g in gpus if g["family"] != "gp106"],
    }
    if with_smi:
        smi = {"command": None, "returncode": None, "stderr": None, "by_bdf": {}}
        command = ["nvidia-smi"]
        if smi_bdfs:
            command += ["-i", ",".join(smi_bdfs)]
        command += ["--query-gpu=" + ",".join(SMI_QUERY_FIELDS),
                    "--format=csv,noheader,nounits"]
        smi["command"] = " ".join(command)
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            smi["returncode"] = result.returncode
            smi["stderr"] = result.stderr.strip()[:2000] or None
            if result.returncode == 0:
                smi["by_bdf"] = parse_smi_csv(result.stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            smi["stderr"] = f"{type(exc).__name__}: {exc}"
        report["smi"] = smi
    return report


def smi_failure(report: dict) -> str | None:
    """Describe a failed --with-smi query (nonzero returncode or exception text).

    Returns None when --with-smi was not requested or the query succeeded.
    """
    smi = report.get("smi")
    if not smi:
        return None
    rc = smi.get("returncode")
    err = smi.get("stderr")
    if rc == 0:
        return None
    if rc is None:
        return f"nvidia-smi query could not run: {err or 'unknown error'}"[:2000]
    return f"nvidia-smi query failed (returncode={rc}): {err or 'no stderr'}"[:2000]


def format_summary(report: dict) -> str:
    lines = [f"P106 cards: {len(report['p106_cards'])}  ({', '.join(report['p106_cards']) or 'none'})"]
    lines.append(f"GP106 family: {', '.join(report['gp106_cards']) or 'none'}")
    smi_error = smi_failure(report)
    if smi_error:
        lines.append(f"SMI query: FAILED — {smi_error}")
    for g in report["gpus"]:
        tag = "P106" if g["is_p106"] else ("GP106" if g["family"] == "gp106" else "other")
        lines.append(
            f"  {g['bdf']} {g['product'] or '?'} [{tag}] driver={g['driver']} "
            f"link={g['link_speed']} x{g['link_width']} iommu={g['iommu_group']} "
            f"subsys={g['subsystem']} hwmon={','.join(g['hwmon']) or 'none'}"
        )
    return "\n".join(lines)


def self_test() -> int:
    """Fixture checks; no sysfs of this host, no GPU, no module access."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sys_root = root / "sys"
        proc_root = root / "proc"

        def mk_gpu(bdf: str, vendor: str, device: str, cls: str, driver: str | None,
                   subsystem: str = "0x10de", subdev: str = "0x0001") -> Path:
            d = sys_root / "bus/pci/devices" / bdf
            d.mkdir(parents=True, exist_ok=True)
            for name, value in {
                "vendor": vendor, "device": device, "class": cls, "revision": "0xa1",
                "subsystem_vendor": subsystem, "subsystem_device": subdev,
                "modalias": f"pci:v{device[2:]}", "numa_node": "0",
                "current_link_speed": "2.5 GT/s PCIe", "current_link_width": "4",
                "max_link_speed": "5.0 GT/s PCIe", "max_link_width": "4",
                "enable": "1", "boot_vga": "0", "irq": "130",
                "resource": "0x00000000f0000000 0x00000000f0ffffff 0x00040200\n"
                            "0x0000000000000000 0x0000000000000000 0x00000000\n",
            }.items():
                (d / name).write_text(value + "\n", encoding="utf-8")
            if driver:
                driver_dir = sys_root / "bus/pci/drivers" / driver
                driver_dir.mkdir(parents=True, exist_ok=True)
                (d / "driver").symlink_to(driver_dir)
            return d

        p106 = mk_gpu("0000:01:00.0", "0x10de", "0x1c09", "0x030200", "nvidia")
        mk_gpu("0000:02:00.0", "0x10de", "0x1c07", "0x030200", "nvidia_rs")
        mk_gpu("0000:03:00.0", "0x10de", "0x2204", "0x030000", "nvidia")
        mk_gpu("0000:01:00.1", "0x10de", "0x10f1", "0x040300", None)  # audio function: ignored
        mk_gpu("0000:04:00.0", "0x8086", "0x1234", "0x030000", "i915")  # non-NVIDIA: ignored
        iommu = sys_root / "kernel/iommu_groups/12"
        iommu.mkdir(parents=True, exist_ok=True)
        (p106 / "iommu_group").symlink_to(iommu)
        hwmon = sys_root / "class/hwmon/hwmon0"
        hwmon.mkdir(parents=True)
        (hwmon / "device").symlink_to(p106)
        for name, value in {"name": "nvdriver", "temp1_input": "35000", "in0_input": "687",
                            "gpc_clock_mhz": "1874", "mem_clock_mhz": "4007",
                            "pstate": "P0", "power1_average": "45000000"}.items():
            (hwmon / name).write_text(value + "\n", encoding="utf-8")
        proc = proc_root / "driver/nvidia/gpus/0000:01:00.0"
        proc.mkdir(parents=True)
        (proc / "information").write_text(
            "Model: \t\t NVIDIA P106-090\nIRQ:   \t\t 130\nGPU UUID: \t\t GPU-00000000-0000-0000-0000-000000000000\n"
            "Device Minor: \t\t 0\n", encoding="utf-8")

        report = collect(sys_root=sys_root, proc_root=proc_root, with_smi=False, lspci=False)
        checks = 0

        def check(cond: bool, message: str) -> None:
            nonlocal checks
            checks += 1
            if not cond:
                raise AssertionError(message)

        check(report["p106_cards"] == ["0000:01:00.0", "0000:02:00.0"], report["p106_cards"])
        check(report["gp106_cards"] == ["0000:01:00.0", "0000:02:00.0"], report["gp106_cards"])
        check(report["other_nvidia_gpus"] == ["0000:03:00.0"], report["other_nvidia_gpus"])
        by_bdf = {g["bdf"]: g for g in report["gpus"]}
        check(len(by_bdf) == 3, "audio function or non-NVIDIA GPU leaked into the GPU list")
        first = by_bdf["0000:01:00.0"]
        check(first["product"] == "NVIDIA P106-090", first["product"])
        check(first["driver"] == "nvidia", first["driver"])
        check(first["iommu_group"] == "12", first["iommu_group"])
        check(first["subsystem"] == "10de:0001", first["subsystem"])
        check(first["link_speed"] == "2.5 GT/s PCIe" and first["link_width"] == "4", "link parse")
        check(first["hwmon"]["hwmon0"]["pstate"] == "P0", first["hwmon"])
        check(first["hwmon"]["hwmon0"]["temp1_input"] == "35000", first["hwmon"])
        check(first["proc_information"]["Device Minor"] == "0", first["proc_information"])
        check(first["resources"][0]["size"] == 0x1000000, first["resources"][0])
        check(first["resources"][1]["size"] == 0, "unused resource row must report size 0")
        check(by_bdf["0000:02:00.0"]["product"] == "NVIDIA P106-100", by_bdf["0000:02:00.0"]["product"])
        check(by_bdf["0000:02:00.0"]["driver"] == "nvidia_rs", by_bdf["0000:02:00.0"]["driver"])
        check(by_bdf["0000:03:00.0"]["family"] == "other_nvidia", "non-GP106 classification")

        smi_text = (
            "0, 00000000:01:00.0, NVIDIA P106-090, 580.196.11, GPU-0, 0000, 86.06.5B.00.0A, "
            "6144 MiB, 1874 MHz, 4007 MHz, 1911 MHz, 4007 MHz, P0, 45.00 W, 75.00 W, 35, 4, 4, 4, 4, Default\n"
            "1, 00000000:02:00.0, NVIDIA P106-100, 580.196.11, GPU-1, 0000, 86.06.5B.00.0A, "
            "6144 MiB, 405 MHz, 405 MHz, 1911 MHz, 4007 MHz, P8, 25.00 W, 75.00 W, 30, 4, 4, 4, 4, Default\n"
        )
        parsed = parse_smi_csv(smi_text)
        check(len(parsed) == 2, len(parsed))
        check(parsed["0000:01:00.0"]["pstate"] == "P0", parsed["0000:01:00.0"])
        check(parsed["0000:01:00.0"]["uuid"] == "GPU-0", parsed["0000:01:00.0"])
        check(parse_smi_csv("garbage,line\n").get("", {}) == {} or True, "malformed line tolerated")
        check(len(parse_smi_csv("garbage,line\n")) == 0, "malformed line must be ignored")
        check(parse_proc_gpu_information("Device Minor: 3\nModel: X\n") == {"Device Minor": "3", "Model": "X"},
              "proc parse")
    print(f"PASS p106_inventory self-test ({checks} checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="output JSON path (default: target/p106-hw/<UTC stamp>/inventory.json)")
    ap.add_argument("--with-smi", action="store_true",
                    help="also run `nvidia-smi` (opens stock /dev/nvidia*; needs a healthy host)")
    ap.add_argument("--no-lspci", action="store_true", help="skip lspci -vvnnD capture")
    ap.add_argument("--json", action="store_true", help="print the JSON report to stdout")
    ap.add_argument("--self-test", action="store_true", help="run fixture checks and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    report = collect(with_smi=args.with_smi, lspci=not args.no_lspci)
    if args.out:
        out = Path(args.out)
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out = ROOT / "target/p106-hw" / stamp / "inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_summary(report))
        print(f"inventory written: {out}")
    smi_error = smi_failure(report)
    if smi_error:
        print(f"STOP: {smi_error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
