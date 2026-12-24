#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Join transfer wall-time windows to read-only PCIe observations from the same boot.

Link samples bracket non-atomic sysfs reads. Overlap is temporal association,
not proof of link state throughout the transfer or causation of a bottleneck.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

CLOCK = "time.monotonic (same host only)"
BDF = re.compile(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", re.I)


def canonical_bdf(value):
    m = BDF.fullmatch(value) if isinstance(value, str) else None
    if not m or int(m[3], 16) > 31:
        raise ValueError("missing or malformed PCI identity")
    return f"{int(m[1], 16):04x}:{m[2].lower()}:{m[3].lower()}.{m[4]}"


def finite(value):
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError("invalid timestamp or rate")
    return float(value)


def interval(row):
    start = finite(row["monotonic_start_s"])
    end = finite(row["monotonic_end_s"])
    if end < start:
        raise ValueError("reversed timestamps")
    return start, end


def correlate(transfers, profile):
    e = transfers["transfer_evidence"]
    if e.get("schema") != 1 or profile.get("schema") != 2 or e.get("clock") != CLOCK or profile.get("clock") != CLOCK:
        raise ValueError("incompatible capture schemas or clocks")
    boot = e.get("boot_id_sha256")
    if not isinstance(boot, str) or not re.fullmatch(r"[0-9a-f]{64}", boot) or boot != profile.get("boot_id_sha256"):
        raise ValueError("same boot clock domain not established")
    bdf = canonical_bdf(e.get("pci_bdf"))
    if bdf != canonical_bdf(profile.get("endpoint")):
        raise ValueError("PCI endpoint mismatch")
    if e.get("round_trip_verified") is not True or e.get("d2d_verified") is not True:
        raise ValueError("transfer correctness not verified")
    link_samples = []
    last_start = -1
    for sample in profile["samples"]:
        a, b = interval(sample)
        if a < last_start:
            raise ValueError("link samples out of order")
        last_start = a
        links = sample["links"]
        if not links or canonical_bdf(links[0]["bdf"]) != bdf:
            raise ValueError("sample endpoint mismatch")
        rates = [finite(link["current_encoded_ceiling_GBps"]) for link in links if link["current_encoded_ceiling_GBps"] is not None]
        expected = min(rates) if rates else None
        complete = len(rates) == len(links)
        if sample.get("known_path_ceiling_GBps") != expected or sample.get("all_path_links_known") is not complete:
            raise ValueError("inconsistent path ceiling")
        link_samples.append((a, b, expected, complete))
    results = []
    names = set()
    for phase in e["phases"]:
        name = phase["name"]
        if name not in ("d2d", "h2d", "d2h") or name in names:
            raise ValueError("unknown or duplicate phase")
        names.add(name)
        intervals = [interval(row) for row in phase["samples"]]
        if not intervals or any(a >= b for a,b in intervals) or any(x[1] > y[0] for x,y in zip(intervals, intervals[1:])):
            raise ValueError("invalid transfer intervals")
        if name == "d2d":
            # D2D may use on-device memory rather than the PCIe link.
            continue
        size = finite(phase["bytes_per_copy"])
        if size <= 0 or phase.get("traffic_factor") != 1:
            raise ValueError("invalid host transfer traffic")
        rate = size * len(intervals) / sum(b-a for a,b in intervals) / 1e9
        if not math.isclose(rate, finite(phase["GBps"]), rel_tol=1e-9):
            raise ValueError("inconsistent transfer rate")
        # Half-open copy windows include a point sample at the start, but not a read ending there.
        overlap = [row for row in link_samples
                   if any(row[0] < b and (row[1] > a or row[0] == row[1] == a) for a, b in intervals)]
        contained = [row for row in overlap if any(a <= row[0] and row[1] <= b for a,b in intervals)]
        complete_rates = [row[2] for row in contained if row[3] and row[2] is not None]
        results.append({"phase": name, "measured_wall_GBps": rate,
                        "copy_count": len(intervals), "overlapping_link_samples": len(overlap),
                        "contained_link_samples": len(contained), "complete_contained_samples": len(complete_rates),
                        "observed_complete_ceiling_min_GBps": min(complete_rates) if complete_rates else None,
                        "observed_complete_ceiling_max_GBps": max(complete_rates) if complete_rates else None})
    if not {"h2d", "d2h"} <= names:
        raise ValueError("both host transfer directions required")
    return {"schema": 1, "endpoint": bdf, "phases": results,
            "scope": "Same-boot temporal correlation only. Link observations are encoded upper bounds, not bandwidth measurements. Missing or partial samples do not establish link limitation. Allocation wall time and transfer wall time are not DMA mapping or copy engine hardware timers."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfers", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    try:
        result = correlate(json.loads(args.transfers.read_text()), json.loads(args.profile.read_text()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
