import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("correlate", Path(__file__).resolve().parents[2] / "tools/correlate_pcie_evidence.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def fixture():
    def phase(name, start):
        return {"name": name, "bytes_per_copy": 1000000000, "traffic_factor": 1, "GBps": 1.,
                "samples": [{"monotonic_start_s": start, "monotonic_end_s": start+1}]}
    def link(start, end, rate):
        return {"monotonic_start_s": start, "monotonic_end_s": end,
                "links": [{"bdf": "0000:01:00.0", "current_encoded_ceiling_GBps": rate}],
                "known_path_ceiling_GBps": rate, "all_path_links_known": rate is not None}
    transfers = {"transfer_evidence": {"schema": 1, "clock": p.CLOCK, "boot_id_sha256": "a"*64,
        "pci_bdf": "00000000:01:00.0", "round_trip_verified": True, "d2d_verified": True,
        "phases": [phase("h2d", 10.), phase("d2h", 20.)]}}
    profile = {"schema": 2, "clock": p.CLOCK, "boot_id_sha256": "a"*64, "endpoint": "0000:01:00.0",
               "samples": [link(9.9,10.1,2.), link(10.2,10.3,4.), link(10.4,10.5,None), link(19.,19.5,8.)]}
    return transfers, profile


class CorrelationTest(unittest.TestCase):
    def test_overlap_partial_and_complete(self):
        t,l = fixture()
        out = p.correlate(t,l)
        self.assertEqual(out["endpoint"], "0000:01:00.0")
        h,d = out["phases"]
        self.assertEqual(h["overlapping_link_samples"], 3)
        self.assertEqual(h["contained_link_samples"], 2)
        self.assertEqual(h["complete_contained_samples"], 1)
        self.assertEqual(h["observed_complete_ceiling_min_GBps"], 4.)
        self.assertIsNone(d["observed_complete_ceiling_min_GBps"])

    def test_half_open_copy_window(self):
        transfers, profile = fixture()
        sample = profile["samples"][0]
        profile["samples"] = [sample]
        for start, end, count in [(9, 10, 0), (10, 10, 1), (10, 11, 1), (11, 11, 0), (11, 12, 0)]:
            with self.subTest(start=start, end=end):
                sample.update(monotonic_start_s=start, monotonic_end_s=end)
                phase = p.correlate(transfers, profile)["phases"][0]
                self.assertEqual(phase["overlapping_link_samples"], count)

    def test_different_boot_or_endpoint_is_not_comparable(self):
        for field,value in [("boot_id_sha256", "b"*64), ("endpoint", "0000:02:00.0"), ("boot_id_sha256", None)]:
            t,l = fixture()
            l[field] = value
            with self.assertRaises(ValueError):
                p.correlate(t,l)

    def test_invalid_claims_and_times_rejected(self):
        for value in (10**400, float("inf"), float("nan"), -1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid timestamp or rate"):
                p.finite(value)
        t,l = fixture()
        t["transfer_evidence"]["phases"][0]["GBps"] = 2.
        with self.assertRaisesRegex(ValueError, "inconsistent transfer rate"):
            p.correlate(t,l)
        t,l = fixture()
        l["samples"][1]["known_path_ceiling_GBps"] = 99.
        with self.assertRaisesRegex(ValueError, "inconsistent path ceiling"):
            p.correlate(t,l)
        t,l = fixture()
        l["samples"][1]["monotonic_end_s"] = 0.
        with self.assertRaisesRegex(ValueError, "reversed"):
            p.correlate(t,l)
