import ctypes
from pathlib import Path
import unittest
from unittest.mock import patch
import sys

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "tools"), *sys.path]):
    import cuda_transfer_bench as perf


class PhaseTest(unittest.TestCase):
    def test_synchronized_samples_and_units(self):
        calls = []
        ticks = iter([10., 10.25, 11., 11.5])
        p = perf.measure_phase("d2d", 1000000000, 2, lambda: calls.append("copy"),
                               lambda: calls.append("sync"), traffic_factor=2, clock=lambda: next(ticks))
        self.assertEqual(calls, ["sync", "copy", "sync", "copy", "sync"])
        self.assertAlmostEqual(p["GBps"], 4/.75)
        self.assertEqual(p["samples"][1]["monotonic_end_s"], 11.5)

    def test_error_propagates(self):
        def bad():
            raise RuntimeError("copy failed")
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            perf.measure_phase("h2d", 4, 1, bad, lambda: None)
        with self.assertRaisesRegex(RuntimeError, "nonpositive"):
            perf.measure_phase("h2d", 4, 1, lambda: None, lambda: None, clock=lambda: 1.)
        with self.assertRaises(ValueError):
            perf.measure_phase("h2d", 0, 1, lambda: None, lambda: None)


class FakeCuda:
    def __init__(self, no_op=None):
        self.alloc = {}
        self.no_op = no_op

    @staticmethod
    def addr(value):
        return value.value if isinstance(value, (ctypes.c_void_p, ctypes.c_uint64)) else value

    def allocate(self, out, size):
        buf = ctypes.create_string_buffer(size)
        addr = ctypes.addressof(buf)
        out._obj.value = addr
        self.alloc[addr] = buf
        return 0

    cuMemAlloc_v2 = cuMemAllocHost_v2 = allocate

    def cuMemsetD32_v2(self, dst, word, count):
        ctypes.memmove(self.addr(dst), word.to_bytes(4, "little") * count, count * 4)
        return 0

    def copy(self, kind, dst, src, count):
        if self.no_op != kind:
            ctypes.memmove(self.addr(dst), self.addr(src), count)
        return 0

    def cuMemcpyDtoD_v2(self, *args):
        return self.copy("d2d", *args)

    def cuMemcpyHtoD_v2(self, *args):
        return self.copy("h2d", *args)

    def cuMemcpyDtoH_v2(self, *args):
        return self.copy("d2h", *args)

    def cuCtxSynchronize(self):
        return 0

    def free(self, ptr):
        del self.alloc[self.addr(ptr)]
        return 0

    cuMemFree_v2 = cuMemFreeHost = free


class TransferTest(unittest.TestCase):
    def run_mock(self, fake):
        with patch.object(ctypes, "CDLL", return_value=fake), patch.object(perf, "bind"):
            return perf.bench_pcie_and_d2d(d2d_bytes=32, pcie_bytes=12, include_evidence=True)

    def test_sizes_rejected_before_native_access(self):
        limit=min(sys.maxsize, ctypes.c_size_t(-1).value)
        for d,h in ((limit+1,4),(8,limit+1),(True,4),(8,4.0),(0,4),(4,8),(5,4)):
            with self.subTest(d=d,h=h), patch.object(ctypes,'CDLL') as native:
                with self.assertRaises(ValueError):
                    perf.bench_pcie_and_d2d(d2d_bytes=d,pcie_bytes=h)
                native.assert_not_called()

    def test_exact_data_and_cleanup(self):
        f = FakeCuda()
        result = self.run_mock(f)
        self.assertFalse(f.alloc)
        e = result["transfer_evidence"]
        self.assertTrue(e["round_trip_verified"] and e["d2d_verified"])
        self.assertEqual([len(p["samples"]) for p in e["phases"]], [20, 10, 10])
        self.assertIsNone(e["pci_bdf"])
        self.assertIn("hbm_d2d_gbps", result)

    def test_failed_release_does_not_skip_other_allocations(self):
        class BadFree(FakeCuda):
            def cuMemFreeHost(self, ptr):
                self.free(ptr)
                return 7

        fake = BadFree()
        with self.assertRaisesRegex(RuntimeError, "cuMemFreeHost.*7"):
            self.run_mock(fake)
        self.assertFalse(fake.alloc)

    def test_dirty_reused_destination_cannot_hide_d2d_noop(self):
        class DirtyCuda(FakeCuda):
            def allocate(self, out, size):
                result = super().allocate(out, size)
                ctypes.memmove(out._obj.value, b"\xa5" * (size // 2) + b"\x5a" * (size // 2), size)
                return result
            cuMemAlloc_v2 = cuMemAllocHost_v2 = allocate
        f = DirtyCuda("d2d")
        with self.assertRaisesRegex(RuntimeError, "D2D.*incorrect"):
            self.run_mock(f)
        self.assertFalse(f.alloc)

    def test_corrupt_measured_d2h_cannot_be_hidden_by_later_verification(self):
        class CorruptCuda(FakeCuda):
            def __init__(self):
                super().__init__()
                self.timed = False
            def copy(self, kind, dst, src, count):
                result = super().copy(kind, dst, src, count)
                if kind == "d2h" and self.timed:
                    ctypes.memset(self.addr(dst), 0x11, count)
                return result
        f = CorruptCuda()
        original = perf.measure_phase
        def corrupt_during_measurement(name, *args, **kwargs):
            f.timed = name == "d2h"
            try:
                return original(name, *args, **kwargs)
            finally:
                f.timed = False
        with patch.object(perf, "measure_phase", side_effect=corrupt_during_measurement):
            with self.assertRaisesRegex(RuntimeError, "D2H.*incorrect"):
                self.run_mock(f)
        self.assertFalse(f.alloc)

    def test_silent_transfer_failure_is_detected_and_cleaned_up(self):
        for kind in ("d2d", "h2d", "d2h"):
            with self.subTest(kind=kind):
                f = FakeCuda(kind)
                with self.assertRaisesRegex(RuntimeError, "incorrect"):
                    self.run_mock(f)
                self.assertFalse(f.alloc)
