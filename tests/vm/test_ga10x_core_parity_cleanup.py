#!/usr/bin/env python3
"""Offline checks for GA10x parity verdicts and cleanup with fake CUDA, NVML and guest files."""
import ctypes, importlib.util, os

spec = importlib.util.spec_from_file_location(
    "ga10x", os.path.join(os.path.dirname(__file__), "..", "..", "tools", "vm", "ga10x_core_parity.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def must(cond, msg=""):
    """assert that survives python -O (validate_all.sh may inherit PYTHONOPTIMIZE)"""
    if not cond:
        raise AssertionError(msg)


class FakeCU:
    def __init__(self, fail=()):
        self.calls, self.fail = [], dict(fail)

    def has(self, name):
        return False

    def raw(self, name, *a):
        self.calls.append(name)
        if name in ("cuStreamCreate", "cuStreamEndCapture", "cuGraphInstantiateWithFlags") and name not in self.fail:
            next(x for x in a if hasattr(x, "_obj"))._obj.value = 1  # fake non-null handle
        return self.fail.get(name, 0)

    def call(self, name, *a):
        rc = self.raw(name, *a)
        if rc:
            raise m.CudaError(name, rc, "fake")
        return rc


class FakeG:
    def __init__(self, cu, launch_fails=False):
        self.cu, self.launch_fails = cu, launch_fails
        self.dev, self.freed, self.allocated = ctypes.c_int(0), [], []

    def alloc(self, n):
        self.allocated.append(0x1000 + len(self.allocated))  # distinct handle per allocation
        return self.allocated[-1]

    def free(self, p): self.freed.append(p)
    def h2d(self, *a): pass
    def sync(self): pass

    def d2h(self, p, n): return b"".join((i + 1).to_bytes(4, "little") for i in range(n // 4))

    def launch(self, *a):
        if self.launch_fails:
            raise RuntimeError("launch boom")


def expect(fn, g, text):
    try:
        fn(g)
    except Exception as e:
        must(text in str(e), (text, str(e)))
        return
    raise AssertionError(f"expected failure containing {text!r}")


def binding_cases():
    # CUDA ordinal 0 and NVML index 0 must be the same GPU (case/domain-width insensitive)
    m.require_same_gpu({"busid": "00000000:B3:00.0"}, "0000:b3:00.0")
    for st, cuda in (({"busid": "00000000:b3:00.0"}, "0000:b4:00.0"), ({}, "0000:b3:00.0")):
        try:
            m.require_same_gpu(st, cuda)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"different GPU accepted: {st} {cuda}")


def hwmon_cases():
    import tempfile
    # hwmon: two nvdriver nodes, the one bound to the tested BDF must be chosen; unknown BDF finds nothing
    tmp = tempfile.TemporaryDirectory()
    root = tmp.name
    for i, bdf in enumerate(("0000:01:00.0", "0000:b3:00.0")):
        hw = os.path.join(root, f"hwmon{i}")
        os.makedirs(os.path.join(root, "pci", bdf))
        os.mkdir(hw)
        open(os.path.join(hw, "name"), "w").write("nvdriver\n")
        os.symlink(os.path.join(root, "pci", bdf), os.path.join(hw, "device"))
    must(m.find_hwmon("00000000:B3:00.0", root) == os.path.join(root, "hwmon1"), "wrong hwmon for b3")
    must(m.find_hwmon("0000:01:00.0", root) == os.path.join(root, "hwmon0"), "wrong hwmon for 01")
    must(m.find_hwmon("0000:99:00.0", root) is None, "hwmon found for an absent device")
    must(m.find_hwmon("", root) == os.path.join(root, "hwmon0"), "unbound lookup")
    tmp.cleanup()


def nvml_cases():
    import tempfile
    MiB = 1 << 20
    # NVML v2 (readings differ on whether used contains reserved: either reading is accepted); stock idle capture
    must(m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 32495 * MiB), "stock idle values rejected")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 4096 * MiB, 32495 * MiB), "over-reported used accepted")
    must(not m.memory_v2_consistent(0, 0, 0, 0), "zero total accepted")
    # the other reading (used contains reserved): 274 reserved inside 274 used, free 32494
    must(m.memory_v2_consistent(32768 * MiB, 274 * MiB, 274 * MiB, 32494 * MiB), "used-includes-reserved reading rejected")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 274 * MiB, 32494 * MiB + 1), "used + free above total accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 4096 * MiB, 32494 * MiB), "over-reported used (reading 2) accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 40000 * MiB, 0, 32768 * MiB), "reserved above total accepted")
    # neither reading: free too small, or free not reduced by reserved (round-11 bug of the first either-sum form)
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 0), "free=0 accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 32768 * MiB), "free not reduced by reserved accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 100 * MiB, 32768 * MiB), "used below reserved, sum too big accepted")
    # CUmemAllocationProp is 32 bytes (allocFlags is 8)
    must(ctypes.sizeof(m.CuMemAllocationProp) == 32 and ctypes.sizeof(m.CuMemAllocFlags) == 8, "alloc prop layout")
    # ProcView: `mount` missing -> RuntimeError and no leaked directory
    made, o_isfile, o_run, o_mk = [], m.os.path.isfile, m.subprocess.run, m.tempfile.mkdtemp
    m.os.path.isfile = lambda p: False
    m.tempfile.mkdtemp = lambda **k: made.append(o_mk(**k)) or made[-1]
    def nomount(*a, **k):
        raise FileNotFoundError("mount")
    m.subprocess.run = nomount
    try:
        try:
            m.ProcView().__enter__()
        except RuntimeError as e:
            must("fresh proc mount failed" in str(e), e)
        else:
            raise AssertionError("ProcView entered without mount")
        must(len(made) == 1 and not os.path.exists(made[0]), made)
    finally:
        m.os.path.isfile, m.subprocess.run, m.tempfile.mkdtemp = o_isfile, o_run, o_mk
    # An unlaunchable umount must not hide a body error or remove a live mount.
    import contextlib
    import io
    from unittest.mock import patch
    for body_fails in (False, True):
        pv = m.ProcView()
        pv.mnt = "/fake/procview"
        original = ValueError("body failed")
        stderr = io.StringIO()
        with patch.object(m.subprocess, "run", side_effect=FileNotFoundError("umount")), \
             patch.object(m.os, "rmdir") as remove, contextlib.redirect_stderr(stderr):
            if body_fails:
                try:
                    try:
                        raise original
                    finally:
                        pv.__exit__(*__import__("sys").exc_info())
                except ValueError as e:
                    must(e is original, "body exception was replaced")
                else:
                    raise AssertionError("body exception was suppressed")
                must("WARNING: umount /fake/procview failed" in stderr.getvalue(), stderr.getvalue())
            else:
                try:
                    pv.__exit__(None, None, None)
                except RuntimeError as e:
                    must("umount /fake/procview failed" in str(e), str(e))
                else:
                    raise AssertionError("failed umount was ignored")
            must(not remove.called, "rmdir attempted under a potentially live mount")
    # a requested lane that only skipped is not a pass
    import argparse
    ns = lambda pw: argparse.Namespace(allow_power_limit_test=pw)
    skipped = [("nvml_power_limit_roundtrip", "SKIP", False)]
    must(m.unrun_requested(skipped, ns(False)) == [], "unrequested lane flagged")
    must(len(m.unrun_requested(skipped, ns(True))) == 1, "skipped power lane accepted")
    must(m.unrun_requested([("nvml_power_limit_roundtrip", "PASS", False)], ns(True)) == [], "ran lane flagged")
    os.environ["GA10X_ALLOW_POWER_LIMIT_TEST"] = "1"
    try:
        must(m.unrun_requested(skipped, ns(False)) == ["nvml_power_limit_roundtrip_requested_not_run"], "env opt-in not seen")
    finally:
        os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    # rows that did not do the check are SKIP, with the reason
    class FakeNv:
        h = 0
        def __init__(self, lim=None, enf=None): self.lim, self.enf = lim, enf
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetPowerUsage": 100000, "nvmlDeviceGetPowerManagementLimit": self.lim,
                    "nvmlDeviceGetEnforcedPowerLimit": self.enf}[name]
        def opt(self, name, h, mn, mx):
            mn._obj.value, mx._obj.value = 100000, 300000
            return True
    os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    for nvf in (FakeNv(), FakeNv(lim=200000)):
        try:
            m.check_nvml_power(nvf, {})
        except m.Skip as e:
            must("no set/readback round trip" in str(e), e)
        else:
            raise AssertionError("power row passed without a round trip")
    cu = FakeCU(); g = FakeG(cu); g.d2h = lambda p, n: (5).to_bytes(4, "little") * (n // 4)
    try:
        m.check_graph(g)
    except m.Skip as e:
        must("cuGraphExecUpdate" in str(e) and len(g.allocated) == 2 and sorted(g.freed) == sorted(g.allocated), (e, g.freed))
    else:
        raise AssertionError("graph row passed without the update")
    # managed: data compare ok but advise/prefetch NOT_SUPPORTED -> Skip; a wrong value still FAILs
    class ManCU(FakeCU):
        bufs = []
        def raw(self, name, *a):
            if name == "cuMemAllocManaged":
                b = (ctypes.c_uint32 * 65536)(); self.bufs.append(b)
                a[0]._obj.value = ctypes.addressof(b)
                self.calls.append(name)
                return 0
            return super().raw(name, *a)
    class ManG(FakeG):
        corrupt = False
        def launch(self, name, grid, blk, st, *p):
            n = 65536
            if name == "vec_add":
                A, B, C = (ctypes.c_float * n).from_address(p[0].value), (ctypes.c_float * n).from_address(p[1].value), (ctypes.c_float * n).from_address(p[2].value)
                for i in range(n):
                    C[i] = A[i] + B[i]
                if self.corrupt:
                    C[40000] = -1.0
            elif name == "inc_u32":
                for i in range(n):
                    (ctypes.c_uint32 * n).from_address(p[0].value)[i] += 1
    cu = ManCU({"cuMemAdvise": 801, "cuMemPrefetchAsync": 801}); g = ManG(cu)
    try:
        m.check_managed(g)
    except m.Skip as e:
        must("not exercised" in str(e), e)
    else:
        raise AssertionError("managed row passed with NOT_SUPPORTED advise/prefetch")
    cu = ManCU({"cuMemAdvise": 801}); g = ManG(cu); g.corrupt = True
    try:
        m.check_managed(g)
    except RuntimeError as e:
        must("mismatch at 40000" in str(e), e)
    else:
        raise AssertionError("corrupt managed data passed")
    # async allocator unsupported: clean skip, but a teardown failure under it fails
    for fail, want in (({"cuMemAllocAsync": 801}, m.Skip), ({"cuMemAllocAsync": 801, "cuStreamDestroy_v2": 1}, RuntimeError)):
        cu = FakeCU(fail); cu.has = lambda name: True; g = FakeG(cu)
        try:
            m.check_async_alloc(g)
        except Exception as e:
            must(type(e) is want, (fail, type(e), e))
        else:
            raise AssertionError("async row passed")
    cu = FakeCU({"cuGraphDestroy": 1}); g = FakeG(cu); g.d2h = lambda p, n: (5).to_bytes(4, "little") * (n // 4)  # cleanup failure under the Skip must still fail
    try:
        m.check_graph(g)
    except m.Skip:
        raise AssertionError("cleanup failure hidden by Skip") from None
    except RuntimeError as e:
        must("cleanup failed" in str(e), e)
    else:
        raise AssertionError("graph cleanup failure passed")
    # hwmon applies to the nvdriver arm only: stock is a SKIP, not a FAIL
    must(not m.nvdriver_loaded("/nonexistent-pci-drivers"), "nvidia_rs reported loaded")
    # the Rust-arm guest bind-mounts /sys/module with only nvidia and nvidia_uvm (run_vfio_guest.py): the marker is the
    # PCI driver directory, so the Rust arm still runs the hwmon check; a stock arm (driver `nvidia`) skips it
    with tempfile.TemporaryDirectory() as t:
        for sub in ("sys_module/nvidia", "sys_module/nvidia_uvm", "pci_drivers/nvidia_rs"):
            os.makedirs(os.path.join(t, sub))
        must(m.nvdriver_loaded(os.path.join(t, "pci_drivers")), "Rust arm not detected")
        must(not m.nvdriver_loaded(os.path.join(t, "sys_module")), "stub /sys/module taken for a driver list")
        os.makedirs(os.path.join(t, "stock/nvidia"))
        must(not m.nvdriver_loaded(os.path.join(t, "stock")), "stock arm detected as nvdriver")


def pci_binding_cases():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    with patch.object(m, "nvdriver_loaded", return_value=False):
        try:
            m.check_hwmon_if_nvdriver(None, {})
        except m.Skip:
            pass
        else:
            raise AssertionError("stock driver did not skip the nvdriver hwmon check")
    # Both PCI drivers can be registered. Only the tested GPU's binding matters.
    st = {"busid": "00000000:B3:00.0"}
    with patch.object(m, "nvdriver_loaded", return_value=True), patch.object(m, "check_hwmon") as check, \
         patch.object(m.os, "readlink", return_value="../../../bus/pci/drivers/nvidia") as link:
        try:
            m.check_hwmon_if_nvdriver(None, st)
        except m.Skip:
            pass
        else:
            raise AssertionError("stock GPU treated as nvidia_rs")
        link.assert_called_once_with("/sys/bus/pci/devices/0000:b3:00.0/driver")
        check.assert_not_called()
        link.return_value = "../../../bus/pci/drivers/nvidia_rs"
        m.check_hwmon_if_nvdriver(None, st)
        check.assert_called_once_with(None, st)
        link.return_value = "../../../bus/pci/drivers/vfio-pci"
        try:
            m.check_hwmon_if_nvdriver(None, st)
        except RuntimeError as e:
            must("vfio-pci" in str(e), e)
        else:
            raise AssertionError("unexpected PCI driver ignored")
        link.side_effect = OSError("cannot read binding")
        try:
            m.check_hwmon_if_nvdriver(None, st)
        except OSError:
            pass
        else:
            raise AssertionError("unreadable binding ignored")

    # procfs must check the same function as hwmon even when function zero also exists.
    with tempfile.TemporaryDirectory() as root, patch.object(m, "ProcView") as view:
        view.return_value.__enter__.return_value.root = root
        base = Path(root) / "driver/nvidia"
        for function in (0, 1):
            gpu = base / "gpus" / f"0000:b3:00.{function}"
            gpu.mkdir(parents=True)
            (gpu / "power").write_text(f"Runtime D3 status: function-{function}\n")
        (base / "version").write_text("NVRM version: fake\n")
        st = dict(busid="00000000:B3:00.1", domain=0, bus=0xb3, device=0)
        must("status=function-1" in m.check_proc(None, st), "procfs checked the wrong GPU function")
        (base / "gpus/0000:b3:00.1").rename(base / "gpus/0000:b4:00.1")
        try:
            m.check_proc(None, st)
        except RuntimeError as e:
            must("0000:b3:00.1" in str(e), e)
        else:
            raise AssertionError("absent PCI function passed")


def vm_guard_cases():
    import subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as t:
        vm, host, none = (os.path.join(t, n) for n in ("vm", "host", "none"))
        open(vm, "w").write("processor : 0\nflags\t\t: fpu vme hypervisor lahf_lm\n")
        open(host, "w").write("processor : 0\nflags\t\t: fpu vme lahf_lm\nmodel name : hypervisor-like name\n")
        open(none, "w").write("")
        must(m.in_vm(vm), "guest not detected")
        must(not m.in_vm(host), "host taken for a guest (flag text elsewhere in the file)")
        must(not m.in_vm(none) and not m.in_vm(os.path.join(t, "absent")), "unreadable cpuinfo taken for a guest")
        orig = m.in_vm
        try:
            m.in_vm = lambda: False
            try:
                m.require_vm()
            except SystemExit as e:
                must("outside a VM" in str(e.code), e.code)
            else:
                raise AssertionError("ran outside a VM")
            m.in_vm = lambda: True
            m.require_vm()
        finally:
            m.in_vm = orig
    # --help works anywhere; a real run on a non-VM host exits non-zero before any CUDA/NVML call
    r = subprocess.run([sys.executable, m.__file__, "--help"], capture_output=True, text=True, timeout=60, check=False)
    must(r.returncode == 0, r)
    # in-process (never the real tool on this host): with in_vm false main() and the child modes exit before any
    # NVML/CUDA/child entry point is reached
    def reached(*a, **k):
        raise AssertionError("a GPU entry point was reached outside a VM")
    saved = (m.in_vm, m.Nvml, m.Gpu, m.child_main, sys.argv)
    m.in_vm, m.Nvml, m.Gpu, m.child_main = (lambda: False), reached, reached, reached
    try:
        for argv in (["ga10x"], ["ga10x", "--child", "rc-fault"], ["ga10x", "--allow-power-limit-test"]):
            sys.argv = argv
            try:
                m.main()
            except SystemExit as e:
                must(isinstance(e.code, str) and "outside a VM" in e.code, e.code)
            else:
                raise AssertionError(f"{argv} ran outside a VM")
    finally:
        m.in_vm, m.Nvml, m.Gpu, m.child_main, sys.argv = saved


def unsupported_rows_cases():
    class Nv:
        h = 0
        def __init__(self, off=()): self.off = set(off)
        def uint(self, name, *pre, required=True):
            if name in self.off:
                if required:
                    raise AssertionError(name)
                return None
            if name == "nvmlDeviceGetFanSpeed":
                return getattr(self, "fan", 50)
            return 50
        def opt(self, name, *a):
            if name in self.off:
                return False
            o = a[1]._obj if len(a) > 1 and hasattr(a[1], "_obj") else None
            if name == "nvmlDeviceGetMemoryInfo_v2":
                o.total, o.free = 100 << 20, 100 << 20
            elif name == "nvmlDeviceGetBAR1MemoryInfo":
                o.total, o.free, o.used = 100 << 20, self.bar1_free, self.bar1_used
            return True
        bar1_free, bar1_used = 90 << 20, 10 << 20
        free, used = 100 << 20, 0
        def call(self, name, *a):
            if name == "nvmlDeviceGetMemoryInfo":
                o = a[1]._obj
                o.total, o.free, o.used = 100 << 20, self.free, self.used
    # all answered: pcie/thermal rows pass; any NOT_SUPPORTED sub-query turns the row into a SKIP naming it
    must("gen=50" in m.check_nvml_pcie(Nv(), {}), "pcie")
    for fn, off, want in ((m.check_nvml_pcie, ("nvmlDeviceGetMaxPcieLinkWidth",), "max_width"),
                          (m.check_nvml_thermal, ("nvmlDeviceGetTemperatureThreshold",), "shutdown_threshold"),
                          (m.check_nvml_memory, ("nvmlDeviceGetBAR1MemoryInfo",), "bar1"),
                          (m.check_nvml_memory, ("nvmlDeviceGetMemoryInfo_v2",), "memory_v2"),
                          (m.check_nvml_clocks_pstate_util, ("nvmlDeviceGetMaxClockInfo",), "max_graphics_clock"),
                          (m.check_nvml_clocks_pstate_util, ("nvmlDeviceGetPerformanceState",), "pstate")):
        nv = Nv(off)
        try:
            fn(nv, {})
        except m.Skip as e:
            must(want in str(e) and "NOT_SUPPORTED" in str(e), (fn.__name__, e))
        except Exception as e:
            raise AssertionError(f"{fn.__name__}: {type(e).__name__}: {e}") from None
        else:
            raise AssertionError(f"{fn.__name__} passed with {off} NOT_SUPPORTED")
    # Empty FB usage is legitimate, missing bytes are not. BAR1 fields can each fit but overlap.
    must("bar1_total=100MiB" in m.check_nvml_memory(Nv(), {}), "valid memory rejected")
    for field, value, reason in (("free", 0, "inconsistent memory"), ("used", 1, "inconsistent memory"),
                                 ("bar1_free", 200 << 20, "BAR1"), ("bar1_used", 11 << 20, "BAR1")):
        nv = Nv()
        setattr(nv, field, value)
        try:
            m.check_nvml_memory(nv, {})
        except RuntimeError as e:
            must(reason in str(e), e)
        else:
            raise AssertionError(f"inconsistent {field}={value} accepted")
    nv = Nv()
    nv.fan = 110
    must("fan=110%" in m.check_nvml_clocks_pstate_util(nv, {}), "fan above noise target rejected")
    # a valid-looking but wrong value in a neighbouring query still FAILs
    class Bad(Nv):
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetCurrPcieLinkWidth": 16, "nvmlDeviceGetMaxPcieLinkWidth": 8}.get(name, 1)
    try:
        m.check_nvml_pcie(Bad(), {})
    except RuntimeError as e:
        must("width" in str(e), e)
    else:
        raise AssertionError("width above max accepted")
    class Ps(Nv):
        def opt(self, name, *a):
            if name == "nvmlDeviceGetPerformanceState":
                a[1]._obj.value = 32
                return True
            return super().opt(name, *a)
        def call(self, name, *a): pass
    try:
        m.check_nvml_clocks_pstate_util(Ps(), {})
    except RuntimeError as e:
        must("P0..P15" in str(e), e)
    else:
        raise AssertionError("NVML_PSTATE_UNKNOWN accepted")
    class Idle(Nv):
        maximum = 50
        def uint(self, name, *pre, required=True):
            if name == "nvmlDeviceGetMaxClockInfo":
                return self.maximum
            return 0
    idle = Idle()
    must("graphics=0/50MHz" in m.check_nvml_clocks_pstate_util(idle, {}))
    idle.maximum = 0
    try:
        m.check_nvml_clocks_pstate_util(idle, {})
    except RuntimeError as e:
        must("graphics max clock" in str(e), e)
    else:
        raise AssertionError("zero maximum clock passed")
    # clocks: the video clock NOT_SUPPORTED skips (names it); a missing graphics clock FAILs
    for off, want in (("video", m.Skip), ("graphics", RuntimeError)):
        class Ck(Nv):
            idx = {"video": 3, "graphics": 0}[off]
            def uint(self, name, *pre, required=True):
                if name == "nvmlDeviceGetClockInfo" and pre[0].value == self.idx:
                    return None
                return 50
            def opt(self, name, *a):
                if name == "nvmlDeviceGetPerformanceState":
                    a[1]._obj.value = 0
                return True
            def call(self, name, *a): pass
        try:
            m.check_nvml_clocks_pstate_util(Ck(), {})
        except Exception as e:
            must(type(e) is want, (off, type(e), e))
        else:
            raise AssertionError(f"{off} clock unsupported passed")
    # identity: vbios/gsp version NOT_SUPPORTED is a Skip, and the identity is still recorded for later rows
    class Id(Nv):
        busid = b"0000:01:00.0"
        def string(self, name, size=96, required=True):
            return None if name == "nvmlDeviceGetVbiosVersion" else ("GPU-x" if "UUID" in name else "name")
        def call(self, name, *a):
            if name == "nvmlDeviceGetPciInfo_v3":
                a[1]._obj.busId, a[1]._obj.bus, a[1]._obj.pciDeviceId = self.busid, 1, 0x10DE
            elif name == "nvmlSystemGetDriverVersion":
                a[0].value = b"580"
        def opt(self, name, *a): return False
    for busid in (b"0000:01:00.0", b"00000000:01:00.1"):
        nv, st = Id(), {}
        nv.busid = busid
        try:
            m.check_nvml_identity(nv, st)
        except m.Skip as e:
            must("vbios_version" in str(e) and st.get("busid") == busid.decode(), (e, st))
        else:
            raise AssertionError("identity passed with vbios/gsp NOT_SUPPORTED")
    for busid in (b"00000000:02:00.0", b"0000:01:00.8"):
        nv = Id()
        nv.busid = busid
        try:
            m.check_nvml_identity(nv, {})
        except RuntimeError as e:
            must("bad PCI info" in str(e), e)
        else:
            raise AssertionError(f"inconsistent PCI address {busid} accepted")
    # power: unsupported usage/constraints is a Skip, not a FAIL
    for off in ("nvmlDeviceGetPowerUsage", "nvmlDeviceGetPowerManagementLimitConstraints"):
        try:
            m.check_nvml_power(Nv((off,)), {})
        except m.Skip as e:
            must("NOT_SUPPORTED" in str(e), e)
        else:
            raise AssertionError("power row passed without usage/constraints")
    # Unsupported usage must not hide a real failure of the independent constraints query.
    class BadConstraints(Nv):
        def opt(self, name, *a):
            must(name == "nvmlDeviceGetPowerManagementLimitConstraints", name)
            raise m.NvmlError(name, 999, "unexpected")
    try:
        m.check_nvml_power(BadConstraints(("nvmlDeviceGetPowerUsage",)), {})
    except m.NvmlError as e:
        must(e.rc == 999, e)
    else:
        raise AssertionError("constraints error ignored")
    # power set sits inside the try/finally: a setter that raises still restores; NOT_SUPPORTED does not try to restore
    class PNv(Nv):
        def __init__(self, set_rc, raises=False):
            super().__init__(); self.set_rc, self.raises, self.sets, self.cur = set_rc, raises, [], 200000
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetPowerUsage": 1, "nvmlDeviceGetPowerManagementLimit": self.cur,
                    "nvmlDeviceGetEnforcedPowerLimit": self.cur}[name]
        def opt(self, name, *a):
            a[1]._obj.value, a[2]._obj.value = 100000, 300000
            return True
        def raw(self, name, h, v):
            self.sets.append(v.value)
            if self.raises and len(self.sets) == 1:
                raise OSError("setter boom")
            if not self.set_rc:
                self.cur = v.value
            return self.set_rc
    class RNv(PNv):  # set path variants: ok round trip, no-op setter, restore refused
        def __init__(self, mode):
            super().__init__(0); self.mode = mode
        def raw(self, name, h, v):
            self.sets.append(v.value)
            if self.mode == "below_min" and len(self.sets) == 1:
                self.cur = v.value - 1
                return 0
            if self.mode == "noop":
                return 0
            if self.mode == "refuse_restore" and len(self.sets) == 2:
                return 4
            if self.mode == "rc_set" and len(self.sets) == 1:  # the setter applied the value but reports a failure
                self.cur = v.value
                return 999
            if self.mode == "rc_restore" and len(self.sets) == 2:  # status says failed although the value reads back
                self.cur = v.value
                return 999
            self.cur = v.value
            return 0
    os.environ["GA10X_ALLOW_POWER_LIMIT_TEST"] = "1"
    om = (m.require_same_gpu, m.cuda_ordinal0_busid, m.CU)
    m.require_same_gpu, m.cuda_ordinal0_busid, m.CU = (lambda *a: None), (lambda cu: ""), (lambda: None)
    try:
        nv = PNv(0, raises=True)
        try:
            m.check_nvml_power(nv, {})
        except OSError:
            must(len(nv.sets) == 2 and nv.sets[-1] == 200000, nv.sets)
        else:
            raise AssertionError("setter exception swallowed")
        nv = RNv("ok")
        must("verified" in m.check_nvml_power(nv, {}) and nv.sets == [198000, 200000] and nv.cur == 200000, nv.sets)
        for mode, text in (("noop", "the limit reads"), ("refuse_restore", "FAILED TO RESTORE"), ("rc_restore", "FAILED TO RESTORE")):
            nv = RNv(mode)
            try:
                m.check_nvml_power(nv, {})
            except RuntimeError as e:
                must(text in str(e), (mode, e))
            else:
                raise AssertionError(f"power {mode} passed")
        # Readback within 1 W of the target but below the minimum must fail and restore.
        nv = RNv("below_min"); nv.cur = 102000
        try:
            m.check_nvml_power(nv, {})
        except RuntimeError as e:
            must("99999" in str(e) and nv.sets == [100000, 102000] and nv.cur == 102000, (e, nv.sets))
        else:
            raise AssertionError("out-of-bounds power readback accepted")
        # limit 100500 with minimum 100000: the downward step is too small, the upward one is used
        nv = RNv("ok"); nv.cur = 100500
        m.check_nvml_power(nv, {})
        must(nv.sets == [102500, 100500], nv.sets)
        nv = RNv("rc_set")
        try:
            m.check_nvml_power(nv, {})
        except Exception as e:
            must("nvmlReturn=999" in str(e) and nv.sets == [198000, 200000] and nv.cur == 200000, (e, nv.sets, nv.cur))
        else:
            raise AssertionError("failing setter passed")
        # a refused setter changed nothing: no restore call, no false "FAILED TO RESTORE"
        nv = PNv(4)
        try:
            m.check_nvml_power(nv, {})
        except Exception as e:
            must("FAILED TO RESTORE" not in str(e) and len(nv.sets) == 1, (e, nv.sets))
        else:
            raise AssertionError("refused setter passed")
        # a different GPU is never mutated
        m.require_same_gpu = om[0]
        nv = RNv("ok")
        try:
            m.check_nvml_power(nv, {"busid": "0000:01:00.0"})
        except RuntimeError:
            must(nv.sets == [], nv.sets)
        else:
            raise AssertionError("mutated a GPU that is not the compute target")
        m.require_same_gpu = lambda *a: None
        nv = PNv(m.NVML_NOT_SUPPORTED)
        try:
            m.check_nvml_power(nv, {})
        except m.Skip:
            must(len(nv.sets) == 1, nv.sets)
        else:
            raise AssertionError("NOT_SUPPORTED setter passed")
    finally:
        m.require_same_gpu, m.cuda_ordinal0_busid, m.CU = om
        os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)


def child_result_cases():
    import subprocess
    def cp(rc, out):
        return subprocess.CompletedProcess([], rc, out, "")
    FAULT_OK, VEC_OK = cp(0, "RC_FAULT_700"), cp(0, "VEC_ADD_CHILD_OK")
    cu = FakeCU()
    g = FakeG(cu)
    g.d2h = lambda p, n: b"".join((i * 7 + 3 + m.IPC_PRE_INCS + 1).to_bytes(4, "little") for i in range(n // 4))
    orig = m.run_child
    def seq(*res):
        it = iter(res)
        return lambda a, timeout=120: next(it)
    def want(fn, text):
        try:
            fn(g)
        except RuntimeError as e:
            must(text in str(e), (text, str(e)))
        else:
            raise AssertionError(f"expected failure containing {text!r}")
    try:
        # each child result is judged on its own: the other one is good
        m.run_child = seq(cp(1, "RC_FAULT_700"), VEC_OK)
        want(m.check_rc_fault_and_recovery, "fault child did not get")
        m.run_child = seq(cp(0, "nothing"), VEC_OK)
        want(m.check_rc_fault_and_recovery, "fault child did not get")
        m.run_child = seq(FAULT_OK, cp(1, "VEC_ADD_CHILD_OK"))
        want(m.check_rc_fault_and_recovery, "fresh process vec_add")
        m.run_child = seq(FAULT_OK, cp(0, "nothing"))
        want(m.check_rc_fault_and_recovery, "fresh process vec_add")
        for res in (cp(1, "IPC_CHILD_OK"), cp(0, "no marker")):
            m.run_child = seq(res)
            want(m.check_ipc, "IPC child failed")
        m.run_child = seq(cp(0, "IPC_CHILD_OK"))
        must("cuIpcGet" in m.check_ipc(g), "good ipc child rejected")
    finally:
        m.run_child = orig


def hwmon_value_cases():
    import tempfile
    base = {"temp1_input": 40000, "temp1_max": 90000, "temp1_crit": 95000, "power1_average": 1, "power1_cap": 2,
            "in0_input": 1, "gpc_clock_mhz": 1, "mem_clock_mhz": 1, "gpu_util_pct": 1, "mem_util_pct": 1, "pstate": "P8"}
    orig_find = m.find_hwmon
    with tempfile.TemporaryDirectory() as t:
        m.find_hwmon = lambda bdf="": t
        try:
            def run(**over):
                for k, v in {**base, **over}.items():
                    open(os.path.join(t, k), "w").write(f"{v}\n")
                return m.check_hwmon(None, {})
            must("pstate=P8" in run(), "valid node rejected")
            # Idle GPUs legitimately report 0% utilization while clocks, voltage and power stay positive.
            must("gpu_util_pct=0 mem_util_pct=0" in run(gpu_util_pct=0, mem_util_pct=0), "idle zero util rejected")
            for over, text in (({"pstate": "P32"}, "pstate"), ({"pstate": ""}, "pstate"),
                               ({"gpc_clock_mhz": -1}, "not positive"), ({"gpc_clock_mhz": 0}, "not positive"),
                               ({"mem_clock_mhz": 0}, "not positive"), ({"power1_average": 0}, "not positive"),
                               ({"power1_average": 2_000_000_001}, "implausible"),
                               ({"in0_input": -5}, "not positive"), ({"in0_input": 0}, "not positive"),
                               ({"gpu_util_pct": 101}, "out of range")):
                try:
                    run(**over)
                except RuntimeError as e:
                    must(text in str(e), (over, e))
                else:
                    raise AssertionError(f"hwmon {over} accepted")
            # no hwmon class at all (CONFIG_HWMON off): Skip; a missing node on a kernel that has the class is a FAIL
            m.find_hwmon = lambda bdf="": None
            orig_isdir = m.os.path.isdir
            m.os.path.isdir = lambda p: False if p == "/sys/class/hwmon" else orig_isdir(p)
            try:
                try:
                    m.check_hwmon(None, {})
                except m.Skip:
                    pass
                else:
                    raise AssertionError("no hwmon class not skipped")
                m.os.path.isdir = lambda p: True if p == "/sys/class/hwmon" else orig_isdir(p)
                try:
                    m.check_hwmon(None, {})
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("missing node on a hwmon kernel passed")
            finally:
                m.os.path.isdir = orig_isdir
        finally:
            m.find_hwmon = orig_find
    # NVML telemetry range checks (overflow sentinel and unfilled-zero power usage)
    class T:
        h = 0
        power_usage = 4294967295
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetFanSpeed": 4294967295, "nvmlDeviceGetPowerUsage": self.power_usage}.get(name, 1)
        def opt(self, name, *a):
            if name == "nvmlDeviceGetPerformanceState":
                a[1]._obj.value = 0
            if name == "nvmlDeviceGetPowerManagementLimitConstraints":
                a[2]._obj.value, a[3]._obj.value = 100000, 300000
            return True
        def call(self, name, *a): pass
    for fn in (m.check_nvml_clocks_pstate_util, m.check_nvml_power):
        try:
            fn(T(), {})
        except RuntimeError as e:
            must("out of range" in str(e) or "implausible" in str(e), (fn.__name__, e))
        else:
            raise AssertionError(f"{fn.__name__} accepted an impossible value")
    zero_pwr = T()
    zero_pwr.power_usage = 0
    try:
        m.check_nvml_power(zero_pwr, {})
    except RuntimeError as e:
        must("implausible" in str(e), e)
    else:
        raise AssertionError("check_nvml_power accepted 0 mW power usage")


def verdict_cases():
    import io, contextlib, sys
    # a FAIL row from a check, and a requested lane that only skipped, each fail the run
    class FNv:
        def shutdown(self): pass
    def fail_check(nv, st):
        raise RuntimeError("stub fail")
    def skip_check(nv, st):
        raise m.Skip("stub skip")
    def noop(*a, **k): return "ok"
    def fail_check_g(g):
        raise RuntimeError("stub cuda fail")
    def mainrun(checks, argv, gpu=None):
        saved = (m.Nvml, m.Gpu, m.require_vm, sys.argv, m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory,
                 m.check_nvml_clocks_pstate_util, m.check_nvml_thermal, m.check_nvml_power, m.nvdriver_loaded, m.check_proc)
        m.Nvml, m.Gpu, m.require_vm, sys.argv = FNv, gpu or (lambda: (_ for _ in ()).throw(RuntimeError("no gpu"))), (lambda: None), argv
        (m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory, m.check_nvml_clocks_pstate_util,
         m.check_nvml_thermal, m.check_nvml_power) = checks
        m.nvdriver_loaded, m.check_proc = (lambda *a: False), noop
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = m.main()
        finally:
            (m.Nvml, m.Gpu, m.require_vm, sys.argv, m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory,
             m.check_nvml_clocks_pstate_util, m.check_nvml_thermal, m.check_nvml_power, m.nvdriver_loaded, m.check_proc) = saved
        return rc, out.getvalue()
    # all checks pass: exit 0 and the PASS banner (a wrong rc on the PASS path is caught)
    class OkGpu:
        name, sm, cu = "n", (8, 9), None
        def close(self): pass
    def ident(nv, st):
        st.update(busid="0000:01:00.0", nvml_name="n")
        return "ok"
    names = ("check_vec_add", "check_fp64_int32_shfl", "check_streams_pinned", "check_async_alloc", "check_managed",
             "check_graph", "check_vmm", "check_ipc", "check_rc_fault_and_recovery", "check_hwmon_if_nvdriver")
    sv = {n: getattr(m, n) for n in names + ("require_same_gpu", "cuda_ordinal0_busid")}
    try:
        for n in names:
            setattr(m, n, noop)
        m.require_same_gpu, m.cuda_ordinal0_busid = (lambda *a: None), (lambda cu: "")
        def run_ok(checks, argv):
            old = m.Gpu
            try:
                r = mainrun(checks, argv, gpu=OkGpu)
            finally:
                m.Gpu = old
            return r
        rc, o = run_ok((ident, noop, noop, noop, noop, skip_check), ["ga10x"])
        must(rc == 0 and "GA10X_CORE_PARITY_PASS" in o and "cuda_ctx_teardown" in o and "cuda_nvml_same_gpu" in o, (rc, o))
        m.check_vmm = fail_check_g
        rc, o = run_ok((ident, noop, noop, noop, noop, skip_check), ["ga10x"])
        must(rc == 1 and "GA10X_CORE_PARITY_PASS" not in o, (rc, o))
    finally:
        for n, v in sv.items():
            setattr(m, n, v)
    rc, o = mainrun((noop, noop, noop, noop, noop, skip_check), ["ga10x", "--allow-power-limit-test"])
    must(rc == 1 and "nvml_power_limit_roundtrip_requested_not_run" in o, (rc, o))
    os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    rc, o = mainrun((fail_check, noop, noop, noop, noop, skip_check), ["ga10x"])
    must(rc == 1 and "nvml_identity_pci" in o.split("GA10X_CORE_PARITY_FAIL")[-1], (rc, o))
    must("cuda_context_ptx_jit" in o, o)
    def boom(*a, **k):
        raise RuntimeError("stub")
    saved = (m.Nvml, m.Gpu, m.require_vm, sys.argv)
    m.Nvml, m.Gpu, m.require_vm, sys.argv = boom, boom, lambda: None, ["ga10x"]
    old_loaded, m.nvdriver_loaded = m.nvdriver_loaded, (lambda *a: False)  # never read a live hwmon node from the host
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = m.main()
    finally:
        m.Nvml, m.Gpu, m.require_vm, sys.argv = saved
        m.nvdriver_loaded = old_loaded
    must(rc == 1 and "GA10X_CORE_PARITY_FAIL" in out.getvalue() and "GA10X_CORE_PARITY_PASS" not in out.getvalue(), (rc, out.getvalue()))


def child_main_cases():
    import argparse
    import contextlib
    import io
    import struct
    from unittest.mock import patch

    def make_child_gpu(cu, *, d2h_fn=None, close_fails=False):
        class ChildGpu(FakeG):
            def __init__(self):
                super().__init__(cu)
                self.ctx = ctypes.c_void_p(0xCAFE)
                self.closed = False
                self.launched = []

            def launch(self, name, *a):
                self.launched.append(name)

            def d2h(self, p, n):
                if d2h_fn is not None:
                    return d2h_fn(p, n)
                return super().d2h(p, n)

            def close(self):
                self.closed = True
                if close_fails:
                    raise RuntimeError("close boom")

        return ChildGpu()

    # vec-add child: healthy run prints VEC_ADD_CHILD_OK and closes GPU; failing close surfaces;
    # failing vec_add preserves original error even if close also fails.
    g = make_child_gpu(FakeCU())
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), patch.object(m, "vec_add_check", return_value="ok"), \
         contextlib.redirect_stdout(out):
        m.child_main(argparse.Namespace(mode="vec-add"))
    must("VEC_ADD_CHILD_OK" in out.getvalue() and g.closed, (out.getvalue(), g.closed))

    g = make_child_gpu(FakeCU(), close_fails=True)
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), patch.object(m, "vec_add_check", return_value="ok"), \
         contextlib.redirect_stdout(out):
        try:
            m.child_main(argparse.Namespace(mode="vec-add"))
        except RuntimeError as e:
            must("close boom" in str(e) and "VEC_ADD_CHILD_OK" not in out.getvalue(), (e, out.getvalue()))
        else:
            raise AssertionError("vec-add close failure was ignored")

    g = make_child_gpu(FakeCU(), close_fails=True)
    with patch.object(m, "Gpu", return_value=g), \
         patch.object(m, "vec_add_check", side_effect=RuntimeError("vec mismatch")):
        try:
            m.child_main(argparse.Namespace(mode="vec-add"))
        except RuntimeError as e:
            must("vec mismatch" in str(e) and g.closed, (e, g.closed))
        else:
            raise AssertionError("vec-add error swallowed")

    # rc-fault child: rc=700 prints RC_FAULT_700 and destroys faulted ctx; rc!=700 exits 3.
    cu = FakeCU({"cuCtxSynchronize": m.CUDA_ERROR_ILLEGAL_ADDRESS})
    g = make_child_gpu(cu)
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), patch.object(m, "vec_add_check", return_value="ok"), \
         contextlib.redirect_stdout(out):
        m.child_main(argparse.Namespace(mode="rc-fault"))
    must("RC_FAULT_700" in out.getvalue() and "bad_write" in g.launched and "cuCtxDestroy_v2" in cu.calls,
         (out.getvalue(), g.launched, cu.calls))

    cu = FakeCU({"cuCtxSynchronize": 0})
    g = make_child_gpu(cu)
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), patch.object(m, "vec_add_check", return_value="ok"), \
         contextlib.redirect_stdout(out):
        try:
            m.child_main(argparse.Namespace(mode="rc-fault"))
        except SystemExit as e:
            must(e.code == 3 and "RC_FAULT_700" not in out.getvalue(), (e.code, out.getvalue()))
        else:
            raise AssertionError("rc-fault child accepted rc=0")

    # ipc child: helper with fake lib.cuIpcOpen* argtypes support
    class IpcChildCU(FakeCU):
        class _Fn:
            argtypes = None

        class _Lib:
            def __init__(self):
                self.cuIpcOpenMemHandle_v2 = IpcChildCU._Fn()
                self.cuIpcOpenEventHandle = IpcChildCU._Fn()

        def __init__(self, fail=(), query_rc=600):
            super().__init__(fail)
            self.lib = self._Lib()
            self.query_rc = query_rc

        def raw(self, name, *a):
            self.calls.append(name)
            if name == "cuIpcOpenMemHandle_v2" and name not in self.fail:
                a[0]._obj.value = 0x5000
                return 0
            if name == "cuIpcOpenEventHandle" and name not in self.fail:
                a[0]._obj.value = 0x6000
                return 0
            if name == "cuEventQuery":
                return self.query_rc
            return self.fail.get(name, 0)

    ipc_args = argparse.Namespace(mode="ipc", mem_handle="aa" * 64, evt_handle="bb" * 64)

    def _ipc_buf(offset):
        return lambda p, n: struct.pack(f"<{n // 4}I", *[i * 7 + 3 + offset for i in range(n // 4)])

    good_buf = _ipc_buf(m.IPC_PRE_INCS)
    stale_buf = _ipc_buf(0)

    def synced_buf(cu_obj):
        return lambda p, n: good_buf(p, n) if "cuEventSynchronize" in cu_obj.calls else stale_buf(p, n)

    # happy path: query returns 600 (pending), wait orders buffer, launches inc_u32, cleans up
    cu = IpcChildCU(query_rc=600)
    g = make_child_gpu(cu, d2h_fn=synced_buf(cu))
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), contextlib.redirect_stdout(out):
        m.child_main(ipc_args)
    must("IPC_CHILD_OK" in out.getvalue() and "inc_u32" in g.launched and g.closed
         and "cuEventSynchronize" in cu.calls and "cuEventDestroy_v2" in cu.calls
         and "cuIpcCloseMemHandle" in cu.calls, (out.getvalue(), g.launched, cu.calls))

    # query returns 0 (already completed before wait) -> INCONCLUSIVE + full cleanup
    cu = IpcChildCU(query_rc=0)
    g = make_child_gpu(cu, d2h_fn=good_buf)
    with patch.object(m, "Gpu", return_value=g):
        try:
            m.child_main(ipc_args)
        except RuntimeError as e:
            must("INCONCLUSIVE" in str(e) and g.closed and "cuEventDestroy_v2" in cu.calls
                 and "cuIpcCloseMemHandle" in cu.calls, (e, cu.calls))
        else:
            raise AssertionError("completed IPC event accepted")

    # unexpected cuEventQuery error -> CudaError + cleanup
    cu = IpcChildCU(query_rc=1)
    g = make_child_gpu(cu, d2h_fn=good_buf)
    with patch.object(m, "Gpu", return_value=g):
        try:
            m.child_main(ipc_args)
        except m.CudaError as e:
            must(e.rc == 1 and g.closed and "cuEventDestroy_v2" in cu.calls
                 and "cuIpcCloseMemHandle" in cu.calls, (e, cu.calls))
        else:
            raise AssertionError("unexpected cuEventQuery error ignored")

    # stale buffer read (ordering broken) -> RuntimeError + cleanup
    cu = IpcChildCU(query_rc=600)
    g = make_child_gpu(cu, d2h_fn=stale_buf)
    with patch.object(m, "Gpu", return_value=g):
        try:
            m.child_main(ipc_args)
        except RuntimeError as e:
            must("did not order" in str(e) and g.closed and "cuEventDestroy_v2" in cu.calls
                 and "cuIpcCloseMemHandle" in cu.calls, (e, cu.calls))
        else:
            raise AssertionError("stale IPC buffer accepted")

    # cuIpcOpenEventHandle fails -> closes opened mem handle without destroying unopened event
    cu = IpcChildCU(fail={"cuIpcOpenEventHandle": 1})
    g = make_child_gpu(cu, d2h_fn=good_buf)
    with patch.object(m, "Gpu", return_value=g):
        try:
            m.child_main(ipc_args)
        except m.CudaError:
            must(g.closed and "cuIpcCloseMemHandle" in cu.calls and "cuEventDestroy_v2" not in cu.calls, cu.calls)
        else:
            raise AssertionError("failed cuIpcOpenEventHandle passed")

    # cleanup error after body succeeded must fail without printing IPC_CHILD_OK
    cu = IpcChildCU(fail={"cuIpcCloseMemHandle": 1}, query_rc=600)
    g = make_child_gpu(cu, d2h_fn=synced_buf(cu))
    out = io.StringIO()
    with patch.object(m, "Gpu", return_value=g), contextlib.redirect_stdout(out):
        try:
            m.child_main(ipc_args)
        except RuntimeError as e:
            must("cleanup failed" in str(e) and "IPC_CHILD_OK" not in out.getvalue(), (e, out.getvalue()))
        else:
            raise AssertionError("IPC child cleanup failure ignored")


def cuda_cleanup_and_mismatch_cases():
    import struct
    import subprocess

    # check_streams_pinned: failing final cuStreamCreate must free all prior resources and
    # must NOT call cuStreamSynchronize/cuStreamDestroy_v2 on a NULL final stream handle.
    class StreamFailCU(FakeCU):
        def __init__(self, fail_stream_at=None, zero_host=False):
            super().__init__()
            self.fail_stream_at = fail_stream_at
            self.zero_host = zero_host
            self.stream_n = 0
            self.host_bufs = []
            self.null_stream_calls = []

        def raw(self, name, *a):
            self.calls.append(name)
            if name == "cuStreamCreate":
                self.stream_n += 1
                if self.fail_stream_at == self.stream_n:
                    return 1
                a[0]._obj.value = 0x100 + self.stream_n
                return 0
            if name == "cuEventCreate":
                a[0]._obj.value = 0x200 + len(self.calls)
                return 0
            if name == "cuMemHostAlloc":
                b = ctypes.create_string_buffer(a[1].value)
                self.host_bufs.append(b)
                a[0]._obj.value = ctypes.addressof(b)
                return 0
            if name in ("cuStreamSynchronize", "cuStreamDestroy_v2") and not a[0].value:
                self.null_stream_calls.append(name)
            return self.fail.get(name, 0)

    def make_stream_gpu(cu_obj):
        gpu = FakeG(cu_obj)

        def alloc(_n):
            addr = ctypes.c_uint64(0x1000 + len(gpu.allocated) * 0x10000)
            gpu.allocated.append(addr)
            return addr

        gpu.alloc = alloc
        return gpu

    cu = StreamFailCU(fail_stream_at=5)
    g = make_stream_gpu(cu)
    expect(m.check_streams_pinned, g, "cuStreamCreate")
    must(not cu.null_stream_calls, f"NULL stream passed to cleanup: {cu.null_stream_calls}")
    must(cu.calls.count("cuStreamDestroy_v2") == 4 and cu.calls.count("cuEventDestroy_v2") == 4
         and cu.calls.count("cuMemFreeHost") == 9 and len(g.freed) == 5, (cu.calls, g.freed))

    # check_streams_pinned: data mismatch (dst left zeroed) fails and cleans up all 5 streams + 9 host bufs
    cu = StreamFailCU()
    g = make_stream_gpu(cu)
    expect(m.check_streams_pinned, g, "async D2H result mismatch")
    must(cu.calls.count("cuStreamDestroy_v2") == 5 and cu.calls.count("cuEventDestroy_v2") == 4
         and cu.calls.count("cuMemFreeHost") == 9 and len(g.freed) == 5, (cu.calls, g.freed))

    # check_graph: failing cuStreamCreate must free buffers and not synchronize a NULL stream
    cu = StreamFailCU(fail_stream_at=1)
    g = FakeG(cu)
    expect(m.check_graph, g, "cuStreamCreate")
    must(not cu.null_stream_calls and len(g.freed) == 2, (cu.null_stream_calls, g.freed))

    # check_graph: cuGraphExecUpdate_v2 success + non-zero updateResult failure + bad B readback
    class GraphUpdateCU(FakeCU):
        def __init__(self, update_res=0):
            super().__init__()
            self.update_res = update_res
            self.graph_n = 0
            self.stream_handle = None
            self.exec_handle = None
            self.instantiated_from = None
            self.updated_exec = None
            self.updated_with = None
            self.launches = []
            self.synced_streams = []
            self.destroyed_streams = []

        def has(self, name):
            return name == "cuGraphExecUpdate_v2"

        def raw(self, name, *a):
            if name == "cuStreamCreate":
                self.calls.append(name)
                self.stream_handle = 0x401
                a[0]._obj.value = self.stream_handle
                return 0
            if name == "cuStreamEndCapture":
                self.graph_n += 1
                self.calls.append(name)
                a[1]._obj.value = 0x300 + self.graph_n
                return 0
            if name == "cuGraphInstantiateWithFlags":
                self.calls.append(name)
                self.instantiated_from = a[1].value
                self.exec_handle = 0x501
                a[0]._obj.value = self.exec_handle
                return 0
            if name == "cuGraphExecUpdate_v2":
                self.updated_exec = a[0].value
                self.updated_with = a[1].value
                self.calls.append(name)
                a[2][:4] = struct.pack("<i", self.update_res)
                return 0
            if name == "cuGraphLaunch":
                self.launches.append((a[0].value, a[1].value))
            if name == "cuStreamSynchronize":
                self.synced_streams.append(a[0].value)
            if name == "cuStreamDestroy_v2":
                self.destroyed_streams.append(a[0].value)
            return super().raw(name, *a)

    def make_graph_case(update_res, read_values):
        cu = GraphUpdateCU(update_res=update_res)
        g = FakeG(cu)
        reads = iter(read_values)

        def d2h(p, n):
            cu.calls.append("d2h")
            return struct.pack(f"<{n // 4}I", *([next(reads)] * (n // 4)))

        g.d2h = d2h
        return cu, g

    cu, g = make_graph_case(0, [5, 5, 1])
    must("exec update + relaunch ok" in m.check_graph(g) and len(g.freed) == 2, g.freed)
    must(cu.instantiated_from == 0x301 and cu.updated_with == 0x302, (cu.instantiated_from, cu.updated_with))
    must(cu.updated_exec == cu.exec_handle == 0x501 and cu.stream_handle == 0x401, (cu.updated_exec, cu.exec_handle, cu.stream_handle))
    must(cu.calls.count("cuGraphLaunch") == 6 and len(cu.launches) == 6, (cu.calls, cu.launches))
    update_idx = cu.calls.index("cuGraphExecUpdate_v2")
    must("cuGraphLaunch" in cu.calls[update_idx + 1:], cu.calls)
    must(cu.launches[-1] == (cu.exec_handle, cu.stream_handle), cu.launches)
    must(cu.synced_streams and all(s == cu.stream_handle for s in cu.synced_streams), cu.synced_streams)
    must(cu.calls.count("d2h") == 3, cu.calls)
    for i, name in enumerate(cu.calls):
        if name == "d2h":
            must(i > 0 and cu.calls[i - 1] in ("cuStreamSynchronize", "d2h"), cu.calls)
    must(cu.destroyed_streams == [cu.stream_handle], cu.destroyed_streams)

    cu, g = make_graph_case(0, [5, 5, 9])
    expect(m.check_graph, g, "graph update relaunch wrong")
    must(len(g.freed) == 2 and "cuGraphExecDestroy" in cu.calls, (g.freed, cu.calls))

    cu, g = make_graph_case(2, [5, 5])
    expect(m.check_graph, g, "updateResult=2")
    must(len(g.freed) == 2 and "cuGraphExecDestroy" in cu.calls, (g.freed, cu.calls))

    # check_async_alloc: failure after cuMemAllocAsync frees async allocation + stream; wrong values fail + free host buf
    class AsyncCU(StreamFailCU):
        def has(self, name):
            return name in ("cuMemAllocAsync", "cuMemFreeAsync")

        def raw(self, name, *a):
            if name == "cuMemAllocAsync":
                self.calls.append(name)
                a[0]._obj.value = 0x9000
                return 0
            return super().raw(name, *a)

    cu = AsyncCU()
    g = FakeG(cu, launch_fails=True)
    expect(m.check_async_alloc, g, "launch boom")
    must("cuMemFreeAsync" in cu.calls and "cuStreamDestroy_v2" in cu.calls, cu.calls)

    cu = AsyncCU()
    g = FakeG(cu)
    expect(m.check_async_alloc, g, "cuMemAllocAsync buffer wrong")
    must("cuMemFreeHost" in cu.calls and "cuStreamDestroy_v2" in cu.calls, cu.calls)

    # check_ipc: failure on cuIpcGetEventHandle cleans up event + buf; INCONCLUSIVE and parent mismatch
    class IpcParentCU(FakeCU):
        def raw(self, name, *a):
            if name == "cuEventCreate":
                self.calls.append(name)
                a[0]._obj.value = 0x7777
                return 0
            return super().raw(name, *a)

    orig_run_child = m.run_child
    try:
        child_calls = []

        def forbid_run_child(a, timeout=120):
            child_calls.append((a, timeout))
            raise AssertionError("run_child must not be invoked when handle export fails")

        m.run_child = forbid_run_child
        cu = IpcParentCU({"cuIpcGetEventHandle": 1})
        g = FakeG(cu)
        expect(m.check_ipc, g, "cuIpcGetEventHandle")
        must(not child_calls and "cuEventDestroy_v2" in cu.calls and len(g.freed) == 1, (child_calls, cu.calls, g.freed))

        cu = IpcParentCU()
        g = FakeG(cu)
        m.run_child = lambda a, timeout=120: subprocess.CompletedProcess([], 1, "", "child: INCONCLUSIVE")
        expect(m.check_ipc, g, "IPC check INCONCLUSIVE")
        must("cuEventDestroy_v2" in cu.calls and len(g.freed) == 1, (cu.calls, g.freed))

        cu = IpcParentCU()
        g = FakeG(cu)
        g.d2h = lambda p, n: bytes(n)
        m.run_child = lambda a, timeout=120: subprocess.CompletedProcess([], 0, "IPC_CHILD_OK", "")
        expect(m.check_ipc, g, "parent did not observe")
        must("cuEventDestroy_v2" in cu.calls and len(g.freed) == 1, (cu.calls, g.freed))
    finally:
        m.run_child = orig_run_child

    # check_vec_add / check_fp64_int32_shfl: data mismatch fails and frees all g.alloc buffers
    for fn, msg in ((m.check_vec_add, "vec_add mismatch"),
                    (m.check_fp64_int32_shfl, "mix mismatch")):
        cu = FakeCU()
        g = FakeG(cu)
        g.d2h = lambda p, n: bytes(n)
        expect(fn, g, msg)
        must(g.allocated and sorted(g.freed) == sorted(g.allocated), (fn.__name__, g.allocated, g.freed))

    # check_vmm: data mismatch fails and unmaps, releases handle, and frees reserved VA
    cu = FakeCU()
    g = FakeG(cu)
    g.d2h = lambda p, n: bytes(n)
    expect(m.check_vmm, g, "VMM mapped buffer")
    must("cuMemUnmap" in cu.calls and "cuMemRelease" in cu.calls and "cuMemAddressFree" in cu.calls, cu.calls)


def main():
    for k in [k for k in os.environ if k.startswith("GA10X_")] + ["LC_ALL"]:
        os.environ.pop(k, None)  # the cases must not depend on the caller's environment
    # graph: launch fails after BeginCapture -> capture ended, stream/buffers released, original error kept
    cu = FakeCU(); g = FakeG(cu, launch_fails=True)
    expect(m.check_graph, g, "launch boom")
    must(cu.calls.count("cuStreamEndCapture") == 1 and "cuStreamDestroy_v2" in cu.calls
         and len(g.allocated) == 2 and sorted(g.freed) == sorted(g.allocated), (cu.calls, g.allocated, g.freed))

    # vmm: reserve fails -> handle released, nothing unmapped
    cu = FakeCU({"cuMemAddressReserve": 2}); g = FakeG(cu)
    expect(m.check_vmm, g, "cuMemAddressReserve")
    must("cuMemRelease" in cu.calls and "cuMemUnmap" not in cu.calls, cu.calls)

    # cleanup failure must not pass silently
    cu = FakeCU({"cuMemRelease": 1}); g = FakeG(cu)
    try:
        m.check_vmm(g)
    except Exception as e:
        must("cuMemRelease" in str(e), e)
    else:
        raise AssertionError("expected failure")
    # fp64 / vec_add: launch fails -> every buffer freed
    for fn in (m.check_fp64_int32_shfl, m.check_vec_add):
        cu = FakeCU(); g = FakeG(cu, launch_fails=True)
        expect(fn, g, "launch boom")
        must(g.allocated and sorted(g.freed) == sorted(g.allocated), (fn.__name__, g.allocated, g.freed))

    # graph: second alloc fails -> first buffer still freed
    cu = FakeCU(); g = FakeG(cu)
    orig_alloc = g.alloc

    def flaky(n):
        if g.allocated:
            raise RuntimeError("alloc boom")
        return orig_alloc(n)
    g.alloc = flaky
    expect(m.check_graph, g, "alloc boom")
    must(len(g.allocated) == 1 and g.freed == g.allocated, (g.allocated, g.freed))

    # IPC handles must be exactly 64 bytes
    try:
        m.ipc_handle_from_bytes(b"\x01" * 8)
    except ValueError:
        pass
    else:
        raise AssertionError("short IPC handle accepted")

    binding_cases()
    hwmon_cases()
    nvml_cases()
    pci_binding_cases()
    vm_guard_cases()
    unsupported_rows_cases()
    child_result_cases()
    child_main_cases()
    cuda_cleanup_and_mismatch_cases()
    hwmon_value_cases()
    verdict_cases()
    print("ga10x_core_parity cleanup: ok")


if __name__ == "__main__":
    main()
