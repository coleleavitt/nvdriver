"""CUDA driver transfer benchmark, callable without importing PyTorch."""
import ctypes as C
from contextlib import ExitStack, contextmanager
from functools import partial
import sys
import time

from cuda_driver_api import COPY_SIGNATURES, DEVICE_PTR, HOST_PTR, MEMORY_SIGNATURES, SIZE
from cuda_driver_api import bind as bind_entrypoints, call
from pcie_link_profile import boot_clock_hash

MIB = 1024 * 1024
VERIFY_BLOCK_BYTES = MIB


def bind(cuda, include_queued):
    signatures = {
        **MEMORY_SIGNATURES,
        "cuMemAllocHost_v2": (C.POINTER(HOST_PTR), SIZE),
        "cuMemFreeHost": (HOST_PTR,),
        "cuMemsetD32_v2": (DEVICE_PTR, C.c_uint32, SIZE),
        "cuMemcpyDtoD_v2": (DEVICE_PTR, DEVICE_PTR, SIZE),
    }
    if include_queued:
        signatures.update({
            "cuStreamCreate": (C.POINTER(HOST_PTR), C.c_uint),
            "cuStreamDestroy_v2": (HOST_PTR,),
            "cuStreamSynchronize": (HOST_PTR,),
            **{name + "Async_v2": (*args, HOST_PTR) for name, args in COPY_SIGNATURES.items()},
        })
    bind_entrypoints(cuda, signatures)


@contextmanager
def drained_scope(cuda, *owners):
    with ExitStack() as release:
        needs_drain = False

        def set_work_pending(pending):
            nonlocal needs_drain
            needs_drain = pending

        try:
            yield release, set_work_pending
        finally:
            if needs_drain:
                try:
                    call(cuda.cuCtxSynchronize)
                except BaseException:
                    # Queued work may still reference the allocations.
                    release.pop_all()
                    for owner in owners:
                        owner.pop_all()
                    raise


def measure(copy, synchronize, warmup, iterations, traffic_bytes, *, after_warmup=None):
    for _ in range(warmup):
        copy()
    synchronize()
    if after_warmup is not None:
        after_warmup()
    started = time.perf_counter()
    for _ in range(iterations):
        copy()
    synchronize()
    return round(traffic_bytes * iterations / (time.perf_counter() - started) / 1e9, 2)


def measure_phase(name, byte_count, iterations, copy, sync, *, traffic_factor=1, clock=time.monotonic):
    """Record synchronized host wall-time samples, not copy-engine timings."""
    if byte_count <= 0 or iterations <= 0:
        raise ValueError("positive size and iterations required")
    sync()
    samples = []
    for _ in range(iterations):
        start = clock()
        copy()
        sync()
        end = clock()
        if end <= start:
            raise RuntimeError("nonpositive transfer interval")
        samples.append({"monotonic_start_s": start, "monotonic_end_s": end,
                        "elapsed_s": end - start})
    total = sum(x["elapsed_s"] for x in samples)
    return {"name": name, "bytes_per_copy": byte_count,
            "traffic_factor": traffic_factor, "samples": samples,
            "GBps": byte_count * iterations * traffic_factor / total / 1e9}


def context_bdf(cuda):
    if not hasattr(cuda, "cuCtxGetDevice") or not hasattr(cuda, "cuDeviceGetPCIBusId"):
        return None
    bind_entrypoints(cuda, {
        "cuCtxGetDevice": (C.POINTER(C.c_int),),
        "cuDeviceGetPCIBusId": (C.POINTER(C.c_char), C.c_int, C.c_int),
    })
    device = C.c_int()
    bus = C.create_string_buffer(32)
    if cuda.cuCtxGetDevice(C.byref(device)) or cuda.cuDeviceGetPCIBusId(bus, len(bus), device):
        return None
    return bus.value.decode("ascii").lower()


def verify_device_bytes(cuda, address, size, expected, label):
    """Check every byte, with bounded pageable scratch for synchronous readback."""
    block = min(size, VERIFY_BLOCK_BYTES)
    scratch = C.create_string_buffer(block)
    pattern = bytes([expected]) * block
    for offset in range(0, size, block):
        length = min(block, size - offset)
        # A successful but skipped readback must not reuse correct stale data.
        C.memset(scratch, expected ^ 0xFF, length)
        call(cuda.cuMemcpyDtoH_v2, scratch, address + offset, length)
        if C.string_at(scratch, length) != pattern[:length]:
            raise RuntimeError(f"{label}: CUDA transfer produced incorrect device data at byte block {offset}")


def verify_host_bytes(host, size, expected):
    block = min(size, VERIFY_BLOCK_BYTES)
    pattern = bytes([expected]) * block
    for offset in range(0, size, block):
        length = min(block, size - offset)
        if C.string_at(host.value + offset, length) != pattern[:length]:
            raise RuntimeError(f"D2H: CUDA transfer produced incorrect host data at byte block {offset}")


def fill_device(cuda, device, value, size, owner):
    with drained_scope(cuda, owner) as (_, set_work_pending):
        set_work_pending(True)
        call(cuda.cuMemsetD32_v2, device, value, size // 4)
        call(cuda.cuCtxSynchronize)
        set_work_pending(False)


def bench_host_copies(cuda, device, host, size, set_work_pending, stream=None, *, phases=None):
    # Use different warmup and measured source patterns. Once the warmup
    # completes, neither its result nor the initial device contents can
    # masquerade as the measured H2D result.
    C.memset(host, 0xC3, size)
    if stream is None:
        h2d = partial(call, cuda.cuMemcpyHtoD_v2, device, host, size)
        d2h = partial(call, cuda.cuMemcpyDtoH_v2, host, device, size)
        synchronize = partial(call, cuda.cuCtxSynchronize)
    else:
        h2d = partial(call, cuda.cuMemcpyHtoDAsync_v2, device, host, size, stream)
        d2h = partial(call, cuda.cuMemcpyDtoHAsync_v2, host, device, size, stream)
        synchronize = partial(call, cuda.cuStreamSynchronize, stream)
    set_work_pending(True)
    h2d_gbps = measure(h2d, synchronize, 2, 10, size,
                       after_warmup=lambda: C.memset(host, 0x39, size))
    # The measured stream has drained; the synchronous readback is complete
    # on return. No redundant context drain on successful completion.
    set_work_pending(False)
    verify_device_bytes(cuda, device, size, 0x39, "H2D")
    set_work_pending(True)
    d2h_gbps = measure(d2h, synchronize, 2, 10, size,
                       after_warmup=lambda: C.memset(host, 0x92, size))
    set_work_pending(False)
    verify_host_bytes(host, size, 0x39)
    if phases is not None:
        # A skipped sample phase must not inherit the correct bytes from the batch.
        C.memset(host, 0x6B, size)
        set_work_pending(True)
        phases.append(measure_phase("h2d", size, 10, h2d, synchronize))
        set_work_pending(False)
        verify_device_bytes(cuda, device, size, 0x6B, "H2D")
        C.memset(host, 0x92, size)
        set_work_pending(True)
        phases.append(measure_phase("d2h", size, 10, d2h, synchronize))
        set_work_pending(False)
        verify_host_bytes(host, size, 0x6B)
    return h2d_gbps, d2h_gbps


def bench_pcie_and_d2d(*, include_queued=False, include_evidence=False,
                       d2d_bytes=512 * MIB, pcie_bytes=256 * MIB):
    """Measure transfers in the caller's current CUDA context.

    Validate final destination bytes outside timed loops (not each individual
    copy). Compare drivers using the same revision. A failed context drain
    defers cleanup to process teardown, since queued work can still reference
    the allocations.
    """
    if (type(d2d_bytes) is not int or type(pcie_bytes) is not int
            or not 4 <= pcie_bytes <= d2d_bytes <= min(sys.maxsize, SIZE(-1).value)
            or d2d_bytes % 4 or pcie_bytes % 4):
        raise ValueError("positive representable word-aligned sizes required, with PCIe size at most D2D size")
    cuda = C.CDLL("libcuda.so.1")
    bind(cuda, include_queued)
    src, dst, host = DEVICE_PTR(), DEVICE_PTR(), HOST_PTR()
    phases = [] if include_evidence else None
    allocation = {}

    def allocate(name, ptr, size, alloc, free, owner):
        start = time.monotonic()
        call(alloc, C.byref(ptr), size)
        owner.callback(call, free, ptr)
        allocation[name] = time.monotonic() - start

    with ExitStack() as release_source, ExitStack() as release_host:
        allocate("device_a", src, d2d_bytes, cuda.cuMemAlloc_v2, cuda.cuMemFree_v2, release_source)
        # Distinct aligned regions catch wrong-offset D2D copies. A four-byte
        # transfer has one region; larger transfers have two.
        first = max(4, (d2d_bytes // 8) * 4)
        fill_device(cuda, src, 0xA5A5A5A5, first, release_source)
        if first < d2d_bytes:
            fill_device(cuda, src.value + first, 0x5A5A5A5A,
                        d2d_bytes - first, release_source)
        with ExitStack() as release_destination:
            allocate("device_b", dst, d2d_bytes, cuda.cuMemAlloc_v2, cuda.cuMemFree_v2, release_destination)
            fill_device(cuda, dst, 0, d2d_bytes, release_destination)
            with drained_scope(cuda, release_source, release_destination) as (_, set_work_pending):
                set_work_pending(True)
                copy = partial(call, cuda.cuMemcpyDtoD_v2, dst, src, d2d_bytes)
                def poison_destination():
                    # Warmup is drained. If a fill fails, only the destination
                    # is at risk; preserve the existing per-buffer ownership.
                    set_work_pending(False)
                    fill_device(cuda, dst, 0xCCCCCCCC, d2d_bytes, release_destination)
                    set_work_pending(True)

                def verify_d2d():
                    set_work_pending(False)
                    verify_device_bytes(cuda, dst.value, first, 0xA5, "D2D")
                    if first < d2d_bytes:
                        verify_device_bytes(cuda, dst.value + first,
                                            d2d_bytes - first, 0x5A, "D2D")

                sync = partial(call, cuda.cuCtxSynchronize)
                d2d = measure(copy, sync, 3, 20, 2 * d2d_bytes, after_warmup=poison_destination)
                verify_d2d()
                if phases is not None:
                    poison_destination()
                    phases.append(measure_phase("d2d", d2d_bytes, 20, copy, sync, traffic_factor=2))
                    verify_d2d()

        allocate("pinned_host", host, pcie_bytes, cuda.cuMemAllocHost_v2, cuda.cuMemFreeHost, release_host)
        with drained_scope(cuda, release_source, release_host) as (_, set_work_pending):
            h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending, phases=phases)
        report = {"hbm_d2d_gbps": d2d, "pcie_h2d_gbps": h2d, "pcie_d2h_gbps": d2h}
        if phases is not None:
            report["transfer_evidence"] = {
                "schema": 1, "pci_bdf": context_bdf(cuda),
                "clock": "time.monotonic (same host only)", "boot_id_sha256": boot_clock_hash(),
                "method": "per-copy synchronized wall time; includes submission and sync overhead",
                "allocation_wall_s": allocation, "round_trip_verified": True, "d2d_verified": True,
                "verification_scope": "final output of each batch and sample phase",
                "phases": phases,
            }

        if include_queued:
            # Reset only the device buffer so the queued H2D check detects no-op copies.
            fill_device(cuda, src, 0, pcie_bytes, release_source)
            with drained_scope(cuda, release_source, release_host) as (release, set_work_pending):
                stream = HOST_PTR()
                call(cuda.cuStreamCreate, C.byref(stream), 1)
                release.callback(call, cuda.cuStreamDestroy_v2, stream)
                h2d, d2h = bench_host_copies(cuda, src.value, host, pcie_bytes, set_work_pending, stream)
                report.update(pcie_h2d_queued_gbps=h2d, pcie_d2h_queued_gbps=d2h)
        return report
