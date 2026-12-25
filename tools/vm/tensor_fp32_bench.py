#!/usr/bin/env python3
"""Self-contained PTX JIT Tensor Core FP16->FP32 vs FP16->FP16 accumulate benchmark (#173).

Uses only Python ctypes + libcuda.so.1 (no nvcc/PyTorch/cuBLAS required) so it runs
directly inside lightweight VFIO KVM guests and bare-metal hosts to measure whether
SM Speed-Select FP32-accumulate Tensor Core throughput is half-rate (~0.5x FP16-acc)
or full-rate (~1.0x FP16-acc).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import statistics
from ctypes import byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6


def load_cuda() -> ctypes.CDLL:
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libcuda.so.1 not found")


def ck(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUDA error {rc}")


def build_mma_ptx(sm: int, fp32_acc: bool, inner_unroll: int = 16) -> bytes:
    if sm < 80:
        raise RuntimeError(f"mma.sync.aligned.m16n8k16 requires sm_80+ (got sm_{sm})")
    # Both kernels use Ampere instructions. The driver JIT targets the actual GPU.
    if fp32_acc:
        # 4 independent accumulators per warp to hide MMA pipeline latency.
        mma_lines = []
        for _ in range(inner_unroll):
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f0, %f1, %f2, %f3}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f0, %f1, %f2, %f3};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f4, %f5, %f6, %f7}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f4, %f5, %f6, %f7};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f8, %f9, %f10, %f11}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f8, %f9, %f10, %f11};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f12, %f13, %f14, %f15}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f12, %f13, %f14, %f15};"
            )
        body = "\n".join(mma_lines)
        ptx = f"""\
.version 7.5
.target sm_80
.address_size 64

.visible .entry mma_bench(
    .param .u64 out_ptr,
    .param .u32 iters
)
{{
    .reg .pred %p<2>;
    .reg .b32 %a<6>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r6, [iters];
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    // Non-zero packed FP16 inputs (0.25h, 0.25h = 0x34003400) so MMA cannot short-circuit.
    mov.b32 %a0, 0x34003400;
    mov.b32 %a1, 0x34003400;
    mov.b32 %a2, 0x34003400;
    mov.b32 %a3, 0x34003400;
    mov.b32 %a4, 0x34003400;
    mov.b32 %a5, 0x34003400;

    mov.f32 %f0, 0f3f800000; mov.f32 %f1, 0f3f800000; mov.f32 %f2, 0f3f800000; mov.f32 %f3, 0f3f800000;
    mov.f32 %f4, 0f3f800000; mov.f32 %f5, 0f3f800000; mov.f32 %f6, 0f3f800000; mov.f32 %f7, 0f3f800000;
    mov.f32 %f8, 0f3f800000; mov.f32 %f9, 0f3f800000; mov.f32 %f10, 0f3f800000; mov.f32 %f11, 0f3f800000;
    mov.f32 %f12, 0f3f800000; mov.f32 %f13, 0f3f800000; mov.f32 %f14, 0f3f800000; mov.f32 %f15, 0f3f800000;

    mov.u32 %r11, 0;
LOOP:
    setp.ge.u32 %p0, %r11, %r6;
    @%p0 bra DONE;
{body}
    add.u32 %r11, %r11, 1;
    bra LOOP;
DONE:
    add.f32 %f16, %f0, %f4;
    add.f32 %f17, %f8, %f12;
    add.f32 %f16, %f16, %f17;
    mul.wide.u32 %rd1, %r10, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f16;
    ret;
}}
"""
    else:
        mma_lines = []
        for _ in range(inner_unroll):
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c0, %c1}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c0, %c1};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c2, %c3}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c2, %c3};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c4, %c5}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c4, %c5};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c6, %c7}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c6, %c7};"
            )
        body = "\n".join(mma_lines)
        ptx = f"""\
.version 7.5
.target sm_80
.address_size 64

.visible .entry mma_bench(
    .param .u64 out_ptr,
    .param .u32 iters
)
{{
    .reg .pred %p<2>;
    .reg .b32 %a<6>;
    .reg .b32 %c<10>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r6, [iters];
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mov.b32 %a0, 0x34003400;
    mov.b32 %a1, 0x34003400;
    mov.b32 %a2, 0x34003400;
    mov.b32 %a3, 0x34003400;
    mov.b32 %a4, 0x34003400;
    mov.b32 %a5, 0x34003400;

    mov.b32 %c0, 0x3c003c00; mov.b32 %c1, 0x3c003c00;
    mov.b32 %c2, 0x3c003c00; mov.b32 %c3, 0x3c003c00;
    mov.b32 %c4, 0x3c003c00; mov.b32 %c5, 0x3c003c00;
    mov.b32 %c6, 0x3c003c00; mov.b32 %c7, 0x3c003c00;

    mov.u32 %r11, 0;
LOOP:
    setp.ge.u32 %p0, %r11, %r6;
    @%p0 bra DONE;
{body}
    add.u32 %r11, %r11, 1;
    bra LOOP;
DONE:
    xor.b32 %c8, %c0, %c2;
    xor.b32 %c9, %c4, %c6;
    xor.b32 %c8, %c8, %c9;
    mul.wide.u32 %rd1, %r10, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.b32 [%rd2], %c8;
    ret;
}}
"""
    return ptx.encode("ascii") + b"\x00"


def compute_ratio_and_rate(
    fp32_median_s: float, fp16_median_s: float
) -> tuple[float | None, str]:
    """Computes FP32/FP16 throughput ratio from unrounded median GPU times.

    Both modes execute identical FLOPs, so throughput(fp32) / throughput(fp16) ==
    fp16_median_s / fp32_median_s. Returns `(None, "inconclusive")` if either median
    is non-positive or non-finite.
    """
    if (
        not math.isfinite(fp32_median_s)
        or not math.isfinite(fp16_median_s)
        or fp32_median_s <= 0.0
        or fp16_median_s <= 0.0
    ):
        return None, "inconclusive"
    ratio = fp16_median_s / fp32_median_s
    if not math.isfinite(ratio):
        return None, "inconclusive"
    return ratio, ("full" if ratio >= 0.78 else "half")


def run_kernel(
    cu: ctypes.CDLL,
    ptx: bytes,
    d_out: c_uint64,
    grid_x: int,
    block_x: int,
    iters: int,
    inner_unroll: int,
    repeats: int,
) -> tuple[dict[str, float | None], float]:
    mod = c_void_p()
    err_buf = ctypes.create_string_buffer(4096)
    opts = (c_int * 2)(CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
    vals = (c_void_p * 2)(ctypes.cast(err_buf, c_void_p), c_void_p(len(err_buf)))
    rc = cu.cuModuleLoadDataEx(byref(mod), c_char_p(ptx), 2, opts, vals)
    if rc != 0:
        msg = err_buf.value.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"cuModuleLoadDataEx failed with CUDA error {rc}: {msg}")
    fn = c_void_p()
    ev_start = c_void_p()
    ev_stop = c_void_p()
    try:
        ck(cu.cuModuleGetFunction(byref(fn), mod, b"mma_bench"), "cuModuleGetFunction")
        ck(cu.cuEventCreate(byref(ev_start), 0), "cuEventCreate(start)")
        ck(cu.cuEventCreate(byref(ev_stop), 0), "cuEventCreate(stop)")

        p_out = c_uint64(d_out.value)
        p_iters = c_uint(iters)
        params = (c_void_p * 2)(ctypes.addressof(p_out), ctypes.addressof(p_iters))

        # Warmup launch
        ck(
            cu.cuLaunchKernel(
                fn, grid_x, 1, 1, block_x, 1, 1, 0, c_void_p(0), params, c_void_p(0)
            ),
            "cuLaunchKernel(warmup)",
        )
        ck(cu.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")

        warps = grid_x * (block_x // 32)
        # 4 independent mma instructions per unroll step, each 2 * 16 * 8 * 16 = 4096 FLOPs per warp
        flops_per_run = warps * iters * inner_unroll * 4 * 4096

        times_s: list[float] = []
        elapsed_ms = c_float()
        for _ in range(repeats):
            ck(cu.cuEventRecord(ev_start, c_void_p(0)), "cuEventRecord(start)")
            ck(
                cu.cuLaunchKernel(
                    fn, grid_x, 1, 1, block_x, 1, 1, 0, c_void_p(0), params, c_void_p(0)
                ),
                "cuLaunchKernel",
            )
            ck(cu.cuEventRecord(ev_stop, c_void_p(0)), "cuEventRecord(stop)")
            ck(cu.cuEventSynchronize(ev_stop), "cuEventSynchronize")
            ck(cu.cuEventElapsedTime(byref(elapsed_ms), ev_start, ev_stop), "cuEventElapsedTime")
            times_s.append(elapsed_ms.value / 1e3)
    finally:
        if ev_stop.value:
            cu.cuEventDestroy_v2(ev_stop)
        if ev_start.value:
            cu.cuEventDestroy_v2(ev_start)
        ck(cu.cuModuleUnload(mod), "cuModuleUnload")
    median_s = float(statistics.median(times_s))
    best_s = float(min(times_s))
    median_tflops = (
        round((flops_per_run / median_s) / 1e12, 3)
        if (math.isfinite(median_s) and median_s > 0.0)
        else None
    )
    best_tflops = (
        round((flops_per_run / best_s) / 1e12, 3)
        if (math.isfinite(best_s) and best_s > 0.0)
        else None
    )
    return (
        {
            "median_ms": round(median_s * 1e3, 3) if math.isfinite(median_s) else None,
            "best_ms": round(best_s * 1e3, 3) if math.isfinite(best_s) else None,
            "median_tflops": median_tflops,
            "best_tflops": best_tflops,
        },
        median_s,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--iters", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.iters < 1 or args.iters > 0xFFFFFFFF:
        raise ValueError("--iters must be between 1 and 4294967295 (u32)")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    cu = load_cuda()
    cu.cuInit.argtypes = [c_uint]
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
    cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, c_int, c_int]
    cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
    cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(c_void_p), c_uint, c_int]
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_uint64), c_size_t]
    cu.cuMemFree_v2.argtypes = [c_uint64]
    cu.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(c_void_p),
        c_char_p,
        c_uint,
        ctypes.POINTER(c_int),
        ctypes.POINTER(c_void_p),
    ]
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, c_char_p]
    cu.cuEventCreate.argtypes = [ctypes.POINTER(c_void_p), c_uint]
    cu.cuEventRecord.argtypes = [c_void_p, c_void_p]
    cu.cuEventSynchronize.argtypes = [c_void_p]
    cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(c_float), c_void_p, c_void_p]
    cu.cuEventDestroy_v2.argtypes = [c_void_p]
    cu.cuLaunchKernel.argtypes = [
        c_void_p,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, c_void_p, ctypes.POINTER(c_void_p), c_void_p,
    ]
    cu.cuModuleUnload.argtypes = [c_void_p]
    cu.cuCtxDestroy_v2.argtypes = [c_void_p]

    ck(cu.cuInit(0), "cuInit")
    dev = c_int()
    ck(cu.cuDeviceGet(byref(dev), args.device), "cuDeviceGet")
    name_buf = ctypes.create_string_buffer(256)
    ck(cu.cuDeviceGetName(name_buf, len(name_buf), dev), "cuDeviceGetName")

    sm_count = c_int()
    cc_maj = c_int()
    cc_min = c_int()
    ck(cu.cuDeviceGetAttribute(byref(sm_count), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "attr(sm)")
    ck(cu.cuDeviceGetAttribute(byref(cc_maj), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "attr(maj)")
    ck(cu.cuDeviceGetAttribute(byref(cc_min), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "attr(min)")
    sm = cc_maj.value * 10 + cc_min.value

    ctx = c_void_p()
    ck(cu.cuCtxCreate_v2(byref(ctx), 0, dev), "cuCtxCreate_v2")
    try:
        grid_x = max(sm_count.value * 16, 64)
        block_x = 256
        out_bytes = grid_x * block_x * 4
        d_out = c_uint64()
        ck(cu.cuMemAlloc_v2(byref(d_out), out_bytes), "cuMemAlloc_v2")
        try:
            inner_unroll = 16
            fp32, fp32_median_s = run_kernel(
                cu, build_mma_ptx(sm, True, inner_unroll), d_out, grid_x, block_x,
                args.iters, inner_unroll, args.repeats,
            )
            fp16, fp16_median_s = run_kernel(
                cu, build_mma_ptx(sm, False, inner_unroll), d_out, grid_x, block_x,
                args.iters, inner_unroll, args.repeats,
            )
        finally:
            cu.cuMemFree_v2(d_out)
    finally:
        cu.cuCtxDestroy_v2(ctx)

    ratio, inferred_rate = compute_ratio_and_rate(fp32_median_s, fp16_median_s)
    report = {
        "device": name_buf.value.decode("utf-8", errors="replace"),
        "sm": f"sm_{sm}",
        "sm_count": sm_count.value,
        "fp16_to_fp32_acc": fp32,
        "fp16_to_fp16_acc": fp16,
        "fp32_to_fp16_ratio": round(ratio, 3) if ratio is not None else None,
        "inferred_rate": inferred_rate,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
