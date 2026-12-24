#![allow(dead_code)]
//! Additional REA-derived RM control handlers (Batch 5: Device `0x0080xxxx` and
//! Subdevice `0x2080xxxx`) matching NVIDIA 580.178.04 (`nv-kernel.o_binary`) on GV100.
//!
//! Every handler here was decompiled from `nv-kernel.o_binary` via Ghidra REA and
//! cross-checked against the GV100 `OBJGPU` in Unicorn. All handlers and [`dispatch`]
//! are `#[inline(never)]` so kernel stack usage stays <= 1,024 bytes, and buffer clears
//! use `core::hint::black_box(0)` so LLVM emits zero `memset`/`memcpy` calls.
use crate::le::idx::{put_u32, u32 as get_u32};
use crate::rmapi::ctrl_common::{zero_and_return, zero_slice};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `_nv022217rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_GPU_028D: u32 = 0x0080_028d;
/// `_nv022199rm` -> `_nv022200rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_GPU_0294: u32 = 0x0080_0294;
/// `_nv022218rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_GPU_0297: u32 = 0x0080_0297;
/// `_nv022240rm` -> fwd `0x00802002` (32 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FIFO_1107: u32 = 0x0080_1107;
/// `_nv022242rm` -> fwd `0x00802003` (32 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FIFO_1108: u32 = 0x0080_1108;
/// `_nv022236rm` (48 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_DEV_GR_CAPS_V2: u32 = 0x0080_1109;
/// `_nv022173rm` (304 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FB_1303: u32 = 0x0080_1303;
/// `_nv022185rm` -> `_nv022186rm` (12 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FIFO17_1707: u32 = 0x0080_1707;
/// `_nv022189rm` -> `_nv022190rm` (12 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FIFO17_170E: u32 = 0x0080_170e;
/// `_nv022181rm`: device FIFO capabilities returned inline.
pub const CMD_DEV_FIFO17_1713: u32 = 0x0080_1713;
/// `_nv022193rm` -> `_nv022194rm` (16396 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_FIFO17_1714: u32 = 0x0080_1714;
/// `_nv022159rm` -> `_nv022160rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_DMA_1805: u32 = 0x0080_1805;
/// `_nv022168rm` (32 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_DMA_1813: u32 = 0x0080_1813;
/// `_nv022170rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_DMA_1814: u32 = 0x0080_1814;
/// `_nv022246rm` -> `_nv022247rm` (12 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_GR1B_1B02: u32 = 0x0080_1b02;
/// `_nv022146rm` -> `_nv022147rm` (12 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_BSP_1C02: u32 = 0x0080_1c02;
/// `_nv022249rm` -> `_nv022250rm` (16 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_MSENC_1F02: u32 = 0x0080_1f02;
/// `_nv022223rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_INTERNAL_2002: u32 = 0x0080_2002;
/// `_nv022228rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_INTERNAL_2003: u32 = 0x0080_2003;
/// `_nv022233rm` (0 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`, `stA=0x3f`).
pub const CMD_DEV_INTERNAL_2004: u32 = 0x0080_2004;
/// `_nv022231rm` (16396 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_INTERNAL_2005: u32 = 0x0080_2005;
/// `_nv022235rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`, `stA=0x40`).
pub const CMD_DEV_INTERNAL_2007: u32 = 0x0080_2007;
/// `_nv022232rm` (804 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_DEV_INTERNAL_2008: u32 = 0x0080_2008;
/// `_nv022234rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`, `stA=0x0`).
pub const CMD_DEV_INTERNAL_2009: u32 = 0x0080_2009;
/// `_nv022225rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_INTERNAL_2045: u32 = 0x0080_2045;
/// `_nv022241rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_INTERNAL_2046: u32 = 0x0080_2046;
/// `_nv022258rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_PERF99_9904: u32 = 0x0080_9904;
/// `_nv022260rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_PERF99_9905: u32 = 0x0080_9905;
/// `_nv022259rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_PERF99_9906: u32 = 0x0080_9906;
/// `_nv022256rm` (16 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_PERF99_9908: u32 = 0x0080_9908;
/// `_nv022257rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_DEV_PERF99_9910: u32 = 0x0080_9910;
/// `_nv057855rm` (56 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_012D: u32 = 0x2080_012d;
/// `_nv057899rm` -> `_nv057900rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0134: u32 = 0x2080_0134;
/// `_nv057890rm` -> `_nv057891rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0136: u32 = 0x2080_0136;
/// `_nv057823rm` (4 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0140: u32 = 0x2080_0140;
/// `_nv057876rm` -> `_nv057877rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_0153: u32 = 0x2080_0153;
/// `_nv057816rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0154: u32 = 0x2080_0154;
/// `_nv057882rm` -> `_nv057883rm` (24 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_015F: u32 = 0x2080_015f;
/// `_nv057835rm` (56 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0168: u32 = 0x2080_0168;
/// `_nv057850rm` (24 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_016B: u32 = 0x2080_016b;
/// `_nv057794rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_016C: u32 = 0x2080_016c;
/// `_nv057902rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_016F: u32 = 0x2080_016f;
/// `_nv057799rm` (1008 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0179: u32 = 0x2080_0179;
/// `_nv057814rm` (672 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_017A: u32 = 0x2080_017a;
/// `_nv057833rm` (280 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0181: u32 = 0x2080_0181;
/// `_nv057824rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_0188: u32 = 0x2080_0188;
/// `_nv057785rm` (40 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_018B: u32 = 0x2080_018b;
/// `_nv057844rm` (220 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_019F: u32 = 0x2080_019f;
/// `_nv057759rm` (1672 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_01A0: u32 = 0x2080_01a0;
/// `_nv057791rm` (168 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_GPU_01A2: u32 = 0x2080_01a2;
/// `_nv057790rm` (152 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_GPU_01E5: u32 = 0x2080_01e5;
/// `_nv058032rm` (2 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_01F5: u32 = 0x2080_01f5;
/// `_nv057967rm` (532 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_I2C_0601: u32 = 0x2080_0601;
/// `_nv057969rm` (276 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_I2C_0602: u32 = 0x2080_0602;
/// `_nv057968rm` (276 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_I2C_0603: u32 = 0x2080_0603;
/// `_nv057970rm` (276 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_I2C_0604: u32 = 0x2080_0604;
/// `_nv057406rm` -> `_nv057407rm` (48 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_MC_0808: u32 = 0x2080_0808;
/// `_nv057402rm` -> `_nv057403rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_MC_0809: u32 = 0x2080_0809;
/// `_nv057394rm` -> `_nv057395rm` (124 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_MC_0810: u32 = 0x2080_0810;
/// `_nv057918rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A02: u32 = 0x2080_0a02;
/// `_nv057913rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A03: u32 = 0x2080_0a03;
/// `_nv057917rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A04: u32 = 0x2080_0a04;
/// `_nv057912rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A05: u32 = 0x2080_0a05;
/// `_nv057950rm` (152 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A06: u32 = 0x2080_0a06;
/// `_nv057916rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A07: u32 = 0x2080_0a07;
/// `_nv057949rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A08: u32 = 0x2080_0a08;
/// `_nv057914rm` (112 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A09: u32 = 0x2080_0a09;
/// `_nv057948rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A0A: u32 = 0x2080_0a0a;
/// `_nv057920rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A0C: u32 = 0x2080_0a0c;
/// `_nv057921rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A0E: u32 = 0x2080_0a0e;
/// `_nv057924rm` (3208 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A0F: u32 = 0x2080_0a0f;
/// `_nv057927rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A10: u32 = 0x2080_0a10;
/// `_nv057926rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A11: u32 = 0x2080_0a11;
/// `_nv057925rm` (272 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A12: u32 = 0x2080_0a12;
/// `_nv057928rm` (276 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A13: u32 = 0x2080_0a13;
/// `_nv058037rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0A14: u32 = 0x2080_0a14;
/// `_nv057952rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A17: u32 = 0x2080_0a17;
/// `_nv058236rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A1C: u32 = 0x2080_0a1c;
/// `_nv058143rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A1E: u32 = 0x2080_0a1e;
/// `_nv058190rm` (184 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A1F: u32 = 0x2080_0a1f;
/// `_nv057934rm` (184 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A20: u32 = 0x2080_0a20;
/// `_nv058063rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A21: u32 = 0x2080_0a21;
/// `_nv058195rm` (34592 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A22: u32 = 0x2080_0a22;
/// `_nv057938rm` (34592 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A23: u32 = 0x2080_0a23;
/// `_nv058059rm` (64 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A24: u32 = 0x2080_0a24;
/// `_nv058093rm` (32 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A25: u32 = 0x2080_0a25;
/// `_nv058194rm` (3008 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A26: u32 = 0x2080_0a26;
/// `_nv057937rm` (3008 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A27: u32 = 0x2080_0a27;
/// `_nv058196rm` (3712 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2A: u32 = 0x2080_0a2a;
/// `_nv057939rm` (3712 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2B: u32 = 0x2080_0a2b;
/// `_nv058203rm` (320 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2C: u32 = 0x2080_0a2c;
/// `_nv057947rm` (320 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2D: u32 = 0x2080_0a2d;
/// `_nv058199rm` (96 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2E: u32 = 0x2080_0a2e;
/// `_nv057943rm` (96 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A2F: u32 = 0x2080_0a2f;
/// `_nv058198rm` (512 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A30: u32 = 0x2080_0a30;
/// `_nv057942rm` (512 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A31: u32 = 0x2080_0a31;
/// `_nv058191rm` (1664 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A32: u32 = 0x2080_0a32;
/// `_nv057935rm` (1664 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A33: u32 = 0x2080_0a33;
/// `_nv058201rm` (72 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A34: u32 = 0x2080_0a34;
/// `_nv057945rm` (72 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A35: u32 = 0x2080_0a35;
/// `_nv058005rm` (88 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A36: u32 = 0x2080_0a36;
/// `_nv057931rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A37: u32 = 0x2080_0a37;
/// `_nv057929rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A38: u32 = 0x2080_0a38;
/// `_nv057932rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A39: u32 = 0x2080_0a39;
/// `_nv057933rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A3A: u32 = 0x2080_0a3a;
/// `_nv057930rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A3B: u32 = 0x2080_0a3b;
/// `_nv057936rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A3C: u32 = 0x2080_0a3c;
/// `_nv058192rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A3D: u32 = 0x2080_0a3d;
/// `_nv058193rm` (256 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A3F: u32 = 0x2080_0a3f;
/// `_nv058006rm` (24580 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A40: u32 = 0x2080_0a40;
/// `_nv058014rm` (8204 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A41: u32 = 0x2080_0a41;
/// `_nv058052rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_INTERNAL_0A43: u32 = 0x2080_0a43;
/// `_nv058047rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A44: u32 = 0x2080_0a44;
/// `_nv057983rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A46: u32 = 0x2080_0a46;
/// `_nv057941rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A47: u32 = 0x2080_0a47;
/// `_nv058197rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A48: u32 = 0x2080_0a48;
/// `_nv057604rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A49: u32 = 0x2080_0a49;
/// `_nv058120rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A4A: u32 = 0x2080_0a4a;
/// `_nv057603rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_INTERNAL_0A4D: u32 = 0x2080_0a4d;
/// `_nv058137rm` (6488 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A4F: u32 = 0x2080_0a4f;
/// `_nv058076rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A50: u32 = 0x2080_0a50;
/// `_nv058254rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A51: u32 = 0x2080_0a51;
/// `_nv058136rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A52: u32 = 0x2080_0a52;
/// `_nv058001rm` (4112 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A53: u32 = 0x2080_0a53;
/// `_nv057601rm` (492 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A54: u32 = 0x2080_0a54;
/// `_nv058048rm` (92 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A56: u32 = 0x2080_0a56;
/// `_nv057600rm` (56 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_INTERNAL_0A58: u32 = 0x2080_0a58;
/// `_nv057768rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A59: u32 = 0x2080_0a59;
/// `_nv057919rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A5A: u32 = 0x2080_0a5a;
/// `_nv057666rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A5B: u32 = 0x2080_0a5b;
/// `_nv057594rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A5D: u32 = 0x2080_0a5d;
/// `_nv058003rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A5E: u32 = 0x2080_0a5e;
/// `_nv058083rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A5F: u32 = 0x2080_0a5f;
/// `_nv058138rm` (240 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A60: u32 = 0x2080_0a60;
/// `_nv057999rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A61: u32 = 0x2080_0a61;
/// `_nv058086rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A62: u32 = 0x2080_0a62;
/// `_nv058133rm` (6488 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A63: u32 = 0x2080_0a63;
/// `_nv058132rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A65: u32 = 0x2080_0a65;
/// `_nv058134rm` (240 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A66: u32 = 0x2080_0a66;
/// `_nv058208rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A67: u32 = 0x2080_0a67;
/// `_nv058229rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A68: u32 = 0x2080_0a68;
/// `_nv058119rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A6A: u32 = 0x2080_0a6a;
/// `_nv058233rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A6B: u32 = 0x2080_0a6b;
/// `_nv058239rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A6C: u32 = 0x2080_0a6c;
/// `_nv058227rm` (0 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A6D: u32 = 0x2080_0a6d;
/// `_nv058226rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A6E: u32 = 0x2080_0a6e;
/// `_nv058240rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A6F: u32 = 0x2080_0a6f;
/// `_nv057979rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A70: u32 = 0x2080_0a70;
/// `_nv057981rm` (48 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A71: u32 = 0x2080_0a71;
/// `_nv057982rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A72: u32 = 0x2080_0a72;
/// `_nv057978rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A73: u32 = 0x2080_0a73;
/// `_nv057977rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A74: u32 = 0x2080_0a74;
/// `_nv057980rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A75: u32 = 0x2080_0a75;
/// `_nv058089rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A78: u32 = 0x2080_0a78;
/// `_nv058027rm` (40 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A7A: u32 = 0x2080_0a7a;
/// `_nv058117rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A7B: u32 = 0x2080_0a7b;
/// `_nv058099rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0A81: u32 = 0x2080_0a81;
/// `_nv058091rm` (40 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A82: u32 = 0x2080_0a82;
/// `_nv058062rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A83: u32 = 0x2080_0a83;
/// `_nv058077rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A84: u32 = 0x2080_0a84;
/// `_nv058068rm` (264 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A85: u32 = 0x2080_0a85;
/// `_nv058074rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A86: u32 = 0x2080_0a86;
/// `_nv058070rm` (1056 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A87: u32 = 0x2080_0a87;
/// `_nv058122rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A89: u32 = 0x2080_0a89;
/// `_nv058081rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A8F: u32 = 0x2080_0a8f;
/// `_nv058058rm` (72 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A90: u32 = 0x2080_0a90;
/// `_nv058060rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A92: u32 = 0x2080_0a92;
/// `_nv058067rm` (3616 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A93: u32 = 0x2080_0a93;
/// `_nv058087rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A94: u32 = 0x2080_0a94;
/// `_nv058079rm` (264 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A95: u32 = 0x2080_0a95;
/// `_nv058064rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A97: u32 = 0x2080_0a97;
/// `_nv058102rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x16`, `stA=0x0`).
pub const CMD_INTERNAL_0A98: u32 = 0x2080_0a98;
/// `_nv058103rm` (3 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A99: u32 = 0x2080_0a99;
/// `_nv058095rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A9A: u32 = 0x2080_0a9a;
/// `_nv058017rm` (2064 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_INTERNAL_0A9B: u32 = 0x2080_0a9b;
/// `_nv058019rm` (0 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0A9C: u32 = 0x2080_0a9c;
/// `_nv058016rm` (24032 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A9D: u32 = 0x2080_0a9d;
/// `_nv058018rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0A9E: u32 = 0x2080_0a9e;
/// `_nv058015rm` (184 B): GV100 REA-verified [T1_UNICORN] (`st0=0x57`, `stA=0x57`).
pub const CMD_INTERNAL_0A9F: u32 = 0x2080_0a9f;
/// `_nv058096rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AA0: u32 = 0x2080_0aa0;
/// `_nv058130rm` (228 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AA2: u32 = 0x2080_0aa2;
/// `_nv058050rm` (1864 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AA6: u32 = 0x2080_0aa6;
/// `_nv058045rm` (80 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AA7: u32 = 0x2080_0aa7;
/// `_nv058046rm` (80 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AA9: u32 = 0x2080_0aa9;
/// `_nv058073rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AAB: u32 = 0x2080_0aab;
/// `_nv057386rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AAC: u32 = 0x2080_0aac;
/// `_nv058061rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AAD: u32 = 0x2080_0aad;
/// `_nv057472rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB2: u32 = 0x2080_0ab2;
/// `_nv058123rm` (1284 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB5: u32 = 0x2080_0ab5;
/// `_nv058121rm` (132 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB6: u32 = 0x2080_0ab6;
/// `_nv057997rm` (536 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB7: u32 = 0x2080_0ab7;
/// `_nv058012rm` (3 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB8: u32 = 0x2080_0ab8;
/// `_nv057391rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AB9: u32 = 0x2080_0ab9;
/// `_nv058131rm` (196 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ABA: u32 = 0x2080_0aba;
/// `_nv058135rm` (196 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ABB: u32 = 0x2080_0abb;
/// `_nv058043rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ABE: u32 = 0x2080_0abe;
/// `_nv058040rm` (96 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`, `stA=0x40`).
pub const CMD_INTERNAL_0ABF: u32 = 0x2080_0abf;
/// `_nv058036rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0AC0: u32 = 0x2080_0ac0;
/// `_nv058042rm` (52 B): GV100 REA-verified [T1_UNICORN] (`st0=0xffff`, `stA=0xffff`).
pub const CMD_INTERNAL_0AC1: u32 = 0x2080_0ac1;
/// `_nv057996rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AC2: u32 = 0x2080_0ac2;
/// `_nv058002rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AC3: u32 = 0x2080_0ac3;
/// `_nv058038rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AC4: u32 = 0x2080_0ac4;
/// `_nv058055rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AC5: u32 = 0x2080_0ac5;
/// `_nv058118rm` (4104 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0AC6: u32 = 0x2080_0ac6;
/// `_nv058039rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0xffff`, `stA=0xffff`).
pub const CMD_INTERNAL_0AC9: u32 = 0x2080_0ac9;
/// `_nv058041rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ACA: u32 = 0x2080_0aca;
/// `_nv058129rm` (2 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ACB: u32 = 0x2080_0acb;
/// `_nv058114rm` (16 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ACC: u32 = 0x2080_0acc;
/// `_nv058115rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AD0: u32 = 0x2080_0ad0;
/// `_nv058140rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x2c`, `stA=0x2c`).
pub const CMD_INTERNAL_0AD1: u32 = 0x2080_0ad1;
/// `_nv058111rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AD2: u32 = 0x2080_0ad2;
/// `_nv058112rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AD3: u32 = 0x2080_0ad3;
/// `_nv058000rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AD8: u32 = 0x2080_0ad8;
/// `_nv057382rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ADB: u32 = 0x2080_0adb;
/// `_nv057992rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ADD: u32 = 0x2080_0add;
/// `_nv058128rm` (8388 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ADF: u32 = 0x2080_0adf;
/// `_nv057988rm` (28 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AE5: u32 = 0x2080_0ae5;
/// `_nv057987rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AE6: u32 = 0x2080_0ae6;
/// `_nv057990rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AE8: u32 = 0x2080_0ae8;
/// `_nv058075rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AEA: u32 = 0x2080_0aea;
/// `_nv058026rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AEB: u32 = 0x2080_0aeb;
/// `_nv058031rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AEC: u32 = 0x2080_0aec;
/// `_nv058028rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AEE: u32 = 0x2080_0aee;
/// `_nv057998rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AEF: u32 = 0x2080_0aef;
/// `_nv057995rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AF1: u32 = 0x2080_0af1;
/// `_nv057994rm` (0 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AF2: u32 = 0x2080_0af2;
/// `_nv057986rm` (2 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AF3: u32 = 0x2080_0af3;
/// `_nv058010rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AFB: u32 = 0x2080_0afb;
/// `_nv058126rm` (32 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AFC: u32 = 0x2080_0afc;
/// `_nv058113rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AFD: u32 = 0x2080_0afd;
/// `_nv057944rm` (16352 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0B_0B02: u32 = 0x2080_0b02;
/// `_nv058200rm` (16352 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0B_0B03: u32 = 0x2080_0b03;
/// `_nv057946rm` (16352 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0B_0B04: u32 = 0x2080_0b04;
/// `_nv058202rm` (16352 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0B_0B05: u32 = 0x2080_0b05;

/// `0x00802007` (`_nv022235rm`): `params[0] == 0` -> `INVALID_REQUEST` (`0x3f`),
/// else `INVALID_STATE` (`0x40`) on GV100.
#[inline(never)]
fn dev_2007(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::INVALID_REQUEST
    } else {
        status::INVALID_STATE
    }
}

/// `0x00802009` (`_nv022234rm`): `params[0] == 0` -> `INVALID_REQUEST` (`0x3f`), else `OK`.
#[inline(never)]
fn dev_2009(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::INVALID_REQUEST
    } else {
        status::OK
    }
}

/// `0x00809910` (`_nv022257rm`): writes GV100 perf caps byte `params[0] = 2`, returns `OK`.
#[inline(never)]
fn dev_9910(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 2;
    status::OK
}

/// `0x2080018b` (`_nv057785rm`): zeroes `u32@0x24`, returns `NOT_SUPPORTED` (MIG disabled on GV100).
#[inline(never)]
fn gpu_018b(params: &mut [u8]) -> NvStatus {
    if params.len() < 40 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0x24, 0);
    status::NOT_SUPPORTED
}

/// `0x20800a81` (`_nv058099rm`): writes `u32@0 = 1`, returns `OK`.
#[inline(never)]
fn internal_0a81(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 1);
    status::OK
}

/// `0x20800a98` (`_nv058102rm`): `params[0] == 0` -> `ILLEGAL_ACTION` (`0x16`), else `OK`.
#[inline(never)]
fn internal_0a98(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::ILLEGAL_ACTION
    } else {
        status::OK
    }
}

/// `0x20800abf` (`_nv058040rm`): `u32@0x30 == 0 || u32@0x48 == 0` -> `INVALID_ARGUMENT` (`0x1f`),
/// else `INVALID_STATE` (`0x40`).
#[inline(never)]
fn internal_0abf(params: &mut [u8]) -> NvStatus {
    if params.len() < 96 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0x30) == 0 || get_u32(params, 0x48) == 0 {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_STATE
    }
}

/// `0x00801713` (`_nv022181rm` -> `_nv013941rm` -> `_nv040294rm`): FIFO caps, returns `OK`.
///
/// Byte 0 is `0x06` (PCI_PB | VID_PB) on bare metal. Byte 1 comes from KernelFifo flags
/// that the property initializer `_nv005792rm` sets per chip:
/// - `kfifo+0x44c` (`0x10`, HAS_HOST_LB_OVERFLOW_BUG_1667921): GM10x/GM20x (`0x6d417a6`);
/// - `kfifo+0x44d` (`0x20`, MULTI_VAS_PER_CHANGRP): GV100 only, from mask `0xf9f8ffe8`
///   (`0x6d41915`); both are 0 on GP100..GP108 (`0x6d418a8`, `0x6d418af`, `0x6d419a9`).
///
/// The attach-only Unicorn worlds answer `[0x06, 0x10]` (GM107) and `[0x06, 0x20]` (GV100).
/// The mask evidence covers ChipHal 0x18..0x23 (GM107..GV100); any other architecture
/// keeps the previous GV100 answer, which is not verified for it (e.g. GV11B, Kepler).
///
/// Not modelled (bare-metal values assumed): byte 0 is `0x02` instead of `0x06` when
/// `gpu+0x52f7` is set, and gains `0x80` on a virtual function (`gpu+0xe00`) unless
/// `gpu+0x53f8` is set; `kfifo+0x453` adds byte 0 `0x40`; `kfifo+0x454` and `kfifo+0x452` add
/// byte 1 `0x01` and `0x40` (`_nv005792rm` writes neither). Only the device method
/// (`gpu.rs`) answers this control, with the chip's architecture; the batch dispatch has no
/// arm for it, so no caller can get a chip-blind answer.
#[inline(never)]
pub(super) fn fifo_caps_v2(architecture: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 2 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 0x06;
    params[1] = match architecture {
        0x110 | 0x120 => 0x10,
        0x130 => 0x00,
        _ => 0x20,
    };
    status::OK
}

/// `0x00801714` (`_nv022193rm`): `u32@0 == 0` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn check_u32_0_ok_inv(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00809908` (`_nv022256rm`): `u32@0 == 0` -> `INVALID_ARGUMENT`, else `OK`.
#[inline(never)]
fn dev_9908(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::INVALID_ARGUMENT
    } else {
        status::OK
    }
}

/// `0x20800153` (`_nv057876rm`): clears `params[4]`, returns `OK`.
#[inline(never)]
fn gpu_0153(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[4] = 0;
    status::OK
}

/// `0x2080015f` (`_nv057882rm`): zeroes 24 B and writes `u32@0 = 1`, returns `OK`.
#[inline(never)]
fn gpu_015f(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[..24]);
    put_u32(params, 0, 1);
    status::OK
}

/// `0x2080016b` (`_nv057850rm`): `u32@0 == 0` -> `OK`, else `NOT_SUPPORTED`.
#[inline(never)]
fn gpu_016b(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x2080016c` (`_nv057794rm`, `NV2080_CTRL_CMD_GPU_GET_ENCODER_CAPACITY`):
/// `u32@0 == 2` -> `NOT_SUPPORTED`, `u32@0 > 1` -> `INVALID_ARGUMENT`, else writes
/// `u32@4 = 100` (100% bare-metal GV100 encoder capacity) and returns `OK`.
#[inline(never)]
fn gpu_016c(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let enc_type = get_u32(params, 0);
    if enc_type == 2 {
        return status::NOT_SUPPORTED;
    }
    if enc_type > 1 {
        return status::INVALID_ARGUMENT;
    }
    put_u32(params, 4, 100);
    status::OK
}

/// `0x00801707` (`_nv022185rm`): `u32@0 == 0` -> `INVALID_ADDRESS`, `0xffffffff` -> `INVALID_ARGUMENT`,
/// else `NOT_SUPPORTED`.
#[inline(never)]
fn dev_fifo_1707(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::INVALID_ADDRESS,
        0xffff_ffff => status::INVALID_ARGUMENT,
        _ => status::NOT_SUPPORTED,
    }
}

/// `0x00801714` (`_nv022193rm`): `count = u32@0 <= 512` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn dev_fifo_1714(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 512 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20800134` (`_nv057899rm`): `u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`, else `NOT_SUPPORTED`. Stock sets
/// the ECC mode here (stock divergence SD-150).
#[inline(never)]
fn gpu_0134(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20800601`..`0x20800604` (`_nv057967rm`..`_nv057970rm`): `u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`,
/// else `STATE_IN_USE (0x63)`.
#[inline(never)]
fn i2c_0601_0604(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::STATE_IN_USE
    }
}

/// `0x20800810` (`_nv057394rm`): `count = u32@0`: `1..=14` -> zeroes `u32@(8 + i*8)`, `OK`;
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn mc_0810(params: &mut [u8]) -> NvStatus {
    if params.len() < 124 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0) as usize;
    if count == 0 || count > 14 {
        return status::INVALID_ARGUMENT;
    }
    let mut i = 0;
    while i < count {
        put_u32(params, 8 + i * 8, 0);
        i += 1;
    }
    status::OK
}

/// `0x20800a04` (`_nv057917rm`): `u32@0 == 0` -> `NOT_SUPPORTED`, else `INVALID_OBJECT_HANDLE`.
#[inline(never)]
fn internal_0a04(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_OBJECT_HANDLE
    }
}

/// Dispatch a Batch-5 REA-verified RM control.
#[inline(never)]
pub fn dispatch(cmd: u32, params: &mut [u8]) -> Option<NvStatus> {
    let st = match cmd {
        CMD_DEV_GPU_0294 | CMD_GPU_0140 => zero_and_return(params, 4, status::OK),
        CMD_DEV_FIFO17_1707 => dev_fifo_1707(params),
        CMD_DEV_FIFO17_1714 => dev_fifo_1714(params),
        CMD_DEV_INTERNAL_2007 => {
            if params.is_empty() {
                status::INVALID_PARAM_STRUCT
            } else {
                match params[0] {
                    0 => status::INVALID_REQUEST,
                    1 => status::INVALID_STATE,
                    _ => status::OK,
                }
            }
        }
        CMD_DEV_INTERNAL_2009 => dev_2009(params),
        CMD_DEV_PERF99_9905 => zero_and_return(params, 1, status::OK),
        CMD_DEV_PERF99_9906 => zero_and_return(params, 1, status::OK),
        CMD_DEV_PERF99_9908 => dev_9908(params),
        CMD_DEV_PERF99_9910 => dev_9910(params),
        CMD_GPU_0134 => gpu_0134(params),
        CMD_GPU_0153 => gpu_0153(params),
        CMD_GPU_015F => gpu_015f(params),
        CMD_GPU_016B => gpu_016b(params),
        CMD_GPU_016C => gpu_016c(params),
        CMD_MC_0809 => zero_and_return(params, 8, status::OK),
        CMD_GPU_018B => gpu_018b(params),
        CMD_I2C_0601 | CMD_I2C_0602 | CMD_I2C_0603 | CMD_I2C_0604 => i2c_0601_0604(params),
        CMD_MC_0808 => zero_and_return(params, 44, status::OK),
        CMD_MC_0810 => mc_0810(params),
        CMD_INTERNAL_0A04 => internal_0a04(params),
        CMD_INTERNAL_0A14 => zero_and_return(params, 4, status::OK),
        CMD_INTERNAL_0A81 => internal_0a81(params),
        CMD_INTERNAL_0A98 => internal_0a98(params),
        CMD_INTERNAL_0ABF => internal_0abf(params),
        CMD_INTERNAL_0AD1 => NvStatus(0x2c),
        CMD_DEV_INTERNAL_2008
        | CMD_INTERNAL_0A43
        | CMD_INTERNAL_0A4D
        | CMD_INTERNAL_0A58
        | CMD_INTERNAL_0A9B => status::INVALID_ARGUMENT,
        CMD_DEV_INTERNAL_2004 => status::INVALID_REQUEST,
        CMD_DEV_GR_CAPS_V2 | CMD_GPU_01A2 | CMD_GPU_01E5 | CMD_INTERNAL_0A06
        | CMD_INTERNAL_0A0E | CMD_INTERNAL_0A37 | CMD_INTERNAL_0A38 | CMD_INTERNAL_0A39
        | CMD_INTERNAL_0A3A | CMD_INTERNAL_0A3B | CMD_INTERNAL_0A6D => status::INVALID_STATE,
        CMD_DEV_GPU_028D
        | CMD_DEV_GPU_0297
        | CMD_DEV_FIFO_1107
        | CMD_DEV_FIFO_1108
        | CMD_DEV_FB_1303
        | CMD_DEV_FIFO17_170E
        | CMD_DEV_DMA_1813
        | CMD_DEV_DMA_1814
        | CMD_DEV_GR1B_1B02
        | CMD_DEV_BSP_1C02
        | CMD_DEV_MSENC_1F02
        | CMD_DEV_INTERNAL_2002
        | CMD_DEV_INTERNAL_2003
        | CMD_DEV_INTERNAL_2005
        | CMD_DEV_INTERNAL_2045
        | CMD_DEV_INTERNAL_2046
        | CMD_GPU_012D
        | CMD_GPU_0136
        | CMD_GPU_0154
        | CMD_GPU_0168
        | CMD_GPU_016F
        | CMD_GPU_0179
        | CMD_GPU_017A
        | CMD_GPU_0181
        | CMD_GPU_019F
        | CMD_GPU_01A0
        | CMD_GPU_01F5
        | CMD_INTERNAL_0A02
        | CMD_INTERNAL_0A03
        | CMD_INTERNAL_0A05
        | CMD_INTERNAL_0A07
        | CMD_INTERNAL_0A08
        | CMD_INTERNAL_0A09
        | CMD_INTERNAL_0A0A
        | CMD_INTERNAL_0A0C
        | CMD_INTERNAL_0A0F
        | CMD_INTERNAL_0A10
        | CMD_INTERNAL_0A11
        | CMD_INTERNAL_0A12
        | CMD_INTERNAL_0A13
        | CMD_INTERNAL_0A17
        | CMD_INTERNAL_0A1C
        | CMD_INTERNAL_0A1E
        | CMD_INTERNAL_0A1F
        | CMD_INTERNAL_0A20
        | CMD_INTERNAL_0A21
        | CMD_INTERNAL_0A22
        | CMD_INTERNAL_0A23
        | CMD_INTERNAL_0A24
        | CMD_INTERNAL_0A25
        | CMD_INTERNAL_0A26
        | CMD_INTERNAL_0A27
        | CMD_INTERNAL_0A2A
        | CMD_INTERNAL_0A2B
        | CMD_INTERNAL_0A2C
        | CMD_INTERNAL_0A2D
        | CMD_INTERNAL_0A2E
        | CMD_INTERNAL_0A2F
        | CMD_INTERNAL_0A30
        | CMD_INTERNAL_0A31
        | CMD_INTERNAL_0A32
        | CMD_INTERNAL_0A33
        | CMD_INTERNAL_0A34
        | CMD_INTERNAL_0A35
        | CMD_INTERNAL_0A36
        | CMD_INTERNAL_0A3C
        | CMD_INTERNAL_0A3D
        | CMD_INTERNAL_0A3F
        | CMD_INTERNAL_0A40
        | CMD_INTERNAL_0A41
        | CMD_INTERNAL_0A44
        | CMD_INTERNAL_0A46
        | CMD_INTERNAL_0A47
        | CMD_INTERNAL_0A48
        | CMD_INTERNAL_0A49
        | CMD_INTERNAL_0A4A
        | CMD_INTERNAL_0A4F
        | CMD_INTERNAL_0A50
        | CMD_INTERNAL_0A51
        | CMD_INTERNAL_0A52
        | CMD_INTERNAL_0A53
        | CMD_INTERNAL_0A54
        | CMD_INTERNAL_0A56
        | CMD_INTERNAL_0A59
        | CMD_INTERNAL_0A5A
        | CMD_INTERNAL_0A5B
        | CMD_INTERNAL_0A5D
        | CMD_INTERNAL_0A5E
        | CMD_INTERNAL_0A5F
        | CMD_INTERNAL_0A60
        | CMD_INTERNAL_0A61
        | CMD_INTERNAL_0A62
        | CMD_INTERNAL_0A63
        | CMD_INTERNAL_0A65
        | CMD_INTERNAL_0A66
        | CMD_INTERNAL_0A67
        | CMD_INTERNAL_0A68
        | CMD_INTERNAL_0A6A
        | CMD_INTERNAL_0A6B
        | CMD_INTERNAL_0A6C
        | CMD_INTERNAL_0A6E
        | CMD_INTERNAL_0A6F
        | CMD_INTERNAL_0A70
        | CMD_INTERNAL_0A71
        | CMD_INTERNAL_0A72
        | CMD_INTERNAL_0A73
        | CMD_INTERNAL_0A74
        | CMD_INTERNAL_0A75
        | CMD_INTERNAL_0A78
        | CMD_INTERNAL_0A7A
        | CMD_INTERNAL_0A7B
        | CMD_INTERNAL_0A82
        | CMD_INTERNAL_0A83
        | CMD_INTERNAL_0A84
        | CMD_INTERNAL_0A85
        | CMD_INTERNAL_0A86
        | CMD_INTERNAL_0A87
        | CMD_INTERNAL_0A89
        | CMD_INTERNAL_0A8F
        | CMD_INTERNAL_0A90
        | CMD_INTERNAL_0A92
        | CMD_INTERNAL_0A93
        | CMD_INTERNAL_0A94
        | CMD_INTERNAL_0A95
        | CMD_INTERNAL_0A97
        | CMD_INTERNAL_0A99
        | CMD_INTERNAL_0A9A
        | CMD_INTERNAL_0A9D
        | CMD_INTERNAL_0A9E
        | CMD_INTERNAL_0AA0
        | CMD_INTERNAL_0AA2
        | CMD_INTERNAL_0AA6
        | CMD_INTERNAL_0AA7
        | CMD_INTERNAL_0AA9
        | CMD_INTERNAL_0AAB
        | CMD_INTERNAL_0AAC
        | CMD_INTERNAL_0AAD
        | CMD_INTERNAL_0AB2
        | CMD_INTERNAL_0AB5
        | CMD_INTERNAL_0AB6
        | CMD_INTERNAL_0AB7
        | CMD_INTERNAL_0AB8
        | CMD_INTERNAL_0AB9
        | CMD_INTERNAL_0ABA
        | CMD_INTERNAL_0ABB
        | CMD_INTERNAL_0ABE
        | CMD_INTERNAL_0AC2
        | CMD_INTERNAL_0AC3
        | CMD_INTERNAL_0AC4
        | CMD_INTERNAL_0AC5
        | CMD_INTERNAL_0ACA
        | CMD_INTERNAL_0ACB
        | CMD_INTERNAL_0ACC
        | CMD_INTERNAL_0AD0
        | CMD_INTERNAL_0AD2
        | CMD_INTERNAL_0AD3
        | CMD_INTERNAL_0AD8
        | CMD_INTERNAL_0ADB
        | CMD_INTERNAL_0ADD
        | CMD_INTERNAL_0ADF
        | CMD_INTERNAL_0AE5
        | CMD_INTERNAL_0AE6
        | CMD_INTERNAL_0AE8
        | CMD_INTERNAL_0AEA
        | CMD_INTERNAL_0AEB
        | CMD_INTERNAL_0AEC
        | CMD_INTERNAL_0AEE
        | CMD_INTERNAL_0AEF
        | CMD_INTERNAL_0AF1
        | CMD_INTERNAL_0AF2
        | CMD_INTERNAL_0AF3
        | CMD_INTERNAL_0AFB
        | CMD_INTERNAL_0AFC
        | CMD_INTERNAL_0AFD
        | CMD_INTERNAL_0B_0B02
        | CMD_INTERNAL_0B_0B03
        | CMD_INTERNAL_0B_0B04
        | CMD_INTERNAL_0B_0B05 => status::NOT_SUPPORTED,
        CMD_INTERNAL_0A9F => status::OBJECT_NOT_FOUND,
        CMD_DEV_DMA_1805 | CMD_DEV_PERF99_9904 | CMD_INTERNAL_0A9C | CMD_INTERNAL_0AC0
        | CMD_INTERNAL_0AC6 => status::OK,
        CMD_INTERNAL_0AC1 | CMD_INTERNAL_0AC9 => status::UNKNOWN_ESCAPE,
        _ => return None,
    };
    Some(st)
}
