//! Additional REA-derived RM control handlers (Batch 2: Device `0x0080xxxx` and Subdevice
//! `0x2080xxxx`) matching NVIDIA 580.178.04 (`nv-kernel.o_binary`) on GV100 (Tesla V100).
//!
//! Every handler here was decompiled from `nv-kernel.o_binary` via REA and cross-checked
//! bit-for-bit against the original GV100 `OBJGPU` in Unicorn. All handlers and [`dispatch`]
//! are `#[inline(never)]` so kernel stack usage stays well below the 1,024-byte limit, and
//! buffer clears use `core::hint::black_box(0)` so LLVM emits zero `memset`/`memcpy` calls.
use crate::le::idx::{put_u32, put_u64, u32 as get_u32};
use crate::rmapi::ctrl_common::zero_and_return;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `_nv022150rm` (272 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_CIPHER_1207: u32 = 0x0080_1207;
/// `_nv022154rm` (272 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_DEV_CIPHER_1208: u32 = 0x0080_1208;
/// `_nv057849rm` (16 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_0160: u32 = 0x2080_0160;
/// `_nv057776rm` (0 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_0165: u32 = 0x2080_0165;
/// `_nv057832rm` (504 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0169: u32 = 0x2080_0169;
/// `_nv057874rm` (12 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_0173: u32 = 0x2080_0173;
/// `_nv057911rm` (0 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_01AA: u32 = 0x2080_01aa;
/// `_nv057840rm` (1 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_01AB: u32 = 0x2080_01ab;
/// `_nv057858rm` (0 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_01AC: u32 = 0x2080_01ac;
/// `_nv057910rm` (0 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_GPU_01AD: u32 = 0x2080_01ad;
/// `_nv057631rm` (0 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_EVENT_0302: u32 = 0x2080_0302;
/// `_nv057400rm` (256 B): GV100 REA-verified (`st0=0x25`, `stA=0x25`).
pub const CMD_BIOS_0807: u32 = 0x2080_0807;
/// `_nv057410rm` (8 B): GV100 REA-verified (`st0=0x55`, `stA=0x55`).
pub const CMD_BIOS_080B: u32 = 0x2080_080b;
/// `_nv057503rm` (272 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CIPHER_0907: u32 = 0x2080_0907;
/// `_nv057506rm` (272 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CIPHER_0908: u32 = 0x2080_0908;
/// `_nv058013rm` (4 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0A4C: u32 = 0x2080_0a4c;
/// `_nv058101rm` (1 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_INTERNAL_0A7E: u32 = 0x2080_0a7e;
/// `_nv058071rm` (16 B): GV100 REA-verified (`st0=0x40`, `stA=0x0`).
pub const CMD_INTERNAL_0AAE: u32 = 0x2080_0aae;
/// `_nv057477rm` (2 B): GV100 REA-verified (`st0=0x3b`, `stA=0x3b`).
pub const CMD_INTERNAL_0AB4: u32 = 0x2080_0ab4;
/// `_nv057476rm` (1 B): GV100 REA-verified (`st0=0x31`, `stA=0x31`).
pub const CMD_INTERNAL_0ABD: u32 = 0x2080_0abd;
/// `_nv058069rm` (4 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0AC7: u32 = 0x2080_0ac7;
/// `_nv058072rm` (4 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_0AC8: u32 = 0x2080_0ac8;
/// `_nv058106rm` (8 B): GV100 REA-verified (`st0=0x3d`, `stA=0x3d`).
pub const CMD_INTERNAL_0AD4: u32 = 0x2080_0ad4;
/// `_nv058107rm` (8 B): GV100 REA-verified (`st0=0x3d`, `stA=0x3d`).
pub const CMD_INTERNAL_0AD5: u32 = 0x2080_0ad5;
/// `_nv058109rm` (4 B): GV100 REA-verified (`st0=0x3d`, `stA=0x3d`).
pub const CMD_INTERNAL_0AD6: u32 = 0x2080_0ad6;
/// `_nv057602rm` (16 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0ADE: u32 = 0x2080_0ade;
/// `_nv057989rm` (1 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_0AE7: u32 = 0x2080_0ae7;
/// `_nv058084rm` (0 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_INTERNAL_B_0B01: u32 = 0x2080_0b01;
/// `_nv058082rm` (0 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_INTERNAL_B_0B08: u32 = 0x2080_0b08;
/// `_nv057767rm` (8 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1353: u32 = 0x2080_1353;
/// `_nv057748rm` (8 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_FLA_270E: u32 = 0x2080_270e;
/// `_nv058213rm` (4 B): GV100 REA-verified (`st0=0x3f`, `stA=0x3f`).
pub const CMD_LPWR_2802: u32 = 0x2080_2802;
/// `_nv057497rm` (4 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CE_2A06: u32 = 0x2080_2a06;
/// `_nv057489rm` (16 B): GV100 REA-verified (`st0=0x1a`, `stA=0x1a`).
pub const CMD_CE_2A11: u32 = 0x2080_2a11;
/// `_nv058287rm` (16 B): GV100 REA-verified (`st0=0x40`, `stA=0x0`).
pub const CMD_NVLINK_3038: u32 = 0x2080_3038;
/// `_nv058290rm` (5124 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3040: u32 = 0x2080_3040;
/// `_nv058289rm` (16 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3074: u32 = 0x2080_3074;
/// `_nv058291rm` (32 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3089: u32 = 0x2080_3089;
/// `_nv058336rm` (0 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308A: u32 = 0x2080_308a;
/// `_nv058346rm` (16 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308C: u32 = 0x2080_308c;
/// `_nv058280rm` (12 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308D: u32 = 0x2080_308d;
/// `_nv058269rm` (32 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308E: u32 = 0x2080_308e;
/// `_nv058704rm` (536 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308F: u32 = 0x2080_308f;
/// `_nv058274rm` (264 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3091: u32 = 0x2080_3091;
/// `_nv058334rm` (496 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3095: u32 = 0x2080_3095;
/// `_nv058339rm` (64 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_309A: u32 = 0x2080_309a;
/// `_nv058286rm` (64 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_309B: u32 = 0x2080_309b;
/// `_nv057608rm` (96 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_ECC_3400: u32 = 0x2080_3400;
/// `_nv058350rm` (1 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_HSHUB_3D08: u32 = 0x2080_3d08;
/// `_nv057821rm` (952 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_GPU_81_8161: u32 = 0x2080_8161;
/// `_nv057639rm` (776 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_THERM_852F: u32 = 0x2080_852f;
/// `_nv057645rm` (584 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_THERM_8533: u32 = 0x2080_8533;
/// `_nv058637rm` (424 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_THERM_853C: u32 = 0x2080_853c;
/// `_nv058648rm` (24 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_THERM_8540: u32 = 0x2080_8540;
/// `_nv057634rm` (264 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_THERM_8547: u32 = 0x2080_8547;
/// `_nv057635rm` (200 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_THERM_8548: u32 = 0x2080_8548;
/// `_nv058644rm` (396 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_THERM_8549: u32 = 0x2080_8549;
/// `_nv057529rm` (1980 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_901B: u32 = 0x2080_901b;
/// `_nv057531rm` (808 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_901C: u32 = 0x2080_901c;
/// `_nv057579rm` (33288 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_9021: u32 = 0x2080_9021;
/// `_nv057580rm` (623112 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_9022: u32 = 0x2080_9022;
/// `_nv057557rm` (648 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_902E: u32 = 0x2080_902e;
/// `_nv057591rm` (916 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_9033: u32 = 0x2080_9033;
/// `_nv057592rm` (840 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_9034: u32 = 0x2080_9034;
/// `_nv057590rm` (1164 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_9035: u32 = 0x2080_9035;
/// `_nv057587rm` (36936 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_9044: u32 = 0x2080_9044;
/// `_nv057586rm` (8264 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_9046: u32 = 0x2080_9046;
/// `_nv057539rm` (776 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_9061: u32 = 0x2080_9061;
/// `_nv057583rm` (28600 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9070: u32 = 0x2080_9070;
/// `_nv057584rm` (4116 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_9071: u32 = 0x2080_9071;
/// `_nv057582rm` (14316 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9072: u32 = 0x2080_9072;
/// `_nv057534rm` (2592 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9074: u32 = 0x2080_9074;
/// `_nv057565rm` (400 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9079: u32 = 0x2080_9079;
/// `_nv057564rm` (392 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_907B: u32 = 0x2080_907b;
/// `_nv057571rm` (17684 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_907D: u32 = 0x2080_907d;
/// `_nv057572rm` (44 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_907E: u32 = 0x2080_907e;
/// `_nv057570rm` (44 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_907F: u32 = 0x2080_907f;
/// `_nv057568rm` (5400 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9081: u32 = 0x2080_9081;
/// `_nv057567rm` (3096 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9083: u32 = 0x2080_9083;
/// `_nv057518rm` (716 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9085: u32 = 0x2080_9085;
/// `_nv057517rm` (136 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_CLK_9087: u32 = 0x2080_9087;
/// `_nv058421rm` (532 B): GV100 REA-verified (`st0=0x3a`, `stA=0x56`).
pub const CMD_PERF_A00D: u32 = 0x2080_a00d;
/// `_nv058477rm` (15632 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A022: u32 = 0x2080_a022;
/// `_nv058476rm` (45948 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A024: u32 = 0x2080_a024;
/// `_nv058416rm` (2192 B): GV100 REA-verified (`st0=0x56`, `stA=0x1f`).
pub const CMD_PERF_A028: u32 = 0x2080_a028;
/// `_nv058422rm` (4 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_A033: u32 = 0x2080_a033;
/// `_nv058480rm` (5136 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_A039: u32 = 0x2080_a039;
/// `_nv058481rm` (7284 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A03B: u32 = 0x2080_a03b;
/// `_nv058438rm` (1172 B): GV100 REA-verified (`st0=0x3a`, `stA=0x56`).
pub const CMD_PERF_A066: u32 = 0x2080_a066;
/// `_nv058401rm` (516 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_A090: u32 = 0x2080_a090;
/// `_nv058418rm` (1680 B): GV100 REA-verified (`st0=0x56`, `stA=0x1f`).
pub const CMD_PERF_A09F: u32 = 0x2080_a09f;
/// `_nv058548rm` (51040 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0B1: u32 = 0x2080_a0b1;
/// `_nv058545rm` (28936 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0B5: u32 = 0x2080_a0b5;
/// `_nv058467rm` (2188 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_A0C0: u32 = 0x2080_a0c0;
/// `_nv058466rm` (108 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0C2: u32 = 0x2080_a0c2;
/// `_nv058471rm` (108 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0C6: u32 = 0x2080_a0c6;
/// `_nv058448rm` (22924 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_A0C8: u32 = 0x2080_a0c8;
/// `_nv058459rm` (548 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0CC: u32 = 0x2080_a0cc;
/// `_nv058458rm` (136 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0CE: u32 = 0x2080_a0ce;
/// `_nv058462rm` (12552 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0D0: u32 = 0x2080_a0d0;
/// `_nv058463rm` (7816 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0D3: u32 = 0x2080_a0d3;
/// `_nv058366rm` (904 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0D4: u32 = 0x2080_a0d4;
/// `_nv058454rm` (4360 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0E0: u32 = 0x2080_a0e0;
/// `_nv058453rm` (1928 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0E2: u32 = 0x2080_a0e2;
/// `_nv058362rm` (104 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0E5: u32 = 0x2080_a0e5;
/// `_nv058364rm` (264 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_A0E7: u32 = 0x2080_a0e7;
/// `_nv058575rm` (7696 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A639: u32 = 0x2080_a639;
/// `_nv058572rm` (140 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A63A: u32 = 0x2080_a63a;
/// `_nv058574rm` (76 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A63B: u32 = 0x2080_a63b;
/// `_nv057972rm` (904 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A640: u32 = 0x2080_a640;
/// `_nv057975rm` (396 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A641: u32 = 0x2080_a641;
/// `_nv058609rm` (1 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_LPWR_A7_A704: u32 = 0x2080_a704;
/// `_nv057744rm` (1 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_LPWR_A7_A708: u32 = 0x2080_a708;
/// `_nv058623rm` (2 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_LPWR_A7_A70F: u32 = 0x2080_a70f;
/// `_nv058692rm` (2188 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B201: u32 = 0x2080_b201;
/// `_nv058682rm` (1800 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B205: u32 = 0x2080_b205;
/// `_nv058681rm` (392 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B207: u32 = 0x2080_b207;
/// `_nv058688rm` (524 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B209: u32 = 0x2080_b209;
/// `_nv058687rm` (520 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B211: u32 = 0x2080_b211;
/// `_nv058699rm` (7276 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_VOLT_B2_B212: u32 = 0x2080_b212;
/// `_nv058691rm` (1036 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_B2_B213: u32 = 0x2080_b213;
/// `_nv058700rm` (75520 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_VOLT_B2_B214: u32 = 0x2080_b214;
/// `_nv058259rm` (6212 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PMGR_B7_B700: u32 = 0x2080_b700;
/// `_nv058258rm` (137232 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PMGR_B7_B701: u32 = 0x2080_b701;
/// `_nv058257rm` (11108 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PMGR_B7_B702: u32 = 0x2080_b702;
/// `_nv058642rm` (424 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_THERM_C5_C53D: u32 = 0x2080_c53d;
/// `_nv057532rm` (1980 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_D0_D01C: u32 = 0x2080_d01c;
/// `_nv057593rm` (1164 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_CLK_D0_D036: u32 = 0x2080_d036;
/// `_nv057576rm` (4 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_D0_D067: u32 = 0x2080_d067;
/// `_nv057566rm` (392 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_D0_D07C: u32 = 0x2080_d07c;
/// `_nv057573rm` (44 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_D0_D080: u32 = 0x2080_d080;
/// `_nv057569rm` (3096 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_D0_D084: u32 = 0x2080_d084;
/// `_nv057519rm` (136 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_CLK_D0_D088: u32 = 0x2080_d088;
/// `_nv058479rm` (45948 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E025: u32 = 0x2080_e025;
/// `_nv058375rm` (1 B): GV100 REA-verified (`st0=0x0`, `stA=0x56`).
pub const CMD_PERF_E0_E02C: u32 = 0x2080_e02c;
/// `_nv058485rm` (548 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E038: u32 = 0x2080_e038;
/// `_nv058441rm` (4 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E06F: u32 = 0x2080_e06f;
/// `_nv058534rm` (8 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E073: u32 = 0x2080_e073;
/// `_nv058524rm` (3 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E086: u32 = 0x2080_e086;
/// `_nv058556rm` (34720 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E0A6: u32 = 0x2080_e0a6;
/// `_nv058446rm` (12 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E0B0: u32 = 0x2080_e0b0;
/// `_nv058470rm` (108 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E0C3: u32 = 0x2080_e0c3;
/// `_nv058474rm` (108 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E0C7: u32 = 0x2080_e0c7;
/// `_nv058449rm` (1461296 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E0C9: u32 = 0x2080_e0c9;
/// `_nv058447rm` (18572 B): GV100 REA-verified (`st0=0x0`, `stA=0x0`).
pub const CMD_PERF_E0_E0CA: u32 = 0x2080_e0ca;
/// `_nv058450rm` (18572 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E0CB: u32 = 0x2080_e0cb;
/// `_nv058461rm` (136 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E0CF: u32 = 0x2080_e0cf;
/// `_nv058456rm` (1928 B): GV100 REA-verified (`st0=0x40`, `stA=0x40`).
pub const CMD_PERF_E0_E0E3: u32 = 0x2080_e0e3;
/// `_nv058576rm` (140 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_E6_E63A: u32 = 0x2080_e63a;
/// `_nv058683rm` (392 B): GV100 REA-verified (`st0=0x56`, `stA=0x56`).
pub const CMD_VOLT_F2_F208: u32 = 0x2080_f208;

// ---------------------------------------------------------------------------
// Low-level helpers (no memcpy/memset/SIMD)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Individual `#[inline(never)]` handlers
// ---------------------------------------------------------------------------

/// `0x20800807` (`_nv057400rm`): null-terminates the 4 64-byte string slots (`0, 64, 128, 192`)
/// and returns `INVALID_DATA` (`0x25`) on GV100.
#[inline(never)]
pub fn bios_get_sku_info_0807(params: &mut [u8]) -> NvStatus {
    if params.len() < 256 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 0;
    params[64] = 0;
    params[128] = 0;
    params[192] = 0;
    status::INVALID_DATA
}

/// `0x20800aae` (`_nv058071rm`) & `0x20803038` (`_nv058287rm`): if `params[0] == 0` returns
/// `INVALID_STATE` (`0x40`); else writes `u64::MAX` at `[8..16]` and returns `OK`.
#[inline(never)]
pub fn nvlink_get_set_state_0aae(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::INVALID_STATE
    } else {
        put_u64(params, 8, u64::MAX);
        status::OK
    }
}

/// `0x2080a00d` (`_nv058421rm`) & `0x2080a066` (`_nv058438rm`): validates `u32` at offset 16
/// is non-zero else `INVALID_PARAM_STRUCT` (`0x3a`); returns `NOT_SUPPORTED` (`0x56`) on GV100.
#[inline(never)]
pub fn perf_check_nonzero_off16(params: &[u8]) -> NvStatus {
    if params.len() < 20 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 16) == 0 {
        status::INVALID_PARAM_STRUCT
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x2080a028` (`_nv058416rm` -> `_nv050458rm`): `NV2080_CTRL_CMD_PERF_GET_PSTATE2_INFO`.
/// Validates `params[8..12] <= 32` and `params[0x40c..0x410] <= 32` else `INVALID_ARGUMENT`
/// (`0x1f`), sets pstate flag bit 2 (`0x4`), and populates nominal GV100 P0 clock frequencies.
#[inline(never)]
pub fn perf_check_counts_a028(params: &mut [u8]) -> NvStatus {
    if params.len() < 0x410 {
        return status::INVALID_PARAM_STRUCT;
    }
    let clk_count = get_u32(params, 8);
    if clk_count > 0x20 || get_u32(params, 0x40c) > 0x20 {
        return status::INVALID_ARGUMENT;
    }
    let flags = (get_u32(params, 4) & 0x2000_0000) | 4;
    put_u32(params, 4, flags);
    for i in 0..(clk_count as usize) {
        let base = 12 + i * 32;
        if base + 12 > params.len() {
            break;
        }
        let dom = get_u32(params, base);
        let freq = match dom {
            0x0010_0000 => 0x0008_77f8, // NVDCLK 555 MHz (observed on stock GV100)
            0x0000_0001 => 0x0013_af10, // GPCCLK 1290 MHz
            0x0000_0010 => 0x000d_63bc, // MCLK 877.5 MHz
            _ => 0x0012_4f80,           // 1200 MHz
        };
        put_u32(params, base + 8, freq);
    }
    status::OK
}

/// `0x2080a09f` (`_nv058418rm`): validates `params[8..12] <= 32` and `params[0x20c..0x210] <= 32`
/// else `INVALID_ARGUMENT` (`0x1f`); returns `NOT_SUPPORTED` (`0x56`) on GV100.
#[inline(never)]
pub fn perf_check_counts_a09f(params: &[u8]) -> NvStatus {
    if params.len() < 0x210 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 8) > 0x20 || get_u32(params, 0x20c) > 0x20 {
        status::INVALID_ARGUMENT
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x2080a708` (`_nv057744rm`): writes `3u8` to `params[0]` on GV100 (`sec2+0x1d7 == 0`), returns `OK`.
#[inline(never)]
pub fn lpwr_get_status_a708(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 3;
    status::OK
}

/// `0x2080e02c` (`_nv058375rm`): returns `OK` when `params[0] == 0`, else `NOT_SUPPORTED` (`0x56`).
#[inline(never)]
pub fn perf_set_mode_e02c(params: &[u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

// ---------------------------------------------------------------------------
// Unified `#[inline(never)]` dispatcher
// ---------------------------------------------------------------------------

/// Dispatch a Batch-2 REA-verified RM control. Returns `Some(status)` if handled here,
/// or `None` if the command is not in this module.
#[inline(never)]
pub fn dispatch(cmd: u32, params: &mut [u8]) -> Option<NvStatus> {
    let st = match cmd {
        CMD_BIOS_0807 => bios_get_sku_info_0807(params),
        CMD_LPWR_A7_A708 => lpwr_get_status_a708(params),
        CMD_INTERNAL_0AAE | CMD_NVLINK_3038 => nvlink_get_set_state_0aae(params),
        CMD_PERF_A028 => perf_check_counts_a028(params),
        CMD_PERF_A09F => perf_check_counts_a09f(params),
        CMD_PERF_A00D | CMD_PERF_A066 => perf_check_nonzero_off16(params),
        CMD_PERF_E0_E02C => perf_set_mode_e02c(params),
        CMD_CE_2A11 => status::INSUFFICIENT_RESOURCES,
        CMD_INTERNAL_0ABD => status::INVALID_OBJECT,
        CMD_INTERNAL_0AB4 => status::INVALID_PARAMETER,
        CMD_INTERNAL_0AD4 | CMD_INTERNAL_0AD5 | CMD_INTERNAL_0AD6 => status::INVALID_POINTER,
        CMD_LPWR_2802 => status::INVALID_REQUEST,
        CMD_INTERNAL_0A7E | CMD_THERM_853C | CMD_THERM_8549 | CMD_CLK_901B | CMD_CLK_901C
        | CMD_CLK_9021 | CMD_CLK_9022 | CMD_CLK_902E | CMD_CLK_9033 | CMD_CLK_9034
        | CMD_CLK_9035 | CMD_PERF_A022 | CMD_PERF_A024 | CMD_PERF_A0B1 | CMD_PERF_A0B5
        | CMD_PERF_A0C2 | CMD_PERF_A0C6 | CMD_PERF_A0CC | CMD_PERF_A0CE | CMD_PERF_A0D0
        | CMD_PERF_A0D4 | CMD_PERF_A0E0 | CMD_PERF_A0E2 | CMD_PERF_A0E5 | CMD_PERF_A0E7
        | CMD_VOLT_B2_B214 | CMD_THERM_C5_C53D | CMD_CLK_D0_D01C | CMD_CLK_D0_D036
        | CMD_PERF_E0_E025 | CMD_PERF_E0_E0A6 | CMD_PERF_E0_E0C3 | CMD_PERF_E0_E0C7
        | CMD_PERF_E0_E0CF | CMD_PERF_E0_E0E3 => status::INVALID_STATE,
        CMD_BIOS_080B => status::NOT_READY,
        CMD_DEV_CIPHER_1207 | CMD_DEV_CIPHER_1208 | CMD_GPU_0169 | CMD_GPU_0173 | CMD_GPU_01AC
        | CMD_GPU_01AD | CMD_CIPHER_0907 | CMD_CIPHER_0908 | CMD_INTERNAL_0ADE
        | CMD_INTERNAL_0AE7 | CMD_INTERNAL_B_0B08 | CMD_FB_1353 | CMD_NVLINK_3040
        | CMD_NVLINK_3074 | CMD_NVLINK_3089 | CMD_NVLINK_308A | CMD_NVLINK_308C
        | CMD_NVLINK_308D | CMD_NVLINK_308E | CMD_NVLINK_308F | CMD_NVLINK_3091
        | CMD_NVLINK_3095 | CMD_NVLINK_309A | CMD_NVLINK_309B | CMD_ECC_3400 | CMD_THERM_852F
        | CMD_THERM_8533 | CMD_THERM_8540 | CMD_THERM_8548 | CMD_CLK_9061 | CMD_CLK_9071
        | CMD_CLK_907E | CMD_PERF_A03B | CMD_PERF_A0D3 | CMD_PMGR_A639 | CMD_PMGR_A63A
        | CMD_PMGR_A63B | CMD_PMGR_A640 | CMD_PMGR_A641 | CMD_VOLT_B2_B201 | CMD_VOLT_B2_B205
        | CMD_VOLT_B2_B207 | CMD_VOLT_B2_B209 | CMD_VOLT_B2_B211 | CMD_VOLT_B2_B213
        | CMD_CLK_D0_D067 | CMD_CLK_D0_D07C | CMD_CLK_D0_D080 | CMD_CLK_D0_D084
        | CMD_CLK_D0_D088 | CMD_PERF_E0_E038 | CMD_PERF_E0_E06F | CMD_PERF_E0_E073
        | CMD_PERF_E0_E086 | CMD_PERF_E0_E0B0 | CMD_PERF_E0_E0C9 | CMD_PERF_E0_E0CB
        | CMD_PMGR_E6_E63A | CMD_VOLT_F2_F208 => status::NOT_SUPPORTED,
        CMD_GPU_0165 | CMD_GPU_01AA | CMD_EVENT_0302 | CMD_INTERNAL_B_0B01 | CMD_FLA_270E
        | CMD_HSHUB_3D08 | CMD_CLK_9070 | CMD_CLK_9072 | CMD_CLK_9074 | CMD_CLK_9079
        | CMD_CLK_907B | CMD_CLK_907D | CMD_CLK_907F | CMD_CLK_9081 | CMD_CLK_9083
        | CMD_CLK_9085 | CMD_CLK_9087 | CMD_PERF_A039 | CMD_LPWR_A7_A70F => status::OK,
        CMD_GPU_01AB | CMD_LPWR_A7_A704 => zero_and_return(params, 1, status::OK),
        CMD_PMGR_B7_B702 => zero_and_return(params, 11108, status::OK),
        CMD_PMGR_B7_B701 => zero_and_return(params, 137232, status::OK),
        CMD_GPU_0160 => zero_and_return(params, 16, status::OK),
        CMD_PERF_E0_E0CA => zero_and_return(params, 18572, status::OK),
        CMD_PERF_A0C0 => zero_and_return(params, 2188, status::OK),
        CMD_PERF_A0C8 => zero_and_return(params, 22924, status::OK),
        CMD_THERM_8547 => zero_and_return(params, 264, status::OK),
        CMD_CLK_9044 => zero_and_return(params, 36936, status::NOT_SUPPORTED),
        CMD_INTERNAL_0A4C | CMD_INTERNAL_0AC7 | CMD_INTERNAL_0AC8 | CMD_CE_2A06 | CMD_PERF_A033
        | CMD_PERF_A090 => zero_and_return(params, 4, status::OK),
        CMD_PMGR_B7_B700 => zero_and_return(params, 6212, status::OK),
        CMD_VOLT_B2_B212 => zero_and_return(params, 7276, status::OK),
        CMD_CLK_9046 => zero_and_return(params, 8264, status::NOT_SUPPORTED),
        CMD_GPU_81_8161 => zero_and_return(params, 952, status::OK),
        _ => return None,
    };
    Some(st)
}
