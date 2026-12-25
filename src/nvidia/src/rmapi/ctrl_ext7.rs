//! Additional REA-derived RM control handlers (Batch 7: remaining Device `0x0080xxxx`, Subdevice `0x2080xxxx`, and Root `0x0000xxxx`) matching NVIDIA 580.178.04 (`nv-kernel.o_binary`) on GV100.
//!
//! Every handler here was decompiled from `nv-kernel.o_binary` via Ghidra REA and
//! cross-checked against the GV100 `OBJGPU` in Unicorn. All handlers and [`dispatch`]
//! are `#[inline(never)]` so kernel stack usage stays <= 1,024 bytes, and buffer clears
//! use `core::hint::black_box` so LLVM emits zero `memset`/`memcpy` calls.
use crate::le::idx::{put_u16, put_u32, u32 as get_u32, u64 as get_u64};
use crate::rmapi::ctrl_common::{fill_slice, zero_and_return, zero_slice};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `_nv019695rm` (108 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0102: u32 = 0x0000_0102;
/// `_nv019692rm` (152 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0104: u32 = 0x0000_0104;
/// `_nv019690rm` (864 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0106: u32 = 0x0000_0106;
/// `_nv019714rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0107: u32 = 0x0000_0107;
/// `_nv019693rm` (132 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0108: u32 = 0x0000_0108;
/// `_nv019702rm` (40 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0109: u32 = 0x0000_0109;
/// `_nv019722rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_0110: u32 = 0x0000_0110;
/// `_nv019709rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0111: u32 = 0x0000_0111;
/// `_nv019704rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_011A: u32 = 0x0000_011a;
/// `_nv019703rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_011B: u32 = 0x0000_011b;
/// `_nv019696rm` (20 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_011F: u32 = 0x0000_011f;
/// `_nv019688rm` (520 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0121: u32 = 0x0000_0121;
/// `_nv019717rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0122: u32 = 0x0000_0122;
/// `_nv019715rm` (136 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0123: u32 = 0x0000_0123;
/// `_nv019701rm` (2048 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0124: u32 = 0x0000_0124;
/// `_nv019718rm` (28 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_012A: u32 = 0x0000_012a;
/// `_nv019706rm` (8348 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_012B: u32 = 0x0000_012b;
/// `_nv019708rm` (148 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_012C: u32 = 0x0000_012c;
/// `_nv019716rm` (1164 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_012D: u32 = 0x0000_012d;
/// `_nv019697rm` (148 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_012E: u32 = 0x0000_012e;
/// `_nv019719rm` (514 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_012F: u32 = 0x0000_012f;
/// `_nv019689rm` (40 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_0130: u32 = 0x0000_0130;
/// `_nv019720rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0132: u32 = 0x0000_0132;
/// `_nv019713rm` (1288 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_0133: u32 = 0x0000_0133;
/// `_nv019700rm` (65 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0134: u32 = 0x0000_0134;
/// `_nv019711rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0135: u32 = 0x0000_0135;
/// `_nv019736rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0137: u32 = 0x0000_0137;
/// `_nv019737rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0138: u32 = 0x0000_0138;
/// `_nv019712rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0139: u32 = 0x0000_0139;
/// `_nv019721rm` (876 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_013B: u32 = 0x0000_013b;
/// `_nv019732rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_013C: u32 = 0x0000_013c;
/// `_nv019694rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_013D: u32 = 0x0000_013d;
/// `_nv019731rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_013F: u32 = 0x0000_013f;
/// `_nv019725rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_0140: u32 = 0x0000_0140;
/// `_nv019723rm` (136 B): GV100 REA-verified [T1_UNICORN] (`st0=0x3f`).
pub const CMD_ROOT_0141: u32 = 0x0000_0141;
/// `_nv019726rm` (28 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0142: u32 = 0x0000_0142;
/// `_nv019724rm` (1164 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0143: u32 = 0x0000_0143;
/// `_nv019728rm` (514 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0144: u32 = 0x0000_0144;
/// `_nv019730rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0145: u32 = 0x0000_0145;
/// `_nv019729rm` (148 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0146: u32 = 0x0000_0146;
/// `_nv019727rm` (148 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0147: u32 = 0x0000_0147;
/// `_nv019627rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0203: u32 = 0x0000_0203;
/// `_nv019624rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0204: u32 = 0x0000_0204;
/// `_nv019651rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x57`).
pub const CMD_ROOT_0206: u32 = 0x0000_0206;
/// `_nv019641rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0210: u32 = 0x0000_0210;
/// `_nv019635rm` (56 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0211: u32 = 0x0000_0211;
/// `_nv019644rm` (56 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0212: u32 = 0x0000_0212;
/// `_nv019650rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0213: u32 = 0x0000_0213;
/// `_nv019629rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0217: u32 = 0x0000_0217;
/// `_nv019636rm` (144 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0218: u32 = 0x0000_0218;
/// `_nv019642rm` (1152 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0219: u32 = 0x0000_0219;
/// `_nv019616rm` (52 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_021A: u32 = 0x0000_021a;
/// `_nv019628rm` (13324 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_021C: u32 = 0x0000_021c;
/// `_nv019640rm` (13328 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_021D: u32 = 0x0000_021d;
/// `_nv019643rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0230: u32 = 0x0000_0230;
/// `_nv019637rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0240: u32 = 0x0000_0240;
/// `_nv019646rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0250: u32 = 0x0000_0250;
/// `_nv019634rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0273: u32 = 0x0000_0273;
/// `_nv019639rm` (272 B): GV100 REA-verified [T1_UNICORN] (`st0=0x57`).
pub const CMD_ROOT_0274: u32 = 0x0000_0274;
/// `_nv019638rm` (268 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0275: u32 = 0x0000_0275;
/// `_nv019610rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0276: u32 = 0x0000_0276;
/// `_nv019649rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0277: u32 = 0x0000_0277;
/// `_nv019645rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0278: u32 = 0x0000_0278;
/// `_nv019621rm` (32 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0281: u32 = 0x0000_0281;
/// `_nv019658rm` (396 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0282: u32 = 0x0000_0282;
/// `_nv019656rm` (48 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0283: u32 = 0x0000_0283;
/// `_nv019681rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`).
pub const CMD_ROOT_0285: u32 = 0x0000_0285;
/// `_nv019648rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0286: u32 = 0x0000_0286;
/// `_nv019631rm` (2 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0287: u32 = 0x0000_0287;
/// `_nv019652rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0290: u32 = 0x0000_0290;
/// `_nv019653rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0301: u32 = 0x0000_0301;
/// `_nv019654rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0302: u32 = 0x0000_0302;
/// `_nv019603rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0488: u32 = 0x0000_0488;
/// `_nv019602rm` (3224 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0489: u32 = 0x0000_0489;
/// `_nv019609rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0501: u32 = 0x0000_0501;
/// `_nv019607rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0502: u32 = 0x0000_0502;
/// `_nv019659rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0601: u32 = 0x0000_0601;
/// `_nv019660rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0602: u32 = 0x0000_0602;
/// `_nv019665rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0603: u32 = 0x0000_0603;
/// `_nv019662rm` (15404 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0604: u32 = 0x0000_0604;
/// `_nv019661rm` (28 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0605: u32 = 0x0000_0605;
/// `_nv019663rm` (4016 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0606: u32 = 0x0000_0606;
/// `_nv019664rm` (2436 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`).
pub const CMD_ROOT_0607: u32 = 0x0000_0607;
/// `_nv019683rm` (104 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0901: u32 = 0x0000_0901;
/// `_nv019605rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0902: u32 = 0x0000_0902;
/// `_nv019687rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_ROOT_0A01: u32 = 0x0000_0a01;
/// `_nv019684rm` (140 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0A02: u32 = 0x0000_0a02;
/// `_nv019685rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0A03: u32 = 0x0000_0a03;
/// `_nv019615rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0B01: u32 = 0x0000_0b01;
/// `_nv019614rm` (48 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0B03: u32 = 0x0000_0b03;
/// `_nv019612rm` (16012 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0B04: u32 = 0x0000_0b04;
/// `_nv019611rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x1f`).
pub const CMD_ROOT_0B05: u32 = 0x0000_0b05;
/// `_nv019733rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0C02: u32 = 0x0000_0c02;
/// `_nv019735rm` (1036 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0C03: u32 = 0x0000_0c03;
/// `_nv019734rm` (18 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0C04: u32 = 0x0000_0c04;
/// `_nv019738rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0C05: u32 = 0x0000_0c05;
/// `_nv019595rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D02: u32 = 0x0000_0d02;
/// `_nv019589rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D03: u32 = 0x0000_0d03;
/// `_nv019593rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D05: u32 = 0x0000_0d05;
/// `_nv019599rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D06: u32 = 0x0000_0d06;
/// `_nv019667rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D07: u32 = 0x0000_0d07;
/// `_nv019601rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_0D08: u32 = 0x0000_0d08;
/// `_nv019675rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D02: u32 = 0x0000_3d02;
/// `_nv019671rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D05: u32 = 0x0000_3d05;
/// `_nv019678rm` (20 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D06: u32 = 0x0000_3d06;
/// `_nv019676rm` (80 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D08: u32 = 0x0000_3d08;
/// `_nv019669rm` (76 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D0A: u32 = 0x0000_3d0a;
/// `_nv019673rm` (2128 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D0B: u32 = 0x0000_3d0b;
/// `_nv019680rm` (652 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_ROOT_3D0C: u32 = 0x0000_3d0c;
/// `_nv022142rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_0104: u32 = 0x0080_0104;
/// `_nv022141rm` (2 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_DEV_0105: u32 = 0x0080_0105;
/// `_nv022203rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_0201: u32 = 0x0080_0201;
/// `_nv022209rm` (80 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_0291: u32 = 0x0080_0291;
/// `_nv022206rm` (8 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_DEV_0293: u32 = 0x0080_0293;
/// `_nv022219rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_0296: u32 = 0x0080_0296;
/// `_nv022239rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1104: u32 = 0x0080_1104;
/// `_nv022175rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1304: u32 = 0x0080_1304;
/// `_nv022178rm` (80 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1306: u32 = 0x0080_1306;
/// `_nv022197rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1711: u32 = 0x0080_1711;
/// `_nv022196rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1712: u32 = 0x0080_1712;
/// `_nv022164rm` (184 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1801: u32 = 0x0080_1801;
/// `_nv022157rm` (104 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1802: u32 = 0x0080_1802;
/// `_nv022163rm` (208 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1809: u32 = 0x0080_1809;
/// `_nv022165rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_180C: u32 = 0x0080_180c;
/// `_nv022169rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_180E: u32 = 0x0080_180e;
/// `_nv022172rm` (64 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_180F: u32 = 0x0080_180f;
/// `_nv022166rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1812: u32 = 0x0080_1812;
/// `_nv022171rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_1816: u32 = 0x0080_1816;
/// `_nv022253rm` (32 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_DEV_1E02: u32 = 0x0080_1e02;
/// `_nv022180rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_DEV_200A: u32 = 0x0080_200a;
/// `_nv022244rm` (1 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_DEV_9907: u32 = 0x0080_9907;
/// `_nv057782rm` (48 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0122: u32 = 0x2080_0122;
/// `_nv057796rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0125: u32 = 0x2080_0125;
/// `_nv057904rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0155: u32 = 0x2080_0155;
/// `_nv057836rm` (1204 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_SUBDEV_015A: u32 = 0x2080_015a;
/// `_nv057907rm` (392 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0174: u32 = 0x2080_0174;
/// `_nv057834rm` (1864 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0175: u32 = 0x2080_0175;
/// `_nv057888rm` (32 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0177: u32 = 0x2080_0177;
/// `_nv058665rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0198: u32 = 0x2080_0198;
/// `_nv057860rm` (1832 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_01A6: u32 = 0x2080_01a6;
/// `_nv057859rm` (0 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_01A9: u32 = 0x2080_01a9;
/// `_nv057793rm` (1 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_01AE: u32 = 0x2080_01ae;
/// `_nv057808rm` (4 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_01E6: u32 = 0x2080_01e6;
/// `_nv057894rm` (32 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_01E8: u32 = 0x2080_01e8;
/// `_nv057893rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_01E9: u32 = 0x2080_01e9;
/// `_nv057625rm` (20 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_0301: u32 = 0x2080_0301;
/// `_nv057624rm` (4 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_0303: u32 = 0x2080_0303;
/// `_nv057629rm` (8 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x57`).
pub const CMD_SUBDEV_0304: u32 = 0x2080_0304;
/// `_nv057622rm` (48 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x57`).
pub const CMD_SUBDEV_0305: u32 = 0x2080_0305;
/// `_nv057627rm` (8 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x57`).
pub const CMD_SUBDEV_0306: u32 = 0x2080_0306;
/// `_nv057630rm` (4 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_0308: u32 = 0x2080_0308;
/// `_nv057633rm` (20 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0309: u32 = 0x2080_0309;
/// `_nv057620rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_030A: u32 = 0x2080_030a;
/// `_nv058662rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
/// TIMER_SCHEDULE is refused: stock divergence SD-72.
pub const CMD_SUBDEV_0401: u32 = 0x2080_0401;
/// `_nv058661rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0403: u32 = 0x2080_0403;
/// `_nv058660rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0404: u32 = 0x2080_0404;
/// `_nv058663rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0407: u32 = 0x2080_0407;
/// `_nv057399rm` (1064 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_0803: u32 = 0x2080_0803;
/// `_nv057397rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0806: u32 = 0x2080_0806;
/// `_nv057398rm` (1308 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_080E: u32 = 0x2080_080e;
/// `_nv058162rm` (1056 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0A28: u32 = 0x2080_0a28;
/// `_nv057953rm` (256 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_0A3E: u32 = 0x2080_0a3e;
/// `_nv057687rm` (1 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_0A69: u32 = 0x2080_0a69;
/// `_nv058624rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1102: u32 = 0x2080_1102;
/// `_nv057760rm` (8 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_1108: u32 = 0x2080_1108;
/// `_nv057702rm` (536 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_110B: u32 = 0x2080_110b;
/// `_nv057706rm` (112 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_110C: u32 = 0x2080_110c;
/// `_nv057712rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_110D: u32 = 0x2080_110d;
/// `_nv057723rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1111: u32 = 0x2080_1111;
/// `_nv057691rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1113: u32 = 0x2080_1113;
/// `_nv057721rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1115: u32 = 0x2080_1115;
/// `_nv057703rm` (1 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x51`).
pub const CMD_SUBDEV_1117: u32 = 0x2080_1117;
/// `_nv057704rm` (516 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_1119: u32 = 0x2080_1119;
/// `_nv057717rm` (20 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1120: u32 = 0x2080_1120;
/// `_nv058161rm` (5136 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1219: u32 = 0x2080_1219;
/// `_nv058157rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1238: u32 = 0x2080_1238;
/// `_nv057653rm` (24 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_130C: u32 = 0x2080_130c;
/// `_nv057649rm` (4024 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_130E: u32 = 0x2080_130e;
/// `_nv057652rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1310: u32 = 0x2080_1310;
/// `_nv057682rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1313: u32 = 0x2080_1313;
/// `_nv057648rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1337: u32 = 0x2080_1337;
/// `_nv057656rm` (56 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_133D: u32 = 0x2080_133d;
/// `_nv057685rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_133E: u32 = 0x2080_133e;
/// `_nv057684rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_133F: u32 = 0x2080_133f;
/// `_nv057686rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1340: u32 = 0x2080_1340;
/// `_nv057672rm` (56 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_1342: u32 = 0x2080_1342;
/// `_nv057689rm` (1 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1350: u32 = 0x2080_1350;
/// `_nv057680rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`).
pub const CMD_SUBDEV_1354: u32 = 0x2080_1354;
/// `_nv058243rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1355: u32 = 0x2080_1355;
/// `_nv057654rm` (200 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1360: u32 = 0x2080_1360;
/// `_nv058222rm` (516 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_170E: u32 = 0x2080_170e;
/// `_nv057411rm` (4 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_1814: u32 = 0x2080_1814;
/// `_nv057415rm` (9 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_1822: u32 = 0x2080_1822;
/// `_nv057442rm` (12 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_1829: u32 = 0x2080_1829;
/// `_nv057417rm` (168 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_182D: u32 = 0x2080_182d;
/// `_nv058260rm` (8 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_2401: u32 = 0x2080_2401;
/// `_nv058261rm` (16 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x2`).
pub const CMD_SUBDEV_2402: u32 = 0x2080_2402;
/// `_nv058263rm` (1208 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_240C: u32 = 0x2080_240c;
/// `_nv057606rm` (16 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_2502: u32 = 0x2080_2502;
/// `_nv058695rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_2606: u32 = 0x2080_2606;
/// `_nv058696rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_2607: u32 = 0x2080_2607;
/// `_nv057747rm` (20 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_270D: u32 = 0x2080_270d;
/// `_nv057501rm` (152 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x1a`).
pub const CMD_SUBDEV_2A05: u32 = 0x2080_2a05;
/// `_nv057499rm` (156 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x1a`).
pub const CMD_SUBDEV_2A0D: u32 = 0x2080_2a0d;
/// `_nv057615rm` (40 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_3401: u32 = 0x2080_3401;
/// `_nv057730rm` (16 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_3502: u32 = 0x2080_3502;
/// `_nv058352rm` (1 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_3D07: u32 = 0x2080_3d07;
/// `_nv057546rm` (20 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_900B: u32 = 0x2080_900b;
/// `_nv057545rm` (40 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_900F: u32 = 0x2080_900f;
/// `_nv057577rm` (12 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_9011: u32 = 0x2080_9011;
/// `_nv057526rm` (2052 B): not supported here. GV100 answers it in `gv100_clock_steps`.
pub const CMD_SUBDEV_901A: u32 = 0x2080_901a;
/// `_nv057521rm` (804 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_902A: u32 = 0x2080_902a;
/// `_nv057522rm` (6160 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_902B: u32 = 0x2080_902b;
/// `_nv057520rm` (4116 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_902C: u32 = 0x2080_902c;
/// `_nv057527rm` (28 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_9032: u32 = 0x2080_9032;
/// `_nv057543rm` (4808 B): 0x40 without a log buffer [T4_GV100_GW]. Maxwell and GP102 to GP108
/// answer from [`super::clock_log::ClockLog`] before this table is asked.
pub const CMD_SUBDEV_9040: u32 = 0x2080_9040;
/// `_nv057528rm` (520 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_9067: u32 = 0x2080_9067;
/// `_nv058392rm` (8 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_A015: u32 = 0x2080_a015;
/// `_nv058381rm` (516 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_A091: u32 = 0x2080_a091;
/// `_nv058426rm` (36 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_A098: u32 = 0x2080_a098;
/// `_nv058486rm` (80 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_A099: u32 = 0x2080_a099;
/// `_nv058359rm` (11460 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_A0AC: u32 = 0x2080_a0ac;
/// `_nv058355rm` (1072 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_A0AD: u32 = 0x2080_a0ad;
/// `_nv058377rm` (3 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_A0B9: u32 = 0x2080_a0b9;
/// `_nv058465rm` (39576 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_A0D2: u32 = 0x2080_a0d2;
/// `_nv057769rm` (132 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_A304: u32 = 0x2080_a304;
/// `_nv057770rm` (20 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x1f`).
pub const CMD_SUBDEV_A305: u32 = 0x2080_a305;
/// `_nv057771rm` (20 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x1f`).
pub const CMD_SUBDEV_A306: u32 = 0x2080_a306;
/// `_nv058559rm` (108 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_A625: u32 = 0x2080_a625;
/// `_nv058558rm` (12 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_A626: u32 = 0x2080_a626;
/// `_nv057974rm` (972 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x56`).
pub const CMD_SUBDEV_A642: u32 = 0x2080_a642;
/// `_nv057523rm` (4116 B): GV100 REA-verified [T5_GV100_REA] (`st0=0x56`).
pub const CMD_SUBDEV_D02D: u32 = 0x2080_d02d;
/// `_nv058487rm` (1080 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x0`).
pub const CMD_SUBDEV_E09A: u32 = 0x2080_e09a;
/// `_nv058560rm` (12 B): GV100 REA-verified [T4_GV100_GW] (`st0=0x40`).
pub const CMD_SUBDEV_E627: u32 = 0x2080_e627;

#[inline(never)]
fn fill_and_return(params: &mut [u8], len: usize, val: u8, ret: NvStatus) -> NvStatus {
    if params.len() < len {
        return status::INVALID_PARAM_STRUCT;
    }
    fill_slice(&mut params[..len], val);
    ret
}

/// `0x00000102` (`_nv019695rm`): zeroes `params[0..93]`, `params[96..101]`, `params[104..108]`, `OK`.
#[inline(never)]
fn root_0102(params: &mut [u8]) -> NvStatus {
    if params.len() < 108 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[0..93]);
    zero_slice(&mut params[96..101]);
    zero_slice(&mut params[104..108]);
    status::OK
}

/// `0x00000104` (`_nv019692rm`): writes 4x `0xffffffff`, `"Unknown\0"` at 20/52/84/116, zeroes `u32@148`.
#[inline(never)]
fn root_0104(params: &mut [u8]) -> NvStatus {
    if params.len() < 152 {
        return status::INVALID_PARAM_STRUCT;
    }
    fill_slice(&mut params[0..16], 0xff);
    zero_slice(&mut params[16..20]);
    let unk = b"Unknown\0";
    for base in [20usize, 52, 84, 116] {
        for (i, &c) in unk.iter().enumerate() {
            params[base + i] = core::hint::black_box(c);
        }
    }
    zero_slice(&mut params[148..152]);
    status::OK
}

/// `0x00000108` (`_nv019693rm`): returns the 17-entry 580.178.04 system class list, zeroes tail.
#[inline(never)]
fn root_0108(params: &mut [u8]) -> NvStatus {
    if params.len() < 132 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[..132]);
    let classes: [u32; 18] = [
        0x0011, 0x900e, 0x000f, 0x00f1, 0x0020, 0x90cd, 0x503b, 0x0060, 0x0080, 0x30f1, 0x90ce,
        0x00e0, 0x00f9, 0x00fb, 0x00fd, 0xc639, 0xc640, 0xcb33,
    ];
    for (i, &cls) in classes.iter().enumerate() {
        put_u32(params, i * 4, cls);
    }
    status::OK
}

/// `0x00000110` (`_nv019722rm`): `u32@0 == 0` -> `INVALID_REQUEST`, `1` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0110(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::INVALID_REQUEST,
        1 => status::OK,
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x0000011a` (`_nv019704rm`): zeroes `u32@16`, returns `INVALID_ARGUMENT`.
#[inline(never)]
fn root_011a(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 16, 0);
    status::INVALID_ARGUMENT
}

/// `0x0000011b` (`_nv019703rm`): validates `ptr = u64@8 != 0` (`INVALID_ARGUMENT`),
/// `size = u32@16 >= 4000` (`BUFFER_TOO_SMALL = 0x2`), zeroes `u32@16` on error.
#[inline(never)]
fn root_011b(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let ptr = get_u64(params, 8);
    let sz = get_u32(params, 16);
    put_u32(params, 16, 0);
    if ptr == 0 {
        return status::INVALID_ARGUMENT;
    }
    if sz < 4000 {
        return NvStatus(0x2);
    }
    status::INVALID_ARGUMENT
}

/// `0x00000124` (`_nv019701rm`): fills `u32` at every 16-byte stride (128 entries) with `0xffffffff`.
#[inline(never)]
fn root_0124(params: &mut [u8]) -> NvStatus {
    if params.len() < 2048 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mut off = 0usize;
    while off < 2048 {
        put_u32(params, off, 0xffff_ffff);
        off += 16;
    }
    status::OK
}

/// `0x00000137` (`_nv019736rm`): writes version tuple `(1, 0x12, 1, 0x1a)` as `u16`s, zeroes `8..16`.
#[inline(never)]
fn root_0137(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u16(params, 0, 1);
    put_u16(params, 2, 0x12);
    put_u16(params, 4, 1);
    put_u16(params, 6, 0x1a);
    zero_slice(&mut params[8..16]);
    status::OK
}

/// `0x0000013d` (`_nv019694rm`): zeroes `params[0..4]` and `params[8..16]`, returns `OK`.
#[inline(never)]
fn root_013d(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[0..4]);
    zero_slice(&mut params[8..16]);
    status::OK
}

/// `0x0000013f` (`_nv019731rm`): `u32@0 == 0` -> `u32@4 = 1` (`DAT_05fd83d0`), `OK`;
/// `1` -> `OK`; else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_013f(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => {
            put_u32(params, 4, 1);
            status::OK
        }
        1 => status::OK,
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x00000204` (`_nv019624rm`): writes `u32@0 = 1` (single GPU count), returns `OK`.
#[inline(never)]
fn root_0204(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 1);
    status::OK
}

/// `0x00000210` (`_nv019641rm`): writes `u32@0 = 1`; if `u64@8 == 0` sets `u32@4 = 0; OK`, else
/// `u32@4 > 0` -> `INVALID_ARGUMENT`, else `OK`.
#[inline(never)]
fn root_0210(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 1);
    if get_u64(params, 8) == 0 {
        put_u32(params, 4, 0);
        status::OK
    } else if get_u32(params, 4) > 0 {
        status::INVALID_ARGUMENT
    } else {
        status::OK
    }
}

/// `0x00000213` (`_nv019650rm`): `u32@0 == 0` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0213(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000217` (`_nv019629rm`): if `u64@8 == 0` sets `u32@0 = 0; OK`, else `u32@0 > 0` -> `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0217(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u64(params, 8) == 0 {
        put_u32(params, 0, 0);
        status::OK
    } else if get_u32(params, 0) > 0 {
        status::INVALID_ARGUMENT
    } else {
        status::OK
    }
}

/// `0x0000021c` (`_nv019628rm`): zeroes `params[4..13324]`, returns `OK`.
#[inline(never)]
fn root_021c(params: &mut [u8]) -> NvStatus {
    if params.len() < 13324 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[4..13324]);
    status::OK
}

/// `0x0000021d` (`_nv019640rm`): writes `u32@0 = 1`, zeroes `u32@8`, returns `OK`.
#[inline(never)]
fn root_021d(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 1);
    put_u32(params, 8, 0);
    status::OK
}

/// `0x00000489` (`_nv019602rm`): `u32@0 == 0` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0489(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00800293` (`_nv022206rm`): `u32@0 == 0` -> `u32@4 = 0x2000; OK`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn dev_0293(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        put_u32(params, 4, 0x2000);
        status::OK
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x00801104` (`_nv022239rm`): embedded pointer at `u64@8`; `ptr == 0` or `count == 0 || count > 0x3a`
/// -> `INVALID_ARGUMENT`, else `INVALID_POINTER`.
#[inline(never)]
fn dev_1104(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0);
    let ptr = get_u64(params, 8);
    if ptr == 0 || count == 0 || count > 0x3a {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_POINTER
    }
}

/// `0x0080200a` (`_nv022180rm`): `h_subdev = u32@0 == 0` -> `INSUFFICIENT_PERMISSIONS`,
/// else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn dev_200a(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::INSUFFICIENT_PERMISSIONS
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x20800125` (`_nv057796rm`): `engine = u32@0 == 0` -> `OK`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn subdev_0125(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x20800155` (`_nv057904rm`): `attr = u32@0 <= 1` -> `NOT_SUPPORTED`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_0155(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 1 {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x208001a6` (`_nv057860rm`): `u32@12 >= 0x33 || u32@0 == 0` -> `INVALID_PARAM_STRUCT`,
/// else `INVALID_OBJECT_HANDLE`.
#[inline(never)]
fn subdev_01a6(params: &mut [u8]) -> NvStatus {
    if params.len() < 1832 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 12) >= 0x33 || get_u32(params, 0) == 0 {
        status::INVALID_PARAM_STRUCT
    } else {
        status::INVALID_OBJECT_HANDLE
    }
}

/// `0x208001e8` (`_nv057894rm`): `u32@0 == 0 && u32@4 == 0` -> `0x7e` (`TEST_ONLY_CODE_NOT_ENABLED`),
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_01e8(params: &mut [u8]) -> NvStatus {
    if params.len() < 32 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 && get_u32(params, 4) == 0 {
        NvStatus(0x7e)
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20800407` (`_nv058663rm`): `params[0] == 0` -> `ILLEGAL_ACTION`, else `NO_MEMORY`.
#[inline(never)]
fn subdev_0407(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::ILLEGAL_ACTION
    } else {
        status::NO_MEMORY
    }
}

/// `0x20800803` / `0x2080080e` (`_nv057399rm` / `_nv057398rm`): `u32@4 > 0x100 || u32@0x20c > 0x100`
/// -> `INVALID_PARAMETER`, else `NOT_SUPPORTED`.
#[inline(never)]
fn subdev_0803_080e(params: &mut [u8]) -> NvStatus {
    if params.len() < 1064 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 4) > 0x100 || get_u32(params, 0x20c) > 0x100 {
        status::INVALID_PARAMETER
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20800806` (`_nv057397rm`): `u16@0 == 0xffff` -> writes `u16@32 = 0xfffb, u16@34 = 0xffff; OK`;
/// `u16@0 == 0` -> `NOT_SUPPORTED`; else `UNKNOWN_ESCAPE`.
#[inline(never)]
fn subdev_0806(params: &mut [u8]) -> NvStatus {
    if params.len() < 40 {
        return status::INVALID_PARAM_STRUCT;
    }
    let id = u16::from_le_bytes([params[0], params[1]]);
    if id == 0xffff {
        put_u16(params, 32, 0xfffb);
        put_u16(params, 34, 0xffff);
        status::OK
    } else if id == 0 {
        status::NOT_SUPPORTED
    } else {
        status::UNKNOWN_ESCAPE
    }
}

/// `0x2080110b` (`_nv057702rm`): `count = u32@0 == 0 || count > 0x40` -> `INVALID_PARAM_STRUCT`,
/// else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn subdev_110b(params: &mut [u8]) -> NvStatus {
    if params.len() < 536 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0);
    if count == 0 || count > 0x40 {
        status::INVALID_PARAM_STRUCT
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x20801113` / `0x20801120` (`_nv057691rm` / `_nv057717rm`): `u32@0 == 0 || u32@0 == 0xffffffff`
/// -> `INVALID_ARGUMENT`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn subdev_1113_1120(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let id = get_u32(params, 0);
    if id == 0 || id == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x20801313` (`_nv057682rm`): `idx = u32@0`: `0` -> `u32@8 = 1; OK`, `1` -> `u32@8 = 0; OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_1313(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => {
            put_u32(params, 8, 1);
            status::OK
        }
        1 => {
            put_u32(params, 8, 0);
            status::OK
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x20801337` (`_nv057648rm`): `u32@0 <= 1` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_1337(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 1 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20801342` (`_nv057672rm`): `u32@0 == 0` -> writes GV100 FB region flags (`[7]=1, [42]=1, [52]=5`), `OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_1342(params: &mut [u8]) -> NvStatus {
    if params.len() < 56 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        params[7] = 1;
        params[42] = 1;
        params[52] = 5;
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20802402` (`_nv058261rm`): `u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`, else `BUFFER_TOO_SMALL (0x2)`.
#[inline(never)]
fn subdev_2402(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        NvStatus(0x2)
    }
}

/// `0x20802606` / `0x20802607` (`_nv058695rm` / `_nv058696rm`): embedded pointer at `u64@8`;
/// `ptr == 0` -> `OK`, `count > 64` -> `INVALID_ARGUMENT`, else `INVALID_POINTER`.
#[inline(never)]
fn subdev_2606_2607(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0);
    let ptr = get_u64(params, 8);
    if ptr == 0 {
        status::OK
    } else if count == 0 || count > 64 {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_POINTER
    }
}

/// `0x20803502` (`_nv057730rm`): `u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`, else `NOT_SUPPORTED`.
#[inline(never)]
fn subdev_3502(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x208001e6` (`_nv057808rm`): writes `u32@0 = 0x0b`, returns `OK`.
#[inline(never)]
fn subdev_01e6(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 0x0b);
    status::OK
}

/// `0x20800303` (`_nv057624rm`): `u32@0 == 0` -> `OK`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn subdev_0303(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x20801108` without a channel table (`gpu.rs` answers it on the chips without GSP-RM):
/// writes `u32@0 = 0xffffffff, u32@4 = 0`, returns `OK`.
#[inline(never)]
fn subdev_1108(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 0xffff_ffff);
    put_u32(params, 4, 0);
    status::OK
}

/// `0x20801354` (`_nv057680rm`): writes `params[0] = 0, params[1] = 1`, zeroes `params[8..24]`, `OK`.
#[inline(never)]
fn subdev_1354(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 0;
    params[1] = 1;
    zero_slice(&mut params[8..24]);
    status::OK
}

/// `0x20801829` (`_nv057442rm`): `u32@0 <= 1` -> `u32@8 = 0; OK`, else `NOT_SUPPORTED`.
#[inline(never)]
fn subdev_1829(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 1 {
        put_u32(params, 8, 0);
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20802401` (`_nv058260rm`): `u32@0 == 0` -> `u32@4 = 2; OK`, `1` -> `0x4a`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn subdev_2401(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => {
            put_u32(params, 4, 2);
            status::OK
        }
        1 => NvStatus(0x4a),
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x2080270d` (`_nv057747rm`): `u32@0 == 0` -> `OK`, else `NOT_SUPPORTED`.
#[inline(never)]
fn subdev_270d(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x2080a0b9` (`_nv058377rm`): writes `[1, 0, 0]`, returns `INVALID_STATE`.
#[inline(never)]
fn subdev_a0b9(params: &mut [u8]) -> NvStatus {
    if params.len() < 3 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 1;
    params[1] = 0;
    params[2] = 0;
    status::INVALID_STATE
}

/// `0x00000106` (`_nv019690rm`): clears 3 firmware/OS info records (stride `0x120`, 39 B total), `OK`.
#[inline(never)]
fn root_0106(params: &mut [u8]) -> NvStatus {
    if params.len() < 864 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mut i = 0;
    while i < 3 {
        let base = i * 0x120;
        put_u32(params, base, 0);
        put_u32(params, base + 4, 0);
        params[base + 8] = 0;
        put_u32(params, base + 0x10c, 0);
        i += 1;
    }
    status::OK
}

/// `0x00000135` (`_nv019711rm`): writes client privilege mask `params[0] = 5`, returns `OK`.
#[inline(never)]
fn root_0135(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 5;
    status::OK
}

/// `0x00000141` (`_nv019723rm`): `count = u32@0 <= 16` -> zeroes `u32@4`, marks each entry
/// `u32@(8 + i*8 + 4) = 0x80000000` (not found), returns `OK`; else `INVALID_REQUEST`.
#[inline(never)]
fn root_0141(params: &mut [u8]) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0) as usize;
    if count > 16 {
        return status::INVALID_REQUEST;
    }
    put_u32(params, 4, 0);
    let mut i = 0;
    while i < count {
        put_u32(params, 8 + i * 8 + 4, 0x8000_0000);
        i += 1;
    }
    status::OK
}

/// `0x00000146` / `0x00000147` (`_nv019729rm` / `_nv019727rm` -> `_nv051117rm`):
/// `u32@4 < 4` -> zeroes 32 u32 entries at `0x14..0x94`, returns `OK`; else `NOT_SUPPORTED`.
#[inline(never)]
fn root_0146_0147(params: &mut [u8]) -> NvStatus {
    if params.len() < 148 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 4) >= 4 {
        return status::NOT_SUPPORTED;
    }
    zero_slice(&mut params[0x14..0x94]);
    status::OK
}

/// `0x00000203` (`_nv019627rm` -> `_nv031412rm`): `gpu_id = u32@0`: `0xffffffff` -> `INVALID_STATE`
/// (empty slot in 32-entry table), else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0203(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_STATE
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000278` (`_nv019645rm`): `op = u32@4`: `1` -> `NOT_SUPPORTED`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0278(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 4) == 1 {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000281` (`_nv019621rm`): `u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`, else `INVALID_DEVICE`.
#[inline(never)]
fn root_0281(params: &mut [u8]) -> NvStatus {
    if params.len() < 32 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_DEVICE
    }
}

/// `0x00000283` (`_nv019656rm` -> `_nv000782rm`): `u32@0 == 0` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0283(params: &mut [u8]) -> NvStatus {
    if params.len() < 48 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000286` (`_nv019648rm` -> `_nv031489rm`): `(params[0] & 7) < 5` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0286(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if (params[0] & 7) < 5 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000488` (`_nv019603rm`): `u32@0 <= 2` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0488(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 2 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00000501` (`_nv019609rm`): `u32@0 >= 4` -> `INVALID_ARGUMENT`, else `INVALID_STATE`.
#[inline(never)]
fn root_0501(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) >= 4 {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_STATE
    }
}

/// `0x00000a02` (`_nv019684rm` -> `_nv031314rm`): writes `u32@0x84 = 0xffffffff`;
/// `count = u32@0 == 0 || count > 32` -> `OUT_OF_RANGE`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn root_0a02(params: &mut [u8]) -> NvStatus {
    if params.len() < 140 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0x84, 0xffff_ffff);
    let count = get_u32(params, 0);
    if count == 0 || count > 32 {
        status::OUT_OF_RANGE
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x00000d06` (`_nv019599rm`): `u16@12 >= 8` -> `INVALID_ARGUMENT`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn root_0d06(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let op = u16::from_le_bytes([params[12], params[13]]);
    if op >= 8 {
        status::INVALID_ARGUMENT
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x00003d05` (`_nv019671rm`): `(params[20] & 1) != 0 || u32@0 != 1 || u32@16 == 0xffffffff`
/// -> `INVALID_PARAMETER`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn root_3d05(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    if (params[20] & 1) != 0 || get_u32(params, 0) != 1 || get_u32(params, 16) == 0xffff_ffff {
        status::INVALID_PARAMETER
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x00000603` (`_nv019665rm`): clock selector `params[8] <= 3` -> writes `u64@0` timestamp, `OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn root_0603(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[8] <= 3 {
        put_u32(params, 0, 0x000f_4242);
        put_u32(params, 4, 0);
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x00800201` (`_nv022203rm`): if `u64@8 == 0`, writes GV100 class count `u32@0 = 108` (`0x6c`), `OK`;
/// else if `u32@0 == 0 || u32@0 > 108` -> `INVALID_ARGUMENT`, else `INVALID_POINTER`.
#[inline(never)]
fn dev_0201(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u64(params, 8) == 0 {
        put_u32(params, 0, 108);
        status::OK
    } else {
        let count = get_u32(params, 0);
        if count == 0 || count > 108 {
            status::INVALID_ARGUMENT
        } else {
            status::INVALID_POINTER
        }
    }
}

/// `0x00800291` (`_nv022209rm`): writes `params[67] = 0`, returns `OK`.
#[inline(never)]
fn dev_0291(params: &mut [u8]) -> NvStatus {
    if params.len() < 80 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[67] = 0;
    status::OK
}

/// `0x00801306` (`_nv022178rm`): zeroes 80 B and writes `params[38] = 2`, returns `OK`.
#[inline(never)]
fn dev_1306(params: &mut [u8]) -> NvStatus {
    if params.len() < 80 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[..80]);
    params[38] = 2;
    status::OK
}

/// `0x20800404` (`_nv058660rm`): writes GV100 timer resolution `u32@0 = 0x9000`, returns `OK`.
#[inline(never)]
fn subdev_0404(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 0x9000);
    status::OK
}

/// `0x2080110d` (`_nv057712rm`): writes `u32@0 = 0, u32@4 = 2`, returns `OK`.
#[inline(never)]
fn subdev_110d(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 0);
    put_u32(params, 4, 2);
    status::OK
}

/// `0x20801119` (`_nv057704rm`): `u32@0 == 0` -> `OK`, else `OUT_OF_RANGE`.
#[inline(never)]
fn subdev_1119(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::OUT_OF_RANGE
    }
}

/// `0x2080130c` (`_nv057653rm`): zeroes `params[4..12]`, returns `OK`.
#[inline(never)]
fn subdev_130c(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 4, 0);
    put_u32(params, 8, 0);
    status::OK
}

/// `0x2080240c` (`_nv058263rm`): zeroes `params[88]` and `params[168]`, returns `OK`.
#[inline(never)]
fn subdev_240c(params: &mut [u8]) -> NvStatus {
    if params.len() < 169 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[88] = 0;
    params[168] = 0;
    status::OK
}

/// `0x20809067` (`_nv057528rm`): zeroes `params[0]` and `u32@4`, returns `OK`.
#[inline(never)]
fn subdev_9067(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[0] = 0;
    put_u32(params, 4, 0);
    status::OK
}

/// Dispatch a REA-verified RM control.
#[inline(never)]
pub fn dispatch(cmd: u32, params: &mut [u8]) -> Option<NvStatus> {
    let st = match cmd {
        CMD_ROOT_0102 => root_0102(params),
        CMD_ROOT_0104 => root_0104(params),
        CMD_ROOT_0106 => root_0106(params),
        CMD_ROOT_0108 => root_0108(params),
        CMD_ROOT_0110 => root_0110(params),
        CMD_ROOT_0111 => zero_and_return(params, 4, status::OK),
        CMD_ROOT_011A => root_011a(params),
        CMD_ROOT_011B => root_011b(params),
        CMD_ROOT_0124 => root_0124(params),
        CMD_ROOT_0134 => zero_and_return(params, 65, status::OK),
        CMD_ROOT_0135 => root_0135(params),
        CMD_ROOT_0137 => root_0137(params),
        CMD_ROOT_0139 => zero_and_return(params, 8, status::OK),
        CMD_ROOT_013D => root_013d(params),
        CMD_ROOT_013F => root_013f(params),
        CMD_ROOT_0141 => root_0141(params),
        CMD_ROOT_0144 => zero_and_return(params, 513, status::OK),
        CMD_ROOT_0146 | CMD_ROOT_0147 => root_0146_0147(params),
        CMD_ROOT_0203 => root_0203(params),
        CMD_ROOT_0204 => root_0204(params),
        CMD_ROOT_0210 => root_0210(params),
        CMD_ROOT_0213 => root_0213(params),
        CMD_ROOT_0217 => root_0217(params),
        CMD_ROOT_0219 => fill_and_return(params, 1152, 0xff, status::OK),
        CMD_ROOT_021C => root_021c(params),
        CMD_ROOT_021D => root_021d(params),
        CMD_ROOT_0276 => zero_and_return(params, 1, status::OK),
        CMD_ROOT_0278 => root_0278(params),
        CMD_ROOT_0281 => root_0281(params),
        CMD_ROOT_0283 => root_0283(params),
        CMD_ROOT_0286 => root_0286(params),
        CMD_ROOT_0287 => zero_and_return(params, 2, status::OK),
        CMD_ROOT_0301 => fill_and_return(params, 16, 0xff, status::OK),
        CMD_ROOT_0488 => root_0488(params),
        CMD_ROOT_0489 => root_0489(params),
        CMD_SUBDEV_130E => status::OK,
        CMD_ROOT_0501 => root_0501(params),
        CMD_ROOT_0603 => root_0603(params),
        CMD_ROOT_0A01 => zero_and_return(params, 1, status::OK),
        CMD_ROOT_0A02 => root_0a02(params),
        CMD_ROOT_0D06 => root_0d06(params),
        CMD_ROOT_3D05 => root_3d05(params),
        CMD_DEV_0201 => dev_0201(params),
        CMD_DEV_0291 => dev_0291(params),
        CMD_DEV_0293 => dev_0293(params),
        CMD_DEV_1104 => dev_1104(params),
        CMD_DEV_1306 => dev_1306(params),
        CMD_DEV_1E02 => zero_and_return(params, 32, status::OK),
        CMD_DEV_200A => dev_200a(params),
        CMD_SUBDEV_0125 => subdev_0125(params),
        CMD_SUBDEV_0155 => subdev_0155(params),
        CMD_SUBDEV_015A => zero_and_return(params, 1, status::OK),
        CMD_SUBDEV_01A6 => subdev_01a6(params),
        CMD_SUBDEV_01E6 => subdev_01e6(params),
        CMD_SUBDEV_01E8 => subdev_01e8(params),
        CMD_SUBDEV_0303 => subdev_0303(params),
        CMD_SUBDEV_0404 => subdev_0404(params),
        CMD_SUBDEV_0407 => subdev_0407(params),
        CMD_SUBDEV_0803 | CMD_SUBDEV_080E => subdev_0803_080e(params),
        CMD_SUBDEV_0806 => subdev_0806(params),
        CMD_SUBDEV_1108 => subdev_1108(params),
        CMD_SUBDEV_110B => subdev_110b(params),
        CMD_SUBDEV_110D => subdev_110d(params),
        CMD_SUBDEV_1113 | CMD_SUBDEV_1120 => subdev_1113_1120(params),
        CMD_SUBDEV_1119 => subdev_1119(params),
        CMD_SUBDEV_130C => subdev_130c(params),
        CMD_SUBDEV_1313 => subdev_1313(params),
        CMD_SUBDEV_1337 => subdev_1337(params),
        CMD_SUBDEV_1342 => subdev_1342(params),
        CMD_SUBDEV_1354 => subdev_1354(params),
        CMD_SUBDEV_1360 | CMD_SUBDEV_A099 | CMD_SUBDEV_E09A => {
            zero_and_return(params, 4, status::OK)
        }
        CMD_SUBDEV_1829 => subdev_1829(params),
        CMD_SUBDEV_182D => zero_and_return(params, 168, status::NOT_SUPPORTED),
        CMD_SUBDEV_2401 => subdev_2401(params),
        CMD_SUBDEV_2402 => subdev_2402(params),
        CMD_SUBDEV_240C => subdev_240c(params),
        CMD_SUBDEV_2606 | CMD_SUBDEV_2607 => subdev_2606_2607(params),
        CMD_SUBDEV_270D => subdev_270d(params),
        CMD_SUBDEV_3502 => subdev_3502(params),
        CMD_SUBDEV_3D07 => zero_and_return(params, 1, status::OK),
        CMD_SUBDEV_9067 => subdev_9067(params),
        CMD_SUBDEV_A0B9 => subdev_a0b9(params),
        CMD_SUBDEV_2A05 | CMD_SUBDEV_2A0D => status::INSUFFICIENT_RESOURCES,
        CMD_ROOT_012B | CMD_ROOT_0138 | CMD_ROOT_0211 | CMD_ROOT_0212 | CMD_ROOT_0218
        | CMD_ROOT_021A | CMD_ROOT_0230 | CMD_ROOT_0240 | CMD_ROOT_0250 | CMD_ROOT_0273
        | CMD_ROOT_0302 | CMD_ROOT_0604 | CMD_ROOT_0605 | CMD_ROOT_0606 | CMD_ROOT_0B01
        | CMD_ROOT_0B03 | CMD_ROOT_0B04 | CMD_ROOT_0B05 | CMD_SUBDEV_A305 | CMD_SUBDEV_A306 => {
            status::INVALID_ARGUMENT
        }
        CMD_ROOT_0130 | CMD_ROOT_0133 | CMD_ROOT_013B | CMD_ROOT_0140 => status::INVALID_REQUEST,
        CMD_ROOT_0607 | CMD_SUBDEV_0301 | CMD_SUBDEV_1822 | CMD_SUBDEV_9040 | CMD_SUBDEV_A304
        | CMD_SUBDEV_A625 | CMD_SUBDEV_A626 | CMD_SUBDEV_E627 => status::INVALID_STATE,
        CMD_ROOT_0107 | CMD_ROOT_0109 | CMD_ROOT_011F | CMD_ROOT_0121 | CMD_ROOT_0142
        | CMD_ROOT_0143 | CMD_ROOT_0145 | CMD_ROOT_0275 | CMD_ROOT_0282 | CMD_ROOT_0285
        | CMD_ROOT_0502 | CMD_ROOT_0601 | CMD_ROOT_0602 | CMD_ROOT_0901 | CMD_ROOT_0902
        | CMD_ROOT_0A03 | CMD_ROOT_0C02 | CMD_ROOT_0C03 | CMD_ROOT_0C04 | CMD_ROOT_0C05
        | CMD_ROOT_0D02 | CMD_ROOT_0D03 | CMD_ROOT_0D05 | CMD_ROOT_0D07 | CMD_ROOT_0D08
        | CMD_ROOT_3D02 | CMD_ROOT_3D06 | CMD_ROOT_3D08 | CMD_ROOT_3D0A | CMD_ROOT_3D0B
        | CMD_ROOT_3D0C | CMD_DEV_0104 | CMD_DEV_0296 | CMD_DEV_1304 | CMD_DEV_1711
        | CMD_DEV_1712 | CMD_DEV_1801 | CMD_DEV_1802 | CMD_DEV_1809 | CMD_DEV_180C
        | CMD_DEV_180E | CMD_DEV_180F | CMD_DEV_1812 | CMD_DEV_1816 | CMD_DEV_9907
        | CMD_SUBDEV_0122 | CMD_SUBDEV_0174 | CMD_SUBDEV_0175 | CMD_SUBDEV_0177
        | CMD_SUBDEV_0198 | CMD_SUBDEV_01A9 | CMD_SUBDEV_01AE | CMD_SUBDEV_01E9
        | CMD_SUBDEV_0309 | CMD_SUBDEV_030A | CMD_SUBDEV_0401 | CMD_SUBDEV_0A28
        | CMD_SUBDEV_0A3E | CMD_SUBDEV_1102 | CMD_SUBDEV_110C | CMD_SUBDEV_1111
        | CMD_SUBDEV_1115 | CMD_SUBDEV_1219 | CMD_SUBDEV_1238 | CMD_SUBDEV_1310
        | CMD_SUBDEV_133D | CMD_SUBDEV_133E | CMD_SUBDEV_133F | CMD_SUBDEV_1340
        | CMD_SUBDEV_1350 | CMD_SUBDEV_1355 | CMD_SUBDEV_170E | CMD_SUBDEV_1814
        | CMD_SUBDEV_2502 | CMD_SUBDEV_3401 | CMD_SUBDEV_900B | CMD_SUBDEV_900F
        | CMD_SUBDEV_9011 | CMD_SUBDEV_901A | CMD_SUBDEV_902A | CMD_SUBDEV_902B
        | CMD_SUBDEV_902C | CMD_SUBDEV_9032 | CMD_SUBDEV_A015 | CMD_SUBDEV_A091
        | CMD_SUBDEV_A098 | CMD_SUBDEV_A0AC | CMD_SUBDEV_A0AD | CMD_SUBDEV_A0D2
        | CMD_SUBDEV_A642 | CMD_SUBDEV_D02D => status::NOT_SUPPORTED,
        CMD_SUBDEV_1117 => status::NO_MEMORY,
        CMD_ROOT_0206 | CMD_ROOT_0274 | CMD_SUBDEV_0304 | CMD_SUBDEV_0305 | CMD_SUBDEV_0306 => {
            status::OBJECT_NOT_FOUND
        }
        CMD_ROOT_0122 | CMD_ROOT_0123 | CMD_ROOT_012A | CMD_ROOT_012C | CMD_ROOT_012D
        | CMD_ROOT_012E | CMD_ROOT_012F | CMD_ROOT_0132 | CMD_ROOT_013C | CMD_ROOT_0277
        | CMD_ROOT_0290 | CMD_DEV_0105 | CMD_SUBDEV_0308 | CMD_SUBDEV_0A69 => status::OK,
        _ => return None,
    };
    Some(st)
}
