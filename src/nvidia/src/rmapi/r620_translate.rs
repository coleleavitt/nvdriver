//! Byte-exact translation between R620 (`620.73.04`) userspace RM control structs
//! and R580 (`580.178.04` / `580.196.07`) GSP-RM control structs.
//!
//! When `ga10x_gsp=1` (default) boots Turing–Blackwell GPUs on R580 GSP-RM while the host
//! runs `620.x` userspace (`libcuda.so`, `nvidia-smi`), `server::r620_resized_control()`
//! accepts the R620 buffer lengths, but forwarding those buffers verbatim to R580 GSP-RM
//! causes `NV_ERR_INVALID_ARGUMENT` (`0x1f`) because R580 GSP-RM checks `paramsSize`
//! against its own 580 struct sizes.
//!
//! Every struct layout below is derived from the MIT-licensed `open-gpu-kernel-modules`
//! SDK headers at tags `580.178.04` and `620.73.04` (`[A]`), except `0x2081_0108` which
//! only translates the all-zero unlicensed/bare-metal payload verified against both
//! `gpu.rs` and live stock `620.73.04` captures (`[O]`).
//!
//! The same path serves R595 (`595.112.07`) userspace for the three controls whose 595 size
//! differs from both 580 and 620 and that `libcuda.so.595.112.07` sends (`0x2080_012f` 1,664 B,
//! `0x2080_019f` 400 B, `0x2080_3002` 13,864 B: the paramsSize immediates next to each command
//! in libcuda, equal to the 595 `nv-kernel.o_binary` export table) (`[A]`). Their layouts are
//! `offsetof`/`sizeof` of the open-gpu-kernel-modules `595.112.07` SDK headers compiled against
//! the `580.178.04` ones: ECC adds units 36..41 before an unchanged tail, Skyline widens
//! `skylineVgpcSize` from 12 to 32 bytes, NVLink appends `nvlpwIdx` to each 208-byte link record
//! and `enabledNvlpwMask` after the 64 links (link mask size stays 1). `0x2080_0110` is 68 B in
//! both 595 and 620, so the R620 translation already covers it.
//!
//! `0x2080_9019`, `0x2080_a0a7` and `0x2080_a613` have the same sizes and record layout in 595.112.07
//! and 610.43.03 userspace. Those layouts are not in the open headers: they are the 580 records at a
//! wider stride, read off replies of one Quadro RTX 6000 from the stock 595.112.07 driver and from
//! 580 GSP-RM (`r595_reply_vectors.rs`) (`[O]`).

use crate::gpu::ga10x_gsp::{copy, zero};
use crate::le::idx::{self, u32 as rd32};
use crate::rmapi::status;

pub const CMD_DISP_SYSTEM_GET_ACTIVE: u32 = 0x0073_010c;
pub const CMD_DISP_DP_GET_CAPS: u32 = 0x0073_1369;
pub const CMD_GPU_GET_INFO_V2: u32 = 0x2080_0102;
pub const CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
pub const CMD_GPU_QUERY_ECC_STATUS: u32 = 0x2080_012f;
pub const CMD_GPU_GET_SKYLINE_INFO: u32 = 0x2080_019f;
pub const CMD_GPU_GET_FABRIC_PROBE_INFO: u32 = 0x2080_01a3;
pub const CMD_GR_GET_GLOBAL_SM_ORDER: u32 = 0x2080_121b;
pub const CMD_FB_GET_REMAPPED_BANKS: u32 = 0x2080_1361;
pub const CMD_NVLINK_GET_STATUS: u32 = 0x2080_3002;
pub const CMD_NVLINK_GET_PLATFORM_INFO: u32 = 0x2080_3083;
pub const CMD_FAN_COOLER_GET_INFO: u32 = 0x2080_852e;
pub const CMD_FAN_COOLER_GET_STATUS: u32 = 0x2080_852f;
pub const CMD_FAN_COOLER_GET_CONTROL: u32 = 0x2080_8530;
pub const CMD_PMGR_PWR_POLICY_GET_INFO: u32 = 0x2080_a618;
pub const CMD_BINARY_API_108: u32 = 0x2081_0108;

pub const SIZE_580_DISP_GET_ACTIVE: usize = 16;
pub const SIZE_620_DISP_GET_ACTIVE: usize = 20;

/// `NV0073_CTRL_CMD_DP_GET_CAPS_PARAMS` (`ctrl0073dp.h:1725-1745`):
/// 580 is 60 B (`+0x00..+0x1f` common prefix, `+0x1f` `bIsDpTunnelingHwBugWarEnabled`,
/// `+0x20..+0x3c` 28-byte `DSC`); 620 is 64 B (inserts `bPollingEnabledForDpMstDetection`
/// at `+0x1f`, shifts `bIsDpTunnelingHwBugWarEnabled` to `+0x20`, adds
/// `bIsInternalDpTunnelingSupported` at `+0x21` + 2 B pad, shifting `DSC` to `+0x24..+0x40`).
pub const SIZE_580_DISP_DP_GET_CAPS: usize = 60;
pub const SIZE_620_DISP_DP_GET_CAPS: usize = 64;
const DP_GET_CAPS_COMMON_PREFIX: usize = 0x1f;
const DP_GET_CAPS_DSC_OFF_580: usize = 0x20;
const DP_GET_CAPS_DSC_OFF_620: usize = 0x24;
const DP_GET_CAPS_DSC_BYTES: usize = 28;

pub const SIZE_580_GPU_GET_INFO_V2: usize = 564;
pub const SIZE_620_GPU_GET_INFO_V2: usize = 588;
/// 610.43.03 `0x2080_0102` (`GPU_GET_INFO_V2`) has 72 entries (indices `0x00..=0x47`, 580 bytes).
pub const SIZE_610_GPU_GET_INFO_V2: usize = 580;
pub const GPU_INFO_V2_MAX_580: usize = 70;
pub const GPU_INFO_V2_MAX_620: usize = 73;
pub const GPU_INFO_V2_MAX_610: usize = 72;
/// Highest `NV2080_CTRL_GPU_INFO_INDEX_*` supported by 610.43.03: the 580 set plus the two
/// coherent-caching entries (`0x46`, `0x47`); CXL (`0x48`) is only in 620.
pub const GPU_INFO_INDEX_MAX_610: u32 = 0x47;
/// Highest `NV2080_CTRL_GPU_INFO_INDEX_*` supported by 580.178.04 (`0x00..=0x45`, 70 items).
pub const GPU_INFO_INDEX_MAX_580: u32 = 0x45;
/// Highest `NV2080_CTRL_GPU_INFO_INDEX_*` supported by 620.73.04 (`0x00..=0x48`, 73 items).
/// The three new indices (`0x46` CPU coherent caching, `0x47` GPU coherent caching,
/// `0x48` CXL device) all report `0` (`NO`) on discrete PCIe GPUs running R580 GSP-RM.
pub const GPU_INFO_INDEX_MAX_620: u32 = 0x48;
/// `NV2080_CTRL_GPU_INFO_INDEX_GPU_UPTIME` (620.85.02 `ctrl2080gpu.h:79`): seconds since the GPU's
/// `gpuStatePreInit`, answered by CPU-RM (`subdevice_ctrl_gpu_kernel.c` 603-608). Not in 580.
pub const GPU_INFO_INDEX_GPU_UPTIME: u32 = 0x1c;
/// `NV2080_CTRL_GPU_INFO_INDEX_GPU_FLA_SYSMEM_CAPABILITY` (620.85.02 `ctrl2080gpu.h`): CPU-RM's
/// `memmgrIsFlaSysmemSupported_HAL`, `_NO` (0) except on Blackwell with FLA sysmem forced on by a registry key or
/// off silicon (`mem_mgr_gb100.c` 31-36). Not in 580.
pub const GPU_INFO_INDEX_GPU_FLA_SYSMEM_CAPABILITY: u32 = 0x43;

/// Whether an R620 `GPU_GET_INFO_V2` index goes to R580 GSP-RM: one 580 defines. 580 leaves `0x1c` and `0x43`
/// unassigned, and GSP-RM rejects the whole list with INVALID_ARGUMENT for either (observed with `nvidia-smi -q`'s
/// lone `0x1c` query); 620's CPU-RM answers both itself.
#[inline]
pub fn gpu_info_index_in_580(index: u32) -> bool {
    index <= GPU_INFO_INDEX_MAX_580
        && index != GPU_INFO_INDEX_GPU_UPTIME
        && index != GPU_INFO_INDEX_GPU_FLA_SYSMEM_CAPABILITY
}

pub const SIZE_580_GPU_GET_NAME: usize = 132;
pub const SIZE_620_GPU_GET_NAME: usize = 68;

pub const SIZE_580_GPU_ECC_STATUS: usize = 1_464;
pub const SIZE_620_GPU_ECC_STATUS: usize = 1_824;
/// 36 ECC units * 40 bytes = 1,440 bytes in 580; 45 units * 40 bytes = 1,800 bytes in 620.
const ECC_UNITS_BYTES_580: usize = 1_440;
const ECC_UNITS_BYTES_620: usize = 1_800;
pub const ECC_TAIL_BYTES: usize = 24;
pub const SIZE_595_GPU_ECC_STATUS: usize = 1_664;
/// 41 units * 40 bytes in 595 (`NV2080_CTRL_GPU_ECC_UNIT_COUNT` 0x29).
const ECC_UNITS_BYTES_595: usize = 1_640;

pub const SIZE_580_SKYLINE_INFO: usize = 220;
pub const SIZE_620_SKYLINE_INFO: usize = 688;
const SKYLINE_COUNT: usize = 9;
const SKYLINE_ENTRY_580: usize = 24;
const SKYLINE_ENTRY_620: usize = 76;
pub const SIZE_595_SKYLINE_INFO: usize = 400;
/// `skylineVgpcSize[32]` + 12 bytes (`NV2080_CTRL_GPU_SKYLINE_INFO_MAX_NON_SINGLETON_VGPCS` 32).
const SKYLINE_ENTRY_595: usize = 44;
/// `singletonVgpcMask`, `maxInstances`, `computeSizeFlag` close every skyline entry.
const SKYLINE_ENTRY_TAIL: usize = 12;

pub const SIZE_580_GLOBAL_SM_ORDER: usize = 9_240;
pub const SIZE_620_GLOBAL_SM_ORDER: usize = 10_264;
const SM_ORDER_MAX_COUNT: usize = 512;
const SM_ORDER_ENTRY_580: usize = 18;
const SM_ORDER_ENTRY_620: usize = 20;
const SM_ORDER_TAIL_580: usize = 0x2400;
const SM_ORDER_TAIL_620: usize = 0x2800;
const SM_ORDER_ROUTE_OFFSET_580: usize = 0x2408;
const SM_ORDER_ROUTE_OFFSET_620: usize = 0x2808;
const SM_ORDER_ROUTE_BYTES: usize = 16;

pub const CMD_PMGR_PWR_MONITOR_GET_INFO: u32 = 0x2080_a612;
pub const SIZE_580_PMGR_PWR_MONITOR_INFO: usize = 11_680;
pub const SIZE_620_PMGR_PWR_MONITOR_INFO: usize = 54_352;
const PWR_MONITOR_CH_COUNT_580: usize = 32;
const PWR_MONITOR_CH_ENTRY_580: usize = 316;
const PWR_MONITOR_CH_ENTRY_620: usize = 328;
const PWR_MONITOR_REL_COUNT_580: usize = 32;
const PWR_MONITOR_REL_ENTRY_SIZE: usize = 48;

pub const SIZE_580_FAN_COOLER_INFO: usize = 528;
pub const SIZE_620_FAN_COOLER_INFO: usize = 1_432;
/// 595.112.07 `0x2080_852e`: the 620 struct without its word at `+0x14`, with shorter entries. All zeros on a card
/// without a fan.
pub const SIZE_595_FAN_COOLER_INFO: usize = 596;
const FAN_COOLER_COUNT: usize = 16;
const FAN_COOLER_INFO_ENTRY_580: usize = 32;
const FAN_COOLER_INFO_ENTRY_620: usize = 88;
const FAN_COOLER_INFO_ENTRY_595: usize = 36;
/// The cooler type of a Quadro RTX 6000, which 595.112.07 numbers differently in the info reply.
const FAN_COOLER_TYPE_580: u32 = 2;
const FAN_COOLER_TYPE_595: u32 = 3;

pub const SIZE_580_FAN_COOLER_STATUS: usize = 776;
pub const SIZE_620_FAN_COOLER_STATUS: usize = 844;
const FAN_COOLER_STATUS_ENTRY_580: usize = 48;
const FAN_COOLER_STATUS_ENTRY_620: usize = 52;
/// `0x2080_8530`, fan control settings: 595.112.07 adds a word at `+0x08` and one after the type of each record.
pub const SIZE_580_FAN_COOLER_CONTROL: usize = 912;
pub const SIZE_595_FAN_COOLER_CONTROL: usize = 980;
const FAN_COOLER_CONTROL_ENTRY_580: usize = 56;
const FAN_COOLER_CONTROL_ENTRY_595: usize = 60;

pub const SIZE_580_PMGR_PWR_POLICY_INFO: usize = 8_620;
pub const SIZE_620_PMGR_PWR_POLICY_INFO: usize = 20_512;
/// 610.43.03 `NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO_PARAMS` (accepted next to 580/620).
pub const SIZE_610_PMGR_PWR_POLICY_INFO: usize = 20_000;
/// 595.112.07: the 580 struct followed by three words that repeat its `+0x04`, `+0x08` and `+0x10`.
pub const SIZE_595_PMGR_PWR_POLICY_INFO: usize = 8_632;
const PWR_POLICY_COUNT_580: usize = 32;
const PWR_POLICY_ENTRY_580: usize = 228;
const PWR_POLICY_ENTRY_620: usize = 260;
const PWR_POLICY_REL_COUNT_580: usize = 32;
const PWR_POLICY_REL_ENTRY_SIZE: usize = 36;

/// 610.43.03 userspace sizes for the power/clock telemetry controls whose layouts grew
/// beyond the 580.178.04 tables (sizes from live `libnvidia-ml.so.610.43.03` ioctl captures).
/// `libnvidia-ml.so.595.112.07` uses the same `0x2080_9019`, `0x2080_a0a7` and `0x2080_a613` sizes.
pub const CMD_CLK_DOMAINS_GET_INFO: u32 = 0x2080_9019;
pub const SIZE_580_CLK_DOMAINS_GET_INFO: usize = 10_800;
pub const SIZE_610_CLK_DOMAINS_GET_INFO: usize = 12_336;
pub const CMD_PERF_PSTATES_GET_INFO: u32 = 0x2080_a0a7;
pub const SIZE_580_PERF_PSTATES_GET_INFO: usize = 14_988;
pub const SIZE_610_PERF_PSTATES_GET_INFO: usize = 17_676;
pub const CMD_PERF_PSTATES_GET_STATUS: u32 = 0x2080_a0a8;
pub const SIZE_580_PERF_PSTATES_GET_STATUS: usize = 19_724;
pub const SIZE_610_PERF_PSTATES_GET_STATUS: usize = 32_908;
/// `libnvidia-ml.so.595.112.07`'s size, recorded from its stock driver on a Quadro RTX 6000.
pub const SIZE_595_PERF_PSTATES_GET_STATUS: usize = 23_180;
pub const CMD_PMGR_PWR_MONITOR_GET_STATUS: u32 = 0x2080_a613;
pub const SIZE_580_PMGR_PWR_MONITOR_GET_STATUS: usize = 16_916;
pub const SIZE_610_PMGR_PWR_MONITOR_GET_STATUS: usize = 79_936;
pub const CMD_PMGR_PWR_POLICY_GET_CONTROL: u32 = 0x2080_a61a;
pub const SIZE_580_PMGR_PWR_POLICY_GET_CONTROL: usize = 4_432;
pub const SIZE_610_PMGR_PWR_POLICY_GET_CONTROL: usize = 13_840;
pub const SIZE_595_PMGR_PWR_POLICY_GET_CONTROL: usize = 6_356;

/// `0x208090b0`, of which the open headers have no layout: 1,056 bytes in 595.112.07, recorded
/// from its stock driver on a Quadro RTX 6000.
pub const CMD_CLK_90B0: u32 = crate::rmapi::ctrl_ext4::CMD_CLK_90B0;
pub const SIZE_580_CLK_90B0: usize = 928;
pub const SIZE_595_CLK_90B0: usize = 1_056;

/// 610.43.03 thermal device/channel info (`nvidia-smi -q` captures on a CMP 50HX):
/// 580 has 32 entries (`0x38` B / `0x2c` B) after a `0x14` / `0x30` header; 610 keeps the
/// same field offsets per entry but widens the count to 255 (`0x64` B / `0x3c` B) after a
/// `0x34` header. The first 32 entries and the 580 header fields carry over unchanged.
///
/// Derivation:
/// - R580 side is the `nvml_ctrl::thermal_device_info` / `nvml_ctrl::thermal_channel_info`
///   layout (header `0x14`/`0x30`, 32 entries, `0x38`/`0x2c` B stride; total 1,812 / 1,456 B;
///   `priChIdx` word at header `+0x24` with the memory-channel byte at `+0x27`, channel 28
///   maximum at `0x30 + 28*0x2c + 0xc = 0x50c`).
/// - R610 sizes close exactly with a 52-byte header and 255 entries:
///   `0x34 + 255*0x64 = 25,552` (`0x2080_8536`) and `0x34 + 255*0x3c = 15,352`
///   (`0x2080_853a`).
/// - The stock 610.43.03 reply capture on the CMP 50HX shows the same header words
///   (`+0x04 = 0x27f` deviceMask; `+0x24 = 0xffff_0100` → memory index `+0x27 = 0xff`,
///   no named memory channel; `+0x04 = 0x7c3fff` channel mask), device entries at
///   `0x34 + i*0x64` (`dev_type` at `+0`, `param` at `+5`) and channel entries at
///   `0x34 + i*0x3c` with the same per-entry offsets as R580.
pub const CMD_THERMAL_DEVICE_GET_INFO: u32 = 0x2080_8536;
pub const SIZE_580_THERMAL_DEVICE_INFO: usize = 1_812;
pub const SIZE_610_THERMAL_DEVICE_INFO: usize = 25_552;
const THERMAL_DEVICE_HDR_580: usize = 0x14;
const THERMAL_DEVICE_HDR_610: usize = 0x34;
const THERMAL_DEVICE_COUNT: usize = 32;
const THERMAL_DEVICE_ENTRY_580: usize = 0x38;
const THERMAL_DEVICE_ENTRY_610: usize = 0x64;
/// 620.85.02 (`nvidia-smi -q`, stock, RTX 3090): the 610 header (`0x34`) and 255 entries of `0x60` B,
/// `0x34 + 255*0x60 = 24,532`. Each 580 entry is the first `0x38` B of the 620 one and the 580 header the first
/// `0x14` B of the 620 header: GSP-RM 580's reply and stock 620's on the same card are byte-equal under that
/// mapping (header, the four devices, zeros elsewhere).
pub const SIZE_620_THERMAL_DEVICE_INFO: usize = 24_532;
const THERMAL_DEVICE_ENTRY_620: usize = 0x60;
/// `0x2080_a0f1` grew from 9,212 B (580.178.04 table) to 9,216 B in 620.85.02; stock 620 answers it
/// NOT_SUPPORTED on an RTX 3090 (`nvidia-smi -q`), as nvdriver's own table does for 580.
pub const CMD_PERF_A0F1: u32 = 0x2080_a0f1;
pub const SIZE_620_PERF_A0F1: usize = 9_216;
pub const CMD_THERMAL_CHANNEL_GET_INFO: u32 = 0x2080_853a;
pub const SIZE_580_THERMAL_CHANNEL_INFO: usize = 1_456;
pub const SIZE_610_THERMAL_CHANNEL_INFO: usize = 15_352;
const THERMAL_CHANNEL_HDR_580: usize = 0x30;
const THERMAL_CHANNEL_HDR_610: usize = 0x34;
const THERMAL_CHANNEL_COUNT: usize = 32;
const THERMAL_CHANNEL_ENTRY_580: usize = 0x2c;
const THERMAL_CHANNEL_ENTRY_610: usize = 0x3c;

/// Where the records of a reply start and how far apart they are.
#[derive(Clone, Copy)]
struct Records {
    start: usize,
    stride: usize,
}

/// Records in each of the three replies below, as 580.178.04 sizes them.
const RECORDS_580: usize = 32;
/// Clock domains: `known` is the part of a record that was seen populated in both layouts.
const CLK_DOMAIN_580: Records = Records {
    start: 0x30,
    stride: 0x150,
};
const CLK_DOMAIN_610: Records = Records {
    start: 0x30,
    stride: 0x180,
};
const CLK_DOMAIN_KNOWN: usize = 0x50;
/// P-states.
const PSTATE_580: Records = Records {
    start: 0xc,
    stride: 0x1d4,
};
const PSTATE_610: Records = Records {
    start: 0xc,
    stride: 0x228,
};
const PSTATE_KNOWN: usize = 0x12c;
/// P-state status, as 595 sizes it.
const PSTATE_STATUS_580: Records = Records {
    start: 0xc,
    stride: 0x268,
};
const PSTATE_STATUS_595: Records = Records {
    start: 0xc,
    stride: 0x2d4,
};
const PSTATE_STATUS_KNOWN: usize = 0x144;
/// The records of `0x208090b0`: 595 appends one word, zero in the recordings, to each.
const CLK_90B0_RECORD_580: Records = Records {
    start: 0x20,
    stride: 0x1c,
};
const CLK_90B0_RECORD_595: Records = Records {
    start: 0x20,
    stride: 0x20,
};
/// Power monitor channels. The wide reply has 128 slots and, after them, the 580 tail word.
const PWR_CHANNEL_580: Records = Records {
    start: 0xc,
    stride: 0x204,
};
const PWR_CHANNEL_610: Records = Records {
    start: 0x28,
    stride: 0x258,
};
const PWR_CHANNEL_KNOWN: usize = 0x60;
const PWR_STATUS_TAIL_580: usize = 0x408c;
const PWR_STATUS_TAIL_610: usize = 0x1_2c28;

/// Copies the records of a 580 reply to their places in the wider reply. Bytes past `known`
/// have no known place there and are left zero (stock divergence SD-100).
fn widen_records(v580: &[u8], out: &mut [u8], from: Records, to: Records, known: usize) {
    let mut i = 0usize;
    while i < RECORDS_580 {
        copy(
            &mut out[to.start + i * to.stride..][..known],
            &v580[from.start + i * from.stride..][..known],
        );
        i += 1;
    }
}

/// `NV2080_CTRL_CMD_GET_GPU_FABRIC_PROBE_INFO_PARAMS`: 56 B in 580, 320 B in 615/620/621.
pub const SIZE_580_GPU_FABRIC_PROBE_INFO: usize = 56;
pub const SIZE_620_GPU_FABRIC_PROBE_INFO: usize = 320;
/// `NV2080_CTRL_FB_GET_REMAPPED_BANKS_PARAMS`: 16 B (`NOT_SUPPORTED`) in 580, 8,208 B in 620.
pub const SIZE_620_FB_REMAPPED_BANKS: usize = 8_208;
/// `NV2080_CTRL_NVLINK_GET_PLATFORM_INFO_PARAMS` (`ctrl2080nvlink.h:3239-3249` vs `2754-2765`):
/// identical first 39 bytes (`ibGuid`..`lanesPerLink`/`linksPerSpigot`), +1 trailing `NvU8 flags`.
pub const SIZE_580_NVLINK_PLATFORM_INFO: usize = 39;
pub const SIZE_620_NVLINK_PLATFORM_INFO: usize = 40;

/// `NV9096_CTRL_CMD_GET_ZBC_CLEAR_TABLE_SIZE` (`ctrl9096.h:379`, 12 B: `indexStart`, `indexEnd`, `tableType`).
pub const CMD_GET_ZBC_CLEAR_TABLE_SIZE: u32 = 0x9096_0106;

/// Rewrites a 580 GSP-RM reply to `0x9096_0106` into what 620 GSP-RM answers, for R620+ userspace on the
/// 580 firmware (`ga10x_gsp=1`). Stock CPU-RM only forwards it (`zbcapiCtrlCmdGetZbcClearTableSize`, flags
/// 0x50048 with ROUTE_TO_PHYSICAL; `g_zbc_api_nvoc.c`), so the answer is the firmware's.
///
/// Both `gsp_ga10x.bin` handlers (method `0x9096_0106` of the ZbcApi export table, RISC-V disassembly):
/// - 580.178.04: `indexStart = 1`; COLOR (1): `indexEnd` = color table size HAL - 1; every other type: 15.
/// - 620.85.02: COLOR (1) and DEPTH (2): a per-chip table size HAL `n`, `(1, n - 1)`, or `(0, 0)` when `n` is
///   0; STENCIL (3): `(1, 15)`; any other type: `(0, 0)`. The depth HAL returns 3 on every chip variant whose
///   color HAL is not the 0 stub (variants seen: color 16 or 31), so DEPTH is `(1, 2)`.
///
/// Stock 620.85.02 on a GA102 answers COLOR `(1, 30)`, DEPTH `(1, 2)`, STENCIL `(1, 15)` (ioctl capture of a
/// Vulkan CTS case); 580 GSP-RM answers DEPTH `(1, 15)`, so 620 userspace read 13 more depth entries
/// (`0x9096_0107`) per table walk. COLOR and STENCIL are left as 580 answered. The 580 firmware's depth table
/// still holds 15 entries: stock divergence SD-127.
pub fn zbc_table_size_reply_r620(params: &mut [u8]) {
    if params.len() < 12 {
        return;
    }
    let (start, end) = match rd32(params, 8) {
        1 | 3 => return,
        2 => (1, 2),
        _ => (0, 0),
    };
    wr32(params, 0, start);
    wr32(params, 4, end);
}

/// Returns `true` when an R595/R620 userspace caller passes an oversized control
/// parameter block that has no R580 translation and would otherwise fail with `0x1f`.
pub fn is_unsupported_r620_control_on_580(cmd: u32, caller_size: usize) -> bool {
    (cmd == CMD_FB_GET_REMAPPED_BANKS && caller_size == SIZE_620_FB_REMAPPED_BANKS)
        || (cmd == CMD_PERF_A0F1 && caller_size == SIZE_620_PERF_A0F1)
}

pub const SIZE_580_NVLINK_STATUS: usize = 13_344;
pub const SIZE_620_NVLINK_STATUS: usize = 27_704;
const NVLINK_MAX_580: usize = 64;
const NVLINK_LINK_INFO_580: usize = 208;
const NVLINK_LINK_INFO_620: usize = 216;
const NVLINK_LINKS_OFFSET_580: usize = 32;
const NVLINK_LINKS_OFFSET_620: usize = 40;
pub const SIZE_595_NVLINK_STATUS: usize = 13_864;
/// The 580 record plus a trailing `nvlpwIdx`; links still start at +32 (mask size 1).
const NVLINK_LINK_INFO_595: usize = 216;

pub const SIZE_580_BINAPI_108: usize = 992;
pub const SIZE_620_BINAPI_108: usize = 1_376;

// `NV_CHANNEL_ALLOC_PARAMS` (`NV_CHANNEL_ALLOC_PARAMS_MESSAGE_ID` `0x906f`, shared by every
// channel class), from `src/common/sdk/nvidia/inc/alloc/alloc_channel.h` (`[A]`).
pub const SIZE_580_CHANNEL_ALLOC: usize = 368;
pub const SIZE_620_CHANNEL_ALLOC: usize = 376;
/// `hVASpace` — “pointer-based VASpace” in both; R620 added `hHandleVASpace` beside it.
const CHANNEL_VASPACE: usize = 0x1c;
const CHANNEL_620_HANDLE_VASPACE: usize = 0x20;
/// `hUserdMemory[NV_MAX_SUBDEVICES]` (`NV_MAX_SUBDEVICES` is 8 in both): +0x20 in R580, +0x24 in R620.
const CHANNEL_580_USERD_HANDLES: usize = 0x20;
const CHANNEL_620_USERD_HANDLES: usize = 0x24;
/// `userdOffset[NV_MAX_SUBDEVICES]` (8-aligned): +0x40 in R580, +0x48 in R620.
const CHANNEL_580_USERD_OFFSETS: usize = 0x40;
const CHANNEL_620_USERD_OFFSETS: usize = 0x48;
const CHANNEL_USERD_OFFSETS_BYTES: usize = 64;
/// `engineType` onward: +0x80 in R580, +0x88 in R620 (everything through `tpcConfigID`).
const CHANNEL_580_TAIL: usize = 0x80;
const CHANNEL_620_TAIL: usize = 0x88;
/// `tpcConfigID` ends at +0x174 in R620; the 4 bytes of struct tail padding that follow it are not
/// data, and R580 has no such field after its own `tpcConfigID` at +0x168.
const CHANNEL_620_TAIL_END: usize = SIZE_620_CHANNEL_ALLOC - 4;
/// `cid`: +0x84 in R580, +0x8c in R620 (the one field the kernel writes back).
pub const CHANNEL_580_CID: usize = 0x84;
pub const CHANNEL_620_CID: usize = 0x8c;

/// `true` when `class` is one of the GPFIFO channel classes in `resources` whose parameter
/// block is `NV_CHANNEL_ALLOC_PARAMS` (368 bytes in R580, 376 bytes in R620).
pub const fn is_channel_alloc_class(class: u32) -> bool {
    matches!(
        class,
        0x906f
            | 0xa06f
            | 0xa16f
            | 0xb06f
            | 0xc06f
            | 0xc36f
            | 0xc46f
            | 0xc56f
            | 0xc86f
            | 0xc96f
            | 0xca6f
    )
}

/// Copies the `cid` allocated by R580 GSP-RM (`+0x84`) back into the caller's R620
/// `NV_CHANNEL_ALLOC_PARAMS` buffer (`+0x8c`), leaving all other R620 fields intact.
#[inline(never)]
pub fn channel_alloc_580_cid_to_r620(v580_reply: &[u8], r620_out: &mut [u8]) -> Result<(), u32> {
    if v580_reply.len() < CHANNEL_580_CID + 4 || r620_out.len() < CHANNEL_620_CID + 4 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    wr32(
        r620_out,
        CHANNEL_620_CID,
        idx::u32(v580_reply, CHANNEL_580_CID),
    );
    Ok(())
}

/// Translates an R620 (`620.73.04`) `NV_CHANNEL_ALLOC_PARAMS` (376 bytes) into the R580 layout the
/// whole kernel-side channel path (`gsp_route::channel`, `ga10x_objects::channel_alloc`) reads.
///
/// R620 inserted `NvHandle hHandleVASpace` directly after `hVASpace`, which shifts `hUserdMemory[]`
/// by 4 bytes and every later field (`userdOffset[]`, `engineType`, `cid`, `hObjectEccError`, the
/// four `NV_MEMORY_DESC_PARAMS` and the CC fields) by 8. Without this, an R620 caller's USERD handle
/// at +0x24 is read from +0x20 and the channel allocation is refused with `NV_ERR_INVALID_ARGUMENT`.
#[inline(never)]
pub fn channel_alloc_r620_to_580(r620_in: &[u8], v580_out: &mut [u8]) -> Result<(), u32> {
    // R620's own struct tail (`tpcConfigID` at +0x170) is not a field R580 has, so a truncated
    // 0x170-byte source still carries everything that translates.
    if r620_in.len() < CHANNEL_620_TAIL
        || r620_in.len() < CHANNEL_620_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES
        || v580_out.len() < SIZE_580_CHANNEL_ALLOC
    {
        return Err(status::INVALID_ARGUMENT.0);
    }
    zero(&mut v580_out[..SIZE_580_CHANNEL_ALLOC]);
    // hObjectError .. hVASpace (+0x00..=+0x1f) keep their offsets.
    copy(
        &mut v580_out[..CHANNEL_580_USERD_HANDLES],
        &r620_in[..CHANNEL_580_USERD_HANDLES],
    );
    // R580 has one VA space field and R620 two: a caller that named only the handle-based one keeps
    // its VA space instead of being given the kernel-side one.
    if idx::u32(v580_out, CHANNEL_VASPACE) == 0 {
        let handle = idx::u32(r620_in, CHANNEL_620_HANDLE_VASPACE);
        if handle != 0 {
            wr32(v580_out, CHANNEL_VASPACE, handle);
        }
    }
    copy(
        &mut v580_out[CHANNEL_580_USERD_HANDLES..CHANNEL_580_USERD_OFFSETS],
        &r620_in[CHANNEL_620_USERD_HANDLES..CHANNEL_620_USERD_OFFSETS],
    );
    copy(
        &mut v580_out
            [CHANNEL_580_USERD_OFFSETS..CHANNEL_580_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES],
        &r620_in
            [CHANNEL_620_USERD_OFFSETS..CHANNEL_620_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES],
    );
    let tail_end = CHANNEL_620_TAIL_END.min(r620_in.len());
    copy(
        &mut v580_out[CHANNEL_580_TAIL..CHANNEL_580_TAIL + (tail_end - CHANNEL_620_TAIL)],
        &r620_in[CHANNEL_620_TAIL..tail_end],
    );
    Ok(())
}

pub const GR_INFO_MAX_580: usize = 58;
pub const GR_INFO_MAX_620: usize = 63;
/// Highest `NV0080_CTRL_GR_INFO_INDEX_*` supported by 580.178.04 (`0x00..=0x39`, 58 items).
pub const GR_INFO_INDEX_MAX_580: u32 = 0x39;
/// Highest `NV0080_CTRL_GR_INFO_INDEX_*` supported by 620.73.04 (`0x00..=0x3e`, 63 items).
/// Indices `0x3a..=0x3e` (`LITTER_NUM_CPC_PER_GPC`, `LITTER_HSHUB_*`, `RESERVED1`) report `0`
/// on discrete GPUs running R580 GSP-RM.
pub const GR_INFO_INDEX_MAX_620: u32 = 0x3e;
pub const SIZE_580_GR_INFO_V2: usize = 488;

/// Returns the R580 parameter buffer size when `(cmd, r620_len)` is a supported R620-sized
/// control that must be translated before forwarding to R580 GSP-RM.
pub const fn target_580_size(cmd: u32, params_len: usize) -> Option<usize> {
    match (cmd, params_len) {
        (CMD_DISP_SYSTEM_GET_ACTIVE, SIZE_620_DISP_GET_ACTIVE) => Some(SIZE_580_DISP_GET_ACTIVE),
        (CMD_DISP_DP_GET_CAPS, SIZE_620_DISP_DP_GET_CAPS) => Some(SIZE_580_DISP_DP_GET_CAPS),
        (CMD_GPU_GET_INFO_V2, SIZE_620_GPU_GET_INFO_V2 | SIZE_610_GPU_GET_INFO_V2) => {
            Some(SIZE_580_GPU_GET_INFO_V2)
        }
        (CMD_GPU_GET_NAME_STRING, SIZE_620_GPU_GET_NAME) => Some(SIZE_580_GPU_GET_NAME),
        (CMD_GPU_QUERY_ECC_STATUS, SIZE_620_GPU_ECC_STATUS | SIZE_595_GPU_ECC_STATUS) => {
            Some(SIZE_580_GPU_ECC_STATUS)
        }
        (CMD_GPU_GET_SKYLINE_INFO, SIZE_620_SKYLINE_INFO | SIZE_595_SKYLINE_INFO) => {
            Some(SIZE_580_SKYLINE_INFO)
        }
        (CMD_GR_GET_GLOBAL_SM_ORDER, SIZE_620_GLOBAL_SM_ORDER) => Some(SIZE_580_GLOBAL_SM_ORDER),
        (CMD_NVLINK_GET_STATUS, SIZE_620_NVLINK_STATUS | SIZE_595_NVLINK_STATUS) => {
            Some(SIZE_580_NVLINK_STATUS)
        }
        (CMD_NVLINK_GET_PLATFORM_INFO, SIZE_620_NVLINK_PLATFORM_INFO) => {
            Some(SIZE_580_NVLINK_PLATFORM_INFO)
        }
        (CMD_FAN_COOLER_GET_INFO, SIZE_620_FAN_COOLER_INFO | SIZE_595_FAN_COOLER_INFO) => {
            Some(SIZE_580_FAN_COOLER_INFO)
        }
        (CMD_FAN_COOLER_GET_STATUS, SIZE_620_FAN_COOLER_STATUS) => Some(SIZE_580_FAN_COOLER_STATUS),
        (CMD_FAN_COOLER_GET_CONTROL, SIZE_595_FAN_COOLER_CONTROL) => {
            Some(SIZE_580_FAN_COOLER_CONTROL)
        }
        (CMD_PMGR_PWR_MONITOR_GET_INFO, SIZE_620_PMGR_PWR_MONITOR_INFO) => {
            Some(SIZE_580_PMGR_PWR_MONITOR_INFO)
        }
        (
            CMD_PMGR_PWR_POLICY_GET_INFO,
            SIZE_620_PMGR_PWR_POLICY_INFO
            | SIZE_610_PMGR_PWR_POLICY_INFO
            | SIZE_595_PMGR_PWR_POLICY_INFO,
        ) => Some(SIZE_580_PMGR_PWR_POLICY_INFO),
        (CMD_PMGR_PWR_MONITOR_GET_STATUS, SIZE_610_PMGR_PWR_MONITOR_GET_STATUS) => {
            Some(SIZE_580_PMGR_PWR_MONITOR_GET_STATUS)
        }
        (
            CMD_PMGR_PWR_POLICY_GET_CONTROL,
            SIZE_610_PMGR_PWR_POLICY_GET_CONTROL | SIZE_595_PMGR_PWR_POLICY_GET_CONTROL,
        ) => Some(SIZE_580_PMGR_PWR_POLICY_GET_CONTROL),
        (CMD_CLK_DOMAINS_GET_INFO, SIZE_610_CLK_DOMAINS_GET_INFO) => {
            Some(SIZE_580_CLK_DOMAINS_GET_INFO)
        }
        (CMD_PERF_PSTATES_GET_INFO, SIZE_610_PERF_PSTATES_GET_INFO) => {
            Some(SIZE_580_PERF_PSTATES_GET_INFO)
        }
        (CMD_CLK_90B0, SIZE_595_CLK_90B0) => Some(SIZE_580_CLK_90B0),
        (CMD_PERF_PSTATES_GET_STATUS, SIZE_595_PERF_PSTATES_GET_STATUS) => {
            Some(SIZE_580_PERF_PSTATES_GET_STATUS)
        }
        (CMD_PERF_PSTATES_GET_STATUS, SIZE_610_PERF_PSTATES_GET_STATUS) => {
            Some(SIZE_580_PERF_PSTATES_GET_STATUS)
        }
        (
            CMD_THERMAL_DEVICE_GET_INFO,
            SIZE_610_THERMAL_DEVICE_INFO | SIZE_620_THERMAL_DEVICE_INFO,
        ) => Some(SIZE_580_THERMAL_DEVICE_INFO),
        (CMD_THERMAL_CHANNEL_GET_INFO, SIZE_610_THERMAL_CHANNEL_INFO) => {
            Some(SIZE_580_THERMAL_CHANNEL_INFO)
        }
        (CMD_BINARY_API_108, SIZE_620_BINAPI_108) => Some(SIZE_580_BINAPI_108),
        _ => None,
    }
}

use crate::le::idx::put_u32_opaque as wr32;

/// The entry stride of a 610 or 620 `THERMAL_DEVICE_GET_INFO` block of `len` bytes (both have the `0x34` header).
const fn thermal_device_entry(len: usize) -> Option<usize> {
    match len {
        SIZE_610_THERMAL_DEVICE_INFO => Some(THERMAL_DEVICE_ENTRY_610),
        SIZE_620_THERMAL_DEVICE_INFO => Some(THERMAL_DEVICE_ENTRY_620),
        _ => None,
    }
}

/// Bytes of the ECC unit array for a 620 or 595 `0x2080_012f` buffer of `len` bytes.
const fn ecc_units_bytes(len: usize) -> Option<usize> {
    match len {
        SIZE_620_GPU_ECC_STATUS => Some(ECC_UNITS_BYTES_620),
        SIZE_595_GPU_ECC_STATUS => Some(ECC_UNITS_BYTES_595),
        _ => None,
    }
}

/// Skyline entry size for a 620 or 595 `0x2080_019f` buffer of `len` bytes.
const fn skyline_entry(len: usize) -> Option<usize> {
    match len {
        SIZE_620_SKYLINE_INFO => Some(SKYLINE_ENTRY_620),
        SIZE_595_SKYLINE_INFO => Some(SKYLINE_ENTRY_595),
        _ => None,
    }
}

#[inline(never)]
fn all_zero(buf: &[u8]) -> bool {
    for &b in buf {
        if b != 0 {
            return false;
        }
    }
    true
}

/// Encodes a single-RPC R620 request into an R580 request buffer (already zeroed or will
/// be zeroed here). Returns `Err(rm_status)` when the request cannot be safely mapped.
///
/// Note: `0x2080_0102` (`GPU_GET_INFO_V2`) is handled via [`gpu_info_v2_plan`] because a
/// 71–73 entry R620 request can require two 580 RPCs.
#[inline(never)]
pub fn encode_single_req(cmd: u32, r620_in: &[u8], v580_out: &mut [u8]) -> Result<(), u32> {
    zero(v580_out);
    match cmd {
        CMD_DISP_SYSTEM_GET_ACTIVE
            if r620_in.len() == SIZE_620_DISP_GET_ACTIVE
                && v580_out.len() == SIZE_580_DISP_GET_ACTIVE =>
        {
            copy(v580_out, &r620_in[..SIZE_580_DISP_GET_ACTIVE]);
            Ok(())
        }
        CMD_DISP_DP_GET_CAPS
            if r620_in.len() == SIZE_620_DISP_DP_GET_CAPS
                && v580_out.len() == SIZE_580_DISP_DP_GET_CAPS =>
        {
            // Input fields `subDeviceInstance` (+0x00) and `sorIndex` (+0x04) keep their offsets.
            copy(&mut v580_out[..8], &r620_in[..8]);
            Ok(())
        }
        CMD_GPU_GET_NAME_STRING
            if r620_in.len() == SIZE_620_GPU_GET_NAME
                && v580_out.len() == SIZE_580_GPU_GET_NAME =>
        {
            // R620 `subdeviceCtrlCmdGpuGetNameString_IMPL` removed Unicode and always fills
            // ASCII; keep `gpuNameStringFlags = 0` (`ASCII`) in the 580 request.
            Ok(())
        }
        CMD_GPU_QUERY_ECC_STATUS if v580_out.len() == SIZE_580_GPU_ECC_STATUS => {
            let Some(units) = ecc_units_bytes(r620_in.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            // Preserve tail fields (`bFatalPoisonError`, `uncorrectableError`, `flags`,
            // `grRouteInfo`: 24 bytes at +1800 in 620 / +1640 in 595 -> +1440 in 580).
            copy(
                &mut v580_out[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_580 + ECC_TAIL_BYTES],
                &r620_in[units..units + ECC_TAIL_BYTES],
            );
            Ok(())
        }
        CMD_GPU_GET_SKYLINE_INFO
            if skyline_entry(r620_in.len()).is_some()
                && v580_out.len() == SIZE_580_SKYLINE_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_GR_GET_GLOBAL_SM_ORDER
            if r620_in.len() == SIZE_620_GLOBAL_SM_ORDER
                && v580_out.len() == SIZE_580_GLOBAL_SM_ORDER =>
        {
            // Preserve input `grRouteInfo` (16 bytes at 0x2808 in 620 -> 0x2408 in 580).
            copy(
                &mut v580_out
                    [SM_ORDER_ROUTE_OFFSET_580..SM_ORDER_ROUTE_OFFSET_580 + SM_ORDER_ROUTE_BYTES],
                &r620_in
                    [SM_ORDER_ROUTE_OFFSET_620..SM_ORDER_ROUTE_OFFSET_620 + SM_ORDER_ROUTE_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if r620_in.len() == SIZE_620_NVLINK_STATUS
                && v580_out.len() == SIZE_580_NVLINK_STATUS =>
        {
            // Input field `bSublinkStateInst` is at +32 in 620, +24 in 580.
            v580_out[24] = core::hint::black_box(r620_in[32]);
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if r620_in.len() == SIZE_595_NVLINK_STATUS
                && v580_out.len() == SIZE_580_NVLINK_STATUS =>
        {
            // `bSublinkStateInst` is at +24 in both.
            v580_out[24] = core::hint::black_box(r620_in[24]);
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if r620_in.len() == SIZE_620_FAN_COOLER_INFO
                && v580_out.len() == SIZE_580_FAN_COOLER_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_FAN_COOLER_GET_STATUS
            if r620_in.len() == SIZE_620_FAN_COOLER_STATUS
                && v580_out.len() == SIZE_580_FAN_COOLER_STATUS =>
        {
            // Preserve caller `objMask` (+4..+8).
            copy(&mut v580_out[4..8], &r620_in[4..8]);
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_INFO
            if r620_in.len() == SIZE_620_PMGR_PWR_MONITOR_INFO
                && v580_out.len() == SIZE_580_PMGR_PWR_MONITOR_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if r620_in.len() == SIZE_620_PMGR_PWR_POLICY_INFO
                && v580_out.len() == SIZE_580_PMGR_PWR_POLICY_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if matches!(
                r620_in.len(),
                SIZE_610_PMGR_PWR_POLICY_INFO | SIZE_595_PMGR_PWR_POLICY_INFO
            ) && v580_out.len() == SIZE_580_PMGR_PWR_POLICY_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_STATUS
            if r620_in.len() == SIZE_610_PMGR_PWR_MONITOR_GET_STATUS
                && v580_out.len() == SIZE_580_PMGR_PWR_MONITOR_GET_STATUS =>
        {
            // The 610 struct sends the channel mask at +0x04; 580 GSP-RM expects the
            // `0xff` selector at +0x00 and the same mask at +0x04.
            let mask = rd32(r620_in, 0x04);
            wr32(v580_out, 0x00, 0xff);
            wr32(v580_out, 0x04, mask);
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if r620_in.len() == SIZE_595_FAN_COOLER_INFO
                && v580_out.len() == SIZE_580_FAN_COOLER_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_FAN_COOLER_GET_CONTROL
            if r620_in.len() == SIZE_595_FAN_COOLER_CONTROL
                && v580_out.len() == SIZE_580_FAN_COOLER_CONTROL =>
        {
            // The mask of the wanted coolers.
            wr32(v580_out, 0x08, rd32(r620_in, 0x0c));
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_CONTROL
            if r620_in.len() == SIZE_595_PMGR_PWR_POLICY_GET_CONTROL
                && v580_out.len() == SIZE_580_PMGR_PWR_POLICY_GET_CONTROL =>
        {
            // `policyMask` is at +0x10 in both. Only policy 2, the one NVML asks for, has a known
            // place in the 595 reply.
            if rd32(r620_in, 0x10) != 1 << 2 {
                return Err(status::NOT_SUPPORTED.0);
            }
            copy(&mut v580_out[..0x14], &r620_in[..0x14]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_CONTROL
            if r620_in.len() == SIZE_610_PMGR_PWR_POLICY_GET_CONTROL
                && v580_out.len() == SIZE_580_PMGR_PWR_POLICY_GET_CONTROL =>
        {
            // Input `policyMask` stays at +0x10 between 610 and 580; GSP-RM's answer for
            // the 610 mask is resolved by the 610 reply fallback in gsp_route.
            copy(&mut v580_out[..0x14], &r620_in[..0x14]);
            Ok(())
        }
        CMD_CLK_DOMAINS_GET_INFO
            if r620_in.len() == SIZE_610_CLK_DOMAINS_GET_INFO
                && v580_out.len() == SIZE_580_CLK_DOMAINS_GET_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PERF_PSTATES_GET_INFO
            if r620_in.len() == SIZE_610_PERF_PSTATES_GET_INFO
                && v580_out.len() == SIZE_580_PERF_PSTATES_GET_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_CLK_90B0
            if r620_in.len() == SIZE_595_CLK_90B0 && v580_out.len() == SIZE_580_CLK_90B0 =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PERF_PSTATES_GET_STATUS
            if matches!(
                r620_in.len(),
                SIZE_595_PERF_PSTATES_GET_STATUS | SIZE_610_PERF_PSTATES_GET_STATUS
            ) && v580_out.len() == SIZE_580_PERF_PSTATES_GET_STATUS =>
        {
            // Request selects the pstate/domain mask at +0x04 (0x49 on nvidia-smi);
            // the 580 request carries the same input word.
            copy(&mut v580_out[..12], &r620_in[..12]);
            Ok(())
        }
        CMD_THERMAL_DEVICE_GET_INFO
            if thermal_device_entry(r620_in.len()).is_some()
                && v580_out.len() == SIZE_580_THERMAL_DEVICE_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_THERMAL_CHANNEL_GET_INFO
            if r620_in.len() == SIZE_610_THERMAL_CHANNEL_INFO
                && v580_out.len() == SIZE_580_THERMAL_CHANNEL_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_NVLINK_GET_PLATFORM_INFO
            if r620_in.len() == SIZE_620_NVLINK_PLATFORM_INFO
                && v580_out.len() == SIZE_580_NVLINK_PLATFORM_INFO =>
        {
            copy(v580_out, &r620_in[..SIZE_580_NVLINK_PLATFORM_INFO]);
            Ok(())
        }
        CMD_BINARY_API_108
            if r620_in.len() == SIZE_620_BINAPI_108 && v580_out.len() == SIZE_580_BINAPI_108 =>
        {
            if !all_zero(r620_in) {
                return Err(status::NOT_SUPPORTED.0);
            }
            Ok(())
        }
        _ => Err(status::INVALID_ARGUMENT.0),
    }
}

/// Decodes a successful R580 GSP-RM reply back into the caller's R620 buffer.
#[inline(never)]
pub fn decode_single_reply(cmd: u32, v580_in: &[u8], r620_out: &mut [u8]) -> Result<(), u32> {
    match cmd {
        CMD_DISP_SYSTEM_GET_ACTIVE
            if v580_in.len() == SIZE_580_DISP_GET_ACTIVE
                && r620_out.len() == SIZE_620_DISP_GET_ACTIVE =>
        {
            copy(&mut r620_out[..SIZE_580_DISP_GET_ACTIVE], v580_in);
            // Trailing `staleSorIndex` (+16..+20) does not exist in 580; clear it.
            zero(&mut r620_out[SIZE_580_DISP_GET_ACTIVE..SIZE_620_DISP_GET_ACTIVE]);
            Ok(())
        }
        CMD_DISP_DP_GET_CAPS
            if v580_in.len() == SIZE_580_DISP_DP_GET_CAPS
                && r620_out.len() == SIZE_620_DISP_DP_GET_CAPS =>
        {
            zero(r620_out);
            copy(
                &mut r620_out[..DP_GET_CAPS_COMMON_PREFIX],
                &v580_in[..DP_GET_CAPS_COMMON_PREFIX],
            );
            // +0x1f (`bPollingEnabledForDpMstDetection`) and +0x21..+0x23
            // (`bIsInternalDpTunnelingSupported` + 2 B pad) are new in 620 and stay zeroed.
            // `bIsDpTunnelingHwBugWarEnabled` shifts from +0x1f (580) to +0x20 (620).
            copy(&mut r620_out[0x20..0x21], &v580_in[0x1f..0x20]);
            copy(
                &mut r620_out
                    [DP_GET_CAPS_DSC_OFF_620..DP_GET_CAPS_DSC_OFF_620 + DP_GET_CAPS_DSC_BYTES],
                &v580_in[DP_GET_CAPS_DSC_OFF_580..DP_GET_CAPS_DSC_OFF_580 + DP_GET_CAPS_DSC_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_PLATFORM_INFO
            if v580_in.len() == SIZE_580_NVLINK_PLATFORM_INFO
                && r620_out.len() == SIZE_620_NVLINK_PLATFORM_INFO =>
        {
            copy(&mut r620_out[..SIZE_580_NVLINK_PLATFORM_INFO], v580_in);
            // Trailing `flags` byte (+39) was added in R620; clear it.
            zero(&mut r620_out[SIZE_580_NVLINK_PLATFORM_INFO..SIZE_620_NVLINK_PLATFORM_INFO]);
            Ok(())
        }
        CMD_GPU_GET_NAME_STRING
            if v580_in.len() == SIZE_580_GPU_GET_NAME
                && r620_out.len() == SIZE_620_GPU_GET_NAME =>
        {
            // Keep caller's `gpuNameStringFlags` at +0..+4; copy 64-byte ASCII name.
            copy(&mut r620_out[4..SIZE_620_GPU_GET_NAME], &v580_in[4..68]);
            Ok(())
        }
        CMD_GPU_QUERY_ECC_STATUS if v580_in.len() == SIZE_580_GPU_ECC_STATUS => {
            let Some(units) = ecc_units_bytes(r620_out.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            zero(r620_out);
            // Copy 36 ECC unit entries (the newer units stay zeroed), then the 24-byte tail.
            copy(
                &mut r620_out[..ECC_UNITS_BYTES_580],
                &v580_in[..ECC_UNITS_BYTES_580],
            );
            copy(
                &mut r620_out[units..units + ECC_TAIL_BYTES],
                &v580_in[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_580 + ECC_TAIL_BYTES],
            );
            Ok(())
        }
        CMD_GPU_GET_SKYLINE_INFO if v580_in.len() == SIZE_580_SKYLINE_INFO => {
            let Some(entry) = skyline_entry(r620_out.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            let vgpcs = entry - SKYLINE_ENTRY_TAIL;
            zero(r620_out);
            let mut i = 0usize;
            while i < SKYLINE_COUNT {
                let s = i * SKYLINE_ENTRY_580;
                let d = i * entry;
                // skylineVgpcSize[0..12] (the wider entries' indices 12.. remain 0).
                copy(&mut r620_out[d..d + 12], &v580_in[s..s + 12]);
                // singletonVgpcMask, maxInstances, computeSizeFlag (12 bytes).
                copy(
                    &mut r620_out[d + vgpcs..d + entry],
                    &v580_in[s + 12..s + 24],
                );
                i += 1;
            }
            // validEntries at +216 in 580 -> +684 in 620 / +396 in 595.
            let valid = SKYLINE_COUNT * entry;
            copy(&mut r620_out[valid..valid + 4], &v580_in[216..220]);
            Ok(())
        }
        CMD_GR_GET_GLOBAL_SM_ORDER
            if v580_in.len() == SIZE_580_GLOBAL_SM_ORDER
                && r620_out.len() == SIZE_620_GLOBAL_SM_ORDER =>
        {
            zero(r620_out);
            let mut i = 0usize;
            while i < SM_ORDER_MAX_COUNT {
                let s = i * SM_ORDER_ENTRY_580;
                let d = i * SM_ORDER_ENTRY_620;
                // gpcId, localTpcId, localSmId, globalTpcId, virtualGpcId (5 * u16 = 10 B).
                copy(&mut r620_out[d..d + 10], &v580_in[s..s + 10]);
                // virtualDpcId (+10..+12) stays 0 (added in R620).
                // migratableTpcId, ugpuId, physicalCpcId, virtualTpcId (4 * u16 = 8 B).
                copy(&mut r620_out[d + 12..d + 20], &v580_in[s + 10..s + 18]);
                i += 1;
            }
            // numSm, numTpc (4 bytes) + grRouteInfo (16 bytes).
            copy(
                &mut r620_out[SM_ORDER_TAIL_620..SM_ORDER_TAIL_620 + 4],
                &v580_in[SM_ORDER_TAIL_580..SM_ORDER_TAIL_580 + 4],
            );
            copy(
                &mut r620_out
                    [SM_ORDER_ROUTE_OFFSET_620..SM_ORDER_ROUTE_OFFSET_620 + SM_ORDER_ROUTE_BYTES],
                &v580_in
                    [SM_ORDER_ROUTE_OFFSET_580..SM_ORDER_ROUTE_OFFSET_580 + SM_ORDER_ROUTE_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if v580_in.len() == SIZE_580_NVLINK_STATUS
                && r620_out.len() == SIZE_620_NVLINK_STATUS =>
        {
            zero(r620_out);
            // enabledLinkMask (+0..+4).
            copy(&mut r620_out[0..4], &v580_in[0..4]);
            // enabledLinks.lenMasks (+8): 620 MAX_MASK_SIZE is 2 (vs 1 in 580).
            if v580_in[8] != 0 {
                r620_out[8] = core::hint::black_box(2);
            }
            // enabledLinks.masks[0] (+16..+24); masks[1] (+24..+32) stays 0.
            copy(&mut r620_out[16..24], &v580_in[16..24]);
            // bSublinkStateInst (+24 -> +32) and bNvleModeEnabled (+25 -> +33).
            r620_out[32] = core::hint::black_box(v580_in[24]);
            r620_out[33] = core::hint::black_box(v580_in[25]);
            // bNvleSelectiveEncryptionEnabled (+34) stays 0.
            // Copy all 64 linkInfo entries; trailing nvlpwIdx (+208..+212) and links 64..128 stay 0.
            let mut i = 0usize;
            while i < NVLINK_MAX_580 {
                let s = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_580;
                let d = NVLINK_LINKS_OFFSET_620 + i * NVLINK_LINK_INFO_620;
                copy(
                    &mut r620_out[d..d + NVLINK_LINK_INFO_580],
                    &v580_in[s..s + NVLINK_LINK_INFO_580],
                );
                i += 1;
            }
            // Trailing enabledNvlpwMask (+27688) and bNvleModeReady (+27696) stay 0.
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if v580_in.len() == SIZE_580_NVLINK_STATUS
                && r620_out.len() == SIZE_595_NVLINK_STATUS =>
        {
            zero(r620_out);
            // enabledLinkMask, enabledLinks (mask size 1 in both), bSublinkStateInst,
            // bNvleModeEnabled: +0..+32 unchanged.
            copy(
                &mut r620_out[..NVLINK_LINKS_OFFSET_580],
                &v580_in[..NVLINK_LINKS_OFFSET_580],
            );
            // 64 link records; each 595 record's trailing nvlpwIdx (+208) stays 0.
            let mut i = 0usize;
            while i < NVLINK_MAX_580 {
                let s = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_580;
                let d = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_595;
                copy(
                    &mut r620_out[d..d + NVLINK_LINK_INFO_580],
                    &v580_in[s..s + NVLINK_LINK_INFO_580],
                );
                i += 1;
            }
            // Trailing enabledNvlpwMask (+13856) stays 0.
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if v580_in.len() == SIZE_580_FAN_COOLER_INFO
                && r620_out.len() == SIZE_620_FAN_COOLER_INFO =>
        {
            zero(r620_out);
            wr32(r620_out, 0, 1);
            copy(&mut r620_out[4..8], &v580_in[4..8]);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x08..0x10]);
            if rd32(v580_in, 4) != 0 {
                wr32(r620_out, 0x14, 1);
            }
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                let s = 0x10 + i * FAN_COOLER_INFO_ENTRY_580;
                let d = 0x18 + i * FAN_COOLER_INFO_ENTRY_620;
                copy(&mut r620_out[d..d + 4], &v580_in[s..s + 4]);
                copy(&mut r620_out[d + 8..d + 36], &v580_in[s + 4..s + 32]);
                i += 1;
            }
            Ok(())
        }
        CMD_FAN_COOLER_GET_STATUS
            if v580_in.len() == SIZE_580_FAN_COOLER_STATUS
                && r620_out.len() == SIZE_620_FAN_COOLER_STATUS =>
        {
            zero(r620_out);
            wr32(r620_out, 0, 1);
            copy(&mut r620_out[4..8], &v580_in[4..8]);
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                let s = 0x08 + i * FAN_COOLER_STATUS_ENTRY_580;
                let d = 0x0c + i * FAN_COOLER_STATUS_ENTRY_620;
                copy(&mut r620_out[d..d + 4], &v580_in[s..s + 4]);
                copy(&mut r620_out[d + 8..d + 52], &v580_in[s + 4..s + 48]);
                i += 1;
            }
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_MONITOR_INFO
                && r620_out.len() == SIZE_620_PMGR_PWR_MONITOR_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[0x00..0x17], &v580_in[0x00..0x17]);
            r620_out[0x17] = core::hint::black_box(0xff);
            r620_out[0x18] = core::hint::black_box(0xff);
            copy(&mut r620_out[0x1a..0x1c], &v580_in[0x18..0x1a]);
            let mut i = 0usize;
            while i < PWR_MONITOR_CH_COUNT_580 {
                let s = 0x001c + i * PWR_MONITOR_CH_ENTRY_580;
                let d = 0x001c + i * PWR_MONITOR_CH_ENTRY_620;
                copy(&mut r620_out[d..d + 12], &v580_in[s..s + 12]);
                copy(&mut r620_out[d + 16..d + 36], &v580_in[s + 12..s + 32]);
                copy(&mut r620_out[d + 44..d + 328], &v580_in[s + 32..s + 316]);
                i += 1;
            }
            copy(&mut r620_out[0xa41c..0xa420], &v580_in[0x279c..0x27a0]);
            let mut i = 0usize;
            while i < PWR_MONITOR_REL_COUNT_580 {
                let s = 0x27a0 + i * PWR_MONITOR_REL_ENTRY_SIZE;
                let d = 0xa420 + i * PWR_MONITOR_REL_ENTRY_SIZE;
                copy(
                    &mut r620_out[d..d + PWR_MONITOR_REL_ENTRY_SIZE],
                    &v580_in[s..s + PWR_MONITOR_REL_ENTRY_SIZE],
                );
                i += 1;
            }
            copy(&mut r620_out[0xd3f0..0xd3f4], &v580_in[0x0000..0x0004]);
            copy(&mut r620_out[0xd410..0xd414], &v580_in[0x0008..0x000c]);
            copy(&mut r620_out[0xd430..0xd434], &v580_in[0x279c..0x27a0]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_INFO
                && r620_out.len() == SIZE_620_PMGR_PWR_POLICY_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[0x00..0x10], &v580_in[0x00..0x10]);
            copy(&mut r620_out[0x2c..0x30], &v580_in[0x10..0x14]);
            copy(&mut r620_out[0x78..0x7c], &v580_in[0x24..0x28]);
            copy(&mut r620_out[0x98..0xbc], &v580_in[0x28..0x4c]);
            let mut i = 0usize;
            while i < PWR_POLICY_COUNT_580 {
                let s = 0x004c + i * PWR_POLICY_ENTRY_580;
                let d = 0x00c0 + i * PWR_POLICY_ENTRY_620;
                copy(&mut r620_out[d..d + 0x2c], &v580_in[s..s + 0x2c]);
                copy(
                    &mut r620_out[d + 0x2e..d + 0x36],
                    &v580_in[s + 0x2c..s + 0x34],
                );
                copy(
                    &mut r620_out[d + 0x40..d + 0xf0],
                    &v580_in[s + 0x34..s + 0xe4],
                );
                i += 1;
            }
            copy(&mut r620_out[0x41c0..0x41d0], &v580_in[0x1ccc..0x1cdc]);
            let mut i = 0usize;
            while i < PWR_POLICY_REL_COUNT_580 {
                let s = 0x1cdc + i * PWR_POLICY_REL_ENTRY_SIZE;
                let d = 0x41d0 + i * PWR_POLICY_REL_ENTRY_SIZE;
                copy(
                    &mut r620_out[d..d + PWR_POLICY_REL_ENTRY_SIZE],
                    &v580_in[s..s + PWR_POLICY_REL_ENTRY_SIZE],
                );
                i += 1;
            }
            copy(&mut r620_out[0x4f50..0x4f74], &v580_in[0x215c..0x2180]);
            copy(&mut r620_out[0x4fa0..0x4fa4], &v580_in[0x0004..0x0008]);
            copy(&mut r620_out[0x4fc0..0x4fc4], &v580_in[0x0008..0x000c]);
            copy(&mut r620_out[0x4fe0..0x4fe4], &v580_in[0x0010..0x0014]);
            copy(&mut r620_out[0x5000..0x5004], &v580_in[0x1cd8..0x1cdc]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_INFO
                && r620_out.len() == SIZE_610_PMGR_PWR_POLICY_INFO =>
        {
            // 610 NVML reads bit 2 of +0x04 (policy info supported) and bit 1 of +0x98
            // (policy 1 present); the limits sit at +0x2cc/+0x2d0/+0x2d4. They are the
            // limits of the GPU-ceiling policy (type 0x900), entry 2 on Turing GSP-RM:
            // 580 policy entries start at 0x4c (stride 0xe4), header word 0x30 at
            // 0x58 + i*0xe4, limits at header+8/+12/+16.
            zero(r620_out);
            wr32(r620_out, 0x04, 0x4);
            wr32(r620_out, 0x98, 0x2);
            let mut min_mw = rd32(v580_in, 0x228);
            let mut def_mw = rd32(v580_in, 0x22c);
            let mut max_mw = rd32(v580_in, 0x230);
            let mut i = 0usize;
            while i < 32 {
                let h = 0x58 + i * 0xe4;
                if rd32(v580_in, h) == 0x30 && rd32(v580_in, h + 4) == 0x900 {
                    min_mw = rd32(v580_in, h + 8);
                    def_mw = rd32(v580_in, h + 12);
                    max_mw = rd32(v580_in, h + 16);
                    break;
                }
                i += 1;
            }
            wr32(r620_out, 0x2cc, min_mw);
            wr32(r620_out, 0x2d0, def_mw);
            wr32(r620_out, 0x2d4, max_mw);
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_STATUS
            if v580_in.len() == SIZE_580_PMGR_PWR_MONITOR_GET_STATUS
                && r620_out.len() == SIZE_610_PMGR_PWR_MONITOR_GET_STATUS =>
        {
            zero(r620_out);
            copy(&mut r620_out[..8], &v580_in[..8]);
            let total_mw = rd32(v580_in, 0x008);
            wr32(r620_out, 0x24, total_mw);
            copy(
                &mut r620_out[PWR_STATUS_TAIL_610..][..4],
                &v580_in[PWR_STATUS_TAIL_580..][..4],
            );
            widen_records(
                v580_in,
                r620_out,
                PWR_CHANNEL_580,
                PWR_CHANNEL_610,
                PWR_CHANNEL_KNOWN,
            );
            // NVML reads the board total at +0x1558, which is channel 9's power. A board without
            // that channel gets the total from the header there (stock divergence SD-100).
            if rd32(r620_out, 0x1558) == 0 {
                wr32(r620_out, 0x1558, total_mw);
            }
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if v580_in.len() == SIZE_580_FAN_COOLER_INFO
                && r620_out.len() == SIZE_595_FAN_COOLER_INFO =>
        {
            zero(r620_out);
            let mask = rd32(v580_in, 4);
            if mask == 0 {
                return Ok(());
            }
            wr32(r620_out, 0, 1);
            wr32(r620_out, 4, mask);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x08..0x10]);
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                if mask & (1 << i) != 0 {
                    let s = 0x10 + i * FAN_COOLER_INFO_ENTRY_580;
                    let d = 0x14 + i * FAN_COOLER_INFO_ENTRY_595;
                    // The 595 numbers of the other types are not known.
                    if rd32(v580_in, s) != FAN_COOLER_TYPE_580 {
                        zero(r620_out);
                        return Err(status::NOT_SUPPORTED.0);
                    }
                    wr32(r620_out, d, FAN_COOLER_TYPE_595);
                    copy(&mut r620_out[d + 8..d + 36], &v580_in[s + 4..s + 32]);
                }
                i += 1;
            }
            Ok(())
        }
        CMD_FAN_COOLER_GET_CONTROL
            if v580_in.len() == SIZE_580_FAN_COOLER_CONTROL
                && r620_out.len() == SIZE_595_FAN_COOLER_CONTROL =>
        {
            zero(r620_out);
            let mask = rd32(v580_in, 0x08);
            wr32(r620_out, 0, 1);
            copy(&mut r620_out[0x04..0x08], &v580_in[0x04..0x08]);
            wr32(r620_out, 0x0c, mask);
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                if mask & (1 << i) != 0 {
                    let s = 0x10 + i * FAN_COOLER_CONTROL_ENTRY_580;
                    let d = 0x14 + i * FAN_COOLER_CONTROL_ENTRY_595;
                    // The 595 numbers of the other types are not known.
                    if rd32(v580_in, s) != FAN_COOLER_TYPE_580 {
                        zero(r620_out);
                        return Err(status::NOT_SUPPORTED.0);
                    }
                    wr32(r620_out, d, FAN_COOLER_TYPE_595);
                    copy(&mut r620_out[d + 8..d + 60], &v580_in[s + 4..s + 56]);
                }
                i += 1;
            }
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_INFO
                && r620_out.len() == SIZE_595_PMGR_PWR_POLICY_INFO =>
        {
            let (head, tail) = r620_out.split_at_mut(SIZE_580_PMGR_PWR_POLICY_INFO);
            copy(head, v580_in);
            copy(&mut tail[..8], &v580_in[0x04..0x0c]);
            copy(&mut tail[8..], &v580_in[0x10..0x14]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_CONTROL
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_GET_CONTROL
                && r620_out.len() == SIZE_595_PMGR_PWR_POLICY_GET_CONTROL =>
        {
            // The limit (mW) of policy 2: +0x110 in the 580 reply, +0x188 in the 595 one.
            zero(r620_out);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x0c..0x14]);
            wr32(r620_out, 0x188, rd32(v580_in, 0x110));
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if v580_in.len() == SIZE_580_FAN_COOLER_INFO
                && r620_out.len() == SIZE_595_FAN_COOLER_INFO =>
        {
            zero(r620_out);
            let mask = rd32(v580_in, 4);
            if mask == 0 {
                return Ok(());
            }
            wr32(r620_out, 0, 1);
            wr32(r620_out, 4, mask);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x08..0x10]);
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                if mask & (1 << i) != 0 {
                    let s = 0x10 + i * FAN_COOLER_INFO_ENTRY_580;
                    let d = 0x14 + i * FAN_COOLER_INFO_ENTRY_595;
                    // The 595 numbers of the other types are not known.
                    if rd32(v580_in, s) != FAN_COOLER_TYPE_580 {
                        zero(r620_out);
                        return Err(status::NOT_SUPPORTED.0);
                    }
                    wr32(r620_out, d, FAN_COOLER_TYPE_595);
                    copy(&mut r620_out[d + 8..d + 36], &v580_in[s + 4..s + 32]);
                }
                i += 1;
            }
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_INFO
                && r620_out.len() == SIZE_595_PMGR_PWR_POLICY_INFO =>
        {
            let (head, tail) = r620_out.split_at_mut(SIZE_580_PMGR_PWR_POLICY_INFO);
            copy(head, v580_in);
            copy(&mut tail[..8], &v580_in[0x04..0x0c]);
            copy(&mut tail[8..], &v580_in[0x10..0x14]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_CONTROL
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_GET_CONTROL
                && r620_out.len() == SIZE_595_PMGR_PWR_POLICY_GET_CONTROL =>
        {
            // The limit (mW) of policy 2: +0x110 in the 580 reply, +0x188 in the 595 one.
            zero(r620_out);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x0c..0x14]);
            wr32(r620_out, 0x188, rd32(v580_in, 0x110));
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_CONTROL
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_GET_CONTROL
                && r620_out.len() == SIZE_610_PMGR_PWR_POLICY_GET_CONTROL =>
        {
            // 610 NVML reads `Requested Power Limit` (mW) at +0x1a0; the 580 GSP-RM reply
            // carries it at +0x110 (0x208 is the 580 CPU-RM fallback offset).
            zero(r620_out);
            copy(&mut r620_out[0x0c..0x10], &v580_in[0x0c..0x10]);
            wr32(r620_out, 0x1a0, rd32(v580_in, 0x110));
            Ok(())
        }
        CMD_CLK_DOMAINS_GET_INFO
            if v580_in.len() == SIZE_580_CLK_DOMAINS_GET_INFO
                && r620_out.len() == SIZE_610_CLK_DOMAINS_GET_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[..0x30], &v580_in[..0x30]);
            widen_records(
                v580_in,
                r620_out,
                CLK_DOMAIN_580,
                CLK_DOMAIN_610,
                CLK_DOMAIN_KNOWN,
            );
            Ok(())
        }
        CMD_PERF_PSTATES_GET_INFO
            if v580_in.len() == SIZE_580_PERF_PSTATES_GET_INFO
                && r620_out.len() == SIZE_610_PERF_PSTATES_GET_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[..0xc], &v580_in[..0xc]);
            widen_records(v580_in, r620_out, PSTATE_580, PSTATE_610, PSTATE_KNOWN);
            Ok(())
        }
        CMD_CLK_90B0
            if v580_in.len() == SIZE_580_CLK_90B0 && r620_out.len() == SIZE_595_CLK_90B0 =>
        {
            zero(r620_out);
            copy(&mut r620_out[..0x20], &v580_in[..0x20]);
            widen_records(
                v580_in,
                r620_out,
                CLK_90B0_RECORD_580,
                CLK_90B0_RECORD_595,
                CLK_90B0_RECORD_580.stride,
            );
            Ok(())
        }
        CMD_PERF_PSTATES_GET_STATUS
            if v580_in.len() == SIZE_580_PERF_PSTATES_GET_STATUS
                && r620_out.len() == SIZE_595_PERF_PSTATES_GET_STATUS =>
        {
            zero(r620_out);
            copy(&mut r620_out[..0xc], &v580_in[..0xc]);
            widen_records(
                v580_in,
                r620_out,
                PSTATE_STATUS_580,
                PSTATE_STATUS_595,
                PSTATE_STATUS_KNOWN,
            );
            Ok(())
        }
        CMD_PERF_PSTATES_GET_STATUS
            if v580_in.len() == SIZE_580_PERF_PSTATES_GET_STATUS
                && r620_out.len() == SIZE_610_PERF_PSTATES_GET_STATUS =>
        {
            // The Turing 580.178.04 GSP-RM reply keeps the same header block at 0x000 and
            // the same two 10-record P-state clock tables, relocated: 0x744 -> 0xc18 and
            // 0xe7c -> 0x1824 (the second copy holds the populated maxima NVML reads at
            // +0x1838 graphics, +0x1878 memory, +0x18d8 video).
            zero(r620_out);
            copy(&mut r620_out[..0x150], &v580_in[..0x150]);
            copy(
                &mut r620_out[0xc18..0xc18 + 0x144],
                &v580_in[0x744..0x744 + 0x144],
            );
            copy(
                &mut r620_out[0x1824..0x1824 + 0x144],
                &v580_in[0xe7c..0xe7c + 0x144],
            );
            Ok(())
        }
        CMD_THERMAL_DEVICE_GET_INFO
            if v580_in.len() == SIZE_580_THERMAL_DEVICE_INFO
                && thermal_device_entry(r620_out.len()).is_some() =>
        {
            let entry = thermal_device_entry(r620_out.len()).unwrap_or(THERMAL_DEVICE_ENTRY_610);
            zero(r620_out);
            copy(
                &mut r620_out[..THERMAL_DEVICE_HDR_580],
                &v580_in[..THERMAL_DEVICE_HDR_580],
            );
            let mut i = 0usize;
            while i < THERMAL_DEVICE_COUNT {
                let s = THERMAL_DEVICE_HDR_580 + i * THERMAL_DEVICE_ENTRY_580;
                let d = THERMAL_DEVICE_HDR_610 + i * entry;
                copy(
                    &mut r620_out[d..d + THERMAL_DEVICE_ENTRY_580],
                    &v580_in[s..s + THERMAL_DEVICE_ENTRY_580],
                );
                i += 1;
            }
            Ok(())
        }
        CMD_THERMAL_CHANNEL_GET_INFO
            if v580_in.len() == SIZE_580_THERMAL_CHANNEL_INFO
                && r620_out.len() == SIZE_610_THERMAL_CHANNEL_INFO =>
        {
            zero(r620_out);
            copy(
                &mut r620_out[..THERMAL_CHANNEL_HDR_580],
                &v580_in[..THERMAL_CHANNEL_HDR_580],
            );
            let mut i = 0usize;
            while i < THERMAL_CHANNEL_COUNT {
                let s = THERMAL_CHANNEL_HDR_580 + i * THERMAL_CHANNEL_ENTRY_580;
                let d = THERMAL_CHANNEL_HDR_610 + i * THERMAL_CHANNEL_ENTRY_610;
                copy(
                    &mut r620_out[d..d + THERMAL_CHANNEL_ENTRY_580],
                    &v580_in[s..s + THERMAL_CHANNEL_ENTRY_580],
                );
                i += 1;
            }
            Ok(())
        }
        CMD_BINARY_API_108
            if v580_in.len() == SIZE_580_BINAPI_108 && r620_out.len() == SIZE_620_BINAPI_108 =>
        {
            if !all_zero(&v580_in[4..]) {
                // Non-empty license table layout in R620 is not open-header verified; refuse
                // cleanly rather than corrupting unknown fields.
                return Err(status::NOT_SUPPORTED.0);
            }
            // Preserve the 4-byte leading header (bIsVgpu on Open-IOV/vGPU guests) while
            // keeping the empty licensable-feature table zeroed.
            zero(r620_out);
            copy(&mut r620_out[..4], &v580_in[..4]);
            Ok(())
        }
        _ => Err(status::INVALID_ARGUMENT.0),
    }
}

/// Execution plan for translating a 588-byte R620 `0x2080_0102` (`GPU_GET_INFO_V2`) request
/// into 0, 1, or 2 564-byte R580 RPCs. Uses a 73-bit mask (16 bytes total) so it stays in
/// registers and never causes LLVM to emit `memcpy`/`memset`.
#[derive(Clone, Copy)]
pub struct GpuInfoV2Plan {
    /// Bit `i` (0..64) is set if R620 entry `i` has `index <= 0x45` and goes to R580 GSP-RM.
    pub forwarded_lo: u64,
    /// Bit `i - 64` (64..73) is set if R620 entry `i` has `index <= 0x45`.
    pub forwarded_hi: u16,
    pub forwarded_len: u8,
    pub total_count: u8,
}

impl GpuInfoV2Plan {
    #[inline]
    fn is_forwarded(&self, orig: usize) -> bool {
        if orig < 64 {
            (self.forwarded_lo & (1u64 << orig)) != 0
        } else {
            (self.forwarded_hi & (1u16 << (orig - 64))) != 0
        }
    }

    #[inline]
    fn mark_forwarded(&mut self, orig: usize) {
        if orig < 64 {
            self.forwarded_lo |= 1u64 << orig;
        } else {
            self.forwarded_hi |= 1u16 << (orig - 64);
        }
    }
}

/// Validates a 588-byte R620 or 580-byte R610 `0x2080_0102` request and builds a [`GpuInfoV2Plan`].
#[inline(never)]
pub fn gpu_info_v2_plan(r620_in: &[u8]) -> Result<GpuInfoV2Plan, u32> {
    let (max_count, max_index, is_620) = match r620_in.len() {
        SIZE_620_GPU_GET_INFO_V2 => (GPU_INFO_V2_MAX_620, GPU_INFO_INDEX_MAX_620, true),
        SIZE_610_GPU_GET_INFO_V2 => (GPU_INFO_V2_MAX_610, GPU_INFO_INDEX_MAX_610, false),
        _ => return Err(status::INVALID_ARGUMENT.0),
    };
    let count = idx::u32(r620_in, 0) as usize;
    if count == 0 || count > max_count {
        return Err(status::INVALID_ARGUMENT.0);
    }
    let mut plan = GpuInfoV2Plan {
        forwarded_lo: 0,
        forwarded_hi: 0,
        forwarded_len: 0,
        total_count: count as u8,
    };
    let mut i = 0usize;
    while i < count {
        let idx = idx::u32(r620_in, 4 + i * 8);
        if idx > max_index {
            return Err(status::INVALID_ARGUMENT.0);
        }
        let forwarded = if is_620 {
            gpu_info_index_in_580(idx)
        } else {
            idx <= GPU_INFO_INDEX_MAX_580
        };
        if forwarded {
            plan.mark_forwarded(i);
            plan.forwarded_len += 1;
        }
        i += 1;
    }
    Ok(plan)
}

/// Packs forwarded entries `[start..end)` (at most 70 entries) into a 564-byte R580
/// `0x2080_0102` request buffer.
#[inline(never)]
pub fn gpu_info_v2_encode_batch(
    plan: &GpuInfoV2Plan,
    start: usize,
    end: usize,
    r620_in: &[u8],
    v580_out: &mut [u8],
) {
    zero(v580_out);
    let n = end.saturating_sub(start).min(GPU_INFO_V2_MAX_580);
    wr32(v580_out, 0, n as u32);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if plan.is_forwarded(orig) {
            if seen >= start && seen < start + n {
                let j = seen - start;
                let idx = idx::u32(r620_in, 4 + orig * 8);
                wr32(v580_out, 4 + j * 8, idx);
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Unpacks a 564-byte R580 `0x2080_0102` reply for forwarded entries `[start..end)` back into `r620_out`.
#[inline(never)]
pub fn gpu_info_v2_decode_batch(
    plan: &GpuInfoV2Plan,
    start: usize,
    end: usize,
    v580_in: &[u8],
    r620_out: &mut [u8],
) {
    let n = end.saturating_sub(start).min(GPU_INFO_V2_MAX_580);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if plan.is_forwarded(orig) {
            if seen >= start && seen < start + n {
                let j = seen - start;
                let data = idx::u32(v580_in, 4 + j * 8 + 4);
                wr32(r620_out, 4 + orig * 8 + 4, data);
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Answers the entries [`gpu_info_v2_plan`] did not forward, as 620's CPU-RM does: `GPU_UPTIME` is
/// `uptime_s`, every other (`0x43`, `0x46..=0x48`) `0` (`NO` on a discrete PCIe GPU running R580 GSP-RM).
#[inline(never)]
pub fn gpu_info_v2_fill_r620_only(plan: &GpuInfoV2Plan, r620_out: &mut [u8], uptime_s: u32) {
    let count = plan.total_count as usize;
    let mut i = 0usize;
    while i < count {
        if !plan.is_forwarded(i) {
            let idx = idx::u32(r620_out, 4 + i * 8);
            let data = if idx == GPU_INFO_INDEX_GPU_UPTIME {
                uptime_s
            } else {
                0
            };
            wr32(r620_out, 4 + i * 8 + 4, data);
        }
        i += 1;
    }
}

/// Execution plan for translating a pointer-embedded `0x2080_1201` (`GR_GET_INFO`, up to 63
/// entries in R620) into 0, 1, or 2 inline `0x2080_1228` (`GR_GET_INFO_V2`, 488 B, up to 58
/// entries in 580) RPCs. Uses a 64-bit mask (16 bytes total) to avoid `memcpy`/`memset`.
#[derive(Clone, Copy)]
pub struct GrInfoPlan {
    pub forwarded_mask: u64,
    pub forwarded_len: u8,
    pub total_count: u8,
}

/// Validates a `0x2080_1201` (`GR_GET_INFO`) nested list (up to 63 entries) and builds a [`GrInfoPlan`].
#[inline(never)]
pub fn gr_info_plan(count: usize, nested: &[u8]) -> Result<GrInfoPlan, u32> {
    if count == 0 || count > GR_INFO_MAX_620 || nested.len() < count * 8 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    let mut plan = GrInfoPlan {
        forwarded_mask: 0,
        forwarded_len: 0,
        total_count: count as u8,
    };
    let mut i = 0usize;
    while i < count {
        let idx = idx::u32(nested, i * 8);
        if idx > GR_INFO_INDEX_MAX_620 {
            return Err(status::INVALID_ARGUMENT.0);
        }
        if idx <= GR_INFO_INDEX_MAX_580 {
            plan.forwarded_mask |= 1u64 << i;
            plan.forwarded_len += 1;
        }
        i += 1;
    }
    Ok(plan)
}

/// Packs forwarded entries `[start..end)` (at most 58) plus `grRouteInfo` into a 488-byte
/// `0x2080_1228` (`GR_GET_INFO_V2`) buffer.
#[inline(never)]
pub fn gr_info_encode_batch(
    plan: &GrInfoPlan,
    start: usize,
    end: usize,
    nested: &[u8],
    route_info: &[u8],
    v2_out: &mut [u8],
) {
    zero(v2_out);
    let n = end.saturating_sub(start).min(GR_INFO_MAX_580);
    wr32(v2_out, 0, n as u32);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if (plan.forwarded_mask & (1u64 << orig)) != 0 {
            if seen >= start && seen < start + n {
                let j = seen - start;
                wr32(v2_out, 4 + j * 8, idx::u32(nested, orig * 8));
            }
            seen += 1;
        }
        orig += 1;
    }
    copy(&mut v2_out[472..488], &route_info[..16]);
}

/// Unpacks a 488-byte `0x2080_1228` reply for `[start..end)` back into `nested`.
#[inline(never)]
pub fn gr_info_decode_batch(
    plan: &GrInfoPlan,
    start: usize,
    end: usize,
    v2_in: &[u8],
    nested: &mut [u8],
) {
    let n = end.saturating_sub(start).min(GR_INFO_MAX_580);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if (plan.forwarded_mask & (1u64 << orig)) != 0 {
            if seen >= start && seen < start + n {
                let j = seen - start;
                wr32(nested, orig * 8 + 4, idx::u32(v2_in, 4 + j * 8 + 4));
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Fills `data = 0` for R620-only `GR_GET_INFO` indices (`0x3a..=0x3e`) in `nested`.
#[inline(never)]
pub fn gr_info_fill_r620_only(plan: &GrInfoPlan, nested: &mut [u8]) {
    let total = plan.total_count as usize;
    let mut i = 0usize;
    while i < total {
        let idx = idx::u32(nested, i * 8);
        if idx > GR_INFO_INDEX_MAX_580 && idx <= GR_INFO_INDEX_MAX_620 {
            wr32(nested, i * 8 + 4, 0);
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    /// 620 GSP-RM's `0x9096_0106` answers from 580 GSP-RM's: DEPTH `(1, 2)`, an unknown type `(0, 0)`, COLOR and
    /// STENCIL unchanged; a short buffer is left alone.
    #[test]
    fn zbc_table_size_follows_the_620_firmware() {
        let size = |start: u32, end: u32, table: u32| {
            let mut p = [0u8; 12];
            wr32(&mut p, 0, start);
            wr32(&mut p, 4, end);
            wr32(&mut p, 8, table);
            zbc_table_size_reply_r620(&mut p);
            (rd32(&p, 0), rd32(&p, 4), rd32(&p, 8))
        };
        assert_eq!(size(1, 30, 1), (1, 30, 1));
        assert_eq!(size(1, 15, 2), (1, 2, 2));
        assert_eq!(size(1, 15, 3), (1, 15, 3));
        assert_eq!(size(1, 15, 0), (0, 0, 0));
        assert_eq!(size(1, 15, 7), (0, 0, 7));
        let mut short = [0xa5u8; 11];
        zbc_table_size_reply_r620(&mut short);
        assert_eq!(short, [0xa5u8; 11]);
    }

    /// Stock 595.112.07 replies on a GTX 1650 Mobile without a fan (#2264).
    #[test]
    fn r595_fan_and_power_policy_replies_match_the_stock_capture() {
        let info = CMD_PMGR_PWR_POLICY_GET_INFO;
        assert_eq!(target_580_size(info, 8_632), Some(8_620));
        let mut v580 = vec![0xffu8; SIZE_580_PMGR_PWR_POLICY_INFO];
        encode_single_req(info, &[0u8; SIZE_595_PMGR_PWR_POLICY_INFO], &mut v580).unwrap();
        assert!(v580.iter().all(|&b| b == 0));
        for (at, value) in [
            (0x00, 0x130),
            (0x04, 0xe087),
            (0x08, 0xe001),
            (0x10, 0x86),
            (0x228, 1_000),
            (0x22c, 50_000),
            (0x230, 50_000),
            (0x217c, 0x7fff_ffff),
        ] {
            wr32(&mut v580, at, value);
        }
        let mut out = vec![0xffu8; SIZE_595_PMGR_PWR_POLICY_INFO];
        decode_single_reply(info, &v580, &mut out).unwrap();
        assert_eq!(out[..SIZE_580_PMGR_PWR_POLICY_INFO], v580[..]);
        assert_eq!(rd32(&out, 0x21ac), 0xe087);
        assert_eq!(rd32(&out, 0x21b0), 0xe001);
        assert_eq!(rd32(&out, 0x21b4), 0x86);

        let control = CMD_PMGR_PWR_POLICY_GET_CONTROL;
        assert_eq!(target_580_size(control, 6_356), Some(4_432));
        let mut req = vec![0u8; SIZE_595_PMGR_PWR_POLICY_GET_CONTROL];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_POLICY_GET_CONTROL];
        wr32(&mut req, 0x10, 2);
        assert_eq!(
            encode_single_req(control, &req, &mut v580),
            Err(status::NOT_SUPPORTED.0)
        );
        wr32(&mut req, 0x10, 4);
        encode_single_req(control, &req, &mut v580).unwrap();
        assert_eq!(rd32(&v580, 0x10), 4);
        wr32(&mut v580, 0x0c, 0xff);
        wr32(&mut v580, 0x110, 50_000);
        let mut out = vec![0xffu8; SIZE_595_PMGR_PWR_POLICY_GET_CONTROL];
        decode_single_reply(control, &v580, &mut out).unwrap();
        let mut stock = vec![0u8; SIZE_595_PMGR_PWR_POLICY_GET_CONTROL];
        wr32(&mut stock, 0x0c, 0xff);
        wr32(&mut stock, 0x10, 4);
        wr32(&mut stock, 0x188, 50_000);
        assert_eq!(out, stock);

        let fan = CMD_FAN_COOLER_GET_INFO;
        assert_eq!(target_580_size(fan, 596), Some(528));
        let mut v580 = vec![0u8; SIZE_580_FAN_COOLER_INFO];
        encode_single_req(fan, &[0u8; SIZE_595_FAN_COOLER_INFO], &mut v580).unwrap();
        wr32(&mut v580, 0x00, 0xff);
        let mut out = vec![0xffu8; SIZE_595_FAN_COOLER_INFO];
        decode_single_reply(fan, &v580, &mut out).unwrap();
        assert!(out.iter().all(|&b| b == 0));
        // Stock 580.178.04 and 595.112.07 replies on a Quadro RTX 6000, which has one fan.
        let entry = [0x47, 0x0d02_0102, 0x1000, 0x0a, 27_000, 0x60, 5_000];
        for (at, value) in [(0x04, 1), (0x08, 1), (0x0c, 0xffff_ff00), (0x10, 2)] {
            wr32(&mut v580, at, value);
        }
        let mut stock = vec![0u8; SIZE_595_FAN_COOLER_INFO];
        for (at, value) in [(0, 1), (0x04, 1), (0x0c, 1), (0x10, 0xffff_ff00), (0x14, 3)] {
            wr32(&mut stock, at, value);
        }
        for (i, value) in entry.into_iter().enumerate() {
            wr32(&mut v580, 0x14 + 4 * i, value);
            wr32(&mut stock, 0x1c + 4 * i, value);
        }
        decode_single_reply(fan, &v580, &mut out).unwrap();
        assert_eq!(out, stock);
        // Another cooler type: refused, its 595 number is not known.
        wr32(&mut v580, 0x10, 1);
        assert_eq!(
            decode_single_reply(fan, &v580, &mut out),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    /// Stock 580.178.04 and 595.112.07 replies on a Quadro RTX 6000, which has one fan.
    #[test]
    fn r595_fan_control_reply_matches_the_stock_capture() {
        let cmd = CMD_FAN_COOLER_GET_CONTROL;
        assert_eq!(target_580_size(cmd, 980), Some(912));
        assert_eq!(target_580_size(cmd, 912), None);

        let mut req = vec![0u8; SIZE_595_FAN_COOLER_CONTROL];
        wr32(&mut req, 0x0c, 1);
        let mut v580 = vec![0u8; SIZE_580_FAN_COOLER_CONTROL];
        encode_single_req(cmd, &req, &mut v580).unwrap();
        assert_eq!(v580, reply(SIZE_580_FAN_COOLER_CONTROL, &[(0x08, 1)]));

        let v580 = reply(
            SIZE_580_FAN_COOLER_CONTROL,
            &[
                (0x00, 0xff),
                (0x04, 1),
                (0x08, 1),
                (0x10, 2),
                (0x14, 1_200),
                (0x18, 3_600),
                (0x24, 0x4ccd),
                (0x28, 0x1_0000),
                (0x34, 0x1_0000),
                (0x38, 0xb85),
            ],
        );
        let stock = reply(
            SIZE_595_FAN_COOLER_CONTROL,
            &[
                (0x00, 1),
                (0x04, 1),
                (0x0c, 1),
                (0x14, 3),
                (0x1c, 1_200),
                (0x20, 3_600),
                (0x2c, 0x4ccd),
                (0x30, 0x1_0000),
                (0x3c, 0x1_0000),
                (0x40, 0xb85),
            ],
        );
        let mut out = vec![0xffu8; SIZE_595_FAN_COOLER_CONTROL];
        decode_single_reply(cmd, &v580, &mut out).unwrap();
        assert_eq!(out, stock);

        // The last record ends with the buffer in both layouts.
        let mut last = reply(
            SIZE_580_FAN_COOLER_CONTROL,
            &[(0x08, 1 << 15), (0x10 + 15 * 56, 2), (908, 7)],
        );
        decode_single_reply(cmd, &last, &mut out).unwrap();
        assert_eq!(rd32(&out, 0x14 + 15 * 60), 3);
        assert_eq!(rd32(&out, 976), 7);
        // Another cooler type: refused, its 595 number is not known.
        wr32(&mut last, 0x10 + 15 * 56, 1);
        assert_eq!(
            decode_single_reply(cmd, &last, &mut out),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    include!("r595_reply_vectors.rs");

    fn reply(size: usize, words: &[(usize, u32)]) -> std::vec::Vec<u8> {
        let mut out = vec![0u8; size];
        for &(at, value) in words {
            wr32(&mut out, at, value);
        }
        out
    }

    /// These replies were recorded equal in state on both drivers (the P-state status follows the
    /// boost limit, so its pair is of moments with the same one): the stock 595 reply is what the
    /// 580 one of the same card must turn into, byte for byte.
    #[test]
    fn r595_clock_domain_and_pstate_replies_match_stock() {
        for (cmd, size_580, size_595, words_580, words_595) in [
            (
                CMD_CLK_DOMAINS_GET_INFO,
                SIZE_580_CLK_DOMAINS_GET_INFO,
                SIZE_610_CLK_DOMAINS_GET_INFO,
                CLK_DOMAINS_580,
                CLK_DOMAINS_595,
            ),
            (
                CMD_PERF_PSTATES_GET_INFO,
                SIZE_580_PERF_PSTATES_GET_INFO,
                SIZE_610_PERF_PSTATES_GET_INFO,
                PSTATES_INFO_580,
                PSTATES_INFO_595,
            ),
            (
                CMD_CLK_90B0,
                SIZE_580_CLK_90B0,
                SIZE_595_CLK_90B0,
                CLK_90B0_580,
                CLK_90B0_595,
            ),
            (
                CMD_PERF_PSTATES_GET_STATUS,
                SIZE_580_PERF_PSTATES_GET_STATUS,
                SIZE_595_PERF_PSTATES_GET_STATUS,
                PSTATES_STATUS_580,
                PSTATES_STATUS_595,
            ),
        ] {
            assert_eq!(target_580_size(cmd, size_595), Some(size_580));
            let mut out = vec![0xffu8; size_595];
            decode_single_reply(cmd, &reply(size_580, words_580), &mut out).unwrap();
            assert_eq!(out, reply(size_595, words_595));
        }
    }

    /// The request's P-state mask (0x5b on a TU102) reaches GSP-RM.
    #[test]
    fn r595_pstate_status_request_keeps_the_mask() {
        let mut req = vec![0u8; SIZE_595_PERF_PSTATES_GET_STATUS];
        wr32(&mut req, 4, 0x5b);
        let mut v580 = vec![0u8; SIZE_580_PERF_PSTATES_GET_STATUS];
        encode_single_req(CMD_PERF_PSTATES_GET_STATUS, &req, &mut v580).unwrap();
        assert_eq!(rd32(&v580, 4), 0x5b);
    }

    #[test]
    fn r595_power_status_reply_fills_what_stock_fills() {
        let cmd = CMD_PMGR_PWR_MONITOR_GET_STATUS;
        let v580 = reply(SIZE_580_PMGR_PWR_MONITOR_GET_STATUS, POWER_STATUS_580);
        let mut out = vec![0xffu8; SIZE_610_PMGR_PWR_MONITOR_GET_STATUS];
        decode_single_reply(cmd, &v580, &mut out).unwrap();
        // The two recordings are of different moments: the same words are populated.
        let filled: std::vec::Vec<usize> = (0..out.len())
            .step_by(4)
            .filter(|&at| rd32(&out, at) != 0)
            .collect();
        let stock: std::vec::Vec<usize> = POWER_STATUS_595.iter().map(|&(at, _)| at).collect();
        assert_eq!(filled, stock);
        assert_eq!(rd32(&out, 0x24), rd32(&v580, 0x08));
        // Channel 1: energy, power, voltage, at the same place in its record.
        for field in [0x10, 0x18, 0x20] {
            assert_eq!(rd32(&out, 0x280 + field), rd32(&v580, 0x210 + field));
        }
        // Channel 19, the last one this card has.
        assert_eq!(rd32(&out, 0x2cb4), rd32(&v580, 0x265c));
    }

    #[test]
    fn r595_replies_leave_words_of_unknown_place_zero() {
        for (cmd, size_580, size_595, at) in [
            (CMD_CLK_DOMAINS_GET_INFO, 10_800, 12_336, 0x30 + 0x50),
            (CMD_PERF_PSTATES_GET_INFO, 14_988, 17_676, 0xc + 0x12c),
            (CMD_PMGR_PWR_MONITOR_GET_STATUS, 16_916, 79_936, 0xc + 0x60),
            (CMD_PMGR_PWR_MONITOR_GET_STATUS, 16_916, 79_936, 0x4090),
            (CMD_PERF_PSTATES_GET_STATUS, 19_724, 23_180, 0xc + 0x144),
        ] {
            let mut v580 = vec![0u8; size_580];
            wr32(&mut v580, at, 1);
            let mut out = vec![0xffu8; size_595];
            decode_single_reply(cmd, &v580, &mut out).unwrap();
            assert!(out.iter().all(|&b| b == 0), "{cmd:#x} +{at:#x}");
        }
    }

    #[test]
    fn channel_alloc_shifts_handle_vaspace_and_userd_fields() {
        // Fill the 376-byte R620 struct with a distinct byte per offset so any shift shows up.
        let mut r620 = [0u8; SIZE_620_CHANNEL_ALLOC];
        for (off, b) in r620.iter_mut().enumerate() {
            *b = (off & 0xff) as u8;
        }
        wr32(&mut r620, 0x00, 0x4e4d_0001); // hObjectError (same offset in both)
        wr32(&mut r620, 0x14, 0x0020_0510); // flags
        wr32(&mut r620, CHANNEL_VASPACE, 0x0000_0000); // pointer-based VA space unset
        wr32(&mut r620, CHANNEL_620_HANDLE_VASPACE, 0x90f1_0007); // handle-based VA space
        wr32(&mut r620, CHANNEL_620_USERD_HANDLES, 0x4e4d_00a1);
        wr32(&mut r620, CHANNEL_620_USERD_OFFSETS, 0x0000_0400);
        wr32(&mut r620, CHANNEL_620_USERD_OFFSETS + 4, 0);
        wr32(&mut r620, 0x88, 4); // engineType GR0
        wr32(&mut r620, CHANNEL_620_CID, 0xdead_0000); // caller's stale cid
        wr32(&mut r620, 0x94, 0x4e4d_00e1); // hObjectEccError
        wr32(&mut r620, 0x98, 0x0000_1234); // instanceMem.base lo
        wr32(&mut r620, 0x170, 0x0000_00aa); // tpcConfigID

        let mut v580 = [0u8; SIZE_580_CHANNEL_ALLOC];
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();

        // Unshifted prefix.
        assert_eq!(idx::u32(&v580, 0x00), 0x4e4d_0001);
        assert_eq!(idx::u32(&v580, 0x14), 0x0020_0510);
        // The handle-based VA space fills the single R580 field.
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0x90f1_0007);
        // The USERD handle R620 wrote at +0x24 is what `gsp_route::channel`'s +0x20 read needs.
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_HANDLES), 0x4e4d_00a1);
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_OFFSETS), 0x0000_0400);
        assert_eq!(idx::u32(&v580, 0x80), 4);
        assert_eq!(idx::u32(&v580, CHANNEL_580_CID), 0xdead_0000);
        assert_eq!(idx::u32(&v580, 0x8c), 0x4e4d_00e1);
        assert_eq!(idx::u32(&v580, 0x90), 0x0000_1234);
        assert_eq!(idx::u32(&v580, 0x168), 0x0000_00aa);
        // R580 has no `tpcConfigID` follow-on and no `hHandleVASpace`: the tail padding stays 0.
        assert_eq!(idx::u32(&v580, 0x16c), 0);

        // A caller that named the pointer-based VA space keeps it.
        wr32(&mut r620, 0x00, 0);
        wr32(&mut r620, CHANNEL_VASPACE, 0x90f1_0009);
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0x90f1_0009);

        // Both unset stays 0 (the kernel then supplies its own device VA space).
        wr32(&mut r620, CHANNEL_VASPACE, 0);
        wr32(&mut r620, CHANNEL_620_HANDLE_VASPACE, 0);
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0);

        // A short buffer is refused instead of read out of bounds.
        assert_eq!(
            channel_alloc_r620_to_580(&r620[..CHANNEL_620_USERD_OFFSETS], &mut v580).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
        assert_eq!(
            channel_alloc_r620_to_580(&r620, &mut v580[..SIZE_580_CHANNEL_ALLOC - 1]).err(),
            Some(status::INVALID_ARGUMENT.0)
        );

        // A 0x170-byte source (R620 struct read without its 4-byte `tpcConfigID` tail) still
        // carries every field that translates.
        assert_eq!(channel_alloc_r620_to_580(&r620[..0x170], &mut v580), Ok(()));
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_HANDLES), 0x4e4d_00a1);
        assert_eq!(idx::u32(&v580, 0x80), 4);
        assert_eq!(idx::u32(&v580, 0x90), 0x0000_1234);

        // `cid` returned by R580 GSP-RM at +0x84 maps back to R620 +0x8c without disturbing +0x84.
        wr32(&mut v580, CHANNEL_580_CID, 0x0000_002a);
        wr32(&mut r620, CHANNEL_580_CID, 0xdead_beef);
        wr32(&mut r620, CHANNEL_620_CID, 0);
        assert_eq!(channel_alloc_580_cid_to_r620(&v580, &mut r620), Ok(()));
        assert_eq!(idx::u32(&r620, CHANNEL_620_CID), 0x0000_002a);
        assert_eq!(idx::u32(&r620, CHANNEL_580_CID), 0xdead_beef);
        assert!(is_channel_alloc_class(0xc56f));
        assert!(is_channel_alloc_class(0xca6f));
        assert!(!is_channel_alloc_class(0x2080));
        assert!(!is_channel_alloc_class(0xa06c));
    }

    #[test]
    fn target_size_matches_only_r620_resized_controls() {
        assert_eq!(target_580_size(CMD_DISP_SYSTEM_GET_ACTIVE, 20), Some(16));
        assert_eq!(target_580_size(CMD_DISP_SYSTEM_GET_ACTIVE, 16), None);
        assert_eq!(target_580_size(CMD_DISP_DP_GET_CAPS, 64), Some(60));
        assert_eq!(target_580_size(CMD_DISP_DP_GET_CAPS, 60), None);
        assert_eq!(target_580_size(CMD_GPU_GET_INFO_V2, 588), Some(564));
        assert_eq!(target_580_size(CMD_GPU_GET_INFO_V2, 564), None);
        assert_eq!(target_580_size(CMD_GPU_GET_NAME_STRING, 68), Some(132));
        assert_eq!(target_580_size(CMD_GPU_GET_NAME_STRING, 132), None);
        assert_eq!(
            target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_824),
            Some(1_464)
        );
        assert_eq!(target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_464), None);
        assert_eq!(target_580_size(CMD_GPU_GET_SKYLINE_INFO, 688), Some(220));
        assert_eq!(
            target_580_size(CMD_GR_GET_GLOBAL_SM_ORDER, 10_264),
            Some(9_240)
        );
        assert_eq!(target_580_size(CMD_NVLINK_GET_STATUS, 27_704), Some(13_344));
        assert_eq!(target_580_size(CMD_BINARY_API_108, 1_376), Some(992));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_INFO, 1_432), Some(528));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_INFO, 528), None);
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_STATUS, 844), Some(776));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_STATUS, 776), None);
        assert_eq!(
            target_580_size(CMD_THERMAL_DEVICE_GET_INFO, SIZE_610_THERMAL_DEVICE_INFO),
            Some(SIZE_580_THERMAL_DEVICE_INFO)
        );
        assert_eq!(
            target_580_size(CMD_THERMAL_DEVICE_GET_INFO, SIZE_580_THERMAL_DEVICE_INFO),
            None
        );
        assert_eq!(
            target_580_size(CMD_THERMAL_CHANNEL_GET_INFO, SIZE_610_THERMAL_CHANNEL_INFO),
            Some(SIZE_580_THERMAL_CHANNEL_INFO)
        );
        assert_eq!(
            target_580_size(CMD_THERMAL_CHANNEL_GET_INFO, SIZE_580_THERMAL_CHANNEL_INFO),
            None
        );
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, 20_512),
            Some(8_620)
        );
        assert_eq!(target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, 8_620), None);
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_MONITOR_GET_INFO, 54_352),
            Some(11_680)
        );
        assert_eq!(target_580_size(CMD_PMGR_PWR_MONITOR_GET_INFO, 11_680), None);
        assert!(!is_unsupported_r620_control_on_580(0x2080_a612, 54_352));
        // R595 sizes (595.112.07 SDK headers, libcuda paramsSize immediates).
        assert_eq!(
            target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_664),
            Some(1_464)
        );
        assert_eq!(target_580_size(CMD_GPU_GET_SKYLINE_INFO, 400), Some(220));
        assert_eq!(target_580_size(CMD_NVLINK_GET_STATUS, 13_864), Some(13_344));
        assert!(!is_unsupported_r620_control_on_580(0x2080_a612, 11_680));
        assert!(!is_unsupported_r620_control_on_580(0x2080_0102, 54_352));
    }

    #[test]
    fn disp_system_get_active_roundtrip_and_clears_stale_sor() {
        let mut r620 = [0xffu8; SIZE_620_DISP_GET_ACTIVE];
        wr32(&mut r620, 0, 0);
        wr32(&mut r620, 4, 3);
        wr32(&mut r620, 8, 1);
        wr32(&mut r620, 12, 0);

        let mut v580 = [0u8; SIZE_580_DISP_GET_ACTIVE];
        encode_single_req(CMD_DISP_SYSTEM_GET_ACTIVE, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 4), 3);
        assert_eq!(idx::u32(&v580, 8), 1);

        wr32(&mut v580, 12, 0x400);
        decode_single_reply(CMD_DISP_SYSTEM_GET_ACTIVE, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 12), 0x400);
        assert_eq!(idx::u32(&r620, 16), 0);
    }

    #[test]
    fn disp_dp_get_caps_roundtrip_shifts_tunneling_and_dsc() {
        let mut r620 = [0xeeu8; SIZE_620_DISP_DP_GET_CAPS];
        wr32(&mut r620, 0x00, 0);
        wr32(&mut r620, 0x04, 2); // sorIndex

        let mut v580 = [0xaa_u8; SIZE_580_DISP_DP_GET_CAPS];
        encode_single_req(CMD_DISP_DP_GET_CAPS, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 0x00), 0);
        assert_eq!(idx::u32(&v580, 0x04), 2);
        assert!(v580[8..].iter().all(|&b| b == 0));

        // Populate 580 reply: HBR3 (4), DP 1.4 (0x3), UHBR mask 0, bools through +0x1f, DSC (+0x20..+0x3c).
        wr32(&mut v580, 0x08, 4);
        wr32(&mut v580, 0x0c, 0x3);
        wr32(&mut v580, 0x10, 0x0);
        v580[0x14] = 1; // bIsMultistreamSupported
        v580[0x19] = 1; // bFECSupported
        v580[0x1e] = 1; // bAvoidHBR3
        v580[0x1f] = 1; // bIsDpTunnelingHwBugWarEnabled -> shifts to +0x20 in 620
        v580[0x20] = 1; // DSC.bDscSupported -> shifts to +0x24 in 620
        wr32(&mut v580, 0x24, 0x0f); // DSC.encoderColorFormatMask -> +0x28
        wr32(&mut v580, 0x38, 12); // DSC.lineBufferBitDepth -> +0x3c

        decode_single_reply(CMD_DISP_DP_GET_CAPS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0x00), 0);
        assert_eq!(idx::u32(&r620, 0x04), 2);
        assert_eq!(idx::u32(&r620, 0x08), 4);
        assert_eq!(idx::u32(&r620, 0x0c), 0x3);
        assert_eq!(idx::u32(&r620, 0x10), 0x0);
        assert_eq!(r620[0x14], 1);
        assert_eq!(r620[0x19], 1);
        assert_eq!(r620[0x1e], 1);
        assert_eq!(r620[0x1f], 0); // bPollingEnabledForDpMstDetection (new in 620)
        assert_eq!(r620[0x20], 1); // bIsDpTunnelingHwBugWarEnabled
        assert_eq!(r620[0x21], 0); // bIsInternalDpTunnelingSupported (new in 620)
        assert_eq!(&r620[0x22..0x24], &[0, 0]); // pad before DSC
        assert_eq!(r620[0x24], 1); // DSC.bDscSupported
        assert_eq!(idx::u32(&r620, 0x28), 0x0f); // DSC.encoderColorFormatMask
        assert_eq!(idx::u32(&r620, 0x3c), 12); // DSC.lineBufferBitDepth
    }

    #[test]
    fn gpu_name_string_translates_ascii_and_preserves_flags() {
        let mut r620 = [0xaa_u8; SIZE_620_GPU_GET_NAME];
        wr32(&mut r620, 0, 0);

        let mut v580 = [0xff_u8; SIZE_580_GPU_GET_NAME];
        encode_single_req(CMD_GPU_GET_NAME_STRING, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 0), 0);

        let name = b"NVIDIA RTX A4500\0";
        v580[4..4 + name.len()].copy_from_slice(name);
        decode_single_reply(CMD_GPU_GET_NAME_STRING, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0);
        assert!(r620[4..].starts_with(name));
    }

    #[test]
    fn gpu_ecc_status_expands_36_to_45_units_and_preserves_tail() {
        let mut r620 = vec![0u8; SIZE_620_GPU_ECC_STATUS];
        wr32(&mut r620, ECC_UNITS_BYTES_620 + 4, 1); // flags
        wr32(&mut r620, ECC_UNITS_BYTES_620 + 8, 0x1234_5678); // grRouteInfo

        let mut v580 = vec![0u8; SIZE_580_GPU_ECC_STATUS];
        encode_single_req(CMD_GPU_QUERY_ECC_STATUS, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, ECC_UNITS_BYTES_580 + 4), 1);
        assert_eq!(idx::u32(&v580, ECC_UNITS_BYTES_580 + 8), 0x1234_5678);

        wr32(&mut v580, 0, 0x0001_0101); // unit 0 enabled/scrub/supported
        wr32(&mut v580, 35 * 40, 0x0001_0001); // unit 35
        v580[ECC_UNITS_BYTES_580] = 1; // bFatalPoisonError
        v580[ECC_UNITS_BYTES_580 + 1] = 2; // uncorrectableError

        decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0x0001_0101);
        assert_eq!(idx::u32(&r620, 35 * 40), 0x0001_0001);
        assert!(r620[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_620]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(r620[ECC_UNITS_BYTES_620], 1);
        assert_eq!(r620[ECC_UNITS_BYTES_620 + 1], 2);
        assert_eq!(idx::u32(&r620, ECC_UNITS_BYTES_620 + 4), 1);
        assert_eq!(idx::u32(&r620, ECC_UNITS_BYTES_620 + 8), 0x1234_5678);
    }

    #[test]
    fn r595_ecc_status_expands_36_to_41_units_and_preserves_tail() {
        let mut r595 = vec![0u8; SIZE_595_GPU_ECC_STATUS];
        wr32(&mut r595, ECC_UNITS_BYTES_595 + 4, 1); // flags
        wr32(&mut r595, ECC_UNITS_BYTES_595 + 8, 0x1234_5678); // grRouteInfo
        let mut v580 = vec![0u8; SIZE_580_GPU_ECC_STATUS];
        encode_single_req(CMD_GPU_QUERY_ECC_STATUS, &r595, &mut v580).unwrap();
        assert_eq!(rd32(&v580, ECC_UNITS_BYTES_580 + 4), 1);
        assert_eq!(rd32(&v580, ECC_UNITS_BYTES_580 + 8), 0x1234_5678);

        wr32(&mut v580, 35 * 40, 0x0001_0001);
        v580[ECC_UNITS_BYTES_580 + 1] = 2; // uncorrectableError
        r595.fill(0xee);
        decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r595).unwrap();
        assert_eq!(rd32(&r595, 35 * 40), 0x0001_0001);
        assert!(r595[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_595]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(r595[ECC_UNITS_BYTES_595 + 1], 2);
        assert_eq!(rd32(&r595, ECC_UNITS_BYTES_595 + 8), 0x1234_5678);
        // a size of neither generation is refused
        assert!(decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r595[..1_600]).is_err());
    }

    #[test]
    fn r595_skyline_info_widens_vgpc_sizes_to_32() {
        let mut r595 = vec![0xee_u8; SIZE_595_SKYLINE_INFO];
        let mut v580 = vec![0u8; SIZE_580_SKYLINE_INFO];
        encode_single_req(CMD_GPU_GET_SKYLINE_INFO, &r595, &mut v580).unwrap();
        for j in 0..12 {
            v580[8 * 24 + j] = (0x80 + j) as u8;
        }
        wr32(&mut v580, 8 * 24 + 12, 0x5555_6666);
        wr32(&mut v580, 8 * 24 + 20, 0x7777_8888);
        wr32(&mut v580, 216, 9);
        decode_single_reply(CMD_GPU_GET_SKYLINE_INFO, &v580, &mut r595).unwrap();
        assert_eq!(r595[8 * 44], 0x80);
        assert_eq!(r595[8 * 44 + 11], 0x8b);
        assert!(r595[8 * 44 + 12..8 * 44 + 32].iter().all(|&b| b == 0));
        assert_eq!(rd32(&r595, 8 * 44 + 32), 0x5555_6666); // singletonVgpcMask
        assert_eq!(rd32(&r595, 8 * 44 + 40), 0x7777_8888); // computeSizeFlag
        assert_eq!(rd32(&r595, 396), 9); // validEntries
    }

    #[test]
    fn r595_nvlink_status_appends_nvlpw_idx_per_link() {
        let mut r595 = vec![0u8; SIZE_595_NVLINK_STATUS];
        r595[24] = 1; // bSublinkStateInst
        let mut v580 = vec![0u8; SIZE_580_NVLINK_STATUS];
        encode_single_req(CMD_NVLINK_GET_STATUS, &r595, &mut v580).unwrap();
        assert_eq!(v580[24], 1);

        wr32(&mut v580, 0, 0x0f);
        v580[8] = 1; // lenMasks
        wr32(&mut v580, 16, 0x0f);
        v580[25] = 1; // bNvleModeEnabled
        let last = NVLINK_LINKS_OFFSET_580 + 63 * NVLINK_LINK_INFO_580;
        wr32(
            &mut v580,
            NVLINK_LINKS_OFFSET_580 + NVLINK_LINK_INFO_580,
            0x2290,
        );
        wr32(&mut v580, last + 204, 0x3344_5566); // last word of link 63
        r595.fill(0xee);
        decode_single_reply(CMD_NVLINK_GET_STATUS, &v580, &mut r595).unwrap();
        assert_eq!(rd32(&r595, 0), 0x0f);
        assert_eq!(r595[8], 1); // 595 MAX_MASK_SIZE is still 1
        assert_eq!(rd32(&r595, 16), 0x0f);
        assert_eq!(r595[24], 1);
        assert_eq!(r595[25], 1);
        assert_eq!(rd32(&r595, 32 + 216), 0x2290);
        assert_eq!(rd32(&r595, 32 + 216 + 208), 0); // link 1 nvlpwIdx
        assert_eq!(rd32(&r595, 32 + 63 * 216 + 204), 0x3344_5566);
        assert!(r595[13_856..].iter().all(|&b| b == 0)); // enabledNvlpwMask
    }

    #[test]
    fn skyline_info_expands_9_entries_from_24_to_76_bytes() {
        let mut r620 = vec![0xee_u8; SIZE_620_SKYLINE_INFO];
        let mut v580 = vec![0u8; SIZE_580_SKYLINE_INFO];
        encode_single_req(CMD_GPU_GET_SKYLINE_INFO, &r620, &mut v580).unwrap();

        // Populate entry 0 and entry 8 in 580 layout.
        for j in 0..12 {
            v580[j] = (j + 1) as u8;
            v580[8 * 24 + j] = (0x80 + j) as u8;
        }
        wr32(&mut v580, 12, 0x1111_2222);
        wr32(&mut v580, 16, 4);
        wr32(&mut v580, 20, 0x3333_4444);
        wr32(&mut v580, 8 * 24 + 12, 0x5555_6666);
        wr32(&mut v580, 8 * 24 + 16, 7);
        wr32(&mut v580, 8 * 24 + 20, 0x7777_8888);
        wr32(&mut v580, 216, 9);

        decode_single_reply(CMD_GPU_GET_SKYLINE_INFO, &v580, &mut r620).unwrap();
        assert_eq!(&r620[0..12], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert!(r620[12..64].iter().all(|&b| b == 0));
        assert_eq!(idx::u32(&r620, 64), 0x1111_2222);
        assert_eq!(idx::u32(&r620, 68), 4);
        assert_eq!(idx::u32(&r620, 72), 0x3333_4444);
        assert_eq!(idx::u32(&r620, 8 * 76 + 64), 0x5555_6666);
        assert_eq!(idx::u32(&r620, 8 * 76 + 68), 7);
        assert_eq!(idx::u32(&r620, 8 * 76 + 72), 0x7777_8888);
        assert_eq!(idx::u32(&r620, 684), 9);
    }

    #[test]
    fn global_sm_order_inserts_virtual_dpc_id_and_preserves_route_info() {
        let mut r620 = vec![0u8; SIZE_620_GLOBAL_SM_ORDER];
        // Write a recognizable 16-byte grRouteInfo at 0x2808.
        wr32(&mut r620, SM_ORDER_ROUTE_OFFSET_620, 0xdead_beef);
        wr32(&mut r620, SM_ORDER_ROUTE_OFFSET_620 + 8, 0xcafe_babe);

        let mut v580 = vec![0u8; SIZE_580_GLOBAL_SM_ORDER];
        encode_single_req(CMD_GR_GET_GLOBAL_SM_ORDER, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, SM_ORDER_ROUTE_OFFSET_580), 0xdead_beef);
        assert_eq!(idx::u32(&v580, SM_ORDER_ROUTE_OFFSET_580 + 8), 0xcafe_babe);

        // Fill SM 0 and SM 511 in 580 layout (9 u16s per entry).
        let sm0: [u16; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        for (k, w) in sm0.iter().enumerate() {
            v580[k * 2..k * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        let sm511: [u16; 9] = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        for (k, w) in sm511.iter().enumerate() {
            let off = 511 * 18 + k * 2;
            v580[off..off + 2].copy_from_slice(&w.to_le_bytes());
        }
        v580[SM_ORDER_TAIL_580..SM_ORDER_TAIL_580 + 2].copy_from_slice(&56u16.to_le_bytes());
        v580[SM_ORDER_TAIL_580 + 2..SM_ORDER_TAIL_580 + 4].copy_from_slice(&28u16.to_le_bytes());

        decode_single_reply(CMD_GR_GET_GLOBAL_SM_ORDER, &v580, &mut r620).unwrap();
        let read_u16 = |buf: &[u8], off: usize| u16::from_le_bytes([buf[off], buf[off + 1]]);
        // Expected 620 layout: [gpc, localTpc, localSm, globalTpc, virtualGpc, 0 (virtualDpcId), migTpc, ugpu, physCpc, virtTpc]
        assert_eq!(
            (0..10)
                .map(|k| read_u16(&r620, k * 2))
                .collect::<vec::Vec<_>>(),
            vec![1, 2, 3, 4, 5, 0, 6, 7, 8, 9]
        );
        assert_eq!(
            (0..10)
                .map(|k| read_u16(&r620, 511 * 20 + k * 2))
                .collect::<vec::Vec<_>>(),
            vec![10, 11, 12, 13, 14, 0, 15, 16, 17, 18]
        );
        assert_eq!(read_u16(&r620, SM_ORDER_TAIL_620), 56);
        assert_eq!(read_u16(&r620, SM_ORDER_TAIL_620 + 2), 28);
        assert_eq!(idx::u32(&r620, SM_ORDER_ROUTE_OFFSET_620), 0xdead_beef);
        assert_eq!(idx::u32(&r620, SM_ORDER_ROUTE_OFFSET_620 + 8), 0xcafe_babe);
    }

    #[test]
    fn nvlink_status_expands_64_to_128_links_and_updates_mask_len() {
        let mut r620 = vec![0u8; SIZE_620_NVLINK_STATUS];
        r620[32] = 1; // bSublinkStateInst

        let mut v580 = vec![0u8; SIZE_580_NVLINK_STATUS];
        encode_single_req(CMD_NVLINK_GET_STATUS, &r620, &mut v580).unwrap();
        assert_eq!(v580[24], 1);

        wr32(&mut v580, 0, 0x0f);
        v580[8] = 1; // lenMasks in 580
        wr32(&mut v580, 16, 0x0f);
        v580[25] = 1; // bNvleModeEnabled
        wr32(&mut v580, NVLINK_LINKS_OFFSET_580, 0x1180);
        wr32(
            &mut v580,
            NVLINK_LINKS_OFFSET_580 + NVLINK_LINK_INFO_580,
            0x2290,
        );

        decode_single_reply(CMD_NVLINK_GET_STATUS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0x0f);
        assert_eq!(r620[8], 2); // 620 MAX_MASK_SIZE
        assert_eq!(idx::u32(&r620, 16), 0x0f);
        assert_eq!(idx::u32(&r620, 24), 0);
        assert_eq!(r620[32], 1);
        assert_eq!(r620[33], 1);
        assert_eq!(r620[34], 0);
        assert_eq!(idx::u32(&r620, NVLINK_LINKS_OFFSET_620), 0x1180);
        assert_eq!(
            idx::u32(&r620, NVLINK_LINKS_OFFSET_620 + NVLINK_LINK_INFO_620),
            0x2290
        );
        assert_eq!(idx::u32(&r620, 27_688), 0);
        assert_eq!(r620[27_696], 0);
    }

    #[test]
    fn binapi_108_accepts_zero_unlicensed_and_rejects_nonzero() {
        let mut r620 = vec![0u8; SIZE_620_BINAPI_108];
        let mut v580 = vec![0u8; SIZE_580_BINAPI_108];
        encode_single_req(CMD_BINARY_API_108, &r620, &mut v580).unwrap();
        decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620).unwrap();

        // Non-zero input or output is rejected cleanly instead of guessed.
        r620[0] = 1;
        assert_eq!(
            encode_single_req(CMD_BINARY_API_108, &r620, &mut v580),
            Err(status::NOT_SUPPORTED.0)
        );
        v580[0x84] = 1;
        assert_eq!(
            decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    #[test]
    fn binapi_108_preserves_vgpu_header_with_zero_license_table() {
        let mut r620 = vec![0xffu8; SIZE_620_BINAPI_108];
        let mut v580 = vec![0u8; SIZE_580_BINAPI_108];
        // Leading 4-byte vGPU/GRID header (bIsVgpu = 1) with an empty license table.
        wr32(&mut v580, 0, 1);
        decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 1);
        assert!(r620[4..].iter().all(|&b| b == 0));

        // Any non-zero byte past the 4-byte header is still refused cleanly.
        v580[4] = 1;
        assert_eq!(
            decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    #[test]
    fn gpu_info_v2_splits_73_entries_and_answers_r620_only_indices() {
        let mut r620 = vec![0u8; SIZE_620_GPU_GET_INFO_V2];
        wr32(&mut r620, 0, 73);
        for i in 0..73u32 {
            wr32(&mut r620, 4 + i as usize * 8, i);
            wr32(&mut r620, 4 + i as usize * 8 + 4, 0xdead_0000 | i);
        }

        let plan = gpu_info_v2_plan(&r620).unwrap();
        assert_eq!(plan.total_count, 73);
        // The 68 indices 580 defines (0x00..=0x45 but 0x1c and 0x43) are forwarded; GPU_UPTIME (0x1c),
        // FLA_SYSMEM (0x43) and 0x46..=0x48 are answered locally.
        assert_eq!(plan.forwarded_len, 68);
        let sent: std::vec::Vec<u32> = (0..0x46u32).filter(|&i| gpu_info_index_in_580(i)).collect();
        assert_eq!(sent.len(), 68);

        let mut v580 = vec![0u8; SIZE_580_GPU_GET_INFO_V2];
        gpu_info_v2_encode_batch(&plan, 0, 68, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 68);
        for (j, &index) in sent.iter().enumerate() {
            assert_eq!(idx::u32(&v580, 4 + j * 8), index);
            wr32(&mut v580, 4 + j * 8 + 4, 0x1000 + index);
        }
        gpu_info_v2_decode_batch(&plan, 0, 68, &v580, &mut r620);
        gpu_info_v2_fill_r620_only(&plan, &mut r620, 7);

        for i in 0..73u32 {
            let want = match i {
                GPU_INFO_INDEX_GPU_UPTIME => 7,
                GPU_INFO_INDEX_GPU_FLA_SYSMEM_CAPABILITY | 0x46..=0x48 => 0,
                _ => 0x1000 + i,
            };
            assert_eq!(
                idx::u32(&r620, 4 + i as usize * 8 + 4),
                want,
                "index {i:#x}"
            );
        }
    }

    /// GSP-RM 580's `THERMAL_DEVICE_GET_INFO` reply on an RTX 3090 (header deviceMask `0xf`, device types 1, 4, 3,
    /// 5) becomes the block stock 620.85.02 returned on the same card, byte for byte.
    #[test]
    fn thermal_device_info_580_reply_is_stock_620_on_an_rtx_3090() {
        let mut v580 = vec![0u8; SIZE_580_THERMAL_DEVICE_INFO];
        let mut stock = vec![0u8; SIZE_620_THERMAL_DEVICE_INFO];
        for (buf, hdr, entry) in [(&mut v580, 0x14, 0x38), (&mut stock, 0x34, 0x60)] {
            wr32(buf, 0, 1);
            wr32(buf, 4, 0xf);
            for (i, dev_type) in [1u32, 4, 3, 5].into_iter().enumerate() {
                wr32(buf, hdr + i * entry, dev_type);
            }
        }
        assert_eq!(
            target_580_size(CMD_THERMAL_DEVICE_GET_INFO, SIZE_620_THERMAL_DEVICE_INFO),
            Some(SIZE_580_THERMAL_DEVICE_INFO)
        );
        let mut out = vec![0xffu8; SIZE_620_THERMAL_DEVICE_INFO];
        let mut req = vec![0u8; SIZE_580_THERMAL_DEVICE_INFO];
        assert_eq!(
            encode_single_req(CMD_THERMAL_DEVICE_GET_INFO, &out, &mut req),
            Ok(())
        );
        assert_eq!(
            decode_single_reply(CMD_THERMAL_DEVICE_GET_INFO, &v580, &mut out),
            Ok(())
        );
        assert!(out == stock);
        // 620's 9,216-byte 0x2080_a0f1 is answered NOT_SUPPORTED, as stock 620 answers it
        assert!(is_unsupported_r620_control_on_580(
            CMD_PERF_A0F1,
            SIZE_620_PERF_A0F1
        ));
        assert!(!is_unsupported_r620_control_on_580(CMD_PERF_A0F1, 9_212));
    }

    /// `nvidia-smi -q` asks for GPU_UPTIME alone (620.85.02 on an RTX 3090): nothing goes to GSP-RM 580, which
    /// rejected the list with INVALID_ARGUMENT, and the answer is the uptime given.
    #[test]
    fn gpu_info_v2_answers_a_lone_uptime_query_without_gsp_rm() {
        let mut r620 = vec![0u8; SIZE_620_GPU_GET_INFO_V2];
        wr32(&mut r620, 0, 1);
        wr32(&mut r620, 4, GPU_INFO_INDEX_GPU_UPTIME);
        let plan = gpu_info_v2_plan(&r620).unwrap();
        assert_eq!(plan.forwarded_len, 0);
        gpu_info_v2_fill_r620_only(&plan, &mut r620, 42);
        assert_eq!(idx::u32(&r620, 8), 42);
    }

    #[test]
    fn gpu_info_v2_handles_73_duplicate_580_indices_in_two_batches() {
        let mut r620 = vec![0u8; SIZE_620_GPU_GET_INFO_V2];
        wr32(&mut r620, 0, 73);
        for i in 0..73u32 {
            wr32(&mut r620, 4 + i as usize * 8, 0x11);
        }
        let plan = gpu_info_v2_plan(&r620).unwrap();
        assert_eq!(plan.forwarded_len, 73);

        let mut v580 = vec![0u8; SIZE_580_GPU_GET_INFO_V2];
        // Batch 1: 0..70
        gpu_info_v2_encode_batch(&plan, 0, 70, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 70);
        for j in 0..70usize {
            wr32(&mut v580, 4 + j * 8 + 4, 42);
        }
        gpu_info_v2_decode_batch(&plan, 0, 70, &v580, &mut r620);

        // Batch 2: 70..73
        gpu_info_v2_encode_batch(&plan, 70, 73, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 3);
        for j in 0..3usize {
            wr32(&mut v580, 4 + j * 8 + 4, 99);
        }
        gpu_info_v2_decode_batch(&plan, 70, 73, &v580, &mut r620);

        assert_eq!(idx::u32(&r620, 4 + 69 * 8 + 4), 42);
        assert_eq!(idx::u32(&r620, 4 + 72 * 8 + 4), 99);

        // Invalid index (> 0x48) rejected.
        wr32(&mut r620, 4, 0x49);
        assert_eq!(
            gpu_info_v2_plan(&r620).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
    }

    #[test]
    fn gr_info_handles_63_entries_and_r620_only_indices() {
        let mut nested = vec![0u8; 63 * 8];
        for i in 0..63u32 {
            wr32(&mut nested, i as usize * 8, i);
            wr32(&mut nested, i as usize * 8 + 4, 0xaaaa_0000 | i);
        }
        let route = [0x11u8; 16];
        let plan = gr_info_plan(63, &nested).unwrap();
        assert_eq!(plan.total_count, 63);
        // Indices 0x00..=0x39 (58) forwarded; 0x3a..=0x3e (5) answered locally as 0.
        assert_eq!(plan.forwarded_len, 58);

        let mut v2 = vec![0u8; SIZE_580_GR_INFO_V2];
        gr_info_encode_batch(&plan, 0, 58, &nested, &route, &mut v2);
        assert_eq!(idx::u32(&v2, 0), 58);
        assert_eq!(&v2[472..488], &route);
        for j in 0..58u32 {
            assert_eq!(idx::u32(&v2, 4 + j as usize * 8), j);
            wr32(&mut v2, 4 + j as usize * 8 + 4, 0x2000 + j);
        }
        gr_info_decode_batch(&plan, 0, 58, &v2, &mut nested);
        gr_info_fill_r620_only(&plan, &mut nested);

        for i in 0..58u32 {
            assert_eq!(idx::u32(&nested, i as usize * 8 + 4), 0x2000 + i);
        }
        for i in 58..63u32 {
            assert_eq!(idx::u32(&nested, i as usize * 8 + 4), 0);
        }

        // Invalid index (> 0x3e) rejected.
        wr32(&mut nested, 0, 0x3f);
        assert_eq!(
            gr_info_plan(63, &nested).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
    }

    #[test]
    fn fan_cooler_info_and_status_translate_between_r580_and_r620() {
        assert_eq!(
            target_580_size(CMD_FAN_COOLER_GET_INFO, SIZE_620_FAN_COOLER_INFO),
            Some(SIZE_580_FAN_COOLER_INFO)
        );
        assert_eq!(
            target_580_size(CMD_FAN_COOLER_GET_STATUS, SIZE_620_FAN_COOLER_STATUS),
            Some(SIZE_580_FAN_COOLER_STATUS)
        );

        let r620_info_req = vec![0u8; SIZE_620_FAN_COOLER_INFO];
        let mut v580_info = vec![0u8; SIZE_580_FAN_COOLER_INFO];
        encode_single_req(CMD_FAN_COOLER_GET_INFO, &r620_info_req, &mut v580_info).unwrap();
        wr32(&mut v580_info, 4, 0x3);
        wr32(&mut v580_info, 8, 0x3);
        wr32(&mut v580_info, 0x0c, 0xffff_0100);
        wr32(&mut v580_info, 0x10, 2);
        wr32(&mut v580_info, 0x24, 27_000);
        wr32(&mut v580_info, 0x30, 2);
        wr32(&mut v580_info, 0x44, 27_000);

        let mut r620_info = vec![0u8; SIZE_620_FAN_COOLER_INFO];
        decode_single_reply(CMD_FAN_COOLER_GET_INFO, &v580_info, &mut r620_info).unwrap();
        assert_eq!(rd32(&r620_info, 0), 1);
        assert_eq!(rd32(&r620_info, 4), 0x3);
        assert_eq!(rd32(&r620_info, 0x0c), 0x3);
        assert_eq!(rd32(&r620_info, 0x10), 0xffff_0100);
        assert_eq!(rd32(&r620_info, 0x14), 1);
        assert_eq!(rd32(&r620_info, 0x18), 2);
        assert_eq!(rd32(&r620_info, 0x30), 27_000);
        assert_eq!(rd32(&r620_info, 0x70), 2);
        assert_eq!(rd32(&r620_info, 0x88), 27_000);

        let mut r620_status_req = vec![0u8; SIZE_620_FAN_COOLER_STATUS];
        wr32(&mut r620_status_req, 4, 0x3);
        let mut v580_status = vec![0u8; SIZE_580_FAN_COOLER_STATUS];
        encode_single_req(
            CMD_FAN_COOLER_GET_STATUS,
            &r620_status_req,
            &mut v580_status,
        )
        .unwrap();
        assert_eq!(rd32(&v580_status, 4), 0x3);

        wr32(&mut v580_status, 8, 0x202);
        wr32(&mut v580_status, 0x0c, 1098);
        wr32(&mut v580_status, 0x10, 0x4ccd);
        wr32(&mut v580_status, 0x38, 0x202);
        wr32(&mut v580_status, 0x3c, 1171);

        let mut r620_status = vec![0u8; SIZE_620_FAN_COOLER_STATUS];
        decode_single_reply(CMD_FAN_COOLER_GET_STATUS, &v580_status, &mut r620_status).unwrap();
        assert_eq!(rd32(&r620_status, 0), 1);
        assert_eq!(rd32(&r620_status, 4), 0x3);
        assert_eq!(rd32(&r620_status, 0x0c), 0x202);
        assert_eq!(rd32(&r620_status, 0x14), 1098);
        assert_eq!(rd32(&r620_status, 0x18), 0x4ccd);
        assert_eq!(rd32(&r620_status, 0x40), 0x202);
        assert_eq!(rd32(&r620_status, 0x48), 1171);
    }

    #[test]
    fn pmgr_pwr_policy_info_translates_between_r580_and_r620() {
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, SIZE_620_PMGR_PWR_POLICY_INFO),
            Some(SIZE_580_PMGR_PWR_POLICY_INFO)
        );

        let r620_req = vec![0u8; SIZE_620_PMGR_PWR_POLICY_INFO];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_POLICY_INFO];
        encode_single_req(CMD_PMGR_PWR_POLICY_GET_INFO, &r620_req, &mut v580).unwrap();

        wr32(&mut v580, 0x00, 0x140);
        wr32(&mut v580, 0x04, 0x3ffff);
        wr32(&mut v580, 0x08, 0x10401);
        wr32(&mut v580, 0x10, 0x28186);
        wr32(&mut v580, 0x24, 0x200);
        wr32(&mut v580, 0x28, 0x00ff_ff08);
        // Policy 2 (@ 0x004c + 2 * 228 = 0x0214)
        wr32(&mut v580, 0x0214, 1);
        wr32(&mut v580, 0x022c, 300_000);
        wr32(&mut v580, 0x0240, 0x0c00_072b);
        wr32(&mut v580, 0x0284, 0x100);
        // Policy rel 0 (@ 0x1cdc) and tail (@ 0x215c)
        wr32(&mut v580, 0x1cd8, 0x7bff);
        wr32(&mut v580, 0x1ce0, 0x1000_0000);
        wr32(&mut v580, 0x215c, 0xff);
        wr32(&mut v580, 0x217c, 0x7fff_ffff);

        let mut r620 = vec![0u8; SIZE_620_PMGR_PWR_POLICY_INFO];
        decode_single_reply(CMD_PMGR_PWR_POLICY_GET_INFO, &v580, &mut r620).unwrap();
        assert_eq!(rd32(&r620, 0x00), 0x140);
        assert_eq!(rd32(&r620, 0x04), 0x3ffff);
        assert_eq!(rd32(&r620, 0x2c), 0x28186);
        assert_eq!(rd32(&r620, 0x78), 0x200);
        assert_eq!(rd32(&r620, 0x98), 0x00ff_ff08);
        // Policy 2 (@ 0x00c0 + 2 * 260 = 0x02c8)
        assert_eq!(rd32(&r620, 0x02c8), 1);
        assert_eq!(rd32(&r620, 0x02e0), 300_000);
        assert_eq!(rd32(&r620, 0x02f6), 0x0c00_072b);
        assert_eq!(rd32(&r620, 0x0344), 0x100);
        assert_eq!(rd32(&r620, 0x41cc), 0x7bff);
        assert_eq!(rd32(&r620, 0x41d4), 0x1000_0000);
        assert_eq!(rd32(&r620, 0x4f50), 0xff);
        assert_eq!(rd32(&r620, 0x4f70), 0x7fff_ffff);
        assert_eq!(rd32(&r620, 0x4fa0), 0x3ffff);
        assert_eq!(rd32(&r620, 0x5000), 0x7bff);
    }

    #[test]
    fn pmgr_pwr_monitor_info_translates_between_r580_and_r620() {
        assert_eq!(
            target_580_size(
                CMD_PMGR_PWR_MONITOR_GET_INFO,
                SIZE_620_PMGR_PWR_MONITOR_INFO
            ),
            Some(SIZE_580_PMGR_PWR_MONITOR_INFO)
        );

        let r620_req = vec![0u8; SIZE_620_PMGR_PWR_MONITOR_INFO];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_MONITOR_INFO];
        encode_single_req(CMD_PMGR_PWR_MONITOR_GET_INFO, &r620_req, &mut v580).unwrap();

        wr32(&mut v580, 0x00, 1);
        wr32(&mut v580, 0x08, 0x7abf);
        wr32(&mut v580, 0x14, 0x0000_ffff);
        wr32(&mut v580, 0x18, 100);
        // Channel 0 (@ 0x001c)
        wr32(&mut v580, 0x001c, 0xf501);
        wr32(&mut v580, 0x0028, 0x1000);
        wr32(&mut v580, 0x003c, 0x0002_0100);
        // Channel 1 (@ 0x0158)
        wr32(&mut v580, 0x0158, 0xff05);
        wr32(&mut v580, 0x0174, 40);
        // Channel relationship 0 (@ 0x279c mask, @ 0x27a0 entry 0)
        wr32(&mut v580, 0x279c, 0x301f);
        wr32(&mut v580, 0x27a0, 0x300);

        let mut r620 = vec![0u8; SIZE_620_PMGR_PWR_MONITOR_INFO];
        decode_single_reply(CMD_PMGR_PWR_MONITOR_GET_INFO, &v580, &mut r620).unwrap();
        assert_eq!(rd32(&r620, 0x00), 1);
        assert_eq!(rd32(&r620, 0x08), 0x7abf);
        assert_eq!(rd32(&r620, 0x14), 0xff00_ffff);
        assert_eq!(rd32(&r620, 0x18), 0x0064_00ff);
        assert_eq!(rd32(&r620, 0x001c), 0xf501);
        assert_eq!(rd32(&r620, 0x002c), 0x1000);
        assert_eq!(rd32(&r620, 0x0048), 0x0002_0100);
        assert_eq!(rd32(&r620, 0x0164), 0xff05);
        assert_eq!(rd32(&r620, 0x0184), 40);
        assert_eq!(rd32(&r620, 0xa41c), 0x301f);
        assert_eq!(rd32(&r620, 0xa420), 0x300);
        assert_eq!(rd32(&r620, 0xd3f0), 1);
        assert_eq!(rd32(&r620, 0xd410), 0x7abf);
        assert_eq!(rd32(&r620, 0xd430), 0x301f);
    }

    #[test]
    fn nvlink_platform_info_and_remapped_banks_r620_compat() {
        // 0x2080_3083: 40 B (620) <-> 39 B (580), identical prefix + trailing zeroed `flags`.
        assert_eq!(
            target_580_size(CMD_NVLINK_GET_PLATFORM_INFO, SIZE_620_NVLINK_PLATFORM_INFO),
            Some(SIZE_580_NVLINK_PLATFORM_INFO)
        );
        assert_eq!(
            target_580_size(CMD_NVLINK_GET_PLATFORM_INFO, SIZE_580_NVLINK_PLATFORM_INFO),
            None
        );
        let mut r620_req = vec![0u8; SIZE_620_NVLINK_PLATFORM_INFO];
        r620_req[39] = 0x5a;
        let mut v580 = vec![0u8; SIZE_580_NVLINK_PLATFORM_INFO];
        encode_single_req(CMD_NVLINK_GET_PLATFORM_INFO, &r620_req, &mut v580).unwrap();
        for (i, b) in v580.iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(1);
        }
        let mut r620_out = vec![0xffu8; SIZE_620_NVLINK_PLATFORM_INFO];
        decode_single_reply(CMD_NVLINK_GET_PLATFORM_INFO, &v580, &mut r620_out).unwrap();
        assert_eq!(&r620_out[..39], &v580[..39]);
        assert_eq!(r620_out[39], 0);

        // 0x2080_1361 (8,208 B) is reported unsupported (0x56) rather than invalid argument on 580.
        assert!(is_unsupported_r620_control_on_580(
            CMD_FB_GET_REMAPPED_BANKS,
            SIZE_620_FB_REMAPPED_BANKS
        ));
        assert!(!is_unsupported_r620_control_on_580(
            CMD_FB_GET_REMAPPED_BANKS,
            16
        ));
    }

    #[test]
    fn r610_power_clock_controls_translate_to_r580() {
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, 20_000),
            Some(8_620)
        );
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_MONITOR_GET_STATUS, 79_936),
            Some(16_916)
        );
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_CONTROL, 13_840),
            Some(4_432)
        );
        assert_eq!(
            target_580_size(CMD_CLK_DOMAINS_GET_INFO, 12_336),
            Some(10_800)
        );
        assert_eq!(
            target_580_size(CMD_PERF_PSTATES_GET_INFO, 17_676),
            Some(14_988)
        );
        assert_eq!(
            target_580_size(CMD_PERF_PSTATES_GET_STATUS, 32_908),
            Some(19_724)
        );
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_MONITOR_GET_STATUS, 16_916),
            None
        );

        // 0x2080_a613: channel mask moves to the 580 request (+0x04/+0x00=0xff), total power
        // (mW) lands at +0x1558 of the 79,936-byte 610 reply.
        let mut req = vec![0u8; SIZE_610_PMGR_PWR_MONITOR_GET_STATUS];
        wr32(&mut req, 4, 0x81fff);
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_MONITOR_GET_STATUS];
        encode_single_req(CMD_PMGR_PWR_MONITOR_GET_STATUS, &req, &mut v580).unwrap();
        assert_eq!(rd32(&v580, 0), 0xff);
        assert_eq!(rd32(&v580, 4), 0x81fff);
        wr32(&mut v580, 0x008, 50_510);
        let mut out = vec![0xffu8; SIZE_610_PMGR_PWR_MONITOR_GET_STATUS];
        decode_single_reply(CMD_PMGR_PWR_MONITOR_GET_STATUS, &v580, &mut out).unwrap();
        assert_eq!(rd32(&out, 0x1558), 50_510);

        // 0x2080_a618: limits of the type-0x900 policy entry (580 entry 2 at 0x220:
        // header 0x30/0x900, limits at 0x228/0x22c/0x230) land at 610 +0x2cc/+0x2d0/+0x2d4.
        let req = vec![0u8; SIZE_610_PMGR_PWR_POLICY_INFO];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_POLICY_INFO];
        encode_single_req(CMD_PMGR_PWR_POLICY_GET_INFO, &req, &mut v580).unwrap();
        wr32(&mut v580, 0x220, 0x30);
        wr32(&mut v580, 0x224, 0x900);
        wr32(&mut v580, 0x228, 100_000);
        wr32(&mut v580, 0x22c, 225_000);
        wr32(&mut v580, 0x230, 225_000);
        let mut out = vec![0xffu8; SIZE_610_PMGR_PWR_POLICY_INFO];
        decode_single_reply(CMD_PMGR_PWR_POLICY_GET_INFO, &v580, &mut out).unwrap();
        assert_eq!(rd32(&out, 0x04), 0x4);
        assert_eq!(rd32(&out, 0x98), 0x2);
        assert_eq!(rd32(&out, 0x2cc), 100_000);
        assert_eq!(rd32(&out, 0x2d0), 225_000);
        assert_eq!(rd32(&out, 0x2d4), 225_000);

        // 0x2080_a61a: policyMask stays 0x4 in the 580 request; the 580 GSP-RM reply
        // carries Requested Power Limit at +0x110, written to 610 +0x1a0.
        let mut req = vec![0u8; SIZE_610_PMGR_PWR_POLICY_GET_CONTROL];
        wr32(&mut req, 0x10, 4);
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_POLICY_GET_CONTROL];
        encode_single_req(CMD_PMGR_PWR_POLICY_GET_CONTROL, &req, &mut v580).unwrap();
        assert_eq!(rd32(&v580, 0x10), 4);
        wr32(&mut v580, 0x0c, 0xff);
        wr32(&mut v580, 0x10, 4);
        wr32(&mut v580, 0x110, 225_000);
        let mut out = vec![0xffu8; SIZE_610_PMGR_PWR_POLICY_GET_CONTROL];
        decode_single_reply(CMD_PMGR_PWR_POLICY_GET_CONTROL, &v580, &mut out).unwrap();
        assert_eq!(rd32(&out, 0x0c), 0xff);
        assert_eq!(rd32(&out, 0x1a0), 225_000);

        // 0x2080_a0a8: max clocks from the populated 580 P-state table copy:
        // GPC +0xe90, MCLK +0xed0, NVDCLK +0xf30 -> +0x1838/+0x1878/+0x18d8.
        let mut req = vec![0u8; SIZE_610_PERF_PSTATES_GET_STATUS];
        wr32(&mut req, 4, 0x49);
        let mut v580 = vec![0u8; SIZE_580_PERF_PSTATES_GET_STATUS];
        encode_single_req(CMD_PERF_PSTATES_GET_STATUS, &req, &mut v580).unwrap();
        assert_eq!(rd32(&v580, 4), 0x49);
        wr32(&mut v580, 0x04, 0x49);
        wr32(&mut v580, 0x744, 0x404);
        wr32(&mut v580, 0x758, 2_100_000);
        wr32(&mut v580, 0xe7c, 0x404);
        wr32(&mut v580, 0xe84, 8);
        wr32(&mut v580, 0xe90, 2_100_000);
        wr32(&mut v580, 0xec8, 7_001_000);
        wr32(&mut v580, 0xed0, 7_001_000);
        wr32(&mut v580, 0xf30, 1_950_000);
        wr32(&mut v580, 0xfbc, 705_000);
        let mut out = vec![0xffu8; SIZE_610_PERF_PSTATES_GET_STATUS];
        decode_single_reply(CMD_PERF_PSTATES_GET_STATUS, &v580, &mut out).unwrap();
        assert_eq!(rd32(&out, 0x04), 0x49);
        assert_eq!(rd32(&out, 0xc18 + 0x14), 2_100_000);
        assert_eq!(rd32(&out, 0x1824), 0x404);
        assert_eq!(rd32(&out, 0x1838), 2_100_000);
        assert_eq!(rd32(&out, 0x1878), 7_001_000);
        assert_eq!(rd32(&out, 0x18d8), 1_950_000);
        assert_eq!(rd32(&out, 0x1964), 705_000);

        // 0x2080_0102: the 610 request has 72 entries (indices 0x00..=0x47, 580 bytes); the
        // 580 GSP-RM gets only indices <= 0x45 and answers 0x46/0x47 itself.
        assert_eq!(
            target_580_size(CMD_GPU_GET_INFO_V2, SIZE_610_GPU_GET_INFO_V2),
            Some(SIZE_580_GPU_GET_INFO_V2)
        );
        let mut r610 = vec![0u8; SIZE_610_GPU_GET_INFO_V2];
        wr32(&mut r610, 0, 72);
        for i in 0..72usize {
            wr32(&mut r610, 4 + i * 8, i as u32);
        }
        let plan = gpu_info_v2_plan(&r610).unwrap();
        assert_eq!(plan.total_count, 72);
        assert_eq!(plan.forwarded_len, 70);
        let mut v580 = vec![0u8; SIZE_580_GPU_GET_INFO_V2];
        gpu_info_v2_encode_batch(&plan, 0, 70, &r610, &mut v580);
        assert_eq!(rd32(&v580, 0), 70);
        assert_eq!(rd32(&v580, 4 + 69 * 8), 0x45);
        wr32(&mut v580, 4 + 69 * 8 + 4, 0x1234);
        gpu_info_v2_decode_batch(&plan, 0, 70, &v580, &mut r610);
        gpu_info_v2_fill_r620_only(&plan, &mut r610, 7);
        assert_eq!(rd32(&r610, 4 + 69 * 8 + 4), 0x1234);
        assert_eq!(rd32(&r610, 4 + 70 * 8 + 4), 0);
        assert_eq!(rd32(&r610, 4 + 71 * 8 + 4), 0);
        // An index CXL (0x48) is not part of the 610 interface.
        wr32(&mut r610, 4 + 71 * 8, 0x48);
        assert!(gpu_info_v2_plan(&r610).is_err());
    }

    #[test]
    fn thermal_device_and_channel_info_translate_between_r580_and_r610() {
        // 610 layout sizes: 52-byte header + 255 entries; 580: 20/48-byte header + 32 entries.
        assert_eq!(
            THERMAL_DEVICE_HDR_610 + 255 * THERMAL_DEVICE_ENTRY_610,
            SIZE_610_THERMAL_DEVICE_INFO
        );
        assert_eq!(
            THERMAL_CHANNEL_HDR_610 + 255 * THERMAL_CHANNEL_ENTRY_610,
            SIZE_610_THERMAL_CHANNEL_INFO
        );

        // 0x2080_8536: header word0/word1 (valid, deviceMask) and entries at +0 type / +5 param.
        let mut v580 = vec![0u8; SIZE_580_THERMAL_DEVICE_INFO];
        wr32(&mut v580, 0, 1);
        wr32(&mut v580, 4, 0x27f);
        for (i, (ty, param)) in [(1u8, 0x90u8), (2, 0), (2, 1), (2, 5), (3, 0)]
            .into_iter()
            .enumerate()
        {
            let base = THERMAL_DEVICE_HDR_580 + i * THERMAL_DEVICE_ENTRY_580;
            v580[base] = ty;
            v580[base + 5] = param;
        }
        let mut r610 = vec![0u8; SIZE_610_THERMAL_DEVICE_INFO];
        let mut req580 = vec![0u8; SIZE_580_THERMAL_DEVICE_INFO];
        encode_single_req(CMD_THERMAL_DEVICE_GET_INFO, &r610, &mut req580).unwrap();
        assert!(req580.iter().all(|&b| b == 0));
        decode_single_reply(CMD_THERMAL_DEVICE_GET_INFO, &v580, &mut r610).unwrap();
        assert_eq!(rd32(&r610, 0), 1);
        assert_eq!(rd32(&r610, 4), 0x27f);
        for (i, (ty, param)) in [(1u8, 0x90u8), (2, 0), (2, 1), (2, 5), (3, 0)]
            .into_iter()
            .enumerate()
        {
            let base = THERMAL_DEVICE_HDR_610 + i * THERMAL_DEVICE_ENTRY_610;
            assert_eq!(r610[base], ty);
            assert_eq!(r610[base + 5], param);
        }
        // The widened 610 entries beyond the 580 count and the tail stay zeroed.
        assert!(
            r610[THERMAL_DEVICE_HDR_610 + THERMAL_DEVICE_COUNT * THERMAL_DEVICE_ENTRY_610..]
                .iter()
                .all(|&b| b == 0)
        );

        // 0x2080_853a: header + priChIdx bytes and channel entries at +0..+0x2b.
        let mut v580 = vec![0u8; SIZE_580_THERMAL_CHANNEL_INFO];
        wr32(&mut v580, 0, 1);
        wr32(&mut v580, 4, 0x7c3fff);
        wr32(&mut v580, 0x24, 0xffff_0100);
        wr32(&mut v580, 0x28, 0xff);
        for i in [0usize, 1, 28] {
            let base = THERMAL_CHANNEL_HDR_580 + i * THERMAL_CHANNEL_ENTRY_580;
            wr32(&mut v580, base, 1);
            wr32(&mut v580, base + 8, 0xffff_d800);
            wr32(&mut v580, base + 0xc, 0x9600);
        }
        let mut r610 = vec![0u8; SIZE_610_THERMAL_CHANNEL_INFO];
        let mut req580 = vec![0u8; SIZE_580_THERMAL_CHANNEL_INFO];
        encode_single_req(CMD_THERMAL_CHANNEL_GET_INFO, &r610, &mut req580).unwrap();
        assert!(req580.iter().all(|&b| b == 0));
        decode_single_reply(CMD_THERMAL_CHANNEL_GET_INFO, &v580, &mut r610).unwrap();
        assert_eq!(rd32(&r610, 4), 0x7c3fff);
        assert_eq!(rd32(&r610, 0x24), 0xffff_0100);
        assert_eq!(rd32(&r610, 0x28), 0xff);
        for i in [0usize, 1, 28] {
            let base = THERMAL_CHANNEL_HDR_610 + i * THERMAL_CHANNEL_ENTRY_610;
            assert_eq!(rd32(&r610, base), 1);
            assert_eq!(rd32(&r610, base + 8), 0xffff_d800);
            assert_eq!(rd32(&r610, base + 0xc), 0x9600);
        }
        assert!(r610
            [THERMAL_CHANNEL_HDR_610 + THERMAL_CHANNEL_COUNT * THERMAL_CHANNEL_ENTRY_610..]
            .iter()
            .all(|&b| b == 0));
    }

    #[test]
    fn r580_thermal_info_reply_lands_at_captured_r610_offsets() {
        // Independent check of the captured R610 offsets: feed the R580 580.178.04
        // generators from `nvml_ctrl` through the translation and assert the fields at
        // the offsets the stock 610.43.03 capture showed (`0x34` header, device entries
        // at `0x34 + i*0x64`, channel entries at `0x34 + i*0x3c`).
        let mut v580 = vec![0u8; SIZE_580_THERMAL_DEVICE_INFO];
        assert_eq!(
            crate::rmapi::nvml_ctrl::thermal_device_info(&mut v580),
            crate::rmapi::status::OK
        );
        let mut r610 = vec![0u8; SIZE_610_THERMAL_DEVICE_INFO];
        decode_single_reply(CMD_THERMAL_DEVICE_GET_INFO, &v580, &mut r610).unwrap();
        // Stock 610 capture: header word +0x04 (deviceMask 0x27f on the CMP 50HX; the
        // 580 GV100 generator below carries 0xfa7f), device 0 type 1 at 0x34, device 2
        // type 2 at 0x34 + 2*0x64 = 0xfc; the extra 610 header bytes 0x14..0x34 stay zero.
        assert_eq!(rd32(&r610, 0x04), 0xfa7f);
        assert_eq!(r610[0x34], 1);
        assert_eq!(r610[0x34 + 2 * 0x64], 2);
        assert!(r610[0x08..0x34].iter().all(|&b| b == 0));

        let mut v580 = vec![0u8; SIZE_580_THERMAL_CHANNEL_INFO];
        assert_eq!(
            crate::rmapi::nvml_ctrl::thermal_channel_info(&mut v580),
            crate::rmapi::status::OK
        );
        let mut r610 = vec![0u8; SIZE_610_THERMAL_CHANNEL_INFO];
        decode_single_reply(CMD_THERMAL_CHANNEL_GET_INFO, &v580, &mut r610).unwrap();
        // Stock capture: header priChIdx at +0x24 (memory index byte at +0x27 = 0xff on a
        // CMP 50HX without a named memory channel); the GV100 580 reply names channel 28, so
        // the translated byte is 0x1c, and channel 28's maximum lands at
        // 0x34 + 28*0x3c + 0xc = 0x6d0 (580: 0x30 + 28*0x2c + 0xc = 0x50c).
        assert_eq!(rd32(&r610, 0x24), rd32(&v580, 0x24));
        assert_eq!(r610[0x27], 0x1c);
        assert_eq!(rd32(&r610, 0x28), 0xff);
        assert_eq!(rd32(&v580, 0x30 + 28 * 0x2c + 0xc), 0x7f00);
        assert_eq!(rd32(&r610, 0x34 + 28 * 0x3c + 0xc), 0x7f00);
        assert_eq!(r610[0x34], 1);
    }
}
