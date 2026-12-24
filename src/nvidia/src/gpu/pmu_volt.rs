//! GV100 PMU `RM_PMU_UNIT_VOLT` (`0x0e`) Level-3 HS dynamic voltage scaling.
//!
//! All unit IDs, RPC function IDs, super-surface offsets, and packed BOARDOBJGRP layouts
//! are recovered verbatim from proprietary 580.178.04 `nv-kernel.o_binary`:
//! - `RM_PMU_UNIT_VOLT = 0x0e`:
//!   - `BOARDOBJ_GRP_CMD` (`func = 0`, `_nv012207rm` `0x6ab1490`)
//!   - `VOLT_SET_VOLTAGE` (`func = 2`, `_nv060974rm` `0x6b35730`, `rpc_size = 0xd8`)
//!   - `VOLT_LOAD` (`func = 3`, `_nv060702rm` `0x6b46a30`, `rpc_size = 0x10`)
//!   - `VOLT_RAIL_GET_VOLTAGE` (`func = 4`, `_nv060955rm` `0x6b3b340`, `rpc_size = 0x18`)
//!   - `VOLT_SANITY_CHECK` (`func = 5`, `_nv060973rm` `0x6b35870`, `rpc_size = 0xd8`)
//! - Super-surface `CMD_SET` regions (GV100 `0x20_7a00`):
//!   - `VOLT_DEVICE` (`classId = 0x13`, `_nv060941rm` `0x6b3fb50`): `off=0x1e4b50, hdr=0x10, entry=0x40, fb=0x810`
//!   - `VOLT_RAIL` (`classId = 0x12`, `_nv060968rm` `0x6b3a6b0`): `off=0x1e5770, hdr=0x20, entry=0x50, fb=0xa20`
//!   - `VOLT_POLICY` (`classId = 0x14`, `_nv060945rm` `0x6b43c20`): `off=0x1e5360, hdr=0x10, entry=0x20, fb=0x410`
//! - Upload order (`_nv060700rm` `0x6b464a0` -> `_nv060702rm` `0x6b46a30`):
//!   1. `VOLT_DEVICE` (`classId = 0x13`)
//!   2. `VOLT_RAIL` (`classId = 0x12`)
//!   3. `VOLT_POLICY` (`classId = 0x14`)
//!   4. `VOLT_LOAD` (`unit = 0x0e, func = 3`)
use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::gv100_p0_boost::VID_PWM_TRIGGER;
use crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header;
use crate::le;

/// `RM_PMU_UNIT_THERM` (`0x14`, `_nv059036rm` `0xa78e18`, `_nv058901rm` `0xa74a3b`),
/// required before `VOLT_LOAD` whenever `PWR_DEVICE_BA14HW` + `PWR_EQUATION_LEAKAGE`
/// are loaded (PMU `0x196de` -> `0x258bf` -> `0x19b72` reads `Therm.thermChannels`).
pub const UNIT_THERM: u8 = 0x14;
pub const CLASS_THERM_DEVICE: u8 = 0x22;
pub const CLASS_THERM_CHANNEL: u8 = 0x23;

/// GV100 super-surface offsets & layouts for `THERM_DEVICE` / `THERM_CHANNEL` `CMD_SET`
/// (`_nv059036rm` `0xa78e0d`, `_nv058901rm` `0xa74a30`, PMU `0x08d80` / `0x08e5a`).
pub const SS_OFF_THERM_DEVICE_SET: u32 = 0x0003_c4b0;
pub const SS_SIZE_THERM_DEVICE_SET: u32 = 0x0410;
pub const THERM_DEVICE_HDR_BYTES: usize = 0x10;
pub const THERM_DEVICE_ENTRY_BYTES: usize = 0x20;

pub const SS_OFF_THERM_CHANNEL_SET: u32 = 0x0003_94b0;
pub const SS_SIZE_THERM_CHANNEL_SET: u32 = 0x3000;
pub const THERM_CHANNEL_HDR_BYTES: usize = 0x30;
pub const THERM_CHANNEL_ENTRY_BYTES: usize = 0x30;
/// Number of `THERM_CHANNEL` slots (`0..16`) populated with internal GPU TSENSE
/// (`THERM_DEVICE[0]`) so any VBIOS `PWR_EQUATION_LEAKAGE` `thermChannelIdx` resolves.
pub const THERM_CHANNEL_SLOTS: usize = 16;

/// `RM_PMU_UNIT_VOLT` (`0x0e`).
pub const UNIT_VOLT: u8 = 0x0e;
pub const FUNC_BOARDOBJ_GRP_CMD: u8 = 0x00;
pub const FUNC_VOLT_SET_VOLTAGE: u8 = 0x02;
pub const FUNC_VOLT_LOAD: u8 = 0x03;
pub const FUNC_VOLT_RAIL_GET_VOLTAGE: u8 = 0x04;
pub const FUNC_VOLT_SANITY_CHECK: u8 = 0x05;

/// BOARDOBJGRP class IDs for `RM_PMU_UNIT_VOLT`.
pub const CLASS_VOLT_RAIL: u8 = 0x12;
pub const CLASS_VOLT_DEVICE: u8 = 0x13;
pub const CLASS_VOLT_POLICY: u8 = 0x14;

/// GV100 super-surface offsets & sizes (`CMD_SET`).
pub const SS_OFF_VOLT_DEVICE_SET: u32 = 0x001e_4b50;
pub const SS_SIZE_VOLT_DEVICE_SET: u32 = 0x0810;
pub const VOLT_DEVICE_HDR_BYTES: usize = 0x10;
pub const VOLT_DEVICE_ENTRY_BYTES: usize = 0x40;

pub const SS_OFF_VOLT_POLICY_SET: u32 = 0x001e_5360;
pub const SS_SIZE_VOLT_POLICY_SET: u32 = 0x0410;
pub const VOLT_POLICY_HDR_BYTES: usize = 0x10;
pub const VOLT_POLICY_ENTRY_BYTES: usize = 0x20;

pub const SS_OFF_VOLT_RAIL_SET: u32 = 0x001e_5770;
pub const SS_SIZE_VOLT_RAIL_SET: u32 = 0x0a20;
pub const VOLT_RAIL_HDR_BYTES: usize = 0x20;
pub const VOLT_RAIL_ENTRY_BYTES: usize = 0x50;

/// GV100 super-surface offset & layout for `VOLT_RAIL` `CMD_GET_STATUS` (`bCopyOut = 1`,
/// `_nv060968rm` `0x9cafa3` and PMU ucode `0x24d8c` -> `0x2499a`).
pub const SS_OFF_VOLT_RAIL_GET_STATUS: u32 = 0x001e_6da0;
pub const SS_SIZE_VOLT_RAIL_GET_STATUS: u32 = 0x0c10;
pub const VOLT_RAIL_STATUS_HDR_BYTES: usize = 0x10;
pub const VOLT_RAIL_STATUS_ENTRY_BYTES: usize = 0x60;

/// Exact RPC buffer sizes from 580.178.04.
pub const RPC_SIZE_BOARDOBJGRP_CMD: usize = 0x14;
pub const RPC_SIZE_VOLT_LOAD: usize = 0x10;
pub const RPC_SIZE_VOLT_RAIL_GET_VOLTAGE: usize = 0x18;
pub const RPC_SIZE_VOLT_SET_VOLTAGE: usize = 0xd8;

/// Exact GV100 `VOLT_DEVICE_PWM` (`0x2080b205`) single-PWM-count voltage quantum
/// (`1_000_000 uV / 160 = 6_250 uV`, verified live on stock 580.196.07 `0000:08:00.0`).
pub const VOLT_STEP_UV: u32 = 6_250;

/// Strict silicon voltage safety limits (microvolts) for Tesla V100 (GV100).
/// `MIN_SAFE_VOLT_UV` covers all GV100 silicon boot bins (`0x3b..0x43` = `668.75..718.75 mV`)
/// so live `VOLT_RAIL_GET_VOLTAGE` reads and teardown rollbacks accept the hardware boot rail.
pub const MIN_SAFE_VOLT_UV: u32 = 650_000; // 0.65 V
/// Safe low-power P8 idle LOGIC rail target (`0.650 V`, right beside stock V100 idle `643.75 mV`).
pub const IDLE_VOLT_UV: u32 = MIN_SAFE_VOLT_UV;
pub const BOOT_VOLT_UV: u32 = 750_000; // 0.75 V (1290 MHz reference ceiling, +31.25 mV over 0x43 boot rail)
pub const MAX_SAFE_VOLT_UV: u32 = 1_050_000; // 1.05 V hard compile-time ceiling
pub const MAX_VOLT_STEP_UV: u32 = 25_000; // 25 mV max step per RPC

/// `NV2080_CTRL_VOLT_VOLT_POLICY_CLIENT_PERF_CORE_VF_SEQ` (`0x01`).
pub const VOLT_CLIENT_PERF_CORE_VF_SEQ: u8 = 0x01;

/// Hard-clamps any requested microvolt target to `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`.
#[inline]
pub const fn clamp_safe_volt_uv(uv: u32) -> u32 {
    if uv < MIN_SAFE_VOLT_UV {
        MIN_SAFE_VOLT_UV
    } else if uv > MAX_SAFE_VOLT_UV {
        MAX_SAFE_VOLT_UV
    } else {
        uv
    }
}

/// The voltage the card applies for an explicit `v100_p0_volt_uv`: the next multiple of
/// [`VOLT_STEP_UV`]. The PMU rounds a requested voltage up to a whole PWM count (measured on a
/// Tesla V100: 808,000 and 812,000 uV both give duty `0x52` = 812,500 uV), so the PWM
/// can never show a target between two counts. `0` (automatic) stays `0`.
#[inline]
pub const fn override_volt_uv(uv: u32) -> u32 {
    let capped = if uv > MAX_SAFE_VOLT_UV {
        MAX_SAFE_VOLT_UV
    } else {
        uv
    };
    capped.next_multiple_of(VOLT_STEP_UV)
}

/// Calibrated GV100 (Tesla V100-SXM2) target LOGIC rail voltage (uV) for a given GPC NDIV
/// under rigid open-loop `SW_OVERRIDE_NDIV` (no hardware NAFLL ADC/LUT `di/dt` droop
/// scaling), anchored to live stock `580.196.07` (`0x2080b202`) V/F telemetry and validated
/// across all 4 V100-SXM2 silicon bins under dense SM70 Tensor Core GEMMs (`ninfer-serve` /
/// `llama.cpp`), rounded to exact `VOLT_STEP_UV` (`6_250 uV`) PWM quanta:
///
/// - `NDIV <= 172 (1290.0 MHz)` -> `750_000 uV` (0.7500 V, `duty = 0x48`)
/// - `NDIV  = 190 (1425.0 MHz)` -> `837_500 uV` (0.8375 V, `duty = 0x56`, +43.75 mV droop margin)
/// - `NDIV  = 204 (1530.0 MHz)` -> `900_000 uV` (0.9000 V, `duty = 0x60`)
#[inline]
pub const fn target_volt_uv_for_ndiv(ndiv: u16) -> u32 {
    if ndiv <= 172 {
        return BOOT_VOLT_UV;
    }
    if ndiv >= 204 {
        return 900_000;
    }
    // Linear ramp from (172 -> 750.0 mV) to (190 -> 837.5 mV) to (204 -> 900.0 mV).
    let uv = if ndiv <= 190 {
        let d = (ndiv - 172) as u32;
        BOOT_VOLT_UV + (d * 87_500) / 18
    } else {
        let d = (ndiv - 190) as u32;
        837_500 + (d * 62_500) / 14
    };
    // Round to exact 6,250 uV (`VOLT_STEP_UV`) PWM step resolution matching stock 0x2080b205.
    let rounded = ((uv + VOLT_STEP_UV / 2) / VOLT_STEP_UV) * VOLT_STEP_UV;
    clamp_safe_volt_uv(rounded)
}

/// Sustained all-bin default P0 GPC NDIV (`180 = 1350.0 MHz @ 1,000.0 mV`) for workstation
/// GV100 silicon running rigid open-loop `SW_OVERRIDE_NDIV` clocks without hardware AVFS ADC
/// droop slowdown (replacement-hardware verified across 6× Quadro GV100 32GB `10de:1dba`,
/// including worst-bin `0x3b`; TITAN V `10de:1d81` physical silicon remains pending).
pub const WORKSTATION_DEFAULT_P0_GPC_NDIV: u16 = 180;

/// Workstation static-NAFLL active-P0 droop-guardband baseline (`950.0 mV` at `NDIV <= 172`,
/// rising by `+6.25 mV` / `+1` PWM quantum per NDIV to `1,050.0 mV` at `NDIV 188`).
pub const WORKSTATION_BOOT_GUARD_VOLT_UV: u32 = 950_000;

/// Highest GPC NDIV backed by [`MAX_SAFE_VOLT_UV`] (`1,050 mV`) on the workstation
/// static-NAFLL V/F curve (`950 mV + (188 - 172) * 6.25 mV = 1,050 mV`, `1410.0 MHz`).
pub const WORKSTATION_MAX_GUARDED_GPC_NDIV: u16 = 188;

/// GV100 LOGIC rail active-P0 V/F guardrail profile selector.
///
/// Both variants encode clean-room open-loop `SW_OVERRIDE_NDIV` guardrails rather than stock
/// 580.178.04 hardware AVFS/NAFLL ADC droop tables:
/// - [`Self::Standard`]: Tesla V100 curve matching [`target_volt_uv_for_ndiv`] (`750.0 mV` at
///   `<= 172` -> `837.5 mV` at `190` -> `900.0 mV` at `204`), capped at
///   [`MAX_SAFE_GPC_NDIV`](crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV) (`204 = 1530.0 MHz`).
/// - [`Self::WorkstationStaticNafll`]: Quadro GV100 static-NAFLL droop-guardband curve
///   (`950.0 mV` at `<= 172`, `+6.25 mV`/NDIV: `1,000.0 mV` at `180`, `1,025.0 mV` at `184`,
///   `1,050.0 mV` hard ceiling at `188 = 1410.0 MHz`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfCurveProfile {
    Standard,
    WorkstationStaticNafll,
}

impl VfCurveProfile {
    /// Returns `true` for the workstation static-NAFLL droop-guardband profile.
    #[inline]
    pub const fn is_workstation(self) -> bool {
        matches!(self, Self::WorkstationStaticNafll)
    }

    /// Highest GPC NDIV guarded by this profile (`204` on [`Self::Standard`],
    /// [`WORKSTATION_MAX_GUARDED_GPC_NDIV`] `188` on [`Self::WorkstationStaticNafll`]).
    #[inline]
    pub const fn max_guarded_ndiv(self) -> u16 {
        match self {
            Self::Standard => crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV,
            Self::WorkstationStaticNafll => WORKSTATION_MAX_GUARDED_GPC_NDIV,
        }
    }

    /// Active-P0 LOGIC rail voltage (uV) required to safely back `ndiv` under this profile,
    /// or `None` when `ndiv` exceeds [`Self::max_guarded_ndiv`].
    ///
    /// Both profiles model active-P0 clocks (`BOOT_VOLT_UV` / `WORKSTATION_BOOT_GUARD_VOLT_UV`
    /// floor for `ndiv <= 172`). Callers authorizing low-power P8 idle or boot-floor rail drops
    /// (`ndiv <= MIN_SAFE_GPC_NDIV`, with P8/boot fabric clocks) must gate active-P0 checks on
    /// `ndiv > MIN_SAFE_GPC_NDIV`.
    #[inline]
    pub const fn required_volt_uv(self, ndiv: u16) -> Option<u32> {
        if ndiv > self.max_guarded_ndiv() {
            return None;
        }
        match self {
            Self::Standard => Some(target_volt_uv_for_ndiv(ndiv)),
            Self::WorkstationStaticNafll => {
                let d =
                    ndiv.saturating_sub(crate::gpu::gv100_p0_boost::BOOT_VOLT_MAX_GPC_NDIV) as u32;
                Some(WORKSTATION_BOOT_GUARD_VOLT_UV + d * VOLT_STEP_UV)
            }
        }
    }

    /// Calibrated target LOGIC rail voltage (uV) for `ndiv` under this profile, clamped to
    /// `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`.
    ///
    /// For [`Self::Standard`], matches [`target_volt_uv_for_ndiv`] for all `ndiv: u16`
    /// (saturating at `900_000 uV` for `ndiv >= 204`). For [`Self::WorkstationStaticNafll`],
    /// saturates at [`MAX_SAFE_VOLT_UV`] above `188`; callers authorizing clocks must use
    /// [`Self::required_volt_uv`] or [`Self::rail_uv_supports_ndiv`] so saturation never
    /// unlocks unguarded NDIVs.
    #[inline]
    pub const fn target_volt_uv(self, ndiv: u16) -> u32 {
        match self.required_volt_uv(ndiv) {
            Some(uv) => clamp_safe_volt_uv(uv),
            None => match self {
                Self::Standard => target_volt_uv_for_ndiv(ndiv),
                Self::WorkstationStaticNafll => MAX_SAFE_VOLT_UV,
            },
        }
    }

    /// Computes the target LOGIC rail voltage (uV) for `ndiv` bounded by the card's own VBIOS
    /// `[vbios_min_uv, vbios_max_uv]` envelope (itself clamped inside
    /// `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`). If the clamped ceiling falls below the clamped
    /// floor, falls back to `[lo, MAX_SAFE_VOLT_UV]` (matching [`target_volt_uv_for_ndiv_bounded`]).
    #[inline]
    pub const fn target_volt_uv_bounded(
        self,
        ndiv: u16,
        vbios_min_uv: u32,
        vbios_max_uv: u32,
    ) -> u32 {
        let lo = clamp_safe_volt_uv(vbios_min_uv);
        let hi = clamp_safe_volt_uv(vbios_max_uv);
        let eff_hi = if hi < lo { MAX_SAFE_VOLT_UV } else { hi };
        let v = self.target_volt_uv(ndiv);
        if v < lo {
            lo
        } else if v > eff_hi {
            eff_hi
        } else {
            v
        }
    }

    /// Returns the highest safe GPC NDIV `<= requested` (at or above `MIN_SAFE_GPC_NDIV`)
    /// whose required voltage under this profile fits within `clamp_safe_volt_uv(max_uv)`,
    /// rejecting positive requests below `MIN_SAFE_GPC_NDIV` or above `cap`. Preserves
    /// explicit `requested == 0` (leave boot clocks untouched).
    #[inline]
    pub const fn max_ndiv_for_volt_ceiling_capped(
        self,
        requested: u16,
        max_uv: u32,
        cap: u16,
    ) -> Option<u16> {
        if requested == 0 {
            return Some(0);
        }
        let floor = crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV;
        if requested < floor || requested > cap {
            return None;
        }
        let max_guarded = self.max_guarded_ndiv();
        let start = if requested > max_guarded {
            max_guarded
        } else {
            requested
        };
        self.highest_backed_ndiv(start, floor, clamp_safe_volt_uv(max_uv))
    }

    const fn highest_backed_ndiv(self, mut ndiv: u16, floor: u16, uv: u32) -> Option<u16> {
        while ndiv >= floor {
            if self.rail_uv_supports_ndiv(uv, ndiv) {
                return Some(ndiv);
            }
            if ndiv == floor {
                break;
            }
            ndiv -= 1;
        }
        None
    }

    /// Returns the required LOGIC rail voltage (uV) to safely authorize `ndiv` within the
    /// `[vbios_min_uv, vbios_max_uv]` envelope, or `None` if `ndiv` exceeds
    /// [`Self::max_guarded_ndiv`], the raw envelope is inverted (`vbios_max_uv < vbios_min_uv`)
    /// or disjoint from `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`, or the effective ceiling is
    /// below `ndiv`'s calibrated voltage requirement.
    #[inline]
    pub const fn required_volt_uv_bounded(
        self,
        ndiv: u16,
        vbios_min_uv: u32,
        vbios_max_uv: u32,
    ) -> Option<u32> {
        if vbios_min_uv > vbios_max_uv
            || vbios_max_uv < MIN_SAFE_VOLT_UV
            || vbios_min_uv > MAX_SAFE_VOLT_UV
        {
            return None;
        }
        let Some(v) = self.required_volt_uv(ndiv) else {
            return None;
        };
        let lo = clamp_safe_volt_uv(vbios_min_uv);
        let hi = clamp_safe_volt_uv(vbios_max_uv);
        if v > hi {
            None
        } else if v < lo {
            Some(lo)
        } else {
            Some(v)
        }
    }

    /// Returns `true` iff a measured rail voltage `rail_uv` backs active-P0 `ndiv` under this
    /// profile (always `false` when `ndiv > self.max_guarded_ndiv()`).
    ///
    /// Does not clamp `rail_uv` upward to [`MIN_SAFE_VOLT_UV`]; callers must exclude PRI bus
    /// faults and invalid hardware reads before passing `rail_uv`.
    #[inline]
    pub const fn rail_uv_supports_ndiv(self, rail_uv: u32, ndiv: u16) -> bool {
        match self.required_volt_uv(ndiv) {
            Some(req) => rail_uv >= req,
            None => false,
        }
    }

    /// Exact inverse of [`Self::required_volt_uv`] above `BOOT_VOLT_MAX_GPC_NDIV` (`172`):
    /// returns the highest GPC NDIV in `173..=self.max_guarded_ndiv()` backed by measured
    /// `rail_uv`, or `None` when `rail_uv` is below the `173`-NDIV threshold.
    #[inline]
    pub const fn max_gpc_ndiv_for_rail_uv(self, rail_uv: u32) -> Option<u16> {
        self.highest_backed_ndiv(
            self.max_guarded_ndiv(),
            crate::gpu::gv100_p0_boost::BOOT_VOLT_MAX_GPC_NDIV + 1,
            rail_uv,
        )
    }
}

/// Computes the target LOGIC rail voltage (uV) for `ndiv` bounded by the card's own VBIOS
/// `[vbios_min_uv, vbios_max_uv]` envelope (itself clamped inside `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`).
#[inline]
pub const fn target_volt_uv_for_ndiv_bounded(
    ndiv: u16,
    vbios_min_uv: u32,
    vbios_max_uv: u32,
) -> u32 {
    VfCurveProfile::Standard.target_volt_uv_bounded(ndiv, vbios_min_uv, vbios_max_uv)
}

/// Returns the highest safe GPC NDIV `<= requested_ndiv` (at or above `74` / 555 MHz)
/// whose calibrated V/F voltage requirement fits within `vbios_max_uv`, or `None` if even
/// the minimum P0 floor (`74`) exceeds `vbios_max_uv`. Preserves explicit `requested_ndiv == 0`
/// (leave boot clocks untouched).
#[inline]
pub const fn max_ndiv_for_volt_ceiling(requested_ndiv: u16, vbios_max_uv: u32) -> Option<u16> {
    VfCurveProfile::Standard.max_ndiv_for_volt_ceiling_capped(
        requested_ndiv,
        vbios_max_uv,
        crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV,
    )
}

/// Returns the required LOGIC rail voltage (uV) to safely authorize `ndiv` within the
/// `[vbios_min_uv, vbios_max_uv]` envelope, or `None` if `ndiv` exceeds `MAX_SAFE_GPC_NDIV`,
/// the envelope is inverted (`max < min`) or disjoint from `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`,
/// or `vbios_max_uv` is below `ndiv`'s calibrated voltage requirement.
#[inline]
pub const fn required_volt_uv_for_ndiv(
    ndiv: u16,
    vbios_min_uv: u32,
    vbios_max_uv: u32,
) -> Option<u32> {
    VfCurveProfile::Standard.required_volt_uv_bounded(ndiv, vbios_min_uv, vbios_max_uv)
}

/// Computes the next safe voltage step from `current_uv` toward `target_uv` in EITHER direction
/// (downward from P0 boost or upward from P8 idle) while enforcing
/// `0 < |current_uv - encoded_uv| <= MAX_VOLT_STEP_UV`.
#[inline]
pub const fn next_safe_restore_step_uv(current_uv: u32, target_uv: u32) -> Option<u32> {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv == clamped_target {
        return None;
    }
    let encoded_uv = clamp_safe_volt_uv(next_volt_step_uv(current_uv, clamped_target));
    if encoded_uv == current_uv {
        return None;
    }
    let delta = current_uv.abs_diff(encoded_uv);
    if delta == 0 || delta > MAX_VOLT_STEP_UV {
        None
    } else {
        Some(encoded_uv)
    }
}

/// Computes the next safe voltage step from `current_uv` toward `target_uv` (`<= 25 mV` delta).
#[inline]
pub const fn next_volt_step_uv(current_uv: u32, target_uv: u32) -> u32 {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv < clamped_target {
        let next = current_uv.saturating_add(MAX_VOLT_STEP_UV);
        if next > clamped_target {
            clamped_target
        } else {
            next
        }
    } else if current_uv > clamped_target {
        let next = current_uv.saturating_sub(MAX_VOLT_STEP_UV);
        if next < clamped_target {
            clamped_target
        } else {
            next
        }
    } else {
        clamped_target
    }
}

/// Computes the next downward rollback voltage actually encodable by
/// `init_volt_set_voltage_rpc` (after `clamp_safe_volt_uv`) while enforcing
/// `0 < current_uv - encoded_uv <= MAX_VOLT_STEP_UV`.
///
/// Returns `None` if `current_uv <= clamp_safe_volt_uv(target_uv)` or if clamping
/// to `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]` would cause a downward jump larger
/// than `MAX_VOLT_STEP_UV` (e.g. `current_uv > MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV`).
#[inline]
pub const fn next_safe_rollback_step_uv(current_uv: u32, target_uv: u32) -> Option<u32> {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv <= clamped_target {
        return None;
    }
    let encoded_uv = clamp_safe_volt_uv(next_volt_step_uv(current_uv, clamped_target));
    if encoded_uv >= current_uv || current_uv - encoded_uv > MAX_VOLT_STEP_UV {
        None
    } else {
        Some(encoded_uv)
    }
}

/// Paces the voltage requests of the runtime tick while the PMU does not answer.
///
/// An unanswered request blocks the runtime thread for the GPU's default timeout
/// (4 s on bare metal), and that thread also serves GR resets and HSHUB updates, whose
/// requesters give up after 5 s. So after each unanswered request the next one waits
/// 1, 2, 4, 8, 16 and then every 32 s: at the ceiling the thread is blocked 4 s out of
/// 36, and a PMU that answers again is noticed within about 32 s. An answer resets it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltAskPacing {
    wait_s: u32,
    next_ns: u64,
}

impl VoltAskPacing {
    pub const MAX_WAIT_S: u32 = 32;

    pub const fn new() -> Self {
        Self {
            wait_s: 0,
            next_ns: 0,
        }
    }

    /// Whether a request may be sent at `now_ns`.
    pub const fn due(&self, now_ns: u64) -> bool {
        now_ns >= self.next_ns
    }

    /// Records how the requests that ended at `now_ns` went.
    pub const fn record(&mut self, now_ns: u64, answered: bool) {
        if answered {
            *self = Self::new();
            return;
        }
        self.wait_s = match self.wait_s {
            0 => 1,
            wait_s if wait_s >= Self::MAX_WAIT_S / 2 => Self::MAX_WAIT_S,
            wait_s => wait_s * 2,
        };
        self.next_ns = now_ns.saturating_add(self.wait_s as u64 * 1_000_000_000);
    }
}

impl Default for VoltAskPacing {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of GV100 PMU `RM_PMU_UNIT_VOLT` startup initialization and upward voltage
/// stepping, keeping the upper-bound rollback estimate distinct from the last verified
/// live voltage reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuVoltInitResult {
    pub raised: bool,
    pub volt_ambig_or_changed: bool,
    /// Last voltage confirmed by the PMU (`measured_boot_uv`, updated only after a
    /// `VOLT_SET_VOLTAGE` RPC returns `NvStatus::OK`), or `None` if no live PMU
    /// reading was obtained or a later SET was published without being confirmed: the
    /// rail may then have moved. Safe to publish to live hwmon telemetry.
    pub verified_uv: Option<u32>,
    /// Upper-bound rail voltage estimate for rollback/recovery (`cur_uv.max(last_submitted_uv)`
    /// when any `VOLT_SET_VOLTAGE` RPC was published to the FBQ, else `boot_uv`).
    /// Never published to hwmon when a SET outcome is unknown.
    pub rollback_uv: u32,
    /// Baseline voltage (`boot_uv`) used as the rollback target if no prior pending
    /// target was inherited.
    pub orig_uv: u32,
    /// Whether `VOLT_LOAD` succeeded during this startup pass.
    pub loaded: bool,
}

/// Builds a [`PmuVoltInitResult`] separating the last verified rail voltage (`verified_uv`)
/// from the conservative upper-bound rollback estimate (`rollback_uv`).
#[inline]
pub const fn build_pmu_volt_init_result(
    volt_loaded: bool,
    measured_boot_uv: Option<u32>,
    cur_uv: u32,
    last_submitted_uv: u32,
    set_submitted: bool,
    set_st: u32,
    pwm_increased: bool,
) -> PmuVoltInitResult {
    let (has_boot, boot_uv) = match measured_boot_uv {
        Some(uv) => (true, uv),
        None => (false, BOOT_VOLT_UV),
    };
    let raised = volt_loaded && has_boot && set_st == 0 && pwm_increased;
    let volt_ambig_or_changed =
        volt_loaded && has_boot && (set_submitted || cur_uv > boot_uv || pwm_increased);
    let unconfirmed_set = set_submitted && last_submitted_uv > cur_uv;
    let verified_uv = if volt_loaded && has_boot && !unconfirmed_set {
        Some(cur_uv)
    } else {
        None
    };
    let rollback_uv = if volt_loaded && has_boot && set_submitted {
        if cur_uv > last_submitted_uv {
            cur_uv
        } else {
            last_submitted_uv
        }
    } else {
        boot_uv
    };
    PmuVoltInitResult {
        raised,
        volt_ambig_or_changed,
        verified_uv,
        rollback_uv,
        orig_uv: boot_uv,
        loaded: volt_loaded,
    }
}

/// Chooses the voltage (in µV) safe to publish to live hwmon telemetry at startup:
/// always prefer a live PMU-verified reading; otherwise publish nominal `BOOT_VOLT_UV`
/// only when no pending rollback estimate is active (`None` if a pending recovery record
/// exists: telemetry then reads the rail PWM, never the unverified rollback estimate).
#[inline]
pub const fn startup_hwmon_volt_uv(
    verified_uv: Option<u32>,
    has_pending_volt: bool,
) -> Option<u32> {
    match verified_uv {
        Some(uv) => Some(uv),
        None if has_pending_volt => None,
        None => Some(BOOT_VOLT_UV),
    }
}

/// Lower bound (in uV) for a plausible live PMU `VOLT_RAIL_GET_VOLTAGE` reply.
pub const PMU_LIVE_VOLT_MIN_UV: u32 = 500_000;
/// Upper bound (in uV) for a plausible live PMU `VOLT_RAIL_GET_VOLTAGE` reply.
pub const PMU_LIVE_VOLT_MAX_UV: u32 = 1_200_000;
const VID_PWM_FIELD_MASK: u32 = 0x0fff;

/// Returns `true` when `uv` lies within the plausible live PMU
/// `VOLT_RAIL_GET_VOLTAGE` reply window ([`PMU_LIVE_VOLT_MIN_UV`]..=[`PMU_LIVE_VOLT_MAX_UV`]).
#[inline]
pub const fn is_valid_pmu_live_volt_uv(uv: u32) -> bool {
    uv >= PMU_LIVE_VOLT_MIN_UV && uv <= PMU_LIVE_VOLT_MAX_UV
}

/// Extracts validated 12-bit `(period, duty)` geometry from raw `(VID0_PWM_0, VID0_PWM_1)`
/// register words (`_nv059253rm`: `period = pwm0 & 0x0fff`, `duty = pwm1 & 0x0fff`).
///
/// Rejects PRI-fault words via [`is_pri_fault_word`] before bit extraction, and rejects
/// zero period, zero duty, or `duty > period`. Preserves words with `VID_PWM_TRIGGER` set
/// as valid geometry so callers can keep pending readings distinct from invalid reads.
#[inline]
pub const fn decode_vid0_pwm_raw(pwm0: u32, pwm1: u32) -> Option<(u32, u32)> {
    if is_pri_fault_word(pwm0) || is_pri_fault_word(pwm1) {
        return None;
    }
    let period = pwm0 & VID_PWM_FIELD_MASK;
    let duty = pwm1 & VID_PWM_FIELD_MASK;
    if period == 0 || duty == 0 || duty > period {
        return None;
    }
    Some((period, duty))
}

/// Upper bound (in uV) for a plausible decoded BAR0 `VID0_PWM` rail reading.
pub const PWM_RAIL_MAX_UV: u32 = 1_500_000;

/// Signed `VOLT_DEVICE_PWM` voltage scale and single-step quantum (uV).
///
/// Consumes `(volt_base_uv, volt_offset_scale_uv, pwm_quantum_uv())` directly from
/// VBIOS `VOLT_DEVICE` configuration without recomputing the quantum or coupling to
/// VBIOS table parsing.
///
/// Stock 580.178.04 hardware semantics:
/// - `_nv016580rm` (`0x9d2eda..0x9d2eec`) requires both `base_uv != 0` and
///   `offset_scale_uv != 0`.
/// - `_nv000275rm` (`0x2a9d3a..0x2a9d72`) inverts hardware duty when
///   `offset_scale_uv < 0` (`eff_duty = period - duty`) and evaluates
///   `base_uv + (eff_duty * offset_scale_uv) / period` with signed 64-bit
///   truncating division.
/// - `_nv059253rm` (`thermPwmGetParameters_GP100`, `0xa8a130`) extracts 12-bit
///   `period = VID0_PWM_0 & 0x0fff`, `duty = VID0_PWM_1 & 0x0fff`, and
///   `bDone = (~VID0_PWM_1) >> 31` (`VID_PWM_TRIGGER` clear means settled).
///
/// Scope boundary: `PwmVoltScale` stores only the linear scale and single-step
/// quantum. It does not store VBIOS configured `raw_period`, duty stride, board
/// rail `[min_uv, max_uv]` bounds, or a board-specific maximum acceptable quantum;
/// callers must validate those independently before any live clock or voltage use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwmVoltScale {
    pub base_uv: i32,
    pub offset_scale_uv: i32,
    pub quantum_uv: u32,
}

impl PwmVoltScale {
    /// Standard GV100 (Tesla V100 / Quadro GV100) `VOLT_DEVICE_PWM` scale
    /// (`base = 300 mV`, `offset_scale = +1,000 mV`, `quantum = 6,250 uV`).
    pub const STANDARD: Self = Self {
        base_uv: 300_000,
        offset_scale_uv: 1_000_000,
        quantum_uv: VOLT_STEP_UV,
    };

    /// Returns `true` when the scale and single-step quantum satisfy both stock
    /// non-zero scale requirements and replacement-driver quantum bounds.
    ///
    /// Rejects zero, full-span (`quantum_uv >= |offset_scale_uv|`), and oversized
    /// (`> PWM_RAIL_MAX_UV`) quanta rather than silently clamping or substituting a
    /// default so degenerate single-point VBIOS configurations cannot weaken the
    /// cross-check. Coarse multi-point scales whose quantum is strictly less than
    /// `|offset_scale_uv|` remain numerically valid here; callers must reject
    /// unsupported coarse scales for their board before live use.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.base_uv != 0
            && self.offset_scale_uv != 0
            && self.quantum_uv != 0
            && self.quantum_uv < self.offset_scale_uv.unsigned_abs()
            && self.quantum_uv <= PWM_RAIL_MAX_UV
    }

    /// Decodes a raw `(VID0_PWM_0, VID0_PWM_1)` register pair while keeping settled,
    /// pending-trigger, and invalid readings distinct.
    ///
    /// Delegates PRI-fault (`0xffff_ffff`, `0xbad0_xxxx`, `0xbadf_xxxx`) and 12-bit
    /// `(period, duty)` validation to [`decode_vid0_pwm_raw`] before inspecting
    /// [`VID_PWM_TRIGGER`], so a bus fault with bit 31 set never reports
    /// [`VidPwmSample::Pending`].
    #[inline]
    pub const fn decode_sample(self, pwm0: u32, pwm1: u32) -> VidPwmSample {
        if !self.is_valid() {
            return VidPwmSample::Invalid;
        }
        let Some((period, duty)) = decode_vid0_pwm_raw(pwm0, pwm1) else {
            return VidPwmSample::Invalid;
        };
        let eff_duty = if self.offset_scale_uv < 0 {
            period - duty
        } else {
            duty
        };
        let delta = ((eff_duty as i64) * (self.offset_scale_uv as i64)) / (period as i64);
        let uv = (self.base_uv as i64) + delta;
        if uv <= 0 || uv > PWM_RAIL_MAX_UV as i64 {
            return VidPwmSample::Invalid;
        }
        let reading = VidPwmReading {
            period,
            duty,
            rail_uv: uv as u32,
        };
        if (pwm1 & VID_PWM_TRIGGER) != 0 {
            VidPwmSample::Pending(reading)
        } else {
            VidPwmSample::Settled(reading)
        }
    }
}

/// Decoded hardware `VID0_PWM` geometry and calculated LOGIC rail voltage (uV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VidPwmReading {
    pub period: u32,
    pub duty: u32,
    pub rail_uv: u32,
}

/// Classification of a decoded `(VID0_PWM_0, VID0_PWM_1)` sample.
///
/// Keeping [`VidPwmSample::Pending`] distinct from [`VidPwmSample::Invalid`] preserves
/// stock `_nv059253rm` semantics: conservative downclock/cap paths can inspect
/// [`VidPwmSample::reading`] instead of blindly mapping pending to `None`, while
/// raise-clock verification ([`VerifiedRail`]) strictly requires [`VidPwmSample::Settled`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VidPwmSample {
    /// Valid `(period, duty)` with [`VID_PWM_TRIGGER`] clear (`bDone = 1`).
    Settled(VidPwmReading),
    /// Valid `(period, duty)` with [`VID_PWM_TRIGGER`] set (`bDone = 0`): a hardware
    /// PWM update is still pending latch and cannot certify a settled rail.
    Pending(VidPwmReading),
    /// PRI fault, invalid scale, zero period/duty, `duty > period`, or out-of-range rail.
    Invalid,
}

impl VidPwmSample {
    /// Returns the decoded reading only when the hardware PWM is settled (`bDone = 1`).
    #[inline]
    pub const fn settled(self) -> Option<VidPwmReading> {
        match self {
            Self::Settled(reading) => Some(reading),
            Self::Pending(_) | Self::Invalid => None,
        }
    }

    /// Returns the decoded reading for both settled and pending samples (`None` only for
    /// [`Self::Invalid`]), allowing conservative cap/telemetry paths to retain a low-rail
    /// reading when [`VID_PWM_TRIGGER`] is still set.
    #[inline]
    pub const fn reading(self) -> Option<VidPwmReading> {
        match self {
            Self::Settled(reading) | Self::Pending(reading) => Some(reading),
            Self::Invalid => None,
        }
    }

    #[inline]
    pub const fn is_settled(self) -> bool {
        matches!(self, Self::Settled(_))
    }

    #[inline]
    pub const fn is_pending(self) -> bool {
        matches!(self, Self::Pending(_))
    }
}

/// Reason a PMU + BAR0 `VID0_PWM` rail cross-check failed to certify [`VerifiedRail`].
///
/// Variants are ordered by deterministic check precedence:
/// `InvalidScale -> InvalidPwm -> PendingPwm -> ChangedPwm -> InvalidPmu -> QuantumMismatch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailVerifyError {
    /// Supplied [`PwmVoltScale`] failed [`PwmVoltScale::is_valid`].
    InvalidScale,
    /// One or more raw `VID0_PWM` words decoded to [`VidPwmSample::Invalid`].
    InvalidPwm,
    /// One or more raw `VID0_PWM` words decoded to [`VidPwmSample::Pending`].
    PendingPwm,
    /// Two settled `VID0_PWM` reads differed in `(period, duty)` across the check window.
    ChangedPwm,
    /// Live PMU `VOLT_RAIL_GET_VOLTAGE` reading failed [`is_valid_pmu_live_volt_uv`].
    InvalidPmu,
    /// Settled `VID0_PWM` and live PMU readings differed by at least one `quantum_uv`.
    QuantumMismatch,
}

/// Replacement-driver proof token representing pure numeric cross-check agreement
/// (`|pmu_uv - pwm_uv| < quantum_uv`) between a settled BAR0 `VID0_PWM` reading
/// and a live PMU `VOLT_RAIL_GET_VOLTAGE` reading.
///
/// This cross-check is replacement-driver defense-in-depth (stock 580.178.04 RM
/// delegates runtime rail control to PMU and does not cross-check PMU replies against
/// BAR0 `VID0_PWM`). Fields are private so callers cannot manufacture a `VerifiedRail`
/// from a [`VidPwmSample::Pending`] or unverified reading:
/// - **Raising clocks:** feed [`Self::lower_uv`] into the board V/F curve policy.
/// - **Rollback / upper-bound tracking:** use [`Self::upper_uv`] so teardown never
///   underestimates rail voltage.
/// - **Downclocking:** lowering clocks toward idle does not require a `VerifiedRail`.
/// - **Settlement checks:** [`Self::within_quantum_of`] and [`Self::drop_settled_at`]
///   inspect both endpoints (`lower_uv` and `upper_uv`), preventing a lower PMU reading
///   from masking a still-elevated BAR0 PWM endpoint.
///
/// **Boundary — separate caller responsibilities before live use:**
/// `VerifiedRail` and its settlement helpers verify only numeric readback agreement
/// under the supplied [`PwmVoltScale`]. Two identical settled samples do **not**
/// validate VBIOS configured `raw_period`, reachable duty/stride membership, board
/// rail `[min_uv, max_uv]` bounds, or safe ramp step size ([`MAX_VOLT_STEP_UV`]).
/// For example, `(160, 72)` and `(80, 36)` both decode to `750,000 uV` under
/// [`PwmVoltScale::STANDARD`]: [`Self::verify_stable`] rejects `(160, 72) -> (80, 36)`
/// as [`RailVerifyError::ChangedPwm`], but passing `(80, 36)` twice succeeds even if
/// the board's configured VBIOS period is `160`. Callers must never pass a measured
/// pair as its own expected configuration; before live authorization they must
/// independently check configured geometry (`rail.period()`), reachable duty
/// membership, rail bounds, retain [`MAX_VOLT_STEP_UV`], and reject unsupported
/// coarse scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedRail {
    pmu_uv: u32,
    pwm: VidPwmReading,
    quantum_uv: u32,
}

impl VerifiedRail {
    #[inline]
    const fn verify_reading(
        scale: PwmVoltScale,
        pmu_uv: u32,
        pwm: VidPwmReading,
    ) -> Result<Self, RailVerifyError> {
        if !is_valid_pmu_live_volt_uv(pmu_uv) {
            return Err(RailVerifyError::InvalidPmu);
        }
        if pmu_uv.abs_diff(pwm.rail_uv) >= scale.quantum_uv {
            return Err(RailVerifyError::QuantumMismatch);
        }
        Ok(Self {
            pmu_uv,
            pwm,
            quantum_uv: scale.quantum_uv,
        })
    }

    /// Verifies a single settled BAR0 `(pwm0, pwm1)` snapshot against a live `pmu_uv`
    /// reading within strictly less than `scale.quantum_uv`.
    ///
    /// Does not validate VBIOS configured period, duty stride membership, rail bounds,
    /// or safe step size; callers must check those separately before live use.
    #[inline]
    pub const fn verify(
        scale: PwmVoltScale,
        pmu_uv: u32,
        pwm0: u32,
        pwm1: u32,
    ) -> Result<Self, RailVerifyError> {
        if !scale.is_valid() {
            return Err(RailVerifyError::InvalidScale);
        }
        let pwm = match scale.decode_sample(pwm0, pwm1) {
            VidPwmSample::Settled(reading) => reading,
            VidPwmSample::Pending(_) => return Err(RailVerifyError::PendingPwm),
            VidPwmSample::Invalid => return Err(RailVerifyError::InvalidPwm),
        };
        Self::verify_reading(scale, pmu_uv, pwm)
    }

    /// Verifies two BAR0 `(pwm0, pwm1)` snapshots (for example before/after a PMU RPC,
    /// or retained expected vs. live Phase 3 words) both decode as settled
    /// ([`VID_PWM_TRIGGER`] clear) with matching 12-bit `(period, duty)`, and agree
    /// with `pmu_uv` within strictly less than `scale.quantum_uv`.
    ///
    /// Matching `(before_pwm, after_pwm)` inputs certify only equality of the two
    /// decoded settled endpoints: they provide **no** proof of continuous hardware
    /// stability, freshness, or exclusion of an intervening transition (such as
    /// `160/72 -> 160/71 -> 160/72` or pending-to-settled between reads), and
    /// retained expected vs. live inputs need not both be live hardware observations.
    /// They also do not validate VBIOS configured period, reachable duty membership,
    /// or rail bounds (for example `(80, 36)` passed twice verifies at `750,000 uV`
    /// even when VBIOS configured period `160` (`160/72`)). Never pass a measured
    /// pair as its own expected configuration.
    #[inline]
    pub const fn verify_stable(
        scale: PwmVoltScale,
        pmu_uv: u32,
        before_pwm: (u32, u32),
        after_pwm: (u32, u32),
    ) -> Result<Self, RailVerifyError> {
        if !scale.is_valid() {
            return Err(RailVerifyError::InvalidScale);
        }
        let pwm = match (
            scale.decode_sample(before_pwm.0, before_pwm.1),
            scale.decode_sample(after_pwm.0, after_pwm.1),
        ) {
            (VidPwmSample::Invalid, _) | (_, VidPwmSample::Invalid) => {
                return Err(RailVerifyError::InvalidPwm);
            }
            (VidPwmSample::Pending(_), _) | (_, VidPwmSample::Pending(_)) => {
                return Err(RailVerifyError::PendingPwm);
            }
            (VidPwmSample::Settled(before), VidPwmSample::Settled(after)) => {
                if before.period != after.period || before.duty != after.duty {
                    return Err(RailVerifyError::ChangedPwm);
                }
                before
            }
        };
        Self::verify_reading(scale, pmu_uv, pwm)
    }

    #[inline]
    pub const fn pmu_uv(self) -> u32 {
        self.pmu_uv
    }

    #[inline]
    pub const fn pwm(self) -> VidPwmReading {
        self.pwm
    }

    #[inline]
    pub const fn pwm_uv(self) -> u32 {
        self.pwm.rail_uv
    }

    #[inline]
    pub const fn period(self) -> u32 {
        self.pwm.period
    }

    #[inline]
    pub const fn duty(self) -> u32 {
        self.pwm.duty
    }

    #[inline]
    pub const fn quantum_uv(self) -> u32 {
        self.quantum_uv
    }

    /// Conservative lower endpoint `min(pmu_uv, pwm_uv)` for raise-clock authorization.
    #[inline]
    pub const fn lower_uv(self) -> u32 {
        if self.pmu_uv < self.pwm.rail_uv {
            self.pmu_uv
        } else {
            self.pwm.rail_uv
        }
    }

    /// Conservative upper endpoint `max(pmu_uv, pwm_uv)` for rollback/upper-bound tracking.
    #[inline]
    pub const fn upper_uv(self) -> u32 {
        if self.pmu_uv > self.pwm.rail_uv {
            self.pmu_uv
        } else {
            self.pwm.rail_uv
        }
    }

    /// Maximum distance in uV from `target_uv` across both verified endpoints.
    #[inline]
    pub const fn max_distance_to(self, target_uv: u32) -> u32 {
        let d_lo = self.lower_uv().abs_diff(target_uv);
        let d_hi = self.upper_uv().abs_diff(target_uv);
        if d_lo > d_hi {
            d_lo
        } else {
            d_hi
        }
    }

    /// Returns `true` only when BOTH `lower_uv` and `upper_uv` are strictly less than
    /// `quantum_uv` from `target_uv` (exact target / Phase 3 / ramp-step settlement).
    ///
    /// Pure numeric `< quantum_uv` check: callers must independently reject unsupported
    /// coarse scales, validate configured geometry/duty membership, and enforce rail
    /// bounds and [`MAX_VOLT_STEP_UV`] before live use.
    #[inline]
    pub const fn within_quantum_of(self, target_uv: u32) -> bool {
        self.max_distance_to(target_uv) < self.quantum_uv
    }

    /// Returns `true` when a downward idle drop has settled at or below `target_uv`, or
    /// strictly less than `quantum_uv` above `target_uv`, checked on [`Self::upper_uv`]
    /// so a still-elevated BAR0 PWM endpoint cannot be masked by a lower PMU reading.
    ///
    /// Intentionally accepts rails settled below `target_uv` (unlike bidirectional
    /// [`Self::within_quantum_of`]) and evaluates pure numeric `< quantum_uv` bounds:
    /// callers must reject unsupported coarse scales and validate rail bounds separately.
    #[inline]
    pub const fn drop_settled_at(self, target_uv: u32) -> bool {
        let hi = self.upper_uv();
        hi <= target_uv || hi - target_uv < self.quantum_uv
    }

    /// Returns `true` when this reading settled within one quantum of `next_uv` and
    /// strictly reduced the worst-case endpoint distance to `target_uv` versus `prev`.
    ///
    /// Pure numeric worst-case distance check: can return `true` with an unchanged BAR0
    /// PWM duty when the live PMU reading moved closer to `target_uv` while remaining
    /// within `< quantum_uv` of `next_uv`, and does not enforce [`MAX_VOLT_STEP_UV`],
    /// configured period/duty membership, or board-specific maximum quantum limits.
    #[inline]
    pub const fn step_settled_toward(self, prev: Self, next_uv: u32, target_uv: u32) -> bool {
        self.within_quantum_of(next_uv)
            && self.max_distance_to(target_uv) < prev.max_distance_to(target_uv)
    }
}

/// Parsed VBIOS `BIT 'P'` `P[20]` `VOLT_DEVICE` entry (v1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosVoltDevice {
    pub index: u8,
    pub dev_type: u8,
    pub pwm_period_raw: u32,
    pub volt_step_uv: u32,
    pub min_uv: u32,
    pub max_uv: u32,
}

/// Parses active `VOLT_DEVICE` entries from VBIOS `BIT 'P'` `P[20]` (v1.0, `esz = 28`).
pub fn parse_vbios_volt_devices(table: &[u8], out: &mut [VbiosVoltDevice; 4]) -> usize {
    if table.len() < 4 || (table[0] & 0xf0) != 0x10 {
        return 0;
    }
    let hsz = usize::from(table[1]);
    let esz = usize::from(table[2]);
    let ecnt = usize::from(table[3]);
    if esz < 24 || hsz > table.len() {
        return 0;
    }
    let mut n = 0usize;
    for idx in 0..ecnt.min(32) {
        let Some(off) = idx.checked_mul(esz).and_then(|d| hsz.checked_add(d)) else {
            break;
        };
        let Some(end) = off.checked_add(esz) else {
            break;
        };
        let Some(e) = table.get(off..end) else {
            break;
        };
        let dev_type = e[0];
        if dev_type == 0 || dev_type == 0xff {
            continue;
        }
        if n >= out.len() {
            break;
        }
        // On GV100 P[20] (28-byte entry): step_uv is at +24..+26 (`0x1388` = 5,000 uV).
        let step_uv = if esz >= 26 {
            u32::from(le::u16(e, 24))
        } else {
            5_000
        };
        out[n] = VbiosVoltDevice {
            index: idx as u8,
            dev_type,
            pwm_period_raw: 0x00a0,
            volt_step_uv: if step_uv == 0 { 5_000 } else { step_uv },
            min_uv: MIN_SAFE_VOLT_UV,
            max_uv: MAX_SAFE_VOLT_UV,
        };
        n += 1;
    }
    n
}

fn write_volt_e32_grp_hdr(buf: &mut [u8], class_id: u8, obj_mask: u32) {
    le::idx::zero(buf);
    let slots = (32 - obj_mask.leading_zeros()) as u8;
    write_boardobjgrp_e32_header(buf, class_id, slots, obj_mask);
}

/// Serializes the GV100 `THERM_DEVICE` BOARDOBJGRP header (`0x10` bytes, PMU `0x08d80`).
pub fn write_therm_device_grp_hdr(buf: &mut [u8; THERM_DEVICE_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_THERM_DEVICE, obj_mask);
}

/// Serializes GV100 `RM_PMU_THERM_THERM_DEVICE_GPU_BOARDOBJ_SET` (`0x20` bytes,
/// PMU `0x08cee` -> `0x08dcb` -> `0x08dc5` -> `0x08d7a`: internal GPU TSENSE, type `0x01`).
pub fn write_therm_device_gpu_entry(buf: &mut [u8; THERM_DEVICE_ENTRY_BYTES]) {
    write_therm_device_entry(buf, 0x01, 0);
}

fn write_therm_device_entry(buf: &mut [u8; THERM_DEVICE_ENTRY_BYTES], class: u8, selector: u8) {
    le::idx::zero(buf);
    buf[0x00] = class;
    buf[0x06] = selector;
}

/// Encodes a default GV100 THERM_DEVICE descriptor for a caller-admitted device.
/// `class` is the RM THERM_DEVICE class, and the selector is the admitted
/// MAX6649 device selector or GPC SCI site selector. Combined GPC and combined HBM2
/// have no selector. An unsupported class or mismatched selector leaves `buf` untouched.
pub fn write_gv100_therm_device_default_entry(
    buf: &mut [u8; THERM_DEVICE_ENTRY_BYTES],
    class: u8,
    selector: Option<u8>,
) -> Option<()> {
    // _nv018080rm writes the class; _nv016187rm and _nv016191rm add the selector.
    let selector = match (class, selector) {
        (0x02 | 0x10, Some(value)) => value,
        (0x03 | 0x11, None) => 0,
        _ => return None,
    };
    write_therm_device_entry(buf, class, selector);
    Some(())
}

/// Serializes the GV100 `THERM_CHANNEL` BOARDOBJGRP header (`0x30` bytes, PMU `0x08e5a`).
/// PMU `0x08ea6..0x08eae` requires `hdr[0] == 0x02` (`BOARDOBJGRP_TYPE_E255`) and rewrites
/// it to `0x01` (`E32`) before calling `boardObjGrpHdrSet_E32` (`0x17a0f`).
pub fn write_therm_channel_grp_hdr(buf: &mut [u8; THERM_CHANNEL_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_THERM_CHANNEL, obj_mask);
    buf[0x00] = 0x02; // RM_PMU_BOARDOBJGRP_TYPE_E255 (required by PMU 0x08ea8)
}

/// Signed SFXP8.8 values from a GV100 VBIOS Thermal Adjustment row (`_nv000261rm`).
#[derive(Clone, Copy)]
pub struct ThermChannelCalibration {
    pub scaling: i16,
    pub offset_sw: i16,
}

impl ThermChannelCalibration {
    /// Stock `_nv016161rm` (`0xa779c2..0xa77a25`) rounds by the sign of the
    /// low 32-bit product when bit 7 is set, then adds the signed offset.
    fn scale_bound(self, temp: i32) -> i32 {
        let product = temp.wrapping_mul(i32::from(self.scaling));
        let mut scaled = product >> 8;
        if product & 0x80 != 0 {
            scaled += if product < 0 { -1 } else { 1 };
        }
        scaled + i32::from(self.offset_sw)
    }
}

#[derive(Default)]
struct ThermChannelDeviceRow {
    scaling_enabled: bool,
    scaling: i16,
    offset_sw: i16,
    range_valid: bool,
    min_temp: i32,
    max_temp: i32,
    channel_type: u8,
    device: u8,
    provider: u8,
}

impl ThermChannelDeviceRow {
    // _nv018080rm writes the class. _nv058885rm writes the common state and
    // _nv016153rm writes the device/provider pair. The auxiliary state at
    // +0x14/+0x15/+0x18 is zero for these default-state GV100 rows.
    fn write(self, buf: &mut [u8; THERM_CHANNEL_ENTRY_BYTES]) {
        le::idx::zero(buf);
        buf[0x00] = 0x01; // NV2080_CTRL_THERMAL_THERM_CHANNEL_CLASS_DEVICE
        buf[0x04] = u8::from(self.scaling_enabled);
        le::set::u16(buf, 0x06, self.scaling as u16);
        le::set::u16(buf, 0x08, self.offset_sw as u16);
        buf[0x0a] = u8::from(self.range_valid);
        le::set::u32(buf, 0x0c, self.min_temp as u32);
        le::set::u32(buf, 0x10, self.max_temp as u32);
        buf[0x1c] = self.channel_type;
        buf[0x24] = self.device;
        buf[0x25] = self.provider;
    }
}

/// Serializes an initialized GV100 internal GPU thermal channel for device 0.
/// The caller supplies the resolved channel type, GPU provider and optional
/// calibration. Absent calibration uses stock unity scaling with scaling disabled.
/// Stock `_nv016161rm` obtains the provider's range before applying calibration.
/// Returns `None` for provider indices 10 or greater and leaves `buf` untouched.
pub fn write_therm_channel_device_entry_calibrated(
    buf: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    channel_type: u8,
    provider: u8,
    calibration: Option<ThermChannelCalibration>,
) -> Option<()> {
    write_gv100_therm_channel_device_entry_calibrated(
        buf,
        channel_type,
        0,
        Gv100ThermDeviceClass::Gpu,
        provider,
        calibration,
    )
}

/// THERM_DEVICE classes with verified GV100 provider ranges.
#[derive(Clone, Copy)]
pub enum Gv100ThermDeviceClass {
    Gpu,
    I2cMax6649,
    GpuGpcCombined,
    GpuGpcSci,
    Hbm2Combined,
}

impl Gv100ThermDeviceClass {
    pub(crate) fn provider_bounds(self, provider: u8) -> Option<(i32, i32)> {
        use Gv100ThermDeviceClass::*;
        // _nv016161rm validates the device's provider range before applying calibration.
        // Bounds come from _nv059295rm, _nv059287rm, _nv059289rm and _nv045169rm.
        Some(match (self, provider) {
            (Gpu, 0 | 1 | 4..=9) | (I2cMax6649, 0 | 1) => (-40 << 8, 150 << 8),
            (Gpu, 2 | 3) => (-256 << 8, 0xfff8),
            (GpuGpcCombined, 0) => (-256 << 8, 255 << 8),
            (GpuGpcSci | Hbm2Combined, 0) => (0, 127 << 8),
            _ => return None,
        })
    }
}

/// Encodes one initialized GV100 channel row with zero auxiliary state.
/// The caller has already admitted the device and resolved its E32 slot,
/// THERM_DEVICE class, channel type and optional calibration.
/// An out-of-range slot or provider returns `None` with the row untouched.
pub fn write_gv100_therm_channel_device_entry_calibrated(
    buf: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    channel_type: u8,
    device: u8,
    class: Gv100ThermDeviceClass,
    provider: u8,
    calibration: Option<ThermChannelCalibration>,
) -> Option<()> {
    if u32::from(device) >= u32::BITS {
        return None;
    }
    let (min_temp, max_temp) = class.provider_bounds(provider)?;
    let adjustment = calibration.unwrap_or(ThermChannelCalibration {
        scaling: 0x0100,
        offset_sw: 0,
    });
    ThermChannelDeviceRow {
        scaling_enabled: calibration.is_some(),
        scaling: adjustment.scaling,
        offset_sw: adjustment.offset_sw,
        range_valid: true,
        min_temp: adjustment.scale_bound(min_temp),
        max_temp: adjustment.scale_bound(max_temp),
        channel_type,
        device,
        provider,
    }
    .write(buf);
    Some(())
}

/// Serializes the legacy startup TSENSE row for `therm_dev_idx`, provider 0.
pub fn write_therm_channel_device_entry(
    buf: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    therm_dev_idx: u8,
) {
    ThermChannelDeviceRow {
        max_temp: 125 << 8,
        device: therm_dev_idx,
        ..ThermChannelDeviceRow::default()
    }
    .write(buf);
}

/// Serializes the minimal GV100 `VOLT_DEVICE` BOARDOBJGRP header (`0x10` bytes) for PWM VID0.
pub fn write_volt_device_grp_hdr(buf: &mut [u8; VOLT_DEVICE_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_DEVICE, obj_mask);
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_DEVICE_PWM_BOARDOBJ_SET` (`0x40` bytes,
/// `_nv018080rm` + `_nv060674rm` + `_nv016576rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25d8a` / `0x25e4f`).
///
/// Sets `voltageMinuV = MIN_SAFE_VOLT_UV` (`650 mV`) and `voltageMaxuV = MAX_SAFE_VOLT_UV`
/// (`1050 mV`) while keeping the hardware PWM base/scale (`300 mV` / `1000 mV`), so
/// `voltDevicePwmDutyCycleCalc` (`0x24ff8`) produces exact hardware duty counts while
/// `voltDeviceRoundVoltage` (`0x22783`) physically refuses to drive the core rail outside
/// `[0.65 V, 1.05 V]` even if a rail limit clamp ever underflows.
pub fn write_volt_device_pwm_entry(
    buf: &mut [u8; VOLT_DEVICE_ENTRY_BYTES],
    raw_period: u32,
    volt_base_uv: i32,
    volt_offset_scale_uv: i32,
) {
    le::idx::zero(buf);
    buf[0x00] = 0x03; // super.type = VOLT_DEVICE_TYPE_PWM (_nv018080rm)
                      // VOLT_DEVICE_SUPER (_nv060674rm): +0x08 switchDelayus, +0x0c voltageMinuV,
                      // +0x10 voltageMaxuV, +0x14 voltStepuV, +0x18/+0x1a u16 overrides (0).
    le::set::u32(buf, 0x08, 128);
    le::set::u32(buf, 0x0c, MIN_SAFE_VOLT_UV);
    le::set::u32(buf, 0x10, MAX_SAFE_VOLT_UV);
    le::set::u32(buf, 0x14, VOLT_STEP_UV);
    // VOLT_DEVICE_PWM (_nv016576rm): +0x1c rawPeriod, +0x20 voltageBaseuV,
    // +0x24 voltageOffsetScaleuV, +0x28 source (THERM_VID_PWM_0 = 4), +0x2c gpioPin,
    // +0x30 hiOffset, +0x34 sourceLo, +0x38 bTrigger, +0x3c reserved.
    le::set::u32(buf, 0x1c, raw_period);
    le::set::u32(buf, 0x20, volt_base_uv as u32);
    le::set::u32(buf, 0x24, volt_offset_scale_uv as u32);
    le::set::u32(buf, 0x28, 0x04);
    buf[0x2c] = 0xff; // gpioPin = INVALID
    le::set::u32(buf, 0x30, 0xffff_ffff); // hiOffset = INVALID (non-IPC)
    le::set::u32(buf, 0x34, 0x0000_0000); // sourceLo
    buf[0x38] = 0x00; // bTrigger = false
}

/// Serializes the GV100 `VOLT_RAIL` BOARDOBJGRP header (`0x20` bytes, `_nv060777rm` `0x6b3c750`).
pub fn write_volt_rail_grp_hdr(
    buf: &mut [u8; VOLT_RAIL_HDR_BYTES],
    obj_mask: u32,
    volt_domain_hal: u8,
) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_RAIL, obj_mask);
    buf[0x0c] = volt_domain_hal;
    le::set::u32(buf, 0x10, obj_mask);
}

/// Serializes the GV100 `VOLT_RAIL` `CMD_GET_STATUS` BOARDOBJGRP header (`0x10` bytes,
/// `_nv060968rm` `0x9cafa3` and PMU ucode `0x24d8c` -> `0x178b1`).
pub fn write_volt_rail_status_grp_hdr(buf: &mut [u8; VOLT_RAIL_STATUS_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_RAIL, obj_mask);
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_RAIL_BOARDOBJ_SET` (`0x50` bytes,
/// `_nv018080rm` + `_nv060754rm` + `_nv060752rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25b92`) for rail 0 (`LOGIC`).
pub fn write_volt_rail_logic_entry(buf: &mut [u8; VOLT_RAIL_ENTRY_BYTES], boot_uv: u32) {
    le::idx::zero(buf);
    buf[0x00] = 0x02; // super.type = VOLT_RAIL (0x02 accepted by PMU 0x25c82)
                      // Five u16 VFE equation indices (+0x06..+0x0f): INVALID (0xffff).
                      // PMU ucode 0x25ba0..0x25c16 halts if any of these is > 0xff and != 0xffff.
    le::set::u16(buf, 0x06, 0xffff); // relLimitVfeEquIdx
    le::set::u16(buf, 0x08, 0xffff); // altRelLimitVfeEquIdx
    le::set::u16(buf, 0x0a, 0xffff); // ovLimitVfeEquIdx
    le::set::u16(buf, 0x0c, 0xffff); // vminLimitVfeEquIdx
    le::set::u16(buf, 0x0e, 0xffff); // voltMarginLimitVfeEquIdx
    buf[0x10] = 0x00; // leakagePwrEquIdx = 0 ([obj + 0x09])
    buf[0x11] = 0x00; // voltDevIdxDefault = 0 ([obj + 0x0b], looked up by VOLT_LOAD 0x24d34)
    buf[0x12] = 0xff; // voltDevIdxIpcVmin = INVALID ([obj + 0x0c])
    buf[0x13] = 0xff; // dynamicPwrEquIdx = 0xff sentinel ([obj + 0x0a])
                      // _nv060754rm (`0x9cebf4..0x9cec40`) + PMU `voltRailConstruct_0x25b92` (`0x25c1d`):
                      // +0x14 clkDomainsProgMask = 0, +0x18 voltDevMask = bit 0 (imported into [pRail+0x10]),
                      // +0x1c clkDomainsMask = 0, +0x20..+0x38 voltDeltauV[6] = 0.
    le::set::u32(buf, 0x18, 0x0000_0001); // voltDevMask = bit 0
    le::set::u32(buf, 0x38, boot_uv); // bootVoltageuV
    buf[0x3c] = 0x01; // voltDomain = LOGIC
    buf[0x3d] = 0x00; // voltDevIdx = 0
    buf[0x3e] = 0x00;
    // VOLT_RAIL_3X (_nv060752rm): +0x44/+0x48 masks = 0, +0x4c adcDevIdx = INVALID.
    le::set::u16(buf, 0x4c, 0xffff);
}

/// Serializes the GV100 `VOLT_POLICY` BOARDOBJGRP header (`0x10` bytes, `_nv016606rm`).
pub fn write_volt_policy_grp_hdr(
    buf: &mut [u8; VOLT_POLICY_HDR_BYTES],
    obj_mask: u32,
    perf_core_vf_seq_policy_idx: u8,
) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_POLICY, obj_mask);
    buf[0x0c] = perf_core_vf_seq_policy_idx;
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_POLICY_SINGLE_RAIL_BOARDOBJ_SET` (`0x20` bytes,
/// `_nv018080rm` + `_nv060723rm` + `_nv060721rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25f37`).
pub fn write_volt_policy_single_rail_entry(buf: &mut [u8; VOLT_POLICY_ENTRY_BYTES], rail_idx: u8) {
    le::idx::zero(buf);
    buf[0x00] = 0x01; // super.type = VOLT_POLICY_TYPE_SINGLE_RAIL (_nv018080rm)
    buf[0x06] = rail_idx; // railIdx (_nv060721rm: 0x6(%r12), PMU 0x25f39: ld.b [r13 + 6])
}

/// Builds a `BOARDOBJ_GRP_CMD` RPC (`_nv012207rm`, `0x14` bytes) for any PMU unit
/// (`UNIT_VOLT = 0x0e`, `UNIT_THERM = 0x14`, etc.).
pub fn build_unit_boardobjgrp_rpc(
    unit_id: u8,
    class_id: u8,
    copy_out: bool,
) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    let mut rpc = [0u8; RPC_SIZE_BOARDOBJGRP_CMD];
    rpc[0] = 0x00;
    rpc[1] = unit_id;
    rpc[2] = FUNC_BOARDOBJ_GRP_CMD;
    rpc[0x10] = class_id;
    rpc[0x11] = u8::from(copy_out);
    rpc
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` RPC (`_nv012207rm`, `0x14` bytes).
pub fn build_volt_boardobjgrp_rpc(class_id: u8, copy_out: bool) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_unit_boardobjgrp_rpc(UNIT_VOLT, class_id, copy_out)
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` `CMD_SET` RPC (`bCopyOut = false`).
pub fn build_volt_boardobjgrp_set_rpc(class_id: u8) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_volt_boardobjgrp_rpc(class_id, false)
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` `CMD_GET_STATUS` RPC (`bCopyOut = true`).
pub fn build_volt_boardobjgrp_get_status_rpc(class_id: u8) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_volt_boardobjgrp_rpc(class_id, true)
}

/// Parsed `RM_PMU_VOLT_VOLT_RAIL_BOARDOBJ_GET_STATUS` entry (`0x60` bytes, PMU ucode `0x2499a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltRailStatus {
    pub cur_uv: u32,
    pub rel_limit_uv: u32,
    pub alt_rel_limit_uv: u32,
    pub ov_limit_uv: u32,
    /// `[pRail + 0x3c]` (`voltMaxLimituV`) — the exact ceiling read by
    /// `voltPolicySetVoltage_SINGLE_RAIL` (`0x254fe` -> `0x24498`).
    pub max_limit_uv: u32,
    pub vmin_limit_uv: u32,
    pub margin_limit_uv: u32,
}

/// Extracts fields from a `VOLT_RAIL` `GET_STATUS` entry (`0x60` bytes at `0x1e6da0 + 0x10`).
pub fn parse_volt_rail_status_entry(entry: &[u8; VOLT_RAIL_STATUS_ENTRY_BYTES]) -> VoltRailStatus {
    VoltRailStatus {
        cur_uv: le::u32(entry, 0x0c),
        rel_limit_uv: le::u32(entry, 0x14),
        alt_rel_limit_uv: le::u32(entry, 0x18),
        ov_limit_uv: le::u32(entry, 0x1c),
        max_limit_uv: le::u32(entry, 0x20),
        vmin_limit_uv: le::u32(entry, 0x24),
        margin_limit_uv: le::u32(entry, 0x28),
    }
}

/// Returns `true` iff the PMU rail's live `maxLimituV` (`[pRail + 0x3c]`) allows
/// `VOLT_SET_VOLTAGE` for `target_uv` without clamping down below the safe target.
#[inline]
pub const fn volt_rail_max_limit_allows(max_limit_uv: u32, target_uv: u32) -> bool {
    let clamped = clamp_safe_volt_uv(target_uv);
    max_limit_uv >= MIN_SAFE_VOLT_UV && max_limit_uv >= clamped
}

/// Builds a `RM_PMU_RPC_ID_VOLT_LOAD` RPC (`_nv060702rm` `0x6b46a30`, `0x10` bytes).
pub fn build_volt_load_rpc() -> [u8; RPC_SIZE_VOLT_LOAD] {
    let mut rpc = [0u8; RPC_SIZE_VOLT_LOAD];
    rpc[0] = 0x00;
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_LOAD;
    rpc
}

/// Builds a `RM_PMU_RPC_ID_VOLT_VOLT_RAIL_GET_VOLTAGE` RPC (`_nv060955rm` `0x6b3b340`, `0x18` bytes).
pub fn build_volt_rail_get_voltage_rpc(rail_idx: u8) -> [u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE] {
    let mut rpc = [0u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE];
    rpc[0] = 0x00;
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_RAIL_GET_VOLTAGE;
    rpc[0x14] = rail_idx;
    rpc
}

/// Extracts `voltageuV` from a completed `VOLT_RAIL_GET_VOLTAGE` RPC reply (`+0x10`).
pub fn parse_volt_rail_get_voltage_reply(rpc: &[u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE]) -> u32 {
    le::u32(rpc, 0x10)
}

/// Initializes a `RM_PMU_RPC_ID_VOLT_VOLT_SET_VOLTAGE` RPC (`_nv060974rm` `0x6b35730`, `0xd8` bytes)
/// targeting a single rail (`rail_idx = 0` for `LOGIC`) with strict safety clamping.
pub fn init_volt_set_voltage_rpc(
    rpc: &mut [u8; RPC_SIZE_VOLT_SET_VOLTAGE],
    client_id: u8,
    rail_idx: u8,
    target_uv: u32,
) {
    le::idx::zero(rpc);
    let clamped_uv = clamp_safe_volt_uv(target_uv);
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_SET_VOLTAGE;
    rpc[0x10] = client_id;
    rpc[0x14] = 1;
    rpc[0x18] = rail_idx;
    le::set::u32(rpc, 0x1c, clamped_uv);
    le::set::u32(rpc, 0x20, clamped_uv);
}

/// VBIOS `BIT 'P'` (`0x50`) Performance Table pointers parsed from a GPU's VBIOS ROM
/// (`_nv060700rm` / `_nv016598rm`, `GPU_PREREQ` 6/7 V/F init).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitPerfTables {
    pub pstate_ptr: u32,
    pub vfe_var_ptr: u32,
    pub vfe_equ_ptr: u32,
    pub volt_rail_ptr: u32,
    pub volt_device_ptr: u32,
    pub volt_policy_ptr: u32,
    pub clk_domain_ptr: u32,
    pub clk_prog_ptr: u32,
    pub clk_vf_point_ptr: u32,
}

impl BitPerfTables {
    /// Parses a VBIOS `BIT 'P'` (`0x50`) token payload (v2, >= 0x64 bytes) to extract
    /// the ROM offsets of the VOLT, VFE, and CLK BOARDOBJGRP tables.
    pub fn parse_bit_p_token(token: &[u8]) -> Option<Self> {
        if token.len() < 0x5c {
            return None;
        }
        let rd32 = |off: usize| -> u32 { le::get::u32(token, off).unwrap_or(0) };
        Some(Self {
            pstate_ptr: rd32(0x00),
            vfe_var_ptr: rd32(0x40),
            vfe_equ_ptr: rd32(0x44),
            volt_rail_ptr: rd32(0x4c),
            volt_device_ptr: rd32(0x50),
            volt_policy_ptr: rd32(0x54),
            clk_domain_ptr: rd32(0x28),
            clk_prog_ptr: rd32(0x2c),
            clk_vf_point_ptr: rd32(0x30),
        })
    }
}

/// Ordered PMU `BOARDOBJGRP` + `LOAD` RPC initialization steps matching 580.178.04
/// `_nv060700rm` & `_nv016598rm` (`GPU_PREREQ` 6/7) for safe all-bin GV100 V/F boost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfInitStep {
    pub unit_id: u8,
    pub func_id: u8,
    pub class_id: u8,
}

/// Exact 580.178.04 PMU V/F BOARDOBJGRP + LOAD sequence (`VFE -> THERM -> VOLT -> CLK -> PERF`).
pub const GV100_VF_INIT_SEQUENCE: [VfInitStep; 10] = [
    VfInitStep {
        unit_id: 0x0b,
        func_id: 0x00,
        class_id: 0x01,
    }, // PERF VFE_VAR
    VfInitStep {
        unit_id: 0x0b,
        func_id: 0x00,
        class_id: 0x02,
    }, // PERF VFE_EQU
    VfInitStep {
        unit_id: 0x08,
        func_id: 0x00,
        class_id: 0x01,
    }, // THERM_DEVICE
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_DEVICE,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_RAIL,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_POLICY,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_VOLT_LOAD,
        class_id: 0,
    },
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x01,
    }, // CLK_DOMAIN
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x02,
    }, // CLK_PROG
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x03,
    }, // CLK_VF_POINT
];

#[cfg(test)]
mod verified_readback_tests {
    use super::*;
    use crate::gpu::gv100_p0_boost::{
        classify_boot_rail_cap, pwm_fallback_gpc_cap, vid_pwm_to_rail_uv, RailCap,
        BOOT_VOLT_MAX_GPC_NDIV, MIN_SAFE_GPC_NDIV, VID_PWM_TRIGGER,
    };

    #[test]
    fn shared_predicates_match_legacy_decoders_and_preserve_66_pending_boot_caps() {
        // Live PMU [500_000, 1_200_000] range boundaries.
        for (uv, expected) in [
            (0, false),
            (499_999, false),
            (500_000, true),
            (718_750, true),
            (1_200_000, true),
            (1_200_001, false),
            (0xbad0_0000, false),
            (0xbadf_0000, false),
            (u32::MAX, false),
        ] {
            assert_eq!(is_valid_pmu_live_volt_uv(uv), expected, "uv={uv:#x}");
        }

        // Frozen expected vectors for edge periods, trigger bits, and PRI fault words.
        for (p0, p1, expected) in [
            (0x0000, 0x0043, None),
            (0x1000, 0x0043, None),
            (0x00a0, 0x0000, None),
            (0x00a0, 0x1000, None),
            (0x00a0, 0x00a1, None),
            (0x00a0, 0x00a1 | VID_PWM_TRIGGER, None),
            (0x0001, 0x0001, Some(1_300_000)),
            (0x0001, 0x0001 | VID_PWM_TRIGGER, Some(1_300_000)),
            (0x0001, 0x0002, None),
            (0x00a0, 0x0043, Some(718_750)),
            (0x00a0, 0x0043 | VID_PWM_TRIGGER, Some(718_750)),
            (0x00a0, 0x00a0, Some(1_300_000)),
            (0x0fff, 0x0001, Some(300_244)),
            (0x0fff, 0x0fff, Some(1_300_000)),
            (0x0fff, 0x0fff | VID_PWM_TRIGGER, Some(1_300_000)),
            (0xbad0_00a0, 0x0043, None),
            (0xbadf_00a0, 0x0043 | VID_PWM_TRIGGER, None),
            (0x00a0, 0xbad0_0043, None),
            (0x00a0, 0xbadf_0043, None),
            (u32::MAX, 0x0043, None),
            (0x00a0, u32::MAX, None),
        ] {
            assert_eq!(
                vid_pwm_to_rail_uv(p0, p1),
                expected,
                "unexpected decode at p0={p0:#x} p1={p1:#x}",
            );
        }

        // Full 4,096-duty period-160 linear grid and conservative pending boot-cap preservation.
        let period = 0x00a0u32;
        let mut settled_count = 0usize;
        let mut pending_count = 0usize;
        let mut invalid_count = 0usize;
        let mut blanket_none_raises = 0usize;

        for duty in 0..=0x0fffu32 {
            let expected_uv = (1..=period)
                .contains(&duty)
                .then(|| 300_000 + duty * VOLT_STEP_UV);
            let live_uv = vid_pwm_to_rail_uv(period, duty);
            assert_eq!(live_uv, expected_uv);
            assert_eq!(
                vid_pwm_to_rail_uv(period, duty | VID_PWM_TRIGGER),
                expected_uv,
            );
            let settled = PwmVoltScale::STANDARD.decode_sample(period, duty);
            let pending = PwmVoltScale::STANDARD.decode_sample(period, duty | VID_PWM_TRIGGER);

            match live_uv {
                Some(expected_uv) => {
                    settled_count += 1;
                    pending_count += 1;
                    let expected = VidPwmReading {
                        period,
                        duty,
                        rail_uv: expected_uv,
                    };
                    assert_eq!(decode_vid0_pwm_raw(period, duty), Some((period, duty)));
                    assert_eq!(
                        decode_vid0_pwm_raw(period, duty | VID_PWM_TRIGGER),
                        Some((period, duty)),
                    );
                    assert_eq!(settled, VidPwmSample::Settled(expected));
                    assert_eq!(settled.settled(), Some(expected));
                    assert_eq!(settled.reading(), Some(expected));
                    assert!(settled.is_settled());
                    assert!(!settled.is_pending());

                    // Pending retains the decoded reading for conservative caps,
                    // while refusing to certify a settled VerifiedRail.
                    assert_eq!(pending, VidPwmSample::Pending(expected));
                    assert_eq!(pending.settled(), None);
                    assert_eq!(pending.reading(), Some(expected));
                    assert!(!pending.is_settled());
                    assert!(pending.is_pending());
                    assert_eq!(
                        VerifiedRail::verify(
                            PwmVoltScale::STANDARD,
                            expected_uv,
                            period,
                            duty | VID_PWM_TRIGGER,
                        ),
                        Err(RailVerifyError::PendingPwm),
                    );

                    // Compare conservative cap from live decoder / Pending::reading
                    // against the unsafe blanket pending -> None mapping.
                    let preserved_cap = classify_boot_rail_cap(period, duty | VID_PWM_TRIGGER);
                    let fallback_preserved_quiet = pwm_fallback_gpc_cap(
                        period,
                        duty | VID_PWM_TRIGGER,
                        BOOT_VOLT_MAX_GPC_NDIV,
                        0,
                    );
                    let fallback_preserved_margin = pwm_fallback_gpc_cap(
                        period,
                        duty | VID_PWM_TRIGGER,
                        BOOT_VOLT_MAX_GPC_NDIV,
                        MAX_VOLT_STEP_UV,
                    );
                    let blanket_none_cap = classify_boot_rail_cap(period, 0);
                    let blanket_none_fallback =
                        pwm_fallback_gpc_cap(period, 0, BOOT_VOLT_MAX_GPC_NDIV, 0);
                    assert_eq!(blanket_none_cap, RailCap::Unknown);
                    assert_eq!(blanket_none_fallback, None);
                    if let RailCap::Derated(cap) = preserved_cap {
                        assert!(cap < BOOT_VOLT_MAX_GPC_NDIV);
                        let expected_quiet = if expected_uv > MIN_SAFE_VOLT_UV {
                            cap
                        } else {
                            MIN_SAFE_GPC_NDIV
                        };
                        assert_eq!(fallback_preserved_quiet, Some(expected_quiet));
                        assert_eq!(fallback_preserved_margin, Some(MIN_SAFE_GPC_NDIV));
                        // Mapping pending blindly to None / Unknown would lose the
                        // derated cap for all 66 low-rail duties (0x01..=0x42).
                        blanket_none_raises += 1;
                    }
                }
                None => {
                    invalid_count += 1;
                    assert_eq!(decode_vid0_pwm_raw(period, duty), None);
                    assert_eq!(settled, VidPwmSample::Invalid);
                    assert_eq!(settled.settled(), None);
                    assert_eq!(settled.reading(), None);
                    assert_eq!(pending, VidPwmSample::Invalid);
                    assert_eq!(pending.settled(), None);
                    assert_eq!(pending.reading(), None);
                    assert_eq!(
                        VerifiedRail::verify(PwmVoltScale::STANDARD, 750_000, period, duty),
                        Err(RailVerifyError::InvalidPwm),
                    );
                }
            }
        }

        assert_eq!(settled_count, 160);
        assert_eq!(pending_count, 160);
        assert_eq!(invalid_count, 4096 - 160);
        assert_eq!(blanket_none_raises, 66);
    }

    #[test]
    fn pri_fault_words_beat_pending_trigger_and_invalid_scales_fail_first() {
        let faults = [
            u32::MAX,
            0xbad0_0000,
            0xbad0_0043,
            0xbadf_0043,
            0xbadf_ffff,
            0xbad0_00a0,
            0xbadf_00a0,
        ];
        for fault in faults {
            assert_eq!(
                PwmVoltScale::STANDARD.decode_sample(0x00a0, fault),
                VidPwmSample::Invalid,
            );
            assert_eq!(
                VerifiedRail::verify(PwmVoltScale::STANDARD, 718_750, 0x00a0, fault),
                Err(RailVerifyError::InvalidPwm),
            );
            assert_eq!(
                PwmVoltScale::STANDARD.decode_sample(fault, 0x0043),
                VidPwmSample::Invalid,
            );
            assert_eq!(
                PwmVoltScale::STANDARD.decode_sample(fault, 0x0043 | VID_PWM_TRIGGER),
                VidPwmSample::Invalid,
            );
            assert_eq!(
                VerifiedRail::verify(
                    PwmVoltScale::STANDARD,
                    718_750,
                    fault,
                    0x0043 | VID_PWM_TRIGGER,
                ),
                Err(RailVerifyError::InvalidPwm),
            );
        }

        // Upper non-trigger non-fault bits are masked cleanly per _nv059253rm (& 0x0fff).
        let masked_settled = PwmVoltScale::STANDARD.decode_sample(0x7fff_00a0, 0x7fff_0043);
        assert_eq!(
            masked_settled,
            VidPwmSample::Settled(VidPwmReading {
                period: 0x00a0,
                duty: 0x0043,
                rail_uv: 718_750,
            }),
        );
        let masked_pending =
            PwmVoltScale::STANDARD.decode_sample(0x1234_00a0, 0x4567_0043 | VID_PWM_TRIGGER);
        assert_eq!(
            masked_pending,
            VidPwmSample::Pending(VidPwmReading {
                period: 0x00a0,
                duty: 0x0043,
                rail_uv: 718_750,
            }),
        );

        // Zero period / masked-zero period / zero duty / duty > period.
        for (p0, p1) in [
            (0x0000, 0x0043),
            (0x1000, 0x0043),
            (0x00a0, 0x0000),
            (0x00a0, 0x1000),
            (0x00a0, 0x00a1),
            (0x00a0, 0x00a1 | VID_PWM_TRIGGER),
        ] {
            assert_eq!(
                PwmVoltScale::STANDARD.decode_sample(p0, p1),
                VidPwmSample::Invalid,
            );
        }

        // Invalid scales reject before PWM or PMU checks, and extreme i32 values never panic.
        let bad_scales = [
            PwmVoltScale {
                base_uv: 0,
                offset_scale_uv: 1_000_000,
                quantum_uv: 6_250,
            },
            PwmVoltScale {
                base_uv: 300_000,
                offset_scale_uv: 0,
                quantum_uv: 6_250,
            },
            PwmVoltScale {
                base_uv: 300_000,
                offset_scale_uv: 1_000_000,
                quantum_uv: 0,
            },
            PwmVoltScale {
                base_uv: 300_000,
                offset_scale_uv: 1_000_000,
                quantum_uv: 1_000_000,
            },
            PwmVoltScale {
                base_uv: 300_000,
                offset_scale_uv: 1_000_000,
                quantum_uv: 1_000_001,
            },
            // Single-point VBIOS fallback (period=6, stride=255, base=750 mV, scale=1 V ->
            // 42,500,000 uV) must be rejected as InvalidScale, never clamped or defaulted.
            PwmVoltScale {
                base_uv: 750_000,
                offset_scale_uv: 1_000_000,
                quantum_uv: 42_500_000,
            },
            PwmVoltScale {
                base_uv: 300_000,
                offset_scale_uv: 2_000_000,
                quantum_uv: PWM_RAIL_MAX_UV + 1,
            },
            PwmVoltScale {
                base_uv: i32::MIN,
                offset_scale_uv: i32::MIN,
                quantum_uv: u32::MAX,
            },
        ];
        for scale in bad_scales {
            assert!(!scale.is_valid());
            assert_eq!(scale.decode_sample(0x00a0, 0x0043), VidPwmSample::Invalid);
            assert_eq!(scale.decode_sample(6, 3), VidPwmSample::Invalid);
            assert_eq!(
                VerifiedRail::verify(scale, 750_000, 6, 3),
                Err(RailVerifyError::InvalidScale),
            );
            assert_eq!(
                VerifiedRail::verify(scale, 0, u32::MAX, u32::MAX),
                Err(RailVerifyError::InvalidScale),
            );
            assert_eq!(
                VerifiedRail::verify_stable(scale, 0, (u32::MAX, u32::MAX), (0, 0)),
                Err(RailVerifyError::InvalidScale),
            );
        }
        // Strictly below full span (quantum_uv == |offset_scale_uv| - 1) remains valid.
        assert!(PwmVoltScale {
            base_uv: 300_000,
            offset_scale_uv: 1_000_000,
            quantum_uv: 999_999,
        }
        .is_valid());

        // Valid extreme scales whose computed rail_uv falls outside 1..=PWM_RAIL_MAX_UV
        // decode cleanly to Invalid without overflow.
        let overflow_high = PwmVoltScale {
            base_uv: i32::MAX,
            offset_scale_uv: i32::MAX,
            quantum_uv: 6_250,
        };
        assert!(overflow_high.is_valid());
        assert_eq!(
            overflow_high.decode_sample(0x00a0, 0x0043),
            VidPwmSample::Invalid,
        );
        let underflow_low = PwmVoltScale {
            base_uv: i32::MIN,
            offset_scale_uv: i32::MIN,
            quantum_uv: 6_250,
        };
        assert!(underflow_low.is_valid());
        assert_eq!(
            underflow_low.decode_sample(0x00a0, 0x0043),
            VidPwmSample::Invalid,
        );
    }

    #[test]
    fn negative_scale_inverts_hardware_duty_matching_stock_nv000275rm() {
        // Inverted GV100-equivalent scale: base 1.3 V, scale -1.0 V, quantum 6,250 uV.
        // With stock _nv000275rm duty inversion (eff_duty = period - duty), hardware
        // duty `d` in 1..=160 produces the exact same voltage as positive scale `(0.3 V, +1.0 V)`
        // at hardware duty `d`.
        let inv = PwmVoltScale {
            base_uv: 1_300_000,
            offset_scale_uv: -1_000_000,
            quantum_uv: VOLT_STEP_UV,
        };
        assert!(inv.is_valid());
        assert_eq!(inv.decode_sample(160, 0), VidPwmSample::Invalid);
        for duty in 1..=160u32 {
            let pos = PwmVoltScale::STANDARD.decode_sample(160, duty);
            let neg = inv.decode_sample(160, duty);
            assert_eq!(neg, pos, "mismatch at duty={duty}");
        }
        // Specific inverted-scale reference points (incl. PR #1416).
        assert_eq!(
            inv.decode_sample(160, 67).settled().map(|r| r.rail_uv),
            Some(718_750),
        );
        let pr1416 = PwmVoltScale {
            base_uv: 1_400_000,
            offset_scale_uv: -1_000_000,
            quantum_uv: 10_000,
        };
        assert_eq!(
            pr1416.decode_sample(100, 60).settled().map(|r| r.rail_uv),
            Some(1_000_000),
        );

        // Non-divisible period 161 verifies signed truncating division toward zero
        // matching x86-64 `idiv` in _nv000275rm (0x2a9d50).
        // eff_duty = 161 - 67 = 94; (94 * -1_000_000) / 161 = -583_850; 1_300_000 - 583_850 = 716_150.
        let non_div = PwmVoltScale {
            base_uv: 1_300_000,
            offset_scale_uv: -1_000_000,
            quantum_uv: 6_211,
        };
        assert_eq!(
            non_div.decode_sample(161, 67),
            VidPwmSample::Settled(VidPwmReading {
                period: 161,
                duty: 67,
                rail_uv: 716_150,
            }),
        );

        // Negative base_uv with positive offset_scale_uv: low duty <= 0 is Invalid,
        // active mid-rail duty decodes cleanly.
        let neg_base = PwmVoltScale {
            base_uv: -200_000,
            offset_scale_uv: 1_500_000,
            quantum_uv: 9_375,
        };
        assert_eq!(neg_base.decode_sample(160, 10), VidPwmSample::Invalid);
        assert_eq!(
            neg_base
                .decode_sample(160, 100)
                .settled()
                .map(|r| r.rail_uv),
            Some(737_500),
        );
    }

    #[test]
    fn one_quantum_agreement_boundary_and_pmu_range() {
        // Standard scale: period=160, duty=72 -> 750,000 uV, quantum=6,250 uV.
        let (pwm0, pwm1) = (160u32, 72u32);
        let pwm_uv = 750_000u32;
        let q = VOLT_STEP_UV;

        let exact = VerifiedRail::verify(PwmVoltScale::STANDARD, pwm_uv, pwm0, pwm1).unwrap();
        assert_eq!(exact.pmu_uv(), pwm_uv);
        assert_eq!(exact.pwm_uv(), pwm_uv);
        assert_eq!(exact.lower_uv(), pwm_uv);
        assert_eq!(exact.upper_uv(), pwm_uv);
        assert_eq!(exact.period(), pwm0);
        assert_eq!(exact.duty(), pwm1);
        assert_eq!(exact.quantum_uv(), q);
        assert_eq!(
            exact.pwm(),
            VidPwmReading {
                period: pwm0,
                duty: pwm1,
                rail_uv: pwm_uv,
            }
        );

        // Strictly less than 1 quantum on either side succeeds.
        let lo_ok =
            VerifiedRail::verify(PwmVoltScale::STANDARD, pwm_uv - (q - 1), pwm0, pwm1).unwrap();
        assert_eq!(lo_ok.lower_uv(), pwm_uv - (q - 1));
        assert_eq!(lo_ok.upper_uv(), pwm_uv);

        let hi_ok =
            VerifiedRail::verify(PwmVoltScale::STANDARD, pwm_uv + (q - 1), pwm0, pwm1).unwrap();
        assert_eq!(hi_ok.lower_uv(), pwm_uv);
        assert_eq!(hi_ok.upper_uv(), pwm_uv + (q - 1));

        // Exact 1 quantum and beyond on either side fail with QuantumMismatch.
        for bad_pmu in [pwm_uv - q - 1, pwm_uv - q, pwm_uv + q, pwm_uv + q + 1] {
            assert_eq!(
                VerifiedRail::verify(PwmVoltScale::STANDARD, bad_pmu, pwm0, pwm1),
                Err(RailVerifyError::QuantumMismatch),
            );
        }

        // Minimum quantum = 1 uV enforces exact equality.
        let unit_q = PwmVoltScale {
            base_uv: 300_000,
            offset_scale_uv: 1_000_000,
            quantum_uv: 1,
        };
        assert!(VerifiedRail::verify(unit_q, 750_000, pwm0, pwm1).is_ok());
        assert_eq!(
            VerifiedRail::verify(unit_q, 749_999, pwm0, pwm1),
            Err(RailVerifyError::QuantumMismatch),
        );
        assert_eq!(
            VerifiedRail::verify(unit_q, 750_001, pwm0, pwm1),
            Err(RailVerifyError::QuantumMismatch),
        );

        // PMU range boundaries [500_000, 1_200_000] take precedence over quantum distance.
        // duty=32/160 -> 500,000 uV; duty=144/160 -> 1,200,000 uV.
        assert!(VerifiedRail::verify(PwmVoltScale::STANDARD, 500_000, 160, 32).is_ok());
        assert_eq!(
            VerifiedRail::verify(PwmVoltScale::STANDARD, 499_999, 160, 32),
            Err(RailVerifyError::InvalidPmu),
        );
        assert!(VerifiedRail::verify(PwmVoltScale::STANDARD, 1_200_000, 160, 144).is_ok());
        assert_eq!(
            VerifiedRail::verify(PwmVoltScale::STANDARD, 1_200_001, 160, 144),
            Err(RailVerifyError::InvalidPmu),
        );
        assert_eq!(
            VerifiedRail::verify(PwmVoltScale::STANDARD, 0xbadf_0000, 160, 72),
            Err(RailVerifyError::InvalidPmu),
        );
        assert_eq!(
            VerifiedRail::verify(PwmVoltScale::STANDARD, u32::MAX, 160, 72),
            Err(RailVerifyError::InvalidPmu),
        );
    }

    #[test]
    fn both_endpoints_settlement_catches_synthetic_swapped_pmu_and_tracks_ramp() {
        // Synthetic swapped PMU sample (non-hardware test vector):
        // BAR0 PWM settled at duty=57/160 -> 656,250 uV (1 full quantum above 650 mV),
        // synthetic PMU reports 653,125 uV (half a quantum below PWM, half above 650 mV).
        let swapped = VerifiedRail::verify(PwmVoltScale::STANDARD, 653_125, 160, 57).unwrap();
        assert_eq!(swapped.lower_uv(), 653_125);
        assert_eq!(swapped.upper_uv(), 656_250);
        // Checking both endpoints rejects a still-elevated PWM endpoint even when
        // lower_uv is within < 1 quantum of 650 mV.
        assert_eq!(swapped.max_distance_to(650_000), 6_250);
        assert!(!swapped.within_quantum_of(650_000));
        assert!(!swapped.drop_settled_at(650_000));

        // Hardware dropped one full quantum BELOW 650 mV idle target (duty=55/160 -> 643,750 uV):
        // NOT within_quantum_of an exact 650 mV target (e.g. Phase 3 restore),
        // but IS drop_settled_at 650 mV for P8 idle drop.
        let below_idle = VerifiedRail::verify(PwmVoltScale::STANDARD, 643_750, 160, 55).unwrap();
        assert!(!below_idle.within_quantum_of(650_000));
        assert!(below_idle.drop_settled_at(650_000));

        // Both endpoints straddling target within < 1 quantum settle both checks.
        let near_idle = VerifiedRail::verify(PwmVoltScale::STANDARD, 653_125, 160, 56).unwrap();
        assert!(near_idle.within_quantum_of(650_000));
        assert!(near_idle.drop_settled_at(650_000));

        assert!(swapped.within_quantum_of(654_000));

        // Upward ramp progress: 718,750 (0x43) -> 743,750 (0x47) toward 850,000.
        let start = VerifiedRail::verify(PwmVoltScale::STANDARD, 718_750, 160, 0x43).unwrap();
        let step1 = VerifiedRail::verify(PwmVoltScale::STANDARD, 743_750, 160, 0x47).unwrap();
        assert!(step1.step_settled_toward(start, 743_750, 850_000));
        assert!(!start.step_settled_toward(start, 718_750, 850_000));
        let wrong = VerifiedRail::verify(PwmVoltScale::STANDARD, 693_750, 160, 0x3f).unwrap();
        assert!(!wrong.step_settled_toward(start, 693_750, 850_000));

        // Downward ramp progress: 850,000 (0x58) -> 825,000 (0x54) toward 650,000.
        let high = VerifiedRail::verify(PwmVoltScale::STANDARD, 850_000, 160, 0x58).unwrap();
        let down1 = VerifiedRail::verify(PwmVoltScale::STANDARD, 825_000, 160, 0x54).unwrap();
        assert!(down1.step_settled_toward(high, 825_000, 650_000));
        assert!(!high.step_settled_toward(high, 825_000, 650_000));

        // Raise-clock vs rollback distinction:
        // Duty 72 (750,000 uV) with synthetic PMU 746,875 uV:
        // lower_uv = 746,875 (< 750,000 required for NDIV 172 -> cannot authorize raising),
        // upper_uv = 750,000 (preserved for rollback accounting).
        let split = VerifiedRail::verify(PwmVoltScale::STANDARD, 746_875, 160, 72).unwrap();
        let req_172 = required_volt_uv_for_ndiv(172, MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV).unwrap();
        assert_eq!(req_172, 750_000);
        assert!(split.lower_uv() < req_172);
        assert_eq!(split.upper_uv(), 750_000);
    }

    #[test]
    fn verify_stable_detects_changed_samples_and_enforces_error_precedence() {
        let ok =
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 718_750, (160, 0x43), (160, 0x43))
                .unwrap();
        assert_eq!(ok.lower_uv(), 718_750);

        let ok_masked = VerifiedRail::verify_stable(
            PwmVoltScale::STANDARD,
            718_750,
            (0x0000_00a0, 0x0000_0043),
            (0x1234_00a0, 0x4567_0043),
        )
        .unwrap();
        assert_eq!(ok_masked, ok);

        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 718_750, (160, 0x43), (160, 0x44),),
            Err(RailVerifyError::ChangedPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 0, (160, 0x43), (160, 0x44)),
            Err(RailVerifyError::ChangedPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 800_000, (160, 80), (80, 40)),
            Err(RailVerifyError::ChangedPwm),
        );

        // Full error precedence matrix:
        // InvalidPwm > PendingPwm > ChangedPwm > InvalidPmu > QuantumMismatch.
        assert_eq!(
            VerifiedRail::verify_stable(
                PwmVoltScale::STANDARD,
                0,
                (160, 0x43 | VID_PWM_TRIGGER),
                (160, 0xbadf_0043),
            ),
            Err(RailVerifyError::InvalidPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(
                PwmVoltScale::STANDARD,
                0,
                (160, 0xbad0_0043),
                (160, 0x43 | VID_PWM_TRIGGER),
            ),
            Err(RailVerifyError::InvalidPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(
                PwmVoltScale::STANDARD,
                0,
                (160, 0x43),
                (160, 0x44 | VID_PWM_TRIGGER),
            ),
            Err(RailVerifyError::PendingPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(
                PwmVoltScale::STANDARD,
                0,
                (160, 0x43 | VID_PWM_TRIGGER),
                (160, 0x44),
            ),
            Err(RailVerifyError::PendingPwm),
        );
        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 400_000, (160, 0x43), (160, 0x43),),
            Err(RailVerifyError::InvalidPmu),
        );
        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 725_000, (160, 0x43), (160, 0x43),),
            Err(RailVerifyError::QuantumMismatch),
        );
    }

    #[test]
    fn pure_token_boundary_counterexamples_require_caller_geometry_and_coarse_guards() {
        // 1. 160/72 vs. 80/36 counterexample (both decode to 750,000 uV under STANDARD):
        //    verify_stable rejects a mid-window change (160, 72) -> (80, 36),
        //    but passing (80, 36) twice succeeds even when configured VBIOS period is 160.
        //    Callers must check `rail.period()` against configured geometry instead of
        //    passing a measured pair as its own expected configuration.
        assert_eq!(
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 750_000, (160, 72), (80, 36)),
            Err(RailVerifyError::ChangedPwm),
        );
        let half_period =
            VerifiedRail::verify_stable(PwmVoltScale::STANDARD, 750_000, (80, 36), (80, 36))
                .unwrap();
        assert_eq!(half_period.pwm_uv(), 750_000);
        assert_eq!(half_period.period(), 80);
        assert_ne!(half_period.period(), 160);

        // 2. Stride-2 off-grid duty (71/160 -> 743,750 uV with quantum = 12,500 uV,
        //    PMU = 750,000 uV): accepted numerically; reachable duty-grid membership
        //    is a separate caller check before live authorization.
        let stride2 = PwmVoltScale {
            base_uv: 300_000,
            offset_scale_uv: 1_000_000,
            quantum_uv: 12_500,
        };
        let off_grid = VerifiedRail::verify(stride2, 750_000, 160, 71).unwrap();
        assert_eq!(off_grid.duty(), 71);
        assert_eq!(off_grid.pwm_uv(), 743_750);

        // 3. Coarse multi-point scale (period=160, stride=79, base=500 mV, scale=600 mV,
        //    quantum=296,250 uV < 600,000 uV): numerically valid under `< |scale|`, so
        //    PMU 1,092,500 + PWM 1,100,000 satisfies `drop_settled_at(850_000)`.
        //    Callers must reject unsupported coarse scales and retain MAX_VOLT_STEP_UV.
        let coarse = PwmVoltScale {
            base_uv: 500_000,
            offset_scale_uv: 600_000,
            quantum_uv: 296_250,
        };
        assert!(coarse.is_valid());
        let coarse_rail = VerifiedRail::verify(coarse, 1_092_500, 160, 160).unwrap();
        assert_eq!(coarse_rail.upper_uv(), 1_100_000);
        assert!(coarse_rail.drop_settled_at(850_000));

        // 4. Strict worst-case endpoint progress can succeed with unchanged BAR0 PWM duty
        //    when PMU moves closer to target (653,125 -> 656,249 with PWM held at 656,250,
        //    next = 656,250, target = 660,000); does not prove PWM duty moved on its own.
        let prev = VerifiedRail::verify(PwmVoltScale::STANDARD, 653_125, 160, 57).unwrap();
        let next = VerifiedRail::verify(PwmVoltScale::STANDARD, 656_249, 160, 57).unwrap();
        assert_eq!(prev.duty(), next.duty());
        assert!(next.step_settled_toward(prev, 656_250, 660_000));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_is_rounded_up_to_a_whole_pwm_count() {
        for (requested, applied) in [
            (0, 0),
            (800_000, 800_000),
            (800_001, 806_250),
            (806_250, 806_250),
            (808_000, 812_500),
            (812_000, 812_500),
            (812_500, 812_500),
            (1_049_999, MAX_SAFE_VOLT_UV),
            (MAX_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV),
            (u32::MAX, MAX_SAFE_VOLT_UV),
        ] {
            assert_eq!(override_volt_uv(requested), applied, "{requested}");
        }
    }

    #[test]
    fn voltage_clamps_and_vf_curve_are_safe() {
        assert_eq!(clamp_safe_volt_uv(500_000), MIN_SAFE_VOLT_UV);
        assert_eq!(clamp_safe_volt_uv(1_500_000), MAX_SAFE_VOLT_UV);
        assert_eq!(target_volt_uv_for_ndiv(172), 750_000);
        assert_eq!(target_volt_uv_for_ndiv(190), 837_500);
        assert_eq!(target_volt_uv_for_ndiv(204), 900_000);
        for ndiv in 172..=204 {
            assert_eq!(target_volt_uv_for_ndiv(ndiv) % VOLT_STEP_UV, 0);
        }
        assert!(target_volt_uv_for_ndiv(250) <= MAX_SAFE_VOLT_UV);
    }

    #[test]
    fn voltage_stepping_respects_25mv_cap() {
        let mut cur = 830_000;
        let target = 950_000;
        let mut steps = 0;
        while cur != target {
            let next = next_volt_step_uv(cur, target);
            assert!(next - cur <= MAX_VOLT_STEP_UV);
            cur = next;
            steps += 1;
        }
        assert_eq!(steps, 5); // 830 -> 855 -> 880 -> 905 -> 930 -> 950
    }

    #[test]
    fn rollback_step_enforces_limit_on_encoded_voltage() {
        // Out-of-range live GET reading whose clamped RPC payload would drop > 25 mV
        // (e.g. 1_125_000 -> clamp(1_100_000) = 1_050_000, a 75 mV drop) must be rejected.
        assert_eq!(next_safe_rollback_step_uv(1_125_000, 950_000), None);
        assert_eq!(
            next_safe_rollback_step_uv(MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV + 1, 950_000),
            None
        );
        // Boundary reading exactly MAX_VOLT_STEP_UV above MAX_SAFE_VOLT_UV steps cleanly to 1.05 V.
        assert_eq!(
            next_safe_rollback_step_uv(MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV, 950_000),
            Some(MAX_SAFE_VOLT_UV)
        );
        // In-range rollback steps match next_volt_step_uv down to target_uv.
        let mut cur = 950_000;
        let target = 830_000;
        let mut steps = 0;
        while cur > target {
            let next = next_safe_rollback_step_uv(cur, target).expect("in-range step");
            assert!(cur - next <= MAX_VOLT_STEP_UV);
            assert_eq!(next, clamp_safe_volt_uv(next));
            cur = next;
            steps += 1;
        }
        assert_eq!(cur, target);
        assert_eq!(steps, 5);
        assert_eq!(next_safe_rollback_step_uv(830_000, 830_000), None);
        assert_eq!(next_safe_rollback_step_uv(750_000, 830_000), None);
    }

    #[test]
    fn parses_live_v100_sxm2_volt_device_fixture() {
        // Exact header + 2 active entries from 0000:1a:00.0 PROM 0x348a8 (BIT P[20]).
        let mut tbl = [0u8; 10 + 4 * 28];
        tbl[..10].copy_from_slice(&[0x10, 0x0a, 0x1c, 0x04, 0xff, 0xff, 0x01, 0xe0, 0x01, 0x00]);
        let e0 = 10;
        tbl[e0] = 0x01;
        tbl[e0 + 24..e0 + 26].copy_from_slice(&5_000u16.to_le_bytes());
        let e1 = 10 + 28;
        tbl[e1] = 0x01;
        tbl[e1 + 24..e1 + 26].copy_from_slice(&5_000u16.to_le_bytes());

        let mut out = [VbiosVoltDevice {
            index: 0,
            dev_type: 0,
            pwm_period_raw: 0,
            volt_step_uv: 0,
            min_uv: 0,
            max_uv: 0,
        }; 4];
        let n = parse_vbios_volt_devices(&tbl, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0].volt_step_uv, 5_000);
        assert_eq!(out[1].index, 1);
    }

    #[test]
    fn parses_active_volt_devices_past_disabled_leading_slots() {
        // 8 slots: slots 0..4 disabled (0x00/0xff), slots 4 and 6 active.
        let mut tbl = [0u8; 10 + 8 * 28];
        tbl[..10].copy_from_slice(&[0x10, 0x0a, 0x1c, 0x08, 0xff, 0xff, 0x01, 0xe0, 0x01, 0x00]);
        for i in 0..4 {
            tbl[10 + i * 28] = if i % 2 == 0 { 0x00 } else { 0xff };
        }
        let e4 = 10 + 4 * 28;
        tbl[e4] = 0x03;
        tbl[e4 + 24..e4 + 26].copy_from_slice(&6_250u16.to_le_bytes());
        let e6 = 10 + 6 * 28;
        tbl[e6] = 0x01;
        tbl[e6 + 24..e6 + 26].copy_from_slice(&5_000u16.to_le_bytes());

        let mut out = [VbiosVoltDevice {
            index: 0,
            dev_type: 0,
            pwm_period_raw: 0,
            volt_step_uv: 0,
            min_uv: 0,
            max_uv: 0,
        }; 4];
        let n = parse_vbios_volt_devices(&tbl, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0].index, 4);
        assert_eq!(out[0].dev_type, 0x03);
        assert_eq!(out[0].volt_step_uv, 6_250);
        assert_eq!(out[1].index, 6);
        assert_eq!(out[1].dev_type, 0x01);
    }

    #[test]
    fn volt_boardobjgrp_headers_match_580_e32_magic() {
        let mut dev_hdr = [0u8; VOLT_DEVICE_HDR_BYTES];
        write_volt_device_grp_hdr(&mut dev_hdr, 0x01);
        assert_eq!(&dev_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_DEVICE, 0x00]);
        assert_eq!(u16::from_le_bytes([dev_hdr[4], dev_hdr[5]]), 1);
        assert_eq!(
            u32::from_le_bytes([dev_hdr[8], dev_hdr[9], dev_hdr[10], dev_hdr[11]]),
            1
        );

        let mut rail_hdr = [0u8; VOLT_RAIL_HDR_BYTES];
        write_volt_rail_grp_hdr(&mut rail_hdr, 0x01, 0x01);
        assert_eq!(&rail_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_RAIL, 0x00]);

        let mut pol_hdr = [0u8; VOLT_POLICY_HDR_BYTES];
        write_volt_policy_grp_hdr(&mut pol_hdr, 0x01, 0x00);
        assert_eq!(&pol_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_POLICY, 0x00]);
    }

    #[test]
    fn volt_boardobj_entries_match_580_pmu_data_init() {
        // VOLT_DEVICE_PWM: _nv060674rm + _nv016576rm (PMU 0x25d8a + 0x25e4f).
        let mut dev = [0u8; VOLT_DEVICE_ENTRY_BYTES];
        write_volt_device_pwm_entry(&mut dev, 0x00a0, 300_000, 1_000_000);
        assert_eq!(dev[0x00], 0x03);
        assert_eq!(le::u32(&dev, 0x08), 128);
        assert_eq!(le::u32(&dev, 0x0c), MIN_SAFE_VOLT_UV);
        assert_eq!(le::u32(&dev, 0x10), MAX_SAFE_VOLT_UV);
        assert_eq!(le::u32(&dev, 0x14), VOLT_STEP_UV);
        assert_eq!(le::u32(&dev, 0x1c), 0x00a0);
        assert_eq!(le::u32(&dev, 0x20), 300_000);
        assert_eq!(le::u32(&dev, 0x24), 1_000_000);
        assert_eq!(le::u32(&dev, 0x28), 0x04);
        assert_eq!(dev[0x2c], 0xff);
        assert_eq!(le::u32(&dev, 0x30), 0xffff_ffff);
        assert_eq!(dev[0x38], 0x00);

        // VOLT_RAIL_3X: _nv060754rm + _nv060752rm (PMU 0x25b92 / 0x25c82).
        let mut rail = [0u8; VOLT_RAIL_ENTRY_BYTES];
        write_volt_rail_logic_entry(&mut rail, 718_750);
        assert_eq!(rail[0x00], 0x02);
        for off in [0x06usize, 0x08, 0x0a, 0x0c, 0x0e, 0x4c] {
            assert_eq!(le::u16(&rail, off), 0xffff);
        }
        assert_eq!(rail[0x10], 0x00);
        assert_eq!(rail[0x11], 0x00);
        assert_eq!(rail[0x12], 0xff);
        assert_eq!(rail[0x13], 0xff);
        assert_eq!(le::u32(&rail, 0x14), 0x0000_0000);
        assert_eq!(le::u32(&rail, 0x18), 0x0000_0001);
        assert_eq!(le::u32(&rail, 0x1c), 0x0000_0000);
        assert_eq!(le::u32(&rail, 0x38), 718_750);
        assert_eq!(rail[0x3c], 0x01);
        assert_eq!(rail[0x3d], 0x00);

        // VOLT_POLICY_SINGLE_RAIL: _nv060723rm + _nv060721rm (PMU 0x25f37).
        let mut pol = [0u8; VOLT_POLICY_ENTRY_BYTES];
        write_volt_policy_single_rail_entry(&mut pol, 0x00);
        assert_eq!(pol[0x00], 0x01);
        assert_eq!(pol[0x06], 0x00);
    }

    #[test]
    fn volt_set_voltage_rpc_matches_580_178_04_layout() {
        let mut rpc = [0u8; RPC_SIZE_VOLT_SET_VOLTAGE];
        init_volt_set_voltage_rpc(&mut rpc, VOLT_CLIENT_PERF_CORE_VF_SEQ, 0, 950_000);
        assert_eq!(rpc[1], UNIT_VOLT);
        assert_eq!(rpc[2], FUNC_VOLT_SET_VOLTAGE);
        assert_eq!(rpc[0x10], VOLT_CLIENT_PERF_CORE_VF_SEQ);
        assert_eq!(u32::from_le_bytes(rpc[0x14..0x18].try_into().unwrap()), 1);
        assert_eq!(rpc[0x18], 0);
        assert_eq!(
            u32::from_le_bytes(rpc[0x1c..0x20].try_into().unwrap()),
            950_000
        );
        // Verify overvolt request is hard-clamped to 1.05 V.
        init_volt_set_voltage_rpc(&mut rpc, VOLT_CLIENT_PERF_CORE_VF_SEQ, 0, 1_400_000);
        assert_eq!(
            u32::from_le_bytes(rpc[0x1c..0x20].try_into().unwrap()),
            MAX_SAFE_VOLT_UV
        );
    }

    #[test]
    fn bit_p_perf_table_parser_and_vf_init_sequence_match_580_rea() {
        let mut token = [0u8; 0x64];
        token[0x28..0x2c].copy_from_slice(&0x1000u32.to_le_bytes());
        token[0x40..0x44].copy_from_slice(&0x2000u32.to_le_bytes());
        token[0x4c..0x50].copy_from_slice(&0x3000u32.to_le_bytes());
        token[0x50..0x54].copy_from_slice(&0x3100u32.to_le_bytes());
        token[0x54..0x58].copy_from_slice(&0x3200u32.to_le_bytes());
        let parsed = BitPerfTables::parse_bit_p_token(&token).unwrap();
        assert_eq!(parsed.clk_domain_ptr, 0x1000);
        assert_eq!(parsed.vfe_var_ptr, 0x2000);
        assert_eq!(parsed.volt_rail_ptr, 0x3000);
        assert_eq!(parsed.volt_device_ptr, 0x3100);
        assert_eq!(parsed.volt_policy_ptr, 0x3200);
        assert_eq!(GV100_VF_INIT_SEQUENCE.len(), 10);
        assert_eq!(GV100_VF_INIT_SEQUENCE[6].func_id, FUNC_VOLT_LOAD);
    }

    #[test]
    fn first_set_timeout_keeps_rollback_estimate_out_of_verified_telemetry() {
        // Boot rail verified at 830 mV; first SET requested 855 mV and timed out
        // after FBQ publication, so `cur_uv` stayed at 830 mV while `last_submitted_uv`
        // recorded 855 mV.
        let outcome = build_pmu_volt_init_result(
            true,
            Some(830_000),
            830_000,
            855_000,
            true,
            0x29, // timeout
            false,
        );
        assert!(!outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, None);
        assert_eq!(outcome.rollback_uv, 855_000);
        assert_eq!(outcome.orig_uv, 830_000);
        assert!(outcome.loaded);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            None
        );
    }

    #[test]
    fn later_set_timeout_publishes_no_voltage_and_retains_submitted_for_recovery() {
        // Step 1 (855 mV) returned OK -> `cur_uv = 855_000`; Step 2 (880 mV) timed out
        // after publication -> `last_submitted_uv = 880_000`.
        let outcome =
            build_pmu_volt_init_result(true, Some(830_000), 855_000, 880_000, true, 0x29, true);
        assert!(!outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, None);
        assert_eq!(outcome.rollback_uv, 880_000);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            None
        );
    }

    #[test]
    fn verified_ramp_publishes_reached_voltage_and_matches_rollback_estimate() {
        let outcome =
            build_pmu_volt_init_result(true, Some(830_000), 900_000, 900_000, true, 0, true);
        assert!(outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, Some(900_000));
        assert_eq!(outcome.rollback_uv, 900_000);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            Some(900_000)
        );
    }

    #[test]
    fn inherited_pending_rollback_without_live_read_does_not_publish_estimate() {
        // Without a verified PMU read on this startup pass, an inherited pending
        // rollback keeps hwmon untouched (`None`) instead of publishing the
        // retained rollback estimate or clobbering with `BOOT_VOLT_UV`.
        let failed_load = build_pmu_volt_init_result(
            false,
            None,
            BOOT_VOLT_UV,
            BOOT_VOLT_UV,
            false,
            0xffff,
            false,
        );
        assert_eq!(failed_load.verified_uv, None);
        assert_eq!(startup_hwmon_volt_uv(failed_load.verified_uv, true), None);
        assert_eq!(
            startup_hwmon_volt_uv(failed_load.verified_uv, false),
            Some(BOOT_VOLT_UV)
        );
        assert_eq!(startup_hwmon_volt_uv(None, true), None);
        assert_eq!(startup_hwmon_volt_uv(None, false), Some(BOOT_VOLT_UV));
    }

    #[test]
    fn volt_rail_get_status_header_rpc_and_max_limit_gate_match_580_pmu() {
        let mut hdr = [0u8; VOLT_RAIL_STATUS_HDR_BYTES];
        write_volt_rail_status_grp_hdr(&mut hdr, 0x01);
        assert_eq!(&hdr[0..4], &[0x01, 0xff, CLASS_VOLT_RAIL, 0x00]);
        assert_eq!(le::u16(&hdr, 0x04), 1);
        assert_eq!(le::u32(&hdr, 0x08), 1);

        let rpc = build_volt_boardobjgrp_get_status_rpc(CLASS_VOLT_RAIL);
        assert_eq!(rpc[1], UNIT_VOLT);
        assert_eq!(rpc[2], FUNC_BOARDOBJ_GRP_CMD);
        assert_eq!(rpc[0x10], CLASS_VOLT_RAIL);
        assert_eq!(rpc[0x11], 0x01);

        let mut entry = [0u8; VOLT_RAIL_STATUS_ENTRY_BYTES];
        le::set::u32(&mut entry, 0x0c, 718_750);
        le::set::u32(&mut entry, 0x14, 1_068_750);
        le::set::u32(&mut entry, 0x20, 0xffff_ffff);
        le::set::u32(&mut entry, 0x24, 625_000);
        let parsed = parse_volt_rail_status_entry(&entry);
        assert_eq!(parsed.cur_uv, 718_750);
        assert_eq!(parsed.rel_limit_uv, 1_068_750);
        assert_eq!(parsed.max_limit_uv, 0xffff_ffff);
        assert_eq!(parsed.vmin_limit_uv, 625_000);

        // Uninitialized `[pRail + 0x3c] == 0` MUST be rejected before VOLT_SET_VOLTAGE.
        assert!(!volt_rail_max_limit_allows(0, 850_000));
        assert!(!volt_rail_max_limit_allows(800_000, 850_000));
        assert!(volt_rail_max_limit_allows(850_000, 850_000));
        assert!(volt_rail_max_limit_allows(0xffff_ffff, 862_500));

        // THERM_DEVICE[0] (GPU TSENSE) and THERM_CHANNEL[0..16] prerequisite tables.
        let mut td_hdr = [0u8; THERM_DEVICE_HDR_BYTES];
        write_therm_device_grp_hdr(&mut td_hdr, 0x01);
        assert_eq!(&td_hdr[0..4], &[0x01, 0xff, CLASS_THERM_DEVICE, 0x00]);
        let mut td_ent = [0u8; THERM_DEVICE_ENTRY_BYTES];
        write_therm_device_gpu_entry(&mut td_ent);
        assert_eq!(td_ent[0x00], 0x01);

        let mut tc_hdr = [0u8; THERM_CHANNEL_HDR_BYTES];
        write_therm_channel_grp_hdr(&mut tc_hdr, (1u32 << THERM_CHANNEL_SLOTS) - 1);
        assert_eq!(&tc_hdr[0..4], &[0x02, 0xff, CLASS_THERM_CHANNEL, 0x00]);
        assert_eq!(le::u16(&tc_hdr, 0x04), THERM_CHANNEL_SLOTS as u16);
        assert_eq!(le::u32(&tc_hdr, 0x08), 0x0000_ffff);

        let mut tc_ent = [0xa5; THERM_CHANNEL_ENTRY_BYTES];
        let mut expected = [0; THERM_CHANNEL_ENTRY_BYTES];
        expected[0x00] = 1;
        expected[0x11] = 125;
        expected[0x24] = 3;
        write_therm_channel_device_entry(&mut tc_ent, 3);
        assert_eq!(tc_ent, expected);

        let tc_rpc = build_unit_boardobjgrp_rpc(UNIT_THERM, CLASS_THERM_CHANNEL, false);
        assert_eq!(tc_rpc[1], UNIT_THERM);
        assert_eq!(tc_rpc[0x10], CLASS_THERM_CHANNEL);
        assert_eq!(tc_rpc[0x11], 0x00);
    }

    #[test]
    fn default_therm_device_entry_checks_class_and_selector_before_writing() {
        let mut buf = [0xa5; THERM_DEVICE_ENTRY_BYTES];
        for (class, selector) in [
            (0x02, None),
            (0x10, None),
            (0x03, Some(0)),
            (0x11, Some(0)),
            (0x01, None),
            (0x12, Some(0)),
            (0x70, Some(0)),
        ] {
            assert_eq!(
                write_gv100_therm_device_default_entry(&mut buf, class, selector),
                None
            );
            assert_eq!(buf, [0xa5; THERM_DEVICE_ENTRY_BYTES]);
        }
    }

    #[test]
    fn default_therm_device_entry_encodes_admitted_classes() {
        for (class, selector, expected_selector) in [
            (0x02, Some(0), 0),
            (0x02, Some(5), 5),
            (0x10, Some(0), 0),
            (0x10, Some(3), 3),
            (0x03, None, 0),
            (0x11, None, 0),
        ] {
            let mut buf = [0xa5; THERM_DEVICE_ENTRY_BYTES];
            let mut expected = [0; THERM_DEVICE_ENTRY_BYTES];
            expected[0] = class;
            expected[6] = expected_selector;
            assert_eq!(
                write_gv100_therm_device_default_entry(&mut buf, class, selector),
                Some(()),
                "class {class:#04x}, selector {selector:?}",
            );
            assert_eq!(buf, expected, "class {class:#04x}, selector {selector:?}");
        }
    }

    #[test]
    fn therm_channel_bound_scaling_uses_stock_product_rounding() {
        for (temp, scaling, offset_sw, expected) in [
            (1, 0x7f, 0, 0),
            (1, 0x80, 0, 1),
            (1, -0x80, 0, -2),
            (-1, 0x7f, 0, -2),
            (-1, 0x80, 0, -2),
            (-1, 0x81, 0, -1),
            (i32::MAX, 256, -128, -129),
        ] {
            let adjustment = ThermChannelCalibration { scaling, offset_sw };
            assert_eq!(adjustment.scale_bound(temp), expected);
        }
    }

    #[test]
    fn calibrated_therm_channel_device_row_distinguishes_present_adjustment() {
        let mut buf = [0x5a; THERM_CHANNEL_ENTRY_BYTES];
        let mut expected = [0; THERM_CHANNEL_ENTRY_BYTES];
        expected[0x00] = 1;
        expected[0x07] = 1;
        expected[0x0a] = 1;
        expected[0x0c..0x10].copy_from_slice(&(-40i32 << 8).to_le_bytes());
        expected[0x10..0x14].copy_from_slice(&(150i32 << 8).to_le_bytes());
        expected[0x1c] = 1;
        expected[0x25] = 6;
        write_therm_channel_device_entry_calibrated(&mut buf, 1, 6, None).unwrap();
        assert_eq!(buf, expected);

        expected[0x04] = 1;
        write_therm_channel_device_entry_calibrated(
            &mut buf,
            1,
            6,
            Some(ThermChannelCalibration {
                scaling: 0x0100,
                offset_sw: 0,
            }),
        )
        .unwrap();
        assert_eq!(buf, expected);

        expected[0x06] = 2;
        expected[0x08..0x0a].copy_from_slice(&(-128i16).to_le_bytes());
        expected[0x0c..0x10].copy_from_slice(&(-10_448i32).to_le_bytes());
        expected[0x10..0x14].copy_from_slice(&38_572i32.to_le_bytes());
        write_therm_channel_device_entry_calibrated(
            &mut buf,
            1,
            6,
            Some(ThermChannelCalibration {
                scaling: 0x0102,
                offset_sw: -128,
            }),
        )
        .unwrap();
        assert_eq!(buf, expected);

        expected[0x04] = 0;
        expected[0x06] = 0;
        expected[0x08..0x0a].copy_from_slice(&[0, 0]);
        expected[0x0c..0x10].copy_from_slice(&(-256i32 << 8).to_le_bytes());
        expected[0x10..0x14].copy_from_slice(&0xfff8u32.to_le_bytes());
        for provider in [2, 3] {
            expected[0x25] = provider;
            write_therm_channel_device_entry_calibrated(&mut buf, 1, provider, None).unwrap();
            assert_eq!(buf, expected);
        }

        let mut untouched = [0xa5; THERM_CHANNEL_ENTRY_BYTES];
        for provider in [10, u8::MAX] {
            assert_eq!(
                write_therm_channel_device_entry_calibrated(&mut untouched, 1, provider, None),
                None
            );
            assert_eq!(untouched, [0xa5; THERM_CHANNEL_ENTRY_BYTES]);
        }
    }
    #[test]
    fn calibrated_therm_channel_checks_additional_device_classes() {
        use Gv100ThermDeviceClass::*;
        for (class, device, channel_type, min, max, provider_count) in [
            (I2cMax6649, 1, 0, -40i32, 150i32, 2),
            (GpuGpcCombined, 9, 0, -256, 255, 1),
            (GpuGpcSci, 11, 3, 0, 127, 1),
            (Hbm2Combined, 31, 3, 0, 127, 1),
        ] {
            for provider in 0..provider_count {
                let mut actual = [0xa5; THERM_CHANNEL_ENTRY_BYTES];
                let mut expected = [0; THERM_CHANNEL_ENTRY_BYTES];
                expected[0] = 1;
                expected[7] = 1;
                expected[0x0a] = 1;
                expected[0x0c..0x10].copy_from_slice(&(min << 8).to_le_bytes());
                expected[0x10..0x14].copy_from_slice(&(max << 8).to_le_bytes());
                expected[0x1c] = channel_type;
                expected[0x24] = device;
                expected[0x25] = provider;
                write_gv100_therm_channel_device_entry_calibrated(
                    &mut actual,
                    channel_type,
                    device,
                    class,
                    provider,
                    None,
                )
                .unwrap();
                assert_eq!(actual, expected);
            }
            for (device, provider) in [(device, provider_count), (device, u8::MAX), (32, 0)] {
                let mut actual = [0xa5; THERM_CHANNEL_ENTRY_BYTES];
                assert_eq!(
                    write_gv100_therm_channel_device_entry_calibrated(
                        &mut actual,
                        channel_type,
                        device,
                        class,
                        provider,
                        None,
                    ),
                    None
                );
                assert_eq!(actual, [0xa5; THERM_CHANNEL_ENTRY_BYTES]);
            }
        }
    }

    #[test]
    fn volt_ceiling_reduces_ndiv_and_rejects_undervolted_request() {
        // Explicit NDIV 0 (boot clocks untouched) bypasses the positive-NDIV search.
        assert_eq!(max_ndiv_for_volt_ceiling(0, 950_000), Some(0));
        assert_eq!(max_ndiv_for_volt_ceiling(0, 650_000), Some(0));
        assert_eq!(max_ndiv_for_volt_ceiling(73, 950_000), None);
        assert_eq!(max_ndiv_for_volt_ceiling(74, 950_000), Some(74));
        // 800 mV ceiling cannot authorize NDIV 190 (837.5 mV required).
        assert_eq!(required_volt_uv_for_ndiv(190, 625_000, 800_000), None);
        let capped = max_ndiv_for_volt_ceiling(190, 800_000).expect("800 mV supports reduced NDIV");
        assert!((172..190).contains(&capped));
        assert!(target_volt_uv_for_ndiv(capped) <= 800_000);
        assert!(required_volt_uv_for_ndiv(capped, 625_000, 800_000).is_some());
        // Ceiling below floor (725 mV < 750 mV required at NDIV 74) returns None.
        assert_eq!(max_ndiv_for_volt_ceiling(190, 725_000), None);
        // Inverted [min, max] envelope is rejected instead of widening to 1.05 V.
        assert_eq!(required_volt_uv_for_ndiv(172, 825_000, 800_000), None);
        // Full ceiling preserves NDIV 190 and authorizes 837.5 mV.
        assert_eq!(max_ndiv_for_volt_ceiling(190, 950_000), Some(190));
        assert_eq!(
            required_volt_uv_for_ndiv(190, 625_000, 950_000),
            Some(837_500)
        );
    }

    const S: u64 = 1_000_000_000;
    /// The default timeout an unanswered request waits out on bare metal.
    const TIMEOUT_NS: u64 = 4 * S;

    #[test]
    fn unanswered_voltage_requests_back_off_to_the_ceiling() {
        let mut pacing = VoltAskPacing::new();
        let mut now = 7 * S;
        for wait in [1, 2, 4, 8, 16, 32, 32, 32] {
            assert!(pacing.due(now));
            now += TIMEOUT_NS;
            pacing.record(now, false);
            assert!(!pacing.due(now));
            assert!(!pacing.due(now + wait * S - 1));
            now += wait * S;
        }
        assert!(pacing.due(now));
        pacing.record(u64::MAX - 1, false);
        assert!(!pacing.due(u64::MAX - 1));
    }

    #[test]
    fn an_answer_ends_the_back_off() {
        let mut pacing = VoltAskPacing::new();
        for _ in 0..9 {
            pacing.record(S, false);
        }
        pacing.record(40 * S, true);
        assert_eq!(pacing, VoltAskPacing::new());
        assert!(pacing.due(40 * S));
        pacing.record(40 * S, false);
        assert!(!pacing.due(41 * S - 1));
        assert!(pacing.due(41 * S));
    }

    /// Ten minutes of 5 Hz ticks that each want the voltage from a silent PMU: the
    /// thread stays free for most of the time and is never blocked twice in a row.
    #[test]
    fn a_silent_pmu_leaves_the_runtime_thread_mostly_free() {
        let mut pacing = VoltAskPacing::new();
        let (mut now, mut blocked, mut asked) = (0, 0, 0);
        while now < 600 * S {
            if pacing.due(now) {
                asked += 1;
                blocked += TIMEOUT_NS;
                now += TIMEOUT_NS;
                pacing.record(now, false);
                assert!(!pacing.due(now + S / 5));
            }
            now += S / 5;
        }
        assert!(asked <= 22, "{asked} requests");
        assert!(blocked * 100 <= 600 * S * 15, "blocked {} s", blocked / S);
    }

    #[test]
    fn default_limits_and_standard_profile_match_upstream_boundaries() {
        // Default compile-time safety limits remain unchanged from e4159100.
        assert_eq!(MIN_SAFE_VOLT_UV, 650_000);
        assert_eq!(IDLE_VOLT_UV, 650_000);
        assert_eq!(BOOT_VOLT_UV, 750_000);
        assert_eq!(MAX_SAFE_VOLT_UV, 1_050_000);
        assert_eq!(MAX_VOLT_STEP_UV, 25_000);

        let std = VfCurveProfile::Standard;
        assert!(!std.is_workstation());
        assert_eq!(
            std.max_guarded_ndiv(),
            crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV
        );
        assert_eq!(std.max_guarded_ndiv(), 204);

        // Standard required_volt_uv matches target_volt_uv_for_ndiv on 0..=204 and rejects >204.
        let mut prev_uv = 0u32;
        for ndiv in 0u16..=204 {
            let req = std.required_volt_uv(ndiv).expect("guarded Standard NDIV");
            assert_eq!(req, target_volt_uv_for_ndiv(ndiv));
            assert_eq!(std.target_volt_uv(ndiv), req);
            assert_eq!(req % VOLT_STEP_UV, 0);
            assert!(req >= prev_uv);
            prev_uv = req;
        }
        for unguarded in [205u16, 206, 217, 218, 511, 512, u16::MAX] {
            assert_eq!(std.required_volt_uv(unguarded), None);
            assert_eq!(
                std.target_volt_uv(unguarded),
                target_volt_uv_for_ndiv(unguarded)
            );
            assert_eq!(std.target_volt_uv(unguarded), 900_000);
            assert!(!std.rail_uv_supports_ndiv(MAX_SAFE_VOLT_UV, unguarded));
            assert!(!std.rail_uv_supports_ndiv(u32::MAX, unguarded));
            assert_eq!(
                std.required_volt_uv_bounded(unguarded, MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV),
                None
            );
            assert_eq!(
                required_volt_uv_for_ndiv(unguarded, MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV),
                None
            );
        }

        // Measured overvoltage and u32::MAX at legal NDIV back guarded clocks while rejecting >204.
        for hi_rail in [1_050_000u32, 1_056_250, 1_068_750, 1_300_000, u32::MAX] {
            assert!(std.rail_uv_supports_ndiv(hi_rail, 190));
            assert!(std.rail_uv_supports_ndiv(hi_rail, 204));
            assert!(!std.rail_uv_supports_ndiv(hi_rail, 205));
            assert_eq!(std.max_gpc_ndiv_for_rail_uv(hi_rail), Some(204));
        }
        // Measured rail is never clamped upward to MIN_SAFE_VOLT_UV.
        assert!(!std.rail_uv_supports_ndiv(0, 74));
        assert!(!std.rail_uv_supports_ndiv(600_000, 74));
        assert!(!std.rail_uv_supports_ndiv(749_999, 172));
        assert!(std.rail_uv_supports_ndiv(750_000, 172));

        // Exact inverse max_gpc_ndiv_for_rail_uv on 173..=204 (never exceeds 204).
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(0), None);
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(718_750), None);
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(750_000), None);
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(756_249), None);
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(756_250), Some(173));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(837_500), Some(190));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(899_999), Some(203));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(900_000), Some(204));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(1_050_000), Some(204));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(1_068_750), Some(204));
        assert_eq!(std.max_gpc_ndiv_for_rail_uv(u32::MAX), Some(204));
        for ndiv in 173u16..=204 {
            let req = std.required_volt_uv(ndiv).unwrap();
            let backed = std.max_gpc_ndiv_for_rail_uv(req).expect("backed >= 173");
            assert!(backed >= ndiv && backed <= 204);
            assert!(std.rail_uv_supports_ndiv(req, backed));
            assert!(!std.rail_uv_supports_ndiv(req, backed + 1));
            if let Some(below) = std.max_gpc_ndiv_for_rail_uv(req - 1) {
                assert!(below < ndiv);
                assert!(std.required_volt_uv(below).unwrap() < req);
            } else {
                assert_eq!(req, std.required_volt_uv(173).unwrap());
            }
        }
    }

    #[test]
    fn workstation_static_nafll_profile_enforces_bijection_ceiling_and_active_p0_floor() {
        let ws = VfCurveProfile::WorkstationStaticNafll;
        assert!(ws.is_workstation());
        assert_eq!(WORKSTATION_DEFAULT_P0_GPC_NDIV, 180);
        assert_eq!(WORKSTATION_BOOT_GUARD_VOLT_UV, 950_000);
        assert_eq!(WORKSTATION_MAX_GUARDED_GPC_NDIV, 188);
        assert_eq!(ws.max_guarded_ndiv(), 188);

        // Active-P0 floor is 950 mV for <= 172 (including P8=40 and boot floor=74), so
        // low-rail checks fail closed unless the caller explicitly gates on `ndiv > 74`.
        for low in [0u16, 18, 40, 73, 74, 172] {
            assert_eq!(ws.required_volt_uv(low), Some(950_000));
            assert_eq!(ws.target_volt_uv(low), 950_000);
            assert!(!ws.rail_uv_supports_ndiv(IDLE_VOLT_UV, low));
            assert!(!ws.rail_uv_supports_ndiv(681_250, low));
            assert!(!ws.rail_uv_supports_ndiv(949_999, low));
            assert!(ws.rail_uv_supports_ndiv(950_000, low));
        }

        // Exact +6.25 mV/NDIV strict bijection on 172..=188 up to 1,050 mV hard ceiling.
        assert_eq!(ws.required_volt_uv(180), Some(1_000_000));
        assert_eq!(ws.required_volt_uv(184), Some(1_025_000));
        assert_eq!(ws.required_volt_uv(188), Some(1_050_000));
        let mut prev = 0u32;
        for ndiv in 172u16..=WORKSTATION_MAX_GUARDED_GPC_NDIV {
            let req = ws.required_volt_uv(ndiv).expect("guarded workstation NDIV");
            assert_eq!(req % VOLT_STEP_UV, 0);
            assert_eq!(ws.target_volt_uv(ndiv), req);
            assert!(req > prev);
            prev = req;
            if ndiv > 172 {
                assert_eq!(ws.max_gpc_ndiv_for_rail_uv(req), Some(ndiv));
                assert_eq!(
                    ws.max_gpc_ndiv_for_rail_uv(req - 1),
                    if ndiv == 173 { None } else { Some(ndiv - 1) }
                );
                assert!(ws.rail_uv_supports_ndiv(req, ndiv));
                assert!(!ws.rail_uv_supports_ndiv(req - 1, ndiv));
            }
        }
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(650_000), None);
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(681_250), None);
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(950_000), None);
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(956_249), None);
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(999_999), Some(179));
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(1_000_000), Some(180));
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(1_050_000), Some(188));
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(1_056_250), Some(188));
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(u32::MAX), Some(188));

        // 0x67 (943.75 mV) vs 0x68 (950 mV): both return None from max_gpc_ndiv_for_rail_uv
        // (which covers 173..=188), while rail_uv_supports_ndiv distinguishes active-P0 172.
        assert!(!ws.rail_uv_supports_ndiv(943_750, 172));
        assert!(ws.rail_uv_supports_ndiv(950_000, 172));
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(943_750), None);
        assert_eq!(ws.max_gpc_ndiv_for_rail_uv(950_000), None);

        // Measured overvoltage (0x79=1056.25 mV, 0xa0=1300 mV) and u32::MAX back legal <=188
        // and cap at 188, while always rejecting >188.
        for hi_rail in [1_050_000u32, 1_056_250, 1_300_000, u32::MAX] {
            assert!(ws.rail_uv_supports_ndiv(hi_rail, 180));
            assert!(ws.rail_uv_supports_ndiv(hi_rail, 188));
            assert!(!ws.rail_uv_supports_ndiv(hi_rail, 189));
            assert_eq!(ws.max_gpc_ndiv_for_rail_uv(hi_rail), Some(188));
        }

        // Above 188: target_volt_uv saturates at 1.05 V, while required/support reject every rail.
        for unguarded in [189u16, 190, 204, 217, 511, u16::MAX] {
            assert_eq!(ws.required_volt_uv(unguarded), None);
            assert_eq!(ws.target_volt_uv(unguarded), MAX_SAFE_VOLT_UV);
            assert!(!ws.rail_uv_supports_ndiv(MAX_SAFE_VOLT_UV, unguarded));
            assert!(!ws.rail_uv_supports_ndiv(1_056_250, unguarded));
            assert!(!ws.rail_uv_supports_ndiv(1_300_000, unguarded));
            assert!(!ws.rail_uv_supports_ndiv(u32::MAX, unguarded));
            assert_eq!(
                ws.required_volt_uv_bounded(unguarded, MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV),
                None
            );
        }
    }

    #[test]
    fn profile_bounds_ceilings_and_invalid_envelopes_fail_closed() {
        let std = VfCurveProfile::Standard;
        let ws = VfCurveProfile::WorkstationStaticNafll;

        // Invalid or disjoint VBIOS envelopes are rejected by required_volt_uv_bounded.
        let invalid_bounds = [
            (825_000u32, 800_000u32),     // inverted in-range
            (1_200_000, 1_100_000),       // inverted above MAX_SAFE_VOLT_UV
            (1_100_000, 1_200_000),       // disjoint above MAX_SAFE_VOLT_UV
            (u32::MAX, MAX_SAFE_VOLT_UV), // inverted sentinel
            (u32::MAX, u32::MAX),         // disjoint sentinel
            (600_000, 500_000),           // inverted below MIN_SAFE_VOLT_UV
            (0, MIN_SAFE_VOLT_UV - 1),    // disjoint below MIN_SAFE_VOLT_UV
        ];
        for (lo, hi) in invalid_bounds {
            assert_eq!(std.required_volt_uv_bounded(172, lo, hi), None);
            assert_eq!(ws.required_volt_uv_bounded(172, lo, hi), None);
            assert_eq!(required_volt_uv_for_ndiv(172, lo, hi), None);
        }

        // Valid overlapping envelopes intersect cleanly with [MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV].
        assert_eq!(
            std.required_volt_uv_bounded(204, 625_000, 1_150_000),
            Some(900_000)
        );
        assert_eq!(
            ws.required_volt_uv_bounded(180, 625_000, 1_050_000),
            Some(1_000_000)
        );
        assert_eq!(
            ws.required_volt_uv_bounded(188, 625_000, 1_150_000),
            Some(1_050_000)
        );
        assert_eq!(
            ws.required_volt_uv_bounded(180, 1_025_000, 1_050_000),
            Some(1_025_000)
        );
        assert_eq!(ws.required_volt_uv_bounded(180, 625_000, 999_999), None);
        assert_eq!(ws.required_volt_uv_bounded(189, 625_000, 1_200_000), None);
        assert_eq!(
            std.required_volt_uv_bounded(172, MAX_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV),
            Some(MAX_SAFE_VOLT_UV)
        );
        assert_eq!(
            std.required_volt_uv_bounded(172, MIN_SAFE_VOLT_UV, MIN_SAFE_VOLT_UV),
            None
        );

        // target_volt_uv_bounded preserves legacy fallback clamping on inverted bounds.
        assert_eq!(std.target_volt_uv_bounded(172, 825_000, 800_000), 825_000);
        assert_eq!(std.target_volt_uv_bounded(204, 825_000, 800_000), 900_000);
        assert_eq!(ws.target_volt_uv_bounded(172, 600_000, 900_000), 900_000);
        assert_eq!(
            ws.target_volt_uv_bounded(180, 1_025_000, 1_050_000),
            1_025_000
        );
        assert_eq!(
            ws.target_volt_uv_bounded(189, 625_000, 1_200_000),
            MAX_SAFE_VOLT_UV
        );
        assert_eq!(ws.target_volt_uv_bounded(180, 825_000, 800_000), 1_000_000);

        // max_ndiv_for_volt_ceiling_capped: explicit 0 bypass, floor/cap checks, requested ceiling clamp.
        for profile in [std, ws] {
            assert_eq!(profile.max_ndiv_for_volt_ceiling_capped(0, 0, 0), Some(0));
            assert_eq!(
                profile.max_ndiv_for_volt_ceiling_capped(0, 650_000, 188),
                Some(0)
            );
            assert_eq!(
                profile.max_ndiv_for_volt_ceiling_capped(40, 1_050_000, 204),
                None
            );
            assert_eq!(
                profile.max_ndiv_for_volt_ceiling_capped(73, 1_050_000, 204),
                None
            );
            assert_eq!(
                profile.max_ndiv_for_volt_ceiling_capped(74, 1_050_000, 73),
                None
            );
            assert_eq!(profile.max_ndiv_for_volt_ceiling_capped(74, 0, 204), None);
        }
        assert_eq!(
            std.max_ndiv_for_volt_ceiling_capped(205, 1_050_000, 204),
            None
        );
        assert_eq!(
            std.max_ndiv_for_volt_ceiling_capped(217, 1_050_000, 217),
            Some(204)
        );
        assert_eq!(
            std.max_ndiv_for_volt_ceiling_capped(204, u32::MAX, 204),
            Some(204)
        );
        assert_eq!(
            std.max_ndiv_for_volt_ceiling_capped(190, 749_999, 204),
            None
        );
        assert_eq!(
            std.max_ndiv_for_volt_ceiling_capped(190, 750_000, 204),
            Some(172)
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(189, 1_050_000, 188),
            None
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(190, 1_050_000, 204),
            Some(188)
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(190, u32::MAX, 204),
            Some(188)
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(188, 1_000_000, 188),
            Some(180)
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(188, 999_999, 188),
            Some(179)
        );
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(180, 950_000, 188),
            Some(172)
        );
        assert_eq!(ws.max_ndiv_for_volt_ceiling_capped(180, 949_999, 188), None);
        assert_eq!(
            ws.max_ndiv_for_volt_ceiling_capped(74, 950_000, 188),
            Some(74)
        );
    }
}
