//! Live GV100 (Tesla V100) dynamic P0 voltage & NAFLL auto-boost with thermal guard.
//!
//! Raises GV100 core voltage (`NV_THERM_VID0_PWM_0/1` `0x20340`/`0x20344`) and smoothly
//! ramps the four GV100 AVFS NAFLL clock domains (`XBAR`, `NVD`, `SYS`, `GPC`) from
//! VBIOS boot clocks (`NDIV = 74`, `555.0 MHz`) to P0 boost frequencies
//! (`XBAR 1320.0 MHz`, `NVD 1237.5 MHz`, `SYS 1282.5 MHz`, `GPC 1530.0 MHz` default).
//!
//! Includes a 1 Hz on-die thermal guard (`NV_THERM_TEMPENC_TEMP_FIXED_POINT` `0x20400`)
//! with hysteresis that smoothly steps GPC clock & voltage down at `>= 75 C` (`1380 MHz`)
//! and `>= 81 C` (`1200 MHz`), and cleanly restores boot clocks/voltage on teardown.
use crate::gpu::{pmu_volt, registers::RegisterIo};

/// `NV_PMC_BOOT_0` chip-ID canary (`0x000000`).
pub const PMC_BOOT_0: u32 = 0x0000_0000;
/// Expected `NV_PMC_BOOT_0` value on GV100 (`Tesla V100`).
pub const BOOT0_GV100: u32 = 0x1400_00a1;

/// `NV_THERM_VID0_PWM_0` (period in `[11:0]`) and `NV_THERM_VID0_PWM_1` (duty in `[11:0]`, bit 31 = trigger).
pub const VID0_PWM_0: u32 = 0x0002_0340;
pub const VID0_PWM_1: u32 = 0x0002_0344;
pub const VID_PWM_TRIGGER: u32 = 0x8000_0000;
pub const P0_VID_PERIOD: u32 = 0x0000_00a0; // 160 (exact stock 580.178.04 P0 period)

/// `NV_THERM_TEMPENC_TEMP_FIXED_POINT` (`0x020400`): bits `[8:0]` = on-die temp in deg C.
pub const THERM_TEMP_C: u32 = 0x0002_0400;

/// Derived SYS/HUB clock dividers (`0x1371d0` / `0x1371d8`) set to div-2.0 for P0.
pub const LDIV_0: u32 = 0x0013_71d0;
pub const LDIV_1: u32 = 0x0013_71d8;
pub const P0_LDIV_VAL: u32 = 0x8710_0202;

/// The four active GV100 AVFS NAFLL register bases (verified via 580.178.04 REA + live MMIO).
pub const NAFLL_XBAR: u32 = 0x0013_6400;
pub const NAFLL_NVD: u32 = 0x0013_6600;
pub const NAFLL_SYS: u32 = 0x0013_6e00;
pub const NAFLL_GPC: u32 = 0x0013_2a00;

pub const NAFLL_OFF_CTRL: u32 = 0x00;
pub const NAFLL_OFF_DEBUG2: u32 = 0x50;
pub const NAFLL_OFF_SW_FREQ_REQ: u32 = 0x58;
pub const NAFLL_LOCKED_MASK: u32 = 0x0001_0001;
pub const NAFLL_SW_OVERRIDE_NDIV: u32 = 0x0000_000c; // bits [3:2] = 0b11
pub const NAFLL_NDIV_MASK: u32 = 0x0000_1ff0; // bits [12:4]

/// Target P0 NDIVs (`MHz = ndiv * 7.5`): XBAR=1380.0, NVD=1350.0, SYS=1410.0, GPC=1425.0 MHz.
pub const P0_XBAR_NDIV: u16 = 184; // 1380.0 MHz (matches 1107 MHz HBM2 + NVLink)
pub const P0_NVD_NDIV: u16 = 180; // 1350.0 MHz
pub const P0_SYS_NDIV: u16 = 188; // 1410.0 MHz (FE/SKED/CWD command processor)
pub const DEFAULT_P0_GPC_NDIV: u16 = 190; // 1425.0 MHz (all-load V100-SXM2 sweet spot)
pub const WARM_GPC_NDIV: u16 = 180; // 1350.0 MHz (thermal step 1)
pub const HOT_GPC_NDIV: u16 = 160; // 1200.0 MHz (thermal step 2)
pub const MIN_SAFE_GPC_NDIV: u16 = 74; // 555.0 MHz (boot)
/// Lowest GV100 P8 idle GPC NAFLL NDIV (`18 * 7.5 MHz = 135.0 MHz`, stock V100 P8 floor).
pub const MIN_IDLE_GPC_NDIV: u16 = 18;
/// Default GV100 P8 idle GPC NAFLL NDIV when dynamic V/F is active (`40 * 7.5 MHz = 300.0 MHz`).
pub const DEFAULT_IDLE_P8_GPC_NDIV: u16 = 40;
/// Sentinel value for `v100_p0_gpc_ndiv` selecting the card's own VBIOS `VPSTATE` boost clock
/// capped at [`AUTO_OPEN_LOOP_MAX_GPC_NDIV`] (`1290 MHz / 172`) while NAFLL runs in rigid
/// open-loop `SW_OVERRIDE_NDIV` mode.
pub const AUTO_VBIOS_GPC_NDIV: u16 = 511;
/// Maximum GPC NDIV selected automatically by [`AUTO_VBIOS_GPC_NDIV`] (`511`) while NAFLL runs
/// in rigid open-loop `SW_OVERRIDE_NDIV` mode (without hardware NAFLL ADC/LUT `di/dt` droop
/// scaling). Tesla V100-SXM2 cards on weaker silicon bins or higher-impedance SXM2-to-PCIe
/// adapter boards trip SM LRF ECC errors under dense SM70 Tensor Core bursts at rigid
/// `1425 MHz @ 837.5 mV`, whereas `1290 MHz` (stock V100 base clock, supported on the nominal
/// boot rail without startup PMU VOLT scaling) is stable across all bins while explicit
/// `v100_p0_gpc_ndiv=190`/`204` or `nvidia-smi -lgc` opt-in remains available.
pub const AUTO_OPEN_LOOP_MAX_GPC_NDIV: u16 = BOOT_VOLT_MAX_GPC_NDIV; // 1290.0 MHz
pub const MAX_SAFE_GPC_NDIV: u16 = 204; // 1530.0 MHz (V100-SXM2 factory max boost)
/// Highest GPC NDIV applied while the LOGIC rail is still at its VBIOS boot voltage
/// on Tesla V100 (`VID0_PWM_0 = 0xa0`, `VID0_PWM_1 >= 0x43` / `718.75 mV` raw PWM scale).
/// This cap is nvdriver policy (all-silicon-bin stability without PMU VOLT scaling),
/// not a stock 580.178.04 value.
pub const BOOT_VOLT_MAX_GPC_NDIV: u16 = 172; // 1290.0 MHz
/// Reference Tesla V100 VBIOS boot `VID0_PWM_1` duty at period `0xa0` (160):
/// `300_000 + 67 * 1_000_000 / 160 = 718_750 uV` via GV100 VBIOS `BIT 'P'` `P[27][0]`
/// (`VOLT_DEVICE_PWM`: `volt_base = 300 mV`, `volt_offset_scale = 1000 mV`).
/// Workstation GV100 SKUs (e.g. Quadro GV100 `0x1dba`) boot per-die VBIOS voltage rails
/// 25–50 mV lower (`duty = 0x3b..0x3f`, `668.75..693.75 mV`); when `VID0_PWM_1` remains
/// Level-3 PRIV-locked below this reference, all four NAFLL domains (`XBAR`, `NVD`, `SYS`,
/// `GPC`) are conservatively derated so fabric clocks never lose timing margin.
pub const V100_BOOT_VID_DUTY: u32 = 0x43; // 67
pub const V100_BOOT_RAIL_UV: u32 = 718_750;

/// Thermal guard thresholds (deg C) with 4-5 C hysteresis (V100 TjMax throttle = 83 C).
pub const TEMP_WARM_ENTER_C: u32 = 75;
pub const TEMP_WARM_EXIT_C: u32 = 71;
pub const TEMP_HOT_ENTER_C: u32 = 81;
pub const TEMP_HOT_EXIT_C: u32 = 76;

const RAMP_STEP_NDIV: u16 = 16;
const RAMP_DELAY_US: u32 = 500;
const VR_SETTLE_US: u32 = 2_000;
const VID_POLL_LIMIT: u32 = 1_000;

#[inline]
pub const fn ndiv_to_khz(ndiv: u16) -> u32 {
    (ndiv as u32) * 7_500
}

/// Resolves the automatic (`v100_p0_gpc_ndiv=511`) open-loop P0 GPC NDIV target from the
/// card's optional VBIOS `VPSTATE` boost NDIV, capped at [`AUTO_OPEN_LOOP_MAX_GPC_NDIV`]
/// (`172` = `1290.0 MHz`).
#[inline]
pub const fn resolve_auto_open_loop_gpc_ndiv(vbios_boost_ndiv: Option<u16>) -> u16 {
    match vbios_boost_ndiv {
        Some(ndiv) if ndiv < AUTO_OPEN_LOOP_MAX_GPC_NDIV => ndiv,
        _ => AUTO_OPEN_LOOP_MAX_GPC_NDIV,
    }
}

/// Clamps a raw NDIV value into `[MIN_IDLE_GPC_NDIV, MAX_SAFE_GPC_NDIV]` (`135.0..=1530.0 MHz`).
#[inline]
const fn clamp_gpc_ndiv(ndiv: u32) -> u16 {
    if ndiv < MIN_IDLE_GPC_NDIV as u32 {
        MIN_IDLE_GPC_NDIV
    } else if ndiv > MAX_SAFE_GPC_NDIV as u32 {
        MAX_SAFE_GPC_NDIV
    } else {
        ndiv as u16
    }
}

/// Converts a GV100 GPC clock frequency in kHz to the nearest NAFLL NDIV (`7.5 MHz` step),
/// clamped to `[MIN_IDLE_GPC_NDIV, MAX_SAFE_GPC_NDIV]` (`135.0..=1530.0 MHz`).
///
/// Monotonic: `a <= b` always implies `khz_to_gpc_ndiv(a) <= khz_to_gpc_ndiv(b)`.
#[inline]
pub const fn khz_to_gpc_ndiv(khz: u32) -> u16 {
    clamp_gpc_ndiv(khz.saturating_add(3_750) / 7_500)
}

/// Rounds a GV100 GPC floor frequency UP to the lowest NAFLL NDIV `>= khz` (clamped).
#[inline]
const fn ceil_khz_to_gpc_ndiv(khz: u32) -> u16 {
    clamp_gpc_ndiv(khz.saturating_add(7_499) / 7_500)
}

/// Rounds a GV100 GPC ceiling frequency DOWN to the highest NAFLL NDIV `<= khz` (clamped).
#[inline]
const fn floor_khz_to_gpc_ndiv(khz: u32) -> u16 {
    clamp_gpc_ndiv(khz / 7_500)
}

/// User-configured GV100 GPC locked clock range (`0x2080e0af` / `nvidia-smi -lgc`, `-rgc`),
/// stored in raw kHz so `Some(0)` stays distinct from unlocked (`None`) and `min <= max`
/// validation runs before `7.5 MHz` NDIV quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LockedGpcRange {
    pub min_khz: Option<u32>,
    pub max_khz: Option<u32>,
}

impl LockedGpcRange {
    pub const UNLOCKED: Self = Self {
        min_khz: None,
        max_khz: None,
    };

    /// Quantizes the kHz bounds into a packed NDIV lock for the GV100 clock governor.
    ///
    /// Rounds inward (`min` up, `max` down) whenever at least one `7.5 MHz` hardware step
    /// lies inside `[min_khz, max_khz]` so a floor is never rounded down nor a ceiling
    /// rounded up. For narrow sub-step ranges with no exact grid point inside (e.g.
    /// `nvidia-smi -lgc 1000,1000`), snaps both bounds to the nearest hardware step to
    /// match stock `nvidia-smi -lgc` behavior.
    #[inline]
    pub const fn to_ndiv_lock(self) -> GpcClockLock {
        match (self.min_khz, self.max_khz) {
            (None, None) => GpcClockLock::UNLOCKED,
            (Some(min_khz), None) => GpcClockLock {
                min_ndiv: ceil_khz_to_gpc_ndiv(min_khz),
                max_ndiv: 0,
            },
            (None, Some(max_khz)) => GpcClockLock {
                min_ndiv: 0,
                max_ndiv: floor_khz_to_gpc_ndiv(max_khz),
            },
            (Some(min_khz), Some(max_khz)) => {
                let lo = ceil_khz_to_gpc_ndiv(min_khz);
                let hi = floor_khz_to_gpc_ndiv(max_khz);
                if lo <= hi {
                    GpcClockLock {
                        min_ndiv: lo,
                        max_ndiv: hi,
                    }
                } else {
                    let mid = min_khz.saturating_add(max_khz.saturating_sub(min_khz) / 2);
                    let snap = khz_to_gpc_ndiv(mid);
                    GpcClockLock {
                        min_ndiv: snap,
                        max_ndiv: snap,
                    }
                }
            }
        }
    }
}

/// Quantized GV100 GPC NAFLL locked clock bounds (`0` = that bound is unlocked; non-zero values
/// are valid NAFLL NDIVs in `MIN_IDLE_GPC_NDIV..=MAX_SAFE_GPC_NDIV`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpcClockLock {
    pub min_ndiv: u16,
    pub max_ndiv: u16,
}

impl GpcClockLock {
    pub const UNLOCKED: Self = Self {
        min_ndiv: 0,
        max_ndiv: 0,
    };

    #[inline]
    pub const fn is_active(self) -> bool {
        self.min_ndiv != 0 || self.max_ndiv != 0
    }

    #[inline]
    pub const fn pack(self) -> u32 {
        ((self.min_ndiv as u32) << 16) | (self.max_ndiv as u32)
    }

    #[inline]
    pub const fn unpack(packed: u32) -> Self {
        Self {
            min_ndiv: (packed >> 16) as u16,
            max_ndiv: (packed & 0xffff) as u16,
        }
    }

    /// True when the locked minimum clock exceeds the P8 low-power ceiling (`MIN_SAFE_GPC_NDIV`,
    /// `555 MHz`), so the GPU must stay in Active P0 rather than stepping down into P8 idle.
    #[inline]
    pub const fn prevent_low_power_idle(self) -> bool {
        self.min_ndiv > MIN_SAFE_GPC_NDIV
    }

    /// Applies the locked `[min_ndiv, max_ndiv]` envelope to an Active P0 target NDIV.
    ///
    /// Respects `base_ndiv == 0` (explicit `v100_p0_gpc_ndiv=0` disable) and keeps Active P0
    /// targets within `MIN_SAFE_GPC_NDIV..=MAX_SAFE_GPC_NDIV` so `boost_gv100_p0` always
    /// receives a safe P0 frequency.
    #[inline]
    pub const fn clamp_active_ndiv(self, base_ndiv: u16) -> u16 {
        if base_ndiv == 0 {
            return 0;
        }
        let hi = if self.max_ndiv == 0 || self.max_ndiv > MAX_SAFE_GPC_NDIV {
            MAX_SAFE_GPC_NDIV
        } else if self.max_ndiv < MIN_SAFE_GPC_NDIV {
            MIN_SAFE_GPC_NDIV
        } else {
            self.max_ndiv
        };
        let lo_raw = if self.min_ndiv > MIN_SAFE_GPC_NDIV {
            self.min_ndiv
        } else {
            MIN_SAFE_GPC_NDIV
        };
        let lo = if lo_raw > hi { hi } else { lo_raw };
        if base_ndiv < lo {
            lo
        } else if base_ndiv > hi {
            hi
        } else {
            base_ndiv
        }
    }

    /// Applies the locked `[min_ndiv, max_ndiv]` envelope to a LowPower P8 idle target NDIV
    /// while respecting the hardware floor (`MIN_IDLE_GPC_NDIV` with V/F, `MIN_SAFE_GPC_NDIV`
    /// on the static boot rail).
    #[inline]
    pub const fn clamp_idle_ndiv(self, base_idle_ndiv: u16, vf_active: bool) -> u16 {
        let hw_min = if vf_active {
            MIN_IDLE_GPC_NDIV
        } else {
            MIN_SAFE_GPC_NDIV
        };
        let mut ndiv = base_idle_ndiv;
        if self.min_ndiv != 0 && ndiv < self.min_ndiv {
            ndiv = self.min_ndiv;
        }
        if self.max_ndiv != 0 && ndiv > self.max_ndiv {
            ndiv = self.max_ndiv;
        }
        if ndiv < hw_min {
            hw_min
        } else if ndiv > MAX_SAFE_GPC_NDIV {
            MAX_SAFE_GPC_NDIV
        } else {
            ndiv
        }
    }
}

/// Decodes the raw GV100 `VOLT_DEVICE_PWM` (`BIT 'P'` `P[27][0]`) LOGIC rail microvolts
/// from `NV_THERM_VID0_PWM_0` (`period` in `[11:0]`) and `NV_THERM_VID0_PWM_1` (`duty` in `[11:0]`).
///
/// Returns `None` if either register is a bus error or carries an uninitialized/invalid duty/period.
#[inline]
pub const fn vid_pwm_to_rail_uv(pwm0: u32, pwm1: u32) -> Option<u32> {
    let Some((period, duty)) = super::pmu_volt::decode_vid0_pwm_raw(pwm0, pwm1) else {
        return None;
    };
    Some(300_000u32.saturating_add(duty.saturating_mul(1_000_000) / period))
}

/// Classification of a live `(VID0_PWM_0, VID0_PWM_1)` reading against Tesla V100's
/// [`V100_BOOT_RAIL_UV`] (`0x43 / 0xa0`, `718.75 mV`) boot reference.
///
/// Keeping [`RailCap::Unknown`] distinct from [`RailCap::Nominal`] ensures an unverified
/// or invalid PWM reading (bus error, `period == 0`, `duty == 0`, or `duty > period`)
/// never selects nominal P0 fabric/GPC targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailCap {
    /// Verified live rail at or above [`V100_BOOT_RAIL_UV`]: nominal V100 P0 targets allowed.
    Nominal,
    /// Verified live rail below [`V100_BOOT_RAIL_UV`]: all four NAFLL domains cap at `.0`.
    Derated(u16),
    /// Bus error or invalid PWM duty/period: voltage rail cannot be verified.
    Unknown,
}

/// Classifies a live `(VID0_PWM_0, VID0_PWM_1)` reading into [`RailCap`].
///
/// Below `718.75 mV` (e.g. Quadro GV100 per-die VBIOS bins `0x3b..0x3f` = `668.75..693.75 mV`),
/// derates by 6 NDIV (45 MHz) per 6.25 mV PWM step (`7.2 MHz/mV`), floored at
/// [`MIN_SAFE_GPC_NDIV`] (`74` = `555.0 MHz`).
#[inline]
pub const fn classify_boot_rail_cap(pwm0: u32, pwm1: u32) -> RailCap {
    match vid_pwm_to_rail_uv(pwm0, pwm1) {
        Some(rail_uv) => classify_boot_rail_uv(rail_uv),
        None => RailCap::Unknown,
    }
}

const fn classify_boot_rail_uv(rail_uv: u32) -> RailCap {
    if rail_uv >= V100_BOOT_RAIL_UV {
        return RailCap::Nominal;
    }
    let deficit_uv = V100_BOOT_RAIL_UV - rail_uv;
    let drop_ndiv = deficit_uv.saturating_mul(24).saturating_add(24_999) / 25_000;
    let cap = (BOOT_VOLT_MAX_GPC_NDIV as u32).saturating_sub(drop_ndiv);
    if cap <= MIN_SAFE_GPC_NDIV as u32 {
        RailCap::Derated(MIN_SAFE_GPC_NDIV)
    } else {
        RailCap::Derated(cap as u16)
    }
}

/// Computes a conservative all-domain (`XBAR`/`NVD`/`SYS`/`GPC`) NDIV ceiling when the live
/// GV100 `VID0_PWM` rail sits below Tesla V100's `0x43 / 0xa0` (`718.75 mV`) boot reference.
///
/// Returns `Some(cap)` only when the rail is verified below [`V100_BOOT_RAIL_UV`]. Callers
/// that must distinguish an unverified/invalid reading from a verified nominal rail should
/// call [`classify_boot_rail_cap`] directly.
#[inline]
pub const fn boot_volt_lower_rail_cap(pwm0: u32, pwm1: u32) -> Option<u16> {
    match classify_boot_rail_cap(pwm0, pwm1) {
        RailCap::Derated(cap) => Some(cap),
        RailCap::Nominal | RailCap::Unknown => None,
    }
}

/// Effective boot-voltage GPC NDIV ceiling for a live `(VID0_PWM_0, VID0_PWM_1)` reading.
#[inline]
pub const fn boot_volt_max_gpc_ndiv_for_pwm(pwm0: u32, pwm1: u32) -> u16 {
    match boot_volt_lower_rail_cap(pwm0, pwm1) {
        Some(cap) => cap,
        None => BOOT_VOLT_MAX_GPC_NDIV,
    }
}

/// Whether a clock raise has to fall back to the live `VID0_PWM` reading, and how far below
/// that reading the rail must be assumed to sit.
///
/// `None`: the PMU confirmed the voltage for the clock. `Some(0)`: the PMU transport has
/// failed (halted Falcon), so the PMU can't move the rail any more. Otherwise the PMU did not
/// confirm the voltage but may still be running, and a `VOLT_SET_VOLTAGE` whose reply timed out
/// may yet lower the rail by one step. Not more than one: `runtime_pmu_volt_step_live` sends the
/// next `VOLT_SET_VOLTAGE` only after the PMU has answered a voltage query behind the last one.
#[inline]
pub const fn unconfirmed_rail_margin_uv(volt_confirmed: bool, pmu_failed: bool) -> Option<u32> {
    if pmu_failed {
        Some(0)
    } else if volt_confirmed {
        None
    } else {
        Some(super::pmu_volt::MAX_VOLT_STEP_UV)
    }
}

/// GPC NDIV ceiling for a clock raise the PMU did not confirm, from the live `VID0_PWM` reading
/// less `margin_uv` ([`unconfirmed_rail_margin_uv`]). `None` when the rail can't be verified.
///
/// The `650 mV` P8 idle rail caps at [`MIN_SAFE_GPC_NDIV`] (555 MHz) instead of the 795 MHz
/// [`classify_boot_rail_cap`] allows; no `VOLT_SET_VOLTAGE` goes below that rail. With a margin,
/// any rail that may drop below [`V100_BOOT_RAIL_UV`] gets the same cap: the caller then stays on
/// P8 fabric clocks ([`fallback_fabric_cap`]), which `boost_gv100_p0` would size from the reading
/// alone.
pub fn pwm_fallback_gpc_cap(
    pwm0: u32,
    pwm1: u32,
    boot_volt_cap: u16,
    margin_uv: u32,
) -> Option<u16> {
    let rail_uv = vid_pwm_to_rail_uv(pwm0, pwm1)?;
    let hw_cap = match classify_boot_rail_cap(pwm0, pwm1) {
        RailCap::Unknown => return None,
        RailCap::Nominal if rail_uv.saturating_sub(margin_uv) >= V100_BOOT_RAIL_UV => {
            BOOT_VOLT_MAX_GPC_NDIV
        }
        RailCap::Derated(cap) if margin_uv == 0 && rail_uv > super::pmu_volt::MIN_SAFE_VOLT_UV => {
            cap
        }
        RailCap::Nominal | RailCap::Derated(_) => MIN_SAFE_GPC_NDIV,
    }
    .min(boot_volt_cap);
    (hw_cap >= MIN_SAFE_GPC_NDIV).then_some(hw_cap)
}

/// XBAR, NVD, and SYS ceiling that goes with a GPC cap from [`pwm_fallback_gpc_cap`]
/// (`u16::MAX`: no cap). A rail that only carries [`MIN_SAFE_GPC_NDIV`] keeps P8 fabric clocks.
#[inline]
pub const fn fallback_fabric_cap(gpc_cap: u16) -> u16 {
    if gpc_cap <= MIN_SAFE_GPC_NDIV {
        MIN_SAFE_GPC_NDIV
    } else {
        u16::MAX
    }
}

/// Applies an explicit boot-voltage GPC cap to a requested P0 GPC NDIV.
///
/// Returns `(effective_ndiv, was_clamped)`. A request above `boot_volt_cap` is honoured
/// only when the LOGIC rail was raised (`volt_raised`); otherwise it is lowered to the cap
/// and `was_clamped` is set so the caller can tell the operator (#367). `0` (leave the boot
/// clock) passes through.
#[inline]
pub const fn clamp_p0_gpc_ndiv_for_volt_cap(
    requested: u16,
    volt_raised: bool,
    boot_volt_cap: u16,
) -> (u16, bool) {
    let cap = if boot_volt_cap < MIN_SAFE_GPC_NDIV {
        MIN_SAFE_GPC_NDIV
    } else {
        boot_volt_cap
    };
    if requested > cap && !volt_raised {
        (cap, true)
    } else {
        (requested, false)
    }
}

/// Applies the Tesla V100 boot-voltage GPC cap ([`BOOT_VOLT_MAX_GPC_NDIV`]) to a requested
/// P0 GPC NDIV.
#[inline]
pub const fn clamp_p0_gpc_ndiv_for_volt(requested: u16, volt_raised: bool) -> (u16, bool) {
    clamp_p0_gpc_ndiv_for_volt_cap(requested, volt_raised, BOOT_VOLT_MAX_GPC_NDIV)
}

/// Outcome of one [`P0GpcClampNotice::retune`] pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P0GpcRetune {
    /// NDIV the request maps to after the boot-voltage cap.
    pub target: u16,
    /// NDIV in effect after this pass (unchanged when no write ran or the write failed).
    pub applied: u16,
    /// The clock write ran and succeeded.
    pub retuned: bool,
    /// The cap lowered the request, the capped clock is in effect, and this request has
    /// not been reported yet: log it now.
    pub report_clamp: bool,
}

impl P0GpcRetune {
    /// NDIV to name as "applied" in the capped-request notice.
    ///
    /// After a successful write that is the NDIV just written. When the write was
    /// skipped, the thermal guard, idle governor or power cap may have lowered the clock
    /// below the retune target without changing the retune baseline, so the notice
    /// names the live clock (`live_ndiv`, `SavedP0State::cur_gpc_ndiv`) instead. The
    /// live value is for the report only; it never feeds the write decision, which
    /// would raise the clock back to the cap during a hot tick.
    #[inline]
    pub const fn notice_ndiv(&self, live_ndiv: Option<u16>) -> u16 {
        if self.retuned {
            return self.applied;
        }
        match live_ndiv {
            Some(live) => live,
            None => self.applied,
        }
    }
}

/// Decides, for the bring-up path and for the governor tick (which re-reads the sysfs
/// parameter every pass), whether the GPC clock must be rewritten and whether a capped
/// request should be reported (#367).
///
/// A capped request is reported only once the capped clock is really in effect: either
/// this pass wrote it successfully, or an earlier boost is active and already sits at
/// the cap. A failed write is never reported as applied and is not remembered, so the
/// retry that succeeds reports it. Each capped request is reported once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P0GpcClampNotice {
    /// Last capped request already reported; `0` = none.
    reported: u16,
}

impl P0GpcClampNotice {
    pub const fn new() -> Self {
        Self { reported: 0 }
    }

    /// `applied` is the NDIV currently in effect (`0` before the first boost) and
    /// `boost_active` says whether an earlier boost took effect on this GPU. `write`
    /// performs the clock change to the given NDIV and returns whether it succeeded; it
    /// is called only when the target is non-zero and differs from `applied`.
    pub fn retune<F: FnOnce(u16) -> bool>(
        &mut self,
        requested: u16,
        volt_raised: bool,
        applied: u16,
        boost_active: bool,
        write: F,
    ) -> P0GpcRetune {
        self.retune_with_cap(
            requested,
            volt_raised,
            BOOT_VOLT_MAX_GPC_NDIV,
            applied,
            boost_active,
            |ndiv| write(ndiv).then_some(ndiv),
        )
    }

    /// Variant of [`Self::retune`] using a per-GPU `boot_volt_cap` derived from the live
    /// `VID0_PWM` rail (e.g. `172` on Tesla V100 `0x43`, `124..148` on Quadro GV100 `0x3b..0x3f`).
    ///
    /// `write` performs the clock change and returns `Some(effective_ndiv)` with the actual
    /// GPC NDIV that took effect (which may be lower than `target` if the boost routine
    /// observed a lower live voltage rail after the PWM write), or `None` on failure.
    pub fn retune_with_cap<F: FnOnce(u16) -> Option<u16>>(
        &mut self,
        requested: u16,
        volt_raised: bool,
        boot_volt_cap: u16,
        applied: u16,
        boost_active: bool,
        write: F,
    ) -> P0GpcRetune {
        self.retune_with_cap_dirty(
            requested,
            volt_raised,
            boot_volt_cap,
            applied,
            boost_active,
            false,
            write,
        )
    }

    /// Variant of [`Self::retune_with_cap`] that also re-issues `write` when `dirty` is
    /// `true` even if `target == applied`, so a failed boost that lowered fabric clocks
    /// before failing retries all four NAFLL domains on the Active path without clobbering
    /// the applied baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn retune_with_cap_dirty<F: FnOnce(u16) -> Option<u16>>(
        &mut self,
        requested: u16,
        volt_raised: bool,
        boot_volt_cap: u16,
        applied: u16,
        boost_active: bool,
        dirty: bool,
        write: F,
    ) -> P0GpcRetune {
        let (target, pre_clamped) =
            clamp_p0_gpc_ndiv_for_volt_cap(requested, volt_raised, boot_volt_cap);
        let written = if (target != applied || dirty) && target > 0 {
            write(target)
        } else {
            None
        };
        let (retuned, applied) = match written {
            Some(effective) => (true, effective),
            None => (false, applied),
        };
        let clamped = pre_clamped || (retuned && requested > 0 && applied < requested);
        if !clamped {
            self.reported = 0;
        }
        let in_effect = retuned || (!dirty && applied == target && boost_active);
        let report_clamp = clamped && in_effect && self.reported != requested;
        if report_clamp {
            self.reported = requested;
        }
        P0GpcRetune {
            target,
            applied,
            retuned,
            report_clamp,
        }
    }
}

impl Default for P0GpcClampNotice {
    fn default() -> Self {
        Self::new()
    }
}

/// Calibrated GV100 VID0 PWM duty for a given GPC NDIV (period = 160).
///
/// Derived from live stock 580.178.04 VF points on Tesla V100-SXM2-32GB:
/// - `NDIV 173 (1297.5 MHz)` -> `duty 68 (0x44)`
/// - `NDIV 179 (1342.5 MHz)` -> `duty 72 (0x48)`
/// - Extrapolated slope `+2/3` duty per NDIV + 1-step margin:
///   - `NDIV 160 (1200.0 MHz)` -> `duty 62 (0x3e)`
///   - `NDIV 184 (1380.0 MHz)` -> `duty 76 (0x4c)`
///   - `NDIV 204 (1530.0 MHz)` -> `duty 90 (0x5a)`
#[inline]
pub const fn vid_duty_for_ndiv(ndiv: u16) -> u32 {
    if ndiv <= 160 {
        return 62;
    }
    let delta = (ndiv as u32) - 160;
    let duty = 62 + (delta * 2 + 1) / 3 + 1;
    if duty > 96 {
        96
    } else {
        duty
    }
}

#[inline]
const fn is_bus_error(val: u32) -> bool {
    super::bar0_poll::is_pri_fault_word(val)
}

#[inline]
fn rd<R: RegisterIo>(regs: &mut R, offset: u32) -> u32 {
    regs.read32(offset).unwrap_or(u32::MAX)
}

#[inline]
fn wr<R: RegisterIo>(regs: &mut R, offset: u32, value: u32) {
    let _ = regs.write32(offset, value);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalTier {
    Full = 0,
    Warm = 1,
    Hot = 2,
}

impl ThermalTier {
    /// Maximum GPC NDIV permitted while in this thermal tier (`u16::MAX` for `Full`).
    #[inline]
    pub const fn max_gpc_ndiv(self) -> u16 {
        match self {
            Self::Full => u16::MAX,
            Self::Warm => WARM_GPC_NDIV,
            Self::Hot => HOT_GPC_NDIV,
        }
    }
}

/// Saved boot state + live dynamic boost state for thermal guard & clean teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedP0State {
    pub vid_pwm0: u32,
    pub vid_pwm1: u32,
    pub ldiv0: u32,
    pub ldiv1: u32,
    pub orig_ndiv: [u16; 4],
    pub max_gpc_ndiv: u16,
    pub cur_gpc_ndiv: u16,
    pub cur_vid_duty: u32,
    pub tier: ThermalTier,
}

impl SavedP0State {
    /// Returns a copy of `self` preserving the untouched pre-first-write teardown baseline
    /// (`vid_pwm0`, `vid_pwm1`, `ldiv0`, `ldiv1`, `orig_ndiv`) captured in `baseline`, while
    /// keeping `self`'s newly boosted live tracking fields (`max_gpc_ndiv`, `cur_gpc_ndiv`,
    /// `cur_vid_duty`, `tier`).
    #[inline]
    pub const fn with_baseline(self, baseline: Self) -> Self {
        Self {
            vid_pwm0: baseline.vid_pwm0,
            vid_pwm1: baseline.vid_pwm1,
            ldiv0: baseline.ldiv0,
            ldiv1: baseline.ldiv1,
            orig_ndiv: baseline.orig_ndiv,
            ..self
        }
    }

    /// Reconciles cached live boost state after a failed runtime `boost_gv100_p0` call:
    /// marks `cur_vid_duty` unknown so `thermal_tick_gv100_p0` will re-verify and reprogram
    /// `VID0_PWM` on the next readable tick, and refreshes `cur_gpc_ndiv` from hardware in
    /// case a pre-voltage clock reduction already lowered GPC.
    pub fn sync_after_failed_boost<R: RegisterIo>(&mut self, regs: &mut R) {
        self.cur_vid_duty = VID_DUTY_UNKNOWN;
        if let Some(live) = read_gv100_gpc_nafll_ndiv(regs) {
            if (MIN_SAFE_GPC_NDIV..=MAX_SAFE_GPC_NDIV).contains(&live) {
                self.cur_gpc_ndiv = live;
            }
        }
    }
}

/// Reads the live GV100 GPC NAFLL requested NDIV (`SW_FREQ_REQ[12:4]`), returning `None`
/// on a bus/PRI error.
pub fn read_gv100_gpc_nafll_ndiv<R: RegisterIo>(regs: &mut R) -> Option<u16> {
    let req = rd(regs, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ);
    if is_bus_error(req) {
        return None;
    }
    Some(((req >> 4) & 0x1ff) as u16)
}

/// Captures the GPU's untouched pre-boost VBIOS hardware state (`VID0_PWM_0/1`,
/// `LDIV_0/1`, and all four NAFLL `orig_ndiv`s) before any P0 clock or voltage write.
///
/// Retaining this snapshot before the first boost attempt ensures that even if the first
/// attempt lowers a clock or writes `VID0_PWM` before failing, teardown can still restore
/// the untouched hardware state and a later successful retry inherits the true baseline.
pub fn snapshot_gv100_p0_baseline<R: RegisterIo>(regs: &mut R) -> Option<SavedP0State> {
    if rd(regs, PMC_BOOT_0) != BOOT0_GV100 {
        return None;
    }
    let mut orig_ndiv = [0u16; 4];
    let mut i = 0usize;
    while i < 4 {
        let ctrl = rd(regs, NAFLLS[i] + NAFLL_OFF_CTRL);
        if is_bus_error(ctrl) || (ctrl & NAFLL_LOCKED_MASK) != NAFLL_LOCKED_MASK {
            return None;
        }
        let req = rd(regs, NAFLLS[i] + NAFLL_OFF_SW_FREQ_REQ);
        if is_bus_error(req) {
            return None;
        }
        orig_ndiv[i] = ((req >> 4) & 0x1ff) as u16;
        i += 1;
    }
    let vid_pwm0 = rd(regs, VID0_PWM_0);
    let vid_pwm1 = rd(regs, VID0_PWM_1);
    let ldiv0 = rd(regs, LDIV_0);
    let ldiv1 = rd(regs, LDIV_1);
    if is_bus_error(vid_pwm0)
        || is_bus_error(vid_pwm1)
        || is_bus_error(ldiv0)
        || is_bus_error(ldiv1)
    {
        return None;
    }
    let cur_gpc_ndiv = orig_ndiv[3];
    Some(SavedP0State {
        vid_pwm0,
        vid_pwm1,
        ldiv0,
        ldiv1,
        orig_ndiv,
        max_gpc_ndiv: cur_gpc_ndiv,
        cur_gpc_ndiv,
        cur_vid_duty: VID_DUTY_UNKNOWN,
        tier: ThermalTier::Full,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P0BoostStatus {
    Boosted {
        saved: SavedP0State,
        gpc_from_khz: u32,
        gpc_to_khz: u32,
        xbar_to_khz: u32,
    },
    Disabled,
    NotGv100(u32),
    NafllNotReady(u32),
    InvalidTarget(u16),
}

const NAFLLS: [u32; 4] = [NAFLL_XBAR, NAFLL_NVD, NAFLL_SYS, NAFLL_GPC];
const VID_DUTY_UNKNOWN: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VidWriteResult {
    /// Write succeeded (or saved values were already in place), trigger clear,
    /// and readback confirmed `(period & 0xfff, duty & 0xfff)`.
    Applied,
    /// Write succeeded and trigger cleared, but readback held a different valid
    /// PWM period/duty (e.g. Level-3 PRIV-locked `VID0_PWM` on live GV100 silicon).
    Unchanged,
    PreWriteFailed,
    PostWriteAmbiguous,
}

/// Outcome of [`restore_gv100_p0`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P0RestoreOutcome {
    /// Every NAFLL domain, derived LDIV, and `VID0_PWM` confirmed restored to `saved`.
    Restored,
    /// At least one NAFLL domain, LDIV, or `VID0_PWM` restore could not be confirmed;
    /// callers should retain `saved` for a subsequent retry rather than discarding it.
    Incomplete,
}

/// Converts a bounded GV100 NAFLL NDIV (`<= MAX_SAFE_GPC_NDIV`) to its quantized whole-MHz
/// 1x grid level `L(n) = floor(7500 * n / 1000)`, matching stock 580.178.04 `_nv014137rm`
/// (`0x1cca18`, `((n * 405) / 27) >> 1`).
#[inline]
pub(crate) const fn ndiv_to_1x_mhz(ndiv: u16) -> u16 {
    (ndiv_to_khz(ndiv) / 1_000) as u16
}

/// Quantizes a whole-MHz frequency down (`bFloor = 1`) to a NAFLL NDIV index `>= 1` on the
/// explicit documented GV100 1x `7.5 MHz` grid (`405 MHz / 27`, `stepDiv = 1`, `pClk+0x7ef = 1`,
/// `pNafllDev+0x3e = 0`).
///
/// Matches stock 580.178.04 `_nv012721rm` (`0x1cc950..0x1cc97f`): greatest `n >= 1` such that
/// `floor(7500 * n / 1000) <= freq_mhz`, clamping index `0` to `1` (`0x1cc8f7`/`0x1cc972`)
/// when `freq_mhz < 7`.
#[inline]
const fn quantize_1x_mhz_to_ndiv_floor_min1(freq_mhz: u16) -> u16 {
    let q = ((freq_mhz as u32) * 2 + 1) / 15;
    if q == 0 {
        1
    } else {
        q as u16
    }
}

/// Board-level V/F curve profile and VBIOS `CLK_PROG 1.0` slave fabric clock ratios
/// (`[XBAR%, NVD%, SYS%]` relative to `GPC`, matching `NAFLLS` domain order
/// `[XBAR, NVD, SYS, GPC]`).
///
/// # Stock host arithmetic vs. modeled open-loop policy
/// - **Verified stock 580.178.04 host frequency-stage calculation (`_nv012735rm` +
///   `_nv014137rm` / `_nv012721rm`):** for an active nonzero master frequency `master_mhz`
///   (whole 1x MHz), each slave domain scales in integer MHz via
///   `scaled_mhz = floor(master_mhz * pct / 100)` and quantizes down (`bFloor = 1`) on the
///   explicit documented GV100 1x `7.5 MHz` grid (`405 MHz / 27`, `stepDiv = 1`,
///   `bDomains1xSupported = 1`, `bFreqCtrl1x = 0`, no additional `+0x1f8` slave deltas and no
///   binding `CLK_PROG` per-program `freqMaxMHz` ceiling), clamping slave index `0` to `1`.
/// - **Modeled open-loop inputs and local nvdriver policy:**
///   - [`Self::clock_targets_capped`] / [`Self::clock_targets`] accept a caller-selected
///     pre-quantized master GPC NDIV (`master_mhz = floor(7500 * g / 1000)`), never
///     reverse-inferring an unknown pre-ratio master frequency.
///   - Ratio sentinel `0` and any ratio `> 100` are treated locally as `100%`.
///   - Explicit zero master (`0`) returns `[0; 4]`.
///   - Rail voltage caps and [`MAX_SAFE_GPC_NDIV`] are local master safety caps that constrain
///     the master GPC target (and effective master frequency) before follower scaling; per-domain
///     `[P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV]` ceilings and `fabric_cap` are applied last
///     (after follower quantization) so the minimum-one slave index never overrides a zero or
///     tighter follower safety cap.
/// - This models only the host frequency-domain scaling stage; it does not model PMU
///   `SW_FREQ_REQ` realization, closed-loop AVFS LUT droop, or VBIOS NAFLL table parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardClockCal {
    pub profile: pmu_volt::VfCurveProfile,
    pub ratios: [u8; 3],
}

impl BoardClockCal {
    /// Default Tesla V100 calibration: [`pmu_volt::VfCurveProfile::Standard`] with
    /// unscaled (`[0; 3]`, effectively `100%`) fabric limits bounded by
    /// `[P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV]` and the effective GPC NDIV.
    pub const STANDARD: Self = Self {
        profile: pmu_volt::VfCurveProfile::Standard,
        ratios: [0; 3],
    };

    #[inline]
    const fn scale_fabric_from_master_mhz(
        self,
        g: u16,
        master_mhz: u16,
        fabric_cap: u16,
    ) -> [u16; 4] {
        let mut targets = [P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, g];
        let mut i = 0usize;
        while i < 3 {
            let ratio = self.ratios[i];
            let pct = if ratio == 0 || ratio > 100 {
                100u32
            } else {
                ratio as u32
            };
            let scaled_mhz = ((master_mhz as u32) * pct / 100) as u16;
            let scaled_ndiv = quantize_1x_mhz_to_ndiv_floor_min1(scaled_mhz);
            if scaled_ndiv < targets[i] {
                targets[i] = scaled_ndiv;
            }
            if fabric_cap < targets[i] {
                targets[i] = fabric_cap;
            }
            i += 1;
        }
        targets
    }

    /// Computes `[XBAR, NVD, SYS, GPC]` NAFLL NDIV targets for a caller-selected pre-quantized
    /// `requested` GPC NDIV backed by live rail voltage `uv`, converting the effective capped
    /// master NDIV `g` to its 1x grid level `floor(7500 * g / 1000)` MHz before frequency-domain
    /// slave scaling and `bFloor = 1` quantization, then holding XBAR, NVD, and SYS at or below
    /// `[P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV]` and `fabric_cap` (for example
    /// [`fallback_fabric_cap`] on an unconfirmed-PMU wake, safe-down, retune, or power-cap step).
    ///
    /// Explicit `requested == 0` preserves `[0; 4]`, and `fabric_cap == 0` forces `[0, 0, 0, g]`
    /// because follower safety caps apply after the active minimum-one slave quantizer.
    ///
    /// # Caller contract
    /// - `uv` must be an already-validated rail reading (`None` when the decoder layer rejects a
    ///   bus error or invalid/unsettled hardware reading); measured overvoltage readings above
    ///   `MAX_SAFE_VOLT_UV` still yield bounded targets so downclock/rollback paths can operate.
    /// - `requested` must already be limited by the caller (e.g. via [`pwm_fallback_gpc_cap`] and
    ///   [`unconfirmed_rail_margin_uv`] when the PMU has not confirmed the rail).
    /// - **A computed target does not authorize active P0 clocks.** On [`RailCap::Nominal`]
    ///   (`uv >= V100_BOOT_RAIL_UV`), falling back to [`BOOT_VOLT_MAX_GPC_NDIV`] preserves
    ///   monotonicity across `718_749 -> 718_750 uV` as well as P8 idle and boot-rail restore;
    ///   active-P0 workstation callers (`gpc > MIN_SAFE_GPC_NDIV`) must separately verify
    ///   [`pmu_volt::VfCurveProfile::rail_uv_supports_ndiv`].
    #[inline]
    pub const fn clock_targets_capped(
        self,
        requested: u16,
        uv: Option<u32>,
        fabric_cap: u16,
    ) -> Option<[u16; 4]> {
        let Some(rail_uv) = uv else {
            return None;
        };
        let cap = match classify_boot_rail_uv(rail_uv) {
            RailCap::Unknown => return None,
            RailCap::Derated(cap) => cap,
            RailCap::Nominal => match self.profile.max_gpc_ndiv_for_rail_uv(rail_uv) {
                Some(cap) => cap,
                None => BOOT_VOLT_MAX_GPC_NDIV,
            },
        };
        let capped = if requested < cap { requested } else { cap };
        let g = if capped < MAX_SAFE_GPC_NDIV {
            capped
        } else {
            MAX_SAFE_GPC_NDIV
        };
        if g == 0 {
            return Some([0; 4]);
        }
        Some(self.scale_fabric_from_master_mhz(g, ndiv_to_1x_mhz(g), fabric_cap))
    }

    /// Computes `[XBAR, NVD, SYS, GPC]` NAFLL NDIV targets for a pre-quantized master GPC NDIV
    /// without an extra unconfirmed-rail `fabric_cap` (used for PMU-confirmed rails where
    /// [`unconfirmed_rail_margin_uv`] is `None`, or steady-state rail-ceiling checks).
    #[inline]
    pub const fn clock_targets(self, requested: u16, uv: Option<u32>) -> Option<[u16; 4]> {
        self.clock_targets_capped(requested, uv, u16::MAX)
    }
}

fn live_rail_supports_ndiv<R: RegisterIo>(regs: &mut R, target_ndiv: u16) -> bool {
    let pwm0 = rd(regs, VID0_PWM_0);
    let pwm1 = rd(regs, VID0_PWM_1);
    match classify_boot_rail_cap(pwm0, pwm1) {
        RailCap::Nominal => true,
        RailCap::Derated(cap) => target_ndiv <= cap,
        RailCap::Unknown => false,
    }
}

#[inline]
const fn vid_pwm_matches(v0: u32, v1: u32, period: u32, duty: u32) -> bool {
    (v0 & 0x0fff) == (period & 0x0fff) && (v1 & 0x0fff) == (duty & 0x0fff)
}

#[inline]
fn ldiv_matches<R: RegisterIo>(regs: &mut R, offset: u32, expected: u32) -> bool {
    !is_bus_error(expected) && rd(regs, offset) == expected
}

fn ldivs_match_saved<R: RegisterIo>(regs: &mut R, saved: SavedP0State) -> bool {
    ldiv_matches(regs, LDIV_0, saved.ldiv0) && ldiv_matches(regs, LDIV_1, saved.ldiv1)
}

fn vid_pwm_settled_at<R: RegisterIo>(regs: &mut R, period: u32, duty: u32) -> bool {
    if is_bus_error(period) || is_bus_error(duty) {
        return false;
    }
    let v1 = rd(regs, VID0_PWM_1);
    if is_bus_error(v1) || (v1 & VID_PWM_TRIGGER) != 0 {
        return false;
    }
    let v0 = rd(regs, VID0_PWM_0);
    !is_bus_error(v0) && vid_pwm_matches(v0, v1, period, duty)
}

fn write_vid_pwm<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    period: u32,
    duty: u32,
    delay_us: &mut D,
) -> VidWriteResult {
    let cur0 = rd(regs, VID0_PWM_0);
    let cur1 = rd(regs, VID0_PWM_1);
    if is_bus_error(cur0) || is_bus_error(cur1) {
        return VidWriteResult::PreWriteFailed;
    }
    let target0 = period & 0x0fff;
    let target1 = duty & 0x0fff;
    let new0 = (cur0 & 0xffff_f000) | target0;
    let new1 = (cur1 & 0xffff_f000) | target1 | VID_PWM_TRIGGER;
    if regs.write32(VID0_PWM_0, new0).is_err() || regs.write32(VID0_PWM_1, new1).is_err() {
        return VidWriteResult::PostWriteAmbiguous;
    }
    let mut polls = 0u32;
    while polls < VID_POLL_LIMIT {
        let v1 = rd(regs, VID0_PWM_1);
        if is_bus_error(v1) {
            return VidWriteResult::PostWriteAmbiguous;
        }
        if (v1 & VID_PWM_TRIGGER) == 0 {
            let v0 = rd(regs, VID0_PWM_0);
            if is_bus_error(v0) {
                return VidWriteResult::PostWriteAmbiguous;
            }
            if vid_pwm_matches(v0, v1, period, duty) {
                return VidWriteResult::Applied;
            }
            return VidWriteResult::Unchanged;
        }
        delay_us(10);
        polls += 1;
    }
    VidWriteResult::PostWriteAmbiguous
}

fn write_nafll_ndiv<R: RegisterIo>(regs: &mut R, base: u32, ndiv: u16) -> bool {
    let cur = rd(regs, base + NAFLL_OFF_SW_FREQ_REQ);
    if is_bus_error(cur) {
        return false;
    }
    let next = (cur & !(NAFLL_NDIV_MASK | NAFLL_SW_OVERRIDE_NDIV))
        | (((ndiv as u32) & 0x1ff) << 4)
        | NAFLL_SW_OVERRIDE_NDIV;
    regs.write32(base + NAFLL_OFF_SW_FREQ_REQ, next).is_ok()
}

fn ramp_naflls<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    from: [u16; 4],
    to: [u16; 4],
    delay_us: &mut D,
) -> bool {
    let mut cur = from;
    loop {
        let mut any_moved = false;
        let mut i = 0usize;
        while i < 4 {
            if cur[i] < to[i] {
                let next = cur[i].saturating_add(RAMP_STEP_NDIV).min(to[i]);
                if !write_nafll_ndiv(regs, NAFLLS[i], next) {
                    return false;
                }
                cur[i] = next;
                any_moved = true;
            } else if cur[i] > to[i] {
                let next = cur[i].saturating_sub(RAMP_STEP_NDIV).max(to[i]);
                if !write_nafll_ndiv(regs, NAFLLS[i], next) {
                    return false;
                }
                cur[i] = next;
                any_moved = true;
            }
            i += 1;
        }
        if !any_moved {
            break;
        }
        delay_us(RAMP_DELAY_US);
    }
    true
}

fn ramp_single_gpc<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    from: u16,
    to: u16,
    delay_us: &mut D,
) -> (u16, bool) {
    let mut cur = from;
    while cur != to {
        let next = if cur < to {
            cur.saturating_add(RAMP_STEP_NDIV).min(to)
        } else {
            cur.saturating_sub(RAMP_STEP_NDIV).max(to)
        };
        if !write_nafll_ndiv(regs, NAFLL_GPC, next) {
            return (cur, false);
        }
        cur = next;
        delay_us(RAMP_DELAY_US);
    }
    (cur, true)
}

/// Raises GV100 voltage and smoothly ramps XBAR/NVD/SYS/GPC NAFLLs to P0 boost.
///
/// Pass `target_gpc_ndiv == 0` to leave clocks at VBIOS boot defaults.
#[inline]
pub fn boost_gv100_p0<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    target_gpc_ndiv: u16,
    delay_us: D,
) -> P0BoostStatus {
    boost_gv100_p0_capped(regs, target_gpc_ndiv, u16::MAX, delay_us)
}

/// [`boost_gv100_p0`] with XBAR, NVD, and SYS held at or below `fabric_cap`
/// ([`fallback_fabric_cap`]), on top of the limit the live `VID0_PWM` reading gives.
#[inline(never)]
pub fn boost_gv100_p0_capped<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    target_gpc_ndiv: u16,
    fabric_cap: u16,
    mut delay_us: D,
) -> P0BoostStatus {
    if target_gpc_ndiv == 0 {
        return P0BoostStatus::Disabled;
    }
    if !(MIN_SAFE_GPC_NDIV..=MAX_SAFE_GPC_NDIV).contains(&target_gpc_ndiv) {
        return P0BoostStatus::InvalidTarget(target_gpc_ndiv);
    }

    let boot0 = rd(regs, PMC_BOOT_0);
    if boot0 != BOOT0_GV100 {
        return P0BoostStatus::NotGv100(boot0);
    }

    let mut orig_ndiv = [0u16; 4];
    let mut i = 0usize;
    while i < 4 {
        let ctrl = rd(regs, NAFLLS[i] + NAFLL_OFF_CTRL);
        if is_bus_error(ctrl) || (ctrl & NAFLL_LOCKED_MASK) != NAFLL_LOCKED_MASK {
            return P0BoostStatus::NafllNotReady(NAFLLS[i]);
        }
        let req = rd(regs, NAFLLS[i] + NAFLL_OFF_SW_FREQ_REQ);
        if is_bus_error(req) {
            return P0BoostStatus::NafllNotReady(NAFLLS[i]);
        }
        orig_ndiv[i] = ((req >> 4) & 0x1ff) as u16;
        i += 1;
    }

    let vid_pwm0 = rd(regs, VID0_PWM_0);
    let vid_pwm1 = rd(regs, VID0_PWM_1);
    let ldiv0 = rd(regs, LDIV_0);
    let ldiv1 = rd(regs, LDIV_1);
    if is_bus_error(vid_pwm0) {
        return P0BoostStatus::NafllNotReady(VID0_PWM_0);
    }
    if is_bus_error(vid_pwm1) {
        return P0BoostStatus::NafllNotReady(VID0_PWM_1);
    }
    if is_bus_error(ldiv0) {
        return P0BoostStatus::NafllNotReady(LDIV_0);
    }
    if is_bus_error(ldiv1) {
        return P0BoostStatus::NafllNotReady(LDIV_1);
    }

    let duty = vid_duty_for_ndiv(target_gpc_ndiv);

    // Step 0: Before writing a VID PWM duty that supports lower clocks than the
    // currently active NAFLLs (e.g. a live downclock retune), ramp those domains
    // DOWN first so a subsequent post-settle/rollback failure can never leave a
    // high clock running on a lowered voltage rail.
    let (pre_xbar, pre_nvd, pre_sys, pre_gpc) = match classify_boot_rail_cap(P0_VID_PERIOD, duty) {
        RailCap::Nominal => (P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, target_gpc_ndiv),
        RailCap::Derated(cap) => (
            P0_XBAR_NDIV.min(cap),
            P0_NVD_NDIV.min(cap),
            P0_SYS_NDIV.min(cap),
            target_gpc_ndiv.min(cap),
        ),
        RailCap::Unknown => (
            MIN_SAFE_GPC_NDIV,
            MIN_SAFE_GPC_NDIV,
            MIN_SAFE_GPC_NDIV,
            MIN_SAFE_GPC_NDIV,
        ),
    };
    let safe_down_targets = [
        orig_ndiv[0].min(pre_xbar).min(fabric_cap),
        orig_ndiv[1].min(pre_nvd).min(fabric_cap),
        orig_ndiv[2].min(pre_sys).min(fabric_cap),
        orig_ndiv[3].min(pre_gpc),
    ];
    let cur_ndiv = if safe_down_targets != orig_ndiv {
        if !ramp_naflls(regs, orig_ndiv, safe_down_targets, &mut delay_us) {
            return P0BoostStatus::NafllNotReady(NAFLL_GPC);
        }
        safe_down_targets
    } else {
        orig_ndiv
    };

    // Step 1: Program core voltage rail and wait for VR settling.
    match write_vid_pwm(regs, P0_VID_PERIOD, duty, &mut delay_us) {
        VidWriteResult::Applied | VidWriteResult::Unchanged => {}
        VidWriteResult::PreWriteFailed => return P0BoostStatus::NafllNotReady(VID0_PWM_1),
        VidWriteResult::PostWriteAmbiguous => {
            // Best-effort rollback of VID0_PWM if the write or trigger poll failed.
            let _ = write_vid_pwm(regs, vid_pwm0, vid_pwm1, &mut delay_us);
            return P0BoostStatus::NafllNotReady(VID0_PWM_1);
        }
    }
    delay_us(VR_SETTLE_US);

    // Read back the actual hardware rail after the PWM write: on live GV100 silicon,
    // `VID0_PWM_0/1` is Level-3 PRIV-locked to PMU, so direct writes are dropped and
    // low-voltage SKUs (Quadro GV100 `duty = 0x3b..0x3f`) stay below Tesla V100's `0x43`.
    // Cap ALL FOUR NAFLL domains (`XBAR`, `NVD`, `SYS`, `GPC`) to the safe ceiling for
    // the live rail, and withhold any clock increase if the post-write PWM reading is
    // a bus error or carries an invalid duty/period (`RailCap::Unknown`).
    let live_pwm0 = rd(regs, VID0_PWM_0);
    let live_pwm1 = rd(regs, VID0_PWM_1);
    let (eff_xbar, eff_nvd, eff_sys, eff_gpc) = match classify_boot_rail_cap(live_pwm0, live_pwm1) {
        RailCap::Nominal => (P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, target_gpc_ndiv),
        RailCap::Derated(cap) => (
            P0_XBAR_NDIV.min(cap),
            P0_NVD_NDIV.min(cap),
            P0_SYS_NDIV.min(cap),
            target_gpc_ndiv.min(cap),
        ),
        RailCap::Unknown => {
            let _ = write_vid_pwm(regs, vid_pwm0, vid_pwm1, &mut delay_us);
            return P0BoostStatus::NafllNotReady(VID0_PWM_1);
        }
    };
    let (eff_xbar, eff_nvd, eff_sys) = (
        eff_xbar.min(fabric_cap),
        eff_nvd.min(fabric_cap),
        eff_sys.min(fabric_cap),
    );

    let saved = SavedP0State {
        vid_pwm0,
        vid_pwm1,
        ldiv0,
        ldiv1,
        orig_ndiv,
        max_gpc_ndiv: eff_gpc,
        cur_gpc_ndiv: eff_gpc,
        cur_vid_duty: vid_duty_for_ndiv(eff_gpc),
        tier: ThermalTier::Full,
    };

    // Step 2: Set derived SYS/HUB LDIV to div-2.0 before raising fabric clocks above boot.
    if eff_sys > MIN_SAFE_GPC_NDIV {
        wr(regs, LDIV_0, P0_LDIV_VAL);
        wr(regs, LDIV_1, P0_LDIV_VAL);
    }

    // Step 3: Smoothly ramp XBAR, NVD, SYS, and GPC NAFLLs to effective P0 targets.
    let targets = [eff_xbar, eff_nvd, eff_sys, eff_gpc];
    if !ramp_naflls(regs, cur_ndiv, targets, &mut delay_us) {
        let _ = restore_gv100_p0(regs, saved, &mut delay_us);
        return P0BoostStatus::NafllNotReady(NAFLL_GPC);
    }

    P0BoostStatus::Boosted {
        saved,
        gpc_from_khz: ndiv_to_khz(orig_ndiv[3]),
        gpc_to_khz: ndiv_to_khz(eff_gpc),
        xbar_to_khz: ndiv_to_khz(eff_xbar),
    }
}

/// Smoothly downclocks all four GV100 NAFLL domains (`XBAR`, `NVD`, `SYS` -> `555 MHz`,
/// `GPC` -> `idle_gpc_ndiv` in `[MIN_IDLE_GPC_NDIV..=MIN_SAFE_GPC_NDIV]`) for P8 low-power
/// idle (`#397`). Callers should lower LOGIC rail voltage AFTER this returns `true`, and
/// raise voltage back BEFORE calling `boost_gv100_p0` on wake.
#[inline(never)]
pub fn set_gv100_idle_clocks<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    state: &mut SavedP0State,
    idle_gpc_ndiv: u16,
    mut delay_us: D,
) -> bool {
    if !(MIN_IDLE_GPC_NDIV..=MIN_SAFE_GPC_NDIV).contains(&idle_gpc_ndiv) {
        return false;
    }
    if rd(regs, PMC_BOOT_0) != BOOT0_GV100 {
        return false;
    }
    let mut cur_ndiv = [0u16; 4];
    let mut i = 0usize;
    while i < 4 {
        let ctrl = rd(regs, NAFLLS[i] + NAFLL_OFF_CTRL);
        if is_bus_error(ctrl) || (ctrl & NAFLL_LOCKED_MASK) != NAFLL_LOCKED_MASK {
            return false;
        }
        let req = rd(regs, NAFLLS[i] + NAFLL_OFF_SW_FREQ_REQ);
        if is_bus_error(req) {
            return false;
        }
        cur_ndiv[i] = ((req >> 4) & 0x1ff) as u16;
        i += 1;
    }
    let targets = [
        MIN_SAFE_GPC_NDIV,
        MIN_SAFE_GPC_NDIV,
        MIN_SAFE_GPC_NDIV,
        idle_gpc_ndiv,
    ];
    if !ramp_naflls(regs, cur_ndiv, targets, &mut delay_us) {
        return false;
    }
    let mut verify = 0usize;
    while verify < 4 {
        let req = rd(regs, NAFLLS[verify] + NAFLL_OFF_SW_FREQ_REQ);
        if is_bus_error(req) || ((req >> 4) & 0x1ff) as u16 != targets[verify] {
            return false;
        }
        verify += 1;
    }
    state.cur_gpc_ndiv = idle_gpc_ndiv;
    true
}

/// 1 Hz dynamic thermal guard: reads on-die temperature from GV100 TSENSE
/// (`0x20460`, matching stock `_nv059303rm`/`_nv059099rm`) with `0x20400` fallback
/// via `NvTemp::from_control_sensors`, and smoothly adjusts GPC NAFLL & VID0
/// voltage with hysteresis.
///
/// When neither sensor returns a valid sample (e.g. `0x20460` bits `[30:29] == 0`
/// and `0x20400` is `0`, `> 125`, or a PRI/bus error), returns `None` without
/// modifying `state.tier`, clocks, or voltage (#1469).
///
/// Returns `Some((temp_c, new_gpc_khz))` only when a tier transition occurs.
#[inline(never)]
pub fn thermal_tick_gv100_p0<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    state: &mut SavedP0State,
    mut delay_us: D,
) -> Option<(u32, u32)> {
    let tsense = rd(
        regs,
        super::thermal_power::NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
    );
    let i2cs = rd(regs, THERM_TEMP_C);
    let temp = super::thermal_power::NvTemp::from_control_sensors(tsense, i2cs)?;
    let whole_c = temp.whole_celsius();
    if whole_c <= 0 {
        return None;
    }
    let temp_c = whole_c as u32;
    let next_tier = match state.tier {
        ThermalTier::Full => {
            if temp_c >= TEMP_HOT_ENTER_C {
                ThermalTier::Hot
            } else if temp_c >= TEMP_WARM_ENTER_C {
                ThermalTier::Warm
            } else {
                ThermalTier::Full
            }
        }
        ThermalTier::Warm => {
            if temp_c >= TEMP_HOT_ENTER_C {
                ThermalTier::Hot
            } else if temp_c <= TEMP_WARM_EXIT_C {
                ThermalTier::Full
            } else {
                ThermalTier::Warm
            }
        }
        ThermalTier::Hot => {
            if temp_c <= TEMP_WARM_EXIT_C {
                ThermalTier::Full
            } else if temp_c <= TEMP_HOT_EXIT_C {
                ThermalTier::Warm
            } else {
                ThermalTier::Hot
            }
        }
    };
    let next_ndiv = state.max_gpc_ndiv.min(next_tier.max_gpc_ndiv());
    let next_duty = vid_duty_for_ndiv(next_ndiv);
    let volt_synced = state.cur_vid_duty != VID_DUTY_UNKNOWN && state.cur_vid_duty == next_duty;
    if next_tier == state.tier && state.cur_gpc_ndiv == next_ndiv && volt_synced {
        return None;
    }
    if next_ndiv > state.cur_gpc_ndiv {
        // Raising clock: raise voltage FIRST (and always reprogram when voltage is unknown),
        // wait VR settle, then ramp clock UP. If hardware retained another rail (e.g.
        // PRIV-locked silicon), proceed only when the live rail already supports `next_ndiv`.
        if !volt_synced {
            match write_vid_pwm(regs, P0_VID_PERIOD, next_duty, &mut delay_us) {
                VidWriteResult::Applied => {
                    delay_us(VR_SETTLE_US);
                    state.cur_vid_duty = next_duty;
                }
                VidWriteResult::Unchanged => {
                    if !live_rail_supports_ndiv(regs, next_ndiv) {
                        state.cur_vid_duty = VID_DUTY_UNKNOWN;
                        return None;
                    }
                    state.cur_vid_duty = next_duty;
                }
                VidWriteResult::PreWriteFailed => return None,
                VidWriteResult::PostWriteAmbiguous => {
                    state.cur_vid_duty = VID_DUTY_UNKNOWN;
                    return None;
                }
            }
        }
        let (reached, ok) = ramp_single_gpc(regs, state.cur_gpc_ndiv, next_ndiv, &mut delay_us);
        state.cur_gpc_ndiv = reached;
        if !ok {
            return None;
        }
    } else if next_ndiv < state.cur_gpc_ndiv {
        // Lowering clock: ramp clock DOWN first; only lower voltage once the
        // clock ramp completed cleanly so GPC is never undervolted.
        let (reached, ok) = ramp_single_gpc(regs, state.cur_gpc_ndiv, next_ndiv, &mut delay_us);
        state.cur_gpc_ndiv = reached;
        if !ok {
            return None;
        }
        if !volt_synced {
            match write_vid_pwm(regs, P0_VID_PERIOD, next_duty, &mut delay_us) {
                VidWriteResult::Applied => {
                    delay_us(VR_SETTLE_US);
                    state.cur_vid_duty = next_duty;
                }
                VidWriteResult::Unchanged => {
                    if live_rail_supports_ndiv(regs, next_ndiv) {
                        state.cur_vid_duty = next_duty;
                    } else {
                        state.cur_vid_duty = VID_DUTY_UNKNOWN;
                    }
                }
                VidWriteResult::PreWriteFailed => {}
                VidWriteResult::PostWriteAmbiguous => {
                    state.cur_vid_duty = VID_DUTY_UNKNOWN;
                }
            }
        }
    } else if !volt_synced {
        // Clock already matches target NDIV, but a previous voltage write failed or
        // became ambiguous: reconcile VID PWM on this tick without changing clocks.
        match write_vid_pwm(regs, P0_VID_PERIOD, next_duty, &mut delay_us) {
            VidWriteResult::Applied => {
                delay_us(VR_SETTLE_US);
                state.cur_vid_duty = next_duty;
            }
            VidWriteResult::Unchanged => {
                if live_rail_supports_ndiv(regs, next_ndiv) {
                    state.cur_vid_duty = next_duty;
                } else {
                    state.cur_vid_duty = VID_DUTY_UNKNOWN;
                }
            }
            VidWriteResult::PreWriteFailed => {}
            VidWriteResult::PostWriteAmbiguous => {
                state.cur_vid_duty = VID_DUTY_UNKNOWN;
            }
        }
        if next_tier == state.tier {
            return None;
        }
    }
    state.tier = next_tier;
    Some((temp_c, ndiv_to_khz(next_ndiv)))
}

/// Lowers any GV100 NAFLL domain currently above `saved.orig_ndiv` down to `saved.orig_ndiv`
/// and confirms via readback that all four domains sit at `<= saved.orig_ndiv`.
///
/// Used both as Phase 1 of [`restore_gv100_p0`] and before PMU Level-3 voltage rollback so
/// `VID0_PWM` is never lowered while any NAFLL domain is still boosted above boot clocks.
#[inline(never)]
pub fn lower_gv100_p0_clocks_to_baseline<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    saved: SavedP0State,
    delay_us: &mut D,
) -> ([u16; 4], [bool; 4]) {
    if rd(regs, PMC_BOOT_0) != BOOT0_GV100 {
        return ([0u16; 4], [true; 4]);
    }
    let mut cur = [0u16; 4];
    let mut cur_known = [false; 4];
    let mut i = 0usize;
    while i < 4 {
        let req = rd(regs, NAFLLS[i] + NAFLL_OFF_SW_FREQ_REQ);
        if !is_bus_error(req) {
            cur[i] = ((req >> 4) & 0x1ff) as u16;
            cur_known[i] = true;
        }
        i += 1;
    }

    // Lower any clocks above `saved.orig_ndiv` FIRST before changing voltage;
    // continue ramping readable domains even if one NAFLL domain hits a bus error so
    // partial clock/LDIV teardown still completes while keeping the voltage-drop guard intact.
    let mut failed = [false; 4];
    loop {
        let mut any_moved = false;
        let mut idx = 0usize;
        while idx < 4 {
            if failed[idx] {
                idx += 1;
                continue;
            }
            if !cur_known[idx] {
                let req = rd(regs, NAFLLS[idx] + NAFLL_OFF_SW_FREQ_REQ);
                if is_bus_error(req) {
                    failed[idx] = true;
                    idx += 1;
                    continue;
                }
                cur[idx] = ((req >> 4) & 0x1ff) as u16;
                cur_known[idx] = true;
            }
            if cur[idx] > saved.orig_ndiv[idx] {
                let next = cur[idx]
                    .saturating_sub(RAMP_STEP_NDIV)
                    .max(saved.orig_ndiv[idx]);
                if !write_nafll_ndiv(regs, NAFLLS[idx], next) {
                    failed[idx] = true;
                } else {
                    cur[idx] = next;
                    any_moved = true;
                }
            }
            idx += 1;
        }
        if !any_moved {
            break;
        }
        delay_us(RAMP_DELAY_US);
    }

    // Confirm every non-failed domain actually reads back <= saved.orig_ndiv before Phase 2
    // lowers LDIVs or VID0_PWM so a silently dropped NAFLL down-ramp store cannot undervolt it.
    let mut idx = 0usize;
    while idx < 4 {
        if !failed[idx] {
            let req = rd(regs, NAFLLS[idx] + NAFLL_OFF_SW_FREQ_REQ);
            if is_bus_error(req) {
                failed[idx] = true;
            } else {
                let live = ((req >> 4) & 0x1ff) as u16;
                cur[idx] = live;
                if live > saved.orig_ndiv[idx] {
                    failed[idx] = true;
                }
            }
        }
        idx += 1;
    }
    (cur, failed)
}

/// Restores GV100 NAFLL clocks, derived LDIVs, and boot core voltage in voltage-safe order:
///
/// 1. Ramp DOWN any NAFLL domain above `saved.orig_ndiv` before changing voltage or LDIVs.
/// 2. Restore derived LDIVs (when SYS ramped cleanly) and `VID0_PWM` (when every domain ramped
///    cleanly), confirming via readback that `VID0_PWM_0/1` hold `saved.vid_pwm0/1` with the
///    trigger clear (including when the saved values are already in place), then settle
///    `VR_SETTLE_US`.
/// 3. Only after both LDIVs and `VID0_PWM` are confirmed restored, ramp UP any NAFLL domain
///    sitting below `saved.orig_ndiv` (for example after a failed downclock attempt or idle
///    P-state).
///
/// Returns [`P0RestoreOutcome::Restored`] only when all four NAFLL domains, both LDIVs, and
/// `VID0_PWM` are confirmed back at `saved`; otherwise returns [`P0RestoreOutcome::Incomplete`]
/// so the caller retains `saved` for retry instead of discarding the baseline.
#[inline(never)]
pub fn restore_gv100_p0<R: RegisterIo, D: FnMut(u32)>(
    regs: &mut R,
    saved: SavedP0State,
    mut delay_us: D,
) -> P0RestoreOutcome {
    if rd(regs, PMC_BOOT_0) != BOOT0_GV100 {
        return P0RestoreOutcome::Incomplete;
    }
    let (mut cur, mut failed) = lower_gv100_p0_clocks_to_baseline(regs, saved, &mut delay_us);

    // Phase 2: Restore LDIVs (only if SYS reached <= orig_ndiv[2], confirming via readback)
    // and VID0_PWM (only if every domain is confirmed <= orig_ndiv and readback verifies the
    // saved period and duty with the trigger bit clear).
    let ldiv_restored = if !failed[2] {
        let ok0 = !is_bus_error(saved.ldiv0)
            && regs.write32(LDIV_0, saved.ldiv0).is_ok()
            && ldiv_matches(regs, LDIV_0, saved.ldiv0);
        let ok1 = !is_bus_error(saved.ldiv1)
            && regs.write32(LDIV_1, saved.ldiv1).is_ok()
            && ldiv_matches(regs, LDIV_1, saved.ldiv1);
        ok0 && ok1
    } else {
        false
    };
    let vid_restored = if !failed[0]
        && !failed[1]
        && !failed[2]
        && !failed[3]
        && write_vid_pwm(regs, saved.vid_pwm0, saved.vid_pwm1, &mut delay_us)
            == VidWriteResult::Applied
    {
        delay_us(VR_SETTLE_US);
        true
    } else {
        false
    };

    // Phase 3: Only after both LDIVs and `saved.vid_pwm` are confirmed restored and settled,
    // ramp UP any domain sitting below `saved.orig_ndiv` so clocks never exceed the live rail.
    if vid_restored && ldiv_restored {
        loop {
            let mut any_moved = false;
            let mut idx = 0usize;
            while idx < 4 {
                if !failed[idx] && cur[idx] < saved.orig_ndiv[idx] {
                    let next = cur[idx]
                        .saturating_add(RAMP_STEP_NDIV)
                        .min(saved.orig_ndiv[idx]);
                    if !write_nafll_ndiv(regs, NAFLLS[idx], next) {
                        failed[idx] = true;
                    } else {
                        cur[idx] = next;
                        any_moved = true;
                    }
                }
                idx += 1;
            }
            if !any_moved {
                break;
            }
            delay_us(RAMP_DELAY_US);
        }
    }

    // Read back all four NAFLL domains before reporting `Restored` so a silently ignored
    // store in Phase 1 or Phase 3 cannot discard the baseline prematurely.
    let mut naflls_confirmed = !failed[0] && !failed[1] && !failed[2] && !failed[3];
    if naflls_confirmed {
        let mut idx = 0usize;
        while idx < 4 {
            let req = rd(regs, NAFLLS[idx] + NAFLL_OFF_SW_FREQ_REQ);
            if is_bus_error(req) || (((req >> 4) & 0x1ff) as u16) != saved.orig_ndiv[idx] {
                naflls_confirmed = false;
                break;
            }
            idx += 1;
        }
    }

    // stock divergence SD-43: re-confirm both derived LDIVs and settled saved
    // `VID0_PWM_0/1` after Phase 3 (including no-ramp restores) so post-Phase-2 or
    // post-ramp drift, faults, or pending trigger bits cannot report `Restored`.
    if vid_restored
        && ldiv_restored
        && naflls_confirmed
        && ldivs_match_saved(regs, saved)
        && vid_pwm_settled_at(regs, saved.vid_pwm0, saved.vid_pwm1)
    {
        P0RestoreOutcome::Restored
    } else {
        P0RestoreOutcome::Incomplete
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_abi::NvStatus;
    extern crate std;
    use std::collections::BTreeMap;

    struct MockGv100 {
        regs: BTreeMap<u32, u32>,
    }

    impl MockGv100 {
        fn new(boot0: u32) -> Self {
            let mut regs = BTreeMap::new();
            regs.insert(PMC_BOOT_0, boot0);
            regs.insert(VID0_PWM_0, 0x0000_0360);
            regs.insert(VID0_PWM_1, 0x0000_0000);
            regs.insert(THERM_TEMP_C, 38);
            regs.insert(LDIV_0, 0x8710_0001);
            regs.insert(LDIV_1, 0x8710_0001);
            for &base in &NAFLLS {
                regs.insert(base + NAFLL_OFF_CTRL, 0x0001_0001);
                regs.insert(base + NAFLL_OFF_DEBUG2, 0x0000_4a20);
                regs.insert(base + NAFLL_OFF_SW_FREQ_REQ, 0x3020_04ac);
            }
            Self { regs }
        }
    }

    impl RegisterIo for MockGv100 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            let stored = if offset == VID0_PWM_1 {
                value & !VID_PWM_TRIGGER
            } else {
                value
            };
            self.regs.insert(offset, stored);
            Ok(())
        }
    }

    /// `VID0_PWM_0/1` for a rail voltage on the 6.25 mV grid.
    fn pwm_for(rail_uv: u32) -> (u32, u32) {
        let duty = (rail_uv - 300_000) / 6_250;
        assert_eq!(vid_pwm_to_rail_uv(P0_VID_PERIOD, duty), Some(rail_uv));
        (P0_VID_PERIOD, duty)
    }

    /// The GPC cap of a wake, or `None` when it has to be retried.
    fn unconfirmed_cap(rail_uv: u32, pmu_failed: bool) -> Option<u16> {
        let (pwm0, pwm1) = pwm_for(rail_uv);
        let margin_uv = unconfirmed_rail_margin_uv(false, pmu_failed)?;
        pwm_fallback_gpc_cap(pwm0, pwm1, BOOT_VOLT_MAX_GPC_NDIV, margin_uv)
    }

    /// A PMU voltage request that timed out without a halt must not keep the GPU at idle
    /// clocks: the live PWM reading authorizes the wake as it does for a halted PMU.
    #[test]
    fn a_silent_pmu_that_has_not_halted_still_allows_a_wake() {
        assert_eq!(unconfirmed_cap(650_000, false), Some(MIN_SAFE_GPC_NDIV));
        assert_eq!(
            unconfirmed_cap(800_000, false),
            Some(BOOT_VOLT_MAX_GPC_NDIV)
        );
        assert_eq!(unconfirmed_rail_margin_uv(true, false), None);
    }

    /// The unanswered voltage step may still land, so the rail counts one step lower.
    #[test]
    fn an_unanswered_voltage_step_is_allowed_for() {
        let step = crate::gpu::pmu_volt::MAX_VOLT_STEP_UV;
        assert_eq!(
            unconfirmed_cap(V100_BOOT_RAIL_UV + step, false),
            Some(BOOT_VOLT_MAX_GPC_NDIV)
        );
        for rail_uv in (650_000..V100_BOOT_RAIL_UV + step).step_by(6_250) {
            assert_eq!(
                unconfirmed_cap(rail_uv, false),
                Some(MIN_SAFE_GPC_NDIV),
                "{rail_uv}"
            );
        }
    }

    /// A halted PMU can't move the rail: the reading counts in full.
    #[test]
    fn a_halted_pmu_keeps_the_full_pwm_cap() {
        assert_eq!(unconfirmed_rail_margin_uv(true, true), Some(0));
        assert_eq!(unconfirmed_cap(650_000, true), Some(MIN_SAFE_GPC_NDIV));
        assert_eq!(unconfirmed_cap(693_750, true), Some(148));
        assert_eq!(
            unconfirmed_cap(V100_BOOT_RAIL_UV, true),
            Some(BOOT_VOLT_MAX_GPC_NDIV)
        );
    }

    #[test]
    fn an_unreadable_rail_or_a_cap_below_the_safe_clock_allows_nothing() {
        let (pwm0, pwm1) = pwm_for(800_000);
        for margin_uv in [0, crate::gpu::pmu_volt::MAX_VOLT_STEP_UV] {
            assert_eq!(pwm_fallback_gpc_cap(u32::MAX, pwm1, 172, margin_uv), None);
            assert_eq!(pwm_fallback_gpc_cap(pwm0, 0, 172, margin_uv), None);
            assert_eq!(pwm_fallback_gpc_cap(pwm0, pwm1, 73, margin_uv), None);
            assert_eq!(pwm_fallback_gpc_cap(pwm0, pwm1, 148, margin_uv), Some(148));
        }
    }

    /// XBAR, NVD, SYS, and GPC after a boost to 555 MHz from `start` on a PRIV-locked rail.
    fn fabric_after_boost(rail_uv: u32, start: u16, gpc_cap: u16) -> [u16; 4] {
        struct Locked(MockGv100);
        impl RegisterIo for Locked {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.0.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if matches!(offset, VID0_PWM_0 | VID0_PWM_1) {
                    return Ok(());
                }
                self.0.write32(offset, value)
            }
        }
        let mut gpu = Locked(MockGv100::new(BOOT0_GV100));
        let (pwm0, pwm1) = pwm_for(rail_uv);
        gpu.0.regs.insert(VID0_PWM_0, pwm0);
        gpu.0.regs.insert(VID0_PWM_1, pwm1);
        for base in NAFLLS {
            let req = 0x3020_000c | (u32::from(start) << 4);
            gpu.0.regs.insert(base + NAFLL_OFF_SW_FREQ_REQ, req);
        }
        let fabric_cap = fallback_fabric_cap(gpc_cap);
        let status = boost_gv100_p0_capped(&mut gpu, MIN_SAFE_GPC_NDIV, fabric_cap, |_| {});
        assert!(
            matches!(status, P0BoostStatus::Boosted { .. }),
            "{status:?}"
        );
        NAFLLS.map(|base| ((gpu.0.regs[&(base + NAFLL_OFF_SW_FREQ_REQ)] >> 4) & 0x1ff) as u16)
    }

    /// A retune, a repair of a failed retune, or a power-cap step to 555 MHz keeps P8 fabric
    /// clocks while the PMU has not confirmed the rail, as the wake does. The second rail reads
    /// as nominal, but an unanswered step may still take it below the boot voltage.
    #[test]
    fn an_unconfirmed_rail_keeps_p8_fabric_clocks_in_every_boost() {
        for rail_uv in [650_000, V100_BOOT_RAIL_UV + 6_250] {
            let cap = unconfirmed_cap(rail_uv, false).unwrap();
            for start in [MIN_SAFE_GPC_NDIV, 106] {
                assert_eq!(
                    fabric_after_boost(rail_uv, start, cap),
                    [MIN_SAFE_GPC_NDIV; 4],
                    "{rail_uv} from {start}"
                );
            }
            // Once the PMU has answered there is no cap, and the fabric goes up again.
            let confirmed = fabric_after_boost(rail_uv, MIN_SAFE_GPC_NDIV, u16::MAX);
            assert!(confirmed[..3].iter().all(|&ndiv| ndiv > MIN_SAFE_GPC_NDIV));
        }
        assert_eq!(fallback_fabric_cap(MIN_SAFE_GPC_NDIV + 1), u16::MAX);
    }

    /// Independent host oracle: whole-MHz level `L(n) = floor(7500 * n / 1000)` on the explicit
    /// GV100 1x `7.5 MHz` grid, computed directly from the grid step without sharing production
    /// quantization formulas.
    fn independent_grid_level_mhz(ndiv: u16) -> u32 {
        (u32::from(ndiv) * 7_500) / 1_000
    }

    /// Independent host oracle for stock 580.178.04 `_nv012721rm` (`bFloor = 1`, minimum-1 index):
    /// finds the greatest positive `n >= 1` such that `L(n) <= freq_mhz` by binary-searching the
    /// monotone integer MHz level table, defaulting to `1` when `freq_mhz < L(1) = 7`.
    fn independent_oracle_floor_min1(freq_mhz: u16) -> u16 {
        let target = u32::from(freq_mhz);
        if target < independent_grid_level_mhz(1) {
            return 1;
        }
        let mut lo = 1u16;
        let mut hi = 1u16;
        while independent_grid_level_mhz(hi) <= target {
            hi = hi.saturating_mul(2);
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if independent_grid_level_mhz(mid) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Independent host oracle for stock 580.178.04 `_nv012735rm` + `_nv012721rm` (`bFloor = 1`):
    /// scales `master_mhz` in whole MHz (`floor(master_mhz * ratio / 100)`, cross-checked against
    /// `_nv012735rm`'s `0x51eb_851f >> 37` reciprocal multiply) and quantizes via level
    /// enumeration, returning `(scaled_mhz, ndiv)`.
    fn independent_oracle_slave(master_mhz: u16, ratio: u8) -> (u16, u16) {
        let scaled_mhz = ((u32::from(master_mhz) * u32::from(ratio)) / 100) as u16;
        let stock_magic =
            (((u64::from(master_mhz) * u64::from(ratio)) * 0x51eb_851fu64) >> 37) as u16;
        assert_eq!(scaled_mhz, stock_magic);
        (scaled_mhz, independent_oracle_floor_min1(scaled_mhz))
    }

    #[test]
    fn board_clock_targets_domain_order_ratios_rounding_and_standard_profile() {
        let boot = vid_pwm_to_rail_uv(P0_VID_PERIOD, V100_BOOT_VID_DUTY);
        assert_eq!(boot, Some(V100_BOOT_RAIL_UV));

        // Standard profile ([0; 3]) bounds fabric domains at min(P0_*_NDIV, gpc).
        let mut cal = BoardClockCal::STANDARD;
        assert_eq!(cal.profile, pmu_volt::VfCurveProfile::Standard);
        assert_eq!(cal.ratios, [0, 0, 0]);
        assert_eq!(cal.clock_targets(190, boot), Some([172; 4]));
        assert_eq!(cal.clock_targets(180, Some(900_000)), Some([180; 4]));
        assert_eq!(
            cal.clock_targets(190, Some(837_500)),
            Some([P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, 190])
        );
        assert_eq!(
            cal.clock_targets(204, Some(900_000)),
            Some([P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, MAX_SAFE_GPC_NDIV])
        );

        // Domain ordering [XBAR, NVD, SYS, GPC] with CLK_PROG 1.0 prog[4] ratios [95, 90, 93].
        cal.ratios = [95, 90, 93];
        assert_eq!(cal.clock_targets(190, boot), Some([163, 154, 159, 172]));
        // Pre-quantized GPC NDIV 167 (L(167) = 1252 MHz) yields [158, 150, 155, 167] under host
        // _nv012735rm (bFloor = 1); clock_targets never reverse-infers an unknown pre-ratio MHz.
        assert_eq!(cal.clock_targets(167, boot), Some([158, 150, 155, 167]));
        // Distinct ratios confirm index 0=XBAR, 1=NVD, 2=SYS (no transposition).
        let distinct = BoardClockCal {
            profile: pmu_volt::VfCurveProfile::Standard,
            ratios: [95, 80, 90],
        };
        assert_eq!(
            distinct.clock_targets(200, Some(900_000)),
            Some([184, 160, 180, 200])
        );

        // Local ratio policy (0 sentinel and >100 behave as 100%), minimum-one active slave
        // quantizer (40 * 1% and g = 1), explicit zero master preservation, and zero fabric cap
        // applied last so minimum-one never overrides a zero safety cap.
        let clamped_ratios = BoardClockCal {
            profile: pmu_volt::VfCurveProfile::Standard,
            ratios: [0, 101, 255],
        };
        assert_eq!(
            clamped_ratios.clock_targets(172, boot),
            Some([172, 172, 172, 172])
        );
        assert_eq!(clamped_ratios.clock_targets(0, boot), Some([0, 0, 0, 0]));
        let one_pct = BoardClockCal {
            profile: pmu_volt::VfCurveProfile::Standard,
            ratios: [1, 1, 1],
        };
        assert_eq!(one_pct.clock_targets(172, boot), Some([1, 1, 1, 172]));
        // Active nonzero master 40 (300 MHz) * 1% = 3 MHz < L(1) = 7 MHz -> min-1 index = 1.
        assert_eq!(
            one_pct.clock_targets(40, Some(650_000)),
            Some([1, 1, 1, 40])
        );
        // Active nonzero master 1 (7 MHz) * [95, 90, 93]% = [6, 6, 6] MHz -> min-1 index = 1.
        assert_eq!(cal.clock_targets(1, Some(650_000)), Some([1, 1, 1, 1]));
        // Explicit zero master is preserved as zero; explicit zero fabric_cap overrides min-1.
        assert_eq!(one_pct.clock_targets(0, Some(650_000)), Some([0, 0, 0, 0]));
        assert_eq!(cal.clock_targets(0, Some(900_000)), Some([0, 0, 0, 0]));
        assert_eq!(
            one_pct.clock_targets_capped(40, Some(650_000), 0),
            Some([0, 0, 0, 40])
        );
        assert_eq!(cal.clock_targets_capped(167, boot, 0), Some([0, 0, 0, 167]));

        // Cross-check production quantizer against both the independent level-enumeration oracle
        // and the exact stock 580.178.04 _nv012721rm (0x1cc950..0x1cc97f) instruction sequence
        // (R = 405, D = 27, 7ef = 1, 3e = 0, bFloor = 1) across all 65,536 u16 MHz inputs.
        for freq_mhz in 0u16..=u16::MAX {
            let f_adj = u32::from(freq_mhz) * 2 + 1;
            let num = (f_adj + 1) * 27;
            let mut stock_q = num / 405;
            if num % 405 == 0 {
                stock_q = (f_adj * 27) / 405;
            }
            if stock_q == 0 {
                stock_q = 1;
            }
            let oracle_q = independent_oracle_floor_min1(freq_mhz);
            assert_eq!(oracle_q, stock_q as u16);
            assert_eq!(quantize_1x_mhz_to_ndiv_floor_min1(freq_mhz), oracle_q);
        }
    }

    #[test]
    fn board_clock_targets_frequency_domain_boundaries_and_prior_regression() {
        let boot = vid_pwm_to_rail_uv(P0_VID_PERIOD, V100_BOOT_VID_DUTY);
        assert_eq!(boot, Some(V100_BOOT_RAIL_UV));
        let prog4 = BoardClockCal {
            profile: pmu_volt::VfCurveProfile::Standard,
            ratios: [95, 90, 93],
        };

        // 1. Single exhaustive sweep across all 20,400 active pairs (g = 1..=204, r = 1..=100)
        // plus explicit zero master (g = 0): verifies exact agreement with the independent
        // frequency-domain level-enumeration oracle (and `_nv012735rm` reciprocal multiply) on
        // GPC and all three fabric domains, while counting prior revision (b7dc0f52) direct-NDIV
        // `(g * r) / 100` divergences in BOTH directions (including overshooting at P0 points
        // 179/185 and undershooting at 186, plus 473 direct zeros where the stock minimum-one
        // quantizer produces 1).
        let p0_caps = [P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV];
        let prior_direct_ndiv =
            |g: u16, ratio: u8| ((u32::from(g) * u32::from(ratio)) / 100) as u16;
        let mut total_diffs = 0usize;
        let mut total_higher = 0usize;
        let mut total_lower = 0usize;
        let mut direct_zero_total = 0usize;
        let mut direct_zero_ge_7 = 0usize;
        let mut direct_zero_lt_7 = 0usize;
        let mut pos_diffs = 0usize;
        let mut pos_higher = 0usize;
        let mut pos_lower = 0usize;
        let mut max_diff_output = 0u16;
        for r in 1u8..=100 {
            let ratio_cal = BoardClockCal {
                profile: pmu_volt::VfCurveProfile::Standard,
                ratios: [r, r, r],
            };
            assert_eq!(
                ratio_cal.clock_targets(0, Some(900_000)),
                Some([0, 0, 0, 0])
            );
            for g in 1u16..=MAX_SAFE_GPC_NDIV {
                let master_mhz = independent_grid_level_mhz(g) as u16;
                let (scaled_mhz, expected_raw) = independent_oracle_slave(master_mhz, r);
                let got_all = ratio_cal.clock_targets(g, Some(900_000)).unwrap();
                assert_eq!(got_all[3], g);
                for (i, &cap) in p0_caps.iter().enumerate() {
                    assert_eq!(got_all[i], cap.min(expected_raw));
                }
                let prior_direct_raw = prior_direct_ndiv(g, r);
                let prior_direct_xbar = P0_XBAR_NDIV.min(prior_direct_raw);
                let got = got_all[0];
                if prior_direct_raw == 0 {
                    direct_zero_total += 1;
                    if u32::from(scaled_mhz) >= independent_grid_level_mhz(1) {
                        direct_zero_ge_7 += 1;
                    } else {
                        direct_zero_lt_7 += 1;
                    }
                }
                if got != prior_direct_xbar {
                    total_diffs += 1;
                    max_diff_output = max_diff_output.max(got).max(prior_direct_xbar);
                    if got > prior_direct_xbar {
                        total_higher += 1;
                    } else {
                        total_lower += 1;
                    }
                    if prior_direct_xbar > 0 {
                        pos_diffs += 1;
                        if got > prior_direct_xbar {
                            pos_higher += 1;
                        } else {
                            pos_lower += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(total_diffs, 1_022);
        assert_eq!(total_higher, 816);
        assert_eq!(total_lower, 206);
        assert_eq!(direct_zero_total, 473);
        assert_eq!(direct_zero_ge_7, 28);
        assert_eq!(direct_zero_lt_7, 445);
        assert_eq!(pos_diffs, 549);
        assert_eq!(pos_higher, 343);
        assert_eq!(pos_lower, 206);
        assert_eq!(max_diff_output, 173);

        // All 11 positive-direct divergences for V100 ratios [95, 90, 93] (plus 3 at g = 1):
        // note the three P0 boost points 179 (prior 170 > 169), 185 (prior 172 > 171), and
        // 186 (prior 172 < 173).
        const PROG4_POS_DIFFS: [(u16, usize, u16, u16); 11] = [
            (19, 0, 18, 17),
            (59, 0, 56, 55),
            (71, 2, 66, 65),
            (72, 2, 66, 67),
            (99, 0, 94, 93),
            (139, 0, 132, 131),
            (157, 2, 146, 145),
            (158, 2, 146, 147),
            (179, 0, 170, 169),
            (185, 2, 172, 171),
            (186, 2, 172, 173),
        ];
        for &(g, domain, prior_direct, expected_freq_domain) in &PROG4_POS_DIFFS {
            let got = prog4.clock_targets(g, Some(900_000)).unwrap();
            assert_eq!(prior_direct_ndiv(g, prog4.ratios[domain]), prior_direct);
            assert_ne!(got[domain], prior_direct);
            assert_eq!(got[domain], expected_freq_domain);
        }
        assert_eq!(
            prog4.clock_targets(179, Some(900_000)),
            Some([169, 161, 166, 179])
        );
        assert_eq!(
            prog4.clock_targets(185, Some(900_000)),
            Some([175, 166, 171, 185])
        );
        assert_eq!(
            prog4.clock_targets(186, Some(900_000)),
            Some([176, 167, 173, 186])
        );

        // 2. Adjacent bins 164, 166, 167, 168 and why NDIV = 167 alone does not identify
        // followers: under GV100 1x 7.5 MHz bFloor = 1, each of these four bins spans 7 or 8
        // integer MHz values that map to multiple distinct follower tuples under [95, 90, 93].
        //
        // #689 reported a 580.196.07 post-PMU AVFS SW_FREQ_REQ readback ([159, 151, 155] alongside
        // GPC 167, ~1245 MHz realized under AVFS) without a paired pre-ratio master or ROM ratio
        // dump; it is not an observed 580.178.04 host pre-ratio input. Within bin 167
        // (1252..=1259 MHz), pre-quantized 1252 MHz yields [158, 150, 155, 167], whereas 1258 MHz
        // is strictly a conditional pre-ratio witness yielding [159, 151, 155, 167]. No stock
        // capture parity is claimed here.
        let bin_164: [(u16, [u16; 4]); 7] = [
            (1230, [155, 147, 152, 164]),
            (1231, [155, 147, 152, 164]),
            (1232, [156, 147, 152, 164]),
            (1233, [156, 147, 152, 164]),
            (1234, [156, 148, 153, 164]),
            (1235, [156, 148, 153, 164]),
            (1236, [156, 148, 153, 164]),
        ];
        let bin_166: [(u16, [u16; 4]); 7] = [
            (1245, [157, 149, 154, 166]),
            (1246, [157, 149, 154, 166]),
            (1247, [157, 149, 154, 166]),
            (1248, [158, 149, 154, 166]),
            (1249, [158, 149, 154, 166]),
            (1250, [158, 150, 155, 166]),
            (1251, [158, 150, 155, 166]),
        ];
        let bin_167: [(u16, [u16; 4]); 8] = [
            (1252, [158, 150, 155, 167]),
            (1253, [158, 150, 155, 167]),
            (1254, [158, 150, 155, 167]),
            (1255, [159, 150, 155, 167]),
            (1256, [159, 150, 155, 167]),
            (1257, [159, 150, 155, 167]),
            (1258, [159, 151, 155, 167]),
            (1259, [159, 151, 156, 167]),
        ];
        let bin_168: [(u16, [u16; 4]); 7] = [
            (1260, [159, 151, 156, 168]),
            (1261, [159, 151, 156, 168]),
            (1262, [159, 151, 156, 168]),
            (1263, [159, 151, 156, 168]),
            (1264, [160, 151, 156, 168]),
            (1265, [160, 151, 156, 168]),
            (1266, [160, 151, 157, 168]),
        ];
        for (g, rows) in [
            (164u16, bin_164.as_slice()),
            (166u16, bin_166.as_slice()),
            (167u16, bin_167.as_slice()),
            (168u16, bin_168.as_slice()),
        ] {
            // Pre-quantized clock_targets(g) scales from the bin's lower quantized edge L(g)
            // (`rows[0].0`) as its chosen master frequency input (yielding `rows[0].1`, which
            // adjacent low MHz values in the same bin can also produce).
            assert_eq!(u32::from(rows[0].0), independent_grid_level_mhz(g));
            assert_eq!(prog4.clock_targets(g, boot), Some(rows[0].1));
            for &(master_mhz, expected) in rows {
                let prod_g = quantize_1x_mhz_to_ndiv_floor_min1(master_mhz);
                assert_eq!(independent_oracle_floor_min1(master_mhz), g);
                assert_eq!(prod_g, g);
                let oracle = [
                    independent_oracle_slave(master_mhz, 95).1,
                    independent_oracle_slave(master_mhz, 90).1,
                    independent_oracle_slave(master_mhz, 93).1,
                    g,
                ];
                assert_eq!(oracle, expected);
                assert_eq!(
                    prog4.scale_fabric_from_master_mhz(prod_g, master_mhz, u16::MAX),
                    expected
                );
            }
        }
        // Confirm bin 167 yields 4 distinct follower tuples across 1252..=1259 MHz when the
        // private production scaling helper is exercised with synthetic pre-ratio master MHz
        // inputs: pre-quantized 1252 MHz yields [158, 150, 155, 167], while synthetic 1258 MHz
        // yields [159, 151, 155, 167] and still honors follower fabric_cap.
        assert_eq!(
            prog4.scale_fabric_from_master_mhz(167, 1252, u16::MAX),
            [158, 150, 155, 167]
        );
        assert_eq!(
            prog4.scale_fabric_from_master_mhz(167, 1258, u16::MAX),
            [159, 151, 155, 167]
        );
        assert_eq!(
            prog4.scale_fabric_from_master_mhz(167, 1258, 0),
            [0, 0, 0, 167]
        );
        assert_eq!(
            prog4.scale_fabric_from_master_mhz(167, 1258, MIN_SAFE_GPC_NDIV),
            [MIN_SAFE_GPC_NDIV, MIN_SAFE_GPC_NDIV, MIN_SAFE_GPC_NDIV, 167]
        );
        let mut distinct_167 = [[0u16; 4]; 8];
        let mut n_distinct_167 = 0usize;
        for &(master_mhz, _) in &bin_167 {
            let t = prog4.scale_fabric_from_master_mhz(
                quantize_1x_mhz_to_ndiv_floor_min1(master_mhz),
                master_mhz,
                u16::MAX,
            );
            if !distinct_167[..n_distinct_167].contains(&t) {
                distinct_167[n_distinct_167] = t;
                n_distinct_167 += 1;
            }
        }
        assert_eq!(n_distinct_167, 4);

        // From pre-quantized 1252 MHz, no integer ratio 1..=100 lands on XBAR NDIV 159
        // (95% -> 1189 MHz -> 158; 96% -> 1201 MHz -> 160), and no single pre-quantized index
        // 1..=MAX_SAFE_GPC_NDIV yields [159, 151, 155] under [95, 90, 93].
        for r in 1u8..=100 {
            assert_ne!(independent_oracle_slave(1252, r).1, 159);
        }
        for g in 1u16..=MAX_SAFE_GPC_NDIV {
            let got = prog4.clock_targets(g, Some(900_000)).unwrap();
            assert_ne!([got[0], got[1], got[2]], [159, 151, 155]);
        }
    }

    const QUADRO_PROG4: BoardClockCal = BoardClockCal {
        profile: pmu_volt::VfCurveProfile::WorkstationStaticNafll,
        ratios: [95, 90, 93],
    };

    #[test]
    fn board_clock_targets_live_voltage_ceiling_missing_rail_and_safety_cap() {
        let quadro = QUADRO_PROG4;

        // Missing rail fails closed for both uncapped and capped entry points.
        for cal in [BoardClockCal::STANDARD, quadro] {
            assert_eq!(cal.clock_targets(190, None), None);
            assert_eq!(cal.clock_targets_capped(190, None, MIN_SAFE_GPC_NDIV), None);
            for (pwm0, pwm1) in [
                (0x360, 0),
                (0, 0x43),
                (P0_VID_PERIOD, 0x1ff),
                (u32::MAX, 0x43),
                (P0_VID_PERIOD, 0xbad0_0001),
            ] {
                assert_eq!(cal.clock_targets(190, vid_pwm_to_rail_uv(pwm0, pwm1)), None);
            }
        }

        // Derated low-boot rails and continuous transition across 718_749 -> 718_750 uV.
        assert_eq!(quadro.clock_targets(180, Some(0)), Some([70, 66, 68, 74]));
        assert_eq!(
            quadro.clock_targets(180, vid_pwm_to_rail_uv(0xa0, 0x2d)),
            Some([70, 66, 68, MIN_SAFE_GPC_NDIV])
        );
        assert_eq!(
            quadro.clock_targets(180, vid_pwm_to_rail_uv(0xa0, 0x3b)),
            Some([117, 111, 115, 124])
        );
        assert_eq!(
            quadro.clock_targets(180, vid_pwm_to_rail_uv(0xa0, 0x3f)),
            Some([140, 133, 137, 148])
        );
        assert_eq!(
            BoardClockCal::STANDARD.clock_targets(190, Some(V100_BOOT_RAIL_UV - 1)),
            Some([171; 4])
        );
        assert_eq!(
            BoardClockCal::STANDARD.clock_targets(190, Some(V100_BOOT_RAIL_UV)),
            Some([172; 4])
        );

        // Elevated Standard thresholds.
        assert_eq!(
            BoardClockCal::STANDARD.clock_targets(190, Some(756_249)),
            Some([172; 4])
        );
        assert_eq!(
            BoardClockCal::STANDARD.clock_targets(190, Some(756_250)),
            Some([173; 4])
        );

        // Elevated WorkstationStaticNafll thresholds (+/- 1 uV around 173, 180, 188).
        assert_eq!(
            quadro.clock_targets(188, Some(956_249)),
            Some([163, 154, 159, 172])
        );
        assert_eq!(
            quadro.clock_targets(188, Some(956_250)),
            Some([164, 155, 160, 173])
        );
        // g = 179 (1342 MHz) * 95% = 1274 MHz -> XBAR 169 (prior direct-NDIV overshot to 170).
        assert_eq!(
            quadro.clock_targets(188, Some(999_999)),
            Some([169, 161, 166, 179])
        );
        assert_eq!(
            quadro.clock_targets(188, Some(1_000_000)),
            Some([171, 162, 167, 180])
        );
        assert_eq!(
            quadro.clock_targets(204, Some(1_050_000)),
            Some([178, 169, 174, pmu_volt::WORKSTATION_MAX_GUARDED_GPC_NDIV])
        );

        // Hard safety cap (MAX_SAFE_GPC_NDIV = 204), measured overvoltage (0x79=1056250,
        // 0xa0=1300000), and u32::MAX at both high and legal NDIVs.
        let over_step = vid_pwm_to_rail_uv(P0_VID_PERIOD, 0x79).unwrap();
        let over_full = vid_pwm_to_rail_uv(P0_VID_PERIOD, P0_VID_PERIOD).unwrap();
        assert_eq!(over_step, 1_056_250);
        assert_eq!(over_full, 1_300_000);
        for uv in [1_050_000, over_step, over_full, u32::MAX] {
            for req in [204, 205, 217, AUTO_VBIOS_GPC_NDIV, u16::MAX] {
                assert_eq!(
                    BoardClockCal::STANDARD.clock_targets(req, Some(uv)),
                    Some([P0_XBAR_NDIV, P0_NVD_NDIV, P0_SYS_NDIV, MAX_SAFE_GPC_NDIV])
                );
            }
            for req in [188, 189, 204, AUTO_VBIOS_GPC_NDIV, u16::MAX] {
                assert_eq!(
                    quadro.clock_targets(req, Some(uv)),
                    Some([178, 169, 174, pmu_volt::WORKSTATION_MAX_GUARDED_GPC_NDIV])
                );
            }
            // Legal NDIV below ceiling passes through bounded by requested.
            assert_eq!(
                quadro.clock_targets(180, Some(uv)),
                Some([171, 162, 167, 180])
            );
            assert_eq!(
                BoardClockCal::STANDARD.clock_targets(180, Some(uv)),
                Some([180; 4])
            );
        }

        // Monotonicity in both requested NDIV and rail voltage.
        let mut uvs = [0u32; 84];
        let mut n = 0usize;
        uvs[n] = 0;
        n += 1;
        let mut v = 575_000u32;
        while v <= 1_062_500 {
            uvs[n] = v;
            n += 1;
            v += 6_250;
        }
        uvs[n] = over_full;
        n += 1;
        uvs[n] = u32::MAX;
        n += 1;
        for cal in [BoardClockCal::STANDARD, quadro] {
            for &uv in &uvs[..n] {
                let mut prev = [0u16; 4];
                for req in 0u16..=220 {
                    let cur = cal.clock_targets(req, Some(uv)).unwrap();
                    assert!(cur[3] <= req && cur[3] <= MAX_SAFE_GPC_NDIV);
                    for i in 0..4 {
                        assert!(cur[i] >= prev[i]);
                    }
                    prev = cur;
                }
            }
            for req in [40u16, 74, 172, 180, 188, 190, 204, 217] {
                let mut prev = [0u16; 4];
                for &uv in &uvs[..n] {
                    let cur = cal.clock_targets(req, Some(uv)).unwrap();
                    for i in 0..4 {
                        assert!(cur[i] >= prev[i]);
                    }
                    prev = cur;
                }
            }
        }
    }

    #[test]
    fn board_clock_targets_separate_workstation_active_p0_guard_and_idle_boot_exceptions() {
        let quadro = QUADRO_PROG4;
        // Mirrors e9dd1620's pure rail-authorization contract: active P0 (> MIN_SAFE_GPC_NDIV)
        // requires VfCurveProfile::rail_uv_supports_ndiv in addition to live <= clock_targets,
        // while P8 idle and boot-floor clocks (<= MIN_SAFE_GPC_NDIV) are governed by clock_targets.
        let active_p0_permitted = |live: [u16; 4], uv: u32| -> bool {
            if quadro.profile.is_workstation()
                && live[3] > MIN_SAFE_GPC_NDIV
                && !quadro.profile.rail_uv_supports_ndiv(uv, live[3])
            {
                return false;
            }
            quadro
                .clock_targets(live[3], Some(uv))
                .is_some_and(|caps| live.iter().zip(caps).all(|(&clock, cap)| clock <= cap))
        };

        // 0x67 (943_750 uV) vs 0x68 (950_000 uV): clock_targets preserves the Nominal boot
        // fallback [163, 154, 159, 172] at both voltages, but PR 4's active-P0 guard rejects
        // 943_750 uV and admits 950_000 uV.
        let sub_guard_uv = vid_pwm_to_rail_uv(P0_VID_PERIOD, 0x67).unwrap();
        let guard_uv = vid_pwm_to_rail_uv(P0_VID_PERIOD, 0x68).unwrap();
        assert_eq!(sub_guard_uv, 943_750);
        assert_eq!(guard_uv, pmu_volt::WORKSTATION_BOOT_GUARD_VOLT_UV);
        assert_eq!(
            quadro.clock_targets(188, Some(sub_guard_uv)),
            Some([163, 154, 159, BOOT_VOLT_MAX_GPC_NDIV])
        );
        assert!(!quadro.profile.rail_uv_supports_ndiv(sub_guard_uv, 172));
        assert!(!active_p0_permitted([163, 154, 159, 172], sub_guard_uv));

        assert_eq!(
            quadro.clock_targets(188, Some(guard_uv)),
            Some([163, 154, 159, BOOT_VOLT_MAX_GPC_NDIV])
        );
        assert!(quadro.profile.rail_uv_supports_ndiv(guard_uv, 172));
        assert!(active_p0_permitted([163, 154, 159, 172], guard_uv));

        // Nominal boot rail (718_750 uV) retains the boot-ceiling fallback in clock_targets
        // while still failing active-P0 workstation authorization.
        assert_eq!(
            quadro.clock_targets(172, Some(V100_BOOT_RAIL_UV)),
            Some([163, 154, 159, 172])
        );
        assert!(!active_p0_permitted(
            [163, 154, 159, 172],
            V100_BOOT_RAIL_UV
        ));

        // Default workstation P0 step (180): 993_750 rejected, 1_000_000 admitted.
        assert!(!active_p0_permitted([171, 162, 167, 180], 993_750));
        assert!(active_p0_permitted([171, 162, 167, 180], 1_000_000));

        // P8 low-power idle (300 MHz GPC + proportional fabric) permits 650 mV, while high
        // fabric clocks still fail clock_targets even when GPC is already at P8.
        assert_eq!(
            quadro.clock_targets(DEFAULT_IDLE_P8_GPC_NDIV, Some(pmu_volt::IDLE_VOLT_UV)),
            Some([38, 36, 37, DEFAULT_IDLE_P8_GPC_NDIV])
        );
        assert!(active_p0_permitted(
            [38, 36, 37, DEFAULT_IDLE_P8_GPC_NDIV],
            pmu_volt::IDLE_VOLT_UV
        ));
        assert!(!active_p0_permitted(
            [171, 162, 167, DEFAULT_IDLE_P8_GPC_NDIV],
            pmu_volt::IDLE_VOLT_UV
        ));

        // Teardown boot floor (555 MHz GPC + proportional fabric) permits Quadro 0x3d boot rail.
        assert_eq!(
            quadro.clock_targets(MIN_SAFE_GPC_NDIV, Some(681_250)),
            Some([70, 66, 68, MIN_SAFE_GPC_NDIV])
        );
        assert!(active_p0_permitted(
            [70, 66, 68, MIN_SAFE_GPC_NDIV],
            681_250
        ));
    }

    #[test]
    fn board_clock_targets_compose_with_unconfirmed_pmu_fallback_and_resumption() {
        let std_prog4 = BoardClockCal {
            profile: pmu_volt::VfCurveProfile::Standard,
            ratios: [95, 90, 93],
        };
        let quadro = QUADRO_PROG4;

        // #1994 unconfirmed-PMU fallback grid: 650_000 (P8), 725_000 (nominal minus 25 mV step
        // drops below 718_750), and 743_750 (V100_BOOT_RAIL_UV + 25 mV step).
        for (cal, at_74, at_106, at_172, at_p8) in [
            (
                BoardClockCal::STANDARD,
                [74, 74, 74, 74],
                [106, 106, 106, 106],
                [172, 172, 172, 172],
                [40, 40, 40, 40],
            ),
            (
                std_prog4,
                [70, 66, 68, 74],
                [100, 95, 98, 106],
                [163, 154, 159, 172],
                [38, 36, 37, 40],
            ),
            (
                quadro,
                [70, 66, 68, 74],
                [100, 95, 98, 106],
                [163, 154, 159, 172],
                [38, 36, 37, 40],
            ),
        ] {
            for (rail_uv, quiet_expected, halt_expected, resumed_expected) in [
                (650_000u32, at_74, at_74, at_106),
                (725_000u32, at_74, at_172, at_172),
                (743_750u32, at_172, at_172, at_172),
            ] {
                let (pwm0, pwm1) = pwm_for(rail_uv);

                // Quiet PMU (unanswered, 25 mV margin): compose gpc_cap + fallback_fabric_cap.
                let quiet_margin = unconfirmed_rail_margin_uv(false, false).unwrap();
                let quiet_gpc =
                    pwm_fallback_gpc_cap(pwm0, pwm1, BOOT_VOLT_MAX_GPC_NDIV, quiet_margin).unwrap();
                let quiet_fcap = fallback_fabric_cap(quiet_gpc);
                let quiet_targets = cal
                    .clock_targets_capped(190u16.min(quiet_gpc), Some(rail_uv), quiet_fcap)
                    .unwrap();
                assert_eq!(quiet_targets, quiet_expected);

                // Safe-down from higher active clocks ([106; 4] or [172; 4]) preserves fabric_cap
                // and final limits on every domain.
                for orig in [[106u16; 4], [172u16; 4]] {
                    let pre = cal
                        .clock_targets_capped(quiet_gpc.min(orig[3]), Some(rail_uv), quiet_fcap)
                        .unwrap();
                    let safe_down = [
                        orig[0].min(pre[0]),
                        orig[1].min(pre[1]),
                        orig[2].min(pre[2]),
                        orig[3].min(pre[3]),
                    ];
                    for i in 0..3 {
                        assert!(safe_down[i] <= quiet_fcap);
                        assert!(safe_down[i] <= quiet_targets[i]);
                    }
                    assert!(safe_down[3] <= quiet_targets[3]);
                }

                // Halted PMU (0 mV margin): full live PWM cap applies.
                let halt_margin = unconfirmed_rail_margin_uv(false, true).unwrap();
                let halt_gpc =
                    pwm_fallback_gpc_cap(pwm0, pwm1, BOOT_VOLT_MAX_GPC_NDIV, halt_margin).unwrap();
                let halt_fcap = fallback_fabric_cap(halt_gpc);
                assert_eq!(
                    cal.clock_targets_capped(190u16.min(halt_gpc), Some(rail_uv), halt_fcap),
                    Some(halt_expected)
                );

                // PMU resumption (volt confirmed, no fallback cap): uncapped wrapper matches
                // u16::MAX and fabric clocks rise cleanly above MIN_SAFE_GPC_NDIV.
                assert_eq!(unconfirmed_rail_margin_uv(true, false), None);
                let resumed = cal.clock_targets(190, Some(rail_uv)).unwrap();
                assert_eq!(
                    Some(resumed),
                    cal.clock_targets_capped(190, Some(rail_uv), u16::MAX)
                );
                assert_eq!(resumed, resumed_expected);
                assert!(resumed[..3].iter().all(|&ndiv| ndiv > MIN_SAFE_GPC_NDIV));
            }

            // P8 idle under the 650 mV rail and fabric_cap = 74 keeps proportional P8 fabric clocks.
            assert_eq!(
                cal.clock_targets_capped(
                    DEFAULT_IDLE_P8_GPC_NDIV,
                    Some(pmu_volt::IDLE_VOLT_UV),
                    MIN_SAFE_GPC_NDIV,
                ),
                Some(at_p8)
            );
        }

        // Explicit fabric_cap tighter than proportional targets caps only XBAR/NVD/SYS.
        assert_eq!(
            quadro.clock_targets_capped(180, Some(1_000_000), 160),
            Some([160, 160, 160, 180])
        );
        // Even with un-capped requested=172 at 725_000 uV, fabric_cap=74 still caps XBAR/NVD/SYS.
        assert_eq!(
            BoardClockCal::STANDARD.clock_targets_capped(172, Some(725_000), MIN_SAFE_GPC_NDIV),
            Some([74, 74, 74, 172])
        );
    }

    #[test]
    fn p0_gpc_request_is_capped_at_boot_voltage_and_reported() {
        // Issue #367: `v100_p0_gpc_ndiv=204` with the LOGIC rail at boot voltage is
        // applied as 172 (1290 MHz); the caller must be told so it can log it.
        assert_eq!(ndiv_to_khz(BOOT_VOLT_MAX_GPC_NDIV), 1_290_000);
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(204, false), (172, true));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(190, false), (172, true));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(173, false), (172, true));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(511, false), (172, true));
        // At or below the cap, and 0 (leave the boot clock), pass through unreported.
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(172, false), (172, false));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(160, false), (160, false));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(0, false), (0, false));
        // A raised rail lifts the cap.
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(204, true), (204, false));
        assert_eq!(clamp_p0_gpc_ndiv_for_volt(190, true), (190, false));
    }

    fn never_write(_: u16) -> bool {
        panic!("no clock write expected");
    }

    #[test]
    fn p0_gpc_initial_capped_boost_is_reported_once_and_ticks_do_not_repeat_it() {
        let mut notice = P0GpcClampNotice::new();
        // Bring-up: nothing applied yet, request 204 at boot voltage, boost succeeds.
        let mut wrote = 0u16;
        let step = notice.retune(204, false, 0, false, |ndiv| {
            wrote = ndiv;
            true
        });
        assert_eq!(wrote, 172);
        assert_eq!(
            step,
            P0GpcRetune {
                target: 172,
                applied: 172,
                retuned: true,
                report_clamp: true
            }
        );
        // Governor ticks re-reading the same request: no write, no second report.
        for _ in 0..3 {
            let step = notice.retune(204, false, 172, true, never_write);
            assert_eq!(
                step,
                P0GpcRetune {
                    target: 172,
                    applied: 172,
                    retuned: false,
                    report_clamp: false
                }
            );
        }
        // A different capped request maps to the clock already applied: no write, one
        // report for the new request, then quiet again.
        assert!(
            notice
                .retune(190, false, 172, true, never_write)
                .report_clamp
        );
        assert!(
            !notice
                .retune(190, false, 172, true, never_write)
                .report_clamp
        );
        // An honoured request is not reported and clears the memory.
        let step = notice.retune(160, false, 172, true, |ndiv| ndiv == 160);
        assert_eq!(
            (step.applied, step.retuned, step.report_clamp),
            (160, true, false)
        );
        let step = notice.retune(190, false, 160, true, |ndiv| ndiv == 172);
        assert_eq!(
            (step.applied, step.retuned, step.report_clamp),
            (172, true, true)
        );
    }

    #[test]
    fn p0_gpc_failed_retune_is_not_reported_as_applied() {
        let mut notice = P0GpcClampNotice::new();
        // Boost active at an honoured 160 (1200 MHz).
        let step = notice.retune(160, false, 0, false, |_| true);
        assert_eq!((step.applied, step.report_clamp), (160, false));
        // sysfs write of 204: capped to 172, but the clock write fails
        // (`P0BoostStatus::NafllNotReady`). 160 stays applied; nothing may claim 172.
        let step = notice.retune(204, false, 160, true, |_| false);
        assert_eq!(
            step,
            P0GpcRetune {
                target: 172,
                applied: 160,
                retuned: false,
                report_clamp: false
            }
        );
        // The next tick retries; once the write succeeds the cap is reported, once.
        let step = notice.retune(204, false, 160, true, |_| true);
        assert_eq!(
            (step.applied, step.retuned, step.report_clamp),
            (172, true, true)
        );
        assert!(
            !notice
                .retune(204, false, 172, true, never_write)
                .report_clamp
        );
    }

    #[test]
    fn p0_gpc_skipped_retune_notice_names_the_live_clock() {
        let mut notice = P0GpcClampNotice::new();
        // Request 190 at boot voltage: boosted to the cap and reported.
        let step = notice.retune(190, false, 0, false, |ndiv| ndiv == 172);
        assert!(step.report_clamp);
        // A successful write names what was written, whatever the stale live value is.
        assert_eq!(step.notice_ndiv(None), 172);
        assert_eq!(step.notice_ndiv(Some(74)), 172);
        // A hot thermal tick lowers the hardware clock to HOT_GPC_NDIV (160); only the
        // live state changes, the retune baseline stays 172. The request then becomes 204.
        let step = notice.retune(204, false, 172, true, never_write);
        // The write decision still uses the retune target: no write back up to the cap.
        assert_eq!(
            step,
            P0GpcRetune {
                target: 172,
                applied: 172,
                retuned: false,
                report_clamp: true
            }
        );
        // The notice must name the clock that is in effect, 160, not the baseline 172.
        assert_eq!(step.notice_ndiv(Some(HOT_GPC_NDIV)), 160);
        // With the live clock at the cap, or no live state, it names the baseline.
        assert_eq!(step.notice_ndiv(Some(172)), 172);
        assert_eq!(step.notice_ndiv(None), 172);
    }

    #[test]
    fn p0_gpc_skipped_retune_notice_names_the_idle_clock() {
        use crate::gpu::pmu_pmgr::{IdlePstateGovernor, IdlePstateMode};
        // Same sequence as the governor tick in kernel/pmu_bringup.rs: retune, then the
        // idle governor writing through boost_gv100_p0 and updating the live state.
        let mut gpu = MockGv100::new(BOOT0_GV100);
        let mut notice = P0GpcClampNotice::new();
        let mut p0_restore = None;
        let step = notice.retune(190, false, 0, false, |ndiv| {
            match boost_gv100_p0(&mut gpu, ndiv, |_| {}) {
                P0BoostStatus::Boosted { saved, .. } => {
                    p0_restore = Some(saved);
                    true
                }
                _ => false,
            }
        });
        assert!(step.report_clamp);
        let applied_gpc_ndiv = step.applied;
        assert_eq!(applied_gpc_ndiv, 172);
        let mut idle_gov = IdlePstateGovernor::new();
        let mut idle_tick =
            |gpu: &mut MockGv100, st: &mut Option<SavedP0State>, util: u32, idle_ndiv: u16| {
                idle_gov.tick_tracking_live_ndiv(
                    true,
                    1,
                    util,
                    false,
                    idle_ndiv,
                    applied_gpc_ndiv,
                    st.as_mut().map(|st| &mut st.cur_gpc_ndiv),
                    |_, ndiv| {
                        matches!(
                            boost_gv100_p0(gpu, ndiv, |_| {}),
                            P0BoostStatus::Boosted { .. }
                        )
                    },
                )
            };
        let live_gpc =
            |gpu: &mut MockGv100| (rd(gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff;
        // One idle second: the governor enters LowPower and writes the idle floor.
        assert_eq!(
            idle_tick(&mut gpu, &mut p0_restore, 0, MIN_SAFE_GPC_NDIV),
            Some(IdlePstateMode::LowPower)
        );
        assert_eq!(live_gpc(&mut gpu), u32::from(MIN_SAFE_GPC_NDIV));
        // Request 190 -> 204 while idle: the retune write is skipped (baseline 172), and
        // the notice names the idle clock in effect, not the baseline.
        let step = notice.retune(204, false, applied_gpc_ndiv, true, never_write);
        assert!(step.report_clamp && !step.retuned && step.applied == 172);
        let live = p0_restore.as_ref().map(|st| st.cur_gpc_ndiv);
        assert_eq!(step.notice_ndiv(live), MIN_SAFE_GPC_NDIV);
        // The idle clock changes while already idle: the next notice names the new one.
        assert_eq!(idle_tick(&mut gpu, &mut p0_restore, 0, 80), None);
        assert_eq!(live_gpc(&mut gpu), 80);
        let step = notice.retune(190, false, applied_gpc_ndiv, true, never_write);
        let live = p0_restore.as_ref().map(|st| st.cur_gpc_ndiv);
        assert_eq!(step.notice_ndiv(live), 80);
        // Waking restores the active clock, and the notice follows it.
        assert_eq!(
            idle_tick(&mut gpu, &mut p0_restore, 50, 80),
            Some(IdlePstateMode::Active)
        );
        assert_eq!(live_gpc(&mut gpu), 172);
        let step = notice.retune(204, false, applied_gpc_ndiv, true, never_write);
        let live = p0_restore.as_ref().map(|st| st.cur_gpc_ndiv);
        assert_eq!(step.notice_ndiv(live), 172);
    }

    #[test]
    fn p0_gpc_clamp_is_not_reported_where_no_boost_took_effect() {
        // Bring-up boost failed (not a GV100, or NAFLL not ready).
        let mut notice = P0GpcClampNotice::new();
        let step = notice.retune(204, false, 0, false, |_| false);
        assert_eq!(
            (step.target, step.applied, step.report_clamp),
            (172, 0, false)
        );
        // The tick keeps the pre-existing bookkeeping (`applied` = bring-up target) with
        // no active boost: no write and no report.
        assert!(
            !notice
                .retune(204, false, 172, false, never_write)
                .report_clamp
        );
        // Request 0 (leave the boot clock) never writes and never reports.
        let mut off = P0GpcClampNotice::new();
        let step = off.retune(0, false, 0, false, never_write);
        assert_eq!(
            (step.target, step.retuned, step.report_clamp),
            (0, false, false)
        );
        // With the rail raised nothing is capped.
        let mut raised = P0GpcClampNotice::new();
        let step = raised.retune(204, true, 0, false, |ndiv| ndiv == 204);
        assert_eq!(
            (step.applied, step.retuned, step.report_clamp),
            (204, true, false)
        );
    }

    #[test]
    fn gv100_p0_boost_thermal_guard_and_restore() {
        let mut gpu = MockGv100::new(BOOT0_GV100);
        let st = boost_gv100_p0(&mut gpu, DEFAULT_P0_GPC_NDIV, |_| {});
        let mut saved = match st {
            P0BoostStatus::Boosted {
                saved,
                gpc_from_khz,
                gpc_to_khz,
                xbar_to_khz,
            } => {
                assert_eq!(gpc_from_khz, 555_000);
                assert_eq!(gpc_to_khz, 1_425_000);
                assert_eq!(xbar_to_khz, 1_380_000);
                saved
            }
            other => panic!("unexpected: {:?}", other),
        };
        assert_eq!(rd(&mut gpu, VID0_PWM_0), P0_VID_PERIOD);
        assert_eq!(rd(&mut gpu, VID0_PWM_1), vid_duty_for_ndiv(190));
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            190
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_XBAR + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            184
        );

        // Cool (40 C): no change
        assert_eq!(thermal_tick_gv100_p0(&mut gpu, &mut saved, |_| {}), None);
        // Warm (76 C): step down to 1350 MHz
        gpu.regs.insert(THERM_TEMP_C, 76);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu, &mut saved, |_| {}),
            Some((76, 1_350_000))
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            180
        );
        // Hot (82 C): step down to 1200 MHz
        gpu.regs.insert(THERM_TEMP_C, 82);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu, &mut saved, |_| {}),
            Some((82, 1_200_000))
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            160
        );
        // Cooldown (68 C): recover back to 1425 MHz
        gpu.regs.insert(THERM_TEMP_C, 68);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu, &mut saved, |_| {}),
            Some((68, 1_425_000))
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            190
        );

        assert_eq!(
            restore_gv100_p0(&mut gpu, saved, |_| {}),
            P0RestoreOutcome::Restored
        );
        assert_eq!(rd(&mut gpu, VID0_PWM_0), 0x0000_0360);
        assert_eq!(rd(&mut gpu, VID0_PWM_1), 0x0000_0000);
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            74
        );
    }

    #[test]
    fn non_gv100_and_disabled_are_untouched() {
        let mut other = MockGv100::new(0x1620_00a1);
        assert_eq!(
            boost_gv100_p0(&mut other, DEFAULT_P0_GPC_NDIV, |_| {}),
            P0BoostStatus::NotGv100(0x1620_00a1)
        );
        let mut gv = MockGv100::new(BOOT0_GV100);
        assert_eq!(boost_gv100_p0(&mut gv, 0, |_| {}), P0BoostStatus::Disabled);
        assert_eq!(
            boost_gv100_p0(&mut gv, 250, |_| {}),
            P0BoostStatus::InvalidTarget(250)
        );
    }

    #[test]
    fn bus_error_aborts_vid_pwm_and_boost_without_hanging_or_overclocking() {
        let mut gpu = MockGv100::new(BOOT0_GV100);
        gpu.regs.insert(VID0_PWM_0, u32::MAX);
        assert_eq!(
            boost_gv100_p0(&mut gpu, DEFAULT_P0_GPC_NDIV, |_| {}),
            P0BoostStatus::NafllNotReady(VID0_PWM_0)
        );
        // GPC NAFLL must stay at boot NDIV (74) when voltage rail read failed.
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            74
        );

        // If VID0_PWM_1 returns bus error during thermal recovery, do not raise GPC clock.
        let mut gpu2 = MockGv100::new(BOOT0_GV100);
        let P0BoostStatus::Boosted { mut saved, .. } =
            boost_gv100_p0(&mut gpu2, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        gpu2.regs.insert(THERM_TEMP_C, 82);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu2, &mut saved, |_| {}),
            Some((82, 1_200_000))
        );
        gpu2.regs.insert(THERM_TEMP_C, 65);
        gpu2.regs.insert(VID0_PWM_1, u32::MAX);
        let mut delays = 0u32;
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu2, &mut saved, |us| delays += us),
            None
        );
        assert_eq!(delays, 0);
        assert_eq!(saved.cur_gpc_ndiv, HOT_GPC_NDIV);
        assert_eq!(
            (rd(&mut gpu2, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            u32::from(HOT_GPC_NDIV)
        );

        // If NAFLL_GPC write fails on bus error during thermal downclock, do NOT lower VID voltage!
        let mut gpu3 = MockGv100::new(BOOT0_GV100);
        let P0BoostStatus::Boosted { mut saved, .. } =
            boost_gv100_p0(&mut gpu3, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        let duty_before = saved.cur_vid_duty;
        let pwm1_before = rd(&mut gpu3, VID0_PWM_1);
        gpu3.regs.insert(THERM_TEMP_C, 82);
        gpu3.regs
            .insert(NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ, 0xbad0_0001);
        assert_eq!(thermal_tick_gv100_p0(&mut gpu3, &mut saved, |_| {}), None);
        assert_eq!(saved.tier, ThermalTier::Full);
        assert_eq!(saved.cur_gpc_ndiv, DEFAULT_P0_GPC_NDIV);
        assert_eq!(saved.cur_vid_duty, duty_before);
        assert_eq!(rd(&mut gpu3, VID0_PWM_1), pwm1_before);

        // Partial Hot->Full upclock progress (e.g. 160 -> 176 before failure) must still
        // be ramped back down to HOT_GPC_NDIV on a subsequent Hot tick.
        let mut gpu4 = MockGv100::new(BOOT0_GV100);
        let P0BoostStatus::Boosted { mut saved, .. } =
            boost_gv100_p0(&mut gpu4, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        saved.tier = ThermalTier::Hot;
        saved.cur_gpc_ndiv = HOT_GPC_NDIV + 16;
        gpu4.regs.insert(
            NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ,
            (u32::from(saved.cur_gpc_ndiv) << 4) | NAFLL_SW_OVERRIDE_NDIV,
        );
        gpu4.regs.insert(THERM_TEMP_C, 82);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu4, &mut saved, |_| {}),
            Some((82, ndiv_to_khz(HOT_GPC_NDIV)))
        );
        assert_eq!(saved.cur_gpc_ndiv, HOT_GPC_NDIV);

        // Post-write ambiguous PWM failure during downclock must mark cur_vid_duty unknown
        // so the subsequent upclock reprograms and settles voltage before raising GPC.
        struct PollErrorAfterWrite {
            inner: MockGv100,
            arm_poll_fail: bool,
            saw_write: bool,
            pwm_writes: u32,
        }
        impl RegisterIo for PollErrorAfterWrite {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == VID0_PWM_1 && self.arm_poll_fail && self.saw_write {
                    self.arm_poll_fail = false;
                    self.saw_write = false;
                    return Ok(u32::MAX);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == VID0_PWM_1 {
                    self.pwm_writes += 1;
                    if self.arm_poll_fail {
                        self.saw_write = true;
                    }
                }
                self.inner.write32(offset, value)
            }
        }
        let mut gpu6 = PollErrorAfterWrite {
            inner: MockGv100::new(BOOT0_GV100),
            arm_poll_fail: false,
            saw_write: false,
            pwm_writes: 0,
        };
        let P0BoostStatus::Boosted { mut saved, .. } =
            boost_gv100_p0(&mut gpu6, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        gpu6.arm_poll_fail = true;
        gpu6.inner.regs.insert(THERM_TEMP_C, 82);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu6, &mut saved, |_| {}),
            Some((82, ndiv_to_khz(HOT_GPC_NDIV)))
        );
        assert_eq!(saved.cur_vid_duty, VID_DUTY_UNKNOWN);
        let writes_after_downclock = gpu6.pwm_writes;
        // Another tick at the SAME hot temperature must retry and reconcile VID PWM.
        assert_eq!(thermal_tick_gv100_p0(&mut gpu6, &mut saved, |_| {}), None);
        assert_eq!(gpu6.pwm_writes, writes_after_downclock + 1);
        assert_eq!(saved.cur_vid_duty, vid_duty_for_ndiv(HOT_GPC_NDIV));
        // Once reconciled, a further tick at the same temperature is a true no-op.
        assert_eq!(thermal_tick_gv100_p0(&mut gpu6, &mut saved, |_| {}), None);
        assert_eq!(gpu6.pwm_writes, writes_after_downclock + 1);
        // Cooldown must reprogram VID0_PWM_1 before upclocking back to Full.
        gpu6.inner.regs.insert(THERM_TEMP_C, 65);
        assert_eq!(
            thermal_tick_gv100_p0(&mut gpu6, &mut saved, |_| {}),
            Some((65, ndiv_to_khz(DEFAULT_P0_GPC_NDIV)))
        );
        assert_eq!(gpu6.pwm_writes, writes_after_downclock + 2);
        assert_eq!(saved.cur_vid_duty, vid_duty_for_ndiv(DEFAULT_P0_GPC_NDIV));

        // Persistent bus error on one NAFLL must still restore the other NAFLL domains
        // and LDIVs, while keeping VID voltage raised for safety.
        let mut gpu7 = MockGv100::new(BOOT0_GV100);
        let P0BoostStatus::Boosted { saved: saved7, .. } =
            boost_gv100_p0(&mut gpu7, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        let pwm1_boosted = rd(&mut gpu7, VID0_PWM_1);
        gpu7.regs
            .insert(NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ, 0xbad0_0001);
        assert_eq!(
            restore_gv100_p0(&mut gpu7, saved7, |_| {}),
            P0RestoreOutcome::Incomplete
        );
        assert_eq!(rd(&mut gpu7, VID0_PWM_1), pwm1_boosted);
        assert_eq!(
            (rd(&mut gpu7, NAFLL_XBAR + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            74
        );
        assert_eq!(rd(&mut gpu7, LDIV_0), 0x8710_0001);
        assert_eq!(rd(&mut gpu7, LDIV_1), 0x8710_0001);

        // Transient bus error on the initial NAFLL read must recover during the ramp
        // and complete clock, LDIV, and VID PWM restoration.
        struct TransientNafllRead {
            inner: MockGv100,
            fail_once: bool,
        }
        impl RegisterIo for TransientNafllRead {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ && self.fail_once {
                    self.fail_once = false;
                    return Ok(0xbad0_0001);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        let mut gpu8 = TransientNafllRead {
            inner: MockGv100::new(BOOT0_GV100),
            fail_once: false,
        };
        let P0BoostStatus::Boosted { saved: saved8, .. } =
            boost_gv100_p0(&mut gpu8, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        gpu8.fail_once = true;
        assert_eq!(
            restore_gv100_p0(&mut gpu8, saved8, |_| {}),
            P0RestoreOutcome::Restored
        );
        assert_eq!(
            (rd(&mut gpu8, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            74
        );
        assert_eq!(rd(&mut gpu8, LDIV_0), 0x8710_0001);
        assert_eq!(rd(&mut gpu8, VID0_PWM_0), 0x0000_0360);
        assert_eq!(rd(&mut gpu8, VID0_PWM_1), 0x0000_0000);

        // If idle governor already lowered hardware GPC to 74 while saved.cur_gpc_ndiv is still 190,
        // a single transient GPC read error during teardown must re-read 74 and NEVER raise GPC!
        struct IdleGovTransientRead {
            inner: MockGv100,
            fail_once: bool,
            max_gpc_written: u16,
        }
        impl RegisterIo for IdleGovTransientRead {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ && self.fail_once {
                    self.fail_once = false;
                    return Ok(0xbad0_0001);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ {
                    let ndiv = ((value >> 4) & 0x1ff) as u16;
                    if ndiv > self.max_gpc_written {
                        self.max_gpc_written = ndiv;
                    }
                }
                self.inner.write32(offset, value)
            }
        }
        let mut gpu9 = IdleGovTransientRead {
            inner: MockGv100::new(BOOT0_GV100),
            fail_once: false,
            max_gpc_written: 0,
        };
        let P0BoostStatus::Boosted { saved: saved9, .. } =
            boost_gv100_p0(&mut gpu9, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        // Simulate idle governor having lowered live GPC to boot NDIV 74 at low duty 62.
        gpu9.inner.regs.insert(
            NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ,
            (74u32 << 4) | NAFLL_SW_OVERRIDE_NDIV,
        );
        gpu9.inner.regs.insert(VID0_PWM_1, 62);
        gpu9.max_gpc_written = 0;
        gpu9.fail_once = true;
        assert_eq!(
            restore_gv100_p0(&mut gpu9, saved9, |_| {}),
            P0RestoreOutcome::Restored
        );
        assert!(gpu9.max_gpc_written <= 74);
        assert_eq!(
            (rd(&mut gpu9, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            74
        );
        assert_eq!(rd(&mut gpu9, VID0_PWM_0), 0x0000_0360);
        assert_eq!(rd(&mut gpu9, VID0_PWM_1), 0x0000_0000);
    }

    #[test]
    fn quadro_gv100_lower_priv_locked_boot_voltage_caps_all_four_naflls() {
        // Tesla V100 reference boot rail (`0x43 / 0xa0` = 718.75 mV): no lower-rail derating.
        assert_eq!(vid_pwm_to_rail_uv(0xa0, 0x43), Some(V100_BOOT_RAIL_UV));
        assert_eq!(boot_volt_lower_rail_cap(0xa0, 0x43), None);
        assert_eq!(boot_volt_max_gpc_ndiv_for_pwm(0xa0, 0x43), 172);
        // Invalid/uninitialized PWM readings preserve the default cap rather than underflowing.
        assert_eq!(vid_pwm_to_rail_uv(0x360, 0), None);
        assert_eq!(vid_pwm_to_rail_uv(u32::MAX, 0x43), None);
        assert_eq!(boot_volt_lower_rail_cap(0x360, 0), None);

        // Observed Quadro GV100 32GB (10de:1dba) per-die VBIOS boot rails (`0x3b..0x3f / 0xa0`):
        assert_eq!(boot_volt_lower_rail_cap(0xa0, 0x3f), Some(148)); // 693.75 mV -> 1110.0 MHz
        assert_eq!(boot_volt_lower_rail_cap(0xa0, 0x3e), Some(142)); // 687.50 mV -> 1065.0 MHz
        assert_eq!(boot_volt_lower_rail_cap(0xa0, 0x3d), Some(136)); // 681.25 mV -> 1020.0 MHz
        assert_eq!(boot_volt_lower_rail_cap(0xa0, 0x3b), Some(124)); // 668.75 mV -> 930.0 MHz
                                                                     // Very low rail floors cleanly at VBIOS boot NDIV (74 = 555.0 MHz).
        assert_eq!(
            boot_volt_lower_rail_cap(0xa0, 0x2d),
            Some(MIN_SAFE_GPC_NDIV)
        );

        // Hardware mock where `VID0_PWM_0/1` are Level-3 PRIV-locked (writes silently dropped),
        // matching live GV100 silicon.
        struct PrivLockedVidGv100 {
            inner: MockGv100,
        }
        impl RegisterIo for PrivLockedVidGv100 {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == VID0_PWM_0 || offset == VID0_PWM_1 {
                    return Ok(());
                }
                self.inner.write32(offset, value)
            }
        }

        // 1) Quadro GV100 lowest observed bin (`0x3b` = 59, 668.75 mV): all 4 NAFLL domains
        //    (`XBAR`, `NVD`, `SYS`, `GPC`) must clamp to 124 (930.0 MHz), never 184/180/188/172!
        let mut q = PrivLockedVidGv100 {
            inner: MockGv100::new(BOOT0_GV100),
        };
        q.inner.regs.insert(VID0_PWM_0, 0x0000_00a0);
        q.inner.regs.insert(VID0_PWM_1, 0x0000_003b);
        let cap = boot_volt_max_gpc_ndiv_for_pwm(0xa0, 0x3b);
        assert_eq!(cap, 124);
        let mut notice = P0GpcClampNotice::new();
        let mut boosted_saved = None;
        let step = notice.retune_with_cap(DEFAULT_P0_GPC_NDIV, false, cap, 0, false, |ndiv| {
            assert_eq!(ndiv, 124);
            match boost_gv100_p0(&mut q, ndiv, |_| {}) {
                P0BoostStatus::Boosted {
                    saved,
                    gpc_to_khz,
                    xbar_to_khz,
                    ..
                } => {
                    assert_eq!(gpc_to_khz, ndiv_to_khz(124));
                    assert_eq!(xbar_to_khz, ndiv_to_khz(124));
                    let eff_ndiv = saved.cur_gpc_ndiv;
                    boosted_saved = Some(saved);
                    Some(eff_ndiv)
                }
                other => panic!("unexpected: {:?}", other),
            }
        });
        assert_eq!(
            (step.target, step.applied, step.report_clamp),
            (124, 124, true)
        );
        for &base in &NAFLLS {
            assert_eq!(
                (rd(&mut q, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                124,
                "NAFLL {base:#x} must be capped to 124 at duty=0x3b"
            );
        }
        assert_eq!(rd(&mut q, LDIV_0), P0_LDIV_VAL);
        assert_eq!(rd(&mut q, LDIV_1), P0_LDIV_VAL);

        // Even if a caller directly asks `boost_gv100_p0` for 172 (e.g. bypassing retune),
        // hardware readback defense-in-depth still clamps all four domains to 124.
        let P0BoostStatus::Boosted {
            saved: mut saved_q,
            gpc_to_khz,
            xbar_to_khz,
            ..
        } = boost_gv100_p0(&mut q, BOOT_VOLT_MAX_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        assert_eq!(gpc_to_khz, ndiv_to_khz(124));
        assert_eq!(xbar_to_khz, ndiv_to_khz(124));
        assert_eq!(saved_q.max_gpc_ndiv, 124);
        assert_eq!(saved_q.cur_gpc_ndiv, 124);
        // Thermal guard never pushes GPC above the capped max_gpc_ndiv.
        q.inner.regs.insert(THERM_TEMP_C, 40);
        assert_eq!(thermal_tick_gv100_p0(&mut q, &mut saved_q, |_| {}), None);
        assert_eq!(
            (rd(&mut q, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            124
        );
        // Teardown cleanly restores all 4 NAFLLs to 74 and LDIVs to 0x8710_0001.
        assert_eq!(
            restore_gv100_p0(&mut q, boosted_saved.unwrap(), |_| {}),
            P0RestoreOutcome::Restored
        );
        for &base in &NAFLLS {
            assert_eq!((rd(&mut q, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff, 74);
        }
        assert_eq!(rd(&mut q, LDIV_0), 0x8710_0001);
        assert_eq!(rd(&mut q, LDIV_1), 0x8710_0001);

        // 2) Tesla V100 (`0x43` = 67, 718.75 mV) remains bit-identical:
        //    XBAR=184, NVD=180, SYS=188, GPC=172.
        let mut v = PrivLockedVidGv100 {
            inner: MockGv100::new(BOOT0_GV100),
        };
        v.inner.regs.insert(VID0_PWM_0, 0x0000_00a0);
        v.inner.regs.insert(VID0_PWM_1, 0x0000_0043);
        let P0BoostStatus::Boosted {
            gpc_to_khz,
            xbar_to_khz,
            ..
        } = boost_gv100_p0(&mut v, BOOT_VOLT_MAX_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        assert_eq!(gpc_to_khz, ndiv_to_khz(172));
        assert_eq!(xbar_to_khz, ndiv_to_khz(184));
        assert_eq!(
            (rd(&mut v, NAFLL_XBAR + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            184
        );
        assert_eq!(
            (rd(&mut v, NAFLL_NVD + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            180
        );
        assert_eq!(
            (rd(&mut v, NAFLL_SYS + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            188
        );
        assert_eq!(
            (rd(&mut v, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            172
        );

        // 3) Extremely low rail (`0x2d` = 45 -> cap 74 = boot clock) leaves LDIVs untouched.
        let mut low = PrivLockedVidGv100 {
            inner: MockGv100::new(BOOT0_GV100),
        };
        low.inner.regs.insert(VID0_PWM_0, 0x0000_00a0);
        low.inner.regs.insert(VID0_PWM_1, 0x0000_002d);
        let P0BoostStatus::Boosted {
            gpc_to_khz,
            xbar_to_khz,
            ..
        } = boost_gv100_p0(&mut low, BOOT_VOLT_MAX_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        assert_eq!(gpc_to_khz, ndiv_to_khz(74));
        assert_eq!(xbar_to_khz, ndiv_to_khz(74));
        assert_eq!(rd(&mut low, LDIV_0), 0x8710_0001);
        assert_eq!(rd(&mut low, LDIV_1), 0x8710_0001);
    }

    #[test]
    fn retune_with_cap_retains_lower_effective_ndiv_from_boost() {
        // Writable VID0_PWM rail starting at Tesla V100 boot voltage (0x43 = 67 -> cap 172).
        let mut gpu = MockGv100::new(BOOT0_GV100);
        let boot_cap =
            boot_volt_max_gpc_ndiv_for_pwm(rd(&mut gpu, VID0_PWM_0), rd(&mut gpu, VID0_PWM_1));
        assert_eq!(boot_cap, 172);

        let mut notice = P0GpcClampNotice::new();
        let mut p0_restore: Option<SavedP0State> = None;

        // Bring-up at 172: duty 0x46 >= 0x43 so boost honours 172.
        let init_step =
            notice.retune_with_cap(172, false, boot_cap, 0, false, |ndiv| match boost_gv100_p0(
                &mut gpu,
                ndiv,
                |_| {},
            ) {
                P0BoostStatus::Boosted { saved, .. } => {
                    let eff = saved.cur_gpc_ndiv;
                    p0_restore = Some(saved);
                    Some(eff)
                }
                _ => None,
            });
        assert_eq!(
            init_step,
            P0GpcRetune {
                target: 172,
                applied: 172,
                retuned: true,
                report_clamp: false,
            }
        );
        let orig_snapshot = p0_restore.unwrap();
        let mut applied_gpc_ndiv = init_step.applied;

        // Live sysfs retune to 160: `vid_duty_for_ndiv(160)` writes duty 62 (< 67), so
        // `boost_gv100_p0`'s post-write readback clamps effective GPC NDIV down to 142.
        let tick_cap =
            boot_volt_max_gpc_ndiv_for_pwm(rd(&mut gpu, VID0_PWM_0), rd(&mut gpu, VID0_PWM_1))
                .min(boot_cap);
        assert_eq!(tick_cap, 172);
        let retune_step = notice.retune_with_cap(
            160,
            false,
            tick_cap,
            applied_gpc_ndiv,
            p0_restore.is_some(),
            |ndiv| {
                assert_eq!(ndiv, 160);
                match boost_gv100_p0(&mut gpu, ndiv, |_| {}) {
                    P0BoostStatus::Boosted { saved, .. } => Some(saved.cur_gpc_ndiv),
                    _ => None,
                }
            },
        );
        assert_eq!(
            retune_step,
            P0GpcRetune {
                target: 160,
                applied: 142,
                retuned: true,
                report_clamp: true,
            }
        );
        assert_eq!(retune_step.notice_ndiv(Some(172)), 142);
        applied_gpc_ndiv = retune_step.applied;
        if let Some(ref mut st) = p0_restore {
            st.max_gpc_ndiv = retune_step.applied;
            st.cur_gpc_ndiv = retune_step.applied;
        }
        // Teardown snapshot fields remain intact while live/max reflect the clamped 142.
        let st = p0_restore.unwrap();
        assert_eq!(st.orig_ndiv, orig_snapshot.orig_ndiv);
        assert_eq!(st.vid_pwm0, orig_snapshot.vid_pwm0);
        assert_eq!(st.vid_pwm1, orig_snapshot.vid_pwm1);
        assert_eq!((st.max_gpc_ndiv, st.cur_gpc_ndiv), (142, 142));
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            142
        );

        // Next tick sees live VID0_PWM duty 62 -> tick_cap 142 == applied 142: no rewrite, no repeat report.
        let next_cap =
            boot_volt_max_gpc_ndiv_for_pwm(rd(&mut gpu, VID0_PWM_0), rd(&mut gpu, VID0_PWM_1))
                .min(boot_cap);
        assert_eq!(next_cap, 142);
        let steady = notice.retune_with_cap(160, false, next_cap, applied_gpc_ndiv, true, |_| {
            panic!("no redundant clock write expected")
        });
        assert_eq!(
            steady,
            P0GpcRetune {
                target: 142,
                applied: 142,
                retuned: false,
                report_clamp: false,
            }
        );

        // A failed retune leaves `applied` unchanged and suppresses clamp reporting.
        let failed = notice.retune_with_cap(150, false, 172, applied_gpc_ndiv, true, |_| None);
        assert_eq!(
            failed,
            P0GpcRetune {
                target: 150,
                applied: 142,
                retuned: false,
                report_clamp: false,
            }
        );
    }

    #[test]
    fn unknown_post_write_vid_pwm_withholds_boost_instead_of_selecting_nominal_clocks() {
        // Explicit 3-way classification keeps unknown/invalid PWM distinct from verified nominal.
        assert_eq!(classify_boot_rail_cap(0xa0, 0x43), RailCap::Nominal);
        assert_eq!(classify_boot_rail_cap(0xa0, 0x50), RailCap::Nominal);
        assert_eq!(classify_boot_rail_cap(0xa0, 0x3b), RailCap::Derated(124));
        assert_eq!(classify_boot_rail_cap(0x360, 0), RailCap::Unknown);
        assert_eq!(classify_boot_rail_cap(0, 0x43), RailCap::Unknown);
        assert_eq!(classify_boot_rail_cap(0xa0, 0x1ff), RailCap::Unknown);
        assert_eq!(classify_boot_rail_cap(u32::MAX, 0x43), RailCap::Unknown);
        assert_eq!(classify_boot_rail_cap(0xa0, 0xbad0_0001), RailCap::Unknown);

        // 1) PRIV-locked boards with non-bus-error invalid duty/period (duty==0, period==0,
        //    or duty > period) must abort with NafllNotReady and leave all 4 NAFLLs & LDIVs
        //    at boot defaults instead of ramping XBAR/NVD/SYS/GPC to nominal P0 clocks.
        struct PrivLockedInvalidVid {
            inner: MockGv100,
        }
        impl RegisterIo for PrivLockedInvalidVid {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == VID0_PWM_0 || offset == VID0_PWM_1 {
                    return Ok(());
                }
                self.inner.write32(offset, value)
            }
        }
        for (pwm0, pwm1) in [(0x360u32, 0u32), (0, 0x43), (0xa0, 0x1ff)] {
            let mut gpu = PrivLockedInvalidVid {
                inner: MockGv100::new(BOOT0_GV100),
            };
            gpu.inner.regs.insert(VID0_PWM_0, pwm0);
            gpu.inner.regs.insert(VID0_PWM_1, pwm1);
            assert_eq!(
                boost_gv100_p0(&mut gpu, BOOT_VOLT_MAX_GPC_NDIV, |_| {}),
                P0BoostStatus::NafllNotReady(VID0_PWM_1),
                "expected invalid PWM ({pwm0:#x}, {pwm1:#x}) to withhold boost"
            );
            for &base in &NAFLLS {
                assert_eq!(
                    (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                    74,
                    "NAFLL {base:#x} must remain at boot NDIV on invalid PWM ({pwm0:#x}, {pwm1:#x})"
                );
            }
            assert_eq!(rd(&mut gpu, LDIV_0), 0x8710_0001);
            assert_eq!(rd(&mut gpu, LDIV_1), 0x8710_0001);
        }

        // 2) Pre-write kernel read observed a low-voltage Quadro rail (0x3b -> cap 124),
        //    but post-settle readback returned a non-bus-error invalid duty/period: must
        //    withhold boost (never ramp XBAR/NVD/SYS to nominal 184/180/188) and roll back
        //    VID0_PWM to the saved boot values.
        struct PostSettleInvalidVid<'a> {
            inner: MockGv100,
            armed: &'a core::cell::Cell<bool>,
            post_reads: u32,
            bad_pwm0: u32,
            bad_pwm1: u32,
        }
        impl RegisterIo for PostSettleInvalidVid<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.armed.get() && self.post_reads < 2 {
                    if offset == VID0_PWM_0 {
                        self.post_reads += 1;
                        return Ok(self.bad_pwm0);
                    }
                    if offset == VID0_PWM_1 {
                        self.post_reads += 1;
                        return Ok(self.bad_pwm1);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        for (bad0, bad1) in [(0x360u32, 0u32), (0, 0x43), (0xa0, 0x1ff)] {
            let armed = core::cell::Cell::new(false);
            let mut gpu = PostSettleInvalidVid {
                inner: MockGv100::new(BOOT0_GV100),
                armed: &armed,
                post_reads: 0,
                bad_pwm0: bad0,
                bad_pwm1: bad1,
            };
            gpu.inner.regs.insert(VID0_PWM_0, 0xa0);
            gpu.inner.regs.insert(VID0_PWM_1, 0x3b);
            let cap =
                boot_volt_max_gpc_ndiv_for_pwm(rd(&mut gpu, VID0_PWM_0), rd(&mut gpu, VID0_PWM_1));
            assert_eq!(cap, 124);
            let st = boost_gv100_p0(&mut gpu, cap, |us| {
                if us == VR_SETTLE_US {
                    armed.set(true);
                }
            });
            assert_eq!(
                st,
                P0BoostStatus::NafllNotReady(VID0_PWM_1),
                "expected post-settle invalid PWM ({bad0:#x}, {bad1:#x}) to withhold boost"
            );
            assert_eq!(gpu.post_reads, 2);
            for &base in &NAFLLS {
                assert_eq!(
                    (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                    74,
                    "NAFLL {base:#x} must stay at boot NDIV on post-settle invalid PWM"
                );
            }
            assert_eq!(rd(&mut gpu, LDIV_0), 0x8710_0001);
            assert_eq!(rd(&mut gpu, LDIV_1), 0x8710_0001);
            // Rollback restored the original pre-write VID0_PWM_0/1 values.
            assert_eq!(rd(&mut gpu, VID0_PWM_0), 0xa0);
            assert_eq!(rd(&mut gpu, VID0_PWM_1), 0x3b);
        }
    }

    #[test]
    fn failed_downclock_with_persistent_vid_read_errors_keeps_clocks_within_rail_cap_and_invalidates_duty(
    ) {
        // Cover three persistent post-settle failure modes:
        // 1) Bus error (`u32::MAX`) across post-settle and rollback reads (rollback PreWriteFailed;
        //    rail stays at lowered duty 62).
        // 2) Non-bus-error invalid duty/period (`0xa0, 0x1ff | VID_PWM_TRIGGER`) with rollback
        //    writes ignored (rollback PostWriteAmbiguous; rail stays at lowered duty 62).
        // 3) Non-bus-error invalid duty/period (`0xa0, 0x1ff`) where rollback write still lands
        //    (`VID0_PWM_1` restored to 71).
        struct PersistentPostSettleFailVid<'a> {
            inner: MockGv100,
            fail_vid_reads: &'a core::cell::Cell<bool>,
            drop_vid_writes: bool,
            bad_pwm0: u32,
            bad_pwm1: u32,
        }
        impl RegisterIo for PersistentPostSettleFailVid<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.fail_vid_reads.get() {
                    if offset == VID0_PWM_0 {
                        return Ok(self.bad_pwm0);
                    }
                    if offset == VID0_PWM_1 {
                        return Ok(self.bad_pwm1);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if self.fail_vid_reads.get()
                    && self.drop_vid_writes
                    && (offset == VID0_PWM_0 || offset == VID0_PWM_1)
                {
                    return Ok(());
                }
                self.inner.write32(offset, value)
            }
        }

        for (bad0, bad1, drop_writes, expected_rail_duty) in [
            (u32::MAX, u32::MAX, false, 62u32),
            (0xa0u32, 0x1ffu32 | VID_PWM_TRIGGER, true, 62u32),
            (0xa0u32, 0x1ffu32, false, vid_duty_for_ndiv(172)),
        ] {
            let fail_vid_reads = core::cell::Cell::new(false);
            let mut gpu = PersistentPostSettleFailVid {
                inner: MockGv100::new(BOOT0_GV100),
                fail_vid_reads: &fail_vid_reads,
                drop_vid_writes: drop_writes,
                bad_pwm0: bad0,
                bad_pwm1: bad1,
            };
            let P0BoostStatus::Boosted { mut saved, .. } =
                boost_gv100_p0(&mut gpu, BOOT_VOLT_MAX_GPC_NDIV, |_| {})
            else {
                panic!("expected initial boost");
            };
            assert_eq!(saved.cur_gpc_ndiv, 172);
            assert_eq!(saved.cur_vid_duty, vid_duty_for_ndiv(172));

            // Request downclock 172 -> 124 (duty 71 -> 62); after VR_SETTLE_US, all VID
            // reads fail. Because clocks were ramped down BEFORE writing duty 62, no domain
            // is ever left above what duty 62 supports (cap 142, GPC 124).
            let st = boost_gv100_p0(&mut gpu, 124, |us| {
                if us == VR_SETTLE_US {
                    fail_vid_reads.set(true);
                }
            });
            assert_eq!(st, P0BoostStatus::NafllNotReady(VID0_PWM_1));
            assert_eq!(
                gpu.inner.regs.get(&VID0_PWM_1).copied(),
                Some(expected_rail_duty)
            );
            assert_eq!(
                (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                124
            );
            for &base in &[NAFLL_XBAR, NAFLL_NVD, NAFLL_SYS] {
                assert!(
                    ((rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff) <= 142,
                    "fabric domain {base:#x} must be capped <= 142 before lowering duty to 62"
                );
            }

            // Caller reconciles retained state: old duty 71 is invalidated so thermal_tick
            // will reprogram VID0_PWM before raising GPC back to 172 once reads recover.
            saved.sync_after_failed_boost(&mut gpu);
            assert_eq!(saved.cur_vid_duty, VID_DUTY_UNKNOWN);
            assert_eq!(saved.cur_gpc_ndiv, 124);

            fail_vid_reads.set(false);
            gpu.inner.regs.insert(THERM_TEMP_C, 40);
            let recovered = thermal_tick_gv100_p0(&mut gpu, &mut saved, |_| {});
            assert_eq!(recovered, Some((40, ndiv_to_khz(172))));
            assert_eq!(saved.cur_gpc_ndiv, 172);
            assert_eq!(saved.cur_vid_duty, vid_duty_for_ndiv(172));
            assert_eq!(rd(&mut gpu, VID0_PWM_1), vid_duty_for_ndiv(172));
        }
    }

    #[test]
    fn rejected_initial_boost_remains_retryable_and_captures_restore_state_on_first_success() {
        // Simulates pmu_bringup's lifecycle when startup boost fails on a transient invalid
        // post-settle VID read and a subsequent tick retries the exact same request (172).
        struct TransientInvalidPostSettle<'a> {
            inner: MockGv100,
            armed: &'a core::cell::Cell<bool>,
            remaining_bad: u32,
        }
        impl RegisterIo for TransientInvalidPostSettle<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.armed.get()
                    && self.remaining_bad > 0
                    && (offset == VID0_PWM_0 || offset == VID0_PWM_1)
                {
                    self.remaining_bad -= 1;
                    return Ok(if offset == VID0_PWM_0 { 0x360 } else { 0 });
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        let armed = core::cell::Cell::new(false);
        let mut gpu = TransientInvalidPostSettle {
            inner: MockGv100::new(BOOT0_GV100),
            armed: &armed,
            remaining_bad: 2,
        };
        let mut notice = P0GpcClampNotice::new();
        let mut p0_restore: Option<SavedP0State> = None;

        // Initial bring-up request 172 fails on invalid post-settle read: baseline stays 0!
        let init_step = notice.retune_with_cap(172, false, 172, 0, false, |ndiv| {
            match boost_gv100_p0(&mut gpu, ndiv, |us| {
                if us == VR_SETTLE_US {
                    armed.set(true);
                }
            }) {
                P0BoostStatus::Boosted { saved, .. } => {
                    let eff = saved.cur_gpc_ndiv;
                    p0_restore = Some(saved);
                    Some(eff)
                }
                _ => None,
            }
        });
        assert!(!init_step.retuned);
        assert_eq!(init_step.applied, 0);
        assert!(p0_restore.is_none());
        let mut applied_gpc_ndiv = init_step.applied;

        // Next tick with the SAME request 172 retries because applied_gpc_ndiv == 0,
        // succeeds, and captures pre-transition SavedP0State for teardown restoration.
        let mut retry_saved = None;
        let retry_step = notice.retune_with_cap(
            172,
            false,
            172,
            applied_gpc_ndiv,
            p0_restore.is_some(),
            |ndiv| match boost_gv100_p0(&mut gpu, ndiv, |_| {}) {
                P0BoostStatus::Boosted { saved, .. } => {
                    let eff = saved.cur_gpc_ndiv;
                    retry_saved = Some(saved);
                    Some(eff)
                }
                _ => None,
            },
        );
        assert!(retry_step.retuned);
        assert_eq!(retry_step.applied, 172);
        applied_gpc_ndiv = retry_step.applied;
        if let Some(ref mut st) = p0_restore {
            st.max_gpc_ndiv = retry_step.applied;
            st.cur_gpc_ndiv = retry_step.applied;
        } else if let Some(saved) = retry_saved {
            p0_restore = Some(saved);
        }
        assert_eq!(applied_gpc_ndiv, 172);
        let captured = p0_restore.expect("first successful runtime boost must capture restore");
        assert_eq!(captured.orig_ndiv, [74; 4]);
        assert_eq!(captured.vid_pwm0, 0x0000_0360);
        assert_eq!(captured.vid_pwm1, 0x0000_0000);

        // Normal teardown restores boot clocks and VID0_PWM cleanly.
        assert_eq!(
            restore_gv100_p0(&mut gpu, captured, |_| {}),
            P0RestoreOutcome::Restored
        );
        for &base in &NAFLLS {
            assert_eq!(
                (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                74
            );
        }
        assert_eq!(rd(&mut gpu, VID0_PWM_0), 0x0000_0360);
        assert_eq!(rd(&mut gpu, VID0_PWM_1), 0x0000_0000);
    }

    #[test]
    fn dirty_retune_restores_all_four_fabric_domains_after_failed_pre_voltage_ramp() {
        // 1) Start boosted at NDIV 172 (XBAR=184, NVD=180, SYS=188, GPC=172, duty=71).
        struct FailAfterSettle<'a> {
            inner: MockGv100,
            fail: &'a core::cell::Cell<bool>,
        }
        impl RegisterIo for FailAfterSettle<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.fail.get() && (offset == VID0_PWM_0 || offset == VID0_PWM_1) {
                    return Ok(u32::MAX);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        let fail = core::cell::Cell::new(false);
        let mut gpu = FailAfterSettle {
            inner: MockGv100::new(BOOT0_GV100),
            fail: &fail,
        };
        let baseline = snapshot_gv100_p0_baseline(&mut gpu).expect("boot baseline");
        let P0BoostStatus::Boosted { saved, .. } =
            boost_gv100_p0(&mut gpu, BOOT_VOLT_MAX_GPC_NDIV, |_| {})
        else {
            panic!("expected initial boost");
        };
        let mut p0_restore = Some(saved.with_baseline(baseline));
        let mut applied_gpc_ndiv = 172u16;
        let mut boost_dirty = false;
        let mut notice = P0GpcClampNotice::new();

        // 2) Live downclock to 124 lowers XBAR/NVD/SYS to 142 and GPC to 124 before writing
        //    duty 62, then fails on post-settle + rollback bus error.
        let mut failed_down = false;
        let step1 = notice.retune_with_cap_dirty(
            124,
            false,
            172,
            applied_gpc_ndiv,
            p0_restore.is_some(),
            boost_dirty,
            |ndiv| match boost_gv100_p0(&mut gpu, ndiv, |us| {
                if us == VR_SETTLE_US {
                    fail.set(true);
                }
            }) {
                P0BoostStatus::Boosted { saved, .. } => Some(saved.cur_gpc_ndiv),
                _ => {
                    failed_down = true;
                    None
                }
            },
        );
        assert!(!step1.retuned);
        assert!(failed_down);
        assert_eq!(applied_gpc_ndiv, 172);
        boost_dirty = true;
        p0_restore
            .as_mut()
            .unwrap()
            .sync_after_failed_boost(&mut gpu);
        assert_eq!(
            (rd(&mut gpu, NAFLL_XBAR + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            142
        );

        // 3) Request returns to 172 (matching `applied_gpc_ndiv`) once VID reads recover.
        //    Because `boost_dirty` is true, `retune_with_cap_dirty` MUST re-issue
        //    `boost_gv100_p0`, restoring XBAR=184, NVD=180, SYS=188, and GPC=172 while
        //    keeping the original boot `orig_ndiv` snapshot intact.
        fail.set(false);
        let mut retry_saved = None;
        let step2 = notice.retune_with_cap_dirty(
            172,
            false,
            172,
            applied_gpc_ndiv,
            p0_restore.is_some(),
            boost_dirty,
            |ndiv| match boost_gv100_p0(&mut gpu, ndiv, |_| {}) {
                P0BoostStatus::Boosted { saved, .. } => {
                    let eff = saved.cur_gpc_ndiv;
                    retry_saved = Some(saved);
                    Some(eff)
                }
                _ => None,
            },
        );
        assert!(step2.retuned);
        assert_eq!(step2.applied, 172);
        applied_gpc_ndiv = step2.applied;
        boost_dirty = false;
        if let Some(ref mut st) = p0_restore {
            st.max_gpc_ndiv = step2.applied;
            st.cur_gpc_ndiv = step2.applied;
            st.cur_vid_duty = retry_saved.unwrap().cur_vid_duty;
        }
        assert_eq!(
            (rd(&mut gpu, NAFLL_XBAR + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            P0_XBAR_NDIV as u32
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_NVD + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            P0_NVD_NDIV as u32
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_SYS + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            P0_SYS_NDIV as u32
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            172
        );
        assert_eq!(p0_restore.unwrap().orig_ndiv, [74; 4]);

        // Once cleared, a steady tick at 172 does not rewrite.
        let steady = notice.retune_with_cap_dirty(
            172,
            false,
            172,
            applied_gpc_ndiv,
            true,
            boost_dirty,
            |_| panic!("no redundant boost expected once dirty flag cleared"),
        );
        assert!(!steady.retuned);
    }

    #[test]
    fn baseline_snapshot_preserved_when_first_attempt_lowers_clocks_and_fails() {
        // Pre-boost hardware starts above boot clocks (e.g. XBAR/NVD/SYS/GPC = 160, duty = 71).
        // First boost attempt requests 124 (duty 62), lowers clocks in Step 0, then fails
        // on post-settle readback. The pre-write baseline must restore the untouched 160/71
        // state on teardown AND be inherited if a later retry succeeds.
        struct FailOncePostSettle<'a> {
            inner: MockGv100,
            fail: &'a core::cell::Cell<bool>,
        }
        impl RegisterIo for FailOncePostSettle<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.fail.get() && (offset == VID0_PWM_0 || offset == VID0_PWM_1) {
                    return Ok(u32::MAX);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        let fail = core::cell::Cell::new(false);
        let mut gpu = FailOncePostSettle {
            inner: MockGv100::new(BOOT0_GV100),
            fail: &fail,
        };
        gpu.inner.regs.insert(VID0_PWM_0, P0_VID_PERIOD);
        gpu.inner.regs.insert(VID0_PWM_1, 71);
        for &base in &NAFLLS {
            gpu.inner.regs.insert(
                base + NAFLL_OFF_SW_FREQ_REQ,
                (160u32 << 4) | NAFLL_SW_OVERRIDE_NDIV,
            );
        }

        let baseline = snapshot_gv100_p0_baseline(&mut gpu).expect("pre-write baseline");
        assert_eq!(baseline.orig_ndiv, [160; 4]);
        assert_eq!(baseline.vid_pwm0, P0_VID_PERIOD);
        assert_eq!(baseline.vid_pwm1, 71);

        // First attempt lowers clocks to [142, 142, 142, 124], writes duty 62, then fails.
        let st = boost_gv100_p0(&mut gpu, 124, |us| {
            if us == VR_SETTLE_US {
                fail.set(true);
            }
        });
        assert_eq!(st, P0BoostStatus::NafllNotReady(VID0_PWM_1));
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            124
        );

        // Teardown directly from `baseline` (when no retry ever succeeded):
        // 1) If VID0_PWM cannot be restored, teardown returns Incomplete and MUST NOT ramp clocks UP.
        assert_eq!(
            restore_gv100_p0(&mut gpu, baseline, |_| {}),
            P0RestoreOutcome::Incomplete
        );
        assert_eq!(
            (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            124
        );
        // 2) Once VID0_PWM recovers, teardown raises VID0_PWM back to 71 BEFORE ramping
        //    any domain UP to 160.
        fail.set(false);
        let mut vid_raised_before_ramp_up = false;
        let mut saw_ramp_up_after_vid = false;
        struct OrderCheck<'a, 'b> {
            inner: &'a mut FailOncePostSettle<'b>,
            vid_raised: &'a mut bool,
            ramp_up_after_vid: &'a mut bool,
        }
        impl RegisterIo for OrderCheck<'_, '_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == VID0_PWM_1 && (value & 0xfff) == 71 {
                    *self.vid_raised = true;
                }
                if NAFLLS.iter().any(|&b| offset == b + NAFLL_OFF_SW_FREQ_REQ) {
                    assert!(
                        *self.vid_raised,
                        "teardown must raise VID0_PWM before ramping clocks UP"
                    );
                    *self.ramp_up_after_vid = true;
                }
                self.inner.write32(offset, value)
            }
        }
        {
            let mut checked = OrderCheck {
                inner: &mut gpu,
                vid_raised: &mut vid_raised_before_ramp_up,
                ramp_up_after_vid: &mut saw_ramp_up_after_vid,
            };
            assert_eq!(
                restore_gv100_p0(&mut checked, baseline, |_| {}),
                P0RestoreOutcome::Restored
            );
        }
        assert!(vid_raised_before_ramp_up && saw_ramp_up_after_vid);
        for &base in &NAFLLS {
            assert_eq!(
                (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                160
            );
        }
        assert_eq!(rd(&mut gpu, VID0_PWM_1), 71);

        // Now repeat a failed attempt and verify a later successful retry inherits `baseline`
        // instead of capturing the already-modified [142, 142, 142, 124]/62 state.
        let st2 = boost_gv100_p0(&mut gpu, 124, |us| {
            if us == VR_SETTLE_US {
                fail.set(true);
            }
        });
        assert_eq!(st2, P0BoostStatus::NafllNotReady(VID0_PWM_1));
        fail.set(false);
        let P0BoostStatus::Boosted { saved, .. } = boost_gv100_p0(&mut gpu, 172, |_| {}) else {
            panic!("expected retry boost");
        };
        assert_ne!(saved.orig_ndiv, [160; 4]);
        let retained = saved.with_baseline(baseline);
        assert_eq!(retained.orig_ndiv, [160; 4]);
        assert_eq!(retained.vid_pwm0, P0_VID_PERIOD);
        assert_eq!(retained.vid_pwm1, 71);
        assert_eq!(retained.cur_gpc_ndiv, 172);

        // Teardown with `retained` restores the untouched pre-first-write clocks and VID0_PWM.
        assert_eq!(
            restore_gv100_p0(&mut gpu, retained, |_| {}),
            P0RestoreOutcome::Restored
        );
        for &base in &NAFLLS {
            assert_eq!(
                (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                160
            );
        }
        assert_eq!(rd(&mut gpu, VID0_PWM_0), P0_VID_PERIOD);
        assert_eq!(rd(&mut gpu, VID0_PWM_1), 71);
    }

    #[test]
    fn restore_verifies_pwm_write_and_readback_before_raising_clocks() {
        // Hardware starts with baseline [160; 4] @ (P0_VID_PERIOD, 71), then clocks are
        // lowered to [142, 142, 142, 124] and rail duty to 62.
        #[derive(Clone, Copy)]
        enum VidWriteFault {
            WriteErrPwm0,
            WriteErrPwm1,
            SilentlyDropped,
            Normal,
        }
        struct FaultyVidRestore {
            inner: MockGv100,
            mode: VidWriteFault,
        }
        impl RegisterIo for FaultyVidRestore {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match self.mode {
                    VidWriteFault::WriteErrPwm0 if offset == VID0_PWM_0 => {
                        return Err(NvStatus(0x40));
                    }
                    VidWriteFault::WriteErrPwm1 if offset == VID0_PWM_1 => {
                        return Err(NvStatus(0x40));
                    }
                    VidWriteFault::SilentlyDropped
                        if offset == VID0_PWM_0 || offset == VID0_PWM_1 =>
                    {
                        return Ok(());
                    }
                    _ => {}
                }
                self.inner.write32(offset, value)
            }
        }

        let make_lowered = |mode: VidWriteFault| {
            let mut gpu = FaultyVidRestore {
                inner: MockGv100::new(BOOT0_GV100),
                mode: VidWriteFault::Normal,
            };
            gpu.inner.regs.insert(VID0_PWM_0, P0_VID_PERIOD);
            gpu.inner.regs.insert(VID0_PWM_1, 71);
            gpu.inner.regs.insert(LDIV_0, P0_LDIV_VAL);
            gpu.inner.regs.insert(LDIV_1, P0_LDIV_VAL);
            for &base in &NAFLLS {
                gpu.inner.regs.insert(
                    base + NAFLL_OFF_SW_FREQ_REQ,
                    (160u32 << 4) | NAFLL_SW_OVERRIDE_NDIV,
                );
            }
            let baseline = snapshot_gv100_p0_baseline(&mut gpu).expect("baseline");
            // Simulate lowered clocks & lowered rail duty (62) with trigger clear.
            gpu.inner.regs.insert(VID0_PWM_1, 62);
            for (i, &base) in NAFLLS.iter().enumerate() {
                let lowered = if i == 3 { 124u32 } else { 142u32 };
                gpu.inner.regs.insert(
                    base + NAFLL_OFF_SW_FREQ_REQ,
                    (lowered << 4) | NAFLL_SW_OVERRIDE_NDIV,
                );
            }
            gpu.mode = mode;
            (gpu, baseline)
        };

        // 1) Write error on VID0_PWM_0 or VID0_PWM_1, or silently dropped PWM write
        //    leaving trigger clear at duty 62: restore MUST return Incomplete and MUST NOT
        //    ramp any clock domain UP above the lowered frequencies.
        for mode in [
            VidWriteFault::WriteErrPwm0,
            VidWriteFault::WriteErrPwm1,
            VidWriteFault::SilentlyDropped,
        ] {
            let (mut gpu, baseline) = make_lowered(mode);
            assert_eq!(
                restore_gv100_p0(&mut gpu, baseline, |_| {}),
                P0RestoreOutcome::Incomplete
            );
            assert_eq!(
                (rd(&mut gpu, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                124
            );
            for &base in &[NAFLL_XBAR, NAFLL_NVD, NAFLL_SYS] {
                assert_eq!(
                    (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                    142
                );
            }
            // Once PWM writes recover, retaining `baseline` allows a subsequent retry to complete.
            gpu.mode = VidWriteFault::Normal;
            assert_eq!(
                restore_gv100_p0(&mut gpu, baseline, |_| {}),
                P0RestoreOutcome::Restored
            );
            for &base in &NAFLLS {
                assert_eq!(
                    (rd(&mut gpu, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                    160
                );
            }
            assert_eq!(rd(&mut gpu, VID0_PWM_0), P0_VID_PERIOD);
            assert_eq!(rd(&mut gpu, VID0_PWM_1), 71);
        }

        // 2) Already-in-place saved PWM values (e.g. PRIV-locked silicon where duty never moved
        //    from 71, even if writes are dropped): restore confirms saved PWM and ramps clocks UP.
        let (mut gpu_in_place, baseline) = make_lowered(VidWriteFault::SilentlyDropped);
        gpu_in_place.inner.regs.insert(VID0_PWM_1, 71);
        assert_eq!(
            restore_gv100_p0(&mut gpu_in_place, baseline, |_| {}),
            P0RestoreOutcome::Restored
        );
        for &base in &NAFLLS {
            assert_eq!(
                (rd(&mut gpu_in_place, base + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
                160
            );
        }

        // 3) Silently dropped LDIV_0, LDIV_1, or NAFLL restore writes must return Incomplete
        //    instead of reporting Restored without verifying register readback.
        struct DropSingleReg {
            inner: MockGv100,
            drop_offset: u32,
        }
        impl RegisterIo for DropSingleReg {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == self.drop_offset {
                    return Ok(());
                }
                self.inner.write32(offset, value)
            }
        }
        for drop_offset in [LDIV_0, LDIV_1, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ] {
            let mut gpu_drop = DropSingleReg {
                inner: MockGv100::new(BOOT0_GV100),
                drop_offset: u32::MAX,
            };
            let P0BoostStatus::Boosted { saved, .. } =
                boost_gv100_p0(&mut gpu_drop, DEFAULT_P0_GPC_NDIV, |_| {})
            else {
                panic!("expected boost");
            };
            let boosted_pwm1 = rd(&mut gpu_drop, VID0_PWM_1);
            gpu_drop.drop_offset = drop_offset;
            assert_eq!(
                restore_gv100_p0(&mut gpu_drop, saved, |_| {}),
                P0RestoreOutcome::Incomplete
            );
            if drop_offset == NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ {
                // Dropped NAFLL down-ramp must NOT lower VID0_PWM underneath the high clock!
                assert_eq!(rd(&mut gpu_drop, VID0_PWM_1), boosted_pwm1);
            }
            // Once writes recover, retrying restore succeeds and confirms Restored.
            gpu_drop.drop_offset = u32::MAX;
            assert_eq!(
                restore_gv100_p0(&mut gpu_drop, saved, |_| {}),
                P0RestoreOutcome::Restored
            );
            assert_eq!(rd(&mut gpu_drop, LDIV_0), saved.ldiv0);
            assert_eq!(rd(&mut gpu_drop, LDIV_1), saved.ldiv1);
            assert_eq!(rd(&mut gpu_drop, VID0_PWM_1), saved.vid_pwm1);
        }

        // 4) Starting below the saved GPC NDIV: allow LDIV and PWM restores to succeed,
        //    drop the Phase 3 GPC up-ramp write, assert Incomplete (proving final NAFLL
        //    readback catches it), then allow writes and assert Restored on retry.
        let mut gpu_up = DropSingleReg {
            inner: MockGv100::new(BOOT0_GV100),
            drop_offset: u32::MAX,
        };
        gpu_up.inner.regs.insert(VID0_PWM_0, P0_VID_PERIOD);
        gpu_up.inner.regs.insert(VID0_PWM_1, 71);
        gpu_up.inner.regs.insert(LDIV_0, P0_LDIV_VAL);
        gpu_up.inner.regs.insert(LDIV_1, P0_LDIV_VAL);
        for &base in &NAFLLS {
            gpu_up.inner.regs.insert(
                base + NAFLL_OFF_SW_FREQ_REQ,
                (160u32 << 4) | NAFLL_SW_OVERRIDE_NDIV,
            );
        }
        let up_baseline = snapshot_gv100_p0_baseline(&mut gpu_up).expect("up baseline");
        gpu_up.inner.regs.insert(VID0_PWM_1, 62);
        gpu_up.inner.regs.insert(
            NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ,
            (124u32 << 4) | NAFLL_SW_OVERRIDE_NDIV,
        );
        gpu_up.drop_offset = NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ;
        assert_eq!(
            restore_gv100_p0(&mut gpu_up, up_baseline, |_| {}),
            P0RestoreOutcome::Incomplete
        );
        // PWM and LDIVs succeeded, but GPC stayed at 124 so final readback rejected Restored.
        assert_eq!(rd(&mut gpu_up, VID0_PWM_1), 71);
        assert_eq!(
            (rd(&mut gpu_up, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            124
        );
        gpu_up.drop_offset = u32::MAX;
        assert_eq!(
            restore_gv100_p0(&mut gpu_up, up_baseline, |_| {}),
            P0RestoreOutcome::Restored
        );
        assert_eq!(
            (rd(&mut gpu_up, NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ) >> 4) & 0x1ff,
            160
        );
    }

    #[test]
    fn gpc_clock_lock_quantization_and_clamping() {
        // Exact 7.5 MHz grid points plus clamping at hardware bounds.
        assert_eq!(khz_to_gpc_ndiv(0), MIN_IDLE_GPC_NDIV);
        assert_eq!(khz_to_gpc_ndiv(135_000), 18);
        assert_eq!(khz_to_gpc_ndiv(300_000), 40);
        assert_eq!(khz_to_gpc_ndiv(555_000), MIN_SAFE_GPC_NDIV);
        assert_eq!(khz_to_gpc_ndiv(900_000), 120);
        assert_eq!(khz_to_gpc_ndiv(1_000_000), 133);
        assert_eq!(khz_to_gpc_ndiv(1_200_000), 160);
        assert_eq!(khz_to_gpc_ndiv(1_425_000), DEFAULT_P0_GPC_NDIV);
        assert_eq!(khz_to_gpc_ndiv(1_530_000), MAX_SAFE_GPC_NDIV);
        assert_eq!(khz_to_gpc_ndiv(9_999_000), MAX_SAFE_GPC_NDIV);

        // Unlocked range is a pure pass-through.
        let unlocked = LockedGpcRange::UNLOCKED.to_ndiv_lock();
        assert!(!unlocked.is_active());
        assert!(!unlocked.prevent_low_power_idle());
        assert_eq!(unlocked.pack(), 0);
        assert_eq!(GpcClockLock::unpack(0), unlocked);
        assert_eq!(unlocked.clamp_active_ndiv(0), 0);
        assert_eq!(
            unlocked.clamp_active_ndiv(DEFAULT_P0_GPC_NDIV),
            DEFAULT_P0_GPC_NDIV
        );
        assert_eq!(
            unlocked.clamp_idle_ndiv(DEFAULT_IDLE_P8_GPC_NDIV, true),
            DEFAULT_IDLE_P8_GPC_NDIV
        );
        assert_eq!(
            unlocked.clamp_idle_ndiv(MIN_SAFE_GPC_NDIV, false),
            MIN_SAFE_GPC_NDIV
        );

        // `-lgc 1425,1425`: locks P0 at 1425 MHz and prevents P8 low-power idle.
        let lock_1425 = LockedGpcRange {
            min_khz: Some(1_425_000),
            max_khz: Some(1_425_000),
        }
        .to_ndiv_lock();
        assert!(lock_1425.is_active());
        assert!(lock_1425.prevent_low_power_idle());
        assert_eq!(GpcClockLock::unpack(lock_1425.pack()), lock_1425);
        assert_eq!(lock_1425.clamp_active_ndiv(190), 190);
        assert_eq!(lock_1425.clamp_active_ndiv(160), 190);
        assert_eq!(lock_1425.clamp_active_ndiv(0), 0); // respects v100_p0_gpc_ndiv=0

        // `-lgc 900,900`: wakes to 900 MHz (not 1425 MHz) and prevents P8 idle.
        let lock_900 = LockedGpcRange {
            min_khz: Some(900_000),
            max_khz: Some(900_000),
        }
        .to_ndiv_lock();
        assert!(lock_900.prevent_low_power_idle());
        assert_eq!(lock_900.clamp_active_ndiv(190), 120);

        // `-lgc 1530,1530`: raises active request from default 190 to 204.
        let lock_1530 = LockedGpcRange {
            min_khz: Some(1_530_000),
            max_khz: Some(1_530_000),
        }
        .to_ndiv_lock();
        assert_eq!(lock_1530.clamp_active_ndiv(190), 204);

        // `ninfer-serve --gpu-clock-floor 1425` sends `[1425, 1530]`: keeps default 190, blocks P8.
        let floor_1425 = LockedGpcRange {
            min_khz: Some(1_425_000),
            max_khz: Some(1_530_000),
        }
        .to_ndiv_lock();
        assert!(floor_1425.prevent_low_power_idle());
        assert_eq!(floor_1425.clamp_active_ndiv(190), 190);

        // `-lgc 450,1200`: allows P8 idle raised to 450 MHz (60) and caps P0 active at 1200 MHz (160).
        let lock_450_1200 = LockedGpcRange {
            min_khz: Some(450_000),
            max_khz: Some(1_200_000),
        }
        .to_ndiv_lock();
        assert!(!lock_450_1200.prevent_low_power_idle());
        assert_eq!(lock_450_1200.clamp_active_ndiv(190), 160);
        assert_eq!(lock_450_1200.clamp_idle_ndiv(40, true), 60);
        assert_eq!(lock_450_1200.clamp_idle_ndiv(74, false), 74);

        // `-lgc 135,225`: caps LowPower idle to 225 MHz (30) with V/F, keeps active safe at 555 MHz (74).
        let lock_low = LockedGpcRange {
            min_khz: Some(135_000),
            max_khz: Some(225_000),
        }
        .to_ndiv_lock();
        assert!(!lock_low.prevent_low_power_idle());
        assert_eq!(lock_low.clamp_idle_ndiv(40, true), 30);
        assert_eq!(lock_low.clamp_idle_ndiv(74, false), MIN_SAFE_GPC_NDIV);
        assert_eq!(lock_low.clamp_active_ndiv(190), MIN_SAFE_GPC_NDIV);

        // Off-grid range `[1000, 1205]` MHz rounds strictly inward to `[1005.0, 1200.0]` MHz
        // (134..=160) so floor never rounds down and ceiling never rounds up.
        let inward = LockedGpcRange {
            min_khz: Some(1_000_000),
            max_khz: Some(1_205_000),
        }
        .to_ndiv_lock();
        assert_eq!(inward.min_ndiv, 134);
        assert_eq!(inward.max_ndiv, 160);
        assert!(ndiv_to_khz(inward.min_ndiv) >= 1_000_000);
        assert!(ndiv_to_khz(inward.max_ndiv) <= 1_205_000);

        // Sub-step single-value lock `-lgc 1000,1000` snaps to nearest 7.5 MHz grid point (133 = 997.5 MHz).
        let single_offgrid = LockedGpcRange {
            min_khz: Some(1_000_000),
            max_khz: Some(1_000_000),
        }
        .to_ndiv_lock();
        assert_eq!(single_offgrid.min_ndiv, 133);
        assert_eq!(single_offgrid.max_ndiv, 133);

        // Thermal tier ceilings used by thermal ticks, direct retunes, and wake clamping.
        assert_eq!(ThermalTier::Full.max_gpc_ndiv(), u16::MAX);
        assert_eq!(ThermalTier::Warm.max_gpc_ndiv(), WARM_GPC_NDIV);
        assert_eq!(ThermalTier::Hot.max_gpc_ndiv(), HOT_GPC_NDIV);
    }

    #[test]
    fn thermal_tick_ignores_invalid_and_zero_sensor_readings() {
        let mut regs = MockGv100::new(0x1400_00a1);
        let P0BoostStatus::Boosted { mut saved, .. } =
            boost_gv100_p0(&mut regs, DEFAULT_P0_GPC_NDIV, |_| {})
        else {
            panic!("expected boost");
        };
        saved.tier = ThermalTier::Hot;
        saved.cur_gpc_ndiv = HOT_GPC_NDIV;
        saved.cur_vid_duty = vid_duty_for_ndiv(HOT_GPC_NDIV);

        // Invalid 0x20460 (bits 30:29 == 0) + zero 0x20400 must NOT relax Hot -> Full (#1469).
        for (tsense, i2cs) in [
            (0x0000_0000u32, 0x0000_0000u32),
            (0x0000_0000, 0xffff_ffff),
            (0xbadf_5040, 0x0000_0000),
            (0x0000_0000, 126),
        ] {
            regs.regs.insert(
                crate::gpu::thermal_power::NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
                tsense,
            );
            regs.regs.insert(THERM_TEMP_C, i2cs);
            assert_eq!(
                thermal_tick_gv100_p0(&mut regs, &mut saved, |_| {}),
                None,
                "tsense={tsense:#x} i2cs={i2cs:#x} must not change tier"
            );
            assert_eq!(saved.tier, ThermalTier::Hot);
            assert_eq!(saved.cur_gpc_ndiv, HOT_GPC_NDIV);
        }

        // Valid 0x20460 TSENSE reading (bits 30:29 = 1, 60 C = 60 << 8 >> 3 = 1920 = 0x780 -> << 3 = 0x3c00)
        // drives tier transition even when 0x20400 is 0.
        let tsense_60c = (1u32 << 29) | ((60u32 * 32) << 3);
        regs.regs.insert(
            crate::gpu::thermal_power::NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
            tsense_60c,
        );
        regs.regs.insert(THERM_TEMP_C, 0);
        let res = thermal_tick_gv100_p0(&mut regs, &mut saved, |_| {});
        assert!(res.is_some());
        assert_eq!(saved.tier, ThermalTier::Full);
    }

    #[test]
    fn auto_open_loop_gpc_ndiv_caps_at_1290mhz_while_preserving_lower_vbios_boost() {
        assert_eq!(AUTO_OPEN_LOOP_MAX_GPC_NDIV, 172);
        assert_eq!(ndiv_to_khz(AUTO_OPEN_LOOP_MAX_GPC_NDIV), 1_290_000);
        // SXM2 (204 = 1530 MHz), PCIe (184 = 1380 MHz), and missing VBIOS profile all cap at 172.
        assert_eq!(resolve_auto_open_loop_gpc_ndiv(Some(204)), 172);
        assert_eq!(resolve_auto_open_loop_gpc_ndiv(Some(184)), 172);
        assert_eq!(resolve_auto_open_loop_gpc_ndiv(None), 172);
        // A lower VBIOS boost clock is preserved unchanged.
        assert_eq!(resolve_auto_open_loop_gpc_ndiv(Some(160)), 160);
    }

    #[test]
    fn restore_gv100_p0_reconfirms_ldivs_and_settled_vid_after_phase3_and_no_ramp() {
        #[derive(Clone, Copy, Debug)]
        enum FinalFault {
            None,
            ReadVal(u32, u32),
            ReadErr(u32),
        }

        impl FinalFault {
            fn intercept(self, offset: u32) -> Option<Result<u32, NvStatus>> {
                match self {
                    Self::None => None,
                    Self::ReadVal(target, val) if offset == target => Some(Ok(val)),
                    Self::ReadErr(target) if offset == target => Some(Err(NvStatus(0x56))),
                    _ => None,
                }
            }
        }

        fn set_nafll_ndivs(gpu: &mut MockGv100, ndivs: [u16; 4]) {
            for (i, &base) in NAFLLS.iter().enumerate() {
                gpu.regs.insert(
                    base + NAFLL_OFF_SW_FREQ_REQ,
                    (u32::from(ndivs[i]) << 4) | NAFLL_SW_OVERRIDE_NDIV,
                );
            }
        }

        struct PostPhaseInjectIo {
            inner: MockGv100,
            arm_on_write_offset: u32,
            arm_after_writes: usize,
            seen_writes: usize,
            armed: bool,
            fault: FinalFault,
        }

        impl PostPhaseInjectIo {
            fn new(
                boot_ndiv: [u16; 4],
                start_ndiv: [u16; 4],
                start_ldiv: u32,
                boot_duty: u32,
            ) -> (Self, SavedP0State) {
                let mut inner = MockGv100::new(BOOT0_GV100);
                inner.regs.insert(VID0_PWM_0, P0_VID_PERIOD);
                inner.regs.insert(VID0_PWM_1, boot_duty);
                inner.regs.insert(LDIV_0, 0x8710_0001);
                inner.regs.insert(LDIV_1, 0x8710_0002);
                set_nafll_ndivs(&mut inner, boot_ndiv);
                let saved = snapshot_gv100_p0_baseline(&mut inner).expect("baseline");
                inner.regs.insert(LDIV_0, start_ldiv);
                inner.regs.insert(LDIV_1, start_ldiv);
                set_nafll_ndivs(&mut inner, start_ndiv);
                (
                    Self {
                        inner,
                        arm_on_write_offset: u32::MAX,
                        arm_after_writes: 0,
                        seen_writes: 0,
                        armed: false,
                        fault: FinalFault::None,
                    },
                    saved,
                )
            }

            fn arm(&mut self, offset: u32, after_writes: usize, fault: FinalFault) {
                self.arm_on_write_offset = offset;
                self.arm_after_writes = after_writes;
                self.seen_writes = 0;
                self.armed = false;
                self.fault = fault;
            }

            fn clear_fault(&mut self) {
                self.arm_on_write_offset = u32::MAX;
                self.seen_writes = 0;
                self.armed = false;
                self.fault = FinalFault::None;
            }
        }

        impl RegisterIo for PostPhaseInjectIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.armed {
                    if let Some(res) = self.fault.intercept(offset) {
                        return res;
                    }
                }
                self.inner.read32(offset)
            }

            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)?;
                if offset == self.arm_on_write_offset {
                    self.seen_writes += 1;
                    if self.seen_writes >= self.arm_after_writes {
                        self.armed = true;
                    }
                }
                Ok(())
            }
        }

        let cases: [(&str, FinalFault); 12] = [
            ("ldiv0 drift", FinalFault::ReadVal(LDIV_0, P0_LDIV_VAL)),
            ("ldiv0 pri fault", FinalFault::ReadVal(LDIV_0, 0xbad0_0001)),
            ("ldiv0 read err", FinalFault::ReadErr(LDIV_0)),
            ("ldiv1 drift", FinalFault::ReadVal(LDIV_1, P0_LDIV_VAL)),
            ("ldiv1 pri fault", FinalFault::ReadVal(LDIV_1, u32::MAX)),
            ("ldiv1 read err", FinalFault::ReadErr(LDIV_1)),
            (
                "vid1 pending trigger",
                FinalFault::ReadVal(VID0_PWM_1, 0x43 | VID_PWM_TRIGGER),
            ),
            ("vid1 duty drift", FinalFault::ReadVal(VID0_PWM_1, 0x3e)),
            (
                "vid1 pri fault",
                FinalFault::ReadVal(VID0_PWM_1, 0xbadf_0043),
            ),
            ("vid0 period drift", FinalFault::ReadVal(VID0_PWM_0, 0x50)),
            (
                "vid0 pri fault with matching period",
                FinalFault::ReadVal(VID0_PWM_0, 0xbad0_0000 | P0_VID_PERIOD),
            ),
            ("vid0 read err", FinalFault::ReadErr(VID0_PWM_0)),
        ];

        // 1) Phase 3 up-ramp from P8 idle `[74, 74, 74, 40]` -> `[74; 4]` (3 GPC writes: 56, 72, 74):
        //    inject each fault/drift strictly AFTER the last Phase 3 NAFLL write!
        for (label, fault) in cases {
            let (mut io, saved) =
                PostPhaseInjectIo::new([74; 4], [74, 74, 74, 40], P0_LDIV_VAL, 0x43);
            io.arm(NAFLL_GPC + NAFLL_OFF_SW_FREQ_REQ, 3, fault);
            assert_eq!(
                restore_gv100_p0(&mut io, saved, |_| {}),
                P0RestoreOutcome::Incomplete,
                "post-Phase-3 {label} must return Incomplete"
            );
            assert!(
                io.armed,
                "post-Phase-3 {label} must arm after last ramp write"
            );
            // Clean retry after fault clears must succeed with unchanged `saved`.
            io.clear_fault();
            assert_eq!(
                restore_gv100_p0(&mut io, saved, |_| {}),
                P0RestoreOutcome::Restored,
                "post-Phase-3 {label} clean retry must restore"
            );
        }

        // 2) Unchanged no-ramp path (already at `[74; 4]`, 0 Phase 1/3 NAFLL writes):
        //    Phase 1 reads 4 initial + 4 confirm = 8 NAFLL reads; Phase 3 writes 0; final confirm
        //    performs 4 NAFLL reads (total = 12) before final LDIV and VID re-reads.
        struct NoRampPostPhase2Io {
            inner: MockGv100,
            nafll_reads: usize,
            arm_at_nafll_reads: usize,
            fault: FinalFault,
        }
        impl RegisterIo for NoRampPostPhase2Io {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if NAFLLS.iter().any(|&b| offset == b + NAFLL_OFF_SW_FREQ_REQ) {
                    self.nafll_reads += 1;
                }
                if self.nafll_reads >= self.arm_at_nafll_reads {
                    if let Some(res) = self.fault.intercept(offset) {
                        return res;
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        for (label, fault) in cases {
            let (base_io, saved) = PostPhaseInjectIo::new([74; 4], [74; 4], 0x8710_0001, 0x43);
            let mut io = NoRampPostPhase2Io {
                inner: base_io.inner,
                nafll_reads: 0,
                arm_at_nafll_reads: 12,
                fault,
            };
            io.inner.regs.insert(LDIV_1, saved.ldiv1);
            assert_eq!(
                restore_gv100_p0(&mut io, saved, |_| {}),
                P0RestoreOutcome::Incomplete,
                "no-ramp {label} must return Incomplete"
            );
            assert_eq!(
                io.nafll_reads, 12,
                "no-ramp {label} armed after final NAFLL reads"
            );
            io.fault = FinalFault::None;
            assert_eq!(
                restore_gv100_p0(&mut io, saved, |_| {}),
                P0RestoreOutcome::Restored,
                "no-ramp {label} clean retry must restore"
            );
        }

        // 3) Transient saved trigger capture (`160 / 0x8000_0043` at `[74; 4]`) -> live clear to
        //    `0x43` before `boost_gv100_p0(172)` -> `with_baseline` retains `0x8000_0043`:
        //    unchanged `retained` must restore cleanly once live `VID0_PWM_1` is settled, while
        //    a live-only pending trigger at final read still returns `Incomplete` and recovers
        //    on retry with the same unchanged `retained` baseline.
        let mut trigger_gpu = MockGv100::new(BOOT0_GV100);
        trigger_gpu.regs.insert(VID0_PWM_0, P0_VID_PERIOD);
        trigger_gpu.regs.insert(VID0_PWM_1, 0x43 | VID_PWM_TRIGGER);
        trigger_gpu.regs.insert(LDIV_0, 0x8710_0001);
        trigger_gpu.regs.insert(LDIV_1, 0x8710_0002);
        set_nafll_ndivs(&mut trigger_gpu, [74; 4]);
        let snapshot = snapshot_gv100_p0_baseline(&mut trigger_gpu).expect("snapshot");
        assert_eq!(snapshot.vid_pwm1, 0x8000_0043);
        trigger_gpu.regs.insert(VID0_PWM_1, 0x43);
        let boosted = match boost_gv100_p0(&mut trigger_gpu, 172, |_| {}) {
            P0BoostStatus::Boosted { saved, .. } => saved,
            other => panic!("expected boost success, got {other:?}"),
        };
        assert_eq!(boosted.vid_pwm1, 0x43);
        let retained = boosted.with_baseline(snapshot);
        assert_eq!(retained.vid_pwm1, 0x8000_0043);
        // Immediate restore with unchanged `retained` (live settled at `0x43`) must succeed.
        assert_eq!(
            restore_gv100_p0(&mut trigger_gpu, retained, |_| {}),
            P0RestoreOutcome::Restored
        );
        // Live-only final pending trigger returns `Incomplete`, then clears on retry with unchanged `retained`.
        let mut live_pending_io = NoRampPostPhase2Io {
            inner: trigger_gpu,
            nafll_reads: 0,
            arm_at_nafll_reads: 12,
            fault: FinalFault::ReadVal(VID0_PWM_1, 0x43 | VID_PWM_TRIGGER),
        };
        assert_eq!(
            restore_gv100_p0(&mut live_pending_io, retained, |_| {}),
            P0RestoreOutcome::Incomplete
        );
        assert_eq!(live_pending_io.nafll_reads, 12);
        live_pending_io.fault = FinalFault::None;
        assert_eq!(
            restore_gv100_p0(&mut live_pending_io, retained, |_| {}),
            P0RestoreOutcome::Restored
        );

        // 4) Clean no-ramp positive control & bus-error saved baseline rejection (no field replacement):
        let (mut clean_io, saved) = PostPhaseInjectIo::new([74; 4], [74; 4], 0x8710_0001, 0x43);
        clean_io.inner.regs.insert(LDIV_1, saved.ldiv1);
        assert_eq!(
            restore_gv100_p0(&mut clean_io, saved, |_| {}),
            P0RestoreOutcome::Restored
        );
        for bad_saved in [
            SavedP0State {
                vid_pwm0: 0xbad0_00a0,
                ..saved
            },
            SavedP0State {
                vid_pwm1: 0xbad0_0043,
                ..saved
            },
            SavedP0State {
                ldiv0: 0xbad0_0001,
                ..saved
            },
            SavedP0State {
                ldiv1: 0xbad0_0001,
                ..saved
            },
        ] {
            let (mut bad_io, _) = PostPhaseInjectIo::new([74; 4], [74; 4], 0x8710_0001, 0x43);
            bad_io.inner.regs.insert(LDIV_1, saved.ldiv1);
            assert_eq!(
                restore_gv100_p0(&mut bad_io, bad_saved, |_| {}),
                P0RestoreOutcome::Incomplete,
                "bus-error saved baseline must return Incomplete"
            );
        }
    }
}
