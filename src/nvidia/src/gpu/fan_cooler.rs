//! Fan 2.0 / 3.0 PWM Cooler & Acoustic Policy Controller (`OBJFAN` / `RmFan2XOverride`).
//!
//! Reads and programs NVIDIA hardware PWM fan duty cycle (`NV_THERM_PWM0` / `NV_THERM_PWM1`),
//! tachometer RPM (`NV_PMGR_TACH0`), zero-RPM fan-stop hysteresis, and linear thermal
//! fan curves for GeForce/Quadro/workstation cards and Linux `hwmon` (`pwm1`/`fan1_input`).

use crate::gpu::hbm_clock::is_bus_error;
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

mod ownership;
pub mod policy_curve;
pub use ownership::PmuFanOwnership;

/// `NV_THERM_PWM0` shared/active thermal fan PWM period register (`0x200d8`;
/// verified in 580.178.04 `_nv059252rm` / `_nv059264rm`: `[12:0]` = period,
/// bit `24` = active/shared).
pub const NV_THERM_PWM0_SHARED: u32 = 0x0002_00d8;
/// `NV_THERM_PWM1` shared/active thermal fan PWM duty register (`0x200dc`;
/// verified in 580.178.04 `_nv059252rm`: `[12:0]` = duty high-time).
pub const NV_THERM_PWM1_SHARED: u32 = 0x0002_00dc;
/// Bit 24 of `NV_THERM_PWM0_SHARED`: shared/active PWM output enable (`_nv059264rm`).
pub const PWM0_SHARED_ACTIVE_BIT: u32 = 1 << 24;
const PWM_SHARED_MASK: u32 = 0x1fff;

/// Decodes live fan PWM duty cycle from `NV_THERM_PWM0_SHARED` (`0x200d8`) and
/// `NV_THERM_PWM1_SHARED` (`0x200dc`) as a `UFXP16_16` fraction in `0..=0x10000`
/// (matching `NV2080_CTRL_FAN_COOLER_STATUS_ACTIVE_PWM` `levelCurrent`/`levelTarget`).
/// Not for GV100: its fan is not on this pair, which reads as a valid 0 % there.
///
/// Returns `None` on PRI errors, when `PWM0` bit 24 is clear (e.g., headless
/// passively cooled boards), or when the period field is zero.
pub fn read_live_pwm_fxp16(pwm0: u32, pwm1: u32) -> Option<u32> {
    if is_bus_error(pwm0) || is_bus_error(pwm1) {
        return None;
    }
    if (pwm0 & PWM0_SHARED_ACTIVE_BIT) == 0 {
        return None;
    }
    let period = pwm0 & PWM_SHARED_MASK;
    pwm_ratio_to_fxp16(pwm1 & PWM_SHARED_MASK, period)
}

/// Extended PMU `FAN_COOLER` `GET_STATUS` fields (`_nv027021rm` / `_nv027022rm` /
/// `_nv013269rm`) plus VBIOS cooler bounds used to compute stock `levelMin`/`levelCurrent`/
/// `levelTarget` (`0x465b70..0x465bb2`, `0x46619e..0x4662a0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LivePmuFanStatus {
    /// Zero-based `BOARDOBJGRP` cooler slot index (`0..16`, `mask = 1 << cooler_slot`).
    pub cooler_slot: u8,
    /// Host `NV2080_CTRL_FAN_COOLER_TYPE_*` (`1` = `ACTIVE_PWM`, `2` = `ACTIVE_PWM_TACH_CORR`),
    /// copied to RM status entry byte `+0` (`_nv018075rm` `0x940200`) and `GET_INFO` `type`.
    pub cooler_type: u8,
    /// Firmware `RM_PMU_FAN_COOLER_TYPE_*` from PMU `GET_STATUS` entry byte `+0` (Falcon
    /// `0x62a3 -> 0x17b40`), copied to RM status entry byte `+1` (`_nv027023rm` `0x464a0f`).
    pub fw_cooler_type: u8,
    /// `NV2080_CTRL_FAN_COOLER_ACTIVE_CONTROL_UNIT_*` (`1` = PWM, `2` = RPM).
    pub control_unit: u8,
    /// Measured fan tachometer RPM (`+0x0c` PMU / `+0x0c` R580 / `+0x14` R620).
    pub rpm_curr: u32,
    /// Requested PWM duty in `UFXP16_16` (`+0x14` PMU / `+0x24` R580 / `+0x2c` R620).
    pub pwm_requested_fxp16: u32,
    /// Thermal max-fan override active flag (`+0x18` PMU / `+0x28` R580 / `+0x30` R620).
    pub max_fan_active: bool,
    /// Type-2 tach-corrected actual PWM in `UFXP16_16` (`+0x1c` PMU / `+0x2c` R580 / `+0x34` R620).
    pub pwm_actual_fxp16: u32,
    /// Type-2 target RPM (`+0x20` PMU / `+0x30` R580 / `+0x38` R620).
    pub rpm_target: u32,
    /// Type-2 last measured RPM (`+0x24` PMU / `+0x34` R580 / `+0x3c` R620).
    pub rpm_last: u32,
    /// VBIOS cooler minimum RPM (`0x88(%r15)` in `_nv013269rm`).
    pub rpm_min: u32,
    /// VBIOS cooler maximum RPM (`0x8c(%r15)` in `_nv013269rm`).
    pub rpm_max: u32,
    /// VBIOS cooler minimum PWM in `UFXP16_16` (`0x98(%r15)` in `_nv027022rm`).
    pub pwm_min_fxp16: u32,
    /// VBIOS cooler maximum PWM in `UFXP16_16` (`0x9c(%r15)` in `_nv027022rm`).
    pub pwm_max_fxp16: u32,
    /// Alternate board fan-level scaling mode (`OBJPMU+0x91a` set by `_nv019486rm` at `0x87108`):
    /// when `true`, non-zero active samples in `[min, max]` map onto `[0x4ccd, 0x10000]`
    /// (30%..100%) instead of dividing directly by `max` (`_nv027022rm` `0x465b2f..0x465b6d`,
    /// `_nv013269rm` `0x4661df..0x46622f`).
    pub bounded_level_scale: bool,
}

/// Static `0x2080852e` (`NV2080_CTRL_FAN_COOLER_INFO`) metadata for an active cooler
/// (`_nv057638rm` `0x4637b4..0x4637df`, `_nv027026rm`, `_nv027027rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveFanCoolerInfo {
    /// Group-level cooler index map (`OBJFAN+0x1130..0x1133`, `[0xff; 4]` when unassigned).
    pub cooler_idx: [u8; 4],
    /// `NV2080_CTRL_FAN_COOLER_INFO_ACTIVE::flags` (`0x80(%r12)` in `_nv027026rm`).
    pub flags: u32,
    /// Tachometer pulses per revolution (`0x84(%r12)` in `_nv027026rm`).
    pub tach_rate: u8,
    /// Whether tachometer monitoring is supported (`0x90(%r12)` in `_nv027026rm`).
    pub tach_supported: bool,
    /// `NV2080_CTRL_FAN_COOLER_ACTIVE_CONTROL_UNIT_*` (`1` = PWM, `2` = RPM; `0x92(%r12)`).
    pub control_unit: u8,
    /// Tachometer DCB GPIO pin (`0x91(%r12)` in `_nv027026rm`, `0xff` when absent).
    pub tach_pin: u8,
    /// PWM scaling slope in `SFXP4_12` (`0xa0(%r12)` in `_nv027027rm`, `0x1000` = 1.0).
    pub pwm_scale_slope: u16,
    /// PWM scaling offset in `SFXP4_12` (`0xa2(%r12)` in `_nv027027rm`).
    pub pwm_scale_offset: u16,
    /// `RM_PMU_PMGR_PWM_SOURCE_*` (`0xa4(%r12)` in `_nv027027rm`, e.g. `10` = `SCI_FAN`).
    pub pwm_source: u32,
    /// Hardware PWM frequency in Hz (`0xa8(%r12)` in `_nv027027rm`, e.g. `27_000`).
    pub pwm_freq_hz: u32,
    /// Thermal event mask that triggers max-fan (`0xc0(%r12)` in `_nv027027rm`, e.g. `0x60`).
    pub max_fan_events: u32,
    /// Minimum hold time in ms for thermal max-fan (`0xb0(%r12)` in `_nv027027rm`, e.g. `5_000`).
    pub max_fan_min_time_ms: u16,
}

impl LiveFanCoolerInfo {
    /// Default static metadata with unassigned group index bytes (`[0xff; 4]`), absent
    /// tachometer pin (`0xff`), and unity PWM scaling slope (`0x1000` in `SFXP4_12`).
    pub const DEFAULT: Self = Self {
        cooler_idx: [0xff; 4],
        flags: 0,
        tach_rate: 0,
        tach_supported: false,
        control_unit: 0,
        tach_pin: 0xff,
        pwm_scale_slope: 0x1000,
        pwm_scale_offset: 0,
        pwm_source: 0,
        pwm_freq_hz: 0,
        max_fan_events: 0,
        max_fan_min_time_ms: 0,
    };
}

impl Default for LiveFanCoolerInfo {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Immutable per-activation GV100 cooler identity (`BOARDOBJGRP` slot + host type + static
/// `0x2080852e` cooler info), retained across transient PMU `GET_STATUS` copy-out fallbacks so
/// `GET_INFO` / `GET_STATUS` never downgrade a Quadro cooler to legacy slot-0 type-3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveFanCoolerIdentity {
    /// Zero-based `BOARDOBJGRP` cooler slot index (`0..16`, `mask = 1 << cooler_slot`).
    pub cooler_slot: u8,
    /// Host `NV2080_CTRL_FAN_COOLER_TYPE_*` (`1` = `ACTIVE_PWM`, `2` = `ACTIVE_PWM_TACH_CORR`).
    pub cooler_type: u8,
    /// Static `0x2080852e` cooler metadata serialized by `_nv057638rm` / `_nv027026rm` / `_nv027027rm`.
    pub info: LiveFanCoolerInfo,
}

/// Live fan speed telemetry snapshot (from PMU `FAN_COOLER` `GET_STATUS` or BAR0 fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveFanTelemetry {
    /// Logical fan duty in `UFXP16_16` (`0..=0x10000`).
    pub pwm_fxp16: u32,
    /// Active GV100 cooler slot + host type (`None` on legacy Maxwell/Pascal BAR0 path).
    pub cooler_identity: Option<LiveFanCoolerIdentity>,
    /// PMU-reported tachometer RPM, requested PWM, max-fan, and type-2 tach-corr state
    /// (`None` on legacy Maxwell/Pascal or transient GV100 SCI_FAN BAR0 fallback).
    pub pmu_status: Option<LivePmuFanStatus>,
}

/// Per-tick fan telemetry update passed from runtime workers into `rmapi_node::publish_runtime_fan_telemetry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveFanState {
    /// No PMU fan classification; probe BAR0 (`SCI_FAN` on GV100 / `NV_THERM_PWM` on legacy).
    ProbeBar0,
    /// Producer stopped; invalidate live PWM/RPM telemetry without overwriting VBIOS flags.
    Stopped,
    /// GV100 VBIOS Fan Cooler/Policy tables explicitly confirmed passive (zero active coolers).
    ConfirmedPassive,
    /// Active GV100 `SCI_FAN` board whose PMU status poll was unavailable this tick; probe BAR0
    /// `NV_PGC6_SCI_FAN` with VBIOS-decoded polarity while retaining cooler slot/type identity.
    ProbeSciFan {
        inverted: bool,
        identity: LiveFanCoolerIdentity,
    },
    /// Live active fan reading from PMU `FAN_COOLER` `GET_STATUS`.
    Active(LiveFanTelemetry),
}

/// Converts a `UFXP16_16` PWM duty fraction (`0..=0x10000`) into standard Linux `hwmon`
/// `pwm1` scale (`0..=255`, rounded to nearest).
#[must_use]
pub const fn fxp16_to_hwmon_pwm(fxp16: u32) -> u32 {
    let clamped = if fxp16 > 0x1_0000 { 0x1_0000 } else { fxp16 };
    ((clamped as u64 * 255 + 0x8000) >> 16) as u32
}

/// Shared period/duty fraction-to-`UFXP16_16` encoder (`0..=0x10000`, rounded to nearest).
fn pwm_ratio_to_fxp16(duty: u32, period: u32) -> Option<u32> {
    if period == 0 {
        return None;
    }
    let clamped_duty = duty.min(period);
    let fxp = ((u64::from(clamped_duty) << 16) + u64::from(period) / 2) / u64::from(period);
    Some((fxp as u32).min(0x1_0000))
}

/// `NV_PGC6_SCI_FAN_CFG1` (`0x0011_8f14`; verified in stock `580.178.04` `_nv051329rm`:
/// `[12:0]` = raw duty ticks, bit 31 = pending update).
pub const NV_PGC6_SCI_FAN_CFG1: u32 = 0x0011_8f14;
/// Bit 24 of `NV_PGC6_SCI_FAN_CFG0`: SCI fan PWM sharing enabled (`_nv051339rm`).
pub const SCI_FAN_CFG0_SHARING_ENABLE: u32 = 1 << 24;

/// Decodes live fan PWM duty cycle from Volta `NV_PGC6_SCI_FAN_CFG0` (`0x118f10`) and
/// `NV_PGC6_SCI_FAN_CFG1` (`0x118f14`) as a `UFXP16_16` fraction in `0..=0x10000`
/// (matching stock `580.178.04` `_nv051586rm` / `_nv051329rm` / `_nv030016rm`).
///
/// When `inverted` is `true` (active-low DCB GPIO `on_data == 0`), hardware high-time
/// is subtracted from `period` (`period - raw_duty`) to yield logical fan duty.
pub fn read_live_sci_fan_pwm_fxp16(cfg0: u32, cfg1: u32, inverted: bool) -> Option<u32> {
    if is_bus_error(cfg0) || is_bus_error(cfg1) {
        return None;
    }
    if (cfg0 & SCI_FAN_CFG0_ENABLE) == 0 {
        return None;
    }
    let period = cfg0 & PWM_SHARED_MASK;
    let raw_duty = (cfg1 & PWM_SHARED_MASK).min(period);
    let duty = if inverted {
        period - raw_duty
    } else {
        raw_duty
    };
    pwm_ratio_to_fxp16(duty, period)
}

/// Thermal word that stock hands to the PMU as the `MAXFAN` event mask, whole
/// and unmasked (`_nv059084rm` `0xa8a610`). The name is ours.
pub const THERM_MAX_FAN_EVENTS: u32 = 0x0002_04b0;

/// Reads the `MAXFAN` event mask of a cooler with this ROM hold time.
///
/// `_nv027035rm` tests the hold (`0x465793`) and `OBJPMU+0x928` (set on GV100,
/// `0xa11be8`), then reads the word once (`0x4657c0`). Without a hold the mask
/// stays zero; `_nv027031rm` (`0x46538d`) refuses a zero mask with a hold.
/// Refusing a failed read or a fault word is stock divergence SD-119.
pub fn read_max_fan_event_mask(io: &mut impl RegisterIo, hold_ms: u16) -> Option<u32> {
    if hold_ms == 0 {
        return Some(0);
    }
    let events = io.read32(THERM_MAX_FAN_EVENTS).ok()?;
    (events != 0 && !is_bus_error(events)).then_some(events)
}

/// Scales a ROM percentage byte to 16.16. Stock adds one to the quotient only
/// when the remainder exceeds 50 (`_nv013029rm`, `_nv013030rm`, `_nv013040rm`).
pub(crate) const fn rom_percent_q16(percent: u8) -> u32 {
    (percent as u32 * 0x1_0000 + 49) / 100
}

/// `NV_THERM_PWM0` (PWM period in clock ticks).
pub const NV_THERM_PWM0: u32 = 0x0002_00e0;
/// `NV_THERM_PWM1` (PWM high-time duty cycle; bit 31 = trigger/setting_new).
pub const NV_THERM_PWM1: u32 = 0x0002_00e4;
/// `NV_PMGR_TACH0` (fan tachometer pulse period register).
pub const NV_PMGR_TACH0: u32 = 0x0000_e728;

pub const PWM1_SETTING_NEW_BIT: u32 = 1 << 31;

/// Fan operating policy mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanMode {
    AutoCurve,
    ManualPercent(u8),
}

/// Fan 2.0 / 3.0 cooler & acoustic curve state (`RmFan2XOverride`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCoolerState {
    pub mode: FanMode,
    pub zero_rpm_stop_temp_c: u8,
    pub zero_rpm_start_temp_c: u8,
    pub max_temp_c: u8,
    pub min_duty_pct: u8,
    pub max_duty_pct: u8,
    pub current_duty_pct: u8,
    pub fan_running: bool,
}

impl Default for FanCoolerState {
    fn default() -> Self {
        Self::new()
    }
}

impl FanCoolerState {
    pub const fn new() -> Self {
        Self {
            mode: FanMode::AutoCurve,
            zero_rpm_stop_temp_c: 45,
            zero_rpm_start_temp_c: 55,
            max_temp_c: 83,
            min_duty_pct: 30,
            max_duty_pct: 100,
            current_duty_pct: 0,
            fan_running: false,
        }
    }

    /// Evaluates the acoustic/thermal fan curve with zero-RPM hysteresis for `temp_c`
    /// and returns the target duty cycle percentage (`0..=100`).
    pub fn evaluate_curve(&mut self, temp_c: u8) -> u8 {
        if let FanMode::ManualPercent(pct) = self.mode {
            let clamped = pct.min(100);
            self.current_duty_pct = clamped;
            self.fan_running = clamped > 0;
            return clamped;
        }
        if !self.fan_running {
            if temp_c < self.zero_rpm_start_temp_c {
                self.current_duty_pct = 0;
                return 0;
            }
            self.fan_running = true;
        } else if temp_c <= self.zero_rpm_stop_temp_c {
            self.fan_running = false;
            self.current_duty_pct = 0;
            return 0;
        }

        let max_duty = self.max_duty_pct.min(100);
        let min_duty = self.min_duty_pct.min(max_duty);
        if temp_c >= self.max_temp_c {
            self.current_duty_pct = max_duty;
            return max_duty;
        }
        let span_t = u32::from(self.max_temp_c.saturating_sub(self.zero_rpm_start_temp_c)).max(1);
        let delta_t = u32::from(temp_c.saturating_sub(self.zero_rpm_start_temp_c));
        let span_d = u32::from(max_duty.saturating_sub(min_duty));
        let duty =
            (u32::from(min_duty) + (delta_t * span_d) / span_t).min(u32::from(max_duty)) as u8;
        self.current_duty_pct = duty;
        duty
    }

    /// Programs hardware `NV_THERM_PWM1` duty cycle (`0..=100%`) relative to `NV_THERM_PWM0` period.
    pub fn apply_pwm_duty(
        &mut self,
        io: &mut impl RegisterIo,
        duty_pct: u8,
    ) -> Result<(), NvStatus> {
        let pct = duty_pct.min(100);
        let raw_pwm0 = io.read32(NV_THERM_PWM0)?;
        if raw_pwm0 == u32::MAX {
            return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
        }
        let period = raw_pwm0 & 0x7fff_ffff;
        let effective_period = if period == 0 { 1000 } else { period };
        let hi = ((u64::from(effective_period) * u64::from(pct)) / 100) as u32;
        io.write32(NV_THERM_PWM1, PWM1_SETTING_NEW_BIT | (hi & 0x7fff_ffff))?;
        self.current_duty_pct = pct;
        self.fan_running = pct > 0;
        Ok(())
    }

    /// Reads current fan tachometer RPM from `NV_PMGR_TACH0`.
    pub fn read_tach_rpm(&self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let raw = io.read32(NV_PMGR_TACH0)?;
        if raw == u32::MAX {
            return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
        }
        let period = raw & 0x00ff_ffff;
        if period == 0 {
            return Ok(0);
        }
        // Standard 2-pulses-per-rev tachometer @ 108 MHz reference: RPM = (60 * 108_000_000) / (2 * period).
        Ok((3_240_000_000u64 / u64::from(period)) as u32)
    }
}

/// `NV_PGC6_SCI_FAN_CFG0` (`0x0011_8f10`; verified in stock `580.178.04` `_nv051586rm` / `_nv051329rm`).
pub const NV_PGC6_SCI_FAN_CFG0: u32 = 0x0011_8f10;
/// Bit 27 of `NV_PGC6_SCI_FAN_CFG0`: SCI fan controller enabled (`_nv051586rm` `test $0x8000000`).
pub const SCI_FAN_CFG0_ENABLE: u32 = 1 << 27;
/// Volta DCB GPIO pin wired to `SCI_FAN` (`_nv051586rm` `cmp $0x10, %r14d`).
pub const SCI_FAN_GPIO_PIN: u8 = 16;
/// 24-bit period/duty mask for `PMGR_FAN` / `PMGR_PWM` (`_nv051635rm`).
pub const PMGR_PWM_VALUE_MASK: u32 = 0x00ff_ffff;

/// Validated cached `OBJGPIO` lookup inputs for `_nv051586rm` PWM source resolution.
///
/// Mirrors the two in-memory `OBJGPIO` lookups in stock `580.178.04` `_nv051586rm` without
/// substituting live BAR0 GPIO reads:
/// - `out_hw_enum`: cached `outHwEnum` returned by `_nv029905rm` (populated on DCB 4.1 from
///   `word0[23:16]` via `_nv059910rm -> _nv029906rm`; callers must pass validated cached selector
///   evidence rather than inferring from DCB field names or substituting live GPIO registers).
/// - `pin_enables`: `Some((off_enable, on_enable))` when `_nv030029rm` succeeded for `pin`, or
///   `None` when the enable lookup failed (missing or invalid entry). Keeping lookup success
///   separate from `SCI_FAN` eligibility preserves `_nv051586rm`'s exact `NV_PGC6_SCI_FAN_CFG0`
///   read condition (`out_hw_enum == 0` and enable lookup succeeded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachedGpioPwmInput {
    pub pin: u8,
    pub out_hw_enum: u8,
    pub pin_enables: Option<(u8, u8)>,
}

/// Hardware fan PWM generator block (`RM_PMU_PMGR_PWM_SOURCE_*`, verified in stock `580.178.04`
/// `_nv051586rm`, `_nv051343rm`, `_nv051644rm`, and `_nv051645rm`).
///
/// VID voltage-regulator PWM sources (`outHwEnum` `0x5d` -> `4`, `0x57` -> `5`) are intentionally
/// excluded so fan code can never match voltage-regulator PWM hardware (`0x20340..0x2034c`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PwmSource {
    PmgrFan = 1,
    PmgrPwm = 2,
    ThermPwm = 3,
    /// Volta `SCI_FAN` (`0x0a`): GPIO pin 16 with cached `outHwEnum == 0`, `off_enable == 1`,
    /// `on_enable == 1`, and `NV_PGC6_SCI_FAN_CFG0[27]` set (`_nv051586rm`).
    SciFan = 10,
}

impl PwmSource {
    /// Maps a validated cached `OBJGPIO` `outHwEnum` selector to its fan PWM source
    /// (`_nv051586rm`), rejecting VID voltage-regulator PWM (`0x57`/`0x5d`) and unknown values.
    pub const fn from_out_hw_enum(out_hw_enum: u8) -> Option<Self> {
        match out_hw_enum {
            0x59 => Some(Self::PmgrFan),
            0x5c => Some(Self::PmgrPwm),
            0x5e => Some(Self::ThermPwm),
            _ => None,
        }
    }

    /// Whether a DCB GPIO entry satisfies `_nv051586rm`'s static Volta `SCI_FAN` precondition
    /// (`pin == 16 && off_enable == 1 && on_enable == 1`).
    pub const fn is_sci_fan_gpio_eligible(pin: u8, off_enable: u8, on_enable: u8) -> bool {
        pin == SCI_FAN_GPIO_PIN && off_enable == 1 && on_enable == 1
    }

    /// Resolves a cooler's fan PWM source from validated cached `OBJGPIO` lookup evidence
    /// matching stock `580.178.04` `_nv051586rm`:
    ///
    /// - Missing/failed `outHwEnum` lookup (`cached == None`) or out-of-range pin (`pin >= 64`)
    ///   performs zero BAR0 reads and returns `None`.
    /// - Non-zero cached `out_hw_enum` resolves via [`Self::from_out_hw_enum`] with zero BAR0
    ///   reads (excluding VID `0x57`/`0x5d` and unknown values without live GPIO substitution).
    /// - Zero cached `out_hw_enum` performs zero BAR0 reads when `pin_enables` is `None` (failed
    ///   `_nv030029rm` lookup). When `pin_enables` is `Some((off_enable, on_enable))`, reads
    ///   `NV_PGC6_SCI_FAN_CFG0` (`0x118f10`) once before checking `pin == 16`, `off_enable == 1`,
    ///   `on_enable == 1`, and bit 27 (`_nv051586rm` `96db88..96dbc8`), failing closed on I/O
    ///   errors or PRI faults (`is_bus_error`).
    pub fn resolve_from_cached_gpio(
        io: &mut impl RegisterIo,
        cached: Option<CachedGpioPwmInput>,
    ) -> Option<Self> {
        let input = cached?;
        if input.pin >= 64 {
            return None;
        }
        if input.out_hw_enum != 0 {
            return Self::from_out_hw_enum(input.out_hw_enum);
        }
        let (off_enable, on_enable) = input.pin_enables?;
        let sci0 = io.read32(NV_PGC6_SCI_FAN_CFG0).ok()?;
        if !Self::is_sci_fan_gpio_eligible(input.pin, off_enable, on_enable) {
            return None;
        }
        if is_bus_error(sci0) || (sci0 & SCI_FAN_CFG0_ENABLE) == 0 {
            return None;
        }
        Some(Self::SciFan)
    }

    pub const fn is_sci_fan(self) -> bool {
        matches!(self, Self::SciFan)
    }

    /// Raw period/duty bitmask for this PWM block (`_nv051343rm` / `_nv051635rm` / `_nv059254rm`).
    pub const fn value_mask(self) -> u32 {
        match self {
            Self::PmgrFan | Self::PmgrPwm => PMGR_PWM_VALUE_MASK,
            Self::ThermPwm | Self::SciFan => PWM_SHARED_MASK,
        }
    }

    /// Reference clock frequency in Hz (`_nv051343rm` 27 MHz for `SCI_FAN`; `_nv051644rm` /
    /// `_nv051645rm` 108 MHz for `THERM_PWM`, `PMGR_FAN`, and `PMGR_PWM`).
    pub const fn pmu_pwm_clk_hz(self) -> u32 {
        match self {
            Self::SciFan => 27_000_000,
            Self::ThermPwm | Self::PmgrFan | Self::PmgrPwm => 108_000_000,
        }
    }

    /// Whether hardware supports thermal `MAXFAN` override on this source (`ThermPwm` / `SciFan`).
    pub const fn supports_max_fan(self) -> bool {
        matches!(self, Self::ThermPwm | Self::SciFan)
    }

    /// Raw PMU period ticks (`clk_hz / freq_hz`, `_nv051645rm`), returning `None` if `freq_hz == 0`,
    /// the quotient is `0`, or it exceeds [`Self::value_mask`].
    pub const fn pmu_raw_period(self, freq_hz: u32) -> Option<u32> {
        if freq_hz == 0 {
            return None;
        }
        let raw = self.pmu_pwm_clk_hz() / freq_hz;
        if raw == 0 || raw > self.value_mask() {
            None
        } else {
            Some(raw)
        }
    }
}

/// Verification state of the VBIOS `BIT 'P'` v2 Fan Cooler (`0x58`) and Fan Policy (`0x5c`)
/// tables prior to GV100 cooling classification (`_nv027163rm` / `_nv013029rm` / `_nv013030rm`).
///
/// Defaults to [`Self::MissingOrInvalid`] so absent, skipped, or failed VBIOS evidence never
/// defaults to passive cooling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VbiosFanTableEvidence {
    /// Capture skipped/failed, `BIT 'P'` v2 absent/corrupt, structural parsing failed, or upstream
    /// table/policy validation failed (including unsupported or unrepresentable modes).
    #[default]
    MissingOrInvalid,
    /// Complete VBIOS image with a valid `BIT 'P'` v2 token whose slots `0x58` and `0x5c` passed
    /// structural parsing and upstream validation (explicitly absent/zero or valid v1.x tables).
    Verified,
}

/// Post-validation summary of decoded VBIOS `BIT 'P'` Fan Cooler (`0x58`) and Fan Policy (`0x5c`)
/// tables plus resolved Volta `SCI_FAN` status (`_nv027163rm` / `_nv013029rm` / `_nv013030rm`).
///
/// Policy slots (`active_policy_mask`) and cooler indices (`active_cooler_mask`,
/// `policy_target_cooler_mask`, `active_sci_fan_cooler_mask`) are distinct index spaces; callers
/// must mark unsupported/unrepresentable modes unrecognized or leave `evidence` unverified rather
/// than treating them as empty or fabricating target bits.
///
/// `Copy + Eq` lets session callers detect same-class mask changes directly; aggregate masks
/// cannot distinguish per-row swaps or parameter updates that preserve all four masks (such as two
/// policies swapping targets with an identical union), which require independent invalidation or a
/// fresh PMU generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VbiosFanTableSummary {
    /// Must be [`VbiosFanTableEvidence::Verified`] before accepting passive or active status.
    pub evidence: VbiosFanTableEvidence,
    /// Cooler-index mask of active Fan Cooler entries (types `1`/`2` in `_nv013029rm`, table `0x58`).
    pub active_cooler_mask: u32,
    /// `true` if any unrecognized or unrepresentable cooler entry appeared in table `0x58`.
    pub unrecognized_cooler_present: bool,
    /// Policy-slot mask of active Fan Policy entries (type `1` in `_nv013030rm`, table `0x5c`).
    pub active_policy_mask: u32,
    /// Cooler-index mask targeted by active Fan Policy entries in `active_policy_mask`.
    pub policy_target_cooler_mask: u32,
    /// `true` if any unrecognized, unrepresentable, or orphaned policy entry appeared in `0x5c`.
    pub unrecognized_policy_present: bool,
    /// Cooler-index mask of active coolers resolved to [`PwmSource::SciFan`].
    pub active_sci_fan_cooler_mask: u32,
}

/// VBIOS cooling classification derived from [`VbiosFanTableSummary`].
///
/// Defaults to [`Self::Unknown`] (fail-closed). Describes VBIOS table structure only; presence
/// alone never implies runtime cooling authority or PMU `FAN_LOAD` ownership (in stock 580.178.04
/// `_nv027163rm` sets `OBJFAN+0x139` during setup without implying a `FAN_LOAD` acknowledgement).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VbiosCoolingConfig {
    /// Missing, unvalidated, malformed, unrecognized, or mismatched fan tables.
    #[default]
    Unknown,
    /// Validated VBIOS explicitly declaring zero active coolers and zero active policies.
    ConfirmedPassive,
    /// Validated VBIOS with active coolers and policies; `sci_fan` is `true` only when an active
    /// [`PwmSource::SciFan`] cooler is directly targeted by an active Fan Policy.
    Active { sci_fan: bool },
}

impl VbiosCoolingConfig {
    /// Derives [`VbiosCoolingConfig`] fail-closed from a post-validation summary.
    ///
    /// Multi-policy masks are accepted here; stock `_nv013030rm`'s conditional single-policy count
    /// gate depends on board/RM flags outside this summary and belongs upstream before setting
    /// [`VbiosFanTableEvidence::Verified`].
    #[must_use]
    pub const fn from_summary(summary: VbiosFanTableSummary) -> Self {
        if !matches!(summary.evidence, VbiosFanTableEvidence::Verified)
            || summary.unrecognized_cooler_present
            || summary.unrecognized_policy_present
            || (summary.policy_target_cooler_mask & !summary.active_cooler_mask) != 0
            || (summary.active_sci_fan_cooler_mask & !summary.active_cooler_mask) != 0
            || (summary.active_policy_mask != 0) != (summary.policy_target_cooler_mask != 0)
            || summary.policy_target_cooler_mask.count_ones()
                > summary.active_policy_mask.count_ones()
        {
            return Self::Unknown;
        }
        match (
            summary.active_cooler_mask != 0,
            summary.active_policy_mask != 0,
        ) {
            (false, false) => Self::ConfirmedPassive,
            (true, true) => Self::Active {
                sci_fan: (summary.active_cooler_mask
                    & summary.policy_target_cooler_mask
                    & summary.active_sci_fan_cooler_mask)
                    != 0,
            },
            _ => Self::Unknown,
        }
    }
}

/// Stable identity of one GPU and one lifetime of its PMU queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuFanIdentity {
    pub gpu_id: u32,
    /// Must strictly increase on PMU reinitialization or device replacement when
    /// [`crate::gpu::pmu_fbq::Transport`] storage is reused across a
    /// [`crate::gpu::pmu_fbq::Transport::shut_down`] boundary.
    pub generation: u64,
}

/// Trusted device-binding provider for `RM_PMU_RPC_ID_FAN_LOAD`.
///
/// Callers supply a trusted provider that verifies `transport` belongs to its own live PMU
/// instance before returning `Some(identity)`, returning `None` for foreign or unverifiable
/// transports. Lookup must be side-effect free and remain stable throughout any call. Reusing the
/// same [`crate::gpu::pmu_fbq::Transport`] storage for a newer PMU lifetime or replacement GPU
/// requires both a [`crate::gpu::pmu_fbq::Transport::shut_down`] boundary (before
/// [`crate::gpu::pmu_fbq::Transport::receive_init`] reactivates the queue) and a strictly greater
/// [`PmuFanIdentity::generation`]; replacing the storage with [`crate::gpu::pmu_fbq::Transport::default`]
/// always mints a distinct transport instance ID.
pub trait PmuFanIo: crate::gpu::pmu_fbq::Io {
    fn pmu_fan_identity(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
    ) -> Option<PmuFanIdentity>;
}

/// GV100 cooling eligibility and autonomous PMU fan ownership handle (stock divergence SD-29).
///
/// Expresses host policy only: [`Self::cooling_confirmed`] passes only for
/// [`VbiosCoolingConfig::ConfirmedPassive`] (with no held PMU fan ownership) or
/// [`VbiosCoolingConfig::Active`] (`sci_fan: true`) with acknowledged autonomous
/// [`PmuFanOwnership::Loaded`] on a ready, non-failed [`crate::gpu::pmu_fbq::Transport`]. Missing
/// or unparsed fan tables stay fail-closed (`Unknown`), and teardown must issue `FAN_LOAD(false)`
/// whenever [`Self::requires_unload`] holds.
///
/// The handle stores only the verified transport instance ID and [`PmuFanIdentity`] and retains no
/// borrow of the transport or I/O provider, so other PMU clients (such as VOLT, scratch, and fixed
/// super-surface RPCs) share the transport freely between fan calls while peer handles for the
/// same GPU and generation share one authoritative private cooling record on
/// [`crate::gpu::pmu_fbq::Transport`]. Dropping the handle does not unload PMU fan ownership.
///
/// Limits:
/// - Aggregate [`VbiosFanTableSummary`] bitmasks cannot distinguish per-row swaps that preserve
///   all four masks; real topology replacement outside the summary requires independent
///   invalidation or a fresh PMU generation.
/// - [`Self::cooling_confirmed`], [`Self::requires_unload`], and [`Self::bars_direct_override`]
///   express host policy only. A later [`crate::gpu::pmu_fbq::PmuFanLoadReply::AckOk`] in either
///   direction does not retire an earlier timed-out/cancelled command and cannot establish
///   firmware execution order or physical cooling while an earlier opposite-direction request
///   remains unresolved; sequence cancellation evidence stays separate on
///   [`crate::gpu::pmu_fbq::Transport`].
///
/// ```compile_fail,E0599
/// use nv_rs_core::gpu::fan_cooler::Gv100CoolingSession;
/// use nv_rs_core::gpu::pmu_fbq::PmuFanLoadReply;
/// fn replay(session: &mut Gv100CoolingSession) {
///     session.record_load(PmuFanLoadReply::AckOk);
/// }
/// ```
///
/// ```compile_fail,E0308
/// use nv_rs_core::gpu::fan_cooler::{Gv100CoolingSession, PmuFanIo, VbiosCoolingConfig};
/// use nv_rs_core::gpu::pmu_fbq::Transport;
/// fn inject(session: &mut Gv100CoolingSession, transport: &mut Transport, io: &impl PmuFanIo) {
///     let _ = session.set_vbios(transport, io, VbiosCoolingConfig::Active { sci_fan: true });
/// }
/// ```
///
/// ```compile_fail
/// use nv_rs_core::gpu::pmu_fbq;
/// fn raw_builder() {
///     let _ = pmu_fbq::build_pmu_fan_load_rpc(true);
/// }
/// ```
///
/// ```compile_fail
/// use nv_rs_core::gpu::fan_cooler::{PmuFanIdentity, PmuFanIo};
/// use nv_rs_core::gpu::pmu_fbq::Transport;
/// fn bypass(transport: &mut Transport, io: &mut impl PmuFanIo) {
///     let id = PmuFanIdentity { gpu_id: 1, generation: 1 };
///     let _ = transport.execute_bound_fan_load(1, id, io, true);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Gv100CoolingSession {
    transport_id: u64,
    device: PmuFanIdentity,
}

impl Gv100CoolingSession {
    /// Bind a handle to a verified GPU, PMU generation, and transport instance without retaining
    /// either borrow. Commits the identity on `transport` immediately so stale providers cannot
    /// act before the first setter or RPC.
    pub fn new(transport: &mut crate::gpu::pmu_fbq::Transport, io: &impl PmuFanIo) -> Option<Self> {
        transport
            .bind_fan_session(io)
            .map(|(transport_id, device)| Self {
                transport_id,
                device,
            })
    }

    fn bound_state(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> Option<(VbiosCoolingConfig, PmuFanOwnership)> {
        transport.fan_cooling_snapshot(self.transport_id, self.device, io)
    }

    fn ownership_held_or_unbound(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> bool {
        self.ownership(transport, io)
            .is_none_or(PmuFanOwnership::is_held)
    }

    /// Executes `RM_PMU_RPC_ID_FAN_LOAD(true)` on the bound transport, atomically recording the
    /// ownership transition before returning the full diagnostic reply.
    pub fn load_pmu_fan(
        &mut self,
        transport: &mut crate::gpu::pmu_fbq::Transport,
        io: &mut impl PmuFanIo,
    ) -> crate::gpu::pmu_fbq::PmuFanLoadReply {
        transport.execute_bound_fan_load(self.transport_id, self.device, io, true)
    }

    /// Executes `RM_PMU_RPC_ID_FAN_LOAD(false)` on the bound transport and atomically records the
    /// ownership transition before returning. Only a confirmed `AckOk` releases ownership; any
    /// ambiguous published unload retains held ownership until acknowledged.
    pub fn unload_pmu_fan(
        &mut self,
        transport: &mut crate::gpu::pmu_fbq::Transport,
        io: &mut impl PmuFanIo,
    ) -> Result<(), u32> {
        match transport.execute_bound_fan_load(self.transport_id, self.device, io, false) {
            crate::gpu::pmu_fbq::PmuFanLoadReply::AckOk => Ok(()),
            crate::gpu::pmu_fbq::PmuFanLoadReply::Rejected(st)
            | crate::gpu::pmu_fbq::PmuFanLoadReply::Uncertain(st) => Err(st),
        }
    }

    pub fn vbios(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> VbiosCoolingConfig {
        self.bound_state(transport, io)
            .map_or(VbiosCoolingConfig::Unknown, |(vbios, _)| vbios)
    }

    pub fn ownership(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> Option<PmuFanOwnership> {
        self.bound_state(transport, io)
            .map(|(_, ownership)| ownership)
    }

    /// Updates the bound VBIOS fan summary and derives its classification through
    /// [`VbiosCoolingConfig::from_summary`] without clearing held PMU fan ownership.
    ///
    /// Any change in the represented [`VbiosFanTableSummary`] (including same-class SCI cooler
    /// retargets or policy/target mask changes) downgrades [`PmuFanOwnership::Loaded`] to
    /// [`PmuFanOwnership::LoadUncertain`] while preserving [`Self::requires_unload`] and
    /// [`Self::bars_direct_override`]. Repeating an identical summary on the same bound transport
    /// and generation is a no-op; switching back never resurrects an invalidated acknowledgement.
    ///
    /// Returns `Err(pmu_fbq::INVALID_STATE.0)` without mutating state if this handle is not
    /// currently bound to `(transport, io)`.
    pub fn set_vbios(
        &mut self,
        transport: &mut crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
        summary: VbiosFanTableSummary,
    ) -> Result<(), u32> {
        transport.set_bound_fan_vbios(self.transport_id, self.device, io, summary)
    }

    /// Host policy gate for GV100 cooling eligibility; does not establish firmware execution order
    /// or physical cooling while an earlier opposite-direction request remains unresolved.
    ///
    /// Confirmed passive boards pass whenever no PMU fan ownership is held, regardless of
    /// transport readiness or failure. Active SCI boards require `Loaded` ownership on a ready,
    /// non-failed transport (`transport.is_ready() && !transport.has_failed()`).
    pub fn cooling_confirmed(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> bool {
        let Some((vbios, ownership)) = self.bound_state(transport, io) else {
            return false;
        };
        match vbios {
            VbiosCoolingConfig::ConfirmedPassive => !ownership.is_held(),
            VbiosCoolingConfig::Active { sci_fan: true } => {
                matches!(ownership, PmuFanOwnership::Loaded)
                    && transport.is_ready()
                    && !transport.has_failed()
            }
            VbiosCoolingConfig::Unknown | VbiosCoolingConfig::Active { sci_fan: false } => false,
        }
    }

    /// Whether teardown must issue `RM_PMU_RPC_ID_FAN_LOAD(false)` (`_nv027074rm`).
    ///
    /// Fails closed (`true`) when this handle is not currently bound to `(transport, io)`.
    pub fn requires_unload(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> bool {
        self.ownership_held_or_unbound(transport, io)
    }

    /// Host policy gate for barring direct CPU BAR0 fan overrides while PMU fan ownership is
    /// active or uncertain (until `FAN_LOAD(false)` returns confirmed `AckOk`).
    ///
    /// Fails closed (`true`) when this handle is not currently bound to `(transport, io)`. Does
    /// not establish firmware execution order while an earlier cancelled request remains
    /// unresolved.
    pub fn bars_direct_override(
        &self,
        transport: &crate::gpu::pmu_fbq::Transport,
        io: &impl PmuFanIo,
    ) -> bool {
        self.ownership_held_or_unbound(transport, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockFanRegs {
        pwm0: u32,
        pwm1: u32,
        tach0: u32,
    }

    impl RegisterIo for MockFanRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_THERM_PWM0 => Ok(self.pwm0),
                NV_THERM_PWM1 => Ok(self.pwm1),
                NV_PMGR_TACH0 => Ok(self.tach0),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset == NV_THERM_PWM1 {
                self.pwm1 = value;
            }
            Ok(())
        }
    }

    #[test]
    fn fan_zero_rpm_hysteresis_pwm_and_tach_work() {
        let mut regs = MockFanRegs {
            pwm0: 1000,
            pwm1: 0,
            tach0: 1_620_000, // 2000 RPM
        };
        let mut fan = FanCoolerState::new();
        assert_eq!(fan.evaluate_curve(50), 0); // below 55C start threshold
        assert!(fan.evaluate_curve(60) >= 30); // spun up
        assert!(fan.evaluate_curve(50) >= 30); // hysteresis keeps spinning above 45C
        assert_eq!(fan.evaluate_curve(45), 0); // stops at <= 45C

        fan.mode = FanMode::ManualPercent(75);
        let pct = fan.evaluate_curve(40);
        assert_eq!(pct, 75);
        fan.apply_pwm_duty(&mut regs, pct).unwrap();
        assert_eq!(regs.pwm1, PWM1_SETTING_NEW_BIT | 750);
        assert_eq!(fan.read_tach_rpm(&mut regs).unwrap(), 2000);

        // Over-range max_duty_pct is clamped to 100%, and lost GPU reads fail cleanly.
        fan.mode = FanMode::AutoCurve;
        fan.max_duty_pct = 150;
        assert_eq!(fan.evaluate_curve(90), 100);
        regs.pwm0 = u32::MAX;
        regs.tach0 = u32::MAX;
        assert_eq!(fan.apply_pwm_duty(&mut regs, 50), Err(NvStatus(0x0f)));
        assert_eq!(fan.read_tach_rpm(&mut regs), Err(NvStatus(0x0f)));
    }

    #[test]
    fn shared_pwm_decodes_gm200_zero_rpm_and_active_duty() {
        // Physical MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232) idle Zero Frozr:
        // 0x200d8 = 0x0100_00d8 (active, period 216), 0x200dc = 0x0000_0000 (0% duty).
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, 0x0000_0000), Some(0));
        // 50% duty (108 / 216) -> 0x8000 (UFXP16_16), 100% (216 / 216) -> 0x10000.
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, 0x0000_006c), Some(0x8000));
        assert_eq!(
            read_live_pwm_fxp16(0x0100_00d8, 0x0000_00d8),
            Some(0x1_0000)
        );
        // Duty above period clamps to 100%.
        assert_eq!(
            read_live_pwm_fxp16(0x0100_00d8, 0x0000_01ff),
            Some(0x1_0000)
        );
        // Headless / inactive PWM (bit 24 clear), zero period, or PRI error yields None.
        assert_eq!(read_live_pwm_fxp16(0x0000_00d8, 0x0000_006c), None);
        assert_eq!(read_live_pwm_fxp16(0x0100_0000, 0x0000_0000), None);
        assert_eq!(read_live_pwm_fxp16(0xbadf_5040, 0x0000_0000), None);
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, u32::MAX), None);
    }

    #[test]
    fn sci_fan_pwm_decodes_inverted_non_inverted_and_gates() {
        // Quadro GV100 SCI_FAN active-low: period=1000 (0x3e8), raw duty=794 (0x31a)
        // -> logical duty = (1000 - 794) / 1000 = 20.6% -> ~0x34bc (rounds to 21%).
        let cfg0 = SCI_FAN_CFG0_ENABLE | SCI_FAN_CFG0_SHARING_ENABLE | 1000;
        let inv = read_live_sci_fan_pwm_fxp16(cfg0, 794, true).unwrap();
        assert_eq!(inv, 0x34bc);
        assert_eq!((inv * 100 + 0x8000) >> 16, 21);
        assert_eq!(fxp16_to_hwmon_pwm(inv), 53);

        // Non-inverted: raw duty 500 / 1000 = 50% (0x8000 -> hwmon pwm 128).
        let non_inv = read_live_sci_fan_pwm_fxp16(cfg0, 500, false).unwrap();
        assert_eq!(non_inv, 0x8000);
        assert_eq!(fxp16_to_hwmon_pwm(non_inv), 128);
        assert_eq!(fxp16_to_hwmon_pwm(0), 0);
        assert_eq!(fxp16_to_hwmon_pwm(0x1_0000), 255);
        assert_eq!(fxp16_to_hwmon_pwm(0x2_0000), 255);

        // Inverted 0 raw duty -> 100%; inverted >= period -> 0%.
        assert_eq!(read_live_sci_fan_pwm_fxp16(cfg0, 0, true), Some(0x1_0000));
        assert_eq!(read_live_sci_fan_pwm_fxp16(cfg0, 1000, true), Some(0));
        assert_eq!(read_live_sci_fan_pwm_fxp16(cfg0, 1500, true), Some(0));

        // Disabled (bit 27 clear), zero period, or bus errors yield None.
        assert_eq!(
            read_live_sci_fan_pwm_fxp16(SCI_FAN_CFG0_SHARING_ENABLE | 1000, 500, true),
            None
        );
        assert_eq!(
            read_live_sci_fan_pwm_fxp16(SCI_FAN_CFG0_ENABLE, 500, true),
            None
        );
        assert_eq!(read_live_sci_fan_pwm_fxp16(0xbadf_5040, 500, true), None);
        assert_eq!(read_live_sci_fan_pwm_fxp16(cfg0, u32::MAX, true), None);
    }
}

#[cfg(test)]
mod gv100_pwm_source_tests {
    use super::*;

    pub(super) struct RoSciBar0Io {
        pub(super) sci_val: Result<u32, NvStatus>,
        pub(super) other_val: Result<u32, NvStatus>,
        pub(super) sci_reads: u32,
        pub(super) other_reads: u32,
        pub(super) writes: u32,
    }

    impl RoSciBar0Io {
        pub(super) fn new(
            sci_val: Result<u32, NvStatus>,
            other_val: Result<u32, NvStatus>,
        ) -> Self {
            Self {
                sci_val,
                other_val,
                sci_reads: 0,
                other_reads: 0,
                writes: 0,
            }
        }
    }

    impl RegisterIo for RoSciBar0Io {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == NV_PGC6_SCI_FAN_CFG0 {
                self.sci_reads += 1;
                self.sci_val
            } else {
                self.other_reads += 1;
                self.other_val
            }
        }

        fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            Err(NvStatus(0x56))
        }
    }

    #[test]
    fn pwm_source_out_hw_enum_exhaustive_and_vid_exclusion() {
        const ACCEPTED: [(u8, PwmSource); 3] = [
            (0x59, PwmSource::PmgrFan),
            (0x5c, PwmSource::PmgrPwm),
            (0x5e, PwmSource::ThermPwm),
        ];
        for raw in 0u8..=u8::MAX {
            let expected = ACCEPTED
                .iter()
                .find_map(|&(code, src)| (code == raw).then_some(src));
            assert_eq!(
                PwmSource::from_out_hw_enum(raw),
                expected,
                "raw=0x{raw:02x}"
            );
        }
        // VID voltage-regulator PWM sources (`0x5d` -> 4, `0x57` -> 5) are excluded.
        assert_eq!(PwmSource::from_out_hw_enum(0x57), None);
        assert_eq!(PwmSource::from_out_hw_enum(0x5d), None);

        // Wire discriminants, clocks, masks, and MAXFAN flags (`[D]` 580.178.04).
        assert_eq!(PwmSource::PmgrFan as u8, 1);
        assert_eq!(PwmSource::PmgrPwm as u8, 2);
        assert_eq!(PwmSource::ThermPwm as u8, 3);
        assert_eq!(PwmSource::SciFan as u8, 10);

        assert!(!PwmSource::PmgrFan.is_sci_fan());
        assert!(!PwmSource::PmgrPwm.is_sci_fan());
        assert!(!PwmSource::ThermPwm.is_sci_fan());
        assert!(PwmSource::SciFan.is_sci_fan());

        assert!(!PwmSource::PmgrFan.supports_max_fan());
        assert!(!PwmSource::PmgrPwm.supports_max_fan());
        assert!(PwmSource::ThermPwm.supports_max_fan());
        assert!(PwmSource::SciFan.supports_max_fan());

        assert_eq!(PwmSource::PmgrFan.value_mask(), PMGR_PWM_VALUE_MASK);
        assert_eq!(PwmSource::PmgrPwm.value_mask(), PMGR_PWM_VALUE_MASK);
        assert_eq!(PwmSource::ThermPwm.value_mask(), 0x1fff);
        assert_eq!(PwmSource::SciFan.value_mask(), 0x1fff);

        assert_eq!(PwmSource::PmgrFan.pmu_pwm_clk_hz(), 108_000_000);
        assert_eq!(PwmSource::PmgrPwm.pmu_pwm_clk_hz(), 108_000_000);
        assert_eq!(PwmSource::ThermPwm.pmu_pwm_clk_hz(), 108_000_000);
        assert_eq!(PwmSource::SciFan.pmu_pwm_clk_hz(), 27_000_000);
    }

    #[test]
    fn pwm_source_pmu_raw_period_boundaries() {
        for src in [
            PwmSource::PmgrFan,
            PwmSource::PmgrPwm,
            PwmSource::ThermPwm,
            PwmSource::SciFan,
        ] {
            assert_eq!(src.pmu_raw_period(0), None);
            assert_eq!(src.pmu_raw_period(src.pmu_pwm_clk_hz()), Some(1));
            assert_eq!(src.pmu_raw_period(src.pmu_pwm_clk_hz() + 1), None);
            assert_eq!(src.pmu_raw_period(u32::MAX), None);
        }

        // Standard 25 kHz PWM frequency: 27 MHz -> 1080 ticks (SCI_FAN), 108 MHz -> 4320 ticks.
        assert_eq!(PwmSource::SciFan.pmu_raw_period(25_000), Some(1080));
        assert_eq!(PwmSource::ThermPwm.pmu_raw_period(25_000), Some(4320));
        assert_eq!(PwmSource::PmgrFan.pmu_raw_period(25_000), Some(4320));
        assert_eq!(PwmSource::PmgrPwm.pmu_raw_period(25_000), Some(4320));

        // Exact 13-bit (0x1fff = 8191) overflow boundaries:
        // SciFan: 27_000_000 / 3_296 = 8191 (ok), / 3_295 = 8194 (> 8191 -> None).
        assert_eq!(PwmSource::SciFan.pmu_raw_period(3_296), Some(0x1fff));
        assert_eq!(PwmSource::SciFan.pmu_raw_period(3_295), None);
        // ThermPwm: 108_000_000 / 13_184 = 8191 (ok), / 13_183 = 8192 (> 8191 -> None).
        assert_eq!(PwmSource::ThermPwm.pmu_raw_period(13_184), Some(0x1fff));
        assert_eq!(PwmSource::ThermPwm.pmu_raw_period(13_183), None);
        // PMGR (24-bit = 16_777_215): 108_000_000 / 7 = 15_428_571 (ok), / 6 = 18_000_000 (None).
        assert_eq!(PwmSource::PmgrFan.pmu_raw_period(7), Some(15_428_571));
        assert_eq!(PwmSource::PmgrFan.pmu_raw_period(6), None);
        assert_eq!(PwmSource::PmgrPwm.pmu_raw_period(7), Some(15_428_571));
        assert_eq!(PwmSource::PmgrPwm.pmu_raw_period(6), None);
    }

    #[test]
    fn sci_fan_cached_gpio_resolution_and_read_order() {
        // Static DCB precondition (`_nv051586rm`): strictly pin 16, off_enable == 1, on_enable == 1.
        for pin in [0u8, 15, 16, 17, 63, 64, 255] {
            for off_en in [0u8, 1, 2, 255] {
                for on_en in [0u8, 1, 2, 255] {
                    assert_eq!(
                        PwmSource::is_sci_fan_gpio_eligible(pin, off_en, on_en),
                        pin == SCI_FAN_GPIO_PIN && off_en == 1 && on_en == 1
                    );
                }
            }
        }

        // Failed outHwEnum lookup (`None`) and out-of-range pins (>= 64) perform zero BAR0 reads.
        let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE), Ok(0));
        assert_eq!(PwmSource::resolve_from_cached_gpio(&mut io, None), None);
        assert_eq!((io.sci_reads, io.other_reads, io.writes), (0, 0, 0));

        for pin in [64u8, 255] {
            let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE), Ok(0));
            assert_eq!(
                PwmSource::resolve_from_cached_gpio(
                    &mut io,
                    Some(CachedGpioPwmInput {
                        pin,
                        out_hw_enum: 0,
                        pin_enables: Some((1, 1)),
                    }),
                ),
                None
            );
            assert_eq!((io.sci_reads, io.other_reads, io.writes), (0, 0, 0));
        }

        // Non-zero cached selectors resolve without reading BAR0 (zero GPIO or SCI reads), even
        // when live BAR0 registers would return a conflicting selector (`0x00` or `0x59`).
        for (cached_sel, live_other, expected) in [
            (0x59, 0x00, Some(PwmSource::PmgrFan)),
            (0x5c, 0x59, Some(PwmSource::PmgrPwm)),
            (0x5e, 0x59, Some(PwmSource::ThermPwm)),
            // Cached VID (`0x57`, `0x5d`) and unknown (`0x01`, `0xff`) must never fall back to
            // live GPIO `0x00` / `SCI_FAN` or live `0x59`.
            (0x57, 0x00, None),
            (0x5d, 0x00, None),
            (0x01, 0x00, None),
            (0xff, 0x59, None),
        ] {
            let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE | 0x0438), Ok(live_other));
            assert_eq!(
                PwmSource::resolve_from_cached_gpio(
                    &mut io,
                    Some(CachedGpioPwmInput {
                        pin: SCI_FAN_GPIO_PIN,
                        out_hw_enum: cached_sel,
                        pin_enables: Some((1, 1)),
                    }),
                ),
                expected,
                "cached=0x{cached_sel:02x} live_other=0x{live_other:02x}"
            );
            assert_eq!((io.sci_reads, io.other_reads, io.writes), (0, 0, 0));
        }

        // Cached zero selector with missing/failed enable lookup (`pin_enables == None`) skips
        // `NV_PGC6_SCI_FAN_CFG0` (`_nv051586rm` `96db84..96dbee`): zero BAR0 reads, None.
        let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE | 0x0438), Ok(0x59));
        assert_eq!(
            PwmSource::resolve_from_cached_gpio(
                &mut io,
                Some(CachedGpioPwmInput {
                    pin: SCI_FAN_GPIO_PIN,
                    out_hw_enum: 0,
                    pin_enables: None,
                }),
            ),
            None
        );
        assert_eq!((io.sci_reads, io.other_reads, io.writes), (0, 0, 0));

        // Cached zero selector with successful enable lookup reads `NV_PGC6_SCI_FAN_CFG0` once
        // BEFORE checking pin == 16 and off_enable == on_enable == 1 (`_nv051586rm` `96db88..96dbb8`),
        // without ever reading live GPIO registers.
        for (pin, enables) in [
            (0u8, (1u8, 1u8)),
            (15, (1, 1)),
            (17, (1, 1)),
            (63, (1, 1)),
            (SCI_FAN_GPIO_PIN, (0, 1)),
            (SCI_FAN_GPIO_PIN, (1, 0)),
            (SCI_FAN_GPIO_PIN, (0, 0)),
            (SCI_FAN_GPIO_PIN, (2, 1)),
        ] {
            let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE | 0x0438), Ok(0x59));
            assert_eq!(
                PwmSource::resolve_from_cached_gpio(
                    &mut io,
                    Some(CachedGpioPwmInput {
                        pin,
                        out_hw_enum: 0,
                        pin_enables: Some(enables),
                    }),
                ),
                None,
                "pin={pin} enables={enables:?}"
            );
            assert_eq!((io.sci_reads, io.other_reads, io.writes), (1, 0, 0));
        }

        // Eligible pin 16 (`off_enable == 1`, `on_enable == 1`): requires bit 27 on a non-fault
        // word (`0xbadf_5040`, `0xbad0_0000`, and `u32::MAX` all have bit 27 set and must fail).
        for bad_sci in [
            Ok(0x0000_0438),
            Ok(0x07ff_ffff),
            Ok(0xbad0_0000),
            Ok(0xbadf_5040),
            Ok(u32::MAX),
            Err(NvStatus(0x0f)),
        ] {
            let mut io = RoSciBar0Io::new(bad_sci, Ok(0x59));
            assert_eq!(
                PwmSource::resolve_from_cached_gpio(
                    &mut io,
                    Some(CachedGpioPwmInput {
                        pin: SCI_FAN_GPIO_PIN,
                        out_hw_enum: 0,
                        pin_enables: Some((1, 1)),
                    }),
                ),
                None
            );
            assert_eq!((io.sci_reads, io.other_reads, io.writes), (1, 0, 0));
        }

        // Valid Volta SCI_FAN resolution (Quadro GV100 / TITAN V): cached zero selector is not
        // overridden by conflicting live GPIO (`0x59`), performs 1 SCI_FAN_CFG0 read, 0 writes.
        let mut io = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE | 0x0438), Ok(0x59));
        assert_eq!(
            PwmSource::resolve_from_cached_gpio(
                &mut io,
                Some(CachedGpioPwmInput {
                    pin: SCI_FAN_GPIO_PIN,
                    out_hw_enum: 0,
                    pin_enables: Some((1, 1)),
                }),
            ),
            Some(PwmSource::SciFan)
        );
        assert_eq!((io.sci_reads, io.other_reads, io.writes), (1, 0, 0));
    }
}

#[cfg(test)]
pub(super) const fn verified_summary(
    active_cooler_mask: u32,
    active_policy_mask: u32,
    policy_target_cooler_mask: u32,
    active_sci_fan_cooler_mask: u32,
) -> VbiosFanTableSummary {
    VbiosFanTableSummary {
        evidence: VbiosFanTableEvidence::Verified,
        active_cooler_mask,
        unrecognized_cooler_present: false,
        active_policy_mask,
        policy_target_cooler_mask,
        unrecognized_policy_present: false,
        active_sci_fan_cooler_mask,
    }
}

#[cfg(test)]
mod gv100_vbios_cooling_tests {
    use super::gv100_pwm_source_tests::RoSciBar0Io;
    use super::*;

    #[test]
    fn vbios_cooling_defaults_resolved_sci_and_boundaries() {
        // Unverified default fails closed to Unknown; verified explicit empty is ConfirmedPassive.
        let missing = VbiosFanTableSummary::default();
        let empty = verified_summary(0, 0, 0, 0);
        assert_eq!(missing.evidence, VbiosFanTableEvidence::MissingOrInvalid);
        assert_eq!(VbiosCoolingConfig::default(), VbiosCoolingConfig::Unknown);
        assert_eq!(
            VbiosCoolingConfig::from_summary(missing),
            VbiosCoolingConfig::Unknown
        );
        assert_eq!(
            VbiosCoolingConfig::from_summary(empty),
            VbiosCoolingConfig::ConfirmedPassive
        );
        assert_ne!(missing, empty);

        // Single resolved SCI_FAN example reusing existing cached-GPIO helper and RoSciBar0Io.
        let mut bar0 = RoSciBar0Io::new(Ok(SCI_FAN_CFG0_ENABLE | 0x438), Ok(0x59));
        let sci = PwmSource::resolve_from_cached_gpio(
            &mut bar0,
            Some(CachedGpioPwmInput {
                pin: SCI_FAN_GPIO_PIN,
                out_hw_enum: 0,
                pin_enables: Some((1, 1)),
            }),
        );
        let sci_mask = u32::from(sci.is_some_and(PwmSource::is_sci_fan)) << 1;
        assert_eq!(sci_mask, 0b10);
        assert_eq!(
            VbiosCoolingConfig::from_summary(verified_summary(0b11, 1 << 2, 0b10, sci_mask)),
            VbiosCoolingConfig::Active { sci_fan: true }
        );
        assert_eq!(
            VbiosCoolingConfig::from_summary(verified_summary(0b11, 1 << 2, 0b01, sci_mask)),
            VbiosCoolingConfig::Active { sci_fan: false }
        );

        // Sparse/high-bit masks (slot/cooler 31 and full u32::MAX) across distinct index spaces.
        for high in [
            verified_summary(1, 1 << 31, 1, 1),
            verified_summary(1 << 31, 1, 1 << 31, 1 << 31),
            verified_summary(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                VbiosCoolingConfig::from_summary(high),
                VbiosCoolingConfig::Active { sci_fan: true }
            );
        }

        // Beyond the 2-cooler sweep: 3-cooler policy count overflow and out-of-mask bit 2 target.
        assert_eq!(
            VbiosCoolingConfig::from_summary(verified_summary(0b111, 0b101, 0b111, 0b001)),
            VbiosCoolingConfig::Unknown
        );
        assert_eq!(
            VbiosCoolingConfig::from_summary(verified_summary(0b11, 0b001, 0b100, 0b10)),
            VbiosCoolingConfig::Unknown
        );

        // Same-class SCI retarget 0 -> 1 shares VbiosCoolingConfig but differs by summary Eq.
        let slot0 = verified_summary(0b01, 0b01, 0b01, 0b01);
        let slot1 = verified_summary(0b10, 0b01, 0b10, 0b10);
        assert_eq!(
            VbiosCoolingConfig::from_summary(slot0),
            VbiosCoolingConfig::Active { sci_fan: true }
        );
        assert_eq!(
            VbiosCoolingConfig::from_summary(slot1),
            VbiosCoolingConfig::Active { sci_fan: true }
        );
        assert_ne!(slot0, slot1);
    }

    #[test]
    fn vbios_cooling_exhaustive_2048_combinations_and_counts() {
        // Independent set-membership oracle over cooler slots {0, 1} and policy slots {0, 2}
        // (2 * 4 * 2 * 4 * 4 * 2 * 4 = 2,048 combinations) with exact variant counts.
        let expected_2x2 = |s: VbiosFanTableSummary| -> VbiosCoolingConfig {
            let has = |mask: u32, idx: u32| (mask >> idx) & 1 != 0;
            let coolers = [has(s.active_cooler_mask, 0), has(s.active_cooler_mask, 1)];
            let targets = [
                has(s.policy_target_cooler_mask, 0),
                has(s.policy_target_cooler_mask, 1),
            ];
            let sci = [
                has(s.active_sci_fan_cooler_mask, 0),
                has(s.active_sci_fan_cooler_mask, 1),
            ];
            let c_n = u8::from(coolers[0]) + u8::from(coolers[1]);
            let t_n = u8::from(targets[0]) + u8::from(targets[1]);
            let p_n =
                u8::from(has(s.active_policy_mask, 0)) + u8::from(has(s.active_policy_mask, 2));
            let valid = s.evidence == VbiosFanTableEvidence::Verified
                && !s.unrecognized_cooler_present
                && !s.unrecognized_policy_present
                && !(0..2).any(|i| (targets[i] || sci[i]) && !coolers[i])
                && (p_n == 0) == (t_n == 0)
                && t_n <= p_n;
            match (valid, c_n, p_n) {
                (true, 0, 0) => VbiosCoolingConfig::ConfirmedPassive,
                (true, 1.., 1..) => VbiosCoolingConfig::Active {
                    sci_fan: (0..2).any(|i| coolers[i] && targets[i] && sci[i]),
                },
                _ => VbiosCoolingConfig::Unknown,
            }
        };

        let mut counts = (0u32, 0u32, 0u32, 0u32);
        for verified in [false, true] {
            for active_cooler_mask in 0u32..4 {
                for unrecognized_cooler_present in [false, true] {
                    for active_policy_mask in [0u32, 0b001, 0b100, 0b101] {
                        for policy_target_cooler_mask in 0u32..4 {
                            for unrecognized_policy_present in [false, true] {
                                for active_sci_fan_cooler_mask in 0u32..4 {
                                    let summary = VbiosFanTableSummary {
                                        evidence: if verified {
                                            VbiosFanTableEvidence::Verified
                                        } else {
                                            VbiosFanTableEvidence::MissingOrInvalid
                                        },
                                        active_cooler_mask,
                                        unrecognized_cooler_present,
                                        active_policy_mask,
                                        policy_target_cooler_mask,
                                        unrecognized_policy_present,
                                        active_sci_fan_cooler_mask,
                                    };
                                    let actual = VbiosCoolingConfig::from_summary(summary);
                                    assert_eq!(
                                        actual,
                                        expected_2x2(summary),
                                        "summary={summary:?}"
                                    );
                                    match actual {
                                        VbiosCoolingConfig::ConfirmedPassive => counts.0 += 1,
                                        VbiosCoolingConfig::Active { sci_fan: true } => {
                                            counts.1 += 1;
                                        }
                                        VbiosCoolingConfig::Active { sci_fan: false } => {
                                            counts.2 += 1;
                                        }
                                        VbiosCoolingConfig::Unknown => counts.3 += 1,
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(counts.0 + counts.1 + counts.2 + counts.3, 2048);
        assert_eq!(counts, (1, 21, 19, 2007));
    }
}
