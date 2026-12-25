//! #136 (opt-in, `v100_pmu_power=1`): the nine PMU board-object groups the stock 580.178.04 RM sends
//! (PERF: VFE vars/equations, vpstates, pstates; PMGR: I2C devices, power equations,
//! sensors, devices, policies) before its PWR_DEVICE copy-out, built from the VBIOS.
//!
//! Evidence: [O] — every mapping was matched against one adapter-board V100-SXM2-16GB's
//! stock super-surface (read back through BAR2 after a stock 580.178.04 init, in a VFIO
//! VM) and its VBIOS, not REA-confirmed against `nv-kernel.o_binary`. On that card all nine
//! groups were byte-identical to stock; several fields are [O] constants (marked).
//! Classes 0x2a and 0x27 also have [A] host/Falcon traces and [O] matched stock
//! pre-SET captures for Tesla V100 PCIe and two Quadro GV100 VBIOS revisions.
//! [A]: the 0x27 header word 108000 is clock domain 0x17 in `_nv020519rm`.
//!
//! Also the twelve requests that send them (nine `BOARDOBJ_GRP_CMD` SETs, then the
//! PWR_DEVICE status copy-out stock sends to read power) and the copy-out's surface
//! region, so no recorded stock bytes are needed: see [`request_len`], [`request_byte`],
//! [`copy_out_byte`].
//!
//! Every VBIOS read is bounds-checked: a table this code does not understand yields
//! `None`, never a panic.

use super::fan_cooler::{
    VbiosFanTableEvidence, VbiosFanTableSummary, NV_PGC6_SCI_FAN_CFG0, THERM_MAX_FAN_EVENTS,
};
use super::pmu_volt::Gv100ThermDeviceClass;
use super::pmu_volt::{self, ThermChannelCalibration, THERM_CHANNEL_ENTRY_BYTES};
use super::rom_bit::{BitDirHeader, BitTokenId};
use super::rom_dcb::{self, DcbGpioEntry, DcbI2cEntry};
use crate::gpu::registers::RegisterIo;
use crate::le;
use nv_rs_abi::NvStatus;

/// One group as stock sends it: board-object class, super-surface offset of the group,
/// and the length of the region stock's command covers (zero-filled before writing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub class: u8,
    pub surface: u32,
    pub region: u32,
}

/// In stock command order (#1..#9 of the captured stream).
pub const GROUPS: [Group; 9] = [
    Group {
        class: 0x1c,
        surface: 0x1d_1130,
        region: 0x8410,
    },
    Group {
        class: 0x1b,
        surface: 0x1c_0200,
        region: 0x1_0f30,
    },
    Group {
        class: 0x19,
        surface: 0x1a_23b0,
        region: 0x1_de50,
    },
    Group {
        class: 0x1a,
        surface: 0x15_a2a0,
        region: 0x4_8110,
    },
    Group {
        class: 0x2a,
        surface: 0x01_b6e0,
        region: 0x210,
    },
    Group {
        class: 0x26,
        surface: 0x01_b0d0,
        region: 0x610,
    },
    Group {
        class: 0x27,
        surface: 0x01_32b0,
        region: 0x7e20,
    },
    Group {
        class: 0x28,
        surface: 0x02_03b0,
        region: 0x3240,
    },
    Group {
        class: 0x29,
        surface: 0x01_bcf0,
        region: 0x46c0,
    },
];

/// A CLK_PROG 1.0 MASTER_RATIO entry and its ROM-backed slave records.
#[derive(Debug)]
pub struct ClkProgMasterRatio<'a> {
    /// Source selector from flags[6:4] (PLL, ONE_SRC, NAFLL = 0, 1, 2).
    pub source: u8,
    pub max_mhz: u16,
    slaves: &'a [u8],
    slave_size: usize,
}

impl ClkProgMasterRatio<'_> {
    /// Stock 580.178.04 `_nv013018rm`/`_nv013019rm` unpack each `1b1w` slave record,
    /// retaining `record[0]` (domain index) and the low byte `record[1]` (ratio percent,
    /// ignoring `record[2]`); `_nv012735rm`/`_nv012738rm` scan from index 0 and take the
    /// first matching domain.
    pub fn slave_ratio_percent(&self, domain: u8) -> Option<u8> {
        self.slaves
            .chunks_exact(self.slave_size)
            .find(|record| record[0] == domain)
            .map(|record| record[1])
    }
}

/// Decode one CLK_PROG 1.0 MASTER_RATIO program by its zero-based index using the BIT 'C'
/// v2 clock programming pointer (`_nv059981rm` -> `_nv000187rm` -> `_nv013018rm`).
///
/// In @h4rm0n1c's nine-ROM GV100 corpus (#1316), program 4 is a 1912 MHz NAFLL master with
/// XBAR/SYS/NVD ratios of 95/93/90 percent across SKUs. In stock 580.178.04 `_nv013018rm`
/// (and `_nv013019rm` for shared fields), `flags[3:0]` is the entry type (`0` =
/// MASTER_RATIO), `flags[6:4]` is the clock source (`0..=2`), `flags[7]` is `bOCOVEnabled`
/// (valid `0` or `1`, masked out of `source`), base `max_mhz` is the full `u16` (only
/// `MASTER_TABLE` slave MHz is masked with `0x3fff`), and header bounds require
/// `version == 0x10`, `header >= 8`, `entry >= 5`, `slave >= 3`, `vf >= 2`, `vfs <= 3`.
pub fn parse_clk_prog_master_ratio(
    rom: &[u8],
    bit: u32,
    base: u32,
    expansion: u32,
    index: usize,
) -> Option<ClkProgMasterRatio<'_>> {
    use crate::gpu::rom_bit::{self, BitClockPtrs, BitTokenId};

    if !rom_bit::is_valid_bit_header_at(rom, bit as usize) {
        return None;
    }
    let token = rom_bit::find_bit_token(rom, bit, BitTokenId::Clock).ok()??;
    let BitClockPtrs::V2 {
        clock_programming_ptr,
        ..
    } = rom_bit::parse_bit_clock_ptrs(rom, &token).ok()?
    else {
        return None;
    };
    if clock_programming_ptr == 0 {
        return None;
    }
    let start = pmu_rom_offset(rom.len(), clock_programming_ptr, base, expansion)?;
    let table = rom.get(start..)?;
    let &[version, header, entry, count, slave, slaves, vf, vfs] = table.first_chunk()?;
    if version != 0x10 || header < 8 || entry < 5 || slave < 3 || vf < 2 || vfs > 3 {
        return None;
    }
    let slave_size = usize::from(slave);
    let slave_bytes = slave_size * usize::from(slaves);
    let stride = usize::from(entry) + slave_bytes + usize::from(vf) * usize::from(vfs);
    let record =
        rom_bit::table_entry_offset(table.len(), 0, header.into(), stride, count.into(), index)?;
    let flags = table[record];
    let source = (flags >> 4) & 7;
    if flags & 0xf != 0 || source > 2 {
        return None;
    }
    let first_slave = record + usize::from(entry);
    Some(ClkProgMasterRatio {
        source,
        max_mhz: crate::le::idx::u16(table, record + 1),
        slaves: &table[first_slave..first_slave + slave_bytes],
        slave_size,
    })
}

pub(super) fn pmu_rom_offset(len: usize, pointer: u32, base: u32, expansion: u32) -> Option<usize> {
    let p = if pointer <= base {
        pointer
    } else {
        pointer.checked_add(expansion)?
    } as usize;
    (p < len).then_some(p)
}

/// A VBIOS image with its BIT 'P' (v2) data located.
#[derive(Clone, Copy)]
pub struct Vbios<'a> {
    rom: &'a [u8],
    directory: BitDirHeader,
    /// Pointers above `base` (the legacy image length) live in the extended image: add
    /// `expansion` (`gr_level::vbios_expansion`; strict `>` as in `gr_level::vbios_overrides`).
    base: u32,
    expansion: u32,
}

impl<'a> Vbios<'a> {
    /// `bit`: offset of the BIT header (`rom_bit::locate`).
    pub fn new(rom: &'a [u8], bit: u32, base: u32, expansion: u32) -> Option<Self> {
        let directory =
            BitDirHeader::read_dimensions(&mut |at| rom.get(at).copied(), bit as usize)?;
        let vbios = Self {
            rom,
            directory,
            base,
            expansion,
        };
        vbios.perf_token(0)?;
        Some(vbios)
    }

    fn perf_token(&self, min_size: usize) -> Option<usize> {
        let (ptr, _) = self.directory.find_token(
            &mut |at| self.rom.get(at).copied(),
            self.rom.len(),
            (BitTokenId::Perf, 2),
            min_size,
        )?;
        Some(ptr)
    }

    fn b(&self, at: usize) -> Option<u8> {
        self.rom.get(at).copied()
    }
    fn u16(&self, at: usize) -> Option<u16> {
        Some(u16::from_le_bytes([self.b(at)?, self.b(at + 1)?]))
    }
    fn u32(&self, at: usize) -> Option<u32> {
        Some(u32::from_le_bytes([
            self.b(at)?,
            self.b(at + 1)?,
            self.b(at + 2)?,
            self.b(at + 3)?,
        ]))
    }
    fn remap(&self, pointer: u32) -> Option<usize> {
        pmu_rom_offset(self.rom.len(), pointer, self.base, self.expansion)
    }
    /// BIT 'P' table pointer at `slot` (byte offset into the 'P' data). A slot outside
    /// the token's declared data size is absent, not read from whatever follows it.
    fn table(&self, slot: usize) -> Option<usize> {
        self.table_with_min_size(slot, 0)
    }

    fn table_with_min_size(&self, slot: usize, min_size: usize) -> Option<usize> {
        let p = self.perf_token(min_size.max(slot.checked_add(4)?))?;
        self.remap(self.u32(p + slot)?)
    }

    /// Opens the GV100 thermal channels backed by internal GPU device 0.
    /// Requires the checked BIT directory and the 1.x device and extended
    /// channel tables. The adjustment table is optional.
    pub fn gv100_gpu_thermal_channels(&self) -> Option<Gv100GpuThermalChannels<'a>> {
        let (token, devices) = self.thermal_device_table()?;
        require_thermal_gpu_device0(&devices)?;
        Some(Gv100GpuThermalChannels(self.thermal_channel_tables(token)?))
    }

    /// Opens the checked host view for channel references to the four supported
    /// non-device-0 classes. All tables use the same authoritative BIT P token.
    #[cfg(not(target_os = "none"))]
    pub fn gv100_thermal_channel_references(&self) -> Option<Gv100ThermalChannelReferences<'a>> {
        let (token, devices) = self.thermal_device_table()?;
        Some(Gv100ThermalChannelReferences {
            devices: Gv100ThermalDeviceCandidates { devices },
            tables: self.thermal_channel_tables(token)?,
        })
    }

    fn thermal_channel_tables(&self, token: usize) -> Option<ThermChannelTables<'a>> {
        Some(ThermChannelTables {
            channels: self.p_v1_rows(token, 0x48, 9, 5)??,
            adjustments: self.p_v1_rows(token, 0x4c, 4, 5)?,
        })
    }

    /// Opens a host view of the four supported non-GPU THERM_DEVICE classes.
    /// Uses the full thermal BIT P v2 layout shared with the channel view.
    /// Only the device table is needed to inspect these ROM candidates.
    #[cfg(not(target_os = "none"))]
    pub fn gv100_thermal_device_candidates(&self) -> Option<Gv100ThermalDeviceCandidates<'a>> {
        let (_, devices) = self.thermal_device_table()?;
        Some(Gv100ThermalDeviceCandidates { devices })
    }

    /// Opens the v1 Fan Policy ROM table through the checked last BIT P v2
    /// token. The returned view describes candidates, not admitted policies.
    pub fn gv100_fan_policy_candidates(&self) -> Option<Gv100FanPolicyCandidates<'a>> {
        // _nv037435rm: the 24-dword layout first includes slot 0x5c.
        // Stock divergence SD-94: require the full admitted token and table.
        let token = self.checked_last_perf_token(0x60)?;
        self.fan_policy_candidates(token)
    }

    fn fan_policy_candidates(&self, token: usize) -> Option<Gv100FanPolicyCandidates<'a>> {
        let rows = self.p_v1_rows(token, 0x5c, 4, 33)??;
        Some(Gv100FanPolicyCandidates { rows })
    }

    /// The channel that the type-1 fan policies name (`_nv013030rm` reads it at
    /// `0x2b4968`) and its class-0x23 SET row, if GPU device 0 provides it.
    /// `None` when no policy names a channel, two policies name different ones,
    /// the channel is outside the driver's group, or a table is not valid
    /// (stock divergence SD-132).
    pub fn gv100_fan_policy_channel_row(&self) -> Option<(u8, [u8; THERM_CHANNEL_ENTRY_BYTES])> {
        let policies = self.gv100_fan_policy_candidates()?;
        // Every declared type-1 row counts, also one that `candidate_at` refuses or does not reach.
        let mut named = (policies.rows.iter())
            .filter(|row| Gv100FanPolicyCandidates::is_type_one(row))
            .filter_map(|row| row.get(53).copied().filter(|&channel| channel != 0xff));
        let channel = named.next()?;
        if usize::from(channel) >= pmu_volt::THERM_CHANNEL_SLOTS || named.any(|n| n != channel) {
            return None;
        }
        let mut row = [0; THERM_CHANNEL_ENTRY_BYTES];
        self.gv100_gpu_thermal_channels()?
            .write_group_slot(channel, &mut row)?
            .then_some((channel, row))
    }

    /// Resolves the cooler and any explicit thermal channel at their original
    /// ROM ordinals. A missing channel selector stays unspecified.
    /// This checks ROM references and mode compatibility for host inspection.
    /// Platform-dependent cooler setup and policy admission remain separate.
    #[cfg(not(target_os = "none"))]
    pub fn gv100_fan_policy_reference_at(&self, slot: u8) -> Option<Gv100FanPolicyReference> {
        self.resolve_fan_policy(slot)
            .map(|(reference, _)| reference)
    }

    fn resolve_fan_policy(&self, slot: u8) -> Option<(Gv100FanPolicyReference, &'a [u8])> {
        let token = self.checked_last_perf_token(0x60)?;
        let (policy, row) = self
            .fan_policy_candidates(token)?
            .candidate_with_row(slot)?;
        // The PROM check in nvml_ctrl.rs walks dword reads and returns an
        // aggregate. This slice needs a bounded row and its original ordinal.
        let coolers = self.p_v1_rows(token, 0x58, 4, 22)??;
        let cooler = coolers.at(usize::from(policy.cooler_slot))?;
        let cooler_class = cooler[0];
        // _nv013306rm asks the cooler for PWM (1) or RPM (2).
        // _nv027020rm supports PWM on type 1. _nv013267rm adds RPM on type 2.
        if !matches!(cooler_class, 1 | 2) || (!policy.use_pwm && cooler_class != 2) {
            return None;
        }
        let rpm_bounds = (le::idx::u16(cooler, 14), le::idx::u16(cooler, 16));
        if rpm_bounds.0 > rpm_bounds.1 || coolers.iter().len() > u32::BITS as usize {
            return None;
        }
        if let Some(channel) = policy.thermal_channel_slot {
            self.check_fan_policy_channel(token, channel)?;
        }
        Some((
            Gv100FanPolicyReference {
                policy,
                cooler_class,
                rpm_bounds,
            },
            row,
        ))
    }

    /// Encodes the class-0x17 type-1 row for the 54-byte v1 ROM layout.
    /// Requires an explicit, resolved thermal channel and no fan-stop power
    /// topology reference. A refusal leaves `out` untouched. The caller
    /// retains responsibility for platform-specific policy admission.
    pub fn write_gv100_fan_policy_set_row(
        &self,
        slot: u8,
        out: &mut [u8; GV100_FAN_POLICY_SET_ROW_BYTES],
    ) -> Option<()> {
        use crate::gpu::fan_cooler::policy_curve::{
            write_fan_policy_curve, FanPolicyCurvePoint, FAN_POLICY_CURVE_OFFSET,
        };
        use crate::le::idx;

        let (reference, row) = self.resolve_fan_policy(slot)?;
        let policy = reference.policy;
        let thermal_channel = policy.thermal_channel_slot?;
        if row.len() != 54 || row[49] != 0xff {
            return None;
        }

        // _nv017944rm clears the row before the policy callbacks write it.
        let mut encoded = [0; GV100_FAN_POLICY_SET_ROW_BYTES];
        let points = core::array::from_fn(|point| FanPolicyCurvePoint {
            temperature_q5: idx::u16(row, 21 + point * 4),
            pwm_percent: row[17 + point],
            rpm: idx::u16(row, 23 + point * 4),
        });
        write_fan_policy_curve(
            encoded[FAN_POLICY_CURVE_OFFSET..].first_chunk_mut()?,
            points,
        )?;

        // _nv027093rm and _nv027098rm serialize the parsed _nv013030rm fields.
        encoded[0] = row[0];
        encoded[0x05] = thermal_channel;
        encoded[0x06] = policy.cooler_slot;
        idx::put_u16(&mut encoded, 0x08, policy.sampling_period_ms);
        encoded[0x0d] = u8::from(policy.use_pwm);
        for (wire, rom) in [(0x10, 5), (0x14, 7), (0x18, 9), (0x58, 45)] {
            idx::put_u32(&mut encoded, wire, u32::from(idx::u16(row, rom)));
        }
        encoded[0x1c] = row[11];
        encoded[0x1d] = row[12];
        for (wire, rom) in [(0x20, 15), (0x24, 13), (0x48, 33), (0x4c, 35)] {
            idx::put_u32(&mut encoded, wire, u32::from(idx::u16(row, rom)) << 3);
        }
        encoded[0x44] = (row[1] >> 1) & 1;
        encoded[0x45] = (row[1] >> 2) & 1;
        idx::put_u32(&mut encoded, 0x50, idx::u32(row, 37));
        idx::put_u32(&mut encoded, 0x54, idx::u32(row, 41));
        idx::put_u32(&mut encoded, 0x5c, fan_hold_ticks(idx::u16(row, 47)));
        encoded[0x60] = row[49];
        idx::copy(out, &encoded);
        Some(())
    }

    /// Encodes a ROM-derived class-0x17 E32 host image for surface
    /// `[0x11060, 0x11e70)`. Both modes use the same checked ROM rows.
    /// Non-type-1 slots are holes. Empty groups or unencodable type-1
    /// slots leave `out` untouched. Platform admission is separate.
    #[cfg(not(target_os = "none"))]
    pub fn write_gv100_fan_policy_group_image(
        &self,
        mode: Gv100FanPolicyGroupMode,
        out: &mut [u8; GV100_FAN_POLICY_GROUP_BYTES],
    ) -> Option<()> {
        self.stage_gv100_fan_policy_group(mode, |at, bytes| {
            let at = (at - GV100_FAN_POLICY_GROUP.surface) as usize;
            le::idx::copy(out.get_mut(at..at + bytes.len())?, bytes);
            Some(())
        })
        .map(|_| ())
    }

    /// Stages the class-0x17 group through `sink`; see [`stage_fan_group`]. Call it only after
    /// a staged class-0x16 group (`_nv027163rm` `0x46de1b`). Slot and count rules: SD-119.
    pub fn stage_gv100_fan_policy_group(
        &self,
        mode: Gv100FanPolicyGroupMode,
        sink: impl FnMut(u32, &[u8]) -> Option<()>,
    ) -> Option<Gv100StagedFanGroup> {
        // _nv013292rm writes the ROM v1 byte. The group sent at close lacks it.
        stage_fan_group(
            GV100_FAN_POLICY_GROUP,
            u8::from(mode == Gv100FanPolicyGroupMode::InitialRomV1),
            &self.gv100_fan_policy_candidates()?.rows,
            Gv100FanPolicyCandidates::is_type_one,
            |slot, row| self.write_gv100_fan_policy_set_row(slot, row),
            sink,
        )
    }

    fn fan_cooler_rows(&self) -> Option<Option<RomRows<'a>>> {
        let token = self.checked_last_perf_token(0x60)?;
        let Some(rows) = self.p_v1_rows(token, 0x58, 4, 22)? else {
            return Some(None);
        };
        // A longer header has cooler roles and the +0x0c byte (SD-119).
        let table = self.remap(self.u32(token + 0x58)?)?;
        (*self.rom.get(table + 1)? == 4).then_some(Some(rows))
    }

    /// Reads the registers behind the cooler rows, once per open and after
    /// devinit. Keep the result: the close path stages the same group again.
    /// `Some(None)`: no coolers, so stock has no fan group (`_nv027043rm`, 0x56).
    pub fn read_gv100_fan_cooler_words(
        &self,
        io: &mut impl RegisterIo,
    ) -> Option<Option<Gv100FanCoolerWords>> {
        let hold = self.fan_cooler_rows()?.and_then(|rows| {
            let coolers = rows.iter().filter(|row| is_fan_cooler(row));
            coolers.map(|row| le::idx::u16(row, 20)).max()
        });
        Some(match hold {
            None => None,
            Some(hold_ms) => Some(Gv100FanCoolerWords {
                source: io.read32(NV_PGC6_SCI_FAN_CFG0).ok()?,
                events: super::fan_cooler::read_max_fan_event_mask(io, hold_ms)?,
            }),
        })
    }

    /// Stages the class-0x16 group through `sink`; see [`stage_fan_group`].
    /// The SET at close is the same: `_nv027043rm` gives both groups `_nv013262rm`.
    pub fn stage_gv100_fan_cooler_group(
        &self,
        mut words: Gv100FanCoolerWords,
        sink: impl FnMut(u32, &[u8]) -> Option<()>,
    ) -> Option<Gv100StagedFanGroup> {
        stage_fan_group(
            GV100_FAN_COOLER_GROUP,
            0,
            &self.fan_cooler_rows()??,
            is_fan_cooler,
            |slot, row| self.write_gv100_fan_cooler_set_row(slot, &mut words, row),
            sink,
        )
    }

    /// Encodes the class-0x16 type-2 row for the 26-byte v1 ROM layout, in the
    /// state stock sends before any simulation is set. `io` supplies the PWM
    /// source (`0x118f10`) and the `MAXFAN` event mask (`0x204b0`), so call it
    /// with [`Gv100FanCoolerWords`]: stock caches both at cooler init.
    ///
    /// Hardware basis: both words were read under stock on cards 04, 06 and
    /// 0c, and on 07, 08, 0d, 0e and 0f under this driver only. The ROMs of 0c
    /// and 0e have no type-2 row.
    ///
    /// A refusal leaves `out` untouched (stock divergence SD-119).
    pub fn write_gv100_fan_cooler_set_row(
        &self,
        slot: u8,
        io: &mut impl RegisterIo,
        out: &mut [u8; GV100_FAN_COOLER_SET_ROW_BYTES],
    ) -> Option<()> {
        use crate::gpu::dcb_gpio::{find_dcb41_gpio_by_func_with, find_dcb41_gpio_table_with};
        use crate::gpu::fan_cooler::{
            read_max_fan_event_mask, rom_percent_q16, CachedGpioPwmInput, PwmSource,
        };
        use crate::le::idx;

        if u32::from(slot) >= u32::BITS {
            return None;
        }
        let token = self.checked_last_perf_token(0x60)?;
        let coolers = self.p_v1_rows(token, 0x58, 4, 22)??;
        let row = coolers.at(usize::from(slot))?;
        let rpm = [idx::u16(row, 14), idx::u16(row, 16)];
        let hold_ms = idx::u16(row, 20);
        // The ROM checks of _nv027030rm, _nv027031rm and _nv013272rm: tach
        // rate, scale and gain, RPM and duty bounds, and a MAXFAN duty when
        // there is a hold. Length, equal bounds and floor duty (+22): SD-119.
        if row.len() != 26
            || row[0] != 2
            || row[5] == 0
            || idx::u32(row, 6) != 0x1000
            || idx::u16(row, 18) == 0
            || rpm[0] >= rpm[1]
            || row[2] >= row[3]
            || row[3] > 100
            || (hold_ms != 0 && !(1..=row[3]).contains(&row[23]))
            || row[22] != 0
        {
            return None;
        }

        let mut read = |at| self.b(at);
        let table = find_dcb41_gpio_table_with(self.rom.len(), &mut read)??;
        let mut gpio =
            |function| find_dcb41_gpio_by_func_with(table, self.rom.len(), function, &mut read);
        let tach = gpio(row[4])?;
        let pwm = gpio(row[10])?;
        let cached = CachedGpioPwmInput {
            pin: pwm.pin,
            out_hw_enum: pwm.out_hw_enum,
            pin_enables: Some((pwm.off_enable, pwm.on_enable)),
        };
        // _nv027035rm: the source, the period, then the mask.
        let source =
            PwmSource::resolve_from_cached_gpio(io, Some(cached)).filter(|s| s.is_sci_fan())?;
        let period = source.pmu_raw_period(idx::u32(row, 10) >> 8)?;
        let events = read_max_fan_event_mask(io, hold_ms)?;

        // _nv027017rm, _nv027018rm and _nv013266rm copy the cached fields into
        // a cleared row. The simulation fields 2c, 35, 40 and 44 stay zero.
        let mut encoded = [0; GV100_FAN_COOLER_SET_ROW_BYTES];
        encoded[0] = row[0];
        encoded[0x06] = 1; // The tach pin was found.
        encoded[0x07] = row[5];
        encoded[0x08] = tach.pin;
        encoded[0x34] = u8::from(pwm.active_low);
        for (wire, value) in [
            (0x0c, u32::from(rpm[0])),
            (0x10, u32::from(rpm[1])),
            (0x14, rom_percent_q16(row[2])),
            (0x18, rom_percent_q16(row[3])),
            (0x1c, period),
            (0x20, events),
            (0x24, rom_percent_q16(row[23])),
            (0x28, fan_hold_ticks(hold_ms)),
            (0x30, source as u32),
            (0x38, u32::from(idx::u16(row, 18))),
        ] {
            idx::put_u32(&mut encoded, wire, value);
        }
        idx::copy(out, &encoded);
        Some(())
    }

    /// Summarizes the Fan Cooler and Fan Policy tables for
    /// [`VbiosCoolingConfig::from_summary`](crate::gpu::fan_cooler::VbiosCoolingConfig::from_summary).
    /// A row counts as active only if its SET encoder accepts it, so an active
    /// cooler always has an `SCI_FAN` source. A table that cannot be read, or
    /// more than one policy, gives the unverified default.
    ///
    /// Two empty tables and a DCB `FAN_PWM` pin give the unverified default
    /// too: stock then drives that pin itself (`_nv027162rm` `0x461bb5`).
    ///
    /// Pass the [`Gv100FanCoolerWords`] that will stage the group, so that the
    /// class matches the staged rows. Nothing is read without a type-2 cooler row.
    pub fn gv100_fan_table_summary(&self, io: &mut impl RegisterIo) -> VbiosFanTableSummary {
        self.verified_fan_table_summary(io).unwrap_or_default()
    }

    fn verified_fan_table_summary(&self, io: &mut impl RegisterIo) -> Option<VbiosFanTableSummary> {
        // The logical GPIO function of DCB functions 0x09 and 0x7b.
        const FAN_PWM: u8 = 0x0a;
        // _nv000199rm (0x2b503b) and _nv000200rm (0x2b510b): a zero pointer
        // gives 0x56, which OBJFAN_INIT accepts as an empty group.
        let token = self.checked_last_perf_token(0x60)?;
        let coolers = self.fan_cooler_rows()?;
        let policies = self.p_v1_rows(token, 0x5c, 4, 33)?;

        let mut cooler = [0; GV100_FAN_COOLER_SET_ROW_BYTES];
        let (active_cooler_mask, unrecognized_cooler_present) =
            RomRows::fan_slots(coolers, |slot, _| {
                self.write_gv100_fan_cooler_set_row(slot, io, &mut cooler)
                    .is_some()
            });
        let mut policy = [0; GV100_FAN_POLICY_SET_ROW_BYTES];
        let mut policy_target_cooler_mask = 0;
        let (active_policy_mask, unrecognized_policy_present) =
            RomRows::fan_slots(policies, |slot, row| {
                let encoded = self.write_gv100_fan_policy_set_row(slot, &mut policy);
                if encoded.is_some() {
                    policy_target_cooler_mask |= 1 << row[2];
                }
                encoded.is_some()
            });
        // _nv013030rm (0x2b4a01..0x2b4a31) fails a second policy unless
        // OBJPMU+0x92b is set. _nv052503rm does not set it on GV100.
        if active_policy_mask.count_ones() > 1 {
            return None;
        }
        if active_cooler_mask | active_policy_mask == 0 {
            // Every row counts, also one with the skip flag, which stock
            // does not register (_nv059910rm 0x2b6e40).
            let pins = self.dcb_gpio_rows(self.pmgr_dcb()?)?;
            let logical = |pin: &[u8]| super::dcb_gpio::dcb_gpio_func_to_logical(pin[1]);
            if pins.iter().any(|pin| logical(pin) == Some(FAN_PWM)) {
                return None;
            }
        }
        Some(VbiosFanTableSummary {
            evidence: VbiosFanTableEvidence::Verified,
            active_cooler_mask,
            unrecognized_cooler_present,
            active_policy_mask,
            policy_target_cooler_mask,
            unrecognized_policy_present,
            active_sci_fan_cooler_mask: active_cooler_mask,
        })
    }

    fn check_fan_policy_channel(&self, token: usize, slot: u8) -> Option<()> {
        let devices = self.thermal_device_rows(token)?;
        let tables = self.thermal_channel_tables(token)?;
        if tables.channels.at(usize::from(slot))?[1] == 0 {
            require_thermal_gpu_device0(&devices)?;
            let (_, provider) = tables.gpu_channel_fields(slot)??;
            Gv100ThermDeviceClass::Gpu.provider_bounds(provider)?;
        } else {
            Gv100ThermalChannelReferences {
                devices: Gv100ThermalDeviceCandidates { devices },
                tables,
            }
            .reference_at(slot)?;
        }
        Some(())
    }

    fn thermal_device_table(&self) -> Option<(usize, RomRows<'a>)> {
        // The 18-dword layout omits both channel and adjustment pointers.
        let token = self.checked_last_perf_token(0x50)?;
        Some((token, self.thermal_device_rows(token)?))
    }

    fn thermal_device_rows(&self, token: usize) -> Option<RomRows<'a>> {
        self.p_v1_rows(token, 0x14, 4, 3)?
    }

    fn checked_last_perf_token(&self, min_size: usize) -> Option<usize> {
        let mut read = |at| self.rom.get(at).copied();
        let directory = self.directory.validate(&mut read, self.rom.len())?;
        // _nv037435rm stores table pointers only after a successful unpack.
        // Refuse an inadmissible final entry (SD-86/87).
        let (token, size) =
            directory.find_last_token(&mut read, self.rom.len(), (BitTokenId::Perf, 2))?;
        (size >= min_size).then_some(token)
    }

    fn p_v1_rows(
        &self,
        token: usize,
        slot: usize,
        min_header: usize,
        min_stride: usize,
    ) -> Option<Option<RomRows<'a>>> {
        let pointer = self.u32(token + slot)?;
        if pointer == 0 {
            return Some(None);
        }
        let table = self.rom.get(self.remap(pointer)?..)?;
        if table[0] & 0xf0 != 0x10 {
            return None;
        }
        // Stock divergences SD-106 and SD-94: require complete declared rows.
        RomRows::new(table, 3, 2, min_header, min_stride).map(Some)
    }

    fn pmgr_dcb(&self) -> Option<&'a [u8]> {
        let dcb = usize::from(self.u16(0x36)?);
        let header = self.rom.get(dcb..)?;
        let &[version, len] = header.first_chunk()?;
        // _nv000066rm and _nv000071rm: the 4.0–4.2 header uses 16-bit
        // table pointers. DCB 4.3 has a separate 32-bit layout.
        if dcb == 0
            || !(0x40..=0x42).contains(&version)
            || len < 23
            || le::get::u32(header, 6)? != rom_dcb::DCB_SIGNATURE
        {
            return None;
        }
        header.get(..usize::from(len))
    }

    fn dcb_i2c_devices(&self, dcb: &[u8]) -> Option<RomRows<'a>> {
        let table = self.dcb_table(dcb, 0x12)?;
        let rows = RomRows::new(table, 2, 3, 4, 4)?;
        (table[0] == 0x40).then_some(rows)
    }

    fn dcb_gpio_rows(&self, dcb: &[u8]) -> Option<RomRows<'a>> {
        let table = self.dcb_table(dcb, 0x0a)?;
        let rows = RomRows::new(table, 2, 3, 6, 5)?;
        (table[0] == 0x41).then_some(rows)
    }

    fn dcb_table(&self, dcb: &[u8], field: usize) -> Option<&'a [u8]> {
        let offset = usize::from(le::get::u16(dcb, field)?);
        if offset == 0 {
            return None;
        }
        self.rom.get(offset..)
    }
}

/// Initial fields of a GV100 fan policy at its original ROM ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100FanPolicyCandidate {
    pub cooler_slot: u8,
    /// An explicit thermal channel. The short formats and 0xff leave it open.
    pub thermal_channel_slot: Option<u8>,
    pub sampling_period_ms: u16,
    pub use_pwm: bool,
}

/// A host ROM policy together with its checked cooler class and RPM bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100FanPolicyReference {
    pub policy: Gv100FanPolicyCandidate,
    pub cooler_class: u8,
    pub rpm_bounds: (u16, u16),
}

/// Converts a ROM hold time in ms to the PMU's 1,024 ns ticks
/// (`_nv027018rm`, `_nv027098rm`).
fn fan_hold_ticks(hold_ms: u16) -> u32 {
    ((u64::from(hold_ms) * 1_000_000) >> 10) as u32
}

/// Size of one class-0x16 SET row.
pub const GV100_FAN_COOLER_SET_ROW_BYTES: usize = 0x50;

/// Size of one class-0x17 SET row.
pub const GV100_FAN_POLICY_SET_ROW_BYTES: usize = 0x70;

const FAN_SET_HEADER_BYTES: usize = 0x10;

/// Size of the class-0x17 E32 super-surface image.
pub const GV100_FAN_POLICY_GROUP_BYTES: usize =
    FAN_SET_HEADER_BYTES + u32::BITS as usize * GV100_FAN_POLICY_SET_ROW_BYTES;

/// Class 0x16 group (`_nv027043rm` `0x4631c0..0x4631ee`).
pub const GV100_FAN_COOLER_GROUP: Group = Group {
    class: 0x16,
    surface: 0x10650,
    region: 0xa10,
};

/// Class 0x17 group (`_nv027079rm` `0x467e9b..0x467ec0`).
pub const GV100_FAN_POLICY_GROUP: Group = Group {
    class: 0x17,
    surface: 0x11060,
    region: GV100_FAN_POLICY_GROUP_BYTES as u32,
};

/// The registers behind the cooler rows as read at open. Answers the row encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100FanCoolerWords {
    source: u32,
    events: u32,
}

impl Gv100FanCoolerWords {
    /// Words that every row we can encode accepts, to check the tables alone.
    pub const ASSUMED: Self = Self {
        source: 1 << 27,
        events: 1,
    };
}

impl RegisterIo for Gv100FanCoolerWords {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        match offset {
            NV_PGC6_SCI_FAN_CFG0 => Ok(self.source),
            THERM_MAX_FAN_EVENTS => Ok(self.events),
            _ => Err(NvStatus::NOT_SUPPORTED),
        }
    }

    fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

/// Proof that a sink took every write of the group. Only [`stage_fan_group`] makes one, so code
/// that sends a fan SET must ask for it and keep it with the surface that sink wrote to.
#[must_use]
pub struct Gv100StagedFanGroup(Group);

impl Gv100StagedFanGroup {
    pub fn group(&self) -> Group {
        self.0
    }

    /// Size of one row, which stock asks for as scratch memory with the SET
    /// (`_nv027043rm` `0x4631d4`, `_nv012207rm` `0x941d40`).
    pub fn row_bytes(&self) -> usize {
        (self.0.region as usize - FAN_SET_HEADER_BYTES) / u32::BITS as usize
    }
}

fn is_fan_cooler(row: &[u8]) -> bool {
    // _nv013029rm leaves a hole for other types.
    matches!(row[0], 1 | 2)
}

/// Writes one E32 fan group row by row: `sink` takes a super-surface offset and
/// the bytes, and gets every byte of the region once. Holes are written as
/// zeros, as stock clears the region first (`_nv017944rm`). `header_byte` is `+0x0c`.
/// The first pass only encodes: an empty group or a refused row leaves the
/// surface as it was. If `sink` fails, what it wrote so far stays in the
/// surface, the header last, and there is no proof to send with.
fn stage_fan_group<const ROW: usize>(
    group: Group,
    header_byte: u8,
    rows: &RomRows<'_>,
    is_object: impl Fn(&[u8]) -> bool,
    mut encode: impl FnMut(u8, &mut [u8; ROW]) -> Option<()>,
    mut sink: impl FnMut(u32, &[u8]) -> Option<()>,
) -> Option<Gv100StagedFanGroup> {
    let mut row = [0; ROW];
    let mut mask = 0u32;
    for (slot, rom) in rows.iter().enumerate() {
        if is_object(rom) {
            // Both encoders refuse slots outside the E32 window.
            encode(slot as u8, &mut row)?;
            mask |= 1 << slot;
        }
    }
    (mask != 0).then_some(())?;
    for slot in 0..u32::BITS {
        le::idx::zero(&mut row);
        if (mask >> slot) & 1 != 0 {
            encode(slot as u8, &mut row)?;
        }
        let at = FAN_SET_HEADER_BYTES + slot as usize * ROW;
        sink(group.surface + at as u32, &row)?;
    }
    let mut header = [0; FAN_SET_HEADER_BYTES];
    let span = e32_slot_span(mask) as u8;
    super::pmu_pmgr::write_boardobjgrp_e32_header(&mut header, group.class, span, mask);
    header[0x0c] = header_byte;
    sink(group.surface, &header)?;
    Some(Gv100StagedFanGroup(group))
}

/// Header mode for an image of the ROM-derived policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gv100FanPolicyGroupMode {
    InitialRomV1,
    RestoreRomV1,
}

pub struct Gv100FanPolicyCandidates<'a> {
    rows: RomRows<'a>,
}

impl<'a> Gv100FanPolicyCandidates<'a> {
    /// Returns a type-1 policy candidate in the E32 window. The referenced
    /// cooler and channel need independent resolution before use.
    pub fn candidate_at(&self, slot: u8) -> Option<Gv100FanPolicyCandidate> {
        self.candidate_with_row(slot)
            .map(|(candidate, _)| candidate)
    }

    fn candidate_with_row(&self, slot: u8) -> Option<(Gv100FanPolicyCandidate, &'a [u8])> {
        if u32::from(slot) >= u32::BITS {
            return None;
        }
        let row = self.rows.at(usize::from(slot))?;
        let &[_, flags, cooler_slot] = row.first_chunk()?;
        // _nv013030rm keeps type 1 and reads the channel byte only beyond 53.
        let sampling_period_ms = le::idx::u16(row, 3);
        let thermal_channel_slot = match row.get(53).copied() {
            None | Some(0xff) => None,
            Some(channel) if u32::from(channel) < u32::BITS => Some(channel),
            Some(_) => return None,
        };
        // _nv027115rm checks the cooler reference and nonzero sample period.
        if !Self::is_type_one(row) || u32::from(cooler_slot) >= u32::BITS || sampling_period_ms == 0
        {
            return None;
        }
        Some((
            Gv100FanPolicyCandidate {
                cooler_slot,
                thermal_channel_slot,
                sampling_period_ms,
                use_pwm: flags & 1 == 0,
            },
            row,
        ))
    }

    fn is_type_one(row: &[u8]) -> bool {
        // _nv013030rm skips other types without compacting the ROM ordinals.
        row[0] == 1
    }
}

/// A ROM candidate's RM device class and optional selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100ThermalDeviceCandidate {
    pub class: u8,
    pub selector: Option<u8>,
}

/// Checked host view of supported thermal device candidates by original ROM slot.
pub struct Gv100ThermalDeviceCandidates<'a> {
    devices: RomRows<'a>,
}

impl Gv100ThermalDeviceCandidates<'_> {
    /// Reads an E32 slot. Holes, GPU rows and unsupported classes are absent.
    /// A candidate describes the ROM and conveys no physical availability.
    pub fn candidate_at(&self, slot: u8) -> Option<Gv100ThermalDeviceCandidate> {
        self.resolve(slot).map(|(device, _)| device)
    }

    #[cfg(not(target_os = "none"))]
    fn rom_device_missing(&self, slot: u8) -> bool {
        // _nv013051rm leaves holes for out-of-table ordinals and kinds with
        // no mapped class (.rodata+0x4c4bd40). Mapped drop kinds need platform
        // evidence and count as present here (stock divergence SD-105).
        self.devices.at(usize::from(slot)).is_none_or(
            |row| !matches!(row[0], 1..=5 | 0x20..=0x21 | 0x40..=0x46 | 0x60 | 0x70..=0x73),
        )
    }

    fn resolve(&self, slot: u8) -> Option<(Gv100ThermalDeviceCandidate, Gv100ThermDeviceClass)> {
        use Gv100ThermDeviceClass::*;
        if u32::from(slot) >= u32::BITS {
            return None;
        }
        let &[kind, selector] = self.devices.at(usize::from(slot))?.first_chunk()?;
        // _nv013051rm maps the ROM class, preserves the ordinal and passes
        // byte 1 to selector-bearing constructors 0x02 and 0x10.
        let (class, selector, device_class) = match kind {
            0x02 => (0x02, Some(selector), I2cMax6649),
            0x03 => (0x03, None, GpuGpcCombined),
            0x70 => (0x10, Some(selector), GpuGpcSci),
            0x71 => (0x11, None, Hbm2Combined),
            _ => return None,
        };
        Some((
            Gv100ThermalDeviceCandidate { class, selector },
            device_class,
        ))
    }

    /// Encodes a single default descriptor after the caller admits its slot
    /// and candidate using independent evidence. An absent or declined slot
    /// returns `None` and leaves `out` untouched.
    pub fn write_admitted_slot(
        &self,
        slot: u8,
        admit: impl FnOnce(u8, Gv100ThermalDeviceCandidate) -> bool,
        out: &mut [u8; pmu_volt::THERM_DEVICE_ENTRY_BYTES],
    ) -> Option<()> {
        let candidate = self.candidate_at(slot)?;
        if !admit(slot, candidate) {
            return None;
        }
        pmu_volt::write_gv100_therm_device_default_entry(out, candidate.class, candidate.selector)
    }
}

/// A checked ROM channel reference with the original THERM_DEVICE slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100ThermalChannelReference {
    pub device_slot: u8,
    pub device: Gv100ThermalDeviceCandidate,
    pub provider: u8,
    pub channel_type: u8,
    /// Unscaled signed bounds in units of 1/256 degrees Celsius.
    pub provider_bounds: (i32, i32),
}

/// Host inspection of non-device-0 channels at their original ROM slots.
pub struct Gv100ThermalChannelReferences<'a> {
    devices: Gv100ThermalDeviceCandidates<'a>,
    tables: ThermChannelTables<'a>,
}

impl Gv100ThermalChannelReferences<'_> {
    /// Resolves a ROM reference in the E32 window. A valid reference says
    /// nothing about device admission, physical availability or usable readings.
    pub fn reference_at(&self, slot: u8) -> Option<Gv100ThermalChannelReference> {
        self.resolve(slot).map(|(reference, _)| reference)
    }

    fn resolve(&self, slot: u8) -> Option<(Gv100ThermalChannelReference, Gv100ThermDeviceClass)> {
        if u32::from(slot) >= u32::BITS {
            return None;
        }
        let &[class, device_slot, provider, flags] =
            self.tables.channels.at(usize::from(slot))?.first_chunk()?;
        if class != 1 || device_slot == 0 {
            return None;
        }
        let channel_type = thermal_channel_type(flags)?;
        let (device, device_class) = self.devices.resolve(device_slot)?;
        let reference = Gv100ThermalChannelReference {
            device_slot,
            device,
            provider,
            channel_type,
            provider_bounds: device_class.provider_bounds(provider)?,
        };
        Some((reference, device_class))
    }

    /// Encodes one row after independent caller admission of the resolved
    /// reference. Returns `None` on refusal and leaves `out` untouched.
    pub fn write_admitted_channel(
        &self,
        slot: u8,
        admit: impl FnOnce(u8, Gv100ThermalChannelReference) -> bool,
        out: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    ) -> Option<()> {
        let (reference, device_class) = self.resolve(slot)?;
        if !admit(slot, reference) {
            return None;
        }
        pmu_volt::write_gv100_therm_channel_device_entry_calibrated(
            out,
            reference.channel_type,
            reference.device_slot,
            device_class,
            reference.provider,
            self.tables.adjustment_at(slot),
        )
    }

    /// Encodes a checked host SET image, returning its initialized slot mask.
    /// `skip_missing_devices` is the caller's stock THERM +0x351 policy.
    /// Admission is required for each resolved non-device-0 channel. Mapped
    /// but unsupported devices cannot be skipped. A refusal leaves `out` intact.
    /// Admission is a host gate with no stock equivalent (stock divergence SD-105).
    #[cfg(not(target_os = "none"))]
    pub fn write_therm_channel_group_image(
        &self,
        skip_missing_devices: bool,
        mut admit: impl FnMut(u8, Gv100ThermalChannelReference) -> bool,
        out: &mut [u8; GV100_THERM_CHANNEL_GROUP_BYTES],
    ) -> Option<u32> {
        let mut image = [0; GV100_THERM_CHANNEL_GROUP_BYTES];
        let mask = self.tables.write_group_image(&mut image, |slot, dst| {
            let Some(row) = self.tables.channels.at(usize::from(slot)) else {
                return Some(false);
            };
            if row[0] != 1 {
                return Some(false);
            }
            let device_slot = row[1];
            if self.devices.rom_device_missing(device_slot) {
                return skip_missing_devices.then_some(false);
            }
            if device_slot == 0 {
                require_thermal_gpu_device0(&self.devices.devices)?;
                self.tables.write_gpu_channel(slot, dst)
            } else {
                self.write_admitted_channel(slot, &mut admit, dst)?;
                Some(true)
            }
        })?;
        le::idx::copy(out, &image);
        Some(mask)
    }
}

fn require_thermal_gpu_device0(devices: &RomRows<'_>) -> Option<()> {
    (devices.at(0)?[0] == 1).then_some(())
}

fn thermal_channel_type(flags: u8) -> Option<u8> {
    let channel_type = flags & 0xf;
    // _nv000263rm rejects type > 4 or target bit 7.
    (channel_type <= 4 && flags & 0x80 == 0).then_some(channel_type)
}

struct ThermChannelTables<'a> {
    channels: RomRows<'a>,
    adjustments: Option<RomRows<'a>>,
}

impl ThermChannelTables<'_> {
    fn gpu_channel_fields(&self, slot: u8) -> Option<Option<(u8, u8)>> {
        let Some(row) = self.channels.at(usize::from(slot)) else {
            return Some(None);
        };
        let &[class, device, provider, flags] = row.first_chunk()?;
        if class != 1 || device != 0 {
            return Some(None);
        }
        Some(Some((thermal_channel_type(flags)?, provider)))
    }

    fn write_gpu_channel(
        &self,
        slot: u8,
        out: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    ) -> Option<bool> {
        let Some((channel_type, provider)) = self.gpu_channel_fields(slot)? else {
            return Some(false);
        };
        pmu_volt::write_therm_channel_device_entry_calibrated(
            out,
            channel_type,
            provider,
            self.adjustment_at(slot),
        )?;
        Some(true)
    }

    fn adjustment_at(&self, slot: u8) -> Option<ThermChannelCalibration> {
        // _nv000261rm applies matching adjustment rows in ROM order.
        let row = self
            .adjustments
            .as_ref()?
            .iter()
            .rfind(|row| row[0] == slot)?;
        Some(ThermChannelCalibration {
            scaling: le::idx::u16(row, 1) as i16,
            offset_sw: le::idx::u16(row, 3) as i16,
        })
    }
}

/// Checked THERM_CHANNEL slot view for channels backed by GV100 GPU device 0.
pub struct Gv100GpuThermalChannels<'a>(ThermChannelTables<'a>);

impl Gv100GpuThermalChannels<'_> {
    /// Writes one SET row for its original ROM ordinal, which is also the PMU
    /// group slot. `Some(false)` denotes a hole or a channel outside this
    /// device-0 view. `None` denotes invalid channel metadata. Both leave
    /// the destination untouched.
    pub fn write_group_slot(
        &self,
        slot: u8,
        out: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    ) -> Option<bool> {
        self.0.write_gpu_channel(slot, out)
    }
}

#[cfg(not(target_os = "none"))]
const GV100_THERM_CHANNEL_GROUP_SLOTS: usize = 32;

/// Size of the class-0x23 SET header and its 32 sparse slots.
#[cfg(not(target_os = "none"))]
pub const GV100_THERM_CHANNEL_GROUP_BYTES: usize =
    pmu_volt::THERM_CHANNEL_HDR_BYTES + GV100_THERM_CHANNEL_GROUP_SLOTS * THERM_CHANNEL_ENTRY_BYTES;

/// Scratch bytes for the host device-0 projection header and its 32 sparse slots.
#[cfg(not(target_os = "none"))]
pub const GV100_THERM_CHANNEL_PROJECTION_BYTES: usize = GV100_THERM_CHANNEL_GROUP_BYTES;

#[cfg(not(target_os = "none"))]
impl Gv100GpuThermalChannels<'_> {
    /// Projects the checked device-0 rows in their original slots for offline
    /// inspection. Returns the initialized mask and leaves holes zeroed.
    ///
    /// The header describes only these rows. The SET serializer leaves the
    /// class-specific header tail zero even for the full group.
    ///
    /// Empty selections, malformed device-0 rows, and selected slots above 31
    /// return `None`. On failure the header remains zero and rows may be partial.
    pub fn write_device0_projection(
        &self,
        out: &mut [u8; GV100_THERM_CHANNEL_PROJECTION_BYTES],
    ) -> Option<u32> {
        self.0
            .write_group_image(out, |slot, row| self.write_group_slot(slot, row))
    }
}

#[cfg(not(target_os = "none"))]
impl ThermChannelTables<'_> {
    fn write_group_image(
        &self,
        out: &mut [u8; GV100_THERM_CHANNEL_GROUP_BYTES],
        mut write_slot: impl FnMut(u8, &mut [u8; THERM_CHANNEL_ENTRY_BYTES]) -> Option<bool>,
    ) -> Option<u32> {
        le::idx::zero(out);
        let (header, rows) =
            out.split_first_chunk_mut::<{ pmu_volt::THERM_CHANNEL_HDR_BYTES }>()?;

        // The checked ROM count is a byte. Falcon 0x8e9d..0x8eb0 and
        // 0x17a42..0x17a62 establish the 32-slot window for this layout.
        let mut overflow_row = [0; THERM_CHANNEL_ENTRY_BYTES];
        for slot in GV100_THERM_CHANNEL_GROUP_SLOTS..self.channels.iter().len() {
            if write_slot(slot as u8, &mut overflow_row)? {
                return None;
            }
        }

        let mut mask = 0;
        let (rows, _) = rows.as_chunks_mut::<THERM_CHANNEL_ENTRY_BYTES>();
        for (slot, row) in rows.iter_mut().enumerate() {
            if write_slot(slot as u8, row)? {
                mask |= 1 << slot;
            }
        }
        if mask == 0 {
            return None;
        }

        pmu_volt::write_therm_channel_grp_hdr(header, mask);
        header[1] = 1; // _nv000263rm requires v1 group tag 1, serialized by _nv017941rm.
        Some(mask)
    }
}

/// Bounds-checked byte writer over one group region.
struct Out<'s, S: FnMut(u32, u8)> {
    sink: &'s mut S,
    len: u32,
}
impl<S: FnMut(u32, u8)> Out<'_, S> {
    fn u8(&mut self, at: usize, v: u8) -> Option<()> {
        let at = u32::try_from(at).ok()?;
        if at >= self.len {
            return None;
        }
        (self.sink)(at, v);
        Some(())
    }
    fn u16(&mut self, at: usize, v: u16) -> Option<()> {
        let b = v.to_le_bytes();
        self.u8(at, b[0])?;
        self.u8(at + 1, b[1])
    }
    fn u32(&mut self, at: usize, v: u32) -> Option<()> {
        let b = v.to_le_bytes();
        let mut i = 0;
        while i < 4 {
            self.u8(at + i, b[i])?;
            i += 1;
        }
        Some(())
    }
    fn u64(&mut self, at: usize, v: u64) -> Option<()> {
        self.u32(at, v as u32)?;
        self.u32(at + 4, (v >> 32) as u32)
    }
    /// Copy `n` VBIOS bytes from `from` to `at`.
    fn copy(&mut self, at: usize, vb: &Vbios<'_>, from: usize, n: usize) -> Option<()> {
        let mut i = 0;
        while i < n {
            self.u8(at + i, vb.b(from + i)?)?;
            i += 1;
        }
        Some(())
    }
    fn e32_header(&mut self, class: u8, count: u16, mask: u32, byte6: u16) -> Option<()> {
        self.e32_header_at(0, class, count, mask, byte6)
    }
    fn e32_header_at(
        &mut self,
        at: usize,
        class: u8,
        count: u16,
        mask: u32,
        byte6: u16,
    ) -> Option<()> {
        self.u32(at, 0x01 | 0xff << 8 | u32::from(class) << 16)?;
        self.u16(at + 4, count)?;
        self.u16(at + 6, byte6)?;
        self.u32(at + 8, mask)
    }
    fn mask_bits(&mut self, at: usize, n: usize) -> Option<()> {
        let mut i = 0;
        while i < n {
            let byte = at + i / 8;
            let mut v = 0u8;
            let mut j = i;
            while j < n && j / 8 == i / 8 {
                v |= 1 << (j % 8);
                j += 1;
            }
            self.u8(byte, v)?;
            i = j;
        }
        Some(())
    }
}

/// Effective GV100 PMU sensor capabilities. An absent PMU is represented by
/// `None` at the encoder boundary. Stock `_nv052503rm` initializes both bytes
/// to one, and `_nv051512rm` independently checks the selected subclass byte.
#[derive(Clone, Copy)]
pub struct PmgrSensorSupport {
    pub ina3221: bool,
    pub sensor_4b: bool,
}

impl PmgrSensorSupport {
    pub const GV100: Self = Self {
        ina3221: true,
        sensor_4b: true,
    };

    fn allows(self, device_type: u8) -> bool {
        match device_type {
            0x4b => self.sensor_4b,
            0x4e => self.ina3221,
            _ => false,
        }
    }
}

/// Writes group `index` using initialized GV100 sensor capabilities, as
/// (offset within the group, byte) pairs. The
/// caller zero-fills `GROUPS[index].region` first; only fields are written. A byte may be
/// written more than once; the last write is the value. `None`: the VBIOS has a shape
/// this code does not handle (the region may then be partly written).
pub fn emit<S: FnMut(u32, u8)>(vb: &Vbios<'_>, index: usize, sink: &mut S) -> Option<()> {
    emit_with_pmgr_support(vb, Some(PmgrSensorSupport::GV100), index, sink)
}

/// Write a group using the active PMU's sensor support.
pub fn emit_with_pmgr_support<S: FnMut(u32, u8)>(
    vb: &Vbios<'_>,
    support: Option<PmgrSensorSupport>,
    index: usize,
    sink: &mut S,
) -> Option<()> {
    let g = GROUPS.get(index)?;
    let mut o = Out {
        sink,
        len: g.region,
    };
    match g.class {
        0x1c => pstate(vb, &mut o),
        0x1b => vpstate(vb, &mut o),
        0x19 => vfe_var(vb, &mut o),
        0x1a => vfe_equ(vb, &mut o),
        0x2a => i2c_dev(vb, &mut o),
        0x26 => pwr_equation(vb, &mut o),
        0x27 => pwr_sensor(vb, support?, &mut o),
        0x28 => pwr_device(vb, &mut o),
        0x29 => pwr_policy(vb, &mut o),
        _ => None,
    }
}

/// Preflight the same serializers and capabilities used during upload.
pub fn validate_groups(vb: &Vbios<'_>, support: Option<PmgrSensorSupport>) -> Result<(), u32> {
    for index in 0..GROUPS.len() {
        if emit_with_pmgr_support(vb, support, index, &mut |_, _| {}).is_none() {
            return Err(index as u32 + 1);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- VFE (P slot 0x20)

struct Vfe {
    at: usize,
    hdr: usize,
    var_sz: usize,
    var_n: usize,
    equ_sz: usize,
    equ_n: usize,
    /// Equations up to the first type-0 entry.
    ne: usize,
}

fn vfe(vb: &Vbios<'_>) -> Option<Vfe> {
    let at = vb.table(0x20)?;
    let mut v = Vfe {
        at,
        hdr: usize::from(vb.b(at + 1)?),
        var_sz: usize::from(vb.b(at + 2)?),
        var_n: usize::from(vb.b(at + 3)?),
        equ_sz: usize::from(vb.b(at + 4)?),
        equ_n: usize::from(vb.b(at + 5)?),
        ne: 0,
    };
    if v.var_sz < 22 || v.equ_sz < 24 || v.var_n > 16 {
        return None;
    }
    // [O] stock's count is every non-zero entry, and the serializers index entries
    // 0..count, which is only right for a table with no type-0 gaps (as on the reference
    // VBIOS). How stock lays out a sparse table is unknown, so refuse one. The dependency
    // masks are 64-bit.
    v.ne = contiguous_count(v.equ_n, |k| vb.b(v.equ(k)))?;
    if v.ne > 64 || contiguous_count(v.var_n, |k| vb.b(v.var(k))).is_none() {
        return None;
    }
    Some(v)
}
/// Number of leading non-zero type bytes among `n` entries; None if a non-zero entry
/// follows a zero one (a sparse table) or a read is out of bounds.
pub(super) fn contiguous_count(n: usize, ty: impl Fn(usize) -> Option<u8>) -> Option<usize> {
    let mut count = 0;
    let mut gap = false;
    let mut k = 0;
    while k < n {
        if ty(k)? == 0 {
            gap = true;
        } else if gap {
            return None;
        } else {
            count += 1;
        }
        k += 1;
    }
    Some(count)
}

impl Vfe {
    fn var(&self, i: usize) -> usize {
        self.at + self.hdr + i * self.var_sz
    }
    fn equ(&self, i: usize) -> usize {
        self.at + self.hdr + self.var_n * self.var_sz + i * self.equ_sz
    }
}

/// Variables reading variable x (types 5/6 read bytes 9 and 10), transitively, incl. x.
fn var_dependents(vb: &Vbios<'_>, f: &Vfe, x: usize) -> Option<u32> {
    let mut s = 1u32 << x;
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < f.var_n {
            let v = f.var(i);
            let t = vb.b(v)?;
            if s & (1 << i) == 0 && (t == 5 || t == 6) {
                let (a, b) = (u32::from(vb.b(v + 9)?), u32::from(vb.b(v + 10)?));
                if (a < 32 && s & (1 << a) != 0) || (b < 32 && s & (1 << b) != 0) {
                    s |= 1 << i;
                    changed = true;
                }
            }
            i += 1;
        }
    }
    Some(s)
}

/// A quadratic's `next` byte links a summed chain: the chain from i as a mask.
fn eq_chain(vb: &Vbios<'_>, f: &Vfe, mut i: usize) -> Option<u64> {
    let mut m = 0u64;
    while i < f.ne && m & (1 << i) == 0 {
        m |= 1 << i;
        let e = f.equ(i);
        let next = vb.b(e + 2)?;
        if vb.b(e)? == 1 && next != 0xff {
            i = usize::from(next);
        } else {
            break;
        }
    }
    Some(m)
}

/// Equations reading a variable of `vars` directly (types 1/3, byte 1), or a min/max/
/// compare whose referenced equation's chain contains one.
fn eq_dependents(vb: &Vbios<'_>, f: &Vfe, vars: u32) -> Option<u64> {
    let mut d = 0u64;
    let mut i = 0;
    while i < f.ne {
        let e = f.equ(i);
        let t = vb.b(e)?;
        let var = u32::from(vb.b(e + 1)?);
        if (t == 1 || t == 3) && var < 32 && vars & (1 << var) != 0 {
            d |= 1 << i;
        }
        i += 1;
    }
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < f.ne {
            let e = f.equ(i);
            let refs = match vb.b(e)? {
                2 => Some((vb.b(e + 11)?, vb.b(e + 12)?)),
                3 => Some((vb.b(e + 15)?, vb.b(e + 16)?)),
                _ => None,
            };
            if d & (1 << i) == 0 {
                if let Some((a, b)) = refs {
                    let mut hit = false;
                    for r in [usize::from(a), usize::from(b)] {
                        if r < f.ne && eq_chain(vb, f, r)? & d != 0 {
                            hit = true;
                        }
                    }
                    if hit {
                        d |= 1 << i;
                        changed = true;
                    }
                }
            }
            i += 1;
        }
    }
    Some(d)
}

/// GV100 fuse id -> (bitfield word = width << 8 | shift, register). [O] only the ids this
/// VBIOS uses; an unknown id refuses the group.
const FUSE: [(u8, u32, u32); 6] = [
    (0x07, 0x0b00, 0x214a8),
    (0x08, 0x0200, 0x214a0),
    (0x09, 0x0b00, 0x212d4),
    (0x0a, 0x0200, 0x214a4),
    (0x0e, 0x0300, 0x216ec),
    (0x0f, 0x0504, 0x216ec),
];

fn fuse(id: u8) -> Option<(u32, u32)> {
    let mut i = 0;
    while i < FUSE.len() {
        if FUSE[i].0 == id {
            return Some((FUSE[i].1, FUSE[i].2));
        }
        i += 1;
    }
    None
}

fn vfe_var<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let f = vfe(vb)?;
    const HDR: usize = 0x30;
    const STRIDE: usize = 0x1e0;
    let mut n = 0usize;
    let mut i = 0;
    while i < f.var_n {
        if vb.b(f.var(i))? != 0 {
            n += 1;
        }
        i += 1;
    }
    o.u32(0, 0x02 | 0xff << 8 | 0x19 << 16)?;
    o.u32(4, n as u32)?;
    o.mask_bits(8, n)?;
    o.u8(0x28, vb.b(f.at + 6)?)?;
    let mut i = 0;
    while i < f.var_n {
        let v = f.var(i);
        let t = vb.b(v)?;
        if t == 0 {
            i += 1;
            continue;
        }
        let e = HDR + i * STRIDE;
        let pmu_type = match t {
            0x02 => 9,
            0x03 => 8,
            0x04 => 7,
            0x05 => 2,
            0x06 => 3,
            _ => 0,
        };
        o.u32(e, pmu_type)?;
        o.copy(e + 4, vb, v + 1, 8)?;
        if t != 5 && t != 6 {
            let deps = var_dependents(vb, &f, i)?;
            o.u16(e + 0x0c, deps as u16)?;
            o.u64(e + 0x2c, eq_dependents(vb, &f, deps)?)?;
        }
        if t == 0x03 {
            o.u8(e + 0x13c, vb.b(v + 9)?)?;
            o.u32(e + 0x140, u32::from(vb.b(v + 10)?) << 5)?;
            o.u32(e + 0x144, u32::from(vb.b(v + 11)?) << 5)?;
            o.u32(e + 0x14c, 0x9600)?; // [O] constant, unexplained
        }
        if t == 0x05 || t == 0x06 {
            o.u8(e + 0x130, vb.b(v + 9)?)?;
            o.u8(e + 0x131, vb.b(v + 10)?)?;
        }
        if t == 0x04 {
            o.u16(e + 0x148, vb.u16(v + 13)?)?;
            o.u8(e + 0x14d, vb.b(v + 11)?)?;
            if vb.b(v + 12)? & 0x02 != 0 {
                o.u8(e + 0x144, 1)?;
                o.u8(e + 0x14c, 1)?;
            }
            o.u8(e + 0x14f, 1)?;
            o.u32(e + 0x154, vb.u32(v + 17)?)?;
            let (a, b) = (vb.b(v + 9)?, vb.b(v + 10)?);
            o.u8(e + 0x15c, a)?;
            o.u8(e + 0x15d, b)?;
            for (slot, id) in [(0x160usize, a), (0x1a0, b)] {
                let (word, reg) = fuse(id)?;
                o.u32(e + slot, 1)?;
                o.u32(e + slot + 4, 1)?;
                o.u32(e + slot + 8, word)?;
                o.u32(e + slot + 12, reg)?;
            }
        }
        i += 1;
    }
    Some(())
}

fn vfe_equ<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let f = vfe(vb)?;
    const HDR: usize = 0x110;
    const STRIDE: usize = 0x90;
    o.u32(0, 0x05 | 0xff << 8 | 0x1a << 16)?;
    o.u32(4, f.ne as u32)?; // count includes the unsent type-4 entries [O]
    let mut mask = [0u8; 8];
    let mut i = 0;
    while i < f.ne {
        let v = f.equ(i);
        let t = vb.b(v)?;
        let pmu_type = match t {
            0x01 => 3,
            0x02 => 2,
            0x03 => 1,
            _ => {
                i += 1;
                continue;
            }
        };
        mask[i / 8] |= 1 << (i % 8);
        let e = HDR + i * STRIDE;
        o.u32(e, pmu_type)?;
        o.u16(e + 4, u16::from(vb.b(v + 1)?))?;
        let next = vb.b(v + 2)?;
        o.u16(
            e + 6,
            if next == 0xff {
                0xffff
            } else {
                u16::from(next)
            },
        )?;
        o.u8(e + 8, vb.b(v + 23)?)?;
        o.copy(e + 0x0c, vb, v + 3, 8)?;
        match t {
            0x01 => o.copy(e + 0x18, vb, v + 11, 12)?,
            0x02 => {
                o.u8(e + 0x18, vb.b(v + 13)? & 1)?;
                o.u16(e + 0x1a, u16::from(vb.b(v + 11)?))?;
                o.u16(e + 0x1c, u16::from(vb.b(v + 12)?))?;
            }
            _ => {
                o.u8(e + 0x18, vb.b(v + 17)?)?;
                o.u16(e + 0x1a, u16::from(vb.b(v + 15)?))?;
                o.u16(e + 0x1c, u16::from(vb.b(v + 16)?))?;
                o.copy(e + 0x20, vb, v + 11, 4)?;
            }
        }
        i += 1;
    }
    let mut k = 0;
    while k < 8 {
        o.u8(8 + k, mask[k])?;
        k += 1;
    }
    Some(())
}

// ------------------------------------------------------------------- PERF

fn vpstate<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x38)?;
    const HDR: usize = 0x40;
    const STRIDE: usize = 0x110;
    let (hs, es, n, ss, sn) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
        usize::from(vb.b(t + 4)?),
        usize::from(vb.b(t + 5)?),
    );
    if ss < 4 || sn > 32 {
        return None;
    }
    o.u32(0, 0x02 | 0x03 << 8 | 0x1b << 16)?; // E255; byte 1 = 3 here [O]
    o.u32(4, n as u32)?;
    o.mask_bits(8, n)?;
    // [O] AMBIGUOUS named-vpstate array (16 x u8 at +0x28, 0xff = unset), see the tool.
    let mut k = 0;
    while k < 16 {
        let v = match k {
            0 => vb.b(t + 8)?,
            2 => vb.b(t + 7)?,
            15 => vb.b(t + 9)?,
            1 | 3 | 9 => vb.b(t + 6)?,
            _ => 0xff,
        };
        o.u8(0x28 + k, v)?;
        k += 1;
    }
    o.u8(0x38, n as u8)?;
    let mut rec = t + hs;
    let mut i = 0;
    while i < n {
        let e = HDR + i * STRIDE;
        o.u32(e, 3)?;
        let mut mask = 0u32;
        let mut d = 0;
        while d < sn {
            let sub = vb.u32(rec + es + d * ss)?;
            if sub != 0 {
                mask |= 1 << d;
                let (f, lo) = (sub & 0xfff, (sub >> 14) & 0x7ff);
                o.u32(e + 0x0c + d * 8, lo << 16 | f)?;
                o.u32(e + 0x10 + d * 8, f << 16 | f)?;
            }
            d += 1;
        }
        o.u32(e + 8, mask)?;
        rec += es + ss * sn;
        i += 1;
    }
    Some(())
}

fn pstate<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x00)?;
    const HDR: usize = 0x10;
    const STRIDE: usize = 0x420;
    let (hs, bs, n, ss, sn) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
        usize::from(vb.b(t + 4)?),
        usize::from(vb.b(t + 5)?),
    );
    // Each sub-entry takes 12 bytes from +0x14 of its record: refuse a count that would
    // spill into the next record (the group-wide bounds check would not catch it).
    if bs < 3 || ss < 6 || n > 32 || 0x14 + sn * 12 > STRIDE {
        return None;
    }
    o.u32(0, 0x01 | 0x04 << 8 | 0x1c << 16)?; // E32; byte 1 = 4 here [O]
    o.u32(4, n as u32)?;
    let (mut mask, mut count, mut last) = (0u32, 0u8, 0xffu8);
    let mut rec = t + hs;
    let mut i = 0;
    while i < n {
        if vb.b(rec)? != 0xff {
            mask |= 1 << i;
            count += 1;
            last = i as u8;
            let e = HDR + i * STRIDE;
            o.u32(e, 3)?; // [O] type
            o.u32(e + 4, u32::from(vb.b(rec + 2)?))?;
            o.u32(e + 8, 0x480)?; // [O] constant, unexplained
            o.u32(e + 0x0c, 1)?; // [O] constant
            let mut d = 0;
            while d < sn {
                let sb = rec + bs + d * ss;
                let nom = u32::from(vb.u16(sb)?);
                let mm = vb.u32(sb + 2)?;
                if nom != 0 || mm != 0 {
                    let (lo, hi) = (mm & 0x3fff, (mm >> 14) & 0x3fff);
                    let k = if d < 8 { 1000 } else { 1 }; // [O] domain 8 is not a clock
                    o.u32(e + 0x14 + d * 12, nom * k)?;
                    o.u32(e + 0x18 + d * 12, lo * k)?;
                    o.u32(e + 0x1c + d * 12, hi * k)?;
                }
                d += 1;
            }
        }
        rec += bs + ss * sn;
        i += 1;
    }
    o.u32(8, mask)?;
    o.u8(0x0c, sn as u8)?;
    o.u8(0x0d, last)?; // [O] index of the (last) valid pstate
    o.u8(0x0e, count)
}

// ------------------------------------------------------------------- PMGR

/// Bounds-check the entire declared table before interpreting individual rows.
struct RomRows<'a> {
    bytes: &'a [u8],
    stride: usize,
}

impl<'a> RomRows<'a> {
    fn new(
        table: &'a [u8],
        count_field: usize,
        stride_field: usize,
        min_header: usize,
        min_stride: usize,
    ) -> Option<Self> {
        let header = usize::from(*table.get(1)?);
        let count = usize::from(*table.get(count_field)?);
        let stride = usize::from(*table.get(stride_field)?);
        if header < min_header || stride < min_stride {
            return None;
        }
        Some(Self {
            bytes: table.get(header..header + count * stride)?,
            stride,
        })
    }

    fn iter(&self) -> core::slice::ChunksExact<'a, u8> {
        self.bytes.chunks_exact(self.stride)
    }

    fn at(&self, index: usize) -> Option<&'a [u8]> {
        let start = index * self.stride;
        self.bytes.get(start..start + self.stride)
    }

    /// Returns the slots `admit` accepts and whether it refused any. Type 0 is
    /// a hole. Stock skips every other unknown type too (stock divergence
    /// SD-144). `admit` must refuse slots above 31, as the SET encoders do.
    fn fan_slots(rows: Option<Self>, mut admit: impl FnMut(u8, &[u8]) -> bool) -> (u32, bool) {
        let (mut mask, mut refused) = (0, false);
        for (slot, row) in rows.iter().flat_map(Self::iter).enumerate() {
            if row[0] == 0 {
                continue;
            }
            if admit(slot as u8, row) {
                mask |= 1 << slot;
            } else {
                refused = true;
            }
        }
        (mask, refused)
    }
}

/// _nv060134rm skips these DCB rows before insertion into PMGR+0x2e0.
fn i2c_host_slot(row: &[u8]) -> bool {
    !matches!(row[0], 0xa1 | 0xd0 | 0xd2 | 0xd3 | 0xff)
}

/// _nv051508rm subclasses that set object +0x5d. _nv015177rm copies
/// these host slot bits into PMGR+0x580 for _nv036642rm.
fn i2c_pmu_device(device_type: u8) -> bool {
    matches!(
        device_type,
        0x01 | 0x02 | 0x0c..=0x0e | 0x45 | 0x4b..=0x4e | 0x55
            | 0x91 | 0x92 | 0xb0 | 0xb1
    )
}

/// _nv015175rm/_nv036682rm resolve the logical CCB slot to a physical I2C
/// port. _nv015176rm builds the transaction config from its speed.
/// The default GV100 I2C configuration is used (stock divergence SD-54).
fn i2c_pmu_port(ccb: &RomRows<'_>, slot: u8) -> Option<(u8, u32)> {
    if slot >= 15 {
        return None;
    }
    let row = ccb.at(usize::from(slot))?;
    let bus = DcbI2cEntry::decode_v41(le::idx::u32(row, 0));
    let port = bus.pmgr_i2c_port()?;
    let config = match bus.bus_speed_khz(true, true) {
        0..=199 => 0x628,
        200..=299 => 0x828,
        300..=399 => 0xa28,
        _ => 0xc28,
    };
    Some((port, config))
}

fn i2c_dev<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let dcb = vb.pmgr_dcb()?;
    let devices = vb.dcb_i2c_devices(dcb)?;
    let ccb_table = vb.dcb_table(dcb, 4)?;
    let ccb = RomRows::new(ccb_table, 2, 3, 6, 4)?;
    if ccb_table[0] != 0x41 {
        return None;
    }
    // _nv059935rm unpacks the CCB 4.1 primary and secondary index bytes.
    let primary = ccb_table[4];
    let secondary = ccb_table[5];
    let (mut slots, mut mask) = (0, 0u32);
    for (i, row) in devices.iter().enumerate() {
        if !i2c_host_slot(row) {
            continue;
        }
        if i >= 32 {
            return None;
        }
        slots = (i + 1) as u16;
        let device_type = row[0];
        if !i2c_pmu_device(device_type) {
            continue;
        }
        let slot = if row[2] & 0x10 == 0 {
            primary
        } else {
            secondary
        };
        let (port, config) = i2c_pmu_port(&ccb, slot)?;
        let e = 0x10 + i * 0x10;
        o.u8(e, device_type)?;
        o.u8(e + 5, i as u8)?;
        o.u16(e + 6, u16::from(row[1]))?;
        o.u32(e + 8, config)?;
        o.u8(e + 0x0c, port)?;
        mask |= 1 << i;
    }
    o.e32_header(0x2a, slots, mask, 2) // _nv017934rm sets +6 bit 1 for a supplied mask.
}

fn pwr_equation<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x40)?;
    let volt = vb.table(0x6c)?;
    let vmax = vb.u32(volt + usize::from(vb.b(volt + 1)?) + 12)?; // [O] volt device 0 max uV
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if es < 25 || n > 32 {
        return None;
    }
    let mut mask = 0u32;
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        let ty = vb.b(v)?;
        if ty != 0 {
            mask |= 1 << i;
            let e = 0x10 + i * 0x30;
            o.u32(e, u32::from(ty) - 1)?;
            match ty {
                0x05 => {
                    o.copy(e + 6, vb, v + 1, 4)?;
                    o.copy(e + 0x0c, vb, v + 5, 20)?;
                }
                0x06 => o.copy(e + 8, vb, v + 5, 4)?,
                0x07 => {
                    o.copy(e + 8, vb, v + 5, 8)?;
                    o.u32(e + 0x10, u32::from(vb.u16(v + 13)?))?;
                    o.u32(e + 0x14, u32::from(vb.u16(v + 15)?))?;
                    o.copy(e + 0x18, vb, v + 17, 4)?;
                    o.u32(e + 0x1c, vmax)?;
                }
                _ => {}
            }
        }
        i += 1;
    }
    o.e32_header(0x26, mask.count_ones() as u16, mask, 0)
}

/// Refuse duplicate pins in primary ROM routes (stock divergence SD-54 and SD-75).
fn visit_pmgr_gpio(
    rows: &RomRows<'_>,
    mut visit: impl FnMut(DcbGpioEntry, u64, &[u8]) -> Option<()>,
) -> Option<()> {
    let mut seen = 0u64;
    for row in rows.iter() {
        let Some(gpio) = DcbGpioEntry::decode_v41(le::idx::u32(row, 0), u16::from(row[4])) else {
            continue;
        };
        let Some(pin) = 1u64.checked_shl(u32::from(gpio.pin)) else {
            continue;
        };
        if seen & pin != 0 {
            return None;
        }
        seen |= pin;
        visit(gpio, pin, row)?;
    }
    Some(())
}

/// _nv059375rm searches effective GPIO routes in event order and checks
/// both the unique event pin and the first pin in the function's reverse map.
#[inline(never)]
fn pwr_sensor_gpio_event(vb: &Vbios<'_>, dcb: &[u8], selector: u8) -> Option<u32> {
    let function = rom_dcb::primary_gpio_function(selector);
    if function == 0 || le::idx::u16(dcb, 0x0a) == 0 {
        return Some(0);
    }
    // Replay the primary DCB 4.1 routes (stock divergence SD-54).
    let rows = vb.dcb_gpio_rows(dcb)?;
    let mut reverse = 0u64;
    let mut event_pins = [0u64; 4];
    visit_pmgr_gpio(&rows, |gpio, pin, row| {
        if rom_dcb::primary_gpio_function(gpio.function) == function {
            reverse |= pin;
        }
        // GV100 GPIO HAL classifies direct DCB routes after pin setup
        // (_nv029998rm and the other slot +0x2a0 implementations).
        match row[3] & 0x1f {
            0x16 => event_pins[0] |= pin, // 0x200
            0x17 => event_pins[1] |= pin, // 0x1000
            0x08 => event_pins[2] |= pin, // 0x40000
            0x13 => event_pins[3] |= pin, // 0x80000
            _ => {}
        }
        Some(())
    })?;
    let first = reverse.isolate_lowest_one();
    for (pins, mask) in event_pins.into_iter().zip([2, 4, 0x8000, 0x10000]) {
        if pins != 0 && pins == first {
            return Some(mask);
        }
    }
    Some(0)
}

fn pwr_sensor_class(raw_type: u8) -> u8 {
    raw_type & 0x0f
}

fn pwr_sensor<S: FnMut(u32, u8)>(
    vb: &Vbios<'_>,
    support: PmgrSensorSupport,
    o: &mut Out<'_, S>,
) -> Option<()> {
    let t = vb.table(0x28)?;
    let table = vb.rom.get(t..)?;
    let rows = RomRows::new(table, 3, 2, 4, 13)?;
    // _nv000252rm dispatches by major version. This encodes the v2
    // 1b3d, 1b4d and 1b5d families (stock divergence SD-54).
    if t == 0 || table[0] & 0xf0 != 0x20 || rows.stride > 44 || rows.iter().len() > 32 {
        return None;
    }
    let dcb = vb.pmgr_dcb()?;
    let devices = vb.dcb_i2c_devices(dcb)?;
    let mut mask = 0u32;
    for (i, row) in rows.iter().enumerate() {
        let e = 0x20 + i * 0x3f0;
        match pwr_sensor_class(row[0]) {
            0 => continue,
            1 => {
                let index = row[1];
                let device = devices.at(usize::from(index))?;
                let device_type = device[0];
                // _nv013043rm resolves the original host slot, then
                // _nv051512rm requires the PMU object and its feature byte.
                if index >= 32 || !i2c_host_slot(device) || !support.allows(device_type) {
                    return None;
                }
                let event_mask = if device_type == 0x4e {
                    // Short v2 descriptors leave the selector's dword zeroed.
                    let selector = if row.len() >= 17 { row[15] } else { 0 };
                    pwr_sensor_gpio_event(vb, dcb, selector)?
                } else {
                    0
                };
                // All admission and row bounds checks precede the first sink write.
                o.u8(e, device_type)?;
                o.u32(e + 4, 0x1000)?;
                o.u8(e + 0x0c, index)?;
                if device_type == 0x4b {
                    // _nv015504rm: u32, u8, u8, u16 from the first two dwords.
                    o.u32(e + 0x10, le::idx::u32(row, 5))?;
                    o.u8(e + 0x14, row[9])?;
                    o.u8(e + 0x15, row[10])?;
                    o.u16(e + 0x16, le::idx::u16(row, 11))?;
                } else {
                    // _nv015503rm: FXP8.8-vs-integer flags, then shunt resistances.
                    let fxp8_8 = u16::from(row[2] & 1);
                    for c in 0..3 {
                        o.u16(e + 0x0e + 4 * c, fxp8_8)?;
                        o.u16(e + 0x10 + 4 * c, le::idx::u16(row, 5 + 2 * c))?;
                    }
                    o.u16(e + 0x1a, le::idx::u16(row, 11))?;
                    if row.len() >= 17 {
                        o.u16(e + 0x1c, le::idx::u16(row, 13))?;
                    }
                    o.u32(e + 0x20, event_mask)?;
                    let scale = if row.len() >= 21 {
                        o.u16(e + 0x26, le::idx::u16(row, 19))?;
                        le::idx::u16(row, 17)
                    } else {
                        0
                    };
                    o.u16(e + 0x24, if scale == 0 { 0x1000 } else { scale })?;
                }
            }
            2 if row[1] & 0xf == 9 => {
                // Internal BA1XHW sensor. Retain the observed SET fields.
                o.u8(e, 9)?;
                o.u32(e + 4, 0x1000)?;
                o.u8(e + 0x0c, row[2])?;
                o.u8(e + 0x0e, row[12])?;
                o.u8(e + 0x10, row[10])?;
                o.u32(e + 0x14, 0xa000_07ef)?;
                o.u32(e + 0x20, 0x1000)?;
                o.u8(e + 0x30, 0xff)?;
            }
            _ => return None,
        }
        mask |= 1 << i;
    }
    let slots = e32_slot_span(mask);
    o.e32_header(0x27, slots, mask, 0)?;
    o.u32(0x0c, 1)?; // [O] constant
    o.u32(0x10, 108_000) // [A] _nv020519rm: clock domain 0x17 -> 108000 kHz
}

/// The PWR_DEVICE table (BIT 'P' slot 0x3c) as both the SET group and the copy-out
/// region read it, so the two cannot disagree: `mask` = devices of type 1 or 2,
/// `smask` / `top` = the inputs of the type-2 devices and the highest input index + 1.
struct PwrDevices {
    t: usize,
    hs: usize,
    es: usize,
    n: usize,
    rel_es: usize,
    rel_n: usize,
    mask: u32,
    phys_mask: u32,
    smask: u32,
    top: u16,
    has_rel_table: bool,
    /// True when the sub-group entries are safe to emit (always true when backed by a
    /// VBIOS `PWR_CHRELATIONSHIP` table; for synthetic tables without one, true only
    /// when type-2 `(a, b)` input pairs do not collide).
    subgroup_safe: bool,
}

fn pwr_devices(vb: &Vbios<'_>) -> Option<PwrDevices> {
    let t = vb.table(0x3c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if hs < 4 || es < 16 || n > 32 {
        return None;
    }
    let (rel_es, rel_n) = if hs >= 6 {
        (usize::from(vb.b(t + 4)?), usize::from(vb.b(t + 5)?))
    } else {
        (0, 0)
    };
    if rel_n > 32 {
        return None;
    }

    let (mut mask, mut phys_mask) = (0u32, 0u32);
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        match vb.b(v)? {
            0x01 => {
                mask |= 1 << i;
                phys_mask |= 1 << i;
            }
            0x02 => {
                mask |= 1 << i;
                let (a, b) = (vb.b(v + 14)?, vb.b(v + 15)?);
                if a >= 32 || b >= 32 {
                    return None;
                }
            }
            _ => {}
        }
        i += 1;
    }

    // Power Topology Table 2.0 (`6b` header + `n` channels + `rel_n` `2b1d` relationships).
    // When `rel_es >= 6 && rel_n > 0`, the sub-group at `0x30 + 32*0x150` is populated
    // directly from the VBIOS PWR_CHRELATIONSHIP entries (`type`, `chIdx`, `weight`).
    let (mut smask, mut top) = (0u32, 0u16);
    let has_rel_table = rel_es >= 6 && rel_n > 0;
    let mut subgroup_safe = true;
    if has_rel_table {
        let rel_base = t + hs + n * es;
        let mut j = 0;
        while j < rel_n {
            let r = rel_base + j * rel_es;
            let ty = vb.b(r)?;
            // Bounds-check the full 6-byte `2b1d` entry here so `pwr_device_status_shape`
            // and `pwr_device` agree on truncated ROMs.
            let ch = vb.b(r + 1)?;
            let _weight = vb.u32(r + 2)?;
            match ty {
                0 => {}
                1 => {
                    if ch >= 32 {
                        return None;
                    }
                    smask |= 1 << j;
                    top = (j as u16) + 1;
                }
                _ => return None,
            }
            j += 1;
        }
    } else {
        // Fallback for synthetic VBIOS tables without a trailing relationship section:
        // derive sub-group indices from type-2 `(first, last)` pairs only when disjoint.
        // If two type-2 devices share an input, skip emitting colliding sub-group entries.
        let mut claimed = [false; 32];
        let mut i = 0;
        while i < n {
            let v = t + hs + i * es;
            if vb.b(v)? == 0x02 {
                let (a, b) = (vb.b(v + 14)?, vb.b(v + 15)?);
                if claimed[a as usize] || claimed[b as usize] {
                    subgroup_safe = false;
                }
                claimed[a as usize] = true;
                claimed[b as usize] = true;
                smask |= 1 << a | 1 << b;
                top = top.max(u16::from(a) + 1).max(u16::from(b) + 1);
            }
            i += 1;
        }
        if !subgroup_safe {
            smask = 0;
            top = 0;
        }
    }

    Some(PwrDevices {
        t,
        hs,
        es,
        n,
        rel_es,
        rel_n,
        mask,
        phys_mask,
        smask,
        top,
        has_rel_table,
        subgroup_safe,
    })
}

// _nv051697rm builds the polling mask through each channel's +0x60 callback.
// The ROM-only inputs are described in stock divergence SD-74.
fn pwr_channel_poll_mask(vb: &Vbios<'_>, channels: &PwrDevices) -> Option<u32> {
    // Match the older topology-only inputs accepted by the existing encoder.
    let Some(devices) = vb.table(0x28).filter(|&offset| offset != 0) else {
        return Some(channels.mask & 0xff);
    };
    // The polling callback only needs the sensor type and I2C slot.
    let devices = RomRows::new(vb.rom.get(devices..)?, 3, 2, 4, 2)?;
    let mut i2c_devices = None;
    let mut mask = channels.mask & !channels.phys_mask;
    for i in 0..channels.n {
        let bit = 1 << i;
        if channels.phys_mask & bit == 0 {
            continue;
        }
        let channel = channels.t + channels.hs + i * channels.es;
        let index = usize::from(vb.b(channel + 14)?);
        // _nv015452rm forwards the query to the underlying device. The
        // INA3221 channels, including Quadro's channel 10, are polled.
        let device = devices.at(index)?;
        if pwr_sensor_class(device[0]) == 1 {
            if i2c_devices.is_none() {
                i2c_devices = Some(vb.dcb_i2c_devices(vb.pmgr_dcb()?)?);
            }
            if i2c_devices.as_ref()?.at(usize::from(device[1]))?[0] == 0x4e {
                mask |= bit;
            }
        }
    }
    Some(mask)
}

fn pwr_device<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let d = pwr_devices(vb)?;

    // Build direct relationship channel indices for computing transitive `dependentChMask`
    // (`+0x20`) of type-2 (SUMMATION) channels, matching stock 580.178.04 capture.
    let mut rel_ch = [0xffu8; 32];
    if d.has_rel_table {
        let rel_base = d.t + d.hs + d.n * d.es;
        let mut j = 0;
        while j < d.rel_n {
            let r = rel_base + j * d.rel_es;
            if vb.b(r)? != 0 {
                rel_ch[j] = vb.b(r + 1)?;
            }
            j += 1;
        }
    }
    let mut dep_mask = [0u32; 32];
    if d.has_rel_table {
        let mut i = 0;
        while i < d.n {
            let v = d.t + d.hs + i * d.es;
            if vb.b(v)? == 0x02 {
                let (first, last) = (usize::from(vb.b(v + 14)?), usize::from(vb.b(v + 15)?));
                let mut j = first;
                while j <= last && j < d.rel_n {
                    if rel_ch[j] < 32 {
                        dep_mask[i] |= 1u32 << rel_ch[j];
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        // Transitive closure until fixed point (bounded by channel count `d.n`).
        let mut pass = 0;
        while pass < d.n {
            let mut changed = false;
            let mut i = 0;
            while i < d.n {
                let mut m = dep_mask[i];
                let mut c = 0;
                while c < d.n {
                    if (m & (1u32 << c)) != 0 {
                        m |= dep_mask[c];
                    }
                    c += 1;
                }
                if m != dep_mask[i] {
                    dep_mask[i] = m;
                    changed = true;
                }
                i += 1;
            }
            if !changed {
                break;
            }
            pass += 1;
        }
    }

    let mut i = 0;
    while i < d.n {
        let v = d.t + d.hs + i * d.es;
        let ty = vb.b(v)?;
        if d.mask & 1 << i != 0 {
            let e = 0x30 + i * 0x150;
            o.u32(e, if ty == 0x01 { 3 } else { 1 })?;
            o.u32(e + 4, u32::from(vb.b(v + 1)?))?;
            // _nv053388rm exports the normalized coefficient and the VBIOS scale
            // separately. Both are unity on most rows, masking the offset difference.
            o.u32(e + 0x0c, 0x1000)?;
            o.u32(e + 0x18, u32::from(vb.u16(v + 6)?))?;
            o.u8(e + 0x30, vb.b(v + 14)?)?;
            o.u8(e + 0x31, vb.b(v + 15)?)?;
            if ty == 0x02 {
                let dm = if d.has_rel_table { dep_mask[i] } else { 3 };
                o.u32(e + 0x20, dm)?;
            }
        }
        i += 1;
    }

    o.e32_header(0x28, pwr_device_slots(d.mask), d.mask, 0)?;
    // Header extras verified against stock 580.178.04 super-surface captures (`0x203b0`):
    // +0x0c = 2 (PWR_MONITOR_TYPE_2X), +0x12 = 100 (samplingPeriodms), +0x14 = 1,
    // +0x18 = physicalChannelMask (type-1 channels: 0x03 SXM2, 0x833c PCIe),
    // +0x1c = channels available to the PMU poller, +0x20..+0x24 = five unused selectors.
    o.u32(0x0c, 2)?;
    o.u16(0x12, 100)?;
    o.u32(0x14, 1)?;
    o.u32(0x18, d.phys_mask)?;
    o.u32(0x1c, pwr_channel_poll_mask(vb, &d)?)?;
    let mut k = 0;
    while k < 5 {
        o.u8(0x20 + k, 0xff)?;
        k += 1;
    }

    // Sub-group after the 32 channel slots (`0x30 + 32*0x150 = 0x2a30`, surface `0x22de0`):
    // PWR_CHRELATIONSHIP table. Stock 580.178.04 populates it from the VBIOS relationship
    // entries (`2b1d`: u8 type, u8 chIdx, i32 weight FXP4.12); PMU firmware 0x17a0f/0x17b3a
    // halts if this header (`01 ff ff 00`) is missing.
    let sub = 0x30 + 32 * 0x150;
    if d.has_rel_table {
        let rel_base = d.t + d.hs + d.n * d.es;
        let mut j = 0;
        while j < d.rel_n {
            let r = rel_base + j * d.rel_es;
            if vb.b(r)? == 1 {
                let ch = u32::from(vb.b(r + 1)?);
                let weight = vb.u32(r + 2)?;
                o.u32(sub + 0x10 + j * 0x40 + 4, ch)?;
                o.u32(sub + 0x10 + j * 0x40 + 8, weight)?;
            }
            j += 1;
        }
    } else if d.subgroup_safe {
        let mut i = 0;
        while i < d.n {
            let v = d.t + d.hs + i * d.es;
            if vb.b(v)? == 0x02 {
                let (a, b) = (usize::from(vb.b(v + 14)?), usize::from(vb.b(v + 15)?));
                o.u32(sub + 0x10 + a * 0x40 + 4, 1)?;
                o.u32(sub + 0x10 + a * 0x40 + 8, 0xffff_f000)?;
                o.u32(sub + 0x10 + b * 0x40 + 8, 0x1000)?;
            }
            i += 1;
        }
    }
    o.u32(sub, 0x01 | 0xff << 8 | 0xff << 16)?;
    o.u16(sub + 4, d.top)?;
    o.u32(sub + 8, d.smask)
}

/// Reads the Total GPU Power (TGP) policy envelope `(min_mw, rated_mw, max_mw)` from the
/// VBIOS Power Policy Table 3.x (BIT `'P'` slot `0x2c`, header `+0x0a` = `tgpPolicyIdx`,
/// entry `+2/+6/+10` = `limitMin` / `limitRated` / `limitMax` in mW).
///
/// Verified against stock 580.178.04 BAR2 super-surface capture on Tesla V100-PCIE-32GB
/// (`0x1bcf0`: `tgpPolicyIdx = 2`, `100_000 / 250_000 / 250_000` mW). Returns `None` if
/// the table is absent, `tgpPolicyIdx` is unset/out-of-range, or limits fail sanity bounds.
pub fn pwr_policy_tgp_limits(vb: &Vbios<'_>) -> Option<(u32, u32, u32)> {
    let (t, first, es, n) = pwr_policy_rows(vb)?;
    let tgp_idx = usize::from(vb.b(t + 0x0a)?);
    if tgp_idx >= n {
        return None;
    }
    validate_tgp_limits(pwr_policy_limits_at(vb, first + tgp_idx * es)?)
}

/// Offset of the Power Policy Table, and offset, size and number of its rows.
fn pwr_policy_rows(vb: &Vbios<'_>) -> Option<(usize, usize, usize, usize)> {
    let t = vb.table(0x2c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    (hs > 0x0a && es >= 14 && n <= 32).then_some((t, t + hs, es, n))
}

/// The limit in mW of one power channel. 0: no limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PwrInputLimit {
    pub channel: u8,
    pub limit_mw: u32,
}

/// [V] The GV100 ROMs have two of these limits. A fifth one is left out.
pub type PwrInputLimits = [PwrInputLimit; 4];

/// Less than this is not taken for the limit of a power input (stock divergence SD-186).
const MIN_INPUT_LIMIT_MW: u32 = 25_000;

/// The VBIOS limits of single power inputs: the policy rows of class 4 (`_nv013040rm`), each for the
/// channel in byte 1. The PMU works with the rated value. A row is left out if bit 4 of byte 0 is
/// set (its limits are in mA), or if its limits are out of order or not plausible. That includes
/// the 1,001 W row of the GV100 ROMs, which limits nothing.
pub fn pwr_policy_input_limits(vb: &Vbios<'_>) -> PwrInputLimits {
    let mut limits = PwrInputLimits::default();
    let Some((_, first, es, n)) = pwr_policy_rows(vb) else {
        return limits;
    };
    let rows = (0..n).filter_map(|i| {
        let row = first + i * es;
        let ty = vb.b(row)?;
        let (_, limit_mw, _) = validate_tgp_limits(pwr_policy_limits_at(vb, row)?)?;
        let channel = vb.b(row + 1)?;
        (pwr_policy_class(ty) == 4 && ty & 0x10 == 0 && limit_mw >= MIN_INPUT_LIMIT_MW)
            .then_some(PwrInputLimit { channel, limit_mw })
    });
    for (slot, row) in limits.iter_mut().zip(rows) {
        *slot = row;
    }
    limits
}

/// SKU-specific GV100 V/F, clock, and voltage envelope parsed directly from the card's own
/// VBIOS `BIT 'P'` tables (`VPSTATE` `0x38`, `PSTATE` `0x00`, `VOLT_DEVICE` `0x6c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100VbiosVfProfile {
    /// Factory boost GPC clock in MHz from VBIOS `VPSTATE` (`boost` / `ratedTdp` entry).
    pub boost_gpc_mhz: u32,
    /// Base GPC clock in MHz from VBIOS `VPSTATE` (`base` entry) or P0 nominal.
    pub base_gpc_mhz: u32,
    /// Minimum P-state GPC clock floor in MHz from VBIOS `PSTATE` (e.g. `135 MHz` P8 floor).
    pub min_gpc_mhz: u32,
    /// Factory boost GPC NAFLL NDIV (`boost_gpc_mhz * 2 / 15`), clamped to
    /// `[MIN_SAFE_GPC_NDIV, MAX_SAFE_GPC_NDIV]` (`74..=204`, `555..=1530 MHz`).
    pub boost_gpc_ndiv: u16,
    /// Safe LOGIC rail floor in uV, clamped `>= pmu_volt::MIN_SAFE_VOLT_UV` (`650 mV`).
    pub volt_min_uv: u32,
    /// Safe LOGIC rail ceiling in uV, clamped `<= pmu_volt::MAX_SAFE_VOLT_UV` (`1,050 mV`).
    pub volt_max_uv: u32,
}

/// Extracts [`Gv100VbiosVfProfile`] from a GV100 VBIOS `BIT 'P'` token (`VPSTATE` `0x38`,
/// `PSTATE` `0x00`, `VOLT_DEVICE` `0x6c`) with strict compile-time safety clamping so every
/// V100 SKU (SXM2 16/32 GB = 1530 MHz, PCIe 16/32 GB = 1380 MHz, Titan V = 1455 MHz,
/// Quadro GV100 = 1530 MHz safe cap) selects its own VBIOS V/F target automatically.
pub fn extract_vbios_vf_profile(vb: &Vbios<'_>) -> Option<Gv100VbiosVfProfile> {
    let mut boost_gpc_mhz = 0u32;
    let mut base_gpc_mhz = 0u32;
    if let Some(t) = vb.table(0x38) {
        let (hs, es, n, ss, sn) = (
            usize::from(vb.b(t + 1)?),
            usize::from(vb.b(t + 2)?),
            usize::from(vb.b(t + 3)?),
            usize::from(vb.b(t + 4)?),
            usize::from(vb.b(t + 5)?),
        );
        if hs >= 10 && ss >= 4 && (1..=32).contains(&sn) {
            let stride = es.checked_add(ss.checked_mul(sn)?)?;
            let read_vp_gpc = |idx: u8| -> Option<u32> {
                let i = usize::from(idx);
                if i >= n {
                    return None;
                }
                let rec = t.checked_add(hs)?.checked_add(i.checked_mul(stride)?)?;
                let sub = vb.u32(rec.checked_add(es)?)?;
                let mhz = sub & 0xfff;
                (300..=2_500).contains(&mhz).then_some(mhz)
            };
            let rated_idx = vb.b(t + 6)?;
            let boost_idx = vb.b(t + 7)?;
            let base_idx = vb.b(t + 8)?;
            boost_gpc_mhz = read_vp_gpc(boost_idx)
                .or_else(|| read_vp_gpc(rated_idx))
                .unwrap_or(0);
            base_gpc_mhz = read_vp_gpc(base_idx).unwrap_or(0);
        }
    }

    let mut min_gpc_mhz = u32::MAX;
    let mut max_pstate_gpc_mhz = 0u32;
    if let Some(t) = vb.table(0x00) {
        let (hs, bs, n, ss, sn) = (
            usize::from(vb.b(t + 1)?),
            usize::from(vb.b(t + 2)?),
            usize::from(vb.b(t + 3)?),
            usize::from(vb.b(t + 4)?),
            usize::from(vb.b(t + 5)?),
        );
        if bs >= 3 && ss >= 6 && sn >= 1 && n <= 32 {
            let stride = bs.checked_add(ss.checked_mul(sn)?)?;
            let mut i = 0usize;
            while i < n {
                let rec = t.checked_add(hs)?.checked_add(i.checked_mul(stride)?)?;
                if vb.b(rec)? != 0xff {
                    let sb = rec.checked_add(bs)?;
                    let nom = u32::from(vb.u16(sb)?);
                    let mm = vb.u32(sb + 2)?;
                    let lo = mm & 0x3fff;
                    let hi = (mm >> 14) & 0x3fff;
                    if lo >= 100 && lo < min_gpc_mhz {
                        min_gpc_mhz = lo;
                    }
                    if (300..=2_500).contains(&hi) && hi > max_pstate_gpc_mhz {
                        max_pstate_gpc_mhz = hi;
                    }
                    if base_gpc_mhz == 0 && (300..=2_500).contains(&nom) {
                        base_gpc_mhz = nom;
                    }
                }
                i += 1;
            }
        }
    }

    if boost_gpc_mhz == 0 {
        boost_gpc_mhz = max_pstate_gpc_mhz;
    }
    if boost_gpc_mhz < 555 {
        return None;
    }
    if base_gpc_mhz == 0 {
        base_gpc_mhz = boost_gpc_mhz.min(1_290);
    }
    if min_gpc_mhz == u32::MAX {
        min_gpc_mhz = 135;
    }

    let mut volt_min_uv = crate::gpu::pmu_volt::MIN_SAFE_VOLT_UV;
    let mut volt_max_uv = crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV;
    if let Some(volt) = vb.table(0x6c) {
        if let (Some(hs), Some(es), Some(n)) = (vb.b(volt + 1), vb.b(volt + 2), vb.b(volt + 3)) {
            if usize::from(es) >= 16 && n >= 1 {
                let e0 = volt + usize::from(hs);
                if let (Some(vmin), Some(vmax)) = (vb.u32(e0 + 8), vb.u32(e0 + 12)) {
                    if vmin > 0 && vmax > vmin {
                        volt_min_uv = crate::gpu::pmu_volt::clamp_safe_volt_uv(vmin);
                        volt_max_uv = crate::gpu::pmu_volt::clamp_safe_volt_uv(vmax);
                        if volt_max_uv < volt_min_uv {
                            volt_max_uv = crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV;
                        }
                    }
                }
            }
        }
    }

    let raw_ndiv = ((boost_gpc_mhz.saturating_mul(2)).saturating_add(7)) / 15;
    let boost_gpc_ndiv = raw_ndiv.clamp(
        u32::from(crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV),
        u32::from(crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV),
    ) as u16;

    Some(Gv100VbiosVfProfile {
        boost_gpc_mhz,
        base_gpc_mhz,
        min_gpc_mhz,
        boost_gpc_ndiv,
        volt_min_uv,
        volt_max_uv,
    })
}

fn pwr_policy_limits_at(vb: &Vbios<'_>, row: usize) -> Option<(u32, u32, u32)> {
    Some((vb.u32(row + 2)?, vb.u32(row + 6)?, vb.u32(row + 10)?))
}

fn validate_tgp_limits(limits: (u32, u32, u32)) -> Option<(u32, u32, u32)> {
    let (min, rated, max) = limits;
    (min != 0 && min <= rated && rated <= max && max <= 1_000_000).then_some(limits)
}

pub fn e32_contains(mask: u32, index: u8) -> bool {
    mask.checked_shr(u32::from(index))
        .is_some_and(|bits| bits & 1 != 0)
}

const PWR_POLICY_HEADER: usize = 0xa0;
const PWR_POLICY_STRIDE: usize = 0x1e0;
const PWR_POLICY_REL_HEADER: usize = PWR_POLICY_HEADER + 32 * PWR_POLICY_STRIDE;
const PWR_POLICY_REL_STRIDE: usize = 0x30;
const PWR_POLICY_VIOL_HEADER: usize = PWR_POLICY_REL_HEADER + 0x10 + 32 * PWR_POLICY_REL_STRIDE;
const PWR_POLICY_VIOL_STRIDE: usize = 0x20;

struct PwrPolicyTail<'a> {
    rows: core::slice::ChunksExact<'a, u8>,
    mask: u32,
}

impl<'a> PwrPolicyTail<'a> {
    fn parse(
        rom: &'a [u8],
        offset: usize,
        stride: u8,
        count: u8,
        min_stride: u8,
        type_mask: u8,
    ) -> Option<Self> {
        if count > 32 || (count != 0 && stride < min_stride) {
            return None;
        }
        let size = usize::from(stride) * usize::from(count);
        let rows = rom
            .get(offset..offset + size)?
            .chunks_exact(usize::from(stride.max(1)));
        let mask = rows.clone().enumerate().fold(0, |mask, (i, row)| {
            mask | (u32::from(row[0] & type_mask != 0) << i)
        });
        Some(Self { rows, mask })
    }
}

fn pwr_policy_gpio(vb: &Vbios<'_>, logical_function: u8) -> Option<u8> {
    use crate::gpu::fan_cooler::PwmSource;

    let rows = vb.dcb_gpio_rows(vb.pmgr_dcb()?)?;
    if rows.stride != 5 {
        return None;
    }
    // _nv059995rm translates DCB rows. _nv051580rm uses the policy's logical ID directly.
    let mut mode = None;
    visit_pmgr_gpio(&rows, |gpio, _, _| {
        if rom_dcb::primary_gpio_function(gpio.function) == logical_function {
            // Refuse conflicting PWM routes (stock divergence SD-75).
            if mode.is_some_and(|previous| previous != gpio.mode) {
                return None;
            }
            mode = Some(gpio.mode);
        }
        Some(())
    })?;
    // _nv051586rm accepts the two VID PWM selectors in addition to the fan sources.
    match mode? {
        0x5d => Some(4),
        0x57 => Some(5),
        selector => PwmSource::from_out_hw_enum(selector).map(|source| source as u8),
    }
}

fn pwr_policy_balance<S: FnMut(u32, u8)>(
    vb: &Vbios<'_>,
    o: &mut Out<'_, S>,
    at: usize,
    row: &[u8],
    policy_mask: u32,
) -> Option<()> {
    use crate::le::idx;
    if !e32_contains(policy_mask, row[2]) {
        return None;
    }
    let source = pwr_policy_gpio(vb, row[3])?;
    let frequency = idx::u32(row, 6) & 0xff_ffff;
    // _nv051643rm halves the 27 MHz crystal clock; _nv051644rm uses UTILSCLK.
    let clock_hz = if matches!(source, 1 | 2) {
        27_000_000 / 2
    } else {
        VOLT_UTILSCLK_HZ
    };
    let period = clock_hz.checked_div(frequency)?;
    if period == 0 {
        return None;
    }
    // _nv013040rm scales the percent duty fields to 16.16 and rounds ties down.
    let duty = crate::gpu::fan_cooler::rom_percent_q16;
    o.u8(at, 1)?;
    o.u32(at + 0x08, period)?;
    o.u32(at + 0x0c, duty(row[4]))?;
    o.u32(at + 0x10, duty(row[5]))?;
    o.u32(at + 0x14, u32::from(source))?;
    o.u8(at + 0x18, row[2])?;
    o.u8(at + 0x19, row[9])?;
    // _nv013040rm decodes the sample multiplier in the 2b3d and 2b4d layouts.
    let sample_multiplier = if row.len() >= 14 { row[10].max(1) } else { 1 };
    o.u8(at + 0x1b, sample_multiplier)
}

fn pwr_policy_tails<S: FnMut(u32, u8)>(
    vb: &Vbios<'_>,
    o: &mut Out<'_, S>,
    policy_mask: u32,
    relationships: &PwrPolicyTail<'_>,
    violations: &PwrPolicyTail<'_>,
) -> Option<()> {
    use crate::le::idx;
    for (i, row) in relationships.rows.clone().enumerate() {
        let ty = row[0] & 0x0f;
        if ty == 0 {
            continue;
        }
        let target = row[1];
        if !e32_contains(policy_mask, target) {
            return None;
        }
        let at = PWR_POLICY_REL_HEADER + 0x10 + i * PWR_POLICY_REL_STRIDE;
        o.u8(at + 4, target)?;
        match ty {
            1 => o.u32(at + 8, u32::from(idx::u16(row, 2)))?,
            2 => pwr_policy_balance(vb, o, at, row, policy_mask)?,
            _ => return None,
        }
    }
    for (i, row) in violations.rows.clone().enumerate() {
        match row[0] & 7 {
            0 => continue,
            1 => {}
            _ => return None,
        }
        let (first, last) = (row[9], row[10]);
        let range_mask = u32::MAX.checked_shl(u32::from(first))?
            & u32::MAX.checked_shr(u32::from(31u8.checked_sub(last)?))?;
        if range_mask == 0 || relationships.mask & range_mask != range_mask {
            return None;
        }
        let at = PWR_POLICY_VIOL_HEADER + 0x10 + i * PWR_POLICY_VIOL_STRIDE;
        o.u8(at + 5, (row[0] >> 3) & 1)?;
        o.u8(at + 6, row[1])?;
        o.u8(at + 7, row[2])?;
        o.u16(at + 8, idx::u16(row, 3))?;
        o.u32(at + 0x0c, idx::u32(row, 5))?;
        o.u8(at + 0x10, first)?;
        o.u8(at + 0x11, last)?;
    }
    for (at, mask) in [
        (PWR_POLICY_REL_HEADER, relationships.mask),
        (PWR_POLICY_VIOL_HEADER, violations.mask),
    ] {
        o.e32_header_at(at, 0xff, pwr_device_slots(mask), mask, 0)?;
    }
    Some(())
}

fn pwr_policy_tgp<S: FnMut(u32, u8)>(
    o: &mut Out<'_, S>,
    at: usize,
    row: &[u8],
    relationships: &PwrPolicyTail<'_>,
    rows: &core::slice::ChunksExact<'_, u8>,
) -> Option<()> {
    // _nv013040rm reads inflection at +46 and +50 even on the short stride.
    if row[0] & 0xe0 != 0
        || row[34] & !2 != 0
        || row[16..34].iter().chain(&row[46..]).any(|&byte| byte != 0)
    {
        return None;
    }
    // _nv015817rm validates both relationship endpoints and their units.
    for i in 0..2 {
        let index = row[14 + i];
        let rel = relationships.rows.clone().nth(usize::from(index))?;
        if rel[0] & 0x0f != 1 {
            return None;
        }
        let target = rows.clone().nth(usize::from(rel[1]))?;
        if (row[0] ^ target[0]) & 0x10 != 0 {
            return None;
        }
        o.u8(at + 0xf1 + i, index)?;
    }
    // _nv053558rm exports unity-derived coefficients for disabled dynamic modes.
    if row[34] & 2 != 0 {
        for (i, &byte) in row[35..41].iter().enumerate() {
            o.u8(at + 0xb4 + i, byte)?;
        }
    }
    o.u32(at + 0x110, u32::MAX)?;
    for offset in [0x116, 0x118, 0x138, 0x13c, 0x184, 0x188] {
        o.u16(at + offset, 0x1000)?;
    }
    Some(())
}

fn pwr_policy<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x2c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if es < 42 || n > 32 {
        return None;
    }
    let first = t + hs;
    let tail = first + es * n;
    let rows = vb.rom.get(first..tail)?.chunks_exact(es);
    let tgp_selector = vb.b(t + 0x0a)?;
    let extended = vb.b(t)? == 0x30
        && hs >= 0x27
        && es >= 54
        && rows
            .clone()
            .nth(usize::from(tgp_selector))
            .is_some_and(|row| pwr_policy_class(row[0]) == 1);
    let (relationships, violations, channel_mask, limit_selector, alternate_selector) = if extended
    {
        if es > 0x41 {
            return None;
        }
        let (rel_stride, rel_count) = (vb.b(t + 8)?, vb.b(t + 9)?);
        let rel = PwrPolicyTail::parse(vb.rom, tail, rel_stride, rel_count, 10, 0x0f)?;
        let viol = PwrPolicyTail::parse(
            vb.rom,
            tail + usize::from(rel_stride) * usize::from(rel_count),
            vb.b(t + 0x22)?,
            if rel_count == 0 { 0 } else { vb.b(t + 0x23)? },
            13,
            7,
        )?;
        (
            Some(rel),
            Some(viol),
            pwr_devices(vb)?.mask,
            vb.b(t + 0x1f)?,
            vb.b(t + 0x20)?,
        )
    } else {
        (None, None, u32::MAX, vb.b(t + 9)?, 0xff)
    };
    let mut mask = 0u32;
    let mut workload = 0u32;
    let mut secondary = 0u32;
    let mut limit = 0u32;
    let mut violation_policy = 0u32;
    for i in 0..n {
        let v = first + i * es;
        let ty = vb.b(v)?;
        let class = pwr_policy_class(ty);
        let bit = 1 << i;
        let wire_type = match class {
            1 if extended => 0,
            4 => 3,
            5 if extended => 4,
            8 if extended => 9,
            0x0a => 0x0b,
            0 | 7 => continue,
            _ if !extended => continue,
            _ => return None,
        };
        if extended && wire_type != 0 && vb.b(v + 34)? & 0x3e != 0 {
            return None;
        }
        let channel = vb.b(v + 1)?;
        if extended && !e32_contains(channel_mask, channel) {
            return None;
        }
        mask |= bit;
        match wire_type {
            0 | 3 | 4 => limit |= bit,
            9 => violation_policy |= bit,
            0x0b => {
                workload |= bit;
                let is_secondary = if extended {
                    i == usize::from(limit_selector) || i == usize::from(alternate_selector)
                } else {
                    vb.b(v + 34)? != 0
                };
                if is_secondary {
                    secondary |= bit;
                }
            }
            _ => {}
        }
        let e = PWR_POLICY_HEADER + i * PWR_POLICY_STRIDE;
        o.u8(e, wire_type)?;
        o.u8(e + 4, channel)?;
        let initial_clients: u8 = if wire_type == 0x0b {
            if !extended || i == usize::from(limit_selector) {
                3
            } else if i == usize::from(alternate_selector) {
                2
            } else {
                // [O] Initial primary workload clients (stock divergence SD-75).
                5
            }
        } else {
            1
        };
        let violation_clients = match (&relationships, &violations) {
            (Some(rel), Some(viol)) => pwr_policy_violation_refs(rel, viol, i)?,
            _ => 0,
        };
        o.u8(e + 5, initial_clients.checked_add(violation_clients)?)?;
        if extended {
            o.u8(e + 6, (ty >> 4) & 1)?;
        }
        let sample = vb.b(v + 41)?;
        o.u8(e + 7, if extended { sample.max(1) } else { sample })?;
        let limits = pwr_policy_limits_at(vb, v)?;
        let (min, rated, max) = if wire_type == 0 {
            validate_tgp_limits(limits)?
        } else {
            limits
        };
        o.u32(e + 8, min)?;
        o.u32(e + 0x0c, if extended { max } else { rated })?;
        o.u32(e + 0x10, if extended { rated } else { max })?;
        o.u32(e + 0x14, u32::MAX)?;
        o.u32(e + 0x18, u32::MAX)?;
        o.u32(e + 0x1c, 0x100)?;
        o.u32(e + 0x20, rated)?;
        o.u32(e + 0x24, if extended { rated } else { max })?;
        o.u32(e + 0x28, 0xfe)?;
        o.u32(e + 0x2c, if extended { rated } else { max })?;
        o.u32(e + 0x68, 0x100)?;
        o.u32(e + 0x6c, u32::MAX)?;
        o.u32(e + 0x74, 0xfe)?;
        o.u32(e + 0x78, u32::MAX)?;
        match wire_type {
            0 => pwr_policy_tgp(o, e, rows.clone().nth(i)?, relationships.as_ref()?, &rows)?,
            3 => {
                o.u8(e + 0xc9, 1)?;
                o.u8(e + 0xca, vb.b(v + 16)?)?;
            }
            4 => {
                // _nv013040rm class 5 with both optional limit sources disabled.
                if vb.b(v + 16)? & 3 != 0 {
                    return None;
                }
                o.u8(e + 0xc8, vb.b(v + 14)?)?;
                o.u8(e + 0xcc, 0xff)?;
                o.u8(e + 0xcf, 0xff)?;
            }
            9 => o.copy(e + 0xc8, vb, v + 14, 2)?,
            0x0b => {
                // _nv053528rm exports object +0x348 at +0xc8.
                let enabled = ty & 0x20 != 0;
                o.u8(e + 0xc8, u8::from(enabled))?;
                // _nv013074rm sets object +0x352 to 0xff00 for strides up to
                // 0x41. _nv053528rm copies that word to SET +0xd1.
                o.u8(e + 0xd2, if extended { 0xff } else { vb.b(v + 21)? })?;
                o.u8(e + 0xd5, vb.b(v + 18)?)?;
                o.u8(e + 0xd7, vb.b(v + 15)?)?;
                o.copy(e + 0xd8, vb, v + 16, 2)?;
                o.u32(e + 0xe4, 0x94)?; // [O]
                o.u16(e + 0xe8, 1)?;
                o.u16(e + 0xea, u16::MAX)?;
            }
            _ => return None,
        }
    }
    // _nv053493rm exports the E32 objects, then the masks assembled by
    // _nv053486rm. This subset has no host-only policy exclusions.
    o.e32_header(
        0x29,
        if extended { pwr_device_slots(mask) } else { 16 },
        mask,
        0,
    )?;
    if hs < 0x1f {
        return None;
    }
    o.u8(0x0c, vb.b(t)?)?;
    o.u8(0x0d, 1)?;
    o.u8(0x0e, 1)?;
    o.u8(0x10, vb.b(t + 0x1e)?)?;
    for k in 0x11..0x24 {
        o.u8(k, 0xff)?;
    }
    o.u8(0x12, tgp_selector)?;
    o.u8(0x15, limit_selector)?;
    o.u8(0x16, alternate_selector)?;
    o.copy(0x24, vb, t + 4, 4)?;
    let masks = [
        workload,
        workload & !secondary,
        secondary,
        limit,
        violation_policy,
        0,
        0,
        0,
        0,
    ];
    for (i, mask) in masks.into_iter().enumerate() {
        o.u32(0x28 + i * 4, mask)?;
    }
    o.u8(0x4c, 0xff)?;
    o.u8(0x58, 1)?;
    o.u8(0x88, 0xff)?;
    if let (Some(rel), Some(viol)) = (relationships, violations) {
        return pwr_policy_tails(vb, o, mask, &rel, &viol);
    }

    // Compatibility for the short policy headers handled by the original
    // V100 encoder. Their first auxiliary group uses the P+0x4c input.
    let rel = vb.table(0x4c)?;
    let (rhs, res, rn) = (
        usize::from(vb.b(rel + 1)?),
        usize::from(vb.b(rel + 2)?),
        usize::from(vb.b(rel + 3)?),
    );
    if res < 3 || rn > 32 {
        return None;
    }
    for i in 0..rn {
        let r = rel + rhs + i * res;
        let at = PWR_POLICY_REL_HEADER + 0x10 + i * PWR_POLICY_REL_STRIDE;
        o.u8(at + 4, vb.b(r)?)?;
        o.u32(at + 8, u32::from(vb.u16(r + 1)?) << 4)?;
    }
    o.e32_header_at(
        PWR_POLICY_REL_HEADER,
        0xff,
        rn as u16,
        u32::MAX.checked_shr((32 - rn) as u32).unwrap_or(0),
        0,
    )?;
    o.e32_header_at(PWR_POLICY_VIOL_HEADER, 0xff, 0, 0, 0)
}

// _nv053694rm visits each violation's original relationship range. The
// relationship's _nv015719rm callback increments its primary policy.
fn pwr_policy_violation_refs(
    relationships: &PwrPolicyTail<'_>,
    violations: &PwrPolicyTail<'_>,
    target: usize,
) -> Option<u8> {
    let mut references = 0u8;
    for row in violations.rows.clone().filter(|row| row[0] & 7 == 1) {
        for relation in row[9]..=row[10] {
            let rel = relationships.rows.clone().nth(usize::from(relation))?;
            if rel[0] & 0x0f != 0 && usize::from(rel[1]) == target {
                references = references.checked_add(1)?;
            }
        }
    }
    Some(references)
}

/// Power Policy 3.x uses this entry type's low nibble as the class. Stock builds the class
/// as `high_class << 4 | raw_type & 0x0f` (`_nv013040rm`); this helper assumes the high
/// class nibble is zero, which holds for every GV100 image in the corpus. Class 0x0a also
/// maps raw bit 5 to object state at +0x348 (serialized at policy payload +0xc8) and bit 7
/// to +0x368.
fn pwr_policy_class(raw_type: u8) -> u8 {
    raw_type & 0x0f
}

/// The PWR_DEVICE status region stock rewrites before each power copy-out: an E32 header
/// (class 0x28) and an empty sub-group header; the PMU fills the per-device records
/// (power mW at +0x1c, current mA +0x20, voltage uV +0x24 for device 0). [O]
pub const COPY_OUT: Group = Group {
    class: 0x28,
    surface: 0x3_8690,
    region: 0xe20,
};

/// Where in the super-surface the PMU puts the power of a `channel` (0..=31) in mW, then its current
/// in mA: one record of 0x60 bytes for each channel.
pub fn copy_out_power_at(channel: u8) -> u32 {
    COPY_OUT.surface + 0x1c + 0x60 * u32::from(channel)
}

/// Index of the copy-out in [`request_len`] / [`request_byte`] (0..=8 are the SETs).
pub const COPY_OUT_CMD: usize = 9;

/// Largest request [`request_len`] returns.
pub const REQUEST_MAX: usize = 0x434;

/// [O] Request length per command in stock's stream (`GROUPS` order, then the copy-out).
/// Eight are 0x14 + the group's entry stride (0x420, 0x110, 0x1e0, 0x10, 0x30, 0x3f0,
/// 0x150, 0x1e0) and the copy-out is 0x14 + the 0x60 status stride; VFE equations (0x1a,
/// stride 0x90) are the exception at 0x124, so the sizes are kept as recorded.
const REQUEST_LEN: [u16; 10] = [
    0x434, 0x124, 0x1f4, 0x124, 0x24, 0x44, 0x404, 0x164, 0x1f4, 0x74,
];

/// Length of request `cmd` (0..=8: the SET for `GROUPS[cmd]`; [`COPY_OUT_CMD`]: the
/// copy-out), or `None` past the end.
pub fn request_len(cmd: usize) -> Option<usize> {
    REQUEST_LEN.get(cmd).map(|&n| usize::from(n))
}

/// Byte `i` of request `cmd`. Stock's requests (all on the low-priority queue) are zero
/// except: [1] unit (0x13 PERF for classes 0x19..0x1c, 0x18 PMGR otherwise), [4] 0x1b
/// ([O] constant, meaning unknown), [0x10] class, [0x11] 1 for the copy-out (bCopyOut).
pub fn request_byte(cmd: usize, i: usize) -> u8 {
    let (class, copy_out) = match cmd {
        COPY_OUT_CMD => (COPY_OUT.class, true),
        c if c < GROUPS.len() => (GROUPS[c].class, false),
        _ => return 0,
    };
    match i {
        1 if (0x19..=0x1c).contains(&class) => 0x13,
        1 => 0x18,
        4 => 0x1b,
        0x10 => class,
        0x11 => u8::from(copy_out),
        _ => 0,
    }
}

/// PWR_DEVICE group slot count: the highest device index + 1. [O] 8 on the reference board
/// (mask 0x83); 16 for mask 0x83ff on a PCIe board in #136, where the hard-coded 8 made the
/// PMU fault in the device walk and the derived count let the group SET return status 0.
pub fn pwr_device_slots(mask: u32) -> u16 {
    e32_slot_span(mask)
}

fn e32_slot_span(mask: u32) -> u16 {
    (u32::BITS - mask.leading_zeros()) as u16
}

/// What the copy-out region needs from the VBIOS: the PWR_DEVICE mask (devices of type
/// 1 or 2) and the sub-group count (highest input index of a type-2 device + 1), the same
/// values the SET group (command 8) carries. `None` if the table is not understood.
pub fn pwr_device_status_shape(vb: &Vbios<'_>) -> Option<(u32, u16)> {
    let d = pwr_devices(vb)?;
    Some((d.mask, d.top))
}

/// Byte `i` of the copy-out region for a [`pwr_device_status_shape`]: header
/// `01 ff 28 00`, slots ([`pwr_device_slots`], as the SET group), mask; at 0xc10 (after 32 status
/// slots of 0x60) the sub-group header `01 ff ff 00`, count, mask 0; zero elsewhere.
pub fn copy_out_byte(mask: u32, count: u16, i: usize) -> u8 {
    const SUB: usize = 0x10 + 32 * 0x60;
    let m = mask.to_le_bytes();
    let c = count.to_le_bytes();
    match i {
        0 | SUB => 0x01,
        1 => 0xff,
        2 => COPY_OUT.class,
        4 => pwr_device_slots(mask) as u8,
        8..=11 => m[i - 8],
        _ if i == SUB + 1 || i == SUB + 2 => 0xff,
        _ if i == SUB + 4 || i == SUB + 5 => c[i - SUB - 4],
        _ => 0,
    }
}

// ------------------------------------------------------------------- VOLT config (BIT 'P' +0x68/+0x6c)

/// GV100 `THERM_VID_PWM_0` clock frequency in Hz (`108 MHz` `UTILSCLK`, matching
/// `[A]` `_nv020519rm` `108_000 kHz` and `[D]` `_nv051645rm` `imul $0x3e8`).
const VOLT_UTILSCLK_HZ: u32 = 108_000_000;

/// Minimum BIT `'P'` v2 token size required by `[D]` 580.178.04 `_nv037435rm`
/// (`0x2625bf: cmp $0x73,%eax; ja` -> `"29d"` format) to populate dwords 26..=28
/// (`VOLT_RAIL` `+0x68`, `VOLT_DEVICE` `+0x6c`, `VOLT_POLICY` `+0x70`).
const VOLT_BIT_P_MIN_BYTES: usize = 0x74;

/// Maximum 12-bit hardware period in `NV_THERM_VID0_PWM_0` (`0x20340[11:0]`,
/// `[D]` `_nv059252rm` `0xa88426: and $0xfff,%eax`).
const VOLT_PWM_PERIOD_MAX: u32 = 0x0fff;

/// Maximum in-range PWM voltage entries per `VOLT_DEVICE` in stock 580.178.04
/// (`[D]` `_nv000275rm` `0x2a9d75: cmp $0x100,%r15d; je 2aa1c1` -> `NV_ERR_INVALID_STATE`).
const VOLT_DEVICE_MAX_ENTRIES: u32 = 256;

/// `NV2080_CTRL_VOLT_VOLT_DOMAIN_LOGIC` (`[D]` `_nv060958rm`).
const VOLT_DOMAIN_LOGIC: u8 = 1;

/// Read-only GV100 VBIOS VOLT 3.x configuration parsed from `BIT 'P'` v2 `VOLT_RAIL`
/// (`+0x68`) and `VOLT_DEVICE` (`+0x6c`) for the `LOGIC` rail's default PWM device.
///
/// Evidence: `[D]` static disassembly of stock 580.178.04 `nv-kernel.o_binary`
/// (`_nv037435rm`, `_nv060103rm`, `_nv060101rm`, `_nv000277rm`, `_nv000915rm`,
/// `_nv000916rm`, `_nv060958rm`, `_nv000275rm`, `_nv051645rm`, `_nv060676rm`,
/// `_nv016580rm`, `_nv060679rm`, `_nv016645rm`). Read-only configuration only:
/// no PMU uploads, no wire serialization, and no hardware register access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosVoltConfig {
    /// Mapped `NV2080_CTRL_VOLT_VOLT_DOMAIN_HAL_*` from `VOLT_RAIL` header byte 4
    /// (`0` = SINGLE_RAIL, `1` = v1.x DUAL_RAIL, `2` = v2.x DUAL_RAIL_NVVDD_MSVDD).
    pub volt_domain_hal: u8,
    /// Zero-based `VOLT_RAIL` entry index mapped to `LOGIC` (`_nv060958rm(hal, idx) == 1`).
    pub logic_rail_idx: u8,
    /// Zero-based `VOLT_DEVICE` entry index of the `LOGIC` rail's default (`op = 1`) PWM device.
    pub default_pwm_dev_idx: u8,
    /// 12-bit hardware PWM period (`108_000_000 / freq_hz`, `1..=0x0fff`) from `param0[23:0]`.
    pub raw_period: u32,
    /// Signed 22-bit-extended PWM base voltage in µV from `param3[23:0]` (`_nv000275rm`).
    pub volt_base_uv: i32,
    /// Signed 22-bit-extended PWM offset scale in µV from `param4[23:0]` (`_nv000275rm`).
    /// Negative values invert hardware duty (`eff_duty = period - hw_duty`,
    /// `_nv000275rm` `0x2a9d69`, `_nv000251rm` `0x2a7662`).
    pub volt_offset_scale_uv: i32,
    /// Device minimum voltage clamp in µV from `param1[23:0]`.
    pub volt_min_uv: u32,
    /// Device maximum voltage clamp in µV from `param2[23:0]`.
    pub volt_max_uv: u32,
    /// `LOGIC` rail VBIOS boot voltage in µV (`VOLT_RAIL` entry bytes `0..4`).
    pub boot_uv: u32,
    /// Single-step PWM voltage quantum in µV (`sorted[1] - sorted[0]` per `_nv060679rm`).
    /// Every config returned by `parse_volt_config` has at least two reachable entries in
    /// `[volt_min_uv, volt_max_uv]` with distinct lowest two sorted voltages, guaranteeing
    /// `1 <= volt_step_uv <= |volt_offset_scale_uv|`.
    pub volt_step_uv: u32,
}

impl VbiosVoltConfig {
    /// Returns the parsed PWM voltage quantum in µV without substituting a default.
    ///
    /// `parse_volt_config` validates VBIOS structure and guarantees a non-zero quantum
    /// bounded by `|volt_offset_scale_uv|`; downstream rail-verification consumers still
    /// enforce board-specific validity bounds (for example settled rail range or maximum
    /// accepted quantum).
    #[inline]
    pub const fn pwm_quantum_uv(&self) -> u32 {
        self.volt_step_uv
    }

    /// Returns `true` when the PWM transfer curve has a negative slope
    /// (`volt_offset_scale_uv < 0`), where stock 580.178.04 (`_nv000275rm` `0x2a9d69`,
    /// `_nv000251rm` `0x2a7662`) inverts hardware duty (`eff_duty = period - hw_duty`).
    #[inline]
    pub const fn pwm_scale_inverted(&self) -> bool {
        self.volt_offset_scale_uv < 0
    }
}

/// Sign-extends the 22-bit signed voltage field used by stock 580.178.04 VBIOS voltage
/// device tables (`_nv000275rm` `0x2a9968..0x2a9998`, `_nv000251rm` `0x2a74f3..0x2a7506`:
/// `shl $10; sar $31; shl $22; or (raw & 0xffffff)`). Shared with `rmapi::nvml_ctrl`.
#[inline(always)]
pub(crate) const fn sign_extend_volt_22(raw: u32) -> i32 {
    let sign = (((raw << 10) as i32) >> 31) as u32;
    ((raw & 0x00ff_ffff) | (sign << 22)) as i32
}

fn volt_table<'a>(
    vb: &Vbios<'a>,
    slot: usize,
) -> Option<(u8, u8, core::slice::ChunksExact<'a, u8>)> {
    let at = vb
        .table_with_min_size(slot, VOLT_BIT_P_MIN_BYTES)
        .filter(|&at| at != 0)?;
    let &[ver, hs, es, n] = vb.rom.get(at..)?.first_chunk::<4>()?;
    let ver_hi = ver >> 4;
    let (min_hs, min_es) = match (slot, ver_hi) {
        (0x68, 1) => (5usize, 7usize),
        (0x68, 2) => (5, 17),
        (0x6c, 1) => (4, 24),
        _ => return None,
    };
    let (hs, es, n) = (usize::from(hs), usize::from(es), usize::from(n));
    if hs < min_hs || es < min_es || !(1..=32).contains(&n) {
        return None;
    }
    let table = crate::gpu::rom_bit::table_slice(vb.rom, at, hs, es, n)?;
    let hdr4 = table[..hs].get(4).copied().unwrap_or(0);
    Some((ver_hi, hdr4, table[hs..].chunks_exact(es)))
}

const fn volt_rail_hal(ver_hi: u8, hdr4: u8) -> Option<u8> {
    match (ver_hi, hdr4) {
        (1 | 2, 0) => Some(0),
        (1, 1) => Some(1),
        (2, 1) => Some(2),
        _ => None,
    }
}

const fn volt_domain_from_idx(hal: u8, idx: u8) -> u8 {
    match (hal, idx) {
        (0..=2, 0) => VOLT_DOMAIN_LOGIC,
        (1, 1) => 2,
        (2, 1) => 3,
        _ => 0,
    }
}

/// Sweeps `k = 0, stride, ...` through `raw_period` (`_nv000275rm` `0x2a9d30..0x2a9dbc`)
/// to compute `voltStepuV` (`_nv060679rm` `0x9d0ba7..0x9d0bb3`: `sorted[1] - sorted[0]` after
/// `_nv060680rm` ascending sort, retaining duplicate in-range voltages without deduplicating).
///
/// Stock 580.178.04 RM has no pre-sweep `stride * |scale| < raw_period` filter (`_nv000275rm`,
/// `_nv060676rm`, `_nv016580rm`). Rejects configurations with more than
/// `VOLT_DEVICE_MAX_ENTRIES` (`256`) in-range entries (`_nv000275rm` `0x2a9d75` ->
/// `NV_ERR_INVALID_STATE`) or where stock `_nv060679rm` leaves `voltStepuV == 0` (fewer than
/// two reachable entries in `[min_uv, max_uv]` or equal lowest two sorted entries), avoiding
/// synthetic single-point fallbacks that could exceed `|scale_uv|`.
fn volt_pwm_step_uv(
    raw_period: u32,
    base_uv: i32,
    scale_uv: i32,
    min_uv: u32,
    max_uv: u32,
    stride: u8,
) -> Option<u32> {
    let step_k = u32::from(if stride == 0 { 1 } else { stride });
    let period_i64 = i64::from(raw_period);
    let base_i64 = i64::from(base_uv);
    let scale_i64 = i64::from(scale_uv);
    let min_i64 = i64::from(min_uv);
    let max_i64 = i64::from(max_uv);

    let mut count = 0u32;
    let mut lo0 = 0u32;
    let mut lo1 = 0u32;
    let mut k = 0u32;
    loop {
        let uv_i64 = base_i64 + (i64::from(k) * scale_i64) / period_i64;
        if (min_i64..=max_i64).contains(&uv_i64) {
            if count == VOLT_DEVICE_MAX_ENTRIES {
                return None;
            }
            let uv = uv_i64 as u32;
            if scale_uv > 0 {
                if count == 0 {
                    lo0 = uv;
                } else if count == 1 {
                    lo1 = uv;
                }
            } else {
                lo1 = lo0;
                lo0 = uv;
            }
            count += 1;
        }
        if k == raw_period {
            break;
        }
        k = k.saturating_add(step_k).min(raw_period);
    }
    if count < 2 {
        return None;
    }
    let step = lo1.saturating_sub(lo0);
    (step > 0).then_some(step)
}

/// Parses read-only GV100 VBIOS VOLT 3.x (`BIT 'P'` v2 `VOLT_RAIL` `+0x68` and
/// `VOLT_DEVICE` `+0x6c`) configuration for the `LOGIC` rail's default PWM device.
///
/// Returns `None` on short or truncated BIT `'P'` tokens (`< 0x74` bytes, `_nv037435rm`),
/// missing or truncated tables, unsupported table versions, invalid HAL/domain mappings,
/// duplicate or conflicting `LOGIC` default devices (`_nv016645rm`), zero or out-of-range
/// PWM periods (`_nv000275rm` / `_nv051645rm`), more than 256 reachable voltages in
/// `[volt_min_uv, volt_max_uv]` (`_nv000275rm`), a zero computed step (`count < 2` or
/// `sorted[0] == sorted[1]`, where `_nv060679rm` leaves `voltStepuV == 0`), or failed
/// PWM device sanity checks (`_nv060676rm` / `_nv016580rm`).
pub fn parse_volt_config(vb: &Vbios<'_>) -> Option<VbiosVoltConfig> {
    let (rail_ver, rail_hdr4, rails) = volt_table(vb, 0x68)?;
    let hal = volt_rail_hal(rail_ver, rail_hdr4)?;
    let (logic_rail_idx, boot_uv) = rails.enumerate().find_map(|(i, rec)| {
        (volt_domain_from_idx(hal, i as u8) == VOLT_DOMAIN_LOGIC)
            .then(|| (i as u8, crate::le::idx::u32(rec, 0)))
    })?;

    let (_, _, devices) = volt_table(vb, 0x6c)?;
    let mut found: Option<VbiosVoltConfig> = None;
    for (idx, rec) in devices.enumerate() {
        let dev_type = rec[0];
        // `_nv000275rm`: only VBIOS types 1 (VID) and 2 (PWM) construct devices;
        // all other values (including 0 = invalid and PMU class 3) are skipped.
        if dev_type != 1 && dev_type != 2 {
            continue;
        }
        // `_nv000275rm` (`0x2a948c: cmp $0x3ffffff,%eax`): PWM `raw_op > 3` is invalid
        // before domain filtering.
        let raw_op = rec[11];
        if dev_type == 2 && raw_op > 3 {
            return None;
        }
        // `_nv000275rm` (`0x2a99fc..0x2a9a1b`, `0x2a95c7..0x2a95e0`): domain 0 (`INVALID`
        // for this HAL) fails with `NV_ERR_INVALID_STATE`; VID (`dev_type == 1`) additionally
        // accepts only domains `1` (LOGIC, which conflicts with PWM default below) and `2`
        // (SRAM), rejecting domain `3` (`0x2a9de8`). Valid non-LOGIC entries are skipped.
        let domain = volt_domain_from_idx(hal, rec[1]);
        if domain == 0 || (dev_type == 1 && domain != 2) {
            return None;
        }
        if domain != VOLT_DOMAIN_LOGIC {
            continue;
        }
        if raw_op != 0 {
            continue;
        }
        // `_nv016645rm` (`0x9ca640`): a second DEFAULT (`op = 1`) device on the same
        // rail fails registration with NV_ERR_INVALID_STATE.
        if found.is_some() {
            return None;
        }
        let switch_delay_us = crate::le::idx::u16(rec, 2);
        let freq_hz = crate::le::idx::u32(rec, 4) & 0x00ff_ffff;
        let volt_min_uv = crate::le::idx::u32(rec, 8) & 0x00ff_ffff;
        let volt_max_uv = crate::le::idx::u32(rec, 12) & 0x00ff_ffff;
        let param3 = crate::le::idx::u32(rec, 16);
        let param4 = crate::le::idx::u32(rec, 20);
        let volt_base_uv = sign_extend_volt_22(param3);
        let volt_offset_scale_uv = sign_extend_volt_22(param4);
        // `_nv060676rm` (`0x9cf871..0x9cf89a`) & `_nv016580rm` (`0x9d2eda..0x9d2eec`).
        if switch_delay_us == 0
            || volt_min_uv == 0
            || volt_max_uv == 0
            || volt_min_uv > volt_max_uv
            || volt_base_uv == 0
            || volt_offset_scale_uv == 0
        {
            return None;
        }
        let raw_period = VOLT_UTILSCLK_HZ.checked_div(freq_hz)?;
        if raw_period == 0 || raw_period > VOLT_PWM_PERIOD_MAX {
            return None;
        }
        let volt_step_uv = volt_pwm_step_uv(
            raw_period,
            volt_base_uv,
            volt_offset_scale_uv,
            volt_min_uv,
            volt_max_uv,
            rec[19],
        )?;
        found = Some(VbiosVoltConfig {
            volt_domain_hal: hal,
            logic_rail_idx,
            default_pwm_dev_idx: idx as u8,
            raw_period,
            volt_base_uv,
            volt_offset_scale_uv,
            volt_min_uv,
            volt_max_uv,
            boot_uv,
            volt_step_uv,
        });
    }
    found
}

#[cfg(test)]
#[path = "gv100_pmu_tables_tests.rs"]
mod tests;
