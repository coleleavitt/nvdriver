use super::*;
extern crate std;
use nv_rs_abi::NvStatus;
use std::vec;
use std::vec::Vec;

#[path = "gv100_pwr_policy_type_vectors.rs"]
mod pwr_policy_type_vectors;

// Reconstructed program 4, with synthetic directory addresses.
// The extended-image pointer and padding exercise both levels of stride arithmetic.
const CLK_TABLE: usize = 0x80;
const CLK_HEADER: usize = 9;
const CLK_STRIDE: usize = 13 + 3 * 4 + 2 * 2;
const CLK_P4: usize = CLK_TABLE + CLK_HEADER + 4 * CLK_STRIDE;

fn clk_prog_fixture() -> Vec<u8> {
    let mut rom = vec![0; CLK_P4 + CLK_STRIDE];
    rom[..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 1, 12, 6, 1, 0]);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    rom[12..18].copy_from_slice(&[b'C', 2, 44, 0, 0x20, 0]);
    rom[0x2c] = 0x60;
    rom[CLK_TABLE..CLK_TABLE + CLK_HEADER].copy_from_slice(&[0x10, 9, 13, 5, 4, 3, 2, 2, 0xff]);
    rom[CLK_P4..CLK_P4 + 3].copy_from_slice(&[0x20, 0x78, 0x07]);
    rom[CLK_P4 + 13..CLK_P4 + 25]
        .copy_from_slice(&[1, 95, 0, 0xaa, 5, 90, 0, 0xbb, 3, 93, 0, 0xcc]);
    rom
}

fn fixture_program(rom: &[u8]) -> Option<ClkProgMasterRatio<'_>> {
    parse_clk_prog_master_ratio(rom, 0, 0x50, 0x20, 4)
}

#[test]
fn vbios_selects_the_last_usable_raw_perf_token_per_slot() {
    let mut rom = vec![0u8; 0x10100];
    rom[8..11].copy_from_slice(&[12, 8, 5]);
    // Earlier 16-bit, raw 32-bit, slot-0-only, truncated, null.
    rom[12..52].copy_from_slice(&[
        b'P', 2, 8, 0, 0x80, 0, 0, 0, b'P', 2, 8, 0, 0x10, 0, 1, 0, b'P', 2, 4, 0, 0x90, 0, 0, 0,
        b'P', 2, 8, 0, 0xfc, 0, 1, 0, b'P', 2, 8, 0, 0, 0, 0, 0,
    ]);
    rom[0x90] = 0x41;
    rom[0x10014] = 0x42;
    let vb = Vbios::new(&rom, 0, 0x8000, 0x100).unwrap();
    assert_eq!((vb.table(0), vb.table(4)), (Some(0x41), Some(0x42)));
}

#[test]
fn gv100_program_four_reads_fll_and_slave_ratios_by_domain() {
    let mut rom = clk_prog_fixture();
    let program = fixture_program(&rom).unwrap();
    assert_eq!((program.source, program.max_mhz), (2, 1912));
    assert_eq!(program.slave_ratio_percent(1), Some(95));
    assert_eq!(program.slave_ratio_percent(3), Some(93));
    assert_eq!(program.slave_ratio_percent(5), Some(90));
    assert_eq!(program.slave_ratio_percent(0), None);

    rom[CLK_P4 + 15] = 0xff; // Only the low byte of the slave word is retained.
    rom[CLK_P4 + 2] |= 0xc0; // Base MHz is the full word in _nv013018rm/_nv013019rm.
    let program = fixture_program(&rom).unwrap();
    assert_eq!(program.slave_ratio_percent(1), Some(95));
    assert_eq!(program.max_mhz, 0xc778);
}

#[test]
fn gv100_clk_prog_handles_flag_bit7_duplicate_domains_and_exact_bounds() {
    // Stock _nv013018rm/_nv013019rm treat flags[7] as bOCOVEnabled (valid 0 or 1),
    // flags[6:4] as source (0=PLL, 1=ONE_SRC, 2=NAFLL), and flags[3:0] as type (0=MASTER_RATIO).
    let base_rom = clk_prog_fixture();
    for (flags, expected_source) in [
        (0x00u8, Some(0)),
        (0x10, Some(1)),
        (0x20, Some(2)),
        (0x80, Some(0)),
        (0x90, Some(1)),
        (0xa0, Some(2)),
        (0x30, None),
        (0x70, None),
        (0xb0, None),
        (0xf0, None),
        (0x2f, None), // DISABLED (0xf) is not MASTER_RATIO (and rejected in 1.0 _nv013018rm)
        (0xa1, None), // MASTER_TABLE with bit 7 set
    ] {
        let mut rom = base_rom.clone();
        rom[CLK_P4] = flags;
        assert_eq!(
            fixture_program(&rom).map(|p| p.source),
            expected_source,
            "flags {flags:#04x}"
        );
    }

    // Duplicate domain IDs: _nv020766rm keeps raw order and _nv012735rm/_nv012738rm
    // linearly scan from index 0, so the first matching slave entry wins.
    let mut dup_rom = base_rom.clone();
    dup_rom[CLK_P4 + 13..CLK_P4 + 25]
        .copy_from_slice(&[1, 95, 0xfe, 0xaa, 1, 77, 0x01, 0xbb, 3, 93, 0, 0xcc]);
    let dup = fixture_program(&dup_rom).unwrap();
    assert_eq!(dup.slave_ratio_percent(1), Some(95));
    assert_eq!(dup.slave_ratio_percent(3), Some(93));

    // Exact minimum valid header/record/BIT 'C' v2 bounds + zero slaves + vfs = 0 / 3,
    // and _nv059981rm strict `>` boundary (`pointer <= base` vs `pointer > base`).
    let mut min_rom = vec![0u8; 0x60];
    min_rom[..12].copy_from_slice(&base_rom[..12]);
    // BIT 'C' v2 exact minimum size 24 bytes at 0x20; pointer at 0x2c = 0x40.
    min_rom[12..18].copy_from_slice(&[b'C', 2, 24, 0, 0x20, 0]);
    min_rom[0x2c] = 0x40;
    // Minimal CLK_PROG 1.0 header: header=8, entry=5, count=1, slave=3, slaves=0, vf=2, vfs=0.
    min_rom[0x40..0x48].copy_from_slice(&[0x10, 8, 5, 1, 3, 0, 2, 0]);
    min_rom[0x48..0x4b].copy_from_slice(&[0x80, 0x34, 0x12]);

    // pointer (0x40) == base (0x40): no expansion added (strict `>` per _nv059981rm).
    let at_base = parse_clk_prog_master_ratio(&min_rom, 0, 0x40, 0x10, 0).unwrap();
    assert_eq!((at_base.source, at_base.max_mhz), (0, 0x1234));
    assert_eq!(at_base.slave_ratio_percent(1), None);

    // pointer (0x40) > base (0x3f): adds expansion (0x10) -> 0x50.
    min_rom[0x50..0x58].copy_from_slice(&[0x10, 8, 5, 1, 3, 0, 2, 0]);
    min_rom[0x58..0x5b].copy_from_slice(&[0x90, 0x78, 0x56]);
    let above_base = parse_clk_prog_master_ratio(&min_rom, 0, 0x3f, 0x10, 0).unwrap();
    assert_eq!((above_base.source, above_base.max_mhz), (1, 0x5678));

    // vf < 2 is rejected in _nv013018rm even when vfs == 0; vfs == 3 is accepted.
    let mut bad_vf = min_rom.clone();
    bad_vf[0x46] = 1;
    assert!(parse_clk_prog_master_ratio(&bad_vf, 0, 0x40, 0, 0).is_none());

    min_rom[0x47] = 3; // vfs = 3 -> stride = 5 + 0 + 2 * 3 = 11; end = 0x40 + 8 + 11 = 0x53 <= 0x60
    let max_vfs = parse_clk_prog_master_ratio(&min_rom, 0, 0x40, 0, 0).unwrap();
    assert_eq!((max_vfs.source, max_vfs.max_mhz), (0, 0x1234));

    // BIT 'C' v2 size 23 is rejected (exact boundary below 24).
    min_rom[14] = 23;
    assert!(parse_clk_prog_master_ratio(&min_rom, 0, 0x40, 0, 0).is_none());
}

#[test]
fn gv100_clk_prog_rejects_malformed_directory_header_and_entry() {
    let original = clk_prog_fixture();
    for (at, value) in [
        (0, 0),             // BIT signature
        (11, 0),            // BIT header checksum
        (12, b'P'),         // missing clock token
        (13, 1),            // wrong token version
        (14, 23),           // short clock token (< 24 bytes)
        (16, 0xff),         // out-of-ROM token data
        (0x2c, 0),          // absent program table
        (0x2f, 1),          // out-of-ROM program table
        (CLK_TABLE, 0x35),  // CLK_PROG 3.5
        (CLK_TABLE + 1, 7), // short header
        (CLK_TABLE + 2, 4), // short base
        (CLK_TABLE + 3, 0), // empty table
        (CLK_TABLE + 3, 4), // index outside table
        (CLK_TABLE + 3, 6), // truncated final entry after selected entry
        (CLK_TABLE + 4, 2), // short slave record
        (CLK_TABLE + 6, 1), // short VF record
        (CLK_TABLE + 7, 4), // excessive VF records
        (CLK_P4, 0x21),     // MASTER_TABLE
        (CLK_P4, 0x22),     // slave
        (CLK_P4, 0x2f),     // disabled
        (CLK_P4, 0x30),     // unknown source
    ] {
        let mut rom = original.clone();
        rom[at] = value;
        assert!(fixture_program(&rom).is_none(), "offset {at:#x}");
    }
    for end in 0..original.len() {
        assert!(fixture_program(&original[..end]).is_none(), "end {end}");
    }
    assert!(parse_clk_prog_master_ratio(&original, u32::MAX, 0x50, 0x20, 4).is_none());
    assert!(parse_clk_prog_master_ratio(&original, 0, 0, u32::MAX, 4).is_none());
    assert!(parse_clk_prog_master_ratio(&original, 0, 0x50, 0x20, usize::MAX).is_none());
}

/// Builds every group into a buffer laid out like the super-surface.
fn build(vb: &Vbios<'_>) -> Vec<(usize, Vec<u8>)> {
    let mut out = Vec::new();
    for (i, g) in GROUPS.iter().enumerate() {
        let mut buf = vec![0u8; g.region as usize];
        emit(vb, i, &mut |at, byte| buf[at as usize] = byte).expect("group builds");
        out.push((g.surface as usize, buf));
    }
    out
}

/// Bytes that differ from stock on the reference card: none since 3 Dec (all nine
/// groups byte-identical; several fields are [O] constants, see the module).
const UNRESOLVED_BYTES: usize = 0;

/// Needs the reference card's VBIOS and stock super-surface (not in the repo; stock bytes
/// are not redistributed): NV_RS_V100_VBIOS=<vbios.rom> NV_RS_V100_SURF=<surface.bin>,
/// the surface being the super-surface read back after stock's ninth group SET.
/// The legacy image is 0xe400 bytes and the extended image starts at 0x1fc00 there.
#[test]
fn matches_reference_stock_surface_when_fixture_present() {
    let (Ok(rom), Ok(surf)) = (
        std::env::var("NV_RS_V100_VBIOS"),
        std::env::var("NV_RS_V100_SURF"),
    ) else {
        return;
    };
    let rom = std::fs::read(rom).unwrap();
    let surf = std::fs::read(surf).unwrap();
    let bit = (0..rom.len() - 4)
        .find(|&i| &rom[i..i + 4] == b"BIT\0")
        .unwrap() as u32
        - 2;
    let vb = Vbios::new(&rom, bit, 0xe400, 0x1fc00 - 0xe400).expect("BIT 'P' found");
    let mut differ = 0;
    for ((surface, buf), g) in build(&vb).iter().zip(GROUPS.iter()) {
        let d = buf
            .iter()
            .zip(&surf[*surface..*surface + buf.len()])
            .filter(|(a, b)| a != b)
            .count();
        std::println!("class {:02x}: {} bytes differ of {}", g.class, d, buf.len());
        differ += d;
    }
    assert_eq!(differ, UNRESOLVED_BYTES);
}

#[test]
fn refuses_an_empty_image_without_panicking() {
    let rom = [0u8; 64];
    assert!(Vbios::new(&rom, 0, 0, 0).is_none());
}

/// A pseudo-random VBIOS whose BIT 'P' slots (and the DCB I2C device table) point at
/// in-ROM tables with small headers, so the serializers run on junk entries. Bytes lean
/// towards small values so entry types hit the cases the serializers handle.
fn random_rom(seed: u64) -> Vec<u8> {
    const LEN: usize = 0x4000;
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut rom = vec![0u8; LEN];
    for b in rom.iter_mut() {
        let r = next();
        *b = if r & 1 == 0 {
            (r >> 8) as u8 % 8
        } else {
            (r >> 8) as u8
        };
    }
    // BIT header at 0 (12 bytes, 6-byte tokens, one token): 'P' v2, 0x70 bytes at 0x40.
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x70, 0, 0x40, 0]);
    // DCB at 0x20; its I2C device table pointer (+0x12) is the eleventh table below.
    rom[0x36..0x38].copy_from_slice(&0x20u16.to_le_bytes());
    let slots = [0x00, 0x20, 0x28, 0x2c, 0x38, 0x3c, 0x40, 0x44, 0x4c, 0x6c];
    let mut k = 0;
    while k <= slots.len() {
        let at = 0x100 + k * 0x600;
        if k < slots.len() {
            let p = 0x40 + slots[k];
            rom[p..p + 4].copy_from_slice(&(at as u32).to_le_bytes());
        } else {
            rom[0x32..0x34].copy_from_slice(&(at as u16).to_le_bytes());
        }
        // Header: size 6..=9, then sizes and counts that pass the guards most of the time.
        let r = next();
        rom[at + 1] = 6 + (r % 4) as u8;
        let mut j = 2;
        while j < 6 {
            rom[at + j] = (next() % 48) as u8;
            j += 1;
        }
        k += 1;
    }
    rom
}

const PMGR_DCB: usize = 0x80;
const PMGR_CCB: usize = 0xc0;
const PMGR_GPIO: usize = 0xe0;
const PMGR_I2C: usize = 0x200;
const PMGR_SENSORS: usize = 0x300;
const PMGR_SENSOR_ROW: usize = PMGR_SENSORS + 8;

fn pmgr_rom() -> Vec<u8> {
    let mut rom = vec![0; 0x400];
    rom[8..11].copy_from_slice(&[12, 6, 1]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x70, 0, 0x40, 0]);
    rom[0x36..0x38].copy_from_slice(&(PMGR_DCB as u16).to_le_bytes());
    rom[0x68..0x6c].copy_from_slice(&(PMGR_SENSORS as u32).to_le_bytes());
    rom[PMGR_DCB..PMGR_DCB + 2].copy_from_slice(&[0x41, 35]);
    rom[PMGR_DCB + 6..PMGR_DCB + 10].copy_from_slice(&rom_dcb::DCB_SIGNATURE.to_le_bytes());
    for (field, at) in [(4, PMGR_CCB), (0x0a, PMGR_GPIO), (0x12, PMGR_I2C)] {
        rom[PMGR_DCB + field..PMGR_DCB + field + 2].copy_from_slice(&(at as u16).to_le_bytes());
    }
    // Logical primary slot 0 routes to hardware port 2 at 400 kHz.
    // The secondary slot routes to port 4 at 100 kHz.
    rom[PMGR_CCB..PMGR_CCB + 14]
        .copy_from_slice(&[0x41, 6, 2, 4, 0, 1, 0xe2, 3, 0, 0x30, 0xe4, 3, 0, 0x10]);
    rom[PMGR_GPIO..PMGR_GPIO + 16]
        .copy_from_slice(&[0x41, 6, 2, 5, 0, 0, 28, 0xcb, 0, 0x16, 0, 29, 0xff, 0, 0, 0]);
    rom[PMGR_I2C..PMGR_I2C + 4].copy_from_slice(&[0x40, 4, 34, 4]);
    for i in 0..34 {
        rom[PMGR_I2C + 4 + 4 * i] = 0xff;
    }
    rom[PMGR_I2C + 4..PMGR_I2C + 8].copy_from_slice(&[0x4e, 0x80, 0, 0]);
    rom[PMGR_SENSORS..PMGR_SENSORS + 4].copy_from_slice(&[0x20, 8, 21, 2]);
    rom[PMGR_SENSOR_ROW..PMGR_SENSOR_ROW + 3].copy_from_slice(&[0x11, 0, 1]);
    rom[PMGR_SENSOR_ROW + 15] = 0xcb;
    rom
}

fn pmgr_group(rom: &[u8], class: u8, support: Option<PmgrSensorSupport>) -> (Option<()>, Vec<u8>) {
    let vb = Vbios::new(rom, 0, rom.len() as u32, 0).unwrap();
    let i = GROUPS.iter().position(|g| g.class == class).unwrap();
    let mut bytes = vec![0; GROUPS[i].region as usize];
    let result = emit_with_pmgr_support(&vb, support, i, &mut |off, byte| {
        bytes[off as usize] = byte;
    });
    (result, bytes)
}

#[test]
fn pmgr_i2c_preserves_host_extent_and_filters_the_pmu_mask() {
    let mut rom = pmgr_rom();
    let row = |i: usize| PMGR_I2C + 4 + 4 * i;
    rom[row(14)] = 0x98;
    for (i, ty) in [(15, 0xd0), (16, 0xa1), (32, 0xd2), (33, 0xd3)] {
        rom[row(i)] = ty;
    }
    let (result, bytes) = pmgr_group(&rom, 0x2a, None);
    assert_eq!(result, Some(()));
    assert_eq!(le::idx::u16(&bytes, 4), 15);
    assert_eq!(le::idx::u32(&bytes, 8), 1);
    assert_eq!(bytes[0xf0], 0);
    rom[row(31)..row(31) + 4].copy_from_slice(&[0x4b, 0x22, 0x10, 0]);
    let (result, bytes) = pmgr_group(&rom, 0x2a, None);
    assert_eq!(result, Some(()));
    assert_eq!(le::idx::u16(&bytes, 4), 32);
    assert_eq!(le::idx::u32(&bytes, 8), 0x8000_0001);
    assert_eq!(bytes[0x205], 31);
    assert_eq!(le::idx::u32(&bytes, 0x208), 0x628);
    assert_eq!(bytes[0x20c], 4);
    rom[PMGR_SENSOR_ROW + 1] = 31;
    let (result, bytes) = pmgr_group(&rom, 0x27, Some(PmgrSensorSupport::GV100));
    assert_eq!(result, Some(()));
    assert_eq!(bytes[0x20], 0x4b);
    assert_eq!(bytes[0x2c], 31);
    rom[row(32)] = 0x4e;
    assert_eq!(pmgr_group(&rom, 0x2a, None).0, None);
    rom[PMGR_I2C + 2] = 0;
    let (result, bytes) = pmgr_group(&rom, 0x2a, None);
    assert_eq!(result, Some(()));
    assert_eq!(le::idx::u16(&bytes, 4), 0);
    assert_eq!(le::idx::u32(&bytes, 8), 0);
}

#[test]
fn pmgr_ina3221_gpio_requires_a_unique_configured_event_pin() {
    let mut rom = pmgr_rom();
    let support = Some(PmgrSensorSupport::GV100);
    let check = |rom: &[u8], expected| {
        let (result, bytes) = pmgr_group(rom, 0x27, support);
        assert_eq!(result, Some(()));
        assert_eq!(le::idx::u16(&bytes, 4), 1);
        assert_eq!(le::idx::u32(&bytes, 8), 1);
        assert_eq!(le::idx::u16(&bytes, 0x2e), 1);
        assert_eq!(le::idx::u32(&bytes, 0x40), expected);
    };
    check(&rom, 2);
    rom[PMGR_GPIO + 12] = 0x37;
    rom[PMGR_GPIO + 14] = 0x16;
    check(&rom, 0);
    rom[PMGR_GPIO + 14] = 0;
    check(&rom, 2);
    rom[PMGR_GPIO + 9] = 0;
    check(&rom, 0);
}

#[test]
fn pmgr_sensor_admission_refuses_before_first_row_write() {
    let good = pmgr_rom();
    let support = Some(PmgrSensorSupport::GV100);
    let reject = |rom: &[u8], support| {
        let vb = Vbios::new(rom, 0, rom.len() as u32, 0).unwrap();
        let i = GROUPS.iter().position(|g| g.class == 0x27).unwrap();
        let result = emit_with_pmgr_support(&vb, support, i, &mut |_, _| {
            panic!("rejected sensor row wrote to the sink");
        });
        assert_eq!(result, None);
    };
    reject(&good, None);
    reject(
        &good,
        Some(PmgrSensorSupport {
            ina3221: false,
            sensor_4b: true,
        }),
    );
    let mut rom = good.clone();
    rom[PMGR_I2C + 4] = 0x4b;
    reject(
        &rom,
        Some(PmgrSensorSupport {
            ina3221: true,
            sensor_4b: false,
        }),
    );
    for change in [
        (PMGR_DCB + 6, 0),
        (PMGR_DCB, 0x43),
        (0x36, 0),
        (PMGR_DCB + 0x13, 0),
        (PMGR_I2C, 0x41),
        (PMGR_I2C + 1, 3),
        (PMGR_I2C + 3, 2),
        (PMGR_SENSOR_ROW, 3),
        (PMGR_SENSOR_ROW + 1, 1),
        (PMGR_SENSOR_ROW + 1, 32),
        (PMGR_I2C + 4, 0x4c),
        (PMGR_I2C + 4, 0x30),
        (PMGR_I2C + 4, 0xa1),
        (PMGR_SENSORS + 1, 3),
        (PMGR_SENSORS + 2, 12),
        (PMGR_SENSORS + 2, 45),
        (PMGR_SENSORS, 0x00),
        (PMGR_SENSORS, 0x10),
        (PMGR_SENSORS, 0x30),
        (PMGR_SENSORS, 0x40),
        (PMGR_SENSORS, 0xf0),
    ] {
        let mut rom = good.clone();
        rom[change.0] = change.1;
        reject(&rom, support);
    }
    for stride in [13, 16, 17, 20, 21, 44] {
        let mut rom = good.clone();
        rom[PMGR_SENSORS + 2] = stride;
        rom[PMGR_SENSORS + 3] = 1;
        let end = PMGR_SENSOR_ROW + usize::from(stride);
        assert_eq!(pmgr_group(&rom[..end], 0x27, support).0, Some(()));
        reject(&rom[..end - 1], support);
    }
    let mut rom = good;
    rom[PMGR_SENSORS + 3] = 1;
    rom[PMGR_I2C + 4] = 0x4b;
    for stride in [17, 21] {
        rom[PMGR_SENSORS + 2] = stride;
        let end = PMGR_SENSOR_ROW + usize::from(stride);
        assert_eq!(pmgr_group(&rom[..end], 0x27, support).0, Some(()));
        reject(&rom[..end - 1], support);
    }
    rom[PMGR_DCB + 0x12..PMGR_DCB + 0x14].copy_from_slice(&0x3fau16.to_le_bytes());
    rom[0x3fa..0x3fe].copy_from_slice(&[0x40, 4, 1, 4]);
    assert_eq!(pmgr_group(&rom, 0x2a, None).0, None);
    reject(&rom, support);
}

/// Junk VBIOS tables: every group is refused or written inside its region, never a
/// panic (an overflowing offset or shift panics here, as tests build with overflow
/// checks), and every serializer really writes on some inputs, so the check is live.
#[test]
fn writes_stay_inside_each_region() {
    let mut written = [0usize; GROUPS.len()];
    let mut seed = 1u64;
    while seed <= 4000 {
        let rom = random_rom(seed);
        let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).expect("token found");
        for (i, g) in GROUPS.iter().enumerate() {
            let mut n = 0usize;
            let _ = emit(&vb, i, &mut |at, _| {
                assert!(at < g.region, "class {:02x} wrote {at:#x}", g.class);
                n += 1;
            });
            written[i] += n;
        }
        // The copy-out shape and the SET group come from one reading of the table.
        if let Some((mask, _)) = pwr_device_status_shape(&vb) {
            let mut hdr = [0u8; 12];
            let idx = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
            if emit(&vb, idx, &mut |at, b| {
                if (at as usize) < hdr.len() {
                    hdr[at as usize] = b;
                }
            })
            .is_some()
            {
                assert_eq!(hdr[8..12], mask.to_le_bytes());
            }
        }
        seed += 1;
    }
    let pmgr = pmgr_rom();
    for (g, n) in GROUPS.iter().zip(written) {
        if matches!(g.class, 0x27 | 0x2a) {
            // Valid PMGR headers are deliberately rare in the junk-ROM corpus.
            let (ok, bytes) = pmgr_group(&pmgr, g.class, Some(PmgrSensorSupport::GV100));
            assert_eq!(ok, Some(()));
            assert!(bytes.iter().any(|&byte| byte != 0));
        } else {
            assert!(n > 0, "class {:02x} never wrote a byte", g.class);
        }
    }
}

/// Stock's twelve recorded requests (the nine SETs and three PWR_DEVICE copy-outs) have
/// these non-zero bytes and lengths, nothing else. [O]
#[test]
fn requests_match_the_recorded_stock_requests() {
    let stock: [(usize, u8, u8, u8); 10] = [
        (0x434, 0x13, 0x1c, 0),
        (0x124, 0x13, 0x1b, 0),
        (0x1f4, 0x13, 0x19, 0),
        (0x124, 0x13, 0x1a, 0),
        (0x24, 0x18, 0x2a, 0),
        (0x44, 0x18, 0x26, 0),
        (0x404, 0x18, 0x27, 0),
        (0x164, 0x18, 0x28, 0),
        (0x1f4, 0x18, 0x29, 0),
        (0x74, 0x18, 0x28, 1),
    ];
    for (cmd, &(len, unit, class, copy_out)) in stock.iter().enumerate() {
        assert_eq!(request_len(cmd), Some(len), "cmd {cmd}");
        assert!(len <= REQUEST_MAX);
        for i in 0..len {
            let want = match i {
                1 => unit,
                4 => 0x1b,
                0x10 => class,
                0x11 => copy_out,
                _ => 0,
            };
            assert_eq!(request_byte(cmd, i), want, "cmd {cmd} byte {i:#x}");
        }
    }
    assert_eq!(request_len(COPY_OUT_CMD + 1), None);
}

/// Stock's copy-out region on the reference card has exactly nine non-zero bytes. [O]
#[test]
fn copy_out_region_matches_the_recorded_stock_span() {
    let mut nonzero = Vec::new();
    for i in 0..COPY_OUT.region as usize {
        let b = copy_out_byte(0x83, 7, i);
        if b != 0 {
            nonzero.push((i, b));
        }
    }
    assert_eq!(
        nonzero,
        vec![
            (0, 0x01),
            (1, 0xff),
            (2, 0x28),
            (4, 0x08),
            (8, 0x83),
            (0xc10, 0x01),
            (0xc11, 0xff),
            (0xc12, 0xff),
            (0xc14, 0x07),
        ]
    );
}

#[test]
fn status_shape_matches_reference_card_when_fixture_present() {
    let Ok(rom) = std::env::var("NV_RS_V100_VBIOS") else {
        return;
    };
    let rom = std::fs::read(rom).unwrap();
    let bit = (0..rom.len() - 4)
        .find(|&i| &rom[i..i + 4] == b"BIT\0")
        .unwrap() as u32
        - 2;
    let vb = Vbios::new(&rom, bit, 0xe400, 0x1fc00 - 0xe400).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83, 7)));
}

/// A BIT header at 0 with one 'P' v2 token whose data (at 0x40) is `p_size` bytes long.
fn rom_with_p(p_size: u16) -> Vec<u8> {
    let mut rom = vec![0u8; 0x400];
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    let [lo, hi] = p_size.to_le_bytes();
    rom[12..18].copy_from_slice(&[0x50, 2, lo, hi, 0x40, 0]);
    rom
}

#[test]
fn fan_policy_candidates_keep_declared_slots_and_explicit_channels() {
    const TABLE: usize = 0x180;
    let mut rom = rom_with_p(0x60);
    rom.resize(0x900, 0);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    rom[0x9c..0xa0].copy_from_slice(&(TABLE as u32).to_le_bytes());
    let expected = Gv100FanPolicyCandidate {
        cooler_slot: 3,
        thermal_channel_slot: None,
        sampling_period_ms: 200,
        use_pwm: true,
    };
    for (stride, header) in [(33, 4), (53, 5), (54, 6)] {
        rom[TABLE..].fill(0);
        rom[TABLE..TABLE + 4].copy_from_slice(&[0x10, header, stride, 2]);
        let row = TABLE + usize::from(header) + usize::from(stride);
        rom[row..row + 5].copy_from_slice(&[1, 0, 3, 0xc8, 0]);
        if stride == 54 {
            rom[row + 53] = 0xff;
        }
        let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
        let view = vbios.gv100_fan_policy_candidates().unwrap();
        assert_eq!(view.candidate_at(0), None);
        assert_eq!(view.candidate_at(1), Some(expected));
        assert_eq!(view.candidate_at(2), None);
    }

    rom[TABLE + 3] = 33;
    let last = TABLE + 6 + 31 * 54;
    rom[last..last + 5].copy_from_slice(&[1, 1, 3, 0xc8, 0]);
    rom[last + 53] = 31;
    let overflow = last + 54;
    rom.copy_within(last..last + 54, overflow);
    let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
    let view = vbios.gv100_fan_policy_candidates().unwrap();
    assert_eq!(
        view.candidate_at(31),
        Some(Gv100FanPolicyCandidate {
            thermal_channel_slot: Some(31),
            use_pwm: false,
            ..expected
        })
    );
    assert_eq!(view.candidate_at(32), None);

    for (field, invalid) in [(0, 2), (2, 32), (3, 0), (53, 32)] {
        let saved = rom[last + field];
        rom[last + field] = invalid;
        let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
        assert_eq!(
            vbios
                .gv100_fan_policy_candidates()
                .unwrap()
                .candidate_at(31),
            None
        );
        rom[last + field] = saved;
    }
    for (field, invalid) in [(0, 0x20), (1, 3), (2, 32), (3, 255)] {
        let saved = rom[TABLE + field];
        rom[TABLE + field] = invalid;
        let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
        assert!(vbios.gv100_fan_policy_candidates().is_none());
        rom[TABLE + field] = saved;
    }

    // The later short token has a valid table pointer within its payload.
    rom[10] = 2;
    rom[11] = rom[11].wrapping_sub(1);
    rom[18..24].copy_from_slice(&[b'P', 2, 0x5f, 0, 0xc0, 0]);
    rom[0x11c..0x120].copy_from_slice(&(TABLE as u32).to_le_bytes());
    let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
    assert!(vbios.gv100_fan_policy_candidates().is_none());
}

fn fan_policy_reference_rom() -> (Vec<u8>, [usize; 3]) {
    const COOLERS: usize = 0x100;
    const DEVICES: usize = 0x160;
    const CHANNELS: usize = 0x180;
    const POLICIES: usize = 0x200;
    let mut rom = rom_with_p(0x60);
    rom.resize(0x900, 0);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    for (field, table) in [
        (0x14, DEVICES),
        (0x48, CHANNELS),
        (0x58, COOLERS),
        (0x5c, POLICIES),
    ] {
        rom[0x40 + field..0x44 + field].copy_from_slice(&(table as u32).to_le_bytes());
    }
    rom[COOLERS..COOLERS + 4].copy_from_slice(&[0x10, 4, 22, 3]);
    let cooler = COOLERS + 4 + 2 * 22;
    rom[cooler] = 2;
    rom[cooler + 14..cooler + 18].copy_from_slice(&[0x4c, 0x04, 0xba, 0x0e]);
    rom[DEVICES..DEVICES + 10].copy_from_slice(&[0x10, 4, 3, 2, 1, 0, 0, 0x70, 2, 0]);
    rom[CHANNELS..CHANNELS + 4].copy_from_slice(&[0x10, 9, 5, 4]);
    let channel = CHANNELS + 9 + 3 * 5;
    rom[channel..channel + 4].copy_from_slice(&[1, 0, 0, 0]);
    rom[POLICIES..POLICIES + 4].copy_from_slice(&[0x10, 4, 54, 32]);
    let policy = POLICIES + 4 + 31 * 54;
    rom[policy..policy + 5].copy_from_slice(&[1, 1, 2, 200, 0]);
    rom[policy + 53] = 3;
    (rom, [cooler, channel, policy])
}

#[test]
fn fan_policy_references_check_cooler_mode_and_explicit_channel() {
    let (mut rom, [cooler, channel, policy]) = fan_policy_reference_rom();
    let reference = |rom: &[u8], slot| {
        Vbios::new(rom, 0, 0x900, 0)
            .unwrap()
            .gv100_fan_policy_reference_at(slot)
    };
    let want = Gv100FanPolicyReference {
        policy: Gv100FanPolicyCandidate {
            cooler_slot: 2,
            thermal_channel_slot: Some(3),
            sampling_period_ms: 200,
            use_pwm: false,
        },
        cooler_class: 2,
        rpm_bounds: (1100, 3770),
    };
    assert_eq!(reference(&rom, 31), Some(want));
    assert_eq!(reference(&rom, 0), None);
    assert_eq!(reference(&rom, 32), None);
    for (field, bad) in [
        (policy + 2, 1),     // cooler hole
        (policy + 2, 3),     // absent cooler ordinal
        (cooler, 1),         // PWM-only cooler for an RPM policy
        (cooler, 3),         // unsupported cooler
        (cooler + 15, 0xff), // reversed RPM bounds
        (policy + 53, 2),    // channel hole
        (policy + 53, 4),    // absent channel ordinal
        (channel + 1, 2),    // absent thermal device
        (channel + 2, 10),   // invalid GPU provider
        (channel + 3, 0x80), // unsupported channel target
    ] {
        let saved = core::mem::replace(&mut rom[field], bad);
        assert_eq!(reference(&rom, 31), None, "ROM byte {field:#x}");
        rom[field] = saved;
    }

    rom[channel + 1] = 1;
    assert_eq!(reference(&rom, 31), Some(want));
    rom[channel + 2] = 1; // GPC SCI has only provider 0.
    assert_eq!(reference(&rom, 31), None);
    rom[channel + 2] = 0;
    rom[cooler] = 1;
    rom[policy + 1] = 0;
    let pwm = Gv100FanPolicyReference {
        policy: Gv100FanPolicyCandidate {
            use_pwm: true,
            ..want.policy
        },
        cooler_class: 1,
        ..want
    };
    assert_eq!(reference(&rom, 31), Some(pwm));
    rom[cooler] = 2;
    assert_eq!(
        reference(&rom, 31),
        Some(Gv100FanPolicyReference {
            cooler_class: 2,
            ..pwm
        })
    );

    // An unspecified channel stays unspecified even with no channel table.
    rom[policy + 53] = 0xff;
    rom[0x88..0x8c].fill(0);
    assert_eq!(
        reference(&rom, 31),
        Some(Gv100FanPolicyReference {
            policy: Gv100FanPolicyCandidate {
                thermal_channel_slot: None,
                ..pwm.policy
            },
            cooler_class: 2,
            ..pwm
        })
    );
}

#[test]
fn fan_policy_channel_row_needs_one_named_gpu_channel() {
    let (mut rom, [_, channel, policy]) = fan_policy_reference_rom();
    let named = |rom: &[u8]| {
        Vbios::new(rom, 0, 0x900, 0)
            .unwrap()
            .gv100_fan_policy_channel_row()
    };
    rom[channel + 2..channel + 4].copy_from_slice(&[5, 1]);
    // Provider 5, type 1, -40 to 150 C, unity scaling without an adjustment row.
    let mut row = [0; THERM_CHANNEL_ENTRY_BYTES];
    row[..0x14].copy_from_slice(&[
        1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0xd8, 0xff, 0xff, 0, 0x96, 0, 0,
    ]);
    (row[0x1c], row[0x25]) = (1, 5);
    assert_eq!(named(&rom), Some((3, row)));

    // A second policy may name the same channel, or none, but not another valid one.
    rom.copy_within(channel..channel + 5, 0x189);
    let second = policy - 54;
    rom.copy_within(policy..policy + 54, second);
    let (same, no) = (Some((3, row)), None);
    for (value, want) in [(3, same), (0xff, same), (0, no), (32, no), (0xfe, no)] {
        rom[second + 53] = value;
        assert_eq!(named(&rom), want, "second policy names {value}");
    }
    // One that `candidate_at` refuses counts too: a sampling period of 0, cooler 32, or row 32.
    rom[second + 53] = 0;
    for (field, bad) in [(second + 3, 0), (second + 2, 32)] {
        let saved = core::mem::replace(&mut rom[field], bad);
        assert_eq!(named(&rom), None, "second policy, byte {field:#x}");
        rom[field] = saved;
    }
    rom.copy_within(second..second + 54, policy + 54);
    rom[second] = 0;
    assert_eq!(named(&rom), same, "32 rows");
    rom[0x203] = 33;
    assert_eq!(named(&rom), None, "policy in row 32");
    rom[0x203] = 32;
    // A 53-byte row has no channel byte: stock reads it only beyond 0x35 (`0x2b4931`).
    (rom[0x202], rom[0x204]) = (53, 1);
    assert_eq!(named(&rom), None, "53-byte rows");
    (rom[0x202], rom[0x204]) = (54, 0);

    for (field, bad) in [
        (policy, 0),         // no type-1 policy
        (policy + 53, 0xff), // no explicit channel
        (policy + 53, 2),    // channel hole
        (channel + 1, 1),    // a device other than the GPU
        (0x164, 2),          // device 0 is not the GPU
        (channel + 2, 10),   // invalid GPU provider
        (0x9c + 1, 0xff),    // policy table outside the ROM
        (0x88, 0),           // no valid channel table
    ] {
        let saved = core::mem::replace(&mut rom[field], bad);
        assert_eq!(named(&rom), None, "ROM byte {field:#x}");
        rom[field] = saved;
    }

    // Slot 16 has a valid ROM row, but the driver's group ends at slot 15.
    rom.copy_within(channel..channel + 5, 0x189 + 15 * 5);
    rom.copy_within(channel..channel + 5, 0x189 + 16 * 5);
    rom[0x183] = 17;
    for (value, want) in [(15, Some((15, row))), (16, None)] {
        rom[policy + 53] = value;
        assert_eq!(named(&rom), want, "channel {value}");
    }
}

fn fan_policy_set_row_rom() -> (Vec<u8>, [usize; 3]) {
    let (mut rom, offsets @ [_, _, policy]) = fan_policy_reference_rom();
    let row = &mut rom[policy..policy + 54];
    row[1] = 0b111; // RPM mode with both fan-stop bits set.
    row[5..13].copy_from_slice(&[0x42, 0, 0xbe, 0xff, 0x23, 0x2b, 10, 1]);
    row[13..20].copy_from_slice(&[0, 2, 0x80, 0, 50, 50, 50]);
    for (point, temperature) in [1u16, 2, 3].into_iter().enumerate() {
        let start = 21 + 4 * point;
        row[start..start + 2].copy_from_slice(&temperature.to_le_bytes());
        row[start + 2..start + 4].copy_from_slice(&1100u16.to_le_bytes());
    }
    row[33..50].copy_from_slice(&[
        0x23, 1, 0x34, 2, 0x78, 0x56, 0x34, 0x12, 0x21, 0x43, 0x65, 0x87, 0x65, 0x04, 3, 0, 0xff,
    ]);
    (rom, offsets)
}

#[test]
fn fan_policy_set_row_serializes_nonzero_fan_stop() {
    let (mut rom, [_, channel, policy]) = fan_policy_set_row_rom();
    let write = |rom: &[u8], slot, out: &mut [u8; GV100_FAN_POLICY_SET_ROW_BYTES]| {
        Vbios::new(rom, 0, 0x900, 0)
            .unwrap()
            .write_gv100_fan_policy_set_row(slot, out)
    };

    let mut out = [0xa5; GV100_FAN_POLICY_SET_ROW_BYTES];
    let mut expected = [0u8; GV100_FAN_POLICY_SET_ROW_BYTES];
    expected[0] = 1;
    expected[5..7].copy_from_slice(&[3, 2]);
    expected[8] = 200;
    expected[0x1c..0x1e].copy_from_slice(&[10, 1]);
    expected[0x44..0x46].copy_from_slice(&[1, 1]);
    expected[0x60] = 0xff;
    for (offset, value) in [
        (0x10, 0x42u32),
        (0x14, 0xffbe),
        (0x18, 0x2b23),
        (0x20, 1024),
        (0x24, 4096),
        (0x28, 16),
        (0x2c, 32768),
        (0x30, 1100),
        (0x48, 2328),
        (0x4c, 4512),
        (0x50, 0x12345678),
        (0x54, 0x87654321),
        (0x58, 0x465),
        (0x5c, 2929),
    ] {
        expected[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(write(&rom, 31, &mut out), Some(()));
    assert_eq!(out, expected);
    rom[policy + 1] = 0b011;
    expected[0x45] = 0;
    assert_eq!(write(&rom, 31, &mut out), Some(()));
    assert_eq!(out, expected);

    for (field, bad) in [
        (policy + 2, 1),    // cooler hole
        (channel, 0),       // channel hole
        (policy + 53, 255), // missing thermal reference
        (policy + 49, 1),   // unresolved power topology reference
        (policy + 25, 0),   // invalid second temperature
    ] {
        let saved = core::mem::replace(&mut rom[field], bad);
        assert_eq!(write(&rom, 31, &mut out), None, "ROM byte {field:#x}");
        assert_eq!(out, expected);
        rom[field] = saved;
    }
    assert_eq!(write(&rom, 0, &mut out), None);
    assert_eq!(out, expected);
}

#[test]
fn fan_policy_group_image_preserves_sparse_slots_and_publishes_only_on_success() {
    use Gv100FanPolicyGroupMode::{InitialRomV1, RestoreRomV1};

    let (mut rom, [_, _, last]) = fan_policy_set_row_rom();
    let table = last - 31 * 54 - 4;
    let first = table + 4 + 2 * 54;
    rom.copy_within(last..last + 54, first);
    rom[first + 3] = 10;
    rom[table + 4 + 7 * 54] = 2; // A non-type-1 hole.
    let write = |rom: &[u8], mode, out: &mut [u8; GV100_FAN_POLICY_GROUP_BYTES]| {
        Vbios::new(rom, 0, 0x900, 0)
            .unwrap()
            .write_gv100_fan_policy_group_image(mode, out)
    };

    let mut expected = [0; GV100_FAN_POLICY_GROUP_BYTES];
    expected[..0x10].copy_from_slice(&[1, 0xff, 0x17, 0, 32, 0, 0, 0, 4, 0, 0, 0x80, 1, 0, 0, 0]);
    let (rows, _) = expected[0x10..].as_chunks_mut::<GV100_FAN_POLICY_SET_ROW_BYTES>();
    let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
    for slot in [2, 31] {
        assert_eq!(
            vbios.write_gv100_fan_policy_set_row(slot, &mut rows[usize::from(slot)]),
            Some(())
        );
    }
    assert_ne!(rows[2], rows[31]);
    let mut out = [0xa5; GV100_FAN_POLICY_GROUP_BYTES];
    assert_eq!(write(&rom, InitialRomV1, &mut out), Some(()));
    assert_eq!(out, expected);
    expected[0x0c] = 0;
    assert_eq!(write(&rom, RestoreRomV1, &mut out), Some(()));
    assert_eq!(out, expected);

    // A late row with a bad reference must leave a prior successful image intact.
    rom[last + 2] = 1;
    assert_eq!(write(&rom, InitialRomV1, &mut out), None);
    assert_eq!(out, expected);
    rom[last + 2] = 2;

    rom.copy_within(last..last + 54, last + 54);
    rom[table + 3] = 33;
    assert_eq!(write(&rom, RestoreRomV1, &mut out), None);
    assert_eq!(out, expected);
    rom[last + 54] = 0;
    assert_eq!(write(&rom, RestoreRomV1, &mut out), Some(()));
    assert_eq!(out, expected);

    rom[first] = 0;
    rom[last] = 0;
    assert_eq!(write(&rom, RestoreRomV1, &mut out), None);
    assert_eq!(out, expected);
}

struct FanCoolerRegisters {
    config: Result<u32, NvStatus>,
    events: Result<u32, NvStatus>,
    reads: Vec<u32>,
}

impl RegisterIo for FanCoolerRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reads.push(offset);
        match offset {
            0x118f10 => self.config,
            0x204b0 => self.events,
            _ => panic!("read of {offset:#x}"),
        }
    }

    fn write32(&mut self, offset: u32, _: u32) -> Result<(), NvStatus> {
        panic!("write of {offset:#x}")
    }
}

const FAN_COOLERS: usize = 0x900;
const FAN_COOLER_ROW: usize = FAN_COOLERS + 4 + 2 * 26;
const FAN_GPIO: usize = 0xd40;
const SCI_FAN_ON: u32 = 0x0800_0000;

/// Type-2 cooler 2 on the `SCI_FAN` pin and policy 31, which targets it.
fn fan_cooler_set_row_rom() -> (Vec<u8>, [usize; 3]) {
    const TABLE: usize = FAN_COOLERS;
    const ROW: usize = FAN_COOLER_ROW;
    const DCB: usize = 0xd00;
    const GPIO: usize = FAN_GPIO;

    let (mut rom, offsets) = fan_policy_set_row_rom();
    rom.resize(0xe00, 0);
    rom[0x98..0x9c].copy_from_slice(&(TABLE as u32).to_le_bytes());
    rom[TABLE..TABLE + 4].copy_from_slice(&[0x10, 4, 26, 3]);
    rom[ROW..ROW + 26].copy_from_slice(&[
        2, 1, 10, 90, 0x3d, 3, 0, 0x10, 0, 0, 0x09, 0xa8, 0x61, 0, 0xa0, 0x0b, 0xa0, 0x0f, 0, 0x12,
        0xb8, 0x0b, 0, 80, 0xa5, 0xa5,
    ]);
    rom[0x36..0x38].copy_from_slice(&(DCB as u16).to_le_bytes());
    rom[DCB..DCB + 2].copy_from_slice(&[0x41, 35]);
    rom[DCB + 6..DCB + 10].copy_from_slice(&rom_dcb::DCB_SIGNATURE.to_le_bytes());
    rom[DCB + 10..DCB + 12].copy_from_slice(&(GPIO as u16).to_le_bytes());
    rom[GPIO..GPIO + 4].copy_from_slice(&[0x41, 6, 2, 5]);
    // The PWM row uses the alias 0x7b of function 0x09.
    rom[GPIO + 6..GPIO + 16].copy_from_slice(&[21, 0x3d, 0, 0, 0, 16, 0x7b, 0, 0, 0xa0]);
    (rom, offsets)
}

#[test]
fn fan_cooler_set_row_reads_platform_fields_and_refuses_without_writing() {
    const TABLE: usize = FAN_COOLERS;
    const ROW: usize = FAN_COOLER_ROW;
    const GPIO: usize = FAN_GPIO;
    const PWM: usize = GPIO + 6 + 5;
    const CONFIG: u32 = SCI_FAN_ON;
    const EVENTS: u32 = 0x1234_5678;
    const BOTH: &[u32] = &[0x118f10, 0x204b0];
    const LOST: Result<u32, NvStatus> = Err(NvStatus(0x0f));

    let (mut rom, _) = fan_cooler_set_row_rom();
    let encode = |rom: &[u8], slot, config, events, out: &mut _| {
        let mut io = FanCoolerRegisters {
            config,
            events,
            reads: Vec::new(),
        };
        let vbios = Vbios::new(rom, 0, 0x900, 0).unwrap();
        let done = vbios.write_gv100_fan_cooler_set_row(slot, &mut io, out);
        (done, io.reads)
    };
    let mut expected = [0; GV100_FAN_COOLER_SET_ROW_BYTES];
    expected[0] = 2;
    expected[6..9].copy_from_slice(&[1, 3, 21]);
    expected[0x34] = 1;
    for (at, value) in [
        (0x0c, 2976u32),
        (0x10, 4000),
        (0x14, 6554),
        (0x18, 58982),
        (0x1c, 1080),
        (0x20, EVENTS),
        (0x24, 52429),
        (0x28, 2_929_687),
        (0x30, 10),
        (0x38, 0x1200),
    ] {
        expected[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut out = [0xa5; GV100_FAN_COOLER_SET_ROW_BYTES];
    let all = encode(&rom, 2, Ok(CONFIG), Ok(EVENTS), &mut out);
    assert_eq!(all, (Some(()), BOTH.to_vec()));
    assert_eq!(out, expected);

    // An active-high pin, a maximum of 100 %, and no hold: the mask register
    // is not touched, and a MAXFAN duty above the maximum is still written.
    let mut other = rom.clone();
    other[PWM + 4] = 0xe0;
    other[ROW + 3] = 100;
    other[ROW + 20..ROW + 24].copy_from_slice(&[0, 0, 0, 101]);
    expected[0x34] = 0;
    expected[0x18..0x1c].copy_from_slice(&[0, 0, 1, 0]);
    expected[0x20..0x2c].copy_from_slice(&[0, 0, 0, 0, 0x8f, 2, 1, 0, 0, 0, 0, 0]);
    let no_hold = encode(&other, 2, Ok(CONFIG), LOST, &mut out);
    assert_eq!(no_hold, (Some(()), BOTH[..1].to_vec()));
    assert_eq!(out, expected);

    let mut refuse = |rom: &[u8], slot, config, events, reads: usize, what: &str| {
        let refused = encode(rom, slot, config, events, &mut out);
        assert_eq!(refused, (None, BOTH[..reads].to_vec()), "{what}");
        assert_eq!(out, expected, "{what}");
    };
    for (config, events, reads, what) in [
        (Ok(!CONFIG & 0x7fff_ffff), Ok(EVENTS), 1, "bit 27 clear"),
        (LOST, Ok(EVENTS), 1, "failed source read"),
        (Ok(0xbadf_1100), Ok(EVENTS), 1, "source fault word"),
        (Ok(CONFIG), LOST, 2, "failed mask read"),
        (Ok(CONFIG), Ok(0xbadf_1100), 2, "mask fault word"),
        (Ok(CONFIG), Ok(0), 2, "zero mask with a hold"),
    ] {
        refuse(&rom, 2, config, events, reads, what);
    }
    for (field, bad, reads, what) in [
        (ROW, 1, 0, "type 1"),
        (ROW + 2, 90, 0, "equal duty bounds"),
        (ROW + 3, 101, 0, "maximum duty over 100 %"),
        (ROW + 5, 0, 0, "tach rate"),
        (ROW + 7, 0x20, 0, "scale"),
        (ROW + 8, 1, 0, "scale offset"),
        (ROW + 15, 0x0f, 0, "equal RPM bounds"),
        (ROW + 19, 0, 0, "tach gain"),
        (ROW + 22, 1, 0, "floor duty"),
        (ROW + 23, 0, 0, "no MAXFAN duty"),
        (ROW + 23, 91, 0, "MAXFAN duty over the maximum"),
        (ROW + 4, 0x3e, 0, "no tach pin"),
        (ROW + 10, 0x0a, 0, "no PWM pin"),
        (PWM + 2, 0x5e, 0, "THERM_PWM source"),
        (PWM, 17, 1, "other pin"),
        (PWM + 4, 0x80, 1, "output not enabled when off"),
        (ROW + 12, 0x01, 1, "period over 13 bits"),
        (GPIO, 0x40, 0, "GPIO table version"),
    ] {
        let mut bad_rom = rom.clone();
        bad_rom[field] = bad;
        refuse(&bad_rom, 2, Ok(CONFIG), Ok(EVENTS), reads, what);
    }
    for stride in [25, 27] {
        let mut bad_rom = rom.clone();
        bad_rom[TABLE + 2] = stride;
        bad_rom.copy_within(ROW..ROW + 26, TABLE + 4 + 2 * usize::from(stride));
        refuse(&bad_rom, 2, Ok(CONFIG), Ok(EVENTS), 0, "row length");
    }
    rom[TABLE + 3] = 33;
    rom.copy_within(ROW..ROW + 26, TABLE + 4 + 32 * 26);
    refuse(&rom, 0, Ok(CONFIG), Ok(EVENTS), 0, "hole");
    refuse(&rom, 32, Ok(CONFIG), Ok(EVENTS), 0, "slot 32");
    // The last slot, with the MAXFAN duty equal to the maximum.
    rom[ROW + 23] = 90;
    rom.copy_within(ROW..ROW + 26, TABLE + 4 + 31 * 26);
    let last = encode(&rom, 31, Ok(CONFIG), Ok(EVENTS), &mut out);
    assert_eq!((last.0, &out[0x24..0x28]), (Some(()), &out[0x18..0x1c]));

    // The group of slots 2 and 31, where only slot 2 has a hold.
    const LAST: usize = TABLE + 4 + 31 * 26;
    rom[LAST + 20..LAST + 22].fill(0);
    let read = |rom: &[u8], config, events| {
        let mut io = FanCoolerRegisters {
            config,
            events,
            reads: Vec::new(),
        };
        let vbios = Vbios::new(rom, 0, 0x900, 0).unwrap();
        (vbios.read_gv100_fan_cooler_words(&mut io), io.reads)
    };
    // Stages into a dirty surface through a sink that fails at call `fail`.
    let stage = |rom: &[u8], words, fail| {
        let (mut surface, mut calls) = ([0xa5; 0xa10], 0);
        let vbios = Vbios::new(rom, 0, 0x900, 0).unwrap();
        let staged = vbios.stage_gv100_fan_cooler_group(words, |at, bytes| {
            calls += 1;
            surface[at as usize - 0x10650..][..bytes.len()].copy_from_slice(bytes);
            (calls != fail).then_some(())
        });
        (staged.map(|staged| staged.group()), calls, surface)
    };
    let (words, reads) = read(&rom, Ok(CONFIG), Ok(EVENTS));
    assert_eq!(reads, BOTH);
    let words = words.unwrap().unwrap();
    let untouched = (None, 0, [0xa5; 0xa10]);
    assert_eq!(stage(&rom, words, 0), untouched, "slot 32");
    rom[TABLE + 3] = 32;
    let mut image = [0; 0xa10];
    image[..0x10].copy_from_slice(&[1, 0xff, 0x16, 0, 32, 0, 0, 0, 4, 0, 0, 0x80, 0, 0, 0, 0]);
    let (rows, _) = image[0x10..].as_chunks_mut();
    for slot in [2usize, 31] {
        let row = &mut rows[slot];
        encode(&rom, slot as u8, Ok(CONFIG), Ok(EVENTS), row);
    }
    assert_eq!(
        stage(&rom, words, 0),
        (Some(GV100_FAN_COOLER_GROUP), 33, image)
    );
    // The header goes last: a failed row leaves the old one, and no failed write gives a proof.
    let (staged, _, surface) = stage(&rom, words, 32);
    assert_eq!((staged, &surface[..0x10]), (None, &[0xa5; 0x10][..]));
    assert_eq!(stage(&rom, words, 33).0, None, "header write");

    let off = read(&rom, Ok(0), Ok(EVENTS)).0.unwrap();
    assert_eq!(stage(&rom, off.unwrap(), 0), untouched, "source off");
    let mut bad_rom = rom.clone();
    bad_rom[LAST] = 1;
    assert_eq!(stage(&bad_rom, words, 0), untouched, "last row type 1");
    bad_rom[LAST] = 2;
    bad_rom[TABLE + 1] = 5;
    bad_rom.copy_within(TABLE + 4..TABLE + 4 + 32 * 26, TABLE + 5);
    assert_eq!(stage(&bad_rom, words, 0), untouched, "5-byte header");
    assert_eq!(read(&bad_rom, LOST, LOST).0, None, "not passive");
    let lost = [read(&rom, LOST, Ok(EVENTS)), read(&rom, Ok(CONFIG), LOST)];
    assert!(lost.iter().all(|(words, _)| words.is_none()));
    rom[ROW] = 0;
    rom[LAST] = 3;
    assert_eq!(read(&rom, LOST, LOST), (Some(None), vec![]));
    assert_eq!(stage(&rom, words, 0), untouched, "no cooler");
    rom[0x98..0x9c].fill(0);
    assert_eq!(read(&rom, LOST, LOST), (Some(None), vec![]), "no table");
}

#[test]
fn fan_table_summary_is_passive_only_for_tables_it_can_read() {
    use crate::gpu::fan_cooler::{
        verified_summary,
        VbiosCoolingConfig::{self, *},
    };
    const ROW: usize = FAN_COOLER_ROW;
    const COOLERS: usize = FAN_COOLERS;
    const POLICIES: usize = 0x200;
    const PWM_PIN: usize = FAN_GPIO + 6 + 5 + 1;

    let classify = |rom: &[u8], config, events| {
        let mut io = FanCoolerRegisters {
            config,
            events,
            reads: Vec::new(),
        };
        let vbios = Vbios::new(rom, 0, 0x900, 0).unwrap();
        let summary = vbios.gv100_fan_table_summary(&mut io);
        let class = VbiosCoolingConfig::from_summary(summary);
        (class, summary, io.reads)
    };
    let (rom, [_, channel, policy]) = fan_cooler_set_row_rom();
    let sci = classify(&rom, Ok(SCI_FAN_ON), Ok(0x60));
    assert_eq!(sci.0, Active { sci_fan: true });
    let masks = verified_summary(1 << 2, 1 << 31, 1 << 2, 1 << 2);
    assert_eq!((sci.1, sci.2), (masks, vec![0x118f10, 0x204b0]));

    // An active cooler whose source is not confirmed is unknown.
    for (config, events) in [
        (Ok(!SCI_FAN_ON & 0x7fff_ffff), Ok(0x60)),
        (Ok(0xbadf_1100), Ok(0x60)),
        (Err(NvStatus(0x0f)), Ok(0x60)),
        (Ok(SCI_FAN_ON), Ok(0)),
    ] {
        let (class, summary, _) = classify(&rom, config, events);
        assert!(summary.unrecognized_cooler_present);
        assert_eq!(class, Unknown, "{config:?} {events:?}");
    }

    let edit = |base: &[u8], edits: &[(usize, u8)]| {
        let mut rom = base.to_vec();
        for &(at, value) in edits {
            rom[at] = value;
        }
        rom
    };
    // Rows of type 0, no rows, and zero pointers are passive without a
    // register read. 0x98 and 0x9c hold the two table pointers.
    let holes = edit(&rom, &[(ROW, 0), (policy, 0), (PWM_PIN, 0xff)]);
    let no_tables = edit(&holes, &[(0x98, 0), (0x99, 0), (0x9c, 0), (0x9d, 0)]);
    for passive in [
        &holes,
        &no_tables,
        &edit(&holes, &[(COOLERS + 3, 0), (POLICIES + 3, 0)]),
        &edit(&holes, &[(COOLERS + 3, 33)]),
    ] {
        let expected = (ConfirmedPassive, verified_summary(0, 0, 0, 0), vec![]);
        assert_eq!(classify(passive, Ok(SCI_FAN_ON), Ok(0x60)), expected);
    }

    for (base, edits, what) in [
        (&holes, &[(PWM_PIN, 0x09)][..], "fan pin without tables"),
        (&no_tables, &[(PWM_PIN, 0x7b)], "fan pin, no table pointers"),
        // Bit 6 of a row's first byte: stock does not register such a pin.
        (
            &holes,
            &[(PWM_PIN - 1, 0x40), (PWM_PIN, 0x09)],
            "fan pin with the skip flag",
        ),
        (&holes, &[(FAN_GPIO, 0x40)], "GPIO table version"),
        (&holes, &[(0x37, 0)], "no DCB"),
        (&holes, &[(COOLERS, 0x20)], "cooler version"),
        (&holes, &[(COOLERS + 1, 5)], "cooler header of 5 bytes"),
        (&holes, &[(COOLERS + 1, 3)], "cooler header"),
        (&holes, &[(COOLERS + 2, 21)], "cooler row length"),
        (&holes, &[(COOLERS + 3, 255)], "cooler table past the ROM"),
        (&holes, &[(0x99, 0x0f)], "cooler pointer past the ROM"),
        (&holes, &[(POLICIES, 0x20)], "policy version"),
        (&holes, &[(POLICIES + 2, 32)], "policy row length"),
        (&holes, &[(0x9d, 0x0f)], "policy pointer past the ROM"),
        (&holes, &[(14, 0x5c)], "short BIT P token"),
        (&holes, &[(ROW, 1)], "type-1 cooler"),
        (&holes, &[(ROW, 3)], "unknown cooler type"),
        (&holes, &[(policy, 2)], "unknown policy type"),
        (&rom, &[(ROW, 0)], "policy without its cooler"),
        (&rom, &[(policy, 0)], "cooler without a policy"),
        (&rom, &[(policy + 2, 1)], "policy on another cooler"),
        (&rom, &[(policy + 2, 32)], "policy on cooler 32"),
        (&rom, &[(channel, 0)], "policy without its channel"),
        (&rom, &[(ROW - 26, 3)], "unknown type beside the cooler"),
    ] {
        let (class, ..) = classify(&edit(base, edits), Ok(SCI_FAN_ON), Ok(0x60));
        assert_eq!(class, Unknown, "{what}");
    }

    // `fan_slots` shifts by the slot: the encoders must refuse a used row 32.
    let mut far = edit(&rom, &[(COOLERS + 3, 33)]);
    far.copy_within(ROW..ROW + 26, COOLERS + 4 + 32 * 26);
    let (class, summary, _) = classify(&far, Ok(SCI_FAN_ON), Ok(0x60));
    assert_eq!((class, summary.active_cooler_mask), (Unknown, 1 << 2));
    let mut far = edit(&rom, &[(POLICIES + 3, 33)]);
    far.copy_within(policy..policy + 54, POLICIES + 4 + 32 * 54);
    far[policy] = 0;
    let (class, summary, _) = classify(&far, Ok(SCI_FAN_ON), Ok(0x60));
    assert_eq!((class, summary.active_policy_mask), (Unknown, 0));

    // The words read once at open give the same summary.
    let vbios = Vbios::new(&rom, 0, 0x900, 0).unwrap();
    let mut io = FanCoolerRegisters {
        config: Ok(SCI_FAN_ON),
        events: Ok(0x60),
        reads: Vec::new(),
    };
    let mut words = vbios.read_gv100_fan_cooler_words(&mut io).unwrap().unwrap();
    assert_eq!(vbios.gv100_fan_table_summary(&mut words), sci.1);

    // Two valid policies: stock refuses the table on GV100.
    let mut two = rom.clone();
    two.copy_within(policy..policy + 54, POLICIES + 4);
    let (class, summary, _) = classify(&two, Ok(SCI_FAN_ON), Ok(0x60));
    assert_eq!((class, summary), (Unknown, Default::default()));
}

#[test]
fn gpu_thermal_rom_preserves_group_slots_and_last_adjustment() {
    const BASE: u32 = 0x100;
    const EXPANSION: u32 = 0x20;
    const DEVICES: usize = 0x160;
    const CHANNELS: usize = 0x180;
    const ADJUSTMENTS: usize = 0x260;
    let mut rom = rom_with_p(0x50);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    for (field, offset) in [(0x54, DEVICES), (0x88, CHANNELS), (0x8c, ADJUSTMENTS)] {
        rom[field..field + 4].copy_from_slice(&(offset as u32 - EXPANSION).to_le_bytes());
    }
    rom[DEVICES..DEVICES + 10].copy_from_slice(&[0x10, 4, 3, 2, 1, 0, 0, 0x70, 0, 0]);
    rom[CHANNELS..CHANNELS + 4].copy_from_slice(&[0x10, 9, 5, 21]);
    for (slot, bytes) in [
        (0, [1, 1, 5, 0, 0]),     // Another thermal device.
        (18, [1, 0, 2, 1, 0]),    // A sparse device-0 slot above the legacy 16.
        (19, [1, 0, 5, 0x80, 0]), // Invalid target.
        (20, [1, 0, 10, 0, 0]),   // Invalid GPU provider.
    ] {
        let at = CHANNELS + 9 + slot * 5;
        rom[at..at + 5].copy_from_slice(&bytes);
    }
    rom[ADJUSTMENTS..ADJUSTMENTS + 14]
        .copy_from_slice(&[0x10, 4, 5, 2, 18, 2, 1, 0, 0, 18, 0, 1, 0x80, 0xff]);

    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    let channels = vb.gv100_gpu_thermal_channels().unwrap();
    let sentinel = [0x5a; THERM_CHANNEL_ENTRY_BYTES];
    let mut row = sentinel;
    for slot in [0, 1, 17, 21, u8::MAX] {
        assert_eq!(channels.write_group_slot(slot, &mut row), Some(false));
        assert_eq!(row, sentinel);
    }
    for slot in [19, 20] {
        assert_eq!(channels.write_group_slot(slot, &mut row), None);
        assert_eq!(row, sentinel);
    }
    assert_eq!(channels.write_group_slot(18, &mut row), Some(true));
    assert_eq!((row[0x04], row[0x0a], row[0x1c], row[0x25]), (1, 1, 1, 2));
    assert_eq!(le::idx::u16(&row, 0x06), 0x0100);
    assert_eq!(le::idx::u16(&row, 0x08), 0xff80);
    assert_eq!(le::idx::u32(&row, 0x0c) as i32, (-256 << 8) - 128);
    assert_eq!(le::idx::u32(&row, 0x10), 0xfff8 - 128);

    // Stock requires the 20-dword layout even when the channel pointer fits.
    rom[14] = 0x4c;
    rom[0x8c..0x90].fill(0);
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    assert!(
        vb.gv100_gpu_thermal_channels().is_none(),
        "short thermal token"
    );

    // A later short token shadows a full one. A full later token with a zero
    // adjustment pointer uses defaults even if the earlier table is malformed.
    rom[14] = 0x50;
    rom.copy_within(0x40..0x90, 0x90);
    rom[0x8c..0x90].copy_from_slice(&(ADJUSTMENTS as u32 - EXPANSION).to_le_bytes());
    rom[10] = 2;
    rom[11] = rom[11].wrapping_sub(1);
    rom[18..24].copy_from_slice(&[b'P', 2, 0x4f, 0, 0x90, 0]);
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    assert!(
        vb.gv100_gpu_thermal_channels().is_none(),
        "shadowed thermal token"
    );

    rom[20] = 0x50;
    for pointer in [0, rom.len() - 0x4f, rom.len()] {
        rom[22..24].copy_from_slice(&(pointer as u16).to_le_bytes());
        let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
        assert!(
            vb.gv100_gpu_thermal_channels().is_none(),
            "inadmissible thermal token at {pointer:#x}"
        );
    }
    rom[22..24].copy_from_slice(&0x90u16.to_le_bytes());
    rom[ADJUSTMENTS] = 0xff;
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    let channels = vb.gv100_gpu_thermal_channels().unwrap();
    assert_eq!(channels.write_group_slot(18, &mut row), Some(true));
    assert_eq!((row[0x04], le::idx::u16(&row, 0x08)), (0, 0));

    rom[10] = 1;
    rom[11] = rom[11].wrapping_add(1);
    // The first row matches slot 18, but four bytes cannot hold its offset.
    rom[ADJUSTMENTS..ADJUSTMENTS + 4].copy_from_slice(&[0x10, 4, 4, 1]);
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    assert!(
        vb.gv100_gpu_thermal_channels().is_none(),
        "adjustment stride"
    );
    rom[ADJUSTMENTS..ADJUSTMENTS + 4].copy_from_slice(&[0xff, 4, 5, 2]);
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    assert!(vb.gv100_gpu_thermal_channels().is_none());
    rom[0x8c..0x90].fill(0);
    rom[CHANNELS + 3] = 0xff;
    let vb = Vbios::new(&rom, 0, BASE, EXPANSION).unwrap();
    assert!(vb.gv100_gpu_thermal_channels().is_none());
}

#[test]
fn thermal_device_candidates_keep_rom_ordinals_and_require_caller_admission() {
    use pmu_volt::THERM_DEVICE_ENTRY_BYTES;

    const DEVICES: usize = 0x180;
    let mut rom = rom_with_p(0x50);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    let device_pointer = (DEVICES as u32).to_le_bytes();
    rom[0x54..0x58].copy_from_slice(&device_pointer);
    rom[DEVICES..DEVICES + 4].copy_from_slice(&[0x10, 4, 3, 33]);
    for (slot, data) in [
        (0, [0x01, 0, 0]),
        (1, [0x02, 0, 0]),
        (4, [0x03, 0xfe, 0]),
        (9, [0x72, 3, 0]),
        (18, [0x70, 3, 0]),
        (31, [0x71, 0xfe, 0]),
        (32, [0x02, 5, 0]),
    ] {
        let row = DEVICES + 4 + slot * 3;
        rom[row..row + 3].copy_from_slice(&data);
    }

    let vbios = Vbios::new(&rom, 0, 0x400, 0).unwrap();
    let candidates = vbios.gv100_thermal_device_candidates().unwrap();
    let dirty = [0xa5; THERM_DEVICE_ENTRY_BYTES];
    let mut out = dirty;
    for slot in [0, 2, 9, 32, u8::MAX] {
        assert_eq!(candidates.candidate_at(slot), None);
        assert_eq!(
            candidates.write_admitted_slot(slot, |_, _| panic!("absent candidate"), &mut out),
            None,
        );
        assert_eq!(out, dirty);
    }
    assert_eq!(
        candidates.write_admitted_slot(1, |_, _| false, &mut out),
        None
    );
    assert_eq!(out, dirty);

    for (slot, class, selector, selector_byte) in [
        (1, 0x02, Some(0), 0),
        (4, 0x03, None, 0),
        (18, 0x10, Some(3), 3),
        (31, 0x11, None, 0),
    ] {
        let expected_candidate = Gv100ThermalDeviceCandidate { class, selector };
        assert_eq!(candidates.candidate_at(slot), Some(expected_candidate));
        let mut out = dirty;
        let mut expected = [0; THERM_DEVICE_ENTRY_BYTES];
        expected[0] = class;
        expected[6] = selector_byte;
        assert_eq!(
            candidates.write_admitted_slot(
                slot,
                |index, candidate| (index, candidate) == (slot, expected_candidate),
                &mut out,
            ),
            Some(())
        );
        assert_eq!(out, expected);
    }

    rom[DEVICES + 2] = 2;
    let vbios = Vbios::new(&rom, 0, 0x400, 0).unwrap();
    assert!(vbios.gv100_thermal_device_candidates().is_none());
    rom[DEVICES + 2] = 3;
    rom[DEVICES + 3] = u8::MAX;
    let vbios = Vbios::new(&rom, 0, 0x400, 0).unwrap();
    assert!(vbios.gv100_thermal_device_candidates().is_none());

    // A short later token shadows the full one even though the old table is valid.
    rom[DEVICES + 3] = 33;
    rom[10] = 2;
    rom[11] = rom[11].wrapping_sub(1);
    rom[18..24].copy_from_slice(&[b'P', 2, 0x4f, 0, 0x90, 0]);
    rom[0xa4..0xa8].copy_from_slice(&device_pointer);
    let vbios = Vbios::new(&rom, 0, 0x400, 0).unwrap();
    assert!(
        vbios.gv100_thermal_device_candidates().is_none(),
        "short final thermal token with a valid device-table pointer"
    );
}

#[test]
fn thermal_channel_reference_checks_original_slots_and_admission() {
    const DEVICES: usize = 0x140;
    const CHANNELS: usize = 0x200;
    let mut rom = rom_with_p(0x50);
    rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
    rom[0x54..0x58].copy_from_slice(&(DEVICES as u32).to_le_bytes());
    rom[0x88..0x8c].copy_from_slice(&(CHANNELS as u32).to_le_bytes());
    // Slot 2 uses 1.5x scaling and a -0.5 C offset.
    rom[0x8c..0x90].copy_from_slice(&0x300u32.to_le_bytes());
    rom[0x300..0x309].copy_from_slice(&[0x10, 4, 5, 1, 2, 0x80, 1, 0x80, 0xff]);
    rom[DEVICES..DEVICES + 4].copy_from_slice(&[0x10, 4, 3, 33]);
    rom[CHANNELS..CHANNELS + 4].copy_from_slice(&[0x10, 9, 5, 33]);
    for (slot, kind, selector) in [
        (0, 1, 0),
        (2, 2, 0),
        (6, 0x72, 3),
        (9, 3, 0xff),
        (14, 0x70, 3),
        (31, 0x71, 0xff),
        (32, 2, 1),
    ] {
        let start = DEVICES + 4 + slot * 3;
        rom[start..start + 3].copy_from_slice(&[kind, selector, 0]);
    }
    for (slot, class, device, provider, flags) in [
        (0, 1, 0, 1, 0),
        (1, 2, 2, 0, 0),
        (2, 1, 2, 1, 2),
        (3, 1, 4, 0, 0),
        (4, 1, 6, 0, 0),
        (5, 1, 32, 0, 0),
        (6, 1, 2, 2, 0),
        (7, 1, 9, 1, 0),
        (8, 1, 2, 0, 0x80),
        (9, 1, 2, 0, 5),
        (22, 1, 9, 0, 0),
        (27, 1, 14, 0, 0),
        (31, 1, 31, 0, 3),
        (32, 1, 2, 0, 0),
    ] {
        let start = CHANNELS + 9 + slot * 5;
        rom[start..start + 5].copy_from_slice(&[class, device, provider, flags, 0]);
    }
    let vbios = Vbios::new(&rom, 0, 0x400, 0).unwrap();
    let references = vbios.gv100_thermal_channel_references().unwrap();
    let dirty = [0xa5; THERM_CHANNEL_ENTRY_BYTES];
    let mut out = dirty;
    for slot in [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 32, 255] {
        assert_eq!(references.reference_at(slot), None, "slot {slot}");
        assert_eq!(
            references.write_admitted_channel(slot, |_, _| panic!("invalid slot {slot}"), &mut out),
            None,
        );
        assert_eq!(out, dirty);
    }
    for (slot, device_slot, class, selector, provider, channel_type, bounds) in [
        (2, 2, 2, Some(0), 1, 2, (-40i32 << 8, 150i32 << 8)),
        (22, 9, 3, None, 0, 0, (-256 << 8, 255 << 8)),
        (27, 14, 0x10, Some(3), 0, 0, (0, 127 << 8)),
        (31, 31, 0x11, None, 0, 3, (0, 127 << 8)),
    ] {
        let expected = Gv100ThermalChannelReference {
            device_slot,
            device: Gv100ThermalDeviceCandidate { class, selector },
            provider,
            channel_type,
            provider_bounds: bounds,
        };
        assert_eq!(references.reference_at(slot), Some(expected));
        let mut out = dirty;
        assert_eq!(
            references.write_admitted_channel(slot, |_, _| false, &mut out),
            None
        );
        assert_eq!(out, dirty);
        assert_eq!(
            references.write_admitted_channel(
                slot,
                |ordinal, reference| (ordinal, reference) == (slot, expected),
                &mut out,
            ),
            Some(()),
        );
        let mut row = [0; THERM_CHANNEL_ENTRY_BYTES];
        row[0] = 1;
        row[7] = 1;
        row[0x0a] = 1;
        row[0x0c..0x10].copy_from_slice(&bounds.0.to_le_bytes());
        row[0x10..0x14].copy_from_slice(&bounds.1.to_le_bytes());
        row[0x1c] = channel_type;
        row[0x24] = device_slot;
        row[0x25] = provider;
        if slot == 2 {
            row[4..0x0a].copy_from_slice(&[1, 0, 0x80, 1, 0x80, 0xff]);
            row[0x0c..0x14].copy_from_slice(&[0x80, 0xc3, 0xff, 0xff, 0x80, 0xe0, 0, 0]);
        }
        assert_eq!(out, row, "slot {slot}");
    }
}

#[test]
fn gpu_thermal_device0_projection_checks_sparse_slots_and_publishes_header_last() {
    use pmu_volt::THERM_CHANNEL_HDR_BYTES;

    let mut rom_rows = [[0; 5]; 33];
    rom_rows[18] = [1, 0, 2, 1, 0];
    rom_rows[31] = [1, 0, 9, 4, 0];
    rom_rows[32] = [1, 1, 1, 0, 0];
    let project = |rom_rows: &[[u8; 5]], out: &mut [u8; GV100_THERM_CHANNEL_PROJECTION_BYTES]| {
        Gv100GpuThermalChannels(ThermChannelTables {
            channels: RomRows {
                bytes: rom_rows.as_flattened(),
                stride: 5,
            },
            adjustments: None,
        })
        .write_device0_projection(out)
    };

    let mut out = [0xa5; GV100_THERM_CHANNEL_PROJECTION_BYTES];
    assert_eq!(project(&rom_rows, &mut out), Some(0x8004_0000));
    let (header, rows) = out.split_at(THERM_CHANNEL_HDR_BYTES);
    let mut expected = [0; THERM_CHANNEL_HDR_BYTES];
    expected[..12].copy_from_slice(&[2, 1, 0x23, 0, 32, 0, 0, 0, 0, 0, 4, 0x80]);
    assert_eq!(header, expected);
    let (rows, _) = rows.as_chunks::<THERM_CHANNEL_ENTRY_BYTES>();
    for (slot, row) in rows.iter().enumerate() {
        match slot {
            18 => assert_eq!((row[0], row[0x1c], row[0x25]), (1, 1, 2)),
            31 => assert_eq!((row[0], row[0x1c], row[0x25]), (1, 4, 9)),
            _ => assert_eq!(row, &[0; THERM_CHANNEL_ENTRY_BYTES], "hole at {slot}"),
        }
    }

    // With a valid header already in scratch, each failure must invalidate it.
    for (slot, row) in [(32, [1, 0, 1, 0, 0]), (31, [1, 0, 10, 0, 0])] {
        let mut rejected = rom_rows;
        rejected[slot] = row;
        let mut scratch = out;
        assert_eq!(project(&rejected, &mut scratch), None);
        assert_eq!(
            scratch[..THERM_CHANNEL_HDR_BYTES],
            [0; THERM_CHANNEL_HDR_BYTES]
        );
    }
    assert_eq!(project(&[[0; 5]], &mut out), None);
    assert_eq!(out, [0; GV100_THERM_CHANNEL_PROJECTION_BYTES]);
}

#[test]
fn thermal_channel_group_image_requires_admission_and_publishes_atomically() {
    use pmu_volt::{Gv100ThermDeviceClass::*, THERM_CHANNEL_HDR_BYTES};

    let devices = [
        [1, 0, 0],
        [2, 0, 0],
        [3, 0, 0],
        [0x70, 3, 0],
        [0x71, 0, 0],
        [0, 0, 0],
        [0x41, 0, 0],
        [0x47, 0, 0], // In-range kind mapped to class zero.
        [0x74, 0, 0],
        [0x72, 0, 0],
    ];
    let adjustments = [2, 0x80, 1, 0x80, 0xff];
    let mut channels = [[0; 5]; 33];
    let selected = [
        (0, Gpu),
        (2, I2cMax6649),
        (7, GpuGpcCombined),
        (19, GpuGpcSci),
        (31, Hbm2Combined),
    ];
    channels[1] = [2, 6, 0, 0, 0];
    for (device, (slot, _)) in selected.into_iter().enumerate() {
        channels[slot] = [1, device as u8, 0, 2, 0];
    }
    let build = |devices: &[[u8; 3]],
                 channels: &[[u8; 5]],
                 skip_missing,
                 decline,
                 out: &mut [u8; GV100_THERM_CHANNEL_GROUP_BYTES]| {
        let view = Gv100ThermalChannelReferences {
            devices: Gv100ThermalDeviceCandidates {
                devices: RomRows {
                    bytes: devices.as_flattened(),
                    stride: 3,
                },
            },
            tables: ThermChannelTables {
                channels: RomRows {
                    bytes: channels.as_flattened(),
                    stride: 5,
                },
                adjustments: Some(RomRows {
                    bytes: &adjustments,
                    stride: 5,
                }),
            },
        };
        let mut admitted = 0u32;
        let result = view.write_therm_channel_group_image(
            skip_missing,
            |slot, reference| {
                assert_ne!(reference.device_slot, 0);
                assert_eq!(reference.device_slot, channels[usize::from(slot)][1]);
                admitted |= 1 << slot;
                Some(slot) != decline
            },
            out,
        );
        (result, admitted)
    };
    let write = |rows: &[_], skip, decline, out: &mut _| build(&devices, rows, skip, decline, out);
    let mut expected = [0; GV100_THERM_CHANNEL_GROUP_BYTES];
    expected[..12].copy_from_slice(&[2, 1, 0x23, 0, 32, 0, 0, 0, 0x85, 0, 8, 0x80]);
    let (rows, _) =
        expected[THERM_CHANNEL_HDR_BYTES..].as_chunks_mut::<THERM_CHANNEL_ENTRY_BYTES>();
    for (device, (slot, class)) in selected.into_iter().enumerate() {
        let cal = (slot == 2).then_some(ThermChannelCalibration {
            scaling: 0x180,
            offset_sw: -128,
        });
        assert_eq!(
            pmu_volt::write_gv100_therm_channel_device_entry_calibrated(
                &mut rows[slot],
                2,
                device as u8,
                class,
                0,
                cal,
            ),
            Some(())
        );
    }
    assert_eq!(
        &rows[2][0x0c..0x14],
        &[0x80, 0xc3, 0xff, 0xff, 0x80, 0xe0, 0, 0]
    );
    let mask = 0x8008_0085;
    let mut out = [0xa5; GV100_THERM_CHANNEL_GROUP_BYTES];
    assert_eq!(
        write(&channels, false, None, &mut out),
        (Some(mask), mask & !1)
    );
    assert_eq!(out, expected);
    assert_eq!(
        write(&channels, true, Some(31), &mut out),
        (None, mask & !1)
    );
    assert_eq!(out, expected);

    for missing in [5, 7, 8, 10] {
        channels[30] = [1, missing, 0, 0, 0];
        assert_eq!(write(&channels, false, None, &mut out).0, None);
        assert_eq!(out, expected);
        assert_eq!(
            write(&channels, true, None, &mut out),
            (Some(mask), mask & !1)
        );
        assert_eq!(out, expected);
    }
    for rejected in [
        [1, 6, 0, 0, 0],
        [1, 9, 0, 0, 0],
        [1, 4, 1, 0, 0],
        [1, 4, 0, 5, 0],
        [1, 4, 0, 0x80, 0],
    ] {
        channels[30] = rejected;
        assert_eq!(write(&channels, true, None, &mut out).0, None);
        assert_eq!(out, expected);
    }
    channels[30] = [0; 5];
    channels[32] = [1, 5, 0, 0, 0];
    assert_eq!(
        write(&channels, true, None, &mut out),
        (Some(mask), mask & !1)
    );
    assert_eq!(out, expected);
    assert_eq!(write(&channels, false, None, &mut out), (None, 0));
    assert_eq!(out, expected);
    for present in [0, 1] {
        channels[32][1] = present;
        assert_eq!(write(&channels, true, None, &mut out), (None, 0));
        assert_eq!(out, expected);
    }
    assert_eq!(write(&[[0; 5]], true, None, &mut out), (None, 0));
    assert_eq!(out, expected);

    let (gpu, missing0) = ([[1, 0, 0]], [[0, 0, 0], [3, 0, 0]]);
    let both = [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0]];
    for (devices, channels, skip, mask) in [
        (&[[2, 0, 0]][..], &both[..1], false, None), // Device 0 is not kind 1.
        (&missing0, &both, true, Some(2)),
        (&missing0, &both, false, None),
        (&gpu, &[[0; 5], [1, 0, 9, 4, 0]], false, Some(2)), // Under 32 rows.
    ] {
        let mut out = [0xa5; GV100_THERM_CHANNEL_GROUP_BYTES];
        assert_eq!(build(devices, channels, skip, None, &mut out).0, mask);
        assert_eq!(out.iter().all(|&byte| byte == 0xa5), mask.is_none());
    }
}

#[test]
fn rom_device_missing_matches_the_stock_class_map() {
    // _nv013051rm's map (.rodata+0x4c4bd40, by kind - 1): 01..05 to the same class,
    // 20..21 to 06..07, 40..46 to 08..0e, 60 to 0f, 70..73 to 10..13, the rest to 0.
    let mapped = [1..=5, 0x20..=0x21, 0x40..=0x46, 0x60..=0x60, 0x70..=0x73];
    for kind in 0..=255 {
        let (bytes, stride) = (&[kind, 0, 0][..], 3);
        let devices = RomRows { bytes, stride };
        let missing = Gv100ThermalDeviceCandidates { devices }.rom_device_missing(0);
        let has_class = mapped.iter().any(|kinds| kinds.contains(&kind));
        assert_eq!(missing, !has_class, "{kind:#x}");
    }
}

#[test]
fn table_slots_past_the_declared_p_data_are_absent() {
    let mut rom = rom_with_p(4);
    // Slot 0x3c holds a plausible in-ROM pointer, but the token declares 4 data bytes.
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, 0x400, 0).expect("token found");
    assert_eq!(vb.table(0x3c), None);
    assert_eq!(vb.table(0x00), Some(0));
    let mut rom = rom_with_p(0x40);
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, 0x400, 0).expect("token found");
    assert_eq!(vb.table(0x3c), Some(0x100));
}

#[test]
fn sparse_type_tables_are_refused() {
    let t = |types: &'static [u8]| move |k: usize| types.get(k).copied();
    assert_eq!(contiguous_count(3, t(&[1, 1, 0])), Some(2));
    assert_eq!(contiguous_count(3, t(&[2, 2, 2])), Some(3));
    assert_eq!(contiguous_count(3, t(&[0, 0, 0])), Some(0));
    assert_eq!(contiguous_count(3, t(&[1, 0, 1])), None);
    assert_eq!(contiguous_count(3, t(&[2, 0, 2])), None);
    assert_eq!(contiguous_count(3, t(&[1, 1])), None, "short table");
}

#[test]
fn pstate_sub_entries_that_spill_into_the_next_record_are_refused() {
    // P slot 0x00 -> pstate table at 0x100: header 6 bytes, base 3, 1 entry, sub 6 bytes.
    let pstate = |sn: u8| {
        let mut rom = rom_with_p(0x80);
        rom[0x40..0x44].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x100..0x106].copy_from_slice(&[0x10, 6, 3, 1, 6, sn]);
        rom
    };
    let pstate_index = GROUPS.iter().position(|g| g.class == 0x1c).unwrap();
    for (sn, fits) in [(86u8, true), (87, false)] {
        let mut rom = pstate(sn);
        rom.resize(0x2000, 0);
        let vb = Vbios::new(&rom, 0, 0x2000, 0).expect("token found");
        let built = emit(&vb, pstate_index, &mut |_, _| {});
        assert_eq!(built.is_some(), fits, "sn = {sn}");
    }
}

/// PWR_DEVICE slot count = highest device index + 1: 8 for the reference board's mask
/// (0x83), 16 for the #136 PCIe board's (0x83ff), where a fixed 8 faulted the PMU.
#[test]
fn pwr_device_slots_follow_the_highest_device() {
    assert_eq!(pwr_device_slots(0x83), 8);
    assert_eq!(pwr_device_slots(0x83ff), 16);
    assert_eq!(pwr_device_slots(0x1), 1);
    assert_eq!(pwr_device_slots(0x8000_0000), 32);
    assert_eq!(copy_out_byte(0x83ff, 7, 4), 16);
}

/// A PWR_DEVICE table (P slot 0x3c -> 0x100: header 6 bytes, 22-byte entries, 20 entries)
/// with these entry types and, for type 2, these input pairs.
fn rom_with_pwr_devices(types: &[u8], inputs: &[(usize, u8, u8)]) -> Vec<u8> {
    let mut rom = rom_with_p(0x80);
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    rom[0x100..0x106].copy_from_slice(&[0x20, 6, 22, 20, 0, 0]);
    for (i, &ty) in types.iter().enumerate() {
        rom[0x106 + i * 22] = ty;
    }
    for &(i, a, b) in inputs {
        rom[0x106 + i * 22 + 14] = a;
        rom[0x106 + i * 22 + 15] = b;
    }
    rom
}

fn pwr_device_header(rom: &[u8]) -> Option<[u8; 12]> {
    let vb = Vbios::new(rom, 0, rom.len() as u32, 0).expect("token found");
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut hdr = [0u8; 12];
    emit(&vb, index, &mut |at, b| {
        if (at as usize) < hdr.len() {
            hdr[at as usize] = b;
        }
    })?;
    Some(hdr)
}

#[test]
fn pwr_device_header_count_is_derived_from_the_table() {
    // The reference board's shape: devices 0, 1 (type 1) and 7 (type 2, inputs 5 and 6).
    let reference = rom_with_pwr_devices(&[1, 1, 0, 0, 0, 0, 0, 2], &[(7, 5, 6)]);
    let hdr = pwr_device_header(&reference).expect("reference shape builds");
    assert_eq!(hdr[4], 8);
    assert_eq!(hdr[8..12], 0x83u32.to_le_bytes());
    let vb = Vbios::new(&reference, 0, reference.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83, 7)));

    // One type-2 device, a type-1 device at index 15: the count follows it to 16.
    let mut types = [0u8; 16];
    types[0] = 1;
    types[7] = 2;
    types[15] = 1;
    let wide = rom_with_pwr_devices(&types, &[(7, 5, 6)]);
    let hdr = pwr_device_header(&wide).expect("one type-2 device builds");
    assert_eq!(hdr[4], 16);
    assert_eq!(hdr[8..12], 0x8081u32.to_le_bytes());
}

#[test]
fn pwr_channel_poll_mask_includes_quadro_channel_ten() {
    let mut types = [0; 16];
    types[..=10].fill(1);
    types[15] = 1;
    let mut channels = rom_with_pwr_devices(&types, &[]);
    let ch10 = 0x106 + 10 * 22;
    channels[ch10 + 6..ch10 + 8].copy_from_slice(&0x1800u16.to_le_bytes());

    // The PMGR fixture has a flagged 0x11 sensor referencing I2C device 0x4e.
    let mut rom = pmgr_rom();
    let table = rom.len() as u32;
    rom.extend_from_slice(&channels[0x100..]);
    rom[0x7c..0x80].copy_from_slice(&table.to_le_bytes());
    let emit_channels = |rom: &[u8]| pmgr_group(rom, 0x28, None);
    let (status, payload) = emit_channels(&rom);
    assert_eq!(status, Some(()));
    use crate::le::idx;
    assert_eq!(idx::u32(&payload, 0x1c), 0x0000_87ff);
    let entry = 0x30 + 10 * 0x150;
    assert_eq!(idx::u32(&payload, entry + 0x0c), 0x1000);
    assert_eq!(idx::u32(&payload, entry + 0x18), 0x1800);
    rom[PMGR_SENSOR_ROW] = 1;
    assert_eq!(emit_channels(&rom), (Some(()), payload));

    for offset in [PMGR_DCB + 6, PMGR_I2C] {
        let mut invalid = rom.clone();
        invalid[offset] = 0;
        assert_eq!(emit_channels(&invalid).0, None);
    }
    rom[0x68..0x6c].fill(0);
    rom[0x36..0x38].fill(0);
    let (status, payload) = emit_channels(&rom);
    assert_eq!(status, Some(()));
    assert_eq!(idx::u32(&payload, 0x1c), 0xff);
}

/// The #136 PCIe board without a trailing `PWR_CHRELATIONSHIP` table: four type-2 devices
/// sharing inputs 1 and 2. Because the fallback sub-group is input-keyed and would collide,
/// we build the device-keyed slots and emit an empty sub-group header (count=0, mask=0)
/// with no colliding entries.
#[test]
fn several_type_2_devices_with_colliding_inputs_build_slots_only() {
    let rom = rom_with_pwr_devices(
        &[2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1],
        &[(0, 0, 2), (1, 1, 3), (6, 1, 2), (7, 5, 6)],
    );
    // The SET group builds (header is present), even though inputs 1 and 2 collide.
    assert!(pwr_device_header(&rom).is_some());
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    // mask covers all four type-2 devices (0,1,6,7) plus the type-1 devices (2,3,4,5,8,9,15).
    // types: 2,2,1,1,1,1,2,2,1,1,0,0,0,0,0,1 -> mask bits 0-9 and 15 = 0x83FF; sub-group skipped -> top 0.
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83FF, 0)));

    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");
    let sub = 0x30 + 32 * 0x150;
    assert_eq!(
        u32::from_le_bytes(buf[sub..sub + 4].try_into().unwrap()),
        0x00ff_ff01
    );
    assert_eq!(u16::from_le_bytes([buf[sub + 4], buf[sub + 5]]), 0);
    assert_eq!(
        u32::from_le_bytes(buf[sub + 8..sub + 12].try_into().unwrap()),
        0
    );
    assert!(buf[sub + 0x10..].iter().all(|&b| b == 0));
}

/// Several type-2 devices whose inputs are disjoint build fine: each input maps to its own
/// sub-group slot, so no entry is overwritten.
#[test]
fn several_type_2_devices_with_disjoint_inputs_build() {
    // Devices 0 and 7 are type 2; inputs (0,2) and (5,6) share nothing.
    let rom = rom_with_pwr_devices(&[2, 0, 0, 0, 0, 0, 0, 2], &[(0, 0, 2), (7, 5, 6)]);
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    // mask: type-2 at index 0 and 7 -> 0x81; top = highest input + 1 = 7.
    assert_eq!(pwr_device_status_shape(&vb), Some((0x81, 7)));

    // A colliding pair without a relationship table builds slots only (sub-group count = 0).
    let rom = rom_with_pwr_devices(&[2, 0, 0, 0, 0, 0, 0, 2], &[(0, 0, 2), (7, 2, 6)]);
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x81, 0)));
}

#[test]
fn stock_v100_power_topology_relationships_match_capture() {
    let mut rom = rom_with_pwr_devices(
        &[2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1],
        &[(0, 0, 2), (1, 1, 3), (6, 1, 2), (7, 5, 6)],
    );
    // 7 trailing PWR_CHRELATIONSHIP entries (2b1d = 6 bytes each) matching stock V100 capture.
    rom[0x104] = 6;
    rom[0x105] = 7;
    let rel_base = 0x106 + 20 * 22;
    let rels: [(u8, u8, u32); 7] = [
        (1, 3, 0x0000_1000),
        (1, 4, 0x0000_1000),
        (1, 5, 0x0000_1000),
        (1, 2, 0xffff_f000),
        (0, 0, 0x0000_0000),
        (1, 1, 0xffff_f000),
        (1, 0, 0x0000_1000),
    ];
    for (j, &(ty, ch, w)) in rels.iter().enumerate() {
        let r = rel_base + j * 6;
        rom[r] = ty;
        rom[r + 1] = ch;
        rom[r + 2..r + 6].copy_from_slice(&w.to_le_bytes());
    }

    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).expect("token found");
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");

    let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    // Header: phys_mask = 0x833c, +0x1c = 0xff
    assert_eq!(u32_at(0x08), 0x83ff);
    assert_eq!(u32_at(0x18), 0x833c);
    assert_eq!(u32_at(0x1c), 0xff);
    // Transitive dependentChMask at +0x20 of type-2 slots 0, 1, 6, 7
    let slot_off = |i: usize| 0x30 + i * 0x150;
    assert_eq!(u32_at(slot_off(0) + 0x20), 0x38);
    assert_eq!(u32_at(slot_off(1) + 0x20), 0x34);
    assert_eq!(u32_at(slot_off(6) + 0x20), 0x30);
    assert_eq!(u32_at(slot_off(7) + 0x20), 0x3f);
    // Sub-group at 0x2a30 (surface 0x22de0)
    let sub = 0x30 + 32 * 0x150;
    let rel_off = |j: usize| sub + 0x10 + j * 0x40;
    assert_eq!(u32_at(sub), 0x00ff_ff01);
    assert_eq!(u16::from_le_bytes([buf[sub + 4], buf[sub + 5]]), 7);
    assert_eq!(u32_at(sub + 8), 0x6f);
    assert_eq!(u32_at(rel_off(0) + 4), 3);
    assert_eq!(u32_at(rel_off(0) + 8), 0x1000);
    assert_eq!(u32_at(rel_off(3) + 4), 2);
    assert_eq!(u32_at(rel_off(3) + 8), 0xffff_f000);
    assert_eq!(u32_at(rel_off(5) + 4), 1);
    assert_eq!(u32_at(rel_off(5) + 8), 0xffff_f000);
    assert_eq!(u32_at(rel_off(6) + 4), 0);
    assert_eq!(u32_at(rel_off(6) + 8), 0x1000);
}

#[test]
fn pwr_chrelationship_rejects_unknown_type_and_truncated_weight() {
    // Unknown relationship type (2 != WEIGHT) is refused by both shape and emit.
    let mut rom = rom_with_pwr_devices(&[1, 2], &[(1, 0, 0)]);
    rom[0x104] = 6;
    rom[0x105] = 1;
    let rel_base = 0x106 + 20 * 22;
    rom[rel_base] = 2; // unsupported relationship type
    rom[rel_base + 1] = 0;
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), None);
    assert_eq!(pwr_device_header(&rom), None);

    // Valid type=1 but ROM truncated inside the 4-byte weight field: both shape and emit refuse.
    rom[rel_base] = 1;
    rom.truncate(rel_base + 4); // only 2 of 4 weight bytes present
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), None);
    assert_eq!(pwr_device_header(&rom), None);
}

#[test]
fn pwr_chrelationship_deep_transitive_dep_mask_reaches_fixed_point() {
    // Descending 6-level summation chain: ch0 -> ch5 -> ch4 -> ch3 -> ch2 -> ch1 (ch1 physical).
    // Because ch0 sits at index 0 before ch2..ch5, a single ascending pass only yields 0x30
    // ({5, 4}) for ch0; reaching 0x3e ({5, 4, 3, 2, 1}) exercises multiple fixed-point passes.
    let mut rom = rom_with_pwr_devices(
        &[2, 1, 2, 2, 2, 2],
        &[(0, 0, 0), (5, 1, 1), (4, 2, 2), (3, 3, 3), (2, 4, 4)],
    );
    rom[0x104] = 6;
    rom[0x105] = 5;
    let rel_base = 0x106 + 20 * 22;
    let rel_targets: [u8; 5] = [5, 4, 3, 2, 1];
    for (j, &target_ch) in rel_targets.iter().enumerate() {
        let r = rel_base + j * 6;
        rom[r] = 1;
        rom[r + 1] = target_ch;
        rom[r + 2..r + 6].copy_from_slice(&0x1000u32.to_le_bytes());
    }
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");
    let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    // Header +0x1c preserves low-8 mask (0x3f here, 0x83 on SXM2, 0xff on PCIe).
    assert_eq!(u32_at(0x1c), 0x3f);
    // ch0 depends transitively on ch1..ch5 => mask 0x3e (single pass would only yield 0x30).
    let slot_off = |i: usize| 0x30 + i * 0x150;
    assert_eq!(u32_at(slot_off(0) + 0x20), 0x3e);
    assert_eq!(u32_at(slot_off(5) + 0x20), 0x1e);
}

#[test]
fn pwr_policy_tgp_limits_parses_stock_v100_pcie_and_rejects_invalid() {
    let mut rom = vec![0u8; 0x800];
    // BIT header at 0 (12 bytes, 6-byte tokens, 1 token): 'P' v2, 0x70 bytes at 0x40.
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x70, 0, 0x40, 0]);
    // Slot 0x2c (PWR_POLICY) -> table at 0x100.
    rom[0x40 + 0x2c..0x40 + 0x30].copy_from_slice(&0x100u32.to_le_bytes());
    let t = 0x100usize;
    let hs = 0x20usize;
    let es = 42usize;
    rom[t] = 0x30;
    rom[t + 1] = hs as u8;
    rom[t + 2] = es as u8;
    rom[t + 3] = 4; // 4 policy entries
    rom[t + 0x0a] = 2; // tgpPolicyIdx = 2 (stock V100-PCIE-32GB)
    let p2 = t + hs + 2 * es;
    rom[p2 + 2..p2 + 6].copy_from_slice(&100_000u32.to_le_bytes());
    rom[p2 + 6..p2 + 10].copy_from_slice(&250_000u32.to_le_bytes());
    rom[p2 + 10..p2 + 14].copy_from_slice(&250_000u32.to_le_bytes());

    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(
        pwr_policy_tgp_limits(&vb),
        Some((100_000, 250_000, 250_000))
    );

    // Unset tgpPolicyIdx (0xff) returns None.
    rom[t + 0x0a] = 0xff;
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_policy_tgp_limits(&vb), None);

    // Inverted bounds (min > rated) return None.
    rom[t + 0x0a] = 2;
    rom[p2 + 2..p2 + 6].copy_from_slice(&300_000u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_policy_tgp_limits(&vb), None);
}

#[test]
fn pwr_policy_input_limits_take_rows_by_class_and_channel() {
    // (byte 0, channel, min, rated, max) in W. The first rows are no limit on an input.
    let parse = |rows: &[(u8, u8, u32, u32, u32)]| {
        let mut rom = rom_with_p(0x80);
        rom[0x40 + 0x2c..0x40 + 0x30].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x100..0x104].copy_from_slice(&[0x30, 39, 54, rows.len() as u8]);
        for (&(ty, channel, min, rated, max), row) in
            rows.iter().zip(rom[0x127..].as_chunks_mut::<54>().0)
        {
            row[..2].copy_from_slice(&[ty, channel]);
            for (watts, field) in [min, rated, max]
                .into_iter()
                .zip(row[2..14].as_chunks_mut::<4>().0)
            {
                field.copy_from_slice(&(watts * 1_000).to_le_bytes());
            }
        }
        let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
        pwr_policy_input_limits(&vb)
            .into_iter()
            .filter(|input| input.limit_mw != 0)
            .map(|input| (input.channel, input.limit_mw))
            .collect::<Vec<_>>()
    };
    let (total, none) = ((1, 0, 100, 250, 250), (4, 7, 1, 1_001, 1_001));
    let input0 = (4, 3, 1, 66, 78);
    let quadro = parse(&[
        (0x0a, 1, 1, 5_001, 5_001),
        none,
        total,
        input0,
        (4, 6, 1, 175, 175),
    ]);
    assert_eq!(quadro, [(3, 66_000), (6, 175_000)]);
    let tesla = parse(&[
        none,
        total,
        input0,
        (0x15, 8, 1, 30, 39),
        (4, 6, 1, 240, 240),
    ]);
    assert_eq!(tesla, [(3, 66_000), (6, 240_000)]);
    // Another order and channel, with a flag in byte 0 that does not matter here.
    assert_eq!(parse(&[(0x24, 5, 1, 150, 150), total]), [(5, 150_000)]);
    assert_eq!(parse(&[]), []);
    assert_eq!(parse(&[none, total]), []);
    assert_eq!(parse(&[input0; 5]).len(), 4);
    // Broken rows do not take a good one with them: 0, out of order, too low, limits in mA.
    for bad in [
        (4, 6, 0, 0, 0),
        (4, 6, 1, 175, 100),
        (4, 6, 1, 24, 175),
        (0x14, 6, 1, 175, 175),
    ] {
        assert_eq!(parse(&[bad, input0]), [(3, 66_000)], "{bad:?}");
    }
    // No table, and a table that ends after its first row.
    let mut rom = rom_with_p(0x80);
    let limits =
        |rom: &[u8]| pwr_policy_input_limits(&Vbios::new(rom, 0, rom.len() as u32, 0).unwrap());
    assert_eq!(limits(&rom), PwrInputLimits::default());
    rom[0x40 + 0x2c..0x40 + 0x30].copy_from_slice(&0x3c0u32.to_le_bytes());
    rom[0x3c0..0x3c4].copy_from_slice(&[0x30, 39, 14, 20]);
    rom[0x3e7..0x3f5].copy_from_slice(&[4, 3, 1, 0, 0, 0, 0xd0, 1, 1, 0, 0xd0, 1, 1, 0]);
    assert_eq!(
        limits(&rom)[..2],
        [
            PwrInputLimit {
                channel: 3,
                limit_mw: 66_000
            },
            Default::default()
        ]
    );
}

#[test]
fn pwr_policy_raw_type_0x2a_uses_class_0x0a() {
    let mut rom = rom_with_p(0x80);
    rom[0x40 + 0x2c..0x40 + 0x30].copy_from_slice(&0x100u32.to_le_bytes());
    rom[0x40 + 0x4c..0x40 + 0x50].copy_from_slice(&0x300u32.to_le_bytes());
    rom[0x40 + 0x44..0x40 + 0x48].copy_from_slice(&0x320u32.to_le_bytes());

    let t = 0x100usize;
    let hs = 0x20usize;
    let es = 42usize;
    rom[t..t + 4].copy_from_slice(&[0x30, hs as u8, es as u8, 2]);
    let policy = t + hs;
    rom[policy] = 0x2a;
    rom[policy + 1] = 4;
    rom[policy + 2..policy + 6].copy_from_slice(&100_000u32.to_le_bytes());
    rom[policy + 6..policy + 10].copy_from_slice(&250_000u32.to_le_bytes());
    rom[policy + 10..policy + 14].copy_from_slice(&300_000u32.to_le_bytes());
    rom[policy + 16] = 7;
    rom[policy + 21] = 11;
    rom[policy + 41] = 1;
    let other = policy + es;
    rom[other] = 0x04;
    rom[other + 1] = 5;
    rom[other + 16] = 9;

    // Empty first subgroup input and the unrelated P+0x44 byte seen on Quadro.
    rom[0x300..0x304].copy_from_slice(&[0x20, 6, 3, 0]);
    rom[0x320 + 3] = 246;

    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    let index = GROUPS.iter().position(|g| g.class == 0x29).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("policy group builds");
    let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());

    // Both rows enter the BOARDOBJGRP mask; Rust emits 0x2a through the class-0x0a branch.
    assert_eq!(u32_at(8), 0x3);
    let (_, stock_object_type, stock_object_flag, stock_payload_flag) =
        *pwr_policy_type_vectors::CASES
            .iter()
            .find(|case| case.0 == 0x2a)
            .expect("generated vectors include raw type 0x2a");
    assert_eq!(u32_at(0xa0), u32::from(stock_object_type));
    assert_eq!(u32_at(0xa0 + 0xe4), 0x94);
    assert_eq!(buf[0xa0 + 0xc8], stock_payload_flag);
    assert_eq!(stock_payload_flag, 1);
    assert_eq!(u32_at(0x28), 0x1);
    assert_eq!(u32_at(0x34), 0x2);
    assert_eq!(u32_at(0xa0 + 0x1e0), 0x03);
    assert_eq!(buf[0xa0 + 0xd2], 11);
    assert_eq!(&buf[0xa0 + 0xe8..0xa0 + 0xec], &[1, 0, 0xff, 0xff]);
    assert_eq!(buf[0xa0 + 0x1e0 + 0xca], 9);
    assert_eq!(u32_at(0x42b0), 0x00ff_ff01);
    assert_eq!(u32_at(0x42b0 + 4), 0);
    assert_eq!(u32_at(0x42b0 + 8), 0);
    assert_eq!(stock_object_flag, 1);
}

#[test]
fn pwr_policy_tgp_keeps_sparse_tails_and_rejects_unsupported_routes() {
    use crate::le::idx;
    let mut rom = rom_with_pwr_devices(&[1], &[]);
    rom.resize(0x800, 0);
    rom[0x36..0x38].copy_from_slice(&0x600u16.to_le_bytes());
    rom[0x600..0x602].copy_from_slice(&[0x41, 35]);
    rom[0x606..0x60a].copy_from_slice(&rom_dcb::DCB_SIGNATURE.to_le_bytes());
    rom[0x60a..0x60c].copy_from_slice(&0x630u16.to_le_bytes());
    rom[0x630..0x63b].copy_from_slice(&[0x41, 6, 1, 5, 0, 0, 9, 0x7e, 0x5c, 0, 0]);
    let (table, first) = (0x300, 0x327);
    let (tgp, rel) = (first + 108, first + 162);
    let (balance, viol) = (rel + 30, rel + 40);
    rom[0x6c..0x70].copy_from_slice(&(table as u32).to_le_bytes());
    rom[table..table + 4].copy_from_slice(&[0x30, 39, 54, 3]);
    rom[table + 8..table + 11].copy_from_slice(&[10, 4, 2]);
    rom[table + 0x1f..table + 0x24].copy_from_slice(&[0xff, 0xff, 0xff, 13, 1]);
    rom[first] = 0x0a;
    rom[first + 21] = 0x35;
    rom[first + 54] = 4;
    rom[tgp] = 1;
    rom[tgp + 14] = 1;
    for (offset, value) in [(2, 100_000u32), (6, 230_000), (10, 260_000)] {
        rom[tgp + offset..tgp + offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    rom[rel..rel + 4].copy_from_slice(&[1, 0, 0, 0x10]);
    rom[rel + 10..rel + 14].copy_from_slice(&[1, 1, 0, 0x10]);
    rom[balance..balance + 10].copy_from_slice(&[2, 0, 1, 0x7e, 40, 5, 0x50, 0xc3, 0, 0xff]);
    rom[viol..viol + 9].copy_from_slice(&[1, 1, 3, 0x22, 4, 4, 3, 2, 1]);
    let encode = |rom: &[u8]| {
        let (status, payload) = pmgr_group(rom, 0x29, None);
        status.map(|()| payload)
    };
    let policy = encode(&rom).unwrap();
    let slot = PWR_POLICY_HEADER + 2 * PWR_POLICY_STRIDE;
    let balance_row = PWR_POLICY_REL_HEADER + 0x10 + 3 * PWR_POLICY_REL_STRIDE;
    let violation_row = PWR_POLICY_VIOL_HEADER + 0x10;
    assert_eq!(idx::u32(&policy, 8), 7);
    assert_eq!(idx::u32(&policy, 0x34), 6);
    assert_eq!(policy[PWR_POLICY_HEADER + 0xc8], 0);
    assert_eq!(policy[PWR_POLICY_HEADER + 0xd2], 0xff);
    assert_eq!(idx::u32(&policy, slot + 0x0c), 260_000);
    assert_eq!(idx::u32(&policy, slot + 0x10), 230_000);
    assert_eq!(&policy[slot + 0xf1..slot + 0xf3], &[1, 0]);
    assert_eq!(idx::u32(&policy, PWR_POLICY_REL_HEADER + 8), 0xb);
    assert_eq!(idx::u32(&policy, balance_row + 8), 270);
    assert_eq!(policy[balance_row + 0x18], 1);
    assert_eq!(idx::u32(&policy, PWR_POLICY_VIOL_HEADER + 8), 1);
    assert_eq!(idx::u16(&policy, violation_row + 8), 0x422);
    assert_eq!(idx::u32(&policy, violation_row + 0x0c), 0x0102_0304);

    // The balance selector is logical. Both raw DCB aliases resolve to 0x4a.
    let mut gpio = rom.clone();
    for raw in [0x41, 0x44] {
        gpio[0x637] = raw;
        gpio[balance + 3] = 0x4a;
        assert_eq!(encode(&gpio).as_deref(), Some(policy.as_slice()));
        gpio[balance + 3] = raw;
        assert!(encode(&gpio).is_none());
    }
    gpio[balance + 3] = 0x4a;
    gpio[0x632] = 2;
    gpio[0x63b..0x640].copy_from_slice(&[9, 0x3d, 0, 0, 0]);
    assert!(encode(&gpio).is_none());
    gpio[0x63b..0x63e].copy_from_slice(&[16, 0x41, 0x59]);
    assert!(encode(&gpio).is_none());
    gpio[0x63d] = 0x5c;
    assert_eq!(encode(&gpio).as_deref(), Some(policy.as_slice()));

    for (at, value) in [(0x606, 0), (0x630, 0), (first + 34, 2), (first + 88, 4)]
        .into_iter()
        .chain([(tgp + 46, 1), (tgp + 50, 1), (tgp + 14, 2)])
    {
        let mut invalid = rom.clone();
        invalid[at] = value;
        assert!(encode(&invalid).is_none(), "accepted ROM offset {at:#x}");
    }
    for (offset, value) in [(2, 0u32), (2, 240_000), (6, 270_000), (10, 1_000_001)] {
        let mut invalid = rom.clone();
        invalid[tgp + offset..tgp + offset + 4].copy_from_slice(&value.to_le_bytes());
        let vb = Vbios::new(&invalid, 0, invalid.len() as u32, 0).unwrap();
        assert!(pwr_policy_tgp_limits(&vb).is_none());
        assert!(encode(&invalid).is_none());
    }
    rom[viol + 9..viol + 11].copy_from_slice(&[1, 1]);
    let policy = encode(&rom).unwrap();
    assert_eq!(policy[PWR_POLICY_HEADER + 5], 5);
    assert_eq!(policy[PWR_POLICY_HEADER + PWR_POLICY_STRIDE + 5], 2);

    for (stride, rel_stride, sample) in [(0x41, 10, Some(1)), (0x42, 10, None), (54, 14, Some(3))] {
        let mut wide = rom.clone();
        wide[table + 2] = stride;
        wide[table + 8] = rel_stride;
        // Widen the rows from back to front so the original offsets still index them.
        for i in (1..=4).rev() {
            let end = rel + i * 10;
            wide.splice(end..end, vec![0; usize::from(rel_stride - 10)]);
        }
        for i in (1..=3).rev() {
            let end = first + i * 54;
            wide.splice(end..end, vec![0; usize::from(stride - 54)]);
        }
        wide[0x600..0x640].copy_from_slice(&rom[0x600..0x640]);
        if rel_stride == 14 {
            wide[balance + 22] = 3;
        }
        assert_eq!(encode(&wide).map(|p| p[balance_row + 0x1b]), sample);
    }
}

fn vf_profile_rom(boost_mhz: u32, base_mhz: u32, vmin_uv: u32, vmax_uv: u32) -> Vec<u8> {
    let mut rom = vec![0u8; 0x1000];
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x74, 0, 0x40, 0]);
    // Slot 0x00 (PSTATE) -> 0x100, Slot 0x38 (VPSTATE) -> 0x300, Slot 0x6c (VOLT_DEVICE) -> 0x500
    rom[0x40..0x44].copy_from_slice(&0x100u32.to_le_bytes());
    rom[0x40 + 0x38..0x40 + 0x3c].copy_from_slice(&0x300u32.to_le_bytes());
    rom[0x40 + 0x6c..0x40 + 0x70].copy_from_slice(&0x500u32.to_le_bytes());

    // PSTATE table at 0x100: 1 entry (P0), hs=6, bs=4, n=1, ss=6, sn=1
    rom[0x100..0x106].copy_from_slice(&[0x50, 6, 4, 1, 6, 1]);
    rom[0x106] = 0x0f; // P0
    rom[0x10a..0x10c].copy_from_slice(&(base_mhz as u16).to_le_bytes());
    let mm = 135u32 | (boost_mhz << 14);
    rom[0x10c..0x110].copy_from_slice(&mm.to_le_bytes());

    // VPSTATE table at 0x300: 2 entries (0=base, 1=boost), hs=10, es=4, n=2, ss=4, sn=1
    rom[0x300..0x30a].copy_from_slice(&[0x10, 10, 4, 2, 4, 1, 1, 1, 0, 1]);
    let r0 = 0x30a;
    rom[r0 + 4..r0 + 8].copy_from_slice(&base_mhz.to_le_bytes());
    let r1 = r0 + 8;
    rom[r1 + 4..r1 + 8].copy_from_slice(&boost_mhz.to_le_bytes());

    // VOLT_DEVICE table at 0x500: 1 entry, hs=4, es=28, n=1
    rom[0x500..0x504].copy_from_slice(&[0x10, 4, 28, 1]);
    rom[0x504] = 0x03; // PWM
    rom[0x504 + 8..0x504 + 12].copy_from_slice(&vmin_uv.to_le_bytes());
    rom[0x504 + 12..0x504 + 16].copy_from_slice(&vmax_uv.to_le_bytes());
    rom
}

#[test]
fn extract_vbios_vf_profile_parses_sxm2_and_pcie_and_clamps_volt_bounds() {
    // V100-SXM2: 1530 MHz -> NDIV 204; raw VBIOS [300 mV, 1300 mV] clamps to [650 mV, 1050 mV].
    let sxm2 = vf_profile_rom(1530, 1290, 300_000, 1_300_000);
    let vb_sxm2 = Vbios::new(&sxm2, 0, sxm2.len() as u32, 0).unwrap();
    let prof_sxm2 = extract_vbios_vf_profile(&vb_sxm2).expect("sxm2 vf profile");
    assert_eq!(prof_sxm2.boost_gpc_mhz, 1530);
    assert_eq!(prof_sxm2.base_gpc_mhz, 1290);
    assert_eq!(prof_sxm2.min_gpc_mhz, 135);
    assert_eq!(prof_sxm2.boost_gpc_ndiv, 204);
    assert_eq!(
        prof_sxm2.volt_min_uv,
        crate::gpu::pmu_volt::MIN_SAFE_VOLT_UV
    );
    assert_eq!(
        prof_sxm2.volt_max_uv,
        crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV
    );

    // V100-PCIe: 1380 MHz -> NDIV 184; custom max ceiling 950 mV respected.
    let pcie = vf_profile_rom(1380, 1245, 650_000, 950_000);
    let vb_pcie = Vbios::new(&pcie, 0, pcie.len() as u32, 0).unwrap();
    let prof_pcie = extract_vbios_vf_profile(&vb_pcie).expect("pcie vf profile");
    assert_eq!(prof_pcie.boost_gpc_mhz, 1380);
    assert_eq!(prof_pcie.boost_gpc_ndiv, 184);
    assert_eq!(prof_pcie.volt_max_uv, 950_000);
}

#[derive(Clone, Copy)]
struct VoltDevSpec {
    dev_type: u8,
    domain_idx: u8,
    switch_delay_us: u16,
    freq_hz: u32,
    min_uv: u32,
    raw_op: u8,
    max_uv: u32,
    flags: u8,
    base_raw24: u32,
    stride: u8,
    scale_raw24: u32,
}

impl VoltDevSpec {
    const DEFAULT: Self = Self {
        dev_type: 2,
        domain_idx: 0,
        switch_delay_us: 128,
        freq_hz: 675_000,
        min_uv: 500_000,
        raw_op: 0,
        max_uv: 1_037_500,
        flags: 0,
        base_raw24: 300_000,
        stride: 0,
        scale_raw24: 1_000_000,
    };

    fn write(&self, dst: &mut [u8]) {
        let mut buf = [0u8; 24];
        buf[0] = self.dev_type;
        buf[1] = self.domain_idx;
        buf[2..4].copy_from_slice(&self.switch_delay_us.to_le_bytes());
        buf[4..8].copy_from_slice(&(self.freq_hz & 0x00ff_ffff).to_le_bytes());
        let p1 = (self.min_uv & 0x00ff_ffff) | (u32::from(self.raw_op) << 24);
        let p2 = (self.max_uv & 0x00ff_ffff) | (u32::from(self.flags) << 24);
        let p3 = (self.base_raw24 & 0x00ff_ffff) | (u32::from(self.stride) << 24);
        let p4 = self.scale_raw24 & 0x00ff_ffff;
        buf[8..12].copy_from_slice(&p1.to_le_bytes());
        buf[12..16].copy_from_slice(&p2.to_le_bytes());
        buf[16..20].copy_from_slice(&p3.to_le_bytes());
        buf[20..24].copy_from_slice(&p4.to_le_bytes());
        let n = dst.len().min(buf.len());
        dst[..n].copy_from_slice(&buf[..n]);
    }
}

fn volt_rom(
    p_size: u16,
    rail_hdr: [u8; 5],
    rail_boot_uvs: &[u32],
    dev_hdr: [u8; 4],
    devs: &[VoltDevSpec],
    tight: bool,
) -> Vec<u8> {
    let rail_at = 0x100usize;
    let rail_end =
        rail_at + usize::from(rail_hdr[1]) + usize::from(rail_hdr[2]) * usize::from(rail_hdr[3]);
    let dev_at = rail_end.max(0x180);
    let dev_end =
        dev_at + usize::from(dev_hdr[1]) + usize::from(dev_hdr[2]) * usize::from(dev_hdr[3]);
    let mut rom = rom_with_p(p_size);
    rom.resize(if tight { dev_end } else { dev_end.max(0x400) }, 0);
    if usize::from(p_size) >= 0x70 {
        rom[0x40 + 0x68..0x40 + 0x6c].copy_from_slice(&(rail_at as u32).to_le_bytes());
        rom[0x40 + 0x6c..0x40 + 0x70].copy_from_slice(&(dev_at as u32).to_le_bytes());
    }
    let rh = usize::from(rail_hdr[1]).clamp(4, 5);
    rom[rail_at..rail_at + rh].copy_from_slice(&rail_hdr[..rh]);
    for (i, &boot_uv) in rail_boot_uvs.iter().enumerate() {
        let off = rail_at + usize::from(rail_hdr[1]) + i * usize::from(rail_hdr[2]);
        let b = boot_uv.to_le_bytes();
        let n = usize::from(rail_hdr[2]).min(b.len());
        rom[off..off + n].copy_from_slice(&b[..n]);
    }
    rom[dev_at..dev_at + 4].copy_from_slice(&dev_hdr);
    for (i, dev) in devs.iter().enumerate() {
        let off = dev_at + usize::from(dev_hdr[1]) + i * usize::from(dev_hdr[2]);
        dev.write(&mut rom[off..off + usize::from(dev_hdr[2])]);
    }
    rom
}

fn volt_rom_one(dev: VoltDevSpec) -> Vec<u8> {
    volt_rom(
        0x74,
        [0x10, 5, 7, 1, 0],
        &[718_750],
        [0x10, 4, 24, 1],
        &[dev],
        true,
    )
}

fn parse_volt(rom: &[u8]) -> Option<VbiosVoltConfig> {
    parse_volt_config(&Vbios::new(rom, 0, rom.len() as u32, 0)?)
}

#[test]
fn parse_volt_config_decodes_v1_v2_hal_slopes_stride_and_extended_rom() {
    // Real GV100 v1.x SINGLE_RAIL shape (`10 05 0c 01 00` / `10 04 18 08`, 1 PWM + 7 disabled).
    let mut devs_v100 = [VoltDevSpec {
        dev_type: 0,
        ..VoltDevSpec::DEFAULT
    }; 8];
    devs_v100[0] = VoltDevSpec::DEFAULT;
    let rom = volt_rom(
        0xa0,
        [0x10, 5, 12, 1, 0],
        &[800_000],
        [0x10, 4, 24, 8],
        &devs_v100,
        true,
    );
    let cfg = parse_volt(&rom).expect("GV100 v1.x single rail parses");
    assert_eq!(
        cfg,
        VbiosVoltConfig {
            volt_domain_hal: 0,
            logic_rail_idx: 0,
            default_pwm_dev_idx: 0,
            raw_period: 160,
            volt_base_uv: 300_000,
            volt_offset_scale_uv: 1_000_000,
            volt_min_uv: 500_000,
            volt_max_uv: 1_037_500,
            boot_uv: 800_000,
            volt_step_uv: 6_250,
        }
    );
    assert_eq!(
        (cfg.pwm_quantum_uv(), cfg.pwm_scale_inverted()),
        (6_250, false)
    );
    // Manual zero-step struct must not silently substitute a default quantum.
    assert_eq!(
        VbiosVoltConfig {
            volt_step_uv: 0,
            ..cfg
        }
        .pwm_quantum_uv(),
        0
    );

    // Dual-rail HAL v1.x (`0x11` -> 1) and v2.x (`0x21` -> 2), skipping disabled/non-LOGIC/SLEEP/IPC_VMIN.
    let d = VoltDevSpec::DEFAULT;
    let dual_devs = [
        VoltDevSpec { dev_type: 0, ..d },
        VoltDevSpec { domain_idx: 1, ..d },
        VoltDevSpec {
            flags: 1,
            max_uv: 950_000,
            ..d
        },
        VoltDevSpec { raw_op: 1, ..d },
        VoltDevSpec { raw_op: 3, ..d },
    ];
    for (rail_ver, rail_es, want_hal) in [(0x11u8, 13u8, 1u8), (0x21, 31, 2)] {
        let r = volt_rom(
            0x74,
            [rail_ver, 5, rail_es, 2, 1],
            &[718_750, 850_000],
            [0x11, 4, 32, 5],
            &dual_devs,
            true,
        );
        let c = parse_volt(&r).expect("dual rail parses");
        assert_eq!(
            (
                c.volt_domain_hal,
                c.logic_rail_idx,
                c.default_pwm_dev_idx,
                c.boot_uv,
                c.volt_max_uv
            ),
            (want_hal, 0, 2, 718_750, 950_000)
        );
    }

    // Table-driven single-device coverage: negative slope, negative base, strides (2, 3 clamped tail,
    // 255 > period 6 with 2 reachable endpoints -> |scale|), non-divisible period 132, 12-bit bounds.
    let neg_scale = (-1_000_000i32 as u32) & 0x003f_ffff;
    let neg_base = (-100_000i32 as u32) & 0x00ff_ffff;
    let good_cases: &[(&str, fn(&mut VoltDevSpec), (u32, i32, i32, u32, bool))] = &[
        (
            "neg_slope",
            |s| {
                s.base_raw24 = 1_300_000;
                s.scale_raw24 = (-1_000_000i32 as u32) & 0x003f_ffff;
            },
            (160, 1_300_000, -1_000_000, 6_250, true),
        ),
        (
            "neg_base",
            |s| {
                s.base_raw24 = (-100_000i32 as u32) & 0x00ff_ffff;
                s.scale_raw24 = 1_500_000;
            },
            (160, -100_000, 1_500_000, 9_375, false),
        ),
        (
            "stride2",
            |s| s.stride = 2,
            (160, 300_000, 1_000_000, 12_500, false),
        ),
        (
            "stride3_neg_tail",
            |s| {
                s.min_uv = 300_000;
                s.max_uv = 1_300_000;
                s.base_raw24 = 1_300_000;
                s.stride = 3;
                s.scale_raw24 = (-1_000_000i32 as u32) & 0x003f_ffff;
            },
            (160, 1_300_000, -1_000_000, 6_250, true),
        ),
        (
            "stride255_period6_2pt",
            |s| {
                s.freq_hz = 0x00ff_ffff;
                s.min_uv = 750_000;
                s.max_uv = 1_750_000;
                s.base_raw24 = 750_000;
                s.stride = 255;
            },
            (6, 750_000, 1_000_000, 1_000_000, false),
        ),
        (
            "non_divisible_132",
            |s| {
                s.freq_hz = 818_181;
                s.min_uv = 600_090;
                s.max_uv = 1_275_000;
                s.base_raw24 = 600_090;
                s.scale_raw24 = 674_390;
            },
            (132, 600_090, 674_390, 5_109, false),
        ),
        (
            "max_period_0xfff_stride16_lo_cut_pos",
            |s| {
                s.freq_hz = 26_368; // period=4095, stride=16: k=0..=4080 + tail 4095 (257 total)
                s.stride = 16;
                s.min_uv = 300_001; // excludes k=0 -> 256 in-range
                s.max_uv = 1_300_000;
            },
            (0x0fff, 300_000, 1_000_000, 3_907, false),
        ),
        (
            "max_period_0xfff_stride16_hi_cut_neg",
            |s| {
                s.freq_hz = 26_368; // period=4095, stride=16: excludes k=0 (1_300_000), keeps tail 4095
                s.base_raw24 = 1_300_000;
                s.scale_raw24 = (-1_000_000i32 as u32) & 0x003f_ffff;
                s.stride = 16;
                s.min_uv = 300_000;
                s.max_uv = 1_299_999; // 256 in-range; k=4080->303_664, k=4095->300_000 => 3_664
            },
            (0x0fff, 1_300_000, -1_000_000, 3_664, true),
        ),
        (
            "max_period_0xfff_stride16_lo_cut_neg",
            |s| {
                s.freq_hz = 26_368;
                s.base_raw24 = 1_300_000;
                s.scale_raw24 = (-1_000_000i32 as u32) & 0x003f_ffff;
                s.stride = 16;
                s.min_uv = 300_001; // excludes clamped tail k=4095 -> 256 in-range
                s.max_uv = 1_300_000;
            },
            (0x0fff, 1_300_000, -1_000_000, 3_907, true),
        ),
        (
            "cap256_period255_full",
            |s| {
                s.freq_hz = 422_000; // 108_000_000 / 422_000 = 255 -> k=0..=255 (256 entries)
                s.min_uv = 300_000;
                s.max_uv = 1_300_000;
            },
            (255, 300_000, 1_000_000, 3_921, false),
        ),
        (
            "cap256_pos_in_range_only",
            |s| {
                s.freq_hz = 360_000; // period=300 (301 total steps); k=20..=275 => 256 in-range
                s.base_raw24 = 500_000;
                s.scale_raw24 = 300_000;
                s.min_uv = 520_000;
                s.max_uv = 775_000;
            },
            (300, 500_000, 300_000, 1_000, false),
        ),
        (
            "cap256_neg_in_range_only",
            |s| {
                s.freq_hz = 360_000; // period=300 (301 total steps); k=20..=275 => 256 in-range
                s.base_raw24 = 800_000;
                s.scale_raw24 = (-300_000i32 as u32) & 0x003f_ffff;
                s.min_uv = 525_000;
                s.max_uv = 780_000;
            },
            (300, 800_000, -300_000, 1_000, true),
        ),
        (
            "max_freq_24bit_period6",
            |s| {
                s.freq_hz = 0x00ff_ffff;
                s.min_uv = 300_000;
                s.max_uv = 1_300_000;
            },
            (6, 300_000, 1_000_000, 166_666, false),
        ),
        (
            "narrow_neg_sub_uv_avg_step1",
            |s| {
                // period=6, stride=2, scale=-2 -> [700000,700000,699999,699998];
                // in-range sorted [699998,699999] -> stock _nv060679rm voltStepuV == 1.
                s.freq_hz = 0x00ff_ffff;
                s.stride = 2;
                s.base_raw24 = 700_000;
                s.scale_raw24 = (-2i32 as u32) & 0x003f_ffff;
                s.min_uv = 699_998;
                s.max_uv = 699_999;
            },
            (6, 700_000, -2, 1, true),
        ),
        (
            "narrow_pos_sub_uv_avg_step1",
            |s| {
                // Positive mirror: [700000,700000,700001,700002] -> sorted [700001,700002], step 1.
                s.freq_hz = 0x00ff_ffff;
                s.stride = 2;
                s.base_raw24 = 700_000;
                s.scale_raw24 = 2;
                s.min_uv = 700_001;
                s.max_uv = 700_002;
            },
            (6, 700_000, 2, 1, false),
        ),
        (
            "broad_neg_sub_uv_avg_step1",
            |s| {
                // period=160, stride=0->1, scale=-100 -> 161 entries; lowest sorted
                // [699900 (k=160), 699901 (k=159)] -> voltStepuV == 1 despite higher duplicates.
                s.min_uv = 699_900;
                s.max_uv = 700_000;
                s.base_raw24 = 700_000;
                s.scale_raw24 = (-100i32 as u32) & 0x003f_ffff;
            },
            (160, 700_000, -100, 1, true),
        ),
    ];
    for &(name, mutate, want) in good_cases {
        let mut spec = VoltDevSpec::DEFAULT;
        mutate(&mut spec);
        let c = parse_volt(&volt_rom_one(spec)).unwrap_or_else(|| panic!("case {name}"));
        assert_eq!(
            (
                c.raw_period,
                c.volt_base_uv,
                c.volt_offset_scale_uv,
                c.volt_step_uv,
                c.pwm_scale_inverted()
            ),
            want,
            "case {name}"
        );
        assert_eq!(c.pwm_quantum_uv(), c.volt_step_uv);
        assert!(c.volt_step_uv <= c.volt_offset_scale_uv.unsigned_abs());
    }

    // Shared 22-bit sign-extension (`_nv000275rm` / `_nv000251rm`): preserves bit 22 when bit 21 is 0.
    for (raw, want) in [
        (0x0040_0000u32, 4_194_304i32),
        (0x0020_0000, -2_097_152),
        (0x001f_ffff, 2_097_151),
        (0x003f_ffff, -1),
        (0xab00_0000 | neg_scale, -1_000_000),
        (neg_base, -100_000),
    ] {
        assert_eq!(sign_extend_volt_22(raw), want);
    }

    // Extended-ROM strict `pointer > base` boundary: rail == base stays at 0x100; dev > base -> 0x181.
    let mut ext = rom_with_p(0x74);
    ext.resize(0x200, 0);
    ext[0x40 + 0x68..0x40 + 0x6c].copy_from_slice(&0x100u32.to_le_bytes());
    ext[0x40 + 0x6c..0x40 + 0x70].copy_from_slice(&0x101u32.to_le_bytes());
    ext[0x100..0x105].copy_from_slice(&[0x10, 5, 7, 1, 0]);
    ext[0x105..0x109].copy_from_slice(&668_750u32.to_le_bytes());
    ext[0x181..0x185].copy_from_slice(&[0x10, 4, 24, 1]);
    VoltDevSpec::DEFAULT.write(&mut ext[0x185..0x185 + 24]);
    let c_ext = parse_volt_config(&Vbios::new(&ext, 0, 0x100, 0x80).unwrap()).unwrap();
    assert_eq!((c_ext.boot_uv, c_ext.raw_period), (668_750, 160));
}

#[test]
fn parse_volt_config_rejects_invalid_truncated_and_mutated_tables() {
    let d = VoltDevSpec::DEFAULT;
    let valid_v1 = volt_rom_one(d);
    let valid_v2 = volt_rom(
        0x74,
        [0x20, 5, 31, 1, 0],
        &[718_750],
        [0x10, 4, 32, 2],
        &[d, VoltDevSpec { raw_op: 1, ..d }],
        true,
    );
    assert!(parse_volt(&valid_v1).is_some() && parse_volt(&valid_v2).is_some());

    // Exhaustive byte-by-byte truncation on both minimal v1/24B and extended v2/32B ROMs.
    for (tag, base) in [("v1", &valid_v1), ("v2", &valid_v2)] {
        for end in 0..base.len() {
            assert!(parse_volt(&base[..end]).is_none(), "{tag} trunc {end}");
        }
    }

    // Short BIT 'P' (< 0x74), past-ROM declared length, zero pointers, and expansion overflow.
    for bad_p_len in [0x68u16, 0x70, 0x73, 0x0500] {
        let mut r = valid_v1.clone();
        r[14..16].copy_from_slice(&bad_p_len.to_le_bytes());
        assert!(parse_volt(&r).is_none(), "p_len {bad_p_len:#x}");
    }
    for slot in [0x68usize, 0x6c] {
        let mut r = valid_v1.clone();
        r[0x40 + slot..0x44 + slot].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse_volt(&r).is_none(), "zero slot {slot:#x}");
    }
    assert!(parse_volt_config(&Vbios::new(&valid_v1, 0, 0, u32::MAX).unwrap()).is_none());

    // Invalid VOLT_RAIL and VOLT_DEVICE headers.
    for (rail_hdr, boot_uvs) in [
        ([0x00u8, 5, 7, 1, 0], &[718_750u32][..]),
        ([0x30, 5, 49, 1, 0], &[718_750]),
        ([0x10, 4, 7, 1, 0], &[718_750]),
        ([0x10, 5, 6, 1, 0], &[718_750]),
        ([0x20, 5, 16, 1, 0], &[718_750]),
        ([0x10, 5, 7, 0, 0], &[]),
        ([0x10, 5, 7, 33, 0], &[]),
        ([0x10, 5, 7, 1, 2], &[718_750]),
        ([0x20, 5, 17, 1, 2], &[718_750]),
    ] {
        let r = volt_rom(0x74, rail_hdr, boot_uvs, [0x10, 4, 24, 1], &[d], false);
        assert!(parse_volt(&r).is_none(), "rail_hdr {rail_hdr:?}");
    }
    for dev_hdr in [
        [0x20u8, 4, 24, 1],
        [0x10, 3, 24, 1],
        [0x10, 4, 23, 1],
        [0x10, 4, 24, 0],
        [0x10, 4, 24, 33],
    ] {
        let devs = if dev_hdr[3] == 1 { &[d][..] } else { &[] };
        let r = volt_rom(0x74, [0x10, 5, 7, 1, 0], &[718_750], dev_hdr, devs, false);
        assert!(parse_volt(&r).is_none(), "dev_hdr {dev_hdr:?}");
    }

    // Table-driven invalid single-device mutations (incl. single-point stride-255/period-6).
    let bad_specs: &[(&str, fn(&mut VoltDevSpec))] = &[
        ("disabled", |s| s.dev_type = 0),
        ("pmu_type_3", |s| s.dev_type = 3),
        ("vid_type_1", |s| s.dev_type = 1),
        ("non_logic", |s| s.domain_idx = 1),
        ("sleep_only", |s| s.raw_op = 1),
        ("raw_op_gt_3", |s| s.raw_op = 4),
        ("zero_delay", |s| s.switch_delay_us = 0),
        ("zero_freq", |s| s.freq_hz = 0),
        ("period_gt_0xfff", |s| s.freq_hz = 26_367),
        ("zero_min_uv", |s| s.min_uv = 0),
        ("zero_max_uv", |s| s.max_uv = 0),
        ("inverted_min_max", |s| {
            s.min_uv = 900_000;
            s.max_uv = 800_000;
        }),
        ("zero_base", |s| s.base_raw24 = 0),
        ("zero_scale", |s| s.scale_raw24 = 0),
        ("pos_sub_uv_step", |s| {
            // Lowest two sorted entries are [700000, 700000] -> _nv060679rm voltStepuV == 0.
            s.min_uv = 700_000;
            s.max_uv = 700_100;
            s.base_raw24 = 700_000;
            s.scale_raw24 = 100;
        }),
        ("neg_zero_first_step_broad", |s| {
            // Tail excluded: k=158,157 both yield 699902 -> sorted [699902, 699902], step 0.
            s.min_uv = 699_902;
            s.max_uv = 700_000;
            s.base_raw24 = 700_000;
            s.scale_raw24 = (-100i32 as u32) & 0x003f_ffff;
        }),
        ("neg_zero_first_step_narrow", |s| {
            // period=6, stride=2, scale=-2: k=0,2 both yield 700000 -> sorted [700000, 700000].
            s.freq_hz = 0x00ff_ffff;
            s.stride = 2;
            s.min_uv = 700_000;
            s.max_uv = 700_000;
            s.base_raw24 = 700_000;
            s.scale_raw24 = (-2i32 as u32) & 0x003f_ffff;
        }),
        ("pos_zero_first_step_narrow", |s| {
            // period=6, stride=2, scale=+2: sorted [700000, 700000, 700001, 700002] -> step 0.
            s.freq_hz = 0x00ff_ffff;
            s.stride = 2;
            s.min_uv = 700_000;
            s.max_uv = 700_002;
            s.base_raw24 = 700_000;
            s.scale_raw24 = 2;
        }),
        ("disjoint_pwm_range", |s| {
            s.base_raw24 = 1_500_000;
            s.scale_raw24 = 500_000;
        }),
        ("single_point_std", |s| {
            s.min_uv = 750_000;
            s.max_uv = 750_000;
        }),
        ("single_point_stride255_period6", |s| {
            s.freq_hz = 0x00ff_ffff;
            s.min_uv = 750_000;
            s.max_uv = 750_000;
            s.base_raw24 = 750_000;
            s.stride = 255;
        }),
        ("cap257_tail_pos_period_0xfff", |s| {
            s.freq_hz = 26_368;
            s.stride = 16;
            s.min_uv = 300_000;
            s.max_uv = 1_300_000; // clamped k=4095 is the 257th in-range entry
        }),
        ("cap257_tail_neg_period_0xfff", |s| {
            s.freq_hz = 26_368;
            s.base_raw24 = 1_300_000;
            s.scale_raw24 = (-1_000_000i32 as u32) & 0x003f_ffff;
            s.stride = 16;
            s.min_uv = 300_000;
            s.max_uv = 1_300_000; // clamped k=4095 is the 257th in-range entry
        }),
        ("cap257_period256_full", |s| {
            s.freq_hz = 421_875; // 108_000_000 / 421_875 = 256 -> k=0..=256 (257 entries)
            s.min_uv = 300_000;
            s.max_uv = 1_300_000;
        }),
        ("cap257_pos", |s| {
            s.freq_hz = 360_000;
            s.base_raw24 = 500_000;
            s.scale_raw24 = 300_000;
            s.min_uv = 520_000;
            s.max_uv = 776_000; // k=20..=276 -> 257 in-range entries
        }),
        ("cap257_neg", |s| {
            s.freq_hz = 360_000;
            s.base_raw24 = 800_000;
            s.scale_raw24 = (-300_000i32 as u32) & 0x003f_ffff;
            s.min_uv = 524_000;
            s.max_uv = 780_000; // k=20..=276 -> 257 in-range entries
        }),
    ];
    for &(name, mutate) in bad_specs {
        let mut spec = d;
        mutate(&mut spec);
        assert!(parse_volt(&volt_rom_one(spec)).is_none(), "case {name}");
    }

    // Duplicate LOGIC default PWM (`_nv016645rm`) and LOGIC VID + PWM conflict.
    let vid = VoltDevSpec { dev_type: 1, ..d };
    for pair in [[d, d], [d, vid], [vid, d]] {
        let r = volt_rom(
            0x74,
            [0x10, 5, 7, 1, 0],
            &[718_750],
            [0x10, 4, 24, 2],
            &pair,
            true,
        );
        assert!(parse_volt(&r).is_none());
    }

    // Invalid trailing domain_idx (mapped to 0) or PWM raw_op > 3 after a valid LOGIC default
    // at slot 0 must fail (missing default cannot mask the error); valid non-LOGIC domain 1
    // under dual HAL 1/2 succeeds as control.
    for rail_hdr in [[0x10u8, 5, 7, 1, 0], [0x20, 5, 17, 1, 0]] {
        for bad_idx in [1u8, 2, 255] {
            for dev_type in [1u8, 2] {
                let trailing = VoltDevSpec {
                    dev_type,
                    domain_idx: bad_idx,
                    ..d
                };
                let r = volt_rom(
                    0x74,
                    rail_hdr,
                    &[718_750],
                    [0x10, 4, 24, 2],
                    &[d, trailing],
                    true,
                );
                assert!(
                    parse_volt(&r).is_none(),
                    "single HAL {rail_hdr:?} trailing type={dev_type} domain_idx={bad_idx}"
                );
            }
        }
    }
    for (rail_hdr, boot_uvs) in [
        ([0x11u8, 5, 13, 2, 1], &[718_750u32, 850_000][..]),
        ([0x21, 5, 31, 2, 1], &[718_750, 850_000]),
    ] {
        let valid_non_logic = VoltDevSpec { domain_idx: 1, ..d };
        let ok_rom = volt_rom(
            0x74,
            rail_hdr,
            boot_uvs,
            [0x10, 4, 24, 2],
            &[d, valid_non_logic],
            true,
        );
        assert_eq!(parse_volt(&ok_rom).unwrap().default_pwm_dev_idx, 0);
        // VID (type 1) on domain_idx=1: valid on HAL 1 (SRAM=2), rejected on HAL 2 (MSVDD=3).
        let vid_non_logic = VoltDevSpec {
            dev_type: 1,
            domain_idx: 1,
            ..d
        };
        let vid_rom = volt_rom(
            0x74,
            rail_hdr,
            boot_uvs,
            [0x10, 4, 24, 2],
            &[d, vid_non_logic],
            true,
        );
        assert_eq!(parse_volt(&vid_rom).is_some(), rail_hdr[0] == 0x11);
        for trailing in [
            VoltDevSpec { domain_idx: 2, ..d },
            VoltDevSpec {
                domain_idx: 255,
                ..d
            },
            VoltDevSpec {
                domain_idx: 1,
                raw_op: 4,
                ..d
            },
        ] {
            let r = volt_rom(
                0x74,
                rail_hdr,
                boot_uvs,
                [0x10, 4, 24, 2],
                &[d, trailing],
                true,
            );
            assert!(
                parse_volt(&r).is_none(),
                "dual HAL {rail_hdr:?} trailing domain={} op={}",
                trailing.domain_idx,
                trailing.raw_op
            );
        }
    }

    // Real mutation fuzz over valid v1/v2 fixtures: retains valid controls, mutates both
    // BIT 'P' pointers and VOLT_RAIL/VOLT_DEVICE bytes, proves accepted + rejected parses,
    // and checks structural invariants on every accepted config.
    for (tag, base, seed0) in [
        ("v1", &valid_v1, 0x1234_5678u64),
        ("v2", &valid_v2, 0x9abc_def0),
    ] {
        assert!(parse_volt(base).is_some(), "{tag} control");
        let (mut accepted, mut rejected, mut s) = (0usize, 0usize, seed0);
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        for i in 0..512usize {
            let mut m = base.clone();
            let flips = if i % 4 == 0 { 1 } else { 2 };
            for _ in 0..flips {
                let off = if i % 8 == 7 {
                    0x40 + 0x68 + (next() % 8)
                } else {
                    0x100 + (next() % (m.len() - 0x100))
                };
                m[off] ^= (1u8 + (next() as u8 % 255)).rotate_left((next() & 7) as u32);
            }
            if let Some(c) = parse_volt(&m) {
                accepted += 1;
                assert!(c.volt_domain_hal <= 2);
                assert!((1..=VOLT_PWM_PERIOD_MAX).contains(&c.raw_period));
                assert!(c.volt_base_uv != 0 && c.volt_offset_scale_uv != 0);
                assert!(c.volt_min_uv > 0 && c.volt_min_uv <= c.volt_max_uv);
                assert!((1..=c.volt_offset_scale_uv.unsigned_abs()).contains(&c.volt_step_uv));
            } else {
                rejected += 1;
            }
        }
        assert!(
            accepted > 0 && rejected > 0,
            "{tag} fuzz accepted={accepted} rejected={rejected}"
        );
    }
}

/// Tests `parse_volt_config` against the legacy VBIOS voltage fixture shapes already in tree:
/// - `pmu_volt::parse_vbios_volt_devices` (`BIT 'P' +0x50`, `hs=10, es=28, rec[0]=0x01`)
/// - `vf_profile_rom` (`rec[0]=0x03` PMU type, zero PWM params, absent `VOLT_RAIL`)
/// - real-shaped slot-0 SLEEP (`raw_op=1`) + slot-1 DEFAULT (`flags=1`, 950 mV ceiling).
#[test]
fn parse_volt_config_handles_existing_fixture_shapes_and_masked_950mv() {
    // Legacy `P[20]` table layout is rejected at both +0x50 and +0x6c.
    let mut p20_tbl = [0u8; 10 + 4 * 28];
    p20_tbl[..10].copy_from_slice(&[0x10, 0x0a, 0x1c, 0x04, 0xff, 0xff, 0x01, 0xe0, 0x01, 0x00]);
    p20_tbl[10] = 0x01;
    p20_tbl[10 + 24..10 + 26].copy_from_slice(&5_000u16.to_le_bytes());
    for slot in [0x50usize, 0x6c] {
        let mut rom = rom_with_p(0x74);
        rom[0x40 + 0x68..0x40 + 0x6c].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x100..0x105].copy_from_slice(&[0x10, 5, 7, 1, 0]);
        rom[0x105..0x109].copy_from_slice(&718_750u32.to_le_bytes());
        rom[0x40 + slot..0x44 + slot].copy_from_slice(&0x180u32.to_le_bytes());
        rom[0x180..0x180 + p20_tbl.len()].copy_from_slice(&p20_tbl);
        assert_eq!(parse_volt(&rom), None, "legacy P[20] at {slot:#x}");
    }

    // Reused V/F profile fixture (PMU type 0x03, zero PWM params, no VOLT_RAIL) is rejected.
    let mut vf_rom = vf_profile_rom(1380, 1245, 650_000, 950_000);
    assert_eq!(parse_volt(&vf_rom), None);

    // Real-shaped VOLT_RAIL + slot-0 SLEEP (`raw_op=1` in byte 11) + slot-1 DEFAULT (`flags=1`
    // in byte 15, 950 mV cap): `parse_volt_config` masks bytes 11/15 and selects slot 1.
    vf_rom[0x40 + 0x68..0x40 + 0x6c].copy_from_slice(&0x480u32.to_le_bytes());
    vf_rom[0x480..0x485].copy_from_slice(&[0x10, 5, 12, 1, 0]);
    vf_rom[0x485..0x489].copy_from_slice(&718_750u32.to_le_bytes());
    vf_rom[0x500..0x504].copy_from_slice(&[0x10, 4, 24, 2]);
    VoltDevSpec {
        raw_op: 1,
        max_uv: 950_000,
        ..VoltDevSpec::DEFAULT
    }
    .write(&mut vf_rom[0x504..0x504 + 24]);
    VoltDevSpec {
        raw_op: 0,
        max_uv: 950_000,
        flags: 1,
        ..VoltDevSpec::DEFAULT
    }
    .write(&mut vf_rom[0x504 + 24..0x504 + 48]);
    let cfg = parse_volt(&vf_rom).expect("masked slot-1 default parses");
    assert_eq!(
        (
            cfg.default_pwm_dev_idx,
            cfg.volt_min_uv,
            cfg.volt_max_uv,
            cfg.volt_step_uv
        ),
        (1, 500_000, 950_000, 6_250)
    );
}
