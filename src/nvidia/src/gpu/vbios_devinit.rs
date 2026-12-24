//! GV100 Cold-POST / VBIOS Devinit on PMU (`_nv031121rm`, `_nv037435rm`,
//! `_nv000287rm`, `_nv000288rm`, `_nv000286rm`).
//!
//! When a Tesla V100 is cold-reset (for example via PCIe FLR on VFIO attach),
//! bit 1 of `NV_PGC6_SCI_SW_INTR0_STATUS_CURR` (`0x2240c`) is clear and
//! HBM2/LTC/CE are un-posted (`0x100ce0 == 0`, `0x104028 == 0xbadf3000`).
//! Stock 580.178.04 parses the VBIOS BIT Falcon Data Table (`app_id = 4`,
//! `target_id = 1`, PMU), packs the signed Devinit HS IMEM + DMEM/tables/scripts
//! into two <64 KiB DMA buffers, and runs them on the PMU Falcon via
//! `_nv052043rm` (`acr_unload::launch_hs`, `image_type = 0xb`).
pub mod gm107_gpio;

use super::{acr_load::PMU_BASE, bus_stage, nvdec_hs_run as flcn, registers::RegisterIo};
use nv_rs_abi::NvStatus;

/// Pascal architecture selected from `PMC_BOOT_0` for cold VBIOS Devinit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PascalDevinitChip {
    Gp102,
    Gp104,
    Gp106,
    Gp107,
    Gp108,
}

impl PascalDevinitChip {
    /// Map the supported Pascal PMC_BOOT_0 architecture field, refusing bus faults.
    pub const fn from_boot0(boot0: Option<u32>) -> Option<Self> {
        let value = match boot0 {
            Some(value) if value != u32::MAX && value >> 20 != 0xbad => value,
            _ => return None,
        };
        match (value >> 20) & 0x1ff {
            0x132 => Some(Self::Gp102),
            0x134 => Some(Self::Gp104),
            0x136 => Some(Self::Gp106),
            0x137 => Some(Self::Gp107),
            0x138 => Some(Self::Gp108),
            _ => None,
        }
    }

    pub const fn uses_gp107_sequence(self) -> bool {
        matches!(self, Self::Gp107 | Self::Gp108)
    }

    pub const fn matches_verified_device(self, device: u16) -> bool {
        matches!(
            (device, self),
            (0x1b81 | 0x1bb3, Self::Gp104) | (0x1cb3, Self::Gp107)
        )
    }
}

/// GeForce GTX 1080 device IDs (desktop `0x1b80`, mobile `0x1ba0`, Max-Q `0x1be0`; one name
/// index in stock's device-name table). #545 reports a cold GTX 1080 failing on the legacy path.
pub const GTX_1080_DEVICES: [u16; 3] = [0x1b80, 0x1ba0, 0x1be0];

/// Whether the selected unverified Pascal cold-POST path admits this device and identity.
pub const fn cold_post_admitted(
    device: u16,
    chip: PascalDevinitChip,
    allow_unverified: bool,
) -> bool {
    if is_gtx_1080(device) || matches!(chip, PascalDevinitChip::Gp102) {
        return false;
    }
    chip.matches_verified_device(device) || allow_unverified
}

pub const fn is_gtx_1080(device: u16) -> bool {
    device == GTX_1080_DEVICES[0] || device == GTX_1080_DEVICES[1] || device == GTX_1080_DEVICES[2]
}

/// Register polled by GP104 `_nv031120rm(gpu, 2)` and GV100 `_nv031121rm(gpu, 2)`.
pub const REG_DEVINIT_COMPLETED: u32 = 0x2_240c;
pub const DEVINIT_COMPLETED_BIT: u32 = 1 << 1;
/// Image type passed to `_nv052043rm` by `_nv000286rm`.
pub const PMU_IMAGE_TYPE_DEVINIT: u32 = 0xb;
/// Image type passed to `_nv052043rm` by `_nv060122rm` (26cbe2).
pub const PMU_IMAGE_TYPE_PREOS: u32 = 0xc;
/// Maximum DMA buffer size checked by `_nv000288rm` (`< 0x10000`).
pub const MAX_DEVINIT_DMA_BYTES: usize = 0x10000;
/// Minimum PROM prefix covering image 0 + UEFI image 1 + image 2 Devinit ucode.
pub const GV100_DEVINIT_PROM_BYTES: usize = 0x4_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    NoBitHeader,
    NoFalconDataToken,
    NoPmuLookupTable,
    NoDevinitEntry,
    BadUcodeDesc,
    NoAppInterface,
    NoDevinitInterface,
    BufferTooSmall,
    OversizedImage,
}

/// Parsed GV100 VBIOS Devinit HS ucode + tables + scripts (`_nv000287rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevinitImage {
    /// Physical offset in the raw PROM image where `FALCON_UCODE_DESC_V1` payload begins.
    pub ucode_rom_offset: usize,
    /// Virtual entry point. `_nv000286rm` sends 0 for Devinit instead (2ab212).
    pub entry: u32,
    pub imem_phys_base: u32,
    pub imem_load_size: u32,
    pub imem_virt_base: u32,
    pub imem_sec_base: u32,
    pub imem_sec_size: u32,
    pub dmem_offset: u32,
    pub dmem_phys_base: u32,
    pub dmem_load_size: u32,
    /// Optional DMEM offset of `DEVINIT_ENGINE_BOOT_STATUS` (`app_id == 3`).
    pub boot_status_dmem_off: Option<u32>,
    /// DMEM destination and physical ROM offset/size of Devinit tables.
    pub tables_dmem_off: u32,
    pub tables_rom_off: usize,
    pub tables_size: u32,
    /// DMEM destination and physical ROM offset/size of Devinit scripts.
    pub scripts_dmem_off: u32,
    pub scripts_rom_off: usize,
    pub scripts_size: u32,
}

/// Sizes and descriptor metadata produced by `_nv000288rm` for `_nv000286rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedDevinit {
    pub code_buf_size: u32,
    pub data_buf_size: u32,
    pub non_sec_code_off: u32,
    pub non_sec_code_size: u32,
    pub sec_code_off: u32,
    pub sec_code_size: u32,
}

/// Decodes `REG_DEVINIT_COMPLETED` (`0x2240c`), rejecting PRI/bus-error words
/// (`0xffff_ffff` or `0xbadxxxxx`) that would otherwise look like a completed POST.
pub const fn decode_devinit_posted_word(word: u32) -> Option<bool> {
    if word == u32::MAX || word >> 20 == 0xbad {
        None
    } else {
        Some(word & DEVINIT_COMPLETED_BIT != 0)
    }
}

/// `_nv031121rm(gpu, 2)`: returns `true` if Devinit POST has already completed.
pub fn is_gpu_posted<I: RegisterIo>(io: &mut I) -> Result<bool, NvStatus> {
    Ok(decode_devinit_posted_word(io.read32(REG_DEVINIT_COMPLETED)?).unwrap_or(false))
}

/// A failed BAR0 read can look like a completed POST if only bit 1 is checked.
pub fn gp104_posted<I: RegisterIo>(io: &mut I) -> Option<bool> {
    decode_devinit_posted_word(io.read32(REG_DEVINIT_COMPLETED).ok()?)
}

/// GP104 first-open admission. Read the framebuffer geometry only after Devinit
/// has completed, under the same register lock used to start the adapter.
pub fn gp104_posted_vram_bytes<I: RegisterIo>(io: &mut I) -> Option<u64> {
    if !gp104_posted(io)? {
        return None;
    }
    crate::mmu::vram::read_vram_bytes_for_family(super::chip_arch::ArchFamily::Pascal, |reg| {
        io.read32(reg).ok()
    })
}

/// Single-GPU cold path in _nv000283rm before _nv000286rm. The clock
/// constructor has run, and ClockManager+8a0 is still null at this stage.
pub fn gp104_prepare_devinit<I: RegisterIo>(io: &mut I, gpu_4de4: bool) -> Result<(), NvStatus> {
    prepare_devinit(io, gpu_4de4, false)
}

/// GP107 (`PMC_BOOT_42` arch 0x137) cold path before `_nv000286rm`.
///
/// A GP107 that is not the boot display is never POSTed by the system BIOS and
/// comes up with `NV_PMC_ENABLE` = `0x40002020`. The stock driver enables every
/// unit (`0xffffffff`) before Devinit `[T]` (580 BAR0 trace of a cold Quadro P400,
/// VFIO guest); without it the Devinit HS image runs to completion but cannot
/// program the memory controller and the board stays un-POSTed `[O]`.
///
/// The ClockManager+378 hook differs from GP104 `[A]`: `_nv005865rm` installs
/// `_nv020722rm` for HAL index group 1 bits 0..2 (GP107/GP108) instead of
/// `_nv020721rm` (GP102/GP104/GP106) [D: stock HAL binders]. It reads `0x205e4`
/// first, runs ClockManager+380 (`_nv020717rm`, the same `0x1373xx` writes) only
/// when bit 0 is clear, and never writes `0xe9f8` [D: stock decompilation].
pub fn gp107_prepare_devinit<I: RegisterIo>(io: &mut I) -> Result<(), NvStatus> {
    io.read32(NV_PMC_ENABLE)?;
    io.write32(NV_PMC_ENABLE, 0xffff_ffff)?;
    io.read32(NV_PMC_ENABLE)?;
    prepare_devinit(io, false, true)
}

const NV_PMC_ENABLE: u32 = 0x200;

fn prepare_devinit<I: RegisterIo>(io: &mut I, gpu_4de4: bool, gp107: bool) -> Result<(), NvStatus> {
    // GPU+780 (_nv031068rm), then GPU+610 (_nv031273rm) for selector 2.
    io.write32(bus_stage::BUS_INTR_0, 0xe)?;
    io.write32(bus_stage::TIMEOUT_ADDRESS, 0)?;
    let posted = io.read32(REG_DEVINIT_COMPLETED)?;
    io.write32(REG_DEVINIT_COMPLETED, posted & !DEVINIT_COMPLETED_BIT)?;

    // _nv031059rm selects the empty GP104 MC+1b0 and ClockManager+378
    // (_nv020721rm), which invokes ClockManager+380 (_nv020717rm).
    if gp107 && io.read32(0x2_05e4)? & 1 != 0 {
        return Ok(());
    }
    io.write32(0x13_73f0, 1)?;
    io.write32(0x13_7380, 0)?;
    io.write32(0x13_7360, 3)?;
    let divider = io.read32(0x13_7310)?;
    let value = divider & 0xffff_c0c0 | 0x606;
    io.write32(0x13_7310, value)?;
    if divider & (1 << 27) != 0 {
        io.write32(0x13_7310, value & !(1 << 27))?;
    }
    if gp107 {
        return Ok(());
    }
    if io.read32(0x2_05e4)? & 1 == 0 || gpu_4de4 {
        io.write32(0xe9f8, 3)?;
    }
    Ok(())
}

/// PMU+310 (`_nv051954rm`) with the GP104 bus, VBIOS and PMU callbacks.
pub fn gp104_preos<I: flcn::Io>(io: &mut I) -> Result<NvStatus, NvStatus> {
    preos_with_hook(io, |io| {
        // GP104's PMU+2f0 hook (_nv052401rm) returns immediately. The
        // surrounding callback still reads PMU CPUCTL through _nv028552rm.
        io.read32(PMU_BASE + flcn::CPUCTL)?;
        Ok(NvStatus::OK)
    })
}

/// PMU+310 (`_nv051954rm`) and the GV100 PMU+2f0 hook (`_nv052403rm`).
/// Its PMU+a00 child waits on `_nv028552rm`: after the GV100 Falcon
/// constructors and parent initialisation, `+0x548=0x10a000`, `+0x558=0`,
/// and `+0x581=1`, so it reads `0x10a100` and accepts bit 4.
pub fn gv100_preos<I: super::acr_load::Services>(io: &mut I) -> Result<NvStatus, NvStatus> {
    preos_with_hook(io, |io| match super::acr_load::pmu_slot_2f0(io) {
        Ok(status) => Ok(status),
        Err(super::acr_load::Error::Provider(status)) => Err(status),
        Err(_) => Err(super::acr_load::GENERIC),
    })
}

fn preos_with_hook<I: flcn::Io>(
    io: &mut I,
    hook: impl FnOnce(&mut I) -> Result<NvStatus, NvStatus>,
) -> Result<NvStatus, NvStatus> {
    if io.read32(0x1728)? & 1 != 0 || io.read32(0x1724)? & (1 << 30) == 0 {
        return Ok(NvStatus::OK);
    }
    let mut timeout = io.timeout_start(150_000, 0)?;
    let mut status = NvStatus::OK;
    while !matches!((io.read32(0x1594)? >> 12) & 0xf, 5 | 8) {
        if status == flcn::TIMEOUT {
            return Ok(status);
        }
        status = io.timeout_check(&mut timeout, 0x4d)?;
    }
    while status == NvStatus::OK {
        match (io.read32(0x1598)? >> 12) & 0xf {
            0 => status = io.timeout_check(&mut timeout, 0x62)?,
            1 => {
                let hook_status = hook(io)?;
                if hook_status != NvStatus::OK {
                    return Ok(hook_status);
                }
                break;
            }
            _ => break,
        }
    }
    Ok(status)
}

fn rd16(b: &[u8], off: usize) -> Result<u16, Error> {
    crate::le::get::u16(b, off).ok_or(Error::Truncated)
}

fn rd32(b: &[u8], off: usize) -> Result<u32, Error> {
    crate::le::get::u32(b, off).ok_or(Error::Truncated)
}

/// Computes `(image0_len, uefi_skip)` via [`rom_validate::walk_expansion_rom`].
/// Logical offsets `< image0_len` live in image 0; logical offsets `>= image0_len`
/// live in the NVIDIA firmware image after any UEFI (`code_type == 3`) image.
fn expansion_rom_map(rom: &[u8], honor_npde: bool) -> (usize, usize) {
    let walk = super::rom_validate::walk_expansion_rom(rom, honor_npde);
    (walk.img0_len, walk.uefi_skip)
}

fn logical_to_rom(logical: usize, img0_len: usize, uefi_skip: usize) -> usize {
    if img0_len != 0 && logical >= img0_len {
        logical.saturating_add(uefi_skip)
    } else {
        logical
    }
}

/// Parses the GV100/Pascal PMU Devinit HS ucode, tables, and scripts from raw
/// BAR0 PROM bytes (`_nv037435rm` + `_nv000287rm`), preserving the legacy
/// PCIR-only expansion ROM map for existing BAR0 callers.
pub fn parse_devinit_from_rom(rom: &[u8]) -> Result<DevinitImage, Error> {
    parse_devinit_from_rom_impl(rom, false)
}

/// Parses the PMU Devinit HS ucode, tables, and scripts from an ACPI `_ROM`
/// capture validated by [`rom_validate::declared_extent`], honoring the same
/// PCI + `NPDE` image strides and termination rules.
pub fn parse_devinit_from_acpi_rom(rom: &[u8]) -> Result<DevinitImage, Error> {
    parse_devinit_from_rom_impl(rom, true)
}

/// Parses the ROM's PreOS image, which runs the board while no driver does: application 1, target 1 (`_nv037435rm`
/// 263903-26394d, `_nv060132rm`). It has no tables and no scripts (`_nv060141rm`). `None`: the ROM lists none.
pub fn parse_preos_from_rom(rom: &[u8]) -> Result<Option<DevinitImage>, Error> {
    let Some((desc_off, ..)) = find_pmu_ucode(rom, false, 1)? else {
        return Ok(None);
    };
    read_pmu_ucode(rom, desc_off).map(|(image, _)| Some(image))
}

/// Finds `app` for target 1 in the ROM's PMU table. Returns where its descriptor is, for `read_pmu_ucode`, and the
/// map for `logical_to_rom`. The image is not returned: moving one around becomes a `memcpy` call in the kernel object.
fn find_pmu_ucode(
    rom: &[u8],
    honor_npde: bool,
    app: u8,
) -> Result<Option<(usize, usize, usize)>, Error> {
    let bit_pos = rom
        .windows(6)
        .position(|w| w == b"\xff\xb8BIT\x00")
        .ok_or(Error::NoBitHeader)?;
    let hdr_sz = *rom.get(bit_pos + 8).ok_or(Error::Truncated)? as usize;
    let tok_sz = *rom.get(bit_pos + 9).ok_or(Error::Truncated)? as usize;
    let tok_cnt = *rom.get(bit_pos + 10).ok_or(Error::Truncated)? as usize;
    if tok_sz < 6 {
        return Err(Error::NoBitHeader);
    }
    let mut ucode_tbl_logical = None;
    for i in 0..tok_cnt {
        let toff = i
            .checked_mul(tok_sz)
            .and_then(|d| bit_pos.checked_add(hdr_sz)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let tid = *rom.get(toff).ok_or(Error::Truncated)?;
        let dver = *rom
            .get(toff.checked_add(1).ok_or(Error::Truncated)?)
            .ok_or(Error::Truncated)?;
        let dsz = rd16(rom, toff.checked_add(2).ok_or(Error::Truncated)?)?;
        let dptr = rd16(rom, toff.checked_add(4).ok_or(Error::Truncated)?)? as usize;
        if tid == 0x70 && dver == 2 && dsz >= 4 {
            ucode_tbl_logical = Some(rd32(rom, dptr)? as usize);
            break;
        }
    }
    let ucode_tbl_logical = ucode_tbl_logical.ok_or(Error::NoFalconDataToken)?;
    let (img0_len, uefi_skip) = expansion_rom_map(rom, honor_npde);
    let tbl_off = logical_to_rom(ucode_tbl_logical, img0_len, uefi_skip);
    if tbl_off.checked_add(6).is_none_or(|e| e > rom.len()) {
        return Err(Error::NoPmuLookupTable);
    }
    let tbl_ver = rom[tbl_off];
    let tbl_hs = rom[tbl_off + 1] as usize;
    let tbl_es = rom[tbl_off + 2] as usize;
    let tbl_ec = rom[tbl_off + 3] as usize;
    if tbl_ver != 1 || tbl_hs < 6 || tbl_es < 6 || tbl_ec == 0 {
        return Err(Error::NoPmuLookupTable);
    }
    let mut found = None;
    // As in stock: a row past the ROM's end is skipped (2622ae), an unreadable image fails (263958), the last counts.
    // Rows of other applications are not checked, and bad sizes are refused (stock divergence SD-151).
    let rows = (rom.len() + tbl_es).saturating_sub(tbl_off + tbl_hs + 6) / tbl_es;
    for i in 0..tbl_ec.min(rows) {
        let eoff = i
            .checked_mul(tbl_es)
            .and_then(|d| tbl_off.checked_add(tbl_hs)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let app_id = *rom.get(eoff).ok_or(Error::Truncated)?;
        let tgt_id = *rom
            .get(eoff.checked_add(1).ok_or(Error::Truncated)?)
            .ok_or(Error::Truncated)?;
        let data_off = rd32(rom, eoff.checked_add(2).ok_or(Error::Truncated)?)? as usize;
        if app_id == app && tgt_id == 1 {
            let desc_off = logical_to_rom(data_off, img0_len, uefi_skip);
            read_pmu_ucode(rom, desc_off)?;
            found = Some((desc_off, img0_len, uefi_skip));
        }
    }
    Ok(found)
}

/// The image behind one row of the PMU table, with empty tables and scripts, and its interface offset.
fn read_pmu_ucode(rom: &[u8], desc_off: usize) -> Result<(DevinitImage, u32), Error> {
    let stored_sz = rd32(rom, desc_off)?;
    if stored_sz == 0 || (stored_sz & 1) != 0 {
        return Err(Error::BadUcodeDesc);
    }
    let entry = rd32(rom, desc_off.checked_add(0x08).ok_or(Error::Truncated)?)?;
    let interface_off = rd32(rom, desc_off.checked_add(0x0c).ok_or(Error::Truncated)?)?;
    let imem_phys_base = rd32(rom, desc_off.checked_add(0x10).ok_or(Error::Truncated)?)?;
    let imem_load_size = rd32(rom, desc_off.checked_add(0x14).ok_or(Error::Truncated)?)?;
    let imem_virt_base = rd32(rom, desc_off.checked_add(0x18).ok_or(Error::Truncated)?)?;
    let imem_sec_base = rd32(rom, desc_off.checked_add(0x1c).ok_or(Error::Truncated)?)?;
    let imem_sec_size = rd32(rom, desc_off.checked_add(0x20).ok_or(Error::Truncated)?)?;
    let dmem_offset = rd32(rom, desc_off.checked_add(0x24).ok_or(Error::Truncated)?)?;
    let dmem_phys_base = rd32(rom, desc_off.checked_add(0x28).ok_or(Error::Truncated)?)?;
    let dmem_load_size = rd32(rom, desc_off.checked_add(0x2c).ok_or(Error::Truncated)?)?;
    let ucode_rom_offset = desc_off.checked_add(0x30).ok_or(Error::Truncated)?;
    let ucode_end = ucode_rom_offset
        .checked_add(stored_sz as usize)
        .ok_or(Error::Truncated)?;
    let imem_rom_end = ucode_rom_offset
        .checked_add(imem_load_size as usize)
        .ok_or(Error::Truncated)?;
    let dmem_rom_end = ucode_rom_offset
        .checked_add(dmem_offset as usize)
        .and_then(|base| base.checked_add(dmem_load_size as usize))
        .ok_or(Error::Truncated)?;
    if ucode_end > rom.len() || imem_rom_end > rom.len() || dmem_rom_end > rom.len() {
        return Err(Error::Truncated);
    }
    Ok((
        DevinitImage {
            ucode_rom_offset,
            entry,
            imem_phys_base,
            imem_load_size,
            imem_virt_base,
            imem_sec_base,
            imem_sec_size,
            dmem_offset,
            dmem_phys_base,
            dmem_load_size,
            boot_status_dmem_off: None,
            tables_dmem_off: 0,
            tables_rom_off: 0,
            tables_size: 0,
            scripts_dmem_off: 0,
            scripts_rom_off: 0,
            scripts_size: 0,
        },
        interface_off,
    ))
}

fn parse_devinit_from_rom_impl(rom: &[u8], honor_npde: bool) -> Result<DevinitImage, Error> {
    let (desc_off, img0_len, uefi_skip) =
        find_pmu_ucode(rom, honor_npde, 4)?.ok_or(Error::NoDevinitEntry)?;
    let (image, interface_off) = read_pmu_ucode(rom, desc_off)?;
    let DevinitImage {
        ucode_rom_offset,
        dmem_offset,
        dmem_phys_base,
        ..
    } = image;
    let iface_delta = interface_off
        .checked_sub(dmem_phys_base)
        .ok_or(Error::NoAppInterface)?;
    let iface_rom = ucode_rom_offset
        .checked_add(dmem_offset as usize)
        .and_then(|v| v.checked_add(iface_delta as usize))
        .ok_or(Error::NoAppInterface)?;
    let iface_ver = *rom.get(iface_rom).ok_or(Error::NoAppInterface)?;
    let iface_hdr_sz = *rom
        .get(iface_rom.checked_add(1).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    let iface_ent_sz = *rom
        .get(iface_rom.checked_add(2).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    let iface_cnt = *rom
        .get(iface_rom.checked_add(3).ok_or(Error::NoAppInterface)?)
        .ok_or(Error::NoAppInterface)? as usize;
    if iface_ver != 1 || iface_hdr_sz < 4 || iface_ent_sz < 8 || iface_cnt == 0 {
        return Err(Error::NoAppInterface);
    }

    let mut devinit_iface_rom = None;
    let mut boot_status_dmem_off = None;
    for i in 0..iface_cnt {
        let eoff = i
            .checked_mul(iface_ent_sz)
            .and_then(|d| iface_rom.checked_add(iface_hdr_sz)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let aid = rd32(rom, eoff)?;
        let aoff = rd32(rom, eoff.checked_add(4).ok_or(Error::Truncated)?)?;
        if aid == 1 && devinit_iface_rom.is_none() {
            let delta = aoff
                .checked_sub(dmem_phys_base)
                .ok_or(Error::NoDevinitInterface)?;
            let abs = ucode_rom_offset
                .checked_add(dmem_offset as usize)
                .and_then(|v| v.checked_add(delta as usize))
                .ok_or(Error::NoDevinitInterface)?;
            if rd16(rom, abs)? == 1 {
                devinit_iface_rom = Some(abs);
            }
        } else if aid == 3 {
            boot_status_dmem_off = Some(aoff);
        }
    }
    let di_rom = devinit_iface_rom.ok_or(Error::NoDevinitInterface)?;
    let tables_dmem_off = rd32(rom, di_rom.checked_add(0x08).ok_or(Error::Truncated)?)?;
    let tables_rom_logical = rd32(rom, di_rom.checked_add(0x0c).ok_or(Error::Truncated)?)? as usize;
    let scripts_dmem_off = rd32(rom, di_rom.checked_add(0x10).ok_or(Error::Truncated)?)?;
    let scripts_rom_logical =
        rd32(rom, di_rom.checked_add(0x14).ok_or(Error::Truncated)?)? as usize;
    let scripts_size = u32::from(rd16(
        rom,
        di_rom.checked_add(0x1c).ok_or(Error::Truncated)?,
    )?);
    let tables_size = scripts_dmem_off
        .checked_sub(tables_dmem_off)
        .ok_or(Error::NoDevinitInterface)?;
    let tables_rom_off = logical_to_rom(tables_rom_logical, img0_len, uefi_skip);
    let scripts_rom_off = logical_to_rom(scripts_rom_logical, img0_len, uefi_skip);
    if tables_rom_off
        .checked_add(tables_size as usize)
        .is_none_or(|e| e > rom.len())
        || scripts_rom_off
            .checked_add(scripts_size as usize)
            .is_none_or(|e| e > rom.len())
    {
        return Err(Error::Truncated);
    }
    Ok(DevinitImage {
        boot_status_dmem_off,
        tables_dmem_off,
        tables_rom_off,
        tables_size,
        scripts_dmem_off,
        scripts_rom_off,
        scripts_size,
        ..image
    })
}

fn zero_bytes(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(s);
    }
}

/// Exact `_nv000288rm` DMA buffer packer for `buf_code` (`vbios+0x1670`) and
/// `buf_data` (`vbios+0x1678`).
struct ValidatedDevinitPack<'a> {
    code_sz: usize,
    data_sz: usize,
    code_dst_start: usize,
    code_dst_end: usize,
    dmem_end: usize,
    tbl_end: usize,
    scr_end: usize,
    non_sec_code_size: u32,
    sec_code_off: u32,
    sec_code_size: u32,
    imem_src: &'a [u8],
    dmem_src: &'a [u8],
    tables_src: &'a [u8],
    scripts_src: &'a [u8],
}

const fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < a_end && b_start < b_end && a_start < b_end && b_start < a_end
}

fn validate_devinit_pack_layout<'a>(
    rom: &'a [u8],
    img: &DevinitImage,
    code_cap: usize,
    data_cap: usize,
) -> Result<ValidatedDevinitPack<'a>, Error> {
    let code_sz = (img.imem_load_size as usize)
        .checked_add(0xff)
        .map(|v| v & !0xff)
        .ok_or(Error::OversizedImage)?;
    let data_raw = (img.dmem_load_size as usize)
        .checked_add(img.tables_size as usize)
        .and_then(|v| v.checked_add(img.scripts_size as usize))
        .ok_or(Error::OversizedImage)?;
    let data_sz = data_raw
        .checked_add(0xff)
        .map(|v| v & !0xff)
        .ok_or(Error::OversizedImage)?;
    if code_sz == 0 || data_sz == 0 {
        return Err(Error::BadUcodeDesc);
    }
    if code_sz >= MAX_DEVINIT_DMA_BYTES || data_sz >= MAX_DEVINIT_DMA_BYTES {
        return Err(Error::OversizedImage);
    }
    let code_dst_start = img.imem_phys_base as usize;
    let code_dst_end = code_dst_start
        .checked_add(img.imem_load_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    if code_cap < code_sz || code_dst_end > code_sz {
        return Err(Error::BufferTooSmall);
    }
    let dmem_start = img.dmem_phys_base as usize;
    let dmem_end = dmem_start
        .checked_add(img.dmem_load_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    let tbl_start = img.tables_dmem_off as usize;
    let tbl_end = tbl_start
        .checked_add(img.tables_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    let scr_start = img.scripts_dmem_off as usize;
    let scr_end = scr_start
        .checked_add(img.scripts_size as usize)
        .ok_or(Error::BufferTooSmall)?;
    if data_cap < data_sz
        || (img.dmem_load_size != 0 && dmem_end > data_sz)
        || (img.tables_size != 0 && tbl_end > data_sz)
        || (img.scripts_size != 0 && scr_end > data_sz)
        || dmem_end > data_cap
        || tbl_end > data_cap
        || scr_end > data_cap
    {
        return Err(Error::BufferTooSmall);
    }
    if ranges_overlap(dmem_start, dmem_end, tbl_start, tbl_end)
        || ranges_overlap(dmem_start, dmem_end, scr_start, scr_end)
        || ranges_overlap(tbl_start, tbl_end, scr_start, scr_end)
    {
        return Err(Error::BadUcodeDesc);
    }

    // Validate the complete secure-code segment inside the loaded IMEM range
    // `[code_dst_start .. code_dst_end]` (disjoint from the non-secure prefix
    // `[code_dst_start .. non_sec_end]`) and the aligned `sec_code_size` upload
    // range inside `[0 .. code_sz]` whenever `imem_sec_size > 0`. Descriptors
    // without secure code (`imem_sec_size == 0`) upload no secure bytes, so
    // `imem_sec_base` / `imem_virt_base` are not required to satisfy secure
    // offset arithmetic.
    let non_sec_code_size = img
        .imem_load_size
        .checked_sub(img.imem_sec_size)
        .ok_or(Error::BadUcodeDesc)?;
    let non_sec_end = code_dst_start
        .checked_add(non_sec_code_size as usize)
        .ok_or(Error::BadUcodeDesc)?;
    let (sec_code_off, sec_code_size) = if img.imem_sec_size > 0 {
        let sec_code_off = img
            .imem_phys_base
            .checked_add(img.imem_sec_base)
            .and_then(|v| v.checked_sub(img.imem_virt_base))
            .ok_or(Error::BadUcodeDesc)?;
        let sec_code_size = img
            .imem_sec_size
            .checked_add(0xff)
            .map(|v| v & !0xff)
            .ok_or(Error::BadUcodeDesc)?;
        let sec_off = sec_code_off as usize;
        let sec_raw_end = sec_off
            .checked_add(img.imem_sec_size as usize)
            .ok_or(Error::BadUcodeDesc)?;
        let sec_aligned_end = sec_off
            .checked_add(sec_code_size as usize)
            .ok_or(Error::BadUcodeDesc)?;
        if sec_off < code_dst_start
            || sec_off < non_sec_end
            || sec_raw_end > code_dst_end
            || sec_aligned_end > code_sz
        {
            return Err(Error::BadUcodeDesc);
        }
        (sec_code_off, sec_code_size)
    } else {
        (0, 0)
    };

    let imem_src = img
        .ucode_rom_offset
        .checked_add(img.imem_load_size as usize)
        .and_then(|end| rom.get(img.ucode_rom_offset..end))
        .ok_or(Error::Truncated)?;
    let dmem_rom = img
        .ucode_rom_offset
        .checked_add(img.dmem_offset as usize)
        .ok_or(Error::Truncated)?;
    let dmem_src = dmem_rom
        .checked_add(img.dmem_load_size as usize)
        .and_then(|end| rom.get(dmem_rom..end))
        .ok_or(Error::Truncated)?;
    let tables_src = img
        .tables_rom_off
        .checked_add(img.tables_size as usize)
        .and_then(|end| rom.get(img.tables_rom_off..end))
        .ok_or(Error::Truncated)?;
    let scripts_src = img
        .scripts_rom_off
        .checked_add(img.scripts_size as usize)
        .and_then(|end| rom.get(img.scripts_rom_off..end))
        .ok_or(Error::Truncated)?;

    Ok(ValidatedDevinitPack {
        code_sz,
        data_sz,
        code_dst_start,
        code_dst_end,
        dmem_end,
        tbl_end,
        scr_end,
        non_sec_code_size,
        sec_code_off,
        sec_code_size,
        imem_src,
        dmem_src,
        tables_src,
        scripts_src,
    })
}

/// Returns whether `img` passes the same [`validate_devinit_pack_layout`] checks
/// (DMA size, upload-prefix destination bounds, secure-code range, and ROM slices)
/// that [`pack_devinit_buffers`] enforces for cold POST.
pub fn devinit_packable(rom: &[u8], img: &DevinitImage) -> bool {
    validate_devinit_pack_layout(rom, img, MAX_DEVINIT_DMA_BYTES, MAX_DEVINIT_DMA_BYTES).is_ok()
}

pub fn pack_devinit_buffers(
    rom: &[u8],
    img: &DevinitImage,
    code_buf: &mut [u8],
    data_buf: &mut [u8],
) -> Result<PackedDevinit, Error> {
    let layout = validate_devinit_pack_layout(rom, img, code_buf.len(), data_buf.len())?;

    zero_bytes(&mut code_buf[..layout.code_sz]);
    copy_bytes(
        &mut code_buf[layout.code_dst_start..layout.code_dst_end],
        layout.imem_src,
    );

    zero_bytes(&mut data_buf[..layout.data_sz]);
    copy_bytes(
        &mut data_buf[img.dmem_phys_base as usize..layout.dmem_end],
        layout.dmem_src,
    );
    if let Some(bs_off) = img.boot_status_dmem_off {
        if let Some(z) = (bs_off as usize).checked_add(8) {
            if z.checked_add(4).is_some_and(|e| e <= layout.data_sz) {
                copy_bytes(&mut data_buf[z..z + 4], &0u32.to_le_bytes());
            }
        }
    }
    copy_bytes(
        &mut data_buf[img.tables_dmem_off as usize..layout.tbl_end],
        layout.tables_src,
    );
    copy_bytes(
        &mut data_buf[img.scripts_dmem_off as usize..layout.scr_end],
        layout.scripts_src,
    );

    Ok(PackedDevinit {
        code_buf_size: layout.code_sz as u32,
        data_buf_size: layout.data_sz as u32,
        non_sec_code_off: img.imem_phys_base,
        non_sec_code_size: layout.non_sec_code_size,
        sec_code_off: layout.sec_code_off,
        sec_code_size: layout.sec_code_size,
    })
}

/// Exact `_nv000286rm` 0x54-byte `RM_FLCN_BL_DMEM_DESC` for PMU HS Devinit.
pub fn build_pmu_bl_desc(packed: &PackedDevinit, code_dma: u64, data_dma: u64) -> [u8; 0x54] {
    let mut desc = [0u8; 0x54];
    desc[0x20..0x24].copy_from_slice(&4u32.to_le_bytes());
    desc[0x24..0x2c].copy_from_slice(&code_dma.to_le_bytes());
    desc[0x2c..0x30].copy_from_slice(&packed.non_sec_code_off.to_le_bytes());
    desc[0x30..0x34].copy_from_slice(&packed.non_sec_code_size.to_le_bytes());
    desc[0x34..0x38].copy_from_slice(&packed.sec_code_off.to_le_bytes());
    desc[0x38..0x3c].copy_from_slice(&packed.sec_code_size.to_le_bytes());
    desc[0x3c..0x40].copy_from_slice(&0u32.to_le_bytes());
    desc[0x40..0x48].copy_from_slice(&data_dma.to_le_bytes());
    desc[0x48..0x4c].copy_from_slice(&packed.data_buf_size.to_le_bytes());
    desc
}

/// The descriptor `_nv060122rm` builds for the PreOS image (26cb76-26cbd7):
/// the devinit one, with the image's own entry point instead of zero.
pub fn build_preos_desc(packed: &PackedDevinit, entry: u32, code: u64, data: u64) -> [u8; 0x54] {
    let mut desc = build_pmu_bl_desc(packed, code, data);
    crate::le::set::u32(&mut desc, 0x3c, entry);
    desc
}

// ---------------------------------------------------------------------------
// InfoROM Parser Suite (`_nv036917rm`, `_nv037381rm`, `_nv013828rm`,
// `_nv013819rm`, `_nv013760rm`, `_nv037086rm`, `_nv037346rm`, `_nv037098rm`,
// `_nv037182rm`, `_nv037183rm`, `_nv037249rm`)
// ---------------------------------------------------------------------------

/// InfoROM object header (`"3s2bwb"`, 8 bytes) parsed by `_nv037095rm` / `_nv013828rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomObjectHeader {
    pub object_type: [u8; 3],
    pub version: u8,
    pub subversion: u8,
    pub size: u16,
    pub checksum: u8,
}

/// InfoROM `ROM` / `RFR` / `ROX` directory entry (`_nv013760rm`: 5 bytes each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomDirEntry {
    pub object_type: [u8; 3],
    pub offset: u16,
}

/// Decoded InfoROM `ROM` root filesystem directory (`_nv013760rm`: max 19 entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomDirectory {
    pub header: InfoRomObjectHeader,
    pub count: u8,
    pub entries: [InfoRomDirEntry; 19],
}

/// Decoded InfoROM `IMG` object (`"3s2bwb16b4w32b"`, 64 bytes, `_nv037086rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomImg {
    pub header: InfoRomObjectHeader,
    pub version_str: [u8; 16],
    pub flags: [u16; 4],
}

/// Decoded InfoROM `OBD` board info object (`"3s2bwbd116b"` 128B / `"3s2bwbd111b3d89b"` 224B, `_nv037346rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomObd {
    pub header: InfoRomObjectHeader,
    pub build_date: u32,
    pub marketing_name: [u8; 24],
    pub serial_number: [u8; 16],
    pub part_number: [u8; 20],
}

/// Decoded InfoROM `OEM` object (`"3s2bwb504b"`, 512 bytes, `_nv037346rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomOem {
    pub header: InfoRomObjectHeader,
    /// First 64 bytes of OEM info payload (full 504B stays in caller buffer to keep stack small).
    pub oem_info_prefix: [u8; 64],
    pub payload_len: u16,
}

/// Decoded InfoROM `ECC` object (v3 / v5 / v6 aggregate SBE/DBE counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomEcc {
    pub header: InfoRomObjectHeader,
    pub sbe_total: u64,
    pub dbe_total: u64,
}

/// Decoded InfoROM `RRL` row-remapper log summary (`_nv037182rm` / `_nv037183rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomRrl {
    pub header: InfoRomObjectHeader,
    pub flags: u32,
    /// Clamped to `0x200` when `(raw_max - 1) > 0x1ff` per `_nv037182rm` / `_nv037183rm`.
    pub max_entry_count: u32,
    pub valid_entries: u32,
}

/// Decoded InfoROM `PBL` page-blacklist summary (v2.00 / v2.01 / v3.00).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomPbl {
    pub header: InfoRomObjectHeader,
    pub page_size_log2: u8,
    pub retired_count: u8,
    pub max_entries: u16,
    /// Up to 8 first retired page addresses for quick inspection.
    pub sample_pages: [u64; 8],
}

/// Decoded InfoROM `PWR` power/TGP limits object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomPwr {
    pub header: InfoRomObjectHeader,
    pub rated_tgp_mw: u32,
    pub max_tgp_mw: u32,
    pub min_tgp_mw: u32,
}

/// Decoded InfoROM `SEN` / `EEN` / `DEN` thermal/enablement sensor object (`"3s2bwb26d"`, 112B, `_nv037353rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomSen {
    pub header: InfoRomObjectHeader,
    /// Odd-parity bit computed by `_nv037098rm` over the 26-dword array.
    pub parity_enabled: bool,
    pub first_nonzero_word: u32,
}

/// Decoded InfoROM `GXI` GSP/InfoROM metadata object (`_nv037249rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InfoRomGxi {
    pub header: InfoRomObjectHeader,
    pub activation_state: u8,
    pub metadata_len: u16,
}

/// Exact `inforomCalculateChecksum` (`_nv037353rm` / `_nv013819rm`): two's-complement 8-bit byte sum.
pub fn inforom_calculate_checksum(bytes: &[u8]) -> u8 {
    let sum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    0u8.wrapping_sub(sum)
}

/// Verifies an InfoROM object's byte-sum checksum (8-bit sum of all bytes == 0).
pub fn inforom_verify_checksum(bytes: &[u8]) -> bool {
    bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

/// Exact `_nv013819rm` (`0x68de8b0`): validates a 128-byte InfoROM RFR/ROX filesystem block
/// (16-byte block header + 112-byte payload). If bit 3 of `header[0]` is set, checksum is skipped.
/// Otherwise sums all 127 bytes excluding `header[8]` and checks `header[8] == 0u8.wrapping_sub(sum)`.
pub fn inforom_validate_rfr_block(header: &[u8; 16], payload: &[u8; 0x70]) -> NvStatus {
    if ((header[0] >> 3) & 1) != 0 {
        return NvStatus::OK;
    }
    let mut sum = 0u8;
    for (i, &b) in header.iter().enumerate() {
        if i != 8 {
            sum = sum.wrapping_add(b);
        }
    }
    for &b in payload.iter() {
        sum = sum.wrapping_add(b);
    }
    if header[8] == 0u8.wrapping_sub(sum) {
        NvStatus::OK
    } else {
        NvStatus(0x25) // NV_ERR_INVALID_DATA
    }
}

/// Exact `_nv013828rm` (`0x68e20c0`): validates expected 3-byte object type and packed size
/// against the raw 8-byte InfoROM object header.
pub fn inforom_validate_object_header(
    expected_type: &[u8; 3],
    expected_size: u16,
    packed: &[u8],
) -> NvStatus {
    if packed.len() < 8 {
        return NvStatus(0x25);
    }
    let actual_size = u16::from_le_bytes([packed[5], packed[6]]);
    if actual_size != expected_size {
        return NvStatus(0x25);
    }
    if packed[0] != expected_type[0]
        || packed[1] != expected_type[1]
        || packed[2] != expected_type[2]
    {
        return NvStatus(0x25);
    }
    NvStatus::OK
}

/// Exact `_nv036917rm` (`0x68e1890`): `inforomCalcPackedObjectSize(fmt)`.
/// Returns `0` on invalid format character or odd `'n'` nibble count.
pub fn inforom_packed_object_size(fmt: &[u8]) -> u32 {
    let mut i = 0usize;
    let mut total = 0u32;
    while i < fmt.len() && fmt[i] != 0 {
        let has_digits = fmt[i].is_ascii_digit();
        let mut count = 0u32;
        if has_digits {
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                count = count
                    .wrapping_mul(10)
                    .wrapping_add(u32::from(fmt[i] - b'0'));
                i += 1;
            }
            if (count as u16) == 0 {
                count = 1;
            }
        } else {
            count = 1;
        }
        if i >= fmt.len() || fmt[i] == 0 {
            return 0;
        }
        let ch = fmt[i];
        i += 1;
        match ch {
            b's' | b'b' | b'x' => total = total.wrapping_add(count),
            b'w' => total = total.wrapping_add(count.wrapping_mul(2)),
            b't' => total = total.wrapping_add(count.wrapping_mul(3)),
            b'd' => total = total.wrapping_add(count.wrapping_mul(4)),
            b'q' => total = total.wrapping_add(count.wrapping_mul(8)),
            b'n' => {
                if !has_digits || (count & 1) != 0 {
                    return 0;
                }
                total = total.wrapping_add(u32::from((count as u16) >> 1));
            }
            _ => return 0,
        }
    }
    total
}

/// Exact `_nv037381rm` (`0x68e1af0`): `inforomUnpackObject(fmt, packed, unpacked)`.
/// Returns `Ok(bytes_written)` on success or `Err(NvStatus(0x44))` on format/bounds error.
pub fn inforom_unpack_object(fmt: &[u8], packed: &[u8], out: &mut [u8]) -> Result<usize, NvStatus> {
    let mut fi = 0usize;
    let mut pi = 0usize;
    let mut oi = 0usize;
    while fi < fmt.len() && fmt[fi] != 0 {
        let mut count = 1u16;
        if fmt[fi].is_ascii_digit() {
            let mut acc = 0u16;
            while fi < fmt.len() && fmt[fi].is_ascii_digit() {
                acc = acc.wrapping_mul(10).wrapping_add(u16::from(fmt[fi] - b'0'));
                fi += 1;
            }
            count = if acc == 0 { 1 } else { acc };
        }
        if fi >= fmt.len() || fmt[fi] == 0 {
            return Err(NvStatus(0x44));
        }
        let ch = fmt[fi];
        fi += 1;
        match ch {
            b'x' => {
                let n = count as usize;
                let src = packed.get(pi..pi + n).ok_or(NvStatus(0x44))?;
                let adv = (n + 3) & !3;
                if oi + adv > out.len() {
                    return Err(NvStatus(0x44));
                }
                copy_bytes(&mut out[oi..oi + n], src);
                pi += n;
                oi += adv;
            }
            b'n' => {
                if (count & 1) != 0 {
                    return Err(NvStatus(0x44));
                }
                let mut rem = count;
                while rem > 0 {
                    let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                    pi += 1;
                    if oi + 8 > out.len() {
                        return Err(NvStatus(0x44));
                    }
                    out[oi..oi + 4].copy_from_slice(&u32::from(b & 0xf).to_le_bytes());
                    out[oi + 4..oi + 8].copy_from_slice(&u32::from(b >> 4).to_le_bytes());
                    oi += 8;
                    rem -= 2;
                }
            }
            b's' | b'b' | b'w' | b't' | b'd' | b'q' => {
                for _ in 0..count {
                    match ch {
                        b's' => {
                            let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                            pi += 1;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v = (b as i8) as i32 as u32;
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b'b' => {
                            let b = *packed.get(pi).ok_or(NvStatus(0x44))?;
                            pi += 1;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 4].copy_from_slice(&u32::from(b).to_le_bytes());
                            oi += 4;
                        }
                        b'w' => {
                            let s = packed.get(pi..pi + 2).ok_or(NvStatus(0x44))?;
                            pi += 2;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v = u32::from(u16::from_le_bytes([s[0], s[1]]));
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b't' => {
                            let s = packed.get(pi..pi + 3).ok_or(NvStatus(0x44))?;
                            pi += 3;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            let v =
                                u32::from(s[0]) | (u32::from(s[1]) << 8) | (u32::from(s[2]) << 16);
                            out[oi..oi + 4].copy_from_slice(&v.to_le_bytes());
                            oi += 4;
                        }
                        b'd' => {
                            let s = packed.get(pi..pi + 4).ok_or(NvStatus(0x44))?;
                            pi += 4;
                            if oi + 4 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 4].copy_from_slice(s);
                            oi += 4;
                        }
                        b'q' => {
                            let s = packed.get(pi..pi + 8).ok_or(NvStatus(0x44))?;
                            pi += 8;
                            if oi + 8 > out.len() {
                                return Err(NvStatus(0x44));
                            }
                            out[oi..oi + 8].copy_from_slice(s);
                            oi += 8;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            _ => return Err(NvStatus(0x44)),
        }
    }
    Ok(oi)
}

/// Exact `_nv037098rm` (`0x68e10f0`): scans `words` for the first non-zero 32-bit word and
/// returns `popcount(word) & 1 != 0` (used for `SEN`/`EEN`/`DEN` InfoROM objects).
pub fn inforom_first_nonzero_parity(words: &[u32]) -> bool {
    for &w in words {
        if w != 0 {
            return (w.count_ones() & 1) != 0;
        }
    }
    false
}

/// Parses an 8-byte InfoROM object header, optionally verifying the inner object
/// checksum byte. Flat-ROM callers must pass `verify_checksum = true`; GP100/GV100
/// block-FS callers pass `false` because that format does not maintain the byte. It has
/// a checksum per block instead, which is not checked with state bit 3 set.
fn parse_inforom_header_with_checksum(
    raw: &[u8],
    verify_checksum: bool,
) -> Result<InfoRomObjectHeader, NvStatus> {
    if raw.len() < 8 {
        return Err(NvStatus(0x25));
    }
    let size = crate::le::idx::u16(raw, 5);
    // For `PBL` stock looks at the version before the size (stock divergence SD-104).
    if (size as usize) < 8 || (size as usize) > raw.len() {
        return Err(NvStatus(0x25));
    }
    if verify_checksum && !inforom_verify_checksum(&raw[..size as usize]) {
        return Err(NvStatus(0x25));
    }
    Ok(InfoRomObjectHeader {
        object_type: [raw[0], raw[1], raw[2]],
        version: raw[3],
        subversion: raw[4],
        size,
        checksum: raw[7],
    })
}

/// Parses and checksum-validates an 8-byte InfoROM object header.
pub fn parse_inforom_header(raw: &[u8]) -> Result<InfoRomObjectHeader, NvStatus> {
    parse_inforom_header_with_checksum(raw, true)
}

/// Parses an InfoROM `ROM` / `RFR` / `ROX` root directory object (`_nv013760rm`).
pub fn parse_inforom_directory(raw: &[u8]) -> Result<InfoRomDirectory, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"ROM"
        && &header.object_type != b"RFR"
        && &header.object_type != b"ROX"
    {
        return Err(NvStatus(0x25));
    }
    let max_slots = match header.size {
        0x40 => 10usize,
        0x70 => 19usize,
        _ => return Err(NvStatus(0x25)),
    };
    let mut entries = [InfoRomDirEntry {
        object_type: [0; 3],
        offset: 0,
    }; 19];
    let mut count = 0usize;
    for slot in 0..max_slots {
        let off = 0xe + slot * 5;
        let b0 = raw[off];
        let b1 = raw[off + 1];
        let b2 = raw[off + 2];
        let is_zero = b0 == 0 && b1 == 0 && b2 == 0;
        let is_erased = (b0 & b1 & b2) == 0xff;
        if !is_zero && !is_erased {
            entries[count] = InfoRomDirEntry {
                object_type: [b0, b1, b2],
                offset: u16::from_le_bytes([raw[off + 3], raw[off + 4]]),
            };
            count += 1;
        }
    }
    Ok(InfoRomDirectory {
        header,
        count: count as u8,
        entries,
    })
}

/// Parses an InfoROM `IMG` object (`"3s2bwb16b4w32b"`, 64 bytes, `_nv037086rm`).
pub fn parse_inforom_img(raw: &[u8]) -> Result<InfoRomImg, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if inforom_validate_object_header(b"IMG", 64, raw) != NvStatus::OK {
        return Err(NvStatus(0x25));
    }
    let mut version_str = [0u8; 16];
    copy_bytes(&mut version_str, &raw[8..24]);
    let flags = [
        u16::from_le_bytes([raw[24], raw[25]]),
        u16::from_le_bytes([raw[26], raw[27]]),
        u16::from_le_bytes([raw[28], raw[29]]),
        u16::from_le_bytes([raw[30], raw[31]]),
    ];
    Ok(InfoRomImg {
        header,
        version_str,
        flags,
    })
}

/// Parses an InfoROM `OBD` board info object (`"3s2bwbd116b"` 128B or `"3s2bwbd111b3d89b"` 224B).
pub fn parse_inforom_obd(raw: &[u8]) -> Result<InfoRomObd, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"OBD" || header.size < 128 {
        return Err(NvStatus(0x25));
    }
    let build_date = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let mut marketing_name = [0u8; 24];
    let mut serial_number = [0u8; 16];
    let mut part_number = [0u8; 20];
    copy_bytes(&mut marketing_name, &raw[12..36]);
    copy_bytes(&mut serial_number, &raw[36..52]);
    copy_bytes(&mut part_number, &raw[52..72]);
    Ok(InfoRomObd {
        header,
        build_date,
        marketing_name,
        serial_number,
        part_number,
    })
}

/// Parses an InfoROM `OEM` object (`"3s2bwb504b"`, 512 bytes, `_nv037346rm`).
pub fn parse_inforom_oem(raw: &[u8]) -> Result<InfoRomOem, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if inforom_validate_object_header(b"OEM", 512, raw) != NvStatus::OK {
        return Err(NvStatus(0x25));
    }
    let mut oem_info_prefix = [0u8; 64];
    copy_bytes(&mut oem_info_prefix, &raw[8..72]);
    Ok(InfoRomOem {
        header,
        oem_info_prefix,
        payload_len: 504,
    })
}

/// Parses an InfoROM `ECC` object (v3 / v5 / v6 aggregate SBE/DBE counts).
pub fn parse_inforom_ecc(raw: &[u8]) -> Result<InfoRomEcc, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"ECC" || header.size < 24 {
        return Err(NvStatus(0x25));
    }
    let (sbe_total, dbe_total) = match header.version {
        3 => {
            let sbe = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as u64;
            let dbe = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as u64;
            (sbe, dbe)
        }
        5 | 6 => {
            let sbe = u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]);
            let dbe = u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]);
            (sbe, dbe)
        }
        _ => return Err(NvStatus(0x56)), // NV_ERR_NOT_SUPPORTED
    };
    Ok(InfoRomEcc {
        header,
        sbe_total,
        dbe_total,
    })
}

/// Parses an InfoROM `RRL` row-remapper log object (`_nv037182rm` / `_nv037183rm`).
pub fn parse_inforom_rrl(raw: &[u8]) -> Result<InfoRomRrl, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"RRL" || header.size < 20 {
        return Err(NvStatus(0x25));
    }
    let flags = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let raw_max = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let max_entry_count = if raw_max.wrapping_sub(1) > 0x1ff {
        0x200
    } else {
        raw_max
    };
    let valid_entries = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    Ok(InfoRomRrl {
        header,
        flags,
        max_entry_count,
        valid_entries,
    })
}

/// Maximum number of retired pages in an InfoROM `PBL` v2.00 / v3.00 object (`_nv037253rm`).
pub const INFOROM_PBL_MAX_ENTRIES: usize = 64;

/// Retired-page entries decoded from an InfoROM `PBL` object, in the order stock
/// `_nv057676rm` serializes them into `NV2080_CTRL_FB_GET_OFFLINED_PAGES_PARAMS.offlined[]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PblEntries {
    /// `OK` once a list was read, also one without pages. Otherwise what stock's
    /// `FB_GET_OFFLINED_PAGES` returns for the reason that there is none.
    pub status: NvStatus,
    /// Number of valid entries in each array (stock's `validEntries`).
    pub count: usize,
    /// 28-bit 4 KiB page frame numbers with ECC on (reply `+0`).
    pub ecc_on: [u32; INFOROM_PBL_MAX_ENTRIES],
    /// 28-bit page frame numbers with ECC off (reply `+8`).
    pub ecc_off: [u32; INFOROM_PBL_MAX_ENTRIES],
    /// Bits `[31:29]` of the ECC-off word: the retirement source (reply `+20`).
    pub sources: [u8; INFOROM_PBL_MAX_ENTRIES],
    /// Upper dword of the ECC-off word: the RBC address (reply `+16`).
    pub rbc: [u32; INFOROM_PBL_MAX_ENTRIES],
    /// Per-page timestamp; only the v3.00 object carries the array (reply `+28`).
    pub timestamps: [u32; INFOROM_PBL_MAX_ENTRIES],
}

impl PblEntries {
    /// No list was read: 0x56, what `_nv037253rm` makes of every failed version lookup.
    pub const NOT_READ: NvStatus = NvStatus::NOT_SUPPORTED;
    pub const EMPTY: Self = Self {
        status: Self::NOT_READ,
        count: 0,
        ecc_on: [0; INFOROM_PBL_MAX_ENTRIES],
        ecc_off: [0; INFOROM_PBL_MAX_ENTRIES],
        sources: [0; INFOROM_PBL_MAX_ENTRIES],
        rbc: [0; INFOROM_PBL_MAX_ENTRIES],
        timestamps: [0; INFOROM_PBL_MAX_ENTRIES],
    };

    pub const fn new() -> Self {
        Self::EMPTY
    }
    /// Forgets the list; the arrays past `count` are never read.
    pub fn clear(&mut self) {
        self.status = Self::NOT_READ;
        self.count = 0;
    }
}

impl Default for PblEntries {
    fn default() -> Self {
        Self::new()
    }
}

/// Slots in each of the two page arrays of a `PBL` object. Checks in stock's order: the version
/// (`_nv037253rm`, 0x56), the size word, which must be the size that belongs to the version, and
/// the tag (both `_nv013828rm`, 0x25).
fn inforom_pbl_array_slots(header: &InfoRomObjectHeader, raw: &[u8]) -> Result<u8, NvStatus> {
    let (size, slots) = match (header.version, header.subversion) {
        (2, 0) => (1040, 64),
        (2, 1) => (336, 20),
        (3, 0) => (1292, 64),
        _ => return Err(NvStatus(0x56)),
    };
    match inforom_validate_object_header(b"PBL", size, raw) {
        NvStatus::OK => Ok(slots),
        refused => Err(refused),
    }
}

/// Decodes all retired-page entries from a raw InfoROM `PBL` object using the exact
/// stock 580.178.04 `_nv037253rm` / `_nv057676rm` packed layout:
/// - v2.00 (`"3s2bwb3b128q5b"`, 1040 B): 64 × `u64` ECC-on at `+11`, 64 × `u64` ECC-off at `+523`
/// - v2.01 (`"3s2bwb3b40q5b"`, 336 B): 20 × `u64` ECC-on at `+11`, 20 × `u64` ECC-off at `+171`
/// - v3.00 (`"3s2bwb3b128q64d1b"`, 1292 B): the v2.00 arrays, then 64 × `u32` timestamps at `+1035`
///
/// `out.ecc_on` / `out.ecc_off` are the 28-bit 4 KiB page frame numbers
/// (`low32 & 0x0fff_ffff`; physical VRAM byte address = `pfn << 12`), `out.sources` holds
/// bits `[31:29]` of the ECC-off low word (retirement cause: SBE/DBE), `out.rbc` the upper
/// dword of the ECC-off word and `out.timestamps` the v3.00 per-page timestamps (zero for
/// the v2.x objects, which have no timestamp array).
pub fn parse_inforom_pbl_entries(
    raw: &[u8],
    out: &mut PblEntries,
) -> Result<(InfoRomObjectHeader, usize), NvStatus> {
    parse_inforom_pbl_entries_with_checksum(raw, true, out)
}

/// Like [`parse_inforom_pbl_entries`], but allows callers that read the object from the
/// GP100/GV100 block-FS InfoROM to skip the inner object checksum byte, which that format
/// does not maintain. See [`parse_inforom_header_with_checksum`].
pub fn parse_inforom_pbl_entries_with_checksum(
    raw: &[u8],
    verify_checksum: bool,
    out: &mut PblEntries,
) -> Result<(InfoRomObjectHeader, usize), NvStatus> {
    let header = parse_inforom_header_with_checksum(raw, verify_checksum)?;
    let array_slots = usize::from(inforom_pbl_array_slots(&header, raw)?);
    // Only the v3.00 object limits the count itself; 0 and more than 64 mean 64.
    let max_valid = match (header.version, raw[10]) {
        (3, cap @ 1..=64) => usize::from(cap),
        _ => array_slots,
    };
    let ecc_on_base = 11usize;
    let ecc_off_base = ecc_on_base + array_slots * 8;
    // v3.00 appends one 32-bit timestamp per page after the two 64-bit arrays.
    let timestamp_base = if (header.version, header.subversion) == (3, 0) {
        ecc_off_base + array_slots * 8
    } else {
        usize::MAX
    };
    let count = usize::from(raw[9])
        .min(max_valid)
        .min(INFOROM_PBL_MAX_ENTRIES);
    let mut valid = 0usize;
    let mut i = 0usize;
    while i < count {
        let on_off = ecc_on_base + i * 8;
        let off_off = ecc_off_base + i * 8;
        if off_off + 8 > raw.len() {
            break;
        }
        let on_lo = crate::le::idx::u32(raw, on_off);
        let off_lo = crate::le::idx::u32(raw, off_off);
        out.ecc_on[valid] = on_lo & 0x0fff_ffff;
        out.ecc_off[valid] = off_lo & 0x0fff_ffff;
        out.sources[valid] = (off_lo >> 29) as u8;
        out.rbc[valid] = crate::le::idx::u32(raw, off_off + 4);
        out.timestamps[valid] =
            if timestamp_base != usize::MAX && timestamp_base + i * 4 + 4 <= raw.len() {
                crate::le::idx::u32(raw, timestamp_base + i * 4)
            } else {
                0
            };
        valid += 1;
        i += 1;
    }
    out.count = valid;
    out.status = NvStatus::OK;
    Ok((header, valid))
}

/// Parses an InfoROM `PBL` page-blacklist object (v2.00 `"3s2bwb3b128q5b"`,
/// v2.01 `"3s2bwb3b40q5b"`, v3.00 `"3s2bwb3b128q64d1b"`).
pub fn parse_inforom_pbl(raw: &[u8]) -> Result<InfoRomPbl, NvStatus> {
    let header = parse_inforom_header(raw)?;
    let max_entries = 2 * u16::from(inforom_pbl_array_slots(&header, raw)?);
    let page_size_log2 = raw[8];
    let retired_count = raw[9];
    let mut sample_pages = [0u64; 8];
    let avail = ((header.size as usize).saturating_sub(11)) / 8;
    let take = (retired_count as usize).min(avail).min(8);
    for (idx, dst) in sample_pages.iter_mut().enumerate().take(take) {
        let off = 11 + idx * 8;
        *dst = u64::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]);
    }
    Ok(InfoRomPbl {
        header,
        page_size_log2,
        retired_count,
        max_entries,
        sample_pages,
    })
}

/// Parses an InfoROM `PWR` power/TGP limits object.
pub fn parse_inforom_pwr(raw: &[u8]) -> Result<InfoRomPwr, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"PWR" || header.size < 20 {
        return Err(NvStatus(0x25));
    }
    Ok(InfoRomPwr {
        header,
        rated_tgp_mw: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        max_tgp_mw: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        min_tgp_mw: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
    })
}

/// Parses an InfoROM `SEN` / `EEN` / `DEN` object (`"3s2bwb26d"`, 112 bytes, `_nv037353rm`).
pub fn parse_inforom_sen(raw: &[u8]) -> Result<InfoRomSen, NvStatus> {
    parse_inforom_sen_with_checksum(raw, true)
}

/// [`parse_inforom_sen`] with the checksum check optional, as in [`parse_inforom_header_with_checksum`].
pub fn parse_inforom_sen_with_checksum(raw: &[u8], verify: bool) -> Result<InfoRomSen, NvStatus> {
    let header = parse_inforom_header_with_checksum(raw, verify)?;
    if (&header.object_type != b"SEN"
        && &header.object_type != b"EEN"
        && &header.object_type != b"DEN")
        || header.size != 112
    {
        return Err(NvStatus(0x25));
    }
    let mut words = [0u32; 26];
    let mut first_nonzero_word = 0u32;
    for (idx, dst) in words.iter_mut().enumerate() {
        let off = 8 + idx * 4;
        let w = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        *dst = w;
        if first_nonzero_word == 0 && w != 0 {
            first_nonzero_word = w;
        }
    }
    Ok(InfoRomSen {
        header,
        parity_enabled: inforom_first_nonzero_parity(&words),
        first_nonzero_word,
    })
}

/// Parses an InfoROM `GXI` GSP/InfoROM metadata object (`_nv037249rm`).
pub fn parse_inforom_gxi(raw: &[u8]) -> Result<InfoRomGxi, NvStatus> {
    let header = parse_inforom_header(raw)?;
    if &header.object_type != b"GXI" || header.size < 16 {
        return Err(NvStatus(0x25));
    }
    let activation_state = raw[8];
    Ok(InfoRomGxi {
        header,
        activation_state,
        metadata_len: header.size.saturating_sub(8),
    })
}

// ---------------------------------------------------------------------------
// Board-SKU Quirk Flags Across Maxwell–Blackwell
// ---------------------------------------------------------------------------

/// Board-SKU and architecture quirk flags across Maxwell–Blackwell (`0x11..=0x1b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardSkuQuirks {
    pub requires_pmu_devinit: bool,
    pub gsp_rm_default: bool,
    pub row_remapper_supported: bool,
    pub confidential_compute_capable: bool,
    pub headless_compute_sku: bool,
    pub power_capping_supported: bool,
    pub ecc_inforom_expected: bool,
}

impl BoardSkuQuirks {
    /// Derives board-SKU quirk flags from `(boot42_arch, boot42_impl, pci_device_id)`.
    pub const fn for_sku(boot42_arch: u32, boot42_impl: u32, pci_device_id: u16) -> Self {
        let is_pre_gsp = boot42_arch <= 0x14;
        let is_hopper_or_newer = boot42_arch >= 0x18 && boot42_arch != 0x19;
        let is_ampere_or_newer = boot42_arch >= 0x17;
        let is_gb20b = boot42_arch == 0x1b && boot42_impl == 0xb;
        let headless_compute_sku = matches!(
            pci_device_id,
            0x15f7
                | 0x15f8
                | 0x15f9
                | 0x1db1
                | 0x1db4
                | 0x1db5
                | 0x1db6
                | 0x1db8
                | 0x1e09
                | 0x1eb8
                | 0x1f0b
                | 0x1f0c
                | 0x20b0
                | 0x20b2
                | 0x20b5
                | 0x20b9
                | 0x220a
                | 0x220d
                | 0x2330
                | 0x2331
                | 0x2900
                | 0x2901
        );
        Self {
            requires_pmu_devinit: is_pre_gsp,
            gsp_rm_default: boot42_arch > 0x15 && !is_gb20b,
            row_remapper_supported: is_ampere_or_newer,
            confidential_compute_capable: is_hopper_or_newer,
            headless_compute_sku,
            power_capping_supported: boot42_arch >= 0x11,
            ecc_inforom_expected: headless_compute_sku,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::path::Path;
    use std::vec;

    #[test]
    fn pascal_chip_comes_from_boot0_and_selects_stock_clock_group() {
        for (boot0, chip, gp107_sequence) in [
            (0x1320_00a1, PascalDevinitChip::Gp102, false),
            (0x1340_00a1, PascalDevinitChip::Gp104, false),
            (0x1360_00a1, PascalDevinitChip::Gp106, false),
            (0x1370_00a1, PascalDevinitChip::Gp107, true),
            (0x1380_00a1, PascalDevinitChip::Gp108, true),
        ] {
            let decoded = PascalDevinitChip::from_boot0(Some(boot0)).unwrap();
            assert_eq!(decoded, chip);
            assert_eq!(decoded.uses_gp107_sequence(), gp107_sequence);
        }
    }

    #[test]
    fn pascal_chip_mapping_rejects_unreadable_faulting_and_unknown_boot0() {
        assert_eq!(PascalDevinitChip::from_boot0(None), None);
        assert_eq!(PascalDevinitChip::from_boot0(Some(u32::MAX)), None);
        assert_eq!(PascalDevinitChip::from_boot0(Some(0xbadf_1002)), None);
        assert_eq!(PascalDevinitChip::from_boot0(Some(0x1390_00a1)), None);
    }

    #[test]
    fn verified_pascal_devices_keep_their_architecture_cross_checks() {
        assert!(PascalDevinitChip::Gp104.matches_verified_device(0x1b81));
        assert!(PascalDevinitChip::Gp104.matches_verified_device(0x1bb3));
        assert!(PascalDevinitChip::Gp107.matches_verified_device(0x1cb3));
        assert!(!PascalDevinitChip::Gp102.matches_verified_device(0x1b81));
        assert!(!PascalDevinitChip::Gp104.matches_verified_device(0x1cb3));
    }

    #[test]
    fn unverified_cold_post_excludes_gp102_and_gtx_1080() {
        for device in [0x1b06, 0x1b38, 0x1b07] {
            assert!(!cold_post_admitted(device, PascalDevinitChip::Gp102, true));
        }
        for device in GTX_1080_DEVICES {
            assert!(!cold_post_admitted(device, PascalDevinitChip::Gp104, true));
        }
        assert!(cold_post_admitted(0x1b82, PascalDevinitChip::Gp104, true));
        assert!(!cold_post_admitted(0x1b82, PascalDevinitChip::Gp104, false));
        assert!(cold_post_admitted(0x1b81, PascalDevinitChip::Gp104, false));
    }

    #[test]
    fn p4_vram_requires_completed_post_and_valid_geometry() {
        use crate::gpu::acr_load::tests::model;

        for post in [0, u32::MAX, 0xbad0_0002] {
            let mut io = model("fail=", &std::format!("2240c={post:x}"), "", &[]);
            assert_eq!(gp104_posted_vram_bytes(&mut io), None);
            assert_eq!(io.trace.len(), 1);
        }
        for (geometry, bytes) in [
            (0, None),
            (0xbad0_0208, None),
            (u32::MAX, None),
            (0x4000_0208, Some(7680_u64 << 20)),
            (0x0000_0208, Some(8192_u64 << 20)),
        ] {
            let mut io = model(
                "fail=",
                &std::format!("2240c=2 100ce0={geometry:x}"),
                "",
                &[],
            );
            assert_eq!(gp104_posted_vram_bytes(&mut io), bytes);
            assert_eq!(
                io.trace,
                ["r:2240c:2", &std::format!("r:100ce0:{geometry:x}")]
            );
        }
    }

    #[test]
    fn gp104_devinit_preparation_matches_original() {
        use crate::gpu::acr_load::tests::model;

        for row in include_str!("../../../../tests/oracles/gp104-devinit-prepare.txt").lines() {
            let mut fields = row.split('|');
            let gpu_4de4 = fields.next().unwrap() == "1";
            let mut io = model("fail=", fields.next().unwrap(), "", &[]);
            gp104_prepare_devinit(&mut io, gpu_4de4).unwrap();
            assert_eq!(io.trace.join(" "), fields.next().unwrap(), "{row}");
        }
    }

    #[test]
    fn gp107_devinit_preparation_matches_original() {
        use crate::gpu::acr_load::tests::model;

        for row in include_str!("../../../../tests/oracles/gp107-devinit-prepare.txt").lines() {
            let mut fields = row.split('|');
            let mut io = model("fail=", fields.next().unwrap(), "", &[]);
            gp107_prepare_devinit(&mut io).unwrap();
            assert_eq!(io.trace.join(" "), fields.next().unwrap(), "{row}");
        }
    }

    #[test]
    fn gp107_devinit_preparation_never_writes_e9f8() {
        use crate::gpu::acr_load::tests::model;

        for e4 in [0u32, 1, 2, 3] {
            let mut io = model(
                "fail=",
                &std::format!("200=40002020 2240c=0 137310=1100000 205e4={e4:x}"),
                "",
                &[],
            );
            gp107_prepare_devinit(&mut io).unwrap();
            assert!(io.trace.iter().all(|t| !t.starts_with("w:e9f8:")), "{e4:x}");
            assert_eq!(
                io.trace.iter().any(|t| t.starts_with("w:1373f0:")),
                e4 & 1 == 0,
                "{e4:x}"
            );
        }
    }

    #[test]
    fn gp104_preos_matches_original() {
        use crate::gpu::acr_load::tests::model;

        for row in include_str!("../../../../tests/oracles/gp104-preos.txt").lines() {
            let mut fields = row.split('|');
            let mut io = model("fail=", fields.next().unwrap(), fields.next().unwrap(), &[]);
            let status = u32::from_str_radix(fields.next().unwrap(), 16).unwrap();
            assert_eq!(gp104_preos(&mut io), Ok(NvStatus(status)), "{row}");
            assert_eq!(io.trace.join(" "), fields.next().unwrap(), "{row}");
        }
    }

    #[test]
    fn gv100_preos_propagates_the_pmu_a00_wait_timeout() {
        use crate::gpu::acr_load::tests::model;

        let mut io = model(
            "fail= vreal=1",
            "1728=0 1724=40000000 1594=5000 1598=1000 1584=0 10a100=0",
            "",
            &[],
        );
        io.checks.push(NvStatus(0x65).0);
        assert_eq!(gv100_preos(&mut io), Ok(NvStatus(0x65)));
        assert_eq!(
            io.trace.join(" "),
            "r:1728:0 r:1724:40000000 ts:249f0:0 r:1594:5000 r:1598:1000 \
             r:1584:0 w:1584:200 ts:2710:0 r:10a100:0 tc:101:65 r:10a100:0 pd"
        );
    }

    #[test]
    fn gv100_preos_waits_for_only_bit_four_at_the_derived_register() {
        use crate::gpu::acr_load::tests::model;

        let mut io = model(
            "fail= vreal=1",
            "1728=0 1724=40000000 1594=5000 1598=1000 1584=0 10a100=20,10",
            "",
            &[],
        );
        assert_eq!(gv100_preos(&mut io), Ok(NvStatus::OK));
        assert_eq!(
            io.trace.join(" "),
            "r:1728:0 r:1724:40000000 ts:249f0:0 r:1594:5000 r:1598:1000 \
             r:1584:0 w:1584:200 ts:2710:0 r:10a100:20 tc:101:0 r:10a100:10"
        );
    }

    #[test]
    #[ignore = "requires the captured Tesla P4 board PROM"]
    fn packs_gp104_devinit_like_the_original() {
        use crate::gpu::wpr_blob::tests::sha256;

        let path = std::env::var_os("NV_RS_P4_PROM").expect("set the path to the P4 PROM");
        let rom = std::fs::read(path).unwrap();
        assert_eq!(
            sha256(&rom),
            "3b88ad0a6e69eb90898bd53f4fbca449ca1435f6ca13071a319c0392a14d3208"
        );
        let img = parse_devinit_from_rom(&rom).unwrap();
        let mut code = vec![0xa5; MAX_DEVINIT_DMA_BYTES];
        let mut data = vec![0xa5; MAX_DEVINIT_DMA_BYTES];
        let packed = pack_devinit_buffers(&rom, &img, &mut code, &mut data).unwrap();
        // Both digests include the padding written by 580.178.04 _nv000288rm.
        assert_eq!(
            (packed.code_buf_size, packed.data_buf_size),
            (0x3a00, 0x5900)
        );
        assert_eq!(
            sha256(&code[..packed.code_buf_size as usize]),
            "f74218b0e31a41b7da7570504e487ebdd77c7cd5dc9185a1115e1c7d7d79ae7a"
        );
        assert_eq!(
            sha256(&data[..packed.data_buf_size as usize]),
            "b0d09ee425ea0ef634ba41c7809911677b7332a8900cdcf07a13d7e0f0cab39c"
        );
    }

    /// A ROM without expansion headers that lists `apps` as (app, target,
    /// descriptor offset), with one descriptor at 0x200 and its code at 0x230.
    fn rom_with_pmu_table(apps: &[(u8, u8, u32)]) -> std::vec::Vec<u8> {
        let mut rom = vec![0u8; 0x600];
        rom[0x40..0x46].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[0x48..0x4b].copy_from_slice(&[12, 6, 1]);
        rom[0x4c..0x52].copy_from_slice(&[0x70, 2, 4, 0, 0x80, 0]);
        rom[0x80..0x84].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x100..0x104].copy_from_slice(&[1, 6, 6, apps.len() as u8]);
        for (index, &(app, target, offset)) in apps.iter().enumerate() {
            let at = 0x106 + index * 6;
            rom[at..at + 2].copy_from_slice(&[app, target]);
            rom[at + 2..at + 6].copy_from_slice(&offset.to_le_bytes());
        }
        // Size, uncompressed size, entry, interface, code (physical, size,
        // virtual, secure start, secure size), data (offset, physical, size).
        let (code, data) = ([0u32, 0x2f0, 0x100, 0x200, 0x1f0], [0x2f0, 0, 0xc0]);
        let words = [&[0x3b0, 0x3b0, 0x1234, 0], &code[..], &data].concat();
        for (at, word) in (0x200..).step_by(4).zip(words) {
            rom[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        rom[0x230..0x520].fill(0xc0);
        rom[0x520..0x5e0].fill(0xda);
        rom
    }

    #[test]
    fn preos_image_is_app_1_target_1_with_its_own_entry() {
        let rom = rom_with_pmu_table(&[(1, 0, 0x5f0), (4, 1, 0x5f0), (1, 1, 0x200)]);
        let preos = parse_preos_from_rom(&rom).unwrap().unwrap();
        assert_eq!((preos.ucode_rom_offset, preos.entry), (0x230, 0x1234));
        // `_nv060141rm`: both buffers zeroed to 256 bytes, code and data only.
        let (mut code, mut data) = (vec![0xa5; 0x400], vec![0xa5; 0x400]);
        let packed = pack_devinit_buffers(&rom, &preos, &mut code, &mut data).unwrap();
        assert_eq!((packed.code_buf_size, packed.data_buf_size), (0x300, 0x100));
        let split = |b: &[u8], at: usize, byte| {
            b[..at] == vec![byte; at] && b[at..] == vec![0; b.len() - at]
        };
        assert!(split(&code[..0x300], 0x2f0, 0xc0) && split(&data[..0x100], 0xc0, 0xda));
        // `_nv060122rm`: words +20 to +48 of the descriptor.
        let desc = build_preos_desc(&packed, preos.entry, 0x1_2345_6000, 0x2_3456_7000);
        let mut expected = build_pmu_bl_desc(&packed, 0x1_2345_6000, 0x2_3456_7000);
        let ranges = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0];
        assert_eq!(expected[0x2c..0x40], ranges);
        expected[0x3c..0x40].copy_from_slice(&0x1234u32.to_le_bytes());
        assert_eq!(desc, expected);
    }

    #[test]
    fn preos_lookup_tells_a_missing_image_from_a_bad_one() {
        for apps in [&[(4, 1, 0x200)][..], &[(1, 0, 0x200)], &[(1, 2, 0x200)]] {
            assert_eq!(parse_preos_from_rom(&rom_with_pmu_table(apps)), Ok(None));
        }
        let rom = rom_with_pmu_table(&[(1, 1, 0x200)]);
        assert_eq!(parse_devinit_from_rom(&rom), Err(Error::NoDevinitEntry));
        assert_eq!(parse_preos_from_rom(&rom[..0x5df]), Err(Error::Truncated));
        assert_eq!(parse_preos_from_rom(&[0; 0x40]), Err(Error::NoBitHeader));
        // Rows past the end of the ROM are skipped. Of several entries the last counts, but all must be readable.
        let mut rom = rom_with_pmu_table(&[(1, 1, 0x1d0), (1, 1, 0x200)]);
        rom.copy_within(0x200..0x230, 0x1d0);
        rom[0x103] = 255;
        let preos = parse_preos_from_rom(&rom).unwrap().unwrap();
        assert_eq!(preos.ucode_rom_offset, 0x230);
        rom[0x10a] = 1; // The first entry's offset, now 0x1_01d0.
        assert_eq!(parse_preos_from_rom(&rom), Err(Error::Truncated));
    }

    #[test]
    fn parses_real_gv100_prom_and_packs_devinit_buffers() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/physical/prom-b3.bin");
        if !path.exists() {
            return;
        }
        let rom = std::fs::read(&path).unwrap();
        let img = parse_devinit_from_rom(&rom).expect("real GV100 PROM must parse");
        assert_eq!(img.ucode_rom_offset, 0x2ad98);
        assert_eq!(img.imem_load_size, 0x54a0);
        assert_eq!(img.imem_sec_base, 0x200);
        assert_eq!(img.imem_sec_size, 0x52a0);
        assert_eq!(img.dmem_load_size, 0x5f0);
        assert_eq!(img.tables_dmem_off, 0x5f0);
        assert_eq!(img.tables_size, 0x810);
        assert_eq!(img.scripts_dmem_off, 0xe00);
        assert_eq!(img.scripts_size, 0x46b4);
        assert_eq!(img.boot_status_dmem_off, Some(0x3a8));

        let mut code = vec![0u8; 0x8000];
        let mut data = vec![0u8; 0x8000];
        let packed = pack_devinit_buffers(&rom, &img, &mut code, &mut data).unwrap();
        assert_eq!(packed.code_buf_size, 0x5500);
        assert_eq!(packed.data_buf_size, 0x5500);
        assert_eq!(packed.non_sec_code_off, 0);
        assert_eq!(packed.non_sec_code_size, 0x200);
        assert_eq!(packed.sec_code_off, 0x200);
        assert_eq!(packed.sec_code_size, 0x5300);

        let desc = build_pmu_bl_desc(&packed, 0x1_2345_6000, 0x2_3456_7000);
        assert_eq!(u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()), 4);
        assert_eq!(
            u64::from_le_bytes(desc[0x24..0x2c].try_into().unwrap()),
            0x1_2345_6000
        );
        assert_eq!(u32::from_le_bytes(desc[0x2c..0x30].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()),
            0x200
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x34..0x38].try_into().unwrap()),
            0x200
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x38..0x3c].try_into().unwrap()),
            0x5300
        );
        assert_eq!(
            u64::from_le_bytes(desc[0x40..0x48].try_into().unwrap()),
            0x2_3456_7000
        );
        assert_eq!(
            u32::from_le_bytes(desc[0x48..0x4c].try_into().unwrap()),
            0x5500
        );
    }

    fn finalize_inforom(buf: &mut [u8], tag: &[u8; 3], ver: u8, subver: u8) {
        let sz = buf.len() as u16;
        buf[0..3].copy_from_slice(tag);
        buf[3] = ver;
        buf[4] = subver;
        buf[5..7].copy_from_slice(&sz.to_le_bytes());
        buf[7] = 0;
        buf[7] = inforom_calculate_checksum(buf);
    }

    #[test]
    fn inforom_format_size_unpack_checksum_and_all_objects_parse() {
        // Exact _nv036917rm sizes
        assert_eq!(inforom_packed_object_size(b"3s2bwb"), 8);
        assert_eq!(inforom_packed_object_size(b"3s2bwb16b4w32b"), 64);
        assert_eq!(inforom_packed_object_size(b"3s2bwbd116b"), 128);
        assert_eq!(inforom_packed_object_size(b"3s2bwbd111b3d89b"), 224);
        assert_eq!(inforom_packed_object_size(b"3s2bwb504b"), 512);
        assert_eq!(inforom_packed_object_size(b"3s2bwb26d"), 112);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b128q5b"), 1040);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b40q5b"), 336);
        assert_eq!(inforom_packed_object_size(b"3s2bwb3b128q64d1b"), 1292);
        assert_eq!(inforom_packed_object_size(b"3n"), 0); // odd nibbles rejected

        // RFR 128B block validation (_nv013819rm)
        let mut rfr_hdr = [0u8; 16];
        let mut rfr_pay = [0x11u8; 0x70];
        rfr_hdr[0] = 0x01; // bit 3 clear -> checksum enforced
        rfr_hdr[1..4].copy_from_slice(b"OBD");
        let mut sum = 0u8;
        for (i, &b) in rfr_hdr.iter().enumerate() {
            if i != 8 {
                sum = sum.wrapping_add(b);
            }
        }
        for &b in &rfr_pay {
            sum = sum.wrapping_add(b);
        }
        rfr_hdr[8] = 0u8.wrapping_sub(sum);
        assert_eq!(inforom_validate_rfr_block(&rfr_hdr, &rfr_pay), NvStatus::OK);
        rfr_pay[0] ^= 1;
        assert_eq!(
            inforom_validate_rfr_block(&rfr_hdr, &rfr_pay),
            NvStatus(0x25)
        );
        rfr_hdr[0] |= 1 << 3; // skip bit
        assert_eq!(inforom_validate_rfr_block(&rfr_hdr, &rfr_pay), NvStatus::OK);

        // ROM directory (_nv013760rm)
        let mut rom_dir = [0u8; 0x40];
        rom_dir[0x0e..0x13].copy_from_slice(&[b'O', b'B', b'D', 0x00, 0x01]);
        rom_dir[0x13..0x18].copy_from_slice(&[0xff, 0xff, 0xff, 0x00, 0x00]);
        rom_dir[0x18..0x1d].copy_from_slice(&[b'I', b'M', b'G', 0x40, 0x02]);
        finalize_inforom(&mut rom_dir, b"ROM", 1, 0);
        let dir = parse_inforom_directory(&rom_dir).unwrap();
        assert_eq!(dir.count, 2);
        assert_eq!(&dir.entries[0].object_type, b"OBD");
        assert_eq!(dir.entries[0].offset, 0x0100);
        assert_eq!(&dir.entries[1].object_type, b"IMG");
        assert_eq!(dir.entries[1].offset, 0x0240);

        // IMG
        let mut img = [0u8; 64];
        img[8..24].copy_from_slice(b"G500.0200.00.02\0");
        finalize_inforom(&mut img, b"IMG", 1, 0);
        let parsed_img = parse_inforom_img(&img).unwrap();
        assert_eq!(&parsed_img.version_str[..15], b"G500.0200.00.02");

        // OBD
        let mut obd = [0u8; 128];
        obd[8..12].copy_from_slice(&0x5a00_1234u32.to_le_bytes());
        obd[12..22].copy_from_slice(b"Tesla V100");
        obd[36..44].copy_from_slice(b"03245180");
        obd[52..62].copy_from_slice(b"692-2G500-");
        finalize_inforom(&mut obd, b"OBD", 1, 0);
        let parsed_obd = parse_inforom_obd(&obd).unwrap();
        assert_eq!(parsed_obd.build_date, 0x5a00_1234);
        assert_eq!(&parsed_obd.marketing_name[..10], b"Tesla V100");

        // OEM
        let mut oem = [0u8; 512];
        oem[8..14].copy_from_slice(b"NVIDIA");
        finalize_inforom(&mut oem, b"OEM", 1, 0);
        assert_eq!(
            &parse_inforom_oem(&oem).unwrap().oem_info_prefix[..6],
            b"NVIDIA"
        );

        // ECC v5
        let mut ecc = [0u8; 32];
        ecc[8..16].copy_from_slice(&42u64.to_le_bytes());
        ecc[16..24].copy_from_slice(&3u64.to_le_bytes());
        finalize_inforom(&mut ecc, b"ECC", 5, 0);
        let parsed_ecc = parse_inforom_ecc(&ecc).unwrap();
        assert_eq!((parsed_ecc.sbe_total, parsed_ecc.dbe_total), (42, 3));

        // RRL clamping (_nv037182rm)
        let mut rrl = [0u8; 32];
        rrl[12..16].copy_from_slice(&0u32.to_le_bytes()); // 0 -> clamped to 0x200
        rrl[16..20].copy_from_slice(&7u32.to_le_bytes());
        finalize_inforom(&mut rrl, b"RRL", 1, 0);
        let parsed_rrl = parse_inforom_rrl(&rrl).unwrap();
        assert_eq!(parsed_rrl.max_entry_count, 0x200);
        assert_eq!(parsed_rrl.valid_entries, 7);

        // PBL v2.01
        let mut pbl = [0u8; 336];
        pbl[8] = 12;
        pbl[9] = 1;
        pbl[11..19].copy_from_slice(&0x1234_5000u64.to_le_bytes());
        finalize_inforom(&mut pbl, b"PBL", 2, 1);
        let parsed_pbl = parse_inforom_pbl(&pbl).unwrap();
        assert_eq!(parsed_pbl.max_entries, 40);
        assert_eq!(parsed_pbl.sample_pages[0], 0x1234_5000);

        // PWR
        let mut pwr = [0u8; 24];
        pwr[8..12].copy_from_slice(&300_000u32.to_le_bytes());
        pwr[12..16].copy_from_slice(&350_000u32.to_le_bytes());
        pwr[16..20].copy_from_slice(&150_000u32.to_le_bytes());
        finalize_inforom(&mut pwr, b"PWR", 1, 0);
        let parsed_pwr = parse_inforom_pwr(&pwr).unwrap();
        assert_eq!(parsed_pwr.rated_tgp_mw, 300_000);

        // SEN (_nv037098rm popcount parity)
        let mut sen = [0u8; 112];
        sen[12..16].copy_from_slice(&0b1011u32.to_le_bytes()); // popcount=3 -> odd -> true
        finalize_inforom(&mut sen, b"SEN", 1, 0);
        let parsed_sen = parse_inforom_sen(&sen).unwrap();
        assert!(parsed_sen.parity_enabled);
        assert_eq!(parsed_sen.first_nonzero_word, 0b1011);

        // GXI
        let mut gxi = [0u8; 24];
        gxi[8] = 1;
        finalize_inforom(&mut gxi, b"GXI", 1, 0);
        assert_eq!(parse_inforom_gxi(&gxi).unwrap().activation_state, 1);

        // Board SKU quirks
        let v100 = BoardSkuQuirks::for_sku(0x14, 0x0, 0x1db5);
        assert!(v100.requires_pmu_devinit && !v100.gsp_rm_default && v100.headless_compute_sku);
        let h100 = BoardSkuQuirks::for_sku(0x18, 0x0, 0x2330);
        assert!(
            h100.gsp_rm_default && h100.confidential_compute_capable && h100.row_remapper_supported
        );
    }

    /// Stock takes a list only at the exact size of its version and with the right tag. The version
    /// is checked first. Byte 10 limits the count, here two, in version 3.0 only.
    #[test]
    fn pbl_size_must_be_the_size_of_its_version() {
        let parse = |tag: &[u8; 3], version: u8, sub: u8, size: usize| {
            let mut pbl = [0u8; 1536];
            pbl[9..11].copy_from_slice(&[2, 1]);
            finalize_inforom(&mut pbl[..size], tag, version, sub);
            let mut entries = PblEntries::new();
            let list = parse_inforom_pbl_entries(&pbl, &mut entries).map(|(_, count)| count);
            assert_eq!(entries.count, list.unwrap_or(0));
            assert_eq!(parse_inforom_pbl(&pbl).map(|_| ()), list.map(|_| ()));
            list
        };
        for (version, sub, size, count) in [(2, 0, 1040, 2), (2, 1, 336, 2), (3, 0, 1292, 1)] {
            assert_eq!(parse(b"PBL", version, sub, size), Ok(count));
            for (tag, wrong) in [
                (b"PBL", 8),
                (b"PBL", size - 1),
                (b"PBL", size + 1),
                (b"RRL", size),
            ] {
                assert_eq!(parse(tag, version, sub, wrong), Err(NvStatus(0x25)));
                assert_eq!(parse(tag, version, 7, wrong), Err(NvStatus(0x56)));
            }
        }
    }

    #[test]
    fn pbl_v2_entries_carry_rbc_but_no_timestamp() {
        // A v2.00 PBL has no timestamp array (that is v3.00 only), but its ECC-off words
        // still carry the upper dword that stock `_nv057676rm` reports as `rbcAddress`.
        let mut pbl = [0u8; 1040];
        pbl[8] = 12; // 4 KiB pages
        pbl[9] = 1;
        pbl[11..15].copy_from_slice(&0x0012_3456u32.to_le_bytes());
        pbl[523..527].copy_from_slice(&((5u32 << 29) | 0x0011_0001).to_le_bytes());
        pbl[527..531].copy_from_slice(&0xfeed_faceu32.to_le_bytes());
        finalize_inforom(&mut pbl, b"PBL", 2, 0);
        let mut entries = PblEntries::new();
        let (_, count) = parse_inforom_pbl_entries(&pbl, &mut entries).unwrap();
        assert_eq!(count, 1);
        assert_eq!(entries.ecc_on[0], 0x0012_3456);
        assert_eq!(entries.ecc_off[0], 0x0011_0001);
        assert_eq!(entries.sources[0], 5);
        assert_eq!(entries.rbc[0], 0xfeed_face);
        assert_eq!(entries.timestamps[0], 0);
    }

    #[test]
    fn pack_devinit_buffers_rejects_truncated_rom_slices_without_panicking() {
        let img = DevinitImage {
            ucode_rom_offset: 0x100,
            entry: 0,
            imem_phys_base: 0,
            imem_load_size: 0x200,
            imem_virt_base: 0,
            imem_sec_base: 0,
            imem_sec_size: 0,
            dmem_offset: 0x200,
            dmem_phys_base: 0,
            dmem_load_size: 0x100,
            boot_status_dmem_off: None,
            tables_dmem_off: 0x100,
            tables_rom_off: 0x400,
            tables_size: 0x40,
            scripts_dmem_off: 0x140,
            scripts_rom_off: 0x440,
            scripts_size: 0x40,
        };
        let short_rom = [0u8; 0x180]; // too short for imem_load_size
        let mut code_buf = [0u8; 0x400];
        let mut data_buf = [0u8; 0x400];
        assert_eq!(
            pack_devinit_buffers(&short_rom, &img, &mut code_buf, &mut data_buf),
            Err(Error::Truncated)
        );

        let mut bad_dst = img;
        bad_dst.imem_phys_base = u32::MAX;
        let full_rom = [0u8; 0x800];
        assert_eq!(
            pack_devinit_buffers(&full_rom, &bad_dst, &mut code_buf, &mut data_buf),
            Err(Error::BufferTooSmall)
        );

        // BAR0 and ACPI share the exact same upload-prefix bounds: a layout whose DMEM
        // extends past `data_sz` (`dmem_phys_base=0x100`, `data_sz=0x100`) must be rejected
        // by `pack_devinit_buffers` as well as `devinit_packable`, even with large buffers.
        let mut past_upload = img;
        past_upload.dmem_phys_base = 0x100;
        past_upload.dmem_load_size = 0x80;
        past_upload.tables_dmem_off = 0x200;
        past_upload.scripts_dmem_off = 0x240;
        let mut big_code = vec![0u8; MAX_DEVINIT_DMA_BYTES];
        let mut big_data = vec![0u8; MAX_DEVINIT_DMA_BYTES];
        assert!(!devinit_packable(&full_rom, &past_upload));
        assert_eq!(
            pack_devinit_buffers(&full_rom, &past_upload, &mut big_code, &mut big_data),
            Err(Error::BufferTooSmall)
        );

        // Complete secure-code range validation: reject secure segments that start beyond
        // loaded IMEM (`imem_load_size=0x80`, `imem_sec_base=0x100`, `imem_sec_size=0x40`),
        // overlap the non-secure prefix (`imem_load_size=0x200`, `imem_sec_base=0x0` or
        // `0x80`, `imem_sec_size=0x100`), exceed `imem_load_size`, or whose 256B-aligned
        // `sec_code_size` overruns `code_sz`.
        for (load, sec_base, sec_size) in [
            (0x80u32, 0x100u32, 0x40u32),
            (0x80, 0x60, 0x40),
            (0x180, 0x101, 0x7f),
            (0x80, 0x00, 0x100),
            (0x200, 0x00, 0x100),
            (0x200, 0x80, 0x100),
        ] {
            let mut bad_sec = img;
            bad_sec.imem_load_size = load;
            bad_sec.imem_sec_base = sec_base;
            bad_sec.imem_sec_size = sec_size;
            assert!(
                !devinit_packable(&full_rom, &bad_sec),
                "load={load:#x} sec_base={sec_base:#x} sec_size={sec_size:#x}"
            );
            assert_eq!(
                pack_devinit_buffers(&full_rom, &bad_sec, &mut big_code, &mut big_data),
                Err(Error::BadUcodeDesc),
                "load={load:#x} sec_base={sec_base:#x} sec_size={sec_size:#x}"
            );
        }

        // Overlapping DMEM / tables / scripts destination ranges must be rejected by both
        // `devinit_packable` and `pack_devinit_buffers` so packing never overwrites DMEM.
        for (dmem_off, dmem_len, tbl_off, tbl_len, scr_off, scr_len) in [
            (0x00u32, 0x80u32, 0x00u32, 0x40u32, 0x00u32, 0x40u32),
            (0x00, 0x80, 0x40, 0x40, 0x80, 0x40),
            (0x00, 0x80, 0x80, 0x40, 0x40, 0x40),
            (0x00, 0x80, 0x80, 0x40, 0xa0, 0x40),
        ] {
            let mut overlap = img;
            overlap.dmem_phys_base = dmem_off;
            overlap.dmem_load_size = dmem_len;
            overlap.tables_dmem_off = tbl_off;
            overlap.tables_size = tbl_len;
            overlap.scripts_dmem_off = scr_off;
            overlap.scripts_size = scr_len;
            assert!(
                !devinit_packable(&full_rom, &overlap),
                "dmem={dmem_off:#x}+{dmem_len:#x} tbl={tbl_off:#x}+{tbl_len:#x} scr={scr_off:#x}+{scr_len:#x}"
            );
            assert_eq!(
                pack_devinit_buffers(&full_rom, &overlap, &mut big_code, &mut big_data),
                Err(Error::BadUcodeDesc),
                "dmem={dmem_off:#x}+{dmem_len:#x} tbl={tbl_off:#x}+{tbl_len:#x} scr={scr_off:#x}+{scr_len:#x}"
            );
        }

        // Valid contiguous secure-code layout (like GV100: non-sec 0..0x100, sec 0x100..0x180,
        // aligned sec_code_size=0x100 fitting inside code_sz=0x200) succeeds cleanly.
        let mut ok_sec = img;
        ok_sec.imem_load_size = 0x180;
        ok_sec.imem_sec_base = 0x100;
        ok_sec.imem_sec_size = 0x80;
        assert!(devinit_packable(&full_rom, &ok_sec));
        let packed_ok =
            pack_devinit_buffers(&full_rom, &ok_sec, &mut big_code, &mut big_data).unwrap();
        assert_eq!(
            (
                packed_ok.code_buf_size,
                packed_ok.non_sec_code_size,
                packed_ok.sec_code_off,
                packed_ok.sec_code_size,
            ),
            (0x200, 0x100, 0x100, 0x100)
        );

        // Descriptors without secure code (`imem_sec_size == 0`) must remain packable even
        // when `imem_virt_base > imem_phys_base + imem_sec_base` (no secure segment to upload).
        let mut no_sec = img;
        no_sec.imem_phys_base = 0;
        no_sec.imem_virt_base = 0x100;
        no_sec.imem_sec_base = 0;
        no_sec.imem_sec_size = 0;
        assert!(devinit_packable(&full_rom, &no_sec));
        let packed_no_sec =
            pack_devinit_buffers(&full_rom, &no_sec, &mut big_code, &mut big_data).unwrap();
        assert_eq!(
            (
                packed_no_sec.code_buf_size,
                packed_no_sec.non_sec_code_size,
                packed_no_sec.sec_code_off,
                packed_no_sec.sec_code_size,
            ),
            (0x200, 0x200, 0, 0)
        );

        // Empty DMA upload (either `code_sz == 0` or `data_sz == 0`) must be rejected because
        // `dma_adapter` refuses zero-byte DMA allocations with `-EINVAL`.
        let mut zero_code = img;
        zero_code.imem_load_size = 0;
        zero_code.imem_sec_size = 0;
        assert!(!devinit_packable(&full_rom, &zero_code));
        assert_eq!(
            pack_devinit_buffers(&full_rom, &zero_code, &mut big_code, &mut big_data),
            Err(Error::BadUcodeDesc)
        );
        let mut zero_data = img;
        zero_data.dmem_load_size = 0;
        zero_data.tables_size = 0;
        zero_data.scripts_size = 0;
        assert!(!devinit_packable(&full_rom, &zero_data));
        assert_eq!(
            pack_devinit_buffers(&full_rom, &zero_data, &mut big_code, &mut big_data),
            Err(Error::BadUcodeDesc)
        );

        // Empty `tables` / `scripts` regions (`size == 0`) past `data_sz` write no bytes and
        // remain accepted as long as their offset fits inside `data_cap` (no slice panic).
        let mut empty_tbl_past = img;
        empty_tbl_past.tables_size = 0;
        empty_tbl_past.tables_dmem_off = 0x300;
        assert!(devinit_packable(&full_rom, &empty_tbl_past));
        assert!(
            pack_devinit_buffers(&full_rom, &empty_tbl_past, &mut big_code, &mut big_data).is_ok()
        );
        // Still rejected when the empty offset exceeds `data_cap`.
        let mut empty_tbl_oob = empty_tbl_past;
        empty_tbl_oob.tables_dmem_off = (MAX_DEVINIT_DMA_BYTES + 0x100) as u32;
        assert!(!devinit_packable(&full_rom, &empty_tbl_oob));
        assert_eq!(
            pack_devinit_buffers(&full_rom, &empty_tbl_oob, &mut big_code, &mut big_data),
            Err(Error::BufferTooSmall)
        );
    }

    #[test]
    fn decode_devinit_posted_word_rejects_pri_and_bus_errors() {
        assert_eq!(decode_devinit_posted_word(0x0000_0000), Some(false));
        assert_eq!(
            decode_devinit_posted_word(DEVINIT_COMPLETED_BIT),
            Some(true)
        );
        assert_eq!(decode_devinit_posted_word(u32::MAX), None);
        assert_eq!(decode_devinit_posted_word(0xbadf_3002), None);
        assert_eq!(decode_devinit_posted_word(0xbad0_0002), None);
    }

    #[test]
    fn devinit_post_check_requires_the_completed_bit() {
        use crate::gpu::acr_load::tests::model;

        for (word, posted) in [
            (0, false),
            (DEVINIT_COMPLETED_BIT, true),
            (0xbadf_3002, false),
        ] {
            let mut io = model("fail=", &std::format!("2240c={word:x}"), "", &[]);
            assert_eq!(is_gpu_posted(&mut io), Ok(posted));
            assert_eq!(io.trace, [std::format!("r:2240c:{word:x}")]);
        }
    }
}
