//! NVML / `nvidia-smi -q` RM control handlers derived from REA of 580.178.04
//! (`nv-kernel.o_binary`) and verified against canonical stock Tesla V100-SXM2-32GB
//! captures.
//!
//! All handlers are `#[inline(never)]` to keep the main `gpu.rs` dispatch frame well
//! below the 1,024-byte kernel stack limit.
use crate::rmapi::ctrl_common::zero_slice;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

#[inline(always)]
fn get(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

use crate::le::idx::put_u32 as put;

#[inline(never)]
fn apply_words(buf: &mut [u8], words: &[(usize, u32)]) {
    for &(off, val) in words {
        if off + 4 <= buf.len() {
            put(buf, off, val);
        }
    }
}

/// BAR0 window of the GPU's PROM (`NV_PROM_DATA`, 1 MiB).
const PROM_BASE: u64 = 0x30_0000;
pub(crate) const PROM_BYTES: u32 = 0x10_0000;

/// 4 KiB-paged PROM reader over `PROM_BASE..PROM_BASE + PROM_BYTES`.
///
/// Caches the most recently fetched 4 KiB page in `page` and records the most
/// recently failed page offset in `failed_page` so scanning `prom_bit_header`
/// does not retry a failing page fetch on every candidate byte.
pub struct CachedPromPage<'a> {
    page: &'a mut [u8],
    cached_page: u32,
    failed_page: u32,
    read_failed: bool,
}

impl<'a> CachedPromPage<'a> {
    /// Creates a new paged reader backed by a 4 KiB scratch buffer.
    pub fn new(page: &'a mut [u8]) -> Self {
        Self {
            page,
            cached_page: u32::MAX,
            failed_page: u32::MAX,
            read_failed: false,
        }
    }

    /// Returns whether any `read32` call since the last `take_read_failure` failed
    /// to fetch its 4 KiB page, and clears the sticky flag for the next parse.
    pub fn take_read_failure(&mut self) -> bool {
        core::mem::replace(&mut self.read_failed, false)
    }

    /// Clears both the sticky `read_failed` flag and any negative `failed_page` memo so an
    /// independent subsequent parse can refetch a previously failing 4 KiB ACPI `_ROM` page.
    pub fn clear_failed_page(&mut self) {
        self.failed_page = u32::MAX;
        self.read_failed = false;
    }

    /// [`Self::read32`] that returns `None` when the page fetch failed, and clears the sticky flag.
    pub fn try_read32(
        &mut self,
        addr: u64,
        fetch_page: impl FnMut(u32, &mut [u8]) -> bool,
    ) -> Option<u32> {
        let value = self.read32(addr, fetch_page);
        (!self.take_read_failure()).then_some(value)
    }

    /// Reads a little-endian 32-bit word at `addr`, returning `None` when `fetch_page` failed.
    pub fn read32_checked(
        &mut self,
        addr: u64,
        fetch_page: impl FnMut(u32, &mut [u8]) -> bool,
    ) -> Option<u32> {
        let prev = self.read_failed;
        self.read_failed = false;
        let v = self.read32(addr, fetch_page);
        let failed = self.read_failed;
        self.read_failed |= prev;
        if failed {
            None
        } else {
            Some(v)
        }
    }

    /// Reads a little-endian 32-bit word at `addr` using `fetch_page(page_offset, buf)`.
    pub fn read32(&mut self, addr: u64, mut fetch_page: impl FnMut(u32, &mut [u8]) -> bool) -> u32 {
        let Some(off) = addr.checked_sub(PROM_BASE) else {
            return 0;
        };
        if off >= u64::from(PROM_BYTES) || self.page.len() < 4096 {
            return 0;
        }
        let off = off as u32;
        let pg = off & !0xfff;
        if pg == self.failed_page {
            self.read_failed = true;
            return 0;
        }
        if pg != self.cached_page {
            // Invalidate before calling `fetch_page` so a failing callback that
            // overwrote `self.page` cannot leave an older `cached_page` valid.
            self.cached_page = u32::MAX;
            if !fetch_page(pg, &mut self.page[..4096]) {
                self.failed_page = pg;
                self.read_failed = true;
                return 0;
            }
            self.cached_page = pg;
        }
        let idx = (off & 0xfff) as usize;
        let s = &self.page[..4096];
        if idx + 4 <= s.len() {
            u32::from_le_bytes([s[idx], s[idx + 1], s[idx + 2], s[idx + 3]])
        } else {
            0
        }
    }
}

/// Reads PROM byte `off` through 32-bit BAR0 reads.
#[inline(always)]
fn prom_u8(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u8 {
    let w = rd32(PROM_BASE + u64::from(off & !3));
    ((w >> ((off & 3) * 8)) & 0xff) as u8
}

#[inline(always)]
fn prom_byte_opt(rd32: &mut impl FnMut(u64) -> u32, off: usize) -> Option<u8> {
    (off < PROM_BYTES as usize).then(|| prom_u8(rd32, off as u32))
}

use crate::gpu::rom_bit::{read_bit_token_pointer_with, BitDirHeader, BitTokenId};

/// Scans the first 4 KiB for a BIT header with 1–64 tokens. Unchecked readers stop
/// at the first signature. Checked readers require a bounded directory and valid checksum.
fn prom_bit_scan(rd32: &mut impl FnMut(u64) -> u32, verify: bool) -> Option<BitDirHeader> {
    let len = PROM_BYTES as usize;
    let mut read = |at| prom_byte_opt(rd32, at);
    for off in 0..=0x1000 - 12 {
        let Some(header) = BitDirHeader::read_with(&mut read, off, len) else {
            continue;
        };
        let count_ok = (1..=64).contains(&header.token_count);
        if verify {
            // Reject unsupported counts before checksum reads can fetch another page.
            if !count_ok || header.validate(&mut read, len).is_none() {
                continue;
            }
        } else if !count_ok || !header.has_valid_sizes() {
            return None;
        }
        return Some(header);
    }
    None
}

/// Finds the BIT header when its sizes are usable; the first signature is authoritative.
fn prom_bit_header(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    prom_bit_scan(rd32, false).map(prom_bit_offsets)
}

fn prom_bit_offsets(header: BitDirHeader) -> (u32, u32, u32, u32) {
    (
        header.offset as u32,
        header.header_size as u32,
        header.token_size as u32,
        header.token_count as u32,
    )
}

/// Data pointer of the BIT token entry at `p` (16-bit, or 32-bit for 8-byte entries).
fn prom_bit_token_pointer(rd32: &mut impl FnMut(u64) -> u32, p: u32, tok_sz: u32) -> u32 {
    read_bit_token_pointer_with(
        &mut |at| prom_byte_opt(rd32, at),
        p as usize,
        tok_sz as usize,
    )
    .unwrap_or(0)
}

/// Reads `(bios_version, oem_version)` from the GPU's PROM BIT `'B'` (`BIOSDATA`) token
/// at BAR0 `0x30_0000` without allocating a ROM buffer on the stack.
#[inline(never)]
pub fn read_prom_bios_version(mut rd32: impl FnMut(u64) -> u32) -> Option<(u32, u8)> {
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        if prom_u8(&mut rd32, p) == 0x42 {
            let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
            if dptr < 0x10000 {
                let bver = u32::from_le_bytes([
                    prom_u8(&mut rd32, dptr),
                    prom_u8(&mut rd32, dptr + 1),
                    prom_u8(&mut rd32, dptr + 2),
                    prom_u8(&mut rd32, dptr + 3),
                ]);
                let oem = prom_u8(&mut rd32, dptr + 4);
                if bver != 0 && bver != 0xffff_ffff {
                    return Some((bver, oem));
                }
            }
        }
        i += 1;
    }
    None
}

/// The VBIOS ECC gate of 580.178.04, read from the PROM BIT `'i'` (`0x69`) tokens: bit 0 of
/// data byte `0x43`, as `Some(bit)`, or `None` where stock leaves the gate unset.
///
/// `_nv037435rm` visits every BIT token (loop counter against the header's token count,
/// continue at `0x261250`) and handles each `'i'` token the same way [D]:
/// - data version above 2: logged and skipped (`0x261a8c` -> `0x262c28`);
/// - data version 2 with a size above `0x43`: `cmp ecx,0x43; jbe` at `0x26321f` falls
///   through, OBJVBIOS+0x2c2 = 1 and OBJVBIOS+0x53c = unpacked slot 43 (`[r11+0xac]`), which
///   is data byte `0x43` under every format with 20 or more trailing bytes;
/// - data version 2 with a size of `0x43` or less, and versions 0/1: OBJVBIOS+0x53c = 0
///   (`0x262e94`), OBJVBIOS+0x2c2 untouched.
///
/// +0x2c2 is written nowhere else in `_nv037435rm`, so it stays set once any `'i'` token set it,
/// while +0x53c follows the last `'i'` token handled. With +0x2c2 set and bit 0 of +0x53c
/// clear, on silicon (GPU+0x90e and GPU+0x4de2 clear), stock:
/// - returns `NV_ERR_NOT_SUPPORTED` from `0x2080012f` (`_nv031075rm+0x8b6`) [D];
/// - does not enable FB/L2 ECC in MemorySystem ECC init (`_nv044618rm`) [D];
/// - does not load the InfoROM `EEN` object, id 0xf (`_nv037353rm`) [D].
///
/// A token whose data does not fit the PROM window is skipped, standing in for a failed
/// unpack (`_nv060179rm` non-zero -> `0x261ba1` -> next token).
///
/// This repeats the BIT walk of `gpu::rom_bit` on purpose: that module parses a ROM image
/// copied into a buffer, while this one reads the PROM through 32-bit BAR0 reads with no
/// stack buffer (kernel frames are capped at 1 KiB), like `read_prom_bios_version`.
#[inline(never)]
pub fn read_prom_vbios_ecc_capable(rd32: impl FnMut(u64) -> u32) -> Option<bool> {
    read_prom_vbios_ecc_gate(rd32, &mut 0, &mut 0)
}

/// [`read_prom_vbios_ecc_capable`], with the gate byte's word in `word` and the token data's PROM offset in `data`.
fn read_prom_vbios_ecc_gate(
    mut rd32: impl FnMut(u64) -> u32,
    word: &mut u32,
    data: &mut u32,
) -> Option<bool> {
    const TOKEN_INFO: u8 = 0x69;
    const ECC_FLAGS_BYTE: u32 = 0x43;
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut gate_set = false;
    let mut gate_bit = false;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_INFO {
            continue;
        }
        let version = prom_u8(&mut rd32, p + 1);
        if version > 2 {
            continue;
        }
        let size = u32::from(u16::from_le_bytes([
            prom_u8(&mut rd32, p + 2),
            prom_u8(&mut rd32, p + 3),
        ]));
        let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
        if dptr >= PROM_BYTES || size > PROM_BYTES - dptr {
            continue;
        }
        if version == 2 && size > ECC_FLAGS_BYTE {
            gate_set = true;
            *data = dptr;
            let at = dptr + ECC_FLAGS_BYTE;
            *word = rd32(PROM_BASE + u64::from(at & !3));
            gate_bit = prom_u8(&mut |_| *word, at) & 1 != 0;
        } else {
            gate_bit = false;
        }
    }
    if gate_set {
        Some(gate_bit)
    } else {
        None
    }
}

/// GV100: `Some(true)` with ECC on for all six units, `Some(false)` with ECC off for all of them and the VBIOS gate
/// open, `None` for anything else, also after a failed read (`rd32` gives `None`) or a PRI error word. With
/// `report_disabled` (`disable_ecc=1`) this function reads nothing and the answer is `None`.
///
/// Stock 580.178.04 takes the ECC state of the `0x2080012f` units from FECS register `0x409660` [D]: bit 16 for unit 0
/// (FBPA) and bit 15 for unit 1 (L2) in `_nv031834rm`. Units 3 to 6 are on with bit 12, 13, 14 or 17 (`_nv033918rm`,
/// `_nv033911rm`, `_nv033914rm`, `_nv033905rm`) or with an override byte, which `_nv044618rm` sets for all four once
/// bit 15 or 16 passes its checks. With ECC on the two registers read `0x3f100` and `0x111` [O]. With ECC off
/// `_nv037353rm` loads the `EEN` object, which the reply needs, only when the VBIOS sets the gate and its bit [D], so
/// no gate is not enough there.
#[inline(never)]
pub fn read_gv100_ecc_units(
    report_disabled: bool,
    mut rd32: impl FnMut(u64) -> Option<u32>,
) -> Option<bool> {
    const FECS_ECC_READOUT: u64 = 0x40_9660;
    const FBPA_ECC_CONTROL: u64 = 0x9a_050c;
    const UNITS: u32 = 0x3_f000;
    if report_disabled {
        return None;
    }
    let known = |word: &u32| !crate::gpu::bar0_poll::is_pri_fault_word(*word);
    let readout = rd32(FECS_ECC_READOUT).filter(known)?;
    let (mut status, mut gate_word) = (PromReadStatus::default(), 0);
    let gate = read_prom_vbios_ecc_gate(status.reader(&mut rd32), &mut gate_word, &mut 0);
    let gate = status.finish(Some(gate))?;
    match readout & UNITS {
        // Flash may hold all ones (`prom_read32_checked`) or the pattern of a PRI error, but a lost GPU or a failed read
        // returns them too, and here they could open the gate. Unknown is safe: bit 0 of `0x9a050c` then decides.
        _ if !known(&gate_word) => None,
        UNITS => {
            let control = rd32(FBPA_ECC_CONTROL).filter(known)?;
            // Otherwise `_nv044618rm` leaves FBPA and L2 off (bit 4: `_nv044317rm`) [D].
            (control & 0x10 != 0 && gate != Some(false)).then_some(true)
        }
        0 => (gate == Some(true)).then_some(false),
        _ => None,
    }
}

/// What `0x20800133` answers: the configured ECC mode (pending in NVML) and the default mode, or the status. The
/// default is `None` when its byte could not be read: `0x20800133` then refuses, and `0x20800157` does not ask for it.
pub type EccModes = Result<(bool, Option<bool>), NvStatus>;

/// Reads the [`EccModes`] from flash. Stock `_nv057868rm` takes the first word from `EEN` (`_nv037256rm`), the second
/// from bit 3 of OBJVBIOS+0x534, which `_nv037435rm` fills at `0x26347b` from slot 20 of the BIT `'i'` token: data byte
/// `0x25` in every format that has it. Without a valid `EEN` the answer is NOT_SUPPORTED, and `_nv037353rm` loads `EEN`
/// only with the gate set and its bit set. The last token handled has more than `0x43` bytes, so it also filled +0x534
/// [D]. Also NOT_SUPPORTED: a failed read, all ones or a PRI error at the gate byte (stock divergence SD-113).
#[inline(never)]
pub fn read_ecc_modes(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    mut rd32: impl FnMut(u64) -> Option<u32>,
) -> EccModes {
    let een_on = inforom.and_then(|ir| ir.een_on.filter(|_| ir.een_valid));
    let een_on = een_on.ok_or(status::NOT_SUPPORTED)?;
    let (mut prom, mut gate_word, mut data) = (PromReadStatus::default(), 0, 0);
    let gate = read_prom_vbios_ecc_gate(prom.reader(&mut rd32), &mut gate_word, &mut data);
    let known = |word: &u32| !crate::gpu::bar0_poll::is_pri_fault_word(*word);
    if prom.finish(gate) != Some(true) || !known(&gate_word) {
        return Err(status::NOT_SUPPORTED);
    }
    let at = data + 0x25;
    let word = rd32(PROM_BASE + u64::from(at & !3)).filter(known);
    Ok((een_on, word.map(|word| prom_u8(&mut |_| word, at) & 8 != 0)))
}

/// The chip SKU in the VBIOS: the first three characters of the 12-byte string at BIT `'i'`
/// data + 0x30 (envytools `envy_bios_parse_bit_i`, field `unk30`). It is the `chipSku` that
/// `NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS` puts between the PCI device id and the chip revision
/// (`GPU_PART_NUMBER_FMT` "%04X-%s-%X%X", `NV2080_MAX_CHIP_SKU_LENGTH` = 4). Returns the SKU
/// NUL-terminated, or `None` unless the three characters are ASCII alphanumerics (a blank
/// field, or bytes of a PRI error word).
pub fn chip_sku_from_bit_i(info: &[u8]) -> Option<[u8; 4]> {
    let sku = info.get(0x30..0x33)?;
    if !sku.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([sku[0], sku[1], sku[2], 0])
}

/// Reads the chip SKU ([`chip_sku_from_bit_i`]) through the PROM window: the first BIT `'i'`
/// token with data version 2 and at least 0x33 data bytes.
#[inline(never)]
pub fn read_prom_chip_sku(mut rd32: impl FnMut(u64) -> u32) -> Option<[u8; 4]> {
    const TOKEN_INFO: u8 = 0x69;
    const SKU_END: u32 = 0x33;
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_INFO || prom_u8(&mut rd32, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut rd32, p + 2));
        let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
        if size < SKU_END {
            continue;
        }
        if dptr == 0 || dptr > PROM_BYTES - SKU_END {
            return None;
        }
        let mut info = [0u8; SKU_END as usize];
        let mut j = 0x30u32;
        while j < SKU_END {
            info[j as usize] = prom_u8(&mut rd32, dptr + j);
            j += 1;
        }
        return chip_sku_from_bit_i(&info);
    }
    None
}

/// Size and data of the BIT `'i'` token that stock 580.178.04 uses. `_nv037435rm` goes over all tokens
/// and stores the fields of each `'i'` token of version 0 to 2, so the last one counts, not the first.
/// The size is 0 below version 2, where stock clears the fields that only version 2 has.
fn prom_last_bit_info(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32)> {
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(rd32)?;
    let mut last = None;
    for i in 0..tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        if prom_u8(rd32, p) != b'i' {
            continue;
        }
        let size = match prom_u8(rd32, p + 1) {
            0 | 1 => 0,
            2 => u32::from(prom_u16(rd32, p + 2)),
            _ => continue,
        };
        last = Some((size, prom_bit_token_pointer(rd32, p, tok_sz)));
    }
    last
}

/// The answer of `0x2080a084` (`_nv058403rm`) for the board with this VBIOS: BIT `'i'` version 2
/// byte 0x45, bit 4 (`_nv000268rm`: auto boost) in reply bytes 0 and 3, bit 5 (`_nv000208rm`) in
/// bytes 1 and 2. A few boards have bit 4 clear, but stock sets the flag for them by project, SKU
/// and VBIOS build number (`_nv050634rm` on GM107, `_nv050635rm` on GP102).
///
/// `arch` is `[architecture, implementation]`. Data that ends before byte 0x45 gives 0, as in stock.
/// `None` when a read failed or there is no `'i'` token with data in the image.
#[inline(never)]
pub fn read_prom_boost_caps(arch: [u32; 2], prom: impl FnMut(u64) -> Option<u32>) -> Option<u32> {
    const DATA_BYTES: u32 = 0x46;
    // Stock's entries: chip, project and SKU, and the first build number that is too new.
    const BOARDS: [([u32; 2], &[u8; 8], u32); 4] = [
        ([0x110, 7], b"20120504", 0x2132_4934),
        ([0x110, 7], b"20100500", 0x2132_4934),
        ([0x110, 7], b"G2000500", 0x2133_3778),
        ([0x130, 2], b"G6110000", 0x0144_1bef),
    ];
    let mut status = PromReadStatus::default();
    let mut rd32 = status.reader(prom);
    let caps = prom_last_bit_info(&mut rd32).and_then(|(size, info)| {
        if size < DATA_BYTES {
            return Some(0);
        }
        if info == 0 || info > PROM_BYTES - DATA_BYTES {
            return None;
        }
        let flags = prom_u8(&mut rd32, info + 0x45);
        let build = prom_u32(&mut rd32, info + 7);
        let project = prom_u32(&mut rd32, info + 0x34);
        let sku = prom_u32(&mut rd32, info + 0x38);
        let listed = BOARDS.iter().any(|&(chip, name, too_new)| {
            (chip[0], chip[1]) == (arch[0], arch[1])
                && project == crate::le::idx::u32(name, 0)
                && sku == crate::le::idx::u32(name, 4)
                && build < too_new
        });
        let auto_boost = listed || flags & 0x10 != 0;
        Some((u32::from(auto_boost) * 0x0100_0001) | (u32::from((flags >> 5) & 1) * 0x0001_0100))
    });
    drop(rd32);
    status.finish(caps)
}

#[cfg(test)]
/// Finds the BIT header when its 8-bit checksum
/// (`sum(bytes[0..hdr_sz]) == 0 mod 256`) passes, skipping unusable candidates.
fn prom_bit_header_checked(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    prom_bit_scan(rd32, true).map(prom_bit_offsets)
}

/// Per-board P0 / Boost / CUDA_MAX clock ratings (kHz) parsed from the GPU's PROM VBIOS
/// (`BIT 'C'` Clock Domains 3.0/3.5 + `BIT 'P'` P-state 5.0 / Virtual P-state 2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosP0Clocks {
    pub base_gpc_khz: u32,
    /// Clock for virtual P-state 0x400: the TURBO_BOOST entry (header byte 7), as stock does.
    /// Stock returns NOT_SUPPORTED when that index is not valid. The BOOST and CUDA_MAX
    /// fallbacks are not from stock.
    pub boost_gpc_khz: u32,
    pub cuda_max_gpc_khz: u32,
    /// P-state Table 5.0 P0 GPCCLK ceiling in kHz (`0` when unavailable, e.g. Maxwell P-state 4.0).
    pub p0_gpc_max_khz: u32,
    pub p0_mclk_khz: u32,
}

#[inline(always)]
fn prom_u16(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u16 {
    u16::from_le_bytes([prom_u8(rd32, off), prom_u8(rd32, off + 1)])
}

#[inline(always)]
fn prom_u32(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u32 {
    u32::from_le_bytes([
        prom_u8(rd32, off),
        prom_u8(rd32, off + 1),
        prom_u8(rd32, off + 2),
        prom_u8(rd32, off + 3),
    ])
}

/// Computes `(image0_end, expansion_delta)` from the PCI ROM `PCIR` chain (`_nv060069rm`:
/// BIT pointers past `image0_end` are shifted by the total UEFI/expansion image length).
fn prom_expansion_rom_delta(rd32: &mut impl FnMut(u64) -> u32) -> (u32, u32) {
    let mut off = 0u32;
    let mut image0_end = 0u32;
    let mut expansion_delta = 0u32;
    let mut idx = 0u32;
    while idx < 4 && off + 0x1c <= PROM_BYTES {
        if prom_u8(rd32, off) != 0x55 || prom_u8(rd32, off + 1) != 0xaa {
            break;
        }
        let pcir_off = u32::from(prom_u16(rd32, off + 0x18));
        let Some(pcir) = off.checked_add(pcir_off) else {
            break;
        };
        if pcir + 0x18 > PROM_BYTES {
            break;
        }
        if prom_u8(rd32, pcir) != b'P'
            || prom_u8(rd32, pcir + 1) != b'C'
            || prom_u8(rd32, pcir + 2) != b'I'
            || prom_u8(rd32, pcir + 3) != b'R'
        {
            break;
        }
        let img_len = u32::from(prom_u16(rd32, pcir + 0x10)).saturating_mul(512);
        if img_len == 0 {
            break;
        }
        let code_type = prom_u8(rd32, pcir + 0x14);
        let indicator = prom_u8(rd32, pcir + 0x15);
        if off == 0 {
            image0_end = img_len;
        } else if code_type == 0x03 {
            expansion_delta = expansion_delta.saturating_add(img_len);
        }
        if (indicator & 0x80) != 0 {
            break;
        }
        let Some(next) = off.checked_add(img_len) else {
            break;
        };
        off = next;
        idx += 1;
    }
    (image0_end, expansion_delta)
}

#[inline(always)]
fn adjust_prom_ptr(raw_ptr: u32, image0_end: u32, expansion_delta: u32) -> Option<u32> {
    if raw_ptr == 0 {
        return None;
    }
    let ptr = if image0_end != 0 && raw_ptr >= image0_end {
        raw_ptr.checked_add(expansion_delta)?
    } else {
        raw_ptr
    };
    (ptr < PROM_BYTES).then_some(ptr)
}

/// One clock (kHz) of virtual P-state `0x200` or `0x400` from the VBIOS Virtual P-state Table
/// **1.0** (`0x10`), which Maxwell ships instead of the 2.0 table. Table 1.0 has its own header
/// and entries, so it cannot share the 2.0 decoder in the caller. Static REA of NVIDIA
/// 580.178.04 (`reports/vpstate10-rea/byte16-to-0x400.md`) shows `_nv000272rm` routes header
/// byte 16 through `_nv013015rm` into internal slot `0x12`; `_nv058431rm` reads slot `0x12`
/// for virtual P-state `0x400`. The stock parser resolves this byte as a state key before
/// storing its internal index. Static REA resolves the selector to the zero-based row number,
/// counting skipped rows. This decoder reads that row directly and accepts registered P-state
/// values only. The analysis does not establish the clock-domain name: 850M's static
/// 1,803,000 kHz result remains a GPC2CLK hypothesis, not a hardware measurement. This function
/// returns the table value; downstream CUDA-facing scaling is separate.
///
/// Header byte 15 names the row of `0x200`, the rated clock: on a GTX 750 Ti (bytes 15/16/17 =
/// 02 00 01, rows 0-2 = 2169, 2039, 2039 MHz) stock answers `0x2080a026` with 2039000 kHz for
/// `0x200` and `0x800` and 2169000 kHz for `0x400` [E], and prints Applications Clocks 1019 MHz
/// [O]. Byte 17 (`0x800`) is not read (stock divergence SD-157): in the 181 GM107 and GM108
/// images looked at, it names a row with the same clock as byte 15.
///
/// Header size: Maxwell ships `0x17` (older builds) and `0x18` (GM200 `84.00.45`/`84.00.4B`,
/// GM204 `84.04.88`, GM206 `84.06.3D` and later). [O] In 11 of 260 GM20x images (maintainer
/// comments on PR #1366) the `0x18` header has the same byte positions, byte 23 is `0xff`, rows
/// start at `table + 0x18` and the table ends at the next BIT 'P' table. [A] Static REA of
/// 580.178.04 `_nv000272rm` (`0x063f15b0`) accepts sizes from `0x10`, reads 23 bytes for `0x17`
/// and 24 for larger sizes, and starts rows at table + the declared size, so header byte
/// positions (byte 16 -> slot `0x12`) do not move with the size. Byte 23 only comes from the
/// ROM for `0x18`+ and does not feed `0x400`. [D] This decoder accepts only `0x17` and `0x18`
/// and starts rows at the declared size; other sizes are not guessed. Offline ROM structure
/// only, no hardware run: [O] the ASUS GTX 980 Ti (`84.00.4B.00.03`, header `0x18`) row 0 holds
/// 2582 MHz, i.e. 1,291,000 kHz, the value stock reports.
///
/// Returns `None` for any other version or header size, on a header that is not the 1.0
/// layout, when the header names no row for `clock`, the row's P-state byte is not in
/// `0x01..=0x0f`, the declared table falls outside the PROM, or the clock is outside the GPU
/// range. The row of the other clock is not read.
#[inline(never)]
fn prom_vpstate_v10_khz(
    rd32: &mut impl FnMut(u64) -> u32,
    vpstate_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
    clock: VpstateV10Clock,
) -> Option<u32> {
    /// Declared header sizes this decoder accepts; rows start at `table + size`.
    const HEADER_SIZES: [u32; 2] = [0x17, 0x18];
    /// Shortest accepted header: every byte this decoder reads lies inside it.
    const MIN_HEADER_BYTES: u32 = 0x17;
    const ENTRY_STRIDE: u32 = 7;

    let vptr = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta)?;
    // Check the version before reading anything else: a failed page fetch for another table's
    // bytes would discard the result of the 2.0 decoder.
    if vptr.checked_add(MIN_HEADER_BYTES)? > PROM_BYTES || prom_u8(rd32, vptr) != 0x10 {
        return None;
    }
    let header_bytes = u32::from(prom_u8(rd32, vptr + 1));
    if !HEADER_SIZES.contains(&header_bytes) || vptr.checked_add(header_bytes)? > PROM_BYTES {
        return None;
    }
    let entry_count = u32::from(prom_u8(rd32, vptr + 5));
    let row = u32::from(prom_u8(rd32, vptr + clock.row_byte()));
    if u32::from(prom_u8(rd32, vptr + 2)) != 5
        || u32::from(prom_u8(rd32, vptr + 3)) != 2
        || u32::from(prom_u8(rd32, vptr + 4)) != 1
        || entry_count == 0
        || row >= entry_count
    {
        return None;
    }
    let entries = vptr.checked_add(header_bytes)?;
    let table_end = entries.checked_add(entry_count.checked_mul(ENTRY_STRIDE)?)?;
    if table_end > PROM_BYTES {
        return None;
    }
    let entry = entries.checked_add(row.checked_mul(ENTRY_STRIDE)?)?;
    let pstate = prom_u8(rd32, entry);
    if !(1..=0x0f).contains(&pstate) {
        return None;
    }
    let khz = (u32::from(prom_u16(rd32, entry + 5)) & 0x3fff).saturating_mul(500);
    VBIOS_GPC_KHZ_RANGE.contains(&khz).then_some(khz)
}

/// P0 memory clock (kHz) from the VBIOS P-state Table **4.0** (`0x40`, Maxwell). The header is
/// version, header size, base entry size, clock-entry size, clock-entry count and entry count;
/// each entry is a P-state byte and base fields, then one clock entry per clock domain whose
/// low 14 bits are MHz. Clock domain 3 is the memory clock on GM10x (Nouveau `gk104_clk`
/// `nv_clk_src_mem`, VBIOS domain `0x03`). Stock `0x2080a026` reports, for each requested
/// domain, the value of the P-state its virtual P-state entry names (`_nv058431rm` ->
/// `_nv050458rm` -> `_nv050425rm`); on GM107 VBIOS that P-state is P0 (`0x0f`). Observed on
/// three GM107 boards, P0 domain 3 against stock's MCLK answer (#1251, #1279): GTX 850M 900
/// and 900000 kHz, Tesla M10 2600 and 2600000 kHz (all four dies), GTX 750 Ti 2700 and
/// 2700000 kHz.
///
/// Returns `None` for any other version, a header too small to hold domain 3, no P0 entry,
/// an entry outside the PROM, or a clock outside 100 MHz..=10 GHz.
#[inline(never)]
fn prom_pstate40_p0_mclk_khz(
    rd32: &mut impl FnMut(u64) -> u32,
    perf_table_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
) -> Option<u32> {
    const MCLK_DOMAIN: u32 = 3;
    const P0: u8 = 0x0f;

    let pptr = adjust_prom_ptr(perf_table_raw, image0_end, expansion_delta)?;
    if pptr.checked_add(6)? > PROM_BYTES || prom_u8(rd32, pptr) != 0x40 {
        return None;
    }
    let header_bytes = u32::from(prom_u8(rd32, pptr + 1));
    let base_bytes = u32::from(prom_u8(rd32, pptr + 2));
    let clock_bytes = u32::from(prom_u8(rd32, pptr + 3));
    let clock_count = u32::from(prom_u8(rd32, pptr + 4));
    let entry_count = u32::from(prom_u8(rd32, pptr + 5));
    if header_bytes < 6 || base_bytes == 0 || clock_bytes < 2 || clock_count <= MCLK_DOMAIN {
        return None;
    }
    let stride = base_bytes.checked_add(clock_bytes.checked_mul(clock_count)?)?;
    let mut entry = pptr.checked_add(header_bytes)?;
    for _ in 0..entry_count {
        if entry.checked_add(stride)? > PROM_BYTES {
            return None;
        }
        if prom_u8(rd32, entry) == P0 {
            let clock = entry + base_bytes + MCLK_DOMAIN * clock_bytes;
            let khz = (u32::from(prom_u16(rd32, clock)) & 0x3fff).saturating_mul(1000);
            return (100_000..=10_000_000).contains(&khz).then_some(khz);
        }
        entry += stride;
    }
    None
}

const VBIOS_GPC_KHZ_RANGE: core::ops::RangeInclusive<u32> = 100_000..=3_500_000;
const VBIOS_MCLK_KHZ_RANGE: core::ops::RangeInclusive<u32> = 100_000..=10_000_000;

/// BIT `'C'` / `'P'` table pointers shared by the clock decoders.
struct PromPerfTables {
    clocks_table_raw: u32,
    perf_table_raw: u32,
    vpstate_raw: u32,
    perf_token_ptr: u32,
    perf_token_size: u32,
    image0_end: u32,
    expansion_delta: u32,
}

#[inline(never)]
fn prom_perf_tables(rd32: &mut impl FnMut(u64) -> u32, perf_min: u32) -> Option<PromPerfTables> {
    let header = prom_bit_scan(rd32, true)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(rd32);
    let clocks_table_raw = prom_token_in_header(rd32, header, (BitTokenId::Clock, 2), 12)
        .map_or(0, |(ptr, _)| prom_u32(rd32, ptr + 0x08));
    let perf = prom_token_in_header(rd32, header, PERF_V2, perf_min);
    let perf_table_raw = perf.map_or(0, |(ptr, _)| prom_u32(rd32, ptr));
    let (perf_token_ptr, perf_token_size) = perf.unwrap_or_default();
    let vpstate_raw = prom_token_in_header(rd32, header, PERF_V2, 0x3c)
        .map_or(0, |(ptr, _)| prom_u32(rd32, ptr + 0x38));

    Some(PromPerfTables {
        clocks_table_raw,
        perf_table_raw,
        vpstate_raw,
        perf_token_ptr,
        perf_token_size,
        image0_end,
        expansion_delta,
    })
}

fn prom_token_in_header(
    rd32: &mut impl FnMut(u64) -> u32,
    header: BitDirHeader,
    token: (BitTokenId, u8),
    min_size: u32,
) -> Option<(u32, u32)> {
    let (ptr, size) = header.find_token(
        &mut |at| prom_byte_opt(rd32, at),
        PROM_BYTES as usize,
        token,
        min_size as usize,
    )?;
    Some((ptr as u32, size as u32))
}

/// The PERF TEST SPEC record of the VBIOS as stock 580.178.04 keeps it (perf `+0x88198`) and
/// returns it through RM control `0x2080a034` (`_nv058407rm`), in reply byte order: bytes 0-5
/// and 8-19. Bytes 6-7 are never written by stock and stay 0 here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerfTestSpec {
    pub reply: [u8; 20],
}

/// Reads the PERF TEST SPEC table (BIT `'P'` version 2 data dword 17) from the PROM.
///
/// Stock (`_nv000248rm`, `reports/perf-test-spec-rea/`) reads header bytes 0-1, ignores the
/// version byte, and unpacks `3b1w1d4b` when the header size is 13 or `3b1w1d5b` when it is 14
/// or more. It stores `byte2 << 8`, the word at 3, the dword at 5, bytes 9-12 and
/// `byte13 << 8` (0 in the 13-byte form).
///
/// `None`, which keeps the zero reply, when there is no version 2 `'P'` token reaching dword
/// 17, the pointer is 0, the header size is below 13 (stock: `0xffff`, record not written), or
/// the table runs past the PROM window (stock: unpack error, record not written). For pointer
/// 0 this deliberately differs from stock, which reads the image header at offset 0 as a table.
#[inline(never)]
pub fn read_prom_perf_test_spec(mut rd32: impl FnMut(u64) -> u32) -> Option<PerfTestSpec> {
    let tables = prom_perf_tables(&mut rd32, 0x48)?;
    if tables.perf_token_size < 0x48 {
        return None;
    }
    let raw = prom_u32(&mut rd32, tables.perf_token_ptr + 0x44);
    let ptr = adjust_prom_ptr(raw, tables.image0_end, tables.expansion_delta)?;
    let size = if ptr.checked_add(2)? <= PROM_BYTES {
        prom_u8(&mut rd32, ptr + 1)
    } else {
        return None;
    };
    let long = match size {
        0..=12 => return None,
        13 => false,
        _ => true,
    };
    if ptr.checked_add(if long { 14 } else { 13 })? > PROM_BYTES {
        return None;
    }
    let mut reply = [0u8; 20];
    put(&mut reply, 0, u32::from(prom_u8(&mut rd32, ptr + 2)) << 8);
    crate::le::idx::put_u16(&mut reply, 4, prom_u16(&mut rd32, ptr + 3));
    put(&mut reply, 8, prom_u32(&mut rd32, ptr + 5));
    let mut k = 0u32;
    while k < 4 {
        reply[12 + k as usize] = prom_u8(&mut rd32, ptr + 9 + k);
        k += 1;
    }
    if long {
        put(&mut reply, 16, u32::from(prom_u8(&mut rd32, ptr + 13)) << 8);
    }
    Some(PerfTestSpec { reply })
}

/// Decodes the Clock Domains 3.0/3.5 header (`BIT 'C'[2]`, `clocksHAL` at `+4`, `_nv059905rm`),
/// returning `(cptr, gpc_idx, gpc_div2, mclk_idx)`.
fn prom_clocks_domain_map(
    rd32: &mut impl FnMut(u64) -> u32,
    clocks_table_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
) -> Option<(u32, u32, bool, u32)> {
    let cptr = adjust_prom_ptr(clocks_table_raw, image0_end, expansion_delta)?;
    if cptr + 5 > PROM_BYTES {
        return None;
    }
    let cver = prom_u8(rd32, cptr);
    let chsz = prom_u8(rd32, cptr + 1);
    if !matches!(cver, 0x10 | 0x35) || chsz < 5 {
        return None;
    }
    let clocks_hal = prom_u8(rd32, cptr + 4);
    let (gpc_idx, gpc_div2, mclk_idx) = match clocks_hal {
        0 | 1 => (0u32, true, 3u32), // GP100/GP102/GP104/GP106: clk[0]=GPC2CLK, clk[3]=MCLK
        2 => (0u32, true, 2u32),     // GP102/GP104/GP107/GP108: clk[0]=GPC2CLK, clk[2]=MCLK
        3..=9 => (0u32, false, 2u32), // GV100+: clk[0]=GPCCLK, clk[2]=MCLK
        _ => return None,
    };
    Some((cptr, gpc_idx, gpc_div2, mclk_idx))
}

/// Factory overclock overrides parsed from `BIT 'P'` v2 `+0x98` (v1.0 table).
///
/// Observed in stock 580.196.07 on factory-overclocked Pascal boards (e.g. Zotac
/// GTX 1070 AMP Extreme `19da:1435`, VBIOS `86.04.50.00.98`, verified against the
/// live PMU supersurface `CLK_DOMAIN` / `VPSTATE` tables and `nvidia-smi -q`):
/// - Header (6 bytes): `[ver=0x10, hdr_sz>=6, s1_esz>=5, s1_cnt, s2_esz>=5, s2_cnt]`.
/// - Section 1 (`s1_cnt * s1_esz`): signed kHz deltas `[type: u8, delta_khz: i32]`
///   for overclockable `MASTER` clock domains in `BIT 'C'` order (e.g. `[0]` GPC2CLK,
///   `[1]` MCLK), applied to `CLK_DOMAIN+0x24` and P0 MCLK.
/// - Section 2 (`s2_cnt * s2_esz`): absolute kHz targets `[type: u8, freq_khz: u32]`
///   for factory-overclocked VPSTATE ratings (`[0]` RATED_TDP / Base, `[1]` TURBO_BOOST /
///   Boost), stored in GPC2CLK kHz when `gpc_div2` is true and GPCCLK kHz otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VbiosFactoryOcOverlay {
    pub base_gpc_khz: Option<u32>,
    pub boost_gpc_khz: Option<u32>,
    pub mclk_delta_khz: i32,
    pub preserve_cuda_max: bool,
}

/// Checks whether Virtual P-state 2.0 defines a distinct valid `CUDA_MAX` entry (`cuda_idx !=
/// turbo_idx`), so overlaying `TURBO_BOOST` does not clobber an independent `CUDA_MAX` rating.
#[inline(never)]
fn vpstate_v20_has_distinct_cuda_max(
    rd32: &mut impl FnMut(u64) -> u32,
    vpstate_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
    gpc_idx: u32,
    gpc_div2: bool,
) -> bool {
    let Some(vptr) = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta) else {
        return false;
    };
    if vptr + 12 > PROM_BYTES {
        return false;
    }
    let vver = prom_u8(rd32, vptr);
    if !matches!(vver, 0x20 | 0x21) {
        return false;
    }
    let vhsz = u32::from(prom_u8(rd32, vptr + 1));
    let vbsz = u32::from(prom_u8(rd32, vptr + 2));
    let vbcnt = u32::from(prom_u8(rd32, vptr + 3));
    let vcsz = u32::from(prom_u8(rd32, vptr + 4));
    let vccnt = u32::from(prom_u8(rd32, vptr + 5));
    if vhsz < 12
        || vptr.saturating_add(vhsz) > PROM_BYTES
        || vbsz < 1
        || vcsz < 4
        || vbcnt > 32
        || vccnt > 32
        || gpc_idx >= vccnt
    {
        return false;
    }
    let turbo_idx = prom_u8(rd32, vptr + 7);
    let cuda_idx = prom_u8(rd32, vptr + 11);
    let cuda_u32 = u32::from(cuda_idx);
    if cuda_idx == turbo_idx || cuda_u32 >= vbcnt {
        return false;
    }
    let vstride = vbsz.saturating_add(vcsz.saturating_mul(vccnt));
    let entry = vptr
        .saturating_add(vhsz)
        .saturating_add(cuda_u32.saturating_mul(vstride));
    let co = entry
        .saturating_add(vbsz)
        .saturating_add(gpc_idx.saturating_mul(vcsz));
    if co.saturating_add(4) > PROM_BYTES {
        return false;
    }
    if vver == 0x20 && gpc_div2 && !(1..=0x0f).contains(&prom_u8(rd32, entry)) {
        return false;
    }
    (prom_u32(rd32, co) & 0x3fff) != 0
}

/// Reads optional `BIT 'P'` v2 `+0x98` Factory OC v1.0 overrides for P-state 5.0 boards.
///
/// Kept separate from [`read_prom_vbios_p0_clocks`] (matching
/// [`read_prom_vbios_vpstate_v10_khz`]) so callers reading through a fallible ACPI
/// `_ROM` cache never let an unreadable optional Factory OC pointer/page discard valid
/// baseline P0 clocks, Maxwell VPSTATE 1.0 ratings, or ECC capability reads.
#[inline(never)]
pub fn read_prom_vbios_factory_oc(rd32: impl FnMut(u64) -> u32) -> Option<VbiosFactoryOcOverlay> {
    prom_factory_oc(rd32).flatten()
}

/// [`read_prom_vbios_factory_oc`] that tells its two `None` apart. `Some(None)`: the ROM has no
/// table, or every entry of its table is unused (flag 0 or 1, value 0; the Tesla P4, P40 and
/// P100 images are like this). `None`: the answer is not known, for example because a table is
/// there and this decoder cannot use it.
#[inline(never)]
fn prom_factory_oc(mut rd32: impl FnMut(u64) -> u32) -> Option<Option<VbiosFactoryOcOverlay>> {
    let tables = prom_perf_tables(&mut rd32, 0x9c)?;
    if tables.perf_token_size < 0x9c {
        return Some(None);
    }
    // Only P-state 5.0 boards use BIT 'P'+0x98 Factory OC v1.0; reject Maxwell P-state 4.0
    // before touching +0x98 so an ACPI-only Maxwell ROM never fetches an unused page.
    let pstate50 = adjust_prom_ptr(
        tables.perf_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )
    .is_some_and(|pptr| prom_u8(&mut rd32, pptr) == 0x50);
    if !pstate50 {
        return Some(None);
    }
    let factory_oc_raw = prom_u32(&mut rd32, tables.perf_token_ptr + 0x98);
    if factory_oc_raw == 0 {
        return Some(None);
    }
    let optr = adjust_prom_ptr(factory_oc_raw, tables.image0_end, tables.expansion_delta)?;
    // Validate the version byte before reading the rest of the 6-byte header so an
    // unsupported table straddling a page boundary cannot trigger an unnecessary page fetch.
    if optr.checked_add(6)? > PROM_BYTES || prom_u8(&mut rd32, optr) != 0x10 {
        return None;
    }
    let hsz = u32::from(prom_u8(&mut rd32, optr + 1));
    let s1_esz = u32::from(prom_u8(&mut rd32, optr + 2));
    let s1_cnt = u32::from(prom_u8(&mut rd32, optr + 3));
    let s2_esz = u32::from(prom_u8(&mut rd32, optr + 4));
    let s2_cnt = u32::from(prom_u8(&mut rd32, optr + 5));
    if hsz < 6
        || s1_cnt > 32
        || s2_cnt > 32
        || (s1_cnt > 0 && s1_esz < 5)
        || (s2_cnt > 0 && s2_esz < 5)
    {
        return None;
    }
    let s1_start = optr.checked_add(hsz)?;
    let s1_bytes = s1_cnt.checked_mul(s1_esz)?;
    let s2_start = s1_start.checked_add(s1_bytes)?;
    let s2_bytes = s2_cnt.checked_mul(s2_esz)?;
    if s2_start.checked_add(s2_bytes)? > PROM_BYTES {
        return None;
    }
    let unused = [(s1_start, s1_cnt, s1_esz), (s2_start, s2_cnt, s2_esz)]
        .into_iter()
        .all(|(start, count, size)| {
            (0..count).all(|i| {
                let at = start + i * size;
                prom_u8(&mut rd32, at) <= 1 && prom_u32(&mut rd32, at + 1) == 0
            })
        });
    if unused {
        return Some(None);
    }

    let (cptr, gpc_idx, gpc_div2, mclk_idx) = prom_clocks_domain_map(
        &mut rd32,
        tables.clocks_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )?;

    let mut out = VbiosFactoryOcOverlay::default();

    // Section 1: map overclockable MASTER domains in Clock Domains 3.0/3.5 (`usage == 1`
    // with non-zero signed 16-bit MHz delta bounds at entry `+3..+7`) to find MCLK's slot.
    if s1_cnt > 0 {
        let chsz = u32::from(prom_u8(&mut rd32, cptr + 1));
        let cesz = u32::from(prom_u8(&mut rd32, cptr + 2));
        let ccnt = u32::from(prom_u8(&mut rd32, cptr + 3));
        let cend = cptr
            .checked_add(chsz)
            .and_then(|s| s.checked_add(ccnt.checked_mul(cesz)?));
        if cesz >= 7 && ccnt <= 32 && mclk_idx < ccnt && cend.is_some_and(|e| e <= PROM_BYTES) {
            let mut oc_slot = 0u32;
            let mut dom = 0u32;
            while dom < ccnt {
                let doff = cptr + chsz + dom * cesz;
                let usage = prom_u8(&mut rd32, doff) & 0x1f;
                let dmin_mhz = prom_u16(&mut rd32, doff + 3) as i16;
                let dmax_mhz = prom_u16(&mut rd32, doff + 5) as i16;
                if usage == 1 && (dmin_mhz != 0 || dmax_mhz != 0) {
                    if dom == mclk_idx {
                        if oc_slot < s1_cnt && dmin_mhz <= dmax_mhz {
                            let eo = s1_start + oc_slot * s1_esz;
                            if prom_u8(&mut rd32, eo) == 1 {
                                let delta_khz = prom_u32(&mut rd32, eo + 1) as i32;
                                let min_khz = i32::from(dmin_mhz).saturating_mul(1000);
                                let max_khz = i32::from(dmax_mhz).saturating_mul(1000);
                                if (min_khz..=max_khz).contains(&delta_khz) {
                                    out.mclk_delta_khz = delta_khz;
                                }
                            }
                        }
                        break;
                    }
                    oc_slot += 1;
                }
                dom += 1;
            }
        }
    }

    // Section 2: factory-overclocked VPSTATE targets (`[0]` Base / RATED_TDP, `[1]` Boost / TURBO_BOOST).
    let mut read_sec2_khz = |idx: u32| -> Option<u32> {
        if idx >= s2_cnt {
            return None;
        }
        let eo = s2_start + idx * s2_esz;
        if prom_u8(&mut rd32, eo) != 1 {
            return None;
        }
        let raw_khz = prom_u32(&mut rd32, eo + 1);
        let scaled = if gpc_div2 { raw_khz / 2 } else { raw_khz };
        VBIOS_GPC_KHZ_RANGE.contains(&scaled).then_some(scaled)
    };
    out.base_gpc_khz = read_sec2_khz(0);
    out.boost_gpc_khz = read_sec2_khz(1);
    if out.base_gpc_khz.is_none() && out.boost_gpc_khz.is_none() && out.mclk_delta_khz == 0 {
        return None;
    }
    if out.boost_gpc_khz.is_some() {
        out.preserve_cuda_max = vpstate_v20_has_distinct_cuda_max(
            &mut rd32,
            tables.vpstate_raw,
            tables.image0_end,
            tables.expansion_delta,
            gpc_idx,
            gpc_div2,
        );
    }
    Some(Some(out))
}

/// Applies validated `BIT 'P'` `+0x98` Factory OC overrides onto decoded P0/VPSTATE clocks;
/// returns `clocks` unchanged when no overlay is present or if applying it would leave bounds.
pub fn with_factory_oc(
    clocks: Option<VbiosP0Clocks>,
    overlay: Option<VbiosFactoryOcOverlay>,
) -> Option<VbiosP0Clocks> {
    let (Some(orig), Some(oc)) = (clocks, overlay) else {
        return clocks;
    };
    let mut merged = orig;
    if let Some(oc_base) = oc.base_gpc_khz {
        merged.base_gpc_khz = oc_base;
    }
    if let Some(oc_boost) = oc.boost_gpc_khz {
        merged.boost_gpc_khz = oc_boost;
        if !oc.preserve_cuda_max {
            merged.cuda_max_gpc_khz = oc_boost;
        }
    }
    if oc.mclk_delta_khz != 0 && merged.p0_mclk_khz != 0 {
        let adj = i64::from(merged.p0_mclk_khz) + i64::from(oc.mclk_delta_khz);
        if u32::try_from(adj).is_ok_and(|v| VBIOS_MCLK_KHZ_RANGE.contains(&v)) {
            merged.p0_mclk_khz = adj as u32;
        }
    }
    merged.boost_gpc_khz = merged.boost_gpc_khz.max(merged.base_gpc_khz);
    merged.cuda_max_gpc_khz = merged.cuda_max_gpc_khz.max(merged.base_gpc_khz);
    if merged.p0_gpc_max_khz != 0 {
        merged.p0_gpc_max_khz = merged.p0_gpc_max_khz.max(merged.boost_gpc_khz);
    }
    if !VBIOS_GPC_KHZ_RANGE.contains(&merged.base_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&merged.boost_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&merged.cuda_max_gpc_khz)
        || (merged.p0_gpc_max_khz != 0 && !VBIOS_GPC_KHZ_RANGE.contains(&merged.p0_gpc_max_khz))
        || !VBIOS_MCLK_KHZ_RANGE.contains(&merged.p0_mclk_khz)
    {
        return Some(orig);
    }
    Some(merged)
}

/// Reads per-board `(base_gpc_khz, boost_gpc_khz, p0_mclk_khz)` from PROM VBIOS tables
/// (`BIT 'C'` Clock Domains 3.0/3.5 `_nv013024rm`/`_nv059905rm`, `BIT 'P'` P-state 5.0
/// `_nv013091rm`/`_nv013087rm`/`_nv000258rm`, Virtual P-state 2.0 `_nv013055rm`) through
/// 32-bit BAR0 reads with no stack ROM buffer. A Maxwell P-state 4.0 table yields only
/// `p0_mclk_khz`; the graphics clocks stay 0, which means "not provided". Optional
/// `BIT 'P'` `+0x98` Factory OC overrides are decoded separately by
/// [`read_prom_vbios_factory_oc`] (or combined via [`read_prom_vbios_clocks`]).
#[inline(never)]
pub fn read_prom_vbios_p0_clocks(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosP0Clocks> {
    let PromPerfTables {
        clocks_table_raw,
        perf_table_raw,
        vpstate_raw,
        perf_token_ptr: _,
        perf_token_size: _,
        image0_end,
        expansion_delta,
        ..
    } = prom_perf_tables(&mut rd32, 4)?;

    // Maxwell (P-state Table 4.0): only the P0 memory clock is taken. The graphics clocks of
    // this table are not decoded here, and the Virtual P-state 1.0 table has its own entry
    // point (`read_prom_vbios_vpstate_v10_khz`), so a failed read for it cannot discard
    // this result.
    if let Some(p0_mclk_khz) =
        prom_pstate40_p0_mclk_khz(&mut rd32, perf_table_raw, image0_end, expansion_delta)
    {
        return Some(VbiosP0Clocks {
            base_gpc_khz: 0,
            boost_gpc_khz: 0,
            cuda_max_gpc_khz: 0,
            p0_gpc_max_khz: 0,
            p0_mclk_khz,
        });
    }

    // 1. Decode clock domain index map from BIT 'C'[2] (`clocksHAL` at header +4, `_nv059905rm`).
    let (_cptr, gpc_idx, gpc_div2, mclk_idx) =
        prom_clocks_domain_map(&mut rd32, clocks_table_raw, image0_end, expansion_delta)?;
    let gpc_scale = if gpc_div2 { 500u32 } else { 1000u32 };

    // 2. Parse P-state Table 5.0 (`0x50`) for P0 (`level == 0x0f`).
    let mut p0_gpc_nom = 0u32;
    let mut p0_gpc_max = 0u32;
    let mut p0_mclk_mhz = 0u32;
    if let Some(pptr) = adjust_prom_ptr(perf_table_raw, image0_end, expansion_delta) {
        if pptr < PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x40 {
            // A Maxwell P-state 4.0 table without a usable P0 memory clock (see above): keep
            // arch defaults instead of partially overlaying VPSTATE without P-state 5.0
            // validation.
            return None;
        }
        if pptr + 10 <= PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x50 {
            let phsz = u32::from(prom_u8(&mut rd32, pptr + 1));
            let bsz = u32::from(prom_u8(&mut rd32, pptr + 2));
            let bcnt = u32::from(prom_u8(&mut rd32, pptr + 3));
            let csz = u32::from(prom_u8(&mut rd32, pptr + 4));
            let ccnt = u32::from(prom_u8(&mut rd32, pptr + 5));
            let entry_stride = bsz.saturating_add(csz.saturating_mul(ccnt));
            if phsz >= 10
                && bsz >= 2
                && bcnt <= 16
                && csz >= 6
                && ccnt <= 32
                && gpc_idx < ccnt
                && mclk_idx < ccnt
            {
                let mut pi = 0u32;
                while pi < bcnt {
                    let eo = pptr
                        .saturating_add(phsz)
                        .saturating_add(pi.saturating_mul(entry_stride));
                    if eo.saturating_add(entry_stride) > PROM_BYTES {
                        break;
                    }
                    if prom_u8(&mut rd32, eo) == 0x0f {
                        let gpc_off = eo + bsz + gpc_idx * csz;
                        let gpc_w0 = u32::from(prom_u16(&mut rd32, gpc_off)) & 0x3fff;
                        let gpc_d1 = prom_u32(&mut rd32, gpc_off + 2);
                        p0_gpc_nom = gpc_w0;
                        p0_gpc_max = (gpc_d1 >> 14) & 0x3fff;

                        let mclk_off = eo + bsz + mclk_idx * csz;
                        let mclk_w0 = u32::from(prom_u16(&mut rd32, mclk_off)) & 0x3fff;
                        let mclk_d1 = prom_u32(&mut rd32, mclk_off + 2);
                        p0_mclk_mhz = mclk_w0.max((mclk_d1 >> 14) & 0x3fff);
                        break;
                    }
                    pi += 1;
                }
            }
        }
    }

    // 3. Overlay Virtual P-state Table 2.0 (`0x20`/`0x21`, `_nv013055rm`) for Base / Boost / CUDA_MAX.
    let mut vp_base_gpc = 0u32;
    let mut vp_boost_gpc = 0u32;
    let mut vp_cuda_gpc = 0u32;
    let mut vp_mclk_mhz = 0u32;
    if let Some(vptr) = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta) {
        if vptr + 11 <= PROM_BYTES {
            let vver = prom_u8(&mut rd32, vptr);
            let vhsz = u32::from(prom_u8(&mut rd32, vptr + 1));
            let vbsz = u32::from(prom_u8(&mut rd32, vptr + 2));
            let vbcnt = u32::from(prom_u8(&mut rd32, vptr + 3)); // entry count
            let vcsz = u32::from(prom_u8(&mut rd32, vptr + 4));
            let vccnt = u32::from(prom_u8(&mut rd32, vptr + 5)); // clocks per entry
            let vstride = vbsz.saturating_add(vcsz.saturating_mul(vccnt));
            if matches!(vver, 0x20 | 0x21)
                && vhsz >= 11
                && vptr.saturating_add(vhsz) <= PROM_BYTES
                && vbsz >= 1
                && vcsz >= 4
                && vbcnt <= 32
                && vccnt <= 32
            {
                let rated_idx = prom_u8(&mut rd32, vptr + 6); // semantic 0x11 RATED_TDP (Base)
                let turbo_idx = prom_u8(&mut rd32, vptr + 7); // semantic 0x12 TURBO_BOOST
                let boost_idx = prom_u8(&mut rd32, vptr + 8); // semantic 0x10 BOOST
                let cuda_idx = if vhsz >= 12 {
                    prom_u8(&mut rd32, vptr + 11) // semantic 0x13 CUDA_MAX
                } else {
                    0xff
                };
                let pascal_vpstate = vver == 0x20 && gpc_div2;
                let mut read_vp_clk = |idx: u8, clk_idx: u32| -> u32 {
                    let idx_u32 = u32::from(idx);
                    if idx_u32 >= vbcnt || clk_idx >= vccnt {
                        return 0;
                    }
                    let entry = vptr
                        .saturating_add(vhsz)
                        .saturating_add(idx_u32.saturating_mul(vstride));
                    let co = entry
                        .saturating_add(vbsz)
                        .saturating_add(clk_idx.saturating_mul(vcsz));
                    // The Pascal 2.0 decoder accepts P-state bytes 1 through 15.
                    if co.saturating_add(4) > PROM_BYTES
                        || (pascal_vpstate && !(1..=0x0f).contains(&prom_u8(&mut rd32, entry)))
                    {
                        return 0;
                    }
                    prom_u32(&mut rd32, co) & 0x3fff
                };
                let raw_rated = read_vp_clk(rated_idx, gpc_idx);
                let mut raw_turbo = read_vp_clk(turbo_idx, gpc_idx);
                let raw_boost = read_vp_clk(boost_idx, gpc_idx);
                let raw_cuda = read_vp_clk(cuda_idx, gpc_idx);
                if pascal_vpstate
                    && !VBIOS_GPC_KHZ_RANGE.contains(&raw_turbo.saturating_mul(gpc_scale))
                {
                    raw_turbo = 0;
                }

                vp_base_gpc = if raw_rated != 0 { raw_rated } else { raw_boost };
                vp_boost_gpc = if raw_turbo != 0 {
                    raw_turbo
                } else if raw_boost != 0 {
                    raw_boost
                } else {
                    raw_cuda
                };
                vp_cuda_gpc = if raw_cuda != 0 {
                    raw_cuda
                } else if raw_turbo != 0 {
                    raw_turbo
                } else {
                    raw_boost
                };
                vp_mclk_mhz = read_vp_clk(rated_idx, mclk_idx);
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(cuda_idx, mclk_idx);
                }
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(turbo_idx, mclk_idx);
                }
            }
        }
    }

    let base_gpc_mhz = if vp_base_gpc != 0 {
        vp_base_gpc
    } else if p0_gpc_nom != 0 {
        p0_gpc_nom
    } else {
        p0_gpc_max
    };
    let boost_gpc_mhz = if vp_boost_gpc != 0 {
        vp_boost_gpc
    } else {
        p0_gpc_max
    };
    let cuda_max_gpc_mhz = if vp_cuda_gpc != 0 {
        vp_cuda_gpc
    } else {
        p0_gpc_max
    };
    let mclk_mhz = if p0_mclk_mhz != 0 {
        p0_mclk_mhz
    } else {
        vp_mclk_mhz
    };

    let base_gpc_khz = base_gpc_mhz.saturating_mul(gpc_scale);
    let boost_gpc_khz = boost_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let cuda_max_gpc_khz = cuda_max_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let p0_gpc_max_raw = p0_gpc_max.saturating_mul(gpc_scale);
    let p0_gpc_max_khz = if VBIOS_GPC_KHZ_RANGE.contains(&p0_gpc_max_raw) {
        p0_gpc_max_raw
    } else {
        0
    };
    let p0_mclk_khz = mclk_mhz.saturating_mul(1000);

    if !VBIOS_GPC_KHZ_RANGE.contains(&base_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&boost_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&cuda_max_gpc_khz)
        || !VBIOS_MCLK_KHZ_RANGE.contains(&p0_mclk_khz)
    {
        return None;
    }

    Some(VbiosP0Clocks {
        base_gpc_khz,
        boost_gpc_khz,
        cuda_max_gpc_khz,
        p0_gpc_max_khz,
        p0_mclk_khz,
    })
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` (v1 converter, 16-byte top params +
/// `count * 8` nested list of `(index, data)` pairs) using live PROM BIT VBIOS version.
#[inline(never)]
pub fn bios_info_v1_with_version(
    bios_version: u32,
    oem_version: u8,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    let count = match crate::rmapi::gpu::v1_info_list_nonzero_count(
        params,
        nested,
        crate::rmapi::gpu::BIOS_INFO_MAX_SIZE,
    ) {
        Ok(n) => n,
        Err(st) => return st,
    };
    for i in 0..count {
        let idx = get(nested, 8 * i);
        let Some(val) = bios_revision(bios_version, oem_version, idx) else {
            return status::INVALID_ARGUMENT;
        };
        put(nested, 8 * i + 4, val);
    }
    status::OK
}

/// `NV2080_CTRL_BIOS_INFO_INDEX_REVISION` (0) and `_OEM_REVISION` (1), the two public BIOS
/// info indices: OBJVBIOS+`0x3bc` and +`0x3c0`, read by `_nv060100rm` (`0x063cc3e0`) [D]. Here
/// they come from the PROM BIT `'B'` token (`read_prom_bios_version`).
fn bios_revision(bios_version: u32, oem_version: u8, index: u32) -> Option<u32> {
    match index {
        0 => Some(bios_version),
        1 => Some(u32::from(oem_version)),
        _ => None,
    }
}

/// One `{ index, data }` entry of `BIOS_GET_INFO_V2` as `_nv057395rm` answers it: the data
/// stored (`None`: the entry is left as it is) and the status the entry sets (`None`: the
/// status so far is kept).
///
/// Indices 3..=11 are internal (not in `ctrl2080bios.h`): `_nv021824rm` bytes (3, 4),
/// OBJVBIOS+`0x534` bit 1 (5), +`0xf50` behind GPU+`0x98a` (6), +`0x1254`, +`0xfd8`,
/// +`0x1258`, +`0x125c` (7..=10) and the PCIR word of `_nv060058rm` (11). nvdriver keeps none
/// of them, so they answer 0, which is stock's answer for a VBIOS object with those fields
/// clear and GPU+`0x98a` set. Index 2 and indices above 11 store 0 and set
/// `INVALID_ARGUMENT`; the walk goes on.
pub fn bios_info_v2_entry(
    bios_version: u32,
    oem_version: u8,
    index: u32,
) -> (Option<u32>, Option<NvStatus>) {
    match bios_revision(bios_version, oem_version, index) {
        Some(value) => (Some(value), None),
        None if (3..=11).contains(&index) => (Some(0), None),
        None => (Some(0), Some(status::INVALID_ARGUMENT)),
    }
}

/// 0x20800810 `NV2080_CTRL_CMD_BIOS_GET_INFO_V2` (124 bytes: count, 15 inline
/// `{ index, data }`) on the native path: the monolithic-RM handler `_nv057395rm`
/// (`0x0675a3e0`), which `_nv006046rm` binds to subdevice slot `0x178` for RM variant 2,
/// PF_MONOLITHIC (`gpu::gv100::PF_MONOLITHIC_HAL_INDEX`; `0x06d70280`) [D]. Variant 0 binds
/// `_nv057396rm` (zeroes every entry) and the other variants a `NOT_SUPPORTED` stub.
/// - OBJVBIOS (GPU+`0x20c8`) absent, tested before the count (`0x0675a409` -> `0x0675a6b0`):
///   `INVALID_STATE`, list untouched. Here `vbios` is `None` until activation has read the VBIOS;
/// - `count` outside 1..=15: `INVALID_ARGUMENT`, list untouched;
/// - each entry: [`bios_info_v2_entry`]; the reply is the last status an entry set.
///
/// Not modelled: GPU+`0x9a0` set (`NOT_SUPPORTED`;
/// 0 on GV100, `analysis/closed-driver-580/first-open-spine.md`). Checked against the
/// original under Unicorn (`tools/generate_bios_info_v2_oracle.py`).
#[inline(never)]
pub fn bios_info_v2_with_version(vbios: Option<(u32, u8)>, params: &mut [u8]) -> NvStatus {
    if params.len() < 124 {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some((bios_version, oem_version)) = vbios else {
        return status::INVALID_STATE;
    };
    let count = get(params, 0);
    if count.wrapping_sub(1) >= 15 {
        return status::INVALID_ARGUMENT;
    }
    let mut reply = status::OK;
    for i in 0..count as usize {
        let (data, entry_status) =
            bios_info_v2_entry(bios_version, oem_version, get(params, 4 + 8 * i));
        if let Some(data) = data {
            put(params, 8 + 8 * i, data);
        }
        if let Some(entry_status) = entry_status {
            reply = entry_status;
        }
    }
    reply
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` with default GV100 VBIOS fallback.
#[inline(never)]
pub fn bios_info_v1(params: &[u8], nested: &mut [u8]) -> NvStatus {
    bios_info_v1_with_version(0x8800_4300, 0x03, params, nested)
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes),
/// populated from live SPI/PROM InfoROM `OBD` when available; returns `NOT_SUPPORTED`
/// when no live OBD object is present instead of fabricating a board serial number.
#[inline(never)]
pub fn gpu_oem_board_info_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd) else {
        return status::NOT_SUPPORTED;
    };
    put(params, 0x00, obd.build_date);
    if obd.marketing_name[0] != 0 {
        let mut i = 0usize;
        while i < 24 {
            params[0x04 + i] = core::hint::black_box(obd.marketing_name[i]);
            i += 1;
        }
    }
    if obd.serial_number[0] != 0 {
        let mut i = 0usize;
        while i < 16 {
            params[0x1c + i] = core::hint::black_box(obd.serial_number[i]);
            i += 1;
        }
    }
    if obd.part_number[0] != 0 {
        let mut i = 0usize;
        while i < 20 {
            params[0x44 + i] = core::hint::black_box(obd.part_number[i]);
            i += 1;
        }
    }
    status::OK
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes).
/// Returns `NOT_SUPPORTED` when no live InfoROM OBD object is available instead of
/// fabricating a single-board V100-SXM2 serial number (`0322718017841`).
#[inline(never)]
pub fn gpu_oem_board_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x208001a4 `_nv057788rm` -> `_nv030456rm` (`NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS`, the GPU
/// part number, 16 bytes) for a board whose chip SKU was not read: `"1DB5-896-A1"`.
#[inline(never)]
pub fn gpu_part_number(device_id: u16, revision: u32, params: &mut [u8]) -> NvStatus {
    gpu_part_number_with_sku(device_id, *b"896\0", revision, params)
}

/// 0x208001a4 with the chip SKU given (`chipSku`, NUL-terminated). `revision` is the major
/// revision in bits 7:4 and the minor revision in bits 3:0 (`GpuFacts::part_revision`).
#[inline(never)]
pub fn gpu_part_number_with_sku(
    device_id: u16,
    chip_sku: [u8; 4],
    revision: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, u32::from(device_id));
    params[0x04..0x08].copy_from_slice(&chip_sku);
    put(params, 0x08, revision >> 4 & 0xf); // major, 0xa prints as "A"
    put(params, 0x0c, revision & 0xf); // minor
    status::OK
}

/// 0x20800156 `_nv057818rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`, 16 bytes),
/// populated from live SPI/PROM InfoROM `IMG` when available.
#[inline(never)]
pub fn gpu_inforom_image_version_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if let Some(ir) = inforom {
        let mut ver = [0u8; 16];
        if ir.format_image_version(&mut ver) {
            let mut i = 0usize;
            while i < 16 {
                params[i] = ver[i];
                i += 1;
            }
            return status::OK;
        }
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x20800156 `_nv057818rm` -> `_nv037086rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`,
/// 16 bytes): returns `NOT_SUPPORTED` when no live InfoROM `IMG` object was read.
#[inline(never)]
pub fn gpu_inforom_image_version(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x2080014b `_nv057819rm` -> `_nv037095rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION`,
/// 5 bytes: `[type0, type1, type2, major, minor]`), for GPUs with GSP-RM.
///
/// `pci_device_id` selects board-captured stock answers. GA104 (GeForce RTX 3070,
/// `0x2484`) and TU104GL (Quadro RTX 4000, `0x1eb1`) were recorded against stock
/// 595.104.02 on 2026-12-11 (`tools/ioctl_capture`, both dies): every queried object
/// answers OK — OBD 2.0 on GA104 / 1.1 on TU104GL, PWR/CFG/EEN/PBL 0.0. The single
/// table below has P100/GP102-era provenance and answers OBJECT_NOT_FOUND for
/// PWR/CFG plus wrong versions for EEN/PBL on those boards. The durable fix reads
/// the board's real InfoROM (the `gp100_inforom` pattern); until then the captured
/// boards get their captured answers and every other device keeps the prior table.
#[inline(never)]
pub fn gpu_inforom_object_version(params: &mut [u8], pci_device_id: u32) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let tag = [params[0], params[1], params[2]];
    let dev = pci_device_id >> 16;
    if dev == 0x2484 || dev == 0x1eb1 {
        let (major, minor) = match &tag {
            b"OBD" => {
                if dev == 0x2484 {
                    (2, 0)
                } else {
                    (1, 1)
                }
            }
            b"PWR" | b"CFG" | b"EEN" | b"PBL" => (0, 0),
            b"ECC" => (5, 0),
            _ => return status::OBJECT_NOT_FOUND,
        };
        params[3] = major;
        params[4] = minor;
        return status::OK;
    }
    let (major, minor) = match &tag {
        b"OBD" => (1, 1),
        b"ECC" => (5, 0),
        b"EEN" => (1, 0),
        b"PBL" => (3, 0),
        _ => return status::OBJECT_NOT_FOUND, // 0x57 (matches stock for PWR/CFG)
    };
    params[3] = major;
    params[4] = minor;
    status::OK
}

/// 0x2080013f `NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO` on a Tesla P100 PCIe 16 GB or GV100, from the
/// InfoROM OBD object of its flash file system (`gpu::gp100_inforom`). The fields of
/// `NV2080_CTRL_GPU_GET_OEM_BOARD_INFO_PARAMS` (`ctrl2080gpu.h`) up to `board699PartNumber`
/// are, in order and size, the fields of `INFOROM_OBD_OBJECT_V1_XX` after its 8-byte header
/// (`ifrstruct.h`), so they are copied as they are: buildDate 0x00, marketingName 0x04,
/// serialNumber 0x1c, memory fields 0x2c..0x47, productPartNumber 0x47 ("Board Part
/// Number"), boardRevision 0x5b, boardType 0x5e, board699PartNumber 0x5f.
/// board965PartNumber (0x73) is not in a v1 OBD and stays 0. `NOT_SUPPORTED` without an
/// intact OBD.
#[inline(never)]
pub fn gp100_oem_board_info(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd()) else {
        return status::NOT_SUPPORTED;
    };
    let mut i = 0usize;
    while i < 0x73 {
        params[i] = core::hint::black_box(obd[8 + i]);
        i += 1;
    }
    status::OK
}

/// 0x20800156 `NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION` on a Tesla P100 PCIe 16 GB or GV100:
/// the IMG version string of the flash file system; `NOT_SUPPORTED` without an intact IMG, also
/// where stock names the damage (stock divergence SD-104).
#[inline(never)]
pub fn gp100_inforom_image_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let mut version = [0u8; 16];
    if !inforom.is_some_and(|ir| ir.image_version_into(&mut version)) {
        return status::NOT_SUPPORTED;
    }
    let mut i = 0usize;
    while i < 16 {
        params[i] = core::hint::black_box(version[i]);
        i += 1;
    }
    status::OK
}

/// 0x2080014b `NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION` on a GPU without GSP-RM: NOT_SUPPORTED
/// when no flash file system was read, as stock answers without an InfoROM (`_nv057819rm`), else the
/// version in the object header there. nvidia-smi's "OEM Object" is the
/// OBD answer, "ECC Object" the ECC one. An object the InfoROM does not hold (stock prints
/// "Power Management Object" N/A on these cards) answers `OBJECT_NOT_FOUND`, which
/// nvidia-smi shows as N/A.
#[inline(never)]
pub fn gp100_inforom_object_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(inforom) = inforom else {
        return status::NOT_SUPPORTED;
    };
    let tag = [params[0], params[1], params[2]];
    match inforom.object_version(&tag) {
        Some((version, subversion)) => {
            params[3] = version;
            params[4] = subversion;
            status::OK
        }
        None => status::OBJECT_NOT_FOUND,
    }
}

/// 0x20800133 (`NV2080_CTRL_CMD_GPU_QUERY_ECC_CONFIGURATION`, 8 bytes) from what [`read_ecc_modes`] found.
#[inline(never)]
pub fn gpu_query_ecc_configuration(modes: EccModes, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let (configured, default_on) = match modes {
        Ok((configured, Some(default_on))) => (configured, default_on),
        // stock divergence SD-113: stock has the VBIOS in memory, so the default is always known there.
        Ok((_, None)) => return status::NOT_SUPPORTED,
        Err(st) => return st,
    };
    put(params, 0, u32::from(configured));
    put(params, 4, u32::from(default_on));
    status::OK
}

/// 0x2080b400 (`NV2080_CTRL_CMD_ECC_GET_AGGREGATE_ERROR_COUNTS`, 1440 bytes = 36 × 40-byte
/// `NV2080_CTRL_ECC_COUNTS` entries).
///
/// Unit index mapping verified directly from `libnvidia-ml.so.580.178.04` (`0xd8420` jump table
/// at `0x1be6c0` and `0xd87a0` parser):
/// - unit 0 (`0x000`): `LRF` (`NVML_MEMORY_LOCATION_REGISTER_FILE`)
/// - unit 1 (`0x028`): `CBU` (`NVML_MEMORY_LOCATION_CBU`)
/// - unit 3 (`0x078`): `L1TAG` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 4 (`0x0a0`): `SHM` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 8 (`0x140`): `LTC` (`NVML_MEMORY_LOCATION_L2_CACHE`)
/// - unit 9 (`0x168`): `DRAM` (`NVML_MEMORY_LOCATION_DEVICE_MEMORY`)
///
/// Each 40-byte `NV2080_CTRL_ECC_COUNTS` record layout (`0xd87ef`, `0xd8843`):
/// - `+0x00`: `flags` (`u32`, bit 0 = `VALID`, bit 1 = `UNIQUE_VALID`)
/// - `+0x08`: `correctedTotalCounts` (`u64`)
/// - `+0x10`: `correctedUniqueCounts` (`u64`)
/// - `+0x18`: `uncorrectedTotalCounts` (`u64`)
/// - `+0x20`: `uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_aggregate_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_aggregate_error_counts_with_dram(ecc_enabled, 0, 0, params)
}

/// 0x2080b400 with live BAR0 FBPA DRAM SBE/DBE counts at `NV2080_ECC_UNITS_DRAM` (unit 9, `0x168`).
#[inline(never)]
pub fn ecc_aggregate_error_counts_with_dram(
    ecc_enabled: bool,
    dram_sbe: u64,
    dram_dbe: u64,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    if ecc_enabled {
        const WORDS: [(usize, u32); 6] = [
            (0x000, 0x3), // unit 0: LRF (Register File): VALID | UNIQUE_VALID
            (0x028, 0x3), // unit 1: CBU: VALID | UNIQUE_VALID
            (0x078, 0x3), // unit 3: L1TAG: VALID | UNIQUE_VALID
            (0x0a0, 0x3), // unit 4: SHM: VALID | UNIQUE_VALID
            (0x140, 0x1), // unit 8: LTC (L2): VALID
            (0x168, 0x1), // unit 9: DRAM (Device Memory): VALID
        ];
        apply_words(params, &WORDS);
        // Unit 9 (DRAM) starts at 9 * 0x28 = 0x168:
        //   +0x08 (0x170) = correctedTotalCounts (SBE)
        //   +0x18 (0x180) = uncorrectedTotalCounts (DBE)
        put(params, 0x170, dram_sbe as u32);
        put(params, 0x174, (dram_sbe >> 32) as u32);
        put(params, 0x180, dram_dbe as u32);
        put(params, 0x184, (dram_dbe >> 32) as u32);
    }
    status::OK
}

/// 0x2080b402 (`NV2080_CTRL_CMD_ECC_GET_DETAILED_ERROR_COUNTS`, 56 bytes).
#[inline(never)]
pub fn ecc_detailed_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_detailed_error_counts_with_dram(ecc_enabled, 0, &[0; 16], &[0; 16], params)
}

/// 0x2080b402 with live per-partition BAR0 FBPA DRAM SBE/DBE counts.
///
/// Verified against `libnvidia-ml.so.580.178.04` (`0xd8e1e..0xd8ea7`):
/// - `+0x00`: `unit` (`9` = `NV2080_ECC_UNITS_DRAM`)
/// - `+0x04`: `location` (index among the enabled FBPA partitions, the bits of `partitions`: stock's callers of
///   `_nv044642rm` step over a disabled one)
/// - `+0x08`: `sublocation` (subpartition index `0..2`; `per_fbpa_*` already sums both
///   subpartitions, so report it on `sublocation == 0` to prevent 2x double-counting)
/// - `+0x10`: `eccCounts.flags` (`0x1` for DRAM/LTC, `0x3` for SRAM units)
/// - `+0x18`: `eccCounts.correctedTotalCounts` (`u64`, SBE)
/// - `+0x20`: `eccCounts.correctedUniqueCounts` (`u64`)
/// - `+0x28`: `eccCounts.uncorrectedTotalCounts` (`u64`, DBE)
/// - `+0x30`: `eccCounts.uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_detailed_error_counts_with_dram(
    ecc_enabled: bool,
    partitions: u32,
    per_fbpa_sbe: &[u64; 16],
    per_fbpa_dbe: &[u64; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 56 {
        return status::INVALID_PARAM_STRUCT;
    }
    let unit = get(params, 0);
    let loc = get(params, 4);
    let subloc = get(params, 8);
    zero_slice(params);
    put(params, 0, unit);
    put(params, 4, loc);
    put(params, 8, subloc);
    if ecc_enabled {
        let flags = if unit == 8 || unit == 9 { 0x1 } else { 0x3 };
        put(params, 0x10, flags);
        let partition = crate::gpu::gr_init::nth_set_bit(partitions, loc)
            .map(|bit| bit as usize)
            .filter(|&bit| bit < per_fbpa_sbe.len());
        if let (9, 0, Some(partition)) = (unit, subloc, partition) {
            crate::le::idx::put_u64(params, 0x18, per_fbpa_sbe[partition]);
            crate::le::idx::put_u64(params, 0x28, per_fbpa_dbe[partition]);
        }
    }
    status::OK
}

/// 0xc3e10101 `_nv029277rm` (`NVC3E1_CTRL_CMD_FB_GET_ECC_COUNTS`, 1552 = 0x610 bytes).
/// Exact 580.178.04 layout verified from `libnvidia-ml.so.580.178.04` (`0xd833f..0xd83cf`):
/// zeroes all 1552 bytes, sets header `sliceCount=4`, `subPartitionCount=2`,
/// `partitionCount=16`, and populates DRAM entries at
/// `(5 + partition * 6 + subpartition) * 16` (`{ u64 uncorrected_dbe, u64 corrected_sbe }`).
#[inline(never)]
pub fn fb_ecc_get_errors_with_dram(
    ecc_enabled: bool,
    per_fbpa_sbe: &[u64; 16],
    per_fbpa_dbe: &[u64; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 0x610 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, 4); // sliceCount
    put(params, 0x04, 2); // subPartitionCount
    put(params, 0x08, 16); // partitionCount
    put(params, 0x0c, 0); // flags
    if ecc_enabled {
        let mut part = 0usize;
        while part < 16 {
            let off = (5 + part * 6) * 16;
            if off + 16 <= params.len() {
                // +0x00 = uncorrected (DBE), +0x08 = corrected (SBE).
                crate::le::idx::put_u64(params, off, per_fbpa_dbe[part]);
                crate::le::idx::put_u64(params, off + 8, per_fbpa_sbe[part]);
            }
            part += 1;
        }
    }
    status::OK
}

/// Clears `executed` in every instruction of a `NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2` request, as stock's
/// `subdeviceCtrlCmdThermalSystemExecuteV2_IMPL` does before it sends one to GSP-RM. NVML reuses the buffer of its
/// previous call, and GSP-RM skips an instruction that arrives marked as executed (Quadro RTX 6000, 580.178.04).
pub fn thermal_system_execute_v2_clear_executed(params: &mut [u8]) {
    if params.len() < 1432 {
        return;
    }
    for i in 0..(get(params, 20) as usize).min(32) {
        put(params, 24 + 44 * i + 4, 0);
    }
}

/// 0x20800513 `_nv058657rm` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`, 1432 bytes).
#[inline(never)]
pub fn thermal_system_execute_v2(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get(params, 20) as usize;
    if count > 32 {
        return status::INVALID_ARGUMENT;
    }
    if get(params, 0) != 1 || get(params, 4) != 0 || get(params, 8) != 0x2c {
        return status::NOT_SUPPORTED;
    }
    let mut ok_count = get(params, 16);
    let temp_c = temp_celsius as u32;
    for i in 0..count {
        let base = 24 + 44 * i;
        put(params, base + 4, 0); // executed = 0
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        match opcode {
            0x100 | 0x500 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 12, 1); // 1 sensor (GPU)
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x510 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 1); // TARGET_GPU
                ok_count = ok_count.saturating_add(1);
            }
            0x540 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 0);
                put(params, base + 20, 127);
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x301 if arg == 1 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            0x1500 if arg == 0 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            _ => {}
        }
    }
    put(params, 16, ok_count);
    status::OK
}

const FAN_COOLER_TYPE_ACTIVE_PWM: u32 = 3;

/// Resolves a cooler's host `NV2080_CTRL_FAN_COOLER_TYPE_*`, defaulting `0` to
/// `FAN_COOLER_TYPE_ACTIVE_PWM` (`3`).
#[inline]
const fn resolve_fan_cooler_type(cooler_type: u8) -> u8 {
    if cooler_type != 0 {
        cooler_type
    } else {
        FAN_COOLER_TYPE_ACTIVE_PWM as u8
    }
}

/// Validates `params.len()` against the exact R580 or R620 control struct size, matching
/// stock `580.178.04` `_nv015942rm` (`0x97ec1`, `0x97eb9..0x97ee5` via `_nv054283rm` `0xa9200`,
/// which rejects any undersized, intermediate, or oversized `paramsSize` with `0x1f` =
/// `NV_ERR_INVALID_ARGUMENT` before invoking `_nv056303rm` -> `_nv057638rm`/`_nv057639rm`) and
/// `Server::control_plan` (`server.rs`).
#[inline]
const fn fan_cooler_abi_is_r620(len: usize, size_580: usize, size_620: usize) -> Option<bool> {
    if len == size_580 {
        Some(false)
    } else if len == size_620 {
        Some(true)
    } else {
        None
    }
}

/// Reconciled active-cooler view shared by `0x2080852e` (`GET_INFO`) and `0x2080852f`
/// (`GET_STATUS`) so both endpoints consume one invariant for slot, host type, firmware type,
/// and control unit.
#[derive(Clone, Copy)]
struct EffectiveFanCooler {
    slot: u8,
    host_type: u8,
    info: crate::gpu::fan_cooler::LiveFanCoolerInfo,
    pmu_status: Option<crate::gpu::fan_cooler::LivePmuFanStatus>,
}

/// Resolves the single reconciled [`EffectiveFanCooler`] view shared by both `0x2080852e`
/// (`GET_INFO`) and `0x2080852f` (`GET_STATUS`):
/// - When `cooler_identity` is `Some(id)`, it stays authoritative for slot, resolved host type,
///   and non-zero `control_unit`. `pmu_status` is accepted only when its slot, resolved host
///   type, and known `control_unit` (neither non-zero value conflicts) agree with `id`; if
///   `id.info.control_unit == 0`, the accepted sample's `control_unit` is propagated into
///   `info.control_unit` so both endpoints use the exact same value.
/// - When `cooler_identity` is `None` and `pmu_status` is `Some(s)`, both controls derive the
///   same slot, resolved host type, and `control_unit` from `s`.
/// - When both are `None`, returns `None` (headless or legacy Maxwell/Pascal BAR0 PWM).
#[inline]
fn resolve_effective_fan_cooler(
    cooler_identity: Option<crate::gpu::fan_cooler::LiveFanCoolerIdentity>,
    pmu_status: Option<crate::gpu::fan_cooler::LivePmuFanStatus>,
) -> Option<EffectiveFanCooler> {
    use crate::gpu::fan_cooler::LiveFanCoolerInfo;
    if let Some(id) = cooler_identity {
        let host_type = resolve_fan_cooler_type(id.cooler_type);
        let matching_pmu = pmu_status.filter(|s| {
            s.cooler_slot == id.cooler_slot
                && resolve_fan_cooler_type(s.cooler_type) == host_type
                && (id.info.control_unit == 0
                    || s.control_unit == 0
                    || s.control_unit == id.info.control_unit)
        });
        let mut info = id.info;
        if info.control_unit == 0 {
            if let Some(s) = matching_pmu {
                info.control_unit = s.control_unit;
            }
        }
        return Some(EffectiveFanCooler {
            slot: id.cooler_slot,
            host_type,
            info,
            pmu_status: matching_pmu,
        });
    }
    pmu_status.map(|s| EffectiveFanCooler {
        slot: s.cooler_slot,
        host_type: resolve_fan_cooler_type(s.cooler_type),
        info: LiveFanCoolerInfo {
            control_unit: s.control_unit,
            ..LiveFanCoolerInfo::DEFAULT
        },
        pmu_status: Some(s),
    })
}

/// `0x2080852e` `_nv057638rm` (`NV2080_CTRL_CMD_FAN_COOLER_GET_INFO`, 528 B on R580 / 1432 B on R620).
///
/// Legacy BAR0 `THERM_PWM` path (Maxwell/Pascal): advertises cooler 0
/// (`NV2080_CTRL_FAN_COOLER_TYPE_ACTIVE_PWM = 3`) in `super.objMask` and `coolerMask`.
/// Headless boards (`live_fan_pwm_fxp16 == None`) retain a zero-filled `OK` reply.
#[inline(never)]
pub fn fan_cooler_get_info(live_fan_pwm_fxp16: Option<u32>, params: &mut [u8]) -> NvStatus {
    fan_cooler_get_info_with_pmu(live_fan_pwm_fxp16, None, None, params)
}

/// `0x2080852e` with optional per-activation GV100 cooler identity and PMU status: resolves the
/// effective cooler via [`resolve_effective_fan_cooler`] (matching `fan_cooler_get_status_with_pmu`),
/// preserving the active cooler's `BOARDOBJGRP` slot bit (`0..16`, `mask = 1 << slot`), stock group
/// metadata (`+0x00 = 0xff` on R580 from `_nv017920rm`, `+0x0c` / `+0x10` 4-byte `cooler_idx` from
/// `_nv057638rm`), host `cooler_type`, and static `ACTIVE` / `ACTIVE_PWM` entry fields
/// (`_nv027026rm` / `_nv027027rm`) even across transient PMU `GET_STATUS` copy-out fallbacks or
/// missing PWM readings, while preserving legacy Maxwell/Pascal (`cooler_identity == None &&
/// pmu_status == None`: slot `0`, `FAN_COOLER_TYPE_ACTIVE_PWM = 3`).
#[inline(never)]
pub fn fan_cooler_get_info_with_pmu(
    live_fan_pwm_fxp16: Option<u32>,
    cooler_identity: Option<crate::gpu::fan_cooler::LiveFanCoolerIdentity>,
    pmu_status: Option<crate::gpu::fan_cooler::LivePmuFanStatus>,
    params: &mut [u8],
) -> NvStatus {
    use crate::rmapi::r620_translate::{SIZE_580_FAN_COOLER_INFO, SIZE_620_FAN_COOLER_INFO};
    let Some(is_r620) = fan_cooler_abi_is_r620(
        params.len(),
        SIZE_580_FAN_COOLER_INFO,
        SIZE_620_FAN_COOLER_INFO,
    ) else {
        return status::INVALID_ARGUMENT;
    };
    let eff_cooler = resolve_effective_fan_cooler(cooler_identity, pmu_status);
    zero_slice(params);
    if is_r620 {
        // R620 super header version word (`r620_translate.rs:803`), set unconditionally on
        // valid replies (including empty headless and out-of-range-slot replies).
        put(params, 0x00, 1);
    }
    if live_fan_pwm_fxp16.is_none() && eff_cooler.is_none() {
        return status::OK;
    }
    let (slot, cooler_ty, active_info) = match eff_cooler {
        Some(eff) => {
            let slot = usize::from(eff.slot);
            if slot >= 16 {
                return status::OK;
            }
            (slot, u32::from(eff.host_type), Some(eff.info))
        }
        None => (0usize, FAN_COOLER_TYPE_ACTIVE_PWM, None),
    };
    let (cooler_mask_off, cooler_idx_off, entry_base, body_off) = if is_r620 {
        let base = 0x18 + slot * 88;
        (0x0c, 0x10, base, base + 0x08)
    } else {
        let base = 0x10 + slot * 32;
        (0x08, 0x0c, base, base + 0x04)
    };
    let mask = 1u32 << slot;
    if is_r620 {
        put(params, 0x14, 1);
    } else if active_info.is_some() {
        // Stock `_nv017920rm` (`0x93fb7d..0x93fb88`): R580 BOARDOBJGRP super.type = 0xff.
        params[0x00] = 0xff;
    }
    put(params, 0x04, mask); // super.objMask
    put(params, cooler_mask_off, mask); // coolerMask
    put(params, entry_base, cooler_ty); // coolers[slot].type
    if let Some(info) = active_info {
        // Stock `_nv057638rm` (`0x4637b4..0x4637df`): 4-byte group cooler index map.
        crate::le::idx::copy(
            &mut params[cooler_idx_off..cooler_idx_off + 4],
            &info.cooler_idx,
        );
        // Stock `_nv027026rm` (`0x464ca4..0x464cdc`): ACTIVE info fields.
        put(params, body_off, info.flags);
        params[body_off + 0x04] = info.tach_rate;
        params[body_off + 0x05] = u8::from(info.tach_supported);
        params[body_off + 0x06] = info.control_unit;
        params[body_off + 0x07] = info.tach_pin;
        // Stock `_nv027027rm` (`0x4655a8..0x4655ec`): ACTIVE_PWM / ACTIVE_PWM_TACH_CORR fields.
        crate::le::idx::put_u16(params, body_off + 0x08, info.pwm_scale_slope);
        crate::le::idx::put_u16(params, body_off + 0x0a, info.pwm_scale_offset);
        put(params, body_off + 0x0c, info.pwm_source);
        put(params, body_off + 0x10, info.pwm_freq_hz);
        put(params, body_off + 0x14, info.max_fan_events);
        crate::le::idx::put_u16(params, body_off + 0x18, info.max_fan_min_time_ms);
    }
    status::OK
}

/// `0x2080852f` `_nv057639rm` (`NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS`, 776 B on R580 / 844 B on R620).
///
/// Legacy BAR0 `THERM_PWM` path (Maxwell/Pascal): populates cooler 0 `levelCurrent` and
/// `levelTarget` (`UFXP16_16` fraction `0..=0x10000`) and returns `NOT_SUPPORTED` when no
/// active PWM cooler is detected.
#[inline(never)]
pub fn fan_cooler_get_status(live_fan_pwm_fxp16: Option<u32>, params: &mut [u8]) -> NvStatus {
    fan_cooler_get_status_with_pmu(live_fan_pwm_fxp16, None, None, params)
}

/// Minimum `UFXP16_16` level (30%) for stock's alternate bounded fan-level scaling mode
/// (`OBJPMU+0x91a` set by `_nv019486rm` at `0x87108`).
const FAN_COOLER_BOUNDED_LEVEL_MIN: u32 = 0x4ccd;
const FAN_COOLER_BOUNDED_LEVEL_SPAN: u64 = 0x1_0000 - FAN_COOLER_BOUNDED_LEVEL_MIN as u64;

/// Stock `_nv013269rm` (`0x466238..0x46629d`) RPM-to-`UFXP16_16` level ratio:
/// `q = (num << 16) / den; rem = (num << 16) % den; q + u32::from(rem > (den >> 1))`.
#[inline]
const fn rpm_ratio_to_level_fxp16(num: u32, den: u32) -> u32 {
    if den == 0 {
        return 0;
    }
    let scaled = (num as u64) << 16;
    let d = den as u64;
    let q = scaled / d;
    let r = scaled % d;
    (q + if r > (d >> 1) { 1 } else { 0 }) as u32
}

/// Stock `_nv027022rm` (`0x465b70..0x465bb2`) PWM-to-`UFXP16_16` level ratio:
/// `((num << 16) + (den >> 1)) / den`.
#[inline]
const fn pwm_ratio_to_level_fxp16(num: u32, den: u32) -> u32 {
    if den == 0 {
        return 0;
    }
    let scaled = ((num as u64) << 16) + ((den as u64) >> 1);
    (scaled / (den as u64)) as u32
}

/// Stock bounded `[min, max] -> [0x4ccd, 0x10000]` fan-level mapper used when `OBJPMU+0x91a`
/// (`_nv019486rm` `0x87108`) is set:
/// - `_nv013269rm` (`0x4661ee..0x466404`, RPM mode): `round_half_up = false` (`rem > (span >> 1)`).
/// - `_nv027022rm` (`0x465b3e..0x465cad`, PWM mode): `round_half_up = true` (`+ (span >> 1)`).
#[inline]
const fn bounded_to_level_fxp16(val: u32, min: u32, max: u32, round_half_up: bool) -> u32 {
    if val == 0 {
        return 0;
    }
    if val <= min {
        return FAN_COOLER_BOUNDED_LEVEL_MIN;
    }
    if val >= max {
        return 0x1_0000;
    }
    let span = (max - min) as u64;
    let scaled = ((val - min) as u64) << 12;
    let t = if round_half_up {
        (scaled + (span >> 1)) / span
    } else {
        let q = scaled / span;
        let r = scaled % span;
        q + if r > (span >> 1) { 1 } else { 0 }
    };
    let p = t * FAN_COOLER_BOUNDED_LEVEL_SPAN;
    (FAN_COOLER_BOUNDED_LEVEL_MIN as u64 + (p >> 12) + ((p >> 11) & 1)) as u32
}

/// `0x2080852f` with optional PMU `FAN_COOLER` `GET_STATUS` fields (`_nv027021rm` /
/// `_nv027022rm` `0x465aee..0x465cad` / type-2 `_nv013269rm` `0x46619e..0x466404`):
/// - When `pmu_status` is `None` (legacy Maxwell/Pascal `NV_THERM_PWM` or BAR0 fallback),
///   preserves the exact pre-existing reply layout (`+0x10` / `+0x18` on R580, `+0x18` /
///   `+0x20` on R620).
/// - On active coolers (`eff_identity.is_some()`), accepts an empty `objMask == 0` request
///   with `OK` and a zeroed mask (`_nv017921rm` `0x940cf5..0x940d00`), while rejecting any bit
///   outside the supported slot mask.
/// - When `pmu_status` is `Some(s)` (GV100 PMU `FAN_COOLER` `GET_STATUS`), populates
///   `type`, `rpmCurr`, `levelMin`/`levelMax`/`levelCurrent`/`levelTarget` (supporting both
///   ordinary max-ratio and `OBJPMU+0x91a` bounded `[0x4ccd, 0x10000]` scaling for RPM and PWM
///   control), `pwmCurrent`, `pwmRequested`, `bMaxFanActive`, and type-2 tach-corrected
///   `pwmActual`/`rpmTarget`/`rpmLast` (`+0x2c/+0x30/+0x34` on R580, `+0x34/+0x38/+0x3c` on R620).
#[inline(never)]
pub fn fan_cooler_get_status_with_pmu(
    live_fan_pwm_fxp16: Option<u32>,
    cooler_identity: Option<crate::gpu::fan_cooler::LiveFanCoolerIdentity>,
    pmu_status: Option<crate::gpu::fan_cooler::LivePmuFanStatus>,
    params: &mut [u8],
) -> NvStatus {
    use crate::rmapi::r620_translate::{SIZE_580_FAN_COOLER_STATUS, SIZE_620_FAN_COOLER_STATUS};
    let Some(is_r620) = fan_cooler_abi_is_r620(
        params.len(),
        SIZE_580_FAN_COOLER_STATUS,
        SIZE_620_FAN_COOLER_STATUS,
    ) else {
        return status::INVALID_ARGUMENT;
    };
    let eff_cooler = resolve_effective_fan_cooler(cooler_identity, pmu_status);
    let active_cooler = eff_cooler.is_some();
    if !active_cooler && live_fan_pwm_fxp16.is_none() {
        return status::NOT_SUPPORTED;
    }
    let slot = eff_cooler.map_or(0usize, |eff| usize::from(eff.slot));
    if slot >= 16 {
        return status::INVALID_ARGUMENT;
    }
    let valid_mask = 1u32 << slot;
    let mask = get(params, 4);
    if (mask & !valid_mask) != 0 || (!active_cooler && mask == 0) {
        return status::INVALID_ARGUMENT;
    }
    let fxp16 = if mask == 0 {
        0
    } else {
        let Some(fxp16) = live_fan_pwm_fxp16 else {
            return status::NOT_SUPPORTED;
        };
        // Stock `_nv013269rm` (`0x46619e..0x4661b6`, `0x466238..0x46629d`) populates type-2
        // tach-corrected RPM fields and computes RPM-mode `levelCurrent`/`levelTarget` from
        // PMU status. When matching PMU status is missing on a type-2 cooler, treat full RPM
        // status as unavailable rather than fabricating zeroed RPM telemetry (while preserving
        // GET_INFO cooler identity and PWM-only hwmon publication).
        if eff_cooler.is_some_and(|eff| eff.host_type == 2 && eff.pmu_status.is_none()) {
            return status::NOT_SUPPORTED;
        }
        fxp16
    };
    zero_slice(params);
    if is_r620 {
        put(params, 0x00, 1);
    }
    // Stock `_nv017921rm` (`0x940cf5..0x940d00`): a zero `objMask` request on an active cooler
    // group returns `OK` with a zeroed mask without querying PMU status.
    if mask == 0 {
        return status::OK;
    }
    let (entry_base, body_off, legacy_curr_off, legacy_target_off) = if is_r620 {
        let base = 0x0c + slot * 52;
        (base, base + 0x08, 0x18, 0x20)
    } else {
        let base = 0x08 + slot * 48;
        (base, base + 0x04, 0x10, 0x18)
    };
    put(params, 0x04, valid_mask); // super.objMask
    match eff_cooler {
        Some(eff) => {
            let control_unit = eff.info.control_unit;
            // Stock `_nv018075rm` (`0x940200`) writes host `type` to entry byte `+0`;
            // `_nv027023rm` (`0x464a0a..0x464a0f`) copies firmware `type` (Falcon
            // `0x62a3 -> 0x17b40`) verbatim to entry byte `+1` when PMU status is present
            // (leaving byte `+1` zero on identity-only fallback).
            let fw_ty = eff.pmu_status.map_or(0, |s| s.fw_cooler_type);
            let type_word = u32::from(eff.host_type) | (u32::from(fw_ty) << 8);
            // Stock `_nv027021rm` (`0x464d99..0x464da8`) leaves all four normalized level
            // fields zero; `_nv027022rm` (`0x465b07..0x465b28`) writes PWM levels only for
            // `control_unit == 1`, and type-2 `_nv013269rm` (`0x4661b6..0x4661d8`) writes
            // RPM levels only for `control_unit == 2`. Unsupported `(host_type, unit)`
            // combinations keep all four level fields zero while preserving raw telemetry.
            let levels = match eff.pmu_status {
                Some(s) if eff.host_type == 2 && control_unit == 2 => {
                    if s.bounded_level_scale {
                        // `_nv013269rm` (`0x4661ee..0x466404`): OBJPMU+0x91a bounded RPM mode;
                        // clamp checks handle zero, `<= min`, and `>= max` (including equal
                        // bounds) before computing `span`.
                        Some((
                            FAN_COOLER_BOUNDED_LEVEL_MIN,
                            0x1_0000,
                            bounded_to_level_fxp16(s.rpm_curr, s.rpm_min, s.rpm_max, false),
                            bounded_to_level_fxp16(s.rpm_target, s.rpm_min, s.rpm_max, false),
                        ))
                    } else if s.rpm_max > 0 {
                        // `_nv013269rm` (`0x466238..0x46629d`): ordinary RPM ratio mode.
                        Some((
                            rpm_ratio_to_level_fxp16(s.rpm_min, s.rpm_max),
                            0x1_0000,
                            rpm_ratio_to_level_fxp16(s.rpm_curr, s.rpm_max),
                            rpm_ratio_to_level_fxp16(s.rpm_target, s.rpm_max),
                        ))
                    } else {
                        None
                    }
                }
                Some(s) if control_unit == 1 => {
                    if s.bounded_level_scale {
                        // `_nv027022rm` (`0x465b3e..0x465cad`): OBJPMU+0x91a bounded PWM mode;
                        // clamp checks handle zero, `<= min`, and `>= max` (including equal
                        // bounds) before computing `span`.
                        let cur =
                            bounded_to_level_fxp16(fxp16, s.pwm_min_fxp16, s.pwm_max_fxp16, true);
                        Some((FAN_COOLER_BOUNDED_LEVEL_MIN, 0x1_0000, cur, cur))
                    } else if s.pwm_max_fxp16 > 0 {
                        // `_nv027022rm` (`0x465b70..0x465bb2`): ordinary PWM ratio mode.
                        let cur = pwm_ratio_to_level_fxp16(fxp16, s.pwm_max_fxp16);
                        Some((
                            pwm_ratio_to_level_fxp16(s.pwm_min_fxp16, s.pwm_max_fxp16),
                            0x1_0000,
                            cur,
                            cur,
                        ))
                    } else {
                        None
                    }
                }
                None if control_unit == 1 => Some((0, 0x1_0000, fxp16, fxp16)),
                _ => None,
            };
            put(params, entry_base, type_word);
            if let Some((level_min, level_max, level_curr, level_target)) = levels {
                put(params, body_off + 0x04, level_min); // +0x08 levelMin
                put(params, body_off + 0x08, level_max); // +0x0c levelMax
                put(params, body_off + 0x0c, level_curr); // +0x10 levelCurrent
                put(params, body_off + 0x10, level_target); // +0x14 levelTarget
            }
            put(params, body_off + 0x14, fxp16); // +0x18 pwmCurrent
            if let Some(s) = eff.pmu_status {
                put(params, body_off, s.rpm_curr); // +0x04 rpmCurr
                put(params, body_off + 0x18, s.pwm_requested_fxp16); // +0x1c pwmRequested
                params[body_off + 0x1c] = u8::from(s.max_fan_active); // +0x20 bMaxFanActive
                if eff.host_type == 2 {
                    // `_nv013269rm` (`0x46619e..0x4661b3`): type-2 tach-corr fields.
                    put(params, body_off + 0x20, s.pwm_actual_fxp16); // +0x24 pwmActual
                    put(params, body_off + 0x24, s.rpm_target); // +0x28 rpmTarget
                    put(params, body_off + 0x28, s.rpm_last); // +0x2c rpmLast
                }
            }
        }
        None => {
            put(params, entry_base, FAN_COOLER_TYPE_ACTIVE_PWM);
            put(params, legacy_curr_off, fxp16); // legacy levelCurrent
            put(params, legacy_target_off, fxp16); // legacy levelTarget
        }
    }
    status::OK
}

/// Hardware `NV_THERM` threshold registers captured after Devinit/PMU initialization on
/// Pascal (`GP10x`) and Volta (`GV100`) GPUs (`0x20808546`, `_nv016237rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalEventRegs {
    /// `NV_THERM_I2CS_SENSOR_01` (`0x20054`) — dedicated thermal shutdown (`hw_evt = 0x11`).
    pub shutdown_20054: u32,
    /// `NV_THERM_SENSOR_9` (`0x204a0`) — TSENSE hotspot offset (`therm->0x7044`).
    pub offset_204a0: u32,
    /// `NV_THERM_EVT_EXT_OVERT` (`0x2070c`, `hw_evt = 0x03`, API event `0x0a`).
    pub evt_ext_overt_2070c: u32,
    /// `NV_THERM_EVT_THERMAL_0` (`0x20714`, `hw_evt = 0x05`, API event `0x0c`).
    pub evt_thermal0_20714: u32,
    /// `NV_THERM_EVT_THERMAL_1` (`0x20718`, `hw_evt = 0x06`, API event `0x0d`).
    pub evt_thermal1_20718: u32,
}

impl ThermalEventRegs {
    /// Reads the five `NV_THERM` threshold registers from BAR0.
    ///
    /// A failed read is stored as `u32::MAX` so individual unreadable slots fall back rather
    /// than misdecoding stale words.
    pub fn read_with(mut try_rd: impl FnMut(u64) -> Option<u32>) -> Option<Self> {
        let rd_or_invalid =
            |try_rd: &mut dyn FnMut(u64) -> Option<u32>, off: u64| try_rd(off).unwrap_or(u32::MAX);
        let regs = Self {
            shutdown_20054: rd_or_invalid(&mut try_rd, 0x2_0054),
            offset_204a0: rd_or_invalid(&mut try_rd, 0x2_04a0),
            evt_ext_overt_2070c: rd_or_invalid(&mut try_rd, 0x2_070c),
            evt_thermal0_20714: rd_or_invalid(&mut try_rd, 0x2_0714),
            evt_thermal1_20718: rd_or_invalid(&mut try_rd, 0x2_0718),
        };
        let any_valid = [
            regs.shutdown_20054,
            regs.evt_ext_overt_2070c,
            regs.evt_thermal0_20714,
            regs.evt_thermal1_20718,
        ]
        .into_iter()
        .any(Self::is_programmed_word);
        any_valid.then_some(regs)
    }

    fn is_programmed_word(word: u32) -> bool {
        word != 0 && word != u32::MAX && !crate::gpu::bar0_poll::is_pri_fault_word(word)
    }

    /// Decodes Pascal/Volta signed 14-bit `SFXP9.5` bits `[16:3]` into `SFXP24.8`
    /// (`((reg << 15) as i32 >> 18) << 3`), matching `_nv059341rm`, `_nv059337rm`,
    /// `_nv058936rm`, and `_nv059298rm`.
    #[inline]
    pub fn decode_nv_therm_temp_fxp(reg: u32) -> i32 {
        (((reg << 15) as i32) >> 18) << 3
    }

    /// Decodes one `0x20808546` event from captured `NV_THERM` registers, matching
    /// `_nv016237rm` + `_nv058936rm`/`_nv059341rm`/`_nv059331rm`/`_nv059081rm`/`_nv059358rm`.
    ///
    /// Returns `(temp_fxp, factor_a, factor_b, flags)`.
    pub fn decode_event(
        &self,
        event_id: u8,
        apply_offset: bool,
        pre_gp106: bool,
    ) -> Option<(u32, u32, u32, u8)> {
        let reg = match event_id {
            0x0a => self.evt_ext_overt_2070c,
            0x0c => self.evt_thermal0_20714,
            0x0d => self.evt_thermal1_20718,
            0x15 | 0x16 => self.shutdown_20054,
            _ => return None,
        };
        if !Self::is_programmed_word(reg) {
            return None;
        }
        let mut temp_fxp = Self::decode_nv_therm_temp_fxp(reg);
        if temp_fxp <= 0 {
            return None;
        }
        let raw_flags = ((reg >> 20) & 0xf) as u8;
        let max_flag = if pre_gp106 { 3 } else { 8 };
        let (factor_a, factor_b, mut flags) = if event_id == 0x15 || event_id == 0x16 {
            let flags = if pre_gp106 {
                0
            } else if raw_flags <= max_flag {
                raw_flags
            } else {
                return None;
            };
            (1u32, 1u32, flags)
        } else {
            if raw_flags > max_flag {
                return None;
            }
            let slow_idx = (reg >> 24) & 0x3f;
            let div = slow_idx + 2;
            let factor_a = (0x200 + (div >> 1)) / div;
            (factor_a, 1u32 << 8, raw_flags)
        };
        let offset_fxp = (self.offset_204a0 != u32::MAX
            && !crate::gpu::bar0_poll::is_pri_fault_word(self.offset_204a0))
        .then(|| Self::decode_nv_therm_temp_fxp(self.offset_204a0));
        if !apply_offset {
            if flags == 1 {
                temp_fxp = temp_fxp.saturating_sub(offset_fxp?);
                flags = 0;
            }
        } else if flags == 0 {
            temp_fxp = temp_fxp.saturating_add(offset_fxp?);
            flags = 1;
        }
        if temp_fxp <= 0 {
            return None;
        }
        Some((temp_fxp as u32, factor_a, factor_b, flags))
    }
}

/// 0x20808546 `_nv058647rm` -> `_nv016237rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` /
/// thermal event temperature thresholds, 24 bytes).
#[inline(never)]
pub fn thermal_event_temp(params: &mut [u8]) -> NvStatus {
    thermal_event_temp_for_board(false, params)
}

/// 0x20808546 (`_nv016237rm`) using the board's live `NV_THERM_EVT_*` / `NV_THERM_I2CS_SENSOR_01`
/// / `NV_THERM_SENSOR_9` BAR0 threshold registers when captured after Devinit (`GP10x`/`GV100`),
/// falling back to per-board (`P106-090` `10de:1c09` vs `GV100`) constants when unattached.
#[inline(never)]
pub fn thermal_event_temp_for_gpu(
    gpu: &crate::rmapi::gpu::GpuFacts,
    params: &mut [u8],
) -> NvStatus {
    if matches!(gpu.arch()[0], 0x110 | 0x120) {
        let limits = gpu.maxwell_thermal_limits.as_ref();
        return super::maxwell_therm::event_temperature(limits, params);
    }
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let event_id = params[0];
    let apply_offset = params[8] != 0;
    let [arch, impl_, _] = gpu.arch();
    let pascal_or_volta = matches!(arch, 0x130 | 0x140);
    if pascal_or_volta {
        let pre_gp106 = matches!((arch, impl_), (0x130, 0 | 2 | 4));
        if let Some((temp_fxp, factor_a, factor_b, flags)) = gpu
            .thermal_event_regs
            .and_then(|regs| regs.decode_event(event_id, apply_offset, pre_gp106))
        {
            put(params, 0x04, temp_fxp);
            put(params, 0x0c, factor_a);
            put(params, 0x10, factor_b);
            params[0x14] = flags;
            return status::OK;
        }
    }
    thermal_event_temp_for_board(gpu.pci_device_id >> 16 == 0x1c09, params)
}

#[inline(never)]
fn thermal_event_temp_for_board(p106_090: bool, params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let event_id = params[0];
    let (temp_fxp, factor_a, factor_b, flags) = match event_id {
        // libnvidia-ml queries 0x0a, 0x0c and 0x0d for the reported GPU Slowdown Temp and
        // publishes the lowest reply: P106-090 stock 98 C (all three), GV100 table 90 / 89 / 87 C.
        0x0a => (if p106_090 { 0x6200 } else { 0x5a00 }, 0x20, 0x100, 0x7),
        0x0c => (if p106_090 { 0x6200 } else { 0x5900 }, 0x20, 0x100, 0x7),
        0x0d => (if p106_090 { 0x6200 } else { 0x5700 }, 0x80, 0x100, 0x7),
        0x12 | 0x13 => (0xfff8, 0x100, 0x100, 0x0),
        // GPU Shutdown Temp: P106-090 stock 101 C, GV100 table 90 C. R610 NVML asks
        // event 0x15 for the same threshold (stock 610 reply `0x5e00` = 94 C, factor 1/1,
        // flags 7); R580 NVML asked 0x16. Event 0x15 has no GV100 table value, so on every
        // other board it stays NOT_SUPPORTED instead of fabricating 90 C; GSP-RM boards
        // answer 0x15 from the `0x2080_852a`/`0x2080_852c` policy before this arm runs.
        0x15 if p106_090 => (0x6500, 0x1, 0x1, 0x7),
        0x15 => return status::NOT_SUPPORTED,
        0x16 => (if p106_090 { 0x6500 } else { 0x5a00 }, 0x1, 0x1, 0x7),
        _ => return status::NOT_SUPPORTED,
    };
    put(params, 0x04, temp_fxp);
    put(params, 0x0c, factor_a);
    put(params, 0x10, factor_b);
    params[0x14] = flags;
    status::OK
}

/// Fills a `0x2080_8546` (`THERMAL_EVENT_TEMP`) reply for `event_id` with `temp_c` degrees
/// Celsius in the layout stock answers (`temp << 8` at `+0x04`, factor 1/1, flags 7).
/// Used when GSP-RM returns `NOT_SUPPORTED` for a threshold whose value is already known
/// from the thermal policy reply (`0x2080_852a`/`0x2080_852c`), e.g. event `0x15` on R580
/// GSP-RM for R610 userspace.
pub fn fill_thermal_event_temp_reply(params: &mut [u8], event_id: u8, temp_c: u32) -> bool {
    if params.len() < 24 || temp_c == 0 || temp_c > 150 {
        return false;
    }
    zero_slice(&mut params[..24]);
    params[0] = event_id;
    put(params, 0x04, temp_c << 8);
    put(params, 0x0c, 0x1);
    put(params, 0x10, 0x1);
    params[0x14] = 0x7;
    true
}

/// Maximum number of thermal policy entries in a VBIOS Thermal Policy Table.
pub const MAX_VBIOS_THERMAL_POLICIES: usize = 16;

/// One decoded VBIOS Thermal Policy Table entry used to drive `0x2080852a` and `0x2080852c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosThermalPolicyEntry {
    pub policy_type: u8,
    pub ch_idx: u8,
    pub limit_min_raw: i16,
    pub limit_rated_raw: i16,
    pub limit_max_raw: i16,
    pub sampling_period_ms: u16,
    pub pwr_flags: u8,
    pub pwr_policy_type: u8,
    pub pwr_threshold: u16,
    pub dtc_deltas_raw: [i16; 4],
}

impl VbiosThermalPolicyEntry {
    pub const ZERO: Self = Self {
        policy_type: 0,
        ch_idx: 0xff,
        limit_min_raw: 0,
        limit_rated_raw: 0,
        limit_max_raw: 0,
        sampling_period_ms: 0,
        pwr_flags: 0,
        pwr_policy_type: 0,
        pwr_threshold: 0,
        dtc_deltas_raw: [0; 4],
    };
}

/// Decoded VBIOS Thermal Policy Table (`BIT 'P'` v2 slot `0x50` -> `_nv000267rm`).
///
/// Mirrors stock `_nv059151rm` / `_nv059152rm` / `_nv013046rm` / `_nv013047rm`: when the VBIOS
/// leaves `BIT 'P' + 0x50` as `0`, `policy_mask` is `0` and `indices` is `[0xff; 4]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosThermalPolicy {
    pub policy_mask: u32,
    pub therm_channel_mask: u32,
    pub indices: [u8; 4],
    pub entries: [VbiosThermalPolicyEntry; MAX_VBIOS_THERMAL_POLICIES],
}

impl VbiosThermalPolicy {
    pub const EMPTY: Self = Self {
        policy_mask: 0,
        therm_channel_mask: 0,
        indices: [0xff; 4],
        entries: [VbiosThermalPolicyEntry::ZERO; MAX_VBIOS_THERMAL_POLICIES],
    };
}

/// Safe access handle for per-GPU decoded VBIOS tables referenced from
/// [`crate::rmapi::gpu::GpuFacts`].
///
/// Unit tests construct `Static(&'static T)` directly, while live kernel activation stores
/// `Live { gpu_id, generation, with_table }` so `rmapi_node` never exposes `&'static T`
/// references into resettable/republishable static slot storage (even across copied `GpuFacts`
/// values or hot-unplug/rebind at the same `gpu_id`).
#[derive(Clone, Copy)]
pub enum VbiosTableRef<T: 'static> {
    Static(&'static T),
    Live {
        gpu_id: u32,
        generation: u64,
        with_table: fn(u32, u64, &mut dyn FnMut(Option<&T>)),
    },
}

impl<T: 'static> VbiosTableRef<T> {
    /// Invokes `f` with the table referenced by this handle (`None` if a live slot was retired).
    #[inline]
    pub fn with_table<R>(&self, f: impl FnOnce(Option<&T>) -> R) -> R {
        match *self {
            Self::Static(table) => f(Some(table)),
            Self::Live {
                gpu_id,
                generation,
                with_table,
            } => {
                let mut f = Some(f);
                let mut out = None;
                with_table(gpu_id, generation, &mut |table| {
                    if let Some(cb) = f.take() {
                        out = Some(cb(table));
                    }
                });
                out.expect("VbiosTableRef live provider must invoke callback exactly once")
            }
        }
    }
}

impl<T: PartialEq + 'static> PartialEq for VbiosTableRef<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Static(a), Self::Static(b)) => a == b,
            (
                Self::Live {
                    gpu_id: a,
                    generation: gen_a,
                    with_table: fa,
                },
                Self::Live {
                    gpu_id: b,
                    generation: gen_b,
                    with_table: fb,
                },
            ) => a == b && gen_a == gen_b && core::ptr::fn_addr_eq(*fa, *fb),
            _ => false,
        }
    }
}

impl<T: Eq + 'static> Eq for VbiosTableRef<T> {}

impl<T: core::fmt::Debug + 'static> core::fmt::Debug for VbiosTableRef<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.with_table(|t| core::fmt::Debug::fmt(&t, f))
    }
}

fn sanitize_policy_index(idx: u8, policy_mask: u32) -> u8 {
    if usize::from(idx) < MAX_VBIOS_THERMAL_POLICIES && (policy_mask & (1u32 << idx)) != 0 {
        idx
    } else {
        0xff
    }
}

/// Resets a `VbiosThermalPolicy` record to empty field-by-field without emitting `memcpy`/`memset`.
#[inline(never)]
pub fn reset_vbios_thermal_policy(out: &mut VbiosThermalPolicy) {
    out.policy_mask = 0;
    out.therm_channel_mask = 0;
    out.indices = [core::hint::black_box(0xffu8); 4];
    for e in &mut out.entries {
        e.policy_type = 0;
        e.ch_idx = 0xff;
        e.limit_min_raw = 0;
        e.limit_rated_raw = 0;
        e.limit_max_raw = 0;
        e.sampling_period_ms = 0;
        e.pwr_flags = 0;
        e.pwr_policy_type = 0;
        e.pwr_threshold = 0;
        e.dtc_deltas_raw = [0; 4];
    }
}

/// Copies a `VbiosThermalPolicy` record field-by-field without emitting `memcpy`/`memset`.
#[inline(never)]
pub fn copy_vbios_thermal_policy(dst: &mut VbiosThermalPolicy, src: &VbiosThermalPolicy) {
    dst.policy_mask = src.policy_mask;
    dst.therm_channel_mask = src.therm_channel_mask;
    for (d, s) in dst.indices.iter_mut().zip(src.indices.iter()) {
        *d = *s;
    }
    for (d, s) in dst.entries.iter_mut().zip(src.entries.iter()) {
        d.policy_type = s.policy_type;
        d.ch_idx = s.ch_idx;
        d.limit_min_raw = s.limit_min_raw;
        d.limit_rated_raw = s.limit_rated_raw;
        d.limit_max_raw = s.limit_max_raw;
        d.sampling_period_ms = s.sampling_period_ms;
        d.pwr_flags = s.pwr_flags;
        d.pwr_policy_type = s.pwr_policy_type;
        d.pwr_threshold = s.pwr_threshold;
        for (dd, ss) in d.dtc_deltas_raw.iter_mut().zip(s.dtc_deltas_raw.iter()) {
            *dd = *ss;
        }
    }
}

fn decode_thermal_policy_common_fields(
    rd32: &mut impl FnMut(u64) -> u32,
    eptr: u32,
) -> (u8, i16, i16, i16) {
    let ch_idx = prom_u8(rd32, eptr + 1);
    // `_nv013046rm` / `_nv013047rm`: both v1.0 and v2.0 encode w0=limit_rated, w1=limit_min, w2=limit_max.
    let limit_rated_raw = prom_u16(rd32, eptr + 2) as i16;
    let limit_min_raw = prom_u16(rd32, eptr + 4) as i16;
    let limit_max_raw = prom_u16(rd32, eptr + 6) as i16;
    (ch_idx, limit_rated_raw, limit_min_raw, limit_max_raw)
}

#[allow(clippy::too_many_arguments)]
fn record_vbios_thermal_policy_entry(
    out: &mut VbiosThermalPolicy,
    idx: usize,
    policy_type: u8,
    ch_idx: u8,
    limit_min_raw: i16,
    limit_rated_raw: i16,
    limit_max_raw: i16,
    sampling_period_ms: u16,
    dtc_deltas_raw: [i16; 4],
    pwr_flags: u8,
    pwr_policy_type: u8,
    pwr_threshold: u16,
) {
    out.policy_mask |= 1u32 << idx;
    if ch_idx < 32 {
        out.therm_channel_mask |= 1u32 << ch_idx;
    }
    let entry = &mut out.entries[idx];
    entry.policy_type = policy_type;
    entry.ch_idx = ch_idx;
    entry.limit_min_raw = limit_min_raw;
    entry.limit_rated_raw = limit_rated_raw;
    entry.limit_max_raw = limit_max_raw;
    entry.sampling_period_ms = sampling_period_ms;
    entry.dtc_deltas_raw = dtc_deltas_raw;
    entry.pwr_flags = pwr_flags;
    entry.pwr_policy_type = pwr_policy_type;
    entry.pwr_threshold = pwr_threshold;
}

/// Decode the VBIOS Thermal Policy Table from PROM into `out`.
///
/// Returns `true` when `BIT 'P'` v2 exists and either `slot 0x50 == 0` (`VbiosThermalPolicy::EMPTY`)
/// or a valid v1.0/v2.0 Thermal Policy Table is decoded; returns `false` on unreadable/malformed
/// PROM windows so callers can retain fallback behavior.
#[inline(never)]
pub fn read_prom_vbios_thermal_policy_into(
    mut rd32: impl FnMut(u64) -> u32,
    out: &mut VbiosThermalPolicy,
) -> bool {
    const THERMAL_POLICY_TOKEN_SLOT: u32 = 0x50;

    let Some((dptr, image0_end, expansion_delta)) =
        prom_bit_perf_v2_token(&mut rd32, THERMAL_POLICY_TOKEN_SLOT + 4)
    else {
        return false;
    };

    let raw = prom_u32(&mut rd32, dptr + THERMAL_POLICY_TOKEN_SLOT);
    if raw == 0 {
        reset_vbios_thermal_policy(out);
        return true;
    }
    let Some(ptr) = adjust_prom_ptr(raw, image0_end, expansion_delta) else {
        return false;
    };
    if PROM_BYTES - ptr < 4 {
        return false;
    }

    let ver = prom_u8(&mut rd32, ptr);
    let hdr_sz = u32::from(prom_u8(&mut rd32, ptr + 1));
    let ent_sz = u32::from(prom_u8(&mut rd32, ptr + 2));
    let raw_cnt = usize::from(prom_u8(&mut rd32, ptr + 3));
    if raw_cnt > MAX_VBIOS_THERMAL_POLICIES || hdr_sz > PROM_BYTES - ptr {
        return false;
    }
    let table_bytes = hdr_sz.saturating_add((raw_cnt as u32).saturating_mul(ent_sz));
    if table_bytes > PROM_BYTES - ptr {
        return false;
    }
    match ver {
        0x10 if hdr_sz >= 6 && ent_sz >= 24 => {}
        0x20 if hdr_sz >= 11 && ent_sz >= 40 => {}
        _ => return false,
    }

    reset_vbios_thermal_policy(out);
    match ver {
        0x10 => {
            // RM stores [gps, acoustic, mem, sw_slow] -> [0x180, 0x181, 0x182, 0x183].
            out.indices[1] = prom_u8(&mut rd32, ptr + 4);
            out.indices[0] = prom_u8(&mut rd32, ptr + 5);
            if hdr_sz >= 7 {
                out.indices[2] = prom_u8(&mut rd32, ptr + 6);
            }
            if hdr_sz >= 11 {
                out.indices[3] = prom_u8(&mut rd32, ptr + 9);
            }
        }
        0x20 => {
            out.indices[1] = prom_u8(&mut rd32, ptr + 7);
            out.indices[0] = prom_u8(&mut rd32, ptr + 8);
            out.indices[2] = prom_u8(&mut rd32, ptr + 9);
            out.indices[3] = prom_u8(&mut rd32, ptr + 10);
        }
        _ => return false,
    }

    for i in 0..raw_cnt {
        let eptr = ptr + hdr_sz + (i as u32) * ent_sz;
        let cls = prom_u8(&mut rd32, eptr);
        if ver == 0x10 {
            // `_nv013046rm` (`0x2a140f..0x2a141a`, `0x2a16b2`): v1.0 skips `cls == 0` and
            // `cls == 2`, parses `cls == 1`, and returns `0x40` (`NV_ERR_INVALID_DATA`) on any
            // other class or any `cls == 1` type outside `1..=4`.
            if cls == 0 || cls == 2 {
                continue;
            }
            if cls != 1 {
                reset_vbios_thermal_policy(out);
                return false;
            }
            let d0 = prom_u32(&mut rd32, eptr + 8);
            let (policy_type, is_pwr) = match (d0 >> 28) & 0x7 {
                1 => (1, false),
                2 => (2, false),
                3 => (7, false),
                4 => (4, true),
                _ => {
                    reset_vbios_thermal_policy(out);
                    return false;
                }
            };
            let (ch_idx, limit_rated_raw, limit_min_raw, limit_max_raw) =
                decode_thermal_policy_common_fields(&mut rd32, eptr);
            let d2 = prom_u32(&mut rd32, eptr + 16);
            let d3 = prom_u32(&mut rd32, eptr + 20);
            let d4 = if ent_sz >= 28 {
                prom_u32(&mut rd32, eptr + 24)
            } else {
                0
            };
            let pwr_flags = if is_pwr {
                (((d4 >> 16) & 1) as u8) | ((((d4 >> 17) & 1) as u8) << 1)
            } else {
                0
            };
            // `_nv013046rm` (`0x2a147f..0x2a149c`): on pre-Volta VBIOS v1.0 GPUs,
            // `pwr_policy_type` is `(d0.bit31 || d4.bit31) as u8`, NOT `(d4 >> 16) & 0xff`.
            let pwr_policy_type = if is_pwr {
                u8::from((d0 & 0x8000_0000) != 0 || (d4 & 0x8000_0000) != 0)
            } else {
                0
            };
            let pwr_threshold = if is_pwr { (d4 & 0xffff) as u16 } else { 0 };
            let dtc_deltas_raw = [
                (d2 & 0xffff) as i16,
                ((d2 >> 16) & 0xffff) as i16,
                (d3 & 0xffff) as i16,
                ((d3 >> 16) & 0xffff) as i16,
            ];
            record_vbios_thermal_policy_entry(
                out,
                i,
                policy_type,
                ch_idx,
                limit_min_raw,
                limit_rated_raw,
                limit_max_raw,
                (d0 & 0xffff) as u16,
                dtc_deltas_raw,
                pwr_flags,
                pwr_policy_type,
                pwr_threshold,
            );
        } else {
            let policy_type = match cls {
                0 | 3..=5 => continue,
                1 => match prom_u8(&mut rd32, eptr + 24) & 0x7 {
                    1 => 1,
                    2 => 2,
                    3 => 4,
                    _ => {
                        reset_vbios_thermal_policy(out);
                        return false;
                    }
                },
                2 => 7,
                _ => {
                    reset_vbios_thermal_policy(out);
                    return false;
                }
            };
            let (ch_idx, limit_rated_raw, limit_min_raw, limit_max_raw) =
                decode_thermal_policy_common_fields(&mut rd32, eptr);
            let d6 = prom_u32(&mut rd32, eptr + 32);
            let dtc_deltas_raw = if cls == 1 {
                let d1 = prom_u32(&mut rd32, eptr + 12);
                let d2 = prom_u32(&mut rd32, eptr + 16);
                [
                    ((d1 >> 16) & 0xffff) as i16,
                    (d1 & 0xffff) as i16,
                    ((d2 >> 16) & 0xffff) as i16,
                    (d2 & 0xffff) as i16,
                ]
            } else {
                [0; 4]
            };
            record_vbios_thermal_policy_entry(
                out,
                i,
                policy_type,
                ch_idx,
                limit_min_raw,
                limit_rated_raw,
                limit_max_raw,
                (d6 & 0xffff) as u16,
                dtc_deltas_raw,
                0,
                0,
                0,
            );
        }
    }

    for slot in &mut out.indices {
        *slot = sanitize_policy_index(*slot, out.policy_mask);
    }
    true
}

/// 0x2080852a `_nv058653rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_INFO`, 1784 bytes), backed
/// by a decoded VBIOS Thermal Policy Table when present (`None` keeps the GV100 baseline).
#[inline(never)]
pub fn thermal_policy_info_with_vbios(
    policy: Option<&VbiosThermalPolicy>,
    has_pwr_policy: bool,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1784 {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(tp) = policy else {
        return thermal_policy_info_gv100(params);
    };
    zero_slice(params);
    put(params, 0x00, 0xff);
    put(params, 0x04, tp.policy_mask);
    put(params, 0x08, tp.policy_mask);
    put(params, 0x10, crate::le::idx::u32(&tp.indices, 0));
    put(params, 0x14, tp.therm_channel_mask);
    for (i, e) in tp.entries.iter().enumerate() {
        if (tp.policy_mask & (1u32 << i)) == 0 {
            continue;
        }
        let base = 0x38 + i * 0x6c;
        put(
            params,
            base,
            u32::from(e.policy_type) | (u32::from(e.ch_idx) << 8),
        );
        put(
            params,
            base + 0x08,
            (i32::from(e.limit_min_raw) << 3) as u32,
        );
        put(
            params,
            base + 0x0c,
            (i32::from(e.limit_rated_raw) << 3) as u32,
        );
        put(
            params,
            base + 0x10,
            (i32::from(e.limit_max_raw) << 3) as u32,
        );
        for inf_off in [0x18usize, 0x28, 0x38] {
            put(params, base + inf_off, 0xff);
            put(params, base + inf_off + 0x04, 0x1);
        }
        if e.policy_type == 4 {
            let flags_word = u32::from(e.pwr_flags & 1) | (u32::from((e.pwr_flags >> 1) & 1) << 8);
            // `_nv016326rm` (`0xa830c2..0xa83141`): `base + 0x54` (`+0x8c`) is 1-byte
            // `bPowerPolicy` (`1` iff a valid VBIOS TGP power policy exists and
            // `pwr_policy_type != 2`), and `base + 0x55` (`+0x8d`) is `pwr_policy_type`.
            let b_power_policy = u32::from(has_pwr_policy && e.pwr_policy_type != 2);
            put(params, base + 0x48, flags_word);
            put(params, base + 0x50, u32::from(e.pwr_threshold));
            put(
                params,
                base + 0x54,
                b_power_policy | (u32::from(e.pwr_policy_type) << 8),
            );
        }
    }
    status::OK
}

/// 0x2080852a `_nv058653rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_INFO`, 1784 bytes):
/// GPU Max Operating Temp (83 C = 0x5300) and Memory Max Operating Temp (85 C = 0x5500).
#[inline(never)]
pub fn thermal_policy_info(params: &mut [u8]) -> NvStatus {
    thermal_policy_info_with_vbios(None, false, params)
}

#[inline(never)]
pub fn thermal_policy_info_for_gpu(
    gpu: &crate::rmapi::gpu::GpuFacts,
    params: &mut [u8],
) -> NvStatus {
    // Stock tests header byte 0x20 (Pmgr+0xffd), which is not read here: a total GPU power
    // policy stands for it, and limits of another policy do not.
    let has_pwr_policy = gpu.vbios_pwr_limits.is_some() && !gpu.vbios_pwr_limits_not_tgp;
    match gpu.vbios_thermal_policy {
        Some(handle) => {
            handle.with_table(|tp| thermal_policy_info_with_vbios(tp, has_pwr_policy, params))
        }
        None => thermal_policy_info_with_vbios(None, has_pwr_policy, params),
    }
}

#[inline(never)]
fn thermal_policy_info_gv100(params: &mut [u8]) -> NvStatus {
    if params.len() < 1784 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 28] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x10, 0x1ffff),
        (0x14, 0x1000_0001),
        (0x38, 0x4),
        (0x40, 0x5300), // GPU max operating 83 C
        (0x44, 0x5300),
        (0x48, 0x5300),
        (0x50, 0xff),
        (0x54, 0x1),
        (0x60, 0xff),
        (0x64, 0x1),
        (0x70, 0xff),
        (0x74, 0x1),
        (0x88, 0x1388),
        (0xa4, 0x1c04),
        (0xac, 0x5500), // Memory max operating 85 C
        (0xb0, 0x5500),
        (0xb4, 0x5500),
        (0xbc, 0xff),
        (0xc0, 0x1),
        (0xcc, 0xff),
        (0xd0, 0x1),
        (0xdc, 0xff),
        (0xe0, 0x1),
        (0xf4, 0x1388),
        (0x0c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080852c `_nv058652rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_CONTROL`, 1440 bytes), backed
/// by a decoded VBIOS Thermal Policy Table when present (`None` keeps the GV100 baseline).
#[inline(never)]
pub fn thermal_policy_control_with_vbios(
    policy: Option<&VbiosThermalPolicy>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(tp) = policy else {
        return thermal_policy_control_gv100(params);
    };
    let req4 = get(params, 0x04);
    let req8 = get(params, 0x08);
    let req_mask = if req4 != 0 { req4 } else { req8 };
    if (req_mask & tp.policy_mask) != req_mask {
        return status::INVALID_ARGUMENT;
    }
    zero_slice(params);
    put(params, 0x00, 0xff);
    put(params, 0x04, req_mask);
    put(params, 0x08, req_mask);
    for off in (0x0c..=0x1c).step_by(4) {
        put(params, off, 0xff00);
    }
    for (i, e) in tp.entries.iter().enumerate() {
        if (req_mask & (1u32 << i)) == 0 {
            continue;
        }
        let base = 0x20 + i * 0x58;
        put(params, base, u32::from(e.policy_type));
        let rated = i32::from(e.limit_rated_raw);
        put(params, base + 0x04, (rated << 3) as u32);
        put(params, base + 0x0c, u32::from(e.sampling_period_ms));
        if matches!(e.policy_type, 1 | 2 | 4 | 7) {
            put(params, base + 0x3c, 0xffff_0103);
            put(
                params,
                base + 0x40,
                (((rated << 3).saturating_sub(8)) & 0xffff) as u32 | 0x4_0000,
            );
            for (k, &delta) in e.dtc_deltas_raw.iter().enumerate() {
                put(
                    params,
                    base + 0x44 + k * 4,
                    ((rated + i32::from(delta)) << 3) as u32,
                );
            }
        }
    }
    status::OK
}

/// 0x2080852c `_nv058652rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_CONTROL`, 1440 bytes).
#[inline(never)]
pub fn thermal_policy_control(params: &mut [u8]) -> NvStatus {
    thermal_policy_control_with_vbios(None, params)
}

#[inline(never)]
pub fn thermal_policy_control_for_gpu(
    gpu: &crate::rmapi::gpu::GpuFacts,
    params: &mut [u8],
) -> NvStatus {
    match gpu.vbios_thermal_policy {
        Some(handle) => handle.with_table(|tp| thermal_policy_control_with_vbios(tp, params)),
        None => thermal_policy_control_with_vbios(None, params),
    }
}

#[inline(never)]
fn thermal_policy_control_gv100(params: &mut [u8]) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x0c, 0xff00),
        (0x10, 0xff00),
        (0x14, 0xff00),
        (0x18, 0xff00),
        (0x1c, 0xff00),
        (0x20, 0x4),
        (0x24, 0x5300),
        (0x2c, 0xc8),
        (0x5c, 0xffff_0103),
        (0x60, 0x452f8),
        (0x64, 0x5400),
        (0x68, 0x5300),
        (0x6c, 0x5200),
        (0x70, 0x5000),
        (0x78, 0x4),
        (0x7c, 0x5500),
        (0x84, 0x64),
        (0xb4, 0xffff_0103),
        (0xb8, 0x454f8),
        (0xbc, 0x5600),
        (0xc0, 0x5500),
        (0xc4, 0x5400),
        (0xc8, 0x5008),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x20808536 `_nv058643rm` (`NV2080_CTRL_CMD_THERMAL_DEVICE_GET_INFO`, 1812 bytes).
#[inline(never)]
pub fn thermal_device_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1812 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 25] = [
        (0x000, 0x1),
        (0x004, 0xfa7f),
        (0x014, 0x1),
        (0x018, 0x100),
        (0x04c, 0x2),
        (0x084, 0x2),
        (0x088, 0x100),
        (0x0bc, 0x2),
        (0x0c0, 0x200),
        (0x0f4, 0x2),
        (0x0f8, 0x300),
        (0x12c, 0x2),
        (0x130, 0x400),
        (0x164, 0x2),
        (0x168, 0x500),
        (0x20c, 0x3),
        (0x27c, 0x10),
        (0x2b4, 0x10),
        (0x2b8, 0x100),
        (0x2ec, 0x10),
        (0x2f0, 0x200),
        (0x324, 0x10),
        (0x328, 0x300),
        (0x35c, 0x11),
        (0x008, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// Maximum number of thermal device entries in `NV2080_CTRL_BOARDOBJGRP_E32`.
pub const MAX_VBIOS_THERMAL_DEVICES: usize = 32;

/// One decoded VBIOS Thermal Device Table entry (`BIT 'P'` v2 slot `0x14`) used by
/// `0x20808536` (`NV2080_CTRL_CMD_THERMAL_DEVICE_GET_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosThermalDeviceEntry {
    pub dev_type: u8,
    /// Subclass payload byte at entry offset `+0x05` in `NV2080_CTRL_THERMAL_DEVICE_INFO`
    /// (`gpu_sci` flags for `0x01`, `i2c_dev_idx` for I2C classes `0x02`/`0x09`..`0x0e`,
    /// `gpc_idx` for `0x10`/`0x12`).
    pub param0: u8,
}

impl VbiosThermalDeviceEntry {
    pub const ZERO: Self = Self {
        dev_type: 0,
        param0: 0,
    };
}

/// Decoded VBIOS Thermal Device Table (`BIT 'P'` v2 slot `0x14` -> `_nv060094rm` / `_nv000264rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosThermalDevice {
    pub device_mask: u32,
    pub entries: [VbiosThermalDeviceEntry; MAX_VBIOS_THERMAL_DEVICES],
}

impl VbiosThermalDevice {
    pub const EMPTY: Self = Self {
        device_mask: 0,
        entries: [VbiosThermalDeviceEntry::ZERO; MAX_VBIOS_THERMAL_DEVICES],
    };
}

/// Resets a `VbiosThermalDevice` record to empty field-by-field without emitting `memcpy`/`memset`.
#[inline(never)]
pub fn reset_vbios_thermal_device(out: &mut VbiosThermalDevice) {
    out.device_mask = 0;
    for e in &mut out.entries {
        e.dev_type = 0;
        e.param0 = 0;
    }
}

/// Copies a `VbiosThermalDevice` record field-by-field without emitting `memcpy`/`memset`.
#[inline(never)]
pub fn copy_vbios_thermal_device(dst: &mut VbiosThermalDevice, src: &VbiosThermalDevice) {
    dst.device_mask = src.device_mask;
    for (d, s) in dst.entries.iter_mut().zip(src.entries.iter()) {
        d.dev_type = s.dev_type;
        d.param0 = s.param0;
    }
}

/// Maps a VBIOS Thermal Device Table 1.0 `class` byte (1-based index into `.rodata+0x4c4bd40`)
/// to `NV2080_CTRL_THERMAL_THERM_DEVICE_CLASS_*` (`0` = invalid/skip).
fn map_vbios_thermal_device_v10_class(vbios_class: u8) -> u8 {
    match vbios_class {
        0x01 => 0x01, // GPU -> GPU_SCI
        0x02 => 0x02, // I2C_MAX6649
        0x03 => 0x03, // GPU_GPC_COMBINED
        0x04 => 0x04, // ADM1032
        0x05 => 0x05, // ADT7461
        0x20 => 0x06,
        0x21 => 0x07,
        0x40 => 0x08,
        0x41 => 0x09, // I2C_TMP411
        0x42 => 0x0a,
        0x43 => 0x0b,
        0x44 => 0x0c,
        0x45 => 0x0d,
        0x46 => 0x0e,
        0x60 => 0x0f,
        0x70 => 0x10, // GPU_GPC_SCI
        0x71 => 0x11, // HBM2_COMBINED / HBM2_SITE
        0x72 => 0x12,
        0x73 => 0x13,
        _ => 0,
    }
}

/// Decodes the VBIOS Thermal Device Table 1.0 from PROM (`BIT 'P'` v2 slot `0x14`) into `out`.
///
/// Matches stock 580.178.04 (`_nv060094rm` / `_nv000264rm` / `_nv013051rm` / `_nv059431rm`):
/// returns `true` when `BIT 'P'` v2 reaches slot `0x14` and either `slot 0x14 == 0` (empty table,
/// `_nv000264rm` returns `0x56` treated as empty `device_mask = 0` by `_nv059436rm`) or a valid
/// v1.0 table is decoded; returns `false` on missing `'P'` token, unsupported table versions
/// (such as v2.0), invalid headers, or out-of-window pointers so callers keep fallback behavior.
#[inline(never)]
pub fn read_prom_vbios_thermal_device_into(
    mut rd32: impl FnMut(u64) -> u32,
    out: &mut VbiosThermalDevice,
) -> bool {
    const THERMAL_DEVICE_TOKEN_SLOT: u32 = 0x14;
    const MIN_TOKEN_BYTES: u32 = THERMAL_DEVICE_TOKEN_SLOT + 4;

    let Some((dptr, image0_end, expansion_delta)) =
        prom_bit_perf_v2_token(&mut rd32, MIN_TOKEN_BYTES)
    else {
        return false;
    };

    let raw = prom_u32(&mut rd32, dptr + THERMAL_DEVICE_TOKEN_SLOT);
    if raw == 0 {
        reset_vbios_thermal_device(out);
        return true;
    }

    let Some(ptr) = adjust_prom_ptr(raw, image0_end, expansion_delta) else {
        return false;
    };
    if PROM_BYTES - ptr < 4 {
        return false;
    }

    // `_nv060166rm` reads header version byte masked with 0xf0; only v1.0 (0x10) uses `_nv013051rm`.
    let version = prom_u8(&mut rd32, ptr);
    if (version & 0xf0) != 0x10 {
        return false;
    }
    let header_size = u32::from(prom_u8(&mut rd32, ptr + 1));
    if header_size < 4 || header_size > PROM_BYTES - ptr {
        return false;
    }
    let raw_entry_size = u32::from(prom_u8(&mut rd32, ptr + 2));
    let entry_count = u32::from(prom_u8(&mut rd32, ptr + 3));
    if entry_count as usize > MAX_VBIOS_THERMAL_DEVICES {
        return false;
    }
    let entry_stride = raw_entry_size.max(3);
    let Some(entries_bytes) = entry_count.checked_mul(entry_stride) else {
        return false;
    };
    if entries_bytes > PROM_BYTES - ptr - header_size {
        return false;
    }

    reset_vbios_thermal_device(out);
    for idx in 0..entry_count {
        let eoff = ptr + header_size + idx * entry_stride;
        let vbios_class = prom_u8(&mut rd32, eoff);
        let rm_class = map_vbios_thermal_device_v10_class(vbios_class);
        if rm_class == 0 {
            continue;
        }
        // Reject classes refused with 0x40 in `_nv013051rm` / `_nv059431rm` (`0x06..0x08`, `0x0a`, `0x0f`).
        let param0 = match rm_class {
            0x01 => {
                // `_nv013051rm` reads bit 0 of param0 (`flags`) when `entry_size > 3` into
                // `GPU_SCI+0xe8` (`+0x05` in `0x20808536`). With `entry_size == 3` (Tesla P4
                // `01 00 00`), stock `580.178.04` reports `0x01` at `+0x05` (matching GV100).
                if raw_entry_size > 3 {
                    prom_u8(&mut rd32, eoff + 1) & 1
                } else {
                    1
                }
            }
            0x02 | 0x09 | 0x0b..=0x0e | 0x10 | 0x12 => prom_u8(&mut rd32, eoff + 1),
            0x03 | 0x04 | 0x05 | 0x11 | 0x13 => 0,
            _ => return false,
        };
        out.device_mask |= 1u32 << idx;
        out.entries[idx as usize] = VbiosThermalDeviceEntry {
            dev_type: rm_class,
            param0,
        };
    }
    true
}

/// 0x20808536 `_nv058643rm` (`NV2080_CTRL_CMD_THERMAL_DEVICE_GET_INFO`, 1812 bytes) served from
/// a decoded VBIOS Thermal Device Table when available, else [`thermal_device_info`].
#[inline(never)]
pub fn thermal_device_info_with_vbios(
    vbios: Option<&VbiosThermalDevice>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1812 {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(vbios) = vbios else {
        return thermal_device_info(params);
    };
    zero_slice(params);
    put(params, 0x000, 0x1);
    put(params, 0x004, vbios.device_mask);
    for (idx, entry) in vbios.entries.iter().enumerate() {
        if (vbios.device_mask & (1u32 << idx)) == 0 {
            continue;
        }
        let base = 0x014 + idx * 0x038;
        params[base] = entry.dev_type;
        params[base + 5] = entry.param0;
    }
    status::OK
}

/// 0x2080853a `_nv058638rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_INFO`, 1456 bytes).
#[inline(never)]
pub fn thermal_channel_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1456 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    // Expose channels 0 (GPU_AVG), 1 (GPU_MAX), and 28 (0x1c = Memory HBM2).
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0x1),
        (0x004, 0x1000_0003), // channels 0, 1, 28
        (0x024, 0x1cff_0100), // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD=0xff, MEMORY=28
        (0x028, 0xff),
        // Channel 0 (GPU_AVG)
        (0x030, 0x1),
        (0x034, 0x1),
        (0x038, 0xffff_d800),
        (0x03c, 0x9600),
        (0x040, 0x1),
        (0x044, 0x100),
        (0x050, 0x00c1_0000),
        (0x054, 0x500),
        // Channel 1 (GPU_MAX)
        (0x05c, 0x101),
        (0x060, 0x1),
        (0x064, 0xffff_d800),
        (0x068, 0x9600),
        (0x06c, 0x1),
        (0x070, 0x100),
        (0x07c, 0x1_0000),
        (0x080, 0x600),
        // Channel 28 (0x1c = MEMORY HBM2)
        (0x500, 0x0001_0301),
        (0x504, 0x1),
        (0x50c, 0x7f00),
        (0x514, 0x100),
        (0x520, 0x00c0_0000),
        (0x524, 0xf),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080853a on GP100 (Tesla P100): the GPU_AVG and GPU_MAX channels of the GV100 answer
/// without its memory channel. Stock 580.178.04 shows "Memory Current Temp" N/A on a Tesla
/// P100, whose VBIOS thermal channel table names no memory channel (header byte 7 = 0xff)
/// [O]. This driver has no memory temperature source on GP100 either: the channel status
/// copies the GPU temperature into every channel, so a memory channel would show the GPU
/// temperature as "Memory Current Temp".
#[inline(never)]
pub fn thermal_channel_info_gp100(params: &mut [u8]) -> NvStatus {
    let rc = thermal_channel_info(params);
    if rc != status::OK {
        return rc;
    }
    put(params, 0x004, 0x0000_0003); // channels 0, 1
    put(params, 0x024, 0xffff_0100); // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD/MEMORY=0xff
    for offset in (0x500..0x528).step_by(4) {
        put(params, offset, 0);
    }
    status::OK
}

/// 0x20808542 `_nv058650rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` / event stats, 504 bytes).
#[inline(never)]
pub fn thermal_event_stats(params: &mut [u8]) -> NvStatus {
    if params.len() < 504 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0, 0x00cc_3404);
    status::OK
}

/// 0x20802087 `_nv058428rm` -> `_nv014883rm` (`NV2080_CTRL_CMD_PERF_GET_VID_ENG_PERFMON_SAMPLE`,
/// 12 bytes) on a GPU without GSP-RM: engine type, busy percentage, sampling period.
/// stock divergence SD-156: no value before the first sample, and a period of 1 s.
#[inline(never)]
pub fn perf_video_engine_sample(gpu: &crate::rmapi::gpu::GpuFacts, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let measured = gpu.gv100_gr_static_info_loaded;
    let (busy, period_us) = match get(params, 0) {
        1 | 2 if !gpu.is_gv100() => {
            // `channel::Table::object_alloc` creates no video engine object on these GPUs, so
            // nothing can use the engines.
            (Some(0), 166_667)
        }
        engine @ (1 | 2) => {
            let video = gpu.live_video_util;
            let busy = if engine == 1 {
                video.encoder
            } else {
                video.decoder
            };
            (
                busy.filter(|_| measured),
                crate::gpu::pmu_pmgr::IDLE_SAMPLE_PERIOD_US,
            )
        }
        // NVJPG and NVOFA: stock has no counter for them on these GPUs.
        3 | 4 => (None, 0),
        _ => return status::INVALID_ARGUMENT,
    };
    let Some(busy) = busy else {
        return status::NOT_SUPPORTED;
    };
    put(params, 4, busy);
    put(params, 8, period_us);
    status::OK
}

/// 0x2080a014 `_nv058406rm` (`NV2080_CTRL_CMD_PERF_GET_PERF_DECREASE_INFO`, 12 bytes).
#[inline(never)]
pub fn perf_get_perf_decrease_info_a014(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 4, 0x4);
    status::OK
}

/// 0x2080853b `_nv058639rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_STATUS`, 1832 bytes).
#[inline(never)]
pub fn thermal_channel_status(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1832 {
        return status::INVALID_PARAM_STRUCT;
    }
    if temp_celsius <= 0 {
        return status::NOT_SUPPORTED;
    }
    let req_mask = get(params, 4);
    zero_slice(params);
    put(params, 0, 0x1);
    put(params, 4, req_mask);
    let temp_fxp = (temp_celsius as u32) << 8;
    for ch in 0..32usize {
        if (req_mask & (1u32 << ch)) != 0 {
            let base = 0x28 + ch * 0x38;
            if base + 8 <= params.len() {
                put(params, base, 0x1); // valid
                put(params, base + 4, temp_fxp);
            }
        }
    }
    status::OK
}

/// 0x2080a080 `_nv058498rm` (`NV2080_CTRL_CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS`,
/// 52 bytes): GV100 supported mask with zero active throttle reasons.
#[inline(never)]
pub fn perf_current_clocks_throttle_reasons(params: &mut [u8]) -> NvStatus {
    if params.len() < 52 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 5] = [
        (0x00, 0xff),
        (0x04, 0x3f),
        (0x08, 0x20),
        (0x0c, 0x3f),
        (0x10, 0x3f),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a081 `_nv058499rm` (`NV2080_CTRL_CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS`,
/// 1872 bytes): the active reasons (`GpuFacts::clock_reasons`) and GV100 counters (all 0: stock
/// divergence SD-136).
#[inline(never)]
pub fn perf_clocks_throttle_reasons_counters(active: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1872 {
        return status::INVALID_PARAM_STRUCT;
    }
    let req_mask = get(params, 0xc);
    let mask = if req_mask != 0 { req_mask } else { 0x3f };
    zero_slice(params);
    put(params, 0x00, 0xff);
    put(params, 0x04, 0x3f);
    put(params, 0x08, 0x20);
    put(params, 0x0c, mask);
    put(params, 0x10, 0x1000_0000); // non-zero timestamp_lo
    put(params, 0x14, 0x0000_0001); // timestamp_hi
    put(params, 0x4c, active);
    status::OK
}

/// 0x2080a618 `_nv058593rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes):
/// GV100-SXM2-32GB power policy info (Min=150W, Default=300W, Max=300W).
#[inline(never)]
pub fn pmgr_pwr_policy_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 8620 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 59] = [
        (0x0000, 0x130),
        (0x0004, 0x8013),
        (0x0008, 0x8001),
        (0x0010, 0x12),
        (0x0028, 0x00ff_ff04),
        (0x002c, 0x14),
        (0x0030, 0x0014_0014),
        (0x0034, 0x32),
        (0x0038, 0x1),
        (0x0044, 0xffff_04ff),
        (0x0048, 0xffff_ff0f),
        (0x004c, 0xffff_ffff),
        (0x0050, 0xffff_ffff),
        (0x0054, 0x00ff_ffff),
        (0x0058, 0x30),
        (0x005c, 0x10b),
        (0x0060, 0x11170),
        (0x0064, 0x4c_4f28),
        (0x0068, 0x4c_4f28),
        (0x006c, 0xffff_ffff),
        (0x0070, 0xffff_ffff),
        (0x0074, 0xffff_ffff),
        (0x0088, 0x00ff_0000),
        (0x008c, 0x0001_0001),
        (0x0090, 0xffff),
        (0x0130, 0x1),
        (0x013c, 0x30),
        (0x0140, 0x703),
        (0x0144, 0x1),
        (0x0148, 0xf_4628),
        (0x014c, 0xf_4628),
        (0x0150, 0xffff_ffff),
        (0x0154, 0xffff_ffff),
        (0x0158, 0xffff_ffff),
        (0x0164, 0x1_0000),
        (0x0214, 0x1),
        (0x03e8, 0x30),
        (0x03ec, 0x3),
        (0x03f0, 0x249f0), // 150,000 mW (Min Power Limit)
        (0x03f4, 0x493e0), // 300,000 mW (Default Power Limit)
        (0x03f8, 0x493e0), // 300,000 mW (Max Power Limit)
        (0x03fc, 0xffff_ffff),
        (0x0400, 0xffff_ffff),
        (0x0404, 0xffff_ffff),
        (0x04c0, 0x1),
        (0x0db4, 0x30),
        (0x0db8, 0x10b),
        (0x0dbc, 0x1),
        (0x0dc0, 0x4c_4f28),
        (0x0dc4, 0x4c_4f28),
        (0x0dc8, 0xffff_ffff),
        (0x0dcc, 0xffff_ffff),
        (0x0dd0, 0xffff_ffff),
        (0x0de4, 0x00ff_0001),
        (0x0de8, 0x0001_0001),
        (0x0dec, 0xffff),
        (0x0e8c, 0x1),
        (0x1cd8, 0x3),
        (0x217c, 0x7fff_ffff),
    ];
    apply_words(params, &WORDS);
    put(params, 0x1ce0, 0x1000_0000);
    put(params, 0x1d00, 0x100);
    put(params, 0x1d04, 0x1000_0000);
    put(params, 0x215c, 0xff);
    put(params, 0x2164, 0xff);
    put(params, 0x216c, 0xff);
    put(params, 0x2174, 0xff);
    status::OK
}

/// 0x2080a612 `_nv058589rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO`, 11680 bytes).
#[inline(never)]
pub fn pmgr_pwr_monitor_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 11680 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 22] = [
        (0x0000, 0x1),
        (0x0008, 0x83),
        (0x000c, 0x1),
        (0x0010, 0xffff_ff00),
        (0x0014, 0x00ff_ffff),
        (0x0018, 0x64),
        (0x001c, 0xf503),
        (0x0028, 0x1000),
        (0x0034, 0x1000),
        (0x0038, 0xfa),
        (0x0158, 0x103),
        (0x0164, 0x1000),
        (0x0170, 0x1000),
        (0x0178, 0x600),
        (0x08c0, 0xf101),
        (0x08cc, 0x1000),
        (0x08d8, 0x1000),
        (0x08e0, 0x6_0500),
        (0x279c, 0x60),
        (0x2890, 0x100),
        (0x2898, 0xffff_f000),
        (0x28c8, 0x1000),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a613 `_nv058590rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`, 16916 bytes):
/// Reports live V100-SXM2-32GB board power draw in milliwatts.
#[inline(never)]
pub fn pmgr_pwr_monitor_status_with_mw(power_mw: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 16916 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0xff),
        (0x004, 0x83),
        (0x008, 0x9a4c), // 39,500 mW totalGpuPowermW
        (0x00c, 0x303),
        (0x010, 0x9a4c),
        (0x014, 0xc8a),
        (0x018, 0xbb_8000),
        (0x01c, 0x3a65),
        (0x024, 0x9a4c),
        (0x028, 0xc8a),
        (0x02c, 0xbb_8000),
        (0x030, 0x3a65),
        (0x038, 0xeade_57e0),
        (0x03c, 0x18eb_7fc7),
        (0x210, 0x303),
        (0x214, 0x8fd6),
        (0x218, 0xbfc8),
        (0x21c, 0xb_71b0),
        (0x220, 0x3604),
        (0x228, 0x8fd6),
        (0x22c, 0xbfc8),
        (0x230, 0xb_71b0),
        (0x234, 0x3604),
        (0xe28, 0x101),
        (0xe2c, 0xa3e),
        (0xe38, 0x455),
    ];
    apply_words(params, &WORDS);
    if power_mw == 0 {
        return status::NOT_SUPPORTED;
    }
    put(params, 0x008, power_mw);
    put(params, 0x010, power_mw);
    put(params, 0x024, power_mw);
    status::OK
}

/// 0x2080a613 with default 39.50 W idle fallback.
#[inline(never)]
pub fn pmgr_pwr_monitor_status(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_monitor_status_with_mw(39_500, params)
}

pub const PMGR_PWR_LIMIT_MIN_MW: u32 = 150_000;
pub const PMGR_PWR_LIMIT_DEFAULT_MW: u32 = 300_000;
pub const PMGR_PWR_LIMIT_MAX_MW: u32 = 300_000;

/// Power policy envelope in milliwatts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwrLimits {
    pub min_mw: u32,
    pub default_mw: u32,
    pub max_mw: u32,
}

impl PwrLimits {
    /// A usable envelope: a nonzero minimum and `min <= default <= max`.
    pub const fn is_ordered(&self) -> bool {
        self.min_mw != 0 && self.min_mw <= self.default_mw && self.default_mw <= self.max_mw
    }

    /// The limit that follows `current` into this envelope: the envelope's default when `keep_default` (no
    /// operator override was set), otherwise `current` clamped to `[min, max]`.
    pub const fn retarget(&self, current: u32, keep_default: bool) -> u32 {
        if keep_default {
            self.default_mw
        } else if current < self.min_mw {
            self.min_mw
        } else if current > self.max_mw {
            self.max_mw
        } else {
            current
        }
    }
}

pub const GV100_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: PMGR_PWR_LIMIT_MIN_MW,
    default_mw: PMGR_PWR_LIMIT_DEFAULT_MW,
    max_mw: PMGR_PWR_LIMIT_MAX_MW,
};

/// Xavier nvpmodel default (`MODE_15W`) power budget in mW.
const GV11B_PWR_DEFAULT_MW: u32 = 15_000;

/// Tegra194 Jetson AGX Xavier (`GV11B`) SoC power envelope: bounds come from the
/// `gv11b_dvfs` module envelope, the default is the 15 W nvpmodel mode.
pub const GV11B_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MIN_MW,
    default_mw: GV11B_PWR_DEFAULT_MW,
    max_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MAX_MW,
};

/// `PMC_BOOT_0` architecture / implementation of Tegra194 `GV11B`.
const GV11B_ARCH: u32 = 0x150;
const GV11B_IMPL: u32 = 0xb;

/// True when `[arch, imp, rev]` identifies Tegra194 `GV11B`.
const fn is_gv11b_arch(arch: [u32; 3]) -> bool {
    arch[0] == GV11B_ARCH && arch[1] == GV11B_IMPL
}

/// Returns the power policy envelope for `[arch, imp, rev]`.
pub const fn pwr_limits_for_arch(arch: [u32; 3]) -> PwrLimits {
    if is_gv11b_arch(arch) {
        GV11B_PWR_LIMITS
    } else {
        GV100_PWR_LIMITS
    }
}

/// Tesla P100 PCIe 16 GB (`GP100`, 10de:15f8) board envelope: min 125 W, default and max
/// 250 W, as stock 580.178.04 reports on that board [O]. Stored and reported only: nothing
/// under this driver enforces a power limit on GP100.
pub const GP100_PCIE_16GB_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 125_000,
    default_mw: 250_000,
    max_mw: 250_000,
};

/// Tesla V100 PCIe 16 GB (`10de:1db4`) and 32 GB (`10de:1db6`) fallback board envelope:
/// min 100 W, default and max 250 W, matching stock 580.178.04 VBIOS `PWR_POLICY` [O].
/// Used when VBIOS `PWR_POLICY` has not been captured (offline tests or without PROM read).
pub const GV100_PCIE_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 100_000,
    default_mw: 250_000,
    max_mw: 250_000,
};

/// Quadro RTX 6000 (`TU102GL`, `10de:1e30`) fallback board envelope: min 100 W,
/// default and max 260 W, as stock 580.178.04 `nvidia-smi -q` reports on that board [T].
/// Used when VBIOS `PWR_POLICY` has not been captured (offline tests or without PROM read).
pub const TU102_QUADRO_RTX_6000_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 100_000,
    default_mw: 260_000,
    max_mw: 260_000,
};

/// GeForce GTX 1080 Ti (`GP102`, `10de:1b06`) fallback board envelope: min 125 W,
/// default 250 W, max 300 W, observed via stock 580.178.04 `nvidia-smi -q -d POWER`
/// (`Min Power Limit: 125.00 W`, `Default Power Limit: 250.00 W`,
/// `Max Power Limit: 300.00 W`, EVGA GTX 1080 Ti VBIOS `86.02.39.00.90`,
/// Power Policy v3.0 `tgpPolicyIdx = 2`) [O].
/// Used only when VBIOS `PWR_POLICY` has not been captured (offline tests or without PROM read);
/// live hardware loads VBIOS limits via `read_prom_vbios_pwr_limits`, matching stock behavior.
pub const GP102_GTX_1080_TI_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 125_000,
    default_mw: 250_000,
    max_mw: 300_000,
};

/// Returns the fallback power policy envelope for `[arch, imp, rev]` and the PCI
/// device/vendor word when VBIOS `PWR_POLICY` limits have not been loaded.
pub const fn pwr_limits_for_board(arch: [u32; 3], pci_device_id: u32) -> PwrLimits {
    let dev = pci_device_id >> 16;
    if arch[0] == 0x130 && arch[1] == 0 && dev == 0x15f8 {
        GP100_PCIE_16GB_PWR_LIMITS
    } else if arch[0] == 0x130 && arch[1] == 2 && dev == 0x1b06 {
        GP102_GTX_1080_TI_PWR_LIMITS
    } else if arch[0] == 0x140 && arch[1] == 0 && matches!(dev, 0x1db4 | 0x1db6) {
        GV100_PCIE_PWR_LIMITS
    } else if arch[0] == 0x160 && dev == 0x1e30 {
        TU102_QUADRO_RTX_6000_PWR_LIMITS
    } else {
        pwr_limits_for_arch(arch)
    }
}

/// Architecture-aware `0x2080a618` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_info_for_limits(limits: PwrLimits, params: &mut [u8]) -> NvStatus {
    let st = pmgr_pwr_policy_info(params);
    if st == status::OK {
        put(params, 0x03f0, limits.min_mw);
        put(params, 0x03f4, limits.default_mw);
        put(params, 0x03f8, limits.max_mw);
    }
    st
}

/// The power policy controls on a board whose VBIOS names no limit, see
/// [`try_read_prom_vbios_no_pwr_limit`]. `0x2080a618` has no policy and 0xff in each index, so
/// NVML reports the limits as not supported. The limit controls find no policy at any index.
/// stock divergence SD-163: stock's `0x2080a618` still lists the policies of a table without an index.
#[inline(never)]
pub fn pmgr_pwr_policy_without_limit(cmd: u32, params: &mut [u8]) -> NvStatus {
    use crate::rmapi::gpu as c;
    let size = match cmd {
        c::CMD_PMGR_PWR_POLICY_GET_INFO => 8620,
        c::CMD_PMGR_PWR_POLICY_GET_CONTROL => 4432,
        c::CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET => 8,
        _ => 12,
    };
    if params.len() < size {
        return status::INVALID_PARAM_STRUCT;
    }
    match cmd {
        c::CMD_PMGR_PWR_POLICY_GET_INFO => {
            zero_slice(params);
            for off in [0x28, 0x54] {
                put(params, off, 0x00ff_ffff);
            }
            for off in [0x44, 0x48, 0x4c, 0x50] {
                put(params, off, u32::MAX);
            }
            for off in [0x215c, 0x2164, 0x216c, 0x2174] {
                put(params, off, 0xff);
            }
            put(params, 0x217c, 0x7fff_ffff);
            status::OK
        }
        c::CMD_PMGR_PWR_POLICY_GET_CONTROL => {
            zero_slice(params);
            put(params, 0x0c, 0xff);
            status::OK
        }
        _ => status::NOT_SUPPORTED,
    }
}

/// Architecture-aware `0x2080e61e` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set_for_limits(
    limits: PwrLimits,
    limit_mw_slot: &mut u32,
    params: &mut [u8],
) -> NvStatus {
    let mut request_mw = 0;
    pmgr_pwr_policy_limit_arb_input_set_for_limits_with_request(
        limits,
        limit_mw_slot,
        &mut request_mw,
        params,
    )
}

/// `0x2080e61e` with the accepted operator request kept apart from the effective cap.
/// Reset (`0xffffffff`) clears the request intent; an explicit request equal to the current
/// default remains an override so a later envelope change preserves it.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set_for_limits_with_request(
    limits: PwrLimits,
    limit_mw_slot: &mut u32,
    request_mw_slot: &mut u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let policy_idx = params[0];
    let client_idx = params[1];
    if policy_idx > 0x12 {
        return status::NOT_SUPPORTED;
    }
    let req_mw = get(params, 4);
    if req_mw == 0xffff_ffff && client_idx != 0xfe {
        *request_mw_slot = 0;
        *limit_mw_slot = limits.default_mw;
        return status::OK;
    }
    if !(limits.min_mw..=limits.max_mw).contains(&req_mw) {
        return status::INVALID_ARGUMENT;
    }
    *request_mw_slot = req_mw;
    *limit_mw_slot = req_mw;
    status::OK
}

/// 0x2080e61e `_nv058597rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`,
/// 12 bytes): validates policy index (`<= 0x12`), client index, and `[min, max]` mW bounds
/// (or `0xffff_ffff` reset when `client_idx != 0xfe`) and updates `limit_mw_slot`.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set(limit_mw_slot: &mut u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_set_for_limits(GV100_PWR_LIMITS, limit_mw_slot, params)
}

/// Wire size of `0x2080e0af` (`_nv058436rm`, `NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`):
/// 8-byte header (`numLimits`, `flags`) + 256 × 316-byte (`0x13c`) limit entries.
pub const PERF_LIMITS_SET_STATUS_V2_SIZE: usize = 80_904;
const PERF_LIMITS_SET_STATUS_V2_MAX_LIMITS: u32 = 0xff;
pub const PERF_LIMIT_ENTRY_STRIDE: usize = 0x13c;
/// `NV2080_CTRL_PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX` (`nvidia-smi -lgc` / `-rgc`, 580.178.04).
pub const PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX: u32 = 0x76;
/// `NV2080_CTRL_PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN` (`nvidia-smi -lgc` / `-rgc`, 580.178.04).
pub const PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN: u32 = 0x79;
pub const PERF_LIMIT_INPUT_TYPE_DISABLED: u32 = 0;
pub const PERF_LIMIT_INPUT_TYPE_PSTATE: u32 = 1;
pub const PERF_LIMIT_INPUT_TYPE_FREQ: u32 = 2;
pub const PERF_LIMIT_INPUT_TYPE_VPSTATE: u32 = 3;
pub const PERF_LIMIT_INPUT_TYPE_VOLTAGE: u32 = 4;
pub const PERF_LIMIT_INPUT_TYPE_VPSTATE_IDX: u32 = 5;
pub const PERF_LIMIT_INPUT_TYPE_FREQ_TUPLE: u32 = 6;
/// `NV2080_CTRL_CLK_DOMAIN_GPC2CLK` bitmask used in `input.data.freq.clkDomain`.
pub const CLK_DOMAIN_GPC2CLK: u32 = 0x1;

/// `0x2080e0af` `_nv058436rm` (`NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`, 80,904 bytes):
/// parses `numLimits` (`0..=255`) and `0x13c`-byte limit records derived from 580.178.04
/// `nv-kernel.o_binary` (`0x86f220..0x86f731`) and live `nvidia-smi -lgc` / `-rgc` captures.
///
/// Updates `locked` atomically only if every recognized entry in the batch validates and the
/// resulting `(min_khz, max_khz)` pair is ordered (`min <= max`). Unrecognized `limitId`
/// entries are skipped without error, matching `_nv058436rm` (`0x86f2d4 -> 0x86f448`).
#[inline(never)]
pub fn perf_limits_set_status_v2(
    locked: &mut crate::gpu::gv100_p0_boost::LockedGpcRange,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < PERF_LIMITS_SET_STATUS_V2_SIZE {
        return status::INVALID_PARAM_STRUCT;
    }
    let num_limits = get(params, 0);
    if num_limits > PERF_LIMITS_SET_STATUS_V2_MAX_LIMITS {
        return status::INVALID_ARGUMENT;
    }
    if num_limits == 0 {
        return status::OK;
    }
    let mut next = *locked;
    let mut i = 0usize;
    while i < num_limits as usize {
        let off = 8 + i * PERF_LIMIT_ENTRY_STRIDE;
        let limit_id = get(params, off);
        let input_type = get(params, off + 4);
        let is_min = match limit_id {
            PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN => true,
            PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX => false,
            _ => {
                // `_nv058436rm` skips unrecognized limit IDs (`_nv014896rm != 0 -> 0x86f448`).
                i += 1;
                continue;
            }
        };
        match input_type {
            PERF_LIMIT_INPUT_TYPE_DISABLED => {
                if is_min {
                    next.min_khz = None;
                } else {
                    next.max_khz = None;
                }
            }
            PERF_LIMIT_INPUT_TYPE_FREQ => {
                let freq_khz = get(params, off + 0x0c);
                let clk_domain = get(params, off + 0x10);
                if clk_domain != CLK_DOMAIN_GPC2CLK {
                    return status::INVALID_ARGUMENT;
                }
                if is_min {
                    next.min_khz = Some(freq_khz);
                } else {
                    next.max_khz = Some(freq_khz);
                }
            }
            PERF_LIMIT_INPUT_TYPE_PSTATE => {
                // `_nv058436rm` rejects `point > 4` at `0x86f4fc -> 0x86f658`.
                if get(params, off + 0x10) > 4 {
                    return status::INVALID_ARGUMENT;
                }
                return status::NOT_SUPPORTED;
            }
            PERF_LIMIT_INPUT_TYPE_VPSTATE
            | PERF_LIMIT_INPUT_TYPE_VOLTAGE
            | PERF_LIMIT_INPUT_TYPE_VPSTATE_IDX
            | PERF_LIMIT_INPUT_TYPE_FREQ_TUPLE => {
                return status::NOT_SUPPORTED;
            }
            _ => return status::INVALID_ARGUMENT,
        }
        i += 1;
    }
    if let Some(max_khz) = next.max_khz {
        // Active P0 operation cannot drop below `MIN_SAFE_GPC_NDIV` (555 MHz); reject ceilings
        // that cannot be enforced under load rather than acknowledging an unenforceable ceiling.
        if max_khz
            < crate::gpu::gv100_p0_boost::ndiv_to_khz(crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV)
        {
            return status::INVALID_ARGUMENT;
        }
    }
    if let (Some(min_khz), Some(max_khz)) = (next.min_khz, next.max_khz) {
        if min_khz > max_khz {
            return status::INVALID_ARGUMENT;
        }
    }
    *locked = next;
    status::OK
}

#[inline(never)]
fn resolved_limit_mw(limit_mw: u32, default_mw: u32) -> u32 {
    if limit_mw == 0 {
        default_mw
    } else {
        limit_mw
    }
}

/// Architecture-aware `0x2080a61d` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61d `_nv058596rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`,
/// 12 bytes): returns the active arbitrated input limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61d with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61f `_nv058598rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`,
/// 8 bytes): returns the active power policy limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61f with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61a` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`).
#[inline(never)]
pub fn pmgr_pwr_policy_control_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 4432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mask = get(params, 0x10);
    zero_slice(params);
    put(params, 0x0c, 0xff);
    put(params, 0x10, if mask != 0 { mask } else { 0x10 });
    put(params, 0x204, 0x3);
    put(
        params,
        0x208,
        resolved_limit_mw(limit_mw, limits.default_mw),
    );
    status::OK
}

/// 0x2080a61a `_nv058592rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`, 4432 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_control_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61a with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_control(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// 0x2080a0a7 `_nv058503rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_INFO`, 14988 bytes):
/// GV100-SXM2-32GB P0 clock ranges (Graphics max 1530 MHz, Memory 877 MHz, Video 1372 MHz).
#[inline(never)]
pub fn perf_pstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 72] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x588, 0x3),
        (0x58c, 0x1),
        (0x590, 0x480),
        (0x594, 0x3_ff00),
        (0x598, 0xffff_0000),
        (0x59c, 0x5),
        (0x5a0, 0x2_0f58), // GPCCLK min 135 MHz
        (0x5a4, 0x2_0f58),
        (0x5a8, 0x17_5890), // GPCCLK max 1530 MHz
        (0x5ac, 0x17_5890),
        (0x5b0, 0x8_77f8),
        (0x5b4, 0x8_77f8),
        (0x5b8, 0x6),
        (0x5bc, 0x8_77f8),
        (0x5c0, 0x8_77f8),
        (0x5c4, 0x16_1458),
        (0x5c8, 0x16_1458),
        (0x5cc, 0x8_77f8),
        (0x5d0, 0x8_77f8),
        (0x5d4, 0x5),
        (0x5d8, 0xd_61c8), // MCLK 877 MHz
        (0x5dc, 0xd_61c8),
        (0x5e0, 0xd_61c8),
        (0x5e4, 0xd_61c8),
        (0x5e8, 0xd_61c8),
        (0x5ec, 0xd_61c8),
        (0x5f0, 0x6),
        (0x5f4, 0x8_77f8),
        (0x5f8, 0x8_77f8),
        (0x5fc, 0x15_9f28),
        (0x600, 0x15_9f28),
        (0x604, 0x8_77f8),
        (0x608, 0x8_77f8),
        (0x60c, 0x6),
        (0x610, 0x8_3d60),
        (0x614, 0x8_3d60),
        (0x618, 0x8_3d60),
        (0x61c, 0x8_3d60),
        (0x620, 0x8_3d60),
        (0x624, 0x8_3d60),
        (0x628, 0x6),
        (0x62c, 0x8_77f8),
        (0x630, 0x8_77f8),
        (0x634, 0x14_ef60), // NVDCLK / Video max 1372 MHz
        (0x638, 0x14_ef60),
        (0x63c, 0x8_77f8),
        (0x640, 0x8_77f8),
        (0x644, 0x3),
        (0x648, 0x8_3d60),
        (0x64c, 0x8_3d60),
        (0x650, 0x8_3d60),
        (0x654, 0x8_3d60),
        (0x658, 0x8_3d60),
        (0x65c, 0x8_3d60),
        (0x660, 0x5),
        (0x664, 0xc_5c10),
        (0x668, 0xc_5c10),
        (0x66c, 0xc_5c10),
        (0x670, 0xc_5c10),
        (0x674, 0xc_5c10),
        (0x678, 0xc_5c10),
        (0x67c, 0x3),
        (0x680, 0x3),
        (0x684, 0x3),
        (0x688, 0x3),
        (0x68c, 0x3),
        (0x690, 0x3),
        (0x694, 0x3),
        (0x698, 0x3),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a0a8 `_nv058504rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_STATUS`, 19724 bytes).
#[inline(never)]
pub fn perf_pstates_status(params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x744, 0x303),
        (0x74c, 0x5),
        (0x750, 0x2_0f58),
        (0x754, 0x2_0f58),
        (0x758, 0x17_5890), // 1530 MHz
        (0x75c, 0x17_5890),
        (0x760, 0x8_77f8),
        (0x764, 0x8_77f8),
        (0x768, 0x6),
        (0x76c, 0x8_77f8),
        (0x770, 0x8_77f8),
        (0x774, 0x16_1458),
        (0x778, 0x16_1458),
        (0x77c, 0x8_77f8),
        (0x780, 0x8_77f8),
        (0x784, 0x5),
        (0x788, 0xd_61c8), // 877 MHz
        (0x78c, 0xd_61c8),
        (0x790, 0xd_61c8),
        (0x794, 0xd_61c8),
        (0x798, 0xd_61c8),
        (0x79c, 0xd_61c8),
        (0x7a0, 0x6),
        (0x7a4, 0x8_77f8),
        (0x7a8, 0x8_77f8),
        (0x7ac, 0x15_9f28),
        (0x7b0, 0x15_9f28),
        (0x7b4, 0x8_77f8),
        (0x7b8, 0x8_77f8),
        (0x7bc, 0x6),
        (0x7c0, 0x8_3d60),
        (0x7c4, 0x8_3d60),
        (0x7c8, 0x8_3d60),
        (0x7cc, 0x8_3d60),
        (0x7d0, 0x8_3d60),
        (0x7d4, 0x8_3d60),
        (0x7d8, 0x6),
        (0x7dc, 0x8_77f8),
        (0x7e0, 0x8_77f8),
        (0x7e4, 0x14_ef60), // 1372 MHz
        (0x7e8, 0x14_ef60),
        (0x7ec, 0x8_77f8),
        (0x7f0, 0x8_77f8),
        (0x7f4, 0x3),
        (0x7f8, 0x8_3d60),
        (0x800, 0x8_3d60),
        (0x808, 0x8_3d60),
        (0x810, 0x5),
        (0x814, 0xc_5c10),
        (0x818, 0xc_5c10),
        (0x81c, 0xc_5c10),
        (0x820, 0xc_5c10),
        (0x824, 0xc_5c10),
        (0x828, 0xc_5c10),
        (0x82c, 0x3),
        (0x830, 0x3),
        (0x838, 0x3),
        (0x840, 0x3),
        (0x848, 0x3),
        (0x00c, 0x0),
        (0x010, 0x0),
        (0x014, 0x0),
        (0x018, 0x0),
        (0x01c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x20809019 `_nv057530rm` (`NV2080_CTRL_CMD_CLK_CLK_DOMAINS_GET_INFO`, 10800 bytes).
#[inline(never)]
pub fn clk_domains_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0xff),
        (0x004, 0x3ff),
        (0x008, 0x331),
        (0x00c, 0x38_007f),
        (0x010, 0x3c_0037),
        (0x014, 0x38_0037),
        (0x018, 0x85),
        (0x01c, 0x5),
        (0x024, 0x3e8),
        (0x028, 0xffff_0000),
        (0x030, 0x1_0505),
        (0x034, 0x1),
        (0x038, 0x3f),
        (0x03c, 0x1),
        (0x048, 0x1),
        (0x04c, 0x404),
        (0x060, 0x101),
        (0x068, 0x2a),
        (0x180, 0x1_0606),
        (0x184, 0x2),
        (0x18c, 0xffff_ffff),
        (0x190, 0xff00),
        (0x198, 0x1),
        (0x19c, 0x808),
        (0x1b0, 0x202),
        (0x2d0, 0x505),
        (0x2d4, 0x10),
        (0x2dc, 0x4),
        (0x2e0, 0x100),
        (0x2e8, 0x1),
        (0x2ec, 0x303),
        (0x300, 0xff03),
        (0x420, 0x1_0606),
        (0x424, 0x4),
        (0x42c, 0xffff_ffff),
        (0x430, 0xff00),
        (0x438, 0x1),
        (0x43c, 0x909),
        (0x450, 0x404),
        (0x570, 0x606),
        (0x574, 0x8),
        (0x57c, 0xffff_ffff),
        (0x580, 0xff00),
        (0x588, 0x1),
        (0x58c, 0x705),
        (0x5a0, 0xff05),
        (0x5a4, 0x700),
        (0x6c0, 0x1_0606),
        (0x6c4, 0x10_0000),
        (0x6cc, 0xffff_ffff),
        (0x6d0, 0xff00),
        (0x6d8, 0x1),
        (0x6dc, 0xa0a),
        (0x6f0, 0x606),
        (0x810, 0x303),
        (0x814, 0x8_0000),
        (0x81c, 0xffff_ffff),
        (0x820, 0x021c_ff00),
        (0x960, 0x505),
        (0x964, 0x40),
        (0x96c, 0xffff_ffff),
        (0x970, 0xff00),
        (0x978, 0x1),
        (0x97c, 0x200),
        (0x990, 0xff07),
        (0x998, 0x10),
        (0xab0, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0xab4, 0x20_0000);
    put(params, 0xabc, 0xffff_ffff);
    put(params, 0xac0, 0x3_ff00);
    put(params, 0xc00, 0x1_0303);
    put(params, 0xc04, 0x20);
    put(params, 0xc0c, 0xffff_ffff);
    put(params, 0xc10, 0xff00);
    status::OK
}

/// 0x2080a0a4 `_nv058555rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_INFO`, 67396 bytes):
/// GV100-SXM2-32GB VPStates (Applications Clocks 1290/877 MHz, Boost 1530 MHz).
#[inline(never)]
pub fn perf_vpstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 34] = [
        (0x000, 0x3),
        (0x004, 0x3ff),
        (0x024, 0x30),
        (0x028, 0xa),
        (0x02c, 0xffff_ffff),
        (0x030, 0xffff_ffff),
        (0x034, 0xffff_ffff),
        (0x038, 0x0904_ffff),
        (0x03c, 0x0103_0002),
        (0x040, 0xffff_ffff),
        (0x044, 0xffff_ffff),
        // VPState 0: Rated TDP / Default Applications Clocks (1290 MHz / 877 MHz)
        (0x04c, 0x303),
        (0x050, 0x050a_0000),
        (0x054, 0x050a_050a),
        (0x058, 0x050a),
        (0x060, 0x036d_0000),
        (0x064, 0x036d_036d),
        (0x068, 0x036d),
        // VPState 1: Boost (1530 MHz)
        (0x154, 0x303),
        (0x158, 0x05fa_0000),
        (0x15c, 0x05fa_05fa),
        (0x160, 0x05fa),
        // VPState 2: Rated TDP copy (1290 MHz)
        (0x25c, 0x303),
        (0x260, 0x050a_0000),
        (0x264, 0x050a_050a),
        (0x268, 0x050a),
        // VPState 3: Max Customer Boost (1530 MHz)
        (0x364, 0x303),
        (0x368, 0x05fa_0000),
        (0x36c, 0x05fa_05fa),
        (0x370, 0x05fa),
        // VPState 4..9 markers
        (0x46c, 0x303),
        (0x574, 0x303),
        (0x67c, 0x303),
        (0x784, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0x88c, 0x303);
    put(params, 0x994, 0x303);
    status::OK
}

/// 0x2080a0a6 `_nv058554rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_CONTROL`, 34720 bytes).
#[inline(never)]
pub fn perf_vpstates_control(params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag != 0 { 0xff } else { 0x3 });
    put(params, 0x04, 0x3ff);
    put(params, 0x24, default_flag);
    const WORDS: [(usize, u32); 20] = [
        // VPState 0: 1290 MHz / 877 MHz
        (0x028, 0x303),
        (0x02c, 0x050a_0000),
        (0x030, 0x050a),
        (0x034, 0x036d_0000),
        (0x038, 0x036d),
        // VPState 1: 1530 MHz
        (0x0b0, 0x303),
        (0x0b4, 0x05fa_0000),
        (0x0b8, 0x05fa),
        // VPState 2: 1290 MHz
        (0x138, 0x303),
        (0x13c, 0x050a_0000),
        (0x140, 0x050a),
        // VPState 3: 1530 MHz
        (0x1c0, 0x303),
        (0x1c4, 0x05fa_0000),
        (0x1c8, 0x05fa),
        (0x248, 0x303),
        (0x2d0, 0x303),
        (0x358, 0x303),
        (0x3e0, 0x303),
        (0x468, 0x303),
        (0x4f0, 0x303),
    ];
    apply_words(params, &WORDS);
    status::OK
}

fn resolve_p0_clock_khz(clocks: Option<VbiosP0Clocks>) -> (u32, u32, u32, u32) {
    const DEFAULT_MIN_KHZ: u32 = 0x2_0f58; // 135 MHz
    const DEFAULT_MAX_KHZ: u32 = 0x17_5890; // 1530 MHz
    const DEFAULT_NOM_KHZ: u32 = 0x8_77f8; // 555 MHz
    const DEFAULT_MCLK_KHZ: u32 = 0xd_61c8; // 877 MHz

    let Some(c) = clocks else {
        return (
            DEFAULT_MIN_KHZ,
            DEFAULT_MAX_KHZ,
            DEFAULT_NOM_KHZ,
            DEFAULT_MCLK_KHZ,
        );
    };
    let gpc_max_khz = if c.p0_gpc_max_khz != 0 {
        c.p0_gpc_max_khz
            .max(c.boost_gpc_khz)
            .max(c.cuda_max_gpc_khz)
    } else if c.boost_gpc_khz != 0 || c.cuda_max_gpc_khz != 0 {
        c.boost_gpc_khz.max(c.cuda_max_gpc_khz)
    } else {
        DEFAULT_MAX_KHZ
    };
    let gpc_min_khz = DEFAULT_MIN_KHZ.min(gpc_max_khz);
    let gpc_nom_khz = DEFAULT_NOM_KHZ.clamp(gpc_min_khz, gpc_max_khz);
    let mclk_khz = if c.p0_mclk_khz != 0 {
        c.p0_mclk_khz
    } else {
        DEFAULT_MCLK_KHZ
    };
    (gpc_min_khz, gpc_max_khz, gpc_nom_khz, mclk_khz)
}

fn khz_to_mhz_u16(khz: u32, fallback: u16) -> u16 {
    if khz == 0 {
        return fallback;
    }
    u16::try_from(khz / 1000)
        .ok()
        .filter(|&mhz| mhz != 0)
        .unwrap_or(fallback)
}

fn resolve_vpstate_mhz(clocks: Option<VbiosP0Clocks>) -> (u16, u16, u16, u16) {
    let Some(c) = clocks else {
        return (1290, 1530, 1530, 877);
    };
    let (_, gpc_max_khz, _, mclk_khz) = resolve_p0_clock_khz(Some(c));
    let base_khz = if c.base_gpc_khz != 0 {
        c.base_gpc_khz
    } else {
        c.boost_gpc_khz
    };
    // Stock gives each row its own clock, also a boost clock below the rated one. The decoder of
    // table 2.0 raises it before this; Maxwell's table 1.0 comes here as the VBIOS has it.
    let boost_khz = if c.boost_gpc_khz != 0 {
        c.boost_gpc_khz
    } else {
        base_khz
    };
    let base_mhz = khz_to_mhz_u16(base_khz, 1290);
    let boost_mhz = khz_to_mhz_u16(boost_khz, 1530);
    let max_mhz = khz_to_mhz_u16(gpc_max_khz, boost_mhz)
        .max(boost_mhz)
        .max(base_mhz);
    let mclk_mhz = khz_to_mhz_u16(mclk_khz, 877);
    (base_mhz, boost_mhz, max_mhz, mclk_mhz)
}

fn write_pstate_p0_clocks(params: &mut [u8], gpc_base: usize, clocks: VbiosP0Clocks) {
    let (gpc_min_khz, gpc_max_khz, gpc_nom_khz, mclk_khz) = resolve_p0_clock_khz(Some(clocks));
    put(params, gpc_base, gpc_min_khz);
    put(params, gpc_base + 4, gpc_min_khz);
    put(params, gpc_base + 8, gpc_max_khz);
    put(params, gpc_base + 12, gpc_max_khz);
    put(params, gpc_base + 16, gpc_nom_khz);
    put(params, gpc_base + 20, gpc_nom_khz);
    let mclk_base = gpc_base + 0x38;
    for i in 0..6 {
        put(params, mclk_base + i * 4, mclk_khz);
    }
}

fn write_vpstate_clocks(
    params: &mut [u8],
    first_entry: usize,
    entry_stride: usize,
    slot_stride: usize,
    value_count: usize,
    clocks: VbiosP0Clocks,
) {
    let (base_mhz, boost_mhz, max_mhz, mclk_mhz) = resolve_vpstate_mhz(Some(clocks));
    let targets = [
        (0usize, 0usize, base_mhz),
        (0usize, 2usize, mclk_mhz),
        (1usize, 0usize, boost_mhz),
        (2usize, 0usize, base_mhz),
        (3usize, 0usize, max_mhz),
    ];
    for &(entry, slot, mhz) in &targets {
        let base = first_entry + entry * entry_stride + 6 + slot * slot_stride;
        for k in 0..value_count {
            put16(params, base + k * 2, mhz);
        }
    }
}

/// `0x2080a0a7` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_INFO`, 14988 bytes) scaled to parsed
/// PROM VBIOS P0/VPSTATE clocks when available, falling back to `perf_pstates_info`.
#[inline(never)]
pub fn perf_pstates_info_with_clocks(clocks: Option<VbiosP0Clocks>, params: &mut [u8]) -> NvStatus {
    let st = perf_pstates_info(params);
    if st == status::OK
        && let Some(c) = clocks
    {
        write_pstate_p0_clocks(params, 0x5a0, c);
    }
    st
}

/// `0x2080a0a8` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_STATUS`, 19724 bytes) scaled to parsed
/// PROM VBIOS P0/VPSTATE clocks when available, falling back to `perf_pstates_status`.
#[inline(never)]
pub fn perf_pstates_status_with_clocks(
    clocks: Option<VbiosP0Clocks>,
    params: &mut [u8],
) -> NvStatus {
    let st = perf_pstates_status(params);
    if st == status::OK
        && let Some(c) = clocks
    {
        write_pstate_p0_clocks(params, 0x750, c);
    }
    st
}

/// `0x2080a0a4` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_INFO`, 67396 bytes) scaled to parsed
/// PROM VBIOS P0/VPSTATE clocks when available, falling back to `perf_vpstates_info`.
#[inline(never)]
pub fn perf_vpstates_info_with_clocks(
    clocks: Option<VbiosP0Clocks>,
    params: &mut [u8],
) -> NvStatus {
    let st = perf_vpstates_info(params);
    if st == status::OK
        && let Some(c) = clocks
    {
        write_vpstate_clocks(params, 0x4c, 0x108, 8, 4, c);
    }
    st
}

/// `0x2080a0a6` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_CONTROL`, 34720 bytes) scaled to parsed
/// PROM VBIOS P0/VPSTATE clocks when available, falling back to `perf_vpstates_control`.
#[inline(never)]
pub fn perf_vpstates_control_with_clocks(
    clocks: Option<VbiosP0Clocks>,
    params: &mut [u8],
) -> NvStatus {
    let st = perf_vpstates_control(params);
    if st == status::OK
        && let Some(c) = clocks
    {
        write_vpstate_clocks(params, 0x28, 0x88, 4, 2, c);
    }
    st
}

/// 0x2080a060 `_nv058420rm` (`NV2080_CTRL_CMD_PERF_GET_PSTATES20_DATA` /
/// boost clock info, 28 bytes).
#[inline(never)]
pub fn perf_pstates20_boost(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 6] = [
        (0x00, 0x27),
        (0x04, 0x1),
        (0x08, 0x1_0e00),
        (0x0c, 0xa),
        (0x10, 0x38_0037),
        (0x18, 0x11),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// `0x20809001` on a Tesla P40 (ALL, PROGRAMMABLE_ONLY) [O]. `0x20809019` and `0x2080a060`
/// repeat them, also on a Tesla P4 [O].
pub const TESLA_CLK_DOMAINS_ALL: u32 = 0x2d_d030;
/// See [`TESLA_CLK_DOMAINS_ALL`].
pub const TESLA_CLK_DOMAINS_PROGRAMMABLE: u32 = 0x29_d010;

/// `0x2080a060` on a Tesla P40 and P4: stock's words [O], with the programmable domain mask of
/// `0x20809019` at 0x10.
#[inline(never)]
pub fn perf_pstates20_boost_tesla(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 6] = [
        (0x00, 0x27),
        (0x04, 0x101),
        (0x08, 0x1_0e00),
        (0x0c, 0x4),
        (0x10, TESLA_CLK_DOMAINS_PROGRAMMABLE),
        (0x18, 0x1010),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// The `0x20809019` words that are the same in the P40 and P4 captures and are not read from the
/// VBIOS here. Row `i` starts at `0x30 + 0x150 * i`, its domain at +4.
#[rustfmt::skip]
const TESLA_CLK_DOMAINS_WORDS: [(usize, u32); 55] = [
    (0x000, 0xff), (0x004, 0x1ff), (0x008, 0x231), (0x00c, 0x39_d050),
    (0x010, TESLA_CLK_DOMAINS_ALL), (0x014, TESLA_CLK_DOMAINS_PROGRAMMABLE),
    (0x018, 0x85), (0x01c, 0x5), (0x024, 0x3e8), (0x028, 0xffff_0000),
    (0x030, 0x1_0505), (0x034, 0x1000), (0x03c, 0x1), (0x060, 0x101), (0x068, 0xa),
    (0x180, 0x1_0606), (0x184, 0x4000), (0x18c, 0xffff_ffff), (0x190, 0xff00), (0x1b0, 0x202),
    (0x2d0, 0x505), (0x2d4, 0x10), (0x2dc, 0x4), (0x2e0, 0x100), (0x300, 0xff03), (0x308, 0x100),
    (0x420, 0x1_0606), (0x424, 0x8000), (0x42c, 0xffff_ffff), (0x430, 0xff00), (0x450, 0x404),
    (0x570, 0x606), (0x574, 0x1_0000), (0x57c, 0xffff_ffff), (0x580, 0xff00), (0x5a0, 0xff05),
    (0x5a4, 0x700),
    (0x6c0, 0x303), (0x6c4, 0x10_0000), (0x6cc, 0xffff_ffff),
    (0x810, 0x303), (0x814, 0x8_0000), (0x81c, 0xffff_ffff),
    (0x960, 0x505), (0x964, 0x40), (0x96c, 0xffff_ffff), (0x970, 0xff00),
    (0x990, 0xff06), (0x998, 0x10),
    (0xab0, 0x606), (0xab4, 0x20_0000), (0xabc, 0xffff_ffff), (0xac0, 0xff00), (0xae0, 0xff00),
    (0xae4, 0x200),
];

/// `0x20809019` on a Tesla P40 and P4. The word at 0x38 is the mask of active GPCs
/// (`_nv020497rm` -> `_nv018499rm`), the row word at +0x18 the mask of voltage rails
/// (`_nv012596rm`).
#[inline(never)]
pub fn clk_domains_info_tesla(
    clocks: &VbiosTeslaClocks,
    gpc_mask: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(params, &TESLA_CLK_DOMAINS_WORDS);
    put(params, 0x38, gpc_mask);
    for (row, &programming) in clocks.programming.iter().enumerate() {
        let entry = 0x30 + 0x150 * row;
        // Rows 5 and 6 are the fixed NVDCLK and PWRCLK.
        if row == 5 || row == 6 {
            continue;
        }
        put(params, entry + 0x18, clocks.rail_mask);
        put(params, entry + 0x1c, u32::from(programming));
    }
    for (row, &mhz) in [5usize, 6].iter().zip(&clocks.fixed_mhz) {
        put(
            params,
            0x30 + 0x150 * row + 0x10,
            u32::from(mhz) << 16 | 0xff00,
        );
    }
    status::OK
}

/// Row flags of `0x2080a0a7` / `0x2080a0a8` per domain (3 fixed, 5 or 6 a range), the same in
/// both captures.
const TESLA_CLOCK_FLAGS: [u32; 9] = [5, 6, 5, 6, 6, 3, 3, 5, 6];

/// min, max, nominal in the reply unit: kHz, or the link generation for PCIEGENCLK.
fn tesla_clock_row(clocks: &VbiosTeslaClocks, state: usize, domain: usize) -> [u32; 3] {
    let scale = if domain == 8 { 1 } else { 1000 };
    clocks.pstates[state][domain].map(|v| u32::from(v) * scale)
}

/// The per-domain rows of `0x2080a0a7` and `0x2080a0a8` from `base` (stride 0x1c): flags, then
/// the first and second value of min, max and nominal.
#[inline(always)]
fn put_pstate_rows(
    params: &mut [u8],
    base: usize,
    rows: impl Iterator<Item = (u32, [u32; 3], [u32; 3])>,
) {
    for (index, (flags, first, second)) in rows.enumerate() {
        let entry = base + index * 0x1c;
        put(params, entry, flags);
        for k in 0..3 {
            put(params, entry + 4 + 8 * k, first[k]);
            put(params, entry + 8 + 8 * k, second[k]);
        }
    }
}

/// One virtual P-state of `0x2080a0a4` (four values per domain) or `0x2080a0a6` (two): 0x0303,
/// and the MHz values from byte 6.
#[inline(always)]
fn put_vpstate<const N: usize>(
    params: &mut [u8],
    entry: usize,
    domains: impl Iterator<Item = [u16; N]>,
) {
    put16(params, entry, 0x0303);
    for (domain, values) in domains.enumerate() {
        for (k, &mhz) in values.iter().enumerate() {
            put16(params, entry + 6 + 2 * (N * domain + k), mhz);
        }
    }
}

/// `0x2080a0a7` on a Tesla P40 and P4 (14988 bytes): P8 in slot 0 and P0 in slot 3 (stride
/// 0x1d4 from 0x0c), per domain from +0x14 (stride 0x1c) flags and min, max, nominal, each
/// twice.
#[inline(never)]
pub fn perf_pstates_info_tesla(clocks: &VbiosTeslaClocks, params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    #[rustfmt::skip]
    const HEADER: [(usize, u32); 12] = [
        (0x000, 0x4), (0x004, 0x9), (0x008, 0x30),
        (0x00c, 0x3), (0x010, 0x100), (0x014, 0x80), (0x018, 0x3_0000),
        (0x588, 0x3), (0x58c, 0x1), (0x590, 0x80), (0x594, 0x3_0301), (0x598, 0x0303_0000),
    ];
    apply_words(params, &HEADER);
    for (state, base) in [0x20, 0x59c].into_iter().enumerate() {
        let rows = TESLA_CLOCK_FLAGS
            .iter()
            .enumerate()
            .map(|(domain, &flags)| {
                let row = tesla_clock_row(clocks, state, domain);
                (flags, row, row)
            });
        put_pstate_rows(params, base, rows);
    }
    status::OK
}

/// `0x2080a0a8` on a Tesla P40 and P4 (19724 bytes): the same clocks (stride 0x268 from 0x0c,
/// rows from +8), the second of each pair 0 for a fixed clock.
#[inline(never)]
pub fn perf_pstates_status_tesla(clocks: &VbiosTeslaClocks, params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(
        params,
        &[
            (0x000, 0x4),
            (0x004, 0x9),
            (0x008, 0x30),
            (0x00c, 0x303),
            (0x744, 0x303),
        ],
    );
    for (state, base) in [0x14, 0x74c].into_iter().enumerate() {
        let rows = TESLA_CLOCK_FLAGS
            .iter()
            .enumerate()
            .map(|(domain, &flags)| {
                let row = tesla_clock_row(clocks, state, domain);
                (flags, row, if flags == 3 { [0; 3] } else { row })
            });
        put_pstate_rows(params, base, rows);
    }
    status::OK
}

/// `0x2080a0a4` on a Tesla P40 and P4 (67396 bytes): the VBIOS's four virtual P-states from 0x4c
/// (stride 0x108), per domain four u16 MHz from byte 6. The words at 0x38 and 0x3c are the
/// table's header bytes 9, 10 and 8, 6, 7, 11. The P40 capture stops at byte 65536; the rest is
/// zero, as `perf_vpstates_info` answers.
#[inline(never)]
pub fn perf_vpstates_info_tesla(clocks: &VbiosTeslaClocks, params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let [b6, b7, b8, b9, b10, b11] = clocks.vpstate_selectors.map(u32::from);
    #[rustfmt::skip]
    let header = [
        (0x00, 0x3), (0x04, 0xf), (0x24, 0x30), (0x28, 0xa), (0x2c, 0xffff_ffff),
        (0x30, 0xffff_ffff), (0x34, 0xffff_ffff),
        (0x38, 0xffff | b9 << 16 | b10 << 24),
        (0x3c, b8 | b6 << 8 | b7 << 16 | b11 << 24),
        (0x40, 0xffff_ffff), (0x44, 0xffff_ffff),
    ];
    apply_words(params, &header);
    for (index, domains) in clocks.vpstates.iter().enumerate() {
        let entry = 0x4c + index * 0x108;
        put16(params, entry + 4, 1);
        put_vpstate(params, entry, domains.iter().map(|&mhz| [mhz; 4]));
    }
    status::OK
}

/// `0x2080a0a6` on a Tesla P40 and P4 (34720 bytes): as `perf_vpstates_info_tesla` from 0x28
/// (stride 0x88) with two values per domain; word 0 is 0xff with the input's default flag at
/// 0x24 set, the flag kept.
#[inline(never)]
pub fn perf_vpstates_control_tesla(clocks: &VbiosTeslaClocks, params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag == 1 { 0xff } else { 0x3 });
    put(params, 0x04, 0xf);
    put(params, 0x24, default_flag);
    for (index, domains) in clocks.vpstates.iter().enumerate() {
        let entry = 0x28 + index * 0x88;
        put16(params, entry + 4, 1);
        put_vpstate(params, entry, domains.iter().map(|&mhz| [mhz; 2]));
    }
    status::OK
}

/// GP100 (Tesla P100 PCIe 16 GB, 10de:15f8): the clock tables behind nvidia-smi's
/// Applications, Default Applications, Max and Max Customer Boost Clocks, as stock 580.178.04
/// answers them on two such boards (the same on both and on every call) [O]. NVML finds a
/// clock domain's entry in `0x2080a0a7` / `0x2080a0a8` and its slot in the vpstates
/// (`0x2080a0a4` / `0x2080a0a6`) by the domain's position in `0x20809019`, and scales the
/// value by the public domain's percentage (`0x20809064`: GPC2CLK and SYS2CLK at 50 %). The
/// domains are the legacy `NV2080_CTRL_CLK_DOMAIN_*` bits (nvgpu `include/nvgpu/pmu/clk/clk.h`).
/// Stock's answers are recorded up to 16 KiB; past that they are taken as zero.
///
/// `0x20809019` (10800 bytes): stock's words. Ten domains (mask 0x39f050 at 0x0c, ALL 0x2df030
/// and PROGRAMMABLE 0x29f000 at 0x10 / 0x14), one 0x150-byte entry each from 0x30, the domain
/// at entry + 4: GPC2CLK, XBAR2CLK, LTC2CLK, MCLK, SYS2CLK, HUB2CLK, NVDCLK, PWRCLK, DISPCLK,
/// PCIEGENCLK.
#[rustfmt::skip]
const GP100_CLK_DOMAINS_WORDS: [(usize, u32); 71] = [
    (0x000, 0xff), (0x004, 0x3ff), (0x008, 0x131), (0x00c, 0x39_f050), (0x010, 0x2d_f030),
    (0x014, 0x29_f000), (0x018, 0x101), (0x01c, 0x9), (0x024, 0x3e8), (0x028, 0xffff_0000),
    (0x030, 0x1_0505), (0x034, 0x1000), (0x038, 0x3f), (0x03c, 0x1), (0x048, 0x3),
    (0x04c, 0x404), (0x060, 0x101), (0x068, 0x16),
    (0x180, 0x1_0606), (0x184, 0x4000), (0x18c, 0xffff_ffff), (0x190, 0xff00), (0x198, 0x3),
    (0x19c, 0x909), (0x1b0, 0x202),
    (0x2d0, 0x1_0606), (0x2d4, 0x2000), (0x2dc, 0xffff_ffff), (0x2e0, 0xff00), (0x2e8, 0x3),
    (0x2ec, 0xa0a), (0x300, 0x303),
    (0x420, 0x303), (0x424, 0x10), (0x42c, 0x4), (0x430, 0x2cb_0100),
    (0x570, 0x1_0606), (0x574, 0x8000), (0x57c, 0xffff_ffff), (0x580, 0xff00), (0x588, 0x3),
    (0x58c, 0xb0b), (0x5a0, 0x505),
    (0x6c0, 0x606), (0x6c4, 0x1_0000), (0x6cc, 0xffff_ffff), (0x6d0, 0xff00), (0x6d8, 0x3),
    (0x6dc, 0x805), (0x6f0, 0xff06), (0x6f4, 0x800),
    (0x810, 0x303), (0x814, 0x10_0000), (0x81c, 0xffff_ffff), (0x820, 0x258_ff00),
    (0x960, 0x303), (0x964, 0x8_0000), (0x96c, 0xffff_ffff), (0x970, 0x21c_ff00),
    (0xab0, 0x505), (0xab4, 0x40), (0xabc, 0xffff_ffff), (0xac0, 0xff00), (0xac8, 0x3),
    (0xacc, 0x300), (0xae0, 0xff07), (0xae8, 0x20),
    (0xc00, 0x303), (0xc04, 0x20_0000), (0xc0c, 0xffff_ffff), (0xc10, 0x3_ff00),
];

/// `0x20809019` on GP100.
#[inline(never)]
pub fn clk_domains_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(params, &GP100_CLK_DOMAINS_WORDS);
    status::OK
}

/// The P0 clocks of `0x2080a0a7` / `0x2080a0a8` on GP100, one entry per `0x20809019` domain in
/// its order: flags (3 fixed, 5 or 6 a range), min, max, nominal (kHz), and the second maximum
/// of the status answer. GPC2CLK's and SYS2CLK's maximum 2657000 at 50 % is the Max Clocks
/// graphics / SM / video 1328 MHz, MCLK's 715000 the memory 715 MHz. PCIEGENCLK's "clock" is
/// the link generation.
#[rustfmt::skip]
const GP100_P0_CLOCKS: [(u32, [u32; 3], u32); 10] = [
    (5, [810_000, 2_657_000, 810_000], 2_657_000),     // GPC2CLK
    (6, [1_544_000, 2_657_000, 1_544_000], 2_607_000), // XBAR2CLK
    (6, [1_544_000, 2_657_000, 1_544_000], 2_556_000), // LTC2CLK
    (3, [715_000; 3], 715_000),                        // MCLK
    (6, [1_670_000, 2_657_000, 1_670_000], 2_379_000), // SYS2CLK
    (6, [810_000, 1_296_000, 810_000], 1_296_000),     // HUB2CLK
    (3, [600_000; 3], 600_000),                        // NVDCLK
    (3, [540_000; 3], 540_000),                        // PWRCLK
    (5, [648_000, 1_080_000, 810_000], 1_080_000),     // DISPCLK
    (3, [3; 3], 3),                                    // PCIEGENCLK
];

/// `0x2080a0a7` on GP100 (14988 bytes): the header GV100's answer has too (one P-state, P0),
/// then per domain from 0x59c (stride 0x1c) flags and min, max, nominal, each twice.
#[inline(never)]
pub fn perf_pstates_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const HEADER: [(usize, u32); 8] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x588, 0x3),
        (0x58c, 0x1),
        (0x590, 0x480),
        (0x594, 0x3_ff00),
        (0x598, 0xffff_0000),
    ];
    apply_words(params, &HEADER);
    let rows = GP100_P0_CLOCKS
        .iter()
        .map(|&(flags, khz, _)| (flags, khz, khz));
    put_pstate_rows(params, 0x59c, rows);
    status::OK
}

/// `0x2080a0a8` on GP100 (19724 bytes): as `perf_pstates_info_gp100` from 0x74c, the second
/// of each pair 0 for a fixed clock and the status maximum for a range's maximum.
#[inline(never)]
pub fn perf_pstates_status_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(
        params,
        &[(0x000, 0x4), (0x004, 0x8), (0x008, 0x30), (0x744, 0x303)],
    );
    let rows = GP100_P0_CLOCKS.iter().map(|&(flags, khz, status_max)| {
        let second = if flags == 3 {
            [0; 3]
        } else {
            [khz[0], status_max, khz[2]]
        };
        (flags, khz, second)
    });
    put_pstate_rows(params, 0x74c, rows);
    status::OK
}

/// The seven vpstates of `0x2080a0a4` / `0x2080a0a6` on GP100: per vpstate, per slot (the
/// first six `0x20809019` domains: GPC2CLK, XBAR2CLK, LTC2CLK, MCLK, SYS2CLK, HUB2CLK), the
/// four u16 values of the info answer (MHz; the control carries the first two). Vpstate 0 is
/// the (default) applications clock, 2379 / 715 shown as 1189 / 715 MHz; vpstates 2 and 3
/// (the boost entries of the info header) 2657, shown as 1328 MHz.
#[rustfmt::skip]
const GP100_VPSTATES: [[[u16; 4]; 6]; 7] = {
    const Z: [u16; 4] = [0; 4];
    const B: [u16; 4] = [1544, 1088, 1544, 1544];
    const S: [u16; 4] = [1670, 1215, 1670, 1670];
    [
        [[2379; 4], Z, Z, [715; 4], Z, Z],
        [[2379; 4], Z, Z, Z, Z, Z],
        [[2657; 4], Z, Z, Z, Z, Z],
        [[2657; 4], Z, Z, Z, Z, Z],
        [Z, [810; 4], [810; 4], [715; 4], [810; 4], [810; 4]],
        [Z, B, B, [715; 4], S, [1080; 4]],
        [Z, B, B, [715; 4], S, [1296; 4]],
    ]
};

fn put16(buf: &mut [u8], offset: usize, value: u16) {
    buf[offset] = value as u8;
    buf[offset + 1] = (value >> 8) as u8;
}

/// `0x2080a0a4` on GP100 (67396 bytes): version 3, mask 0x7f, stock's header words (counts and
/// the vpstate index of each named vpstate, 0xff none), then from 0x4c (stride 0x108) per
/// vpstate 0x0303 and from byte 6 eight bytes per slot.
#[inline(never)]
pub fn perf_vpstates_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    #[rustfmt::skip]
    const HEADER: [(usize, u32); 11] = [
        (0x00, 0x3), (0x04, 0x7f), (0x24, 0x30), (0x28, 0xa), (0x2c, 0xffff_ffff),
        (0x30, 0xffff_ffff), (0x34, 0xffff_ffff), (0x38, 0x0604_ffff), (0x3c, 0x0302_0001),
        (0x40, 0xffff_ffff), (0x44, 0xffff_ffff),
    ];
    apply_words(params, &HEADER);
    for (index, slots) in GP100_VPSTATES.iter().enumerate() {
        let entry = 0x4c + index * 0x108;
        put_vpstate(params, entry, slots.iter().copied());
    }
    status::OK
}

/// `0x2080a0a6` on GP100 (34720 bytes): version 3 (0xff with the input's default flag at
/// 0x24 set, the flag kept), mask 0x7f, then from 0x28 (stride 0x88) per vpstate 0x0303 and
/// from byte 6 the first two values of each slot. Nothing sets an applications clock here, so
/// both answers carry the default.
#[inline(never)]
pub fn perf_vpstates_control_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag == 1 { 0xff } else { 0x3 });
    put(params, 0x04, 0x7f);
    if default_flag == 1 {
        put(params, 0x24, 1);
    }
    for (index, slots) in GP100_VPSTATES.iter().enumerate() {
        let entry = 0x28 + index * 0x88;
        put_vpstate(params, entry, slots.iter().map(|v| [v[0], v[1]]));
    }
    status::OK
}

/// Extracts live GPU temperature in degrees C from a successful
/// `0x2080_0513` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`) reply.
pub fn parse_thermal_system_execute_v2_temp_c(params: &[u8]) -> Option<u32> {
    if params.len() < 1432 || get(params, 0) != 1 || get(params, 8) != 0x2c {
        return None;
    }
    let count = (get(params, 20) as usize).min(32);
    for i in 0..count {
        let base = 24 + 44 * i;
        if get(params, base) != 0 || get(params, base + 4) == 0 {
            continue;
        }
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        // 0x1500 = NV2080_CTRL_THERMAL_SYSTEM_GET_CURRENT_TEMP_OPCODE (arg 0 = GPU sensor).
        // Do not match 0x101 (GET_INFO_TARGET_TYPE) or 0x301 (GET_INFO_PROVIDER_TYPE).
        if opcode == 0x1500 && arg == 0 {
            let temp = get(params, base + 16);
            if (1..=150).contains(&temp) {
                return Some(temp);
            }
        }
    }
    None
}

/// Extracts `(event_id, temp_c)` from a successful
/// `0x2080_8546` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` event threshold) reply.
pub fn parse_thermal_event_temp_c(params: &[u8]) -> Option<(u8, u32)> {
    if params.len() < 24 {
        return None;
    }
    let event_id = params[0];
    let temp_c = (get(params, 4) as i32) >> 8;
    if (1..=150).contains(&temp_c) {
        Some((event_id, temp_c as u32))
    } else {
        None
    }
}

/// Extracts `totalGpuPowermW` from a successful
/// `0x2080_a613` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`) reply.
pub fn parse_pmgr_pwr_monitor_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 16 {
        return None;
    }
    let mw = get(params, 0x008);
    if (100..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts the active power policy limit in mW from a successful
/// `0x2080_a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`) reply.
pub fn parse_pmgr_pwr_limit_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 8 {
        return None;
    }
    let mw = get(params, 0x004);
    if (1_000..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts `(gpc_khz, mclk_khz)` from a successful
/// `0x2080_9004` (`NV2080_CTRL_CMD_CLK_GET_INFO_V2`) reply.
pub fn parse_clk_info_v2_khz(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 8 {
        return (None, None);
    }
    let count = (get(params, 4) as usize).min(31);
    if 8 + count * 48 > params.len() {
        return (None, None);
    }
    let mut gpc = None;
    let mut mclk = None;
    for i in 0..count {
        let base = 8 + i * 48;
        let dom = get(params, base + 4);
        let freq = get(params, base + 8);
        if freq == 0 {
            continue;
        }
        match dom {
            0x0000_0001 => gpc = Some(freq),
            0x0000_0010 => mclk = Some(freq),
            _ => {}
        }
    }
    (gpc, mclk)
}

/// Extracts `(gpu_util_pct, mem_util_pct)` from a successful
/// `0x2080_a097` (`NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2`) reply.
pub fn parse_perf_util_v2_pct(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 1168 || (get(params, 0x488) == 0 && get(params, 0x48c) == 0) {
        return (None, None);
    }
    let num_domains = (get(params, 0) as usize).min(32);
    let mut gpu = None;
    let mut mem = None;
    for i in 0..num_domains {
        let dom = get(params, 4 + 16 * i);
        let pct = get(params, 8 + 16 * i).min(100);
        match dom {
            0x1 => gpu = Some(pct),
            0x10 => mem = Some(pct),
            _ => {}
        }
    }
    (gpu, mem)
}

/// Fallback semantic PMGR policy indices to try via GSP-RM when `params[0] == 0x01`
/// (legacy RTP index hardcoded by `nvmlDevice{Set,Get}PowerManagementLimit`) returns
/// `NV_ERR_NOT_SUPPORTED` (`0x56`) on laptop/Ada VBIOS boards whose TGP policy lives at
/// `0x08` (`policyIdxs[2]`) or `0x03` (`policyIdxMap[3]`).
pub fn gsp_pmgr_legacy_policy_remap_candidates(
    cmd: u32,
    params_len: usize,
    req_policy_idx: u8,
    tgp_policy_idx: Option<u8>,
) -> [Option<u8>; 3] {
    let is_idx_limit_arb = cmd == 0x2080_e61e || cmd == 0x2080_a61d;
    if !is_idx_limit_arb || params_len < 12 || req_policy_idx != 0x01 {
        return [None; 3];
    }
    let mut out = [None; 3];
    let mut n = 0usize;
    for cand in [tgp_policy_idx.unwrap_or(0xff), 0x08, 0x03] {
        if cand == 0x01 || cand >= 0x13 {
            continue;
        }
        let mut seen = false;
        let mut i = 0;
        while i < n {
            if out[i] == Some(cand) {
                seen = true;
            }
            i += 1;
        }
        if !seen {
            out[n] = Some(cand);
            n += 1;
        }
    }
    out
}

/// A graphics clock of the Maxwell Virtual P-state Table 1.0 (`0x10`), by its virtual P-state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VpstateV10Clock {
    /// `0x200`, the rated clock: the applications clock.
    Rated,
    /// `0x400` (slot `0x12`).
    Boost,
}

impl VpstateV10Clock {
    /// Header byte holding the zero-based row index.
    const fn row_byte(self) -> u32 {
        match self {
            Self::Rated => 15,
            Self::Boost => 16,
        }
    }
}

/// `clock` on a Maxwell VBIOS, which ships Virtual P-state Table 1.0 (`0x10`) that
/// `read_prom_vbios_p0_clocks` never reads. A caller with a fallible page source runs this
/// separately for each clock: a failed fetch here must not discard another clock.
/// A P-state 5.0 board returns `None` whatever its table says.
#[inline(never)]
pub fn read_prom_vbios_vpstate_v10_khz(
    mut rd32: impl FnMut(u64) -> u32,
    clock: VpstateV10Clock,
) -> Option<u32> {
    let tables = prom_perf_tables(&mut rd32, 4)?;
    let pstate50 = adjust_prom_ptr(
        tables.perf_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )
    .is_some_and(|pptr| prom_u8(&mut rd32, pptr) == 0x50);
    if pstate50 {
        return None;
    }
    prom_vpstate_v10_khz(
        &mut rd32,
        tables.vpstate_raw,
        tables.image0_end,
        tables.expansion_delta,
        clock,
    )
}

/// Puts `khz` into the field of `clock`; without one the record is unchanged.
fn with_vpstate_v10_khz(
    clocks: Option<VbiosP0Clocks>,
    clock: VpstateV10Clock,
    khz: Option<u32>,
) -> Option<VbiosP0Clocks> {
    let Some(khz) = khz else {
        return clocks;
    };
    let mut merged = clocks.unwrap_or(VbiosP0Clocks {
        base_gpc_khz: 0,
        boost_gpc_khz: 0,
        cuda_max_gpc_khz: 0,
        p0_gpc_max_khz: 0,
        p0_mclk_khz: 0,
    });
    match clock {
        VpstateV10Clock::Rated => merged.base_gpc_khz = khz,
        VpstateV10Clock::Boost => merged.boost_gpc_khz = khz,
    }
    Some(merged)
}

/// Puts `clock` into the record from the ACPI `_ROM` image behind `acpi`. If a page of it cannot
/// be fetched, or it does not give this clock, the clock comes from BAR0 (`rd32`).
#[inline(never)]
pub fn with_vpstate_v10_from_acpi_or_bar0(
    clocks: Option<VbiosP0Clocks>,
    clock: VpstateV10Clock,
    acpi: &mut CachedPromPage<'_>,
    mut fetch_page: impl FnMut(u32, &mut [u8]) -> bool,
    rd32: impl FnMut(u64) -> u32,
) -> Option<VbiosP0Clocks> {
    let khz = read_prom_vbios_vpstate_v10_khz(|addr| acpi.read32(addr, &mut fetch_page), clock);
    let khz = if acpi.take_read_failure() { None } else { khz };
    let khz = khz.or_else(|| read_prom_vbios_vpstate_v10_khz(rd32, clock));
    with_vpstate_v10_khz(clocks, clock, khz)
}

/// All VBIOS clock decoders through one reader, for sources that cannot fail (BAR0).
pub fn read_prom_vbios_clocks(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosP0Clocks> {
    let clocks = read_prom_vbios_p0_clocks(&mut rd32);
    let clocks = with_factory_oc(clocks, read_prom_vbios_factory_oc(&mut rd32));
    let boost = read_prom_vbios_vpstate_v10_khz(&mut rd32, VpstateV10Clock::Boost);
    let clocks = with_vpstate_v10_khz(clocks, VpstateV10Clock::Boost, boost);
    let rated = read_prom_vbios_vpstate_v10_khz(&mut rd32, VpstateV10Clock::Rated);
    with_vpstate_v10_khz(clocks, VpstateV10Clock::Rated, rated)
}

/// What the Tesla P40 / P4 clock controls take from the board's VBIOS
/// (`gpu::GpuFacts::tesla_clocks`). The nine domains are in the order of the Clock Domains table,
/// which is the order of `0x20809019`'s rows: GPC2CLK, XBAR2CLK, MCLK, SYS2CLK, HUB2CLK, NVDCLK,
/// PWRCLK, DISPCLK, PCIEGENCLK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosTeslaClocks {
    /// The whole set below was read; the other fields mean nothing without it.
    pub read: bool,
    /// P-state Table 5.0, `[P8, P0][domain][min, max, nominal]`: MHz, or the link generation
    /// for PCIEGENCLK.
    pub pstates: [[[u16; 3]; 9]; 2],
    /// Clock Domains table: first | last << 8 clock programming entry; 0 for a fixed domain.
    pub programming: [u16; 9],
    /// Clock Domains table: the MHz of the fixed domains NVDCLK and PWRCLK.
    pub fixed_mhz: [u16; 2],
    /// Virtual P-state Table 2.0: the four valid entries, MHz per domain.
    pub vpstates: [[u16; 9]; 4],
    /// Virtual P-state Table 2.0 header bytes 6..=11 (entry indices).
    pub vpstate_selectors: [u8; 6],
    /// The voltage rails stock builds from the rail table, one bit per rail.
    pub rail_mask: u32,
}

impl VbiosTeslaClocks {
    /// Nothing read.
    pub const EMPTY: Self = Self {
        read: false,
        pstates: [[[0; 3]; 9]; 2],
        programming: [0; 9],
        fixed_mhz: [0; 2],
        vpstates: [[0; 9]; 4],
        vpstate_selectors: [0; 6],
        rail_mask: 0,
    };

    /// Clears every field in place. A bulk assignment would become a `memset`, which the
    /// kernel build cannot link; `black_box` keeps each store a scalar one.
    pub fn clear(&mut self) {
        self.read = core::hint::black_box(false);
        for pstate in &mut self.pstates {
            for domain in pstate {
                for value in domain {
                    *value = core::hint::black_box(0);
                }
            }
        }
        for value in &mut self.programming {
            *value = core::hint::black_box(0);
        }
        for value in &mut self.fixed_mhz {
            *value = core::hint::black_box(0);
        }
        for vpstate in &mut self.vpstates {
            for value in vpstate {
                *value = core::hint::black_box(0);
            }
        }
        for value in &mut self.vpstate_selectors {
            *value = core::hint::black_box(0);
        }
        self.rail_mask = 0;
    }
}

/// Reads [`VbiosTeslaClocks`] into `out`, in place: the kernel build cannot link the `memcpy`
/// that returning a record of this size takes. `out.read` stays clear for any table layout other
/// than the one the two captured boards have, for an unusable value, for a failed read (`None` or
/// a priv error word), and for a board with a factory OC override or a factory OC table that this
/// driver cannot decode (the stock captures have no override, so how one enters these replies is
/// unknown).
#[inline(never)]
pub fn read_prom_vbios_tesla_clocks(
    mut try_rd32: impl FnMut(u64) -> Option<u32>,
    out: &mut VbiosTeslaClocks,
) {
    out.read = false;
    // Some fields have no value that shows a failed read, so any failed read rejects the record.
    let mut failed = false;
    let mut rd32 = |address: u64| match try_rd32(address) {
        Some(word) if word >> 20 != 0xbad => word,
        _ => {
            failed = true;
            0
        }
    };
    // `None` below is a rejected table.
    let mut fill = || -> Option<()> {
        if prom_factory_oc(&mut rd32) != Some(None) {
            return None;
        }
        let tables = prom_perf_tables(&mut rd32, 4)?;
        let table = |raw: u32, len: u32| {
            adjust_prom_ptr(raw, tables.image0_end, tables.expansion_delta)
                .filter(|&at| at <= PROM_BYTES - len)
        };

        // Clock Domains: version, header and entry size, entry count, clocksHAL 2.
        let clocks = table(tables.clocks_table_raw, 7 + 9 * 9)?;
        for (at, want) in [0x10, 7, 9, 9, 2].into_iter().enumerate() {
            if prom_u8(&mut rd32, clocks + at as u32) != want {
                return None;
            }
        }
        // Per domain the usage: 1 master, 2 slave, 0 fixed.
        for (i, usage) in [1u8, 2, 1, 2, 2, 0, 0, 1, 2].into_iter().enumerate() {
            let entry = clocks + 7 + i as u32 * 9;
            if prom_u8(&mut rd32, entry) != usage {
                return None;
            }
            if usage != 0 {
                out.programming[i] = prom_u16(&mut rd32, entry + 1);
            } else {
                let mhz = prom_u16(&mut rd32, entry + 3);
                if mhz == 0 || mhz == u16::MAX {
                    return None;
                }
                out.fixed_mhz[i - 5] = mhz;
            }
        }

        // P-state 5.0: header 10, base entry 3, four entries of nine 6-byte clocks. Entry 0 is P8
        // and entry 3 is P0; the replies keep those slot numbers, and 1 and 2 are unused.
        let pstates = table(tables.perf_table_raw, 10 + 4 * 57)?;
        for (at, want) in [0x50, 10, 3, 4, 6, 9].into_iter().enumerate() {
            if prom_u8(&mut rd32, pstates + at as u32) != want {
                return None;
            }
        }
        for (slot, level) in [0x07u8, 0xff, 0xff, 0x0f].into_iter().enumerate() {
            let entry = pstates + 10 + slot as u32 * 57;
            if prom_u8(&mut rd32, entry) != level {
                return None;
            }
            if level == 0xff {
                continue;
            }
            let state = usize::from(slot != 0);
            for (domain, out_clock) in out.pstates[state].iter_mut().enumerate() {
                let at = entry + 3 + domain as u32 * 6;
                let nom = prom_u16(&mut rd32, at) & 0x3fff;
                let range = prom_u32(&mut rd32, at + 2);
                let min = (range & 0x3fff) as u16;
                let max = ((range >> 14) & 0x3fff) as u16;
                if min == 0 || min > nom || nom > max {
                    return None;
                }
                *out_clock = [min, max, nom];
            }
        }

        // Virtual P-state 2.0: 15 entries of one level byte and ten 4-byte clocks, the first four
        // valid.
        let vpstates = table(tables.vpstate_raw, 12)?;
        let header = u32::from(prom_u8(&mut rd32, vpstates + 1));
        for (at, want) in [(0, 0x20), (2, 1), (3, 15), (4, 4), (5, 10)] {
            if prom_u8(&mut rd32, vpstates + at) != want {
                return None;
            }
        }
        if header < 12 || vpstates + header + 15 * 41 > PROM_BYTES {
            return None;
        }
        for (i, selector) in out.vpstate_selectors.iter_mut().enumerate() {
            *selector = prom_u8(&mut rd32, vpstates + 6 + i as u32);
        }
        // RATED_TDP, TURBO_BOOST, BOOST and CUDA_MAX must name valid entries.
        if [0, 1, 2, 5]
            .into_iter()
            .any(|i| out.vpstate_selectors[i] >= 4)
        {
            return None;
        }
        for index in 0..15 {
            let entry = vpstates + header + index * 41;
            let level = prom_u8(&mut rd32, entry);
            if index >= 4 {
                if level != 0xff {
                    return None;
                }
                continue;
            }
            if !(1..=0x0f).contains(&level) {
                return None;
            }
            for (domain, mhz) in out.vpstates[index as usize].iter_mut().enumerate() {
                let clock = prom_u32(&mut rd32, entry + 1 + domain as u32 * 4);
                *mhz = (clock & 0x3fff) as u16;
            }
            if out.vpstates[index as usize][0] == 0 {
                return None;
            }
        }

        // Voltage rail table: BIT 'P' v2 dword 26.
        if tables.perf_token_size < 0x6c {
            return None;
        }
        let token = (
            tables.perf_token_ptr,
            tables.image0_end,
            tables.expansion_delta,
        );
        out.rail_mask = PerfGroupTable::at_slot(&mut rd32, token, 0x68)??.rail_mask()?;
        Some(())
    };
    let filled = fill().is_some();
    out.read = filled && !failed;
}

/// VBIOS Voltage Device Table 5.0 (`BIT 'P'` slot `0x0c`, regulator mode `3` = PWM)
/// parameters verified against 580.178.04 `_nv000251rm` (`6b5d1b1w`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosVoltPwmV50 {
    pub min_uv: u32,
    pub max_uv: u32,
    pub base_uv: i32,
    pub offset_scale_uv: i32,
}

impl VbiosVoltPwmV50 {
    /// Reads live core voltage (uV) from `NV_THERM_VID0_PWM` (`0x2_0340`, period bits `[11:0]`)
    /// and `NV_THERM_VID1_PWM` (`0x2_0344`, duty bits `[11:0]`), matching 580.178.04
    /// `_nv059252rm` (`edx == 4`) and `_nv000251rm` (`0x2a7630..0x2a7669`). 0 while a valid new duty
    /// has not taken effect: bit 31, which `_nv059252rm` returns inverted (`0xa884e0..0xa884e5`).
    #[inline(never)]
    pub fn live_volt_uv(&self, mut rd32: impl FnMut(u64) -> u32) -> Option<u32> {
        let raw_period = rd32(0x2_0340);
        let raw_duty = rd32(0x2_0344);
        if (raw_period >> 20) == 0xbad
            || raw_period == u32::MAX
            || (raw_duty >> 20) == 0xbad
            || raw_duty == u32::MAX
        {
            return None;
        }
        let period = raw_period & 0x0fff;
        let duty = raw_duty & 0x0fff;
        if period == 0 || duty > period {
            return None;
        }
        // `_nv000251rm` `0x2a7662..0x2a7669`: negative `offset_scale_uv` inverts raw duty.
        let eff_duty = if self.offset_scale_uv < 0 {
            period - duty
        } else {
            duty
        };
        let delta = (i64::from(eff_duty) * i64::from(self.offset_scale_uv)) / i64::from(period);
        let uv = i64::from(self.base_uv).checked_add(delta)?;
        if uv < i64::from(self.min_uv) || uv > i64::from(self.max_uv) {
            return None;
        }
        let uv = u32::try_from(uv).ok()?;
        let pending = raw_duty & crate::gpu::gv100_p0_boost::VID_PWM_TRIGGER != 0;
        (500_000..=1_500_000)
            .contains(&uv)
            .then_some(if pending { 0 } else { uv })
    }
}

use crate::gpu::gv100_pmu_tables::sign_extend_volt_22 as sign_extend_volt_v50_22;

/// Reads Maxwell/Kepler VBIOS Voltage Device Table 5.0 (`BIT 'P'` slot `0x0c`,
/// header version `0x50`, format `6b5d1b1w`, mode `3` = PWM) through 32-bit BAR0 reads
/// with no stack ROM buffer.
#[inline(never)]
pub fn read_prom_vbios_volt_pwm_v50(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosVoltPwmV50> {
    const VOLT_DEV_SLOT: u32 = 0x0c;
    const HEADER_MIN_BYTES: u32 = 26;
    const REGULATOR_MODE_PWM: u8 = 3;

    if let Some((dptr, image0_end, expansion_delta)) =
        prom_bit_perf_v2_token(&mut rd32, VOLT_DEV_SLOT + 4)
    {
        let raw_ptr = prom_u32(&mut rd32, dptr + VOLT_DEV_SLOT);
        let ptr = adjust_prom_ptr(raw_ptr, image0_end, expansion_delta)?;
        if ptr.checked_add(HEADER_MIN_BYTES)? > PROM_BYTES {
            return None;
        }
        let ver = prom_u8(&mut rd32, ptr);
        let hsz = u32::from(prom_u8(&mut rd32, ptr + 1));
        if ver != 0x50 || hsz < HEADER_MIN_BYTES || ptr.checked_add(hsz)? > PROM_BYTES {
            return None;
        }
        let mode = prom_u8(&mut rd32, ptr + 4) & 0x0f;
        if mode != REGULATOR_MODE_PWM {
            return None;
        }
        let min_uv = prom_u32(&mut rd32, ptr + 10) & 0x001f_ffff;
        let max_uv = prom_u32(&mut rd32, ptr + 14) & 0x001f_ffff;
        let base_uv = sign_extend_volt_v50_22(prom_u32(&mut rd32, ptr + 18));
        let offset_scale_uv = sign_extend_volt_v50_22(prom_u32(&mut rd32, ptr + 22));
        if min_uv < 400_000 || max_uv > 1_600_000 || min_uv > max_uv || offset_scale_uv == 0 {
            return None;
        }
        return Some(VbiosVoltPwmV50 {
            min_uv,
            max_uv,
            base_uv,
            offset_scale_uv,
        });
    }
    None
}

/// Whether 580.178.04 builds its VOLT 3.x rail, device and policy objects from this VBIOS.
///
/// The volt load `_nv060807rm` calls `_nv060808rm`, which builds the three groups in turn
/// (`_nv060970rm`, `_nv060941rm`, `_nv060945rm`). When all of them succeed it sets OBJVOLT
/// `+0x152`, and `0x20802605` (`_nv058697rm`) then answers `NOT_SUPPORTED`. When one of them
/// finds no table or an empty group it returns `0x56`, and the load takes the legacy speedo and
/// voltage-map path (`_nv060929rm`) instead.
///
/// The three tables are BIT `'P'` version 2 dwords 26, 27 and 28. `_nv037435rm` stores them at
/// VBIOS object `+0x440`/`+0x444`/`+0x448`, and its format reader fetches them only from a
/// token of `0x74` bytes or more (`29d`). A shorter token leaves all three at 0.
///
/// `Some(true)`: all three tables are present and each holds an entry that stock constructs.
/// `Some(false)`: a table is absent, or no entry of it is constructed (legacy path).
/// `None`: the VBIOS has no BIT `'P'` version 2 token, or holds a table this function does not
/// model. Unmodelled tables are versions other than `0x1x`, and headers or entries whose size
/// makes stock fail the whole volt load with `0x40`.
///
/// Not modelled: an entry of a constructed type whose construction fails at run time. Stock
/// frees such an entry; a device of type 1 or 2 also depends on the rail group, a GPIO and a
/// PWM source. Such an entry is counted as constructed here.
///
/// REA records: `reports/vbios-voltage-map-rea/` for the legacy path. Hardware: stock
/// 580.196.07 answers the VOLT 3.x rail and device controls `0x2080b202`/`0x2080b205` on a
/// V100, so it built these groups there (`HANDOFF.md`, section 0-Z).
#[inline(never)]
pub fn read_prom_vbios_volt3x_built(mut rd32: impl FnMut(u64) -> u32) -> Option<bool> {
    // `_nv037435rm` reads BIT 'P' v2 dwords 26.. only with its `29d` format (token > 0x73 bytes).
    const MIN_TOKEN_BYTES: u32 = 0x74;
    const RAIL_SLOT: u32 = 26 * 4;
    const DEVICE_SLOT: u32 = 27 * 4;
    const POLICY_SLOT: u32 = 28 * 4;

    let Some(locate) = prom_bit_perf_group(&mut rd32, MIN_TOKEN_BYTES)? else {
        return Some(false);
    };
    // Stock order: rails, then devices, then policies; the first empty group ends the chain.
    let Some(rails) = PerfGroupTable::at_slot(&mut rd32, locate, RAIL_SLOT)? else {
        return Some(false);
    };
    if !rails.rails_built()? {
        return Some(false);
    }
    let Some(devices) = PerfGroupTable::at_slot(&mut rd32, locate, DEVICE_SLOT)? else {
        return Some(false);
    };
    if !devices.devices_built(&mut rd32)? {
        return Some(false);
    }
    let Some(policies) = PerfGroupTable::at_slot(&mut rd32, locate, POLICY_SLOT)? else {
        return Some(false);
    };
    policies.policies_built(&mut rd32)
}

/// Adapts fallible input to the shared PROM parsers and discards any parse that used a stand-in.
/// Nothing is read after the first failure.
#[derive(Default)]
struct PromReadStatus {
    failed: bool,
}

impl PromReadStatus {
    fn reader(&mut self, mut read: impl FnMut(u64) -> Option<u32>) -> impl FnMut(u64) -> u32 {
        move |addr| {
            let word = if self.failed { None } else { read(addr) };
            self.failed = word.is_none();
            word.unwrap_or(0)
        }
    }

    fn finish<T>(self, result: Option<T>) -> Option<T> {
        if self.failed {
            None
        } else {
            result
        }
    }
}

/// The 20 bytes that `0x20802605` (`_nv058697rm`) copies from OBJVOLT when stock 580.178.04 took
/// the legacy volt load (`_nv060929rm`), i.e. when [`read_prom_vbios_volt3x_built`] is
/// `Some(false)`:
///
/// | Bytes | OBJVOLT | Value |
/// |---|---|---|
/// | 0..4 | `+0x6b0` | speedo: header word 10 when non-zero, else VBIOS field 7 |
/// | 4..8 | `+0x6b8` | speedo version: VBIOS field 8 (`_nv060924rm`) |
/// | 8..12 | `+0x6bc` | voltage-map header byte 4 `& 7` |
/// | 12..14 | `+0x6c0` | header word 5 |
/// | 14 | `+0x6c2` | entry count |
/// | 15 | `+0x6c3` | `0xff`: set before the load, written only for a version `0x10` table |
/// | 16 | `+0x6c4` | header byte 7 |
/// | 17 | `+0x6c5` | header byte 12, `0xff` when the header has none |
/// | 18 | `+0x6c6` | header byte 8 |
/// | 19 | `+0x6c7` | header byte 9, `0xff` when the header has none |
///
/// The voltage map (`_nv000274rm`) is the table at BIT `'P'` version 2 dword 8. `prom` and
/// `fuse` read one BAR0 register each, or return `None` when the read fails.
///
/// `None` when a read failed, or a part is missing or not modelled: stock then leaves the block
/// partly filled. The entry links are not checked: `_nv000274rm` has filled the whole block before
/// `_nv060929rm` follows them, and a refused chain does not clear it. Not
/// modelled either: the registry overrides `RMHwSpeedoOverride`, `RmPmgrSpeedoCoefficient` and
/// `RmPmgrSpeedoOffset`, and the virtualized modes in which stock skips this load (OBJVOLT
/// `+0x14a` clear, from GPU `+0x90e`/`+0x4de2`).
#[inline(never)]
pub fn read_prom_volt_legacy_block(
    prom: impl FnMut(u64) -> Option<u32>,
    fuse: impl FnMut(u64) -> Option<u32>,
) -> Option<[u8; 20]> {
    let mut status = PromReadStatus::default();
    let block = decode_volt_legacy_block(status.reader(prom), fuse);
    status.finish(block)
}

/// [`read_prom_volt_legacy_block`] over a PROM reader that cannot report a failed read.
#[inline(always)]
fn decode_volt_legacy_block(
    mut rd32: impl FnMut(u64) -> u32,
    mut fuse: impl FnMut(u64) -> Option<u32>,
) -> Option<[u8; 20]> {
    const VOLTAGE_MAP_SLOT: u32 = 8 * 4;
    const FIELD_SPEEDO: u8 = 7;
    const FIELD_SPEEDO_VERSION: u8 = 8;

    let (token, image0_end, delta) = prom_bit_perf_v2_token(&mut rd32, VOLTAGE_MAP_SLOT + 4)?;
    let raw = prom_u32(&mut rd32, token + VOLTAGE_MAP_SLOT);
    let map = crate::gpu::vbios_voltage_map::voltage_map20_header_with(
        adjust_prom_ptr(raw, image0_end, delta)?,
        |at| (at < PROM_BYTES).then(|| prom_u8(&mut rd32, at)),
    )?;

    // BIT 'V' version 1 (`3w`): word 0 the field table, word 1 the register table.
    let header = prom_bit_scan(&mut rd32, true)?;
    let (token, _) = prom_token_in_header(&mut rd32, header, (BitTokenId::Virtual, 1), 6)?;
    let fields = u32::from(prom_u16(&mut rd32, token));
    let registers = u32::from(prom_u16(&mut rd32, token + 2));
    let mut field = |id| prom_vfield_fuse(&mut rd32, (fields, registers), id, &mut fuse);
    let version = field(FIELD_SPEEDO_VERSION)?;
    let fused = field(FIELD_SPEEDO)?;
    let speedo = match map.word10 {
        Some(word) if word != 0 => u32::from(word),
        _ => fused,
    };

    let mut block = [0u8; 20];
    crate::le::set::u32(&mut block, 0, speedo);
    crate::le::set::u32(&mut block, 4, version);
    crate::le::set::u32(&mut block, 8, u32::from(map.byte4 & 7));
    crate::le::set::u16(&mut block, 12, map.word5);
    block[14] = map.entry_count;
    block[15] = 0xff;
    block[16] = map.byte7;
    block[17] = map.byte12.unwrap_or(0xff);
    block[18] = map.byte8;
    block[19] = map.byte9.unwrap_or(0xff);
    Some(block)
}

/// VBIOS field `id`, as `_nv000354rm` reads it: the field-table entries (`1b1w`: id, then bits
/// 4:0 low bit, 9:5 high bit, 15:10 register index) with that id, in table order, each appended
/// below the previous one. Both tables have a three-byte header: version, entry size, count.
///
/// `None` when the field is absent, a read fails, or a register is described in a way that is not
/// modelled. A register entry is `1b3d`; only a direct 32-bit access (`_nv000919rm`: type bits
/// 7:5 = 1, 4:3 = 2) to the fuse range is accepted. Stock also has indexed and VGA accesses, which
/// write a register to select the value.
fn prom_vfield_fuse(
    rd32: &mut impl FnMut(u64) -> u32,
    (fields, registers): (u32, u32),
    id: u8,
    fuse: &mut impl FnMut(u64) -> Option<u32>,
) -> Option<u32> {
    const HEADER_BYTES: u32 = 3;
    const FUSE_RANGE: core::ops::Range<u32> = 0x2_1000..0x2_2000;

    if fields == 0 || registers == 0 {
        return None;
    }
    let stride = u32::from(prom_u8(rd32, fields + 1));
    let count = u32::from(prom_u8(rd32, fields + 2));
    let register_stride = u32::from(prom_u8(rd32, registers + 1));
    let register_count = u32::from(prom_u8(rd32, registers + 2));
    let mut value = None;
    let mut i = 0u32;
    while i < count {
        let entry = fields + HEADER_BYTES + i * stride;
        i += 1;
        if prom_u8(rd32, entry) != id {
            continue;
        }
        let bits = u32::from(prom_u16(rd32, entry + 1));
        let (low, high, index) = (bits & 0x1f, bits >> 5 & 0x1f, bits >> 10);
        if high < low || index >= register_count {
            return None;
        }
        let register = registers + HEADER_BYTES + index * register_stride;
        let kind = prom_u8(rd32, register);
        let address = prom_u32(rd32, register + 1);
        if kind >> 5 != 1 || kind >> 3 & 3 != 2 || !FUSE_RANGE.contains(&address) {
            return None;
        }
        let raw = fuse(u64::from(address))?;
        if raw >> 20 == 0xbad || raw == u32::MAX {
            return None;
        }
        let width = high - low + 1;
        let part = raw >> low & (u32::MAX >> (32 - width));
        value = Some(value.unwrap_or(0u32).wrapping_shl(width) | part);
    }
    value
}

/// Classifies the cooler table from a fallible PROM reader. A failed read leaves the fact unknown.
pub fn try_read_prom_vbios_fan_cooler_built(rd32: impl FnMut(u64) -> Option<u32>) -> Option<bool> {
    let mut status = PromReadStatus::default();
    let built = read_prom_vbios_fan_cooler_built(status.reader(rd32));
    status.finish(built)
}

/// Whether stock 580.178.04 builds its Fan 2.x Fan Cooler `BOARDOBJGRP` (`OBJFAN+0x139`
/// `bFan2xEnabled`) from this VBIOS (`BIT 'P'` version 2 dword 22 = slot `0x58`).
///
/// `_nv037435rm` populates the Fan Cooler Table pointer (`0x430`) only from a `BIT 'P'` v2 token
/// wide enough to hold dword 22 (`size >= 0x5c`). `_nv027043rm` -> `_nv000199rm` -> `_nv013029rm`
/// skips `type == 0` (`INVALID`) entries and constructs only types `1` (`ACTIVE`) and `2`
/// (`ACTIVE_PWM`). When the cooler group stays empty, `_nv027043rm` returns `0x56`
/// (`NV_ERR_NOT_SUPPORTED`) and `bFan2xEnabled` stays `0`, so `0x2080852e` returns an empty mask
/// (`NV_OK`) and `0x2080852f` returns `NV_ERR_NOT_SUPPORTED`.
///
/// `Some(true)`: Fan Cooler Table has at least one active entry and all active entries have
/// ordered RPM bounds. This PROM check does not establish runtime cooler identity.
/// `Some(false)`: `BIT 'P'` v2 omits slot `0x58` (`size < 0x5c`), slot `0x58` is `0`, or no entry
/// has type `1` or `2` (passive/headless boards).
/// `None`: no `BIT 'P'` v2 token, an invalid/truncated table, or an oversized table with a cooler.
#[inline(never)]
pub fn read_prom_vbios_fan_cooler_built(mut rd32: impl FnMut(u64) -> u32) -> Option<bool> {
    const FAN_COOLER_SLOT: u32 = 22 * 4;
    const MIN_TOKEN_BYTES: u32 = FAN_COOLER_SLOT + 4;

    let Some(locate) = prom_bit_perf_group(&mut rd32, MIN_TOKEN_BYTES)? else {
        return Some(false);
    };
    let Some(coolers) = PerfGroupTable::at_slot(&mut rd32, locate, FAN_COOLER_SLOT)? else {
        return Some(false);
    };
    coolers.fan_coolers_built(&mut rd32)
}

const PERF_V2: (BitTokenId, u8) = (BitTokenId::Perf, 2);

/// Last usable BIT 'P' v2 token and expansion mapping for its table pointers.
fn prom_bit_perf_v2_token(
    rd32: &mut impl FnMut(u64) -> u32,
    min_size: u32,
) -> Option<(u32, u32, u32)> {
    let header = prom_bit_scan(rd32, true)?;
    prom_perf_token_location(rd32, header, min_size)
}

fn prom_perf_token_location(
    rd32: &mut impl FnMut(u64) -> u32,
    header: BitDirHeader,
    min_size: u32,
) -> Option<(u32, u32, u32)> {
    let (ptr, _) = prom_token_in_header(rd32, header, PERF_V2, min_size)?;
    let (image0_end, delta) = prom_expansion_rom_delta(rd32);
    Some((ptr, image0_end, delta))
}

/// `Some(None)` preserves the group readers' absent-table result for a valid but short 'P' token.
fn prom_bit_perf_group(
    rd32: &mut impl FnMut(u64) -> u32,
    min_size: u32,
) -> Option<Option<(u32, u32, u32)>> {
    let header = prom_bit_scan(rd32, true)?;
    if let Some(location) = prom_perf_token_location(rd32, header, min_size) {
        return Some(Some(location));
    }
    prom_token_in_header(rd32, header, PERF_V2, 0)?;
    Some(None)
}

/// The common header of VBIOS `BIT 'P'` v2 group tables (VOLT 3.x rail/device/policy tables and
/// Fan 2.x cooler table: version, header size, entry size, entry count, and optional byte 4).
#[derive(Clone, Copy)]
struct PerfGroupTable {
    ptr: u32,
    version: u8,
    header_size: u32,
    entry_size: u32,
    count: u32,
    byte4: u8,
}

impl PerfGroupTable {
    /// The table that BIT `'P'` dword `slot` points at. `Some(None)`: the pointer is 0 (stock's
    /// `0x56`, no table). `None`: the pointer or the header lies outside the PROM window.
    fn at_slot(
        rd32: &mut impl FnMut(u64) -> u32,
        (dptr, image0_end, expansion_delta): (u32, u32, u32),
        slot: u32,
    ) -> Option<Option<Self>> {
        let raw = prom_u32(rd32, dptr.checked_add(slot)?);
        if raw == 0 {
            return Some(None);
        }
        let ptr = adjust_prom_ptr(raw, image0_end, expansion_delta)?;
        Self::read(rd32, ptr).map(Some)
    }

    fn read(rd32: &mut impl FnMut(u64) -> u32, ptr: u32) -> Option<Self> {
        if ptr.checked_add(4)? > PROM_BYTES {
            return None;
        }
        let header_size = u32::from(prom_u8(rd32, ptr + 1));
        // The whole declared header must lie inside the window, whatever the entry count.
        if ptr.checked_add(header_size)? > PROM_BYTES {
            return None;
        }
        let byte4 = if header_size >= 5 {
            prom_u8(rd32, ptr + 4)
        } else {
            0
        };
        Some(Self {
            ptr,
            version: prom_u8(rd32, ptr),
            header_size,
            entry_size: u32::from(prom_u8(rd32, ptr + 2)),
            count: u32::from(prom_u8(rd32, ptr + 3)),
            byte4,
        })
    }

    /// The type byte (entry byte 0) of every entry, until `pred` holds for one. `None` when an
    /// entry lies outside the PROM window.
    fn any_entry_type(
        &self,
        rd32: &mut impl FnMut(u64) -> u32,
        pred: impl Fn(u8) -> bool,
    ) -> Option<bool> {
        let mut n = 0u32;
        while n < self.count {
            let entry = self
                .ptr
                .checked_add(self.header_size)?
                .checked_add(n.checked_mul(self.entry_size)?)?;
            if entry.checked_add(self.entry_size)? > PROM_BYTES {
                return None;
            }
            if pred(prom_u8(rd32, entry)) {
                return Some(true);
            }
            n += 1;
        }
        Some(false)
    }

    /// `_nv000277rm` version `0x1x` -> `_nv000915rm`: header of 5 bytes or more, volt-domain
    /// HAL (byte 4) 0 or 1, entry size 7 or more (`0x40` otherwise). Entry `i` is built when
    /// `_nv060958rm(HAL, i)` is non-zero; for HAL 0 and 1 that holds for entry 0, so the group
    /// is built when the table has an entry.
    fn rails_built(&self) -> Option<bool> {
        if self.version & 0xf0 != 0x10
            || self.header_size < 5
            || self.byte4 > 1
            || self.entry_size < 7
        {
            return None;
        }
        if self.count == 0 {
            return Some(false);
        }
        // Entry 0 must lie inside the PROM window; stock would read it before building it.
        let end = self
            .ptr
            .checked_add(self.header_size)?
            .checked_add(self.entry_size)?;
        (end <= PROM_BYTES).then_some(true)
    }

    /// One bit per rail that stock builds: `_nv060958rm` admits entry 0 for HAL 0, and entries 0
    /// and 1 for HAL 1. `None` also when no rail is built or one of them lies outside the PROM
    /// window.
    fn rail_mask(&self) -> Option<u32> {
        if !self.rails_built()? {
            return None;
        }
        let rails = self.count.min(u32::from(self.byte4) + 1);
        let end = self
            .ptr
            .checked_add(self.header_size)?
            .checked_add(rails.checked_mul(self.entry_size)?)?;
        (end <= PROM_BYTES).then_some((1 << rails) - 1)
    }

    /// `_nv000275rm`: version `0x1x` only, header of 4 bytes or more, entry size `0x18` or more
    /// (`0x40` otherwise). Entry types 1 and 2 build a device; other types are skipped.
    fn devices_built(&self, rd32: &mut impl FnMut(u64) -> u32) -> Option<bool> {
        if self.version & 0xf0 != 0x10 || self.header_size < 4 || self.entry_size < 0x18 {
            return None;
        }
        self.any_entry_type(rd32, |t| t == 1 || t == 2)
    }

    /// `_nv000276rm` version `0x1x` branch: header size 4 or 5 and more, entry size 9 or more
    /// (`0x40` otherwise). Entry types 1 to 5 build a policy; other types are skipped.
    fn policies_built(&self, rd32: &mut impl FnMut(u64) -> u32) -> Option<bool> {
        if self.version & 0xf0 != 0x10 || self.header_size < 4 || self.entry_size < 9 {
            return None;
        }
        self.any_entry_type(rd32, |t| (1..=5).contains(&t))
    }

    /// `_nv000199rm` -> `_nv013029rm`: version `0x1x`, header size 4 or more, entry size `0x16`
    /// or more (`0x40` otherwise). Stock reads a 22-byte layout through stride 25 and a
    /// 26-byte layout from stride 26. Both place the RPM pair at row byte 14. Only types
    /// 1 (`ACTIVE`) and 2 (`ACTIVE_PWM`) reach the cooler constructors.
    fn fan_coolers_built(&self, rd32: &mut impl FnMut(u64) -> u32) -> Option<bool> {
        const MAX_FAN_SLOTS: u32 = 32;
        // Stock divergence SD-85: preflight the declared extent before inspecting entries.
        if self.version & 0xf0 != 0x10
            || self.header_size < 4
            || self.entry_size < 0x16
            || !crate::gpu::rom_bit::table_extent_fits(
                PROM_BYTES as usize,
                self.ptr as usize,
                self.header_size as usize,
                self.entry_size as usize,
                self.count as usize,
            )
        {
            return None;
        }
        let mut built = false;
        // The extent check above bounds the stride arithmetic and all RPM reads.
        let mut entry = self.ptr + self.header_size;
        for _ in 0..self.count {
            if matches!(prom_u8(rd32, entry), 1 | 2) {
                // Passive rows consume no slots. The cap applies once we see an active row.
                if self.count > MAX_FAN_SLOTS {
                    return None;
                }
                // _nv013029rm unpacks min then max. Group init runs the sanity callbacks
                // registered by both active constructors, reaching _nv027030rm. It rejects
                // min > max (0x464a53..0x464a61) and gates equality on OBJPMU+0x91a.
                let rpm = prom_u32(rd32, entry + 14);
                if (rpm & 0xffff) > (rpm >> 16) {
                    return None;
                }
                built = true;
            }
            entry += self.entry_size;
        }
        Some(built)
    }
}

/// The board power limits of the VBIOS and the policy that they come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosPwrPolicy {
    pub limits: PwrLimits,
    /// The total GPU power policy. Without it stock refuses to set a limit for policy index 1.
    pub tgp: bool,
}

/// The limits of the TGP policy only, see [`read_prom_vbios_pwr_policy`].
pub fn read_prom_vbios_pwr_limits(rd32: impl FnMut(u64) -> u32) -> Option<PwrLimits> {
    read_prom_vbios_pwr_policy(rd32)
        .filter(|policy| policy.tgp)
        .map(|policy| policy.limits)
}

/// The policy index of the VBIOS Power Policy Table that NVML takes, and its entry.
struct PromPwrPolicyIndex {
    family: u8,
    tgp: bool,
    /// `None` when the index or its entry lies outside the table or the PROM window.
    entry: Option<u32>,
}

/// Reads the board power policy envelope `(min_mw, default_mw, max_mw)` from PROM VBIOS
/// Power Policy Table 3.x (`BIT 'P'` slot `0x2c`, header `+0x0a` = `tgpPolicyIdx`, entry
/// `+2/+6/+10` = `limitMin` / `limitRated` / `limitMax` in mW — matching
/// `gpu::gv100_pmu_tables::pwr_policy_tgp_limits`) or 2.x (`_nv000255rm` 0x20 arm:
/// header `+0x09` = `tgpPolicyIdx`, same entry fields; a class 0 or 7 entry builds no
/// policy and a class above 9 rejects the table).
///
/// Many laptop boards have no TGP policy (index 0xff). Stock copies the header indices into
/// the table that `0x2080a618` returns at `+0x44`, and NVML takes the first one that is not
/// 0xff: TGP (`+0x28`), table entry 8 (`+0x2a`), then table entry 3 (`+0x47`).
#[inline(never)]
pub fn read_prom_vbios_pwr_policy(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosPwrPolicy> {
    let PromPwrPolicyIndex { family, tgp, entry } = prom_pwr_policy_index(&mut rd32)??;
    let entry = entry?;
    let first = prom_u8(&mut rd32, entry);
    if !tgp && first & 0x10 != 0 {
        // Bit 4 is the unit (entry `+6` of the `0x2080a618` reply). NVML reports an error, not
        // limits, when it is set. No known TGP entry has it.
        return None;
    }
    if family == 0x20 {
        // `_nv000255rm` builds no policy for a class 0 or 7 entry and rejects the table for
        // any other class above 9, so the index must name a built policy.
        let class = first & 0x0f;
        if class == 0 || class == 7 || class > 9 {
            return None;
        }
    }
    let limits = PwrLimits {
        min_mw: prom_u32(&mut rd32, entry + 2),
        default_mw: prom_u32(&mut rd32, entry + 6),
        max_mw: prom_u32(&mut rd32, entry + 10),
    };
    // Laptop GP107 and GP108 images hold 5001 W as "no limit", and stock reports it.
    (limits.is_ordered() && limits.max_mw <= 10_000_000).then_some(VbiosPwrPolicy { limits, tgp })
}

/// Whether the VBIOS names no board power limit, so that stock 580.178.04 has none to report:
/// no Power Policy Table (`_nv000255rm` returns 0x56), a version 0x1x table (it builds no
/// policy), or a 2.x or 3.x table with 0xff in each index that NVML reads. `None`: a read
/// failed, or the table is not understood. That is not "no limit".
pub fn try_read_prom_vbios_no_pwr_limit(rd32: impl FnMut(u64) -> Option<u32>) -> Option<bool> {
    let mut status = PromReadStatus::default();
    let mut rd32 = status.reader(rd32);
    // This comes first: the index lookup ends with the check that the device is still there.
    let usable = last_perf_token_is_usable(&mut rd32);
    let no_limit = match prom_pwr_policy_index(&mut rd32) {
        Some(None) => usable.then_some(true),
        index => index.map(|_| false),
    };
    drop(rd32);
    status.finish(no_limit)
}

/// The lookups skip a `BIT 'P'` token that is refused. When that is the last one, it may have
/// held the table, so an earlier token does not show that there is none.
fn last_perf_token_is_usable(rd32: &mut impl FnMut(u64) -> u32) -> bool {
    prom_bit_scan(rd32, true).is_some_and(|header| {
        let mut read = |at| prom_byte_opt(rd32, at);
        header
            .find_last_token(&mut read, PROM_BYTES as usize, PERF_V2)
            .is_some()
    })
}

/// Finds the policy index that NVML takes. `Some(None)`: the VBIOS names no policy. `None`: the
/// image or the table is not usable.
fn prom_pwr_policy_index(rd32: &mut impl FnMut(u64) -> u32) -> Option<Option<PromPwrPolicyIndex>> {
    const PWR_POLICY_SLOT: u32 = 0x2c;
    let Some((dptr, image0_end, expansion_delta)) = prom_bit_perf_group(rd32, PWR_POLICY_SLOT + 4)?
    else {
        return Some(None);
    };
    let pwr_policy_raw = prom_u32(rd32, dptr + PWR_POLICY_SLOT);
    if pwr_policy_raw == 0 {
        return Some(None);
    }

    let ptr = adjust_prom_ptr(pwr_policy_raw, image0_end, expansion_delta)?;
    if ptr.checked_add(4)? > PROM_BYTES {
        return None;
    }
    let ver = prom_u8(rd32, ptr);
    // 3.x is `_nv013040rm`; 2.x is `_nv000255rm`'s 0x20 arm. 0x1x builds no policy and 0x4x
    // has its own parser (`_nv013041rm`), which is not modelled here.
    let family = ver & 0xf0;
    // Header offsets of the policy indices in NVML's order, each with the smallest header
    // from which stock reads it.
    let (idx_offs, min_ent_sz): (&[(u32, u32)], u32) = match family {
        0x30 => (&[(0x0a, 0x0b), (0x26, 0x27), (0x0d, 0x0e)], 14),
        0x20 => (&[(0x09, 0x0b), (0x0e, 0x1f)], 22),
        0x10 => return Some(None),
        _ => return None,
    };
    let hdr_sz = u32::from(prom_u8(rd32, ptr + 1));
    let ent_sz = u32::from(prom_u8(rd32, ptr + 2));
    let ent_cnt = u32::from(prom_u8(rd32, ptr + 3));
    if hdr_sz <= 0x0a
        || ent_sz < min_ent_sz
        || ent_cnt == 0
        || ent_cnt > 32
        || ptr.checked_add(hdr_sz)? > PROM_BYTES
    {
        return None;
    }
    // The first index that is not 0xff decides, even when its entry is unusable.
    let mut found = None;
    let mut nth = 0usize;
    for &(off, min_hdr) in idx_offs {
        if hdr_sz < min_hdr {
            continue;
        }
        let idx = u32::from(prom_u8(rd32, ptr + off));
        if idx != 0xff {
            found = Some((nth, idx));
            break;
        }
        nth += 1;
    }
    let Some((nth, idx)) = found else {
        // `_nv013040rm` refuses a header below 0x1e bytes. A table that leaves the PROM window
        // is damaged. A device that is gone also reads 0xff, so the version must still be there.
        let refused =
            (family == 0x30 && hdr_sz < 0x1e) || ptr + hdr_sz + ent_cnt * ent_sz > PROM_BYTES;
        return (!refused && prom_u8(rd32, ptr) == ver).then_some(None);
    };
    let entry = ptr + hdr_sz + idx * ent_sz;
    Some(Some(PromPwrPolicyIndex {
        family,
        tgp: nth == 0,
        entry: (idx < ent_cnt && entry + 14 <= PROM_BYTES).then_some(entry),
    }))
}

/// VBIOS-discovered TI INA3221 board power monitor coordinates (`BIT 'P'` slot `0x28`
/// Power Sensors v2.0 + `DCB+0x12` I2C Devices + `DCB+0x04` I2C Port table), verified
/// against 580.178.04 `_nv013039rm` (`1b5d`, type `0x4e`) and `_nv053413rm` (`bUseFx8_8`).
///
/// `shunts_fxp8_8` stores each channel's shunt resistance normalized to UFXP8.8 milliohms
/// (`1/256 mOhm`, e.g., `0x0500` = `5.0 mOhm`, `0x0100` = `1.0 mOhm`, `0` = disabled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosIna3221 {
    pub port: u8,
    pub addr_7bit: u8,
    pub shunts_fxp8_8: [u16; 3],
}

/// Reads the primary TI INA3221 power monitor's PMGR I2C port, 7-bit address, and
/// per-channel shunt resistances (mOhm) from VBIOS PROM tables through 32-bit BAR0
/// reads with no stack ROM buffer.
#[inline(never)]
pub fn read_prom_vbios_ina3221(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosIna3221> {
    const PWR_SENSORS_SLOT: u32 = 0x28;
    const DCB_SIGNATURE: u32 = 0x4edc_bdcb;
    const PWR_DEV_CLASS_I2C: u8 = 0x01;
    const I2C_DEV_TYPE_INA3221: u8 = 0x4e;

    // 1. Locate DCB 4.x header (`0x36`), I2C port table (`DCB+0x04`), and I2C devices (`DCB+0x12`).
    let dcb = u32::from(prom_u16(&mut rd32, 0x36));
    if dcb == 0 || dcb.checked_add(0x14)? > PROM_BYTES {
        return None;
    }
    if prom_u32(&mut rd32, dcb + 6) != DCB_SIGNATURE {
        return None;
    }
    let i2c_ports = u32::from(prom_u16(&mut rd32, dcb + 4));
    let i2c_devs = u32::from(prom_u16(&mut rd32, dcb + 0x12));
    if i2c_ports == 0
        || i2c_devs == 0
        || i2c_ports.checked_add(4)? > PROM_BYTES
        || i2c_devs.checked_add(4)? > PROM_BYTES
    {
        return None;
    }
    let ports_ver = prom_u8(&mut rd32, i2c_ports);
    let ports_hsz = u32::from(prom_u8(&mut rd32, i2c_ports + 1));
    let ports_cnt = u32::from(prom_u8(&mut rd32, i2c_ports + 2));
    let ports_esz = u32::from(prom_u8(&mut rd32, i2c_ports + 3));
    let devs_hsz = u32::from(prom_u8(&mut rd32, i2c_devs + 1));
    let devs_cnt = u32::from(prom_u8(&mut rd32, i2c_devs + 2));
    let devs_esz = u32::from(prom_u8(&mut rd32, i2c_devs + 3));
    if ports_hsz < 6
        || ports_esz < 4
        || ports_cnt == 0
        || ports_cnt > 32
        || i2c_ports.checked_add(ports_hsz)? > PROM_BYTES
        || devs_hsz < 4
        || devs_esz < 4
        || devs_cnt == 0
        || devs_cnt > 32
    {
        return None;
    }
    // DCB 4.x I2C port table header +4/+5 carry the primary and secondary logical I2C ports
    // selected by bit 20 of each DCB I2C Devices entry (`_nv060134rm` `0x25a8f2..0x25a915`).
    let primary_i2c_port = u32::from(prom_u8(&mut rd32, i2c_ports + 4) & 0x0f);
    let secondary_i2c_port = u32::from(prom_u8(&mut rd32, i2c_ports + 5) & 0x0f);

    // 2. Locate Power Sensors / Devices Table v2.0 at `BIT 'P'` slot `0x28`.
    if let Some((dptr, image0_end, expansion_delta)) =
        prom_bit_perf_v2_token(&mut rd32, PWR_SENSORS_SLOT + 4)
    {
        let raw_ptr = prom_u32(&mut rd32, dptr + PWR_SENSORS_SLOT);
        let ptr = adjust_prom_ptr(raw_ptr, image0_end, expansion_delta)?;
        if ptr.checked_add(4)? > PROM_BYTES {
            return None;
        }
        let ver = prom_u8(&mut rd32, ptr);
        let hsz = u32::from(prom_u8(&mut rd32, ptr + 1));
        let esz = u32::from(prom_u8(&mut rd32, ptr + 2));
        let ecnt = u32::from(prom_u8(&mut rd32, ptr + 3));
        if ver < 0x20 || hsz < 4 || esz < 13 || ecnt == 0 || ecnt > 32 {
            return None;
        }

        let mut idx = 0u32;
        while idx < ecnt {
            let eo = ptr.checked_add(hsz)?.checked_add(idx.checked_mul(esz)?)?;
            idx += 1;
            if eo.checked_add(13)? > PROM_BYTES {
                break;
            }
            if (prom_u8(&mut rd32, eo) & 0x0f) != PWR_DEV_CLASS_I2C {
                continue;
            }
            let dev_idx = u32::from(prom_u8(&mut rd32, eo + 1));
            if dev_idx >= devs_cnt {
                continue;
            }
            let dev_off = i2c_devs
                .checked_add(devs_hsz)?
                .checked_add(dev_idx.checked_mul(devs_esz)?)?;
            if dev_off.checked_add(4)? > PROM_BYTES {
                continue;
            }
            if prom_u8(&mut rd32, dev_off) != I2C_DEV_TYPE_INA3221 {
                continue;
            }
            let addr_8bit = prom_u8(&mut rd32, dev_off + 1);
            let addr_7bit = addr_8bit >> 1;
            if (addr_8bit & 1) != 0 || !(0x40..=0x43).contains(&addr_7bit) {
                continue;
            }
            let logical_port = if (prom_u8(&mut rd32, dev_off + 2) & 0x10) != 0 {
                secondary_i2c_port
            } else {
                primary_i2c_port
            };
            if logical_port == 0x0f || logical_port >= ports_cnt {
                continue;
            }
            let port_off = i2c_ports
                .checked_add(ports_hsz)?
                .checked_add(logical_port.checked_mul(ports_esz)?)?;
            if port_off.checked_add(4)? > PROM_BYTES {
                continue;
            }
            let raw_port = prom_u32(&mut rd32, port_off);
            let Some(port) =
                crate::gpu::rom_dcb::DcbI2cEntry::decode_for_version(ports_ver, raw_port)
                    .pmgr_i2c_port()
            else {
                continue;
            };
            // `_nv013039rm` `0x296f7d` / `_nv053413rm` `0x97ba1e..0x97bab2`: bit 8 of `d0`
            // (`entry[2] & 0x01`) selects UFXP8.8 mOhm (`1/256 mOhm`, Pascal/Volta) vs
            // integer mOhm (`0`, Maxwell). Normalize both encodings to UFXP8.8 mOhm.
            let use_fxp8_8 = (prom_u8(&mut rd32, eo + 2) & 0x01) != 0;
            let raw_shunts = [
                prom_u16(&mut rd32, eo + 5),
                prom_u16(&mut rd32, eo + 7),
                prom_u16(&mut rd32, eo + 9),
            ];
            let mut shunts_fxp8_8 = [0u16; 3];
            let mut valid = true;
            let mut c = 0usize;
            while c < 3 {
                let raw = raw_shunts[c];
                if use_fxp8_8 {
                    if raw > 100u16 << 8 {
                        valid = false;
                    }
                    shunts_fxp8_8[c] = raw;
                } else {
                    if raw > 100 {
                        valid = false;
                    }
                    shunts_fxp8_8[c] = raw.wrapping_shl(8);
                }
                c += 1;
            }
            let has_nonzero = shunts_fxp8_8.iter().any(|&s| s > 0);
            if valid && has_nonzero {
                return Some(VbiosIna3221 {
                    port,
                    addr_7bit,
                    shunts_fxp8_8,
                });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn read_prom_bios_version_parses_bit_biosdata() {
        let mut prom = [0u8; 0x300];
        // BIT header at 0x1b0 (matching live GV100 VBIOS 88.00.80.00.01).
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12; // header_size
        prom[0x1b9] = 6; // token_size
        prom[0x1ba] = 1; // token_entries
                         // Token 0 at 0x1bc: 'B' (0x42), ver=2, size=0x2c, ptr=0x023e
        prom[0x1bc..0x1c2].copy_from_slice(&[0x42, 0x02, 0x2c, 0x00, 0x3e, 0x02]);
        // BIOSDATA at 0x23e: bios_version = 0x8800_8000, oem_version = 0x01
        prom[0x23e..0x242].copy_from_slice(&0x8800_8000u32.to_le_bytes());
        prom[0x242] = 0x01;

        let got = read_prom_bios_version(|addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        });
        assert_eq!(got, Some((0x8800_8000, 0x01)));

        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&2u32.to_le_bytes());
        params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut nested = [0u8; 16];
        nested[0..4].copy_from_slice(&0u32.to_le_bytes());
        nested[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            bios_info_v1_with_version(0x8800_8000, 0x01, &params, &mut nested),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([nested[4], nested[5], nested[6], nested[7]]),
            0x8800_8000
        );
        assert_eq!(
            u32::from_le_bytes([nested[12], nested[13], nested[14], nested[15]]),
            0x01
        );
    }

    /// PROM with a BIT header at 0x1b0 holding one token `(id, version, size, ptr)` whose
    /// data starts at 0x400 with byte 0x43 = `flags`.
    fn prom_with_token(id: u8, version: u8, size: u16, flags: u8) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let s = size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[id, version, s[0], s[1], 0x00, 0x04]);
        prom[0x400 + 0x43] = flags;
        prom
    }

    /// PROM with a checksummed BIT header, one `'P'` token (`version`, `size`) at 0x400 whose
    /// dword 17 is `table`, and `bytes` written at `table` when it falls inside the array.
    fn prom_with_perf_test_spec(version: u8, size: u16, table: u32, bytes: &[u8]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        bit_header_at(&mut prom, 0x1b0, 12, 6, 1, true);
        let s = size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', version, s[0], s[1], 0x00, 0x04]);
        prom[0x444..0x448].copy_from_slice(&table.to_le_bytes());
        let at = table as usize;
        if at != 0 && at + bytes.len() <= prom.len() {
            prom[at..at + bytes.len()].copy_from_slice(bytes);
        }
        prom
    }

    /// The reply bytes for a PERF TEST SPEC table, or `None`.
    fn perf_test_spec_of(prom: &[u8]) -> Option<[u8; 20]> {
        read_prom_perf_test_spec(prom_reader(prom)).map(|spec| spec.reply)
    }

    fn hex20(text: &str) -> [u8; 20] {
        let mut out = [0u8; 20];
        for (index, byte) in text.split_whitespace().enumerate() {
            out[index] = u8::from_str_radix(byte, 16).unwrap();
        }
        out
    }

    /// Stock replies with the 2-byte padding shown as `00`: the Quadro K1200 and Tesla M10
    /// replies captured under stock by SAFry76 (#1382), and the GTX 750 Ti reply of stock's
    /// own instructions under Unicorn. The tables are rebuilt from those replies.
    #[test]
    fn perf_test_spec_matches_the_qualified_stock_replies() {
        let cases: [(&[u8], &str); 3] = [
            (
                &[
                    0x10, 0x0e, 0x4c, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x01, 0x82, 0x00, 0x1e,
                    0x51,
                ],
                "00 4c 00 00 00 00 00 00 3f 42 0f 00 01 82 00 1e 00 51 00 00",
            ),
            (
                &[0x10, 0x0e, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00",
            ),
            (
                &[
                    0x10, 0x0e, 0x45, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x02, 0x82, 0x00, 0x1e,
                    0x47,
                ],
                "00 45 00 00 00 00 00 00 3f 42 0f 00 02 82 00 1e 00 47 00 00",
            ),
        ];
        for (table, reply) in cases {
            let prom = prom_with_perf_test_spec(2, 0x68, 0x500, table);
            assert_eq!(perf_test_spec_of(&prom), Some(hex20(reply)));
        }
    }

    /// Stock (`_nv000248rm`) ignores the version byte, takes size 13 as the short form (no byte
    /// 13) and any size from 14 up as the long form.
    #[test]
    fn perf_test_spec_header_size_selects_the_form_and_the_version_is_ignored() {
        let long = [
            0x10, 0x0e, 0x45, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x02, 0x82, 0x00, 0x1e, 0x47,
        ];
        let expected = hex20("00 45 00 00 00 00 00 00 3f 42 0f 00 02 82 00 1e 00 47 00 00");
        let mut short = long;
        short[1] = 0x0d;
        let mut short_reply = expected;
        short_reply[17] = 0;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &short);
        assert_eq!(perf_test_spec_of(&prom), Some(short_reply));
        let mut version = long;
        version[0] = 0x20;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &version);
        assert_eq!(perf_test_spec_of(&prom), Some(expected));
        let mut wide = long;
        wide[1] = 0x40;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &wide);
        assert_eq!(perf_test_spec_of(&prom), Some(expected));
    }

    /// No record, so the reply keeps zero fields: a header size below 13 (stock returns 0xffff
    /// and writes nothing), a table past the PROM window (stock's unpack fails), pointer 0
    /// (stock reads the image header at offset 0; not reproduced), a `'P'` token too short for
    /// dword 17, and a version 1 token.
    #[test]
    fn perf_test_spec_is_absent_for_unusable_tables() {
        let mut small = [0u8; 14];
        small[0] = 0x10;
        small[1] = 0x0c;
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, 0x500, &small)),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, 0, &[])),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, PROM_BYTES - 10, &[])),
            None
        );
        let table = [0x10, 0x0e, 0x45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x47];
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x44, 0x500, &table)),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(1, 0x68, 0x500, &table)),
            None
        );
        assert_eq!(read_prom_perf_test_spec(|_| 0), None);
    }

    fn prom_reader(prom: &[u8]) -> impl FnMut(u64) -> u32 + '_ {
        move |addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        }
    }

    /// Writes a BIT header at `off`. With `fix_checksum`, the last byte of `hdr_sz`
    /// makes the header sum to zero modulo 256.
    fn bit_header_at(
        prom: &mut [u8],
        off: usize,
        hdr_sz: u8,
        tok_sz: u8,
        tok_cnt: u8,
        fix_checksum: bool,
    ) {
        prom[off..off + 12].fill(0);
        prom[off..off + 6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[off + 8] = hdr_sz;
        prom[off + 9] = tok_sz;
        prom[off + 10] = tok_cnt;
        if fix_checksum && hdr_sz >= 12 {
            let mut sum = 0u8;
            let mut k = 0usize;
            while k < usize::from(hdr_sz) {
                sum = sum.wrapping_add(prom[off + k]);
                k += 1;
            }
            let last = off + usize::from(hdr_sz) - 1;
            prom[last] = prom[last].wrapping_sub(sum);
        }
    }

    /// The unchecked scanner treats the first signature as authoritative and stops on
    /// unusable sizes; the checked scanner skips it and finds the next usable header.
    #[test]
    fn prom_bit_header_stops_where_the_checked_scan_continues() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 0, 6, 1, false);
        bit_header_at(&mut prom, 0x200, 12, 6, 1, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), None);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x200, 12, 6, 1)));

        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 5, 1, false);
        bit_header_at(&mut prom, 0x300, 12, 8, 2, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), None);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x300, 12, 8, 2)));
    }

    /// A sizes-valid header with a bad checksum is returned by the unchecked scanner
    /// but skipped by the checked one.
    #[test]
    fn prom_bit_header_checked_skips_a_bad_checksum_only() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, false);
        bit_header_at(&mut prom, 0x240, 12, 6, 2, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), Some((0x100, 12, 6, 1)));
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x240, 12, 6, 2)));

        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, false);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), None);
    }

    /// Both scanners accept a checksummed header at a live-VBIOS-like offset.
    #[test]
    fn prom_bit_header_accepts_a_checksummed_header() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x1b0, 16, 8, 64, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), Some((0x1b0, 16, 8, 64)));
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x1b0, 16, 8, 64)));
    }

    #[test]
    fn checked_prom_skips_unsupported_counts_before_checksum() {
        const LARGE_HEADER: usize = 0xf80;
        let mut rom = [0u8; LARGE_HEADER + 0x90 + 65 * 6];
        bit_header_at(&mut rom, 0xf40, 12, 6, 0, true);
        // The usable header sits inside the larger header's cross-page checksum span.
        bit_header_at(&mut rom, 0xfc0, 12, 6, 1, true);
        bit_header_at(&mut rom, LARGE_HEADER, 0x90, 6, 65, true);
        assert_eq!(prom_bit_header(&mut prom_reader(&rom)), None);
        let mut read = prom_reader(&rom);
        assert_eq!(
            prom_bit_header_checked(&mut |addr| {
                assert!(addr < PROM_BASE + 0x1000);
                read(addr)
            }),
            Some((0xfc0, 12, 6, 1))
        );
        assert!(crate::gpu::rom_bit::is_valid_bit_header_at(
            &rom,
            LARGE_HEADER
        ));
        assert!(!crate::gpu::rom_bit::is_valid_bit_header_at(
            &rom[..rom.len() - 1],
            LARGE_HEADER
        ));
        assert!(!crate::gpu::rom_bit::is_valid_bit_header_at(
            &rom,
            usize::MAX
        ));
    }

    /// `_nv037435rm`: `'i'` v2 with more than 0x43 data bytes sets the gate from byte 0x43;
    /// anything else leaves it unset.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_bit_info_v2_byte_0x43() {
        let p = prom_with_token(b'i', 2, 0x44, 0xfe);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_token(b'i', 2, 0x8b, 0x01);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_token(b'i', 2, 0x43, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'i', 1, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'B', 2, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        assert_eq!(read_prom_vbios_ecc_capable(|_| 0), None);
    }

    /// ECC is on with all six unit bits, bit 4 of `0x9a050c` and a VBIOS gate that is not closed (`0x3f100` and `0x111`
    /// in stock's V100 trace [O]), and off only without any of the six and with a gate that is there and open.
    #[test]
    fn gv100_ecc_units_are_unknown_unless_every_read_agrees() {
        let open = prom_with_token(b'i', 2, 0x44, 0x01);
        let closed = prom_with_token(b'i', 2, 0x44, 0xfe);
        let missing = prom_with_token(b'i', 1, 0x44, 0x01);
        // All ones up to the BIT header, and as the word that holds the gate byte.
        let (mut padded, mut blank, mut fault) = (open, open, open);
        padded[..0x1b0].fill(0xff);
        blank[0x440..0x444].fill(0xff);
        // Data at 0x402: the gate is byte 1 of the word at 0x444, which is odd in this PRI error word.
        fault[0x1c0] = 0x02;
        fault[0x444..0x448].copy_from_slice(&0xbadf_1100u32.to_le_bytes());
        let read = |readout: Option<u32>, control: Option<u32>, prom: &[u8], fail: Option<u64>| {
            let mut asked = 0;
            let units = read_gv100_ecc_units(false, |addr| match addr {
                0x40_9660 => {
                    asked += 1;
                    readout
                }
                0x9a_050c => control,
                _ => (fail != Some(addr)).then(|| prom_reader(prom)(addr)),
            });
            assert_eq!(asked, 1);
            units
        };
        const ON: Option<u32> = Some(0x3_f100);
        const OFF: Option<u32> = Some(0x100);
        const CONTROL: Option<u32> = Some(0x111);
        // `disable_ecc=1`: no register is read.
        assert_eq!(read_gv100_ecc_units(true, |_| panic!()), None);
        let proms = [&open, &padded, &missing, &closed, &blank, &fault];
        let each = |readout| proms.map(|prom| read(readout, CONTROL, prom, None));
        assert_eq!(
            each(ON),
            [Some(true), Some(true), Some(true), None, None, None]
        );
        assert_eq!(
            each(OFF),
            [Some(false), Some(false), None, None, None, None]
        );
        assert_eq!(read(Some(0), CONTROL, &open, None), Some(false));
        for readout in [ON, OFF] {
            assert_eq!(read(readout, CONTROL, &open, Some(PROM_BASE)), None);
        }
        // Bit 4 of `0x9a050c`, not bit 0, and only for "on".
        assert_eq!(read(ON, Some(0x10), &open, None), Some(true));
        for control in [Some(0x101), None, Some(u32::MAX), Some(0xbadf_1110)] {
            assert_eq!(read(ON, control, &open, None), None, "{control:x?}");
            assert_eq!(read(OFF, control, &open, None), Some(false));
        }
        assert_eq!(read(None, CONTROL, &open, None), None);
        let mixed = (12..18).flat_map(|bit| [0x100 | 1 << bit, 0x3_f100 & !(1 << bit)]);
        for readout in mixed.chain([u32::MAX, 0xbad0_0000, 0xbadf_0100]) {
            let units = read(Some(readout), CONTROL, &open, None);
            assert_eq!(units, None, "{readout:#x}");
        }
    }

    /// `0x20800133` as in stock `_nv057868rm`: the configured mode from `EEN`, the default from bit 3 of byte 0x25 of
    /// the `'i'` token that opened the ECC gate, NOT_SUPPORTED without a valid `EEN`, an open gate or a clean read.
    #[test]
    fn ecc_modes_come_from_een_and_the_vbios_default_bit() {
        use crate::gpu::gp100_inforom::Gp100InfoRom;
        const NONE: EccModes = Err(status::NOT_SUPPORTED);
        let [mut on, mut invalid] = [Gp100InfoRom::EMPTY; 2];
        (on.een_valid, on.een_on, invalid.een_on) = (true, Some(true), Some(true));
        let modes = |ir, prom: &[u8]| read_ecc_modes(ir, |a| Some(prom_reader(prom)(a)));
        let prom = |tokens: &[_], default: u8| {
            let mut prom = prom_with_tokens(6, tokens);
            prom[0x425] = default;
            prom
        };
        const OPEN: (u8, u8, u16, u32) = (b'i', 2, 0x60, 0x400);
        assert_eq!(modes(Some(&invalid), &prom(&[OPEN], 8)), NONE);
        assert_eq!(modes(None, &prom(&[OPEN], 8)), NONE);
        let closed = (b'i', 2, 0x60, 0x500); // the gate is open at 0x400 and closed at 0x500
        let (least, short) = ((b'i', 2, 0x44, 0x400), |v, size| (b'i', v, size, 0x500));
        for (tokens, want) in [
            (&[short(2, 0x43), least][..], Ok((true, Some(true)))),
            (&[closed, OPEN], Ok((true, Some(true)))),
            (&[OPEN, short(3, 0x60)], Ok((true, Some(true)))),
            (&[OPEN, closed], NONE),
            (&[OPEN, short(2, 0x25)], NONE),
            (&[(b'i', 2, 0x43, 0x400)], NONE),
            (&[(b'i', 1, 0x60, 0x400)], NONE),
            (&[], NONE),
        ] {
            assert_eq!(modes(Some(&on), &prom(tokens, 8)), want, "{tokens:x?}");
        }
        // A failed read, all ones or a PRI error word where one of the two bytes is, here 0x427 and 0x445.
        let mut good = prom(&[(b'i', 2, 0x60, 0x402)], 0);
        (good[0x427], good[0x445]) = (8, 1);
        assert_eq!(modes(Some(&on), &good), Ok((true, Some(true))));
        // Without the first, `EEN` and the gate are still known, but not the default.
        for (at, want) in [(0x424, Ok((true, None))), (0x444, NONE)] {
            for word in [u32::MAX, 0xbadf_1100] {
                let mut bad = good;
                bad[at..at + 4].copy_from_slice(&word.to_le_bytes());
                assert_eq!(modes(Some(&on), &bad), want, "{at:#x} {word:#x}");
            }
            let failing = |a| (a != PROM_BASE + at as u64).then(|| prom_reader(&good)(a));
            assert_eq!(read_ecc_modes(Some(&on), failing), want);
        }
    }

    /// PROM with a BIT header at 0x1b0 and `tok_sz`-byte token entries
    /// `(id, version, size, data pointer)`; byte 0x43 of the data at 0x400 is `0x01` and of
    /// the data at 0x500 is `0xfe`.
    fn prom_with_tokens(tok_sz: u8, tokens: &[(u8, u8, u16, u32)]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = tok_sz;
        prom[0x1ba] = tokens.len() as u8;
        let mut p = 0x1bc;
        for &(id, version, size, ptr) in tokens {
            let s = size.to_le_bytes();
            prom[p..p + 4].copy_from_slice(&[id, version, s[0], s[1]]);
            let ptr = ptr.to_le_bytes();
            let n = if tok_sz >= 8 { 4 } else { 2 };
            prom[p + 4..p + 4 + n].copy_from_slice(&ptr[..n]);
            p += usize::from(tok_sz);
        }
        prom[0x400 + 0x43] = 0x01;
        prom[0x500 + 0x43] = 0xfe;
        prom
    }

    /// 8-byte entries carry 32-bit pointers; an `'i'` token after other tokens is found;
    /// data that does not fit the 1 MiB PROM window is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_entry_layouts_and_bounds() {
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(
            6,
            &[
                (b'B', 2, 0x2c, 0x23e),
                (b'2', 1, 4, 0x300),
                (b'i', 2, 0x8b, 0x500),
            ],
        );
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x43)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x44)]);
        assert_eq!(
            read_prom_vbios_ecc_capable(|a| {
                if a == 0x30_0000 + 0x10_0000 - 4 {
                    0x0100_0000
                } else {
                    prom_reader(&p)(a)
                }
            }),
            Some(true)
        );
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    /// `_nv037435rm` visits every token: +0x2c2 stays set once a v2 `'i'` token above 0x43
    /// bytes set it, +0x53c follows the last `'i'` token handled, version > 2 is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_every_info_token() {
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 2, 0x40, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 1, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x500), (b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x40, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    /// P106-090 VBIOS `86.06.5B.00.0A` BIT `'P'` v2 slot `0x2c` Power Policy Table 3.x:
    /// header `30 27 36 14 14 00 14 00 0a 0f 02 ...` (`hs=0x27`, `es=0x36`, `n=0x14`,
    /// `tgpPolicyIdx=2`), entry 2 limits 60000 / 75000 / 75000 mW. Stock 580.196.07
    /// `nvidia-smi -q` reports Min 60.00 W, Default/Current/Max 75.00 W [O].
    #[test]
    fn read_prom_vbios_pwr_limits_reads_p106_tgp_policy_and_rejects_bad_tables() {
        fn put_u32(buf: &mut [u8], off: usize, value: u32) {
            buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
        }
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 6, 2, true);
        // BIT 'P' v2, data size 0x9c, pointer 0x200: slot 0x2c -> table at 0x300.
        prom[0x10c..0x112].copy_from_slice(&[0x50, 2, 0x9c, 0x00, 0x00, 0x02]);
        prom[0x112..0x118].copy_from_slice(&[b'P', 2, 4, 0, 0x60, 0x02]);
        put_u32(&mut prom, 0x200 + 0x2c, 0x300);
        prom[0x300..0x30b].copy_from_slice(&[
            0x30, 0x27, 0x36, 0x14, 0x14, 0x00, 0x14, 0x00, 0x0a, 0x0f, 0x02,
        ]);
        let entry = 0x300 + 0x27 + 2 * 0x36;
        put_u32(&mut prom, entry + 2, 60_000);
        put_u32(&mut prom, entry + 6, 75_000);
        put_u32(&mut prom, entry + 10, 75_000);
        assert_eq!(
            read_prom_vbios_pwr_limits(prom_reader(&prom)),
            Some(PwrLimits {
                min_mw: 60_000,
                default_mw: 75_000,
                max_mw: 75_000,
            })
        );

        // Power Policy 2.x (`_nv000255rm` 0x20 arm): TGP index at header +0x09 and the same
        // entry fields. EVGA GTX 750 Ti 82.07.55.00.50 [E]: stock 0x2080a618 entry 2 is
        // 30000/52000/52000 mW and 0x2080a61f answers 52000.
        let mut prom2 = prom;
        prom2[0x300..0x304].copy_from_slice(&[0x20, 0x1f, 0x29, 0x03]);
        prom2[0x309] = 2;
        let e2 = 0x300 + 0x1f + 2 * 0x29;
        prom2[e2] = 0x11; // class 1
        put_u32(&mut prom2, e2 + 2, 30_000);
        put_u32(&mut prom2, e2 + 6, 52_000);
        put_u32(&mut prom2, e2 + 10, 60_000);
        assert_eq!(
            read_prom_vbios_pwr_limits(prom_reader(&prom2)),
            Some(PwrLimits {
                min_mw: 30_000,
                default_mw: 52_000,
                max_mw: 60_000,
            })
        );
        // 0xff leaves the index at +0x0e, here the empty entry 0; class 0 and 7 build no policy; class 10 rejects the table.
        for (idx, class) in [(0xff, 0x11), (2, 0x00), (2, 0x07), (2, 0x1a)] {
            let mut b = prom2;
            b[0x309] = idx;
            b[e2] = class;
            assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&b)), None);
        }
        // A 2.x entry shorter than 22 bytes is not a policy entry.
        let mut short2 = prom2;
        short2[0x302] = 0x15;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&short2)), None);

        // Out-of-range tgpPolicyIdx, malformed bounds and absent slot fall back to None.
        let mut bad_idx = prom;
        bad_idx[0x30a] = 0x14;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&bad_idx)), None);
        let mut bad_bounds = prom;
        put_u32(&mut bad_bounds, entry + 6, 50_000);
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&bad_bounds)), None);
        let mut no_slot = prom;
        put_u32(&mut no_slot, 0x200 + 0x2c, 0);
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&no_slot)), None);
        let mut short = prom;
        short[0x10e] = 0x2c;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&short)), None);
    }

    /// Laptop boards without a TGP policy (index 0xff). The headers and entries are the bytes
    /// of the VBIOS images, and the limits are the entries that stock 580.178.04 `0x2080a618`
    /// returns for them offline [E]. GTX 850M `82.07.47.00.05` also prints 7.98 / 32.20 /
    /// 100.00 W under stock `nvidia-smi -q` [O].
    #[test]
    fn read_prom_vbios_pwr_policy_follows_nvml_past_a_missing_tgp_index() {
        const GTX_850M: (&[u8], u8, u32) = (
            &[
                0x20, 0x1f, 0x29, 0x09, 0x21, 0x00, 0x03, 0x0a, 0x06, 0xff, 0xff, 0xf4, 0x01, 0xff,
                0x00,
            ],
            0xc6,
            0,
        );
        const GTX_960M: (&[u8], u8, u32) = (
            &[
                0x30, 0x1e, 0x2e, 0x0f, 0x64, 0x00, 0x64, 0x00, 0x0a, 0x06, 0xff, 0xff, 0xff, 0x02,
            ],
            0x02,
            2,
        );
        const GTX_1050_TI_MAX_Q: (&[u8], u8, u32) = (
            &[
                0x30, 0x27, 0x36, 0x14, 0x14, 0x00, 0x14, 0x00, 0x0a, 0x0f, 0xff, 0xff, 0xff, 0x00,
            ],
            0x0a,
            0,
        );
        // Builds one table with one filled entry. `at` sets header bytes after the image bytes.
        let read = |(head, class, idx): (&[u8], u8, u32), lim: [u32; 3], at: &[(usize, u8)]| {
            let mut prom = [0u8; 0x1000];
            bit_header_at(&mut prom, 0x100, 12, 6, 2, true);
            prom[0x10c..0x112].copy_from_slice(&[b'P', 2, 0x9c, 0x00, 0x00, 0x02]);
            prom[0x112..0x118].copy_from_slice(&[b'P', 2, 4, 0, 0x60, 0x02]);
            prom[0x22c..0x230].copy_from_slice(&0x300u32.to_le_bytes());
            prom[0x300..0x300 + head.len()].copy_from_slice(head);
            if head[1] >= 0x27 {
                prom[0x326] = 0xff;
            }
            for &(off, value) in at {
                prom[0x300 + off] = value;
            }
            let entry = 0x300 + usize::from(prom[0x301]) + idx as usize * usize::from(prom[0x302]);
            prom[entry] = class;
            for (i, mw) in lim.iter().enumerate() {
                prom[entry + 2 + 4 * i..entry + 6 + 4 * i].copy_from_slice(&mw.to_le_bytes());
            }
            let policy = read_prom_vbios_pwr_policy(prom_reader(&prom));
            // Without a TGP policy the TGP-only reader gives nothing.
            assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&prom)), None);
            policy.map(|p| {
                assert!(!p.tgp);
                [p.limits.min_mw, p.limits.default_mw, p.limits.max_mw]
            })
        };
        let gm107 = [7_980, 32_200, 100_000];
        let gm107_3x = [1, 200_000, 200_000];
        let gp107 = [1, 5_001_000, 5_001_000];
        assert_eq!(read(GTX_850M, gm107, &[]), Some(gm107));
        assert_eq!(read(GTX_960M, gm107_3x, &[]), Some(gm107_3x));
        assert_eq!(read(GTX_1050_TI_MAX_Q, gp107, &[]), Some(gp107));

        // Bit 4 of the entry is another unit: NVML gives an error (GTX 1050 86.07.3C.00.D4).
        let other_unit = (GTX_1050_TI_MAX_Q.0, 0x1a, 0);
        assert_eq!(read(other_unit, [1_000, 30_600, 30_600], &[]), None);
        // Every index 0xff, and a next index past the table: no limits.
        for idx in [0xff, 0x14] {
            assert_eq!(read(GTX_850M, gm107, &[(0x0e, idx)]), None);
            assert_eq!(read(GTX_1050_TI_MAX_Q, gp107, &[(0x0d, idx)]), None);
        }
        // A 2.x header below 0x1f bytes has no index at +0x0e.
        assert_eq!(read(GTX_850M, gm107, &[(1, 0x1e)]), None);
        // The index at +0x26 comes before +0x0d and decides alone, but only in a header that
        // holds it.
        let (head, class, _) = GTX_1050_TI_MAX_Q;
        let third = (head, class, 3);
        assert_eq!(read(third, gp107, &[(0x26, 3)]), Some(gp107));
        assert_eq!(read(GTX_1050_TI_MAX_Q, gp107, &[(0x26, 3)]), None);
        assert_eq!(read(GTX_1050_TI_MAX_Q, gp107, &[(1, 0x26)]), Some(gp107));
    }

    /// Three VBIOS images that give no limit under stock 580.178.04: `0x2080a618`
    /// answers OK with 0xff in each index [E]. A failed or unclear read is not "no limit".
    #[test]
    fn a_vbios_without_a_power_limit_is_not_a_failed_read() {
        // GTX 1080 86.04.17.00.F8 (no index), Fermi 70.26.23.00.01 (version 0x10).
        const NO_INDEX: &[u8] = &[
            0x30, 0x25, 0x2e, 0x14, 0x14, 0x00, 0x14, 0x00, 0x0a, 0x0f, 0xff, 0xff, 0xff, 0xff,
        ];
        const VERSION_10: &[u8] = &[0x10, 0x1d, 0x06];
        let image = |size: u8, ptr: u32, head: &[u8]| {
            let mut prom = [0u8; 0x600];
            bit_header_at(&mut prom, 0x100, 12, 6, 1, true);
            prom[0x10c..0x112].copy_from_slice(&[b'P', 2, size, 0x00, 0x00, 0x02]);
            prom[0x22c..0x230].copy_from_slice(&ptr.to_le_bytes());
            prom[0x300..0x300 + head.len()].copy_from_slice(head);
            prom
        };
        let read = |prom: &[u8]| try_read_prom_vbios_no_pwr_limit(try_prom_reader(prom));
        let no_index = image(0x9c, 0x300, NO_INDEX);
        assert_eq!(read(&no_index), Some(true));
        assert_eq!(read(&image(0x9c, 0x300, VERSION_10)), Some(true));
        // No table: Fermi 70.26.43.00.00 has a zero pointer; a short token has none.
        assert_eq!(read(&image(0x9c, 0, NO_INDEX)), Some(true));
        assert_eq!(read(&image(0x2c, 0x300, NO_INDEX)), Some(true));
        // A later full-size token that is refused (null pointer) may have held the table.
        for mut refused in [
            image(0x2c, 0x300, NO_INDEX),
            image(0x9c, 0, NO_INDEX),
            image(0x9c, 0x300, VERSION_10),
            no_index,
        ] {
            bit_header_at(&mut refused, 0x100, 12, 6, 2, true);
            refused[0x112..0x118].copy_from_slice(&[b'P', 2, 0x9c, 0x00, 0x00, 0x00]);
            assert_eq!(read(&refused), None);
        }
        // A table whose last entry ends at the end of the PROM window, and one that leaves it.
        let table = 0x25 + 0x14 * 0x2e;
        for (start, answer) in [(PROM_BYTES - table, Some(true)), (PROM_BYTES - 0x26, None)] {
            let mut prom = image(0x9c, start, &[]).to_vec();
            prom.resize(PROM_BYTES as usize, 0);
            let start = start as usize;
            prom[start..start + NO_INDEX.len()].copy_from_slice(NO_INDEX);
            assert_eq!(read(&prom), answer);
        }

        // An index, also one whose entry is not usable, is not "no limit".
        for off in [0x30a, 0x30d] {
            let mut prom = no_index;
            prom[off] = 2;
            assert_eq!(read(&prom), Some(false));
            assert_eq!(read_prom_vbios_pwr_policy(prom_reader(&prom)), None);
        }
        // Not known: no BIT header, a pointer outside the PROM, a version 0x40 table, a header
        // that stock refuses.
        assert_eq!(read(&[0; 0x600]), None);
        assert_eq!(read(&image(0x9c, u32::MAX, NO_INDEX)), None);
        for (off, value) in [(0x300, 0x40), (0x301, 0x1d)] {
            let mut prom = no_index;
            prom[off] = value;
            assert_eq!(read(&prom), None);
        }
        // Each read that fails makes the answer unknown, and so does a device that goes away
        // (all ones) after any read.
        for gone in [None, Some(u32::MAX)] {
            for from in 0.. {
                let (mut count, mut good) = (0, prom_reader(&no_index));
                let answer = try_read_prom_vbios_no_pwr_limit(|addr| {
                    count += 1;
                    if count > from {
                        gone
                    } else {
                        Some(good(addr))
                    }
                });
                if count <= from {
                    assert_eq!(answer, Some(true));
                    break;
                }
                assert_eq!(answer, None, "{gone:?} from read {from}");
            }
        }
    }

    #[test]
    fn gpu_oem_board_info_from_inforom_populates_live_obd_and_rejects_absent() {
        let mut params = [0xa5u8; 136];
        // Short buffer returns INVALID_PARAM_STRUCT.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params[..135]),
            status::INVALID_PARAM_STRUCT
        );
        // No InfoROM / no OBD returns NOT_SUPPORTED and zeroes params.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params),
            status::NOT_SUPPORTED
        );
        assert!(params.iter().all(|&b| b == 0));

        let mut ir = crate::gpu::inforom_spi::LiveInfoRom::empty();
        ir.valid = true;
        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::NOT_SUPPORTED
        );

        let mut obd = crate::gpu::vbios_devinit::InfoRomObd {
            header: crate::gpu::vbios_devinit::InfoRomObjectHeader {
                object_type: *b"OBD",
                version: 1,
                subversion: 1,
                size: 128,
                checksum: 0,
            },
            build_date: 0x2018_0615,
            marketing_name: [0; 24],
            serial_number: [0; 16],
            part_number: [0; 20],
        };
        obd.marketing_name[..10].copy_from_slice(b"Tesla V100");
        obd.serial_number[..13].copy_from_slice(b"0322718017841");
        obd.part_number[..15].copy_from_slice(b"699-2G503-0201-");
        ir.obd = Some(obd);

        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([params[0], params[1], params[2], params[3]]),
            0x2018_0615
        );
        assert_eq!(&params[0x04..0x0e], b"Tesla V100");
        assert_eq!(&params[0x1c..0x29], b"0322718017841");
        assert_eq!(&params[0x44..0x53], b"699-2G503-0201-");
    }

    #[test]
    fn telemetry_parsers_extract_live_gsp_rm_fields() {
        // 0x2080_0513 thermal execute v2
        let mut therm = [0u8; 1432];
        put(&mut therm, 0, 1);
        put(&mut therm, 8, 0x2c);
        put(&mut therm, 20, 1);
        put(&mut therm, 24 + 8, 0x1500);
        put(&mut therm, 24 + 12, 0);
        assert_eq!(thermal_system_execute_v2(50, &mut therm), status::OK);
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&therm), Some(50));

        // 0x101 (GET_INFO_TARGET_TYPE) and 0x301 (GET_INFO_PROVIDER_TYPE) must not be treated as temps.
        for (op, arg, val) in [(0x101u32, 1u32, 2u32), (0x301u32, 1u32, 4u32)] {
            let mut q = [0u8; 1432];
            put(&mut q, 0, 1);
            put(&mut q, 8, 0x2c);
            put(&mut q, 20, 1);
            put(&mut q, 24, 0);
            put(&mut q, 24 + 4, 1);
            put(&mut q, 24 + 8, op);
            put(&mut q, 24 + 12, arg);
            put(&mut q, 24 + 16, val);
            assert_eq!(parse_thermal_system_execute_v2_temp_c(&q), None);
        }

        // 0x2080_8546 thermal slowdown (0x0d = 97 C) and shutdown (0x16 = 100 C)
        let mut ev = [0u8; 24];
        ev[0] = 0x0d;
        put(&mut ev, 4, 97u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x0d, 97)));
        ev[0] = 0x16;
        put(&mut ev, 4, 100u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x16, 100)));
        // R610 NVML asks event 0x15 for the shutdown threshold.
        ev[0] = 0x15;
        put(&mut ev, 4, 94u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x15, 94)));
        let mut filled = [0xffu8; 24];
        assert!(fill_thermal_event_temp_reply(&mut filled, 0x15, 94));
        assert_eq!(parse_thermal_event_temp_c(&filled), Some((0x15, 94)));
        assert_eq!(get(&filled, 0x0c), 1);
        assert_eq!(get(&filled, 0x10), 1);
        assert_eq!(filled[0x14], 0x7);
        assert!(!fill_thermal_event_temp_reply(&mut filled, 0x15, 0));

        // 0x2080_a613 power monitor (10.05 W = 10050 mW)
        let mut pwr = [0u8; 64];
        put(&mut pwr, 0x008, 10_050);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&pwr), Some(10_050));

        // 0x2080_a61f power policy limit (35.00 W = 35000 mW)
        let mut lim = [0u8; 8];
        put(&mut lim, 4, 35_000);
        assert_eq!(parse_pmgr_pwr_limit_mw(&lim), Some(35_000));

        // 0x2080_9004 clock info v2 (GPC 1057 MHz, MCLK 5500 MHz)
        let mut clk = [0u8; 8 + 2 * 48];
        put(&mut clk, 4, 2);
        put(&mut clk, 8 + 4, 0x0000_0001);
        put(&mut clk, 8 + 8, 1_057_000);
        put(&mut clk, 8 + 48 + 4, 0x0000_0010);
        put(&mut clk, 8 + 48 + 8, 5_500_000);
        assert_eq!(
            parse_clk_info_v2_khz(&clk),
            (Some(1_057_000), Some(5_500_000))
        );

        // 0x2080_a097 utilization v2 (GPU 42%, MEM 17%)
        let mut util = [0u8; 1168];
        put(&mut util, 0, 2);
        put(&mut util, 4, 0x1);
        put(&mut util, 8, 42);
        put(&mut util, 20, 0x10);
        put(&mut util, 24, 17);
        put(&mut util, 0x48c, 1);
        assert_eq!(parse_perf_util_v2_pct(&util), (Some(42), Some(17)));

        // GSP-RM 580.178.04 (e.g. AD106M) and GP100 stock populate samplingPeriodUs (+0x488) with bValid=0.
        put(&mut util, 0x48c, 0);
        put(&mut util, 0x488, 200_000);
        assert_eq!(parse_perf_util_v2_pct(&util), (Some(42), Some(17)));

        // Invalid / short buffers return None.
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&[0u8; 16]), None);
        assert_eq!(parse_thermal_event_temp_c(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_limit_mw(&[0u8; 4]), None);
        assert_eq!(parse_clk_info_v2_khz(&[0u8; 4]), (None, None));
        assert_eq!(parse_perf_util_v2_pct(&[0u8; 32]), (None, None));
    }

    #[test]
    fn gv11b_power_limits_enforce_xavier_envelope() {
        let gv11b = pwr_limits_for_arch([0x150, 0xb, 0xa2]);
        assert_eq!(gv11b, GV11B_PWR_LIMITS);
        assert_eq!(pwr_limits_for_arch([0x140, 0, 0xa1]), GV100_PWR_LIMITS);
        // Quadro RTX 6000 (TU102GL 10de:1e30): stock 580.178.04 reports min 100 W,
        // default/max 260 W [T]; a different Turing board keeps the generic fallback.
        assert_eq!(
            pwr_limits_for_board([0x160, 2, 0xa1], 0x1e30_10de),
            TU102_QUADRO_RTX_6000_PWR_LIMITS
        );
        assert_eq!(
            TU102_QUADRO_RTX_6000_PWR_LIMITS,
            PwrLimits {
                min_mw: 100_000,
                default_mw: 260_000,
                max_mw: 260_000,
            }
        );
        assert_eq!(
            pwr_limits_for_board([0x160, 2, 0xa1], 0x1e04_10de),
            GV100_PWR_LIMITS
        );

        let mut info = [0u8; 8620];
        assert_eq!(
            pmgr_pwr_policy_info_for_limits(gv11b, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x03f0), 10_000);
        assert_eq!(get(&info, 0x03f4), 15_000);
        assert_eq!(get(&info, 0x03f8), 30_000);

        let mut slot = gv11b.default_mw;
        let mut req = [0u8; 12];
        put(&mut req, 4, 25_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 5_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        put(&mut req, 4, 40_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 0xffff_ffff);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 15_000);
    }

    #[test]
    fn gv11b_power_limits_follow_dvfs_envelope() {
        use crate::gpu::gv11b_dvfs::{
            build_gv11b_hwmon_sample, max_gpcclk_for_power_mw, GV11B_GPCCLK_OPP_KHZ,
        };
        let l = GV11B_PWR_LIMITS;
        assert!(l.min_mw <= l.default_mw && l.default_mw <= l.max_mw);
        // The hwmon power cap and the RM policy envelope must agree at both ends.
        for mw in [l.min_mw, l.default_mw, l.max_mw] {
            let cap_uw = build_gv11b_hwmon_sample(None, None, None, mw).power_cap_uw;
            assert_eq!(cap_uw, u64::from(mw) * 1000);
            assert!(GV11B_GPCCLK_OPP_KHZ.contains(&max_gpcclk_for_power_mw(mw)));
        }
        // Only arch 0x150 / impl 0xb is GV11B; GV100 (0x140) and other impls are not.
        assert!(is_gv11b_arch([0x150, 0xb, 0]));
        assert!(!is_gv11b_arch([0x150, 0x0, 0]));
        assert!(!is_gv11b_arch([0x140, 0xb, 0]));
    }

    #[test]
    fn read_prom_vbios_p0_clocks_parses_pascal_p40_1080ti_and_volta_v100() {
        // Build a synthetic PCI ROM with a 0x1000-byte x86 image 0 + 0x0800-byte UEFI image 1
        // so BIT pointers > 0x1000 exercise the expansion-ROM delta shift (`_nv060069rm`).
        let build_rom = |clocks_hal: u8,
                         p0_gpc_nom: u16,
                         p0_gpc_max: u16,
                         p0_mclk: u16,
                         vp_base_gpc: Option<u16>,
                         vp_cuda_gpc: Option<u16>|
         -> [u8; 0x3000] {
            let mut rom = [0u8; 0x3000];
            // Image 0 at 0x0000: len = 0x1000 (8 * 512), code_type = 0x00, ind = 0x00
            rom[0] = 0x55;
            rom[1] = 0xaa;
            rom[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x40..0x44].copy_from_slice(b"PCIR");
            rom[0x50..0x52].copy_from_slice(&8u16.to_le_bytes());
            rom[0x54] = 0x00;
            rom[0x55] = 0x00;
            // Image 1 at 0x1000: len = 0x0800 (4 * 512), code_type = 0x03 (UEFI), ind = 0x80
            rom[0x1000] = 0x55;
            rom[0x1001] = 0xaa;
            rom[0x1018..0x101a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x1040..0x1044].copy_from_slice(b"PCIR");
            rom[0x1050..0x1052].copy_from_slice(&4u16.to_le_bytes());
            rom[0x1054] = 0x03;
            rom[0x1055] = 0x80;

            // BIT header at 0x100 with usable C/P followed by undersized duplicates
            rom[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\x00");
            rom[0x108] = 12; // hdr_sz
            rom[0x109] = 6; // tok_sz
            rom[0x10a] = 4; // tok_cnt
            let cksum = rom[0x100..0x10b]
                .iter()
                .fold(0u8, |acc, &b| acc.wrapping_add(b));
            rom[0x10b] = 0u8.wrapping_sub(cksum);
            // Token 0: 'C' v2, size 12, dptr 0x200
            rom[0x10c] = 0x43;
            rom[0x10d] = 2;
            rom[0x10e..0x110].copy_from_slice(&12u16.to_le_bytes());
            rom[0x110..0x112].copy_from_slice(&0x0200u16.to_le_bytes());
            // Token 1: 'P' v2, size 0x40, dptr 0x220
            rom[0x112] = 0x50;
            rom[0x113] = 2;
            rom[0x114..0x116].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x116..0x118].copy_from_slice(&0x0220u16.to_le_bytes());

            rom[0x118..0x124].copy_from_slice(&[b'C', 2, 11, 0, 0x60, 2, b'P', 2, 3, 0, 0x60, 2]);
            // BIT 'C'[2] clocks_table_ptr = 0x0400 (inside image 0, unshifted)
            rom[0x208..0x20c].copy_from_slice(&0x0400u32.to_le_bytes());
            rom[0x400] = 0x10; // ver
            rom[0x401] = 7; // hsz
            rom[0x402] = 9; // esz
            rom[0x403] = 10; // ecnt
            rom[0x404] = clocks_hal;

            // BIT 'P'[+0x00] perf_table_ptr = 0x1200 (raw > 0x1000 -> actual 0x1200 + 0x0800 = 0x1a00)
            rom[0x220..0x224].copy_from_slice(&0x1200u32.to_le_bytes());
            let p5 = 0x1a00usize;
            rom[p5] = 0x50; // ver 5.0
            rom[p5 + 1] = 10; // hsz
            rom[p5 + 2] = 3; // bsz
            rom[p5 + 3] = 2; // bcnt (entry 0 = 0xff skipped, entry 1 = 0x0f P0)
            rom[p5 + 4] = 6; // csz
            rom[p5 + 5] = 10; // ccnt
            let stride = 3 + 6 * 10;
            rom[p5 + 10] = 0xff; // skipped entry
            let p0 = p5 + 10 + stride;
            rom[p0] = 0x0f; // P0
            let mclk_idx: usize = if clocks_hal <= 1 { 3 } else { 2 };
            // clk[0] = GPC
            let gpc_off = p0 + 3;
            rom[gpc_off..gpc_off + 2].copy_from_slice(&p0_gpc_nom.to_le_bytes());
            let gpc_d1 = (u32::from(p0_gpc_max) << 14) | u32::from(p0_gpc_nom);
            rom[gpc_off + 2..gpc_off + 6].copy_from_slice(&gpc_d1.to_le_bytes());
            // clk[mclk_idx] = MCLK
            let mclk_off = p0 + 3 + mclk_idx * 6;
            rom[mclk_off..mclk_off + 2].copy_from_slice(&p0_mclk.to_le_bytes());
            let mclk_d1 = (u32::from(p0_mclk) << 14) | u32::from(p0_mclk);
            rom[mclk_off + 2..mclk_off + 6].copy_from_slice(&mclk_d1.to_le_bytes());

            // Optional VPSTATE 2.0 at raw 0x1400 -> actual 0x1c00
            if let (Some(base), Some(cuda)) = (vp_base_gpc, vp_cuda_gpc) {
                rom[0x220 + 0x38..0x220 + 0x3c].copy_from_slice(&0x1400u32.to_le_bytes());
                let vp = 0x1c00usize;
                rom[vp] = 0x20; // ver 2.0
                rom[vp + 1] = 18; // hsz
                rom[vp + 2] = 1; // bsz
                rom[vp + 3] = 2; // entry count
                rom[vp + 4] = 4; // csz
                rom[vp + 5] = 10; // clocks per entry
                rom[vp + 6] = 0; // RATED_TDP -> vp[0]
                rom[vp + 7] = 1; // TURBO_BOOST -> vp[1]
                rom[vp + 8] = 0; // BOOST -> vp[0]
                rom[vp + 11] = 1; // CUDA_MAX -> vp[1]
                let vstride = 1 + 4 * 10;
                rom[vp + 18] = 15;
                rom[vp + 18 + 1..vp + 18 + 5].copy_from_slice(&u32::from(base).to_le_bytes());
                rom[vp + 18 + vstride] = 15;
                rom[vp + 18 + vstride + 1..vp + 18 + vstride + 5]
                    .copy_from_slice(&u32::from(cuda).to_le_bytes());
            }
            rom
        };

        let read_rom = |rom: &[u8]| {
            read_prom_vbios_p0_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    0xffff_ffff
                }
            })
        };

        // 1. Tesla P40 (GP102, clocksHAL=1 -> GPC2CLK/2, MCLK at clk[3]): 3062/2=1531 MHz, 3615 MHz MCLK.
        let p40 = build_rom(1, 2606, 3062, 3615, None, None);
        assert_eq!(
            read_rom(&p40),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_303_000,
                boost_gpc_khz: 1_531_000,
                cuda_max_gpc_khz: 1_531_000,
                p0_gpc_max_khz: 1_531_000,
                p0_mclk_khz: 3_615_000,
            })
        );

        // 2. Synthetic Pascal table (not a real board dump): base 1480 MHz, TURBO_BOOST and
        // CUDA_MAX 1607 MHz.
        let ti = build_rom(1, 2960, 3164, 5505, Some(2960), Some(3214));
        assert_eq!(
            read_rom(&ti),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_000,
                boost_gpc_khz: 1_607_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_gpc_max_khz: 1_582_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 3. Synthetic Tesla V100: clocksHAL=3 uses GPCCLK directly, so TURBO_BOOST is 1530 MHz.
        let v100 = build_rom(3, 555, 1530, 877, Some(1290), Some(1530));
        assert_eq!(
            read_rom(&v100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_290_000,
                boost_gpc_khz: 1_530_000,
                cuda_max_gpc_khz: 1_530_000,
                p0_gpc_max_khz: 1_530_000,
                p0_mclk_khz: 877_000,
            })
        );

        // 4. Corrupt BIT header checksum is rejected.
        let mut bad_cksum = v100;
        bad_cksum[0x10b] ^= 1;
        assert_eq!(read_rom(&bad_cksum), None);

        // 5. Maxwell P-state 4.0 (0x40) is rejected even when VPSTATE 2.0 is present.
        let mut maxwell_p4 = ti;
        maxwell_p4[0x1a00] = 0x40;
        assert_eq!(read_rom(&maxwell_p4), None);

        // 6. Empty / un-POSTed PROM safely returns None.
        assert_eq!(read_prom_vbios_p0_clocks(|_| 0xffff_ffff), None);

        // In these Pascal PROM dumps the table ends at the pointer in BIT 'P'+0x44.
        // Each 41-byte entry holds a P-state byte and ten four-byte clocks, with GPC2 first.
        // Entry MCLK is a fallback. P-state 5.0 supplies MCLK in all three cases.
        let put_vpstate =
            |rom: &mut [u8; 0x3000], hdr: &[u8], n: usize, ents: &[(u8, u16, usize, u16)]| {
                rom[0x220 + 0x38..0x220 + 0x3c].copy_from_slice(&0x1400u32.to_le_bytes());
                let vp = 0x1c00usize;
                rom[vp..vp + hdr.len()].copy_from_slice(hdr);
                let first = vp + usize::from(hdr[1]);
                for k in 0..n {
                    rom[first + k * 41] = 0xff;
                }
                for (k, &(ps, gpc2, mclk_idx, mclk)) in ents.iter().enumerate() {
                    let e = first + k * 41;
                    rom[e] = ps;
                    rom[e + 1..e + 5].copy_from_slice(&u32::from(gpc2).to_le_bytes());
                    if mclk != 0 {
                        let off = e + 1 + 4 * mclk_idx;
                        rom[off..off + 4].copy_from_slice(&u32::from(mclk).to_le_bytes());
                    }
                }
            };

        // 7. Tesla P40, clocksHAL=2 with MCLK at clk[2].
        let mut p40v = build_rom(2, 1139, 3062, 3615, None, None);
        put_vpstate(
            &mut p40v,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x03, 0x02, 0xff, 0xff, 0x01, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 2607, 2, 3615),
                (0x0f, 3062, 0, 0),
                (0x0f, 2607, 0, 0),
                (0x0f, 3062, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&p40v),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_303_500,
                boost_gpc_khz: 1_531_000,
                cuda_max_gpc_khz: 1_531_000,
                p0_gpc_max_khz: 1_531_000,
                p0_mclk_khz: 3_615_000,
            })
        );

        // A disabled or invalid row can still contain a plausible TURBO_BOOST clock.
        let vp = 0x1c00;
        let stride = 41;
        let entries = vp + usize::from(p40v[vp + 1]);
        let invalid_row = entries + 4 * stride;
        p40v[invalid_row + 1..invalid_row + 5].copy_from_slice(&3200u32.to_le_bytes());
        p40v[vp + 7] = 4;
        for invalid_pstate in [0x00, 0x10, 0xff] {
            p40v[invalid_row] = invalid_pstate;
            assert_eq!(read_rom(&p40v).unwrap().boost_gpc_khz, 1_303_500);
        }

        // When CUDA_MAX is missing, neither graphics rating should use a malformed turbo clock.
        let turbo_gpc = entries + 3 * stride + 1;
        p40v[turbo_gpc..turbo_gpc + 4].copy_from_slice(&9000u32.to_le_bytes());
        p40v[vp + 7] = 3;
        p40v[vp + 11] = 0xff;
        let clocks = read_rom(&p40v).unwrap();
        assert_eq!(clocks.boost_gpc_khz, 1_303_500);
        assert_eq!(clocks.cuda_max_gpc_khz, 1_303_500);

        // 8. GTX 1080 Ti, using HAL 1 for this fixture. Stock reports 1_607_000 kHz.
        // The source of the extra 50 MHz in the GPC2 domain is unknown.
        let mut tiv = build_rom(1, 2961, 3164, 5505, None, None);
        put_vpstate(
            &mut tiv,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x03, 0x08, 0xff, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 2961, 3, 5505),
                (0x0f, 2961, 0, 0),
                (0x0f, 3164, 0, 0),
                (0x07, 0, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&tiv),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_500,
                boost_gpc_khz: 1_582_000,
                cuda_max_gpc_khz: 1_582_000,
                p0_gpc_max_khz: 1_582_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 9. Tesla P100 has equal counts and distinct BOOST and TURBO_BOOST entries.
        let mut p100 = build_rom(1, 2379, 2657, 715, None, None);
        put_vpstate(
            &mut p100,
            &[
                0x20, 0x12, 0x01, 0x0a, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x04, 0x06, 0x03, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff,
            ],
            10,
            &[
                (0x0f, 2379, 3, 715),
                (0x0f, 2379, 0, 0),
                (0x0f, 2657, 0, 0),
                (0x0f, 2657, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&p100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_189_500,
                boost_gpc_khz: 1_328_500,
                cuda_max_gpc_khz: 1_328_500,
                p0_gpc_max_khz: 1_328_500,
                p0_mclk_khz: 715_000,
            })
        );

        // Helper to populate Clock Domains 3.0 entries and a BIT 'P' +0x98 Factory OC v1.0 table.
        let put_factory_oc =
            |rom: &mut [u8; 0x3000], domains: &[(u8, i16, i16)], oc_bytes: &[u8]| {
                // Enlarge BIT 'P' token size from 0x40 to 0x9c so +0x98 is in bounds.
                rom[0x114..0x116].copy_from_slice(&0x009cu16.to_le_bytes());
                rom[0x403] = domains.len() as u8;
                for (idx, &(usage, dmin, dmax)) in domains.iter().enumerate() {
                    let off = 0x400 + 7 + idx * 9;
                    rom[off] = usage;
                    rom[off + 3..off + 5].copy_from_slice(&dmin.to_le_bytes());
                    rom[off + 5..off + 7].copy_from_slice(&dmax.to_le_bytes());
                }
                // Raw pointer 0x2000 (>= image0_end 0x1000) -> actual PROM offset 0x2800.
                rom[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x2000u32.to_le_bytes());
                rom[0x2800..0x2800 + oc_bytes.len()].copy_from_slice(oc_bytes);
            };

        let read_full_rom = |rom: &[u8]| {
            read_prom_vbios_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]])
                } else {
                    0xffff_ffff
                }
            })
        };

        // 10. Real Zotac GTX 1070 AMP Extreme (GP104 19da:1435, VBIOS 86.04.50.00.98, clocksHAL=2):
        // Reference P0/VPSTATE has Base 3012 / Boost 3366 MHz GPC2CLK and 4004 MHz MCLK;
        // BIT 'P'+0x98 carries +254 MHz GPC2CLK delta, +100 MHz MCLK delta, and factory
        // Base 3265 MHz (1632.5 MHz SM) / Boost 3670 MHz (1835 MHz SM) VPSTATE targets.
        let mut zotac1070 = build_rom(2, 1139, 3822, 4004, None, None);
        put_vpstate(
            &mut zotac1070,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x03, 0x08, 0xff, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 3012, 2, 4004),
                (0x0f, 3012, 0, 0),
                (0x0f, 3366, 0, 0),
            ],
        );
        let zotac_domains = [
            (1u8, -400i16, 2400i16), // dom[0]: GPC2CLK MASTER (OC slot 0)
            (2, 0, 0),               // dom[1]: XBAR2CLK SLAVE
            (1, -1000, 1000),        // dom[2]: MCLK MASTER (OC slot 1)
            (2, 0, 0),               // dom[3]: SYS2CLK SLAVE
            (2, 0, 0),               // dom[4]: HUB2CLK SLAVE
            (0, 600, 0),             // dom[5]: FIXED
            (0, 540, 0),             // dom[6]: FIXED
            (1, 0, 0),               // dom[7]: DISPCLK MASTER (not OC-capable)
            (2, 2, 0),               // dom[8]: HOSTCLK SLAVE
        ];
        let mut zotac_oc = [0u8; 26];
        zotac_oc[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        zotac_oc[6] = 1;
        zotac_oc[7..11].copy_from_slice(&254_000i32.to_le_bytes());
        zotac_oc[11] = 1;
        zotac_oc[12..16].copy_from_slice(&100_000i32.to_le_bytes());
        zotac_oc[16] = 1;
        zotac_oc[17..21].copy_from_slice(&3_265_000u32.to_le_bytes());
        zotac_oc[21] = 1;
        zotac_oc[22..26].copy_from_slice(&3_670_000u32.to_le_bytes());
        put_factory_oc(&mut zotac1070, &zotac_domains, &zotac_oc);
        // Baseline P0 decoder must never touch BIT 'P'+0x98 or the Factory OC table.
        let mut oc_touched_by_baseline = false;
        let baseline_zotac = read_prom_vbios_p0_clocks(|addr| {
            let off = (addr - PROM_BASE) as usize;
            if (0x220 + 0x98..0x220 + 0x9c).contains(&off) || (0x2800..0x281a).contains(&off) {
                oc_touched_by_baseline = true;
            }
            if off + 4 <= zotac1070.len() {
                u32::from_le_bytes([
                    zotac1070[off],
                    zotac1070[off + 1],
                    zotac1070[off + 2],
                    zotac1070[off + 3],
                ])
            } else {
                0xffff_ffff
            }
        });
        assert!(!oc_touched_by_baseline);
        assert_eq!(
            baseline_zotac,
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_506_000,
                boost_gpc_khz: 1_683_000,
                cuda_max_gpc_khz: 1_683_000,
                p0_gpc_max_khz: 1_911_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        assert_eq!(
            read_full_rom(&zotac1070),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_632_500,
                boost_gpc_khz: 1_835_000,
                cuda_max_gpc_khz: 1_835_000,
                p0_gpc_max_khz: 1_911_000,
                p0_mclk_khz: 4_104_000,
            })
        );

        // 11. Factory-overclocked GTX 1080 Ti (#631: raw VPSTATE TURBO_BOOST 3164 MHz GPC2,
        // BIT 'P'+0x98 sec2[1] = 3214000 kHz -> 1607000 kHz SM, MCLK untouched when disabled).
        let mut tiv_oc = tiv;
        let ti_domains = [
            (1u8, -400i16, 2400i16),
            (2, 0, 0),
            (2, 0, 0),
            (1, -1000, 1000), // HAL 1: MCLK at dom[3] (OC slot 1)
        ];
        let mut ti_oc_tbl = [0u8; 26];
        ti_oc_tbl[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        ti_oc_tbl[6] = 1;
        ti_oc_tbl[7..11].copy_from_slice(&50_000i32.to_le_bytes());
        ti_oc_tbl[11] = 0; // MCLK factory OC disabled
        ti_oc_tbl[16] = 0; // Base unchanged
        ti_oc_tbl[21] = 1;
        ti_oc_tbl[22..26].copy_from_slice(&3_214_000u32.to_le_bytes());
        put_factory_oc(&mut tiv_oc, &ti_domains, &ti_oc_tbl);
        assert_eq!(
            read_full_rom(&tiv_oc),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_500,
                boost_gpc_khz: 1_607_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_gpc_max_khz: 1_607_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 12. Out-of-range MCLK delta and invalid OC table version are ignored without failing
        // base VBIOS clock parsing; an unsupported version at 0x2fff stops before touching 0x3000.
        let mut bad_delta = zotac1070;
        bad_delta[0x2800 + 12..0x2800 + 16].copy_from_slice(&2_000_000i32.to_le_bytes());
        assert_eq!(
            read_full_rom(&bad_delta),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_632_500,
                boost_gpc_khz: 1_835_000,
                cuda_max_gpc_khz: 1_835_000,
                p0_gpc_max_khz: 1_911_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        let mut bad_ver = zotac1070;
        bad_ver[0x2800] = 0x20;
        assert_eq!(
            read_full_rom(&bad_ver),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_506_000,
                boost_gpc_khz: 1_683_000,
                cuda_max_gpc_khz: 1_683_000,
                p0_gpc_max_khz: 1_911_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        // Place unsupported version 0x20 at actual PROM offset 0x2fff (raw 0x27ff + delta 0x800).
        let mut cross_page_bad_ver = zotac1070;
        cross_page_bad_ver[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x27ffu32.to_le_bytes());
        cross_page_bad_ver[0x2fff] = 0x20;
        let mut crossed_into_page3 = false;
        assert_eq!(
            read_prom_vbios_factory_oc(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off >= 0x3000 {
                    crossed_into_page3 = true;
                }
                if off + 4 <= cross_page_bad_ver.len() {
                    u32::from_le_bytes([
                        cross_page_bad_ver[off],
                        cross_page_bad_ver[off + 1],
                        cross_page_bad_ver[off + 2],
                        cross_page_bad_ver[off + 3],
                    ])
                } else {
                    0xffff_ffff
                }
            }),
            None
        );
        assert!(!crossed_into_page3);

        // 13. Clock Domains 3.5 (ver=0x35, hsz=9, esz=11, clocksHAL=3 -> gpc_div2=false):
        // sec2 values are already 1x GPCCLK kHz, signed negative MCLK deltas subtract cleanly,
        // and a distinct VPSTATE CUDA_MAX entry is preserved when sec2[1] overrides TURBO_BOOST.
        let mut turing_oc = build_rom(3, 1200, 1650, 7000, None, None);
        put_vpstate(
            &mut turing_oc,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x01, 0x00, 0xff, 0xff, 0x02, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 1470, 2, 7000), // vp[0] RATED_TDP
                (0x0f, 1650, 0, 0),    // vp[1] TURBO_BOOST
                (0x0f, 1800, 0, 0),    // vp[2] distinct CUDA_MAX
            ],
        );
        turing_oc[0x114..0x116].copy_from_slice(&0x009cu16.to_le_bytes());
        turing_oc[0x400..0x405].copy_from_slice(&[0x35, 9, 11, 3, 3]);
        for (idx, &(usage, dmin, dmax)) in [
            (1u8, -1000i16, 1000i16), // dom[0]: GPCCLK MASTER (OC slot 0)
            (2, 0, 0),                // dom[1]: XBARCLK SLAVE
            (1, -1000, 3000),         // dom[2]: MCLK MASTER (OC slot 1)
        ]
        .iter()
        .enumerate()
        {
            let off = 0x409 + idx * 11;
            turing_oc[off] = usage;
            turing_oc[off + 3..off + 5].copy_from_slice(&dmin.to_le_bytes());
            turing_oc[off + 5..off + 7].copy_from_slice(&dmax.to_le_bytes());
        }
        turing_oc[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x2000u32.to_le_bytes());
        let mut turing_tbl = [0u8; 26];
        turing_tbl[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        turing_tbl[6] = 1;
        turing_tbl[7..11].copy_from_slice(&45_000i32.to_le_bytes());
        turing_tbl[11] = 1;
        turing_tbl[12..16].copy_from_slice(&(-50_000i32).to_le_bytes());
        turing_tbl[16] = 1;
        turing_tbl[17..21].copy_from_slice(&1_515_000u32.to_le_bytes());
        turing_tbl[21] = 1;
        turing_tbl[22..26].copy_from_slice(&1_695_000u32.to_le_bytes());
        turing_oc[0x2800..0x2800 + turing_tbl.len()].copy_from_slice(&turing_tbl);
        assert_eq!(
            read_full_rom(&turing_oc),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_515_000,
                boost_gpc_khz: 1_695_000,
                cuda_max_gpc_khz: 1_800_000,
                p0_gpc_max_khz: 1_695_000,
                p0_mclk_khz: 6_950_000,
            })
        );
    }

    /// Neither Maxwell decoder nor the Factory OC decoder reads `BIT 'P'+0x98` on a P-state 4.0
    /// ROM even when `BIT 'P'` advertises `tsize >= 0x9c` crossing a page boundary.
    #[test]
    fn maxwell_pstate40_never_reads_factory_oc_pointer() {
        let mut prom = [0u8; 0x1100];
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        // BIT 'P' v2 with tsize=0x9c placed at 0x0fc0 so +0x98 falls on page 0x1000.
        prom[0x1bc..0x1c4].copy_from_slice(&[0x50, 0x02, 0x9c, 0x00, 0xc0, 0x0f, 0x00, 0x00]);
        prom[0x0fc0..0x0fc4].copy_from_slice(&0x0400u32.to_le_bytes());
        prom[0x0fc0 + 0x38..0x0fc0 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        // P-state 4.0 at 0x400 with P0 MCLK = 900 MHz.
        prom[0x400..0x406].copy_from_slice(&[0x40, 6, 1, 4, 9, 1]);
        prom[0x406] = 0x0f;
        prom[0x407 + 3 * 4..0x409 + 3 * 4].copy_from_slice(&900u16.to_le_bytes());
        // VPSTATE 1.0 at 0x500 with boost = 901.5 MHz.
        prom[0x500..0x517].copy_from_slice(&VPSTATE_V10_HEADER);
        prom[0x517..0x51e].copy_from_slice(&[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]);

        let mut page1_touched = false;
        let mut rd = |addr: u64| {
            let off = (addr - PROM_BASE) as usize;
            if off >= 0x1000 {
                page1_touched = true;
            }
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        };
        assert_eq!(
            read_prom_vbios_p0_clocks(&mut rd).map(|c| c.p0_mclk_khz),
            Some(900_000)
        );
        assert_eq!(
            read_prom_vbios_vpstate_v10_khz(&mut rd, VpstateV10Clock::Boost),
            Some(901_500)
        );
        assert_eq!(read_prom_vbios_factory_oc(&mut rd), None);
        assert!(!page1_touched);
    }

    /// PROM with a checksummed BIT header and a `'P'` token whose data (at 0x300) points to a P-state Table 4.0 at
    /// 0x400 with the given (P-state, word of clock domain 3) entries: 1-byte base entries
    /// and 4-byte clock entries, as on GM107 VBIOS. Other clock domains hold a distinct value.
    fn prom_with_pstate40(version: u8, clock_count: u8, entries: &[(u8, u16)]) -> [u8; 0x600] {
        let mut prom = prom_with_tokens(8, &[(0x50, 2, 0x3c, 0x300)]);
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        prom[0x400 + 0x43] = 0;
        prom[0x500 + 0x43] = 0;
        prom[0x300..0x304].copy_from_slice(&0x0400u32.to_le_bytes());
        let stride = 1 + 4 * usize::from(clock_count);
        prom[0x400..0x406].copy_from_slice(&[version, 6, 1, 4, clock_count, entries.len() as u8]);
        for (i, (pstate, word)) in entries.iter().enumerate() {
            let e = 0x406 + i * stride;
            prom[e] = *pstate;
            for d in 0..usize::from(clock_count) {
                let w = if d == 3 { *word } else { 0x0438 };
                prom[e + 1 + d * 4..e + 3 + d * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        prom
    }

    /// The P0 memory clock comes from P-state 4.0 clock domain 3 (low 14 bits, MHz), and the
    /// graphics clocks stay "not provided". The P0 and P8 values are those read from VBIOS
    /// images of three GM107 boards whose stock `0x2080a026` MCLK answer equals the P0 value
    /// (#1251, #1279): GTX 850M (900 with bit 14 set; stock 900000 kHz), Tesla M10 (2600;
    /// stock 2600000 kHz on all four dies) and GTX 750 Ti (2700; stock 2700000 kHz).
    #[test]
    fn read_prom_vbios_p0_clocks_reads_maxwell_pstate40_p0_mclk() {
        for (p8, p0, khz) in [
            (405u16, 0x4000 | 900u16, 900_000u32),
            (405, 2600, 2_600_000),
            (405, 2700, 2_700_000),
            // MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232, VBIOS 84.00.36.00.07):
            // P-state Table 4.0 P0 domain 3 word is 0x4db1 (low 14 bits = 3505 MHz).
            (405, 0x4000 | 3505, 3_505_000),
        ] {
            let prom = prom_with_pstate40(0x40, 9, &[(0x07, p8), (0x0f, p0)]);
            assert_eq!(
                read_prom_vbios_p0_clocks(prom_reader(&prom)),
                Some(VbiosP0Clocks {
                    base_gpc_khz: 0,
                    boost_gpc_khz: 0,
                    cuda_max_gpc_khz: 0,
                    p0_gpc_max_khz: 0,
                    p0_mclk_khz: khz,
                })
            );
        }
    }

    /// No P0 entry, too few clock domains, a clock of 0 or another table version give no
    /// memory clock: the result is `None`, as before this table was read.
    #[test]
    fn read_prom_vbios_p0_clocks_rejects_unusable_pstate40_tables() {
        for (version, count, rows) in [
            (0x40u8, 9u8, &[(0x07u8, 405u16), (0x0a, 800)][..]),
            (0x40, 3, &[(0x0f, 900)][..]),
            (0x40, 9, &[(0x0f, 0)][..]),
            (0x41, 9, &[(0x0f, 900)][..]),
        ] {
            let prom = prom_with_pstate40(version, count, rows);
            assert_eq!(read_prom_vbios_p0_clocks(prom_reader(&prom)), None);
        }
    }

    /// Synthetic PROM with a checksummed BIT header at 0x100 whose `'P'` v2 token points at
    /// 0x300, a virtual P-state table pointer at BIT `'P'`+0x38 of 0x500, and the given
    /// Virtual P-state Table 1.0 header bytes / clock entries there. Only these synthetic
    /// bytes are written, at the offsets in the header itself.
    fn prom_with_vpstate_v10(header: &[u8], entries: &[[u8; 7]]) -> [u8; 0x800] {
        let mut prom = [0u8; 0x800];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, true);
        prom[0x10c] = 0x50; // 'P' v2
        prom[0x10d] = 2;
        prom[0x10e..0x110].copy_from_slice(&0x0040u16.to_le_bytes());
        prom[0x110..0x112].copy_from_slice(&0x0300u16.to_le_bytes());
        prom[0x300 + 0x38..0x300 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        prom[0x500..0x500 + header.len()].copy_from_slice(header);
        let first = 0x500 + usize::from(header[1]);
        for (i, e) in entries.iter().enumerate() {
            prom[first + i * 7..first + i * 7 + 7].copy_from_slice(e);
        }
        prom
    }

    /// Virtual P-state Table 1.0 (Maxwell) header listing 41 entries, `0x400` entry 0.
    const VPSTATE_V10_HEADER: [u8; 0x17] = [
        0x10, 0x17, 0x05, 0x02, 0x01, 0x29, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff,
        0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0xff, 0x01,
    ];

    /// Synthetic `0x18`-byte header (GM20x later builds): the `0x17` bytes plus an `0xff` byte 23.
    fn vpstate_v10_header_0x18(rows: u8) -> [u8; 0x18] {
        let mut h = [0u8; 0x18];
        h[..0x17].copy_from_slice(&VPSTATE_V10_HEADER);
        h[1] = 0x18;
        h[5] = rows;
        h[23] = 0xff;
        h
    }

    /// A `0x18` header starts rows at `table + 0x18`: row 0 of 2582 MHz gives 1,291,000 kHz, and
    /// the selector byte keeps its position (byte 16).
    #[test]
    fn read_prom_vbios_p0_clocks_reads_vpstate_v10_header_0x18() {
        let row0 = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x16, 0x0a]; // 0x0a16 = 2582
        let row1 = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01]; // 270
        let prom = prom_with_vpstate_v10(&vpstate_v10_header_0x18(3), &[row0, row1]);
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_291_000)
        );
        let mut h = vpstate_v10_header_0x18(3);
        h[16] = 1;
        let prom = prom_with_vpstate_v10(&h, &[row0, row1]);
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(135_000)
        );
        // Rows read from table + 0x17 would start with the 0xff pad, not a P-state.
        let mut prom = prom_with_vpstate_v10(&vpstate_v10_header_0x18(1), &[row0]);
        assert_eq!(prom[0x517], 0xff);
        prom[0x517] = 0x0f; // a stray row at the 0x17 offset must not be used
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_291_000)
        );
    }

    /// Header sizes other than `0x17`/`0x18` are rejected, and a `0x18` table is bounds-checked
    /// with its declared size.
    #[test]
    fn read_prom_vbios_p0_clocks_rejects_bad_vpstate_v10_header_size() {
        let row0 = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x16, 0x0a];
        for size in [0x00u8, 0x10, 0x16, 0x19, 0x20, 0xff] {
            let mut h = vpstate_v10_header_0x18(1);
            h[1] = size;
            let prom = prom_with_vpstate_v10(&h, &[row0]);
            assert_eq!(
                read_prom_vbios_clocks(prom_reader(&prom)),
                None,
                "{size:#x}"
            );
        }
        // 0x18 header whose one row ends 1 byte past the PROM (a 0x17 header would just fit).
        extern crate std;
        let mut prom = std::vec![0u8; PROM_BYTES as usize];
        prom[..0x800].copy_from_slice(&prom_with_vpstate_v10(&vpstate_v10_header_0x18(1), &[row0]));
        let table = PROM_BYTES as usize - 0x18 - 6;
        prom[0x300 + 0x38..0x300 + 0x3c].copy_from_slice(&(table as u32).to_le_bytes());
        prom[table..table + 0x18].copy_from_slice(&vpstate_v10_header_0x18(1));
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
    }

    /// The `0x17` path is unchanged: rows start at `table + 0x17`.
    #[test]
    fn read_prom_vbios_p0_clocks_keeps_vpstate_v10_header_0x17() {
        let prom = prom_with_vpstate_v10(
            &VPSTATE_V10_HEADER,
            &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x16, 0x0a]],
        );
        assert_eq!(prom[0x500 + 1], 0x17);
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_291_000)
        );
    }

    /// A GTX 750 Ti (VBIOS 82.07.32.00.50; header bytes 15/16/17 = 02 00 01) gives the rated
    /// clock next to the boost clock, and NVML's virtual P-state replies carry it in the entry of
    /// "Applications Clocks". Expected values from stock: `0x2080a026` 2039000 kHz for `0x200` and
    /// 2169000 kHz for `0x400`, both twice the GPC clock; printed Applications Clocks 1019 MHz.
    #[test]
    fn maxwell_vpstate_v10_rated_clock_is_the_applications_clock() {
        let mut header = VPSTATE_V10_HEADER;
        (header[15], header[17]) = (2, 1);
        let rows = [
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0x79, 0x08],
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0xf7, 0x07],
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0xf7, 0x07],
        ];
        let prom = prom_with_vpstate_v10(&header, &rows);
        let clocks = read_prom_vbios_clocks(prom_reader(&prom));
        assert_eq!(
            clocks.map(|c| (c.base_gpc_khz, c.boost_gpc_khz)),
            Some((2_039_000 / 2, 2_169_000 / 2))
        );
        let mhz = |p: &[u8], at: usize| u16::from_le_bytes([p[at], p[at + 1]]);
        let mut info = [0u8; 67396];
        assert_eq!(
            perf_vpstates_info_with_clocks(clocks, &mut info),
            status::OK
        );
        assert_eq!((mhz(&info, 0x52), mhz(&info, 0x15a)), (1019, 1084));
        let mut control = [0u8; 34720];
        assert_eq!(
            perf_vpstates_control_with_clocks(clocks, &mut control),
            status::OK
        );
        assert_eq!((mhz(&control, 0x2e), mhz(&control, 0xb6)), (1019, 1084));

        // Each clock stands on its own: a header without one of the rows keeps the other clock.
        for (byte, want) in [(15, (0, 1_084_500)), (16, (1_019_500, 0))] {
            let mut one = header;
            one[byte] = 0xff;
            let prom = prom_with_vpstate_v10(&one, &rows);
            assert_eq!(
                read_prom_vbios_clocks(prom_reader(&prom))
                    .map(|c| (c.base_gpc_khz, c.boost_gpc_khz)),
                Some(want)
            );
        }
    }

    /// A boost row below the rated row keeps its own clock. Stock, executed offline [E] on the image
    /// of a GTX 750 Ti with 2400 MHz in the rated row, answers 2400000 kHz for that row and
    /// 2169000 kHz for the boost row, in `0x2080a0a4` and in `0x2080a026`. With the two row numbers
    /// exchanged instead, `0x2080a0a6` too gives each row its own clock.
    #[test]
    fn maxwell_boost_below_the_rated_clock_is_not_raised() {
        let mut header = VPSTATE_V10_HEADER;
        (header[15], header[17]) = (2, 1);
        let rows = [
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0x79, 0x08],
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0xf7, 0x07],
            [0x0f, 0x00, 0x00, 0x00, 0x00, 0x60, 0x09],
        ];
        let prom = prom_with_vpstate_v10(&header, &rows);
        let clocks = read_prom_vbios_clocks(prom_reader(&prom));
        let mhz = |p: &[u8], at: usize| u16::from_le_bytes([p[at], p[at + 1]]);
        let mut info = [0u8; 67396];
        assert_eq!(
            perf_vpstates_info_with_clocks(clocks, &mut info),
            status::OK
        );
        assert_eq!((mhz(&info, 0x52), mhz(&info, 0x15a)), (1200, 1084));
        let mut control = [0u8; 34720];
        assert_eq!(
            perf_vpstates_control_with_clocks(clocks, &mut control),
            status::OK
        );
        assert_eq!((mhz(&control, 0x2e), mhz(&control, 0xb6)), (1200, 1084));
    }

    /// Maxwell's Virtual P-state Table 1.0 supplies the 0x200 and 0x400 clocks on its own; the
    /// other fields stay 0 (not provided) for the caller's architecture defaults.
    #[test]
    fn read_prom_vbios_p0_clocks_reads_maxwell_vpstate_v10_boost() {
        let prom = prom_with_vpstate_v10(
            &VPSTATE_V10_HEADER,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)),
            Some(VbiosP0Clocks {
                base_gpc_khz: 901_500,
                boost_gpc_khz: 901_500,
                cuda_max_gpc_khz: 0,
                p0_gpc_max_khz: 0,
                p0_mclk_khz: 0,
            })
        );

        // A Tesla M10 header (30 entries, other slots 0xff) also names entry 0; the entry
        // bytes here are synthetic.
        let thirty: [u8; 0x17] = [
            0x10, 0x17, 0x05, 0x02, 0x01, 0x1e, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0xff, 0xff,
        ];
        let prom = prom_with_vpstate_v10(
            &thirty,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(901_500)
        );

        // On the measured GTX 750 Ti (bytes 15/16/17 = 02 00 01), byte-16 row 0 resolves to
        // entry 0 (stock CLOCK_RATE 1084500), not the byte-17 BASE entry.
        let mut second = VPSTATE_V10_HEADER;
        second[15] = 2;
        second[17] = 1;
        let prom = prom_with_vpstate_v10(
            &second,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x79, 0x08], // 2169
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0xf7, 0x07], // 2039
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_084_500)
        );

        // Quadro M2000M (10de:13b0, Dell 1028:06d9), VBIOS 82.07.8F.00.1B. Source:
        // ruckc's ROM slice and SHA-256 in nvdriver issue #1337, comment 7640719623.
        // The supplied 44-byte slice has an 80-row header and three populated rows; rows 3..79
        // are the reported 0xff placeholders. The full table SHA-256 is
        // c6fc55826a167d30723ace5247e4fdf671fe105bfa3047dc64998af504a9c2fd.
        let m2000m: [u8; 0x17] = [
            0x10, 0x17, 0x05, 0x02, 0x01, 0x50, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
            0xff, 0x01, 0x00, 0x01, 0xff, 0xff, 0x00, 0xff, 0x02,
        ];
        let mut rows = [[0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]; 80];
        rows[0] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0xe2, 0x08]; // 2274 => 1,137,000 kHz
        rows[1] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x94, 0x08]; // 2196 => 1,098,000 kHz
        rows[2] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01]; // 270 => 135,000 kHz
        let prom = prom_with_vpstate_v10(&m2000m, &rows);
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_137_000)
        );
        for (row, expected_khz) in [(1, 1_098_000), (2, 135_000)] {
            let mut selected = m2000m;
            selected[16] = row;
            let prom = prom_with_vpstate_v10(&selected, &rows);
            assert_eq!(
                read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
                Some(expected_khz)
            );
        }
    }

    /// An absent/out-of-range row, invalid P-state byte and clock outside the GPU range leave
    /// the table unusable.
    #[test]
    fn read_prom_vbios_p0_clocks_rejects_unusable_maxwell_vpstate_v10() {
        // Bytes 15 and 16 = 0xff (no key for 0x200 and 0x400).
        let mut no_index = VPSTATE_V10_HEADER;
        no_index[15..17].fill(0xff);
        let prom = prom_with_vpstate_v10(&no_index, &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]]);
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);

        // Row 1 resolves directly, while the skipped/placeholder row 0 still counts in index.
        let mut second_row = VPSTATE_V10_HEADER;
        second_row[16] = 1;
        let prom = prom_with_vpstate_v10(
            &second_row,
            &[
                [0xff, 0x00, 0x00, 0x00, 0x00, 0, 0],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(135_000)
        );

        // A key outside the available row count is also rejected.
        let mut out_of_range = VPSTATE_V10_HEADER;
        out_of_range[5] = 1;
        out_of_range[15..17].fill(5);
        let prom =
            prom_with_vpstate_v10(&out_of_range, &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]]);
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);

        // Rows with P-state 0 or 0x10 are not registered; 0xff is a skipped placeholder.
        for pstate in [0x00, 0x10, 0xff] {
            let prom = prom_with_vpstate_v10(
                &VPSTATE_V10_HEADER,
                &[[pstate, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]],
            );
            assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
        }

        // Clocks of 0 kHz and of 16_383 * 500 kHz are outside 100 MHz..=3.5 GHz.
        for clock in [[0x00, 0x00], [0xff, 0xff]] {
            let mut low = VPSTATE_V10_HEADER;
            low[5] = 1;
            let prom =
                prom_with_vpstate_v10(&low, &[[0x0f, 0x00, 0x00, 0x00, 0x00, clock[0], clock[1]]]);
            assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
        }

        // A P-state 5.0 table keeps the 1.0 path off.
        let mut prom = prom_with_vpstate_v10(
            &VPSTATE_V10_HEADER,
            &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]],
        );
        prom[0x300] = 0x00;
        prom[0x301] = 0x06;
        prom[0x600] = 0x50;
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
    }

    /// The memory clock decoder never touches the Virtual P-state 1.0 table, so a failed page
    /// fetch for that table cannot discard the memory clock; the combined reader reports both.
    #[test]
    fn read_prom_vbios_p0_clocks_leaves_maxwell_vpstate_v10_unread() {
        let mut prom = prom_with_pstate40(0x40, 9, &[(0x0f, 900)]);
        prom[0x300 + 0x38..0x300 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        prom[0x500..0x517].copy_from_slice(&VPSTATE_V10_HEADER);
        prom[0x517..0x51e].copy_from_slice(&[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]);

        let mut table_read = false;
        let mut rd = prom_reader(&prom);
        let clocks = read_prom_vbios_p0_clocks(|addr| {
            table_read |= (PROM_BASE + 0x500..PROM_BASE + 0x51e).contains(&addr);
            rd(addr)
        });
        assert!(!table_read);
        assert_eq!(
            clocks.map(|c| (c.boost_gpc_khz, c.p0_mclk_khz)),
            Some((0, 900_000))
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| (c.boost_gpc_khz, c.p0_mclk_khz)),
            Some((901_500, 900_000))
        );
    }

    #[test]
    fn cached_prom_page_caches_valid_and_skips_failed_page_retries() {
        let mut buf = [0u8; 4096];
        let mut cache = CachedPromPage::new(&mut buf);
        let mut calls = 0u32;

        // Out-of-range reads do not invoke fetch_page.
        assert_eq!(
            cache.read32(PROM_BASE - 4, |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(
            cache.read32(PROM_BASE + u64::from(PROM_BYTES), |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(calls, 0);

        // A failing page-0 read is recorded and not retried across scanned offsets.
        let mut rd_fail = |addr: u64| {
            cache.read32(addr, |_pg, _dst| {
                calls += 1;
                false
            })
        };
        assert_eq!(read_prom_bios_version(&mut rd_fail), None);
        assert_eq!(calls, 1);

        // A subsequent valid page-1 read succeeds and caches across multiple words.
        calls = 0;
        assert_eq!(
            cache.read32(PROM_BASE + 0x1000, |pg, dst| {
                calls += 1;
                assert_eq!(pg, 0x1000);
                dst[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
                dst[4..8].copy_from_slice(&0x9abc_def0u32.to_le_bytes());
                true
            }),
            0x1234_5678
        );
        assert_eq!(
            cache.read32(PROM_BASE + 0x1004, |_, _| {
                calls += 1;
                true
            }),
            0x9abc_def0
        );
        assert_eq!(calls, 1);

        // Page 0 remains marked as failed until another page fails.
        assert_eq!(
            cache.read32(PROM_BASE + 0x10, |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(calls, 1);
        assert!(cache.take_read_failure());
        assert!(!cache.take_read_failure());
    }

    #[test]
    fn cached_prom_page_invalidates_prior_page_when_next_fetch_fails() {
        let mut buf = [0u8; 4096];
        let mut cache = CachedPromPage::new(&mut buf);

        assert_eq!(
            cache.read32(PROM_BASE, |pg, dst| {
                assert_eq!(pg, 0);
                dst[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
                true
            }),
            0x1122_3344
        );
        assert!(!cache.take_read_failure());

        // A failing page-1 fetch that mutates `dst` must invalidate cached page 0
        // and record the read failure.
        assert_eq!(
            cache.read32(PROM_BASE + 0x1000, |pg, dst| {
                assert_eq!(pg, 0x1000);
                dst[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
                false
            }),
            0
        );
        assert!(cache.take_read_failure());

        let mut refetched_page0 = false;
        assert_eq!(
            cache.read32(PROM_BASE, |pg, dst| {
                assert_eq!(pg, 0);
                refetched_page0 = true;
                dst[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
                true
            }),
            0x1122_3344
        );
        assert!(refetched_page0);
        assert!(!cache.take_read_failure());
    }

    #[test]
    fn gsp_pmgr_legacy_policy_remap_targets_legacy_rtp_only() {
        // AD106M / mobile Ada: boot telemetry found policy 0x08, then try 0x03 fallback.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x01, Some(0x08)),
            [Some(0x08), Some(0x03), None]
        );
        // Paired ARB_INPUT_GET (nvmlDeviceGetPowerManagementLimit) also hardcodes 0x01.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_a61d, 12, 0x01, Some(0x00)),
            [Some(0x00), Some(0x08), Some(0x03)]
        );
        // Without boot discovery, still falls back to [0x08, 0x03].
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x01, None),
            [Some(0x08), Some(0x03), None]
        );
        // Explicit non-0x01 policies, wrong commands, or short buffers are untouched.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x08, Some(0x08)),
            [None, None, None]
        );
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_a61f, 8, 0x01, Some(0x08)),
            [None, None, None]
        );
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 8, 0x01, Some(0x08)),
            [None, None, None]
        );
    }

    /// A PROM with one BIT `'P'` v2 token of `token_size` bytes at `0x200` whose dwords 26, 27
    /// and 28 point at the rail, device and policy tables. The table bytes are the headers and
    /// first entries of real Pascal/Volta images (`0x10` tables, see `read_prom_vbios_volt3x_built`).
    fn volt3x_prom(token_size: u16, rails: &[u8], devices: &[u8], policies: &[u8]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        let size = token_size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, size[0], size[1], 0x00, 0x02]);
        for (slot, ptr, table) in [
            (26, 0x300u32, rails),
            (27, 0x340, devices),
            (28, 0x480, policies),
        ] {
            if !table.is_empty() {
                prom[0x200 + slot * 4..0x204 + slot * 4].copy_from_slice(&ptr.to_le_bytes());
                prom[ptr as usize..ptr as usize + table.len()].copy_from_slice(table);
            }
        }
        prom
    }

    // GV100 (TechPowerUp image `NVIDIA.TeslaV100.16384.170728.rom`): rail table `10 05 0c 01 00`, device table
    // `10 04 18 08` (one PWM device, type 2, then seven type 0), policy table `10 05 11 01 00`
    // (one policy of type 4).
    const GV100_RAILS: [u8; 17] = [
        0x10, 0x05, 0x0c, 0x01, 0x00, 0x00, 0x35, 0x0c, 0x00, 0x00, 0xff, 0x02, 0x00, 0x01, 0x03,
        0xff, 0x01,
    ];
    const GV100_POLICIES: [u8; 22] = [
        0x10, 0x05, 0x11, 0x01, 0x00, 0x04, 0x00, 0x00, 0xff, 0xff, 0xc8, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x50, 0xc3, 0x00, 0x00,
    ];
    // GP102 (GTX 1080 Ti, Tesla P40): one policy of type 1 in 9-byte entries.
    const GP102_POLICIES: [u8; 14] = [
        0x10, 0x05, 0x09, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    ];

    fn volt3x_devices(types: [u8; 8]) -> [u8; 4 + 8 * 0x18] {
        let mut t = [0u8; 4 + 8 * 0x18];
        t[..4].copy_from_slice(&[0x10, 0x04, 0x18, 0x08]);
        for (i, ty) in types.iter().enumerate() {
            t[4 + i * 0x18] = *ty;
        }
        t
    }

    #[test]
    fn volt3x_built_on_volta_and_pascal_tables() {
        let devices = volt3x_devices([2, 0, 0, 0, 0, 0, 0, 0]);
        let gv100 = volt3x_prom(0xa0, &GV100_RAILS, &devices, &GV100_POLICIES);
        assert_eq!(
            read_prom_vbios_volt3x_built(prom_reader(&gv100)),
            Some(true)
        );
        let gp102 = volt3x_prom(0x9c, &GV100_RAILS, &devices, &GP102_POLICIES);
        assert_eq!(
            read_prom_vbios_volt3x_built(prom_reader(&gp102)),
            Some(true)
        );
    }

    #[test]
    fn volt3x_not_built_takes_the_legacy_path() {
        let devices = volt3x_devices([2, 0, 0, 0, 0, 0, 0, 0]);
        // GM107/GM200: a 0x68-byte token; `_nv037435rm` reads dwords 0..25 only.
        let short = volt3x_prom(0x68, &GV100_RAILS, &devices, &GV100_POLICIES);
        assert_eq!(
            read_prom_vbios_volt3x_built(prom_reader(&short)),
            Some(false)
        );
        // 0x73 bytes is still the `26d` format.
        let short = volt3x_prom(0x73, &GV100_RAILS, &devices, &GV100_POLICIES);
        assert_eq!(
            read_prom_vbios_volt3x_built(prom_reader(&short)),
            Some(false)
        );
        // A missing table, a table with no entry, or no entry of a type stock builds.
        for prom in [
            volt3x_prom(0xa0, &[], &devices, &GV100_POLICIES),
            volt3x_prom(0xa0, &GV100_RAILS, &[], &GV100_POLICIES),
            volt3x_prom(0xa0, &GV100_RAILS, &devices, &[]),
            volt3x_prom(
                0xa0,
                &[0x10, 0x05, 0x0c, 0x00, 0x00],
                &devices,
                &GV100_POLICIES,
            ),
            volt3x_prom(
                0xa0,
                &GV100_RAILS,
                &volt3x_devices([0, 3, 0, 0, 0, 0, 0, 0]),
                &GV100_POLICIES,
            ),
        ] {
            assert_eq!(
                read_prom_vbios_volt3x_built(prom_reader(&prom)),
                Some(false)
            );
        }
        let mut policy_type_6 = GV100_POLICIES;
        policy_type_6[5] = 6;
        let prom = volt3x_prom(0xa0, &GV100_RAILS, &devices, &policy_type_6);
        assert_eq!(
            read_prom_vbios_volt3x_built(prom_reader(&prom)),
            Some(false)
        );
    }

    /// A PROM with the BIT `'P'` v2 and `'V'` v1 tokens, field and register tables of the public
    /// GTX 750 Ti / GTX 980 Ti images, and `map` as the voltage map with `map[3]` mode 0 entries.
    fn legacy_volt_prom(map: &[u8]) -> std::vec::Vec<u8> {
        let mut prom = std::vec![0u8; 0x2000];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 2;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x68, 0x00, 0x00, 0x02]);
        prom[0x1c2..0x1c8].copy_from_slice(&[b'V', 0x01, 0x06, 0x00, 0x80, 0x02]);
        prom[0x220..0x224].copy_from_slice(&0x400u32.to_le_bytes());
        prom[0x280..0x286].copy_from_slice(&[0xa0, 0x02, 0xc0, 0x02, 0x00, 0x00]);
        // Field 7: register 1, bits 11:0. Field 8: register 2, bits 2:0.
        prom[0x2a0..0x2a9].copy_from_slice(&[0x10, 3, 2, 7, 0x60, 0x05, 8, 0x40, 0x08]);
        prom[0x2c0..0x2c3].copy_from_slice(&[0x10, 0x0d, 0x03]);
        for (index, address) in [(1usize, 0x2_14a8u32), (2, 0x2_14a0)] {
            let at = 0x2c3 + index * 0x0d;
            prom[at] = 0x34;
            prom[at + 1..at + 5].copy_from_slice(&address.to_le_bytes());
        }
        prom[0x400..0x400 + map.len()].copy_from_slice(map);
        prom
    }

    // GTX 750 Ti (GM107) and GTX 980 Ti (GM200) voltage-map headers.
    const GM107_MAP: [u8; 13] = [
        0x20, 0x0d, 0x22, 0x5a, 0x01, 0xc8, 0x00, 0x01, 0x00, 0x03, 0x00, 0x00, 0x02,
    ];
    const GM200_MAP: [u8; 15] = [
        0x20, 0x0f, 0x22, 0x65, 0x01, 0xc8, 0x00, 0x01, 0x00, 0x03, 0x00, 0x00, 0x02, 0xa0, 0x00,
    ];

    /// The two fuse words stock read on a GTX 750 Ti [O], with unrelated high bits added.
    fn gm107_fuse(address: u64) -> Option<u32> {
        match address {
            0x2_14a8 => Some(0x1230_0649),
            0x2_14a0 => Some(0x4560_0009),
            _ => panic!("unexpected register {address:#x}"),
        }
    }

    fn try_prom_reader(prom: &[u8]) -> impl FnMut(u64) -> Option<u32> + '_ {
        let mut read = prom_reader(prom);
        move |address| Some(read(address))
    }

    #[test]
    fn volt_legacy_block_reports_the_maxwell_speedo_and_map_header() {
        for (map, count) in [(&GM107_MAP[..], 90), (&GM200_MAP[..], 101)] {
            let prom = legacy_volt_prom(map);
            assert_eq!(
                read_prom_vbios_volt3x_built(prom_reader(&prom)),
                Some(false)
            );
            assert_eq!(
                read_prom_volt_legacy_block(try_prom_reader(&prom), gm107_fuse),
                Some([
                    0x49, 0x06, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0xc8, 0, count, 0xff, 0x01, 0x02,
                    0x00, 0x03,
                ])
            );
        }
    }

    #[test]
    fn volt_legacy_block_follows_the_header_size_and_speedo_override() {
        // A non-zero word 10 replaces the fused speedo.
        let mut map = GM107_MAP;
        map[10..12].copy_from_slice(&[0x34, 0x12]);
        let prom = legacy_volt_prom(&map);
        let block = read_prom_volt_legacy_block(try_prom_reader(&prom), gm107_fuse).unwrap();
        assert_eq!(block[..8], [0x34, 0x12, 0, 0, 1, 0, 0, 0]);
        // Fields the header is too small for: byte 12 below 13 bytes, byte 9 below 10.
        for (header_size, byte12, byte9) in [(12, 0xff, 0x03), (9, 0xff, 0xff)] {
            let mut map = GM107_MAP;
            map[1] = header_size;
            map[3] = 0;
            let prom = legacy_volt_prom(&map);
            let block = read_prom_volt_legacy_block(try_prom_reader(&prom), gm107_fuse).unwrap();
            assert_eq!(block[14..], [0, 0xff, 0x01, byte12, 0x00, byte9]);
        }
    }

    #[test]
    fn volt_legacy_block_needs_every_part() {
        let good = legacy_volt_prom(&GM107_MAP);
        let read = |prom: &[u8]| read_prom_volt_legacy_block(try_prom_reader(prom), gm107_fuse);
        assert!(read(&good).is_some());
        for (at, value) in [
            (0x1c2, b'W'), // no BIT 'V' token
            (0x1c3, 2),    // BIT 'V' of another version
            (0x2a3, 9),    // no field 7
            (0x2a6, 9),    // no field 8
            (0x2a5, 0x0d), // register index past the table
            (0x2d0, 0x54), // an indexed register access
            (0x2d3, 0x03), // a register outside the fuse range
            (0x400, 0x10), // a version 0x10 voltage map
            (0x40d, 0x04), // a voltage-map entry of an unknown mode
        ] {
            let mut prom = good.clone();
            prom[at] = value;
            assert_eq!(read(&prom), None, "offset {at:#x}");
        }
        for failed in [None, Some(0xbadf_1100), Some(u32::MAX)] {
            assert_eq!(
                read_prom_volt_legacy_block(try_prom_reader(&good), |_| failed),
                None
            );
        }
    }

    #[test]
    fn volt_legacy_block_rejects_a_failed_prom_read() {
        // Bytes 4..8 and 8..12 of the map header: the parser accepts zeros for all of them.
        let prom = legacy_volt_prom(&GM107_MAP);
        for failed in [0x404, 0x408] {
            let mut read = prom_reader(&prom);
            let block = read_prom_volt_legacy_block(
                |address| (address != PROM_BASE + failed).then(|| read(address)),
                gm107_fuse,
            );
            assert_eq!(block, None, "offset {failed:#x}");
        }
    }

    #[test]
    fn vfield_parts_append_below_the_previous_part() {
        // Field 7 in two parts: register 1 bits 11:4, then register 2 bits 2:0.
        let mut prom = legacy_volt_prom(&GM107_MAP);
        prom[0x2a0..0x2a9].copy_from_slice(&[0x10, 3, 2, 7, 0x64, 0x05, 7, 0x40, 0x08]);
        let value = prom_vfield_fuse(&mut prom_reader(&prom), (0x2a0, 0x2c0), 7, &mut gm107_fuse);
        assert_eq!(value, Some(0x64 << 3 | 1));
    }

    #[test]
    fn volt3x_tables_must_fit_the_prom_window() {
        let devices = volt3x_devices([2, 0, 0, 0, 0, 0, 0, 0]);
        let base = volt3x_prom(0xa0, &GV100_RAILS, &devices, &GV100_POLICIES);
        let mut prom = std::vec![0u8; PROM_BYTES as usize];
        prom[..base.len()].copy_from_slice(&base);
        assert_eq!(read_prom_vbios_volt3x_built(prom_reader(&prom)), Some(true));
        // A rail header that fits, with its first 12-byte entry past the end of the window.
        let rails_at = PROM_BYTES - 5;
        prom[0x200 + 26 * 4..0x204 + 26 * 4].copy_from_slice(&rails_at.to_le_bytes());
        prom[rails_at as usize..].copy_from_slice(&GV100_RAILS[..5]);
        assert_eq!(read_prom_vbios_volt3x_built(prom_reader(&prom)), None);
        // An empty rail table (count 0) whose declared 0x20-byte header runs past the window.
        prom[rails_at as usize..].copy_from_slice(&[0x10, 0x20, 0x0c, 0x00, 0x00]);
        assert_eq!(read_prom_vbios_volt3x_built(prom_reader(&prom)), None);
        // Rails back in place; a device table whose type-2 entry is cut by the end of the window.
        prom[0x200 + 26 * 4..0x204 + 26 * 4].copy_from_slice(&0x300u32.to_le_bytes());
        let devices_at = PROM_BYTES - 4 - 0x10;
        prom[0x200 + 27 * 4..0x204 + 27 * 4].copy_from_slice(&devices_at.to_le_bytes());
        prom[devices_at as usize..].copy_from_slice(&devices[..4 + 0x10]);
        assert_eq!(read_prom_vbios_volt3x_built(prom_reader(&prom)), None);
    }

    #[test]
    fn volt3x_unmodelled_tables_are_unknown() {
        let devices = volt3x_devices([2, 0, 0, 0, 0, 0, 0, 0]);
        let mut rails_v20 = GV100_RAILS;
        rails_v20[0] = 0x20;
        let mut rails_hal_2 = GV100_RAILS;
        rails_hal_2[4] = 2;
        let mut rails_entry_6 = GV100_RAILS;
        rails_entry_6[2] = 6;
        let mut devices_entry_17 = devices;
        devices_entry_17[2] = 0x17;
        let mut policies_v20 = GV100_POLICIES;
        policies_v20[0] = 0x20;
        let mut policies_entry_8 = GV100_POLICIES;
        policies_entry_8[2] = 8;
        for prom in [
            volt3x_prom(0xa0, &rails_v20, &devices, &GV100_POLICIES),
            volt3x_prom(0xa0, &rails_hal_2, &devices, &GV100_POLICIES),
            volt3x_prom(0xa0, &rails_entry_6, &devices, &GV100_POLICIES),
            volt3x_prom(0xa0, &GV100_RAILS, &devices_entry_17, &GV100_POLICIES),
            volt3x_prom(0xa0, &GV100_RAILS, &devices, &policies_v20),
            volt3x_prom(0xa0, &GV100_RAILS, &devices, &policies_entry_8),
        ] {
            assert_eq!(read_prom_vbios_volt3x_built(prom_reader(&prom)), None);
        }
    }

    fn fan_cooler_prom(token_size: u16, table_raw_ptr: u32, table: &[u8]) -> [u8; 0x500] {
        let mut prom = [0u8; 0x500];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        let size = token_size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, size[0], size[1], 0x00, 0x02]);
        if !table.is_empty() {
            prom[0x200 + 22 * 4..0x204 + 22 * 4].copy_from_slice(&table_raw_ptr.to_le_bytes());
            prom[table_raw_ptr as usize..table_raw_ptr as usize + table.len()]
                .copy_from_slice(table);
        }
        prom
    }

    #[test]
    fn fan_cooler_built_distinguishes_active_and_passive_pascal_tables() {
        // Exact Tesla P4 (GP104 passive) Fan Cooler Table at BIT 'P' slot 0x58:
        // ver=0x10, hsz=4, esz=0x1a (26), cnt=1, entry[0].type = 0 (INVALID).
        let passive_p4: [u8; 30] = [
            0x10, 0x04, 0x1a, 0x01, 0x00, 0x00, 0x14, 0x64, 0x3d, 0x02, 0x00, 0x10, 0x00, 0x00,
            0x09, 0x78, 0x69, 0x00, 0x78, 0x05, 0xc0, 0x12, 0x85, 0x0b, 0x88, 0x13, 0x00, 0x64,
            0x00, 0x00,
        ];
        assert_eq!(
            read_prom_vbios_fan_cooler_built(prom_reader(&fan_cooler_prom(
                0x9c,
                0x300,
                &passive_p4
            ))),
            Some(false)
        );

        // Expansion-ROM shifted image check (matching PCIR image0=0x400 + UEFI delta=0x400).
        extern crate std;
        let mut exp_prom = std::vec![0u8; 0xa00];
        let base = fan_cooler_prom(0x9c, 0x450, &[]);
        exp_prom[..base.len()].copy_from_slice(&base);
        exp_prom[0..2].copy_from_slice(&[0x55, 0xaa]);
        exp_prom[0x18..0x1a].copy_from_slice(&0x100u16.to_le_bytes());
        exp_prom[0x100..0x104].copy_from_slice(b"PCIR");
        exp_prom[0x110..0x112].copy_from_slice(&2u16.to_le_bytes()); // image0 = 0x400
        exp_prom[0x400..0x402].copy_from_slice(&[0x55, 0xaa]);
        exp_prom[0x418..0x41a].copy_from_slice(&0x20u16.to_le_bytes());
        exp_prom[0x420..0x424].copy_from_slice(b"PCIR");
        exp_prom[0x430..0x432].copy_from_slice(&2u16.to_le_bytes()); // delta = 0x400
        exp_prom[0x434] = 0x03;
        exp_prom[0x435] = 0x80;
        // The directory pointer is raw (0x700), while the table pointer (0x450) is shifted.
        exp_prom[0x1c0..0x1c2].copy_from_slice(&0x700u16.to_le_bytes());
        exp_prom[0x700 + 22 * 4..0x704 + 22 * 4].copy_from_slice(&0x450u32.to_le_bytes());
        exp_prom[0x850..0x850 + passive_p4.len()].copy_from_slice(&passive_p4);
        assert_eq!(
            read_prom_vbios_fan_cooler_built(prom_reader(&exp_prom)),
            Some(false)
        );
        exp_prom[0x854] = 2; // type = 2 (ACTIVE_PWM)
        assert_eq!(
            read_prom_vbios_fan_cooler_built(prom_reader(&exp_prom)),
            Some(true)
        );

        // Active (type=1) builds the cooler group.
        let mut active_type1 = passive_p4;
        active_type1[4] = 1;
        assert_eq!(
            read_prom_vbios_fan_cooler_built(prom_reader(&fan_cooler_prom(
                0x9c,
                0x300,
                &active_type1
            ))),
            Some(true)
        );

        // Short token (< 0x5c), zero slot pointer, cnt=0, or unbuilt type=3 -> Some(false).
        let mut type3 = passive_p4;
        type3[4] = 3;
        for prom in [
            fan_cooler_prom(0x58, 0x300, &active_type1),
            fan_cooler_prom(0x9c, 0, &[]),
            fan_cooler_prom(0x9c, 0x300, &[0x10, 0x04, 0x1a, 0x00]),
            fan_cooler_prom(0x9c, 0x300, &type3),
        ] {
            assert_eq!(
                read_prom_vbios_fan_cooler_built(prom_reader(&prom)),
                Some(false)
            );
        }

        // Unmodelled version/header/entry sizes or missing BIT 'P' v2 -> None.
        let mut bad_ver = active_type1;
        bad_ver[0] = 0x20;
        let mut bad_hsz = active_type1;
        bad_hsz[1] = 3;
        let mut bad_esz = active_type1;
        bad_esz[2] = 0x15;
        for prom in [
            fan_cooler_prom(0x9c, 0x300, &bad_ver),
            fan_cooler_prom(0x9c, 0x300, &bad_hsz),
            fan_cooler_prom(0x9c, 0x300, &bad_esz),
            [0u8; 0x500],
        ] {
            assert_eq!(read_prom_vbios_fan_cooler_built(prom_reader(&prom)), None);
        }
    }

    #[test]
    fn prom_read_status_reads_nothing_after_the_first_failure() {
        let mut asked = 0;
        let mut status = PromReadStatus::default();
        let words = [0, 4, 8, 0].map(status.reader(|addr| {
            asked += 1;
            (addr != 4).then_some(7)
        }));
        assert_eq!((words, asked), ([7, 0, 0, 0], 2));
        assert_eq!(status.finish(Some(())), None);

        let mut status = PromReadStatus::default();
        assert_eq!([0, 8].map(status.reader(|_| Some(7))), [7, 7]);
        assert_eq!(status.finish(Some(())), Some(()));
    }

    #[test]
    fn fan_cooler_built_checks_rpm_bounds_in_each_active_row() {
        let classify = |prom: &[u8]| try_read_prom_vbios_fan_cooler_built(try_prom_reader(prom));
        for (entry_size, cooler_type) in [(22, 1), (25, 2), (26, 2)] {
            let mut table = [0u8; 4 + 3 * 26];
            table[..4].copy_from_slice(&[0x10, 4, entry_size, 3]);
            let first = 4;
            let passive = first + usize::from(entry_size);
            let last = passive + usize::from(entry_size);
            for (entry, ty, bounds) in [
                (first, cooler_type, [1100u16, 3770]),
                (passive, 0, [4000, 1000]),
                (last, cooler_type, [1500, 1500]),
            ] {
                table[entry] = ty;
                table[entry + 14..entry + 16].copy_from_slice(&bounds[0].to_le_bytes());
                table[entry + 16..entry + 18].copy_from_slice(&bounds[1].to_le_bytes());
            }
            let mut prom = fan_cooler_prom(0x9c, 0x300, &table);
            assert_eq!(classify(&prom), Some(true));

            let rpm = 0x300 + last + 14;
            let unreadable = PROM_BASE + (rpm as u64 & !3);
            let mut read = prom_reader(&prom);
            assert_eq!(
                try_read_prom_vbios_fan_cooler_built(
                    move |addr| (addr != unreadable).then(|| read(addr))
                ),
                None
            );

            prom[rpm..rpm + 2].copy_from_slice(&1501u16.to_le_bytes());
            assert_eq!(classify(&prom), None);
            prom[0x300 + last] = 0;
            prom[0x300 + first] = 0;
            assert_eq!(classify(&prom), Some(false));
        }
    }

    #[test]
    fn fan_cooler_built_checks_the_declared_count_and_extent() {
        let classify = |prom: &[u8]| try_read_prom_vbios_fan_cooler_built(try_prom_reader(prom));
        let seed = fan_cooler_prom(0x9c, 0x300, &[0x10, 4, 0x16, 32]);
        let mut prom = std::vec![0; PROM_BYTES as usize];
        prom[..seed.len()].copy_from_slice(&seed);
        assert_eq!(classify(&prom), Some(false));
        prom[0x304 + 31 * 0x16] = 2;
        assert_eq!(classify(&prom), Some(true));
        prom[0x303] = 33;
        assert_eq!(classify(&prom), None);

        prom[0x304 + 31 * 0x16] = 0;
        assert_eq!(classify(&prom), Some(false));

        // The last row's type word must be readable to confirm passivity.
        let unreadable = PROM_BASE + 0x304 + 32 * 0x16;
        let mut read = prom_reader(&prom);
        assert_eq!(
            try_read_prom_vbios_fan_cooler_built(
                move |addr| (addr != unreadable).then(|| read(addr))
            ),
            None
        );

        // The final declared entry misses the window by one byte, even though entry 0 is active.
        let near = PROM_BYTES - (4 + 2 * 0x16) + 1;
        prom[0x258..0x25c].copy_from_slice(&near.to_le_bytes());
        prom[near as usize..near as usize + 5].copy_from_slice(&[0x10, 4, 0x16, 2, 2]);
        assert_eq!(classify(&prom), None);
    }

    #[test]
    fn fan_cooler_built_falls_back_when_the_later_perf_token_is_unreadable() {
        let mut prom = [0u8; 0x1008];
        // The earlier P token describes a passive cooler. The later one starts on the next page.
        prom[0xff8..0x1000].copy_from_slice(&[b'P', 2, 0x9c, 0, 0, 2, 0, 0]);
        prom[0x1000..0x1008].copy_from_slice(&[b'P', 2, 0x9c, 0, 0x80, 2, 0, 0]);
        prom[0x258..0x25c].copy_from_slice(&0x300u32.to_le_bytes());
        prom[0x2d8..0x2dc].copy_from_slice(&0x340u32.to_le_bytes());
        prom[0x300..0x305].copy_from_slice(&[0x10, 4, 0x16, 1, 0]);
        prom[0x340..0x345].copy_from_slice(&[0x10, 4, 0x16, 1, 2]);
        bit_header_at(&mut prom, 0xfec, 12, 8, 1, true);
        assert_eq!(
            try_read_prom_vbios_fan_cooler_built(try_prom_reader(&prom)),
            Some(false)
        );
        bit_header_at(&mut prom, 0xfec, 12, 8, 2, true);

        let mut page = [0; 0x1000];
        let mut cache = CachedPromPage::new(&mut page);
        let unreadable = PROM_BASE + 0x1000;
        let mut acpi_attempted = false;
        let acpi = try_read_prom_vbios_fan_cooler_built(|addr| {
            cache.try_read32(addr, |offset, data| {
                if offset == 0x1000 {
                    assert_eq!(addr, unreadable);
                    acpi_attempted = true;
                    return false;
                }
                assert_eq!(offset, 0);
                data.copy_from_slice(&prom[..0x1000]);
                true
            })
        });
        assert!(acpi_attempted);
        assert_eq!(acpi, None);
        assert_eq!(
            acpi.or_else(|| try_read_prom_vbios_fan_cooler_built(try_prom_reader(&prom))),
            Some(true)
        );

        let mut read_bar0 = prom_reader(&prom);
        let mut bar0_attempted = false;
        let built = acpi.or_else(|| {
            try_read_prom_vbios_fan_cooler_built(|addr| {
                bar0_attempted |= addr == unreadable;
                (addr != unreadable).then(|| read_bar0(addr))
            })
        });
        assert!(bar0_attempted);
        assert_eq!(built, None);
    }

    #[test]
    fn read_prom_vbios_volt_pwm_v50_parses_gm200_and_decodes_live_vid0() {
        // Exact MSI GTX 980 Ti GAMING 6G (GM200, VBIOS 84.00.36.00.07) Voltage Device Table 5.0
        // header (29 bytes) at BIT 'P' slot +0x0c.
        let mut prom = [0u8; 0x500];
        let mut bit_p = [0u8; 0x10];
        bit_p[0x0c..0x10].copy_from_slice(&0x380u32.to_le_bytes());
        prom[0x280..0x290].copy_from_slice(&bit_p);
        prom[0x380..0x39d].copy_from_slice(&[
            0x50, 0x1d, 0x04, 0x08, 0x03, 0x03, 0xf0, 0x41, 0x0f, 0xff, 0x1a, 0x28, 0x09, 0x00,
            0x78, 0x74, 0x13, 0x00, 0x1a, 0x28, 0x09, 0x01, 0x56, 0x4a, 0x0a, 0x00, 0x00, 0x80,
            0x00,
        ]);
        // BIT header at 0x1b0 with 1 token ('P' v2) and valid zero-sum checksum.
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x10, 0x00, 0x80, 0x02]);

        let vp = read_prom_vbios_volt_pwm_v50(prom_reader(&prom)).expect("valid v5.0 PWM table");
        assert_eq!(
            vp,
            VbiosVoltPwmV50 {
                min_uv: 600_090,
                max_uv: 1_275_000,
                base_uv: 600_090,
                offset_scale_uv: 674_390,
            }
        );

        // Live GM200 P8 idle VID0 PWM: 0x20340 = 0x84 (period 132), 0x20344 = 0x49 (duty 73)
        // -> 600_090 + (73 * 674_390) / 132 = 973_048 uV.
        let uv = vp.live_volt_uv(|off| match off {
            0x2_0340 => 0x0000_0084,
            0x2_0344 => 0x0000_0049,
            _ => 0,
        });
        assert_eq!(uv, Some(973_048));

        // Reject bad PRI reads, zero period, duty > period.
        assert_eq!(vp.live_volt_uv(|_| 0xbadf_1234), None);
        assert_eq!(vp.live_volt_uv(|_| 0), None);
        assert_eq!(
            vp.live_volt_uv(|off| if off == 0x2_0340 { 100 } else { 101 }),
            None
        );

        // Non-PWM mode (byte4 & 0x0f != 3) or wrong version returns None.
        prom[0x384] = 0x01;
        assert_eq!(read_prom_vbios_volt_pwm_v50(prom_reader(&prom)), None);
        prom[0x384] = 0x03;
        prom[0x380] = 0x40;
        assert_eq!(read_prom_vbios_volt_pwm_v50(prom_reader(&prom)), None);
    }

    #[test]
    fn volt_pwm_v50_handles_negative_offset_scale_inversion() {
        // Signed 22-bit negative offset_scale_uv (-500_000 uV) inverts duty = period - raw_duty.
        let neg_raw = (-500_000i32 as u32) & 0x003f_ffff;
        assert_eq!(sign_extend_volt_v50_22(neg_raw), -500_000);

        let vp = VbiosVoltPwmV50 {
            min_uv: 700_000,
            max_uv: 1_250_000,
            base_uv: 1_200_000,
            offset_scale_uv: -500_000,
        };
        // period = 100, raw duty = 60 -> eff_duty = 40 -> 1_200_000 + (40 * -500_000) / 100 = 1_000_000 uV.
        let uv = vp.live_volt_uv(|off| match off {
            0x2_0340 => 100,
            0x2_0344 => 60,
            _ => 0,
        });
        assert_eq!(uv, Some(1_000_000));
    }

    #[test]
    fn read_prom_vbios_volt_pwm_v50_parses_gm107_and_decodes_stock_vid_duties() {
        // EVGA GeForce GTX 750 Ti (GM107, 10de:1380, subsystem 3842:3751, VBIOS 82.07.32.00.50).
        // Voltage Device Table 5.0 header (29 bytes) at ROM 0x77eb, BIT 'P' v2 data 0x2c1,
        // slot +0x0c. ROM sha256 6c967247...d9ee1733 (166,912 bytes).
        let mut prom = [0u8; 0x500];
        let mut bit_p = [0u8; 0x10];
        bit_p[0x0c..0x10].copy_from_slice(&0x380u32.to_le_bytes());
        prom[0x280..0x290].copy_from_slice(&bit_p);
        prom[0x380..0x39d].copy_from_slice(&[
            0x50, 0x1d, 0x04, 0x08, 0x03, 0x03, 0x88, 0x2a, 0x11, 0xff, 0xc0, 0x27, 0x09, 0x00,
            0x80, 0x4f, 0x12, 0x00, 0xc0, 0x27, 0x09, 0x01, 0xc0, 0x27, 0x09, 0x00, 0x00, 0x80,
            0x00,
        ]);
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x10, 0x00, 0x80, 0x02]);

        let vp = read_prom_vbios_volt_pwm_v50(prom_reader(&prom)).expect("valid v5.0 PWM table");
        assert_eq!(
            vp,
            VbiosVoltPwmV50 {
                min_uv: 600_000,
                max_uv: 1_200_000,
                base_uv: 600_000,
                offset_scale_uv: 600_000,
            }
        );

        // (0x20340, 0x20344) values that stock 580.178.04 read back on this board
        // (mmiotrace stock-clock.HCQg1REx). 600_000 / 96 = 6_250 uV per duty step, exact.
        for (period, duty, uv) in [
            (0x60, 0x36, 937_500),   // before the driver's first write (POST value)
            (0x60, 0x41, 1_006_250), // first write after load
            (0x60, 0x3a, 962_500),   // idle
            (0x60, 0x48, 1_050_000), // P0 step 42
            (0x60, 0x58, 1_150_000), // P0 step 50
            (0x60, 0x60, 1_200_000), // P0 step 52: duty == period gives max_uv
        ] {
            let got = vp.live_volt_uv(|off| match off {
                0x2_0340 => period,
                0x2_0344 => duty,
                _ => 0,
            });
            assert_eq!(got, Some(uv), "period {period:#x} duty {duty:#x}");
        }
    }

    #[test]
    fn fan_cooler_info_and_status_match_580_and_headless_contract() {
        // Headless board (None): info returns zero-filled OK, status returns NOT_SUPPORTED.
        let mut info = [0xffu8; 528];
        assert_eq!(fan_cooler_get_info(None, &mut info), status::OK);
        assert!(info.iter().all(|&b| b == 0));

        let mut st = [0u8; 776];
        put(&mut st, 4, 1);
        assert_eq!(fan_cooler_get_status(None, &mut st), status::NOT_SUPPORTED);

        // Active PWM cooler (e.g. 50% = 0x8000): info reports cooler 0, status populates
        // levelCurrent (+0x10) and levelTarget (+0x18).
        assert_eq!(fan_cooler_get_info(Some(0x8000), &mut info), status::OK);
        assert_eq!(get(&info, 0x04), 1);
        assert_eq!(get(&info, 0x08), 1);
        assert_eq!(get(&info, 0x10), FAN_COOLER_TYPE_ACTIVE_PWM);

        put(&mut st, 4, 1);
        assert_eq!(fan_cooler_get_status(Some(0x8000), &mut st), status::OK);
        assert_eq!(get(&st, 0x04), 1);
        assert_eq!(get(&st, 0x08), FAN_COOLER_TYPE_ACTIVE_PWM);
        assert_eq!(get(&st, 0x10), 0x8000);
        assert_eq!(get(&st, 0x18), 0x8000);

        // Invalid cooler mask rejected.
        put(&mut st, 4, 2);
        assert_eq!(
            fan_cooler_get_status(Some(0x8000), &mut st),
            status::INVALID_ARGUMENT
        );

        // Type-2 Quadro RPM-controlled PMU status (`_nv018075rm` + `_nv027023rm` +
        // `_nv013269rm` 0x46619e..0x466404): carries host+fw type bytes (`02 02`), distinct
        // rpmCurr/rpmTarget/rpmLast, pwmCurrent/pwmRequested/pwmActual, bMaxFanActive, and
        // both ordinary max-ratio and `OBJPMU+0x91a` bounded `[0x4ccd, 0x10000]` level
        // conversions across R580 & R620.
        let quadro_info = crate::gpu::fan_cooler::LiveFanCoolerInfo {
            cooler_idx: [0xff; 4],
            flags: 0x47,
            tach_rate: 2,
            tach_supported: true,
            control_unit: 2,
            tach_pin: 13,
            pwm_scale_slope: 0x1000,
            pwm_scale_offset: 0,
            pwm_source: 10,
            pwm_freq_hz: 27_000,
            max_fan_events: 0x60,
            max_fan_min_time_ms: 5_000,
        };
        let pmu_st = crate::gpu::fan_cooler::LivePmuFanStatus {
            cooler_slot: 0,
            cooler_type: 2,
            fw_cooler_type: 2,
            control_unit: 2,
            rpm_curr: 1320,
            pwm_requested_fxp16: 0x6666,
            max_fan_active: true,
            pwm_actual_fxp16: 0x51eb,
            rpm_target: 1885,
            rpm_last: 1290,
            rpm_min: 1100,
            rpm_max: 3770,
            pwm_min_fxp16: 0x3333,
            pwm_max_fxp16: 0x1_0000,
            bounded_level_scale: false,
        };
        // Independent expected values for ordinary `_nv013269rm` ratio mode (1100/3770,
        // 1320/3770, 1885/3770 rounded with `rem > (den >> 1)`).
        const EXP_ORD_RPM_MIN: u32 = 0x4ab2;
        const EXP_ORD_RPM_CURR: u32 = 0x59a2;
        const EXP_ORD_RPM_TARGET: u32 = 0x8000;

        let id0 = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 0,
            cooler_type: 2,
            info: quadro_info,
        };
        // Full 528-byte R580 & 1,432-byte R620 stock Quadro GV100 GET_INFO parity
        // (`_nv057638rm` + `_nv017920rm` + `_nv027026rm` + `_nv027027rm`), both with and
        // without a live PWM sample.
        let mut expected_stock_info580 = [0u8; 528];
        crate::le::idx::copy(
            &mut expected_stock_info580[0x00..0x30],
            &[
                0xff, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff,
                0xff, 0xff, 0x02, 0x00, 0x00, 0x00, 0x47, 0x00, 0x00, 0x00, 0x02, 0x01, 0x02, 0x0d,
                0x00, 0x10, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x78, 0x69, 0x00, 0x00, 0x60, 0x00,
                0x00, 0x00, 0x88, 0x13, 0x00, 0x00,
            ],
        );
        let mut translated_info = [0u8; 1432];
        for pwm_opt in [Some(0x4ccd), None] {
            let mut info580 = [0xa5u8; 528];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, Some(id0), None, &mut info580),
                status::OK
            );
            assert_eq!(info580, expected_stock_info580);
            let mut info620 = [0xa5u8; 1432];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, Some(id0), None, &mut info620),
                status::OK
            );
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
                &expected_stock_info580,
                &mut translated_info,
            )
            .unwrap();
            assert_eq!(info620, translated_info);
        }

        // Empty `objMask == 0` GET_STATUS request on an active cooler returns `OK` with zero
        // mask on both R580 & R620 (matching stock `_nv017921rm` and saved Quadro captures),
        // even when PMU status or PWM sample is absent.
        for (pwm_opt, pmu_opt) in [(Some(0x4ccd), Some(pmu_st)), (None, None)] {
            let mut empty580 = [0u8; 776];
            assert_eq!(
                fan_cooler_get_status_with_pmu(pwm_opt, Some(id0), pmu_opt, &mut empty580),
                status::OK
            );
            assert!(empty580.iter().all(|&b| b == 0));
            let mut empty620 = [0u8; 844];
            assert_eq!(
                fan_cooler_get_status_with_pmu(pwm_opt, Some(id0), pmu_opt, &mut empty620),
                status::OK
            );
            let mut empty_translated = [0u8; 844];
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                &empty580,
                &mut empty_translated,
            )
            .unwrap();
            assert_eq!(empty620, empty_translated);
        }

        let mut st580 = [0u8; 776];
        put(&mut st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id0), Some(pmu_st), &mut st580),
            status::OK
        );
        assert_eq!(get(&st580, 0x08), 0x0202); // host type 2 | (fw type 2 << 8)
        assert_eq!(get(&st580, 0x0c), 1320); // rpmCurr
        assert_eq!(get(&st580, 0x10), EXP_ORD_RPM_MIN);
        assert_eq!(get(&st580, 0x14), 0x1_0000); // levelMax
        assert_eq!(get(&st580, 0x18), EXP_ORD_RPM_CURR);
        assert_eq!(get(&st580, 0x1c), EXP_ORD_RPM_TARGET);
        assert_eq!(get(&st580, 0x20), 0x4ccd); // pwmCurrent
        assert_eq!(get(&st580, 0x24), 0x6666); // pwmRequested
        assert_eq!(st580[0x28], 1); // bMaxFanActive
        assert_eq!(get(&st580, 0x2c), 0x51eb); // pwmActual
        assert_eq!(get(&st580, 0x30), 1885); // rpmTarget
        assert_eq!(get(&st580, 0x34), 1290); // rpmLast

        let mut st620 = [0u8; 844];
        put(&mut st620, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id0), Some(pmu_st), &mut st620),
            status::OK
        );
        assert_eq!(get(&st620, 0x0c), 0x0202);
        assert_eq!(get(&st620, 0x14), 1320);
        assert_eq!(get(&st620, 0x18), EXP_ORD_RPM_MIN);
        assert_eq!(get(&st620, 0x1c), 0x1_0000);
        assert_eq!(get(&st620, 0x20), EXP_ORD_RPM_CURR);
        assert_eq!(get(&st620, 0x24), EXP_ORD_RPM_TARGET);
        assert_eq!(get(&st620, 0x28), 0x4ccd);
        assert_eq!(get(&st620, 0x2c), 0x6666);
        assert_eq!(st620[0x30], 1);
        assert_eq!(get(&st620, 0x34), 0x51eb);
        assert_eq!(get(&st620, 0x38), 1885);
        assert_eq!(get(&st620, 0x3c), 1290);

        let mut translated = [0u8; 844];
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, st620);

        // Stock `_nv027023rm` (`0x464a0a..0x464a0f`) copies `fw_cooler_type` verbatim into
        // entry byte `+1` with no substitution (including `0`, and distinct host vs fw bytes)
        // across both R580 and R620 ABIs.
        for (host_ty, fw_ty, exp_word) in [
            (2u8, 0u8, 0x0002u32),
            (3u8, 2u8, 0x0203u32),
            (2u8, 3u8, 0x0302u32),
        ] {
            let id_var = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
                cooler_slot: 0,
                cooler_type: host_ty,
                info: quadro_info,
            };
            let st_var = crate::gpu::fan_cooler::LivePmuFanStatus {
                cooler_type: host_ty,
                fw_cooler_type: fw_ty,
                ..pmu_st
            };
            let mut v580 = [0u8; 776];
            put(&mut v580, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id_var), Some(st_var), &mut v580),
                status::OK
            );
            assert_eq!(v580[0x08], host_ty);
            assert_eq!(v580[0x09], fw_ty);
            assert_eq!(get(&v580, 0x08), exp_word);
            let mut v620 = [0u8; 844];
            put(&mut v620, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id_var), Some(st_var), &mut v620),
                status::OK
            );
            assert_eq!(v620[0x0c], host_ty);
            assert_eq!(v620[0x0d], fw_ty);
            assert_eq!(get(&v620, 0x0c), exp_word);
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                &v580,
                &mut translated,
            )
            .unwrap();
            assert_eq!(translated, v620);
        }

        // Alternate `OBJPMU+0x91a` (`_nv019486rm` `0x87108`) bounded level conversion mode:
        // RPM mode (`_nv013269rm` `0x4661ee..0x466404`): 1100..3770 RPM with 1320 curr and
        // 1885 target gives levelMin=0x4ccd, levelCurrent=0x5b8b, levelTarget=0x817a, plus
        // exact clamp edges (0 -> 0, <= min -> 0x4ccd, >= max -> 0x10000).
        let bounded_rpm_st = crate::gpu::fan_cooler::LivePmuFanStatus {
            bounded_level_scale: true,
            ..pmu_st
        };
        let mut b_st580 = [0u8; 776];
        put(&mut b_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id0),
                Some(bounded_rpm_st),
                &mut b_st580
            ),
            status::OK
        );
        assert_eq!(get(&b_st580, 0x10), 0x4ccd); // levelMin
        assert_eq!(get(&b_st580, 0x14), 0x1_0000); // levelMax
        assert_eq!(get(&b_st580, 0x18), 0x5b8b); // levelCurrent (1320 RPM)
        assert_eq!(get(&b_st580, 0x1c), 0x817a); // levelTarget (1885 RPM)
        let mut b_st620 = [0u8; 844];
        put(&mut b_st620, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id0),
                Some(bounded_rpm_st),
                &mut b_st620
            ),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &b_st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, b_st620);

        for (rpm_curr, rpm_target, exp_curr, exp_target) in [
            (0, 0, 0, 0),
            (900, 1100, 0x4ccd, 0x4ccd),
            (3770, 4000, 0x1_0000, 0x1_0000),
        ] {
            let edge = crate::gpu::fan_cooler::LivePmuFanStatus {
                rpm_curr,
                rpm_target,
                ..bounded_rpm_st
            };
            put(&mut b_st580, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id0), Some(edge), &mut b_st580),
                status::OK
            );
            assert_eq!(get(&b_st580, 0x18), exp_curr);
            assert_eq!(get(&b_st580, 0x1c), exp_target);
        }

        // PWM-controlled cooler (`control_unit == 1`, `_nv027022rm`): ordinary ratio mode
        // (`0x465b70..0x465bb2`) vs `OBJPMU+0x91a` bounded mode (`0x465b3e..0x465cad`) with
        // independent expected literals.
        let pwm_ord_st = crate::gpu::fan_cooler::LivePmuFanStatus {
            cooler_type: 1,
            fw_cooler_type: 1,
            control_unit: 1,
            bounded_level_scale: false,
            ..pmu_st
        };
        put(&mut b_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), None, Some(pwm_ord_st), &mut b_st580),
            status::OK
        );
        assert_eq!(get(&b_st580, 0x08), 0x0101);
        assert_eq!(get(&b_st580, 0x10), 0x3333); // 0x3333 / 0x10000
        assert_eq!(get(&b_st580, 0x18), 0x4ccd); // 0x4ccd / 0x10000
        assert_eq!(get(&b_st580, 0x1c), 0x4ccd);
        let pwm_bounded_st = crate::gpu::fan_cooler::LivePmuFanStatus {
            bounded_level_scale: true,
            ..pwm_ord_st
        };
        put(&mut b_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), None, Some(pwm_bounded_st), &mut b_st580),
            status::OK
        );
        assert_eq!(get(&b_st580, 0x10), 0x4ccd);
        assert_eq!(get(&b_st580, 0x18), 0x6333); // bounded 0x4ccd in [0x3333, 0x10000]
        assert_eq!(get(&b_st580, 0x1c), 0x6333);
        for (pwm_val, exp_lvl) in [
            (0, 0),
            (0x2000, 0x4ccd),
            (0x3333, 0x4ccd),
            (0x1_0000, 0x1_0000),
        ] {
            put(&mut b_st580, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(pwm_val),
                    None,
                    Some(pwm_bounded_st),
                    &mut b_st580
                ),
                status::OK
            );
            assert_eq!(get(&b_st580, 0x18), exp_lvl);
            assert_eq!(get(&b_st580, 0x1c), exp_lvl);
        }

        // Equal bounds in `OBJPMU+0x91a` bounded mode (`_nv013269rm` / `_nv027022rm`): clamp
        // checks run before computing `span`, so `min == max` still yields `levelMin = 0x4ccd`
        // and maps `0 -> 0`, `<= min -> 0x4ccd`, `> min -> 0x10000` on both R580 and R620.
        let eq_rpm = crate::gpu::fan_cooler::LivePmuFanStatus {
            rpm_min: 1500,
            rpm_max: 1500,
            rpm_curr: 1500,
            rpm_target: 1600,
            ..bounded_rpm_st
        };
        put(&mut b_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x5000), Some(id0), Some(eq_rpm), &mut b_st580),
            status::OK
        );
        assert_eq!(get(&b_st580, 0x10), 0x4ccd);
        assert_eq!(get(&b_st580, 0x18), 0x4ccd);
        assert_eq!(get(&b_st580, 0x1c), 0x1_0000);
        put(&mut b_st620, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x5000), Some(id0), Some(eq_rpm), &mut b_st620),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &b_st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, b_st620);

        let eq_pwm = crate::gpu::fan_cooler::LivePmuFanStatus {
            pwm_min_fxp16: 0x8000,
            pwm_max_fxp16: 0x8000,
            ..pwm_bounded_st
        };
        for (pwm_val, exp_lvl) in [(0, 0), (0x8000, 0x4ccd), (0x9000, 0x1_0000)] {
            put(&mut b_st580, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(pwm_val), None, Some(eq_pwm), &mut b_st580),
                status::OK
            );
            assert_eq!(get(&b_st580, 0x10), 0x4ccd);
            assert_eq!(get(&b_st580, 0x18), exp_lvl);
            assert_eq!(get(&b_st580, 0x1c), exp_lvl);
            put(&mut b_st620, 4, 1);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(pwm_val), None, Some(eq_pwm), &mut b_st620),
                status::OK
            );
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                &b_st580,
                &mut translated,
            )
            .unwrap();
            assert_eq!(translated, b_st620);
        }

        // Sparse cooler slot 1 (`mask = 0b10`) preserves its real BOARDOBJ slot index and
        // static cooler metadata across both GET_INFO and GET_STATUS (R580, R620, and
        // r620_translate), accepts `objMask == 0`, and rejects requests targeting slot 0.
        let id1 = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 1,
            cooler_type: 2,
            info: quadro_info,
        };
        let sparse_st = crate::gpu::fan_cooler::LivePmuFanStatus {
            cooler_slot: 1,
            ..pmu_st
        };
        let mut s_info580 = [0u8; 528];
        assert_eq!(
            fan_cooler_get_info_with_pmu(Some(0x4ccd), Some(id1), Some(sparse_st), &mut s_info580),
            status::OK
        );
        assert_eq!(s_info580[0x00], 0xff);
        assert_eq!(get(&s_info580, 0x04), 0b10);
        assert_eq!(get(&s_info580, 0x08), 0b10);
        assert_eq!(get(&s_info580, 0x0c), 0xffff_ffff);
        assert_eq!(get(&s_info580, 0x10), 0); // slot 0 empty
        assert_eq!(get(&s_info580, 0x10 + 32), 2); // slot 1 type 2
        assert_eq!(get(&s_info580, 0x10 + 32 + 0x04), 0x47);
        assert_eq!(get(&s_info580, 0x10 + 32 + 0x14), 27_000);
        let mut s_info620 = [0u8; 1432];
        assert_eq!(
            fan_cooler_get_info_with_pmu(Some(0x4ccd), Some(id1), Some(sparse_st), &mut s_info620),
            status::OK
        );
        assert_eq!(get(&s_info620, 0x10), 0xffff_ffff);
        assert_eq!(get(&s_info620, 0x18 + 88), 2);
        assert_eq!(get(&s_info620, 0x18 + 88 + 0x18), 27_000);
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
            &s_info580,
            &mut translated_info,
        )
        .unwrap();
        assert_eq!(translated_info, s_info620);

        let mut s_st580 = [0u8; 776];
        put(&mut s_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), Some(sparse_st), &mut s_st580),
            status::INVALID_ARGUMENT
        );
        put(&mut s_st580, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), Some(sparse_st), &mut s_st580),
            status::OK
        );
        assert_eq!(get(&s_st580, 0x04), 0b10);
        assert_eq!(get(&s_st580, 0x08), 0); // slot 0 untouched
        assert_eq!(get(&s_st580, 0x08 + 48), 0x0202);
        assert_eq!(get(&s_st580, 0x08 + 48 + 0x04), 1320);
        assert_eq!(get(&s_st580, 0x08 + 48 + 0x24), 0x51eb);
        assert_eq!(get(&s_st580, 0x08 + 48 + 0x28), 1885);
        let mut s_st620 = [0u8; 844];
        put(&mut s_st620, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), Some(sparse_st), &mut s_st620),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &s_st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, s_st620);

        // Transient PMU GET_STATUS fallback on a type-2 tach-corrected cooler (`pmu_status == None`,
        // `cooler_identity == Some(id1)`): GET_INFO preserves slot 1 (`mask = 0b10`, type `2`,
        // and all static cooler metadata) even when BAR0 SCI_FAN PWM is also unreadable (`None`),
        // while GET_STATUS rejects wrong masks with `INVALID_ARGUMENT` and treats missing RPM
        // telemetry as `NOT_SUPPORTED` in both ABIs rather than fabricating zeroed RPM fields.
        for pwm_opt in [Some(0x4ccd), None] {
            let mut fb_info580 = [0u8; 528];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, Some(id1), None, &mut fb_info580),
                status::OK
            );
            assert_eq!(fb_info580[0x00], 0xff);
            assert_eq!(get(&fb_info580, 0x04), 0b10);
            assert_eq!(get(&fb_info580, 0x08), 0b10);
            assert_eq!(get(&fb_info580, 0x0c), 0xffff_ffff);
            assert_eq!(get(&fb_info580, 0x10 + 32), 2);
            assert_eq!(get(&fb_info580, 0x10 + 32 + 0x04), 0x47);
            assert_eq!(get(&fb_info580, 0x10 + 32 + 0x14), 27_000);
            let mut fb_info620 = [0u8; 1432];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, Some(id1), None, &mut fb_info620),
                status::OK
            );
            assert_eq!(get(&fb_info620, 0x18 + 88), 2);
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
                &fb_info580,
                &mut translated_info,
            )
            .unwrap();
            assert_eq!(translated_info, fb_info620);
        }
        let mut fb_st580 = [0u8; 776];
        put(&mut fb_st580, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), None, &mut fb_st580),
            status::INVALID_ARGUMENT
        );
        put(&mut fb_st580, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), None, &mut fb_st580),
            status::NOT_SUPPORTED
        );
        let mut fb_st620 = [0u8; 844];
        put(&mut fb_st620, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1), None, &mut fb_st620),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            fan_cooler_get_status_with_pmu(None, Some(id1), None, &mut fb_st580),
            status::NOT_SUPPORTED
        );

        // Type-1 PWM-only cooler fallback (`cooler_type = 1`, `control_unit = 1`,
        // `pmu_status == None`, `Some(pwm)`) reports slot 1 PWM levels and `pwmCurrent`
        // across R580/R620/r620_translate.
        let id1_pwm = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 1,
            cooler_type: 1,
            info: crate::gpu::fan_cooler::LiveFanCoolerInfo {
                control_unit: 1,
                ..crate::gpu::fan_cooler::LiveFanCoolerInfo::DEFAULT
            },
        };
        put(&mut fb_st580, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1_pwm), None, &mut fb_st580),
            status::OK
        );
        assert_eq!(get(&fb_st580, 0x04), 0b10);
        assert_eq!(get(&fb_st580, 0x08 + 48), 0x0001);
        assert_eq!(get(&fb_st580, 0x08 + 48 + 0x0c), 0x1_0000);
        assert_eq!(get(&fb_st580, 0x08 + 48 + 0x10), 0x4ccd);
        assert_eq!(get(&fb_st580, 0x08 + 48 + 0x14), 0x4ccd);
        assert_eq!(get(&fb_st580, 0x08 + 48 + 0x18), 0x4ccd);
        put(&mut fb_st620, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id1_pwm), None, &mut fb_st620),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &fb_st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, fb_st620);

        // Legacy BAR0 path (cooler_identity == None, pmu_status == None) preserves exact pre-existing layout.
        let mut legacy = [0u8; 776];
        put(&mut legacy, 4, 1);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x8000), None, None, &mut legacy),
            status::OK
        );
        assert_eq!(get(&legacy, 0x08), FAN_COOLER_TYPE_ACTIVE_PWM);
        assert_eq!(get(&legacy, 0x0c), 0);
        assert_eq!(get(&legacy, 0x10), 0x8000);
        assert_eq!(get(&legacy, 0x18), 0x8000);
        assert_eq!(get(&legacy, 0x20), 0);
        assert_eq!(get(&legacy, 0x24), 0);
        assert_eq!(legacy[0x28], 0);
        assert_eq!(get(&legacy, 0x2c), 0);

        // Authoritative `cooler_identity` consistency when `pmu_status` disagrees on slot or
        // resolved cooler type, plus sentinel-filled buffer preservation on every error path.
        let mut stale_slot0_pmu = pmu_st;
        stale_slot0_pmu.cooler_slot = 0; // conflicts with id1 (slot 1, type 2)
        let mut info_id1 = [0u8; 528];
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(stale_slot0_pmu),
                &mut info_id1
            ),
            status::OK
        );
        assert_eq!(get(&info_id1, 0x04), 0b10);

        // PMU-sample-only path (`cooler_identity == None`, `pmu_status == Some(sparse_st)`):
        // GET_INFO and GET_STATUS resolve the same effective cooler (slot 1, type 2), so
        // feeding the actual advertised GET_INFO mask straight into GET_STATUS succeeds on both
        // R580 and R620 with matching translated replies.
        let mut pmu_only_info580 = [0u8; 528];
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                None,
                Some(sparse_st),
                &mut pmu_only_info580
            ),
            status::OK
        );
        let advertised_mask_580 = get(&pmu_only_info580, 0x04);
        assert_eq!(advertised_mask_580, 0b10);
        assert_eq!(get(&pmu_only_info580, 0x10 + 32), 2);
        assert_eq!(pmu_only_info580[0x10 + 32 + 0x04 + 0x06], 2); // control_unit = 2 (RPM)
        assert_eq!(pmu_only_info580[0x10 + 32 + 0x04 + 0x07], 0xff); // absent tach_pin sentinel
        let mut pmu_only_info620 = [0u8; 1432];
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                None,
                Some(sparse_st),
                &mut pmu_only_info620
            ),
            status::OK
        );
        let advertised_mask_620 = get(&pmu_only_info620, 0x04);
        assert_eq!(advertised_mask_620, 0b10);
        assert_eq!(get(&pmu_only_info620, 0x18 + 88), 2);
        assert_eq!(pmu_only_info620[0x18 + 88 + 0x08 + 0x06], 2); // control_unit = 2 (RPM)
        assert_eq!(pmu_only_info620[0x18 + 88 + 0x08 + 0x07], 0xff); // absent tach_pin sentinel
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
            &pmu_only_info580,
            &mut translated_info,
        )
        .unwrap();
        assert_eq!(translated_info, pmu_only_info620);

        let mut pmu_only_st580 = [0u8; 776];
        put(&mut pmu_only_st580, 4, advertised_mask_580);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                None,
                Some(sparse_st),
                &mut pmu_only_st580
            ),
            status::OK
        );
        assert_eq!(get(&pmu_only_st580, 0x04), 0b10);
        assert_eq!(get(&pmu_only_st580, 0x08 + 48), 0x0202);
        assert_eq!(get(&pmu_only_st580, 0x08 + 48 + 0x04), 1320);
        assert_eq!(get(&pmu_only_st580, 0x08 + 48 + 0x08), EXP_ORD_RPM_MIN);
        assert_eq!(get(&pmu_only_st580, 0x08 + 48 + 0x10), EXP_ORD_RPM_CURR);
        assert_eq!(get(&pmu_only_st580, 0x08 + 48 + 0x14), EXP_ORD_RPM_TARGET);
        let mut pmu_only_st620 = [0u8; 844];
        put(&mut pmu_only_st620, 4, advertised_mask_620);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                None,
                Some(sparse_st),
                &mut pmu_only_st620
            ),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &pmu_only_st580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, pmu_only_st620);

        // Slot mismatch on type-2 identity: wrong mask 0b01 -> INVALID_ARGUMENT (untouched),
        // matching mask 0b10 -> NOT_SUPPORTED (untouched), empty mask 0 -> OK with zero mask.
        let mut sentinel580 = [0xa5u8; 776];
        put(&mut sentinel580, 4, 0b01);
        let snap = sentinel580;
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(stale_slot0_pmu),
                &mut sentinel580
            ),
            status::INVALID_ARGUMENT
        );
        assert_eq!(sentinel580, snap);

        put(&mut sentinel580, 4, 0b10);
        let snap = sentinel580;
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(stale_slot0_pmu),
                &mut sentinel580
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(sentinel580, snap);

        put(&mut sentinel580, 4, 0);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(stale_slot0_pmu),
                &mut sentinel580
            ),
            status::OK
        );
        assert!(sentinel580.iter().all(|&b| b == 0));

        // Type mismatch on same slot (slot 1 type-2 identity + slot 1 type-3 PMU sample):
        // dropped -> NOT_SUPPORTED, sentinel buffer preserved.
        let mut stale_type3_pmu = sparse_st;
        stale_type3_pmu.cooler_type = 3;
        let mut sentinel580 = [0xa5u8; 776];
        put(&mut sentinel580, 4, 0b10);
        let snap = sentinel580;
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(stale_type3_pmu),
                &mut sentinel580
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(sentinel580, snap);

        // Type-3 identity (including raw type 0 resolved to 3, `control_unit = 1` PWM) ignores
        // mismatched PMU sample (wrong slot or wrong type) and falls back cleanly to retained
        // slot/type + live PWM without leaking mismatched PMU fields.
        let id1_ty3 = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 1,
            cooler_type: 0, // resolves to FAN_COOLER_TYPE_ACTIVE_PWM (3)
            info: crate::gpu::fan_cooler::LiveFanCoolerInfo {
                control_unit: 1,
                ..crate::gpu::fan_cooler::LiveFanCoolerInfo::DEFAULT
            },
        };
        for mismatched in [stale_slot0_pmu, sparse_st] {
            let mut st3 = [0u8; 776];
            put(&mut st3, 4, 0b10);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(id1_ty3),
                    Some(mismatched),
                    &mut st3
                ),
                status::OK
            );
            assert_eq!(get(&st3, 0x04), 0b10);
            assert_eq!(get(&st3, 0x08 + 48), 0x0003);
            assert_eq!(get(&st3, 0x08 + 48 + 0x04), 0); // rpmCurr not leaked
            assert_eq!(get(&st3, 0x08 + 48 + 0x0c), 0x1_0000);
            assert_eq!(get(&st3, 0x08 + 48 + 0x10), 0x4ccd);
            assert_eq!(get(&st3, 0x08 + 48 + 0x14), 0x4ccd);
            assert_eq!(get(&st3, 0x08 + 48 + 0x18), 0x4ccd);
            assert_eq!(get(&st3, 0x08 + 48 + 0x1c), 0); // pwmRequested not leaked
            assert_eq!(st3[0x08 + 48 + 0x20], 0); // bMaxFanActive not leaked
        }

        // Unsupported `(host_type, control_unit)` combinations (`_nv027021rm` `0x464d99..0x464da8`,
        // `_nv027022rm` `0x465b07`, `_nv013269rm` `0x4661b6`) leave all four normalized level
        // fields (`levelMin`, `levelMax`, `levelCurrent`, `levelTarget`) zero while preserving
        // raw telemetry (`rpmCurr`, `pwmCurrent`, `pwmRequested`, `bMaxFanActive`, and type-2
        // `pwmActual`/`rpmTarget`/`rpmLast`), on both R580 and R620.
        for (host_ty, fw_ty, unit) in [
            (2u8, 2u8, 0u8), // type-2 with unspecified unit
            (2u8, 2u8, 3u8), // type-2 with unsupported unit 3
            (1u8, 1u8, 0u8), // type-1 with unspecified unit
            (1u8, 1u8, 2u8), // non-type-2 with RPM unit 2
            (3u8, 3u8, 2u8), // type-3 with RPM unit 2
            (3u8, 3u8, 3u8), // type-3 with unsupported unit 3
        ] {
            let unsup_id = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
                cooler_slot: 1,
                cooler_type: host_ty,
                info: crate::gpu::fan_cooler::LiveFanCoolerInfo {
                    control_unit: unit,
                    ..quadro_info
                },
            };
            let unsup_pmu = crate::gpu::fan_cooler::LivePmuFanStatus {
                cooler_slot: 1,
                cooler_type: host_ty,
                fw_cooler_type: fw_ty,
                control_unit: unit,
                ..pmu_st
            };
            let mut u580 = [0u8; 776];
            put(&mut u580, 4, 0b10);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(unsup_id),
                    Some(unsup_pmu),
                    &mut u580
                ),
                status::OK
            );
            let e = 0x08 + 48;
            assert_eq!(get(&u580, e), u32::from(host_ty) | (u32::from(fw_ty) << 8));
            assert_eq!(get(&u580, e + 0x04), 1320); // raw rpmCurr preserved
            assert_eq!(get(&u580, e + 0x08), 0); // levelMin zero
            assert_eq!(get(&u580, e + 0x0c), 0); // levelMax zero
            assert_eq!(get(&u580, e + 0x10), 0); // levelCurrent zero
            assert_eq!(get(&u580, e + 0x14), 0); // levelTarget zero
            assert_eq!(get(&u580, e + 0x18), 0x4ccd); // raw pwmCurrent preserved
            assert_eq!(get(&u580, e + 0x1c), 0x6666); // raw pwmRequested preserved
            assert_eq!(u580[e + 0x20], 1); // raw bMaxFanActive preserved
            if host_ty == 2 {
                assert_eq!(get(&u580, e + 0x24), 0x51eb);
                assert_eq!(get(&u580, e + 0x28), 1885);
                assert_eq!(get(&u580, e + 0x2c), 1290);
            }
            let mut u620 = [0u8; 844];
            put(&mut u620, 4, 0b10);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(unsup_id),
                    Some(unsup_pmu),
                    &mut u620
                ),
                status::OK
            );
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                &u580,
                &mut translated,
            )
            .unwrap();
            assert_eq!(translated, u620);

            // Identity-only fallback for non-type-2 coolers with non-PWM units (0, 2, 3)
            // keeps all four normalized level fields zero while still reporting raw `pwmCurrent`.
            if host_ty != 2 {
                let mut f580 = [0u8; 776];
                put(&mut f580, 4, 0b10);
                assert_eq!(
                    fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(unsup_id), None, &mut f580),
                    status::OK
                );
                assert_eq!(get(&f580, e), u32::from(host_ty));
                assert_eq!(get(&f580, e + 0x08), 0);
                assert_eq!(get(&f580, e + 0x0c), 0);
                assert_eq!(get(&f580, e + 0x10), 0);
                assert_eq!(get(&f580, e + 0x14), 0);
                assert_eq!(get(&f580, e + 0x18), 0x4ccd);
                let mut f620 = [0u8; 844];
                put(&mut f620, 4, 0b10);
                assert_eq!(
                    fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(unsup_id), None, &mut f620),
                    status::OK
                );
                crate::rmapi::r620_translate::decode_single_reply(
                    crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                    &f580,
                    &mut translated,
                )
                .unwrap();
                assert_eq!(translated, f620);
            }
        }

        // Empty GET_INFO replies (both headless and out-of-range slot >= 16) match between
        // native R620 (`01 00 00 00` header version, zeroed body) and `r620_translate` of R580.
        let bad_slot_info_id = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 16,
            ..id0
        };
        for (pwm_opt, id_opt) in [(None, None), (Some(0x4ccd), Some(bad_slot_info_id))] {
            let mut empty_info580 = [0xa5u8; 528];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, id_opt, None, &mut empty_info580),
                status::OK
            );
            assert!(empty_info580.iter().all(|&b| b == 0));
            let mut empty_info620 = [0xa5u8; 1432];
            assert_eq!(
                fan_cooler_get_info_with_pmu(pwm_opt, id_opt, None, &mut empty_info620),
                status::OK
            );
            assert_eq!(get(&empty_info620, 0x00), 1);
            assert!(empty_info620[4..].iter().all(|&b| b == 0));
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
                &empty_info580,
                &mut translated_info,
            )
            .unwrap();
            assert_eq!(translated_info, empty_info620);
        }

        // Control-unit reconciliation invariant across both R580 and R620 ABIs:
        // 1) Type-2 identity (`control_unit = 2` RPM) + same-slot type-2 PMU sample with
        //    conflicting `control_unit = 1` (PWM): GET_INFO advertises `control_unit = 2`,
        //    GET_STATUS drops the conflicting sample and returns NOT_SUPPORTED with sentinel
        //    buffers untouched on both R580 and R620.
        let conflicting_pwm_unit = crate::gpu::fan_cooler::LivePmuFanStatus {
            control_unit: 1,
            ..sparse_st
        };
        let mut cu_info580 = [0u8; 528];
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(conflicting_pwm_unit),
                &mut cu_info580
            ),
            status::OK
        );
        assert_eq!(cu_info580[0x10 + 32 + 0x04 + 0x06], 2);
        let mut cu_info620 = [0u8; 1432];
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(conflicting_pwm_unit),
                &mut cu_info620
            ),
            status::OK
        );
        assert_eq!(cu_info620[0x18 + 88 + 0x08 + 0x06], 2);
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
            &cu_info580,
            &mut translated_info,
        )
        .unwrap();
        assert_eq!(translated_info, cu_info620);
        let mut cu_sent580 = [0xa5u8; 776];
        put(&mut cu_sent580, 4, 0b10);
        let snap580 = cu_sent580;
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(conflicting_pwm_unit),
                &mut cu_sent580
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(cu_sent580, snap580);
        let mut cu_sent620 = [0xa5u8; 844];
        put(&mut cu_sent620, 4, 0b10);
        let snap620 = cu_sent620;
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1),
                Some(conflicting_pwm_unit),
                &mut cu_sent620
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(cu_sent620, snap620);

        // 2) Type-3 identity (`control_unit = 1` PWM) + same-slot type-3 PMU sample with
        //    conflicting `control_unit = 2` (RPM): GET_INFO advertises `control_unit = 1`,
        //    GET_STATUS drops the conflicting PMU sample and falls back cleanly to retained PWM
        //    without leaking PMU tach/RPM fields across both R580 and R620.
        let id1_ty3_pwm = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 1,
            cooler_type: 3,
            info: crate::gpu::fan_cooler::LiveFanCoolerInfo {
                control_unit: 1,
                ..crate::gpu::fan_cooler::LiveFanCoolerInfo::DEFAULT
            },
        };
        let conflicting_ty3_rpm = crate::gpu::fan_cooler::LivePmuFanStatus {
            cooler_type: 3,
            fw_cooler_type: 3,
            control_unit: 2,
            ..sparse_st
        };
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                Some(id1_ty3_pwm),
                Some(conflicting_ty3_rpm),
                &mut cu_info580
            ),
            status::OK
        );
        assert_eq!(cu_info580[0x10 + 32 + 0x04 + 0x06], 1);
        assert_eq!(
            fan_cooler_get_info_with_pmu(
                Some(0x4ccd),
                Some(id1_ty3_pwm),
                Some(conflicting_ty3_rpm),
                &mut cu_info620
            ),
            status::OK
        );
        assert_eq!(cu_info620[0x18 + 88 + 0x08 + 0x06], 1);
        let mut cu_fb580 = [0u8; 776];
        put(&mut cu_fb580, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1_ty3_pwm),
                Some(conflicting_ty3_rpm),
                &mut cu_fb580
            ),
            status::OK
        );
        assert_eq!(get(&cu_fb580, 0x08 + 48), 0x0003);
        assert_eq!(get(&cu_fb580, 0x08 + 48 + 0x04), 0); // rpmCurr not leaked
        assert_eq!(get(&cu_fb580, 0x08 + 48 + 0x10), 0x4ccd);
        assert_eq!(get(&cu_fb580, 0x08 + 48 + 0x14), 0x4ccd);
        assert_eq!(get(&cu_fb580, 0x08 + 48 + 0x1c), 0); // pwmRequested not leaked
        let mut cu_fb620 = [0u8; 844];
        put(&mut cu_fb620, 4, 0b10);
        assert_eq!(
            fan_cooler_get_status_with_pmu(
                Some(0x4ccd),
                Some(id1_ty3_pwm),
                Some(conflicting_ty3_rpm),
                &mut cu_fb620
            ),
            status::OK
        );
        crate::rmapi::r620_translate::decode_single_reply(
            crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
            &cu_fb580,
            &mut translated,
        )
        .unwrap();
        assert_eq!(translated, cu_fb620);

        // 3) Unspecified sample `control_unit = 0` inherits authoritative `id1.info.control_unit = 2`
        //    (and vice versa: `id.info.control_unit = 0` inherits sample `control_unit = 2`), so
        //    GET_INFO and GET_STATUS agree on RPM level conversion across both R580 and R620.
        let unspec_cu_pmu = crate::gpu::fan_cooler::LivePmuFanStatus {
            control_unit: 0,
            ..sparse_st
        };
        let id1_unspec_cu = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            info: crate::gpu::fan_cooler::LiveFanCoolerInfo {
                control_unit: 0,
                ..quadro_info
            },
            ..id1
        };
        for (id_case, pmu_case) in [(id1, unspec_cu_pmu), (id1_unspec_cu, sparse_st)] {
            assert_eq!(
                fan_cooler_get_info_with_pmu(
                    Some(0x4ccd),
                    Some(id_case),
                    Some(pmu_case),
                    &mut cu_info580
                ),
                status::OK
            );
            assert_eq!(cu_info580[0x10 + 32 + 0x04 + 0x06], 2);
            assert_eq!(
                fan_cooler_get_info_with_pmu(
                    Some(0x4ccd),
                    Some(id_case),
                    Some(pmu_case),
                    &mut cu_info620
                ),
                status::OK
            );
            assert_eq!(cu_info620[0x18 + 88 + 0x08 + 0x06], 2);
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_INFO,
                &cu_info580,
                &mut translated_info,
            )
            .unwrap();
            assert_eq!(translated_info, cu_info620);

            let mut cu_ok580 = [0u8; 776];
            put(&mut cu_ok580, 4, 0b10);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(id_case),
                    Some(pmu_case),
                    &mut cu_ok580
                ),
                status::OK
            );
            assert_eq!(get(&cu_ok580, 0x08 + 48), 0x0202);
            assert_eq!(get(&cu_ok580, 0x08 + 48 + 0x08), EXP_ORD_RPM_MIN);
            assert_eq!(get(&cu_ok580, 0x08 + 48 + 0x10), EXP_ORD_RPM_CURR);
            assert_eq!(get(&cu_ok580, 0x08 + 48 + 0x14), EXP_ORD_RPM_TARGET);
            let mut cu_ok620 = [0u8; 844];
            put(&mut cu_ok620, 4, 0b10);
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(id_case),
                    Some(pmu_case),
                    &mut cu_ok620
                ),
                status::OK
            );
            crate::rmapi::r620_translate::decode_single_reply(
                crate::rmapi::r620_translate::CMD_FAN_COOLER_GET_STATUS,
                &cu_ok580,
                &mut translated,
            )
            .unwrap();
            assert_eq!(translated, cu_ok620);
        }

        // Sentinel-filled buffer preservation on remaining error paths (undersized, intermediate,
        // and oversized ABI sizes returning INVALID_ARGUMENT per stock `_nv015942rm` `0x97ee2..0x97ee5`,
        // headless, invalid slot, invalid/legacy-zero mask, missing PWM, missing type-2 PMU).
        for len in [527usize, 600, 1433] {
            let mut buf = [0xa5u8; 1433];
            let snap = buf;
            assert_eq!(
                fan_cooler_get_info_with_pmu(Some(0x4ccd), Some(id0), None, &mut buf[..len]),
                status::INVALID_ARGUMENT
            );
            assert_eq!(buf, snap);
            assert_eq!(
                fan_cooler_get_info_with_pmu(None, None, None, &mut buf[..len]),
                status::INVALID_ARGUMENT
            );
            assert_eq!(buf, snap);
        }
        for (len, req_mask) in [(775usize, 1u32), (777, 0), (777, 1), (845, 0), (845, 1)] {
            let mut buf = [0xa5u8; 845];
            put(&mut buf, 4, req_mask);
            let snap = buf;
            assert_eq!(
                fan_cooler_get_status_with_pmu(
                    Some(0x4ccd),
                    Some(id0),
                    Some(pmu_st),
                    &mut buf[..len]
                ),
                status::INVALID_ARGUMENT
            );
            assert_eq!(buf, snap);
            assert_eq!(
                fan_cooler_get_status_with_pmu(Some(0x8000), None, None, &mut buf[..len]),
                status::INVALID_ARGUMENT
            );
            assert_eq!(buf, snap);
            assert_eq!(
                fan_cooler_get_status_with_pmu(None, None, None, &mut buf[..len]),
                status::INVALID_ARGUMENT
            );
            assert_eq!(buf, snap);
        }
        let mut s_headless = [0xa5u8; 776];
        put(&mut s_headless, 4, 1);
        let snap = s_headless;
        assert_eq!(
            fan_cooler_get_status_with_pmu(None, None, None, &mut s_headless),
            status::NOT_SUPPORTED
        );
        assert_eq!(s_headless, snap);
        assert_eq!(
            fan_cooler_get_status_with_pmu(None, Some(id0), None, &mut s_headless),
            status::NOT_SUPPORTED
        );
        assert_eq!(s_headless, snap);
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(id0), None, &mut s_headless),
            status::NOT_SUPPORTED
        );
        assert_eq!(s_headless, snap);
        let bad_slot_id = crate::gpu::fan_cooler::LiveFanCoolerIdentity {
            cooler_slot: 16,
            ..id0
        };
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x4ccd), Some(bad_slot_id), None, &mut s_headless),
            status::INVALID_ARGUMENT
        );
        assert_eq!(s_headless, snap);
        put(&mut s_headless, 4, 0);
        let snap = s_headless;
        assert_eq!(
            fan_cooler_get_status_with_pmu(Some(0x8000), None, None, &mut s_headless),
            status::INVALID_ARGUMENT
        );
        assert_eq!(s_headless, snap);
    }

    #[test]
    fn read_prom_vbios_pwr_limits_parses_gm200_980ti_policy30() {
        let mut prom = prom_with_tokens(8, &[(0x50, 2, 0x30, 0x300)]);
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        prom[0x400 + 0x43] = 0;
        prom[0x500 + 0x43] = 0;
        // BIT 'P' +0x2c -> Power Policy Table 3.0 at 0x380.
        prom[0x300 + 0x2c..0x300 + 0x30].copy_from_slice(&0x0380u32.to_le_bytes());
        // Header from physical MSI GeForce GTX 980 Ti (GM200, 1462:3232, VBIOS 84.00.36.00.07):
        // ver=0x30, hdr_sz=31, ent_sz=46, ent_cnt=15, tgpPolicyIdx=5.
        prom[0x380] = 0x30;
        prom[0x381] = 31;
        prom[0x382] = 46;
        prom[0x383] = 15;
        prom[0x38a] = 5;
        let e5 = 0x380 + 31 + 5 * 46;
        prom[e5] = 0x21;
        prom[e5 + 1] = 0x03;
        prom[e5 + 2..e5 + 6].copy_from_slice(&150_000u32.to_le_bytes());
        prom[e5 + 6..e5 + 10].copy_from_slice(&275_000u32.to_le_bytes());
        prom[e5 + 10..e5 + 14].copy_from_slice(&300_000u32.to_le_bytes());

        assert_eq!(
            read_prom_vbios_pwr_limits(prom_reader(&prom)),
            Some(PwrLimits {
                min_mw: 150_000,
                default_mw: 275_000,
                max_mw: 300_000,
            })
        );

        // No TGP policy, and the next index (+0x0d) names the empty entry 0.
        prom[0x38a] = 0xff;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&prom)), None);

        // 0x4x has a separate stock parser that is not handled here.
        prom[0x38a] = 5;
        prom[0x380] = 0x40;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&prom)), None);
    }

    #[test]
    fn read_prom_vbios_ina3221_parses_gm200_dcb_and_pwr_sensors() {
        // Exact MSI GeForce GTX 980 Ti GAMING 6G (GM200, VBIOS 84.00.36.00.07) layout:
        // DCB 4.1 -> I2C ports (4.1, port[0] = 0x1000_03e0 -> PMGR port 0),
        // DCB+0x12 I2C devices (4.0, dev[0] = 4e 80 00 00 -> INA3221 @ 7-bit 0x40, port 0),
        // BIT 'P' +0x28 Power Sensors (2.0, entry[0] = type 1, dev 0, shunts [5, 5, 5] mOhm).
        let mut prom = [0u8; 0x600];
        // DCB pointer at 0x36 -> 0x200
        prom[0x36..0x38].copy_from_slice(&0x0200u16.to_le_bytes());
        prom[0x200] = 0x41;
        prom[0x201] = 27;
        prom[0x204..0x206].copy_from_slice(&0x0240u16.to_le_bytes()); // DCB+0x04 I2C ports
        prom[0x206..0x20a].copy_from_slice(&0x4edc_bdcbu32.to_le_bytes()); // "DCBN"
        prom[0x212..0x214].copy_from_slice(&0x0280u16.to_le_bytes()); // DCB+0x12 I2C devices

        // DCB I2C port table at 0x240: ver=0x41, hsz=6, cnt=3, esz=4, primary=2, secondary=0x0f
        prom[0x240..0x246].copy_from_slice(&[0x41, 0x06, 0x03, 0x04, 0x02, 0x0f]);
        prom[0x246..0x24a].copy_from_slice(&0x1000_03e0u32.to_le_bytes());
        prom[0x24a..0x24e].copy_from_slice(&0x8000_03e1u32.to_le_bytes());
        prom[0x24e..0x252].copy_from_slice(&0x8000_03e2u32.to_le_bytes());

        // DCB I2C devices table at 0x280: ver=0x40, hsz=5, cnt=2, esz=4
        prom[0x280..0x285].copy_from_slice(&[0x40, 0x05, 0x02, 0x04, 0x01]);
        prom[0x285..0x289].copy_from_slice(&[0x4e, 0x80, 0x00, 0x00]);
        prom[0x289..0x28d].copy_from_slice(&[0xff, 0x00, 0x00, 0x00]);

        // BIT 'P' data at 0x300 (0x30 bytes), slot +0x28 -> 0x400
        prom[0x328..0x32c].copy_from_slice(&0x0400u32.to_le_bytes());
        // Power Sensors Table v2.0 at 0x400: ver=0x20, hsz=8, esz=21, ecnt=1
        prom[0x400..0x408].copy_from_slice(&[0x20, 0x08, 0x15, 0x01, 0xff, 0x8b, 0x00, 0x00]);
        prom[0x408..0x41d].copy_from_slice(&[
            0x01, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x05, 0x00, 0x05, 0x00, 0x07, 0x78, 0x00,
            0x00, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);

        // BIT header at 0x1b0 with 1 token ('P' v2) and zero-sum checksum.
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x30, 0x00, 0x00, 0x03]);

        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 2,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );

        // Pascal Tesla P40 (GP102, 10de:1b38) Power Sensors v2.0 entry: `entry[2] = 0x01`
        // (`bUseFx8_8 = true`) with UFXP8.8 shunts `[0x0500, 0x0500, 0x0500]` (5.0 mOhm).
        prom[0x408..0x41d].copy_from_slice(&[
            0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x05, 0x00, 0x05, 0x07, 0x74, 0x00,
            0x30, 0xcb, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);
        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 2,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );

        // Bit 20 (`entry[2] & 0x10`) selects secondary port (`DCB_I2C_HDR[5]`).
        prom[0x245] = 0x01;
        prom[0x287] = 0x10;
        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 1,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );
        prom[0x245] = 0x0f;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x287] = 0x00;

        // Non-INA3221 I2C device type (e.g. 0x45) -> None.
        prom[0x285] = 0x45;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x285] = 0x4e;

        // Invalid 7-bit INA3221 address (outside 0x40..=0x43) -> None.
        prom[0x286] = 0x90;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x286] = 0x80;

        // Corrupt DCB signature -> None.
        prom[0x206] = 0x00;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
    }

    #[test]
    fn pmgr_pwr_monitor_status_with_mw_preserves_low_and_high_power() {
        let mut buf = [0u8; 16916];
        assert_eq!(
            pmgr_pwr_monitor_status_with_mw(0, &mut buf),
            status::NOT_SUPPORTED
        );
        for &mw in &[620u32, 19_270, 350_000] {
            buf.fill(0);
            assert_eq!(pmgr_pwr_monitor_status_with_mw(mw, &mut buf), status::OK);
            for &off in &[0x008usize, 0x010, 0x024] {
                assert_eq!(
                    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
                    mw
                );
            }
        }
    }

    #[test]
    fn perf_pstate_and_vpstate_with_clocks_scale_to_vbios_and_keep_gv100_baseline() {
        extern crate std;
        let word =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let half = |buf: &[u8], off: usize| u16::from_le_bytes([buf[off], buf[off + 1]]);

        // 1. None preserves the four GV100 baseline tables byte-for-byte.
        let mut p_info_base = std::vec![0u8; 14988];
        let mut p_info_none = std::vec![0u8; 14988];
        assert_eq!(perf_pstates_info(&mut p_info_base), status::OK);
        assert_eq!(
            perf_pstates_info_with_clocks(None, &mut p_info_none),
            status::OK
        );
        assert_eq!(p_info_base, p_info_none);

        let mut p_stat_base = std::vec![0u8; 19724];
        let mut p_stat_none = std::vec![0u8; 19724];
        assert_eq!(perf_pstates_status(&mut p_stat_base), status::OK);
        assert_eq!(
            perf_pstates_status_with_clocks(None, &mut p_stat_none),
            status::OK
        );
        assert_eq!(p_stat_base, p_stat_none);

        let mut vp_info_base = std::vec![0u8; 67396];
        let mut vp_info_none = std::vec![0u8; 67396];
        assert_eq!(perf_vpstates_info(&mut vp_info_base), status::OK);
        assert_eq!(
            perf_vpstates_info_with_clocks(None, &mut vp_info_none),
            status::OK
        );
        assert_eq!(vp_info_base, vp_info_none);

        let mut vp_ctrl_base = std::vec![0u8; 34720];
        let mut vp_ctrl_none = std::vec![0u8; 34720];
        assert_eq!(perf_vpstates_control(&mut vp_ctrl_base), status::OK);
        assert_eq!(
            perf_vpstates_control_with_clocks(None, &mut vp_ctrl_none),
            status::OK
        );
        assert_eq!(vp_ctrl_base, vp_ctrl_none);

        // 2. GV100-SXM2-32GB VBIOS ratings match the GV100 baseline byte-for-byte.
        let gv100 = Some(VbiosP0Clocks {
            base_gpc_khz: 1_290_000,
            boost_gpc_khz: 1_530_000,
            cuda_max_gpc_khz: 1_530_000,
            p0_gpc_max_khz: 1_530_000,
            p0_mclk_khz: 877_000,
        });
        let mut gv_info = std::vec![0u8; 14988];
        let mut gv_stat = std::vec![0u8; 19724];
        let mut gv_vp_info = std::vec![0u8; 67396];
        let mut gv_vp_ctrl = std::vec![0u8; 34720];
        assert_eq!(
            perf_pstates_info_with_clocks(gv100, &mut gv_info),
            status::OK
        );
        assert_eq!(
            perf_pstates_status_with_clocks(gv100, &mut gv_stat),
            status::OK
        );
        assert_eq!(
            perf_vpstates_info_with_clocks(gv100, &mut gv_vp_info),
            status::OK
        );
        assert_eq!(
            perf_vpstates_control_with_clocks(gv100, &mut gv_vp_ctrl),
            status::OK
        );
        assert_eq!(gv_info, p_info_base);
        assert_eq!(gv_stat, p_stat_base);
        assert_eq!(gv_vp_info, vp_info_base);
        assert_eq!(gv_vp_ctrl, vp_ctrl_base);

        // 3. Tesla P4 VBIOS ratings (885.5 / 1113.5 MHz base/boost, 1531 MHz P0 max, 3003 MHz MCLK).
        let p4 = Some(VbiosP0Clocks {
            base_gpc_khz: 885_500,
            boost_gpc_khz: 1_113_500,
            cuda_max_gpc_khz: 1_113_500,
            p0_gpc_max_khz: 1_531_000,
            p0_mclk_khz: 3_003_000,
        });
        assert_eq!(perf_pstates_info_with_clocks(p4, &mut gv_info), status::OK);
        assert_eq!(
            perf_pstates_status_with_clocks(p4, &mut gv_stat),
            status::OK
        );
        for (buf, gpc_base) in [(&gv_info, 0x5a0usize), (&gv_stat, 0x750usize)] {
            assert_eq!(word(buf, gpc_base), 135_000);
            assert_eq!(word(buf, gpc_base + 4), 135_000);
            assert_eq!(word(buf, gpc_base + 8), 1_531_000);
            assert_eq!(word(buf, gpc_base + 12), 1_531_000);
            assert_eq!(word(buf, gpc_base + 16), 555_000);
            assert_eq!(word(buf, gpc_base + 20), 555_000);
            for i in 0..6 {
                assert_eq!(word(buf, gpc_base + 0x38 + i * 4), 3_003_000);
            }
        }
        assert_eq!(
            perf_vpstates_info_with_clocks(p4, &mut gv_vp_info),
            status::OK
        );
        for k in 0..4 {
            assert_eq!(half(&gv_vp_info, 0x4c + 6 + k * 2), 885);
            assert_eq!(half(&gv_vp_info, 0x4c + 6 + 16 + k * 2), 3003);
            assert_eq!(half(&gv_vp_info, 0x154 + 6 + k * 2), 1113);
            assert_eq!(half(&gv_vp_info, 0x25c + 6 + k * 2), 885);
            assert_eq!(half(&gv_vp_info, 0x364 + 6 + k * 2), 1531);
        }
        assert_eq!(
            perf_vpstates_control_with_clocks(p4, &mut gv_vp_ctrl),
            status::OK
        );
        for k in 0..2 {
            assert_eq!(half(&gv_vp_ctrl, 0x28 + 6 + k * 2), 885);
            assert_eq!(half(&gv_vp_ctrl, 0x28 + 6 + 8 + k * 2), 3003);
            assert_eq!(half(&gv_vp_ctrl, 0xb0 + 6 + k * 2), 1113);
            assert_eq!(half(&gv_vp_ctrl, 0x138 + 6 + k * 2), 885);
            assert_eq!(half(&gv_vp_ctrl, 0x1c0 + 6 + k * 2), 1531);
        }

        // 4. Maxwell partial VBIOS ratings (no P0 table / base=0 / cuda_max=0 / p0_gpc_max=0).
        let maxwell = Some(VbiosP0Clocks {
            base_gpc_khz: 0,
            boost_gpc_khz: 1_178_000,
            cuda_max_gpc_khz: 0,
            p0_gpc_max_khz: 0,
            p0_mclk_khz: 3_505_000,
        });
        assert_eq!(
            perf_pstates_info_with_clocks(maxwell, &mut gv_info),
            status::OK
        );
        assert_eq!(word(&gv_info, 0x5a0), 135_000);
        assert_eq!(word(&gv_info, 0x5a8), 1_178_000);
        assert_eq!(word(&gv_info, 0x5b0), 555_000);
        assert_eq!(word(&gv_info, 0x5d8), 3_505_000);
        assert_eq!(
            perf_vpstates_info_with_clocks(maxwell, &mut gv_vp_info),
            status::OK
        );
        assert_eq!(half(&gv_vp_info, 0x4c + 6), 1178);
        assert_eq!(half(&gv_vp_info, 0x4c + 6 + 16), 3505);
        assert_eq!(half(&gv_vp_info, 0x154 + 6), 1178);
        assert_eq!(half(&gv_vp_info, 0x364 + 6), 1178);
    }

    #[test]
    fn vbios_thermal_device_table_decodes_p4_and_multi_device_and_rejects_bad() {
        // Construct a synthetic expansion-ROM image resembling Tesla P4:
        // image 0 = 0x2000, image 1 = 0x1000 (`expansion_delta = 0x1000`), BIT 'P' v2 with
        // +0x14 pointing into image 1 (`raw = 0x2200 -> adj = 0x3200`).
        let mut prom = [0u8; 0x4000];
        prom[0..2].copy_from_slice(&[0x55, 0xaa]);
        prom[0x18..0x1a].copy_from_slice(&0x1cu16.to_le_bytes());
        prom[0x1c..0x20].copy_from_slice(b"PCIR");
        prom[0x1c + 0x10..0x1c + 0x12].copy_from_slice(&0x10u16.to_le_bytes()); // 0x2000
        prom[0x1c + 0x15] = 0x00;

        prom[0x2000..0x2002].copy_from_slice(&[0x55, 0xaa]);
        prom[0x2000 + 0x18..0x2000 + 0x1a].copy_from_slice(&0x1cu16.to_le_bytes());
        prom[0x201c..0x2020].copy_from_slice(b"PCIR");
        prom[0x201c + 0x10..0x201c + 0x12].copy_from_slice(&0x08u16.to_le_bytes()); // 0x1000
        prom[0x201c + 0x14] = 0x03;
        prom[0x201c + 0x15] = 0x80;

        bit_header_at(&mut prom, 0x100, 12, 6, 1, true);
        // Token 'P' (0x50), v2, size 0x20, dptr 0x200
        prom[0x10c] = 0x50;
        prom[0x10d] = 2;
        prom[0x10e..0x110].copy_from_slice(&0x20u16.to_le_bytes());
        prom[0x110..0x112].copy_from_slice(&0x200u16.to_le_bytes());
        prom[0x214..0x218].copy_from_slice(&0x2200u32.to_le_bytes());
        // Tesla P4 Thermal Device Table at 0x3200: 10 04 03 04 | 01 00 00 | 00 00 00 ...
        prom[0x3200..0x3208].copy_from_slice(&[0x10, 0x04, 0x03, 0x04, 0x01, 0x00, 0x00, 0x00]);

        let mut dev = VbiosThermalDevice::EMPTY;
        assert!(read_prom_vbios_thermal_device_into(
            prom_reader(&prom),
            &mut dev
        ));
        assert_eq!(dev.device_mask, 0x1);
        assert_eq!(
            dev.entries[0],
            VbiosThermalDeviceEntry {
                dev_type: 1,
                param0: 1
            }
        );

        let mut out = [0xffu8; 1812];
        assert_eq!(
            thermal_device_info_with_vbios(Some(&dev), &mut out),
            status::OK
        );
        assert_eq!(get(&out, 0x000), 1);
        assert_eq!(get(&out, 0x004), 1);
        assert_eq!(get(&out, 0x014), 1);
        assert_eq!(get(&out, 0x018), 0x100);
        assert!(out[0x01c..].iter().all(|&b| b == 0));

        // Multi-device v1.0 table with entry_size=4: GPU_SCI(flag=1), skipped(0), I2C(0x41 -> 0x09, idx=2),
        // GPU_GPC_COMBINED(0x03), GPU_GPC_SCI(0x70 -> 0x10, idx=3), HBM2(0x71 -> 0x11).
        prom[0x3200..0x3204].copy_from_slice(&[0x10, 0x04, 0x04, 0x06]);
        prom[0x3204..0x3208].copy_from_slice(&[0x01, 0x01, 0x00, 0x00]);
        prom[0x3208..0x320c].copy_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        prom[0x320c..0x3210].copy_from_slice(&[0x41, 0x02, 0x00, 0x00]);
        prom[0x3210..0x3214].copy_from_slice(&[0x03, 0x99, 0x00, 0x00]);
        prom[0x3214..0x3218].copy_from_slice(&[0x70, 0x03, 0x00, 0x00]);
        prom[0x3218..0x321c].copy_from_slice(&[0x71, 0x88, 0x00, 0x00]);
        assert!(read_prom_vbios_thermal_device_into(
            prom_reader(&prom),
            &mut dev
        ));
        assert_eq!(dev.device_mask, 0b11_1101);
        assert_eq!(
            thermal_device_info_with_vbios(Some(&dev), &mut out),
            status::OK
        );
        assert_eq!(get(&out, 0x004), 0x3d);
        assert_eq!((get(&out, 0x014), get(&out, 0x018)), (0x01, 0x100));
        assert_eq!((get(&out, 0x04c), get(&out, 0x050)), (0x00, 0x000));
        assert_eq!((get(&out, 0x084), get(&out, 0x088)), (0x09, 0x200));
        assert_eq!((get(&out, 0x0bc), get(&out, 0x0c0)), (0x03, 0x000));
        assert_eq!((get(&out, 0x0f4), get(&out, 0x0f8)), (0x10, 0x300));
        assert_eq!((get(&out, 0x12c), get(&out, 0x130)), (0x11, 0x000));

        // Slot 0x14 == 0 => valid empty table (device_mask = 0).
        prom[0x214..0x218].copy_from_slice(&0u32.to_le_bytes());
        assert!(read_prom_vbios_thermal_device_into(
            prom_reader(&prom),
            &mut dev
        ));
        assert_eq!(dev.device_mask, 0);

        // Unsupported v2.0 version (0x20), unsupported RM class (0x20 -> 0x06), or missing token => false.
        prom[0x214..0x218].copy_from_slice(&0x2200u32.to_le_bytes());
        prom[0x3200] = 0x20;
        assert!(!read_prom_vbios_thermal_device_into(
            prom_reader(&prom),
            &mut dev
        ));
        prom[0x3200..0x3208].copy_from_slice(&[0x10, 0x04, 0x03, 0x01, 0x20, 0x00, 0x00, 0x00]);
        assert!(!read_prom_vbios_thermal_device_into(
            prom_reader(&prom),
            &mut dev
        ));
        assert!(!read_prom_vbios_thermal_device_into(|_| 0, &mut dev));

        // None fallback keeps GV100 table intact.
        assert_eq!(thermal_device_info_with_vbios(None, &mut out), status::OK);
        assert_eq!(get(&out, 0x004), 0xfa7f);
    }

    fn assert_pwr_arb_cases(facts: &mut crate::rmapi::gpu::GpuFacts, cases: &[(u32, bool, u32)]) {
        let mut req = [0u8; 12];
        for &(mw, ok, expected_slot) in cases {
            put(&mut req, 4, mw);
            let st = pmgr_pwr_policy_limit_arb_input_set_for_limits(
                facts.pwr_limits(),
                &mut facts.power_limit_mw,
                &mut req,
            );
            assert_eq!(
                st,
                if ok {
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            );
            assert_eq!(facts.power_limit_mw, expected_slot);
        }
    }

    #[test]
    fn gp102_1080_ti_pwr_limits_fallback_and_vbios_precedence() {
        use crate::rmapi::gpu::GpuFacts;

        const GP102_ARCH: [u32; 3] = [0x130, 0x2, 0x1];
        const GP102_1080TI_PCI: u32 = 0x1b06_10de;
        const GP102_P40_PCI: u32 = 0x1b38_10de;
        const DISTINCT_VBIOS_LIMITS: PwrLimits = PwrLimits {
            min_mw: 130_000,
            default_mw: 260_000,
            max_mw: 320_000,
        };

        let fallback = pwr_limits_for_board(GP102_ARCH, GP102_1080TI_PCI);
        assert_eq!(fallback, GP102_GTX_1080_TI_PWR_LIMITS);
        assert_eq!(
            (fallback.min_mw, fallback.default_mw, fallback.max_mw),
            (125_000, 250_000, 300_000)
        );
        // Other GP102 boards (e.g. Tesla P40) keep the generic fallback until observed.
        assert_eq!(
            pwr_limits_for_board(GP102_ARCH, GP102_P40_PCI),
            pwr_limits_for_arch(GP102_ARCH)
        );

        // Before VBIOS limits are loaded, GpuFacts uses the 125..=300 W GTX 1080 Ti fallback
        // (default 250 W) and arbitration preserves the current cap on rejected requests.
        let mut facts = GpuFacts::new(0x1320_00a1, GP102_1080TI_PCI, 0, 0xa1);
        assert_eq!(facts.pwr_limits(), GP102_GTX_1080_TI_PWR_LIMITS);
        assert_eq!(facts.power_limit_mw, 250_000);
        assert_pwr_arb_cases(
            &mut facts,
            &[
                (300_000, true, 300_000),
                (301_000, false, 300_000),
                (124_000, false, 300_000),
                (125_000, true, 125_000),
            ],
        );

        // Synthetic expansion-ROM-shifted Power Policy v3.0 parser fixture (unit test only,
        // not captured VBIOS evidence) encoding a distinct SKU envelope (130 W / 260 W / 320 W)
        // at tgpPolicyIdx = 2 so we verify both PROM parsing and VBIOS-over-fallback precedence.
        let mut rom = [0u8; 0x3000];
        rom[0..2].copy_from_slice(&[0x55, 0xaa]);
        rom[0x18..0x1a].copy_from_slice(&0x100u16.to_le_bytes());
        rom[0x100..0x104].copy_from_slice(b"PCIR");
        rom[0x110..0x112].copy_from_slice(&8u16.to_le_bytes()); // image0_end = 0x1000
        rom[0x1000..0x1002].copy_from_slice(&[0x55, 0xaa]);
        rom[0x1018..0x101a].copy_from_slice(&0x20u16.to_le_bytes());
        rom[0x1020..0x1024].copy_from_slice(b"PCIR");
        rom[0x1030..0x1032].copy_from_slice(&4u16.to_le_bytes()); // delta = 0x0800
        rom[0x1034] = 0x03; // EFI
        rom[0x1035] = 0x80; // last image

        let bit = 0x200usize;
        rom[bit..bit + 6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        rom[bit + 8] = 12;
        rom[bit + 9] = 6;
        rom[bit + 10] = 1;
        let sum = rom[bit..bit + 11]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        rom[bit + 11] = sum.wrapping_neg();
        rom[bit + 12..bit + 18].copy_from_slice(&[b'P', 0x02, 0x40, 0x00, 0x00, 0x03]);
        rom[0x32c..0x330].copy_from_slice(&0x1200u32.to_le_bytes()); // +0x0800 -> 0x1a00

        let tbl = 0x1a00usize;
        rom[tbl] = 0x30;
        rom[tbl + 1] = 38;
        rom[tbl + 2] = 46;
        rom[tbl + 3] = 3;
        rom[tbl + 0x0a] = 2; // tgpPolicyIdx = 2
        let e2 = tbl + 38 + 2 * 46;
        rom[e2] = 0x21; // TOTAL_GPU
        rom[e2 + 2..e2 + 6].copy_from_slice(&DISTINCT_VBIOS_LIMITS.min_mw.to_le_bytes());
        rom[e2 + 6..e2 + 10].copy_from_slice(&DISTINCT_VBIOS_LIMITS.default_mw.to_le_bytes());
        rom[e2 + 10..e2 + 14].copy_from_slice(&DISTINCT_VBIOS_LIMITS.max_mw.to_le_bytes());

        let parsed = read_prom_vbios_pwr_limits(prom_reader(&rom))
            .expect("synthetic Power Policy v3.0 fixture should decode");
        assert_eq!(parsed, DISTINCT_VBIOS_LIMITS);

        // Loading VBIOS limits overrides the GP102 fallback through GpuFacts::pwr_limits()
        // and arbitration follows the distinct 130..=320 W envelope rather than 125..=300 W.
        facts.set_vbios_pwr_limits(parsed);
        assert_eq!(facts.pwr_limits(), DISTINCT_VBIOS_LIMITS);
        assert_eq!(facts.power_limit_mw, 260_000);
        assert_pwr_arb_cases(
            &mut facts,
            &[
                (130_000, true, 130_000),
                (125_000, false, 130_000),
                (321_000, false, 130_000),
                (320_000, true, 320_000),
            ],
        );

        // Clearing VBIOS limits while the cap is 320 W (above the 300 W fallback max)
        // restores the 125..=300 W fallback envelope and resets the active cap to 250 W.
        facts.clear_vbios_pwr_limits();
        assert_eq!(facts.pwr_limits(), GP102_GTX_1080_TI_PWR_LIMITS);
        assert_eq!(facts.power_limit_mw, 250_000);
    }

    /// The second request NVML sends for `nvmlDeviceGetThermalSettings`: four instructions, the first still marked
    /// as executed by the call before.
    #[test]
    fn thermal_execute_v2_request_loses_stale_executed_marks() {
        let mut request = [0u8; 1432];
        put(&mut request, 0, 1);
        put(&mut request, 8, 0x2c);
        put(&mut request, 16, 1);
        put(&mut request, 20, 4);
        for (i, opcode) in [0x540, 0x1500, 0x510, 0x520].into_iter().enumerate() {
            put(&mut request, 24 + 44 * i + 8, opcode);
        }
        let clean = request;
        put(&mut request, 24 + 4, 1);
        // Past the listed instructions nothing is touched.
        put(&mut request, 24 + 44 * 4 + 4, 1);
        thermal_system_execute_v2_clear_executed(&mut request);
        assert_eq!(get(&request, 24 + 44 * 4 + 4), 1);
        put(&mut request, 24 + 44 * 4 + 4, 0);
        assert_eq!(request, clean);
        // An impossible count and a short buffer stay in bounds.
        put(&mut request, 20, u32::MAX);
        thermal_system_execute_v2_clear_executed(&mut request);
        thermal_system_execute_v2_clear_executed(&mut [0xff; 24]);
    }

    fn build_prom_with_thermal_policy(
        slot50_val: u32,
        table_off: usize,
        table: &[u8],
    ) -> [u8; 0x1000] {
        let mut rom = [0u8; 0x1000];
        let bit_off = 0x100usize;
        let perf_off = 0x200usize;
        bit_header_at(&mut rom, bit_off, 12, 6, 1, true);
        let tok_off = bit_off + 12;
        rom[tok_off] = 0x50; // BIT 'P'
        rom[tok_off + 1] = 2; // v2
        rom[tok_off + 2..tok_off + 4].copy_from_slice(&0x58u16.to_le_bytes());
        rom[tok_off + 4..tok_off + 6].copy_from_slice(&(perf_off as u16).to_le_bytes());
        rom[perf_off + 0x50..perf_off + 0x54].copy_from_slice(&slot50_val.to_le_bytes());
        rom[table_off..table_off + table.len()].copy_from_slice(table);
        rom
    }

    #[test]
    fn vbios_thermal_policy_tesla_p4_matches_stock_and_clears_gpu_max_operating() {
        // Exact Tesla P4 VBIOS Thermal Policy Table v1.0 bytes (BIT 'P' + 0x50 -> 0x3083f in image 0):
        // header 10 06 1c 04 ff ff + Entry 0 DTC_PWR (89.0 C = 0x0b20 << 3 = 0x5900), Entries 1..3 cls=0.
        #[rustfmt::skip]
        const P4_TABLE: [u8; 6 + 28 * 4] = [
            0x10, 0x06, 0x1c, 0x04, 0xff, 0xff,
            0x01, 0x00, 0x20, 0x0b, 0x20, 0x0b, 0x20, 0x0b, 0xc8, 0x00, 0x13, 0x40, 0xff, 0xff,
            0xff, 0x7f, 0x20, 0x00, 0x00, 0x00, 0xe0, 0xff, 0xa0, 0xff, 0x88, 0x13, 0x01, 0x00,
            0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let rom = build_prom_with_thermal_policy(0x300, 0x300, &P4_TABLE);
        let mut tp = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&rom),
            &mut tp
        ));
        assert_eq!(tp.policy_mask, 1);
        assert_eq!(tp.therm_channel_mask, 1);
        assert_eq!(tp.indices, [0xff; 4]);

        let mut info = [0u8; 1784];
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&tp), true, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x00), 0xff);
        assert_eq!(get(&info, 0x04), 0x1);
        assert_eq!(get(&info, 0x08), 0x1);
        assert_eq!(get(&info, 0x10), 0xffff_ffff);
        assert_eq!(get(&info, 0x14), 0x1);
        assert_eq!(get(&info, 0x38), 0x4);
        assert_eq!(get(&info, 0x40), 0x5900);
        assert_eq!(get(&info, 0x44), 0x5900);
        assert_eq!(get(&info, 0x48), 0x5900);
        assert_eq!(get(&info, 0x50), 0xff);
        assert_eq!(get(&info, 0x54), 0x1);
        assert_eq!(get(&info, 0x60), 0xff);
        assert_eq!(get(&info, 0x64), 0x1);
        assert_eq!(get(&info, 0x70), 0xff);
        assert_eq!(get(&info, 0x74), 0x1);
        assert_eq!(get(&info, 0x80), 0x1);
        assert_eq!(get(&info, 0x88), 0x1388);
        assert_eq!(get(&info, 0x8c), 0x1);
        assert_eq!(get(&info, 0xa4), 0);

        // Without a TGP power policy table, `bPowerPolicy` (`+0x8c`) is 0 while flags/threshold remain.
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&tp), false, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x80), 0x1);
        assert_eq!(get(&info, 0x88), 0x1388);
        assert_eq!(get(&info, 0x8c), 0x0);

        // P40-style VBIOS row where `(d4 >> 16) & 0xff == 0xff`: `+0x80 = 0x101`, `+0x8c = 0x1` (not 0xff).
        let mut p40_table = P4_TABLE;
        p40_table[6 + 24 + 2] = 0xff;
        let p40_rom = build_prom_with_thermal_policy(0x300, 0x300, &p40_table);
        let mut p40_tp = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&p40_rom),
            &mut p40_tp
        ));
        assert_eq!(p40_tp.entries[0].pwr_flags, 0b11);
        assert_eq!(p40_tp.entries[0].pwr_policy_type, 0);
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&p40_tp), true, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x80), 0x101);
        assert_eq!(get(&info, 0x88), 0x1388);
        assert_eq!(get(&info, 0x8c), 0x1);

        // Pre-Volta bit 31 in `d0` sets `pwr_policy_type` (`+0x8d`) to 1.
        let mut bit31_table = P4_TABLE;
        bit31_table[6 + 8 + 3] |= 0x80;
        let bit31_rom = build_prom_with_thermal_policy(0x300, 0x300, &bit31_table);
        let mut bit31_tp = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&bit31_rom),
            &mut bit31_tp
        ));
        assert_eq!(bit31_tp.entries[0].pwr_policy_type, 1);
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&bit31_tp), true, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x8c), 0x0101);
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&bit31_tp), false, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x8c), 0x0100);

        // Zero objMask control call matches stock 0x2080852c dump byte-for-byte.
        let mut ctrl = [0u8; 1440];
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&tp), &mut ctrl),
            status::OK
        );
        assert_eq!(get(&ctrl, 0x00), 0xff);
        assert_eq!(get(&ctrl, 0x04), 0);
        assert_eq!(get(&ctrl, 0x08), 0);
        for off in [0x0cusize, 0x10, 0x14, 0x18, 0x1c] {
            assert_eq!(get(&ctrl, off), 0xff00);
        }
        assert!(ctrl[0x20..].iter().all(|&b| b == 0));

        // Mask=0x1 populates entry 0 control block; unknown bit 0x2 rejects INVALID_ARGUMENT.
        ctrl[0x04..0x08].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&tp), &mut ctrl),
            status::OK
        );
        assert_eq!(get(&ctrl, 0x04), 1);
        assert_eq!(get(&ctrl, 0x20), 0x4);
        assert_eq!(get(&ctrl, 0x24), 0x5900);
        assert_eq!(get(&ctrl, 0x2c), 0xc8);
        assert_eq!(get(&ctrl, 0x5c), 0xffff_0103);
        assert_eq!(get(&ctrl, 0x64), 0x5a00);
        assert_eq!(get(&ctrl, 0x68), 0x5900);
        assert_eq!(get(&ctrl, 0x6c), 0x5800);
        assert_eq!(get(&ctrl, 0x70), 0x5600);

        ctrl[0x04..0x08].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&tp), &mut ctrl),
            status::INVALID_ARGUMENT
        );

        // BIT 'P' slot 0x50 == 0 resets a previously populated policy to EMPTY.
        let rom_empty = build_prom_with_thermal_policy(0, 0x300, &[]);
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&rom_empty),
            &mut tp
        ));
        assert_eq!(tp, VbiosThermalPolicy::EMPTY);

        // Per `_nv013046rm` (`0x2a140f..0x2a141a`, `0x2a16b2`), v1.0 rejects `cls` outside `0..=2`
        // (`0x40`) before reading trailing payload bytes and leaves `out` empty, whereas v2.0
        // (`_nv013047rm`) permits `cls == 3..=5` while rejecting `cls > 5` (`0x40`).
        let mut v1_cls3 = [0u8; 7 + 28 * 2];
        v1_cls3[..6].copy_from_slice(&P4_TABLE[..6]);
        v1_cls3[1] = 7;
        v1_cls3[3] = 2;
        v1_cls3[6] = 0xff;
        v1_cls3[7..7 + 28].copy_from_slice(&P4_TABLE[6..6 + 28]);
        v1_cls3[7 + 28] = 3;
        let rom_v1_cls3 = build_prom_with_thermal_policy(0x300, 0x300, &v1_cls3);
        let cls3_payload_off = PROM_BASE + 0x300u64 + 7 + 28 + 1;
        let mut tp_v1 = VbiosThermalPolicy::EMPTY;
        assert!(!read_prom_vbios_thermal_policy_into(
            |addr| {
                assert!(
                    addr < (cls3_payload_off & !3) || addr >= (PROM_BASE + 0x300 + 7 + 56),
                    "unexpected payload read at {addr:#x} for cls=3 in v1.0"
                );
                prom_reader(&rom_v1_cls3)(addr)
            },
            &mut tp_v1
        ));
        assert_eq!(tp_v1, VbiosThermalPolicy::EMPTY);

        let mut v2_cls3 = [0u8; 11 + 40 * 2];
        v2_cls3[0] = 0x20;
        v2_cls3[1] = 11;
        v2_cls3[2] = 40;
        v2_cls3[3] = 2;
        v2_cls3[7..11].copy_from_slice(&[0xff; 4]);
        v2_cls3[11] = 2;
        v2_cls3[11 + 40] = 3;
        let rom_v2_cls3 = build_prom_with_thermal_policy(0x300, 0x300, &v2_cls3);
        let v2_payload_off = PROM_BASE + 0x300u64 + 11 + 40 + 1;
        let mut tp_v2 = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            |addr| {
                assert!(
                    addr < (v2_payload_off & !3) || addr >= (PROM_BASE + 0x300 + 11 + 80),
                    "unexpected payload read at {addr:#x} for cls=3 in v2.0"
                );
                prom_reader(&rom_v2_cls3)(addr)
            },
            &mut tp_v2
        ));
        assert_eq!(tp_v2.policy_mask, 1);

        let mut v2_cls6 = v2_cls3;
        v2_cls6[11 + 40] = 6;
        let rom_v2_cls6 = build_prom_with_thermal_policy(0x300, 0x300, &v2_cls6);
        let mut tp_v2_cls6 = VbiosThermalPolicy::EMPTY;
        assert!(!read_prom_vbios_thermal_policy_into(
            |addr| {
                assert!(
                    addr < (v2_payload_off & !3) || addr >= (PROM_BASE + 0x300 + 11 + 80),
                    "unexpected payload read at {addr:#x} for cls=6 in v2.0"
                );
                prom_reader(&rom_v2_cls6)(addr)
            },
            &mut tp_v2_cls6
        ));
        assert_eq!(tp_v2_cls6, VbiosThermalPolicy::EMPTY);

        // Unsupported `cls == 1` subtypes in both v1.0 (`_nv013046rm`) and v2.0 (`_nv013047rm`)
        // must fail closed (`false`, EMPTY) without reading remaining payload fields.
        let mut v1_sub5 = [0u8; 8 + 28 * 2];
        v1_sub5[..6].copy_from_slice(&P4_TABLE[..6]);
        v1_sub5[1] = 8;
        v1_sub5[3] = 2;
        v1_sub5[6..8].copy_from_slice(&[0xff, 0xff]);
        v1_sub5[8..8 + 28].copy_from_slice(&P4_TABLE[6..6 + 28]);
        let v1_sub_row = 8 + 28;
        v1_sub5[v1_sub_row] = 1;
        v1_sub5[v1_sub_row + 8..v1_sub_row + 12].copy_from_slice(&(5u32 << 28).to_le_bytes());
        let rom_v1_sub5 = build_prom_with_thermal_policy(0x300, 0x300, &v1_sub5);
        let v1_row_base = PROM_BASE + 0x300u64 + v1_sub_row as u64;
        let mut tp_v1_sub = VbiosThermalPolicy::EMPTY;
        assert!(!read_prom_vbios_thermal_policy_into(
            |addr| {
                let in_skipped_limits = addr >= v1_row_base + 4 && addr < v1_row_base + 8;
                let in_skipped_tail = addr >= v1_row_base + 16 && addr < v1_row_base + 28;
                assert!(
                    !in_skipped_limits && !in_skipped_tail,
                    "unexpected payload read at {addr:#x} for unsupported v1.0 subtype"
                );
                prom_reader(&rom_v1_sub5)(addr)
            },
            &mut tp_v1_sub
        ));
        assert_eq!(tp_v1_sub, VbiosThermalPolicy::EMPTY);

        let mut v2_sub4 = [0u8; 12 + 40 * 2];
        v2_sub4[0] = 0x20;
        v2_sub4[1] = 12;
        v2_sub4[2] = 40;
        v2_sub4[3] = 2;
        v2_sub4[7..11].copy_from_slice(&[0xff; 4]);
        v2_sub4[12] = 2;
        let v2_sub_row = 12 + 40;
        v2_sub4[v2_sub_row] = 1;
        v2_sub4[v2_sub_row + 24..v2_sub_row + 28].copy_from_slice(&4u32.to_le_bytes());
        let rom_v2_sub4 = build_prom_with_thermal_policy(0x300, 0x300, &v2_sub4);
        let v2_row_base = PROM_BASE + 0x300u64 + v2_sub_row as u64;
        let mut tp_v2_sub = VbiosThermalPolicy::EMPTY;
        assert!(!read_prom_vbios_thermal_policy_into(
            |addr| {
                let in_skipped_body = addr >= v2_row_base + 4 && addr < v2_row_base + 24;
                let in_skipped_d6 = addr >= v2_row_base + 32 && addr < v2_row_base + 40;
                assert!(
                    !in_skipped_body && !in_skipped_d6,
                    "unexpected payload read at {addr:#x} for unsupported v2.0 subtype"
                );
                prom_reader(&rom_v2_sub4)(addr)
            },
            &mut tp_v2_sub
        ));
        assert_eq!(tp_v2_sub, VbiosThermalPolicy::EMPTY);

        // Cross-page v2.0 unsupported subtype at offset 0xfff must not fetch page 0x1000.
        let mut cross_v2 = [0u8; 0x1000];
        let mut cross_tbl = [0u8; 12 + 40 * 2];
        cross_tbl[0] = 0x20;
        cross_tbl[1] = 12;
        cross_tbl[2] = 40;
        cross_tbl[3] = 2;
        cross_tbl[7..11].copy_from_slice(&[0xff; 4]);
        cross_tbl[12] = 1;
        cross_tbl[12 + 24] = 1; // row 0: cls=1, subtype=1
        cross_tbl[12 + 2..12 + 4].copy_from_slice(&0x0a60u16.to_le_bytes());
        cross_tbl[12 + 40] = 1;
        cross_tbl[12 + 40 + 24] = 4; // row 1: cls=1, unsupported subtype=4 at 0xfff
        let bit_off = 0x100usize;
        let perf_off = 0x200usize;
        let cross_off = 0xfb3usize; // 0xfb3 + 12 + 40 + 24 == 0xfff
        bit_header_at(&mut cross_v2, bit_off, 12, 6, 1, true);
        let tok_off = bit_off + 12;
        cross_v2[tok_off..tok_off + 6].copy_from_slice(&[
            0x50,
            2,
            0x58,
            0x00,
            (perf_off & 0xff) as u8,
            (perf_off >> 8) as u8,
        ]);
        cross_v2[perf_off + 0x50..perf_off + 0x54]
            .copy_from_slice(&(cross_off as u32).to_le_bytes());
        let in_page0 = 0x1000 - cross_off;
        cross_v2[cross_off..0x1000].copy_from_slice(&cross_tbl[..in_page0]);
        let mut page_buf = [0u8; 4096];
        let mut acpi_cache = CachedPromPage::new(&mut page_buf);
        let mut tp_cross = VbiosThermalPolicy::EMPTY;
        assert!(!read_prom_vbios_thermal_policy_into(
            |addr| {
                acpi_cache.read32(addr, |pg, dst| {
                    if pg == 0 {
                        dst.copy_from_slice(&cross_v2);
                        true
                    } else {
                        false
                    }
                })
            },
            &mut tp_cross
        ));
        assert!(!acpi_cache.take_read_failure());
        assert_eq!(tp_cross, VbiosThermalPolicy::EMPTY);

        // GP107-style v1.0 table: policy 1 has `cls=2` (skipped by `_nv013046rm`), while
        // policy 2 has `w0 = 0x0a60` (83 C rated), `w1 = 0x0820` (65 C min), `w2 = 0x0c20` (97 C max)
        // and `d0` bit 31 set (`+0x164 = 0x101`).
        let mut gp107_table = [0u8; 7 + 28 * 3];
        gp107_table[..6].copy_from_slice(&P4_TABLE[..6]);
        gp107_table[1] = 7;
        gp107_table[3] = 3;
        gp107_table[6] = 0xff;
        gp107_table[7..7 + 28].copy_from_slice(&P4_TABLE[6..6 + 28]);
        gp107_table[7 + 28] = 2;
        gp107_table[7 + 28 + 1] = 1;
        let row2 = 7 + 28 * 2;
        gp107_table[row2..row2 + 28].copy_from_slice(&P4_TABLE[6..6 + 28]);
        gp107_table[row2 + 2..row2 + 4].copy_from_slice(&0x0a60u16.to_le_bytes());
        gp107_table[row2 + 4..row2 + 6].copy_from_slice(&0x0820u16.to_le_bytes());
        gp107_table[row2 + 6..row2 + 8].copy_from_slice(&0x0c20u16.to_le_bytes());
        gp107_table[row2 + 8 + 3] |= 0x80;
        let gp107_rom = build_prom_with_thermal_policy(0x300, 0x300, &gp107_table);
        let mut gp107_tp = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&gp107_rom),
            &mut gp107_tp
        ));
        assert_eq!(gp107_tp.policy_mask, 0x5);
        assert_eq!(gp107_tp.therm_channel_mask, 0x1);
        assert_eq!(gp107_tp.entries[1], VbiosThermalPolicyEntry::ZERO);
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&gp107_tp), true, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x04), 0x5);
        assert_eq!(get(&info, 0x14), 0x1);
        assert_eq!(get(&info, 0x8c), 0x1);
        assert_eq!(get(&info, 0xa4), 0x0);
        assert_eq!(get(&info, 0x118), 0x4100);
        assert_eq!(get(&info, 0x11c), 0x5300);
        assert_eq!(get(&info, 0x120), 0x6100);
        assert_eq!(get(&info, 0x164), 0x101);

        // Per `_nv059235rm` (`0xa7f62a..0xa7f71a`): primary mask at `+0x04` takes precedence over
        // legacy mask at `+0x08` whenever `+0x04 != 0`, and `+0x08` is only imported when
        // `+0x04 == 0`.
        let mut ctrl_prec = [0u8; 1440];
        ctrl_prec[0x08..0x0c].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&p40_tp), &mut ctrl_prec),
            status::OK
        );
        assert_eq!(get(&ctrl_prec, 0x04), 1);
        assert_eq!(get(&ctrl_prec, 0x08), 1);
        assert_eq!(get(&ctrl_prec, 0x20), 0x4);

        let mut ctrl_conflict = [0u8; 1440];
        ctrl_conflict[0x04..0x08].copy_from_slice(&1u32.to_le_bytes());
        ctrl_conflict[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&p40_tp), &mut ctrl_conflict),
            status::OK
        );
        assert_eq!(get(&ctrl_conflict, 0x04), 1);
        assert_eq!(get(&ctrl_conflict, 0x08), 1);
        assert_eq!(get(&ctrl_conflict, 0x20), 0x4);

        let mut ctrl_bad_primary = [0u8; 1440];
        ctrl_bad_primary[0x04..0x08].copy_from_slice(&2u32.to_le_bytes());
        ctrl_bad_primary[0x08..0x0c].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&p40_tp), &mut ctrl_bad_primary),
            status::INVALID_ARGUMENT
        );

        // Positive v2.0 class-1 fixture verifying subtype mapping (`2 -> policy_type=2`), named
        // indices (`+7..+11`), distinct limits/sampling/signed dtc deltas, and control descriptors.
        let mut v2_pos = [0u8; 11 + 40 * 2];
        v2_pos[0] = 0x20;
        v2_pos[1] = 11;
        v2_pos[2] = 40;
        v2_pos[3] = 2;
        v2_pos[7] = 0x01; // acoustic -> indices[1]
        v2_pos[8] = 0xff; // gps -> indices[0]
        v2_pos[9] = 0x01; // mem -> indices[2]
        v2_pos[10] = 0xff; // sw_slow -> indices[3]
        let e1 = 11 + 40; // entry idx 1 (entry 0 cls=0 skipped)
        v2_pos[e1] = 1; // cls = 1
        v2_pos[e1 + 1] = 3; // ch_idx = 3 -> therm_channel_mask = 0x8
        v2_pos[e1 + 2..e1 + 4].copy_from_slice(&(82i16 << 5).to_le_bytes()); // limit_rated = 82 C (0x0a40)
        v2_pos[e1 + 4..e1 + 6].copy_from_slice(&(62i16 << 5).to_le_bytes()); // limit_min = 62 C
        v2_pos[e1 + 6..e1 + 8].copy_from_slice(&(94i16 << 5).to_le_bytes()); // limit_max = 94 C
                                                                             // dtc_deltas_raw: d1 hi=[0]=+2 C (+64=0x0040), d1 lo=[1]=-1 C (-32=0xffe0);
                                                                             // d2 hi=[2]=-3 C (-96=0xffa0), d2 lo=[3]=-5 C (-160=0xff60).
        v2_pos[e1 + 12..e1 + 16].copy_from_slice(&0x0040_ffe0u32.to_le_bytes());
        v2_pos[e1 + 16..e1 + 20].copy_from_slice(&0xffa0_ff60u32.to_le_bytes());
        v2_pos[e1 + 24] = 2; // subtype = 2 -> policy_type = 2
        v2_pos[e1 + 32..e1 + 36].copy_from_slice(&400u32.to_le_bytes()); // sampling_period_ms = 400
        let rom_v2_pos = build_prom_with_thermal_policy(0x300, 0x300, &v2_pos);
        let mut tp_v2_pos = VbiosThermalPolicy::EMPTY;
        assert!(read_prom_vbios_thermal_policy_into(
            prom_reader(&rom_v2_pos),
            &mut tp_v2_pos
        ));
        assert_eq!(tp_v2_pos.policy_mask, 0x2);
        assert_eq!(tp_v2_pos.therm_channel_mask, 0x8);
        assert_eq!(tp_v2_pos.indices, [0xff, 0x01, 0x01, 0xff]);
        assert_eq!(tp_v2_pos.entries[1].policy_type, 2);
        assert_eq!(tp_v2_pos.entries[1].sampling_period_ms, 400);
        assert_eq!(tp_v2_pos.entries[1].dtc_deltas_raw, [64, -32, -96, -160]);
        let mut v2_info = [0u8; 1784];
        assert_eq!(
            thermal_policy_info_with_vbios(Some(&tp_v2_pos), true, &mut v2_info),
            status::OK
        );
        assert_eq!(get(&v2_info, 0x04), 0x2);
        assert_eq!(get(&v2_info, 0x08), 0x2);
        assert_eq!(get(&v2_info, 0x10), 0xff01_01ff);
        assert_eq!(get(&v2_info, 0x14), 0x8);
        let b1 = 0x38 + 0x6c;
        assert_eq!(get(&v2_info, b1), 0x0302);
        assert_eq!(get(&v2_info, b1 + 0x08), 62 << 8);
        assert_eq!(get(&v2_info, b1 + 0x0c), 82 << 8);
        assert_eq!(get(&v2_info, b1 + 0x10), 94 << 8);
        let mut v2_ctrl = [0u8; 1440];
        v2_ctrl[0x04..0x08].copy_from_slice(&0x2u32.to_le_bytes());
        assert_eq!(
            thermal_policy_control_with_vbios(Some(&tp_v2_pos), &mut v2_ctrl),
            status::OK
        );
        let c1 = 0x20 + 0x58;
        assert_eq!(get(&v2_ctrl, c1), 0x2);
        assert_eq!(get(&v2_ctrl, c1 + 0x04), 82 << 8);
        assert_eq!(get(&v2_ctrl, c1 + 0x0c), 400);
        assert_eq!(get(&v2_ctrl, c1 + 0x44), 84 << 8);
        assert_eq!(get(&v2_ctrl, c1 + 0x48), 81 << 8);
        assert_eq!(get(&v2_ctrl, c1 + 0x4c), 79 << 8);
        assert_eq!(get(&v2_ctrl, c1 + 0x50), 77 << 8);

        // CachedPromPage::read32_checked must return None when a page fetch fails.
        let mut buf = [0u8; 4096];
        let mut cache = CachedPromPage::new(&mut buf);
        assert_eq!(cache.read32_checked(PROM_BASE, |_, _| false), None);
        assert!(cache.take_read_failure());

        // Mixed Static/Live VbiosTableRef comparisons stay consistently non-equal for Eq transitivity.
        fn live_provider_a(_: u32, _: u64, cb: &mut dyn FnMut(Option<&VbiosThermalPolicy>)) {
            cb(Some(&VbiosThermalPolicy::EMPTY));
        }
        fn live_provider_b(_: u32, _: u64, cb: &mut dyn FnMut(Option<&VbiosThermalPolicy>)) {
            cb(Some(&VbiosThermalPolicy::EMPTY));
        }
        let static_ref = VbiosTableRef::Static(&VbiosThermalPolicy::EMPTY);
        let live_a = VbiosTableRef::Live {
            gpu_id: 0,
            generation: 1,
            with_table: live_provider_a,
        };
        let live_b = VbiosTableRef::Live {
            gpu_id: 1,
            generation: 2,
            with_table: live_provider_b,
        };
        assert_ne!(live_a, static_ref);
        assert_ne!(static_ref, live_b);
        assert_ne!(live_a, live_b);
        assert_eq!(live_a, live_a);
    }
}
