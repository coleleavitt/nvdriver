//! Producers of the GV100 Graphics StateLoad inputs: the OBJBUS geometry
//! query `_nv018541rm` (OBJBUS+300) that fills the GraphicsManager record, and
//! the part of Graphics InitLocked (`_nv033663rm` -> `_nv033662rm`) that
//! builds the geometry the load reads: `_nv033193rm` (per-GPC records and the
//! GRinfo counts), Graphics+e90 `_nv033212rm` -> `_nv033211rm` (the tile map
//! and its row offset), the write of 0x400100 and the three reads that follow.
//!
//! Compared with the original instructions by
//! `tools/check_gpu_graphics_init_binary.py`. The InitLocked accesses fall in
//! a lost-event gap of the physical transcript, so their order has
//! instruction-emulation evidence only; the values the transcript shows
//! elsewhere (the bus words at lines 37599-37603, the PPC and fuse words that
//! KernelGraphics PostLoad reads again, the counts the load writes) agree.
//!
//! The SM-id table step (Graphics+b18 `_nv033220rm` with `_nv033477rm` and
//! Graphics+a90 `_nv032985rm`) runs between the 0x40960c and 0x500920 reads;
//! it has no register access and its status ends InitLocked when it fails.
//!
//! Not here: netlist selection and inflation (`_nv033300rm`, see
//! `gr_netlist`), the Falcon objects, the registry keys of the constructor
//! (83 are read; only `RMZcullEqualScreenDistOnFS` changes the state the load
//! reads, by setting Graphics+15ca, which the load refuses), the LPWR and FIFO
//! registrations at the end of `_nv033663rm`, and the consumers of the three
//! last reads.
use super::gr_load_sequence::{Buffer, Gpc, Inputs, Refused};
use core::hint::black_box;
use nv_rs_abi::NvStatus;

pub const INVALID_STATE: NvStatus = NvStatus(0x40);
pub const INVALID_ARGUMENT: NvStatus = NvStatus(0x1f);
/// The identifier `_nv018499rm` passes to the fuse object's +118 function.
pub const FUSE_GPC_MASK: u32 = 0xff00_0034;
/// The divisor candidates at `.rodata`+0x4ce8a88 that `_nv033211rm` tries after 3.
const PRIMES: [u32; 16] = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61];

/// Constants of the GV100 objects: what the GPU object's function at +420
/// returns for the indexes named, and bytes the class initializers and
/// constructors store. The oracle's `K` and `V` rows carry them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chip {
    /// GPU+420(0x14): GPCs per engine.
    pub gpcs: u32,
    /// GPU+420(0x16): stored at GRinfo+55c by `_nv031721rm`.
    pub grinfo_55c: u32,
    /// GPU+420(0x17): TPCs per GPC.
    pub tpcs_per_gpc: u32,
    /// GPU+420(0x1c): PPCs per GPC (GRinfo+5e8).
    pub ppcs_per_gpc: u32,
    /// GPU+420(0x2a) << 5: bytes of the tile map (GRinfo+540).
    pub tile_capacity: u32,
    /// Graphics+188c (`_nv031723rm`).
    pub gr_188c: u32,
    /// Dword +38 of the Graphics+100 base object (`_nv037808rm`).
    pub base_38: u32,
    /// GraphicsManager+28b..+294 (`_nv005783rm`).
    pub grmgr_28b: [u8; 10],
    /// Lpwr+272 (`_nv005803rm`).
    pub lpwr_272: bool,
}

pub const GV100: Chip = Chip {
    gpcs: 6,
    grinfo_55c: 4,
    tpcs_per_gpc: 7,
    ppcs_per_gpc: 3,
    tile_capacity: 0x100,
    gr_188c: 0x400,
    base_38: 0xffff_ffff,
    grmgr_28b: [0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    lpwr_272: true,
};

/// The GraphicsManager record (+2b0) fields `_nv034073rm` stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bus {
    /// +c: GPC count (`_nv034023rm`, Graphics+c78).
    pub gpc_count: u32,
    /// +10: GPC count the fuse masks use (`_nv033999rm`).
    pub fuse_gpc_count: u32,
    /// +14: TPCs per GPC (`_nv034000rm`).
    pub tpcs_per_gpc: u32,
    /// +18: their product.
    pub tpc_total: u32,
    /// OBJBUS+664.
    pub bus_664: u32,
}

/// Register and fuse-object access.
pub trait Io {
    type Unavailable;
    fn read(&mut self, offset: u32) -> Result<u32, Self::Unavailable>;
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Unavailable>;
    /// The function at +118 of the GPU+1e78 object: `(gpu, object, id, &value)`.
    fn fuse_query(&mut self, id: u32) -> Result<Result<u32, NvStatus>, Self::Unavailable>;
    /// The function at +100 of the GPU+1e78 object: `(gpu, object, offset, &value, 0)`.
    /// On the traced V100 it reads register 0x21000 + offset.
    fn fuse_read(&mut self, offset: u32) -> Result<u32, Self::Unavailable>;
}

/// OBJBUS+300 `_nv018541rm`. On the traced V100: lines 37599-37603.
pub fn bus_geometry<I: Io>(io: &mut I) -> Result<Bus, I::Unavailable> {
    io.read(0x120070)?;
    let gpc_count = io.read(0x120078)? & 0x1f;
    let fuse_gpc_count = io.read(0x22430)? & 0x1f;
    let bus_664 = io.read(0x22438)? & 0x1f;
    let tpcs_per_gpc = io.read(0x22434)? & 0x1f;
    Ok(Bus {
        gpc_count,
        fuse_gpc_count,
        tpcs_per_gpc,
        tpc_total: fuse_gpc_count * tpcs_per_gpc,
        bus_664,
    })
}

/// One record of GRinfo+570 as `_nv033193rm` fills it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    /// +0, +4, +8, +1c: the fields the load reads.
    pub gpc: GpcFields,
    /// +c: PPC units with a TPC.
    pub ppc_present: u32,
    /// +18: TPC mask from the fuse word (`_nv018518rm`).
    pub tpc_mask: u32,
    /// +20.., +30..: TPC count and mask per PPC unit.
    pub ppc_tpcs: [u32; 3],
    pub ppc_masks: [u32; 3],
}

/// The four record fields `gr_load_sequence::Gpc` carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpcFields {
    pub tpc_count: u32,
    pub word_4: u32,
    pub ppc_count: u32,
    pub graphics_tpc_count: u32,
}

impl From<GpcFields> for Gpc {
    fn from(fields: GpcFields) -> Self {
        Gpc {
            tpc_count: fields.tpc_count,
            word_4: fields.word_4,
            ppc_count: fields.ppc_count,
            graphics_tpc_count: fields.graphics_tpc_count,
        }
    }
}

pub const MAX_GPCS: usize = 6;
pub const TILE_CAPACITY: usize = 0x100;
/// TPCs the SM-id table of this module holds: `MAX_GPCS` times the most
/// units per GPC the load accepts (`gr_load_sequence::MAX_TPC_PER_GPC`).
pub const MAX_TPCS: usize = 48;
/// What the GV100 function at Graphics+ef8 (`_nv033078rm`) returns with
/// GPU+90e clear: SMs per TPC. The load refuses GPU+90e.
pub const SMS_PER_TPC: u32 = 2;
pub const GENERIC: NvStatus = NvStatus(0xffff);

/// One TPC of the table at GRinfo+578 in global order. The table holds
/// `SMS_PER_TPC` records of 0x24 bytes per TPC, which differ in the SM index
/// (+8) only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmTpc {
    /// Record +0.
    pub gpc: u8,
    /// Record +4: the TPC within its GPC.
    pub tpc: u8,
    /// Record +18: the bit of the GPC's fuse TPC mask that holds this TPC,
    /// or -1 when the mask has too few bits.
    pub physical: i8,
}

/// What InitLocked leaves for the load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub records: [Record; MAX_GPCS],
    pub gpc_count: u32,
    /// GRinfo+544 (tile-map row offset), +548, +54c, +550, +554, +558, +55c, +560.
    pub grinfo_544: u32,
    pub grinfo_548: u32,
    pub grinfo_54c: u32,
    pub grinfo_550: u32,
    pub grinfo_554: u32,
    pub grinfo_558: u32,
    pub grinfo_55c: u32,
    pub grinfo_560: u32,
    /// The bytes at GRinfo+538; unused entries hold 0x1f.
    pub tile_map: [u8; TILE_CAPACITY],
    /// Registers 0x1070, 0x40960c and 0x500920 as read after the 0x400100
    /// write. Their consumers (`_nv033231rm`, `_nv045163rm`) are not part of
    /// the load's inputs.
    pub late_reads: [u32; 3],
    /// The SM-id table (`_nv033220rm`): one entry per TPC, `grinfo_550` of them.
    pub sm_tpcs: [SmTpc; MAX_TPCS],
}

impl Geometry {
    /// Every field zero. Storage whose bytes are all zero is this value.
    pub fn zeroed() -> Self {
        Self {
            records: core::array::from_fn(|_| black_box(Record::default())),
            gpc_count: 0,
            grinfo_544: 0,
            grinfo_548: 0,
            grinfo_54c: 0,
            grinfo_550: 0,
            grinfo_554: 0,
            grinfo_558: 0,
            grinfo_55c: 0,
            grinfo_560: 0,
            tile_map: core::array::from_fn(|_| black_box(0)),
            late_reads: [0; 3],
            sm_tpcs: core::array::from_fn(|_| black_box(SmTpc::default())),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    /// The inputs select a branch this module does not reproduce.
    Unsupported(&'static str),
    Unavailable(E),
}

// The crate has no allocator; the geometry is returned by value.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `_nv033663rm` got through the geometry; status 0 as far as this module goes.
    Built(Geometry),
    /// `_nv033193rm` or the SM-id step returned this status and InitLocked
    /// ended with it.
    Failed(NvStatus),
}

type Step<T, I> = Result<T, Error<<I as Io>::Unavailable>>;

/// `_nv018499rm`: the GPC mask from the fuse query. `Err` is the query's status.
fn gpc_mask<I: Io>(io: &mut I, bus: &Bus) -> Step<Result<u32, NvStatus>, I> {
    let value = match io.fuse_query(FUSE_GPC_MASK).map_err(Error::Unavailable)? {
        Ok(value) => !value,
        Err(status) => return Ok(Err(status)),
    };
    let count = if bus.fuse_gpc_count == 0 {
        io.read(0x22430).map_err(Error::Unavailable)?
    } else {
        bus.fuse_gpc_count
    };
    Ok(Ok(value & (1u32 << (count & 31)).wrapping_sub(1)))
}

/// `_nv033211rm` / `_nv033215rm` on a new object: computes the tile-map row
/// offset for `total` tiles and writes at most `min(total as usize, map.len())`
/// owning GPC indices into `map` (caller pre-fills unused entries with `0x1f`).
///
/// Only the first `MAX_GPCS` (6) entries of `counts` are considered; callers
/// must not assume `map[..total]` is valid when `map.len() < total`. Leaves
/// `map` unchanged when `total == 0`, `map` is empty, or all considered counts
/// are zero.
pub fn compute_tile_map(counts: &[u32], total: u32, map: &mut [u8]) -> u32 {
    let row_offset = if total == 3 {
        2
    } else {
        let mut value = if total < 3 {
            1
        } else {
            let mut candidate = 3;
            let mut rest = PRIMES.iter();
            loop {
                if !total.is_multiple_of(candidate) {
                    break candidate;
                }
                match rest.next() {
                    Some(&next) => candidate = next,
                    None => break 3,
                }
            }
        };
        match total {
            11 => value = 7,
            5 | 7 => value = 1,
            10 | 15 => value = 6,
            14 => value = 5,
            13 => value = 2,
            _ => (),
        }
        value
    };
    let gpcs = counts.len().min(MAX_GPCS);
    let mut sorted = [(0u32, 0u8); MAX_GPCS];
    for (index, &count) in counts.iter().enumerate().take(gpcs) {
        sorted[index] = (count, index as u8);
    }
    // The original's exchange sort: descending, equal counts keep their order.
    for end in (1..gpcs).rev() {
        for index in 0..end {
            if sorted[index + 1].0 > sorted[index].0 {
                sorted.swap(index, index + 1);
            }
        }
    }
    let largest = counts.iter().take(gpcs).copied().max().unwrap_or(0) as i32; // _nv032979rm
    let limit = usize::try_from(total).map_or(map.len(), |n| n.min(map.len()));
    if limit == 0 || largest == 0 {
        return row_offset;
    }
    let gpc_count = gpcs as i32;
    let factor = (gpc_count.wrapping_mul(largest) & 1) + 1;
    let denominator = gpc_count.wrapping_mul(largest).wrapping_mul(factor);
    let mut error = -(denominator / 2);
    let mut fraction = [0i32; MAX_GPCS];
    let mut running = [0i32; MAX_GPCS];
    for index in 0..gpcs {
        let count = sorted[index].0 as i32;
        fraction[index] = gpc_count.wrapping_mul(factor).wrapping_mul(count);
        let start = if count == 0 { 0 } else { error };
        error = error.wrapping_add(factor.wrapping_mul(largest));
        running[index] = start.wrapping_add(fraction[index]);
    }
    let mut tile = 0usize;
    while tile < limit {
        for index in 0..gpcs {
            if running[index].wrapping_mul(2) >= denominator {
                if tile < limit {
                    map[tile] = sorted[index].1;
                    tile += 1;
                }
                running[index] = running[index]
                    .wrapping_add(fraction[index])
                    .wrapping_sub(denominator);
            } else {
                running[index] = running[index].wrapping_add(fraction[index]);
            }
        }
    }
    row_offset
}

/// `_nv033211rm` on a new object: the row offset and the map.
fn tile_map(counts: &[u32], total: u32, map: &mut [u8; TILE_CAPACITY]) -> u32 {
    compute_tile_map(counts, total, map)
}

/// `_nv032936rm(gpu, graphics, gpc, unit)`: the TPC mask of a PPC unit.
fn ppc_mask(geometry: &Geometry, chip: &Chip, gpc: usize, unit: u32) -> u32 {
    if gpc < geometry.gpc_count as usize && unit < chip.ppcs_per_gpc {
        geometry.records[gpc].ppc_masks[unit as usize]
    } else {
        0
    }
}

/// `_nv033477rm(gpu, graphics, masks, gpc, tpc, &score)`: the score of the
/// configuration that is left when TPC `tpc` of GPC `gpc` is taken out of
/// `masks`. `Err` is the status the original returns.
fn sm_score(
    geometry: &Geometry,
    chip: &Chip,
    masks: &[u32; MAX_GPCS],
    gpc: usize,
    tpc: u32,
) -> Result<i32, NvStatus> {
    let gpcs = geometry.gpc_count as usize;
    if gpcs == 0 {
        return Err(GENERIC);
    }
    let bit = 1u32 << (tpc & 31);
    let mut counts = [0u32; MAX_GPCS];
    let (mut removed_gpc, mut removed_unit) = (false, false);
    let (mut sum, mut largest, mut units) = (0u32, 0u32, 0u32);
    let mut least = 0x200u32;
    for index in 0..gpcs {
        let mut mask = masks[index];
        if index == gpc && mask & bit != 0 {
            if removed_gpc {
                return Err(GENERIC);
            }
            removed_gpc = true;
            mask &= !bit;
        }
        let count = mask.count_ones();
        sum = sum.wrapping_add(count);
        counts[index] = count;
        largest = largest.max(count);
        // _nv033002rm: a GPC without TPCs is logged and ends the routine.
        let present = geometry.records[index].gpc.tpc_count;
        if present == 0 {
            return Err(GENERIC);
        }
        least = least.min((count << 9) / present);
        // GPU+420(0x1c) units, whatever the record counts.
        for unit in 0..chip.ppcs_per_gpc {
            let mut mask = ppc_mask(geometry, chip, index, unit) & masks[index];
            if index == gpc && mask & bit != 0 {
                if removed_unit {
                    return Err(GENERIC);
                }
                removed_unit = true;
                mask &= !bit;
            }
            if mask != 0 {
                units += 1;
            }
        }
    }
    if !removed_gpc || !removed_unit {
        return Err(GENERIC);
    }
    if largest == 0 {
        return Ok(0);
    }
    // _nv033005rm: GRinfo+560. A set PPC bit implies a counted PPC unit, so
    // the original's division cannot fault here; the check keeps this one total.
    if geometry.grinfo_560 == 0 {
        return Err(GENERIC);
    }
    let world = (units << 9) / geometry.grinfo_560;
    let average = (sum << 9) / gpcs as u32;
    let mut deviation = 0u32;
    for &count in &counts[..gpcs] {
        let difference = average.wrapping_sub(count.wrapping_mul(0x200)) as i32;
        deviation = deviation.wrapping_add(difference.unsigned_abs());
    }
    let deviation = deviation / gpcs as u32 / largest;
    let balance = 0x200u32.wrapping_sub(deviation);
    if balance > 0x200 || world > 0x200 || deviation > 0x200 {
        return Err(GENERIC);
    }
    Ok(((least * 0x400 + world) * 0x400 + balance) as i32)
}

/// The position of the set bit of `mask` that has `n` set bits below it.
pub(crate) fn nth_set_bit(mask: u32, n: u32) -> Option<u32> {
    (0..32).filter(|bit| mask >> bit & 1 != 0).nth(n as usize)
}

/// Graphics+a90 `_nv032985rm(gpu, graphics, gpc, tpc, &index)`: the position
/// of the TPC among the TPCs of the GPC's PPC units. `Err` is status 0x40.
fn tpc_position(geometry: &Geometry, chip: &Chip, gpc: usize, tpc: u32) -> Result<u32, NvStatus> {
    let bit = 1u32 << (tpc & 31);
    let mut before = 0u32;
    for unit in 0..chip.ppcs_per_gpc {
        let mask = ppc_mask(geometry, chip, gpc, unit);
        if mask & bit != 0 {
            return Ok(before + (mask & !(u32::MAX << (tpc & 31))).count_ones());
        }
        // _nv032999rm: record +20 + 4 * unit.
        if gpc < geometry.gpc_count as usize {
            before = before.wrapping_add(geometry.records[gpc].ppc_tpcs[unit as usize]);
        }
    }
    Err(INVALID_STATE)
}

/// Graphics+b18 `_nv033220rm(gpu, graphics)`: the order in which the TPCs
/// get their SM ids. Every round takes the TPC whose removal leaves the best
/// score (`_nv033477rm`; the first of equals). `Err` is the status the
/// original returns; it has made no register access.
fn sm_ids(geometry: &mut Geometry, chip: &Chip) -> Result<(), NvStatus> {
    let gpcs = geometry.gpc_count as usize;
    // Graphics+c90 _nv033010rm: GRinfo+550.
    let total = geometry.grinfo_550 as usize;
    let mut masks = [0u32; MAX_GPCS];
    for (index, mask) in masks.iter_mut().enumerate().take(gpcs) {
        // _nv032998rm units; an overlap is logged and kept.
        for unit in 0..geometry.records[index].gpc.ppc_count {
            *mask |= ppc_mask(geometry, chip, index, unit);
        }
    }
    for slot in 0..total {
        let mut best = -1i32;
        // The tables come zeroed from the allocator.
        let (mut best_gpc, mut best_tpc) = (0usize, 0u32);
        for index in 0..gpcs {
            let mut rest = masks[index];
            let mut tpc = 0u32;
            while rest != 0 {
                if rest & 1 != 0 {
                    let score = sm_score(geometry, chip, &masks, index, tpc)?;
                    if best < score {
                        best = score;
                        best_gpc = index;
                        best_tpc = tpc;
                    }
                }
                tpc += 1;
                rest >>= 1;
            }
        }
        masks[best_gpc] &= !(1u32 << (best_tpc & 31));
        geometry.sm_tpcs[slot] = SmTpc {
            gpc: best_gpc as u8,
            tpc: best_tpc as u8,
            physical: -1,
        };
    }
    for slot in 0..total {
        let entry = geometry.sm_tpcs[slot];
        let position = tpc_position(geometry, chip, usize::from(entry.gpc), u32::from(entry.tpc))?;
        // The bit of the fuse TPC mask (record +18) with that many set bits below it.
        let mask = geometry.records[usize::from(entry.gpc)].tpc_mask;
        let physical = nth_set_bit(mask, position);
        geometry.sm_tpcs[slot].physical = physical.map_or(-1, |bit| bit as i8);
    }
    Ok(())
}

/// `_nv033663rm(gpu, graphics)` on a newly constructed GV100 Graphics object,
/// in the original's access order, as far as it produces what the load reads:
/// the geometry, the 0x400100 write, the SM-id tables and the reads around
/// them. `geometry` is overwritten in place.
///
/// `Ok(Ok(()))` means the geometry is what the original builds and its
/// InitLocked returned 0 as far as this module goes; `Ok(Err(status))` that
/// the original's InitLocked ends with that status (`_nv033193rm` before any
/// write, or the SM-id step after the 0x400100 write and two reads).
///
/// Refused before any access: a GPC count of 0 or above the register-unit
/// tables, MIG, and the 4-TPC layouts for which `_nv033212rm` uses fixed
/// maps. Refused after reads (no write was made): PMC enable bit 12 clear
/// (the original resets Graphics first, `_nv033468rm`), a GPC without TPCs
/// (the original fails in the SM-id step or divides by zero in
/// `_nv046055rm`, depending on the other words) and more TPCs than
/// `MAX_TPCS`.
pub fn init_locked_into<I: Io>(
    io: &mut I,
    bus: &Bus,
    chip: &Chip,
    geometry: &mut Geometry,
) -> Step<Result<(), NvStatus>, I> {
    if bus.gpc_count == 0 || bus.gpc_count > chip.gpcs || chip.gpcs as usize > MAX_GPCS {
        return Err(Error::Unsupported("GPC count outside the register units"));
    }
    if chip.ppcs_per_gpc != 3 || chip.tile_capacity as usize != TILE_CAPACITY {
        return Err(Error::Unsupported("chip constants other than GV100's"));
    }
    let read = |io: &mut I, offset: u32| io.read(offset).map_err(Error::Unavailable);
    // Graphics+d10 _nv033245rm.
    if read(io, 0x200)? >> 12 & 1 == 0 {
        return Err(Error::Unsupported("Graphics held in reset (_nv033468rm)"));
    }
    let gpcs = bus.gpc_count as usize;
    for record in geometry.records.iter_mut() {
        *record = black_box(Record::default());
    }
    geometry.gpc_count = bus.gpc_count;
    geometry.grinfo_544 = 0xffff_ffff;
    geometry.grinfo_548 = 0;
    geometry.grinfo_54c = 0;
    geometry.grinfo_550 = 0;
    geometry.grinfo_554 = 0;
    geometry.grinfo_558 = 0;
    geometry.grinfo_55c = chip.grinfo_55c;
    geometry.grinfo_560 = 0;
    for byte in geometry.tile_map.iter_mut() {
        *byte = black_box(0x1f);
    }
    geometry.late_reads = [0; 3];
    for entry in geometry.sm_tpcs.iter_mut() {
        *entry = black_box(SmTpc::default());
    }
    for index in 0..gpcs {
        // _nv033435rm.
        let word = read(io, 0x502608 + 0x8000 * index as u32)?;
        let record = &mut geometry.records[index];
        record.gpc.tpc_count = word & 0x1f;
        geometry.grinfo_550 += record.gpc.tpc_count;
        // _nv033030rm -> GraphicsManager+1c8 _nv033986rm: the physical index
        // is the position of this GPC's bit in the fuse mask.
        let mask: u32 = gpc_mask(io, bus)?.unwrap_or_default();
        if mask == 0 {
            return Ok(Err(INVALID_STATE));
        }
        let Some(physical) = nth_set_bit(mask, index as u32) else {
            return Ok(Err(INVALID_ARGUMENT));
        };
        // Graphics+cd0 _nv033254rm accepts every GPC and reports its TPC count.
        geometry.grinfo_548 += 1;
        geometry.grinfo_54c |= 1 << physical;
        record.gpc.graphics_tpc_count = record.gpc.tpc_count;
        geometry.grinfo_554 += record.gpc.tpc_count;
        record.gpc.word_4 = word >> 16 & 0x1f;
        geometry.grinfo_558 += record.gpc.word_4;
        // OBJBUS+2c8 _nv018518rm: the TPC mask of the physical GPC.
        let mask = match gpc_mask(io, bus)? {
            Ok(mask) => mask,
            Err(status) => return Ok(Err(status)),
        };
        record.tpc_mask = if physical < bus.fuse_gpc_count && mask >> physical & 1 != 0 {
            let fuse = io
                .fuse_read(0xc38 + 4 * physical)
                .map_err(Error::Unavailable)?;
            !fuse & (1u32 << (bus.tpcs_per_gpc & 31)).wrapping_sub(1)
        } else {
            0
        };
    }
    // Graphics+11c0 _nv033441rm and +11c8 _nv032945rm per PPC unit.
    for index in 0..gpcs {
        let record = &mut geometry.records[index];
        let mut before = 0u32;
        for unit in 0..chip.ppcs_per_gpc {
            let word = read(io, 0x500c30 + 0x8000 * index as u32 + 4 * unit)? & 0xff;
            let count = word.count_ones();
            if count != 0 {
                record.ppc_present += 1;
                if before < record.gpc.graphics_tpc_count {
                    record.gpc.ppc_count += 1;
                    geometry.grinfo_560 += 1;
                }
                before += count;
            }
            record.ppc_tpcs[unit as usize] = count;
            record.ppc_masks[unit as usize] = word;
        }
    }
    if geometry.records[..gpcs]
        .iter()
        .any(|record| record.gpc.tpc_count == 0)
    {
        return Err(Error::Unsupported("a GPC without TPCs"));
    }
    if bus.tpcs_per_gpc == 4 && geometry.grinfo_554 == 4 * geometry.grinfo_548 {
        return Err(Error::Unsupported("fixed tile maps of _nv033212rm"));
    }
    if geometry.grinfo_550 as usize > MAX_TPCS {
        return Err(Error::Unsupported("more TPCs than the SM-id table holds"));
    }
    let mut counts = [0u32; MAX_GPCS];
    for (count, record) in counts.iter_mut().zip(&geometry.records) {
        *count = record.gpc.graphics_tpc_count;
    }
    geometry.grinfo_544 = tile_map(&counts[..gpcs], geometry.grinfo_554, &mut geometry.tile_map);
    io.write(0x400100, 0xffff_ffff)
        .map_err(Error::Unavailable)?;
    // Graphics+ce8 _nv033232rm -> _nv033231rm (0x1070 through _nv030643rm,
    // then 0x40960c).
    geometry.late_reads[0] = read(io, 0x1070)?;
    geometry.late_reads[1] = read(io, 0x40960c)?;
    // Graphics+b18 _nv033220rm.
    if let Err(status) = sm_ids(geometry, chip) {
        return Ok(Err(status));
    }
    // _nv046055rm -> _nv045163rm.
    geometry.late_reads[2] = read(io, 0x500920)?;
    Ok(Ok(()))
}

/// [`init_locked_into`] with the geometry returned by value.
pub fn init_locked<I: Io>(io: &mut I, bus: &Bus, chip: &Chip) -> Step<Outcome, I> {
    let mut geometry = Geometry::zeroed();
    Ok(match init_locked_into(io, bus, chip, &mut geometry)? {
        Ok(()) => Outcome::Built(geometry),
        Err(status) => Outcome::Failed(status),
    })
}

/// GPU, KernelGmmu and object state the load reads that neither the chip
/// constants nor InitLocked produce.
#[derive(Clone, Copy, Debug)]
pub struct Environment<'a> {
    /// GPU+911 (stored by first open), +52fc, +915, +917, +918, +919, +926.
    pub gpu_911: bool,
    pub gpu_52fc: bool,
    pub gpu_915: bool,
    pub gpu_917: bool,
    pub gpu_918: bool,
    pub gpu_919: bool,
    pub gpu_926: bool,
    /// The KernelGmmu buffers at +410 and +408.
    pub buffers: [Buffer; 2],
    /// GPU+1ea0 and GPU+22c8 exist; Lpwr+11c0 exists.
    pub mc_present: bool,
    pub lpwr_present: bool,
    pub lpwr_11c0_present: bool,
    /// Netlist region 6.
    pub non_ctx_load: &'a [u8],
    pub refused: Refused,
}

/// The gathering place for the inputs of `gr_load_sequence`: gives the GPC
/// records a home the `Inputs` can borrow from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub geometry: Geometry,
    gpcs: [Gpc; MAX_GPCS],
}

impl Prepared {
    pub fn new(geometry: Geometry) -> Self {
        let mut prepared = Self {
            geometry,
            gpcs: [Gpc {
                tpc_count: 0,
                word_4: 0,
                ppc_count: 0,
                graphics_tpc_count: 0,
            }; MAX_GPCS],
        };
        prepared.refresh();
        prepared
    }

    /// The records of the load from the geometry as it now is.
    fn refresh(&mut self) {
        for (gpc, record) in self.gpcs.iter_mut().zip(&self.geometry.records) {
            *gpc = record.gpc.into();
        }
    }

    /// [`init_locked_into`] on this value's own geometry: for storage that
    /// cannot be passed by value. All-zero bytes are a valid `Prepared`.
    pub fn init_locked<I: Io>(
        &mut self,
        io: &mut I,
        bus: &Bus,
        chip: &Chip,
    ) -> Step<Result<(), NvStatus>, I> {
        let outcome = init_locked_into(io, bus, chip, &mut self.geometry);
        self.refresh();
        outcome
    }

    /// The records the load and the unload read.
    pub fn gpcs(&self) -> &[Gpc] {
        &self.gpcs[..self.geometry.gpc_count as usize]
    }

    /// The load's inputs for an object InitLocked just completed on: the
    /// class-enable byte and Graphics+15a2 set (`_nv033433rm`, `_nv033662rm`),
    /// Graphics+50 clear.
    pub fn inputs<'a>(&'a self, chip: &Chip, environment: &Environment<'a>) -> Inputs<'a> {
        let geometry = &self.geometry;
        Inputs {
            gpu_911: environment.gpu_911,
            gpu_52fc: environment.gpu_52fc,
            gpu_915: environment.gpu_915,
            gpu_917: environment.gpu_917,
            gpu_918: environment.gpu_918,
            gpu_919: environment.gpu_919,
            gpu_926: environment.gpu_926,
            three_d: true,
            gr_15a2: true,
            gr_50: false,
            base_38: chip.base_38,
            gr_188c: chip.gr_188c,
            grinfo_528: 0,
            grinfo_544: geometry.grinfo_544,
            grinfo_548: geometry.grinfo_548,
            grinfo_554: geometry.grinfo_554,
            grinfo_55c: geometry.grinfo_55c,
            gpcs: &self.gpcs[..geometry.gpc_count as usize],
            tile_map: &geometry.tile_map,
            tile_words: (chip.gpcs * chip.tpcs_per_gpc + 7) >> 3,
            buffers: environment.buffers,
            grmgr_28b: chip.grmgr_28b,
            mc_present: environment.mc_present,
            lpwr_present: environment.lpwr_present,
            lpwr_272: chip.lpwr_272,
            lpwr_11c0_present: environment.lpwr_11c0_present,
            non_ctx_load: environment.non_ctx_load,
            refused: environment.refused,
        }
    }
}

#[cfg(test)]
#[path = "gr_init_tests.rs"]
mod tests;
