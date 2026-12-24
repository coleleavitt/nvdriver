//! Storm-guarded GV100 PFIFO (`0x2100`/`0x2a00`, `_nv028258rm`) and PGRAPH
//! (`0x400100`/`0x400500`/`0x400704`/`0x400708`, `_nv032696rm` -> `_nv031677rm`)
//! stall interrupt service engine.
//!
//! Guarantees that a stuck or unacknowledged hardware interrupt source can NEVER
//! cause an infinite IRQ storm: after servicing, `NV_PMC_INTR_0 & active_mask` is
//! re-read; any bit still asserted is permanently masked out of `active_mask` and
//! reported in `ServiceOutcome::stuck_mask` rather than re-enabled in `0x160`.
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

pub const PMC_INTR_0: u32 = 0x0000_0100;
pub const PMC_INTR_EN_0: u32 = 0x0000_0140;
pub const PMC_INTR_EN_SET_0: u32 = 0x0000_0160;
pub const PMC_INTR_EN_CLEAR_0: u32 = 0x0000_0180;
pub const PMC_INTR_EN_CLEAR_1: u32 = 0x0000_0184;
pub const XVE_EOI: u32 = 0x0008_8704;

pub const PMC_BIT_CE0: u32 = 1 << 5; // 0x0020
pub const PMC_BIT_CE1: u32 = 1 << 6; // 0x0040
pub const PMC_BIT_CE2: u32 = 1 << 7; // 0x0080
pub const PMC_BIT_PFIFO: u32 = 1 << 8; // 0x0100
pub const PMC_BIT_PGRAPH: u32 = 1 << 12; // 0x1000
pub const PMC_BIT_THERM: u32 = 1 << 18; // 0x0004_0000
pub const PMC_BIT_PMU: u32 = 1 << 24; // 0x0100_0000
/// `NV_PMC_INTR_0` HUB/MMU fault bit (`bit 9`, matching `uvm::replayable_faults::PMC_BIT_HUB`).
pub const PMC_BIT_HUB: u32 = 1 << 9; // 0x0200 (MMU fault + Access Counter)
pub const PMC_BIT_NVLINK: u32 = 1 << 28; // 0x1000_0000

const PFIFO_INTR_0: u32 = 0x0000_2100;
const PFIFO_INTR_RUNLIST: u32 = 0x0000_2a00;
const PGRAPH_INTR: u32 = 0x0040_0100;
const PGRAPH_EXCEPTION: u32 = 0x0040_0108;
const PGRAPH_EXCEPTION1: u32 = 0x0040_0118;
const PGRAPH_FIFO: u32 = 0x0040_0500;
const PGRAPH_TRAPPED_ADDR: u32 = 0x0040_0704;
const PGRAPH_TRAPPED_DATA_LO: u32 = 0x0040_0708;
const PGRAPH_SW_023C_REG: u32 = 0x0040_7024;
const PGRAPH_SW_0238_0250_REG: u32 = 0x0041_9bf0;
const PGRAPH_INTR_SW_METHOD: u32 = 0x0000_0010;
const PGRAPH_INTR_EXCEPTION: u32 = 0x0020_0000;
const PGRAPH_EX_FE: u32 = 1 << 0;
const PGRAPH_EX_MEMFMT: u32 = 1 << 1;
const PGRAPH_EX_PD: u32 = 1 << 2;
const PGRAPH_EX_SCC: u32 = 1 << 3;
const PGRAPH_EX_DS: u32 = 1 << 4;
const PGRAPH_EX_MME: u32 = 1 << 7;
const PGRAPH_EX_SKED: u32 = 1 << 8;
const PGRAPH_EX_FE_DEBUG: u32 = 1 << 9;
const PGRAPH_EX_GPC: u32 = 1 << 24;
const PGRAPH_EX_BE: u32 = 1 << 25;
/// Non-GPC `NV_PGRAPH_EXCEPTION` (`0x400108`) HWW unit bits that represent fatal
/// graphics-engine faults requiring Xid 13 Robust Channel recovery.
pub const PGRAPH_EX_NON_GPC_HWW_MASK: u32 = PGRAPH_EX_FE
    | PGRAPH_EX_MEMFMT
    | PGRAPH_EX_PD
    | PGRAPH_EX_SCC
    | PGRAPH_EX_DS
    | PGRAPH_EX_MME
    | PGRAPH_EX_SKED;
/// `NV_PGRAPH_PRI_FECS_CURRENT_CTX`: bit 31 = VALID, bits 27:0 = instance-block phys >> 12.
pub const FECS_CURRENT_CTX: u32 = 0x0040_9b00;
const PGRAPH_HWW_RESET_BIT30: u32 = 0x4000_0000;
const PGRAPH_ECC_RESET_BIT31: u32 = 0x8000_0000;
const FECS_ECC_STATUS: u32 = 0x0040_9678;
/// Broadcast TPC SM ECC status registers (RESET = bit 30 `0x4000_0000` in 580.196.07
/// `_nv032041rm` LRF, `_nv032035rm` L1_DATA, `_nv032038rm` L1_TAG, `_nv032024rm` CBU,
/// `_nv032032rm` ICACHE).
const BCAST_SM_ECC_STATUS_REGS: [u32; 5] = [
    0x0041_9b58, // SM LRF ECC_STATUS
    0x0041_9b6c, // SM L1_DATA ECC_STATUS
    0x0041_9e24, // SM L1_TAG ECC_STATUS
    0x0041_9e38, // SM CBU ECC_STATUS
    0x0041_9e4c, // SM ICACHE ECC_STATUS
];
/// Uncorrectable SM ECC status bitmasks for each Volta (`GV100`/`GV11B`) per-TPC SM ECC
/// status register (`base + off`, `base = 0x504000 + gpc * 0x8000 + tpc * 0x800`), covering
/// both per-subarray `UNCORRECTED_ERR_*` flags and `UNCORRECTED_ERR_TOTAL_COUNTER_OVERFLOW`:
/// - `+0x358` LRF: bits 8..=15 (`QRFDP0..7`) | bit 26 (overflow)
/// - `+0x36c` L1_DATA: bits 2..=3 (`EL1_0..1`) | bit 10 (overflow)
/// - `+0x624` L1_TAG: bits 2..=3 (`EL1_0..1`) | bits 6..=7 (`PIXRPF`/`MISS_FIFO`) | bit 10 (overflow)
/// - `+0x638` CBU: bits 4..=7 (`WARP`/`BARRIER` SM0..1) | bit 18 (overflow)
/// - `+0x64c` ICACHE: bits 4..=7 (`L0`/`L1` data/predecode) | bit 18 (overflow)
const SM_LRF_ECC_UNCORRECTED_MASK: u32 = 0x0400_ff00;
const SM_L1_DATA_ECC_UNCORRECTED_MASK: u32 = 0x0000_040c;
const SM_L1_TAG_ECC_UNCORRECTED_MASK: u32 = 0x0000_04cc;
const SM_CBU_ECC_UNCORRECTED_MASK: u32 = 0x0004_00f0;
const SM_ICACHE_ECC_UNCORRECTED_MASK: u32 = 0x0004_00f0;
/// Bit 5 (`0x20`) in the per-TPC SM ECC/exception summary (`base + 0x614`, broadcast `0x419e14`)
/// indicates an uncorrected SM ECC error; bit 4 (`0x10`) indicates a corrected SBE.
const TPC_SM_ECC_UNCORRECTED_BIT: u32 = 1 << 5;
/// Fatal `SM0`/`SM1` `HWW_GLOBAL_ESR` (`base + 0x734` / `base + 0x7b4`) bits:
/// bit 2 (`MULTIPLE_WARP_ERRORS`) | bit 8 (`ERROR_IN_TRAP`). Excludes debugger trap bits
/// 4/5/6 (`BPT_INT`, `BPT_PAUSE`, `SINGLE_STEP_COMPLETE`).
pub const SM_HWW_GLOBAL_ESR_FATAL_MASK: u32 = (1 << 2) | (1 << 8);
/// Bit positions inside [`PgraphExceptionSummary::sm_ecc_uncorrected`].
pub const SM_ECC_UNIT_LRF: u32 = 1 << 0;
pub const SM_ECC_UNIT_L1_DATA: u32 = 1 << 1;
pub const SM_ECC_UNIT_L1_TAG: u32 = 1 << 2;
pub const SM_ECC_UNIT_CBU: u32 = 1 << 3;
pub const SM_ECC_UNIT_ICACHE: u32 = 1 << 4;
pub const SM_ECC_UNIT_TPC_SUMMARY: u32 = 1 << 5;
/// Broadcast GPC ECC status registers (GCC L1.5 `_nv032487rm`, GPCMMU L1TLB `_nv032504rm`
/// use RESET = bit 30; GPCCS `_nv032497rm` uses RESET = bit 31).
const BCAST_GPC_ECC_BIT30_REGS: [u32; 2] = [0x0041_9044, 0x0041_8310];
const BCAST_GPCCS_ECC_STATUS: u32 = 0x0041_a678;
/// GP10x per-TPC SM error registers (`base + off`; one SM per TPC). Volta moved them to
/// `+0x730`/`+0x734` and put SM ECC status registers in this range: on GP10x `+0x64c` is
/// the warp ESR report mask (`0x17f`), not an ICACHE ECC status.
const GP10X_SM_HWW_WARP_ESR: u32 = 0x648;
const GP10X_SM_HWW_GLOBAL_ESR: u32 = 0x650;
/// Fatal GP10x global ESR bits: Volta's, and bit 5 (`BPT_PAUSE`). A shader `trap` raises only
/// that bit, with a zero warp ESR; with no debugger to resume the SM the kernel never ends, and
/// stock fails the channel (CUDA 719).
const GP10X_SM_HWW_GLOBAL_ESR_FATAL_MASK: u32 = SM_HWW_GLOBAL_ESR_FATAL_MASK | (1 << 5);
const BCAST_TPC_BASE: u32 = 0x0041_9800;
const PMC_BOOT_0: u32 = 0;
const PPWR_FALCON_IRQSTAT: u32 = 0x0010_a008;
const PPWR_FALCON_IRQSCLR: u32 = 0x0010_a004;
const THERM_INTR_0: u32 = 0x0002_0100;
const PFB_NISO_INTR: u32 = 0x0010_0a20;

/// GV100 Access Counter Notify Buffer (`0xc365`, `ACCESS_COUNTER_NOTIFY_BUFFER`) registers.
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_LO: u32 = 0x0010_0a00;
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_HI: u32 = 0x0010_0a04;
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_GET: u32 = 0x0010_0a08;
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_PUT: u32 = 0x0010_0a0c;
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_INFO: u32 = 0x0010_0a10;
pub const NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_CONFIG: u32 = 0x0010_0a14;

/// Access Counter Notify Buffer (`0xc365`) controller for hardware-assisted UVM page migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessCounterBuffer {
    pub phys_addr: u64,
    pub size_bytes: u32,
    pub enabled: bool,
    pub threshold: u16,
}

impl Default for AccessCounterBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AccessCounterBuffer {
    pub const fn new() -> Self {
        Self {
            phys_addr: 0,
            size_bytes: 0,
            enabled: false,
            threshold: 256,
        }
    }

    pub fn enable(
        &mut self,
        io: &mut impl RegisterIo,
        phys_addr: u64,
        size_bytes: u32,
        threshold: u16,
    ) -> Result<(), NvStatus> {
        if phys_addr == 0 || (phys_addr & 0xfff) != 0 || size_bytes < 4096 {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        io.write32(
            NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_LO,
            (phys_addr as u32) | 0x1, // EN=1
        )?;
        io.write32(
            NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_HI,
            (phys_addr >> 32) as u32,
        )?;
        io.write32(NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_GET, 0)?;
        io.write32(
            NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_CONFIG,
            u32::from(threshold) & 0x7fff,
        )?;
        self.phys_addr = phys_addr;
        self.size_bytes = size_bytes;
        self.threshold = threshold;
        self.enabled = true;
        Ok(())
    }

    pub fn disable(&mut self, io: &mut impl RegisterIo) -> Result<(), NvStatus> {
        io.write32(NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_LO, 0)?;
        self.enabled = false;
        Ok(())
    }

    pub fn read_put_get(&self, io: &mut impl RegisterIo) -> Result<(u32, u32), NvStatus> {
        let put = io.read32(NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_PUT)?;
        let get = io.read32(NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_GET)?;
        Ok((put, get))
    }

    pub fn advance_get(&self, io: &mut impl RegisterIo, new_get: u32) -> Result<(), NvStatus> {
        io.write32(NV_PFB_NISO_ACCESS_COUNTER_NOTIFY_BUFFER_GET, new_get)
    }
}

/// Summary of a cleared GV100 `NV_PGRAPH_EXCEPTION` (`0x400108`) event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PgraphExceptionSummary {
    /// Snapshot of `NV_PGRAPH_EXCEPTION` (`0x400108`) before clearing.
    pub exception: u32,
    /// Compact GPC/TPC detail when `PGRAPH_EX_GPC` was set:
    /// `(gpc << 28) | (tpc << 24) | ((g_esr & 0xff) << 16) | (lrf_st & 0xffff)` on Volta;
    /// `(gpc << 28) | (tpc << 24)` on GP10x (no SM ECC status is read there), of the first TPC
    /// with fatal evidence, else of the first TPC with an exception.
    pub gpc_detail: u32,
    /// SM `HWW_WARP_ESR` captured on a faulting TPC (non-zero error code in bits 15:0): the
    /// SM0/SM1 code `& 0xffff` on Volta, the whole register (`+0x648`) on GP10x, where it is the
    /// first non-zero one and can come from a later TPC than `gpc_detail` names.
    pub warp_esr: u32,
    /// Non-zero SM0/SM1 `HWW_GLOBAL_ESR` (`base + 0x734`/`0x7b4`, `_nv032293rm`) or
    /// TPC `SM_HWW_GLOBAL_ESR` (`base + 0x614`) bits observed before clearing.
    pub sm_global_esr: u32,
    /// Snapshot of `NV_PGRAPH_PRI_FECS_CURRENT_CTX` (`0x409b00`) before clearing.
    pub current_ctx: u32,
    /// Non-zero fatal SM0/SM1 `HWW_GLOBAL_ESR` bits (`MULTIPLE_WARP_ERRORS | ERROR_IN_TRAP`)
    /// captured on a faulting TPC (strictly excludes TPC summary `+0x614` bits).
    pub sm_global_esr_fatal: u32,
    /// Non-zero bitmask of SM SRAM units on a faulting TPC that reported uncorrectable ECC
    /// errors (`SM_ECC_UNIT_*`).
    pub sm_ecc_uncorrected: u32,
    /// `true` when `gpc_detail` was populated from a TPC with `tpc_ex != 0`.
    pub gpc_detail_valid: bool,
    /// `true` when `gpc_detail` came from a TPC carrying fatal evidence (uncorrectable SM ECC,
    /// non-zero warp ESR, or fatal SM global ESR).
    pub gpc_detail_fatal: bool,
}

/// Updates `(detail, valid, fatal)` with a candidate TPC detail without using `0`
/// (legitimate GPC 0 / TPC 0) as an unset sentinel: selects the first fatal detail,
/// else the first valid detail.
#[inline]
fn merge_gpc_detail_fields(
    detail: &mut u32,
    valid: &mut bool,
    fatal: &mut bool,
    cand_detail: u32,
    cand_fatal: bool,
) {
    if !*fatal && (cand_fatal || !*valid) {
        *detail = cand_detail;
        *valid = true;
        *fatal = cand_fatal;
    }
}

/// Merges a candidate `summary` GPC/TPC detail into an aggregated `(detail, valid, fatal)`
/// state without using `0` (legitimate GPC 0 / TPC 0) as an unset sentinel.
///
/// Ignores summaries with `gpc_detail_valid == false`; otherwise selects the first fatal
/// detail, else the first valid detail.
#[inline]
pub fn merge_gpc_detail(
    detail: &mut u32,
    valid: &mut bool,
    fatal: &mut bool,
    summary: &PgraphExceptionSummary,
) {
    if !summary.gpc_detail_valid {
        return;
    }
    merge_gpc_detail_fields(
        detail,
        valid,
        fatal,
        summary.gpc_detail,
        summary.gpc_detail_fatal,
    );
}

impl PgraphExceptionSummary {
    /// Returns the fatal NVIDIA Xid code for this PGRAPH exception:
    /// - `Xid 48` (`DOUBLE_BIT_ECC`) when any TPC SM SRAM unit reported an uncorrectable ECC
    ///   error (LRF, L1_DATA, L1_TAG, CBU, ICACHE, or TPC SM ECC uncorrected summary bit 5);
    /// - `Xid 13` (`GR_EXCEPTION`) for non-GPC unit HWW faults, SM warp exceptions, or fatal
    ///   SM0/SM1 `HWW_GLOBAL_ESR` bits (`MULTIPLE_WARP_ERRORS | ERROR_IN_TRAP`);
    /// - `None` for benign/correctable exceptions (e.g. corrected SM/GPC/FECS ECC SBEs).
    pub const fn fatal_xid_code(self) -> Option<u32> {
        if self.exception == u32::MAX {
            return None;
        }
        if self.sm_ecc_uncorrected != 0 {
            Some(crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC)
        } else if (self.exception & PGRAPH_EX_NON_GPC_HWW_MASK) != 0
            || (self.warp_esr & 0x0000_ffff) != 0
            || self.sm_global_esr_fatal != 0
        {
            Some(crate::gpu::rc_recovery::xid::GR_EXCEPTION)
        } else {
            None
        }
    }

    /// Decodes the 4 KiB-aligned faulting channel instance-block address from
    /// `NV_PGRAPH_PRI_FECS_CURRENT_CTX` (`bit 31 = VALID`, `bits 27:0 = inst_ptr >> 12`).
    pub const fn faulting_inst_ptr(self) -> Option<u64> {
        if self.current_ctx == u32::MAX || (self.current_ctx & 0x8000_0000) == 0 {
            return None;
        }
        let ptr = self.current_ctx & 0x0fff_ffff;
        if ptr == 0 {
            None
        } else {
            Some((ptr as u64) << 12)
        }
    }
}

fn rmw_hww_reset_bit30(io: &mut impl RegisterIo, reg: u32) -> Result<(), NvStatus> {
    let v = io.read32(reg)?;
    if v != u32::MAX {
        io.write32(reg, v | PGRAPH_HWW_RESET_BIT30)?;
    }
    Ok(())
}

/// Phase-distinguished error returned by [`clear_pgraph_exceptions_capturing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PgraphClearPhaseError {
    /// Snapshot capture was incomplete (`PGRAPH_EXCEPTION` or a required context/ESR
    /// read failed or returned `0xffff_ffff`); no destructive ESR clear writes ran.
    CaptureFailed(NvStatus),
    /// Snapshot capture completed cleanly (and `out` is authoritative), but a subsequent
    /// ESR clear/reset register operation failed.
    CleanupFailed(NvStatus),
}

impl PgraphClearPhaseError {
    #[inline]
    pub const fn status(self) -> NvStatus {
        match self {
            Self::CaptureFailed(s) | Self::CleanupFailed(s) => s,
        }
    }
}

/// Variant of [`clear_pgraph_exceptions`] that writes the captured exception summary
/// into `out` BEFORE issuing any fallible register clear writes, so callers still receive
/// the fatal context/ESR snapshot even if a later clear write returns an I/O error.
#[inline(never)]
pub fn clear_pgraph_exceptions_into(
    io: &mut impl RegisterIo,
    force_all: bool,
    out: &mut PgraphExceptionSummary,
) -> Result<(), NvStatus> {
    clear_pgraph_exceptions_impl(io, force_all, !force_all, false, out)
        .map_err(PgraphClearPhaseError::status)
}

/// Strict-capture PGRAPH exception sweep that separates snapshot capture errors
/// ([`PgraphClearPhaseError::CaptureFailed`]) from post-snapshot ESR cleanup errors
/// ([`PgraphClearPhaseError::CleanupFailed`]).
///
/// When `force_all` is true, sticky ESRs are swept unconditionally after the snapshot
/// reads complete cleanly; if `PGRAPH_EXCEPTION` or any required snapshot register fails
/// to read or returns `0xffff_ffff`, returns `CaptureFailed` without zeroing any ESRs.
#[inline(never)]
pub fn clear_pgraph_exceptions_capturing(
    io: &mut impl RegisterIo,
    force_all: bool,
    out: &mut PgraphExceptionSummary,
) -> Result<(), PgraphClearPhaseError> {
    clear_pgraph_exceptions_impl(io, force_all, true, true, out)
}

/// Reads a required context/identity snapshot register. In `strict_capture` mode, an I/O
/// error or PCIe bus-error all-ones word (`0xffff_ffff`) aborts with `CaptureFailed` before
/// any destructive ESR clears run.
fn read_required_snapshot_reg(
    io: &mut impl RegisterIo,
    reg: u32,
    strict_capture: bool,
) -> Result<u32, PgraphClearPhaseError> {
    if !strict_capture {
        let v = io.read32(reg).unwrap_or(0);
        return Ok(if v == u32::MAX { 0 } else { v });
    }
    let v = io
        .read32(reg)
        .map_err(PgraphClearPhaseError::CaptureFailed)?;
    if v == u32::MAX {
        return Err(PgraphClearPhaseError::CaptureFailed(NvStatus(0x0000_0065)));
    }
    Ok(v)
}

/// Reads an optional fault-classification/diagnostic register. I/O errors and bus-error
/// all-ones words (`0xffff_ffff`) map to `0` so auxiliary SM ECC/global-ESR sampling never
/// turns a usable snapshot into `CaptureFailed` or suppresses GR0 reset eligibility.
fn read_optional_snapshot_reg(io: &mut impl RegisterIo, reg: u32) -> u32 {
    let v = io.read32(reg).unwrap_or(0);
    if v == u32::MAX {
        0
    } else {
        v
    }
}

const fn is_pri_error(value: u32) -> bool {
    value >> 16 == 0xbadf
}

fn clear_pgraph_exceptions_impl(
    io: &mut impl RegisterIo,
    force_all: bool,
    strict_capture: bool,
    reject_all_ones_summary: bool,
    out: &mut PgraphExceptionSummary,
) -> Result<(), PgraphClearPhaseError> {
    *out = PgraphExceptionSummary::default();
    let ex = if !strict_capture {
        // In tolerant forced cleanup (no follow-up capture), every exception source
        // register is cleared unconditionally regardless of the summary word; do not
        // let a failed summary read abort the forced clears.
        io.read32(PGRAPH_EXCEPTION).unwrap_or(0)
    } else {
        io.read32(PGRAPH_EXCEPTION)
            .map_err(PgraphClearPhaseError::CaptureFailed)?
    };
    if strict_capture && ex == u32::MAX {
        out.exception = u32::MAX;
        return if reject_all_ones_summary {
            Err(PgraphClearPhaseError::CaptureFailed(NvStatus(0x0000_0065)))
        } else {
            Ok(())
        };
    }
    out.exception = if ex == u32::MAX { 0 } else { ex };
    if ex != 0 && ex != u32::MAX {
        out.current_ctx = read_required_snapshot_reg(io, FECS_CURRENT_CTX, strict_capture)?;
    }
    let eff = if force_all { u32::MAX } else { ex };
    let gp10x = (eff & PGRAPH_EX_GPC) != 0
        && crate::gpu::chip_arch::BootId::decode(io.read32(PMC_BOOT_0).unwrap_or(0), 0).is_gp10x();

    if ex != u32::MAX && (ex & PGRAPH_EX_GPC) != 0 {
        let gpc_mask = read_required_snapshot_reg(io, PGRAPH_EXCEPTION1, strict_capture)?;
        if gpc_mask != 0 {
            let mut rem = gpc_mask & 0x3f;
            while rem != 0 {
                let gpc = rem.trailing_zeros();
                rem &= !(1u32 << gpc);
                for tpc in 0..7u32 {
                    let base = 0x0050_4000 + gpc * 0x8000 + tpc * 0x800;
                    // Once any fatal fault (non-GPC HWW, SM ECC DBE, warp ESR, or fatal
                    // SM global ESR) has already been captured, scanning later TPCs is
                    // purely optional refinement and must never turn a usable fatal
                    // snapshot into CaptureFailed.
                    let strict_tpc = strict_capture && out.fatal_xid_code().is_none();
                    let tpc_ex = read_required_snapshot_reg(io, base + 0x508, strict_tpc)?;
                    if tpc_ex != 0 && gp10x {
                        let warp = read_required_snapshot_reg(
                            io,
                            base + GP10X_SM_HWW_WARP_ESR,
                            strict_tpc,
                        )?;
                        let global = read_optional_snapshot_reg(io, base + GP10X_SM_HWW_GLOBAL_ESR);
                        // After an MMU fault the SM can answer with a PRI error (`0xbadf1300`).
                        let warp = if is_pri_error(warp) { 0 } else { warp };
                        let global = if is_pri_error(global) { 0 } else { global };
                        let detail = ((gpc & 0xf) << 28) | ((tpc & 0xf) << 24);
                        let fatal_here = (warp & 0xffff) != 0
                            || (global & GP10X_SM_HWW_GLOBAL_ESR_FATAL_MASK) != 0;
                        merge_gpc_detail_fields(
                            &mut out.gpc_detail,
                            &mut out.gpc_detail_valid,
                            &mut out.gpc_detail_fatal,
                            detail,
                            fatal_here,
                        );
                        // The first non-zero warp ESR, also when an earlier TPC's fatal global
                        // ESR named the detail.
                        if (warp & 0xffff) != 0 && out.warp_esr == 0 {
                            out.warp_esr = warp;
                        }
                        out.sm_global_esr |= global;
                        out.sm_global_esr_fatal |= global & GP10X_SM_HWW_GLOBAL_ESR_FATAL_MASK;
                    } else if tpc_ex != 0 {
                        let lrf_st = read_optional_snapshot_reg(io, base + 0x358);
                        let l1_data_st = read_optional_snapshot_reg(io, base + 0x36c);
                        let g_esr = read_optional_snapshot_reg(io, base + 0x614);
                        let l1_tag_st = read_optional_snapshot_reg(io, base + 0x624);
                        let cbu_st = read_optional_snapshot_reg(io, base + 0x638);
                        let icache_st = read_optional_snapshot_reg(io, base + 0x64c);
                        let detail = ((gpc & 0xf) << 28)
                            | ((tpc & 0xf) << 24)
                            | ((g_esr & 0xff) << 16)
                            | (lrf_st & 0xffff);
                        merge_gpc_detail_fields(
                            &mut out.gpc_detail,
                            &mut out.gpc_detail_valid,
                            &mut out.gpc_detail_fatal,
                            detail,
                            false,
                        );
                        let mut uncorr = 0u32;
                        if (lrf_st & SM_LRF_ECC_UNCORRECTED_MASK) != 0 {
                            uncorr |= SM_ECC_UNIT_LRF;
                        }
                        if (l1_data_st & SM_L1_DATA_ECC_UNCORRECTED_MASK) != 0 {
                            uncorr |= SM_ECC_UNIT_L1_DATA;
                        }
                        if (l1_tag_st & SM_L1_TAG_ECC_UNCORRECTED_MASK) != 0 {
                            uncorr |= SM_ECC_UNIT_L1_TAG;
                        }
                        if (cbu_st & SM_CBU_ECC_UNCORRECTED_MASK) != 0 {
                            uncorr |= SM_ECC_UNIT_CBU;
                        }
                        if (icache_st & SM_ICACHE_ECC_UNCORRECTED_MASK) != 0 {
                            uncorr |= SM_ECC_UNIT_ICACHE;
                        }
                        if (g_esr & TPC_SM_ECC_UNCORRECTED_BIT) != 0 {
                            uncorr |= SM_ECC_UNIT_TPC_SUMMARY;
                        }
                        if uncorr != 0 {
                            merge_gpc_detail_fields(
                                &mut out.gpc_detail,
                                &mut out.gpc_detail_valid,
                                &mut out.gpc_detail_fatal,
                                detail,
                                true,
                            );
                            out.sm_ecc_uncorrected |= uncorr;
                        }
                        // Re-evaluate after uncorrectable SM ECC capture so same-TPC warp
                        // reads also stay tolerant once fatal Xid 48 evidence is present.
                        let strict_warp = strict_capture && out.fatal_xid_code().is_none();
                        let sm0_warp = read_required_snapshot_reg(io, base + 0x730, strict_warp)?;
                        let sm1_warp = read_required_snapshot_reg(io, base + 0x7b0, strict_warp)?;
                        let w0 = sm0_warp & 0x0000_ffff;
                        let w1 = sm1_warp & 0x0000_ffff;
                        let w = if w0 != 0 { w0 } else { w1 };
                        if w != 0 {
                            if out.warp_esr == 0 {
                                out.warp_esr = w;
                            }
                            merge_gpc_detail_fields(
                                &mut out.gpc_detail,
                                &mut out.gpc_detail_valid,
                                &mut out.gpc_detail_fatal,
                                detail,
                                true,
                            );
                        }
                        let sm0_global = read_optional_snapshot_reg(io, base + 0x734);
                        let sm1_global = read_optional_snapshot_reg(io, base + 0x7b4);
                        out.sm_global_esr |= sm0_global | sm1_global | g_esr;
                        let g_fatal = (sm0_global | sm1_global) & SM_HWW_GLOBAL_ESR_FATAL_MASK;
                        if g_fatal != 0 {
                            merge_gpc_detail_fields(
                                &mut out.gpc_detail,
                                &mut out.gpc_detail_valid,
                                &mut out.gpc_detail_fatal,
                                detail,
                                true,
                            );
                            out.sm_global_esr_fatal |= g_fatal;
                        }
                    }
                }
            }
        }
    }

    // Non-GPC PGRAPH HWW ESRs (`_nv032271rm` + `_nv032267rm`, bit 30 = RESET).
    const UNIT_ESRS: [(u32, u32); 8] = [
        (PGRAPH_EX_FE, 0x0040_4000),
        (PGRAPH_EX_MEMFMT, 0x0040_4600),
        (PGRAPH_EX_PD, 0x0040_6018),
        (PGRAPH_EX_SCC, 0x0040_8030),
        (PGRAPH_EX_DS, 0x0040_5840),
        (PGRAPH_EX_MME, 0x0040_4490),
        (PGRAPH_EX_SKED, 0x0040_7020),
        (PGRAPH_EX_FE_DEBUG, 0x0040_a790),
    ];
    for (bit, reg) in UNIT_ESRS {
        if (eff & bit) != 0 {
            rmw_hww_reset_bit30(io, reg).map_err(PgraphClearPhaseError::CleanupFailed)?;
        }
    }

    // FECS Falcon ECC status (`_nv032018rm`, bit 31 = RESET).
    if force_all {
        io.write32(FECS_ECC_STATUS, PGRAPH_ECC_RESET_BIT31)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;
    } else {
        let fecs_ecc = io
            .read32(FECS_ECC_STATUS)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;
        if fecs_ecc != 0 && fecs_ecc != u32::MAX {
            io.write32(FECS_ECC_STATUS, PGRAPH_ECC_RESET_BIT31)
                .map_err(PgraphClearPhaseError::CleanupFailed)?;
        }
    }

    if (eff & PGRAPH_EX_GPC) != 0 {
        // Broadcast TPC SM ECC status registers (LRF, L1_DATA, L1_TAG, CBU, ICACHE). GP10x
        // has other SM registers at these offsets.
        if !gp10x {
            for reg in BCAST_SM_ECC_STATUS_REGS {
                io.write32(reg, PGRAPH_HWW_RESET_BIT30)
                    .map_err(PgraphClearPhaseError::CleanupFailed)?;
            }
        }
        // Broadcast GPC ECC status registers (GCC L1.5, GPCMMU L1TLB, GPCCS).
        for reg in BCAST_GPC_ECC_BIT30_REGS {
            io.write32(reg, PGRAPH_HWW_RESET_BIT30)
                .map_err(PgraphClearPhaseError::CleanupFailed)?;
        }
        io.write32(BCAST_GPCCS_ECC_STATUS, PGRAPH_ECC_RESET_BIT31)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;

        // Broadcast TPC (`0x419800`): SM0/SM1 HWW warp & global ESRs + TPC SM global ESR
        // (`_nv032293rm`) and TPC TEX/PE HWW ESR (`_nv032405rm`).
        const GP10X_SM: &[(u32, u32)] = &[
            (BCAST_TPC_BASE + GP10X_SM_HWW_WARP_ESR, 0),
            (BCAST_TPC_BASE + GP10X_SM_HWW_GLOBAL_ESR, u32::MAX),
        ];
        const GV100_SM: &[(u32, u32)] = &[
            (0x0041_9f30, 0),
            (0x0041_9fb0, 0),
            (0x0041_9f34, u32::MAX),
            (0x0041_9fb4, u32::MAX),
            (0x0041_9e14, u32::MAX),
        ];
        for &(reg, value) in if gp10x { GP10X_SM } else { GV100_SM } {
            io.write32(reg, value)
                .map_err(PgraphClearPhaseError::CleanupFailed)?;
        }
        io.write32(0x0041_9c30, 0x403f_0000)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;

        // Broadcast GPC HWW ESRs (`_nv032269rm` / `gr_load_sequence::unit_enables`).
        for reg in [0x0041_8900u32, 0x0041_8824, 0x0041_9028, 0x0041_8420] {
            rmw_hww_reset_bit30(io, reg).map_err(PgraphClearPhaseError::CleanupFailed)?;
        }
    }

    if (eff & PGRAPH_EX_BE) != 0 {
        // Broadcast BE/ROP HWW ESRs (`gr_load_sequence::ltc_enables` / `_nv032247rm`).
        io.write32(0x0040_8944, PGRAPH_HWW_RESET_BIT30)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;
        io.write32(0x0040_8870, PGRAPH_HWW_RESET_BIT30)
            .map_err(PgraphClearPhaseError::CleanupFailed)?;
    }

    Ok(())
}

/// Clears GV100 PGRAPH HWW and SM/GPC/FECS ECC exception status registers matching
/// stock 580.196.07 (`_nv032271rm`, `_nv032269rm`, `_nv032267rm`, `_nv032293rm`,
/// `_nv032405rm`, `_nv032041rm`/`_nv032035rm`/`_nv032038rm`/`_nv032024rm`/`_nv032032rm`,
/// `_nv032487rm`/`_nv032504rm`/`_nv032497rm`, `_nv032018rm`) so level-triggered
/// `NV_PGRAPH_INTR` bit 21 (`0x0020_0000`) deasserts cleanly.
///
/// When `force_all` is `true` (RC fault recovery), clears all FE/MEMFMT/SKED/GPC/TPC
/// exception status registers unconditionally even if `NV_PGRAPH_EXCEPTION` reads 0.
#[inline(never)]
pub fn clear_pgraph_exceptions(
    io: &mut impl RegisterIo,
    force_all: bool,
) -> Result<PgraphExceptionSummary, NvStatus> {
    let mut summary = PgraphExceptionSummary::default();
    clear_pgraph_exceptions_into(io, force_all, &mut summary)?;
    Ok(summary)
}

/// Sink receiving fatal PGRAPH exceptions cleared during an IRQ service pass.
/// `drain_pgraph_intr` checks [`Self::can_accept`] BEFORE clearing a hardware
/// `PGRAPH_INTR_EXCEPTION` so a full collector leaves the fault pending in hardware
/// for the immediate next IRQ pass rather than dropping a cleared fault.
pub trait FatalFaultSink {
    fn can_accept(&mut self) -> bool;
    fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32);
}

impl FatalFaultSink for () {
    fn can_accept(&mut self) -> bool {
        true
    }
    fn record(&mut self, _summary: PgraphExceptionSummary, _xid_code: u32) {}
}

pub const PFIFO_INTR_BIND_ERROR: u32 = 0x0000_252c;
pub const PFIFO_INTR_SCHED_ERROR: u32 = 0x0000_254c;
pub const PFIFO_INTR_CHSW_ERROR: u32 = 0x0000_256c;
/// `NV_PFIFO_INTR_LB_ERROR` (`0x258c`, GV100 `dev_fifo.h`).
pub const PFIFO_INTR_LB_ERROR: u32 = 0x0000_258c;
pub const PFIFO_INTR_FB_FLUSH_TIMEOUT: u32 = PFIFO_INTR_LB_ERROR;
/// `NV_PFIFO_INTR_PBDMA_ID` (`0x25a0`, `_nv028215rm`): bit `i` = PBDMA `i` pending (`0..14`).
pub const PFIFO_INTR_PBDMA_ID: u32 = 0x0000_25a0;
/// `NV_PFIFO_INTR_0_PBDMA_INTR` (bit 29, level-triggered from `NV_PPBDMA_INTR_0/1`).
pub const PFIFO_INTR_0_PBDMA_INTR: u32 = 0x2000_0000;
/// `NV_PFIFO_INTR_0_RUNLIST_EVENT` (bit 30, level-triggered from `NV_PFIFO_INTR_RUNLIST`).
pub const PFIFO_INTR_0_RUNLIST_EVENT: u32 = 0x4000_0000;
/// `NV_PPBDMA_INTR_0(0)` (`0x040108`, stride `0x2000`, `_nv027911rm` / `_nv028348rm`).
pub const PPBDMA_INTR_0_BASE: u32 = 0x0004_0108;
/// `NV_PPBDMA_INTR_0_DEVICE` (bit 23): SW-class method dispatch (non-fatal; handled as SW method).
pub const PPBDMA_INTR_0_DEVICE: u32 = 0x0080_0000;
/// `NV_PPBDMA_INTR_0_CLEAR_FAULTED_ERROR` (bit 20, GV100). On Pascal the bit is `XBARCONNECT`.
const PPBDMA_INTR_0_CLEAR_FAULTED_ERROR: u32 = 0x0010_0000;
/// `NV_PPBDMA_INTR_0_METHOD` (bit 21) and `NV_PPBDMA_INTR_0_SEMAPHORE` (bit 25): the host cannot
/// execute the method in slot 0.
const PPBDMA_INTR_0_METHOD_OR_SEMAPHORE: u32 = 0x0220_0000;
/// `NV_PPBDMA_METHOD0(0)` (`0x0400c0`, stride `0x2000`). `NV_PPBDMA_DATA0` follows it.
const PPBDMA_METHOD0_BASE: u32 = 0x0004_00c0;
/// A valid host NOP: the word that stock writes over a method that failed (`_nv027740rm`).
const PPBDMA_METHOD_NOP: u32 = 0x8040_0008;
/// `NV_PPBDMA_CHANNEL(0)` (`0x040120`, stride `0x2000`, GV100 `dev_pbdma.ref`): bits `11:0` = active `CHID`.
pub const PPBDMA_CHANNEL_BASE: u32 = 0x0004_0120;
/// `NV_PPBDMA_INTR_1(0)` (`0x040148`, stride `0x2000`).
pub const PPBDMA_INTR_1_BASE: u32 = 0x0004_0148;
pub const PPBDMA_STRIDE: u32 = 0x2000;
/// `NV_PFIFO_PBDMA_STATUS_INST(0)` (`0x2790`, stride `4`, GV100 `dev_fifo.ref`):
/// bit 31 = `VALID`, bits `29:28` = `TARGET`, bits `27:0` = `inst_ptr >> 12`.
pub const PFIFO_PBDMA_STATUS_INST_BASE: u32 = 0x0000_2790;
/// `NV_PFIFO_PBDMA_STATUS(0)` (`0x3080`, stride `4`, GV100 `dev_fifo.ref`):
/// bits `15:13` = `CHAN_STATUS`, bit 12 = `ID_TYPE` (`0` = CHID, `1` = TSGID), bits `11:0` = `ID`.
pub const PFIFO_PBDMA_STATUS_BASE: u32 = 0x0000_3080;
/// `NV_PCCSR_CHANNEL_INST(0)` (`0x800000`, stride `8`, GV100 CCSR):
/// bit 31 = `BIND`, bits `29:28` = `TARGET`, bits `27:0` = `inst_ptr >> 12`.
pub const PCCSR_CHANNEL_INST_BASE: u32 = 0x0080_0000;
/// GV100 PBDMA count (`NV_PFIFO_INTR_PBDMA_ID_STATUS__SIZE_1 = 14`).
pub const GV100_PBDMA_COUNT: u32 = 14;
/// `_nv028072rm`: `NV_PFIFO_INTR_SCHED_ERROR_CODE_CTXSW_TIMEOUT` (`0x0a`).
pub const PFIFO_SCHED_ERROR_CTXSW_TIMEOUT: u32 = 0x0a;
/// NVIDIA Xid 8 (`ROBUST_CHANNEL_FIFO_ERROR_IDLE_TIMEOUT` / `CTXSW_TIMEOUT`).
pub const XID_FIFO_CTXSW_TIMEOUT: u32 = 8;
/// `NV_PFIFO_ENGINE_STATUS__SIZE_1`.
const GV100_ENGINE_STATUS_COUNT: usize = 15;

/// `ID_TYPE:ID` (`ID_TYPE` 1 = TSGID) of the context that a context switch waits for, from an
/// `NV_PFIFO_ENGINE_STATUS` word (GV100 `dev_fifo.ref`: `CTX_STATUS` in bits `15:13`): the
/// incoming one of `CTXSW_LOAD` (5), the outgoing one of `CTXSW_SAVE` (6) and of `CTXSW_SWITCH` (7,
/// "engine save hasn't started yet"). `None` when the engine is not in a context switch.
const fn switching_context(status: u32) -> Option<u32> {
    match (status >> 13) & 7 {
        5 => Some((status >> 16) & 0x1fff),
        6 | 7 => Some(status & 0x1fff),
        _ => None,
    }
}

/// Returns `true` when the graphics engine stays in one context switch that waits for group `tsg`
/// for a whole `window_ns`, from the first pass over the engine status words to a pass taken after
/// the window, and no other engine stays in a switch that waits for another context.
///
/// A word of another engine that cannot be read says nothing. One readable word that is not in the
/// same switch is enough to know that the engine is not stuck, also when other reads fail; an engine
/// whose word is never readable can be the stuck one, so the answer is `false`.
///
/// `NV_PFIFO_INTR_SCHED_ERROR` does not say which engine timed out. A healthy engine is often in a
/// switch too, but its status word moves on. The graphics engine is word 0.
///
/// The window starts after the first pass, so a delay before it (a descheduled worker) cannot
/// shorten it: the first and the confirming pass are always a full window apart. `now` returns
/// nanoseconds, `sleep` delays one tick.
pub fn gr_switch_is_stuck_on(
    tsg: u32,
    mut read: impl FnMut(u32) -> Option<u32>,
    mut now: impl FnMut() -> u64,
    window_ns: u64,
    mut sleep: impl FnMut(),
) -> bool {
    // The word of each engine that has been in the same switch in every pass that could read it,
    // else 0. `UNREAD` until it is read; status words are kept without bits 31:29.
    const UNREAD: u32 = u32::MAX;
    let mut held = [UNREAD; GV100_ENGINE_STATUS_COUNT];
    let on_group = |status| status != UNREAD && switching_context(status) == Some(0x1000 | tsg);
    // `false` as soon as graphics is in no switch or waits for another group: the words of the
    // other engines can't change that answer, and are not read.
    let mut pass = |held: &mut [u32; GV100_ENGINE_STATUS_COUNT]| -> bool {
        for (engine, held) in held.iter_mut().enumerate() {
            // Bits 31:29 (engine busy, faulted, reload) can change in one and the same switch.
            match read(crate::fifo::load::ENGINE_STATUS + 8 * engine as u32) {
                Some(word) => {
                    let status = word & 0x1fff_ffff;
                    let same = *held == UNREAD || *held == status;
                    *held = if same && switching_context(status).is_some() {
                        status
                    } else {
                        0
                    };
                }
                None if engine == 0 => return false,
                None => {}
            }
            if engine == 0 && !on_group(*held) {
                return false;
            }
        }
        true
    };
    // Set after the first pass: the window starts there, not when the check was entered.
    let mut deadline = None;
    loop {
        if !pass(&mut held) {
            return false;
        }
        let time = now();
        let deadline = *deadline.get_or_insert_with(|| time.saturating_add(window_ns));
        if time >= deadline {
            // One more pass, after the window, confirms the words of the passes before it.
            return pass(&mut held)
                && held
                    .iter()
                    .all(|&status| switching_context(status).is_none() || on_group(status));
        }
        sleep();
    }
}
/// NVIDIA Xid 32 (`ROBUST_CHANNEL_PBDMA_ERROR`).
pub const XID_PBDMA_ERROR: u32 = 32;

/// GV100 non-replayable HUB MMU fault PRI registers (`580.196.07` `_nv040892rm`,
/// `_nv040901rm`, `_nv040898rm`, `_nv040904rm`, `_nv040998rm`).
pub const MMU_FAULT_ADDR_LO: u32 = 0x0010_0e4c;
pub const MMU_FAULT_ADDR_HI: u32 = 0x0010_0e50;
pub const MMU_FAULT_INST_LO: u32 = 0x0010_0e54;
pub const MMU_FAULT_INST_HI: u32 = 0x0010_0e58;
pub const MMU_FAULT_INFO: u32 = 0x0010_0e5c;
pub const MMU_FAULT_STATUS: u32 = 0x0010_0e60;
pub const MMU_FAULT_STATUS_VALID: u32 = 0x8000_0000;

/// Decoded GV100 non-replayable HUB MMU fault latched in `0x100e4c..0x100e60`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NonReplayableMmuFault {
    pub fault_va: u64,
    pub inst_ptr: u64,
    pub fault_info: u32,
    pub fault_status: u32,
}

/// Peeks a latched GV100 non-replayable HUB MMU fault (`0x100e60` bit 31 `VALID`,
/// `_nv040904rm`/`_nv040998rm`) without clearing `VALID`, validating that neither instance
/// pointer half nor the full snapshot read back as a PCI bus-error all-ones value.
pub fn peek_non_replayable_mmu_fault(
    io: &mut impl RegisterIo,
) -> Result<Option<NonReplayableMmuFault>, NvStatus> {
    let fstat = io.read32(MMU_FAULT_STATUS)?;
    if fstat == u32::MAX || (fstat & MMU_FAULT_STATUS_VALID) == 0 {
        return Ok(None);
    }
    let addr_lo = io.read32(MMU_FAULT_ADDR_LO)?;
    let addr_hi = io.read32(MMU_FAULT_ADDR_HI)?;
    let inst_lo = io.read32(MMU_FAULT_INST_LO)?;
    let inst_hi = io.read32(MMU_FAULT_INST_HI)?;
    let fault_info = io.read32(MMU_FAULT_INFO)?;
    // On GV100, MMU_FAULT_INST_LO has reserved zero low bits and MMU_FAULT_INST_HI is 20-bit,
    // so an all-ones read in either instance half indicates an unreadable/bus-error snapshot.
    if inst_lo == u32::MAX
        || inst_hi == u32::MAX
        || (addr_lo == u32::MAX && addr_hi == u32::MAX && fault_info == u32::MAX)
    {
        return Err(NvStatus(0x0000_0065));
    }
    let fault_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo & !0xfff);
    let inst_ptr = (u64::from(inst_hi) << 32) | u64::from(inst_lo & !0xfff);
    Ok(Some(NonReplayableMmuFault {
        fault_va,
        inst_ptr,
        fault_info,
        fault_status: fstat,
    }))
}

/// W1C-clears `MMU_FAULT_STATUS.VALID` (`0x100e60` bit 31) after recovery has accepted the
/// peeked non-replayable fault.
pub fn ack_non_replayable_mmu_fault(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    io.write32(MMU_FAULT_STATUS, MMU_FAULT_STATUS_VALID)
}

/// Polls and W1C-clears a latched GV100 non-replayable HUB MMU fault (`0x100e4c..0x100e60`).
pub fn poll_non_replayable_mmu_fault(
    io: &mut impl RegisterIo,
) -> Result<Option<NonReplayableMmuFault>, NvStatus> {
    let Some(fault) = peek_non_replayable_mmu_fault(io)? else {
        return Ok(None);
    };
    ack_non_replayable_mmu_fault(io)?;
    Ok(Some(fault))
}

/// Result of one storm-guarded top/bottom IRQ service pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceOutcome {
    pub pfifo_serviced: u32,
    pub pfifo_bind_error: u32,
    pub pfifo_sched_error: u32,
    pub pfifo_chsw_error: u32,
    pub pfifo_lb_error: u32,
    pub pbdma_id_mask: u32,
    pub pbdma_intr0: u32,
    pub pbdma_intr1: u32,
    pub pgraph_serviced: u32,
    pub sw_methods_serviced: u32,
    /// A drain stopped before observing zero or acknowledged an unhandled trap.
    pub pgraph_incomplete: bool,
    pub pgraph_exception: u32,
    pub pgraph_exception_detail: u32,
    /// `true` when `pgraph_exception_detail` was populated from a TPC exception summary.
    pub pgraph_exception_detail_valid: bool,
    /// `true` when `pgraph_exception_detail` came from a pass with fatal TPC evidence.
    pub pgraph_exception_detail_fatal: bool,
    pub pgraph_warp_esr: u32,
    pub pgraph_sm_global_esr: u32,
    pub fatal_xid: u32,
    pub fatal_inst_ptr: u64,
    pub stuck_mask: u32,
    pub rearmed_mask: u32,
}

impl ServiceOutcome {
    /// Keep the bringup note for abnormal or mixed interrupts. A completed
    /// software method alone is routine and would log at info level on every IRQ.
    pub fn should_note_irq_serviced(&self, succeeded: bool) -> bool {
        if self.pgraph_serviced == 0 && self.sw_methods_serviced == 0 {
            return false;
        }
        !succeeded
            || self.pgraph_serviced != PGRAPH_INTR_SW_METHOD
            || self.sw_methods_serviced == 0
            || self.pgraph_incomplete
            || self.pfifo_serviced != 0
            // A retry can retain detail from before the PFIFO acknowledgement
            // even if the next pass sees only the software method.
            || self.pfifo_bind_error != 0
            || self.pfifo_sched_error != 0
            || self.pfifo_chsw_error != 0
            || self.pfifo_lb_error != 0
            || self.pbdma_id_mask != 0
            || self.pbdma_intr0 != 0
            || self.pbdma_intr1 != 0
            || self.pgraph_exception != 0
            || self.pgraph_sm_global_esr != 0
            || self.fatal_xid != 0
            || self.stuck_mask != 0
    }
}

/// Resolves the faulting channel's instance-block descriptor (`bit 31 = VALID`,
/// `bits 27:0 = inst_ptr >> 12`, matching `FECS_CURRENT_CTX` / `NV_PFIFO_PBDMA_STATUS_INST`)
/// for GV100 PBDMA `p` (`0..14`) while its stalling interrupt is still pending.
///
/// Primary source: `NV_PFIFO_PBDMA_STATUS_INST(p)` (`0x2790 + p * 4`, GV100 `dev_fifo.ref`).
/// Fallback: when `STATUS_INST` is invalid (`VALID == 0`) but `NV_PFIFO_PBDMA_STATUS(p)`
/// (`0x3080 + p * 4`) reports a loaded/switching channel (`CHAN_STATUS != 0`), resolve `CHID`
/// from `STATUS.ID` / `STATUS.NEXT_ID` (when `ID_TYPE == CHID`) or `NV_PPBDMA_CHANNEL(p)`
/// (`0x40120 + p * 0x2000`, when `ID_TYPE == TSGID` and not mid-`CHSW_LOAD`), then read
/// `NV_PCCSR_CHANNEL_INST(chid)` (`0x800000 + chid * 8`).
fn read_pbdma_faulting_ctx(io: &mut impl RegisterIo, p: u32) -> Result<u32, NvStatus> {
    let inst = io.read32(PFIFO_PBDMA_STATUS_INST_BASE + p * 4)?;
    if inst != u32::MAX && (inst & 0x8000_0000) != 0 && (inst & 0x0fff_ffff) != 0 {
        return Ok(inst);
    }
    let st = io.read32(PFIFO_PBDMA_STATUS_BASE + p * 4)?;
    if st == u32::MAX {
        return Ok(0);
    }
    let chan_status = (st >> 13) & 0x7;
    if chan_status == 0 {
        return Ok(0);
    }
    let chid = if chan_status == 5 {
        // NV_PFIFO_PBDMA_STATUS_CHAN_STATUS_CHSW_LOAD: incoming channel is in NEXT_ID;
        // do not read NV_PPBDMA_CHANNEL(p) during CHSW_LOAD because it may still hold the
        // previous channel's CHID (`dev_pbdma.ref`).
        if ((st >> 28) & 1) == 0 {
            Some((st >> 16) & 0x0fff)
        } else {
            None
        }
    } else if ((st >> 12) & 1) == 0 {
        // ID_TYPE == CHID
        Some(st & 0x0fff)
    } else {
        // ID_TYPE == TSGID: active channel CHID is held in NV_PPBDMA_CHANNEL(p).
        let ch_reg = io.read32(PPBDMA_CHANNEL_BASE + p * PPBDMA_STRIDE)?;
        (ch_reg != u32::MAX).then_some(ch_reg & 0x0fff)
    };
    let Some(chid) = chid else {
        return Ok(0);
    };
    let ch_inst = io.read32(PCCSR_CHANNEL_INST_BASE + chid * 8)?;
    if ch_inst != u32::MAX && (ch_inst & 0x8000_0000) != 0 && (ch_inst & 0x0fff_ffff) != 0 {
        Ok(ch_inst)
    } else {
        Ok(0)
    }
}

/// Replaces the method in slot 0 of PBDMA `p` with a NOP when `intr0` says that this method failed.
///
/// GV100 `dev_pbdma.ref`, `METHOD`: changing the method to a NOP and clearing the interrupt lets the
/// PBDMA continue. Stock does this before it clears the interrupt: `_nv028254rm` for `METHOD` and
/// `SEMAPHORE` on GM107 to GV100, only if it finds the channel (`has_channel`), and `_nv028215rm` for
/// `CLEAR_FAULTED_ERROR` on GV100 only.
fn drop_failed_pbdma_method(
    io: &mut impl RegisterIo,
    p: u32,
    intr0: u32,
    has_channel: bool,
) -> Result<(), NvStatus> {
    if crate::gpu::bar0_poll::is_pri_fault_word(intr0) {
        return Ok(());
    }
    let failed = (has_channel && (intr0 & PPBDMA_INTR_0_METHOD_OR_SEMAPHORE) != 0)
        || ((intr0 & PPBDMA_INTR_0_CLEAR_FAULTED_ERROR) != 0
            && crate::gpu::chip_arch::BootId::decode(io.read32(PMC_BOOT_0)?, 0).boot0_arch
                == 0x140);
    if failed {
        let method = PPBDMA_METHOD0_BASE + p * PPBDMA_STRIDE;
        io.write32(method, PPBDMA_METHOD_NOP)?;
        io.write32(method + 4, 0)?;
    }
    Ok(())
}

/// Stateful storm-guarded GV100 stall interrupt servicer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StormGuardedServicer {
    pub active_mask: u32,
    pub stuck_mask: u32,
    pub total_serviced: u32,
}

impl StormGuardedServicer {
    pub const fn new(initial_mask: u32) -> Self {
        Self {
            active_mask: initial_mask,
            stuck_mask: 0,
            total_serviced: 0,
        }
    }

    /// Masks all PMC stall and non-stall interrupts and flushes the write.
    pub fn mask_all(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
        io.write32(PMC_INTR_EN_CLEAR_0, u32::MAX)?;
        io.write32(PMC_INTR_EN_CLEAR_1, u32::MAX)?;
        let _ = io.read32(PMC_INTR_EN_0)?;
        Ok(())
    }

    /// Clears only `mask` in the stall enable bank (`NV_PMC_INTR_EN_CLEAR_0 = 0x180`) and
    /// flushes `NV_PMC_INTR_EN_0`, preserving the separate non-stall enable bank (`0x184`).
    pub fn mask_stall(io: &mut impl RegisterIo, mask: u32) -> Result<(), NvStatus> {
        if mask != 0 {
            io.write32(PMC_INTR_EN_CLEAR_0, mask)?;
            let _ = io.read32(PMC_INTR_EN_0)?;
        }
        Ok(())
    }

    /// Hardirq top-half: checks `NV_PMC_INTR_0 & active_mask`; if non-zero, masks
    /// `active_mask` in `0x180`, flushes `0x140`, and returns `true` to wake thread.
    pub fn top_half(&self, io: &mut impl RegisterIo) -> Result<bool, NvStatus> {
        if self.active_mask == 0 {
            return Ok(false);
        }
        let intr = io.read32(PMC_INTR_0)?;
        if (intr & self.active_mask) == 0 {
            return Ok(false);
        }
        io.write32(PMC_INTR_EN_CLEAR_0, self.active_mask)?;
        let _ = io.read32(PMC_INTR_EN_0)?;
        Ok(true)
    }

    /// Bottom-half threaded service with mandatory post-service storm breaker:
    /// services PFIFO (`0x2100`/`0x2a00`) and PGRAPH (`0x400100` + SW methods),
    /// then verifies `NV_PMC_INTR_0 & active_mask` cleared before re-arming `XVE_EOI` + `0x160`.
    pub fn thread_service(&mut self, io: &mut impl RegisterIo) -> Result<ServiceOutcome, NvStatus> {
        let mut outcome = ServiceOutcome::default();
        self.thread_service_into(io, &mut outcome)?;
        Ok(outcome)
    }

    /// Drains pending `PGRAPH_INTR` bits (up to 64 iterations). Returns `Ok((drained, deferred))`
    /// where `drained` is `true` when `PGRAPH_INTR` read `0` before the cap, and `deferred` is
    /// `true` when draining stopped BEFORE clearing a pending `PGRAPH_INTR_EXCEPTION` because
    /// `can_accept_fatal` reported the caller's batch is full (leaving the exception uncleared
    /// in hardware for the next IRQ pass so no cleared fatal fault is ever dropped).
    fn drain_pgraph_intr(
        &self,
        io: &mut impl RegisterIo,
        outcome: &mut ServiceOutcome,
        sink: &mut impl FatalFaultSink,
    ) -> Result<(bool, bool), NvStatus> {
        // Only a read of zero proves completion. Keep the flag on deferral,
        // the iteration cap or I/O error, even if a later drain succeeds.
        let mut incomplete = core::mem::replace(&mut outcome.pgraph_incomplete, true);
        for _ in 0..64 {
            let gr_intr = io.read32(PGRAPH_INTR)?;
            if gr_intr == 0 {
                outcome.pgraph_incomplete = incomplete;
                return Ok((true, false));
            }
            if (gr_intr & PGRAPH_INTR_EXCEPTION) != 0 && !sink.can_accept() {
                return Ok((false, true));
            }
            outcome.pgraph_serviced |= gr_intr;
            if (gr_intr & PGRAPH_INTR_SW_METHOD) != 0 {
                let trap_addr = io.read32(PGRAPH_TRAPPED_ADDR)?;
                let trap_data = io.read32(PGRAPH_TRAPPED_DATA_LO)?;
                let method = trap_addr & 0x3ffc;
                let ctl = io.read32(PGRAPH_FIFO)?;
                io.write32(PGRAPH_FIFO, ctl | 0x1_0000)?;
                match method {
                    0x023c => match trap_data & 3 {
                        1 => {
                            let v = io.read32(PGRAPH_SW_023C_REG)?;
                            io.write32(PGRAPH_SW_023C_REG, v & !0x0200_0000)?;
                        }
                        2 => {
                            let v = io.read32(PGRAPH_SW_023C_REG)?;
                            io.write32(PGRAPH_SW_023C_REG, v | 0x0200_0000)?;
                        }
                        _ => incomplete = true,
                    },
                    0x0238 => {
                        let mut v = io.read32(PGRAPH_SW_0238_0250_REG)?;
                        if (trap_data & 2) != 0 {
                            v |= 0x20;
                        } else {
                            v &= !0x20;
                        }
                        if (trap_data & 4) != 0 {
                            v |= 0x400;
                        } else {
                            v &= !0x400;
                        }
                        io.write32(PGRAPH_SW_0238_0250_REG, v)?;
                    }
                    0x0250 => {
                        let v = io.read32(PGRAPH_SW_0238_0250_REG)?;
                        let next = if (trap_data & 1) != 0 {
                            v | 0x1000_0000
                        } else {
                            v & !0x1000_0000
                        };
                        io.write32(PGRAPH_SW_0238_0250_REG, next)?;
                    }
                    _ => incomplete = true,
                }
                io.write32(PGRAPH_INTR, PGRAPH_INTR_SW_METHOD)?;
                outcome.sw_methods_serviced = outcome.sw_methods_serviced.saturating_add(1);
            }
            if (gr_intr & PGRAPH_INTR_EXCEPTION) != 0 {
                let mut summary = PgraphExceptionSummary::default();
                let clear_res = clear_pgraph_exceptions_into(io, false, &mut summary);
                // Forward captured telemetry and fatal fault BEFORE propagating any
                // clear-write error so an earlier ESR clear cannot lose the fault record.
                outcome.pgraph_exception |= summary.exception;
                outcome.pgraph_sm_global_esr |= summary.sm_global_esr;
                merge_gpc_detail(
                    &mut outcome.pgraph_exception_detail,
                    &mut outcome.pgraph_exception_detail_valid,
                    &mut outcome.pgraph_exception_detail_fatal,
                    &summary,
                );
                if outcome.pgraph_warp_esr == 0 && summary.warp_esr != 0 {
                    outcome.pgraph_warp_esr = summary.warp_esr;
                }
                if let Some(xid) = summary.fatal_xid_code() {
                    if outcome.fatal_xid == 0 {
                        outcome.fatal_xid = xid;
                    }
                    if outcome.fatal_inst_ptr == 0 {
                        if let Some(inst_ptr) = summary.faulting_inst_ptr() {
                            outcome.fatal_inst_ptr = inst_ptr;
                        }
                    }
                    sink.record(summary, xid);
                }
                clear_res?;
            }
            let other = gr_intr & !PGRAPH_INTR_SW_METHOD;
            if other != 0 {
                io.write32(PGRAPH_INTR, other)?;
            }
            let ctl = io.read32(PGRAPH_FIFO)?;
            if (ctl & 1) == 0 {
                io.write32(PGRAPH_FIFO, ctl | 1)?;
            }
        }
        Ok((false, false))
    }

    /// Accumulates serviced interrupt and exception telemetry into `outcome` as each source is
    /// cleared so callers retrying a transient `XVE_EOI` / rearm error keep telemetry for
    /// exceptions already cleared on an earlier attempt.
    pub fn thread_service_into(
        &mut self,
        io: &mut impl RegisterIo,
        outcome: &mut ServiceOutcome,
    ) -> Result<(), NvStatus> {
        let mut noop = ();
        self.thread_service_into_with_sink(io, outcome, &mut noop)
    }

    /// Variant of [`Self::thread_service_into`] that forwards every fatal PGRAPH
    /// exception cleared during the pass into `sink` and stops BEFORE clearing an
    /// exception if `sink.can_accept()` returns `false` (leaving it pending for the
    /// next IRQ pass without quarantining `PMC_BIT_PGRAPH`).
    pub fn thread_service_into_with_sink(
        &mut self,
        io: &mut impl RegisterIo,
        outcome: &mut ServiceOutcome,
        sink: &mut impl FatalFaultSink,
    ) -> Result<(), NvStatus> {
        let mut pfifo_deferred_for_batch = false;
        if (self.active_mask & PMC_BIT_PFIFO) != 0 {
            // Bounded 2-pass drain so a late PFIFO arrival right after the first
            // snapshot is serviced before the PMC storm recheck runs.
            for _ in 0..2u8 {
                let fifo = io.read32(PFIFO_INTR_0)?;
                if fifo == 0 {
                    break;
                }
                if (fifo & PFIFO_INTR_0_RUNLIST_EVENT) != 0 {
                    let rl_evt = io.read32(PFIFO_INTR_RUNLIST)?;
                    if rl_evt != 0 && rl_evt != u32::MAX {
                        io.write32(PFIFO_INTR_RUNLIST, rl_evt)?;
                    }
                }
                // Match stock `_nv028215rm` + `_nv027911rm` + `_nv028348rm`:
                // `PFIFO_INTR_0` bit 29 (`PBDMA_INTR`) is level-triggered from the per-PBDMA
                // `NV_PPBDMA_INTR_0/1` registers indexed by `NV_PFIFO_INTR_PBDMA_ID` (`0x25a0`).
                // While any stalling bit in `NV_PPBDMA_INTR_0/1` is pending, hardware freezes the
                // PBDMA on the faulting channel (`dev_pbdma.ref`), so resolve its instance block
                // BEFORE W1C-clearing and enqueue Xid 32 RC recovery for all fatal bits.
                let mut defer_pbdma = false;
                if (fifo & PFIFO_INTR_0_PBDMA_INTR) != 0 {
                    let pbdma_ids = io.read32(PFIFO_INTR_PBDMA_ID)?;
                    if pbdma_ids != u32::MAX {
                        let mut rem = pbdma_ids & ((1u32 << GV100_PBDMA_COUNT) - 1);
                        while rem != 0 {
                            let p = rem.trailing_zeros();
                            rem &= !(1u32 << p);
                            let reg0 = PPBDMA_INTR_0_BASE + p * PPBDMA_STRIDE;
                            let reg1 = PPBDMA_INTR_1_BASE + p * PPBDMA_STRIDE;
                            let i0 = io.read32(reg0)?;
                            let i1 = io.read32(reg1)?;
                            let valid_i0 = if i0 != u32::MAX { i0 } else { 0 };
                            let valid_i1 = if i1 != u32::MAX { i1 } else { 0 };
                            let fatal_i0 = valid_i0 & !PPBDMA_INTR_0_DEVICE;
                            let is_fatal = fatal_i0 != 0 || valid_i1 != 0;
                            if is_fatal && !sink.can_accept() {
                                // Preserve pending PBDMA bits in hardware until the recovery
                                // ring has capacity so no cleared fatal Xid 32 is ever dropped.
                                defer_pbdma = true;
                                pfifo_deferred_for_batch = true;
                                break;
                            }
                            let pbdma_ctx = if is_fatal {
                                read_pbdma_faulting_ctx(io, p)?
                            } else {
                                0
                            };
                            if valid_i0 != 0 || valid_i1 != 0 {
                                outcome.pbdma_id_mask |= 1u32 << p;
                            }
                            let mut w_err =
                                drop_failed_pbdma_method(io, p, valid_i0, pbdma_ctx != 0).err();
                            if valid_i0 != 0 {
                                outcome.pbdma_intr0 |= valid_i0;
                                if let Err(e) = io.write32(reg0, valid_i0) {
                                    w_err.get_or_insert(e);
                                }
                            }
                            if valid_i1 != 0 {
                                outcome.pbdma_intr1 |= valid_i1;
                                if let Err(e) = io.write32(reg1, valid_i1) {
                                    w_err.get_or_insert(e);
                                }
                            }
                            if is_fatal {
                                // Forward fatal PBDMA fault BEFORE propagating any late clear
                                // error so an earlier `INTR_0` W1C cannot lose the Xid 32 record.
                                let summary = PgraphExceptionSummary {
                                    exception: valid_i0,
                                    gpc_detail: valid_i1,
                                    warp_esr: 1u32 << p,
                                    current_ctx: pbdma_ctx,
                                    ..PgraphExceptionSummary::default()
                                };
                                if outcome.fatal_xid == 0 {
                                    outcome.fatal_xid = XID_PBDMA_ERROR;
                                    outcome.fatal_inst_ptr =
                                        summary.faulting_inst_ptr().unwrap_or(0);
                                }
                                sink.record(summary, XID_PBDMA_ERROR);
                            }
                            if let Some(e) = w_err {
                                return Err(e);
                            }
                        }
                    }
                }
                // Match stock `_nv028230rm` (`0x54a8a0`) + `_nv028072rm` (`0x554310`):
                // read detail status registers before W1C on `PFIFO_INTR_0`.
                if (fifo & 0x0000_0001) != 0 {
                    let bind_err = io.read32(PFIFO_INTR_BIND_ERROR)?;
                    if bind_err != u32::MAX {
                        outcome.pfifo_bind_error = bind_err;
                    }
                }
                let mut defer_sched_bit = false;
                if (fifo & 0x0000_0100) != 0 {
                    let sched_err = io.read32(PFIFO_INTR_SCHED_ERROR)?;
                    outcome.pfifo_sched_error = sched_err;
                    if (sched_err & 0xff) == PFIFO_SCHED_ERROR_CTXSW_TIMEOUT {
                        if !sink.can_accept() {
                            // Preserve bit 8 in hardware until the recovery ring has space.
                            defer_sched_bit = true;
                            pfifo_deferred_for_batch = true;
                        } else {
                            // Only a candidate: any engine can have timed out. The recovery
                            // worker checks it with `gr_switch_is_stuck_on`.
                            let cur_ctx = io.read32(FECS_CURRENT_CTX)?;
                            let summary = PgraphExceptionSummary {
                                current_ctx: if cur_ctx == u32::MAX { 0 } else { cur_ctx },
                                ..PgraphExceptionSummary::default()
                            };
                            if outcome.fatal_xid == 0 {
                                outcome.fatal_xid = XID_FIFO_CTXSW_TIMEOUT;
                                outcome.fatal_inst_ptr = summary.faulting_inst_ptr().unwrap_or(0);
                            }
                            sink.record(summary, XID_FIFO_CTXSW_TIMEOUT);
                        }
                    }
                }
                if (fifo & 0x0001_0000) != 0 {
                    let chsw_err = io.read32(PFIFO_INTR_CHSW_ERROR)?;
                    if chsw_err != u32::MAX {
                        outcome.pfifo_chsw_error = chsw_err;
                    }
                }
                if (fifo & 0x0100_0000) != 0 {
                    let lb_err = io.read32(PFIFO_INTR_LB_ERROR)?;
                    if lb_err != u32::MAX {
                        outcome.pfifo_lb_error = lb_err;
                    }
                }
                // Acknowledge W1C PFIFO interrupt bits (excluding level-triggered RUNLIST_EVENT
                // and PBDMA_INTR) so PMC bit 8 clears.
                let mut other_fifo = fifo & !(PFIFO_INTR_0_RUNLIST_EVENT | PFIFO_INTR_0_PBDMA_INTR);
                if defer_sched_bit {
                    other_fifo &= !0x0000_0100;
                }
                if other_fifo != 0 {
                    io.write32(PFIFO_INTR_0, other_fifo)?;
                }
                outcome.pfifo_serviced |= fifo;
                if defer_sched_bit || defer_pbdma {
                    break;
                }
            }
        }

        let (pgraph_drained, mut pgraph_deferred_for_batch) =
            if (self.active_mask & PMC_BIT_PGRAPH) != 0 {
                self.drain_pgraph_intr(io, outcome, sink)?
            } else {
                (false, false)
            };

        if (self.active_mask & PMC_BIT_PMU) != 0 {
            let pmu_intr = io.read32(PPWR_FALCON_IRQSTAT)?;
            if pmu_intr != 0 {
                io.write32(PPWR_FALCON_IRQSCLR, pmu_intr)?;
            }
        }

        if (self.active_mask & PMC_BIT_THERM) != 0 {
            let therm_intr = io.read32(THERM_INTR_0)?;
            if therm_intr != 0 {
                io.write32(THERM_INTR_0, therm_intr)?;
            }
        }

        if (self.active_mask & PMC_BIT_HUB) != 0 {
            let hub_intr = io.read32(PFB_NISO_INTR)?;
            if hub_intr != 0 {
                io.write32(PFB_NISO_INTR, hub_intr)?;
            }
        }

        // Storm breaker: any bit still asserted in NV_PMC_INTR_0 is quarantined out of
        // active_mask, EXCEPT a newly arrived PGRAPH SW-method trap (`PGRAPH_INTR == 0x10`),
        // a PGRAPH exception intentionally deferred because the caller's fatal batch reached
        // capacity (to be drained on the immediate next IRQ pass), or a racing PGRAPH
        // interrupt arriving after `PGRAPH_INTR` already drained to 0.
        let mut remaining = io.read32(PMC_INTR_0)? & self.active_mask;
        if (remaining & PMC_BIT_PFIFO) != 0 && pfifo_deferred_for_batch {
            remaining &= !PMC_BIT_PFIFO;
        }
        if (remaining & PMC_BIT_PGRAPH) != 0 {
            if pgraph_deferred_for_batch {
                remaining &= !PMC_BIT_PGRAPH;
            } else {
                let mut fresh_gr = io.read32(PGRAPH_INTR)?;
                if fresh_gr == PGRAPH_INTR_SW_METHOD {
                    remaining &= !PMC_BIT_PGRAPH;
                } else if pgraph_drained && fresh_gr != 0 {
                    let (_, deferred2) = self.drain_pgraph_intr(io, outcome, sink)?;
                    pgraph_deferred_for_batch = deferred2;
                    remaining = io.read32(PMC_INTR_0)? & self.active_mask;
                    if (remaining & PMC_BIT_PFIFO) != 0 && pfifo_deferred_for_batch {
                        remaining &= !PMC_BIT_PFIFO;
                    }
                    if (remaining & PMC_BIT_PGRAPH) != 0 {
                        if pgraph_deferred_for_batch {
                            remaining &= !PMC_BIT_PGRAPH;
                        } else {
                            fresh_gr = io.read32(PGRAPH_INTR)?;
                            if fresh_gr == PGRAPH_INTR_SW_METHOD {
                                remaining &= !PMC_BIT_PGRAPH;
                            }
                        }
                    }
                }
            }
        }
        if remaining != 0 {
            self.active_mask &= !remaining;
            self.stuck_mask |= remaining;
            io.write32(PMC_INTR_EN_CLEAR_0, remaining)?;
        }
        outcome.stuck_mask = self.stuck_mask;
        outcome.rearmed_mask = self.active_mask;

        if self.active_mask != 0 {
            io.write32(XVE_EOI, 0)?;
            io.write32(PMC_INTR_EN_SET_0, self.active_mask)?;
            let _ = io.read32(PMC_INTR_EN_0)?;
        }

        self.total_serviced = self.total_serviced.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;

    struct FakeGpu {
        regs: BTreeMap<u32, u32>,
        stuck_pmc: u32,
        after_sw: std::collections::VecDeque<(u32, u32)>,
    }

    impl FakeGpu {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                stuck_pmc: 0,
                after_sw: Default::default(),
            }
        }
        fn set(&mut self, reg: u32, val: u32) {
            self.regs.insert(reg, val);
        }
        fn get(&self, reg: u32) -> u32 {
            self.regs.get(&reg).copied().unwrap_or(0)
        }
    }

    impl RegisterIo for FakeGpu {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == PMC_INTR_0 {
                let mut pmc = self.stuck_pmc;
                if self.get(PFIFO_INTR_0) != 0 {
                    pmc |= PMC_BIT_PFIFO;
                }
                if self.get(PGRAPH_INTR) != 0 {
                    pmc |= PMC_BIT_PGRAPH;
                }
                return Ok(pmc);
            }
            Ok(self.get(offset))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                PFIFO_INTR_0 | PFIFO_INTR_RUNLIST | PGRAPH_INTR => {
                    let cur = self.get(offset);
                    self.regs.insert(offset, cur & !value);
                    if offset == PGRAPH_INTR
                        && value == PGRAPH_INTR_SW_METHOD
                        && let Some((intr, addr)) = self.after_sw.pop_front()
                    {
                        self.set(PGRAPH_INTR, intr);
                        self.set(PGRAPH_TRAPPED_ADDR, addr);
                    }
                }
                PMC_INTR_EN_SET_0 => {
                    let cur = self.get(PMC_INTR_EN_0);
                    self.regs.insert(PMC_INTR_EN_0, cur | value);
                }
                PMC_INTR_EN_CLEAR_0 => {
                    let cur = self.get(PMC_INTR_EN_0);
                    self.regs.insert(PMC_INTR_EN_0, cur & !value);
                }
                _ => {
                    self.regs.insert(offset, value);
                }
            }
            Ok(())
        }
    }

    #[test]
    fn services_pgraph_sw_method_and_rearms_cleanly() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_INTR, 0x10);
        gpu.set(PGRAPH_TRAPPED_ADDR, 0x0250);
        gpu.set(PGRAPH_TRAPPED_DATA_LO, 1);
        gpu.set(PGRAPH_SW_0238_0250_REG, 0);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        assert!(svc.top_half(&mut gpu).unwrap());
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.sw_methods_serviced, 1);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
        assert!(!out.should_note_irq_serviced(true));
        assert!(out.should_note_irq_serviced(false));
        assert_eq!(gpu.get(PGRAPH_SW_0238_0250_REG), 0x1000_0000);
        assert_eq!(gpu.get(PMC_INTR_EN_0), PMC_BIT_PGRAPH);
    }

    #[test]
    fn irq_notes_keep_faults_and_mixed_service() {
        let mut out = ServiceOutcome::default();
        assert!(!out.should_note_irq_serviced(false));
        out.pgraph_serviced = PGRAPH_INTR_SW_METHOD;
        assert!(out.should_note_irq_serviced(true)); // No completed method yet.
        out.sw_methods_serviced = 1;
        for abnormal in [
            ServiceOutcome {
                stuck_mask: PMC_BIT_PGRAPH,
                ..out
            },
            ServiceOutcome {
                fatal_xid: XID_PBDMA_ERROR,
                ..out
            },
            ServiceOutcome {
                pfifo_serviced: PFIFO_INTR_0_PBDMA_INTR,
                ..out
            },
            ServiceOutcome {
                pfifo_bind_error: 0x1234,
                ..out
            },
            ServiceOutcome {
                pbdma_id_mask: 1,
                pbdma_intr0: PPBDMA_INTR_0_DEVICE,
                ..out
            },
            ServiceOutcome {
                pgraph_serviced: PGRAPH_INTR_SW_METHOD | PGRAPH_INTR_EXCEPTION,
                ..out
            },
        ] {
            assert!(abnormal.should_note_irq_serviced(true));
        }
    }

    #[test]
    fn unhandled_method_keeps_note_even_when_followed_by_a_handled_method() {
        // Unknown address, then a known address with an unmatched selector.
        for addr in [0x03fc, 0x023c] {
            let mut gpu = FakeGpu::new();
            gpu.set(PGRAPH_INTR, PGRAPH_INTR_SW_METHOD);
            gpu.set(PGRAPH_TRAPPED_ADDR, addr);
            gpu.after_sw.push_back((PGRAPH_INTR_SW_METHOD, 0x0250));
            let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
            let out = svc.thread_service(&mut gpu).unwrap();
            assert_eq!(out.sw_methods_serviced, 2);
            assert_eq!(gpu.get(PGRAPH_INTR), 0);
            assert!(out.should_note_irq_serviced(true));
        }
    }

    #[test]
    fn capped_pgraph_drain_keeps_note_and_rearms_pending_method() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_INTR, PGRAPH_INTR_SW_METHOD);
        gpu.set(PGRAPH_TRAPPED_ADDR, 0x0250);
        gpu.after_sw.extend([(PGRAPH_INTR_SW_METHOD, 0x0250); 64]);
        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.sw_methods_serviced, 64);
        assert_eq!(gpu.get(PGRAPH_INTR), PGRAPH_INTR_SW_METHOD);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
        assert!(out.should_note_irq_serviced(true));
        svc.thread_service_into(&mut gpu, &mut out).unwrap();
        assert_eq!(out.sw_methods_serviced, 65);
        assert!(out.should_note_irq_serviced(true));
    }

    #[test]
    fn storm_breaker_quarantines_stuck_pfifo_bit_without_rearming() {
        let mut gpu = FakeGpu::new();
        // Simulate an unacknowledgeable PFIFO interrupt keeping PMC bit 8 stuck high!
        gpu.stuck_pmc = PMC_BIT_PFIFO;
        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        assert!(svc.top_half(&mut gpu).unwrap());
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.stuck_mask, PMC_BIT_PFIFO);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
        assert_eq!(gpu.get(PMC_INTR_EN_0), PMC_BIT_PGRAPH);
        // Next top_half ignores the quarantined PFIFO bit completely -> zero storm!
        assert!(!svc.top_half(&mut gpu).unwrap());
    }

    #[test]
    fn fresh_sw_method_at_recheck_does_not_quarantine_pgraph() {
        struct RacingSwMethodGpu {
            base: FakeGpu,
            pgraph_reads: u32,
        }
        impl RegisterIo for RacingSwMethodGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PGRAPH_INTR {
                    self.pgraph_reads += 1;
                    // Read 1: SW method #1 pending; Read 2: drained (0);
                    // Read 3 (during PMC_INTR_0 recheck): SW method #2 just arrived!
                    if self.pgraph_reads == 2 {
                        return Ok(0);
                    }
                    if self.pgraph_reads >= 3 {
                        self.base.set(PGRAPH_INTR, 0x10);
                    }
                } else if offset == PMC_INTR_0 && self.pgraph_reads >= 2 {
                    // SW method #2 arrived in the window between PGRAPH_INTR==0 and PMC_INTR_0!
                    self.base.set(PGRAPH_INTR, 0x10);
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.base.write32(offset, value)
            }
        }
        let mut gpu = RacingSwMethodGpu {
            base: FakeGpu::new(),
            pgraph_reads: 0,
        };
        gpu.base.set(PGRAPH_INTR, 0x10);
        gpu.base.set(PGRAPH_TRAPPED_ADDR, 0x0250);
        gpu.base.set(PGRAPH_TRAPPED_DATA_LO, 1);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.sw_methods_serviced, 1);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
    }

    #[test]
    fn truly_stuck_pgraph_pmc_bit_still_quarantines() {
        let mut gpu = FakeGpu::new();
        gpu.stuck_pmc = PMC_BIT_PGRAPH;
        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        assert!(svc.top_half(&mut gpu).unwrap());
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.stuck_mask, PMC_BIT_PGRAPH);
        assert_eq!(out.rearmed_mask, 0);
        assert!(!svc.top_half(&mut gpu).unwrap());
    }

    #[test]
    fn first_sw_method_arriving_during_pfifo_irq_does_not_quarantine_pgraph() {
        struct FirstTrapRaceGpu {
            base: FakeGpu,
            pgraph_reads: u32,
        }
        impl RegisterIo for FirstTrapRaceGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PGRAPH_INTR {
                    self.pgraph_reads += 1;
                    if self.pgraph_reads == 1 {
                        return Ok(0);
                    }
                    self.base.set(PGRAPH_INTR, 0x10);
                } else if offset == PMC_INTR_0 && self.pgraph_reads >= 1 {
                    self.base.set(PGRAPH_INTR, 0x10);
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.base.write32(offset, value)
            }
        }
        let mut gpu = FirstTrapRaceGpu {
            base: FakeGpu::new(),
            pgraph_reads: 0,
        };
        gpu.base.set(PFIFO_INTR_0, 1);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.sw_methods_serviced, 0);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
    }

    #[test]
    fn services_gpc_sm_lrf_ecc_exception_without_quarantining_pgraph() {
        struct LevelTriggeredEccGpu {
            base: FakeGpu,
            lrf_ecc_pending: bool,
            g_esr_pending: bool,
        }
        impl RegisterIo for LevelTriggeredEccGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PGRAPH_INTR => {
                        let mut v = self.base.get(PGRAPH_INTR);
                        if self.lrf_ecc_pending || self.g_esr_pending {
                            v |= PGRAPH_INTR_EXCEPTION;
                        }
                        Ok(v)
                    }
                    PGRAPH_EXCEPTION => {
                        if self.lrf_ecc_pending || self.g_esr_pending {
                            Ok(PGRAPH_EX_GPC)
                        } else {
                            Ok(0)
                        }
                    }
                    PMC_INTR_0 => {
                        let mut pmc = self.base.stuck_pmc;
                        if self.read32(PGRAPH_INTR)? != 0 {
                            pmc |= PMC_BIT_PGRAPH;
                        }
                        Ok(pmc)
                    }
                    _ => self.base.read32(offset),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == 0x0041_9b58 && (value & PGRAPH_HWW_RESET_BIT30) != 0 {
                    self.lrf_ecc_pending = false;
                }
                if offset == 0x0041_9e14 && (value & 0x20) != 0 {
                    self.g_esr_pending = false;
                }
                self.base.write32(offset, value)
            }
        }

        let mut gpu = LevelTriggeredEccGpu {
            base: FakeGpu::new(),
            lrf_ecc_pending: true,
            g_esr_pending: true,
        };
        // Simulate a benign corrected SM LRF ECC SBE on GPC3 TPC0
        // (`+0x358=0x0020` = `CORRECTED_ERR_QRFDP5`, `+0x614=0x10` = corrected bit 4).
        let gpc3_tpc0 = 0x0050_4000 + 3 * 0x8000;
        gpu.base.set(PGRAPH_EXCEPTION1, 1 << 3);
        gpu.base.set(gpc3_tpc0 + 0x508, 0x2);
        gpu.base.set(gpc3_tpc0 + 0x358, 0x0020);
        gpu.base.set(gpc3_tpc0 + 0x614, 0x10);
        gpu.base.set(PGRAPH_FIFO, 0x0001_0000);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        assert!(svc.top_half(&mut gpu).unwrap());
        let out = svc.thread_service(&mut gpu).unwrap();

        assert_eq!(out.pgraph_serviced, PGRAPH_INTR_EXCEPTION);
        assert_eq!(out.pgraph_exception, PGRAPH_EX_GPC);
        assert_eq!(out.pgraph_exception_detail, 0x3010_0020);
        assert_eq!(out.pgraph_warp_esr, 0);
        assert_eq!(out.fatal_xid, 0);
        assert_eq!(out.fatal_inst_ptr, 0);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
        assert_eq!(gpu.base.get(PMC_INTR_EN_0), PMC_BIT_PGRAPH);
        assert_eq!(gpu.base.get(PGRAPH_FIFO) & 1, 1);
        for reg in BCAST_SM_ECC_STATUS_REGS {
            assert_eq!(gpu.base.get(reg), PGRAPH_HWW_RESET_BIT30);
        }
        assert_eq!(gpu.base.get(BCAST_GPCCS_ECC_STATUS), PGRAPH_ECC_RESET_BIT31);
    }

    #[test]
    fn clear_pgraph_exceptions_resets_unit_and_fecs_ecc_esrs() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE | PGRAPH_EX_SKED);
        gpu.set(0x0040_4000, 0x0000_0004);
        gpu.set(0x0040_7020, 0x0000_0001);
        gpu.set(FECS_ECC_STATUS, 0x0000_0001);

        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.exception, PGRAPH_EX_FE | PGRAPH_EX_SKED);
        assert_eq!(gpu.get(0x0040_4000), 0x4000_0004);
        assert_eq!(gpu.get(0x0040_7020), 0x4000_0001);
        assert_eq!(gpu.get(FECS_ECC_STATUS), PGRAPH_ECC_RESET_BIT31);
        // Unrelated unit ESR not touched when force_all=false.
        assert_eq!(gpu.get(0x0040_4600), 0);
    }

    /// A shader `trap` on GP10x: only `BPT_PAUSE` in the global ESR, no warp ESR. It must end the
    /// channel (Xid 13); left alone, the kernel hangs. On Volta the bit stays non-fatal.
    #[test]
    fn gp10x_trap_is_fatal() {
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4508, 2);
        gpu.set(0x0050_464c, 0x17f);
        gpu.set(0x0050_4650, 0x20);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.warp_esr, 0);
        assert_eq!(
            summary.fatal_xid_code(),
            Some(crate::gpu::rc_recovery::xid::GR_EXCEPTION)
        );
    }

    /// A misaligned store on a GP107, with the values stock 580.196.07 logs for it: Xid 13 with
    /// the warp ESR, not an uncorrectable ECC error read out of the warp ESR report mask.
    #[test]
    fn gp10x_warp_exception_is_not_an_ecc_error() {
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4508, 2);
        gpu.set(0x0050_4648, 0x0100_000f);
        gpu.set(0x0050_464c, 0x17f);
        gpu.set(0x0041_9e4c, 0x17f);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.warp_esr, 0x0100_000f);
        assert_eq!(summary.sm_ecc_uncorrected, 0);
        assert_eq!(
            summary.fatal_xid_code(),
            Some(crate::gpu::rc_recovery::xid::GR_EXCEPTION)
        );
        // The warp ESR report mask survives the clear.
        assert_eq!(gpu.get(0x0041_9e4c), 0x17f);
        assert_eq!(gpu.get(0x0041_9e50), u32::MAX);

        // An SM that answers with a PRI error reports no exception of its own.
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4508, 2);
        gpu.set(0x0050_4648, 0xbadf_1300);
        gpu.set(0x0050_4650, 0xbadf_1300);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.fatal_xid_code(), None);

        // A benign exception on TPC 1, then a fatal global ESR on TPC 2 whose warp ESR is a PRI
        // error: the detail names TPC 2, as on Volta.
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4d08, 2);
        gpu.set(0x0050_5508, 2);
        gpu.set(0x0050_5648, 0xbadf_1300);
        gpu.set(0x0050_5650, SM_HWW_GLOBAL_ESR_FATAL_MASK & (1 << 2));
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.gpc_detail, 2 << 24);
        assert_ne!(summary.sm_global_esr_fatal, 0);

        // A fatal global ESR on TPC 1 (warp ESR a PRI error), then a warp ESR on TPC 2: the
        // detail stays on TPC 1, the warp ESR is TPC 2's.
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4d08, 2);
        gpu.set(0x0050_4e48, 0xbadf_1300);
        gpu.set(0x0050_4e50, 1 << 2);
        gpu.set(0x0050_5508, 2);
        gpu.set(0x0050_5648, 0x0100_000f);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(
            (summary.gpc_detail, summary.warp_esr),
            (1 << 24, 0x0100_000f)
        );

        // A fatal TPC 0 (detail 0), then a benign TPC 1: the detail stays on TPC 0.
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4508, 2);
        gpu.set(0x0050_4648, 0xbadf_1300);
        gpu.set(0x0050_4650, 1 << 2);
        gpu.set(0x0050_4d08, 2);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.gpc_detail, 0);
        assert_ne!(summary.sm_global_esr_fatal, 0);

        // Two benign TPCs: the first (TPC 0, detail 0) is named, not the later one.
        let mut gpu = FakeGpu::new();
        gpu.set(PMC_BOOT_0, 0x1370_00a1);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1);
        gpu.set(0x0050_4508, 2);
        gpu.set(0x0050_4d08, 2);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.gpc_detail, 0);
    }

    #[test]
    fn clear_pgraph_exceptions_ignores_unreadable_word_without_force_all() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_EXCEPTION, u32::MAX);
        let summary = clear_pgraph_exceptions(&mut gpu, false).unwrap();
        assert_eq!(summary.exception, u32::MAX);
        assert_eq!(summary.gpc_detail, 0);
        // No broadcast SM ECC or BE resets may be written on an unreadable register.
        for reg in BCAST_SM_ECC_STATUS_REGS {
            assert_eq!(gpu.get(reg), 0);
        }
        assert_eq!(gpu.get(0x0040_8944), 0);
    }

    #[test]
    fn clear_pgraph_exceptions_force_all_survives_summary_read_error() {
        struct FailingSummaryGpu {
            base: FakeGpu,
            fail_be_write: bool,
        }
        impl RegisterIo for FailingSummaryGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PGRAPH_EXCEPTION || offset == FECS_ECC_STATUS {
                    return Err(NvStatus(0x28));
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if self.fail_be_write && offset == 0x0040_8944 {
                    return Err(NvStatus(0x28));
                }
                self.base.write32(offset, value)
            }
        }

        let mut gpu = FailingSummaryGpu {
            base: FakeGpu::new(),
            fail_be_write: false,
        };
        let summary = clear_pgraph_exceptions(&mut gpu, true).unwrap();
        assert_eq!(summary.exception, 0);
        assert_eq!(gpu.base.get(FECS_ECC_STATUS), PGRAPH_ECC_RESET_BIT31);
        for reg in BCAST_SM_ECC_STATUS_REGS {
            assert_eq!(gpu.base.get(reg), PGRAPH_HWW_RESET_BIT30);
        }
        assert_eq!(gpu.base.get(0x0040_8944), PGRAPH_HWW_RESET_BIT30);

        // Actual source-register write failures must still propagate in force_all mode.
        let mut failing_write_gpu = FailingSummaryGpu {
            base: FakeGpu::new(),
            fail_be_write: true,
        };
        assert_eq!(
            clear_pgraph_exceptions(&mut failing_write_gpu, true),
            Err(NvStatus(0x28))
        );
    }

    #[test]
    fn thread_service_into_preserves_exception_telemetry_across_eoi_retry() {
        struct FlakyEoiGpu {
            base: FakeGpu,
            lrf_ecc_pending: bool,
            fail_first_eoi: bool,
        }
        impl RegisterIo for FlakyEoiGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PGRAPH_INTR => {
                        let mut v = self.base.get(PGRAPH_INTR);
                        if self.lrf_ecc_pending {
                            v |= PGRAPH_INTR_EXCEPTION;
                        }
                        Ok(v)
                    }
                    PGRAPH_EXCEPTION => {
                        if self.lrf_ecc_pending {
                            Ok(PGRAPH_EX_GPC)
                        } else {
                            Ok(0)
                        }
                    }
                    PMC_INTR_0 => {
                        let mut pmc = self.base.stuck_pmc;
                        if self.read32(PGRAPH_INTR)? != 0 {
                            pmc |= PMC_BIT_PGRAPH;
                        }
                        Ok(pmc)
                    }
                    _ => self.base.read32(offset),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == 0x0041_9b58 && (value & PGRAPH_HWW_RESET_BIT30) != 0 {
                    self.lrf_ecc_pending = false;
                }
                if offset == XVE_EOI && self.fail_first_eoi {
                    self.fail_first_eoi = false;
                    return Err(NvStatus(0x65));
                }
                self.base.write32(offset, value)
            }
        }

        let mut gpu = FlakyEoiGpu {
            base: FakeGpu::new(),
            lrf_ecc_pending: true,
            fail_first_eoi: true,
        };
        let gpc2_tpc1 = 0x0050_4000 + 2 * 0x8000 + 0x800;
        gpu.base.set(PGRAPH_EXCEPTION1, 1 << 2);
        gpu.base.set(gpc2_tpc1 + 0x508, 0x2);
        gpu.base.set(gpc2_tpc1 + 0x358, 0x1234);
        gpu.base.set(gpc2_tpc1 + 0x614, 0x56);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut outcome = ServiceOutcome::default();
        // Attempt 1 clears the exception, then fails at XVE_EOI.
        let mut attempt1 = svc;
        assert_eq!(
            attempt1.thread_service_into(&mut gpu, &mut outcome),
            Err(NvStatus(0x65))
        );
        // Attempt 2 finds hardware cleared, rearms cleanly, and retains captured exception telemetry.
        let mut attempt2 = svc;
        assert!(attempt2.thread_service_into(&mut gpu, &mut outcome).is_ok());
        svc = attempt2;
        assert_eq!(svc.active_mask, PMC_BIT_PGRAPH);
        assert_eq!(outcome.pgraph_serviced, PGRAPH_INTR_EXCEPTION);
        assert_eq!(outcome.pgraph_exception, PGRAPH_EX_GPC);
        assert_eq!(outcome.pgraph_exception_detail, 0x2156_1234);
        assert_eq!(outcome.rearmed_mask, PMC_BIT_PGRAPH);
    }

    #[test]
    fn racing_pgraph_exception_at_recheck_services_without_quarantining() {
        struct RacingExceptionGpu {
            base: FakeGpu,
            injected: bool,
            lrf_ecc_pending: bool,
        }
        impl RegisterIo for RacingExceptionGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PMC_INTR_0 => {
                        // Simulate a PGRAPH_INTR_EXCEPTION arriving right after the first
                        // drain observed PGRAPH_INTR == 0, before PMC_INTR_0 recheck.
                        if !self.injected && self.base.get(PGRAPH_INTR) == 0 {
                            self.injected = true;
                            self.lrf_ecc_pending = true;
                        }
                        let mut pmc = self.base.stuck_pmc;
                        if self.read32(PGRAPH_INTR)? != 0 {
                            pmc |= PMC_BIT_PGRAPH;
                        }
                        Ok(pmc)
                    }
                    PGRAPH_INTR => {
                        let mut v = self.base.get(PGRAPH_INTR);
                        if self.lrf_ecc_pending {
                            v |= PGRAPH_INTR_EXCEPTION;
                        }
                        Ok(v)
                    }
                    PGRAPH_EXCEPTION => Ok(if self.lrf_ecc_pending {
                        PGRAPH_EX_GPC
                    } else {
                        0
                    }),
                    _ => self.base.read32(offset),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == 0x0041_9b58 && (value & PGRAPH_HWW_RESET_BIT30) != 0 {
                    self.lrf_ecc_pending = false;
                }
                self.base.write32(offset, value)
            }
        }

        let mut gpu = RacingExceptionGpu {
            base: FakeGpu::new(),
            injected: false,
            lrf_ecc_pending: false,
        };
        gpu.base.set(PGRAPH_INTR, PGRAPH_INTR_SW_METHOD);
        gpu.base.set(PGRAPH_TRAPPED_ADDR, 0x0250);
        gpu.base.set(PGRAPH_TRAPPED_DATA_LO, 1);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.sw_methods_serviced, 1);
        assert_eq!(out.pgraph_exception, PGRAPH_EX_GPC);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
        assert_eq!(PMC_BIT_HUB, crate::uvm::replayable_faults::PMC_BIT_HUB);
    }

    #[test]
    fn unacknowledgeable_pgraph_exception_still_quarantines() {
        struct StuckExceptionGpu {
            base: FakeGpu,
        }
        impl RegisterIo for StuckExceptionGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PGRAPH_INTR => Ok(PGRAPH_INTR_EXCEPTION),
                    PMC_INTR_0 => Ok(PMC_BIT_PGRAPH),
                    _ => self.base.read32(offset),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.base.write32(offset, value)
            }
        }
        let mut gpu = StuckExceptionGpu {
            base: FakeGpu::new(),
        };
        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.stuck_mask, PMC_BIT_PGRAPH);
        assert_eq!(out.rearmed_mask, 0);
    }

    #[test]
    fn sm_warp_exception_reports_xid13_and_faulting_inst_ptr() {
        let mut gpu = FakeGpu::new();
        // GPC 1 TPC 2 has a benign ECC SBE while GPC 4 TPC 3 has a fatal SM1 warp exception
        // (0x0010 = MISALIGNED_ADDR); FECS_CURRENT_CTX points to instance block 0x0007_fdf0_1000.
        let gpc1_tpc2 = 0x0050_4000 + 0x8000 + 2 * 0x800;
        let gpc4_tpc3 = 0x0050_4000 + 4 * 0x8000 + 3 * 0x800;
        gpu.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, (1 << 1) | (1 << 4));
        gpu.set(FECS_CURRENT_CTX, 0x8000_0000 | 0x007f_df01);
        gpu.set(gpc1_tpc2 + 0x508, 0x2);
        gpu.set(gpc1_tpc2 + 0x358, 0x0020);
        gpu.set(gpc1_tpc2 + 0x614, 0x10);
        gpu.set(gpc4_tpc3 + 0x508, 0x2);
        gpu.set(gpc4_tpc3 + 0x614, 0x02);
        gpu.set(gpc4_tpc3 + 0x7b0, 0x0100_0010);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.fatal_inst_ptr, 0x0000_0007_fdf0_1000);
        assert_eq!(out.pgraph_warp_esr, 0x0010);
        assert_eq!(out.pgraph_exception_detail, 0x4302_0000);
        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PGRAPH);
    }

    #[test]
    fn non_gpc_hww_exception_reports_xid13_and_rejects_invalid_ctx() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE | PGRAPH_EX_SKED);
        gpu.set(0x0040_4000, 0x4);
        gpu.set(0x0040_7020, 0x1);
        // VALID bit (bit 31) clear -> faulting_inst_ptr() must return None (0).
        gpu.set(FECS_CURRENT_CTX, 0x007f_df01);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).unwrap();
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.fatal_inst_ptr, 0);
        assert_eq!(out.pgraph_warp_esr, 0);

        // Bus-error FECS_CURRENT_CTX (0xffffffff) and zero pointer (0x8000_0000) must also yield None.
        let bad_ff = PgraphExceptionSummary {
            exception: PGRAPH_EX_FE,
            current_ctx: u32::MAX,
            ..PgraphExceptionSummary::default()
        };
        assert_eq!(bad_ff.faulting_inst_ptr(), None);
        let zero_ptr = PgraphExceptionSummary {
            exception: PGRAPH_EX_FE,
            current_ctx: 0x8000_0000,
            ..PgraphExceptionSummary::default()
        };
        assert_eq!(zero_ptr.faulting_inst_ptr(), None);
        // Unreadable PGRAPH_EXCEPTION (0xffffffff) must not classify as fatal.
        let unreadable = PgraphExceptionSummary {
            exception: u32::MAX,
            warp_esr: 0x10,
            current_ctx: 0x8000_1234,
            sm_ecc_uncorrected: SM_ECC_UNIT_LRF,
            ..PgraphExceptionSummary::default()
        };
        assert_eq!(unreadable.fatal_xid_code(), None);
    }

    #[test]
    fn uncorrectable_sm_ecc_reports_xid48_and_faulting_inst_ptr() {
        struct CaptureSink {
            seen: std::vec::Vec<(PgraphExceptionSummary, u32)>,
        }
        impl FatalFaultSink for CaptureSink {
            fn can_accept(&mut self) -> bool {
                true
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
                self.seen.push((summary, xid_code));
            }
        }

        // 1. Live V100 SM LRF SBE+DBE capture on GPC0 TPC0 (`+0x358=0x2020`, `+0x614=0x30`).
        let mut gpu = FakeGpu::new();
        let gpc0_tpc0 = 0x0050_4000;
        gpu.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1 << 0);
        gpu.set(FECS_CURRENT_CTX, 0x8000_0000 | 0x0044_2100);
        gpu.set(gpc0_tpc0 + 0x508, 0x2);
        gpu.set(gpc0_tpc0 + 0x358, 0x2020);
        gpu.set(gpc0_tpc0 + 0x614, 0x30);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut out = ServiceOutcome::default();
        let mut sink = CaptureSink {
            seen: std::vec::Vec::new(),
        };
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .unwrap();
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC);
        assert_eq!(out.fatal_inst_ptr, 0x0000_0004_4210_0000);
        assert_eq!(out.pgraph_exception_detail, 0x0030_2020);
        assert_eq!(sink.seen.len(), 1);
        assert_eq!(sink.seen[0].1, crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC);
        assert_eq!(
            sink.seen[0].0.sm_ecc_uncorrected,
            SM_ECC_UNIT_LRF | SM_ECC_UNIT_TPC_SUMMARY
        );

        // 2. Live V100 SM LRF DBE capture on GPC3 TPC0 (`+0x358=0x8000`, `+0x614=0x20`).
        let mut gpu2 = FakeGpu::new();
        let gpc3_tpc0 = 0x0050_4000 + 3 * 0x8000;
        gpu2.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
        gpu2.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu2.set(PGRAPH_EXCEPTION1, 1 << 3);
        gpu2.set(FECS_CURRENT_CTX, 0x8000_0000 | 0x0012_3400);
        gpu2.set(gpc3_tpc0 + 0x508, 0x2);
        gpu2.set(gpc3_tpc0 + 0x358, 0x8000);
        gpu2.set(gpc3_tpc0 + 0x614, 0x20);
        let out2 = StormGuardedServicer::new(PMC_BIT_PGRAPH)
            .thread_service(&mut gpu2)
            .unwrap();
        assert_eq!(out2.fatal_xid, crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC);
        assert_eq!(out2.fatal_inst_ptr, 0x0000_0001_2340_0000);
        assert_eq!(out2.pgraph_exception_detail, 0x3020_8000);

        // 3. Uncorrectable L1_DATA / L1_TAG / CBU / ICACHE / LRF-overflow behind a benign
        //    SBE on GPC0 TPC0 must still be detected and overwrite `gpc_detail` with the
        //    faulting TPC.
        let cases = [
            (0x36c, 0x0000_0004, SM_ECC_UNIT_L1_DATA),
            (0x624, 0x0000_0040, SM_ECC_UNIT_L1_TAG),
            (0x638, 0x0000_0010, SM_ECC_UNIT_CBU),
            (0x64c, 0x0000_0080, SM_ECC_UNIT_ICACHE),
            (0x358, 1 << 26, SM_ECC_UNIT_LRF),
        ];
        for (reg_off, val, expected_unit) in cases {
            let mut g = FakeGpu::new();
            let gpc2_tpc1 = 0x0050_4000 + 2 * 0x8000 + 0x800;
            g.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            g.set(PGRAPH_EXCEPTION1, (1 << 0) | (1 << 2));
            g.set(FECS_CURRENT_CTX, 0x8000_0000 | 0x000a_bc00);
            // Benign SBE on GPC0 TPC0.
            g.set(gpc0_tpc0 + 0x508, 0x2);
            g.set(gpc0_tpc0 + 0x358, 0x0020);
            g.set(gpc0_tpc0 + 0x614, 0x10);
            // Uncorrectable ECC on GPC2 TPC1.
            g.set(gpc2_tpc1 + 0x508, 0x2);
            g.set(gpc2_tpc1 + reg_off, val);

            let summary = clear_pgraph_exceptions(&mut g, false).unwrap();
            assert_eq!(
                summary.fatal_xid_code(),
                Some(crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC),
                "reg +0x{reg_off:x}=0x{val:x}"
            );
            assert_eq!(summary.sm_ecc_uncorrected, expected_unit);
            assert_eq!(summary.gpc_detail >> 24, 0x21);
        }
    }

    #[test]
    fn sm_hww_global_esr_fatal_bits_report_xid13_while_debugger_traps_stay_non_fatal() {
        let gpc1_tpc0 = 0x0050_4000 + 0x8000;

        // Debugger traps (BPT_INT | BPT_PAUSE | SINGLE_STEP_COMPLETE) must stay non-fatal.
        let mut dbg_gpu = FakeGpu::new();
        dbg_gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        dbg_gpu.set(PGRAPH_EXCEPTION1, 1 << 1);
        dbg_gpu.set(FECS_CURRENT_CTX, 0x8000_0100);
        dbg_gpu.set(gpc1_tpc0 + 0x508, 0x2);
        dbg_gpu.set(gpc1_tpc0 + 0x734, 0x0000_0070);
        let dbg_summary = clear_pgraph_exceptions(&mut dbg_gpu, false).unwrap();
        assert_eq!(dbg_summary.fatal_xid_code(), None);
        assert_eq!(dbg_summary.sm_global_esr, 0x0000_0070);
        assert_eq!(dbg_summary.sm_global_esr_fatal, 0);

        // MULTIPLE_WARP_ERRORS on SM0 and ERROR_IN_TRAP on SM1 must both trigger Xid 13.
        for (off, bits) in [(0x734u32, 0x0004u32), (0x7b4u32, 0x0100u32)] {
            let mut gpu = FakeGpu::new();
            gpu.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
            gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            gpu.set(PGRAPH_EXCEPTION1, 1 << 1);
            gpu.set(FECS_CURRENT_CTX, 0x8000_0200);
            gpu.set(gpc1_tpc0 + 0x508, 0x2);
            gpu.set(gpc1_tpc0 + off, bits);

            let out = StormGuardedServicer::new(PMC_BIT_PGRAPH)
                .thread_service(&mut gpu)
                .unwrap();
            assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
            assert_eq!(out.fatal_inst_ptr, 0x0020_0000);
        }

        // Auxiliary SM ECC / global-ESR all-ones reads must NOT turn a usable strict snapshot
        // into CaptureFailed or falsely classify as Xid 48/13.
        for bad_off in [0x358u32, 0x36cu32, 0x734u32] {
            let mut gpu = FakeGpu::new();
            gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            gpu.set(PGRAPH_EXCEPTION1, 1 << 1);
            gpu.set(FECS_CURRENT_CTX, 0x8000_0200);
            gpu.set(gpc1_tpc0 + 0x508, 0x2);
            gpu.set(gpc1_tpc0 + bad_off, u32::MAX);
            let mut summary = PgraphExceptionSummary::default();
            assert_eq!(
                clear_pgraph_exceptions_capturing(&mut gpu, true, &mut summary),
                Ok(())
            );
            assert_eq!(summary.fatal_xid_code(), None);
            assert_eq!(summary.sm_ecc_uncorrected, 0);
            assert_eq!(summary.sm_global_esr_fatal, 0);
        }

        // Once warp_esr, uncorrectable SM ECC, or fatal SM global ESR is captured on TPC0,
        // an all-ones read on remaining same-TPC warp regs (after ECC) or on a later TPC
        // must NOT convert the usable strict snapshot into CaptureFailed.
        let gpc1_tpc1 = gpc1_tpc0 + 0x800;
        for (label, tpc0_regs, bad_reg, expected_xid) in [
            (
                "warp_esr + later tpc_ex",
                &[(0x730u32, 0x0000_0010u32)][..],
                gpc1_tpc1 + 0x508,
                crate::gpu::rc_recovery::xid::GR_EXCEPTION,
            ),
            (
                "lrf_ecc + same-tpc warp_esr",
                &[(0x358u32, 0x2020u32), (0x614u32, 0x30u32)][..],
                gpc1_tpc0 + 0x730,
                crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC,
            ),
            (
                "lrf_ecc + later tpc_ex",
                &[(0x358u32, 0x2020u32), (0x614u32, 0x30u32)][..],
                gpc1_tpc1 + 0x508,
                crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC,
            ),
            (
                "sm_global_esr_fatal + later tpc_ex",
                &[(0x734u32, 0x0004u32)][..],
                gpc1_tpc1 + 0x508,
                crate::gpu::rc_recovery::xid::GR_EXCEPTION,
            ),
        ] {
            let mut gpu = FakeGpu::new();
            gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            gpu.set(PGRAPH_EXCEPTION1, 1 << 1);
            gpu.set(FECS_CURRENT_CTX, 0x8000_0300);
            gpu.set(gpc1_tpc0 + 0x508, 0x2);
            for &(off, val) in tpc0_regs {
                gpu.set(gpc1_tpc0 + off, val);
            }
            gpu.set(bad_reg, u32::MAX);
            let mut summary = PgraphExceptionSummary::default();
            assert_eq!(
                clear_pgraph_exceptions_capturing(&mut gpu, true, &mut summary),
                Ok(()),
                "case {label}"
            );
            assert_eq!(summary.fatal_xid_code(), Some(expected_xid), "case {label}");
            assert_eq!(
                summary.faulting_inst_ptr(),
                Some(0x0030_0000),
                "case {label}"
            );
        }
    }

    #[test]
    fn thread_service_with_sink_reports_distinct_faulting_instances() {
        struct TwoFaultGpu {
            step: usize,
            intr_reads: usize,
        }
        impl RegisterIo for TwoFaultGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PGRAPH_INTR => {
                        self.intr_reads += 1;
                        if self.step < 2 {
                            Ok(PGRAPH_INTR_EXCEPTION)
                        } else {
                            Ok(0)
                        }
                    }
                    PGRAPH_EXCEPTION => Ok(if self.step == 0 {
                        PGRAPH_EX_FE
                    } else {
                        PGRAPH_EX_SKED
                    }),
                    FECS_CURRENT_CTX => Ok(if self.step == 0 {
                        0x8000_0100
                    } else {
                        0x8000_0200
                    }),
                    PGRAPH_FIFO => Ok(1),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, _value: u32) -> Result<(), NvStatus> {
                if offset == PGRAPH_INTR {
                    self.step += 1;
                }
                Ok(())
            }
        }

        struct TestSink {
            accept: bool,
            seen: std::vec::Vec<(Option<u64>, u32, u32)>,
        }
        impl FatalFaultSink for TestSink {
            fn can_accept(&mut self) -> bool {
                self.accept
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid: u32) {
                self.seen
                    .push((summary.faulting_inst_ptr(), summary.exception, xid));
            }
        }

        let mut gpu = TwoFaultGpu {
            step: 0,
            intr_reads: 0,
        };
        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut out = ServiceOutcome::default();
        let mut sink = TestSink {
            accept: true,
            seen: std::vec::Vec::new(),
        };
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .unwrap();

        assert_eq!(sink.seen.len(), 2);
        assert_eq!(
            sink.seen[0],
            (
                Some(0x0010_0000),
                PGRAPH_EX_FE,
                crate::gpu::rc_recovery::xid::GR_EXCEPTION
            )
        );
        assert_eq!(
            sink.seen[1],
            (
                Some(0x0020_0000),
                PGRAPH_EX_SKED,
                crate::gpu::rc_recovery::xid::GR_EXCEPTION
            )
        );
    }

    #[test]
    fn thread_service_with_sink_preserves_fatal_summary_on_clear_write_error_and_defers_when_full()
    {
        struct FailLateClearGpu {
            clears: usize,
        }
        impl RegisterIo for FailLateClearGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PGRAPH_INTR => Ok(PGRAPH_INTR_EXCEPTION),
                    PGRAPH_EXCEPTION => Ok(PGRAPH_EX_FE | PGRAPH_EX_SKED),
                    FECS_CURRENT_CTX => Ok(0x8000_0300),
                    0x0040_4000 | 0x0040_7020 => Ok(0x1),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, _value: u32) -> Result<(), NvStatus> {
                if offset == 0x0040_7020 {
                    // Fail AFTER 0x404000 already cleared.
                    return Err(NvStatus(0x55));
                }
                self.clears += 1;
                Ok(())
            }
        }

        struct TestSink {
            accept: bool,
            seen: std::vec::Vec<(Option<u64>, u32, u32)>,
        }
        impl FatalFaultSink for TestSink {
            fn can_accept(&mut self) -> bool {
                self.accept
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid: u32) {
                self.seen
                    .push((summary.faulting_inst_ptr(), summary.exception, xid));
            }
        }

        let mut gpu = FailLateClearGpu { clears: 0 };
        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut out = ServiceOutcome::default();
        let mut sink = TestSink {
            accept: true,
            seen: std::vec::Vec::new(),
        };
        let err = svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink);
        assert!(err.is_err());
        assert_eq!(sink.seen.len(), 1);
        assert_eq!(sink.seen[0].0, Some(0x0030_0000));
        assert_eq!(out.fatal_inst_ptr, 0x0030_0000);

        // When batch is full before clearing, stop without clearing and do not quarantine PGRAPH.
        let mut full_gpu = FakeGpu::new();
        full_gpu.set(PMC_INTR_0, PMC_BIT_PGRAPH);
        full_gpu.set(PGRAPH_INTR, PGRAPH_INTR_SW_METHOD);
        full_gpu.set(PGRAPH_TRAPPED_ADDR, 0x0250);
        full_gpu.after_sw.push_back((PGRAPH_INTR_EXCEPTION, 0));
        full_gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE);
        full_gpu.set(FECS_CURRENT_CTX, 0x8000_0400);
        let mut svc2 = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let mut out2 = ServiceOutcome::default();
        let mut full_sink = TestSink {
            accept: false,
            seen: std::vec::Vec::new(),
        };
        svc2.thread_service_into_with_sink(&mut full_gpu, &mut out2, &mut full_sink)
            .unwrap();
        assert!(full_sink.seen.is_empty());
        assert_eq!(svc2.stuck_mask, 0);
        assert_eq!(svc2.active_mask, PMC_BIT_PGRAPH);
        assert_eq!(full_gpu.get(PGRAPH_INTR), PGRAPH_INTR_EXCEPTION);
        assert_eq!(out2.sw_methods_serviced, 1);
        assert!(out2.should_note_irq_serviced(true));
    }

    #[test]
    fn clear_pgraph_exceptions_capturing_separates_capture_and_cleanup_errors() {
        struct PhaseGpu {
            base: FakeGpu,
            fail_read_reg: Option<u32>,
            fail_write_reg: Option<u32>,
            writes: usize,
        }
        impl RegisterIo for PhaseGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.fail_read_reg == Some(offset) {
                    return Err(NvStatus(0x28));
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.writes += 1;
                if self.fail_write_reg == Some(offset) {
                    return Err(NvStatus(0x28));
                }
                self.base.write32(offset, value)
            }
        }

        // 1. PGRAPH_EXCEPTION == 0 with failing BE cleanup write -> CleanupFailed, not CaptureFailed.
        let mut gpu0 = PhaseGpu {
            base: FakeGpu::new(),
            fail_read_reg: None,
            fail_write_reg: Some(0x0040_8944),
            writes: 0,
        };
        let mut s0 = PgraphExceptionSummary::default();
        assert_eq!(
            clear_pgraph_exceptions_capturing(&mut gpu0, true, &mut s0),
            Err(PgraphClearPhaseError::CleanupFailed(NvStatus(0x28)))
        );
        assert_eq!(s0.exception, 0);

        // 2. PGRAPH_EXCEPTION != 0 with complete snapshot and failing BE write -> CleanupFailed with summary populated.
        let mut gpu1 = PhaseGpu {
            base: FakeGpu::new(),
            fail_read_reg: None,
            fail_write_reg: Some(0x0040_8944),
            writes: 0,
        };
        gpu1.base.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE);
        gpu1.base.set(FECS_CURRENT_CTX, 0x8000_0770);
        let mut s1 = PgraphExceptionSummary::default();
        assert_eq!(
            clear_pgraph_exceptions_capturing(&mut gpu1, true, &mut s1),
            Err(PgraphClearPhaseError::CleanupFailed(NvStatus(0x28)))
        );
        assert_eq!(s1.exception, PGRAPH_EX_FE);
        assert_eq!(s1.faulting_inst_ptr(), Some(0x0077_0000));

        // 3. Failing snapshot read -> CaptureFailed and zero destructive writes.
        let mut gpu2 = PhaseGpu {
            base: FakeGpu::new(),
            fail_read_reg: Some(FECS_CURRENT_CTX),
            fail_write_reg: None,
            writes: 0,
        };
        gpu2.base.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE);
        let mut s2 = PgraphExceptionSummary::default();
        assert_eq!(
            clear_pgraph_exceptions_capturing(&mut gpu2, true, &mut s2),
            Err(PgraphClearPhaseError::CaptureFailed(NvStatus(0x28)))
        );
        assert_eq!(gpu2.writes, 0);

        // 4. All-ones FECS_CURRENT_CTX (PRI error word) -> CaptureFailed and zero destructive writes.
        let mut gpu3 = PhaseGpu {
            base: FakeGpu::new(),
            fail_read_reg: None,
            fail_write_reg: None,
            writes: 0,
        };
        gpu3.base.set(PGRAPH_EXCEPTION, PGRAPH_EX_FE);
        gpu3.base.set(FECS_CURRENT_CTX, u32::MAX);
        let mut s3 = PgraphExceptionSummary::default();
        assert_eq!(
            clear_pgraph_exceptions_capturing(&mut gpu3, true, &mut s3),
            Err(PgraphClearPhaseError::CaptureFailed(NvStatus(0x0000_0065)))
        );
        assert_eq!(gpu3.writes, 0);
    }

    /// Drives [`gr_switch_is_stuck_on`] for group 6: `passes` lists the words of each pass (an
    /// engine that a pass does not list reads as the stale-id idle word a V100 returns), `clock`
    /// the time of each `now` call in the same unit as `window`. Past the end of a list its last
    /// value repeats, and sleeping costs no time.
    fn stuck_on_6_windowed(passes: &[&[(u32, u32)]], clock: &[u64], window: u64) -> bool {
        let pass = std::cell::Cell::new(0);
        let tick = std::cell::Cell::new(0);
        gr_switch_is_stuck_on(
            6,
            |reg| {
                let engine = (reg - 0x2640) / 8;
                assert!(reg % 8 == 0 && engine < 15, "{reg:x}");
                // Engine 0 opens a pass, so its word selects the pass's entry.
                let index = if engine == 0 {
                    let index = pass.get();
                    pass.set(index + 1);
                    index
                } else {
                    pass.get() - 1
                };
                let words = passes.get(index).or(passes.last()).expect("a pass");
                let word = words.iter().find(|w| w.0 == engine);
                word.map_or(Some(0x1002_1002), |w| (w.1 != u32::MAX).then_some(w.1))
            },
            || {
                let time = *clock.get(tick.get()).or(clock.last()).expect("a clock");
                tick.set(tick.get() + 1);
                time
            },
            window,
            || {},
        )
    }

    /// [`stuck_on_6_windowed`] with a window of 100 that ends after the last listed pass.
    fn stuck_on_6(passes: &[&[(u32, u32)]]) -> bool {
        let mut clock = [0; 64];
        clock[passes.len() - 1] = 100;
        stuck_on_6_windowed(passes, &clock, 100)
    }

    /// The words are composed from the field list of the GV100 `dev_fifo.ref`.
    #[test]
    fn ctxsw_timeout_is_only_proven_by_a_graphics_switch_that_does_not_move() {
        const LOAD_6: u32 = 0x9006_b009; // NEXT_ID 6, CTX_STATUS 5, ID 9
        const SAVE_6: u32 = 0x9009_d006; // NEXT_ID 9, CTX_STATUS 6, ID 6
        const SWITCH_6: u32 = 0x9009_f006; // NEXT_ID 9, CTX_STATUS 7, ID 6
        for word in [LOAD_6, SAVE_6, SWITCH_6] {
            let held: &[(u32, u32)] = &[(0, word)];
            assert!(stuck_on_6(&[held, held, held]), "{word:x}");
            // The busy, faulted and reload bits don't belong to the switch.
            for flag in [1 << 31, 1 << 30, 1 << 29] {
                let flagged: &[(u32, u32)] = &[(0, word ^ flag)];
                assert!(stuck_on_6(&[held, flagged, held]), "{word:x} {flag:x}");
            }
            // It ends, moves on, or starts only after the first pass.
            for other in [0x1002_1002, 0x9009_3006, 0x9009_b006, word ^ 0x2000] {
                let moved: &[(u32, u32)] = &[(0, other)];
                assert!(!stuck_on_6(&[held, held, moved]), "{word:x} {other:x}");
                assert!(!stuck_on_6(&[moved, held, held]), "{word:x} {other:x}");
                assert!(!stuck_on_6(&[held, moved, held]), "{word:x} {other:x}");
            }
            // Another engine that is stuck as well can be the one that timed out, unless it waits
            // for the same group. One that only passes through a switch can't.
            for engine in [1, 14] {
                let two: &[(u32, u32)] = &[(0, word), (engine, 0x9008_f007)];
                assert!(!stuck_on_6(&[two, two]), "{word:x}");
                assert!(stuck_on_6(&[two, held, two]), "{word:x}");
                let same: &[(u32, u32)] = &[(0, word), (engine, SAVE_6)];
                assert!(stuck_on_6(&[same, same]), "{word:x}");
                // An unreadable word takes nothing from what the other passes show of the engine:
                // idle or passing through, or stuck. Never readable, it can be the stuck one.
                let lost: &[(u32, u32)] = &[(0, word), (engine, u32::MAX)];
                for passes in [[held, lost, lost], [lost, held, lost], [lost, lost, held]] {
                    assert!(stuck_on_6(&passes), "{word:x}");
                }
                assert!(!stuck_on_6(&[lost, lost, lost]), "{word:x}");
                for passes in [[two, lost, lost], [lost, two, lost], [two, lost, two]] {
                    assert!(!stuck_on_6(&passes), "{word:x}");
                }
            }
            // Graphics itself has to be readable in every pass.
            assert!(!stuck_on_6(&[held, &[(0, u32::MAX)], held]), "{word:x}");
        }
        // The switch waits for another group, or for a channel with the number of the group.
        for word in [
            0x9009_b006,
            0x9006_d009,
            0x9006_f009,
            0x9009_c006,
            0x8006_b009,
        ] {
            let held: &[(u32, u32)] = &[(0, word)];
            assert!(!stuck_on_6(&[held, held]), "{word:x}");
        }
        // Only a copy engine is stuck, on the group itself.
        let copy: &[(u32, u32)] = &[(0, 0x9009_3006), (3, SAVE_6)];
        assert!(!stuck_on_6(&[copy, copy]));
    }

    /// The caller holds a lock: when graphics is idle or waits for another group, the check must not
    /// use up the window first, nor read the words of the other engines.
    #[test]
    fn ctxsw_timeout_check_does_not_wait_when_graphics_switches_another_group() {
        const SAVE_6: u32 = 0x9009_d006;
        // (words of the graphics engine, reads of any engine, waits)
        for (graphics, reads, waits) in [
            (&[0x1002_1002u32][..], 1, 0),
            (&[0x9009_b006], 1, 0),
            (&[0x9006_d009], 1, 0),
            (&[0xffff_ffff], 1, 0),
            // One full pass, then the switch has moved on.
            (&[SAVE_6, 0x9009_3006], 15 + 1, 1),
            (&[SAVE_6, 0x9009_b006], 15 + 1, 1),
        ] {
            let (mut seen, mut pass, mut waited) = (0, 0, 0);
            let stuck = gr_switch_is_stuck_on(
                6,
                |reg| {
                    seen += 1;
                    if reg != 0x2640 {
                        return Some(0x1002_1002);
                    }
                    pass += 1;
                    Some(graphics[pass - 1]).filter(|&word| word != u32::MAX)
                },
                || 0,
                100,
                || waited += 1,
            );
            assert!(!stuck, "{graphics:x?}");
            assert_eq!((seen, waited), (reads, waits), "{graphics:x?}");
        }
    }

    /// The highest group id: nothing about a word that was never read may pass for this group.
    #[test]
    fn ctxsw_timeout_is_not_proven_for_the_last_group_with_an_unreadable_engine() {
        for (lost, expected) in [(false, true), (true, false)] {
            let time = std::cell::Cell::new(0);
            let stuck = gr_switch_is_stuck_on(
                0xfff,
                |reg| match reg {
                    0x2640 => Some(0x9009_dfff),
                    0x2668 if lost => None,
                    _ => Some(0x1002_1002),
                },
                || time.replace(time.get() + 50),
                100,
                || {},
            );
            assert_eq!(stuck, expected);
        }
    }

    /// The worker entered the check, was descheduled, and its first clock read is already a
    /// window later. The window must still start at that read: the switch moves on one pass
    /// after it, and a window measured from the entry would have confirmed the pass before.
    #[test]
    fn ctxsw_timeout_window_starts_after_the_first_pass() {
        let held: &[(u32, u32)] = &[(0, 0x9009_d006)];
        let moved: &[(u32, u32)] = &[(0, 0x9009_3006)];
        assert!(!stuck_on_6_windowed(
            &[held, held, moved],
            &[1000, 1100, 1200],
            100
        ));
    }

    /// The window ends after the second pass. The third pass sees the switch move on, so the
    /// two passes that fit the window are not enough: without the confirming pass the second
    /// one alone would answer `true`.
    #[test]
    fn ctxsw_timeout_confirms_a_pass_after_the_window() {
        let held: &[(u32, u32)] = &[(0, 0x9009_d006)];
        let moved: &[(u32, u32)] = &[(0, 0x9009_3006)];
        assert!(!stuck_on_6_windowed(
            &[held, held, held, moved],
            &[0, 99, 100],
            100
        ));
    }

    #[test]
    fn pfifo_sched_error_ctxsw_timeout_reads_status_w1c_and_records_fault() {
        struct RecSink(Option<(u32, u64)>);
        impl FatalFaultSink for RecSink {
            fn can_accept(&mut self) -> bool {
                self.0.is_none()
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
                self.0 = Some((xid_code, summary.faulting_inst_ptr().unwrap_or(0)));
            }
        }

        let mut gpu = FakeGpu::new();
        gpu.set(PFIFO_INTR_0, 0x4000_0100);
        gpu.set(PFIFO_INTR_RUNLIST, 0x0000_1fff);
        gpu.set(PFIFO_INTR_SCHED_ERROR, PFIFO_SCHED_ERROR_CTXSW_TIMEOUT);
        gpu.set(FECS_CURRENT_CTX, 0x8000_1234);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let mut out = ServiceOutcome::default();
        let mut sink = RecSink(None);
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .expect("service succeeds");

        assert_eq!(out.pfifo_serviced, 0x4000_0100);
        assert_eq!(out.pfifo_sched_error, PFIFO_SCHED_ERROR_CTXSW_TIMEOUT);
        assert_eq!(out.fatal_xid, XID_FIFO_CTXSW_TIMEOUT);
        assert_eq!(out.fatal_inst_ptr, 0x0000_0123_4000);
        assert_eq!(sink.0, Some((XID_FIFO_CTXSW_TIMEOUT, 0x0000_0123_4000)));
    }

    #[test]
    fn pbdma_interrupt_clears_per_pbdma_status_without_quarantining_pfifo() {
        struct PbdmaGpu {
            pbdma_i0: [u32; 14],
            pbdma_i1: [u32; 14],
            pfifo_other: u32,
            en0: u32,
        }
        impl PbdmaGpu {
            fn pbdma_mask(&self) -> u32 {
                let mut m = 0u32;
                for i in 0..14 {
                    if self.pbdma_i0[i] != 0 || self.pbdma_i1[i] != 0 {
                        m |= 1u32 << i;
                    }
                }
                m
            }
            fn pfifo0(&self) -> u32 {
                let mut v = self.pfifo_other;
                if self.pbdma_mask() != 0 {
                    v |= PFIFO_INTR_0_PBDMA_INTR;
                }
                v
            }
        }
        impl RegisterIo for PbdmaGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PMC_INTR_0 {
                    return Ok(if self.pfifo0() != 0 { PMC_BIT_PFIFO } else { 0 });
                }
                if offset == PMC_INTR_EN_0 {
                    return Ok(self.en0);
                }
                if offset == PFIFO_INTR_0 {
                    return Ok(self.pfifo0());
                }
                if offset == PFIFO_INTR_PBDMA_ID {
                    return Ok(self.pbdma_mask());
                }
                if offset >= PPBDMA_INTR_0_BASE {
                    let rel = offset - PPBDMA_INTR_0_BASE;
                    let idx = (rel / PPBDMA_STRIDE) as usize;
                    let sub = rel % PPBDMA_STRIDE;
                    if idx < 14 {
                        if sub == 0 {
                            return Ok(self.pbdma_i0[idx]);
                        }
                        if sub == 0x40 {
                            return Ok(self.pbdma_i1[idx]);
                        }
                    }
                }
                Ok(0)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    PFIFO_INTR_0 => self.pfifo_other &= !value,
                    PMC_INTR_EN_SET_0 => self.en0 |= value,
                    PMC_INTR_EN_CLEAR_0 => self.en0 &= !value,
                    _ if offset >= PPBDMA_INTR_0_BASE => {
                        let rel = offset - PPBDMA_INTR_0_BASE;
                        let idx = (rel / PPBDMA_STRIDE) as usize;
                        let sub = rel % PPBDMA_STRIDE;
                        if idx < 14 {
                            if sub == 0 {
                                self.pbdma_i0[idx] &= !value;
                            } else if sub == 0x40 {
                                self.pbdma_i1[idx] &= !value;
                            }
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
        }

        let mut gpu = PbdmaGpu {
            pbdma_i0: [0; 14],
            pbdma_i1: [0; 14],
            pfifo_other: 0,
            en0: PMC_BIT_PFIFO | PMC_BIT_PGRAPH,
        };
        gpu.pbdma_i0[2] = 0x0040_0000; // GPENTRY / METHOD error
        gpu.pbdma_i1[13] = 0x0000_0004;

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let out = svc
            .thread_service(&mut gpu)
            .expect("pbdma service succeeds");

        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.rearmed_mask, PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        assert_eq!(out.pbdma_id_mask, (1 << 2) | (1 << 13));
        assert_eq!(out.pbdma_intr0, 0x0040_0000);
        assert_eq!(out.pbdma_intr1, 0x0000_0004);
        assert_eq!(out.fatal_xid, XID_PBDMA_ERROR);
        assert_eq!(gpu.pbdma_mask(), 0);
    }

    #[test]
    fn pbdma_fatal_memdat_timeout_reads_status_inst_before_clear_and_records_xid32() {
        struct OrderedPbdmaGpu {
            i0: [u32; 14],
            i1: [u32; 14],
            status_inst: [u32; 14],
            en0: u32,
        }
        impl OrderedPbdmaGpu {
            fn pbdma_mask(&self) -> u32 {
                let mut m = 0u32;
                for i in 0..14 {
                    if self.i0[i] != 0 || self.i1[i] != 0 {
                        m |= 1u32 << i;
                    }
                }
                m
            }
        }
        impl RegisterIo for OrderedPbdmaGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PMC_INTR_0 {
                    return Ok(if self.pbdma_mask() != 0 {
                        PMC_BIT_PFIFO
                    } else {
                        0
                    });
                }
                if offset == PMC_INTR_EN_0 {
                    return Ok(self.en0);
                }
                if offset == PFIFO_INTR_0 {
                    return Ok(if self.pbdma_mask() != 0 {
                        PFIFO_INTR_0_PBDMA_INTR
                    } else {
                        0
                    });
                }
                if offset == PFIFO_INTR_PBDMA_ID {
                    return Ok(self.pbdma_mask());
                }
                if (PFIFO_PBDMA_STATUS_INST_BASE..PFIFO_PBDMA_STATUS_INST_BASE + 14 * 4)
                    .contains(&offset)
                {
                    let idx = ((offset - PFIFO_PBDMA_STATUS_INST_BASE) / 4) as usize;
                    return Ok(self.status_inst[idx]);
                }
                if offset >= PPBDMA_INTR_0_BASE {
                    let rel = offset - PPBDMA_INTR_0_BASE;
                    let idx = (rel / PPBDMA_STRIDE) as usize;
                    let sub = rel % PPBDMA_STRIDE;
                    if idx < 14 {
                        if sub == 0 {
                            return Ok(self.i0[idx]);
                        }
                        if sub == 0x40 {
                            return Ok(self.i1[idx]);
                        }
                    }
                }
                Ok(0)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    PMC_INTR_EN_SET_0 => self.en0 |= value,
                    PMC_INTR_EN_CLEAR_0 => self.en0 &= !value,
                    _ if offset >= PPBDMA_INTR_0_BASE => {
                        let rel = offset - PPBDMA_INTR_0_BASE;
                        let idx = (rel / PPBDMA_STRIDE) as usize;
                        let sub = rel % PPBDMA_STRIDE;
                        if idx < 14 {
                            if sub == 0 {
                                self.i0[idx] &= !value;
                            } else if sub == 0x40 {
                                self.i1[idx] &= !value;
                            }
                            // Simulate hardware unfreezing and switching out the channel
                            // as soon as the stalling PBDMA interrupt is cleared.
                            if self.i0[idx] == 0 && self.i1[idx] == 0 {
                                self.status_inst[idx] = 0;
                            }
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
        }

        struct VecSink {
            cap: usize,
            seen: std::vec::Vec<(u32, Option<u64>, u32, u32, u32)>,
        }
        impl FatalFaultSink for VecSink {
            fn can_accept(&mut self) -> bool {
                self.seen.len() < self.cap
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
                self.seen.push((
                    xid_code,
                    summary.faulting_inst_ptr(),
                    summary.exception,
                    summary.gpc_detail,
                    summary.warp_esr,
                ));
            }
        }

        let mut gpu = OrderedPbdmaGpu {
            i0: [0; 14],
            i1: [0; 14],
            status_inst: [0; 14],
            en0: PMC_BIT_PFIFO | PMC_BIT_PGRAPH,
        };
        gpu.i0[0] = 0x0000_0008; // NV_PPBDMA_INTR_0_MEMDAT_TIMEOUT
        gpu.status_inst[0] = 0x8003_4567;

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO | PMC_BIT_PGRAPH);
        let mut out = ServiceOutcome::default();
        let mut sink = VecSink {
            cap: 4,
            seen: std::vec::Vec::new(),
        };
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .expect("service succeeds");

        assert_eq!(out.stuck_mask, 0);
        assert_eq!(out.fatal_xid, XID_PBDMA_ERROR);
        assert_eq!(out.fatal_inst_ptr, 0x0000_3456_7000);
        assert_eq!(out.pbdma_id_mask, 1);
        assert_eq!(out.pbdma_intr0, 0x0000_0008);
        assert_eq!(gpu.pbdma_mask(), 0);
        assert_eq!(
            sink.seen,
            std::vec![(XID_PBDMA_ERROR, Some(0x0000_3456_7000), 0x8, 0, 1)]
        );
    }

    #[test]
    fn pbdma_method_error_drops_the_failed_method_before_the_interrupt() {
        const PBDMA: u32 = 0x4000; // PBDMA 2
        const METHOD: u32 = 0x400c0 + PBDMA;
        const DATA: u32 = 0x400c4 + PBDMA;
        const INTR_0: u32 = 0x40108 + PBDMA;
        /// `INTR_0` stays pending until slot 0 holds the NOP, if `method_error`.
        struct MethodGpu {
            boot0: u32,
            intr0: u32,
            method_error: bool,
            inst: u32,
            method: u32,
            en0: u32,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for MethodGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                let pending = self.intr0 != 0;
                Ok(match offset {
                    PMC_BOOT_0 => self.boot0,
                    PMC_INTR_0 if pending => PMC_BIT_PFIFO,
                    PMC_INTR_EN_0 => self.en0,
                    PFIFO_INTR_0 if pending => PFIFO_INTR_0_PBDMA_INTR,
                    PFIFO_INTR_PBDMA_ID if pending => 1 << 2,
                    METHOD => self.method,
                    0x2798 => self.inst, // NV_PFIFO_PBDMA_STATUS_INST(2)
                    INTR_0 => self.intr0,
                    _ => 0,
                })
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    PMC_INTR_EN_SET_0 => self.en0 |= value,
                    PMC_INTR_EN_CLEAR_0 => self.en0 &= !value,
                    METHOD => self.method = value,
                    INTR_0 if !self.method_error || self.method == 0x8040_0008 => {
                        self.intr0 &= !value;
                    }
                    _ => {}
                }
                if (0x40000..0x60000).contains(&offset) {
                    self.writes.push((offset, value));
                }
                Ok(())
            }
        }
        struct Sink(bool, u32);
        impl FatalFaultSink for Sink {
            fn can_accept(&mut self) -> bool {
                self.0
            }
            fn record(&mut self, _summary: PgraphExceptionSummary, xid_code: u32) {
                assert_eq!(xid_code, XID_PBDMA_ERROR);
                self.1 += 1;
            }
        }
        let run = |boot0, intr0, method_error, inst, room| {
            let mut gpu = MethodGpu {
                boot0,
                intr0,
                method_error,
                inst,
                method: 0xa001_0010,
                en0: PMC_BIT_PFIFO,
                writes: std::vec::Vec::new(),
            };
            let mut sink = Sink(room, 0);
            let mut out = ServiceOutcome::default();
            StormGuardedServicer::new(PMC_BIT_PFIFO)
                .thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
                .unwrap();
            (gpu.writes, sink.1, out.stuck_mask)
        };
        const GV100: u32 = 0x1400_00a1;
        const GP104: u32 = 0x1340_00a1;
        const INST: u32 = 0x8000_0abc;
        // Stock's writes for each interrupt bit: `_nv027740rm`, then `_nv028346rm`.
        for (boot0, bit) in [
            (GV100, 0x0010_0000),
            (GV100, 0x0020_0000),
            (GV100, 0x0200_0000),
            (GP104, 0x0020_0000),
            (GP104, 0x0200_0000),
        ] {
            let (writes, xids, stuck) = run(boot0, bit, true, INST, true);
            let stock = [(METHOD, 0x8040_0008), (DATA, 0), (INTR_0, bit)];
            assert_eq!(writes, stock, "{boot0:#x} {bit:#x}");
            assert_eq!((xids, stuck), (1, 0), "{boot0:#x} {bit:#x}");
        }
        // Stock leaves slot 0 alone for the other bits, and bit 20 is another error on Pascal.
        for (boot0, bit) in [(GV100, 0x8), (GV100, 0x0080_0000), (GP104, 0x0010_0000)] {
            let (writes, _, _) = run(boot0, bit, false, INST, true);
            assert_eq!(writes, [(INTR_0, bit)], "{boot0:#x} {bit:#x}");
        }
        // No channel: stock drops the method for bit 20 only.
        for bit in [0x0020_0000, 0x0200_0000] {
            assert_eq!(run(GV100, bit, false, 0, true).0, [(INTR_0, bit)]);
        }
        let dropped = [(METHOD, 0x8040_0008), (DATA, 0), (INTR_0, 0x0010_0000)];
        assert_eq!(run(GV100, 0x0010_0000, true, 0, true).0, dropped);
        // A failed register read has bits 20 and 25 set, but it says nothing about the method.
        let (writes, _, _) = run(GV100, 0xbad0_0100, false, INST, true);
        assert_eq!(writes, [(INTR_0, 0xbad0_0100)]);
        // No room to record the fault: everything stays as it is for the next pass.
        assert!(run(GV100, 0x0020_0000, true, INST, false).0.is_empty());
    }

    #[test]
    fn pbdma_fatal_resolves_channel_fallback_and_skips_stale_chsw_load_tsg() {
        // 1. ID_TYPE == CHID -> NV_PCCSR_CHANNEL_INST(chid)
        let mut gpu = FakeGpu::new();
        gpu.set(PFIFO_PBDMA_STATUS_INST_BASE + 4, 0);
        gpu.set(PFIFO_PBDMA_STATUS_BASE + 4, (1 << 13) | 42); // CHAN_STATUS=VALID, ID_TYPE=CHID, ID=42
        gpu.set(PCCSR_CHANNEL_INST_BASE + 42 * 8, 0x8000_0abc);
        assert_eq!(read_pbdma_faulting_ctx(&mut gpu, 1).unwrap(), 0x8000_0abc);

        // 2. ID_TYPE == TSGID -> NV_PPBDMA_CHANNEL(p) -> NV_PCCSR_CHANNEL_INST(chid)
        let mut gpu2 = FakeGpu::new();
        gpu2.set(PFIFO_PBDMA_STATUS_BASE + 8, (1 << 13) | (1 << 12) | 7); // VALID, TSGID=7
        gpu2.set(PPBDMA_CHANNEL_BASE + 2 * PPBDMA_STRIDE, 99);
        gpu2.set(PCCSR_CHANNEL_INST_BASE + 99 * 8, 0x8000_0def);
        assert_eq!(read_pbdma_faulting_ctx(&mut gpu2, 2).unwrap(), 0x8000_0def);

        // 3. CHAN_STATUS == CHSW_LOAD (5) with NEXT_ID_TYPE == TSGID must NOT read stale NV_PPBDMA_CHANNEL
        let mut gpu3 = FakeGpu::new();
        gpu3.set(
            PFIFO_PBDMA_STATUS_BASE + 12,
            (5 << 13) | (1 << 28) | (3 << 16),
        );
        gpu3.set(PPBDMA_CHANNEL_BASE + 3 * PPBDMA_STRIDE, 99);
        gpu3.set(PCCSR_CHANNEL_INST_BASE + 99 * 8, 0x8000_0def);
        assert_eq!(read_pbdma_faulting_ctx(&mut gpu3, 3).unwrap(), 0);

        // 4. CHAN_STATUS == CHSW_LOAD (5) with NEXT_ID_TYPE == CHID resolves NEXT_ID
        let mut gpu4 = FakeGpu::new();
        gpu4.set(PFIFO_PBDMA_STATUS_BASE + 12, (5 << 13) | (55 << 16));
        gpu4.set(PCCSR_CHANNEL_INST_BASE + 55 * 8, 0x8000_0555);
        assert_eq!(read_pbdma_faulting_ctx(&mut gpu4, 3).unwrap(), 0x8000_0555);
    }

    #[test]
    fn pbdma_fatal_respects_sink_backpressure_without_quarantining_pfifo() {
        struct CapSink {
            cap: usize,
            seen: std::vec::Vec<(u32, u32)>,
        }
        impl FatalFaultSink for CapSink {
            fn can_accept(&mut self) -> bool {
                self.seen.len() < self.cap
            }
            fn record(&mut self, summary: PgraphExceptionSummary, xid_code: u32) {
                self.seen.push((xid_code, summary.warp_esr));
            }
        }

        struct TwoPbdmaGpu {
            i0: [u32; 14],
            en0: u32,
        }
        impl TwoPbdmaGpu {
            fn mask(&self) -> u32 {
                let mut m = 0;
                for (i, &v) in self.i0.iter().enumerate() {
                    if v != 0 {
                        m |= 1u32 << i;
                    }
                }
                m
            }
        }
        impl RegisterIo for TwoPbdmaGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PMC_INTR_0 => Ok(if self.mask() != 0 { PMC_BIT_PFIFO } else { 0 }),
                    PMC_INTR_EN_0 => Ok(self.en0),
                    PFIFO_INTR_0 => Ok(if self.mask() != 0 {
                        PFIFO_INTR_0_PBDMA_INTR
                    } else {
                        0
                    }),
                    PFIFO_INTR_PBDMA_ID => Ok(self.mask()),
                    _ if offset >= PPBDMA_INTR_0_BASE => {
                        let rel = offset - PPBDMA_INTR_0_BASE;
                        let idx = (rel / PPBDMA_STRIDE) as usize;
                        let sub = rel % PPBDMA_STRIDE;
                        Ok(if idx < 14 && sub == 0 {
                            self.i0[idx]
                        } else {
                            0
                        })
                    }
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    PMC_INTR_EN_SET_0 => self.en0 |= value,
                    PMC_INTR_EN_CLEAR_0 => self.en0 &= !value,
                    _ if offset >= PPBDMA_INTR_0_BASE => {
                        let rel = offset - PPBDMA_INTR_0_BASE;
                        let idx = (rel / PPBDMA_STRIDE) as usize;
                        let sub = rel % PPBDMA_STRIDE;
                        if idx < 14 && sub == 0 {
                            self.i0[idx] &= !value;
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
        }

        let mut gpu = TwoPbdmaGpu {
            i0: [0; 14],
            en0: PMC_BIT_PFIFO,
        };
        gpu.i0[0] = 0x8;
        gpu.i0[2] = 0x8;

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO);
        let mut out = ServiceOutcome::default();
        let mut sink = CapSink {
            cap: 1,
            seen: std::vec::Vec::new(),
        };
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .expect("service succeeds");

        assert_eq!(sink.seen, std::vec![(XID_PBDMA_ERROR, 1 << 0)]);
        assert_eq!(out.pbdma_id_mask, 1 << 0);
        assert_eq!(gpu.i0[0], 0);
        assert_eq!(
            gpu.i0[2], 0x8,
            "deferred PBDMA must stay pending in hardware"
        );
        assert_eq!(svc.stuck_mask, 0, "deferred PFIFO must not be quarantined");
        assert_eq!(svc.active_mask, PMC_BIT_PFIFO);
    }

    #[test]
    fn pbdma_device_sw_method_and_bus_error_do_not_trigger_xid32() {
        struct CountSink(usize);
        impl FatalFaultSink for CountSink {
            fn can_accept(&mut self) -> bool {
                false
            }
            fn record(&mut self, _summary: PgraphExceptionSummary, _xid_code: u32) {
                self.0 += 1;
            }
        }
        struct RecordingGpu {
            base: FakeGpu,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl RegisterIo for RecordingGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.writes.push((offset, value));
                if offset == PPBDMA_INTR_0_BASE || offset == PPBDMA_INTR_0_BASE + PPBDMA_STRIDE {
                    let cur = self.base.get(offset);
                    self.base.set(offset, cur & !value);
                    return Ok(());
                }
                self.base.write32(offset, value)
            }
        }

        let mut gpu = RecordingGpu {
            base: FakeGpu::new(),
            writes: std::vec::Vec::new(),
        };
        gpu.base.set(PFIFO_INTR_0, PFIFO_INTR_0_PBDMA_INTR);
        gpu.base.set(PFIFO_INTR_PBDMA_ID, (1 << 0) | (1 << 1));
        gpu.base.set(PPBDMA_INTR_0_BASE, PPBDMA_INTR_0_DEVICE); // benign SW method
        gpu.base.set(PPBDMA_INTR_0_BASE + PPBDMA_STRIDE, u32::MAX); // unreadable bus error

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO);
        let mut out = ServiceOutcome::default();
        let mut sink = CountSink(0);
        svc.thread_service_into_with_sink(&mut gpu, &mut out, &mut sink)
            .expect("service succeeds");

        assert_eq!(sink.0, 0);
        assert_eq!(out.fatal_xid, 0);
        assert_eq!(out.pbdma_id_mask, 1 << 0);
        assert_eq!(out.pbdma_intr0, PPBDMA_INTR_0_DEVICE);
        assert_eq!(gpu.base.get(PPBDMA_INTR_0_BASE), 0);
        assert!(gpu
            .writes
            .contains(&(PPBDMA_INTR_0_BASE, PPBDMA_INTR_0_DEVICE)));
        assert!(!gpu
            .writes
            .iter()
            .any(|&(reg, _)| reg == PPBDMA_INTR_0_BASE + PPBDMA_STRIDE));
    }

    #[test]
    fn pfifo_detail_errors_and_bad_tsg_are_captured_accurately() {
        let mut gpu = FakeGpu::new();
        gpu.set(PFIFO_INTR_0, 0x0101_0101);
        gpu.set(PFIFO_INTR_BIND_ERROR, 0x03);
        gpu.set(PFIFO_INTR_SCHED_ERROR, 0x20); // BAD_TSG (not CTXSW_TIMEOUT)
        gpu.set(PFIFO_INTR_CHSW_ERROR, 0x02);
        gpu.set(PFIFO_INTR_LB_ERROR, 0x05);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PFIFO);
        let out = svc.thread_service(&mut gpu).expect("service succeeds");
        assert_eq!(out.pfifo_bind_error, 0x03);
        assert_eq!(out.pfifo_sched_error, 0x20);
        assert_eq!(out.pfifo_chsw_error, 0x02);
        assert_eq!(out.pfifo_lb_error, 0x05);
        assert_eq!(out.fatal_xid, 0);
        assert_eq!(out.stuck_mask, 0);
    }

    #[test]
    fn poll_non_replayable_mmu_fault_captures_and_clears_valid() {
        struct FaultGpu {
            regs: BTreeMap<u32, u32>,
            cleared: bool,
        }
        impl RegisterIo for FaultGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == MMU_FAULT_STATUS && (value & MMU_FAULT_STATUS_VALID) != 0 {
                    let cur = self.regs.get(&offset).copied().unwrap_or(0);
                    self.regs.insert(offset, cur & !MMU_FAULT_STATUS_VALID);
                    self.cleared = true;
                }
                Ok(())
            }
        }

        let mut gpu = FaultGpu {
            regs: BTreeMap::new(),
            cleared: false,
        };
        assert_eq!(poll_non_replayable_mmu_fault(&mut gpu).unwrap(), None);

        gpu.regs
            .insert(MMU_FAULT_STATUS, MMU_FAULT_STATUS_VALID | 0x2);
        gpu.regs.insert(MMU_FAULT_ADDR_LO, 0x1234_5001);
        gpu.regs.insert(MMU_FAULT_ADDR_HI, 0x0000_007f);
        gpu.regs.insert(MMU_FAULT_INST_LO, 0xabcd_0000);
        gpu.regs.insert(MMU_FAULT_INST_HI, 0x0000_0003);
        gpu.regs.insert(MMU_FAULT_INFO, 0xdead_beef);

        let f = poll_non_replayable_mmu_fault(&mut gpu)
            .unwrap()
            .expect("fault decoded");
        assert!(gpu.cleared);
        assert_eq!(f.fault_va, 0x0000_007f_1234_5000);
        assert_eq!(f.inst_ptr, 0x0000_0003_abcd_0000);
        assert_eq!(f.fault_info, 0xdead_beef);
        assert_eq!(f.fault_status, MMU_FAULT_STATUS_VALID | 0x2);
        assert_eq!(poll_non_replayable_mmu_fault(&mut gpu).unwrap(), None);

        // Bus-error all-ones detail reads return Err(0x65) without clearing.
        gpu.cleared = false;
        gpu.regs.insert(MMU_FAULT_STATUS, MMU_FAULT_STATUS_VALID);
        for r in [
            MMU_FAULT_ADDR_LO,
            MMU_FAULT_ADDR_HI,
            MMU_FAULT_INST_LO,
            MMU_FAULT_INST_HI,
            MMU_FAULT_INFO,
        ] {
            gpu.regs.insert(r, u32::MAX);
        }
        assert_eq!(
            poll_non_replayable_mmu_fault(&mut gpu),
            Err(NvStatus(0x0000_0065))
        );
        assert!(!gpu.cleared);

        // A single unreadable instance half (inst_hi == u32::MAX) must also reject without clearing.
        gpu.regs.insert(MMU_FAULT_ADDR_LO, 0x1234_5000);
        gpu.regs.insert(MMU_FAULT_ADDR_HI, 0x0000_007f);
        gpu.regs.insert(MMU_FAULT_INST_LO, 0x1234_5000);
        gpu.regs.insert(MMU_FAULT_INST_HI, u32::MAX);
        gpu.regs.insert(MMU_FAULT_INFO, 0x0000_0001);
        assert_eq!(
            poll_non_replayable_mmu_fault(&mut gpu),
            Err(NvStatus(0x0000_0065))
        );
        assert!(!gpu.cleared);
    }

    #[test]
    fn clear_pgraph_exceptions_captures_sm_global_esr() {
        let mut gpu = FakeGpu::new();
        gpu.set(PGRAPH_INTR, PGRAPH_INTR_EXCEPTION);
        gpu.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        gpu.set(PGRAPH_EXCEPTION1, 1 << 0);
        let base = 0x0050_4000;
        gpu.set(base + 0x508, 1);
        gpu.set(base + 0x614, 0x0001);
        gpu.set(base + 0x734, 0x0004);
        gpu.set(base + 0x7b4, 0x1c00);

        let mut svc = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let out = svc.thread_service(&mut gpu).expect("service succeeds");
        assert_eq!(out.pgraph_sm_global_esr, 0x1c05);
        // `base + 0x734 = 0x0004` is `MULTIPLE_WARP_ERRORS`, which now triggers Xid 13 RC.
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
    }

    #[test]
    fn pgraph_detail_aggregation_preserves_zero_gpc0_tpc0_across_passes_gp10x_and_volta() {
        /// Multi-pass mock GPU that serves a sequence of `PGRAPH_INTR_EXCEPTION` snapshots,
        /// advancing to the next snapshot each time `PGRAPH_INTR` is W1C-cleared.
        struct MultiPassPgraphGpu {
            boot0: u32,
            en0: u32,
            passes: std::vec::Vec<BTreeMap<u32, u32>>,
            idx: usize,
        }
        impl MultiPassPgraphGpu {
            fn active(&self) -> bool {
                self.idx < self.passes.len()
            }
        }
        impl RegisterIo for MultiPassPgraphGpu {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    PMC_BOOT_0 => Ok(self.boot0),
                    PMC_INTR_0 => Ok(if self.active() { PMC_BIT_PGRAPH } else { 0 }),
                    PMC_INTR_EN_0 => Ok(self.en0),
                    PGRAPH_INTR => Ok(if self.active() {
                        PGRAPH_INTR_EXCEPTION
                    } else {
                        0
                    }),
                    PGRAPH_FIFO => Ok(1),
                    _ => Ok(self
                        .passes
                        .get(self.idx)
                        .and_then(|m| m.get(&offset).copied())
                        .unwrap_or(0)),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    PMC_INTR_EN_SET_0 => self.en0 |= value,
                    PMC_INTR_EN_CLEAR_0 => self.en0 &= !value,
                    PGRAPH_INTR
                        if (value & PGRAPH_INTR_EXCEPTION) != 0 && self.idx < self.passes.len() =>
                    {
                        self.idx += 1;
                    }
                    _ => {}
                }
                Ok(())
            }
        }

        let gpc0_tpc0 = 0x0050_4000u32;
        let gpc0_tpc1 = 0x0050_4800u32;

        // Helper builders for GP10x (detail = (gpc << 28) | (tpc << 24), so GPC0/TPC0 == 0).
        let gp10x_fatal_tpc0 = || {
            let mut m = BTreeMap::new();
            m.insert(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            m.insert(PGRAPH_EXCEPTION1, 1);
            m.insert(FECS_CURRENT_CTX, 0x8000_0100);
            m.insert(gpc0_tpc0 + 0x508, 2);
            m.insert(gpc0_tpc0 + GP10X_SM_HWW_WARP_ESR, 0x0000_000f);
            m
        };
        let gp10x_benign_tpc1 = || {
            let mut m = BTreeMap::new();
            m.insert(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            m.insert(PGRAPH_EXCEPTION1, 1);
            m.insert(gpc0_tpc1 + 0x508, 2);
            m
        };

        // 1. GP10x: fatal GPC0/TPC0 (detail=0) followed by benign GPC0/TPC1 -> keeps 0.
        let mut gpu = MultiPassPgraphGpu {
            boot0: 0x1370_00a1,
            en0: PMC_BIT_PGRAPH,
            passes: std::vec![gp10x_fatal_tpc0(), gp10x_benign_tpc1()],
            idx: 0,
        };
        let out = StormGuardedServicer::new(PMC_BIT_PGRAPH)
            .thread_service(&mut gpu)
            .expect("gp10x fatal-then-benign succeeds");
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.pgraph_exception_detail, 0);
        assert!(out.pgraph_exception_detail_valid);
        assert!(out.pgraph_exception_detail_fatal);

        // 2. GP10x: benign GPC0/TPC1 followed by fatal GPC0/TPC0 (detail=0) -> reports 0.
        let mut gpu = MultiPassPgraphGpu {
            boot0: 0x1370_00a1,
            en0: PMC_BIT_PGRAPH,
            passes: std::vec![gp10x_benign_tpc1(), gp10x_fatal_tpc0()],
            idx: 0,
        };
        let out = StormGuardedServicer::new(PMC_BIT_PGRAPH)
            .thread_service(&mut gpu)
            .expect("gp10x benign-then-fatal succeeds");
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.pgraph_exception_detail, 0);
        assert!(out.pgraph_exception_detail_valid);
        assert!(out.pgraph_exception_detail_fatal);

        // Helper builders for Volta (GPC0/TPC0 with lrf_st=0 & g_esr=0 also yields detail == 0).
        let volta_fatal_tpc0 = || {
            let mut m = BTreeMap::new();
            m.insert(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            m.insert(PGRAPH_EXCEPTION1, 1);
            m.insert(FECS_CURRENT_CTX, 0x8000_0200);
            m.insert(gpc0_tpc0 + 0x508, 2);
            m.insert(gpc0_tpc0 + 0x730, 0x0000_000d); // SM0 warp ESR -> Xid 13, detail == 0
            m
        };
        let volta_benign_tpc1 = || {
            let mut m = BTreeMap::new();
            m.insert(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
            m.insert(PGRAPH_EXCEPTION1, 1);
            m.insert(gpc0_tpc1 + 0x508, 2);
            m.insert(gpc0_tpc1 + 0x358, 0x0020); // benign corrected LRF SBE -> detail 0x0100_0020
            m
        };

        // 3. Volta: fatal GPC0/TPC0 (detail=0) followed by benign GPC0/TPC1 -> keeps 0.
        let mut gpu = MultiPassPgraphGpu {
            boot0: 0x1400_00a1,
            en0: PMC_BIT_PGRAPH,
            passes: std::vec![volta_fatal_tpc0(), volta_benign_tpc1()],
            idx: 0,
        };
        let out = StormGuardedServicer::new(PMC_BIT_PGRAPH)
            .thread_service(&mut gpu)
            .expect("volta fatal-then-benign succeeds");
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.pgraph_exception_detail, 0);
        assert!(out.pgraph_exception_detail_valid);
        assert!(out.pgraph_exception_detail_fatal);

        // 4. Volta: benign GPC0/TPC1 followed by fatal GPC0/TPC0 (detail=0) -> reports 0.
        let mut gpu = MultiPassPgraphGpu {
            boot0: 0x1400_00a1,
            en0: PMC_BIT_PGRAPH,
            passes: std::vec![volta_benign_tpc1(), volta_fatal_tpc0()],
            idx: 0,
        };
        let out = StormGuardedServicer::new(PMC_BIT_PGRAPH)
            .thread_service(&mut gpu)
            .expect("volta benign-then-fatal succeeds");
        assert_eq!(out.fatal_xid, crate::gpu::rc_recovery::xid::GR_EXCEPTION);
        assert_eq!(out.pgraph_exception_detail, 0);
        assert!(out.pgraph_exception_detail_valid);
        assert!(out.pgraph_exception_detail_fatal);

        // 5. Volta single pass: fatal GPC0/TPC0 (detail=0) alongside benign GPC0/TPC1 -> keeps 0.
        let mut single = FakeGpu::new();
        single.set(PMC_BOOT_0, 0x1400_00a1);
        single.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        single.set(PGRAPH_EXCEPTION1, 1);
        single.set(FECS_CURRENT_CTX, 0x8000_0300);
        single.set(gpc0_tpc0 + 0x508, 2);
        single.set(gpc0_tpc0 + 0x730, 0x0000_000d);
        single.set(gpc0_tpc1 + 0x508, 2);
        single.set(gpc0_tpc1 + 0x358, 0x0020);
        let summary = clear_pgraph_exceptions(&mut single, false).unwrap();
        assert_eq!(summary.gpc_detail, 0);
        assert!(summary.gpc_detail_valid);
        assert!(summary.gpc_detail_fatal);
        assert_eq!(
            summary.fatal_xid_code(),
            Some(crate::gpu::rc_recovery::xid::GR_EXCEPTION)
        );

        // 6. Volta single pass: fatal global ESR on GPC0/TPC0 (detail=0) followed by
        //    warp ESR + uncorrectable ECC on GPC0/TPC1 keeps GPC0/TPC0 as first fatal detail
        //    while still capturing TPC1's warp_esr and sm_ecc_uncorrected.
        let mut first_fatal = FakeGpu::new();
        first_fatal.set(PMC_BOOT_0, 0x1400_00a1);
        first_fatal.set(PGRAPH_EXCEPTION, PGRAPH_EX_GPC);
        first_fatal.set(PGRAPH_EXCEPTION1, 1);
        first_fatal.set(FECS_CURRENT_CTX, 0x8000_0400);
        first_fatal.set(gpc0_tpc0 + 0x508, 2);
        first_fatal.set(gpc0_tpc0 + 0x734, 0x0004); // MULTIPLE_WARP_ERRORS on TPC0 (detail == 0)
        first_fatal.set(gpc0_tpc1 + 0x508, 2);
        first_fatal.set(gpc0_tpc1 + 0x358, 0x8000); // uncorrectable LRF ECC on TPC1
        first_fatal.set(gpc0_tpc1 + 0x730, 0x000d); // warp ESR on TPC1
        let summary2 = clear_pgraph_exceptions(&mut first_fatal, false).unwrap();
        assert_eq!(summary2.gpc_detail, 0);
        assert!(summary2.gpc_detail_valid);
        assert!(summary2.gpc_detail_fatal);
        assert_eq!(summary2.warp_esr, 0x000d);
        assert_eq!(summary2.sm_ecc_uncorrected, SM_ECC_UNIT_LRF);
        assert_eq!(
            summary2.fatal_xid_code(),
            Some(crate::gpu::rc_recovery::xid::DOUBLE_BIT_ECC)
        );
    }
}
