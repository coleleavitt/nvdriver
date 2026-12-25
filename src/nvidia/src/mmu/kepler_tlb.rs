//! Kepler GK10x TLB invalidate register values and completion judgement.
//!
//! The 470.256.02 GMMU HAL for Kepler GK10x installs three slots that work
//! together on `NV_PFB_PRI_MMU_CTRL` (`0x100c80`), `INVALIDATE_PDB` (`0x100cb8`)
//! and `INVALIDATE` (`0x100cbc`), and never touches `0x100cec` (Pascal's upper
//! PDB register).
//!
//! `[A]` Static NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`),
//! verified with `native_function_study` by `_nv` symbol and full-body
//! `objdump -dr -M intel` plus `readelf -rW` relocations:
//! - Installer chain: `_nv003588rm` (`0x8b0a70`, 331 B) allocates the GMMU HAL
//!   object and calls `_nv002879rm` (`0x8b0a10`, 81 B), which runs base table
//!   `_nv002897rm` and then the chip-specific overrides `_nv003112rm`
//!   (`0x8aaaa0`, 12684 B) and `_nv003113rm` (`0x8adc30`, 9683 B).
//!   `_nv003112rm` tests `w10 = *(u16 *)(desc + 0x10)` as `t10 = w10 >> 5` and
//!   `b10 = w10 & 31` (`1 << b10` bitmasks). Kepler-only big-page function
//!   `_nv030945rm` (`0x34b100`, 244 B, writes `0x17e8c0` bit 1 for 64 KiB pages
//!   rather than Maxwell's `0x17e264`) is selected in sibling installer
//!   `_nv003077rm` (`0x881af0..0x881f23`) exactly when `t10 == 0` and `b10` is in
//!   mask `0x00fb_8000` = bits `{15,16,17,19,20,21,22,23}`. Evaluating
//!   `_nv003112rm` for every `w10` in that Kepler set (and sweeping `w12 =
//!   *(u16 *)(desc + 0x12)`) yields one unique triple:
//!   - HAL slot `+0x458` = `_nv021814rm` (`0x417740`, 191 B): PRI FIFO space
//!     wait, loops while `0x100c80 & 0xff_0000 == 0` (`test eax, 0xff0000`),
//!     returns `0` once nonzero (abort branches `0x10` and `0xf` as below).
//!   - HAL slot `+0x460` = `_nv021829rm` (`0x417800`, 255 B): TLB trigger.
//!   - HAL slot `+0x610` = `_nv022120rm` (`0x417e20`, 46 B): PDB word write.
//! - `_nv022120rm` writes only `0x100cb8` (via write helper `_nv035993rm`,
//!   `0x440cf0`, 395 B, register in `ecx`, value in `r8d`) with
//!   `r8d = ((addr >> 12) << 4) | ((flags << 1) & 2)` from `u64 [rdx]` and
//!   `u32 [rdx+8]`. It never writes `0x100cec`. `_nv022121rm` (`0x419e50`, 101 B),
//!   which additionally writes `0x100cec = (addr >> 40) & 0xfffff`, is installed
//!   into `+0x610` only for `t10 == 1` and masks `0x2000_043f` / `0x003e_be00`
//!   branches (Pascal-class MMU), never for the Kepler `t10 == 0` bits above.
//! - `_nv021829rm` (`0x417800`, 255 B):
//!   - reads trigger word `t = [param+0x10]`; if `t & 2 == 0` (`test r8b, 0x2`),
//!     calls `[[arg1+0x250]+0x610]` (`_nv022120rm` on Kepler) first, so
//!     `0x100cb8` is skipped for `ALL_PDB`; if `t & 2 != 0` that call is skipped.
//!   - writes `0x100cbc = t` (`_nv035993rm`).
//!   - polls `0x100c80` via read helper `_nv035988rm` (`0x440ee0`, 130 B;
//!     register in `ecx`, result in `eax`, `test ah, 0x80` at `0x4178c2`):
//!     - bit 15 set -> `xor eax, eax` returns `0` (`NV_OK`) immediately, before
//!       any reset/lost/timeout check (even for `0xffff_ffff`).
//!     - bit 15 clear and reset condition (`arg0 == 0`, or `qword [arg0+0xad0] &
//!       0xffff_0000_0000 != 0`, or byte `[arg0+0xad5] != 0`, or byte
//!       `[arg0+0xafe] != 0`) -> returns `0x10` (`0x4178d8`).
//!     - else bit 15 clear and GPU-lost condition (byte `[arg0+0xad0] == 0`, or
//!       byte `[arg0+0xad4] != 0`, which the previous mask already catches) ->
//!       returns `0x0f` (`0x4178f0`).
//!     - else calls `_nv039876rm` (`0x446840`, 355 B; timeout helper, takes
//!       timeout struct `param+0x18`); returns its `eax` unchanged if nonzero.
//!     - else calls `_nv033319rm` (`0x996f80`, 2-byte `repz ret` no-op) and loops.
//! - Upper wrapper `_nv022019rm` (`0x417900`, 807 B) zeroes the parameter block,
//!   calls slot `+0x458` first, ORs `0x8000_0001` into `param+0x10`, sets/clears
//!   bit 1 (`0x2`) and sets bit 2 (`0x4`) for hub-only, then calls slot `+0x460`.
//!   It does not call LTC helpers `_nv030933rm` (`0x17e924` bit 28) or
//!   `_nv030935rm` (`0x17e840` bit 2 / `0x17e900` bit 9): those are LTC HAL slots
//!   from `_nv003077rm`, not part of the GMMU TLB invalidate slot chain, and are
//!   intentionally not covered here.
//!
//! `[S]` nouveau (Linux master): `nvkm/subdev/mmu/vmmgk104.c` `gk104_vmm_16` and
//!   `gk104_vmm_17` both use `gf100_vmm_flush` and `gf100_vmm_invalidate_pdb` from
//!   `nvkm/subdev/mmu/vmmgf100.c`. `gf100_vmm_invalidate` waits for
//!   `0x100c80 & 0x00ff_0000` nonzero, skips `invalidate_pdb` when `type & 2`
//!   (`ALL_PDB`), otherwise writes `0x100cb8 = ((addr >> 12) << 4) | aperture`
//!   (`gf100_vmm_invalidate_pdb` writes `0x100cb8` only), writes `0x100cbc =
//!   0x8000_0000 | type`, and waits for `0x100c80 & 0x8000`. Status names `0xf` =
//!   `NV_ERR_GPU_IS_LOST`, `0x10` = `NV_ERR_GPU_IN_FULLCHIP_RESET`, `0x65` =
//!   `NV_ERR_TIMEOUT` match `nvstatuscodes.h` (`src/common/sdk/nvidia/inc`).
//!
//! `[O]` No new on-card words: nothing here has been run on hardware.
//!
//! Relation to `legacy_hal::mmu_v1::encode_tlb_invalidate_mmio` (580 Maxwell):
//! the `0x100cb8` word formula, `TRIGGER` bit 31, type bits 0/1/2 and final
//! `0x100c80` poll `0x8000` are identical, and for `all_pdb == false` (with
//! `sys_membar = false`, `ack_type = 0`) the trace is byte-for-byte the same.
//! Differences here: `0x100cb8` is omitted when `ALL_PDB` (`type` bit 1) is set
//! (470 `_nv021829rm` skips slot `+0x610`), bits 6 and 7:8 from Maxwell are not
//! encoded by `trigger_word` (use `tlb_type` raw bits via `trigger_word` if a
//! caller supplies them), and the pure poll judgement models `_nv021829rm`'s
//! exact branch order and status codes rather than `exec_mmio_ops`'s timeout.
//!
//! Only builds values and `MmioOp` records. Nothing here reads or writes a
//! register, and nothing calls it yet.
pub use crate::gpu::legacy_hal::mmu_v1::{
    MMU_CTRL_PRI_FIFO_EMPTY, NV_PFB_PRI_MMU_CTRL, NV_PFB_PRI_MMU_INVALIDATE,
    NV_PFB_PRI_MMU_INVALIDATE_PDB,
};
pub use crate::gpu::legacy_hal::mmu_v2_pascal::MMU_CTRL_PRI_FIFO_SPACE;
use crate::gpu::legacy_hal::MmioOp;

/// Bit 31 of `0x100cbc` (`INVALIDATE_TRIGGER`): commit the invalidate.
pub const TRIGGER: u32 = 1 << 31;
/// Bit 0 of `0x100cbc` type (`PAGE_ALL` in nouveau `gf100_vmm_flush`).
pub const PAGE_ALL: u32 = 1 << 0;
/// Bit 1 of `0x100cbc` (`ALL_PDB`): also skips the `0x100cb8` PDB write.
pub const ALL_PDB: u32 = 1 << 1;
/// Bit 2 of `0x100cbc` (`HUB_ONLY` in nouveau `gf100_vmm_flush`).
pub const HUB_TLB_ONLY: u32 = 1 << 2;

/// `NV_OK`.
pub const NV_OK: u32 = 0;
/// `NV_ERR_GPU_IS_LOST` (`0x4178f1: mov eax, 0xf`).
pub const NV_ERR_GPU_IS_LOST: u32 = 0x0f;
/// `NV_ERR_GPU_IN_FULLCHIP_RESET` (`0x4178d9: mov eax, 0x10`).
pub const NV_ERR_GPU_IN_FULLCHIP_RESET: u32 = 0x10;
/// `NV_ERR_TIMEOUT`, the usual nonzero status from `_nv039876rm`.
pub const NV_ERR_TIMEOUT: u32 = 0x65;

/// Outcome of one `_nv021829rm` poll iteration on `0x100c80`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollState {
    /// `0x100c80` bit 15 set: `_nv021829rm` returns `0` immediately.
    Done,
    /// Bit 15 clear and no abort/timeout: stock runs `_nv033319rm` (no-op) and
    /// reads `0x100c80` again.
    Pending,
    /// Reset/lost flags from the `0x10` branch (`NV_ERR_GPU_IN_FULLCHIP_RESET`).
    FullchipReset,
    /// GPU-lost branch (`NV_ERR_GPU_IS_LOST`).
    GpuLost,
    /// Nonzero status returned by `_nv039876rm` (`0x65` on timeout).
    Error(u32),
}

impl PollState {
    /// RM status code produced by `_nv021829rm` for this state, or `None` when
    /// the loop keeps polling (`Pending`).
    pub const fn status(self) -> Option<u32> {
        match self {
            PollState::Done => Some(NV_OK),
            PollState::Pending => None,
            PollState::FullchipReset => Some(NV_ERR_GPU_IN_FULLCHIP_RESET),
            PollState::GpuLost => Some(NV_ERR_GPU_IS_LOST),
            PollState::Error(status) => Some(status),
        }
    }
}

/// Exact `_nv022120rm` (`0x100cb8`) value word: `shr r8, 0xc`, `shl r8d, 4` on
/// `u64` `pdb_phys`, `or` with `(pdb_flags << 1) & 2` (`add eax, eax; and eax, 2`).
/// Only address bits 12..39 of `pdb_phys` fit the 32-bit MMIO word; bits 40 and
/// above (and offset bits 0..11) drop out.
pub const fn pdb_word(pdb_phys: u64, pdb_flags: u32) -> u32 {
    (((pdb_phys >> 12) as u32) << 4) | ((pdb_flags & 1) << 1)
}

/// `Write32` of [`pdb_word`] to `NV_PFB_PRI_MMU_INVALIDATE_PDB` (`0x100cb8`).
pub const fn pdb_write(pdb_phys: u64, pdb_flags: u32) -> MmioOp {
    MmioOp::Write32 {
        reg: NV_PFB_PRI_MMU_INVALIDATE_PDB,
        val: pdb_word(pdb_phys, pdb_flags),
    }
}

/// Trigger word `0x8000_0000 | tlb_type` (nouveau `0x100cbc` write and
/// `_nv022019rm`'s `or [param+0x10], 0x80000001` base).
pub const fn trigger_word(tlb_type: u32) -> u32 {
    TRIGGER | tlb_type
}

/// `_nv021829rm`'s own MMIO effect once it writes `trigger` to `0x100cbc` (its
/// optional `0x100cb8` write is separate in `pdb_write` / `invalidate_trace`).
///
/// `MmioOp::Poll32` matches `value & mask == expect` and `exec_mmio_ops` also
/// treats `0xffff_ffff` as `BusLost`; stock `_nv021829rm` itself only tests bit
/// 15 (`poll_state` below). Prefer `poll_state` when judging stock status words.
pub const fn trigger_poll_mmio(trigger: u32) -> [MmioOp; 2] {
    [
        MmioOp::Write32 {
            reg: NV_PFB_PRI_MMU_INVALIDATE,
            val: trigger,
        },
        MmioOp::Poll32 {
            reg: NV_PFB_PRI_MMU_CTRL,
            mask: MMU_CTRL_PRI_FIFO_EMPTY,
            expect: MMU_CTRL_PRI_FIFO_EMPTY,
        },
    ]
}

/// Fixed-capacity trace of one TLB invalidate (`pdb_write` optional when
/// `ALL_PDB` is set, followed by `trigger_poll_mmio`). Read the trace with
/// `as_slice` (or `ops[..len]` inside this crate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbInvalidateOps {
    pub ops: [MmioOp; 3],
    len: usize,
}

impl TlbInvalidateOps {
    pub fn as_slice(&self) -> &[MmioOp] {
        &self.ops[..self.len]
    }
}

/// Kepler `_nv022120rm` + `_nv021829rm` trace for a trigger word built from
/// `tlb_type`: when `trigger & ALL_PDB != 0`, `_nv021829rm` skips slot `+0x610`
/// (`0x100cb8`) and only emits the two trigger/poll ops.
pub fn invalidate_trace(pdb_phys: u64, pdb_flags: u32, tlb_type: u32) -> TlbInvalidateOps {
    let trigger = trigger_word(tlb_type);
    let [write, poll] = trigger_poll_mmio(trigger);
    if trigger & ALL_PDB != 0 {
        TlbInvalidateOps {
            ops: [write, poll, poll],
            len: 2,
        }
    } else {
        TlbInvalidateOps {
            ops: [pdb_write(pdb_phys, pdb_flags), write, poll],
            len: 3,
        }
    }
}

/// Pre-trigger PRI FIFO space check of slot `+0x458` (`_nv021814rm`):
/// `test eax, 0xff0000` nonzero on a `0x100c80` read. Unlike 580
/// `mmu_v1::invalidate_space` (which also rejects `u32::MAX`), 470 `_nv021814rm`
/// only tests the mask bits.
pub const fn pri_fifo_space(ctrl: u32) -> bool {
    ctrl & MMU_CTRL_PRI_FIFO_SPACE != 0
}

/// Pure `_nv021829rm` poll-iteration judgement. `ctrl` is the word read from
/// `0x100c80`; stock only tests bit 15 (`test ah, 0x80`) on it, so `0xffff_ffff`
/// also has bit 15 set and completes. `fullchip_reset` is the combined `0x10`
/// condition (`arg0 == 0`, `qword [arg0+0xad0] & 0xffff_0000_0000 != 0` — which
/// covers bytes `+0xad4` and `+0xad5` — or byte `[arg0+0xafe] != 0`); `gpu_lost`
/// is the remaining GPU-lost flag (byte `[arg0+0xad0] == 0`); `timeout_status`
/// is `_nv039876rm`'s return (`Some(s)` with `s != 0` when it reported an
/// error/timeout, `None` or `Some(0)` when it returned `0`).
pub const fn poll_state(
    ctrl: u32,
    fullchip_reset: bool,
    gpu_lost: bool,
    timeout_status: Option<u32>,
) -> PollState {
    if ctrl & MMU_CTRL_PRI_FIFO_EMPTY != 0 {
        PollState::Done
    } else if fullchip_reset {
        PollState::FullchipReset
    } else if gpu_lost {
        PollState::GpuLost
    } else if let Some(status) = timeout_status {
        if status != 0 {
            PollState::Error(status)
        } else {
            PollState::Pending
        }
    } else {
        PollState::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::legacy_hal::mmu_v1::{self, TlbInvalidateParams};

    fn write(reg: u32, val: u32) -> MmioOp {
        MmioOp::Write32 { reg, val }
    }

    #[test]
    fn pdb_word_matches_shr12_shl4_and_flags_bit0() {
        assert_eq!(pdb_word(0x802_0000, 0), 0x0008_0200);
        assert_eq!(pdb_word(0x802_0000, 1), 0x0008_0202);
        assert_eq!(pdb_word(0x802_0000, 2), 0x0008_0200);
        assert_eq!(pdb_word(0x802_0000, u32::MAX), 0x0008_0202);
        assert_eq!(pdb_word(u64::MAX, 1), 0xffff_fff2);
        // Bit 39 is the highest address bit kept; bit 40 shifts into bit 32 and drops.
        assert_eq!(pdb_word(1u64 << 39, 0), 0x8000_0000);
        assert_eq!(pdb_word(1u64 << 40, 0), 0);
        // Bit 44 also drops out.
        assert_eq!(pdb_word((1u64 << 44) | 0x1234_5000, 0), 0x0012_3450);
        assert_eq!(
            pdb_write(0x802_0000, 1),
            write(NV_PFB_PRI_MMU_INVALIDATE_PDB, 0x0008_0202)
        );
    }

    #[test]
    fn trigger_words_and_trace_match_kepler_and_470_wrappers() {
        assert_eq!(trigger_word(PAGE_ALL), 0x8000_0001);
        assert_eq!(trigger_word(PAGE_ALL | HUB_TLB_ONLY), 0x8000_0005);
        assert_eq!(trigger_word(ALL_PDB), 0x8000_0002);
        let done = MmioOp::Poll32 {
            reg: NV_PFB_PRI_MMU_CTRL,
            mask: MMU_CTRL_PRI_FIFO_EMPTY,
            expect: MMU_CTRL_PRI_FIFO_EMPTY,
        };
        assert_eq!(
            trigger_poll_mmio(0x8000_0001),
            [write(0x10_0cbc, 0x8000_0001), done]
        );

        let single = invalidate_trace(0x802_0000, 0, PAGE_ALL);
        assert_eq!(single.len, 3);
        assert_eq!(
            single.as_slice(),
            [
                write(0x10_0cb8, 0x0008_0200),
                write(0x10_0cbc, 0x8000_0001),
                done
            ]
        );
        // With sys_membar=false and ack_type=0, single-PDB flush is identical to
        // the shared Maxwell mmu_v1 trace.
        assert_eq!(
            single.as_slice(),
            &mmu_v1::encode_tlb_invalidate_mmio(TlbInvalidateParams {
                pdb_phys: 0x802_0000,
                pdb_is_sysmem: false,
                all_va: true,
                all_pdb: false,
                hubtlb_only: false,
                sys_membar: false,
                ack_type: 0,
            })[..]
        );

        // ALL_PDB: 470 _nv021829rm skips slot +0x610 (0x100cb8), unlike mmu_v1.
        let all_pdb = invalidate_trace(0x802_0000, 0, PAGE_ALL | ALL_PDB);
        assert_eq!(all_pdb.len, 2);
        assert_eq!(all_pdb.as_slice(), [write(0x10_0cbc, 0x8000_0003), done]);
        assert_eq!(
            mmu_v1::encode_tlb_invalidate_mmio(TlbInvalidateParams {
                pdb_phys: 0x802_0000,
                pdb_is_sysmem: false,
                all_va: true,
                all_pdb: true,
                hubtlb_only: false,
                sys_membar: false,
                ack_type: 0,
            })[0],
            write(0x10_0cb8, 0x0008_0200)
        );

        // Sysmem PDB aperture bit in 0x100cb8 when ALL_PDB is clear.
        let sysmem = invalidate_trace(0x802_0000, 1, PAGE_ALL);
        assert_eq!(sysmem.as_slice()[0], write(0x10_0cb8, 0x0008_0202));
    }

    #[test]
    fn pri_fifo_space_tests_bits_23_16_only() {
        assert!(pri_fifo_space(0x0020_8001));
        assert!(pri_fifo_space(u32::MAX));
        assert!(!pri_fifo_space(0x0000_8000));
        assert!(!pri_fifo_space(0x0000_0001));
        // Contrast: 580 invalidate_space additionally rejects u32::MAX.
        assert!(!mmu_v1::invalidate_space(u32::MAX));
    }

    #[test]
    fn poll_state_follows_stock_branch_priority() {
        // Bit 15 set wins over every abort/timeout flag, including 0xffff_ffff.
        for ctrl in [0x8000, 0x0020_8001, u32::MAX] {
            let s = poll_state(ctrl, true, true, Some(NV_ERR_TIMEOUT));
            assert_eq!(s, PollState::Done);
            assert_eq!(s.status(), Some(NV_OK));
        }

        // Bit 15 clear: 0x10 fullchip reset outranks GPU-lost and timeout.
        let s = poll_state(0, true, true, Some(NV_ERR_TIMEOUT));
        assert_eq!(s, PollState::FullchipReset);
        assert_eq!(s.status(), Some(NV_ERR_GPU_IN_FULLCHIP_RESET));

        // Bit 15 clear, no fullchip reset: 0xf GPU-lost outranks timeout.
        let s = poll_state(1, false, true, Some(NV_ERR_TIMEOUT));
        assert_eq!(s, PollState::GpuLost);
        assert_eq!(s.status(), Some(NV_ERR_GPU_IS_LOST));

        // Timeout helper nonzero status returned verbatim (e.g. 0x65).
        let s = poll_state(0x4000, false, false, Some(NV_ERR_TIMEOUT));
        assert_eq!(s, PollState::Error(NV_ERR_TIMEOUT));
        assert_eq!(s.status(), Some(NV_ERR_TIMEOUT));

        // _nv039876rm returned 0 (or no timeout input): keep polling.
        for to in [None, Some(0)] {
            let s = poll_state(0, false, false, to);
            assert_eq!(s, PollState::Pending);
            assert_eq!(s.status(), None);
        }
    }
}
