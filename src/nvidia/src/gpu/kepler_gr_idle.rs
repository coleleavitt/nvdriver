//! Kepler GK10x GR idle wait bits.
//!
//! The 470.256.02 graphics HAL installs two per-chip wait bodies for GK10x:
//! `grWaitIdle_GK104` (`_nv025373rm`, 907 B, slot `0xde0`) and
//! `grWaitIdleForSwMethod_GK104` (`_nv025371rm`, 599 B, slot `0xde8`), both by
//! `_nv003060rm`.  They are the only graphics-domain bodies in the 470's Kepler HAL
//! table (`analysis/closed-driver-470/evidence/Kepler470HalBodies.txt`).
//!
//! `[A]` Static 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! - `_nv025373rm` reads `0x400700` (ordering read), asks the graphics class
//!   `0xd334df00 | selector` for a busy flag, reads `0x409b00` and `0x40060c`,
//!   and calls HAL slot `+0xf90` for the context-switch query.  Bit 31 of `0x409b00`
//!   clear ends the wait; otherwise bit 0 of `0x40060c` or the control's busy flag
//!   keeps it waiting.  `_nv039876rm` supplies the timeout status `0x65`.
//! - `_nv025371rm` reads `0x400700`, masks with `0xffff_ff7e`, and calls the same
//!   HAL slot `+0xf90`.  With the masked word zero the wait ends; on timeout it
//!   also returns `0x65`.
//!
//! `[S]` nouveau `nvkm/engine/gr/gf100.c` `gf100_gr_wait_idle` and
//!   `nvkm/engine/fifo/gk104.c` `gk104_engn_status` (Linux v7.0) use the same
//!   `0x400700` ordering read, `0x40060c` bit 0, `0x409b00` bit 31, and `0x200`
//!   bit 12 GR-enable gate.
//!
//! This only decodes values and builds poll operations.  Nothing here reads or
//! writes a register, and nothing calls it yet.
use crate::gpu::legacy_hal::{readable_u32, MmioOp};

/// `NV_PGRAPH_STATUS` (`0x409b00`): GR engine busy flag.
pub const GR_STATUS: u32 = 0x409_b00;
pub const GR_BUSY: u32 = 1 << 31;

/// `0x40060c` bit 0: GR work still pending.
pub const PENDING: u32 = 0x400_60c;
pub const PENDING_BUSY: u32 = 1 << 0;

/// `0x400700`: ordering read for the engine status, and the software-method wait word.
pub const FLUSH: u32 = 0x400_700;
/// `grWaitIdleForSwMethod_GK104` ignores bits 0 and 7 (`and 0xffffff7e`).
pub const SW_METHOD_BUSY: u32 = 0xffff_ff7e;

/// `NV_ERR_TIMEOUT`, the status both 470 bodies return when the wait expires.
pub const TIMEOUT: u32 = 0x65;

/// Outcome of one wait iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    Idle,
    Pending,
    TimedOut,
}

/// `grWaitIdle_GK104` (`_nv025373rm`).  `gr_status` comes from `GR_STATUS`,
/// `pending` from `PENDING`, `busy_query` is the graphics-control busy flag,
/// `ctxsw_active` is the HAL `+0xf90` answer, and `expired` is the
/// `_nv039876rm` timeout check.  Unreadable BAR0 words are refused.
pub const fn wait_idle(
    gr_status: u32,
    pending: u32,
    busy_query: bool,
    ctxsw_active: bool,
    expired: bool,
) -> Option<Wait> {
    if !readable_u32(gr_status) || !readable_u32(pending) {
        return None;
    }
    if gr_status & GR_BUSY == 0 || !ctxsw_active {
        return Some(Wait::Idle);
    }
    if pending & PENDING_BUSY == 0 && !busy_query {
        return Some(Wait::Idle);
    }
    if expired {
        return Some(Wait::TimedOut);
    }
    Some(Wait::Pending)
}

/// `grWaitIdleForSwMethod_GK104` (`_nv025371rm`).  `flush` comes from `FLUSH`,
/// `ctxsw_active` is the HAL `+0xf90` answer, and `expired` is the timeout check.
/// Unreadable BAR0 words are refused.
pub const fn wait_idle_for_sw_method(
    flush: u32,
    ctxsw_active: bool,
    expired: bool,
) -> Option<Wait> {
    if !readable_u32(flush) {
        return None;
    }
    if !ctxsw_active || flush & SW_METHOD_BUSY == 0 {
        return Some(Wait::Idle);
    }
    if expired {
        return Some(Wait::TimedOut);
    }
    Some(Wait::Pending)
}

/// Poll for `GR_BUSY` to clear.
pub const fn idle_poll() -> MmioOp {
    MmioOp::Poll32 {
        reg: GR_STATUS,
        mask: GR_BUSY,
        expect: 0,
    }
}

/// Poll for `PENDING_BUSY` to clear.
pub const fn pending_poll() -> MmioOp {
    MmioOp::Poll32 {
        reg: PENDING,
        mask: PENDING_BUSY,
        expect: 0,
    }
}

/// Poll for the `grWaitIdleForSwMethod_GK104` bits to clear.
pub const fn sw_method_poll() -> MmioOp {
    MmioOp::Poll32 {
        reg: FLUSH,
        mask: SW_METHOD_BUSY,
        expect: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gr_wait_idle_checks_the_busy_pending_and_context_switch_bits() {
        assert_eq!(
            wait_idle(0x8000_0000, 0x0000_0001, true, true, false),
            Some(Wait::Pending)
        );
        // Bit 31 clear: GR is idle even with pending and a busy control answer.
        assert_eq!(
            wait_idle(0x4000_0000, 1, true, true, false),
            Some(Wait::Idle)
        );
        // The HAL context-switch query false also ends the wait.
        assert_eq!(
            wait_idle(0x8000_0000, 1, true, false, false),
            Some(Wait::Idle)
        );
        // Neither pending nor the control busy flag: idle.
        assert_eq!(
            wait_idle(0x8000_0000, 0, false, true, false),
            Some(Wait::Idle)
        );
        // The control busy flag alone keeps the wait going.
        assert_eq!(
            wait_idle(0x8000_0000, 0, true, true, false),
            Some(Wait::Pending)
        );
        assert_eq!(
            wait_idle(0x8000_0000, 1, true, true, true),
            Some(Wait::TimedOut)
        );
    }

    #[test]
    fn sw_method_wait_ignores_bits_0_and_7() {
        assert_eq!(wait_idle_for_sw_method(0x81, true, false), Some(Wait::Idle));
        // Bit 2 is the GO_IDLE / graphics busy bit checked by nouveau gf100.c.
        assert_eq!(
            wait_idle_for_sw_method(0x04, true, false),
            Some(Wait::Pending)
        );
        assert_eq!(
            wait_idle_for_sw_method(0x8000_0000, true, false),
            Some(Wait::Pending)
        );
        assert_eq!(
            wait_idle_for_sw_method(0x04, false, false),
            Some(Wait::Idle)
        );
        assert_eq!(
            wait_idle_for_sw_method(0x04, true, true),
            Some(Wait::TimedOut)
        );
    }

    #[test]
    fn unreadable_words_are_refused() {
        assert_eq!(wait_idle(u32::MAX, 0, false, false, false), None);
        assert_eq!(
            wait_idle(0x8000_0000, 0xbadf_1000, false, false, false),
            None
        );
        assert_eq!(wait_idle_for_sw_method(u32::MAX, true, false), None);
        assert_eq!(wait_idle_for_sw_method(0xbadf_1000, true, false), None);
    }

    #[test]
    fn poll_ops_pin_the_registers_and_masks() {
        assert_eq!(
            idle_poll(),
            MmioOp::Poll32 {
                reg: 0x409_b00,
                mask: 0x8000_0000,
                expect: 0,
            }
        );
        assert_eq!(
            pending_poll(),
            MmioOp::Poll32 {
                reg: 0x400_60c,
                mask: 1,
                expect: 0,
            }
        );
        assert_eq!(
            sw_method_poll(),
            MmioOp::Poll32 {
                reg: 0x400_700,
                mask: 0xffff_ff7e,
                expect: 0,
            }
        );
        assert_eq!(TIMEOUT, 0x65);
    }
}
