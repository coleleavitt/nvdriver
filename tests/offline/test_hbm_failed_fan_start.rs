#![allow(unused_unsafe)] // The kernel's FFI calls are safe functions here.
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{hbm_clock::*, registers::RegisterIo};
use std::cell::{Cell, RefCell};

const STOCK: u32 = 0x0001_4102;
const RAISED: u32 = 0x0001_4e02;

thread_local! {
    static REQUESTED: Cell<u8> = const { Cell::new(0) };
    static UNKNOWN: Cell<bool> = const { Cell::new(false) };
    static LOGS: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
}

mod rmapi_node {
    pub fn hbm_clock_unknown(_: u32) -> bool {
        super::UNKNOWN.get()
    }
    pub fn set_hbm_clock_unknown(_: u32, unknown: bool) {
        super::UNKNOWN.set(unknown);
    }
    pub fn hbm_sched_held_mask(_: u32) -> u32 {
        0
    }
}

fn nv_rs_pci_gpu_id(_: u32) -> u32 {
    0
}
fn nv_rs_os_busy_us(_: u32) {}
fn nv_rs_rmapi_node_trylock() -> i32 {
    panic!("no scheduler hold to release")
}
fn nv_rs_rmapi_node_unlock() {}
fn restore_hbm_pfifo_sched(_: &mut LockedGpuRegisters, _: u32, _: u32, _: u32) {}
fn nv_rs_hbm_clock_log(_: u32, _: u32, _: u32, to_ndiv: u32, _: u32) {
    LOGS.with_borrow_mut(|logs| logs.push((HbmOutcome::Unlocked as u32, to_ndiv)));
}
fn nv_rs_hbm_clock_outcome_log(outcome: u32, requested: u32, _: u32, _: u32, _: u32, _: u32) {
    LOGS.with_borrow_mut(|logs| logs.push((outcome, requested)));
}
fn effective_v100_hbm_ndiv(_: u32) -> HbmNdivSnapshot {
    HbmNdivSnapshot { ndiv: REQUESTED.get(), map_entry: None, map_hash: 0, global_gen: 0, map_gen: 0 }
}

/// The core's register model with a record of every write.
struct LockedGpuRegisters {
    gpu: MockGv100,
    writes: Vec<(u32, u32)>,
    lose_lock_on_write: bool,
}

impl LockedGpuRegisters {
    fn pci_token(&self) -> u32 {
        0
    }
}

impl RegisterIo for LockedGpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.gpu.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.writes.push((offset, value));
        if self.lose_lock_on_write {
            self.gpu.cfg = [0; FBPA_COUNT];
        }
        self.gpu.write32(offset, value)
    }
}

/* PRODUCTION */

struct Open {
    /// The fan start succeeded, so the open goes on.
    goes_on: bool,
    /// `v100_hbm_ndiv`.
    requested: u8,
    /// An earlier runtime left the memory clock unknown.
    inherited: bool,
    survey_fails: bool,
    lose_lock_on_write: bool,
}

const FAILED: Open =
    Open { goes_on: false, requested: 0, inherited: false, survey_fails: false, lose_lock_on_write: false };

/// Runs the HBM start and the teardown. Returns the register writes, whether the clock is unknown
/// afterwards, and the log lines as (outcome, NDIV).
fn run(open: Open) -> (Vec<(u32, u32)>, bool, Vec<(u32, u32)>) {
    REQUESTED.set(open.requested);
    UNKNOWN.set(open.inherited);
    LOGS.take();
    let mut gpu = MockGv100::new(65);
    if open.survey_fails {
        gpu.cfg[3] = 0;
    }
    let mut regs = LockedGpuRegisters { gpu, writes: Vec::new(), lose_lock_on_write: open.lose_lock_on_write };
    let (mut session, _) = runtime_hbm_startup(&mut regs, open.goes_on);
    runtime_hbm_teardown(&mut regs, &mut session);
    assert!(!regs.gpu.read_forbidden);
    (regs.writes, UNKNOWN.get(), LOGS.take())
}

#[test]
fn a_failed_fan_start_writes_no_memory_clock() {
    for requested in [0, 78] {
        for survey_fails in [false, true] {
            // A write would lose the lock and leave the clock unknown.
            let open = Open { requested, survey_fails, lose_lock_on_write: true, ..FAILED };
            assert_eq!(run(open), (vec![], false, vec![]), "{requested} {survey_fails}");
        }
    }
}

#[test]
fn a_failed_fan_start_still_restores_a_clock_that_an_earlier_runtime_left_unknown() {
    let unknown = HbmOutcome::ClockUnknown as u32;
    for requested in [0, 78] {
        let open = Open { requested, inherited: true, ..FAILED };
        assert_eq!(run(open), (vec![(HBMPLL_COEFF_MC, STOCK)], false, vec![]));
        let open = Open { requested, inherited: true, lose_lock_on_write: true, ..FAILED };
        assert_eq!(run(open), (vec![(HBMPLL_COEFF_MC, STOCK)], true, vec![(unknown, 65)]));
        // Without a baseline there is nothing to restore, and the clock stays unknown.
        let open = Open { requested, inherited: true, survey_fails: true, ..FAILED };
        assert_eq!(run(open), (vec![], true, vec![]));
    }
}

#[test]
fn a_successful_start_and_its_close_write_as_before() {
    let (disabled, unlocked) = (HbmOutcome::Disabled as u32, HbmOutcome::Unlocked as u32);
    for inherited in [false, true] {
        let open = Open { goes_on: true, inherited, ..FAILED };
        assert_eq!(run(open), (vec![(HBMPLL_COEFF_MC, STOCK)], false, vec![(disabled, 0)]));
        let open = Open { goes_on: true, inherited, requested: 78, ..FAILED };
        let writes = vec![(HBMPLL_COEFF_MC, RAISED), (HBMPLL_COEFF_MC, STOCK)];
        assert_eq!(run(open), (writes, false, vec![(unlocked, 78)]));
    }
}
