//! GA10x GPUs run by GSP-RM: the per-GPU state, its lifetime, and the RM RPCs the kernel side sends.
//!
//! A GA10x GPU is booted at its first runtime open (`gsp_bringup::boot_gsp_rm`) and stays up until the GPU is
//! removed (`nv_rs_rmapi_gpu_remove`); later opens find it running. The state is published in a slot table that
//! escapes read without a lock: a slot is reserved (`BOOTING`) before the boot, its fields are written, and only
//! then is it marked `ACTIVE` with release ordering; readers load the state with acquire ordering and see a slot
//! only once it is complete. Teardown marks the slot `ENDING` first. Everything else (RPCs, the kernel-side
//! memory, the object tables) runs under the RM API node's lock, or in the boot before the slot is published.
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::ga10x_events::Events;
use crate::ga10x_gsp::{
    self, Ga10xGsp, Heap, PciInfo, EBUSY, EINVAL, EIO, ENODEV, ENOMEM, EOPNOTSUPP, EREMOTEIO,
};
use crate::ga10x_mem::Ga10xMem;
use crate::ga10x_objects::{GoldenTemps, Objects, SysPool};
use crate::pci::{
    boot_dma_invalidated_for, nv_rs_pci_store_u32_release_for_gen, nv_rs_pci_suspend_dma_gen,
};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, function};
use nv_rs_core::gpu::gsp_xid::ChannelProcess;
use nv_rs_core::gpu::gsp_rpc::{
    FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};

#[cfg(not(any(test, feature = "host")))]
#[repr(C)]
struct GspClkSnapshot {
    gen_id: u32,
    gpc_offset_mhz: i32,
    mem_offset_mhz: i32,
    gpc_max_mhz: u32,
    gpc_map_len: u16,
    mem_map_len: u16,
    max_map_len: u16,
    _pad: u16,
    gpc_map: [u8; 256],
    mem_map: [u8; 256],
    max_map: [u8; 256],
}

#[cfg(not(any(test, feature = "host")))]
#[repr(C)]
struct LaptopTgpSnapshot {
    gen_id: u32,
    target_mw: u32,
    failclosed_epoch: u32,
    budget_gen: u32,
    allow_override: u8,
    _pad: [u8; 3],
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum LaptopTgpSyncOutcome {
    Settled = 0,
    RetryApply = 1,
    RetryApplyFresh = 2,
    RetryRestore = 3,
}

const LAPTOP_TGP_APPLY_RETRY_MAX: u8 = 5;

unsafe extern "C" {
    fn nv_rs_ga10x_gsp_enabled() -> bool;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_dsn(pci: *mut c_void) -> u64;
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_pci_notify_boot_ended();
    fn nv_rs_ga10x_pci_info(pci: *mut c_void, info: *mut PciInfo) -> i32;
    fn nv_rs_ga10x_link_caps(
        pci: *mut c_void,
        gpu: *mut u32,
        root: *mut u32,
        gpu_ctrl_status: *mut u32,
        root_ctrl_status: *mut u32,
        irq: *mut u32,
    );
    fn nv_rs_runtime_park(pci: *mut c_void) -> i32;
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_unlock();
    fn nv_rs_acpi_sync_initial(pci: *mut c_void);
    fn nv_rs_acpi_invalidate_gpu(gpu_id: u32);
    /// Retires the UVM page tables in the GPU's kernel-side video memory (uvm_node.c); before `mem.fini`.
    fn nv_rs_uvm_vid_area_ending(gpu_id: u32);
    fn nv_rs_gsp_sleep_selftest() -> bool;
    fn nv_rs_rmapi_pause_user_mappings(gpu_id: u32, pause: bool);
    /// `uvm_node.c`: waits for an HMM invalidation still using the GPU's record, after it left its slot.
    fn nv_rs_uvm_gpu_unpublished(gpu_id: u32);
    /// `uvm_node.c`: the GPU's DMA is confirmed stopped; the HMM pages held for its lost page trees go.
    fn nv_rs_uvm_hmm_gpu_quiesced(gpu_id: u32);
    fn nv_rs_acpi_request_dnotifier(pci: *mut c_void);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_pci_bdf(
        pci: *mut c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        func: *mut u8,
    ) -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_hwmon_12vhpwr_pins() -> u32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_hwmon_poll_ms() -> u32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_hwmon_bound_pin_source(gpu_id: u32) -> u8;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gsp_clk_any_override_configured() -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gsp_clk_override_snapshot(out: *mut GspClkSnapshot);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gsp_clk_override_schedule_retry();
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_laptop_tgp_override_gen() -> u32;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_laptop_tgp_snapshot(out: *mut LaptopTgpSnapshot);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_laptop_tgp_schedule_retry(reset_delay: bool);
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_acpi_is_ac_online() -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gpu_module_init_committed() -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gpu_module_get() -> bool;
    #[cfg(not(any(test, feature = "host")))]
    fn nv_rs_gpu_module_put();
}

#[inline]
fn read_laptop_tgp_override_gen() -> u32 {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_laptop_tgp_override_gen` performs an atomic read of the module counter.
        unsafe { nv_rs_laptop_tgp_override_gen() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        0
    }
}

#[inline]
fn read_laptop_tgp_snapshot() -> (u32, bool, u32, u32, u32) {
    #[cfg(not(any(test, feature = "host")))]
    {
        let mut snap = LaptopTgpSnapshot {
            gen_id: 0,
            target_mw: 0,
            failclosed_epoch: 0,
            budget_gen: 0,
            allow_override: 0,
            _pad: [0; 3],
        };
        // SAFETY: `snap` is a valid writable stack local of `LaptopTgpSnapshot` matching C layout.
        unsafe { nv_rs_laptop_tgp_snapshot(&mut snap) };
        (
            snap.gen_id,
            snap.allow_override != 0,
            snap.target_mw,
            snap.failclosed_epoch,
            snap.budget_gen,
        )
    }
    #[cfg(any(test, feature = "host"))]
    {
        (0, false, 0, 0, 0)
    }
}

#[inline]
fn acpi_is_ac_online() -> bool {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_acpi_is_ac_online` evaluates ACPI `_PSR` and fails closed to `false`.
        unsafe { nv_rs_acpi_is_ac_online() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        false
    }
}

#[inline]
fn hwmon_12vhpwr_pins_mode() -> u32 {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_hwmon_12vhpwr_pins` reads an immutable module parameter (`0444`) and
        // takes no pointers.
        unsafe { nv_rs_hwmon_12vhpwr_pins() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        0
    }
}

#[inline]
fn hwmon_poll_ms_val() -> u32 {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_hwmon_poll_ms` reads the module parameter via `READ_ONCE`.
        unsafe { nv_rs_hwmon_poll_ms() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        0
    }
}

#[inline]
fn hwmon_bound_pin_source(gpu_id: u32) -> u8 {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_hwmon_bound_pin_source` takes only `slot->sample_lock` (leaf spinlock
        // below `rmapi_node_lock`) and returns a plain `u8` pin source enum.
        unsafe { nv_rs_hwmon_bound_pin_source(gpu_id) }
    }
    #[cfg(any(test, feature = "host"))]
    {
        let _ = gpu_id;
        0
    }
}

#[inline]
fn gsp_clk_any_override_configured() -> bool {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: `nv_rs_gsp_clk_any_override_configured` performs an atomic read of a module flag.
        unsafe { nv_rs_gsp_clk_any_override_configured() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        false
    }
}
#[inline(never)]
fn read_clock_override_targets(
    pci: *mut c_void,
) -> Option<(u32, nv_rs_core::gpu::gsp_clk_offset::ClockOverrideTargets)> {
    use nv_rs_core::gpu::gsp_clk_offset as co;
    #[cfg(not(any(test, feature = "host")))]
    {
        // Heap-allocate the 792-byte snapshot so one `kernel_param_lock` acquisition captures
        // generation, globals, and all three per-BDF maps atomically without bloating the stack.
        let raw = ga10x_gsp::alloc_zeroed(core::mem::size_of::<GspClkSnapshot>());
        if raw.is_null() {
            return None;
        }
        let snap_ptr = raw.cast::<GspClkSnapshot>();
        // SAFETY: `alloc_zeroed` returned `size_of::<GspClkSnapshot>()` zeroed writable bytes
        // with standard kernel alignment (`>= align_of::<GspClkSnapshot>()` = 4).
        unsafe { nv_rs_gsp_clk_override_snapshot(snap_ptr) };
        // SAFETY: `snap_ptr` is initialized by `nv_rs_gsp_clk_override_snapshot` and exclusively owned.
        let snap = unsafe { &*snap_ptr };
        let override_gen = snap.gen_id;
        let global_gpc = snap.gpc_offset_mhz;
        let global_mem = snap.mem_offset_mhz;
        let global_max = snap.gpc_max_mhz;

        let (mut domain, mut bus, mut dev, mut func) = (0u16, 0u8, 0u8, 0u8);
        // SAFETY: `pci` is a live `struct nv_rs_pci` owned by this `Ga10xGpu`; out pointers
        // are valid stack locals.
        let has_bdf = !pci.is_null()
            && unsafe { nv_rs_pci_bdf(pci, &mut domain, &mut bus, &mut dev, &mut func) };
        let targets = if !has_bdf {
            co::ClockOverrideTargets {
                gpc_offset_mhz: global_gpc,
                mem_offset_mhz: global_mem,
                gpc_max_mhz: co::clamp_gpc_clk_max_mhz(global_max),
            }
        } else {
            let n_gpc = usize::from(snap.gpc_map_len).min(snap.gpc_map.len());
            let gpc_offset_mhz = nv_rs_core::gpu::hbm_clock::parse_bdf_signed_override_bytes(
                &snap.gpc_map[..n_gpc],
                domain,
                bus,
                dev,
                func,
            )
            .unwrap_or(global_gpc);

            let n_mem = usize::from(snap.mem_map_len).min(snap.mem_map.len());
            let mem_offset_mhz = nv_rs_core::gpu::hbm_clock::parse_bdf_signed_override_bytes(
                &snap.mem_map[..n_mem],
                domain,
                bus,
                dev,
                func,
            )
            .unwrap_or(global_mem);

            let n_max = usize::from(snap.max_map_len).min(snap.max_map.len());
            let raw_max = nv_rs_core::gpu::hbm_clock::parse_bdf_clock_override_bytes(
                &snap.max_map[..n_max],
                domain,
                bus,
                dev,
                func,
            )
            .unwrap_or(global_max);

            co::ClockOverrideTargets {
                gpc_offset_mhz,
                mem_offset_mhz,
                gpc_max_mhz: co::clamp_gpc_clk_max_mhz(raw_max),
            }
        };
        ga10x_gsp::free(raw);
        Some((override_gen, targets))
    }
    #[cfg(any(test, feature = "host"))]
    {
        let _ = pci;
        Some((0, co::ClockOverrideTargets::default()))
    }
}

pub(crate) const MAX_GPUS: usize = 8;
const DUP_OBJECT_PAYLOAD_BYTES: usize = 28;
const FREE: u32 = 0;
const BOOTING: u32 = 1;
const ACTIVE: u32 = 2;
const ENDING: u32 = 3;
/// GSP-RM could not be confirmed stopped on teardown (its DMA buffers were retained).
/// The slot stays reserved for `gpu_id` so no second GSP-RM instance can boot on top of it.
const QUARANTINED: u32 = 4;
const BOOTING_SUSPEND_LOST: u32 = 5;
/// The GPU sleeps with its state saved ([`nv_rs_ga10x_sleep_save`]): [`get`] does not find it, so nothing touches it.
const SLEEPING: u32 = 6;

struct Slot {
    state: AtomicU32,
    gpu_id: AtomicU32,
    gpu: AtomicPtr<Ga10xGpu>,
    pci_token: AtomicUsize,
    dsn: AtomicU64,
    dma_leaked: AtomicBool,
    pending_hbm_baseline: AtomicU32,
    /// The GPU's RUSD session ([`rusd_session_begin`]): 0 without a linked buffer. Read without the RM API lock by
    /// the hwmon adapter, so it lives in the slot, which is never freed.
    rusd_session: AtomicU32,
    /// See [`vid_pte_clears`].
    vid_pte_clears: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    state: AtomicU32::new(FREE),
    gpu_id: AtomicU32::new(0),
    gpu: AtomicPtr::new(ptr::null_mut()),
    pci_token: AtomicUsize::new(0),
    dsn: AtomicU64::new(0),
    dma_leaked: AtomicBool::new(false),
    pending_hbm_baseline: AtomicU32::new(0),
    rusd_session: AtomicU32::new(0),
    vid_pte_clears: AtomicU64::new(0),
};
static SLOTS: [Slot; MAX_GPUS] = [EMPTY; MAX_GPUS];

/// Counts the PTEs in video memory of `gpu_id` that `nv_rs_uvm_hmm_clear_pte` clears; odd while a clear is under way.
/// When it changes between the save and the restore of a sleep, the saved tables may still map a page that the kernel
/// has taken back. Read without the RM API lock.
pub(crate) fn vid_pte_clears(gpu_id: u32) -> &'static AtomicU64 {
    static NO_GPU: AtomicU64 = AtomicU64::new(0);
    SLOTS
        .iter()
        .find(|s| {
            matches!(s.state.load(Ordering::Acquire), ACTIVE | SLEEPING) && s.gpu_id.load(Ordering::Relaxed) == gpu_id
        })
        .map_or(&NO_GPU, |s| &s.vid_pte_clears)
}
/// The last RUSD session handed out: unique across links and GPUs, so a value read in one never matches another.
static RUSD_SESSIONS: AtomicU32 = AtomicU32::new(0);

/// Permanent physical GPU identity for opt-in laptop TGP rollback records.
/// Prefers the 128-bit silicon GPU UUID from `GET_GSP_STATIC_INFO` (present even on DSN-less
/// laptop GPUs, surviving PCI unbind/rebind, suspend/resume, and bus renumbering), with PCIe DSN
/// as fallback. Never keys by PCI BDF or retiring `struct nv_rs_pci *` pointer.
#[derive(Clone, Copy)]
enum PendingTgpKey {
    Uuid([u8; 16]),
    Dsn(u64),
}

const PENDING_TGP_KEY_EMPTY: u8 = 0;
const PENDING_TGP_KEY_UUID: u8 = 1;
const PENDING_TGP_KEY_DSN: u8 = 2;

#[derive(Clone, Copy)]
struct PendingTgpEntry {
    key_kind: u8,
    eff_policy_plus_1: u8,
    module_pinned: bool,
    ext_ambiguous: bool,
    ext_policy: u8,
    teardown_pending: bool,
    uuid: [u8; 16],
    dsn: u64,
    probe_dsn: u64,
    last_status: u32,
    restore_mw: u32,
    ext_gen: u32,
    ext_mw: u32,
    guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
}

const EMPTY_PENDING_TGP_ENTRY: PendingTgpEntry = PendingTgpEntry {
    key_kind: PENDING_TGP_KEY_EMPTY,
    eff_policy_plus_1: 0,
    module_pinned: false,
    ext_ambiguous: false,
    ext_policy: 0,
    teardown_pending: false,
    uuid: [0u8; 16],
    dsn: 0,
    probe_dsn: 0,
    last_status: 0,
    restore_mw: 0,
    ext_gen: 0,
    ext_mw: 0,
    guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard::empty(),
};

impl PendingTgpEntry {
    #[inline]
    fn is_occupied(&self) -> bool {
        self.key_kind != PENDING_TGP_KEY_EMPTY && self.restore_mw != 0
    }

    #[inline]
    fn matches(&self, key: PendingTgpKey) -> bool {
        match (self.key_kind, key) {
            (PENDING_TGP_KEY_UUID, PendingTgpKey::Uuid(u)) => {
                nv_rs_core::le::idx::eq(&self.uuid, &u)
            }
            (PENDING_TGP_KEY_DSN, PendingTgpKey::Dsn(d)) => d != 0 && self.dsn == d,
            _ => false,
        }
    }

    #[inline]
    fn matches_probe(&self, dsn: u64) -> bool {
        self.is_occupied() && self.teardown_pending && self.probe_dsn != 0 && self.probe_dsn == dsn
    }

    fn set(
        &mut self,
        key: PendingTgpKey,
        eff_policy_plus_1: u8,
        restore_mw: u32,
        guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
        probe_dsn: u64,
        pinned: bool,
    ) {
        match key {
            PendingTgpKey::Uuid(u) => {
                self.key_kind = PENDING_TGP_KEY_UUID;
                nv_rs_core::le::idx::copy(&mut self.uuid, &u);
                self.dsn = 0;
                self.probe_dsn = probe_dsn;
            }
            PendingTgpKey::Dsn(d) => {
                self.key_kind = PENDING_TGP_KEY_DSN;
                nv_rs_core::le::idx::zero(&mut self.uuid);
                self.dsn = d;
                self.probe_dsn = if probe_dsn != 0 { probe_dsn } else { d };
            }
        }
        self.eff_policy_plus_1 = eff_policy_plus_1;
        self.restore_mw = restore_mw;
        self.guard_snapshot = guard_snapshot;
        self.last_status = 0;
        self.teardown_pending = false;
        self.ext_ambiguous = false;
        self.ext_policy = 0;
        self.ext_gen = 0;
        self.ext_mw = 0;
        self.module_pinned = pinned;
    }

    fn update_reserved(
        &mut self,
        eff_policy_plus_1: u8,
        guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
        probe_dsn: u64,
    ) {
        if self.eff_policy_plus_1 == 0 {
            self.eff_policy_plus_1 = eff_policy_plus_1;
        }
        if probe_dsn != 0 {
            self.probe_dsn = probe_dsn;
        }
        self.guard_snapshot = guard_snapshot;
    }

    #[allow(clippy::too_many_arguments)]
    fn update_sync(
        &mut self,
        guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
        ext_ambiguous: bool,
        ext_policy: u8,
        ext_gen: u32,
        ext_mw: u32,
        probe_dsn: u64,
        last_status: u32,
        teardown_pending: bool,
    ) {
        self.guard_snapshot = guard_snapshot;
        self.ext_ambiguous = ext_ambiguous;
        self.ext_policy = ext_policy;
        self.ext_gen = ext_gen;
        self.ext_mw = ext_mw;
        if probe_dsn != 0 {
            self.probe_dsn = probe_dsn;
        }
        if teardown_pending {
            self.teardown_pending = true;
            self.last_status = last_status;
        } else if last_status != 0 {
            self.last_status = last_status;
        }
    }

    fn clear(&mut self) -> bool {
        let was_pinned = self.module_pinned;
        self.key_kind = PENDING_TGP_KEY_EMPTY;
        self.eff_policy_plus_1 = 0;
        self.module_pinned = false;
        self.ext_ambiguous = false;
        self.ext_policy = 0;
        self.teardown_pending = false;
        nv_rs_core::le::idx::zero(&mut self.uuid);
        self.dsn = 0;
        self.probe_dsn = 0;
        self.last_status = 0;
        self.restore_mw = 0;
        self.ext_gen = 0;
        self.ext_mw = 0;
        self.guard_snapshot = nv_rs_core::gpu::nvpcf::LaptopTgpGuard::empty();
        was_pinned
    }
}

/// Static inline recovery table (`MAX_GPUS` slots) serialized strictly under `nv_rs_rmapi_node_lock`.
struct PendingTgpTable(UnsafeCell<[PendingTgpEntry; MAX_GPUS]>);
// SAFETY: every access to `PENDING_TGP_RESTORE` runs under `nv_rs_rmapi_node_lock`.
unsafe impl Sync for PendingTgpTable {}

/// Heap-allocated overflow entry used when all [`MAX_GPUS`] static slots are occupied.
/// Pre-reserved BEFORE sending the first override `SET`, holding one `THIS_MODULE` pin until
/// restoration is confirmed, so teardown never allocates or evicts another GPU's baseline.
struct PendingTgpOverflowNode {
    next: Option<NonNull<PendingTgpOverflowNode>>,
    entry: PendingTgpEntry,
}

static PENDING_TGP_RESTORE: PendingTgpTable =
    PendingTgpTable(UnsafeCell::new([EMPTY_PENDING_TGP_ENTRY; MAX_GPUS]));
static PENDING_TGP_OVERFLOW: AtomicPtr<PendingTgpOverflowNode> = AtomicPtr::new(ptr::null_mut());

#[cfg(any(test, feature = "host"))]
static TEST_TGP_MODULE_PINS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn tgp_module_get() -> bool {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: refuses TGP override activation before module init commits or during unload,
        // and acquires one `THIS_MODULE` ref preventing `rmmod` from discarding an unconfirmed
        // rollback baseline (matching `gpu.rs` GV100 P0/VOLT retention).
        unsafe { nv_rs_gpu_module_init_committed() && nv_rs_gpu_module_get() }
    }
    #[cfg(any(test, feature = "host"))]
    {
        TEST_TGP_MODULE_PINS.fetch_add(1, Ordering::AcqRel);
        true
    }
}

#[inline]
fn tgp_module_put() {
    #[cfg(not(any(test, feature = "host")))]
    {
        // SAFETY: releases the matching `THIS_MODULE` reference acquired in `tgp_module_get()`.
        unsafe { nv_rs_gpu_module_put() };
    }
    #[cfg(any(test, feature = "host"))]
    {
        TEST_TGP_MODULE_PINS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Pre-reserves a recovery record and `THIS_MODULE` pin for `key` BEFORE applying an override.
/// Never evicts an existing GPU's unresolved baseline: returns `false` on overflow OOM or when
/// module pinning is unavailable, causing the caller to refuse the override `SET`.
fn reserve_pending_tgp_restore(
    key: PendingTgpKey,
    eff_policy_plus_1: u8,
    restore_mw: u32,
    guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
    probe_dsn: u64,
) -> bool {
    if restore_mw == 0 {
        return false;
    }
    // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_RESTORE`.
    let slots = unsafe { &mut *PENDING_TGP_RESTORE.0.get() };
    let mut free_idx: Option<usize> = None;
    for (idx, s) in slots.iter_mut().enumerate() {
        if s.is_occupied() {
            if s.matches(key) {
                s.update_reserved(eff_policy_plus_1, guard_snapshot, probe_dsn);
                return true;
            }
        } else if free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    while let Some(mut node_ptr) = cur {
        // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_OVERFLOW`;
        // every node on the list came from `Heap::<PendingTgpOverflowNode>::zeroed()`.
        let node = unsafe { node_ptr.as_mut() };
        if node.entry.is_occupied() && node.entry.matches(key) {
            node.entry
                .update_reserved(eff_policy_plus_1, guard_snapshot, probe_dsn);
            return true;
        }
        cur = node.next;
    }
    if let Some(idx) = free_idx {
        if !tgp_module_get() {
            return false;
        }
        slots[idx].set(
            key,
            eff_policy_plus_1,
            restore_mw,
            guard_snapshot,
            probe_dsn,
            true,
        );
        return true;
    }
    // Allocate overflow storage BEFORE acquiring `THIS_MODULE` pin so OOM never leaks a pin
    // and never evicts another GPU's unresolved recovery record.
    // SAFETY: `PendingTgpOverflowNode` contains only `Option<NonNull<_>>` (all-zero = `None`)
    // and primitive fields, so the all-zero bit pattern is valid.
    let Some(mut node) = (unsafe { Heap::<PendingTgpOverflowNode>::zeroed() }) else {
        return false;
    };
    if !tgp_module_get() {
        return false;
    }
    let head = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    let n = node.get();
    n.next = head;
    n.entry.set(
        key,
        eff_policy_plus_1,
        restore_mw,
        guard_snapshot,
        probe_dsn,
        true,
    );
    PENDING_TGP_OVERFLOW.store(node.into_raw(), Ordering::Release);
    true
}

/// Updates the pinned recovery record's guard snapshot and unresolved external-write metadata
/// so a subsequent restart preserves exact driver candidates and external reconciliation state.
#[allow(clippy::too_many_arguments)]
fn sync_pending_tgp_state(
    key: PendingTgpKey,
    guard_snapshot: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
    ext_ambiguous: bool,
    ext_policy: u8,
    ext_gen: u32,
    ext_mw: u32,
    probe_dsn: u64,
    last_status: u32,
    teardown_pending: bool,
) {
    // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_RESTORE`.
    let slots = unsafe { &mut *PENDING_TGP_RESTORE.0.get() };
    for s in slots.iter_mut() {
        if s.is_occupied() && s.matches(key) {
            s.update_sync(
                guard_snapshot,
                ext_ambiguous,
                ext_policy,
                ext_gen,
                ext_mw,
                probe_dsn,
                last_status,
                teardown_pending,
            );
            return;
        }
    }
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    while let Some(mut node_ptr) = cur {
        // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_OVERFLOW`.
        let node = unsafe { node_ptr.as_mut() };
        if node.entry.is_occupied() && node.entry.matches(key) {
            node.entry.update_sync(
                guard_snapshot,
                ext_ambiguous,
                ext_policy,
                ext_gen,
                ext_mw,
                probe_dsn,
                last_status,
                teardown_pending,
            );
            return;
        }
        cur = node.next;
    }
}

/// Checks at PCI probe time whether a GPU with non-zero PCIe DSN `dsn` already has an
/// unconfirmed teardown TGP restore record surviving across unbind/rebind, returning its
/// recorded failure status. Requires an exact non-zero DSN match so a different DSN-less GPU
/// placed at the same BDF never inherits a predecessor's report.
/// Caller must hold `nv_rs_rmapi_node_lock`.
pub(crate) fn pending_tgp_restore_for_probe(dsn: u64) -> Option<u32> {
    if dsn == 0 {
        return None;
    }
    // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_RESTORE`.
    let slots = unsafe { &*PENDING_TGP_RESTORE.0.get() };
    for s in slots.iter() {
        if s.matches_probe(dsn) {
            return Some(s.last_status);
        }
    }
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    while let Some(node_ptr) = cur {
        // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_OVERFLOW`.
        let node = unsafe { node_ptr.as_ref() };
        if node.entry.matches_probe(dsn) {
            return Some(node.entry.last_status);
        }
        cur = node.next;
    }
    None
}

/// Returns the persisted recovery entry for `key` WITHOUT removing the entry or releasing
/// its `THIS_MODULE` pin; the obligation stays live until restoration is confirmed.
fn peek_pending_tgp_restore(key: PendingTgpKey) -> Option<PendingTgpEntry> {
    // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_RESTORE`.
    let slots = unsafe { &*PENDING_TGP_RESTORE.0.get() };
    for s in slots.iter() {
        if s.is_occupied() && s.matches(key) {
            return Some(*s);
        }
    }
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    while let Some(node_ptr) = cur {
        // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_OVERFLOW`.
        let node = unsafe { node_ptr.as_ref() };
        if node.entry.is_occupied() && node.entry.matches(key) {
            return Some(node.entry);
        }
        cur = node.next;
    }
    None
}

/// Retires the recovery record for `key` and releases its `THIS_MODULE` pin.
/// Called ONLY after confirmed restore, confirmed external takeover, or an unsent/rejected
/// initial apply that left no override active.
fn release_pending_tgp_restore(key: PendingTgpKey) {
    // SAFETY: `nv_rs_rmapi_node_lock` serializes all accesses to `PENDING_TGP_RESTORE`.
    let slots = unsafe { &mut *PENDING_TGP_RESTORE.0.get() };
    for s in slots.iter_mut() {
        if s.is_occupied() && s.matches(key) && s.clear() {
            tgp_module_put();
        }
    }
    let mut prev: Option<NonNull<PendingTgpOverflowNode>> = None;
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.load(Ordering::Acquire));
    while let Some(mut node_ptr) = cur {
        // SAFETY: `nv_rs_rmapi_node_lock` serializes all list traversals and mutations.
        let (next, matched) = unsafe {
            let n = node_ptr.as_ref();
            (n.next, n.entry.is_occupied() && n.entry.matches(key))
        };
        if matched {
            if let Some(mut p) = prev {
                // SAFETY: `p` is a live `NonNull` predecessor in `PENDING_TGP_OVERFLOW` under lock.
                unsafe { p.as_mut().next = next };
            } else {
                PENDING_TGP_OVERFLOW.store(
                    next.map_or(ptr::null_mut(), NonNull::as_ptr),
                    Ordering::Release,
                );
            }
            // SAFETY: `node_ptr` was unlinked above and is exclusively owned here.
            let was_pinned = unsafe { node_ptr.as_mut().entry.clear() };
            // SAFETY: `node_ptr` came from `Heap::into_raw` and is no longer referenced.
            drop(unsafe { Heap::from_raw(node_ptr.as_ptr()) });
            if was_pinned {
                tgp_module_put();
            }
        } else {
            prev = Some(node_ptr);
        }
        cur = next;
    }
}

/// Test-only helper clearing static and overflow pending laptop TGP records between unit tests.
#[cfg(test)]
fn cleanup_pending_tgp_restores_for_test() {
    // SAFETY: unit tests hold `test_quarantine_lock()`.
    let slots = unsafe { &mut *PENDING_TGP_RESTORE.0.get() };
    for s in slots.iter_mut() {
        if s.clear() {
            tgp_module_put();
        }
    }
    let mut cur = NonNull::new(PENDING_TGP_OVERFLOW.swap(ptr::null_mut(), Ordering::AcqRel));
    while let Some(mut node_ptr) = cur {
        // SAFETY: detached exclusively from `PENDING_TGP_OVERFLOW` in test cleanup.
        let (next, was_pinned) = unsafe {
            let n = node_ptr.as_mut();
            (n.next, n.entry.clear())
        };
        // SAFETY: `node_ptr` came from `Heap::into_raw`.
        drop(unsafe { Heap::from_raw(node_ptr.as_ptr()) });
        if was_pinned {
            tgp_module_put();
        }
        cur = next;
    }
}
impl Slot {
    fn same_device(&self, pci: usize, dsn: u64) -> bool {
        let token = self.pci_token.load(Ordering::Relaxed);
        (token != 0 && token == pci) || (dsn != 0 && self.dsn.load(Ordering::Relaxed) == dsn)
    }

    fn finish_teardown(&self, pci: usize, dsn: u64, dma_leaked: bool, pending_hbm: u32) {
        let quarantine = dma_leaked || pending_hbm != 0;
        self.pci_token
            .store(if pending_hbm != 0 { pci } else { 0 }, Ordering::Relaxed);
        self.dsn
            .store(if quarantine { dsn } else { 0 }, Ordering::Relaxed);
        self.dma_leaked.store(dma_leaked, Ordering::Relaxed);
        self.pending_hbm_baseline
            .store(pending_hbm, Ordering::Relaxed);
        let state = if quarantine { QUARANTINED } else { FREE };
        let previous = self.state.swap(state, Ordering::Release);
        #[cfg(not(any(test, feature = "host")))]
        if previous == BOOTING_SUSPEND_LOST {
            unsafe { nv_rs_pci_notify_boot_ended() };
        }
        #[cfg(any(test, feature = "host"))]
        let _ = previous;
    }

    fn boot_publishable(&self) -> bool {
        self.state.load(Ordering::Acquire) == BOOTING
    }

    fn publish_booted(
        &self,
        gpu: *mut Ga10xGpu,
        pci: *mut c_void,
        dsn: u64,
        generation: u64,
    ) -> bool {
        debug_assert!(self.boot_publishable());
        self.pci_token.store(pci as usize, Ordering::Relaxed);
        self.dsn.store(dsn, Ordering::Relaxed);
        self.gpu.store(gpu, Ordering::Relaxed);
        unsafe {
            nv_rs_pci_store_u32_release_for_gen(pci, self.state.as_ptr(), ACTIVE, generation) == 0
        }
    }

    fn retire_lost_boot(&self, mut gpu: Heap<Ga10xGpu>, gpu_id: u32, dsn: u64) {
        gpu.get().quarantine_skipped_teardown();
        self.retire_gpu(gpu.into_raw());
        self.finish_teardown(0, dsn, true, 0);
        crate::gsp_route::forget_gpu(gpu_id, None);
    }

    fn retire_gpu(&self, gpu: *mut Ga10xGpu) {
        self.retire_with(gpu, |gpu| {
            let abandoned = unsafe { &mut *gpu }.abandon_dma();
            if abandoned {
                drop(unsafe { Heap::from_raw(gpu) });
            }
            abandoned
        });
    }

    fn retire_with(&self, gpu: *mut Ga10xGpu, abandon: impl FnOnce(*mut Ga10xGpu) -> bool) {
        if !gpu.is_null() {
            let retained = if abandon(gpu) { ptr::null_mut() } else { gpu };
            self.gpu.store(retained, Ordering::Relaxed);
        }
    }

    fn try_pending_hbm(&self, pci: usize, dsn: u64, restore: impl FnOnce(u32) -> bool) -> bool {
        let pending = self.pending_hbm_baseline.load(Ordering::Relaxed);
        if self.same_device(pci, dsn) && !restore(pending) {
            return false;
        }
        self.finish_teardown(0, 0, false, 0);
        true
    }
}

/// A driver profile's GSP-RM boot of a GPU is tried once until it is confirmed over: after a failed boot later opens of
/// that GPU are refused instead of booting GSP-RM again on it; a GPU whose GSP-RM was stopped cleanly (`end`: falcons
/// and DMA confirmed stopped, nothing left to restore, e.g. for suspend or RTD3) is re-armed, so the open after resume
/// boots it again, and so is one whose open failed before GSP-RM's boot started (an allocation before
/// `ga10x_gsp::boot`). Other GPUs keep their own attempt. An entry is a GPU that was tried: its PCI address
/// ([`GMC_TRIED_ID`], `gpu_id + 1`, 0: free) and its whole PCIe device serial number ([`GMC_TRIED_DSN`]), so another
/// card later found at the same address is a GPU of its own (a card without a serial number cannot be told apart and
/// stays refused). An address holds one entry: a different card found there replaces the previous card's entry, since
/// that card was physically removed (a logical remove and rescan of the same card keeps its serial number, and so its
/// refusal). The table only fills when more addresses than [`GMC_TRIED_ENTRIES`] had a failed boot. A free entry is
/// claimed by its address (compare-exchange), so two GPUs never share one; an entry's serial number is only written
/// by the boot or the stop of the GPU at that address. The slot quarantine is separate and is not touched here.
static GMC_TRIED_ID: [AtomicU64; GMC_TRIED_ENTRIES] =
    [const { AtomicU64::new(0) }; GMC_TRIED_ENTRIES];
static GMC_TRIED_DSN: [AtomicU64; GMC_TRIED_ENTRIES] =
    [const { AtomicU64::new(0) }; GMC_TRIED_ENTRIES];
const GMC_TRIED_ENTRIES: usize = 32;

/// The entry of the GPU at `gpu_id` (whichever card), if any.
fn gmc_entry(gpu_id: u32) -> Option<usize> {
    let id = u64::from(gpu_id) + 1;
    GMC_TRIED_ID
        .iter()
        .position(|t| t.load(Ordering::Acquire) == id)
}

/// Records the first GMCAPI boot of the GPU at `gpu_id` with serial number `dsn`; `true` when it was tried already
/// (or no entry is left to record it).
fn gmc_tried_before(gpu_id: u32, dsn: u64) -> bool {
    // the entry of another card at this address is taken over, else a free one is claimed
    match gmc_entry(gpu_id) {
        Some(i) if GMC_TRIED_DSN[i].load(Ordering::Acquire) == dsn => true,
        Some(i) => {
            GMC_TRIED_DSN[i].store(dsn, Ordering::Release);
            false
        }
        None => {
            let id = u64::from(gpu_id) + 1;
            for (i, t) in GMC_TRIED_ID.iter().enumerate() {
                if t.compare_exchange(0, id, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    GMC_TRIED_DSN[i].store(dsn, Ordering::Release);
                    return false;
                }
            }
            true
        }
    }
}

/// A clean stop of the GMCAPI GSP-RM of the card at `gpu_id` with serial number `dsn` (see [`GMC_TRIED_ID`]): its
/// next open may boot it again. Only that card's entry is cleared; another card's failed attempt at the same address
/// stays.
fn gmc_rearm(gpu_id: u32, dsn: u64) {
    if let Some(i) = gmc_entry(gpu_id) {
        if GMC_TRIED_DSN[i].load(Ordering::Acquire) == dsn {
            GMC_TRIED_ID[i].store(0, Ordering::Release);
        }
    }
}

/// GR context buffers of a GA102 by `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID` (GRAPHICS 0,
/// GRAPHICS_PM 9, PATCH 0x10, BUNDLE_CB 0x11, PAGEPOOL_GLOBAL 0x12, ATTRIBUTE_CB 0x13, RTV_CB_GLOBAL 0x14,
/// FECS_EVENT 0x17, PRIV_ACCESS_MAP 0x18), from GSP-RM.
pub(crate) const GR_ENGINE_IDS: usize = 0x1a;

/// One bound Display Context DMA hash-table entry in `disp_instmem_pa`.
#[derive(Clone, Copy, Default)]
pub(crate) struct DispInstBind {
    pub used: bool,
    pub client: u32,
    pub ctxdma: u32,
    pub chn_num: u32,
    pub hash_slot: u16,
    pub inst_32b_idx: u16,
}

/// Overflow NVENC resource-lock (`0x2080_8163`) slot held by a client beyond GSP-RM's
/// 8-session consumer cap. Valid all-zero.
#[derive(Clone, Copy)]
pub(crate) struct NvencOverflowSlot {
    pub client: u32,
    pub object: u32,
    pub count: u32,
}

/// One GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xGpu {
    pub gpu_id: u32,
    /// Linux PAGE_SIZE used by nv_rs_rmapi_os_page_dma, independent of GPU pages.
    pub host_page_size: u64,
    pub pci: *mut c_void,
    gsp: *mut Ga10xGsp,
    pub mem: Ga10xMem,
    pub dyn_bar1: crate::bar1_dynamic_hw::DynamicBar1Hw,
    pub sys: SysPool,
    pub objs: Objects,
    pub scrub: crate::ga10x_scrub::CeScrubber,
    /// The UVM kernel channel (`uvm_kchan`): replays and cancels of the replayable fault servicer.
    pub uvm_kchan: crate::uvm_kchan::UvmKchan,
    /// The replayable fault buffer serviced on that channel (`uvm_r620`).
    pub uvm_r620: crate::uvm_r620::UvmR620,
    pub ev: Events,
    pub mem_mapper_next_slot: usize,
    /// `ga10x_gsp::now_ns()` when the boot made this GPU: the counterpart of stock's `gpuInitUptimeValueUs`, set in
    /// `gpuStatePreInit` (620.85.02 `gpu.c` 2190), from which CPU-RM's `GPU_UPTIME` counts.
    init_ns: u64,
    /// One RPC's parameters and reply (`fw::MAX_RPC_PAYLOAD` + header room).
    scratch: *mut u8,
    pub gr_size: [u32; GR_ENGINE_IDS],
    pub gr_align: [u32; GR_ENGINE_IDS],
    /// `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT` (`0x20800a2a` engine 0 offset `0x164`).
    pub gr_max_subctx: u32,
    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_PER_SUBCTX_HEADER_SUPPORT` (`0x20800a48` engine 0).
    pub gr_per_subctx_header: bool,
    /// The GPU's global GR buffers by PROMOTE_CTX id: BUNDLE_CB 3, PAGEPOOL 4, ATTRIBUTE_CB 5, RTV_CB 6 (video
    /// memory), FECS_EVENT 9 (system memory), PRIV_ACCESS_MAP 10, UNRESTRICTED_PRIV_ACCESS_MAP 11 (video memory).
    pub gr_global_pa: [u64; 12],
    pub gr_global_size: [u64; 12],
    /// Coherent sysmem backings for the 6 `GR_GLOBAL_VRAM_SLOTS` on `ZERO_FB` Blackwell SoCs.
    gr_global_dma: [crate::ga10x_gsp::DmaBuf; 6],
    pub gr_global_init: bool,
    pub golden_done: bool,
    /// A golden attempt whose client free failed: its temporaries, kept until a later free of that client succeeds.
    pub golden_held: GoldenTemps,
    /// The TU10x GR scrubber channel is up in GSP-RM (`ga10x_objects::gr_scrubber_start`).
    pub gr_scrubber: bool,
    /// Runlist of each RM engine type (`NV2080_ENGINE_TYPE`: GR0 1, COPY0.. 9..), from GSP-RM's device info.
    pub runlist: [u8; 0x40],
    pub runlist_valid: [bool; 0x40],
    /// BAR0 offset of the channel RAM of GR0's runlist (`ENGINE_INFO_TYPE_CHRAM_PRI_BASE`, 580), 0 when unknown.
    pub gr0_chram: u32,
    /// GR0 got quiet for the sleep that begins (`nv_rs_ga10x_sleep_quiesce`), so its state may be saved.
    pub sleep_ready: bool,
    /// The programs' channels were stopped and are not known to run again: their BAR mappings stay away.
    pub user_channels_off: bool,
    /// Parsed `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`) entries (engine type,
    /// runlist, PBDMA list) for GRCE partner & async copy-engine selection (`ga10x_kchan`).
    pub engines: [nv_rs_core::gpu::kchan::DeviceInfoEngine; 64],
    pub num_engines: usize,
    /// NV0080 GET_CLASSLIST(_V2) is answered from the 580.178.04 CPU-RM class database (`gsp_route::class_list_580`);
    /// set once in `boot_rm`, only where the evidence holds (AD106 GeForce with display, 580 path) and GSP-RM's own
    /// list was read in full. `false`: GSP-RM's list (gated off, or the boot query failed: PMU class unknown).
    pub class_list_580: bool,
    /// `_nv042134rm`: GSP-RM's own class list had the PMU's class when asked once at boot (meaningful only with
    /// `class_list_580`).
    pub gsp_lists_pmu_class: bool,
    /// Display instance memory (64 KiB VRAM, registered via `0x2080_0a49`).
    pub disp_instmem_pa: u64,
    /// Bound display context DMAs in `disp_instmem_pa` (hash table `[0..0x2000)`, descriptors `[0x2000..0x10000)`).
    pub disp_binds: [DispInstBind; 1024],
    pub disp_binds_hi: u16,
    pub disp_next_inst_idx: u16,
    pub disp_inst_used: [u64; 32],
    pub disp_hash_used: [u64; 16],
    /// Cached static hwmon discovery metadata (valid all-zero; probed lazily with backoff).
    hwmon_disc: nv_rs_core::gpu::hwmon_telemetry::HwmonDiscovery,
    hwmon_therm_ch: u8,
    hwmon_therm_hotspot_ch: u8,
    hwmon_therm_mem_ch: u8,
    /// Bit 0 = `hwmon_therm_ch`, bit 1 = `hwmon_therm_hotspot_ch`, bit 2 = `hwmon_therm_mem_ch`.
    hwmon_therm_valid_bits: u8,
    hwmon_pwr_mask: u32,
    hwmon_pwr_policy_hint: u8,
    hwmon_pwr_policy_idx: u8,
    hwmon_temp_max_mc: i32,
    hwmon_temp_crit_mc: i32,
    hwmon_volt_rail_mask: u32,
    hwmon_volt_rail_idx: u8,
    hwmon_pwr_rails: nv_rs_core::gpu::hwmon_12vhpwr::PwrRailChannelMap,
    hwmon_i2c_state: u8,
    hwmon_i2c_port: u8,
    hwmon_i2c_addr_7bit: u8,
    hwmon_i2c_reg_base: u8,
    hwmon_i2c_backoff: u8,
    hwmon_i2c_skip: u8,
    hwmon_i2c_free_pending: bool,
    hwmon_i2c_alloc_uncertain: bool,
    hwmon_i2c_handle: u32,
    pci_device_id: u16,
    pci_subsys_vendor: u16,
    pci_subsys_device: u16,
    /// Power monitor channel mask (`0x2080_a612` `+0x008`) and TGP policy index (`0x2080_a618` `+0x028`).
    pub pwr_channel_mask: u32,
    pub pwr_tgp_policy_idx: u8,
    pub pwr_tgp_valid: bool,
    /// Boot-discovered thermal limits (`0x2080_8546`: slowdown `0x0d`, shutdown `0x16`).
    pub hwmon_temp_max_c: u32,
    pub hwmon_temp_crit_c: u32,
    /// GSP-RM 615 accepted the RUSD buffer (`NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA`, `gsp_route::rusd_link`):
    /// unlinked again before GSP-RM unloads.
    pub rusd_linked: bool,
    /// Client subdevices holding overflow NVENC resource locks (`0x2080_8163`) beyond GSP-RM's consumer cap.
    nvenc_overflow: [NvencOverflowSlot; 64],
    /// Live GSP-RM clock offset & ceiling sync state (all-zero valid for `Heap::zeroed()`).
    clk_overrides_initialized: bool,
    clk_override_gen: u32,
    clk_gpc_tracker: nv_rs_core::gpu::gsp_clk_offset::ClkDomainTracker,
    clk_mem_tracker: nv_rs_core::gpu::gsp_clk_offset::ClkDomainTracker,
    applied_gpc_max_mhz: u32,
    /// Discovered `0x2080_9029` domain slot indices encoded as `index + 1` (`0` = absent/unknown).
    clk_domains_discovered: bool,
    clk_gpc_domain_slot: u8,
    clk_mem_domain_slot: u8,
    /// Set when a clock-ceiling SET RPC may have been applied by GSP-RM without a confirmed reply.
    clk_max_uncertain: bool,
    /// Set after disabling a nonzero ceiling until the companion `0x2080_206f` reset settles.
    clk_lock_reset_pending: bool,
    /// Records the unchanged per-GPU `gpc_clk_max_mhz` target superseded by an external `0x2080_e0af`.
    clk_max_yielded_valid: bool,
    clk_max_yielded_target_mhz: u32,
    /// When each RUSD section the hwmon sample reads last changed (`hwmon_telemetry::RusdFreshness`); reset whenever
    /// the buffer is linked to a GSP-RM.
    pub rusd_fresh: nv_rs_core::gpu::hwmon_telemetry::RusdFreshness,
    /// The kernel address and length of the RUSD buffer bytes userspace maps (the 620 copy of a shadow buffer),
    /// set while [`Self::rusd_linked`]: where the kernel side writes the stock CPU-RM's `bar1MemoryInfo` and
    /// `pmaMemoryInfo` (`gsp_route::rusd_write_bar1`, `gsp_route::rusd_mem_refresh`). The buffer is the RM API
    /// node's and is released only after the teardown that clears this.
    pub rusd_kaddr: u64,
    pub rusd_bytes: u64,
    /// `MemoryTable::video_epoch` when `pmaMemoryInfo` was last written.
    pub rusd_heap_epoch: u64,
    /// Cached `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (`0x2080_2a08`), constant per GPU.
    ce_mthd_buf_size: u32,
    /// Host-tracked compute-mode rules (`0..=3`) and reservation owner client (`subdevice_ctrl_gpu_kernel.c`).
    pub compute_mode_rules: u32,
    pub compute_mode_res_client: u32,
    /// GSP-RM's `NV2080_CTRL_CMD_GPU_GET_ENGINE_PARTNERLIST` (`0x2080_0147`) answer for GR engine `i` (GR0..GR7)
    /// and runqueue `j`: its one partner copy engine (`NV2080_ENGINE_TYPE`), 0 when not asked yet.
    pub gr_partner_ce: [[u32; 2]; 8],
    /// Cached default `NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER` (`0x2080_121b`) reply.
    pub gr_sm_order_cached: bool,
    pub gr_sm_order_len: u16,
    pub gr_sm_order_buf: [u8; 10_264],
    /// True once any ZBC table write (`0x9096_0101/0102/0104/0105`) ran on this GPU session.
    pub zbc_mutated: bool,
    /// Unsent `NV0080_CTRL_CMD_INTERNAL_PERF_CUDA_LIMIT_DISABLE` (`0x0080_2004`) decrements
    /// carried over from retired `Device` mirrors whose disable attempt failed before execution.
    pub cuda_limit_pending_disables: u32,
    /// Per-GPU cache of immutable RM controls and `GET_INFO` indices (`rmapi_cache.c`).
    pub rm_ctrl_cache: nv_rs_core::gpu::rm_ctrl_cache::RmCtrlCache,
    /// Opt-in laptop OEM TGP override safety guard and discovered VBIOS envelope (all-zero valid).
    laptop_tgp_guard: nv_rs_core::gpu::nvpcf::LaptopTgpGuard,
    laptop_tgp_env: nv_rs_core::gpu::nvpcf::TgpPolicyEnvelope,
    laptop_tgp_env_state: u8,
    /// Accepted PMGR policy index encoded as `idx + 1` (`0` = unset).
    laptop_tgp_eff_policy_idx: u8,
    laptop_tgp_gen_synced: u32,
    laptop_tgp_acked_failclosed_epoch: u32,
    laptop_tgp_apply_retry_gen: u32,
    laptop_tgp_apply_retries: u8,
    /// Last non-zero RM status (or negative errno cast to `u32`) from a laptop TGP probe/apply failure.
    laptop_tgp_last_status: u32,
    /// Last non-zero RM status (or negative errno cast to `u32`) from an actual laptop TGP restore RPC failure.
    laptop_tgp_restore_status: u32,
    laptop_tgp_initialized: bool,
    /// Set once this instance has adopted any carried pending-restore record before `ACTIVE`.
    laptop_tgp_adopted: bool,
    /// Display-only flag: readback after an ambiguous external write showed firmware diverged
    /// from `applied_mw` without proving external ownership transfer (keeps guard/enforcement
    /// untouched while preventing procfs from claiming the stale applied value is still live).
    laptop_tgp_readback_diverged: bool,
    /// Disables further TGP override applications after permanent SET/GET rejection without blocking rollback.
    laptop_tgp_apply_blocked: bool,
    /// Records an external admin `0x2080_e61e` takeover `(valid, sysfs_gen, policy_idx)` (all-zero valid).
    laptop_tgp_yielded_valid: bool,
    laptop_tgp_yielded_policy: u8,
    laptop_tgp_yielded_gen: u32,
    /// Pending reconciliation for a published external `0x2080_e61e` write whose reply was lost.
    laptop_tgp_ext_ambiguous: bool,
    laptop_tgp_ext_ambiguous_policy: u8,
    laptop_tgp_ext_ambiguous_gen: u32,
    laptop_tgp_ext_ambiguous_mw: u32,
    /// Cached MIG GPU instance memory sizes (`[FULL, HALF, QUARTER, EIGHTH]`) for patching
    /// `NV2080_CTRL_CMD_GPU_DESCRIBE_PARTITIONS` (`0x2080_0185`) replies where GSP-RM leaves
    /// `memorySize == 0`. All-zero valid for `Heap::zeroed()`.
    mig_mem_sizes_probed: bool,
    mig_partitionable_set: bool,
    mig_partitionable_range_valid: bool,
    mig_partitionable_start: u64,
    mig_partitionable_end: u64,
    mig_mem_sizes: nv_rs_core::gpu::mig_partitions::MigPartitionMemSizes,
    /// Test-only slot for `ga10x_kchan` unit tests (no runtime consumers bound yet on this branch).
    #[cfg(test)]
    pub(crate) test_kchan: crate::ga10x_kchan::KernelCeChannel,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubdevCtrlErr {
    Transport,
    RmTransient,
    RmPermanent,
}

const RM_STATUS_TIMEOUT: u32 = 0x65;
const CLK_DOMAIN_GPC_BIT: u8 = 1 << 0;
const CLK_DOMAIN_MEM_BIT: u8 = 1 << 1;
const CLK_CEILING_BIT: u8 = 1 << 2;
const CLK_CEILING_ACTIVE_BIT: u8 = 1 << 3;
const CLK_LOCK_MODE_BIT: u8 = 1 << 4;

/// Pre-RPC classification of an external RMAPI/NVML clock write against this GPU's sysfs state.
#[derive(Clone, Copy, Default)]
pub(crate) struct ExternalClockClass {
    /// Domains definitively changed by the incoming external request.
    pub changed_mask: u8,
    /// Domains whose overflowed candidate table could not be reconciled via `GET_CONTROL`.
    pub unresolved_mask: u8,
    /// Domains whose external `SET_CONTROL` delta is present in `ext_*_delta_khz`.
    pub ext_delta_mask: u8,
    /// External `SET_CONTROL` deltas captured pre-RPC for ambiguous-reply candidate retention.
    pub ext_gpc_delta_khz: i32,
    pub ext_mem_delta_khz: i32,
    /// Per-GPU effective sysfs targets captured before forwarding the external RPC.
    pub pre_targets: nv_rs_core::gpu::gsp_clk_offset::ClockOverrideTargets,
}

impl ExternalClockClass {
    #[inline]
    pub const fn any(&self) -> bool {
        (self.changed_mask | self.unresolved_mask) != 0
    }
}

#[inline]
fn classify_external_offset_domain(
    params: &[u8],
    domain_slot: u8,
    tracker: &nv_rs_core::gpu::gsp_clk_offset::ClkDomainTracker,
    pending_target_mhz: i32,
) -> (nv_rs_core::gpu::gsp_clk_offset::ExternalDeltaMatch, Option<i32>) {
    use nv_rs_core::gpu::gsp_clk_offset::ExternalDeltaMatch;
    if !tracker.is_owned() && (pending_target_mhz == 0 || tracker.suppresses_target(pending_target_mhz))
    {
        return (ExternalDeltaMatch::Unchanged, None);
    }
    if domain_slot == 0 {
        // Never treat an unresolved domain slot as evidence that an external request
        // selected a pending (unowned) domain.
        return if tracker.is_owned() {
            (ExternalDeltaMatch::Changed, None)
        } else {
            (ExternalDeltaMatch::Unchanged, None)
        };
    }
    match nv_rs_core::gpu::gsp_clk_offset::read_control_domain_delta_khz(params, domain_slot - 1) {
        Some(delta_khz) => (
            tracker.classify_external_delta(delta_khz, pending_target_mhz),
            Some(delta_khz),
        ),
        None => (ExternalDeltaMatch::Unchanged, None),
    }
}

/// True when a staged RM write RPC may have been applied by GSP-RM even though a confirmed
/// `Ok(0)` reply did not arrive (timeout status or post-publication transport error).
#[inline]
fn rm_staged_write_ambiguous(res: Result<u32, (i32, bool)>) -> bool {
    matches!(res, Ok(RM_STATUS_TIMEOUT) | Err((_, true)))
}

/// Two elements: a control larger than one element (0x2080e0af, 80904 B, `nvidia-smi -lgc`) plus its header goes
/// as a large RPC (`Ga10xGsp::rpc_large`), and its reply is joined here.
pub(crate) const SCRATCH_BYTES: usize = 2 * fw::MAX_ELEMENT_BYTES;

impl Ga10xGpu {
    /// Whole seconds since the boot made this GPU (`NV2080_CTRL_GPU_INFO_INDEX_GPU_UPTIME`, which 620's CPU-RM
    /// answers as `(uptime - gpuInitUptimeValueUs) / 1e6`).
    pub(crate) fn uptime_s(&self) -> u32 {
        (ga10x_gsp::now_ns().saturating_sub(self.init_ns) / 1_000_000_000) as u32
    }

    /// Returns the cached CE fault method buffer size (`0x2080_2a08`), querying GSP-RM at most once.
    #[inline(never)]
    pub(crate) fn ce_mthd_buf_size_status(&mut self) -> Result<Result<u32, u32>, i32> {
        if self.ce_mthd_buf_size != 0 {
            return Ok(Ok(self.ce_mthd_buf_size));
        }
        let mut size = [0u8; 4];
        let (ic, is) = (self.mem.info.client, self.mem.info.subdevice);
        let st = self.rm_control(ic, is, 0x2080_2a08, &mut size)?;
        let sz = fw::rd32(&size, 0).unwrap_or(0);
        if st != 0 {
            return Ok(Err(st));
        }
        if sz == 0 || sz > 0x4_0000 {
            return Ok(Err(0x40)); // NV_ERR_INVALID_STATE
        }
        self.ce_mthd_buf_size = sz;
        Ok(Ok(sz))
    }

    pub(crate) fn acquire_nvenc_overflow(&mut self, client: u32, object: u32) -> bool {
        let mut free_idx: Option<usize> = None;
        for (i, slot) in self.nvenc_overflow.iter_mut().enumerate() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                if let Some(next) = slot.count.checked_add(1) {
                    slot.count = next;
                    return true;
                }
                return false;
            }
            if slot.count == 0 && free_idx.is_none() {
                free_idx = Some(i);
            }
        }
        if let Some(i) = free_idx {
            self.nvenc_overflow[i] = NvencOverflowSlot {
                client,
                object,
                count: 1,
            };
            return true;
        }
        false
    }

    pub(crate) fn release_nvenc_overflow(&mut self, client: u32, object: u32) -> bool {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                slot.count -= 1;
                if slot.count == 0 {
                    slot.client = 0;
                    slot.object = 0;
                }
                return true;
            }
        }
        false
    }

    pub(crate) fn clear_nvenc_overflow_object(&mut self, client: u32, object: u32) {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client && slot.object == object {
                slot.client = 0;
                slot.object = 0;
                slot.count = 0;
            }
        }
    }

    pub(crate) fn clear_nvenc_overflow_client(&mut self, client: u32) {
        for slot in self.nvenc_overflow.iter_mut() {
            if slot.count != 0 && slot.client == client {
                slot.client = 0;
                slot.object = 0;
                slot.count = 0;
            }
        }
    }

    #[inline]
    fn ctrl_size_matches(&self, cmd: u32, bytes: usize) -> bool {
        // The 615 export table lists none of the GSS-legacy clock/perf controls (its NVML calls
        // reach GSP-RM through the gmc pass-through): there an absent entry uses the observed
        // size, while a listed one must still match.
        match nv_rs_core::rmapi::server::control_info(cmd) {
            Some(m) => m.param_size as usize == bytes,
            None => self.gmc(),
        }
    }

    /// Queries and caches MIG GPU instance memory sizes (`[FULL, HALF, QUARTER, EIGHTH]`)
    /// matching stock 580.178.04 `memmgrSetPartitionableMem_IMPL` (`0x2080_0a51`) +
    /// `kmigmgrLoadStaticInfo_KERNEL` (`0x2080_0a66`) + `gpuGetVmmuSegmentSize` (`0x2080_017e`)
    /// + `kmemsysPopulateMIGGPUInstanceMemConfig_KERNEL`.
    ///
    /// Caches only on definite outcomes (`NV_OK` or `NV_ERR_NOT_SUPPORTED`); transient RM or
    /// transport failures return `None` without caching so a subsequent `0x2080_0185` can retry.
    #[inline(never)]
    pub(crate) fn mig_partition_mem_sizes(
        &mut self,
    ) -> Option<nv_rs_core::gpu::mig_partitions::MigPartitionMemSizes> {
        use nv_rs_core::gpu::mig_partitions as mp;
        const ST_NOT_SUPPORTED: u32 = 0x56;

        if self.mem.zero_fb {
            return None;
        }
        if self.mig_mem_sizes_probed {
            return Some(self.mig_mem_sizes);
        }
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        if c == 0 || s == 0 {
            return None;
        }
        if !self.ctrl_size_matches(mp::CMD_GPU_GET_VMMU_SEGMENT_SIZE, mp::VMMU_SEGMENT_SIZE_BYTES)
        {
            self.mig_mem_sizes = mp::MigPartitionMemSizes::ZERO;
            self.mig_mem_sizes_probed = true;
            return Some(self.mig_mem_sizes);
        }
        let mut scratch = crate::ga10x_mem::params(mp::SWIZZ_ID_RANGE_BYTES).ok()?;

        let seg_buf = &mut scratch.get()[..mp::VMMU_SEGMENT_SIZE_BYTES];
        let vmmu_seg = match self.rm_control_with_copyback(
            c,
            s,
            mp::CMD_GPU_GET_VMMU_SEGMENT_SIZE,
            seg_buf,
        ) {
            Ok((0, true)) => {
                let seg = fw::rd64(seg_buf, 0).unwrap_or(0);
                if seg == 0 {
                    self.mig_mem_sizes = mp::MigPartitionMemSizes::ZERO;
                    self.mig_mem_sizes_probed = true;
                    return Some(self.mig_mem_sizes);
                }
                seg
            }
            Ok((ST_NOT_SUPPORTED, _)) => {
                self.mig_mem_sizes = mp::MigPartitionMemSizes::ZERO;
                self.mig_mem_sizes_probed = true;
                return Some(self.mig_mem_sizes);
            }
            Ok(_) | Err(_) => return None,
        };

        // Inform Physical RM of the CPU-RM FB partitionable bounds before querying swizzId
        // page ranges (`memmgrSetPartitionableMem_IMPL` -> `0x2080_0a51`) so GSP-RM's
        // AMAPLIB context is initialized and aligned bounds are available for Ampere fallback.
        // Any transient error, missing copyback, or malformed bounds returns `None` so the
        // next describe request retries setup rather than finalizing a stale cache.
        if !self.mig_partitionable_set {
            if !self.ctrl_size_matches(
                mp::CMD_INTERNAL_MEMSYS_SET_PARTITIONABLE_MEM,
                mp::SET_PARTITIONABLE_MEM_BYTES,
            ) {
                self.mig_partitionable_set = true;
            } else {
                let (part_size, bot_rsvd, top_rsvd) = mp::compute_partitionable_mem_inputs(
                    self.mem.info.fb_length,
                    self.mem.client_base,
                    self.mem.client_last,
                    self.mem.pma_total(),
                )?;
                let part_buf = &mut scratch.get()[..mp::SET_PARTITIONABLE_MEM_BYTES];
                mp::encode_set_partitionable_mem(part_buf, part_size, bot_rsvd, top_rsvd);
                match self.rm_control_with_copyback(
                    c,
                    s,
                    mp::CMD_INTERNAL_MEMSYS_SET_PARTITIONABLE_MEM,
                    part_buf,
                ) {
                    Ok((0, true)) => {
                        let (lo, hi) = mp::decode_set_partitionable_mem_reply(part_buf)?;
                        self.mig_partitionable_start = lo;
                        self.mig_partitionable_end = hi;
                        self.mig_partitionable_range_valid = true;
                        self.mig_partitionable_set = true;
                    }
                    Ok((ST_NOT_SUPPORTED, _)) => {
                        self.mig_partitionable_set = true;
                    }
                    Ok(_) | Err(_) => return None,
                }
            }
        }

        let range_supported = self.ctrl_size_matches(
            mp::CMD_INTERNAL_STATIC_KMIGMGR_GET_SWIZZ_ID_FB_MEM_PAGE_RANGES,
            mp::SWIZZ_ID_RANGE_BYTES,
        );
        if range_supported {
            let range_buf = scratch.get();
            fw::zero(range_buf);
            match self.rm_control_with_copyback(
                c,
                s,
                mp::CMD_INTERNAL_STATIC_KMIGMGR_GET_SWIZZ_ID_FB_MEM_PAGE_RANGES,
                range_buf,
            ) {
                Ok((0, true)) => {
                    let sizes = mp::MigPartitionMemSizes::from_swizz_id_ranges(vmmu_seg, range_buf)?;
                    self.mig_mem_sizes = sizes;
                    self.mig_mem_sizes_probed = true;
                    return Some(sizes);
                }
                Ok((ST_NOT_SUPPORTED, _)) => {}
                Ok(_) | Err(_) => return None,
            }
        }

        // Ampere (GA100) fallback when 0x2080_0a66 returns NV_ERR_NOT_SUPPORTED.
        let (lo, hi) = if self.mig_partitionable_range_valid {
            (self.mig_partitionable_start, self.mig_partitionable_end)
        } else if self.mem.client_base <= self.mem.client_last {
            (self.mem.client_base, self.mem.client_last)
        } else {
            return None;
        };
        let sizes = mp::MigPartitionMemSizes::from_partitionable_range_ga100(vmmu_seg, lo, hi)?;
        self.mig_mem_sizes = sizes;
        self.mig_mem_sizes_probed = true;
        Some(sizes)
    }

    /// Applies changed `gpc_clk_offset_mhz` / `mem_clk_offset_mhz` via GSP-RM's
    /// `0x2080_9029` -> `0x2080_9030` -> `0x2080_d031` sequence, clamped to VBIOS bounds.
    /// Returns `true` if no retry is needed (succeeded, clamped no-op, or permanently unsupported).
    #[inline(never)]
    fn apply_clock_offsets_locked(
        &mut self,
        client: u32,
        subdev: u32,
        gpc_mhz: i32,
        mem_mhz: i32,
    ) -> bool {
        use nv_rs_core::gpu::gsp_clk_offset as co;

        let need_gpc = self.clk_gpc_tracker.needs_sync(gpc_mhz);
        let need_mem = self.clk_mem_tracker.needs_sync(mem_mhz);
        if !need_gpc && !need_mem {
            return true;
        }
        let sizes_ok = self.ctrl_size_matches(co::CMD_CLK_DOMAINS_GET_INFO, co::GET_INFO_BYTES)
            && self.ctrl_size_matches(co::CMD_CLK_DOMAINS_GET_CONTROL, co::CONTROL_BYTES)
            && self.ctrl_size_matches(co::CMD_CLK_DOMAINS_SET_CONTROL, co::CONTROL_BYTES);
        if !sizes_ok {
            return true;
        }
        let raw = ga10x_gsp::alloc_zeroed(co::CONTROL_BYTES);
        if raw.is_null() {
            return false;
        }
        // SAFETY: `alloc_zeroed` succeeded and returned `co::CONTROL_BYTES` writable zeroed bytes.
        let buf = unsafe { core::slice::from_raw_parts_mut(raw, co::CONTROL_BYTES) };
        let domains = match self.rm_control_with_copyback(
            client,
            subdev,
            co::CMD_CLK_DOMAINS_GET_INFO,
            &mut buf[..co::GET_INFO_BYTES],
        ) {
            Ok((0, true)) => co::parse_prog_domains(&buf[..co::GET_INFO_BYTES]),
            _ => None,
        };
        let mut completed = false;
        if let Some(domains) = domains {
            self.record_clock_domain_slots(&domains);
            if !self.clk_overrides_initialized {
                for (tag, d) in [
                    (
                        &b"GSP clock VBIOS bounds gpc (min_khz, max_khz, index)\0"[..],
                        domains.gpc,
                    ),
                    (
                        &b"GSP clock VBIOS bounds mclk (min_khz, max_khz, index)\0"[..],
                        domains.mclk,
                    ),
                ] {
                    if let Some(d) = d {
                        ga10x_gsp::note(
                            self.pci,
                            tag,
                            d.min_khz as u32 as u64,
                            d.max_khz as u32 as u64,
                            u64::from(d.index),
                            0,
                        );
                    }
                }
            }
            co::prepare_get_control(&domains, buf);
            if matches!(
                self.rm_control_with_copyback(
                    client,
                    subdev,
                    co::CMD_CLK_DOMAINS_GET_CONTROL,
                    buf
                ),
                Ok((0, true))
            ) {
                let req_gpc = if need_gpc { gpc_mhz } else { 0 };
                let req_mem = if need_mem { mem_mhz } else { 0 };
                let force_gpc_zero = need_gpc && self.clk_gpc_tracker.is_owned();
                let force_mem_zero = need_mem && self.clk_mem_tracker.is_owned();
                let applied = co::patch_control_offsets_with_reset(
                    &domains,
                    buf,
                    req_gpc,
                    req_mem,
                    force_gpc_zero,
                    force_mem_zero,
                );
                for (tag, range, asked_khz, applied_khz) in [
                    (
                        &b"GSP clock offset gpc limited by the VBIOS (asked, clamped, min, max kHz)\0"[..],
                        domains.gpc,
                        i64::from(req_gpc) * 1000,
                        applied.gpc_khz,
                    ),
                    (
                        &b"GSP clock offset mclk limited by the VBIOS (asked, clamped, min, max kHz)\0"[..],
                        domains.mclk,
                        i64::from(req_mem) * 500,
                        applied.mclk_khz,
                    ),
                ] {
                    if let Some((min_khz, max_khz)) = co::limited_by(range, asked_khz, applied_khz) {
                        ga10x_gsp::note(
                            self.pci,
                            tag,
                            asked_khz as u64,
                            i64::from(applied_khz) as u64,
                            i64::from(min_khz) as u64,
                            i64::from(max_khz) as u64,
                        );
                    }
                }
                if domains.gpc.is_none() {
                    self.clk_gpc_tracker.yield_ownership();
                }
                if domains.mclk.is_none() {
                    self.clk_mem_tracker.yield_ownership();
                }
                let patched = (applied.patched_mask as u8)
                    & (CLK_DOMAIN_GPC_BIT | CLK_DOMAIN_MEM_BIT);
                let gpc_clear_unsatisfied = need_gpc
                    && gpc_mhz == 0
                    && self.clk_gpc_tracker.is_owned()
                    && domains.gpc.is_some()
                    && (patched & CLK_DOMAIN_GPC_BIT) == 0;
                let mem_clear_unsatisfied = need_mem
                    && mem_mhz == 0
                    && self.clk_mem_tracker.is_owned()
                    && domains.mclk.is_some()
                    && (patched & CLK_DOMAIN_MEM_BIT) == 0;
                let clear_unsatisfied = gpc_clear_unsatisfied || mem_clear_unsatisfied;
                if patched == 0 {
                    if need_gpc && !gpc_clear_unsatisfied {
                        self.clk_gpc_tracker.clear_uncertain();
                    }
                    if need_mem && !mem_clear_unsatisfied {
                        self.clk_mem_tracker.clear_uncertain();
                    }
                    completed = !clear_unsatisfied;
                } else {
                    let res = self.rm_control_staged(
                        client,
                        subdev,
                        co::CMD_CLK_DOMAINS_SET_CONTROL,
                        buf,
                    );
                    if rm_staged_write_ambiguous(res) {
                        if (patched & CLK_DOMAIN_GPC_BIT) != 0 {
                            self.clk_gpc_tracker.record_ambiguous(applied.gpc_khz);
                        }
                        if (patched & CLK_DOMAIN_MEM_BIT) != 0 {
                            self.clk_mem_tracker.record_ambiguous(applied.mclk_khz);
                        }
                        self.rm_ctrl_cache.invalidate_large(0x2080_a026);
                    }
                    let st = match res {
                        Ok(0) => {
                            if (patched & CLK_DOMAIN_GPC_BIT) != 0 {
                                let eff_gpc_mhz = if applied.gpc_khz == 0 { 0 } else { gpc_mhz };
                                self.clk_gpc_tracker
                                    .record_confirmed(eff_gpc_mhz, applied.gpc_khz);
                            }
                            if (patched & CLK_DOMAIN_MEM_BIT) != 0 {
                                let eff_mem_mhz = if applied.mclk_khz == 0 { 0 } else { mem_mhz };
                                self.clk_mem_tracker
                                    .record_confirmed(eff_mem_mhz, applied.mclk_khz);
                            }
                            self.rm_ctrl_cache.invalidate_large(0x2080_a026);
                            completed = !clear_unsatisfied;
                            0
                        }
                        Ok(s) => u64::from(s),
                        Err((e, _)) => e as u64,
                    };
                    ga10x_gsp::note(
                        self.pci,
                        b"GSP clock offsets (gpc_khz, mclk_khz, mask, status)\0",
                        u64::from(applied.gpc_khz as u32),
                        u64::from(applied.mclk_khz as u32),
                        u64::from(applied.patched_mask),
                        st,
                    );
                }
            }
        }
        ga10x_gsp::free(raw);
        completed
    }

    /// Applies or clears `gpc_clk_max_mhz` via `0x2080_e0af` (`PERF_LIMITS_SET_STATUS_V2`) and
    /// tracks the companion `0x2080_206f` locked-clock reset independently when clearing to `0`.
    /// Returns `true` if no retry is needed.
    #[inline(never)]
    fn apply_gpc_clk_max_locked(&mut self, client: u32, subdev: u32, max_mhz: u32) -> bool {
        use nv_rs_core::gpu::gsp_clk_offset as co;

        let need_primary = self.clk_max_uncertain || max_mhz != self.applied_gpc_max_mhz;
        if !need_primary && !self.clk_lock_reset_pending {
            return true;
        }
        let mut primary_ok = !need_primary;
        let mut freq_khz = 0u32;
        let mut st = 0u64;
        if need_primary {
            if !self.ctrl_size_matches(
                co::CMD_PERF_LIMITS_SET_STATUS_V2,
                co::PERF_LIMITS_SET_STATUS_V2_BYTES,
            ) {
                return true;
            }
            let raw = ga10x_gsp::alloc_zeroed(co::PERF_LIMITS_SET_STATUS_V2_BYTES);
            if raw.is_null() {
                return false;
            }
            // SAFETY: `alloc_zeroed` returned `co::PERF_LIMITS_SET_STATUS_V2_BYTES` writable bytes.
            let buf = unsafe {
                core::slice::from_raw_parts_mut(raw, co::PERF_LIMITS_SET_STATUS_V2_BYTES)
            };
            freq_khz = match co::encode_gpc_clk_max_ceiling(buf, max_mhz) {
                Some(khz) => khz,
                None => {
                    ga10x_gsp::free(raw);
                    return true;
                }
            };
            let res = self.rm_control_staged(
                client,
                subdev,
                co::CMD_PERF_LIMITS_SET_STATUS_V2,
                buf,
            );
            ga10x_gsp::free(raw);

            if rm_staged_write_ambiguous(res) {
                self.clk_max_uncertain = true;
                self.rm_ctrl_cache.invalidate_large(0x2080_a026);
            }
            st = match res {
                Ok(0) => {
                    let was_active_or_uncertain =
                        self.clk_max_uncertain || self.applied_gpc_max_mhz != 0;
                    self.applied_gpc_max_mhz = max_mhz;
                    self.clk_max_uncertain = false;
                    self.clk_lock_reset_pending = max_mhz == 0 && was_active_or_uncertain;
                    self.rm_ctrl_cache.invalidate_large(0x2080_a026);
                    primary_ok = true;
                    0
                }
                Ok(s) => u64::from(s),
                Err((e, _)) => e as u64,
            };
        }

        let mut reset_ok = true;
        let mut reset_st = 0u64;
        if primary_ok && self.clk_lock_reset_pending && max_mhz == 0 {
            if !self.ctrl_size_matches(
                co::CMD_PERF_LOCKED_CLOCKS_RESET,
                co::PERF_LOCKED_CLOCKS_RESET_BYTES,
            ) {
                reset_st = 0x56; // NV_ERR_NOT_SUPPORTED
                self.clk_lock_reset_pending = false;
            } else {
                let mut rst = [0u8; co::PERF_LOCKED_CLOCKS_RESET_BYTES];
                co::encode_gpc_clk_lock_reset(&mut rst);
                let res = self.rm_control_staged(
                    client,
                    subdev,
                    co::CMD_PERF_LOCKED_CLOCKS_RESET,
                    &mut rst,
                );
                if rm_staged_write_ambiguous(res) {
                    self.rm_ctrl_cache.invalidate_large(0x2080_a026);
                }
                reset_st = match res {
                    Ok(0) => {
                        self.clk_lock_reset_pending = false;
                        self.rm_ctrl_cache.invalidate_large(0x2080_a026);
                        0
                    }
                    Ok(s)
                        if nv_rs_core::gpu::hwmon_telemetry::is_permanent_unsupported_rm_status(
                            s,
                        ) =>
                    {
                        self.clk_lock_reset_pending = false;
                        u64::from(s)
                    }
                    Ok(s) => {
                        reset_ok = false;
                        u64::from(s)
                    }
                    Err((e, _)) => {
                        reset_ok = false;
                        e as u64
                    }
                };
            }
        }
        ga10x_gsp::note(
            self.pci,
            b"GSP clock ceiling (max_mhz, freq_khz, status, reset_status)\0",
            u64::from(max_mhz),
            u64::from(freq_khz),
            st,
            reset_st,
        );
        primary_ok && reset_ok
    }

    /// Reads authoritative firmware clock deltas via `0x2080_9030` (`GET_CONTROL`) for the
    /// inconclusive domain bitmask when an uncertain-attempt buffer overflowed. Returns
    /// `(changed_mask, unresolved_mask)` so failed allocations or missing readback deltas stay
    /// explicitly unresolved instead of masquerading as unchanged or confirmed takeover.
    #[inline(never)]
    fn reconcile_inconclusive_external_domains(
        &mut self,
        gpc_delta: Option<i32>,
        mem_delta: Option<i32>,
    ) -> (u8, u8) {
        use nv_rs_core::gpu::gsp_clk_offset as co;
        let mut unresolved = 0u8;
        if gpc_delta.is_some() {
            unresolved |= CLK_DOMAIN_GPC_BIT;
        }
        if mem_delta.is_some() {
            unresolved |= CLK_DOMAIN_MEM_BIT;
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        if client == 0
            || subdev == 0
            || !self.ctrl_size_matches(co::CMD_CLK_DOMAINS_GET_CONTROL, co::CONTROL_BYTES)
        {
            return (0, unresolved);
        }
        let mut req_mask = 0u32;
        if gpc_delta.is_some() && self.clk_gpc_domain_slot > 0 && self.clk_gpc_domain_slot <= 32 {
            req_mask |= 1u32 << (self.clk_gpc_domain_slot - 1);
        }
        if mem_delta.is_some() && self.clk_mem_domain_slot > 0 && self.clk_mem_domain_slot <= 32 {
            req_mask |= 1u32 << (self.clk_mem_domain_slot - 1);
        }
        if req_mask == 0 {
            return (0, unresolved);
        }
        let raw = ga10x_gsp::alloc_zeroed(co::CONTROL_BYTES);
        if raw.is_null() {
            return (0, unresolved);
        }
        // SAFETY: `alloc_zeroed` returned `co::CONTROL_BYTES` exclusively owned zeroed bytes.
        let buf = unsafe { core::slice::from_raw_parts_mut(raw, co::CONTROL_BYTES) };
        nv_rs_core::le::idx::put_u32(buf, 4, req_mask);
        let mut changed = 0u8;
        if matches!(
            self.rm_control_with_copyback(client, subdev, co::CMD_CLK_DOMAINS_GET_CONTROL, buf),
            Ok((0, true))
        ) {
            if let Some(ext_khz) = gpc_delta
                && let Some(live_khz) =
                    co::read_control_domain_delta_khz(buf, self.clk_gpc_domain_slot - 1)
            {
                unresolved &= !CLK_DOMAIN_GPC_BIT;
                if ext_khz != live_khz {
                    changed |= CLK_DOMAIN_GPC_BIT;
                }
            }
            if let Some(ext_khz) = mem_delta
                && let Some(live_khz) =
                    co::read_control_domain_delta_khz(buf, self.clk_mem_domain_slot - 1)
            {
                unresolved &= !CLK_DOMAIN_MEM_BIT;
                if ext_khz != live_khz {
                    changed |= CLK_DOMAIN_MEM_BIT;
                }
            }
        }
        ga10x_gsp::free(raw);
        (changed, unresolved)
    }

    #[inline]
    fn record_clock_domain_slots(&mut self, domains: &nv_rs_core::gpu::gsp_clk_offset::ProgDomains) {
        self.clk_domains_discovered = true;
        if let Some(d) = domains.gpc {
            self.clk_gpc_domain_slot = d.index.saturating_add(1);
        }
        if let Some(d) = domains.mclk {
            self.clk_mem_domain_slot = d.index.saturating_add(1);
        }
    }

    /// Queries `0x2080_9029` (`GET_INFO`) to populate `clk_gpc_domain_slot` and
    /// `clk_mem_domain_slot` when an external `SET_CONTROL` arrives before offset sync has run.
    /// Returns `Err(rm_status)` if discovery could not complete (OOM or transient RPC error) so
    /// the caller aborts before forwarding the external SET rather than misclassifying a pending
    /// target; confirmed absent domains set `clk_domains_discovered = true` and return `Ok(())`.
    #[inline(never)]
    fn ensure_clock_domain_slots_locked(&mut self) -> Result<(), u32> {
        use nv_rs_core::gpu::gsp_clk_offset as co;

        if self.clk_domains_discovered {
            return Ok(());
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        if client == 0
            || subdev == 0
            || !self.ctrl_size_matches(co::CMD_CLK_DOMAINS_GET_INFO, co::GET_INFO_BYTES)
        {
            self.clk_domains_discovered = true;
            return Ok(());
        }
        let raw = ga10x_gsp::alloc_zeroed(co::GET_INFO_BYTES);
        if raw.is_null() {
            return Err(0x51); // NV_ERR_NO_MEMORY
        }
        // SAFETY: `alloc_zeroed` succeeded and returned `co::GET_INFO_BYTES` writable zeroed bytes.
        let buf = unsafe { core::slice::from_raw_parts_mut(raw, co::GET_INFO_BYTES) };
        let res = match self.rm_control_with_copyback(
            client,
            subdev,
            co::CMD_CLK_DOMAINS_GET_INFO,
            buf,
        ) {
            Ok((0, true)) => {
                if let Some(domains) = co::parse_prog_domains(buf) {
                    self.record_clock_domain_slots(&domains);
                    Ok(())
                } else {
                    Err(0x40) // NV_ERR_INVALID_STATE
                }
            }
            Ok((st, _))
                if nv_rs_core::gpu::hwmon_telemetry::is_permanent_unsupported_rm_status(st) =>
            {
                self.clk_domains_discovered = true;
                Ok(())
            }
            _ => Err(0x40), // NV_ERR_INVALID_STATE
        };
        ga10x_gsp::free(raw);
        res
    }

    #[inline]
    fn has_any_clk_override_state(&self) -> bool {
        self.clk_gpc_tracker.is_owned()
            || self.clk_mem_tracker.is_owned()
            || self.applied_gpc_max_mhz != 0
            || self.clk_max_uncertain
            || self.clk_lock_reset_pending
    }

    /// Inspects a caller's outgoing RM control payload before forwarding to GSP-RM, capturing
    /// this GPU's pre-RPC effective sysfs targets and classifying which clock domains are
    /// definitively changed or unresolved. Skips snapshot allocation entirely when no sysfs
    /// clock override is configured or owned; returns `Err(rm_status)` only when an active
    /// override requires snapshot capture or domain discovery and that bookkeeping fails.
    pub(crate) fn classify_external_clock_control(
        &mut self,
        cmd: u32,
        params: &[u8],
    ) -> Result<ExternalClockClass, u32> {
        use nv_rs_core::gpu::gsp_clk_offset::{self as co, ExternalCeilingAction, ExternalDeltaMatch};
        if !self.has_any_clk_override_state() && !gsp_clk_any_override_configured() {
            return Ok(ExternalClockClass::default());
        }
        if cmd == co::CMD_CLK_DOMAINS_SET_CONTROL {
            let (_, pre_targets) = read_clock_override_targets(self.pci).ok_or(0x51u32)?;
            let gpc_relevant = self.clk_gpc_tracker.is_owned()
                || (pre_targets.gpc_offset_mhz != 0
                    && !self
                        .clk_gpc_tracker
                        .suppresses_target(pre_targets.gpc_offset_mhz));
            let mem_relevant = self.clk_mem_tracker.is_owned()
                || (pre_targets.mem_offset_mhz != 0
                    && !self
                        .clk_mem_tracker
                        .suppresses_target(pre_targets.mem_offset_mhz));
            if (gpc_relevant || mem_relevant) && !self.clk_domains_discovered {
                self.ensure_clock_domain_slots_locked()?;
            }
            let mut changed_mask = 0u8;
            let (gpc_match, gpc_delta) = classify_external_offset_domain(
                params,
                self.clk_gpc_domain_slot,
                &self.clk_gpc_tracker,
                pre_targets.gpc_offset_mhz,
            );
            let (mem_match, mem_delta) = classify_external_offset_domain(
                params,
                self.clk_mem_domain_slot,
                &self.clk_mem_tracker,
                pre_targets.mem_offset_mhz,
            );
            if gpc_match == ExternalDeltaMatch::Changed {
                changed_mask |= CLK_DOMAIN_GPC_BIT;
            }
            if mem_match == ExternalDeltaMatch::Changed {
                changed_mask |= CLK_DOMAIN_MEM_BIT;
            }
            let mut ext_delta_mask = 0u8;
            let ext_gpc_delta_khz = if let Some(d) = gpc_delta {
                ext_delta_mask |= CLK_DOMAIN_GPC_BIT;
                d
            } else {
                0
            };
            let ext_mem_delta_khz = if let Some(d) = mem_delta {
                ext_delta_mask |= CLK_DOMAIN_MEM_BIT;
                d
            } else {
                0
            };
            let inc_gpc = if gpc_match == ExternalDeltaMatch::Inconclusive {
                gpc_delta
            } else {
                None
            };
            let inc_mem = if mem_match == ExternalDeltaMatch::Inconclusive {
                mem_delta
            } else {
                None
            };
            let (inc_changed, unresolved_mask) = if inc_gpc.is_some() || inc_mem.is_some() {
                self.reconcile_inconclusive_external_domains(inc_gpc, inc_mem)
            } else {
                (0, 0)
            };
            Ok(ExternalClockClass {
                changed_mask: changed_mask | inc_changed,
                unresolved_mask,
                ext_delta_mask,
                ext_gpc_delta_khz,
                ext_mem_delta_khz,
                pre_targets,
            })
        } else if cmd == co::CMD_PERF_LIMITS_SET_STATUS_V2 {
            match co::perf_limits_gpc_max_action(params) {
                ExternalCeilingAction::None => Ok(ExternalClockClass::default()),
                ExternalCeilingAction::Disable => {
                    let (_, pre_targets) = read_clock_override_targets(self.pci).ok_or(0x51u32)?;
                    Ok(ExternalClockClass {
                        changed_mask: CLK_CEILING_BIT,
                        pre_targets,
                        ..ExternalClockClass::default()
                    })
                }
                ExternalCeilingAction::SetActive => {
                    let (_, pre_targets) = read_clock_override_targets(self.pci).ok_or(0x51u32)?;
                    Ok(ExternalClockClass {
                        changed_mask: CLK_CEILING_BIT | CLK_CEILING_ACTIVE_BIT,
                        pre_targets,
                        ..ExternalClockClass::default()
                    })
                }
            }
        } else if cmd == co::CMD_PERF_LOCKED_CLOCKS_RESET
            && co::is_nvml_locked_clocks_control(params)
        {
            Ok(ExternalClockClass {
                changed_mask: CLK_LOCK_MODE_BIT,
                ..ExternalClockClass::default()
            })
        } else {
            Ok(ExternalClockClass::default())
        }
    }

    /// Reconciles sysfs clock-override tracking after an external RMAPI/NVML clock write.
    /// Confirmed `Ok(0)` changes yield ownership and suppress replaying the unchanged per-GPU
    /// target; unresolved overflow domains suppress replaying the old nonzero target while keeping
    /// explicit clear-to-zero reachable; ambiguous outcomes retain external delta candidates and
    /// suppress stale nonzero ceiling replays while preserving explicit clear obligations.
    pub(crate) fn on_external_clock_control(&mut self, ext: ExternalClockClass, confirmed: bool) {
        if confirmed {
            if (ext.changed_mask & CLK_DOMAIN_GPC_BIT) != 0 {
                self.clk_gpc_tracker
                    .yield_ownership_for_target(ext.pre_targets.gpc_offset_mhz);
            } else if (ext.unresolved_mask & CLK_DOMAIN_GPC_BIT) != 0 {
                self.clk_gpc_tracker
                    .suppress_replay_for_target(ext.pre_targets.gpc_offset_mhz);
            }
            if (ext.changed_mask & CLK_DOMAIN_MEM_BIT) != 0 {
                self.clk_mem_tracker
                    .yield_ownership_for_target(ext.pre_targets.mem_offset_mhz);
            } else if (ext.unresolved_mask & CLK_DOMAIN_MEM_BIT) != 0 {
                self.clk_mem_tracker
                    .suppress_replay_for_target(ext.pre_targets.mem_offset_mhz);
            }
            if (ext.changed_mask & CLK_CEILING_BIT) != 0 {
                self.applied_gpc_max_mhz = 0;
                self.clk_max_uncertain = false;
                // Only clear a deferred companion `0x2080_206f` reset when NVML installs a newer
                // active lock (`SetActive`); a `Disable` acknowledgment of `0x76` does not prove
                // the separate `0x2080_206f` reset completed.
                if (ext.changed_mask & CLK_CEILING_ACTIVE_BIT) != 0 {
                    self.clk_lock_reset_pending = false;
                }
                if ext.pre_targets.gpc_max_mhz != 0 {
                    self.clk_max_yielded_valid = true;
                    self.clk_max_yielded_target_mhz = ext.pre_targets.gpc_max_mhz;
                }
            }
            if (ext.changed_mask & CLK_LOCK_MODE_BIT) != 0 {
                // Confirmed external NVML `0x2080_206f` completes or supersedes the companion
                // reset without claiming ownership of the separate `0x76` ceiling selector.
                self.clk_lock_reset_pending = false;
            }
        } else {
            if ((ext.changed_mask | ext.unresolved_mask) & CLK_DOMAIN_GPC_BIT) != 0 {
                if (ext.ext_delta_mask & CLK_DOMAIN_GPC_BIT) != 0
                    && self.clk_gpc_tracker.is_owned()
                {
                    self.clk_gpc_tracker.record_ambiguous(ext.ext_gpc_delta_khz);
                } else {
                    self.clk_gpc_tracker.mark_external_ambiguous();
                }
            }
            if ((ext.changed_mask | ext.unresolved_mask) & CLK_DOMAIN_MEM_BIT) != 0 {
                if (ext.ext_delta_mask & CLK_DOMAIN_MEM_BIT) != 0
                    && self.clk_mem_tracker.is_owned()
                {
                    self.clk_mem_tracker.record_ambiguous(ext.ext_mem_delta_khz);
                } else {
                    self.clk_mem_tracker.mark_external_ambiguous();
                }
            }
            if (ext.changed_mask & CLK_CEILING_BIT) != 0
                && (self.applied_gpc_max_mhz != 0 || self.clk_max_uncertain)
            {
                // Preserve the explicit clear-to-zero obligation while suppressing automatic
                // nonzero replay of the unchanged target on unrelated sysfs generation bumps.
                self.clk_max_uncertain = true;
                if ext.pre_targets.gpc_max_mhz != 0 {
                    self.clk_max_yielded_valid = true;
                    self.clk_max_yielded_target_mhz = ext.pre_targets.gpc_max_mhz;
                }
            }
        }
    }

    /// Synchronizes opt-in `gpc_clk_offset_mhz`, `mem_clk_offset_mhz`, `gpc_clk_max_mhz`,
    /// and their per-BDF map overrides onto this GSP-RM session (at boot and on live sysfs writes).
    /// Returns `true` when complete (no retry needed) and `false` when a transient failure
    /// left primary or companion-reset work pending.
    #[inline(never)]
    pub(crate) fn sync_clock_overrides_locked(&mut self) -> bool {
        let Some((override_gen, targets)) = read_clock_override_targets(self.pci) else {
            return false;
        };
        if self.clk_overrides_initialized && override_gen == self.clk_override_gen {
            return true;
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        if client == 0 || subdev == 0 {
            return true;
        }
        self.clk_gpc_tracker
            .clear_suppression_if_target_changed(targets.gpc_offset_mhz);
        self.clk_mem_tracker
            .clear_suppression_if_target_changed(targets.mem_offset_mhz);
        if self.clk_max_yielded_valid && self.clk_max_yielded_target_mhz != targets.gpc_max_mhz {
            self.clk_max_yielded_valid = false;
        }
        let ceiling_suppressed = self.clk_max_yielded_valid
            && targets.gpc_max_mhz != 0
            && self.clk_max_yielded_target_mhz == targets.gpc_max_mhz;
        let offsets_ok = self.apply_clock_offsets_locked(
            client,
            subdev,
            targets.gpc_offset_mhz,
            targets.mem_offset_mhz,
        );
        let ceiling_ok = if ceiling_suppressed {
            if self.clk_lock_reset_pending {
                self.apply_gpc_clk_max_locked(client, subdev, 0)
            } else {
                true
            }
        } else {
            self.apply_gpc_clk_max_locked(client, subdev, targets.gpc_max_mhz)
        };
        if offsets_ok && ceiling_ok {
            self.clk_overrides_initialized = true;
            self.clk_override_gen = override_gen;
            true
        } else {
            false
        }
    }

    /// Records `chid` as the CE scrubber channel. A later RC event for it sets `scrub_rc`.
    pub(crate) fn arm_scrub_watch(&mut self, chid: u32) {
        if self.gsp.is_null() || chid == 0 {
            return;
        }
        unsafe {
            let gsp = &mut *self.gsp;
            gsp.scrub_watch_chid = chid;
            gsp.scrub_rc = false;
        }
    }

    pub(crate) fn clear_scrub_watch(&mut self) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).scrub_watch_chid = 0 };
        }
    }

    pub(crate) fn scrub_rc_pending(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).scrub_rc }
    }

    pub(crate) fn clear_scrub_rc(&mut self) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).scrub_rc = false };
        }
    }

    #[cfg(test)]
    pub(crate) fn set_scrub_rc_for_test(&mut self) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).scrub_rc = true };
        }
    }

    /// Drains unsolicited async events from GSP-RM's message queue into `posted_events`.
    pub(crate) fn drain_gsp_msgq(&mut self) -> usize {
        if self.gsp.is_null() {
            0
        } else {
            unsafe { (&mut *self.gsp).drain_events() }
        }
    }

    /// Pops the next decoded `EVENT_POST_EVENT` (`0x1003`) record from GSP-RM.
    pub(crate) fn take_gsp_posted_event(&mut self) -> Option<ga10x_gsp::PostedEvent> {
        if self.gsp.is_null() {
            None
        } else {
            unsafe { (&mut *self.gsp).take_posted_event() }
        }
    }

    /// Prints the stock `NVRM: Xid` line of each Xid GSP-RM raised since the last call (`krcReportXid_IMPL`), with the
    /// pid and name of the process that allocated the channel (`KernelChannel::ProcessID`), the name as captured then
    /// ([`ChannelProcess`]). The lines are rate-limited per GPU ([`nv_rs_core::gpu::gsp_xid::XidQueue::admit`]). An
    /// empty error log can wait a few passes for its RC ([`nv_rs_core::gpu::gsp_xid::XidQueue::hold_front`]).
    pub(crate) fn log_gsp_xids(&mut self, gpu: u32) {
        if self.gsp.is_null() {
            return;
        }
        let objs = &self.objs;
        unsafe { &mut *self.gsp }.log_xids(gpu, false, |r| {
            r.owner_process(|chid| objs.chid_process(chid))
        });
    }

    /// Channel `chid` of `process` is being freed: Xids of it still queued keep `process` as their owner
    /// ([`nv_rs_core::gpu::gsp_xid::XidQueue::channel_freed`]).
    pub(crate) fn xid_channel_freed(&mut self, chid: u32, process: ChannelProcess) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).xid.channel_freed(chid, process) };
        }
    }

    /// A new channel holds `chid`: Xids of the ChID's earlier channels still queued neither pair with its events nor
    /// take its owner ([`nv_rs_core::gpu::gsp_xid::XidQueue::channel_allocated`]).
    pub(crate) fn xid_channel_allocated(&mut self, chid: u32) {
        if !self.gsp.is_null() {
            unsafe { (*self.gsp).xid.channel_allocated(chid) };
        }
    }

    /// Drops the queued GSP `EVENT_POST_EVENT` records of `client` (only those of its event `event` when given).
    pub(crate) fn purge_gsp_posted_events(&mut self, client: u32, event: Option<u32>) {
        if !self.gsp.is_null() {
            unsafe { (&mut *self.gsp).purge_posted_events(client, event) };
        }
    }

    /// True if any decoded GSP `EVENT_POST_EVENT` records are queued for delivery.
    pub(crate) fn has_posted_events(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).has_posted_events() }
    }

    /// The oldest `RC_TRIGGERED` whose channel's error notifier CPU-RM writes (`Ga10xGsp::peek_rc_notify`); it
    /// stays queued until [`Self::pop_rc_notify`].
    pub(crate) fn peek_rc_notify(&self) -> Option<crate::ga10x_gsp::RcNotify> {
        if self.gsp.is_null() {
            None
        } else {
            // SAFETY: a non-null `self.gsp` is this GPU's `Ga10xGsp`, a heap allocation of its own that teardown
            // (`fini`, `abandon_dma`) frees only after it set the pointer to null; this shared read holds it only for
            // the call.
            unsafe { (*self.gsp).peek_rc_notify() }
        }
    }

    /// A pass found the head of the RC queue busy at `now_ns`: whether the GPU's Xid lines still wait for it
    /// (`Ga10xGsp::rc_busy_holds_xids`); `false` without GSP-RM state.
    pub(crate) fn rc_busy_holds_xids(&mut self, now_ns: u64) -> bool {
        if self.gsp.is_null() {
            return false;
        }
        // SAFETY: as in `pop_rc_notify`.
        unsafe { (*self.gsp).rc_busy_holds_xids(now_ns) }
    }

    /// A pass wrote every queued RC without a busy write (`Ga10xGsp::rc_not_busy`).
    pub(crate) fn rc_not_busy(&mut self) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).rc_not_busy() };
        }
    }

    /// Keeps the record [`Self::peek_rc_notify`] returned queued with its progress (`Ga10xGsp::keep_rc_notify`).
    pub(crate) fn keep_rc_notify(&mut self, rc: crate::ga10x_gsp::RcNotify) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).keep_rc_notify(rc) };
        }
    }

    /// A channel was allocated with `alloc_seq` `last + 1`: the queued RCs reach no TSG member allocated from now on
    /// (`Ga10xGsp::limit_rc_notify_members`).
    pub(crate) fn limit_rc_notify_members(&mut self, last: u64) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).limit_rc_notify_members(last) };
        }
    }

    /// Drops the record [`Self::peek_rc_notify`] returned.
    pub(crate) fn pop_rc_notify(&mut self) {
        if !self.gsp.is_null() {
            // SAFETY: as in `peek_rc_notify`; `&mut self` holds the GPU exclusively for the call.
            unsafe { (*self.gsp).pop_rc_notify() };
        }
    }

    /// The channel with `chid` and instance block `inst` is freed or retired on the host: the RCs still queued for it
    /// keep what their handler needs of it and name no channel any more
    /// ([`crate::ga10x_gsp::Ga10xGsp::release_rc_notify`]).
    pub(crate) fn release_rc_notify(&mut self, chid: u32, inst: u64, gone: crate::ga10x_gsp::GoneChannel) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).release_rc_notify(chid, inst, gone) };
        }
    }

    /// A member of `client`'s TSG `tsg` with `alloc_seq` `seq` and no notifier backing is freed or retired on the
    /// host: the waiting RCs that reach that TSG ([`crate::ga10x_objects::rc_reaches_tsg`]) stop there
    /// (`Ga10xGsp::gate_rc_notify`).
    pub(crate) fn gate_rc_notify(&mut self, client: u32, tsg: u32, seq: u64) {
        let gsp = self.gsp;
        if gsp.is_null() {
            return;
        }
        let objs = &self.objs;
        // SAFETY: as in `pop_rc_notify`. The `Ga10xGsp` is a heap allocation of its own, not part of `self`, so the
        // shared borrow of `self.objs` the matcher holds does not alias it.
        unsafe { (*gsp).gate_rc_notify(seq, |rc| crate::ga10x_objects::rc_reaches_tsg(objs, rc, client, tsg)) };
    }

    /// A new channel takes `chid` and instance block `inst`: the RCs still queued for them are dropped
    /// ([`crate::ga10x_gsp::Ga10xGsp::purge_rc_notify`]).
    pub(crate) fn purge_rc_notify(&mut self, chid: u32, inst: u64) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).purge_rc_notify(chid, inst) };
        }
    }

    /// True while RC records wait for [`Self::peek_rc_notify`].
    pub(crate) fn has_rc_notify(&self) -> bool {
        // SAFETY: as in `peek_rc_notify`.
        !self.gsp.is_null() && unsafe { (*self.gsp).has_rc_notify() }
    }

    /// An `ECC_NOTIFIER_WRITE_ACK` is still owed to GSP-RM (`Ga10xGsp::ecc_ack_owed`): a deferred pass sends it.
    pub(crate) fn ecc_ack_owed(&self) -> bool {
        // SAFETY: a non-null `self.gsp` is this GPU's `Ga10xGsp`, a heap allocation of its own that teardown (`fini`,
        // `abandon_dma`) frees only after it set the pointer to null; this shared read holds it only for the call.
        !self.gsp.is_null() && unsafe { (*self.gsp).ecc_ack_owed() }
    }

    /// Sends the owed `ECC_NOTIFIER_WRITE_ACK`s now (`Ga10xGsp::flush_async`, with its retry limit and fatal guard): the
    /// deferred pass of a GPU whose events are off, where no GSP slot is posted to send them.
    pub(crate) fn flush_ecc_ack(&self) {
        if !self.gsp.is_null() {
            // SAFETY: a non-null `self.gsp` is this GPU's `Ga10xGsp`, freed by teardown only after it set the pointer
            // to null. It is a separate allocation, not borrowed through `&self`, and the one caller
            // (`ga10x_events::retry`, under `nv_rs_rmapi_node_lock`) holds no other reference to it, so the unique
            // borrow `flush_async` takes lasts only for the call.
            unsafe { (*self.gsp).flush_async() };
        }
    }

    /// Sends the acks whose RCs were just handled (`Ga10xGsp::flush_new_ecc_acks`).
    pub(crate) fn flush_new_ecc_acks(&mut self) {
        if !self.gsp.is_null() {
            // SAFETY: as in `pop_rc_notify`.
            unsafe { (*self.gsp).flush_new_ecc_acks() };
        }
    }

    /// True if GSP-RM's message queue currently has unread pages.
    pub(crate) fn has_pending_gsp_msgq(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).has_pending_msgq() }
    }

    pub fn engine_topology(&self) -> nv_rs_core::gpu::gsp_engine_topology::EngineTopology<'_> {
        nv_rs_core::gpu::gsp_engine_topology::EngineTopology::new(
            &self.runlist, &self.runlist_valid, &self.mem.info.engine_caps,
        )
    }

    /// Puts another transport under the GPU and returns the one it had.
    #[cfg(test)]
    pub(crate) fn test_swap_gsp(&mut self, gsp: *mut Ga10xGsp) -> *mut Ga10xGsp {
        core::mem::replace(&mut self.gsp, gsp)
    }

    /// Reports a runlist for `NV2080_ENGINE_TYPE_*` `engine`.
    #[cfg(test)]
    pub(crate) fn test_report_engine(&mut self, engine: usize) {
        self.runlist_valid[engine] = true;
    }

    pub fn boot_id(&self) -> nv_rs_core::gpu::chip_arch::BootId {
        if self.gsp.is_null() {
            return nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(0, 0);
        }
        unsafe { (*self.gsp).boot_id }
    }

    /// True if `NV_FUSE_STATUS_OPT_DISPLAY` reported display fused off during GSP boot.
    pub fn display_fused_off(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).display_fused_off }
    }

    /// True for integrated `ZERO_FB` Blackwell SoC GPUs (`GB10B`/`GB20B`/`GB20C`) operating
    /// without dedicated VRAM (`fb_length == 0`).
    pub fn is_zero_fb(&self) -> bool {
        self.mem.zero_fb
            || (!self.gsp.is_null()
                && fw::is_zero_fb_family(unsafe { (*self.gsp).fw_family })
                && self.mem.info.fb_length == 0)
    }

    /// Exact per-GPU `(main, pm, patch)` GR context buffer sizes matching 580.178.04
    /// `kgraphicsGetMainCtxBufferSize_IMPL` + `kgrctxAlloc{MainCtx,Pm,Patch}Buffer_IMPL`:
    /// `0x20800a32` (`gr_size[0]`, `gr_size[9]`, `gr_size[0x10]`), plus the per-subcontext header
    /// pages (`align_up(main, 4K) + max_subctx * 4K`) when `0x20800a48` reports
    /// `bPerSubctxHeaderSupported` and `0x20800a2a` (`+0x164`) reports `max_subctx`.
    /// Falls back to architecture defaults only when a queried slot is 0.
    pub fn ctx_sizes(&self) -> [u64; 3] {
        nv_rs_core::gpu::gsp_resource_profile::GraphicsResources::context_sizes_for_boot(
            self.boot_id(), [self.gr_size[0], self.gr_size[9], self.gr_size[0x10]],
            self.gr_max_subctx, self.gr_per_subctx_header,
        ).bytes
    }

    /// GB20x: preserve the existing generic memory-kind policy.
    pub fn gmk_only_kinds(&self) -> bool {
        use nv_rs_core::gpu::gsp_resource_profile::MemoryKinds;
        MemoryKinds::for_existing_boot(self.boot_id()) == MemoryKinds::GenericOnly
    }

    /// Returns `(gpfifo_channel_class, ce_copy_class)` for internal CE scrubbing across all
    /// GSP-RM generations (Turing `0xc5b5` through Blackwell `0xcab5`). Unlike
    /// [`Self::ce_classes`], an unknown copy class is `None`: the scrubber's methods are
    /// known only for these.
    pub fn scrub_ce_classes(&self) -> Option<(u32, u32)> {
        // The scrubber's channel and pushes address `LOCAL_FB`; without FB the buffers are in system memory. Stock's
        // CPU-RM creates no `CeUtils` on such a GPU either (`memmgrInitInternalChannels_IMPL`).
        if self.is_zero_fb() {
            return None;
        }
        let profile = self.boot_id().profile()?;
        let copy = u32::from(profile.copy_engine_class);
        if matches!(copy, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5) {
            Some((u32::from(profile.channel_class), copy))
        } else {
            None
        }
    }

    /// Existing golden capture classes, separate from primary class identity.
    pub fn golden_classes(&self) -> (u32, u32) {
        nv_rs_core::gpu::gsp_resource_profile::GraphicsResources::golden_classes_for_boot(self.boot_id())
    }

    /// Returns `(channel_class, copy_engine_class)` for kernel CE channels across all GSP-RM
    /// generations (Turing through Blackwell/Rubin).
    #[allow(dead_code)]
    pub(crate) fn ce_classes(&self) -> Option<nv_rs_core::gpu::kchan::Classes> {
        let profile = self.boot_id().profile()?;
        Some(nv_rs_core::gpu::kchan::Classes {
            channel: u32::from(profile.channel_class),
            copy: u32::from(profile.copy_engine_class),
        })
    }

    /// True on GB20x (Blackwell 2), where `kfifoGenerateWorkSubmitTokenHal_GB202` sets bit 30.
    #[allow(dead_code)]
    pub(crate) fn is_gb20x(&self) -> bool {
        self.boot_id().arch_family()
            == Some(nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2)
    }

    /// Ensures GSP-RM's device-info table (`0x2080_1112`) has been queried into `self.engines`.
    #[allow(dead_code)]
    pub(crate) fn ensure_device_info(&mut self) -> Result<(), i32> {
        if self.num_engines == 0 {
            self.device_info()?;
        }
        Ok(())
    }

    /// GSP-RM 615.71.09 (`ga10x_gsp_rm=615`).
    pub(crate) fn gmc(&self) -> bool {
        !self.gsp.is_null() && unsafe { (*self.gsp).gmc }
    }

    /// The GPU's and its root port's PCIe Link Capabilities and Link Control/Status registers,
    /// read now (`cpu_rm_info`).
    pub(crate) fn link_caps_for_pci(pci: *mut c_void) -> nv_rs_core::gpu::cpu_rm_info::LinkCaps {
        let (mut gpu, mut root, mut gpu_ctrl_status, mut root_ctrl_status) = (0u32, 0u32, 0u32, 0u32);
        let mut irq = 0u32;
        unsafe {
            nv_rs_ga10x_link_caps(
                pci,
                &mut gpu,
                &mut root,
                &mut gpu_ctrl_status,
                &mut root_ctrl_status,
                &mut irq,
            )
        };
        nv_rs_core::gpu::cpu_rm_info::LinkCaps {
            gpu,
            root,
            gpu_ctrl_status,
            root_ctrl_status,
            irq,
        }
    }

    /// The GSP-RM transport still runs (a reply it cannot skip stops it: `drop_message`) and no fatal event stopped
    /// RPCs to it (`Ga10xGsp::fatal`: PMU halted, forced driver shutdown; every later RPC gives `ENODEV`): the readiness
    /// of bring-up. Teardown reads `running` itself.
    fn transport_running(&self) -> bool {
        // SAFETY: a non-null `self.gsp` is this GPU's `Ga10xGsp`, freed by teardown only after it set the pointer to
        // null; two plain `bool` fields are read through it, no reference outlives the expression.
        !self.gsp.is_null() && unsafe { (*self.gsp).running && !(*self.gsp).fatal }
    }

    pub(crate) fn link_caps(&self) -> nv_rs_core::gpu::cpu_rm_info::LinkCaps {
        Self::link_caps_for_pci(self.pci)
    }

    fn scratch(&mut self, len: usize) -> Result<&mut [u8], i32> {
        if len > SCRATCH_BYTES {
            return Err(EINVAL);
        }
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        fw::zero(&mut s[..len]);
        Ok(&mut s[..len])
    }

    /// The RPC with the payload in `scratch[..tx_len]`; the reply replaces it. `(rpc_result, reply bytes)`.
    fn rpc_scratch(&mut self, function: u32, tx_len: usize) -> Result<(u32, usize), i32> {
        self.rpc_scratch_staged(function, tx_len)
            .map_err(|(e, _)| e)
    }

    /// Staged variant of [`Self::rpc_scratch`] returning `Err((errno, published))`.
    fn rpc_scratch_staged(
        &mut self,
        function: u32,
        tx_len: usize,
    ) -> Result<(u32, usize), (i32, bool)> {
        let s = unsafe { core::slice::from_raw_parts_mut(self.scratch, SCRATCH_BYTES) };
        let gsp = unsafe { &mut *self.gsp };
        gsp.rpc_inplace_staged(function, s, tx_len)
    }

    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`): staged variant returning `Err((errno, published))`
    /// so callers can retain and reconcile handles whose allocation request was published before a
    /// transport error. Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying
    /// `(client, object)` before creating a new firmware object of any class under that key.
    #[inline(never)]
    pub fn rm_alloc_staged(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, (i32, bool)> {
        if object != 0 {
            crate::ga10x_objects::reconcile_retained_handle(self, client, object)
                .map_err(|e| (e, false))?;
        }
        let h = RM_ALLOC_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len).map_err(|e| (e, false))?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| (EINVAL, false));
        w(b, 0, client)?;
        w(b, 4, parent)?;
        w(b, 8, object)?;
        w(b, 12, class)?;
        w(b, 20, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch_staged(function::GSP_RM_ALLOC, h + len)?;
        if res == 0 && n < h {
            return Err((EIO, true));
        }
        // SAFETY: `self.scratch` is exclusively owned for `SCRATCH_BYTES` bytes.
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else {
            fw::rd32(b, 16).unwrap_or(0x40)
        };
        if len > 0 && n >= h + len {
            fw::copy(params, &b[h..h + len]);
        }
        Ok(st)
    }

    /// `GSP_RM_ALLOC` (`rpc_gsp_rm_alloc_v03_00`): the RM status, with the parameters GSP-RM wrote back.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying `(client, object)`
    /// before creating a new firmware object of any class under that key.
    #[inline(never)]
    pub fn rm_alloc(
        &mut self,
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        self.rm_alloc_staged(client, parent, object, class, params)
            .map_err(|(e, _)| e)
    }

    #[inline(never)]
    fn rm_control_with_reply(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
        header: ControlHeader,
    ) -> Result<(u32, bool), (i32, bool)> {
        let h = RM_CONTROL_HEADER_BYTES;
        let len = params.len();
        let b = self.scratch(h + len).map_err(|e| (e, false))?;
        let w = |b: &mut [u8], o, v| fw::wr32(b, o, v).map_err(|_| (EINVAL, false));
        w(b, 0, client)?;
        w(b, 4, object)?;
        w(b, 8, cmd)?;
        w(b, 16, len as u32)?;
        fw::copy(&mut b[h..], params);
        let (res, n) = self.rpc_scratch_staged(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        rm_control_reply(res, &b[..n.min(b.len())], cmd, params, header)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): returns `(rm_status, copied_back)` where
    /// `copied_back` is `true` only when `rm_status == 0`, `params` is non-empty, and the GSP reply
    /// carried at least `h + params.len()` bytes. Note that `copied_back` indicates a full
    /// successful reply and does not track every mutation of `params`: controls matched by
    /// `fw::control_copies_params_on_error(cmd, rm_status)` (`0x0073_0108`, `0x0073_1341`,
    /// `0x0073_1343`, `0x0073_1383`) also copy their error/retry output fields into `params`
    /// while returning `(rm_status, false)`.
    #[inline(never)]
    pub fn rm_control_with_copyback(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<(u32, bool), i32> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::Optional)
            .map_err(|(e, _)| e)
    }

    #[inline(never)]
    pub fn rm_control_with_copyback_staged(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<(u32, bool), (i32, bool)> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::Required)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): staged variant returning `Err((errno, published))`.
    #[inline(never)]
    pub fn rm_control_staged(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, (i32, bool)> {
        self.rm_control_with_copyback_staged(client, object, cmd, params)
            .map(|(st, _)| st)
    }

    #[inline(never)]
    pub(crate) fn rm_page_directory_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, (i32, bool)> {
        self.rm_control_with_reply(client, object, cmd, params, ControlHeader::PageDirectory)
            .map(|(status, _)| status)
    }

    /// `GSP_RM_CONTROL` (`rpc_gsp_rm_control_v03_00`): returns the RM status. Parameters are copied
    /// back on success (`rm_status == 0` with a full payload), and complete error replies of the controls
    /// matched by `fw::control_copies_params_on_error` update `params` too; other errors leave `params` unchanged.
    #[inline(never)]
    /// Architecture-matched sysmembar flush (`kbusSendSysmembarSingle`):
    /// - GH100 / GB100 / GB102 (`SysmembarFlush::GspControl`): GSP internal control
    ///   `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` (`0x2080_0a70`, 0-byte payload).
    /// - GB10B / GB10C / GB110 / GB112 / GB20x / GB20B / GB20C / Rubin (`SysmembarFlush::XalUflush`):
    ///   direct XAL UFLUSH ticket pair `0x10f800` / `0x10f804`.
    /// - Turing / Ampere / Ada (`SysmembarFlush::LegacyUflush`): legacy `NV_UFLUSH_FB_FLUSH` `0x70000`.
    pub fn fb_flush(&mut self) -> Result<(), i32> {
        if self.mem.flush_mode == fw::SysmembarFlush::GspControl {
            self.mem.drain_bar1_wc();
            let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
            return match self.rm_control(c, s, fw::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR, &mut []) {
                Ok(0) => Ok(()),
                Ok(_) => Err(EIO),
                Err(e) => Err(e),
            };
        }
        self.mem.fb_flush()
    }

    /// Page-table writes made visible to the GPU before a TLB invalidate ([`Ga10xMem::flush_pt_writes`]) on Turing,
    /// Ampere and Ada. Other chips keep [`Self::fb_flush`]: `ZERO_FB` ones have their tables in system memory (stock
    /// `kbusFlush_GB10B`), and the read-only flush stock does on Hopper and Blackwell is not yet tried on them.
    pub fn flush_pt_writes(&mut self) -> Result<(), i32> {
        if self.mem.zero_fb || self.mem.flush_mode != fw::SysmembarFlush::LegacyUflush {
            return self.fb_flush();
        }
        self.mem.flush_pt_writes()
    }

    /// The cache operations of a GPU-cacheable system-memory free on Turing, Ampere and Ada
    /// (`memdescFlushGpuCaches` -> `kmemsysCacheOp_GM200`): sysmembar, L2 writeback, L2 sysmem invalidate.
    /// Hopper and later use `kmemsysCacheOp_GH100`, not done here. Failures are logged; stock goes on too.
    pub fn evict_sysmem_from_l2(&mut self) {
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        if !matches!(
            self.boot_id().arch_family(),
            Some(ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada)
        ) {
            return;
        }
        let flush = self.fb_flush();
        let deadline = ga10x_gsp::now_ns() + ga10x_gsp::GPU_TIMEOUT_US * 1000;
        let regs = &self.mem.regs;
        let stuck = fw::pre_hopper_evict_sysmem(
            |reg| regs.rd(reg),
            |reg, v| regs.wr(reg, v),
            || ga10x_gsp::now_ns() >= deadline,
        );
        if flush.is_err() || stuck.is_some() {
            ga10x_gsp::error(
                self.pci,
                b"sysmem free: GPU cache evict failed (sysmembar rc, stuck register)\0",
                flush.err().unwrap_or(0) as u64,
                u64::from(stuck.unwrap_or(0)),
                0,
                0,
            );
        }
    }

    // An unconfirmed registration keeps the range reserved until the pool is
    // destroyed. Only confirmed success permits host display operations.
    pub(crate) fn settle_display_instmem(&mut self, pa: u64, reply: Result<u32, (i32, bool)>) {
        if reply == Ok(0) {
            self.disp_instmem_pa = pa;
        } else if !is_ga10x_ambiguous_staged(reply) {
            self.mem.free(pa, 0x1_0000);
        }
    }

    pub fn rm_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        self.rm_control_with_copyback(client, object, cmd, params)
            .map(|(st, _)| st)
    }

    /// `GSP_RM_CONTROL` executed directly inside `self.scratch` (zero stack array, zero extra
    /// heap allocation). Calls `fill` with the zeroed `len`-byte parameter window, sends the
    /// RPC, and returns `(rm_status, Some(&[u8]))` when `rm_status == 0` and GSP-RM copied at
    /// least `len` reply bytes back.
    #[inline(never)]
    pub fn rm_control_in_scratch(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), u32>,
    ) -> Result<(u32, Option<&[u8]>), (i32, bool)> {
        let h = RM_CONTROL_HEADER_BYTES;
        let b = self.scratch(h + len).map_err(|e| (e, false))?;
        fw::wr32(b, 0, client).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 4, object).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 8, cmd).map_err(|_| (EINVAL, false))?;
        fw::wr32(b, 16, len as u32).map_err(|_| (EINVAL, false))?;
        if let Err(st) = fill(&mut b[h..h + len]) {
            return Ok((st, None));
        }
        let (res, n) = self.rpc_scratch_staged(function::GSP_RM_CONTROL, h + len)?;
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = rm_control_status(res, &b[..n.min(b.len())]).unwrap_or(0x40);
        if st == 0 && len > 0 && n >= h + len {
            Ok((0, Some(&b[h..h + len])))
        } else {
            Ok((st, None))
        }
    }

    /// `ALLOC_MEMORY` (`rpc_alloc_memory_v13_01`, `func::ALLOC_MEMORY = 0x04`): registers a
    /// contiguous physical/DMA memory descriptor with GSP-RM, returning the RM status.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying
    /// `(hdr.client, hdr.memory)` before registering a new firmware object under that key.
    #[inline(never)]
    pub fn rm_alloc_memory_contiguous(
        &mut self,
        hdr: &nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader,
        phys_addr: u64,
    ) -> Result<u32, i32> {
        if hdr.memory != 0 {
            crate::ga10x_objects::reconcile_retained_handle(self, hdr.client, hdr.memory)?;
        }
        let hdr_bytes = nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader::wire_header_bytes();
        let len = hdr_bytes + 8;
        let b = self.scratch(len)?;
        hdr.encode(&[phys_addr], b).map_err(|_| EINVAL)?;
        let (res, _) = self.rpc_scratch(nv_rs_core::gpu::gsp_rpc::func::ALLOC_MEMORY, len)?;
        Ok(res)
    }

    /// `FREE` (`rpc_free_v03_00`): the RM status.
    #[inline(never)]
    pub fn rm_free(&mut self, client: u32, parent: u32, object: u32) -> Result<u32, i32> {
        let b = self.scratch(FREE_PAYLOAD_BYTES)?;
        for (o, v) in [(0usize, client), (4, parent), (8, object)] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, n) = self.rpc_scratch(function::FREE, FREE_PAYLOAD_BYTES)?;
        if res != 0 {
            return Ok(res);
        }
        if n < FREE_PAYLOAD_BYTES {
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(fw::rd32(b, 12).unwrap_or(0x40))
    }

    /// `DUP_OBJECT` (`rpc_dup_object_v03_00` / `NVOS55_PARAMETERS_v03_00`, 28 bytes): the RM status.
    /// Reconciles (or rejects with `EBUSY`) any retained kernel VA entry occupying
    /// `(dst_client, dst_object)` before duplicating any firmware object under that key.
    #[inline(never)]
    pub fn rm_dup_object(
        &mut self,
        dst_client: u32,
        dst_parent: u32,
        dst_object: u32,
        src_client: u32,
        src_object: u32,
        flags: u32,
    ) -> Result<u32, i32> {
        if dst_object != 0 {
            crate::ga10x_objects::reconcile_retained_handle(self, dst_client, dst_object)?;
        }
        let b = self.scratch(DUP_OBJECT_PAYLOAD_BYTES)?;
        for (o, v) in [
            (0usize, dst_client),
            (4, dst_parent),
            (8, dst_object),
            (12, src_client),
            (16, src_object),
            (20, flags),
            (24, 0),
        ] {
            fw::wr32(b, o, v).map_err(|_| EINVAL)?;
        }
        let (res, n) = self.rpc_scratch(function::DUP_OBJECT, DUP_OBJECT_PAYLOAD_BYTES)?;
        if res != 0 {
            return Ok(res);
        }
        if n < DUP_OBJECT_PAYLOAD_BYTES {
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        Ok(fw::rd32(b, 24).unwrap_or(0x40))
    }

    /// A control on GSP-RM's internal subdevice that keeps the RM status: a teardown log built from this
    /// value tells a firmware refusal apart from a transport failure, which `internal_control()` collapses
    /// into the same `EREMOTEIO`.
    #[inline(never)]
    pub(crate) fn internal_control_status(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        self.rm_control(c, s, cmd, params)
    }

    /// A control on GSP-RM's internal subdevice whose `Ok` status is GSP-RM's own answer: a reply without the control
    /// header and `NV_ERR_TIMEOUT` are errors (`ETIMEDOUT`, as [`is_ga10x_ambiguous_staged`] classifies them), as is
    /// any transport failure, so a caller that frees memory on a refusal never frees it on a reply that may not be
    /// one. [`Self::internal_control_status`] gives such a reply as a status (0x40) instead.
    #[inline(never)]
    pub(crate) fn internal_control_answered(
        &mut self,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        self.rm_page_directory_control(c, s, cmd, params)
            .map_err(|(e, _)| e)
    }

    /// A control on GSP-RM's internal subdevice (the kernel side's own queries); RM errors as `EREMOTEIO`.
    #[inline(never)]
    pub(crate) fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<(), i32> {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        match self.rm_control(c, s, cmd, params)? {
            0 => Ok(()),
            st => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status)\0",
                    u64::from(cmd),
                    u64::from(st),
                    0,
                    0,
                );
                Err(EREMOTEIO)
            }
        }
    }

    /// `gpuConstructUserRegisterAccessMap_IMPL` (gpu_register_access_map.c:217, 615.71.09): the size GSP-RM reports
    /// with `NV2080_CTRL_CMD_INTERNAL_GPU_GET_USER_REGISTER_ACCESS_MAP` (0x20800a41, 20492 B, `userRegisterAccessMapSize`
    /// at 0), rounded up to 4 bytes. The stock CPU-RM reserves it in its heap (`memmgrCalcReservedFbSpaceHal_GM107`),
    /// so it is part of the heap size it reports. Stock fails the GPU's construction when the control fails
    /// (gpu.c:2187, `NV_ASSERT_OK_OR_RETURN(gpuConstructUserRegisterAccessMap(pGpu))`); so does this: the error is
    /// returned to `boot_rm`, whose caller tears the GPU down. Zero is kept only for a successful zero-size reply.
    #[inline(never)]
    fn user_register_access_map(&mut self, info: &fw::StaticInfo) -> Result<u64, i32> {
        const CMD: u32 = 0x2080_0a41;
        // R580 has two 4 KiB arrays; the GMC layout expands the compressed map.
        let len = if self.gmc() { 20492 } else { 8204 };
        match self
            .scratch_control_status(info.client, info.subdevice, CMD, len, |_| {})
            .map(|b| fw::rd32(b, 0).map(|n| u64::from(n).next_multiple_of(4)))
        {
            Ok(Ok(size)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"user register access map (bytes)\0",
                    size,
                    0,
                    0,
                    0,
                );
                Ok(size)
            }
            Ok(Err(_)) => Err(EIO),
            Err(e) => {
                let transport = matches!(e, SubdevCtrlErr::Transport);
                ga10x_gsp::error(
                    self.pci,
                    b"user register access map: control failed (transport)\0",
                    u64::from(transport),
                    0,
                    0,
                    0,
                );
                Err(if transport { EIO } else { EREMOTEIO })
            }
        }
    }

    /// Executes an internal GSP-RM subdevice control directly in `self.scratch` (zero stack
    /// array, zero heap allocation). Distinguishes transport failures (e.g. GSP RPC timeout)
    /// from permanent RM unsupported statuses vs transient RM failures.
    #[inline(never)]
    fn scratch_subdev_control_status(
        &mut self,
        cmd: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<&[u8], SubdevCtrlErr> {
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        self.scratch_control_status(client, subdev, cmd, len, fill)
    }

    fn scratch_control_status(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<&[u8], SubdevCtrlErr> {
        self.scratch_control_status_with_flags(client, object, cmd, 0, len, fill)
    }

    fn scratch_control_status_raw(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        flags: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<&[u8], (SubdevCtrlErr, u32)> {
        let h = RM_CONTROL_HEADER_BYTES;
        let b = self
            .scratch(h + len)
            .map_err(|e| (SubdevCtrlErr::Transport, e as u32))?;
        fw::wr32(b, 0, client).map_err(|_| (SubdevCtrlErr::Transport, 0))?;
        fw::wr32(b, 4, object).map_err(|_| (SubdevCtrlErr::Transport, 0))?;
        fw::wr32(b, 8, cmd).map_err(|_| (SubdevCtrlErr::Transport, 0))?;
        fw::wr32(b, 16, len as u32).map_err(|_| (SubdevCtrlErr::Transport, 0))?;
        fw::wr32(b, 20, flags).map_err(|_| (SubdevCtrlErr::Transport, 0))?;
        fill(&mut b[h..h + len]);
        let (res, n) = self
            .rpc_scratch(function::GSP_RM_CONTROL, h + len)
            .map_err(|e| (SubdevCtrlErr::Transport, e as u32))?;
        // SAFETY: `self.scratch` points to `SCRATCH_BYTES` readable bytes for `self`'s lifetime.
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let st = if res != 0 {
            res
        } else if n >= h {
            fw::rd32(b, 12).unwrap_or(0x40)
        } else {
            0x40
        };
        if st == 0 && n >= h + len {
            Ok(&b[h..h + len])
        } else if nv_rs_core::gpu::hwmon_telemetry::is_permanent_unsupported_rm_status(st) {
            Err((SubdevCtrlErr::RmPermanent, st))
        } else {
            Err((SubdevCtrlErr::RmTransient, st))
        }
    }

    fn scratch_control_status_with_flags(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        flags: u32,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<&[u8], SubdevCtrlErr> {
        self.scratch_control_status_raw(client, object, cmd, flags, len, fill)
            .map_err(|(err, _)| err)
    }

    /// Probes any still-pending static thermal/power channel indices and thermal limits from
    /// GSP-RM, preserving previously discovered values, caching permanent unsupported results
    /// separately, backing off on transient failures, and stopping immediately on a GSP
    /// transport failure (`returns false`) so a hung RPC does not serialize further timeouts.
    #[inline(never)]
    fn probe_hwmon_static(&mut self) -> bool {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        let mut progress = false;

        if self.hwmon_disc.therm_ch_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_CHANNEL_GET_INFO,
                ht::LEN_THERMAL_CHANNEL_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    let map = ht::parse_thermal_channels(rsp);
                    if !map.is_empty() {
                        self.record_hwmon_therm_map(map);
                    } else {
                        self.hwmon_disc.therm_ch_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.therm_ch_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.temp_max_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_EVENT_TEMP,
                ht::LEN_THERMAL_EVENT_TEMP,
                |buf| {
                    let _ = ht::encode_thermal_event_temp_req(buf, ht::THERMAL_EVENT_SLOWDOWN);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mc) = ht::decode_thermal_event_temp(rsp) {
                        self.hwmon_temp_max_mc = mc;
                        self.hwmon_disc.temp_max_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.temp_max_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.temp_max_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.temp_crit_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_EVENT_TEMP,
                ht::LEN_THERMAL_EVENT_TEMP,
                |buf| {
                    let _ = ht::encode_thermal_event_temp_req(buf, ht::THERMAL_EVENT_SHUTDOWN);
                },
            ) {
                Ok(rsp) => {
                    if let Some(mc) = ht::decode_thermal_event_temp(rsp) {
                        self.hwmon_temp_crit_mc = mc;
                        self.hwmon_disc.temp_crit_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.temp_crit_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.temp_crit_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        // Ada GSP-RM answers `0x2080_8546` with NOT_SUPPORTED; libnvidia-ml then takes the GPU
        // max operating temp and the slowdown/shutdown T.Limit offsets from `0x2080_852a` +
        // `0x2080_852c`. Run once the `0x2080_8546` probes have settled and one is unsupported.
        if self.hwmon_disc.therm_pol_state == ht::PROBE_PENDING
            && self.hwmon_disc.temp_max_state != ht::PROBE_PENDING
            && self.hwmon_disc.temp_crit_state != ht::PROBE_PENDING
        {
            if self.hwmon_disc.temp_max_state == ht::PROBE_READY
                && self.hwmon_disc.temp_crit_state == ht::PROBE_READY
            {
                self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
            } else {
                let mut pol = None;
                let mut transient = false;
                match self.scratch_subdev_control_status(
                    ht::CMD_THERMAL_POLICY_GET_INFO,
                    ht::LEN_THERMAL_POLICY_GET_INFO,
                    |_| {},
                ) {
                    Ok(rsp) => pol = ht::parse_thermal_policy_info(rsp),
                    Err(SubdevCtrlErr::RmPermanent) => {
                        self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                        progress = true;
                    }
                    Err(SubdevCtrlErr::RmTransient) => transient = true,
                    Err(SubdevCtrlErr::Transport) => {
                        self.hwmon_disc.finish_probe(progress);
                        return false;
                    }
                }
                if let Some((mask, idx)) = pol {
                    match self.scratch_subdev_control_status(
                        ht::CMD_THERMAL_POLICY_GET_CONTROL,
                        ht::LEN_THERMAL_POLICY_GET_CONTROL,
                        |buf| {
                            let _ = ht::encode_thermal_policy_control_req(buf, mask);
                        },
                    ) {
                        Ok(rsp) => {
                            if let Some((slow, shut)) = ht::decode_thermal_policy_limits(rsp, idx) {
                                if self.hwmon_disc.temp_max_state != ht::PROBE_READY {
                                    self.hwmon_temp_max_mc = slow;
                                    self.hwmon_disc.temp_max_state = ht::PROBE_READY;
                                }
                                if self.hwmon_disc.temp_crit_state != ht::PROBE_READY {
                                    self.hwmon_temp_crit_mc = shut;
                                    self.hwmon_disc.temp_crit_state = ht::PROBE_READY;
                                }
                                self.hwmon_disc.therm_pol_state = ht::PROBE_READY;
                            } else {
                                self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                            }
                            progress = true;
                        }
                        Err(SubdevCtrlErr::RmPermanent) => {
                            self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                            progress = true;
                        }
                        Err(SubdevCtrlErr::RmTransient) => {}
                        Err(SubdevCtrlErr::Transport) => {
                            self.hwmon_disc.finish_probe(progress);
                            return false;
                        }
                    }
                } else if !transient && self.hwmon_disc.therm_pol_state == ht::PROBE_PENDING {
                    // Reply decoded but carried no usable GPU-max policy (not a transient error).
                    self.hwmon_disc.therm_pol_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
            }
        }
        if self.hwmon_disc.pwr_mon_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_MONITOR_GET_INFO,
                ht::LEN_PMGR_PWR_MONITOR_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    let rails = nv_rs_core::gpu::hwmon_12vhpwr::parse_pwr_monitor_rail_channels(rsp);
                    let mask = ht::parse_pwr_monitor_info(rsp);
                    self.record_hwmon_pwr_rails(rails);
                    if let Some(mask) = mask {
                        self.hwmon_pwr_mask = mask;
                        self.hwmon_disc.pwr_mon_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.pwr_mon_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.pwr_mon_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.pwr_pol_info_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_POLICY_GET_INFO,
                ht::LEN_PMGR_PWR_POLICY_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some(idx) = ht::parse_pwr_policy_info(rsp) {
                        self.hwmon_pwr_policy_hint = idx;
                        self.hwmon_disc.pwr_pol_info_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.pwr_pol_info_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.pwr_pol_info_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        if self.hwmon_disc.pwr_pol_info_state != ht::PROBE_PENDING
            && self.hwmon_disc.pwr_pol_limit_state == ht::PROBE_PENDING
        {
            // Verify which semantic policy index (table hint, boot-discovered TGP, RTP=1, TGP=0, MXP=2)
            // answers `0x2080_a61f`.
            let candidates = [
                if self.hwmon_disc.pwr_pol_info_state == ht::PROBE_READY {
                    self.hwmon_pwr_policy_hint
                } else {
                    0xff
                },
                if self.pwr_tgp_valid {
                    self.pwr_tgp_policy_idx
                } else {
                    0xff
                },
                0x01,
                0x08,
                0x00,
                0x02,
                0x03,
            ];
            let mut chosen = None;
            let mut saw_transient = false;
            for cand in candidates {
                if cand >= 32 {
                    continue;
                }
                match self.scratch_subdev_control_status(
                    ht::CMD_PMGR_PWR_POLICY_LIMIT_GET,
                    ht::LEN_PMGR_PWR_POLICY_LIMIT_GET,
                    |buf| {
                        let _ = ht::encode_pwr_policy_limit_req(buf, cand);
                    },
                ) {
                    Ok(rsp) => {
                        if ht::decode_pwr_policy_limit(rsp).is_some() {
                            chosen = Some(cand);
                            break;
                        }
                    }
                    Err(SubdevCtrlErr::RmTransient) => {
                        saw_transient = true;
                    }
                    Err(SubdevCtrlErr::RmPermanent) => {}
                    Err(SubdevCtrlErr::Transport) => {
                        self.hwmon_disc.finish_probe(progress);
                        return false;
                    }
                }
            }
            if let Some(idx) = chosen {
                self.hwmon_pwr_policy_idx = idx;
                self.hwmon_disc.pwr_pol_limit_state = ht::PROBE_READY;
                progress = true;
            } else if !saw_transient {
                self.hwmon_disc.pwr_pol_limit_state = ht::PROBE_UNSUPPORTED;
                progress = true;
            }
        }
        if self.hwmon_disc.volt_rail_state == ht::PROBE_PENDING {
            match self.scratch_subdev_control_status(
                ht::CMD_VOLT_RAILS_GET_INFO,
                ht::LEN_VOLT_RAILS_GET_INFO,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some((mask, idx)) = ht::parse_volt_rails_info(rsp) {
                        self.hwmon_volt_rail_mask = mask;
                        self.hwmon_volt_rail_idx = idx;
                        self.hwmon_disc.volt_rail_state = ht::PROBE_READY;
                    } else {
                        self.hwmon_disc.volt_rail_state = ht::PROBE_UNSUPPORTED;
                    }
                    progress = true;
                }
                Err(SubdevCtrlErr::RmPermanent) => {
                    self.hwmon_disc.volt_rail_state = ht::PROBE_UNSUPPORTED;
                    progress = true;
                }
                Err(SubdevCtrlErr::RmTransient) => {}
                Err(SubdevCtrlErr::Transport) => {
                    self.hwmon_disc.finish_probe(progress);
                    return false;
                }
            }
        }
        self.hwmon_disc.finish_probe(progress);
        true
    }

    /// Records discovered GPU edge, hotspot, and VRAM thermal channels from `0x2080_853a`.
    pub(crate) fn record_hwmon_therm_map(
        &mut self,
        map: nv_rs_core::gpu::hwmon_telemetry::ThermalChannelMap,
    ) {
        let mut bits = 0u8;
        if let Some(ch) = map.gpu_edge {
            if ch < 32 {
                self.hwmon_therm_ch = ch;
                bits |= 1 << 0;
            }
        }
        if let Some(ch) = map.gpu_hotspot {
            if ch < 32 {
                self.hwmon_therm_hotspot_ch = ch;
                bits |= 1 << 1;
            }
        }
        if let Some(ch) = map.vram_junc {
            if ch < 32 {
                self.hwmon_therm_mem_ch = ch;
                bits |= 1 << 2;
            }
        }
        if bits != 0 {
            self.hwmon_therm_valid_bits = bits;
            self.hwmon_disc.therm_ch_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_READY;
        }
    }

    /// Returns the discovered thermal channel map (edge, hotspot, VRAM), or empty if unknown.
    pub(crate) fn hwmon_therm_map(&self) -> nv_rs_core::gpu::hwmon_telemetry::ThermalChannelMap {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        if self.hwmon_disc.therm_ch_state != ht::PROBE_READY {
            return ht::ThermalChannelMap::default();
        }
        ht::ThermalChannelMap {
            gpu_edge: ((self.hwmon_therm_valid_bits & (1 << 0)) != 0)
                .then_some(self.hwmon_therm_ch),
            gpu_hotspot: ((self.hwmon_therm_valid_bits & (1 << 1)) != 0)
                .then_some(self.hwmon_therm_hotspot_ch),
            vram_junc: ((self.hwmon_therm_valid_bits & (1 << 2)) != 0)
                .then_some(self.hwmon_therm_mem_ch),
        }
    }

    /// Shutdown temperature in millidegrees Celsius from the cached thermal limits, running the
    /// lazy hwmon probe when the limits are still pending. On R580 GSP-RM
    /// `0x2080_8546` answers the shutdown event with `NOT_SUPPORTED`; the
    /// `0x2080_852a`/`0x2080_852c` policy fallback supplies the threshold (94 C on a
    /// CMP 50HX). The probe honours the shared `HwmonDiscovery::should_probe()` retry
    /// schedule so a transient failure backs off instead of repeating discovery RPCs on
    /// every query; the first request (no backoff yet) probes immediately. Callers encoding
    /// the `0x2080_8546` event reply (whole degrees) divide by 1000; the hwmon sample keeps
    /// the cached millidegrees so it matches what ordinary polling publishes (`94500` mC is
    /// not truncated to `94000` mC).
    pub(crate) fn thermal_shutdown_mc(&mut self) -> Option<i32> {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        let pending = self.hwmon_disc.temp_crit_state == ht::PROBE_PENDING
            || (self.hwmon_disc.temp_crit_state != ht::PROBE_READY
                && self.hwmon_disc.therm_pol_state == ht::PROBE_PENDING);
        if pending && self.hwmon_disc.should_probe() {
            self.probe_hwmon_static();
        }
        if self.hwmon_disc.temp_crit_state == ht::PROBE_READY
            && (30_000..=150_000).contains(&self.hwmon_temp_crit_mc)
        {
            Some(self.hwmon_temp_crit_mc)
        } else {
            None
        }
    }

    /// Records the primary GPU voltage rail mask and logic rail index discovered from `0x2080_b201`.
    pub(crate) fn record_hwmon_volt_rail(&mut self, mask: u32, idx: u8) {
        if mask != 0 && idx < 32 {
            self.hwmon_volt_rail_mask = mask;
            self.hwmon_volt_rail_idx = idx;
            self.hwmon_disc.volt_rail_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_READY;
        }
    }

    /// Returns the discovered primary GPU logic voltage rail index, if known.
    pub(crate) fn primary_hwmon_volt_rail(&self) -> Option<u8> {
        (self.hwmon_disc.volt_rail_state == nv_rs_core::gpu::hwmon_telemetry::PROBE_READY)
            .then_some(self.hwmon_volt_rail_idx)
    }

    /// Records PMGR electrical rail channel indices discovered from `0x2080_a612`.
    /// Immutable once populated for this runtime so partial NVML queries cannot shift slot semantics.
    pub(crate) fn record_hwmon_pwr_rails(
        &mut self,
        map: nv_rs_core::gpu::hwmon_12vhpwr::PwrRailChannelMap,
    ) {
        if self.hwmon_pwr_rails.is_empty() && !map.is_empty() {
            self.hwmon_pwr_rails = map;
        }
    }

    /// True when this board is eligible for dedicated `NV40_I2C` 12V-2x6 pin probing under `mode`.
    fn hwmon_i2c_probe_eligible(&self, mode: u32) -> bool {
        mode == 2
            || nv_rs_core::gpu::hwmon_12vhpwr::lookup_12vhpwr_board(
                self.pci_device_id,
                self.pci_subsys_vendor,
                self.pci_subsys_device,
            )
            .is_some()
    }

    /// True when `curr1..6` / `in1..6` channels are reserved for dedicated 12V-2x6 connector pins:
    /// respects any already-bound hwmon registration source across firmware restarts, and avoids
    /// reserving pending probes when `hwmon_poll_ms == 0` prevents active I2C probing from running.
    fn hwmon_pin_channels_reserved_for_i2c(&self, mode: u32) -> bool {
        use nv_rs_core::gpu::hwmon_12vhpwr as p12;
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        match hwmon_bound_pin_source(self.gpu_id) {
            p12::PIN_SOURCE_PMGR_RAIL => false,
            p12::PIN_SOURCE_12VHPWR_PIN => true,
            _ => {
                self.hwmon_i2c_state == ht::PROBE_READY
                    || (self.hwmon_i2c_state == ht::PROBE_PENDING
                        && hwmon_poll_ms_val() != 0
                        && self.hwmon_i2c_probe_eligible(mode))
            }
        }
    }

    /// Returns PMGR multi-rail channels eligible for zero-extra-RPC NVML mirroring.
    /// Returns `None` when `hwmon_12vhpwr_pins == 0` or while this GPU's `curr1..6` channels are
    /// reserved for a dedicated 12V-2x6 connector monitor so sysfs channel semantics never flip.
    pub(crate) fn hwmon_pwr_rails_for_mirror(
        &self,
    ) -> Option<&nv_rs_core::gpu::hwmon_12vhpwr::PwrRailChannelMap> {
        let mode = hwmon_12vhpwr_pins_mode();
        if mode == 0
            || self.hwmon_pwr_rails.is_empty()
            || self.hwmon_pin_channels_reserved_for_i2c(mode)
        {
            return None;
        }
        Some(&self.hwmon_pwr_rails)
    }

    fn bump_hwmon_i2c_backoff(&mut self) {
        let next = if self.hwmon_i2c_backoff == 0 {
            1
        } else {
            self.hwmon_i2c_backoff.saturating_mul(2).min(32)
        };
        self.hwmon_i2c_backoff = next;
        self.hwmon_i2c_skip = next;
    }

    /// Retires `hwmon_i2c_handle` in GSP-RM, treating `NV_OK` (`0`) or `OBJECT_NOT_FOUND` (`0x57`)
    /// as confirmed absence. Returns `Ok(true)` if retired, `Ok(false)` on retryable RM status,
    /// or `Err(())` on GSP transport error; retains `hwmon_i2c_handle` until retirement succeeds.
    fn release_hwmon_i2c_handle(&mut self, client: u32, subdev: u32) -> Result<bool, ()> {
        let handle = self.hwmon_i2c_handle;
        if handle == 0 {
            self.hwmon_i2c_free_pending = false;
            self.hwmon_i2c_alloc_uncertain = false;
            return Ok(true);
        }
        match self.rm_free(client, subdev, handle) {
            Ok(0 | crate::ga10x_objects::ST_OBJECT_NOT_FOUND) => {
                self.hwmon_i2c_handle = 0;
                self.hwmon_i2c_free_pending = false;
                self.hwmon_i2c_alloc_uncertain = false;
                Ok(true)
            }
            Ok(_) => Ok(false),
            Err(_) => Err(()),
        }
    }

    /// Retires `hwmon_i2c_handle` and marks dedicated 12V-2x6 probing unsupported once confirmed,
    /// or latches `hwmon_i2c_free_pending` with backoff so subsequent polls retry only `rm_free`.
    fn retire_hwmon_i2c_as_unsupported(&mut self, client: u32, subdev: u32) -> bool {
        match self.release_hwmon_i2c_handle(client, subdev) {
            Ok(true) => {
                self.hwmon_i2c_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_UNSUPPORTED;
                self.hwmon_i2c_backoff = 0;
                self.hwmon_i2c_skip = 0;
                true
            }
            Ok(false) => {
                self.hwmon_i2c_free_pending = true;
                self.bump_hwmon_i2c_backoff();
                true
            }
            Err(()) => {
                self.hwmon_i2c_free_pending = true;
                self.bump_hwmon_i2c_backoff();
                false
            }
        }
    }

    /// Lazily allocates `NV40_I2C` (`0x402c`) under the internal subdevice and probes for an
    /// `IT8915FN` 6-pin 12V-2x6 monitor strictly through GSP-RM's FINN-serialized `0x402c_0105`
    /// (`I2C_BUFFER_RW`) control. Returns `Ok(Some(snap))` with the bound discovery frame so the
    /// caller publishes it directly without discarding any guard alert, `Ok(None)` when not bound
    /// yet/unsupported, and `Err(())` only on GSP transport failure.
    #[inline(never)]
    fn probe_hwmon_12vhpwr_i2c(
        &mut self,
        mode: u32,
    ) -> Result<Option<nv_rs_core::gpu::hwmon_12vhpwr::PinTelemetrySnapshot>, ()> {
        use nv_rs_core::gpu::hwmon_12vhpwr as p12;
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        const HWMON_I2C_HANDLE: u32 = 0x5c00_402c;
        const RM_STATUS_TIMEOUT: u32 = 0x65;

        if self.hwmon_i2c_state != ht::PROBE_PENDING {
            return Ok(None);
        }
        if self.hwmon_i2c_skip > 0 {
            self.hwmon_i2c_skip -= 1;
            return Ok(None);
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        if client == 0 || subdev == 0 {
            return Ok(None);
        }
        // Finish retiring an unconfirmed handle directly without issuing controls on it.
        if self.hwmon_i2c_free_pending {
            return if self.retire_hwmon_i2c_as_unsupported(client, subdev) {
                Ok(None)
            } else {
                Err(())
            };
        }
        // Reconcile an uncertain published `rm_alloc` before attempting another allocation.
        if self.hwmon_i2c_alloc_uncertain {
            match self.release_hwmon_i2c_handle(client, subdev) {
                Ok(true) => {}
                Ok(false) => {
                    self.bump_hwmon_i2c_backoff();
                    return Ok(None);
                }
                Err(()) => {
                    self.bump_hwmon_i2c_backoff();
                    return Err(());
                }
            }
        }
        // If the surviving hwmon registration is already permanently bound to PMGR rails
        // (e.g. after passive mode or an earlier runtime's fallback), stay on PMGR rails rather
        // than probing an I2C source the registration would reject.
        if hwmon_bound_pin_source(self.gpu_id) == p12::PIN_SOURCE_PMGR_RAIL {
            return if self.retire_hwmon_i2c_as_unsupported(client, subdev) {
                Ok(None)
            } else {
                Err(())
            };
        }
        let profile = if mode == 2 {
            p12::PinBoardProfile {
                i2c_addr_7bit: p12::IT8915FN_I2C_ADDR_7BIT,
                reg_base: p12::IT8915FN_REG_BASE,
            }
        } else if let Some(p) = p12::lookup_12vhpwr_board(
            self.pci_device_id,
            self.pci_subsys_vendor,
            self.pci_subsys_device,
        ) {
            p
        } else {
            self.hwmon_i2c_state = ht::PROBE_UNSUPPORTED;
            self.hwmon_i2c_backoff = 0;
            self.hwmon_i2c_skip = 0;
            return Ok(None);
        };

        if self.hwmon_i2c_handle == 0 {
            match self.rm_alloc_staged(
                client,
                subdev,
                HWMON_I2C_HANDLE,
                p12::CLASS_NV40_I2C,
                &mut [],
            ) {
                Ok(0) => {
                    self.hwmon_i2c_handle = HWMON_I2C_HANDLE;
                    self.hwmon_i2c_alloc_uncertain = false;
                }
                Ok(RM_STATUS_TIMEOUT) => {
                    self.hwmon_i2c_handle = HWMON_I2C_HANDLE;
                    self.hwmon_i2c_alloc_uncertain = true;
                    self.bump_hwmon_i2c_backoff();
                    return Ok(None);
                }
                Ok(st) if ht::is_permanent_unsupported_rm_status(st) => {
                    self.hwmon_i2c_state = ht::PROBE_UNSUPPORTED;
                    self.hwmon_i2c_backoff = 0;
                    self.hwmon_i2c_skip = 0;
                    return Ok(None);
                }
                Ok(_) => {
                    self.bump_hwmon_i2c_backoff();
                    return Ok(None);
                }
                Err((_, true)) => {
                    self.hwmon_i2c_handle = HWMON_I2C_HANDLE;
                    self.hwmon_i2c_alloc_uncertain = true;
                    self.bump_hwmon_i2c_backoff();
                    return Err(());
                }
                Err((_, false)) => return Err(()),
            }
        }
        let handle = self.hwmon_i2c_handle;
        let port_mask = match self.scratch_control_status(
            client,
            handle,
            p12::CMD_I2C_GET_PORT_INFO,
            p12::LEN_I2C_GET_PORT_INFO,
            |_| {},
        ) {
            Ok(rsp) => p12::parse_i2c_usable_port_mask(rsp),
            Err(SubdevCtrlErr::RmPermanent) => {
                return if self.retire_hwmon_i2c_as_unsupported(client, subdev) {
                    Ok(None)
                } else {
                    Err(())
                };
            }
            Err(SubdevCtrlErr::RmTransient) => {
                self.bump_hwmon_i2c_backoff();
                return Ok(None);
            }
            Err(SubdevCtrlErr::Transport) => return Err(()),
        };

        let mut raw24 = [0u8; p12::IT8915FN_DATA_LEN];
        let mut saw_transient = false;
        let mut port = 0u8;
        while port < 16 {
            if (port_mask & (1u16 << port)) != 0 {
                match self.scratch_control_status_with_flags(
                    client,
                    handle,
                    p12::CMD_I2C_TRANSACTION,
                    p12::RM_CONTROL_FLAG_SERIALIZED,
                    p12::FINN_I2C_BUFFER_24_BYTES,
                    |buf| {
                        let _ = p12::encode_i2c_buffer_read_finn(
                            port,
                            profile.i2c_addr_7bit,
                            profile.reg_base,
                            p12::IT8915FN_DATA_LEN,
                            buf,
                        );
                    },
                ) {
                    Ok(rsp) => {
                        if p12::decode_i2c_buffer_read_finn(rsp, &mut raw24)
                            == Some(p12::IT8915FN_DATA_LEN)
                        {
                            if let Some(snap) = p12::decode_it8915fn_pins(&raw24) {
                                if p12::is_it8915fn_monitor_probe(&snap) {
                                    self.hwmon_i2c_port = port;
                                    self.hwmon_i2c_addr_7bit = profile.i2c_addr_7bit;
                                    self.hwmon_i2c_reg_base = profile.reg_base;
                                    self.hwmon_i2c_state = ht::PROBE_READY;
                                    self.hwmon_i2c_backoff = 0;
                                    self.hwmon_i2c_skip = 0;
                                    ga10x_gsp::note(
                                        self.pci,
                                        b"hwmon 12VHPWR I2C monitor bound (port, addr7, reg, mode)\0",
                                        u64::from(port),
                                        u64::from(profile.i2c_addr_7bit),
                                        u64::from(profile.reg_base),
                                        u64::from(mode),
                                    );
                                    return Ok(Some(snap));
                                }
                                // A valid IT8915FN-shaped frame decoded with live 12V rail(s),
                                // but one or more pins fell outside healthy discovery bounds
                                // (e.g., temporary open contact or >25 A overcurrent). Keep
                                // discovery retryable with backoff instead of retiring forever.
                                saw_transient = true;
                            }
                        }
                    }
                    Err(SubdevCtrlErr::Transport) => return Err(()),
                    Err(SubdevCtrlErr::RmTransient) => {
                        saw_transient = true;
                    }
                    Err(SubdevCtrlErr::RmPermanent) => {}
                }
            }
            port += 1;
        }
        if saw_transient {
            self.bump_hwmon_i2c_backoff();
            return Ok(None);
        }
        if self.retire_hwmon_i2c_as_unsupported(client, subdev) {
            Ok(None)
        } else {
            Err(())
        }
    }

    /// Reads 6-pin 12V-2x6 telemetry from the discovered `NV40_I2C` port in one GSP-RM RPC.
    /// Returns `Err(())` only on GSP transport failure.
    #[inline(never)]
    fn poll_hwmon_12vhpwr_i2c(
        &mut self,
    ) -> Result<Option<nv_rs_core::gpu::hwmon_12vhpwr::PinTelemetrySnapshot>, ()> {
        use nv_rs_core::gpu::hwmon_12vhpwr as p12;
        use nv_rs_core::gpu::hwmon_telemetry as ht;

        if self.hwmon_i2c_state != ht::PROBE_READY || self.hwmon_i2c_handle == 0 {
            return Ok(None);
        }
        let (client, handle) = (self.mem.info.client, self.hwmon_i2c_handle);
        let (port, addr7, reg) = (
            self.hwmon_i2c_port,
            self.hwmon_i2c_addr_7bit,
            self.hwmon_i2c_reg_base,
        );
        let mut raw24 = [0u8; p12::IT8915FN_DATA_LEN];
        match self.scratch_control_status_with_flags(
            client,
            handle,
            p12::CMD_I2C_TRANSACTION,
            p12::RM_CONTROL_FLAG_SERIALIZED,
            p12::FINN_I2C_BUFFER_24_BYTES,
            |buf| {
                let _ = p12::encode_i2c_buffer_read_finn(
                    port,
                    addr7,
                    reg,
                    p12::IT8915FN_DATA_LEN,
                    buf,
                );
            },
        ) {
            Ok(rsp) => {
                if p12::decode_i2c_buffer_read_finn(rsp, &mut raw24) == Some(p12::IT8915FN_DATA_LEN)
                {
                    Ok(p12::decode_it8915fn_pins(&raw24))
                } else {
                    Ok(None)
                }
            }
            Err(SubdevCtrlErr::Transport) => Err(()),
            Err(_) => Ok(None),
        }
    }

    /// Queries live temperature, power, power cap, clocks, utilization, and P-state from GSP-RM.
    /// Stops the batch immediately if any RPC hits a GSP transport timeout so already-decoded
    /// fields are still published without serializing further 10-second timeouts under the RM lock.
    #[inline(never)]
    pub(crate) fn poll_hwmon(&mut self) -> nv_rs_core::gpu::hwmon_telemetry::HwmonSample {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        // a GMCAPI-release GSP-RM is not sent the PMGR/CLK/PERF/thermal controls (their layouts there are not
        // verified): its sample comes from the RUSD sections GSP-RM writes (`gsp_route::rusd_hwmon_sample`)
        if self.gmc() {
            return unsafe { crate::rmapi_node::ga10x_rusd_hwmon_sample(self) };
        }
        let transport_ok = if self.hwmon_disc.should_probe() {
            self.probe_hwmon_static()
        } else {
            true
        };
        let mut s = ht::HwmonSample::default();
        if self.hwmon_disc.temp_max_state == ht::PROBE_READY && self.hwmon_temp_max_mc > 0 {
            s.temp_max_mc = self.hwmon_temp_max_mc;
            s.valid_mask |= ht::VALID_TEMP_MAX;
        }
        if self.hwmon_disc.temp_crit_state == ht::PROBE_READY && self.hwmon_temp_crit_mc > 0 {
            s.temp_crit_mc = self.hwmon_temp_crit_mc;
            s.valid_mask |= ht::VALID_TEMP_CRIT;
        }
        if !transport_ok {
            return s;
        }
        let therm_map = self.hwmon_therm_map();
        let therm_mask = therm_map.poll_mask();
        if therm_mask != 0 {
            match self.scratch_subdev_control_status(
                ht::CMD_THERMAL_CHANNEL_GET_STATUS,
                ht::LEN_THERMAL_CHANNEL_GET_STATUS,
                |buf| {
                    let _ = ht::encode_thermal_channel_status_mask_req(buf, therm_mask);
                },
            ) {
                Ok(rsp) => {
                    let _ = ht::decode_thermal_channels_status(rsp, therm_map, &mut s);
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        let pin_mode = hwmon_12vhpwr_pins_mode();
        let mut pmgr_pin_snap = nv_rs_core::gpu::hwmon_12vhpwr::PinTelemetrySnapshot::default();
        let mut pmgr_pin_acq_ns = 0u64;
        if self.hwmon_disc.pwr_mon_state == ht::PROBE_READY && self.hwmon_pwr_mask != 0 {
            let mask = self.hwmon_pwr_mask;
            let pwr_rails = self.hwmon_pwr_rails;
            match self.scratch_subdev_control_status(
                ht::CMD_PMGR_PWR_MONITOR_GET_STATUS,
                ht::LEN_PMGR_PWR_MONITOR_GET_STATUS,
                |buf| {
                    let _ = ht::encode_pwr_monitor_status_req(buf, mask);
                },
            ) {
                Ok(rsp) => {
                    if let Some(uw) = ht::decode_pwr_monitor_status(rsp) {
                        s.power_uw = uw;
                        s.valid_mask |= ht::VALID_POWER;
                    }
                    if pin_mode != 0 && !pwr_rails.is_empty() {
                        pmgr_pin_snap =
                            nv_rs_core::gpu::hwmon_12vhpwr::decode_pwr_monitor_rail_status(
                                rsp,
                                &pwr_rails,
                            );
                        if pmgr_pin_snap.valid_mask != 0 {
                            pmgr_pin_acq_ns = ga10x_gsp::now_ns();
                        }
                    }
                }
                Err(SubdevCtrlErr::Transport) => return s,
                Err(_) => {}
            }
        }
        let mut dedicated_applied = false;
        'post_pmgr: {
            if self.hwmon_disc.pwr_pol_limit_state == ht::PROBE_READY {
                let idx = self.hwmon_pwr_policy_idx;
                match self.scratch_subdev_control_status(
                    ht::CMD_PMGR_PWR_POLICY_LIMIT_GET,
                    ht::LEN_PMGR_PWR_POLICY_LIMIT_GET,
                    |buf| {
                        let _ = ht::encode_pwr_policy_limit_req(buf, idx);
                    },
                ) {
                    Ok(rsp) => {
                        if let Some(uw) = ht::decode_pwr_policy_limit(rsp) {
                            s.power_cap_uw = uw;
                            s.valid_mask |= ht::VALID_POWER_CAP;
                        }
                    }
                    Err(SubdevCtrlErr::Transport) => break 'post_pmgr,
                    Err(_) => {}
                }
            }
            match self.scratch_subdev_control_status(
                ht::CMD_CLK_GET_INFO_V2,
                ht::LEN_CLK_GET_INFO_V2,
                |buf| {
                    let _ = ht::encode_clk_get_info_v2_req(buf);
                },
            ) {
                Ok(rsp) => {
                    let (gpc, mem) = ht::decode_clk_get_info_v2(rsp);
                    if let Some(m) = gpc {
                        s.gpc_mhz = m;
                        s.valid_mask |= ht::VALID_GPC_CLK;
                    }
                    if let Some(m) = mem {
                        s.mem_mhz = m;
                        s.valid_mask |= ht::VALID_MEM_CLK;
                    }
                }
                Err(SubdevCtrlErr::Transport) => break 'post_pmgr,
                Err(_) => {}
            }
            match self.scratch_subdev_control_status(
                ht::CMD_PERF_GET_UTILIZATION_V2,
                ht::LEN_PERF_GET_UTILIZATION_V2,
                |buf| {
                    let _ = ht::encode_perf_util_v2_req(buf);
                },
            ) {
                Ok(rsp) => {
                    let (gpu, mem) = ht::decode_perf_util_v2(rsp);
                    if let Some(p) = gpu {
                        s.gpu_util_pct = p;
                        s.valid_mask |= ht::VALID_GPU_UTIL;
                    }
                    if let Some(p) = mem {
                        s.mem_util_pct = p;
                        s.valid_mask |= ht::VALID_MEM_UTIL;
                    }
                }
                Err(SubdevCtrlErr::Transport) => break 'post_pmgr,
                Err(_) => {}
            }
            match self.scratch_subdev_control_status(
                ht::CMD_PERF_GET_CURRENT_PSTATE,
                ht::LEN_PERF_GET_CURRENT_PSTATE,
                |_| {},
            ) {
                Ok(rsp) => {
                    if let Some(ps) = ht::decode_current_pstate(rsp) {
                        s.pstate = ps;
                        s.valid_mask |= ht::VALID_PSTATE;
                    }
                }
                Err(SubdevCtrlErr::Transport) => break 'post_pmgr,
                Err(_) => {}
            }
            if self.hwmon_disc.volt_rail_state == ht::PROBE_READY && self.hwmon_volt_rail_mask != 0
            {
                let mask = self.hwmon_volt_rail_mask;
                let idx = self.hwmon_volt_rail_idx;
                match self.scratch_subdev_control_status(
                    ht::CMD_VOLT_RAILS_GET_STATUS,
                    ht::LEN_VOLT_RAILS_GET_STATUS,
                    |buf| {
                        let _ = ht::encode_volt_rails_status_req(buf, mask);
                    },
                ) {
                    Ok(rsp) => {
                        if let Some(mv) = ht::decode_volt_rails_status_mv(rsp, Some(idx)) {
                            s.volt_mv = mv;
                            s.valid_mask |= ht::VALID_VOLT;
                        }
                    }
                    Err(SubdevCtrlErr::Transport) => break 'post_pmgr,
                    Err(_) => {}
                }
            }
            if pin_mode != 0 {
                let mut probed_snap = None;
                if self.hwmon_i2c_state == ht::PROBE_PENDING {
                    match self.probe_hwmon_12vhpwr_i2c(pin_mode) {
                        Ok(snap) => probed_snap = snap,
                        Err(()) => break 'post_pmgr,
                    }
                }
                if let Some(snap) = probed_snap {
                    let _ = s.apply_pin_telemetry(&snap);
                    dedicated_applied = true;
                } else if self.hwmon_i2c_state == ht::PROBE_READY {
                    match self.poll_hwmon_12vhpwr_i2c() {
                        Ok(Some(snap)) => {
                            let _ = s.apply_pin_telemetry(&snap);
                            dedicated_applied = true;
                        }
                        Ok(None) => {}
                        Err(()) => break 'post_pmgr,
                    }
                }
            }
        }
        // Preserve a fresh PMGR rail snapshot across normal polling or fast post-PMGR transport
        // errors only when `curr1..6` are not reserved for a dedicated 12V-2x6 monitor, carrying
        // elapsed acquisition age in ms so `hwmon_adapter.c` enforces the 2 s TTL from acquisition.
        const HWMON_PIN_ACQ_MAX_AGE_MS: u64 = 2_000;
        if !dedicated_applied
            && !self.hwmon_pin_channels_reserved_for_i2c(pin_mode)
            && pmgr_pin_snap.valid_mask != 0
        {
            let age_ms = ga10x_gsp::now_ns()
                .saturating_sub(pmgr_pin_acq_ns)
                .div_ceil(1_000_000);
            if age_ms < HWMON_PIN_ACQ_MAX_AGE_MS && s.apply_pin_telemetry(&pmgr_pin_snap) {
                s.pin_acq_age_ms = age_ms as u32;
            }
        }
        s
    }

    // ---- facts from GSP-RM at boot ----
    /// GSP-RM's static info. Tells the control cache as well when MIG does not exist on this GPU, as stock decides it:
    /// `PDB_PROP_GPU_MIG_SUPPORTED` is true only on the chips of `g_gpu_nvoc.c` (`BootId::may_have_mig`), and there
    /// `gpuStatePreInit` clears it when `gpuValidateMIGSupport_KERNEL` returns a false `bIsMigSupported`. Where MIG
    /// exists its mode can change, and the cache waits until a client's `GPU_SMC_MODE` query shows it.
    fn static_info(&mut self) -> Result<fw::StaticInfo, i32> {
        let info = self.read_static_info()?;
        if !(self.boot_id().may_have_mig() && info.mig_supported) {
            self.rm_ctrl_cache.note_mig_disabled();
        }
        Ok(info)
    }
    #[inline(never)]
    fn read_static_info(&mut self) -> Result<fw::StaticInfo, i32> {
        if self.gmc() {
            // 615: decoded from the GSP_INIT answer at boot (GET_GSP_STATIC_INFO is gone)
            let s = unsafe { (*self.gsp).static_gmc };
            ga10x_gsp::note(
                self.pci,
                b"static info: FB length, heap base, limit, BAR1 root\0",
                s.fb_length,
                s.heap_base,
                s.heap_limit,
                s.bar1_pde,
            );
            ga10x_gsp::note(
                self.pci,
                b"static info: internal client, device, subdevice, engineCaps[0]\0",
                u64::from(s.client),
                u64::from(s.device),
                u64::from(s.subdevice),
                u64::from(s.engine_caps[0]),
            );
            return Ok(s);
        }
        let b = self.scratch(fw::static_info::BYTES)?;
        let _ = b;
        let (res, n) = self.rpc_scratch(function::GET_GSP_STATIC_INFO, fw::static_info::BYTES)?;
        if res != 0 || n < fw::static_info::BYTES {
            ga10x_gsp::error(
                self.pci,
                b"GET_GSP_STATIC_INFO (result, length)\0",
                u64::from(res),
                n as u64,
                0,
                0,
            );
            return Err(EIO);
        }
        let b = unsafe { core::slice::from_raw_parts(self.scratch, SCRATCH_BYTES) };
        let zero_fb_allowed =
            !self.gsp.is_null() && fw::is_zero_fb_family(unsafe { (*self.gsp).fw_family });
        let mut s =
            fw::parse_static_info_for_zero_fb(&b[..fw::static_info::BYTES], zero_fb_allowed)
                .map_err(|_| EIO)?;
        if !self.gsp.is_null() {
            use fw::static_info::{FRTS_OFFSET, NON_WPR_HEAP_OFFSET};
            let offsets = [NON_WPR_HEAP_OFFSET, FRTS_OFFSET].map(|at| fw::rd64(b, at).unwrap_or(0));
            // SAFETY: the GSP state lives as long as `self`, and no reference to it is held here.
            unsafe { (*self.gsp).wpr_offsets = offsets };
        }
        if !self.is_gb20x() {
            s.pma = Default::default();
        }
        ga10x_gsp::note(
            self.pci,
            b"static info: FB length, heap base, limit, BAR1 root\0",
            s.fb_length,
            s.heap_base,
            s.heap_limit,
            s.bar1_pde,
        );
        ga10x_gsp::note(
            self.pci,
            b"static info: internal client, device, subdevice, engineCaps[0]\0",
            u64::from(s.client),
            u64::from(s.device),
            u64::from(s.subdevice),
            u64::from(s.engine_caps[0]),
        );
        Ok(s)
    }

    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (0x20800a32): `engineContextBuffersInfo[8][0x1a]`
    /// of { size, alignment }; GR0's kept. Also queries `0x20800a2a` (`max_subctx` at `+0x164`) and
    /// `0x20800a48` (`bPerSubctxHeaderSupported`) as in `kgraphicsLoadStaticInfo_KERNEL`.
    ///
    /// Runs before `Ga10xMem::init` over GSP-RM's sysmem message queue using `info.client` /
    /// `info.subdevice` so the internal VRAM pool can be sized from exact GR0 buffer footprints.
    #[inline(never)]
    fn query_gr_buffer_info(&mut self, info: &fw::StaticInfo) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_gmc::rm_layout;
        // NV2080_CTRL_INTERNAL_STATIC_KGR_GET_INFO_PARAMS: 0xe80 bytes on 580, 4032 on 615 (infoList 58 -> 63)
        let info_len = if self.gmc() {
            rm_layout::kgr_get_info_bytes()
        } else {
            0xe80
        };
        let mut p = crate::ga10x_mem::params(info_len)?;
        let (c, s) = (info.client, info.subdevice);
        // Require copied-back output (`(0, true)`) before sizing the internal VRAM pool from
        // `0x2080_0a32`: a header-only status-0 reply (`(0, false)`) leaves the buffer zeroed
        // and would otherwise plan a pool with zero GR0 global footprint.
        match self.rm_control_with_copyback(c, s, 0x2080_0a32, &mut p.get()[..0x680])? {
            (0, true) => {
                let b = p.get();
                for i in 0..GR_ENGINE_IDS {
                    self.gr_size[i] = fw::rd32(b, 8 * i).unwrap_or(0);
                    self.gr_align[i] = fw::rd32(b, 8 * i + 4).unwrap_or(0);
                }
            }
            (st, copied_back) => {
                ga10x_gsp::error(
                    self.pci,
                    b"internal control failed (command, status, copied_back)\0",
                    u64::from(0x2080_0a32u32),
                    u64::from(st),
                    u64::from(copied_back),
                    0,
                );
                return Err(EREMOTEIO);
            }
        }
        // Optional capability queries: read only when GSP-RM copies back a reply payload
        // (`(0, true)`); on non-zero status or header-only `(0, false)`, keep the safe
        // defaults (`gr_max_subctx = 0`, `gr_per_subctx_header = false`).
        self.gr_max_subctx = 0;
        {
            let b = &mut p.get()[..info_len];
            fw::zero(b);
            if matches!(
                self.rm_control_with_copyback(c, s, 0x2080_0a2a, b)?,
                (0, true)
            ) {
                self.gr_max_subctx = fw::rd32(b, 0x164).unwrap_or(0);
            }
        }
        self.gr_per_subctx_header = false;
        {
            let b = &mut p.get()[..8];
            fw::zero(b);
            if matches!(
                self.rm_control_with_copyback(c, s, 0x2080_0a48, b)?,
                (0, true)
            ) {
                self.gr_per_subctx_header = fw::rd8(b, 0).unwrap_or(0) != 0;
            }
        }
        let ctx = self.ctx_sizes();
        ga10x_gsp::note(
            self.pci,
            b"GR0 context buffers: main, PM, patch, FECS event\0",
            ctx[0],
            ctx[1],
            ctx[2],
            u64::from(self.gr_size[0x17]),
        );
        Ok(())
    }

    /// Allocates the 6 VRAM-resident GR0 global buffers in descending `(alignment, size)` order so
    /// large-alignment buffers (such as GB205's 50 MiB Attribute CB) land at `int_floor + 0` with
    /// zero alignment waste, plus the sysmem FECS event buffer (`kgraphicsAllocGrGlobalCtxBuffers`).
    #[inline(never)]
    fn alloc_gr_global_buffers(&mut self) -> Result<(), i32> {
        let order = fw::gr_global_alloc_order(&self.gr_size, &self.gr_align);
        for (slot_idx, &(id, sz, align)) in order.iter().enumerate() {
            self.gr_global_size[id] = sz;
            if sz != 0 {
                if self.mem.zero_fb {
                    self.sys
                        .alloc_dma_buf_aligned(&mut self.gr_global_dma[slot_idx], sz, align)?;
                    self.gr_global_pa[id] = self.gr_global_dma[slot_idx].addr();
                } else {
                    self.gr_global_pa[id] = self.mem.alloc(sz, align).ok_or(ENOMEM)?;
                }
            }
        }
        let fecs = fw::align_up(u64::from(self.gr_size[0x17]), 0x1000);
        self.gr_global_size[9] = fecs;
        ga10x_gsp::note(
            self.pci,
            b"GR0 global buffers: bundle CB, pagepool, attribute CB, RTV CB\0",
            self.gr_global_size[3],
            self.gr_global_size[4],
            self.gr_global_size[5],
            self.gr_global_size[6],
        );
        if fecs != 0 {
            self.gr_global_pa[9] = self.sys.alloc(fecs)?;
        }
        Ok(())
    }

    /// `_nv042134rm` (580.178.04, once at state init of a GSP client) [A]: GSP-RM's own GET_CLASSLIST_V2 (0x800292,
    /// 804 B) on the internal client and device; whether it lists the PMU's class decides `_nv013518rm`'s re-add.
    /// A failed or short answer re-adds nothing (stock logs and returns the status); a timeout with the transport still
    /// running keeps GSP-RM's list (the late reply is dropped as stale).
    #[inline(never)]
    fn gsp_lists_pmu_class(&mut self) -> Result<Option<bool>, i32> {
        use nv_rs_core::gpu::class_list_gmc::{CLASSLIST_MAX, boot_class_list_probe};
        let (c, d) = (self.mem.info.client, self.mem.info.device);
        // (found, status, errno, published); a stopped transport is decided after the borrow of the reply ends
        let (found, st, e, published) =
            match self.rm_control_in_scratch(c, d, 0x0080_0292, 4 + 4 * CLASSLIST_MAX, |_| Ok(())) {
                Ok((0, None)) => (None, 0x40, 0, false), // NV_ERR_INVALID_STATE: no full copy-back
                Ok((st, b)) => (boot_class_list_probe(st, b, true).unwrap_or(None), st, 0, false),
                Err((e, published)) => (None, 0, e, published),
            };
        let decision = boot_class_list_probe(0, None, self.transport_running()).map(|_| found);
        // a timeout with the transport still running keeps GSP-RM's list: the request is recorded as stale
        // (`Ga10xGsp::wait`), so its late reply is dropped by sequence; only a stopped transport fails bring-up
        ga10x_gsp::note(
            self.pci,
            b"class list: GSP-RM lists the PMU class (0 no, 1 yes, 2 unknown: GSP-RM's list is used, 3 transport stopped: bring-up fails), status, errno, published\0",
            decision.map_or(3, |f| f.map_or(2, u64::from)),
            u64::from(st),
            e as u64,
            u64::from(published),
        );
        decision.map_err(|_| if e != 0 { e } else { ENODEV })
    }

    /// Decides once per bring-up whether NV0080 GET_CLASSLIST(_V2) uses the 580.178.04 CPU-RM list: only where its
    /// evidence holds ([O] AD106M GeForce with display; `!gmc()` is the 580 path, any profile sets it). Headless,
    /// non-GeForce (L4/L40/L40S: `_nv030928rm` GRID-displayless predicate) and other AD10x chips keep GSP-RM's
    /// answer, as does a board whose boot query of GSP-RM's own list failed (PMU class unknown).
    #[inline(never)]
    fn class_list_580_boot(&mut self, pci: &PciInfo) -> Result<(), i32> {
        self.class_list_580 = false;
        self.gsp_lists_pmu_class = false;
        self.mem.sec2_class = false;
        let id = self.boot_id();
        if self.gmc() || id.architecture != 0x190 || id.implementation != 6 || self.display_fused_off() {
            return Ok(());
        }
        let Some(product) =
            nv_rs_core::hardware::product(pci.device, pci.subsystem_vendor, pci.subsystem_device)
        else {
            ga10x_gsp::note(
                self.pci,
                b"class list: unknown product, GSP-RM's list is used (device, subvendor, subdevice)\0",
                u64::from(pci.device),
                u64::from(pci.subsystem_vendor),
                u64::from(pci.subsystem_device),
                0,
            );
            return Ok(());
        };
        const GEFORCE_PREFIX: &[u8] = b"NVIDIA GeForce";
        if product.name.len() < GEFORCE_PREFIX.len()
            || !nv_rs_core::le::idx::eq(
                &product.name.as_bytes()[..GEFORCE_PREFIX.len()],
                GEFORCE_PREFIX,
            )
        {
            return Ok(());
        }
        // SEC2 is an exposed engine where the static 580 class database has a SEC2 class (AD106, GeForce, not the
        // 615/GMC path: no evidence there). The query below decides only the PMU class, so its failure does not hide SEC2.
        self.mem.sec2_class =
            nv_rs_core::gpu::class_list_gmc::ad10x_580_has_sec2(id.implementation);
        // a stopped transport fails bring-up (boot_rm's error path tears GSP-RM down); other failures keep GSP-RM's list
        if let Some(found) = self.gsp_lists_pmu_class()? {
            self.gsp_lists_pmu_class = found;
            self.class_list_580 = true;
        }
        Ok(())
    }

    /// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (0x20801112): baseIndex, numEntries, bMore, then 32 entries of
    /// { engineData[16|17|18] (RM_ENGINE_TYPE 2, RUNLIST 3), pbdmaIds[2], pbdmaFaultIds[2], numPbdmas, engineName[16] }.
    #[inline(never)]
    fn device_info(&mut self) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_gmc::rm_layout;
        // NV2080_CTRL_FIFO_DEVICE_ENTRY: 100 bytes on 580, 104 on 615, 108 on 620.85/621.73.
        let (len, stride, entries_off, eng_off, rl_off) = if self.gmc() {
            (
                rm_layout::device_info_table_bytes(),
                rm_layout::device_info_entry_bytes(),
                rm_layout::device_info_entries(),
                rm_layout::engine_info_type_rm_engine_type() * 4,
                rm_layout::engine_info_type_runlist() * 4,
            )
        } else {
            (0xc + 32 * 100, 100, 0xc, 8, 12)
        };
        let mut p = crate::ga10x_mem::params(len)?;
        self.num_engines = 0;
        let mut count = 0usize;
        let mut base = 0u32;
        let diagnostic = unsafe { (*self.gsp).provenance_enabled() };
        for page_index in 0..4 {
            let b = p.get();
            fw::zero(b);
            fw::wr32(b, 0, base).map_err(|_| EINVAL)?;
            self.internal_control(0x2080_1112, &mut b[..len])?;
            let page = nv_rs_core::gpu::gsp_device_info::apply_runlist_page(
                b, nv_rs_core::gpu::gsp_device_info::PageLayout {
                    stride, entries_offset: entries_off, engine_offset: eng_off, runlist_offset: rl_off,
                }, &mut self.runlist, &mut self.runlist_valid, &mut self.engines, &mut count,
            );
            if !self.gmc() {
                const GR0: u32 = 1;
                const CHRAM_PRI_BASE: usize = 14 * 4;
                for entry in b[entries_off..len].chunks_exact(stride).take(page.consumed as usize) {
                    if fw::rd32(entry, eng_off) == Ok(GR0) {
                        self.gr0_chram = fw::rd32(entry, CHRAM_PRI_BASE).unwrap_or(0);
                    }
                }
            }
            if diagnostic {
                if page.reported != page.consumed || page.missing_header_fields != 0
                    || page.incomplete_entries != 0 || page.wide_ids != 0
                {
                    ga10x_gsp::note(self.pci,
                        b"runlist decode (base, reported, incomplete entries, wide ids)\0",
                        u64::from(base), u64::from(page.reported),
                        u64::from(page.incomplete_entries), u64::from(page.wide_ids));
                }
                if page.outside_model != 0 || page.overwritten != 0 || page.missing_header_fields != 0 {
                    ga10x_gsp::note(self.pci,
                        b"runlist projection (base, outside model, overwritten, missing header fields)\0",
                        u64::from(base), u64::from(page.outside_model),
                        u64::from(page.overwritten), u64::from(page.missing_header_fields));
                }
            }
            if diagnostic && page.more && (page.consumed == 0 || page_index == 3) {
                ga10x_gsp::note(self.pci,
                    b"runlist pagination (base, consumed, page, limit reached)\0",
                    u64::from(base), u64::from(page.consumed), page_index as u64,
                    u64::from(page_index == 3));
            }
            if !page.more {
                break;
            }
            base += page.consumed;
        }
        self.num_engines = count;
        ga10x_gsp::note(
            self.pci,
            b"runlists: GR0, CE2, NVDEC0, NVENC0\0",
            u64::from(self.runlist[1]),
            u64::from(self.runlist[0xb]),
            if self.runlist_valid[0x1d] {
                u64::from(self.runlist[0x1d])
            } else {
                u64::MAX
            },
            if self.runlist_valid[0x25] {
                u64::from(self.runlist[0x25])
            } else {
                u64::MAX
            },
        );
        Ok(())
    }
    /// Turing, GA100, Ada and GB20x: `NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB` (0x20802a06, `stubbedCeMask` u32) on GSP-RM's
    /// internal subdevice, as NVIDIA's kernel side does when it loads its copy engines (`kceStateLoad_GP100` ->
    /// `kceTopLevelPceLceMappingsUpdate_IMPL` -> `kceUpdateClassDB_KERNEL`, `kernel_ce.c:618`): the copy engines
    /// without a physical engine are not exposed. A refusal leaves every copy engine of `engineCaps` exposed.
    #[inline(never)]
    fn ce_class_db(&mut self) {
        let mut p = [0u8; 4];
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let r = self.rm_control(c, s, 0x2080_2a06, &mut p);
        if r == Ok(0) {
            self.mem.ce_stubbed = u32::from_le_bytes(p);
        }
        ga10x_gsp::note(
            self.pci,
            b"CE class DB (stubbed CE mask, status, error), engineCaps[0]\0",
            u64::from(self.mem.ce_stubbed),
            u64::from(r.unwrap_or(u32::MAX)),
            r.err().unwrap_or(0) as u64,
            u64::from(self.mem.info.engine_caps[0]),
        );
    }
    /// GA100: the PCE-LCE map NVIDIA's kernel side sends GSP-RM at load (`kceTopLevelPceLceMappingsUpdate_IMPL`,
    /// kernel_ce.c:708; [`fw::ga100_pce_lce_map`]), so GSP-RM exposes the copy engines stock exposes (LCE 0-4,
    /// 3 async) and not its boot map (7 async LCEs of one PCE each).
    /// The class DB sync after it gives the stubbed mask. A failure keeps the boot map.
    #[inline(never)]
    fn ce_pce_lce_update(&mut self) {
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let Ok(mut pb) = crate::ga10x_mem::params(fw::CE_HUB_PCE_V2_BYTES + fw::CE_PCE_LCE_V2_BYTES) else {
            return;
        };
        let mut n = [0u8; 4];
        let hubs = match self.rm_control_with_copyback(c, s, fw::HSHUB_GET_NUM_UNITS, &mut n) {
            Ok((0, true)) => u32::from_le_bytes(n),
            _ => 0,
        };
        // stock takes the root port speed (in a VM the hypervisor's word at config 0xe8, 0 = Gen4); the GPU's own
        // link speed (NV_XVE_LINK_CONTROL_STATUS 19:16 in the BAR0 config mirror, ga100 dev_nv_xve.h) is its
        // fallback, used here
        let gen4 = (self.mem.regs.rd(0x8_8088) >> 16) & 0xf >= 4;
        let b = pb.get();
        let (hub, upd) = b.split_at_mut(fw::CE_HUB_PCE_V2_BYTES);
        let r = match self.rm_control_with_copyback(c, s, fw::CE_GET_HUB_PCE_MASK_V2, hub) {
            Ok((0, true)) => match fw::ga100_pce_lce_map(hub, hubs, gen4, upd) {
                Ok(_) => self.rm_control(c, s, fw::CE_UPDATE_PCE_LCE_V2, upd),
                Err(_) => Err(EINVAL),
            },
            Ok((0, false)) => Err(EINVAL),
            Ok((status, _)) => Ok(status),
            Err(e) => Err(e),
        };
        let w = |o: &[u8], off: usize| u64::from(fw::rd32(o, off).unwrap_or(0));
        // the map as nibbles: PCE 0..15; then PCE 16, 17, each GRCE as SHARED << 4 | SHARED_LCE (8 bits each),
        // numHshubs at 48 and Gen4 at 63
        let grce = |v: u64| (v & 0xf) | (v >> 30 & 1) << 4;
        let mut lo = 0u64;
        for i in 0..16 {
            lo |= (w(upd, 4 * i) & 0xf) << (4 * i);
        }
        let hi = w(upd, 0x40) & 0xf
            | (w(upd, 0x44) & 0xf) << 4
            | grce(w(upd, 0x80)) << 8
            | grce(w(upd, 0x84)) << 16;
        ga10x_gsp::note(
            self.pci,
            b"CE PCE-LCE map sent (status|error, fbhub|hub0, PCE 0-15, PCE 16 17 GRCE)\0",
            u64::from(r.unwrap_or(u32::MAX)) | (r.err().unwrap_or(0) as u32 as u64) << 32,
            w(hub, 0x80) | w(hub, 0) << 32,
            lo,
            hi | u64::from(hubs & 0xff) << 48 | u64::from(gen4) << 63,
        );
    }
    /// Whether a channel of GR0's runlist keeps the engine busy (`NV_CHRAM_CHANNEL_ENG_BUSY`). Work that waits for a
    /// semaphore does not. Without the address of the channel RAM the answer is yes. `seen` collects the status bits of
    /// all channels.
    #[inline(never)]
    fn gr0_busy(&self, seen: &mut u32) -> bool {
        const CHANNELS: u32 = 2048;
        const ENG_BUSY: u32 = 1 << 11;
        if self.gr0_chram == 0 {
            return true;
        }
        let mut all = 0;
        for i in 0..CHANNELS {
            all |= self.mem.regs.rd(self.gr0_chram + 4 * i);
        }
        *seen |= all;
        all & ENG_BUSY != 0
    }

    /// Waits, for at most 100 ms, until GR0 has run nothing for [`GR0_QUIET_NS`]. It got quiet before the freeze already;
    /// work that came after that may need the CPU side of its program, which does not run now. A kernel that the pause interrupts for
    /// longer than its time slice does not go on after it, with stock 580.196.07 neither. The programs cannot submit
    /// anything meanwhile.
    #[inline(never)]
    fn wait_gr0_quiet(&self) -> bool {
        let start = ga10x_gsp::now_ns();
        let (mut quiet_from, mut seen, mut busy_scans, mut scans) = (start, 0u32, 0u64, 0u64);
        loop {
            let busy = self.gr0_busy(&mut seen);
            let now = ga10x_gsp::now_ns();
            scans += 1;
            if busy {
                quiet_from = now;
                busy_scans += 1;
            }
            let quiet = now - quiet_from >= GR0_QUIET_NS;
            if quiet || now - start >= 100_000_000 {
                ga10x_gsp::note(
                    self.pci,
                    b"sleep: GR0 wait (us, scans, busy scans, all channel status bits seen)\0",
                    (now - start) / 1000,
                    scans,
                    busy_scans,
                    u64::from(seen),
                );
                return quiet;
            }
            ga10x_gsp::sleep_us(1000);
        }
    }

    /// Stops or restarts the scheduling of every channel of a program, as stock does around a system sleep
    /// (`rm_stop_user_channels`, `rm_restart_user_channels`: `NV2080_CTRL_CMD_FIFO_DISABLE_USERMODE_CHANNELS`).
    /// Channels of the kernel side go on.
    #[inline(never)]
    pub(crate) fn pause_user_channels(&mut self, pause: bool) -> Result<(), i32> {
        let (client, subdevice) = (self.mem.info.client, self.mem.info.subdevice);
        let t0 = ga10x_gsp::now_ns();
        if pause {
            // SAFETY: only changes the mappings of the programs' files; the RM API lock is held.
            unsafe { nv_rs_rmapi_pause_user_mappings(self.gpu_id, true) };
            if !self.wait_gr0_quiet() {
                // the kernel that the pause would interrupt may never go on
                // SAFETY: as above
                unsafe { nv_rs_rmapi_pause_user_mappings(self.gpu_id, false) };
                return Err(ga10x_gsp::ETIMEDOUT);
            }
        }
        self.user_channels_off = true;
        let status = self.rm_control(client, subdevice, 0x2080_1117, &mut [u8::from(pause)]);
        // A doorbell is lost while the channels are off, so the mappings return only when they are on again. A pause that
        // failed may have stopped some.
        let running = if pause {
            status != Ok(0) && self.rm_control(client, subdevice, 0x2080_1117, &mut [0]) == Ok(0)
        } else {
            status == Ok(0)
        };
        if running {
            self.user_channels_off = false;
            // SAFETY: as above
            unsafe { nv_rs_rmapi_pause_user_mappings(self.gpu_id, false) };
        }
        ga10x_gsp::note(
            self.pci,
            b"sleep: user channels (pause, status or errno, us)\0",
            u64::from(pause),
            status.map_or_else(|e| e as u64, u64::from),
            (ga10x_gsp::now_ns() - t0) / 1000,
            0,
        );
        if status? == 0 { Ok(()) } else { Err(EIO) }
    }

    /// Allocates what GSP-RM saves itself into, and what [`Self::sleep_register`] needs.
    #[inline(never)]
    fn sleep_allocate_gsp(&mut self, ids: [u32; 3], gcoff: bool, heap_end: u64) -> Result<ga10x_gsp::HeapRequest, i32> {
        let [client, device, _] = ids;
        // NV0080_CTRL_CMD_FB_GET_COMPBIT_STORE_INFO, `Size` first; stock saves the store when RTD3 GCOFF is supported
        let mut store = [0u8; 80];
        if gcoff && self.rm_control_with_copyback(client, device, 0x0080_1306, &mut store)? != (0, true) {
            return Err(EIO);
        }
        let comptag_bytes = fw::rd64(&store, 0).unwrap_or(0);
        if comptag_bytes >= 1 << 30 {
            return Err(EINVAL);
        }
        // SAFETY: the GSP lives as long as `self`; no other reference to it is held across the call.
        let gsp = unsafe { &mut *self.gsp };
        gsp.sleep_prepare(heap_end, comptag_bytes)?;
        gsp.sleep_heap_request()
    }

    /// Tells GSP-RM where the save area is. `client` and `subdevice` are its internal ones, `object` a free handle for
    /// the time of the call.
    #[inline(never)]
    fn sleep_register(
        &mut self,
        [client, subdevice, object]: [u32; 3],
        request: &mut ga10x_gsp::HeapRequest,
    ) -> Result<(), i32> {
        use nv_rs_core::gpu::gsp_sleep;
        // SAFETY: the GSP lives as long as `self`; no other reference to it is held across these calls.
        let gsp = unsafe { &mut *self.gsp };
        let registered = gsp.sleep_register_heap(client, subdevice, object, request);
        if registered != Ok(0) {
            // the reply may be what was lost
            let _ = self.rm_free(client, subdevice, object);
            return Err(registered.err().unwrap_or(EIO));
        }
        let mut params = gsp_sleep::fbsr_init_params(client, object, false, gsp.sleep_meta());
        let init = self.rm_control(client, subdevice, gsp_sleep::CMD_FBSR_INIT, &mut params);
        // GSP-RM holds its own reference from here (`_fbsrInitGsp` frees the object too)
        let released = self.rm_free(client, subdevice, object);
        let code = |r: Result<u32, i32>| r.map_or_else(|e| e as u64, u64::from);
        ga10x_gsp::note(self.pci, b"sleep: FBSR_INIT, free (status or errno)\0", code(init), code(released), 0, 0);
        if released != Ok(0) {
            return Err(EBUSY); // the object is still there
        }
        if init? == 0 { Ok(()) } else { Err(EIO) }
    }

    /// [`Self::sleep_register`] once the GPU is up.
    pub(crate) fn sleep_register_now(&mut self, request: &mut ga10x_gsp::HeapRequest) -> Result<(), i32> {
        self.sleep_register([self.mem.info.client, self.mem.info.subdevice, 0xcaf0_0510], request)
    }

    /// [`Self::sleep_allocate_gsp`] before the freeze.
    pub(crate) fn sleep_reserve_gsp(&mut self) -> Result<ga10x_gsp::HeapRequest, i32> {
        let i = &self.mem.info;
        self.sleep_allocate_gsp([i.client, i.device, i.subdevice], i.gcx.gcoff_rtd3, i.heap_limit + 1)
    }

    /// The counterpart of [`Self::sleep_reserve_gsp`] after the sleep. Not after a failed restore, whose GSP-RM may
    /// still read the memory until the teardown.
    pub(crate) fn sleep_release_gsp(&mut self) {
        if !self.user_channels_off && !self.gsp.is_null() {
            // SAFETY: the GSP lives as long as `self`; no other reference to it is held here.
            unsafe { (*self.gsp).sleep_release() };
        }
    }

    /// Stops or restarts the scheduling of the channels that still run, those of the kernel side
    /// (`kfifoStateUnload_IMPL`, `kfifoStateLoad_IMPL`: `INTERNAL_FIFO_TOGGLE_ACTIVE_CHANNEL_SCHEDULING`).
    pub(crate) fn sleep_kernel_channels(&mut self, stop: bool) -> Result<(), i32> {
        let (client, subdevice) = (self.mem.info.client, self.mem.info.subdevice);
        let status = self.rm_control(client, subdevice, 0x2080_0ac3, &mut [u8::from(stop)]);
        ga10x_gsp::note(
            self.pci,
            b"sleep: kernel channels (stop, status or errno)\0",
            u64::from(stop),
            status.map_or_else(|e| e as u64, u64::from),
            0,
            0,
        );
        if status? == 0 { Ok(()) } else { Err(EIO) }
    }

    /// What the next save is for.
    pub(crate) fn sleep_kind(&mut self, hibernate: bool) {
        // SAFETY: the GSP lives as long as `self`; no other reference to it is held here.
        unsafe { (*self.gsp).sleep_kind(hibernate) };
    }

    /// GSP-RM saves itself and stops, or boots from there.
    pub(crate) fn sleep_gsp(&mut self, stop: bool) -> Result<(), i32> {
        // SAFETY: the GSP lives as long as `self`; no other reference to it is held here.
        let gsp = unsafe { &mut *self.gsp };
        if stop { gsp.sleep_unload() } else { gsp.sleep_resume() }
    }

    /// The GPU of a kept session was powered on again, or that was tried.
    pub(crate) fn sleep_powered_on(&mut self) {
        // SAFETY: the GSP lives as long as `self`; no other reference to it is held here.
        unsafe { (*self.gsp).sleep_adopt_dma_generation() };
    }

    /// The pages in the kernel side's area that a copy engine changes when its channel leaves the engine: the instance
    /// blocks and USERD of the kernel side's own channels, 0 for none.
    pub(crate) fn sleep_channel_pages(&self) -> [u64; 4] {
        let (inst, userd) = self.scrub.sleep_pages();
        let ch = &self.uvm_kchan.ch;
        [inst, userd, ch.inst, if ch.userd_sysmem { 0 } else { ch.userd & !0xfff }]
    }

    /// GSP-RM saves itself and boots from the save area, before the kernel side has any object in it.
    #[inline(never)]
    fn sleep_selftest(&mut self, info: &fw::StaticInfo) -> Result<(), i32> {
        const MEMORY: u32 = 0xcaf0_0510;
        // registered before the save and freed after it: GSP-RM knows it only if it restored its objects
        const KEPT: u32 = MEMORY + 1;
        let ids = [info.client, info.device, info.subdevice];
        let prepared = self.sleep_allocate_gsp(ids, info.gcx.gcoff_rtd3, info.heap_limit + 1).and_then(|mut request| {
            self.sleep_register([info.client, info.subdevice, MEMORY], &mut request)?;
            Ok(request)
        });
        let mut request = match prepared {
            Ok(request) => request,
            Err(e) => {
                ga10x_gsp::error(self.pci, b"sleep self-test: not prepared, skipped (errno)\0", e as u64, 0, 0, 0);
                return if e == EBUSY { Err(e) } else { Ok(()) };
            }
        };
        // SAFETY: `boot_rm` runs with a live GSP; no other reference to it is held across the call.
        if unsafe { &mut *self.gsp }.sleep_register_heap(info.client, info.subdevice, KEPT, &mut request) != Ok(0) {
            // the reply may be what was lost
            let _ = self.rm_free(info.client, info.subdevice, KEPT);
            return Ok(());
        }
        // SAFETY: as above
        let gsp = unsafe { &mut *self.gsp };
        gsp.sleep_unload()?;
        gsp.sleep_resume()?;
        let after = self.static_info()?;
        let same = (after.client, after.device, after.subdevice, after.heap_base, after.heap_limit)
            == (info.client, info.device, info.subdevice, info.heap_base, info.heap_limit);
        let freed = self.rm_free(info.client, info.subdevice, KEPT);
        ga10x_gsp::note(
            self.pci,
            b"sleep self-test: PASSED if 1, 0 (same static info, free of the object made before it)\0",
            u64::from(same),
            freed.map_or_else(|e| e as u64, u64::from),
            0,
            0,
        );
        if same && freed == Ok(0) { Ok(()) } else { Err(EIO) }
    }

    #[inline(never)]
    fn boot_rm(&mut self) -> Result<(), i32> {
        let info = self.static_info()?;
        // SAFETY: reads a module parameter.
        if unsafe { nv_rs_gsp_sleep_selftest() } {
            self.sleep_selftest(&info)?;
        }
        let mut pci = PciInfo::default();
        if unsafe { nv_rs_ga10x_pci_info(self.pci, &mut pci) } != 0 {
            return Err(ENODEV);
        }
        self.host_page_size = pci.page_size;
        // GSP boot succeeded and the existing owner has obtained these facts.
        unsafe { (*self.gsp).observe_startup(&pci, &info) };
        let ga100 = self.boot_id().profile().is_some_and(|p| {
            p.family == nv_rs_core::gpu::chip_arch::ArchFamily::Ampere && p.boot42_impl == 0
        });
        let has_pma = info.pma != Default::default();
        let r580_pma = has_pma && !self.gmc();
        let r580_access_map = if r580_pma {
            self.user_register_access_map(&info)?
        } else {
            0
        };
        self.query_gr_buffer_info(&info)?;
        let arch = self.boot_id().arch_family();
        let v3 = arch.map(|f| f.mmu_format()) == Some(nv_rs_core::gpu::chip_arch::MmuFormat::Ver3);
        let (gr_global_bytes, gr_global_max_align) =
            fw::gr_global_vram_footprint(&self.gr_size, &self.gr_align);
        let ctx = self.ctx_sizes();
        let gr_ctx_bytes = fw::align_up(ctx[0], 0x1000)
            + fw::align_up(ctx[1], 0x1000)
            + fw::align_up(ctx[2], 0x1000);
        let pool = crate::ga10x_mem::PoolFootprint {
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes,
            has_display: !self.display_fused_off(),
        };
        self.sys.open(self.pci, self.host_page_size)?;
        let zero_fb = !self.gsp.is_null()
            && fw::is_zero_fb_family(unsafe { (*self.gsp).fw_family })
            && info.fb_length == 0;
        if zero_fb {
            self.mem
                .init_zero_fb(self.pci, info, v3, pool.has_display, &mut self.sys)?;
        } else {
            self.mem
                .init(self.pci, info, pci.bar[1], pci.bar_len[1], v3, &pool)?;
            // The 580 GSP-RM path does not decode a region table (`pma` all zero); Turing's stock CPU-RM total memory
            // still follows from its heap range and `turing_total_from_usable`.
            self.mem.turing_580_total = self.mem.info.pma == Default::default()
                && arch == Some(nv_rs_core::gpu::chip_arch::ArchFamily::Turing);
            if self.mem.turing_580_total {
                self.mem.cap_client_to_stock_total();
            }
        }
        self.mem.flush_mode = fw::SysmembarFlush::for_boot(self.boot_id());
        if r580_pma {
            self.mem.access_map = r580_access_map;
            self.mem.pma_extra_context =
                nv_rs_core::gpu::fb_heap_gmc::GB20X_CLIENT_CONTEXT_RESERVE;
        } else if has_pma {
            self.mem.access_map = self.user_register_access_map(&info)?;
            self.mem.pma_extra_context =
                if arch == Some(nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2) {
                    nv_rs_core::gpu::fb_heap_gmc::GB20X_CLIENT_CONTEXT_RESERVE
                } else {
                    0
                };
        }
        // GA100 too: after the PCE-LCE update GSP-RM's stubbed mask decides its copy engines, as on stock
        self.mem.ce_class_db = ga100
            || matches!(
            arch,
            Some(
                nv_rs_core::gpu::chip_arch::ArchFamily::Turing
                    | nv_rs_core::gpu::chip_arch::ArchFamily::Ada
                    | nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2
            )
        );
        ga10x_gsp::note(
            self.pci,
            b"heap split: user video memory from, to, kernel-side from, to\0",
            self.mem.client_base,
            self.mem.client_last,
            self.mem.int_floor,
            self.mem.int_top,
        );
        if self.mem.pma_total() != 0 {
            ga10x_gsp::note(
                self.pci,
                b"heap split: stock CPU-RM heap size\0",
                self.mem.pma_total(),
                0,
                0,
                0,
            );
        }
        if zero_fb {
            ga10x_gsp::note(
                self.pci,
                b"ZERO_FB: BAR1 VRAM identity window disabled; using coherent sysmem pool\0",
                self.mem.int_floor,
                self.mem.int_top.saturating_sub(self.mem.int_floor),
                0,
                0,
            );
        } else {
            crate::ga10x_mem::bar1_identity(self)?;
        }
        self.alloc_gr_global_buffers()?;
        self.device_info()?;
        self.pci_device_id = pci.device;
        self.pci_subsys_vendor = pci.subsystem_vendor;
        self.pci_subsys_device = pci.subsystem_device;
        self.class_list_580_boot(&pci)?;
        // Allocate 64 KiB Display Instance Memory in VRAM (`instmemGetSize_v03_00`) and register
        // with GSP-RM via `NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM` (`0x2080_0a49`, 24 B).
        if !self.display_fused_off()
            && let Some(pa) = self.mem.alloc(0x1_0000, 0x1_0000)
        {
            let _ = self.mem.fill(pa, 0, 0x1_0000);
            if self.fb_flush().is_err() {
                self.mem.free(pa, 0x1_0000);
            } else {
                let mut p = [0u8; 24];
                let _ = fw::wr64(&mut p, 0x00, pa);
                let _ = fw::wr64(&mut p, 0x08, 0x1_0000);
                let _ = fw::wr32(&mut p, 0x10, if self.mem.zero_fb { 1 } else { 2 }); // ADDR_SYSMEM (1) / ADDR_FBMEM (2)
                let _ = fw::wr32(&mut p, 0x14, 1); // NV_MEMORY_UNCACHED
                let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
                let rc = self.rm_control_staged(c, s, 0x2080_0a49, &mut p);
                let note_rc = match rc {
                    Ok(0) => 0u64,
                    Ok(st) => u64::from(st),
                    Err((e, _)) => e as u64,
                };
                ga10x_gsp::note(
                    self.pci,
                    b"display instmem: pa, size, rc\0",
                    pa,
                    0x1_0000,
                    note_rc,
                    0,
                );
                self.settle_display_instmem(pa, rc);
            }
        }
        if self.gmc() {
            // the PMGR/CLK/PERF telemetry controls are not in the open 615 headers: their 615 layouts are not
            // verified, so they are not sent to GSP-RM 615
            ga10x_gsp::note(
                self.pci,
                b"gmc: telemetry (PMGR/CLK/PERF/thermal controls) off: their GMCAPI-release layouts are not verified\0",
                0,
                0,
                0,
                0,
            );
        } else {
            self.init_telemetry();
        }
        if ga100 {
            self.ce_pce_lce_update();
        }
        if self.mem.ce_class_db {
            self.ce_class_db();
            // Only copy-engine flags affect copy-engine admission.
            self.mem.ce_stubbed = nv_rs_core::gpu::gsp_split_turing::stubbed_without_runlist_flags(
                self.mem.ce_stubbed,
                &self.mem.info.engine_caps,
                &self.runlist_valid,
            );
            ga10x_gsp::note(
                self.pci,
                b"runlists COPY0, COPY1, COPY4; copy engines not exposed (mask)\0",
                u64::from(self.runlist[9]),
                u64::from(self.runlist[0xa]),
                u64::from(self.runlist[0xd]),
                u64::from(self.mem.ce_stubbed),
            );
        }
        // events are an optimization (libcuda falls back to its own timeouts): a failure only turns them off
        if let Err(e) = crate::ga10x_events::setup(self) {
            ga10x_gsp::error(self.pci, b"events off (error)\0", e as u64, 0, 0, 0);
        }
        // optional (`uvm_kchan=1`): a failure only leaves the GPU without the UVM kernel channel
        crate::uvm_kchan::bring_up(self);
        // the best-effort steps above swallow RPC errors; a transport any of them stopped must not be published
        nv_rs_core::gpu::class_list_gmc::boot_transport_check(self.transport_running()).map_err(|_| {
            ga10x_gsp::error(
                self.pci,
                b"GSP-RM transport stopped during bring-up: GPU not published\0",
                0,
                0,
                0,
                0,
            );
            ENODEV
        })
    }

    /// Best-effort discovery of PMGR channel mask, TGP policy index, and thermal slowdown/shutdown
    /// limits on GSP-RM's internal subdevice so hwmon has accurate hardware limits right at boot.
    #[inline(never)]
    fn init_telemetry(&mut self) {
        use nv_rs_core::rmapi::nvml_ctrl;
        let Ok(mut p) = crate::ga10x_mem::params(16916) else {
            return;
        };
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);

        // Probe 0x2080_a61f (NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET, 8 bytes)
        // using semantic policy indices (0x08 = TGP limit on Ampere+, 0x01/0x00/0x03 = TGP/RTP fallback).
        for idx in [0x08u8, 0x01u8, 0x00u8, 0x03u8] {
            let b = &mut p.get()[..8];
            fw::zero(b);
            b[0] = idx;
            match self.rm_control(c, s, 0x2080_a61f, b) {
                Ok(0) if nvml_ctrl::parse_pmgr_pwr_limit_mw(b).is_some() => {
                    self.pwr_tgp_policy_idx = idx;
                    self.pwr_tgp_valid = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // 0x2080_a612 NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO (11680 bytes): channelMask at +0x008.
        {
            let b = &mut p.get()[..11680];
            fw::zero(b);
            match self.rm_control(c, s, 0x2080_a612, b) {
                Ok(0) => self.pwr_channel_mask = fw::rd32(b, 0x008).unwrap_or(0),
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // 0x2080_8546 thermal slowdown (0x0d) and shutdown (0x16) limits (24 bytes).
        for ev in [0x0du8, 0x16u8] {
            let b = &mut p.get()[..24];
            fw::zero(b);
            b[0] = ev;
            match self.rm_control(c, s, 0x2080_8546, b) {
                Ok(0) => {
                    if let Some((id, temp_c)) = nvml_ctrl::parse_thermal_event_temp_c(b) {
                        if id == 0x0d {
                            self.hwmon_temp_max_c = temp_c;
                        } else if id == 0x16 {
                            self.hwmon_temp_crit_c = temp_c;
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => return,
            }
        }
        // Prime GSP-RM's PMGR power monitor once at boot so the first NVML query
        // does not see GSP-RM's pre-accumulation startup sample (~590 W on AD106M).
        if self.pwr_channel_mask != 0 {
            let b = &mut p.get()[..16916];
            fw::zero(b);
            let _ = fw::wr32(b, 0x004, self.pwr_channel_mask);
            let _ = self.rm_control(c, s, 0x2080_a613, b);
        }
    }

    /// Queries live temperature, power draw, power cap, clocks, and utilization from GSP-RM's
    /// internal subdevice and publishes them to `GpuFacts` and `/sys/class/hwmon`.
    /// Stops the batch immediately on a GSP transport error while still publishing collected
    /// readings; explicit RM control-status errors continue to remaining sensors.
    /// Caller must hold the RM API node's lock.
    #[inline(never)]
    fn poll_telemetry_locked(&mut self, include_thermal_limits: bool) {
        if self.gmc() {
            return; // see boot_rm: no unverified 615 layouts
        }
        use nv_rs_core::rmapi::nvml_ctrl;
        let Ok(mut p) = crate::ga10x_mem::params(16916) else {
            return;
        };
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);

        let mut temp_c = None;
        let mut gpc_khz = None;
        let mut mclk_khz = None;
        let mut gpu_util = None;
        let mut mem_util = None;
        let mut power_mw = None;
        let mut power_cap_mw = 0u32;
        let mut transport_ok = true;

        // 0x2080_0513 NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2 (1432 bytes): opcode 0x1500 arg 0.
        if transport_ok {
            let b = &mut p.get()[..1432];
            fw::zero(b);
            let _ = fw::wr32(b, 0, 1);
            let _ = fw::wr32(b, 8, 0x2c);
            let _ = fw::wr32(b, 20, 1);
            let _ = fw::wr32(b, 24 + 8, 0x1500);
            match self.rm_control(c, s, 0x2080_0513, b) {
                Ok(0) => temp_c = nvml_ctrl::parse_thermal_system_execute_v2_temp_c(b),
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_9004 NV2080_CTRL_CMD_CLK_GET_INFO_V2 (1544 bytes): GPCCLK (0x1) + MCLK (0x10).
        if transport_ok {
            let b = &mut p.get()[..1544];
            fw::zero(b);
            let _ = fw::wr32(b, 4, 2);
            let _ = fw::wr32(b, 8 + 4, 0x0000_0001);
            let _ = fw::wr32(b, 8 + 48 + 4, 0x0000_0010);
            match self.rm_control(c, s, 0x2080_9004, b) {
                Ok(0) => {
                    let (gpc, mclk) = nvml_ctrl::parse_clk_info_v2_khz(b);
                    gpc_khz = gpc;
                    mclk_khz = mclk;
                }
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a097 NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2 (1168 bytes): GR (0x1) + FB (0x10).
        if transport_ok {
            let b = &mut p.get()[..1168];
            fw::zero(b);
            let _ = fw::wr32(b, 0, 2);
            let _ = fw::wr32(b, 4, 0x1);
            let _ = fw::wr32(b, 20, 0x10);
            match self.rm_control(c, s, 0x2080_a097, b) {
                Ok(0) => {
                    let (gu, mu) = nvml_ctrl::parse_perf_util_v2_pct(b);
                    gpu_util = gu;
                    mem_util = mu;
                }
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a613 NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS (16916 bytes): totalGpuPowermW.
        if transport_ok {
            let b = &mut p.get()[..16916];
            fw::zero(b);
            let _ = fw::wr32(b, 0x004, self.pwr_channel_mask);
            match self.rm_control(c, s, 0x2080_a613, b) {
                Ok(0) => power_mw = nvml_ctrl::parse_pmgr_pwr_monitor_mw(b),
                Ok(_) => {}
                Err(_) => transport_ok = false,
            }
        }

        // 0x2080_a61f NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET (8 bytes).
        if transport_ok && self.pwr_tgp_valid {
            let b = &mut p.get()[..8];
            fw::zero(b);
            b[0] = self.pwr_tgp_policy_idx;
            match self.rm_control(c, s, 0x2080_a61f, b) {
                Ok(0) => power_cap_mw = nvml_ctrl::parse_pmgr_pwr_limit_mw(b).unwrap_or(0),
                Ok(_) | Err(_) => {}
            }
        }

        let (temp_max_c, temp_crit_c) = if include_thermal_limits {
            (self.hwmon_temp_max_c, self.hwmon_temp_crit_c)
        } else {
            (0, 0)
        };

        unsafe {
            crate::rmapi_node::ga10x_publish_telemetry(
                self.gpu_id,
                temp_c,
                power_mw,
                gpc_khz,
                mclk_khz,
                gpu_util,
                mem_util,
                power_cap_mw,
                temp_max_c,
                temp_crit_c,
            );
        }
    }

    #[inline(never)]
    fn query_aux_power_state_locked(&mut self) -> Option<u32> {
        if self.gmc() {
            return None;
        }
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let mut p = [0u8; 4];
        match self.rm_control_with_copyback(c, s, fw::CMD_INTERNAL_PERF_GET_AUX_POWER_STATE, &mut p)
        {
            Ok((0, true)) => Some(u32::from_le_bytes(p)),
            Ok((0, false)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE empty reply\0",
                    0,
                    0,
                    0,
                    0,
                );
                None
            }
            Ok((st, _)) => {
                ga10x_gsp::note(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE status\0",
                    u64::from(st),
                    0,
                    0,
                    0,
                );
                None
            }
            Err(e) => {
                ga10x_gsp::error(
                    self.pci,
                    b"perf: INTERNAL_PERF_GET_AUX_POWER_STATE rpc error\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
                None
            }
        }
    }

    #[inline(never)]
    fn apply_power_control_locked(
        &mut self,
        cmd: u32,
        val: u32,
        label: &'static [u8],
    ) -> Result<(u32, Option<u32>), i32> {
        // The PERF power-state and aux-power-state controls have unverified 615 layouts under
        // GMCAPI-release GSP-RM; refuse before dispatching any RPC.
        if self.gmc() {
            ga10x_gsp::note(
                self.pci,
                b"gmc: PERF power control off: GMCAPI-release 615 layouts not verified (cmd, val)\0",
                u64::from(cmd),
                u64::from(val),
                0,
                0,
            );
            return Err(EOPNOTSUPP);
        }
        let (c, s) = (self.mem.info.client, self.mem.info.subdevice);
        let mut p = val.to_le_bytes();
        let st = self.rm_control(c, s, cmd, &mut p)?;
        ga10x_gsp::note(self.pci, label, u64::from(val), u64::from(st), 0, 0);
        let aux = if st == 0 {
            self.query_aux_power_state_locked()
        } else {
            None
        };
        Ok((st, aux))
    }

    #[inline(never)]
    fn set_power_source_locked(&mut self, on_battery: bool) -> Result<(u32, Option<u32>), i32> {
        let state = if on_battery {
            fw::PERF_POWER_SOURCE_BATTERY
        } else {
            fw::PERF_POWER_SOURCE_AC
        };
        self.apply_power_control_locked(
            fw::CMD_PERF_SET_POWERSTATE,
            state,
            b"perf: SET_POWERSTATE (battery, status)\0",
        )
    }

    #[inline(never)]
    fn set_aux_power_state_locked(&mut self, aux_state: u32) -> Result<(u32, Option<u32>), i32> {
        self.apply_power_control_locked(
            fw::CMD_PERF_SET_AUX_POWER_STATE,
            aux_state,
            b"perf: SET_AUX_POWER_STATE (state, status)\0",
        )
    }

    #[inline(never)]
    fn probe_laptop_tgp_envelope_locked(&mut self) -> Result<bool, ()> {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        use nv_rs_core::gpu::nvpcf;

        if self.laptop_tgp_env_state == ht::PROBE_READY {
            return Ok(true);
        }
        if self.laptop_tgp_env_state == ht::PROBE_UNSUPPORTED {
            return Ok(false);
        }
        if self.gmc() {
            self.laptop_tgp_env_state = ht::PROBE_UNSUPPORTED;
            return Ok(false);
        }
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        let (envs, count) = match self.scratch_control_status_raw(
            client,
            subdev,
            nvpcf::CMD_PMGR_PWR_POLICY_GET_INFO,
            0,
            nvpcf::LEN_PMGR_PWR_POLICY_GET_INFO,
            |_| {},
        ) {
            Ok(rsp) => nvpcf::parse_tgp_policy_envelopes(rsp),
            Err((SubdevCtrlErr::RmPermanent, st)) => {
                if st != 0 {
                    self.laptop_tgp_last_status = st;
                }
                self.laptop_tgp_env_state = ht::PROBE_UNSUPPORTED;
                return Ok(false);
            }
            Err((SubdevCtrlErr::RmTransient | SubdevCtrlErr::Transport, st)) => {
                if st != 0 {
                    self.laptop_tgp_last_status = st;
                }
                return Err(());
            }
        };
        match nvpcf::select_tgp_policy_envelope(&envs[..count], |arb_idx| {
            let mut get_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
            let _ = nvpcf::encode_arb_input_get_req(&mut get_buf, arb_idx);
            match self.rm_control_with_copyback_staged(
                client,
                subdev,
                nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_GET,
                &mut get_buf,
            ) {
                Ok((0, true)) => {
                    if nvpcf::decode_arb_input_mw(&get_buf).is_some() {
                        Ok(())
                    } else {
                        Err((0, true))
                    }
                }
                Ok((0, false)) => Err((0, false)),
                Ok((st, _)) => Err((st, ht::is_permanent_unsupported_rm_status(st))),
                Err((e, _)) => Err((e as u32, false)),
            }
        }) {
            nvpcf::TgpProbeOutcome::Ready(env) => {
                self.laptop_tgp_env = env;
                self.laptop_tgp_eff_policy_idx = env.arb_policy_idx.saturating_add(1);
                self.laptop_tgp_env_state = ht::PROBE_READY;
                Ok(true)
            }
            nvpcf::TgpProbeOutcome::Unsupported { last_status } => {
                if last_status != 0 {
                    self.laptop_tgp_last_status = last_status;
                }
                self.laptop_tgp_env_state = ht::PROBE_UNSUPPORTED;
                Ok(false)
            }
            nvpcf::TgpProbeOutcome::TransientError { last_status } => {
                if last_status != 0 {
                    self.laptop_tgp_last_status = last_status;
                }
                Err(())
            }
        }
    }

    /// Sends a 12-byte PMGR arbiter control (`0x2080_a61d` or `0x2080_e61e`) strictly to the
    /// verified VBIOS-backed TGP policy index paired with `self.laptop_tgp_env` (or carried over
    /// from an unconfirmed teardown baseline).
    #[inline(never)]
    fn send_laptop_tgp_arb_cmd(
        &mut self,
        cmd: u32,
        buf: &mut [u8; 12],
    ) -> Result<(u32, bool), (i32, bool)> {
        let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
        let eff_policy = self
            .effective_laptop_tgp_policy_idx()
            .unwrap_or(self.laptop_tgp_env.arb_policy_idx);
        buf[0] = eff_policy;
        self.rm_control_with_copyback_staged(client, subdev, cmd, buf)
    }

    /// Returns the concrete PMGR arbiter policy index used by this GPU's laptop TGP override, if known.
    fn effective_laptop_tgp_policy_idx(&self) -> Option<u8> {
        if self.laptop_tgp_eff_policy_idx > 0 {
            Some(self.laptop_tgp_eff_policy_idx - 1)
        } else if self.laptop_tgp_env_state == nv_rs_core::gpu::hwmon_telemetry::PROBE_READY {
            Some(self.laptop_tgp_env.arb_policy_idx)
        } else {
            None
        }
    }

    #[inline]
    fn pci_dsn(&self) -> u64 {
        if self.pci.is_null() {
            0
        } else {
            // SAFETY: `self.pci` is a live `struct nv_rs_pci *` for the lifetime of `Ga10xGpu`.
            unsafe { nv_rs_pci_dsn(self.pci) }
        }
    }

    /// Returns a permanent hardware key for this GPU (128-bit silicon UUID from GSP-RM static
    /// info, falling back to PCIe DSN). Returns `None` if neither permanent identity exists.
    fn tgp_device_key(&self) -> Option<PendingTgpKey> {
        if let Some(uuid) = self.mem.info.uuid {
            if !nv_rs_core::le::idx::eq(&uuid, &[0u8; 16]) {
                return Some(PendingTgpKey::Uuid(uuid));
            }
        }
        let dsn = self.pci_dsn();
        if dsn != 0 {
            Some(PendingTgpKey::Dsn(dsn))
        } else {
            None
        }
    }

    /// Captures the current sysfs laptop TGP override generation before issuing an external
    /// `0x2080_e61e` RPC so concurrent sysfs writes during the RPC are not swallowed.
    #[inline]
    pub(crate) fn laptop_tgp_override_gen(&self) -> u32 {
        read_laptop_tgp_override_gen()
    }

    /// Adopts any unconfirmed teardown TGP baseline (including any unresolved external write
    /// that must be reconciled before restoring) carried over from a previous instance of this
    /// physical GPU without releasing its `THIS_MODULE` pin until restoration is confirmed.
    /// Called before publishing the slot `ACTIVE` so no worker can race ahead of it.
    fn adopt_pending_tgp_restore_locked(&mut self) {
        self.laptop_tgp_adopted = true;
        if let Some(key) = self.tgp_device_key() {
            if let Some(entry) = peek_pending_tgp_restore(key) {
                self.laptop_tgp_guard = entry.guard_snapshot;
                self.laptop_tgp_guard
                    .restore_carried_baseline(entry.restore_mw);
                if entry.eff_policy_plus_1 > 0 {
                    self.laptop_tgp_eff_policy_idx = entry.eff_policy_plus_1;
                }
                if entry.last_status != 0 {
                    self.laptop_tgp_restore_status = entry.last_status;
                }
                self.laptop_tgp_ext_ambiguous = entry.ext_ambiguous;
                self.laptop_tgp_ext_ambiguous_policy = entry.ext_policy;
                self.laptop_tgp_ext_ambiguous_gen = entry.ext_gen;
                self.laptop_tgp_ext_ambiguous_mw = entry.ext_mw;
            }
        }
    }

    fn sync_pending_tgp_record_locked(&self, teardown_pending: bool) {
        if let Some(key) = self.tgp_device_key() {
            sync_pending_tgp_state(
                key,
                self.laptop_tgp_guard,
                self.laptop_tgp_ext_ambiguous,
                self.laptop_tgp_ext_ambiguous_policy,
                self.laptop_tgp_ext_ambiguous_gen,
                self.laptop_tgp_ext_ambiguous_mw,
                self.pci_dsn(),
                self.laptop_tgp_restore_status,
                teardown_pending,
            );
        }
    }

    /// Queries live PMGR arbiter input (`0x2080_a61d`) to determine whether a previously
    /// ambiguous published external `0x2080_e61e` write provably took effect in firmware.
    /// Returns `Ok(true)` ONLY when the readback matches the external request AND is distinct
    /// from every value this driver could have programmed (`applied_mw`, `restore_target_mw`, and
    /// all unconfirmed driver candidates), in which case our override/pin is retired without
    /// overwriting firmware. Returns `Ok(false)` when the writers cannot be distinguished or our
    /// override is still intact (retaining the rollback baseline), or `Err(())` on transient GET
    /// failure.
    #[inline(never)]
    fn reconcile_external_power_limit_locked(&mut self) -> Result<bool, ()> {
        use nv_rs_core::gpu::nvpcf;

        if !self.laptop_tgp_ext_ambiguous {
            return Ok(false);
        }
        if !self.laptop_tgp_guard.is_active() {
            self.laptop_tgp_ext_ambiguous = false;
            return Ok(false);
        }
        let eff_policy = self
            .effective_laptop_tgp_policy_idx()
            .unwrap_or(self.laptop_tgp_ext_ambiguous_policy);
        let mut get_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
        let _ = nvpcf::encode_arb_input_get_req(&mut get_buf, eff_policy);
        match self.send_laptop_tgp_arb_cmd(
            nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_GET,
            &mut get_buf,
        ) {
            Ok((0, true)) => {
                let Some(cur_mw) = nvpcf::decode_arb_input_mw(&get_buf) else {
                    return Err(());
                };
                self.laptop_tgp_ext_ambiguous = false;
                if self.laptop_tgp_guard.readback_proves_external_takeover(
                    cur_mw,
                    self.laptop_tgp_ext_ambiguous_mw,
                    self.laptop_tgp_env.limit_rated_mw,
                ) {
                    self.laptop_tgp_guard.on_restore_ok();
                    self.laptop_tgp_readback_diverged = false;
                    self.laptop_tgp_restore_status = 0;
                    if let Some(key) = self.tgp_device_key() {
                        release_pending_tgp_restore(key);
                    }
                    self.laptop_tgp_yielded_valid = true;
                    self.laptop_tgp_yielded_gen = self.laptop_tgp_ext_ambiguous_gen;
                    self.laptop_tgp_yielded_policy = self.laptop_tgp_ext_ambiguous_policy;
                    Ok(true)
                } else {
                    // Display-only divergence tracking: keep `laptop_tgp_guard` untouched so
                    // enforcement does not issue an unsolicited SET on later shared-worker ticks
                    // while procfs stops claiming the stale applied limit is still live.
                    self.laptop_tgp_readback_diverged =
                        cur_mw != self.laptop_tgp_guard.applied_mw();
                    self.sync_pending_tgp_record_locked(false);
                    Ok(false)
                }
            }
            _ => Err(()),
        }
    }

    fn bump_laptop_tgp_apply_retry(&mut self, fresh: bool) -> LaptopTgpSyncOutcome {
        self.laptop_tgp_apply_retries = self.laptop_tgp_apply_retries.saturating_add(1);
        if self.laptop_tgp_apply_retries >= LAPTOP_TGP_APPLY_RETRY_MAX {
            if self.laptop_tgp_apply_retries == LAPTOP_TGP_APPLY_RETRY_MAX {
                // Log each time the retry count runs out, so an abandoned override shows in dmesg.
                // A successful apply or restore resets the count and can lead to another note.
                ga10x_gsp::note(
                    self.pci,
                    b"laptop TGP override not confirmed, retry budget exhausted (attempts, last_status, policy_idx)\0",
                    u64::from(self.laptop_tgp_apply_retries),
                    u64::from(self.laptop_tgp_last_status),
                    self.effective_laptop_tgp_policy_idx()
                        .map_or(u64::from(u8::MAX), u64::from),
                    0,
                );
            }
            LaptopTgpSyncOutcome::Settled
        } else if fresh {
            LaptopTgpSyncOutcome::RetryApplyFresh
        } else {
            LaptopTgpSyncOutcome::RetryApply
        }
    }

    #[inline(never)]
    fn publish_laptop_tgp_procfs_locked(
        &self,
        outcome: LaptopTgpSyncOutcome,
        gen_id: u32,
        allow_override: bool,
        raw_target_mw: u32,
        ac_online: bool,
    ) {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        use nv_rs_core::gpu::nvpcf;

        let eff_policy = self
            .effective_laptop_tgp_policy_idx()
            .unwrap_or(self.laptop_tgp_env.arb_policy_idx);
        let yielded_to_external = self.laptop_tgp_yielded_valid
            && self.laptop_tgp_yielded_gen == gen_id
            && self.laptop_tgp_yielded_policy == eff_policy;
        let unsupported =
            self.laptop_tgp_env_state == ht::PROBE_UNSUPPORTED || self.laptop_tgp_apply_blocked;
        let pending_retry = !matches!(outcome, LaptopTgpSyncOutcome::Settled);
        let retries_exhausted = self.laptop_tgp_apply_retries >= LAPTOP_TGP_APPLY_RETRY_MAX;
        let restore_pending = matches!(outcome, LaptopTgpSyncOutcome::RetryRestore)
            || (self.laptop_tgp_guard.is_active()
                && (!allow_override
                    || !ac_online
                    || raw_target_mw == 0
                    || self.laptop_tgp_guard.has_carried_restore()));
        let (state, applied_mw, last_status) =
            nvpcf::classify_laptop_tgp_status(nvpcf::LaptopTgpStatusInput {
                allow_override,
                is_mobile: self.mem.info.is_mobile,
                ac_online,
                raw_target_mw,
                applied_mw: self.laptop_tgp_guard.applied_mw(),
                uncertain: self.laptop_tgp_guard.is_uncertain()
                    || self.laptop_tgp_readback_diverged,
                restore_pending,
                ext_reconcile_pending: self.laptop_tgp_ext_ambiguous,
                yielded_to_external,
                unsupported,
                retries_exhausted,
                pending_retry,
                last_status: if restore_pending {
                    self.laptop_tgp_restore_status
                } else {
                    self.laptop_tgp_last_status
                },
            });
        crate::rmapi_node::publish_laptop_tgp_status(
            self.gpu_id,
            state,
            applied_mw,
            last_status,
            gen_id,
            raw_target_mw,
            self.laptop_tgp_acked_failclosed_epoch,
            self.laptop_tgp_guard.is_active(),
        );
    }

    fn publish_laptop_tgp_for_gen_locked(&self, outcome: LaptopTgpSyncOutcome, gen_id: u32) {
        let (_, allow_override, raw_target_mw, failclosed_epoch, _) = read_laptop_tgp_snapshot();
        let ac_online = if self.laptop_tgp_acked_failclosed_epoch != failclosed_epoch {
            false
        } else {
            acpi_is_ac_online()
        };
        self.publish_laptop_tgp_procfs_locked(
            outcome,
            gen_id,
            allow_override,
            raw_target_mw,
            ac_online,
        );
    }

    /// Enforces the opt-in AC-only VBIOS-clamped laptop TGP override (or restores the original
    /// saved arbiter limit on DC unplug, clear to `0`, opt-in off, or pending fail-closed `_PSR`
    /// rollback). Distinguishes per-GPU bounded apply retries from unbounded rollback retries so
    /// an active override is never abandoned on battery or clear-to-zero, while a GPU whose apply
    /// fails stops issuing RPCs after its per-GPU cap even when another GPU is retrying restore.
    #[inline(never)]
    pub(crate) fn sync_laptop_tgp_override_locked(
        &mut self,
        ac_online_override: Option<bool>,
    ) -> LaptopTgpSyncOutcome {
        let (gen_id, allow_override, raw_target_mw, failclosed_epoch, _) =
            read_laptop_tgp_snapshot();
        let init_ac = if self.laptop_tgp_acked_failclosed_epoch != failclosed_epoch {
            false
        } else {
            ac_online_override.unwrap_or_else(acpi_is_ac_online)
        };
        let mut eval_snap = (gen_id, allow_override, raw_target_mw, init_ac);
        let outcome = self.sync_laptop_tgp_override_inner(ac_online_override, &mut eval_snap);
        self.publish_laptop_tgp_procfs_locked(
            outcome,
            eval_snap.0,
            eval_snap.1,
            eval_snap.2,
            eval_snap.3,
        );
        outcome
    }

    #[inline(never)]
    fn sync_laptop_tgp_override_inner(
        &mut self,
        ac_online_override: Option<bool>,
        eval_snap: &mut (u32, bool, u32, bool),
    ) -> LaptopTgpSyncOutcome {
        use nv_rs_core::gpu::hwmon_telemetry as ht;
        use nv_rs_core::gpu::nvpcf::{self, LaptopTgpAction};

        if !self.mem.info.is_mobile {
            return LaptopTgpSyncOutcome::Settled;
        }
        if self.laptop_tgp_ext_ambiguous && self.reconcile_external_power_limit_locked().is_err() {
            return LaptopTgpSyncOutcome::RetryRestore;
        }
        let mut restored_this_call = false;
        // Up to two passes: if a carried teardown baseline or per-GPU fail-closed `_PSR` epoch
        // settles cleanly on pass 0 while live `_PSR` reports AC with a nonzero target, pass 1
        // immediately applies the configured target without blocking healthy peers.
        for _ in 0..2 {
            let (gen_id, allow_override, raw_target_mw, failclosed_epoch, budget_gen) =
                read_laptop_tgp_snapshot();
            if self.laptop_tgp_apply_retry_gen != budget_gen {
                self.laptop_tgp_apply_retry_gen = budget_gen;
                self.laptop_tgp_apply_retries = 0;
                self.laptop_tgp_last_status = 0;
            }
            let epoch_unacked = self.laptop_tgp_acked_failclosed_epoch != failclosed_epoch;
            let ac_online = if epoch_unacked {
                false
            } else {
                ac_online_override.unwrap_or_else(acpi_is_ac_online)
            };
            *eval_snap = (gen_id, allow_override, raw_target_mw, ac_online);
            if self.laptop_tgp_yielded_valid && self.laptop_tgp_yielded_gen != gen_id {
                self.laptop_tgp_yielded_valid = false;
            }
            if !allow_override && !self.laptop_tgp_guard.is_active() {
                self.laptop_tgp_acked_failclosed_epoch = failclosed_epoch;
                return LaptopTgpSyncOutcome::Settled;
            }
            if ac_online_override.is_none()
                && !epoch_unacked
                && self.laptop_tgp_initialized
                && gen_id == self.laptop_tgp_gen_synced
                && !self.laptop_tgp_guard.is_active()
                && raw_target_mw == 0
            {
                return LaptopTgpSyncOutcome::Settled;
            }
            let (client, subdev) = (self.mem.info.client, self.mem.info.subdevice);
            if client == 0 || subdev == 0 {
                return LaptopTgpSyncOutcome::Settled;
            }
            let restore_needed = self.laptop_tgp_guard.is_active()
                && (self.laptop_tgp_guard.has_carried_restore()
                    || !allow_override
                    || !ac_online
                    || raw_target_mw == 0);
            let apply_wanted = allow_override
                && ac_online
                && raw_target_mw > 0
                && !self.laptop_tgp_guard.has_carried_restore();
            // Skip probing when restoring with a known policy index, or when neither apply nor
            // restore is needed (e.g., idle on battery, zero target, or fail-closed epoch ack pass).
            let need_probe = if restore_needed {
                self.effective_laptop_tgp_policy_idx().is_none()
            } else {
                apply_wanted
            };
            let mut force_restore_no_env = false;
            if need_probe {
                if !restore_needed && self.laptop_tgp_apply_retries >= LAPTOP_TGP_APPLY_RETRY_MAX {
                    return LaptopTgpSyncOutcome::Settled;
                }
                match self.probe_laptop_tgp_envelope_locked() {
                    Ok(true) => {}
                    Ok(false) => {
                        if !self.laptop_tgp_guard.is_active() {
                            self.laptop_tgp_acked_failclosed_epoch = failclosed_epoch;
                            self.laptop_tgp_initialized = true;
                            self.laptop_tgp_gen_synced = gen_id;
                            return LaptopTgpSyncOutcome::Settled;
                        }
                        if self.effective_laptop_tgp_policy_idx().is_none() {
                            return LaptopTgpSyncOutcome::RetryRestore;
                        }
                        // No valid VBIOS envelope for apply: block applies and force rollback.
                        self.laptop_tgp_apply_blocked = true;
                        force_restore_no_env = true;
                    }
                    Err(()) => {
                        return if restore_needed {
                            LaptopTgpSyncOutcome::RetryRestore
                        } else {
                            self.bump_laptop_tgp_apply_retry(restored_this_call)
                        };
                    }
                }
            }
            let eff_policy = self
                .effective_laptop_tgp_policy_idx()
                .unwrap_or(self.laptop_tgp_env.arb_policy_idx);
            let yielded_to_external = self.laptop_tgp_yielded_valid
                && self.laptop_tgp_yielded_gen == gen_id
                && self.laptop_tgp_yielded_policy == eff_policy;
            let target_mw = if yielded_to_external || force_restore_no_env {
                0
            } else {
                raw_target_mw
            };
            let action = self.laptop_tgp_guard.plan(
                allow_override,
                self.mem.info.is_mobile,
                ac_online,
                target_mw,
                self.laptop_tgp_env,
            );
            match action {
                LaptopTgpAction::Noop => {
                    self.laptop_tgp_acked_failclosed_epoch = failclosed_epoch;
                    self.laptop_tgp_initialized = true;
                    self.laptop_tgp_gen_synced = gen_id;
                    if epoch_unacked
                        && ac_online_override != Some(false)
                        && allow_override
                        && target_mw > 0
                    {
                        continue;
                    }
                    return LaptopTgpSyncOutcome::Settled;
                }
                LaptopTgpAction::Apply { target_mw: clamped } => {
                    if self.laptop_tgp_apply_blocked {
                        self.laptop_tgp_initialized = true;
                        self.laptop_tgp_gen_synced = gen_id;
                        return LaptopTgpSyncOutcome::Settled;
                    }
                    let Some(device_key) = self.tgp_device_key() else {
                        // Refuse applying an override on a device with no permanent hardware UUID/DSN.
                        self.laptop_tgp_apply_blocked = true;
                        self.laptop_tgp_initialized = true;
                        self.laptop_tgp_gen_synced = gen_id;
                        return LaptopTgpSyncOutcome::Settled;
                    };
                    if self.laptop_tgp_apply_retries >= LAPTOP_TGP_APPLY_RETRY_MAX {
                        return LaptopTgpSyncOutcome::Settled;
                    }
                    if !self.laptop_tgp_guard.has_saved_orig() {
                        let mut get_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
                        let _ = nvpcf::encode_arb_input_get_req(&mut get_buf, eff_policy);
                        match self.send_laptop_tgp_arb_cmd(
                            nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_GET,
                            &mut get_buf,
                        ) {
                            Ok((0, true)) => {
                                let Some(orig) = nvpcf::decode_arb_input_mw(&get_buf) else {
                                    // Never fabricate a restore baseline when the original limit cannot be decoded.
                                    self.laptop_tgp_apply_blocked = true;
                                    self.laptop_tgp_initialized = true;
                                    self.laptop_tgp_gen_synced = gen_id;
                                    return LaptopTgpSyncOutcome::Settled;
                                };
                                self.laptop_tgp_guard.record_orig_limit(orig);
                            }
                            Ok((st, _)) if ht::is_permanent_unsupported_rm_status(st) => {
                                // Cannot read the original arbiter baseline: refuse override application.
                                self.laptop_tgp_last_status = st;
                                self.laptop_tgp_apply_blocked = true;
                                self.laptop_tgp_initialized = true;
                                self.laptop_tgp_gen_synced = gen_id;
                                return LaptopTgpSyncOutcome::Settled;
                            }
                            Ok((st, _)) => {
                                if st != 0 {
                                    self.laptop_tgp_last_status = st;
                                }
                                return self.bump_laptop_tgp_apply_retry(restored_this_call);
                            }
                            Err((e, _)) => {
                                if e != 0 {
                                    self.laptop_tgp_last_status = e as u32;
                                }
                                return self.bump_laptop_tgp_apply_retry(restored_this_call);
                            }
                        }
                    }
                    // Pre-reserve recovery storage and a `THIS_MODULE` pin BEFORE the final
                    // `_PSR`/snapshot check and `SET` so teardown can never suffer OOM, evict
                    // another GPU, or discard an unconfirmed restore on unload.
                    let reserved_fresh = !self.laptop_tgp_guard.is_active();
                    let restore_mw = self.laptop_tgp_guard.restore_target_mw();
                    if !reserve_pending_tgp_restore(
                        device_key,
                        eff_policy.saturating_add(1),
                        restore_mw,
                        self.laptop_tgp_guard,
                        self.pci_dsn(),
                    ) {
                        self.laptop_tgp_guard.clear_unused_orig();
                        return self.bump_laptop_tgp_apply_retry(restored_this_call);
                    }
                    // Immediately before sending `SET` (and after reservation/allocation), recheck
                    // live fail-closed ACPI `_PSR` FIRST and then the parameter snapshot AFTER
                    // `_PSR` returns so any AC->DC unplug, `_PSR` read failure, clear-to-zero, or
                    // target update arriving during probe, GET, reservation, or ACPI evaluation
                    // aborts before issuing the override SET.
                    let ac_now = ac_online_override.unwrap_or_else(acpi_is_ac_online);
                    let (gen_now, allow_now, target_now, epoch_now, _) = read_laptop_tgp_snapshot();
                    let epoch_changed = epoch_now != self.laptop_tgp_acked_failclosed_epoch;
                    if !ac_now || epoch_changed || !allow_now || target_now == 0 || gen_now != gen_id
                    {
                        *eval_snap = (gen_now, allow_now, target_now, ac_now && !epoch_changed);
                        self.laptop_tgp_guard.clear_unused_orig();
                        if reserved_fresh && !self.laptop_tgp_guard.is_active() {
                            release_pending_tgp_restore(device_key);
                        }
                        if !ac_now || !allow_now || target_now == 0 {
                            return if self.laptop_tgp_guard.is_active() {
                                LaptopTgpSyncOutcome::RetryRestore
                            } else {
                                LaptopTgpSyncOutcome::Settled
                            };
                        }
                        if epoch_changed && self.laptop_tgp_guard.is_active() {
                            return LaptopTgpSyncOutcome::RetryRestore;
                        }
                        return LaptopTgpSyncOutcome::RetryApplyFresh;
                    }
                    let mut set_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
                    let _ = nvpcf::encode_arb_input_set_req(&mut set_buf, eff_policy, clamped);
                    let res = self.send_laptop_tgp_arb_cmd(
                        nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_SET,
                        &mut set_buf,
                    );
                    let st = match res {
                        Ok((0, _)) => {
                            self.laptop_tgp_guard.on_apply_ok(clamped);
                            self.laptop_tgp_readback_diverged = false;
                            self.sync_pending_tgp_record_locked(false);
                            self.laptop_tgp_apply_retries = 0;
                            self.laptop_tgp_last_status = 0;
                            self.laptop_tgp_initialized = true;
                            self.laptop_tgp_gen_synced = gen_id;
                            self.poll_telemetry_locked(false);
                            ga10x_gsp::note(
                                self.pci,
                                b"laptop TGP override applied (target_mw, min_mw, max_mw, status)\0",
                                u64::from(clamped),
                                u64::from(self.laptop_tgp_env.limit_min_mw),
                                u64::from(self.laptop_tgp_env.limit_max_mw),
                                0,
                            );
                            return LaptopTgpSyncOutcome::Settled;
                        }
                        Ok((0x65, _)) | Err((_, true)) => {
                            self.laptop_tgp_last_status = match res {
                                Ok((s, _)) => s,
                                Err((e, _)) => e as u32,
                            };
                            self.laptop_tgp_guard.on_ambiguous_apply(clamped);
                            self.sync_pending_tgp_record_locked(false);
                            return self.bump_laptop_tgp_apply_retry(restored_this_call);
                        }
                        Ok((s, _)) if ht::is_permanent_unsupported_rm_status(s) => {
                            // Disable further applications without making rollback of an active override unreachable.
                            self.laptop_tgp_last_status = s;
                            self.laptop_tgp_apply_blocked = true;
                            self.laptop_tgp_guard.clear_unused_orig();
                            if reserved_fresh && !self.laptop_tgp_guard.is_active() {
                                release_pending_tgp_restore(device_key);
                            }
                            if !self.laptop_tgp_guard.is_active() {
                                self.laptop_tgp_env_state = ht::PROBE_UNSUPPORTED;
                            }
                            self.laptop_tgp_initialized = true;
                            self.laptop_tgp_gen_synced = gen_id;
                            return LaptopTgpSyncOutcome::Settled;
                        }
                        Ok((s, _)) => u64::from(s),
                        Err((e, _)) => e as u64,
                    };
                    if st != 0 {
                        self.laptop_tgp_last_status = st as u32;
                    }
                    self.laptop_tgp_guard.clear_unused_orig();
                    if reserved_fresh && !self.laptop_tgp_guard.is_active() {
                        release_pending_tgp_restore(device_key);
                    }
                    ga10x_gsp::note(
                        self.pci,
                        b"laptop TGP override deferred (target_mw, ac_online, status)\0",
                        u64::from(clamped),
                        u64::from(ac_online),
                        st,
                        0,
                    );
                    return self.bump_laptop_tgp_apply_retry(restored_this_call);
                }
                LaptopTgpAction::Restore { restore_mw } => {
                    let was_carried = self.laptop_tgp_guard.has_carried_restore();
                    let mut set_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
                    let _ = nvpcf::encode_arb_input_set_req(&mut set_buf, eff_policy, restore_mw);
                    let res = self.send_laptop_tgp_arb_cmd(
                        nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_SET,
                        &mut set_buf,
                    );
                    match res {
                        Ok((0, _)) => {
                            self.laptop_tgp_guard.on_restore_ok();
                            self.laptop_tgp_readback_diverged = false;
                            self.laptop_tgp_restore_status = 0;
                            self.laptop_tgp_acked_failclosed_epoch = failclosed_epoch;
                            self.laptop_tgp_apply_retries = 0;
                            self.laptop_tgp_last_status = 0;
                            restored_this_call = true;
                            if let Some(key) = self.tgp_device_key() {
                                release_pending_tgp_restore(key);
                            }
                            self.laptop_tgp_initialized = true;
                            self.laptop_tgp_gen_synced = gen_id;
                            self.poll_telemetry_locked(false);
                            ga10x_gsp::note(
                                self.pci,
                                b"laptop TGP override restored (restore_mw, ac_online, status)\0",
                                u64::from(restore_mw),
                                u64::from(ac_online),
                                0,
                                0,
                            );
                            if (was_carried || epoch_unacked)
                                && ac_online_override != Some(false)
                                && allow_override
                                && target_mw > 0
                            {
                                continue;
                            }
                            return LaptopTgpSyncOutcome::Settled;
                        }
                        Ok((0x65, _)) | Err((_, true)) => {
                            let st = match res {
                                Ok((s, _)) => s,
                                Err((e, _)) => e as u32,
                            };
                            if st != 0 {
                                self.laptop_tgp_restore_status = st;
                            }
                            self.laptop_tgp_guard.on_ambiguous_write();
                            return LaptopTgpSyncOutcome::RetryRestore;
                        }
                        Ok((s, _)) => {
                            if s != 0 {
                                self.laptop_tgp_restore_status = s;
                            }
                            // Never discard the saved baseline on a rejected restore (including 0x56).
                            ga10x_gsp::note(
                                self.pci,
                                b"laptop TGP override restore rejected (restore_mw, ac_online, status)\0",
                                u64::from(restore_mw),
                                u64::from(ac_online),
                                u64::from(s),
                                0,
                            );
                            return LaptopTgpSyncOutcome::RetryRestore;
                        }
                        Err((e, _)) => {
                            if e != 0 {
                                self.laptop_tgp_restore_status = e as u32;
                            }
                            return LaptopTgpSyncOutcome::RetryRestore;
                        }
                    }
                }
            }
        }
        LaptopTgpSyncOutcome::Settled
    }

    /// Reconciles or yields laptop TGP override ownership when an external RMAPI/NVML write
    /// (`0x2080_e61e`) targets our exact `(policy_idx, RM client)` input. Confirmed writes yield
    /// immediately and release our `THIS_MODULE` pin; ambiguous published writes probe live PMGR
    /// state via `0x2080_a61d` before any future rollback so an administrator's change is never
    /// overwritten.
    pub(crate) fn on_external_power_limit_set(
        &mut self,
        eff_policy_idx: u8,
        client_idx: u8,
        gen_before: u32,
        confirmed: bool,
        requested_mw: u32,
    ) {
        if client_idx != nv_rs_core::gpu::nvpcf::PMGR_LIMIT_CLIENT_IDX_RM {
            return;
        }
        if let Some(our_idx) = self.effective_laptop_tgp_policy_idx() {
            if eff_policy_idx != our_idx {
                return;
            }
        } else if self.laptop_tgp_guard.is_active() {
            return;
        }
        if confirmed {
            self.laptop_tgp_ext_ambiguous = false;
            if self.effective_laptop_tgp_policy_idx().is_some() {
                self.laptop_tgp_guard.on_restore_ok();
                self.laptop_tgp_readback_diverged = false;
                self.laptop_tgp_restore_status = 0;
                if let Some(key) = self.tgp_device_key() {
                    release_pending_tgp_restore(key);
                }
            }
            self.laptop_tgp_yielded_valid = true;
            self.laptop_tgp_yielded_gen = gen_before;
            self.laptop_tgp_yielded_policy = eff_policy_idx;
            self.publish_laptop_tgp_for_gen_locked(LaptopTgpSyncOutcome::Settled, gen_before);
        } else if self.laptop_tgp_guard.is_active() {
            self.laptop_tgp_ext_ambiguous = true;
            self.laptop_tgp_ext_ambiguous_policy = eff_policy_idx;
            self.laptop_tgp_ext_ambiguous_gen = gen_before;
            self.laptop_tgp_ext_ambiguous_mw = requested_mw;
            match self.reconcile_external_power_limit_locked() {
                Ok(true) => self
                    .publish_laptop_tgp_for_gen_locked(LaptopTgpSyncOutcome::Settled, gen_before),
                Ok(false) => {
                    let outcome = if gen_before != self.laptop_tgp_gen_synced
                        || (self.laptop_tgp_apply_retries > 0
                            && self.laptop_tgp_apply_retries < LAPTOP_TGP_APPLY_RETRY_MAX)
                    {
                        LaptopTgpSyncOutcome::RetryApply
                    } else {
                        LaptopTgpSyncOutcome::Settled
                    };
                    self.publish_laptop_tgp_for_gen_locked(outcome, gen_before);
                }
                Err(()) => {
                    self.sync_pending_tgp_record_locked(false);
                    self.publish_laptop_tgp_for_gen_locked(
                        LaptopTgpSyncOutcome::RetryApply,
                        gen_before,
                    );
                    #[cfg(not(any(test, feature = "host")))]
                    {
                        // SAFETY: `nv_rs_laptop_tgp_schedule_retry` takes only
                        // `kernel_param_lock(THIS_MODULE)` (leaf lock below `rmapi_node_lock`) to
                        // schedule delayed reconciliation without altering the external RM status.
                        unsafe { nv_rs_laptop_tgp_schedule_retry(false) };
                    }
                }
            }
        }
    }

    /// Restores any active opt-in laptop TGP override before GSP-RM tears down (suspend, RTD3,
    /// or remove). Because the recovery record and its `THIS_MODULE` pin were pre-reserved before
    /// the first override `SET`, a failed teardown restore keeps both intact without allocating
    /// or evicting any peer GPU's baseline.
    #[inline(never)]
    fn restore_laptop_tgp_override_locked(&mut self) {
        use nv_rs_core::gpu::nvpcf::{self, LaptopTgpAction};

        let LaptopTgpAction::Restore { restore_mw } = self.laptop_tgp_guard.plan_teardown() else {
            return;
        };
        let eff_policy = self
            .effective_laptop_tgp_policy_idx()
            .unwrap_or(self.laptop_tgp_env.arb_policy_idx);
        // SAFETY: `self.pci` is a live `struct nv_rs_pci *` or null; both helpers accept null.
        let transport_dead = unsafe { crate::ga10x_mem::pci_gone(self.pci) };
        if self.mem.info.client == 0
            || self.mem.info.subdevice == 0
            || self.gsp.is_null()
            || transport_dead
        {
            // Persist latest guard candidates and any unresolved external write with the
            // pre-reserved UUID/DSN recovery entry and `THIS_MODULE` pin.
            self.sync_pending_tgp_record_locked(true);
            return;
        }
        if self.laptop_tgp_ext_ambiguous {
            match self.reconcile_external_power_limit_locked() {
                Ok(true) => return,
                Ok(false) => {}
                Err(()) => {
                    // Could not confirm whether admin's write landed; carry unresolved external
                    // reconciliation state across restart with the pre-reserved pin armed.
                    self.sync_pending_tgp_record_locked(true);
                    return;
                }
            }
        }
        let mut set_buf = [0u8; nvpcf::LEN_PMGR_PWR_POLICY_LIMIT_ARB_INPUT];
        let _ = nvpcf::encode_arb_input_set_req(&mut set_buf, eff_policy, restore_mw);
        let res = self.send_laptop_tgp_arb_cmd(
            nvpcf::CMD_PMGR_PWR_POLICY_LIMIT_ARB_INPUT_SET,
            &mut set_buf,
        );
        if matches!(res, Ok((0, _))) {
            self.laptop_tgp_guard.on_restore_ok();
            self.laptop_tgp_readback_diverged = false;
            self.laptop_tgp_restore_status = 0;
            self.laptop_tgp_last_status = 0;
            if let Some(key) = self.tgp_device_key() {
                release_pending_tgp_restore(key);
            }
        } else {
            let st_u32 = match res {
                Ok((s, _)) => s,
                Err((e, _)) => e as u32,
            };
            if st_u32 != 0 {
                self.laptop_tgp_restore_status = st_u32;
            }
            self.sync_pending_tgp_record_locked(true);
        }
        let st = match res {
            Ok((s, _)) => u64::from(s),
            Err((e, _)) => e as u64,
        };
        ga10x_gsp::note(
            self.pci,
            b"laptop TGP override teardown restore (restore_mw, status)\0",
            u64::from(restore_mw),
            st,
            0,
            0,
        );
    }

    #[inline(never)]
    fn publish_laptop_tgp_teardown_status_locked(&self) {
        if !self.laptop_tgp_adopted {
            // Never erase a predecessor's pending-restore report on an early bring-up failure
            // that tore down before adopting any carried recovery record.
            return;
        }
        let (state, last_st) = if self.laptop_tgp_guard.is_active()
            || self
                .tgp_device_key()
                .is_some_and(|key| peek_pending_tgp_restore(key).is_some())
        {
            (
                nv_rs_core::gpu::nvpcf::LAPTOP_TGP_STATUS_RESTORE_PENDING,
                self.laptop_tgp_restore_status,
            )
        } else {
            (nv_rs_core::gpu::nvpcf::LAPTOP_TGP_STATUS_UNSET, 0)
        };
        crate::rmapi_node::publish_laptop_tgp_status(
            self.gpu_id,
            state,
            0,
            last_st,
            0,
            0,
            0,
            state == nv_rs_core::gpu::nvpcf::LAPTOP_TGP_STATUS_RESTORE_PENDING,
        );
    }

    /// Everything goes: the kernel-side objects, the events, the memory, then GSP-RM itself.
    /// Returns `(dma_leaked, pending_hbm_baseline)` so callers distinguish unstopped DMA from
    /// recoverable HBM baseline restore failures.
    #[inline(never)]
    fn teardown(&mut self) -> (bool, u32) {
        // no fault service pass from here on (already so for a retirement, which closed it at the ENDING mark): RPCs
        // follow, the channels fail and the firmware clients go below
        crate::uvm_r620::close(self.gpu_id);
        self.restore_laptop_tgp_override_locked();
        self.publish_laptop_tgp_teardown_status_locked();
        // `gpuDestroyRusdMemory_IMPL` -> `_gpushareddataDestroyGsp`: GSP-RM lets go of the buffer first (errors are
        // only logged); the buffer itself is the RM API node's, released when the GPU goes
        if self.rusd_linked {
            let mut p = nv_rs_core::rmapi::rusd::init_params(false, 0);
            let _ =
                self.internal_control(nv_rs_core::rmapi::rusd::cmd_init_user_shared_data(), &mut p);
            self.rusd_linked = false;
            self.rusd_kaddr = 0;
            rusd_session_end(self.gpu_id);
        }
        // before anything below takes memory or services from them; the error first, so that it is there when a
        // program can see its channel end (stock divergence SD-48: stock saves the state for a system sleep)
        // SAFETY: a teardown runs under `nv_rs_rmapi_node_lock`, without a reference to the node
        unsafe { crate::rmapi_node::fail_channels_locked(self, crate::gsp_route::ChannelsEnd::Teardown) };
        crate::gsp_route::free_firmware_clients(self);
        // GSP-RM teardown (`gsp.fini()`) tears down the entire internal client; reset only local
        // tracking state here to avoid adding a blocking synchronous `rm_free` wait on suspend.
        self.hwmon_i2c_handle = 0;
        self.hwmon_i2c_state = nv_rs_core::gpu::hwmon_telemetry::PROBE_PENDING;
        self.hwmon_i2c_backoff = 0;
        self.hwmon_i2c_skip = 0;
        self.hwmon_i2c_free_pending = false;
        self.hwmon_i2c_alloc_uncertain = false;
        crate::uvm_r620::unlink(self);
        crate::uvm_kchan::tear_down(self);
        crate::ga10x_objects::gr_scrubber_stop(self);
        crate::ga10x_events::stop(self, true);
        let down = crate::ga10x_scrub::teardown(self);
        self.apply_scrub_release(down);
        crate::ga10x_objects::release_all(self);
        if !self.mem.zero_fb {
            for i in [3usize, 4, 5, 6, 10, 11] {
                let (pa, sz) = (self.gr_global_pa[i], self.gr_global_size[i]);
                self.mem.free(pa, sz);
            }
        }
        if self.disp_instmem_pa != 0 {
            self.mem.free(self.disp_instmem_pa, 0x1_0000);
            self.disp_instmem_pa = 0;
        }
        let hw_live = self.mem.bar1_hw_live();
        self.dyn_bar1.teardown_and_free(&mut self.mem, hw_live);
        self.mem.fini();
        let mut dma_leaked = false;
        let mut pending_hbm_baseline = 0u32;
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() {
            let fini = unsafe { &mut *gsp_ptr }.fini();
            if fini.dma_closed {
                // GSP-RM and the falcons are stopped: the system memory of the GPU's objects can go too
                crate::uvm_r620::after_gsp_stop(self);
                self.scrub.free_ring_after_gsp_stop(&mut self.sys);
                crate::ga10x_scrub::sleep_copy::after_gsp_stop(self.gpu_id);
                crate::uvm_kchan::free_after_gsp_stop(self);
                for buf in &mut self.gr_global_dma {
                    self.sys.free_dma_buf(buf);
                }
                self.mem.free_sys_pool_after_gsp_stop(&mut self.sys);
                dma_leaked = !self.sys.close();
                self.gsp = ptr::null_mut();
                drop(unsafe { Heap::from_raw(gsp_ptr) });
            } else {
                dma_leaked = true;
                ga10x_gsp::error(
                    self.pci,
                    b"GSP-RM not confirmed stopped: its system memory is kept and slot quarantined\0",
                    0,
                    0,
                    0,
                    0,
                );
            }
            if fini.pending_hbm_baseline != 0 {
                pending_hbm_baseline = fini.pending_hbm_baseline;
                ga10x_gsp::error(
                    self.pci,
                    b"GA100 HBM baseline restore failed: retaining baseline and quarantining slot\0",
                    u64::from(fini.pending_hbm_baseline),
                    0,
                    0,
                    0,
                );
            }
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
        if self.user_channels_off {
            // a pause that outlived a failed restore ends with the session
            // SAFETY: only changes the mappings of the programs' files; the RM API lock is held.
            unsafe { nv_rs_rmapi_pause_user_mappings(self.gpu_id, false) };
        }
        (dma_leaked, pending_hbm_baseline)
    }

    /// Stock `scrubberDestruct` waits, then the next scheduling enable constructs again.
    /// A wait that finished drops the channel without closing. A wait that did not
    /// finishes the pending frees on the CPU and stays on the synchronous path.
    #[inline(never)]
    fn apply_scrub_release(&mut self, down: crate::ga10x_scrub::ScrubDown) {
        let gpu_id = self.gpu_id;
        unsafe {
            crate::rmapi_node::ga10x_apply_scrub_release(
                gpu_id,
                down.waited,
                down.client_stopped,
                down.reached,
                &mut |base, len| crate::ga10x_scrub::sync_zero_vram(self, base, len).is_ok(),
            );
        }
    }

    #[inline(never)]
    fn quarantine_skipped_teardown(&mut self) {
        // as in `teardown`
        crate::uvm_r620::close(self.gpu_id);
        self.restore_laptop_tgp_override_locked();
        self.publish_laptop_tgp_teardown_status_locked();
        // SAFETY: as in `teardown`
        unsafe { crate::rmapi_node::fail_channels_locked(self, crate::gsp_route::ChannelsEnd::Lost) };
        crate::ga10x_events::stop(self, false);
        let gpu_id = self.gpu_id;
        unsafe {
            let _ = crate::rmapi_node::ga10x_hold_video(gpu_id);
            crate::rmapi_node::ga10x_disarm_scrub(gpu_id);
        }
        self.dyn_bar1.clear_and_free();
        self.mem.fini();
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() {
            unsafe { &mut *gsp_ptr }.release_os();
        }
        ga10x_gsp::free(self.scratch);
        self.scratch = ptr::null_mut();
    }

    fn abandon_dma(&mut self) -> bool {
        // the R620 replayable fault buffer: OS pages GSP-RM may still write, like the channel buffer below
        crate::uvm_r620::abandon(self);
        // the UVM kernel channel's buffer is OS pages of its own, owned by neither GSP-RM's memory nor `SysPool`
        crate::uvm_kchan::abandon(self);
        let gsp_ptr = self.gsp;
        if !gsp_ptr.is_null() && unsafe { &mut *gsp_ptr }.abandon_dma_pci() {
            self.gsp = ptr::null_mut();
            drop(unsafe { Heap::from_raw(gsp_ptr) });
        }
        if self.gsp.is_null() {
            crate::ga10x_scrub::sleep_copy::abandon_pci(self.gpu_id);
        }
        self.sys.abandon_pci() && self.gsp.is_null()
    }
}

// ---- the slot table ----

/// The published GA10x GPU with the lowest PCI address: stock's `gpumgrGetGpu(0)` when one GPU is attached.
pub(crate) fn first_gpu_id() -> Option<u32> {
    SLOTS
        .iter()
        .filter(|s| s.state.load(Ordering::Acquire) == ACTIVE)
        .map(|s| s.gpu_id.load(Ordering::Relaxed))
        .min()
}

/// The GPU whose slot is `ENDING` while `nv_rs_uvm_vid_area_ending` moves its HMM device pages back (bit 32 set,
/// its `gpu_id` below), else 0. Written under the RM API node lock, by the teardown that holds it.
static HMM_AREA_ENDING: AtomicU64 = AtomicU64::new(0);

/// `nv_rs_uvm_vid_area_ending(gpu_id)` for a slot just marked `ENDING`, with [`get_hmm`] still returning its GPU, so
/// the HMM eviction it runs copies the device pages back and invalidates their translations while the GPU can.
/// Caller holds the RM API node lock, and the slot still holds its `Ga10xGpu`.
fn vid_area_ending(gpu_id: u32) {
    HMM_AREA_ENDING.store((1 << 32) | u64::from(gpu_id), Ordering::Release);
    // SAFETY: under the RM API node lock, as the caller holds.
    unsafe { nv_rs_uvm_vid_area_ending(gpu_id) };
    HMM_AREA_ENDING.store(0, Ordering::Release);
}

/// The GA10x GPU `gpu_id` for HMM's copies and TLB invalidates (`hmm_push`, `nv_rs_uvm_hmm_tlb_invalidate`): as
/// [`get`], and also while its teardown evicts its device pages ([`vid_area_ending`]), as stock's
/// `uvm_hmm_unregister_gpu` copies them back before the GPU goes. Its `Ga10xGpu` is dropped only after that, and an
/// invalidation that got it is waited for first (`nv_rs_uvm_gpu_unpublished`). Not a GPU whose hardware is gone
/// (`hw_gone`: removed, or its DMA revoked by a lost suspend or AER, whose teardown is skipped): no register access or
/// copy is made on it, and its device pages cannot be copied back.
pub(crate) fn get_hmm(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    if let Some(g) = get(gpu_id) {
        return Some(g);
    }
    if HMM_AREA_ENDING.load(Ordering::Acquire) != (1 << 32) | u64::from(gpu_id) {
        return None;
    }
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ENDING && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                // SAFETY: the slot's `Ga10xGpu`, which teardown drops only after `vid_area_ending` returned and
                // `nv_rs_uvm_gpu_unpublished` waited for the invalidations that got it.
                let g = unsafe { &mut *p };
                return (!g.mem.hw_gone()).then_some(g);
            }
        }
    }
    None
}

/// The GA10x GPU `gpu_id`, once published.
pub(crate) fn get(gpu_id: u32) -> Option<&'static mut Ga10xGpu> {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                return Some(unsafe { &mut *p });
            }
        }
    }
    None
}

/// How long GR0 has to run nothing to count as quiet.
const GR0_QUIET_NS: u64 = 20_000_000;

/// Before the kernel freezes the programs for a sleep: takes their BAR mappings away and waits until GR0 is quiet. Some
/// kernels spin until the CPU side of their program writes a flag, so they end only while it still runs. When GR0 does
/// not get quiet, the programs go on for a moment, for another try. False when no try worked in 5 s; the mappings are
/// back then. The RM API lock is held only for a scan at a time, because the CPU side may need it.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_quiesce(gpu_id: u32) -> bool {
    const TRY_NS: u64 = 300_000_000;
    const ALL_NS: u64 = 5_000_000_000;
    let start = ga10x_gsp::now_ns();
    let (mut tries, mut seen) = (0, 0);
    loop {
        // SAFETY: only changes the mappings of the programs' files.
        unsafe { nv_rs_rmapi_pause_user_mappings(gpu_id, true) };
        tries += 1;
        let begin = ga10x_gsp::now_ns();
        let mut quiet_from = begin;
        let mut now = begin;
        while now - begin < TRY_NS {
            {
                let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
                let Some(g) = get(gpu_id) else {
                    break;
                };
                if g.user_channels_off {
                    return false; // left by a failed restore: not a state to save
                }
                let busy = g.gr0_busy(&mut seen);
                now = ga10x_gsp::now_ns();
                if busy {
                    quiet_from = now;
                } else if now - quiet_from >= GR0_QUIET_NS {
                    ga10x_gsp::note(
                        g.pci,
                        b"sleep: GR0 quiet before the freeze (us, tries, all channel status bits seen)\0",
                        (now - start) / 1000,
                        tries,
                        u64::from(seen),
                        0,
                    );
                    g.sleep_ready = true;
                    return true;
                }
            }
            ga10x_gsp::sleep_us(1000);
        }
        // SAFETY: as above
        unsafe { nv_rs_rmapi_pause_user_mappings(gpu_id, false) };
        if ga10x_gsp::now_ns() - start >= ALL_NS {
            return false;
        }
        ga10x_gsp::sleep_us(30_000);
    }
}

/// Before the kernel freezes the programs for a sleep: allocates the system memory for [`nv_rs_ga10x_sleep_save`]; after
/// it: frees what was not used. The caller keeps `gpu_id` bound to the driver.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_reserve(gpu_id: u32, reserve: bool) {
    use crate::ga10x_scrub::sleep_copy;
    if reserve { sleep_copy::reserve(gpu_id) } else { sleep_copy::unreserve(gpu_id) }
}

/// Before a system sleep: saves the video memory of `gpu_id` and GSP-RM's state to system memory. 0: the GPU may lose its
/// power, and [`nv_rs_ga10x_sleep_restore`] has to follow. Otherwise a negative errno.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_save(gpu_id: u32, hibernate: bool) -> i32 {
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    let Some(g) = get(gpu_id) else {
        return ga10x_gsp::ENODEV;
    };
    let rc = crate::ga10x_scrub::sleep_copy::sleep(g, hibernate);
    if rc == 0 {
        swap_state(gpu_id, ACTIVE, SLEEPING);
    }
    rc
}

/// After the sleep: 0 when the programs go on, 1 when `gpu_id` was not saved, else a negative errno: the GPU has to be
/// torn down. `powered` is false when it could not be powered on.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_restore(gpu_id: u32, powered: bool) -> i32 {
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    if !swap_state(gpu_id, SLEEPING, ACTIVE) {
        return 1;
    }
    get(gpu_id).map_or(ga10x_gsp::ENODEV, |g| crate::ga10x_scrub::sleep_copy::wake(g, powered))
}

#[cfg(not(test))]
fn swap_state(gpu_id: u32, from: u32, to: u32) -> bool {
    SLOTS.iter().any(|s| {
        s.gpu_id.load(Ordering::Relaxed) == gpu_id
            && s.state.compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire).is_ok()
    })
}

/// After a sleep, also one that stopped early: the programs get their BAR mappings back, unless their channels are still
/// off after a failed restore, where a doorbell would be lost. Then it returns false, and the teardown ends the pause.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_end(gpu_id: u32) -> bool {
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    if let Some(g) = get(gpu_id) {
        g.sleep_ready = false;
        if g.user_channels_off {
            ga10x_gsp::error(g.pci, b"sleep: the programs' channels are still off, their GPU access stays blocked\0", 0, 0, 0, 0);
            return false;
        }
    }
    // SAFETY: only changes the mappings of the programs' files.
    unsafe { nv_rs_rmapi_pause_user_mappings(gpu_id, false) };
    true
}

/// Gives the saved state of a GPU up that does not power on; the GPU stays asleep.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_discard(gpu_id: u32) {
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    crate::ga10x_scrub::sleep_copy::discard(gpu_id);
}

/// Whether `gpu_id` sleeps with its state saved.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_asleep(gpu_id: u32) -> bool {
    SLOTS
        .iter()
        .any(|s| s.state.load(Ordering::Acquire) == SLEEPING && s.gpu_id.load(Ordering::Relaxed) == gpu_id)
}

/// Whether GSP-RM can save its state on `gpu_id`, and nothing uses the GPU without the RM API node's lock, as the
/// replayable fault service does (`uvm_r620_faults`, off by default).
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_sleep_supported(gpu_id: u32) -> bool {
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    // SAFETY: `gsp` is live while the slot is published, which the lock keeps so.
    get(gpu_id).is_some_and(|g| !g.gsp.is_null() && unsafe { (*g.gsp).sleep_supported() })
        && !crate::uvm_r620::published(gpu_id)
}

/// Whether the GSP-RM that the driver booted on `gpu_id` still runs. A GPU that lost its power or was reset meanwhile
/// answers on BAR0 again, but its GSP core is stopped until the driver boots it.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_ga10x_gsp_alive(gpu_id: u32) -> bool {
    #[cfg(not(test))]
    let _guard = crate::gsp_bringup::NodeLockGuard::acquire();
    // SAFETY: `gsp` is live while the slot is published, which the lock keeps so.
    get(gpu_id).is_some_and(|g| !g.gsp.is_null() && unsafe { (*g.gsp).still_runs() })
}

/// Whether `gpu_id` is published, as [`get`] finds it: false from the moment its end begins (`ENDING`, before its
/// video memory and its record go), so a caller learns that without taking a reference to the record.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn published(gpu_id: u32) -> bool {
    SLOTS.iter().any(|s| {
        s.state.load(Ordering::Acquire) == ACTIVE
            && s.gpu_id.load(Ordering::Relaxed) == gpu_id
            && !s.gpu.load(Ordering::Relaxed).is_null()
    })
}

/// A new RUSD session for `gpu_id`: its buffer was just linked to a GSP-RM, whose values replace any earlier ones.
/// Called under the RM API node's lock, as the hwmon poll that reads the buffer.
pub(crate) fn rusd_session_begin(gpu_id: u32) {
    let session = loop {
        let n = RUSD_SESSIONS.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if n != 0 {
            break n;
        }
    };
    set_rusd_session(gpu_id, session);
}

/// `gpu_id`'s buffer is no longer linked: no session.
pub(crate) fn rusd_session_end(gpu_id: u32) {
    set_rusd_session(gpu_id, 0);
}

fn set_rusd_session(gpu_id: u32, session: u32) {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) != FREE && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            s.rusd_session.store(session, Ordering::Release);
        }
    }
}

/// `gpu_id`'s RUSD session, 0 when it has none or is not published. Needs no lock (the hwmon adapter's reads).
pub(crate) fn rusd_session(gpu_id: u32) -> u32 {
    SLOTS
        .iter()
        .find(|s| s.state.load(Ordering::Acquire) == ACTIVE && s.gpu_id.load(Ordering::Relaxed) == gpu_id)
        .map_or(0, |s| s.rusd_session.load(Ordering::Acquire))
}

/// Whether `gpu_id` is an active GSP-RM GPU with dynamic BAR1 VA management enabled.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn has_dynamic_bar1(gpu_id: u32) -> bool {
    get(gpu_id).is_some_and(|g| g.dyn_bar1.is_active())
}

/// Whether `gpu_id` has a permanent, non-revocable 1:1 static BAR1 prefix covering
/// `[client_base, bar1_mapped)` (hybrid static-low + dynamic-high GSP-RM BAR1).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn has_static_bar1_client_prefix(gpu_id: u32) -> bool {
    get(gpu_id).is_some_and(|g| g.mem.bar1_phys != 0 && g.mem.bar1_mapped > g.mem.client_base)
}

/// Verified 1:1 static BAR1 mapped length `[0, bar1_mapped)` for `gpu_id` (`0` when absent or
/// BAR1 has not been mapped yet). Unlike [`static_bar1_prefix_end`], this also bounds static
/// BAR1 mappings when dynamic BAR1 is inactive (including after a failed dynamic-BAR1 fallback
/// that kept only the verified static prefix).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_mapped_end(gpu_id: u32) -> u64 {
    get(gpu_id)
        .filter(|g| g.mem.bar1_phys != 0)
        .map_or(0, |g| g.mem.bar1_mapped)
}

/// End offset of the permanent 1:1 static BAR1 prefix `[0, static_end)` on a hybrid
/// dynamic BAR1 GSP-RM GPU (`0` when hybrid dynamic BAR1 is not active).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn static_bar1_prefix_end(gpu_id: u32) -> u64 {
    get(gpu_id)
        .filter(|g| g.dyn_bar1.is_active() && g.mem.bar1_phys != 0)
        .map_or(0, |g| g.mem.bar1_mapped)
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn bar1_dynamic_stats(gpu_id: u32) -> Option<(u64, u64)> {
    get(gpu_id)?.dyn_bar1.stats()
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_map_dynamic(
    gpu_id: u32,
    extents: &[(u64, u64)],
    read_only: bool,
    allow_discontig: bool,
    out_extents: &mut crate::kernel_vec::KernelVec<nv_rs_core::rmapi::memory::Extent>,
) -> Result<u64, nv_rs_abi::NvStatus> {
    let Some(g) = get(gpu_id) else {
        return Err(nv_rs_core::rmapi::status::NOT_SUPPORTED);
    };
    let r = g
        .dyn_bar1
        .map(&mut g.mem, extents, read_only, allow_discontig, out_extents);
    // `kbusMapFbAperture_GM107` ends with `kbusUpdateRusdStatistics`, failed or not
    crate::gsp_route::rusd_write_bar1(g);
    r
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_unmap_dynamic(gpu_id: u32, cookie: u64) {
    if let Some(g) = get(gpu_id) {
        g.dyn_bar1.unmap(&g.mem, cookie);
        // `kbusUnmapFbAperture_GM107` ends with `kbusUpdateRusdStatistics`
        crate::gsp_route::rusd_write_bar1(g);
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn retry_bar1_pending_unmaps(gpu_id: u32) {
    if let Some(g) = get(gpu_id) {
        g.dyn_bar1.retry_pending_unmaps(&g.mem);
        // a retried unmap gives its window space back only now
        crate::gsp_route::rusd_write_bar1(g);
    }
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn has_bar1_pinned_vram(gpu_id: u32) -> bool {
    get(gpu_id).is_some_and(|g| g.dyn_bar1.has_pinned_vram())
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn visit_bar1_pinned_vram(
    gpu_id: u32,
    visit: &mut dyn FnMut(u64, u64) -> bool,
) -> bool {
    let Some(g) = get(gpu_id) else {
        return true;
    };
    g.dyn_bar1.visit_pinned_vram(visit)
}

/// `f` on every published GA10x GPU. The caller holds the RM API node's lock (a GPU is freed only under it).
pub(crate) fn each_active(mut f: impl FnMut(&mut Ga10xGpu)) {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                f(unsafe { &mut *p });
            }
        }
    }
}

/// Polls live hwmon telemetry for an active GA10x+ GSP-RM GPU. Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn hwmon_poll(
    gpu_id: u32,
    out: *mut nv_rs_core::gpu::hwmon_telemetry::HwmonSample,
) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    let Some(g) = get(gpu_id) else {
        return -19; // -ENODEV
    };
    // a GMCAPI-release GPU: from its RUSD buffer (`poll_hwmon`)
    let sample = g.poll_hwmon();
    unsafe { core::ptr::write(out, sample) };
    0
}

#[inline(never)]
fn finish_power_control(
    res: Result<(u32, Option<u32>), i32>,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    match res {
        Ok((st, aux)) => {
            if let Some(a) = aux {
                if !out_aux_state.is_null() {
                    unsafe { *out_aux_state = a };
                }
                if !out_has_aux.is_null() {
                    unsafe { *out_has_aux = true };
                }
            } else if !out_has_aux.is_null() {
                unsafe { *out_has_aux = false };
            }
            status_to_errno(st)
        }
        Err(e) => {
            if !out_has_aux.is_null() {
                unsafe { *out_has_aux = false };
            }
            e
        }
    }
}

/// Applies AC/battery power-source state (`0x2080_205b`) on an active GA10x+ GSP-RM GPU.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn set_power_source(
    gpu_id: u32,
    on_battery: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    if !out_has_aux.is_null() {
        unsafe { *out_has_aux = false };
    }
    let Some(g) = get(gpu_id) else {
        return ENODEV;
    };
    let on_batt = on_battery != 0;
    let mut tgp_outcome = LaptopTgpSyncOutcome::Settled;
    if on_batt {
        // Immediately roll back any active laptop TGP override before transitioning to battery.
        tgp_outcome = g.sync_laptop_tgp_override_locked(Some(false));
    }
    let res = g.set_power_source_locked(on_batt);
    if !on_batt {
        // Re-sample live fail-closed ACPI _PSR instead of trusting a potentially stale AC event.
        tgp_outcome = g.sync_laptop_tgp_override_locked(None);
    }
    #[cfg(not(any(test, feature = "host")))]
    if tgp_outcome != LaptopTgpSyncOutcome::Settled {
        // SAFETY: `nv_rs_laptop_tgp_schedule_retry` takes only `kernel_param_lock(THIS_MODULE)`
        // (leaf lock below `psr_state_lock -> rmapi_node_lock`) to enqueue delayed retry.
        unsafe {
            nv_rs_laptop_tgp_schedule_retry(tgp_outcome == LaptopTgpSyncOutcome::RetryApplyFresh)
        };
    }
    #[cfg(any(test, feature = "host"))]
    let _ = tgp_outcome;
    // Keep PMU power-source delivery status and auxiliary callback independent from TGP rollback
    // retries (handled by the dedicated laptop TGP worker).
    finish_power_control(res, out_aux_state, out_has_aux)
}

/// Synchronizes live sysfs laptop TGP override target onto all active mobile GA10x+ GPUs.
/// Returns `0` when settled, `1` for bounded apply retry, `2` for fresh apply retry (resets
/// backoff delay after a clean restore), or `3` for unbounded restore retry.
/// Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn sync_laptop_tgp_overrides() -> u32 {
    let mut worst = LaptopTgpSyncOutcome::Settled as u32;
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                // SAFETY: caller holds `nv_rs_rmapi_node_lock`, matching `get()`, so the
                // ACTIVE slot's `Ga10xGpu` remains live and exclusively accessed.
                let g = unsafe { &mut *p };
                let o = g.sync_laptop_tgp_override_locked(None) as u32;
                if o > worst {
                    worst = o;
                }
            }
        }
    }
    worst
}

/// Applies ACPI D-notifier aux power state (`0x2080_2092`, `0..=4 = P0..=P4`) on an active GA10x+
/// GSP-RM GPU. Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn set_aux_power_state(
    gpu_id: u32,
    aux_state: u32,
    out_aux_state: *mut u32,
    out_has_aux: *mut bool,
) -> i32 {
    if !out_has_aux.is_null() {
        unsafe { *out_has_aux = false };
    }
    if aux_state >= fw::PERF_AUX_POWER_STATE_COUNT {
        return EINVAL;
    }
    let Some(g) = get(gpu_id) else {
        return ENODEV;
    };
    let res = g.set_aux_power_state_locked(aux_state);
    finish_power_control(res, out_aux_state, out_has_aux)
}

/// Synchronizes live sysfs clock offset / ceiling parameters onto all active GSP-RM GPUs.
/// Returns `true` if every active GPU completed without transient failures; `false` if a
/// bounded delayed retry should be scheduled. Caller must hold `nv_rs_rmapi_node_lock`.
#[inline(never)]
pub(crate) fn sync_clock_overrides() -> bool {
    let mut all_ok = true;
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let p = s.gpu.load(Ordering::Relaxed);
            if !p.is_null() {
                // SAFETY: caller holds `nv_rs_rmapi_node_lock`, matching `get()`, so the
                // ACTIVE slot's `Ga10xGpu` remains live and exclusively accessed.
                let g = unsafe { &mut *p };
                all_ok &= g.sync_clock_overrides_locked();
            }
        }
    }
    all_ok
}

/// Module parameter `ga10x_gsp` (default on): off sends a GA10x GPU down gsp_bringup's own path.
pub(crate) fn gsp_enabled() -> bool {
    unsafe { nv_rs_ga10x_gsp_enabled() }
}

/// Whether any GA10x GPU is published.
pub(crate) fn any_active() -> bool {
    SLOTS
        .iter()
        .any(|s| s.state.load(Ordering::Acquire) == ACTIVE)
}

pub(crate) fn is_ga10x(gpu_id: u32) -> bool {
    get(gpu_id).is_some()
}
#[inline(never)]
fn boot(
    pci: *mut c_void,
    gpu_id: u32,
) -> Result<crate::rmapi_node::Ga10xVbiosFacts, i32> {
    let suspend_gen = unsafe { nv_rs_pci_suspend_dma_gen(pci) };
    if crate::gsp_bringup::native_dma_quarantined(gpu_id) {
        ga10x_gsp::error(
            pci,
            b"GSP-RM slot quarantined after skipped or failed teardown: hardware reset required (gpu_id)\0",
            u64::from(gpu_id),
            0,
            0,
            0,
        );
        return Err(EBUSY);
    }
    let cur_dsn = unsafe { nv_rs_pci_dsn(pci) };
    #[cfg(not(test))]
    let reserve_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    // Check any quarantined slot for this `gpu_id`:
    // - If DMA/falcons were not confirmed stopped (`dma_leaked`), refuse new boots until hardware reset.
    // - If quarantined solely for an unrestored GA100 HBM baseline, retry the baseline restore when
    //   bound to the same device (`pci_token` or matching non-zero PCIe DSN) and clear quarantine
    //   only after verified readback.
    for o in SLOTS.iter() {
        if o.state.load(Ordering::Acquire) != QUARANTINED
            || o.gpu_id.load(Ordering::Acquire) != gpu_id
        {
            continue;
        }
        if o.dma_leaked.load(Ordering::Acquire) {
            ga10x_gsp::error(
                pci,
                b"GSP-RM slot quarantined after unconfirmed stop: hardware reset required (gpu_id)\0",
                u64::from(gpu_id),
                0,
                0,
                0,
            );
            return Err(EBUSY);
        }
        let pending = o.pending_hbm_baseline.load(Ordering::Acquire);
        if pending == 0 {
            continue;
        }
        if !o.try_pending_hbm(pci as usize, cur_dsn, |pending| {
            ga10x_gsp::retry_ga100_hbm_baseline_restore(pci, pending)
        }) {
            ga10x_gsp::error(
                pci,
                b"GA100 HBM baseline restore retry failed: hardware reset required (gpu_id, coeff)\0",
                u64::from(gpu_id), u64::from(pending), 0, 0,
            );
            return Err(EBUSY);
        }
    }
    if SLOTS.iter().any(|s| {
        s.state.load(Ordering::Acquire) != FREE && s.gpu_id.load(Ordering::Relaxed) == gpu_id
    }) || crate::gsp_bringup::native_dma_quarantined(gpu_id)
    {
        return Err(EBUSY);
    }
    let slot = SLOTS
        .iter()
        .find(|s| s.state.load(Ordering::Acquire) == FREE)
        .ok_or(-28)?;
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.dma_leaked.store(false, Ordering::Relaxed);
    slot.state.store(BOOTING, Ordering::Release);
    // recorded only here, once every check that refuses without touching the GPU has passed: an open refused
    // above (quarantine, no slot, a racing boot) does not use up the GPU's one GMCAPI boot
    if ga10x_gsp::gmc_active() && gmc_tried_before(gpu_id, cur_dsn) {
        slot.state.store(FREE, Ordering::Release);
        ga10x_gsp::note(
            pci,
            b"gmc: GSP-RM boot on this GPU failed or was not confirmed stopped in this module load: open refused without booting again (gpu)\0",
            u64::from(gpu_id),
            0,
            0,
            0,
        );
        return Err(ga10x_gsp::EOPNOTSUPP);
    }
    #[cfg(not(test))]
    drop(reserve_guard);
    // set once the boot reaches its first step that can start firmware on a falcon, or when teardown could not confirm
    // the falcons stopped: a clean failure before that (the allocations below, a firmware file missing or refused,
    // LibOS / WPR2 setup) started nothing on the falcons and is no boot attempt
    let mut firmware_started = false;
    let r = (|| -> Result<(Heap<Ga10xGpu>, Result<(), i32>), (i32, bool, u32)> {
        // Safety: Ga10xGpu is valid all-zero (integers, bools, raw pointers, and the all-zero parts below).
        let mut h = unsafe { Heap::<Ga10xGpu>::zeroed() }.ok_or((ENOMEM, false, 0))?;
        let g = h.get();
        g.gpu_id = gpu_id;
        g.pci = pci;
        g.init_ns = ga10x_gsp::now_ns();
        g.scratch = ga10x_gsp::alloc_zeroed(SCRATCH_BYTES);
        if g.scratch.is_null() {
            return Err((ENOMEM, false, 0));
        }
        let Some(state) = ga10x_gsp::alloc_state() else {
            ga10x_gsp::free(g.scratch);
            return Err((ENOMEM, false, 0));
        };
        g.gsp = match ga10x_gsp::boot(state, pci, suspend_gen) {
            Ok(gsp) => gsp.into_raw(),
            Err(failed) => {
                firmware_started =
                    failed.launch_reached || failed.dma_leaked || failed.pending_hbm != 0;
                ga10x_gsp::free(g.scratch);
                g.scratch = ptr::null_mut();
                if let Some(gsp) = failed.retained {
                    g.gsp = gsp.into_raw();
                    slot.gpu.store(h.into_raw(), Ordering::Relaxed);
                }
                return Err((failed.error, failed.dma_leaked, failed.pending_hbm));
            }
        };
        firmware_started = true;
        let rm = g.boot_rm();
        if rm.is_ok() && g.gmc() {
            // ga10x_gsp_rm=615: GSP-RM and the kernel-side RM are up and stay up; the RM API presents the 615.71.09
            // interface (rmapi::abi, selected at module load)
            ga10x_gsp::note(
                pci,
                b"gmc: GSP-RM and kernel-side RM up; GPU published with the profile's RM API\0",
                0,
                0,
                0,
                0,
            );
        }
        Ok((h, rm))
    })();
    let vbios = if matches!(&r, Ok((_, Ok(())))) {
        // GSP-RM is up ahead of the facts publication; read board PROM facts before taking
        // the RM node lock.
        unsafe { crate::rmapi_node::ga10x_read_vbios_facts(pci) }
    } else {
        Default::default()
    };
    #[cfg(not(test))]
    let publish_guard = crate::gsp_bringup::NodeLockGuard::acquire();
    match r {
        Ok((mut h, rm)) => {
            if !slot.boot_publishable()
                || crate::gsp_bringup::native_dma_quarantined(gpu_id)
                || unsafe {
                    nv_rs_pci_is_removed(pci) || boot_dma_invalidated_for(pci, suspend_gen)
                }
            {
                slot.retire_lost_boot(h, gpu_id, cur_dsn);
                return Err(EIO);
            }
            if let Err(e) = rm {
                ga10x_gsp::error(
                    pci,
                    b"kernel-side RM setup failed: GSP-RM unloaded (error)\0",
                    e as u64,
                    0,
                    0,
                    0,
                );
                let (dma_leaked, pending_hbm) = h.get().teardown();
                if dma_leaked {
                    slot.retire_gpu(h.into_raw());
                } else if pending_hbm == 0 {
                    // GSP-RM and the falcons confirmed stopped and its DMA closed (`teardown`): the same clean stop
                    // that `end` re-arms after, so the next open boots it again, as stock retries `rm_init_adapter` on
                    // the next open after a failed one (615 nv.c `nv_start_device`); a stop it cannot confirm stays
                    // refused and quarantined
                    gmc_rearm(gpu_id, cur_dsn);
                    ga10x_gsp::note(
                        pci,
                        b"gmc: GSP-RM stopped cleanly after a failed setup; the next open boots it again (gpu)\0",
                        u64::from(gpu_id),
                        0,
                        0,
                        0,
                    );
                }
                slot.finish_teardown(pci as usize, cur_dsn, dma_leaked, pending_hbm);
                return Err(e);
            }
            let booted_ver = unsafe { (*h.get().gsp).booted_driver_version() };
            // Adopt any unconfirmed teardown baseline before publishing ACTIVE so no queued
            // laptop TGP worker can inspect the GPU before its carried baseline is installed.
            h.get().adopt_pending_tgp_restore_locked();
            if !slot.publish_booted(h.get(), pci, cur_dsn, suspend_gen) {
                slot.retire_lost_boot(h, gpu_id, cur_dsn);
                return Err(EIO);
            }
            // Xids an init RPC wait queued while the slot was BOOTING: the event retry found no published GPU then
            unsafe { (*h.get().gsp).xids_later() };
            let _ = h.into_raw();
            {
                let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
                nv_rs_core::rmapi::client::sync_auto_booted_driver_version(booted_ver);
            }
            // Facts and the armed scrubber are published before this lock drops, so a
            // client alloc cannot run against a heap whose scrubber is still down.
            #[cfg(not(test))]
            {
                publish_heap_locked(gpu_id, &vbios);
                drop(publish_guard);
            }
            Ok(vbios)
        }
        Err((e, dma_leaked, pending_hbm)) => {
            if !firmware_started && !dma_leaked {
                gmc_rearm(gpu_id, cur_dsn);
            }
            slot.finish_teardown(pci as usize, cur_dsn, dma_leaked, pending_hbm);
            Err(e)
        }
    }
}

fn hold_if_unclean(gpu_id: u32, g: &Ga10xGpu) {
    if crate::ga10x_scrub::client_may_write(g) {
        let _ = unsafe { crate::rmapi_node::ga10x_hold_video(gpu_id) };
    }
}

/// Zeros frees parked after this load dropped the scrub channel. False: the zero
/// failed and the gpu is closed, so this boot must not arm.
#[inline(never)]
fn boot_dropped_spans(gpu_id: u32, g: &mut Ga10xGpu) -> bool {
    unsafe {
        crate::rmapi_node::ga10x_prepare_dropped_boot(gpu_id, &mut |base, len| {
            crate::ga10x_scrub::sync_zero_vram(g, base, len).is_ok()
        })
    }
}

/// Queues this load's CE zero of the free client heap. Nothing is submitted when this
/// load already queued it. False: the gpu is closed; the caller stops the channel.
#[inline(never)]
fn boot_zero_heap(gpu_id: u32, g: &mut Ga10xGpu, base: u64, last: u64) -> bool {
    let (mut bytes, mut chunks, mut seq) = (0u64, 0u64, 0u32);
    let queued = unsafe {
        crate::rmapi_node::ga10x_zero_client_heap(gpu_id, base, last, &mut |b, l, note| {
            crate::ga10x_scrub::submit_noted(g, b, l, &mut |chunk_base, chunk_len, s| {
                bytes = bytes.saturating_add(chunk_len);
                chunks += 1;
                seq = s;
                note(chunk_base, chunk_len, s)
            })
        })
    };
    if !queued {
        ga10x_gsp::error(
            g.pci,
            b"CE scrubber: client heap zero not queued, alloc-time zero for this load (bytes, chunks, base, last)\0",
            bytes,
            chunks,
            base,
            last,
        );
    } else if chunks != 0 {
        ga10x_gsp::note(
            g.pci,
            b"CE scrubber: client heap zero queued, allocs wait for its chunks (bytes, chunks, last seq, base)\0",
            bytes,
            chunks,
            u64::from(seq),
            base,
        );
    }
    queued
}

/// Arms scrub-on-free, then queues the zero of the free client heap once per load, once
/// per PCI bind and once per resume.
/// Runs under the RM node lock.
///
/// Open 580.178.04 registers that region with `memmgrEccScrubInProgress`, and the wired
/// stub returns false (`g_mem_mgr_nvoc.h`). The CE scrubber is constructed afterwards
/// and used when pages are freed (`mem_mgr_scrub_gp100.c`). Stock does not zero at load.
/// This driver does, once per load and again after a PCI remove (`nv_rs_rmapi_gpu_remove`
/// forgets the zero) or a PM suspend (`nv_rs_gpu_pm_suspend_cleanup` forgets it), because
/// a new RM node table cannot tell which free frames an earlier load or driver left dirty,
/// an unbound card may be written by another driver, and a hibernated card by another OS
/// before resume. The zero runs on the first async CE
/// (COPY4, engine 0xd), which is also the H2D engine, so the first userspace copies
/// share it until it finishes. `base` and `last` are the client heap.
#[inline(never)]
fn start_client_heap_scrub(gpu_id: u32, g: &mut Ga10xGpu, base: u64, last: u64) {
    if last < base || !unsafe { crate::rmapi_node::ga10x_memory_ready() } {
        return;
    }
    // A new `Ga10xGpu` has no record of frames freed under the previous channel.
    // Arming again would grant those frames Clean. Stay on the synchronous path.
    if crate::ga10x_scrub::is_fresh(g)
        && unsafe {
            crate::rmapi_node::ga10x_scrub_closed(gpu_id)
                || crate::rmapi_node::ga10x_scrub_armed(gpu_id)
        }
    {
        if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } {
            unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
        }
        unsafe { crate::rmapi_node::ga10x_clear_video_hold(gpu_id) };
        return;
    }
    // A live scrubber that already owns this heap must not be rebuilt under it.
    if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } && crate::ga10x_scrub::is_active(g)
    {
        return;
    }
    // Retire did not stop the client. Keep the hold; do not hand the heap out.
    if crate::ga10x_scrub::unclean(g) {
        return;
    }
    unsafe { crate::rmapi_node::ga10x_clear_video_hold(gpu_id) };
    // Armed from a previous boot whose CE is gone: drop the stale spans.
    if unsafe { crate::rmapi_node::ga10x_scrub_armed(gpu_id) } {
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
    }
    // Frames freed after the drop, while no `Ga10xGpu` existed, are parked on the
    // RM node. Zero them before arm. A failed zero has already closed the gpu.
    if !boot_dropped_spans(gpu_id, g) {
        return;
    }
    if !crate::ga10x_scrub::activate(g) {
        hold_if_unclean(gpu_id, g);
        // Never armed, so a later fresh boot must not grant frames freed in this
        // window as Clean.
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
        return;
    }
    // Before the zero of the heap, which overwrites what the test leaves there.
    // SAFETY: reads a module parameter.
    if unsafe { nv_rs_gsp_sleep_selftest() } {
        const BYTES: u64 = 256 << 20;
        let at = (base + (last - base) / 2) & !0x1f_ffff;
        if last - at >= BYTES && !crate::ga10x_scrub::sleep_copy::selftest(g, at, BYTES) {
            crate::ga10x_scrub::fail(g);
            hold_if_unclean(gpu_id, g);
            unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
            return;
        }
    }
    if !unsafe { crate::rmapi_node::ga10x_arm_scrub(gpu_id) }
        || !boot_zero_heap(gpu_id, g, base, last)
    {
        crate::ga10x_scrub::fail(g);
        hold_if_unclean(gpu_id, g);
        unsafe { crate::rmapi_node::ga10x_disarm_scrub(gpu_id) };
    }
}

/// Facts and the armed scrubber. The caller holds the RM node lock.
/// Returns `(dyn_bar1_active, bar1_static_end)` so `publish_facts` publishes BAR1 state after
/// releasing `nv_rs_rmapi_node_lock`.
fn publish_heap_locked(
    gpu_id: u32,
    vbios: &crate::rmapi_node::Ga10xVbiosFacts,
) -> Option<(bool, u64)> {
    if let Some(g) = get(gpu_id) {
        let (base, last, uuid) = (g.mem.client_base, g.mem.client_last, g.mem.info.uuid);
        let (mobile, gcx) = (g.mem.info.is_mobile, g.mem.info.gcx);
        let bar1_state = (g.dyn_bar1.is_active(), g.mem.bar1_mapped);
        // R580 g_gpu_nvoc.c: GB20B/C have SDM, GB10B is iGPU only.
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        let display = g.mem.zero_fb.then(|| {
            g.mem.has_display
                && GspFirmwareChipFamily::from_boot_id(&g.boot_id()) == GspFirmwareChipFamily::Gb20y
        });
        // The static 1:1 BAR1 window covers `[0, bar1_mapped)`; when it is smaller than the
        // framebuffer, client allocations below it are CPU-mappable through BAR1 and those
        // above it are not. With dynamic BAR1 active the whole heap is remappable, so no
        // placement limit is published (see `Table::set_bar1_mappable_end`).
        let bar1_mappable_end = if !g.dyn_bar1.is_active()
            && g.mem.bar1_mapped != 0
            && g.mem.bar1_mapped < g.mem.info.fb_length
        {
            g.mem.bar1_mapped
        } else {
            0
        };
        unsafe {
            crate::rmapi_node::ga10x_facts(
                gpu_id,
                base,
                last,
                uuid,
                mobile,
                display,
                gcx,
                vbios,
                bar1_mappable_end,
            )
        };
        start_client_heap_scrub(gpu_id, g, base, last);
        Some(bar1_state)
    } else {
        None
    }
}

/// The facts nvdriver's RM API node needs about the GPU: the user video-memory range and the UUID.
#[inline(never)]
fn publish_facts(gpu_id: u32, vbios: &crate::rmapi_node::Ga10xVbiosFacts) {
    // the GPU is looked up and read under the lock: its removal (`end`) frees it under the same lock
    unsafe { nv_rs_rmapi_node_lock() };
    let bar1_state = publish_heap_locked(gpu_id, vbios);
    let mut clk_sync_ok = true;
    let mut tgp_outcome = LaptopTgpSyncOutcome::Settled;
    if let Some(g) = get(gpu_id) {
        unsafe { crate::rmapi_node::ga10x_rusd_link(g) };
        crate::uvm_r620::link(g);
        clk_sync_ok = g.sync_clock_overrides_locked();
        tgp_outcome = g.sync_laptop_tgp_override_locked(None);
        g.poll_telemetry_locked(true);
    }
    unsafe { nv_rs_rmapi_node_unlock() };
    #[cfg(not(any(test, feature = "host")))]
    if !clk_sync_ok {
        // SAFETY: `nv_rs_rmapi_node_lock` is released; `nv_rs_gsp_clk_override_schedule_retry`
        // serializes under `kernel_param_lock(THIS_MODULE)` against module teardown.
        unsafe { nv_rs_gsp_clk_override_schedule_retry() };
    }
    #[cfg(any(test, feature = "host"))]
    let _ = clk_sync_ok;
    #[cfg(not(any(test, feature = "host")))]
    if tgp_outcome != LaptopTgpSyncOutcome::Settled {
        // SAFETY: `nv_rs_rmapi_node_lock` is released; schedules delayed retry under param lock.
        unsafe {
            nv_rs_laptop_tgp_schedule_retry(tgp_outcome == LaptopTgpSyncOutcome::RetryApplyFresh)
        };
    }
    #[cfg(any(test, feature = "host"))]
    let _ = tgp_outcome;
    if let Some((dyn_active, static_end)) = bar1_state {
        if dyn_active {
            // SAFETY: `nv_rs_rmapi_node_lock` is released; `g.dyn_bar1` is active and live.
            unsafe { crate::rmapi_node::mark_dyn_bar1_ready(gpu_id, static_end) };
        } else {
            // SAFETY: `nv_rs_rmapi_node_lock` is released; publishes the verified static BAR1
            // extent (including static fallback after an earlier revoked hybrid session) without
            // enabling dynamic BAR1 admission.
            unsafe { crate::rmapi_node::mark_bar1_static_ready(gpu_id, static_end) };
        }
    }
}

/// Applies initial AC/battery state from ACPI `_PSR` serialized with `_PSR` notify updates
/// and requests SBIOS D-notifier state (`GPS_FUNC_REQUESTDXSTATE`) after GSP-RM finishes booting.
#[inline(never)]
fn sync_acpi_power_initial(pci: *mut c_void) {
    unsafe { nv_rs_acpi_sync_initial(pci) };
    unsafe { nv_rs_acpi_request_dnotifier(pci) };
}

/// The first runtime open of a GA10x GPU (`boot_gsp_rm`): GSP-RM up (or already up), the facts published, then the
/// runtime thread parks like nvdriver's GV100 one. When `nv_rs_gpu_owner_runtime_stop` wakes it (S3/s2idle/hibernate
/// suspend, RTD3 runtime suspend, PCI shutdown, PCIe AER, or device removal), GSP-RM is cleanly unloaded and slot +
/// route state cleared before returning so D3hot / PM resume cold-boots a clean GSP-RM instance.
#[inline(never)]
fn open_vbios(pci: *mut c_void, gpu_id: u32) -> Result<crate::rmapi_node::Ga10xVbiosFacts, i32> {
    if get(gpu_id).is_none() {
        return boot(pci, gpu_id);
    }
    let mut vbios = unsafe { crate::rmapi_node::ga10x_read_vbios_facts(pci) };
    vbios.reopened = true;
    Ok(vbios)
}

pub(crate) fn open(pci: *mut c_void, level: u32) -> Result<(), i32> {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let vbios = open_vbios(pci, gpu_id)?;
    ga10x_gsp::note(
        pci,
        b"VBIOS facts: version|OEM<<32, power min|default<<32 mW, max mW|ECC gate<<32 (0 none 1 no 2 yes), P0 MCLK kHz|SKU<<32\0",
        u64::from(vbios.bios.map_or(0, |(v, _)| v))
            | (u64::from(vbios.bios.map_or(0, |(_, o)| o)) << 32),
        u64::from(vbios.pwr_limits.map_or(0, |l| l.min_mw))
            | (u64::from(vbios.pwr_limits.map_or(0, |l| l.default_mw)) << 32),
        u64::from(vbios.pwr_limits.map_or(0, |l| l.max_mw))
            | (u64::from(match vbios.ecc_capable {
                None => 0u32,
                Some(false) => 1,
                Some(true) => 2,
            }) << 32),
        u64::from(vbios.clocks.map_or(0, |c| c.p0_mclk_khz))
            | (u64::from(u32::from_le_bytes(vbios.chip_sku)) << 32),
    );
    publish_facts(gpu_id, &vbios);
    sync_acpi_power_initial(pci);
    if level >= 9 {
        let park_err = unsafe {
            nv_rs_rm_api_lock();
            let rc = nv_rs_runtime_park(pci);
            nv_rs_rm_api_unlock();
            rc
        };
        // Idempotent if `nv_rs_rmapi_node_gpu_remove` already ended `gpu_id`.
        // Revoke dynamic BAR1 VMAs and close admission BEFORE taking `nv_rs_rmapi_node_lock`
        // (matching `deactivate_runtime` and `rmapi_node.c`'s lock order), then release kernel/user
        // BAR1 mapping records under `nv_rs_rmapi_node_lock` before tearing down GSP-RM.
        // SAFETY: `pci` is a live PCI adapter handle owned by this runtime-open call.
        let pm_lost = matches!(park_err, EIO | ENODEV)
            || unsafe { crate::ga10x_mem::pci_gone(pci) };
        // SAFETY: Called with `nv_rs_rmapi_node_lock` and `nv_rs_rm_api_lock` unlocked, matching C lock order.
        unsafe { crate::rmapi_node::revoke_runtime_bar1(gpu_id, pm_lost) };
        unsafe { nv_rs_rmapi_node_lock() };
        let end_res = if pm_lost {
            // Quarantine the slot BEFORE releasing dynamic BAR1 mappings so `unmap` issues
            // zero MMIO on a lost/AER/bus-master-disabled GPU while still revoking user VMAs,
            // unmapping kernel `ioremap_wc`, and clearing `node.classes.memory`.
            mark_suspend_teardown_skipped(gpu_id);
            // SAFETY: `nv_rs_rmapi_node_lock` is held above and the GPU slot is quarantined.
            unsafe { crate::rmapi_node::release_bar1_mappings_locked(gpu_id) };
            Err(EIO)
        } else {
            // SAFETY: `nv_rs_rmapi_node_lock` is held above and GSP-RM is still live prior to `end()`.
            unsafe { crate::rmapi_node::release_bar1_mappings_locked(gpu_id) };
            end(gpu_id, false)
        };
        crate::gsp_route::forget_gpu(gpu_id, None);
        unsafe { nv_rs_rmapi_node_unlock() };
        if park_err < 0 {
            return Err(park_err);
        }
        end_res?;
    }
    Ok(())
}

/// Ends GSP-RM under the RM API node lock, preserving a bound PCI identity across suspend.
/// Returns `Ok(())` when teardown confirmed GSP DMA stopped (or no active/quarantined slot existed),
/// or `Err(EIO)` when teardown failed to confirm stop or the slot remains quarantined.
#[inline(never)]
pub(crate) fn end(gpu_id: u32, removing: bool) -> Result<(), i32> {
    end_with_restore(
        gpu_id,
        removing,
        ga10x_gsp::retry_ga100_hbm_baseline_restore,
    )
}

fn end_with_restore(
    gpu_id: u32,
    removing: bool,
    restore: impl Fn(*mut c_void, u32) -> bool,
) -> Result<(), i32> {
    let mut result = Ok(());
    for s in SLOTS.iter() {
        if s.gpu_id.load(Ordering::Acquire) != gpu_id {
            continue;
        }
        if s.state
            .compare_exchange(ACTIVE, ENDING, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            // no fault service pass from the ENDING mark on, before HMM retires the GPU's pages
            crate::uvm_r620::close(gpu_id);
            vid_area_ending(gpu_id);
            let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
            // an HMM invalidation that got `p` before is done with it before it goes
            unsafe { nv_rs_uvm_gpu_unpublished(gpu_id) };
            // `ga10x::get(gpu_id)` can no longer return `p`. Drain every in-flight
            // lock-decoupled fast semsurf pin on `gpu_id` BEFORE `Heap::from_raw(p)`
            // tears down or frees `Ga10xGpu`.
            crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
            let mut dma_leaked = false;
            let mut pending_hbm = 0u32;
            let mut pci_raw = ptr::null_mut();
            let mut dsn = 0u64;
            let mut gmc = false;
            let mut stopped = false;
            let mut poll_on = false;
            if let Some(mut h) = unsafe { Heap::from_raw(p) } {
                pci_raw = h.get().pci;
                gmc = h.get().gmc();
                dsn = unsafe { nv_rs_pci_dsn(pci_raw) };
                (dma_leaked, pending_hbm) = h.get().teardown();
                stopped = true;
                poll_on = crate::uvm_r620::take_fault_poll(h.get());
                if dma_leaked {
                    s.retire_gpu(h.into_raw());
                }
            }
            dma_leaked |= s.dma_leaked.load(Ordering::Acquire);
            unsafe { nv_rs_acpi_invalidate_gpu(gpu_id) };
            if stopped && !dma_leaked {
                unsafe { crate::rmapi_node::on_ga10x_dma_quiesced(gpu_id) };
                // the pageable pages its blocks still held may go now (HMM H3); without this confirmation they
                // stay held
                // SAFETY: under the RM API node lock, as the caller holds; it takes `nv_rs_uvm_lock` itself.
                unsafe { nv_rs_uvm_hmm_gpu_quiesced(gpu_id) };
            }
            // Stop the R620 fault poll worker only after quiescence was reported (or, for a DMA leak, without
            // waiting for a worker that may still wait on an invalidation callback). Before this point the worker's
            // cancel waited on a pass that could need the mmap_lock / notifier sequence held by a callback waiting
            // for this very quiescence.
            if poll_on {
                if stopped && !dma_leaked {
                    crate::uvm_node::fault_poll_r620(false);
                } else {
                    crate::uvm_node::fault_poll_r620_abandon();
                }
            }
            if !dma_leaked && pending_hbm != 0 && !pci_raw.is_null() {
                // One final direct BAR0 retry before releasing the device; clear quarantine if verified.
                if restore(pci_raw, pending_hbm) {
                    pending_hbm = 0;
                } else {
                    ga10x_gsp::error(
                        pci_raw,
                        b"GA100 HBM baseline restore failed on teardown: hardware reset required (coeff)\0",
                        u64::from(pending_hbm),
                        0,
                        0,
                        0,
                    );
                }
            }
            let quarantine = dma_leaked || pending_hbm != 0;
            if quarantine {
                result = Err(EIO);
            }
            if gmc && stopped && !dma_leaked {
                // GSP-RM confirmed stopped after a successful boot: the next open boots it again
                gmc_rearm(gpu_id, s.dsn.load(Ordering::Relaxed));
                if !quarantine && !pci_raw.is_null() {
                    ga10x_gsp::note(
                        pci_raw,
                        b"gmc: GSP-RM stopped cleanly; the next open boots it again (gpu)\0",
                        u64::from(gpu_id),
                        0,
                        0,
                        0,
                    );
                }
            }
            let token = if removing { 0 } else { pci_raw as usize };
            s.finish_teardown(token, dsn, dma_leaked, pending_hbm);
            #[cfg(not(feature = "host"))]
            crate::uvm_interface_ffi::notify_backing_retirement();
            continue;
        }
        if s.state.load(Ordering::Acquire) == QUARANTINED
            && s.pending_hbm_baseline.load(Ordering::Acquire) != 0
            && !s.dma_leaked.load(Ordering::Acquire)
        {
            let token = s.pci_token.load(Ordering::Relaxed);
            if token != 0 {
                let pci = token as *mut c_void;
                if s.try_pending_hbm(token, 0, |pending| restore(pci, pending)) {
                    continue;
                }
                if removing {
                    s.pci_token.store(0, Ordering::Relaxed);
                }
            }
            result = Err(EIO);
        }
        if s.state.load(Ordering::Acquire) == QUARANTINED && s.dma_leaked.load(Ordering::Acquire) {
            if removing {
                s.pci_token.store(0, Ordering::Relaxed);
            }
            result = Err(EIO);
        }
    }
    result
}

/// Quarantines an active GA10x slot or freezes a booting slot until its owner returns.
/// Caller holds the RM API node lock.
#[inline(never)]
pub(crate) fn mark_suspend_teardown_skipped(gpu_id: u32) {
    for s in SLOTS.iter() {
        if s.gpu_id.load(Ordering::Acquire) != gpu_id {
            continue;
        }
        if s.state
            .compare_exchange(ACTIVE, ENDING, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            // as in `end`
            crate::uvm_r620::close(gpu_id);
            vid_area_ending(gpu_id);
            let p = s.gpu.swap(ptr::null_mut(), Ordering::AcqRel);
            // an HMM invalidation that got `p` before is done with it before it goes
            unsafe { nv_rs_uvm_gpu_unpublished(gpu_id) };
            // Drain every in-flight lock-decoupled fast semsurf pin on `gpu_id` before
            // quarantining/retiring `Ga10xGpu`.
            crate::gsp_route::unpublish_fast_semsurf_gpu(gpu_id);
            if let Some(mut h) = unsafe { Heap::from_raw(p) } {
                h.get().quarantine_skipped_teardown();
                s.retire_gpu(h.into_raw());
            }
            s.pci_token.store(0, Ordering::Relaxed);
            s.dma_leaked.store(true, Ordering::Relaxed);
            s.state.store(QUARANTINED, Ordering::Release);
            crate::gsp_route::forget_gpu(gpu_id, None);
            continue;
        }
        let st = s.state.load(Ordering::Acquire);
        if st == BOOTING {
            s.state.store(BOOTING_SUSPEND_LOST, Ordering::Release);
        }
    }
}

/// Whether `gpu_id`'s GSP-RM ended without a confirmed stop (`teardown` kept its system memory)
/// or had suspend teardown skipped while active/booting: system memory it was given may still be
/// written.
pub(crate) fn dma_quarantined(gpu_id: u32) -> bool {
    quarantine_state(gpu_id) != crate::gsp_bringup::PM_QUARANTINE_NONE
}

/// Caller holds the RM API node lock.
pub(crate) fn retry_retained_dma(gpu_id: u32) -> bool {
    let mut drained = true;
    for s in &SLOTS {
        if s.state.load(Ordering::Acquire) == QUARANTINED
            && s.gpu_id.load(Ordering::Relaxed) == gpu_id
            && s.dma_leaked.load(Ordering::Relaxed)
        {
            s.retire_gpu(s.gpu.load(Ordering::Relaxed));
            drained &= s.gpu.load(Ordering::Relaxed).is_null();
        }
    }
    drained
}

/// Reports the PM/AER quarantine state for `gpu_id`'s GA10x slot.
pub(crate) fn quarantine_state(gpu_id: u32) -> u32 {
    use crate::gsp_bringup::{
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };
    SLOTS
        .iter()
        .find_map(|s| {
            let state = s.state.load(Ordering::Acquire);
            if state == FREE || s.gpu_id.load(Ordering::Relaxed) != gpu_id {
                return None;
            }
            match state {
                BOOTING_SUSPEND_LOST => Some(PM_QUARANTINE_BOOT_IN_PROGRESS),
                _ if s.dma_leaked.load(Ordering::Relaxed) => Some(PM_QUARANTINE_PERMANENT),
                _ => None,
            }
        })
        .unwrap_or(PM_QUARANTINE_NONE)
}

pub(crate) fn any_quarantined_gpu(matches: impl Fn(u32) -> bool) -> bool {
    SLOTS.iter().any(|s| {
        let gpu = s.gpu_id.load(Ordering::Relaxed);
        dma_quarantined(gpu) && matches(gpu)
    })
}

/// Every GA10x GPU ends (module unload).
pub(crate) fn end_all() {
    for s in SLOTS.iter() {
        if s.state.load(Ordering::Acquire) == ACTIVE {
            let _ = end(s.gpu_id.load(Ordering::Relaxed), true);
        }
    }
}

pub(crate) fn status_to_errno(st: u32) -> i32 {
    if st == 0 {
        0
    } else {
        EREMOTEIO
    }
}

#[derive(Clone, Copy)]
enum ControlHeader {
    Optional,
    Required,
    PageDirectory,
}

/// Returns `true` when a staged GSP-RM RPC result is ambiguous (post-publication transport/wait
/// error or `NV_ERR_TIMEOUT` `0x65`), distinguishing pre-publication errors (`Err((_, false))`,
/// such as an already-stopped transport returning `ENODEV` before push) from post-publication
/// failures (`Err((_, true))`, including `ENODEV` if `drop_message` stops the transport in `wait`).
#[inline]
pub(crate) fn is_ga10x_ambiguous_staged(r: Result<u32, (i32, bool)>) -> bool {
    const TIMEOUT: u32 = nv_rs_core::rmapi::status::TIMEOUT.0;
    matches!(r, Ok(TIMEOUT) | Err((_, true)))
}

fn rm_control_status(res: u32, reply: &[u8]) -> Option<u32> {
    if res != 0 {
        return Some(res);
    }
    reply.get(..RM_CONTROL_HEADER_BYTES).and_then(|header| fw::rd32(header, 12).ok())
}

fn rm_control_reply(
    res: u32,
    reply: &[u8],
    cmd: u32,
    params: &mut [u8],
    header: ControlHeader,
) -> Result<(u32, bool), (i32, bool)> {
    let status = match rm_control_status(res, reply) {
        Some(status) => status,
        None => return match header {
            ControlHeader::Optional => Ok((0x40, false)),
            ControlHeader::Required | ControlHeader::PageDirectory => Err((EIO, true)),
        },
    };
    if matches!(header, ControlHeader::PageDirectory) && is_ga10x_ambiguous_staged(Ok(status)) {
        return Err((ga10x_gsp::ETIMEDOUT, true));
    }
    let len = params.len();
    let has_full_payload = len != 0 && reply.len() >= RM_CONTROL_HEADER_BYTES + len;
    let copied_back = status == 0 && has_full_payload;
    if copied_back || (has_full_payload && fw::control_copies_params_on_error(cmd, status)) {
        fw::copy(params, &reply[RM_CONTROL_HEADER_BYTES..][..len]);
    }
    Ok((status, copied_back))
}

#[cfg(test)]
fn with_test_control_gpu_in_slot<T>(
    slot_idx: usize,
    gpu_id: u32,
    gsp: &mut Ga10xGsp,
    run: impl FnOnce() -> T,
) -> T {
    let mut device = unsafe { Heap::<Ga10xGpu>::zeroed() }.unwrap();
    let mut scratch = std::vec![0; SCRATCH_BYTES];
    let gpu = device.get();
    gpu.gpu_id = gpu_id;
    gpu.gsp = gsp;
    gpu.scratch = scratch.as_mut_ptr();

    struct ActiveSlot(&'static Slot);
    impl Drop for ActiveSlot {
        fn drop(&mut self) {
            self.0.gpu.store(ptr::null_mut(), Ordering::Relaxed);
            self.0.state.store(FREE, Ordering::Release);
        }
    }
    let slot = &SLOTS[slot_idx];
    assert_eq!(slot.state.load(Ordering::Acquire), FREE);
    let _active = ActiveSlot(slot);
    slot.gpu.store(gpu, Ordering::Relaxed);
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.state.store(ACTIVE, Ordering::Release);
    run()
}

/// One slot for a flush test. `clean_stop`: teardown finished and DMA was not left running
/// (`FREE`). Otherwise the slot has left `ACTIVE` and the stop is not finished (`ENDING`).
#[cfg(test)]
pub(crate) fn set_gsp_slot_for_test(gpu_id: u32, clean_stop: bool) {
    let slot = &SLOTS[0];
    slot.gpu.store(ptr::null_mut(), Ordering::Relaxed);
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.pci_token.store(0, Ordering::Relaxed);
    slot.dsn.store(0, Ordering::Relaxed);
    slot.dma_leaked.store(false, Ordering::Relaxed);
    slot.pending_hbm_baseline.store(0, Ordering::Relaxed);
    slot.state
        .store(if clean_stop { FREE } else { ENDING }, Ordering::Release);
}

/// A slot whose teardown did not confirm that the GPU's DMA stopped.
#[cfg(test)]
pub(crate) fn set_leaked_slot_for_test(gpu_id: u32) {
    set_gsp_slot_for_test(gpu_id, false);
    SLOTS[0].dma_leaked.store(true, Ordering::Relaxed);
    SLOTS[0].state.store(QUARANTINED, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn with_test_control_gpu<T>(gpu_id: u32, gsp: &mut Ga10xGsp, run: impl FnOnce() -> T) -> T {
    let _guard = crate::gsp_bringup::test_quarantine_lock();
    with_test_control_gpu_in_slot(0, gpu_id, gsp, run)
}

#[cfg(test)]
pub(crate) fn with_two_test_control_gpus<T>(
    gpu_a: u32,
    gpu_b: u32,
    gsp: &mut Ga10xGsp,
    run: impl FnOnce() -> T,
) -> T {
    let _guard = crate::gsp_bringup::test_quarantine_lock();
    let gsp_ptr = gsp as *mut Ga10xGsp;
    with_test_control_gpu_in_slot(0, gpu_a, unsafe { &mut *gsp_ptr }, || {
        with_test_control_gpu_in_slot(1, gpu_b, unsafe { &mut *gsp_ptr }, run)
    })
}

#[cfg(test)]
pub(crate) fn reset_slots_for_test() {
    for s in SLOTS.iter() {
        s.gpu.store(ptr::null_mut(), Ordering::Relaxed);
        s.gpu_id.store(0, Ordering::Relaxed);
        s.pci_token.store(0, Ordering::Relaxed);
        s.dsn.store(0, Ordering::Relaxed);
        s.dma_leaked.store(false, Ordering::Relaxed);
        s.pending_hbm_baseline.store(0, Ordering::Relaxed);
        s.state.store(FREE, Ordering::Release);
    }
    cleanup_pending_tgp_restores_for_test();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gsp_bringup::{
        nv_rs_gpu_pm_mark_suspend_teardown_skipped, nv_rs_gpu_pm_quarantine_state,
        nv_rs_gpu_pm_suspend_cleanup, reset_native_quarantine_for_test, test_quarantine_lock,
        PM_QUARANTINE_BOOT_IN_PROGRESS, PM_QUARANTINE_NONE, PM_QUARANTINE_PERMANENT,
    };

    /// The boot step that reads the static info decides whether GR information may be shared between clients: on a
    /// chip without MIG and on one where GSP-RM says MIG is not supported, not on one that has it.
    #[test]
    fn static_info_confirms_a_gpu_without_mig_for_the_control_cache() {
        use nv_rs_core::gpu::chip_arch::BootId;
        const GR_INFO: u32 = 0x2080_1228;
        for (boot42, mig_supported, confirmed) in [
            (0x1660_00a1u32, 0u8, true), // TU106
            (0x1720_00a1, 0, true),      // GA102
            (0x1920_00a1, 0, true),      // AD102
            (0x1920_00a1, 1, true),      // the chip list wins, as in stock
            (0x1b20_00a1, 0, true),      // GB202, not supported on this board
            (0x1b20_00a1, 1, false),     // GB202
            (0x1700_00a1, 1, false),     // GA100
        ] {
            let mut reply = std::vec![0u8; fw::static_info::BYTES];
            fw::wr32(&mut reply, fw::static_info::FB_REGIONS, 1).unwrap();
            fw::wr64(&mut reply, fw::static_info::FB_REGIONS + 8 + 8, 0x3_ffff_ffff).unwrap();
            fw::wr64(&mut reply, fw::static_info::FB_LENGTH, 0x4_0000_0000).unwrap();
            reply[fw::static_info::MIG_SUPPORTED] = mig_supported;
            crate::ga10x_gsp::with_test_rm_replies(&[(function::GET_GSP_STATIC_INFO, &reply)], |gsp| {
                gsp.boot_id = BootId::from_pmc_boot(0, boot42);
                with_test_control_gpu(0x0007_0a01, gsp, || {
                    let g = get(0x0007_0a01).unwrap();
                    let info = g.static_info().unwrap();
                    assert_eq!(info.mig_supported, mig_supported != 0);
                    let mut gr = [0u8; 488];
                    fw::wr32(&mut gr, 0, 1).unwrap();
                    let key = g.rm_ctrl_cache.pre_key(0x2080, GR_INFO, &gr);
                    g.rm_ctrl_cache.note_answer(0x2080, GR_INFO, key, 0, Some(&mut gr));
                    assert_eq!(
                        g.rm_ctrl_cache.try_get_info(0x2080, GR_INFO, &mut gr, |_| None),
                        confirmed,
                        "boot42 {boot42:#x}, bIsMigSupported {mig_supported}"
                    );
                });
            });
        }
    }

    #[test]
    fn gr_header_probe_keeps_default_for_a_short_success_reply() {
        let mut reply = [0; RM_CONTROL_HEADER_BYTES - 1];
        fw::wr32(&mut reply, 8, 0x2080_0a48).unwrap();
        let mut params = [0; 8];
        assert_eq!(rm_control_reply(0, &reply, 0x2080_0a48, &mut params, ControlHeader::Optional), Ok((0x40, false)));
        assert_eq!(params, [0; 8]);
    }

    #[test]
    fn error_reply_of_a_copyout_on_error_control_reaches_the_caller() {
        let mut reply = [0u8; RM_CONTROL_HEADER_BYTES + 28];
        reply[RM_CONTROL_HEADER_BYTES..].fill(0xa5);
        let (dp_ctrl, generic) = (0x0073_1343, nv_rs_core::rmapi::status::GENERIC.0);
        let unsupported = nv_rs_core::rmapi::status::NOT_SUPPORTED.0;
        // (command, status, reply bytes, copied)
        for (cmd, st, bytes, copied) in [
            (dp_ctrl, generic, reply.len(), true),
            (dp_ctrl, generic, reply.len() - 1, false),
            (dp_ctrl, unsupported, reply.len(), false),
            (0x0073_1365, generic, reply.len(), false),
        ] {
            reply[12..16].copy_from_slice(&st.to_le_bytes());
            let mut params = [0x11u8; 28];
            assert_eq!(
                rm_control_reply(0, &reply[..bytes], cmd, &mut params, ControlHeader::Optional),
                Ok((st, false))
            );
            assert_eq!(params, [if copied { 0xa5 } else { 0x11 }; 28], "{cmd:#x} {st:#x} {bytes}");
        }
    }

    #[test]
    fn page_directory_controls_require_a_complete_status_header() {
        use crate::rmapi_node::PageDirectoryUpdate;

        let mut reply = [0; RM_CONTROL_HEADER_BYTES + 0x20];
        for (cmd, len) in [(0x0080_1813, 0x20), (0x0080_1814, 8)] {
            fw::wr32(&mut reply, 8, cmd).unwrap();
            fw::wr32(&mut reply, 12, 0x40).unwrap();
            fw::wr32(&mut reply, 16, len as u32).unwrap();
            let mut params = [0xa5; 0x20];
            let mut control = |status, bytes| {
                rm_control_reply(status, &reply[..bytes], cmd, &mut params[..len], ControlHeader::PageDirectory)
                    .map(|(st, _)| st)
            };
            for bytes in 0..RM_CONTROL_HEADER_BYTES {
                let result = control(0, bytes);
                assert_eq!(result, Err((EIO, true)), "{cmd:#x}");
                assert_eq!(PageDirectoryUpdate::from_gsp(result), PageDirectoryUpdate::Unconfirmed);
            }
            assert_eq!(control(0, RM_CONTROL_HEADER_BYTES), Ok(0x40));
            assert_eq!(control(0x40, 0), Ok(0x40));
            assert_eq!(params, [0xa5; 0x20]);
        }
    }

    #[test]
    fn page_directory_timeout_is_unconfirmed_in_transport_or_rm_status() {
        use crate::rmapi_node::PageDirectoryUpdate;

        let mut reply = [0; RM_CONTROL_HEADER_BYTES];
        let mut params = [];
        let timeout = nv_rs_core::rmapi::status::TIMEOUT.0;
        fw::wr32(&mut reply, 12, timeout).unwrap();
        for (transport_status, reply) in [(timeout, &[][..]), (0, &reply[..])] {
            let staged = rm_control_reply(transport_status, reply, 0x0080_1813, &mut params, ControlHeader::PageDirectory)
                .map(|(st, _)| st);
            assert_eq!(PageDirectoryUpdate::from_gsp(staged), PageDirectoryUpdate::Unconfirmed);
            assert_eq!(
                rm_control_reply(transport_status, reply, 0x0080_1813, &mut params, ControlHeader::Optional),
                Ok((timeout, false))
            );
        }
    }

    #[test]
    fn copy_server_reserved_pdes_timeout_is_ambiguous_via_page_directory_control() {
        let gpu_id = 0x0007_0004u32;
        let timeout = nv_rs_core::rmapi::status::TIMEOUT.0;
        let mut reply = [0u8; RM_CONTROL_HEADER_BYTES];
        fw::wr32(&mut reply, 8, 0x90f1_0106).unwrap();
        fw::wr32(&mut reply, 12, timeout).unwrap();

        let staged_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_CONTROL, &reply)],
            |gsp| {
                with_test_control_gpu(gpu_id, gsp, || {
                    let g = get(gpu_id).unwrap();
                    let mut p = [0u8; 0xb8];
                    g.rm_control_staged(0xc1e0_0004, 0x90f1_0004, 0x90f1_0106, &mut p)
                })
            },
        );
        assert_eq!(staged_res, Ok(timeout));

        let pd_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::GSP_RM_CONTROL, &reply)],
            |gsp| {
                with_test_control_gpu(gpu_id, gsp, || {
                    let g = get(gpu_id).unwrap();
                    let mut p = [0u8; 0xb8];
                    g.rm_page_directory_control(0xc1e0_0004, 0x90f1_0004, 0x90f1_0106, &mut p)
                })
            },
        );
        assert_eq!(pd_res, Err((ga10x_gsp::ETIMEDOUT, true)));
    }

    #[test]
    fn ga10x_end_propagates_quarantine_failure_and_reports_pm_quarantine() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_a = 0x0003_0001u32;
        let gpu_b = 0x0003_0002u32;

        // Clean / empty slot stops with Ok(()) and reports no quarantine.
        assert_eq!(end(gpu_a, false), Ok(()));
        assert_eq!(quarantine_state(gpu_a), PM_QUARANTINE_NONE);
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_a), PM_QUARANTINE_NONE);

        // Recorded DMA-leaked QUARANTINED slot propagates Err(EIO) from end() and suspend_cleanup,
        // and reports permanent quarantine to PM/AER resume gating.
        SLOTS[0].gpu_id.store(gpu_a, Ordering::Relaxed);
        SLOTS[0].dma_leaked.store(true, Ordering::Relaxed);
        SLOTS[0].state.store(QUARANTINED, Ordering::Release);

        assert!(dma_quarantined(gpu_a));
        assert_eq!(quarantine_state(gpu_a), PM_QUARANTINE_PERMANENT);
        assert_eq!(
            nv_rs_gpu_pm_quarantine_state(gpu_a),
            PM_QUARANTINE_PERMANENT
        );
        assert_eq!(end(gpu_a, false), Err(EIO));
        assert_eq!(nv_rs_gpu_pm_suspend_cleanup(gpu_a, false), EIO);

        // Unaffected GPU remains clean.
        assert!(!dma_quarantined(gpu_b));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_b), PM_QUARANTINE_NONE);
        assert_eq!(end(gpu_b, false), Ok(()));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_lost_suspend_freezes_boot_until_its_owner_reports_dma_state() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0003_0010u32;
        let slot = &SLOTS[1];
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        for (dma_leaked, final_state) in
            [(false, PM_QUARANTINE_NONE), (true, PM_QUARANTINE_PERMANENT)]
        {
            slot.state.store(BOOTING, Ordering::Release);
            slot.dma_leaked.store(false, Ordering::Relaxed);
            nv_rs_gpu_pm_mark_suspend_teardown_skipped(gpu_id);
            assert_eq!(slot.state.load(Ordering::Acquire), BOOTING_SUSPEND_LOST);
            assert!(!slot.boot_publishable());
            assert!(!slot.dma_leaked.load(Ordering::Relaxed));
            assert_eq!(
                nv_rs_gpu_pm_quarantine_state(gpu_id),
                PM_QUARANTINE_BOOT_IN_PROGRESS
            );

            slot.finish_teardown(0, 0, dma_leaked, 0);
            assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id), final_state);
            assert_eq!(
                slot.state.load(Ordering::Acquire) == FREE,
                final_state == PM_QUARANTINE_NONE
            );
        }

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn failed_dma_abandonment_keeps_ga10x_owner_for_retry() {
        let slot = EMPTY;
        let gpu = ptr::dangling_mut();
        slot.retire_with(gpu, |_| false);
        slot.finish_teardown(0, 0, true, 0);
        assert_eq!(slot.gpu.load(Ordering::Relaxed), gpu);

        slot.retire_with(slot.gpu.load(Ordering::Relaxed), |retained| {
            assert_eq!(retained, gpu);
            true
        });
        assert!(slot.gpu.load(Ordering::Relaxed).is_null());
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
    }

    #[test]
    fn hbm_restore_without_dsn_uses_bound_owner_until_remove() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        let slot = &SLOTS[0];
        let gpu_id = 0x0003_0030;
        let token = 1;
        let baseline = 0x0001_003c;
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.finish_teardown(token, 0, false, baseline);

        assert_eq!(
            end_with_restore(gpu_id, false, |pci, value| {
                assert_eq!((pci as usize, value), (token, baseline));
                false
            }),
            Err(EIO)
        );
        assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
        assert_eq!(
            end_with_restore(gpu_id, false, |pci, value| (pci as usize, value)
                == (token, baseline)),
            Ok(())
        );
        assert_eq!(slot.state.load(Ordering::Acquire), FREE);

        slot.finish_teardown(token, 0, false, baseline);
        assert_eq!(
            end_with_restore(gpu_id, true, |pci, value| {
                assert_eq!(pci as usize, token);
                assert_eq!(value, baseline);
                false
            }),
            Err(EIO)
        );
        assert!(slot.try_pending_hbm(token, 0, |_| unreachable!()));
        assert_eq!(slot.state.load(Ordering::Acquire), FREE);
        reset_slots_for_test();
    }

    #[test]
    fn ga10x_end_propagates_unrestored_hbm_baseline_failure() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        let gpu_id = 0x0003_0020u32;
        SLOTS[2].gpu_id.store(gpu_id, Ordering::Relaxed);
        SLOTS[2].pci_token.store(0, Ordering::Relaxed);
        SLOTS[2].dma_leaked.store(false, Ordering::Relaxed);
        SLOTS[2]
            .pending_hbm_baseline
            .store(0x0001_003c, Ordering::Relaxed);
        SLOTS[2].state.store(QUARANTINED, Ordering::Release);

        // HBM-only quarantine is not DMA-leaked, so DMA quarantine stays NONE,
        // while end() still reports Err(EIO) because baseline restore could not complete.
        assert!(!dma_quarantined(gpu_id));
        assert_eq!(nv_rs_gpu_pm_quarantine_state(gpu_id), PM_QUARANTINE_NONE);
        assert_eq!(end(gpu_id, false), Err(EIO));

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn ga10x_repeated_failed_stop_replacements_and_logical_replug_bounded() {
        let _guard = test_quarantine_lock();
        reset_native_quarantine_for_test();
        reset_slots_for_test();

        // Fill all MAX_GPUS runtime slots with distinguishable failed-stop devices (distinct gpu_id & DSN).
        for i in 0..MAX_GPUS {
            let gpu_id = 0x0004_0000u32 + (i as u32);
            let dsn = 0x1000_0000_0000_0001u64 + (i as u64);
            let slot = &SLOTS[i];
            slot.gpu_id.store(gpu_id, Ordering::Relaxed);
            slot.finish_teardown(0, dsn, true, 0);
            assert_eq!(slot.state.load(Ordering::Acquire), QUARANTINED);
            assert!(dma_quarantined(gpu_id));
            assert_eq!(quarantine_state(gpu_id), PM_QUARANTINE_PERMANENT);
            assert_eq!(end(gpu_id, true), Err(EIO));
        }

        // No free slots remain: a 9th distinguishable device is bounded by MAX_GPUS.
        assert!(SLOTS.iter().all(|s| s.state.load(Ordering::Acquire) != FREE));

        // Logical replug at an existing quarantined BDF with the same DSN remains quarantined
        // and reports permanent quarantine; a different non-quarantined BDF without free slots
        // still reports NONE for its own quarantine state.
        let replug_gpu = 0x0004_0000u32;
        assert!(SLOTS[0].same_device(0, 0x1000_0000_0000_0001u64));
        assert!(!SLOTS[0].same_device(0, 0x2000_0000_0000_0001u64));
        assert!(dma_quarantined(replug_gpu));
        assert_eq!(quarantine_state(0x0004_00ffu32), PM_QUARANTINE_NONE);

        reset_slots_for_test();
        reset_native_quarantine_for_test();
    }

    #[test]
    fn pending_tgp_restore_overflows_without_evicting_slots() {
        let _guard = test_quarantine_lock();
        reset_slots_for_test();
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), 0);
        let empty_guard = nv_rs_core::gpu::nvpcf::LaptopTgpGuard::empty();

        // Fill all MAX_GPUS static slots with 128-bit UUID keys (surviving DSN-less PCI unbind/rebind)
        // plus 2 heap overflow entries (1 UUID, 1 DSN fallback).
        for i in 0..MAX_GPUS {
            let mut uuid = [0u8; 16];
            uuid[0] = (i as u8) + 1;
            uuid[15] = 0xa5;
            assert!(reserve_pending_tgp_restore(
                PendingTgpKey::Uuid(uuid),
                (i as u8) + 1,
                100_000 + (i as u32) * 1000,
                empty_guard,
                0x1000_0000 + (i as u64),
            ));
        }
        let mut overflow_uuid = [0u8; 16];
        overflow_uuid[0] = 0x99;
        assert!(reserve_pending_tgp_restore(
            PendingTgpKey::Uuid(overflow_uuid),
            5,
            135_000,
            empty_guard,
            0x2000_0099,
        ));
        assert!(reserve_pending_tgp_restore(
            PendingTgpKey::Dsn(0x3000_0001),
            6,
            140_000,
            empty_guard,
            0x3000_0001,
        ));
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), MAX_GPUS + 2);

        // Non-teardown records do not claim Restore Pending on probe; once marked teardown_pending,
        // probe lookup requires an exact non-zero PCIe DSN match.
        assert_eq!(pending_tgp_restore_for_probe(0x2000_0099), None);

        // Persist unresolved external write metadata and verify restart peek retains it.
        let mut active_guard = nv_rs_core::gpu::nvpcf::LaptopTgpGuard::empty();
        active_guard.record_orig_limit(135_000);
        active_guard.on_apply_ok(145_000);
        sync_pending_tgp_state(
            PendingTgpKey::Uuid(overflow_uuid),
            active_guard,
            true,
            4,
            7,
            150_000,
            0,
            0x65,
            true,
        );
        assert_eq!(pending_tgp_restore_for_probe(0x2000_0099), Some(0x65));
        assert_eq!(pending_tgp_restore_for_probe(0xdead_beef), None);
        assert_eq!(pending_tgp_restore_for_probe(0), None);

        // Re-reserving an existing key is idempotent (preserves baseline and pin count).
        assert!(reserve_pending_tgp_restore(
            PendingTgpKey::Uuid(overflow_uuid),
            9,
            199_000,
            active_guard,
            0x2000_0099,
        ));
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), MAX_GPUS + 2);

        // Peeking keeps the record, external reconciliation metadata, and module pin alive until release.
        let peeked = peek_pending_tgp_restore(PendingTgpKey::Uuid(overflow_uuid)).unwrap();
        assert_eq!((peeked.eff_policy_plus_1, peeked.restore_mw), (5, 135_000));
        assert!(peeked.ext_ambiguous);
        assert_eq!((peeked.ext_policy, peeked.ext_gen, peeked.ext_mw), (4, 7, 150_000));
        assert_eq!(peeked.guard_snapshot.applied_mw(), 145_000);
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), MAX_GPUS + 2);

        release_pending_tgp_restore(PendingTgpKey::Uuid(overflow_uuid));
        assert!(peek_pending_tgp_restore(PendingTgpKey::Uuid(overflow_uuid)).is_none());
        assert_eq!(pending_tgp_restore_for_probe(0x2000_0099), None);
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), MAX_GPUS + 1);
        release_pending_tgp_restore(PendingTgpKey::Dsn(0x3000_0001));
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), MAX_GPUS);

        // DSN-less UUID entry never matches a zero-DSN probe (prevents false attribution on a
        // different DSN-less replacement GPU at the same BDF).
        let mut dsnless_uuid = [0u8; 16];
        dsnless_uuid[0] = 0xaa;
        assert!(reserve_pending_tgp_restore(
            PendingTgpKey::Uuid(dsnless_uuid),
            3,
            120_000,
            empty_guard,
            0,
        ));
        sync_pending_tgp_state(
            PendingTgpKey::Uuid(dsnless_uuid),
            empty_guard,
            false,
            0,
            0,
            0,
            0,
            0x40,
            true,
        );
        assert_eq!(pending_tgp_restore_for_probe(0), None);
        assert_eq!(pending_tgp_restore_for_probe(0x1234), None);
        release_pending_tgp_restore(PendingTgpKey::Uuid(dsnless_uuid));

        // Every one of the MAX_GPUS static slots survived without eviction.
        for i in 0..MAX_GPUS {
            let mut uuid = [0u8; 16];
            uuid[0] = (i as u8) + 1;
            uuid[15] = 0xa5;
            let e = peek_pending_tgp_restore(PendingTgpKey::Uuid(uuid)).unwrap();
            assert_eq!(
                (e.eff_policy_plus_1, e.restore_mw),
                ((i as u8) + 1, 100_000 + (i as u32) * 1000)
            );
            assert!(!e.ext_ambiguous);
            release_pending_tgp_restore(PendingTgpKey::Uuid(uuid));
        }
        assert_eq!(TEST_TGP_MODULE_PINS.load(Ordering::Acquire), 0);
        assert!(PENDING_TGP_OVERFLOW.load(Ordering::Acquire).is_null());

        reset_slots_for_test();
    }

    #[test]
    fn rm_dup_object_rejects_short_success_reply() {
        let gpu_id = 0x0007_0101u32;
        let client = 0xc1e0_0101u32;
        // rpc_result = 0 with fewer payload bytes than the 28-byte DUP_OBJECT reply: the RM
        // status field would otherwise be read from the zeroed request scratch and look like Ok(0).
        let short = [0u8; 12];
        let dup_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::DUP_OBJECT, &short)],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.rm_dup_object(client, client, 0, client, 0x1234, 0)
                })
            },
        );
        assert_eq!(dup_res, Err(EIO));
    }

    #[test]
    fn rm_dup_object_reads_status_from_complete_reply() {
        let gpu_id = 0x0007_0102u32;
        let client = 0xc1e0_0102u32;
        let mut dup_reply = [0u8; DUP_OBJECT_PAYLOAD_BYTES];
        fw::wr32(&mut dup_reply, 24, 0x57).unwrap();
        let dup_res = crate::ga10x_gsp::with_test_rm_replies(
            &[(fw::function::DUP_OBJECT, &dup_reply)],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.rm_dup_object(client, client, 0, client, 0x1234, 0)
                })
            },
        );
        assert_eq!(dup_res, Ok(0x57));
    }

}
