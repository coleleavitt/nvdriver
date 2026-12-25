//! The replayable fault buffer of a GA10x/AD10x GPU run by GSP-RM, registered and serviced through master's pure
//! `nv_rs_core::uvm::r620_service` (managed plan stage S3 step b, cancel-only): the kernel side supplies the memory,
//! the GET/PUT registers and packets, the pushes on the UVM kernel channel (`uvm_kchan`) and the lock.
//!
//! Stock (615.71.09 and 620.85.02): CPU-RM's `kgmmuFaultBufferReplayableAllocate_IMPL` / `..Destroy_IMPL`
//! (kern_gmmu.c), reached from the MMU_FAULT_BUFFER object UVM allocates (`nvGpuOpsInitFaultInfo`); UVM's bottom
//! half `uvm_parent_gpu_service_replayable_faults` (uvm_gpu_replayable_faults.c) with its replays and cancels pushed
//! on a MEMOPS channel (`uvm_hal_turing_replay_faults` / `cancel_faults_global` / `cancel_faults_va`,
//! uvm_turing_host.c). The model's own deviations are its own (`r620_service`).
//!
//! Where this differs from stock, on purpose:
//! - The buffer is registered once GSP-RM is up and the UVM kernel channel is ready, not when a UVM client first
//!   retains the GPU; it goes before GSP-RM does.
//! - The service lock is `nv_rs_uvm_r620_fault_mutex` (`uvm_node.c`, the core's `Lock::FaultService`; stock's ISR
//!   lock, `UVM_LOCK_ORDER_ISR`), one mutex for all GPUs where stock has one per GPU. What the servicer needs of a
//!   GPU is published in a [`Slot`] under it once the buffer is registered, and withdrawn under it before the buffer
//!   is unregistered, so the pass needs no GPU object and no RM API node lock: the fault poll worker (`uvm_node.c`)
//!   runs it after dropping that lock, and its pushes take only the UVM kernel channel's producer mutex. A GPU whose
//!   channel has USERD in video memory is the exception: its pushes write GP_PUT through the BAR0 window, so its pass
//!   runs in the worker's part under the RM API node lock. Until HMM's own lock (#2071 step 2c), a GPU in mode 3 is
//!   passed only with `nv_rs_uvm_lock` held as well (tried by the worker, which skips that GPU this round
//!   otherwise). No RPC is made under the mutex: the buffer is registered before it is published and unregistered
//!   after it is withdrawn, both under the RM API node lock (stock divergence SD-175). Faults are polled, not taken
//!   from the replayable-fault interrupt.
//! - The instance table holds every channel UVM registered on a GPU with a registered buffer
//!   ([`channel_retained`]); a fault of one is cancelled in its VA space (`cancel_fault_precise_va`), any other
//!   globally by its instance block, as stock does for a fault of a channel it does not know
//!   (`push_cancel_on_gpu_global`). A channel leaves when UVM releases it or when RM frees it first (nvidia_rs keeps
//!   no RM reference for UVM's retain), and the buffer is flushed then for a GR channel, before its instance block can
//!   be another channel's (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2068); a GPU VA space's channels
//!   leave with its page tree.
//!
//! Off by default (`uvm_r620_faults=0`); 2 registers and services cancel-only; 3 also offers each non-fatal fault to
//! the driver, which services pageable (HMM) addresses only ([`crate::uvm_node::r620_hmm_fault`], H3b), managed ranges
//! staying mapped eagerly; 1 is not implemented here (treated as 0, noted). Needs `uvm_kchan=1`.

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};

use crate::ga10x::{Ga10xGpu, MAX_GPUS};
use crate::ga10x_gsp::{self, Heap, Regs, ENOMEM, EOPNOTSUPP};
use crate::ga10x_kchan::{
    nv_rs_rmapi_os_abandon_pages, nv_rs_rmapi_os_alloc_pages, nv_rs_rmapi_os_free_pages,
    nv_rs_rmapi_os_kernel_address, nv_rs_rmapi_os_kernel_map, nv_rs_rmapi_os_mem_pin_atomic,
    nv_rs_rmapi_os_mem_unpin_atomic, nv_rs_rmapi_os_page_dma,
};
use crate::ga10x_mem::Ga10xMem;
use nv_rs_core::gpu::kchan::MEMORY_CACHED;
use nv_rs_core::gpu::uvm_push;
use nv_rs_core::uvm::r620_faults::{
    self as rf, FaultHw, GmmuStaticInfo, ENTRY_BYTES, VF_FAULT_BUFFER_GET, VF_FAULT_BUFFER_PUT,
    VF_PAGE_FAULT_CTRL,
};
use nv_rs_core::uvm::r620_service::{
    self as rs, BufferIo, CancelVaMode, Event, InstanceTable, Lock, Phys, PhysAperture,
    RegisterFail, Replay, ServiceIo, ServiceLock, ServiceState, Unregistered, Work,
};

unsafe extern "C" {
    fn nv_rs_uvm_r620_faults_param() -> u32;
    fn nv_rs_uvm_r620_fault_lock();
    fn nv_rs_uvm_r620_fault_unlock();
}

/// The servicer's state, its batch and the GPU's instance table, on the heap (all large). Valid all-zero.
pub(crate) struct Service {
    st: ServiceState,
    work: Work,
    table: InstanceTable,
}

/// One GPU's buffer, changed under the RM API node lock. Valid all-zero (none). What the servicer reads of it is
/// published in the GPU's [`Slot`].
pub(crate) struct UvmR620 {
    /// GSP-RM may write into the buffer: registered, or the UNREGISTER was not confirmed.
    gsp_holds: bool,
    /// A registration failed in this GSP-RM session: not tried again.
    failed: bool,
    /// The pages (`nv_rs_rmapi_os_*` token), their CPU mapping and size.
    token: u64,
    cpu: *mut u32,
    bytes: u32,
    /// `fault_poll_r620(true)` was called for this GPU and its matching stop is still owed. The stop is deferred
    /// past GPU quiescence in `ga10x::end` so the last poll's `cancel_delayed_work_sync` cannot wait for a fault
    /// worker blocked on the CPU invalidation callback that is itself waiting for that quiescence.
    poll_on: bool,
}

/// `nv_rs_uvm_r620_fault_mutex` (`uvm_node.c`, `Lock::FaultService`) for as long as this lives: the only way to a
/// [`Slot`]'s state and the servicer's [`ServiceLock`].
struct FaultService;

impl FaultService {
    fn lock() -> Self {
        // SAFETY: no arguments; a plain mutex. It ranks below the RM API node lock and `nv_rs_uvm_lock` and above the
        // UVM kernel channel's producer mutex (`nv_rs_core::uvm::lock_order`); nothing waits for the fault poll
        // worker while holding it.
        unsafe { nv_rs_uvm_r620_fault_lock() };
        Self
    }

    fn token(&self) -> ServiceLock {
        ServiceLock::taken()
    }
}

impl Drop for FaultService {
    fn drop(&mut self) {
        // SAFETY: this token was made by `lock`, so the mutex is held here.
        unsafe { nv_rs_uvm_r620_fault_unlock() };
    }
}

/// What the servicer needs of one GPU, copied from it when its buffer is registered ([`link`]).
struct SlotState {
    /// For the klog; BAR0, for GET/PUT and the prefetch control.
    pci: *mut c_void,
    regs: Regs,
    /// The buffer's CPU mapping and size.
    cpu: *mut u32,
    bytes: u32,
    svc: *mut Service,
    /// An MMU v3 GPU: no push (`uvm_kchan::push_wait`).
    v3: bool,
    /// The UVM kernel channel's USERD is in video memory (`uvm_kchan::userd_in_video`): pushes need the GPU's memory.
    userd_vram: bool,
    /// The GPU's teardown has begun ([`close`]): no pass takes it any more, though the buffer stays published until
    /// [`unlink`] or [`abandon`] withdraws it.
    closed: bool,
}

impl SlotState {
    const NONE: Self = Self {
        pci: ptr::null_mut(),
        regs: Regs(ptr::null_mut()),
        cpu: ptr::null_mut(),
        bytes: 0,
        svc: ptr::null_mut(),
        v3: false,
        userd_vram: false,
        closed: false,
    };
}

/// One GPU's published buffer. `used` and `gpu_id` name the GPU and are set only under the fault service mutex;
/// `hmm` (counted in [`HMM_SERVICERS`]: mode 3 services pageable faults on this GPU, H3d) is cleared without it as
/// well ([`kchan_broken`]). All three may be read without it. `st` is read and written only under it.
pub(crate) struct Slot {
    used: AtomicBool,
    gpu_id: AtomicU32,
    hmm: AtomicBool,
    st: UnsafeCell<SlotState>,
}

// SAFETY: `st` is reached only under the fault service mutex (`FaultService`), the other fields are atomics; the raw
// pointers in `st` name the GPU's BAR0, the buffer's mapping and the servicer's state, which stay valid while the slot
// is used (`retire` clears it under the mutex before the buffer is unregistered or the GPU goes).
unsafe impl Sync for Slot {}

const EMPTY_SLOT: Slot = Slot {
    used: AtomicBool::new(false),
    gpu_id: AtomicU32::new(0),
    hmm: AtomicBool::new(false),
    st: UnsafeCell::new(SlotState::NONE),
};

static SLOTS: [Slot; MAX_GPUS] = [EMPTY_SLOT; MAX_GPUS];

/// The slot of `gpu_id`, if its buffer is published.
fn slot_of(gpu_id: u32) -> Option<&'static Slot> {
    SLOTS
        .iter()
        .find(|s| s.used.load(Ordering::Acquire) && s.gpu_id.load(Ordering::Relaxed) == gpu_id)
}

/// Whether the fault poll worker may service `gpu_id`.
pub(crate) fn published(gpu_id: u32) -> bool {
    slot_of(gpu_id).is_some()
}

/// A free slot claimed for `gpu_id`. The caller holds the fault service mutex and checked that the GPU has none.
fn claim(_l: &FaultService, gpu_id: u32) -> Option<&'static Slot> {
    let slot = SLOTS.iter().find(|s| !s.used.load(Ordering::Relaxed))?;
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.used.store(true, Ordering::Release);
    Some(slot)
}

/// The state of `slot`, for as long as the caller holds the fault service mutex (one borrow at a time).
#[allow(clippy::mut_from_ref)]
fn state<'l>(_l: &'l FaultService, slot: &'static Slot) -> &'l mut SlotState {
    // SAFETY: `st` is reached only under the fault service mutex, which `_l` proves held for `'l`; the callers take
    // one borrow of a slot's state at a time.
    unsafe { &mut *slot.st.get() }
}

/// The GPU's pageable-fault service on ([`HMM_SERVICERS`]); idempotent.
fn hmm_on(slot: &Slot) {
    if !slot.hmm.swap(true, Ordering::AcqRel) {
        HMM_SERVICERS.fetch_add(1, Ordering::AcqRel);
    }
}

/// The GPU's pageable-fault service off ([`HMM_SERVICERS`]); idempotent.
fn hmm_off(slot: &Slot) {
    if slot.hmm.swap(false, Ordering::AcqRel) {
        HMM_SERVICERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// `slot` withdrawn: no pass reaches the GPU's buffer or servicer after the mutex is dropped. Returns the servicer,
/// which the caller frees.
fn retire(l: &FaultService, slot: &'static Slot) -> *mut Service {
    hmm_off(slot);
    let st = state(l, slot);
    let svc = st.svc;
    *st = SlotState::NONE;
    slot.used.store(false, Ordering::Release);
    svc
}

/// GPUs whose replayable buffer is registered in mode 3 and whose TLB invalidate needs no GSP-RM RPC (the HMM
/// invalidation callback issues one without the RM API lock): pageable memory access is on while any is (H3d).
static HMM_SERVICERS: AtomicU32 = AtomicU32::new(0);

/// Whether the GPU `gpu_id` services faults on pageable addresses (counted in [`HMM_SERVICERS`]).
pub(crate) fn gpu_hmm(gpu_id: u32) -> bool {
    slot_of(gpu_id).is_some_and(|s| s.hmm.load(Ordering::Acquire))
}

/// The GPU's UVM kernel channel can no longer push (`uvm_kchan::push_on` cleared `ready`): withdraw its pageable-fault
/// service from HMM at once. Without this `hmm_ready()` and the GPU's cached `GpuProperties::pageable_faults` would
/// keep saying pageable access is enabled while the pass skips the GPU and no fault is served. Pages the HMM blocks
/// retain stay referenced and DMA-mapped until their trees go or the GPU's teardown confirms its DMA stopped; no
/// mapping is released here. Idempotent, and lock-free: a push of the pass itself may report it.
pub(crate) fn kchan_broken(gpu_id: u32) {
    if let Some(slot) = slot_of(gpu_id) {
        hmm_off(slot);
    }
}

/// Whether a GPU services faults on pageable addresses ([`HMM_SERVICERS`]).
pub(crate) fn hmm_ready() -> bool {
    HMM_SERVICERS.load(Ordering::Acquire) != 0
}

/// `BufferIo` on a GPU: its internal controls and the buffer's pages.
struct Buffer<'a> {
    g: &'a mut Ga10xGpu,
}

impl BufferIo for Buffer<'_> {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        // only GSP-RM's own status is a refusal that frees the pages: a reply without its control header or
        // NV_ERR_TIMEOUT comes back as an errno, `RegisterFail::NoAnswer`, and the pages stay
        self.g.internal_control_answered(cmd, params)
    }

    fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
        let r = &mut self.g.uvm_r620;
        let mut token = 0u64;
        let bytes = u64::from(pages) << 12;
        // SAFETY: `token` is a live, writable `u64` for the call, the only pointer passed; the allocator writes it
        // only on success.
        if unsafe {
            nv_rs_rmapi_os_alloc_pages(u64::from(pages), 0x1000, false, MEMORY_CACHED, &mut token)
        } != 0
        {
            return Err(ENOMEM);
        }
        r.token = token;
        // SAFETY: plain values; `token` is the allocation just made and `bytes` its size, which the call checks against
        // the allocation (an unknown token or a larger size is refused).
        let cpu = if unsafe { nv_rs_rmapi_os_kernel_map(token, bytes) } == 0 {
            // SAFETY: looks the token up under the allocator's lock and returns its kernel mapping, NULL without one.
            (unsafe { nv_rs_rmapi_os_kernel_address(token) }) as *mut u32
        } else {
            ptr::null_mut()
        };
        if cpu.is_null() {
            self.free_pages();
            return Err(ENOMEM);
        }
        // The packets are read and their VALID bits cleared straight through the kernel mapping, with no DMA sync
        // between CPU and GPU, so the pages must stay coherent with every GPU mapping of them, as the UVM kernel
        // channel's buffer (`ga10x_kchan`): pinned before the first DMA mapping (`page_dma`, the registration's PTEs),
        // a bounced or non-coherent mapping is then refused and the registration fails with the pages freed. The pin
        // goes with the pages (`nv_rs_rmapi_alloc_destroy`).
        // SAFETY: plain values; the range `[0, bytes)` is the whole allocation `token` names.
        if unsafe { nv_rs_rmapi_os_mem_pin_atomic(self.g.gpu_id, token, 0, bytes) } != 0 {
            self.free_pages();
            return Err(EOPNOTSUPP);
        }
        // `kgmmuFaultBufferAlloc` zeroes the buffer: no entry is valid before the GPU writes one
        for i in 0..(bytes / 4) as usize {
            // SAFETY: `cpu` is the non-null, page-aligned kernel mapping of the whole `bytes`-long allocation, so word
            // `i < bytes / 4` is in bounds and aligned; volatile because the GPU writes the same memory.
            unsafe { ptr::write_volatile(cpu.add(i), 0) };
        }
        let r = &mut self.g.uvm_r620;
        r.cpu = cpu;
        r.bytes = bytes as u32;
        Ok(())
    }

    fn page_dma(&mut self, index: u32) -> Option<u64> {
        let mut dma = 0u64;
        // SAFETY: `dma` is a live, writable `u64` for the call; the token is this buffer's allocation (0 or an
        // out-of-range page index is refused by the call).
        let st = unsafe {
            nv_rs_rmapi_os_page_dma(
                self.g.gpu_id,
                self.g.uvm_r620.token,
                u64::from(index),
                &mut dma,
            )
        };
        (st == 0).then_some(dma)
    }

    fn free_pages(&mut self) {
        let r = &mut self.g.uvm_r620;
        if r.token != 0 {
            // SAFETY: a non-zero `r.token` is the allocation this buffer owns; it and the mapping `r.cpu` into it are
            // cleared right below, so neither is used after the free.
            unsafe { nv_rs_rmapi_os_free_pages(r.token) };
        }
        (r.token, r.cpu, r.bytes) = (0, ptr::null_mut(), 0);
    }
}

/// The servicer's view of a GPU, from its published [`Slot`]: GET/PUT through the VF window, the packets in the CPU
/// mapping, the pushes on the UVM kernel channel.
struct Hw<'a> {
    s: &'a SlotState,
    gpu_id: u32,
    /// The GPU's memory, when the caller holds the RM API node lock: a channel with USERD in video memory pushes
    /// only with it.
    vram: Option<&'a Ga10xMem>,
    /// `relax` steps left in this pass.
    spins: u32,
}

impl<'a> Hw<'a> {
    fn new(s: &'a SlotState, gpu_id: u32, vram: Option<&'a Ga10xMem>) -> Self {
        Self {
            s,
            gpu_id,
            vram,
            spins: SPIN_BUDGET,
        }
    }
}

/// How many `relax` steps (1 µs each) one pass may spend waiting for an entry's VALID bit.
const SPIN_BUDGET: u32 = 1000;

impl Hw<'_> {
    fn word(&self, index: u32, w: u32) -> *mut u32 {
        let r = self.s;
        let at = (index * (ENTRY_BYTES / 4) + w) as usize;
        if r.cpu.is_null() || (at + 1) * 4 > r.bytes as usize {
            return ptr::null_mut();
        }
        // SAFETY: `r.cpu` is the non-null mapping of `r.bytes` bytes, and word `at` ends within it (checked above).
        unsafe { r.cpu.add(at) }
    }

    fn push(
        &mut self,
        f: impl FnOnce(&mut uvm_push::Push<crate::uvm_kchan::Slot<'_>>) -> uvm_push::Result<()>,
    ) -> Result<(), i32> {
        if self.s.v3 {
            return Err(EOPNOTSUPP);
        }
        crate::uvm_kchan::push_on(self.gpu_id, self.vram, f)
    }
}

const fn push_phys(p: Phys) -> uvm_push::Phys {
    uvm_push::Phys {
        address: p.address,
        aperture: match p.aperture {
            PhysAperture::Vid => uvm_push::Aperture::Vid,
            PhysAperture::Sys => uvm_push::Aperture::Sys,
        },
    }
}

impl FaultHw for Hw<'_> {
    fn read_put(&mut self) -> u32 {
        self.s.regs.rd(VF_FAULT_BUFFER_PUT)
    }

    fn read_get(&mut self) -> u32 {
        self.s.regs.rd(VF_FAULT_BUFFER_GET)
    }

    fn write_get(&mut self, raw: u32) {
        self.s.regs.wr(VF_FAULT_BUFFER_GET, raw);
    }

    fn entry_is_valid(&mut self, index: u32) -> bool {
        let p = self.word(index, 7);
        // SAFETY: `word` returns null or an in-bounds, aligned word of the live buffer mapping; volatile because the
        // GPU writes the packets.
        let valid = !p.is_null() && unsafe { ptr::read_volatile(p) } & (1 << 31) != 0;
        // `smp_mb__after_atomic`: the packet is read after its VALID bit
        fence(Ordering::Acquire);
        valid
    }

    fn read_entry(&mut self, index: u32) -> [u32; 8] {
        let mut w = [0u32; 8];
        for (i, v) in w.iter_mut().enumerate() {
            let p = self.word(index, i as u32);
            if !p.is_null() {
                // SAFETY: a non-null `word` result is an in-bounds, aligned word of the live buffer mapping.
                *v = unsafe { ptr::read_volatile(p) };
            }
        }
        w
    }

    fn clear_valid(&mut self, index: u32) {
        let p = self.word(index, 7);
        if !p.is_null() {
            // SAFETY: a non-null `word` result is an in-bounds, aligned word of the live buffer mapping.
            unsafe { ptr::write_volatile(p, ptr::read_volatile(p) & !(1 << 31)) };
        }
    }

    fn relax(&mut self) -> bool {
        if self.spins == 0 {
            return false;
        }
        self.spins -= 1;
        ga10x_gsp::busy_us(1);
        true
    }
}

impl ServiceIo for Hw<'_> {
    // the pass runs under the fault service mutex; inside it takes only the UVM kernel channel's producer mutex, once
    // per push (`uvm_kchan::push_on`)
    const TAKES: &'static [Lock] = &[Lock::Producer];

    fn cancel_global(&mut self, instance: Phys) -> Result<(), i32> {
        self.push(|p| p.cancel_faults_global(push_phys(instance)))
    }

    fn cancel_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<(), i32> {
        let mode = match mode {
            CancelVaMode::All => uvm_push::CancelVaMode::All,
            CancelVaMode::WriteAndAtomic => uvm_push::CancelVaMode::WriteAndAtomic,
        };
        self.push(|p| p.cancel_faults_va(push_phys(pdb), fault_address, mmu_engine_id, mode))
    }

    fn replay(&mut self, replay: Replay) -> Result<(), i32> {
        let replay = match replay {
            Replay::Start => uvm_push::Replay::Start,
            Replay::StartAckAll => uvm_push::Replay::StartAckAll,
        };
        self.push(|p| p.replay_faults(replay))
    }

    fn read_prefetch_ctrl(&mut self) -> Option<u32> {
        self.s.regs.try_rd(VF_PAGE_FAULT_CTRL).ok()
    }

    fn write_prefetch_ctrl(&mut self, value: u32) -> bool {
        self.s.regs.try_wr(VF_PAGE_FAULT_CTRL, value).is_ok()
    }

    fn now_ns(&mut self) -> u64 {
        ga10x_gsp::now_ns()
    }

    /// Mode 3 for pageable addresses only (HMM H3b): [`crate::uvm_node::r620_hmm_fault`]. Managed ranges stay mapped
    /// eagerly, so nothing else is serviced here.
    fn service_fault(&mut self, pdb: u64, f: &rf::Fault) -> rs::Serviced {
        // SAFETY: only a mode 3 servicer (`ServiceState::servicing`) offers a fault, and `poll` passes such a GPU only
        // when its caller holds `nv_rs_uvm_lock` (`uvm_held`); no other entry point here services faults.
        unsafe { crate::uvm_node::r620_hmm_fault(self.gpu_id, pdb, f.fault_address, f.access) }
    }

    /// A cancel is logged only with `gsp_route_trace`, with the fault it was issued for (one line for a global cancel
    /// that covers several faults of an unknown instance block): stock nvidia-uvm prints nothing per cancel (its
    /// cancel path, uvm_gpu_replayable_faults.c, logs only a failed push or wait), and a program faulting in a loop
    /// would otherwise fill the kernel log with fault addresses at info level.
    fn event(&mut self, e: Event<'_>) {
        if let Event::Cancelled(f, how) = e {
            if !crate::gsp_route::route_trace() {
                return;
            }
            let (kind, at) = match how {
                rs::Cancel::Global(_) => (0, f.inst_ptr),
                rs::Cancel::Va(pdb) => (1, pdb),
            };
            ga10x_gsp::note(
                self.s.pci,
                b"uvm r620: fault cancelled (va, kind 0 global 1 va, instance or pdb, type)\0",
                f.fault_address,
                kind,
                at,
                f.fault_type as u64,
            );
        }
    }
}

fn mode() -> u32 {
    // SAFETY: no arguments; returns the `uvm_r620_faults` module parameter (ga10x_adapter.c).
    rf::faults_mode(unsafe { nv_rs_uvm_r620_faults_param() })
}

/// Registers the GPU's replayable buffer once GSP-RM is up and the UVM kernel channel is ready
/// (`uvm_r620_faults=2`), then starts the poll worker. Failures are logged; the GPU then services no fault.
#[inline(never)]
pub(crate) fn link(g: &mut Ga10xGpu) {
    let m = mode();
    if m < 2 {
        return;
    }
    let r = &g.uvm_r620;
    if r.gsp_holds || r.failed {
        return;
    }
    if !crate::uvm_kchan::ready(g) {
        g.uvm_r620.failed = true;
        ga10x_gsp::note(
            g.pci,
            b"uvm r620: no UVM kernel channel (uvm_kchan=1 needed): not registered\0",
            0,
            0,
            0,
            0,
        );
        return;
    }
    let mut info = [0u8; rf::GMMU_GET_STATIC_INFO_PARAMS];
    let geo = match g.internal_control_status(rf::GMMU_GET_STATIC_INFO_CMD, &mut info) {
        Ok(0) => GmmuStaticInfo::decode(&info).map(|i| i.replayable()),
        _ => None,
    };
    let Some(Ok(geo)) = geo else {
        g.uvm_r620.failed = true;
        ga10x_gsp::error(
            g.pci,
            b"uvm r620: no registrable fault buffer size (bytes)\0",
            u64::from(GmmuStaticInfo::decode(&info).map_or(0, |i| i.replayable_size)),
            0,
            0,
            0,
        );
        return;
    };
    // SAFETY: ServiceState and Work are valid all-zero (r620_service).
    let Some(svc) = (unsafe { Heap::<Service>::zeroed() }) else {
        g.uvm_r620.failed = true;
        return;
    };
    let Ok(mut params) = ga10x_gsp::Bytes::zeroed(rf::GMMU_REGISTER_FAULT_BUFFER_PARAMS) else {
        g.uvm_r620.failed = true;
        return;
    };
    let r = rs::register(&mut Buffer { g }, &geo, params.get());
    match r {
        Ok(()) => {}
        Err(e) => {
            let (code, v) = match e {
                RegisterFail::Alloc(e) => (1, e as u64),
                RegisterFail::TooManyPages(n) => (2, u64::from(n)),
                RegisterFail::Dma(i) => (3, u64::from(i)),
                RegisterFail::Params => (4, 0),
                RegisterFail::Status(s) => (5, u64::from(s)),
                // no answer: GSP-RM may hold the pages, they stay until it is stopped (stock frees them, stock
                // divergence SD-174)
                RegisterFail::NoAnswer(e) => {
                    g.uvm_r620.gsp_holds = true;
                    (6, e as u64)
                }
            };
            g.uvm_r620.failed = true;
            ga10x_gsp::error(
                g.pci,
                b"uvm r620: REGISTER_FAULT_BUFFER failed (kind, value)\0",
                code,
                v,
                0,
                0,
            );
            return;
        }
    }
    let svc = svc.into_raw();
    let mut ctx = rs::decode_ctx(0, 0, 48);
    // the release's `is_fatal` rule; without a driver profile (580.178.04) it is 615's: a fatal type is fatal on a
    // prefetch too (580 uvm_gpu_replayable_faults.c:922)
    ctx.prefetch_fatal = nv_rs_core::profile::active().is_none_or(|p| p.uvm_faults.prefetch_fatal);
    // SAFETY: `svc` came from `into_raw` of the live `Heap<Service>` above and is not yet published (`r.svc`), so this
    // is its only user.
    unsafe { (*svc).st = ServiceState::new(geo.max_faults, ctx) };
    // mode 3 offers each non-fatal fault to `Hw::service_fault`, which services pageable addresses only (HMM H3b);
    // every other fault is handled as in mode 2
    // the GH100/GB100/GB102 flush is a GSP-RM control, which the HMM invalidation callback cannot send: such a GPU
    // keeps mode 2's cancel-only service and gets no HMM mapping, whatever another GPU enables
    let hmm = m == 3 && g.mem.flush_mode != nv_rs_core::gpu::ga10x_gsp::SysmembarFlush::GspControl;
    // SAFETY: as above, `svc` is not yet published.
    unsafe { (*svc).st.servicing = hmm };
    g.uvm_r620.gsp_holds = true;
    let userd_vram = crate::uvm_kchan::userd_in_video(g.gpu_id);
    // published under the fault service mutex, after the registration's RPC (none is made under it)
    let started = {
        let lock = FaultService::lock();
        let Some(slot) = slot_of(g.gpu_id).map_or_else(|| claim(&lock, g.gpu_id), |_| None) else {
            drop(lock);
            // SAFETY: `svc` came from `into_raw` above and was never published.
            drop(unsafe { Heap::from_raw(svc) });
            // the buffer stays registered (`gsp_holds`) and goes at `unlink` as usual; no fault is serviced
            ga10x_gsp::error(
                g.pci,
                b"uvm r620: no free service slot: not serviced\0",
                0,
                0,
                0,
                0,
            );
            return;
        };
        let st = state(&lock, slot);
        *st = SlotState {
            pci: g.pci,
            regs: g.mem.regs,
            cpu: g.uvm_r620.cpu,
            bytes: g.uvm_r620.bytes,
            svc,
            v3: g.mem.v3,
            userd_vram,
            closed: false,
        };
        if hmm {
            hmm_on(slot);
        }
        rs::start(
            &mut Hw::new(st, g.gpu_id, Some(&g.mem)),
            &lock.token(),
            // SAFETY: `svc` is the slot's live `Service`, a heap allocation of its own, reached only under the fault
            // service mutex held here.
            unsafe { &mut (*svc).st },
        )
    };
    ga10x_gsp::note(
        g.pci,
        b"uvm r620: replayable buffer registered (bytes, faults, prefetch on)\0",
        u64::from(geo.size),
        u64::from(geo.max_faults),
        u64::from(started),
        0,
    );
    crate::uvm_node::fault_poll_r620(true);
    g.uvm_r620.poll_on = true;
}

/// Take ownership of this GPU's outstanding `fault_poll_r620(true)` registration, if any, clearing `poll_on` so
/// `uvm_r620::abandon` (called by retirement on a DMA-leaked teardown) cannot consume it a second time.
pub(crate) fn take_fault_poll(g: &mut Ga10xGpu) -> bool {
    let on = g.uvm_r620.poll_on;
    g.uvm_r620.poll_on = false;
    on
}

/// One pass on every GPU with a published buffer whose UVM kernel channel has USERD in video memory (`vram`) or not:
/// the first need the GPU's memory for their pushes, so their caller holds the RM API node lock
/// ([`poll_under_rm_lock`]); the others are passed without it ([`poll_without_rm_lock`]). `uvm_held`: the caller holds
/// `nv_rs_uvm_lock`, which a mode 3 servicer needs for its faults (`Hw::service_fault`); without it such a GPU is left
/// for a later pass. Returns the entries fetched.
fn poll(vram: bool, uvm_held: bool) -> u32 {
    let lock = FaultService::lock();
    let mut fetched = 0u32;
    for slot in SLOTS.iter().filter(|s| s.used.load(Ordering::Acquire)) {
        let gpu_id = slot.gpu_id.load(Ordering::Relaxed);
        let st = state(&lock, slot);
        if !takes_pass(st, vram) {
            continue;
        }
        // defensive: `push_on` revokes at once when it breaks the channel; a GPU disabled another way must not keep
        // advertising pageable faults
        if !crate::uvm_kchan::ready_gpu(gpu_id) {
            hmm_off(slot);
            continue;
        }
        // SAFETY: a published slot's `svc` is its live `Service`, a heap allocation of its own, reached only under the
        // fault service mutex held here; `retire` takes it out under the same mutex before it is freed.
        let svc = unsafe { &mut *st.svc };
        if svc.st.servicing && !uvm_held {
            continue;
        }
        // the RM API node lock is held with `vram` (`poll_under_rm_lock`), under which the GPU is looked up
        let g = if vram {
            match crate::ga10x::get(gpu_id) {
                Some(g) => Some(g),
                None => continue,
            }
        } else {
            None
        };
        let st: &SlotState = st;
        let pass = rs::service_pass(
            &mut Hw::new(st, gpu_id, g.as_ref().map(|g| &g.mem)),
            &lock.token(),
            &mut svc.st,
            &mut svc.work,
            svc.table.entries(),
        );
        fetched = fetched.saturating_add(pass.fetched);
        if let Err(e) = pass.result {
            service_error(
                st.pci,
                b"uvm r620: service pass ended early (kind 1 push 2 spin, errno)\0",
                e,
            );
        }
    }
    fetched
}

/// Whether [`poll`] with `vram` passes the GPU of `st`: a servicer, not yet closed for teardown, and USERD where
/// `vram` says.
fn takes_pass(st: &SlotState, vram: bool) -> bool {
    !st.svc.is_null() && !st.closed && st.userd_vram == vram
}

/// The GPU `gpu_id` leaves the fault service: a pass in progress ends before, none starts after, and the pageable-fault
/// service is off. Called as soon as a retirement marks the GPU `ENDING` (`ga10x::end`,
/// `mark_suspend_teardown_skipped`), before its HMM device pages are evicted and its page trees retired, and again
/// first in `Ga10xGpu::teardown` and `quarantine_skipped_teardown` for the boot's own failure paths (idempotent).
/// Before this split a pass ran only on an `ACTIVE` GPU under the RM API node lock, which the retirement holds from
/// the `ENDING` mark on; a pass without that lock needs the same cut. The buffer stays published and registered:
/// [`unlink`] stops and unregisters it, [`abandon`] keeps a leaked one's pages.
#[inline(never)]
pub(crate) fn close(gpu_id: u32) {
    let lock = FaultService::lock();
    if let Some(slot) = slot_of(gpu_id) {
        hmm_off(slot);
        state(&lock, slot).closed = true;
    }
}

/// [`poll`] of the GPUs whose pushes need the GPU's memory: the fault poll worker calls it under the RM API node lock
/// and `nv_rs_uvm_lock`.
#[inline(never)]
pub(crate) fn poll_under_rm_lock() -> u32 {
    poll(true, true)
}

/// [`poll`] of every other GPU: the fault poll worker calls it without the RM API node lock, with `nv_rs_uvm_lock` held
/// when it could take it (`uvm_held`).
#[inline(never)]
pub(crate) fn poll_without_rm_lock(uvm_held: bool) -> u32 {
    poll(false, uvm_held)
}

/// At teardown, before the UVM kernel channel and GSP-RM go: prefetch faults enabled again, UNREGISTER, and the pages
/// freed once GSP-RM confirmed it; otherwise they stay (GSP-RM may still write them) until GSP-RM is stopped.
#[inline(never)]
pub(crate) fn unlink(g: &mut Ga10xGpu) {
    // withdrawn under the fault service mutex first: a pass in progress ends before, and none starts after; the
    // UNREGISTER's RPC comes after the mutex is dropped
    let svc = {
        let lock = FaultService::lock();
        match slot_of(g.gpu_id) {
            Some(slot) => {
                let st = state(&lock, slot);
                if !st.svc.is_null() {
                    let svc = st.svc;
                    let _ = rs::stop(
                        &mut Hw::new(st, g.gpu_id, Some(&g.mem)),
                        &lock.token(),
                        // SAFETY: the slot's `svc` is its live `Service`, a heap allocation of its own, reached only
                        // under the fault service mutex held here.
                        unsafe { &mut (*svc).st },
                    );
                }
                retire(&lock, slot)
            }
            None => ptr::null_mut(),
        }
    };
    if g.uvm_r620.gsp_holds {
        match rs::unregister(&mut Buffer { g }) {
            Unregistered::Freed => g.uvm_r620.gsp_holds = false,
            Unregistered::Refused(st) => ga10x_gsp::error(
                g.pci,
                b"uvm r620: UNREGISTER refused (status)\0",
                u64::from(st),
                0,
                0,
                0,
            ),
            Unregistered::NoAnswer(e) => ga10x_gsp::error(
                g.pci,
                b"uvm r620: UNREGISTER not answered (errno)\0",
                e as u64,
                0,
                0,
                0,
            ),
        }
    }
    g.uvm_r620.failed = false;
    if !svc.is_null() {
        // SAFETY: `svc` came from `Heap::into_raw` in `link`; its slot was retired above, so it is not used again.
        drop(unsafe { Heap::from_raw(svc) });
        /* The fault-poll stop is deferred to after GPU quiescence in ga10x::end: cancelling the worker here could
         * wait for an HMM pass blocked on an invalidation callback that waits for that quiescence (the GPU is
         * already ENDING, so the callback cannot complete its TLB invalidate until teardown reports the DMA stopped). */
    }
}

/// UVM_REGISTER_CHANNEL of `client`'s channel `object` in the GPU VA space named `va_space`
/// ([`rs::va_space_key`] of its page tree's root): the channel enters the GPU's instance table
/// (`uvm_parent_gpu_add_user_channel`, uvm_user_channel.c:684), when the GPU has a published buffer. False when
/// the table is full: the registration then fails (stock's `goto error_under_read` when the add fails,
/// uvm_user_channel.c:684-686), so no registered channel is missing from the table, and its release always finds the
/// entry that obliges the GR flush. The caller holds the RM API node lock: the channel's RM records are read under it
/// before the fault service mutex is taken for the table.
#[inline(never)]
#[must_use]
pub(crate) fn channel_retained(g: &mut Ga10xGpu, client: u32, object: u32, va_space: u64) -> bool {
    if slot_of(g.gpu_id).is_none() {
        return true;
    }
    let Some((mut entry, gr)) = crate::ga10x_objects::uvm_instance(g, client, object) else {
        return true;
    };
    entry.va_space = va_space;
    let token = (u64::from(client) << 32) | u64::from(object);
    let entered = with_table(g, |table| {
        let replaced_gr = table.replaces_gr(token, &entry);
        // the replaced channel's release finds no entry, and its instance block may then be another channel's
        (table.insert(token, entry, gr), replaced_gr)
    })
    .unwrap_or(true);
    if !entered {
        ga10x_gsp::error(
            g.pci,
            b"uvm r620: instance table full, channel registration refused (client, channel)\0",
            u64::from(client),
            u64::from(object),
            0,
            0,
        );
    }
    entered
}

/// `f` on the instance table of `g`'s published buffer under the fault service mutex; when `f` says so (its second
/// value) the buffer is flushed then, under the same mutex ([`flush_buffer`]). None without a published buffer. The
/// caller holds the RM API node lock, which a channel with USERD in video memory needs for the flush's pushes.
fn with_table<T>(g: &Ga10xGpu, f: impl FnOnce(&mut InstanceTable) -> (T, bool)) -> Option<T> {
    let lock = FaultService::lock();
    let slot = slot_of(g.gpu_id)?;
    let st = state(&lock, slot);
    if st.svc.is_null() {
        return None;
    }
    // SAFETY: a published slot's `svc` is its live `Service`, a heap allocation of its own, reached only under the
    // fault service mutex held here.
    let svc = unsafe { &mut *st.svc };
    let (out, flush) = f(&mut svc.table);
    if flush {
        flush_buffer(&lock, st, g.gpu_id, &g.mem, svc);
    }
    Some(out)
}

/// UVM released its registration of the channel `token` in the GPU VA space named `va_space` on the GPU `gpu_id`
/// (`uvm_user_channel_detach` and its deferred free): that registration's entry leaves the GPU's table
/// (`uvm_parent_gpu_remove_user_channel` removes that `uvm_user_channel_t`, uvm_gpu.c:3944-3959), not an entry a newer
/// registration made for the same RM handles in another GPU VA space; for a GR channel the replayable buffer is
/// flushed then (`uvm_gpu_replayable_buffer_flush` in `uvm_deferred_free_object_channel`, uvm_va_space.c:2056-2061).
/// The caller holds the RM API node lock.
#[inline(never)]
pub(crate) fn channel_released(gpu_id: u32, va_space: u64, token: u64) {
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return;
    };
    with_table(g, |table| {
        let removed = table.remove_registration(token, va_space);
        ((), matches!(removed, Some((_, true))))
    });
}

/// RM freed one channel whose `(client, handle)` a newer channel may since have reused (its deferred
/// release completing after the reuse): only this channel's own registration — the entry for its instance
/// block — leaves, so the newer channel's instance-table entry under the same token stays findable. The caller holds
/// the RM API node lock.
#[inline(never)]
pub(crate) fn channel_gone_registration(
    g: &mut Ga10xGpu,
    token: u64,
    aperture: nv_rs_core::uvm::r620_faults::Aperture,
    inst_ptr: u64,
) {
    with_table(g, |table| {
        let removed = table.remove_registration_inst(token, aperture, inst_ptr);
        ((), matches!(removed, Some((_, true))))
    });
}

/// The GPU VA space named `va_space` lost its page tree on the GPU `gpu_id`: its channels leave the table
/// (`destroy_gpu_va_space` detaches them first, uvm_va_space.c:500-512), the buffer flushed when one ran on GR. The
/// caller holds the RM API node lock.
#[inline(never)]
pub(crate) fn va_space_gone(gpu_id: u32, va_space: u64) {
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return;
    };
    with_table(g, |table| ((), table.remove_pdb(va_space).1));
}

/// `uvm_gpu_replayable_buffer_flush` under the service lock, when the UVM kernel channel can push the replay.
/// Otherwise, or when it fails, the flush stays owed ([`rs::owe_flush`], [`rs::buffer_flush`]): the next poll pass
/// does it before it reads an entry, so no packet of the released instance block reaches a channel that reuses it.
/// A published buffer is one GSP-RM writes.
fn flush_buffer(
    lock: &FaultService,
    st: &SlotState,
    gpu_id: u32,
    mem: &Ga10xMem,
    svc: &mut Service,
) {
    let token = lock.token();
    if !crate::uvm_kchan::ready_gpu(gpu_id) {
        rs::owe_flush(&token, &mut svc.st);
        return;
    }
    let flushed = rs::buffer_flush(
        &mut Hw::new(st, gpu_id, Some(mem)),
        &token,
        &mut svc.st,
        &mut svc.work,
    );
    if let Err(e) = flushed {
        service_error(
            st.pci,
            b"uvm r620: buffer flush at a channel's release failed, owed to the next pass (kind, errno)\0",
            e,
        );
    }
}

/// A servicer error in the klog: `what` with its kind (1 a push failed, with its errno; 2 a spin gave up).
fn service_error(pci: *mut c_void, what: &'static [u8], e: rs::ServiceError) {
    let (kind, v) = match e {
        rs::ServiceError::Push(errno) => (1, errno as u64),
        rs::ServiceError::SpinGaveUp => (2, 0),
    };
    ga10x_gsp::error(pci, what, kind, v, 0, 0);
}

// the servicer takes only what the poller may take, as the core's model servicer is checked (r620_service_tests.rs)
const _: () = assert!(rs::poller_safe(<Hw<'static> as ServiceIo>::TAKES));

/// Once GSP-RM is confirmed stopped: pages it may still have held go too.
pub(crate) fn after_gsp_stop(g: &mut Ga10xGpu) {
    if g.uvm_r620.gsp_holds {
        Buffer { g }.free_pages();
        g.uvm_r620.gsp_holds = false;
    }
}

/// When the GPU is retired without GSP-RM's stop confirmed (`Ga10xGpu::abandon_dma`): pages GSP-RM may still write
/// leave the registry still allocated and DMA-mapped (`nv_rs_rmapi_os_abandon_pages`), as the UVM kernel channel's
/// buffer does (`ga10x_kchan::abandon_pages`), coherence pin first; [`after_gsp_stop`] stays their only free. The
/// servicer's state, CPU memory only, goes with a teardown that skipped [`unlink`].
#[inline(never)]
pub(crate) fn abandon(g: &mut Ga10xGpu) {
    // withdrawn first: no pass reads the buffer once its pages leave
    let svc = {
        let lock = FaultService::lock();
        slot_of(g.gpu_id).map_or(ptr::null_mut(), |slot| retire(&lock, slot))
    };
    if !svc.is_null() {
        // SAFETY: `svc` came from `Heap::into_raw` in `link`; its slot was retired above, so it is not used again.
        drop(unsafe { Heap::from_raw(svc) });
    }
    let r = &mut g.uvm_r620;
    if r.gsp_holds && r.token != 0 {
        // SAFETY: plain values; `r.token` is this buffer's live allocation, unpinned and then handed to the registry's
        // abandoned pages (still allocated and DMA-mapped); it and `r.cpu` are cleared right below, so neither is used
        // again here.
        unsafe {
            nv_rs_rmapi_os_mem_unpin_atomic(r.token);
            nv_rs_rmapi_os_abandon_pages(r.token);
        }
        (r.token, r.cpu, r.bytes) = (0, ptr::null_mut(), 0);
    }
    r.gsp_holds = false;
    if r.poll_on {
        r.poll_on = false;
        crate::uvm_node::fault_poll_r620_abandon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `svc` published for `g` as `link` does, without a registration (no GSP-RM) and without the pageable-fault
    /// service ([`HMM_SERVICERS`] is global: a test that counted in it would change `hmm_ready` for the others).
    fn publish(g: &Ga10xGpu, svc: *mut Service) -> &'static Slot {
        let lock = FaultService::lock();
        let slot = claim(&lock, g.gpu_id).unwrap();
        *state(&lock, slot) = SlotState {
            pci: g.pci,
            regs: g.mem.regs,
            svc,
            ..SlotState::NONE
        };
        slot
    }

    /// The slot withdrawn as `unlink` does; its servicer freed.
    fn withdraw(slot: &'static Slot) {
        let svc = retire(&FaultService::lock(), slot);
        // SAFETY: `svc` came from `Heap::into_raw` and its slot is retired, so nothing uses it after the drop.
        drop(unsafe { Heap::from_raw(svc) });
    }

    /// A channel that reuses the handles of a GR channel UVM still retains replaces its entry: the flush that the old
    /// channel's release can no longer trigger is owed at once.
    #[test]
    fn a_reused_gr_token_owes_the_old_channels_flush() {
        crate::ga10x_objects::tests::with_ram_backed_test_gpu(0x0007_0093, 0x8a0_0000, 64, false, |g| {
            // SAFETY: ServiceState, Work and InstanceTable are valid all-zero (as in `link`).
            let svc = Heap::into_raw(unsafe { Heap::<Service>::zeroed() }.unwrap());
            let slot = publish(g, svc);
            crate::ga10x_objects::seed_test_group_channel(g, 1, 2, 0x10_0000);
            assert!(channel_retained(g, 1, 2, 0xa000));
            // SAFETY: `svc` stays allocated until `withdraw`, and this test is its only user.
            assert!(unsafe { !(*svc).st.flush_owed }, "first registration");
            crate::ga10x_objects::seed_test_group_channel(g, 1, 2, 0x11_0000);
            assert!(channel_retained(g, 1, 2, 0xa000));
            // SAFETY: as above.
            unsafe {
                assert!((*svc).st.flush_owed);
                assert_eq!((*svc).table.entries().len(), 1);
            }
            withdraw(slot);
        });
    }

    /// A broken UVM kernel channel leaves the slot published, and a withdrawn slot takes no channel into a table any
    /// more: the registration goes on as for a GPU without a buffer.
    #[test]
    fn a_withdrawn_slot_takes_no_channel() {
        crate::ga10x_objects::tests::with_ram_backed_test_gpu(0x0007_0094, 0x8a0_0000, 64, false, |g| {
            // SAFETY: as in `a_reused_gr_token_owes_the_old_channels_flush`.
            let svc = Heap::into_raw(unsafe { Heap::<Service>::zeroed() }.unwrap());
            let slot = publish(g, svc);
            assert!(!gpu_hmm(g.gpu_id));
            kchan_broken(g.gpu_id);
            assert!(!gpu_hmm(g.gpu_id));
            assert!(slot_of(g.gpu_id).is_some(), "still published");
            crate::ga10x_objects::seed_test_group_channel(g, 1, 3, 0x12_0000);
            assert!(channel_retained(g, 1, 3, 0xb000));
            // SAFETY: as above.
            assert_eq!(unsafe { (*svc).table.entries().len() }, 1);
            withdraw(slot);
            assert!(slot_of(g.gpu_id).is_none());
            assert!(channel_retained(g, 1, 3, 0xb000), "no buffer: the registration goes on without a table");
        });
    }

    /// A GPU whose teardown has begun gets no further pass, with or without the RM API node lock, and no longer serves
    /// pageable faults, while its buffer stays published for `unlink`. The pageable-fault service is counted in
    /// [`HMM_SERVICERS`] only between `hmm_on` and `close` here.
    #[test]
    fn a_closed_slot_takes_no_pass() {
        crate::ga10x_objects::tests::with_ram_backed_test_gpu(0x0007_0095, 0x8a0_0000, 64, false, |g| {
            // SAFETY: as in `a_reused_gr_token_owes_the_old_channels_flush`.
            let svc = Heap::into_raw(unsafe { Heap::<Service>::zeroed() }.unwrap());
            let slot = publish(g, svc);
            {
                let lock = FaultService::lock();
                assert!(takes_pass(state(&lock, slot), false));
                assert!(!takes_pass(state(&lock, slot), true));
            }
            hmm_on(slot);
            assert!(gpu_hmm(g.gpu_id));
            close(g.gpu_id);
            {
                let lock = FaultService::lock();
                assert!(!takes_pass(state(&lock, slot), false));
            }
            assert!(!gpu_hmm(g.gpu_id));
            assert!(slot_of(g.gpu_id).is_some(), "still published for unlink");
            withdraw(slot);
            assert!(slot_of(g.gpu_id).is_none());
        });
    }
}
