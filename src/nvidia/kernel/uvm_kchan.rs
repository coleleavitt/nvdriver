//! The UVM kernel channel of a GA10x/AD10x GPU run by GSP-RM (managed plan step B): built with `ga10x_kchan` from
//! `nv_rs_core::gpu::uvm_kchan::SPEC`, initialised as stock initialises a CE channel, and used one push at a time
//! ([`push_wait`]). The consumers are the replayable fault servicer's replays and cancels (`uvm_hal_turing_*`
//! through `nv_rs_core::gpu::uvm_push`).
//!
//! Stock (615.71.09, `kernel-open/nvidia-uvm`): `channel_init` (`uvm_channel.c:2530-2570`) pushes the CE's
//! `init` (SET_OBJECT of the CE class) and the host's `init` (SET_OBJECT GP100_UVM_SW on the SW subchannel) and waits;
//! `uvm_channel_end_push` (`:1492-1600`) appends the tracking semaphore release (always a SYS membar,
//! `uvm_channel_tracking_semaphore_release`, `:1053-1063`); `internal_channel_submit_work` (`:984-1015`) writes the
//! GPFIFO entry, `mb()`, then `uvm_hal_turing_host_write_gpu_put` (`uvm_turing_host.c:222-235`) writes GP_PUT,
//! `wmb()`, and the work-submit token to `NVC361_NOTIFY_CHANNEL_PENDING` of the usermode region (`nv_gpu_ops.c:5727`,
//! BAR0 VF + 0x30000 on Turing through Ada, `kern_gpu_tu102.c:284-296`). The deviations of the layout are
//! listed in `nv_rs_core::gpu::uvm_kchan`.
//!
//! Off by default (`uvm_kchan=0`). Turing through Ada only (`!mem.v3`): Hopper and later ring the doorbell elsewhere.
//! [`bring_up`] runs in the GPU's boot before it is published, where nothing else reaches the GPU; the other functions
//! run under the RM API node lock, which also keeps the GPU from being freed.
//!
//! The channel's build state stays in the GPU ([`UvmKchan`], under the RM API node lock); what a push needs and the
//! push state are the GPU's [`Port`], changed only under the producer mutex (`nv_rs_uvm_kchan_lock`, stock's
//! channel pool lock, `UVM_LOCK_ORDER_CHANNEL`, uvm_lock.h:461-467): published once the channel is built, withdrawn
//! before its pages can go. Every push takes the mutex for its submit and its wait, so pushes stay one at a time
//! whoever makes them (`nv_rs_core::uvm::lock_order`, `Lock::Producer`).

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};

use crate::ga10x::{Ga10xGpu, MAX_GPUS};
use crate::ga10x_gsp::{self, Regs, EINVAL, EIO, EOPNOTSUPP, ETIMEDOUT};
use crate::ga10x_kchan::{self as kc, KchanConfig, KchanNotes, KernelCeChannel, Pb};
use crate::ga10x_mem::Ga10xMem;
use nv_rs_core::fifo::USERD_GP_PUT;
use nv_rs_core::gpu::uvm_kchan as uk;
use nv_rs_core::gpu::uvm_push::{self, GpfifoSync, Push, PushError, Sink};

unsafe extern "C" {
    fn nv_rs_uvm_kchan_enabled() -> bool;
    fn nv_rs_uvm_kchan_lock();
    fn nv_rs_uvm_kchan_unlock();
}

/// How long a push may take: `GPU_TIMEOUT_DEFAULT` in graphics mode (`osGetTimeoutParams`, `os.c`). Stock's
/// `uvm_push_wait` waits until the push completes or the channel reports an error (`uvm_channel_check_errors`); here
/// the push fails after this and the channel takes no more (stock divergence SD-173).
const PUSH_TIMEOUT_US: u64 = 4_000_000;

/// The channel of one GPU, as built (its pushes go through its [`Port`]). Valid all-zero (no channel).
pub(crate) struct UvmKchan {
    pub ch: KernelCeChannel,
}

/// The producer mutex (`nv_rs_uvm_kchan_lock`, ga10x_adapter.c) for as long as this lives: the only way to a
/// [`Port`]'s state.
struct Producer;

impl Producer {
    fn lock() -> Self {
        // SAFETY: no arguments; a plain mutex that nothing holding it waits for another lock to take (a leaf below the
        // RM API node lock, `nv_rs_uvm_lock` and the HMM locks).
        unsafe { nv_rs_uvm_kchan_lock() };
        Self
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        // SAFETY: this token was made by `lock`, so the mutex is held here.
        unsafe { nv_rs_uvm_kchan_unlock() };
    }
}

/// What a push on a GPU's channel needs, copied from the GPU when the channel was built, and the push state.
struct PortState {
    /// For the klog and BAR0 (the doorbell), and the pushbuffer's kernel mapping.
    pci: *mut c_void,
    regs: Regs,
    pb: Pb,
    /// The work-submit token, USERD and where it is (system memory, or video memory through the BAR0 window).
    token: u32,
    userd: u64,
    userd_sysmem: bool,
    /// The CE class of the pushes (`Push::new`); none without a driver profile, and then every push is refused.
    copy: Option<u32>,
    /// `cpu_put`: the GPFIFO entry of the next push.
    cpu_put: u32,
    /// `tracking_sem.queued_value` and the completed value last read.
    queued: u64,
    completed: u64,
}

impl PortState {
    const NONE: Self = Self {
        pci: core::ptr::null_mut(),
        regs: Regs(core::ptr::null_mut()),
        pb: Pb::NONE,
        token: 0,
        userd: 0,
        userd_sysmem: false,
        copy: None,
        cpu_put: 0,
        queued: 0,
        completed: 0,
    };
}

/// One GPU's push port. `used` and `gpu_id` name the GPU, `ready` says whether pushes may go (built, initialised, and
/// no push failed to complete since); all three are set only under the producer mutex and may be read without it.
/// `st` is read and written only under it.
struct Port {
    used: AtomicBool,
    gpu_id: AtomicU32,
    ready: AtomicBool,
    st: UnsafeCell<PortState>,
}

// SAFETY: `st` is reached only under the producer mutex (`Producer`), the other fields are atomics; the raw pointers
// in `st` name the GPU's BAR0 and a pushbuffer mapping that stays mapped while `ready` is set (`retire_port` clears it
// before the pages can go).
unsafe impl Sync for Port {}

const EMPTY_PORT: Port = Port {
    used: AtomicBool::new(false),
    gpu_id: AtomicU32::new(0),
    ready: AtomicBool::new(false),
    st: UnsafeCell::new(PortState::NONE),
};

static PORTS: [Port; MAX_GPUS] = [EMPTY_PORT; MAX_GPUS];

/// The port of `gpu_id`, if it has one.
fn port_of(gpu_id: u32) -> Option<&'static Port> {
    PORTS
        .iter()
        .find(|p| p.used.load(Ordering::Acquire) && p.gpu_id.load(Ordering::Relaxed) == gpu_id)
}

/// The port of `gpu_id`, claimed if it has none. The caller holds the producer mutex.
fn claim_port(_p: &Producer, gpu_id: u32) -> Option<&'static Port> {
    if let Some(p) = port_of(gpu_id) {
        return Some(p);
    }
    let p = PORTS.iter().find(|p| !p.used.load(Ordering::Acquire))?;
    p.ready.store(false, Ordering::Release);
    p.gpu_id.store(gpu_id, Ordering::Relaxed);
    p.used.store(true, Ordering::Release);
    Some(p)
}

/// The state of `port`, for as long as the producer mutex is held.
fn state<'a>(_p: &'a Producer, port: &'static Port) -> &'a mut PortState {
    // SAFETY: `st` is reached only through this function, under the producer mutex the `Producer` token proves is
    // held for `'a`; the callers take it once per token and do not keep two borrows of it.
    unsafe { &mut *port.st.get() }
}

/// No push goes on `gpu_id`'s channel any more, and its port is free: called before the channel's pages can be freed or
/// abandoned. Idempotent.
fn retire_port(gpu_id: u32) {
    let p = Producer::lock();
    if let Some(port) = port_of(gpu_id) {
        port.ready.store(false, Ordering::Release);
        *state(&p, port) = PortState::NONE;
        port.used.store(false, Ordering::Release);
    }
}

fn slot(g: &mut Ga10xGpu) -> &mut KernelCeChannel {
    &mut g.uvm_kchan.ch
}

static CFG: KchanConfig = KchanConfig {
    spec: uk::SPEC,
    request_userd_sysmem: true,
    slot,
    pick_ce: kc::pick_first_async_ce,
    notes: KchanNotes {
        copy_engine: b"uvm kchan: copy engine (rm_engine_type, runlist, pbdma, grce)\0",
        chosen: b"uvm kchan: chosen (ce, runlist, pbdma, rm_engine_type)\0",
        rpc: b"uvm kchan: rpc (step, object or cmd, status, errno)\0",
        mapped: b"uvm kchan: mapped (first dma, runs, pages, cache)\0",
        built: b"uvm kchan: built (chid, tsg, token, vas root)\0",
        userd: b"uvm kchan: userd (in sysmem, addr, reason)\0",
        client_free: b"uvm kchan: client free (status, errno)\0",
        free_unconfirmed: b"uvm kchan: client free not confirmed\0",
        tlb_failed: b"uvm kchan: TLB invalidate after free failed\0",
        ids_kept: b"uvm kchan: ids kept (chid, tsg)\0",
    },
};

/// Writes a push's dwords straight into its pushbuffer slot, one volatile word at a time.
pub(crate) struct Slot<'a> {
    pb: &'a Pb,
    base: u32,
}

impl Sink for Slot<'_> {
    fn put(&mut self, index: u32, value: u32) -> uvm_push::Result<()> {
        if index >= uk::PUSH_DWORDS {
            return Err(PushError::Full);
        }
        self.pb
            .write(self.base + index * 4, value)
            .map_err(|_| PushError::Full)
    }
}

/// Whether the GPU's channel takes pushes (read without the producer mutex: a push checks again under it).
pub(crate) fn ready(g: &Ga10xGpu) -> bool {
    ready_gpu(g.gpu_id)
}

/// [`ready`] by the GPU's id, without the GPU (the R620 fault service outside the RM API node lock).
pub(crate) fn ready_gpu(gpu_id: u32) -> bool {
    port_of(gpu_id).is_some_and(|p| p.ready.load(Ordering::Acquire))
}

/// Whether the channel of `gpu_id` has its USERD in video memory: its GP_PUT goes through the GPU's BAR0 window, so
/// each push needs the GPU's memory and with it the RM API node lock ([`push_on`]). False without a port.
pub(crate) fn userd_in_video(gpu_id: u32) -> bool {
    let p = Producer::lock();
    port_of(gpu_id).is_some_and(|port| !state(&p, port).userd_sysmem)
}

/// Builds and initialises the channel once GSP-RM is up (`uvm_kchan=1`), in the boot's best-effort steps before the
/// transport check (`Ga10xGpu::boot_rm`): a transport this build or the init push stopped keeps the GPU from being
/// published, and the init push's wait (up to [`PUSH_TIMEOUT_US`]) holds no lock other RM API callers need. A build or
/// push failure is logged and leaves the GPU without the channel until its next boot.
#[inline(never)]
pub(crate) fn bring_up(g: &mut Ga10xGpu) {
    if !unsafe { nv_rs_uvm_kchan_enabled() } || ready(g) {
        return;
    }
    if g.mem.v3 {
        ga10x_gsp::note(g.pci, b"uvm kchan: not on this GPU (MMU v3)\0", 0, 0, 0, 0);
        return;
    }
    if let Err(f) = kc::build(g, &CFG) {
        ga10x_gsp::error(
            g.pci,
            b"uvm kchan: build failed (step, status, errno)\0",
            f.step as u64,
            u64::from(f.status),
            kc::errno_note(Some(f.errno)),
            0,
        );
        return;
    }
    let copy = g.ce_classes().map(|c| c.copy);
    let ch = &g.uvm_kchan.ch;
    let st = PortState {
        pci: g.pci,
        regs: g.mem.regs,
        pb: ch.pb(),
        token: ch.token,
        userd: ch.userd,
        userd_sysmem: ch.userd_sysmem,
        copy,
        ..PortState::NONE
    };
    let (r, queued) = {
        let p = Producer::lock();
        let Some(port) = claim_port(&p, g.gpu_id) else {
            drop(p);
            ga10x_gsp::error(g.pci, b"uvm kchan: no free push port\0", 0, 0, 0, 0);
            return;
        };
        *state(&p, port) = st;
        port.ready.store(true, Ordering::Release);
        // `channel_init`: the CE's SET_OBJECT, then GP100_UVM_SW on the SW subchannel
        let copy = copy.unwrap_or(0);
        let r = push_locked(&p, port, Some(&g.mem), |p| {
            p.ce_init(copy)?;
            p.host_init()
        });
        if r.is_err() {
            port.ready.store(false, Ordering::Release);
        }
        (r, state(&p, port).queued)
    };
    if r == Err(ETIMEDOUT) {
        crate::uvm_r620::kchan_broken(g.gpu_id);
    }
    ga10x_gsp::note(
        g.pci,
        b"uvm kchan: init push (errno, ce class, payload)\0",
        kc::errno_note(r.err()),
        u64::from(copy.unwrap_or(0)),
        queued,
        0,
    );
}

/// One push: `f` writes its methods, the tracking semaphore release ends it, it is submitted, and the call returns once
/// the semaphore reached its value. `EIO` without a ready channel, `EINVAL` for a push `f` could not write or a slot
/// write that failed, `ETIMEDOUT` (and the channel broken) when the GPU did not complete it in time.
#[inline(never)]
pub(crate) fn push_wait(
    g: &mut Ga10xGpu,
    f: impl FnOnce(&mut Push<Slot<'_>>) -> uvm_push::Result<()>,
) -> Result<(), i32> {
    if g.mem.v3 {
        return Err(EOPNOTSUPP);
    }
    push_on(g.gpu_id, Some(&g.mem), f)
}

/// [`push_wait`] by the GPU's id, for a caller that may not hold the RM API node lock (the R620 fault service): `vram`
/// is the GPU's memory, needed (and with it that lock) only when USERD is in video memory ([`userd_in_video`]);
/// without it such a channel refuses the push (`EIO`). The caller has ruled out an MMU v3 GPU (`EOPNOTSUPP` in
/// [`push_wait`]).
pub(crate) fn push_on(
    gpu_id: u32,
    vram: Option<&Ga10xMem>,
    f: impl FnOnce(&mut Push<Slot<'_>>) -> uvm_push::Result<()>,
) -> Result<(), i32> {
    let r = {
        let p = Producer::lock();
        let port = port_of(gpu_id).ok_or(EIO)?;
        push_locked(&p, port, vram, f)
    };
    if r == Err(ETIMEDOUT) {
        // no push is served any more: pageable faults on this GPU are off now, not only when its r620 buffer unlinks
        crate::uvm_r620::kchan_broken(gpu_id);
    }
    r
}

/// [`push_wait`] on `port` under the producer mutex. `vram` is the GPU's memory, through whose BAR0 window GP_PUT is
/// written when USERD is in video memory; without it such a channel refuses the push (`EIO`).
fn push_locked(
    p: &Producer,
    port: &'static Port,
    vram: Option<&Ga10xMem>,
    f: impl FnOnce(&mut Push<Slot<'_>>) -> uvm_push::Result<()>,
) -> Result<(), i32> {
    if !port.ready.load(Ordering::Acquire) {
        return Err(EIO);
    }
    let u = state(p, port);
    let copy = u.copy.ok_or(EIO)?;
    if !u.userd_sysmem && vram.is_none() {
        return Err(EIO);
    }
    let s = uk::slot(u.cpu_put).ok_or(EINVAL)?;
    let payload = uvm_push::next_payload(u.queued);
    let dwords = {
        let mut push = Push::new(
            Slot {
                pb: &u.pb,
                base: s.pb_offset,
            },
            uk::PUSH_DWORDS - uk::END_DWORDS,
            copy,
        );
        f(&mut push).map_err(|_| EINVAL)?;
        push.set_limit(uk::PUSH_DWORDS);
        push.end_semaphore_release(uk::SEMAPHORE_VA, payload as u32)
            .map_err(|_| EINVAL)?;
        push.dwords()
    };
    let entry = uvm_push::gpfifo_entry(s.pb_va, dwords * 4, GpfifoSync::Proceed).ok_or(EINVAL)?;
    u.pb.write(s.entry_offset, entry as u32)?;
    u.pb.write(s.entry_offset + 4, (entry >> 32) as u32)?;
    // `mb()` before GP_PUT, `wmb()` before the doorbell
    fence(Ordering::SeqCst);
    if u.userd_sysmem {
        u.pb.write(uk::USERD_PAGE * 0x1000 + USERD_GP_PUT as u32, s.new_put)?;
    }
    u.queued = payload;
    u.cpu_put = s.new_put;
    if !u.userd_sysmem
        && let Some(mem) = vram
    {
        mem.wr32(u.userd + USERD_GP_PUT, s.new_put);
    }
    fence(Ordering::SeqCst);
    // `NVC361_NOTIFY_CHANNEL_PENDING` in the usermode region, which Turing through Ada place at `NV_VIRTUAL_FUNCTION`
    // (VF + 0x30000, `kern_gpu_tu102.c:284-296`; `NV_VIRTUAL_FUNCTION_DOORBELL` 0x30090, `dev_vm.h`): the scrubber's
    u.regs.wr(crate::ga10x_scrub::VF_DOORBELL, u.token);
    let mut completed = u.completed;
    let mut lost = false;
    let done = ga10x_gsp::poll_busy(PUSH_TIMEOUT_US, || {
        match uvm_push::tracking_completed(completed, u.pb.read(uk::SEMAPHORE_OFFSET)) {
            Some(c) => completed = c,
            None => lost = true,
        }
        lost || uk::is_completed(completed, payload)
    });
    u.completed = completed;
    if done && !lost {
        return Ok(());
    }
    let put = s.new_put;
    port.ready.store(false, Ordering::Release);
    ga10x_gsp::error(
        u.pci,
        b"uvm kchan: push not completed (payload, completed, semaphore jump, put)\0",
        payload,
        completed,
        u64::from(lost),
        u64::from(put),
    );
    Err(ETIMEDOUT)
}

/// After teardown, once `gsp.fini()` confirmed GSP-RM stopped (`dma_closed`): the channel buffer
/// pages [`tear_down`] kept are freed too.
#[inline(never)]
pub(crate) fn free_after_gsp_stop(g: &mut Ga10xGpu) {
    g.uvm_kchan.ch.free_pages_after_gsp_stop();
}

/// When the GPU is retired without GSP-RM's stop confirmed (`Ga10xGpu::abandon_dma`): the channel buffer pages are
/// abandoned with the GPU's other DMA memory, kept allocated and mapped, instead of being stranded with no owner.
#[inline(never)]
pub(crate) fn abandon(g: &mut Ga10xGpu) {
    retire_port(g.gpu_id);
    g.uvm_kchan.ch.abandon_pages();
}

/// At teardown, before GSP-RM goes: the channel is left to GSP-RM's unload, with no FREE sent or waited for, and held
/// until the stop is confirmed (`ga10x_kchan::hold_until_gsp_stop`); its buffer pages go in [`free_after_gsp_stop`].
#[inline(never)]
pub(crate) fn tear_down(g: &mut Ga10xGpu) {
    let busy = g.uvm_kchan.ch.is_busy();
    retire_port(g.gpu_id);
    if busy {
        kc::hold_until_gsp_stop(g, &CFG);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A port is claimed once per GPU, takes pushes only while published, and is free again once retired.
    #[test]
    fn a_port_takes_pushes_only_between_publish_and_retire() {
        let gpu_id = 0x00ab_0042;
        {
            let p = Producer::lock();
            let port = claim_port(&p, gpu_id).expect("a free port");
            assert!(!port.ready.load(Ordering::Acquire), "claimed, not yet published");
            assert!(core::ptr::eq(port, claim_port(&p, gpu_id).expect("the same port")));
            port.ready.store(true, Ordering::Release);
        }
        assert!(port_of(gpu_id).is_some_and(|p| p.ready.load(Ordering::Acquire)));
        retire_port(gpu_id);
        assert!(port_of(gpu_id).is_none());
        retire_port(gpu_id);
    }

    /// A GPU whose channel was never published refuses a push before anything is written.
    #[test]
    fn a_push_without_a_published_port_is_refused() {
        crate::ga10x_objects::tests::with_ram_backed_test_gpu(0x00ab_0043, 0x8a0_0000, 64, false, |g| {
            assert!(!ready(g));
            assert_eq!(push_wait(g, |_| Ok(())), Err(EIO));
        });
    }
}
