//! Internal hardware Copy Engine (CE) physical-VRAM zero-scrubber for GSP-RM GPUs
//! (Turing through Blackwell, `0xc5b5..=0xcab5`).
//!
//! Allocates a private GSP-RM client, device, subdevice, small kernel-managed VA space
//! (`0x90f1`), kernel-privileged channel on an exposed async CE runlist, and CE object.
//! GPFIFO, one pushbuffer slot per GPFIFO entry, and a 1-word completion semaphore live in
//! coherent sysmem mapped into the scrubber's VA space. A slot is not rewritten until that
//! GPFIFO entry has completed. `LAUNCH_DMA` zeroes arbitrary physical VRAM offsets
//! (`SET_DST_PHYS_MODE = LOCAL_FB`, `DST_TYPE_PHYSICAL | REMAP_ENABLE | DISABLE_PLC`)
//! independent of BAR1 aperture size and with zero VRAM page-table churn.
//!
//! All entry points run under the RM API node's lock.

use core::sync::atomic::{fence, Ordering};

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use crate::ga10x_objects::{self as objs, SysPool};
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gv100_ce_scrub::{self as ce, MAX_PUSH_DWORDS};

pub(crate) mod sleep_copy;

const STATE_UNINIT: u8 = 0;
const STATE_ACTIVE: u8 = 1;
const STATE_FAILED: u8 = 2;

const SCRUB_CLIENT: u32 = 0xc1e0_f002;
const SCRUB_DEVICE: u32 = 0xcaf0_0100;
const SCRUB_SUBDEV: u32 = 0xcaf0_0101;
const SCRUB_GROUP: u32 = 0xcaf0_0102;
const SCRUB_VAS: u32 = 0xbaba_0142;
const SCRUB_CHAN: u32 = 0xbaba_0145;
const SCRUB_CE: u32 = 0xbaba_0146;

/// GPU VA layout above GSP-RM's server-reserved range (`0x1_0000_0000..0x1_2000_0000`)
/// and below `2^40` so 8-bit `GP_ENTRY1_GET_HI` (bits 39:32) holds the address directly.
/// One pushbuffer slot per GPFIFO entry. The synchronous scrubber waited out each push
/// before writing the single page again; async submission must not do that.
const SCRUB_GPFIFO_VA: u64 = 0x0000_0002_0000_0000;
const GPFIFO_OFF: u64 = 0x0000;
const PB_OFF: u64 = 0x1000;
const GPFIFO_ENTRIES: u32 = 512;
const PB_SLOT_BYTES: u64 = (ce::MAX_PUSH_DWORDS * 4) as u64;
const PB_BYTES: u64 = PB_SLOT_BYTES * (GPFIFO_ENTRIES as u64);
const SEM_OFF: u64 = PB_OFF + PB_BYTES;
const RING_BYTES: u64 = SEM_OFF + 0x1000;
const SCRUB_PB_VA: u64 = SCRUB_GPFIFO_VA + PB_OFF;
const SCRUB_SEM_VA: u64 = SCRUB_GPFIFO_VA + SEM_OFF;

/// `NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_DOORBELL` (`0x00b8_0000 + 0x3_0090`),
/// shared across Turing through Blackwell (`kfifoUpdateUsermodeDoorbell_{TU102,GA100}`).
pub(crate) const VF_DOORBELL: u32 = 0x00bb_0090;
/// `GPPut` dword offset inside `USERD` (`Nv*Control.GPPut`).
const USERD_GPPUT_OFF: u64 = 0x8c;

const INIT_TIMEOUT_US: u64 = 500_000;
const SCRUB_TIMEOUT_US: u64 = 2_000_000;
/// Minimum cooldown between `SCRUB_VAS` retirement retries once `SCRUB_CLIENT` is
/// confirmed stopped, preventing ordinary allocator settlement from stalling other
/// RMAPI clients under `nv_rs_rmapi_node_lock`.
const VAS_RETRY_COOLDOWN_NS: u64 = 1_000_000_000;

/// Off-stack pushbuffer scratch (all callers hold `nv_rs_rmapi_node_lock`).
static mut SCRUB_PB_WORDS: [u32; MAX_PUSH_DWORDS] = [0; MAX_PUSH_DWORDS];
static mut SCRUB_PB_BYTES: [u8; MAX_PUSH_DWORDS * 4] = [0; MAX_PUSH_DWORDS * 4];

/// Chunks of the last successful [`submit_range`]. Consumed by the caller before the next
/// submit. 128 entries is 128 GiB at [`ce::MAX_PUSH_BYTES`]. Heaps above that fail the submit
/// before any push. The PMA spec does not mention this channel limit.
const NOTED_MAX: usize = 128;
/// Leave GPFIFO entries free. 512 slots; drain before a submit would pass 480 in flight.
/// A slot is reused only after a full 512-entry lap, which is already complete when fewer
/// than `GPFIFO_ENTRIES` pushes are outstanding. Not a PMA rule.
const GPFIFO_ROOM: u32 = 480;

const _: () = assert!(RING_BYTES % 0x1000 == 0);
const _: () = assert!(GPFIFO_ENTRIES > GPFIFO_ROOM);
const _: () = assert!(PB_SLOT_BYTES == (ce::MAX_PUSH_DWORDS * 4) as u64);

#[derive(Clone, Copy)]
struct NotedChunk {
    base: u64,
    len: u64,
    seq: u32,
}

static mut NOTED: [NotedChunk; NOTED_MAX] = [NotedChunk {
    base: 0,
    len: 0,
    seq: 0,
}; NOTED_MAX];
static mut NOTED_LEN: usize = 0;

/// Per-GPU internal CE scrubber state. Valid all-zero (`STATE_UNINIT`).
pub(crate) struct CeScrubber {
    state: u8,
    client_live: bool,
    chan_live: bool,
    engine: u32,
    copy_class: u32,
    work_token: u32,
    chid: u32,
    inst_pa: u64,
    userd_pa: u64,
    mthd_pa: u64,
    mthd_size: u64,
    ring: DmaBuf,
    gp_put: u32,
    seq: u32,
    /// Last seq submitted to the CE. `0` means nothing has been submitted. The next seq is
    /// `last_submit.wrapping_add(1).max(1)` so seq 0 is never a fence target
    /// (`scrub_seq_reached(0, 0)` is true).
    last_submit: u32,
    /// `retire` stopped `SCRUB_CLIENT`. False when the client is still live.
    retire_clean: bool,
    /// `retire` ran and the RM node has not yet disarmed or held this gpu.
    needs_release: bool,
    /// `SCRUB_VAS` page-table root and space ID tracked so VAS retirement checks stay scoped
    /// strictly to `SCRUB_CLIENT` instead of blocking on unrelated clients' quarantined spaces.
    vas_root: u64,
    vas_space_id: u64,
    /// Set only when `SCRUB_VAS`'s own `vas_release` failed TLB invalidation, decoupling
    /// scrubber retirement from unrelated clients' `unretired_vas_oom` fallback state.
    vas_unretired: bool,
    /// Monotonic timestamp (`now_ns`) before which a stopped scrubber will not re-run
    /// synchronous `SCRUB_VAS` TLB invalidation retries on ordinary settlement/zero paths.
    vas_retry_after_ns: u64,
}

impl CeScrubber {
    /// The instance block and USERD.
    pub(crate) fn sleep_pages(&self) -> (u64, u64) {
        (self.inst_pa, self.userd_pa)
    }

    /// Releases the coherent ring DMA buffer after `gsp.fini()` confirms GSP-RM and falcons
    /// are stopped (covers the rare case where an earlier `rm_free` failed during runtime).
    #[inline(never)]
    pub(crate) fn free_ring_after_gsp_stop(&mut self, sys: &mut SysPool) {
        if self.ring.live {
            sys.free_dma_buf(&mut self.ring);
        }
    }
}

fn scrub_vas_unretired(g: &Ga10xGpu) -> bool {
    g.scrub.vas_unretired
}

fn has_retained_resources(g: &Ga10xGpu) -> bool {
    g.scrub.ring.live
        || g.scrub.inst_pa != 0
        || g.scrub.userd_pa != 0
        || g.scrub.mthd_pa != 0
        || g.scrub.chid != 0
}

/// Called from `ga10x_objects::retire_vas` (and global OOM quarantine clear) when a
/// quarantined VAS root retires, so `CeScrubber` clears `vas_unretired` immediately and
/// cannot later match an unrelated client that reuses the same physical root page.
pub(crate) fn on_vas_retired(g: &mut Ga10xGpu, root: u64, space_id: u64) {
    if g.scrub.vas_unretired
        && (root == 0
            || (g.scrub.vas_root == root
                && (g.scrub.vas_space_id == 0 || g.scrub.vas_space_id == space_id)))
    {
        g.scrub.vas_unretired = false;
        g.scrub.vas_root = 0;
        g.scrub.vas_space_id = 0;
        g.scrub.vas_retry_after_ns = 0;
    }
}

/// Releases all kernel-side resources once GSP-RM no longer holds `SCRUB_CLIENT`.
/// Returns `false` and retains buffers mapped into `SCRUB_VAS` if `SCRUB_VAS`'s own TLB
/// invalidation failed and remains quarantined (ignoring unrelated clients' quarantined spaces).
#[inline(never)]
fn release_resources(g: &mut Ga10xGpu) -> bool {
    if g.scrub.vas_unretired && ga10x_gsp::now_ns() < g.scrub.vas_retry_after_ns {
        return false;
    }
    if g.scrub.vas_root == 0
        && let Some((root, space_id)) = objs::vas_root_and_space_id(g, SCRUB_CLIENT, SCRUB_VAS)
    {
        g.scrub.vas_root = root;
        g.scrub.vas_space_id = space_id;
    }
    if let Err((root, space_id)) =
        objs::release_kernel_vas_returning_quarantined(g, SCRUB_CLIENT, SCRUB_VAS)
    {
        if g.scrub.vas_root == 0 && root != 0 {
            g.scrub.vas_root = root;
            g.scrub.vas_space_id = space_id;
        }
        g.scrub.vas_unretired = true;
        g.scrub.vas_retry_after_ns = ga10x_gsp::now_ns().saturating_add(VAS_RETRY_COOLDOWN_NS);
        return false;
    }
    if g.scrub.vas_unretired {
        if !objs::retry_unretired_vas_scoped(g, g.scrub.vas_root, g.scrub.vas_space_id)
            || g.scrub.vas_unretired
        {
            g.scrub.vas_retry_after_ns = ga10x_gsp::now_ns().saturating_add(VAS_RETRY_COOLDOWN_NS);
            return false;
        }
    }
    g.scrub.vas_root = 0;
    g.scrub.vas_space_id = 0;
    g.scrub.vas_retry_after_ns = 0;
    if g.scrub.inst_pa != 0 {
        g.mem.free(g.scrub.inst_pa, 0x1000);
        g.scrub.inst_pa = 0;
    }
    if g.scrub.userd_pa != 0 {
        g.mem.free(g.scrub.userd_pa, 0x1000);
        g.scrub.userd_pa = 0;
    }
    if g.scrub.mthd_pa != 0 {
        let (pa, sz) = (g.scrub.mthd_pa, g.scrub.mthd_size);
        g.scrub.mthd_pa = 0;
        g.scrub.mthd_size = 0;
        g.sys.free(pa, sz);
    }
    if g.scrub.ring.live {
        g.sys.free_dma_buf(&mut g.scrub.ring);
    }
    if g.scrub.chid != 0 {
        let chid = g.scrub.chid;
        g.scrub.chid = 0;
        g.objs.free_internal_chid(chid);
    }
    true
}

/// Retires the CE scrubber channel: stops and frees `SCRUB_CLIENT` in GSP-RM and releases
/// kernel-side backing only once GSP-RM confirms the free. Returns `true` when retired cleanly.
/// Sets `needs_release` so the next alloc disarms or holds this gpu. Does not clear `scrub_rc`:
/// an RC delivered while `rm_free` drains the queue stays for [`take_fault`].
#[inline(never)]
fn retire(g: &mut Ga10xGpu) -> bool {
    g.scrub.state = STATE_FAILED;
    g.scrub.needs_release = true;
    g.scrub.retire_clean = false;
    if g.scrub.client_live {
        if g.scrub.chan_live {
            let mut stop_p = [1u8]; // NVA06F_CTRL_CMD_STOP_CHANNEL (bImmediate = 1)
            let _ = g.rm_control(SCRUB_CLIENT, SCRUB_CHAN, 0xa06f_0112, &mut stop_p);
        }
        let freed = g.rm_free(SCRUB_CLIENT, 0, SCRUB_CLIENT);
        // Accept OK and already-gone client/object statuses (0x23 INVALID_CLIENT,
        // 0x33 INVALID_OBJECT_HANDLE, 0x57 OBJECT_NOT_FOUND) so an ambiguous first
        // free followed by a confirmed-absent retry does not wedge video allocations.
        if !matches!(freed, Ok(0 | 0x23 | 0x33 | 0x57)) {
            ga10x_gsp::error(
                g.pci,
                b"CE scrubber: client free failed (status, errno), retaining buffers\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return false;
        }
        g.scrub.client_live = false;
        g.scrub.chan_live = false;
    }
    let clean = release_resources(g);
    g.clear_scrub_watch();
    g.scrub.retire_clean = clean;
    clean
}

/// Submits `dwords` already encoded in `SCRUB_PB_WORDS` and rings `VF_DOORBELL`.
/// Does not wait. Records `seq` as [`CeScrubber::last_submit`] after the doorbell.
#[inline(never)]
fn submit_push(g: &mut Ga10xGpu, dwords: usize, seq: u32) -> Result<(), i32> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        return Err(EIO);
    }
    if dwords == 0 || dwords > MAX_PUSH_DWORDS || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    let pb_bytes = dwords * 4;
    let slot = u64::from(g.scrub.gp_put & (GPFIFO_ENTRIES - 1));
    let pb_off = PB_OFF + slot * PB_SLOT_BYTES;
    let pb_va = SCRUB_PB_VA + slot * PB_SLOT_BYTES;
    unsafe {
        let words = &*core::ptr::addr_of!(SCRUB_PB_WORDS);
        let bytes = &mut *core::ptr::addr_of_mut!(SCRUB_PB_BYTES);
        let mut i = 0;
        while i < dwords {
            let w = words[i];
            let o = i * 4;
            bytes[o] = w as u8;
            bytes[o + 1] = (w >> 8) as u8;
            bytes[o + 2] = (w >> 16) as u8;
            bytes[o + 3] = (w >> 24) as u8;
            i += 1;
        }
        g.scrub
            .ring
            .write(g.sys.dma_mut(), pb_off, &bytes[..pb_bytes])?;
    }
    let gp = ce::encode_gpfifo_entry_user(pb_va, dwords as u32);
    let mut gp_bytes = [0u8; 8];
    let _ = fw::wr32(&mut gp_bytes, 0, gp[0]);
    let _ = fw::wr32(&mut gp_bytes, 4, gp[1]);
    g.scrub
        .ring
        .write(g.sys.dma_mut(), GPFIFO_OFF + slot * 8, &gp_bytes)?;
    fence(Ordering::SeqCst);

    let next_put = (g.scrub.gp_put + 1) & (GPFIFO_ENTRIES - 1);
    g.mem
        .try_wr32(g.scrub.userd_pa + USERD_GPPUT_OFF, next_put)?;
    let _ = g.mem.try_rd32(g.scrub.userd_pa + USERD_GPPUT_OFF)?;
    g.fb_flush()?;
    g.mem.regs.try_wr(VF_DOORBELL, g.scrub.work_token)?;
    g.scrub.gp_put = next_put;
    g.scrub.last_submit = seq;
    Ok(())
}

/// `None`: the ring is dead, an RC is pending, or the DMA read failed. A failed read is not 0.
/// Seq 0 is a real semaphore value (`scrub_seq_reached(0, u32::MAX)` is true); coercing a
/// failed read to 0 would grant unzeroed VRAM. Does not require `STATE_ACTIVE` (the init
/// self-test waits before the state is published).
fn read_sem(g: &Ga10xGpu) -> Option<u32> {
    if g.scrub_rc_pending() || !g.scrub.ring.live {
        return None;
    }
    let v = g.scrub.ring.try_rd32(g.sys.dma(), SEM_OFF).ok()?;
    let ring = &g.scrub.ring;
    // After the load. A failed `dma_rmb` is not a completed fence.
    g.sys
        .dma()
        .sync_cpu_shared(&ring.backing, &ring.mapping, SEM_OFF, 4)
        .ok()?;
    Some(v)
}

/// Waits until the semaphore has reached `seq` (wrap-safe). Does not retire on timeout.
/// A pending RC or a failed read is not completion.
#[inline(never)]
fn wait_seq(g: &mut Ga10xGpu, seq: u32, timeout_us: u64) -> Result<(), i32> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        return Err(EIO);
    }
    if ga10x_gsp::poll_sleep(timeout_us, || {
        // An RC posted during the wait is invisible until the msgq is drained, and
        // this caller holds the RM node lock so nobody else can drain it.
        if g.has_pending_gsp_msgq() {
            let _ = g.drain_gsp_msgq();
        }
        if g.scrub_rc_pending() {
            return true;
        }
        read_sem(g).is_some_and(|done| ce::scrub_seq_reached(done, seq))
    }) {
        if g.scrub_rc_pending() {
            return Err(EIO);
        }
        if ce::scrub_seq_reached(seq, g.scrub.seq) {
            g.scrub.seq = seq;
        }
        Ok(())
    } else {
        Err(ETIMEDOUT)
    }
}

/// Submits one push and waits until `seq` has completed.
#[inline(never)]
fn submit_and_wait(g: &mut Ga10xGpu, dwords: usize, seq: u32, timeout_us: u64) -> Result<(), i32> {
    submit_push(g, dwords, seq)?;
    wait_seq(g, seq, timeout_us)
}

fn inflight(g: &Ga10xGpu) -> Result<u32, i32> {
    let done = read_sem(g).ok_or(EIO)?;
    Ok(g.scrub.last_submit.wrapping_sub(done))
}

/// Waits until `chunks` more pushes fit under [`GPFIFO_ROOM`]. A failed semaphore read fails closed.
fn drain_for(g: &mut Ga10xGpu, chunks: u32) -> Result<(), i32> {
    let room = GPFIFO_ROOM.saturating_sub(chunks);
    if inflight(g)? <= room {
        return Ok(());
    }
    let target = g.scrub.last_submit.wrapping_sub(room);
    wait_seq(g, target, SCRUB_TIMEOUT_US)
}

#[inline(never)]
fn init_inner(g: &mut Ga10xGpu) -> Result<(), i32> {
    let (chan_class, copy_class) = g.scrub_ce_classes().ok_or(EINVAL)?;
    let exposed = g.mem.exposed_engines();
    let (engine, runlist) =
        ce::select_async_ce_engine(&g.runlist, &g.runlist_valid, |e| exposed.contains(e))
            .ok_or(ENOSPC)?;

    let mut mthd_sz_b = [0u8; 4];
    let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
    let st = g.rm_control(ic, is, 0x2080_2a08, &mut mthd_sz_b)?;
    let mthd_size = u64::from(nv_rs_core::le::idx::u32(&mthd_sz_b, 0));
    if st != 0 || mthd_size == 0 || mthd_size > 0x4_0000 {
        return Err(EIO);
    }

    let chid = g.objs.alloc_internal_chid().ok_or(ENOSPC)?;
    g.scrub.chid = chid;
    g.arm_scrub_watch(chid);
    g.scrub.engine = engine;
    g.scrub.copy_class = copy_class;
    g.scrub.work_token = objs::work_submit_token_for(g, runlist, chid);

    g.scrub.inst_pa = g.mem.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
    g.scrub.userd_pa = g.mem.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
    g.scrub.mthd_pa = g.sys.alloc(mthd_size)?;
    g.scrub.mthd_size = mthd_size;

    g.sys.alloc_dma_buf(&mut g.scrub.ring, RING_BYTES)?;
    let ring_dma = g.scrub.ring.addr();

    let l = objs::channel_layout(g);
    let mut pb = crate::ga10x_mem::params(l.bytes.max(120))?;

    // 1. Private internal GSP-RM client, device, subdevice, and kernel-managed VA space.
    {
        let p = &mut pb.get()[..120];
        fw::zero(p);
        fw::wr32(p, 0, SCRUB_CLIENT).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        fw::copy(&mut p[8..17], b"nvidia_rs");
        g.scrub.client_live = true;
        let st = g.rm_alloc(SCRUB_CLIENT, 0, SCRUB_CLIENT, 0, p)?;
        if st != 0 {
            g.scrub.client_live = false;
            return Err(EIO);
        }
    }
    for (parent, object, class, len) in [
        (SCRUB_CLIENT, SCRUB_DEVICE, 0x80u32, 0x38usize),
        (SCRUB_DEVICE, SCRUB_SUBDEV, 0x2080, 4),
        (SCRUB_DEVICE, SCRUB_VAS, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(SCRUB_CLIENT, parent, object, class, p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    let (st, root) = objs::vas_kernel_side(g, SCRUB_CLIENT, SCRUB_DEVICE, SCRUB_VAS, 0)?;
    if st != 0 {
        return Err(EIO);
    }
    let (_, space_id) =
        objs::vas_root_and_space_id(g, SCRUB_CLIENT, SCRUB_VAS).unwrap_or((root, 0));
    g.scrub.vas_root = root;
    g.scrub.vas_space_id = space_id;
    g.scrub.vas_unretired = false;

    // GPFIFO page, one pushbuffer slot per GPFIFO entry, and the semaphore page.
    let pages = RING_BYTES / 0x1000;
    for page in 0..pages {
        g.mem.map4k(
            root,
            SCRUB_GPFIFO_VA + page * 0x1000,
            ring_dma + page * 0x1000,
            true,
        )?;
    }
    g.fb_flush()?;
    g.mem.tlb_invalidate(root)?;

    // 3. Kernel-privileged CE channel under SCRUB_DEVICE with implicit physical TSG.
    {
        let p = &mut pb.get()[..l.bytes];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr64(p, 0x08, SCRUB_GPFIFO_VA).map_err(e)?;
        fw::wr32(p, 0x10, GPFIFO_ENTRIES).map_err(e)?;
        let flags = (1u32 << 21) | ((chid / 8) << 12) | ((chid % 8) << 8) | (1 << 5);
        fw::wr32(p, 0x14, flags).map_err(e)?;
        fw::wr32(p, 0x1c, SCRUB_VAS).map_err(e)?;
        fw::wr32(p, l.engine_type, engine).map_err(e)?;
        objs::put_memdesc(p, l.instance_mem, g.scrub.inst_pa, 0x1000, 2, 1)?;
        objs::put_memdesc(p, l.userd_mem, g.scrub.userd_pa, 0x200, 2, 1)?;
        objs::put_memdesc(p, l.ramfc_mem, g.scrub.inst_pa, 0x200, 2, 1)?;
        objs::put_memdesc(p, l.mthdbuf_mem, g.scrub.mthd_pa, mthd_size, 1, 0)?;
        fw::wr32(p, l.h_phys_channel_group, SCRUB_GROUP).map_err(e)?;
        fw::wr32(p, l.internal_flags, 0x16).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, l.process_id, unsafe { objs::nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(SCRUB_CLIENT, SCRUB_DEVICE, SCRUB_CHAN, chan_class, p)?;
        if st != 0 {
            return Err(EIO);
        }
        g.scrub.chan_live = true;
    }

    // 4. Allocate CE class object (`NVC0B5_ALLOCATION_PARAMETERS`: version=1, engineType=engine).
    {
        let mut ce_p = [0u8; 8];
        fw::wr32(&mut ce_p, 0, 1).map_err(|_| EINVAL)?;
        fw::wr32(&mut ce_p, 4, engine).map_err(|_| EINVAL)?;
        let st = g.rm_alloc(SCRUB_CLIENT, SCRUB_CHAN, SCRUB_CE, copy_class, &mut ce_p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    // 5. Schedule channel (`NVA06F_CTRL_CMD_GPFIFO_SCHEDULE`: bEnable = 1).
    {
        let mut sched_p = [1u8, 0, 0];
        let st = g.rm_control(SCRUB_CLIENT, SCRUB_CHAN, 0xa06f_0103, &mut sched_p)?;
        if st != 0 {
            return Err(EIO);
        }
    }

    // 6. Self-test: SET_OBJECT(copy_class) on subchannel 4 + 1-word semaphore release (seq = 1).
    let dwords = unsafe {
        let words = &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS);
        ce::encode_init_push_class(copy_class, SCRUB_SEM_VA, 1, words)
    }
    .ok_or(EINVAL)?;
    submit_and_wait(g, dwords, 1, INIT_TIMEOUT_US)?;

    g.scrub.state = STATE_ACTIVE;
    ga10x_gsp::note(
        g.pci,
        b"CE scrubber active (engine, class, chid, token)\0",
        u64::from(engine),
        u64::from(copy_class),
        u64::from(chid),
        u64::from(g.scrub.work_token),
    );
    Ok(())
}

#[inline(never)]
fn ensure_init(g: &mut Ga10xGpu) {
    if g.scrub.state != STATE_UNINIT {
        return;
    }
    if let Err(e) = init_inner(g) {
        ga10x_gsp::note(
            g.pci,
            b"CE scrubber disabled, falling back to CPU zero (errno, engine, class)\0",
            e as u64,
            u64::from(g.scrub.engine),
            u64::from(g.scrub.copy_class),
            0,
        );
        let _ = retire(g);
    }
}

/// Encodes one pipelined physical VRAM zero-fill push into `SCRUB_PB_WORDS` with the Turing+
/// scrubber policy (`disable_plc = true`, `use_16b = true`). Stock 580.178.04 `_scrubMemory`
/// (`kernel/gpu/mem_mgr/mem_scrub.c:1084`) asks for the same pipelined memset; see
/// [`ce::encode_phys_memset_zero_push_pipelined`] for the completion rule and its evidence.
fn encode_scrub_push(_g: &mut Ga10xGpu, phys: u64, bytes: u64, seq: u32) -> Option<(usize, u64)> {
    // SAFETY: Caller holds exclusive `&mut Ga10xGpu` under the RM API lock, serializing `SCRUB_PB_WORDS`.
    let words = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS) };
    ce::encode_phys_memset_zero_push_pipelined(phys, bytes, SCRUB_SEM_VA, seq, true, true, words)
}

/// Zeroes `[phys, phys + bytes)` of physical VRAM using the hardware CE scrubber when available,
/// falling back to `Ga10xMem::zero` (BAR1 / PRAMIN) if the CE scrubber is unavailable or
/// `SCRUB_CLIENT` is confirmed stopped. Fails closed (`Err(ETIMEDOUT)`) only if `SCRUB_CLIENT`
/// remains live so an in-flight CE write could still target the range. Retained `SCRUB_VAS`
/// resources are retried opportunistically without blocking CPU zeroing, while keeping old
/// scrubber backing retained and CE `rearm` blocked until `SCRUB_VAS` retires.
#[inline(never)]
pub(crate) fn zero_vram(g: &mut Ga10xGpu, phys: u64, bytes: u64) -> Result<(), i32> {
    if bytes == 0 {
        return Ok(());
    }
    if g.scrub.state == STATE_UNINIT {
        ensure_init(g);
    }
    if g.scrub.state != STATE_ACTIVE {
        // A timed-out physical write can still target a range returned by a
        // later allocation while `SCRUB_CLIENT` is live. Once GSP-RM confirms
        // `SCRUB_CLIENT` stopped, CPU zeroing is safe even if `SCRUB_VAS` TLB
        // invalidation is still pending (old backing stays retained and `rearm`
        // stays blocked until `SCRUB_VAS` retires).
        if g.scrub.client_live {
            let _ = retire(g);
            if g.scrub.client_live {
                return Err(ETIMEDOUT);
            }
        } else if (scrub_vas_unretired(g) || has_retained_resources(g)) && release_resources(g) {
            g.scrub.retire_clean = true;
            // RMAPI may already have consumed the initial stop notification
            // while VAS retirement was pending. Wake settlement once more.
            g.scrub.needs_release = true;
        }
        return g.mem.zero(phys, bytes);
    }

    let mut cur = phys;
    let mut rem = bytes;
    while rem > 0 {
        let seq = g.scrub.last_submit.wrapping_add(1).max(1);
        let Some((dwords, covered)) = encode_scrub_push(g, cur, rem, seq) else {
            return g.mem.zero(cur, rem);
        };
        if dwords == 0 || covered == 0 {
            return g.mem.zero(cur, rem);
        }
        if let Err(e) = drain_for(g, 1) {
            let _ = retire(g);
            return if !g.scrub.client_live {
                g.mem.zero(cur, rem)
            } else {
                Err(e)
            };
        }
        if let Err(e) = submit_and_wait(g, dwords, seq, SCRUB_TIMEOUT_US) {
            ga10x_gsp::error(
                g.pci,
                b"CE scrubber timeout/error, retiring (errno, phys, bytes, seq)\0",
                e as u64,
                cur,
                covered,
                u64::from(seq),
            );
            let _ = retire(g);
            return if !g.scrub.client_live {
                g.mem.zero(cur, rem)
            } else {
                Err(ETIMEDOUT)
            };
        }
        cur = cur.wrapping_add(covered);
        rem -= covered;
    }
    Ok(())
}

/// Brings the CE scrubber up. False when it cannot be used (init failed, or a previous
/// retire left it failed). Does not submit the heap scrub.
#[inline(never)]
pub(crate) fn activate(g: &mut Ga10xGpu) -> bool {
    if g.scrub.state == STATE_UNINIT {
        ensure_init(g);
    }
    g.scrub.state == STATE_ACTIVE && g.scrub.ring.live
}

pub(crate) fn is_active(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_ACTIVE && g.scrub.ring.live
}

/// This `Ga10xGpu` has not started a scrub channel, so a still-armed memory table
/// belongs to the previous channel. Fresh VRAM is not assumed zero: the first arm
/// of a load zeros the free client heap (`channel::zero_client_heap`).
pub(crate) fn is_fresh(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_UNINIT && !g.scrub.client_live && !scrub_vas_unretired(g)
}

/// Drains the GSP queue, then reads the semaphore. `None` when the channel is not
/// active, an RC is already in the queue, or the read fails. The init self-test
/// waits through [`read_sem`] before the state is published; this does not.
pub(crate) fn sample(g: &mut Ga10xGpu) -> Option<u32> {
    let _ = g.drain_gsp_msgq();
    if !is_active(g) {
        return None;
    }
    read_sem(g)
}

/// Consumes a scrub-channel RC or a retire the RM node has not handled yet.
/// `Some(true)`: the client is stopped (`SCRUB_VAS` may still be quarantined, so
/// `retired_clean` stays `false` and re-arming stays blocked until it retires).
/// `Some(false)`: it may still be writing. `None`: nothing to retire. Clears
/// `needs_release` when it returns `Some`.
pub(crate) fn take_fault(g: &mut Ga10xGpu) -> Option<bool> {
    let _ = g.drain_gsp_msgq();
    if g.scrub_rc_pending() {
        g.clear_scrub_rc();
        let _ = retire(g);
        g.scrub.needs_release = false;
        return Some(!g.scrub.client_live);
    }
    if g.scrub.needs_release {
        let stopped = !g.scrub.client_live;
        g.scrub.needs_release = false;
        return Some(stopped);
    }
    // A failed rm_free left the client live: always re-check whether SCRUB_CLIENT has stopped.
    // Once SCRUB_CLIENT is stopped and only SCRUB_VAS TLB invalidation remains quarantined,
    // rate-limit retirement retries independently of ordinary allocator settlement so a stuck
    // invalidate cannot stall other RMAPI clients on every allocation or free.
    if client_may_write(g) {
        let _ = retire(g);
        g.scrub.needs_release = false;
        return Some(!g.scrub.client_live);
    }
    if g.scrub.state == STATE_FAILED && !g.scrub.client_live && !g.scrub.retire_clean {
        // After a global retry clears `vas_unretired`, bypass the invalidation cooldown so
        // settlement finishes freeing the retained scrubber backing right away.
        let ready = !scrub_vas_unretired(g) || ga10x_gsp::now_ns() >= g.scrub.vas_retry_after_ns;
        if ready && release_resources(g) {
            g.scrub.retire_clean = true;
            return Some(true);
        }
    }
    None
}

/// Whether the scrubber client has stopped while `SCRUB_VAS` invalidation is still pending,
/// so RMAPI can keep allocations on checked CPU zeroing without permanently closing CE scrub.
pub(crate) fn vas_retire_pending(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_FAILED && !g.scrub.client_live && scrub_vas_unretired(g)
}

pub(crate) fn retired_clean(g: &Ga10xGpu) -> bool {
    g.scrub.retire_clean
}

/// Retire ran and GSP-RM has not yet confirmed `SCRUB_CLIENT` stopped (the CE
/// may still be writing VRAM). Distinct from [`unclean`], which also includes a
/// stopped client whose `SCRUB_VAS` TLB invalidation is still quarantined.
pub(crate) fn client_may_write(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_FAILED && g.scrub.client_live
}

/// Retire ran and `SCRUB_CLIENT` is still live or `SCRUB_VAS` is still quarantined.
pub(crate) fn unclean(g: &Ga10xGpu) -> bool {
    g.scrub.state == STATE_FAILED && (g.scrub.client_live || scrub_vas_unretired(g))
}

/// Waits for `seq`. A timeout leaves the channel and its spans to the CE, as stock
/// `_waitForPayload` returns `NV_ERR_TIMEOUT` without tearing the scrubber down. An RC
/// or a failed semaphore read retires it.
#[inline(never)]
pub(crate) fn wait(g: &mut Ga10xGpu, seq: u32) -> Result<(), i32> {
    if g.scrub.state != STATE_ACTIVE || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    match wait_seq(g, seq, SCRUB_TIMEOUT_US) {
        Ok(()) => Ok(()),
        Err(ETIMEDOUT) => Err(ETIMEDOUT),
        Err(e) => {
            let _ = retire(g);
            Err(e)
        }
    }
}

/// Stops the channel. Later allocs use the CPU zero path.
pub(crate) fn fail(g: &mut Ga10xGpu) {
    let _ = retire(g);
}

pub(crate) fn noted_len() -> usize {
    unsafe { *core::ptr::addr_of!(NOTED_LEN) }
}

pub(crate) fn noted_chunk(i: usize) -> (u64, u64, u32) {
    unsafe {
        if i >= *core::ptr::addr_of!(NOTED_LEN) {
            return (0, 0, 0);
        }
        let chunk = (*core::ptr::addr_of!(NOTED))[i];
        (chunk.base, chunk.len, chunk.seq)
    }
}

/// Submits an async zero of `[base, base + bytes)` as one seq per [`ce::MAX_PUSH_BYTES`] chunk.
/// The chunk list is visible through [`noted_len`] / [`noted_chunk`] only after every push
/// succeeds. A range the chunk log cannot name returns `ENOMEM`, and a full GPFIFO that
/// does not drain before anything is pushed returns `ETIMEDOUT`; both leave the channel up
/// (stock `scrubSubmitPages` does not tear down on a full queue). Any other failure
/// retires the channel and leaves the list empty.
#[inline(never)]
pub(crate) fn submit_range(g: &mut Ga10xGpu, base: u64, bytes: u64) -> Result<(), i32> {
    unsafe {
        *core::ptr::addr_of_mut!(NOTED_LEN) = 0;
    }
    if bytes == 0 {
        return Ok(());
    }
    if g.scrub.state != STATE_ACTIVE || !g.scrub.ring.live {
        return Err(EINVAL);
    }
    let max_bytes = (NOTED_MAX as u64).saturating_mul(ce::MAX_PUSH_BYTES);
    // The chunk log cannot name this range. Leave the channel up. The caller
    // sync-zeros this one range; later frees still go through the CE.
    if bytes > max_bytes {
        return Err(ENOMEM);
    }
    let chunks = ((bytes + ce::MAX_PUSH_BYTES - 1) / ce::MAX_PUSH_BYTES) as u32;
    // Nothing of this range is pushed yet, so the caller sync-zeros it and the CE
    // keeps the earlier spans.
    if let Err(e) = drain_for(g, chunks) {
        if e != ETIMEDOUT {
            let _ = retire(g);
        }
        return Err(e);
    }
    let mut cur = base;
    let mut rem = bytes;
    let mut n = 0usize;
    while rem > 0 {
        let seq = g.scrub.last_submit.wrapping_add(1).max(1);
        let Some((dwords, covered)) = encode_scrub_push(g, cur, rem, seq) else {
            unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
            let _ = retire(g);
            return Err(EINVAL);
        };
        if dwords == 0 || covered == 0 || covered > rem || n >= NOTED_MAX {
            unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
            let _ = retire(g);
            return Err(EINVAL);
        }
        // A short chunk makes more pushes than `bytes / MAX_PUSH_BYTES`. Drain again so
        // the 512-entry GPFIFO is not overrun. The PMA spec does not describe this ring.
        if let Err(e) = drain_for(g, 1) {
            unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
            let _ = retire(g);
            return Err(e);
        }
        if let Err(e) = submit_push(g, dwords, seq) {
            unsafe { *core::ptr::addr_of_mut!(NOTED_LEN) = 0 };
            let _ = retire(g);
            return Err(e);
        }
        unsafe {
            (*core::ptr::addr_of_mut!(NOTED))[n] = NotedChunk {
                base: cur,
                len: covered,
                seq,
            };
        }
        n += 1;
        cur = cur.wrapping_add(covered);
        rem -= covered;
    }
    unsafe {
        *core::ptr::addr_of_mut!(NOTED_LEN) = n;
    }
    Ok(())
}

/// [`submit_range`] in pieces the chunk log can name, passing every chunk to `note`.
/// False: a submit or a note failed. The caller retires the channel.
#[inline(never)]
pub(crate) fn submit_noted(
    g: &mut Ga10xGpu,
    base: u64,
    bytes: u64,
    note: &mut dyn FnMut(u64, u64, u32) -> bool,
) -> bool {
    let piece_max = (NOTED_MAX as u64).saturating_mul(ce::MAX_PUSH_BYTES);
    let mut cur = base;
    let mut rem = bytes;
    while rem > 0 {
        let piece = rem.min(piece_max);
        if submit_range(g, cur, piece).is_err() {
            return false;
        }
        let mut i = 0;
        while i < noted_len() {
            let (chunk_base, chunk_len, seq) = noted_chunk(i);
            if !note(chunk_base, chunk_len, seq) {
                return false;
            }
            i += 1;
        }
        cur = cur.wrapping_add(piece);
        rem -= piece;
    }
    true
}

/// CPU-zero `[phys, phys + bytes)`. Does not start or use the copy engine: a timed-out
/// CE is the reason this path exists, and waiting on it again is how one timeout used
/// to stick for the rest of the boot.
#[inline(never)]
pub(crate) fn sync_zero_vram(g: &mut Ga10xGpu, phys: u64, bytes: u64) -> Result<(), i32> {
    if bytes == 0 {
        return Ok(());
    }
    g.mem.zero(phys, bytes)
}

/// After a clean stop, build a new scrub channel. False when the old client is still
/// live or the new channel does not come up. `gp_put` is reset: the new GPFIFO starts
/// at 0, and a stale put would skip the first entries.
#[inline(never)]
pub(crate) fn rearm(g: &mut Ga10xGpu) -> bool {
    if g.scrub.client_live {
        return false;
    }
    if !release_resources(g) {
        return false;
    }
    if g.scrub.state == STATE_FAILED {
        g.scrub.state = STATE_UNINIT;
        g.scrub.needs_release = false;
        g.scrub.retire_clean = false;
        g.scrub.gp_put = 0;
        g.scrub.seq = 0;
        g.scrub.last_submit = 0;
    }
    activate(g)
}

/// Result of [`teardown`]. `waited` is the destruct wait. `client_stopped` is retire.
/// `reached` is the semaphore after that wait and before retire. `None`: not sampled.
pub(crate) struct ScrubDown {
    pub client_stopped: bool,
    pub waited: bool,
    pub reached: Option<u32>,
}

/// `waited` is true only when this teardown waited out an active submit, or when
/// nothing was submitted. A channel already in [`STATE_FAILED`] was not waited on.
#[inline(never)]
fn destruct_wait(g: &mut Ga10xGpu) -> (bool, Option<u32>) {
    let failed = g.scrub.state == STATE_FAILED;
    let can_wait = g.scrub.state == STATE_ACTIVE && g.scrub.ring.live && g.scrub.last_submit != 0;
    let wait_ok = if can_wait {
        wait_seq(g, g.scrub.last_submit, SCRUB_TIMEOUT_US).is_ok()
    } else {
        false
    };
    // After the wait, before retire. Retire would make [`sample`] return None.
    let reached = sample(g);
    (
        nv_rs_core::rmapi::channel::scrub_destruct_waited(failed, can_wait, wait_ok),
        reached,
    )
}

/// Tears down the CE scrubber channel and frees its GSP-RM client, VA space, VRAM, and DMA pages.
/// Stock `scrubberDestruct` waits out pending work, then the next load constructs again.
/// A failed wait still retires. The caller closes only when that wait did not finish.
#[inline(never)]
pub(crate) fn teardown(g: &mut Ga10xGpu) -> ScrubDown {
    let (waited, reached) = destruct_wait(g);
    if g.scrub.state != STATE_UNINIT
        || g.scrub.client_live
        || g.scrub.ring.live
        || scrub_vas_unretired(g)
    {
        g.scrub.vas_retry_after_ns = 0;
        let _ = retire(g);
    }
    // RMAPI handoff only depends on whether GSP-RM confirmed `SCRUB_CLIENT` stopped so no CE
    // writes remain in flight; if `SCRUB_VAS` TLB invalidation failed, `retire` retains the DMA
    // ring until `gsp.fini()` confirms `dma_closed`.
    let client_stopped = !g.scrub.client_live;
    ScrubDown {
        client_stopped,
        waited,
        reached,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;

    #[test]
    fn encode_scrub_push_writes_pipelined_fused_sem_to_scratch_buffer() {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(0x0007_00a1, gsp, || {
                let g = crate::ga10x::get(0x0007_00a1).unwrap();
                // Single-chunk 2 MiB scrub: 17 dwords, final LAUNCH_DMA fuses PIPELINED + FLUSH + SEM + DISABLE_PLC.
                let (dwords, covered) =
                    encode_scrub_push(g, 0x2_0000_0000, 0x20_0000, 7).expect("encode 2 MiB");
                assert_eq!((dwords, covered), (17, 0x20_0000));
                // SAFETY: `g` holds exclusive `&mut Ga10xGpu` under the test GPU lock, matching `encode_scrub_push`.
                let snap = unsafe { (&(*core::ptr::addr_of!(SCRUB_PB_WORDS)))[..dwords].to_vec() };
                assert_eq!(
                    snap[16],
                    ce::LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS | ce::LAUNCH_DMA_DISABLE_PLC
                );

                // Multi-chunk 1 GiB (2 x 512 MiB) scrub: intermediate chunk has no flush/sem, final fuses both.
                let (dwords2, covered2) =
                    encode_scrub_push(g, 0x2_0000_0000, 0x4000_0000, 8).expect("encode 1 GiB");
                assert_eq!((dwords2, covered2), (24, 0x4000_0000));
                // SAFETY: same exclusive test-GPU serialization as above.
                let snap2 = unsafe { (&(*core::ptr::addr_of!(SCRUB_PB_WORDS)))[..dwords2].to_vec() };
                assert_eq!(
                    snap2[12],
                    ce::LAUNCH_DMA_PHYS_MEMSET_PIPELINED | ce::LAUNCH_DMA_DISABLE_PLC
                );
                assert_eq!(
                    snap2[23],
                    ce::LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS | ce::LAUNCH_DMA_DISABLE_PLC
                );
            });
        });
    }

    #[cfg(test)]
    static SCRUB_FIXTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn quarantined_other_client_vas_does_not_hold_back_scrubber() {
        let _fixture_guard = SCRUB_FIXTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_gsp_regs(on: bool);
            fn fixture_tlb_invalidate_stuck(stuck: bool);
        }
        struct RegsReset;
        impl Drop for RegsReset {
            fn drop(&mut self) {
                unsafe { fixture_gsp_regs(false) };
            }
        }

        let gpu = 0x7777_00f2u32;
        let other_client = 0xc136_9999u32;
        let other_vas = 0x90f1_9999u32;
        let other_root = 0x0010_0000u64;
        let other_sid = 0x9999u64;
        let scrub_root_1 = 0x0011_0000u64;
        let scrub_sid_1 = 0x1111u64;
        let scrub_root_2 = 0x0012_0000u64;
        let scrub_sid_2 = 0x2222u64;

        let dma_pci = unsafe { fixture_pci_create() };
        assert!(!dma_pci.is_null());
        unsafe { fixture_gsp_regs(true) };
        let _reset = RegsReset;

        crate::ga10x_gsp::with_test_running_no_send_transport(|gsp| {
            crate::ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = crate::ga10x::get(gpu).expect("test gpu");
                g.sys.open(dma_pci, 0x1000).expect("open test syspool");

                // 1. Quarantine an unrelated client's VA space under a stuck TLB invalidate.
                objs::seed_test_vas(g, 0, other_client, 0, other_vas, other_root, other_sid);
                unsafe { fixture_tlb_invalidate_stuck(true) };
                objs::release_kernel_vas(g, other_client, other_vas);
                assert!(objs::is_vas_space_unretired(g, other_root, other_sid));

                // 2. Unstuck hardware invalidate without retiring the unrelated client's entry,
                // and also set unrelated `unretired_vas_oom = true`.
                // Retiring SCRUB_VAS MUST complete cleanly and free the scrubber ring even though
                // `other_client` still has a quarantined VAS entry and OOM fallback set.
                unsafe { fixture_tlb_invalidate_stuck(false) };
                objs::set_test_unretired_vas_oom(g, true);
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_1,
                    scrub_sid_1,
                );
                g.scrub.vas_root = scrub_root_1;
                g.scrub.vas_space_id = scrub_sid_1;
                g.scrub.vas_unretired = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 1");
                assert!(g.scrub.ring.live);

                assert!(retire(g));
                assert!(retired_clean(g));
                assert!(!unclean(g));
                assert!(
                    !g.scrub.ring.live,
                    "scrubber ring must be freed once SCRUB_VAS retires despite unrelated OOM flag"
                );
                assert!(
                    objs::is_vas_space_unretired(g, other_root, other_sid),
                    "scrubber cleanup must not touch or depend on unrelated client's quarantined VAS"
                );
                objs::set_test_unretired_vas_oom(g, false);

                // 3. Negative control: when SCRUB_VAS's OWN invalidate is stuck, retire fails closed,
                // retains the scrubber ring, and blocks rearm until SCRUB_VAS retires.
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_2,
                    scrub_sid_2,
                );
                g.scrub.vas_root = scrub_root_2;
                g.scrub.vas_space_id = scrub_sid_2;
                g.scrub.vas_unretired = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 2");

                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert!(!retire(g));
                assert!(!retired_clean(g));
                assert!(unclean(g));
                assert!(
                    !client_may_write(g),
                    "stopped SCRUB_CLIENT with quarantined SCRUB_VAS must not report client_may_write"
                );
                assert_eq!(
                    take_fault(g),
                    Some(true),
                    "take_fault (needs_release) must report client stopped even when SCRUB_VAS is quarantined"
                );
                assert_eq!(
                    take_fault(g),
                    None,
                    "take_fault must defer quarantined SCRUB_VAS retries during cooldown once client stopped"
                );
                assert!(!retired_clean(g));
                assert!(unclean(g));
                assert!(
                    g.scrub.ring.live,
                    "scrubber ring must be retained while SCRUB_VAS TLB invalidate is stuck"
                );
                assert!(!rearm(g), "rearm must refuse while SCRUB_VAS is still quarantined");

                // Negative control: when SCRUB_CLIENT is still live, both `client_may_write`
                // and `take_fault` report that the client may still write.
                g.scrub.client_live = true;
                assert!(client_may_write(g));
                g.scrub.needs_release = true;
                assert_eq!(take_fault(g), Some(false));
                g.scrub.client_live = false;

                // 4. Even after TLB invalidate unstucks, cooldown suppresses immediate
                // settlement retries; once the fixture clock reaches the deadline, take_fault
                // retires SCRUB_VAS cleanly without draining unrelated clients' quarantined VAS or
                // clearing `unretired_vas_oom`.
                let base_ns = 10_000_000_000u64;
                let clock = ga10x_gsp::TestClockGuard::set(base_ns);
                g.scrub.vas_retry_after_ns = base_ns + VAS_RETRY_COOLDOWN_NS;
                objs::set_test_unretired_vas_oom(g, true);
                unsafe { fixture_tlb_invalidate_stuck(false) };
                clock.advance_to(base_ns + VAS_RETRY_COOLDOWN_NS - 1);
                assert_eq!(take_fault(g), None);
                assert!(g.scrub.ring.live);
                clock.advance_to(base_ns + VAS_RETRY_COOLDOWN_NS);
                assert_eq!(take_fault(g), Some(true));
                drop(clock);
                assert!(retired_clean(g));
                assert!(!unclean(g));
                assert!(!client_may_write(g));
                assert!(!g.scrub.ring.live);
                // `unretired_vas_oom` must still be set until cleared below.
                assert!(objs::is_vas_space_unretired(g, 0x9999_0000, 0x1));
                objs::set_test_unretired_vas_oom(g, false);
                assert!(!objs::is_vas_space_unretired(g, scrub_root_2, scrub_sid_2));
                assert!(
                    objs::is_vas_space_unretired(g, other_root, other_sid),
                    "scrubber scoped retry must not drain unrelated client's quarantined VAS under OOM"
                );

                // 4b. On teardown, a stuck SCRUB_VAS invalidation retains the DMA ring while still
                // reporting `client_stopped == true` to RMAPI once `SCRUB_CLIENT` has stopped.
                let scrub_root_td = 0x3_0000_u64;
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_td,
                    0x3333,
                );
                g.scrub.vas_root = 0; // Also verify partial-init root capture before release.
                g.scrub.vas_space_id = 0;
                g.scrub.vas_unretired = false;
                g.scrub.client_live = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring teardown");
                unsafe { fixture_tlb_invalidate_stuck(true) };
                let down = teardown(g);
                assert!(
                    down.client_stopped,
                    "teardown must report client_stopped when SCRUB_CLIENT stopped despite VAS quarantine"
                );
                assert!(
                    g.scrub.ring.live,
                    "teardown must still retain DMA ring while SCRUB_VAS invalidation is stuck"
                );
                assert_eq!(g.scrub.vas_root, scrub_root_td);
                unsafe { fixture_tlb_invalidate_stuck(false) };
                g.scrub.vas_retry_after_ns = 0;
                assert!(retire(g));
                assert!(!g.scrub.ring.live);

                // 5. If an unrelated global `retry_unretired_vas(g, 0, 0)` retires SCRUB_VAS
                // (even with space_id == 0) and another client subsequently reuses the same
                // physical root page and gets quarantined, `rearm(g)` MUST still release the
                // scrubber's retained buffers without blocking on the recycled root.
                let scrub_root_3 = 0x4_0000_u64;
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_3,
                    0,
                );
                g.scrub.vas_root = scrub_root_3;
                g.scrub.vas_space_id = 0;
                g.scrub.vas_unretired = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 3");

                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert!(!retire(g));
                assert!(g.scrub.ring.live);
                assert!(g.scrub.vas_unretired);

                unsafe { fixture_tlb_invalidate_stuck(false) };
                assert_eq!(objs::retry_unretired_vas(g, 0, 0), Some(true));
                assert!(
                    !g.scrub.vas_unretired,
                    "retire_vas must clear scrubber vas_unretired on global retirement"
                );
                // Another client reuses the exact same physical root page `scrub_root_3` and fails invalidate.
                objs::seed_test_vas(g, 2, 0xc1e0_0099, 0, 0xbaba_0099, scrub_root_3, 0x9999);
                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert!(!objs::release_kernel_vas(g, 0xc1e0_0099, 0xbaba_0099));
                assert!(objs::is_vas_space_unretired(g, scrub_root_3, 0));

                // Retained ring is still live until `rearm(g)` releases it prior to re-init,
                // and must NOT block on the other client's recycled root quarantine.
                assert!(g.scrub.ring.live);
                let _ = rearm(g);
                assert!(
                    !g.scrub.ring.live,
                    "rearm must release retained scrubber ring even after recycled root quarantine"
                );
                unsafe { fixture_tlb_invalidate_stuck(false) };

                // 6. Retained partial-init SCRUB_VAS (e.g. page-directory control timed out, so
                // `retained == true` and live lookup returns None) with `g.scrub.vas_root == 0`:
                // cleanup must capture its root directly from `release_kernel_vas_returning_quarantined`
                // so the next scoped retry can invalidate and retire it once hardware recovers.
                let scrub_root_retained = 0x5_0000_u64;
                objs::seed_test_retained_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_retained,
                );
                assert_eq!(objs::vas_root_and_space_id(g, SCRUB_CLIENT, SCRUB_VAS), None);
                g.scrub.vas_root = 0;
                g.scrub.vas_space_id = 0;
                g.scrub.vas_unretired = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring retained");

                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert!(!retire(g));
                assert!(g.scrub.vas_unretired);
                assert_eq!(g.scrub.vas_root, scrub_root_retained);
                assert!(g.scrub.ring.live);

                unsafe { fixture_tlb_invalidate_stuck(false) };
                g.scrub.vas_retry_after_ns = 0;
                assert!(retire(g));
                assert!(!g.scrub.vas_unretired);
                assert_eq!(g.scrub.vas_root, 0);
                assert!(!g.scrub.ring.live);

                assert!(g.sys.close());
                objs::release_all(g);
            });
        });
        assert_eq!(unsafe { fixture_pci_close(dma_pci) }, 0);
    }

    #[test]
    fn checked_zero_vram_distinguishes_stopped_client_from_vas_retirement() {
        let _fixture_guard = SCRUB_FIXTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_gsp_regs(on: bool);
            fn fixture_tlb_invalidate_stuck(stuck: bool);
        }
        struct RegsReset;
        impl Drop for RegsReset {
            fn drop(&mut self) {
                unsafe { fixture_gsp_regs(false) };
            }
        }

        let gpu = 0x7777_00f3u32;
        let dma_pci = unsafe { fixture_pci_create() };
        assert!(!dma_pci.is_null());
        unsafe { fixture_gsp_regs(true) };
        let _reset = RegsReset;

        let mut free_fail = [0u8; 16];
        fw::wr32(&mut free_fail, 12, 0x65).unwrap(); // NV_ERR_TIMEOUT
        let free_ok = [0u8; 16]; // NV_OK
        let replies: &[(u32, &[u8])] = &[
            (fw::function::FREE, &free_fail),
            (fw::function::FREE, &free_fail),
            (fw::function::FREE, &free_ok),
            (fw::function::FREE, &free_ok),
        ];

        crate::ga10x_gsp::with_test_rm_replies(replies, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu, gsp, || {
                let g = crate::ga10x::get(gpu).expect("test gpu");
                g.sys.open(dma_pci, 0x1000).expect("open test syspool");

                let scrub_root_1 = 0x6_0000_u64;
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_1,
                    0x6666,
                );
                g.scrub.vas_root = scrub_root_1;
                g.scrub.vas_space_id = 0x6666;
                g.scrub.vas_unretired = false;
                g.scrub.client_live = true;
                g.scrub.chan_live = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 1");

                // 1. Active scrubber hits CE error and GSP-RM fails to free SCRUB_CLIENT:
                // must fail closed without CPU fallback.
                g.set_scrub_rc_for_test();
                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert_eq!(zero_vram(g, 0x1000, 0x1000), Err(EIO));
                assert_eq!(g.scrub.state, STATE_FAILED);
                assert!(g.scrub.client_live);
                assert!(g.scrub.ring.live);

                // 2. Inactive scrubber with client still live and rm_free still failing:
                // must fail closed with ETIMEDOUT.
                assert_eq!(zero_vram(g, 0x1000, 0x1000), Err(ETIMEDOUT));
                assert!(g.scrub.client_live);
                assert!(g.scrub.ring.live);

                // 3. GSP-RM now confirms SCRUB_CLIENT stopped, while SCRUB_VAS TLB invalidate
                // is still stuck: CPU fallback MUST succeed, old backing stays retained, and
                // CE rearm stays blocked.
                assert_eq!(zero_vram(g, 0x1000, 0x1000), Ok(()));
                assert!(!g.scrub.client_live);
                assert!(g.scrub.vas_unretired);
                assert!(
                    g.scrub.ring.live,
                    "old scrubber ring must stay retained while SCRUB_VAS is quarantined"
                );
                assert!(
                    !rearm(g),
                    "rearm must stay blocked while SCRUB_VAS is quarantined"
                );

                // 4. Subsequent inactive zero_vram while VAS is still quarantined still falls
                // back to CPU zeroing without releasing the ring.
                assert_eq!(zero_vram(g, 0x2000, 0x1000), Ok(()));
                assert!(g.scrub.ring.live);
                assert!(g.scrub.vas_unretired);

                // 5. Once TLB invalidation recovers and cooldown expires, zero_vram
                // opportunistically frees the retained ring and clears vas_unretired
                // while zeroing on CPU.
                // Model consumed settlement without draining the preloaded FREE reply for case 6.
                g.scrub.needs_release = false;
                assert!(vas_retire_pending(g));
                let base_ns = 20_000_000_000u64;
                let clock = ga10x_gsp::TestClockGuard::set(base_ns);
                g.scrub.vas_retry_after_ns = base_ns + VAS_RETRY_COOLDOWN_NS;
                unsafe { fixture_tlb_invalidate_stuck(false) };
                clock.advance_to(base_ns + VAS_RETRY_COOLDOWN_NS - 1);
                assert_eq!(zero_vram(g, 0x3000, 0x1000), Ok(()));
                assert!(g.scrub.vas_unretired);
                clock.advance_to(base_ns + VAS_RETRY_COOLDOWN_NS);
                assert_eq!(zero_vram(g, 0x3000, 0x1000), Ok(()));
                drop(clock);
                assert!(!g.scrub.vas_unretired);
                assert!(!g.scrub.ring.live);
                assert!(retired_clean(g));
                assert!(g.scrub.needs_release);

                // 6. Active scrubber hits CE error, GSP-RM confirms client stopped, and VAS
                // invalidation fails on the same call: must immediately fall back to CPU zeroing
                // while retaining old backing and blocking rearm.
                let scrub_root_2 = 0x7_0000_u64;
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    scrub_root_2,
                    0x7777,
                );
                g.scrub.vas_root = scrub_root_2;
                g.scrub.vas_space_id = 0x7777;
                g.scrub.vas_unretired = false;
                g.scrub.client_live = true;
                g.scrub.chan_live = false;
                g.scrub.state = STATE_ACTIVE;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 2");

                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert_eq!(zero_vram(g, 0x4000, 0x1000), Ok(()));
                assert_eq!(g.scrub.state, STATE_FAILED);
                assert!(!g.scrub.client_live);
                assert!(g.scrub.vas_unretired);
                assert!(g.scrub.ring.live);
                assert!(!rearm(g));

                unsafe { fixture_tlb_invalidate_stuck(false) };
                g.scrub.vas_retry_after_ns = 0;
                assert!(retire(g));
                assert!(!g.scrub.ring.live);
                g.clear_scrub_rc();

                // 7. Global retry clearing `vas_unretired` while backing remains retained lets
                // the next `take_fault` finish releasing the ring immediately without waiting
                // for the invalidation retry cooldown.
                let global_root = 0x5_0000_u64;
                objs::seed_test_vas(
                    g,
                    1,
                    SCRUB_CLIENT,
                    SCRUB_DEVICE,
                    SCRUB_VAS,
                    global_root,
                    0x5555,
                );
                g.scrub.vas_root = global_root;
                g.scrub.vas_space_id = 0x5555;
                g.scrub.vas_unretired = false;
                g.scrub.client_live = false;
                g.scrub.chan_live = false;
                g.scrub.needs_release = false;
                g.scrub.retire_clean = false;
                g.scrub.state = STATE_FAILED;
                g.sys
                    .alloc_dma_buf(&mut g.scrub.ring, 0x1000)
                    .expect("alloc test scrub ring 7");
                unsafe { fixture_tlb_invalidate_stuck(true) };
                assert!(!release_resources(g));
                assert!(g.scrub.vas_unretired);
                unsafe { fixture_tlb_invalidate_stuck(false) };
                let clock = ga10x_gsp::TestClockGuard::set(g.scrub.vas_retry_after_ns - 1);
                assert!(objs::retry_unretired_vas_scoped(g, global_root, 0x5555));
                assert!(!g.scrub.vas_unretired);
                assert!(g.scrub.ring.live);
                assert_eq!(take_fault(g), Some(true));
                drop(clock);
                assert!(!g.scrub.ring.live);
                assert!(retired_clean(g));

                assert!(g.sys.close());
                objs::release_all(g);
            });
        });
        assert_eq!(unsafe { fixture_pci_close(dma_pci) }, 0);
    }
}
