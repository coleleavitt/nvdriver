//! GA10x kernel-side RM objects: what NVIDIA's kernel side does itself for channel groups, context shares,
//! channels, GR objects and VA spaces on a GPU run by GSP-RM (open-gpu-kernel-modules 580.178.04:
//! `kernel_channel_group_api.c`, `kernel_channel_group_gv100.c`, `kernel_ctxshare.c`, `kernel_channel.c`,
//! `kernel_graphics_object.c`, `kernel_graphics_context.c`, `vaspace_api.c`, `subdevice_ctrl_timer_kernel.c`), checked
//! call by call against NVIDIA's open 580.178.04 modules running the same CUDA programs on an RTX 3090. GSP-RM gets
//! the objects; the kernel side gives them their memory (instance blocks, method buffers, GR context buffers, page
//! directories) and answers the controls that are its own.
//!
//! All entry points run under the RM API node's lock.
use core::ffi::c_void;

use crate::dma::LinuxDma;
use crate::ga10x::{is_ga10x_ambiguous_staged, Ga10xGpu};
use crate::ga10x_gsp::{self, DmaBuf, EBUSY, EINVAL, ENOMEM, ENOSPC};
use crate::kernel_vec::KernelVec;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gsp_xid::ChannelProcess;
use nv_rs_core::uvm::channel_stop::{self, ChannelStop};

unsafe extern "C" {
    fn nv_rs_rmapi_os_kernel_write(
        gpu_id: u32,
        token: u64,
        offset: u64,
        bytes: *const u8,
        length: usize,
    ) -> u32;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_os_capable_admin() -> bool;
    pub(crate) fn nv_rs_os_tgid() -> u32;
    fn nv_rs_current_comm(out: *mut u8, len: usize);
    fn nv_rs_os_cpu_clock(which: u32) -> u64;
}

const CHIDS: usize = 2048;
const MAX_CHAN: usize = CHIDS;
// gpu_nice can track every channel and channel group of one GPU, so none of them is left without a policy.
// A CUDA context takes 16 channels in 3 groups, so 256 groups are enough for 85 contexts.
const MAX_TSG: usize = nv_rs_core::gpu_nice::MAX_TRACKED_TSGS;
const _: () = assert!(MAX_CHAN <= nv_rs_core::gpu_nice::MAX_TRACKED_CHANNELS);
// every channel of the GPU fits in UVM's fault-handler instance table (`uvm_r620`), so a registration is never refused
// for want of an entry while its channels are live
const _: () = assert!(MAX_CHAN <= nv_rs_core::uvm::r620_service::INSTANCE_TABLE_ENTRIES);
const MAX_SHARE: usize = 1024;
const MAX_VAS: usize = 256;
const CHID_MIN: usize = 8;
/// `sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS)` in R620+ (`nvos.h:2912-2923`):
/// `internalFlags` sits at byte offset 28 (`+0x1c`), absent in 20-byte R580 / 28-byte R615 params.
const TSG_ALLOC_PARAMS_620: usize = 32;
const TSG_INTERNAL_FLAGS_OFFSET: usize = 28;
/// Counting hash buckets tracking channel-referenced memory handles (`userd_mem` / `err_mem`)
/// so `channel_using_memory` rejects the 99.9% unattached allocations in O(1).
const CHAN_MEM_BUCKETS: usize = 1024;

#[inline]
fn chan_mem_bucket(client: u32, memory: u32) -> usize {
    let h = client.wrapping_mul(0x9e37_79b1) ^ memory.wrapping_mul(0x85eb_ca77);
    ((h ^ (h >> 11)) as usize) & (CHAN_MEM_BUCKETS - 1)
}

const ST_BUSY_RETRY: u32 = nv_rs_core::rmapi::status::BUSY_RETRY.0;
const ST_INSERT_DUPLICATE_NAME: u32 = nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME.0;
const ST_NO_MEMORY: u32 = 0x51;
#[cfg(test)]
const ST_INSUFFICIENT_RESOURCES: u32 = 0x1a;
const ST_INSUFFICIENT_PERMISSIONS: u32 = 0x1b;
const ST_INVALID_ARGUMENT: u32 = 0x1f;
const ST_INVALID_CHANNEL: u32 = nv_rs_core::rmapi::status::INVALID_CHANNEL.0;
const ST_INVALID_STATE: u32 = 0x40;
const ST_NOT_SUPPORTED: u32 = 0x56;
pub(crate) const ST_OBJECT_NOT_FOUND: u32 = 0x57;
const ST_OUT_OF_RANGE: u32 = 0x5b;

/// Reserved high-VA region inside the 40-bit GR VA range (`960 GiB .. 1020 GiB`) for
/// kernel-mapped GR context buffers (global buffers at `KERNEL_CTX_VA_START`, per-TSG buffers
/// indexed by TSG slot at `KERNEL_CTX_TSG_VA_BASE`). Must stay within 40 bits because GR
/// context-buffer registers truncate VAs to 40 bits, and stops below `0xff_0000_0000` so
/// userspace (`libnvidia-eglcore.so`) can still reserve the top-of-40-bit guard page at
/// `0x0000_00ff_ffff_0000`.
pub(crate) const KERNEL_CTX_VA_START: u64 = 0x0000_00f0_0000_0000;
pub(crate) const KERNEL_CTX_TSG_VA_BASE: u64 = 0x0000_00f1_0000_0000;
pub(crate) const KERNEL_CTX_VA_END: u64 = 0x0000_00fe_ffff_ffff;

#[derive(Clone, Copy)]
struct Tsg {
    client: u32,
    handle: u32,
    /// True for kernel-synthesized implicit TSGs created for standalone channels;
    /// excluded from explicit handle lookups so client TSG handles can never collide.
    implicit: bool,
    /// Caller admin privilege (`CAP_SYS_ADMIN`) recorded at TSG creation; channels joining
    /// this TSG must match so GR context promotion maps the right access map for all members.
    privileged: bool,
    engine: u32,
    vas: u32,
    mthd_size: u32,
    mthd: [u64; 2],
    ctx_promoted: bool,
    ctx: [u64; 3],
    ctx_size: [u64; 3],
    /// Kernel-managed VA space root and GPU VAs where per-TSG `ctx[0..3]` were mapped (0 = unmapped).
    ctx_map_root: u64,
    ctx_map_va: [u64; 3],
    ctx_map_len: [u64; 3],
    /// The 64 subcontext ids in use.
    subctx: u64,
    /// `hObjectError` the client gave the TSG (`NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` +0,
    /// `KernelChannelGroupApi::hErrorContext`); 0 for none and for an implicit TSG. A channel allocated in the TSG
    /// without one of its own takes it ([`Objects::tsg_error_context`]).
    h_error: u32,
}

fn promotion_may_own_backing(reply: Result<u32, (i32, bool)>) -> bool {
    reply == Ok(0) || is_ga10x_ambiguous_staged(reply)
}

impl Tsg {
    fn is_empty(&self) -> bool {
        self.handle == 0 && self.ctx_map_root == 0
    }

    /// Keeps the GR context buffers on the group because the GPU may still reach them (stock divergence SD-91).
    fn retain_gr_backing(
        &mut self,
        pages: [u64; 3],
        sizes: [u64; 3],
        root: u64,
        va: [u64; 3],
        len: [u64; 3],
    ) {
        self.ctx = pages;
        self.ctx_size = sizes;
        self.ctx_map_root = root;
        self.ctx_map_va = va;
        self.ctx_map_len = len;
    }

    fn clear_gr_backing(&mut self) {
        self.clear_gr_mapping();
        for k in 0..3 {
            // Avoid LLVM lowering zeroing loops in kernel-object code to a `memset` libcall.
            self.ctx[k] = core::hint::black_box(0);
            self.ctx_size[k] = core::hint::black_box(0);
        }
    }

    /// Forgets where the GR context buffers are mapped; the group keeps the buffers.
    fn clear_gr_mapping(&mut self) {
        self.ctx_map_root = 0;
        for k in 0..3 {
            self.ctx_map_va[k] = core::hint::black_box(0);
            self.ctx_map_len[k] = core::hint::black_box(0);
        }
    }
}

#[derive(Clone, Copy)]
struct Chan {
    client: u32,
    handle: u32,
    /// RM parent handle (`tsg` for TSG channels, `device` for standalone channels).
    parent: u32,
    /// Parent TSG handle (`0xa06c`), or `0` for standalone Device-parented channels
    /// (used by NVENC/NVDEC/NVJPG/OFA and non-TSG Vulkan/CUDA clients).
    tsg: u32,
    /// Non-zero (`slot + 1`) when a standalone Device-parented GR channel created a local TSG tracking slot.
    internal_tsg_slot: u16,
    /// `NV2080_ENGINE_TYPE_*` for this channel (standalone or TSG).
    engine: u32,
    /// Bound `FERMI_VASPACE_A` handle (from `hContextShare`, `hVASpace`, parent TSG, or `DEV_DEFAULT_VAS`).
    vas: u32,
    chid: u32,
    inst: u64,
    /// Kernel-owned method buffer for standalone Device-parented channels (`0` when TSG-owned).
    own_mthd: u64,
    own_mthd_size: u32,
    /// Kernel-allocated Falcon engine context buffer for NVDEC/NVENC/NVJPG/OFA (`kflcnAllocContext`).
    flcn_ctx_pa: u64,
    /// Root it is mapped in (0: not mapped, or the root has retired and the mapping went with it).
    flcn_ctx_root: u64,
    /// GPU VA it was mapped at (0: never mapped). It outlasts the root: a repeated promotion names it again.
    flcn_ctx_va: u64,
    flcn_ctx_size: u64,
    flcn_ctx_promoted: bool,
    /// The error notifier's system-memory allocation (nvdriver's OS token), 0 = none.
    err: u64,
    /// Byte offset inside the error notifier allocation (non-zero when bound via `NV01_CONTEXT_DMA`).
    err_off: u64,
    /// True when the error notifier resides in VRAM (`err_pa` is FB physical offset).
    err_vram: bool,
    err_pa: u64,
    err_size: u64,
    /// Notifier index for `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` (default 1,
    /// updated by `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX`).
    notif_index: u32,
    /// The client's memory objects GSP-RM has the addresses of: USERD (`hUserdMemory[0]`) and the error notifier
    /// (`hObjectError` backing memory, 0 = none). The channel goes before either of them (`channel_using_memory`).
    userd_pa: u64,
    userd_mem: u32,
    err_mem: u32,
    /// Original `NV01_CONTEXT_DMA` (`0x0002`) handle and monotonic `gpu::Table` entry identity
    /// from `hObjectError`, or `0` if none / direct memory.
    err_ctxdma: u32,
    err_ctxdma_id: u64,
    /// Monotonic channel insertion sequence (`>= 1`, `0` when free) preserving stock
    /// `kfifoChannelListAppend` TSG membership order even when freed slots are reused.
    alloc_seq: u64,
    /// True when allocated with `NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE` (root/kernel).
    privileged: bool,
    /// The `ProcessID` the channel was allocated with (`KernelChannel::ProcessID`) and that process's name then: the
    /// process its Xid lines name.
    process: ChannelProcess,
    /// Live UVM retains of this channel (the GSP counterpart of the RMAPI
    /// table's `uvm_pin`): while non-zero, `chan_release` defers freeing the
    /// instance block and ChID so the address published to UVM cannot dangle.
    uvm_retain_count: u32,
    /// A free arrived while `uvm_retain_count` was non-zero; the release
    /// completes when the last retain is unpinned.
    free_deferred: bool,
    /// True once the host mirror was dropped after an unconfirmed GSP-RM free: firmware-owned
    /// backing memory stays retained until `client_free`/`release_all`, while the entry is no
    /// longer eligible for host-side control lookup or TSG error-notifier fan-out.
    host_retired: bool,
    /// ALLOC was ambiguous and FREE did not confirm removal. Reserve the ChID
    /// and memory dependencies, but never expose this slot as a usable channel.
    alloc_pending: bool,
    /// Allocated in its TSG with one of the TSG's `FERMI_CONTEXT_SHARE_A` (`hContextShare`): it runs in subcontext
    /// (VEID) `subctx`, the share's id (`pKernelCtxShareApi->pShareData->subctxId`).
    in_subctx: bool,
    subctx: u32,
    /// `NVOS04_FLAGS_GROUP_CHANNEL_RUNQUEUE` (bit 4) of the allocation flags (`KernelChannel::runqueue`,
    /// `kernel_channel.c:227`): which of its engine's PBDMAs the channel runs on.
    runqueue: u32,
}

#[derive(Clone, Copy)]
struct Share {
    client: u32,
    handle: u32,
    tsg: u32,
    vas: u32,
    id: u32,
}

#[derive(Clone, Copy)]
struct Vas {
    client: u32,
    /// Parent handle used when GSP-RM allocated `gsp_handle` (e.g. `Device` handle), so
    /// [`reconcile_retained_handle`] can target the exact `(client, parent, gsp_handle)` key.
    parent: u32,
    handle: u32,
    /// GSP-RM `FERMI_VASPACE_A` handle (equals `handle` for explicit VA spaces, or an internal
    /// `0x5b00_0000 | slot` handle when backing a `Device`'s implicit default VA space).
    gsp_handle: u32,
    /// Set when `COPY_SERVER_RESERVED_PDES` was published to GSP-RM and its reply failed or timed
    /// out: the PD root must stay allocated until confirmed object/client free (or GPU stop) plus
    /// FB flush + TLB invalidate, and is excluded from all live handle lookups and `vas_dup`.
    retained: bool,
    root: u64,
    /// Monotonic RM VA-space identity (`SpaceEntry::space_id` or `Entry::default_space_id`,
    /// `0` for internal golden/untracked spaces), preventing stale pending cleanups from acting
    /// on a recycled root page owned by another client.
    space_id: u64,
}

impl Vas {
    const EMPTY: Self = Self {
        client: 0,
        parent: 0,
        handle: 0,
        gsp_handle: 0,
        retained: false,
        root: 0,
        space_id: 0,
    };

    #[inline]
    fn is_live(&self) -> bool {
        self.handle != 0 && self.root != 0 && !self.retained
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.handle == 0 && self.root == 0 && !self.retained
    }
}

/// The GR context buffers of one released TSG, or the Falcon context buffer of one channel, whose unmap or TLB
/// invalidation failed, so the GPU may still reach them through `root` (stock divergence SD-91). `root == 0`: a free
/// slot.
#[derive(Clone, Copy)]
struct UnretiredGrBacking {
    root: u64,
    pages: [u64; 3],
    sizes: [u64; 3],
}

/// The kernel-side object tables of one GA10x GPU. Valid all-zero.
pub(crate) struct Objects {
    tsg: [Tsg; MAX_TSG],
    /// One past the last occupied `tsg` slot.
    tsg_end: usize,
    chan: [Chan; MAX_CHAN],
    /// One past the last occupied `chan` slot. Hardware ChIDs are independent.
    chan_end: usize,
    /// Total active channel memory attachments (`userd_mem` + `err_mem`) and per-bucket counts.
    chan_mem_count: u32,
    chan_mem_buckets: [u16; CHAN_MEM_BUCKETS],
    share: [Share; MAX_SHARE],
    /// One past the last occupied `share` slot.
    share_end: usize,
    vas: [Vas; MAX_VAS],
    /// One past the last occupied `vas` slot.
    vas_end: usize,
    retired_vas: [(u64, u64); MAX_VAS],
    next_retired_vas: usize,
    /// Quarantined `(root, space_id)` VA spaces whose `vas_release` TLB invalidation failed:
    /// dynamically backed so every unretired root retains an owned recovery record until a
    /// subsequent flush + TLB invalidate confirms retirement and frees its page tables.
    unretired_vas: KernelVec<(u64, u64)>,
    /// Defensive fallback set only if kernel-heap growth fails when quarantining a root;
    /// forces global TLB invalidation on retry.
    unretired_vas_oom: bool,
    /// GR and Falcon context buffers whose unmap or TLB invalidation failed; reclaimed inside `retire_vas(root)` right
    /// before the root they are mapped in is freed for reuse, or during `release_all` at stop (stock divergence SD-91).
    unretired_gr_backing: KernelVec<UnretiredGrBacking>,
    chids: [u64; CHIDS / 64],
    next_chan_seq: u64,
    /// Cached `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`engDesc`, `ctxBufferSize`).
    flcn_loaded: bool,
    flcn_count: usize,
    flcn_desc: [u32; 32],
    flcn_ctx_size: [u32; 32],
}

impl Objects {
    fn active_tsgs(&self) -> &[Tsg] {
        &self.tsg[..self.tsg_end]
    }

    fn note_tsg_used(&mut self, slot: usize) {
        self.tsg_end = self.tsg_end.max(slot + 1);
    }

    fn shrink_tsg_end(&mut self) {
        while self.tsg_end > 0 && self.tsg[self.tsg_end - 1].is_empty() {
            self.tsg_end -= 1;
        }
    }

    fn free_tsg_slot(&self) -> Option<usize> {
        self.tsg.iter().position(Tsg::is_empty)
    }

    fn reserve_unretired_gr_backing_slot(&mut self) -> bool {
        let active_unretired = self
            .unretired_gr_backing
            .iter()
            .filter(|e| e.root != 0)
            .count();
        let live_mapped_tsgs = self
            .active_tsgs()
            .iter()
            .filter(|t| t.handle != 0 && t.ctx_map_root != 0)
            .count();
        let mapped_falcons = self.active_channels().iter().filter(|c| c.flcn_ctx_root != 0).count();
        let Some(needed) = active_unretired
            .checked_add(live_mapped_tsgs)
            .and_then(|n| n.checked_add(mapped_falcons))
            .and_then(|n| n.checked_add(1))
        else {
            return false;
        };
        self.unretired_gr_backing.reserve_total(needed)
    }

    fn active_channels(&self) -> &[Chan] {
        &self.chan[..self.chan_end]
    }

    fn note_chan_used(&mut self, slot: usize) {
        self.chan_end = self.chan_end.max(slot + 1);
    }

    fn shrink_chan_end(&mut self) {
        while self.chan_end > 0 && self.chan[self.chan_end - 1].handle == 0 {
            self.chan_end -= 1;
        }
    }

    fn active_shares(&self) -> &[Share] {
        &self.share[..self.share_end]
    }

    fn note_share_used(&mut self, slot: usize) {
        self.share_end = self.share_end.max(slot + 1);
    }

    fn shrink_share_end(&mut self) {
        while self.share_end > 0 && self.share[self.share_end - 1].handle == 0 {
            self.share_end -= 1;
        }
    }

    fn active_vas(&self) -> &[Vas] {
        &self.vas[..self.vas_end]
    }

    fn active_vas_mut(&mut self) -> &mut [Vas] {
        &mut self.vas[..self.vas_end]
    }

    fn note_vas_used(&mut self, slot: usize) {
        self.vas_end = self.vas_end.max(slot + 1);
    }

    fn shrink_vas_end(&mut self) {
        while self.vas_end > 0 && self.vas[self.vas_end - 1].is_empty() {
            self.vas_end -= 1;
        }
    }

    #[inline]
    fn chan_mem_add(&mut self, client: u32, memory: u32) {
        if memory == 0 {
            return;
        }
        let b = chan_mem_bucket(client, memory);
        self.chan_mem_buckets[b] = self.chan_mem_buckets[b].saturating_add(1);
        self.chan_mem_count = self.chan_mem_count.saturating_add(1);
    }

    #[inline]
    fn chan_mem_remove(&mut self, client: u32, memory: u32) {
        if memory == 0 {
            return;
        }
        let b = chan_mem_bucket(client, memory);
        self.chan_mem_buckets[b] = self.chan_mem_buckets[b].saturating_sub(1);
        self.chan_mem_count = self.chan_mem_count.saturating_sub(1);
    }

    #[inline]
    fn chan_mem_may_exist(&self, client: u32, memory: u32) -> bool {
        memory != 0
            && self.chan_mem_count != 0
            && self.chan_mem_buckets[chan_mem_bucket(client, memory)] != 0
    }

    fn find_channel_using_memory(&self, client: u32, memory: u32) -> Option<(u32, u32)> {
        if !self.chan_mem_may_exist(client, memory) {
            return None;
        }
        // Free-deferred slots are not users: their handles may already name a replacement channel, and
        // freeing this memory must not free that channel.
        self.active_channels()
            .iter()
            .find(|c| {
                c.handle != 0
                    && !c.free_deferred
                    && c.client == client
                    && (c.userd_mem == memory || c.err_mem == memory)
            })
            .map(|c| (c.handle, c.parent))
    }

    /// Returns `true` if any live or retained `Vas` entry for `client` occupies `handle` either
    /// as its logical tracking handle or as its underlying GSP-RM firmware handle (`gsp_handle`).
    fn has_vas_entry(&self, client: u32, handle: u32) -> bool {
        self.active_vas().iter().any(|v| {
            !v.is_empty() && v.client == client && (v.handle == handle || v.gsp_handle == handle)
        })
    }

    fn free_vas_slot(&self) -> Option<usize> {
        self.vas.iter().position(Vas::is_empty)
    }

    fn tsg(&mut self, client: u32, handle: u32) -> Option<usize> {
        self.active_tsgs()
            .iter()
            .position(|t| !t.implicit && t.handle != 0 && t.client == client && t.handle == handle)
    }

    /// The error context a channel allocated under `client`'s `parent` inherits when it names none: the TSG's
    /// `hObjectError` when `parent` is one of the client's TSGs, else 0. Stock `kchannelConstruct_IMPL`
    /// (kernel_channel.c:511-517 of 580.178.04) takes `pKernelChannelGroupApi->hErrorContext` for a NULL
    /// `hObjectError`.
    pub(crate) fn tsg_error_context(&mut self, client: u32, parent: u32) -> u32 {
        self.tsg(client, parent).map_or(0, |t| self.tsg[t].h_error)
    }

    fn chan_tsg(&mut self, c: usize) -> Option<usize> {
        let ch = self.chan[c];
        if ch.internal_tsg_slot != 0 {
            let ts = (ch.internal_tsg_slot - 1) as usize;
            if ts < MAX_TSG && self.tsg[ts].handle != 0 && self.tsg[ts].client == ch.client {
                return Some(ts);
            }
            return None;
        }
        if ch.tsg != 0 {
            self.tsg(ch.client, ch.tsg)
        } else {
            None
        }
    }

    fn channel_slot(&self, client: u32, handle: u32) -> Option<usize> {
        // A free-deferred slot keeps its client/handle for its registration in
        // UVM's instance table (`channel_gone_registration`), but it is
        // already retired: skipping it here lets a reused handle allocate while the
        // deferred release waits for the last unpin, and keeps the pending-release
        // and obj_free lookups from matching the deferred slot first.
        self.active_channels()
            .iter()
            .position(|c| c.handle != 0 && !c.free_deferred && c.client == client && c.handle == handle)
    }

    fn chan(&self, client: u32, handle: u32) -> Option<usize> {
        self.channel_slot(client, handle).filter(|&i| !self.chan[i].alloc_pending)
    }

    fn live_chan(&self, client: u32, handle: u32) -> Option<usize> {
        self.chan(client, handle).filter(|&i| !self.chan[i].host_retired)
    }

    pub(crate) fn channel_tsg(&self, client: u32, handle: u32) -> Option<u32> {
        self.chan(client, handle).map(|i| self.chan[i].tsg)
    }

    /// The next live member of `client`'s TSG `tsg` after `prev_seq` and at most `limit` in membership insertion
    /// order (`alloc_seq`), as stock walks `pKernelChannelGroup->pChanList` (`kfifoChannelListAppend`):
    /// `(alloc_seq, slot)`.
    fn next_tsg_member(&self, client: u32, tsg: u32, prev_seq: u64, limit: u64) -> Option<(u64, usize)> {
        let mut next: Option<(u64, usize)> = None;
        for i in 0..self.chan_end {
            let m = &self.chan[i];
            if m.handle != 0
                && !m.host_retired
                && m.client == client
                && m.tsg == tsg
                && m.alloc_seq > prev_seq
                && m.alloc_seq <= limit
                && next.is_none_or(|(best, _)| m.alloc_seq < best)
            {
                next = Some((m.alloc_seq, i));
            }
        }
        next
    }

    /// The live channel an `RC_TRIGGERED` names: by `chid` (`RC_CHANNEL_INFO_TYPE_CHANNEL_INFO`,
    /// `kfifoChidMgrGetKernelChannel`), else by its instance block (`kfifoConvertInstToKernelChannel_GM107`: aperture
    /// `INST_BLOCK_APERTURE_VIDEO_MEMORY`, 0 like `NV_MMU_PTE_APERTURE_VIDEO_MEMORY`, where nvidia_rs puts every
    /// channel's instance block; then the address). A PF record only (`gfid` 0, the caller's check).
    pub(crate) fn rc_channel(&self, rc: &crate::ga10x_gsp::RcNotify) -> Option<usize> {
        (0..self.chan_end).find(|&i| {
            let ch = &self.chan[i];
            ch.handle != 0 && !ch.host_retired && rc.names(ch.chid, ch.inst)
        })
    }

    /// The process of the channel with `chid` (`kfifoChidMgrGetKernelChannel` -> `KernelChannel::ProcessID` and the
    /// name `RmClient::name` holds).
    pub(crate) fn chid_process(&self, chid: u32) -> Option<ChannelProcess> {
        self.chan
            .iter()
            .find(|c| c.handle != 0 && c.chid == chid)
            .map(|c| c.process)
    }

    /// A live channel with a system-memory error notifier in `slot`, for host tests outside this module.
    #[cfg(test)]
    pub(crate) fn test_add_backed_chan(&mut self, slot: usize, client: u32, chid: u32) {
        let c = &mut self.chan[slot];
        (c.client, c.handle, c.chid) = (client, 0xc36f_0000 + chid, chid);
        (c.err, c.err_mem, c.err_size) = (1, 0x3000 + chid, 64);
        c.alloc_seq = 1 + slot as u64;
        self.note_chan_used(slot);
    }

    pub(crate) fn chid_used(&self, i: usize) -> bool {
        i < CHIDS && self.chids[i / 64] >> (i % 64) & 1 != 0
    }

    pub(crate) fn chid_set(&mut self, i: usize, on: bool) {
        if i >= CHIDS {
            return;
        }
        if on {
            self.chids[i / 64] |= 1 << (i % 64);
        } else {
            self.chids[i / 64] &= !(1 << (i % 64));
        }
    }

    fn free_chid(&self, from: usize) -> Option<usize> {
        (from..CHIDS).find(|&i| !self.chid_used(i))
    }

    pub(crate) fn alloc_internal_chid(&mut self) -> Option<u32> {
        let chid = self.free_chid(CHID_MIN)?;
        self.chid_set(chid, true);
        Some(chid as u32)
    }

    pub(crate) fn free_internal_chid(&mut self, chid: u32) {
        let idx = chid as usize;
        if idx < CHIDS {
            self.chid_set(idx, false);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_seed_tsg(&mut self, slot: usize, client: u32, handle: u32, engine: u32) {
        self.tsg[slot].client = client;
        self.tsg[slot].handle = handle;
        self.tsg[slot].engine = engine;
        self.note_tsg_used(slot);
    }

    #[cfg(test)]
    pub(crate) fn test_seed_chan(&mut self, slot: usize, client: u32, parent: u32, handle: u32, chid: u32) {
        self.chan[slot].client = client;
        self.chan[slot].parent = parent;
        self.chan[slot].handle = handle;
        self.chan[slot].chid = chid;
        self.note_chan_used(slot);
    }

    /// A seeded channel's engine (`NV2080_ENGINE_TYPE`) and runqueue.
    #[cfg(test)]
    pub(crate) fn test_seed_chan_engine(&mut self, slot: usize, engine: u32, runqueue: u32) {
        self.chan[slot].engine = engine;
        self.chan[slot].runqueue = runqueue;
    }

    #[cfg(test)]
    pub(crate) fn test_count_chan(&self, client: u32, handle: u32) -> usize {
        self.chan
            .iter()
            .filter(|c| c.handle == handle && c.client == client)
            .count()
    }

    #[cfg(test)]
    pub(crate) fn test_count_share(&self, client: u32, handle: u32) -> usize {
        self.share
            .iter()
            .filter(|s| s.handle == handle && s.client == client)
            .count()
    }
}

// ---- system memory for GPU objects (method buffers, the FECS event buffer) ----

const POOL_CHUNK: u64 = 0x20_0000;
const POOL_CHUNKS: usize = 16;
const POOL_PAGES: usize = (POOL_CHUNK >> 12) as usize;

/// Coherent system memory handed to GSP-RM for objects: 2 MiB chunks (one DMA context, allocated as needed), 4 KiB
/// pages, first fit. Valid all-zero.
pub(crate) struct SysPool {
    pci: *mut c_void,
    dma: LinuxDma,
    host_page_size: u64,
    open: bool,
    chunks: [DmaBuf; POOL_CHUNKS],
    map: [[u64; POOL_PAGES / 64]; POOL_CHUNKS],
}

static ZERO_PAGE: [u8; 4096] = [0; 4096];

impl SysPool {
    #[inline(never)]
    pub fn open(&mut self, pci: *mut c_void, host_page_size: u64) -> Result<(), i32> {
        if !DmaBuf::valid_dma_alignment(host_page_size) {
            return Err(EINVAL);
        }
        self.host_page_size = host_page_size;
        self.pci = pci;
        let dma = match unsafe { LinuxDma::from_owned_pci(pci, 47) } {
            Ok(d) => Ok(d),
            Err(e) if e.0 == ga10x_gsp::EBUSY => unsafe { LinuxDma::from_owned_pci(pci, 32) },
            Err(e) => Err(e),
        };
        self.dma = dma.map_err(|e| e.0)?;
        self.open = true;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn is_open(&self) -> bool {
        self.open
    }

    fn chunk_of(&self, addr: u64, bytes: u64) -> Option<(usize, u64)> {
        if !self.open || addr == 0 || bytes == 0 {
            return None;
        }
        let end = addr.checked_add(bytes)?;
        for c in 0..POOL_CHUNKS {
            if self.chunks[c].live {
                let base = self.chunks[c].addr();
                if addr >= base && end <= base + POOL_CHUNK {
                    return Some((c, addr - base));
                }
            }
        }
        None
    }

    /// Writes `src` into an allocation at device address `addr` inside the pool.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn write(&mut self, addr: u64, src: &[u8]) -> Result<(), i32> {
        let (c, off) = self.chunk_of(addr, src.len() as u64).ok_or(EINVAL)?;
        self.chunks[c].write(&mut self.dma, off, src)
    }

    /// Reads one 32-bit word at device address `addr` inside the pool.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn read_u32(&self, addr: u64) -> Option<u32> {
        let (c, off) = self.chunk_of(addr, 4)?;
        Some(self.chunks[c].rd32(&self.dma, off))
    }

    fn used(&self, c: usize, i: usize) -> bool {
        self.map[c][i / 64] >> (i % 64) & 1 != 0
    }

    fn mark(&mut self, c: usize, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            if on {
                self.map[c][i / 64] |= 1 << (i % 64);
            } else {
                self.map[c][i / 64] &= !(1 << (i % 64));
            }
        }
    }

    /// `bytes` (up to 2 MiB) of zeroed system memory; its device address.
    #[inline(never)]
    pub fn alloc(&mut self, bytes: u64) -> Result<u64, i32> {
        if !self.open || bytes == 0 || bytes > POOL_CHUNK {
            return Err(EINVAL);
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            if !self.chunks[c].live {
                self.chunks[c].alloc_into_aligned(&mut self.dma, POOL_CHUNK, self.host_page_size)?;
            }
            let mut i = 0usize;
            while i + n <= POOL_PAGES {
                match (i..i + n).find(|&k| self.used(c, k)) {
                    Some(k) => i = k + 1,
                    None => {
                        self.mark(c, i, n, true);
                        for p in i..i + n {
                            self.chunks[c].write(&mut self.dma, (p as u64) << 12, &ZERO_PAGE)?;
                        }
                        return Ok(self.chunks[c].addr() + ((i as u64) << 12));
                    }
                }
            }
        }
        Err(ENOMEM)
    }
    #[inline(never)]
    pub fn free(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 {
            return;
        }
        let n = (fw::align_up(bytes, 0x1000) >> 12) as usize;
        for c in 0..POOL_CHUNKS {
            let (live, base) = (self.chunks[c].live, self.chunks[c].addr());
            if live && addr >= base && addr + bytes <= base + POOL_CHUNK {
                let start = ((addr - base) >> 12) as usize;
                self.mark(c, start, n, false);
                return;
            }
        }
        ga10x_gsp::error(
            self.pci,
            b"system memory free outside the pool (address, bytes)\0",
            addr,
            bytes,
            0,
            0,
        );
    }

    #[inline(never)]
    pub fn alloc_dma_buf(&mut self, buf: &mut DmaBuf, bytes: u64) -> Result<(), i32> {
        self.alloc_dma_buf_aligned(buf, bytes, 0x1000)
    }

    #[inline(never)]
    pub fn alloc_dma_buf_aligned(
        &mut self, buf: &mut DmaBuf, bytes: u64, alignment: u64,
    ) -> Result<(), i32> {
        if !self.open || bytes == 0 {
            return Err(EINVAL);
        }
        let aligned = fw::align_up(bytes, 0x1000);
        // Reject malformed firmware requests before applying Linux's minimum.
        if !DmaBuf::valid_dma_alignment(alignment) {
            return Err(EINVAL);
        }
        buf.alloc_into_aligned(&mut self.dma, aligned, alignment.max(self.host_page_size))?;
        let mut off = 0u64;
        while off < aligned {
            if let Err(e) = buf.write(&mut self.dma, off, &ZERO_PAGE) {
                buf.free(&mut self.dma);
                return Err(e);
            }
            off += 0x1000;
        }
        Ok(())
    }

    #[inline(never)]
    pub fn free_dma_buf(&mut self, buf: &mut DmaBuf) {
        if self.open && buf.live {
            buf.free(&mut self.dma);
        }
    }

    pub fn dma(&self) -> &LinuxDma {
        &self.dma
    }

    pub fn dma_mut(&mut self) -> &mut LinuxDma {
        &mut self.dma
    }

    pub fn abandon_pci(&mut self) -> bool {
        if !self.open {
            return true;
        }
        if self.dma.abandon_pci().is_ok() {
            self.open = false;
            true
        } else {
            false
        }
    }
    #[inline(never)]
    pub fn close(&mut self) -> bool {
        if !self.open {
            return true;
        }
        let (chunks, dma) = (&mut self.chunks, &mut self.dma);
        for c in chunks.iter_mut() {
            c.free(dma);
        }
        if self.dma.close_in_place().is_ok() {
            self.open = false;
        }
        !self.open
    }
}

// ---- VA spaces ----

/// `FERMI_VASPACE_A` the kernel side manages: page directories down to GSP-RM's reserved range, then
/// `NV90F1_CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES` on the object. `(RM status, root)`.
#[inline(never)]
pub(crate) fn vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    space_id: u64,
) -> Result<(u32, u64), i32> {
    vas_kernel_side_staged(g, client, parent, object, space_id).map_err(|(e, _, _)| e)
}

/// Reconciles retained failed `Vas` entries under `(client, handle)` with GSP-RM before
/// allocating or duplicating a replacement under the same handle.
///
/// When `child_only` is true (device default-VA retries), only reconciles kernel-private child
/// entries (`v.gsp_handle != handle`) so a live `Device` handle is never passed to `rm_free`.
/// Returns `Err(EBUSY)` without releasing if GSP-RM does not confirm the old object is absent
/// (`Ok(0 | ST_OBJECT_NOT_FOUND)`), or if a live entry already owns `(client, handle)` when
/// `!child_only`.
#[inline(never)]
fn reconcile_retained_vas_inner(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    child_only: bool,
) -> Result<(), i32> {
    if handle == 0 {
        return Err(EINVAL);
    }
    while let Some(i) = g.objs.active_vas().iter().position(|v| {
        v.retained
            && v.client == client
            && if child_only {
                v.handle == handle && v.gsp_handle != handle
            } else {
                v.handle == handle || v.gsp_handle == handle
            }
    }) {
        let (parent, old_gsp) = (g.objs.vas[i].parent, g.objs.vas[i].gsp_handle);
        match g.rm_free(client, parent, old_gsp) {
            Ok(0 | ST_OBJECT_NOT_FOUND) => {
                let _ = vas_release(g, i);
            }
            _ => return Err(EBUSY),
        }
    }
    if !child_only && g.objs.has_vas_entry(client, handle) {
        return Err(EBUSY);
    }
    Ok(())
}

/// Marks any kernel-managed `Vas` entries for `(client, handle)` as retained/recoverable after an
/// unconfirmed teardown dropped the routing mirror, excluding them from live handle lookups while
/// preserving their PD roots and `space_id` until confirmed free + FB flush + TLB invalidate.
#[inline(never)]
pub(crate) fn mark_vas_retained(g: &mut Ga10xGpu, client: u32, handle: u32) {
    if handle == 0 {
        return;
    }
    for v in g.objs.active_vas_mut() {
        if !v.is_empty() && v.client == client && v.handle == handle {
            v.retained = true;
        }
    }
}

/// Reconciles a pending channel allocation or retained VA entry under `(client, handle)` before GSP-RM creates a new
/// firmware object of any class (`rm_alloc`, `rm_alloc_memory_contiguous`, `rm_dup_object`) under
/// that key, and rejects with `EBUSY` if `handle` is still occupied by any live or retained
/// entry's logical `handle` or firmware `gsp_handle`.
pub(crate) fn reconcile_retained_handle(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
) -> Result<(), i32> {
    reconcile_pending_channel(g, client, handle)?;
    reconcile_retained_vas_inner(g, client, handle, false)
}

/// Staged variant of [`vas_kernel_side`] returning `Err((errno, published, root))`.
///
/// When `COPY_SERVER_RESERVED_PDES` was published to GSP-RM before its reply failed or timed out
/// (`published == true`), the page-directory tree is **not** freed immediately: its `Vas` entry is
/// retained so GSP-RM cannot touch recycled PD pages, and freeing is deferred until GSP-RM
/// confirms freeing the VA space/client (or stops) and FB flush + TLB invalidate succeed.
#[inline(never)]
pub(crate) fn vas_kernel_side_staged(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    space_id: u64,
) -> Result<(u32, u64), (i32, bool, u64)> {
    if object == 0 {
        return Err((EINVAL, false, 0));
    }
    // Reject handle reuse while a live or retained-failed entry still owns `(client, object)` so
    // a retry can never publish a second root under the same key before the prior entry is
    // reconciled and retired.
    if g.objs.has_vas_entry(client, object) {
        return Err((EBUSY, false, 0));
    }
    let slot = g.objs.free_vas_slot().ok_or((ENOSPC, false, 0))?;
    // Pre-reserve enough quarantine slots for every live root (plus this new one) so
    // `vas_release` can always record an unretired root without risking OOM later.
    let mut live_roots = 0usize;
    for i in 0..g.objs.vas_end {
        let r = g.objs.vas[i].root;
        if g.objs.vas[i].handle != 0
            && r != 0
            && !g.objs.vas[..i].iter().any(|p| p.handle != 0 && p.root == r)
        {
            live_roots += 1;
        }
    }
    let free_unretired = g
        .objs
        .unretired_vas
        .iter()
        .filter(|&&(r, _)| r == 0)
        .count();
    let needed = (live_roots + 1).saturating_sub(free_unretired);
    if needed != 0 && !g.objs.unretired_vas.reserve(needed) {
        return Err((ENOMEM, false, 0));
    }
    let mut p = crate::ga10x_mem::params(0xb8).map_err(|e| (e, false, 0))?;
    let root = g
        .mem
        .vas_server_pdes(&mut p.get()[..0xb8])
        .map_err(|e| (e, false, 0))?;
    if let Err(e) = g.fb_flush() {
        free_space(g, root);
        return Err((e, false, 0));
    }
    let st = match g.rm_page_directory_control(client, object, 0x90f1_0106, &mut p.get()[..0xb8]) {
        Ok(st) => st,
        Err((e, false)) => {
            free_space(g, root);
            return Err((e, false, 0));
        }
        Err((e, true)) => {
            // Retain the PD root with `retained: true` and `space_id: 0` so it stays completely
            // invisible to live handle lookups and `vas_dup`, while remaining allocated until
            // confirmed object/client free (or GPU stop) + FB flush + TLB invalidate.
            g.objs.vas[slot] = Vas {
                client,
                parent,
                handle: object,
                gsp_handle: object,
                retained: true,
                root,
                space_id: 0,
            };
            g.objs.note_vas_used(slot);
            return Err((e, true, root));
        }
    };
    if st != 0 {
        free_space(g, root);
        return Ok((st, 0));
    }
    g.objs.vas[slot] = Vas {
        client,
        parent,
        handle: object,
        gsp_handle: object,
        retained: false,
        root,
        space_id,
    };
    g.objs.note_vas_used(slot);
    Ok((0, root))
}

/// Returns the PD3 root physical address for a live kernel-managed VA space (`FERMI_VASPACE_A`
/// handle or `Device` handle for the implicit default VA space).
pub(crate) fn vas_root(g: &Ga10xGpu, client: u32, handle: u32) -> Option<u64> {
    if handle == 0 {
        return None;
    }
    g.objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
        .map(|v| v.root)
}

/// Returns `(root, space_id)` for a live kernel-managed VA space (`FERMI_VASPACE_A` or `Device`).
pub(crate) fn vas_root_and_space_id(g: &Ga10xGpu, client: u32, handle: u32) -> Option<(u64, u64)> {
    if handle == 0 {
        return None;
    }
    g.objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
        .map(|v| (v.root, v.space_id))
}

/// Binds a monotonic RM `space_id` onto an existing live kernel-managed `Vas` entry if it was
/// created before its RM `space_id` was supplied (e.g. standalone channel alloc before first DMA
/// map).
pub(crate) fn bind_vas_space_id(g: &mut Ga10xGpu, client: u32, handle: u32, space_id: u64) {
    if handle == 0 || space_id == 0 {
        return;
    }
    if let Some(v) = g
        .objs
        .active_vas_mut()
        .iter_mut()
        .find(|v| v.is_live() && v.client == client && v.handle == handle)
    {
        if v.space_id == 0 {
            v.space_id = space_id;
        }
    }
}

/// Returns `true` if `root` is a live kernel-managed VA-space PD3 root on `g`.
pub(crate) fn has_vas_root(g: &Ga10xGpu, root: u64) -> bool {
    root != 0
        && g.objs
            .active_vas()
            .iter()
            .any(|v| v.is_live() && v.root == root)
}

/// Returns `true` while any VA-space entry, live or retained, still holds `root`. The release of the last one
/// retires or quarantines it ([`vas_release`]).
fn vas_root_held(g: &Ga10xGpu, root: u64) -> bool {
    root != 0
        && g.objs
            .active_vas()
            .iter()
            .any(|v| v.handle != 0 && v.root == root)
}

/// Returns `true` if `root` is a live or still-unretired kernel-managed VA-space PD3 root
/// belonging to `space_id` (or any live VA space when `space_id == 0`).
pub(crate) fn has_vas_root_for_space(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    if root == 0 {
        return false;
    }
    g.objs.active_vas().iter().any(|v| {
        v.handle != 0
            && v.root == root
            && (!v.retained || v.space_id != 0)
            && (space_id == 0 || v.space_id == space_id)
    })
}

pub(crate) fn has_retired_vas(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    space_id != 0
        && g.objs.retired_vas.contains(&(root, space_id))
        && !has_vas_root_for_space(g, root, space_id)
        && !is_vas_space_unretired(g, root, space_id)
}

/// Returns `true` if `(root, space_id)` is still quarantined awaiting TLB invalidation after
/// `vas_release`.
pub(crate) fn is_vas_space_unretired(g: &Ga10xGpu, root: u64, space_id: u64) -> bool {
    if g.objs.unretired_vas_oom {
        return true;
    }
    g.objs
        .unretired_vas
        .iter()
        .any(|&(r, sid)| r != 0 && (root == 0 || r == root) && (space_id == 0 || sid == space_id))
}

/// Returns `true` if `g` has any live implicit device default VA space or quarantined unretired
/// VA space awaiting TLB invalidation.
pub(crate) fn has_any_device_default_vas(g: &Ga10xGpu) -> bool {
    if g.objs.unretired_vas_oom || g.objs.unretired_vas.iter().any(|&(r, _)| r != 0) {
        return true;
    }
    g.objs
        .active_vas()
        .iter()
        .any(|v| v.handle != 0 && v.root != 0 && v.gsp_handle != v.handle)
}

#[cfg(test)]
std::thread_local! {
    static TEST_TLB_INVAL_OK: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
    static TEST_TLB_INVAL_CALLS: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_test_tlb_inval_override() -> Option<bool> {
    let ok = TEST_TLB_INVAL_OK.with(|c| c.get())?;
    TEST_TLB_INVAL_CALLS.with(|c| c.set(c.get().saturating_add(1)));
    Some(ok)
}

#[inline(never)]
fn flush_and_invalidate_tlb(g: &mut Ga10xGpu, root: u64) -> bool {
    #[cfg(test)]
    if let Some(ok) = take_test_tlb_inval_override() {
        return ok;
    }
    g.fb_flush().is_ok() && g.mem.tlb_invalidate(root).is_ok()
}

/// Retries FB flush + TLB invalidation for a quarantined `(root, space_id)` whose `vas_release`
/// invalidation previously failed. Returns `None` if not quarantined, `Some(true)` once retired
/// (and its page tables freed), or `Some(false)` if invalidation failed again.
#[inline(never)]
pub(crate) fn retry_unretired_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) -> Option<bool> {
    if !is_vas_space_unretired(g, root, space_id) {
        return None;
    }
    let global = g.objs.unretired_vas_oom || root == 0;
    let inv_root = if global { 0 } else { root };
    if !flush_and_invalidate_tlb(g, inv_root) {
        return Some(false);
    }
    let n = g.objs.unretired_vas.len();
    let mut remaining = false;
    let mut matched = root == 0;
    for i in 0..n {
        let (r, sid) = g.objs.unretired_vas.as_slice()[i];
        if r == 0 {
            continue;
        }
        let matches = r == root && (space_id == 0 || sid == space_id);
        matched |= matches;
        if global || matches {
            g.objs.unretired_vas.as_mut_slice()[i] = (0, 0);
            retire_vas(g, r, sid);
        } else {
            remaining = true;
        }
    }
    if global {
        g.objs.unretired_vas_oom = false;
        crate::ga10x_scrub::on_vas_retired(g, 0, 0);
    }
    if !remaining && !g.objs.unretired_vas_oom {
        // Keep pre-reserved quarantine capacity while VA roots may still be live so a later
        // failed invalidation never needs a heap allocation; `release_all` frees the buffer.
        g.objs.unretired_vas.clear();
    }
    matched.then_some(true)
}

/// Retries FB flush + TLB invalidation strictly for one non-zero `(root, space_id)` without
/// widening to a global sweep on `root == 0` or `unretired_vas_oom`, so scrubber recovery can
/// never drain unrelated clients' quarantined VA spaces.
#[inline(never)]
pub(crate) fn retry_unretired_vas_scoped(g: &mut Ga10xGpu, root: u64, space_id: u64) -> bool {
    if root == 0 {
        return false;
    }
    if g.fb_flush().is_err() || g.mem.tlb_invalidate(root).is_err() {
        return false;
    }
    let n = g.objs.unretired_vas.len();
    let mut remaining = false;
    let mut matched = false;
    for i in 0..n {
        let (r, sid) = g.objs.unretired_vas.as_slice()[i];
        if r == 0 {
            continue;
        }
        if r == root && (space_id == 0 || sid == space_id) {
            matched = true;
            g.objs.unretired_vas.as_mut_slice()[i] = (0, 0);
            retire_vas(g, r, sid);
        } else {
            remaining = true;
        }
    }
    if !matched && g.objs.unretired_vas_oom {
        // Overflowed past `unretired_vas` capacity while `unretired_vas_oom` was set; the
        // targeted FB flush + TLB invalidate for `root` just succeeded, so retire only `root`.
        retire_vas(g, root, space_id);
    }
    if !remaining && !g.objs.unretired_vas_oom {
        g.objs.unretired_vas.clear();
    }
    true
}

#[inline(never)]
fn record_unretired_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) {
    if root == 0 {
        return;
    }
    for slot in g.objs.unretired_vas.iter_mut() {
        if slot.0 == 0 {
            *slot = (root, space_id);
            return;
        }
    }
    if g.objs.unretired_vas.push((root, space_id)).is_none() {
        g.objs.unretired_vas_oom = true;
    }
}

/// Base of kernel-internal `FERMI_VASPACE_A` handles backing each `Device`'s implicit default VA
/// space (`hVASpace == 0`, used by standalone RM channels such as NVENC/NVDEC). Each slot uses a
/// distinct `DEV_DEFAULT_VAS_BASE + slot + 1` handle so clients with multiple devices never collide.
const DEV_DEFAULT_VAS_BASE: u32 = 0x5b00_0000;

/// Ensures a `Device`'s implicit default VA space (`hVASpace == 0`) has a live kernel-managed
/// `FERMI_VASPACE_A` on GSP-RM with its split-VAS server-reserved PDEs installed, tracked under
/// `(client, device)` so freeing the `Device` releases the page tables cleanly.
/// When another Device already owns a live root for the same nonzero `space_id` (`hClientShare`),
/// reuses that existing root and duplicates the GSP-RM `FERMI_VASPACE_A` handle so each Device
/// retains its own reference and the root is only retired/freed when the last Device releases it.
/// Returns `Ok((0, gsp_vas_handle))` on success.
#[inline(never)]
pub(crate) fn ensure_device_vas_kernel_side(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    space_id: u64,
) -> Result<(u32, u32), i32> {
    if device == 0 {
        return Err(EINVAL);
    }
    if let Some(v) = g
        .objs
        .active_vas_mut()
        .iter_mut()
        .find(|v| v.is_live() && v.client == client && v.handle == device)
    {
        if v.space_id == 0 && space_id != 0 {
            v.space_id = space_id;
        }
        return Ok((0, v.gsp_handle));
    }
    // Reconcile any retained failed default-VA child associated with this `device` before
    // reserving another slot so repeated failures cannot accumulate in the shared 256-entry
    // table.
    reconcile_retained_vas_inner(g, client, device, true)?;
    let slot = g.objs.free_vas_slot().ok_or(ENOSPC)?;
    let default_vas_handle = |idx: usize| DEV_DEFAULT_VAS_BASE | ((idx as u32) + 1);
    let gsp_handle = Some(default_vas_handle(slot))
        .filter(|&h| !g.objs.has_vas_entry(client, h))
        .or_else(|| {
            (0..MAX_VAS)
                .map(default_vas_handle)
                .find(|&h| !g.objs.has_vas_entry(client, h))
        })
        .ok_or(ENOSPC)?;
    // Reuse the existing PD3 root when another Device shares the same default-space identity
    // (`hClientShare`), duplicating the GSP-RM `0x90f1` handle under `(client, device)` so each
    // Device retains its own reference to the shared root.
    if space_id != 0 {
        if let Some((src_client, src_gsp_handle, existing_root)) = g
            .objs
            .active_vas()
            .iter()
            .find(|v| v.is_live() && v.space_id == space_id)
            .map(|v| (v.client, v.gsp_handle, v.root))
        {
            let st = g.rm_dup_object(client, device, gsp_handle, src_client, src_gsp_handle, 0)?;
            if st != 0 {
                return Ok((st, 0));
            }
            g.objs.vas[slot] = Vas {
                client,
                parent: device,
                handle: device,
                gsp_handle,
                retained: false,
                root: existing_root,
                space_id,
            };
            g.objs.note_vas_used(slot);
            return Ok((0, gsp_handle));
        }
    }
    let mut pb = crate::ga10x_mem::params(0x38)?;
    let va = &mut pb.get()[..0x38];
    fw::zero(va);
    // NV_VASPACE_ALLOCATION_INDEX_GPU_NEW = 0x00, flags = 0 (kernel-managed).
    let st = g.rm_alloc(client, device, gsp_handle, 0x90f1, va)?;
    if st != 0 {
        return Ok((st, 0));
    }
    match vas_kernel_side_staged(g, client, device, gsp_handle, space_id) {
        Ok((0, _root)) => {
            if let Some(v) = g
                .objs
                .active_vas_mut()
                .iter_mut()
                .find(|v| v.is_live() && v.client == client && v.handle == gsp_handle)
            {
                v.handle = device;
                v.gsp_handle = gsp_handle;
                v.space_id = space_id;
            }
            Ok((0, gsp_handle))
        }
        Ok((st, _)) => {
            let _ = g.rm_free(client, device, gsp_handle);
            Ok((st, 0))
        }
        Err((e, published, _)) => {
            let freed = matches!(
                g.rm_free(client, device, gsp_handle),
                Ok(0 | ST_OBJECT_NOT_FOUND)
            );
            if freed {
                release_kernel_vas(g, client, gsp_handle);
            } else if published {
                if let Some(v) = g
                    .objs
                    .active_vas_mut()
                    .iter_mut()
                    .find(|v| v.retained && v.client == client && v.handle == gsp_handle)
                {
                    // Keep the parent `device` handle on the newly retained child entry so
                    // `obj_free(g, client, device)` releases it and a retry reconciles this slot
                    // instead of allocating another one.
                    v.handle = device;
                }
            }
            Err(e)
        }
    }
}

/// Frees the tables of the kernel-managed space with root `root` from the list [`Ga10xMem`] keeps of them, without a
/// page-table read. Every root comes from `vas_server_pdes`, which returns none without its list.
///
/// [`Ga10xMem`]: crate::ga10x_mem::Ga10xMem
fn free_space(g: &mut Ga10xGpu, root: u64) {
    if !g.mem.free_tracked_vas_pages(root) {
        ga10x_gsp::error(
            g.mem.regs.0,
            b"no table list for a kernel-managed VA space, its tables stay allocated (root)\0",
            root,
            0,
            0,
            0,
        );
    }
}

#[inline(never)]
pub(crate) fn vas_dup(
    g: &mut Ga10xGpu,
    src_client: u32,
    src_object: u32,
    dst_client: u32,
    dst_parent: u32,
    dst_object: u32,
) -> Result<(), i32> {
    let Some((root, space_id)) = g
        .objs
        .active_vas()
        .iter()
        .find(|v| v.is_live() && v.handle == src_object && v.client == src_client)
        .map(|v| (v.root, v.space_id))
    else {
        return Ok(());
    };
    if dst_object == 0 {
        return Err(EINVAL);
    }
    if g.objs.has_vas_entry(dst_client, dst_object) {
        return Err(EBUSY);
    }
    let slot = g.objs.free_vas_slot().ok_or(ENOSPC)?;
    g.objs.vas[slot] = Vas {
        client: dst_client,
        parent: dst_parent,
        handle: dst_object,
        gsp_handle: dst_object,
        retained: false,
        root,
        space_id,
    };
    g.objs.note_vas_used(slot);
    Ok(())
}

/// Keeps the GR context buffers of a released TSG, or a channel's Falcon context buffer, until `root` retires. Stock
/// frees them although the unmap or the TLB invalidation failed (stock divergence SD-91). `false`: no room, the caller
/// leaves GR buffers on the dead TSG slot.
#[inline(never)]
fn record_unretired_gr_backing(
    g: &mut Ga10xGpu,
    root: u64,
    pages: [u64; 3],
    sizes: [u64; 3],
) -> bool {
    if root == 0 || pages.iter().zip(sizes).all(|(&p, s)| p == 0 || s == 0) {
        return true;
    }
    // `retire_vas(root)` frees these buffers after a confirmed TLB invalidation and before `root` can be recycled.
    // A root that no VA-space entry holds any more (`keep_kernel_vas`) is not retired: its buffers wait for
    // `release_all`.
    let entry = UnretiredGrBacking { root, pages, sizes };
    for slot in g.objs.unretired_gr_backing.iter_mut() {
        if slot.root == 0 {
            *slot = entry;
            return true;
        }
    }
    g.objs.unretired_gr_backing.push(entry).is_some()
}

/// Frees the context buffers kept for `root` (0: for every root), see stock divergence SD-91.
#[inline(never)]
fn drain_unretired_gr_backing_for_root(g: &mut Ga10xGpu, root: u64) {
    let n = g.objs.unretired_gr_backing.len();
    let mut remaining = false;
    for i in 0..n {
        let entry = g.objs.unretired_gr_backing.as_slice()[i];
        if entry.root == 0 {
            continue;
        }
        if root == 0 || entry.root == root {
            g.objs.unretired_gr_backing.as_mut_slice()[i].root = 0;
            release_gr_pages(g, entry.pages, entry.sizes, true);
        } else {
            remaining = true;
        }
    }
    if !remaining {
        g.objs.unretired_gr_backing.clear();
    }
    // Dead TSG slots (`handle == 0`) kept their unreclaimed GR backing when `unretired_gr_backing` could not grow:
    // it goes now. A live TSG can outlive the VA space too: freeing the space destroys the groups in it, but their
    // handles, and so their slots, stay until the client frees them. It keeps its buffers and loses the mapping,
    // which goes with the root's tables; `tsg_release` must not walk them once they belong to someone else.
    let mut drained_dead_tsg = false;
    let tsg_end = g.objs.tsg_end;
    for i in 0..tsg_end {
        let t = g.objs.tsg[i];
        if t.ctx_map_root == 0 || (root != 0 && t.ctx_map_root != root) {
            continue;
        }
        if t.handle != 0 {
            g.objs.tsg[i].clear_gr_mapping();
        } else {
            g.objs.tsg[i].clear_gr_backing();
            release_gr_pages(g, t.ctx, t.ctx_size, true);
            drained_dead_tsg = true;
        }
    }
    if drained_dead_tsg {
        g.objs.shrink_tsg_end();
    }
    // A live channel keeps its Falcon context buffer and loses the mapping, as a live TSG does.
    let chan_end = g.objs.chan_end;
    for c in &mut g.objs.chan[..chan_end] {
        if root == 0 || c.flcn_ctx_root == root {
            c.flcn_ctx_root = 0;
        }
    }
}

fn retire_vas(g: &mut Ga10xGpu, root: u64, space_id: u64) {
    drain_unretired_gr_backing_for_root(g, root);
    free_space(g, root);
    if space_id != 0 {
        let slot = g.objs.next_retired_vas;
        g.objs.retired_vas[slot] = (root, space_id);
        g.objs.next_retired_vas = (slot + 1) % MAX_VAS;
    }
    crate::ga10x_scrub::on_vas_retired(g, root, space_id);
}

#[inline(never)]
fn vas_release(g: &mut Ga10xGpu, i: usize) -> bool {
    let root = g.objs.vas[i].root;
    let space_id = g.objs.vas[i].space_id;
    g.objs.vas[i] = Vas::EMPTY;
    g.objs.shrink_vas_end();
    if root != 0 && !vas_root_held(g, root) {
        g.mem.invalidate_pd0_cache_root(root);
        // Only recycle `root` back into `g.mem`'s first-fit pool after confirming FB flush and
        // TLB invalidation; otherwise quarantine `(root, space_id)` so hardware cannot walk
        // stale PTEs in a reused root page.
        if flush_and_invalidate_tlb(g, root) {
            retire_vas(g, root, space_id);
        } else {
            record_unretired_vas(g, root, space_id);
            return false;
        }
    }
    true
}

/// Releases all kernel-managed VA space entries (live or retained) tracked under
/// `(client, handle)`, flushing FB and invalidating each root's TLB entries (or quarantining
/// its root on invalidation failure). Returns `Ok(())` iff every released entry retired cleanly,
/// or `Err((root, space_id))` with the first quarantined entry's identity so callers (including
/// retained partial-init entries invisible to live lookups) can retry scoped retirement.
#[inline(never)]
pub(crate) fn release_kernel_vas_returning_quarantined(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
) -> Result<(), (u64, u64)> {
    if handle == 0 {
        return Ok(());
    }
    let mut quarantined: Option<(u64, u64)> = None;
    let end = g.objs.vas_end;
    for i in 0..end {
        if g.objs.vas[i].client == client && g.objs.vas[i].handle == handle {
            let root = g.objs.vas[i].root;
            let space_id = g.objs.vas[i].space_id;
            if !vas_release(g, i) && quarantined.is_none() {
                quarantined = Some((root, space_id));
            }
        }
    }
    match quarantined {
        None => Ok(()),
        Some(id) => Err(id),
    }
}

/// Releases all kernel-managed VA space entries (live or retained) tracked under
/// `(client, handle)`, flushing FB and invalidating each root's TLB entries (or quarantining
/// its root on invalidation failure). Returns `true` iff every released entry retired cleanly
/// without entering quarantine.
#[inline(never)]
pub(crate) fn release_kernel_vas(g: &mut Ga10xGpu, client: u32, handle: u32) -> bool {
    release_kernel_vas_returning_quarantined(g, client, handle).is_ok()
}

/// Takes the kernel-managed VA space entries tracked under `(client, handle)` out of the object tables without returning
/// their roots to the allocator, for a VA space GSP-RM may still walk until its unload is confirmed (a kernel channel
/// held at teardown, `ga10x_kchan::hold_until_gsp_stop`). No flush, invalidate or retirement: the roots stay allocated in
/// the kernel-side video memory, which goes with the GPU's state (`mem.fini`), so neither [`release_all`] nor a later
/// allocation can reuse them before GSP-RM stops.
#[inline(never)]
pub(crate) fn keep_kernel_vas(g: &mut Ga10xGpu, client: u32, handle: u32) {
    if handle == 0 {
        return;
    }
    let end = g.objs.vas_end;
    for i in 0..end {
        if g.objs.vas[i].client == client && g.objs.vas[i].handle == handle {
            g.objs.vas[i] = Vas::EMPTY;
        }
    }
    g.objs.shrink_vas_end();
}

// ---- channel groups, context shares, channels ----
/// An instance block's aperture as `channel_alloc` placed it (system memory on a ZERO_FB GPU): a fault packet names it
/// with its address (`uvm_parent_gpu_fault_entry_to_va_space` matches both).
fn inst_aperture(g: &Ga10xGpu) -> nv_rs_core::uvm::r620_faults::Aperture {
    if g.mem.zero_fb {
        nv_rs_core::uvm::r620_faults::Aperture::Sys
    } else {
        nv_rs_core::uvm::r620_faults::Aperture::Vid
    }
}

/// Unmaps the first `len` bytes of the Falcon context buffer `pages` at `va` in `root` (0: it is not mapped). Returns
/// the pages for the caller to free: none when the unmap or the TLB invalidation failed, then they wait for `root` to
/// retire, in the slot reserved before they were mapped (stock divergence SD-91).
#[inline(never)]
fn unmap_falcon(g: &mut Ga10xGpu, root: u64, va: u64, len: u64, pages: (u64, u64)) -> (u64, u64) {
    if root == 0 || unmap_ctx_bufs(g, root, &[va], &[len], root) {
        return pages;
    }
    let _ = record_unretired_gr_backing(g, root, [pages.0, 0, 0], [pages.1, 0, 0]);
    (0, 0)
}

/// Unmaps the Falcon context of slot `i` and takes it out of the slot. Returns its pages for the caller to retire.
/// The slot has the root it is mapped in: the VA-space handle may be gone or name another space by now.
#[inline(never)]
fn chan_take_falcon(g: &mut Ga10xGpu, i: usize) -> (u64, u64) {
    let c = &mut g.objs.chan[i];
    let (root, va) = (c.flcn_ctx_root, c.flcn_ctx_va);
    let falcon = (c.flcn_ctx_pa, c.flcn_ctx_size);
    c.flcn_ctx_pa = 0;
    c.flcn_ctx_root = 0;
    c.flcn_ctx_va = 0;
    c.flcn_ctx_size = 0;
    c.flcn_ctx_promoted = false;
    unmap_falcon(g, root, va, falcon.1, falcon)
}

#[inline(never)]
fn chan_release(g: &mut Ga10xGpu, i: usize) {
    if g.objs.chan[i].uvm_retain_count > 0 {
        // UVM still retains this channel and holds its instance address:
        // defer freeing the instance block and ChID until the last
        // retained channel is released (`unpin_retained_channel`).
        g.objs.chan[i].free_deferred = true;
        g.objs.chan[i].host_retired = true;
        // No lookup finds the channel from here on: the queued RCs lose it now, as at a release that is not deferred
        let c = g.objs.chan[i];
        queued_rcs_lose_channel(g, c.chid, c.inst, c.alloc_seq, gone_channel(&c));
        // The Falcon context goes now: the VA space it is mapped in can be freed before UVM's last release.
        let falcon = chan_take_falcon(g, i);
        g.mem.retire_channel_pages(&[falcon]);
        return;
    }
    let c = g.objs.chan[i];
    // Out of UVM's instance table before the instance block can be another channel's, by this slot's
    // own registration identity: a deferred release can complete after a newer channel reused these
    // handles, and token-only removal would delete the newer channel's entry instead.
    let aperture = inst_aperture(g);
    crate::uvm_r620::channel_gone_registration(
        g,
        (u64::from(c.client) << 32) | u64::from(c.handle),
        aperture,
        c.inst,
    );
    g.xid_channel_freed(c.chid, c.process);
    // an RC still queued for this channel keeps what its handler needs of it and names no channel any more
    queued_rcs_lose_channel(g, c.chid, c.inst, c.alloc_seq, gone_channel(&c));
    g.objs.chid_set(c.chid as usize, false);
    if c.own_mthd != 0 && c.own_mthd_size != 0 {
        g.sys.free(c.own_mthd, u64::from(c.own_mthd_size));
    }
    let pages = [(c.inst, 0x1000), chan_take_falcon(g, i)];
    let old_client = c.client;
    let old_userd_mem = c.userd_mem;
    let old_err_mem = c.err_mem;
    let c = &mut g.objs.chan[i];
    c.handle = 0;
    c.client = 0;
    c.parent = 0;
    c.tsg = 0;
    c.internal_tsg_slot = 0;
    c.engine = 0;
    c.vas = 0;
    c.own_mthd = 0;
    c.own_mthd_size = 0;
    c.err = 0;
    c.err_off = 0;
    c.err_vram = false;
    c.err_pa = 0;
    c.err_size = 0;
    c.notif_index = 0;
    c.userd_pa = 0;
    c.alloc_seq = 0;
    c.privileged = false;
    c.host_retired = false;
    c.uvm_retain_count = 0;
    c.free_deferred = false;
    c.alloc_pending = false;
    c.userd_mem = 0;
    c.err_mem = 0;
    c.process = ChannelProcess::NONE;
    c.err_ctxdma = 0;
    c.err_ctxdma_id = 0;
    c.in_subctx = false;
    c.subctx = 0;
    c.runqueue = 0;
    g.objs.chan_mem_remove(old_client, old_userd_mem);
    g.objs.chan_mem_remove(old_client, old_err_mem);
    g.objs.shrink_chan_end();
    g.mem.retire_channel_pages(&pages);
}
#[inline(never)]
fn unmap_ctx_bufs(
    g: &mut Ga10xGpu, root: u64, vas: &[u64], lens: &[u64], invalidate_pdb: u64,
) -> bool {
    let mut any = false;
    let mut unmap_ok = true;
    for (&va, &len) in vas.iter().zip(lens) {
        if va == 0 || len == 0 {
            continue;
        }
        if root == 0 {
            unmap_ok = false;
            break;
        }
        any = true;
        let page_off = va & 0xfff;
        let page_va = va & !0xfff;
        let pages_n = page_off.saturating_add(len).div_ceil(0x1000);
        if g.mem.unmap4k_range(root, page_va, pages_n).is_err() {
            unmap_ok = false;
        }
    }
    if !any {
        return unmap_ok;
    }
    let invalidated = flush_and_invalidate_tlb(g, invalidate_pdb);
    g.mem.retire_detached_tables(invalidate_pdb, invalidated);
    unmap_ok && invalidated
}

// Only unpublished backing can bypass eviction. Pages whose invalidation
// failed do not come here, even on a definite rejection: they stay reserved.
#[inline(never)]
fn release_ctx_pages(
    g: &mut Ga10xGpu, pages: &[(u64, u64)], published: bool,
) {
    if published {
        g.mem.retire_channel_pages(pages);
    } else {
        for &(pa, size) in pages {
            g.mem.free(pa, size);
        }
    }
}

/// [`release_ctx_pages`] for the three GR context buffers of a TSG. By value: a reference into a caller's copy of the
/// whole slot would make that copy a `memcpy` call, which the kernel object must not have.
#[inline(never)]
fn release_gr_pages(g: &mut Ga10xGpu, pa: [u64; 3], sizes: [u64; 3], published: bool) {
    release_ctx_pages(g, &[(pa[0], sizes[0]), (pa[1], sizes[1]), (pa[2], sizes[2])], published);
}

#[inline(never)]
fn release_gr_backing(
    g: &mut Ga10xGpu, pa: &[u64; 3], sizes: &[u64; 3], root: u64,
    va: &[u64; 3], len: &[u64; 3], published: bool,
) -> bool {
    if unmap_ctx_bufs(g, root, va, len, 0) {
        release_gr_pages(g, *pa, *sizes, published);
        true
    } else {
        false
    }
}

fn tsg_release(g: &mut Ga10xGpu, i: usize) {
    let mthd_size = u64::from(g.objs.tsg[i].mthd_size);
    let m0 = g.objs.tsg[i].mthd[0];
    let m1 = g.objs.tsg[i].mthd[1];
    let ctx = g.objs.tsg[i].ctx;
    let ctx_size = g.objs.tsg[i].ctx_size;
    let ctx_map_root = g.objs.tsg[i].ctx_map_root;
    let ctx_map_va = g.objs.tsg[i].ctx_map_va;
    let ctx_map_len = g.objs.tsg[i].ctx_map_len;
    g.sys.free(m0, mthd_size);
    g.sys.free(m1, mthd_size);
    {
        let t = &mut g.objs.tsg[i];
        t.handle = 0;
        t.client = 0;
        t.implicit = false;
        t.privileged = false;
        t.ctx_promoted = false;
        t.subctx = 0;
        t.h_error = 0;
        t.mthd_size = 0;
        t.mthd[0] = core::hint::black_box(0);
        t.mthd[1] = core::hint::black_box(0);
    }
    let backing_transferred =
        release_gr_backing(g, &ctx, &ctx_size, ctx_map_root, &ctx_map_va, &ctx_map_len, true)
            || record_unretired_gr_backing(g, ctx_map_root, ctx, ctx_size);
    if backing_transferred {
        g.objs.tsg[i].clear_gr_backing();
        g.objs.shrink_tsg_end();
    }
}
#[inline(never)]
fn share_release(g: &mut Ga10xGpu, i: usize) {
    let s = g.objs.share[i];
    if let Some(t) = g.objs.tsg(s.client, s.tsg) {
        g.objs.tsg[t].subctx &= !(1u64 << (s.id & 63));
    }
    g.objs.share[i] = Share {
        client: 0,
        handle: 0,
        tsg: 0,
        vas: 0,
        id: 0,
    };
    g.objs.shrink_share_end();
}

pub(crate) fn put_memdesc(
    p: &mut [u8],
    off: usize,
    base: u64,
    size: u64,
    aperture: u32,
    cache: u32,
) -> Result<(), i32> {
    let e = |_| EINVAL;
    fw::wr64(p, off, base).map_err(e)?;
    fw::wr64(p, off + 8, size).map_err(e)?;
    fw::wr32(p, off + 16, aperture).map_err(e)?;
    fw::wr32(p, off + 20, cache).map_err(e)
}

/// `KEPLER_CHANNEL_GROUP_A`: `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (0x20802a08) on GSP-RM's internal
/// subdevice, the alloc with the user's parameters, then the two method buffers (system memory, zeroed) through
/// `NVA06C_CTRL_CMD_INTERNAL_PROMOTE_FAULT_METHOD_BUFFERS` (0xa06c010a: `methodBufferMemdesc[2]` of { base, size,
/// alignment, addressSpace 1 = system, cpuCacheAttrib 0 }, `bar2Addr[2]` = 0, `numValidEntries` = 2; 0x58 bytes).
#[inline(never)]
pub(crate) fn tsg_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.objs.tsg(client, object).is_some() {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    let slot = g.objs.free_tsg_slot().ok_or(ENOSPC)?;
    let size = match g.ce_mthd_buf_size_status()? {
        Ok(sz) => sz,
        Err(st) => {
            crate::gsp_route::trace(
                b"tsg: method buffer size query (object, status, size)\0",
                object,
                st,
                0,
                0,
            );
            return Ok(st);
        }
    };
    // NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS: hObjectError (+0) and hObjectEccError (+4)
    // name kernel-side memory handles that are not mirrored into GSP-RM; clear them before
    // forwarding to GSP-RM so GSP-RM does not reject the TSG with OBJECT_NOT_FOUND (0x57).
    // The TSG keeps hObjectError for its channels (`kchangrpapiConstruct_IMPL`,
    // kernel_channel_group_api.c:290 of 580.178.04).
    let h_error = fw::rd32(params, 0).unwrap_or(0);
    if params.len() >= 8 {
        let _ = fw::wr32(params, 0, 0);
        let _ = fw::wr32(params, 4, 0);
    }
    // Stock `kchangrpapiConstruct` (ogkm-620.73.04 `kernel_channel_group_api.c:124-125`) clears
    // `internalFlags` (+28 in the 32-byte R620 struct) on every client call so userspace cannot
    // forge `TSG_ID_VALID` or `GSP_OWNED`, letting GSP-RM assign a free `grpID` from its own pool.
    if params.len() >= TSG_ALLOC_PARAMS_620 {
        let _ = fw::wr32(params, TSG_INTERNAL_FLAGS_OFFSET, 0);
    }
    let st = g.rm_alloc(client, parent, object, 0xa06c, params)?;
    crate::gsp_route::trace(
        b"tsg: GSP-RM alloc (object, status, params bytes, engineType)\0",
        object,
        st,
        params.len() as u32,
        fw::rd32(params, 12).unwrap_or(0),
    );
    if st != 0 {
        return Ok(st);
    }
    let vas = if params.len() >= 12 {
        fw::rd32(params, 8).unwrap_or(0)
    } else {
        0
    };
    let engine = if params.len() >= 16 {
        fw::rd32(params, 12).unwrap_or(0)
    } else {
        0
    };
    let admin = unsafe { nv_rs_os_capable_admin() };
    {
        let t = &mut g.objs.tsg[slot];
        t.client = client;
        t.handle = object;
        t.implicit = false;
        t.privileged = admin;
        t.engine = engine;
        t.vas = vas;
        t.mthd_size = size;
        t.mthd = [0; 2];
        t.ctx_promoted = false;
        t.ctx = [0; 3];
        t.subctx = 0;
        t.h_error = h_error;
    }
    g.objs.note_tsg_used(slot);
    let mut p = [0u8; 0x58];
    let mut r = Ok(0u32);
    for i in 0..2 {
        match g.sys.alloc(u64::from(size)) {
            Ok(a) => g.objs.tsg[slot].mthd[i] = a,
            Err(_) => r = Ok(ST_NO_MEMORY),
        }
    }
    if r == Ok(0) {
        // methodBufferMemdesc: base +0, size +8, alignment +16 (u64), addressSpace +24 (1 = system), cpuCacheAttrib +28
        let e = |_| EINVAL;
        for i in 0..2 {
            let m = g.objs.tsg[slot].mthd[i];
            fw::wr64(&mut p, 32 * i, m).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 8, u64::from(size)).map_err(e)?;
            fw::wr64(&mut p, 32 * i + 16, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 24, 1).map_err(e)?;
            fw::wr32(&mut p, 32 * i + 28, 0).map_err(e)?;
        }
        fw::wr32(&mut p, 0x50, 2).map_err(e)?;
        r = g.rm_control(client, object, 0xa06c_010a, &mut p);
    }
    crate::gsp_route::trace(
        b"tsg: promote method buffers (object, status, errno, size)\0",
        object,
        r.unwrap_or(0),
        r.err().unwrap_or(0) as u32,
        size,
    );
    match r {
        Ok(0) => Ok(0),
        other => {
            // undo: GSP-RM's group goes, and its kernel-side memory only once GSP-RM freed it
            let freed = g.rm_free(client, parent, object);
            if freed == Ok(0) {
                tsg_release(g, slot);
            }
            match other {
                Ok(st) => Ok(st),
                Err(e) => Err(e),
            }
        }
    }
}

/// `FERMI_CONTEXT_SHARE_A`: select the subcontext ID using `kctxshareInitCommon`'s
/// heap ordering. Reserve it after the firmware accepts the allocation.
#[inline(never)]
pub(crate) fn ctxshare_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    if g.objs
        .active_shares()
        .iter()
        .any(|s| s.handle == object && s.client == client)
    {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    let t = g.objs.tsg(client, parent).ok_or(EINVAL)?;
    let slot = g
        .objs
        .share
        .iter()
        .position(|s| s.handle == 0)
        .ok_or(ENOSPC)?;
    if params.len() < 12 {
        return Err(EINVAL);
    }
    use nv_rs_core::rmapi::channel::{MAX_SUBCONTEXTS, select_veid};

    let limit = if g.gr_max_subctx == 0 {
        MAX_SUBCONTEXTS
    } else {
        g.gr_max_subctx
    };
    let used = g.objs.tsg[t].subctx;
    let flags = fw::rd32(params, 4).map_err(|_| EINVAL)?;
    let requested = fw::rd32(params, 8).map_err(|_| EINVAL)?;
    let id = match select_veid(used, limit, flags, requested) {
        Ok(id) => id,
        Err(status) => return Ok(status.0),
    };
    fw::wr32(params, 8, id).map_err(|_| EINVAL)?;
    let st = g.rm_alloc(client, parent, object, 0x9067, params)?;
    if st == 0 {
        let vas = fw::rd32(params, 0).unwrap_or(0);
        g.objs.tsg[t].subctx |= 1 << id;
        g.objs.share[slot] = Share {
            client,
            handle: object,
            tsg: parent,
            vas,
            id,
        };
        g.objs.note_share_used(slot);
    }
    Ok(st)
}

/// `AMPERE_CHANNEL_GPFIFO_A` (`NV_CHANNEL_ALLOC_PARAMS`: 0x170 bytes on 580, 0x178 on 615, offsets from
/// [`channel_layout`]): the user's part up to `hObjectEccError` as given; the ChID ours, pinned through flags `USERD_INDEX_PAGE_FIXED` (21) with page (20:12) = ChID / 8
/// and index (10:8) = ChID % 8; `PRIVILEGED_CHANNEL` (5) set only for a process with CAP_SYS_ADMIN, as NVIDIA's
/// kernel side does (the caller's bit is ignored); a 4 KiB instance block in video memory with RAMFC its first
/// 0x200 bytes; USERD and the error notifier at their physical addresses; the group's method buffer of the
/// channel's runqueue (flags 4:4); `internalFlags` PRIVILEGE (1:0) ADMIN or USER, ERROR_NOTIFIER_TYPE (3:2) MEMORY 3
/// or NONE 1, ECC_ERROR_NOTIFIER_TYPE (5:4) NONE 1; `ProcessID`. The ChID goes back to the caller (`cid`, +0x84).
/// `err_token` is the error notifier's allocation (written by [`work_submit_token`]).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    object: u32,
    class: u32,
    user: &mut [u8],
    userd_pa: u64,
    userd_vram: bool,
    err_pa: u64,
    err_token: u64,
    err_off: u64,
    err_size: u64,
    err_vram: bool,
    err_mem: u32,
    err_ctxdma: u32,
    err_ctxdma_id: u64,
    dev_space_id: u64,
) -> Result<u32, i32> {
    if object == 0 {
        return Ok(ST_INVALID_ARGUMENT);
    }
    reconcile_pending_channel(g, client, object)?;
    if g.objs.chan(client, object).is_some() {
        return Ok(ST_INSERT_DUPLICATE_NAME);
    }
    if err_pa != 0 && err_size < 32 {
        return Ok(0x1f); // NV_ERR_INVALID_ARGUMENT: notifier backing too small for slot 1 (32 B)
    }
    let tsg_idx = g.objs.tsg(client, parent);
    let admin = unsafe { nv_rs_os_capable_admin() };
    if let Some(t) = tsg_idx {
        if g.objs.tsg[t].privileged != admin {
            return Ok(ST_INSUFFICIENT_PERMISSIONS);
        }
    }
    let slot = g
        .objs
        .chan
        .iter()
        .position(|c| c.handle == 0)
        .ok_or(ENOSPC)?;
    let chid = g.objs.free_chid(CHID_MIN).ok_or(ENOSPC)? as u32;
    let l = channel_layout(g);
    let mut pb = crate::ga10x_mem::params(l.bytes)?;
    let p = &mut pb.get()[..l.bytes];
    fw::zero(p);
    let n = l.user_end.min(user.len());
    fw::copy(&mut p[..n], &user[..n]);
    let mut flags = fw::rd32(p, 0x14).unwrap_or(0);
    let rq = (flags >> 4) & 1;
    // Clear USERD_INDEX_PAGE_FIXED/VALUE (21:12), USERD_INDEX_FIXED/VALUE (11:8), PRIVILEGED (5).
    // PAGE_FIXED=1 with INDEX_FIXED=1 returns NV_ERR_INVALID_STATE in GSP-RM.
    flags &= !((0x3ff << 12) | (0xf << 8) | (1 << 5));
    flags |= (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8;
    if admin {
        flags |= 1 << 5;
    }
    let mut chan_vas_key = fw::rd32(p, 0x1c).unwrap_or(0);
    if tsg_idx.is_none() && chan_vas_key == 0 {
        let (st, gsp_vas) = ensure_device_vas_kernel_side(g, client, parent, dev_space_id)?;
        if st != 0 {
            return Ok(st);
        }
        fw::wr32(p, 0x1c, gsp_vas).map_err(|_| EINVAL)?;
        chan_vas_key = parent;
    }
    let (mthd_pa, mthd_size, own_mthd, phys_tsg, chan_engine) = match tsg_idx {
        Some(t) => {
            let tsg = g.objs.tsg[t];
            (tsg.mthd[rq as usize], tsg.mthd_size, 0u64, 0u32, tsg.engine)
        }
        None => {
            // Standalone Device-parented channel (NVENC / NVDEC / NVJPG / OFA / non-TSG):
            // mirrors `kchannelConstruct_IMPL` + `_kchannelSendChannelAllocRpc`, which wraps
            // the channel in an implicit physical TSG (`hPhysChannelGroup`) with its own
            // fault method buffer in system memory.
            let sz = match g.ce_mthd_buf_size_status()? {
                Ok(sz) => sz,
                Err(st) => return Ok(st),
            };
            let m = g.sys.alloc(u64::from(sz))?;
            let eng = fw::rd32(p, l.engine_type).unwrap_or(0);
            let implicit_tsg = 0x5a00_0000u32 | (chid & 0xfff);
            (m, sz, m, implicit_tsg, eng)
        }
    };
    let inst = match g.mem.alloc(0x1000, 0x1000) {
        Some(a) => a,
        None => {
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
            return Err(ENOMEM);
        }
    };
    let e = |_| EINVAL;
    fw::wr32(p, 0x14, flags).map_err(e)?;
    fw::wr32(p, l.cid, 0).map_err(e)?;
    let inst_ap = if g.mem.zero_fb { 1u32 } else { 2u32 };
    let userd_ap = if userd_vram { 2u32 } else { 1u32 };
    put_memdesc(p, l.instance_mem, inst, 0x1000, inst_ap, 1)?;
    put_memdesc(p, l.userd_mem, userd_pa, 0x200, userd_ap, 1)?;
    put_memdesc(p, l.ramfc_mem, inst, 0x200, inst_ap, 1)?;
    put_memdesc(p, l.mthdbuf_mem, mthd_pa, u64::from(mthd_size), 1, 0)?;
    if phys_tsg != 0 {
        fw::wr32(p, l.h_phys_channel_group, phys_tsg).map_err(e)?;
    }
    if err_pa != 0 {
        let (ap, cache) = if err_vram { (2, 1) } else { (1, 0) };
        let desc_sz = if err_size != 0 { err_size } else { 0x1000 };
        put_memdesc(p, l.error_notifier_mem, err_pa, desc_sz, ap, cache)?;
    }
    let notifier = if err_pa != 0 { 3u32 } else { 1 };
    fw::wr32(
        p,
        l.internal_flags,
        u32::from(admin) | notifier << 2 | 1 << 4,
    )
    .map_err(e)?;
    // the name is kept with the pid, as stock prints the name its RM client stored when it was made
    // (`rmclientConstruct`, `client.c:118`), not one looked up by a pid the process may have given up since
    let mut process = ChannelProcess::NONE;
    process.pid = unsafe { nv_rs_os_tgid() };
    unsafe { nv_rs_current_comm(process.name.as_mut_ptr(), process.name.len()) };
    fw::wr32(p, l.process_id, process.pid).map_err(e)?;
    let record_channel = |g: &mut Ga10xGpu, pending: bool| {
        let h_ctxshare = fw::rd32(user, 0x18).unwrap_or(0);
        let share = if h_ctxshare != 0 {
            g.objs
                .active_shares()
                .iter()
                .find(|s| s.handle == h_ctxshare && s.client == client)
                .copied()
        } else {
            None
        };
        let share_vas = share.map_or(0, |s| s.vas);
        // a share of the channel's own (client) TSG
        let subctx = share.filter(|s| tsg_idx.is_some() && s.tsg == parent).map(|s| s.id);
        let chan_vas = if share_vas != 0 {
            share_vas
        } else if chan_vas_key != 0 {
            chan_vas_key
        } else if let Some(t) = tsg_idx {
            g.objs.tsg[t].vas
        } else {
            0
        };
        g.objs.next_chan_seq += 1;
        let alloc_seq = g.objs.next_chan_seq;
        let c = &mut g.objs.chan[slot];
        c.client = client;
        c.handle = object;
        c.parent = parent;
        c.tsg = if tsg_idx.is_some() { parent } else { 0 };
        c.internal_tsg_slot = 0;
        c.engine = chan_engine;
        c.vas = chan_vas;
        c.chid = chid;
        c.inst = inst;
        c.own_mthd = own_mthd;
        c.own_mthd_size = if own_mthd != 0 { mthd_size } else { 0 };
        c.flcn_ctx_pa = 0;
        c.flcn_ctx_root = 0;
        c.flcn_ctx_va = 0;
        c.flcn_ctx_size = 0;
        c.flcn_ctx_promoted = false;
        c.err = if err_pa != 0 && !err_vram {
            err_token
        } else {
            0
        };
        c.err_off = if err_pa != 0 && !err_vram { err_off } else { 0 };
        c.err_vram = err_pa != 0 && err_vram;
        c.err_pa = err_pa;
        c.err_size = if err_pa != 0 { err_size } else { 0 };
        c.notif_index = 1;
        c.userd_pa = userd_pa;
        let userd_mem = fw::rd32(user, l.h_userd_memory).unwrap_or(0);
        let bound_err_mem = if err_pa != 0 { err_mem } else { 0 };
        c.userd_mem = userd_mem;
        c.err_mem = bound_err_mem;
        c.err_ctxdma = if err_pa != 0 { err_ctxdma } else { 0 };
        c.err_ctxdma_id = if err_pa != 0 && err_ctxdma != 0 {
            err_ctxdma_id
        } else {
            0
        };
        c.alloc_seq = alloc_seq;
        c.privileged = admin;
        c.process = process;
        c.host_retired = pending;
        c.alloc_pending = pending;
        c.in_subctx = subctx.is_some();
        c.subctx = subctx.unwrap_or(0);
        c.uvm_retain_count = 0;
        c.free_deferred = false;
        c.runqueue = rq;
        g.objs.chan_mem_add(client, userd_mem);
        g.objs.chan_mem_add(client, bound_err_mem);
        g.objs.note_chan_used(slot);
        g.objs.chid_set(chid as usize, true);
    };
    let reply = g.rm_alloc_staged(client, parent, object, class, p);
    if reply != Ok(0) {
        if is_ga10x_ambiguous_staged(reply)
            && !rm_free_confirmed(g.rm_free(client, parent, object))
        {
            record_channel(g, true);
        } else {
            if matches!(reply, Err((_, false))) {
                g.mem.free(inst, 0x1000);
            } else {
                // Firmware saw the instance even if it rejected the allocation.
                g.mem.retire_channel_pages(&[(inst, 0x1000)]);
            }
            if own_mthd != 0 {
                g.sys.free(own_mthd, u64::from(mthd_size));
            }
        }
        return reply.map_err(|(err, _)| err);
    }
    record_channel(g, false);
    // events GSP-RM sent before this allocation returned were of the ChID's earlier channel
    g.xid_channel_allocated(chid);
    g.purge_rc_notify(chid, inst);
    // the RCs queued before this channel existed reach no TSG it joins (`alloc_seq` only grows)
    g.limit_rc_notify_members(g.objs.next_chan_seq.saturating_sub(1));
    if user.len() >= l.cid + 4 {
        fw::wr32(user, l.cid, chid).map_err(e)?;
    }
    Ok(0)
}

/// The `NV_CHANNEL_ALLOC_PARAMS` layout GSP-RM speaks (and the client sent): 615.71.09's with `ga10x_gsp_rm=615`.
pub(crate) fn channel_layout(g: &Ga10xGpu) -> nv_rs_core::gpu::gsp_gmc::rm_layout::ChannelAlloc {
    use nv_rs_core::gpu::gsp_gmc::rm_layout::{channel_alloc, CHANNEL_ALLOC_580};
    if g.gmc() {
        channel_alloc()
    } else {
        CHANNEL_ALLOC_580
    }
}

// ---- GR contexts ----

const GOLD_DEVICE: u32 = 0xcaf0_0000;
const GOLD_SUBDEV: u32 = 0xcaf0_0001;
const GOLD_GROUP: u32 = 0xcaf0_0002;

/// The handles of a GR channel of the driver's own, below `GOLD_DEVICE`.
#[derive(Clone, Copy)]
struct GrHandles {
    client: u32,
    vas: u32,
    chan: u32,
    gr: u32,
}

const GOLD: GrHandles = GrHandles {
    client: nv_rs_core::rmapi::server::INTERNAL_CLIENT_GOLDEN,
    vas: 0xbaba_0042,
    chan: 0xbaba_0045,
    gr: 0xbaba_0046,
};

/// `KGRAPHICS_SCRUBBER_HANDLE_*`: GSP-RM looks the channel up by this handle.
const GR_SCRUBBER: GrHandles = GrHandles {
    client: nv_rs_core::gpu::kchan::kernel_client::GR_SCRUBBER,
    vas: 0xdada_0042,
    chan: 0xdada_0045,
    gr: 0xdada_0046,
};

/// A golden attempt's pool ranges (main, patch, instance and USERD) and separate system method buffer.
/// `held` records possible firmware use. Only a failed client free leaves a held attempt in g.golden_held.
#[derive(Clone, Copy)]
pub(crate) struct GoldenTemps {
    held: bool,
    chid: u32,
    pages: [(u64, u64); 4],
    mthd: u64,
    mthd_size: u64,
}

/// The golden context. Before any client's GR context, NVIDIA's kernel side makes one GR channel of its own during
/// init: an internal client with device, subdevice and a kernel-managed VA space, a channel under the device (engine
/// GR0, no subcontexts, privileged, internalFlags 0x16, hPhysChannelGroup naming its internal group), PROMOTE_CTX of
/// the main, patch, global and FECS / priv-access buffers at VAs it mapped itself, and a 3D object (AMPERE_B 0xc797,
/// no parameters); GSP-RM captures the golden context image there. Then all of it is freed: in GSP-RM, and here the
/// VA space's tables and the temporary buffers. Without it the first client context GSP-RM builds faults
/// (INJECTED_BUNDLE_ERROR through subcontext 0's empty PDB).
#[inline(never)]
fn golden(g: &mut Ga10xGpu) -> Result<(), i32> {
    // an earlier attempt whose client free failed: that free again first. Until GSP-RM confirms it, nothing of that
    // attempt is freed and no new attempt starts (it would ask GSP-RM for the same handles). When that attempt made
    // the golden context, only this cleanup is left, and each GR allocation tries it again
    if g.golden_held.held {
        if !matches!(
            g.rm_free(GOLD.client, 0, GOLD.client),
            Ok(0 | ST_OBJECT_NOT_FOUND)
        ) {
            return if g.golden_done {
                Ok(())
            } else {
                Err(ga10x_gsp::EBUSY)
            };
        }
        ga10x_gsp::note(
            g.pci,
            b"golden: earlier client freed\0",
            0,
            0,
            0,
            0,
        );
        let t = g.golden_held;
        g.golden_held.held = false;
        golden_release(g, GOLD, t);
    }
    if g.golden_done {
        return Ok(());
    }
    let (r, t) = internal_gr_channel(g, GOLD);
    if r.is_ok() {
        g.golden_done = true;
        g.gr_global_init = true;
    }
    if let Some(t) = free_internal_gr_channel(g, GOLD, t) {
        g.golden_held = t;
    }
    if r.is_ok() {
        gr_scrubber_start(g);
    }
    r
}

/// Whether GSP-RM needs [`gr_scrubber_start`]: `kgraphicsInitializeBug4208224WAR_HAL` is `_TU102` on TU102, TU104
/// and TU106 (g_kernel_graphics_nvoc.c, 580.178.04) and empty on every other chip.
const fn needs_gr_scrubber(architecture: u32, implementation: u32) -> bool {
    architecture == 0x160 && matches!(implementation, 2 | 4 | 6)
}

/// NVIDIA's workaround for its bug 4208224 on TU10x (`kgraphicsInitializeBug4208224WAR_TU102`), after the golden
/// context: a second GR channel with a 3D object, never given work and kept until teardown, and
/// `NV0080_CTRL_CMD_INTERNAL_KGR_INIT_BUG4208224_WAR` { bTeardown }. Without it FECS raises an interrupt at each
/// context load and waits about 1.5 ms for GSP-RM. A failure is logged and leaves that delay.
#[inline(never)]
fn gr_scrubber_start(g: &mut Ga10xGpu) {
    let id = g.boot_id();
    if g.gr_scrubber || g.is_zero_fb() || !needs_gr_scrubber(id.architecture, id.implementation) {
        return;
    }
    let (r, t) = internal_gr_channel(g, GR_SCRUBBER);
    let r = r.and_then(|()| {
        g.rm_control(GR_SCRUBBER.client, GOLD_DEVICE, CMD_KGR_INIT_BUG4208224_WAR, &mut [0])
    });
    if r == Ok(0) {
        // its memory and ChID stay in use for the life of this GSP-RM
        g.gr_scrubber = true;
    } else {
        // what GSP-RM does not confirm as freed stays allocated the same way
        let _ = free_internal_gr_channel(g, GR_SCRUBBER, t);
    }
    ga10x_gsp::note(
        g.pci,
        b"GR scrubber channel (on, status, error)\0",
        u64::from(g.gr_scrubber),
        u64::from(r.unwrap_or(0)),
        r.err().unwrap_or(0) as u64,
        0,
    );
}

/// `kgraphicsTeardownBug4208224State_TU102`, before GSP-RM goes. The memory goes with the kernel-side area.
#[inline(never)]
pub(crate) fn gr_scrubber_stop(g: &mut Ga10xGpu) {
    if !core::mem::take(&mut g.gr_scrubber) {
        return;
    }
    let c = GR_SCRUBBER.client;
    let stopped = g.rm_control(c, GOLD_DEVICE, CMD_KGR_INIT_BUG4208224_WAR, &mut [1]);
    let freed = g.rm_free(c, 0, c);
    if stopped != Ok(0) || freed != Ok(0) {
        ga10x_gsp::error(
            g.pci,
            b"GR scrubber channel: teardown (control status, free status)\0",
            u64::from(stopped.unwrap_or(u32::MAX)),
            u64::from(freed.unwrap_or(u32::MAX)),
            0,
            0,
        );
    }
}

/// `NV0080_CTRL_CMD_INTERNAL_KGR_INIT_BUG4208224_WAR` (ctrl0080internal.h): NvBool bTeardown.
const CMD_KGR_INIT_BUG4208224_WAR: u32 = 0x0080_2046;

/// A GR channel of the driver's own with a 3D object, and the memory it uses.
#[inline(never)]
fn internal_gr_channel(g: &mut Ga10xGpu, h: GrHandles) -> (Result<(), i32>, GoldenTemps) {
    let ctx = g.ctx_sizes();
    let main = g.mem.alloc(ctx[0], 0x1000);
    let patch = g.mem.alloc(ctx[2], 0x1000);
    let inst = g.mem.alloc(0x1000, 0x1000);
    let userd = g.mem.alloc(0x1000, 0x1000);
    let chid = g.objs.free_chid(1).filter(|&c| c < CHID_MIN);
    let (st, size) = match g.ce_mthd_buf_size_status() {
        Ok(Ok(sz)) => (Ok(0), u64::from(sz)),
        Ok(Err(rm_st)) => (Ok(rm_st), 0),
        Err(e) => (Err(e), 0),
    };
    let mthd = if size != 0 {
        g.sys.alloc(size).ok()
    } else {
        None
    };
    // whether GSP-RM may hold the golden client (and so the buffers below it)
    let mut client = false;
    let mut reserved_chid = 0u32;
    let r = match (main, patch, inst, userd, chid, st, mthd) {
        (Some(main), Some(patch), Some(inst), Some(userd), Some(chid), Ok(0), Some(mthd)) => {
            // Reserve the kernel ChID in `g.objs.chids` while the client may be live so
            // `ga10x_kchan::take_ids` (`kernel_chid` in `1..8`) skips it while the channel is
            // alive in GSP-RM.
            g.objs.chid_set(chid, true);
            reserved_chid = chid as u32;
            internal_gr_channel_run(
                g,
                h,
                main,
                patch,
                ctx,
                inst,
                userd,
                reserved_chid,
                mthd,
                size,
                &mut client,
            )
        }
        _ => {
            ga10x_gsp::error(
                g.pci,
                b"golden: setup (chid, method buffer size)\0",
                chid.unwrap_or(usize::MAX) as u64,
                size,
                0,
                0,
            );
            Err(ENOMEM)
        }
    };
    let t = GoldenTemps {
        held: client,
        chid: reserved_chid,
        pages: [
            (main.unwrap_or(0), ctx[0]),
            (patch.unwrap_or(0), ctx[2]),
            (inst.unwrap_or(0), 0x1000),
            (userd.unwrap_or(0), 0x1000),
        ],
        mthd: mthd.unwrap_or(0),
        mthd_size: size,
    };
    (r, t)
}

/// Frees an [`internal_gr_channel`]; the memory comes back when GSP-RM kept its client.
#[inline(never)]
fn free_internal_gr_channel(g: &mut Ga10xGpu, h: GrHandles, t: GoldenTemps) -> Option<GoldenTemps> {
    // all of it was GSP-RM's to keep only until the free of its client; without a client GSP-RM never had any of it.
    // A failed free keeps it all, and for the golden context the next attempt frees that client first
    if t.held {
        let freed = g.rm_free(h.client, 0, h.client);
        if !matches!(freed, Ok(0 | ST_OBJECT_NOT_FOUND)) {
            ga10x_gsp::error(
                g.pci,
                b"internal GR channel: client free (status, error, client), its memory kept\0",
                u64::from(freed.unwrap_or(u32::MAX)),
                freed.err().unwrap_or(0) as u64,
                u64::from(h.client),
                0,
            );
            return Some(t);
        }
    }
    golden_release(g, h, t);
    None
}

/// Frees what an internal GR channel used: the VA space's tables, reserved ChID, and buffers. Only once GSP-RM has
/// no such client.
#[inline(never)]
fn golden_release(g: &mut Ga10xGpu, h: GrHandles, t: GoldenTemps) {
    release_kernel_vas(g, h.client, h.vas);
    if t.chid != 0 {
        g.objs.chid_set(t.chid as usize, false);
    }
    // A confirmed client free, including a retry, does not evict ZERO_FB lines from GPU L2.
    if t.held {
        g.mem.retire_channel_pages(&t.pages);
    } else {
        for (pa, sz) in t.pages {
            if pa != 0 && sz != 0 {
                g.mem.free(pa, sz);
            }
        }
    }
    if t.mthd != 0 {
        g.sys.free(t.mthd, t.mthd_size);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn internal_gr_channel_run(
    g: &mut Ga10xGpu,
    h: GrHandles,
    main: u64,
    patch: u64,
    ctx: [u64; 3],
    inst: u64,
    userd: u64,
    chid: u32,
    mthd: u64,
    mthd_size: u64,
    client: &mut bool,
) -> Result<(), i32> {
    let (chan_class, gr_class) = g.golden_classes();
    // VAs as NVIDIA's kernel side used: main, patch, bundle CB, pagepool, attribute CB, RTV, FECS event, priv access
    // map (not mapped), unrestricted priv access map
    const GID: [u16; 9] = [0, 2, 3, 4, 5, 6, 9, 10, 11];
    const GVA: [u64; 9] = [
        0x1_2002_0000,
        0x1_201b_6000,
        0x1_201b_b000,
        0x1_2024_0000,
        0x1_2100_0000,
        0x1_2026_0000,
        0x1_2001_0000,
        0,
        0x1_201c_0000,
    ];
    let mut gva = GVA;
    if ctx[0] > GVA[1] - GVA[0] {
        gva[0] = 0x1_2400_0000;
    }
    if ctx[2] > GVA[2] - GVA[1] {
        gva[1] = 0x1_2500_0000;
    }
    // those addresses fit a GA102's sizes: by the GPU's own sizes here, each aligned to its size (the attribute CB
    // must be, `kgraphicsMapCtxBuffer`)
    if g.mem.v3 {
        let mut va = GVA[6];
        for i in 0..9 {
            let size = match GID[i] {
                0 => ctx[0],
                2 => ctx[2],
                id => g.gr_global_size[id as usize],
            };
            if gva[i] != 0 && size != 0 {
                let size = size.next_power_of_two();
                gva[i] = fw::align_up(va, size);
                va = gva[i] + size;
            }
        }
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let fail = |g: &Ga10xGpu, what: &'static [u8], st: u32| {
        ga10x_gsp::error(g.pci, what, u64::from(st), 0, 0, 0);
        Err(ga10x_gsp::EIO)
    };
    // client (NV0000_ALLOC_PARAMETERS: hClient, processID), device, subdevice, VA space
    {
        let p = &mut pb.get()[..120];
        fw::wr32(p, 0, h.client).map_err(|_| EINVAL)?;
        fw::wr32(p, 4, u32::MAX).map_err(|_| EINVAL)?;
        // from here GSP-RM may have the client (a transport error leaves that open); a refusal says it has not
        *client = true;
        let st = g.rm_alloc(h.client, 0, h.client, 0, p)?;
        if st != 0 {
            *client = false;
            return fail(g, b"golden: client (status)\0", st);
        }
    }
    for (parent, object, class, len) in [
        (h.client, GOLD_DEVICE, 0x80u32, 0x38usize),
        (GOLD_DEVICE, GOLD_SUBDEV, 0x2080, 4),
        (GOLD_DEVICE, h.vas, 0x90f1, 0x38),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        let st = g.rm_alloc(h.client, parent, object, class, p)?;
        if st != 0 {
            return fail(g, b"golden: device / subdevice / VA space (status)\0", st);
        }
    }
    let (st, root) = vas_kernel_side(g, h.client, GOLD_DEVICE, h.vas, 0)?;
    if st != 0 {
        return fail(g, b"golden: VA space directories (status)\0", st);
    }
    // the buffers at their VAs, 4 KiB pages in the space's tables
    let zero_fb = g.is_zero_fb();
    for i in 0..9 {
        if gva[i] == 0 {
            continue;
        }
        let id = GID[i];
        let (pa, sz) = match id {
            0 => (main, ctx[0]),
            2 => (patch, ctx[2]),
            id => (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]),
        };
        let sys = fw::gr_ctx_buf_in_sysmem(zero_fb, id);
        let mut off = 0u64;
        while off < sz && pa != 0 {
            g.mem.map4k(root, gva[i] + off, pa + off, sys)?;
            off += 0x1000;
        }
    }
    g.mem.tlb_invalidate(0)?;
    // the channel (as NVIDIA's: GPFIFO none, 0x20 entries, flags PAGE_FIXED + ChID, PRIVILEGED; engine GR0)
    {
        let l = channel_layout(g);
        let p = &mut pb.get()[..l.bytes];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x10, 0x20).map_err(e)?;
        fw::wr32(
            p,
            0x14,
            (1 << 21) | (chid / 8) << 12 | (chid % 8) << 8 | (1 << 5),
        )
        .map_err(e)?;
        fw::wr32(p, 0x1c, h.vas).map_err(e)?;
        fw::wr32(p, l.engine_type, 1).map_err(e)?;
        let inst_ap = if g.mem.zero_fb { 1u32 } else { 2u32 };
        put_memdesc(p, l.instance_mem, inst, 0x1000, inst_ap, 1)?;
        put_memdesc(p, l.userd_mem, userd, 0x200, inst_ap, 1)?;
        put_memdesc(p, l.ramfc_mem, inst, 0x200, inst_ap, 1)?;
        put_memdesc(p, l.mthdbuf_mem, mthd, mthd_size, 1, 0)?;
        fw::wr32(p, l.h_phys_channel_group, GOLD_GROUP).map_err(e)?;
        fw::wr32(p, l.internal_flags, 0x16).map_err(e)?; // PRIVILEGE KERNEL, notifiers NONE
        fw::wr32(p, l.process_id, unsafe { nv_rs_os_tgid() }).map_err(e)?;
        let st = g.rm_alloc(h.client, GOLD_DEVICE, h.chan, chan_class, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: channel (chid, instance, root, status)\0",
            u64::from(chid),
            inst,
            root,
            u64::from(st),
        );
        if st != 0 {
            return fail(g, b"golden: channel (status)\0", st);
        }
    }
    // PROMOTE_CTX on the subdevice: hChanClient, hObject = the channel; entries with VAs
    {
        let p = &mut pb.get()[..0x230];
        fw::zero(p);
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?;
        fw::wr32(p, 0x0c, h.client).map_err(e)?;
        fw::wr32(p, 0x10, h.chan).map_err(e)?;
        let mut n = 0usize;
        for i in 0..9 {
            let id = GID[i];
            let (pa, sz) = match id {
                0 => (main, ctx[0]),
                2 => (patch, ctx[2]),
                id => (g.gr_global_pa[id as usize], g.gr_global_size[id as usize]),
            };
            // the global buffers are initialised once; an entry then only gives the VA
            let init = matches!(id, 0 | 2) || (matches!(id, 9..=11) && !g.gr_global_init);
            if pa == 0 || (gva[i] == 0 && !init) {
                continue;
            }
            let o = 0x30 + 0x20 * n;
            if init {
                let sys = fw::gr_ctx_buf_in_sysmem(zero_fb, id);
                fw::wr64(p, o, pa).map_err(e)?;
                fw::wr64(p, o + 0x10, sz).map_err(e)?;
                fw::wr32(p, o + 0x18, fw::gr_ctx_promote_phys_attr(sys)).map_err(e)?;
                fw::wr8(p, o + 0x1e, 1).map_err(e)?;
            }
            fw::wr64(p, o + 0x08, gva[i]).map_err(e)?;
            fw::wr16(p, o + 0x1c, id).map_err(e)?;
            fw::wr8(p, o + 0x1f, u8::from(gva[i] == 0)).map_err(e)?;
            n += 1;
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let st = g.rm_control(h.client, GOLD_SUBDEV, 0x2080_012b, p)?;
        ga10x_gsp::note(
            g.pci,
            b"golden: promote (buffers, status)\0",
            n as u64,
            u64::from(st),
            0,
            0,
        );
        if st != 0 {
            return fail(g, b"golden: promote (status)\0", st);
        }
    }
    // the 3D object: GSP-RM captures the golden context
    let st = g.rm_alloc(h.client, h.chan, h.gr, gr_class, &mut [])?;
    ga10x_gsp::note(
        g.pci,
        b"golden: 3D class (class, status)\0",
        u64::from(gr_class),
        u64::from(st),
        0,
        0,
    );
    if st != 0 {
        return fail(g, b"golden: 3D class (status)\0", st);
    }
    Ok(())
}

/// Maps `[0..size)` of physical memory at `pa` into `root` at `va` in 4 KiB pages with explicit
/// MMU v2 `PRIVILEGE` / `READ_ONLY` protection bits.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn map_ctx_buf(
    g: &mut Ga10xGpu,
    root: u64,
    va: u64,
    pa: u64,
    sz: u64,
    sys: bool,
    priv_only: bool,
    read_only: bool,
) -> Result<(), i32> {
    g.mem
        .map4k_range_ctx(root, va, pa, sz, sys, priv_only, read_only)
}

/// A GR or falcon context buffer of `size` bytes, 4 KiB aligned, zeroed by the CE scrubber
/// (`ga10x_scrub::zero_vram`, which falls back to CPU stores when the scrubber is not up), like client video
/// memory here and like stock's scrubbing (`ceutilsMemset`, see SD-50). CPU stores through the BAR0 window ran at about
/// 29 MB/s on a Thunderbolt-attached GA102, holding the RM API lock for each 1.6 MiB buffer. `None`: no room, or the zeroing failed; then the pages stay
/// allocated, since a CE write may still be in flight to them.
fn alloc_ctx_zeroed(g: &mut Ga10xGpu, size: u64) -> Option<u64> {
    let pa = g.mem.alloc_ctx(size, 0x1000)?;
    let bytes = size.next_multiple_of(0x1000);
    if crate::ga10x_scrub::zero_vram(g, pa, bytes).is_err() {
        ga10x_gsp::error(g.pci, b"context buffer not zeroed, kept out of use (address, bytes)\0", pa, bytes, 0, 0);
        return None;
    }
    Some(pa)
}

/// A GR object (compute / 3D / 2D / I2M) under a channel: promotes the group's GR context buffers
/// (`NV2080_CTRL_CMD_GPU_PROMOTE_CTX` 0x2080012b on the client's subdevice) before the group's first
/// GR object. For externally owned UVM VA spaces (CUDA), buffers are promoted `bNonmapped = 1`. For
/// kernel-managed RM VA spaces (Vulkan/OpenGL), per-TSG and global GR buffers (`MAIN`, `PM`, `PATCH`,
/// `BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`, `RTV_CB_GLOBAL`, `FECS_EVENT`, `UNRESTRICTED_PRIV_ACCESS_MAP`)
/// are mapped into the channel's GPU VA space and promoted with their GPU VAs (matching 580.126.09
/// `kgrobjGetPromoteIds_FWCLIENT` + `kgrctxPreparePromoteCtxBuffer`).
#[inline(never)]
pub(crate) fn gr_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let tsg_handle = g.objs.chan[c].tsg;
    let ch_vas = g.objs.chan[c].vas;
    let t = if tsg_handle == 0 {
        let implicit_tsg = 0x5a00_0000u32 | (g.objs.chan[c].chid & 0xfff);
        let ts = g.objs.free_tsg_slot().ok_or(ENOSPC)?;
        let lt = &mut g.objs.tsg[ts];
        lt.client = client;
        lt.handle = implicit_tsg;
        lt.implicit = true;
        lt.privileged = g.objs.chan[c].privileged;
        lt.engine = g.objs.chan[c].engine;
        lt.vas = ch_vas;
        lt.mthd = [0, 0];
        lt.mthd_size = 0;
        lt.ctx_promoted = false;
        lt.ctx = [0; 3];
        lt.ctx_size = [0; 3];
        lt.ctx_map_root = 0;
        lt.ctx_map_va = [0; 3];
        lt.ctx_map_len = [0; 3];
        lt.subctx = 0;
        lt.h_error = 0;
        g.objs.note_tsg_used(ts);
        g.objs.chan[c].tsg = implicit_tsg;
        g.objs.chan[c].internal_tsg_slot = (ts + 1) as u16;
        ts
    } else if g.objs.chan[c].internal_tsg_slot != 0 {
        let ts = (g.objs.chan[c].internal_tsg_slot - 1) as usize;
        if ts < MAX_TSG && g.objs.tsg[ts].handle != 0 && g.objs.tsg[ts].client == client {
            ts
        } else {
            return Err(EINVAL);
        }
    } else {
        g.objs.tsg(client, tsg_handle).ok_or(EINVAL)?
    };
    // Ok also when the golden context is in place and only the cleanup of its attempt is pending
    if !g.golden_done || g.golden_held.held {
        if let Err(e) = golden(g) {
            ga10x_gsp::error(g.pci, b"golden context (error)\0", e as u64, 0, 0, 0);
            return Ok(if e == ENOMEM {
                ST_NO_MEMORY
            } else {
                ST_INVALID_STATE
            });
        }
    }
    if !g.objs.tsg[t].ctx_promoted {
        if g.objs.tsg[t].ctx[0] != 0 || g.objs.tsg[t].ctx[1] != 0 || g.objs.tsg[t].ctx[2] != 0 {
            return Err(EBUSY); // Mapping publication or promotion remains unconfirmed.
        }
        let ctx = g.ctx_sizes();
        let mut pa = [0u64; 3];
        for k in 0..3 {
            let Some(a) = alloc_ctx_zeroed(g, ctx[k]) else {
                for (a, sz) in pa.into_iter().zip(ctx) {
                    if a != 0 {
                        g.mem.free(a, sz);
                    }
                }
                return Ok(ST_NO_MEMORY);
            };
            pa[k] = a;
        }
        let mut pb = match crate::ga10x_mem::params(0x230) {
            Ok(pb) => pb,
            Err(err) => {
                for k in 0..3 {
                    g.mem.free(pa[k], ctx[k]);
                }
                return Err(err);
            }
        };
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, 1).map_err(e)?; // engineType GR0
        fw::wr32(p, 0x0c, client).map_err(e)?; // hChanClient
        fw::wr32(p, 0x10, parent).map_err(e)?; // hObject: the channel
        let mut n = 0usize;
        let mut mapped_root = 0u64;
        let mut mapped_va = [0u64; 3];
        let mut mapped_len = [0u64; 3];
        let zero_fb = g.is_zero_fb();
        if let Some(root) = vas_root(g, client, ch_vas) {
            // Reserve deferred GR-backing reclamation capacity BEFORE writing any page-table
            // entries so `tsg_release` can transfer ownership without heap allocation if unmap
            // or TLB invalidation later fails.
            if !g.objs.reserve_unretired_gr_backing_slot() {
                for k in 0..3 {
                    g.mem.free(pa[k], ctx[k]);
                }
                return Err(ENOMEM);
            }
            // Kernel-managed RM VA space (Vulkan/OpenGL): map & promote all 3D/2D/compute GR buffers
            // in the reserved top-of-47-bit region (`KERNEL_CTX_VA_START..=KERNEL_CTX_VA_END`).
            // Global buffers (3..=6, 9, 10/11) share fixed VAs at `KERNEL_CTX_VA_START`; per-TSG buffers
            // (0, 1, 2) get unique TSG-slot-indexed VAs so multiple TSGs sharing one VA space never collide.
            const IDS: [u16; 10] = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11];
            const STRIDE: u64 = 0x0200_0000;
            // the attribute CB of a GB205 is 50 MiB, and must be aligned to its size
            const GLOBAL_STRIDE: u64 = 0x1000_0000;
            const TSG_STRIDE: u64 = 0x0600_0000;
            // every channel group's buffers stay below the Falcon context VAs
            const _: () =
                assert!(KERNEL_CTX_TSG_VA_BASE + MAX_TSG as u64 * TSG_STRIDE <= FLCN_CTX_VA_BASE);
            mapped_root = root;
            let privileged = g.objs.chan[c].privileged;
            for (slot_idx, &id) in IDS.iter().enumerate() {
                let (buf_pa, buf_sz, init_buf) = match id {
                    0 => (pa[0], ctx[0], true),
                    1 => (pa[1], ctx[1], true),
                    2 => (pa[2], ctx[2], true),
                    9 | 10 | 11 => (
                        g.gr_global_pa[id as usize],
                        g.gr_global_size[id as usize],
                        !g.gr_global_init,
                    ),
                    _ => (
                        g.gr_global_pa[id as usize],
                        g.gr_global_size[id as usize],
                        false,
                    ),
                };
                let sys = fw::gr_ctx_buf_in_sysmem(zero_fb, id);
                if buf_pa == 0 || buf_sz == 0 {
                    continue;
                }
                // Privileged channels map UNRESTRICTED_PRIV_ACCESS_MAP (11) and leave
                // PRIV_ACCESS_MAP (10) unmapped; non-privileged channels map PRIV_ACCESS_MAP
                // (10) and leave UNRESTRICTED_PRIV_ACCESS_MAP (11) unmapped (exact 580.178.04
                // `kgrctxMapGlobalCtxBuffer` / `kgrctxPromoteCtx`).
                let mapped = if privileged { id != 10 } else { id != 11 };
                if !mapped && !init_buf {
                    continue;
                }
                let va = if !mapped {
                    0
                } else if id < 3 {
                    KERNEL_CTX_TSG_VA_BASE + (t as u64) * TSG_STRIDE + u64::from(id) * STRIDE
                } else {
                    KERNEL_CTX_VA_START + (slot_idx as u64) * GLOBAL_STRIDE
                };
                if mapped {
                    // Kernel/shared GR context buffers must never be writable (or accessible) by
                    // unprivileged GPU shaders (580.126.09 `kgrctxMapGlobalCtxBuffer`): mark all
                    // GR context buffers privileged (`NV_MMU_VER2_PTE_PRIVILEGE_TRUE`), and mark
                    // `PRIV_ACCESS_MAP` (10) / `UNRESTRICTED_PRIV_ACCESS_MAP` (11) / FECS (9) read-only.
                    let read_only = matches!(id, 7 | 9 | 10 | 11);
                    if let Err(err) = map_ctx_buf(g, root, va, buf_pa, buf_sz, sys, true, read_only)
                    {
                        if id < 3 {
                            mapped_va[id as usize] = va;
                            mapped_len[id as usize] = buf_sz;
                        }
                        if !release_gr_backing(
                            g, &pa, &ctx, mapped_root, &mapped_va, &mapped_len, false,
                        ) {
                            g.objs.tsg[t].retain_gr_backing(
                                pa, ctx, mapped_root, mapped_va, mapped_len,
                            );
                        }
                        return Err(err);
                    }
                    if id < 3 {
                        mapped_va[id as usize] = va;
                        mapped_len[id as usize] = buf_sz;
                    }
                }
                let o = 0x30 + 0x20 * n;
                if init_buf {
                    fw::wr64(p, o, buf_pa).map_err(e)?;
                    fw::wr64(p, o + 0x10, buf_sz).map_err(e)?;
                    fw::wr32(p, o + 0x18, fw::gr_ctx_promote_phys_attr(sys)).map_err(e)?;
                    fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
                }
                fw::wr64(p, o + 0x08, va).map_err(e)?; // gpuVirtAddr
                fw::wr16(p, o + 0x1c, id).map_err(e)?; // bufferId
                fw::wr8(p, o + 0x1f, u8::from(!mapped)).map_err(e)?; // bNonmapped
                n += 1;
            }
            // Stores have already reached the page tables. A failed publication
            // cannot prove that the GPU stopped using the mappings. Keep the
            // fixed VA ranges and pages on the TSG until teardown.
            if let Err(err) = g.fb_flush().and_then(|()| g.mem.tlb_invalidate(root)) {
                g.objs.tsg[t].retain_gr_backing(pa, ctx, mapped_root, mapped_va, mapped_len);
                return Err(err);
            }
        } else {
            // Externally owned UVM VA space (CUDA): initialize per-TSG buffers as bNonmapped.
            for k in 0..3 {
                let o = 0x30 + 0x20 * k;
                let sys = fw::gr_ctx_buf_in_sysmem(zero_fb, k as u16);
                fw::wr64(p, o, pa[k]).map_err(e)?;
                fw::wr64(p, o + 0x10, ctx[k]).map_err(e)?;
                fw::wr32(p, o + 0x18, fw::gr_ctx_promote_phys_attr(sys)).map_err(e)?; // physAttr
                fw::wr16(p, o + 0x1c, k as u16).map_err(e)?; // MAIN, PM, PATCH
                fw::wr8(p, o + 0x1e, 1).map_err(e)?; // bInitialize
                fw::wr8(p, o + 0x1f, 1).map_err(e)?; // bNonmapped
            }
            n = 3;
            if !g.gr_global_init {
                for id in [9u16, 10, 11] {
                    let g_pa = g.gr_global_pa[id as usize];
                    if g_pa == 0 {
                        continue;
                    }
                    let o = 0x30 + 0x20 * n;
                    let sys = fw::gr_ctx_buf_in_sysmem(zero_fb, id);
                    fw::wr64(p, o, g_pa).map_err(e)?;
                    fw::wr64(p, o + 0x10, g.gr_global_size[id as usize]).map_err(e)?;
                    fw::wr32(p, o + 0x18, fw::gr_ctx_promote_phys_attr(sys)).map_err(e)?;
                    fw::wr16(p, o + 0x1c, id).map_err(e)?;
                    fw::wr8(p, o + 0x1e, 1).map_err(e)?;
                    fw::wr8(p, o + 0x1f, 1).map_err(e)?;
                    n += 1;
                }
            }
        }
        fw::wr32(p, 0x28, n as u32).map_err(e)?;
        let reply = g.rm_control_staged(client, subdevice, 0x2080_012b, p);
        if promotion_may_own_backing(reply)
            || !release_gr_backing(
                g, &pa, &ctx, mapped_root, &mapped_va, &mapped_len,
                !matches!(reply, Err((_, false))),
            )
        {
            g.objs.tsg[t].retain_gr_backing(pa, ctx, mapped_root, mapped_va, mapped_len);
        }
        if reply != Ok(0) {
            ga10x_gsp::error(
                g.pci,
                b"gr_object_alloc: promote failed (class, n, vas, status or errno)\0",
                u64::from(class),
                n as u64,
                u64::from(ch_vas),
                match reply { Ok(st) => u64::from(st), Err((err, _)) => err as u64 },
            );
            return reply.map_err(|(err, _)| err);
        }
        g.gr_global_init = true;
        g.objs.tsg[t].ctx_promoted = true;
    }
    g.rm_alloc(client, parent, object, class, params)
}

fn media_eng_desc(nv2080_engine: u32) -> Option<u32> {
    fw::media_eng_desc(nv2080_engine)
}

/// Queries (and caches) `NV2080_CTRL_CMD_GPU_GET_CONSTRUCTED_FALCON_INFO` (`0x208001b0`) from
/// GSP-RM to obtain the exact `ctxBufferSize` for a Falcon engine descriptor (`gpu.c:5350`).
#[inline(never)]
fn falcon_ctx_buffer_size(g: &mut Ga10xGpu, eng_desc: u32) -> Result<u32, i32> {
    if !g.objs.flcn_loaded {
        let mut pb = crate::ga10x_mem::params(0x504)?;
        let p = &mut pb.get()[..0x504];
        let (ic, is) = (g.mem.info.client, g.mem.info.subdevice);
        let st = g.rm_control(ic, is, 0x2080_01b0, p)?;
        if st == 0 {
            let count = (fw::rd32(p, 0).unwrap_or(0) as usize).min(32);
            for i in 0..count {
                let off = 4 + i * 20;
                g.objs.flcn_desc[i] = fw::rd32(p, off).unwrap_or(0);
                g.objs.flcn_ctx_size[i] = fw::rd32(p, off + 8).unwrap_or(0);
            }
            g.objs.flcn_count = count;
            g.objs.flcn_loaded = true;
        } else {
            return Ok(0);
        }
    }
    for i in 0..g.objs.flcn_count {
        if g.objs.flcn_desc[i] == eng_desc {
            return Ok(g.objs.flcn_ctx_size[i]);
        }
    }
    Ok(0)
}

/// Per-ChID stride (1 MiB) in the kernel-reserved Falcon context VA window.
const FLCN_CTX_VA_BASE: u64 = 0x0000_00f8_0000_0000;
const FLCN_CTX_VA_STRIDE: u64 = 0x0010_0000;

/// Video/media Falcon object (`NVC*B7_VIDEO_ENCODER`, `NVC*B0_VIDEO_DECODER`, `NVC*D1_VIDEO_NVJPG`,
/// `NVC*FA_VIDEO_OFA`) under a channel: mirrors `msencctxConstructHal_KERNEL` /
/// `nvdecctxConstructHal_KERNEL` -> `kflcnAllocContext_IMPL` (`kernel_falcon.c:279`):
/// allocates a zeroed Falcon context buffer of `ctxBufferSize`, maps it into the channel's
/// kernel-managed VA space (or promotes physical address when externally owned), calls
/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080012b`), and forwards `GSP_RM_ALLOC`.
#[inline(never)]
pub(crate) fn media_object_alloc(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    parent: u32,
    object: u32,
    class: u32,
    params: &mut [u8],
) -> Result<u32, i32> {
    let c = g.objs.chan(client, parent).ok_or(EINVAL)?;
    let (chid, eng_type, chan_vas, has_ctx_backing, ctx_promoted) = {
        let ch = &g.objs.chan[c];
        (
            ch.chid,
            ch.engine,
            ch.vas,
            ch.flcn_ctx_pa != 0,
            ch.flcn_ctx_promoted,
        )
    };
    let eng_desc = media_eng_desc(eng_type);
    let ctx_size = match eng_desc {
        Some(d) => falcon_ctx_buffer_size(g, d)?,
        None => 0,
    };
    if ctx_size != 0 && !ctx_promoted {
        let sz = fw::align_up(u64::from(ctx_size), 0x1000);
        if sz > FLCN_CTX_VA_STRIDE {
            return Ok(ST_OUT_OF_RANGE);
        }
        let vas_root = vas_root(g, client, chan_vas).unwrap_or(0);
        let retrying_retained = has_ctx_backing;
        let (pa, vas_root, va, sz) = if retrying_retained {
            let ch = &g.objs.chan[c];
            (ch.flcn_ctx_pa, ch.flcn_ctx_root, ch.flcn_ctx_va, ch.flcn_ctx_size)
        } else {
            // Room for the buffer in case its unmap fails later, as for a TSG's (`gr_object_alloc`).
            if vas_root != 0 && !g.objs.reserve_unretired_gr_backing_slot() {
                return Err(ENOMEM);
            }
            let Some(pa) = alloc_ctx_zeroed(g, sz) else {
                return Ok(ST_NO_MEMORY);
            };
            let mut va = 0u64;
            if vas_root != 0 {
                va = FLCN_CTX_VA_BASE + (u64::from(chid) * FLCN_CTX_VA_STRIDE);
                let mut off = 0u64;
                while off < sz {
                    if let Err(err) = g.mem.map4k(vas_root, va + off, pa + off, g.mem.zero_fb) {
                        let (pa, sz) = unmap_falcon(g, vas_root, va, off, (pa, sz));
                        g.mem.free(pa, sz);
                        return Err(err);
                    }
                    off += 0x1000;
                }
                let _ = g.mem.tlb_invalidate(vas_root);
            }
            (pa, vas_root, va, sz)
        };
        let discard_fresh = |g: &mut Ga10xGpu, published| {
            if !retrying_retained {
                let pages = unmap_falcon(g, vas_root, va, sz, (pa, sz));
                release_ctx_pages(g, &[pages], published);
            }
        };
        let mut pb = crate::ga10x_mem::params(0x230).inspect_err(|_| discard_fresh(g, false))?;
        let p = &mut pb.get()[..0x230];
        let e = |_| EINVAL;
        fw::wr32(p, 0x00, eng_type).map_err(e)?;
        fw::wr32(p, 0x04, client).map_err(e)?;
        fw::wr32(p, 0x08, chid).map_err(e)?;
        fw::wr32(p, 0x0c, client).map_err(e)?;
        fw::wr32(p, 0x10, parent).map_err(e)?;
        fw::wr64(p, 0x20, u64::from(ctx_size)).map_err(e)?;
        if va != 0 {
            fw::wr64(p, 0x18, va).map_err(e)?;
            fw::wr32(p, 0x28, 0).map_err(e)?;
        } else {
            fw::wr32(p, 0x28, 1).map_err(e)?;
            fw::wr64(p, 0x30, pa).map_err(e)?;
            fw::wr64(p, 0x40, sz).map_err(e)?;
            fw::wr32(p, 0x48, fw::gr_ctx_promote_phys_attr(g.mem.zero_fb)).map_err(e)?;
            fw::wr16(p, 0x4c, 0).map_err(e)?;
            fw::wr8(p, 0x4e, 1).map_err(e)?;
            fw::wr8(p, 0x4f, 1).map_err(e)?;
        }
        let reply = g.rm_control_staged(client, subdevice, 0x2080_012b, p);
        if promotion_may_own_backing(reply) {
            let ch = &mut g.objs.chan[c];
            ch.flcn_ctx_pa = pa;
            ch.flcn_ctx_root = vas_root;
            ch.flcn_ctx_va = va;
            ch.flcn_ctx_size = sz;
            ch.flcn_ctx_promoted = reply == Ok(0);
        } else {
            discard_fresh(g, !matches!(reply, Err((_, false))));
        }
        if reply != Ok(0) {
            return reply.map_err(|(err, _)| err);
        }
    }
    g.rm_alloc(client, parent, object, class, params)
}

#[inline]
pub(crate) fn rm_free_confirmed(r: Result<u32, i32>) -> bool {
    matches!(r, Ok(0 | ST_OBJECT_NOT_FOUND))
}

/// A failed ALLOC has no routing mirror. Only the recorded parent can
/// reconcile it. A live channel or a failed rollback of a live mirror must
/// still take the ordinary duplicate and free paths.
pub(crate) fn release_pending_channel(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Option<Result<u32, i32>> {
    let i = g.objs.channel_slot(client, object)?;
    if !g.objs.chan[i].alloc_pending {
        return None;
    }
    let parent = g.objs.chan[i].parent;
    let reply = g.rm_free(client, parent, object);
    if !rm_free_confirmed(reply) {
        return Some(reply);
    }
    chan_release(g, i);
    Some(Ok(0))
}

fn reconcile_pending_channel(g: &mut Ga10xGpu, client: u32, object: u32) -> Result<(), i32> {
    match release_pending_channel(g, client, object) {
        None | Some(Ok(0)) => Ok(()),
        Some(_) => Err(EBUSY),
    }
}

// ---- channel queries and controls the kernel side answers ----
/// A channel of `client` whose USERD or error notifier is the client's memory object `memory`: `(channel, group)`.
pub(crate) fn channel_using_memory(g: &Ga10xGpu, client: u32, memory: u32) -> Option<(u32, u32)> {
    g.objs.find_channel_using_memory(client, memory)
}

/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (0xc36f010a):
/// Kernel-side only on GSP-RM (mirrors `kchannelCtrlCmdGpfifoSetWorkSubmitTokenNotifIndex_IMPL` +
/// `kchannelUpdateWorkSubmitTokenNotifIndex_IMPL` in 580.126.09 `kernel_channel.c`).
#[inline(never)]
pub(crate) fn set_work_submit_token_notif_index(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    index: u32,
) -> u32 {
    let Some(c) = g.objs.live_chan(client, object) else {
        return ST_OBJECT_NOT_FOUND;
    };
    // Clobbering slot 0 (NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR) is illegal.
    if index == 0 {
        return ST_INVALID_ARGUMENT;
    }
    let Some(needed) = u64::from(index)
        .checked_add(1)
        .and_then(|n| n.checked_mul(16))
    else {
        return ST_OUT_OF_RANGE;
    };
    let ch = g.objs.chan[c];
    if ch.err_mem == 0 || ch.err_size == 0 {
        return ST_OBJECT_NOT_FOUND;
    }
    if ch.err_size < needed {
        return ST_OUT_OF_RANGE;
    }
    g.objs.chan[c].notif_index = index;
    0
}

#[inline(never)]
pub(crate) fn channel_chid(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.live_chan(client, object)?;
    Some(g.objs.chan[c].chid)
}

#[inline(never)]
pub(crate) fn channel_engine(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    Some(g.objs.chan[c].engine)
}

/// The channel's runqueue ([`Chan::runqueue`]).
pub(crate) fn channel_runqueue(g: &mut Ga10xGpu, client: u32, object: u32) -> Option<u32> {
    let c = g.objs.chan(client, object)?;
    Some(g.objs.chan[c].runqueue)
}

/// Marks channel slot(s) whose host mirror was dropped after an unconfirmed GSP-RM free as
/// ineligible for host-side control lookup and TSG error-notifier fan-out, while retaining
/// firmware-owned backing resources until `client_free`/`release_all`.
/// An RC still queued for such a channel keeps what its handler needs of it, as when the channel is freed
/// ([`crate::ga10x_gsp::Ga10xGsp::release_rc_notify`]).
#[inline(never)]
pub(crate) fn retire_channels_host(g: &mut Ga10xGpu, client: u32, object: Option<u32>) {
    for i in 0..g.objs.chan_end {
        // the fields read in place: no copy of the slot
        let c = &g.objs.chan[i];
        if c.handle != 0 && !c.host_retired && c.client == client && object.is_none_or(|h| c.handle == h) {
            let (chid, inst, seq, gone) = (c.chid, c.inst, c.alloc_seq, gone_channel(c));
            queued_rcs_lose_channel(g, chid, inst, seq, gone);
            g.objs.chan[i].host_retired = true;
        }
    }
}

/// What a queued RC's handler needs of channel `c` once it is freed or retired ([`crate::ga10x_gsp::GoneChannel`]).
fn gone_channel(c: &Chan) -> crate::ga10x_gsp::GoneChannel {
    crate::ga10x_gsp::GoneChannel {
        client: c.client,
        tsg: c.tsg,
        backed: slot0_notifier_backed(c),
        err_ctxdma: c.err_ctxdma,
        err_ctxdma_id: c.err_ctxdma_id,
    }
}

/// The channel with `chid`, instance block `inst` and `alloc_seq` `seq` is freed or retired on the host; `gone` is
/// [`gone_channel`] of it. Stock handles an RC that arrives during the free with the channel still there
/// (`Ga10xGsp::release_rc_notify`), so the RCs still queued keep what it would have changed in their handler:
///
/// - The records naming the channel keep what their handler needs of it and name no channel any more
///   ([`crate::ga10x_gsp::Ga10xGsp::release_rc_notify`]).
/// - Without notifier backing, the channel is where stock's TSG walk (`krcErrorSetNotifier_IMPL`) would have stopped
///   with `NV_ERR_OBJECT_NOT_FOUND`: each 615.71.09 TSG-scope PF record of its TSG, whichever member it names (found
///   live, or kept by a release, this one included), stops there ([`crate::ga10x_gsp::RcNotify::tsg_gate`]). A
///   member with backing would have been written and its listeners woken; nothing is left of it to write or wake.
///
/// Takes the channel's fields rather than its slot, so no caller copies a slot to pass it.
fn queued_rcs_lose_channel(g: &mut Ga10xGpu, chid: u32, inst: u64, seq: u64, gone: crate::ga10x_gsp::GoneChannel) {
    // released first: a record naming the channel that no lookup finds any more (queued after it was retired on the
    // host) then reaches its TSG through what the release kept, and is gated as well
    g.release_rc_notify(chid, inst, gone);
    if gone.tsg != 0 && !gone.backed {
        g.gate_rc_notify(gone.client, gone.tsg, seq);
    }
}

/// The queued RC `rc` is a 615.71.09 TSG-scope PF record that reaches `client`'s TSG `tsg`: the channel it names is a
/// member, found live or kept by an earlier release ([`queued_rcs_lose_channel`]).
pub(crate) fn rc_reaches_tsg(objs: &Objects, rc: &crate::ga10x_gsp::RcNotify, client: u32, tsg: u32) -> bool {
    if !rc.handler_615 || rc.gfid != 0 || rc.scope != RC_NOTIFIER_SCOPE_TSG {
        false
    } else if rc.channel_gone {
        (rc.gone.client, rc.gone.tsg) == (client, tsg)
    } else {
        objs.rc_channel(rc)
            .is_some_and(|i| (objs.chan[i].client, objs.chan[i].tsg) == (client, tsg))
    }
}

/// `RC_NOTIFIER_SCOPE_TSG` (`RC_NOTIFIER_SCOPE_CHANNEL` is 0).
const RC_NOTIFIER_SCOPE_TSG: u32 = 1;

/// Whether any channel slot of `client` (including `host_retired` entries retained after an
/// unconfirmed GSP-RM free) still references a client USERD or error-notifier memory handle. A
/// free-deferred slot does not count: GSP-RM confirmed its free, and UVM retains only its instance.
pub(crate) fn has_retained_channel_memory(g: &Ga10xGpu, client: u32) -> bool {
    g.objs.active_channels()
        .iter()
        .any(|c| {
            c.handle != 0 && !c.free_deferred && c.client == client && (c.userd_mem != 0 || c.err_mem != 0)
        })
}

/// Channels with an error notifier each: in the client allocation `token`, or in video memory for 0.
#[cfg(test)]
pub(crate) fn test_seed_notifiers(g: &mut Ga10xGpu, channels: &[(u32, u64)]) {
    for (slot, &(client, token)) in channels.iter().enumerate() {
        g.objs.test_seed_chan(slot, client, 0, 0xc36f_0000 + slot as u32, 10 + slot as u32);
        let ch = &mut g.objs.chan[slot];
        (ch.err_mem, ch.err_size, ch.err) = (0x3000, 64, token);
        (ch.err_vram, ch.err_pa) = (token == 0, 0x10_0000);
    }
}

#[cfg(test)]
pub(crate) fn test_seed_channel_userd(g: &mut Ga10xGpu, client: u32, handle: u32, userd_mem: u32) {
    g.objs.test_seed_chan(0, client, 0, handle, 0);
    g.objs.chan[0].userd_mem = userd_mem;
}

pub(crate) fn ptimer(g: &Ga10xGpu) -> u64 {
    #[cfg(test)]
    if g.mem.regs.0.is_null() {
        return 0;
    }
    if g.mem.hw_gone() {
        return u64::MAX; // `tmrGetCurrentTimeEx_IMPL` of a GPU that is not attached
    }
    let r = g.mem.regs;
    loop {
        let hi = r.rd(0x9410);
        let lo = r.rd(0x9400);
        if r.rd(0x9410) == hi {
            return u64::from(hi) << 32 | u64::from(lo);
        }
    }
}


/// Builds the `NV_VIRTUAL_FUNCTION_DOORBELL` work-submit token for `(runlist, chid)` across
/// Turing through Blackwell (`kfifoGenerateWorkSubmitTokenHal_{TU102,GA100,GB100,GB202}`).
pub(crate) fn work_submit_token_for(g: &Ga10xGpu, runlist: u8, chid: u32) -> u32 {
    // Same encoder as `work_submit_token`; the scrubber already knows its runlist id.
    nv_rs_core::gpu::gsp_engine_topology::DoorbellPolicy::for_existing_boot(g.boot_id())
        .encode(runlist, chid)
}

fn chan_engine_nv2080(g: &mut Ga10xGpu, c: usize) -> Option<u32> {
    let ch = g.objs.chan[c];
    if let Some(t) = g.objs.chan_tsg(c) {
        Some(if g.objs.tsg[t].engine != 0 {
            g.objs.tsg[t].engine
        } else {
            1
        })
    } else if ch.tsg != 0 {
        None
    } else if ch.engine != 0 {
        Some(ch.engine)
    } else {
        Some(1)
    }
}

fn write_notifier_slot(
    g: &Ga10xGpu,
    ch: &Chan,
    slot: u64,
    rec: &[u8; fw::NV_NOTIFICATION_BYTES],
) -> u32 {
    let need = fw::NV_NOTIFICATION_BYTES as u64;
    let Some(slot_off) = slot.checked_mul(need) else {
        return ST_OBJECT_NOT_FOUND;
    };
    let Some(end) = slot_off.checked_add(need) else {
        return ST_OBJECT_NOT_FOUND;
    };
    if ch.err_mem == 0 || ch.err_size < end {
        return ST_OBJECT_NOT_FOUND;
    }
    if ch.err != 0
        && let Some(base) = ch.err_off.checked_add(slot_off)
        && base.checked_add(need).is_some()
    {
        let gpu_id = unsafe { nv_rs_pci_gpu_id(g.mem.regs.0) };
        let (prefix_len, tail_len) = fw::notifier_prefix_tail(base);
        let st =
            unsafe { nv_rs_rmapi_os_kernel_write(gpu_id, ch.err, base, rec.as_ptr(), prefix_len) };
        if st != 0 {
            return st;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        return unsafe {
            nv_rs_rmapi_os_kernel_write(
                gpu_id,
                ch.err,
                base + prefix_len as u64,
                rec[prefix_len..].as_ptr(),
                tail_len,
            )
        };
    }
    // stock divergence SD-56; without video memory of its own the notifier is in system memory
    if ch.err_vram && !g.mem.zero_fb && g.mem.hw_gone() {
        return ST_INVALID_STATE;
    }
    if ch.err_vram
        && ch.err_pa != 0
        && let Some(pa) = ch.err_pa.checked_add(slot_off)
        && pa.checked_add(need).is_some()
    {
        return match fw::write_vram_notification_ordered(
            |addr| g.mem.try_rd32(addr),
            |addr, word| g.mem.try_wr32(addr, word),
            pa,
            rec,
        ) {
            Ok(()) => 0,
            Err(_) => ST_INVALID_STATE,
        };
    }
    ST_OBJECT_NOT_FOUND
}

/// Slot 0 of `ch`'s error notifier has backing: [`write_notifier_slot`] would write it rather than return
/// `NV_ERR_OBJECT_NOT_FOUND`.
fn slot0_notifier_backed(ch: &Chan) -> bool {
    ch.err_mem != 0
        && ch.err_size >= fw::NV_NOTIFICATION_BYTES as u64
        && (ch.err != 0 || (ch.err_vram && ch.err_pa != 0))
}

fn write_error_notifier_slot0(
    g: &Ga10xGpu,
    ch: &Chan,
    rec: &[u8; fw::NV_NOTIFICATION_BYTES],
) -> u32 {
    write_notifier_slot(g, ch, 0, rec)
}

fn set_error_notifier_with(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    each_in_tsg: bool,
    sample_time: impl FnMut(&Ga10xGpu) -> u64,
    write_slot: impl FnMut(&Ga10xGpu, &Chan, &[u8; fw::NV_NOTIFICATION_BYTES]) -> u32,
    on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    let Some(c) = g.objs.live_chan(client, object) else {
        return ST_OBJECT_NOT_FOUND;
    };
    let engine = chan_engine_nv2080(g, c).unwrap_or(1);
    let mut all = TsgMembers::ALL;
    write_error_notifiers(
        g,
        c,
        each_in_tsg,
        fw::ROBUST_CHANNEL_GR_EXCEPTION,
        engine,
        &mut all,
        0,
        sample_time,
        write_slot,
        on_write,
    )
}

/// Which TSG members [`write_error_notifiers`] still writes: those with `alloc_seq` above `done` (an earlier pass of
/// the same RC already wrote and notified the others) and at most `limit` (a channel allocated later joined after
/// the RC). It advances `done` past each member it finished, so a retry resumes at the member whose write failed.
/// `notify_err` is the first listener failure of a member already finished: a retry does not notify that member
/// again, and the record still ends with that status.
#[derive(Clone, Copy)]
pub(crate) struct TsgMembers {
    pub done: u64,
    pub limit: u64,
    pub notify_err: u32,
}

impl TsgMembers {
    /// Every live member, as one call of the control does.
    pub(crate) const ALL: Self = Self {
        done: 0,
        limit: u64::MAX,
        notify_err: 0,
    };
}

/// `krcErrorSetNotifier_IMPL` on channel `c`: slot 0 of the error notifier of the channel, or of every live member
/// of its TSG in insertion order when `each_in_tsg` (`RC_NOTIFIER_SCOPE_TSG`; subcontexts are supported on every
/// GSP chip), with `except_type` in `info32` and `engine` in `info16` (`krcErrorWriteNotifier_CPU`). `on_write`
/// notifies the events of an error context DMA that was written. `gate` as in [`write_tsg_notifiers`].
#[allow(clippy::too_many_arguments)]
fn write_error_notifiers(
    g: &mut Ga10xGpu,
    c: usize,
    each_in_tsg: bool,
    except_type: u32,
    engine: u32,
    members: &mut TsgMembers,
    gate: u64,
    mut sample_time: impl FnMut(&Ga10xGpu) -> u64,
    mut write_slot: impl FnMut(&Ga10xGpu, &Chan, &[u8; fw::NV_NOTIFICATION_BYTES]) -> u32,
    mut on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    let (ch_client, ch_tsg, ch_err_ctxdma, ch_err_ctxdma_id) = (
        g.objs.chan[c].client,
        g.objs.chan[c].tsg,
        g.objs.chan[c].err_ctxdma,
        g.objs.chan[c].err_ctxdma_id,
    );
    if each_in_tsg && ch_tsg != 0 {
        write_tsg_notifiers(
            g,
            ch_client,
            ch_tsg,
            gate,
            except_type,
            engine,
            members,
            sample_time,
            write_slot,
            on_write,
        )
    } else {
        let rec = fw::error_notifier_record(sample_time(g), except_type, engine);
        let st = write_slot(g, &g.objs.chan[c], &rec);
        if st == 0 && ch_err_ctxdma != 0 {
            return on_write(g, ch_err_ctxdma, ch_err_ctxdma_id);
        }
        st
    }
}

/// The TSG half of [`write_error_notifiers`]: slot 0 of every live member of `client`'s TSG `tsg` in insertion order.
/// `gate` (0 for none) is the `alloc_seq` of a member without notifier backing freed while an RC waited
/// ([`crate::ga10x_gsp::RcNotify::tsg_gate`]): where stock would have written it, the walk stops as stock's writer
/// would have (`NV_ERR_OBJECT_NOT_FOUND`). Members freed with backing are not written, and the walk goes on.
#[allow(clippy::too_many_arguments)]
fn write_tsg_notifiers(
    g: &mut Ga10xGpu,
    client: u32,
    tsg: u32,
    gate: u64,
    except_type: u32,
    engine: u32,
    members: &mut TsgMembers,
    mut sample_time: impl FnMut(&Ga10xGpu) -> u64,
    mut write_slot: impl FnMut(&Ga10xGpu, &Chan, &[u8; fw::NV_NOTIFICATION_BYTES]) -> u32,
    mut on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    // the freed member's place, unless an earlier pass of the record already went past it
    let gate = if gate > members.done && gate <= members.limit { gate } else { 0 };
    // Traverse live TSG members in membership insertion order (`alloc_seq`), matching stock
    // `kfifoChannelListAppend` + `krcErrorSetNotifier_IMPL` (`pChanList->pHead -> pNext`).
    loop {
        let next = g.objs.next_tsg_member(client, tsg, members.done, members.limit);
        if gate != 0 && next.is_none_or(|(seq, _)| seq > gate) {
            return if members.notify_err != 0 { members.notify_err } else { ST_OBJECT_NOT_FOUND };
        }
        let Some((seq, idx)) = next else {
            break;
        };
        let member = &g.objs.chan[idx];
        // Stock `krcErrorSetNotifier_IMPL` invokes the notifier writer per TSG member,
        // sampling PTIMER independently inside each member's write (`method_notification.c`).
        let rec = fw::error_notifier_record(sample_time(g), except_type, engine);
        let st = write_slot(g, member, &rec);
        if st != 0 {
            return if members.notify_err != 0 { members.notify_err } else { st };
        }
        if member.err_ctxdma != 0 {
            let notify_st = on_write(g, member.err_ctxdma, member.err_ctxdma_id);
            if notify_st != 0 && members.notify_err == 0 {
                members.notify_err = notify_st;
            }
        }
        // written and its listeners notified (or their failure kept in `notify_err`): a retry of the same record
        // resumes after it
        members.done = seq;
    }
    members.notify_err
}

/// `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER` (`0xa06f_0108`): CPU-RM only on GSP-RM
/// (`kchannelCtrlCmdSetErrorNotifier_IMPL` -> `krcErrorSetNotifier_IMPL` in 580.178.04 & 620.73.04).
/// Writes slot 0 (`ROBUST_CHANNEL_GR_EXCEPTION`, engine type, status `0xffff`) of the channel's
/// error notifier, or of every channel in its explicit TSG when `each_in_tsg` is set; stops on
/// the first channel without a valid error notifier with `NV_ERR_OBJECT_NOT_FOUND`.
#[inline(never)]
pub(crate) fn set_error_notifier(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
    each_in_tsg: bool,
    on_write: impl FnMut(&Ga10xGpu, u32, u64) -> u32,
) -> u32 {
    set_error_notifier_with(
        g,
        client,
        object,
        each_in_tsg,
        ptimer,
        write_error_notifier_slot0,
        on_write,
    )
}

/// The channel's work-submit token and runlist, encoded exactly as the
/// `GET_WORK_SUBMIT_TOKEN` ctrl computes them (engine topology projection
/// plus `DoorbellPolicy` for this boot).
fn chan_submit_token(g: &mut Ga10xGpu, c: usize) -> Option<(u32, u32)> {
    let ch = g.objs.chan[c];
    let engine_nv2080 = chan_engine_nv2080(g, c)?;
    let policy = nv_rs_core::gpu::gsp_engine_topology::DoorbellPolicy::for_existing_boot(g.boot_id());
    let token = g
        .engine_topology()
        .work_submit_token(policy, engine_nv2080, ch.chid)?;
    let runlist = g.engine_topology().observed_runlist(engine_nv2080)?;
    Some((token, u32::from(runlist)))
}

/// `(retained handle, gpu id, chan slot)` per live UVM retain of a
/// GSP-hosted channel, keyed by the registry's retained handle so the
/// deferred unpin path (which carries only the handle) can find the
/// channel again. Accessed only under the RM API node's lock.
static mut GSP_PINS: [(u64, u32, u32); nv_rs_core::uvm::interface_dispatch::MAX_UVM_RETAINED_CHANNELS] =
    [(0, 0, 0); nv_rs_core::uvm::interface_dispatch::MAX_UVM_RETAINED_CHANNELS];

/// Pins a retained GSP-hosted channel and returns its work-submit token,
/// its identity as UVM's instance table keys it ([`uvm_instance`], with the
/// runlist the token names) and whether it runs on GR. A channel without a
/// group has group 0 and no subcontext. The token is the value the
/// `GET_WORK_SUBMIT_TOKEN` ctrl returns for the channel; unlike the ctrl
/// path this does not write the error-notifier record. Pinning defers the
/// instance/ChID recycling in `chan_release` until the matching
/// `unpin_gsp_retained`, so the published instance stays valid (and
/// uniquely matchable by fault lookups) while retained.
pub(crate) fn pin_retained_channel(
    g: &mut Ga10xGpu,
    retained: u64,
    gpu_id: u32,
    client: u32,
    object: u32,
) -> Option<(u32, nv_rs_core::uvm::r620_faults::InstanceEntry, bool)> {
    let c = g.objs.live_chan(client, object)?;
    let (token, runlist) = chan_submit_token(g, c)?;
    if retained == 0 {
        return None;
    }
    let ch = g.objs.chan[c];
    let (mut entry, gr) = uvm_instance(g, client, object).unwrap_or((
        nv_rs_core::uvm::r620_faults::InstanceEntry {
            aperture: inst_aperture(g),
            inst_ptr: ch.inst,
            chid: ch.chid,
            ..Default::default()
        },
        false,
    ));
    entry.runlist = runlist;
    // SAFETY: the caller holds the RM API node's lock, which serializes every access to the pins.
    unsafe {
        let pins = &mut *core::ptr::addr_of_mut!(GSP_PINS);
        if pins.iter().any(|e| e.0 == retained) {
            return Some((token, entry, gr));
        }
        let slot = pins.iter_mut().find(|e| e.0 == 0)?;
        *slot = (retained, gpu_id, c as u32);
    }
    g.objs.chan[c].uvm_retain_count = g.objs.chan[c].uvm_retain_count.saturating_add(1);
    Some((token, entry, gr))
}

/// Drops one retain pin on chan slot `i`; when the last pin goes and a
/// free was deferred, the release deferred in `chan_release` completes.
fn unpin_retained_channel(g: &mut Ga10xGpu, i: usize) {
    let (count, deferred) = {
        let ch = &mut g.objs.chan[i];
        ch.uvm_retain_count = ch.uvm_retain_count.saturating_sub(1);
        (ch.uvm_retain_count, ch.free_deferred)
    };
    if count == 0 && deferred {
        chan_release(g, i);
    }
}

/// Drops the GSP pin recorded for `retained`, if any, completing a
/// deferred channel release when it was the last retain.
pub(crate) fn unpin_gsp_retained(retained: u64) {
    // SAFETY: the caller holds the RM API node's lock, which serializes every access to the pins.
    let found = unsafe {
        let pins = &mut *core::ptr::addr_of_mut!(GSP_PINS);
        pins.iter_mut()
            .find(|e| e.0 == retained && retained != 0)
            .map(|e| {
                let v = (e.1, e.2);
                *e = (0, 0, 0);
                v
            })
    };
    if let Some((gpu_id, idx)) = found {
        if let Some(g) = crate::ga10x::get(gpu_id) {
            unpin_retained_channel(g, idx as usize);
        }
    }
}

/// What the CPU-RM half of an `RC_TRIGGERED` leaves to the caller ([`rc_triggered`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RcOutcome {
    /// A notifier write found the memory busy (an overlapping DMA unmap, `nv_rs_rmapi_os_kernel_write`), whatever
    /// else failed: the caller keeps the record and applies it again later. Nobody else is notified yet.
    Busy,
    /// The handler stopped with this status (0: nothing to do for CPU-RM); nobody else is notified.
    Stopped(u32),
    /// `gpuNotifySubDeviceEvent(NV2080_NOTIFIERS_RC_ERROR, info32 = exceptType, info16 = partitionAttributionId)` is
    /// next.
    NotifySubdevices,
}

/// The CPU-RM half of an `RC_TRIGGERED` (`_kgspRpcRCTriggered`), up to the subdevice notification:
///
/// - 615.71.09 and later (`rc.handler_615`; kernel_gsp.c:717-840, the same in 620.85.02): a VF record (`gfid` != 0)
///   ends there. For a PF record the engine needs a CHID manager (a reported runlist, `kfifoGetChidMgrFromType`,
///   :734-744), then the channel is found by `chid` or by its instance block (`Objects::rc_channel`); none is
///   `NV_ERR_INVALID_CHANNEL`. Its error notifier is written (`krcErrorSetNotifier`, the record's scope), then
///   `krcErrorNotifyClients_KERNEL`: per channel of the scope the events of its error context DMA, or, without one,
///   its own RC event (`kchannelNotifyEvent`, `rcNotifierIndex` 0 for every GPFIFO class).
/// - A channel freed or retired while its record waited ([`crate::ga10x_gsp::RcNotify::channel_gone`]; stock handled
///   the record before the free returned): the same steps for the scope's surviving channels, without the freed
///   one's write and wakes. Where stock would have written the notifier of a freed channel without backing, the
///   named one or another member of its TSG ([`crate::ga10x_gsp::RcNotify::tsg_gate`]), the handler stops with
///   `NV_ERR_OBJECT_NOT_FOUND` as it would have (615.71.09 handler only).
/// - 580.178.04: the engine's CHID manager first, for any record; a PF record's channel by `chid` (none:
///   `NV_ERR_INVALID_CHANNEL`); GSP-RM writes the notifier (CPU-RM only with Confidential Computing, not run here);
///   `krcErrorSendEventNotifications_KERNEL`: the error context DMAs of the scope, no fallback, and the subdevice
///   notification also for a VF record without a channel.
///
/// [`RcOutcome::Busy`] when a notifier write found the memory busy: the caller applies the record again later. For a
/// TSG-scope record, `rc.tsg_done` then names the members already written and notified, and the retry resumes after
/// them, so no listener is notified twice by the writes for one RC; `rc.tsg_limit` keeps out members allocated after
/// the record was queued, in the writes and in the client notifications.
///
/// A listener that cannot be woken stops nothing: stock's writer ignores `notifyEvents`' status
/// (`krcErrorWriteNotifier_CPU`, kernel_rc_notification.c:180-186 of 615.71.09), and so do
/// `krcErrorSendEventNotificationsCtxDma_FWCLIENT` (:455-469) and `gpuNotifySubDeviceEvent` (gpu_rmapi.c:720). A
/// channel's error context DMA is woken twice, as in stock: once by the writer, once by `krcErrorNotifyClients`.
///
/// `wake_ctxdma(g, client, ctxdma, id)` wakes the events of an error context DMA, `wake_channel(g, client, channel)`
/// a channel's RC event (index 0).
pub(crate) fn rc_triggered(
    g: &mut Ga10xGpu,
    rc: &mut crate::ga10x_gsp::RcNotify,
    mut wake_ctxdma: impl FnMut(&Ga10xGpu, u32, u32, u64) -> u32,
    mut wake_channel: impl FnMut(&Ga10xGpu, u32, u32) -> u32,
) -> RcOutcome {
    let pf = rc.gfid == 0;
    if rc.handler_615 && !pf {
        return RcOutcome::Stopped(0);
    }
    if g.engine_topology().observed_runlist(rc.engine).is_none() {
        return RcOutcome::Stopped(ST_INVALID_ARGUMENT);
    }
    if !pf {
        // 580.178.04: no channel for a VF record, the subdevices are still notified
        return RcOutcome::NotifySubdevices;
    }
    let found = g.objs.rc_channel(rc);
    // every channel of the scope is of this one's client (a TSG's members are)
    let (client, tsg) = match found {
        Some(c) => (g.objs.chan[c].client, g.objs.chan[c].tsg),
        // freed while the record waited (`Ga10xGsp::release_rc_notify`): stock handled the record with the channel
        // still there, so everything but that channel's own write and wakes is made
        None if rc.channel_gone => (rc.gone.client, rc.gone.tsg),
        None => return RcOutcome::Stopped(ST_INVALID_CHANNEL),
    };
    let each_in_tsg = rc.scope == RC_NOTIFIER_SCOPE_TSG;
    if rc.handler_615 {
        let mut busy = false;
        let mut members = TsgMembers {
            done: rc.tsg_done,
            limit: rc.tsg_limit,
            notify_err: 0,
        };
        let write = |g: &Ga10xGpu, ch: &Chan, rec: &[u8; fw::NV_NOTIFICATION_BYTES]| {
            let st = write_error_notifier_slot0(g, ch, rec);
            busy |= st == ST_BUSY_RETRY;
            st
        };
        let wake = |g: &Ga10xGpu, err_ctxdma: u32, err_ctxdma_id: u64| {
            let _ = wake_ctxdma(g, client, err_ctxdma, err_ctxdma_id);
            0
        };
        let st = match found {
            Some(c) => write_error_notifiers(
                g,
                c,
                each_in_tsg,
                rc.except_type,
                rc.engine,
                &mut members,
                rc.tsg_gate,
                ptimer,
                write,
                wake,
            ),
            // the freed member is not written; where stock would have written one without backing, the walk stops
            None if each_in_tsg && tsg != 0 => write_tsg_notifiers(
                g,
                client,
                tsg,
                rc.tsg_gate,
                rc.except_type,
                rc.engine,
                &mut members,
                ptimer,
                write,
                wake,
            ),
            None if rc.gone.backed => 0,
            None => ST_OBJECT_NOT_FOUND,
        };
        rc.tsg_done = members.done;
        if busy {
            return RcOutcome::Busy;
        }
        if st != 0 {
            return RcOutcome::Stopped(st);
        }
    }
    // The channel the record named was freed or retired while it waited: stock handled the record with the channel
    // still there and woke its error context DMA too. A DMA that outlives the channel is still woken (`wake_ctxdma`
    // checks the object id); the channel's own RC event went with it.
    if found.is_none() && rc.gone.err_ctxdma != 0 {
        let _ = wake_ctxdma(g, client, rc.gone.err_ctxdma, rc.gone.err_ctxdma_id);
    }
    // krcErrorSendEventNotificationsCtxDma_FWCLIENT: the scope's channels in list order
    let mut notify = |g: &Ga10xGpu, i: usize| {
        let ch = &g.objs.chan[i];
        if ch.err_ctxdma != 0 {
            let _ = wake_ctxdma(g, client, ch.err_ctxdma, ch.err_ctxdma_id);
        } else if rc.handler_615 {
            let _ = wake_channel(g, client, ch.handle);
        }
    };
    if each_in_tsg && tsg != 0 {
        let mut prev_seq = 0u64;
        while let Some((seq, i)) = g.objs.next_tsg_member(client, tsg, prev_seq, rc.tsg_limit) {
            notify(g, i);
            prev_seq = seq;
        }
    } else if let Some(c) = found {
        notify(g, c);
    }
    RcOutcome::NotifySubdevices
}

/// How often, 1 ms apart, [`rc_all_channels`] waits for busy notifier memory in all.
const RC_ALL_BUSY_MS: u32 = 100;

/// The notifications of `kgspRcAndNotifyAllChannels_IMPL` (580.178.04; `krcRcAndNotifyAllChannels_IMPL` from 615.71.09):
/// every live channel but those of clients that `skip` names gets `except_type` in its error notifier and its
/// listeners woken, each with [`rc_triggered`] in the channel's own scope. Stock halts the channels first; here the
/// caller frees them right after, so a busy notifier (an overlapping DMA unmap) is tried again here, for
/// [`RC_ALL_BUSY_MS`] over all channels, and not in a later event pass. A channel whose notifier cannot be written has
/// its listeners woken all the same, as in stock. Returns how many channels were told, how many could not be, for want
/// of a notifier or because its memory stayed busy, and how many of both have a listener that could not be woken (stock
/// ignores that).
pub(crate) fn rc_all_channels(
    g: &mut Ga10xGpu,
    except_type: u32,
    skip: impl Fn(u32) -> bool,
    mut wake_ctxdma: impl FnMut(&Ga10xGpu, u32, u32, u64) -> u32,
    mut wake_channel: impl FnMut(&Ga10xGpu, u32, u32) -> u32,
) -> (u32, u32, u32) {
    let (mut told, mut failed, mut unwoken) = (0, 0, 0);
    let mut waits = RC_ALL_BUSY_MS;
    for i in 0..g.objs.chan_end {
        let ch = &g.objs.chan[i];
        if ch.handle == 0 || ch.host_retired || skip(ch.client) {
            continue;
        }
        let mut rc = crate::ga10x_gsp::RcNotify {
            chid: ch.chid,
            except_type,
            tsg_limit: u64::MAX,
            handler_615: true,
            ..Default::default()
        };
        rc.engine = chan_engine_nv2080(g, i).unwrap_or(1);
        let missed = core::cell::Cell::new(false);
        let woken = |st: u32| {
            missed.set(missed.get() || st != 0);
            st
        };
        loop {
            let outcome = rc_triggered(
                g,
                &mut rc,
                |g, client, ctxdma, id| woken(wake_ctxdma(g, client, ctxdma, id)),
                |g, client, channel| woken(wake_channel(g, client, channel)),
            );
            match outcome {
                RcOutcome::Busy if waits != 0 => {
                    waits -= 1;
                    crate::ga10x_gsp::sleep_us(1000);
                    continue;
                }
                RcOutcome::NotifySubdevices => told += 1,
                RcOutcome::Busy | RcOutcome::Stopped(_) => {
                    failed += 1;
                    let ch = &g.objs.chan[i];
                    if ch.err_ctxdma != 0 {
                        woken(wake_ctxdma(g, ch.client, ch.err_ctxdma, ch.err_ctxdma_id));
                    } else {
                        woken(wake_channel(g, ch.client, ch.handle));
                    }
                }
            }
            break;
        }
        unwoken += u32::from(missed.get());
    }
    (told, failed, unwoken)
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`: `NV_CTRL_VF_DOORBELL` RUNLIST_ID (22:16) | VECTOR (11:0) = ChID
/// (`kfifoGenerateWorkSubmitTokenHal_GA100`). As `kchannelNotifyWorkSubmitToken`, the token also goes into the
/// channel's error notifier, `NvNotification` slot `token_notif_idx` (default 1 =
/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN`):
/// timeStamp (PTIMER ns), info32 = token, info16 = 0, status = IN_PROGRESS | 0x7fff, the status written last. libcuda
/// reads the token there and rings the doorbell only once it has it.
#[inline(never)]
pub(crate) fn work_submit_token(
    g: &mut Ga10xGpu,
    client: u32,
    object: u32,
) -> Result<Option<u32>, u32> {
    let Some(c) = g.objs.live_chan(client, object) else {
        return if g.objs.chan(client, object).is_some() {
            Err(ST_OBJECT_NOT_FOUND)
        } else {
            Ok(None)
        };
    };
    let ch = g.objs.chan[c];
    let Some((token, _runlist)) = chan_submit_token(g, c) else {
        return Ok(None);
    };
    let slot = u64::from(ch.notif_index.max(1));
    let notif_off = slot * 16;
    if ch.err_mem != 0
        && notif_off
            .checked_add(16)
            .is_some_and(|end| end <= ch.err_size)
        && ((ch.err != 0 && ch.err_off.checked_add(notif_off + 16).is_some())
            || (ch.err_vram && ch.err_pa != 0 && ch.err_pa.checked_add(notif_off + 16).is_some()))
    {
        // NvNotification slot `notif_index` at `err_off`: timeStamp, info32, then info16 + status (written last)
        let ns = ptimer(g);
        let mut rec = [0u8; fw::NV_NOTIFICATION_BYTES];
        let _ = fw::wr64(&mut rec, 0, ns);
        let _ = fw::wr32(&mut rec, 8, token);
        let _ = fw::wr32(&mut rec, 12, 0xffff_0000);
        let st = write_notifier_slot(g, &g.objs.chan[c], slot, &rec);
        if st != 0 {
            return Err(st);
        }
    }
    Ok(Some(token))
}

/// UVM stops a channel before it unmaps the channel's context buffers (`uvm_va_space_destroy` ->
/// `remove_gpu_va_space`). NVIDIA's UVM (`nvGpuOpsStopChannel`) sends `NVA06F_CTRL_CMD_STOP_CHANNEL` (0xa06f0112,
/// the caller's bImmediate: 580.178.04 nv_gpu_ops.c:10960; one NvBool, ctrla06fgpfifo.h:241-243) on the channel, then
/// for a GR channel `NV2080_CTRL_CMD_GPU_EVICT_CTX` (0x2080012c: engineType GR0, hClient, ChID 0, hChanClient, hObject;
/// 20 bytes) on its session's subdevice, so the engine saves the context while the buffers are still mapped. Here on
/// the channel's own client and subdevice (`channel_stop::gsp_stop_channel`). EVICT_CTX goes out whatever
/// STOP_CHANNEL returned, as in stock (each control is only `NV_ASSERT_OK`, nv_gpu_ops.c:10961-10988).
///
/// `Unconfirmed` when neither control was answered: nothing shows that GSP-RM finished the stop, and the integrated
/// UVM then keeps the channel's GPU VA space instead of unmapping it (`VaSpace::remove_gpu_va_space`). Logged once
/// here. A channel the kernel side no longer has was freed in GSP-RM (`obj_free` runs only after GSP-RM freed it):
/// `Stopped`.
#[inline(never)]
pub(crate) fn stop_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    immediate: bool,
) -> ChannelStop {
    let Some(c) = g.objs.chan(client, handle) else {
        return ChannelStop::Stopped;
    };
    let ch = g.objs.chan[c];
    let engine = if ch.tsg != 0 {
        g.objs.chan_tsg(c).map_or(1, |t| {
            if g.objs.tsg[t].engine != 0 {
                g.objs.tsg[t].engine
            } else {
                1
            }
        })
    } else if ch.engine != 0 {
        ch.engine
    } else {
        1
    };
    // A STOP_CHANNEL whose reply wait timed out here (bImmediate = 0 may wait for a busy channel) does not skip
    // EVICT_CTX. GSP-RM answers in order (620.73.04 kernel_gsp.c:3957-3961, :1852-1854), so EVICT_CTX's reply
    // comes only after GSP-RM has finished the stop; the late STOP_CHANNEL reply is dropped as stale
    // (`Ga10xGsp::wait`).
    let r = channel_stop::gsp_stop_channel(
        &mut |object, cmd, p: &mut [u8]| g.rm_control(client, object, cmd, p),
        client,
        subdevice,
        handle,
        engine == 1,
        immediate,
    );
    let (st, st2) = (r.stop.unwrap_or(0), r.evict.map_or(0, |e| e.unwrap_or(0)));
    if st != 0 || st2 != 0 {
        ga10x_gsp::error(
            g.pci,
            b"stop channel: STOP_CHANNEL, EVICT_CTX status (handle)\0",
            u64::from(st),
            u64::from(st2),
            u64::from(handle),
            0,
        );
    }
    let outcome = r.outcome();
    if outcome == ChannelStop::Unconfirmed {
        let errno =
            |reply: Result<u32, i32>| reply.err().map_or(0, |e| u64::from(e.unsigned_abs()));
        ga10x_gsp::error(
            g.pci,
            b"stop channel: no answer to STOP_CHANNEL or EVICT_CTX, not confirmed stopped (errno, errno, handle)\0",
            errno(r.stop),
            r.evict.map_or(0, errno),
            u64::from(handle),
            0,
        );
    }
    outcome
}

/// UVM_REGISTER_CHANNEL: runlist, group index, and the context buffers UVM maps into the VA space, by PROMOTE_CTX
/// id (as NVIDIA's UVM bound them on this card: MAIN 0, PM 1, PATCH 2 of the group; BUNDLE_CB 3, PAGEPOOL 4,
/// ATTRIBUTE_CB 5, RTV_CB 6, FECS_EVENT 9, PRIV_ACCESS_MAP 10,
/// UNRESTRICTED_PRIV_ACCESS_MAP 11 of the GPU).
#[inline(never)]
pub(crate) fn channel_info(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    ids: &mut [u32; 12],
    pa: &mut [u64; 12],
    size: &mut [u64; 12],
) -> Option<(u32, u32, usize)> {
    let c = g.objs.chan(client, handle)?;
    let t = g.objs.chan_tsg(c)?;
    let tsg = g.objs.tsg[t];
    let runlist = g.engine_topology().uvm_runlist(if tsg.engine != 0 { tsg.engine } else { 1 });
    let mut k = 0usize;
    if tsg.ctx_promoted {
        // Retain the aperture used for PROMOTE_CTX. UVM consumes bit 63 as
        // a sysmem tag, stripping it before encoding the DMA address.
        let zero_fb = g.is_zero_fb();
        let descriptor = |id: u16, addr: u64| {
            if addr != 0 && fw::gr_ctx_buf_in_sysmem(zero_fb, id) {
                addr | (1u64 << 63)
            } else {
                addr
            }
        };
        for (id, sz) in [
            (0u32, fw::align_up(tsg.ctx_size[0], 0x1000)),
            (1, fw::align_up(tsg.ctx_size[1], 0x1000)),
            (2, fw::align_up(tsg.ctx_size[2], 0x1000)),
        ] {
            ids[k] = id;
            pa[k] = descriptor(id as u16, tsg.ctx[id as usize]);
            size[k] = sz;
            k += 1;
        }
        for id in [3usize, 4, 5, 6, 9, 10, 11] {
            if g.gr_global_pa[id] == 0 {
                continue;
            }
            ids[k] = id as u32;
            pa[k] = descriptor(id as u16, g.gr_global_pa[id]);
            size[k] = g.gr_global_size[id];
            k += 1;
        }
    }
    Some((runlist, t as u32, k))
}

/// The VA space handle `client`'s channel `handle` is bound to (`Chan::vas`: a `FERMI_VASPACE_A`, a `Device` standing
/// for its default VA space, or `0` for its device's default), `None` when the channel is not on `g`.
pub(crate) fn chan_vas(g: &Ga10xGpu, client: u32, handle: u32) -> Option<u32> {
    g.objs.chan(client, handle).map(|c| g.objs.chan[c].vas)
}

/// UVM_REGISTER_CHANNEL: the channel as UVM's fault handler keys it (`nvGpuOpsRetainChannel` and its helpers,
/// nv_gpu_ops.c:10179-10346 of 615.71.09): its instance block (in video memory), runlist and group, ChID. In a
/// subcontext only a GR channel allocated with a context share of its own TSG (`nvGpuOpsGetChannelSubctxInfo`,
/// :10287-10346), with the TSG's subcontext count GR reports (`kfifoChannelGroupGetLocalMaxSubcontext`, no MIG:
/// `MAX_SUBCONTEXT_COUNT`); SMC VEID offset 0 (no MIG, `nvGpuOpsGetChannelSmcInfo`). `va_space` is the caller's.
/// Also whether the channel runs on GR (`UVM_GPU_CHANNEL_ENGINE_TYPE_GR`).
#[inline(never)]
pub(crate) fn uvm_instance(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
) -> Option<(nv_rs_core::uvm::r620_faults::InstanceEntry, bool)> {
    let c = g.objs.chan(client, handle)?;
    let t = g.objs.chan_tsg(c)?;
    let engine = chan_engine_nv2080(g, c).unwrap_or(1);
    // NV2080_ENGINE_TYPE_GR0..GR7
    let gr = (1..=8).contains(&engine);
    let tsg = g.objs.tsg[t];
    let runlist = g.engine_topology().uvm_runlist(if tsg.engine != 0 { tsg.engine } else { 1 });
    let ch = g.objs.chan[c];
    let in_subctx = gr && ch.in_subctx;
    let entry = nv_rs_core::uvm::r620_faults::InstanceEntry {
        aperture: inst_aperture(g),
        inst_ptr: ch.inst,
        runlist,
        tsg_id: t as u32,
        in_subctx,
        subctx_id: if in_subctx { ch.subctx } else { 0 },
        tsg_max_subctx: g.gr_max_subctx,
        smc_ve_id_offset: 0,
        va_space: 0,
        chid: ch.chid,
    };
    Some((entry, gr))
}

/// The binding: PROMOTE_CTX with each buffer's GPU VA (bInitialize 0, bNonmapped 0) on the client's subdevice, as
/// NVIDIA's UVM `BindChannelResources` did (hChanClient = the channel's client, hObject = the channel).
#[inline(never)]
pub(crate) fn bind_channel(
    g: &mut Ga10xGpu,
    client: u32,
    subdevice: u32,
    handle: u32,
    ids: &[u32],
    vas: &[u64],
) -> Result<u32, i32> {
    let n = ids.len().min(vas.len());
    if n > 16 {
        return Err(EINVAL);
    }
    let mut pb = crate::ga10x_mem::params(0x230)?;
    let p = &mut pb.get()[..0x230];
    let e = |_| EINVAL;
    fw::wr32(p, 0x00, 1).map_err(e)?;
    fw::wr32(p, 0x0c, client).map_err(e)?;
    fw::wr32(p, 0x10, handle).map_err(e)?;
    fw::wr32(p, 0x28, n as u32).map_err(e)?;
    for i in 0..n {
        fw::wr64(p, 0x30 + 0x20 * i + 0x08, vas[i]).map_err(e)?;
        fw::wr16(p, 0x30 + 0x20 * i + 0x1c, ids[i] as u16).map_err(e)?;
    }
    g.rm_control(client, subdevice, 0x2080_012b, p)
}

/// Controls whose answer NVIDIA's kernel side shapes from GSP-RM's: `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`
/// (0x20800170: only the engines it exposes) and `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (0x20802a0a: the exposed CEs
/// present, under 580 the first two non-GR CEs given SYSMEM_READ and SYSMEM_WRITE).
#[inline(never)]
pub(crate) fn kernel_view(g: &mut Ga10xGpu, cmd: u32, p: &mut [u8]) {
    if g.mem.info.engine_caps[0] == 0 {
        return;
    }
    if cmd == 0x2080_0170 && p.len() >= 4 {
        nv_rs_core::gpu::gsp_split_turing::filter_engine_list(g.mem.exposed_engines(), p);
    } else if cmd == 0x2080_2a0a && p.len() >= 0x88 {
        let engines = g.mem.exposed_engines();
        // Preserve the 580 assignment policy; GMC does not synthesize
        // SYSMEM_READ/WRITE flags. Existing firmware caps are authoritative.
        nv_rs_core::gpu::gsp_split_turing::filter_ce_caps(engines, !g.gmc(), p);
    }
}

/// `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (0x00801813 on the device: physAddress, numEntries, flags (APERTURE 1:0
/// 0 = video memory, 1 = coherent system; ALL_CHANNELS 3), hVASpace, chId, subDeviceId (instance + 1), pasid; 0x20
/// bytes; as NVIDIA's UVM: 4 PDE3 entries, or 2 PDE4 entries in MMU format version 3, flags 8, subDeviceId 1, pasid 0xffffffff).
#[inline(never)]
pub(crate) fn set_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
    root: u64,
    sysmem: bool,
) -> Result<u32, (i32, bool)> {
    let mut p = [0u8; 0x20];
    let e = |_| (EINVAL, false);
    fw::wr64(&mut p, 0, root).map_err(e)?;
    fw::wr32(&mut p, 0x08, if g.mem.v3 { 2 } else { 4 }).map_err(e)?;
    fw::wr32(&mut p, 0x0c, (1 << 3) | u32::from(sysmem)).map_err(e)?;
    fw::wr32(&mut p, 0x10, vas).map_err(e)?;
    fw::wr32(&mut p, 0x18, 1).map_err(e)?;
    fw::wr32(&mut p, 0x1c, u32::MAX).map_err(e)?;
    g.rm_page_directory_control(client, device, 0x0080_1813, &mut p)
}

/// `NV0080_CTRL_CMD_DMA_UNSET_PAGE_DIRECTORY` (0x00801814: hVASpace, subDeviceId).
#[inline(never)]
pub(crate) fn unset_page_directory(
    g: &mut Ga10xGpu,
    client: u32,
    device: u32,
    vas: u32,
) -> Result<u32, (i32, bool)> {
    let mut p = [0u8; 8];
    fw::wr32(&mut p, 0, vas).map_err(|_| (EINVAL, false))?;
    fw::wr32(&mut p, 4, 1).map_err(|_| (EINVAL, false))?;
    g.rm_page_directory_control(client, device, 0x0080_1814, &mut p)
}

/// `NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO` for the CPU clocks, as NVIDIA's kernel side
/// (`subdevice_ctrl_timer_kernel.c`): GSP-RM cannot read them. Params (264 B): cpuClkId u8, sampleCount u8,
/// samples[16] { u64 cpuTime, u64 gpuTime } at +8. `None`: the GSP's own clock, GSP-RM answers.
#[inline(never)]
pub(crate) fn time_correlation(g: &mut Ga10xGpu, p: &mut [u8]) -> Option<u32> {
    if p.len() < 264 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let (id, n) = (p[0], usize::from(p[1]));
    if id >> 4 == 1 {
        return None;
    }
    if id >> 4 != 0 || n > 16 {
        return Some(ST_INVALID_ARGUMENT);
    }
    let clock = match id & 0xf {
        1 => 1, // OSTIME: microseconds since the epoch
        2 => 2, // TSC
        3 => 3, // PLATFORM_API: CLOCK_MONOTONIC_RAW, ns
        _ => return Some(ST_NOT_SUPPORTED),
    };
    for i in 0..n {
        let o = 8 + 16 * i;
        if clock == 3 {
            // the GPU time between two CPU reads, the pair with the shortest gap of three
            let r = g.mem.regs;
            let (mut best, mut cpu, mut gpu) = (u64::MAX, 0u64, 0u64);
            for _ in 0..3 {
                let hi = r.rd(0x9410);
                let a = unsafe { nv_rs_os_cpu_clock(3) };
                let lo = r.rd(0x9400);
                let b = unsafe { nv_rs_os_cpu_clock(3) };
                if r.rd(0x9410) != hi || b < a {
                    continue;
                }
                if b - a < best {
                    best = b - a;
                    cpu = a + (b - a) / 2;
                    gpu = u64::from(hi) << 32 | u64::from(lo);
                }
            }
            if best == u64::MAX {
                cpu = unsafe { nv_rs_os_cpu_clock(3) };
                gpu = ptimer(g);
            }
            let _ = fw::wr64(p, o, cpu);
            let _ = fw::wr64(p, o + 8, gpu);
        } else {
            let _ = fw::wr64(p, o, unsafe { nv_rs_os_cpu_clock(clock) });
            let _ = fw::wr64(p, o + 8, ptimer(g));
        }
    }
    Some(0)
}

// ---- object lifetime ----

/// An object of the GPU went away in GSP-RM: its kernel-side state and memory go.
#[inline(never)]
pub(crate) fn obj_free(g: &mut Ga10xGpu, client: u32, object: u32) {
    // Pending allocations have no mirror for the subtree walk to visit. Only
    // confirmed firmware removal reaches obj_free, so their ChIDs are now safe.
    for i in 0..g.objs.chan_end {
        let ch = &g.objs.chan[i];
        if ch.alloc_pending && ch.client == client && ch.parent == object {
            chan_release(g, i);
        }
    }
    if let Some(c) = g.objs.channel_slot(client, object) {
        let internal_tsg_slot = g.objs.chan[c].internal_tsg_slot;
        chan_release(g, c);
        if internal_tsg_slot != 0 {
            let t = (internal_tsg_slot - 1) as usize;
            if t < MAX_TSG && g.objs.tsg[t].handle != 0 && g.objs.tsg[t].client == client {
                tsg_release(g, t);
            }
        }
    }
    if let Some(i) = g
        .objs
        .active_shares()
        .iter()
        .position(|s| s.handle == object && s.client == client)
    {
        share_release(g, i);
    }
    if let Some(t) = g.objs.tsg(client, object) {
        tsg_release(g, t);
    }
    release_kernel_vas(g, client, object);
}

/// A client went away in GSP-RM (with everything below it).
#[inline(never)]
pub(crate) fn client_free(g: &mut Ga10xGpu, client: u32) {
    for i in 0..g.objs.chan_end {
        if g.objs.chan[i].handle != 0 && g.objs.chan[i].client == client {
            chan_release(g, i);
        }
    }
    for i in 0..g.objs.share_end {
        if g.objs.share[i].handle != 0 && g.objs.share[i].client == client {
            share_release(g, i);
        }
    }
    for i in 0..g.objs.tsg_end {
        if g.objs.tsg[i].handle != 0 && g.objs.tsg[i].client == client {
            tsg_release(g, i);
        }
    }
    for i in 0..g.objs.vas_end {
        if !g.objs.vas[i].is_empty() && g.objs.vas[i].client == client {
            vas_release(g, i);
        }
    }
}

/// The GPU's GSP-RM session ends: all kernel-side object state goes.
#[inline(never)]
pub(crate) fn release_all(g: &mut Ga10xGpu) {
    // UVM's retains end with the session: a later unpin must not find a channel of the GPU's next session, and
    // nothing completes a release that is deferred here.
    let gpu_id = g.gpu_id;
    // SAFETY: the RM API node's lock serializes every access to the pins.
    for pin in unsafe { (*core::ptr::addr_of_mut!(GSP_PINS)).iter_mut() } {
        if pin.0 != 0 && pin.1 == gpu_id {
            *pin = (0, 0, 0);
        }
    }
    for i in 0..g.objs.chan_end {
        g.objs.chan[i].uvm_retain_count = 0;
        if g.objs.chan[i].handle != 0 {
            chan_release(g, i);
        }
    }
    for i in 0..g.objs.tsg_end {
        if g.objs.tsg[i].handle != 0 {
            tsg_release(g, i);
        }
    }
    for i in 0..g.objs.share_end {
        if g.objs.share[i].handle != 0 {
            g.objs.share[i].handle = 0;
        }
    }
    g.objs.share_end = 0;
    for i in 0..g.objs.vas_end {
        if !g.objs.vas[i].is_empty() {
            vas_release(g, i);
        }
    }
    let unretired_n = g.objs.unretired_vas.len();
    for i in 0..unretired_n {
        let r = g.objs.unretired_vas.as_slice()[i].0;
        if r != 0 {
            g.objs.unretired_vas.as_mut_slice()[i] = (0, 0);
            free_space(g, r);
        }
    }
    g.objs.unretired_vas.clear_and_free();
    g.objs.unretired_vas_oom = false;
    drain_unretired_gr_backing_for_root(g, 0);
    g.objs.unretired_gr_backing.clear_and_free();
    let fecs = g.gr_global_pa[9];
    g.sys.free(fecs, g.gr_global_size[9]);
    g.gr_global_pa[9] = 0;
}

#[cfg(test)]
pub(crate) fn set_test_unretired_vas_oom(g: &mut Ga10xGpu, oom: bool) {
    g.objs.unretired_vas_oom = oom;
}

#[cfg(test)]
pub(crate) fn seed_test_vas(
    g: &mut Ga10xGpu,
    slot: usize,
    client: u32,
    parent: u32,
    handle: u32,
    root: u64,
    space_id: u64,
) {
    g.objs.vas[slot] = Vas {
        client,
        parent,
        handle,
        gsp_handle: handle,
        retained: false,
        root,
        space_id,
    };
    g.objs.note_vas_used(slot);
}

#[cfg(test)]
pub(crate) fn seed_test_vas_auto(
    g: &mut Ga10xGpu,
    client: u32,
    parent: u32,
    handle: u32,
    root: u64,
    space_id: u64,
) {
    let slot = g.objs.free_vas_slot().expect("free vas slot");
    seed_test_vas(g, slot, client, parent, handle, root, space_id);
}

#[cfg(test)]
pub(crate) fn test_set_tlb_inval_ok(ok: Option<bool>) {
    TEST_TLB_INVAL_OK.with(|c| c.set(ok));
}

#[cfg(test)]
pub(crate) fn seed_test_retained_vas(
    g: &mut Ga10xGpu,
    slot: usize,
    client: u32,
    parent: u32,
    handle: u32,
    root: u64,
) {
    g.objs.vas[slot] = Vas {
        client,
        parent,
        handle,
        gsp_handle: handle,
        retained: true,
        root,
        space_id: 0,
    };
    g.objs.note_vas_used(slot);
}

#[cfg(test)]
pub(crate) fn seed_test_channel(
    g: &mut Ga10xGpu,
    client: u32,
    handle: u32,
    err_mem: u32,
    err_ctxdma: u32,
) {
    g.objs.chan[0].client = client;
    g.objs.chan[0].handle = handle;
    g.objs.chan[0].err_mem = err_mem;
    g.objs.chan[0].err_ctxdma = err_ctxdma;
    g.objs.chan[0].err_size = 64;
    g.objs.chan[0].alloc_seq = 1;
    g.objs.note_chan_used(0);
}

/// [`seed_test_channel`] in a GR channel group (TSG slot 3) with its instance block at `inst`.
#[cfg(test)]
pub(crate) fn seed_test_group_channel(g: &mut Ga10xGpu, client: u32, handle: u32, inst: u64) {
    seed_test_channel(g, client, handle, 0, 0);
    g.objs.chan[0].tsg = 9;
    g.objs.chan[0].inst = inst;
    g.objs.tsg[3].client = client;
    g.objs.tsg[3].handle = 9;
    g.objs.tsg[3].engine = 1;
    g.objs.note_tsg_used(3);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn with_zero_fb_replies(replies: &[(u32, &[u8])], test: impl FnOnce(&mut Ga10xGpu)) {
        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_close(pci: *mut c_void) -> i32;
        }
        crate::ga10x_gsp::with_test_rm_replies(replies, |gsp| {
            // GB20B
            gsp.boot_id = nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(0x1bb0_00a1, 0x1bba_1000);
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                // SAFETY: the fixture owns this mock PCI handle until close below.
                let pci = unsafe { fixture_pci_create() };
                assert!(!pci.is_null());
                g.sys.open(pci, 0x1000).unwrap();
                g.mem.init_zero_fb(pci, fw::StaticInfo::default(), true, false, &mut g.sys).unwrap();
                test(g);
                g.mem.fini();
                g.mem.free_sys_pool_after_gsp_stop(&mut g.sys);
                assert!(g.sys.close());
                // SAFETY: the DMA pool has been dropped and the handle is still owned here.
                assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
            });
        });
    }

    fn allocate_test_channel(g: &mut Ga10xGpu) -> Result<u32, i32> {
        let mut user = [0; 0x170];
        fw::wr32(&mut user, channel_layout(g).h_userd_memory, 4).unwrap();
        channel_alloc(g, 1, 3, 2, 0xc56f, &mut user, 0x10_0000, false,
                      0x20_0000, 0, 0, 64, false, 5, 0, 0, 0)
    }

    /// The scrubber knows GB20B's copy class, but GB20B has no FB: the CPU zeroes its context buffers.
    #[test]
    fn zero_fb_context_buffers_are_zeroed_without_the_scrubber() {
        with_zero_fb_replies(&[], |g| {
            g.mem.zero_fb = false;
            assert_eq!(g.scrub_ce_classes(), Some((0xca6f, 0xcab5)));
            g.mem.zero_fb = true;
            assert_eq!(g.scrub_ce_classes(), None);
            let used = g.mem.alloc(0x2000, 0x1000).unwrap();
            g.mem.fill(used, 0xdead_beef, 0x2000).unwrap();
            g.mem.free(used, 0x2000);
            let pa = alloc_ctx_zeroed(g, 0x1800).unwrap();
            assert_eq!(pa, used);
            assert!((0..0x2000).step_by(4).all(|off| g.mem.rd32(pa + off) == 0));
            g.mem.free(pa, 0x1800);
        });
    }

    #[test]
    fn zero_fb_channel_timeout_keeps_dependencies_until_confirmed_absence() {
        use nv_rs_core::gpu::gsp_rpc::{FREE_PAYLOAD_BYTES, RM_ALLOC_HEADER_BYTES};
        let mut timeout = [0; RM_ALLOC_HEADER_BYTES];
        fw::wr32(&mut timeout, 16, nv_rs_core::rmapi::status::TIMEOUT.0).unwrap();
        let mut busy = [0; FREE_PAYLOAD_BYTES];
        fw::wr32(&mut busy, 12, ST_INVALID_STATE).unwrap();
        let mut absent = busy;
        fw::wr32(&mut absent, 12, ST_OBJECT_NOT_FOUND).unwrap();
        with_zero_fb_replies(&[
            (fw::function::GSP_RM_ALLOC, &timeout),
            (fw::function::FREE, &busy),
            (fw::function::FREE, &busy),
            (fw::function::FREE, &absent),
            (fw::function::GSP_RM_ALLOC, &[0; RM_ALLOC_HEADER_BYTES]),
        ], |g| {
            g.objs.test_seed_tsg(0, 1, 3, 1);
            let first = g.objs.free_chid(CHID_MIN).unwrap();
            assert_eq!(allocate_test_channel(g), Ok(nv_rs_core::rmapi::status::TIMEOUT.0));
            assert_eq!(channel_chid(g, 1, 2), None);
            for mem in [4, 5] {
                assert_eq!(channel_using_memory(g, 1, mem), Some((2, 3)));
            }
            assert_ne!(g.objs.free_chid(CHID_MIN), Some(first));
            assert_eq!(allocate_test_channel(g), Err(EBUSY));
            assert_eq!(allocate_test_channel(g), Ok(0));
            assert_eq!(channel_chid(g, 1, 2), Some(first as u32));
            assert_eq!(g.objs.test_count_chan(1, 2), 1);
            obj_free(g, 1, 2);
            assert_eq!(channel_using_memory(g, 1, 4), None);
        });
    }

    #[test]
    fn zero_fb_missing_alloc_reply_reconciles_on_memory_release() {
        let mut absent = [0; nv_rs_core::gpu::gsp_rpc::FREE_PAYLOAD_BYTES];
        fw::wr32(&mut absent, 12, ST_OBJECT_NOT_FOUND).unwrap();
        with_zero_fb_replies(&[
            (fw::function::GSP_RM_ALLOC, &[]),
            (fw::function::FREE, &[]),
            (fw::function::FREE, &absent),
        ], |g| {
            g.objs.test_seed_tsg(0, 1, 3, 1);
            assert!(allocate_test_channel(g).is_err());
            let (chan, _) = channel_using_memory(g, 1, 5).unwrap();
            assert_eq!(release_pending_channel(g, 1, chan), Some(Ok(0)));
            assert_eq!(release_pending_channel(g, 1, chan), None);
            assert_eq!(channel_using_memory(g, 1, 4), None);
            assert_eq!(channel_using_memory(g, 1, 5), None);
            assert_eq!(g.objs.chan_mem_count, 0);
        });
    }

    #[test]
    fn confirmed_parent_free_releases_unmirrored_channel() {
        with_zero_fb_replies(&[
            (fw::function::GSP_RM_ALLOC, &[]),
            (fw::function::FREE, &[]),
        ], |g| {
            g.objs.test_seed_tsg(0, 1, 3, 1);
            let first = g.objs.free_chid(CHID_MIN);
            assert!(allocate_test_channel(g).is_err());
            retire_channels_host(g, 1, Some(3));
            obj_free(g, 2, 3);
            assert_ne!(g.objs.free_chid(CHID_MIN), first);
            assert!(has_retained_channel_memory(g, 1));
            obj_free(g, 1, 3);
            assert_eq!(g.objs.free_chid(CHID_MIN), first);
            assert!(!has_retained_channel_memory(g, 1));
            assert_eq!(g.objs.chan_mem_count, 0);
        });
    }

    #[test]
    fn ctxshare_reserves_only_the_selected_veid_after_firmware_success() {
        use nv_rs_core::rmapi::channel::{SHARE_ASYNC, SHARE_ASYNC_PREFER_LOWER, SHARE_SPECIFIED};

        let ok = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES];
        let mut rejected = ok;
        fw::wr32(&mut rejected, 16, ST_INVALID_STATE).unwrap();
        let alloc = fw::function::GSP_RM_ALLOC;
        with_zero_fb_replies(&[(alloc, &rejected), (alloc, &ok), (alloc, &ok), (alloc, &ok)], |g| {
            g.objs.test_seed_tsg(0, 1, 3, 1);
            g.gr_max_subctx = 4;
            let mut share = |handle, flags, id| {
                let mut p = [0; 12];
                fw::wr32(&mut p, 4, flags).unwrap();
                fw::wr32(&mut p, 8, id).unwrap();
                let result = ctxshare_alloc(g, 1, 3, handle, &mut p).unwrap();
                (result, fw::rd32(&p, 8).unwrap())
            };
            assert_eq!(share(4, SHARE_SPECIFIED, 2).0, ST_INVALID_STATE);
            assert_eq!(share(4, SHARE_SPECIFIED, 2), (0, 2));
            assert_eq!(share(5, SHARE_SPECIFIED, 2).0, ST_NO_MEMORY);
            assert_eq!(share(5, SHARE_SPECIFIED, 4).0, ST_NO_MEMORY);
            assert_eq!(share(5, 4, 0).0, ST_INVALID_ARGUMENT);
            assert_eq!(share(5, SHARE_ASYNC, 0), (0, 3));
            assert_eq!(share(6, SHARE_ASYNC_PREFER_LOWER, 0), (0, 1));
            assert_eq!(g.objs.tsg[0].subctx, 0b1110);
        });
    }

    #[test]
    fn zero_fb_channel_rejection_requires_eviction() {
        let mut reply = [0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES];
        fw::wr32(&mut reply, 16, ST_INVALID_STATE).unwrap();
        with_zero_fb_replies(&[(fw::function::GSP_RM_ALLOC, &reply)], |g| {
            g.objs.test_seed_tsg(0, 1, 3, 1);
            let used = g.mem.int_used;
            assert_eq!(allocate_test_channel(g), Ok(ST_INVALID_STATE));
            assert_eq!(g.objs.test_count_chan(1, 2), 0);
            // No working XAL transport, so the published page must remain reserved.
            assert_eq!(g.mem.int_used, used + 0x1000);
        });
    }

    #[test]
    fn zero_fb_display_registration_only_exposes_confirmed_success() {
        with_zero_fb_replies(&[], |g| {
            for (reply, retained) in [
                (Err((EINVAL, false)), false),
                (Ok(ST_INVALID_STATE), false),
                (Err((EINVAL, true)), true),
                (Ok(nv_rs_core::rmapi::status::TIMEOUT.0), true),
                (Ok(0), true),
            ] {
                let before = g.mem.int_used;
                let pa = g.mem.alloc(0x1_0000, 0x1_0000).unwrap();
                g.settle_display_instmem(pa, reply);
                assert_eq!(g.mem.int_used > before, retained);
                assert_eq!(g.disp_instmem_pa, if reply == Ok(0) { pa } else { 0 });
            }
        });
    }

    fn seed_gr_channel(g: &mut Ga10xGpu) {
        g.golden_done = true;
        for id in [0, 9, 0x10] { g.gr_size[id] = 0x1000; }
        g.objs.test_seed_tsg(0, 1, 3, 1);
        g.objs.test_seed_chan(0, 1, 3, 2, 8);
        g.objs.chan[0].tsg = 3;
    }

    #[test]
    fn zero_fb_failed_mapping_publication_blocks_context_replacement() {
        let mut rejected = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        fw::wr32(&mut rejected, 12, ST_INVALID_STATE).unwrap();
        with_zero_fb_replies(&[(fw::function::GSP_RM_CONTROL, &rejected)], |g| {
            seed_gr_channel(g);
            let root = g.mem.vas_server_pdes(&mut [0; 0xb8]).unwrap();
            g.objs.vas[0] = Vas {
                client: 1, parent: 9, handle: 8, gsp_handle: 8,
                retained: false, root, space_id: 1,
            };
            g.objs.note_vas_used(0);
            g.objs.chan[0].vas = 8;
            // Flush was rejected after page-table writes.
            g.mem.flush_mode = fw::SysmembarFlush::GspControl;
            assert!(gr_object_alloc(g, 1, 7, 2, 6, 0xc597, &mut []).is_err());
            let tsg = g.objs.tsg[0];
            assert_eq!(tsg.ctx_map_root, root);
            assert!(!tsg.ctx_promoted);
            assert!(!g.gr_global_init);
            for i in 0..3 {
                assert_ne!(tsg.ctx[i], 0);
                assert_ne!(tsg.ctx_map_va[i], 0);
                assert_eq!(tsg.ctx_map_len[i], tsg.ctx_size[i]);
            }
            let used = g.mem.int_used;
            assert_eq!(gr_object_alloc(g, 1, 7, 2, 6, 0xc597, &mut []), Err(EBUSY));
            assert_eq!(g.mem.int_used, used);
            assert_eq!(g.objs.tsg[0].ctx, tsg.ctx);
        });
    }

    fn seed_falcon(g: &mut Ga10xGpu) {
        g.objs.chan[0].engine = 0x1b;
        g.objs.flcn_loaded = true;
        g.objs.flcn_count = 1;
        g.objs.flcn_desc[0] = media_eng_desc(0x1b).unwrap();
        g.objs.flcn_ctx_size[0] = 0x1000;
    }

    #[test]
    fn zero_fb_promotion_rejection_requires_eviction() {
        let mut rejected = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        fw::wr32(&mut rejected, 12, ST_INVALID_STATE).unwrap();
        with_zero_fb_replies(&[(fw::function::GSP_RM_CONTROL, &rejected[..]); 2], |g| {
            seed_gr_channel(g);
            let before = g.mem.int_used;
            assert_eq!(gr_object_alloc(g, 1, 7, 2, 6, 0xc597, &mut []), Ok(ST_INVALID_STATE));
            assert!(g.mem.int_used > before);
            assert_eq!(g.objs.tsg[0].ctx, [0; 3]);
            seed_falcon(g);
            let before = g.mem.int_used;
            assert_eq!(media_object_alloc(g, 1, 7, 2, 6, 0xc5b7, &mut []), Ok(ST_INVALID_STATE));
            assert_eq!(g.mem.int_used, before + 0x1000);
            assert_eq!(g.objs.chan[0].flcn_ctx_pa, 0);
        });
    }

    #[test]
    fn zero_fb_promotion_timeout_retains_gr_and_falcon_backing() {
        let mut timeout = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        let status = nv_rs_core::rmapi::status::TIMEOUT.0;
        fw::wr32(&mut timeout, 12, status).unwrap();
        with_zero_fb_replies(&[(fw::function::GSP_RM_CONTROL, &timeout[..]); 2], |g| {
            seed_gr_channel(g);
            assert_eq!(gr_object_alloc(g, 1, 7, 2, 6, 0xc597, &mut []), Ok(status));
            assert_ne!(g.objs.tsg[0].ctx[0], 0);
            assert!(!g.objs.tsg[0].ctx_promoted);
            assert_eq!(gr_object_alloc(g, 1, 7, 2, 6, 0xc597, &mut []), Err(EBUSY));
            seed_falcon(g);
            assert_eq!(media_object_alloc(g, 1, 7, 2, 6, 0xc5b7, &mut []), Ok(status));
            assert_ne!(g.objs.chan[0].flcn_ctx_pa, 0);
            assert!(!g.objs.chan[0].flcn_ctx_promoted);
        });
    }

    #[test]
    fn failed_zero_fb_eviction_retains_golden_pages() {
        with_zero_fb_replies(&[], |g| {
            for held in [false, true] {
                let before = g.mem.int_used;
                let pages = [(); 4].map(|_| (g.mem.alloc(0x1000, 0x1000).unwrap(), 0x1000));
                let used = g.mem.int_used;
                let temps = GoldenTemps {
                    held,
                    chid: 0,
                    pages,
                    mthd: 0,
                    mthd_size: 0,
                };
                golden_release(g, GOLD, temps);
                assert_eq!(g.mem.int_used, if held { used } else { before });
                if held {
                    let next = g.mem.alloc(0x1000, 0x1000).unwrap();
                    assert!(pages.iter().all(|&(pa, _)| pa != next));
                }
            }
        });
    }

    #[test]
    fn failed_zero_fb_eviction_retains_falcon_and_instance_pages() {
        with_zero_fb_replies(&[], |g| {
            seed_test_channel(g, 1, 2, 0, 0);
            let inst = g.mem.alloc(0x1000, 0x1000).unwrap();
            let falcon = g.mem.alloc(0x2000, 0x1000).unwrap();
            g.objs.chan[0].inst = inst;
            g.objs.chan[0].flcn_ctx_pa = falcon;
            g.objs.chan[0].flcn_ctx_size = 0x2000;
            let used = g.mem.int_used;
            // No XAL transport in this fixture. Neither range may re-enter the pool.
            chan_release(g, 0);
            assert_eq!(g.mem.int_used, used);
            let next = g.mem.alloc(0x1000, 0x1000).unwrap();
            assert_ne!(next, inst);
            assert!(!(falcon..falcon + 0x2000).contains(&next));
        });
    }

    #[test]
    fn retained_gr_buffers_preserve_aperture_for_uvm() {
        use nv_rs_core::uvm::{mmu_v2, mmu_v3};
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                seed_test_channel(g, 1, 2, 0, 0);
                g.objs.chan[0].tsg = 3;
                g.objs.tsg[0].client = 1;
                g.objs.tsg[0].handle = 3;
                g.objs.tsg[0].ctx_promoted = true;
                g.objs.tsg[0].ctx = [0x1000, 0x2000, 0x3000];
                g.objs.tsg[0].ctx_size = [0x1000; 3];
                g.objs.note_tsg_used(0);
                for id in [3usize, 4, 5, 6, 9, 10, 11] {
                    g.gr_global_pa[id] = (id as u64 + 1) << 12;
                    g.gr_global_size[id] = 0x1000;
                }
                for zero_fb in [false, true] {
                    g.mem.zero_fb = zero_fb;
                    let (mut ids, mut pa, mut sizes) = ([0; 12], [0; 12], [0; 12]);
                    let (_, _, n) = channel_info(g, 1, 2, &mut ids, &mut pa, &mut sizes).unwrap();
                    assert_eq!(&ids[..n], &[0, 1, 2, 3, 4, 5, 6, 9, 10, 11]);
                    for i in 0..n {
                        let id = ids[i];
                        let phys = pa[i] & !(1u64 << 63);
                        let pte = mmu_v2::channel_resource_pte(id, phys, pa[i] >> 63 == 0);
                        let v3 = crate::gsp_route::ga10x_kind(pte, true);
                        assert_eq!(v3 & mmu_v3::PDE_ADDRESS, (u64::from(id) + 1) << 12);
                        let aperture = if zero_fb || id == 9 { 2 } else { 0 };
                        assert_eq!((v3 >> 1) & 3, aperture, "zero_fb={zero_fb}, id={id}");
                        assert_ne!(pte & mmu_v2::PTE_PRIVILEGE_TRUE, 0);
                        assert_eq!(pte & mmu_v2::PTE_READ_ONLY_TRUE != 0, matches!(id, 10 | 11));
                    }
                }
            });
        });
    }

    #[test]
    fn retained_default_va_gsp_handle_blocks_unconfirmed_reuse_and_reconciles_when_absent() {
        let gpu_id = 0x0007_0001u32;
        let client = 0xc1e0_0001u32;
        let device = 0xde00_0001u32;
        let gsp_handle = DEV_DEFAULT_VAS_BASE | 1;

        // 1. Retained default-VA child whose rollback FREE cannot be confirmed:
        //    all object creation/dup paths targeting `gsp_handle` must fail with EBUSY before
        //    issuing the allocation/dup RPC, keeping the retained entry intact.
        let (cmds_before_reject, still_retained) = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                g.objs.vas[0] = Vas {
                    client,
                    parent: device,
                    handle: device,
                    gsp_handle,
                    retained: true,
                    root: 0,
                    space_id: 0,
                };
                g.objs.note_vas_used(0);
                assert!(g.objs.has_vas_entry(client, device));
                assert!(g.objs.has_vas_entry(client, gsp_handle));
                assert_eq!(vas_root(g, client, device), None);
                assert_eq!(vas_root(g, client, gsp_handle), None);

                let mut params = [0u8; 0x38];
                assert_eq!(
                    g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params),
                    Err(EBUSY)
                );
                let hdr = nv_rs_core::gpu::gsp_rpc::AllocMemoryHeader {
                    client,
                    device,
                    memory: gsp_handle,
                    class: 0x003e,
                    flags: 0,
                    pte_adjust: 0,
                    format: 0,
                    length: 0x1000,
                    page_count: 1,
                };
                assert_eq!(g.rm_alloc_memory_contiguous(&hdr, 0x10_0000), Err(EBUSY));
                assert_eq!(
                    g.rm_dup_object(client, device, gsp_handle, client, 0x1234, 0),
                    Err(EBUSY)
                );

                (0u32, g.objs.vas[0].retained && g.objs.vas[0].gsp_handle == gsp_handle)
            })
        });
        assert_eq!(cmds_before_reject, 0);
        assert!(still_retained);

        // 2. When GSP-RM confirms the retained child is absent (`ST_OBJECT_NOT_FOUND` = 0x57)
        //    on the reconciliation `FREE`, `reconcile_retained_handle` retires the reservation
        //    and lets the replacement `rm_alloc` succeed with 0x00.
        let mut free_reply = [0u8; 16];
        fw::wr32(&mut free_reply, 12, ST_OBJECT_NOT_FOUND).unwrap();
        let mut alloc_reply = [0u8; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES];
        fw::wr32(&mut alloc_reply, 16, 0).unwrap();

        let (res, entry_cleared) = crate::ga10x_gsp::with_test_rm_replies(
            &[
                (fw::function::FREE, &free_reply),
                (fw::function::GSP_RM_ALLOC, &alloc_reply),
            ],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.objs.vas[0] = Vas {
                        client,
                        parent: device,
                        handle: device,
                        gsp_handle,
                        retained: true,
                        root: 0,
                        space_id: 0,
                    };
                    g.objs.note_vas_used(0);
                    let mut params = [0u8; 0x38];
                    let r = g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params);
                    (r, g.objs.vas[0].is_empty())
                })
            },
        );
        assert_eq!(res, Ok(0));
        assert!(entry_cleared);
    }

    #[test]
    fn channel_alloc_rejects_retained_duplicate_handle_before_rm_alloc() {
        let gpu_id = 0x0007_0002u32;
        let client = 0xc1e0_0002u32;
        let parent = 0xa06c_0001u32;
        let handle = 0xc56f_0001u32;

        let (st, count) = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                // Simulate a channel record retained after `gsp_route::record()` failed rollback.
                g.objs.chan[0].client = client;
                g.objs.chan[0].handle = handle;
                g.objs.chan[0].parent = parent;
                g.objs.chan[0].chid = 8;
                g.objs.note_chan_used(0);

                let mut user = [0u8; 0x170];
                let st = channel_alloc(
                    g, client, parent, handle, 0xc56f, &mut user, 0x10_0000, true, 0, 0, 0, 0,
                    false, 0, 0, 0, 0,
                );
                let count = g
                    .objs
                    .chan
                    .iter()
                    .filter(|c| c.handle == handle && c.client == client)
                    .count();
                (st, count)
            })
        });
        assert_eq!(st, Ok(ST_INSERT_DUPLICATE_NAME));
        assert_eq!(count, 1);
    }

    #[test]
    fn retained_default_va_gsp_handle_blocks_short_free_reply() {
        let gpu_id = 0x0007_0005u32;
        let client = 0xc1e0_0005u32;
        let device = 0xde00_0005u32;
        let gsp_handle = DEV_DEFAULT_VAS_BASE | 1;

        // A truncated FREE reply (`rpc_result = 0`, payload length 12 < 16 bytes, omitting the
        // RM status word at +12) must not be treated as `Ok(0)` from the zeroed request scratch:
        // `rm_free` returns `Err(EIO)`, `rm_alloc` rejects with `EBUSY`, and the retained entry
        // stays intact.
        let short_free_reply = [0u8; 12];
        let (free_res, alloc_res, still_retained) = crate::ga10x_gsp::with_test_rm_replies(
            &[
                (fw::function::FREE, &short_free_reply),
                (fw::function::FREE, &short_free_reply),
            ],
            |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.objs.vas[0] = Vas {
                        client,
                        parent: device,
                        handle: device,
                        gsp_handle,
                        retained: true,
                        root: 0,
                        space_id: 0,
                    };
                    g.objs.note_vas_used(0);
                    let free_res = g.rm_free(client, device, gsp_handle);
                    let mut params = [0u8; 0x38];
                    let alloc_res = g.rm_alloc(client, device, gsp_handle, 0x90f1, &mut params);
                    let still_retained =
                        g.objs.vas[0].retained && g.objs.vas[0].gsp_handle == gsp_handle;
                    (free_res, alloc_res, still_retained)
                })
            },
        );
        assert_eq!(free_res, Err(crate::ga10x_gsp::EIO));
        assert_eq!(alloc_res, Err(EBUSY));
        assert!(still_retained);
    }

    #[test]
    fn freed_channel_xids_keep_their_process_when_chid_and_client_handle_are_reused() {
        use nv_rs_core::gpu::gsp_xid::{LogPush, OsErrorLog, RcTriggered};
        let gpu_id = 0x0007_0006u32;
        // client A's handle is given to client B after A goes (an explicit `hClient`); B's channel gets A's ChID
        let client = 0xc1e0_000au32;
        let (chan_a, chan_b) = (0xc56f_000au32, 0xc56f_000bu32);
        let (proc_a, proc_b) = (test_process(3730, b"cuda-soak-fault"), test_process(4242, b"proc-b"));
        let mut rc = [0u8; 0x30];
        fw::wr32(&mut rc, 0x04, 8).unwrap();
        fw::wr32(&mut rc, 0x10, 31).unwrap();
        let rc = RcTriggered::parse(&rc).unwrap();
        let mut log = [0u8; 0x20];
        fw::wr32(&mut log, 0x00, 31).unwrap();
        fw::wr32(&mut log, 0x0c, 8).unwrap();
        log[0x10..0x15].copy_from_slice(b"B's\0\0");
        let log = OsErrorLog::parse(&log).unwrap();

        let owners = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            let gsp: *mut crate::ga10x_gsp::Ga10xGsp = gsp;
            crate::ga10x::with_test_control_gpu(gpu_id, unsafe { &mut *gsp }, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                // the queue is reached again for each use: `g` reaches it too
                let xid = || unsafe { &mut (*gsp).xid };
                g.objs.test_seed_chan(0, client, client, chan_a, 8);
                g.objs.chan[0].process = proc_a;
                assert!(xid().push_rc_triggered(&rc));
                // channel A goes with its Xid still queued; ChID 8 and the client handle go to B, whose error log
                // follows
                obj_free(g, client, chan_a);
                assert_eq!(g.objs.chan[0].process, ChannelProcess::NONE);
                g.objs.test_seed_chan(1, client, client, chan_b, 8);
                g.objs.chan[1].process = proc_b;
                g.xid_channel_allocated(8);
                assert_eq!(xid().push_os_error_log(&log), LogPush::Queued);
                let mut owners = std::vec::Vec::new();
                while let Some(r) = xid().front() {
                    owners.push(r.owner_process(|chid| g.objs.chid_process(chid)));
                    xid().pop();
                }
                owners
            })
        });
        assert_eq!(owners, [Some(proc_a), Some(proc_b)]);
    }

    /// A channel process as `channel_alloc` captures it (the kernel crate cannot reach `gsp_xid`'s test `process`).
    fn test_process(pid: u32, name: &[u8]) -> ChannelProcess {
        let mut p = ChannelProcess::NONE;
        p.pid = pid;
        p.name[..name.len()].copy_from_slice(name);
        p
    }

    unsafe extern "C" {
        /// The last line `nv_rs_ga10x_xid` printed since the previous call (tests/kernel-unit/ffi.c), 0 bytes for none.
        fn nv_rs_test_last_xid_line(out: *mut u8, len: u32) -> u32;
    }

    fn last_xid_line() -> std::vec::Vec<u8> {
        let mut line = [0u8; nv_rs_core::gpu::gsp_xid::LINE_BYTES];
        let n = unsafe { nv_rs_test_last_xid_line(line.as_mut_ptr(), line.len() as u32) };
        line[..n as usize].to_vec()
    }

    #[test]
    fn xid_lines_name_the_process_as_captured_when_its_channel_was_allocated() {
        use nv_rs_core::gpu::gsp_xid::RcTriggered;
        let gpu_id = 0x0007_0006u32;
        let client = 0xc1e0_000au32;
        let (chan_a, chan_b) = (0xc56f_000au32, 0xc56f_000bu32);
        let rc = |chid: u32| {
            let mut p = [0u8; 0x30];
            fw::wr32(&mut p, 0x04, chid).unwrap();
            fw::wr32(&mut p, 0x10, 31).unwrap();
            RcTriggered::parse(&p).unwrap()
        };

        let lines = crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            let gsp: *mut crate::ga10x_gsp::Ga10xGsp = gsp;
            crate::ga10x::with_test_control_gpu(gpu_id, unsafe { &mut *gsp }, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                let xid = || unsafe { &mut (*gsp).xid };
                let mut lines = std::vec::Vec::new();
                // a live channel's line names the process its allocation captured
                g.objs.test_seed_chan(0, client, client, chan_a, 8);
                g.objs.chan[0].process = test_process(3730, b"cuda-soak-fault");
                assert!(xid().push_rc_triggered(&rc(8)));
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                // A is freed with an Xid queued: the line still names A as captured, whatever process holds pid 3730
                // when it is printed; nothing is looked up by pid
                assert!(xid().push_rc_triggered(&rc(8)));
                obj_free(g, client, chan_a);
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                // a channel whose allocation captured no name prints the no-owner form
                g.objs.test_seed_chan(1, client, client, chan_b, 9);
                g.objs.chan[1].process.pid = 4242;
                assert!(xid().push_rc_triggered(&rc(9)));
                g.log_gsp_xids(gpu_id);
                lines.push(last_xid_line());
                lines
            })
        });
        let line = |owner: &str, chid: u32| {
            std::format!("NVRM: Xid (PCI:0007:00:06): 31, {owner}channel 0x{chid:08x}, engine 0x00000000").into_bytes()
        };
        assert_eq!(
            lines,
            [
                line("pid=3730, name=cuda-soak-fault, ", 8),
                line("pid=3730, name=cuda-soak-fault, ", 8),
                line("", 9),
            ]
        );
    }

    fn zeroed_objects() -> std::boxed::Box<Objects> {
        let layout = core::alloc::Layout::new::<Objects>();
        // SAFETY: `Objects` documents "Valid all-zero" and contains only zero-valid primitives/arrays.
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Objects;
            assert!(!ptr.is_null());
            std::boxed::Box::from_raw(ptr)
        }
    }

    #[test]
    fn chan_mem_o1_index_and_hi_water_bounds_o6a() {
        let mut o = zeroed_objects();
        assert_eq!(o.chan_mem_count, 0);
        assert!(!o.chan_mem_may_exist(0xc1, 0x1001));
        assert!(o.find_channel_using_memory(0xc1, 0x1001).is_none());

        // Attach USERD and error notifier handles for a channel.
        o.chan[3].client = 0xc1;
        o.chan[3].handle = 0x5000;
        o.chan[3].parent = 0x6000;
        o.chan[3].userd_mem = 0x1001;
        o.chan[3].err_mem = 0x1002;
        o.note_chan_used(3);
        o.chan_mem_add(0xc1, 0x1001);
        o.chan_mem_add(0xc1, 0x1002);

        assert_eq!(o.chan_mem_count, 2);
        assert!(o.chan_mem_may_exist(0xc1, 0x1001));
        assert!(o.chan_mem_may_exist(0xc1, 0x1002));
        assert_eq!(
            o.find_channel_using_memory(0xc1, 0x1001),
            Some((0x5000, 0x6000))
        );
        assert_eq!(
            o.find_channel_using_memory(0xc1, 0x1002),
            Some((0x5000, 0x6000))
        );
        // Unattached allocations miss in O(1).
        assert!(o.find_channel_using_memory(0xc1, 0x9999).is_none());
        assert!(o.find_channel_using_memory(0xc2, 0x1001).is_none());

        // Detach and shrink back to empty.
        o.chan[3].handle = 0;
        o.chan_mem_remove(0xc1, 0x1001);
        o.chan_mem_remove(0xc1, 0x1002);
        o.shrink_chan_end();
        assert_eq!(o.chan_mem_count, 0);
        assert_eq!(o.chan_end, 0);
        assert!(!o.chan_mem_may_exist(0xc1, 0x1001));

        // Hi-water bounds for tsg, share, and vas grow and shrink accurately (including retained Vas).
        o.tsg[7].client = 0xc1;
        o.tsg[7].handle = 0x2007;
        o.note_tsg_used(7);
        assert_eq!(o.active_tsgs().len(), 8);
        assert_eq!(o.tsg(0xc1, 0x2007), Some(7));
        o.tsg[7].handle = 0;
        o.shrink_tsg_end();
        assert_eq!(o.active_tsgs().len(), 0);
        assert_eq!(o.tsg(0xc1, 0x2007), None);

        o.share[12].client = 0xc1;
        o.share[12].handle = 0x3012;
        o.note_share_used(12);
        assert_eq!(o.active_shares().len(), 13);
        assert_eq!(
            o.active_shares()
                .iter()
                .position(|s| s.client == 0xc1 && s.handle == 0x3012),
            Some(12)
        );
        o.share[12].handle = 0;
        o.shrink_share_end();
        assert_eq!(o.active_shares().len(), 0);

        o.vas[5].client = 0xc1;
        o.vas[5].handle = 0x4005;
        o.vas[5].retained = true;
        o.note_vas_used(5);
        assert_eq!(o.active_vas().len(), 6);
        assert!(o.has_vas_entry(0xc1, 0x4005));
        o.vas[5].handle = 0;
        // Retained slot must NOT be shrunk past until `retained` is cleared.
        o.shrink_vas_end();
        assert_eq!(o.active_vas().len(), 6);
        o.vas[5].retained = false;
        o.shrink_vas_end();
        assert_eq!(o.active_vas().len(), 0);
    }

    #[test]
    fn rc_channel_by_chid_or_by_instance_block() {
        use crate::ga10x_gsp::RcNotify;
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                for (slot, chid, inst, retired) in [
                    (0usize, 5u32, 0x7_0000_1000u64, false),
                    (1, 6, 0x7_0000_2000, false),
                    (2, 7, 0x7_0000_3000, true),
                ] {
                    let c = &mut g.objs.chan[slot];
                    c.client = 0xc1d0_0001;
                    c.handle = 0xc36f_0001 + slot as u32;
                    c.chid = chid;
                    c.inst = inst;
                    c.host_retired = retired;
                    g.objs.note_chan_used(slot);
                }
                let by_chid = |chid| RcNotify { chid, ..RcNotify::default() };
                let by_inst = |instblk, instblk_aperture| RcNotify {
                    info_type: 1,
                    chid: 5,
                    instblk,
                    instblk_aperture,
                    ..RcNotify::default()
                };
                assert_eq!(g.objs.rc_channel(&by_chid(6)), Some(1));
                assert_eq!(g.objs.rc_channel(&by_chid(9)), None);
                // a host-retired channel is gone for RC
                assert_eq!(g.objs.rc_channel(&by_chid(7)), None);
                // by instance block, whatever chid says
                assert_eq!(g.objs.rc_channel(&by_inst(0x7_0000_2000, 0)), Some(1));
                assert_eq!(g.objs.rc_channel(&by_inst(0x7_0000_3000, 0)), None);
                // a system-memory instance block is none of nvidia_rs's channels
                assert_eq!(g.objs.rc_channel(&by_inst(0x7_0000_2000, 2)), None);
                assert_eq!(g.objs.rc_channel(&by_inst(0, 0)), None);
            });
        });
    }

    /// A TSG-scope RC retried after a busy write resumes at the member that failed: the members already written are
    /// neither written nor notified again, and a channel allocated after the record was queued is not reached.
    /// Members A/B/C (`alloc_seq` 1/2/3) of one TSG with error context DMAs 0x2001/0x2002/0x2003; C joined after the
    /// RC (limit 2). B's first write is busy, and A's listeners fail with `a_listener`. Two passes of the record: each
    /// one's status and progress, then the members written and the context DMAs notified.
    #[allow(clippy::type_complexity)]
    fn retry_tsg_record(
        a_listener: u32,
    ) -> (
        u32,
        TsgMembers,
        u32,
        TsgMembers,
        std::vec::Vec<u32>,
        std::vec::Vec<u32>,
    ) {
        let mut out = None;
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let client = 0xc1d0_0001;
                let tsg = 0xa06c_0001;
                g.objs.tsg[0].client = client;
                g.objs.tsg[0].handle = tsg;
                g.objs.tsg[0].engine = 1;
                g.objs.note_tsg_used(0);
                for (slot, handle, err_ctxdma, alloc_seq) in [
                    (0usize, 0xc36f_0001u32, 0x2001u32, 1u64),
                    (1, 0xc36f_0002, 0x2002, 2),
                    (2, 0xc36f_0003, 0x2003, 3),
                ] {
                    let ch = &mut g.objs.chan[slot];
                    ch.client = client;
                    ch.handle = handle;
                    ch.parent = tsg;
                    ch.tsg = tsg;
                    ch.err_mem = 0x3000 + slot as u32;
                    ch.err_ctxdma = err_ctxdma;
                    ch.err_size = 64;
                    ch.alloc_seq = alloc_seq;
                    g.objs.note_chan_used(slot);
                }
                let mut members = TsgMembers {
                    done: 0,
                    limit: 2,
                    notify_err: 0,
                };
                let mut written = std::vec::Vec::new();
                let mut notified = std::vec::Vec::new();
                let mut busy_b = true;
                let mut pass = |g: &mut Ga10xGpu, members: &mut TsgMembers| {
                    write_error_notifiers(
                        g,
                        0,
                        true,
                        fw::ROBUST_CHANNEL_GR_EXCEPTION,
                        1,
                        members,
                        0,
                        |_| 1,
                        |_, ch, _| {
                            if ch.handle == 0xc36f_0002 && busy_b {
                                busy_b = false;
                                return ST_BUSY_RETRY;
                            }
                            written.push(ch.handle);
                            0
                        },
                        |_, ctxdma, _| {
                            notified.push(ctxdma);
                            if ctxdma == 0x2001 { a_listener } else { 0 }
                        },
                    )
                };
                let first = pass(g, &mut members);
                let after_first = members;
                let second = pass(g, &mut members);
                out = Some((first, after_first, second, members, written, notified));
            });
        });
        out.unwrap()
    }

    #[test]
    fn a_retried_tsg_record_resumes_after_its_finished_members() {
        let (first, after_first, second, after_second, written, notified) = retry_tsg_record(0);
        assert_eq!((first, after_first.done), (ST_BUSY_RETRY, 1));
        assert_eq!((second, after_second.done), (0, 2));
        assert_eq!(written, std::vec![0xc36f_0001, 0xc36f_0002]);
        assert_eq!(notified, std::vec![0x2001, 0x2002]);
    }

    /// A TSG-scope RC while member B was freed: the surviving members A and C (`alloc_seq` 1 and 3) are written and
    /// notified, B is not. Where stock would have written B, a B without notifier backing (gate 2) stops the walk with
    /// `NV_ERR_OBJECT_NOT_FOUND` as stock's writer would have; once a pass is past B, nothing stops there.
    #[test]
    fn a_freed_member_is_skipped_and_gates_the_walk_at_its_place() {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let (client, tsg) = (0xc1d0_0001u32, 0xa06c_0001u32);
                for (slot, handle, err_ctxdma, alloc_seq) in
                    [(0usize, 0xc36f_0001u32, 0x2001u32, 1u64), (2, 0xc36f_0003, 0x2003, 3)]
                {
                    let ch = &mut g.objs.chan[slot];
                    ch.client = client;
                    ch.handle = handle;
                    ch.parent = tsg;
                    ch.tsg = tsg;
                    ch.err_mem = 0x3000 + slot as u32;
                    ch.err_ctxdma = err_ctxdma;
                    ch.err_size = 64;
                    ch.alloc_seq = alloc_seq;
                    g.objs.note_chan_used(slot);
                }
                let run = |g: &mut Ga10xGpu, done: u64, gate: u64| {
                    let mut members = TsgMembers { done, limit: u64::MAX, notify_err: 0 };
                    let (mut written, mut notified) = (std::vec::Vec::new(), std::vec::Vec::new());
                    let st = write_tsg_notifiers(
                        g,
                        client,
                        tsg,
                        gate,
                        fw::ROBUST_CHANNEL_GR_EXCEPTION,
                        1,
                        &mut members,
                        |_| 1,
                        |_, ch, _| {
                            written.push(ch.handle);
                            0
                        },
                        |_, ctxdma, _| {
                            notified.push(ctxdma);
                            0
                        },
                    );
                    (st, members.done, written, notified)
                };
                assert_eq!(
                    run(g, 0, 0),
                    (0, 3, std::vec![0xc36f_0001, 0xc36f_0003], std::vec![0x2001, 0x2003])
                );
                assert_eq!(run(g, 0, 2), (ST_OBJECT_NOT_FOUND, 1, std::vec![0xc36f_0001], std::vec![0x2001]));
                // an earlier pass already went past B
                assert_eq!(run(g, 2, 2), (0, 3, std::vec![0xc36f_0003], std::vec![0x2003]));

                // what a release keeps of a channel: its TSG, its place, whether slot 0 has backing, and its error
                // context DMA, which the record still wakes while the DMA lives
                let mut ch = g.objs.chan[0];
                assert!(!slot0_notifier_backed(&ch));
                ch.err = 0x4000;
                assert!(slot0_notifier_backed(&ch));
                ch.err_size = fw::NV_NOTIFICATION_BYTES as u64 - 1;
                assert!(!slot0_notifier_backed(&ch));
                let gone = gone_channel(&g.objs.chan[2]);
                assert_eq!((gone.client, gone.tsg, gone.backed), (client, tsg, false));
                g.objs.chan[2].err_ctxdma_id = 0x77;
                let gone = gone_channel(&g.objs.chan[2]);
                assert_eq!((gone.err_ctxdma, gone.err_ctxdma_id), (0x2003, 0x77));
            });
        });
    }

    /// Members A/B/C (`alloc_seq` 1/2/3) of one TSG, B without notifier backing; queued 615.71.09 records, each by
    /// `chid`. A record of the TSG stops at the first freed member without backing whichever member it names, also
    /// when the member it names is freed first; a freed member with backing, a member the record already passed or
    /// that joined after it, a channel-scope record, a VF record and a record of another TSG are not gated.
    #[test]
    fn a_freed_member_without_backing_gates_every_queued_record_of_its_tsg() {
        use crate::ga10x_gsp::RcNotify;
        use nv_rs_core::gpu::gsp_event::RC_CHANNEL_INFO_TYPE_CHANNEL_INFO;
        let tsg_rc = |chid: u32| RcNotify {
            chid,
            info_type: RC_CHANNEL_INFO_TYPE_CHANNEL_INFO,
            scope: RC_NOTIFIER_SCOPE_TSG,
            handler_615: true,
            tsg_limit: u64::MAX,
            ..RcNotify::default()
        };
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            gsp.test_push_rc_notify(tsg_rc(10)); // 0: names A
            gsp.test_push_rc_notify(tsg_rc(12)); // 1: names C
            gsp.test_push_rc_notify(RcNotify { scope: 0, ..tsg_rc(12) }); // 2: channel scope
            gsp.test_push_rc_notify(RcNotify { gfid: 1, ..tsg_rc(12) }); // 3: a VF's
            gsp.test_push_rc_notify(tsg_rc(20)); // 4: another TSG's channel
            gsp.test_push_rc_notify(RcNotify { tsg_done: 2, ..tsg_rc(12) }); // 5: past B already
            gsp.test_push_rc_notify(RcNotify { tsg_limit: 1, ..tsg_rc(10) }); // 6: B joined after it
            gsp.test_push_rc_notify(tsg_rc(11)); // 7: names B, retired on the host: no lookup finds it
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let client = 0xc1d0_0001u32;
                for (slot, chid, tsg, backed, alloc_seq) in [
                    (0usize, 10u32, 0xa06c_0001u32, true, 1u64),
                    (1, 11, 0xa06c_0001, false, 2),
                    (2, 12, 0xa06c_0001, true, 3),
                    (3, 20, 0xa06c_0002, true, 4),
                ] {
                    let ch = &mut g.objs.chan[slot];
                    ch.client = client;
                    ch.handle = 0xc36f_0000 + chid;
                    ch.chid = chid;
                    ch.tsg = tsg;
                    ch.parent = tsg;
                    ch.alloc_seq = alloc_seq;
                    if backed {
                        ch.err_mem = 0x3000 + slot as u32;
                        ch.err = 0x4000;
                        ch.err_size = 64;
                    }
                    g.objs.note_chan_used(slot);
                }
                // B was retired on the host before record 7 arrived; its free comes now
                g.objs.chan[1].host_retired = true;
                // A (backed) is freed first, then B (no backing): the record naming A is matched through what A's
                // release kept. C, freed last without backing, moves no gate already set; the record already past B
                // stops at C.
                for slot in 0..3 {
                    let mut c = g.objs.chan[slot];
                    if slot == 2 {
                        c.err_mem = 0;
                    }
                    queued_rcs_lose_channel(g, c.chid, c.inst, c.alloc_seq, gone_channel(&c));
                    g.objs.chan[slot].handle = 0;
                }
                let mut got = std::vec::Vec::new();
                let mut first = None;
                while let Some(rc) = g.peek_rc_notify() {
                    first.get_or_insert(rc);
                    got.push((rc.channel_gone, rc.tsg_gate));
                    g.pop_rc_notify();
                }
                assert_eq!(
                    got,
                    std::vec![(true, 2), (true, 2), (true, 0), (false, 0), (false, 0), (true, 3), (true, 0), (true, 2)]
                );
                // the record naming A stops at B: C would not have been written or woken
                g.objs.chan[2].handle = 0xc36f_000c;
                let rc = first.unwrap();
                let mut members = TsgMembers { done: rc.tsg_done, limit: rc.tsg_limit, notify_err: 0 };
                let mut written = std::vec::Vec::new();
                let st = write_tsg_notifiers(
                    g,
                    rc.gone.client,
                    rc.gone.tsg,
                    rc.tsg_gate,
                    fw::ROBUST_CHANNEL_GR_EXCEPTION,
                    1,
                    &mut members,
                    |_| 1,
                    |_, ch, _| {
                        written.push(ch.handle);
                        0
                    },
                    |_, _, _| 0,
                );
                assert_eq!((st, written.len()), (ST_OBJECT_NOT_FOUND, 0));
            });
        });
    }

    /// Every live channel of a program gets the error and its listeners are woken; a client left out and a channel
    /// retired on the host get nothing. A channel without a notifier, or whose notifier stays busy, is counted as not
    /// told, and its listeners are woken all the same.
    #[test]
    fn rc_all_channels_tells_each_live_user_channel() {
        unsafe extern "C" {
            fn fixture_gsp_regs(on: bool);
            fn nv_rs_test_kernel_write_status(status: u32);
        }
        // SAFETY: fixture switches; the kernel-unit tests run on one thread
        unsafe {
            fixture_gsp_regs(true);
            nv_rs_test_kernel_write_status(ST_BUSY_RETRY);
        }
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                g.runlist_valid[1] = true;
                let (user, display) = (0xc1d0_0001u32, 0xc1d0_0002u32);
                let pa = |slot: usize| 0x10_0000 + 0x100 * slot as u64;
                for (slot, client, err_ctxdma, backed, retired) in [
                    (0usize, user, 0x2001u32, true, false),
                    (1, user, 0, true, false),
                    (2, user, 0, false, false),
                    (3, display, 0x2002, true, false),
                    (4, user, 0x2003, true, true),
                ] {
                    let ch = &mut g.objs.chan[slot];
                    ch.client = client;
                    ch.handle = 0xc36f_0000 + slot as u32;
                    ch.chid = 10 + slot as u32;
                    ch.err_ctxdma = err_ctxdma;
                    ch.host_retired = retired;
                    if backed {
                        ch.err_mem = 0x3000;
                        ch.err_size = 64;
                        ch.err_vram = true;
                        ch.err_pa = pa(slot);
                    }
                    g.objs.note_chan_used(slot);
                }
                // notifiers in system memory that stay busy
                for (slot, err_ctxdma) in [(5usize, 0x2005u32), (6, 0)] {
                    let ch = &mut g.objs.chan[slot];
                    (ch.client, ch.handle, ch.chid) = (user, 0xc36f_0000 + slot as u32, 10 + slot as u32);
                    (ch.err_ctxdma, ch.err, ch.err_mem, ch.err_size) = (err_ctxdma, 0x55, 0x3000, 64);
                    g.objs.note_chan_used(slot);
                }
                let (mut ctxdmas, mut channels) = (std::vec::Vec::new(), std::vec::Vec::new());
                let counts = rc_all_channels(
                    g,
                    45,
                    |client| client == display,
                    |_, _, ctxdma, _| {
                        ctxdmas.push(ctxdma);
                        0
                    },
                    |_, _, channel| {
                        channels.push(channel);
                        ST_NO_MEMORY
                    },
                );
                assert_eq!(counts, (2, 3, 3));
                // as in stock, once by the writer and once by krcErrorNotifyClients; only by the latter without a write
                assert_eq!(
                    (ctxdmas, channels),
                    (std::vec![0x2001, 0x2001, 0x2005], std::vec![0xc36f_0001, 0xc36f_0002, 0xc36f_0006])
                );
                let read = |slot, at| g.mem.try_rd32(pa(slot) + at).unwrap();
                for (slot, info32, status) in [(0, 45, 0xffff), (1, 45, 0xffff), (3, 0, 0), (4, 0, 0)] {
                    assert_eq!((read(slot, 8), read(slot, 12) >> 16), (info32, status), "channel {slot}");
                }
            });
        });
        // SAFETY: as above
        unsafe {
            fixture_gsp_regs(false);
            nv_rs_test_kernel_write_status(0);
        }
    }

    /// A listener failure of a member finished before a busy write survives the retry: the member is not notified
    /// again, and the record still ends with the failure.
    #[test]
    fn a_listener_failure_survives_a_busy_retry() {
        let (first, after_first, second, after_second, written, notified) =
            retry_tsg_record(ST_NO_MEMORY);
        assert_eq!(
            (first, after_first.done, after_first.notify_err),
            (ST_NO_MEMORY, 1, ST_NO_MEMORY)
        );
        assert_eq!(
            (second, after_second.done, after_second.notify_err),
            (ST_NO_MEMORY, 2, ST_NO_MEMORY)
        );
        assert_eq!(written, std::vec![0xc36f_0001, 0xc36f_0002]);
        assert_eq!(notified, std::vec![0x2001, 0x2002]);
    }

    #[test]
    fn set_error_notifier_notifies_ctxdma_per_successful_write_only() {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let client = 0xc1d0_0001;
                let tsg = 0xa06c_0001;
                g.objs.tsg[0].client = client;
                g.objs.tsg[0].handle = tsg;
                g.objs.tsg[0].engine = 1;
                g.objs.note_tsg_used(0);

                // Populate channels out of slot order to verify alloc_seq traversal and ContextDma notification.
                for (slot, handle, err_mem, err_ctxdma, alloc_seq, host_retired) in [
                    (2usize, 0xc36f_0001u32, 0x3001u32, 0x2001u32, 10u64, false),
                    (0, 0xc36f_0002, 0x3002, 0x2002, 20, false),
                    // Direct memory hObjectError (no ContextDma) succeeds without a ContextDma event.
                    (1, 0xc36f_0003, 0x3003, 0, 30, false),
                    // Host-retired sibling is skipped in TSG fan-out.
                    (3, 0xc36f_0004, 0x3004, 0x2004, 15, true),
                ] {
                    g.objs.chan[slot].client = client;
                    g.objs.chan[slot].handle = handle;
                    g.objs.chan[slot].parent = tsg;
                    g.objs.chan[slot].tsg = tsg;
                    g.objs.chan[slot].err_mem = err_mem;
                    g.objs.chan[slot].err_ctxdma = err_ctxdma;
                    g.objs.chan[slot].err_size = 64;
                    g.objs.chan[slot].alloc_seq = alloc_seq;
                    g.objs.chan[slot].host_retired = host_retired;
                    g.objs.note_chan_used(slot);
                }

                let mut notified = std::vec::Vec::new();
                let mut ts_samples = 0u64;
                let mut seen_ts = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| {
                        ts_samples += 1;
                        0x1000_0000_0000_0000 + ts_samples
                    },
                    |_, _, rec| {
                        let hi = u64::from(fw::rd32(rec, 0).unwrap());
                        let lo = u64::from(fw::rd32(rec, 4).unwrap());
                        seen_ts.push((hi << 32) | lo);
                        0
                    },
                    |_, ctxdma, _| {
                        notified.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, 0);
                assert_eq!(notified, std::vec![0x2001, 0x2002]);
                assert_eq!(
                    seen_ts,
                    std::vec![
                        0x1000_0000_0000_0001,
                        0x1000_0000_0000_0002,
                        0x1000_0000_0000_0003,
                    ],
                    "each live TSG member must sample ptimer independently"
                );

                // Failed write on single channel does not notify and samples ptimer exactly once.
                let mut single_fail = std::vec::Vec::new();
                let mut single_samples = 0u64;
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    false,
                    |_| {
                        single_samples += 1;
                        single_samples
                    },
                    |_, _, _| ST_OBJECT_NOT_FOUND,
                    |_, ctxdma, _| {
                        single_fail.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, ST_OBJECT_NOT_FOUND);
                assert_eq!(single_samples, 1);
                assert!(single_fail.is_empty());

                // Mid-TSG write failure stops and skips notification for the failing channel, while
                // keeping notification for earlier channels whose notifier write succeeded.
                let mut partial = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        if ch.handle == 0xc36f_0002 {
                            ST_OBJECT_NOT_FOUND
                        } else {
                            0
                        }
                    },
                    |_, ctxdma, _| {
                        partial.push(ctxdma);
                        0
                    },
                );
                assert_eq!(st, ST_OBJECT_NOT_FOUND);
                assert_eq!(partial, std::vec![0x2001]);

                // Earlier listener-delivery failure must be preserved if a later TSG member's write
                // fails, while still stopping traversal at the failing member.
                let mut written_before_stop = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        written_before_stop.push(ch.handle);
                        if ch.handle == 0xc36f_0002 {
                            ST_OBJECT_NOT_FOUND
                        } else {
                            0
                        }
                    },
                    |_, ctxdma, _| if ctxdma == 0x2001 { 0x51 } else { 0 },
                );
                assert_eq!(
                    st, 0x51,
                    "first nonzero failure (earlier notify_err) must not be hidden by later write failure"
                );
                assert_eq!(written_before_stop, std::vec![0xc36f_0001, 0xc36f_0002]);

                // Listener-delivery failure on an earlier TSG member must NOT halt notifier writes
                // or notifications for subsequent valid TSG members; returns the first delivery
                // error after completing traversal.
                let mut written = std::vec::Vec::new();
                let mut delivered = std::vec::Vec::new();
                let st = set_error_notifier_with(
                    g,
                    client,
                    0xc36f_0001,
                    true,
                    |_| 1,
                    |_, ch, _| {
                        written.push(ch.handle);
                        0
                    },
                    |_, ctxdma, _| {
                        delivered.push(ctxdma);
                        if ctxdma == 0x2001 { 0x51 } else { 0 }
                    },
                );
                assert_eq!(st, 0x51);
                assert_eq!(written, std::vec![0xc36f_0001, 0xc36f_0002, 0xc36f_0003]);
                assert_eq!(delivered, std::vec![0x2001, 0x2002]);

                // Host-retired channel must be rejected by token and notifier-index controls.
                assert_eq!(
                    set_work_submit_token_notif_index(g, client, 0xc36f_0004, 2),
                    ST_OBJECT_NOT_FOUND
                );
                assert_eq!(
                    work_submit_token(g, client, 0xc36f_0004),
                    Err(ST_OBJECT_NOT_FOUND)
                );
            });
        });
    }

    #[test]
    fn tsg_alloc_clears_client_internal_flags_and_notifier_handles_on_620_params() {
        use nv_rs_core::gpu::gsp_rpc::{
            RM_ALLOC_HEADER_BYTES as H, RM_CONTROL_HEADER_BYTES as CH,
        };
        const TSG_INTERNAL_FLAGS_TSG_ID_VALID: u32 = 1 << 16;

        let gpu_id = 0x0007_0062u32;
        let client = 0xc1d0_0062u32;
        let device = 0xde00_0062u32;
        let tsg = 0xa06c_0062u32;

        // Reply 0: `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE` (0x2080_2a08) -> size 0x1000.
        let mut ctrl_reply = [0u8; CH + 4];
        fw::wr32(&mut ctrl_reply, 8, 0x2080_2a08).unwrap();
        fw::wr32(&mut ctrl_reply, 12, 0).unwrap();
        fw::wr32(&mut ctrl_reply, 16, 4).unwrap();
        fw::wr32(&mut ctrl_reply, CH, 0x1000).unwrap();

        // Reply 1: `GSP_RM_ALLOC` for 0xa06c (non-zero status stops before SysPool alloc while
        // still letting us verify the exact sanitized wire payload placed in cmdq page 1).
        let mut alloc_reply = [0u8; H];
        fw::wr32(&mut alloc_reply, 16, ST_INSUFFICIENT_RESOURCES).unwrap();

        let (st, sent) = crate::ga10x_gsp::with_test_rm_replies(
            &[
                (fw::function::GSP_RM_CONTROL, &ctrl_reply),
                (fw::function::GSP_RM_ALLOC, &alloc_reply),
            ],
            |gsp| {
                let st = crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    let mut params = [0u8; TSG_ALLOC_PARAMS_620];
                    fw::wr32(&mut params, 0, 0xdead_0001).unwrap(); // hObjectError
                    fw::wr32(&mut params, 4, 0xdead_0002).unwrap(); // hObjectEccError
                    fw::wr32(&mut params, 8, 0x5c00_0001).unwrap(); // hVASpace
                    fw::wr32(&mut params, 12, 0x0b).unwrap(); // engineType COPY2
                    // Client-supplied forged internalFlags: TSG_ID=1 | TSG_ID_VALID | GSP_OWNED
                    fw::wr32(
                        &mut params,
                        TSG_INTERNAL_FLAGS_OFFSET,
                        1 | TSG_INTERNAL_FLAGS_TSG_ID_VALID | (1 << 17),
                    )
                    .unwrap();
                    tsg_alloc(g, client, device, tsg, &mut params)
                });
                (st, gsp.test_cmdq_payload(1, H + TSG_ALLOC_PARAMS_620))
            },
        );
        assert_eq!(st, Ok(ST_INSUFFICIENT_RESOURCES));
        assert_eq!(fw::rd32(&sent, 0).unwrap(), client);
        assert_eq!(fw::rd32(&sent, 4).unwrap(), device);
        assert_eq!(fw::rd32(&sent, 8).unwrap(), tsg);
        assert_eq!(fw::rd32(&sent, 12).unwrap(), 0xa06c);

        let wire = &sent[H..H + TSG_ALLOC_PARAMS_620];
        assert_eq!(fw::rd32(wire, 0).unwrap(), 0);
        assert_eq!(fw::rd32(wire, 4).unwrap(), 0);
        assert_eq!(fw::rd32(wire, 8).unwrap(), 0x5c00_0001);
        assert_eq!(fw::rd32(wire, 12).unwrap(), 0x0b);
        assert_eq!(
            fw::rd32(wire, TSG_INTERNAL_FLAGS_OFFSET).unwrap(),
            0,
            "client internalFlags must be cleared per kernel_channel_group_api.c:125"
        );
    }

    /// The error context a channel inherits is its TSG's `hObjectError`; another client's TSG, a parent that is no
    /// TSG and an implicit TSG give none.
    #[test]
    fn a_tsg_error_context_is_inherited_by_its_channels() {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                let g = crate::ga10x::get(1).unwrap();
                let (client, tsg, device) = (0xc1d0_0063u32, 0xa06c_0063u32, 0xde00_0063u32);
                g.objs.tsg[0].client = client;
                g.objs.tsg[0].handle = tsg;
                g.objs.tsg[0].h_error = 0xe000_0063;
                g.objs.note_tsg_used(0);
                assert_eq!(g.objs.tsg_error_context(client, tsg), 0xe000_0063);
                assert_eq!(g.objs.tsg_error_context(client, device), 0);
                assert_eq!(g.objs.tsg_error_context(client + 1, tsg), 0);
                g.objs.tsg[0].implicit = true;
                assert_eq!(g.objs.tsg_error_context(client, tsg), 0);
            });
        });
    }

    #[test]
    fn gr_scrubber_is_for_tu102_tu104_and_tu106_only() {
        for implementation in 0..16 {
            assert_eq!(
                needs_gr_scrubber(0x160, implementation),
                matches!(implementation, 2 | 4 | 6)
            );
            for architecture in [0x140, 0x170, 0x190, 0x1b0] {
                assert!(!needs_gr_scrubber(architecture, implementation));
            }
        }
    }

    #[test]
    fn golden_release_frees_reserved_kernel_chid_after_held_golden_client() {
        let gpu_id = 0x0007_0063u32;
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                let chid = g.objs.free_chid(1).filter(|&c| c < CHID_MIN).unwrap();
                assert_eq!(chid, 1);
                g.objs.chid_set(chid, true);
                let held = GoldenTemps {
                    held: true,
                    chid: chid as u32,
                    pages: [(0, 0); 4],
                    mthd: 0,
                    mthd_size: 0,
                };
                // While golden holds ChID 1, kernel_chid must skip it so ga10x_kchan cannot collide.
                assert_eq!(
                    nv_rs_core::gpu::kchan::kernel_chid(|c| g.objs.chid_used(c as usize)),
                    Some(2)
                );
                golden_release(g, GOLD, held);
                assert!(!g.objs.chid_used(1));
                assert_eq!(
                    nv_rs_core::gpu::kchan::kernel_chid(|c| g.objs.chid_used(c as usize)),
                    Some(1)
                );
            });
        });
    }

    #[test]
    fn golden_retry_releases_held_chid_on_object_not_found() {
        let gpu_id = 0x0007_0064u32;
        let mut free_reply = [0u8; 16];
        fw::wr32(&mut free_reply, 12, ST_OBJECT_NOT_FOUND).unwrap();

        let (res, held_after, chid_used_after) =
            crate::ga10x_gsp::with_test_rm_replies(&[(fw::function::FREE, &free_reply)], |gsp| {
                crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                    let g = crate::ga10x::get(gpu_id).unwrap();
                    g.objs.chid_set(1, true);
                    g.golden_done = true;
                    g.golden_held = GoldenTemps {
                        held: true,
                        chid: 1,
                        pages: [(0, 0); 4],
                        mthd: 0,
                        mthd_size: 0,
                    };
                    let res = golden(g);
                    (res, g.golden_held.held, g.objs.chid_used(1))
                })
            });
        assert_eq!(res, Ok(()));
        assert!(!held_after);
        assert!(!chid_used_after);
    }

    /// Verifies Vulkan `SIGKILL` (`vk_trace.err`): `fd=3` holds `C1` (creator of kernel-managed
    /// `0x90f1` VAS `0xfade0003`) + `C2`, while `fd=13` holds `C3` (duped VAS `0xbeef0300` and
    /// large VRAM mappings creating 2,048 page tables). Closing `fd=3` first preserves `C3`'s
    /// shared root, and closing `fd=13` retires ALL 2,048 tracked tables with ZERO BAR1/PT reads
    /// — matching stock `mmuWalkDestroy`.
    #[test]
    fn vulkan_sigkill_duped_large_tracked_vas_retires_synchronously_with_zero_pt_reads() {
        let gpu_id = 0x0007_0063u32;
        let client_fd3_a = 0xc1d0_1b61u32;
        let client_fd3_b = 0xc1d0_1b63u32;
        let client_fd13 = 0xc1d0_1b64u32;
        let vas_src = 0xfade_0003u32;
        let vas_dup_h = 0xbeef_0300u32;
        let space_id = 9001u64;
        const TOTAL_PAGES: usize = 2048;

        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                let g = crate::ga10x::get(gpu_id).unwrap();
                let mut bitmap = vec![u64::MAX; TOTAL_PAGES / 64];
                let base = 0x100_0000u64;
                g.mem.test_set_pool(base, TOTAL_PAGES, bitmap.as_mut_ptr());
                g.mem.int_used = (TOTAL_PAGES as u64) * 0x1000;
                g.mem.v3 = false;

                let pages: Vec<u64> = (0..TOTAL_PAGES as u64)
                    .map(|k| base + k * 0x1000)
                    .collect();
                let root = pages[0];
                g.mem.test_register_vas_pages(root, &pages).unwrap();
                assert_eq!(g.mem.test_tracked_vas_count(), 1);
                assert_eq!(g.mem.test_vas_page_count(root), Some(TOTAL_PAGES));

                seed_test_vas_auto(g, client_fd3_a, 0xfade_0001, vas_src, root, space_id);
                assert_eq!(
                    vas_dup(
                        g,
                        client_fd3_a,
                        vas_src,
                        client_fd13,
                        0xbeef_0003,
                        vas_dup_h
                    ),
                    Ok(())
                );

                crate::ga10x_mem::test_reset_pt_counters();
                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                TEST_TLB_INVAL_CALLS.with(|c| c.set(0));

                // 1. Ascending FD close order (`fd=3` before `fd=13`): freeing `C1` and `C2`
                //    keeps `root` and all 2,048 tracked tables live for `C3`.
                client_free(g, client_fd3_a);
                client_free(g, client_fd3_b);
                assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 0);
                assert_eq!(g.mem.int_used, (TOTAL_PAGES as u64) * 0x1000);
                assert_eq!(g.mem.test_tracked_vas_count(), 1);
                assert!(has_vas_root_for_space(g, root, space_id));

                // 2. `fd=13` closes `C3` (last holder of `root`): all 2,048 tables MUST retire
                //    with ZERO hardware page-table reads.
                client_free(g, client_fd13);
                assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
                assert_eq!(
                    crate::ga10x_mem::test_rd64_calls(),
                    0,
                    "CPU-tracked VAS teardown must perform zero PCIe/PT reads"
                );
                assert!(!is_vas_space_unretired(g, root, space_id));
                assert!(has_retired_vas(g, root, space_id));
                assert_eq!(g.mem.int_used, 0);
                assert_eq!(g.mem.test_tracked_vas_count(), 0);
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));

                // 3. Reverse FD close order (`fd=13` before `fd=3`).
                bitmap.fill(u64::MAX);
                g.mem.test_set_pool(base, TOTAL_PAGES, bitmap.as_mut_ptr());
                g.mem.int_used = (TOTAL_PAGES as u64) * 0x1000;
                g.mem.test_register_vas_pages(root, &pages).unwrap();
                seed_test_vas_auto(g, client_fd3_a, 0xfade_0001, vas_src, root, space_id + 1);
                assert_eq!(
                    vas_dup(
                        g,
                        client_fd3_a,
                        vas_src,
                        client_fd13,
                        0xbeef_0003,
                        vas_dup_h
                    ),
                    Ok(())
                );
                client_free(g, client_fd13);
                assert_eq!(g.mem.int_used, (TOTAL_PAGES as u64) * 0x1000);
                assert_eq!(g.mem.test_tracked_vas_count(), 1);
                client_free(g, client_fd3_a);
                assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
                assert_eq!(g.mem.int_used, 0);
                assert_eq!(g.mem.test_tracked_vas_count(), 0);
                assert!(has_retired_vas(g, root, space_id + 1));

                TEST_TLB_INVAL_OK.with(|c| c.set(None));
                g.mem.test_set_pool(0, 0, core::ptr::null_mut());
            });
        });
    }

    /// Shared RAM-backed test GPU fixture owning the allocation bitmap and backing RAM for
    /// the duration of `body` and unconditionally resetting TLB overrides and pool pointers
    /// before releasing backing storage. `g.mem` writes both through raw pointers, so `body` gets no reference to
    /// them (`test_pool_bitmap`). A `body` that calls code which looks the GPU up itself uses
    /// [`with_ram_backed_test_pool`].
    pub(crate) fn with_ram_backed_test_gpu(
        gpu_id: u32,
        base: u64,
        pool_pages: usize,
        v3: bool,
        body: impl FnOnce(&mut Ga10xGpu),
    ) {
        with_ram_backed_test_pool(gpu_id, base, pool_pages, v3, || {
            body(crate::ga10x::get(gpu_id).unwrap())
        });
    }

    /// [`with_ram_backed_test_gpu`] without a reference to the GPU: `ga10x::get` makes a new `&mut` at each call, so
    /// `body` takes one for each step.
    pub(crate) fn with_ram_backed_test_pool(
        gpu_id: u32,
        base: u64,
        pool_pages: usize,
        v3: bool,
        body: impl FnOnce(),
    ) {
        assert_eq!(pool_pages % 64, 0, "pool_pages must be a multiple of 64");
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(gpu_id, gsp, || {
                struct ResetOnDrop(u32);
                impl Drop for ResetOnDrop {
                    fn drop(&mut self) {
                        TEST_TLB_INVAL_OK.with(|c| c.set(None));
                        crate::ga10x::get(self.0).unwrap().mem.test_set_ram_backing(
                            0,
                            0,
                            core::ptr::null_mut(),
                            core::ptr::null_mut(),
                            false,
                        );
                    }
                }
                let mut bitmap = vec![0u64; pool_pages / 64];
                let mut ram = vec![0u8; pool_pages * 0x1000];
                crate::ga10x::get(gpu_id).unwrap().mem.test_set_ram_backing(
                    base,
                    pool_pages,
                    bitmap.as_mut_ptr(),
                    ram.as_mut_ptr(),
                    v3,
                );
                let _reset = ResetOnDrop(gpu_id);
                body();
            });
        });
    }

    /// A root without a table list frees nothing: once its tables are freed, the pages may belong to someone else.
    #[test]
    fn freeing_a_root_without_a_table_list_leaves_the_pool_alone() {
        for v3 in [false, true] {
            with_ram_backed_test_gpu(0x0007_0074, 0x400_0000, 64, v3, |g| {
                let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
                free_space(g, root);
                assert_eq!(g.mem.int_used, 0);

                assert_eq!(g.mem.alloc(0x1000, 0x1000), Some(root), "the root page is reused");
                free_space(g, root);
                assert_eq!(g.mem.int_used, 0x1000, "v3={v3}");
            });
        }
    }

    /// A new table below a root without a table list could never be freed: the mapping fails, the table goes back to the
    /// pool and no directory entry points to it.
    #[test]
    fn a_new_table_under_a_root_without_a_table_list_is_refused() {
        const VA: u64 = 0x1_0000_0000;
        for v3 in [false, true] {
            with_ram_backed_test_gpu(0x0007_0079, 0x900_0000, 64, v3, |g| {
                assert_eq!(g.mem.test_register_vas_pages(0, &[]), Err(EINVAL), "0 marks a free slot");
                let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
                g.mem.map4k_range_vram(root, VA, 0x2000_0000, 512, 0).expect("map 2 MiB");
                // A second root with the same directories below it, which nobody registered.
                let unlisted = g.mem.alloc(0x1000, 0x1000).expect("unlisted root");
                for off in [0, 8] {
                    g.mem.wr64(unlisted + off, g.mem.rd64(root + off));
                }
                // every page in use: the pool hands them out from its start
                let pages = |g: &Ga10xGpu| -> Vec<u64> {
                    (0..g.mem.int_used / 8).map(|i| g.mem.rd64(0x900_0000 + i * 8)).collect()
                };
                let before = (pages(g), g.mem.int_used, g.mem.test_vas_page_count(root));

                // no page table yet at this address
                assert_eq!(g.mem.map4k(unlisted, VA + 0x20_0000, 0x2100_0000, false), Err(ENOMEM));
                assert_eq!(g.mem.sparsify_range(unlisted, VA + 0x20_0000, 0x1_0000), Err(ENOMEM));
                if !v3 {
                    // `demote_2m_to_64k` records its table itself
                    assert_eq!(g.mem.map4k_range_vram(unlisted, VA + 0x2_0000, 0x2200_0000, 16, 0), Err(EINVAL));
                }
                assert!(
                    (pages(g), g.mem.int_used, g.mem.test_vas_page_count(root)) == before,
                    "v3={v3}: nothing linked, nothing kept"
                );

                g.mem.map4k(root, VA + 0x20_0000, 0x2100_0000, false).expect("the listed root still maps");
                g.mem.free(unlisted, 0x1000);

                // Root 0 does not match the slot of a retired space either.
                let other = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("other root");
                assert!(g.mem.free_tracked_vas_pages(root));
                let used = g.mem.int_used;
                assert_eq!(g.mem.map4k(0, VA, 0x2100_0000, false), Err(ENOMEM));
                assert_eq!(g.mem.int_used, used);
                assert!(g.mem.free_tracked_vas_pages(other));
                assert_eq!(g.mem.int_used, 0);
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }

    /// Allocator-driven tests for BOTH MMU v2 (`v3 = false`) and MMU v3 (`v3 = true`): every page
    /// table and directory is allocated through the real production `Ga10xMem` paths
    /// (`vas_server_pdes`, `map4k_range_vram`, 2 MiB -> 64 KiB and 2 MiB -> 4 KiB demotion,
    /// 64 KiB -> 4 KiB demotion, `map4k_range_sysmem`, `map4k_flags`, `sparsify_range`, and
    /// `unsparsify_range`) without any `test_register_vas_pages()` injection, verifying 100% page
    /// reclamation, zero double-frees, and zero PT reads during teardown.
    #[test]
    fn allocator_driven_mmu_v2_and_v3_tracked_vas_teardown_reclaims_all_tables_with_zero_pt_reads() {
        for v3 in [false, true] {
            let gpu_id = if v3 { 0x0007_0065u32 } else { 0x0007_0064u32 };
            let client_a = 0xc1d0_2001u32;
            let client_b = 0xc1d0_2002u32;
            let vas_src = 0xfade_2001u32;
            let vas_dup_h = 0xbeef_2002u32;
            let space_id = if v3 { 9102u64 } else { 9101u64 };

            with_ram_backed_test_gpu(gpu_id, 0x400_0000, 256, v3, |g| {
                let mut params = [0u8; 0xb8];
                let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
                let init_pages = if v3 { 5usize } else { 4usize };
                assert_eq!(g.mem.test_vas_page_count(root), Some(init_pages));

                // Exercise real production allocators: mappings, demotions, and sparse splits.
                // 1. 2 MiB VRAM leaf -> demote to 64 KiB Big-PT (v2) / 4 KiB PTs (v3).
                let va_2m_a = 0x1_0000_0000u64;
                g.mem
                    .map4k_range_vram(root, va_2m_a, 0x2000_0000, 512, 0)
                    .expect("map 2 MiB VRAM leaf A");
                g.mem
                    .map4k_range_vram(root, va_2m_a + 0x2_0000, 0x2100_0000, 16, 0)
                    .expect("overwrite 64 KiB (demote_2m_to_64k on v2)");

                // 2. 2 MiB VRAM leaf -> partial unmap demoting 2 MiB -> 4 KiB Small-PT.
                let va_2m_b = 0x1_0020_0000u64;
                g.mem
                    .map4k_range_vram(root, va_2m_b, 0x2200_0000, 512, 0)
                    .expect("map 2 MiB VRAM leaf B");
                g.mem
                    .unmap4k_range(root, va_2m_b + 0x1000, 3)
                    .expect("partial unmap demote_2m_to_4k");

                // 3. 64 KiB Big-PT entry -> partial unmap demoting 64 KiB -> 4 KiB Small-PT.
                let va_64k = 0x1_0040_0000u64;
                g.mem
                    .map4k_range_vram(root, va_64k, 0x2300_0000, 16, 0)
                    .expect("map 64 KiB Big-PT range");
                g.mem
                    .unmap4k_range(root, va_64k + 0x2000, 2)
                    .expect("partial unmap demote_64k_to_4k");

                // 4. Sysmem 4 KiB range + single 4 KiB map in another 512 MiB PD1 branch.
                let sys_dmas = [0x3_0000_0000u64, 0x3_0000_1000, 0x3_0000_2000, 0x3_0000_3000];
                g.mem
                    .map4k_range_sysmem(root, 0x1_2000_0000, &sys_dmas, 0)
                    .expect("map4k_range_sysmem");
                g.mem
                    .map4k_flags(root, 0x2_0000_0000, 0x3_1000_0000, true, 0, false, true)
                    .expect("map4k_flags in distinct PD2/PD1 branch");

                // 5. Sparse tables: 512 MiB sparse PD1 split via partial unsparsify, plus
                //    unaligned sub-2 MiB sparse tables (Big-PT + Small-PT on v2, PT on v3).
                let va_sparse_512m = 0x4_0000_0000u64;
                g.mem
                    .sparsify_range(root, va_sparse_512m, 0x2000_0000)
                    .expect("sparsify 512 MiB PD1 slot");
                g.mem
                    .unsparsify_range(root, va_sparse_512m + 0x1000, 0x3000)
                    .expect("partial unsparsify splits sparse PD1 -> PD0 -> PT");
                g.mem
                    .sparsify_range(root, 0x4_2000_0000, 0x1_3000)
                    .expect("sparsify unaligned sub-2MiB range allocates sparse tables");

                let allocated_pages = (g.mem.int_used / 0x1000) as usize;
                assert!(
                    allocated_pages > init_pages + 6,
                    "v3={v3} expected real child tables beyond initial {init_pages}, got {allocated_pages}"
                );
                assert_eq!(
                    g.mem.test_vas_page_count(root),
                    Some(allocated_pages),
                    "v3={v3} every allocated table must be tracked in VasPageList"
                );

                seed_test_vas_auto(g, client_a, 0xfade_0001, vas_src, root, space_id);
                assert_eq!(
                    vas_dup(g, client_a, vas_src, client_b, 0xbeef_0001, vas_dup_h),
                    Ok(())
                );

                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
                crate::ga10x_mem::test_reset_pt_counters();

                // Freeing creator keeps all tracked tables alive for dup holder.
                client_free(g, client_a);
                assert_eq!(g.mem.int_used, (allocated_pages as u64) * 0x1000);
                assert_eq!(g.mem.test_tracked_vas_count(), 1);
                assert_eq!(crate::ga10x_mem::test_free_calls(), 0);

                // Freeing last holder retires all tables with ZERO PT reads and ZERO leaks.
                crate::ga10x_mem::test_reset_pt_counters();
                client_free(g, client_b);
                assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
                assert_eq!(
                    crate::ga10x_mem::test_rd64_calls(),
                    0,
                    "v3={v3} tracked teardown must perform zero Ga10xMem::rd64 calls"
                );
                assert_eq!(g.mem.int_used, 0);
                assert_eq!(g.mem.test_tracked_vas_count(), 0);
                assert_eq!(crate::ga10x_mem::test_free_calls(), allocated_pages as u64);
                assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }

    /// Verifies stock `580.178.04` OOM unwinding & quarantine semantics:
    /// 1. Host-heap OOM during VAS registration (`vas_server_pdes`) — both on inner page-list
    ///    reservation AND on `self.vas_pages.reserve_one()` after populating the inner list —
    ///    fails with `ENOMEM`, frees the inner host list, and unwinds every PD page.
    /// 2. Host-heap OOM during `KernelVec` growth in `record_vas_page()` AFTER recording real
    ///    child tables fails the mapping with `ENOMEM`, unwinds the newly allocated child table
    ///    before linking it into any parent PDE, keeps existing tracking intact, and later VAS
    ///    teardown reclaims every committed page with zero PT reads and zero double-frees.
    /// 3. Failed TLB invalidation quarantines the VAS while keeping ALL tracked pages allocated
    ///    until a later `retry_unretired_vas()` succeeds and retires them with zero PT reads.
    #[test]
    fn vas_tracking_oom_unwinds_newly_allocated_tables_and_quarantine_retains_tracked_pages() {
        with_ram_backed_test_gpu(0x0007_0066, 0x500_0000, 256, false, |g| {
            // Part 1a: Inner page-list registration OOM in `vas_server_pdes()` returns `ENOMEM`
            // and unwinds all 4 newly allocated PD pages cleanly.
            let mut params = [0u8; 0xb8];
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(g.mem.vas_server_pdes(&mut params), Err(ENOMEM));
            }
            assert_eq!(g.mem.int_used, 0, "registration OOM must unwind all PD pages");
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));

            // Part 1b: Second-allocation OOM (`self.vas_pages.reserve_one()` fails AFTER inner
            // `pages` list succeeds and is populated) frees the inner host list AND reclaims all
            // 4 GPU PD directory pages.
            crate::ga10x_mem::test_reset_pt_counters();
            let (allocs_before, frees_before) = crate::kernel_vec::test_oom::alloc_free_counts();
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(1);
                assert_eq!(g.mem.vas_server_pdes(&mut params), Err(ENOMEM));
            }
            let (allocs_after, frees_after) = crate::kernel_vec::test_oom::alloc_free_counts();
            assert_eq!(
                allocs_after - allocs_before,
                1,
                "expected inner pages allocation to succeed before vas_pages.reserve_one() failed"
            );
            assert_eq!(
                frees_after - frees_before,
                1,
                "inner pages host list must be freed when vas_pages.reserve_one() fails"
            );
            assert_eq!(g.mem.int_used, 0, "outer vas_pages OOM must unwind all PD pages");
            assert_eq!(crate::ga10x_mem::test_free_calls(), 4);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));

            // Part 2: Growth OOM in `record_vas_page()` after recording real child tables.
            let root1 = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
            assert_eq!(g.mem.test_tracked_vas_count(), 1);
            assert_eq!(g.mem.test_vas_page_count(root1), Some(4));

            // Record several real child tables cleanly first (forcing at least one real growth).
            for k in 0..5u64 {
                g.mem
                    .map4k_flags(
                        root1,
                        0x1_0000_0000 + k * 0x20_0000,
                        0x4000_0000 + k * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    )
                    .expect("initial tracked child tables");
            }
            let tracked_before_oom = g
                .mem
                .test_vas_page_count(root1)
                .expect("root1 still tracked before growth OOM");
            assert!(
                tracked_before_oom > 8,
                "expected > 8 tracked pages before OOM, got {tracked_before_oom}"
            );

            // Force the next `KernelVec` realloc inside `record_vas_page()` to fail with OOM:
            // the failing mapping MUST return `Err(ENOMEM)`, unwind its newly allocated table
            // (leaving `int_used` equal to the pre-failure tracked count), and preserve the
            // existing tracked page list intact.
            let mut failed_va = 0u64;
            let mut used_before_fail = 0u64;
            let mut tracked_before_fail = 0usize;
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                for k in 5..64u64 {
                    let va = 0x1_0000_0000 + k * 0x20_0000;
                    let snap_used = g.mem.int_used;
                    let snap_tracked = g.mem.test_vas_page_count(root1).unwrap();
                    match g.mem.map4k_flags(
                        root1,
                        va,
                        0x4100_0000 + k * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    ) {
                        Ok(()) => {}
                        Err(e) => {
                            assert_eq!(e, ENOMEM);
                            failed_va = va;
                            used_before_fail = snap_used;
                            tracked_before_fail = snap_tracked;
                            break;
                        }
                    }
                }
            }
            assert_ne!(failed_va, 0, "growth OOM must fail the mapping with ENOMEM");
            assert_eq!(
                g.mem.int_used, used_before_fail,
                "growth OOM must unwind the newly allocated table without leaking"
            );
            assert_eq!(
                g.mem.test_vas_page_count(root1),
                Some(tracked_before_fail),
                "existing tracked VAS list must stay intact after growth OOM"
            );
            assert_eq!(
                g.mem.probe4k(root1, failed_va).1 & 1,
                0,
                "failed mapping must not publish a valid PTE"
            );

            // After OOM clears, the same mapping succeeds and tracked teardown retires 100%
            // of committed pages with ZERO hardware PT reads and ZERO double-frees.
            g.mem
                .map4k_flags(root1, failed_va, 0x4200_0000, false, 0, false, false)
                .expect("mapping succeeds once host heap recovers");
            let total_pages_1 = (g.mem.int_used / 0x1000) as usize;
            assert_eq!(g.mem.test_vas_page_count(root1), Some(total_pages_1));

            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            crate::ga10x_mem::test_reset_pt_counters();
            seed_test_vas_auto(g, 0xc1d0_3001, 0xfade_0001, 0xfade_3001, root1, 9201);
            client_free(g, 0xc1d0_3001);

            assert_eq!(
                crate::ga10x_mem::test_rd64_calls(),
                0,
                "preserved tracking must retire with zero PT reads after OOM unwind"
            );
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), total_pages_1 as u64);
            assert_eq!(
                crate::ga10x_mem::test_double_free_calls(),
                0,
                "tracked teardown must reclaim every page exactly once"
            );
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));

            // Part 3: Failed TLB invalidation quarantines VAS and keeps tracked pages live
            // until `retry_unretired_vas()` succeeds.
            let root2 = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes 2");
            g.mem
                .map4k_range_vram(root2, 0x3_0000_0000, 0x4400_0000, 512, 0)
                .expect("map 2 MiB for quarantine test");
            g.mem
                .unmap4k_range(root2, 0x3_0000_1000, 2)
                .expect("demote 2 MiB for quarantine test");
            let total_pages_2 = (g.mem.int_used / 0x1000) as usize;
            assert!(total_pages_2 > 4);
            assert_eq!(g.mem.test_vas_page_count(root2), Some(total_pages_2));

            seed_test_vas_auto(g, 0xc1d0_3002, 0xfade_0002, 0xfade_3002, root2, 9202);
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            crate::ga10x_mem::test_reset_pt_counters();
            client_free(g, 0xc1d0_3002);

            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            assert!(is_vas_space_unretired(g, root2, 9202));
            assert!(!has_retired_vas(g, root2, 9202));
            assert_eq!(
                g.mem.int_used,
                (total_pages_2 as u64) * 0x1000,
                "tracked pages must stay allocated while TLB invalidation is unconfirmed"
            );
            assert_eq!(crate::ga10x_mem::test_free_calls(), 0);
            assert_eq!(g.mem.test_vas_page_count(root2), Some(total_pages_2));

            // Retry succeeds -> tracked pages are freed with zero PT reads and zero leaks.
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            crate::ga10x_mem::test_reset_pt_counters();
            assert_eq!(retry_unretired_vas(g, root2, 9202), Some(true));
            assert!(!is_vas_space_unretired(g, root2, 9202));
            assert!(has_retired_vas(g, root2, 9202));
            assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), total_pages_2 as u64);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    /// Targeted MMU v3 (`V3RootTables::alloc_table()`) OOM coverage:
    /// 1. Outer `self.vas_pages.reserve_one()` failure on v3 frees the inner list and all 5 PD pages.
    /// 2. Tracking-vector growth OOM during a single-page map (`map4k_flags`), a v3 sparse split
    ///    (`unsparsify_range`) and a range map (`v3_set_4k`) returns `ENOMEM`, unwinds newly allocated
    ///    tables, leaves existing mappings intact, and subsequent teardown reclaims every committed v3
    ///    table exactly once.
    #[test]
    fn mmu_v3_tracking_growth_and_registration_oom_unwind_cleanly() {
        with_ram_backed_test_gpu(0x0007_006au32, 0x560_0000, 256, true, |g| {
            let mut params = [0u8; 0xb8];

            // 1. Outer `vas_pages.reserve_one()` OOM on MMU v3 cleans up inner host list + 5 PD pages.
            crate::ga10x_mem::test_reset_pt_counters();
            let (allocs_before, frees_before) = crate::kernel_vec::test_oom::alloc_free_counts();
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(1);
                assert_eq!(g.mem.vas_server_pdes(&mut params), Err(ENOMEM));
            }
            let (allocs_after, frees_after) = crate::kernel_vec::test_oom::alloc_free_counts();
            assert_eq!(allocs_after - allocs_before, 1);
            assert_eq!(frees_after - frees_before, 1);
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), 5);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));

            // 2. Establish an existing v3 mapping + a 512 MiB sparse PD1 range.
            let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes v3");
            let va_keep = 0x1_0000_0000u64;
            let pa_keep = 0x4000_0000u64;
            g.mem
                .map4k_flags(root, va_keep, pa_keep, false, 0, false, false)
                .expect("map existing v3 page");
            let pte_keep_before = g.mem.probe4k(root, va_keep).1;
            assert_ne!(pte_keep_before & 1, 0);
            let va_sparse = 0x4_0000_0000u64;
            g.mem
                .sparsify_range(root, va_sparse, 0x2000_0000)
                .expect("sparsify v3 512 MiB range");

            // Fill v3 tracking vector to exact capacity so the next `V3RootTables::alloc_table()`
            // call forces a host `KernelVec` reallocation.
            let mut next_slot = 1u64;
            while g.mem.test_vas_page_count(root) != g.mem.test_vas_page_cap(root) {
                g.mem
                    .map4k_flags(
                        root,
                        va_keep + next_slot * 0x20_0000,
                        pa_keep + next_slot * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    )
                    .expect("fill v3 tracking capacity");
                next_slot += 1;
                assert!(next_slot < 64);
            }
            let tracked_at_cap = g.mem.test_vas_page_count(root).unwrap();
            let used_at_cap = g.mem.int_used;

            // 2a. `map4k_flags` (`pde_child_v3`) tracking-growth OOM returns `ENOMEM`, unwinds temp table, and
            //     keeps existing mappings and tracking intact.
            let va_fail_4k = va_keep + next_slot * 0x20_0000;
            crate::ga10x_mem::test_reset_pt_counters();
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(
                    g.mem.map4k_flags(root, va_fail_4k, 0x4500_0000, false, 0, false, false),
                    Err(ENOMEM)
                );
            }
            assert_eq!(g.mem.int_used, used_at_cap);
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked_at_cap));
            assert_eq!(crate::ga10x_mem::test_free_calls(), 1);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.probe4k(root, va_keep).1, pte_keep_before);
            assert_eq!(g.mem.probe4k(root, va_fail_4k).1 & 1, 0);

            // 2b. Sparse split (`unsparsify_range` on v3) at exact capacity hits `ENOMEM` inside
            //     `V3RootTables::alloc_table()`, unwinds the table, and leaves existing state intact.
            crate::ga10x_mem::test_reset_pt_counters();
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(
                    g.mem.unsparsify_range(root, va_sparse + 0x1000, 0x2000),
                    Err(ENOMEM)
                );
            }
            assert_eq!(g.mem.int_used, used_at_cap);
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked_at_cap));
            assert_eq!(crate::ga10x_mem::test_free_calls(), 1);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.probe4k(root, va_keep).1, pte_keep_before);

            // 2c. The range mapper (`v3_set_4k`) crosses from the last mapped 2 MiB window into one without a
            //     table: the two pages before the boundary are mapped and reported, the two after it are not.
            let va_range = va_fail_4k - 0x2000;
            let pa_range = 0x4600_0000u64;
            crate::ga10x_mem::test_reset_pt_counters();
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(
                    g.mem.map4k_range_vram_flags_tracked(root, va_range, pa_range, 4, 0, false, false),
                    Err((ENOMEM, 2))
                );
            }
            assert_eq!(g.mem.int_used, used_at_cap);
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked_at_cap));
            assert_eq!(crate::ga10x_mem::test_free_calls(), 1);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.probe4k(root, va_keep).1, pte_keep_before);
            for page in 0..4u64 {
                let pte = g.mem.probe4k(root, va_range + page * 0x1000).1;
                let want = fw::v3_range_pte(pa_range + page * 0x1000, false, 0, false, false);
                assert_eq!(pte, if page < 2 { want } else { 0 }, "page {page}");
            }

            // 3. After OOM clears, all three operations succeed and tracked teardown reclaims every
            //    committed v3 table exactly once with zero PT reads.
            g.mem
                .map4k_range_vram_flags_tracked(root, va_range, pa_range, 4, 0, false, false)
                .expect("v3 range map succeeds after OOM");
            g.mem
                .map4k_flags(root, va_fail_4k, 0x4500_0000, false, 0, false, false)
                .expect("v3 map succeeds after OOM");
            g.mem
                .unsparsify_range(root, va_sparse + 0x1000, 0x2000)
                .expect("v3 sparse split succeeds after OOM");
            let total_committed = (g.mem.int_used / 0x1000) as usize;
            assert_eq!(g.mem.test_vas_page_count(root), Some(total_committed));

            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            crate::ga10x_mem::test_reset_pt_counters();
            seed_test_vas_auto(g, 0xc1d0_3015, 0xfade_0015, 0xfade_3015, root, 9215);
            client_free(g, 0xc1d0_3015);
            assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), total_committed as u64);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    #[test]
    fn duplicate_active_vas_registration_is_rejected_and_preserves_existing_ownership() {
        with_ram_backed_test_gpu(0x0007_0068, 0x520_0000, 64, false, |g| {
            let mut params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
            g.mem
                .map4k_flags(root, 0x1_0000_0000, 0x4000_0000, false, 0, false, false)
                .expect("record child tables");
            let tracked = g.mem.test_vas_page_count(root).unwrap();
            assert!(tracked > 4);
            let used = g.mem.int_used;

            // Duplicate registration for an already-tracked root must fail with `EINVAL`
            // both normally and under OOM without disturbing the recorded ownership list.
            assert_eq!(g.mem.test_register_vas_pages(root, &[root]), Err(EINVAL));
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(g.mem.test_register_vas_pages(root, &[root]), Err(EINVAL));
            }
            assert_eq!(g.mem.test_tracked_vas_count(), 1);
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked));
            assert_eq!(g.mem.int_used, used);

            // Teardown still reclaims every tracked page with zero PT reads.
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            crate::ga10x_mem::test_reset_pt_counters();
            seed_test_vas_auto(g, 0xc1d0_3011, 0xfade_0011, 0xfade_3011, root, 9211);
            client_free(g, 0xc1d0_3011);
            assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), tracked as u64);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    /// An unmap whose end is not a 64-bit address is refused before it changes anything.
    #[test]
    fn unmap_of_a_range_that_ends_past_the_address_space_is_refused() {
        use crate::ga10x_gsp::EINVAL;
        const VA: u64 = 0x1_0000_0000;
        for v3 in [false, true] {
            with_ram_backed_test_gpu(0x0007_007b, 0x980_0000, 64, v3, |g| {
                let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
                g.mem.map4k(root, VA, 0x2000_0000, false).expect("map 4 KiB");
                let (mapped, used) = (g.mem.probe4k(root, VA), g.mem.int_used);
                assert_ne!(mapped.1 & 1, 0);
                // the end overflows, then already the length in bytes
                for pages in [u64::MAX >> 12, 1 << 52] {
                    assert_eq!(g.mem.unmap4k_range(root, VA, pages), Err(EINVAL), "v3={v3} pages={pages:#x}");
                }
                assert_eq!((g.mem.probe4k(root, VA), g.mem.int_used), (mapped, used));
            });
        }
    }

    /// An unmap whose end cuts through a large page needs a table for the rest of that page. With no room for it, in
    /// the table list (host heap) or in the page-table pool, nothing is unmapped, and the repeated unmap works.
    #[test]
    fn unmap_without_room_for_the_split_at_its_end_leaves_the_range_mapped() {
        const VA: u64 = 0x1_0000_0000;
        // (page size, whole pages before the cut one)
        for (page, whole) in [(0x20_0000u64, 1u64), (0x1_0000, 3)] {
            for heap in [true, false] {
                with_ram_backed_test_gpu(0x0007_0078, 0x8c0_0000, 128, false, |g| {
                    let mut params = [0u8; 0xb8];
                    let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
                    let mapped = page * (whole + 1);
                    let end = VA + mapped - 0x3000;
                    g.mem.map4k_range_vram(root, VA, 0x2000_0000, mapped >> 12, 0).expect("map large pages");
                    // the entries of the large pages: in the PD0, or in the big page table it points to
                    let pd0 = g.mem.test_find_pd0(root, VA).expect("PD0");
                    let (table, step) = match page {
                        0x20_0000 => (pd0, 16),
                        _ => (g.mem.pde_target(g.mem.rd64(pd0)).expect("big page table"), 8),
                    };
                    let entries = |g: &Ga10xGpu| [0, 1, 2, 3].map(|i| g.mem.rd64(table + i * step));
                    let before = entries(g);
                    assert!(before[..=whole as usize].iter().all(|e| e & 1 != 0), "mapped with large pages");

                    // Other 2 MiB slots use up the list's capacity, or the pool itself.
                    let mut other = VA + 0x1000_0000;
                    let mut full = Vec::new();
                    if heap {
                        while g.mem.test_vas_page_count(root) != g.mem.test_vas_page_cap(root) {
                            g.mem.map4k(root, other, 0x2800_0000, false).expect("fill the list");
                            other += 0x20_0000;
                        }
                    } else {
                        full.extend(core::iter::from_fn(|| g.mem.alloc(0x1000, 0x1000)));
                    }
                    let used = g.mem.int_used;
                    let pages = (end - VA) >> 12;
                    {
                        let _oom = heap.then(|| crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0));
                        // No page to unmap inside a large page: nothing to split either.
                        for restore_sparse in [false, true] {
                            assert_eq!(g.mem.unmap4k_range_opt(root, end, 0, restore_sparse), Ok(()));
                        }
                        assert_eq!(g.mem.unmap4k_range(root, VA, pages), Err(ENOMEM));
                    }
                    assert_eq!((entries(g), g.mem.int_used), (before, used), "page {page:#x}, heap {heap}");

                    for p in full {
                        g.mem.free(p, 0x1000);
                    }
                    g.mem.unmap4k_range(root, VA, pages).expect("the repeated unmap");
                    assert_eq!(entries(g), [0; 4]);
                    let pte = |va| g.mem.probe4k(root, va).1;
                    assert_eq!((pte(VA) & 1, pte(end - 0x1000) & 1), (0, 0));
                    for left in 0..3 {
                        let pa = 0x2000_0000 + mapped - 0x3000 + left * 0x1000;
                        assert_eq!((pte(end + left * 0x1000) >> 8) << 12, pa, "the rest of the cut page");
                    }
                    assert!(g.mem.free_tracked_vas_pages(root));
                    assert_eq!(g.mem.int_used, 0);
                });
            }
        }
    }

    #[test]
    fn demote_2m_to_64k_tracking_oom_preserves_2m_leaf_and_releases_big_pt() {
        with_ram_backed_test_gpu(0x0007_0069, 0x540_0000, 128, false, |g| {
            let mut params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
            let va_2m = 0x1_0000_0000u64;
            g.mem
                .map4k_range_vram(root, va_2m, 0x2000_0000, 512, 0)
                .expect("map 2 MiB VRAM leaf");

            // Fill the VAS tracking vector to exact capacity using separate 2 MiB slots so
            // the very next `record_vas_page()` inside `demote_2m_to_64k()` must reallocate.
            for k in 1..64u64 {
                if g.mem.test_vas_page_count(root) == g.mem.test_vas_page_cap(root) {
                    break;
                }
                g.mem
                    .map4k_flags(
                        root,
                        va_2m + k * 0x20_0000,
                        0x2100_0000 + k * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    )
                    .expect("fill tracking capacity");
            }
            let tracked_before = g.mem.test_vas_page_count(root).unwrap();
            assert_eq!(
                Some(tracked_before),
                g.mem.test_vas_page_cap(root),
                "tracking list must be at exact capacity before OOM injection"
            );

            let pd0 = g.mem.test_find_pd0(root, va_2m).expect("pd0 for 2 MiB leaf");
            let slot_off = ((va_2m >> 21) & 0xff) * 16;
            let leaf_before = g.mem.rd64(pd0 + slot_off);
            assert_ne!(leaf_before & 1, 0, "expected valid 2 MiB leaf PTE before demotion");
            let used_before = g.mem.int_used;
            crate::ga10x_mem::test_reset_pt_counters();

            // Inject host-heap OOM: `demote_2m_to_64k()` allocates & initializes the Big-PT,
            // hits `ENOMEM` when recording it, releases the temp Big-PT, and leaves the
            // original 2 MiB leaf PTE and ownership list completely intact.
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(
                    g.mem.map4k_range_vram(root, va_2m + 0x2_0000, 0x2500_0000, 16, 0),
                    Err(ENOMEM)
                );
            }
            assert_eq!(
                g.mem.rd64(pd0 + slot_off),
                leaf_before,
                "tracking OOM in demote_2m_to_64k must preserve the original 2 MiB leaf PTE"
            );
            assert_eq!(
                g.mem.int_used, used_before,
                "temporary Big-PT must be freed on tracking OOM"
            );
            assert_eq!(crate::ga10x_mem::test_free_calls(), 1);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked_before));

            // Retrying without OOM succeeds, links the Big-PT, and tears down cleanly.
            g.mem
                .map4k_range_vram(root, va_2m + 0x2_0000, 0x2500_0000, 16, 0)
                .expect("retry demote_2m_to_64k after OOM");
            let pde_after = g.mem.rd64(pd0 + slot_off);
            assert_ne!(pde_after, leaf_before);
            assert_eq!(pde_after & 1, 0, "demoted PD0 slot must now hold a Big-PT PDE");
            assert_ne!((pde_after >> 1) & 3, 0, "demoted PD0 slot must have valid PDE aperture");
            assert_eq!(g.mem.test_vas_page_count(root), Some(tracked_before + 1));

            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            crate::ga10x_mem::test_reset_pt_counters();
            seed_test_vas_auto(g, 0xc1d0_3012, 0xfade_0012, 0xfade_3012, root, 9212);
            client_free(g, 0xc1d0_3012);
            assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
            assert_eq!(crate::ga10x_mem::test_free_calls(), (tracked_before + 1) as u64);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.int_used, 0);
            assert_eq!(g.mem.test_tracked_vas_count(), 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    /// Regression test for batched `unmap_ctx_bufs()`:
    /// - Non-page-multiple lengths and unaligned VA starts unmap all covering 4 KiB pages.
    /// - Large-leaf (2 MiB) partial-unmap demotion failure (`ENOMEM`) propagates `false` instead
    ///   of reporting success, while still issuing TLB invalidation.
    /// - Partial-range failure across multiple buffers returns `false`, still invalidates TLB for
    ///   the sibling buffers whose PTEs were cleared, and leaves backing unreclaimed when callers
    ///   gate reclamation on `unmap_ctx_bufs()`.
    #[test]
    fn unmap_ctx_bufs_handles_unaligned_lengths_and_propagates_demotion_and_partial_failures() {
        with_ram_backed_test_gpu(0x0007_0067, 0x600_0000, 64, false, |g| {
            let mut params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");

            // 1. Unaligned VA start + non-page-multiple lengths clear exact covering pages.
            let va_base = 0x1_0000_0000u64;
            for i in 0..5u64 {
                g.mem
                    .map4k_flags(
                        root,
                        va_base + i * 0x1000,
                        0x5000_0000 + i * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    )
                    .expect("map 4 KiB page");
            }
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            assert!(unmap_ctx_bufs(
                g,
                root,
                &[va_base + 0x800, va_base + 0x3000],
                &[0x1000, 0x1500],
                root,
            ));
            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            // Pages 0..2 covered by (va+0x800, 0x1000); page 2 untouched; pages 3..5 covered
            // by (va+0x3000, 0x1500).
            assert_eq!(g.mem.probe4k(root, va_base).1 & 1, 0);
            assert_eq!(g.mem.probe4k(root, va_base + 0x1000).1 & 1, 0);
            assert_ne!(g.mem.probe4k(root, va_base + 0x2000).1 & 1, 0);
            assert_eq!(g.mem.probe4k(root, va_base + 0x3000).1 & 1, 0);
            assert_eq!(g.mem.probe4k(root, va_base + 0x4000).1 & 1, 0);

            // 2. Map a 2 MiB huge page + two flanking 4 KiB pages, then exhaust pool so
            //    `demote_2m_to_4k` fails with `ENOMEM`.
            let va_2m = 0x1_0020_0000u64;
            let va_pre = va_base + 0x6000;
            let va_post = va_base + 0x7000;
            g.mem
                .map4k_range_vram(root, va_2m, 0x5200_0000, 512, 0)
                .expect("map 2 MiB leaf");
            g.mem
                .map4k_flags(root, va_pre, 0x5100_0000, false, 0, false, false)
                .expect("map pre 4 KiB page");
            g.mem
                .map4k_flags(root, va_post, 0x5100_1000, false, 0, false, false)
                .expect("map post 4 KiB page");
            let mut filler = Vec::new();
            while let Some(p) = g.mem.alloc(0x1000, 0x1000) {
                filler.push(p);
            }
            assert!(g.mem.alloc(0x1000, 0x1000).is_none());

            // 2a. Standalone 2 MiB partial unmap failure must return false AND still flush TLB.
            let read_2m_leaf = |mem: &crate::ga10x_mem::Ga10xMem, root: u64, va: u64| -> u64 {
                let pd2 = mem.pde_target(mem.rd64(root + ((va >> 47) & 3) * 8)).unwrap();
                let pd1 = mem.pde_target(mem.rd64(pd2 + ((va >> 38) & 0x1ff) * 8)).unwrap();
                let pd0 = mem.pde_target(mem.rd64(pd1 + ((va >> 29) & 0x1ff) * 8)).unwrap();
                mem.rd64(pd0 + ((va >> 21) & 0xff) * 16)
            };
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            assert!(
                !unmap_ctx_bufs(g, root, &[va_2m], &[0x1000], root),
                "2 MiB demotion ENOMEM must not be reported as successful unmap"
            );
            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            assert_ne!(
                read_2m_leaf(&g.mem, root, va_2m) & 1,
                0,
                "failed 2 MiB demotion leaves 2 MiB PTE intact"
            );

            // 2b. Partial-range failure: buffer 0 and buffer 2 succeed while buffer 1 fails
            //     demotion -> must return false AND invalidate TLB for buffers 0 & 2.
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            assert!(
                !unmap_ctx_bufs(
                    g,
                    root,
                    &[va_pre, va_2m, va_post],
                    &[0x1000, 0x1000, 0x1000],
                    root,
                ),
                "partial-range failure must return false"
            );
            assert_eq!(
                TEST_TLB_INVAL_CALLS.with(|c| c.get()),
                1,
                "TLB must still be invalidated for buffers already unmapped"
            );
            assert_eq!(g.mem.probe4k(root, va_pre).1 & 1, 0);
            assert_ne!(read_2m_leaf(&g.mem, root, va_2m) & 1, 0);
            assert_eq!(g.mem.probe4k(root, va_post).1 & 1, 0);

            // Release filler + verify failed TLB invalidation after successful PTE clearing
            // causes `unmap_ctx_bufs` to return `false` and caller (`tsg_release`) to retain
            // context backing instead of freeing it.
            for p in filler {
                g.mem.free(p, 0x1000);
            }
            let ctx_backing = g.mem.alloc(0x1000, 0x1000).expect("ctx backing");
            let va_tlb_fail = va_base + 0x8000;
            g.mem
                .map4k_flags(root, va_tlb_fail, ctx_backing, false, 0, false, false)
                .expect("map ctx backing");
            g.objs.tsg[0].client = 0xc1d0_4001;
            g.objs.tsg[0].handle = 0xdead_4001;
            g.objs.tsg[0].ctx_promoted = true;
            g.objs.tsg[0].ctx[0] = ctx_backing;
            g.objs.tsg[0].ctx_size[0] = 0x1000;
            g.objs.tsg[0].ctx_map_root = root;
            g.objs.tsg[0].ctx_map_va[0] = va_tlb_fail;
            g.objs.tsg[0].ctx_map_len[0] = 0x1000;
            g.objs.note_tsg_used(0);
            let used_before_tsg_rel = g.mem.int_used;
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            tsg_release(g, 0);
            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            assert_eq!(
                g.mem.probe4k(root, va_tlb_fail).1 & 1,
                0,
                "PTE must be cleared before failed TLB invalidation"
            );
            assert_eq!(
                g.mem.int_used, used_before_tsg_rel,
                "failed TLB invalidation must prevent caller from freeing context backing"
            );
            // No VA-space entry holds this test's root, so the backing is recorded until the stop drains it.
            assert!(g.objs.unretired_gr_backing.iter().any(|e| e.pages[0] == ctx_backing));
            {
                let _regs = TestGspRegsGuard::enable();
                g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
                drain_unretired_gr_backing_for_root(g, 0);
            }

            assert!(g.mem.free_tracked_vas_pages(root));
            assert_eq!(g.mem.int_used, 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });

        // 3. MMU v3 (`V3RootTables`) `unmap_ctx_bufs()` coverage: unaligned VA +
        //    non-page-multiple lengths succeed on valid TLB flush and report failure on
        //    failed TLB invalidation, with tracked v3 teardown reclaiming all tables.
        with_ram_backed_test_gpu(0x0007_006b, 0x600_0000, 64, true, |g| {
            let mut params = [0u8; 0xb8];
            let root_v3 = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes v3");
            let v3_va = 0x1_0000_0000u64;
            for i in 0..4u64 {
                g.mem
                    .map4k_flags(
                        root_v3,
                        v3_va + i * 0x1000,
                        0x5500_0000 + i * 0x1000,
                        false,
                        0,
                        false,
                        false,
                    )
                    .expect("map v3 4 KiB page");
            }
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            assert!(unmap_ctx_bufs(
                g,
                root_v3,
                &[v3_va + 0x400],
                &[0x1000],
                root_v3,
            ));
            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            assert_eq!(g.mem.probe4k(root_v3, v3_va).1 & 1, 0);
            assert_eq!(g.mem.probe4k(root_v3, v3_va + 0x1000).1 & 1, 0);
            assert_ne!(g.mem.probe4k(root_v3, v3_va + 0x2000).1 & 1, 0);

            // Failed TLB invalidation on v3 after PTE clearing returns false.
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
            assert!(!unmap_ctx_bufs(
                g,
                root_v3,
                &[v3_va + 0x2000],
                &[0x1500],
                root_v3,
            ));
            assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
            assert_eq!(g.mem.probe4k(root_v3, v3_va + 0x2000).1 & 1, 0);
            assert_eq!(g.mem.probe4k(root_v3, v3_va + 0x3000).1 & 1, 0);

            crate::ga10x_mem::test_reset_pt_counters();
            assert!(g.mem.free_tracked_vas_pages(root_v3));
            assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
            assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
            assert_eq!(g.mem.int_used, 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    unsafe extern "C" {
        fn fixture_gsp_regs(on: bool);
    }

    pub(crate) struct TestGspRegsGuard;

    impl TestGspRegsGuard {
        pub(crate) fn enable() -> Self {
            // SAFETY: enables test-only zero-filled GSP register fixture for XAL UFLUSH reads.
            unsafe { fixture_gsp_regs(true) };
            Self
        }
    }

    impl Drop for TestGspRegsGuard {
        fn drop(&mut self) {
            // SAFETY: toggles test-only register fixture state back off on unwind or exit.
            unsafe { fixture_gsp_regs(false) };
        }
    }

    #[test]
    fn unreclaimed_gr_rollback_retains_backing_blocks_retry_and_reclaims_on_tsg_release() {
        with_ram_backed_test_gpu(0x0007_0067, 0x800_0000, 128, false, |g| {
            g.golden_done = true;
            g.golden_held.held = false;
            g.gr_global_init = true;
            g.gr_size[0] = 0x1000;
            g.gr_size[9] = 0x1000;
            g.gr_size[0x10] = 0x1000;
            let ctx = g.ctx_sizes();
            let ctx_pages = (ctx[0] + ctx[1] + ctx[2]).div_ceil(0x1000) as usize;
            let mut vas_params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut vas_params).expect("vas_server_pdes");
            let client = 0xc1d0_5001u32;
            let vas_h = 0x5001_0001u32;
            let tsg_h = 0x5001_0002u32;
            let ch_h = 0x5001_0003u32;
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);
            g.objs.tsg[0].client = client;
            g.objs.tsg[0].handle = tsg_h;
            g.objs.tsg[0].vas = vas_h;
            g.objs.note_tsg_used(0);
            g.objs.chan[0].client = client;
            g.objs.chan[0].handle = ch_h;
            g.objs.chan[0].tsg = tsg_h;
            g.objs.chan[0].vas = vas_h;
            g.objs.note_chan_used(0);

            // Leave exact pages for the 3 context buffers + 4 page-table levels (PD2/PD1/PD0/PT)
            // for buffer 0 so buffer 0 maps and buffer 1's `map_ctx_buf` fails with ENOMEM.
            let mut filler = Vec::new();
            while let Some(p) = g.mem.alloc(0x1000, 0x1000) {
                filler.push(p);
            }
            let budget = ctx_pages + 4;
            assert!(filler.len() >= budget, "test pool must fit ctx + 4 PT pages");
            for _ in 0..budget {
                let p = filler.pop().unwrap();
                g.mem.free(p, 0x1000);
            }

            // 0) Pre-reservation OOM BEFORE any page-table mutation fails cleanly with ENOMEM
            //    and releases all 3 context buffers immediately.
            let mut gr_params = [0u8; 0x20];
            let used_before_pre_oom = g.mem.int_used;
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                let err_oom = gr_object_alloc(
                    g,
                    client,
                    0x5001_0004,
                    ch_h,
                    0x5001_0005,
                    0xc797,
                    &mut gr_params,
                );
                assert_eq!(err_oom, Err(ENOMEM));
            }
            assert_eq!(g.mem.int_used, used_before_pre_oom);
            assert_eq!(g.objs.tsg[0].ctx_map_root, 0);

            // Fail rollback TLB invalidation so `release_gr_backing` cannot release the 3 buffers.
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            let err1 = gr_object_alloc(g, client, 0x5001_0004, ch_h, 0x5001_0005, 0xc797, &mut gr_params);
            assert_eq!(err1, Err(ENOMEM));
            assert_ne!(g.objs.tsg[0].ctx[0], 0, "unreclaimed rollback backing must be recorded on TSG");
            assert_ne!(g.objs.tsg[0].ctx[1], 0);
            assert_ne!(g.objs.tsg[0].ctx[2], 0);
            assert_eq!(g.objs.tsg[0].ctx_map_root, root);
            assert_ne!(g.objs.tsg[0].ctx_map_va[0], 0);

            // Restore pool capacity and verify a second attempt returns EBUSY instead of
            // allocating a fresh set of buffers.
            for p in filler {
                g.mem.free(p, 0x1000);
            }
            let used_after_fail = g.mem.int_used;
            let err2 = gr_object_alloc(g, client, 0x5001_0004, ch_h, 0x5001_0006, 0xc797, &mut gr_params);
            assert_eq!(err2, Err(EBUSY));
            assert_eq!(g.mem.int_used, used_after_fail, "EBUSY retry must not allocate fresh backing");

            // Keep TLB invalidation failing across `tsg_release` and `vas_release`:
            // 1) Because `gr_object_alloc` pre-reserved `unretired_gr_backing`, `tsg_release`
            //    succeeds even under forced heap OOM (`FailAfterGuard::fail_after(0)`), clears
            //    the TSG slot (single-shot method-buffer cleanup), and transfers ownership.
            // 2) `vas_release` quarantines `root` and keeps both VAS tables and GR backing intact.
            // 3) Once TLB invalidation recovers, `retry_unretired_vas` retires `root`, reclaims
            //    all 3 GR backing buffers before `root` can be reused, and frees all VAS tables.
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                tsg_release(g, 0);
            }
            assert_eq!(g.objs.tsg[0].handle, 0);
            assert_eq!(g.objs.free_tsg_slot(), Some(0));
            assert_eq!(
                g.mem.int_used, used_after_fail,
                "failed tsg_release must keep GR backing reserved until VAS retirement"
            );
            assert!(
                g.objs.unretired_gr_backing.iter().any(|e| e.root == root),
                "unreclaimed GR backing must transfer to unretired_gr_backing tied to root"
            );
            assert!(!vas_release(g, 0), "vas_release must quarantine root while TLB fails");
            assert_eq!(
                g.mem.int_used, used_after_fail,
                "quarantined VAS must keep both page tables and GR backing reserved"
            );
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            assert_eq!(retry_unretired_vas(g, root, 0), Some(true));
            assert!(g.objs.unretired_gr_backing.is_empty());
            assert_eq!(g.mem.int_used, 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    #[test]
    fn unreclaimed_gr_backing_waits_for_a_live_or_retained_vas_root() {
        for (gpu, retained, oom) in [
            (0x0007_0068, false, true),
            (0x0007_006c, false, false),
            (0x0007_006d, true, true),
            (0x0007_006e, true, false),
        ] {
            unreclaimed_gr_backing_waits_for_vas_root(gpu, retained, oom);
        }
    }

    /// The GR backing of a root that `keep_kernel_vas` took out of the tables: retiring another root leaves it
    /// alone, and the stop frees it, also when it could only stay on the dead TSG slot.
    #[test]
    fn unreclaimed_gr_backing_of_a_kept_root_is_freed_at_stop() {
        for (gpu, oom) in [(0x0007_006f, false), (0x0007_0070, true)] {
            with_ram_backed_test_gpu(gpu, 0x840_0000, 128, false, |g| {
                let _regs = TestGspRegsGuard::enable();
                g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
                let client = 0xc1d0_5003u32;
                let (kept_vas, other_vas) = (0x5003_0001u32, 0x5003_0003u32);
                let mut params = [0u8; 0xb8];
                let root = g.mem.vas_server_pdes(&mut params).expect("kept root");
                let other = g.mem.vas_server_pdes(&mut params).expect("other root");
                seed_test_vas(g, 0, client, 0, kept_vas, root, 0);
                seed_test_vas(g, 1, client, 0, other_vas, other, 0);
                let backing = seed_tsg_with_gr_backing(g, client, 0x5003_0002, kept_vas, root);

                keep_kernel_vas(g, client, kept_vas);
                assert!(!vas_root_held(g, root) && !is_vas_space_unretired(g, root, 0));
                let used = g.mem.int_used;
                TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
                {
                    let _oom = oom.then(|| crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0));
                    tsg_release(g, 0);
                }
                assert_eq!(g.objs.unretired_gr_backing.iter().any(|e| e.pages[0] == backing), !oom);
                assert_eq!(g.objs.tsg[0].ctx[0], if oom { backing } else { 0 });
                assert_eq!(g.mem.int_used, used);

                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                assert!(release_kernel_vas(g, client, other_vas));
                let kept_tables = g.mem.test_vas_page_count(root).unwrap() as u64 * 0x1000;
                assert_eq!(g.mem.int_used, kept_tables + 0x1000, "the kept root's tables and its backing");

                release_all(g);
                assert!(g.objs.unretired_gr_backing.is_empty());
                assert_eq!((g.objs.tsg[0].ctx[0], g.objs.tsg_end), (0, 0));
                assert_eq!(g.mem.int_used, kept_tables, "only the kept root's tables go with `mem.fini`");
                assert!(g.mem.free_tracked_vas_pages(root));
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }

    /// UVM gets a retained channel's own group, subcontext and instance aperture: stock keys channel resources by
    /// runlist and TSG id (`find_va_range`, uvm_user_channel.c:243-263), subcontexts by the same pair (uvm_gpu.c:3547)
    /// and faults by instance address and aperture.
    #[test]
    fn a_retained_channel_carries_its_group_and_instance_aperture() {
        use nv_rs_core::uvm::r620_faults::Aperture;
        const RETAINED: u64 = 0x7711_0002;
        with_ram_backed_test_gpu(0x0007_0092, 0x890_0000, 64, false, |g| {
            let gpu_id = g.gpu_id;
            g.test_report_engine(1);
            g.gr_max_subctx = 64;
            seed_test_group_channel(g, 1, 2, 0x12_3000);
            g.objs.chan[0].chid = 7;
            g.objs.chan[0].in_subctx = true;
            g.objs.chan[0].subctx = 5;
            for (zero_fb, aperture) in [(false, Aperture::Vid), (true, Aperture::Sys)] {
                g.mem.zero_fb = zero_fb;
                let (_, e, gr) = pin_retained_channel(g, RETAINED, gpu_id, 1, 2).unwrap();
                assert!(gr);
                assert_eq!((e.aperture, e.inst_ptr, e.chid), (aperture, 0x12_3000, 7));
                assert_eq!((e.tsg_id, e.in_subctx, e.subctx_id, e.tsg_max_subctx), (3, true, 5, 64));
                unpin_gsp_retained(RETAINED);
            }
            // a channel without a group keeps its instance
            g.objs.chan[0].tsg = 0;
            g.objs.chan[0].engine = 1;
            let (_, e, gr) = pin_retained_channel(g, RETAINED, gpu_id, 1, 2).unwrap();
            assert_eq!((e.aperture, e.inst_ptr, e.tsg_id, e.in_subctx, gr), (Aperture::Sys, 0x12_3000, 0, false, false));
            unpin_gsp_retained(RETAINED);
            g.mem.zero_fb = false;
        });
    }

    /// A channel freed while UVM retains it keeps its instance block and ChID. The Falcon context goes while the VA
    /// space it is mapped in still exists, and the channel no longer holds its closed client's memory.
    #[test]
    fn a_retained_channel_keeps_only_its_instance_after_the_free() {
        const RETAINED: u64 = 0x7711_0003;
        with_ram_backed_test_gpu(0x0007_0093, 0x8a0_0000, 128, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            let gpu_id = g.gpu_id;
            let (client, vas_h) = (0xc1d0_7003u32, 0x7003_0001u32);
            let mut params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut params).expect("root");
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);
            let inst = g.mem.alloc(0x1000, 0x1000).expect("instance");
            let falcon = g.mem.alloc(0x1000, 0x1000).expect("falcon");
            let va = KERNEL_CTX_TSG_VA_BASE;
            g.mem.map4k_flags(root, va, falcon, false, 0, true, false).expect("map falcon");
            seed_test_channel(g, client, 2, 5, 0);
            let ch = &mut g.objs.chan[0];
            (ch.vas, ch.inst, ch.chid, ch.userd_mem) = (vas_h, inst, CHID_MIN as u32, 4);
            (ch.flcn_ctx_pa, ch.flcn_ctx_root, ch.flcn_ctx_va, ch.flcn_ctx_size) = (falcon, root, va, 0x1000);
            ch.uvm_retain_count = 1;
            g.objs.chan_mem_add(client, 4);
            g.objs.chan_mem_add(client, 5);
            g.objs.chid_set(CHID_MIN, true);
            // SAFETY: test-only pin under a gpu id no other test uses.
            *unsafe { &mut *core::ptr::addr_of_mut!(GSP_PINS) }.iter_mut().find(|p| p.0 == 0).unwrap() =
                (RETAINED, gpu_id, 0);
            assert!(has_retained_channel_memory(g, client));

            client_free(g, client);
            assert!(!has_retained_channel_memory(g, client));
            assert_eq!(g.objs.vas_end, 0);
            assert_eq!((g.objs.chan[0].inst, g.mem.int_used), (inst, 0x1000), "only the instance block is left");
            assert_ne!(g.objs.free_chid(CHID_MIN), Some(CHID_MIN));

            unpin_gsp_retained(RETAINED);
            assert_eq!((g.objs.chan_end, g.objs.chan_mem_count, g.mem.int_used), (0, 0, 0));
            assert_eq!(g.objs.free_chid(CHID_MIN), Some(CHID_MIN));
        });
    }

    /// The GPU's session ends while UVM still retains a freed channel: the slot and the pin go with it, and UVM's
    /// late release leaves a retained channel of the next session alone.
    #[test]
    fn session_end_drops_the_uvm_pins_of_its_channels() {
        const RETAINED: u64 = 0x7711_0001;
        with_ram_backed_test_gpu(0x0007_0091, 0x880_0000, 64, false, |g| {
            let gpu_id = g.gpu_id;
            // SAFETY: test-only pins under a gpu id no other test uses.
            let pins = || unsafe { &mut *core::ptr::addr_of_mut!(GSP_PINS) };
            seed_test_channel(g, 1, 2, 0, 0);
            g.objs.chan[0].uvm_retain_count = 1;
            *pins().iter_mut().find(|p| p.0 == 0).unwrap() = (RETAINED, gpu_id, 0);
            chan_release(g, 0);
            assert!(g.objs.chan[0].free_deferred && g.objs.chan[0].handle != 0);

            release_all(g);
            assert_eq!((g.objs.chan[0].handle, g.objs.chan[0].uvm_retain_count), (0, 0));
            assert!(!g.objs.chan[0].free_deferred);
            assert!(pins().iter().all(|p| p.0 != RETAINED));

            seed_test_channel(g, 1, 3, 0, 0);
            g.objs.chan[0].uvm_retain_count = 1;
            unpin_gsp_retained(RETAINED);
            assert_eq!(g.objs.chan[0].uvm_retain_count, 1);
        });
    }

    /// A VA space goes before a channel group whose GR buffers are mapped in it (GSP-RM confirmed the free, at once
    /// or after a quarantine): the group's later release leaves the retired page tables alone. Their pages have
    /// new owners by then.
    #[test]
    fn tsg_outliving_its_vas_does_not_touch_the_retired_page_tables() {
        for (gpu, quarantined) in [(0x0007_0076, false), (0x0007_0077, true)] {
            // The base makes the eighth page, the one of the GR buffer's page table, the first 32 KiB-aligned one.
            with_ram_backed_test_gpu(gpu, 0x880_1000, 64, false, |g| {
                let _regs = TestGspRegsGuard::enable();
                g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
                let client = 0xc1d0_5004u32;
                let (vas_h, tsg_h) = (0x5004_0001u32, 0x5004_0002u32);
                let mut params = [0u8; 0xb8];
                let root = g.mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
                seed_test_vas(g, 0, client, 0, vas_h, root, 0);
                let backing = seed_tsg_with_gr_backing(g, client, tsg_h, vas_h, root);
                let pd0 = g.mem.test_find_pd0(root, KERNEL_CTX_TSG_VA_BASE).expect("PD0");
                let pt = g.mem.pde_target(g.mem.rd64(pd0 + 8)).expect("small page table");

                TEST_TLB_INVAL_OK.with(|c| c.set(Some(!quarantined)));
                obj_free(g, client, vas_h);
                if quarantined {
                    // The tables are still the space's own: the group stays mapped until the root retires.
                    assert_eq!(g.objs.tsg[0].ctx_map_root, root);
                    TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                    assert_eq!(retry_unretired_vas(g, root, 0), Some(true));
                }
                assert_eq!(g.objs.tsg[0].handle, tsg_h);
                assert_eq!((g.objs.tsg[0].ctx[0], g.mem.int_used), (backing, 0x1000), "the group keeps its buffer");

                let reused = g.mem.alloc(0x1000, 0x8000).expect("reuse the page table's page");
                assert_eq!(reused, pt);
                g.mem.wr64(reused, 0x5a5a_5a5a_5a5a_5a5a);
                obj_free(g, client, tsg_h);
                assert_eq!(g.mem.rd64(reused), 0x5a5a_5a5a_5a5a_5a5a, "the page has a new owner");
                assert_eq!((g.objs.tsg_end, g.mem.int_used), (0, 0x1000), "the group's buffer is freed");
                g.mem.free(reused, 0x1000);
                assert!(g.objs.unretired_gr_backing.is_empty());
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }

    /// Allocates a video object on the new channel `i` of `client` in the VA space `vas`, so `media_object_alloc` maps
    /// a Falcon context buffer. `replies`: GSP-RM's to the promotion and to the object.
    fn alloc_video_object(
        g: &mut Ga10xGpu, i: u32, client: u32, vas: u32, replies: &[(u32, &[u8])],
    ) -> Result<u32, i32> {
        alloc_video_object_sent(g, i, client, vas, replies).0
    }

    /// [`alloc_video_object`], and the promotion it sent.
    fn alloc_video_object_sent(
        g: &mut Ga10xGpu, i: u32, client: u32, vas: u32, replies: &[(u32, &[u8])],
    ) -> (Result<u32, i32>, Vec<u8>) {
        seed_falcon(g);
        g.objs.test_seed_chan(i as usize, client, 9, 0x100 + i, i);
        g.objs.test_seed_chan_engine(i as usize, 0x1b, 0);
        g.objs.chan[i as usize].vas = vas;
        crate::ga10x_gsp::with_test_rm_replies(replies, |gsp| {
            let idle = g.test_swap_gsp(gsp);
            let result = media_object_alloc(g, client, 7, 0x100 + i, 6, 0xc5b7, &mut []);
            g.test_swap_gsp(idle);
            (result, gsp.test_cmdq_payload(0, nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES + 0x230))
        })
    }

    const VIDEO_OBJECT_OK: [(u32, &[u8]); 2] = [
        (fw::function::GSP_RM_CONTROL, &[0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES]),
        (fw::function::GSP_RM_ALLOC, &[0; nv_rs_core::gpu::gsp_rpc::RM_ALLOC_HEADER_BYTES]),
    ];

    /// Video channels outlive the handle of the VA space their Falcon context buffers are mapped in, while another
    /// client's duplicate holds its root; the handle may name another space by then. Their release takes the mappings
    /// out of that root, also when a promotion is repeated in between. Buffers the TLB may still hold wait for the
    /// root, also when the kernel heap is exhausted.
    #[test]
    fn falcon_contexts_are_unmapped_in_the_root_they_are_mapped_in() {
        // one more than the first allocation of the list holds
        const CHANNELS: u32 = 9;
        let mut timeout = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        let status = nv_rs_core::rmapi::status::TIMEOUT.0;
        fw::wr32(&mut timeout, 12, status).unwrap();
        for (gpu, handle_reused) in [(0x0007_007c, false), (0x0007_007d, true)] {
            with_ram_backed_test_gpu(gpu, 0x8c0_0000, 64, false, |g| {
                let _regs = TestGspRegsGuard::enable();
                g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                let (client, other, vas_h) = (0xc1d0_5007u32, 0xc1d0_5008u32, 0x5007_0001u32);
                let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
                seed_test_vas(g, 0, client, 0, vas_h, root, 0);
                seed_test_vas(g, 1, other, 0, vas_h, root, 0);
                let unconfirmed = alloc_video_object(g, 0, client, vas_h, &[(fw::function::GSP_RM_CONTROL, &timeout)]);
                assert_eq!(unconfirmed, Ok(status));
                for i in 1..CHANNELS {
                    assert_eq!(alloc_video_object(g, i, client, vas_h, &VIDEO_OBJECT_OK), Ok(0));
                }
                let mapped: Vec<u64> = g.objs.active_channels().iter().map(|c| c.flcn_ctx_va).collect();
                assert!(mapped.iter().all(|&va| g.mem.probe4k(root, va).1 & 1 != 0));

                assert!(vas_release(g, 0));
                if handle_reused {
                    let new = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("new root");
                    seed_test_vas(g, 0, client, 0, vas_h, new, 0);
                }
                assert_eq!(alloc_video_object(g, 0, client, vas_h, &VIDEO_OBJECT_OK), Ok(0));
                let used = g.mem.int_used;
                TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
                {
                    let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                    for i in 0..CHANNELS {
                        chan_release(g, i as usize);
                    }
                }
                assert!(mapped.iter().all(|&va| g.mem.probe4k(root, va).1 == 0), "still mapped in the shared space");
                assert_eq!((g.objs.chan_end, g.mem.int_used), (0, used), "the TLB may still hold the buffers");

                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                client_free(g, client);
                client_free(g, other);
                assert_eq!(g.mem.int_used, 0, "the buffers went with their root");
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }

    /// The root a video channel's Falcon context buffer is mapped in retires before the channel is freed. The channel
    /// keeps the buffer until then. Its release leaves the VA space alone that got the root's page meanwhile. A channel
    /// in another VA space keeps its mapping.
    #[test]
    fn a_video_channel_outliving_its_vas_does_not_touch_the_next_space_at_its_root() {
        with_ram_backed_test_gpu(0x0007_007e, 0x8d0_0000, 64, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            let (client, vas_h) = (0xc1d0_5009u32, 0x5009_0001u32);
            let other_root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
            seed_test_vas(g, 1, client, 0, vas_h + 1, other_root, 0);
            assert_eq!(alloc_video_object(g, 1, client, vas_h + 1, &VIDEO_OBJECT_OK), Ok(0));
            let (other, other_va) = (g.mem.int_used, g.objs.chan[1].flcn_ctx_va);
            let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);
            assert_eq!(alloc_video_object(g, 0, client, vas_h, &VIDEO_OBJECT_OK), Ok(0));
            let (buffer, va) = (g.objs.chan[0].flcn_ctx_pa, g.objs.chan[0].flcn_ctx_va);

            obj_free(g, client, vas_h);
            let left = g.mem.int_used - other;
            assert_eq!((g.objs.chan[0].flcn_ctx_pa, left), (buffer, 0x1000), "the channel keeps its buffer");
            assert_eq!(g.objs.chan[1].flcn_ctx_root, other_root, "the other VA space is still there");
            assert_eq!(g.mem.vas_server_pdes(&mut [0u8; 0xb8]), Ok(root), "the next space reuses the root's page");
            g.mem.map4k(root, va, 0x5000_0000, false).expect("map in the next space");
            let (pte, used) = (g.mem.probe4k(root, va).1, g.mem.int_used);
            assert_ne!(pte & 1, 0);
            chan_release(g, 0);
            assert_eq!(g.mem.probe4k(root, va).1, pte, "the tables have a new owner");
            assert_eq!(g.mem.int_used, used - 0x1000, "the buffer is freed");
            assert_ne!(g.mem.probe4k(other_root, other_va).1 & 1, 0);
            chan_release(g, 1);
            assert_eq!(g.mem.probe4k(other_root, other_va).1 & 1, 0, "unmapped in its own space");
        });
    }

    /// A promotion without an answer is repeated as it was sent, with the buffer's GPU VA, also when the root has
    /// retired since. The physical form is for externally owned VA spaces only (`_kflcnPromoteContext`, 580.178.04
    /// `kernel_falcon.c:218`).
    #[test]
    fn a_falcon_promotion_is_repeated_unchanged_after_its_root_retired() {
        const H: usize = nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES;
        let mut timeout = [0; H];
        let status = nv_rs_core::rmapi::status::TIMEOUT.0;
        fw::wr32(&mut timeout, 12, status).unwrap();
        with_ram_backed_test_gpu(0x0007_0081, 0x900_0000, 64, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            let (client, vas_h) = (0xc1d0_500bu32, 0x500b_0001u32);
            let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);
            let (first, sent) =
                alloc_video_object_sent(g, 0, client, vas_h, &[(fw::function::GSP_RM_CONTROL, &timeout)]);
            assert_eq!(first, Ok(status));
            assert_ne!(g.objs.chan[0].flcn_ctx_va, 0);
            assert_eq!(fw::rd64(&sent, H + 0x18).unwrap(), g.objs.chan[0].flcn_ctx_va);
            assert_eq!(fw::rd32(&sent, H + 0x28).unwrap(), 0, "no physical entry");

            obj_free(g, client, vas_h);
            assert_eq!(g.objs.chan[0].flcn_ctx_root, 0, "the root has retired");
            let (again, repeated) = alloc_video_object_sent(g, 0, client, vas_h, &VIDEO_OBJECT_OK);
            assert_eq!(again, Ok(0));
            assert!(repeated == sent, "the same request");
            chan_release(g, 0);
            assert_eq!(g.mem.int_used, 0, "the buffer is freed, with nothing left to unmap");
        });
    }

    /// A Falcon context buffer whose page tables do not fit is given back, and so is one whose promotion GSP-RM
    /// refuses. When the TLB may still hold it, it waits for its root; without room to record it, nothing is mapped.
    #[test]
    fn a_falcon_context_whose_rollback_fails_waits_for_its_root() {
        let mut rejected = [0; nv_rs_core::gpu::gsp_rpc::RM_CONTROL_HEADER_BYTES];
        fw::wr32(&mut rejected, 12, ST_INVALID_STATE).unwrap();
        let rejected: [(u32, &[u8]); 1] = [(fw::function::GSP_RM_CONTROL, &rejected)];
        with_ram_backed_test_gpu(0x0007_007f, 0x8e0_0000, 64, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            let (client, vas_h) = (0xc1d0_500au32, 0x500a_0001u32);
            let root = g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes");
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);
            let used = g.mem.int_used;
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                assert_eq!(alloc_video_object(g, 0, client, vas_h, &[]), Err(ENOMEM));
            }
            assert_eq!(g.mem.int_used, used);

            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            let filler = g.mem.int_free() - 0x2000;
            let taken = g.mem.alloc(filler, 0x1000).expect("all but two pages");
            let full = g.mem.int_used;
            assert_eq!(alloc_video_object(g, 0, client, vas_h, &[]), Err(ENOMEM));
            assert!(g.mem.int_used <= full + 0x1000, "at most a table stays, not the buffer");
            g.mem.free(taken, filler);

            assert_eq!(alloc_video_object(g, 0, client, vas_h, &rejected), Ok(ST_INVALID_STATE));
            let tables = g.mem.int_used;
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            assert_eq!(alloc_video_object(g, 0, client, vas_h, &rejected), Ok(ST_INVALID_STATE));
            assert_eq!((g.objs.chan[0].flcn_ctx_pa, g.mem.int_used), (0, tables + 0x1000));
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            client_free(g, client);
            assert_eq!(g.mem.int_used, 0);
        });
    }

    /// A context buffer that fills a 2 MiB slot leaves its page table empty. The unmap frees the table once FB is
    /// flushed and the TLB has dropped it, else the next successful one does. An invalidation of every VA space
    /// (root 0) frees the emptied tables of all of them, that of one space only its own.
    #[test]
    fn a_context_buffer_unmap_frees_the_tables_it_empties_once_invalidated() {
        const VA: u64 = 0x1_0020_0000;
        const LEN: u64 = 2 << 20;
        with_ram_backed_test_gpu(0x0007_0080, 0x8f0_0000, 64, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            let roots = [(); 2].map(|()| g.mem.vas_server_pdes(&mut [0u8; 0xb8]).expect("vas_server_pdes"));
            for root in roots {
                for off in (0..2 * LEN).step_by(0x1000) {
                    g.mem.map4k(root, VA + off, 0x5000_0000 + off, false).expect("map 4 KiB page");
                }
            }
            let used = g.mem.int_used;
            let detached = |g: &Ga10xGpu| roots.map(|root| g.mem.test_detached_count(root).unwrap());

            // The FB flush fails: this transport takes no GSP-RM control.
            g.mem.flush_mode = fw::SysmembarFlush::GspControl;
            assert!(!unmap_ctx_bufs(g, roots[0], &[VA], &[LEN], roots[0]));
            assert_eq!((detached(g), g.mem.int_used), ([1, 0], used));
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;
            assert!(unmap_ctx_bufs(g, roots[1], &[VA], &[LEN], roots[1]));
            assert_eq!((detached(g), g.mem.int_used), ([1, 0], used - 0x1000));
            assert!(unmap_ctx_bufs(g, roots[1], &[VA + LEN], &[LEN], 0));
            assert_eq!((detached(g), g.mem.int_used), ([0, 0], used - 3 * 0x1000));
        });
    }

    /// Puts a channel group with one mapped page of GR backing into TSG slot 0 and returns the page.
    fn seed_tsg_with_gr_backing(g: &mut Ga10xGpu, client: u32, tsg: u32, vas: u32, root: u64) -> u64 {
        let pa = g.mem.alloc(0x1000, 0x1000).expect("alloc gr buf");
        let va = KERNEL_CTX_TSG_VA_BASE;
        g.mem.map4k_flags(root, va, pa, false, 0, true, false).expect("map gr buf");
        let t = &mut g.objs.tsg[0];
        t.client = client;
        t.handle = tsg;
        t.vas = vas;
        t.ctx_promoted = true;
        t.retain_gr_backing([pa, 0, 0], [0x1000, 0, 0], root, [va, 0, 0], [0x1000, 0, 0]);
        g.objs.note_tsg_used(0);
        pa
    }

    fn unreclaimed_gr_backing_waits_for_vas_root(gpu: u32, retained: bool, oom: bool) {
        with_ram_backed_test_gpu(gpu, 0x800_0000, 128, false, |g| {
            let _regs = TestGspRegsGuard::enable();
            g.mem.flush_mode = fw::SysmembarFlush::XalUflush;

            let mut vas_params = [0u8; 0xb8];
            let root = g.mem.vas_server_pdes(&mut vas_params).expect("vas_server_pdes");
            let client = 0xc1d0_5002u32;
            let vas_h = 0x5002_0001u32;
            seed_test_vas(g, 0, client, 0, vas_h, root, 0);

            seed_tsg_with_gr_backing(g, client, 0x5002_0002, vas_h, root);
            let used_with_backing = g.mem.int_used;

            if retained {
                // GSP-RM did not confirm the free of the VA space: the entry holds the root until it does.
                mark_vas_retained(g, client, vas_h);
                assert_eq!(vas_root(g, client, vas_h), None);
            }

            // `tsg_release` clears handle/mthd single-shot and records the GR backing for `root`. Without
            // pre-reserved `unretired_gr_backing` capacity AND under forced heap OOM it stays on dead TSG
            // slot 0 (blocking reuse) instead. `retire_vas(root)` drains and frees it either way.
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(false)));
            {
                let _oom = oom.then(|| crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0));
                tsg_release(g, 0);
            }
            assert_eq!(g.objs.tsg[0].handle, 0);
            assert_eq!(g.objs.tsg[0].mthd, [0, 0]);
            assert_eq!(g.objs.tsg[0].ctx_map_root, if oom { root } else { 0 });
            assert_eq!(g.objs.free_tsg_slot(), Some(usize::from(oom)));
            assert_eq!(g.objs.unretired_gr_backing.iter().any(|e| e.root == root), !oom);
            assert_eq!(g.mem.int_used, used_with_backing);

            assert!(!vas_release(g, 0), "vas_release must quarantine root while TLB fails");
            TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
            assert_eq!(retry_unretired_vas(g, root, 0), Some(true));
            assert_eq!(g.objs.free_tsg_slot(), Some(0));
            assert_eq!(g.objs.tsg_end, 0);
            assert_eq!(g.mem.int_used, 0);
            assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
        });
    }

    /// Exercises two independently tracked VAS roots alive simultaneously across both MMU v2
    /// and MMU v3:
    /// 1. Interleaves real page-table allocations across both roots at identical VAs.
    /// 2. Retires root A and verifies root B's PTEs, tracked count, and allocation bitmap
    ///    remain completely intact.
    /// 3. Allocates a fresh root C that reuses retired root A's exact physical address and
    ///    inactive `vas_pages` slot, maps the same VA, and verifies `pd0_cache` invalidation
    ///    prevents stale PD0 reuse while root B stays untouched.
    #[test]
    fn two_independent_tracked_vas_roots_isolate_pages_reuse_slots_and_invalidate_pd0_cache() {
        for v3 in [false, true] {
            let gpu_id = if v3 { 0x0007_0071u32 } else { 0x0007_0070u32 };
            let client_a = 0xc1d0_7001u32;
            let client_b = 0xc1d0_7002u32;
            let client_c = 0xc1d0_7003u32;

            with_ram_backed_test_gpu(gpu_id, 0x500_0000, 128, v3, |g| {
                let mut params = [0u8; 0xb8];
                let root_a = g.mem.vas_server_pdes(&mut params).expect("vas A");
                let root_b = g.mem.vas_server_pdes(&mut params).expect("vas B");
                assert_ne!(root_a, root_b);
                assert_eq!(g.mem.test_tracked_vas_count(), 2);
                assert_eq!(g.mem.test_vas_pages_len(), 2);

                // Interleave allocations on both roots at identical VAs (populating PD0 cache).
                let va1 = 0x1_0000_0000u64;
                let va2 = 0x1_2000_0000u64;
                let pa_a1 = 0x2000_0000u64;
                let pa_b1 = 0x3000_0000u64;
                let pa_a2 = 0x2100_0000u64;
                let pa_b2 = 0x3100_0000u64;
                g.mem.map4k_range_vram(root_a, va1, pa_a1, 4, 0).unwrap();
                g.mem.map4k_range_vram(root_b, va1, pa_b1, 4, 0).unwrap();
                g.mem.map4k_range_vram(root_a, va2, pa_a2, 4, 0).unwrap();
                g.mem.map4k_range_vram(root_b, va2, pa_b2, 4, 0).unwrap();

                let pages_a = g.mem.test_vas_page_count(root_a).unwrap();
                let pages_b = g.mem.test_vas_page_count(root_b).unwrap();
                assert_eq!(g.mem.int_used, ((pages_a + pages_b) as u64) * 0x1000);
                let pte_pa = |pte: u64| {
                    if v3 {
                        pte & nv_rs_core::uvm::mmu_v3::PDE_ADDRESS
                    } else {
                        ((pte >> 8) & ((1u64 << 46) - 1)) << 12
                    }
                };
                assert_eq!(pte_pa(g.mem.probe4k(root_a, va1).1), pa_a1);
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va1).1), pa_b1);
                assert_eq!(pte_pa(g.mem.probe4k(root_a, va2).1), pa_a2);
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va2).1), pa_b2);

                seed_test_vas_auto(g, client_a, 0xfa01, 0xfa11, root_a, 9701);
                seed_test_vas_auto(g, client_b, 0xfb01, 0xfb11, root_b, 9702);

                let bitmap_before = g.mem.test_pool_bitmap();
                TEST_TLB_INVAL_OK.with(|c| c.set(Some(true)));
                TEST_TLB_INVAL_CALLS.with(|c| c.set(0));
                crate::ga10x_mem::test_reset_pt_counters();

                // Retire root A: root B's mappings and allocation bits must stay intact.
                client_free(g, client_a);
                assert_eq!(TEST_TLB_INVAL_CALLS.with(|c| c.get()), 1);
                assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
                assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
                assert_eq!(g.mem.test_tracked_vas_count(), 1);
                assert_eq!(g.mem.test_vas_page_count(root_a), None);
                assert_eq!(g.mem.test_vas_page_count(root_b), Some(pages_b));
                assert_eq!(g.mem.int_used, (pages_b as u64) * 0x1000);
                let bitmap_after = g.mem.test_pool_bitmap();
                let remaining_bits: u32 = bitmap_after.iter().map(|w| w.count_ones()).sum();
                assert_eq!(remaining_bits as usize, pages_b);
                for (after, before) in bitmap_after.iter().zip(bitmap_before.iter()) {
                    assert_eq!(after & !before, 0, "retiring A must not set new bitmap bits");
                }
                assert_ne!(g.mem.probe4k(root_b, va1).1 & 1, 0);
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va1).1), pa_b1);
                assert_ne!(g.mem.probe4k(root_b, va2).1 & 1, 0);
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va2).1), pa_b2);

                // Reuse retired root A's exact PA and inactive `vas_pages` slot for root C.
                let root_c = g.mem.vas_server_pdes(&mut params).expect("vas C");
                assert_eq!(
                    root_c, root_a,
                    "v3={v3} first-fit pool should reuse retired root A's physical address"
                );
                assert_eq!(g.mem.test_tracked_vas_count(), 2);
                assert_eq!(
                    g.mem.test_vas_pages_len(),
                    2,
                    "v3={v3} vas_pages must reuse the deactivated slot instead of growing"
                );

                // Map the exact same `va1` on root C to a new PA; `probe4k` walks directly
                // from `root_c` without `pd0_cache`, so any stale PD0 cache hit would fail
                // to populate `root_c`'s fresh directory chain.
                let pa_c1 = 0x4000_0000u64;
                g.mem.map4k_range_vram(root_c, va1, pa_c1, 4, 0).unwrap();
                let pte_c1 = g.mem.probe4k(root_c, va1).1;
                assert_ne!(pte_c1 & 1, 0, "v3={v3} root C mapping must be linked from fresh root");
                assert_eq!(pte_pa(pte_c1), pa_c1);
                assert_eq!(
                    g.mem.probe4k(root_c, va2).1 & 1,
                    0,
                    "v3={v3} unmapped va2 on reused root C must not inherit stale root A tables"
                );
                // Root B remains untouched after root C's reuse and mappings.
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va1).1), pa_b1);
                assert_eq!(pte_pa(g.mem.probe4k(root_b, va2).1), pa_b2);

                // Retire both root B and root C cleanly with zero PT reads and zero leaks.
                seed_test_vas_auto(g, client_c, 0xfc01, 0xfc11, root_c, 9703);
                crate::ga10x_mem::test_reset_pt_counters();
                client_free(g, client_b);
                client_free(g, client_c);
                assert_eq!(crate::ga10x_mem::test_rd64_calls(), 0);
                assert_eq!(crate::ga10x_mem::test_double_free_calls(), 0);
                assert_eq!(g.mem.int_used, 0);
                assert_eq!(g.mem.test_tracked_vas_count(), 0);
                assert!(g.mem.test_pool_bitmap().iter().all(|&w| w == 0));
            });
        }
    }
}
