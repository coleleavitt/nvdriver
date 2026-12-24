//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a 5-level GV100 sysmem
//! GPU page-table walker (`SysmemPageTree`).
use crate::kernel_vec::KernelVec;
use crate::rmapi_node;
#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_node::pci_dma_retained_on_exit as gpu_dma_retained;
use core::ffi::{c_char, c_void};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::rmapi::channel::PageDir;
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::gpu_slots::GpuSlots;
use nv_rs_core::uvm::ioctl::{self, MappingAttributes};
use nv_rs_core::uvm::pde0_split::{self, Pde0Entry, Split2m, Unmap4k, Write2m, Write4k};
use nv_rs_core::uvm::procfs::{self, EntryNames, GpuInfo};
use nv_rs_core::uvm::r620_service::BlockPageMask;
use nv_rs_core::uvm::range_cursor::RangeCursor;
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    Backend, ChannelInfo, ChannelResource, ChannelStop, Environment, ExternalHostMapFailure,
    GpuProperties, HmmSupport, KernelFile, ManagedUnmapReason, ModuleConfig, Protection, QuarantineOutcome,
    RmUserObject, TreeHold, UnmapOutcome, Vma, FILE_CHANNELS, FILE_RANGES,
};
use nv_rs_core::uvm::{mmu_v2, mmu_v3, tools};

unsafe extern "C" {
    /// HMM H3c (`uvm_node.c`): the HMM blocks forget the PTE slots they recorded in the tree `(gpu_id, va_space)`,
    /// under `nv_rs_hmm_lock`, before its tables go or lose their video memory.
    fn nv_rs_uvm_hmm_tree_gone(gpu_id: u32, va_space: u64);
    /// HMM (`uvm_node.c`): the tree `(gpu_id, va_space)` is kept whole from now on, so the HMM blocks mapped in it hold
    /// their pages instead of unmapping them, until [`nv_rs_uvm_hmm_tree_gone`].
    fn nv_rs_uvm_hmm_tree_held(gpu_id: u32, va_space: u64);
    /// HMM (`uvm_node.c`): pages of the tree `(gpu_id, va_space)` in `[start, end]` that the pageable-fault service
    /// mapped are retired, under `nv_rs_hmm_lock`, before a VA range takes the addresses; false when that retirement is
    /// not confirmed (the range is then not created).
    fn nv_rs_uvm_hmm_range_taken(gpu_id: u32, va_space: u64, start: u64, end: u64) -> bool;
    /// HMM (`uvm_node.c`): the tree `(gpu_id, va_space)` lost its video memory: its PTE slots are forgotten, and the
    /// pages they mapped stay held until the GPU's DMA is confirmed stopped (`nv_rs_uvm_hmm_gpu_quiesced`).
    fn nv_rs_uvm_hmm_tree_lost(gpu_id: u32, va_space: u64);
    /// `hmm_adapter.h`: the mutex the HMM invalidation callback holds while it clears PTEs.
    fn nv_rs_hmm_lock();
    fn nv_rs_hmm_unlock();
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev_ptr: *mut c_void);
    fn nv_rs_uvm_alloc_pt_page_for_dev(
        dev_ptr: *mut c_void,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        coherent_out: *mut bool,
    ) -> i32;
    fn nv_rs_uvm_free_pt_page_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
    );
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_dma(gpu_id: u32, cpu_ptr: *mut c_void) -> u64;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_uvm_cached_dma_prefix(
        gpu_id: u32,
        cpu_pages: *const *mut c_void,
        first_dma: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_fault_poll_r620(on: bool);
    fn nv_rs_uvm_fault_poll_r620_abandon();
    fn nv_rs_uvm_schedule_deferred_drain();
    fn nv_rs_uvm_write64_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        offset: u32,
        val: u64,
    );
    fn nv_rs_uvm_write64_batch_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        first_offset: u32,
        vals: *const u64,
        count: u32,
    );
    fn nv_rs_uvm_zero64_batch_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        first_offset: u32,
        count: u32,
    );
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_insert_pages(
        vma: *mut c_void,
        addr: u64,
        cpu_out: *mut *mut c_void,
        count: u32,
    ) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_uvm_cond_resched();
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_dma_single_seg(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dma_base_out: *mut u64,
    ) -> u32;
    fn nv_rs_uvm_pt_location_vid() -> bool;
    fn nv_rs_uvm_eager_budget_bytes() -> u64;
    fn nv_rs_rmapi_os_page_dma_peek_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_node_trylock() -> i32;
    fn nv_rs_rmapi_node_unlock();
    fn nv_rs_uvm_procfs_add_gpu(
        slot: u32,
        id_value: u32,
        gpu_id: u32,
        uuid: *const u8,
        retained: u64,
        names: *const EntryNames,
    ) -> i32;
    fn nv_rs_uvm_procfs_set_retained(slot: u32, count: u64);
    fn nv_rs_uvm_procfs_remove_gpu(slot: u32);
    fn nv_rs_uvm_tools_lock();
    fn nv_rs_uvm_tools_unlock();
    fn nv_rs_uvm_copy_to_user(user: u64, src: *const c_void, len: usize) -> usize;
    fn nv_rs_uvm_copy_from_user(dst: *mut c_void, user: u64, len: usize) -> usize;
}

const MAX_RANGES: usize = FILE_RANGES;
const MAX_CHANNELS: usize = FILE_CHANNELS;
/// Stock `nvidia-uvm` (`uvm_mmap`) imposes no 256 MiB per-mapping cap (#1523).
/// Bound only by `ManagedRange::pages` (`u32`), `eager_pages_admit_now`, and OOM rollback.
const MAX_MANAGED_PAGES: u64 = u32::MAX as u64;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_64K: u64 = mmu_v2::PAGE_64K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    /// Not mapped. The bytes the caller's rollback has to cover: [`PAGE_2M`] when the failed store may have left the
    /// PTE in place ([`SysmemPageTree::write64_batch_live`]), else 0.
    NoMemory(u64),
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

static EMPTY: UvmFile = UvmFile::new();

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

#[derive(Clone, Copy)]
struct PtPage {
    phys: u64,
    cpu: *mut c_void,
    /// For a directory (levels 0-3): the index in `pages` of the table under each of its
    /// [`SysmemPageTree::child_slots`] slots, 0 for none (index 0 is the root, never a child).
    /// Stock's `uvm_page_directory_t::entries[]` (580.178.04 uvm_mmu.h:166-169), allocated
    /// zeroed with the directory as `allocate_directory` does (uvm_mmu.c:513-535). Null for a
    /// page table (level 4): stock keeps no `entries[]` at the PTE depth either (:528-529).
    children: *mut u32,
    /// For PDE0 (`level == 3`): 512-bit bitmap (`[u64; 8]`) of slots whose split published a
    /// 4 KiB table while the second TLB invalidate did not complete. Null for other levels.
    pending_split: *mut u64,
    /// For PDE0 (level 3): optional array of `child_slots(3)` u32 indices for 64 KiB big-page
    /// tables (`pages`), lazily allocated on first 64 KiB mapping so pure 2M/4K/managed trees
    /// pay zero extra allocation and `find_big_child` is a single null check.
    big_children: *mut u32,
    /// For a leaf page table (`level == 4`): 512-bit bitmap (`[u64; 8]`) whose bit `i` is set
    /// whenever entry `i` (`offset = i * 8`) may be non-zero. Maintained fail-closed by
    /// [`SysmemPageTree::write64`], [`SysmemPageTree::write64_batch`], and
    /// [`SysmemPageTree::zero64_batch`] so [`SysmemPageTree::small_chunk_empty`] runs in O(1)
    /// without BAR1 MMIO reads. Null for directories (or if bitmap allocation failed under OOM).
    small_nonzero: *mut u64,
    level: u8,
    coherent: bool,
    /// Not 0: in the GPU's kernel-side video memory (`phys` is its FB address, `cpu` null), stock's default page-table
    /// location ([`mmu_v2::uvm_pt_in_vidmem`]), and the generation of the allocator it came from.
    vid_gen: u32,
}

impl PtPage {
    /// Whether this page table resides in GPU video memory (FB) rather than host system memory.
    /// Single source of truth used by both [`SysmemPageTree::pde`] and [`SysmemPageTree::pde_big`].
    #[inline]
    fn vid(&self) -> bool {
        self.vid_gen != 0
    }

    #[inline]
    fn set_nonzero_bit(&self, idx: usize, nonzero: bool) {
        if self.small_nonzero.is_null() || idx >= 512 {
            return;
        }
        let bit = 1u64 << (idx & 63);
        // SAFETY: `small_nonzero` points to an 8-`u64` (`512`-bit) allocation owned by `self`,
        // `idx < 512` guarantees `idx >> 6 < 8`, and tree writes are serialized by `nv_rs_uvm_lock`.
        unsafe {
            let word = self.small_nonzero.add(idx >> 6);
            if nonzero {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    #[inline]
    fn update_nonzero_batch(&self, first_idx: usize, vals: &[u64], clear_zeros: bool) {
        if self.small_nonzero.is_null() {
            return;
        }
        for (k, &v) in vals.iter().enumerate() {
            let idx = first_idx.saturating_add(k);
            if idx >= 512 {
                break;
            }
            if v != 0 {
                self.set_nonzero_bit(idx, true);
            } else if clear_zeros {
                self.set_nonzero_bit(idx, false);
            }
        }
    }

    #[inline]
    fn clear_nonzero_range(&self, start: usize, count: usize) {
        if self.small_nonzero.is_null() || count == 0 || start >= 512 {
            return;
        }
        let end = start.saturating_add(count).min(512);
        let mut idx = start;
        while idx < end {
            let w = idx >> 6;
            let bit_off = idx & 63;
            let take = (64 - bit_off).min(end - idx);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit_off
            };
            // SAFETY: `small_nonzero` points to an 8-`u64` allocation owned by `self`,
            // `idx < end <= 512` guarantees `w = idx >> 6 < 8`, and tree writes are serialized
            // by `nv_rs_uvm_lock`.
            unsafe { *self.small_nonzero.add(w) &= !mask };
            idx += take;
        }
    }
}

#[inline]
fn alloc_bitmap_512() -> *mut u64 {
    // SAFETY: `nv_rs_uvm_kvzalloc` returns a zeroed 64-byte (`[u64; 8]`) allocation aligned for
    // `u64`, or null on OOM; callers release it with `free_children` (`nv_rs_uvm_kvfree`).
    unsafe { nv_rs_uvm_kvzalloc(8 * mem::size_of::<u64>()) }.cast::<u64>()
}

/// Failure reason for a pre-unmap / pre-replace boundary split or small-table preparation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPrepErr {
    NoMemory,
    TlbTimeout,
}

/// True while an entry that holds the RM API node's lock runs ([`with_rmapi_lock`]: ioctl, fault service, file
/// release, the deferred drain, module cleanup), under `nv_rs_uvm_lock`. Only then is GA10x state read: a table comes
/// from or goes back to the kernel-side video memory, whose allocator that lock guards, and a write checks the
/// allocator's generation. `.mmap` and `vm_ops->close` hold only `nv_rs_uvm_lock` (mmap_lock -> uvm order): their new
/// tables are in system memory and they write video memory tables through the tree's [`VidArea::window`] alone. PCI
/// retirement holds only `nv_rs_uvm_lock` and leaves video memory tables.
static mut RMAPI_LOCK_HELD: bool = false;

/// `f` as an entry that holds the RM API node's lock ([`RMAPI_LOCK_HELD`]).
///
/// # Safety
/// The caller holds `nv_rs_rmapi_node_lock` and then `nv_rs_uvm_lock`.
unsafe fn with_rmapi_lock<T>(f: impl FnOnce() -> T) -> T {
    let held = unsafe { ptr::replace(ptr::addr_of_mut!(RMAPI_LOCK_HELD), true) };
    let result = f();
    unsafe { *ptr::addr_of_mut!(RMAPI_LOCK_HELD) = held };
    result
}

fn rmapi_lock_held() -> bool {
    unsafe { *ptr::addr_of!(RMAPI_LOCK_HELD) }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use crate::gsp_route as vid_mem;
#[cfg(all(not(nv_rs_edu_guest), test))]
use tests::fake_vid_mem as vid_mem;

#[cfg(not(nv_rs_edu_guest))]
use vid_mem::PtWindow;
#[cfg(nv_rs_edu_guest)]
type PtWindow = ();

/// The kernel-side video memory a tree's tables are in: the generation of the allocator they came from and the BAR1
/// window the tree reads and writes them through. Dropped, under `nv_rs_uvm_lock`, before that allocator goes
/// ([`nv_rs_uvm_vid_area_lost`]).
#[derive(Clone, Copy)]
struct VidArea {
    generation: u32,
    window: PtWindow,
}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_alloc(gpu_id: u32) -> Option<(u64, u32, PtWindow)> {
    if !rmapi_lock_held() {
        return None;
    }
    vid_mem::uvm_pt_alloc(gpu_id, unsafe { !nv_rs_uvm_pt_location_vid() })
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_alloc(_gpu_id: u32) -> Option<(u64, u32, PtWindow)> {
    None
}

/// The generation of `gpu_id`'s kernel-side video memory allocator now. The caller holds the RM API lock.
#[cfg(not(nv_rs_edu_guest))]
fn vid_generation(gpu_id: u32) -> Option<u32> {
    vid_mem::uvm_pt_generation(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn vid_generation(_gpu_id: u32) -> Option<u32> {
    None
}

/// Set once a video memory table was left allocated ([`vid_pt_free`]).
#[cfg(not(nv_rs_edu_guest))]
static VID_PT_LEFT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Returns a table of [`vid_pt_alloc`], but only under the RM API lock and only to the allocator it came from: after
/// the GPU's allocator was torn down and made again, the address belongs to the new one, so the table is left.
#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_free(gpu_id: u32, pa: u64, generation: u32) {
    let locked = rmapi_lock_held();
    if locked && vid_generation(gpu_id) == Some(generation) {
        vid_mem::uvm_pt_free(gpu_id, pa);
    } else if !VID_PT_LEFT.swap(true, core::sync::atomic::Ordering::Relaxed) {
        crate::ga10x_gsp::error(
            ptr::null_mut(),
            b"UVM page table left in video memory (gpu, table, generation, RM API lock)\0",
            u64::from(gpu_id),
            pa,
            u64::from(generation),
            u64::from(locked),
        );
    }
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_free(_gpu_id: u32, _pa: u64, _generation: u32) {}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
    vid_mem::uvm_pt_wr64(window, pa, v)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_wr64(_window: &PtWindow, _pa: u64, _v: u64) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_wr64_batch(window: &PtWindow, pa: u64, vals: &[u64]) -> bool {
    vid_mem::uvm_pt_wr64_batch(window, pa, vals)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_wr64_batch(_window: &PtWindow, _pa: u64, _vals: &[u64]) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_zero64_batch(window: &PtWindow, pa: u64, count: u32) -> bool {
    vid_mem::uvm_pt_zero64_batch(window, pa, count)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_zero64_batch(_window: &PtWindow, _pa: u64, _count: u32) -> bool {
    false
}

/// One entry of a video-memory table through the tree's BAR1 window ([`vid_pt_wr64`]). `None`: the window does not
/// reach `pa`, or the read failed. The `nv_rs_edu_guest` build has no window.
#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
    vid_mem::uvm_pt_rd64(window, pa)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_rd64(_window: &PtWindow, _pa: u64) -> Option<u64> {
    None
}

/// Page-table writes that did not reach their table; logged rate-limited ([`mmu_v2::rate_limited_note`]).
static PT_WRITE_FAILURES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn pt_write_failed(gpu_id: u32, phys: u64, offset: u32) {
    let failures = PT_WRITE_FAILURES
        .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
        .wrapping_add(1);
    #[cfg(not(nv_rs_edu_guest))]
    if mmu_v2::rate_limited_note(failures) {
        crate::ga10x_gsp::error(
            ptr::null_mut(),
            b"UVM page table write dropped (gpu, table, offset, failures)\0",
            u64::from(gpu_id),
            phys,
            u64::from(offset),
            u64::from(failures),
        );
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = (gpu_id, phys, offset, failures);
}

/// Frees a directory's child array ([`PtPage::children`]); null is a no-op.
fn free_children(children: *mut u32) {
    if !children.is_null() {
        unsafe { nv_rs_uvm_kvfree(children.cast()) };
    }
}

/// The pages of the 2 MiB window of PDE0 entry `slot` of directory `p0` that [`pde0_split::unmap_4k`] recorded while
/// the entry held a valid 2 MiB PTE: bit `i % 64` of `pages[i / 64]` for page `i`. `p0 == u32::MAX` is a free record.
#[derive(Clone, Copy)]
struct UnmappedPages {
    p0: u32,
    slot: u16,
    pages: [u64; 8],
}

/// Sentinel `PtPage::level` tag inside `SysmemPageTree::reserved_pages` distinguishing an
/// unpublished 64 KiB big-page leaf reservation from a 4 KiB small-page leaf reservation (`4`) so
/// optional 64 KiB promotion cannot consume a fallback 4 KiB leaf reservation.
const RESERVED_BIG_LEAF_LEVEL: u8 = 5;

/// Deferred rollback of a failed 64 KiB split whose `small_pt` clear or `big_pt` restore write
/// did not complete. Retried by [`SysmemPageTree::retry_pending_big_restore`] (via
/// [`SysmemPageTree::ensure_tlb_clean`], [`SysmemPageTree::ensure_ready`], and
/// [`SysmemPageTree::prepare_unmap_boundaries_opt`]) and kept separate from `tlb_rollback_pending`
/// so an unrelated TLB flush cannot clear it before the page-table restore lands (stock divergence SD-82).
#[derive(Clone, Copy)]
struct PendingBigRestore {
    big_pt: u32,
    small_pt: u32,
    big_offset: u16,
    small_offset: u16,
    restore_big: bool,
    clear_small: bool,
    pte_64k: u64,
}

/// Deferred clear of an unlinked fresh 4 KiB page table whose `write_pde` failed (possibly after
/// publishing the PDE in hardware) and whose immediate rollback `zero64_batch` was also refused.
/// Retried by [`SysmemPageTree::retry_pending_orphan_clear`] (via
/// [`SysmemPageTree::ensure_tlb_clean`] and [`SysmemPageTree::ensure_ready`]) and kept separate
/// from `tlb_rollback_pending` so an unrelated TLB flush cannot clear quarantine before the
/// orphan table's leaf PTEs are confirmed zero (stock divergence SD-82).
#[derive(Clone, Copy)]
struct PendingOrphanClear {
    table: u32,
    offset: u16,
    count: u16,
}

/// Dynamically scaled 5-level GV100 sysmem GPU page-table tree (PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE). In MMU format
/// version 3 (`v3`) a PDE4 page is the root.
struct SysmemPageTree {
    active: bool,
    v3: bool,
    gsp_backed: bool,
    globals_mapped: bool,
    hold: TreeHold,
    token: u64,
    rm_space_id: u64,
    owner: usize,
    gpu_id: u32,
    /// The GPU is run by GSP-RM ([`crate::gsp_route::ga10x_gpu`] when the tree was made): its leaf PTEs take
    /// [`crate::gsp_route::ga10x_kind`].
    ga10x_leaf: bool,
    /// Where the tree's video memory tables are; `None`: it has none, or lost them.
    vid: Option<VidArea>,
    /// The GPU's kernel-side video memory went with tables of this tree in it ([`nv_rs_uvm_vid_area_lost`]): those
    /// tables are neither written nor freed again, and the tree maps nothing more.
    vid_lost: bool,
    /// Which loss that was, counted in [`VID_LOSSES`] from 1.
    vid_loss: u64,
    dev: *mut c_void,
    root_phys: u64,
    /// Every table of the tree, the root first. A table stays until [`Self::destroy`], so a
    /// directory's child index ([`PtPage::children`]) never goes stale.
    pages: KernelVec<PtPage>,
    /// Unpublished page tables reserved during replacement preflight
    /// ([`Self::prepare_replace_small_tables`]), partitioned per level (`0..=3` directories, `4`
    /// small leaf, `RESERVED_BIG_LEAF_LEVEL` big leaf) for O(1) pop/miss in [`Self::alloc_page`]
    /// and [`Self::alloc_big_page`], and freed by [`Self::release_reserved_pages`] on abort or
    /// after installation completes.
    reserved_pages: [KernelVec<PtPage>; 6],
    /// External memory pins retained across a `PreUnmapFailed` VA-space teardown until
    /// [`Self::destroy`] confirms the tree is retired and invalidated.
    deferred_external_pins: KernelVec<u32>,
    semaphore_pools: KernelVec<Option<SemaphoreMapping>>,
    /// The windows held by a valid 2 MiB PTE that have unmapped pages ([`Pde0Entry::set_unmapped`]).
    unmapped: KernelVec<UnmappedPages>,
    /// A record could not be stored (no memory): no 2 MiB PTE of this tree is split until `destroy`.
    unmapped_lost: bool,
    /// True once at least one PDE0 slot has a pending split invalidation bit set.
    has_pending_splits: bool,
    /// An external-map rollback TLB invalidate failed: block further GPU use until an invalidate succeeds.
    tlb_rollback_pending: bool,
    /// A failed 64 KiB split could not complete its `small_pt` clear or `big_pt` restore write:
    /// retry the restore before any checked TLB flush can clear quarantine.
    pending_big_restore: Option<PendingBigRestore>,
    /// An unpublished 4 KiB table whose `write_pde` failed could not be cleared during rollback:
    /// retry the clear before any checked TLB flush can clear quarantine.
    pending_orphan_clear: Option<PendingOrphanClear>,
    /// True after one or more `map_channel_resource` PTE writes until the batched
    /// `flush_channel_resources` (or another confirmed full-tree TLB invalidate) succeeds.
    channel_tlb_dirty: bool,
    /// Quarantine detached the RM/GSP-RM page directory (`UNSET` confirmed): require a confirmed
    /// `set_page_directory` rebind (or VA space replacement) even after TLB invalidation succeeds.
    pdb_detached: bool,
    /// Quarantine attempted `UNSET` after channel stop, but RM/GSP-RM has not yet confirmed it.
    quarantine_unset_pending: bool,
    /// A PTE clear that nothing repeats could not be confirmed ([`Self::note_refused_clear`]):
    /// a TLB flush alone cannot remove the stale PTEs, so the tree stays quarantined until
    /// `destroy()` tears down the GPU VA space.
    clear_refused: bool,
    /// Per-closed-file retirement identity assigned in `release_file` so deferred managed-backing
    /// frees remain scoped to the closed file's own trees rather than every `KEPT_OWNER` tree.
    closed_owner: u16,
    /// Scratch flag set during `drain_deferred_tlb_and_frees` when this tree's flush failed.
    drain_flush_failed: bool,
    /// The deferred worker has been woken for a failed flush of this tree, and the tree has owed a flush, or the
    /// removal of a range with the next flush, ever since: another failed flush of it is no new work for the worker.
    flush_failure_known: bool,
    /// The PTE removal of a pending managed range passed over this tree while it was held
    /// ([`managed_teardown_blocked`]). The first drain after the hold makes it up.
    managed_unmap_skipped: bool,
    /// An invalidate of this tree could not be confirmed (an eager managed mapping, a removed
    /// managed range), or PTEs were removed from it for a range that stays held: the drain
    /// flushes the trees that owe one, not every tree ([`Self::owes_tlb_flush`]).
    tlb_flush_needed: bool,
}

impl SysmemPageTree {
    #[cfg(test)]
    const fn new() -> Self {
        Self {
            active: false,
            v3: false,
            gsp_backed: false,
            globals_mapped: false,
            hold: TreeHold::Normal,
            token: 0,
            rm_space_id: 0,
            owner: 0,
            gpu_id: 0,
            ga10x_leaf: false,
            vid: None,
            vid_lost: false,
            vid_loss: 0,
            dev: ptr::null_mut(),
            root_phys: 0,
            pages: KernelVec::new(),
            reserved_pages: [const { KernelVec::new() }; 6],
            deferred_external_pins: KernelVec::new(),
            semaphore_pools: KernelVec::new(),
            unmapped: KernelVec::new(),
            unmapped_lost: false,
            has_pending_splits: false,
            tlb_rollback_pending: false,
            pending_big_restore: None,
            pending_orphan_clear: None,
            channel_tlb_dirty: false,
            pdb_detached: false,
            quarantine_unset_pending: false,
            clear_refused: false,
            closed_owner: 0,
            drain_flush_failed: false,
            flush_failure_known: false,
            managed_unmap_skipped: false,
            tlb_flush_needed: false,
        }
    }

    /// Initializes an uninitialized `SysmemPageTree` slot in place without creating a stack
    /// temporary or lowering to `memset`.
    ///
    /// # Safety
    /// `dst` must be valid, properly aligned, and writable for `SysmemPageTree`.
    #[inline(never)]
    unsafe fn init_empty(dst: *mut Self) {
        let bytes = dst.cast::<u8>();
        for i in 0..mem::size_of::<Self>() {
            // SAFETY: byte-wise volatile zeroing clears scalar fields and padding without `memset`.
            unsafe { ptr::write_volatile(bytes.add(i), 0) };
        }
        // SAFETY: explicit writes initialize non-scalar fields regardless of representation.
        unsafe {
            ptr::write_volatile(ptr::addr_of_mut!((*dst).hold), TreeHold::Normal);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).vid), None);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).pending_big_restore), None);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).pending_orphan_clear), None);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).pages), KernelVec::new());
            let reserved_base =
                ptr::addr_of_mut!((*dst).reserved_pages).cast::<KernelVec<PtPage>>();
            for i in 0..6 {
                ptr::write_volatile(reserved_base.add(i), KernelVec::new());
            }
            ptr::write_volatile(
                ptr::addr_of_mut!((*dst).deferred_external_pins),
                KernelVec::new(),
            );
            ptr::write_volatile(ptr::addr_of_mut!((*dst).semaphore_pools), KernelVec::new());
            ptr::write_volatile(ptr::addr_of_mut!((*dst).unmapped), KernelVec::new());
        }
    }

    /// Allocates one fresh zeroed table at `level` (and for directories its zeroed child array
    /// and PDE0 pending-split bitmap) without inserting it into `pages`.
    fn alloc_pt_page(&mut self, level: u8) -> Option<PtPage> {
        #[cfg(test)]
        if tests::pt_alloc_oom() {
            return None;
        }
        let slots = self.child_slots(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children =
                unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let pending_split = if level == 3 {
            let p = alloc_bitmap_512();
            if p.is_null() {
                free_children(children);
                return None;
            }
            p
        } else {
            ptr::null_mut()
        };
        let mut page = PtPage {
            phys: 0,
            cpu: ptr::null_mut(),
            children,
            pending_split,
            big_children: ptr::null_mut(),
            small_nonzero: ptr::null_mut(),
            level,
            coherent: false,
            vid_gen: 0,
        };
        let mut vid = None;
        if let Some((pa, generation, window)) = vid_pt_alloc(self.gpu_id) {
            page.phys = pa;
            page.vid_gen = generation;
            vid = Some(VidArea { generation, window });
        } else if unsafe {
            nv_rs_uvm_alloc_pt_page_for_dev(
                self.dev,
                &mut page.phys,
                &mut page.cpu,
                &mut page.coherent,
            )
        } != 0
        {
            free_children(pending_split.cast());
            free_children(children);
            return None;
        }
        if level == 4 {
            // Best-effort O(1) occupancy bitmap; if allocation returns null under OOM,
            // `small_chunk_empty` falls back cleanly to the exact 16-entry `read64` scan.
            page.small_nonzero = alloc_bitmap_512();
        }
        if vid.is_some() {
            self.vid = vid;
        }
        Some(page)
    }

    fn reserved_page_count(&self) -> usize {
        let mut total = 0usize;
        for pool in self.reserved_pages.iter() {
            total = total.saturating_add(pool.len());
        }
        total
    }

    fn reserve_pages_capacity(&mut self, additional: usize) -> bool {
        #[cfg(test)]
        if tests::pages_vec_grow_oom()
            && self
                .pages
                .len()
                .checked_add(additional)
                .is_none_or(|req| req > self.pages.cap())
        {
            return false;
        }
        self.pages.reserve(additional)
    }

    fn take_reserved_page(&mut self, reserved_level: u8, actual_level: u8) -> Option<PtPage> {
        let mut page = self.reserved_pages[usize::from(reserved_level)].pop()?;
        page.level = actual_level;
        Some(page)
    }

    fn has_any_vid_page(&self) -> bool {
        self.pages.iter().any(PtPage::vid)
            || self
                .reserved_pages
                .iter()
                .any(|pool| pool.iter().any(PtPage::vid))
    }

    fn clear_vid_if_unused(&mut self) {
        if self.vid.is_some() && !self.has_any_vid_page() {
            self.vid = None;
        }
    }

    fn push_page(&mut self, page: PtPage) -> Option<usize> {
        let was_vid = page.vid();
        #[cfg(test)]
        if tests::pages_vec_grow_oom() && self.pages.len() >= self.pages.cap() {
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
            return None;
        }
        let Some(idx) = self.pages.push(page) else {
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
            return None;
        };
        Some(idx)
    }

    /// A zeroed table at `level` (consuming an unpublished reservation first when available), and
    /// for a directory its zeroed child array, allocated before the table enters `pages`; on any
    /// failure both go again.
    fn alloc_page(&mut self, level: u8) -> Option<usize> {
        // the index of every table fits its parent's u32 child slot
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        if let Some(page) = self.take_reserved_page(level, level) {
            return self.push_page(page);
        }
        if level == 4
            && let Some(page) = self.take_reserved_page(RESERVED_BIG_LEAF_LEVEL, 4)
        {
            return self.push_page(page);
        }
        let page = self.alloc_pt_page(level)?;
        self.push_page(page)
    }

    /// Allocates a 64 KiB big-page leaf table (`level == 4`). Only a pure 64 KiB window with no
    /// existing small table (`allow_reserved_big`) may consume a dedicated
    /// `RESERVED_BIG_LEAF_LEVEL` reservation so optional 64 KiB promotion on a mixed window can
    /// neither steal a 4 KiB fallback reservation nor starve a later pure 64 KiB window.
    /// An optional fresh allocation also preserves `self.pages` vector capacity for every
    /// outstanding reserved page so it cannot consume the last slot reserved for a required table.
    fn alloc_big_page(&mut self, allow_reserved_big: bool) -> Option<usize> {
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        if allow_reserved_big
            && let Some(page) = self.take_reserved_page(RESERVED_BIG_LEAF_LEVEL, 4)
        {
            return self.push_page(page);
        }
        let need_slots = self.reserved_page_count().checked_add(1)?;
        if self
            .pages
            .len()
            .checked_add(need_slots)
            .is_none_or(|total| total > u32::MAX as usize)
            || !self.reserve_pages_capacity(need_slots)
        {
            return None;
        }
        let page = self.alloc_pt_page(4)?;
        self.push_page(page)
    }

    fn truncate_reserved_pages(&mut self, keep_lens: &[usize; 6]) {
        let mut freed_vid = false;
        for (lvl, &keep_len) in keep_lens.iter().enumerate() {
            while self.reserved_pages[lvl].len() > keep_len {
                if let Some(page) = self.reserved_pages[lvl].pop() {
                    freed_vid |= page.vid();
                    self.release_page(&page);
                }
            }
        }
        if freed_vid {
            self.clear_vid_if_unused();
        }
    }

    fn release_reserved_pages(&mut self) {
        self.truncate_reserved_pages(&[0; 6]);
        for pool in self.reserved_pages.iter_mut() {
            pool.clear_and_free();
        }
    }

    fn reserve_pages_for_levels(&mut self, need: &[usize; 6]) -> bool {
        let mut prev_lens = [0usize; 6];
        let mut total_have = 0usize;
        let mut total_extra = 0usize;
        for lvl in 0..need.len() {
            let have = self.reserved_pages[lvl].len();
            prev_lens[lvl] = have;
            let Some(hsum) = total_have.checked_add(have) else {
                return false;
            };
            total_have = hsum;
            let extra = need[lvl].saturating_sub(have);
            let Some(esum) = total_extra.checked_add(extra) else {
                return false;
            };
            total_extra = esum;
        }
        let Some(total_reserved) = total_have.checked_add(total_extra) else {
            return false;
        };
        if self
            .pages
            .len()
            .checked_add(total_reserved)
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return false;
        }
        if !self.reserve_pages_capacity(total_reserved) {
            return false;
        }
        if total_extra == 0 {
            return true;
        }
        for (lvl, &want) in need.iter().enumerate() {
            let extra = want.saturating_sub(prev_lens[lvl]);
            if extra == 0 {
                continue;
            }
            if !self.reserved_pages[lvl].reserve(extra) {
                self.truncate_reserved_pages(&prev_lens);
                return false;
            }
            let alloc_level = if lvl == usize::from(RESERVED_BIG_LEAF_LEVEL) {
                4
            } else {
                lvl as u8
            };
            for _ in 0..extra {
                let Some(mut page) = self.alloc_pt_page(alloc_level) else {
                    self.truncate_reserved_pages(&prev_lens);
                    return false;
                };
                page.level = lvl as u8;
                if self.reserved_pages[lvl].push(page).is_none() {
                    self.release_page(&page);
                    self.truncate_reserved_pages(&prev_lens);
                    self.clear_vid_if_unused();
                    return false;
                }
            }
        }
        true
    }

    /// The memory of one table (not its child array).
    fn free_table(&self, page: &PtPage) {
        if page.vid() {
            vid_pt_free(self.gpu_id, page.phys, page.vid_gen);
        } else if !page.cpu.is_null() {
            unsafe { nv_rs_uvm_free_pt_page_for_dev(self.dev, page.cpu, page.phys, page.coherent) };
        }
    }

    fn root_vid(&self) -> bool {
        self.pages.as_slice().first().is_some_and(PtPage::vid)
    }

    /// The GPU VA space's name in `uvm_r620`'s instance table: the root's address and aperture.
    fn va_space_key(&self) -> u64 {
        use nv_rs_core::uvm::r620_service::{va_space_key, Phys, PhysAperture};
        va_space_key(Phys {
            address: self.root_phys,
            aperture: if self.root_vid() {
                PhysAperture::Vid
            } else {
                PhysAperture::Sys
            },
        })
    }

    fn init(&mut self, token: u64, gpu_id: u32, rm_space_id: u64) -> bool {
        // SAFETY: takes any GPU id; the reference it returns (null: no device) is given back below or in `destroy`.
        self.dev = unsafe { nv_rs_uvm_dev_get(gpu_id) };
        self.v3 = v3_tables(gpu_id);
        self.gpu_id = gpu_id;
        self.ga10x_leaf = ga10x_leaf(gpu_id);
        self.vid = None;
        self.vid_lost = false;
        self.vid_loss = 0;
        self.closed_owner = 0;
        self.drain_flush_failed = false;
        self.flush_failure_known = false;
        self.managed_unmap_skipped = false;
        self.tlb_flush_needed = false;
        self.channel_tlb_dirty = false;
        if let Some(root) = self.alloc_page(0) {
            self.token = token;
            self.rm_space_id = rm_space_id;
            self.gsp_backed = crate::ga10x::is_ga10x(gpu_id);
            // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone `CURRENT_UVM_FILE` is set and read.
            self.owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            self.root_phys = self.pages.as_slice()[root].phys;
            self.active = true;
            true
        } else {
            if !self.dev.is_null() {
                // SAFETY: the reference taken above, given back once: the pointer is cleared next.
                unsafe { nv_rs_uvm_dev_put(self.dev) };
                self.dev = ptr::null_mut();
            }
            self.gpu_id = 0;
            false
        }
    }

    /// The PDE3 page for `va`: the root in version 2, and in version 3 the child of the PDE4 root that VA bit 56 picks.
    fn pde3(&self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_child(0, mmu_v3::va_indices_4k(va).0)
        } else {
            Some(0)
        }
    }

    /// [`Self::pde3`], made if it is not there yet.
    fn pde3_or_alloc(&mut self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_or_alloc_child(0, mmu_v3::va_indices_4k(va).0, 0)
        } else {
            Some(0)
        }
    }

    /// [`mmu_v2::dir_child_slots`], with the 512 entries a version 3 PDE3 has. The PDE4 root is made as level 0 too.
    fn child_slots(&self, level: u8) -> usize {
        if self.v3 && level == 0 {
            512
        } else {
            mmu_v2::dir_child_slots(level)
        }
    }

    /// `(pde3, pde2, pde1, pde0, pte4k)`: PDE3 has 4 entries in version 2 and 512 in version 3.
    fn indices(&self, va: u64) -> (u16, u16, u16, u16, u16) {
        let (_, i3, i2, i1, i0, ip) = mmu_v3::va_indices_4k(va);
        (if self.v3 { i3 } else { i3 & 3 }, i2, i1, i0, ip)
    }

    fn pde(&self, phys: u64, vid: bool) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((phys, vid)), false)
        } else {
            mmu_v2::make_single_pde(phys, vid)
        }
    }

    /// Frees one table's DMA/vidmem page and child, 64 KiB child, pending-split, and occupancy arrays.
    fn release_page(&self, page: &PtPage) {
        self.free_table(page);
        free_children(page.small_nonzero.cast());
        free_children(page.pending_split.cast());
        free_children(page.big_children);
        free_children(page.children);
    }

    /// Frees table `idx` when it is the last one [`Self::alloc_page`] added and nothing links it: a split whose first
    /// invalidate did not complete ([`pde0_split::write_4k`]). Any other table stays until [`Self::destroy`], so a
    /// directory's child index never goes stale.
    fn release_last_page(&mut self, idx: usize) {
        if idx.checked_add(1) != Some(self.pages.len()) {
            return;
        }
        if let Some(page) = self.pages.pop() {
            let was_vid = page.vid();
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
        }
    }

    fn pde_big(&self, phys: u64, is_video: bool) -> u64 {
        if self.v3 {
            mmu_v3::make_dual_pde(Some((phys, is_video)), None, false)[0]
        } else {
            mmu_v2::make_dual_pde_big(phys, is_video)
        }
    }

    fn destroy(&mut self, pools: &mut SemaphorePoolTable) {
        // a tree that lost its video memory did this at the loss ([`lose_vid_area`]): its root key may be a newer
        // tree's by now, whose channels, deferred pages and HMM pages these would drop
        if self.active && self.root_phys != 0 && !self.vid_lost {
            // the GPU VA space's channels leave the fault handler's instance table with its tree, its deferred
            // pageable pages with it (HMM H3b)
            r620_table::va_space_gone(self.gpu_id, self.va_space_key());
            // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone the deferred pages change.
            unsafe { (*ptr::addr_of_mut!(HMM_DEFERRED)).forget_va_space(self.gpu_id, self.va_space_key()) };
            // SAFETY: the caller holds `nv_rs_uvm_lock`, which ranks above `nv_rs_hmm_lock`.
            unsafe { nv_rs_uvm_hmm_tree_gone(self.gpu_id, self.va_space_key()) };
        }
        self.release_reserved_pages();
        for &pin in self.deferred_external_pins.iter() {
            // SAFETY: a tree goes only under the RM API node lock (ioctl, file release, deferred drain, PCI
            // retirement), and each pin is dropped once: the list is cleared below.
            unsafe { rmapi_node::uvm_unpin_memory(pin) };
        }
        self.deferred_external_pins.clear_and_free();
        let dev = self.dev;
        #[cfg(not(nv_rs_edu_guest))]
        if self.active && crate::gsp_route::route_trace() {
            let vid = self.pages.iter().filter(|page| page.vid()).count();
            crate::ga10x_gsp::note(
                ptr::null_mut(),
                b"UVM page tables at teardown (gpu, root, video, system)\0",
                u64::from(self.gpu_id),
                self.root_phys,
                vid as u64,
                (self.pages.len() - vid) as u64,
            );
        }
        for page in self.pages.iter() {
            self.release_page(page);
        }
        self.pages.clear_and_free();
        for mapping in self.semaphore_pools.iter().flatten() {
            let pool = &mut pools.pools.as_mut_slice()[mapping.pool];
            pool.tree_refs -= 1;
            pool.free_if_unmapped();
        }
        self.semaphore_pools.clear_and_free();
        self.unmapped.clear_and_free();
        self.unmapped_lost = false;
        self.has_pending_splits = false;
        self.tlb_rollback_pending = false;
        self.pending_big_restore = None;
        self.pending_orphan_clear = None;
        self.channel_tlb_dirty = false;
        self.pdb_detached = false;
        self.quarantine_unset_pending = false;
        self.clear_refused = false;
        if !dev.is_null() {
            // SAFETY: the reference `init` took, given back once: the pointer is cleared next.
            unsafe { nv_rs_uvm_dev_put(dev) };
            self.dev = ptr::null_mut();
        }
        self.token = 0;
        self.rm_space_id = 0;
        self.owner = 0;
        // A range held for this tree can stay pending past it (behind another kept tree), and
        // the slot's next tree belongs to another file: it must not carry this retirement id.
        self.closed_owner = 0;
        self.drain_flush_failed = false;
        self.flush_failure_known = false;
        self.managed_unmap_skipped = false;
        self.tlb_flush_needed = false;
        self.gsp_backed = false;
        self.gpu_id = 0;
        self.ga10x_leaf = false;
        self.vid = None;
        self.vid_lost = false;
        self.vid_loss = 0;
        self.root_phys = 0;
        self.active = false;
        self.globals_mapped = false;
        self.hold = TreeHold::Normal;
    }

    fn semaphore_mapping_index(&self, pool: usize) -> Option<usize> {
        self.semaphore_pools
            .iter()
            .position(|slot| slot.is_some_and(|mapping| mapping.pool == pool))
    }

    fn semaphore_pool_slot(&mut self, pool: usize) -> Option<usize> {
        self.semaphore_mapping_index(pool).or_else(|| {
            self.semaphore_pools
                .iter()
                .position(Option::is_none)
                .or_else(|| self.semaphore_pools.push(None))
        })
    }

    /// Records that this tree may hold live PTEs of pool `pool_idx`, taking the tree's one reference on it.
    fn reference_semaphore_pool(&mut self, slot: usize, pool_idx: usize, pool: &mut SemPool) {
        let mapping = &mut self.semaphore_pools.as_mut_slice()[slot];
        if let Some(existing) = mapping {
            existing.ptes_cleared = false;
        } else {
            *mapping = Some(SemaphoreMapping {
                pool: pool_idx,
                ptes_cleared: false,
            });
            pool.tree_refs += 1;
        }
    }

    /// Maps the pages of `pool` at `base`, up to 64 PTEs of one 2 MiB window per batch. A failure has the status and
    /// the effect of mapping page by page: the pages before the failing one are mapped, and for one page the DMA lookup
    /// comes before the split of its 64 KiB PTE.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn map_semaphore_pool(
        &mut self,
        mapping_slot: usize,
        pool_idx: usize,
        pool: &mut SemPool,
        base: u64,
        protection: Protection,
        cached: bool,
        mut cpu_to_dma: impl FnMut(u32, *mut c_void) -> u64,
    ) -> NvStatus {
        let tpl = self.sysmem_pte_template(protection, cached, mmu_v2::PTE_KIND_PITCH);
        let tree_v3 = self.v3;
        let total_pages = pool.pages.len();
        let mut buf = mem::MaybeUninit::<[u64; 64]>::uninit();
        let buf_ptr = buf.as_mut_ptr().cast::<u64>();
        let mut cached_pt: Option<(u64, usize, u16, usize, bool)> = None;
        let mut done = 0usize;
        while done < total_pages {
            let cur_va = base + (done as u64) * PAGE_4K;
            let window = cur_va & !(PAGE_2M - 1);
            let start_ip = ((cur_va >> 12) & 0x1ff) as usize;
            let mut n = (512 - start_ip).min(total_pages - done).min(64);
            // Why the batch ends early, returned once the `n` pages before the failing one are mapped.
            let mut failed = None;
            for i in 0..n {
                let cpu = pool.pages.as_slice()[done + i];
                let dma = cpu_to_dma(self.gpu_id, cpu);
                if dma == 0 {
                    failed = Some(status::NO_MEMORY);
                    n = i;
                    break;
                }
                let pte = mmu_v2::sysmem_pte_from_template(tpl, dma, tree_v3);
                // SAFETY: `buf_ptr` points to 64 contiguous `u64` slots in `buf` and `i < n <= 64`.
                unsafe { ptr::write(buf_ptr.add(i), pte) };
            }
            if n == 0 {
                return status::NO_MEMORY;
            }
            let first_chunk = start_ip >> 4;
            let last_chunk = (start_ip + n - 1) >> 4;
            let (pt, split_from) = match cached_pt {
                Some((w, p0, i0, pt, has_big)) if w == window => {
                    (pt, has_big.then_some((p0, i0, first_chunk)))
                }
                _ => {
                    let Some((pt, _)) = self.pte_slot_4k(cur_va, SplitTlb::Locked) else {
                        return status::NO_MEMORY;
                    };
                    let split = self.pde0_of(cur_va).and_then(|(p0, i0)| {
                        let has_big = self.find_big_child(p0, i0).is_some();
                        cached_pt = Some((window, p0, i0, pt, has_big));
                        // `pte_slot_4k` already split `first_chunk`.
                        has_big.then_some((p0, i0, first_chunk + 1))
                    });
                    (pt, split)
                }
            };
            if let Some((p0, i0, start_chunk)) = split_from
                && let Err(chunk) =
                    self.split_64k_chunks(p0, i0, window, pt, start_chunk, last_chunk)
            {
                failed = Some(nv_rs_core::rmapi::status::TIMEOUT);
                n = (chunk << 4).saturating_sub(start_ip);
                if n == 0 {
                    return nv_rs_core::rmapi::status::TIMEOUT;
                }
            }
            // SAFETY: the loop above initialized at least the first `n` slots of `buf` (`n <= 64`).
            let vals = unsafe { slice::from_raw_parts(buf_ptr.cast_const(), n) };
            // Before the write: a batch that fails may have published a prefix, and the pool's pages must outlive
            // those PTEs until `unmap_semaphore_pool` clears them.
            self.reference_semaphore_pool(mapping_slot, pool_idx, pool);
            if !self.write64_batch(pt, (start_ip as u32) * 8, vals) {
                return status::NO_MEMORY;
            }
            if let Some(st) = failed {
                return st;
            }
            done += n;
        }
        status::OK
    }

    fn unmap_semaphore_pool(
        &mut self,
        pool_idx: usize,
        pool: &mut SemPool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if self.hold.keeps_memory() || gpu_dma_retained(self.gpu_id) {
            return Ok(());
        }
        let Some(slot) = self.semaphore_mapping_index(pool_idx) else {
            return Ok(());
        };
        if self.semaphore_pools.as_slice()[slot].is_some_and(|mapping| !mapping.ptes_cleared) {
            let len = (pool.pages.len() as u64) * PAGE_4K;
            if len > 0 && !self.unmap_range_best_effort(pool.base, len) {
                return Err(status::NO_MEMORY);
            }
            self.semaphore_pools.as_mut_slice()[slot] = Some(SemaphoreMapping {
                pool: pool_idx,
                ptes_cleared: true,
            });
        }
        invalidate(self.gpu_id, self.root_phys)?;
        self.semaphore_pools.as_mut_slice()[slot] = None;
        pool.tree_refs -= 1;
        Ok(())
    }

    /// The tree lost its video memory ([`lose_vid_area`]) and the GPU was confirmed stopped: nothing walks its tables
    /// any more, and the GSP-RM that knew its VA space is gone, so no UNSET or invalidate for it can be confirmed.
    fn lost_and_stopped(&self) -> bool {
        self.vid_lost && !gpu_dma_retained(self.gpu_id) && !gpu_dma_quarantined(self.gpu_id)
    }

    fn finish_va_space_removal(
        &mut self,
        st: NvStatus,
        pools: &mut SemaphorePoolTable,
        root_in_use: impl FnOnce(u64, u32, u64, bool) -> bool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) {
        self.quarantine_unset_pending = false;
        if self.lost_and_stopped() {
            self.destroy(pools);
            return;
        }
        if st != status::OK {
            self.hold = TreeHold::PendingUnset;
            return;
        }
        self.token = 0;
        if gpu_dma_retained(self.gpu_id) {
            self.hold = TreeHold::Kept;
        } else if root_in_use(self.rm_space_id, self.gpu_id, self.root_phys, !self.root_vid()) {
            self.hold = TreeHold::PendingRootRetirement;
        } else if invalidate(self.gpu_id, self.root_phys).is_err() {
            self.hold = TreeHold::PendingInvalidation;
        } else {
            self.destroy(pools);
        }
    }

    fn retry_failed_removal(
        &mut self,
        pools: &mut SemaphorePoolTable,
        current: impl FnOnce(u64) -> Option<(u64, Option<PageDir>)>,
        unset: impl FnOnce(u64) -> NvStatus,
        root_in_use: impl FnOnce(u64, u32, u64, bool) -> bool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if self.lost_and_stopped() {
            self.destroy(pools);
            return Ok(());
        }
        if self.hold == TreeHold::PendingUnset {
            if gpu_dma_retained(self.gpu_id) {
                return Err(status::BUSY_RETRY);
            }
            if current(self.token).is_some_and(|(id, root)| {
                id == self.rm_space_id
                    && root.is_none_or(|root| {
                        root.sysmem != self.root_vid() && root.address == self.root_phys
                    })
            }) {
                let result = unset(self.token);
                if result != status::OK {
                    return Err(result);
                }
                self.hold = TreeHold::PendingRootRetirement;
            } else if self.gsp_backed {
                return Err(status::BUSY_RETRY);
            }
        }
        if matches!(
            self.hold,
            TreeHold::PendingUnset | TreeHold::PendingRootRetirement
        ) {
            if root_in_use(self.rm_space_id, self.gpu_id, self.root_phys, !self.root_vid()) {
                return Err(status::BUSY_RETRY);
            }
            self.hold = TreeHold::PendingInvalidation;
        }
        self.retry_detached_invalidation(pools, invalidate)
    }

    fn retry_detached_invalidation(
        &mut self,
        pools: &mut SemaphorePoolTable,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if gpu_dma_retained(self.gpu_id) {
            return Err(status::BUSY_RETRY);
        }
        invalidate(self.gpu_id, self.root_phys)?;
        self.destroy(pools);
        Ok(())
    }

    fn close_owner(
        &mut self,
        pools: &mut SemaphorePoolTable,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> bool {
        if self.hold == TreeHold::PendingInvalidation
            && self.retry_detached_invalidation(pools, invalidate).is_ok()
        {
            return false;
        }
        if self.hold.takes_new_mappings() {
            self.token = 0;
            self.hold = TreeHold::Kept;
            self.quarantine_unset_pending = false;
        }
        self.owner = KEPT_OWNER;
        self.removal_pending()
    }

    /// A deferred invalidate is still open ([`Self::tlb_flush_needed`]). A kept tree's mappings
    /// stay as they are, so it is never flushed for one; an `Unstopped` tree still serves a live
    /// process and keeps its flushes. Neither is a tree that lost its tables: its GPU's runtime ended, so no
    /// invalidate settles it.
    fn owes_tlb_flush(&self) -> bool {
        self.active && self.tlb_flush_needed && self.hold != TreeHold::Kept && !self.vid_lost
    }

    fn removal_pending(&self) -> bool {
        matches!(
            self.hold,
            TreeHold::PendingUnset
                | TreeHold::PendingRootRetirement
                | TreeHold::PendingInvalidation
        )
    }

    /// The child-index array of directory `dir`; empty for a page table or an index past the
    /// tree.
    fn children(&self, dir: usize) -> &[u32] {
        match self.pages.as_slice().get(dir) {
            // `alloc_page` gave a directory `child_slots(level)` zeroed entries, kept until
            // `destroy`
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts(page.children, self.child_slots(page.level))
            },
            _ => &[],
        }
    }

    /// [`Self::children`], writable.
    fn children_mut(&mut self, dir: usize) -> &mut [u32] {
        match self.pages.as_slice().get(dir) {
            // as in `children`; `&mut self` keeps any other view of the array out
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts_mut(page.children, self.child_slots(page.level))
            },
            _ => &mut [],
        }
    }

    /// The table under `slot` of directory `parent`: one read of its child array, as stock's
    /// walk reads `dir->entries[index]` (580.178.04 try_get_ptes, uvm_mmu.c:1444).
    fn find_child(&self, parent: usize, slot: u16) -> Option<usize> {
        mmu_v2::dir_child(self.children(parent), slot, self.pages.len())
    }

    /// The 64 KiB big-page table under PDE0 `slot` of directory `p0`, if attached.
    fn find_big_child(&self, p0: usize, slot: u16) -> Option<usize> {
        let dir = self.pages.as_slice().get(p0)?;
        if dir.big_children.is_null() {
            return None;
        }
        let slice = unsafe { slice::from_raw_parts(dir.big_children, self.child_slots(dir.level)) };
        mmu_v2::dir_child(slice, slot, self.pages.len())
    }

    /// Lazily allocates a 64 KiB big-page table (`32` entries) under PDE0 `slot` of `p0`, writes
    /// its initial 64 KiB PTE at `big_idx` bottom-up (`580.178.04 uvm_mmu.c:708`, `620.73.04
    /// uvm_mmu.c:727-730`), and then publishes the dual-PDE big half at `slot * 16` using the
    /// child table's actual aperture (`VIDEO_MEMORY` vs `SYSTEM_COHERENT_MEMORY`). Returns `None`
    /// without memory, if the slot is unreadable or holds a valid 2 MiB PTE, or if a store fails.
    fn alloc_big_child_with_pte(
        &mut self,
        p0: usize,
        slot: u16,
        big_idx: u32,
        pte_64k: u64,
        allow_reserved_big: bool,
    ) -> Option<usize> {
        if let Some(i) = self.find_big_child(p0, slot) {
            return self.write64(i, big_idx * 8, pte_64k).then_some(i);
        }
        if self.pde0_low(p0, slot)? & mmu_v2::PTE_VALID_TRUE != 0 {
            return None;
        }
        let slot_idx = usize::from(slot);
        let slots = {
            let dir = self.pages.as_slice().get(p0)?;
            if dir.level != 3 {
                return None;
            }
            self.child_slots(dir.level)
        };
        if slot_idx >= slots {
            return None;
        }
        if self.pages.as_slice()[p0].big_children.is_null() {
            let arr = unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if arr.is_null() {
                return None;
            }
            self.pages.as_mut_slice()[p0].big_children = arr;
        }
        let table = self.alloc_big_page(allow_reserved_big)?;
        let arr = self.pages.as_slice()[p0].big_children;
        let slice = unsafe { slice::from_raw_parts_mut(arr, slots) };
        if !mmu_v2::set_dir_child(slice, slot, table) {
            return None;
        }
        // Populate the initial 64 KiB PTE before publishing PDE0.low (bottom-up order).
        let child = self.pages.as_slice()[table];
        let pde = self.pde_big(child.phys, child.vid());
        let linked = self.write64(table, big_idx * 8, pte_64k)
            && self.write64(p0, u32::from(slot) * 16, pde);
        if !linked {
            let arr = self.pages.as_slice()[p0].big_children;
            let slice = unsafe { slice::from_raw_parts_mut(arr, slots) };
            slice[slot_idx] = 0;
            return None;
        }
        Some(table)
    }

    /// The low half of PDE0 `slot` of directory `p0` (a 2 MiB PTE when bit 0 is set).
    fn pde0_low(&self, p0: usize, slot: u16) -> Option<u64> {
        self.read64(p0, u32::from(slot) * 16)
    }

    fn pde0_of(&self, va: u64) -> Option<(usize, u16)> {
        if !self.active {
            return None;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let p3 = self.pde3(va)?;
        let p2 = self.find_child(p3, i3)?;
        let p1 = self.find_child(p2, i2)?;
        let p0 = self.find_child(p1, i1)?;
        Some((p0, i0))
    }

    fn pde0_alloc(&mut self, va: u64) -> Option<(usize, u16)> {
        if !self.active || self.vid_lost {
            return None;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let p3 = self.pde3_or_alloc(va)?;
        let p2 = self.find_or_alloc_child(p3, i3, 1)?;
        let p1 = self.find_or_alloc_child(p2, i2, 2)?;
        let p0 = self.find_or_alloc_child(p1, i1, 3)?;
        Some((p0, i0))
    }

    /// Returns `true` when all `16` 4 KiB PTEs starting at `base_ip` in `small_pt` are readable and zero.
    fn small_chunk_empty(&self, small_pt: usize, base_ip: u32) -> bool {
        let Some(page) = self.pages.as_slice().get(small_pt) else {
            return false;
        };
        if base_ip.checked_add(16).is_none_or(|end| end > 512) {
            return false;
        }
        if page.vid() {
            // Preserve VIDMEM reachability and allocator-generation checks without 16 BAR1 reads.
            if self.vid_write_area(page, base_ip * 8, 16).is_none() {
                return false;
            }
        } else if page.cpu.is_null() {
            return false;
        }
        if !page.small_nonzero.is_null() && (base_ip & 0xf) == 0 {
            // SAFETY: `small_nonzero` is an 8-`u64` (`512`-bit) bitmap owned by `page`;
            // `base_ip + 16 <= 512` and `(base_ip & 0xf) == 0` guarantee `(base_ip >> 6) < 8`
            // and all 16 bits lie in one `u64` word (`(base_ip & 63) <= 48`).
            let word = unsafe { *page.small_nonzero.add((base_ip >> 6) as usize) };
            return ((word >> (base_ip & 63)) & 0xffff) == 0;
        }
        for sub in 0..16u32 {
            if self.read64(small_pt, (base_ip + sub) * 8) != Some(0) {
                return false;
            }
        }
        true
    }

    /// Splits the valid 2 MiB PTE of PDE0 `(p0, i0)`, if it holds one ([`pde0_split::split_2m`]), with the TLB
    /// invalidates `tlb` allows: every page keeps its translation (0 for a page recorded unmapped). `Ok(true)` when
    /// it split, `Ok(false)` when the entry holds no valid 2 MiB PTE, `Err(_)` when the split did not happen or did
    /// not complete (no memory, no invalidate in this context, an invalidate that timed out, a lost record): every
    /// page of the window then still translates as before the call.
    fn split_2m_checked(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> Result<bool, SplitPrepErr> {
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        match pde0_split::split_2m(&mut entry) {
            Split2m::NotNeeded => Ok(false),
            Split2m::Split => Ok(true),
            Split2m::InvalidateFailed => Err(SplitPrepErr::TlbTimeout),
            Split2m::NoMemory | Split2m::SplitUnavailable | Split2m::UnmappedUnknown => {
                Err(SplitPrepErr::NoMemory)
            }
        }
    }

    fn split_2m(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> Option<bool> {
        self.split_2m_checked(p0, i0, tlb).ok()
    }

    /// The 4 KiB table of PDE0 `(p0, i0)`, attached if missing: to an empty entry, or beside the entry's 64 KiB table,
    /// whose big half of the dual PDE stays ([`Pde0Slot::write_pde`]). `None` without memory, or for an entry holding
    /// a valid 2 MiB PTE, which [`Self::split_2m`] gives a table instead.
    fn attach_small_table(&mut self, p0: usize, i0: u16) -> Option<usize> {
        if let Some(pt) = self.find_child(p0, i0) {
            return Some(pt);
        }
        if self.pde0_low(p0, i0)? & mmu_v2::PTE_VALID_TRUE != 0 {
            return None;
        }
        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
        let table = entry.alloc_table()?;
        entry.write_pde(table);
        if !entry.stores_ok() {
            return None;
        }
        entry.table()
    }

    /// Completes the TLB invalidate an earlier split of PDE0 `(p0, i0)` left unconfirmed, as [`pde0_split::write_4k`]
    /// does before it writes into that entry's table; `false` when `tlb` allows none or it does not complete.
    fn settle_pending_split(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> bool {
        if !self.pending_split_slot(p0, i0) {
            return true;
        }
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        if !entry.begin_split() {
            return false;
        }
        let ok = entry.invalidate();
        entry.end_split();
        if ok {
            entry.set_pending_invalidate(false);
        }
        ok
    }

    /// If PDE0 `(p0, i0)` has a valid 64 KiB PTE covering `va`, splits it into `16` 4 KiB PTEs in
    /// `small_pt` (zeroing `va`'s slot when `zero_target` is set) using stock's mandatory two-phase
    /// barrier (`580.178.04 uvm_va_block.c:7191-7268`, `620.73.04 uvm_va_block.c:6991-7070`):
    /// 1. Write `unmapped_pte_64k(v3)` (`0x18` `NO_VALID_4KB_PAGE` on V3 Hopper/Blackwell; `0x20`
    ///    `PRIVILEGE` on V2 Pascal–Ada) to `big_pt[big_idx]` and complete a GPU TLB invalidate so
    ///    the TLB never caches both the 64 KiB and 4 KiB translations for the same VA.
    /// 2. Write the `16` 4 KiB PTEs into `small_pt` and clear `big_pt[big_idx]` to `0` (`INVALID`).
    ///
    /// Returns `false` when `tlb` cannot invalidate, the table is unreadable/unwritable, or the intermediate TLB
    /// invalidate fails. A split that had started is rolled back; what of that did not land is in
    /// `pending_big_restore`. While that is unresolved its chunk is refused, and so is every other split, since only
    /// one restore can be recorded. A chunk without a valid 64 KiB PTE needs no split and is not held up by it.
    #[inline(never)]
    fn split_64k_if_valid(
        &mut self,
        p0: usize,
        i0: u16,
        va: u64,
        small_pt: usize,
        zero_target: bool,
        tlb: SplitTlb,
    ) -> bool {
        let Some(big_pt) = self.find_big_child(p0, i0) else {
            return true;
        };
        let ip = usize::from(self.indices(va).4);
        let big_idx = (ip >> 4) as u32;
        if self.pending_big_restore.is_some_and(|pending| {
            pending.big_pt as usize == big_pt && u32::from(pending.big_offset) == big_idx * 8
        }) {
            return false;
        }
        let Some(pte_64k) = self.read64(big_pt, big_idx * 8) else {
            return false;
        };
        if pte_64k & mmu_v2::PTE_VALID_TRUE == 0 {
            return true;
        }
        if self.pending_big_restore.is_some() {
            return false;
        }
        let Some(locked) = tlb.begin() else {
            return false;
        };
        // Phase 1: block 4 KiB fallback with unmapped_pte and evict cached 64 KiB TLB entries.
        if !self.write64(big_pt, big_idx * 8, mmu_v2::unmapped_pte_64k(self.v3)) {
            SplitTlb::end(locked);
            return false;
        }
        let ok = self.invalidate_for_split();
        if !ok {
            // Invalidate did not complete: restore the valid 64 KiB PTE without writing 4 KiB
            // entries, and latch `tlb_rollback_pending` so dependent GPU work cannot proceed
            // until a checked TLB invalidate evicts any cached temporary `unmapped_pte_64k` entry.
            if !self.write64(big_pt, big_idx * 8, pte_64k) {
                self.pending_big_restore = Some(PendingBigRestore {
                    big_pt: big_pt as u32,
                    small_pt: 0,
                    big_offset: (big_idx * 8) as u16,
                    small_offset: 0,
                    restore_big: true,
                    clear_small: false,
                    pte_64k,
                });
            }
            self.tlb_rollback_pending = true;
            SplitTlb::end(locked);
            return false;
        }
        // Phase 2: populate 16 x 4 KiB PTEs and switch big_pt[big_idx] from unmapped to 0 (INVALID).
        let chunk_base_ip = ip & !0xf;
        let target_sub = ip & 0xf;
        let mut ptes_4k = mem::MaybeUninit::<[u64; 16]>::uninit();
        let ptes_ptr = ptes_4k.as_mut_ptr().cast::<u64>();
        for sub in 0..16usize {
            let pte_4k = if zero_target && sub == target_sub {
                0
            } else {
                mmu_v2::split_64k_pte(pte_64k, sub, self.v3)
            };
            // SAFETY: `ptes_ptr` points to 16 contiguous `u64` slots in `ptes_4k` and `sub < 16`.
            unsafe { ptr::write(ptes_ptr.add(sub), pte_4k) };
        }
        // SAFETY: all 16 elements of `ptes_4k` were initialized in the loop above.
        let vals = unsafe { slice::from_raw_parts(ptes_ptr.cast_const(), 16) };
        let wrote_all = self.write64_batch(small_pt, (chunk_base_ip as u32) * 8, vals);
        if !wrote_all || !self.write64(big_pt, big_idx * 8, 0) {
            // The 4 KiB PTEs were never active: the 64 KiB PTE is still `unmapped_pte_64k`, and once restored it keeps
            // the MMU from reading them (580.178.04 uvm_mmu.h:211-214; uvm_va_block.c:7140-7142 writes them under a
            // valid big PTE, :6486-6488 leaves them there). So a refused clear does not hold back the restore, which
            // running channels need; it stays pending, because the next split or unmap makes the MMU read them again.
            let small_offset = (chunk_base_ip as u32) * 8;
            let small_cleared = self.zero64_batch(small_pt, small_offset, 16);
            let big_restored = self.write64(big_pt, big_idx * 8, pte_64k);
            if !small_cleared || !big_restored {
                self.pending_big_restore = Some(PendingBigRestore {
                    big_pt: big_pt as u32,
                    small_pt: small_pt as u32,
                    big_offset: (big_idx * 8) as u16,
                    small_offset: small_offset as u16,
                    restore_big: !big_restored,
                    clear_small: !small_cleared,
                    pte_64k,
                });
            }
            self.tlb_rollback_pending = true;
            SplitTlb::end(locked);
            return false;
        }
        SplitTlb::end(locked);
        true
    }

    /// Splits any valid 64 KiB PTEs covering chunks `first_chunk..=last_chunk` inside PDE0
    /// window `win_base` into `small_pt`, in ascending order. `Err`: the first chunk whose split failed.
    fn split_64k_chunks(
        &mut self,
        p0: usize,
        i0: u16,
        win_base: u64,
        small_pt: usize,
        first_chunk: usize,
        last_chunk: usize,
    ) -> Result<(), usize> {
        for chunk in first_chunk..=last_chunk {
            if !self.split_64k_if_valid(
                p0,
                i0,
                win_base + ((chunk as u64) << 16),
                small_pt,
                false,
                SplitTlb::Locked,
            ) {
                return Err(chunk);
            }
        }
        Ok(())
    }

    /// Validates that `count` 8-byte entries starting at `offset` are 8-byte aligned and fit
    /// within one 4 KiB page-table page (`all-or-nothing`, matching stock `580.178.04`
    /// `uvm_mmu.c:328-334` and sysmem `nv_rs_uvm_store64_batch_for_dev`).
    #[inline]
    fn table_batch_range_valid(offset: u32, count: u32) -> bool {
        (offset & 7) == 0
            && count
                .checked_mul(8)
                .and_then(|bytes| offset.checked_add(bytes))
                .is_some_and(|end| end <= 0x1000)
    }

    /// Validates a 4 KiB VIDMEM table range and live allocator generation once per write/batch.
    fn vid_write_area(&self, page: &PtPage, offset: u32, count: u32) -> Option<&VidArea> {
        if !Self::table_batch_range_valid(offset, count) {
            return None;
        }
        self.vid.as_ref().filter(|area| {
            area.generation == page.vid_gen
                && (!rmapi_lock_held() || vid_generation(self.gpu_id) == Some(page.vid_gen))
        })
    }

    /// Validates a 4 KiB VIDMEM table range and live allocator generation once, executes `op`
    /// against `(window, phys_addr)`, and logs via [`pt_write_failed`] on failure.
    fn with_vid_write(
        &self,
        page: &PtPage,
        offset: u32,
        count: u32,
        op: impl FnOnce(&PtWindow, u64) -> bool,
    ) -> bool {
        let written = self
            .vid_write_area(page, offset, count)
            .is_some_and(|area| op(&area.window, page.phys + u64::from(offset)));
        if !written {
            pt_write_failed(self.gpu_id, page.phys, offset);
        }
        written
    }

    /// One entry of table `page_idx`. False: not written (no such table, an offset past it, or a video memory table
    /// from another allocator than the tree's live [`VidArea`], or one its BAR1 window does not reach); logged,
    /// rate-limited ([`pt_write_failed`]). Under the RM API lock the allocator's generation now is checked too.
    fn write64(&self, page_idx: usize, offset: u32, val: u64) -> bool {
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            pt_write_failed(self.gpu_id, 0, offset);
            return false;
        };
        if page.vid() {
            return self.with_vid_write(page, offset, 1, |w, phys| {
                let ok = vid_pt_wr64(w, phys, val);
                // Fail-closed: clear bit only on confirmed zero write; set bit on any non-zero
                // write (even if BAR1 reports failure, never treat the slot as empty).
                if ok || val != 0 {
                    page.set_nonzero_bit((offset >> 3) as usize, val != 0);
                }
                ok
            });
        }
        // SAFETY: `self.dev` and `page.cpu`/`page.phys` belong to a live sysmem page-table page
        // allocated for this tree; `nv_rs_uvm_write64_for_dev` validates bounds within 4 KiB.
        unsafe {
            nv_rs_uvm_write64_for_dev(self.dev, page.cpu, page.phys, page.coherent, offset, val)
        };
        if !page.cpu.is_null() && Self::table_batch_range_valid(offset, 1) {
            page.set_nonzero_bit((offset >> 3) as usize, val != 0);
        }
        true
    }

    /// Writes `vals` contiguously starting at `first_offset` within table `page_idx`.
    ///
    /// Both VIDMEM and sysmem enforce whole-batch, all-or-nothing alignment and 4 KiB page bounds
    /// before touching hardware page tables — matching stock `580.178.04` `uvm_mmu.c:328-334`
    /// (`UVM_ASSERT((start_index + num_entries) * 8 <= phys_alloc->size)`) and sysmem
    /// `nv_rs_uvm_store64_batch_for_dev`, so invalid offsets never leave torn dual-PDE0 or truncated
    /// PTE writes. Every `SysmemPageTree` caller clamps batches within a single 4 KiB table.
    fn write64_batch(&self, page_idx: usize, first_offset: u32, vals: &[u64]) -> bool {
        if vals.is_empty() {
            return true;
        }
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            return false;
        };
        let Ok(count) = u32::try_from(vals.len()) else {
            if page.vid() {
                pt_write_failed(self.gpu_id, page.phys, first_offset);
            }
            return false;
        };
        if page.vid() {
            return self.with_vid_write(page, first_offset, count, |w, phys| {
                let ok = vid_pt_wr64_batch(w, phys, vals);
                // Fail-closed on partial failure: set bits for non-zero entries, clear zero bits
                // only when the whole batch succeeded.
                page.update_nonzero_batch((first_offset >> 3) as usize, vals, ok);
                ok
            });
        }
        if !Self::table_batch_range_valid(first_offset, count) {
            return false;
        }
        // SAFETY: `self.dev` and `page.cpu`/`page.phys` belong to a live sysmem page-table page;
        // `table_batch_range_valid` verified `first_offset` is 8-byte aligned and
        // `[first_offset, first_offset + count * 8)` fits in 4 KiB; `vals` is valid for `count`
        // `u64`s across the synchronous C call.
        unsafe {
            nv_rs_uvm_write64_batch_for_dev(
                self.dev,
                page.cpu,
                page.phys,
                page.coherent,
                first_offset,
                vals.as_ptr(),
                count,
            )
        };
        if !page.cpu.is_null() {
            page.update_nonzero_batch((first_offset >> 3) as usize, vals, true);
        }
        true
    }

    /// [`Self::write64_batch`] into a table the GPU can walk. `Err`: how many leading `vals` the failed batch may have
    /// left there, so that a rollback clears those and keeps every other translation.
    ///
    /// The BAR1 writer reports no count, but it stores whole entries in ascending order, so the committed ones are the
    /// prefix that reads back as `vals`. An entry that held that value before the call counts as committed. If an entry
    /// cannot be read, nothing is known and the whole batch counts. Today's writer (`nv_rs_pci_bar1_wc_write64_common`)
    /// can only fail before its first store; the read-back does not rely on that.
    ///
    /// The failed batch leaves its `small_nonzero` bits set, also for entries that stayed zero: until they are cleared,
    /// [`Self::small_chunk_empty`] refuses a 64 KiB PTE there and 4 KiB PTEs are used.
    fn write64_batch_live(
        &self,
        page_idx: usize,
        first_offset: u32,
        vals: &[u64],
    ) -> Result<(), usize> {
        if self.write64_batch(page_idx, first_offset, vals) {
            return Ok(());
        }
        for (i, &val) in vals.iter().enumerate() {
            match self.read64(page_idx, first_offset + (i as u32) * 8) {
                Some(found) if found == val => {}
                Some(_) => return Err(i),
                None => break,
            }
        }
        Err(vals.len())
    }

    /// Clears `count` contiguous 8-byte entries starting at `first_offset` within table `page_idx`,
    /// using the same all-or-nothing alignment and 4 KiB page-bounds contract as [`Self::write64_batch`].
    fn zero64_batch(&self, page_idx: usize, first_offset: u32, count: u32) -> bool {
        if count == 0 {
            return true;
        }
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            return false;
        };
        if page.vid() {
            return self.with_vid_write(page, first_offset, count, |w, phys| {
                let ok = vid_pt_zero64_batch(w, phys, count);
                if ok {
                    page.clear_nonzero_range((first_offset >> 3) as usize, count as usize);
                }
                ok
            });
        }
        if !Self::table_batch_range_valid(first_offset, count) {
            return false;
        }
        // SAFETY: `self.dev` and `page.cpu`/`page.phys` belong to a live sysmem page-table page;
        // `table_batch_range_valid` verified `first_offset` is 8-byte aligned and
        // `[first_offset, first_offset + count * 8)` fits in 4 KiB.
        unsafe {
            nv_rs_uvm_zero64_batch_for_dev(
                self.dev,
                page.cpu,
                page.phys,
                page.coherent,
                first_offset,
                count,
            )
        };
        if !page.cpu.is_null() {
            page.clear_nonzero_range((first_offset >> 3) as usize, count as usize);
        }
        true
    }

    /// The 8 bytes at `offset` of table `page_idx`, as [`Self::write64`] last stored them.
    ///
    /// `None`: no such table, `offset` is past it or not 8-byte aligned, or a video-memory table whose BAR1 window
    /// did not return the bytes ([`vid_pt_rd64`]). A video-memory table has a null `cpu` pointer. `None` is not an
    /// empty entry: a caller that cannot read must not treat the slot as clear.
    fn read64(&self, page_idx: usize, offset: u32) -> Option<u64> {
        let page = self.pages.as_slice().get(page_idx)?;
        if offset > 4096 - 8 || offset % 8 != 0 {
            return None;
        }
        if page.vid() {
            // Same reachability as `write64`: the tree's live window, and, under the RM API lock, the allocator
            // that handed the table out.
            let area = self.vid?;
            if area.generation != page.vid_gen
                || (rmapi_lock_held() && vid_generation(self.gpu_id) != Some(page.vid_gen))
            {
                return None;
            }
            return vid_pt_rd64(&area.window, page.phys + u64::from(offset));
        }
        // `cpu` is the table's 4 KiB kernel mapping. The GPU only reads a table: a streaming page is mapped
        // DMA_TO_DEVICE and a page swiotlb could bounce is coherent instead (uvm_node.c
        // nv_rs_uvm_alloc_pt_page_for_dev), so the CPU copy holds the last `write64`, which stores it with
        // WRITE_ONCE.
        if page.cpu.is_null() {
            return None;
        }
        Some(unsafe { ptr::read_volatile(page.cpu.cast::<u8>().add(offset as usize).cast::<u64>()) })
    }

    /// The table under `slot` of directory `parent` at `level` 0-3, allocated and pointed at if missing. A PDE0
    /// entry's 4 KiB table (level 4) is pointed at by [`pde0_split::write_4k`] through [`Pde0Slot`].
    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot) {
            return Some(i);
        }
        // no table for a slot the directory does not have
        if usize::from(slot) >= self.children(parent).len() {
            return None;
        }
        let child = self.alloc_page(level)?;
        // the array is the parent's own allocation, which the push of the child into `pages`
        // did not move; `alloc_page` keeps every index below u32::MAX and the root is 0, so
        // this records it (uvm_mmu.c:1465). Were it refused, the table would stay unlinked in
        // `pages` until `destroy`.
        if !mmu_v2::set_dir_child(self.children_mut(parent), slot, child) {
            return None;
        }
        let index = child;
        let child = self.pages.as_slice()[index];
        let pde = self.pde(child.phys, child.vid());
        let linked = if level == 4 {
            // PDE0 entries are 16 bytes: low 8 B has IS_PDE (bit 0 = 0 for PDE),
            // upper 8 B points to the 4K PTE table (the small half is laid out as a single PDE).
            // Clear low 8 B in case a 2M PTE previously lived in this slot.
            let slot_off = u32::from(slot) * 16;
            self.write64(parent, slot_off, 0) && self.write64(parent, slot_off + 8, pde)
        } else {
            self.write64(parent, u32::from(slot) * 8, pde)
        };
        if !linked {
            // Unlinked again, so the next walk does not take a table the GPU cannot reach; it stays in `pages`
            // until `destroy`.
            self.children_mut(parent)[usize::from(slot)] = 0;
            return None;
        }
        Some(index)
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PDE=0, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active || self.vid_lost {
            return HugeMapResult::NoMemory(0);
        }
        let Some((p0, i0)) = self.pde0_alloc(va) else {
            return HugeMapResult::NoMemory(0);
        };
        // a 64 KiB table holds the big half of the dual PDE (`pde0_split::write_2m` checks for a 4 KiB table)
        if self.find_big_child(p0, i0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        let pte = self.convert_leaf_pte(pte);
        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
        match pde0_split::write_2m(&mut entry, pte) {
            Write2m::HasTable => HugeMapResult::HasSubtable,
            Write2m::Written if entry.landed => HugeMapResult::Mapped,
            Write2m::Written if entry.failed_2m_live => HugeMapResult::NoMemory(PAGE_2M),
            Write2m::Written => HugeMapResult::NoMemory(0),
        }
    }

    /// Drops any `unmapped` records covering PDE0 slots `[first_slot .. first_slot + count)`.
    fn forget_unmapped_range(&mut self, p0: usize, first_slot: u16, count: u16) {
        if self.unmapped.is_empty() || count == 0 {
            return;
        }
        let end_slot = first_slot.saturating_add(count);
        for r in self.unmapped.as_mut_slice().iter_mut() {
            if r.p0 as usize == p0 && r.slot >= first_slot && r.slot < end_slot {
                r.p0 = u32::MAX;
                r.pages = [0; 8];
            }
        }
    }

    /// Clears `pending_split` flags covering PDE0 slots `[first_slot .. first_slot + count)`.
    fn clear_pending_split_range(&mut self, p0: usize, first_slot: u16, count: u16) {
        if !self.has_pending_splits || count == 0 {
            return;
        }
        for k in 0..count {
            self.set_pending_split_slot(p0, first_slot + k, false);
        }
    }

    /// Maps up to `max_windows` consecutive empty-subtable 2 MiB PDE0 slots starting at
    /// 2 MiB-aligned `va`, calling `make_raw_pte(window_idx)` for each slot, converting it with
    /// [`Self::convert_leaf_pte`], and coalescing contiguous writes within each PDE0 page via
    /// [`Pde0Batch2m`].
    ///
    /// Stops before the first slot that already holds a 4 KiB or 64 KiB subtable, returning
    /// `Ok(mapped_windows)` (`0` when the first slot has a subtable). Returns `Err(windows)` on
    /// directory allocation or page-table write failure: how many leading windows the caller must
    /// roll back, including those the failed batch may have left in place ([`Pde0Batch2m::flush`])
    /// but not staged ones that were never written.
    #[inline(never)]
    fn map_pde0_2m_run(
        &mut self,
        va: u64,
        max_windows: u64,
        mut make_raw_pte: impl FnMut(u64) -> u64,
    ) -> Result<u64, u64> {
        debug_assert_eq!(va & (PAGE_2M - 1), 0);
        if max_windows == 0 {
            return Ok(0);
        }
        if !self.active || self.vid_lost {
            return Err(0);
        }
        let mut batch = Pde0Batch2m::new();
        let mut done = 0u64;
        while done < max_windows {
            let cur_va = va + done * PAGE_2M;
            let Some((p0, start_i0)) = self.pde0_alloc(cur_va) else {
                let published = done - u64::from(batch.count);
                return Err(published);
            };
            let in_dir = (256 - u64::from(start_i0)).min(max_windows - done);
            for off in 0..in_dir {
                let slot = start_i0 + off as u16;
                if self.find_child(p0, slot).is_some() || self.find_big_child(p0, slot).is_some() {
                    let published = done - u64::from(batch.count);
                    return match batch.flush(self) {
                        Ok(()) => Ok(done),
                        Err(landed) => Err(published + landed),
                    };
                }
                let pte = self.convert_leaf_pte(make_raw_pte(done));
                let published = done - u64::from(batch.count);
                if let Err(landed) = batch.push(self, p0, slot, pte) {
                    return Err(published + landed);
                }
                done += 1;
            }
        }
        let published = done - u64::from(batch.count);
        match batch.flush(self) {
            Ok(()) => Ok(done),
            Err(landed) => Err(published + landed),
        }
    }

    /// Clears `count` contiguous empty-subtable 2 MiB PDE0 slots starting at `(p0, first_slot)`
    /// via one [`Self::zero64_batch`], dropping their `unmapped` records and `pending_split`
    /// flags (`pde0_split::unmap_2m` contract).
    #[inline(never)]
    fn clear_pde0_2m_batch(&mut self, p0: usize, first_slot: u16, count: u16) -> bool {
        if count == 0 {
            return true;
        }
        debug_assert!(usize::from(first_slot) + usize::from(count) <= 256);
        if !self.zero64_batch(p0, u32::from(first_slot) * 16, u32::from(count) * 2) {
            return false;
        }
        self.forget_unmapped_range(p0, first_slot, count);
        self.clear_pending_split_range(p0, first_slot, count);
        true
    }

    /// Unmaps `count` contiguous whole 2 MiB windows starting at PDE0 `(p0, first_slot)` within
    /// a single PDE0 page (`usize::from(first_slot) + usize::from(count) <= 256`), coalescing
    /// consecutive empty-subtable slots into one [`Self::clear_pde0_2m_batch`] call while
    /// clearing any 64 KiB and 4 KiB subtables in place.
    ///
    /// `false` when a clear failed: the run stops there, or with `best_effort` goes on with the
    /// clears after it.
    #[inline(never)]
    fn unmap_pde0_2m_run(
        &mut self,
        p0: usize,
        first_slot: u16,
        count: u16,
        best_effort: bool,
    ) -> bool {
        debug_assert!(usize::from(first_slot) + usize::from(count) <= 256);
        let mut all_ok = true;
        let mut stop = |cleared: bool| {
            all_ok &= cleared;
            !cleared && !best_effort
        };
        let mut run_start = 0u16;
        let mut run_len = 0u16;
        for off in 0..count {
            let slot = first_slot + off;
            let big_pt = self.find_big_child(p0, slot);
            let small_pt = self.find_child(p0, slot);
            if small_pt.is_none() && big_pt.is_none() {
                if run_len == 0 {
                    run_start = slot;
                }
                run_len += 1;
                continue;
            }
            if stop(self.clear_pde0_2m_batch(p0, run_start, run_len)) {
                return false;
            }
            run_len = 0;
            if let Some(bp) = big_pt
                && stop(self.clear_big_pt_range(bp, 0, 32))
            {
                return false;
            }
            // the big half of the dual PDE stays while the 64 KiB table is linked: without a 4 KiB table the
            // entry has nothing else to clear
            if let Some(table) = small_pt
                && stop(self.clear_small_pt_range(table, 0, 512))
            {
                return false;
            }
        }
        !stop(self.clear_pde0_2m_batch(p0, run_start, run_len)) && all_ok
    }

    /// The PDE0 directory of `va`, if the tree has it.
    #[cfg(test)]
    fn find_dir0(&self, va: u64) -> Option<usize> {
        let (i3, i2, i1, _, _) = self.indices(va);
        let p2 = self.find_child(self.pde3(va)?, i3)?;
        let p1 = self.find_child(p2, i2)?;
        self.find_child(p1, i1)
    }

    /// The record of unmapped pages of PDE0 entry `slot` of directory `p0`, if any.
    fn unmapped_record(&self, p0: usize, slot: u16) -> Option<usize> {
        if self.unmapped.is_empty() {
            return None;
        }
        self.unmapped
            .iter()
            .position(|r| r.p0 as usize == p0 && r.slot == slot)
    }

    /// The 4 KiB table holding the PTE of `va` and the PTE's offset in it, ready for direct PTE writes: the directories
    /// allocated, a valid 2 MiB PTE split ([`Self::split_2m`]), the 4 KiB table attached ([`Self::attach_small_table`])
    /// with a valid 64 KiB PTE covering `va` split into it, and an unconfirmed invalidate of an earlier split completed
    /// ([`Self::settle_pending_split`]). `None` when any of that failed.
    fn pte_slot_4k(&mut self, va: u64, tlb: SplitTlb) -> Option<(usize, u32)> {
        let (p0, i0) = self.pde0_alloc(va)?;
        self.split_2m(p0, i0, tlb)?;
        let pt = self.attach_small_table(p0, i0)?;
        if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
            return None;
        }
        if !self.settle_pending_split(p0, i0, tlb) {
            return None;
        }
        Some((pt, u32::from(self.indices(va).4) * 8))
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        if !self.active || self.vid_lost {
            return false;
        }
        let pte = self.convert_leaf_pte(pte);
        self.write_pte_4k_in(va, pte, SplitTlb::Locked)
    }

    /// Writes the 4 KiB PTE of `va`. Under a valid 2 MiB PTE the window is split first ([`pde0_split::write_4k`]),
    /// with the TLB invalidates `tlb` allows; when it allows none, or one does not complete, the PTE is not written,
    /// every page of the window keeps its translation, and the result is `false`. Beside a 64 KiB table the 4 KiB
    /// table is attached first and a valid 64 KiB PTE covering `va` split into it ([`Self::split_64k_if_valid`]).
    fn write_pte_4k_in(&mut self, va: u64, pte: u64, tlb: SplitTlb) -> bool {
        if !self.active || self.vid_lost || self.pending_orphan_clear.is_some() {
            return false;
        }
        let Some((p0, i0)) = self.pde0_alloc(va) else {
            return false;
        };
        if self.find_big_child(p0, i0).is_some() {
            // the big half of the dual PDE holds the 64 KiB table, so the entry holds no 2 MiB PTE
            let Some(pt) = self.attach_small_table(p0, i0) else {
                return false;
            };
            if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
                return false;
            }
        }
        let ip = self.indices(va).4;
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        matches!(
            pde0_split::write_4k(&mut entry, ip, pte),
            Write4k::Written | Write4k::Split
        ) && entry.landed
    }

    /// Writes `ptes` (already converted, [`Self::convert_leaf_pte`]) into contiguous 4 KiB
    /// PTE slots starting at `va`, all within the same 2 MiB PDE0 window.
    ///
    /// Fast paths batch all writes into ONE [`Self::write64_batch`] call:
    /// - Dual-PDE with a 64 KiB table: ensures the 4 KiB table is attached, splits any overlapped
    ///   64 KiB PTEs, then writes `ptes` via [`Self::write64_batch`].
    /// - Existing 4 KiB table with no pending split invalidate.
    /// - Empty PDE0 slot: allocates a fresh 4 KiB table, writes `ptes` before publishing the PDE.
    ///
    /// Slow path (valid 2 MiB PTE needing split, or pending split invalidate): delegates page 0 to
    /// [`pde0_split::write_4k`] so split/invalidate/rollback invariants stay in one place, then
    /// batches `ptes[1..]` into the resulting 4 KiB table.
    ///
    /// Returns `Ok(())` when every PTE landed, or `Err(landed)`: how many leading PTEs of `ptes` the
    /// caller must roll back ([`Self::write64_batch_live`]). The entries after them still hold what
    /// they held before, such as the pages of a 2 MiB PTE this call split.
    #[inline(never)]
    fn write_pte_4k_batch_converted(&mut self, va: u64, ptes: &[u64]) -> Result<(), usize> {
        if ptes.is_empty() {
            return Ok(());
        }
        if !self.active
            || self.vid_lost
            || self.pending_big_restore.is_some()
            || self.pending_orphan_clear.is_some()
        {
            return Err(0);
        }
        let (_, _, _, i0, ip) = self.indices(va);
        let start_ip = usize::from(ip);
        if ptes.len() > 512 - start_ip {
            return Err(0);
        }
        let Some((p0, _)) = self.pde0_alloc(va) else {
            return Err(0);
        };

        if self.find_big_child(p0, i0).is_some() {
            let Some(table) = self.attach_small_table(p0, i0) else {
                return Err(0);
            };
            let win_base = va & !(PAGE_2M - 1);
            let first_chunk = start_ip >> 4;
            let last_chunk = (start_ip + ptes.len() - 1) >> 4;
            if self
                .split_64k_chunks(p0, i0, win_base, table, first_chunk, last_chunk)
                .is_err()
            {
                return Err(0);
            }
            return self.write64_batch_live(table, (start_ip as u32) * 8, ptes);
        }

        if let Some(table) = self.find_child(p0, i0) {
            if !self.pending_split_slot(p0, i0) {
                return self.write64_batch_live(table, (start_ip as u32) * 8, ptes);
            }
        } else if let Some(low) = self.read64(p0, u32::from(i0) * 16)
            && (low & mmu_v2::PTE_VALID_TRUE) == 0
        {
            if usize::from(i0) >= self.children(p0).len() {
                return Err(0);
            }
            let Some(table) = self.alloc_page(4) else {
                return Err(0);
            };
            if !self.write64_batch(table, (start_ip as u32) * 8, ptes) {
                self.release_last_page(table);
                return Err(0);
            }
            let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
            entry.write_pde(table);
            if entry.landed {
                return Ok(());
            }
            // The PDE may be in place although its write failed. `write_pde` unlinked the table, so the caller's
            // rollback does not find these entries: clear them here, and have the caller invalidate the TLB.
            // If that clear is also refused, retain the orphan table so `ensure_tlb_clean` / `ensure_ready`
            // retries it and keeps the tree quarantined until its PTEs are confirmed zero and flushed.
            if !self.zero64_batch(table, (start_ip as u32) * 8, ptes.len() as u32) {
                self.pending_orphan_clear = Some(PendingOrphanClear {
                    table: table as u32,
                    offset: (start_ip as u16) * 8,
                    count: ptes.len() as u16,
                });
                self.tlb_rollback_pending = true;
            }
            return Err(ptes.len());
        }

        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Locked);
        if !matches!(
            pde0_split::write_4k(&mut entry, ip, ptes[0]),
            Write4k::Written | Write4k::Split
        ) || !entry.landed
        {
            return Err(0);
        }
        if ptes.len() > 1 {
            let Some(table) = self.find_child(p0, i0) else {
                return Err(1);
            };
            // `ptes[0]` already landed, so a failure rolls it back too.
            return self
                .write64_batch_live(table, ((start_ip + 1) as u32) * 8, &ptes[1..])
                .map_err(|landed| landed + 1);
        }
        Ok(())
    }

    /// `raw` in the form this tree's GPU takes for a leaf PTE ([`Self::ga10x_leaf`]).
    #[inline]
    fn convert_leaf_pte(&self, raw: u64) -> u64 {
        #[cfg(not(nv_rs_edu_guest))]
        if self.ga10x_leaf {
            return crate::gsp_route::ga10x_kind(raw, self.v3);
        }
        raw
    }

    /// Maps `pages` contiguous 4 KiB pages starting at `va` using `make_raw_pte(index)` in
    /// 2 MiB-clipped batches of up to `64` PTEs via [`Self::write_pte_4k_batch_converted`].
    /// Returns `Err(mapped_pages)` on write/allocation failure: the leading pages to roll back,
    /// including those of the failing batch that landed.
    #[inline(never)]
    fn map_4k_pages_batched(
        &mut self,
        va: u64,
        pages: u64,
        mut make_raw_pte: impl FnMut(u64) -> u64,
    ) -> Result<(), u64> {
        let mut buf = mem::MaybeUninit::<[u64; 64]>::uninit();
        let base_ptr = buf.as_mut_ptr().cast::<u64>();
        let mut done = 0u64;
        while done < pages {
            let cur_va = va + done * PAGE_4K;
            let page_in_pt = (cur_va & (PAGE_2M - 1)) / PAGE_4K;
            let n = (512 - page_in_pt).min(pages - done).min(64) as usize;
            for i in 0..n {
                let pte = self.convert_leaf_pte(make_raw_pte(done + i as u64));
                // SAFETY: `base_ptr` points to 64 contiguous `u64` slots in `buf` and `i < n <= 64`.
                unsafe { ptr::write(base_ptr.add(i), pte) };
            }
            // SAFETY: the first `n` elements of `buf` were initialized in the loop above.
            let vals = unsafe { slice::from_raw_parts(base_ptr.cast_const(), n) };
            if let Err(partial) = self.write_pte_4k_batch_converted(cur_va, vals) {
                return Err(done + partial as u64);
            }
            done += n as u64;
        }
        Ok(())
    }

    fn sysmem_pte_template(&self, prot: Protection, cached: bool, kind: u64) -> u64 {
        self.convert_leaf_pte(mmu_v2::make_pte_4k_kind(0, false, prot, cached, kind))
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        self.write_pte_4k(
            va,
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind),
        )
    }

    /// UVM's default kind: pitch, which [`crate::gsp_route::ga10x_kind`] makes GENERIC_MEMORY from Turing on.
    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        self.map_page_4k_kind(va, phys, is_video, prot, cached, mmu_v2::PTE_KIND_PITCH)
    }

    /// [`Self::map_page_4k`] of system memory from a caller that cannot call `flush_gpu_tlb` directly ([`SplitTlb`]).
    fn map_page_4k_in(
        &mut self,
        va: u64,
        phys: u64,
        prot: Protection,
        cached: bool,
        tlb: SplitTlb,
    ) -> bool {
        self.map_page_4k_at(va, phys, false, prot, cached, tlb)
    }

    /// [`Self::map_page_4k_in`] for a page in system memory (`phys` a DMA address) or, with `is_video`, in video
    /// memory (`phys` an offset): an HMM page migrated to the GPU (H4c).
    fn map_page_4k_at(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        tlb: SplitTlb,
    ) -> bool {
        let pte = self.convert_leaf_pte(mmu_v2::make_pte_4k_kind(
            phys,
            is_video,
            prot,
            cached,
            mmu_v2::PTE_KIND_PITCH,
        ));
        self.write_pte_4k_in(va, pte, tlb)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        self.write_pte_4k(va, mmu_v2::make_sked_reflected_pte())
    }

    /// Unmaps the 4 KiB page of `va` under `nv_rs_rmapi_lock` ([`Self::unmap_page_4k_in`]).
    fn unmap_page_4k(&mut self, va: u64) -> bool {
        self.unmap_page_4k_in(va, SplitTlb::Locked)
    }

    /// Unmaps the 4 KiB page of `va`. Beside a 64 KiB table a valid 64 KiB PTE covering it is split
    /// into the 4 KiB table first using `tlb` ([`Self::split_64k_if_valid`]), with the page written
    /// 0. Otherwise [`pde0_split::unmap_4k_now`]: the PTE is written 0, or, under a valid 2 MiB PTE,
    /// the window is split (or cleared when split is unavailable), so the page is unmapped once the
    /// caller flushes the TLB. `false` when the 4 KiB table or intermediate TLB invalidate for the
    /// 64 KiB split failed, or when the entry could not be read or a store into it failed: the page
    /// may then keep its translation.
    fn unmap_page_4k_in(&mut self, va: u64, tlb: SplitTlb) -> bool {
        let Some((p0, i0)) = self.pde0_of(va) else {
            return true;
        };
        let ip = self.indices(va).4;
        if let Some(bp) = self.find_big_child(p0, i0) {
            let pt = match self.find_child(p0, i0) {
                Some(pt) => pt,
                None => {
                    let Some(pte_64k) = self.read64(bp, u32::from(ip >> 4) * 8) else {
                        return false;
                    };
                    if pte_64k & mmu_v2::PTE_VALID_TRUE == 0 {
                        return true;
                    }
                    if tlb == SplitTlb::Unavailable {
                        return false;
                    }
                    let Some(pt) = self.attach_small_table(p0, i0) else {
                        return false;
                    };
                    pt
                }
            };
            if !self.split_64k_if_valid(p0, i0, va, pt, true, tlb) {
                return false;
            }
            return self.write64(pt, u32::from(ip) * 8, 0);
        }
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        // `NoMemory` is not a failure here: the whole window was cleared instead of split.
        pde0_split::unmap_4k_now(&mut entry, ip) != Unmap4k::Unreadable && entry.landed
    }

    /// Pre-splits any 2 MiB (when `split_2m`) or 64 KiB PTE at `va` that is only partially covered by `remain`
    /// bytes, setting `*changed = true` whenever a 64 KiB split rewrote a PDE or PTE. A 2 MiB PTE is split only when
    /// `tlb` allows the split's invalidates ([`Self::split_2m`], which completes its own); without them an unmap
    /// records the pages it unmaps under the 2 MiB PTE instead ([`pde0_split::unmap_4k`]).
    fn prepare_partial_unmap_at(
        &mut self,
        va: u64,
        remain: u64,
        split_2m: bool,
        tlb: SplitTlb,
        changed: &mut bool,
    ) -> Result<(), SplitPrepErr> {
        let Some((p0, i0)) = self.pde0_of(va) else {
            return Ok(());
        };
        if split_2m && tlb != SplitTlb::Unavailable {
            let _ = self.split_2m_checked(p0, i0, tlb)?;
        }
        if ((va & (PAGE_64K - 1)) != 0 || remain < PAGE_64K)
            && let Some(bp) = self.find_big_child(p0, i0)
        {
            let ip = usize::from(self.indices(va).4);
            let big_idx = (ip >> 4) as u32;
            let Some(pte_64k) = self.read64(bp, big_idx * 8) else {
                return Err(SplitPrepErr::NoMemory);
            };
            if pte_64k & mmu_v2::PTE_VALID_TRUE != 0 {
                if tlb == SplitTlb::Unavailable {
                    return Err(SplitPrepErr::TlbTimeout);
                }
                let had_small = self.find_child(p0, i0).is_some();
                let Some(pt) = self.attach_small_table(p0, i0) else {
                    return Err(SplitPrepErr::NoMemory);
                };
                if !had_small {
                    *changed = true;
                }
                if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
                    return Err(SplitPrepErr::TlbTimeout);
                }
                *changed = true;
            }
        }
        Ok(())
    }

    /// Shared boundary pre-split helper: splits partial 2 MiB boundaries when `allow_2m_split` is
    /// set and partial 64 KiB boundaries using `tlb`.
    fn prepare_unmap_boundaries_opt(
        &mut self,
        base: u64,
        length: u64,
        allow_2m_split: bool,
        tlb: SplitTlb,
    ) -> (Result<(), SplitPrepErr>, bool) {
        if !self.active || length == 0 {
            return (Ok(()), false);
        }
        let mut changed = false;
        if self.pending_big_restore.is_some() {
            if self.retry_pending_big_restore().is_err() {
                return (Err(SplitPrepErr::NoMemory), false);
            }
            changed = true;
        }
        let head_partial_2m = allow_2m_split && ((base & (PAGE_2M - 1)) != 0 || length < PAGE_2M);
        if let Err(err) =
            self.prepare_partial_unmap_at(base, length, head_partial_2m, tlb, &mut changed)
        {
            return (Err(err), changed);
        }
        let end_inclusive = base.saturating_add(length - 1);
        let tail_2m = end_inclusive & !(PAGE_2M - 1);
        if tail_2m > base {
            let tail_2m_remain = end_inclusive - tail_2m + 1;
            if tail_2m_remain < PAGE_2M
                && let Err(err) = self.prepare_partial_unmap_at(
                    tail_2m,
                    tail_2m_remain,
                    allow_2m_split,
                    tlb,
                    &mut changed,
                )
            {
                return (Err(err), changed);
            }
        }
        let tail_64k = end_inclusive & !(PAGE_64K - 1);
        if tail_64k > base {
            let tail_64k_remain = end_inclusive - tail_64k + 1;
            let in_partial_2m = tail_2m <= base || (end_inclusive - tail_2m + 1) < PAGE_2M;
            if tail_64k_remain < PAGE_64K
                && in_partial_2m
                && let Err(err) = self.prepare_partial_unmap_at(
                    tail_64k,
                    tail_64k_remain,
                    false,
                    tlb,
                    &mut changed,
                )
            {
                return (Err(err), changed);
            }
        }
        (Ok(()), changed)
    }

    /// Pre-splits any 2 MiB or 64 KiB PTE covering the partial head or tail boundaries of
    /// `[base, base + length)` into 4 KiB PTEs without modifying any mapped translations
    /// (2 MiB PTEs only when `tlb` allows the split's invalidates: [`Self::prepare_partial_unmap_at`]).
    /// Returns `(res, changed)` so callers invalidate TLBs iff a 64 KiB split rewrote a PDE/PTE
    /// (including when an earlier boundary split succeeded before a later failure) and distinguish
    /// allocation OOM from split intermediate-invalidate timeout.
    fn prepare_unmap_boundaries(
        &mut self,
        base: u64,
        length: u64,
        tlb: SplitTlb,
    ) -> (Result<(), SplitPrepErr>, bool) {
        self.prepare_unmap_boundaries_opt(base, length, true, tlb)
    }

    /// Reserves unpublished page-table directories (`PDE3..PDE0`) and leaf page tables that
    /// `map_external` may allocate across `[base, base + length)` before any existing translation
    /// is cleared, without publishing empty directories/leaf tables into the live GPU tree:
    /// - every missing directory level (`PDE3..PDE0`) intersecting `[base, base + length)` is
    ///   reserved in [`Self::reserved_pages`] (deduplicated per distinct parent index) and
    ///   `self.pages` capacity is pre-reserved so installation cannot fail on page-table OOM;
    /// - a slot that already has a 4 KiB `small_pt` needs no further leaf reservation (sysmem
    ///   64 KiB promotion falls back to `small_pt` on OOM);
    /// - a `big_pt`-only slot whose covered sub-range `[win_start, win_start + win_len)` is
    ///   64 KiB aligned and satisfies `can_replace_as_64k(win_start, win_len)` reuses `big_pt`
    ///   without reserving a 4 KiB leaf; otherwise an unpublished 4 KiB leaf is reserved;
    /// - a valid 2 MiB leaf partially overlapped by `[base, base + length)` is split via
    ///   [`Self::split_2m_checked`] (the caller holds `nv_rs_rmapi_lock`); a full-window 2 MiB
    ///   leaf stays intact so unmap clears it directly and `map_external` keeps the 2 MiB leaf
    ///   path open even if a DMA peek missed (reserving an unpublished leaf fallback only when
    ///   `can_replace_as_2m(va)` is `false`);
    /// - an empty or absent PDE0 slot reserves no leaf when `full_window && can_replace_as_2m(va)`,
    ///   reserves a dedicated `RESERVED_BIG_LEAF_LEVEL` page when `aligned_64k &&
    ///   can_replace_as_64k(win_start, win_len)`, or reserves an unpublished 4 KiB fallback leaf
    ///   otherwise (leaving the PDE0 slot unattached so a 2 MiB leaf can still be written if DMA
    ///   turns out 2 MiB contiguous at install time).
    ///
    /// On OOM, rolls back every unpublished reservation added by this call so aborted multi-GPU
    /// preflight leaves zero leaked tables. Returns `(res, changed)`.
    fn prepare_replace_small_tables(
        &mut self,
        base: u64,
        length: u64,
        mut can_replace_as_2m: impl FnMut(u64) -> bool,
        mut can_replace_as_64k: impl FnMut(u64, u64) -> bool,
    ) -> (Result<(), SplitPrepErr>, bool) {
        if !self.active || length == 0 {
            return (Ok(()), false);
        }
        let mut need = [0usize; 6];
        let mut last_l0: Option<u16> = None;
        let mut last_l1: Option<(u16, u16)> = None;
        let mut last_l2: Option<(u16, u16, u16)> = None;
        let mut last_l3: Option<(u16, u16, u16, u16)> = None;
        let end = base.saturating_add(length - 1);
        let mut va = base & !(PAGE_2M - 1);
        loop {
            let i4 = if self.v3 {
                mmu_v3::va_indices_4k(va).0
            } else {
                0
            };
            let (i3, i2, i1, i0, _) = self.indices(va);
            let p3 = self.pde3(va);
            if p3.is_none() && last_l0 != Some(i4) {
                need[0] += 1;
                last_l0 = Some(i4);
            }
            let p2 = p3.and_then(|p| self.find_child(p, i3));
            if p2.is_none() && last_l1 != Some((i4, i3)) {
                need[1] += 1;
                last_l1 = Some((i4, i3));
            }
            let p1 = p2.and_then(|p| self.find_child(p, i2));
            if p1.is_none() && last_l2 != Some((i4, i3, i2)) {
                need[2] += 1;
                last_l2 = Some((i4, i3, i2));
            }
            let p0 = p1.and_then(|p| self.find_child(p, i1));
            if p0.is_none() && last_l3 != Some((i4, i3, i2, i1)) {
                need[3] += 1;
                last_l3 = Some((i4, i3, i2, i1));
            }

            let has_small = p0.is_some_and(|p0| self.find_child(p0, i0).is_some());
            if !has_small {
                let win_start = va.max(base);
                let win_end = va.saturating_add(PAGE_2M - 1).min(end);
                let win_len = win_end - win_start + 1;
                let full_window = va >= base
                    && va
                        .checked_add(PAGE_2M - 1)
                        .is_some_and(|w_end| w_end <= end);
                let aligned_64k =
                    (win_start & (PAGE_64K - 1)) == 0 && (win_len & (PAGE_64K - 1)) == 0;
                let has_big = p0.is_some_and(|p0| self.find_big_child(p0, i0).is_some());
                let valid_2m = match p0 {
                    Some(p0) if !has_big => {
                        let Some(low) = self.pde0_low(p0, i0) else {
                            return (Err(SplitPrepErr::NoMemory), false);
                        };
                        (low & mmu_v2::PTE_VALID_TRUE) != 0
                    }
                    _ => false,
                };
                if has_big {
                    if !aligned_64k || !can_replace_as_64k(win_start, win_len) {
                        need[4] += 1;
                    }
                } else if valid_2m && !full_window {
                    if let Err(err) = self.split_2m_checked(p0.unwrap(), i0, SplitTlb::Locked) {
                        return (Err(err), false);
                    }
                } else if full_window && can_replace_as_2m(va) {
                    // Full 2 MiB leaf replacement writes directly into PDE0: no leaf table needed.
                } else if aligned_64k && can_replace_as_64k(win_start, win_len) {
                    need[usize::from(RESERVED_BIG_LEAF_LEVEL)] += 1;
                } else {
                    need[4] += 1;
                }
            }
            let Some(next) = va.checked_add(PAGE_2M) else {
                break;
            };
            if next > end {
                break;
            }
            va = next;
        }
        if !self.reserve_pages_for_levels(&need) {
            return (Err(SplitPrepErr::NoMemory), false);
        }
        (Ok(()), false)
    }

    /// Unmaps `[base, base + length)` under `nv_rs_rmapi_lock` ([`Self::unmap_range_in`]).
    fn unmap_range(&mut self, base: u64, length: u64) -> bool {
        self.unmap_range_in(base, length, SplitTlb::Locked)
    }

    /// Unmaps `[base, base + length)` before its host pages go back to Linux. Where the range is not made of whole
    /// 64 KiB chunks, [`Self::unmap_range_in`] only records the pages it unmaps under a 2 MiB PTE, and that PTE keeps
    /// reaching them. So a 2 MiB PTE that also maps pages outside the range is split first. `false` leaves the backing
    /// to be kept until a later try.
    fn unmap_range_for_free(&mut self, base: u64, length: u64, tlb: SplitTlb) -> bool {
        self.prepare_unmap_boundaries(base, length, tlb).0.is_ok()
            && self.unmap_range_in(base, length, tlb)
    }

    /// Best-effort teardown variant of [`Self::unmap_range`]: continues clearing subsequent
    /// windows and chunks in `[base, base + length)` even when boundary preparation or an earlier
    /// chunk fails, while still returning `false` if any clear of this range could not be confirmed.
    fn unmap_range_best_effort(&mut self, base: u64, length: u64) -> bool {
        self.unmap_range_with(base, length, SplitTlb::Locked, true)
    }

    /// Unmaps `[va, va + length)` of a channel resource, global context buffer or SKED-reflected range. No caller can
    /// retry the clear, so one that is not confirmed latches `clear_refused` (which a later TLB flush alone
    /// cannot clear) and the GPU VA space stays quarantined until teardown/replacement (stock divergence SD-82).
    fn clear_channel_range(&mut self, va: u64, length: u64) {
        if length > 0 && !self.unmap_range_best_effort(va, length) {
            self.note_refused_clear();
        }
    }

    /// PTEs that no caller clears again may still be valid (stock divergence SD-82).
    fn note_refused_clear(&mut self) {
        self.clear_refused = true;
        self.tlb_rollback_pending = true;
    }

    /// Unmaps `[base, base + length)`: whole 2 MiB windows, all those of one PDE0 directory together
    /// ([`Self::unmap_pde0_2m_run`]), 64 KiB chunks of a window with a 64 KiB or 4 KiB table, and 4 KiB pages
    /// ([`Self::unmap_page_4k_in`]). A 64 KiB PTE the range covers only in part is split first using `tlb`; a 2 MiB PTE
    /// is not split here, its pages are recorded instead. `false` when a 4 KiB table, intermediate 64 KiB split
    /// invalidate, clear, or record failed: any 64 KiB split failing leaves the range unchanged, a clear or record
    /// failing leaves the part before it unmapped.
    fn unmap_range_in(&mut self, base: u64, length: u64, tlb: SplitTlb) -> bool {
        self.unmap_range_with(base, length, tlb, false)
    }

    fn clear_big_pt_range(&mut self, big_pt: usize, first_offset: u32, count: u32) -> bool {
        let ok = self.zero64_batch(big_pt, first_offset, count);
        if let Some(mut pending) = self.pending_big_restore
            && pending.big_pt as usize == big_pt
        {
            let off = u32::from(pending.big_offset);
            if off >= first_offset && (off - first_offset) / 8 < count {
                // This 64 KiB chunk is being unmapped: never reinstate the stale valid PTE.
                pending.pte_64k = 0;
                if ok {
                    pending.restore_big = false;
                    self.tlb_rollback_pending = true;
                } else {
                    pending.restore_big = true;
                }
                self.pending_big_restore =
                    (pending.restore_big || pending.clear_small).then_some(pending);
            }
        }
        ok
    }

    fn clear_small_pt_range(&mut self, small_pt: usize, first_offset: u32, count: u32) -> bool {
        let ok = self.zero64_batch(small_pt, first_offset, count);
        if ok
            && let Some(mut pending) = self.pending_big_restore
            && pending.clear_small
            && pending.small_pt as usize == small_pt
        {
            let off = u32::from(pending.small_offset);
            if off >= first_offset && (off - first_offset) / 8 + 16 <= count {
                pending.clear_small = false;
                self.tlb_rollback_pending = true;
                self.pending_big_restore =
                    (pending.restore_big || pending.clear_small).then_some(pending);
            }
        }
        ok
    }

    fn unmap_range_with(
        &mut self,
        base: u64,
        length: u64,
        tlb: SplitTlb,
        best_effort: bool,
    ) -> bool {
        // Best effort reports the clears of this range only: a boundary not split here is split, or reported, by
        // `unmap_page_4k_in`, and an older split's restore that failed again stays in `pending_big_restore`, which
        // keeps the tree quarantined by itself until it lands.
        if self
            .prepare_unmap_boundaries_opt(base, length, false, tlb)
            .0
            .is_err()
            && !best_effort
        {
            return false;
        }
        if !self.active || length == 0 {
            return true;
        }
        // Every clear of the range goes through this: a failed one is reported, and `true` stops the unmap there,
        // unless it is best effort.
        let mut all_ok = true;
        let mut stop = |cleared: bool| {
            all_ok &= cleared;
            !cleared && !best_effort
        };
        let mut cur = 0u64;
        while cur < length {
            let va = base.wrapping_add(cur);
            if (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
                let i0 = self.indices(va).3;
                let n_2m = ((length - cur) / PAGE_2M).min(256 - u64::from(i0)) as u16;
                if let Some((p0, slot)) = self.pde0_of(va) {
                    debug_assert_eq!(slot, i0);
                    if stop(self.unmap_pde0_2m_run(p0, slot, n_2m, best_effort)) {
                        return false;
                    }
                }
                cur += u64::from(n_2m) * PAGE_2M;
            } else if (va & (PAGE_64K - 1)) == 0 && (length - cur) >= PAGE_64K {
                let (_, _, _, i0, ip) = self.indices(va);
                let chunk_in_pt = u64::from(ip >> 4);
                let n_chunks = ((length - cur) / PAGE_64K).min(32 - chunk_in_pt);
                if let Some((p0, _)) = self.pde0_of(va) {
                    let small_pt = self.find_child(p0, i0);
                    let big_pt = self.find_big_child(p0, i0);
                    if small_pt.is_none() && big_pt.is_none() {
                        // a 2 MiB PTE (each page recorded) or nothing
                        for j in 0..(n_chunks * 16) {
                            if stop(self.unmap_page_4k_in(va.wrapping_add(j * PAGE_4K), tlb)) {
                                return false;
                            }
                        }
                    } else {
                        if let Some(bp) = big_pt
                            && stop(self.clear_big_pt_range(
                                bp,
                                (chunk_in_pt as u32) * 8,
                                n_chunks as u32,
                            ))
                        {
                            return false;
                        }
                        if let Some(sp) = small_pt
                            && stop(self.clear_small_pt_range(
                                sp,
                                u32::from(ip) * 8,
                                (n_chunks as u32) * 16,
                            ))
                        {
                            return false;
                        }
                    }
                }
                cur += n_chunks * PAGE_64K;
            } else {
                let (_, _, _, i0, ip) = self.indices(va);
                let page_in_pt = u64::from(ip);
                let remain_in_window = 512 - page_in_pt;
                let remain_pages = (length - cur).div_ceil(PAGE_4K);
                let n = remain_pages.min(remain_in_window);
                if let Some((p0, _)) = self.pde0_of(va) {
                    if self.find_big_child(p0, i0).is_some() {
                        if stop(self.unmap_page_4k_in(va, tlb)) {
                            return false;
                        }
                        cur += PAGE_4K;
                        continue;
                    }
                    if let Some(table) = self.find_child(p0, i0) {
                        if stop(self.zero64_batch(table, (page_in_pt as u32) * 8, n as u32)) {
                            return false;
                        }
                    } else {
                        // an entry that cannot be read may still map these pages
                        let low = self.read64(p0, u32::from(i0) * 16);
                        if stop(low.is_some()) {
                            return false;
                        }
                        if low.is_some_and(|low| (low & mmu_v2::PTE_VALID_TRUE) != 0) {
                            let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
                            for k in 0..n {
                                let done = pde0_split::unmap_4k(&mut entry, ip + k as u16);
                                if stop(!matches!(done, Unmap4k::NoMemory | Unmap4k::Unreadable)) {
                                    return false;
                                }
                            }
                            if stop(entry.landed) {
                                return false;
                            }
                        }
                    }
                }
                cur = cur.saturating_add(n * PAGE_4K);
            }
        }
        all_ok
    }

    fn pending_split_slot(&self, p0: usize, slot: u16) -> bool {
        let Some(page) = self.pages.as_slice().get(p0) else {
            return false;
        };
        if page.pending_split.is_null() || slot >= 512 {
            return false;
        }
        let word = unsafe { *page.pending_split.add(usize::from(slot / 64)) };
        (word >> (slot % 64)) & 1 != 0
    }

    fn set_pending_split_slot(&mut self, p0: usize, slot: u16, pending: bool) {
        let Some(page) = self.pages.as_slice().get(p0) else {
            return;
        };
        if page.pending_split.is_null() || slot >= 512 {
            return;
        }
        unsafe {
            let word_ptr = page.pending_split.add(usize::from(slot / 64));
            let mask = 1u64 << (slot % 64);
            if pending {
                *word_ptr |= mask;
                self.has_pending_splits = true;
            } else {
                *word_ptr &= !mask;
            }
        }
    }

    fn clear_all_pending_splits(&mut self) {
        if !self.has_pending_splits {
            return;
        }
        for page in self.pages.iter() {
            if !page.pending_split.is_null() {
                for w in 0..8 {
                    unsafe { *page.pending_split.add(w) = 0 };
                }
            }
        }
        self.has_pending_splits = false;
    }

    fn has_any_pending_split(&self) -> bool {
        if !self.has_pending_splits {
            return false;
        }
        for page in self.pages.iter() {
            if !page.pending_split.is_null() {
                for w in 0..8 {
                    if unsafe { *page.pending_split.add(w) } != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether an earlier failure still owes a page table write or a TLB invalidate, which [`Self::ensure_tlb_clean`]
    /// tries again.
    fn rollback_pending(&self) -> bool {
        self.tlb_rollback_pending
            || self.pending_big_restore.is_some()
            || self.pending_orphan_clear.is_some()
    }

    fn is_quarantined(&self) -> bool {
        self.rollback_pending()
            || self.pdb_detached
            || self.quarantine_unset_pending
            || self.clear_refused
    }

    #[inline(never)]
    fn retry_pending_big_restore(&mut self) -> Result<(), NvStatus> {
        let Some(mut pending) = self.pending_big_restore else {
            return Ok(());
        };
        if pending.clear_small {
            if !self.zero64_batch(pending.small_pt as usize, u32::from(pending.small_offset), 16) {
                return Err(status::NO_MEMORY);
            }
            pending.clear_small = false;
            self.pending_big_restore = Some(pending);
        }
        if pending.restore_big
            && !self.write64(
                pending.big_pt as usize,
                u32::from(pending.big_offset),
                pending.pte_64k,
            )
        {
            return Err(status::NO_MEMORY);
        }
        self.pending_big_restore = None;
        self.tlb_rollback_pending = true;
        Ok(())
    }

    #[inline(never)]
    fn retry_pending_orphan_clear(&mut self) -> Result<(), NvStatus> {
        let Some(pending) = self.pending_orphan_clear else {
            return Ok(());
        };
        if !self.zero64_batch(
            pending.table as usize,
            u32::from(pending.offset),
            u32::from(pending.count),
        ) {
            return Err(status::NO_MEMORY);
        }
        self.pending_orphan_clear = None;
        self.tlb_rollback_pending = true;
        Ok(())
    }

    /// After a confirmed invalidate of the whole tree (`root_phys`), or for a tree without a GPU: nothing that
    /// waited for one is open any more, an older [`Self::tlb_flush_needed`] included. Every PTE store that stands for
    /// came earlier under `nv_rs_uvm_lock`.
    fn note_tlb_invalidated(&mut self) {
        self.clear_all_pending_splits();
        self.tlb_rollback_pending = false;
        self.channel_tlb_dirty = false;
        self.tlb_flush_needed = false;
    }

    /// Completes one checked GPU TLB invalidate while `nv_rs_rmapi_lock` is held, shared by both
    /// 2 MiB splits ([`Pde0Slot::invalidate`]) and 64 KiB splits ([`Self::split_64k_if_valid`]).
    fn invalidate_for_split(&mut self) -> bool {
        #[cfg(test)]
        let ok = {
            tests::run_tlb_invalidate_hook();
            tests::SPLIT_TLB_OK
                .with(core::cell::Cell::get)
                .or_else(tests::tlb_invalidate_result)
                // SAFETY: the test thread stands in for the holder of `nv_rs_rmapi_lock`.
                .unwrap_or_else(|| unsafe {
                    rmapi_node::flush_gpu_tlb_completed(self.gpu_id, self.root_phys)
                })
        };
        #[cfg(not(test))]
        // SAFETY: `nv_rs_rmapi_lock` is held, as this function requires.
        let ok = unsafe { rmapi_node::flush_gpu_tlb_completed(self.gpu_id, self.root_phys) };
        if ok {
            self.note_tlb_invalidated();
        }
        ok
    }

    fn flush_prepare_tlb_checked(&mut self) -> Result<(), NvStatus> {
        #[cfg(test)]
        if tests::tlb_invalidate_result().is_some() {
            return self.flush_tlb_checked();
        }
        if self.gpu_id == 0 {
            self.note_tlb_invalidated();
            return Ok(());
        }
        self.flush_tlb_checked()
    }

    fn flush_tlb_checked(&mut self) -> Result<(), NvStatus> {
        #[cfg(test)]
        let res = {
            tests::run_tlb_invalidate_hook();
            match tests::tlb_invalidate_result() {
                Some(true) => Ok(()),
                Some(false) => Err(nv_rs_core::rmapi::status::TIMEOUT),
                // SAFETY: the test thread stands in for the holder of the RM API node lock.
                None => unsafe { rmapi_node::flush_gpu_tlb_checked(self.gpu_id, self.root_phys) },
            }
        };
        #[cfg(not(test))]
        // SAFETY: the caller holds the RM API node lock, under which the live engines are used. `.mmap` gets here only
        // after it could take that lock (`eager_trees_ready_trylock`); its own flushes and those of `vm_ops->close` go
        // through `managed_tlb_flushed`, which only tries the lock.
        let res = unsafe { rmapi_node::flush_gpu_tlb_checked(self.gpu_id, self.root_phys) };
        if res.is_ok() {
            self.note_tlb_invalidated();
        }
        res
    }

    /// [`Self::flush_tlb_checked`] for a caller that cannot fail or roll back any further (a rollback, an unmap, a
    /// finished bind): an invalidate that does not complete is latched, and [`Self::ensure_tlb_clean`] retries it
    /// when a later request asks whether the VA space is ready (stock divergence SD-82).
    fn flush_rollback_tlb(&mut self) {
        if self.flush_tlb_checked().is_err() {
            self.tlb_rollback_pending = true;
        }
    }

    fn ensure_tlb_clean(&mut self) -> Result<(), NvStatus> {
        self.retry_pending_big_restore()?;
        self.retry_pending_orphan_clear()?;
        if !self.tlb_rollback_pending {
            return Ok(());
        }
        self.flush_tlb_checked()
    }

    fn ensure_ready(&mut self) -> Result<(), NvStatus> {
        self.ensure_tlb_clean()?;
        if self.pdb_detached || self.quarantine_unset_pending || self.clear_refused {
            return Err(status::INVALID_STATE);
        }
        Ok(())
    }
}

/// Where a 2 MiB PTE split ([`pde0_split::write_4k`]) gets its two TLB invalidates (`flush_gpu_tlb_completed`, which
/// needs `nv_rs_rmapi_lock`) in the caller's context.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitTlb {
    /// The caller holds `nv_rs_rmapi_lock`: every UVM ioctl (uvm_node.c takes it before the UVM lock).
    Locked,
    /// `.mmap` runs under `mmap_lock` with only the UVM lock (uvm_node.c lock order: rmapi, then UVM): the split
    /// only tries `nv_rs_rmapi_lock`, as `flush_gpu_tlb_trylock` does, and does not run without it.
    TryLock,
    /// The replayable-fault mapper runs inside `rmapi_node::service_replayable_faults`, which holds the engines'
    /// state that `flush_gpu_tlb` takes: no split.
    Unavailable,
}

impl SplitTlb {
    /// Acquires `nv_rs_rmapi_lock` if needed for a split invalidate; returns `Some(locked)` where
    /// `locked` tells [`Self::end`] whether this call took the lock, or `None` if unavailable.
    fn begin(self) -> Option<bool> {
        match self {
            Self::Locked => Some(false),
            Self::TryLock => (unsafe { nv_rs_rmapi_node_trylock() } != 0).then_some(true),
            Self::Unavailable => None,
        }
    }

    fn end(locked: bool) {
        if locked {
            unsafe { nv_rs_rmapi_node_unlock() };
        }
    }
}

/// Number of contiguous 2 MiB PDE0 slots staged per BAR1 WC `write64_batch` (`16` slots = `32`
/// `u64` words = `256 B` stack buffer, covering `32 MiB` per `sfence`).
const PDE0_2M_BATCH_SLOTS: usize = 16;

/// Accumulator for contiguous empty-subtable 2 MiB PDE0 slot writes within one PDE0 page.
/// Each staged slot occupies two `u64` words `[pte, 0]` (`16 B`), matching [`Pde0Slot::write_2m`].
struct Pde0Batch2m {
    buf: mem::MaybeUninit<[u64; PDE0_2M_BATCH_SLOTS * 2]>,
    p0: usize,
    first_slot: u16,
    count: u16,
}

impl Pde0Batch2m {
    const fn new() -> Self {
        Self {
            buf: mem::MaybeUninit::uninit(),
            p0: 0,
            first_slot: 0,
            count: 0,
        }
    }

    #[inline]
    const fn pending_bytes(&self) -> u64 {
        (self.count as u64) * PAGE_2M
    }

    /// Flushes all staged `[pte, 0]` pairs into `tree` via one [`SysmemPageTree::write64_batch_live`]
    /// and drops any `unmapped` records for those slots (`pde0_split::write_2m` contract).
    /// Always resets `self.count = 0`.
    ///
    /// `Err(windows)` if the tree is inactive, lost its VIDMEM, or the write failed: how many leading
    /// staged windows may have their PTE in place, which the caller must roll back with the windows
    /// before them. The `unmapped` records are kept then: a window that was not written still holds
    /// its old PTE, and the rollback's clear drops the record of one that was.
    #[inline(never)]
    fn flush(&mut self, tree: &mut SysmemPageTree) -> Result<(), u64> {
        if self.count == 0 {
            return Ok(());
        }
        let p0 = self.p0;
        let first_slot = self.first_slot;
        let count = self.count;
        self.count = 0;
        debug_assert!(usize::from(count) <= PDE0_2M_BATCH_SLOTS);
        debug_assert!(usize::from(first_slot) + usize::from(count) <= 256);
        if !tree.active || tree.vid_lost {
            return Err(0);
        }
        let words = usize::from(count) * 2;
        // SAFETY: `push` initializes `buf[0..count * 2]` sequentially before incrementing `count`,
        // and `count <= PDE0_2M_BATCH_SLOTS`.
        let vals = unsafe { slice::from_raw_parts(self.buf.as_ptr().cast::<u64>(), words) };
        // A window whose first word landed is live, whatever happened to its second one.
        tree.write64_batch_live(p0, u32::from(first_slot) * 16, vals)
            .map_err(|landed| landed.div_ceil(2) as u64)?;
        tree.forget_unmapped_range(p0, first_slot, count);
        Ok(())
    }

    /// Stages an already-converted 2 MiB PTE for empty-subtable PDE0 `(p0, slot)`.
    /// Flushes the pending run first when `(p0, slot)` is not contiguous with it, and flushes
    /// the run at once when this PTE fills the `PDE0_2M_BATCH_SLOTS` staging buffer, so a full
    /// batch is never left pending. `Err` if that flush failed, as [`Self::flush`]: counted from the
    /// first window of the run that was pending. At most one flush runs per call.
    fn push(
        &mut self,
        tree: &mut SysmemPageTree,
        p0: usize,
        slot: u16,
        converted_pte: u64,
    ) -> Result<(), u64> {
        if self.count > 0 && (self.p0 != p0 || slot != self.first_slot + self.count) {
            self.flush(tree)?;
        }
        if self.count == 0 {
            self.p0 = p0;
            self.first_slot = slot;
        }
        let dst = self.buf.as_mut_ptr().cast::<u64>();
        let word_idx = usize::from(self.count) * 2;
        // SAFETY: a full batch is flushed below before `push` returns and `flush` resets `count`, so here
        // `self.count < PDE0_2M_BATCH_SLOTS` and `word_idx + 1 < PDE0_2M_BATCH_SLOTS * 2`
        // lies strictly within `self.buf`.
        unsafe {
            ptr::write(dst.add(word_idx), converted_pte);
            ptr::write(dst.add(word_idx + 1), 0);
        }
        self.count += 1;
        if usize::from(self.count) == PDE0_2M_BATCH_SLOTS {
            self.flush(tree)?;
        }
        Ok(())
    }
}

/// PDE0 entry `slot` of directory `p0` of `tree`, as [`pde0_split`] writes it. Every write goes through
/// [`SysmemPageTree::write64`], which syncs the streaming-DMA page around the store (`nv_rs_uvm_write64_for_dev`).
struct Pde0Slot<'a> {
    tree: &'a mut SysmemPageTree,
    p0: usize,
    slot: u16,
    /// Only [`pde0_split::write_4k`] splits; `write_2m`, `unmap_4k` and `unmap_2m` never call `begin_split`.
    tlb: SplitTlb,
    /// `begin_split` took `nv_rs_rmapi_lock` ([`SplitTlb::TryLock`]).
    locked: bool,
    /// Every `write64` of this entry landed. A video-memory store that did not is not a mapping.
    landed: bool,
    /// The last [`Pde0Entry::write_2m`] failed and may have left its PTE in the entry.
    failed_2m_live: bool,
}

impl<'a> Pde0Slot<'a> {
    fn new(tree: &'a mut SysmemPageTree, p0: usize, slot: u16, tlb: SplitTlb) -> Self {
        Self {
            tree,
            p0,
            slot,
            tlb,
            locked: false,
            landed: true,
            failed_2m_live: false,
        }
    }

    /// Byte offset of the entry in its 4 KiB directory page: PDE0 entries are 16 bytes.
    fn offset(&self) -> u32 {
        u32::from(self.slot) * 16
    }
}

impl Pde0Entry for Pde0Slot<'_> {
    type Table = usize;

    fn v3(&self) -> bool {
        self.tree.v3
    }

    fn table(&self) -> Option<usize> {
        self.tree.find_child(self.p0, self.slot)
    }

    fn low(&self) -> Option<u64> {
        self.tree.read64(self.p0, self.offset())
    }

    fn unmapped(&self) -> [u64; 8] {
        self.tree
            .unmapped_record(self.p0, self.slot)
            .map_or([0; 8], |r| self.tree.unmapped.as_slice()[r].pages)
    }

    fn unmapped_known(&self) -> bool {
        !self.tree.unmapped_lost
    }

    fn set_unmapped(&mut self, index: u16) -> bool {
        let record = match self.tree.unmapped_record(self.p0, self.slot) {
            Some(r) => Some(r),
            None => match self.tree.unmapped.iter().position(|r| r.p0 == u32::MAX) {
                Some(free) => Some(free),
                None => self.tree.unmapped.push(UnmappedPages {
                    p0: u32::MAX,
                    slot: 0,
                    pages: [0; 8],
                }),
            },
        };
        let Some(record) = record else {
            self.tree.unmapped_lost = true;
            return false;
        };
        let r = &mut self.tree.unmapped.as_mut_slice()[record];
        r.p0 = self.p0 as u32;
        r.slot = self.slot;
        r.pages[usize::from(index / 64)] |= 1 << (index % 64);
        true
    }

    fn forget_unmapped(&mut self) {
        self.tree.forget_unmapped_range(self.p0, self.slot, 1);
    }

    fn write_2m(&mut self, pte: u64) {
        let written = self.tree.write64_batch_live(self.p0, self.offset(), &[pte, 0]);
        self.landed &= written.is_ok();
        self.failed_2m_live = written.is_err_and(|landed| landed > 0);
    }

    fn alloc_table(&mut self) -> Option<usize> {
        // outside the tree until `write_pde` records it in the PDE0 directory's child array
        self.tree.alloc_page(4)
    }

    fn free_table(&mut self, table: usize) {
        // `write_4k` frees the table it allocated before anything else was allocated, and before `write_pde`
        self.tree.release_last_page(table);
    }

    fn write_pte(&mut self, table: usize, index: u16, pte: u64) {
        self.landed &= self.tree.write64(table, u32::from(index) * 8, pte);
    }

    fn clear(&mut self) {
        let off = self.offset();
        self.landed &= self.tree.zero64_batch(self.p0, off, 2);
    }

    fn write_pde(&mut self, table: usize) {
        // the PDE0 directory's child array has an entry for every slot and `alloc_page` keeps every index below
        // u32::MAX, so this records the table (uvm_mmu.c:1465); were it refused, the entry would point at a table
        // `find_child` does not see, so nothing is written
        if !mmu_v2::set_dir_child(self.tree.children_mut(self.p0), self.slot, table) {
            self.landed = false;
            return;
        }
        // the small half is laid out as a single PDE of the tree's format, in the table's aperture;
        // the low half is 0 (no 64 KiB table), or the big half of the dual PDE when the entry has
        // a 64 KiB table (`SysmemPageTree::attach_small_table`)
        let page = self.tree.pages.as_slice()[table];
        let pde = self.tree.pde(page.phys, page.vid());
        let off = self.offset();
        let linked = if self.tree.find_big_child(self.p0, self.slot).is_none() {
            self.tree.write64_batch(self.p0, off, &[0, pde])
        } else {
            self.tree.write64(self.p0, off + 8, pde)
        };
        self.landed &= linked;
        if !linked {
            self.tree.children_mut(self.p0)[usize::from(self.slot)] = 0;
        }
    }

    fn begin_split(&mut self) -> bool {
        let Some(locked) = self.tlb.begin() else {
            return false;
        };
        self.locked = locked;
        true
    }

    fn invalidate(&mut self) -> bool {
        // `begin_split` holds `nv_rs_rmapi_lock` for the split (taken by the caller, or tried here)
        self.tree.invalidate_for_split()
    }

    fn pending_invalidate(&self) -> bool {
        self.tree.pending_split_slot(self.p0, self.slot)
    }

    fn set_pending_invalidate(&mut self, pending: bool) {
        self.tree
            .set_pending_split_slot(self.p0, self.slot, pending);
    }

    fn end_split(&mut self) {
        let locked = self.locked;
        self.locked = false;
        SplitTlb::end(locked);
    }

    fn stores_ok(&self) -> bool {
        self.landed
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn ga10x_leaf(gpu_id: u32) -> bool {
    crate::gsp_route::ga10x_gpu(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn ga10x_leaf(_gpu_id: u32) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn v3_tables(gpu_id: u32) -> bool {
    crate::gsp_route::mmu_v3(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn v3_tables(_gpu_id: u32) -> bool {
    false
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();
static mut PT_DMA_SCRATCH: [u64; 512] = [0; 512];
static mut PENDING_TREE_RETRY_CURSOR: usize = 0;
/// Pages per `nv_rs_uvm_alloc_insert_pages` call (`NV_RS_UVM_INSERT_BATCH` in uvm_node.c).
const MANAGED_INSERT_BATCH: usize = 64;
const PENDING_TREE_RETRY_BATCH: usize = 8;

/// Owner of a kept page tree or semaphore pool once its file is gone (`nv_rs_uvm_file_release`): no file has this
/// address, so nothing a later file does finds or reuses them.
const KEPT_OWNER: usize = usize::MAX;

#[cfg(nv_rs_edu_guest)]
fn gpu_dma_retained(_gpu_id: u32) -> bool {
    false
}

/// Whether GSP-RM ended on `gpu_id` without a confirmed stop of the GPU's DMA.
#[cfg(not(nv_rs_edu_guest))]
fn gpu_dma_quarantined(gpu_id: u32) -> bool {
    crate::ga10x::dma_quarantined(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn gpu_dma_quarantined(_gpu_id: u32) -> bool {
    false
}

/// A tree that a mapping made for every GPU VA space of `owner` at once goes into, and its rollback comes out of: not a
/// kept one, which the GPU may still walk as it was kept (`TreeHold::takes_new_mappings`), and not one that lost its
/// video memory, which maps nothing more and would fail the mapping for the owner's other GPUs.
fn takes_owner_mappings(tree: &SysmemPageTree, owner: usize) -> bool {
    tree.active && tree.owner == owner && tree.hold.takes_new_mappings() && !tree.vid_lost
}

/// Whether `gpu_id` services replayable MMU faults for eager coherent-sysmem `ManagedRange`s
/// (GV100 `LIVE_ENGINES` hardware fault buffer). GPUs without an active replayable fault servicer
/// (e.g. Turing/Ampere/Ada on 580 GSP-RM, Maxwell, Pascal) must keep coherent sysmem PTEs mapped
/// across `UVM_MIGRATE(CPU)` (matching stock 580.178.04 `uvm_va_block_make_resident_copy`,
/// `uvm_va_block.c:4919-4928`: already CPU-resident pages and non-faultable GPUs are never
/// unmapped, preventing `Xid 31 FAULT_PTE` when a subsequent GPU kernel reads without re-prefetch).
fn gpu_can_service_eager_replayable_faults(gpu_id: u32) -> bool {
    #[cfg(test)]
    if let Some(forced) = tests::eager_fault_buffer_override(gpu_id) {
        return forced;
    }
    unsafe { rmapi_node::gpu_replayable_fault_buffer_enabled(gpu_id) }
}

fn takes_eager_managed_mappings(tree: &SysmemPageTree, owner: usize) -> bool {
    takes_owner_mappings(tree, owner) && !gpu_can_service_eager_replayable_faults(tree.gpu_id)
}

/// Whether every tree that takes an eager managed mapping of `owner` accepts one. A quarantined tree gets the retry that
/// an ioctl gives it ([`SysmemPageTree::ensure_ready`]), because a program may do nothing but repeat its `mmap`. That
/// needs `nv_rs_rmapi_lock`, which `.mmap` can only try ([`SplitTlb::TryLock`]).
fn eager_trees_ready_trylock(trees: &mut [SysmemPageTree], owner: usize) -> bool {
    let waits =
        |tree: &SysmemPageTree| takes_eager_managed_mappings(tree, owner) && tree.is_quarantined();
    if !trees.iter().any(waits) {
        return true;
    }
    let Some(locked) = SplitTlb::TryLock.begin() else {
        return false;
    };
    let mut ready = true;
    for tree in trees.iter_mut() {
        if waits(tree) {
            ready &= tree.ensure_ready().is_ok();
        }
    }
    SplitTlb::end(locked);
    ready
}

fn flush_eager_managed_trees_trylock(trees: &mut [SysmemPageTree], owner: usize) {
    let mut deferred = false;
    for tree in trees.iter_mut() {
        if takes_eager_managed_mappings(tree, owner) && !managed_tlb_flushed(tree, false) {
            deferred = true;
        }
    }
    if deferred {
        publish_and_schedule_deferred_tlb_drain();
    }
}

/// Rolls back a partially populated `managed_map_cpu_gpu` allocation.
///
/// When at least one eager GPU page tree may have received PTEs, transitions the partially
/// allocated pages through `free_managed_range_slot(..., false)` so unmap + TLB invalidation
/// complete *before* backing pages and DMA mappings are released (retaining them in
/// `pending_free` if trylock contends on `nv_rs_rmapi_lock` or flush fails).
fn rollback_managed_map_cpu_gpu(
    slot_idx: usize,
    owner: usize,
    base: u64,
    allocated: usize,
    ptr_array: *mut *mut c_void,
    mapped_any_gpu: bool,
) {
    if mapped_any_gpu && allocated > 0 {
        // SAFETY: caller holds `nv_rs_uvm_lock`, `slot_idx` was reserved in `MANAGED_RANGES`
        // earlier in `managed_map_cpu_gpu`, and no alias to `PAGE_TREES` is live here.
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            pending_free: false,
            unmap_pending: false,
            unheld_unmap_pending: false,
            removed_from: BlockPageMask::empty(),
            vid_losses: vid_losses(),
            owner,
            closed_owner: 0,
            base,
            pages: allocated as u32,
            cpu_pages: ptr_array,
        };
        free_managed_range_slot(&mut table.as_mut_slice()[slot_idx], false);
    } else {
        free_managed_backing_pages(allocated, ptr_array);
    }
}

fn range_span_fully_kept(table: &[ManagedRange], owner: usize, base: u64, end: u64) -> bool {
    let mut cur = base;
    while cur < end {
        let next = table
            .iter()
            .filter(|range| range.keeps_eager_gpu_mapping(owner))
            .filter_map(|range| {
                let r_end = range.end();
                (range.base <= cur && cur < r_end).then_some(r_end)
            })
            .max();
        match next {
            Some(r_end) if r_end > cur => cur = r_end.min(end),
            _ => return false,
        }
    }
    true
}

/// True when `owner` has a `pending_free` slot whose deferred GPU PTE unmap (`unmap_pending`)
/// still owns a VA interval overlapping `[base, base + length)`. Any new mapping at an
/// overlapping VA must return `BUSY_RETRY` until `drain_deferred_tlb_and_frees` finishes
/// unmapping the stale slot so deferred cleanup can never clear replacement PTEs.
fn has_pending_unmap_overlap(owner: usize, base: u64, length: u64) -> bool {
    let end = base.saturating_add(length);
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` access.
    let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.as_slice();
    table.iter().any(|e| {
        e.pending_free
            && e.unmap_pending
            && e.closed_owner == 0
            && (owner == 0 || e.owner == 0 || e.owner == owner)
            && e.base < end
            && base < e.end()
    })
}

fn find_tree_mut(token: u64) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    trees
        .iter_mut()
        .find(|t| t.active && t.token == token && t.hold.takes_new_mappings())
}

/// The live page tree named `token`, whatever its hold: also one that no longer takes new mappings.
fn find_held_tree(token: u64) -> Option<&'static SysmemPageTree> {
    // SAFETY: as in `find_tree`: the caller is a UVM ioctl holding `nv_rs_uvm_lock`, which every user of `PAGE_TREES`
    // holds, and it only reads the tree it finds before any tree is changed.
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    trees.iter().find(|t| t.active && t.token == token)
}

fn find_tree(token: u64) -> Option<&'static SysmemPageTree> {
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    trees
        .iter()
        .find(|t| t.active && t.token == token && t.hold.takes_new_mappings())
}

/// Fetches DMA addresses for `out.len()` pages starting at `start_page`, adaptively halving
/// the batch size on `NO_MEMORY` (which `nv_rs_rmapi_os_page_dma_batch` returns if the
/// per-call scan budget is exhausted on a 512-page batch) and propagating exact `NvStatus`.
fn fetch_window_dmas(
    start_page: u64,
    out: &mut [u64],
    fetch: &mut impl FnMut(u64, &mut [u64]) -> u32,
) -> Result<(), NvStatus> {
    let mut done = 0usize;
    let mut chunk = out.len();
    while done < out.len() {
        let step = chunk.min(out.len() - done);
        let rc = fetch(start_page + done as u64, &mut out[done..done + step]);
        if rc == 0 {
            done += step;
        } else if rc == status::NO_MEMORY.0 && step > 1 {
            chunk = (step / 2).max(1);
        } else {
            return Err(NvStatus(rc));
        }
    }
    Ok(())
}

/// Where the DMA addresses of an external sysmem mapping come from.
enum SysmemDmaSource<F> {
    /// One DMA segment holds the whole mapping and starts at this address. It was looked up before the first window, so
    /// no later lookup can fail, and the window buffer holds no addresses.
    Contiguous(u64),
    /// One lookup per 2 MiB window, into the window buffer.
    Batched(F),
}

/// The DMA address of page `page` of a window: an offset into the single segment `contig_dma`, the window's base in it,
/// or else the entry the batched lookup stored in `dma_buf`.
#[inline]
fn window_page_dma(contig_dma: Option<u64>, dma_buf: &[u64], page: usize) -> u64 {
    match contig_dma {
        Some(base) => base + (page as u64) * PAGE_4K,
        None => dma_buf[page],
    }
}

/// Whether the 16 pages from `page` of a window are one 64 KiB-aligned run. The caller makes sure they lie in the
/// window: inside a single segment only the alignment is left to check.
#[inline]
fn window_is_64k_run(contig_dma: Option<u64>, dma_buf: &[u64], page: usize) -> bool {
    match contig_dma {
        Some(_) => window_page_dma(contig_dma, dma_buf, page).is_multiple_of(PAGE_64K),
        None => mmu_v2::is_64k_contiguous_sysmem(dma_buf, page),
    }
}

/// A page-table allocation or write that failed with `mapped_bytes` of the external mapping published.
const fn host_pte_no_mem(mapped_bytes: u64) -> ExternalHostMapFailure {
    ExternalHostMapFailure {
        status: status::NO_MEMORY,
        stage: c"host-pte",
        mapped_bytes,
    }
}

/// Maps the `n` pages of the window of `va` with 64 KiB and 4 KiB PTEs. `win_contig_dma` and `dma_buf` give their DMA
/// addresses ([`window_page_dma`]); the 4 KiB PTEs are staged in `dma_buf`. A failure counts from the window's mapping
/// offset `cur`, so the caller has written every earlier window.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_sysmem_window_sub2m(
    tree: &mut SysmemPageTree,
    dma_buf: &mut [u64; 512],
    p0: usize,
    i0: u16,
    va: u64,
    cur: u64,
    page_in_pt: u64,
    n: usize,
    tpl: u64,
    tree_v3: bool,
    win_contig_dma: Option<u64>,
    mut big_pt: Option<usize>,
) -> Result<(), ExternalHostMapFailure> {
    // 4 KiB and 64 KiB PTEs go into the window's tables directly: a valid 2 MiB PTE is split first and an earlier
    // split's unconfirmed invalidate completed, as `pde0_split::write_4k` does (the map ioctl holds
    // `nv_rs_rmapi_lock`)
    if tree.split_2m(p0, i0, SplitTlb::Locked).is_none()
        || !tree.settle_pending_split(p0, i0, SplitTlb::Locked)
    {
        return Err(host_pte_no_mem(cur));
    }
    let mut small_pt = tree.find_child(p0, i0);
    // Only a pure 64 KiB-aligned, all-64 KiB-contiguous window without an existing small table
    // may draw from `RESERVED_BIG_LEAF_LEVEL` (guaranteeing every window consumes at most its
    // own 1-leaf reservation so a mixed window's optional 64 KiB prefix cannot starve a later
    // pure 64 KiB window under OOM).
    let mut allow_reserved_big = small_pt.is_none()
        && (page_in_pt & 0xf) == 0
        && (n & 0xf) == 0
        && (0..n)
            .step_by(16)
            .all(|off| window_is_64k_run(win_contig_dma, &dma_buf[..n], off));
    let mut big_buf = mem::MaybeUninit::<[u64; 32]>::uninit();
    let big_ptr = big_buf.as_mut_ptr().cast::<u64>();
    let mut big_first = 0u32;
    let mut big_len = 0usize;
    let mut k = 0usize;
    let mut batch_start: Option<usize> = None;
    // The first `pages` pages of this window are mapped and the next one is not.
    let failed_at = |pages: usize| host_pte_no_mem(cur + (pages as u64) * PAGE_4K);
    while k < n {
        let cur_ip = (page_in_pt as usize) + k;
        let chunk_va = va + (k as u64) * PAGE_4K;
        let can_64k = (cur_ip & 0xf) == 0
            && k + 16 <= n
            && window_is_64k_run(win_contig_dma, &dma_buf[..n], k)
            && small_pt.is_none_or(|sp| tree.small_chunk_empty(sp, cur_ip as u32));
        if can_64k {
            // Before the 64 KiB PTE, so that a failure leaves no page mapped after an unmapped one.
            flush_small_batch(
                tree,
                small_pt,
                page_in_pt as usize,
                dma_buf,
                &mut batch_start,
                k,
            )
            .map_err(failed_at)?;
            let big_idx = (cur_ip >> 4) as u32;
            let dma_k = window_page_dma(win_contig_dma, dma_buf, k);
            let pte_64k = mmu_v2::sysmem_pte_from_template(tpl, dma_k, tree_v3);
            let promoted = if let Some(bp) = big_pt {
                if big_len > 0 && big_idx != big_first + big_len as u32 {
                    let buf = big_ptr.cast_const();
                    // SAFETY: `big_buf[..big_len]` holds initialized 64 KiB PTEs (`<= 32`).
                    unsafe {
                        flush_big_batch(
                            tree,
                            Some(bp),
                            page_in_pt as usize,
                            buf,
                            big_first,
                            &mut big_len,
                        )
                    }
                    .map_err(failed_at)?;
                }
                if big_len == 0 {
                    big_first = big_idx;
                }
                // SAFETY: `big_ptr` points to 32 `u64` slots in `big_buf`; `big_idx < 32` is
                // strictly increasing per 2 MiB window, so `big_len < 32`.
                unsafe { ptr::write(big_ptr.add(big_len), pte_64k) };
                big_len += 1;
                true
            } else if let Some(bp) =
                tree.alloc_big_child_with_pte(p0, i0, big_idx, pte_64k, allow_reserved_big)
            {
                big_pt = Some(bp);
                true
            } else {
                // Any fallback in this window may consume its single big-leaf reservation
                // via `attach_small_table`; never draw a second reserved big-leaf page.
                allow_reserved_big = false;
                false
            };
            if promoted {
                k += 16;
                continue;
            }
        }
        // SAFETY: `big_buf[..big_len]` holds initialized 64 KiB PTEs (`<= 32`).
        unsafe {
            flush_big_batch(
                tree,
                big_pt,
                page_in_pt as usize,
                big_ptr.cast_const(),
                big_first,
                &mut big_len,
            )
        }
        .map_err(failed_at)?;
        let sp = match small_pt {
            Some(sp) => sp,
            None => {
                allow_reserved_big = false;
                let Some(sp) = tree.attach_small_table(p0, i0) else {
                    return Err(host_pte_no_mem(cur + (k as u64) * PAGE_4K));
                };
                small_pt = Some(sp);
                sp
            }
        };
        if let Some(bp) = big_pt {
            let big_idx = (cur_ip >> 4) as u32;
            let Some(pte_64k) = tree.read64(bp, big_idx * 8) else {
                // The 4 KiB PTEs from `batch_start` on are only buffered.
                return Err(failed_at(batch_start.unwrap_or(k)));
            };
            if (pte_64k & mmu_v2::PTE_VALID_TRUE) != 0 {
                flush_small_batch(
                    tree,
                    small_pt,
                    page_in_pt as usize,
                    dma_buf,
                    &mut batch_start,
                    k,
                )
                .map_err(failed_at)?;
                if !tree.split_64k_if_valid(p0, i0, chunk_va, sp, false, SplitTlb::Locked) {
                    return Err(ExternalHostMapFailure {
                        status: nv_rs_core::rmapi::status::TIMEOUT,
                        stage: c"host-pte",
                        mapped_bytes: cur + (k as u64) * PAGE_4K,
                    });
                }
            }
        }
        let count = (16 - (cur_ip & 0xf)).min(n - k);
        for j in 0..count {
            let page_dma = window_page_dma(win_contig_dma, dma_buf, k + j);
            dma_buf[k + j] = mmu_v2::sysmem_pte_from_template(tpl, page_dma, tree_v3);
        }
        if batch_start.is_none() {
            batch_start = Some(k);
        }
        k += count;
    }
    // SAFETY: `big_buf[..big_len]` holds initialized 64 KiB PTEs (`<= 32`).
    unsafe {
        flush_big_batch(
            tree,
            big_pt,
            page_in_pt as usize,
            big_ptr.cast_const(),
            big_first,
            &mut big_len,
        )
    }
    .map_err(failed_at)?;
    flush_small_batch(
        tree,
        small_pt,
        page_in_pt as usize,
        dma_buf,
        &mut batch_start,
        n,
    )
    .map_err(failed_at)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_sysmem_runs_source<F>(
    tree: &mut SysmemPageTree,
    dma_buf: &mut [u64; 512],
    base: u64,
    length: u64,
    start_page: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
    mut source: SysmemDmaSource<F>,
) -> Result<(), ExternalHostMapFailure>
where
    F: FnMut(u64, &mut [u64]) -> u32,
{
    debug_assert!(length.is_multiple_of(PAGE_4K));
    let tpl = tree.sysmem_pte_template(prot, cached, kind);
    let tree_v3 = tree.v3;
    // A failed batch of 2 MiB windows: `committed` bytes were written before it, and `landed` of its windows may be
    // live too.
    let batch_failed = |committed, landed| host_pte_no_mem(committed + landed * PAGE_2M);
    let mut batch_2m = Pde0Batch2m::new();
    let mut cur = 0u64;
    while cur < length {
        let va = base + cur;
        let remain_pages = (length - cur) / PAGE_4K;
        let page_in_pt = (va & (PAGE_2M - 1)) / PAGE_4K;
        let n = (512 - page_in_pt).min(remain_pages) as usize;
        let committed = cur - batch_2m.pending_bytes();
        let win_contig_dma = match source {
            SysmemDmaSource::Contiguous(dma_base) => Some(dma_base + cur),
            SysmemDmaSource::Batched(ref mut fetch_dma_batch) => {
                let page = start_page + cur / PAGE_4K;
                // Up to 15 earlier windows can be staged here: a batch is looked up window by window and then
                // written, where stock queries up to 96 KiB of PTEs in one call and then writes them (stock
                // divergence SD-84, also for the single segment above).
                if let Err(st) = fetch_window_dmas(page, &mut dma_buf[..n], fetch_dma_batch) {
                    // The staged windows precede this one, so they are written first and a failure of that write is
                    // reported.
                    batch_2m.flush(tree).map_err(|landed| batch_failed(committed, landed))?;
                    return Err(ExternalHostMapFailure {
                        status: st,
                        stage: c"host-dma",
                        mapped_bytes: cur,
                    });
                }
                None
            }
        };
        let Some((p0, i0)) = tree.pde0_alloc(va) else {
            return Err(host_pte_no_mem(committed));
        };
        let small_pt = tree.find_child(p0, i0);
        let big_pt = tree.find_big_child(p0, i0);
        let can_2m = n == 512
            && small_pt.is_none()
            && big_pt.is_none()
            && match win_contig_dma {
                Some(d0) => d0.is_multiple_of(PAGE_2M),
                None => mmu_v2::is_2m_contiguous_sysmem(dma_buf),
            };
        if can_2m {
            let d0 = window_page_dma(win_contig_dma, dma_buf, 0);
            let pte_2m = mmu_v2::sysmem_pte_from_template(tpl, d0, tree_v3);
            batch_2m
                .push(tree, p0, i0, pte_2m)
                .map_err(|landed| batch_failed(committed, landed))?;
            cur += PAGE_2M;
            continue;
        }
        batch_2m.flush(tree).map_err(|landed| batch_failed(committed, landed))?;
        map_external_sysmem_window_sub2m(
            tree,
            dma_buf,
            p0,
            i0,
            va,
            cur,
            page_in_pt,
            n,
            tpl,
            tree_v3,
            win_contig_dma,
            big_pt,
        )?;
        cur += (n as u64) * PAGE_4K;
    }
    let committed = cur - batch_2m.pending_bytes();
    batch_2m.flush(tree).map_err(|landed| batch_failed(committed, landed))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn map_external_sysmem_runs_into(
    tree: &mut SysmemPageTree,
    dma_buf: &mut [u64; 512],
    base: u64,
    length: u64,
    start_page: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
    fetch_dma_batch: impl FnMut(u64, &mut [u64]) -> u32,
) -> Result<(), ExternalHostMapFailure> {
    map_external_sysmem_runs_with(
        tree,
        dma_buf,
        base,
        length,
        start_page,
        prot,
        cached,
        kind,
        |_, _| Err(status::NOT_SUPPORTED),
        fetch_dma_batch,
    )
}

#[allow(clippy::too_many_arguments)]
fn map_external_sysmem_runs_with(
    tree: &mut SysmemPageTree,
    dma_buf: &mut [u64; 512],
    base: u64,
    length: u64,
    start_page: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
    try_single_seg: impl FnOnce(u64, u64) -> Result<u64, NvStatus>,
    fetch_dma_batch: impl FnMut(u64, &mut [u64]) -> u32,
) -> Result<(), ExternalHostMapFailure> {
    if !length.is_multiple_of(PAGE_4K) {
        return Err(ExternalHostMapFailure {
            status: status::INVALID_ARGUMENT,
            stage: c"host-align",
            mapped_bytes: 0,
        });
    }
    if length == 0 {
        return Ok(());
    }
    let refused = |status| {
        Err(ExternalHostMapFailure {
            status,
            stage: c"host-dma",
            mapped_bytes: 0,
        })
    };
    let source = match try_single_seg(start_page, length / PAGE_4K) {
        Ok(dma_base)
            if dma_base.is_multiple_of(PAGE_4K) && dma_base.checked_add(length).is_some() =>
        {
            SysmemDmaSource::Contiguous(dma_base)
        }
        // `nv_rs_rmapi_os_dma_single_seg` (rmapi_node.c, where the contract is stated) refuses such a segment itself.
        // Checked again because `dma_base + cur` below must not overflow in the kernel.
        Ok(_) => return refused(status::INVALID_ADDRESS),
        // The probe is optional. After `NO_MEMORY` the batched lookup may still succeed: `fetch_window_dmas` halves
        // its windows.
        Err(status::NOT_SUPPORTED | status::NO_MEMORY) => SysmemDmaSource::Batched(fetch_dma_batch),
        Err(st) => return refused(st),
    };
    map_external_sysmem_runs_source(
        tree, dma_buf, base, length, start_page, prot, cached, kind, source,
    )
}

/// Flushes `*len` buffered 64 KiB PTEs starting at `first` into `big_pt` via
/// [`SysmemPageTree::write64_batch_live`]. The mapping's part of the 2 MiB window starts at its 4 KiB page
/// `page_in_pt`; `Err` is the number of 4 KiB pages mapped from there, up to the first 64 KiB PTE that did not land.
///
/// # Safety
/// When `*len > 0` and `big_pt.is_some()`, `buf` must point to `*len` contiguous initialized `u64`s.
unsafe fn flush_big_batch(
    tree: &SysmemPageTree,
    big_pt: Option<usize>,
    page_in_pt: usize,
    buf: *const u64,
    first: u32,
    len: &mut usize,
) -> Result<(), usize> {
    if *len > 0
        && let Some(bp) = big_pt
    {
        // SAFETY: caller guarantees `buf` points to `*len` initialized `u64`s.
        let vals = unsafe { slice::from_raw_parts(buf, *len) };
        *len = 0;
        return tree
            .write64_batch_live(bp, first * 8, vals)
            .map_err(|landed| (first as usize + landed) * 16 - page_in_pt);
    }
    *len = 0;
    Ok(())
}

/// Flushes the 4 KiB PTEs `dma_buf[*batch_start..end]` into `small_pt`; `Err` as [`flush_big_batch`].
fn flush_small_batch(
    tree: &mut SysmemPageTree,
    small_pt: Option<usize>,
    page_in_pt: usize,
    dma_buf: &[u64; 512],
    batch_start: &mut Option<usize>,
    end: usize,
) -> Result<(), usize> {
    if let (Some(start), Some(sp)) = (batch_start.take(), small_pt) {
        return tree
            .write64_batch_live(
                sp,
                ((page_in_pt + start) as u32) * 8,
                &dma_buf[start..end],
            )
            .map_err(|landed| start + landed);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_sysmem_runs(
    tree: &mut SysmemPageTree,
    base: u64,
    length: u64,
    start_page: u64,
    gpu_id: u32,
    token: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> Result<(), ExternalHostMapFailure> {
    // SAFETY: Caller holds `nv_rs_rmapi_lock`, serializing exclusive access to `PT_DMA_SCRATCH`.
    let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
    map_external_sysmem_runs_with(
        tree,
        dma_buf,
        base,
        length,
        start_page,
        prot,
        cached,
        kind,
        |page, count| {
            let mut dma_base = 0u64;
            // SAFETY: `&mut dma_base` is a valid, aligned out-pointer for this FFI call.
            let rc = unsafe {
                nv_rs_rmapi_os_dma_single_seg(gpu_id, token, page, count, &mut dma_base)
            };
            if rc == 0 {
                Ok(dma_base)
            } else {
                Err(NvStatus(rc))
            }
        },
        |page, out| {
            // SAFETY: `out.as_mut_ptr()` points to `out.len()` writable `u64` elements.
            unsafe {
                nv_rs_rmapi_os_page_dma_batch(
                    gpu_id,
                    token,
                    page,
                    out.len() as u64,
                    out.as_mut_ptr(),
                )
            }
        },
    )
}

/// UVM peer mapping into a GA10x pair's BAR1 window: system-memory-aperture PTEs to the owner's BAR1 bus address,
/// uncached, without atomics (PCIe), UVM's default kind whatever the object recorded (stock divergence SD-52); 2 MiB
/// PTEs where the VA, the bus address and the length allow (as nvdriver's own video-memory path and NVIDIA's UVM for
/// external memory), 4 KiB at the edges. With 4 KiB tables for 20 GiB of peer memory the V100's stores into it ran at a
/// quarter of the speed.
/// Maps a contiguous peer BAR1 span into `tree`. On error returns `(written_bytes, status)` so
/// the caller can unmap any published prefix through checked rollback and TLB invalidation. The prefix includes a
/// 2 MiB PTE whose failed store may have landed.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1(
    tree: &mut SysmemPageTree,
    base: u64,
    bus: u64,
    length: u64,
    prot: Protection,
) -> Result<(), (u64, NvStatus)> {
    let p = if matches!(prot, Protection::ReadWriteAtomic) {
        Protection::ReadWrite
    } else {
        prot
    };
    let mut cur = 0u64;
    while cur < length {
        if (base + cur) & (PAGE_2M - 1) == 0
            && (bus + cur) & (PAGE_2M - 1) == 0
            && length - cur >= PAGE_2M
        {
            let max_windows = (length - cur) / PAGE_2M;
            match tree.map_pde0_2m_run(base + cur, max_windows, |w| {
                // Peer BAR1 is PCIe MMIO: use SYSTEM_NON_COHERENT_MEMORY (aperture=3) so SM reads
                // do not issue coherent snoops that stall/return 0xFFFFFFFF (#522).
                mmu_v2::make_pte_sys_non_coherent_4k_kind(
                    bus + cur + w * PAGE_2M,
                    p,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            }) {
                Ok(mapped) if mapped > 0 => {
                    cur += mapped * PAGE_2M;
                    continue;
                }
                Ok(_) => {}
                Err(mapped) => return Err((cur + mapped * PAGE_2M, status::NO_MEMORY)),
            }
        }
        let pte =
            mmu_v2::make_pte_sys_non_coherent_4k_kind(bus + cur, p, false, mmu_v2::PTE_KIND_PITCH);
        if !tree.write_pte_4k(base + cur, pte) {
            return Err((cur, status::NO_MEMORY));
        }
        cur += PAGE_4K;
    }
    Ok(())
}

/// Maps all 4 KiB pages of the 3 global GR circular buffers into `tree`.
/// On failure, unmaps every page mapped during this attempt and returns `false` so
/// the caller can fail the bind while leaving `tree.globals_mapped = false` for retry; a page
/// that could not be unmapped quarantines the tree ([`SysmemPageTree::clear_channel_range`]).
#[inline(never)]
fn map_global_ctx_buffers(tree: &mut SysmemPageTree, globals: &[(u64, u64, u64); 3]) -> bool {
    for (buf_idx, &(va, phys, size)) in globals.iter().enumerate() {
        if va != 0 && phys != 0 && size != 0 {
            let pages = size / PAGE_4K;
            // Only a GR engine without GSP-RM (before Turing) has these buffers, and there pitch is stock's default kind.
            if let Err(mapped) = tree.map_4k_pages_batched(va, pages, |i| {
                mmu_v2::make_pte_4k_kind(
                    phys + i * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                    mmu_v2::PTE_KIND_PITCH,
                )
            }) {
                tree.clear_channel_range(va, mapped * PAGE_4K);
                for &(prev_va, prev_phys, prev_size) in &globals[..buf_idx] {
                    if prev_va != 0 && prev_phys != 0 && prev_size != 0 {
                        tree.clear_channel_range(prev_va, (prev_size / PAGE_4K) * PAGE_4K);
                    }
                }
                return false;
            }
        }
    }
    true
}

fn alloc_tree(
    token: u64,
    gpu_id: u32,
) -> Result<nv_rs_core::uvm::va_space::CreatedGpuVaSpace, NvStatus> {
    let client = (token >> 32) as u32;
    let handle = token as u32;
    // SAFETY: a GPU VA space is registered under the RM API node lock, which guards the node read here.
    let rm_space_id = unsafe { rmapi_node::uvm_rm_space_id(client, handle) };
    // SAFETY: Caller holds `nv_rs_uvm_lock`; no other reference to `PAGE_TREES` is live.
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    if let Some(tree) = trees.iter_mut().find(|t| t.active && t.token == token) {
        if tree.hold.takes_new_mappings() {
            return Ok(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::Borrowed);
        }
        // SAFETY: caller holds `nv_rs_uvm_lock`; `trees` borrows `PAGE_TREES`, and nothing else borrows `SEM_POOLS`.
        let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        retry_tree_removal(tree, pools)?;
    }
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        // SAFETY: `init_empty` initializes the whole slot, which `push_with` hands it valid, aligned and writable.
        unsafe { trees.push_with(|dst| SysmemPageTree::init_empty(dst)) }.ok_or(status::NO_MEMORY)?
    };
    trees.as_mut_slice()[pos]
        .init(token, gpu_id, rm_space_id)
        .then_some(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::New(token))
        .ok_or(status::NO_MEMORY)
}

/// Whether RM still holds the root (`sysmem`: in system memory) as the page directory of a handle of space `id` or
/// of a channel on `gpu`.
fn rm_root_in_use(id: u64, gpu: u32, root: u64, sysmem: bool) -> bool {
    unsafe { rmapi_node::uvm_root_in_use(id, gpu, root, sysmem) }
}

fn retry_tree_removal(
    tree: &mut SysmemPageTree,
    pools: &mut SemaphorePoolTable,
) -> Result<(), NvStatus> {
    let gsp_backed = tree.gsp_backed;
    tree.retry_failed_removal(
        pools,
        |token| {
            let client = (token >> 32) as u32;
            let handle = token as u32;
            unsafe {
                let id = rmapi_node::uvm_rm_space_id(client, handle);
                let root = rmapi_node::vaspace_page_directory(client, handle);
                (root.is_some() || (id != 0 && gsp_backed)).then_some((id, root))
            }
        },
        |token| unsafe {
            rmapi_node::set_vaspace_page_directory(
                (token >> 32) as u32,
                token as u32,
                None,
                gsp_backed,
            )
        },
        rm_root_in_use,
        invalidate_semaphore_tlb,
    )
}

#[derive(Clone, Copy)]
struct SemaphoreMapping {
    pool: usize,
    ptes_cleared: bool,
}

struct SemPool {
    owner: usize,
    base: u64,
    tree_refs: usize,
    pages: KernelVec<*mut c_void>,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            owner: 0,
            base: 0,
            tree_refs: 0,
            pages: KernelVec::new(),
        }
    }

    fn free_pages(&mut self) {
        for &cpu in self.pages.iter() {
            unsafe { nv_rs_uvm_free_pt_page(cpu) };
        }
        self.pages.clear_and_free();
        self.owner = 0;
    }

    fn free_if_unmapped(&mut self) {
        if self.owner == KEPT_OWNER && self.tree_refs == 0 {
            self.free_pages();
        }
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
        }
    }

    fn find_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| !p.pages.is_empty() && p.owner == owner && p.base == base)
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let Some(index) = self
            .pools
            .iter()
            .position(|p| p.pages.is_empty())
            .or_else(|| self.pools.push(SemPool::empty()))
        else {
            return status::NO_MEMORY;
        };
        let pool = &mut self.pools.as_mut_slice()[index];
        if !pool.pages.reserve(count) {
            return status::NO_MEMORY;
        }
        for _ in 0..count {
            let mut phys = 0u64;
            let mut cpu = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                pool.free_pages();
                return status::NO_MEMORY;
            }
            let _ = pool.pages.push(cpu);
        }
        pool.owner = owner;
        pool.base = base;
        status::OK
    }

    fn release_pool(
        &mut self,
        index: usize,
        trees: &mut [SysmemPageTree],
        invalidate: impl Fn(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        let owner = self.pools.as_slice()[index].owner;
        let mut result = Ok(());
        for tree in trees
            .iter_mut()
            .filter(|tree| tree.active && tree.owner == owner)
        {
            let unmap = match tree.hold {
                TreeHold::PendingInvalidation if tree.semaphore_mapping_index(index).is_some() => {
                    tree.retry_detached_invalidation(self, &invalidate)
                }
                _ => tree.unmap_semaphore_pool(
                    index,
                    &mut self.pools.as_mut_slice()[index],
                    &invalidate,
                ),
            };
            if let Err(error) = unmap {
                result = Err(error);
            }
        }
        result?;
        let pool = &mut self.pools.as_mut_slice()[index];
        pool.owner = KEPT_OWNER;
        pool.free_if_unmapped();
        Ok(())
    }

    fn release_file_pools(&mut self, owner: usize) {
        for pool in self.pools.iter_mut().filter(|pool| pool.owner == owner) {
            pool.owner = KEPT_OWNER;
            pool.free_if_unmapped();
        }
    }
}

fn invalidate_semaphore_tlb(gpu_id: u32, root_phys: u64) -> Result<(), NvStatus> {
    unsafe { rmapi_node::flush_gpu_tlb_checked(gpu_id, root_phys) }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;
/// Global UVM parent indices and which of their GPUs have `/proc/driver/nvidia-uvm` entries,
/// protected by `nv_rs_uvm_lock`. Changed by [`retain_parent_slot`] and [`release_parent_slot`].
static mut PARENT_GPU_SLOTS: GpuSlots = GpuSlots::new();

/// Writes up to `count` contiguous 4 KiB VRAM (local or peer) PTEs within a single 2 MiB PDE0
/// window using 64-entry DMA-batched `write64_batch` calls.
/// Returns `Ok(written)` when every page in the run landed, or `Err(rollback_pages)` where
/// `rollback_pages` is the number of leading pages to unmap ([`SysmemPageTree::map_4k_pages_batched`]).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_vram_4k_run(
    tree: &mut SysmemPageTree,
    va: u64,
    phys: u64,
    count: usize,
    is_peer_vram: bool,
    pid: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> Result<usize, usize> {
    if count == 0 {
        return Ok(0);
    }
    if !tree.active {
        return Err(0);
    }
    let start_ip = usize::from(tree.indices(va).4);
    let count = count.min(512 - start_ip);
    match tree.map_4k_pages_batched(va, count as u64, |i| {
        let p = phys + i * PAGE_4K;
        if is_peer_vram {
            mmu_v2::make_pte_peer_4k_kind(p, pid, prot, cached, kind)
        } else {
            mmu_v2::make_pte_4k_kind(p, true, prot, cached, kind)
        }
    }) {
        Ok(()) => Ok(count),
        Err(rollback_pages) => Err(rollback_pages as usize),
    }
}

/// Maps one contiguous local or peer VRAM segment `[va_base, va_base + seg_len)` backed by
/// `[seg_phys, seg_phys + seg_len)` into `tree`, batching consecutive empty-subtable 2 MiB
/// PDE0 slots via [`SysmemPageTree::map_pde0_2m_run`] and falling back to [`map_vram_4k_run`]
/// for unaligned edges or slots with existing 4 KiB / 64 KiB subtables.
///
/// Returns `Ok(())` on success or `Err(mapped_bytes)` on OOM/write failure: the leading bytes the
/// caller must roll back, including what a failed batch may have left in place.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_vram_segment(
    tree: &mut SysmemPageTree,
    va_base: u64,
    seg_phys: u64,
    seg_len: u64,
    is_peer_vram: bool,
    pid: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> Result<(), u64> {
    let mut seg_off = 0u64;
    while seg_off < seg_len {
        let va = va_base + seg_off;
        let phys = seg_phys + seg_off;
        if (va & (PAGE_2M - 1)) == 0
            && (phys & (PAGE_2M - 1)) == 0
            && (seg_len - seg_off) >= PAGE_2M
        {
            let max_windows = (seg_len - seg_off) / PAGE_2M;
            match tree.map_pde0_2m_run(va, max_windows, |w| {
                let p = phys + w * PAGE_2M;
                if is_peer_vram {
                    mmu_v2::make_pte_peer_4k_kind(p, pid, prot, cached, kind)
                } else {
                    mmu_v2::make_pte_4k_kind(p, true, prot, cached, kind)
                }
            }) {
                Ok(mapped) if mapped > 0 => {
                    seg_off += mapped * PAGE_2M;
                    continue;
                }
                Ok(_) => {}
                Err(mapped) => return Err(seg_off.saturating_add(mapped * PAGE_2M)),
            }
        }
        let remain_pages = (seg_len - seg_off) / PAGE_4K;
        let page_in_pt = (va & (PAGE_2M - 1)) / PAGE_4K;
        let n = (512 - page_in_pt).min(remain_pages) as usize;
        match map_vram_4k_run(
            tree,
            va,
            phys,
            n,
            is_peer_vram,
            pid,
            prot,
            cached,
            kind,
        ) {
            Ok(written) => seg_off += (written as u64) * PAGE_4K,
            Err(rollback_pages) => return Err(seg_off + (rollback_pages as u64) * PAGE_4K),
        }
    }
    Ok(())
}

/// Runs the final checked TLB invalidate for an external mapping, or rolls back
/// `[base, base + mapped_bytes)` with a checked rollback invalidate on any failure.
/// If the rollback invalidate also fails, marks `tree.tlb_rollback_pending` so
/// further GPU access is blocked until a checked invalidate completes. After a refused clear an
/// invalidate alone does not lift that ([`SysmemPageTree::note_refused_clear`]).
fn finish_or_rollback_external_map_with(
    tree: &mut SysmemPageTree,
    base: u64,
    mapped_bytes: u64,
    map_err: Option<NvStatus>,
    mut flush: impl FnMut(&mut SysmemPageTree) -> Result<(), NvStatus>,
) -> NvStatus {
    let err = match map_err {
        Some(st) => st,
        None => match flush(tree) {
            Ok(()) => return status::OK,
            Err(st) => st,
        },
    };
    if mapped_bytes > 0 {
        let unmapped = tree.unmap_range(base, mapped_bytes);
        if flush(tree).is_err() {
            tree.tlb_rollback_pending = true;
        }
        if !unmapped {
            tree.note_refused_clear();
        }
    }
    err
}

/// Runs `bind` for a channel of `gpu_va_space` and invalidates the TLB of that VA space. The bind stands when that
/// invalidate does not complete: it is owed then ([`SysmemPageTree::flush_rollback_tlb`]).
fn bind_and_invalidate(gpu_va_space: u64, bind: impl FnOnce() -> NvStatus) -> NvStatus {
    let st = bind();
    if let Some(tree) = find_tree_mut(gpu_va_space) {
        tree.flush_rollback_tlb();
    }
    st
}

/// Evicts GPU L2 system-memory lines before writing GPU-cacheable external sysmem PTEs.
/// Matches stock 580.178.04 `_nv046777rm` -> `_nv041642rm` (`!bIsVolatile && aperture in 2..=4`)
/// -> `kmemsysCacheOp(FB_CACHE_SYSTEM_MEMORY, FB_CACHE_EVICT)` on Maxwell–Volta pre-GSP GPUs
/// (`bNeedL2InvalidateAtUnmap` is unconditionally `0` via `_nv041643rm`).
fn evict_cached_external_sysmem_l2_with(
    cached: bool,
    length: u64,
    evict: impl FnOnce() -> Result<(), NvStatus>,
) -> Result<(), NvStatus> {
    if cached && length > 0 {
        evict()
    } else {
        Ok(())
    }
}

fn finish_or_rollback_external_map(
    tree: &mut SysmemPageTree,
    base: u64,
    mapped_bytes: u64,
    map_err: Option<NvStatus>,
) -> NvStatus {
    finish_or_rollback_external_map_with(tree, base, mapped_bytes, map_err, |t| {
        t.flush_tlb_checked()
    })
}

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// Per-ioctl output shared with the C logging adapter. Stage is a static C string.
#[repr(C)]
#[derive(Default)]
pub struct ExternalMapDiagnostic {
    stage: *const c_char,
    gpu_minor: i32,
    mapped_bytes: u64,
}

/// Ownership and backing bounds for one external allocation. `map_external` and the
/// preflight before an overlapping map is removed both use this, so a rejected
/// object cannot drop the mapping that already covers the VA.
fn external_object_bounds(
    memory: &RmUserObject,
    length: u64,
    offset: u64,
) -> Result<rmapi_node::ExternalMemory, NvStatus> {
    let st = unsafe {
        rmapi_node::uvm_may_use_rm_object(memory.control_fd, memory.client, memory.object)
    };
    if st != status::OK {
        return Err(st);
    }
    let Some(backing) = (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) }) else {
        return Err(status::INVALID_ARGUMENT);
    };
    if offset.checked_add(length).is_none_or(|end| end > backing.size) {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(backing)
}

/// Names handed to `nv_rs_uvm_procfs_add_gpu`, written in place under `nv_rs_uvm_lock`.
static mut PROCFS_NAMES: EntryNames = EntryNames::EMPTY;

/// Creates the entries of the retained GPU in `slot` (`add_gpu` -> `init_parent_procfs_dir`,
/// `init_procfs_dirs`, `init_procfs_files`), with its current `retained_count`, which the info
/// file shows from the moment it exists. False when they were not created: a foreign tree
/// owns the path, removed entries are still being removed, or an entry could not be made
/// (`uvm_node.c` logs it). The GPU stays retained without entries, and
/// [`procfs_publish_pending`] tries again: at the next retain, or, after a removal, from
/// [`nv_rs_uvm_procfs_publish_pending`].
///
/// # Safety
/// Called with `nv_rs_uvm_lock` held.
unsafe fn procfs_publish(slots: &mut GpuSlots, slot: usize, gpu_id: u32, uuid: &[u8; 16]) -> bool {
    let names = unsafe { &mut *ptr::addr_of_mut!(PROCFS_NAMES) };
    // `slot` < `gpu_slots::PARENT_SLOTS` (32).
    let index = slot as u8;
    names.write(index, uuid);
    let id_value = procfs::gpu_id_value(index);
    let retained = slots.retains(slot);
    let rc = unsafe {
        nv_rs_uvm_procfs_add_gpu(slot as u32, id_value, gpu_id, uuid.as_ptr(), retained, names)
    };
    if rc != 0 {
        return false;
    }
    slots.set_published(slot);
    true
}

/// Publishes every retained GPU that has no entries yet, from parent slot `from` on.
/// `uvm_node.c` has just looked for a foreign tree when none of ours is live, so this is where
/// a GPU skipped under one becomes visible once the path is free.
///
/// The device is looked up again by UUID (`gpu_id_of`) under the locks this runs under, not
/// taken from the registration: the GPU may have been removed since and another GPU may have
/// its PCI location and `gpu_id`, whose NUMA node `uvm_node.c` would then report under this
/// UUID. A GPU that no device has any more is not published; it stays pending until its last
/// release or until it is back.
///
/// # Safety
/// Called with `nv_rs_uvm_lock` held.
unsafe fn procfs_publish_pending(
    slots: &mut GpuSlots,
    mut from: usize,
    gpu_id_of: impl Fn(&[u8; 16]) -> Option<u32>,
) {
    while let Some(gpu) = slots.pending(from) {
        from = gpu.slot + 1;
        let Some(gpu_id) = gpu_id_of(&gpu.uuid) else {
            continue;
        };
        unsafe { procfs_publish(slots, gpu.slot, gpu_id, &gpu.uuid) };
    }
}

/// The `gpu_id` of the device that has `uuid` now. Under the RM node lock, which RM API GPU
/// add and remove hold: the UUID's device and the device `uvm_node.c` resolves from its
/// `gpu_id` stay the same GPU.
fn gpu_id_of_uuid(uuid: &[u8; 16]) -> Option<u32> {
    unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }.map(|(_, id)| id)
}

/// `uvm_node.c` has removed the entries that kept GPUs registered meanwhile from being
/// published: publishes the pending GPUs from parent slot `from` (the first one it put off)
/// on, as the next retain would.
///
/// # Safety
/// Called with the RM node lock and `nv_rs_uvm_lock` held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_procfs_publish_pending(from: u32) {
    let slots = unsafe { &mut *ptr::addr_of_mut!(PARENT_GPU_SLOTS) };
    unsafe { procfs_publish_pending(slots, from as usize, gpu_id_of_uuid) };
}

/// `uvm_gpu_retain_by_uuid` on the parent slots ([`PARENT_GPU_SLOTS`]): a GPU already present
/// gains a retain, a new one takes the lowest free slot. `None` when every slot is taken (the
/// caller fails the retain with `NV_ERR_INSUFFICIENT_RESOURCES`). The first retain of a GPU
/// creates its `/proc/driver/nvidia-uvm` entries, later ones raise `retained_count`.
/// Diagnostics never fail a registration: a GPU whose entries cannot be made is retained
/// without them. `gpu_id` is the device the caller just found for `uuid`; `gpu_id_of` finds
/// the device of a pending GPU's UUID now.
///
/// # Safety
/// Called with `nv_rs_uvm_lock` held.
unsafe fn retain_parent_slot(
    gpu_id: u32,
    uuid: &[u8; 16],
    gpu_id_of: impl Fn(&[u8; 16]) -> Option<u32>,
) -> Option<usize> {
    let slots = unsafe { &mut *ptr::addr_of_mut!(PARENT_GPU_SLOTS) };
    unsafe { procfs_publish_pending(slots, 0, gpu_id_of) };
    let slot = slots.retain(uuid)?;
    match slots.retains(slot) {
        1 => {
            unsafe { procfs_publish(slots, slot, gpu_id, uuid) };
        }
        count if slots.is_published(slot) => unsafe {
            nv_rs_uvm_procfs_set_retained(slot as u32, count)
        },
        _ => {}
    }
    Some(slot)
}

/// `uvm_gpu_release_locked` on the parent slots: the last release frees the slot and removes
/// the GPU's entries.
///
/// # Safety
/// Called with `nv_rs_uvm_lock` held.
unsafe fn release_parent_slot(uuid: &[u8; 16]) {
    let slots = unsafe { &mut *ptr::addr_of_mut!(PARENT_GPU_SLOTS) };
    let Some(slot) = slots.slot(uuid) else {
        return;
    };
    let published = slots.is_published(slot);
    slots.release(uuid);
    if !published {
        return;
    }
    match slots.retains(slot) {
        0 => unsafe { nv_rs_uvm_procfs_remove_gpu(slot as u32) },
        count => unsafe { nv_rs_uvm_procfs_set_retained(slot as u32, count) },
    }
}

/// `uvm_node.c` removed the whole built-in tree so a stock nvidia_uvm can create its own:
/// the retained GPUs stay retained and become pending.
///
/// # Safety
/// Called with `nv_rs_uvm_lock` held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_procfs_unpublish_all() {
    unsafe { (*ptr::addr_of_mut!(PARENT_GPU_SLOTS)).unpublish_all() };
}

/// Formats `/proc/driver/nvidia-uvm/gpus/<id>/info` for `uvm_node.c`
/// (`uvm::procfs::format_gpu_info`). Returns the bytes written to `out`.
///
/// # Safety
/// `uuid` points to 16 readable bytes and `out` to `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_procfs_format_info(
    id_value: u32,
    uuid: *const [u8; 16],
    retained_count: u64,
    closest_cpu_numa_node: i32,
    out: *mut u8,
    cap: usize,
) -> usize {
    if uuid.is_null() || out.is_null() {
        return 0;
    }
    let info = GpuInfo {
        id_value,
        uuid: unsafe { *uuid },
        retained_count,
        closest_cpu_numa_node,
    };
    procfs::format_gpu_info(&info, unsafe { slice::from_raw_parts_mut(out, cap) })
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
#[derive(Default)]
struct KernelUvmBackend {
    diagnostic: ExternalMapDiagnostic,
    releasing_file: bool,
}

impl KernelUvmBackend {
    fn record_split_prep_err(&mut self, err: SplitPrepErr) -> NvStatus {
        let (stage, st) = match err {
            SplitPrepErr::NoMemory => (c"split-pte".as_ptr(), status::NO_MEMORY),
            SplitPrepErr::TlbTimeout => (c"split-tlb".as_ptr(), nv_rs_core::rmapi::status::TIMEOUT),
        };
        self.diagnostic = ExternalMapDiagnostic {
            stage,
            gpu_minor: -1,
            mapped_bytes: 0,
        };
        st
    }

    fn finish_prepare_step(
        &mut self,
        tree: &mut SysmemPageTree,
        prep: Result<(), SplitPrepErr>,
        changed: bool,
    ) -> NvStatus {
        if matches!(prep, Err(SplitPrepErr::TlbTimeout)) {
            tree.tlb_rollback_pending = true;
        }
        let mut flush_err = None;
        let need_flush = changed
            || (prep.is_ok() && (tree.tlb_rollback_pending || tree.has_any_pending_split()));
        if need_flush && let Err(st) = tree.flush_prepare_tlb_checked() {
            tree.tlb_rollback_pending = true;
            flush_err = Some(st);
        }
        if let Err(err) = prep {
            return self.record_split_prep_err(err);
        }
        if let Some(st) = flush_err {
            self.diagnostic = ExternalMapDiagnostic {
                stage: c"split-tlb".as_ptr(),
                gpu_minor: -1,
                mapped_bytes: 0,
            };
            return st;
        }
        status::OK
    }

    fn lookup_replacement_mem(
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
    ) -> Option<(bool, u32, u64)> {
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return None;
        }
        let backing = external_object_bounds(memory, length, offset).ok()?;
        Some((backing.is_video, backing.gpu, backing.address))
    }

    /// Inspection-only sysmem DMA lookup for replacement preflight: reads already-mapped DMA
    /// addresses without creating, charging, or publishing any new DMA mapping.
    fn peek_page_dma_batch(gpu_id: u32, token: u64, start_page: u64, out: &mut [u64]) -> u32 {
        #[cfg(test)]
        if let Some(rc) = tests::run_peek_dma_hook(gpu_id, token, start_page, out) {
            return rc;
        }
        unsafe {
            nv_rs_rmapi_os_page_dma_peek_batch(
                gpu_id,
                token,
                start_page,
                out.len() as u64,
                out.as_mut_ptr(),
            )
        }
    }

    fn replacement_window_uses_2m(
        tree_gpu_id: u32,
        memory: &RmUserObject,
        mem: (bool, u32, u64),
        win_off: u64,
        video_cursor: &mut Option<Result<nv_rs_core::rmapi::memory::VideoRangeCursor, NvStatus>>,
    ) -> bool {
        let (is_video, mem_gpu_id, token_or_vram) = mem;
        if is_video {
            #[cfg(nv_rs_edu_guest)]
            {
                let _ = (memory, mem_gpu_id, video_cursor);
                return false;
            }
            #[cfg(not(nv_rs_edu_guest))]
            {
                let cursor = video_cursor.get_or_insert_with(|| unsafe {
                    rmapi_node::video_range_cursor(memory.client, memory.object)
                });
                let Ok(cursor) = cursor.as_mut() else {
                    return false;
                };
                let is_peer_vram = tree_gpu_id != 0 && mem_gpu_id != tree_gpu_id;
                let mut single_aligned_2m = false;
                let mut seg_count = 0u32;
                let visit_res = unsafe {
                    rmapi_node::visit_video_range_cursor(
                        cursor,
                        win_off,
                        PAGE_2M,
                        |cur, seg_phys, seg_len| {
                            seg_count = seg_count.saturating_add(1);
                            if seg_count == 1
                                && cur == 0
                                && seg_len == PAGE_2M
                                && (seg_phys & (PAGE_2M - 1)) == 0
                            {
                                let bar1_ok = if is_peer_vram {
                                    crate::gsp_route::ga10x_peer_bar1(
                                        tree_gpu_id,
                                        mem_gpu_id,
                                        seg_phys,
                                        seg_len,
                                    )
                                    .is_none_or(|bus| (bus & (PAGE_2M - 1)) == 0)
                                } else {
                                    true
                                };
                                single_aligned_2m = bar1_ok;
                            }
                            Ok(())
                        },
                    )
                };
                visit_res.is_ok() && seg_count == 1 && single_aligned_2m
            }
        } else {
            let start_page = win_off / PAGE_4K;
            let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
            Self::peek_page_dma_batch(tree_gpu_id, token_or_vram, start_page, dma_buf) == 0
                && mmu_v2::is_2m_contiguous_sysmem(dma_buf)
        }
    }

    /// Returns `true` when every 64 KiB chunk of `[win_off, win_off + win_len)` in `mem` is
    /// already-known, 64 KiB-aligned, contiguous sysmem DMA so `map_external` is guaranteed to
    /// install big PTEs in the existing `big_pt` without touching a 4 KiB small table.
    fn replacement_window_uses_64k(
        tree_gpu_id: u32,
        mem: (bool, u32, u64),
        win_off: u64,
        win_len: u64,
    ) -> bool {
        let (is_video, _, token_or_vram) = mem;
        if is_video || win_len == 0 || (win_len & (PAGE_64K - 1)) != 0 || win_len > PAGE_2M {
            return false;
        }
        let pages = (win_len / PAGE_4K) as usize;
        let start_page = win_off / PAGE_4K;
        let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
        Self::peek_page_dma_batch(tree_gpu_id, token_or_vram, start_page, &mut dma_buf[..pages])
            == 0
            && (0..pages)
                .step_by(16)
                .all(|k| mmu_v2::is_64k_contiguous_sysmem(&dma_buf[..pages], k))
    }
}

impl Backend for KernelUvmBackend {
    fn table<T: 'static>(
        &mut self,
        len: usize,
        fill: impl Fn() -> T,
    ) -> Option<&'static mut [T]> {
        let bytes = len.checked_mul(mem::size_of::<T>())?;
        // SAFETY: a `GFP_KERNEL_ACCOUNT` allocation; UVM file operations hold mutexes only.
        let table = unsafe { nv_rs_uvm_kvzalloc(bytes) }.cast::<T>();
        if table.is_null() {
            return None;
        }
        for i in 0..len {
            // black_box on the index: keep the fill a loop, not a `memset` or `memcpy` call the
            // kernel audit rejects. `fill` builds each entry in place.
            // SAFETY: `i < len` entries fit the allocation, which is aligned for any kernel type.
            unsafe { table.add(core::hint::black_box(i)).write(fill()) };
        }
        // SAFETY: `len` initialized entries that nothing else refers to until `free_table`.
        Some(unsafe { slice::from_raw_parts_mut(table, len) })
    }

    fn free_table<T: 'static>(&mut self, table: &'static mut [T]) {
        // SAFETY: `table` is what `table` returned, and the caller gave up its only reference.
        unsafe { nv_rs_uvm_kvfree(table.as_mut_ptr().cast()) };
    }

    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        if rm.control_fd >= 0 && rm.client != 0 && rm.object != 0 {
            let st =
                unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
            if st != status::OK {
                return Ok(Err(st));
            }
        }
        let Some((minor, gpu_id)) = (unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }) else {
            return Ok(Err(NvStatus(0x12))); // NV_ERR_GPU_UUID_NOT_FOUND
        };
        let arch = unsafe { rmapi_node::gpu_arch_of_minor(minor) };
        let implementation = unsafe { rmapi_node::gpu_impl_of_minor(minor) };
        if unsafe { retain_parent_slot(gpu_id, uuid, gpu_id_of_uuid) }.is_none() {
            return Ok(Err(status::INSUFFICIENT_RESOURCES));
        }
        let mut properties = GpuProperties::for_arch_impl(minor, *uuid, arch, implementation);
        properties.pageable_faults = gpu_services_pageable_faults(uuid);
        Ok(Ok(properties))
    }

    fn release_gpu(&mut self, _gpu: u8, uuid: &[u8; 16]) -> Result<(), Unavailable> {
        unsafe { release_parent_slot(uuid) };
        Ok(())
    }

    fn gpu_pageable_faults(&mut self, gpu: &GpuProperties) -> bool {
        gpu_services_pageable_faults(&gpu.uuid)
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<nv_rs_core::uvm::va_space::CreatedGpuVaSpace, NvStatus>, Unavailable> {
        let st = unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
        if st != status::OK {
            return Ok(Err(st));
        }
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) }.unwrap_or(0);
        // The RM VA space must be on this GPU (stock OTHER_DEVICE_FOUND)
        let st = unsafe { rmapi_node::uvm_space_on_gpu(rm.client, rm.object, gpu_id) };
        if st != status::OK {
            return Ok(Err(st));
        }
        Ok(alloc_tree(token, gpu_id))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_tlb_clean() {
            return Ok(st);
        }
        if tree.root_phys == 0 {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let st = unsafe {
            rmapi_node::set_vaspace_page_directory_full(
                client,
                handle,
                Some(tree.root_phys),
                512,
                !tree.root_vid(),
            )
        };
        if st == status::OK {
            tree.pdb_detached = false;
            tree.quarantine_unset_pending = false;
        }
        Ok(st)
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let tree = find_tree_mut(gpu_va_space);
        let gsp_backed = tree
            .as_ref()
            .is_some_and(|tree| tree.gsp_backed && !tree.lost_and_stopped());
        // SAFETY: a GPU VA space is unregistered under the RM API node lock, which guards the node and the engines.
        let st =
            unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed) };
        if let Some(tree) = tree {
            // SAFETY: caller holds `nv_rs_uvm_lock`; `tree` borrows `PAGE_TREES`, and nothing else borrows `SEM_POOLS`.
            let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
            let held = managed_teardown_blocked(tree);
            tree.finish_va_space_removal(
                st,
                pools,
                rm_root_in_use,
                invalidate_semaphore_tlb,
            );
            if held && !managed_teardown_blocked(tree) {
                // A managed range may have waited for this hold alone (`managed_slot_held`), and
                // its file may not send another ioctl for a long time.
                // SAFETY: only queues the drain work, as in `publish_and_schedule_deferred_tlb_drain`.
                unsafe { nv_rs_uvm_schedule_deferred_drain() };
            }
            #[cfg(not(feature = "host"))]
            if tree.removal_pending() {
                crate::uvm_interface_ffi::queue_backing_reclaim();
            }
        }
        Ok(())
    }

    fn pageable_range_taken(&mut self, start: u64, end: u64) -> Result<(), NvStatus> {
        // the trees of the file whose ioctl creates the range: a page HMM mapped in one of them gives its PTE up
        // SAFETY: `CURRENT_UVM_FILE` is set and read under `nv_rs_uvm_lock`, which the ioctl holds.
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        if owner == 0 {
            return Ok(());
        }
        // SAFETY: the ioctl holds `nv_rs_uvm_lock`, under which alone the trees change.
        let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let mut confirmed = true;
        for tree in trees.iter().filter(|t| t.active && t.owner == owner && !t.vid_lost) {
            // SAFETY: as above. The RM API node lock may not be held (`UVM_CREATE_EXTERNAL_RANGE`), and is not needed:
            // the callee takes `nv_rs_hmm_lock`, all that its PTE writes and TLB invalidate need
            // (`nv_rs_uvm_hmm_clear_pte`, `nv_rs_uvm_hmm_tlb_invalidate`).
            confirmed &= unsafe { nv_rs_uvm_hmm_range_taken(tree.gpu_id, tree.va_space_key(), start, end) };
        }
        // a pageable translation there may still be live (its PTE clear or TLB invalidate unconfirmed): the range is
        // not created over it. nvidia_rs only (stock's uvm_hmm_va_block_reclaim unmaps through the block's tracker and
        // treats a failed unmap as a fatal GPU error); the invalidate's own timeout status
        if confirmed { Ok(()) } else { Err(nv_rs_core::rmapi::status::TIMEOUT) }
    }

    fn hold_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel with an unconfirmed stop may still reach this tree's semaphore pools.
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
        }
        Ok(())
    }

    fn keep_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped, so the GPU may still walk this tree and reach what it maps: no
        // UNSET, unmap or free, as for a failed UNSET above. Token 0 (no RM client handle is 0) keeps any later
        // lookup or `alloc_tree` from finding it again; `Kept` prevents changes to its mappings.
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // its HMM pages are held (not unmapped) by normal teardown/range paths; a CPU invalidation still clears
            // their PTE and confirms the TLB invalidate first (nv_rs_uvm_hmm_retire_sync in uvm_node.c). A tree that
            // lost its video memory has no HMM slots left (`nv_rs_uvm_hmm_tree_lost` forgot them), and its root
            // address may be a newer tree's: it marks nothing
            if !tree.vid_lost {
                // SAFETY: the caller holds `nv_rs_uvm_lock`, as `nv_rs_uvm_hmm_tree_held` requires.
                unsafe { nv_rs_uvm_hmm_tree_held(tree.gpu_id, tree.va_space_key()) };
            }
            tree.token = 0;
            tree.hold = TreeHold::Kept;
            tree.quarantine_unset_pending = false;
        }
        Ok(())
    }

    fn external_map_table_full(&mut self, gpu: u8) {
        self.diagnostic = ExternalMapDiagnostic {
            stage: c"map-table".as_ptr(),
            gpu_minor: i32::from(gpu),
            mapped_bytes: 0,
        };
    }

    fn external_alloc_bounds(
        &mut self,
        _gpu_va_space: u64,
        memory: &RmUserObject,
        length: u64,
        offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(match external_object_bounds(memory, length, offset) {
            Ok(_) => status::OK,
            Err(st) => st,
        })
    }

    fn external_alloc_access(
        &mut self,
        _gpu_va_space: u64,
        memory: &RmUserObject,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let backing = match external_object_bounds(memory, length, offset) {
            Ok(info) => info,
            Err(st) => return Ok(st),
        };
        Ok(
            match mmu_v2::external_mapping_attributes(
                attributes.mapping_type,
                attributes.caching_type,
                backing.device_read_only,
                backing.gpu_cacheable,
            ) {
                Ok(_) => status::OK,
                Err(st) => st,
            },
        )
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let backing = match external_object_bounds(memory, length, offset) {
            Ok(info) => info,
            Err(st) => return Ok(st),
        };
        let is_video = backing.is_video;
        let mem_gpu_id = backing.gpu;
        let token_or_vram = backing.address;
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        if has_pending_unmap_overlap(tree.owner, base, length) {
            return Ok(status::BUSY_RETRY);
        }
        let is_peer_vram = is_video && tree.gpu_id != 0 && mem_gpu_id != tree.gpu_id;
        let (mut prot, mut cached) = match mmu_v2::external_mapping_attributes(
            attributes.mapping_type,
            attributes.caching_type,
            backing.device_read_only,
            backing.gpu_cacheable && !is_peer_vram,
        ) {
            Ok(attrs) => attrs,
            Err(st) => return Ok(st),
        };
        if is_peer_vram {
            // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): always uncached in local L2 (`VOL=1`),
            // even if the caller passes `caching_type=2` (`ForceCached`).
            // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
            // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
            cached = false;
            let has_nvlink = unsafe {
                rmapi_node::nvlink_link_count(tree.gpu_id, mem_gpu_id) > 0
                    && rmapi_node::nvlink_link_count(mem_gpu_id, tree.gpu_id) > 0
            };
            prot = mmu_v2::peer_protection(prot, has_nvlink);
        }
        let kind = if is_peer_vram {
            // UVM's default kind, whatever the object recorded (stock divergence SD-52)
            mmu_v2::PTE_KIND_PITCH
        } else if attributes.format_type == 1 {
            mmu_v2::PTE_KIND_GENERIC_16BX2
        } else {
            u64::from(backing.pte_kind_on(tree.gpu_id))
        };
        if is_video {
            if (base & (PAGE_4K - 1)) != 0
                || (offset & (PAGE_4K - 1)) != 0
                || (length & (PAGE_4K - 1)) != 0
            {
                return Ok(status::INVALID_ARGUMENT);
            }
            let mut peer_id: Option<u8> = None;
            // Preflight all segments before writing any PTE: reject unaligned segments and
            // resolve non-BAR1 peer-ID eligibility up front so a failing later segment cannot
            // leave an earlier BAR1/P2P prefix mapped on this GPU.
            let preflight = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        if (cur & (PAGE_4K - 1)) != 0
                            || (seg_phys & (PAGE_4K - 1)) != 0
                            || (seg_len & (PAGE_4K - 1)) != 0
                        {
                            return Err(status::INVALID_ARGUMENT);
                        }
                        if is_peer_vram {
                            #[cfg(not(nv_rs_edu_guest))]
                            if crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            )
                            .is_some()
                            {
                                return Ok(());
                            }
                            if peer_id.is_none() {
                                let Some(pid) =
                                    rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id)
                                else {
                                    return Err(status::INVALID_STATE);
                                };
                                peer_id = Some(pid);
                            }
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = preflight {
                return Ok(st);
            }
            let mut mapped_bytes = 0u64;
            // SAFETY: the map ioctl holds `nv_rs_rmapi_node_lock`, so the RM API node and its memory table stay in
            // place for the whole walk; the closure writes only `tree`, `mapped_bytes` and their page tables.
            let map_res = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        // a peer pair with a GA10x GPU: the owner's video memory through its BAR1 window,
                        // system-memory PTEs (uncached, no atomics): a PCIe write to the peer's BAR; no mailbox
                        #[cfg(not(nv_rs_edu_guest))]
                        if is_peer_vram {
                            if let Some(bus) = crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            ) {
                                match map_peer_bar1(tree, base + cur, bus, seg_len, prot) {
                                    Ok(()) => {
                                        mapped_bytes = mapped_bytes.saturating_add(seg_len);
                                        return Ok(());
                                    }
                                    Err((prefix, st)) => {
                                        mapped_bytes = mapped_bytes.saturating_add(prefix);
                                        return Err(st);
                                    }
                                }
                            }
                        }
                        let pid = if is_peer_vram {
                            peer_id.ok_or(status::INVALID_STATE)?
                        } else {
                            0
                        };
                        match map_external_vram_segment(
                            tree,
                            base + cur,
                            seg_phys,
                            seg_len,
                            is_peer_vram,
                            pid,
                            prot,
                            cached,
                            kind,
                        ) {
                            Ok(()) => {
                                mapped_bytes = mapped_bytes.saturating_add(seg_len);
                                Ok(())
                            }
                            Err(prefix) => {
                                mapped_bytes = mapped_bytes.saturating_add(prefix);
                                Err(status::NO_MEMORY)
                            }
                        }
                    },
                )
            };
            return Ok(finish_or_rollback_external_map(
                tree,
                base,
                mapped_bytes,
                map_res.err(),
            ));
        }
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return Ok(status::INVALID_ARGUMENT);
        }
        let start_page = offset / PAGE_4K;
        let gpu_id = tree.gpu_id;
        if let Err(st) = evict_cached_external_sysmem_l2_with(cached, length, || {
            #[cfg(test)]
            if let Some(res) = tests::l2_evict_override() {
                return res;
            }
            // SAFETY: `map_external` runs under `nv_rs_rmapi_lock` with no active borrow of
            // `LIVE_ENGINES`.
            unsafe { rmapi_node::evict_sysmem_from_l2(gpu_id) }
        }) {
            self.diagnostic = ExternalMapDiagnostic {
                stage: c"l2-evict".as_ptr(),
                // SAFETY: `map_external` runs under `nv_rs_rmapi_lock`, which guards the GPU
                // registry table read by `lookup_gpu_by_uuid`.
                gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                    .map_or(-1, |(minor, _)| i32::from(minor)),
                mapped_bytes: 0,
            };
            return Ok(st);
        }
        let result = map_external_sysmem_runs(
            tree,
            base,
            length,
            start_page,
            gpu_id,
            token_or_vram,
            prot,
            cached,
            kind,
        );
        match result {
            Ok(()) => {
                let st = finish_or_rollback_external_map(tree, base, length, None);
                if st != status::OK {
                    self.diagnostic = ExternalMapDiagnostic {
                        stage: c"tlb-flush".as_ptr(),
                        gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                            .map_or(-1, |(minor, _)| i32::from(minor)),
                        mapped_bytes: length,
                    };
                }
                Ok(st)
            }
            Err(failure) => {
                let _ = finish_or_rollback_external_map(
                    tree,
                    base,
                    failure.mapped_bytes,
                    Some(failure.status),
                );
                self.diagnostic = ExternalMapDiagnostic {
                    stage: failure.stage.as_ptr(),
                    gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                        .map_or(-1, |(minor, _)| i32::from(minor)),
                    mapped_bytes: failure.mapped_bytes,
                };
                Ok(failure.status)
            }
        }
    }

    fn prepare_unmap_external_split(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            return Ok(self.finish_prepare_step(tree, prep, changed));
        }
        Ok(status::OK)
    }

    fn prepare_external_replace_tables(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        memory: &RmUserObject,
        offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let tree_gpu_id = tree.gpu_id;
            let mem_cache: core::cell::Cell<Option<Option<(bool, u32, u64)>>> =
                core::cell::Cell::new(None);
            let mut video_cursor: Option<
                Result<nv_rs_core::rmapi::memory::VideoRangeCursor, NvStatus>,
            > = None;
            let resolve_mem_off = |win_va: u64| {
                let mem = match mem_cache.get() {
                    Some(cached) => cached,
                    None => {
                        let looked_up = Self::lookup_replacement_mem(memory, base, length, offset);
                        mem_cache.set(Some(looked_up));
                        looked_up
                    }
                }?;
                let win_off = offset.checked_add(win_va - base)?;
                Some((mem, win_off))
            };
            let (prep, changed) = tree.prepare_replace_small_tables(
                base,
                length,
                |win_va| {
                    let Some((mem, win_off)) = resolve_mem_off(win_va) else {
                        return false;
                    };
                    Self::replacement_window_uses_2m(
                        tree_gpu_id,
                        memory,
                        mem,
                        win_off,
                        &mut video_cursor,
                    )
                },
                |win_start, win_len| {
                    let Some((mem, win_off)) = resolve_mem_off(win_start) else {
                        return false;
                    };
                    Self::replacement_window_uses_64k(tree_gpu_id, mem, win_off, win_len)
                },
            );
            return Ok(self.finish_prepare_step(tree, prep, changed));
        }
        Ok(status::OK)
    }

    fn release_external_replace_reservations(
        &mut self,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.release_reserved_pages();
        }
        Ok(())
    }

    fn reserve_deferred_external_pins(
        &mut self,
        gpu_va_space: u64,
        count: usize,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let Some(required) = tree.deferred_external_pins.len().checked_add(count) else {
                return Ok(status::NO_MEMORY);
            };
            if !tree.deferred_external_pins.reserve_total(required) {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }

    fn defer_external_pin_on_va_space_destroy(
        &mut self,
        gpu_va_space: u64,
        pin: u32,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // Capacity is pre-reserved via `reserve_deferred_external_pins` before every external
            // mapping and middle-split pin insertion so teardown handoff cannot OOM and lose ownership.
            let pushed = tree.deferred_external_pins.push(pin);
            debug_assert!(
                pushed.is_some(),
                "deferred_external_pins must have pre-reserved capacity"
            );
        }
        Ok(())
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self
            .unmap_external_checked(gpu_va_space, base, length)?
            .status())
    }

    fn unmap_external_checked(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<UnmapOutcome, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space).filter(|tree| !tree.lost_and_stopped()) {
            // Split a 2 MiB or 64 KiB PTE that the range covers only in part before anything is
            // unmapped, so a split OOM or intermediate-invalidate timeout returns PreUnmapFailed
            // with every translation of the range still in place.
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            if prep.is_err() {
                let st = self.finish_prepare_step(tree, prep, changed);
                return Ok(UnmapOutcome::PreUnmapFailed(st));
            }
            // Every PTE clear must succeed before returning `Ok` and allowing VaSpace to unpin
            // backing memory; if any VRAM write or PDE0 read was refused, latch rollback and report
            // `PostUnmapUnconfirmed` so the pin stays held and the VA space is quarantined.
            let unmapped = tree.unmap_range(base, length);
            let flushed = tree.flush_tlb_checked();
            if !unmapped {
                tree.note_refused_clear();
                return Ok(UnmapOutcome::PostUnmapUnconfirmed(status::NO_MEMORY));
            }
            if let Err(st) = flushed {
                tree.tlb_rollback_pending = true;
                return Ok(UnmapOutcome::PostUnmapUnconfirmed(st));
            }
        }
        Ok(UnmapOutcome::Ok)
    }

    fn pin_external(
        &mut self,
        client: u32,
        object: u32,
    ) -> Result<Result<u32, NvStatus>, Unavailable> {
        // Under the RM API node's lock, as `map_external` just checked the object.
        Ok(unsafe { rmapi_node::uvm_pin_memory(client, object) })
    }

    fn unpin_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        unsafe { rmapi_node::uvm_unpin_memory(pin) };
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(channel.control_fd, channel.client, channel.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        // a GA10x channel lives in GSP-RM; its context buffers come from the kernel side (ga10x_objects.rs), and it
        // must run in the RM VA space the GPU VA space was registered with (nvGpuOpsVerifyChannel)
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_retain_into(
            channel.client,
            channel.object,
            find_tree(gpu_va_space).map(|tree| (tree.gpu_id, tree.rm_space_id)),
            out,
        ) {
            // the fault handler's instance table learns it only once the registration is admitted
            // (`add_user_channel`)
            return Ok(NvStatus(st));
        }
        let (runlist_id, group_id, _chid, _inst_addr, ctx_vram, ctx_size) =
            match unsafe { rmapi_node::lookup_channel(channel.client, channel.object) } {
                Ok(found) => found,
                Err(st) => return Ok(st),
            };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if runlist_id == 0 && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::OK);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        if resource.descriptor == 0 || resource.size == 0 {
            return Ok(status::OK);
        }
        if has_pending_unmap_overlap(tree.owner, va, resource.size) {
            return Ok(status::BUSY_RETRY);
        }
        // Bit 63 marks system memory (FECS events and all ZERO_FB GR buffers).
        let (descriptor, video) = (
            resource.descriptor & !(1u64 << 63),
            resource.descriptor >> 63 == 0,
        );
        let pages = resource.size / PAGE_4K;
        if let Err(mapped) = tree.map_4k_pages_batched(va, pages, |i| {
            mmu_v2::channel_resource_pte(resource.id, descriptor + i * PAGE_4K, video)
        }) {
            if mapped > 0 {
                tree.clear_channel_range(va, mapped * PAGE_4K);
                tree.flush_rollback_tlb();
            }
            return Ok(status::NO_MEMORY);
        }
        if pages > 0 {
            tree.channel_tlb_dirty = true;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn flush_channel_resources(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::OK);
        };
        if !tree.channel_tlb_dirty {
            return Ok(status::OK);
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.clear_channel_range(va, (size / PAGE_4K) * PAGE_4K);
        }
        Ok(())
    }

    fn add_user_channel(
        &mut self,
        gpu_va_space: u64,
        rm: &RmUserObject,
        _channel: u64,
    ) -> Result<NvStatus, Unavailable> {
        // the fault handler's instance table, keyed by the GPU VA space's page tree (a GA10x
        // channel only: `channel_retained` finds no other); a full table refuses the registration
        if let Some(tree) = find_tree(gpu_va_space)
            && !r620_table::retained(rm.client, rm.object, tree.gpu_id, tree.va_space_key())
        {
            return Ok(status::NO_MEMORY);
        }
        Ok(status::OK)
    }

    fn bind_channel(
        &mut self,
        gpu_va_space: u64,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        if let Some(tree) = find_tree_mut(gpu_va_space)
            && let Err(st) = tree.ensure_ready()
        {
            return Ok(st);
        }
        // GA10x: GSP-RM binds the buffers at UVM's VAs (PROMOTE_CTX); the mappings are in place
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_bind(client, handle, resources) {
            return Ok(NvStatus(st));
        }
        let gpu_id = match unsafe { rmapi_node::channel_gpu_id(client, handle) } {
            Ok(id) => id,
            Err(st) => return Ok(st),
        };
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB)
            // referenced by the saved golden context image once per V2 VA space, before
            // promoting the channel context so OOM leaves channel state untouched and
            // fails the current bind while preserving retry on a later bind.
            if !resources.is_empty() && !tree.globals_mapped {
                let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
                if !map_global_ctx_buffers(tree, &globals) {
                    tree.flush_rollback_tlb();
                    return Ok(status::NO_MEMORY);
                }
                tree.globals_mapped = true;
            }
        }
        // SAFETY: a UVM ioctl holds `nv_rs_rmapi_node_lock`, which guards the RM node that this looks the channel up in.
        Ok(bind_and_invalidate(gpu_va_space, || unsafe {
            rmapi_node::bind_channel_context(client, handle, resources)
        }))
    }

    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        Ok(unsafe { rmapi_node::stop_channel_context(client, handle, immediate) })
    }

    fn remove_user_channel(&mut self, gpu_va_space: u64, channel: u64) -> Result<(), Unavailable> {
        // the entry `add_user_channel` made under this GPU VA space's name, also while its tree is held; a tree already
        // gone took its entries (`va_space_gone`)
        if let Some(tree) = find_held_tree(gpu_va_space) {
            r620_table::released(tree.gpu_id, tree.va_space_key(), channel);
        }
        Ok(())
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if !eager_pages_admit_now(length) {
            return Ok(status::NO_MEMORY);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cached: bool,
    ) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let pool_len = (table.pools.as_slice()[pool_idx].pages.len() as u64) * PAGE_4K;
        if has_pending_unmap_overlap(tree.owner, base, pool_len) {
            return Ok(status::BUSY_RETRY);
        }
        let Some(mapping_slot) = tree.semaphore_pool_slot(pool_idx) else {
            return Ok(status::NO_MEMORY);
        };
        let pool = &mut table.pools.as_mut_slice()[pool_idx];
        let st = tree.map_semaphore_pool(
            mapping_slot,
            pool_idx,
            pool,
            base,
            protection,
            cached,
            |gpu_id, cpu| {
                // SAFETY: `cpu` is a live kernel page owned by `pool.pages` and `gpu_id` is
                // registered; `nv_rs_uvm_cpu_to_dma` returns its GPU DMA address or 0 on failure.
                unsafe { nv_rs_uvm_cpu_to_dma(gpu_id, cpu) }
            },
        );
        if st != status::OK {
            return Ok(st);
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base)
            && let Some(tree) = find_tree_mut(gpu_va_space)
        {
            let pool = &mut table.pools.as_mut_slice()[pool_idx];
            let _ = tree.unmap_semaphore_pool(pool_idx, pool, invalidate_semaphore_tlb);
        }
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        // SAFETY: caller holds `nv_rs_uvm_lock`, serializing `CURRENT_*` and `SEM_POOLS`.
        let (owner, vma, table) = unsafe {
            (
                *ptr::addr_of!(CURRENT_UVM_FILE),
                *ptr::addr_of!(CURRENT_MMAP_VMA),
                &*ptr::addr_of!(SEM_POOLS),
            )
        };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        if !insert_cpu_pages(vma, base, table.pools.as_slice()[pool_idx].pages.as_slice()) {
            return Ok(status::NO_MEMORY);
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        if self.releasing_file {
            return Ok(status::OK);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base) {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            if let Err(error) =
                table.release_pool(pool_idx, trees.as_mut_slice(), invalidate_semaphore_tlb)
            {
                return Ok(error);
            }
        }
        Ok(status::OK)
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        if has_pending_unmap_overlap(tree.owner, base, length) {
            return Ok(status::BUSY_RETRY);
        }
        let pages = length / PAGE_4K;
        for i in 0..pages {
            if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                if i > 0 {
                    tree.clear_channel_range(base, i * PAGE_4K);
                    tree.flush_rollback_tlb();
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if let Err(st) = tree.flush_tlb_checked() {
            tree.clear_channel_range(base, length);
            tree.flush_rollback_tlb();
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.clear_channel_range(base, (length / PAGE_4K) * PAGE_4K);
            tree.flush_rollback_tlb();
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if length == 0 || !length.is_multiple_of(PAGE_4K) {
            return Ok(status::NO_MEMORY);
        }
        // SAFETY: caller holds `nv_rs_uvm_lock`, under which alone `CURRENT_UVM_FILE` is set and read.
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        if has_pending_unmap_overlap(owner, base, length) {
            return Ok(status::BUSY_RETRY);
        }
        if !eager_pages_admit_now(length) {
            return Ok(status::NO_MEMORY);
        }
        let page_count_u64 = length / PAGE_4K;
        if page_count_u64 > MAX_MANAGED_PAGES {
            return Ok(status::NO_MEMORY);
        }
        let Ok(pages) = usize::try_from(page_count_u64) else {
            return Ok(status::NO_MEMORY);
        };
        let Some(ptr_array_bytes) = pages.checked_mul(mem::size_of::<*mut c_void>()) else {
            return Ok(status::NO_MEMORY);
        };
        // SAFETY: as above, for `CURRENT_MMAP_VMA`.
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        // SAFETY: reads two flags of each slot of a static array and follows no pointer. `.mmap` does not hold the RM
        // API node lock, so a flag can change right after: it only decides whether the fault poll is started below, and
        // that worker looks again under both locks.
        let any_on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        {
            // SAFETY: caller holds `nv_rs_uvm_lock`; borrow ends before rollback/free.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            if !eager_trees_ready_trylock(trees.as_mut_slice(), owner) {
                return Ok(status::BUSY_RETRY);
            }
        }
        let slot_idx = {
            // SAFETY: caller holds `nv_rs_uvm_lock`; borrow ends before rollback/free.
            let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            if let Some(idx) = table.iter().position(|e| !e.active && !e.pending_free) {
                idx
            } else {
                let Some(idx) = table.push(ManagedRange::empty()) else {
                    return Ok(status::NO_MEMORY);
                };
                idx
            }
        };
        // SAFETY: a zeroed allocation, or null, checked next. The rollback or the range frees it.
        let ptr_array = unsafe { nv_rs_uvm_kvzalloc(ptr_array_bytes).cast::<*mut c_void>() };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let mut allocated = 0usize;
        let mut failed = false;
        let mut mapped_any_gpu = false;
        {
            // SAFETY: caller holds `nv_rs_uvm_lock`; borrow ends before `rollback_managed_map_cpu_gpu`.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            // Allocation and CPU insertion go a chunk at a time; GPU PTEs stay one per page.
            while allocated < pages && !failed {
                // SAFETY: process context, which may sleep: only the mutex `nv_rs_uvm_lock` and `mmap_lock` are held.
                unsafe { nv_rs_uvm_cond_resched() };
                let first = allocated;
                let n = (pages - first).min(MANAGED_INSERT_BATCH);
                // SAFETY: `first + n <= pages`, the zeroed array's length.
                let rc = unsafe {
                    nv_rs_uvm_alloc_insert_pages(
                        vma,
                        base + (first as u64) * PAGE_4K,
                        ptr_array.add(first),
                        n as u32,
                    )
                };
                // a failed chunk may have filled some entries; the rollback skips the null ones
                allocated = first + n;
                failed = rc != 0;
                for i in first..allocated {
                    // SAFETY: `i < allocated <= pages`, the length of the array, which was zeroed before it was filled.
                    let cpu = unsafe { ptr::read(ptr_array.add(i)) };
                    let va = base + (i as u64) * PAGE_4K;
                    for tree in trees.iter_mut() {
                        if !failed && takes_eager_managed_mappings(tree, owner) {
                            // SAFETY: `!failed`, so the chunk was allocated whole and `cpu` is a page of it.
                            let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                            if dma == 0 {
                                failed = true;
                                break;
                            }
                            mapped_any_gpu = true;
                            failed = !tree.map_page_4k_in(
                                va,
                                dma,
                                Protection::ReadWriteAtomic,
                                false,
                                SplitTlb::TryLock,
                            );
                        }
                    }
                    if failed {
                        break;
                    }
                }
            }
        }
        if failed {
            rollback_managed_map_cpu_gpu(slot_idx, owner, base, allocated, ptr_array, mapped_any_gpu);
            return Ok(status::NO_MEMORY);
        }
        // SAFETY: caller holds `nv_rs_uvm_lock`; `trees` and `MANAGED_RANGES` are disjoint.
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        flush_eager_managed_trees_trylock(trees.as_mut_slice(), owner);
        // SAFETY: as above: caller holds `nv_rs_uvm_lock`, and the borrow of the block above has ended.
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            pending_free: false,
            unmap_pending: false,
            unheld_unmap_pending: false,
            removed_from: BlockPageMask::empty(),
            vid_losses: vid_losses(),
            owner,
            closed_owner: 0,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
        };
        if any_on_demand {
            // SAFETY: only queues the fault worker.
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        if let Some(slot) = table
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot, false);
        }
        Ok(())
    }

    fn managed_unmap_range(&mut self, start: u64, end: u64) -> Result<NvStatus, Unavailable> {
        // SAFETY: `CURRENT_UVM_FILE` and `MANAGED_RANGES` are synchronized by `nv_rs_uvm_lock`.
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        Ok(close_eager_range(owner, start, end))
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        for pool in table.pools.iter().filter(|pool| pool.owner == owner) {
            let Some(offset) = addr.checked_sub(pool.base) else {
                continue;
            };
            let page_offset = (offset % PAGE_4K) as u32;
            if page_offset <= PAGE_4K as u32 - 4
                && let Some(&cpu) = pool.pages.as_slice().get((offset / PAGE_4K) as usize)
            {
                unsafe { nv_rs_uvm_write32(cpu, page_offset, payload) };
                return Ok(status::OK);
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let tree_owner = tree.owner;
        if has_pending_unmap_overlap(tree_owner, base, length) {
            return Ok(status::BUSY_RETRY);
        }
        if !length.is_multiple_of(PAGE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let pages = length / PAGE_4K;
        // A one-page request needs one range lookup and the same two DMA
        // translations as the general preflight/write path.
        if pages == 1 {
            let Some(range) = table.iter().find(|r| {
                r.active
                    && (tree_owner == 0 || r.owner == tree_owner)
                    && base >= r.base
                    && base < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((base - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) } == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(base, phys, false, Protection::ReadWriteAtomic, false) {
                return Ok(status::NO_MEMORY);
            }
            if let Err(st) = tree.flush_tlb_checked() {
                return Ok(st);
            }
            return Ok(status::OK);
        }
        let bounds = |r: &ManagedRange| {
            (r.active && (tree_owner == 0 || r.owner == tree_owner))
                .then(|| (r.base, r.base.saturating_add(u64::from(r.pages) * PAGE_4K)))
        };
        let mut cursor = RangeCursor::new(table.as_slice(), bounds);
        // Preflight range lookup and DMA translation before writing any PTE so
        // an invalid tail page never leaves a partial prefix mapped.
        for i in 0..pages {
            let Some(va) = i.checked_mul(PAGE_4K).and_then(|d| base.checked_add(d)) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() {
                return Ok(status::INVALID_ADDRESS);
            }
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if phys == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
        }
        for i in 0..pages {
            let va = base + i * PAGE_4K;
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                if i > 0 {
                    tree.flush_rollback_tlb();
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn external_map_rollback_pending(&self, gpu_va_space: u64) -> bool {
        find_tree(gpu_va_space).is_some_and(SysmemPageTree::rollback_pending)
    }

    fn flush_pending_external_rollback(
        &mut self,
        gpu_va_space: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space)
            && let Err(st) = tree.ensure_ready()
        {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn quarantine_uninvalidated_va_space(
        &mut self,
        gpu_va_space: u64,
        unbind_pdb: bool,
    ) -> Result<QuarantineOutcome, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(QuarantineOutcome::Confirmed);
        };
        Ok(quarantine_tree_with(
            tree,
            unbind_pdb,
            |client, handle, gsp_backed| unsafe {
                rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed)
            },
        ))
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        reason: ManagedUnmapReason,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let end = base.saturating_add(length);
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let eff_owner = if owner != 0 { owner } else { tree.owner };
            let keep_eager = reason == ManagedUnmapReason::CpuMigrate
                && !gpu_can_service_eager_replayable_faults(tree.gpu_id);
            let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.as_slice();
            if keep_eager
                && !tree.rollback_pending()
                && range_span_fully_kept(table, eff_owner, base, end)
            {
                return Ok(status::OK);
            }
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            let prep_st = self.finish_prepare_step(tree, prep, changed);
            if prep_st != status::OK {
                return Ok(prep_st);
            }
            let has_kept_overlap = keep_eager
                && table.iter().any(|range| {
                    range.keeps_eager_gpu_mapping(eff_owner)
                        && range.base < end
                        && base < range.end()
                });
            let unmapped = if !has_kept_overlap {
                tree.unmap_range(base, length)
            } else {
                let pages = length / PAGE_4K;
                let mut ok = true;
                for i in 0..pages {
                    let va = base + i * PAGE_4K;
                    let kept = table.iter().any(|range| {
                        range.keeps_eager_gpu_mapping(eff_owner)
                            && va >= range.base
                            && va < range.end()
                    });
                    if !kept {
                        ok &= tree.unmap_page_4k(va);
                    }
                }
                ok
            };
            if let Err(st) = tree.flush_tlb_checked() {
                tree.tlb_rollback_pending = true;
                return Ok(st);
            }
            if !unmapped {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    pending_free: bool,
    unmap_pending: bool,
    /// Held for one tree (`managed_slot_held`), and its PTEs in another, non-blocked tree could
    /// not be removed yet: the drain retries that removal (and flushes) without waiting for the
    /// hold, which only keeps the backing. The drain also sets it when the hold of one of several
    /// held trees ends ([`SysmemPageTree::managed_unmap_skipped`]).
    unheld_unmap_pending: bool,
    /// The [`PAGE_TREES`] slots of the trees this closed range has been removed from (one bit each, as for the pages of
    /// a block): a range that waits for one GPU is not removed from the others, and does not flush them, again. A slot
    /// never moves, and a tree made later in a free one never mapped a closed range. A slot past the mask reads as
    /// "not removed", which only repeats the removal and the flush.
    removed_from: BlockPageMask,
    /// [`VID_LOSSES`] when the range was made. A tree that lost its tables later ([`SysmemPageTree::vid_loss`]) can
    /// still name its pages; in one that had lost them before, it was never mapped.
    vid_losses: u64,
    owner: usize,
    closed_owner: u16,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            pending_free: false,
            unmap_pending: false,
            unheld_unmap_pending: false,
            removed_from: BlockPageMask::empty(),
            vid_losses: 0,
            owner: 0,
            closed_owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
        }
    }

    fn end(&self) -> u64 {
        self.base.saturating_add(u64::from(self.pages) * PAGE_4K)
    }

    fn keeps_eager_gpu_mapping(&self, owner: usize) -> bool {
        self.active && (owner == 0 || self.owner == owner)
    }

    fn matches_tree(&self, tree: &SysmemPageTree) -> bool {
        if tree.vid_lost && self.vid_losses >= tree.vid_loss {
            return false;
        }
        if self.closed_owner != 0 {
            tree.closed_owner == self.closed_owner
        } else {
            self.owner == 0 || tree.owner == self.owner
        }
    }

    /// The range is closed, and its PTEs may still be in `tree`, the slot `index` of [`PAGE_TREES`].
    fn left_in_tree(&self, index: usize, tree: &SysmemPageTree) -> bool {
        tree.active && self.matches_tree(tree) && !self.removed_from.test(index)
    }

    /// Removes the range's PTEs from each of its trees that still has them ([`Self::left_in_tree`]) and that no hold
    /// blocks ([`managed_teardown_blocked`]), and notes the skipped removal on the blocked ones
    /// ([`SysmemPageTree::managed_unmap_skipped`]). False: a removal failed. `trees` is all of [`PAGE_TREES`].
    ///
    /// It flushes nothing. Each tree it tried owes an invalidate from here on, also after a failed removal, which can
    /// have cleared part of the range. A tree the range was removed from before owes nothing new: what it still owes is
    /// on the tree. The caller decides when to flush, before the backing goes.
    fn unmap_from_unheld_trees(&mut self, trees: &mut [SysmemPageTree], tlb: SplitTlb) -> bool {
        let length = u64::from(self.pages).saturating_mul(PAGE_4K);
        let mut removed = true;
        for (index, tree) in trees.iter_mut().enumerate() {
            if !self.left_in_tree(index, tree) {
                continue;
            }
            if managed_teardown_blocked(tree) {
                tree.managed_unmap_skipped = true;
                continue;
            }
            if tree.unmap_range_for_free(self.base, length, tlb) {
                self.removed_from.set(index);
            } else {
                removed = false;
            }
            tree.tlb_flush_needed = true;
        }
        removed
    }
}

static NEXT_CLOSED_OWNER: core::sync::atomic::AtomicU16 = core::sync::atomic::AtomicU16::new(1);

/// A retirement identity no pending range or tree still carries: a range held for a kept
/// tree can stay pending for long, and a reused id would let it match another file's tree.
/// Callers hold the UVM lock. With every id taken (65,535 retained files) the next one is
/// reused, as before.
fn next_closed_owner() -> u16 {
    let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    let in_use = |id: u16| {
        ranges.iter().any(|slot| slot.closed_owner == id)
            || trees.iter().any(|tree| tree.active && tree.closed_owner == id)
    };
    let mut candidate = 0;
    for _ in 0..=u16::MAX as u32 {
        let id = NEXT_CLOSED_OWNER.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if id == 0 {
            continue;
        }
        if !in_use(id) {
            return id;
        }
        candidate = id;
    }
    candidate.max(1)
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();

/// Semaphore pools and managed ranges allocate all their kernel pages at once. Admit
/// `request` bytes under the host-RAM budget, counting the live pools and ranges (pending
/// frees still hold their pages); there is no per-request cap (stock `uvm_mmap` has none).
/// Callers hold the UVM lock.
#[inline(never)]
fn eager_pages_admit_now(request: u64) -> bool {
    let pools = unsafe { &*ptr::addr_of!(SEM_POOLS) };
    let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
    let mut in_use = 0u64;
    for p in pools.pools.iter().filter(|p| !p.pages.is_empty()) {
        in_use = in_use.saturating_add(p.pages.len() as u64 * PAGE_4K);
    }
    for r in ranges.iter().filter(|r| r.active || r.pending_free) {
        in_use = in_use.saturating_add(u64::from(r.pages) * PAGE_4K);
    }
    let budget = unsafe { nv_rs_uvm_eager_budget_bytes() };
    nv_rs_core::uvm::va_space::eager_pages_admit(in_use, request, budget)
}
/// How many page trees have lost their video memory tables so far ([`lose_vid_area`]). Read and written under
/// `nv_rs_uvm_lock`.
static VID_LOSSES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

fn vid_losses() -> u64 {
    VID_LOSSES.load(core::sync::atomic::Ordering::Relaxed)
}

static TLB_FLUSH_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// How many times [`nv_rs_uvm_drain_deferred_frees`] tells the deferred worker to come back
/// while a managed flush stays unconfirmed. The worker waits 100 ms between those
/// (`nv_rs_uvm_queue_backing_reclaim`). After 32 asks (~3.2 s) the next call returns false
/// and the worker stops. The pages stay pending until a later drain confirms the flush.
const MANAGED_FLUSH_WORKER_TRIES: u32 = 32;
static MANAGED_FLUSH_TRIES_LEFT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(MANAGED_FLUSH_WORKER_TRIES);

/// Schedules the deferred reclaim worker to retry pending RC `SCHED_DISABLE` restores and owed
/// channel enables (`rmapi_node::retry_pending_restores`) on the existing 100 ms retry cadence
/// until hardware confirms restoration.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn queue_rc_sched_restore_reclaim() {
    crate::uvm_interface_ffi::queue_backing_reclaim();
}

fn arm_managed_flush_worker() {
    MANAGED_FLUSH_TRIES_LEFT.store(
        MANAGED_FLUSH_WORKER_TRIES,
        core::sync::atomic::Ordering::Release,
    );
}

/// Publishes a deferred managed-range TLB flush/reclaim, re-arms the retry worker, and
/// schedules the deferred drain work item. Callers must update any `pending_free` slot
/// fields before calling this helper so `Acquire` loads observe the updated slot state.
fn publish_and_schedule_deferred_tlb_drain() {
    TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
    arm_managed_flush_worker();
    // SAFETY: Scheduling the deferred drain work item is safe under `nv_rs_uvm_lock`.
    unsafe { nv_rs_uvm_schedule_deferred_drain() };
}

/// True when the worker should come back for an unconfirmed managed flush that still has a try left.
fn managed_flush_worker_retry() -> bool {
    if !TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire) {
        arm_managed_flush_worker();
        return false;
    }
    let left = MANAGED_FLUSH_TRIES_LEFT.load(core::sync::atomic::Ordering::Acquire);
    if left == 0 {
        return false;
    }
    MANAGED_FLUSH_TRIES_LEFT.store(left - 1, core::sync::atomic::Ordering::Release);
    true
}

fn free_managed_backing_pages(pages: usize, ptr_array: *mut *mut c_void) {
    if !ptr_array.is_null() {
        for i in 0..pages {
            let cpu = unsafe { ptr::read(ptr_array.add(i)) };
            if !cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
}

/// Flushes `tree`'s TLB, before managed backing goes back to Linux or after eager managed mappings.
/// False: not confirmed (`nv_rs_rmapi_lock` busy, a GA10x flush timed out, or this GPU has no flush
/// that succeeded), so the backing stays `pending_free` for the next drain.
///
/// Records the outcome in [`SysmemPageTree::tlb_flush_needed`]: an unconfirmed invalidate stays owed,
/// and a confirmed one also settles what the tree owed from before. It invalidates the whole tree
/// (`root_phys`), and every PTE store a debt stands for came earlier under `nv_rs_uvm_lock`, which the
/// caller holds. No caller passes a kept tree.
fn managed_tlb_flushed(tree: &mut SysmemPageTree, rmapi_lock_held: bool) -> bool {
    #[cfg(test)]
    let flushed = if tests::REAL_GPU_TLB_FLUSH.with(core::cell::Cell::get) {
        // SAFETY: the drain holds the RM API lock. `flush_gpu_tlb_trylock` needs a host stub this
        // crate does not link, and the tests do not take that path.
        unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) }
    } else {
        tests::managed_tlb_flush(tree.owner, tree.gpu_id, rmapi_lock_held)
    };
    #[cfg(not(test))]
    // SAFETY: `flush_gpu_tlb` needs `nv_rs_rmapi_lock`, which the caller holds when `rmapi_lock_held`;
    // `flush_gpu_tlb_trylock` takes it itself.
    let flushed = unsafe {
        if rmapi_lock_held {
            rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys)
        } else {
            rmapi_node::flush_gpu_tlb_trylock(tree.gpu_id, tree.root_phys)
        }
    };
    tree.tlb_flush_needed = !flushed;
    flushed
}

fn drain_deferred_tlb_and_frees(rmapi_lock_held: bool) {
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` access, and keeps no reference to it.
    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let has_pending_free = ranges.iter().any(|s| s.pending_free);
    let tlb_pending = TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire);
    // A clear flag alone does not end the pass: a range that waits only for a held tree
    // (`managed_slot_held`) leaves it clear, and whichever drain runs next has to notice that
    // the hold is gone.
    if !tlb_pending && !has_pending_free {
        return;
    }
    // SAFETY: as above, for `PAGE_TREES`, which `ranges` does not alias.
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let split_tlb = if rmapi_lock_held {
        SplitTlb::Locked
    } else {
        SplitTlb::TryLock
    };
    let mut unheld_left = false;
    // Work that no earlier pass has tried, for example of a tree whose hold has ended.
    let mut new_work = false;
    if has_pending_free {
        // A tree whose hold has ended still has the PTEs of the ranges that were unmapped during it, also of a range
        // that another tree holds.
        for (index, tree) in trees.iter_mut().enumerate() {
            if tree.managed_unmap_skipped && !managed_teardown_blocked(tree) {
                tree.managed_unmap_skipped = false;
                for slot in ranges.iter_mut() {
                    if slot.pending_free && slot.unmap_pending && slot.left_in_tree(index, tree) {
                        // Also when the range already waits for a removal from another tree.
                        new_work = true;
                        slot.unheld_unmap_pending = true;
                    }
                }
            }
        }
        for slot in ranges.iter_mut() {
            if !slot.pending_free || !slot.unmap_pending {
                continue;
            }
            // A hold keeps the backing and the PTEs in the held tree. PTEs still to be removed from the other trees
            // do not wait for it.
            let held = managed_slot_held(slot, trees.as_slice());
            if held && !slot.unheld_unmap_pending {
                continue;
            }
            // The trees are flushed below, once for all ranges.
            let unheld_failed = !slot.unmap_from_unheld_trees(trees.as_mut_slice(), split_tlb);
            // The first failed removal of this range, whether or not a tree has noted that it was skipped.
            new_work |= unheld_failed && !slot.unheld_unmap_pending;
            // Kept also without a hold: one that appears before the next pass must not postpone the retry.
            slot.unheld_unmap_pending = unheld_failed;
            unheld_left |= unheld_failed;
            if !held && !unheld_failed {
                slot.unmap_pending = false;
                slot.base = 0;
            }
        }
    }
    // Flush only the trees that owe an invalidate, at most once per pass. Whoever removes PTEs of a range records it on
    // the tree (`ManagedRange::unmap_from_unheld_trees`) and does not try a tree again that the range is gone from. So
    // a range that waits for one GPU, for its invalidate or for the removal itself, does not flush the others of its
    // file again.
    let mut all_flushed = true;
    for (index, tree) in trees.iter_mut().enumerate() {
        tree.drain_flush_failed = tree.owes_tlb_flush() && !managed_tlb_flushed(tree, rmapi_lock_held);
        if tree.drain_flush_failed {
            // The debt stays on the tree: a hold on another tree of the file can take the range
            // that asked for this flush out of the next pass.
            all_flushed = false;
            new_work |= !mem::replace(&mut tree.flush_failure_known, true);
        } else if tree.flush_failure_known {
            // A removal that is still to be repeated owes the next flush too. If a success in between made its failure
            // new work, flushes that fail in turns would give the worker new tries for ever.
            tree.flush_failure_known = ranges
                .iter()
                .any(|slot| slot.pending_free && slot.unmap_pending && slot.left_in_tree(index, tree));
        }
    }
    let mut any_pending_failed = false;
    if has_pending_free {
        for slot in ranges.iter_mut() {
            if !slot.pending_free || managed_slot_held(slot, trees.as_slice()) {
                continue;
            }
            let owner_flushed = !trees
                .iter()
                .any(|tree| tree.active && slot.matches_tree(tree) && tree.drain_flush_failed);
            if !slot.unmap_pending && owner_flushed {
                free_managed_backing_pages(slot.pages as usize, slot.cpu_pages);
                *slot = ManagedRange::empty();
            } else {
                any_pending_failed = true;
            }
        }
    }
    let left = !all_flushed || any_pending_failed || unheld_left;
    if left && (new_work || !tlb_pending) {
        // Work this pass found itself (a hold was lifted): nothing else has woken the worker. A set flag does not mean
        // that it still comes: it can have used up its tries on another GPU ([`MANAGED_FLUSH_WORKER_TRIES`]).
        publish_and_schedule_deferred_tlb_drain();
    } else {
        TLB_FLUSH_PENDING.store(left, core::sync::atomic::Ordering::Release);
    }
}

/// Managed-range teardown leaves a tree's mappings alone while a channel in it may still run:
/// after an unconfirmed stop ([`TreeHold::Unstopped`]) and once the tree is kept whole
/// ([`TreeHold::Kept`]). The range then stays pending with its backing pages, the fail-safe
/// `channel_stop` describes, instead of losing PTEs under a running channel (#2089).
///
/// The same goes for a tree that lost its video memory tables ([`SysmemPageTree::vid_lost`]): PTEs
/// in them cannot be removed any more, so the backing waits until the tree is gone.
fn managed_teardown_blocked(tree: &SysmemPageTree) -> bool {
    tree.vid_lost || matches!(tree.hold, TreeHold::Unstopped | TreeHold::Kept)
}

/// A pending range that waits for a held or lost tree ([`managed_teardown_blocked`]): no invalidate
/// can make progress on it, so it neither asks for TLB flushes nor keeps the global flush flag set.
fn managed_slot_held(slot: &ManagedRange, trees: &[SysmemPageTree]) -> bool {
    trees
        .iter()
        .any(|tree| tree.active && slot.matches_tree(tree) && managed_teardown_blocked(tree))
}

fn free_managed_range_slot(slot: &mut ManagedRange, rmapi_lock_held: bool) {
    if !slot.active {
        return;
    }
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    // SAFETY: caller holds `nv_rs_uvm_lock` and keeps no reference to `PAGE_TREES`; `slot` is in `MANAGED_RANGES`.
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    // 1. Unmap 4 KiB, 64 KiB, and 2 MiB PDE0 entries before flushing TLB.
    let split_tlb = if rmapi_lock_held {
        SplitTlb::Locked
    } else {
        SplitTlb::TryLock
    };
    let held = managed_slot_held(slot, trees.as_slice());
    let unheld_failed = !slot.unmap_from_unheld_trees(trees.as_mut_slice(), split_tlb);
    let all_unmapped = !held && !unheld_failed;
    // 2. Flush GPU TLBs before returning backing host pages to Linux. A range held for a tree
    //    keeps its pages until the hold is gone, but every tree whose PTEs were removed above is
    //    still invalidated now: a cached translation on a healthy GPU must not outlive its PTEs
    //    because another GPU's tree is held. A tree whose invalidate cannot be confirmed keeps
    //    owing it (`tlb_flush_needed`), whatever holds the range later.
    let mut all_flushed = !held;
    let mut flush_failed = false;
    for tree in trees.iter_mut() {
        if tree.active
            && slot.matches_tree(tree)
            && !managed_teardown_blocked(tree)
            && !managed_tlb_flushed(tree, rmapi_lock_held)
        {
            all_flushed = false;
            flush_failed = true;
        }
    }
    // 3. Free backing host pages only after GPU PTE removal and TLB invalidation have completed.
    //    If trylock contended under mmap_lock or the flush timed out, keep ownership
    //    in-place in this slot (allocation-free) marked `pending_free` (preserving `slot.owner`
    //    so deferred drains only require this owner's trees to flush).
    if (all_unmapped && all_flushed) || ptr_array.is_null() {
        free_managed_backing_pages(pages, ptr_array);
        *slot = ManagedRange::empty();
    } else {
        slot.active = false;
        slot.pending_free = true;
        slot.unmap_pending = !all_unmapped;
        // A failed removal from a non-blocked tree is remembered also without a hold: a hold that
        // appears later sends the drain to the held branch, which retries it only by this flag.
        slot.unheld_unmap_pending = unheld_failed;
        if all_unmapped {
            slot.base = 0;
        }
        // A range that waits only for a held tree waits for its retirement, not for a flush
        // (unless a healthy tree's flush failed).
        if !held || flush_failed || slot.unheld_unmap_pending {
            publish_and_schedule_deferred_tlb_drain();
        }
    }
}

fn alloc_page_ptr_array(pages: usize) -> Option<*mut *mut c_void> {
    if pages == 0 {
        return None;
    }
    let bytes = pages.checked_mul(mem::size_of::<*mut c_void>())?;
    // SAFETY: `bytes` is non-zero and checked against overflow.
    let arr = unsafe { nv_rs_uvm_kvzalloc(bytes).cast::<*mut c_void>() };
    if arr.is_null() { None } else { Some(arr) }
}

/// # Safety
/// `dst` is writable for `count` pointers, `src.add(offset)` is readable for `count` pointers,
/// and both allocations are disjoint.
unsafe fn copy_page_ptrs(
    dst: *mut *mut c_void,
    src: *const *mut c_void,
    offset: usize,
    count: usize,
) {
    let bytes = count * mem::size_of::<*mut c_void>();
    // SAFETY: caller guarantees disjoint valid pointer arrays of `count` elements.
    unsafe {
        let dst_bytes = core::slice::from_raw_parts_mut(dst.cast::<u8>(), bytes);
        let src_bytes = core::slice::from_raw_parts(src.add(offset).cast::<u8>(), bytes);
        nv_rs_core::le::idx::copy(dst_bytes, src_bytes);
    }
}

fn free_page_ptr_arrays(ptrs: &[*mut *mut c_void]) {
    for &p in ptrs {
        if !p.is_null() {
            // SAFETY: every non-null entry was allocated via `alloc_page_ptr_array` and is unaliased.
            unsafe { nv_rs_uvm_kvfree(p.cast()) };
        }
    }
}

/// Finds `count` (`<= 2`) distinct inactive `!active && !pending_free` indices in `table`,
/// growing `table` with empty slots only if needed. Never publishes an active slot on failure.
fn reserve_managed_slots(
    table: &mut KernelVec<ManagedRange>,
    count: usize,
) -> Option<[usize; 2]> {
    let mut out = [0usize; 2];
    let mut found = 0usize;
    for (idx, e) in table.iter().enumerate() {
        if !e.active && !e.pending_free {
            out[found] = idx;
            found += 1;
            if found == count {
                return Some(out);
            }
        }
    }
    while found < count {
        let pushed = table.push(ManagedRange::empty())?;
        out[found] = pushed;
        found += 1;
    }
    Some(out)
}

fn find_straddling_eager_slot(
    table: &[ManagedRange],
    owner: usize,
    boundary: u64,
) -> Option<usize> {
    table.iter().position(|slot| {
        slot.active
            && slot.owner == owner
            && !slot.cpu_pages.is_null()
            && slot.base < boundary
            && boundary < slot.end()
    })
}

fn validate_split_pages(
    table: &[ManagedRange],
    idx: usize,
    boundary: u64,
) -> Option<(usize, usize)> {
    if !boundary.is_multiple_of(PAGE_4K) {
        return None;
    }
    let slot = &table[idx];
    let total_pages = slot.pages as usize;
    if !(boundary - slot.base).is_multiple_of(PAGE_4K) {
        return None;
    }
    let left_pages = ((boundary - slot.base) / PAGE_4K) as usize;
    let right_pages = total_pages.checked_sub(left_pages)?;
    if left_pages == 0 || right_pages == 0 {
        return None;
    }
    Some((left_pages, right_pages))
}

/// Commits a pre-validated, pre-allocated 2-way or 3-way split of `table[src_idx]`, copying
/// page pointers into `left_arr` and every piece in `new_pieces`, freeing the old pointer array,
/// shrinking `table[src_idx]`, and publishing each reserved destination slot.
fn commit_managed_split(
    table: &mut KernelVec<ManagedRange>,
    src_idx: usize,
    left_pages: usize,
    left_arr: *mut *mut c_void,
    new_pieces: &[(usize, u64, usize, *mut *mut c_void)],
) {
    let source = table.as_slice()[src_idx];
    let old_pages = source.cpu_pages;
    // SAFETY: Caller verified `left_pages + sum(piece.pages) == old.pages`, and `left_arr` plus
    // every piece array are freshly allocated disjoint buffers sized to match their sub-ranges.
    unsafe {
        copy_page_ptrs(left_arr, old_pages, 0, left_pages);
        let mut page_off = left_pages;
        for &(_, _, pages, arr) in new_pieces {
            copy_page_ptrs(arr, old_pages, page_off, pages);
            page_off += pages;
        }
        nv_rs_uvm_kvfree(old_pages.cast());
    }
    let left_slot = &mut table.as_mut_slice()[src_idx];
    left_slot.pages = left_pages as u32;
    left_slot.cpu_pages = left_arr;
    for &(slot_idx, base, pages, arr) in new_pieces {
        // The rest is as in the source, also which lost trees can still name the pages (`vid_losses`).
        table.as_mut_slice()[slot_idx] = ManagedRange {
            base,
            pages: pages as u32,
            cpu_pages: arr,
            ..source
        };
    }
}

/// A validated two-way split of the backing slot `idx` at `boundary`, with both pointer arrays
/// allocated and nothing published yet.
struct SplitPlan {
    idx: usize,
    boundary: u64,
    left_pages: usize,
    left_arr: *mut *mut c_void,
    right_pages: usize,
    right_arr: *mut *mut c_void,
}

impl SplitPlan {
    fn new(table: &[ManagedRange], idx: usize, boundary: u64) -> Option<Self> {
        let (left_pages, right_pages) = validate_split_pages(table, idx, boundary)?;
        let left_arr = alloc_page_ptr_array(left_pages)?;
        let Some(right_arr) = alloc_page_ptr_array(right_pages) else {
            free_page_ptr_arrays(&[left_arr]);
            return None;
        };
        Some(Self {
            idx,
            boundary,
            left_pages,
            left_arr,
            right_pages,
            right_arr,
        })
    }

    fn discard(self) {
        free_page_ptr_arrays(&[self.left_arr, self.right_arr]);
    }

    /// Publishes the split, the upper half in the reserved slot `right_idx`.
    fn commit(self, table: &mut KernelVec<ManagedRange>, right_idx: usize) {
        commit_managed_split(
            table,
            self.idx,
            self.left_pages,
            self.left_arr,
            &[(right_idx, self.boundary, self.right_pages, self.right_arr)],
        );
    }
}

fn split_eager_managed_range(owner: usize, boundary: u64) -> bool {
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` mutations.
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let Some(idx) = find_straddling_eager_slot(table.as_slice(), owner, boundary) else {
        return true;
    };
    let Some(plan) = SplitPlan::new(table.as_slice(), idx, boundary) else {
        return false;
    };
    let Some([right_idx, _]) = reserve_managed_slots(table, 1) else {
        plan.discard();
        return false;
    };
    plan.commit(table, right_idx);
    true
}

/// Undoes `split_eager_managed_range(owner, boundary)`: the two slots meeting at `boundary`
/// become one again. Without memory for the joined pointer array both slots stay. That is safe:
/// every lookup, remap and close accepts several slots inside one range, a later split at
/// `boundary` finds it already split, and `MANAGED_RANGES` grows on demand.
fn join_eager_managed_ranges(owner: usize, boundary: u64) {
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` mutations.
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice();
    let live = |slot: &ManagedRange| {
        slot.active && slot.owner == owner && !slot.cpu_pages.is_null()
    };
    let Some(left_idx) = table
        .iter()
        .position(|slot| live(slot) && slot.end() == boundary)
    else {
        return;
    };
    let Some(right_idx) = table
        .iter()
        .position(|slot| live(slot) && slot.base == boundary)
    else {
        return;
    };
    let (left, right) = (table[left_idx], table[right_idx]);
    let (left_pages, right_pages) = (left.pages as usize, right.pages as usize);
    let Some(joined) = alloc_page_ptr_array(left_pages + right_pages) else {
        return;
    };
    // SAFETY: `joined` is a fresh array of `left_pages + right_pages` pointers, and each active
    // slot owns an array of its own `pages` pointers disjoint from it.
    unsafe {
        copy_page_ptrs(joined, left.cpu_pages, 0, left_pages);
        copy_page_ptrs(joined.add(left_pages), right.cpu_pages, 0, right_pages);
    }
    free_page_ptr_arrays(&[left.cpu_pages, right.cpu_pages]);
    table[left_idx].pages = left.pages + right.pages;
    table[left_idx].cpu_pages = joined;
    table[right_idx] = ManagedRange::empty();
}

/// Returns the minimal half-open span enclosing `[start, end)` and all active eager
/// `MANAGED_RANGES` entries belonging to `owner` that overlap `[start, end)`.
fn enclosing_eager_span(owner: usize, start: u64, end: u64) -> Option<(u64, u64)> {
    if end <= start {
        return None;
    }
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` access.
    let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.as_slice();
    let mut full_start = start;
    let mut full_end = end;
    let mut found = false;
    for slot in table {
        if slot.active && slot.owner == owner && slot.base < end && slot.end() > start {
            found = true;
            if slot.base < full_start {
                full_start = slot.base;
            }
            if slot.end() > full_end {
                full_end = slot.end();
            }
        }
    }
    if found {
        Some((full_start, full_end))
    } else {
        None
    }
}

/// Atomically closes all eager managed backing within `[start, end)` for `owner`.
///
/// Pre-allocates EVERY required split pointer array and reserves EVERY required `MANAGED_RANGES`
/// slot before mutating any existing slot, so an OOM on either the first or second boundary split
/// leaves `MANAGED_RANGES` completely unmodified and returns `status::NO_MEMORY`. When neither
/// boundary strictly straddles an active slot (e.g. already-split VMAs or whole-span teardown),
/// executes with zero heap allocations and cannot fail.
fn close_eager_range(owner: usize, start: u64, end: u64) -> NvStatus {
    if end <= start {
        return status::OK;
    }
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing all `MANAGED_RANGES` mutations.
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let start_idx = find_straddling_eager_slot(table.as_slice(), owner, start);
    let end_idx = find_straddling_eager_slot(table.as_slice(), owner, end);

    match (start_idx, end_idx) {
        (Some(idx), Some(idx2)) if idx == idx2 => {
            // Single unsplit interior slot `[base, end_all)` split into three pieces:
            // `[base, start)`, `[start, end)`, and `[end, end_all)`. Pre-allocate all three
            // arrays and reserve both extra slots before publishing any mutation.
            let Some((left_pages, tail_pages)) =
                validate_split_pages(table.as_slice(), idx, start)
            else {
                return status::NO_MEMORY;
            };
            let Some((left_plus_mid, right_pages)) =
                validate_split_pages(table.as_slice(), idx, end)
            else {
                return status::NO_MEMORY;
            };
            let Some(mid_pages) = left_plus_mid.checked_sub(left_pages) else {
                return status::NO_MEMORY;
            };
            if mid_pages == 0 || mid_pages + right_pages != tail_pages {
                return status::NO_MEMORY;
            }
            let Some(left_arr) = alloc_page_ptr_array(left_pages) else {
                return status::NO_MEMORY;
            };
            let Some(mid_arr) = alloc_page_ptr_array(mid_pages) else {
                free_page_ptr_arrays(&[left_arr]);
                return status::NO_MEMORY;
            };
            let Some(right_arr) = alloc_page_ptr_array(right_pages) else {
                free_page_ptr_arrays(&[left_arr, mid_arr]);
                return status::NO_MEMORY;
            };
            let Some([mid_idx, right_idx]) = reserve_managed_slots(table, 2) else {
                free_page_ptr_arrays(&[left_arr, mid_arr, right_arr]);
                return status::NO_MEMORY;
            };
            commit_managed_split(
                table,
                idx,
                left_pages,
                left_arr,
                &[
                    (mid_idx, start, mid_pages, mid_arr),
                    (right_idx, end, right_pages, right_arr),
                ],
            );
        }
        (s_opt, e_opt) if s_opt.is_some() || e_opt.is_some() => {
            // Up to two distinct straddling slots: pre-allocate all arrays and reserve all
            // extra slots before mutating either slot.
            let mut plans = [None, None];
            for (slot, (idx_opt, boundary)) in [(s_opt, start), (e_opt, end)].into_iter().enumerate() {
                let Some(idx) = idx_opt else {
                    continue;
                };
                plans[slot] = SplitPlan::new(table.as_slice(), idx, boundary);
                if plans[slot].is_none() {
                    plans.into_iter().flatten().for_each(SplitPlan::discard);
                    return status::NO_MEMORY;
                }
            }
            let need_slots = plans.iter().flatten().count();
            let Some(new_slots) = reserve_managed_slots(table, need_slots) else {
                plans.into_iter().flatten().for_each(SplitPlan::discard);
                return status::NO_MEMORY;
            };
            for (plan, right_idx) in plans.into_iter().flatten().zip(new_slots) {
                plan.commit(table, right_idx);
            }
        }
        _ => {}
    }

    let n = table.len();
    for idx in 0..n {
        let close = {
            let slot = &table.as_slice()[idx];
            slot.active && slot.owner == owner && slot.base >= start && slot.end() <= end
        };
        if close {
            let slot = &mut table.as_mut_slice()[idx];
            free_managed_range_slot(slot, false);
        }
    }
    status::OK
}

fn free_managed_ranges_for_owner(owner: usize, rmapi_lock_held: bool) {
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in table.iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot, rmapi_lock_held);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`.
struct ManagedFaultMapper {
    faulting_gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn set_faulting_gpu(&mut self, gpu_id: u32) {
        self.faulting_gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let va = fault.page_va;
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let trees_ro = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        // The owner of the faulting channel's page tree, from the fault's instance pointer.
        // Two processes may map managed memory at the same VA: the VA alone does not say whose.
        let gpu = self.faulting_gpu_id;
        let faulting_owner = if gpu == 0 {
            None
        } else {
            unsafe { rmapi_node::fault_space(gpu, fault.inst_ptr) }.and_then(|token| {
                trees_ro
                    .iter()
                    .find(|t| t.active && t.token == token && t.gpu_id == gpu)
                    .map(|t| t.owner)
                    .filter(|&owner| owner != 0)
            })
        };
        let candidates = table
            .iter()
            .filter(|r| {
                r.active
                    && va >= r.base
                    && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
                    && trees_ro.iter().any(|t| {
                        t.active
                            && (gpu == 0 || t.gpu_id == gpu)
                            && (r.owner == 0 || t.owner == 0 || t.owner == r.owner)
                    })
            })
            .map(|r| (r, r.owner));
        let Some(range) =
            nv_rs_core::uvm::replayable_faults::pick_fault_range(candidates, faulting_owner)
        else {
            return FaultMapResult::Cancel;
        };
        // Map only into the page trees of that owner.
        let tree_owner = faulting_owner.unwrap_or(range.owner);
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let aligned_va_opt =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages);

        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut mapped_any = false;
        let mut mapped_faulting = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if !tree.active || tree.is_quarantined() {
                continue;
            }
            if self.faulting_gpu_id != 0 && tree.gpu_id != self.faulting_gpu_id {
                continue;
            }
            if tree_owner != 0 && tree.owner != 0 && tree.owner != tree_owner {
                continue;
            }
            {
                active_trees += 1;
                let is_faulting = self.faulting_gpu_id != 0 && tree.gpu_id == self.faulting_gpu_id;
                // Finding A (integrated / unified-memory THP preservation): if the
                // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
                // pages are DMA-contiguous and 2 MiB-aligned on this GPU, install a single
                // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
                if let Some(aligned_va) = aligned_va_opt {
                    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
                    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
                    if !base_cpu.is_null() {
                        let base_dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, base_cpu) };
                        if base_dma != 0 && (base_dma & (PAGE_2M - 1)) == 0 {
                            // Restrict cached batches to the active faulting engine;
                            // no mapping is created by a probe, and a cache miss
                            // resumes the original ordered translation path.
                            let contiguous =
                                nv_rs_core::rmapi::alloc_registry::check_cached_dma_contiguity(
                                    base_dma,
                                    512,
                                    cfg!(not(nv_rs_edu_guest)) && is_faulting,
                                    |start, expected, count| {
                                        #[cfg(not(nv_rs_edu_guest))]
                                        {
                                            let matched = unsafe {
                                                nv_rs_uvm_cached_dma_prefix(
                                                    tree.gpu_id,
                                                    range.cpu_pages.add(base_idx + start),
                                                    expected,
                                                    count as u32,
                                                )
                                            };
                                            (matched >= 0).then_some(matched as usize)
                                        }
                                        #[cfg(nv_rs_edu_guest)]
                                        {
                                            let _ = (start, expected, count);
                                            Some(0)
                                        }
                                    },
                                    |i| {
                                        let c =
                                            unsafe { ptr::read(range.cpu_pages.add(base_idx + i)) };
                                        if c.is_null() {
                                            None
                                        } else {
                                            Some(unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, c) })
                                        }
                                    },
                                );
                            if contiguous {
                                let pte = mmu_v2::make_pte_4k_kind(
                                    base_dma,
                                    false,
                                    Protection::ReadWriteAtomic,
                                    false,
                                    mmu_v2::PTE_KIND_PITCH,
                                );
                                if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                                    mapped_any = true;
                                    if is_faulting {
                                        mapped_faulting = true;
                                    }
                                    target_pdb = tree.root_phys;
                                    continue;
                                }
                            }
                        }
                    }
                }
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                if dma != 0
                    && tree.map_page_4k_in(
                        va,
                        dma,
                        Protection::ReadWriteAtomic,
                        false,
                        SplitTlb::Unavailable,
                    )
                {
                    mapped_any = true;
                    if is_faulting {
                        mapped_faulting = true;
                    }
                    target_pdb = tree.root_phys;
                }
            }
        }
        let ok = if self.faulting_gpu_id != 0 {
            mapped_faulting
        } else {
            mapped_any
        };
        if !ok {
            return FaultMapResult::Cancel;
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// One R620 replayable buffer registered with GSP-RM (`on`) or unregistered (`uvm_r620`): the fault poll worker
/// (`uvm_node.c`) keeps running while any is, whatever the legacy fault rings ask of it.
pub(crate) fn fault_poll_r620(on: bool) {
    // SAFETY: a plain `bool`; the C side counts registrations under `nv_rs_uvm_fault_poll_mutex` and only (re)arms or
    // stops the poll worker. It sleeps on that mutex, so callers are in process context (link and teardown are).
    unsafe { nv_rs_uvm_fault_poll_r620(on) };
}

/// Drop an R620 poll reference without `cancel_delayed_work_sync` (a DMA-leaked GPU whose callback cannot finish).
pub(crate) fn fault_poll_r620_abandon() {
    unsafe { nv_rs_uvm_fault_poll_r620_abandon() };
}

/// Services pending GV100 replayable MMU faults under `nv_rs_uvm_lock`, the legacy fault rings only while they want
/// the worker (`legacy`), then the R620 buffers.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`; `pages_mapped_out` and `replays_out` are optional writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    legacy: bool,
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    unsafe {
        if !cancelled_gpu_id_out.is_null() {
            ptr::write(cancelled_gpu_id_out, 0);
        }
        if !cancelled_inst_ptr_out.is_null() {
            ptr::write(cancelled_inst_ptr_out, 0);
        }
        if !cancelled_va_out.is_null() {
            ptr::write(cancelled_va_out, 0);
        }
        let mut mapper = ManagedFaultMapper { faulting_gpu_id: 0 };
        // the legacy rings are skipped once they gave the worker up (a ring disabled, stock nvidia-uvm.ko taking the
        // interrupt) while an R620 buffer keeps it running
        let serviced = if legacy {
            with_rmapi_lock(|| rmapi_node::service_replayable_faults(&mut mapper))
        } else {
            None
        };
        // GA10x/AD10x under GSP-RM: the replayable buffers `uvm_r620` registered (none unless uvm_r620_faults=2)
        let r620 = with_rmapi_lock(r620_poll);
        if let Some((summary, cancelled_gpu_id)) = serviced {
            if !pages_mapped_out.is_null() {
                ptr::write(pages_mapped_out, summary.pages_mapped);
            }
            if !replays_out.is_null() {
                ptr::write(
                    replays_out,
                    u32::from(
                        summary.replay_issued
                            != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                    ),
                );
            }
            if let Some(fatal) = summary.first_cancelled {
                if !cancelled_gpu_id_out.is_null() {
                    ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
                }
                if !cancelled_inst_ptr_out.is_null() {
                    ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
                }
                if !cancelled_va_out.is_null() {
                    ptr::write(cancelled_va_out, fatal.page_va);
                }
            }
            summary.raw_fetched.saturating_add(r620)
        } else {
            r620
        }
    }
}

/// HMM H3b: the pageable pages the R620 fault servicer deferred ([`r620_hmm_fault`]), for all GPUs. Changed only under
/// `nv_rs_uvm_lock`.
static mut HMM_DEFERRED: nv_rs_core::uvm::hmm_faults::DeferredPages =
    nv_rs_core::uvm::hmm_faults::DeferredPages::EMPTY;

/// `ServiceIo::service_fault` of the R620 replayable servicer in mode 3 (`uvm_r620`, HMM H3b): stock's
/// `service_fault_batch_dispatch` choice for the fault at `address` in the GPU VA space `va_space` (the instance table's
/// name of its tree) on `gpu_id`. A fault outside every VA range of a VA space with its mm and pageable access goes to
/// HMM: answered from [`HMM_DEFERRED`] (deferred, or the outcome of an earlier deferral). Any other fault is not
/// serviced here ([`Serviced::NotManaged`]: managed ranges are mapped eagerly), and one of a VA space whose tree is not
/// active, or whose owner is gone, is [`Serviced::Gone`]. A prefetch fault is never deferred: it is not replayed.
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock` (the fault poll worker's pass, [`nv_rs_uvm_service_replayable_faults`]): the page
/// trees, their owners' files and [`HMM_DEFERRED`] change only under it.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) unsafe fn r620_hmm_fault(
    gpu_id: u32,
    va_space: u64,
    address: u64,
    access: nv_rs_core::uvm::r620_faults::Access,
) -> nv_rs_core::uvm::r620_service::Serviced {
    use nv_rs_core::uvm::r620_faults::Access;
    use nv_rs_core::uvm::r620_service::Serviced;
    // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone the trees and the deferred pages change.
    let Some((tree, file)) = (unsafe { hmm_tree(gpu_id, va_space) }) else {
        return Serviced::Gone;
    };
    // SAFETY: an active tree's owner other than `KEPT_OWNER` is a live file: `nv_rs_uvm_file_release` destroys or
    // keeps (`KEPT_OWNER`) every tree of a file under `nv_rs_uvm_lock` before the file's memory goes.
    // SAFETY: as above, a live file.
    let file = unsafe { &*file };
    if access == Access::Prefetch || !file.pageable_fault(&environment(file), address) {
        return Serviced::NotManaged;
    }
    let key = nv_rs_core::uvm::hmm_faults::PageKey {
        gpu: gpu_id,
        va_space,
        page: address & !0xfff,
    };
    let write = matches!(access, Access::Write | Access::AtomicWeak | Access::AtomicStrong);
    // SAFETY: as above, under `nv_rs_uvm_lock`.
    let deferred = unsafe { &mut *ptr::addr_of_mut!(HMM_DEFERRED) };
    // A CPU invalidation clears the PTE under `nv_rs_hmm_lock` without `nv_rs_uvm_lock`, so
    // an entry recorded `Mapped` may be stale: revalidate the PTE under that lock before
    // answering `Mapped`; a page whose PTE is gone is queued for resolution again.
    if deferred.state(&key) == Some(nv_rs_core::uvm::hmm_faults::State::Mapped) {
        // SAFETY: `nv_rs_uvm_lock` ranks above `nv_rs_hmm_lock` (the HMM invalidation callback
        // takes only the latter), and the worker runs in process context.
        unsafe { nv_rs_hmm_lock() };
        let present = tree.hmm_pte_present(key.page) == Some(true);
        unsafe { nv_rs_hmm_unlock() };
        if !present {
            deferred.invalidated(key);
        }
    }
    deferred.on_fault(key, write)
}

/// Where the 4 KiB PTE of one HMM page is (HMM H3c): the HMM invalidation callback clears it without
/// `nv_rs_uvm_lock` or the RM API lock ([`nv_rs_uvm_hmm_clear_pte`]). A tree keeps every table until
/// [`SysmemPageTree::destroy`], so the slot stays valid until `nv_rs_uvm_hmm_tree_gone` reports the tree, or its video
/// memory, gone. The C side keeps it as opaque bytes (`struct nv_rs_hmm_pte_slot`, 64 bytes).
#[derive(Clone, Copy)]
pub struct HmmPteSlot {
    table: HmmPteTable,
}

#[derive(Clone, Copy)]
enum HmmPteTable {
    /// A table in system memory: `nv_rs_uvm_write64_for_dev`'s arguments.
    Sys {
        dev: *mut c_void,
        cpu: *mut c_void,
        dma: u64,
        coherent: bool,
        offset: u32,
    },
    /// A table in the GPU's video memory, written through the tree's BAR1 window at `pa`.
    #[cfg(not(nv_rs_edu_guest))]
    Vid { window: PtWindow, pa: u64 },
}

const _: () = assert!(mem::size_of::<HmmPteSlot>() <= 64 && mem::align_of::<HmmPteSlot>() <= 8);

impl SysmemPageTree {
    /// The slot of the 4 KiB PTE of `va`, if a 4 KiB table covers it.
    fn hmm_pte_slot(&self, va: u64) -> Option<HmmPteSlot> {
        let (p0, i0) = self.pde0_of(va)?;
        let pt = self.find_child(p0, i0)?;
        let page = self.pages.as_slice().get(pt)?;
        let offset = u32::from(self.indices(va).4) * 8;
        let table = if page.vid() {
            self.hmm_vid_table(page, offset)?
        } else {
            HmmPteTable::Sys {
                dev: self.dev,
                cpu: page.cpu,
                dma: page.phys,
                coherent: page.coherent,
                offset,
            }
        };
        Some(HmmPteSlot { table })
    }

    /// Whether the 4 KiB PTE of `va` is present (nonzero), if a 4 KiB table covers it; `None`
    /// when the table cannot be read (as [`Self::read64`]).
    fn hmm_pte_present(&self, va: u64) -> Option<bool> {
        let (p0, i0) = self.pde0_of(va)?;
        let pt = self.find_child(p0, i0)?;
        let offset = u32::from(self.indices(va).4) * 8;
        self.read64(pt, offset).map(|v| v != 0)
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn hmm_vid_table(&self, page: &PtPage, offset: u32) -> Option<HmmPteTable> {
        let area = self.vid_write_area(page, offset, 1)?;
        Some(HmmPteTable::Vid {
            window: area.window,
            pa: page.phys + u64::from(offset),
        })
    }

    #[cfg(nv_rs_edu_guest)]
    fn hmm_vid_table(&self, _page: &PtPage, _offset: u32) -> Option<HmmPteTable> {
        None
    }
}

/// Counts the PTEs in video memory that [`nv_rs_uvm_hmm_clear_pte`] clears. When it changes between the save and the
/// restore of a sleep, the saved tables may still map a page that the kernel has taken back.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) static VID_PTE_CLEARS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// HMM H3c: the HMM invalidation callback clears one PTE it recorded. True when written.
///
/// # Safety
/// `slot` holds a slot [`nv_rs_uvm_hmm_resolved`] filled, of a tree `nv_rs_uvm_hmm_tree_gone` has not reported; the
/// caller holds `nv_rs_hmm_lock` (which that report takes too).
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_clear_pte(slot: *const HmmPteSlot) -> bool {
    // SAFETY: `slot` is a filled slot (see above).
    match unsafe { ptr::read(slot) }.table {
        HmmPteTable::Sys {
            dev,
            cpu,
            dma,
            coherent,
            offset,
        } => {
            // SAFETY: the table is a live sysmem page-table page of the tree, kept until the tree is destroyed.
            unsafe { nv_rs_uvm_write64_for_dev(dev, cpu, dma, coherent, offset, 0) };
            true
        }
        HmmPteTable::Vid { window, pa } => {
            // before and after the write, so that a copy of the table that misses it always sees a change
            VID_PTE_CLEARS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
            let written = vid_pt_wr64(&window, pa, 0);
            VID_PTE_CLEARS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
            written
        }
    }
}

/// HMM H3c: the TLB invalidate of every PDB of `gpu_id` after the HMM invalidation callback cleared PTEs, without the
/// RM API lock: the FB flush and the VF invalidate registers (`ga10x_mem`, under its host invalidate lock), as
/// `kgmmuCommitTlbInvalidate` writes them from CPU-RM. False when it did not complete, or the GPU flushes only through
/// GSP-RM (GH100/GB100/GB102, an RPC that needs the RM API lock): HMM stays off on such a GPU (H3d).
///
/// # Safety
/// The caller holds `nv_rs_hmm_lock`, and the GPU has a tree with an HMM mapping: a GPU's trees go before its
/// `Ga10xGpu` does.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_tlb_invalidate(gpu_id: u32) -> bool {
    crate::ga10x::get_hmm(gpu_id).is_some_and(|g| g.mem.fb_flush().is_ok() & g.mem.tlb_invalidate(0).is_ok())
}

/// A 2 MiB root of video memory for HMM device pages on `gpu_id` out of the RM video allocator (stock UVM's PMM
/// takes its root chunks from the PMA): 0 with its offset and handle, or a negative errno (`-ENODEV` without an
/// RM API node or GPU, `-ENOMEM` when the heap has no room).
///
/// # Safety
/// Caller holds the RM API node lock; `offset` and `handle` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_vram_root_alloc(
    gpu_id: u32,
    offset: *mut u64,
    handle: *mut u32,
) -> i32 {
    if offset.is_null() || handle.is_null() {
        return -22; // -EINVAL
    }
    #[cfg(not(nv_rs_edu_guest))]
    // SAFETY: the caller holds the RM API node lock, as hmm_vram_root_alloc requires.
    let root = unsafe { crate::rmapi_node::hmm_vram_root_alloc(gpu_id) };
    #[cfg(nv_rs_edu_guest)]
    let root: Result<(u64, u32), i32> = {
        let _ = gpu_id;
        Err(-19) // -ENODEV
    };
    match root {
        Ok((at, h)) => {
            // SAFETY: both pointers were checked non-null and the caller made them writable.
            unsafe {
                *offset = at;
                *handle = h;
            }
            0
        }
        Err(e) => e,
    }
}

/// The bytes of video memory HMM may place pages in on `gpu_id` (the client heap ends there): the size of its
/// device-private range (H4a). 0 without an RM API node or GPU.
///
/// # Safety
/// Caller holds the RM API node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_vram_bytes(gpu_id: u32) -> u64 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        // SAFETY: the caller holds the RM API node lock, as hmm_vram_bytes requires.
        unsafe { crate::rmapi_node::hmm_vram_bytes(gpu_id) }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gpu_id;
        0
    }
}

/// One push on `gpu_id`'s UVM kernel channel for HMM migration (`uvm_kchan`, the channel the replayable fault
/// servicer already pushes on): `f` writes the copy or the fill, and the call waits for it. 0 or a negative errno
/// (`-ENODEV` without the GPU, else [`crate::uvm_kchan::push_wait`]'s). Only `-ETIMEDOUT` comes after the push was
/// submitted: the GPU may then still access the copy's pages, so the caller keeps them until its DMA is confirmed
/// stopped (`nv_rs_hmm_kept_release`); every other error comes before anything reached the GPU.
///
/// # Safety
/// Caller holds the RM API node lock, as every `uvm_kchan` push does.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn hmm_push(
    gpu_id: u32,
    f: impl FnOnce(&mut nv_rs_core::gpu::uvm_push::Push<crate::uvm_kchan::Slot<'_>>) -> nv_rs_core::gpu::uvm_push::Result<()>,
) -> i32 {
    let Some(g) = crate::ga10x::get_hmm(gpu_id) else {
        return -19; // -ENODEV
    };
    // `Push::new` takes the channel's CE class: `ce::plc_mode` is 0 up to AMPERE_DMA_COPY_A
    // (TURING_DMA_COPY_A on TU10x; `uvm_maxwell_ce_plc_mode`, uvm_maxwell_ce.c:207-211 in 580.178.04) and
    // DISABLE_PLC from AMPERE_DMA_COPY_B on, so `memcopy` and `memset_*` encode Turing's methods too
    // (#2430, `uvm_push_tests::memcopy_matches_stock` / `memset_matches_stock` against the Turing vectors).
    match crate::uvm_kchan::push_wait(g, f) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// `size` bytes (a page) copied for HMM migration on `gpu_id` and waited for: from `src` to `dst`, each video memory
/// by offset when its `_video` flag is set, else system memory by DMA address (`uvm_hal_*_ce_memcopy` with physical
/// addresses, as stock's `uvm_va_block_service_copy` for an HMM page). 0 or a negative errno.
///
/// # Safety
/// Caller holds the RM API node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_copy(
    gpu_id: u32,
    dst: u64,
    dst_video: bool,
    src: u64,
    src_video: bool,
    size: u64,
) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        use nv_rs_core::gpu::uvm_push::{Address, Aperture};
        let at = |address, video: bool| {
            Address::Physical(if video { Aperture::Vid } else { Aperture::Sys }, address)
        };
        // SAFETY: the caller holds the RM API node lock.
        unsafe { hmm_push(gpu_id, |p| p.memcopy(at(dst, dst_video), at(src, src_video), size)) }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, dst, dst_video, src, src_video, size);
        -19 // -ENODEV
    }
}

/// `size` bytes (a page, a multiple of 8) of video memory at `offset` on `gpu_id` zeroed and waited for: the device
/// page of an HMM page that had no source (an untouched anonymous page, which stock also starts zeroed). 0 or a
/// negative errno.
///
/// # Safety
/// Caller holds the RM API node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_zero(gpu_id: u32, offset: u64, size: u64) -> i32 {
    #[cfg(not(nv_rs_edu_guest))]
    {
        use nv_rs_core::gpu::uvm_push::{Address, Aperture};
        // SAFETY: the caller holds the RM API node lock.
        unsafe { hmm_push(gpu_id, |p| p.memset_8(Address::Physical(Aperture::Vid, offset), 0, size)) }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = (gpu_id, offset, size);
        -19 // -ENODEV
    }
}

/// Whether the HMM roots of `gpu_id` stay reserved: its DMA is quarantined (`ga10x::end` or a suspend did not confirm
/// its stop), so the GPU may still reach a page of them, and GPU removal kept their RM objects
/// (`nv_rs_rmapi_gpu_remove`). Their records stay until it is confirmed.
///
/// # Safety
/// Caller holds the RM API node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_vram_roots_held(gpu_id: u32) -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::ga10x::dma_quarantined(gpu_id)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gpu_id;
        false
    }
}

/// Gives a root of [`nv_rs_uvm_hmm_vram_root_alloc`] back.
///
/// # Safety
/// Caller holds the RM API node lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_vram_root_free(gpu_id: u32, handle: u32) {
    #[cfg(not(nv_rs_edu_guest))]
    // SAFETY: the caller holds the RM API node lock, as hmm_vram_root_free requires.
    unsafe {
        crate::rmapi_node::hmm_vram_root_free(gpu_id, handle)
    };
    #[cfg(nv_rs_edu_guest)]
    let _ = (gpu_id, handle);
}

/// HMM: the end of `gpu_id` has begun (or it is gone), so no later [`nv_rs_uvm_hmm_tlb_invalidate`] of it can be
/// confirmed: the CPU invalidation callback stops waiting and leaves the pages held (`nv_rs_uvm_hmm_invalidate`).
/// Takes no lock.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_hmm_gpu_ending(gpu_id: u32) -> bool {
    !crate::ga10x::published(gpu_id)
}

/// HMM H3c: before the fault worker takes `nv_rs_hmm_lock`, the 4 KiB table that will hold the PTE of `address`
/// exists (an invalid PTE written there), so mapping the page under that lock allocates nothing: an allocation could
/// reclaim into the HMM invalidation callback, which takes the lock.
///
/// # Safety
/// The caller holds the RM API node lock and `nv_rs_uvm_lock`, not `nv_rs_hmm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_prepare(gpu_id: u32, va_space: u64, address: u64) {
    unsafe {
        let page = address & !0xfff;
        // only a page that still is pageable: a range created meanwhile (an external 2 MiB mapping, say) is left as
        // it is, rather than split to make room for a PTE that will not be written
        if let Some(tree) = hmm_page_tree(gpu_id, va_space, page)
            && tree.hmm_pte_slot(page).is_none()
        {
            with_rmapi_lock(|| tree.write_pte_4k_in(page, 0, SplitTlb::Locked));
        }
    }
}

/// The tree of the GPU VA space `va_space` on `gpu_id`, if it is live, the worker's deferred page there is still the
/// one it took (`Resolving`), and `page` still is a pageable address of its owner's VA space. The worker dropped the
/// UVM lock while it resolved the page: the tree may have gone meanwhile (its entries go with it,
/// `DeferredPages::forget_va_space`) and a new tree of another process got the same root address, or a range (an
/// external mapping, say) may own the address now, whose PTEs are not this page's to change.
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn hmm_page_tree(gpu_id: u32, va_space: u64, page: u64) -> Option<&'static mut SysmemPageTree> {
    let key = nv_rs_core::uvm::hmm_faults::PageKey {
        gpu: gpu_id,
        va_space,
        page,
    };
    // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone the deferred pages change.
    if unsafe { (*ptr::addr_of!(HMM_DEFERRED)).state(&key) } != Some(nv_rs_core::uvm::hmm_faults::State::Resolving) {
        return None;
    }
    // SAFETY: the caller holds `nv_rs_uvm_lock`; an active tree's owner other than `KEPT_OWNER` is a live file (as in
    // `r620_hmm_fault`).
    let (tree, file) = unsafe { hmm_tree(gpu_id, va_space) }?;
    let file = unsafe { &*file };
    file.pageable_fault(&environment(file), page).then_some(tree)
}

/// The tree of the GPU VA space `va_space` on `gpu_id` and its owner's file, if both are live (see [`r620_hmm_fault`]).
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
unsafe fn hmm_tree(gpu_id: u32, va_space: u64) -> Option<(&'static mut SysmemPageTree, *mut UvmFile)> {
    // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone the trees change.
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let tree = trees
        .iter_mut()
        // a tree that lost its video memory keeps its root address until its file goes, and a new tree may get the same
        // address: only a tree that still has its tables answers for it
        .find(|t| t.active && !t.vid_lost && t.gpu_id == gpu_id && t.va_space_key() == va_space)?;
    let file = tree.owner as *mut UvmFile;
    (tree.owner != KEPT_OWNER && valid(file)).then_some((tree, file))
}

/// HMM H3b-3: the next deferred page for the fault worker's pass (now being resolved), with the file of its VA
/// space (`state`, the C handle's `state`), the GPU, the VA space's key, its address and whether a write faulted.
/// A page whose tree or owner went meanwhile fails at once and is skipped. False when none is queued.
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock`; the out pointers are writable.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_next(
    state: *mut *mut UvmFile,
    gpu_id: *mut u32,
    va_space: *mut u64,
    address: *mut u64,
    write: *mut bool,
) -> bool {
    unsafe {
        // SAFETY: the caller holds `nv_rs_uvm_lock`.
        let deferred = &mut *ptr::addr_of_mut!(HMM_DEFERRED);
        while let Some((key, w)) = deferred.next_queued() {
            // a GPU whose pageable-fault service was revoked (broken UVM kernel channel) does not map a page that
            // was already deferred for it; resolve it as not mapped before publishing state
            if !crate::uvm_r620::gpu_hmm(key.gpu) {
                deferred.resolved(key, w, false);
                continue;
            }
            let Some((_, file)) = hmm_tree(key.gpu, key.va_space) else {
                deferred.resolved(key, w, false);
                continue;
            };
            ptr::write(state, file);
            ptr::write(gpu_id, key.gpu);
            ptr::write(va_space, key.va_space);
            ptr::write(address, key.page);
            ptr::write(write, w);
            return true;
        }
        false
    }
}

/// HMM H3b-3: the fault worker's outcome for a page [`nv_rs_uvm_hmm_next`] gave it. `dma` 0: the page could not be
/// made resident (no valid VMA, `hmm_range_fault` failed, no DMA mapping), and the GPU's next fault there is
/// cancelled. With `video` (HMM H4c) `dma` is instead the video memory offset of the device page the page migrated to
/// (0 is a valid offset there), mapped cached as every video memory page. Otherwise the page is mapped in the VA space's tree at `address` (read-only unless `writable`), the
/// tree's TLB invalidated, and the GPU's next fault there replayed. A write fault on a page that is not writable
/// fails, as stock's write `hmm_range_fault` would. `requeue`: the worker could not finish the page now (the
/// notifier's sequence moved): queued again. Returns whether the page is mapped; then `slot` (if not null) holds
/// where its PTE is, for the invalidation callback (HMM H3c).
///
/// Returns [`HMM_MAPPED`], [`HMM_NOT_MAPPED`], or [`HMM_WRITTEN`] when the PTE is in the table but its TLB
/// invalidate was not confirmed: the slot is returned all the same (the invalidation clears it), and the caller keeps
/// the page the PTE replaced (the GPU may still translate to it). The address is checked again first: a range
/// created while the worker resolved the page keeps its PTE.
///
/// # Safety
/// The caller holds the RM API node lock, `nv_rs_uvm_lock` and `nv_rs_hmm_lock`, after [`nv_rs_uvm_hmm_prepare`] for
/// the page; `slot` is null or writable.
/// [`nv_rs_uvm_hmm_resolved`]: not mapped (the page fails or is queued again).
pub const HMM_NOT_MAPPED: u32 = 0;
/// [`nv_rs_uvm_hmm_resolved`]: mapped and its TLB invalidate confirmed.
pub const HMM_MAPPED: u32 = 1;
/// [`nv_rs_uvm_hmm_resolved`]: the PTE is written but its TLB invalidate was not confirmed.
pub const HMM_WRITTEN: u32 = 2;

#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_resolved(
    gpu_id: u32,
    va_space: u64,
    address: u64,
    write: bool,
    dma: u64,
    video: bool,
    writable: bool,
    requeue: bool,
    slot: *mut HmmPteSlot,
) -> u32 {
    unsafe {
        let key = nv_rs_core::uvm::hmm_faults::PageKey {
            gpu: gpu_id,
            va_space,
            page: address & !0xfff,
        };
        // SAFETY: the caller holds `nv_rs_uvm_lock`.
        let deferred = &mut *ptr::addr_of_mut!(HMM_DEFERRED);
        if requeue {
            deferred.requeue(key);
            return HMM_NOT_MAPPED;
        }
        let mut written = false;
        let mapped = (dma != 0 || video)
            && (writable || !write)
            && crate::uvm_r620::gpu_hmm(gpu_id)
            && hmm_page_tree(gpu_id, va_space, key.page).is_some_and(|tree| {
                let prot = if writable {
                    Protection::ReadWriteAtomic
                } else {
                    Protection::ReadOnly
                };
                // the table exists ([`nv_rs_uvm_hmm_prepare`]), so nothing is allocated under `nv_rs_hmm_lock`; a page
                // without a 4 KiB PTE slot could not be unmapped by the invalidation callback, so it is not mapped
                let Some(pte) = tree.hmm_pte_slot(key.page) else {
                    return false;
                };
                with_rmapi_lock(|| {
                    if !tree.map_page_4k_at(key.page, dma, video, prot, video, SplitTlb::Unavailable) {
                        return false;
                    }
                    // the PTE is in the table from here on: its slot goes back even if the flush fails, so the
                    // invalidation callback still clears it
                    written = true;
                    if !slot.is_null() {
                        ptr::write(slot, pte);
                    }
                    tree.flush_tlb_checked().is_ok()
                })
            });
        if written && !mapped {
            // the PTE is there but its invalidate unconfirmed: resolved again by the next pass until it is, so the
            // GPU's next fault there is not answered Mapped before the GPU is known to see the PTE
            deferred.requeue(key);
        } else {
            deferred.resolved(key, write, mapped);
        }
        if mapped {
            HMM_MAPPED
        } else if written {
            HMM_WRITTEN
        } else {
            HMM_NOT_MAPPED
        }
    }
}

/// Every deferred page an earlier pass of the fault worker took without answering goes back to the queue
/// ([`nv_rs_core::uvm::hmm_faults::DeferredPages::requeue_resolving`]); the pass calls it before it takes pages.
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_requeue_resolving() {
    // SAFETY: the caller holds `nv_rs_uvm_lock`.
    unsafe { (*ptr::addr_of_mut!(HMM_DEFERRED)).requeue_resolving() }
}

/// Whether a deferred page waits for the fault worker's pass.
///
/// # Safety
/// The caller holds `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_hmm_pending() -> bool {
    // SAFETY: the caller holds `nv_rs_uvm_lock`.
    unsafe { (*ptr::addr_of!(HMM_DEFERRED)).has_queued() }
}

#[cfg(not(nv_rs_edu_guest))]
fn r620_poll() -> u32 {
    crate::uvm_r620::poll_all()
}

#[cfg(nv_rs_edu_guest)]
fn r620_poll() -> u32 {
    0
}

/// `uvm_r620`'s instance table: a channel UVM retained (in the GPU VA space named `va_space`), released, and a GPU VA
/// space's page tree gone. None in the EDU guest.
#[cfg(not(nv_rs_edu_guest))]
mod r620_table {
    pub(super) fn retained(client: u32, object: u32, gpu_id: u32, va_space: u64) -> bool {
        crate::ga10x::get(gpu_id)
            .is_none_or(|g| crate::uvm_r620::channel_retained(g, client, object, va_space))
    }
    pub(super) fn released(gpu_id: u32, va_space: u64, token: u64) {
        crate::uvm_r620::channel_released(gpu_id, va_space, token);
    }
    pub(super) fn va_space_gone(gpu_id: u32, va_space: u64) {
        crate::uvm_r620::va_space_gone(gpu_id, va_space);
    }
}

#[cfg(nv_rs_edu_guest)]
mod r620_table {
    pub(super) fn retained(_: u32, _: u32, _: u32, _: u64) -> bool {
        true
    }
    pub(super) fn released(_: u32, _: u64, _: u64) {}
    pub(super) fn va_space_gone(_: u32, _: u64) {}
}

/// The kernel configuration and stock module parameters `uvm_node.c` reported at load
/// ([`ModuleConfig::from_bits`]); 0 until then.
static MODULE_CONFIG: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// The HMM steps of `reports/hmm-rea/README.md` §6 and §12 this kernel side implements:
/// - H2 always: a VA space of a 6xx profile on a kernel with MMU notifiers takes a reference on its mm at
///   `UVM_INITIALIZE`, `UVM_MM_INITIALIZE` binds it (`NV_OK` as stock), and closing that file shuts the VA space
///   down ([`nv_rs_uvm_file_mm_shutdown`], `uvm_node.c`);
/// - H3 (GPU faults on pageable addresses, H3d) while a GPU services its replayable faults in mode 3
///   (`uvm_r620_faults=3`, [`crate::uvm_r620::hmm_ready`]): without a service no GPU fault reaches nvidia_rs, and
///   `UVM_PAGEABLE_MEM_ACCESS` stays 0 as on the 580 path. The pages are mapped where the CPU has them; migration to
///   video memory is H4.
fn hmm_support() -> HmmSupport {
    HmmSupport {
        va_space_mm: true,
        pageable_faults: r620_hmm_ready(),
    }
}

/// Whether the GPU of `uuid` services faults on pageable addresses itself (HMM H3: mode 3 and a flush the
/// invalidation callback can issue, [`crate::uvm_r620::gpu_hmm`]).
#[cfg(not(nv_rs_edu_guest))]
fn gpu_services_pageable_faults(uuid: &[u8; 16]) -> bool {
    // SAFETY: the RM API node lock is held by both UVM ioctls that ask: the one that registers the GPU and
    // `UVM_PAGEABLE_MEM_ACCESS_ON_GPU` (`nv_rs_uvm_cmd_needs_rm_lock`).
    unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }.is_some_and(|(_, gpu_id)| crate::uvm_r620::gpu_hmm(gpu_id))
}

#[cfg(nv_rs_edu_guest)]
fn gpu_services_pageable_faults(_uuid: &[u8; 16]) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn r620_hmm_ready() -> bool {
    crate::uvm_r620::hmm_ready()
}

#[cfg(nv_rs_edu_guest)]
fn r620_hmm_ready() -> bool {
    false
}

/// Called once by `nv_rs_uvm_node_init` before the device node exists: the `ModuleConfig` bits.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_set_module_config(bits: u32) {
    MODULE_CONFIG.store(bits, core::sync::atomic::Ordering::Release);
}

/// The environment of a UVM request on `file`: what the stock module of the release this file's
/// process expects has on this kernel with these parameters ([`Environment::stock`]). The release
/// is open-module when a 6xx driver profile is active, or when the process negotiated RM major
/// >= 610 ([`KernelFile::open_module`]; stock 610+ ships the open nvidia-uvm with HMM) - the
/// latter covers Turing's 580 GSP-RM path with 610 userspace. No major negotiated yet: 580.178.04
/// (proprietary) behaviour. Limited to [`hmm_support`].
fn environment(file: &UvmFile) -> Environment {
    let open = nv_rs_core::profile::active().is_some() || file.open_module();
    let config = ModuleConfig::from_bits(
        MODULE_CONFIG.load(core::sync::atomic::Ordering::Acquire),
        open,
    );
    Environment::stock(config).limited_to(hmm_support())
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// The initial contents of a `UvmFile`, `nv_rs_uvm_file_size()` bytes. Its tables are allocated on first use.
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_template() -> *const UvmFile {
    ptr::addr_of!(EMPTY)
}

/// # Safety
/// `file` is an exclusive copy of `nv_rs_uvm_file_template()`; caller holds
/// `nv_rs_rmapi_node_lock()` so the process's negotiated RM version can be latched once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let pid = 0u32;
        let negotiated_major = crate::rmapi_node::negotiated_major_for_pid(pid);
        // R595+ (595.112.07) and R615+ both use the shortened UVM_FREE (16 B)
        // and UVM_UNREGISTER_CHANNEL (12 B) layouts.
        if negotiated_major.is_some_and(|m| m >= 590) {
            (*file).set_r615_uvm_free(true);
        }
        // UVM_INIT_FLAGS_MASK has a later cutover: 0x3 through 595.112.13, 0x7 from
        // 610.43.02 (uvm_types.h); see ioctl::init_flags_mask_for_rm_major.
        (*file).latch_init_flags_mask(negotiated_major);
        0
    }
}

/// Per-file [`nv_rs_uvm_route_size`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_size(
    file: *const UvmFile,
    command: u32,
    size: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Per-file [`nv_rs_uvm_route_status_offset`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_status_offset(
    file: *const UvmFile,
    command: u32,
    offset: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command.
///
/// # Safety
/// `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    unsafe {
        if size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// What a command of a file gets while [`owner_has_pending_deferred_flush`] holds (stock divergence SD-92): the status
/// an invalidate that timed out has everywhere else. Not `BUSY_RETRY`: libcuda (580.178.04 and 620.85.02) repeats
/// `UVM_REGISTER_GPU_VASPACE` and `UVM_MM_INITIALIZE` at once and without a limit as long as it gets that.
const OWED_FLUSH_REFUSAL: NvStatus = nv_rs_core::rmapi::status::TIMEOUT;

/// Returns `true` when `owner` (or `other_owner`, if non-zero) still has an unconfirmed
/// deferred TLB flush on one of its active page trees, or a `pending_free` managed range still mapped in one.
/// A held or lost tree does not count: the RM lock cannot end that wait. Neither does the tree of a GPU VA space that
/// the program has unregistered and whose removal is retried: its channels have stopped, so nothing uses its stale
/// translations, and the program can do no more about it.
///
/// Unrelated files whose own trees and managed ranges have no pending flushes return `false`
/// so a persistent flush failure on file A never forces file B's RM-free fast paths (such as
/// `UVM_VALIDATE_VA_RANGE` `0x48` or empty `UVM_FREE`) onto the global RM mutex.
fn owner_has_pending_deferred_flush(owner: usize, other_owner: usize) -> bool {
    if !TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let matches_owner = |entry_owner: usize, closed_owner: u16| -> bool {
        closed_owner == 0
            && (entry_owner == owner || (other_owner != 0 && entry_owner == other_owner))
    };
    // SAFETY: Caller holds `nv_rs_uvm_lock`, exclusively serializing `PAGE_TREES` and
    // `MANAGED_RANGES`.
    unsafe {
        let trees = &*ptr::addr_of!(PAGE_TREES);
        if trees
            .iter()
            .any(|t| t.owes_tlb_flush() && !t.removal_pending() && matches_owner(t.owner, t.closed_owner))
        {
            return true;
        }
        let ranges = &*ptr::addr_of!(MANAGED_RANGES);
        ranges.iter().any(|s| {
            s.pending_free
                && s.unmap_pending
                && matches_owner(s.owner, s.closed_owner)
                && (s.unheld_unmap_pending || !managed_slot_held(s, trees.as_slice()))
                && trees.iter().enumerate().any(|(index, t)| {
                    s.left_in_tree(index, t) && !t.removal_pending() && !managed_teardown_blocked(t)
                })
        })
    }
}

/// Drains any deferred managed-range TLB invalidations / backing frees.
///
/// Returns `true` ONLY when `!rm_lock_held` AND the calling file (`owner`, or `other_owner`
/// when cross-file `mm_other` is supplied) still has its own pending deferred TLB flush or
/// `pending_free` managed range after the non-blocking trylock drain. That instructs the C
/// caller to drop `nv_rs_uvm_lock` and re-enter through the canonical `RM -> UVM` lock path
/// (`rm_lock_held = true`) for that owner, while keeping unrelated files' RM-free ioctls
/// (including `UVM_VALIDATE_VA_RANGE` `0x48`) completely independent of other owners' flushes.
#[inline]
fn drain_deferred_tlb_needs_escalation(
    owner: usize,
    other_owner: usize,
    rm_lock_held: bool,
) -> bool {
    drain_deferred_tlb_and_frees(rm_lock_held);
    !rm_lock_held && owner_has_pending_deferred_flush(owner, other_owner)
}

/// `mm_live` (`UVM_MM_INITIALIZE` only): the C side took a user reference (`mmget_not_zero`) on the
/// mm `UVM_INITIALIZE` grabbed for `mm_other`'s VA space.
///
/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`. `diagnostic` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
    mm_live: bool,
    diagnostic: *mut ExternalMapDiagnostic,
    rm_lock_held: bool,
) -> i32 {
    // SAFETY: the caller guarantees that `file` is initialized, that `mm_other` is null or another initialized file,
    // that `block` holds `length` bytes and that `diagnostic` is writable (`# Safety`), and it holds the UVM lock, which
    // guards the UVM statics. The checks here only refuse null and misaligned files and a null `block` with a length,
    // and ignore an `mm_other` that is `file`.
    unsafe {
        if !valid(file) || (block.is_null() && length != 0) {
            return EINVAL;
        }
        let other_valid = !mm_other.is_null() && valid(mm_other) && mm_other != file;
        let other_owner = if other_valid { mm_other as usize } else { 0 };
        if drain_deferred_tlb_needs_escalation(file as usize, other_owner, rm_lock_held) {
            return 1;
        }
        let slice = if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(block, length)
        };
        let other = if other_valid {
            Some(&mut *mm_other)
        } else {
            None
        };
        let mut backend = KernelUvmBackend::default();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        // Safe on the pass without the RM node lock too: the profile and the module parameters are set
        // before `/dev/nvidia-uvm` exists, and each file's negotiated major is latched before its open
        // returns (`nv_rs_uvm_file_init`, under the RM node lock); nothing changes them afterwards. Whether a
        // GPU services pageable faults (`hmm_support`) does change, and is one atomic load.
        let mut env = environment(&*file);
        // Still owed here: the drain above failed with the RM node lock held too. Until the file's owed PTE
        // removals and invalidates are done it gets only its teardown through; the status stands where
        // stock's fatal error does (stock divergence SD-92).
        if env.global_status == status::OK
            && !ioctl::is_teardown(command)
            && owner_has_pending_deferred_flush(file as usize, other_owner)
        {
            env.global_status = OWED_FLUSH_REFUSAL;
        }
        let target_environment = other.as_deref().map(environment);
        let rc = if !rm_lock_held
            && let Some(fast) = (&mut *file).try_ioctl_without_rm(
                &env,
                command,
                slice,
            ) {
            match fast {
                Ok(Some(rc)) => rc,
                Ok(None) => 1,
                Err(_) => EOPNOTSUPP,
            }
        } else {
            let call_ioctl = || match (&mut *file).ioctl(
                &env,
                &mut backend,
                command,
                slice,
                mm_same,
                other,
                target_environment.as_ref(),
                mm_live,
            ) {
                Ok(rc) => rc,
                Err(_) => EOPNOTSUPP,
            };
            if rm_lock_held {
                with_rmapi_lock(call_ioctl)
            } else {
                call_ioctl()
            }
        };
        ptr::write(diagnostic, backend.diagnostic);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        rc
    }
}

/// [`tools::ToolsIo`] of the kernel: the C adapter copies to and from user memory; the VA space and
/// the managed backing (`MANAGED_RANGES`) are read under `nv_rs_uvm_lock`, which the caller of
/// [`nv_rs_uvm_file_tools_copy`] does not hold.
struct KernelToolsIo {
    file: *mut UvmFile,
}

impl tools::ToolsIo for KernelToolsIo {
    fn copy_to_user(&mut self, user: u64, bytes: &[u8]) -> bool {
        unsafe { nv_rs_uvm_copy_to_user(user, bytes.as_ptr().cast(), bytes.len()) == 0 }
    }

    fn copy_from_user(&mut self, bytes: &mut [u8], user: u64) -> bool {
        unsafe { nv_rs_uvm_copy_from_user(bytes.as_mut_ptr().cast(), user, bytes.len()) == 0 }
    }

    fn uuid_table(&mut self, command: u32, table: &mut [u8]) {
        unsafe {
            nv_rs_uvm_tools_lock();
            let slots = &*ptr::addr_of!(PARENT_GPU_SLOTS);
            (*self.file).fill_processor_uuid_table(command, table, |uuid| slots.slot(uuid));
            nv_rs_uvm_tools_unlock();
        }
    }

    fn access_managed(&mut self, target: u64, bytes: &mut [u8], is_write: bool) -> NvStatus {
        unsafe {
            nv_rs_uvm_tools_lock();
            let result = managed_tools_access(self.file, target, bytes, is_write);
            nv_rs_uvm_tools_unlock();
            nv_rs_uvm_cond_resched();
            result
        }
    }
}

/// With `nv_rs_uvm_lock` held: copy `bytes` to (`is_write`) or from the CPU page backing `target`
/// in a managed range of `file` (`MANAGED_RANGES`: every managed page is a CPU page from `mmap` on).
/// `bytes` ends inside that page.
fn managed_tools_access(
    file: *mut UvmFile,
    target: u64,
    bytes: &mut [u8],
    is_write: bool,
) -> NvStatus {
    if !unsafe { &*file }.tools_page_is_managed(target) {
        return status::INVALID_ADDRESS;
    }
    let owner = file as usize;
    let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
    let Some(range) = ranges.iter().find(|r| {
        r.active
            && r.owner == owner
            && target >= r.base
            && (target - r.base) / PAGE_4K < u64::from(r.pages)
    }) else {
        return status::INVALID_ADDRESS;
    };
    let offset = (target % PAGE_4K) as usize;
    if offset + bytes.len() > PAGE_4K as usize || range.cpu_pages.is_null() {
        return status::INVALID_ADDRESS;
    }
    let page = unsafe { ptr::read(range.cpu_pages.add(((target - range.base) / PAGE_4K) as usize)) };
    if page.is_null() {
        return status::INVALID_ADDRESS;
    }
    let backing =
        unsafe { slice::from_raw_parts_mut(page.cast::<u8>().add(offset), bytes.len()) };
    if is_write {
        nv_rs_core::le::idx::copy(backing, bytes);
    } else {
        nv_rs_core::le::idx::copy(bytes, backing);
    }
    status::OK
}

/// Completes `UVM_TOOLS_READ/WRITE_PROCESS_MEMORY` and `UVM_TOOLS_GET_PROCESSOR_UUID_TABLE(_V2)`
/// after [`nv_rs_uvm_file_ioctl`] has run them (`uvm::tools::finish`), with a staging buffer of
/// [`tools::STAGE_BYTES`]; does nothing for any other command. Returns 0, or -EINVAL for a bad
/// argument.
///
/// # Safety
/// `file` was initialized and stays open; `block` holds `length` bytes. The caller holds neither
/// the RM node lock nor `nv_rs_uvm_lock`: this takes `nv_rs_uvm_lock` itself, between user copies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_tools_copy(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
) -> i32 {
    if !tools::copies_user_memory(command) {
        return 0;
    }
    if !valid(file) || block.is_null() {
        return EINVAL;
    }
    unsafe {
        let block = slice::from_raw_parts_mut(block, length);
        let stage = nv_rs_uvm_kvzalloc(tools::STAGE_BYTES).cast::<u8>();
        let staging = if stage.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(stage, tools::STAGE_BYTES))
        };
        tools::finish(&mut KernelToolsIo { file }, command, block, staging);
        if !stage.is_null() {
            nv_rs_uvm_kvfree(stage.cast());
        }
    }
    0
}

/// nvidia_rs dma-buf export by GPU virtual address: the RM memory object of `[va, va + len)` in this UVM file's
/// VA space. 0 and the outputs written, or -ENOENT when no external mapping covers the range.
///
/// # Safety
/// `file` was initialized; the outputs are writable; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_external_object(
    file: *mut UvmFile,
    va: u64,
    len: u64,
    client: *mut u32,
    object: *mut u32,
    offset: *mut u64,
) -> i32 {
    unsafe {
        if !valid(file) || client.is_null() || object.is_null() || offset.is_null() {
            return EINVAL;
        }
        match (&*file).external_object(va, len) {
            Some((c, o, off)) => {
                ptr::write(client, c);
                ptr::write(object, o);
                ptr::write(offset, off);
                0
            }
            None => -2, // ENOENT
        }
    }
}

/// # Safety
/// `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    unsafe {
        if offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`; `kind_out` is null or
/// points to writable `u8`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
    kind_out: *mut u8,
) -> i32 {
    // SAFETY: caller holds `nv_rs_uvm_lock` and passes valid kernel file/VMA/out pointers.
    unsafe {
        if !valid(file) || vma.is_null() {
            return EINVAL;
        }
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        let desc = Vma {
            start,
            end,
            offset,
            shared_rw,
            same_mm,
        };
        let env = environment(&*file);
        let rc = match (&mut *file).mmap(&env, &mut backend, &desc) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        if rc == 0 && !kind_out.is_null() {
            ptr::write(kind_out, (&*file).managed_range_kind_at(start));
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
        rc
    }
}

fn compute_enclosing_close_span(
    file: &UvmFile,
    owner: usize,
    mut start: u64,
    mut end: u64,
) -> (u64, u64) {
    // Each layer returns a span containing the one it is given; stop when neither grows it.
    loop {
        let (vs, ve) = file
            .enclosing_managed_span(start, end)
            .unwrap_or((start, end));
        let (ms, me) = enclosing_eager_span(owner, vs, ve).unwrap_or((vs, ve));
        if ms == start && me == end {
            return (start, end);
        }
        (start, end) = (ms, me);
    }
}

/// Closes VMA interval `[start, end)` in both `VaSpace` and `MANAGED_RANGES`.
///
/// `exiting`: `exit_mmap()` closes it, see [`KernelFile::vma_closed_range`]. Always `true` then.
///
/// Returns `true` when teardown completed. If a partial close cannot split under OOM
/// (`status::NO_MEMORY`, with both layers left untouched):
/// - when `enclosing_start` and `enclosing_end` are non-null (kernel C caller), writes the
///   enclosing unsplit span `[full_start, full_end)` and returns `false` so C can zap any
///   surviving sibling CPU PTEs in that span *before* re-invoking with `(full_start, full_end)`
///   and null out-pointers;
/// - when either out-pointer is null, immediately executes the zero-allocation, zero-split
///   whole-span teardown over `[full_start, full_end)` and returns `true`, guaranteeing Linux's
///   non-retryable `vm_ops->close` never leaves stale VA reservations or leaked backing behind.
///
/// # Safety
/// `file` was initialized; any non-null `enclosing_start`/`enclosing_end` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(
    file: *mut UvmFile,
    start: u64,
    end: u64,
    exiting: bool,
    enclosing_start: *mut u64,
    enclosing_end: *mut u64,
) -> bool {
    // SAFETY: caller holds `nv_rs_uvm_lock` and passes an initialized `UvmFile` pointer.
    unsafe {
        if !valid(file) {
            return true;
        }
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend::default();
        let res = (&mut *file).vma_closed_range(&mut backend, start, end, exiting);
        let done = if res == Ok(status::OK) {
            true
        } else {
            let (full_start, full_end) = compute_enclosing_close_span(&*file, owner, start, end);
            if !enclosing_start.is_null() && !enclosing_end.is_null() {
                ptr::write(enclosing_start, full_start);
                ptr::write(enclosing_end, full_end);
                false
            } else {
                let _ = (&mut *file).vma_closed_range(&mut backend, full_start, full_end, exiting);
                true
            }
        };
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        done
    }
}

fn insert_cpu_pages(vma: *mut c_void, base: u64, pages: &[*mut c_void]) -> bool {
    for (index, &cpu) in pages.iter().enumerate() {
        if cpu.is_null() {
            return false;
        }
        let va = base + index as u64 * PAGE_4K;
        // SAFETY: caller holds `mmap_write_lock` on `vma->vm_mm` and `nv_rs_uvm_lock`,
        // and `cpu` is a live kernel page pointer owned by this file.
        if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
            return false;
        }
    }
    true
}

/// # Safety
/// `file` was initialized and caller holds `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_split(file: *mut UvmFile, boundary: u64) -> i32 {
    // SAFETY: caller holds `nv_rs_uvm_lock` and passes an initialized `UvmFile` pointer.
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        // Check `VaSpace` capacity and perform the fallible eager backing split before mutating
        // `VaSpace` so an OOM leaves both layers untouched for `uvm_vm_open_failure` teardown.
        if !(&*file).can_vma_split(boundary) {
            return -12;
        }
        if !split_eager_managed_range(file as usize, boundary) {
            return -12;
        }
        if (&mut *file).vma_split(boundary) == status::OK {
            0
        } else {
            -12
        }
    }
}

/// Undoes a successful `nv_rs_uvm_file_vma_split(file, boundary)` whose VMA split Linux rolled
/// back afterwards. Linux 6.1 and 6.2 `__split_vma()` calls `.open`, may then fail in
/// `vma_adjust()` and calls `.close` on the emptied new VMA. No-op when `boundary` is not a split
/// between two managed ranges.
///
/// stock divergence SD-90: stock keeps the split after such a rollback.
///
/// # Safety
/// `file` was initialized and caller holds `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_unsplit(file: *mut UvmFile, boundary: u64) {
    if !valid(file) {
        return;
    }
    // SAFETY: `file` is initialized and `nv_rs_uvm_lock` gives this call exclusive access to it.
    unsafe { &mut *file }.vma_unsplit(boundary);
    join_eager_managed_ranges(file as usize, boundary);
}

/// Re-inserts CPU PTEs for an active semaphore-pool or eager managed VMA `[start, end)`
/// when a pre-6.9 fork fallback had to zap the shared file offset range.
///
/// # Safety
/// `file` was initialized, `vma` is a valid `struct vm_area_struct *` under `mmap_write_lock`,
/// and caller holds `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_remap_cpu(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
) -> i32 {
    if !valid(file)
        || vma.is_null()
        || end <= start
        || !start.is_multiple_of(PAGE_4K)
        || !end.is_multiple_of(PAGE_4K)
    {
        return EINVAL;
    }
    let owner = file as usize;
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing `SEM_POOLS` and `MANAGED_RANGES`.
    let sem_table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
    if let Some(pool_idx) = sem_table.find_pool(owner, start) {
        let pool = &sem_table.pools.as_slice()[pool_idx];
        if (pool.pages.len() as u64) * PAGE_4K == end - start {
            return if insert_cpu_pages(vma, start, pool.pages.as_slice()) {
                0
            } else {
                -12
            };
        }
    }
    // SAFETY: caller holds `nv_rs_uvm_lock`, serializing `MANAGED_RANGES`.
    let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
    let mut mapped_bytes = 0u64;
    for slot in table.iter() {
        if !slot.active || slot.owner != owner || slot.cpu_pages.is_null() {
            continue;
        }
        if slot.base < start || slot.end() > end {
            continue;
        }
        // SAFETY: active `ManagedRange` owns `slot.pages` non-null page pointers in `slot.cpu_pages`.
        let pages = unsafe { core::slice::from_raw_parts(slot.cpu_pages, slot.pages as usize) };
        if !insert_cpu_pages(vma, slot.base, pages) {
            return -12;
        }
        mapped_bytes = mapped_bytes.saturating_add((slot.pages as u64) * PAGE_4K);
    }
    if mapped_bytes == end - start {
        0
    } else {
        EINVAL
    }
}

/// Whether `file` is a VA space with an mm association (`uvm_va_space_mm_enabled`): after a
/// successful `UVM_INITIALIZE` the C side takes a reference on the caller's mm for it (`mmgrab`,
/// `uvm_va_space_mm_register`).
///
/// # Safety
/// `file` was initialized; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mm_enabled(file: *mut UvmFile) -> bool {
    unsafe { valid(file) && (&*file).mm_enabled(&environment(&*file)) }
}

/// Whether `file` is a VA space with pageable memory access: the C side then registers the MMU notifiers on its mm
/// after `UVM_INITIALIZE` (`uvm_va_space_mm_register`, HMM H3a). False while H3 is off ([`hmm_support`]).
///
/// # Safety
/// `file` was initialized; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_pageable_access(file: *mut UvmFile) -> bool {
    unsafe { valid(file) && (&*file).pageable_access(&environment(&*file)) }
}

/// The mm's MMU notifier registration failed (`uvm_node.c`): no pageable access for this VA space from now on
/// ([`KernelFile::refuse_pageable`]).
///
/// # Safety
/// `file` was initialized; the caller holds `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_refuse_pageable(file: *mut UvmFile) {
    unsafe {
        if valid(file) {
            (&mut *file).refuse_pageable();
        }
    }
}

/// Whether `file` became the holder of another file's mm (`UVM_FD_MM`) in `UVM_MM_INITIALIZE`.
///
/// # Safety
/// `file` was initialized; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_is_mm(file: *mut UvmFile) -> bool {
    unsafe { valid(file) && (&*file).is_mm() }
}

/// The mm file bound to `file`'s VA space is closing (`uvm_release_mm` -> `uvm_va_space_mm_unregister` ->
/// `uvm_va_space_mm_shutdown`): its channels are stopped and detached, no further GPU or channel is
/// registered, and the mm is released. The C side then drops its references on the mm.
///
/// # Safety
/// `file` was initialized; the caller holds the RM API node lock and the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mm_shutdown(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        // the release path holds the RM API node's lock and then nv_rs_uvm_lock (uvm_node.c), as for
        // nv_rs_uvm_file_release: the channels it stops are RM objects
        with_rmapi_lock(|| {
            drain_deferred_tlb_and_frees(true);
            *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
            let mut backend = KernelUvmBackend::default();
            let _ = (&mut *file).mm_shutdown(&mut backend);
            *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        });
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        with_rmapi_lock(|| release_file(file));
    }
}

/// [`nv_rs_uvm_file_release`] under [`with_rmapi_lock`].
unsafe fn release_file(file: *mut UvmFile) {
    unsafe {
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend {
            releasing_file: true,
            ..KernelUvmBackend::default()
        };
        let _ = (&mut *file).release(&mut backend);
        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        // Managed pages go only once unmapped from every tree of the file.
        free_managed_ranges_for_owner(owner, true);
        let closed_id = next_closed_owner();
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        let mut pending = false;
        for tree in trees
            .iter_mut()
            .filter(|tree| tree.active && tree.owner == owner)
        {
            pending |= tree.close_owner(pools, invalidate_semaphore_tlb);
            if tree.active {
                tree.closed_owner = closed_id;
            }
        }
        // Pending managed ranges follow their trees with this closed file's distinct
        // retirement identity so deferred drains require confirmed flushes only from
        // this file's kept trees (never unrelated closed files).
        for slot in (*ptr::addr_of_mut!(MANAGED_RANGES)).iter_mut() {
            if slot.pending_free && slot.owner == owner {
                slot.owner = KEPT_OWNER;
                slot.closed_owner = closed_id;
            }
        }
        pools.release_file_pools(owner);
        #[cfg(not(feature = "host"))]
        if pending {
            crate::uvm_interface_ffi::queue_backing_reclaim();
        }
        #[cfg(feature = "host")]
        let _ = pending;
        drain_deferred_tlb_and_frees(true);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// Drains deferred GPU TLB flushes and page frees. True when the deferred worker should run
/// again: a page-tree removal is still pending, or a managed flush is unconfirmed and the worker
/// has not used its [`MANAGED_FLUSH_WORKER_TRIES`] reschedules.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_drain_deferred_frees() -> bool {
    unsafe {
        with_rmapi_lock(|| {
            drain_deferred_tlb_and_frees(true);
            // Tree removal has to run on this pass even when the flush asks for another one.
            let flush_retry = managed_flush_worker_retry();
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            let mut pending_unset = false;
            for tree in trees.iter_mut() {
                if !retry_live_quarantine_unset(tree, |client, handle, gsp_backed| {
                    rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed)
                }) {
                    pending_unset = true;
                }
            }
            let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
            let cursor = &mut *ptr::addr_of_mut!(PENDING_TREE_RETRY_CURSOR);
            let active_before = trees.iter().filter(|t| t.active).count();
            let removal_pending =
                retry_pending_tree_removals(trees.as_mut_slice(), pools, cursor, retry_tree_removal);
            if trees.iter().filter(|t| t.active).count() < active_before {
                // Retiring a blocking tree can unblock pending managed backing even when
                // the managed flush retry budget was exhausted on the first pass above.
                drain_deferred_tlb_and_frees(true);
            }
            #[cfg(not(nv_rs_edu_guest))]
            let sched_retry = rmapi_node::retry_pending_restores();
            #[cfg(nv_rs_edu_guest)]
            let sched_retry = false;
            removal_pending || pending_unset || flush_retry || sched_retry
        })
    }
}

/// Retries one deferred quarantine `UNSET` on a still-live registered tree (`token != 0`).
/// Returns `true` if no further retry is needed, `false` if `UNSET` remains unconfirmed.
fn retry_live_quarantine_unset(
    tree: &mut SysmemPageTree,
    unset: impl FnOnce(u32, u32, bool) -> NvStatus,
) -> bool {
    if !tree.active
        || !tree.quarantine_unset_pending
        || tree.pdb_detached
        || tree.token == 0
        || !tree.hold.takes_new_mappings()
    {
        return true;
    }
    let client = (tree.token >> 32) as u32;
    let handle = tree.token as u32;
    if unset(client, handle, tree.gsp_backed) == status::OK {
        tree.pdb_detached = true;
        tree.quarantine_unset_pending = false;
        true
    } else {
        false
    }
}

fn quarantine_tree_with(
    tree: &mut SysmemPageTree,
    unbind_pdb: bool,
    unset: impl FnOnce(u32, u32, bool) -> NvStatus,
) -> QuarantineOutcome {
    tree.tlb_rollback_pending = true;
    if !unbind_pdb {
        if tree.hold == TreeHold::Normal {
            tree.hold = TreeHold::Unstopped;
        }
        return QuarantineOutcome::Confirmed;
    }
    let client = (tree.token >> 32) as u32;
    let handle = tree.token as u32;
    if unset(client, handle, tree.gsp_backed) == status::OK {
        tree.pdb_detached = true;
        tree.quarantine_unset_pending = false;
        QuarantineOutcome::Confirmed
    } else {
        tree.quarantine_unset_pending = true;
        if tree.hold == TreeHold::Normal {
            tree.hold = TreeHold::Unstopped;
        }
        #[cfg(not(feature = "host"))]
        crate::uvm_interface_ffi::queue_backing_reclaim();
        QuarantineOutcome::UnconfirmedUnset
    }
}

fn retry_pending_tree_removals(
    trees: &mut [SysmemPageTree],
    pools: &mut SemaphorePoolTable,
    cursor: &mut usize,
    mut retry: impl FnMut(&mut SysmemPageTree, &mut SemaphorePoolTable) -> Result<(), NvStatus>,
) -> bool {
    let mut pending = false;
    let mut remaining = PENDING_TREE_RETRY_BATCH;
    for index in (*cursor..trees.len()).chain(0..*cursor) {
        let tree = &mut trees[index];
        if !tree.active || !tree.removal_pending() {
            continue;
        }
        if remaining == 0 {
            *cursor = index;
            return true;
        }
        remaining -= 1;
        pending |= retry(tree, pools).is_err();
    }
    pending
}

/// # Safety
/// The PCI device has drained or disconnected. Caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_retire_gpu_page_trees(dev: *mut c_void) {
    unsafe {
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        let active_before = trees.iter().filter(|t| t.active).count();
        retire_page_trees(trees.as_mut_slice(), pools, |tree| tree.dev == dev);
        if trees.iter().filter(|t| t.active).count() < active_before {
            // As after a deferred tree removal: a range held for a retired tree can go now,
            // and nothing else schedules a drain for it (`managed_slot_held`).
            drain_deferred_tlb_and_frees(false);
        }
    }
}

/// The kernel-side video memory of `gpu_id` goes (GA10x `end`): every tree with tables in it stops writing,
/// freeing and mapping them, so no later write lands in a page a new allocator handed out, and maps fail. Stock does not
/// move page tables on suspend because RM keeps video memory (580.178.04 uvm_global.c:272-408); here GSP-RM boots cold
/// with a new allocator, so the tree takes stock's lost-GPU path: leave the tables in place (uvm_mmu.c:1205-1216) and
/// fail what comes after.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` and then `nv_rs_uvm_lock` (`nv_rs_uvm_vid_area_ending`), before the
/// allocator and its BAR1 window go.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_vid_area_lost(gpu_id: u32) {
    unsafe { lose_vid_area((*ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice(), gpu_id) }
}

/// Whether a program with an open UVM file has a working GPU VA space on `gpu_id`.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_gpu_has_va_space(gpu_id: u32) -> bool {
    unsafe { gpu_has_va_space((*ptr::addr_of!(PAGE_TREES)).as_slice(), gpu_id) }
}

fn gpu_has_va_space(trees: &[SysmemPageTree], gpu_id: u32) -> bool {
    trees
        .iter()
        .any(|tree| tree.gpu_id == gpu_id && tree.owner != KEPT_OWNER && takes_owner_mappings(tree, tree.owner))
}

fn lose_vid_area(trees: &mut [SysmemPageTree], gpu_id: u32) {
    for tree in trees.iter_mut().filter(|tree| tree.active && tree.gpu_id == gpu_id && tree.vid.is_some()) {
        // everything matched by its root key goes now, while the key is still only this tree's: a new tree may get
        // the same root address once the video memory is given back, and `destroy` leaves a lost tree's key alone.
        // Its channels leave the fault handler's instance table, its deferred pageable pages go (a worker resolving
        // one finds no entry left and writes nothing, `hmm_page_tree`), and the HMM PTE slots in its video memory
        // tables are not written again (HMM H3c); the pages they mapped stay held until the GPU's DMA is confirmed
        // stopped (`nv_rs_uvm_hmm_gpu_quiesced`, at the end of GA10x teardown), as the GPU may still translate to them.
        r620_table::va_space_gone(tree.gpu_id, tree.va_space_key());
        // SAFETY: the caller holds `nv_rs_uvm_lock`, under which alone the deferred pages change.
        unsafe { (*ptr::addr_of_mut!(HMM_DEFERRED)).forget_va_space(tree.gpu_id, tree.va_space_key()) };
        // SAFETY: the caller holds `nv_rs_uvm_lock`, which ranks above `nv_rs_hmm_lock`.
        unsafe { nv_rs_uvm_hmm_tree_lost(tree.gpu_id, tree.va_space_key()) };
        tree.vid = None;
        tree.vid_lost = true;
        tree.vid_loss = VID_LOSSES.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::note(
            ptr::null_mut(),
            b"UVM page tables lost with the GPU's video memory (gpu, root)\0",
            u64::from(gpu_id),
            tree.root_phys,
            0,
            0,
        );
    }
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`, `nv_rs_rmapi_node_lock` and `nv_rs_uvm_lock`
/// in that order after joining PCI retirement and stopping UVM fault polling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    unsafe { with_rmapi_lock(|| cleanup()) }
}

/// [`nv_rs_uvm_node_cleanup`] under [`with_rmapi_lock`].
unsafe fn cleanup() {
    // SAFETY: the caller holds the RM API, node and UVM locks, and fault polling has stopped: nothing else uses the
    // UVM statics.
    unsafe {
        crate::uvm_interface_ffi::clear_iface_storage();
        // Unload frees everything (semaphore pools and every tree below, held or not), so the
        // managed backing that held trees kept is released here too rather than leaked.
        for tree in (&mut *ptr::addr_of_mut!(PAGE_TREES)).iter_mut() {
            if managed_teardown_blocked(tree) {
                tree.hold = TreeHold::Normal;
            }
        }
        // No reference to the table is held across the drain, which changes it.
        for slot in (&mut *ptr::addr_of_mut!(MANAGED_RANGES)).iter_mut() {
            free_managed_range_slot(slot, true);
        }
        drain_deferred_tlb_and_frees(true);

        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        retire_page_trees(trees.as_mut_slice(), pools, |_| true);
        // A range whose unmap or flush still failed in that drain, or that a lost tree still named,
        // stays pending; with every tree destroyed nothing maps its pages any more, so they are freed before the records go.
        let _ = free_ranges_left_at_unload(&mut *ptr::addr_of_mut!(MANAGED_RANGES));
        for pool in pools.pools.iter_mut() {
            pool.free_pages();
        }
        pools.pools.clear_and_free();
        trees.clear_and_free();
        *ptr::addr_of_mut!(PENDING_TREE_RETRY_CURSOR) = 0;
    }
}

/// Unload, after every page tree is destroyed: frees the backing of the managed ranges still
/// pending (their unmap or flush failed in the last drain) and drops every record. Returns how
/// many pending ranges it freed.
fn free_ranges_left_at_unload(ranges: &mut KernelVec<ManagedRange>) -> usize {
    let mut freed = 0;
    for slot in ranges.iter_mut() {
        if slot.pending_free {
            free_managed_backing_pages(slot.pages as usize, slot.cpu_pages);
            *slot = ManagedRange::empty();
            freed += 1;
        }
    }
    ranges.clear_and_free();
    freed
}

fn retire_page_trees(
    trees: &mut [SysmemPageTree],
    pools: &mut SemaphorePoolTable,
    can_retire: impl Fn(&SysmemPageTree) -> bool,
) {
    for tree in trees
        .iter_mut()
        .filter(|tree| tree.active && can_retire(tree))
    {
        tree.destroy(pools);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HMM end to end: whatever `uvm_node.c` reports (every ModuleConfig bit, `nv_rs_uvm_set_module_config`) and
    /// whether a driver profile is active, [`environment`] is the stock mapping limited to the implemented steps: since
    /// H2 the VA space's mm follows the open module (profile, MMU notifiers, `uvm_enable_va_space_mm`), and pageable
    /// access stays off while no GPU services its faults in mode 3 (H3d, [`hmm_support`]), as here.
    #[test]
    fn environment_follows_the_stock_mapping_limited_to_the_implemented_steps() {
        let file = UvmFile::new();
        for profile in [None, Some(0)] {
            nv_rs_core::profile::select(profile);
            for bits in 0..16 {
                nv_rs_uvm_set_module_config(bits);
                let env = environment(&file);
                let open = nv_rs_core::profile::active().is_some() || file.open_module();
                let config = ModuleConfig::from_bits(bits, open);
                assert_eq!(env, Environment::stock(config).limited_to(hmm_support()), "bits {bits:#x}");
                let mm = open
                    && bits & ModuleConfig::MMU_NOTIFIERS != 0
                    && bits & ModuleConfig::ENABLE_VA_SPACE_MM != 0;
                assert_eq!(env.va_space_mm, mm, "profile {profile:?} bits {bits:#x}");
                assert!(!env.pageable_memory, "profile {profile:?} bits {bits:#x}");
            }
        }
        nv_rs_core::profile::select(None);
        nv_rs_uvm_set_module_config(0);
    }

    /// A process that negotiated RM major >= 610 latches `INIT_FLAGS_MASK_R610` and expects the
    /// open module's UVM (stock 610+ ships it with HMM), even under the 580 GSP-RM profile.
    #[test]
    fn environment_is_open_module_for_rm610_userspace_without_a_profile() {
        nv_rs_core::profile::select(None);
        nv_rs_uvm_set_module_config(0xf);
        for (major, open) in [
            (None, false),
            (Some(580), false),
            (Some(595), false),
            (Some(610), true),
            (Some(615), true),
            (Some(620), true),
        ] {
            let mut file = UvmFile::new();
            file.latch_init_flags_mask(major);
            assert_eq!(file.open_module(), open, "major {major:?}");
            let config = ModuleConfig::from_bits(0xf, open);
            assert_eq!(
                environment(&file),
                Environment::stock(config).limited_to(hmm_support()),
                "major {major:?}"
            );
            assert_eq!(environment(&file).va_space_mm, open, "major {major:?}");
        }
        nv_rs_uvm_set_module_config(0);
    }

    unsafe extern "C" {
        fn nv_rs_test_fail_next_uvm_procfs_add();
        fn nv_rs_test_skip_uvm_procfs_add(skip: bool);
        fn nv_rs_test_uvm_procfs_calls(add: *mut u32, remove: *mut u32);
        fn nv_rs_test_uvm_procfs_last_gpu_id() -> u32;
        fn nv_rs_test_uvm_procfs_added_retained(slot: u32) -> u64;
    }

    /// Every UUID is on a device (`gpu_id` 0).
    fn present(_: &[u8; 16]) -> Option<u32> {
        Some(0)
    }

    /// `(add_gpu, remove_gpu)` calls so far, which the stub counts per test thread.
    fn procfs_calls() -> (u32, u32) {
        let (mut add, mut remove) = (0, 0);
        unsafe { nv_rs_test_uvm_procfs_calls(&mut add, &mut remove) };
        (add, remove)
    }

    #[test]
    fn failed_procfs_add_does_not_fail_the_registration() {
        let uuid = [0x36; 16];
        // The kernel-unit runner serializes tests that access UVM globals.
        unsafe {
            let (add0, remove0) = procfs_calls();
            nv_rs_test_fail_next_uvm_procfs_add();
            let slot = retain_parent_slot(0, &uuid, present);
            assert!(slot.is_some());
            assert_eq!(procfs_calls(), (add0 + 1, remove0));
            // The next retain publishes it (add_gpu again), then raises its count.
            assert_eq!(retain_parent_slot(0, &uuid, present), slot);
            assert_eq!(procfs_calls(), (add0 + 2, remove0));
            release_parent_slot(&uuid);
            assert_eq!(procfs_calls(), (add0 + 2, remove0));
            release_parent_slot(&uuid);
            assert_eq!(procfs_calls(), (add0 + 2, remove0 + 1));
        }
    }

    #[test]
    fn skipped_retains_are_published_after_the_foreign_tree_is_gone() {
        let (uuid_a, uuid_b, uuid_c) = ([0x41; 16], [0x42; 16], [0x43; 16]);
        unsafe {
            let (add0, remove0) = procfs_calls();
            nv_rs_test_skip_uvm_procfs_add(true);
            assert!(retain_parent_slot(0, &uuid_a, present).is_some());
            assert!(retain_parent_slot(1, &uuid_b, present).is_some());
            // Each retain retries the one before it; nothing is live, so nothing is removed.
            assert_eq!(procfs_calls(), (add0 + 3, remove0));
            release_parent_slot(&uuid_b);
            assert_eq!(procfs_calls(), (add0 + 3, remove0));
            nv_rs_test_skip_uvm_procfs_add(false);
            // The path is free again: A is published first, then the new GPU.
            assert!(retain_parent_slot(2, &uuid_c, present).is_some());
            assert_eq!(procfs_calls(), (add0 + 5, remove0));
            release_parent_slot(&uuid_a);
            release_parent_slot(&uuid_c);
            assert_eq!(procfs_calls(), (add0 + 5, remove0 + 2));
        }
    }

    /// A deferred publication is for the device that has the GPU's UUID when it runs. A GPU
    /// that was removed and replaced at its location (same `gpu_id`) is not published with the
    /// replacement's device; once it is back elsewhere it is published with its own device.
    #[test]
    fn deferred_publication_revalidates_the_device_by_uuid() {
        let (old, new) = ([0x51; 16], [0x52; 16]);
        unsafe {
            let (add0, remove0) = procfs_calls();
            nv_rs_test_skip_uvm_procfs_add(true);
            let a = retain_parent_slot(3, &old, present);
            assert!(a.is_some());
            assert_eq!(procfs_calls(), (add0 + 1, remove0));
            nv_rs_test_skip_uvm_procfs_add(false);
            // `old` is gone and `new` took gpu_id 3: only `new` is published.
            assert!(retain_parent_slot(3, &new, |uuid| (*uuid == new).then_some(3)).is_some());
            assert_eq!(procfs_calls(), (add0 + 2, remove0));
            assert_eq!(nv_rs_test_uvm_procfs_last_gpu_id(), 3);
            // `old` is back at gpu_id 9: published for that device, then retained again.
            let back = |uuid: &[u8; 16]| Some(if *uuid == old { 9 } else { 3 });
            assert_eq!(retain_parent_slot(9, &old, back), a);
            assert_eq!(procfs_calls(), (add0 + 3, remove0));
            assert_eq!(nv_rs_test_uvm_procfs_last_gpu_id(), 9);
            for uuid in [&old, &old, &new] {
                release_parent_slot(uuid);
            }
            assert_eq!(procfs_calls(), (add0 + 3, remove0 + 2));
        }
    }

    /// A GPU published after it gained retains is created with its current `retained_count`,
    /// so its info file never shows a count it does not have (1 for a GPU retained twice).
    #[test]
    fn deferred_publication_carries_the_retained_count() {
        let (a, b) = ([0x61; 16], [0x62; 16]);
        unsafe {
            nv_rs_test_skip_uvm_procfs_add(true);
            let slot_a = retain_parent_slot(0, &a, present).unwrap();
            assert_eq!(retain_parent_slot(0, &a, present), Some(slot_a));
            nv_rs_test_skip_uvm_procfs_add(false);
            let slot_b = retain_parent_slot(1, &b, present).unwrap();
            assert_eq!(nv_rs_test_uvm_procfs_added_retained(slot_a as u32), 2);
            assert_eq!(nv_rs_test_uvm_procfs_added_retained(slot_b as u32), 1);
            for uuid in [&a, &a, &b] {
                release_parent_slot(uuid);
            }
        }
    }

    /// The publication after a procfs removal starts at the first GPU `uvm_node.c` put off:
    /// a pending GPU before it (one whose publication failed in the run that queued the
    /// removal) is left to the next retain.
    #[test]
    fn deferred_publication_resumes_at_the_first_gpu_put_off() {
        let (a, b) = ([0x71; 16], [0x72; 16]);
        unsafe {
            nv_rs_test_skip_uvm_procfs_add(true);
            let slot_a = retain_parent_slot(0, &a, present).unwrap();
            let slot_b = retain_parent_slot(1, &b, present).unwrap();
            nv_rs_test_skip_uvm_procfs_add(false);
            let published = |slot| (*ptr::addr_of!(PARENT_GPU_SLOTS)).is_published(slot);
            let (add0, remove0) = procfs_calls();
            procfs_publish_pending(&mut *ptr::addr_of_mut!(PARENT_GPU_SLOTS), slot_b, present);
            assert_eq!(procfs_calls(), (add0 + 1, remove0));
            assert!(!published(slot_a) && published(slot_b));
            // The next retain publishes A.
            assert_eq!(retain_parent_slot(1, &b, present), Some(slot_b));
            assert_eq!(procfs_calls(), (add0 + 2, remove0));
            assert!(published(slot_a));
            for uuid in [&a, &b, &b] {
                release_parent_slot(uuid);
            }
            assert_eq!(procfs_calls(), (add0 + 2, remove0 + 2));
        }
    }

    /// A full parent slot table fails the retain of a new GPU (`retain_gpu` returns
    /// `NV_ERR_INSUFFICIENT_RESOURCES`) without touching procfs; a retained GPU still gains
    /// retains, and releasing the refused UUID touches no tracked GPU.
    #[test]
    fn full_parent_slot_table_refuses_a_new_gpu() {
        const FULL: usize = nv_rs_core::uvm::gpu_slots::PARENT_SLOTS;
        unsafe {
            let (add0, remove0) = procfs_calls();
            for i in 0..FULL {
                assert_eq!(retain_parent_slot(i as u32, &[0x80 + i as u8; 16], present), Some(i));
            }
            let full = FULL as u32;
            assert_eq!(procfs_calls(), (add0 + full, remove0));
            assert_eq!(retain_parent_slot(full, &[0x7f; 16], present), None);
            assert_eq!(procfs_calls(), (add0 + full, remove0));
            assert_eq!(retain_parent_slot(0, &[0x80; 16], present), Some(0));
            release_parent_slot(&[0x7f; 16]);
            release_parent_slot(&[0x80; 16]);
            assert_eq!(procfs_calls(), (add0 + full, remove0));
            for i in 0..FULL {
                release_parent_slot(&[0x80 + i as u8; 16]);
            }
            assert_eq!(procfs_calls(), (add0 + full, remove0 + full));
        }
    }

    std::thread_local! {
        static PT_ALLOC_OOM: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        static PAGES_VEC_GROW_OOM: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    pub(super) fn pt_alloc_oom() -> bool {
        PT_ALLOC_OOM.with(|cell| cell.get())
    }

    pub(super) fn pages_vec_grow_oom() -> bool {
        PAGES_VEC_GROW_OOM.with(|cell| cell.get())
    }

    struct PagesVecGrowOomGuard;

    impl PagesVecGrowOomGuard {
        fn enable() -> Self {
            PAGES_VEC_GROW_OOM.with(|cell| cell.set(true));
            Self
        }
    }

    impl Drop for PagesVecGrowOomGuard {
        fn drop(&mut self) {
            PAGES_VEC_GROW_OOM.with(|cell| cell.set(false));
        }
    }

    type PeekDmaHook = Box<dyn FnMut(u32, u64, u64, &mut [u64]) -> u32>;

    thread_local! {
        static TLB_INVALIDATE: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
        static TLB_INVALIDATE_HOOK: core::cell::RefCell<Option<Box<dyn FnMut()>>> =
            const { core::cell::RefCell::new(None) };
        static PEEK_DMA_HOOK: core::cell::RefCell<Option<PeekDmaHook>> =
            const { core::cell::RefCell::new(None) };
        static EAGER_FAULT_BUF_OVERRIDE: core::cell::RefCell<Vec<(u32, bool)>> =
            const { core::cell::RefCell::new(Vec::new()) };
    }

    pub(super) fn eager_fault_buffer_override(gpu_id: u32) -> Option<bool> {
        EAGER_FAULT_BUF_OVERRIDE.with(|cell| {
            cell.borrow()
                .iter()
                .rev()
                .find_map(|&(target, enabled)| (target == 0 || target == gpu_id).then_some(enabled))
        })
    }

    struct EagerFaultBufferGuard;

    impl EagerFaultBufferGuard {
        fn set(gpu_id: u32, enabled: bool) -> Self {
            EAGER_FAULT_BUF_OVERRIDE.with(|cell| cell.borrow_mut().push((gpu_id, enabled)));
            Self
        }
    }

    impl Drop for EagerFaultBufferGuard {
        fn drop(&mut self) {
            EAGER_FAULT_BUF_OVERRIDE.with(|cell| {
                let _ = cell.borrow_mut().pop();
            });
        }
    }

    pub(super) fn run_peek_dma_hook(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        out: &mut [u64],
    ) -> Option<u32> {
        PEEK_DMA_HOOK.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .map(|hook| hook(gpu_id, token, start_page, out))
        })
    }

    struct PeekDmaGuard;

    impl PeekDmaGuard {
        fn install(hook: impl FnMut(u32, u64, u64, &mut [u64]) -> u32 + 'static) -> Self {
            PEEK_DMA_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(hook));
            });
            Self
        }
    }

    impl Drop for PeekDmaGuard {
        fn drop(&mut self) {
            PEEK_DMA_HOOK.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    /// The result a test forces on every GPU TLB invalidate of the page tree (a 2 MiB split's
    /// [`Pde0Slot::invalidate`], a 64 KiB split's [`SysmemPageTree::invalidate_for_split`], and
    /// [`SysmemPageTree::flush_tlb_checked`]); `None` runs the real one.
    pub(super) fn tlb_invalidate_result() -> Option<bool> {
        TLB_INVALIDATE.with(|cell| cell.get())
    }

    pub(super) fn run_tlb_invalidate_hook() {
        TLB_INVALIDATE_HOOK.with(|cell| {
            if let Some(hook) = cell.borrow_mut().as_mut() {
                hook();
            }
        });
    }

    /// Forces [`tlb_invalidate_result`] until dropped: no GPU completes an invalidate in a host test.
    struct TlbInvalidateGuard(Option<bool>);

    impl TlbInvalidateGuard {
        fn completes() -> Self {
            Self(TLB_INVALIDATE.with(|cell| cell.replace(Some(true))))
        }

        fn fails() -> Self {
            Self(TLB_INVALIDATE.with(|cell| cell.replace(Some(false))))
        }
    }

    impl Drop for TlbInvalidateGuard {
        fn drop(&mut self) {
            TLB_INVALIDATE.with(|cell| cell.set(self.0));
        }
    }

    thread_local! {
        static L2_EVICT_OVERRIDE: core::cell::Cell<Option<Result<(), NvStatus>>> =
            const { core::cell::Cell::new(None) };
    }

    pub(super) fn l2_evict_override() -> Option<Result<(), NvStatus>> {
        L2_EVICT_OVERRIDE.with(core::cell::Cell::get)
    }

    /// Forces external sysmem L2 eviction result in host `map_external` tests until dropped.
    struct L2EvictGuard(Option<Result<(), NvStatus>>);

    impl L2EvictGuard {
        fn fails(st: NvStatus) -> Self {
            Self(L2_EVICT_OVERRIDE.with(|cell| cell.replace(Some(Err(st)))))
        }
    }

    impl Drop for L2EvictGuard {
        fn drop(&mut self) {
            L2_EVICT_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }

    struct TlbInvalidateHookGuard;

    impl TlbInvalidateHookGuard {
        fn install(hook: impl FnMut() + 'static) -> Self {
            TLB_INVALIDATE_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(hook));
            });
            Self
        }
    }

    impl Drop for TlbInvalidateHookGuard {
        fn drop(&mut self) {
            TLB_INVALIDATE_HOOK.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    struct PtAllocOomGuard(bool);

    impl PtAllocOomGuard {
        fn enable() -> Self {
            Self(PT_ALLOC_OOM.with(|cell| cell.replace(true)))
        }
    }

    impl Drop for PtAllocOomGuard {
        fn drop(&mut self) {
            PT_ALLOC_OOM.with(|cell| cell.set(self.0));
        }
    }

    fn add_reference(pools: &mut SemaphorePoolTable, index: usize, tree: &mut SysmemPageTree) {
        let slot = tree.semaphore_pool_slot(index).unwrap();
        tree.reference_semaphore_pool(slot, index, &mut pools.pools.as_mut_slice()[index]);
    }

    fn retry_pending_invalidations(
        trees: &mut [SysmemPageTree],
        pools: &mut SemaphorePoolTable,
        cursor: &mut usize,
        mut invalidate: impl FnMut(u32, u64) -> Result<(), NvStatus>,
    ) -> bool {
        retry_pending_tree_removals(trees, pools, cursor, |tree, pools| {
            tree.retry_detached_invalidation(pools, &mut invalidate)
        })
    }

    fn read_pte(tree: &SysmemPageTree, va: u64) -> u64 {
        let (i3, i2, i1, i0, ip) = tree.indices(va);
        let root = tree.pde3(va).unwrap();
        let pt = [i3, i2, i1, i0]
            .into_iter()
            .fold(root, |parent, slot| tree.find_child(parent, slot).unwrap());
        let page = tree.pages.as_slice()[pt];
        unsafe { *page.cpu.cast::<u64>().add(usize::from(ip)) }
    }

    #[test]
    fn failed_semaphore_invalidation_keeps_backing_and_retry_only_invalidates() {
        let base = PAGE_4K;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, base, PAGE_4K), status::OK);
        let index = pools.find_pool(1, base).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));
        assert!(tree.write_pte_4k(base, 1));
        add_reference(&mut pools, index, &mut tree);
        let trees = slice::from_mut(&mut tree);
        assert_eq!(
            pools.release_pool(index, trees, |_, _| Err(status::BUSY_RETRY)),
            Err(status::BUSY_RETRY)
        );
        assert_eq!(pools.find_pool(1, base), Some(index));
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
        assert_eq!(read_pte(&trees[0], base), 0);

        assert!(trees[0].write_pte_4k(base, 3));
        assert_eq!(pools.release_pool(index, trees, |_, _| Ok(())), Ok(()));
        assert!(pools.pools.as_slice()[index].pages.is_empty());
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
        assert_eq!(read_pte(&trees[0], base), 3);
        trees[0].destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn failed_unset_retires_only_its_own_root_before_reuse() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        for replaced in [false, true] {
            let mut pools = SemaphorePoolTable::new();
            assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
            let index = pools.find_pool(1, PAGE_4K).unwrap();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.token = 0x100_0000_0001;
            tree.rm_space_id = 9;
            tree.gpu_id = 3;
            tree.root_phys = 0x8000;
            assert_eq!(tree.alloc_page(0), Some(0));
            add_reference(&mut pools, index, &mut tree);

            tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
            assert_eq!(tree.token, 0x100_0000_0001);
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert!(!takes_owner_mappings(&tree, 1));

            if replaced {
                assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
                pools.release_file_pools(1);
                assert_eq!(tree.token, 0x100_0000_0001);
            }
            let current = |_| {
                Some((
                    9,
                    Some(PageDir {
                        address: if replaced { 0x9000 } else { 0x8000 },
                        entries: 512,
                        sysmem: true,
                    }),
                ))
            };
            let mut unsets = 0;
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    current,
                    |_| {
                        unsets += 1;
                        status::BUSY_RETRY
                    },
                    |space, gpu, root, sysmem| {
                        assert_eq!((space, gpu, root, sysmem), (9, 3, 0x8000, true));
                        true
                    },
                    |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY),
            );
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    current,
                    |_| {
                        unsets += 1;
                        status::OK
                    },
                    |space, gpu, root, sysmem| {
                        assert_eq!((space, gpu, root, sysmem), (9, 3, 0x8000, true));
                        false
                    },
                    |gpu, root| {
                        assert_eq!((gpu, root), (3, 0x8000));
                        Err(TIMEOUT)
                    },
                ),
                Err(TIMEOUT),
            );
            assert_eq!(unsets, usize::from(!replaced) * 2);
            assert_eq!(tree.token, 0x100_0000_0001);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| Ok(()),
                ),
                Ok(()),
            );
            assert!(!tree.active);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
            assert_eq!(
                pools.release_pool(index, &mut [], |_, _| unreachable!()),
                Ok(())
            );
            pools.pools.clear_and_free();
        }
    }

    #[test]
    fn failed_invalidation_keeps_page_tables_without_semaphore_pools() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        let root = tree.root_phys;
        let invalidate = |gpu, address| {
            assert_eq!((gpu, address), (3, root));
            Err(TIMEOUT)
        };

        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, invalidate);
        assert_eq!(tree.hold, TreeHold::PendingInvalidation);
        assert_eq!(
            tree.retry_detached_invalidation(&mut pools, invalidate),
            Err(TIMEOUT)
        );
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        assert_eq!(
            tree.retry_detached_invalidation(&mut pools, |gpu, address| {
                assert_eq!((gpu, address), (3, root));
                Ok(())
            }),
            Ok(())
        );
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn pending_ga10x_unset_requires_confirmation_without_a_local_directory() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        let root = tree.root_phys;
        tree.gsp_backed = true;
        let current = |_| Some((9, None));
        tree.finish_va_space_removal(status::INVALID_STATE, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());

        for unrelated in [None, Some((10, None))] {
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools, |_| unrelated, |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY),
            );
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert_eq!(tree.pages.len(), 1);
        }

        assert_eq!(tree.retry_failed_removal(
            &mut pools, current, |token| {
                assert_eq!(token, 1);
                status::INVALID_STATE
            }, |_, _, _, _| unreachable!(), |_, _| unreachable!(),
        ), Err(status::INVALID_STATE));
        assert_eq!(tree.hold, TreeHold::PendingUnset);
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);

        assert_eq!(tree.retry_failed_removal(
            &mut pools, current, |token| {
                assert_eq!(token, 1);
                status::OK
            }, |_, _, _, _| true, |_, _| unreachable!(),
        ), Err(status::BUSY_RETRY));
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);

        assert_eq!(tree.retry_failed_removal(
            &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| false, |gpu, address| {
                assert_eq!((gpu, address), (3, root));
                Ok(())
            },
        ), Ok(()));
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn successful_unset_holds_a_tree_while_an_rm_channel_uses_its_root() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        tree.root_phys = 0x8000;
        assert_eq!(tree.alloc_page(0), Some(0));

        let uses_root = |id, gpu, root, sysmem| {
            assert_eq!((id, gpu, root, sysmem), (9, 3, 0x8000, true));
            true
        };
        tree.finish_va_space_removal(status::OK, &mut pools, uses_root, |_, _| unreachable!());
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools,
                |_| unreachable!(),
                |_| unreachable!(),
                uses_root,
                |_, _| unreachable!(),
            ),
            Err(status::BUSY_RETRY),
        );
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| false, |gpu, root| {
                    assert_eq!((gpu, root), (3, 0x8000));
                    Ok(())
                },
            ),
            Ok(()),
        );
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn close_retries_pending_unset_and_keeps_backing_until_retirement_and_invalidation() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        const TOKEN: u64 = 0x100_0000_0001;
        const ROOT: u64 = 0x8000;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let index = pools.find_pool(1, PAGE_4K).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = TOKEN;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        tree.root_phys = ROOT;
        assert_eq!(tree.alloc_page(0), Some(0));
        add_reference(&mut pools, index, &mut tree);
        tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
        assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
        assert_eq!(tree.owner, KEPT_OWNER);
        pools.release_file_pools(1);

        let trees = slice::from_mut(&mut tree);
        let mut cursor = 0;
        for (id, address, sysmem, can_unset, in_use, confirmed) in [
            (10, ROOT, true, false, true, false),
            (9, ROOT + PAGE_4K, true, false, true, false),
            (9, ROOT, false, false, true, false),
            (9, ROOT, true, true, true, false),
            (9, ROOT, true, false, false, false),
            (9, ROOT, false, false, false, true),
        ] {
            let mut unsets = 0;
            let mut invalidations = 0;
            assert_eq!(
                retry_pending_tree_removals(trees, &mut pools, &mut cursor, |tree, pools| {
                    tree.retry_failed_removal(
                        pools,
                        |token| {
                            assert_eq!(token, TOKEN);
                            Some((
                                id,
                                Some(PageDir {
                                    address,
                                    entries: 512,
                                    sysmem,
                                }),
                            ))
                        },
                        |token| {
                            assert_eq!(token, TOKEN);
                            unsets += 1;
                            status::OK
                        },
                        |id, gpu, root, sysmem| {
                            assert_eq!((id, gpu, root, sysmem), (9, 3, ROOT, true));
                            in_use
                        },
                        |gpu, root| {
                            assert_eq!((gpu, root), (3, ROOT));
                            invalidations += 1;
                            confirmed.then_some(()).ok_or(TIMEOUT)
                        },
                    )
                }),
                !confirmed,
            );
            assert_eq!(unsets, usize::from(can_unset));
            assert_eq!(invalidations, usize::from(!in_use));
            assert_eq!(trees[0].active, !confirmed);
            let pool = &pools.pools.as_slice()[index];
            assert_eq!(pool.tree_refs, usize::from(!confirmed));
            assert_eq!(pool.pages.is_empty(), confirmed);
        }
        pools.pools.clear_and_free();
    }

    #[test]
    fn page_tables_fall_back_to_system_memory_without_ga10x_video_memory() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.gpu_id = 7;
        let root = unsafe { with_rmapi_lock(|| tree.alloc_page(0)) };
        assert_eq!(root, Some(0));
        let page = tree.pages.as_slice()[0];
        assert!(!page.vid() && !page.cpu.is_null());
        assert!(!tree.root_vid());
        assert_eq!(tree.pde(page.phys, page.vid()), mmu_v2::make_single_pde(page.phys, false));
        tree.destroy(&mut pools);
    }

    #[test]
    fn pending_unset_matches_the_root_aperture() {
        const TOKEN: u64 = 0x100_0000_0001;
        const ROOT: u64 = 0x8000;
        for (root_vid, sysmem, unset) in [(true, false, 1), (true, true, 0), (false, true, 1), (false, false, 0)] {
            let mut pools = SemaphorePoolTable::new();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = TOKEN;
            tree.rm_space_id = 9;
            tree.gpu_id = 3;
            tree.root_phys = ROOT;
            tree.gsp_backed = true;
            tree.hold = TreeHold::PendingUnset;
            assert_eq!(tree.alloc_page(0), Some(0));
            tree.pages.as_mut_slice()[0].vid_gen = u32::from(root_vid);
            let mut unsets = 0;
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    |_| Some((9, Some(PageDir { address: ROOT, entries: 512, sysmem }))),
                    |_| {
                        unsets += 1;
                        status::OK
                    },
                    |_, _, _, _| true,
                    |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY)
            );
            assert_eq!(unsets, unset, "root_vid {root_vid} sysmem {sysmem}");
            tree.pages.as_mut_slice()[0].vid_gen = 0;
            tree.destroy(&mut pools);
        }
    }

    #[test]
    fn confirmed_invalidation_retires_tree_during_va_space_removal() {
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let index = pools.find_pool(1, PAGE_4K).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));
        add_reference(&mut pools, index, &mut tree);

        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Ok(()));
        assert!(!tree.active);
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
        assert_eq!(
            pools.release_pool(index, &mut [], |_, _| unreachable!()),
            Ok(())
        );
        pools.pools.clear_and_free();
    }

    #[test]
    fn closing_file_retires_pending_tree_only_after_checked_invalidation() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        for confirmed_on_close in [true, false] {
            let owner = 1;
            let mut pools = SemaphorePoolTable::new();
            assert_eq!(pools.alloc(owner, PAGE_4K, PAGE_4K), status::OK);
            let index = pools.find_pool(owner, PAGE_4K).unwrap();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = owner;
            tree.gpu_id = 3;
            tree.root_phys = 0x8000;
            assert_eq!(tree.alloc_page(0), Some(0));
            add_reference(&mut pools, index, &mut tree);
            tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(TIMEOUT));

            assert_eq!(
                tree.close_owner(&mut pools, |gpu, root| {
                    assert_eq!((gpu, root), (3, 0x8000));
                    confirmed_on_close.then_some(()).ok_or(TIMEOUT)
                }),
                !confirmed_on_close
            );
            pools.release_file_pools(owner);
            assert_eq!(tree.active, !confirmed_on_close);
            if !confirmed_on_close {
                assert_eq!(tree.owner, KEPT_OWNER);
                let trees = slice::from_mut(&mut tree);
                let mut cursor = 0;
                assert!(retry_pending_invalidations(
                    trees,
                    &mut pools,
                    &mut cursor,
                    |_, _| Err(TIMEOUT)
                ));
                assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
                assert!(!pools.pools.as_slice()[index].pages.is_empty());
                assert!(!retry_pending_invalidations(
                    trees,
                    &mut pools,
                    &mut cursor,
                    |gpu, root| {
                        assert_eq!((gpu, root), (3, 0x8000));
                        Ok(())
                    }
                ));
            }
            assert!(!tree.active);
            assert!(pools.pools.as_slice()[index].pages.is_empty());
            pools.pools.clear_and_free();
        }
    }

    #[test]
    fn detached_invalidation_retries_resume_after_a_bounded_pass() {
        const BATCH: usize = PENDING_TREE_RETRY_BATCH;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let pool = pools.find_pool(1, PAGE_4K).unwrap();
        let mut trees: [_; BATCH + 2] = core::array::from_fn(|index| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.root_phys = (index as u64 + 1) * PAGE_4K;
            add_reference(&mut pools, pool, &mut tree);
            tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(status::BUSY_RETRY));
            tree
        });
        pools.release_file_pools(1);

        let mut cursor = 0;
        let mut calls = 0;
        assert!(retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, _| {
                calls += 1;
                Err(status::BUSY_RETRY)
            }
        ));
        assert_eq!(calls, BATCH);
        assert!(trees
            .iter()
            .all(|tree| tree.active && tree.hold == TreeHold::PendingInvalidation));
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, trees.len());

        calls = 0;
        assert!(retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, root| {
                let index = (BATCH + calls) % (BATCH + 2);
                assert_eq!(root, (index as u64 + 1) * PAGE_4K);
                calls += 1;
                Ok(())
            }
        ));
        assert_eq!(calls, BATCH);
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, 2);
        assert!(!pools.pools.as_slice()[pool].pages.is_empty());

        assert!(!retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, _| Ok(())
        ));
        assert!(trees.iter().all(|tree| !tree.active));
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, 0);
        assert!(pools.pools.as_slice()[pool].pages.is_empty());
        pools.pools.clear_and_free();
    }

    #[test]
    fn unregistered_va_space_retries_invalidation_when_freeing_a_pool() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        let owner = 1;
        let base = PAGE_4K;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(owner, base, PAGE_4K), status::OK);
        assert_eq!(pools.alloc(owner, 2 * base, PAGE_4K), status::OK);
        let index = pools.find_pool(owner, base).unwrap();
        let other = pools.find_pool(owner, 2 * base).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.token = 1;
        tree.gpu_id = 3;
        tree.root_phys = 0x8000;
        assert_eq!(tree.alloc_page(0), Some(0));
        for (pool, va) in [(index, base), (other, 2 * base)] {
            assert!(tree.write_pte_4k(va, 1));
            add_reference(&mut pools, pool, &mut tree);
            assert_eq!(
                tree.unmap_semaphore_pool(pool, &mut pools.pools.as_mut_slice()[pool], |_, _| Err(
                    TIMEOUT
                )),
                Err(TIMEOUT),
            );
        }
        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(TIMEOUT));
        assert_eq!(tree.token, 0);
        assert!(!takes_owner_mappings(&tree, owner));

        let trees = slice::from_mut(&mut tree);
        let failures = core::cell::Cell::new(0);
        assert_eq!(
            pools.release_pool(index, trees, |gpu_id, root| {
                assert_eq!((gpu_id, root), (3, 0x8000));
                failures.set(failures.get() + 1);
                Err(TIMEOUT)
            }),
            Err(TIMEOUT),
        );
        assert_eq!(failures.get(), 1);
        assert!(trees[0].active);
        for (pool, va) in [(index, base), (other, 2 * base)] {
            assert_eq!(pools.find_pool(owner, va), Some(pool));
            assert_eq!(pools.pools.as_slice()[pool].tree_refs, 1);
        }

        assert_eq!(pools.release_pool(index, trees, |_, _| Ok(())), Ok(()));
        assert!(!trees[0].active);
        assert!(pools.pools.as_slice()[index].pages.is_empty());
        assert_eq!(pools.find_pool(owner, 2 * base), Some(other));
        assert_eq!(pools.pools.as_slice()[other].tree_refs, 0);
        assert_eq!(
            pools.release_pool(other, trees, |_, _| unreachable!()),
            Ok(())
        );
        assert!(pools.pools.as_slice()[other].pages.is_empty());
        pools.pools.clear_and_free();
    }

    #[test]
    fn closing_pools_remain_allocated_until_their_last_tree_retires() {
        let mut trees = [(1, 1), (1, 2), (2, 2), (2, 3)].map(|(owner, gpu_id)| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.gpu_id = gpu_id;
            tree.owner = owner;
            tree.hold = TreeHold::Kept;
            assert_eq!(tree.alloc_page(0), Some(0));
            tree
        });
        let mut pools = SemaphorePoolTable::new();
        for (owner, page, mapped_trees) in [
            (1, 1, &[0usize, 1][..]),
            (2, 1, &[2][..]),
            (2, 2, &[3][..]),
            (2, 3, &[][..]),
            (1, 2, &[][..]),
        ] {
            let base = page * PAGE_4K;
            assert_eq!(pools.alloc(owner, base, PAGE_4K), status::OK);
            let index = pools.find_pool(owner, base).unwrap();
            for &tree_index in mapped_trees {
                let tree = &mut trees[tree_index];
                add_reference(&mut pools, index, tree);
                add_reference(&mut pools, index, tree);
            }
        }
        let live_pools = |pools: &SemaphorePoolTable| {
            pools
                .pools
                .iter()
                .enumerate()
                .filter_map(|(index, pool)| {
                    (!pool.pages.is_empty()).then_some((index, pool.tree_refs))
                })
                .collect::<Vec<_>>()
        };

        pools.release_file_pools(1);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1), (2, 1), (3, 0)]);
        pools.release_file_pools(2);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1), (2, 1)]);
        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 3);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1)]);

        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 2);
        assert_eq!(live_pools(&pools), [(0, 1)]);
        assert!(!trees[1].active);
        assert!(!trees[2].active);

        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 1);
        assert!(!trees[0].active);
        assert!(live_pools(&pools).is_empty());
        pools.pools.clear_and_free();
    }

    /// The GA10x kernel-side video memory allocator ([`crate::gsp_route::uvm_pt_alloc`] and its siblings) over
    /// `tables` 4 KiB tables at [`fake_vid_mem::BASE`], with the same half-area rule. Absent until
    /// [`fake_vid_mem::install`], as on a GPU that has none.
    pub(super) mod fake_vid_mem {
        use std::cell::RefCell;
        use std::vec::Vec;

        pub(crate) const BASE: u64 = 0x17_b0a0_0000;
        const WORDS: usize = 512;

        pub(crate) struct Fake {
            gpu: u32,
            pub(crate) generation: u32,
            pub(crate) used: Vec<bool>,
            pub(crate) words: Vec<u64>,
            pub(crate) frees: Vec<u64>,
            pub(crate) fail_writes: bool,
            pub(crate) fail_scalar_write_from: Option<usize>,
            pub(crate) fail_nth_scalar_write: Option<usize>,
            /// Scalar writes to the table at this FB address fail.
            pub(crate) fail_scalar_write_table: Option<u64>,
            /// This batch write (counted from 1 in `batch_writes`) stores nothing and fails.
            pub(crate) fail_on_batch_write: Option<usize>,
            pub(crate) fail_batch_write_len: Option<usize>,
            /// Entries a batch refused by `fail_batch_write_len` stores before it fails.
            pub(crate) fail_batch_write_prefix: usize,
            pub(crate) fail_nth_batch_zero: Option<usize>,
            pub(crate) fail_reads: bool,
            /// This read (counted from 1 in `reads`) fails.
            pub(crate) fail_on_read: Option<usize>,
            /// Reads from this one on (counted in `reads`) fail.
            pub(crate) fail_reads_from: Option<usize>,
            /// Reads of the entry at this FB address fail.
            pub(crate) fail_read_at: Option<u64>,
            pub(crate) scalar_writes: usize,
            pub(crate) batch_writes: usize,
            pub(crate) batch_zeros: usize,
            pub(crate) reads: usize,
        }

        std::thread_local! {
            static FAKE: RefCell<Option<Fake>> = const { RefCell::new(None) };
        }

        /// The allocator; removed when dropped.
        pub(crate) struct Installed;

        impl Drop for Installed {
            fn drop(&mut self) {
                FAKE.with(|fake| *fake.borrow_mut() = None);
            }
        }

        pub(crate) fn install(gpu: u32, generation: u32, tables: usize) -> Installed {
            let fake = Fake {
                gpu,
                generation,
                used: std::vec![false; tables],
                words: std::vec![0; tables * WORDS],
                frees: Vec::new(),
                fail_writes: false,
                fail_scalar_write_from: None,
                fail_nth_scalar_write: None,
                fail_scalar_write_table: None,
                fail_on_batch_write: None,
                fail_batch_write_len: None,
                fail_batch_write_prefix: 0,
                fail_nth_batch_zero: None,
                fail_reads: false,
                fail_on_read: None,
                fail_reads_from: None,
                fail_read_at: None,
                scalar_writes: 0,
                batch_writes: 0,
                batch_zeros: 0,
                reads: 0,
            };
            FAKE.with(|slot| *slot.borrow_mut() = Some(fake));
            Installed
        }

        pub(crate) fn with<T>(f: impl FnOnce(&mut Fake) -> T) -> T {
            FAKE.with(|fake| f(fake.borrow_mut().as_mut().unwrap()))
        }

        /// The entry at FB address `pa`.
        pub(crate) fn rd64(pa: u64) -> u64 {
            with(|fake| fake.words[((pa - BASE) / 8) as usize])
        }

        fn on<T>(gpu: u32, f: impl FnOnce(&mut Fake) -> Option<T>) -> Option<T> {
            FAKE.with(|fake| fake.borrow_mut().as_mut().filter(|fake| fake.gpu == gpu).and_then(f))
        }

        /// The BAR1 window of a tree: it reaches whatever fake memory is installed for `gpu` now, as the real one
        /// would reach a new allocator's pages after a re-init.
        #[derive(Clone, Copy)]
        pub(crate) struct PtWindow {
            gpu: u32,
        }

        pub(crate) fn uvm_pt_alloc(gpu: u32, option_sys: bool) -> Option<(u64, u32, PtWindow)> {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| {
                let used = fake.used.iter().filter(|&&used| used).count() as u64 * 0x1000;
                let area = fake.used.len() as u64 * 0x1000;
                if !nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem(option_sys, true, used, area) {
                    return None;
                }
                let index = fake.used.iter().position(|&used| !used)?;
                fake.used[index] = true;
                fake.words[index * WORDS..][..WORDS].fill(0);
                Some((BASE + index as u64 * 0x1000, fake.generation, PtWindow { gpu }))
            })
        }

        pub(crate) fn uvm_pt_generation(gpu: u32) -> Option<u32> {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| Some(fake.generation))
        }

        pub(crate) fn uvm_pt_free(gpu: u32, pa: u64) {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| {
                fake.used[((pa - BASE) >> 12) as usize] = false;
                fake.frees.push(pa);
                Some(())
            });
        }

        pub(crate) fn uvm_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
            on(window.gpu, |fake| {
                let idx = fake.scalar_writes;
                fake.scalar_writes += 1;
                if fake.fail_writes
                    || fake.fail_scalar_write_from.is_some_and(|from| idx >= from)
                    || fake.fail_nth_scalar_write == Some(idx)
                    || fake.fail_scalar_write_table == Some(pa & !0xfff)
                {
                    return None;
                }
                let word = usize::try_from(pa.checked_sub(BASE)? / 8)
                    .ok()
                    .filter(|&word| word < fake.words.len())?;
                fake.words[word] = v;
                Some(())
            })
            .is_some()
        }

        fn batch_slice_mut(fake: &mut Fake, pa: u64, count: usize) -> Option<&mut [u64]> {
            let off = pa.checked_sub(BASE)?;
            if (off & 7) != 0 {
                return None;
            }
            let start = usize::try_from(off / 8).ok()?;
            let end = start.checked_add(count)?;
            if end > fake.words.len() || fake.fail_writes {
                return None;
            }
            Some(&mut fake.words[start..end])
        }

        pub(crate) fn uvm_pt_wr64_batch(window: &PtWindow, pa: u64, vals: &[u64]) -> bool {
            if vals.is_empty() {
                return true;
            }
            on(window.gpu, |fake| {
                fake.batch_writes += 1;
                if fake.fail_on_batch_write == Some(fake.batch_writes) {
                    return None;
                }
                if fake.fail_batch_write_len == Some(vals.len()) {
                    let landed = &vals[..fake.fail_batch_write_prefix.min(vals.len())];
                    batch_slice_mut(fake, pa, landed.len())?.copy_from_slice(landed);
                    return None;
                }
                batch_slice_mut(fake, pa, vals.len())?.copy_from_slice(vals);
                Some(())
            })
            .is_some()
        }

        pub(crate) fn uvm_pt_zero64_batch(window: &PtWindow, pa: u64, count: u32) -> bool {
            if count == 0 {
                return true;
            }
            on(window.gpu, |fake| {
                let idx = fake.batch_zeros;
                fake.batch_zeros += 1;
                if fake.fail_nth_batch_zero == Some(idx) {
                    return None;
                }
                batch_slice_mut(fake, pa, count as usize)?.fill(0);
                Some(())
            })
            .is_some()
        }

        /// [`super::super::vid_pt_rd64`]: the word [`uvm_pt_wr64`] stored, or `None` when one of the `fail_*read*`
        /// fields of [`Fake`] asks for it or `pa` is not a word of this allocator. `None` is not a zero word.
        pub(crate) fn uvm_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
            on(window.gpu, |fake| {
                let idx = fake.reads;
                fake.reads += 1;
                if fake.fail_reads
                    || fake.fail_on_read == Some(fake.reads)
                    || fake.fail_reads_from.is_some_and(|from| idx >= from)
                    || fake.fail_read_at == Some(pa)
                {
                    return None;
                }
                let word = usize::try_from(pa.checked_sub(BASE)? / 8)
                    .ok()
                    .filter(|&word| word < fake.words.len())?;
                Some(fake.words[word])
            })
        }
    }

    /// `f` as an entry that holds the RM API node's lock.
    fn locked<R>(f: impl FnOnce() -> R) -> R {
        // SAFETY: `RMAPI_LOCK_HELD` is only read and written by the test itself: `tools/test_kernel_unit.sh` runs the
        // kernel tests on one thread, and `fake_vid_mem` is thread-local.
        unsafe { with_rmapi_lock(f) }
    }

    /// A tree of `gpu` with its root made under the RM API lock.
    fn tree_with_root(gpu: u32) -> SysmemPageTree {
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = 1;
        tree.gpu_id = gpu;
        assert_eq!(unsafe { with_rmapi_lock(|| tree.alloc_page(0)) }, Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        tree
    }

    /// The PDE under `slot` of directory `parent` (a PD0 slot keeps it in its upper 8 bytes).
    fn pde_of(tree: &SysmemPageTree, parent: usize, slot: usize) -> u64 {
        let page = tree.pages.as_slice()[parent];
        let offset = if page.level == 3 { slot * 16 + 8 } else { slot * 8 };
        if page.vid() {
            fake_vid_mem::rd64(page.phys + offset as u64)
        } else {
            unsafe { *page.cpu.cast::<u64>().add(offset / 8) }
        }
    }

    #[test]
    fn video_memory_page_tables_fall_back_to_system_memory_at_half_the_area() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        let mapped = unsafe {
            with_rmapi_lock(|| tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(mapped);
        // Root and the next three tables fill half the area; the PTE table is the fallback.
        let vid: std::vec::Vec<bool> = tree.pages.iter().map(PtPage::vid).collect();
        assert_eq!(vid, [true, true, true, true, false]);
        let mut links = 0;
        for parent in 0..tree.pages.len() {
            for (slot, &child) in tree.children(parent).iter().enumerate().filter(|(_, child)| **child != 0) {
                let child = tree.pages.as_slice()[child as usize];
                let pde = pde_of(&tree, parent, slot);
                let aperture = if child.vid() {
                    mmu_v2::PDE_APERTURE_VIDEO_MEMORY
                } else {
                    mmu_v2::PDE_APERTURE_SYSTEM_COHERENT_MEMORY
                };
                assert_eq!(pde & (3 << 1), aperture, "parent {parent} slot {slot}");
                assert_eq!(pde, mmu_v2::make_single_pde(child.phys, child.vid()));
                links += 1;
            }
        }
        assert_eq!(links, 4);
        let tables: std::vec::Vec<u64> = tree.pages.iter().filter(|page| page.vid()).map(|page| page.phys).collect();
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| {
            assert_eq!(fake.frees, tables);
            assert!(fake.used.iter().all(|&used| !used));
        });
    }

    #[test]
    fn vidmem_write64_and_zero64_batch_match_scalar_and_hoist_checks() {
        const GPU: u32 = 17;
        let _fake = fake_vid_mem::install(GPU, 3, 4);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let base = tree.pages.as_slice()[0].phys;
        let vals = [0x1111_0001u64, 0x2222_0002, 0x3333_0003, 0x4444_0004];

        // Empty batch/zero is a no-op with zero window calls.
        assert!(tree.write64_batch(0, 0, &[]));
        assert!(tree.zero64_batch(0, 0, 0));
        fake_vid_mem::with(|f| {
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 0, 0));
        });

        // Batch write dispatches once, matches scalar results, and never loops per entry.
        assert!(locked(|| tree.write64_batch(0, 16, &vals)));
        for (i, &want) in vals.iter().enumerate() {
            assert_eq!(fake_vid_mem::rd64(base + 16 + i as u64 * 8), want);
        }
        fake_vid_mem::with(|f| {
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 1, 0));
        });

        // Batch zero dispatches once and clears only the targeted slice.
        assert!(locked(|| tree.zero64_batch(0, 24, 2)));
        assert_eq!(fake_vid_mem::rd64(base + 16), vals[0]);
        assert_eq!(fake_vid_mem::rd64(base + 24), 0);
        assert_eq!(fake_vid_mem::rd64(base + 32), 0);
        assert_eq!(fake_vid_mem::rd64(base + 40), vals[3]);
        fake_vid_mem::with(|f| {
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 1, 1));
        });

        // Exact end-of-page boundary succeeds in one dispatch.
        assert!(locked(|| tree.write64_batch(0, 0x1000 - 16, &vals[..2])));
        assert_eq!(fake_vid_mem::rd64(base + 0x1000 - 16), vals[0]);
        assert_eq!(fake_vid_mem::rd64(base + 0x1000 - 8), vals[1]);
        fake_vid_mem::with(|f| {
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 2, 1));
        });

        // Unaligned, partially out-of-bounds, and stale-generation batches are rejected
        // all-or-nothing without mutating the in-bounds tail entries.
        assert!(!locked(|| tree.write64_batch(0, 12, &vals)));
        assert!(!locked(|| tree.write64_batch(0, 0x1000 - 16, &vals)));
        assert!(!locked(|| tree.zero64_batch(0, 0x1000 - 8, 2)));
        assert_eq!(fake_vid_mem::rd64(base + 0x1000 - 16), vals[0]);
        assert_eq!(fake_vid_mem::rd64(base + 0x1000 - 8), vals[1]);
        fake_vid_mem::with(|f| f.generation = 4);
        assert!(!locked(|| tree.write64_batch(0, 16, &vals)));
        assert!(!locked(|| tree.zero64_batch(0, 16, 1)));
        assert_eq!(fake_vid_mem::rd64(base + 16), vals[0]);
        assert_eq!(fake_vid_mem::rd64(base + 40), vals[3]);
        fake_vid_mem::with(|f| {
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 2, 1));
        });

        // Matching generation with write failure returns false cleanly.
        fake_vid_mem::with(|f| {
            f.generation = 3;
            f.fail_writes = true;
        });
        assert!(!locked(|| tree.write64_batch(0, 16, &vals)));
        assert!(!locked(|| tree.zero64_batch(0, 16, 1)));
        fake_vid_mem::with(|f| {
            f.fail_writes = false;
            assert_eq!((f.scalar_writes, f.batch_writes, f.batch_zeros), (0, 3, 2));
        });

        locked(|| tree.destroy(&mut pools));
    }

    #[test]
    fn sysmem_write64_and_zero64_batch_enforce_bounds_without_partial_writes() {
        const GPU: u32 = 18;
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(!tree.root_vid(), "expected sysmem page-table page");

        let vals = [0xaaaa_0001u64, 0xbbbb_0002, 0xcccc_0003, 0xdddd_0004];
        let alt = [0x9999_0001u64, 0x8888_0002, 0x7777_0003, 0x6666_0004];

        // Empty operations succeed and leave entries untouched.
        assert!(tree.write64_batch(0, 0, &[]));
        assert!(tree.zero64_batch(0, 0, 0));
        assert_eq!(tree.read64(0, 0), Some(0));

        // Exact end-of-page write and zero succeed.
        assert!(tree.write64_batch(0, 0x1000 - 16, &vals[..2]));
        assert_eq!(tree.read64(0, 0x1000 - 16), Some(vals[0]));
        assert_eq!(tree.read64(0, 0x1000 - 8), Some(vals[1]));
        assert!(tree.zero64_batch(0, 0x1000 - 8, 1));
        assert_eq!(tree.read64(0, 0x1000 - 16), Some(vals[0]));
        assert_eq!(tree.read64(0, 0x1000 - 8), Some(0));

        // Populate interior + tail sentinels so any partial write is immediately visible.
        assert!(tree.write64_batch(0, 16, &vals));
        assert!(tree.write64_batch(0, 0x1000 - 16, &vals[..2]));

        // Unaligned offsets are rejected without touching surrounding entries.
        assert!(!tree.write64_batch(0, 12, &alt));
        assert!(!tree.zero64_batch(0, 20, 2));
        for (i, &want) in vals.iter().enumerate() {
            assert_eq!(tree.read64(0, 16 + i as u32 * 8), Some(want));
        }

        // Partially out-of-bounds batches are rejected without mutating in-bounds tail entries.
        assert!(!tree.write64_batch(0, 0x1000 - 16, &alt));
        assert!(!tree.zero64_batch(0, 0x1000 - 8, 2));
        assert_eq!(tree.read64(0, 0x1000 - 16), Some(vals[0]));
        assert_eq!(tree.read64(0, 0x1000 - 8), Some(vals[1]));

        // Overflowing zero counts (count * 8 or offset + count * 8 overflow) are rejected cleanly.
        assert!(!tree.zero64_batch(0, 16, u32::MAX));
        assert!(!tree.zero64_batch(0, 16, (u32::MAX / 8) + 1));
        assert!(!tree.zero64_batch(0, 0x1000 - 8, 0x2000_0000));
        assert_eq!(tree.read64(0, 16), Some(vals[0]));
        assert_eq!(tree.read64(0, 0x1000 - 8), Some(vals[1]));

        // Invalid page index is rejected cleanly.
        assert!(!tree.write64_batch(99, 0, &vals));
        assert!(!tree.zero64_batch(99, 0, 1));

        // SAFETY: Single-threaded unit test owning `tree` and `pools` exclusively.
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    const SENTINEL: u64 = 0x5e47_1e1a_5e47_1e1a;

    #[test]
    fn tables_lost_with_the_allocator_are_not_written_into_its_successor() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        const VA2: u64 = VA + (1 << 38);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = {
            let _vid = fake_vid_mem::install(GPU, 1, 16);
            let mut tree = tree_with_root(GPU);
            let mapped = unsafe {
                with_rmapi_lock(|| tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
            };
            assert!(mapped && tree.pages.iter().all(PtPage::vid));
            // An `.mmap` mapping: its new tables are in system memory, under the video memory ones.
            assert!(tree.map_page_4k(VA2, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
            // GA10x `end`, under the node lock and then the UVM lock, before `mem.fini`.
            unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut tree), GPU)) };
            tree
        };
        // Resume: a new allocator hands the same pages to someone else.
        let _vid = fake_vid_mem::install(GPU, 2, 16);
        fake_vid_mem::with(|fake| fake.words.fill(SENTINEL));
        let map = |tree: &mut SysmemPageTree, va| tree.map_page_4k(va, 0x1234_6000, false, Protection::ReadWriteAtomic, false);
        assert!(!map(&mut tree, VA + PAGE_4K));
        // Its tables are all there in system memory, but the GPU walks a lost root.
        assert!(!map(&mut tree, VA2 + PAGE_4K));
        assert!(tree.write_pte_2m(VA2 + PAGE_2M, 1) == HugeMapResult::NoMemory(0));
        assert!(!unsafe { with_rmapi_lock(|| map(&mut tree, VA + 2 * PAGE_4K)) });
        tree.unmap_page_4k(VA);
        tree.unmap_range(VA, PAGE_2M);
        unsafe { with_rmapi_lock(|| tree.unmap_page_4k(VA)) };
        assert!(!tree.write64(0, 0, 0));
        fake_vid_mem::with(|fake| assert!(fake.words.iter().all(|&word| word == SENTINEL)));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| {
            assert!(fake.frees.is_empty());
            assert!(fake.words.iter().all(|&word| word == SENTINEL));
        });
    }

    /// A worker resolving a pageable page of a tree that loses its video memory: the loss drops the page's deferred
    /// entry, so the completion finds no `Resolving` entry and writes nothing (`hmm_page_tree`). A newer tree that
    /// gets the same root key afterwards keeps its own deferred page when the lost tree is destroyed.
    #[test]
    fn a_tree_losing_its_video_memory_drops_its_deferred_pages_and_its_destroy_leaves_the_key_alone() {
        use nv_rs_core::uvm::hmm_faults::{PageKey, State};
        const GPU: u32 = 0x3d;
        let mut pools = SemaphorePoolTable::new();
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut tree = tree_with_root(GPU);
        assert!(unsafe {
            with_rmapi_lock(|| tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        });
        let key = PageKey { gpu: GPU, va_space: tree.va_space_key(), page: 0x7f00_0000_0000 };
        let resolving = |key: PageKey| {
            // SAFETY: test only; the deferred pages of this GPU id are this test's own.
            let deferred = unsafe { &mut *ptr::addr_of_mut!(HMM_DEFERRED) };
            let _ = deferred.on_fault(key, false);
            while let Some((k, _)) = deferred.next_queued() {
                if k == key {
                    break;
                }
            }
            assert_eq!(deferred.state(&key), Some(State::Resolving));
        };
        // SAFETY: test only, as above.
        let state = |key: &PageKey| unsafe { (*ptr::addr_of!(HMM_DEFERRED)).state(key) };
        resolving(key);
        unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut tree), GPU)) };
        assert!(tree.vid_lost);
        assert_eq!(state(&key), None, "the completion must find no entry to write for");
        // a newer tree with the same root key has a page resolving
        resolving(key);
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        assert_eq!(state(&key), Some(State::Resolving), "the lost tree's destroy must not drop the newer tree's page");
        // SAFETY: test only, as above.
        unsafe { (*ptr::addr_of_mut!(HMM_DEFERRED)).forget_va_space(GPU, key.va_space) };
    }

    /// The review's scenario end to end: a completion resolving a page of a tree pauses, the tree loses its video
    /// memory, a successor tree gets the same root (a new allocator hands out the same pages), and the old completion
    /// then runs. It finds no `Resolving` entry, so it writes nothing: the successor's tables are unchanged.
    #[test]
    fn an_old_completion_after_video_memory_loss_does_not_write_into_a_successor_with_the_same_root() {
        use nv_rs_core::uvm::hmm_faults::{PageKey, State};
        const GPU: u32 = 0x3e;
        const PAGE: u64 = 0x7f00_0000_0000;
        let mut pools = SemaphorePoolTable::new();
        let mut old = {
            let _vid = fake_vid_mem::install(GPU, 1, 16);
            let mut old = tree_with_root(GPU);
            assert!(unsafe {
                with_rmapi_lock(|| old.map_page_4k(PAGE, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
            });
            // the worker took the page and paused (dropped the UVM lock to resolve it)
            // SAFETY: test only; the deferred pages of this GPU id are this test's own.
            let deferred = unsafe { &mut *ptr::addr_of_mut!(HMM_DEFERRED) };
            let key = PageKey { gpu: GPU, va_space: old.va_space_key(), page: PAGE };
            let _ = deferred.on_fault(key, true);
            while deferred.next_queued().is_some_and(|(k, _)| k != key) {}
            assert_eq!(deferred.state(&key), Some(State::Resolving));
            unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut old), GPU)) };
            old
        };
        // a new allocator hands the same pages to a successor tree: same root, same key
        let _vid = fake_vid_mem::install(GPU, 2, 16);
        let mut successor = tree_with_root(GPU);
        let key = successor.va_space_key();
        assert_eq!(key, old.va_space_key(), "the successor reuses the lost tree's root");
        assert!(unsafe {
            with_rmapi_lock(|| successor.map_page_4k(PAGE, 0x2468_a000, false, Protection::ReadWriteAtomic, false))
        });
        // SAFETY: test only; the trees are this test's own and the table is empty around it.
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        assert!(trees.is_empty());
        assert_eq!(trees.push(successor), Some(0));
        let before = fake_vid_mem::with(|fake| fake.words.clone());
        // what stops it: the loss dropped the old page's entry, so no `Resolving` entry is left under the shared key
        // (`hmm_page_tree`'s first check; the host fixture's tree owner would also fail the later file check)
        let old_key = PageKey { gpu: GPU, va_space: key, page: PAGE };
        // SAFETY: test only, as above.
        assert_eq!(unsafe { (*ptr::addr_of!(HMM_DEFERRED)).state(&old_key) }, None);
        // the old completion: a writable page at another address than the successor mapped
        let res = unsafe { nv_rs_uvm_hmm_resolved(GPU, key, PAGE, true, 0x1357_9000, false, true, false, ptr::null_mut()) };
        assert_eq!(res, HMM_NOT_MAPPED);
        fake_vid_mem::with(|fake| assert!(fake.words == before, "the successor's tables must be unchanged"));
        unsafe { with_rmapi_lock(|| trees.as_mut_slice()[0].destroy(&mut pools)) };
        trees.clear_and_free();
        unsafe { with_rmapi_lock(|| old.destroy(&mut pools)) };
    }

    #[test]
    fn write_to_a_table_of_an_earlier_allocator_is_refused_under_the_lock() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        fake_vid_mem::with(|fake| {
            fake.generation = 2;
            fake.words.fill(SENTINEL);
        });
        assert!(!unsafe { with_rmapi_lock(|| tree.write64(0, 0, 0)) });
        // A table from the new allocator moves the tree's area on; the root stays refused without the lock too.
        let mapped = unsafe {
            with_rmapi_lock(|| tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(!mapped && tree.vid.is_some_and(|area| area.generation == 2));
        assert!(!tree.write64(0, 0, 0));
        fake_vid_mem::with(|fake| assert!(fake.words[..512].iter().all(|&word| word == SENTINEL)));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[test]
    fn mmap_path_maps_under_a_video_memory_root_without_the_rmapi_lock() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        // `.mmap` holds only the UVM lock: the fake asserts if GA10x allocator state is read.
        assert!(tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        let vid: std::vec::Vec<bool> = tree.pages.iter().map(PtPage::vid).collect();
        assert_eq!(vid, [true, false, false, false, false]);
        let (i3, ..) = tree.indices(VA);
        let child = tree.pages.as_slice()[tree.find_child(0, i3).unwrap()];
        assert_eq!(pde_of(&tree, 0, usize::from(i3)), mmu_v2::make_single_pde(child.phys, false));
        assert_ne!(read_pte(&tree, VA), 0);
        // `vm_ops->close`
        tree.unmap_range(VA, PAGE_4K);
        assert_eq!(read_pte(&tree, VA), 0);
        let root = tree.root_phys;
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [root]));
    }

    #[test]
    fn video_memory_page_table_of_an_earlier_allocator_is_left_not_freed() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        // The GPU's allocator was torn down and made again: the table is not its.
        fake_vid_mem::with(|fake| {
            fake.generation = 2;
            fake.used.fill(false);
        });
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty()));
    }

    #[test]
    fn video_memory_page_table_is_not_freed_without_the_rmapi_lock() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        tree.destroy(&mut pools);
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty() && fake.used[0]));
    }

    #[test]
    fn dropped_video_memory_page_table_write_fails_the_mapping() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let failures = PT_WRITE_FAILURES.load(core::sync::atomic::Ordering::Relaxed);
        assert!(!tree.write64(0, 0x1000, 1));
        assert!(!tree.write64(9, 0, 1));
        fake_vid_mem::with(|fake| fake.fail_writes = true);
        let map = |tree: &mut SysmemPageTree| unsafe {
            with_rmapi_lock(|| tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(!map(&mut tree));
        assert!(PT_WRITE_FAILURES.load(core::sync::atomic::Ordering::Relaxed) >= failures + 3);
        // The table whose PDE did not land is unlinked, so the next walk links one again.
        assert!(tree.children(0).iter().all(|&child| child == 0));
        fake_vid_mem::with(|fake| fake.fail_writes = false);
        assert!(map(&mut tree));
        let (i3, ..) = tree.indices(VA);
        let child = tree.find_child(0, i3).unwrap();
        let child_phys = tree.pages.as_slice()[child].phys;
        assert_eq!(pde_of(&tree, 0, usize::from(i3)), mmu_v2::make_single_pde(child_phys, true));
        // Every table is there and in video memory: only the PTE write is left to fail.
        assert!(tree.pages.iter().all(PtPage::vid));
        fake_vid_mem::with(|fake| fake.fail_writes = true);
        assert!(!map(&mut tree));
        fake_vid_mem::with(|fake| fake.fail_writes = false);
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[cfg(feature = "host")]
    #[test]
    fn video_memory_root_another_handle_of_the_space_holds_is_not_freed() {
        use nv_rs_abi::{CardInfo, Wire};
        use nv_rs_core::rmapi::{
            channel::NoEngine,
            gpu::{Bound, GpuFacts},
            memory::NoOs,
            server::{Caller, ObjectRef, Objects, Scope},
            system::Gpu,
            vaspace::FLAG_EXTERNALLY_OWNED,
        };
        const GPU: u32 = 0x0300;
        let (client, dev, vas, alias) = (1u32, 2u32, 3u32, 4u32);
        let _engines = crate::rmapi_node::lock_test_engine_pool();
        let rm = crate::rmapi_node::test_rmapi_node();
        let space_id = {
            let node = unsafe { &mut *rm.node };
            let mut card = CardInfo::decode(&[0; CardInfo::SIZE]).unwrap();
            card.gpu_id = GPU;
            let facts = Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0));
            node.gpus.add(Gpu { card, extra: 0, excluded: false, attached: None, facts, opens: 0 }).unwrap();
            node.gpus.open(0).unwrap();
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut NoOs,
                engine: &mut NoEngine,
                nested: &mut [],
            };
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let scope = Scope { caller: &caller, owner_of: &|_| Some(1), isolation_of: &|_| Some(1), internal: &|_, _| None };
            let mut construct = |parent, handle, class, params: &mut [u8]| {
                let object = ObjectRef { client, handle, parent, class, internal_class: class };
                let resource = nv_rs_core::resources::lookup(class).unwrap();
                assert_eq!(bound.construct(&object, resource, params, &scope), status::OK);
            };
            construct(client, dev, 0x80, &mut [0; 0x38]);
            let mut params = [0; 0x38];
            params[4..8].copy_from_slice(&FLAG_EXTERNALLY_OWNED.to_le_bytes());
            construct(dev, vas, 0x90f1, &mut params);
            assert_eq!(node.classes.dup_space(client, vas, client, alias), status::OK);
            node.classes.space_id_of(client, vas)
        };
        assert_ne!(space_id, 0);

        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        tree.rm_space_id = space_id;
        assert!(tree.root_vid());
        let root = PageDir { address: tree.root_phys, entries: 512, sysmem: false };
        let set = |dir| unsafe { (*rm.node).classes.set_page_directory(client, alias, dir) };
        assert_eq!(set(Some(root)), status::OK);

        unsafe {
            with_rmapi_lock(|| tree.finish_va_space_removal(status::OK, &mut pools, rm_root_in_use, |_, _| Ok(())))
        };
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        let retry = |tree: &mut SysmemPageTree, pools: &mut SemaphorePoolTable| unsafe {
            with_rmapi_lock(|| {
                tree.retry_failed_removal(pools, |_| unreachable!(), |_| unreachable!(), rm_root_in_use, |gpu, address| {
                    assert_eq!((gpu, address), (GPU, root.address));
                    Ok(())
                })
            })
        };
        assert_eq!(retry(&mut tree, &mut pools), Err(status::BUSY_RETRY));
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty()));

        assert_eq!(set(None), status::OK);
        assert_eq!(retry(&mut tree, &mut pools), Ok(()));
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [root.address]));
    }

    #[test]
    fn a_video_table_the_tree_could_not_keep_leaves_it_without_video_memory() {
        const GPU: u32 = 7;
        let mut pools = SemaphorePoolTable::new();
        // Made with no allocator: every table in system memory.
        let mut tree = tree_with_root(GPU);
        while tree.pages.len() < tree.pages.cap() {
            assert!(tree.alloc_page(4).is_some());
        }
        assert!(tree.vid.is_none());
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(unsafe { with_rmapi_lock(|| tree.alloc_page(4)) }, None);
        }
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [fake_vid_mem::BASE]));
        assert!(tree.vid.is_none());
        unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut tree), GPU)) };
        assert!(!tree.vid_lost);
        assert!(tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[test]
    fn a_tree_that_lost_its_video_memory_is_left_out_of_owner_wide_mappings() {
        const GPU: u32 = 7;
        let mut pools = SemaphorePoolTable::new();
        let mut trees = {
            let _vid = fake_vid_mem::install(GPU, 1, 8);
            [tree_with_root(GPU), tree_with_root(GPU + 1)]
        };
        unsafe { with_rmapi_lock(|| lose_vid_area(&mut trees, GPU)) };
        assert!(trees[0].vid_lost && !trees[1].vid_lost);
        assert!(!takes_owner_mappings(&trees[0], 1));
        assert!(takes_owner_mappings(&trees[1], 1));
        // A request for the lost tree itself still fails.
        assert!(!trees[0].map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        for tree in &mut trees {
            unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        }
    }

    // `Some(true)`: [`Pde0Slot::invalidate`] completes without a GPU. `None`: the real flush.
    std::thread_local! {
        pub(super) static SPLIT_TLB_OK: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
    }

    struct SplitTlbOk;
    impl Drop for SplitTlbOk {
        fn drop(&mut self) {
            SPLIT_TLB_OK.with(|ok| ok.set(None));
        }
    }

    /// Host stand-in for two completed split invalidates. Dropped at the end of the test.
    fn allow_split_tlb() -> SplitTlbOk {
        SPLIT_TLB_OK.with(|ok| ok.set(Some(true)));
        SplitTlbOk
    }

    fn pte_2m(phys: u64) -> u64 {
        mmu_v2::make_pte_4k_kind(phys, false, Protection::ReadWriteAtomic, false, mmu_v2::PTE_KIND_PITCH)
    }

    /// Word `index` of table `table`. Video-memory tables are read from [`fake_vid_mem`], not through `read64`.
    fn table_word(tree: &SysmemPageTree, table: usize, index: u16) -> u64 {
        let page = tree.pages.as_slice()[table];
        let offset = u32::from(index) * 8;
        if page.vid() {
            fake_vid_mem::rd64(page.phys + u64::from(offset))
        } else {
            unsafe { *page.cpu.cast::<u64>().add(usize::from(index)) }
        }
    }

    /// A video-memory tree whose PDE0 holds a valid 2 MiB PTE at `va` (2 MiB aligned).
    fn tree_with_vid_2m(gpu: u32, va: u64, pte: u64) -> (SysmemPageTree, SemaphorePoolTable) {
        let mut tree = tree_with_root(gpu);
        assert_eq!(unsafe { with_rmapi_lock(|| tree.write_pte_2m(va, pte)) }, HugeMapResult::Mapped);
        let p0 = tree.find_dir0(va).unwrap();
        let page = tree.pages.as_slice()[p0];
        assert!(page.vid() && page.cpu.is_null(), "PDE0 is not a video-memory table");
        let slot = tree.indices(va).3;
        assert_eq!(fake_vid_mem::rd64(page.phys + u64::from(slot) * 16), pte);
        (tree, SemaphorePoolTable::new())
    }

    /// Map a 2 MiB page in video memory, then write one 4 KiB PTE inside it. The other 511 entries keep the
    /// original pages. Fails while `read64` returns 0 for a null `cpu`: that write takes the empty-entry path
    /// and drops the other pages.
    #[test]
    fn video_pde0_write_4k_splits_and_keeps_the_other_pages() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let _tlb = allow_split_tlb();
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let new_pte = pte_2m(0x99_0000);
        let result = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let result = pde0_split::write_4k(&mut entry, 7, new_pte);
                assert!(entry.landed);
                result
            })
        };
        assert_eq!(result, Write4k::Split);
        let table = tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).unwrap();
        for i in 0..512u16 {
            let want = if i == 7 { new_pte } else { mmu_v2::split_2m_pte(pte, usize::from(i)) };
            assert_eq!(table_word(&tree, table, i), want, "page {i}");
        }
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// Map a 2 MiB page, unmap one 4 KiB page inside it, then split by writing a different page. The unmapped
    /// page is the only inherited page cleared. Fails while `read64` returns 0: the unmap is `NotMapped` and
    /// the later write does not keep the other pages.
    #[test]
    fn video_pde0_unmap_4k_is_cleared_by_the_split() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let _tlb = allow_split_tlb();
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let unmapped = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                pde0_split::unmap_4k(&mut entry, 7)
            })
        };
        assert_eq!(unmapped, pde0_split::Unmap4k::Recorded);
        assert!(tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).is_none());
        let new_pte = pte_2m(0x99_0000);
        let result = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let result = pde0_split::write_4k(&mut entry, 3, new_pte);
                assert!(entry.landed);
                result
            })
        };
        assert_eq!(result, Write4k::Split);
        let table = tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).unwrap();
        for i in 0..512u16 {
            let want = match i {
                3 => new_pte,
                7 => 0,
                _ => mmu_v2::split_2m_pte(pte, usize::from(i)),
            };
            assert_eq!(table_word(&tree, table, i), want, "page {i}");
        }
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// A video read that fails is not an empty PDE0. `write_4k` and `unmap_4k` return an error and leave the
    /// 2 MiB PTE where it was.
    #[test]
    fn video_pde0_unreadable_refuses_write_4k_and_unmap_4k() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let before = fake_vid_mem::with(|fake| fake.words.clone());
        let pages = tree.pages.len();
        fake_vid_mem::with(|fake| fake.fail_reads = true);
        let (wrote, unmapped) = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let wrote = pde0_split::write_4k(&mut entry, 7, pte_2m(0x99_0000));
                let unmapped = pde0_split::unmap_4k(&mut entry, 7);
                (wrote, unmapped)
            })
        };
        assert_eq!(wrote, Write4k::Unreadable);
        assert_eq!(unmapped, pde0_split::Unmap4k::Unreadable);
        assert_eq!(tree.pages.len(), pages);
        fake_vid_mem::with(|fake| assert_eq!(fake.words, before));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// An unmap under a 2 MiB PTE reports a page it could not unmap: the entry cannot be read, or its clear did not
    /// land. Clearing the whole window, because it cannot be split, is a success.
    #[test]
    fn video_pde0_unmap_reports_a_page_it_leaves_mapped() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let _tlb = allow_split_tlb();
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let p0 = tree.find_dir0(VA).unwrap();
        let entry = tree.pages.as_slice()[p0].phys + u64::from(tree.indices(VA).3) * 16;
        locked(|| {
            // One page, a 64 KiB chunk and a few pages of the window, with no read or only the first one working.
            for good_reads in 0..2 {
                fake_vid_mem::with(|fake| fake.fail_reads_from = Some(fake.reads + good_reads));
                assert!(good_reads != 0 || !tree.unmap_page_4k(VA));
                assert!(!tree.unmap_range(VA + 3 * PAGE_4K, 5 * PAGE_4K), "{good_reads}");
                fake_vid_mem::with(|fake| fake.fail_reads_from = Some(fake.reads + good_reads));
                assert!(!tree.unmap_range(VA + PAGE_64K, PAGE_64K), "{good_reads}");
                fake_vid_mem::with(|fake| fake.fail_reads_from = None);
                assert_eq!(fake_vid_mem::rd64(entry), pte);
            }
            fake_vid_mem::with(|fake| fake.fail_nth_batch_zero = Some(fake.batch_zeros));
            assert!(!tree.unmap_page_4k_in(VA, SplitTlb::Unavailable));
            assert_eq!(fake_vid_mem::rd64(entry), pte);
            fake_vid_mem::with(|fake| fake.fail_nth_batch_zero = None);
            assert!(tree.unmap_page_4k_in(VA, SplitTlb::Unavailable));
            assert_eq!(fake_vid_mem::rd64(entry), 0);
            tree.destroy(&mut pools);
        });
    }

    /// The PDE of a fresh 4 KiB table lands although its write reports a failure: no PTE stays behind it, and the
    /// caller learns that the batch needs its rollback and TLB invalidate.
    #[test]
    fn a_fresh_table_whose_pde_write_fails_keeps_no_pte() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        const PAGES: u64 = 5;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut tree = tree_with_root(GPU);
        let mut pools = SemaphorePoolTable::new();
        for landed in [0, 2] {
            let (va, tables) = (VA + landed as u64 * PAGE_2M, tree.pages.len());
            fail_batch_after(2, landed);
            let mapped = locked(|| {
                tree.map_4k_pages_batched(va + PAGE_4K, PAGES, |i| {
                    mmu_v2::make_pte_4k_kind(0x1234_5000 + i * PAGE_4K, false, Protection::ReadWrite, true, 0)
                })
            });
            assert_eq!(mapped, Err(PAGES));
            fake_vid_mem::with(|fake| fake.fail_batch_write_len = None);
            let table = tree.pages.as_slice()[tables..].iter().rfind(|page| page.level == 4).unwrap().phys;
            assert!((0..512).all(|i| fake_vid_mem::rd64(table + i * 8) == 0), "{landed}");
            assert!(locked(|| tree.unmap_range(va + PAGE_4K, PAGES * PAGE_4K)));
        }
        locked(|| tree.destroy(&mut pools));
    }

    std::thread_local! {
        static TLB_FLUSHES: core::cell::RefCell<std::vec::Vec<(u32, bool)>> =
            const { core::cell::RefCell::new(std::vec::Vec::new()) };
        static TLB_FLUSH_OK: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
        static TLB_FLUSH_FAIL_GPU: core::cell::Cell<Option<u32>> = const { core::cell::Cell::new(None) };
        static TLB_FLUSH_FAIL_OWNER: core::cell::Cell<Option<usize>> =
            const { core::cell::Cell::new(None) };
        /// When set, [`managed_tlb_flushed`] calls `flush_gpu_tlb` instead of the stub.
        pub(super) static REAL_GPU_TLB_FLUSH: core::cell::Cell<bool> =
            const { core::cell::Cell::new(false) };
    }

    /// [`managed_tlb_flushed`]: records the flush and returns what the test set.
    pub(super) fn managed_tlb_flush(owner: usize, gpu_id: u32, rmapi_lock_held: bool) -> bool {
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().push((gpu_id, rmapi_lock_held)));
        if let Some(fail_owner) = TLB_FLUSH_FAIL_OWNER.with(core::cell::Cell::get) {
            return owner != fail_owner;
        }
        if TLB_FLUSH_FAIL_GPU.with(core::cell::Cell::get) == Some(gpu_id) {
            return false;
        }
        TLB_FLUSH_OK.with(core::cell::Cell::get)
    }

    /// #2089: after an unconfirmed channel stop the tree is held, so managed teardown neither
    /// unmaps the range from it nor frees the backing, also on the deferred drain; a tree
    /// kept whole is treated the same.
    #[test]
    fn managed_teardown_keeps_ranges_of_held_trees() {
        let _guard = RealFlushGuard;
        for hold in [TreeHold::Unstopped, TreeHold::Kept] {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            assert!(trees.is_empty() && ranges.is_empty());
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.gpu_id = 3;
            tree.hold = hold;
            assert_eq!(tree.alloc_page(0), Some(0));
            assert_eq!(trees.push(tree), Some(0));
            let (slot, pages) = push_managed_page(ranges, 1, 0x2_0000_0000);
            free_managed_range_slot(&mut ranges.as_mut_slice()[slot], true);
            let kept = ranges.as_slice()[slot];
            assert!(kept.pending_free && kept.unmap_pending, "{hold:?}");
            assert_eq!(kept.cpu_pages, pages);
            // Waiting for a held tree is no flush work: the global flag stays clear.
            assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire), "{hold:?}");
            let _ = unsafe { with_rmapi_lock(|| nv_rs_uvm_drain_deferred_frees()) };
            let kept = ranges.as_slice()[slot];
            assert!(kept.pending_free && kept.unmap_pending, "{hold:?} after the drain");
            assert_eq!(kept.cpu_pages, pages);
            assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire), "{hold:?}");
            assert!(TLB_FLUSHES.with(|f| f.borrow().is_empty()), "{hold:?}: no flush for a held range");
            // A confirmed stop lifts the hold: the next drain unmaps and frees as before.
            trees.as_mut_slice()[0].hold = TreeHold::Normal;
            let _ = unsafe { with_rmapi_lock(|| nv_rs_uvm_drain_deferred_frees()) };
            assert!(!ranges.as_slice()[slot].pending_free, "{hold:?} released");
            release_real_flush_fixture();
        }
    }

    /// A range held for one GPU's tree still loses its PTEs in a healthy tree of the same file,
    /// and that tree is invalidated at once: its cached translations must not outlive the PTEs
    /// while the backing waits for the hold. A flush that fails sets the global flush flag, and
    /// the drain retries it although the range itself still waits.
    #[test]
    fn a_held_tree_does_not_postpone_the_invalidate_of_a_healthy_one() {
        let _guard = RealFlushGuard;
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        for (gpu_id, hold) in [(3, TreeHold::Kept), (4, TreeHold::Normal)] {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.gpu_id = gpu_id;
            tree.hold = hold;
            assert_eq!(tree.alloc_page(0), Some(0));
            assert!(trees.push(tree).is_some());
        }
        let flushed = || TLB_FLUSHES.with(|f| f.borrow().iter().map(|&(gpu, _)| gpu).collect::<std::vec::Vec<_>>());
        // The healthy tree's flush is confirmed right away: no flush work is left.
        let (slot, pages) = push_managed_page(ranges, 1, 0x2_0000_0000);
        free_managed_range_slot(&mut ranges.as_mut_slice()[slot], true);
        assert_eq!(flushed(), [4]);
        assert!(ranges.as_slice()[slot].pending_free);
        assert_eq!(ranges.as_slice()[slot].cpu_pages, pages);
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        // A failed flush is retried by the drain although the range is held.
        TLB_FLUSHES.with(|f| f.borrow_mut().clear());
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let (second, _) = push_managed_page(ranges, 1, 0x2_0020_0000);
        free_managed_range_slot(&mut ranges.as_mut_slice()[second], true);
        assert_eq!(flushed(), [4]);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        TLB_FLUSHES.with(|f| f.borrow_mut().clear());
        let _ = unsafe { with_rmapi_lock(|| nv_rs_uvm_drain_deferred_frees()) };
        assert_eq!(flushed(), [4]);
        assert!(ranges.as_slice()[second].pending_free, "still held for GPU 3");
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        release_real_flush_fixture();
    }

    /// A held range whose PTE removal failed in a healthy tree (`unheld_unmap_pending`, as munmap
    /// leaves it) has that removal retried by the drain without waiting for the hold, and the
    /// healthy tree flushed; the backing still waits for the held tree.
    #[test]
    fn the_drain_retries_a_healthy_trees_unmap_of_a_held_range() {
        let _guard = RealFlushGuard;
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        for (gpu_id, hold) in [(3, TreeHold::Kept), (4, TreeHold::Normal)] {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.gpu_id = gpu_id;
            tree.hold = hold;
            assert_eq!(tree.alloc_page(0), Some(0));
            assert!(trees.push(tree).is_some());
        }
        let (slot, pages) = push_managed_page(ranges, 1, 0x2_0000_0000);
        {
            let range = &mut ranges.as_mut_slice()[slot];
            range.active = false;
            range.pending_free = true;
            range.unmap_pending = true;
            range.unheld_unmap_pending = true;
        }
        // No other flush work: the drain runs for the pending range, and flushes GPU 4 only
        // because the retry removed its PTEs.
        TLB_FLUSHES.with(|f| f.borrow_mut().clear());
        TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
        let _ = unsafe { with_rmapi_lock(|| nv_rs_uvm_drain_deferred_frees()) };
        let range = ranges.as_slice()[slot];
        assert!(!range.unheld_unmap_pending);
        assert!(range.pending_free && range.unmap_pending, "still held for GPU 3");
        assert_eq!(range.cpu_pages, pages);
        assert_eq!(
            TLB_FLUSHES.with(|f| f.borrow().iter().map(|&(gpu, _)| gpu).collect::<std::vec::Vec<_>>()),
            [4]
        );
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        release_real_flush_fixture();
    }

    /// Without a hold, the drain's ordinary unmap retry also settles a recorded healthy-tree
    /// failure: once every tree is unmapped the flag goes, even while the flush is still owed.
    #[test]
    fn an_unheld_unmap_retry_clears_its_flag() {
        let _guard = RealFlushGuard;
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.gpu_id = 4;
        assert_eq!(tree.alloc_page(0), Some(0));
        assert!(trees.push(tree).is_some());
        let (slot, _) = push_managed_page(ranges, 1, 0x2_0000_0000);
        {
            let range = &mut ranges.as_mut_slice()[slot];
            range.active = false;
            range.pending_free = true;
            range.unmap_pending = true;
            range.unheld_unmap_pending = true;
        }
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let _ = unsafe { with_rmapi_lock(|| nv_rs_uvm_drain_deferred_frees()) };
        let range = ranges.as_slice()[slot];
        assert!(range.pending_free && !range.unmap_pending, "unmapped, flush still owed");
        assert!(!range.unheld_unmap_pending);
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        release_real_flush_fixture();
    }

    /// Unload frees the backing of a managed range that is still pending after the last drain
    /// (its flush failed): the trees are gone by then, and the records are dropped.
    #[test]
    fn unload_frees_ranges_still_pending_after_the_last_drain() {
        let _guard = RealFlushGuard;
        // SAFETY: the tests run on one thread, and this is the only reference to `MANAGED_RANGES`.
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let (slot, _) = push_managed_page(ranges, 1, 0x2_0000_0000);
        {
            let range = &mut ranges.as_mut_slice()[slot];
            range.active = false;
            range.pending_free = true;
        }
        assert_eq!(free_ranges_left_at_unload(ranges), 1);
        assert!(ranges.is_empty());
    }

    /// An active tree with a root page in `PAGE_TREES`; its token is `gpu_id`.
    fn push_tree(owner: usize, gpu_id: u32, hold: TreeHold) -> usize {
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.gpu_id = gpu_id;
        tree.token = u64::from(gpu_id);
        tree.hold = hold;
        assert_eq!(tree.alloc_page(0), Some(0));
        // SAFETY: the tests run on one thread, and no caller holds a reference to `PAGE_TREES`.
        unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.push(tree).unwrap()
    }

    /// A managed page of `owner` that munmap has just torn down; returns its slot.
    fn push_unmapped_page(owner: usize, base: u64) -> usize {
        push_released_page(owner, base).0
    }

    /// A managed page of `owner` whose PTEs munmap could not remove yet; returns its slot.
    fn push_page_to_unmap(owner: usize, base: u64) -> usize {
        // SAFETY: as in `push_released_page`.
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let (slot, _) = push_managed_page(ranges, owner, base);
        let range = &mut ranges.as_mut_slice()[slot];
        range.active = false;
        range.pending_free = true;
        range.unmap_pending = true;
        slot
    }

    /// As [`push_unmapped_page`]; returns the page array as well.
    fn push_released_page(owner: usize, base: u64) -> (usize, *mut *mut c_void) {
        // SAFETY: as in `push_tree`, for `MANAGED_RANGES`.
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let pushed = push_managed_page(ranges, owner, base);
        free_managed_range_slot(&mut ranges.as_mut_slice()[pushed.0], true);
        pushed
    }

    fn managed_range(slot: usize) -> ManagedRange {
        // SAFETY: as in `push_tree`; the record is copied out.
        unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.as_slice()[slot]
    }

    fn flush_flag() -> bool {
        TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire)
    }

    /// The GPUs flushed since the last call.
    fn taken_flushes() -> std::vec::Vec<u32> {
        TLB_FLUSHES.with(|f| f.take()).into_iter().map(|(gpu, _)| gpu).collect()
    }

    fn drains_scheduled() -> u32 {
        // SAFETY: the declaration matches the test's C side (`tests/kernel-unit/ffi.c`), which only reads a counter.
        unsafe extern "C" {
            safe fn nv_rs_test_uvm_drains_scheduled() -> u32;
        }
        nv_rs_test_uvm_drains_scheduled()
    }

    /// Two GPUs of one file lose their tables one after the other. A range made in between was never mapped on the
    /// first one, so it waits for the second alone; a range from before both losses waits for both.
    #[test]
    fn a_range_made_between_two_losses_waits_for_the_later_one_only() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        let push_with_tables = |gpu: u32| {
            let _vid = fake_vid_mem::install(gpu, 1, 8);
            let mut tree = tree_with_root(gpu);
            tree.owner = OWNER;
            assert!(tree.vid.is_some());
            // SAFETY: single-threaded test; the reference ends with this statement.
            unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.push(tree).unwrap()
        };
        let lose = |gpu: u32| {
            // SAFETY: as above.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.as_mut_slice();
            // SAFETY: as in every test here, one thread stands for the holder of both locks.
            unsafe { with_rmapi_lock(|| lose_vid_area(trees, gpu)) };
        };
        let retire = |tree: usize| {
            let mut pools = SemaphorePoolTable::new();
            // SAFETY: as above.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.as_mut_slice();
            // SAFETY: as in `lose`.
            unsafe { with_rmapi_lock(|| trees[tree].destroy(&mut pools)) };
            drain_deferred_tlb_and_frees(true);
        };
        let range_at = |base: u64| {
            // SAFETY: as above, for `MANAGED_RANGES`.
            push_managed_page(unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }, OWNER, base).0
        };
        for later_first in [true, false] {
            let (a, b) = (push_with_tables(3), push_with_tables(4));
            let before = range_at(0x2_0000_0000);
            lose(3);
            let between = range_at(0x2_0000_1000);
            lose(4);
            let after = range_at(0x2_0000_2000);
            // SAFETY: as above.
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice();
            for slot in [before, between, after] {
                free_managed_range_slot(&mut ranges[slot], true);
            }
            let pending = || [before, between, after].map(|slot| managed_range(slot).pending_free);
            assert_eq!(pending(), [true, true, false]);
            if later_first {
                retire(b);
                assert_eq!(pending(), [true, false, false], "the first loss does not hold it");
                retire(a);
            } else {
                retire(a);
                assert_eq!(pending(), [true, true, false]);
                retire(b);
            }
            assert_eq!(pending(), [false; 3]);
            release_real_flush_fixture();
        }
    }

    /// A range waits for the invalidate of one GPU. The file's other GPU has confirmed its own and is not flushed
    /// again by the drains that retry the first.
    #[test]
    fn a_failing_gpu_does_not_flush_the_others_of_its_file_again() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        push_tree(OWNER, 3, TreeHold::Normal);
        push_tree(OWNER, 4, TreeHold::Normal);
        TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(Some(4)));
        // PTEs that munmap removed, and PTEs that a drain has to remove first.
        for removed in [true, false] {
            let slot = if removed {
                push_unmapped_page(OWNER, 0x2_0000_0000)
            } else {
                let slot = push_page_to_unmap(OWNER, 0x2_0000_0000);
                drain_deferred_tlb_and_frees(true);
                slot
            };
            assert_eq!(taken_flushes(), [3, 4], "removed {removed}");
            for _ in 0..2 {
                drain_deferred_tlb_and_frees(true);
                assert_eq!(taken_flushes(), [4], "removed {removed}");
                assert!(managed_range(slot).pending_free && flush_flag());
            }
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(None));
            drain_deferred_tlb_and_frees(true);
            assert_eq!(taken_flushes(), [4], "removed {removed}");
            assert!(!managed_range(slot).pending_free && !flush_flag());
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(Some(4)));
        }
        release_real_flush_fixture();
    }

    /// The same when the removal itself keeps failing on one GPU (a 2 MiB PTE that cannot be split): the range is gone
    /// from the file's other GPU after the first try, by munmap or by a drain, and no later drain touches that one
    /// again, whether or not a third GPU holds the range. Once the split works, the backing goes.
    #[test]
    fn a_removal_that_keeps_failing_does_not_flush_the_other_gpus_again() {
        const OWNER: usize = 1;
        const BASE: u64 = 0x2_0000_0000;
        let page_trees = PageTreesTestGuard::lock();
        let _guard = RealFlushGuard;
        for (by_munmap, held) in [(true, false), (false, false), (true, true), (false, true)] {
            let case = (by_munmap, held);
            push_tree_with_2m_pte(&page_trees, 3, OWNER, BASE);
            let healthy = push_tree(OWNER, 4, TreeHold::Normal);
            // SAFETY: the test holds `PageTreesTestGuard`; each reference ends with its use.
            let tree = || unsafe { &mut (&mut *ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice()[healthy] };
            assert!(tree().map_page_4k(BASE, PAGE_2M, false, Protection::ReadWrite, true));
            if held {
                push_tree(OWNER, 5, TreeHold::Unstopped);
            }
            let failing = TlbInvalidateGuard::fails();
            let slot = if by_munmap {
                push_unmapped_page(OWNER, BASE)
            } else {
                let slot = push_page_to_unmap(OWNER, BASE);
                // SAFETY: as above, for `MANAGED_RANGES`; munmap leaves this for a held range too.
                unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice()[slot].unheld_unmap_pending = true;
                drain_deferred_tlb_and_frees(true);
                slot
            };
            assert_eq!(taken_flushes(), [3, 4], "{case:?}");
            assert_eq!(read_pte(tree(), BASE), 0, "{case:?}");
            for _ in 0..3 {
                drain_deferred_tlb_and_frees(true);
                assert_eq!(taken_flushes(), [3], "{case:?}");
                assert!(managed_range(slot).unheld_unmap_pending && flush_flag(), "{case:?}");
            }

            drop(failing);
            {
                let _split = TlbInvalidateGuard::completes();
                drain_deferred_tlb_and_frees(true);
            }
            assert_eq!(taken_flushes(), [3], "{case:?}");
            assert_eq!(managed_range(slot).pending_free, held, "{case:?}");
            assert!(!managed_range(slot).unheld_unmap_pending && !flush_flag(), "{case:?}");
            if held {
                // The hold ends: only the third GPU still has the range.
                KernelUvmBackend::default().destroy_gpu_va_space(5).unwrap();
                drain_deferred_tlb_and_frees(true);
                assert_eq!(taken_flushes(), [5], "{case:?}");
                assert!(!managed_range(slot).pending_free && !flush_flag(), "{case:?}");
            }
            release_real_flush_fixture();
        }
    }

    /// A range that waits only for a held tree leaves the flush flag clear. Its file keeps its ioctls off
    /// the RM node lock meanwhile, and once the GPU VA space goes, which lifts the hold, the drain is
    /// scheduled and the next pass frees the backing, although the flag is still clear.
    #[test]
    fn a_held_range_is_drained_after_the_hold_is_lifted_with_the_flag_clear() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        for flush_ok in [true, false] {
            let tree = push_tree(OWNER, 3, TreeHold::Unstopped);
            let slot = push_unmapped_page(OWNER, 0x2_0000_0000);
            for _ in 0..2 {
                assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, false));
                assert!(managed_range(slot).pending_free && !flush_flag());
            }
            assert!(taken_flushes().is_empty());

            let scheduled = drains_scheduled();
            // No RM client owns the token, so UNSET fails and the tree goes on as `PendingUnset`.
            KernelUvmBackend::default().destroy_gpu_va_space(3).unwrap();
            {
                // SAFETY: single-threaded test; the reference ends with this block.
                let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
                assert!(trees.as_slice()[tree].removal_pending());
            }
            assert_eq!(drains_scheduled(), scheduled + 1);
            assert!(managed_range(slot).pending_free && !flush_flag());

            // The flush of the lifted tree goes the usual way: free, or keep the page and wake the worker. The owner
            // has unregistered the GPU VA space, so it does not take the RM node lock for it.
            TLB_FLUSH_OK.with(|ok| ok.set(flush_ok));
            assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, false));
            assert_eq!(taken_flushes(), [3]);
            assert_eq!(managed_range(slot).pending_free, !flush_ok);
            assert_eq!(flush_flag(), !flush_ok);
            assert_eq!(drains_scheduled(), scheduled + 1 + u32::from(!flush_ok));
            release_real_flush_fixture();
        }
    }

    /// The worker has used up its tries on GPU 3, which never confirms its flush. A hold on GPU 4 then ends, and there the
    /// flush fails once, for a range already removed or just removed, or only the PTE removal does (a 2 MiB PTE that
    /// cannot be split): the worker is woken with new tries, and frees that range. It does not come back for ever for
    /// GPU 3 alone.
    #[test]
    fn a_lifted_hold_wakes_the_worker_that_gave_up_on_another_gpu() {
        const A: usize = 1;
        const B: usize = 2;
        let _guard = RealFlushGuard;
        for (removed, removal_fails) in [(true, false), (false, false), (false, true)] {
            push_tree(A, 3, TreeHold::Normal);
            let held = push_tree(B, 4, TreeHold::Unstopped);
            // SAFETY: single-threaded test; the reference ends with each use.
            let held_tree = || unsafe { &mut (&mut *ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice()[held] };
            if removal_fails {
                assert_eq!(held_tree().write_pte_2m(0x3_0000_0000, pte_2m(0x4000_0000)), HugeMapResult::Mapped);
            }
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(Some(3)));
            let stuck = push_unmapped_page(A, 0x2_0000_0000);
            let waiting = if removed {
                push_unmapped_page(B, 0x3_0000_0000)
            } else {
                push_page_to_unmap(B, 0x3_0000_0000)
            };
            let give_up = || {
                drain_deferred_tlb_and_frees(true);
                let mut passes = 0;
                while managed_flush_worker_retry() {
                    drain_deferred_tlb_and_frees(true);
                    passes += 1;
                    assert!(passes <= MANAGED_FLUSH_WORKER_TRIES);
                }
                passes
            };
            assert_eq!(give_up(), MANAGED_FLUSH_WORKER_TRIES);
            assert!(managed_range(stuck).pending_free && managed_range(waiting).pending_free && flush_flag());

            held_tree().hold = TreeHold::Normal;
            let scheduled = drains_scheduled();
            {
                let _split = TlbInvalidateGuard::fails();
                TLB_FLUSH_OK.with(|ok| ok.set(removal_fails));
                drain_deferred_tlb_and_frees(true);
            }
            assert!(managed_range(waiting).pending_free);
            assert_eq!(managed_range(waiting).unmap_pending, removal_fails);
            assert_eq!(drains_scheduled(), scheduled + 1, "removed {removed}, removal fails {removal_fails}");
            assert!(managed_flush_worker_retry());

            TLB_FLUSH_OK.with(|ok| ok.set(true));
            let _split = TlbInvalidateGuard::completes();
            drain_deferred_tlb_and_frees(true);
            assert!(!managed_range(waiting).pending_free && managed_range(stuck).pending_free);
            assert!(give_up() < MANAGED_FLUSH_WORKER_TRIES);
            assert_eq!(drains_scheduled(), scheduled + 1);
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(None));
            drain_deferred_tlb_and_frees(true);
            assert!(!managed_range(stuck).pending_free && !flush_flag());
            release_real_flush_fixture();
        }
    }

    /// As above for one range on both GPUs: its 2 MiB PTE on GPU 3 cannot be split, so the range already waits for a
    /// removal when the hold on GPU 4 ends. That the first removal there fails as well still counts as new work,
    /// although every tree is flushed.
    #[test]
    fn a_lifted_hold_wakes_the_worker_for_a_range_that_already_waits() {
        const OWNER: usize = 1;
        const BASE: u64 = 0x2_0000_0000;
        let page_trees = PageTreesTestGuard::lock();
        let _guard = RealFlushGuard;
        for gpu in [3, 4] {
            push_tree_with_2m_pte(&page_trees, gpu, OWNER, BASE);
        }
        hold_tree(4, TreeHold::Unstopped);
        let waiting = push_page_to_unmap(OWNER, BASE);
        // SAFETY: the test holds `PageTreesTestGuard`; the reference ends with this statement.
        unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice()[waiting].unheld_unmap_pending = true;
        {
            let _split = TlbInvalidateGuard::fails();
            drain_deferred_tlb_and_frees(true);
            while managed_flush_worker_retry() {
                drain_deferred_tlb_and_frees(true);
            }
            assert!(managed_range(waiting).unheld_unmap_pending && flush_flag());

            // SAFETY: as above.
            for tree in unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.iter_mut() {
                tree.hold = TreeHold::Normal;
            }
            let scheduled = drains_scheduled();
            drain_deferred_tlb_and_frees(true);
            assert!(managed_range(waiting).unheld_unmap_pending);
            assert_eq!(drains_scheduled(), scheduled + 1);
            assert!(managed_flush_worker_retry());
        }
        let _split = TlbInvalidateGuard::completes();
        drain_deferred_tlb_and_frees(true);
        assert!(!managed_range(waiting).pending_free && !flush_flag());
    }

    /// GPUs whose removal of a range keeps failing are flushed again on every pass, and those flushes fail in turns: on
    /// two GPUs, or on every second pass of one. A failure after a success in between is no new work, so the worker is
    /// woken once per GPU and gives up. After the trees owed nothing any more, the next failure is new work.
    #[test]
    fn flushes_that_fail_in_turns_do_not_keep_the_worker_busy() {
        const OWNER: usize = 1;
        const OTHER: usize = 2;
        const BASE: u64 = 0x2_0000_0000;
        let page_trees = PageTreesTestGuard::lock();
        let _guard = RealFlushGuard;
        let run_worker = |failing: [Option<u32>; 2]| {
            let mut retries = 0;
            loop {
                TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(failing[retries as usize % 2]));
                drain_deferred_tlb_and_frees(true);
                if !managed_flush_worker_retry() {
                    TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(None));
                    return retries;
                }
                retries += 1;
                assert!(retries < 3 * MANAGED_FLUSH_WORKER_TRIES, "the worker does not give up");
            }
        };
        for (gpus, failing) in [(&[3, 4][..], [Some(3), Some(4)]), (&[3][..], [Some(3), None])] {
            let woken = gpus.len() as u32;
            for &gpu in gpus {
                push_tree_with_2m_pte(&page_trees, gpu, OWNER, BASE);
            }
            push_tree(OTHER, 5, TreeHold::Normal);
            let split = TlbInvalidateGuard::fails();
            let slot = push_unmapped_page(OWNER, BASE);
            let scheduled = drains_scheduled();
            assert_eq!(run_worker(failing), MANAGED_FLUSH_WORKER_TRIES + woken - 1);
            assert_eq!(drains_scheduled(), scheduled + woken);
            assert!(managed_range(slot).unheld_unmap_pending && flush_flag());

            drop(split);
            {
                let _split = TlbInvalidateGuard::completes();
                drain_deferred_tlb_and_frees(true);
            }
            assert!(!managed_range(slot).pending_free && !flush_flag());

            // The worker gives up on another file's GPU. Then a drain finds work on the first GPUs that woke nobody.
            TLB_FLUSH_FAIL_OWNER.with(|owner| owner.set(Some(OTHER)));
            push_unmapped_page(OTHER, BASE);
            run_worker([None; 2]);
            TLB_FLUSH_FAIL_OWNER.with(|owner| owner.set(None));
            TLB_FLUSH_OK.with(|ok| ok.set(false));
            push_page_to_unmap(OWNER, BASE);
            let scheduled = drains_scheduled();
            for _ in 0..2 {
                drain_deferred_tlb_and_frees(true);
                assert_eq!(drains_scheduled(), scheduled + 1);
            }
            release_real_flush_fixture();
        }
    }

    /// Two held trees keep a range. When the hold of one ends, the next drain removes the range from that tree and
    /// invalidates it, and the backing waits for the other one. The same when the removal had failed in the first
    /// tree before both were held.
    #[test]
    fn a_tree_whose_hold_ends_is_unmapped_while_another_one_holds_the_range() {
        const OWNER: usize = 1;
        const VA: u64 = 0x2_0000_0000;
        let _guard = RealFlushGuard;
        // SAFETY: single-threaded test; each reference ends with its statement.
        let trees = || unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.as_mut_slice();
        for failed_before in [false, true] {
            let held = [3, 4].map(|gpu| push_tree(OWNER, gpu, TreeHold::Unstopped));
            for tree in held {
                assert!(trees()[tree].map_page_4k(VA, PAGE_2M, false, Protection::ReadWrite, true));
            }
            let mapped = || held.map(|tree| read_pte(&trees()[tree], VA) != 0);
            let slot = if failed_before {
                let slot = push_page_to_unmap(OWNER, VA);
                // SAFETY: as above, for `MANAGED_RANGES`.
                unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice()[slot].unheld_unmap_pending = true;
                slot
            } else {
                push_unmapped_page(OWNER, VA)
            };
            assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, false));
            assert_eq!((mapped(), taken_flushes()), ([true, true], std::vec![]));

            // No RM client owns the token, so UNSET fails and the tree goes on as `PendingUnset`.
            KernelUvmBackend::default().destroy_gpu_va_space(3).unwrap();
            assert_eq!(trees()[held[0]].hold, TreeHold::PendingUnset);
            for flush_ok in [false, true] {
                TLB_FLUSH_OK.with(|ok| ok.set(flush_ok));
                assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, false), "3 is unregistered, 4 is held");
                assert_eq!((mapped(), taken_flushes()), ([false, true], std::vec![3]));
                assert!(managed_range(slot).pending_free && flush_flag() != flush_ok);
            }
            drain_deferred_tlb_and_frees(true);
            assert!(taken_flushes().is_empty() && managed_range(slot).pending_free);

            // With the last hold the range goes from the second tree too. The first one is not touched again.
            KernelUvmBackend::default().destroy_gpu_va_space(4).unwrap();
            assert_eq!(trees()[held[1]].hold, TreeHold::PendingUnset);
            drain_deferred_tlb_and_frees(true);
            assert_eq!((mapped(), taken_flushes()), ([false, false], std::vec![4]));
            assert!(!managed_range(slot).pending_free && !flush_flag(), "failed_before {failed_before}");
            release_real_flush_fixture();
        }
    }

    /// Unrelated flush work with a kept tree present: the drain flushes the tree that owes an
    /// invalidate, neither the kept tree nor a tree that owes none, and the kept tree's file does not
    /// take the RM node lock for the range it cannot free.
    #[test]
    fn unrelated_flush_work_leaves_a_kept_tree_alone() {
        const KEPT_FILE: usize = 1;
        const BUSY_FILE: usize = 2;
        let _guard = RealFlushGuard;
        let kept = push_tree(KEPT_FILE, 3, TreeHold::Kept);
        push_tree(BUSY_FILE, 4, TreeHold::Normal);
        push_tree(KEPT_FILE, 5, TreeHold::Normal);
        let held = push_unmapped_page(KEPT_FILE, 0x2_0000_0000);
        assert_eq!(taken_flushes(), [5]);
        {
            // An invalidate the tree owed when it was kept.
            // SAFETY: single-threaded test; the reference ends with this block.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            trees.as_mut_slice()[kept].tlb_flush_needed = true;
        }
        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(Some(BUSY_FILE)));
        let busy = push_unmapped_page(BUSY_FILE, 0x2_0020_0000);
        assert_eq!(taken_flushes(), [4]);
        assert!(flush_flag());
        assert!(!drain_deferred_tlb_needs_escalation(KEPT_FILE, 0, false));
        assert!(drain_deferred_tlb_needs_escalation(BUSY_FILE, 0, false));
        assert_eq!(taken_flushes(), [4, 4]);

        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(None));
        assert!(!drain_deferred_tlb_needs_escalation(BUSY_FILE, 0, true));
        assert_eq!(taken_flushes(), [4]);
        assert!(!flush_flag());
        assert!(!managed_range(busy).pending_free);
        assert!(managed_range(held).pending_free && !managed_range(held).cpu_pages.is_null());
    }

    /// An invalidate that failed for a range stays owed when one of the file's trees is held before the
    /// next drain, whether munmap or a drain tried it: the range then waits for the hold, but both trees
    /// lost PTEs and still serve the file.
    #[test]
    fn a_hold_set_before_the_drain_does_not_drop_an_owed_flush() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        for failed_in_drain in [false, true] {
            push_tree(OWNER, 3, TreeHold::Normal);
            push_tree(OWNER, 4, TreeHold::Normal);
            TLB_FLUSH_OK.with(|ok| ok.set(false));
            let slot = if failed_in_drain {
                let slot = push_page_to_unmap(OWNER, 0x2_0000_0000);
                drain_deferred_tlb_and_frees(false);
                slot
            } else {
                push_unmapped_page(OWNER, 0x2_0000_0000)
            };
            assert_eq!(taken_flushes(), [3, 4]);
            KernelUvmBackend::default().hold_gpu_va_space(3).unwrap();
            assert!(drain_deferred_tlb_needs_escalation(OWNER, 0, false));
            assert_eq!(taken_flushes(), [3, 4]);
            TLB_FLUSH_OK.with(|ok| ok.set(true));
            assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, true));
            assert_eq!(taken_flushes(), [3, 4]);
            assert!(managed_range(slot).pending_free && !flush_flag(), "waits for the hold");
            release_real_flush_fixture();
        }
    }

    /// An eager managed mapping whose invalidate could not be confirmed under `mmap_lock` leaves it owed by
    /// its tree, so the next drain makes it up; the flag alone would flush nothing.
    #[test]
    fn an_unconfirmed_eager_flush_stays_owed_until_the_drain_confirms_it() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        push_tree(OWNER, 0x2900, TreeHold::Normal);
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        {
            // SAFETY: single-threaded test; the reference ends with this block.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            flush_eager_managed_trees_trylock(trees.as_mut_slice(), OWNER);
        }
        assert_eq!(taken_flushes(), [0x2900]);
        assert!(flush_flag());
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, true));
        assert_eq!(taken_flushes(), [0x2900]);
        assert!(!flush_flag());
    }

    /// A confirmed invalidate settles what its tree owed from before, whichever caller makes it (a managed
    /// mapping, `munmap`, the checked flush of the ioctls, a split of a large PTE): the file
    /// keeps its ioctls off the RM node lock, and the next drain has nothing to flush. The debt is that of
    /// a range held for another tree, which itself goes on waiting for the hold. A kept tree gets no flush
    /// and keeps its debt.
    #[test]
    fn a_confirmed_flush_settles_an_older_debt_of_its_tree() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        for flush in ["managed map", "munmap", "checked", "split"] {
            let kept = push_tree(OWNER, 3, TreeHold::Kept);
            let healthy = push_tree(OWNER, 4, TreeHold::Normal);
            let owes = |tree: usize| {
                // SAFETY: single-threaded test; the reference ends with this closure.
                unsafe { &*ptr::addr_of!(PAGE_TREES) }.as_slice()[tree].tlb_flush_needed
            };
            {
                // SAFETY: as above, for this block.
                let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
                trees.as_mut_slice()[kept].tlb_flush_needed = true;
            }
            TLB_FLUSH_OK.with(|ok| ok.set(false));
            let held = push_unmapped_page(OWNER, 0x2_0000_0000);
            assert_eq!(taken_flushes(), [4]);
            assert!(owes(healthy) && flush_flag());
            assert!(owner_has_pending_deferred_flush(OWNER, 0));

            TLB_FLUSH_OK.with(|ok| ok.set(true));
            if flush == "munmap" {
                push_unmapped_page(OWNER, 0x2_0020_0000);
            } else {
                // SAFETY: as above, for this block.
                let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.as_mut_slice();
                let invalidate = |tree: &mut SysmemPageTree| match flush {
                    "checked" => tree.flush_tlb_checked().is_ok(),
                    _ => tree.invalidate_for_split(),
                };
                if flush == "managed map" {
                    flush_eager_managed_trees_trylock(trees, OWNER);
                } else {
                    let failing = TlbInvalidateGuard::fails();
                    assert!(!invalidate(&mut trees[healthy]), "{flush}");
                    assert!(trees[healthy].tlb_flush_needed, "{flush}");
                    drop(failing);
                    let _completes = TlbInvalidateGuard::completes();
                    assert!(invalidate(&mut trees[healthy]), "{flush}");
                }
            }
            // The last two are counted by their own hook.
            let counted = matches!(flush, "managed map" | "munmap");
            assert_eq!(taken_flushes(), [4][..usize::from(counted)]);
            assert!(!owes(healthy) && owes(kept), "{flush}");
            assert!(!owner_has_pending_deferred_flush(OWNER, 0));

            assert!(!drain_deferred_tlb_needs_escalation(OWNER, 0, false));
            assert!(taken_flushes().is_empty(), "{flush}");
            assert!(!flush_flag());
            assert!(managed_range(held).pending_free, "waits for the hold");
            release_real_flush_fixture();
        }
    }

    /// A held range sends its file to the RM node lock only while PTEs of a tree that is not held are
    /// still to be removed: that is what the lock can finish, not the hold.
    #[test]
    fn a_held_range_needs_the_rm_lock_only_for_the_trees_that_are_not_held() {
        const OWNER: usize = 1;
        let _guard = RealFlushGuard;
        push_tree(OWNER, 3, TreeHold::Unstopped);
        push_tree(OWNER, 4, TreeHold::Normal);
        let slot = push_page_to_unmap(OWNER, 0x2_0000_0000);
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        for unheld_left in [true, false] {
            {
                // SAFETY: single-threaded test; the reference ends with this block.
                let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
                ranges.as_mut_slice()[slot].unheld_unmap_pending = unheld_left;
            }
            assert_eq!(owner_has_pending_deferred_flush(OWNER, 0), unheld_left);
        }
    }

    /// `profile` on a kernel with MMU notifiers: the VA spaces of the open module (a 6xx profile, or a file
    /// whose process negotiated RM 610 or later) have an mm association. Undone on drop.
    struct MmAssociation;
    impl MmAssociation {
        fn new(profile: Option<usize>) -> Self {
            nv_rs_core::profile::select(profile);
            nv_rs_uvm_set_module_config(ModuleConfig::MMU_NOTIFIERS | ModuleConfig::ENABLE_VA_SPACE_MM);
            Self
        }
    }
    impl Drop for MmAssociation {
        fn drop(&mut self) {
            nv_rs_core::profile::select(None);
            nv_rs_uvm_set_module_config(0);
        }
    }

    /// The adapter's call of `command`, with `mm_live` as after a successful `mmget_not_zero`: what the
    /// ioctl returns and the status at `status_at`.
    fn file_ioctl(
        file: &FreeUvmFile,
        command: u32,
        mut block: impl AsMut<[u8]>,
        status_at: usize,
        other: *mut UvmFile,
        rm_lock_held: bool,
    ) -> (i32, u32) {
        let block = block.as_mut();
        let mut diagnostic = ExternalMapDiagnostic::default();
        // SAFETY: both files are initialized and distinct, and the block and the diagnostic are writable.
        let rc = unsafe {
            nv_rs_uvm_file_ioctl(
                file.0,
                command,
                block.as_mut_ptr(),
                block.len(),
                false,
                other,
                true,
                &mut diagnostic,
                rm_lock_held,
            )
        };
        (rc, nv_rs_core::le::idx::u32(block, status_at))
    }

    /// The mm of a VA space (HMM H2) beside a flush its file still owes. `UVM_MM_INITIALIZE`, which runs
    /// without the RM node lock, is sent to it, and refused there while the flush of the VA space's file fails
    /// again. Neither pass has bound anything by then, so the call that finds the flush confirmed binds once.
    /// The shutdown when the mm file closes runs under that lock: it makes the flush up, or, when that fails
    /// again, leaves it owed, so the file's next ioctl still goes to the lock.
    #[test]
    fn mm_binding_and_shutdown_beside_an_owed_flush() {
        const UNSET: u32 = 0xdead_beef;
        let _guard = RealFlushGuard;
        let _mm = MmAssociation::new(Some(0));
        for flush_ok in [true, false] {
            let (va_space, mm_file) = (alloc_uvm_file(), alloc_uvm_file());
            let initialize =
                || file_ioctl(&va_space, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), false);
            assert_eq!(initialize(), (0, 0));
            // SAFETY: the files are initialized, and nothing else uses them in this test.
            assert!(unsafe { nv_rs_uvm_file_mm_enabled(va_space.0) });
            push_tree(va_space.0 as usize, 3, TreeHold::Normal);
            TLB_FLUSH_OK.with(|ok| ok.set(false));
            let slot = push_unmapped_page(va_space.0 as usize, 0x2_0000_0000);

            let bind = |rm_lock_held| {
                let mut block = [0; 8];
                nv_rs_core::le::idx::put_u32(&mut block, 4, UNSET);
                let result =
                    file_ioctl(&mm_file, ioctl::UVM_MM_INITIALIZE, block, 4, va_space.0, rm_lock_held);
                // SAFETY: as above.
                (result, unsafe { nv_rs_uvm_file_is_mm(mm_file.0) })
            };
            for _ in 0..2 {
                assert_eq!(bind(false), ((1, UNSET), false));
                assert_eq!(bind(true), ((0, OWED_FLUSH_REFUSAL.0), false));
            }
            TLB_FLUSH_OK.with(|ok| ok.set(true));
            assert_eq!(bind(true), ((0, status::OK.0), true));
            assert!(!managed_range(slot).pending_free);

            TLB_FLUSH_OK.with(|ok| ok.set(false));
            let slot = push_unmapped_page(va_space.0 as usize, 0x2_0000_0000);
            TLB_FLUSH_OK.with(|ok| ok.set(flush_ok));
            taken_flushes();
            // SAFETY: as above; the test stands in for the holder of both locks.
            unsafe { nv_rs_uvm_file_mm_shutdown(va_space.0) };
            assert_eq!(TLB_FLUSHES.with(|flushes| flushes.take()), [(3, true)]);
            assert_eq!(managed_range(slot).pending_free, !flush_ok);
            assert_eq!(flush_flag(), !flush_ok);
            assert_eq!(initialize().0, i32::from(!flush_ok));
            release_real_flush_fixture();
        }
    }

    /// SD-92: while a file's flush fails in both passes, the second one refuses every command with `TIMEOUT`
    /// except teardown, which reaches its handler. Another file gets its answers meanwhile.
    #[test]
    fn an_unconfirmed_flush_lets_only_teardown_through() {
        const UNSET: u32 = 0xdead_beef;
        const TEARDOWN: [u32; 8] = [0x18, 0x1a, 0x1c, 0x1e, 0x22, 0x26, 0x42, 0x45];
        let _guard = RealFlushGuard;
        let (busy, other) = (alloc_uvm_file(), alloc_uvm_file());
        for file in [&busy, &other] {
            assert_eq!(
                file_ioctl(file, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), true),
                (0, 0)
            );
        }
        let owner = busy.0 as usize;
        push_tree(owner, 3, TreeHold::Normal);
        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(Some(owner)));
        let slot = push_unmapped_page(owner, 0x2_0000_0000);
        let call = |file: &FreeUvmFile, route: &ioctl::Route, rm_lock_held| {
            let mut block = std::vec![0u8; route.size];
            nv_rs_core::le::idx::put_u32(&mut block, route.status, UNSET);
            file_ioctl(file, route.command, block, route.status, ptr::null_mut(), rm_lock_held)
        };
        let tools = ioctl::TOOLS_NODE_COMMANDS.iter().filter_map(|&command| ioctl::route_of(command));
        for route in ioctl::ROUTES.iter().chain(tools) {
            assert_eq!(call(&busy, route, false), (1, UNSET), "{}", route.name);
            let (rc, answer) = call(&busy, route, true);
            assert_eq!(rc, 0, "{}", route.name);
            assert_ne!(answer, UNSET, "{}", route.name);
            assert_eq!(
                answer != OWED_FLUSH_REFUSAL.0,
                TEARDOWN.contains(&route.command),
                "{}: {answer:#x}",
                route.name
            );
            let (rc, answer) = call(&other, route, true);
            assert_eq!(rc, 0, "{}", route.name);
            assert_ne!(answer, OWED_FLUSH_REFUSAL.0, "{}", route.name);
        }
        assert!(managed_range(slot).pending_free);
    }

    /// `command` on one 2 MiB range in both passes, as the adapter makes them: the answer, and whether the
    /// second pass gave it because the first asked for it.
    fn range_ioctl(file: &FreeUvmFile, command: u32) -> ((i32, u32), bool) {
        let mut block = [0; 0x18];
        nv_rs_core::le::idx::put_u64(&mut block, 0, 0x4_0000_0000);
        nv_rs_core::le::idx::put_u64(&mut block, 8, PAGE_2M);
        let first = file_ioctl(file, command, block, 0x10, ptr::null_mut(), false);
        if first.0 != 1 {
            return (first, false);
        }
        (file_ioctl(file, command, block, 0x10, ptr::null_mut(), true), true)
    }

    /// SD-92 for one range: with the flush failing, neither pass creates or validates it, but the program can
    /// free it. Once the flush is confirmed the same calls succeed. A range that waits only for a held tree
    /// refuses nothing.
    #[test]
    fn a_range_is_refused_until_the_flush_is_confirmed() {
        let _guard = RealFlushGuard;
        let file = alloc_uvm_file();
        let owner = file.0 as usize;
        let ioctl = |command| range_ioctl(&file, command);
        let ok = |second_pass| ((0, status::OK.0), second_pass);
        let refused = ((0, OWED_FLUSH_REFUSAL.0), true);
        assert_eq!(
            file_ioctl(&file, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), false),
            (0, 0)
        );
        // the first one takes the RM node lock to allocate the table
        assert_eq!(ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE), ok(true));

        push_tree(owner, 3, TreeHold::Normal);
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let slot = push_unmapped_page(owner, 0x2_0000_0000);
        for _ in 0..2 {
            assert_eq!(ioctl(ioctl::UVM_VALIDATE_VA_RANGE), refused);
        }
        assert_eq!(ioctl(ioctl::UVM_FREE), ok(true));
        assert_eq!(ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE), refused);
        assert!(managed_range(slot).pending_free);

        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert_eq!(ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE), ok(false));
        assert_eq!(ioctl(ioctl::UVM_VALIDATE_VA_RANGE), ok(false));
        assert!(!managed_range(slot).pending_free);

        KernelUvmBackend::default().keep_gpu_va_space(3).unwrap();
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let held = push_unmapped_page(owner, 0x2_0000_0000);
        assert_eq!(ioctl(ioctl::UVM_VALIDATE_VA_RANGE), ok(false));
        assert!(managed_range(held).pending_free, "waits for the hold");
    }

    /// SD-92 with two GPUs, one of which never confirms a flush. While its GPU VA space is registered, the file cannot
    /// register the one of the healthy GPU, and the answer is not the `BUSY_RETRY` that makes libcuda repeat the call
    /// for ever. Once the program has unregistered the failing GPU VA space the call reaches its handler, also while
    /// the removal and the pages still wait for that GPU.
    #[test]
    fn a_gpu_the_program_has_given_up_refuses_nothing() {
        let _guard = RealFlushGuard;
        let file = alloc_uvm_file();
        let owner = file.0 as usize;
        assert_eq!(
            file_ioctl(&file, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), true),
            (0, 0)
        );
        // Made here, so that the calls below need no RM node lock for its table.
        assert_eq!(range_ioctl(&file, ioctl::UVM_CREATE_EXTERNAL_RANGE).0, (0, status::OK.0));
        let failing = push_tree(owner, 3, TreeHold::Normal);
        push_tree(owner, 4, TreeHold::Normal);
        TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(Some(3)));
        for removal_fails in [false, true] {
            // SAFETY: single-threaded test; the reference ends with each use.
            let tree = || unsafe { &mut (&mut *ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice()[failing] };
            tree().hold = TreeHold::Normal;
            if removal_fails {
                assert_eq!(tree().write_pte_2m(0x2_0000_0000, pte_2m(0x4000_0000)), HugeMapResult::Mapped);
            }
            let split = TlbInvalidateGuard::fails();
            let slot = push_unmapped_page(owner, 0x2_0000_0000);
            // `UVM_REGISTER_GPU_VASPACE` with a blank UUID, as both passes answer it.
            let register = || {
                let route = ioctl::route_of(ioctl::UVM_REGISTER_GPU_VASPACE).unwrap();
                let pass = |rm_lock_held| {
                    let block = std::vec![0u8; route.size];
                    file_ioctl(&file, route.command, block, route.status, ptr::null_mut(), rm_lock_held)
                };
                [pass(false), pass(true)]
            };
            for _ in 0..2 {
                assert_eq!(register(), [(1, 0), (0, OWED_FLUSH_REFUSAL.0)]);
            }
            assert_ne!(OWED_FLUSH_REFUSAL, status::BUSY_RETRY);

            // No RM client owns the token, so UNSET fails and the tree goes on as `PendingUnset`.
            KernelUvmBackend::default().destroy_gpu_va_space(3).unwrap();
            assert!(tree().removal_pending());
            for _ in 0..2 {
                assert_eq!(register()[1], (0, status::INVALID_DEVICE.0));
                assert_eq!(range_ioctl(&file, ioctl::UVM_VALIDATE_VA_RANGE), ((0, status::OK.0), false));
                assert!(managed_range(slot).pending_free && flush_flag(), "the pages wait for the flush");
                assert_eq!(managed_range(slot).unmap_pending, removal_fails);
            }

            drop(split);
            let _split = TlbInvalidateGuard::completes();
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(None));
            drain_deferred_tlb_and_frees(true);
            assert!(!managed_range(slot).pending_free && !flush_flag());
            TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(Some(3)));
        }
    }

    /// A page HMM mapped where an external range goes gives its PTE up first. While that is not confirmed the range is
    /// refused, by the pass that holds no RM node lock and without asking for the other one, and it is not there
    /// afterwards. Once it is confirmed the same pass creates it.
    #[test]
    fn an_unconfirmed_hmm_retirement_refuses_the_external_range_without_the_rm_lock() {
        // SAFETY: the declarations match the test's C side (`tests/kernel-unit/ffi.c`), which keeps both per thread.
        unsafe extern "C" {
            safe fn nv_rs_test_fail_uvm_hmm_range_taken(fail: bool);
            safe fn nv_rs_test_uvm_hmm_ranges_taken() -> u32;
        }
        let _guard = RealFlushGuard;
        let file = alloc_uvm_file();
        let ioctl = |command| range_ioctl(&file, command);
        let ok = ((0, status::OK.0), false);
        assert_eq!(
            file_ioctl(&file, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), false),
            (0, 0)
        );
        // the first one takes the RM node lock to allocate the table
        assert_eq!(ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE), ((0, status::OK.0), true));
        assert_eq!(ioctl(ioctl::UVM_FREE).0, ok.0);
        push_tree(file.0 as usize, 3, TreeHold::Normal);

        let asked = nv_rs_test_uvm_hmm_ranges_taken();
        nv_rs_test_fail_uvm_hmm_range_taken(true);
        for _ in 0..2 {
            assert_eq!(
                ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE),
                ((0, nv_rs_core::rmapi::status::TIMEOUT.0), false)
            );
            let (missing, second_pass) = ioctl(ioctl::UVM_VALIDATE_VA_RANGE);
            assert!(missing.0 == 0 && missing.1 != status::OK.0 && !second_pass, "{missing:x?}");
        }
        nv_rs_test_fail_uvm_hmm_range_taken(false);
        assert_eq!(ioctl(ioctl::UVM_CREATE_EXTERNAL_RANGE), ok);
        assert_eq!(nv_rs_test_uvm_hmm_ranges_taken(), asked + 3, "one tree, asked once per call");
        assert_eq!(ioctl(ioctl::UVM_VALIDATE_VA_RANGE), ok);
    }

    /// A tree that lost its video memory tables refuses nothing: no invalidate removes the PTEs in them. Its
    /// file goes on with its other GPU, a range made before the loss keeps its backing until the tree is gone,
    /// and one made since is freed at once.
    #[test]
    fn a_tree_that_lost_its_tables_does_not_refuse_its_files_ioctls() {
        const LOST_GPU: u32 = 7;
        const GPU: u32 = 9;
        let ok = ((0, status::OK.0), false);
        let _guard = RealFlushGuard;
        let _vid = fake_vid_mem::install(LOST_GPU, 1, 16);
        let file = alloc_uvm_file();
        let owner = file.0 as usize;
        assert_eq!(
            file_ioctl(&file, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), false),
            (0, 0)
        );
        // SAFETY: single-threaded test, which stands in for the holder of both locks; each reference ends with
        // its use.
        let before = unsafe {
            with_rmapi_lock(|| {
                for gpu in [LOST_GPU, GPU] {
                    let tree = push_tree(owner, gpu, TreeHold::Normal);
                    let tree = &mut (&mut *ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice()[tree];
                    assert!(tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
                    // An invalidate both still owe when the video memory goes.
                    tree.tlb_flush_needed = true;
                }
                let (before, _) =
                    push_managed_page(&mut *ptr::addr_of_mut!(MANAGED_RANGES), owner, 0x2_0000_0000);
                nv_rs_uvm_vid_area_lost(LOST_GPU);
                before
            })
        };
        publish_and_schedule_deferred_tlb_drain();
        // answered by the second pass: the first range of the file allocates its table under the RM node lock
        assert_eq!(range_ioctl(&file, ioctl::UVM_CREATE_EXTERNAL_RANGE), ((0, status::OK.0), true));
        assert_eq!(taken_flushes(), [GPU]);

        {
            // SAFETY: as above, for this block.
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            free_managed_range_slot(&mut ranges.as_mut_slice()[before], false);
        }
        // Beside the first one, so the lost tree has directories, but no PTE, for it.
        let since = push_unmapped_page(owner, 0x2_0020_0000);
        assert_eq!(taken_flushes(), [GPU, GPU]);
        assert!(!managed_range(since).pending_free && !managed_range(since).active);
        for _ in 0..2 {
            assert_eq!(range_ioctl(&file, ioctl::UVM_VALIDATE_VA_RANGE), ok);
            assert!(managed_range(before).pending_free && !managed_range(before).cpu_pages.is_null());
        }
        assert!(taken_flushes().is_empty() && !flush_flag());

        // The program unregisters the lost GPU VA space. The GPU was confirmed stopped, so its tree goes at once, and the
        // drain this schedules frees the range.
        let scheduled = drains_scheduled();
        KernelUvmBackend::default().destroy_gpu_va_space(u64::from(LOST_GPU)).unwrap();
        assert_eq!(drains_scheduled(), scheduled + 1);
        assert!(managed_range(before).pending_free && taken_flushes().is_empty());
        // The other GPU gave the range up, and was flushed, when it was closed.
        drain_deferred_tlb_and_frees(true);
        assert!(!managed_range(before).pending_free && taken_flushes().is_empty());
    }

    /// Without a profile, each file's own negotiated RM major decides about the mm (#2376), also in the pass
    /// that holds no RM node lock: `UVM_MM_INITIALIZE` binds the VA space under the major of the VA-space
    /// file, not under the caller's. That major is fixed when the file is opened, so the pass reads no state
    /// of the RM node, and both passes answer the same.
    #[test]
    fn mm_binding_follows_the_va_space_files_rm_major_in_both_passes() {
        let _guard = RealFlushGuard;
        let _mm = MmAssociation::new(None);
        for (va_space_major, caller_major, binds) in [
            (Some(610), None, true),
            (Some(610), Some(580), true),
            (None, Some(610), false),
            (Some(580), Some(610), false),
        ] {
            for rm_lock_held in [false, true] {
                let case = (va_space_major, caller_major, rm_lock_held);
                let (va_space, mm_file) = (alloc_uvm_file(), alloc_uvm_file());
                // SAFETY: both files are initialized, and nothing else uses them; this is the latch of
                // `nv_rs_uvm_file_init` for a process that negotiated that major.
                unsafe {
                    (*va_space.0).latch_init_flags_mask(va_space_major);
                    (*mm_file.0).latch_init_flags_mask(caller_major);
                }
                assert_eq!(
                    file_ioctl(&va_space, ioctl::UVM_INITIALIZE, [0; 0x10], 8, ptr::null_mut(), rm_lock_held),
                    (0, 0)
                );
                // SAFETY: as above.
                assert_eq!(unsafe { nv_rs_uvm_file_mm_enabled(va_space.0) }, binds, "{case:?}");
                let status = if binds { status::OK } else { status::WARN_NOTHING_TO_DO };
                assert_eq!(
                    file_ioctl(&mm_file, ioctl::UVM_MM_INITIALIZE, [0; 8], 4, va_space.0, rm_lock_held),
                    (0, status.0),
                    "{case:?}"
                );
                // SAFETY: as above.
                unsafe {
                    assert_eq!(nv_rs_uvm_file_is_mm(mm_file.0), binds, "{case:?}");
                    assert_eq!(nv_rs_uvm_file_mm_enabled(va_space.0), binds, "{case:?}");
                }
            }
        }
    }

    /// PCI retirement of the GPU whose kept tree held a managed range frees that range's
    /// backing right away; nothing else would schedule a drain for a held range.
    #[test]
    fn pci_retirement_frees_ranges_held_for_its_trees() {
        let _guard = RealFlushGuard;
        // The only tree here: a null device matches it alone (pages are freed without one).
        let dev = ptr::null_mut::<c_void>();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.gpu_id = 3;
        tree.dev = dev;
        tree.hold = TreeHold::Kept;
        assert_eq!(tree.alloc_page(0), Some(0));
        // SAFETY: as in `push_tree`.
        assert_eq!(unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.push(tree), Some(0));
        // the retirement drains both tables itself, so no reference to them is held across it
        let (slot, _) = push_released_page(1, 0x2_0000_0000);
        assert!(managed_range(slot).pending_free);
        // SAFETY: the single test thread stands in for the holder of both locks, and `dev` is only compared.
        unsafe { with_rmapi_lock(|| nv_rs_uvm_retire_gpu_page_trees(dev)) };
        let freed = managed_range(slot);
        assert!(!freed.pending_free && freed.cpu_pages.is_null());
        release_real_flush_fixture();
    }

    /// A destroyed tree drops its retirement id: a range still pending behind another kept tree of
    /// the closed file never matches the next tree in that slot, which belongs to another file.
    #[test]
    fn a_destroyed_tree_drops_its_retirement_id() {
        let mut pools = SemaphorePoolTable::new();
        let mut range = ManagedRange::empty();
        range.closed_owner = 7;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.closed_owner = 7;
        assert_eq!(tree.alloc_page(0), Some(0));
        assert!(range.matches_tree(&tree));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        assert_eq!(tree.closed_owner, 0);
        // The slot's next tree, of another file.
        tree.active = true;
        tree.owner = 2;
        assert!(!range.matches_tree(&tree));
    }

    /// A retirement id still carried by a pending range or a live tree is not handed out
    /// again: a range held for a kept tree could otherwise match another file's tree.
    #[test]
    fn closed_owner_ids_in_use_are_skipped() {
        let _guard = RealFlushGuard;
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let start = NEXT_CLOSED_OWNER.load(core::sync::atomic::Ordering::Relaxed).max(1);
        let (slot, _) = push_managed_page(ranges, 1, 0x2_0000_0000);
        ranges.as_mut_slice()[slot].closed_owner = start;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.closed_owner = start.wrapping_add(1).max(1);
        assert_eq!(tree.alloc_page(0), Some(0));
        assert!(trees.push(tree).is_some());
        NEXT_CLOSED_OWNER.store(start, core::sync::atomic::Ordering::Relaxed);
        let id = next_closed_owner();
        assert_ne!(id, start);
        assert_ne!(id, start.wrapping_add(1).max(1));
        release_real_flush_fixture();
    }

    #[test]
    fn managed_backing_stays_pending_until_a_tlb_flush_is_confirmed() {
        // The drains change both tables, so no reference to them is held across one.
        // SAFETY: the single test thread stands in for the holder of both locks.
        let drain = || unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert_eq!(push_tree(1, 3, TreeHold::Normal), 0);

        // Release flush times out. The worker's first flush does too, and asks to be run again.
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let (slot, cpu_pages) = push_released_page(1, 0x2_0000_0000);
        assert!(drain());
        let kept = managed_range(slot);
        assert!(kept.pending_free && kept.cpu_pages == cpu_pages);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // A confirmed flush frees the page and tells the worker to stop.
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!drain());
        let freed = managed_range(slot);
        assert!(!freed.pending_free && freed.cpu_pages.is_null());
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            MANAGED_FLUSH_TRIES_LEFT.load(core::sync::atomic::Ordering::Acquire),
            MANAGED_FLUSH_WORKER_TRIES
        );
        assert_eq!(TLB_FLUSHES.with(|flushes| flushes.take()), [(3, true); 3]);

        // A flush that keeps failing stops the worker after the bound. The page stays.
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let (stuck, stuck_pages) = push_released_page(1, 0x2_0000_1000);
        for _ in 0..MANAGED_FLUSH_WORKER_TRIES {
            assert!(drain());
        }
        assert!(!drain());
        assert!(!drain());
        let held = managed_range(stuck);
        assert!(held.pending_free && held.cpu_pages == stuck_pages);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // A later free arms the worker again. A confirmed flush then frees what was held.
        let (again, again_pages) = push_released_page(1, 0x2_0000_2000);
        assert!(drain());
        assert!(managed_range(stuck).cpu_pages == stuck_pages);
        assert!(managed_range(again).cpu_pages == again_pages);
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!drain());
        assert!(managed_range(stuck).cpu_pages.is_null());
        assert!(managed_range(again).cpu_pages.is_null());
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // SAFETY: as in `push_tree`; nothing below drains the tables.
        let (trees, ranges) =
            unsafe { (&mut *ptr::addr_of_mut!(PAGE_TREES), &mut *ptr::addr_of_mut!(MANAGED_RANGES)) };
        ranges.clear_and_free();
        let mut pools = SemaphorePoolTable::new();
        trees.as_mut_slice()[0].destroy(&mut pools);
        trees.clear_and_free();
    }

    struct FreeUvmFile(*mut UvmFile);
    impl Drop for FreeUvmFile {
        fn drop(&mut self) {
            // SAFETY: `self.0` was allocated by `nv_rs_uvm_kvzalloc` below, nothing else refers to it any more, and
            // it is freed once. Its tables came from `KernelUvmBackend::table`, so `release` can free them; it does
            // that also when the rest of it fails.
            unsafe {
                let _ = (*self.0).release(&mut KernelUvmBackend::default());
                nv_rs_uvm_kvfree(self.0.cast());
            }
        }
    }
    fn alloc_uvm_file() -> FreeUvmFile {
        // Heap-allocate `UvmFile` (as the kernel C driver does via `kvzalloc`) so we do not
        // overflow the test thread's stack.
        // SAFETY: `nv_rs_uvm_kvzalloc` returns zeroed storage of `nv_rs_uvm_file_size()`
        // bytes (matching `UvmFile`'s alignment) freed once in `FreeUvmFile::drop`.
        let f = unsafe { nv_rs_uvm_kvzalloc(nv_rs_uvm_file_size()) }.cast::<UvmFile>();
        assert!(!f.is_null());
        // SAFETY: `f` is exclusive writable storage of `nv_rs_uvm_file_size()` bytes, which the
        // template also has; the copy is what the C driver hands to `nv_rs_uvm_file_init`.
        unsafe {
            ptr::copy_nonoverlapping(nv_rs_uvm_file_template(), f, 1);
            assert_eq!(nv_rs_uvm_file_init(f), 0);
        }
        FreeUvmFile(f)
    }

    #[test]
    fn uvm_ioctl_without_rm_lock_escalates_when_deferred_tlb_flush_remains_pending() {
        let file_uninit = alloc_uvm_file();
        let file_init = alloc_uvm_file();
        let owner_uninit = file_uninit.0 as usize;
        let owner_init = file_init.0 as usize;

        // Pre-initialize `file_init` and create an empty external range so we verify
        // `UVM_UNMAP_EXTERNAL` and `UVM_FREE` cleanup keep working identically to master
        // even while another file's tree on GPU 3 persistently fails deferred TLB flush.
        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(None));
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        let ext_base = 0x4_0000_0000u64;
        let ext_len = 0x10_0000u64;
        struct StubRegBackend {
            uuid: [u8; 16],
            token: u64,
        }
        impl Backend for StubRegBackend {
            fn table<T: 'static>(
                &mut self,
                len: usize,
                fill: impl Fn() -> T,
            ) -> Option<&'static mut [T]> {
                KernelUvmBackend::default().table(len, fill)
            }
            fn free_table<T: 'static>(&mut self, table: &'static mut [T]) {
                KernelUvmBackend::default().free_table(table);
            }
            fn retain_gpu(
                &mut self,
                uuid: &[u8; 16],
                _: &RmUserObject,
            ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
                if uuid == &self.uuid {
                    Ok(Ok(GpuProperties::for_arch_impl(3, *uuid, 0x170, 0x2)))
                } else {
                    Ok(Err(NvStatus(0x12)))
                }
            }
            fn release_gpu(&mut self, _: u8, _: &[u8; 16]) -> Result<(), Unavailable> {
                Ok(())
            }
            fn create_gpu_va_space(
                &mut self,
                _: u8,
                _: &RmUserObject,
            ) -> Result<Result<nv_rs_core::uvm::va_space::CreatedGpuVaSpace, NvStatus>, Unavailable>
            {
                Ok(Ok(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::New(
                    self.token,
                )))
            }
            fn set_page_directory(&mut self, _: u64) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn destroy_gpu_va_space(&mut self, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn hold_gpu_va_space(&mut self, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn keep_gpu_va_space(&mut self, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn map_external(
                &mut self,
                _: u64,
                _: &RmUserObject,
                _: u64,
                _: u64,
                _: u64,
                _: &MappingAttributes,
            ) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn unmap_external(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn pin_external(
                &mut self,
                _: u32,
                _: u32,
            ) -> Result<Result<u32, NvStatus>, Unavailable> {
                Ok(Ok(1))
            }
            fn managed_unmap_range(&mut self, _: u64, _: u64) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn unpin_external(&mut self, _: u32) -> Result<(), Unavailable> {
                Ok(())
            }
            fn retain_channel(
                &mut self,
                _: u64,
                _: &RmUserObject,
            ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn map_channel_resource(
                &mut self,
                _: u64,
                _: &ChannelResource,
                _: u64,
            ) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn unmap_channel_resource(&mut self, _: u64, _: u64, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn bind_channel(
                &mut self,
                _: u64,
                _: u64,
                _: &[(u32, u64)],
            ) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn stop_channel(
                &mut self,
                _: u64,
                _: bool,
            ) -> Result<nv_rs_core::uvm::va_space::ChannelStop, Unavailable> {
                Ok(nv_rs_core::uvm::va_space::ChannelStop::Stopped)
            }
            fn release_channel(&mut self, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn semaphore_pool_alloc(&mut self, _: u64, _: u64) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn semaphore_pool_map_kernel(&mut self, _: u64, _: u8) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn semaphore_pool_map_user(
                &mut self,
                _: u64,
                _: u64,
                _: Protection,
                _: bool,
            ) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn semaphore_pool_unmap_user(&mut self, _: u64, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
            fn semaphore_pool_map_cpu(&mut self, _: u64) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn semaphore_pool_free(&mut self, _: u64) -> Result<NvStatus, Unavailable> {
                Ok(status::OK)
            }
            fn map_sked_reflected(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, Unavailable> {
                Err(Unavailable("unused in test"))
            }
            fn unmap_sked_reflected(&mut self, _: u64, _: u64, _: u64) -> Result<(), Unavailable> {
                Ok(())
            }
        }

        let gpu3_uuid = [0x33u8; 16];
        let tok_init = (0xc1d0_1111u64 << 32) | 0x0001_0003u64;
        let _tlb_inval_ok = TlbInvalidateGuard::completes();
        {
            let mut init_blk = [0u8; 0x10];
            let mut diag = ExternalMapDiagnostic::default();
            // SAFETY: `file_init.0`, `init_blk`, and `diag` are valid pointers.
            let rc = unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_INITIALIZE,
                    init_blk.as_mut_ptr(),
                    init_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    true,
                )
            };
            assert_eq!(rc, 0);
            assert_eq!(u32::from_le_bytes(init_blk[8..12].try_into().unwrap()), 0);
            // SAFETY: `file_init.0` is initialized and exclusive to this single-threaded test.
            assert!(unsafe { (&*file_init.0).is_va_space() });

            let mut stub = StubRegBackend {
                uuid: gpu3_uuid,
                token: tok_init,
            };
            let mut reg_gpu = [0u8; 0x28];
            reg_gpu[0..16].copy_from_slice(&gpu3_uuid);
            // SAFETY: `file_init.0` is valid and exclusive to this single-threaded test.
            assert_eq!(
                unsafe {
                    (&mut *file_init.0).ioctl(
                        &Environment::PROPRIETARY_BUILD,
                        &mut stub,
                        ioctl::UVM_REGISTER_GPU,
                        &mut reg_gpu,
                        true,
                        None,
                        None,
                        false,
                    )
                },
                Ok(0)
            );
            assert_eq!(u32::from_le_bytes(reg_gpu[0x24..0x28].try_into().unwrap()), 0);

            let mut reg_vas = [0u8; 0x20];
            reg_vas[0..16].copy_from_slice(&gpu3_uuid);
            reg_vas[0x14..0x18].copy_from_slice(&0xc1d0_1111u32.to_le_bytes());
            reg_vas[0x18..0x1c].copy_from_slice(&0x0001_0003u32.to_le_bytes());
            // SAFETY: `file_init.0` is valid and exclusive to this single-threaded test.
            assert_eq!(
                unsafe {
                    (&mut *file_init.0).ioctl(
                        &Environment::PROPRIETARY_BUILD,
                        &mut stub,
                        ioctl::UVM_REGISTER_GPU_VASPACE,
                        &mut reg_vas,
                        true,
                        None,
                        None,
                        false,
                    )
                },
                Ok(0)
            );
            assert_eq!(u32::from_le_bytes(reg_vas[0x1c..0x20].try_into().unwrap()), 0);

            let mut ext_blk = [0u8; 0x18];
            ext_blk[0..8].copy_from_slice(&ext_base.to_le_bytes());
            ext_blk[8..16].copy_from_slice(&ext_len.to_le_bytes());
            // SAFETY: `file_init.0`, `ext_blk`, and `diag` are valid pointers.
            let rc_ext = unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_CREATE_EXTERNAL_RANGE,
                    ext_blk.as_mut_ptr(),
                    ext_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    true, // it allocates the range table
                )
            };
            assert_eq!(rc_ext, 0);
            assert_eq!(u32::from_le_bytes(ext_blk[16..20].try_into().unwrap()), 0);

            let map_route = ioctl::route_of(ioctl::UVM_MAP_EXTERNAL_ALLOCATION).unwrap();
            let mut map_blk = std::vec![0u8; map_route.size];
            map_blk[0..8].copy_from_slice(&ext_base.to_le_bytes());
            map_blk[8..16].copy_from_slice(&ext_len.to_le_bytes());
            map_blk[0x18..0x28].copy_from_slice(&gpu3_uuid);
            map_blk[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // ReadWrite
            map_blk[0x2418..0x2420].copy_from_slice(&1u64.to_le_bytes());
            map_blk[0x2424..0x2428].copy_from_slice(&0xc1d0_1111u32.to_le_bytes());
            map_blk[0x2428..0x242c].copy_from_slice(&0x0002_0003u32.to_le_bytes());
            // SAFETY: `file_init.0` is valid and exclusive to this single-threaded test.
            assert_eq!(
                unsafe {
                    (&mut *file_init.0).ioctl(
                        &Environment::PROPRIETARY_BUILD,
                        &mut stub,
                        ioctl::UVM_MAP_EXTERNAL_ALLOCATION,
                        &mut map_blk,
                        true,
                        None,
                        None,
                        false,
                    )
                },
                Ok(0)
            );
            assert_eq!(
                u32::from_le_bytes(
                    map_blk[map_route.status..map_route.status + 4]
                        .try_into()
                        .unwrap()
                ),
                0
            );
            // SAFETY: `file_init.0` is valid and exclusive to this single-threaded test.
            assert!(unsafe { (&*file_init.0).external_object(ext_base, ext_len).is_some() });
        }

        // Scope every borrow of global `PAGE_TREES` / `MANAGED_RANGES` strictly outside calls
        // to `free_managed_range_slot`, `drain_deferred_tlb_needs_escalation`, and
        // `nv_rs_uvm_file_ioctl` so mutable references never overlap.
        let (slot, cpu_pages) = {
            // SAFETY: Kernel unit tests run serially (`--test-threads=1`); no other reference
            // to `PAGE_TREES` or `MANAGED_RANGES` is live in this block.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            // SAFETY: Same single-threaded exclusivity invariant for `MANAGED_RANGES`.
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            for (idx, (owner, gpu_id, token)) in
                [(owner_uninit, 3u32, 0u64), (owner_init, 3u32, tok_init)]
                    .into_iter()
                    .enumerate()
            {
                let mut tree = SysmemPageTree::new();
                tree.active = true;
                tree.owner = owner;
                tree.gpu_id = gpu_id;
                tree.token = token;
                assert_eq!(tree.alloc_page(0), Some(0));
                assert_eq!(trees.push(tree), Some(idx));
            }
            push_managed_page(ranges, owner_uninit, 0x2_0000_0000)
        };

        // Simulate `vma_close` / `.mmap` deferring a GPU TLB flush on `owner_uninit`'s tree on
        // GPU 3 (e.g. trylock contended while another thread holds the RM lock).
        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(Some(owner_uninit)));
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        {
            // SAFETY: Single-threaded test; `free_managed_range_slot` accesses `PAGE_TREES`
            // (not `MANAGED_RANGES`), and the `ranges` borrow ends at the closing brace.
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            free_managed_range_slot(&mut ranges.as_mut_slice()[slot], false);
            assert!(ranges.as_slice()[slot].pending_free);
        }
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // Phase 1 (`rm_lock_held = false`): `owner_uninit` owns the pending deferred TLB flush,
        // so `owner_uninit` escalates (`rc == 1`) without mutating file state or freeing its
        // quarantined backing — whereas distinct owner `owner_init` does NOT escalate for
        // `owner_uninit`'s persistent flush failure.
        assert!(drain_deferred_tlb_needs_escalation(owner_uninit, 0, false));
        assert!(
            !drain_deferred_tlb_needs_escalation(owner_init, 0, false),
            "unrelated owner must not escalate for another owner's persistent flush failure"
        );
        // Cross-file `mm_other = owner_uninit` DOES escalate because the referenced file has a
        // pending flush.
        assert!(drain_deferred_tlb_needs_escalation(
            owner_init,
            owner_uninit,
            false
        ));
        let mut init_blk = [0u8; 0x10];
        let mut diag = ExternalMapDiagnostic::default();
        // SAFETY: `file_uninit.0`, `init_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_uninit.0,
                    ioctl::UVM_INITIALIZE,
                    init_blk.as_mut_ptr(),
                    init_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    false,
                )
            },
            1,
            "contended deferred TLB flush on owning file's RM-lock-free pass must escalate to RM lock"
        );
        // SAFETY: `file_uninit.0` is valid and exclusive to this single-threaded test.
        assert!(!unsafe { (&*file_uninit.0).is_va_space() });
        {
            // SAFETY: Single-threaded test; no drain call is active during this read.
            let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
            assert!(ranges.as_slice()[slot].pending_free);
            assert_eq!(ranges.as_slice()[slot].cpu_pages, cpu_pages);
        }

        // Regression: an already-unlocked metadata ioctl (`0x48` UVM_VALIDATE_VA_RANGE) on
        // distinct owner `file_init` completes immediately under `rm_lock_held = false` WITHOUT
        // escalating to the global RM lock, even while `owner_uninit` has a persistent flush
        // failure on GPU 3 and trylock flushes are contended.
        let mut val_blk = [0u8; 0x18];
        val_blk[0..8].copy_from_slice(&ext_base.to_le_bytes());
        val_blk[8..16].copy_from_slice(&ext_len.to_le_bytes());
        // SAFETY: `file_init.0`, `val_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_VALIDATE_VA_RANGE,
                    val_blk.as_mut_ptr(),
                    val_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    false,
                )
            },
            0,
            "unrelated owner's UVM_VALIDATE_VA_RANGE (0x48) must complete without RM escalation"
        );
        assert_eq!(
            u32::from_le_bytes(val_blk[16..20].try_into().unwrap()),
            status::OK.0
        );

        // Persistent sibling flush failure on GPU 3: `file_init`'s `UVM_UNMAP_EXTERNAL` on its
        // active external mapping escalates strictly because `try_unmap_external_without_rm`
        // detects the overlapping mapping, then succeeds under `rm_lock_held = true` (`OK`,
        // removing `external_object()`). Afterward, `UVM_FREE` on the now-empty range completes
        // directly on the RM-free fast path (`rm_lock_held = false`) without escalating, while
        // `owner_uninit`'s quarantined backing stays protected and `owner_init`'s unrelated tree
        // is never spuriously swept by deferred drains.
        let mut unmap_blk = [0u8; 0x28];
        unmap_blk[0..8].copy_from_slice(&ext_base.to_le_bytes());
        unmap_blk[8..16].copy_from_slice(&ext_len.to_le_bytes());
        unmap_blk[16..32].copy_from_slice(&gpu3_uuid);
        // SAFETY: `file_init.0`, `unmap_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_UNMAP_EXTERNAL,
                    unmap_blk.as_mut_ptr(),
                    unmap_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    false,
                )
            },
            1,
            "active external mapping escalates UVM_UNMAP_EXTERNAL to RM lock"
        );
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        // SAFETY: `file_init.0`, `unmap_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_UNMAP_EXTERNAL,
                    unmap_blk.as_mut_ptr(),
                    unmap_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    true,
                )
            },
            0,
            "escalated UVM_UNMAP_EXTERNAL must succeed instead of failing with -EIO"
        );
        assert_eq!(
            u32::from_le_bytes(unmap_blk[32..36].try_into().unwrap()),
            status::OK.0,
            "valid UVM_UNMAP_EXTERNAL must return NV_OK"
        );
        // SAFETY: `file_init.0` is valid and exclusive to this single-threaded test.
        assert!(
            unsafe { (&*file_init.0).external_object(ext_base, ext_len).is_none() },
            "valid UVM_UNMAP_EXTERNAL must remove the external mapping"
        );
        // Deferred drain only revisited `owner_uninit`'s tree (which owns `pending_free`), never
        // `owner_init`'s unrelated healthy tree (so exactly 1 flush attempt, not 2).
        assert_eq!(
            TLB_FLUSHES.with(|flushes| flushes.take()),
            std::vec![(3, true)],
            "unrelated healthy tree must not be swept by deferred drain retry"
        );

        let mut free_blk = [0u8; 0x18];
        free_blk[0..8].copy_from_slice(&ext_base.to_le_bytes());
        free_blk[8..16].copy_from_slice(&ext_len.to_le_bytes());
        // SAFETY: `file_init.0`, `free_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_FREE,
                    free_blk.as_mut_ptr(),
                    free_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    false,
                )
            },
            0,
            "RM-free UVM_FREE on emptied external range must succeed without escalating when only another owner's flush fails"
        );
        assert_eq!(u32::from_le_bytes(free_blk[16..20].try_into().unwrap()), 0);
        // Second UVM_FREE confirms the range was genuinely removed (also RM-lock-free).
        // SAFETY: `file_init.0`, `free_blk`, and `diag` are valid pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_ioctl(
                    file_init.0,
                    ioctl::UVM_FREE,
                    free_blk.as_mut_ptr(),
                    free_blk.len(),
                    true,
                    ptr::null_mut(),
                    false,
                    &mut diag,
                    false,
                )
            },
            0
        );
        assert_eq!(
            u32::from_le_bytes(free_blk[16..20].try_into().unwrap()),
            status::INVALID_ADDRESS.0
        );

        let tok_gpu3 = (0xc1d0_9903u64 << 32) | 0x0001_0003u64;
        assert!(matches!(
            alloc_tree(tok_gpu3, 3),
            Ok(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::New(t)) if t == tok_gpu3
        ));
        {
            // Quarantined backing from `owner_uninit` MUST stay pinned while flush still fails.
            // SAFETY: Single-threaded test; no drain call is active during this read.
            let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
            assert!(ranges.as_slice()[slot].pending_free);
            assert_eq!(ranges.as_slice()[slot].cpu_pages, cpu_pages);
        }
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // Phase 2 (`rm_lock_held = true`) once GPU 3 recovers: blocking flush succeeds, frees
        // `pending_free` backing, clears `TLB_FLUSH_PENDING`, and completes `UVM_INITIALIZE`.
        TLB_FLUSH_FAIL_OWNER.with(|o| o.set(None));
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        // SAFETY: `file_uninit.0`, `init_blk`, and `diag` are valid pointers.
        let rc_ok = unsafe {
            nv_rs_uvm_file_ioctl(
                file_uninit.0,
                ioctl::UVM_INITIALIZE,
                init_blk.as_mut_ptr(),
                init_blk.len(),
                true,
                ptr::null_mut(),
                false,
                &mut diag,
                true,
            )
        };
        assert_eq!(rc_ok, 0);
        assert_eq!(u32::from_le_bytes(init_blk[8..12].try_into().unwrap()), 0);
        // SAFETY: `file_uninit.0` is valid and exclusive to this single-threaded test.
        assert!(unsafe { (&*file_uninit.0).is_va_space() });
        {
            // SAFETY: Single-threaded test; no drain call is active during this read.
            let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
            assert!(!ranges.as_slice()[slot].pending_free);
            assert!(ranges.as_slice()[slot].cpu_pages.is_null());
        }
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // Fast path: with `TLB_FLUSH_PENDING == false`, an RM-free ioctl skips scanning/flushing.
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        assert!(!drain_deferred_tlb_needs_escalation(owner_uninit, 0, false));
        assert!(TLB_FLUSHES.with(|flushes| flushes.take()).is_empty());

        // Non-blocking drain success: when a tree owes a deferred flush and trylock succeeds,
        // `tlb_flush_needed` and `TLB_FLUSH_PENDING` clear with no RM-lock escalation.
        {
            // SAFETY: Single-threaded test; no other reference to `PAGE_TREES` exists.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            trees.as_mut_slice()[0].tlb_flush_needed = true;
        }
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!drain_deferred_tlb_needs_escalation(owner_uninit, 0, false));
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        {
            // SAFETY: Single-threaded test; no other reference to `PAGE_TREES` exists.
            let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
            assert!(!trees.as_slice()[0].tlb_flush_needed);
        }
        assert_eq!(
            TLB_FLUSHES.with(|flushes| flushes.take()),
            std::vec![(3, false)],
            "non-blocking drain must flush only the single tree marked tlb_flush_needed"
        );

        // Slot-reuse regression: a tree closed while retiring (`closed_owner != 0`) that is
        // later destroyed and reused via `SysmemPageTree::init` for a new live owner must reset
        // `closed_owner` to 0 so the reused slot receives blocking flush escalation on failure,
        // while still excluding genuinely closed (`closed_owner != 0`) retiring trees.
        {
            let mut pools = SemaphorePoolTable::new();
            // SAFETY: Single-threaded test; no other reference to `PAGE_TREES` or
            // `CURRENT_UVM_FILE` exists.
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                trees.as_mut_slice()[0].closed_owner = 77;
                trees.as_mut_slice()[0].tlb_flush_needed = true;
                trees.as_mut_slice()[0].drain_flush_failed = true;
                trees.as_mut_slice()[0].flush_failure_known = true;
                trees.as_mut_slice()[0].destroy(&mut pools);
                assert_eq!(trees.as_slice()[0].closed_owner, 0);
                assert_eq!(trees.as_slice()[0].owner, 0);
                assert!(!trees.as_slice()[0].tlb_flush_needed);
                assert!(!trees.as_slice()[0].drain_flush_failed);
                assert!(!trees.as_slice()[0].flush_failure_known);

                // Even if an inactive slot still carried a nonzero `closed_owner`, `init`
                // itself must clear it when starting a new tree lifetime.
                trees.as_mut_slice()[0].closed_owner = 91;
                *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner_init;
                assert!(trees.as_mut_slice()[0].init(0xfeed_c0de, 3, 0));
                *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
                assert_eq!(trees.as_slice()[0].owner, owner_init);
                assert_eq!(trees.as_slice()[0].closed_owner, 0);
                trees.as_mut_slice()[0].tlb_flush_needed = true;
            }
        }
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        assert!(
            drain_deferred_tlb_needs_escalation(owner_init, 0, false),
            "reused page-tree slot must escalate blocking flush retry for its new live owner"
        );
        // Marking the slot closed (`closed_owner != 0`) excludes it from live-owner escalation.
        {
            // SAFETY: Single-threaded test; no other reference to `PAGE_TREES` exists.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            trees.as_mut_slice()[0].closed_owner = 92;
        }
        assert!(
            !drain_deferred_tlb_needs_escalation(owner_init, 0, false),
            "tree belonging to a closed retiring file must remain excluded from live-owner escalation"
        );
        TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);

        {
            // SAFETY: Single-threaded test cleanup; no other references to `MANAGED_RANGES`
            // or `PAGE_TREES` exist.
            let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
            ranges.clear_and_free();
            // SAFETY: Same single-threaded test cleanup invariant for `PAGE_TREES`.
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let mut pools = SemaphorePoolTable::new();
            for tree in trees.as_mut_slice().iter_mut() {
                tree.destroy(&mut pools);
            }
            trees.clear_and_free();
        }
    }

    fn push_managed_page(
        ranges: &mut KernelVec<ManagedRange>,
        owner: usize,
        base: u64,
    ) -> (usize, *mut *mut c_void) {
        // SAFETY: a zeroed allocation of one page pointer, which the range frees.
        let cpu_pages =
            unsafe { nv_rs_uvm_kvzalloc(mem::size_of::<*mut c_void>()) }.cast::<*mut c_void>();
        let (mut phys, mut cpu) = (0, ptr::null_mut());
        // SAFETY: both out-pointers are valid for writes.
        assert_eq!(unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) }, 0);
        // SAFETY: the array allocated above has room for one pointer.
        unsafe { cpu_pages.write(cpu) };
        let range = ManagedRange {
            active: true,
            pending_free: false,
            unmap_pending: false,
            unheld_unmap_pending: false,
            removed_from: BlockPageMask::empty(),
            vid_losses: vid_losses(),
            owner,
            closed_owner: 0,
            base,
            pages: 1,
            cpu_pages,
        };
        (ranges.push(range).unwrap(), cpu_pages)
    }

    /// Drops the real-flush flag, releases a page the drain kept, and clears the globals these tests use.
    struct RealFlushGuard;
    impl Drop for RealFlushGuard {
        fn drop(&mut self) {
            release_real_flush_fixture();
        }
    }

    fn release_real_flush_fixture() {
        // Lift test holds first and release ranges a test left active, so the drain below
        // frees their pages instead of the records being cleared under them.
        // SAFETY: single-threaded test; each reference in this function ends before the next one to the same table, and
        // before the drain, which uses both.
        for tree in unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) }.iter_mut() {
            if managed_teardown_blocked(tree) {
                tree.hold = TreeHold::Normal;
            }
        }
        // SAFETY: as above; `free_managed_range_slot` itself borrows only `PAGE_TREES`.
        for slot in unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.iter_mut() {
            free_managed_range_slot(slot, true);
        }
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(false));
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        TLB_FLUSH_FAIL_OWNER.with(|owner| owner.set(None));
        TLB_FLUSH_FAIL_GPU.with(|gpu| gpu.set(None));
        arm_managed_flush_worker();
        // SAFETY: the test thread stands in for the holder of both locks.
        let _ = unsafe { nv_rs_uvm_drain_deferred_frees() };
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        // SAFETY: as above.
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        ranges.clear_and_free();
        // SAFETY: as above.
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut pools = SemaphorePoolTable::new();
        for tree in trees.as_mut_slice() {
            if tree.active {
                tree.destroy(&mut pools);
            }
        }
        trees.clear_and_free();
        crate::ga10x::reset_slots_for_test();
        TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
    }

    /// An active tree plus one managed page already waiting on a confirmed flush for `owner`.
    fn stage_pending_managed_for_owner(gpu_id: u32, owner: usize) -> *mut *mut c_void {
        // SAFETY: single-threaded test, and no caller holds a reference to either table.
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        // SAFETY: as above.
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        assert!(trees.is_empty() && ranges.is_empty());
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.gpu_id = gpu_id;
        // As `free_managed_range_slot` leaves it: the PTEs are gone and the invalidate was not confirmed.
        tree.tlb_flush_needed = true;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = 0x1000;
        assert_eq!(trees.push(tree), Some(0));
        let (slot, pages) = push_managed_page(ranges, owner, 0x2_0000_0000);
        let range = &mut ranges.as_mut_slice()[slot];
        range.active = false;
        range.pending_free = true;
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        arm_managed_flush_worker();
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        pages
    }

    fn stage_pending_managed(gpu_id: u32) -> *mut *mut c_void {
        stage_pending_managed_for_owner(gpu_id, 1)
    }

    fn pending_page_kept(pages: *mut *mut c_void) -> bool {
        let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let kept = ranges.as_slice()[0];
        kept.pending_free
            && kept.cpu_pages == pages
            && TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire)
            && TLB_FLUSHES.with(|flushes| flushes.borrow().is_empty())
    }

    #[test]
    fn unconfirmed_none_flush_keeps_tlb_pending_and_managed_backing() {
        const GPU: u32 = 0x00e1;
        let _guard = RealFlushGuard;
        crate::ga10x::reset_slots_for_test();
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));

        // No GA10x slot: `ga10x_flush` is `None`, and there is no pre-GSP engine to flush.
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);

        // Slot left ACTIVE (`ENDING`) and the stop is not finished. Same rule.
        release_real_flush_fixture();
        crate::ga10x::set_gsp_slot_for_test(GPU, false);
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);

        // A FREE slot is not a confirmed flush. Same rule.
        release_real_flush_fixture();
        crate::ga10x::set_gsp_slot_for_test(GPU, true);
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);
    }

    #[test]
    fn a_file_table_is_filled_and_an_allocation_failure_gives_none() {
        let mut backend = KernelUvmBackend::default();
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert!(backend.table(4, || 7u64).is_none());
        }
        let table = backend.table(16384, || Some(7u64)).unwrap();
        assert!(table.len() == 16384 && table.iter().all(|entry| *entry == Some(7)));
        backend.free_table(table);
    }

    static mut FILE_CLOSE_FIXTURE: UvmFile = UvmFile::new();

    /// Unconfirmed flush keeps the page. `nv_rs_uvm_file_release` returns it only once the tree
    /// is retired: `release_file` ends in `drain_deferred_tlb_and_frees`, which frees pending
    /// backing when no active tree still fails its flush. A completed close reaches
    /// `SysmemPageTree::destroy` only after that flush is confirmed, so release while the tree
    /// is still active must keep the page.
    #[test]
    fn unconfirmed_flush_keeps_backing_and_file_close_releases_it() {
        const GPU: u32 = 0x00e1;
        let _guard = RealFlushGuard;
        crate::ga10x::reset_slots_for_test();
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let file_ptr = ptr::addr_of_mut!(FILE_CLOSE_FIXTURE);
        let pages = stage_pending_managed_for_owner(GPU, file_ptr as usize);
        assert!(unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );

        unsafe { nv_rs_uvm_file_release(file_ptr) };
        // Release keeps the tree (`Kept`): the range now waits for its retirement, which needs a
        // confirmed invalidate, so it no longer keeps the global flush flag set.
        let kept = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.as_slice()[0];
        assert!(
            kept.pending_free && kept.cpu_pages == pages,
            "file release freed backing while its tree was still active"
        );
        {
            let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
            let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
            assert_eq!(trees.as_slice()[0].owner, KEPT_OWNER);
            assert_ne!(trees.as_slice()[0].closed_owner, 0);
            assert_eq!(ranges.as_slice()[0].owner, KEPT_OWNER);
            assert_eq!(
                ranges.as_slice()[0].closed_owner,
                trees.as_slice()[0].closed_owner
            );
        }

        {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
            trees.as_mut_slice()[0].destroy(pools);
        }
        unsafe { nv_rs_uvm_file_release(file_ptr) };
        let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let freed = ranges.as_slice()[0];
        assert!(
            !freed.pending_free && freed.cpu_pages.is_null(),
            "file close did not release backing"
        );
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn pending_split_invalidate_is_isolated_per_pde0_slot_and_clears_on_root_invalidate() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Populate two distinct PDE0 windows: slot 0 (`va_a = 0`) with a 2 MiB PTE, and
        // slot 1 (`va_b = 2 MiB`) with an existing 4 KiB subtable. Also a 3rd window (`va_c = 4 MiB`).
        let va_a = 0u64;
        let va_b = PAGE_2M;
        let va_c = 2 * PAGE_2M;
        assert_eq!(
            tree.write_pte_2m(
                va_a,
                mmu_v2::make_pte_4k_kind(
                    0x10_0000,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                ),
            ),
            HugeMapResult::Mapped
        );
        assert!(tree.write_pte_4k(
            va_b,
            mmu_v2::make_pte_4k_kind(
                0x20_0000,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            ),
        ));
        assert_eq!(
            tree.write_pte_2m(
                va_c,
                mmu_v2::make_pte_4k_kind(
                    0x30_0000,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                ),
            ),
            HugeMapResult::Mapped
        );

        let p0 = tree.find_dir0(va_a).unwrap();
        let slot_a = tree.indices(va_a).3;
        let slot_b = tree.indices(va_b).3;
        let slot_c = tree.indices(va_c).3;
        assert_ne!(slot_a, slot_b);
        assert_ne!(slot_a, slot_c);

        // Simulate a failed 2nd split invalidate on slot A only.
        tree.set_pending_split_slot(p0, slot_a, true);
        assert!(tree.pending_split_slot(p0, slot_a));
        assert!(!tree.pending_split_slot(p0, slot_b));

        // Replayable-fault style write (`SplitTlb::Unavailable`) into unrelated slot B's 4 KiB
        // table must succeed without requiring split privileges.
        assert!(tree.map_page_4k_in(
            va_b + PAGE_4K,
            0x20_1000,
            Protection::ReadWriteAtomic,
            false,
            SplitTlb::Unavailable,
        ));
        assert!(tree.pending_split_slot(p0, slot_a));

        // Unmapping the whole window of unrelated slot C, which has no table, leaves slot A pending.
        assert!(tree.unmap_range_in(va_c, PAGE_2M, SplitTlb::Unavailable));
        assert_eq!(tree.read64(p0, u32::from(slot_c) * 16), Some(0));
        assert!(tree.pending_split_slot(p0, slot_a));

        // A successful root-level invalidate clears all pending split slots together.
        tree.clear_all_pending_splits();
        assert!(!tree.pending_split_slot(p0, slot_a));
        assert!(!tree.has_pending_splits);
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn detached_quarantine_stays_blocked_after_tlb_flush_and_unconfirmed_unset_holds_tree() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Unconfirmed UNSET during quarantine keeps the VA space held, sets tlb_rollback_pending,
        // and blocks ensure_ready() even after a TLB flush clears tlb_rollback_pending.
        let outcome = quarantine_tree_with(&mut tree, true, |_, _, _| status::BUSY_RETRY);
        assert_eq!(outcome, QuarantineOutcome::UnconfirmedUnset);
        assert_eq!(tree.hold, TreeHold::Unstopped);
        assert!(tree.tlb_rollback_pending);
        assert!(!tree.pdb_detached);
        assert!(tree.quarantine_unset_pending);
        assert!(tree.is_quarantined());
        tree.tlb_rollback_pending = false;
        assert!(tree.is_quarantined());
        assert_eq!(tree.ensure_ready(), Err(status::INVALID_STATE));
        assert!(!retry_live_quarantine_unset(&mut tree, |_, _, _| {
            status::BUSY_RETRY
        }));
        assert!(tree.quarantine_unset_pending);
        assert!(retry_live_quarantine_unset(&mut tree, |_, _, _| status::OK));
        assert!(tree.pdb_detached);
        assert!(!tree.quarantine_unset_pending);

        // Teardown ownership (`finish_va_space_removal`) and kept ownership (`close_owner`)
        // clear `quarantine_unset_pending` so live-quarantine retry never runs on `token == 0`.
        tree.pdb_detached = false;
        tree.quarantine_unset_pending = true;
        tree.finish_va_space_removal(
            status::OK,
            &mut pools,
            |_, _, _, _| true,
            |_, _| Ok(()),
        );
        assert!(!tree.quarantine_unset_pending);
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(retry_live_quarantine_unset(
            &mut tree,
            |_, _, _| unreachable!()
        ));

        tree.hold = TreeHold::Unstopped;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        tree.quarantine_unset_pending = true;
        assert!(!tree.close_owner(&mut pools, |_, _| Ok(())));
        assert!(!tree.quarantine_unset_pending);
        assert_eq!(tree.hold, TreeHold::Kept);
        assert!(retry_live_quarantine_unset(
            &mut tree,
            |_, _, _| unreachable!()
        ));

        // Confirmed UNSET detaches the PDB: clearing tlb_rollback_pending alone does NOT reopen
        // the VA space (`ensure_ready` still rejects until `pdb_detached` is cleared by rebind).
        tree.hold = TreeHold::Normal;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        let outcome2 = quarantine_tree_with(&mut tree, true, |_, _, _| status::OK);
        assert_eq!(outcome2, QuarantineOutcome::Confirmed);
        assert!(tree.pdb_detached);
        assert!(!tree.quarantine_unset_pending);
        assert!(tree.tlb_rollback_pending);
        tree.tlb_rollback_pending = false;
        assert!(tree.is_quarantined());
        assert_eq!(tree.ensure_ready(), Err(status::INVALID_STATE));
        tree.pdb_detached = false;
        assert_eq!(tree.ensure_ready(), Ok(()));

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn partial_map_peer_bar1_failure_uses_checked_rollback() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let _attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 0,
            caching_type: 0,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        // Normal 4 KiB BAR1 mapping works and returns Ok(()), leaving flush to checked rollback helper.
        assert_eq!(
            map_peer_bar1(&mut tree, 0, 0x10_0000, PAGE_4K, Protection::ReadWrite),
            Ok(())
        );
        assert_ne!(read_pte(&tree, 0), 0);
        // Simulate failed flush on completion -> PTE is cleared and tree marked pending.
        let st = finish_or_rollback_external_map_with(&mut tree, 0, PAGE_4K, None, |_| {
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, 0), 0);
        assert!(tree.tlb_rollback_pending);

        // Inactive tree fails write_pte_4k on first page and returns (0, NO_MEMORY).
        tree.active = false;
        assert_eq!(
            map_peer_bar1(&mut tree, 0, 0x10_0000, PAGE_4K, Protection::ReadWrite),
            Err((0, status::NO_MEMORY))
        );

        tree.active = true;
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn external_map_rollback_tracks_failed_flush_and_recovers_on_next_flush() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let va = 0u64;
        let pte = mmu_v2::make_pte_4k_kind(
            0x40_0000,
            false,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert!(tree.write_pte_4k(va, pte));

        // Single timeout: initial flush fails, rollback flush succeeds -> PTE cleared, not pending.
        let st = finish_or_rollback_external_map_with(&mut tree, va, PAGE_4K, None, {
            let mut calls = 0;
            move |_| {
                calls += 1;
                if calls == 1 {
                    Err(nv_rs_core::rmapi::status::TIMEOUT)
                } else {
                    Ok(())
                }
            }
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(!tree.tlb_rollback_pending);

        // Double timeout: initial + rollback flushes both fail -> PTE cleared, tree blocked.
        assert!(tree.write_pte_4k(va, pte));
        let st = finish_or_rollback_external_map_with(&mut tree, va, PAGE_4K, None, |_| {
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(tree.tlb_rollback_pending);

        // Partial map failure followed by failed rollback flush also blocks further tree use.
        assert!(tree.write_pte_4k(va, pte));
        let st = finish_or_rollback_external_map_with(
            &mut tree,
            va,
            PAGE_4K,
            Some(status::NO_MEMORY),
            |_| Err(nv_rs_core::rmapi::status::TIMEOUT),
        );
        assert_eq!(st, status::NO_MEMORY);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(tree.tlb_rollback_pending);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn batched_sysmem_and_vram_4k_maps_span_windows_and_rollback_cleanly() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // 1. Cross a 2 MiB window boundary starting at an unaligned offset (0x1f_8000):
        //    first window takes 8 pages (0x1f_8000..0x20_0000), second window takes 70 pages.
        let mut dma_buf = [0u64; 512];
        let base = PAGE_2M - 8 * PAGE_4K;
        let total_pages = 78u64;
        let length = total_pages * PAGE_4K;
        let mut batch_lens = [0usize; 4];
        let mut batch_count = 0usize;
        let res = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            length,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |start, out| {
                batch_lens[batch_count] = out.len();
                batch_count += 1;
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x1_0000_0000 + (start + i as u64) * PAGE_4K;
                }
                0
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(batch_count, 2);
        assert_eq!(&batch_lens[..2], &[8, 70]);
        for i in 0..total_pages {
            let expected = mmu_v2::make_pte_4k_kind(
                0x1_0000_0000 + i * PAGE_4K,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, base + i * PAGE_4K), expected);
        }
        // Untouched neighbors on both sides remain 0.
        assert_eq!(read_pte(&tree, base - PAGE_4K), 0);
        assert_eq!(read_pte(&tree, base + length), 0);

        // 2. Mid-range DMA lookup failure reports the published prefix before the window that failed:
        //    (a) a staged 2 MiB window is written before the error returns, so mapped_bytes == 2 MiB;
        //    (b) an unaligned sub-2 MiB prefix was written directly, so mapped_bytes == 511 * 4 KiB.
        let base2 = 4 * PAGE_2M;
        let mut call_idx = 0usize;
        let err = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base2,
            600 * PAGE_4K,
            0,
            Protection::ReadWrite,
            true,
            mmu_v2::PTE_KIND_PITCH,
            |start, out| {
                call_idx += 1;
                if call_idx == 2 {
                    return status::INVALID_ARGUMENT.0;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x2_0000_0000 + (start + i as u64) * PAGE_4K;
                }
                0
            },
        );
        assert_eq!(
            err,
            Err(ExternalHostMapFailure {
                status: status::INVALID_ARGUMENT,
                stage: c"host-dma",
                mapped_bytes: PAGE_2M,
            })
        );
        let (p0_2, i0_2) = tree.pde0_of(base2).unwrap();
        assert_ne!(tree.read64(p0_2, u32::from(i0_2) * 16).unwrap(), 0);
        assert!(tree.find_child(p0_2, i0_2).is_none());

        let base2_sub = 6 * PAGE_2M + PAGE_4K;
        let mut call_idx2 = 0usize;
        let err_sub = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base2_sub,
            600 * PAGE_4K,
            0,
            Protection::ReadWrite,
            true,
            mmu_v2::PTE_KIND_PITCH,
            |start, out| {
                call_idx2 += 1;
                if call_idx2 == 2 {
                    return status::INVALID_ARGUMENT.0;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x2_4000_0000 + (start + i as u64) * PAGE_4K;
                }
                0
            },
        );
        assert_eq!(
            err_sub,
            Err(ExternalHostMapFailure {
                status: status::INVALID_ARGUMENT,
                stage: c"host-dma",
                mapped_bytes: 511 * PAGE_4K,
            })
        );
        assert_ne!(read_pte(&tree, base2_sub), 0);

        // 3. Partial unmap across the 2 MiB window boundary zeroes only [start..end) via zero64_batch.
        tree.unmap_range(base + 2 * PAGE_4K, 10 * PAGE_4K);
        assert_ne!(read_pte(&tree, base), 0);
        assert_ne!(read_pte(&tree, base + PAGE_4K), 0);
        for i in 2..12u64 {
            assert_eq!(read_pte(&tree, base + i * PAGE_4K), 0);
        }
        assert_ne!(read_pte(&tree, base + 12 * PAGE_4K), 0);

        // 4. Batched VRAM 4 KiB run (>64 pages, local and peer VRAM) writes exact PTEs.
        let vram_va = 8 * PAGE_2M + 3 * PAGE_4K;
        let written = map_vram_4k_run(
            &mut tree,
            vram_va,
            0x8000_0000,
            130,
            false,
            0,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        )
        .unwrap();
        assert_eq!(written, 130);
        for i in 0..130u64 {
            let expected = mmu_v2::make_pte_4k_kind(
                0x8000_0000 + i * PAGE_4K,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, vram_va + i * PAGE_4K), expected);
        }
        let peer_va = 10 * PAGE_2M;
        let peer_written = map_vram_4k_run(
            &mut tree,
            peer_va,
            0x9000_0000,
            70,
            true,
            2,
            Protection::ReadWrite,
            false,
            mmu_v2::PTE_KIND_PITCH,
        )
        .unwrap();
        assert_eq!(peer_written, 70);
        for i in 0..70u64 {
            let expected = mmu_v2::make_pte_peer_4k_kind(
                0x9000_0000 + i * PAGE_4K,
                2,
                Protection::ReadWrite,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, peer_va + i * PAGE_4K), expected);
        }

        // Full 2 MiB unmap clears all 512 entries of the 4 KiB table via zero64_batch.
        tree.unmap_range(peer_va, PAGE_2M);
        for i in 0..70u64 {
            assert_eq!(read_pte(&tree, peer_va + i * PAGE_4K), 0);
        }

        // 5. Partial unmap under a valid 2 MiB PTE still records unmapped pages (pde0_split contract),
        //    and full 2 MiB unmap clears both PDE0 halves via zero64_batch(2) and drops the record.
        let huge_va = 12 * PAGE_2M;
        let huge_pte = mmu_v2::make_pte_4k_kind(
            0x4000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(tree.write_pte_2m(huge_va, huge_pte), HugeMapResult::Mapped);
        tree.unmap_range(huge_va + 5 * PAGE_4K, 3 * PAGE_4K);
        let p0 = tree.find_dir0(huge_va).expect("pde0 dir");
        let i0 = tree.indices(huge_va).3;
        let rec = tree.unmapped_record(p0, i0).expect("unmapped record");
        assert_eq!(
            tree.unmapped.as_slice()[rec].pages[0],
            (1 << 5) | (1 << 6) | (1 << 7)
        );
        tree.unmap_range(huge_va, PAGE_2M);
        assert_eq!(tree.read64(p0, u32::from(i0) * 16), Some(0));
        assert_eq!(tree.read64(p0, u32::from(i0) * 16 + 8), Some(0));
        assert_eq!(tree.unmapped_record(p0, i0), None);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    fn expected_sysmem_pte(phys: u64, v3: bool) -> u64 {
        if v3 {
            mmu_v3::make_pte(
                mmu_v3::Aperture::SystemCoherent,
                phys,
                Protection::ReadWriteAtomic,
                false,
                true,
            )
        } else {
            mmu_v2::make_pte_4k_kind(
                phys,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            )
        }
    }

    /// `KernelUvmBackend::unmap_external`'s page-tree steps: the partial boundaries split (a 2 MiB PTE with its checked
    /// invalidates), then the unmap.
    fn unmap_external_range(tree: &mut SysmemPageTree, base: u64, length: u64) -> bool {
        tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked)
            .0
            .is_ok()
            && tree.unmap_range(base, length)
    }

    fn run_sysmem_64k_2m_and_split_case(v3: bool, gpu_id: u32) {
        let _tlb = TlbInvalidateGuard::completes();
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.v3 = v3;
        tree.gpu_id = gpu_id;
        tree.ga10x_leaf = ga10x_leaf(gpu_id);
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        let base = 0x2_0000_0000u64; // 2 MiB aligned

        // 1. Full 2 MiB contiguous window -> single 2M PTE in PDE0 low half, zero subtables.
        let phys_2m = 0x4_0000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert!(tree.find_child(p0, i0).is_none());
        assert!(tree.find_big_child(p0, i0).is_none());
        assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_sysmem_pte(phys_2m, v3));

        // 1b. Partial 4 KiB unmap inside a 2 MiB PTE splits into 512 x 4K PTEs and preserves siblings.
        assert!(unmap_external_range(&mut tree, base + 5 * PAGE_4K, PAGE_4K));
        let sp_2m = tree.find_child(p0, i0).unwrap();
        assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
        for page in [0usize, 4, 5, 6, 511] {
            let expected = if page == 5 {
                0
            } else {
                expected_sysmem_pte(phys_2m + (page as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp_2m, (page as u32) * 8).unwrap(), expected);
        }

        // 1c. Partial 64 KiB unmap inside a 2 MiB PTE splits and preserves all other 496 pages.
        let win_split = base + 2 * PAGE_2M;
        let phys_2m_b = 0x4_4000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_split,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m_b + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert!(unmap_external_range(
            &mut tree,
            win_split + PAGE_64K,
            PAGE_64K
        ));
        let (p0_b, i0_b) = tree.pde0_of(win_split).unwrap();
        let sp_b = tree.find_child(p0_b, i0_b).unwrap();
        assert_eq!(tree.pde0_low(p0_b, i0_b).unwrap(), 0);
        for page in [0usize, 15, 16, 31, 32, 511] {
            let expected = if (16..32).contains(&page) {
                0
            } else {
                expected_sysmem_pte(phys_2m_b + (page as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp_b, (page as u32) * 8).unwrap(), expected);
        }

        // 1d. Partial 4 KiB remap over an active 2 MiB PTE splits first and updates only that page.
        let win_remap = base + 3 * PAGE_2M;
        let phys_2m_c = 0x4_8000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_remap,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m_c + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let replacement_phys = 0x4_9000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_remap + 7 * PAGE_4K,
            PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                out[0] = replacement_phys;
                0
            },
        )
        .unwrap();
        let (p0_c, i0_c) = tree.pde0_of(win_remap).unwrap();
        let sp_c = tree.find_child(p0_c, i0_c).unwrap();
        assert_eq!(tree.pde0_low(p0_c, i0_c).unwrap(), 0);
        assert_eq!(
            tree.read64(sp_c, 6 * 8).unwrap(),
            expected_sysmem_pte(phys_2m_c + 6 * PAGE_4K, v3)
        );
        assert_eq!(
            tree.read64(sp_c, 7 * 8).unwrap(),
            expected_sysmem_pte(replacement_phys, v3)
        );
        assert_eq!(
            tree.read64(sp_c, 8 * 8).unwrap(),
            expected_sysmem_pte(phys_2m_c + 8 * PAGE_4K, v3)
        );

        // 2. Mixed 64 KiB contiguous chunk [0..16) + non-contiguous 4 KiB chunk [16..32) in next 2M window.
        let win2 = base + PAGE_2M;
        let phys_64k = 0x5_0000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win2,
            32 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    if i < 16 {
                        *slot = phys_64k + (i as u64) * PAGE_4K;
                    } else {
                        *slot = 0x6_0000_0000u64 + ((i as u64) * 2) * PAGE_4K;
                    }
                }
                0
            },
        )
        .unwrap();
        let (p0_2, i0_2) = tree.pde0_of(win2).unwrap();
        let bp = tree.find_big_child(p0_2, i0_2).unwrap();
        let sp = tree.find_child(p0_2, i0_2).unwrap();
        assert_eq!(
            tree.pde0_low(p0_2, i0_2).unwrap(),
            tree.pde_big(tree.pages.as_slice()[bp].phys, false)
        );
        assert_eq!(
            tree.read64(p0_2, u32::from(i0_2) * 16 + 8).unwrap(),
            tree.pde(tree.pages.as_slice()[sp].phys, false)
        );
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_64k, v3));
        assert_eq!(tree.read64(bp, 8).unwrap(), 0);
        assert!(tree.small_chunk_empty(sp, 0));
        assert_eq!(
            tree.read64(sp, 16 * 8).unwrap(),
            expected_sysmem_pte(0x6_0000_0000 + 32 * PAGE_4K, v3)
        );

        // 3. Unmap one 4K page inside the 64K chunk -> splits 64K PTE into 15 4K PTEs + 0 at target!
        assert!(tree.unmap_page_4k(win2 + 3 * PAGE_4K));
        assert_eq!(tree.read64(bp, 0).unwrap(), 0);
        for sub in 0..16usize {
            let expected = if sub == 3 {
                0
            } else {
                expected_sysmem_pte(phys_64k + (sub as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp, (sub as u32) * 8).unwrap(), expected);
        }

        // 4. Batched 64K unmap clears both big and small entries in a 64K slot.
        assert!(tree.unmap_range(win2 + PAGE_64K, PAGE_64K));
        for sub in 16..32u32 {
            assert_eq!(tree.read64(sp, sub * 8).unwrap(), 0);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn external_sysmem_64k_dual_pde_2m_and_split_round_trip() {
        run_sysmem_64k_2m_and_split_case(false, 0);
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                crate::ga10x::get(1).unwrap().mem.v3 = true;
                run_sysmem_64k_2m_and_split_case(true, 1);
            });
        });
    }

    #[test]
    fn external_sysmem_dma_batch_adapts_on_scan_budget_and_propagates_status() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut requested_lens = Vec::new();
        // Batches > 64 fail with NO_MEMORY (simulating per-call DMA scan budget exhaustion);
        // adaptive fallback halves down to 64 and succeeds with a single 2 MiB PTE.
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |page, out| {
                requested_lens.push(out.len());
                if out.len() > 64 {
                    return status::NO_MEMORY.0;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (page + i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert_eq!(requested_lens[..4], [512, 256, 128, 64]);
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert_ne!(tree.pde0_low(p0, i0).unwrap() & mmu_v2::PTE_VALID_TRUE, 0);

        // Non-NO_MEMORY status (BUSY_RETRY) and genuine 1-page NO_MEMORY propagate verbatim.
        let busy = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base + PAGE_2M,
            64 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |_, _| status::BUSY_RETRY.0,
        )
        .unwrap_err();
        assert_eq!(busy.status, status::BUSY_RETRY);

        let oom = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base + PAGE_2M,
            64 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |_, _| status::NO_MEMORY.0,
        )
        .unwrap_err();
        assert_eq!(oom.status, status::NO_MEMORY);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    static PAGE_TREES_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Serializes host tests that mutate the process-global `PAGE_TREES` vector and clears it
    /// on drop even if a test panics, preventing aliasing `&mut PAGE_TREES` across parallel tests.
    struct PageTreesTestGuard(std::sync::MutexGuard<'static, ()>);

    impl PageTreesTestGuard {
        fn lock() -> Self {
            let guard = PAGE_TREES_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                let mut pools = SemaphorePoolTable::new();
                for tree in trees.iter_mut() {
                    tree.destroy(&mut pools);
                }
                trees.clear_and_free();
                pools.pools.clear_and_free();
            }
            Self(guard)
        }

        fn push(&self, tree: SysmemPageTree) {
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                assert!(trees.push(tree).is_some());
            }
        }
    }

    impl Drop for PageTreesTestGuard {
        fn drop(&mut self) {
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                let mut pools = SemaphorePoolTable::new();
                for tree in trees.iter_mut() {
                    tree.destroy(&mut pools);
                }
                trees.clear_and_free();
                pools.pools.clear_and_free();
            }
            let _ = &self.0;
        }
    }

    #[test]
    fn unmap_external_split_oom_returns_no_memory_and_preserves_2m_pte() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x101;
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_2m = expected_sysmem_pte(phys_2m, false);

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base + 5 * PAGE_4K, PAGE_4K),
                Ok(status::NO_MEMORY)
            );
        }
        assert!(!backend.diagnostic.stage.is_null());
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_2m);
            assert!(tree.find_child(p0, i0).is_none());
            assert!(tree.find_big_child(p0, i0).is_none());
        }

        assert_eq!(
            backend.unmap_external(TOKEN, base + 5 * PAGE_4K, PAGE_4K),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            for page in [0usize, 4, 5, 6, 511] {
                let expected = if page == 5 {
                    0
                } else {
                    expected_sysmem_pte(phys_2m + (page as u64) * PAGE_4K, false)
                };
                assert_eq!(tree.read64(sp, (page as u32) * 8).unwrap(), expected);
            }
        }
    }

    #[test]
    fn prepare_unmap_external_split_preallocates_4k_table_before_unmap() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x102;
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_2m = expected_sysmem_pte(phys_2m, false);

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_2m);
        }

        assert_eq!(
            backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
            Ok(status::OK)
        );
        // Preparation splits the 2 MiB PTE into 4 KiB PTEs without clearing the target mapping.
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert_eq!(tree.read64(sp, 0).unwrap(), expected_sysmem_pte(phys_2m, false));
            assert_eq!(
                tree.read64(sp, 8).unwrap(),
                expected_sysmem_pte(phys_2m + PAGE_4K, false)
            );
            // A repeat preflight on an already-4 KiB table rewrites no PTEs.
            assert_eq!(
                tree.prepare_unmap_boundaries(base, PAGE_4K, SplitTlb::Locked),
                (Ok(()), false)
            );
        }
        // Once boundary split succeeded, unmap_external needs zero further page-table allocations.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_4K), Ok(status::OK));
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.read64(sp, 0).unwrap(), 0);
            assert_eq!(
                tree.read64(sp, 8).unwrap(),
                expected_sysmem_pte(phys_2m + PAGE_4K, false)
            );
        }
    }

    #[test]
    fn map_external_64k_promotion_oom_falls_back_to_existing_4k_table() {
        let base = 0x2_0000_0000u64;
        let phys_old = 0x5_0000_0000u64;
        let phys_new = 0x6_0000_0000u64;
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Populate the 4 KiB small table with non-contiguous pages (no big table allocated).
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * 2 * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert!(tree.unmap_range(base, PAGE_64K));

        // Replacing with a contiguous 64 KiB run under OOM must reuse the existing 4 KiB table
        // instead of failing on optional big-table allocation.
        {
            let _oom = PtAllocOomGuard::enable();
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        }
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert!(tree.find_big_child(p0, i0).is_none());
        let sp = tree.find_child(p0, i0).unwrap();
        for i in 0..16usize {
            assert_eq!(
                tree.read64(sp, (i as u32) * 8).unwrap(),
                expected_sysmem_pte(phys_new + (i as u64) * PAGE_4K, false)
            );
        }
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn prepare_external_replace_tables_preallocates_4k_table_for_64k_mapping() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x103;
        let base = 0x2_0000_0000u64;
        let phys_old = 0x5_0000_0000u64;
        let phys_new = 0x6_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Install a contiguous 64 KiB mapping that allocates ONLY the big table (no small table).
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_64k = expected_sysmem_pte(phys_old, false);
        {
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        }

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let dummy_mem = RmUserObject {
            control_fd: -1,
            client: 0,
            object: 0,
        };
        // OOM during preflight fails cleanly BEFORE clearing the 64 KiB translation.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &dummy_mem, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        }

        // Once preflight succeeds, the old 64 KiB PTE is still valid AND an unpublished 4 KiB
        // leaf table is reserved (not yet linked into PDE0), so unmapping and installing a
        // non-contiguous 4 KiB replacement needs zero allocations.
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &dummy_mem, 0),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.reserved_page_count(), 1);
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
            // Repeat preflight does no work once directories and the small-table reservation exist.
            {
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    tree.prepare_replace_small_tables(base, PAGE_64K, |_| false, |_, _| false),
                    (Ok(()), false)
                );
            }
        }
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base, PAGE_64K),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            map_external_sysmem_runs_into(
                tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * 2 * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), 0);
            let sp = tree.find_child(p0, i0).unwrap();
            for i in 0..16usize {
                assert_eq!(
                    tree.read64(sp, (i as u32) * 8).unwrap(),
                    expected_sysmem_pte(phys_new + (i as u64) * 2 * PAGE_4K, false)
                );
            }
        }
    }

    #[test]
    fn pde_big_and_pde_honor_video_and_sysmem_apertures_v2_and_v3() {
        let mut tree = SysmemPageTree::new();

        // MMU V3 (Hopper / Blackwell GB203): exact stock dual-PDE big and single-PDE encodings
        // (`uvm_page_tree_test.c:1775,1783`, `uvm_hopper_mmu.c:406-442`, `gmmu_walk.c:705-726`).
        tree.v3 = true;
        let sys_pa = 0x0009_9999_9999_9900u64;
        let vid_pa = 0x0000_00bb_bbbb_bb00u64;
        assert_eq!(tree.pde_big(sys_pa, false), 0x0009_9999_9999_991cu64);
        assert_eq!(tree.pde_big(vid_pa, true), 0x0000_00bb_bbbb_bb1au64);
        assert_eq!(
            tree.pde(0x0009_9999_9999_9000u64, false),
            0x0009_9999_9999_901cu64
        );
        assert_eq!(
            tree.pde(0x0000_00bb_bbbb_b000u64, true),
            0x0000_00bb_bbbb_b01au64
        );

        // MMU V2 (Volta–Ada): exact stock dual-PDE big VIDEO_MEMORY vs SYSTEM_COHERENT_MEMORY
        // (`580.178.04 uvm_pascal_mmu.c:92-112`, `620.73.04 uvm_turing_mmu.c:91-115`).
        tree.v3 = false;
        let pt_v2 = 0x0_7fff_f000u64;
        assert_eq!(
            tree.pde_big(pt_v2, false),
            mmu_v2::make_dual_pde_big(pt_v2, false)
        );
        assert_eq!(
            tree.pde_big(pt_v2, true),
            mmu_v2::make_dual_pde_big(pt_v2, true)
        );
        assert_ne!(tree.pde_big(pt_v2, false), tree.pde_big(pt_v2, true));
    }

    fn run_split_64k_two_phase_case(v3: bool, gpu_id: u32) {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.v3 = v3;
        tree.gpu_id = gpu_id;
        tree.ga10x_leaf = ga10x_leaf(gpu_id);
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let base = 0x2_0000_0000u64;
        let phys_64k = 0x5_0000_0000u64;
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();

        let (p0, i0) = tree.pde0_of(base).unwrap();
        let bp = tree.find_big_child(p0, i0).unwrap();
        let sp = tree.attach_small_table(p0, i0).unwrap();
        let expected_64k = expected_sysmem_pte(phys_64k, v3);
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));

        // 1. SplitTlb::Unavailable refuses the split and leaves both tables and recovery state untouched.
        assert!(!tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Unavailable));
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));
        assert!(!tree.tlb_rollback_pending);
        assert!(!tree.is_quarantined());

        // 2. Failed intermediate TLB invalidate observes unmapped_pte_64k(v3) during the flush,
        //    restores the valid 64 KiB PTE, leaves small_pt untouched, and latches
        //    `tlb_rollback_pending` so `ensure_ready()` blocks GPU use until a checked flush
        //    succeeds.
        let bp_cpu = tree.pages.as_slice()[bp].cpu as usize;
        let sp_cpu = tree.pages.as_slice()[sp].cpu as usize;
        let observed = std::rc::Rc::new(std::cell::RefCell::new(Vec::<(u64, u64)>::new()));
        {
            let _tlb = TlbInvalidateGuard::fails();
            let obs = observed.clone();
            let _hook = TlbInvalidateHookGuard::install(move || {
                let big_val = unsafe { ptr::read_volatile(bp_cpu as *const u64) };
                let small0 = unsafe { ptr::read_volatile(sp_cpu as *const u64) };
                obs.borrow_mut().push((big_val, small0));
            });
            assert!(!tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Locked));
            assert!(tree.tlb_rollback_pending);
            assert!(tree.is_quarantined());
            assert_eq!(tree.ensure_ready(), Err(nv_rs_core::rmapi::status::TIMEOUT));
            assert!(tree.tlb_rollback_pending);
        }
        assert_eq!(
            *observed.borrow(),
            vec![
                (mmu_v2::unmapped_pte_64k(v3), 0),
                (expected_64k, 0),
            ]
        );
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));

        // 3. Successful two-phase split: during the intermediate TLB invalidate big_pt[0] holds
        //    unmapped_pte_64k(v3) (0x18 V3 / 0x20 V2) and small_pt[0..16] are still zero; after
        //    completion all 16 4K PTEs (0 at target sub-page 1) are populated, big_pt[0] == 0,
        //    and `tlb_rollback_pending` is cleared.
        observed.borrow_mut().clear();
        {
            let _tlb = TlbInvalidateGuard::completes();
            let obs = observed.clone();
            let _hook = TlbInvalidateHookGuard::install(move || {
                let big_val = unsafe { ptr::read_volatile(bp_cpu as *const u64) };
                let mut any_small = 0u64;
                for sub in 0..16usize {
                    any_small |= unsafe { ptr::read_volatile((sp_cpu as *const u64).add(sub)) };
                }
                obs.borrow_mut().push((big_val, any_small));
            });
            assert!(tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Locked));
        }
        assert!(!tree.tlb_rollback_pending);
        assert!(!tree.is_quarantined());
        assert_eq!(*observed.borrow(), vec![(mmu_v2::unmapped_pte_64k(v3), 0)]);
        assert_eq!(tree.read64(bp, 0).unwrap(), 0);
        for sub in 0..16usize {
            let expected = if sub == 1 {
                0
            } else {
                expected_sysmem_pte(phys_64k + (sub as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp, (sub as u32) * 8).unwrap(), expected);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn split_64k_two_phase_unmapped_pte_and_tlb_invalidate_v2_and_v3() {
        run_split_64k_two_phase_case(false, 0);
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                crate::ga10x::get(1).unwrap().mem.v3 = true;
                run_split_64k_two_phase_case(true, 1);
            });
        });
    }

    #[test]
    fn pt_page_video_aperture_routes_through_vid_into_pde_and_pde_big() {
        let mut pools = SemaphorePoolTable::new();
        for v3 in [false, true] {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.v3 = v3;
            assert_eq!(tree.alloc_page(0), Some(0));
            let sys_idx = tree.alloc_page(4).unwrap();
            let vid_idx = tree.alloc_page(4).unwrap();
            tree.pages.as_mut_slice()[vid_idx].vid_gen = 1;

            let sys_page = tree.pages.as_slice()[sys_idx];
            let vid_page = tree.pages.as_slice()[vid_idx];
            assert!(!sys_page.vid());
            assert!(vid_page.vid());

            assert_eq!(
                tree.pde(vid_page.phys, vid_page.vid()),
                if v3 {
                    mmu_v3::make_single_pde(Some((vid_page.phys, true)), false)
                } else {
                    mmu_v2::make_single_pde(vid_page.phys, true)
                }
            );
            assert_eq!(
                tree.pde_big(vid_page.phys, vid_page.vid()),
                if v3 {
                    mmu_v3::make_dual_pde(Some((vid_page.phys, true)), None, false)[0]
                } else {
                    mmu_v2::make_dual_pde_big(vid_page.phys, true)
                }
            );
            assert_ne!(
                tree.pde_big(vid_page.phys, vid_page.vid()),
                tree.pde_big(vid_page.phys, false)
            );
            tree.pages.as_mut_slice()[vid_idx].vid_gen = 0;
            tree.destroy(&mut pools);
        }
        pools.pools.clear_and_free();
    }

    #[test]
    fn prepare_step_flush_timeout_marks_rollback_and_split_timeout_is_pre_unmap_failed() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x109;
        let base = 0x3_0000_0000u64;
        let phys_64k = 0x5_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_64k = expected_sysmem_pte(phys_64k, false);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();

        // 1. Prepare-unmap split attaches a 4 KiB small table and attempts the 64 KiB split; if
        //    its TLB flush times out, finish_prepare_step reports TIMEOUT and marks
        //    tlb_rollback_pending while keeping the 64 KiB PTE intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.tlb_rollback_pending);
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_some());
            assert_eq!(tree.read64(tree.find_big_child(p0, i0).unwrap(), 0).unwrap(), expected_64k);
        }

        // 2. With the 4 KiB small table already present, unmap_external_checked on a partial 4 KiB
        //    subrange whose intermediate 64K split invalidate times out returns PreUnmapFailed(TIMEOUT)
        //    (NOT NO_MEMORY and NOT PostUnmapUnconfirmed), leaving the 64 KiB PTE intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.unmap_external_checked(TOKEN, base, PAGE_4K),
                Ok(UnmapOutcome::PreUnmapFailed(
                    nv_rs_core::rmapi::status::TIMEOUT
                ))
            );
            let stage = unsafe { core::ffi::CStr::from_ptr(backend.diagnostic.stage) };
            assert_eq!(stage, c"split-tlb");
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.read64(tree.find_big_child(p0, i0).unwrap(), 0).unwrap(), expected_64k);
        }
    }

    /// `make_pte_volta` writes PITCH, `make_pte_turing` and `make_pte_hopper` GENERIC_MEMORY, for every aperture.
    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn own_entries_have_the_default_kind_of_the_mmu() {
        const RWA: Protection = Protection::ReadWriteAtomic;
        for (leaf, v3, default, sked) in
            [(false, false, 0x00, 0xca), (true, false, 0x06, 0x0f), (true, true, 0x06, 0x0f)]
        {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.v3 = v3;
            tree.ga10x_leaf = leaf;
            assert_eq!(tree.alloc_page(0), Some(0));
            let kind = |pte: u64| {
                assert_eq!(pte & 1, 1);
                if v3 { (pte >> 8) & 0xf } else { pte >> 56 }
            };

            let base = PAGE_2M;
            let page = |i: u64| base + i * PAGE_4K;
            assert!(tree.map_page_4k(page(0), 0x10_0000, false, RWA, false));
            assert!(tree.map_page_4k(page(1), 0x10_1000, true, RWA, true));
            assert!(tree.map_page_4k_in(page(2), 0x10_2000, RWA, false, SplitTlb::Unavailable));
            assert_eq!(map_peer_bar1(&mut tree, page(3), 0x10_3000, PAGE_4K, RWA), Ok(()));
            let pitch = mmu_v2::PTE_KIND_PITCH;
            assert_eq!(map_vram_4k_run(&mut tree, page(4), 0x10_4000, 1, true, 2, RWA, false, pitch), Ok(1));
            for i in 0..5 {
                assert_eq!(kind(read_pte(&tree, page(i))), default, "leaf={leaf} v3={v3} page {i}");
            }
            assert_eq!(kind(tree.sysmem_pte_template(RWA, false, pitch)), default);

            assert!(tree.map_sked_reflected_4k(page(5)));
            assert_eq!(kind(read_pte(&tree, page(5))), sked);
            assert!(tree.unmap_page_4k(page(0)));
            assert_eq!(read_pte(&tree, page(0)), 0);

            assert_eq!(tree.write_pte_2m(2 * PAGE_2M, pte_2m(PAGE_2M)), HugeMapResult::Mapped);
            assert_eq!(map_peer_bar1(&mut tree, 3 * PAGE_2M, PAGE_2M, PAGE_2M, RWA), Ok(()));
            for va in [2 * PAGE_2M, 3 * PAGE_2M] {
                let (p0, i0) = tree.pde0_of(va).unwrap();
                assert_eq!(kind(tree.pde0_low(p0, i0).unwrap()), default, "leaf={leaf} v3={v3} {va:#x}");
            }

            let mut pools = SemaphorePoolTable::new();
            tree.destroy(&mut pools);
            pools.pools.clear_and_free();
        }
        for (v3, sparse) in [(false, mmu_v2::make_sparse_pte()), (true, mmu_v3::make_sparse_pte())] {
            assert_eq!(crate::gsp_route::ga10x_kind(sparse, v3), sparse);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn external_maps_write_the_kind_for_the_mapping_gpu() {
        unsafe extern "C" {
            fn nv_rs_test_page_dma_batch(on: bool);
        }
        const GPU: u32 = 0x4200;
        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let page_trees = PageTreesTestGuard::lock();
        let base = 0x2_0000_0000u64;
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1,
            caching_type: 1,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        // SAFETY: sets a flag of this thread in the C test stubs.
        unsafe { nv_rs_test_page_dma_batch(true) };
        // the leaf writers make 0xfe 6, and leave the entry empty for a kind that MMU version 3 has no bits for
        // (stock divergence SD-52)
        rmapi_node::check_uvm_kinds(GPU, 6, None, |client, object| {
            let token = 0x1_0000 + u64::from(object);
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = token;
            tree.owner = 1;
            tree.gpu_id = GPU;
            tree.v3 = v3_tables(GPU);
            tree.ga10x_leaf = ga10x_leaf(GPU);
            assert_eq!(tree.alloc_page(0), Some(0));
            page_trees.push(tree);
            let memory = RmUserObject { control_fd: -1, client, object };
            assert_eq!(
                KernelUvmBackend::default().map_external(token, &memory, base, PAGE_4K, 0, &attrs),
                Ok(status::OK)
            );
            let tree = find_tree_mut(token).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let pte = tree.read64(tree.find_child(p0, i0).unwrap(), 0).unwrap();
            if pte == 0 {
                return None;
            }
            assert_eq!(pte & 1, 1);
            Some(if tree.v3 { (pte >> 8) as u8 & 0xf } else { (pte >> 56) as u8 })
        });
        // SAFETY: as above.
        unsafe { nv_rs_test_page_dma_batch(false) };
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_keeps_aligned_2m_vram_leaf_without_small_table() {
        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        // Create a real RM client owned by this test process and register two 2 MiB VRAM objects:
        // one 2 MiB-aligned (`H_ALIGNED`) and one only 4 KiB-aligned (`H_UNALIGNED`).
        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const H_ALIGNED: u32 = 0x3001;
        const H_UNALIGNED: u32 = 0x3002;
        let phys_old = 0x4_0000_0000u64;
        let phys_aligned = 0x6_0000_0000u64;
        let phys_unaligned = 0x7_0000_1000u64;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_video_memory(
                    client,
                    device,
                    H_ALIGNED,
                    0,
                    phys_aligned,
                    PAGE_2M,
                    mmu_v2::PTE_KIND_PITCH as u8,
                )
            },
            status::OK
        );
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_video_memory(
                    client,
                    device,
                    H_UNALIGNED,
                    0,
                    phys_unaligned,
                    PAGE_2M,
                    mmu_v2::PTE_KIND_PITCH as u8,
                )
            },
            status::OK
        );

        const TOKEN: u64 = 0x10a;
        let base = 0x2_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let old_pte = mmu_v2::make_pte_4k_kind(
            phys_old,
            true,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(tree.write_pte_2m(base, old_pte), HugeMapResult::Mapped);
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let aligned_mem = RmUserObject {
            control_fd: -1,
            client,
            object: H_ALIGNED,
        };
        let unaligned_mem = RmUserObject {
            control_fd: -1,
            client,
            object: H_UNALIGNED,
        };
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1, // ReadWriteAtomic
            caching_type: 1, // ForceUncached
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Aligned 2 MiB VRAM -> aligned 2 MiB VRAM replacement must keep the old 2 MiB leaf
        //    intact during preflight, allocate ZERO page tables (even under OOM), clear the leaf
        //    directly on unmap, and install the new 2 MiB leaf via write_pte_2m.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &aligned_mem, 0),
                Ok(status::OK)
            );
            {
                let tree = find_tree_mut(TOKEN).unwrap();
                let (p0, i0) = tree.pde0_of(base).unwrap();
                assert_eq!(tree.pde0_low(p0, i0).unwrap(), old_pte);
                assert!(tree.find_child(p0, i0).is_none());
                assert_eq!(tree.pages.len(), pages_before);
            }
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_2M), Ok(status::OK));
            assert_eq!(
                backend.map_external(TOKEN, &aligned_mem, base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        let expected_new_2m = mmu_v2::make_pte_4k_kind(
            phys_aligned,
            true,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_new_2m);
            assert!(tree.find_child(p0, i0).is_none());
            assert!(tree.find_big_child(p0, i0).is_none());
            assert_eq!(tree.pages.len(), pages_before);
        }

        // 2. Replacing that 2 MiB leaf with a non-2M-aligned VRAM allocation STILL pre-allocates
        //    the 4 KiB table during preflight (failing cleanly on OOM before clearing the old leaf),
        //    and once preflight succeeds, unmap + 4 KiB replacement needs zero further allocations.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &unaligned_mem, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_new_2m);
            assert!(tree.find_child(p0, i0).is_none());
        }
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &unaligned_mem, 0),
            Ok(status::OK)
        );
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_2M), Ok(status::OK));
            assert_eq!(
                backend.map_external(TOKEN, &unaligned_mem, base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert_eq!(
                tree.read64(sp, 0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_unaligned,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 3. The store of the 2 MiB leaf fails after it landed in a video-memory PDE0: the failed map leaves none.
        let _vid = fake_vid_mem::install(0, 1, 32);
        let mut tree = tree_with_root(0);
        tree.token = TOKEN + 1;
        let (p0, i0) = locked(|| tree.pde0_alloc(base)).unwrap();
        page_trees.push(tree);
        fail_batch_after(2, 1);
        assert_eq!(
            locked(|| backend.map_external(TOKEN + 1, &aligned_mem, base, PAGE_2M, 0, &attrs)),
            Ok(status::NO_MEMORY)
        );
        let tree = find_tree_mut(TOKEN + 1).unwrap();
        assert!(tree.pages.as_slice()[p0].vid());
        assert_eq!(tree.pde0_low(p0, i0), Some(0));
        assert!(!tree.is_quarantined());
        locked(|| tree.destroy(&mut SemaphorePoolTable::new()));
    }

    #[test]
    fn finish_prepare_step_retries_unconfirmed_flush_until_succeeding() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x10b;
        let base_64k = 0x3_0000_0000u64;
        let base_2m = 0x3_0020_0000u64;
        let phys_64k = 0x5_0000_0000u64;
        let phys_2m = 0x6_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base_64k,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let pte_2m = expected_sysmem_pte(phys_2m, false);
        assert_eq!(tree.write_pte_2m(base_2m, pte_2m), HugeMapResult::Mapped);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let dummy_mem = RmUserObject {
            control_fd: -1,
            client: 0,
            object: 0,
        };

        // 1. A 64 KiB partial split invalidate timeout leaves `tlb_rollback_pending = true`.
        //    Retrying preparation while the flush still fails must NOT report OK (even when
        //    `changed` is false) — it must keep returning TIMEOUT until a checked invalidate
        //    succeeds.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_64k, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
            // Retry while flush still fails: `changed == false`, must still re-flush and fail!
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base_64k, PAGE_64K, &dummy_mem, 0),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base_64k, PAGE_64K, &dummy_mem, 0),
                Ok(status::OK)
            );
            assert!(!find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
            assert_eq!(
                backend.release_external_replace_reservations(TOKEN),
                Ok(())
            );
        }

        // 2. A 2 MiB split that completes its first invalidate and times out on its second
        //    invalidate publishes the 4 KiB child table, marks `pending_split_slot`, AND
        //    immediately latches `tlb_rollback_pending = true` so `ensure_ready()` gates GPU use.
        //    Retrying preparation sees the child already attached (`changed == false`), so
        //    finish_prepare_step must still retry the checked invalidate and keep failing until
        //    it succeeds.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let calls = std::cell::Cell::new(0u32);
            let _hook = TlbInvalidateHookGuard::install(move || {
                let n = calls.get() + 1;
                calls.set(n);
                if n >= 2 {
                    TLB_INVALIDATE.with(|cell| cell.set(Some(false)));
                }
            });
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_2m).unwrap();
            assert!(tree.find_child(p0, i0).is_some());
            assert!(tree.has_any_pending_split());
            assert!(tree.tlb_rollback_pending);
            assert!(tree.ensure_ready().is_err());
        }
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.has_any_pending_split());
            assert!(tree.tlb_rollback_pending);
        }
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(!tree.has_any_pending_split());
            assert!(!tree.tlb_rollback_pending);
        }
    }

    #[test]
    fn managed_unmap_gpu_splits_partial_2m_pte_and_direct_clears_whole_2m() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x10c;
        let base_a = 0x4_0000_0000u64;
        let base_b = 0x4_0020_0000u64;
        let phys_a = 0x5_0000_0000u64;
        let phys_b = 0x6_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let pte_a = expected_sysmem_pte(phys_a, false);
        let pte_b = expected_sysmem_pte(phys_b, false);
        assert_eq!(tree.write_pte_2m(base_a, pte_a), HugeMapResult::Mapped);
        assert_eq!(tree.write_pte_2m(base_b, pte_b), HugeMapResult::Mapped);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();

        // 1. Partial 4 KiB managed unmap hitting OOM returns Ok(NO_MEMORY) (not Err(Unavailable))
        //    so ioctl callers receive rmStatus=NO_MEMORY while the all-GPU loop continues to
        //    remaining GPUs, leaving the 2 MiB leaf intact.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base_a + 3 * PAGE_4K,
                    PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), pte_a);
            assert!(tree.find_child(p0, i0).is_none());
        }

        // 2. Partial 4 KiB managed unmap hitting split TLB timeout returns Ok(TIMEOUT) (not
        //    Err(Unavailable)) and keeps the 2 MiB leaf intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base_a + 3 * PAGE_4K,
                    PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), pte_a);
            assert!(tree.find_child(p0, i0).is_none());
        }

        // 3. Partial 4 KiB managed unmap where BOTH split invalidates succeed, page 3's PTE is
        //    cleared, and the FINAL post-clear invalidate times out: must return Ok(TIMEOUT) and
        //    retain `tlb_rollback_pending = true` until a retry confirms completion.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let calls = std::cell::Cell::new(0u32);
            let _hook = TlbInvalidateHookGuard::install(move || {
                let n = calls.get() + 1;
                calls.set(n);
                if n >= 3 {
                    TLB_INVALIDATE.with(|cell| cell.set(Some(false)));
                }
            });
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base_a + 3 * PAGE_4K,
                    PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.tlb_rollback_pending);
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            let sp = tree.find_child(p0, i0).unwrap();
            for page in [0usize, 2, 3, 4, 511] {
                let expected = if page == 3 {
                    0
                } else {
                    expected_sysmem_pte(phys_a + (page as u64) * PAGE_4K, false)
                };
                assert_eq!(tree.read64(sp, (page as u32) * 8).unwrap(), expected);
            }
        }
        // Retry while the TLB invalidate still fails: must stay TIMEOUT with rollback pending.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base_a + 3 * PAGE_4K,
                    PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }
        // Retry once the TLB invalidate succeeds: confirms completion and clears pending state.
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base_a + 3 * PAGE_4K,
                    PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(status::OK)
            );
            assert!(!find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }

        // 4. Whole 2 MiB window managed unmap stays on the direct-clear path with ZERO allocations.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_b, PAGE_2M, ManagedUnmapReason::CpuMigrate),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_b).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert!(tree.find_child(p0, i0).is_none());
        }
    }

    #[test]
    fn managed_unmap_gpu_preserves_eager_range_without_replayable_fault_buffer() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x10d;
        const GPU_TU106: u32 = 0x0000_2900;
        const OWNER: usize = 0x777;
        let base = 0x0000_7fd5_8200_0000u64;
        let phys_base = 0x0000_0003_4000_0000u64;
        let pages = 16u32;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.gpu_id = GPU_TU106;
        tree.owner = OWNER;
        assert_eq!(tree.alloc_page(0), Some(0));
        for i in 0..u64::from(pages) {
            let pte = expected_sysmem_pte(phys_base + i * PAGE_4K, false);
            assert!(tree.write_pte_4k(base + i * PAGE_4K, pte));
        }
        // Also map one uncovered page right past the eager range to verify partial-overlap unmap.
        let uncovered_va = base + u64::from(pages) * PAGE_4K;
        let uncovered_pte = expected_sysmem_pte(phys_base + u64::from(pages) * PAGE_4K, false);
        assert!(tree.write_pte_4k(uncovered_va, uncovered_pte));
        page_trees.push(tree);

        // Insert an active eager ManagedRange matching TU106 580 GSP-RM.
        unsafe {
            let table = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
            table.clear_and_free();
            table
                .push(ManagedRange {
                    active: true,
                    owner: OWNER,
                    base,
                    pages,
                    ..ManagedRange::empty()
                })
                .expect("push eager managed range");
        }

        struct CleanupRanges;
        impl Drop for CleanupRanges {
            fn drop(&mut self) {
                unsafe {
                    (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
                }
            }
        }
        let _cleanup_ranges = CleanupRanges;

        let mut backend = KernelUvmBackend::default();

        // 1. Without a replayable fault buffer (TU106 580 GSP-RM): UVM_MIGRATE(CPU) ->
        //    managed_unmap_gpu must keep every coherent sysmem PTE intact and skip TLB flush.
        {
            let _fb = EagerFaultBufferGuard::set(GPU_TU106, false);
            let flushes = std::rc::Rc::new(std::cell::Cell::new(0u32));
            let flushes_cb = flushes.clone();
            let _tlb = TlbInvalidateGuard::completes();
            let _hook = TlbInvalidateHookGuard::install(move || {
                flushes_cb.set(flushes_cb.get() + 1);
            });
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base,
                    u64::from(pages) * PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(status::OK)
            );
            assert_eq!(
                flushes.get(),
                0,
                "fully kept eager range must not issue a redundant TLB invalidate"
            );
            // Every PTE inside the eager range remains valid (no Xid 31 FAULT_PTE on GPU step2).
            let tree = find_tree_mut(TOKEN).unwrap();
            for i in 0..u64::from(pages) {
                let va = base + i * PAGE_4K;
                let (p0, i0) = tree.pde0_of(va).unwrap();
                let sp = tree.find_child(p0, i0).unwrap();
                let ip = ((va >> 12) & 0x1ff) as u32;
                assert_eq!(
                    tree.read64(sp, ip * 8).unwrap(),
                    expected_sysmem_pte(phys_base + i * PAGE_4K, false)
                );
            }
        }

        // 2. Partial overlap (eager range + 1 uncovered page past it) under CpuMigrate:
        //    eager range stays mapped, uncovered page is unmapped.
        {
            let _fb = EagerFaultBufferGuard::set(GPU_TU106, false);
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base,
                    u64::from(pages + 1) * PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(
                tree.read64(sp, ((base >> 12) & 0x1ff) as u32 * 8).unwrap(),
                expected_sysmem_pte(phys_base, false),
                "covered eager page must remain mapped"
            );
            assert_eq!(
                tree.read64(sp, ((uncovered_va >> 12) & 0x1ff) as u32 * 8).unwrap(),
                0,
                "uncovered page must be unmapped"
            );
        }

        // 3. ExplicitRevoke (UVM_DISCARD(UNMAP=1) / CPU-preferred non-migratable
        //    UVM_SET_RANGE_GROUP) MUST revoke PTEs and flush TLB even without a replayable
        //    fault buffer (both full-coverage and partial-overlap).
        {
            let _fb = EagerFaultBufferGuard::set(GPU_TU106, false);
            let flushes = std::rc::Rc::new(std::cell::Cell::new(0u32));
            let flushes_cb = flushes.clone();
            let _tlb = TlbInvalidateGuard::completes();
            let _hook = TlbInvalidateHookGuard::install(move || {
                flushes_cb.set(flushes_cb.get() + 1);
            });
            // Revoke first half (full coverage within eager range).
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base,
                    u64::from(pages / 2) * PAGE_4K,
                    ManagedUnmapReason::ExplicitRevoke
                ),
                Ok(status::OK)
            );
            assert_eq!(flushes.get(), 1, "ExplicitRevoke must flush TLB");
            // Revoke second half + uncovered page (partial overlap).
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base + u64::from(pages / 2) * PAGE_4K,
                    u64::from(pages / 2 + 1) * PAGE_4K,
                    ManagedUnmapReason::ExplicitRevoke
                ),
                Ok(status::OK)
            );
            assert_eq!(flushes.get(), 2, "ExplicitRevoke partial overlap must flush TLB");
            let tree = find_tree_mut(TOKEN).unwrap();
            for i in 0..u64::from(pages) {
                let va = base + i * PAGE_4K;
                let (p0, i0) = tree.pde0_of(va).unwrap();
                let sp = tree.find_child(p0, i0).unwrap();
                let ip = ((va >> 12) & 0x1ff) as u32;
                assert_eq!(
                    tree.read64(sp, ip * 8).unwrap(),
                    0,
                    "ExplicitRevoke must clear eager PTE even on non-fault-servicing GPU"
                );
            }
            // Re-populate PTEs for step 4.
            for i in 0..u64::from(pages) {
                let pte = expected_sysmem_pte(phys_base + i * PAGE_4K, false);
                assert!(tree.write_pte_4k(base + i * PAGE_4K, pte));
            }
        }

        // 4. With a replayable fault buffer enabled (GV100 on-demand fault servicing):
        //    CpuMigrate still clears PTEs so GV100 faults them back in on demand.
        {
            let _fb = EagerFaultBufferGuard::set(GPU_TU106, true);
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.managed_unmap_gpu(
                    TOKEN,
                    base,
                    u64::from(pages) * PAGE_4K,
                    ManagedUnmapReason::CpuMigrate
                ),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            for i in 0..u64::from(pages) {
                let va = base + i * PAGE_4K;
                let (p0, i0) = tree.pde0_of(va).unwrap();
                let sp = tree.find_child(p0, i0).unwrap();
                let ip = ((va >> 12) & 0x1ff) as u32;
                assert_eq!(
                    tree.read64(sp, ip * 8).unwrap(),
                    0,
                    "fault-capable GPU must clear PTE on migrate to CPU"
                );
            }
        }
    }

    #[test]
    fn managed_map_rollback_retains_backing_until_tlb_flush_confirmed() {
        let page_trees = PageTreesTestGuard::lock();
        const OWNER: usize = 0x778;
        const GPU_GV100: u32 = 0x0000_2901;
        const GPU_TU106: u32 = 0x0000_2902;
        let base = 0x0000_7fd5_8400_0000u64;

        let mut gv100_tree = SysmemPageTree::new();
        gv100_tree.active = true;
        gv100_tree.token = 0x10e;
        gv100_tree.gpu_id = GPU_GV100;
        gv100_tree.owner = OWNER;
        assert_eq!(gv100_tree.alloc_page(0), Some(0));
        page_trees.push(gv100_tree);

        let mut tu106_tree = SysmemPageTree::new();
        tu106_tree.active = true;
        tu106_tree.token = 0x10f;
        tu106_tree.gpu_id = GPU_TU106;
        tu106_tree.owner = OWNER;
        assert_eq!(tu106_tree.alloc_page(0), Some(0));
        let phys_page = 0x0000_0003_5000_0000u64;
        assert!(tu106_tree.write_pte_4k(base, expected_sysmem_pte(phys_page, false)));
        page_trees.push(tu106_tree);

        let _fb_gv100 = EagerFaultBufferGuard::set(GPU_GV100, true);
        let _fb_tu106 = EagerFaultBufferGuard::set(GPU_TU106, false);

        // SAFETY: serialized under `PageTreesTestGuard`.
        let (slot_idx, ptr_array) = unsafe {
            let table = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
            table.clear_and_free();
            let slot = table.push(ManagedRange::empty()).expect("reserve slot");
            let arr = nv_rs_uvm_kvzalloc(2 * mem::size_of::<*mut c_void>()).cast::<*mut c_void>();
            let (mut phys, mut cpu) = (0u64, ptr::null_mut());
            assert_eq!(nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu), 0);
            ptr::write(arr, cpu);
            (slot, arr)
        };

        struct CleanupRollback;
        impl Drop for CleanupRollback {
            fn drop(&mut self) {
                TLB_FLUSH_OK.with(|ok| ok.set(true));
                TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
                unsafe {
                    (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
                }
            }
        }
        let _cleanup = CleanupRollback;

        // Simulate contended RM lock (`flush_gpu_tlb_trylock` returns false): rollback must clear
        // the TU106 PTE and retain the backing in `pending_free` until deferred drain confirms flush.
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        rollback_managed_map_cpu_gpu(slot_idx, OWNER, base, 1, ptr_array, true);

        let tu106 = find_tree_mut(0x10f).unwrap();
        let (p0, i0) = tu106.pde0_of(base).unwrap();
        let sp = tu106.find_child(p0, i0).unwrap();
        assert_eq!(
            tu106.read64(sp, ((base >> 12) & 0x1ff) as u32 * 8).unwrap(),
            0,
            "rollback must clear partial TU106 PTE"
        );
        let held = unsafe { (*ptr::addr_of!(MANAGED_RANGES)).as_slice()[slot_idx] };
        assert!(held.pending_free && !held.active && held.cpu_pages == ptr_array);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // Verify mixed-GPU per-tree eager selection works simultaneously (GV100 fault-capable
        // skips eager mappings while TU106 without fault buffer takes eager mappings).
        {
            let gv100 = find_tree(0x10e).unwrap();
            let tu106 = find_tree(0x10f).unwrap();
            assert!(!takes_eager_managed_mappings(gv100, OWNER));
            assert!(takes_eager_managed_mappings(tu106, OWNER));
        }

        // Once deferred drain confirms TLB invalidation, the retained backing is released.
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        let freed = unsafe { (*ptr::addr_of!(MANAGED_RANGES)).as_slice()[slot_idx] };
        assert!(!freed.pending_free && freed.cpu_pages.is_null());
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn managed_map_allocates_in_chunks_and_rolls_back_a_partial_chunk() {
        unsafe extern "C" {
            static mut test_uvm_insert_calls: u32;
            static mut test_uvm_insert_fail_call: u32;
        }
        let page_trees = PageTreesTestGuard::lock();
        const OWNER: usize = 0x77a;
        const GPU_TU106: u32 = 0x0000_2904;
        const PAGES: u64 = 130;
        let base = 0x0000_7fd5_8800_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 0x111;
        tree.gpu_id = GPU_TU106;
        tree.owner = OWNER;
        assert_eq!(tree.alloc_page(0), Some(0));
        page_trees.push(tree);
        let _fb = EagerFaultBufferGuard::set(GPU_TU106, false);
        TLB_FLUSH_OK.with(|ok| ok.set(true));

        let pte = |va: u64| {
            // SAFETY: serialized under `PageTreesTestGuard`.
            let tree = unsafe { &(*ptr::addr_of!(PAGE_TREES)).as_slice()[0] };
            let (p0, i0) = tree.pde0_of(va).expect("directories");
            let pt = tree.find_child(p0, i0).expect("4 KiB table");
            tree.read64(pt, u32::from(tree.indices(va).4) * 8).unwrap()
        };
        let live_ranges = || unsafe {
            (*ptr::addr_of!(MANAGED_RANGES))
                .iter()
                .filter(|r| r.active || r.pending_free)
                .count()
        };

        let mut dummy_vma = 0u8;
        // SAFETY: serialized under `PageTreesTestGuard`; restored below.
        let (prev_file, prev_vma) = unsafe {
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
            let prev = (
                *ptr::addr_of!(CURRENT_UVM_FILE),
                *ptr::addr_of!(CURRENT_MMAP_VMA),
            );
            *ptr::addr_of_mut!(CURRENT_UVM_FILE) = OWNER;
            *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = (&mut dummy_vma as *mut u8).cast::<c_void>();
            test_uvm_insert_calls = 0;
            test_uvm_insert_fail_call = 0;
            prev
        };
        let mut backend = KernelUvmBackend::default();

        // An invalidate of an earlier rollback is outstanding: the call tries it, and maps once it completes.
        // SAFETY: serialized under `PageTreesTestGuard`.
        unsafe { (*ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice()[0].tlb_rollback_pending = true };
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.managed_map_cpu_gpu(base, PAGES * PAGE_4K),
                Ok(status::BUSY_RETRY)
            );
        }
        let _tlb = TlbInvalidateGuard::completes();
        assert_eq!(
            backend.managed_map_cpu_gpu(base, PAGES * PAGE_4K),
            Ok(status::OK)
        );
        assert_eq!(unsafe { test_uvm_insert_calls }, 3);
        for i in 0..PAGES {
            assert_ne!(
                pte(base + i * PAGE_4K) & mmu_v2::PTE_VALID_TRUE,
                0,
                "page {i}"
            );
        }
        assert_eq!(backend.managed_unmap(base), Ok(()));
        assert_eq!(pte(base + (PAGES - 1) * PAGE_4K), 0);
        assert_eq!(live_ranges(), 0);

        // The second chunk fails half filled: everything allocated so far goes back.
        unsafe {
            test_uvm_insert_calls = 0;
            test_uvm_insert_fail_call = 2;
        }
        assert_eq!(
            backend.managed_map_cpu_gpu(base, PAGES * PAGE_4K),
            Ok(status::NO_MEMORY)
        );
        assert_eq!(unsafe { test_uvm_insert_calls }, 2);
        assert_eq!(pte(base), 0);
        assert_eq!(live_ranges(), 0);

        unsafe {
            test_uvm_insert_fail_call = 0;
            *ptr::addr_of_mut!(CURRENT_UVM_FILE) = prev_file;
            *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = prev_vma;
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    #[test]
    fn eager_mmap_retries_what_a_quarantined_tree_still_owes() {
        let page_trees = PageTreesTestGuard::lock();
        const OWNER: usize = 0x77b;
        const GPUS: [u32; 3] = [0x0000_2905, 0x0000_2906, 0x0000_2907];
        for (gpu, owner) in GPUS.into_iter().zip([OWNER, OWNER, OWNER + 1]) {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = u64::from(gpu);
            tree.gpu_id = gpu;
            tree.owner = owner;
            assert_eq!(tree.alloc_page(0), Some(0));
            page_trees.push(tree);
        }
        let _fb = GPUS.map(|gpu| EagerFaultBufferGuard::set(gpu, false));
        // SAFETY: serialized under `PageTreesTestGuard`.
        let trees = unsafe { (*ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice() };
        for tree in trees.iter_mut() {
            tree.tlb_rollback_pending = true;
        }

        // The invalidate still does not complete.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert!(!eager_trees_ready_trylock(trees, OWNER));
        }
        let _tlb = TlbInvalidateGuard::completes();
        // Another task holds `nv_rs_rmapi_lock`: nothing is tried.
        rmapi_node::test_locks::TRYLOCK_BUSY.set(true);
        assert!(!eager_trees_ready_trylock(trees, OWNER));
        assert!(trees.iter().all(|tree| tree.tlb_rollback_pending));

        // Repeating the call is enough once the GPU answers, for every tree of this owner and no other.
        assert!(eager_trees_ready_trylock(trees, OWNER));
        assert!(!trees[0].is_quarantined() && !trees[1].is_quarantined());
        assert!(trees[2].tlb_rollback_pending);

        // An invalidate alone does not reopen a tree that lost its page directory or keeps a refused clear.
        trees[0].tlb_rollback_pending = true;
        trees[0].pdb_detached = true;
        assert!(!eager_trees_ready_trylock(trees, OWNER));
        trees[0].pdb_detached = false;
        trees[1].clear_refused = true;
        assert!(!eager_trees_ready_trylock(trees, OWNER));
        trees[1].clear_refused = false;
        trees[1].quarantine_unset_pending = true;
        assert!(!eager_trees_ready_trylock(trees, OWNER));
        trees[1].quarantine_unset_pending = false;
        assert!(eager_trees_ready_trylock(trees, OWNER));

        // An owed restore or clear is made up first, then the invalidate that it needs.
        for restore in [true, false] {
            let tree = &mut trees[0];
            if restore {
                tree.pending_big_restore = Some(PendingBigRestore {
                    big_pt: 0,
                    big_offset: 0,
                    small_pt: 0,
                    small_offset: 0,
                    pte_64k: 0,
                    clear_small: true,
                    restore_big: true,
                });
            } else {
                tree.pending_orphan_clear = Some(PendingOrphanClear { table: 0, offset: 0, count: 1 });
            }
            // Its table cannot be written yet.
            let page = &mut tree.pages.as_mut_slice()[0];
            let vid_gen = mem::replace(&mut page.vid_gen, 99);
            assert!(!eager_trees_ready_trylock(trees, OWNER), "restore {restore}");
            assert!(trees[0].rollback_pending() && !trees[0].tlb_rollback_pending);
            trees[0].pages.as_mut_slice()[0].vid_gen = vid_gen;
            {
                let _tlb = TlbInvalidateGuard::fails();
                assert!(!eager_trees_ready_trylock(trees, OWNER), "restore {restore}");
            }
            assert!(trees[0].tlb_rollback_pending);
            assert!(eager_trees_ready_trylock(trees, OWNER), "restore {restore}");
            assert!(!trees[0].is_quarantined());
        }
    }

    #[test]
    fn managed_map_rejects_overlap_with_pending_unmap_until_drain() {
        let page_trees = PageTreesTestGuard::lock();
        const OWNER: usize = 0x779;
        const GPU_TU106: u32 = 0x0000_2903;
        let base = 0x0000_7fd5_8600_0000u64;
        let non_overlap = 0x0000_7fd5_8700_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 0x110;
        tree.gpu_id = GPU_TU106;
        tree.owner = OWNER;
        assert_eq!(tree.alloc_page(0), Some(0));
        page_trees.push(tree);

        let _fb = EagerFaultBufferGuard::set(GPU_TU106, false);

        // Seed a `pending_free && unmap_pending` slot owning `[base, base + 4 KiB)`.
        // SAFETY: serialized under `PageTreesTestGuard`.
        let slot_idx = unsafe {
            let table = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
            table.clear_and_free();
            let arr = nv_rs_uvm_kvzalloc(mem::size_of::<*mut c_void>()).cast::<*mut c_void>();
            let (mut phys, mut cpu) = (0u64, ptr::null_mut());
            assert_eq!(nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu), 0);
            ptr::write(arr, cpu);
            table
                .push(ManagedRange {
                    active: false,
                    pending_free: true,
                    unmap_pending: true,
                    unheld_unmap_pending: false,
                    removed_from: BlockPageMask::empty(),
                    vid_losses: vid_losses(),
                    owner: OWNER,
                    closed_owner: 0,
                    base,
                    pages: 1,
                    cpu_pages: arr,
                })
                .expect("push pending unmap slot")
        };

        struct CleanupOverlap {
            prev_file: usize,
            prev_vma: *mut c_void,
        }
        impl Drop for CleanupOverlap {
            fn drop(&mut self) {
                TLB_FLUSH_OK.with(|ok| ok.set(true));
                TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
                // SAFETY: the test still holds `PageTreesTestGuard`, which serializes the three statics.
                unsafe {
                    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = self.prev_file;
                    *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = self.prev_vma;
                    (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
                }
            }
        }
        let mut dummy_vma = 0u8;
        // SAFETY: serialized under `PageTreesTestGuard`. The VMA is only checked for null: each call is refused first.
        let _cleanup = unsafe {
            let prev_file = *ptr::addr_of!(CURRENT_UVM_FILE);
            let prev_vma = *ptr::addr_of!(CURRENT_MMAP_VMA);
            *ptr::addr_of_mut!(CURRENT_UVM_FILE) = OWNER;
            *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = (&mut dummy_vma as *mut u8).cast::<c_void>();
            CleanupOverlap { prev_file, prev_vma }
        };

        // Overlapping VA is rejected with BUSY_RETRY while unmap_pending is set;
        // non-overlapping VA is not blocked by has_pending_unmap_overlap.
        let mut backend = KernelUvmBackend::default();
        assert!(has_pending_unmap_overlap(OWNER, base, PAGE_4K));
        assert!(!has_pending_unmap_overlap(OWNER, non_overlap, PAGE_4K));
        assert_eq!(
            backend.managed_map_cpu_gpu(base, PAGE_4K),
            Ok(status::BUSY_RETRY)
        );
        assert_eq!(
            backend.map_sked_reflected(0x110, base, PAGE_4K),
            Ok(status::BUSY_RETRY)
        );
        assert_eq!(
            backend.managed_prefetch_gpu(0x110, base, PAGE_4K),
            Ok(status::BUSY_RETRY)
        );

        // Once deferred drain finishes unmapping and invalidating, overlap clears cleanly.
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        // SAFETY: the test thread stands in for the holder of both locks.
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        // SAFETY: as above; the record is copied out.
        let cleared = unsafe { (*ptr::addr_of!(MANAGED_RANGES)).as_slice()[slot_idx] };
        assert!(!cleared.pending_free && !cleared.unmap_pending);
        assert!(!has_pending_unmap_overlap(OWNER, base, PAGE_4K));
    }

    #[cfg(not(nv_rs_edu_guest))]
    struct NoOpObjects;

    #[cfg(not(nv_rs_edu_guest))]
    impl nv_rs_core::rmapi::server::Objects for NoOpObjects {
        fn construct(
            &mut self,
            _: &nv_rs_core::rmapi::server::ObjectRef,
            _: &'static nv_rs_core::resources::ResourceDescriptor,
            _: &mut [u8],
            _: &nv_rs_core::rmapi::server::Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, _: &nv_rs_core::rmapi::server::ObjectRef) {}
        fn control(
            &mut self,
            _: &nv_rs_core::rmapi::server::ObjectRef,
            _: &nv_rs_core::rmapi::control_table::ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::OK
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_reuses_big_table_for_aligned_64k_sysmem_via_peek_only() {
        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const H_SYSMEM: u32 = 0x3101;
        const OS_TOKEN: u64 = 0x9001;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM,
                    0,
                    OS_TOKEN,
                    PAGE_2M,
                )
            },
            status::OK
        );

        const TOKEN: u64 = 0x10d;
        let base = 0x5_0000_0000u64;
        let phys_old = 0x7_0000_0000u64;
        let phys_new = 0x8_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let sysmem_obj = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Complete 64 KiB aligned, contiguous sysmem replacement skips small-table allocation
        //    during preflight (using inspection-only peek, never nv_rs_rmapi_os_page_dma_batch),
        //    clears the old big PTE without detaching big_pt, and installs the new 64 KiB big PTE
        //    in that same big_pt with ZERO page-table allocations even under OOM.
        let peek_calls = std::rc::Rc::new(std::cell::Cell::new(0u32));
        {
            let calls = peek_calls.clone();
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start_page, out| {
                assert_eq!(tok, OS_TOKEN);
                assert_eq!(start_page, 0);
                assert_eq!(out.len(), 16);
                calls.set(calls.get() + 1);
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::OK)
            );
            assert_eq!(peek_calls.get(), 1);
            {
                let tree = find_tree_mut(TOKEN).unwrap();
                let (p0, i0) = tree.pde0_of(base).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
                assert_eq!(tree.pages.len(), pages_before);
                let bp = tree.find_big_child(p0, i0).unwrap();
                assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_old, false));
            }
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_64K), Ok(status::OK));
            let tree = find_tree_mut(TOKEN).unwrap();
            map_external_sysmem_runs_into(
                tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.pages.len(), pages_before);
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_new, false));
        }

        // 2. Partial 4 KiB replacement inside the 64 KiB window STILL reserves the small table
        //    (fails cleanly with NO_MEMORY under OOM without detaching/altering the big PTE).
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_4K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }

        // 3. When the inspection-only probe reports no pre-existing DMA mapping (OBJECT_NOT_FOUND)
        //    or non-contiguous DMA addresses, preflight conservatively reserves the small table.
        {
            let _peek = PeekDmaGuard::install(|_gpu, _tok, _start, _out| {
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * 2 * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let _peek = PeekDmaGuard::install(|_gpu, _tok, _start, _out| {
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            // Fallback small leaf is reserved unpublished so big_pt stays the only live leaf table
            // if the actual DMA map turns out 64 KiB contiguous, and release frees it cleanly.
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.reserved_page_count(), 1);
            assert_eq!(tree.pages.len(), pages_before);
            assert_eq!(
                backend.release_external_replace_reservations(TOKEN),
                Ok(())
            );
            assert_eq!(find_tree_mut(TOKEN).unwrap().reserved_page_count(), 0);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_fragmented_vram_cursor_preserves_aligned_2m_and_splits_unaligned() {
        use nv_rs_core::rmapi::memory::{Backing, Object, VideoRegion, PARAMS};

        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const GPU_ID: u32 = 7;
        const H_VRAM: u32 = 0x3201;
        let mut h_vram = H_VRAM;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    device,
                    &mut h_vram,
                    nv_rs_core::rmapi::memory::CLASS_VIDEO,
                    0xed948f,
                    false,
                )
            }
            .is_ok()
        );

        // Build a fragmented 10 MiB VRAM allocation spanning 4 non-contiguous scatter segments
        // (4 MiB + 2 MiB + 2 MiB + 2 MiB) separated by 2 MiB blockers.
        let region = VideoRegion {
            base: 0,
            last: 0x013f_ffff,
        };
        let granted = unsafe {
            let mem = &mut (&mut *rm_node.node).classes.memory;
            for (i, blocker_base) in [0x0040_0000u64, 0x0080_0000, 0x00c0_0000]
                .into_iter()
                .enumerate()
            {
                mem.insert(Object {
                    client,
                    handle: 0x3210 + i as u32,
                    gpu: GPU_ID,
                    size: PAGE_2M,
                    backing: Backing::Video {
                        offset: blocker_base,
                        bytes: PAGE_2M,
                        page: PAGE_2M,
                        pte_kind: 0,
                        scatter_id: 0,
                    },
                    p2p: 0,
                    duped: false,
                    device_read_only: false,
                })
                .unwrap();
            }
            let mut blk = [0u8; PARAMS];
            blk[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
            blk[24..28].copy_from_slice(&(3u32 << 27).to_le_bytes()); // ALLOW_NONCONTIGUOUS
            blk[64..72].copy_from_slice(&(5 * PAGE_2M).to_le_bytes());
            let granted = mem
                .video_alloc_for_arch(GPU_ID, &mut blk, &region, false)
                .unwrap();
            assert_ne!(granted.scatter_id, 0);
            let mut segs = 0usize;
            mem.visit_video_extents(granted.offset, granted.size, granted.scatter_id, |_| {
                segs += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(segs, 4);
            mem.insert(Object {
                client,
                handle: H_VRAM,
                gpu: GPU_ID,
                size: granted.size,
                backing: Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind: granted.pte_kind,
                    scatter_id: granted.scatter_id,
                },
                p2p: 0,
                duped: false,
                device_read_only: false,
            })
            .unwrap();
            granted
        };

        const TOKEN: u64 = 0x10e;
        let base = 0x6_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.gpu_id = GPU_ID;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Install 2 MiB leaves at windows 0, 1, 2, 4 and a 4 KiB mapping at window 3 so preflight
        // skips window 3 while advancing the single forward scatter cursor across all 4 segments.
        for win in [0u64, 1, 2, 4] {
            let va = base + win * PAGE_2M;
            let pte = expected_sysmem_pte(0x9_0000_0000 + win * PAGE_2M, false);
            assert_eq!(tree.write_pte_2m(va, pte), HugeMapResult::Mapped);
        }
        assert!(tree.write_pte_4k(
            base + 3 * PAGE_2M,
            expected_sysmem_pte(0x9_0060_0000, false)
        ));
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let vram_obj = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Aligned replacement at offset=0 reuses all four 2 MiB slots across the 4-segment
        //    scatter chain with ZERO small-table allocations even under OOM.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, granted.size, &vram_obj, 0),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.pages.len(), pages_before);
            for win in [0u64, 1, 2, 4] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
            }
        }

        // 2. Replacing windows 0..4 with an unaligned 4 KiB offset shifts every 2 MiB window off
        //    alignment (and straddles segment boundaries), so preflight must reserve unpublished
        //    4 KiB leaf tables for all 4 windows (failing under OOM, succeeding otherwise) while
        //    leaving existing 2 MiB leaves intact until unmap + map_external runs under OOM.
        let unaligned_len = 4 * PAGE_2M;
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN,
                    base,
                    unaligned_len,
                    &vram_obj,
                    PAGE_4K
                ),
                Ok(status::NO_MEMORY)
            );
        }
        assert_eq!(
            backend.prepare_external_replace_tables(
                TOKEN,
                base,
                unaligned_len,
                &vram_obj,
                PAGE_4K
            ),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.pages.len(), pages_before);
            // Windows 0, 1, 2 are 2 MiB leaves (3 unpublished 4 KiB leaf reservations); window 3
            // already has a 4 KiB table so it needs no new reservation.
            assert_eq!(tree.reserved_page_count(), 3);
            for win in [0u64, 1, 2, 4] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
            }
        }
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1,
            caching_type: 1,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base, unaligned_len),
                Ok(status::OK)
            );
            assert_eq!(
                backend.map_external(TOKEN, &vram_obj, base, unaligned_len, PAGE_4K, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.reserved_page_count(), 0);
            for win in [0u64, 1, 2, 3] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_some());
            }
            // Window 4 was outside [base, base + 4 * PAGE_2M) and stays an intact 2 MiB leaf.
            let (p0, i0) = tree.pde0_of(base + 4 * PAGE_2M).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_reserves_absent_directories_and_hole_tables() {
        use nv_rs_core::rmapi::memory::{Backing, Object};

        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );

        // 2 MiB aligned VRAM (for 2 MiB leaf on unmapped GPU B), 4 MiB unaligned VRAM (for
        // spanning replacement across a PDE0 directory boundary into a hole), 64 KiB sysmem,
        // and 4 MiB sysmem (for in-bounds 2 MiB DMA peek-miss and two-window OOM tests).
        const H_VRAM_2M: u32 = 0x3301;
        const H_VRAM_SPAN: u32 = 0x3302;
        const H_SYSMEM_64K: u32 = 0x3303;
        const H_SYSMEM_4M: u32 = 0x3304;
        const OS_TOKEN: u64 = 0x9010_cafe;
        const OS_TOKEN_4M: u64 = 0x9010_caff;
        let phys_2m = 0x6_0000_0000u64;
        let phys_span = 0x6_0020_1000u64;
        let phys_64k = 0x7_0010_0000u64;
        for (handle, offset, size) in [
            (H_VRAM_2M, phys_2m, PAGE_2M),
            (H_VRAM_SPAN, phys_span, 2 * PAGE_2M),
        ] {
            let mut h = handle;
            assert!(
                unsafe {
                    (&mut *rm_node.node).server.import_resource(
                        &caller,
                        client,
                        device,
                        &mut h,
                        nv_rs_core::rmapi::memory::CLASS_VIDEO,
                        0xed948f,
                        false,
                    )
                }
                .is_ok()
            );
            unsafe {
                (&mut *rm_node.node)
                    .classes
                    .memory
                    .insert(Object {
                        client,
                        handle,
                        gpu: 0,
                        size,
                        backing: Backing::Video {
                            offset,
                            bytes: size,
                            page: PAGE_4K,
                            pte_kind: 0,
                            scatter_id: 0,
                        },
                        p2p: 0,
                        duped: false,
                        device_read_only: false,
                    })
                    .unwrap();
            }
        }
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM_64K,
                    0,
                    OS_TOKEN,
                    PAGE_64K,
                )
            },
            status::OK
        );
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM_4M,
                    0,
                    OS_TOKEN_4M,
                    2 * PAGE_2M,
                )
            },
            status::OK
        );

        let vram_2m = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM_2M,
        };
        let vram_span = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM_SPAN,
        };
        let sysmem_64k = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM_64K,
        };
        let sysmem_4m = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM_4M,
        };
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1,
            caching_type: 1,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };

        // Tree A has an existing 2 MiB leaf at 0x3fe0_0000 (last slot of PDE0 #0) and NO PDE0
        // directory at 0x4000_0000 (first slot of PDE0 #1 — a hole across a PDE0 boundary).
        // Tree B is completely empty (only root PDE3): represents a second target GPU with no
        // prior mapping in the window.
        const TOKEN_A: u64 = 0xfeed_000a;
        const TOKEN_B: u64 = 0xfeed_000b;
        let span_base = 0x3fe0_0000u64;
        let hole_va = 0x4000_0000u64;
        let old_pte_a = expected_sysmem_pte(0x8_0000_0000, false);

        let mut tree_a = SysmemPageTree::new();
        tree_a.active = true;
        tree_a.token = TOKEN_A;
        tree_a.gpu_id = 0;
        assert_eq!(tree_a.alloc_page(0), Some(0));
        assert_eq!(tree_a.write_pte_2m(span_base, old_pte_a), HugeMapResult::Mapped);
        assert!(tree_a.pde0_of(hole_va).is_none());
        page_trees.push(tree_a);

        let mut tree_b = SysmemPageTree::new();
        tree_b.active = true;
        tree_b.token = TOKEN_B;
        tree_b.gpu_id = 0;
        assert_eq!(tree_b.alloc_page(0), Some(0));
        assert!(tree_b.pde0_of(span_base).is_none());
        page_trees.push(tree_b);

        let mut backend = KernelUvmBackend::default();

        // 1. Unmapped GPU B with 2 MiB aligned VRAM: under OOM, preflight MUST fail with
        //    NO_MEMORY before GPU A is touched; once preflight succeeds, GPU B holds unpublished
        //    PDE3..PDE0 directory reservations (live tree still untouched, NO leaf table), so
        //    map_external installs a 2 MiB leaf with zero further allocations under OOM.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN_B, span_base, PAGE_2M, &vram_2m, 0),
                Ok(status::NO_MEMORY)
            );
        }
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_B, span_base, PAGE_2M, &vram_2m, 0),
            Ok(status::OK)
        );
        let b_expected_pages = {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            assert!(tree_b.pde0_of(span_base).is_none());
            assert_eq!(tree_b.pages.len(), 1);
            assert_eq!(tree_b.reserved_page_count(), 3); // PDE2, PDE1, PDE0
            // Repeat preflight with matching reservations is allocation-free and reports changed=false.
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                tree_b.prepare_replace_small_tables(span_base, PAGE_2M, |_| true, |_, _| false),
                (Ok(()), false)
            );
            tree_b.pages.len() + tree_b.reserved_page_count()
        };
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.map_external(TOKEN_B, &vram_2m, span_base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            let (p0, i0) = tree_b.pde0_of(span_base).unwrap();
            assert_eq!(tree_b.pages.len(), b_expected_pages);
            assert_eq!(tree_b.reserved_page_count(), 0);
            assert!(tree_b.find_child(p0, i0).is_none());
            assert!(tree_b.find_big_child(p0, i0).is_none());
            assert_eq!(
                tree_b.pde0_low(p0, i0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_2m,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 2. Unmapped slot on GPU B with 64 KiB-aligned contiguous sysmem: preflight reserves
        //    unpublished directories + dedicated big leaf (no small_pt), and installation under
        //    OOM writes the 64 KiB PTE with zero fresh allocations.
        let va_64k = 0x6000_0000u64;
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            });
            {
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    backend.prepare_external_replace_tables(
                        TOKEN_B,
                        va_64k,
                        PAGE_64K,
                        &sysmem_64k,
                        0
                    ),
                    Ok(status::NO_MEMORY)
                );
            }
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN_B, va_64k, PAGE_64K, &sysmem_64k, 0),
                Ok(status::OK)
            );
            let pages_after_64k_install = {
                let tree_b = find_tree_mut(TOKEN_B).unwrap();
                assert!(tree_b.pde0_of(va_64k).is_none());
                assert!(tree_b.reserved_page_count() > 0);
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    tree_b.prepare_replace_small_tables(
                        va_64k,
                        PAGE_64K,
                        |_| false,
                        |_, _| true
                    ),
                    (Ok(()), false)
                );
                tree_b.pages.len() + tree_b.reserved_page_count()
            };
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_64k,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_64k + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_64k).unwrap();
            assert_eq!(tree_b.pages.len(), pages_after_64k_install);
            assert_eq!(tree_b.reserved_page_count(), 0);
            assert!(tree_b.find_child(p0, i0).is_none());
            let bp = tree_b.find_big_child(p0, i0).unwrap();
            assert_eq!(tree_b.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_64k, false));
        }

        // 3. Single-GPU spanning replacement on GPU A across [0x3fe0_0000, 0x4020_0000): window 0
        //    holds an existing 2 MiB leaf and window 1 (0x4000_0000) is a hole in an unallocated
        //    PDE0 directory. Under OOM preflight fails before clearing window 0; once preflight
        //    succeeds, unpublished directories + 4 KiB tables are reserved so unmap + map_external
        //    across the whole 4 MiB span succeeds under OOM with zero fresh allocations.
        //    First verify that aborting preflight via `release_external_replace_reservations`
        //    releases every unpublished reservation and leaves the live tree completely untouched!
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_A,
                    span_base,
                    2 * PAGE_2M,
                    &vram_span,
                    0
                ),
                Ok(status::NO_MEMORY)
            );
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            let (p0, i0) = tree_a.pde0_of(span_base).unwrap();
            assert_eq!(tree_a.pde0_low(p0, i0).unwrap(), old_pte_a);
            assert!(tree_a.pde0_of(hole_va).is_none());
            assert_eq!(tree_a.reserved_page_count(), 0);
        }
        let a_pages_before = find_tree_mut(TOKEN_A).unwrap().pages.len();
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_A, span_base, 2 * PAGE_2M, &vram_span, 0),
            Ok(status::OK)
        );
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.pages.len(), a_pages_before);
            assert!(tree_a.pde0_of(hole_va).is_none());
            assert!(tree_a.reserved_page_count() > 0);
        }
        assert_eq!(
            backend.release_external_replace_reservations(TOKEN_A),
            Ok(())
        );
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.pages.len(), a_pages_before);
            assert_eq!(tree_a.reserved_page_count(), 0);
            assert!(tree_a.pde0_of(hole_va).is_none());
        }
        // Now re-prepare and complete unmap + map_external under OOM.
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_A, span_base, 2 * PAGE_2M, &vram_span, 0),
            Ok(status::OK)
        );
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN_A, span_base, 2 * PAGE_2M),
                Ok(status::OK)
            );
            assert_eq!(
                backend.map_external(TOKEN_A, &vram_span, span_base, 2 * PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.reserved_page_count(), 0);
            let (p0_h, i0_h) = tree_a.pde0_of(hole_va).unwrap();
            let sp_h = tree_a.find_child(p0_h, i0_h).unwrap();
            assert_eq!(
                tree_a.read64(sp_h, 0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_span + PAGE_2M,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 4. DMA peek miss (`OBJECT_NOT_FOUND`) on an in-bounds 2 MiB sysmem object reserves
        //    unpublished fallback pages without pre-attaching `small_pt`, so when the actual DMA
        //    fetch returns 2 MiB-contiguous sysmem, `map_external_sysmem_runs_into` STILL installs
        //    a 2 MiB leaf under OOM and `release_external_replace_reservations` frees the unused
        //    fallback reserve. Assert the 512-page peek hook actually ran.
        let va_2m_peek_miss = 0x8000_0000u64;
        let phys_2m_sys = 0x9_0000_0000u64;
        {
            let peek_calls = std::rc::Rc::new(std::cell::Cell::new(0u32));
            let calls = peek_calls.clone();
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start, out| {
                assert_eq!(tok, OS_TOKEN_4M);
                assert_eq!(start, 0);
                assert_eq!(out.len(), 512);
                calls.set(calls.get() + 1);
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_B,
                    va_2m_peek_miss,
                    PAGE_2M,
                    &sysmem_4m,
                    0
                ),
                Ok(status::OK)
            );
            assert!(
                peek_calls.get() >= 1,
                "expected 512-page DMA peek hook to run for in-bounds 2 MiB sysmem object"
            );
        }
        {
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_2m_peek_miss,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_2m_sys + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_2m_peek_miss).unwrap();
            assert!(tree_b.find_child(p0, i0).is_none());
            assert!(tree_b.find_big_child(p0, i0).is_none());
            assert_eq!(
                tree_b.pde0_low(p0, i0).unwrap(),
                expected_sysmem_pte(phys_2m_sys, false)
            );
            // The unused fallback 4 KiB leaf reservation is still in `reserved_pages` until released.
            assert_eq!(tree_b.reserved_page_count(), 1);
        }
        assert_eq!(
            backend.release_external_replace_reservations(TOKEN_B),
            Ok(())
        );
        assert_eq!(find_tree_mut(TOKEN_B).unwrap().reserved_page_count(), 0);

        // 5. Full 2 MiB non-contiguous 4 KiB fallback run coalesces across 64 KiB chunk boundaries
        //    and populates all 512 4 KiB PTEs accurately.
        let va_4k_batch = 0x8020_0000u64;
        {
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_4k_batch,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0xa_0000_0000u64 + (i as u64) * 2 * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_4k_batch).unwrap();
            assert!(tree_b.find_big_child(p0, i0).is_none());
            let sp = tree_b.find_child(p0, i0).unwrap();
            for i in 0..512usize {
                assert_eq!(
                    tree_b.read64(sp, (i as u32) * 8).unwrap(),
                    expected_sysmem_pte(0xa_0000_0000u64 + (i as u64) * 2 * PAGE_4K, false)
                );
            }
        }

        // 6. Two-window sysmem replacement under OOM: Window 1 has a promotable 64 KiB prefix
        //    followed by a non-contiguous 4 KiB tail (preflight reserves 1 small leaf), while
        //    Window 2 is pure 64 KiB contiguous (preflight reserves 1 big leaf). Window 1's
        //    optional 64 KiB prefix MUST NOT steal Window 2's dedicated big-leaf reservation, so
        //    installing both windows under OOM succeeds completely with zero leftover reservations.
        let va_two_win = 0x8040_0000u64;
        let fill_two_win_dma = |start_page: u64, out: &mut [u64]| {
            for (i, slot) in out.iter_mut().enumerate() {
                let p = start_page + i as u64;
                if p < 512 {
                    // Window 1: first 16 pages (64 KiB) contiguous, remaining 496 pages strided.
                    if p < 16 {
                        *slot = 0xb_0000_0000u64 + p * PAGE_4K;
                    } else {
                        *slot = 0xb_0010_0000u64 + (p - 16) * 2 * PAGE_4K;
                    }
                } else {
                    // Window 2: 32 distinct 64 KiB-contiguous chunks (non-2M-contiguous overall).
                    let w2 = p - 512;
                    let chunk = w2 / 16;
                    let sub = w2 % 16;
                    *slot = 0xc_0000_0000u64 + chunk * 2 * PAGE_64K + sub * PAGE_4K;
                }
            }
            0
        };
        {
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start, out| {
                assert_eq!(tok, OS_TOKEN_4M);
                fill_two_win_dma(start, out)
            });
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_B,
                    va_two_win,
                    2 * PAGE_2M,
                    &sysmem_4m,
                    0
                ),
                Ok(status::OK)
            );
        }
        {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            assert_eq!(tree_b.reserved_pages[4].len(), 1);
            assert_eq!(
                tree_b.reserved_pages[usize::from(RESERVED_BIG_LEAF_LEVEL)].len(),
                1
            );
        }
        {
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_two_win,
                2 * PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_two_win_dma,
            )
            .unwrap();
            assert_eq!(tree_b.reserved_page_count(), 0);
            let (p0_1, i0_1) = tree_b.pde0_of(va_two_win).unwrap();
            assert!(tree_b.find_big_child(p0_1, i0_1).is_none());
            let sp_1 = tree_b.find_child(p0_1, i0_1).unwrap();
            assert_eq!(
                tree_b.read64(sp_1, 0).unwrap(),
                expected_sysmem_pte(0xb_0000_0000u64, false)
            );
            let (p0_2, i0_2) = tree_b.pde0_of(va_two_win + PAGE_2M).unwrap();
            assert!(tree_b.find_child(p0_2, i0_2).is_none());
            let bp_2 = tree_b.find_big_child(p0_2, i0_2).unwrap();
            assert_eq!(
                tree_b.read64(bp_2, 0).unwrap(),
                expected_sysmem_pte(0xc_0000_0000u64, false)
            );
            assert_eq!(
                tree_b.read64(bp_2, 31 * 8).unwrap(),
                expected_sysmem_pte(0xc_0000_0000u64 + 31 * 2 * PAGE_64K, false)
            );
        }
    }

    #[test]
    fn optional_64k_promotion_preserves_vector_capacity_for_reserved_small_table() {
        let mut pools = SemaphorePoolTable::new();
        let dir_base = 0x2_0000_0000u64;
        let target_va = dir_base + 3 * PAGE_2M;
        let len = PAGE_64K + PAGE_4K;

        let make_prepared_tree = |token: u64| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = token;
            tree.owner = 1;
            assert_eq!(tree.alloc_page(0), Some(0));
            // Populate root + 3 directories + 3 unrelated leaf tables = 7 live entries inside an
            // 8-slot `pages` vector (`cap == 8`), leaving exactly ONE vacant vector slot.
            for w in 0..3u64 {
                let va = dir_base + w * PAGE_2M;
                assert!(
                    tree.write_pte_4k(va, expected_sysmem_pte(0x5_0000_0000 + w * PAGE_4K, false))
                );
            }
            assert_eq!(tree.pages.len(), 7);
            assert_eq!(tree.pages.cap(), 8);
            // Preflight an empty fourth slot under those existing directories for a mixed window
            // (64 KiB contiguous prefix + 4 KiB non-contiguous tail): reserves 1 small leaf, and
            // the 8th slot already satisfies `pages.cap()`.
            assert_eq!(
                tree.prepare_replace_small_tables(target_va, len, |_| false, |_, _| false),
                (Ok(()), false)
            );
            assert_eq!(tree.reserved_pages[4].len(), 1);
            assert_eq!(tree.pages.len(), 7);
            assert_eq!(tree.pages.cap(), 8);
            tree
        };

        let fill_mixed = |_start_page: u64, out: &mut [u64]| {
            for (i, slot) in out.iter_mut().enumerate() {
                if i < 16 {
                    *slot = 0x7_0000_0000u64 + (i as u64) * PAGE_4K;
                } else {
                    *slot = 0x7_0010_0000u64 + ((i - 16) as u64) * 2 * PAGE_4K;
                }
            }
            0
        };

        // 1. Guard ON: force `pages` vector growth failure ONLY (fresh page allocation still
        //    succeeds). Optional 64 KiB promotion must NOT consume slot 8, falling back cleanly
        //    to the reserved 4 KiB table so installation succeeds using slot 8 with zero growth.
        let mut tree_oom = make_prepared_tree(0xfeed_000c);
        {
            let _vec_oom = PagesVecGrowOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            map_external_sysmem_runs_into(
                &mut tree_oom,
                &mut dma_buf,
                target_va,
                len,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_mixed,
            )
            .unwrap();
        }
        assert_eq!(tree_oom.reserved_page_count(), 0);
        assert_eq!(tree_oom.pages.len(), 8);
        assert_eq!(tree_oom.pages.cap(), 8);
        {
            let (p0, i0) = tree_oom.pde0_of(target_va).unwrap();
            assert!(tree_oom.find_big_child(p0, i0).is_none());
            let sp = tree_oom.find_child(p0, i0).unwrap();
            assert_eq!(
                tree_oom.read64(sp, 0).unwrap(),
                expected_sysmem_pte(0x7_0000_0000, false)
            );
            assert_eq!(
                tree_oom.read64(sp, 16 * 8).unwrap(),
                expected_sysmem_pte(0x7_0010_0000, false)
            );
        }
        tree_oom.destroy(&mut pools);

        // 2. Guard OFF from the EXACT same initial state (`len == 7, cap == 8, 1 reserved small
        //    leaf`): optional 64 KiB promotion grows `pages` (`cap > 8`), attaches `big_pt`, and
        //    the 4 KiB tail consumes the reserved small leaf (`len == 9`, 0 remaining reserves).
        let mut tree_grow = make_prepared_tree(0xfeed_000d);
        {
            let mut dma_buf = [0u64; 512];
            map_external_sysmem_runs_into(
                &mut tree_grow,
                &mut dma_buf,
                target_va,
                len,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_mixed,
            )
            .unwrap();
        }
        assert_eq!(tree_grow.reserved_page_count(), 0);
        assert!(tree_grow.pages.cap() > 8);
        assert_eq!(tree_grow.pages.len(), 9);
        {
            let (p0, i0) = tree_grow.pde0_of(target_va).unwrap();
            let bp = tree_grow.find_big_child(p0, i0).unwrap();
            let sp = tree_grow.find_child(p0, i0).unwrap();
            assert_eq!(
                tree_grow.read64(bp, 0).unwrap(),
                expected_sysmem_pte(0x7_0000_0000, false)
            );
            assert_eq!(
                tree_grow.read64(sp, 16 * 8).unwrap(),
                expected_sysmem_pte(0x7_0010_0000, false)
            );
        }
        tree_grow.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn split_64k_phase2_failure_restores_64k_pte_zeros_small_ptes_and_latches_rollback() {
        let _tlb = TlbInvalidateGuard::completes();
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.token = 0xfeed_1001;
        tree.gpu_id = 0x10;
        tree.active = true;
        assert_eq!(tree.alloc_page(0), Some(0));
        let va = 0x0000_0001_0000_0000u64;
        let base_dma = 0x0000_0005_0000_0000u64;
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            va,
            64 * 1024,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_off, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = base_dma + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let (p0, i0) = tree.pde0_of(va).unwrap();
        let big_pt = tree.find_big_child(p0, i0).unwrap();
        let orig_pte = tree.read64(big_pt, 0).unwrap();
        assert_ne!(orig_pte & mmu_v2::PTE_VALID_TRUE, 0);
        // Attach a small table with an unreachable/stale vid generation so phase-2 small_pt
        // writes fail after phase-1 `unmapped_pte_64k` + TLB invalidate already succeeded.
        let small_pt = tree.attach_small_table(p0, i0).unwrap();
        tree.pages.as_mut_slice()[small_pt].vid_gen = 99;
        assert!(!tree.tlb_rollback_pending);

        let ok = tree.split_64k_if_valid(p0, i0, va, small_pt, true, SplitTlb::Locked);
        assert!(!ok, "phase-2 small_pt write failure must fail split");
        assert_eq!(
            tree.read64(big_pt, 0).unwrap(),
            orig_pte,
            "64 KiB PTE must be restored after phase-2 failure"
        );
        assert!(
            tree.tlb_rollback_pending,
            "phase-2 failure after phase-1 invalidate must latch tlb_rollback_pending"
        );
        // Restore vid_gen to inspect small_pt entries (none may remain valid beside big_pt).
        tree.pages.as_mut_slice()[small_pt].vid_gen = 0;
        for sub in 0..16u32 {
            assert_eq!(tree.read64(small_pt, sub * 8).unwrap(), 0);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn unmap_external_checked_reports_post_unmap_unconfirmed_when_vram_write_fails() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        let token = 0xfeed_1002u64;
        let va = 0x0000_0002_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.token = token;
        tree.gpu_id = 0x11;
        tree.active = true;
        assert_eq!(tree.alloc_page(0), Some(0));
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            va,
            64 * 1024,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_off, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = 0x0000_0006_0000_0000u64 + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        // Force VRAM write refusal on the leaf big_pt so `unmap_range` returns `false`.
        let (p0, i0) = tree.pde0_of(va).unwrap();
        let big_pt = tree.find_big_child(p0, i0).unwrap();
        tree.pages.as_mut_slice()[big_pt].vid_gen = 99;
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let outcome = backend.unmap_external_checked(token, va, 64 * 1024).unwrap();
        assert_eq!(
            outcome,
            UnmapOutcome::PostUnmapUnconfirmed(status::NO_MEMORY),
            "refused leaf PTE clear must never return Ok and unpin backing"
        );
        let tree = find_tree_mut(token).unwrap();
        assert!(tree.tlb_rollback_pending);
        tree.pages.as_mut_slice()[big_pt].vid_gen = 0;
        assert_eq!(locked(|| tree.ensure_ready()), Err(status::INVALID_STATE), "an invalidate clears no PTE");
    }

    /// A client that exits after a system sleep: GSP-RM booted anew and does not know its VA space, so no UNSET is
    /// ever confirmed. Its memory has to be given back all the same.
    #[test]
    fn a_tree_lost_in_a_confirmed_stop_gives_its_memory_back_without_an_unset() {
        let _guard = crate::gsp_bringup::test_quarantine_lock();
        crate::ga10x::reset_slots_for_test();
        let page_trees = PageTreesTestGuard::lock();
        const GPU: u32 = 0x13;
        const TOKEN: u64 = 0xfeed_1004;
        let mut pools = SemaphorePoolTable::new();
        let lost_tree = || {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = TOKEN;
            tree.gpu_id = GPU;
            tree.gsp_backed = true;
            assert_eq!(tree.alloc_page(0), Some(0));
            tree.pages.as_mut_slice()[0].vid_gen = 99;
            tree.vid_lost = true;
            tree
        };

        page_trees.push(lost_tree());
        let mut backend = KernelUvmBackend::default();
        let unmap = |backend: &mut KernelUvmBackend| {
            backend.unmap_external_checked(TOKEN, 0x2_0000_0000, PAGE_4K).unwrap()
        };
        assert_eq!(unmap(&mut backend), UnmapOutcome::Ok, "its pins go at once");

        // the removal itself, and one that was pending when the GPU went to sleep
        let mut tree = lost_tree();
        tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
        assert!(!tree.active);
        let mut tree = lost_tree();
        tree.hold = TreeHold::PendingUnset;
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| unreachable!(),
            ),
            Ok(()),
        );
        assert!(!tree.active);

        // without a confirmed stop the GPU may still reach the memory: everything stays held
        crate::ga10x::set_leaked_slot_for_test(GPU);
        let mut tree = lost_tree();
        tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
        assert_eq!((tree.active, tree.hold), (true, TreeHold::PendingUnset));
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools, |_| None, |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| unreachable!(),
            ),
            Err(status::BUSY_RETRY),
        );
        assert!(tree.active);
        crate::ga10x::reset_slots_for_test();
        tree.destroy(&mut pools);
    }

    #[test]
    fn a_gpu_is_in_use_while_an_open_file_has_a_live_tree_on_it() {
        let mut tree = SysmemPageTree::new();
        tree.gpu_id = 0x100;
        assert!(!gpu_has_va_space(slice::from_ref(&tree), 0x100));
        tree.active = true;
        tree.owner = 1;
        assert!(gpu_has_va_space(slice::from_ref(&tree), 0x100));
        assert!(!gpu_has_va_space(slice::from_ref(&tree), 0x200));
        tree.owner = KEPT_OWNER;
        assert!(!gpu_has_va_space(slice::from_ref(&tree), 0x100), "its program is gone");
        tree.owner = 1;
        for hold in [TreeHold::Kept, TreeHold::PendingRootRetirement, TreeHold::PendingInvalidation] {
            tree.hold = hold;
            assert!(!gpu_has_va_space(slice::from_ref(&tree), 0x100), "its VA space was unregistered");
        }
        tree.hold = TreeHold::default();
        tree.vid_lost = true;
        assert!(!gpu_has_va_space(slice::from_ref(&tree), 0x100), "an earlier sleep ended its program");
        tree.vid_lost = false;
    }

    #[test]
    fn reserve_deferred_external_pins_preallocates_capacity_for_teardown() {
        let page_trees = PageTreesTestGuard::lock();
        let token = 0xfeed_1003u64;
        let mut tree = SysmemPageTree::new();
        tree.token = token;
        tree.gpu_id = 0x12;
        tree.active = true;
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        assert_eq!(
            backend.reserve_deferred_external_pins(token, 32).unwrap(),
            status::OK
        );
        let cap = find_tree_mut(token).unwrap().deferred_external_pins.cap();
        assert!(cap >= 32);
        for pin in 1u32..=32 {
            backend
                .defer_external_pin_on_va_space_destroy(token, pin)
                .unwrap();
        }
        let tree = find_tree_mut(token).unwrap();
        assert_eq!(tree.deferred_external_pins.len(), 32);
        assert_eq!(tree.deferred_external_pins.cap(), cap);
        tree.deferred_external_pins.clear_and_free();
    }

    static mut EAGER_VMA_FIXTURE: UvmFile = UvmFile::new();

    unsafe extern "C" {
        fn nv_rs_test_uvm_mmap_reset(insert_rc: i32, budget_bytes: u64);
        fn nv_rs_test_uvm_inserted_pages() -> u32;
        fn nv_rs_test_uvm_frees_of(cpu: *const c_void) -> u32;
    }

    fn live_managed_ranges_for(owner: usize) -> std::vec::Vec<(u64, u32, *mut *mut c_void)> {
        // SAFETY: host test holds `PageTreesTestGuard` serializing `MANAGED_RANGES`.
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let mut live: std::vec::Vec<(u64, u32, *mut *mut c_void)> = table
            .iter()
            .filter(|slot| slot.active && slot.owner == owner)
            .map(|slot| (slot.base, slot.pages, slot.cpu_pages))
            .collect();
        live.sort_by_key(|entry| entry.0);
        live
    }

    /// The fixture file as a fresh VA space, with no managed backing. The caller holds
    /// `PageTreesTestGuard`.
    fn eager_vma_fixture() -> *mut UvmFile {
        let file = ptr::addr_of_mut!(EAGER_VMA_FIXTURE);
        // SAFETY: host test executes serialized under `PageTreesTestGuard` and reinitializes fixture.
        unsafe {
            ptr::copy_nonoverlapping(ptr::addr_of!(EMPTY), file, 1);
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
            nv_rs_test_uvm_mmap_reset(0, 16 * 1024 * 1024);
        }
        // SAFETY: `file` was just initialized from `EMPTY` and is exclusively owned by the test.
        let init_st = unsafe {
            (&mut *file).initialize_va_space(0, nv_rs_core::uvm::ioctl::INIT_FLAGS_MASK)
        };
        assert_eq!(init_st, status::OK);
        file
    }

    /// Maps `[base, base + pages)` eagerly and returns its backing page pointers.
    fn mmap_eager(file: *mut UvmFile, base: u64, pages: u64) -> std::vec::Vec<*mut c_void> {
        let mut dummy_vma = 0u64;
        let mut kind = 0xffu8;
        // SAFETY: `file` is the initialized fixture and `dummy_vma` / `kind` are valid local pointers.
        let rc = unsafe {
            nv_rs_uvm_file_mmap(
                file,
                (&mut dummy_vma as *mut u64).cast::<c_void>(),
                base,
                base + pages * PAGE_4K,
                base,
                true,
                true,
                &mut kind,
            )
        };
        assert_eq!((rc, kind), (0, 2));
        backing_pages(file as usize, base, pages)
    }

    /// The page pointers behind `[base, base + pages)`, across however many slots hold them.
    fn backing_pages(owner: usize, base: u64, pages: u64) -> std::vec::Vec<*mut c_void> {
        let mut found = std::vec::Vec::new();
        for (slot_base, slot_pages, arr) in live_managed_ranges_for(owner) {
            for i in 0..u64::from(slot_pages) {
                let va = slot_base + i * PAGE_4K;
                if (base..base + pages * PAGE_4K).contains(&va) {
                    // SAFETY: a live slot owns `slot_pages` page pointers and `i` is below that.
                    found.push(unsafe { ptr::read(arr.add(i as usize)) });
                }
            }
        }
        found
    }

    /// Linux 6.1/6.2 `__split_vma` can fail after `.open`: `nv_rs_uvm_file_vma_unsplit` then puts
    /// both tables back as they were before the split.
    #[test]
    fn eager_uvm_vma_split_rollback_rejoins_both_tables() {
        let _page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let base = 0x5700_0000u64;
        let end = base + 4 * PAGE_4K;
        let pages = mmap_eager(file, base, 4);
        let ranges = || {
            live_managed_ranges_for(owner)
                .iter()
                .map(|slot| (slot.0, slot.1))
                .collect::<std::vec::Vec<_>>()
        };
        let table_len = || {
            // SAFETY: host test holds `PageTreesTestGuard` serializing `MANAGED_RANGES`.
            unsafe { &*ptr::addr_of!(MANAGED_RANGES) }.len()
        };
        let va_span = |start: u64| {
            // SAFETY: `file` is exclusively owned by this test.
            unsafe { &*file }.enclosing_managed_span(start, start + PAGE_4K)
        };
        let split = |boundary: u64| {
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_vma_split(file, boundary) }
        };
        let unsplit = |boundary: u64| {
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_vma_unsplit(file, boundary) }
        };
        let close = |start: u64, end: u64| {
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert!(unsafe {
                nv_rs_uvm_file_vma_closed(file, start, end, false, ptr::null_mut(), ptr::null_mut())
            });
        };

        // 1. Rolled-back splits at every boundary leave one range over the original pages.
        for round in 0..8u64 {
            let boundary = base + (1 + round % 3) * PAGE_4K;
            assert_eq!(split(boundary), 0);
            assert_eq!(ranges().len(), 2);
            unsplit(boundary);
            assert_eq!(ranges(), [(base, 4)]);
            assert_eq!(va_span(base), Some((base, end)));
            assert_eq!(backing_pages(owner, base, 4), pages);
            assert_eq!(table_len(), 2, "the slot of the undone half must be reused");
        }

        // 2. Without memory for the joined pointer array the VA range is still whole, both slots
        //    keep their pages, and the next rollback at that boundary joins them.
        let mid = base + 2 * PAGE_4K;
        assert_eq!(split(mid), 0);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            unsplit(mid);
        }
        assert_eq!(va_span(base), Some((base, end)));
        assert_eq!(ranges(), [(base, 2), (mid, 2)]);
        assert_eq!(backing_pages(owner, base, 4), pages);
        assert_eq!(split(mid), 0);
        unsplit(mid);
        assert_eq!(ranges(), [(base, 4)]);
        assert_eq!(backing_pages(owner, base, 4), pages);

        // 3. A later split that Linux commits still works, and so does closing the rest whole.
        assert_eq!(split(mid), 0);
        close(mid, end);
        assert_eq!(ranges(), [(base, 2)]);
        assert_eq!(backing_pages(owner, base, 2), pages[..2]);
        assert_eq!(split(base + PAGE_4K), 0);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            unsplit(base + PAGE_4K);
            // The whole original VMA closes over the two slots without any allocation.
            close(base, mid);
        }
        assert!(ranges().is_empty());
        assert_eq!(va_span(base), None);

        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe {
            nv_rs_uvm_file_release(file);
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    /// A close whose two ends fall into different backing slots splits both or neither.
    #[test]
    fn eager_uvm_close_across_two_slots_is_atomic_under_oom() {
        let _page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let base = 0x5800_0000u64;
        let mid = base + 2 * PAGE_4K;
        let (start, end) = (base + PAGE_4K, base + 3 * PAGE_4K);
        let pages = mmap_eager(file, base, 4);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, mid) }, 0);
        let before = live_managed_ranges_for(owner);
        for allow_allocs in 0..4 {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(allow_allocs);
            assert_eq!(close_eager_range(owner, start, end), status::NO_MEMORY);
            assert_eq!(live_managed_ranges_for(owner), before);
        }
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert!(unsafe {
            nv_rs_uvm_file_vma_closed(file, start, end, false, ptr::null_mut(), ptr::null_mut())
        });
        let live = live_managed_ranges_for(owner);
        assert_eq!((live[0].0, live[0].1), (base, 1));
        assert_eq!((live[1].0, live[1].1), (end, 1));
        assert_eq!(live.len(), 2);
        assert_eq!(backing_pages(owner, base, 4), [pages[0], pages[3]]);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe {
            nv_rs_uvm_file_release(file);
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    /// The pieces of a range that a tree without its tables can still name keep that mark, from a VMA split and from a
    /// close in the middle: a closed piece keeps its pages until the tree is gone.
    #[test]
    fn a_split_range_keeps_its_pages_for_a_tree_that_lost_its_tables() {
        let page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let base = 0x5900_0000u64;
        let pages = mmap_eager(file, base, 6);
        let mut tree = tree_with_root(3);
        tree.owner = owner;
        tree.vid_lost = true;
        tree.vid_loss = VID_LOSSES.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
        let lost = tree.vid_loss;
        page_trees.push(tree);
        // SAFETY: single-threaded test; each reference ends with its use.
        let ranges = || unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) }.as_mut_slice();
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, base + 4 * PAGE_4K) }, 0);
        for (first, last) in [(4, 6), (1, 2)] {
            assert_eq!(close_eager_range(owner, base + first * PAGE_4K, base + last * PAGE_4K), status::OK);
        }
        let waiting: std::vec::Vec<_> =
            ranges().iter().filter(|slot| slot.pending_free).map(|slot| slot.pages).collect();
        assert_eq!(waiting.iter().sum::<u32>(), 3, "{waiting:?}");
        assert!(ranges().iter().filter(|slot| slot.active).all(|slot| slot.vid_losses < lost));
        // SAFETY: as above.
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert_eq!(frees_of(&pages), [0; 6]);

        // SAFETY: as above.
        unsafe {
            for tree in (*ptr::addr_of_mut!(PAGE_TREES)).iter_mut() {
                tree.vid_lost = false;
            }
            // Without the lost tree the closed pieces go; the release would keep the tree, and their pages with it.
            assert!(!nv_rs_uvm_drain_deferred_frees());
            assert_eq!(frees_of(&pages), [0, 1, 0, 0, 1, 1]);
            assert!(ranges().iter().all(|slot| !slot.pending_free && (slot.active || slot.cpu_pages.is_null())));
            nv_rs_uvm_file_release(file);
            assert_eq!(frees_of(&pages), [1; 6]);
            assert!(ranges().iter().all(|slot| slot.cpu_pages.is_null()));
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    /// A process dies with a split mapping, one more mapping and a page of an earlier `munmap` still pending: the
    /// closes free nothing and never ask C for the whole-span retry. The file release frees the mapped pages once. The
    /// pending page never got a confirmed invalidate and this release keeps the tree, so it goes with the tree.
    #[test]
    fn eager_uvm_split_mapping_of_a_dying_process_is_freed_once_at_release() {
        let page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let base = 0x5b00_0000u64;
        let (first, mid, end) = (base + PAGE_4K, base + 2 * PAGE_4K, base + 6 * PAGE_4K);
        let whole = 0x5b20_0000u64;
        let mut pages = mmap_eager(file, base, 6);
        pages.extend(mmap_eager(file, whole, 3));
        // mapped before the file has a tree: an eager mmap would need DMA addresses for it
        let mut tree = tree_with_root(3);
        tree.owner = owner;
        page_trees.push(tree);
        let frees = || frees_of(&pages);
        let split = |boundary: u64| {
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, boundary) }, 0);
        };
        let close = |start: u64, end: u64, exiting: bool| {
            let (mut full_start, mut full_end) = (0u64, 0u64);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`, and the out-pointers are
            // valid local pointers.
            let closed = unsafe {
                nv_rs_uvm_file_vma_closed(file, start, end, exiting, &mut full_start, &mut full_end)
            };
            assert_eq!((closed, full_start, full_end), (true, 0, 0));
        };

        // 1. `munmap` of the first page in the live process. Its TLB flush fails, so the page stays pending.
        split(first);
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        close(base, first, false);
        split(mid);
        let kept = live_managed_ranges_for(owner);
        assert_eq!(
            kept.iter().map(|slot| (slot.0, slot.1)).collect::<std::vec::Vec<_>>(),
            [(first, 1), (mid, 4), (whole, 3)]
        );

        // 2. The process dies. Even a close inside a slot, which has to split it in a live process, needs no memory.
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            for (start, end) in [(first, mid), (mid, end), (whole, whole + PAGE_4K), (whole + PAGE_4K, whole + 3 * PAGE_4K)] {
                close(start, end, true);
            }
        }
        assert_eq!(live_managed_ranges_for(owner), kept);
        assert_eq!(frees(), [0; 9]);

        // 3. The last reference to the file goes.
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe { nv_rs_uvm_file_release(file) };
        assert_eq!(frees(), [0, 1, 1, 1, 1, 1, 1, 1, 1]);
        // SAFETY: the test holds `PageTreesTestGuard`; the null device matches the one tree of the test.
        unsafe { nv_rs_uvm_retire_gpu_page_trees(ptr::null_mut()) };
        assert_eq!(frees(), [1; 9]);
        // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
        unsafe {
            let table = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
            assert!(table.iter().all(|slot| !slot.active && !slot.pending_free));
            table.clear_and_free();
        }
    }

    /// Pushes a tree of `owner` whose 2 MiB PTE maps the window at `base`.
    fn push_tree_with_2m_pte(page_trees: &PageTreesTestGuard, gpu: u32, owner: usize, base: u64) {
        let mut tree = tree_with_root(gpu);
        tree.token = u64::from(gpu);
        tree.owner = owner;
        assert_eq!(tree.write_pte_2m(base, pte_2m(0x4000_0000)), HugeMapResult::Mapped);
        page_trees.push(tree);
    }

    /// What an unconfirmed channel stop makes of the tree `token`: `Unstopped`, then `Kept` when its GPU VA space goes.
    fn hold_tree(token: u64, hold: TreeHold) {
        let mut backend = KernelUvmBackend::default();
        assert!(backend.hold_gpu_va_space(token).is_ok());
        if hold == TreeHold::Kept {
            assert!(backend.keep_gpu_va_space(token).is_ok());
        }
    }

    /// The first `N` pages at `base` that the tree of `gpu` maps; `None` while its 2 MiB PTE maps them all.
    fn small_ptes_of_gpu<const N: usize>(gpu: u32, base: u64) -> Option<[bool; N]> {
        // SAFETY: the caller holds `PageTreesTestGuard`, which serializes `PAGE_TREES`.
        let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let tree = trees.iter().find(|tree| tree.active && tree.gpu_id == gpu).unwrap();
        let (p0, i0) = tree.pde0_of(base).unwrap();
        if tree.pde0_low(p0, i0).unwrap() & mmu_v2::PTE_VALID_TRUE != 0 {
            return None;
        }
        let small = tree.find_child(p0, i0).unwrap();
        Some(core::array::from_fn(|i| table_word(tree, small, i as u16) & mmu_v2::PTE_VALID_TRUE != 0))
    }

    /// How often each of `pages` was freed.
    fn frees_of(pages: &[*mut c_void]) -> std::vec::Vec<u32> {
        // SAFETY: the counter only compares the pointer.
        pages.iter().map(|&page| unsafe { nv_rs_test_uvm_frees_of(page) }).collect()
    }

    /// Splits, a partial close and a whole-span close without memory while a channel in one GPU's tree may still run
    /// (#2107): that tree keeps its 2 MiB PTE and every closed page keeps its backing. A healthy tree of the same file
    /// gets its 2 MiB PTE split, retried by the drain when the first try fails, and loses exactly the closed pages.
    #[test]
    fn eager_uvm_split_and_partial_close_keep_what_a_held_tree_maps() {
        const HELD: u32 = 3;
        const HEALTHY: u32 = 4;
        for hold in [TreeHold::Unstopped, TreeHold::Kept] {
            let page_trees = PageTreesTestGuard::lock();
            let file = eager_vma_fixture();
            let owner = file as usize;
            let base = 0x5c00_0000u64;
            let at = |page: u64| base + page * PAGE_4K;
            let pages = mmap_eager(file, base, 6);
            // the trees come after the mmap: an eager mmap would need DMA addresses for them
            for gpu in [HELD, HEALTHY] {
                push_tree_with_2m_pte(&page_trees, gpu, owner, base);
            }
            hold_tree(u64::from(HELD), hold);
            // (base, pages, unmap_pending, unheld_unmap_pending) of each closed range
            let pending = || {
                // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
                let mut found = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }
                    .iter()
                    .filter(|slot| slot.pending_free)
                    .map(|slot| (slot.base, slot.pages, slot.unmap_pending, slot.unheld_unmap_pending))
                    .collect::<std::vec::Vec<_>>();
                found.sort();
                found
            };
            let live = || {
                live_managed_ranges_for(owner)
                    .iter()
                    .map(|slot| (slot.0, slot.1))
                    .collect::<std::vec::Vec<_>>()
            };
            let split = |boundary: u64| {
                // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
                assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, boundary) }, 0);
            };
            let close = |start: u64, end: u64| {
                // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
                assert!(unsafe {
                    nv_rs_uvm_file_vma_closed(file, start, end, false, ptr::null_mut(), ptr::null_mut())
                });
            };
            let drain = || {
                // SAFETY: the test holds `PageTreesTestGuard`, which serializes the tables the drain walks.
                let _ = unsafe { nv_rs_uvm_drain_deferred_frees() };
            };

            // 1. A split, its rollback and the split again touch no tree and leave nothing pending.
            split(at(2));
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_vma_unsplit(file, at(2)) };
            split(at(2));
            assert_eq!(live(), [(base, 2), (at(2), 4)]);
            assert!(pending().is_empty());

            // 2. A partial close whose split of the healthy tree's 2 MiB PTE fails, then the drain's retry.
            {
                let _tlb = TlbInvalidateGuard::fails();
                close(at(2), at(4));
            }
            assert_eq!(live(), [(base, 2), (at(4), 2)]);
            assert_eq!(pending(), [(at(2), 2, true, true)], "{hold:?}");
            let _tlb = TlbInvalidateGuard::completes();
            drain();
            assert_eq!(pending(), [(at(2), 2, true, false)], "{hold:?}");
            assert_eq!(small_ptes_of_gpu(HEALTHY, base), Some([true, true, false, false, true, true]));
            assert_eq!(small_ptes_of_gpu::<6>(HELD, base), None, "{hold:?}: a held tree keeps its 2 MiB PTE");
            assert_eq!(frees_of(&pages), [0; 6]);

            // 3. The held tree still maps the closed pages, so nothing new is mapped at their address.
            let (mut dummy_vma, mut kind) = (0u64, 0xffu8);
            // SAFETY: `file` is the initialized fixture and `dummy_vma` / `kind` are valid local pointers.
            let rc = unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    at(2),
                    at(4),
                    at(2),
                    true,
                    true,
                    &mut kind,
                )
            };
            assert_eq!((rc, kind), (-11, 0xff), "BUSY_RETRY is EAGAIN");

            // 4. A partial close without memory tears down the whole lower half; the pages stay all the same.
            {
                let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
                close(base, at(1));
            }
            assert_eq!(live(), [(at(4), 2)]);
            drain();
            assert_eq!(pending(), [(base, 2, true, false), (at(2), 2, true, false)], "{hold:?}");
            assert_eq!(small_ptes_of_gpu(HEALTHY, base), Some([false, false, false, false, true, true]));
            assert_eq!(small_ptes_of_gpu::<6>(HELD, base), None, "{hold:?}");
            assert_eq!(frees_of(&pages), [0; 6]);

            // 5. With the held tree gone the closed pages go once; the surviving ones stay until the release.
            // SAFETY: the test holds `PageTreesTestGuard`, which serializes `PAGE_TREES` and `SEM_POOLS`.
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                let held = trees.iter_mut().find(|tree| tree.gpu_id == HELD).unwrap();
                held.destroy(&mut *ptr::addr_of_mut!(SEM_POOLS));
            }
            drain();
            assert!(pending().is_empty());
            assert_eq!(frees_of(&pages), [1, 1, 1, 1, 0, 0]);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_release(file) };
            assert_eq!(frees_of(&pages), [1; 6]);
            // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
            unsafe { (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free() };
        }
    }

    /// A process dies with a split mapping and the channel stop at the file release is unconfirmed: the closes and the
    /// release free nothing, both halves wait for the kept tree under one retirement id, and that id is not handed out
    /// again before the last of them is gone.
    #[test]
    fn eager_uvm_split_mapping_of_a_dying_process_waits_for_a_kept_tree() {
        use core::sync::atomic::Ordering;
        const GPU: u32 = 3;
        let page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let base = 0x5d00_0000u64;
        let (mid, end) = (base + 2 * PAGE_4K, base + 4 * PAGE_4K);
        let pages = mmap_eager(file, base, 4);
        push_tree_with_2m_pte(&page_trees, GPU, owner, base);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, mid) }, 0);
        for (start, end) in [(base, mid), (mid, end)] {
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert!(unsafe {
                nv_rs_uvm_file_vma_closed(file, start, end, true, ptr::null_mut(), ptr::null_mut())
            });
        }
        assert_eq!(live_managed_ranges_for(owner).len(), 2);

        // The release stops the channels before it frees managed memory (`VaSpace::destroy`).
        hold_tree(u64::from(GPU), TreeHold::Kept);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe { nv_rs_uvm_file_release(file) };
        assert_eq!(frees_of(&pages), [0; 4]);
        assert_eq!(small_ptes_of_gpu::<4>(GPU, base), None, "a kept tree keeps its 2 MiB PTE");
        // SAFETY: the test holds `PageTreesTestGuard`, which serializes `PAGE_TREES`.
        let id = unsafe { &*ptr::addr_of!(PAGE_TREES) }.as_slice()[0].closed_owner;
        assert_ne!(id, 0);
        // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
        let waiting = unsafe { &*ptr::addr_of!(MANAGED_RANGES) }
            .iter()
            .filter(|slot| slot.pending_free)
            .map(|slot| (slot.base, slot.pages, slot.closed_owner))
            .collect::<std::vec::Vec<_>>();
        assert_eq!(waiting, [(base, 2, id), (mid, 2, id)]);
        NEXT_CLOSED_OWNER.store(id, Ordering::Relaxed);
        assert_ne!(next_closed_owner(), id);

        // SAFETY: the test holds `PageTreesTestGuard`; the null device matches the one tree of the test.
        unsafe { nv_rs_uvm_retire_gpu_page_trees(ptr::null_mut()) };
        assert_eq!(frees_of(&pages), [1; 4]);
        NEXT_CLOSED_OWNER.store(id, Ordering::Relaxed);
        assert_eq!(next_closed_owner(), id);
        // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
        unsafe { (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free() };
    }

    /// The VA space's mm file closes ([`nv_rs_uvm_file_mm_shutdown`]) while a split mapping exists: the managed pages
    /// stay. After it an mmap is refused without a trace, a munmap still frees its pages unless a channel stop was not
    /// confirmed, the closes of the dying mm free nothing, and the rest goes once at the release, or with the kept tree.
    /// The mm comes from a 6xx profile, or without one from the RM major the process negotiated.
    #[test]
    fn eager_uvm_ranges_outlive_the_mm_shutdown() {
        const GPU: u32 = 3;
        for (confirmed, profile, major) in [
            (true, Some(0), None),
            (false, Some(0), None),
            (true, None, Some(610)),
            (false, None, Some(610)),
        ] {
            let page_trees = PageTreesTestGuard::lock();
            let file = eager_vma_fixture();
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { (&mut *file).latch_init_flags_mask(major) };
            let owner = file as usize;
            let base = 0x5e00_0000u64;
            let at = |page: u64| base + page * PAGE_4K;
            let pages = mmap_eager(file, base, 6);
            push_tree_with_2m_pte(&page_trees, GPU, owner, base);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, at(4)) }, 0);
            let live = || {
                live_managed_ranges_for(owner)
                    .iter()
                    .map(|slot| (slot.0, slot.1))
                    .collect::<std::vec::Vec<_>>()
            };
            let close = |start: u64, end: u64, exiting: bool| {
                // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
                assert!(unsafe {
                    nv_rs_uvm_file_vma_closed(file, start, end, exiting, ptr::null_mut(), ptr::null_mut())
                });
            };
            let _tlb = TlbInvalidateGuard::completes();

            // A VA space with an mm, as `nv_rs_uvm_ioctl` sees it.
            nv_rs_core::profile::select(profile);
            nv_rs_uvm_set_module_config(ModuleConfig::MMU_NOTIFIERS | ModuleConfig::ENABLE_VA_SPACE_MM);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert!(unsafe { nv_rs_uvm_file_mm_enabled(file) });
            if !confirmed {
                // what the shutdown makes of the tree of a channel with an unconfirmed stop; the fixture has none
                hold_tree(u64::from(GPU), TreeHold::Unstopped);
            }
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_mm_shutdown(file) };
            assert_eq!(live(), [(base, 4), (at(4), 2)]);
            assert_eq!(small_ptes_of_gpu::<6>(GPU, base), None);
            assert_eq!(frees_of(&pages), [0; 6]);

            // The C side has no mm to compare any more.
            let (mut dummy_vma, mut kind) = (0u64, 0xffu8);
            // SAFETY: `file` is the initialized fixture and `dummy_vma` / `kind` are valid local pointers.
            let rc = unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    at(8),
                    at(9),
                    at(8),
                    true,
                    false,
                    &mut kind,
                )
            };
            nv_rs_uvm_set_module_config(0);
            nv_rs_core::profile::select(None);
            assert_eq!((rc, kind), (EOPNOTSUPP, 0xff));
            assert_eq!(live(), [(base, 4), (at(4), 2)]);

            close(at(5), at(6), false);
            assert_eq!(live(), [(base, 4), (at(4), 1)]);
            assert_eq!(frees_of(&pages), [0, 0, 0, 0, 0, u32::from(confirmed)]);
            close(base, at(4), true);
            close(at(4), at(5), true);
            assert_eq!(live(), [(base, 4), (at(4), 1)]);
            assert_eq!(frees_of(&pages[..5]), [0; 5]);

            if !confirmed {
                // the release finds the GPU VA space unstopped and keeps it whole (`VaSpace::destroy`)
                hold_tree(u64::from(GPU), TreeHold::Kept);
            }
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe { nv_rs_uvm_file_release(file) };
            assert_eq!(frees_of(&pages), [u32::from(confirmed); 6]);
            // SAFETY: the test holds `PageTreesTestGuard`; the null device matches the one tree of the test.
            unsafe { nv_rs_uvm_retire_gpu_page_trees(ptr::null_mut()) };
            assert_eq!(frees_of(&pages), [1; 6]);
            // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
            unsafe { (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free() };
        }
    }

    /// Closing part of a window a 2 MiB PTE maps frees the closed pages only once that PTE is split. While the split's
    /// TLB invalidate does not complete, the pages stay pending, and a later drain splits and frees them.
    #[test]
    fn eager_uvm_partial_close_splits_the_2m_pte_before_freeing_pages() {
        let page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;
        let mut tree = tree_with_root(3);
        tree.owner = owner;
        // both windows are mapped before the file has a tree: an eager mmap would need DMA addresses for it
        let windows = [(0x5a00_0000u64, false), (0x5a20_0000, true)].map(|(base, invalidate_fails)| {
            assert_eq!(tree.write_pte_2m(base, pte_2m(0x4000_0000)), HugeMapResult::Mapped);
            (base, invalidate_fails, mmap_eager(file, base, 4))
        });
        page_trees.push(tree);
        for (base, invalidate_fails, pages) in windows {
            let (start, end) = (base + PAGE_4K, base + 3 * PAGE_4K);
            let pending = || {
                // SAFETY: the test holds `PageTreesTestGuard`, which serializes `MANAGED_RANGES`.
                unsafe { &*ptr::addr_of!(MANAGED_RANGES) }
                    .iter()
                    .filter(|slot| slot.pending_free)
                    .map(|slot| (slot.base, slot.pages, slot.unmap_pending))
                    .collect::<std::vec::Vec<_>>()
            };
            let close = || {
                // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
                assert!(unsafe {
                    nv_rs_uvm_file_vma_closed(file, start, end, false, ptr::null_mut(), ptr::null_mut())
                });
            };

            if invalidate_fails {
                let _tlb = TlbInvalidateGuard::fails();
                close();
                assert_eq!(pending(), [(start, 2, true)], "pages the GPU can reach must not be freed");
            }
            let _tlb = TlbInvalidateGuard::completes();
            if invalidate_fails {
                // SAFETY: the test holds `PageTreesTestGuard`, which serializes the tables the drain walks.
                assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
            } else {
                close();
            }
            assert!(pending().is_empty());
            assert_eq!(backing_pages(owner, base, 4), [pages[0], pages[3]]);

            assert_eq!(small_ptes_of_gpu(3, base), Some([true, false, false, true]));
        }
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe {
            nv_rs_uvm_file_release(file);
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    /// `munmap` of the middle of a mapping without any memory left for `.close`. Split at both VMA edges as `.open`
    /// does, the middle piece closes alone and its siblings keep their pages. Unsplit, C first gets the whole span to
    /// zap; the siblings' own closes then find nothing. Each page is freed once in both cases.
    #[test]
    fn eager_uvm_middle_vma_closes_under_oom_without_harm_to_its_siblings() {
        let _page_trees = PageTreesTestGuard::lock();
        let base = 0x5900_0000u64;
        let at = |page: u64| base + page * PAGE_4K;
        for split in [true, false] {
            let file = eager_vma_fixture();
            let owner = file as usize;
            let pages = mmap_eager(file, base, 4);
            if split {
                for boundary in [at(1), at(3)] {
                    // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
                    assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, boundary) }, 0);
                }
            }
            // SAFETY: `file` is exclusively owned by this test.
            let covered = unsafe { &*file }.enclosing_managed_span(at(1), at(3));
            assert_eq!(covered, Some(if split { (at(1), at(3)) } else { (at(0), at(4)) }));
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            let close = |start: u64, end: u64| {
                let mut span = (0u64, 0u64);
                // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`, and the
                // out-pointers are valid local pointers.
                let closed = unsafe {
                    nv_rs_uvm_file_vma_closed(file, start, end, false, &mut span.0, &mut span.1)
                };
                (closed, span)
            };
            if split {
                assert_eq!(close(at(1), at(3)), (true, (0, 0)));
                assert_eq!(backing_pages(owner, base, 4), [pages[0], pages[3]]);
                assert_eq!(frees_of(&pages), [0, 1, 1, 0]);
            } else {
                assert_eq!(close(at(1), at(3)), (false, (at(0), at(4))));
                assert_eq!(frees_of(&pages), [0; 4]);
                assert_eq!(close(at(0), at(4)), (true, (0, 0)));
                assert_eq!(frees_of(&pages), [1; 4]);
            }
            assert_eq!(close(at(0), at(1)), (true, (0, 0)));
            assert_eq!(close(at(3), at(4)), (true, (0, 0)));
            assert_eq!(frees_of(&pages), [1; 4]);
            assert!(live_managed_ranges_for(owner).is_empty());
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            unsafe {
                nv_rs_uvm_file_release(file);
                (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
            }
        }
    }

    #[test]
    fn eager_uvm_vma_split_and_partial_close_keeps_surviving_pages() {
        let _page_trees = PageTreesTestGuard::lock();
        let file = eager_vma_fixture();
        let owner = file as usize;

        let base = 0x5500_0000u64;
        let len = 4 * PAGE_4K;
        let mid = base + 2 * PAGE_4K;
        let mut dummy_vma = 0u64;
        let mut kind = 0xffu8;
        // SAFETY: `file` is initialized and `dummy_vma` / `kind` are valid local pointers.
        let invalid_rc = unsafe {
            nv_rs_uvm_file_mmap(
                file,
                (&mut dummy_vma as *mut u64).cast::<c_void>(),
                base,
                base + len,
                base,
                false,
                true,
                &mut kind,
            )
        };
        assert_eq!(invalid_rc, EINVAL);
        assert_eq!(kind, 0xff, "failed mmap must leave kind_out untouched");

        // 1. Real integrated `nv_rs_uvm_file_mmap` establishes BOTH `VaSpace` and `MANAGED_RANGES`.
        // SAFETY: `file` is initialized and `dummy_vma` / `kind` are valid local pointers; host
        // FFI stubs in `tests/kernel-unit/ffi.c` handle page allocation and `insert_page`.
        let mmap_rc = unsafe {
            nv_rs_uvm_file_mmap(
                file,
                (&mut dummy_vma as *mut u64).cast::<c_void>(),
                base,
                base + len,
                base,
                true,
                true,
                &mut kind,
            )
        };
        assert_eq!(mmap_rc, 0);
        assert_eq!(kind, 2, "eager managed mmap must report kind 2");
        // SAFETY: host test counter FFI in `tests/kernel-unit/ffi.c`.
        assert_eq!(unsafe { nv_rs_test_uvm_inserted_pages() }, 4);
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(base) }, 2);

        let initial_live = live_managed_ranges_for(owner);
        assert_eq!(initial_live.len(), 1);
        let (orig_base, orig_pages, orig_arr) = initial_live[0];
        assert_eq!((orig_base, orig_pages), (base, 4));
        // SAFETY: `orig_arr` owns 4 valid host page pointers allocated by `managed_map_cpu_gpu`.
        let (kept_p0, kept_p1, kept_p2, kept_p3) = unsafe {
            (
                ptr::read(orig_arr.add(0)),
                ptr::read(orig_arr.add(1)),
                ptr::read(orig_arr.add(2)),
                ptr::read(orig_arr.add(3)),
            )
        };

        // 2. OOM during `nv_rs_uvm_file_vma_split` (left-array or right-array allocation) must
        //    roll back cleanly and leave BOTH `VaSpace` and `MANAGED_RANGES` untouched.
        for succeed_count in [0usize, 1usize] {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(succeed_count);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, mid) }, -12);
            drop(_oom);
            assert_eq!(live_managed_ranges_for(owner), [(base, 4, orig_arr)]);
            // SAFETY: `file` is exclusively owned by this test.
            assert_eq!(unsafe { (&*file).managed_range_kind_at(base) }, 2);
            // SAFETY: `file` is exclusively owned by this test.
            assert_eq!(unsafe { (&*file).managed_range_kind_at(mid) }, 0);
        }

        // 3. Split at midpoint and again at `base + PAGE_4K`, then close `[base, mid)` through
        //    the exported `nv_rs_uvm_file_vma_closed` callback (exercising `vma_closed_range` ->
        //    `close_managed` -> `managed_unmap_range` -> `close_eager_range`).
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, mid) }, 0);
        {
            let live = live_managed_ranges_for(owner);
            assert_eq!(live.len(), 2);
            assert_eq!((live[0].0, live[0].1), (base, 2));
            assert_eq!((live[1].0, live[1].1), (mid, 2));
            assert_ne!(live[0].2, live[1].2);
            // SAFETY: each split array owns 2 valid page pointers.
            unsafe {
                assert_eq!(ptr::read(live[0].2.add(0)), kept_p0);
                assert_eq!(ptr::read(live[0].2.add(1)), kept_p1);
                assert_eq!(ptr::read(live[1].2.add(0)), kept_p2);
                assert_eq!(ptr::read(live[1].2.add(1)), kept_p3);
            }
        }
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert_eq!(unsafe { nv_rs_uvm_file_vma_split(file, base + PAGE_4K) }, 0);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert!(unsafe {
            nv_rs_uvm_file_vma_closed(file, base, mid, false, ptr::null_mut(), ptr::null_mut())
        });

        {
            // SAFETY: `file` is exclusively owned by this test.
            assert_eq!(unsafe { (&*file).managed_range_kind_at(base) }, 0);
            // SAFETY: `file` is exclusively owned by this test.
            assert_eq!(unsafe { (&*file).managed_range_kind_at(mid) }, 2);
            let live = live_managed_ranges_for(owner);
            assert_eq!(live.len(), 1);
            assert_eq!((live[0].0, live[0].1), (mid, 2));
            // SAFETY: `live[0].2` owns 2 valid page pointers for `[mid, base + len)`.
            unsafe {
                assert_eq!(ptr::read(live[0].2.add(0)), kept_p2);
                assert_eq!(ptr::read(live[0].2.add(1)), kept_p3);
            }
        }

        // 4. Pre-6.9 fork fallback `nv_rs_uvm_file_vma_remap_cpu` re-inserts the 2 surviving pages.
        // SAFETY: host test counter FFI + `file` / `dummy_vma` are valid local pointers.
        unsafe {
            nv_rs_test_uvm_mmap_reset(0, 16 * 1024 * 1024);
            assert_eq!(
                nv_rs_uvm_file_vma_remap_cpu(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    mid,
                    base + len,
                ),
                0
            );
            assert_eq!(nv_rs_test_uvm_inserted_pages(), 2);
        }

        // 5. Re-mmap on the EXACT SAME freed interval `[base, mid)` succeeds cleanly, then
        //    close it and verify interior-close OOM atomicity + infallible callback fallback
        //    on a fresh 4-page unsplit mapping at `base2`.
        let mut kind_re = 0xffu8;
        // SAFETY: `file` is initialized and `dummy_vma` / `kind_re` are valid local pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    base,
                    mid,
                    base,
                    true,
                    true,
                    &mut kind_re,
                )
            },
            0,
            "re-mmap on exact freed [base, mid) interval must succeed"
        );
        assert_eq!(kind_re, 2);
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert!(unsafe {
            nv_rs_uvm_file_vma_closed(file, base, mid, false, ptr::null_mut(), ptr::null_mut())
        });

        let base2 = 0x5600_0000u64;
        let inner_start = base2 + PAGE_4K;
        let inner_end = base2 + 3 * PAGE_4K;
        let mut kind2 = 0xffu8;
        // SAFETY: `file` is initialized and `dummy_vma` / `kind2` are valid local pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    base2,
                    base2 + len,
                    base2,
                    true,
                    true,
                    &mut kind2,
                )
            },
            0
        );
        assert_eq!(kind2, 2);
        let (orig_arr, orig_p0, orig_p1, orig_p2, orig_p3) = {
            let live = live_managed_ranges_for(owner);
            assert_eq!(live.len(), 2);
            assert_eq!((live[1].0, live[1].1), (base2, 4));
            let arr = live[1].2;
            // SAFETY: `arr` owns 4 live page pointers from `nv_rs_uvm_file_mmap`.
            unsafe {
                (
                    arr,
                    ptr::read(arr.add(0)),
                    ptr::read(arr.add(1)),
                    ptr::read(arr.add(2)),
                    ptr::read(arr.add(3)),
                )
            }
        };

        // 5a. Interior close `[base2 + 4K, base2 + 12K)` with OOM injected AFTER 1st and 2nd
        //     pointer-array allocations (`fail_after(1)` and `fail_after(2)`): must roll back
        //     completely so BOTH `VaSpace` and `MANAGED_RANGES` remain untouched (same single
        //     4-page slot, identical `cpu_pages` pointer, all 4 original page pointers intact).
        for allow_allocs in [0usize, 1, 2] {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(allow_allocs);
            let mut backend = KernelUvmBackend::default();
            // SAFETY: `CURRENT_UVM_FILE` and `file` are serialized under `PageTreesTestGuard`.
            let oom_res = unsafe {
                *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
                let res = (&mut *file).vma_closed_range(&mut backend, inner_start, inner_end, false);
                *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
                res
            };
            assert_eq!(
                oom_res,
                Ok(status::NO_MEMORY),
                "interior close with allow_allocs={allow_allocs} must fail atomically with NO_MEMORY"
            );
            // SAFETY: `file` is exclusively owned by this test.
            assert_eq!(unsafe { (&*file).managed_range_kind_at(base2) }, 2);
            let after_oom = live_managed_ranges_for(owner);
            assert_eq!(after_oom.len(), 2);
            assert_eq!((after_oom[0].0, after_oom[0].1), (mid, 2));
            assert_eq!((after_oom[1].0, after_oom[1].1), (base2, 4));
            assert_eq!(
                after_oom[1].2, orig_arr,
                "failed interior split must not replace or split MANAGED_RANGES array"
            );
            // SAFETY: `orig_arr` was untouched and still owns all 4 page pointers.
            unsafe {
                assert_eq!(ptr::read(orig_arr.add(0)), orig_p0);
                assert_eq!(ptr::read(orig_arr.add(1)), orig_p1);
                assert_eq!(ptr::read(orig_arr.add(2)), orig_p2);
                assert_eq!(ptr::read(orig_arr.add(3)), orig_p3);
            }
        }

        // 5b. Exported `nv_rs_uvm_file_vma_closed` with C out-pointers under persistent OOM
        //     reports `false` with exact enclosing span `[base2, base2 + len)` (both layers
        //     still intact until C zaps the enclosing span), then the follow-up whole-span
        //     call succeeds with ZERO allocations while OOM stays active, allowing immediate
        //     re-`mmap` at the EXACT same `base2`.
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            let mut enc_start = 0u64;
            let mut enc_end = 0u64;
            // SAFETY: `file`, `enc_start`, and `enc_end` are valid local pointers.
            let closed = unsafe {
                nv_rs_uvm_file_vma_closed(
                    file,
                    inner_start,
                    inner_end,
                    false,
                    &mut enc_start,
                    &mut enc_end,
                )
            };
            assert!(!closed);
            assert_eq!((enc_start, enc_end), (base2, base2 + len));
            assert_eq!(live_managed_ranges_for(owner).len(), 2);

            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            // With `FailAfterGuard::fail_after(0)` still active, succeeding here proves
            // enclosing whole-span teardown required zero heap allocations.
            let fallback_ok = unsafe {
                nv_rs_uvm_file_vma_closed(file, enc_start, enc_end, false, ptr::null_mut(), ptr::null_mut())
            };
            assert!(fallback_ok);
        }
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(base2) }, 0);
        assert_eq!(live_managed_ranges_for(owner).len(), 1);

        // Re-mmap at the EXACT SAME freed `base2` succeeds, then test direct null-out-pointer
        // fallback under persistent OOM tearing down the enclosing span immediately so `base2`
        // can be remapped again without stale reservations.
        // SAFETY: `file` is initialized and `dummy_vma` / `kind2` are valid local pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    base2,
                    base2 + len,
                    base2,
                    true,
                    true,
                    &mut kind2,
                )
            },
            0,
            "re-mmap at exact freed base2 after OOM fallback must succeed"
        );
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
            assert!(unsafe {
                nv_rs_uvm_file_vma_closed(
                    file,
                    inner_start,
                    inner_end,
                    false,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            });
        }
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(base2) }, 0);
        assert_eq!(live_managed_ranges_for(owner).len(), 1);

        // Re-mmap at `base2` again with healthy memory and verify normal interior close splits
        // cleanly into left `[base2, inner_start)` and right `[inner_end, base2 + len)`.
        // SAFETY: `file` is initialized and `dummy_vma` / `kind2` are valid local pointers.
        assert_eq!(
            unsafe {
                nv_rs_uvm_file_mmap(
                    file,
                    (&mut dummy_vma as *mut u64).cast::<c_void>(),
                    base2,
                    base2 + len,
                    base2,
                    true,
                    true,
                    &mut kind2,
                )
            },
            0
        );
        let (re_p0, re_p3) = {
            let live = live_managed_ranges_for(owner);
            assert_eq!(live.len(), 2);
            // SAFETY: `live[1].2` owns 4 live page pointers.
            unsafe { (ptr::read(live[1].2.add(0)), ptr::read(live[1].2.add(3))) }
        };
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        assert!(unsafe {
            nv_rs_uvm_file_vma_closed(
                file,
                inner_start,
                inner_end,
                false,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(base2) }, 2);
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(inner_start) }, 0);
        // SAFETY: `file` is exclusively owned by this test.
        assert_eq!(unsafe { (&*file).managed_range_kind_at(inner_end) }, 2);
        {
            let live = live_managed_ranges_for(owner);
            assert_eq!(live.len(), 3);
            assert_eq!((live[1].0, live[1].1), (base2, 1));
            assert_eq!((live[2].0, live[2].1), (inner_end, 1));
            // SAFETY: surviving outer slots each own 1 live page pointer.
            unsafe {
                assert_eq!(ptr::read(live[1].2.add(0)), re_p0);
                assert_eq!(ptr::read(live[2].2.add(0)), re_p3);
            }
        }

        // 6. Close surviving pieces and release file cleanly.
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe {
            assert!(nv_rs_uvm_file_vma_closed(
                file,
                mid,
                base + len,
                false,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert!(nv_rs_uvm_file_vma_closed(
                file,
                base2,
                inner_start,
                false,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert!(nv_rs_uvm_file_vma_closed(
                file,
                inner_end,
                base2 + len,
                false,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
        }
        assert!(live_managed_ranges_for(owner).is_empty());
        // SAFETY: `file` is initialized and serialized under `PageTreesTestGuard`.
        unsafe {
            nv_rs_uvm_file_release(file);
            (*ptr::addr_of_mut!(MANAGED_RANGES)).clear_and_free();
        }
    }

    #[test]
    fn map_external_sysmem_single_seg_fast_path_2m_64k_and_4k_offsets() {
        const GPU: u32 = 26;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];

        // 1. 2 MiB-aligned single-seg DMA base -> 2 MiB PTEs with 0 batched fetches.
        let va_2m = 0x2_0000_0000u64;
        let dma_2m = 0x5_0000_0000u64;
        let mut batch_calls = 0usize;
        let mut single_args = None;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    va_2m,
                    2 * PAGE_2M,
                    17,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |sp, cnt| {
                        single_args = Some((sp, cnt));
                        Ok(dma_2m)
                    },
                    |_page, _out| {
                        batch_calls += 1;
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(single_args, Some((17, 1024)));
        assert_eq!(batch_calls, 0);
        for w in 0..2u64 {
            let (p0, i0) = tree.pde0_of(va_2m + w * PAGE_2M).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            assert!(tree.find_big_child(p0, i0).is_none());
            assert_eq!(
                tree.read64(p0, u32::from(i0) * 16).unwrap(),
                expected_sysmem_pte(dma_2m + w * PAGE_2M, false)
            );
        }

        // 2. 64 KiB-aligned (non-2M) single-seg DMA base -> 64 KiB big PTEs, 0 batched fetches.
        let va_64k = 0x2_0040_0000u64;
        let dma_64k = 0x6_0001_0000u64;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    va_64k,
                    PAGE_2M,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| Ok(dma_64k),
                    |_page, _out| {
                        batch_calls += 1;
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(batch_calls, 0);
        let (p0, i0) = tree.pde0_of(va_64k).unwrap();
        let bp = tree.find_big_child(p0, i0).unwrap();
        assert!(tree.find_child(p0, i0).is_none());
        for chunk in 0..32u64 {
            assert_eq!(
                tree.read64(bp, (chunk as u32) * 8).unwrap(),
                expected_sysmem_pte(dma_64k + chunk * PAGE_64K, false)
            );
        }

        // 3. +4 KiB-aligned (non-64K) single-seg DMA base, as behind the guard page of stock divergence SD-26 -> 4 KiB PTEs,
        //    0 batched fetches.
        let va_4k = 0x2_0060_0000u64;
        let dma_4k = 0x7_0000_1000u64;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    va_4k,
                    PAGE_2M,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| Ok(dma_4k),
                    |_page, _out| {
                        batch_calls += 1;
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(batch_calls, 0);
        let (p0, i0) = tree.pde0_of(va_4k).unwrap();
        let sp = tree.find_child(p0, i0).unwrap();
        assert!(tree.find_big_child(p0, i0).is_none());
        for pg in [0u64, 1, 15, 16, 255, 511] {
            assert_eq!(
                tree.read64(sp, (pg as u32) * 8).unwrap(),
                expected_sysmem_pte(dma_4k + pg * PAGE_4K, false)
            );
        }

        // 4. Matching +4 KiB VA & +4 KiB DMA base -> 15x4K head + 2x64K big middle + 1x4K tail.
        let va_mix = 0x2_0080_1000u64;
        let dma_mix = 0x8_0000_1000u64;
        let mix_pages = 15 + 32 + 1;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    va_mix,
                    mix_pages * PAGE_4K,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| Ok(dma_mix),
                    |_page, _out| {
                        batch_calls += 1;
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(batch_calls, 0);
        let (p0, i0) = tree.pde0_of(va_mix).unwrap();
        let sp = tree.find_child(p0, i0).unwrap();
        let bp = tree.find_big_child(p0, i0).unwrap();
        for pg in 0..15u64 {
            assert_eq!(
                tree.read64(sp, ((1 + pg) as u32) * 8).unwrap(),
                expected_sysmem_pte(dma_mix + pg * PAGE_4K, false)
            );
        }
        for chunk in 1..3u64 {
            assert_eq!(
                tree.read64(bp, (chunk as u32) * 8).unwrap(),
                expected_sysmem_pte(0x8_0000_0000u64 + chunk * PAGE_64K, false)
            );
        }
        assert_eq!(
            tree.read64(sp, 48 * 8).unwrap(),
            expected_sysmem_pte(dma_mix + 47 * PAGE_4K, false)
        );

        // SAFETY: Test-only simulated RM API lock for tearing down `fake_vid_mem` tables.
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[test]
    fn map_external_sysmem_single_seg_fallback_and_empty_lengths() {
        const GPU: u32 = 27;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];
        let base = 0x3_0000_0000u64;

        // 1. NOT_SUPPORTED falls back to batched fetches seamlessly.
        let mut batch_calls = 0usize;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    base,
                    4 * PAGE_4K,
                    10,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| Err(status::NOT_SUPPORTED),
                    |page, out| {
                        batch_calls += 1;
                        assert_eq!(page, 10);
                        for (i, slot) in out.iter_mut().enumerate() {
                            *slot = 0x9_0000_0000u64 + (i as u64) * 2 * PAGE_4K;
                        }
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(batch_calls, 1);
        let (p0, i0) = tree.pde0_of(base).unwrap();
        let sp = tree.find_child(p0, i0).unwrap();
        for i in 0..4u64 {
            assert_eq!(
                tree.read64(sp, (i as u32) * 8).unwrap(),
                expected_sysmem_pte(0x9_0000_0000u64 + i * 2 * PAGE_4K, false)
            );
        }

        // 1b. Transient NO_MEMORY from the optional single-seg probe falls back to the batched
        // path and preserves `fetch_window_dmas` batch-halving recovery.
        let mut oom_fallback_sizes = Vec::new();
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    base + PAGE_2M,
                    4 * PAGE_4K,
                    20,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| Err(status::NO_MEMORY),
                    |page, out| {
                        oom_fallback_sizes.push((page, out.len()));
                        if out.len() > 2 {
                            return status::NO_MEMORY.0;
                        }
                        for (i, slot) in out.iter_mut().enumerate() {
                            *slot = 0x9_1000_0000u64 + ((page - 20) + i as u64) * 2 * PAGE_4K;
                        }
                        0
                    },
                )
                .unwrap();
            });
        }
        assert_eq!(oom_fallback_sizes, vec![(20, 4), (20, 2), (22, 2)]);
        let (p0_oom, i0_oom) = tree.pde0_of(base + PAGE_2M).unwrap();
        let sp_oom = tree.find_child(p0_oom, i0_oom).unwrap();
        for i in 0..4u64 {
            assert_eq!(
                tree.read64(sp_oom, (i as u32) * 8).unwrap(),
                expected_sysmem_pte(0x9_1000_0000u64 + i * 2 * PAGE_4K, false)
            );
        }

        // 2. Zero-length and unaligned lengths never invoke either DMA closure.
        let mut touched_single = false;
        let mut touched_batch = false;
        // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
        unsafe {
            with_rmapi_lock(|| {
                map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    base,
                    0,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| {
                        touched_single = true;
                        Ok(0)
                    },
                    |_page, _out| {
                        touched_batch = true;
                        0
                    },
                )
                .unwrap();
                let align_err = map_external_sysmem_runs_with(
                    &mut tree,
                    &mut dma_buf,
                    base,
                    123,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_sp, _cnt| {
                        touched_single = true;
                        Ok(0)
                    },
                    |_page, _out| {
                        touched_batch = true;
                        0
                    },
                )
                .unwrap_err();
                assert_eq!(align_err.status, status::INVALID_ARGUMENT);
                assert_eq!(align_err.stage, c"host-align");
            });
        }
        assert!(!touched_single && !touched_batch);

        // SAFETY: Test-only simulated RM API lock for tearing down `fake_vid_mem` tables.
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// What the consumer makes of every answer `nv_rs_rmapi_os_dma_single_seg` can give (the contract at its C
    /// definition; its side is checked by `tests/offline/test_rmapi_dma_o1_sync_and_single_seg.py`, case 5).
    #[test]
    fn map_external_sysmem_single_seg_contract_table() {
        const GPU: u32 = 29;
        const DMA: u64 = 0xb_0000_0000;
        const BATCH_DMA: u64 = 0xd_0000_0000;
        /// Where the PTEs come from, or the status nothing is mapped with.
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Want {
            Probe,
            Batch,
            Refused(NvStatus),
        }
        use Want::{Batch, Probe, Refused};
        // the address `pages` pages below 2^64
        let below_top = |pages: u64| u64::MAX - pages * PAGE_4K + 1;
        let cases = [
            (Ok(DMA), 2, Probe),
            (Ok(0), 2, Probe),
            // the end of the span is the last page boundary that fits
            (Ok(below_top(3)), 2, Probe),
            (Ok(below_top(514)), 513, Probe),
            // it is 2^64, or behind it
            (Ok(below_top(2)), 2, Refused(status::INVALID_ADDRESS)),
            (Ok(below_top(513)), 513, Refused(status::INVALID_ADDRESS)),
            (Ok(below_top(1)), 1, Refused(status::INVALID_ADDRESS)),
            (Ok(below_top(1)), 2, Refused(status::INVALID_ADDRESS)),
            // not page-aligned
            (Ok(DMA + 0x800), 2, Refused(status::INVALID_ADDRESS)),
            (Ok(1), 1, Refused(status::INVALID_ADDRESS)),
            (Ok(u64::MAX), 1, Refused(status::INVALID_ADDRESS)),
            // the two statuses that fall back, and all others
            (Err(status::NOT_SUPPORTED), 2, Batch),
            (Err(status::NO_MEMORY), 2, Batch),
            (Err(status::INVALID_ARGUMENT), 2, Refused(status::INVALID_ARGUMENT)),
            (Err(status::INVALID_ADDRESS), 2, Refused(status::INVALID_ADDRESS)),
            (Err(status::BUSY_RETRY), 2, Refused(status::BUSY_RETRY)),
            (Err(NvStatus(u32::MAX)), 2, Refused(NvStatus(u32::MAX))),
        ];
        let base = 0x5_0000_0000u64;
        for (answer, pages, want) in cases {
            let _tlb = TlbInvalidateGuard::completes();
            let _vid = fake_vid_mem::install(GPU, 1, 16);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            let mut dma_buf = [0u64; 512];
            let mut probes = Vec::new();
            let mut batch_calls = 0usize;
            let before = fake_vid_mem::with(|fake| fake.words.clone());
            // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
            let result = unsafe {
                with_rmapi_lock(|| {
                    map_external_sysmem_runs_with(
                        &mut tree,
                        &mut dma_buf,
                        base,
                        pages * PAGE_4K,
                        7,
                        Protection::ReadWriteAtomic,
                        false,
                        mmu_v2::PTE_KIND_GENERIC_16BX2,
                        |start, count| {
                            probes.push((start, count));
                            answer
                        },
                        |start, out| {
                            batch_calls += 1;
                            for (page, slot) in (start - 7..).zip(out.iter_mut()) {
                                *slot = BATCH_DMA + page * PAGE_4K;
                            }
                            0
                        },
                    )
                })
            };
            let case = format!("{answer:x?}, {pages} pages");
            assert_eq!(probes, [(7, pages)], "{case}");
            assert_eq!(batch_calls, usize::from(want == Batch), "{case}");
            let first = match want {
                Probe => answer.unwrap(),
                Batch => BATCH_DMA,
                Refused(expected) => {
                    let err = result.unwrap_err();
                    assert_eq!(
                        (err.status, err.stage, err.mapped_bytes),
                        (expected, c"host-dma", 0),
                        "{case}"
                    );
                    assert!(fake_vid_mem::with(|fake| fake.words == before), "{case}");
                    // SAFETY: Test-only simulated RM API lock for tearing down `fake_vid_mem` tables.
                    unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
                    continue;
                }
            };
            result.unwrap();
            for page in [0, pages - 1] {
                let (p0, i0) = tree.pde0_of(base + page * PAGE_4K).unwrap();
                let sp = tree.find_child(p0, i0).unwrap();
                assert_eq!(
                    tree.read64(sp, (page % 512) as u32 * 8).unwrap(),
                    expected_sysmem_pte(first + page * PAGE_4K, false),
                    "{case}, page {page}"
                );
            }
            // SAFETY: Test-only simulated RM API lock for tearing down `fake_vid_mem` tables.
            unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        }
    }

    /// The DMA lookups of a mapping whose whole range is not admitted while its parts are (no memory for the
    /// whole-range PFN index), windows of 512 pages first. `tests/offline/test_rmapi_dma_o1_sync_and_single_seg.py`
    /// (case 4g) sends the 1024- and 8-page requests to the production C lookup.
    #[test]
    fn map_external_sysmem_whole_range_admission_exhaustion_request_sequence() {
        const GPU: u32 = 28;
        // (start page, page count, admitted)
        type Request = (u64, u64, bool);
        let cases: [(u64, &[Request]); 3] = [
            // two windows, neither covers the allocation
            (1024, &[(0, 512, true), (512, 512, true)]),
            // the first window covers the whole allocation: refused like the probe, then halved
            (512, &[(0, 512, false), (0, 256, true), (256, 256, true)]),
            (8, &[(0, 8, false), (0, 4, true), (4, 4, true)]),
        ];
        let base = 0x4_0000_0000u64;
        // not contiguous, so every page has its own PTE
        let page_dma = |page: u64| 0xc_0000_0000u64 + page * 2 * PAGE_4K;
        for (pages, expected) in cases {
            let _tlb = TlbInvalidateGuard::completes();
            let _vid = fake_vid_mem::install(GPU, 1, 16);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            let mut dma_buf = [0u64; 512];
            let mut probes = Vec::new();
            let mut requests: Vec<Request> = Vec::new();
            // SAFETY: Test-only simulated RM API lock for thread-local `fake_vid_mem`.
            unsafe {
                with_rmapi_lock(|| {
                    map_external_sysmem_runs_with(
                        &mut tree,
                        &mut dma_buf,
                        base,
                        pages * PAGE_4K,
                        0,
                        Protection::ReadWriteAtomic,
                        false,
                        mmu_v2::PTE_KIND_GENERIC_16BX2,
                        |start, count| {
                            probes.push((start, count));
                            Err(status::NOT_SUPPORTED)
                        },
                        |start, out| {
                            let count = out.len() as u64;
                            let admitted = count < pages;
                            requests.push((start, count, admitted));
                            if !admitted {
                                return status::NO_MEMORY.0;
                            }
                            for (page, slot) in (start..).zip(out.iter_mut()) {
                                *slot = page_dma(page);
                            }
                            0
                        },
                    )
                    .unwrap();
                });
            }
            assert_eq!(probes, [(0, pages)]);
            assert_eq!(requests, expected, "{pages} pages");
            for page in 0..pages {
                let (p0, i0) = tree.pde0_of(base + page * PAGE_4K).unwrap();
                let sp = tree.find_child(p0, i0).unwrap();
                assert_eq!(
                    tree.read64(sp, (page % 512) as u32 * 8).unwrap(),
                    expected_sysmem_pte(page_dma(page), false),
                    "page {page} of {pages}"
                );
            }
            // SAFETY: Test-only simulated RM API lock for tearing down `fake_vid_mem` tables.
            unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        }
    }

    #[test]
    fn small_chunk_empty_is_o1_zero_bar1_reads_and_fail_closed_across_map_unmap_remap() {
        const GPU: u32 = 23;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let base = 0x2_0000_0000u64;
        let mut dma_buf = [0u64; 512];

        // 1. Map 16 non-contiguous 4 KiB pages into chunk 0 -> attaches VIDMEM small_pt.
        locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0x5_0000_0000u64 + ((i as u64) * 2) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        let (p0, i0) = tree.pde0_of(base).unwrap();
        let sp = tree.find_child(p0, i0).unwrap();
        assert!(tree.pages.as_slice()[sp].vid());
        assert!(!tree.pages.as_slice()[sp].small_nonzero.is_null());

        // 2. O(1) occupancy check: chunk 0 is non-empty, chunk 1 is empty, with ZERO BAR1 reads.
        fake_vid_mem::with(|f| f.reads = 0);
        locked(|| {
            assert!(!tree.small_chunk_empty(sp, 0));
            assert!(tree.small_chunk_empty(sp, 16));
        });
        fake_vid_mem::with(|f| assert_eq!(f.reads, 0));

        // 3. Partial unmap of 15/16 pages keeps chunk 0 non-empty; unmapping page 15 empties it.
        locked(|| {
            assert!(tree.unmap_range(base, 15 * PAGE_4K));
            assert!(!tree.small_chunk_empty(sp, 0));
            assert!(tree.unmap_page_4k(base + 15 * PAGE_4K));
            assert!(tree.small_chunk_empty(sp, 0));
        });
        fake_vid_mem::with(|f| assert_eq!(f.reads, 0));

        // 4. Remapping chunk 0 with a 64 KiB-contiguous run promotes into big_pt[0] with 0 BAR1 reads
        //    in small_chunk_empty (only PDE0 low check reads once on alloc_big_child_with_pte).
        let phys_64k = 0x6_0000_0000u64;
        locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_64k + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        let bp = tree.find_big_child(p0, i0).unwrap();
        assert_eq!(
            tree.read64(bp, 0).unwrap(),
            expected_sysmem_pte(phys_64k, false)
        );
        // Only alloc_big_child_with_pte's PDE0 low check + the assert read above (0 from small_chunk_empty).
        fake_vid_mem::with(|f| assert!(f.reads <= 3, "unexpected BAR1 reads: {}", f.reads));

        // 5. Fail-closed invariants on write failure:
        //    (a) Failed clear on a populated chunk NEVER marks it empty.
        //    (b) Failed non-zero batch/scalar write on an empty chunk conservatively marks it non-empty.
        //    (c) Stale allocator generation makes small_chunk_empty return false with 0 BAR1 reads.
        locked(|| {
            assert!(tree.write64(sp, 16 * 8, expected_sysmem_pte(0x7_0000_0000, false)));
            assert!(!tree.small_chunk_empty(sp, 16));
            assert!(tree.small_chunk_empty(sp, 32));
            assert!(tree.small_chunk_empty(sp, 48));
        });
        fake_vid_mem::with(|f| {
            f.fail_writes = true;
            f.reads = 0;
        });
        locked(|| {
            assert!(!tree.zero64_batch(sp, 16 * 8, 16));
            assert!(!tree.write64(sp, 16 * 8, 0));
            assert!(!tree.small_chunk_empty(sp, 16));
            assert!(!tree.write64_batch(sp, 32 * 8, &[0, 0x1234_5001]));
            assert!(!tree.small_chunk_empty(sp, 32));
            assert!(!tree.write64(sp, 48 * 8, 0x1234_5001));
            assert!(!tree.small_chunk_empty(sp, 48));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.reads, 0);
            f.fail_writes = false;
            f.generation = 2;
        });
        locked(|| {
            assert!(!tree.small_chunk_empty(sp, 64));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.reads, 0);
            f.generation = 1;
        });

        // 6. OOM fallback: clearing `small_nonzero` to null falls back to exact 16-entry `read64` scan.
        let bitmap = tree.pages.as_mut_slice()[sp].small_nonzero;
        tree.pages.as_mut_slice()[sp].small_nonzero = ptr::null_mut();
        free_children(bitmap.cast());
        fake_vid_mem::with(|f| f.reads = 0);
        locked(|| {
            assert!(tree.small_chunk_empty(sp, 64));
        });
        fake_vid_mem::with(|f| assert_eq!(f.reads, 16));
        locked(|| {
            assert!(!tree.small_chunk_empty(sp, 16));
        });
        fake_vid_mem::with(|f| f.fail_reads = true);
        locked(|| {
            assert!(!tree.small_chunk_empty(sp, 64));
        });
        fake_vid_mem::with(|f| f.fail_reads = false);

        locked(|| tree.destroy(&mut pools));
    }

    #[test]
    fn map_external_sysmem_batches_64k_big_ptes_and_64k_unmap_on_vidmem() {
        const GPU: u32 = 24;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let base = 0x2_0000_0000u64;
        let mut dma_buf = [0u64; 512];

        // 1. 2 MiB window of 32 discontiguous 64 KiB chunks: chunk 0 allocates big_pt bottom-up,
        //    chunks 1..31 coalesce into ONE write64_batch!
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let chunk = (i / 16) as u64;
                        let sub = (i % 16) as u64;
                        *slot = 0x4_0000_0000u64 + (chunk * 2) * PAGE_64K + sub * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        let (p0, i0) = tree.pde0_of(base).unwrap();
        let bp = tree.find_big_child(p0, i0).unwrap();
        assert!(tree.find_child(p0, i0).is_none());
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_writes, 1, "chunks 1..31 should coalesce into 1 batch write");
            // 3 dir links + alloc_big_child_with_pte (1 big PTE + 1 PDE0.low) = 5 scalar writes, not 36.
            assert_eq!(f.scalar_writes, 5);
        });
        for chunk in 0..32u64 {
            let phys = 0x4_0000_0000u64 + (chunk * 2) * PAGE_64K;
            assert_eq!(
                tree.read64(bp, (chunk as u32) * 8).unwrap(),
                expected_sysmem_pte(phys, false)
            );
        }

        // 2. Unmapping 16 contiguous 64 KiB chunks issues ONE zero64_batch and 0 scalar writes.
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            assert!(tree.unmap_range(base + PAGE_64K, 16 * PAGE_64K));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_zeros, 1);
        });
        assert_ne!(tree.read64(bp, 0).unwrap(), 0);
        for chunk in 1..17u32 {
            assert_eq!(tree.read64(bp, chunk * 8).unwrap(), 0);
        }
        assert_ne!(tree.read64(bp, 17 * 8).unwrap(), 0);

        // 3. Attach small_pt beside big_pt and remap a mixed window:
        //    chunks 1..4 = 64 KiB (1 big batch), chunk 4 = 4 KiB (1 small batch), chunks 5..9 = 64 KiB (1 big batch),
        //    asserting 0 scalar PTE writes and 0 BAR1 reads during small_chunk_empty!
        let sp = locked(|| tree.attach_small_table(p0, i0).unwrap());
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.reads = 0;
        });
        locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base + PAGE_64K,
                8 * PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let rel_chunk = (i / 16) as u64;
                        let sub = (i % 16) as u64;
                        if rel_chunk == 3 {
                            // Non-contiguous 4 KiB pages for absolute chunk 4.
                            *slot = 0x8_0000_0000u64 + (sub * 2) * PAGE_4K;
                        } else {
                            *slot = 0x7_0000_0000u64
                                + (rel_chunk * 2) * PAGE_64K
                                + sub * PAGE_4K;
                        }
                    }
                    0
                },
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            // 2 big batches (chunks 1..4, 5..9) + 1 small batch (chunk 4) = 3 total batch writes.
            assert_eq!(f.batch_writes, 3);
            // Only 1 read for big_pt[4] check on the 4 KiB fallback chunk; 0 reads from small_chunk_empty.
            assert_eq!(f.reads, 1);
        });
        for rel in [0u64, 1, 2, 4, 5, 6, 7] {
            let abs = (rel + 1) as u32;
            let phys = 0x7_0000_0000u64 + (rel * 2) * PAGE_64K;
            assert_eq!(
                tree.read64(bp, abs * 8).unwrap(),
                expected_sysmem_pte(phys, false)
            );
        }
        assert_eq!(tree.read64(bp, 4 * 8).unwrap(), 0);
        assert!(!tree.small_chunk_empty(sp, 4 * 16));
        for sub in 0..16u64 {
            assert_eq!(
                tree.read64(sp, ((4 * 16 + sub) as u32) * 8).unwrap(),
                expected_sysmem_pte(0x8_0000_0000u64 + (sub * 2) * PAGE_4K, false)
            );
        }

        // 4. split_64k_if_valid batches all 16 4 KiB PTE writes into 1 write64_batch (only 2
        //    scalar writes on big_pt: unmapped_pte_64k + 0), and keeps small_nonzero accurate.
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        let split_va = base + 17 * PAGE_64K + 3 * PAGE_4K;
        assert!(locked(|| tree.split_64k_if_valid(p0, i0, split_va, sp, true, SplitTlb::Locked)));
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_writes, 1, "split_64k_if_valid Phase 2 must batch 16 PTEs into 1 write");
            assert_eq!(f.scalar_writes, 2, "only big_pt unmapped_pte_64k + 0 scalar writes");
            assert_eq!(f.batch_zeros, 0);
        });
        assert_eq!(tree.read64(bp, 17 * 8).unwrap(), 0);
        assert!(!locked(|| tree.small_chunk_empty(sp, 17 * 16)));
        let chunk17_phys = 0x4_0000_0000u64 + (17 * 2) * PAGE_64K;
        for sub in 0..16u64 {
            let want = if sub == 3 {
                0
            } else {
                expected_sysmem_pte(chunk17_phys + sub * PAGE_4K, false)
            };
            assert_eq!(tree.read64(sp, ((17 * 16 + sub) as u32) * 8).unwrap(), want);
        }

        locked(|| tree.destroy(&mut pools));
    }

    #[test]
    fn channel_resource_global_ctx_and_semaphore_pool_batch_vidmem_ptes() {
        const GPU: u32 = 25;
        const TOKEN: u64 = 0x2501;
        const OWNER: usize = 0x2501;
        let _tlb = TlbInvalidateGuard::completes();
        let _page_trees = PageTreesTestGuard::lock();
        let _vid = fake_vid_mem::install(GPU, 1, 32);

        let mut tree = tree_with_root(GPU);
        tree.token = TOKEN;
        tree.owner = OWNER;
        _page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();

        // 1. map_channel_resource (16 pages) -> 1 PTE batch + 1 PDE0 batch; unmap -> 1 batch zero.
        let chan_va = 0x3_0000_0000u64;
        let chan_desc = 0x9000_0000u64;
        let res = ChannelResource {
            id: 1,
            descriptor: chan_desc,
            size: 16 * PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &res, chan_va)),
            Ok(status::OK)
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_writes, 2, "1 PTE batch (16) + 1 PDE0 batch (2)");
            assert_eq!(f.scalar_writes, 3, "only 3 upper directory links");
        });
        {
            let t = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = t.pde0_of(chan_va).unwrap();
            let sp = t.find_child(p0, i0).unwrap();
            for i in 0..16u64 {
                assert_eq!(
                    t.read64(sp, (i as u32) * 8).unwrap(),
                    mmu_v2::channel_resource_pte(res.id, chan_desc + i * PAGE_4K, true)
                );
            }
        }
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        assert_eq!(
            locked(|| backend.unmap_channel_resource(TOKEN, chan_va, res.size)),
            Ok(())
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_zeros, 1);
        });

        // 2. map_global_ctx_buffers (3 buffers of 8, 16, 4 pages) batches each buffer in 1 write64_batch.
        let globals = [
            (chan_va + 64 * PAGE_4K, 0x1_1000_0000u64, 8 * PAGE_4K),
            (chan_va + 96 * PAGE_4K, 0x1_2000_0000u64, 16 * PAGE_4K),
            (chan_va + 128 * PAGE_4K, 0x1_3000_0000u64, 4 * PAGE_4K),
        ];
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
        });
        {
            let t = find_tree_mut(TOKEN).unwrap();
            assert!(locked(|| map_global_ctx_buffers(t, &globals)));
            let (p0, i0) = t.pde0_of(chan_va).unwrap();
            let sp = t.find_child(p0, i0).unwrap();
            for &(gva, gphys, gsize) in &globals {
                let start_ip = ((gva - chan_va) / PAGE_4K) as u32;
                for i in 0..(gsize / PAGE_4K) {
                    assert_eq!(
                        t.read64(sp, (start_ip + i as u32) * 8).unwrap(),
                        mmu_v2::make_pte_4k_kind(
                            gphys + i * PAGE_4K,
                            true,
                            Protection::ReadWriteAtomic,
                            true,
                            mmu_v2::PTE_KIND_PITCH,
                        )
                    );
                }
            }
        }
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_writes, 3);
        });

        // 3. semaphore_pool_map_user (32 pages) -> 1 write64_batch; unmap -> 1 zero64_batch.
        let sem_va = chan_va + 256 * PAGE_4K;
        let sem_len = 32 * PAGE_4K;
        struct SemCleanup {
            prev_owner: usize,
            sem_va: u64,
        }
        impl Drop for SemCleanup {
            fn drop(&mut self) {
                // SAFETY: Test holds `PageTreesTestGuard` and exclusively owns `SEM_POOLS`,
                // `PAGE_TREES`, `CURRENT_UVM_FILE`, and `fake_vid_mem` for `GPU`.
                unsafe {
                    with_rmapi_lock(|| {
                        let table = &mut *ptr::addr_of_mut!(SEM_POOLS);
                        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                        if let Some(pool_idx) = table.find_pool(OWNER, self.sem_va) {
                            let _ = table.release_pool(pool_idx, trees.as_mut_slice(), |_, _| Ok(()));
                        }
                        for t in trees.iter_mut() {
                            t.destroy(table);
                        }
                        trees.clear_and_free();
                    });
                    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = self.prev_owner;
                }
            }
        }
        // SAFETY: Test holds `PageTreesTestGuard` and restores `CURRENT_UVM_FILE` via `SemCleanup`.
        let prev_owner = unsafe { ptr::replace(ptr::addr_of_mut!(CURRENT_UVM_FILE), OWNER) };
        let _cleanup = SemCleanup { prev_owner, sem_va };

        // SAFETY: Test holds `PageTreesTestGuard` and exclusively accesses `SEM_POOLS`.
        let pool_idx = unsafe {
            let table = &mut *ptr::addr_of_mut!(SEM_POOLS);
            assert_eq!(table.alloc(OWNER, sem_va, sem_len), status::OK);
            table.find_pool(OWNER, sem_va).unwrap()
        };
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `pool_idx` in `SEM_POOLS`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let mapping_slot = t.semaphore_pool_slot(pool_idx).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.map_semaphore_pool(
                    mapping_slot,
                    pool_idx,
                    pool,
                    sem_va,
                    Protection::ReadWriteAtomic,
                    false,
                    |_gpu, cpu| cpu as u64,
                )
            }),
            status::OK
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_writes, 1, "32 semaphore pool PTEs must batch into 1 write");
        });
        {
            // SAFETY: Test holds `PageTreesTestGuard` and owns the semaphore pool created above.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let pool = &table.pools.as_slice()[pool_idx];
            let t = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = t.pde0_of(sem_va).unwrap();
            let sp = t.find_child(p0, i0).unwrap();
            let tpl = t.sysmem_pte_template(
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            for (i, &cpu) in pool.pages.iter().enumerate() {
                let dma = cpu as u64;
                assert_eq!(
                    t.read64(sp, ((256 + i) as u32) * 8).unwrap(),
                    mmu_v2::sysmem_pte_from_template(tpl, dma, false)
                );
            }
        }
        assert_eq!(
            locked(|| backend.semaphore_pool_unmap_user(sem_va, TOKEN)),
            Ok(())
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_zeros, 1, "32 semaphore pool unmaps must batch into 1 zero");
        });

        // 4. Remapping the 32-page semaphore pool over 2 valid 64 KiB PTEs splits both chunks
        //    and batches the 32 replacement 4 KiB PTEs into 1 write64_batch.
        let mut dma_buf = [0u64; 512];
        locked(|| {
            let t = find_tree_mut(TOKEN).unwrap();
            map_external_sysmem_runs_into(
                t,
                &mut dma_buf,
                sem_va,
                sem_len,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0x9_0000_0000u64 + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
        });
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `pool_idx` in `SEM_POOLS`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let mapping_slot = t.semaphore_pool_slot(pool_idx).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.map_semaphore_pool(
                    mapping_slot,
                    pool_idx,
                    pool,
                    sem_va,
                    Protection::ReadWriteAtomic,
                    false,
                    |_gpu, cpu| cpu as u64,
                )
            }),
            status::OK
        );
        fake_vid_mem::with(|f| {
            // 2 split_64k_if_valid batches (16 each) + 1 semaphore batch (32) = 3 batch writes.
            assert_eq!(f.batch_writes, 3);
            // 2 big_pt chunks * (unmapped_pte_64k + 0) = 4 scalar writes.
            assert_eq!(f.scalar_writes, 4);
        });
        {
            let t = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = t.pde0_of(sem_va).unwrap();
            let bp = t.find_big_child(p0, i0).unwrap();
            assert_eq!(t.read64(bp, 16 * 8).unwrap(), 0);
            assert_eq!(t.read64(bp, 17 * 8).unwrap(), 0);
        }
    }

    #[test]
    fn batch_slow_path_remainder_failure_reports_committed_first_pte_and_teardown_stays_fail_closed()
    {
        const GPU: u32 = 3;
        const OWNER: usize = 0x5152;
        const TOKEN: u64 = 0x5152_0000_0001;
        let _tlb = TlbInvalidateGuard::completes();
        let _guard = PageTreesTestGuard::lock();
        let _vid = fake_vid_mem::install(GPU, 1, 96);

        let mut tree = tree_with_root(GPU);
        tree.owner = OWNER;
        tree.token = TOKEN;

        // 1. Slow-path remainder failure: a 2 MiB PTE sends `ptes[0]` through `pde0_split::write_4k`, then the
        //    3-entry batch of `ptes[1..]` fails with `landed` entries stored. `Err(mapped)` covers `ptes[0]` and
        //    those, and the rollback leaves the split's PTEs of the other pages alone.
        let new_pte = |i: u64| {
            mmu_v2::make_pte_4k_kind(
                0x3_0000_0000 + i * PAGE_4K,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
        };
        let old_2m = pte_2m(0x2_0000_0000);
        let slow_va = 0x40_0000u64; // 4 MiB aligned (own 2 MiB window)
        for (va, landed) in [(0x100_0000u64, 2usize), (slow_va, 0)] {
            assert_eq!(locked(|| tree.write_pte_2m(va, old_2m)), HugeMapResult::Mapped);
            fail_batch_after(3, landed);
            assert_eq!(
                locked(|| tree.map_4k_pages_batched(va, 4, new_pte)),
                Err(1 + landed as u64)
            );
            let (p0, i0) = tree.pde0_of(va).unwrap();
            let table = tree.find_child(p0, i0).unwrap();
            assert_eq!(table_word(&tree, table, 0), new_pte(0), "ptes[0] landed before the batch failed");
            assert!(locked(|| tree.unmap_range(va, (1 + landed as u64) * PAGE_4K)));
            for page in 0..512u16 {
                let want = if usize::from(page) <= landed {
                    0
                } else {
                    mmu_v2::split_2m_pte(old_2m, usize::from(page))
                };
                assert_eq!(table_word(&tree, table, page), want, "page {page}, {landed} landed");
            }
        }

        // 1b. A 4-entry VRAM batch refused on an existing table: `map_vram_4k_run` returns the entries that landed as
        //     an error, never as a written count, and the whole batch when the table cannot be read back.
        for (landed, unreadable, rollback) in [(0, false, 0), (3, false, 3), (0, true, 4)] {
            fail_batch_after(4, landed);
            fake_vid_mem::with(|f| f.fail_reads = unreadable);
            assert_eq!(
                locked(|| map_vram_4k_run(
                    &mut tree,
                    slow_va,
                    0x5_0000_0000,
                    4,
                    false,
                    0,
                    Protection::ReadWriteAtomic,
                    true,
                    mmu_v2::PTE_KIND_PITCH,
                )),
                Err(rollback)
            );
        }
        fake_vid_mem::with(|f| {
            f.fail_batch_write_len = None;
            f.fail_reads = false;
        });

        // 2. Best-effort teardown & unresolved-clear handling across 2 separate 2 MiB windows:
        //    register `tree` in `PAGE_TREES` and map a 2-window semaphore pool (`sem_va` straddles
        //    a 2 MiB boundary so unmapping executes 2 `zero64_batch` calls). Fail the first
        //    `zero64_batch`: window 1 must STILL be cleared, `unmap_semaphore_pool` must return
        //    `Err(NO_MEMORY)` leaving `ptes_cleared == false` and `tree_refs == 1`, and a retry
        //    after clearing the fault must clear window 0 and release `tree_refs` to 0.
        let sem_va = 0x80_0000u64 - 2 * PAGE_4K; // 2 pages in window A + 2 pages in window B
        let sem_len = 4 * PAGE_4K;
        let chan_va = 0xc0_0000u64 - 2 * PAGE_4K; // 2 pages in window C + 2 pages in window D
        let chan_len = 4 * PAGE_4K;

        // SAFETY: Test holds `PageTreesTestGuard` and exclusively owns `PAGE_TREES`/`SEM_POOLS`.
        unsafe {
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            trees.clear_and_free();
            assert!(trees.push(tree).is_some());
        }
        struct Cleanup {
            sem_va: u64,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `PAGE_TREES`/`SEM_POOLS`.
                unsafe {
                    with_rmapi_lock(|| {
                        let table = &mut *ptr::addr_of_mut!(SEM_POOLS);
                        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                        if let Some(idx) = table.find_pool(OWNER, self.sem_va) {
                            let _ = table.release_pool(idx, trees.as_mut_slice(), |_, _| Ok(()));
                        }
                        for t in trees.iter_mut() {
                            t.destroy(table);
                        }
                        trees.clear_and_free();
                    });
                }
            }
        }
        let _cleanup = Cleanup { sem_va };

        // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`.
        let pool_idx = unsafe {
            let table = &mut *ptr::addr_of_mut!(SEM_POOLS);
            assert_eq!(table.alloc(OWNER, sem_va, sem_len), status::OK);
            table.find_pool(OWNER, sem_va).unwrap()
        };
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let slot = t.semaphore_pool_slot(pool_idx).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.map_semaphore_pool(
                    slot,
                    pool_idx,
                    pool,
                    sem_va,
                    Protection::ReadWriteAtomic,
                    false,
                    |_gpu, cpu| cpu as u64,
                )
            }),
            status::OK
        );

        // Inject failure on the 1st `zero64_batch` (window A); window B (2nd call) succeeds.
        fake_vid_mem::with(|f| {
            f.batch_zeros = 0;
            f.fail_nth_batch_zero = Some(0);
        });
        let unmap_res = locked(|| {
            // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
            let t = find_tree_mut(TOKEN).unwrap();
            let pool = &mut table.pools.as_mut_slice()[pool_idx];
            t.unmap_semaphore_pool(pool_idx, pool, |_, _| Ok(()))
        });
        assert_eq!(
            unmap_res,
            Err(status::NO_MEMORY),
            "partial PTE clear failure must not mark semaphore pool teardown complete"
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_zeros, 2, "best-effort teardown must still attempt window B");
            f.fail_nth_batch_zero = None;
        });
        {
            // SAFETY: Test holds `PageTreesTestGuard` and reads `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let pool = &table.pools.as_slice()[pool_idx];
            let t = find_tree_mut(TOKEN).unwrap();
            assert_eq!(pool.tree_refs, 1, "pool tree_refs must remain held on clear failure");
            let slot = t.semaphore_mapping_index(pool_idx).unwrap();
            assert!(
                !t.semaphore_pools.as_slice()[slot].unwrap().ptes_cleared,
                "ptes_cleared must stay false so retry clears window A"
            );
            // Window A still has PTEs, while Window B was already cleared best-effort.
            let (p0_a, i0_a) = t.pde0_of(sem_va).unwrap();
            let sp_a = t.find_child(p0_a, i0_a).unwrap();
            assert_ne!(t.read64(sp_a, 510 * 8).unwrap(), 0);
            let (p0_b, i0_b) = t.pde0_of(sem_va + 2 * PAGE_4K).unwrap();
            let sp_b = t.find_child(p0_b, i0_b).unwrap();
            assert_eq!(t.read64(sp_b, 0).unwrap(), 0);
            assert_eq!(t.read64(sp_b, 8).unwrap(), 0);
        }
        // Retry now succeeds, clears window A, and drops `pool.tree_refs` to 0.
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.unmap_semaphore_pool(pool_idx, pool, |_, _| Ok(()))
            }),
            Ok(())
        );
        {
            // SAFETY: Test holds `PageTreesTestGuard` and reads `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let t = find_tree_mut(TOKEN).unwrap();
            assert_eq!(table.pools.as_slice()[pool_idx].tree_refs, 0);
            let (p0_a, i0_a) = t.pde0_of(sem_va).unwrap();
            let sp_a = t.find_child(p0_a, i0_a).unwrap();
            assert_eq!(t.read64(sp_a, 510 * 8).unwrap(), 0);
            assert_eq!(t.read64(sp_a, 511 * 8).unwrap(), 0);
        }

        // 2b. Remapping a semaphore pool whose prior `unmap_semaphore_pool` cleared PTEs
        //     but failed TLB invalidation (`ptes_cleared == true`) must reset `ptes_cleared`
        //     to `false` without double-counting `tree_refs`, so a later unmap clears the
        //     newly installed PTEs before freeing backing pages.
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let slot = t.semaphore_pool_slot(pool_idx).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.map_semaphore_pool(
                    slot,
                    pool_idx,
                    pool,
                    sem_va,
                    Protection::ReadWriteAtomic,
                    false,
                    |_gpu, cpu| cpu as u64,
                )
            }),
            status::OK
        );
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.unmap_semaphore_pool(pool_idx, pool, |_, _| {
                    Err(nv_rs_core::rmapi::status::TIMEOUT)
                })
            }),
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        );
        {
            // SAFETY: Test holds `PageTreesTestGuard` and reads `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let t = find_tree_mut(TOKEN).unwrap();
            assert_eq!(table.pools.as_slice()[pool_idx].tree_refs, 1);
            let slot = t.semaphore_mapping_index(pool_idx).unwrap();
            assert!(
                t.semaphore_pools.as_slice()[slot].unwrap().ptes_cleared,
                "failed invalidation after clear must record ptes_cleared = true"
            );
        }
        // Remap installs fresh PTEs onto the existing slot and must clear `ptes_cleared`.
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let slot = t.semaphore_pool_slot(pool_idx).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.map_semaphore_pool(
                    slot,
                    pool_idx,
                    pool,
                    sem_va,
                    Protection::ReadWriteAtomic,
                    false,
                    |_gpu, cpu| cpu as u64,
                )
            }),
            status::OK
        );
        {
            // SAFETY: Test holds `PageTreesTestGuard` and reads `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let t = find_tree_mut(TOKEN).unwrap();
            assert_eq!(
                table.pools.as_slice()[pool_idx].tree_refs,
                1,
                "remapping existing slot must not double-count tree_refs"
            );
            let slot = t.semaphore_mapping_index(pool_idx).unwrap();
            assert!(
                !t.semaphore_pools.as_slice()[slot].unwrap().ptes_cleared,
                "remapping must reset ptes_cleared so later release clears the new PTEs"
            );
            let (p0_a, i0_a) = t.pde0_of(sem_va).unwrap();
            let sp_a = t.find_child(p0_a, i0_a).unwrap();
            assert_ne!(t.read64(sp_a, 510 * 8).unwrap(), 0);
        }
        assert_eq!(
            locked(|| {
                // SAFETY: Test holds `PageTreesTestGuard` and owns `SEM_POOLS`/`PAGE_TREES`.
                let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
                let t = find_tree_mut(TOKEN).unwrap();
                let pool = &mut table.pools.as_mut_slice()[pool_idx];
                t.unmap_semaphore_pool(pool_idx, pool, |_, _| Ok(()))
            }),
            Ok(())
        );
        {
            // SAFETY: Test holds `PageTreesTestGuard` and reads `SEM_POOLS`/`PAGE_TREES`.
            let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
            let t = find_tree_mut(TOKEN).unwrap();
            assert_eq!(table.pools.as_slice()[pool_idx].tree_refs, 0);
            let (p0_a, i0_a) = t.pde0_of(sem_va).unwrap();
            let sp_a = t.find_child(p0_a, i0_a).unwrap();
            assert_eq!(t.read64(sp_a, 510 * 8).unwrap(), 0);
            assert_eq!(t.read64(sp_a, 511 * 8).unwrap(), 0);
            let (p0_b, i0_b) = t.pde0_of(sem_va + 2 * PAGE_4K).unwrap();
            let sp_b = t.find_child(p0_b, i0_b).unwrap();
            assert_eq!(t.read64(sp_b, 0).unwrap(), 0);
            assert_eq!(t.read64(sp_b, 8).unwrap(), 0);
        }

        // 3. Channel-resource teardown across 2 windows with a fault on window C:
        //    window D is still cleared best-effort AND the tree latches `clear_refused`
        //    (quarantined) so unresolved clears are never mistaken for clean teardown.
        let mut backend = KernelUvmBackend::default();
        let chan_res = ChannelResource {
            id: 2,
            descriptor: 0x4_0000_0000,
            size: chan_len,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &chan_res, chan_va)),
            Ok(status::OK)
        );
        fake_vid_mem::with(|f| {
            f.batch_zeros = 0;
            f.fail_nth_batch_zero = Some(0);
        });
        assert_eq!(
            locked(|| backend.unmap_channel_resource(TOKEN, chan_va, chan_len)),
            Ok(())
        );
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_zeros, 2, "channel teardown must still attempt window D");
            f.fail_nth_batch_zero = None;
        });
        {
            let t = find_tree_mut(TOKEN).unwrap();
            assert!(
                t.clear_refused && t.is_quarantined(),
                "unresolved channel-resource clear must latch clear_refused quarantine"
            );
            let (p0_d, i0_d) = t.pde0_of(chan_va + 2 * PAGE_4K).unwrap();
            let sp_d = t.find_child(p0_d, i0_d).unwrap();
            assert_eq!(t.read64(sp_d, 0).unwrap(), 0);
            assert_eq!(t.read64(sp_d, 8).unwrap(), 0);
            // A subsequent successful TLB flush or split invalidate alone MUST NOT lift the
            // quarantine while unresolved channel-resource PTEs remain.
            assert_eq!(locked(|| t.flush_tlb_checked()), Ok(()));
            assert!(locked(|| t.invalidate_for_split()));
            assert!(
                t.clear_refused && t.is_quarantined(),
                "TLB flush/split invalidate must not clear clear_refused"
            );
            assert_eq!(
                locked(|| t.ensure_ready()),
                Err(status::INVALID_STATE),
                "ensure_ready must keep rejecting new work until teardown/replacement"
            );
        }
    }

    #[test]
    fn split_64k_failed_restore_is_retried_before_clearing_quarantine() {
        let _vid = fake_vid_mem::install(1, 1, 128);
        let _tlb = TlbInvalidateGuard::completes();
        let _g = PageTreesTestGuard::lock();
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.token = 0xfeed_2172;
        tree.gpu_id = 1;
        tree.active = true;
        let va = 0x0000_0001_0000_0000u64;
        let base_dma = 0x0000_0005_0000_0000u64;
        let mut dma_buf = [0u64; 512];
        // SAFETY: `PageTreesTestGuard` serializes access to `RMAPI_LOCK_HELD` and fake vidmem.
        unsafe {
            with_rmapi_lock(|| {
                assert_eq!(tree.alloc_page(0), Some(0));
                map_external_sysmem_runs_into(
                    &mut tree,
                    &mut dma_buf,
                    va,
                    64 * 1024,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_off, dst| {
                        for (i, slot) in dst.iter_mut().enumerate() {
                            *slot = base_dma + (i as u64) * PAGE_4K;
                        }
                        0
                    },
                )
                .unwrap();
                let (p0, i0) = tree.pde0_of(va).unwrap();
                let big_pt = tree.find_big_child(p0, i0).unwrap();
                let orig_pte = tree.read64(big_pt, 0).unwrap();
                assert_ne!(orig_pte & mmu_v2::PTE_VALID_TRUE, 0);
                let small_pt = tree.attach_small_table(p0, i0).unwrap();

                // Fail scalar writes starting at index 1: Phase 1 `write64(big_pt, unmapped)`
                // (idx 0) succeeds, Phase 2 `write64_batch(small_pt)` succeeds, Phase 2
                // `write64(big_pt, 0)` (idx 1) fails, rollback `zero64_batch(small_pt)` succeeds,
                // and rollback restore `write64(big_pt, orig_pte)` (idx 2) ALSO fails — leaving
                // `big_pt[0]` unmapped.
                fake_vid_mem::with(|f| {
                    f.scalar_writes = 0;
                    f.fail_scalar_write_from = Some(1);
                });
                assert!(!tree.split_64k_if_valid(p0, i0, va, small_pt, false, SplitTlb::Locked));
                assert_eq!(
                    tree.read64(big_pt, 0).unwrap(),
                    mmu_v2::unmapped_pte_64k(tree.v3),
                    "failed rollback restore leaves big_pt in unmapped encoding"
                );
                assert!(tree.pending_big_restore.is_some());
                assert!(tree.tlb_rollback_pending);
                assert!(tree.is_quarantined());

                // An unrelated successful TLB flush/split-invalidate clears `tlb_rollback_pending`
                // but MUST NOT clear `pending_big_restore` or lift quarantine.
                assert_eq!(tree.flush_tlb_checked(), Ok(()));
                assert!(tree.invalidate_for_split());
                assert!(!tree.tlb_rollback_pending);
                assert!(tree.pending_big_restore.is_some());
                assert!(tree.is_quarantined());

                // Direct 4 KiB batch writes must refuse while the big-PTE restore is unresolved.
                let tpl = tree.sysmem_pte_template(
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                );
                let new_4k = mmu_v2::sysmem_pte_from_template(tpl, base_dma + PAGE_4K, tree.v3);
                assert_eq!(
                    tree.write_pte_4k_batch_converted(va, &[new_4k]),
                    Err(0),
                    "must not write 4 KiB PTEs while big_pt still holds unmapped_pte_64k"
                );

                // While BAR1 writes are still failing, `ensure_ready` and `ensure_tlb_clean` fail
                // and retain `pending_big_restore`.
                assert_eq!(tree.ensure_tlb_clean(), Err(status::NO_MEMORY));
                assert_eq!(tree.ensure_ready(), Err(status::NO_MEMORY));
                assert!(tree.pending_big_restore.is_some());
                assert_eq!(
                    tree.read64(big_pt, 0).unwrap(),
                    mmu_v2::unmapped_pte_64k(tree.v3)
                );

                // Once BAR1 writes recover, `ensure_ready` restores `big_pt[0]` and MUST still
                // require a post-restore checked TLB flush before clearing quarantine.
                fake_vid_mem::with(|f| f.fail_scalar_write_from = None);
                {
                    let _tlb_fail = TlbInvalidateGuard::fails();
                    assert_eq!(tree.ensure_ready(), Err(nv_rs_core::rmapi::status::TIMEOUT));
                    assert!(tree.pending_big_restore.is_none());
                    assert_eq!(tree.read64(big_pt, 0).unwrap(), orig_pte);
                    assert!(tree.tlb_rollback_pending && tree.is_quarantined());
                }

                // Now the checked TLB flush completes, lifting quarantine with `big_pt[0]` intact,
                // and a subsequent 4 KiB write splits cleanly.
                assert_eq!(tree.ensure_ready(), Ok(()));
                assert!(!tree.is_quarantined());
                assert_eq!(tree.read64(big_pt, 0).unwrap(), orig_pte);
                assert_eq!(tree.write_pte_4k_batch_converted(va, &[new_4k]), Ok(()));
                assert_eq!(tree.read64(big_pt, 0).unwrap(), 0);
                assert_eq!(tree.read64(small_pt, 0).unwrap(), new_4k);

                // Best-effort unmap covering a pending 64 KiB restore must NOT allow a later
                // `ensure_tlb_clean()` / `ensure_ready()` to reinstate the unmapped 64 KiB PTE
                // (neither when `zero64_batch` succeeds nor when it fails during teardown).
                let va2 = va + PAGE_64K;
                map_external_sysmem_runs_into(
                    &mut tree,
                    &mut dma_buf,
                    va2,
                    3 * PAGE_64K,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_off, dst| {
                        for (i, slot) in dst.iter_mut().enumerate() {
                            *slot = base_dma + PAGE_64K + (i as u64) * PAGE_4K;
                        }
                        0
                    },
                )
                .unwrap();
                let orig_pte2 = tree.read64(big_pt, 8).unwrap();
                let orig_pte3 = tree.read64(big_pt, 16).unwrap();
                assert_ne!(orig_pte2 & mmu_v2::PTE_VALID_TRUE, 0);
                assert_ne!(orig_pte3 & mmu_v2::PTE_VALID_TRUE, 0);
                // One 4 KiB page in a chunk without a 64 KiB PTE, for (c).
                let va5 = va + 4 * PAGE_64K;
                assert_eq!(tree.write_pte_4k_batch_converted(va5, &[new_4k]), Ok(()));

                // (a) Best-effort unmap clears `va2` via `zero64_batch` while scalar restore fails:
                //     `pending_big_restore` is retired and later `ensure_tlb_clean` keeps `big_pt[1] == 0`.
                fake_vid_mem::with(|f| {
                    f.scalar_writes = 0;
                    f.fail_scalar_write_from = Some(1);
                });
                assert!(!tree.split_64k_if_valid(p0, i0, va2, small_pt, false, SplitTlb::Locked));
                assert!(tree.pending_big_restore.is_some());
                // A disjoint channel range at `va` is cleared: `va2`'s pending restore keeps the tree
                // quarantined, but must not latch the teardown-only `clear_refused`.
                assert_eq!(live_ptes(&tree, va, 16), [true; 16]);
                tree.clear_channel_range(va, PAGE_64K);
                assert_eq!(live_ptes(&tree, va, 16), [false; 16]);
                assert!(tree.pending_big_restore.is_some());
                assert!(tree.is_quarantined());
                assert!(!tree.clear_refused);
                // Best-effort unmap on `va2` zeroes `big_pt[1]` and retires `pending_big_restore`.
                assert!(tree.unmap_range_best_effort(va2, PAGE_64K));
                assert_eq!(tree.read64(big_pt, 8).unwrap(), 0);
                assert!(tree.pending_big_restore.is_none());
                fake_vid_mem::with(|f| f.fail_scalar_write_from = None);
                assert_eq!(tree.ensure_ready(), Ok(()));
                assert_eq!(
                    tree.read64(big_pt, 8).unwrap(),
                    0,
                    "ensure_ready must not reinstate a 64 KiB PTE cleared by best-effort unmap"
                );

                // (b) Best-effort unmap over `va3` where `zero64_batch` ALSO fails on `big_pt`:
                //     `pending_big_restore` rewrites its target to `0` so later recovery clears
                //     `unmapped_pte_64k` to `0` instead of reinstating `orig_pte3`.
                let va3 = va + 2 * PAGE_64K;
                fake_vid_mem::with(|f| {
                    f.scalar_writes = 0;
                    f.fail_scalar_write_from = Some(1);
                });
                assert!(!tree.split_64k_if_valid(p0, i0, va3, small_pt, false, SplitTlb::Locked));
                assert!(tree.pending_big_restore.is_some());
                fake_vid_mem::with(|f| {
                    f.batch_zeros = 0;
                    f.fail_nth_batch_zero = Some(0);
                });
                assert!(!tree.unmap_range_best_effort(va3, PAGE_64K));
                assert!(tree.pending_big_restore.is_some());
                fake_vid_mem::with(|f| {
                    f.fail_scalar_write_from = None;
                    f.fail_nth_batch_zero = None;
                });
                assert_eq!(tree.ensure_tlb_clean(), Ok(()));
                assert_eq!(
                    tree.read64(big_pt, 16).unwrap(),
                    0,
                    "recovery after failed best-effort unmap must write 0, never reinstate orig_pte3"
                );

                // (c) While `va4`'s restore is pending, a channel range of one 4 KiB page in a chunk without a
                //     64 KiB PTE is cleared. One inside `va4` is not, so that failure must latch.
                let va4 = va + 3 * PAGE_64K;
                fake_vid_mem::with(|f| {
                    f.scalar_writes = 0;
                    f.fail_scalar_write_from = Some(1);
                });
                assert!(!tree.split_64k_if_valid(p0, i0, va4, small_pt, false, SplitTlb::Locked));
                assert!(tree.pending_big_restore.is_some());
                assert!(!tree.clear_refused);
                // From here only the table of the pending restore refuses writes.
                let big_table = tree.pages.as_slice()[big_pt].phys;
                fake_vid_mem::with(|f| {
                    f.fail_scalar_write_from = None;
                    f.fail_scalar_write_table = Some(big_table);
                });
                assert_eq!(live_ptes(&tree, va5, 1), [true]);
                tree.clear_channel_range(va5, PAGE_4K);
                assert_eq!(live_ptes(&tree, va5, 1), [false]);
                assert!(!tree.clear_refused);
                assert!(tree.pending_big_restore.is_some());
                tree.clear_channel_range(va4 + PAGE_4K, PAGE_4K);
                assert!(tree.clear_refused);
                assert!(tree.pending_big_restore.is_some());
                fake_vid_mem::with(|f| f.fail_scalar_write_table = None);

                tree.destroy(&mut pools);
            });
        }
        pools.pools.clear_and_free();
    }

    /// Every batch write of `len` entries stores `landed` of them and then fails.
    fn fail_batch_after(len: usize, landed: usize) {
        fake_vid_mem::with(|f| {
            f.fail_batch_write_len = Some(len);
            f.fail_batch_write_prefix = landed;
        });
    }

    /// Maps `pages` pages at `va` to the DMA addresses `dma(0..pages)`: from one single-segment lookup, which passes
    /// only `dma(0)`, or from the batched lookup. The window buffer starts with addresses that belong to no page.
    fn map_sysmem_from(
        tree: &mut SysmemPageTree,
        va: u64,
        pages: u64,
        single_seg: bool,
        dma: impl Fn(u64) -> u64,
    ) -> Result<(), ExternalHostMapFailure> {
        locked(|| {
            map_external_sysmem_runs_with(
                tree,
                &mut [0xdead_0000; 512],
                va,
                pages * PAGE_4K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_, _| if single_seg { Ok(dma(0)) } else { Err(status::NOT_SUPPORTED) },
                |page, out| {
                    assert!(!single_seg, "a single segment needs no batched lookup");
                    for (page, slot) in (page..).zip(out.iter_mut()) {
                        *slot = dma(page);
                    }
                    0
                },
            )
        })
    }

    /// The PTE that maps `va`, a 64 KiB one as its 4 KiB equivalent, or 0.
    fn sysmem_pte_at(tree: &SysmemPageTree, va: u64) -> u64 {
        let Some((p0, i0)) = tree.pde0_of(va) else {
            return 0;
        };
        let page = tree.indices(va).4;
        let big = tree.find_big_child(p0, i0).map_or(0, |big| table_word(tree, big, page / 16));
        if big != 0 {
            return mmu_v2::split_64k_pte(big, usize::from(page % 16), false);
        }
        tree.find_child(p0, i0).map_or(0, |small| table_word(tree, small, page))
    }

    /// Which of the `pages` 4 KiB PTEs from `va` are not zero.
    fn live_ptes(tree: &SysmemPageTree, va: u64, pages: u64) -> std::vec::Vec<bool> {
        (0..pages)
            .map(|page| {
                let va = va + page * PAGE_4K;
                let (p0, i0) = tree.pde0_of(va).unwrap();
                let table = tree.find_child(p0, i0).unwrap();
                table_word(tree, table, tree.indices(va).4) != 0
            })
            .collect()
    }

    #[test]
    fn semaphore_pool_batch_failing_after_a_prefix_keeps_the_pool_until_its_ptes_are_clear() {
        const GPU: u32 = 27;
        const PAGES: u64 = 8;
        const VA: u64 = 0x3_0000_0000;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut tree = tree_with_root(GPU);
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(tree.owner, VA, PAGES * PAGE_4K), status::OK);
        let index = pools.find_pool(tree.owner, VA).unwrap();
        // The small table is there already, so the pool's PTEs go to a table the GPU can walk.
        assert!(locked(|| tree.map_page_4k(VA + PAGE_64K, PAGE_2M, true, Protection::ReadWrite, true)));

        let map = |tree: &mut SysmemPageTree, pools: &mut SemaphorePoolTable| {
            let slot = tree.semaphore_pool_slot(index).unwrap();
            let pool = &mut pools.pools.as_mut_slice()[index];
            let protection = Protection::ReadWriteAtomic;
            locked(|| {
                tree.map_semaphore_pool(slot, index, pool, VA, protection, false, |_, cpu| cpu as u64)
            })
        };
        let mapping = |tree: &SysmemPageTree| {
            let slot = tree.semaphore_mapping_index(index)?;
            tree.semaphore_pools.as_slice()[slot]
        };
        let landed = [true, true, true, false, false, false, false, false];

        // First map: 3 of 8 PTEs land before the batch fails. The tree holds the pool.
        fail_batch_after(PAGES as usize, landed.iter().filter(|&&live| live).count());
        assert_eq!(map(&mut tree, &mut pools), status::NO_MEMORY);
        assert_eq!(live_ptes(&tree, VA, PAGES), landed);
        assert!(mapping(&tree).is_some_and(|mapping| !mapping.ptes_cleared));
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);

        // Freeing the pool fails while those PTEs cannot be cleared, and keeps the pages.
        fake_vid_mem::with(|f| {
            f.batch_zeros = 0;
            f.fail_nth_batch_zero = Some(0);
        });
        let trees = slice::from_mut(&mut tree);
        assert_eq!(
            locked(|| pools.release_pool(index, trees, |_, _| Ok(()))),
            Err(status::NO_MEMORY)
        );
        assert_eq!(pools.pools.as_slice()[index].pages.len() as u64, PAGES);
        assert_eq!(live_ptes(&tree, VA, PAGES), landed);

        // Unmap clears them, but its invalidate fails: the mapping stays, marked cleared.
        let timeout = nv_rs_core::rmapi::status::TIMEOUT;
        let pool = &mut pools.pools.as_mut_slice()[index];
        assert_eq!(
            locked(|| tree.unmap_semaphore_pool(index, pool, |_, _| Err(timeout))),
            Err(timeout)
        );
        assert_eq!(live_ptes(&tree, VA, PAGES), [false; PAGES as usize]);
        assert!(mapping(&tree).is_some_and(|mapping| mapping.ptes_cleared));

        // Remap of that mapping, failing the same way: its new PTEs are not taken for cleared.
        assert_eq!(map(&mut tree, &mut pools), status::NO_MEMORY);
        assert_eq!(live_ptes(&tree, VA, PAGES), landed);
        assert!(mapping(&tree).is_some_and(|mapping| !mapping.ptes_cleared));
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);

        // Freeing the pool now clears the PTEs before the pages go.
        let trees = slice::from_mut(&mut tree);
        assert_eq!(locked(|| pools.release_pool(index, trees, |_, _| Ok(()))), Ok(()));
        assert_eq!(live_ptes(&tree, VA, PAGES), [false; PAGES as usize]);
        assert!(mapping(&tree).is_none());
        assert!(pools.pools.as_slice()[index].pages.is_empty());

        locked(|| tree.destroy(&mut pools));
        pools.pools.clear_and_free();
    }

    /// A refused clear is reported either way; only a best-effort unmap goes on to the next 2 MiB window.
    #[test]
    fn unmap_stops_at_a_refused_clear_unless_it_is_best_effort() {
        const GPU: u32 = 32;
        const VA: u64 = 0x3_0000_0000;
        let _tlb = TlbInvalidateGuard::completes();
        for best_effort in [false, true] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut tree = tree_with_root(GPU);
            for va in [VA, VA + PAGE_2M] {
                assert!(locked(|| tree.map_page_4k(va, PAGE_2M, true, Protection::ReadWrite, true)));
            }
            fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(f.batch_zeros));
            let split = SplitTlb::Locked;
            assert!(!locked(|| tree.unmap_range_with(VA, 2 * PAGE_2M, split, best_effort)));
            assert_eq!(live_ptes(&tree, VA, 1), [true]);
            assert_eq!(live_ptes(&tree, VA + PAGE_2M, 1), [!best_effort]);
            locked(|| tree.destroy(&mut SemaphorePoolTable::new()));
        }
    }

    /// Two failures in one semaphore pool batch: the status and the mapped pages are those of mapping page by page.
    #[test]
    fn semaphore_pool_batch_with_two_failures_reports_the_one_of_the_first_page() {
        const GPU: u32 = 30;
        const PAGES: u64 = 48;
        const VA: u64 = 0x3_0000_0000;
        let timeout = nv_rs_core::rmapi::status::TIMEOUT;
        // Pages 16..32 are under a valid 64 KiB PTE, whose split times out. `no_dma` has no DMA address.
        // `refused`: the length of a batch write that fails.
        for (no_dma, refused, want, mapped) in [
            (None, None, timeout, 16),
            // A later page of the batch, in the split's chunk or after it: the split comes first.
            (Some(40), None, timeout, 16),
            (Some(17), None, timeout, 16),
            // The DMA lookup of a page comes before the split for it.
            (Some(16), None, status::NO_MEMORY, 16),
            (Some(3), None, status::NO_MEMORY, 3),
            (Some(0), None, status::NO_MEMORY, 0),
            // The PTEs before the split's chunk are written before the split fails the call.
            (None, Some(16), status::NO_MEMORY, 0),
        ] {
            let _tlb = TlbInvalidateGuard::fails();
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut tree = tree_with_root(GPU);
            let mut pools = SemaphorePoolTable::new();
            assert_eq!(pools.alloc(tree.owner, VA, PAGES * PAGE_4K), status::OK);
            let index = pools.find_pool(tree.owner, VA).unwrap();
            let (p0, i0) = locked(|| tree.pde0_alloc(VA)).unwrap();
            let old_64k = expected_sysmem_pte(0x7_0000_0000, false);
            let big_pt = locked(|| tree.alloc_big_child_with_pte(p0, i0, 1, old_64k, false)).unwrap();
            let small_pt = locked(|| tree.attach_small_table(p0, i0)).unwrap();
            fake_vid_mem::with(|f| f.fail_batch_write_len = refused);

            let slot = tree.semaphore_pool_slot(index).unwrap();
            let pool = &mut pools.pools.as_mut_slice()[index];
            let protection = Protection::ReadWriteAtomic;
            let mut page = 0;
            let st = locked(|| {
                tree.map_semaphore_pool(slot, index, pool, VA, protection, false, |_, cpu| {
                    page += 1;
                    if no_dma == Some(page - 1) { 0 } else { cpu as u64 }
                })
            });
            assert_eq!(st, want, "no DMA address at {no_dma:?}, refused batch {refused:?}");
            for page in 0..PAGES as u16 {
                assert_eq!(table_word(&tree, small_pt, page) != 0, page < mapped, "page {page}");
            }
            assert_eq!(table_word(&tree, big_pt, 1), old_64k);
            // The pool stays referenced as long as the tree may hold one of its PTEs.
            assert_eq!(pools.pools.as_slice()[index].tree_refs == 1, mapped > 0 || refused.is_some());

            locked(|| tree.destroy(&mut pools));
            pools.pools.clear_and_free();
        }
    }

    /// A batch of 64 KiB or 4 KiB PTEs that fails after a prefix: the failure covers the pages up to that prefix, and
    /// the rollback keeps every translation the failed map did not replace.
    #[test]
    fn external_sysmem_batch_failing_after_a_prefix_rolls_back_only_that_prefix() {
        const GPU: u32 = 31;
        const VA: u64 = 0x3_0000_0000;
        const OLD: u64 = 0x4_0000_0000;
        const NEW: u64 = 0x8_0000_0000;
        // The DMA address of page `page` of the window: a single segment, or else 64 KiB contiguous chunks, except
        // chunk 5.
        fn dma(single_seg: bool, phys: u64, page: u64) -> u64 {
            let (chunk, sub) = (page / 16, page % 16);
            if single_seg {
                return phys + page * PAGE_4K;
            }
            phys + chunk * 2 * PAGE_64K + if chunk == 5 { sub * 2 } else { sub } * PAGE_4K
        }
        let _tlb = TlbInvalidateGuard::completes();

        // (pages mapped before, first page, pages, entries of the failing batch, entries of it that land, pages that
        // the failure covers). Chunk 5 of the old mapping has 4 KiB PTEs, which keep it from a 64 KiB PTE also when the
        // new addresses are a single segment.
        let cases = [
            // The last batch of the window: chunks 1..5.
            (128, 16, 64, 4, 0, 0),
            (128, 16, 64, 4, 2, 32),
            (128, 16, 64, 4, 4, 64),
            // Chunks 1..5 before the 4 KiB PTEs of chunk 5, after the 4 KiB PTEs of pages 8..16.
            (128, 8, 88, 4, 1, 8 + 16),
            // The 4 KiB PTEs of pages 8..16, before chunk 1.
            (128, 8, 40, 8, 5, 5),
            // The same with no old mapping and no 64 KiB table yet.
            (0, 8, 40, 8, 5, 5),
        ];
        for (single_seg, (old, first, pages, len, landed, mapped)) in
            [false, true].into_iter().flat_map(|single_seg| cases.map(|case| (single_seg, case)))
        {
            let case = format!("single segment {single_seg}, {landed} of {len} landed");
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            assert!(
                old == 0
                    || map_sysmem_from(&mut tree, VA, old, false, |page| dma(false, OLD, page)).is_ok()
            );
            let before: std::vec::Vec<u64> =
                (0..128).map(|page| sysmem_pte_at(&tree, VA + page * PAGE_4K)).collect();
            assert!(before.iter().all(|&pte| (pte != 0) == (old != 0)));

            fail_batch_after(len, landed);
            let base = VA + first * PAGE_4K;
            let failure = map_sysmem_from(&mut tree, base, pages, single_seg, |page| {
                dma(single_seg, NEW, first + page)
            })
            .unwrap_err();
            fake_vid_mem::with(|f| f.fail_batch_write_len = None);
            assert_eq!(failure.status, status::NO_MEMORY);
            assert_eq!(failure.stage, c"host-pte");
            assert_eq!(failure.mapped_bytes, mapped * PAGE_4K, "{case}");
            let is_mapped = |page: u64| (first..first + mapped).contains(&page);
            for page in 0..128 {
                let want = if is_mapped(page) {
                    expected_sysmem_pte(dma(single_seg, NEW, page), false)
                } else {
                    before[page as usize]
                };
                assert_eq!(sysmem_pte_at(&tree, VA + page * PAGE_4K), want, "page {page}, {case}");
            }

            assert_eq!(
                locked(|| finish_or_rollback_external_map(
                    &mut tree,
                    base,
                    failure.mapped_bytes,
                    Some(failure.status)
                )),
                status::NO_MEMORY
            );
            for page in 0..128 {
                let want = if is_mapped(page) { 0 } else { before[page as usize] };
                assert_eq!(sysmem_pte_at(&tree, VA + page * PAGE_4K), want, "page {page}, {case}");
            }
            assert!(!tree.is_quarantined());
            locked(|| tree.destroy(&mut pools));
        }
    }

    /// The rollback of an external map whose clear is refused leaves PTEs that may be valid. With an unconfirmed channel
    /// stop the page directory stays attached, so an invalidate that completes must not open the VA space again.
    #[test]
    fn a_refused_clear_in_an_external_rollback_keeps_the_va_space_closed() {
        const GPU: u32 = 37;
        const VA: u64 = 0x3_0000_0000;
        for refused in [false, true] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            assert!(map_sysmem_from(&mut tree, VA, 16, false, |page| 0x4_0000_0000 + page * 2 * PAGE_4K).is_ok());
            {
                let _tlb = TlbInvalidateGuard::fails();
                fake_vid_mem::with(|f| f.fail_nth_batch_zero = refused.then_some(f.batch_zeros));
                assert_eq!(
                    locked(|| finish_or_rollback_external_map(&mut tree, VA, 16 * PAGE_4K, None)),
                    nv_rs_core::rmapi::status::TIMEOUT
                );
                fake_vid_mem::with(|f| f.fail_nth_batch_zero = None);
            }
            assert_eq!(sysmem_pte_at(&tree, VA) != 0, refused);
            assert!(tree.rollback_pending(), "the caller quarantines the VA space and keeps the pin");
            let outcome = quarantine_tree_with(&mut tree, false, |_, _, _| unreachable!("a channel may still run"));
            assert_eq!((outcome, tree.hold), (QuarantineOutcome::Confirmed, TreeHold::Unstopped));

            let _tlb = TlbInvalidateGuard::completes();
            let want = if refused { Err(status::INVALID_STATE) } else { Ok(()) };
            assert_eq!(locked(|| tree.ensure_ready()), want);
            assert_eq!(tree.is_quarantined(), refused);
            locked(|| tree.destroy(&mut pools));
        }
    }

    /// The 64 KiB PTE over the second chunk cannot be read while the 4 KiB PTEs of the first one are still buffered: no
    /// page was mapped, and the rollback keeps every old translation.
    #[test]
    fn external_sysmem_unreadable_64k_pte_does_not_count_the_buffered_ptes() {
        const GPU: u32 = 36;
        const VA: u64 = 0x3_0000_0000;
        // A 64 KiB PTE for chunk 0, 4 KiB PTEs for the others.
        let dma = |phys: u64, page: u64| phys + if page < 16 { page } else { page * 2 } * PAGE_4K;
        let _tlb = TlbInvalidateGuard::completes();
        // (first page of the map, unreadable chunk, pages mapped before it)
        for (first, chunk, mapped) in [(16, 2, 0), (16, 1, 0), (20, 3, 0)] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            assert!(map_sysmem_from(&mut tree, VA, 64, false, |page| dma(0x4_0000_0000, page)).is_ok());
            let ptes = |tree: &SysmemPageTree| {
                (0..64).map(|page| sysmem_pte_at(tree, VA + page * PAGE_4K)).collect::<std::vec::Vec<_>>()
            };
            let before = ptes(&tree);
            assert!(before.iter().all(|&pte| pte != 0));
            let (p0, i0) = tree.pde0_of(VA).unwrap();
            let big = tree.find_big_child(p0, i0).expect("64 KiB table");

            let base = VA + first * PAGE_4K;
            let at = tree.pages.as_slice()[big].phys + chunk * 8;
            fake_vid_mem::with(|f| f.fail_read_at = Some(at));
            let failure =
                map_sysmem_from(&mut tree, base, 64 - first, false, |page| dma(0x8_0000_0000, first + page))
                    .unwrap_err();
            fake_vid_mem::with(|f| f.fail_read_at = None);
            assert_eq!((failure.status, failure.mapped_bytes), (status::NO_MEMORY, mapped * PAGE_4K));
            assert_eq!(ptes(&tree), before, "chunk {chunk}");
            let rollback = locked(|| {
                finish_or_rollback_external_map(&mut tree, base, failure.mapped_bytes, Some(failure.status))
            });
            assert_eq!(rollback, status::NO_MEMORY);
            assert_eq!(ptes(&tree), before, "chunk {chunk}");
            assert!(!tree.is_quarantined());
            locked(|| tree.destroy(&mut pools));
        }
    }

    /// A batch of two 2 MiB PTEs whose store fails after 4 KiB PTEs of the same map landed: the failure covers a window
    /// only when its PTE is in place or cannot be read back, and the rollback then clears it.
    #[test]
    fn a_failed_2m_batch_counts_its_window_when_the_pte_may_be_live() {
        const GPU: u32 = 33;
        const VA: u64 = 0x3_0020_0000;
        const PHYS: u64 = 0x8_0020_0000;
        const HEAD: u64 = 5;
        let base = VA - HEAD * PAGE_4K;
        let _tlb = TlbInvalidateGuard::completes();
        for writer in ["single segment", "batched lookup", "peer BAR1"] {
            for (landed, unreadable, live) in
                [(0, false, 0), (1, false, 1), (2, false, 1), (3, false, 2), (4, false, 2), (0, true, 2)]
            {
                let case = format!("{writer}, {landed} of 4 landed, unreadable {unreadable}");
                let _vid = fake_vid_mem::install(GPU, 1, 32);
                let mut pools = SemaphorePoolTable::new();
                let mut tree = tree_with_root(GPU);
                // The window before `VA` has its 4 KiB table, so the 2 MiB PTEs are the only batch of four entries.
                let kept = VA - PAGE_64K;
                assert!(locked(|| tree.map_page_4k(kept, PAGE_2M, true, Protection::ReadWrite, true)));
                let (p0, i0) = locked(|| tree.pde0_alloc(VA)).unwrap();

                fail_batch_after(4, landed);
                fake_vid_mem::with(|f| f.fail_reads = unreadable);
                let mapped = if writer == "peer BAR1" {
                    let length = 3 * PAGE_2M;
                    let bus = PHYS - HEAD * PAGE_4K;
                    let (mapped, st) =
                        locked(|| map_peer_bar1(&mut tree, base, bus, length, Protection::ReadWrite))
                            .unwrap_err();
                    assert_eq!(st, status::NO_MEMORY, "{case}");
                    mapped
                } else {
                    let dma = |page| PHYS - HEAD * PAGE_4K + page * PAGE_4K;
                    let single_seg = writer == "single segment";
                    let failure =
                        map_sysmem_from(&mut tree, base, HEAD + 1024, single_seg, dma).unwrap_err();
                    assert_eq!((failure.status, failure.stage), (status::NO_MEMORY, c"host-pte"));
                    failure.mapped_bytes
                };
                fake_vid_mem::with(|f| {
                    f.fail_batch_write_len = None;
                    f.fail_reads = false;
                });
                assert_eq!(mapped, HEAD * PAGE_4K + live * PAGE_2M, "{case}");
                let windows = |tree: &SysmemPageTree| [i0, i0 + 1].map(|i| tree.pde0_low(p0, i).unwrap() != 0);
                assert_eq!(windows(&tree), [landed > 0, landed > 2], "{case}");

                let st = Some(status::NO_MEMORY);
                locked(|| finish_or_rollback_external_map(&mut tree, base, mapped, st));
                assert_eq!(windows(&tree), [false; 2], "{case}");
                assert_eq!(live_ptes(&tree, base, HEAD), [false; HEAD as usize], "{case}");
                assert_eq!(live_ptes(&tree, kept, 1), [true], "{case}");
                assert!(!tree.is_quarantined(), "{case}");
                locked(|| tree.destroy(&mut pools));
            }
        }
    }

    /// The same contiguous addresses from a single-segment and from a batched lookup, over two 2 MiB windows: the same
    /// PTEs in the same batches, and the same count of mapped pages when one of the batches fails after a prefix.
    #[test]
    fn single_segment_and_batched_lookup_write_and_count_the_same_ptes() {
        const GPU: u32 = 32;
        const VA: u64 = 0x3_0000_8000;
        const PAGES: u64 = 504 + 37;
        // (entries, pages before the batch, pages per entry); no other batch has as many entries
        type Batch = (usize, u64, u64);
        let cases: [(u64, &[Batch]); 2] = [
            // 64 KiB-aligned where the VA is: 8 pages, chunks 1 and 2..32, then chunks 0 and 1 and 5 pages. The first
            // chunk of a window is written with its new table.
            (0x5_0001_8000, &[(8, 0, 1), (30, 8 + 16, 16), (1, 504 + 16, 16), (5, 504 + 32, 1)]),
            // 4 KiB off, so no chunk is
            (0x5_0001_9000, &[(504, 0, 1), (37, 504, 1)]),
        ];
        let _tlb = TlbInvalidateGuard::completes();
        for (phys, batches) in cases {
            let mut failures = std::vec![(None, PAGES)];
            for &(len, before, per_entry) in batches {
                for landed in [0, len / 2, len] {
                    failures.push((Some((len, landed)), before + landed as u64 * per_entry));
                }
            }
            for (failure, mapped) in failures {
                let run = |single_seg| {
                    let case = format!("{phys:#x}, {failure:?}, single segment {single_seg}");
                    let _vid = fake_vid_mem::install(GPU, 1, 32);
                    let mut pools = SemaphorePoolTable::new();
                    let mut tree = tree_with_root(GPU);
                    if let Some((len, landed)) = failure {
                        fail_batch_after(len, landed);
                    }
                    let dma = |page| phys + page * PAGE_4K;
                    let result = map_sysmem_from(&mut tree, VA, PAGES, single_seg, dma);
                    let counted = result.map_or_else(
                        |failed| {
                            assert_eq!((failed.status, failed.stage), (status::NO_MEMORY, c"host-pte"));
                            failed.mapped_bytes / PAGE_4K
                        },
                        |()| PAGES,
                    );
                    assert_eq!(counted, mapped, "{case}");
                    for page in 0..PAGES {
                        let want =
                            if page < mapped { expected_sysmem_pte(dma(page), false) } else { 0 };
                        assert_eq!(sysmem_pte_at(&tree, VA + page * PAGE_4K), want, "page {page}, {case}");
                    }
                    let written = fake_vid_mem::with(|f| {
                        f.fail_batch_write_len = None;
                        (f.words.clone(), f.scalar_writes, f.batch_writes, f.reads)
                    });
                    locked(|| tree.destroy(&mut pools));
                    written
                };
                assert!(run(false) == run(true), "{phys:#x}, {failure:?}");
            }
        }
    }

    #[test]
    fn channel_and_global_ctx_rollback_clears_a_partial_batch_or_quarantines_the_tree() {
        const GPU: u32 = 28;
        const TOKEN: u64 = 0x2801;
        const VA: u64 = 0x3_0000_0000;
        let globals = [
            (VA, 0x1_1000_0000u64, 8 * PAGE_4K),
            (VA + 32 * PAGE_4K, 0x1_2000_0000u64, 5 * PAGE_4K),
            (VA + 64 * PAGE_4K, 0x1_3000_0000u64, 4 * PAGE_4K),
        ];
        let _tlb = TlbInvalidateGuard::completes();

        // The second buffer fails after 3 of its 5 PTEs. Its own clear is batch zero 0, the first buffer's is 1.
        for refused_clear in [None, Some(0), Some(1)] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            fail_batch_after(5, 3);
            fake_vid_mem::with(|f| f.fail_nth_batch_zero = refused_clear);
            assert!(!locked(|| map_global_ctx_buffers(&mut tree, &globals)));
            fake_vid_mem::with(|f| {
                assert_eq!(f.batch_zeros, 2, "a refused clear must not stop the rollback");
                f.fail_batch_write_len = None;
                f.fail_nth_batch_zero = None;
            });
            assert_eq!(live_ptes(&tree, VA, 8), [refused_clear == Some(1); 8]);
            let second = refused_clear == Some(0);
            assert_eq!(
                live_ptes(&tree, globals[1].0, 5),
                [second, second, second, false, false]
            );

            // A PTE left behind survives any TLB flush, so the flush must not make the tree usable again.
            assert_eq!(tree.clear_refused, refused_clear.is_some());
            assert_eq!(locked(|| tree.flush_tlb_checked()), Ok(()));
            if refused_clear.is_some() {
                assert!(tree.is_quarantined());
                assert_eq!(locked(|| tree.ensure_ready()), Err(status::INVALID_STATE));
            } else {
                assert_eq!(locked(|| tree.ensure_ready()), Ok(()));
                assert!(locked(|| map_global_ctx_buffers(&mut tree, &globals)));
            }
            locked(|| tree.destroy(&mut pools));
        }

        // A channel resource takes the same rollback: nothing of the 3 PTEs that landed stays.
        let page_trees = PageTreesTestGuard::lock();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut tree = tree_with_root(GPU);
        tree.token = TOKEN;
        assert!(locked(|| map_global_ctx_buffers(&mut tree, &globals)));
        page_trees.push(tree);
        let resource = ChannelResource {
            id: 1,
            descriptor: 0x9000_0000,
            size: 5 * PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        let va = VA + 128 * PAGE_4K;
        fail_batch_after(5, 3);
        assert_eq!(
            locked(|| KernelUvmBackend::default().map_channel_resource(TOKEN, &resource, va)),
            Ok(status::NO_MEMORY)
        );
        let tree = find_tree_mut(TOKEN).unwrap();
        assert_eq!(live_ptes(tree, va, 5), [false; 5]);
        assert_eq!(live_ptes(tree, VA, 8), [true; 8], "the rollback clears only its own range");
        assert!(!tree.clear_refused);
        locked(|| tree.destroy(&mut SemaphorePoolTable::new()));
    }

    /// Phase 2 of a 64 KiB split fails and so does the clear of its 4 KiB PTEs, while the 64 KiB PTE can be restored.
    /// The restored PTE keeps the MMU from reading them (580.178.04 uvm_mmu.h:211-214), and the tree stays quarantined
    /// until they are clear.
    #[test]
    fn split_64k_rollback_with_refused_small_clear_stays_quarantined_until_it_lands() {
        const GPU: u32 = 29;
        const VA: u64 = 0x1_0000_0000;
        let _tlb = TlbInvalidateGuard::completes();
        // The populate stores 5 of 16 PTEs and fails, or lands and the big PTE's switch to 0 (scalar write 1) fails.
        for populated in [5, 16] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            let mut dma_buf = [0u64; 512];
            locked(|| {
                map_external_sysmem_runs_into(
                    &mut tree,
                    &mut dma_buf,
                    VA,
                    PAGE_64K,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_page, out| {
                        for (i, dma) in out.iter_mut().enumerate() {
                            *dma = 0x5_0000_0000 + (i as u64) * PAGE_4K;
                        }
                        0
                    },
                )
            })
            .unwrap();
            let (p0, i0) = tree.pde0_of(VA).unwrap();
            let big_pt = tree.find_big_child(p0, i0).unwrap();
            let small_pt = locked(|| tree.attach_small_table(p0, i0)).unwrap();
            let pte_64k = table_word(&tree, big_pt, 0);
            assert_ne!(pte_64k & mmu_v2::PTE_VALID_TRUE, 0);
            let mut landed = [false; 16];
            landed[..populated].fill(true);

            if populated < 16 {
                fail_batch_after(16, populated);
            }
            fake_vid_mem::with(|f| {
                f.scalar_writes = 0;
                f.fail_nth_scalar_write = (populated == 16).then_some(1);
                f.batch_zeros = 0;
                f.fail_nth_batch_zero = Some(0);
            });
            let split = SplitTlb::Locked;
            assert!(!locked(|| tree.split_64k_if_valid(p0, i0, VA, small_pt, false, split)));
            assert_eq!(table_word(&tree, big_pt, 0), pte_64k);
            assert_eq!(live_ptes(&tree, VA, 16), landed);

            // Neither a TLB flush nor a retry whose clear is refused again reopens the tree.
            assert_eq!(locked(|| tree.flush_tlb_checked()), Ok(()));
            assert!(tree.is_quarantined());
            fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(f.batch_zeros));
            assert_eq!(locked(|| tree.ensure_ready()), Err(status::NO_MEMORY));
            assert!(tree.is_quarantined());
            assert!(!locked(|| tree.split_64k_if_valid(p0, i0, VA, small_pt, false, split)));
            assert_eq!(live_ptes(&tree, VA, 16), landed);

            // The clear lands; the tree reopens only after the checked invalidate that follows it.
            fake_vid_mem::with(|f| {
                f.fail_nth_scalar_write = None;
                f.fail_batch_write_len = None;
            });
            {
                let _tlb_fail = TlbInvalidateGuard::fails();
                assert_eq!(
                    locked(|| tree.ensure_ready()),
                    Err(nv_rs_core::rmapi::status::TIMEOUT)
                );
            }
            assert_eq!(live_ptes(&tree, VA, 16), [false; 16]);
            assert_eq!(table_word(&tree, big_pt, 0), pte_64k);
            assert!(tree.is_quarantined());
            assert_eq!(locked(|| tree.ensure_ready()), Ok(()));
            assert!(!tree.is_quarantined());

            assert!(locked(|| tree.split_64k_if_valid(p0, i0, VA, small_pt, false, split)));
            assert_eq!(table_word(&tree, big_pt, 0), 0);
            assert_eq!(live_ptes(&tree, VA, 16), [true; 16]);
            locked(|| tree.destroy(&mut pools));
        }
    }

    #[test]
    fn pde0_2m_batch_vram_peer_bar1_and_sysmem_dispatch_counts_and_pde0_boundary() {
        const GPU: u32 = 28;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 64);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];

        // 1. 64 MiB VRAM segment (32 x 2 MiB windows = 2 x 16-slot batches) issues 2 write64_batch
        //    calls and 3 upper directory scalar links (never 32 batches); full unmap issues 1 zero64_batch.
        let vram_va = 0x2_0000_0000u64;
        let vram_phys = 0x1_0000_0000u64;
        let vram_len = 32 * PAGE_2M;
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            map_external_vram_segment(
                &mut tree,
                vram_va,
                vram_phys,
                vram_len,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            assert_eq!(
                f.batch_writes, 2,
                "32 x 2 MiB VRAM windows must coalesce into 2 batches"
            );
            assert_eq!(f.scalar_writes, 3, "only PDE2/PDE1/PDE0 directory links");
        });
        let (p0, i0_start) = tree.pde0_of(vram_va).unwrap();
        assert_eq!(i0_start, 0);
        for w in 0..32u64 {
            let off = (w as u32) * 16;
            let want = mmu_v2::make_pte_4k_kind(
                vram_phys + w * PAGE_2M,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            );
            assert_eq!(tree.read64(p0, off).unwrap(), want);
            assert_eq!(tree.read64(p0, off + 8).unwrap(), 0);
        }
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            assert!(tree.unmap_range(vram_va, vram_len));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(
                f.batch_zeros, 1,
                "32 x 2 MiB unmap must coalesce into 1 zero64_batch"
            );
        });
        for w in 0..32u32 {
            assert_eq!(tree.read64(p0, w * 16).unwrap(), 0);
            assert_eq!(tree.read64(p0, w * 16 + 8).unwrap(), 0);
        }

        // 2. Cross-PDE0 boundary (512 MiB boundary): 6 slots at end of PDE0 #1 (250..256) +
        //    6 slots at start of PDE0 #2 (0..6) -> 2 write64_batch calls and 2 zero64_batch calls.
        let cross_va = vram_va + 250 * PAGE_2M;
        let cross_phys = 0x2_0000_0000u64;
        let cross_len = 12 * PAGE_2M;
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            map_external_vram_segment(
                &mut tree,
                cross_va,
                cross_phys,
                cross_len,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            assert_eq!(
                f.batch_writes, 2,
                "cross-PDE0 span splits into 1 batch per PDE0 page"
            );
            assert_eq!(
                f.scalar_writes, 1,
                "only 1 new PDE0 directory link in existing PDE1"
            );
        });
        for w in 0..12u64 {
            let (dir, slot) = tree.pde0_of(cross_va + w * PAGE_2M).unwrap();
            let want = mmu_v2::make_pte_4k_kind(
                cross_phys + w * PAGE_2M,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(tree.read64(dir, u32::from(slot) * 16).unwrap(), want);
            assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
        }
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            assert!(tree.unmap_range(cross_va, cross_len));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(
                f.batch_zeros, 2,
                "cross-PDE0 unmap issues 1 zero64_batch per PDE0 page"
            );
        });
        for w in 0..12u64 {
            let (dir, slot) = tree.pde0_of(cross_va + w * PAGE_2M).unwrap();
            assert_eq!(tree.read64(dir, u32::from(slot) * 16).unwrap(), 0);
            assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
        }

        // 3. Peer BAR1 (20 x 2 MiB = 16 + 4) -> 2 write64_batch calls with SYSTEM_NON_COHERENT_MEMORY
        //    PTEs (downgrading ReadWriteAtomic -> ReadWrite) and 1 zero64_batch on unmap.
        let peer_va = vram_va + 64 * PAGE_2M;
        let peer_bus = 0x5_0000_0000u64;
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            map_peer_bar1(
                &mut tree,
                peer_va,
                peer_bus,
                20 * PAGE_2M,
                Protection::ReadWriteAtomic,
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(
                f.batch_writes, 2,
                "20 x 2 MiB peer BAR1 span coalesces into 16 + 4"
            );
        });
        for w in 0..20u64 {
            let (dir, slot) = tree.pde0_of(peer_va + w * PAGE_2M).unwrap();
            let want = mmu_v2::make_pte_sys_non_coherent_4k_kind(
                peer_bus + w * PAGE_2M,
                Protection::ReadWrite,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(tree.read64(dir, u32::from(slot) * 16).unwrap(), want);
            assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
        }
        locked(|| {
            assert!(tree.unmap_range(peer_va, 20 * PAGE_2M));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_zeros, 1);
        });

        // 4. Peer VRAM (20 x 2 MiB = 16 + 4) -> 2 write64_batch calls with peer PTEs, as an
        //    uncached mapping. Low byte: valid [0], aperture [2:1] = 1 (peer), volatile [3], read-only
        //    [6], atomic disable [7]; then the address [32:8] and the peer ID [35:33].
        let pvram_va = vram_va + 192 * PAGE_2M;
        let pvram_phys = 0x4_0000_0000u64;
        for (peer_id, prot, low_byte) in [
            (5u8, Protection::ReadWriteAtomic, 0x0bu64),
            (6u8, Protection::ReadWrite, 0x8b),
            (2u8, Protection::ReadOnly, 0xcb),
        ] {
            fake_vid_mem::with(|f| {
                f.scalar_writes = 0;
                f.batch_writes = 0;
                f.batch_zeros = 0;
            });
            locked(|| {
                map_external_vram_segment(
                    &mut tree,
                    pvram_va,
                    pvram_phys,
                    20 * PAGE_2M,
                    true,
                    peer_id,
                    prot,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
                .unwrap();
            });
            fake_vid_mem::with(|f| {
                assert_eq!((f.scalar_writes, f.batch_writes), (0, 2));
            });
            for w in 0..20u64 {
                let (dir, slot) = tree.pde0_of(pvram_va + w * PAGE_2M).unwrap();
                let phys = pvram_phys + w * PAGE_2M;
                let want = low_byte | (phys >> 12) << 8 | u64::from(peer_id) << 33;
                assert_eq!(tree.read64(dir, u32::from(slot) * 16).unwrap(), want);
                assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
            }
            locked(|| {
                assert!(tree.unmap_range(pvram_va, 20 * PAGE_2M));
            });
            fake_vid_mem::with(|f| assert_eq!(f.batch_zeros, 1));
        }

        // 5. Batched sysmem (18 discontiguous order-9 2 MiB chunks) -> 2 write64_batch (16 + 2),
        //    and 1 zero64_batch on unmap.
        let sys_batched_va = vram_va + 96 * PAGE_2M;
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                sys_batched_va,
                18 * PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |page, out| {
                    let win = page / 512;
                    let win_base = 0x7_0000_0000u64 + (win * 3) * PAGE_2M;
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = win_base + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(
                f.batch_writes, 2,
                "18 x 2 MiB batched sysmem windows coalesce into 16 + 2"
            );
        });
        for w in 0..18u64 {
            let (dir, slot) = tree.pde0_of(sys_batched_va + w * PAGE_2M).unwrap();
            let win_base = 0x7_0000_0000u64 + (w * 3) * PAGE_2M;
            assert_eq!(
                tree.read64(dir, u32::from(slot) * 16).unwrap(),
                expected_sysmem_pte(win_base, false)
            );
            assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
        }
        locked(|| {
            assert!(tree.unmap_range(sys_batched_va, 18 * PAGE_2M));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_zeros, 1);
        });

        // 6. GA10x leaf conversion inside `map_pde0_2m_run`: `PTE_KIND_GENERIC_16BX2` (0xfe)
        //    maps to Ampere kind 0x06 when `tree.ga10x_leaf` is enabled.
        tree.ga10x_leaf = true;
        let ga10x_va = vram_va + 128 * PAGE_2M;
        let ga10x_phys = 0x3_0000_0000u64;
        locked(|| {
            map_external_vram_segment(
                &mut tree,
                ga10x_va,
                ga10x_phys,
                2 * PAGE_2M,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            )
            .unwrap();
        });
        for w in 0..2u64 {
            let (dir, slot) = tree.pde0_of(ga10x_va + w * PAGE_2M).unwrap();
            let raw = mmu_v2::make_pte_4k_kind(
                ga10x_phys + w * PAGE_2M,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            );
            let want = crate::gsp_route::ga10x_kind(raw, false);
            assert_eq!((want >> 56) & 0xff, 0x06);
            assert_eq!(tree.read64(dir, u32::from(slot) * 16).unwrap(), want);
            assert_eq!(tree.read64(dir, u32::from(slot) * 16 + 8).unwrap(), 0);
        }
        tree.ga10x_leaf = false;

        // 7. Unmapping an unallocated PDE0 range skips the whole 512 MiB span with 0 BAR1 ops.
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            assert!(tree.unmap_range(0x10_0000_0000u64, 16 * PAGE_2M));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(f.batch_zeros, 0);
        });

        locked(|| tree.destroy(&mut pools));
    }

    #[test]
    fn pde0_2m_batch_mixed_subtables_and_unmapped_pending_split_preservation() {
        const GPU: u32 = 29;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 64);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];
        let base = 0x4_0000_0000u64;

        // Pre-populate mixed PDE0 slots 0..6:
        // - slot 0: valid 2 MiB PTE with a recorded partial 4 KiB unmap
        // - slot 1: valid 2 MiB PTE with pending_split bit set
        // - slot 2: existing 4 KiB subtable
        // - slot 3: empty
        // - slot 4: existing 64 KiB subtable
        // - slot 5: empty
        // - slot 7: unrelated slot with pending_split bit set (must stay untouched)
        locked(|| {
            let seed = mmu_v2::make_pte_4k_kind(
                0x1000_0000,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(tree.write_pte_2m(base, seed), HugeMapResult::Mapped);
            assert_eq!(
                tree.write_pte_2m(base + PAGE_2M, seed + PAGE_2M),
                HugeMapResult::Mapped
            );
            assert!(tree.unmap_range(base + 3 * PAGE_4K, 2 * PAGE_4K));
            assert!(tree.write_pte_4k(base + 2 * PAGE_2M, seed + 2 * PAGE_2M));
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base + 4 * PAGE_2M,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        let chunk = (i / 16) as u64;
                        let sub = (i % 16) as u64;
                        *slot = 0x6_0000_0000u64 + (chunk * 2) * PAGE_64K + sub * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        });
        let (p0, _) = tree.pde0_of(base).unwrap();
        assert!(tree.unmapped_record(p0, 0).is_some());
        assert!(tree.find_child(p0, 2).is_some());
        assert!(tree.find_big_child(p0, 4).is_some());
        tree.set_pending_split_slot(p0, 1, true);
        tree.set_pending_split_slot(p0, 7, true);

        // 1. Map 6 x 2 MiB VRAM across slots 0..6:
        //    - slots 0..2 coalesce into 1 batched 2 MiB write and drop slot 0's unmapped record
        //    - slot 2 keeps its 4 KiB subtable and receives 512 x 4 KiB PTEs
        //    - slot 3 gets 1 batched 2 MiB write
        //    - slot 4 keeps its 64 KiB subtable, splits 64 KiB -> 4 KiB, and maps 4 KiB PTEs
        //    - slot 5 gets 1 batched 2 MiB write
        let new_phys = 0x8000_0000u64;
        locked(|| {
            map_external_vram_segment(
                &mut tree,
                base,
                new_phys,
                6 * PAGE_2M,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
            .unwrap();
        });
        assert_eq!(tree.unmapped_record(p0, 0), None);
        assert!(tree.find_child(p0, 0).is_none() && tree.find_big_child(p0, 0).is_none());
        assert!(tree.find_child(p0, 1).is_none() && tree.find_big_child(p0, 1).is_none());
        assert!(tree.find_child(p0, 2).is_some());
        assert!(tree.find_child(p0, 3).is_none() && tree.find_big_child(p0, 3).is_none());
        assert!(tree.find_big_child(p0, 4).is_some() && tree.find_child(p0, 4).is_some());
        assert!(tree.find_child(p0, 5).is_none() && tree.find_big_child(p0, 5).is_none());
        for s in [0u64, 1, 3, 5] {
            let want = mmu_v2::make_pte_4k_kind(
                new_phys + s * PAGE_2M,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(tree.read64(p0, (s as u32) * 16).unwrap(), want);
            assert_eq!(tree.read64(p0, (s as u32) * 16 + 8).unwrap(), 0);
        }
        let sp2 = tree.find_child(p0, 2).unwrap();
        let sp4 = tree.find_child(p0, 4).unwrap();
        for pg in [0u64, 17, 511] {
            assert_eq!(
                tree.read64(sp2, (pg as u32) * 8).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    new_phys + 2 * PAGE_2M + pg * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
            assert_eq!(
                tree.read64(sp4, (pg as u32) * 8).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    new_phys + 4 * PAGE_2M + pg * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 2. Record unmapped pages on slots 0 and 5, re-arm pending_split on slots 1 and 7,
        //    then unmap slots 0..6:
        //    - slots 0..2 coalesce into ONE zero64_batch(4), clearing unmapped[0] & pending_split[1]
        //    - slot 2 clears small_pt (1 zero64_batch)
        //    - slot 3 clears PDE0[3] (1 zero64_batch)
        //    - slot 4 clears big_pt + small_pt (2 zero64_batch)
        //    - slot 5 clears PDE0[5] (1 zero64_batch) & unmapped[5]
        //    - unrelated slot 7 keeps pending_split = true!
        locked(|| {
            assert!(tree.unmap_range(base + PAGE_4K, PAGE_4K));
            assert!(tree.unmap_range(base + 5 * PAGE_2M + 2 * PAGE_4K, PAGE_4K));
        });
        assert!(tree.unmapped_record(p0, 0).is_some());
        assert!(tree.unmapped_record(p0, 5).is_some());
        tree.set_pending_split_slot(p0, 1, true);
        tree.set_pending_split_slot(p0, 7, true);
        fake_vid_mem::with(|f| {
            f.scalar_writes = 0;
            f.batch_zeros = 0;
        });
        locked(|| {
            assert!(tree.unmap_range(base, 6 * PAGE_2M));
        });
        fake_vid_mem::with(|f| {
            assert_eq!(f.scalar_writes, 0);
            assert_eq!(
                f.batch_zeros, 6,
                "slots 0..2 (1) + sp2 (1) + slot 3 (1) + bp4/sp4 (2) + slot 5 (1)"
            );
        });
        assert_eq!(tree.unmapped_record(p0, 0), None);
        assert_eq!(tree.unmapped_record(p0, 5), None);
        assert!(!tree.pending_split_slot(p0, 1));
        assert!(tree.pending_split_slot(p0, 7));
        for s in [0u32, 1, 3, 5] {
            assert_eq!(tree.read64(p0, s * 16).unwrap(), 0);
            assert_eq!(tree.read64(p0, s * 16 + 8).unwrap(), 0);
        }
        assert_eq!(tree.read64(sp2, 0).unwrap(), 0);
        assert_eq!(tree.read64(sp4, 0).unwrap(), 0);

        locked(|| tree.destroy(&mut pools));
    }

    #[test]
    fn pde0_2m_batch_write_failure_rollback_and_fail_closed_invalidation() {
        const GPU: u32 = 30;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];
        let base = 0x6_0000_0000u64;

        // Pre-allocate PDE0 page and seed slot 0 with a 2 MiB PTE + recorded partial unmap so we
        // can prove a failed batch write preserves pre-existing unmapped metadata.
        let seed = mmu_v2::make_pte_4k_kind(
            0x2000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        locked(|| {
            assert_eq!(tree.write_pte_2m(base, seed), HugeMapResult::Mapped);
            assert!(tree.unmap_range(base + 4 * PAGE_4K, PAGE_4K));
        });
        let (p0, _) = tree.pde0_of(base).unwrap();
        assert!(tree.unmapped_record(p0, 0).is_some());

        // 1. Fail batch #1 (slots 0..16): returns Err(0) (zero published windows) and keeps unmapped_record[0].
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(1);
        });
        let err1 = locked(|| {
            map_external_vram_segment(
                &mut tree,
                base,
                0x9000_0000,
                20 * PAGE_2M,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
        });
        assert_eq!(err1, Err(0));
        assert!(tree.unmapped_record(p0, 0).is_some());

        // 2. Succeed batch #1 (slots 0..16) and fail batch #2 (slots 16..20): returns
        //    Err(16 * PAGE_2M) (only the published batch), and rollback clears all published slots in 1 zero64_batch.
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(2);
        });
        let err2 = locked(|| {
            map_external_vram_segment(
                &mut tree,
                base,
                0x9000_0000,
                20 * PAGE_2M,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
        });
        assert_eq!(err2, Err(16 * PAGE_2M));
        assert_eq!(tree.unmapped_record(p0, 0), None);
        assert_ne!(tree.read64(p0, 15 * 16).unwrap(), 0);
        assert_eq!(tree.read64(p0, 16 * 16).unwrap(), 0);

        fake_vid_mem::with(|f| {
            f.fail_on_batch_write = None;
            f.batch_zeros = 0;
        });
        let st = locked(|| {
            finish_or_rollback_external_map_with(
                &mut tree,
                base,
                err2.unwrap_err(),
                Some(status::NO_MEMORY),
                |_| Ok(()),
            )
        });
        assert_eq!(st, status::NO_MEMORY);
        fake_vid_mem::with(|f| {
            assert_eq!(f.batch_zeros, 1);
        });
        for s in 0..20u32 {
            assert_eq!(tree.read64(p0, s * 16).unwrap(), 0);
        }

        // 3. Failed batched unmap keeps BOTH unmapped_record and pending_split_slot fail-closed.
        locked(|| {
            assert_eq!(tree.write_pte_2m(base, seed), HugeMapResult::Mapped);
            assert!(tree.unmap_range(base + 2 * PAGE_4K, PAGE_4K));
        });
        tree.set_pending_split_slot(p0, 1, true);
        fake_vid_mem::with(|f| f.fail_writes = true);
        locked(|| {
            assert!(!tree.unmap_range(base, 4 * PAGE_2M));
        });
        fake_vid_mem::with(|f| f.fail_writes = false);
        assert!(tree.unmapped_record(p0, 0).is_some());
        assert!(tree.pending_split_slot(p0, 1));
        locked(|| {
            assert!(tree.unmap_range(base, 4 * PAGE_2M));
        });
        assert_eq!(tree.unmapped_record(p0, 0), None);
        assert!(!tree.pending_split_slot(p0, 1));

        // 4. Batched sysmem DMA lookup error after 1 flushed batch (16 windows) + 1 staged window:
        //    writes staged window 16 first, reports mapped_bytes == 17 * PAGE_2M, and rolls back cleanly.
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.batch_zeros = 0;
        });
        let err_dma = locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                20 * PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |page, out| {
                    let win = page / 512;
                    if win == 17 {
                        return status::BUSY_RETRY.0;
                    }
                    let win_base = 0xa_0000_0000u64 + win * PAGE_2M;
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = win_base + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap_err()
        });
        assert_eq!(err_dma.status, status::BUSY_RETRY);
        assert_eq!(err_dma.stage, c"host-dma");
        assert_eq!(err_dma.mapped_bytes, 17 * PAGE_2M);
        fake_vid_mem::with(|f| {
            assert_eq!(
                f.batch_writes, 2,
                "windows 0..16, then window 16 when window 17 failed"
            );
        });
        assert_ne!(tree.read64(p0, 16 * 16).unwrap(), 0);
        assert_eq!(tree.read64(p0, 17 * 16).unwrap(), 0);
        locked(|| {
            assert!(tree.unmap_range(base, err_dma.mapped_bytes));
        });
        for s in 0..17u32 {
            assert_eq!(tree.read64(p0, s * 16).unwrap(), 0);
        }

        // 5. Aligned one-window 2 MiB sysmem map whose final batch flush fails reports
        //    mapped_bytes == 0 (the rejected batch was never written).
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(1);
        });
        let err_final_2m = locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0xb_0000_0000u64 + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap_err()
        });
        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        assert_eq!(err_final_2m.status, status::NO_MEMORY);
        assert_eq!(err_final_2m.stage, c"host-pte");
        assert_eq!(err_final_2m.mapped_bytes, 0);
        assert_eq!(tree.read64(p0, 0).unwrap(), 0);

        // 6. Sub-2 MiB sysmem window with a 4 KiB staged prefix [0..16) followed by a 64 KiB
        //    promotion [16..32): failing the pre-promotion small-batch flush returns
        //    mapped_bytes == 0 and never publishes the 64 KiB PTE.
        // The 4 KiB table is attached first here and below: attaching it is a batch write too, and the one that
        // fails must be that of the staged PTEs.
        let attach_4k = |tree: &mut SysmemPageTree, va: u64| {
            let (p0, i0) = tree.pde0_of(va).unwrap();
            locked(|| assert!(tree.attach_small_table(p0, i0).is_some()));
        };
        let sub_va_a = base + 32 * PAGE_2M;
        attach_4k(&mut tree, sub_va_a);
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(1);
        });
        let err_pre_promo = locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                sub_va_a,
                32 * PAGE_4K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_, out| {
                    // First 16 pages non-contiguous (staged as 4 KiB), next 16 contiguous (64 KiB).
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = if i < 16 {
                            0xc_0000_0000u64 + (i as u64) * (2 * PAGE_4K)
                        } else {
                            0xc_1000_0000u64 + ((i - 16) as u64) * PAGE_4K
                        };
                    }
                    0
                },
            )
            .unwrap_err()
        });
        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        assert_eq!(err_pre_promo.status, status::NO_MEMORY);
        assert_eq!(err_pre_promo.mapped_bytes, 0);
        let (p0_a, i0_a) = tree.pde0_of(sub_va_a).unwrap();
        assert!(
            tree.find_big_child(p0_a, i0_a).is_none(),
            "64 KiB table must not be published when pre-promotion 4 KiB flush fails"
        );

        // 7. Sub-2 MiB sysmem window with a published 64 KiB prefix [0..16) followed by a staged
        //    4 KiB tail [16..20): failing the final small-batch flush reports mapped_bytes ==
        //    16 * PAGE_4K (excluding the rejected 4 KiB tail).
        let sub_va_b = base + 33 * PAGE_2M;
        attach_4k(&mut tree, sub_va_b);
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(1);
        });
        let err_tail_4k = locked(|| {
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                sub_va_b,
                20 * PAGE_4K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = if i < 16 {
                            0xc_2000_0000u64 + (i as u64) * PAGE_4K
                        } else {
                            0xc_3000_0000u64 + (i as u64) * (2 * PAGE_4K)
                        };
                    }
                    0
                },
            )
            .unwrap_err()
        });
        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        assert_eq!(err_tail_4k.status, status::NO_MEMORY);
        assert_eq!(err_tail_4k.mapped_bytes, 16 * PAGE_4K);
        locked(|| {
            assert!(tree.unmap_range(sub_va_b, err_tail_4k.mapped_bytes));
        });

        // 8. Sub-2 MiB sysmem window over a valid 64 KiB PTE [32..48): [0..16) is published as
        //    64 KiB, [16..32) is staged as 4 KiB. Failing the flush before the split of [32..48)
        //    reports mapped_bytes == 16 * PAGE_4K and leaves that 64 KiB PTE as it was.
        let sub_va_c = base + 34 * PAGE_2M;
        let mut map_c = |tree: &mut SysmemPageTree, va: u64, pages: u64, contiguous: usize| {
            locked(|| {
                map_external_sysmem_runs_into(
                    tree,
                    &mut dma_buf,
                    va,
                    pages * PAGE_4K,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |_, out| {
                        for (i, slot) in out.iter_mut().enumerate() {
                            let stride = if i < contiguous { 1 } else { 2 };
                            *slot = 0xd_0000_0000u64 + (i as u64) * stride * PAGE_4K;
                        }
                        0
                    },
                )
            })
        };
        assert_eq!(map_c(&mut tree, sub_va_c + 32 * PAGE_4K, 16, 16), Ok(()));
        let (p0_c, i0_c) = tree.pde0_of(sub_va_c).unwrap();
        let big_c = tree.find_big_child(p0_c, i0_c).unwrap();
        let old_64k = tree.read64(big_c, 2 * 8).unwrap();
        assert_ne!(old_64k & mmu_v2::PTE_VALID_TRUE, 0);
        attach_4k(&mut tree, sub_va_c);
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            // The first batch is the 64 KiB PTE of [0..16).
            f.fail_on_batch_write = Some(2);
        });
        let err_pre_split = map_c(&mut tree, sub_va_c, 48, 16).unwrap_err();
        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        assert_eq!(err_pre_split, host_pte_no_mem(16 * PAGE_4K));
        assert_eq!(tree.read64(big_c, 2 * 8), Some(old_64k));

        locked(|| tree.destroy(&mut pools));
    }

    /// Which failure an external map reports, and how much it says it published, when the failure
    /// comes while 2 MiB windows are staged but not written.
    #[test]
    fn pde0_2m_batch_staged_windows_fail_in_va_order() {
        const GPU: u32 = 31;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let mut dma_buf = [0u64; 512];
        let base = 0x6_0000_0000u64;
        let mut map_sysmem = |tree: &mut SysmemPageTree, va: u64, windows: u64, bad_window: u64| {
            let mut fetched = 0u64;
            let err = locked(|| {
                map_external_sysmem_runs_into(
                    tree,
                    &mut dma_buf,
                    va,
                    windows * PAGE_2M,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |page, out| {
                        fetched += 1;
                        if page / 512 == bad_window {
                            return status::INVALID_ARGUMENT.0;
                        }
                        for (i, slot) in out.iter_mut().enumerate() {
                            *slot = 0xa_0000_0000u64 + (page + i as u64) * PAGE_4K;
                        }
                        0
                    },
                )
                .unwrap_err()
            });
            (err, fetched)
        };
        let fail_batch = |nth: Option<usize>| {
            fake_vid_mem::with(|f| {
                f.batch_writes = 0;
                f.fail_on_batch_write = nth;
            });
        };
        let batch_writes = || fake_vid_mem::with(|f| f.batch_writes);

        // 1. Window 0 is staged, the lookup of window 1 fails, and so does the write of window 0:
        //    the write failure is reported, after exactly one attempt.
        fail_batch(Some(1));
        let (err, fetched) = map_sysmem(&mut tree, base, 2, 1);
        assert_eq!(err, host_pte_no_mem(0));
        assert_eq!((fetched, batch_writes()), (2, 1));
        let (p0, _) = tree.pde0_of(base).unwrap();
        assert_eq!(tree.read64(p0, 0).unwrap(), 0);

        // 2. The same with 16 windows already published: they are the prefix to roll back.
        fail_batch(Some(2));
        let (err, fetched) = map_sysmem(&mut tree, base, 20, 17);
        assert_eq!(err, host_pte_no_mem(16 * PAGE_2M));
        assert_eq!((fetched, batch_writes()), (18, 2));
        assert_ne!(tree.read64(p0, 15 * 16).unwrap(), 0);
        assert_eq!(tree.read64(p0, 16 * 16).unwrap(), 0);

        // 3. A full batch is written before the next lookup: when that write fails, window 16 is
        //    never looked up.
        locked(|| assert!(tree.unmap_range(base, 16 * PAGE_2M)));
        fail_batch(Some(1));
        let (err, fetched) = map_sysmem(&mut tree, base, 20, u64::MAX);
        assert_eq!(err, host_pte_no_mem(0));
        assert_eq!((fetched, batch_writes()), (16, 1));
        assert_eq!(tree.read64(p0, 0).unwrap(), 0);

        // 4. No memory for the next PDE0 directory with a full batch published and four windows
        //    staged (slots 236..252 and 252..256): only the published batch counts, and the staged
        //    windows are not written. Local video memory first, then system memory.
        let first_slot = 256 - 20u32;
        let cross_va = base + u64::from(first_slot) * PAGE_2M;
        let assert_prefix = |tree: &SysmemPageTree| {
            assert_eq!(batch_writes(), 1, "the staged windows must not be written");
            for slot in first_slot..256 {
                let published = slot < first_slot + 16;
                assert_eq!(tree.read64(p0, slot * 16).unwrap() != 0, published, "slot {slot}");
            }
            assert_eq!(tree.pde0_of(cross_va + 20 * PAGE_2M), None);
        };
        let map_vram = |tree: &mut SysmemPageTree| {
            locked(|| {
                map_external_vram_segment(
                    tree,
                    cross_va,
                    0x9000_0000,
                    24 * PAGE_2M,
                    false,
                    0,
                    Protection::ReadWriteAtomic,
                    true,
                    mmu_v2::PTE_KIND_PITCH,
                )
            })
        };
        let roll_back = |tree: &mut SysmemPageTree, mapped_bytes: u64| {
            let st = locked(|| {
                finish_or_rollback_external_map_with(
                    tree,
                    cross_va,
                    mapped_bytes,
                    Some(status::NO_MEMORY),
                    |_| Ok(()),
                )
            });
            assert_eq!(st, status::NO_MEMORY);
            for slot in first_slot..256 {
                assert_eq!(tree.read64(p0, slot * 16).unwrap(), 0, "slot {slot}");
            }
        };

        fail_batch(None);
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(map_vram(&mut tree), Err(16 * PAGE_2M));
        }
        assert_prefix(&tree);
        roll_back(&mut tree, 16 * PAGE_2M);

        fail_batch(None);
        {
            let _oom = PtAllocOomGuard::enable();
            let (err, _) = map_sysmem(&mut tree, cross_va, 24, u64::MAX);
            assert_eq!(err, host_pte_no_mem(16 * PAGE_2M));
        }
        assert_prefix(&tree);
        roll_back(&mut tree, 16 * PAGE_2M);

        // With memory back the same map completes across the directory boundary.
        assert_eq!(map_vram(&mut tree), Ok(()));
        let (next_p0, next_i0) = tree.pde0_of(cross_va + 20 * PAGE_2M).unwrap();
        assert_ne!(next_p0, p0);
        assert_eq!(next_i0, 0);
        assert_ne!(tree.read64(next_p0, 3 * 16).unwrap(), 0);

        locked(|| tree.destroy(&mut pools));
    }

    /// The 2 MiB batch behaves the same for both DMA sources ([`SysmemDmaSource`]): the same writes in the same order,
    /// the same published prefix for a failure at every one of them, and a rollback that clears exactly that prefix.
    #[test]
    fn pde0_2m_batch_is_the_same_for_a_single_segment_and_for_batched_lookups() {
        const GPU: u32 = 32;
        const DMA: u64 = 0xa_0000_0000;
        const BASE: u64 = 0x6_0000_0000;
        let _tlb = TlbInvalidateGuard::completes();
        // the outcome of a map of `length` bytes at `va` to the DMA addresses from `dma`, whose write number `fail`
        // fails, and the number of batched writes it made
        let map = |tree: &mut SysmemPageTree, single, va, length: u64, dma: u64, fail| {
            let mut dma_buf = [0u64; 512];
            let (mut probes, mut lookups) = (0u64, 0u64);
            fake_vid_mem::with(|f| {
                f.batch_writes = 0;
                f.fail_on_batch_write = fail;
            });
            let result = locked(|| {
                map_external_sysmem_runs_with(
                    tree,
                    &mut dma_buf,
                    va,
                    length,
                    0,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_16BX2,
                    |page, count| {
                        probes += 1;
                        assert_eq!((page, count), (0, length / PAGE_4K));
                        if single { Ok(dma) } else { Err(status::NOT_SUPPORTED) }
                    },
                    |page, out| {
                        lookups += 1;
                        for (i, slot) in out.iter_mut().enumerate() {
                            *slot = dma + (page + i as u64) * PAGE_4K;
                        }
                        0
                    },
                )
            });
            assert_eq!(probes, 1);
            assert_eq!(lookups == 0, single, "a single segment needs no lookup per window");
            let writes = fake_vid_mem::with(|f| {
                f.fail_on_batch_write = None;
                f.batch_writes
            });
            (result, writes)
        };
        let roll_back = |tree: &mut SysmemPageTree, va, failure: ExternalHostMapFailure| {
            let st = locked(|| {
                finish_or_rollback_external_map_with(
                    tree,
                    va,
                    failure.mapped_bytes,
                    Some(failure.status),
                    |_| Ok(()),
                )
            });
            assert_eq!(st, failure.status);
        };
        // both halves of the PDE0 entry of `va`
        let entry = |tree: &SysmemPageTree, va| {
            let (p0, i0) = tree.pde0_of(va).unwrap();
            [0, 8].map(|half| tree.read64(p0, u32::from(i0) * 16 + half).unwrap())
        };

        for single in [true, false] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);

            // 1. 40 windows from slot 236: slots 236..252 and 252..256, then 0..16 and 16..20 of the next directory.
            let va = BASE + 236 * PAGE_2M;
            let window = |w: u64| va + w * PAGE_2M;
            let pte = |w: u64| [expected_sysmem_pte(DMA + w * PAGE_2M, false), 0];
            for (fail, published) in [(None, 40), (Some(1), 0), (Some(2), 16), (Some(3), 20), (Some(4), 36)] {
                let (result, writes) = map(&mut tree, single, va, 40 * PAGE_2M, DMA, fail);
                let want = if fail.is_none() { Ok(()) } else { Err(host_pte_no_mem(published * PAGE_2M)) };
                assert_eq!((result, writes), (want, fail.unwrap_or(4)), "single {single}, failure {fail:?}");
                for w in 0..40 {
                    let want = if w < published { pte(w) } else { [0; 2] };
                    assert_eq!(entry(&tree, window(w)), want, "single {single}, failure {fail:?}, window {w}");
                }
                roll_back(&mut tree, va, host_pte_no_mem(published * PAGE_2M));
                assert!((0..40).all(|w| entry(&tree, window(w)) == [0; 2]));
            }

            // 2. Window 1 has a 2 MiB PTE with an unmapped page on record. As with `pde0_split::write_2m`, the record is
            //    dropped with the write that maps the page again, and kept with the old PTE when that write fails.
            let (result, _) = map(&mut tree, single, BASE + PAGE_2M, PAGE_2M, 0xb_0000_0000, None);
            assert_eq!(result, Ok(()));
            locked(|| assert!(tree.unmap_range(BASE + PAGE_2M + 4 * PAGE_4K, PAGE_4K)));
            let (p0, _) = tree.pde0_of(BASE).unwrap();
            assert!(tree.unmapped_record(p0, 1).is_some());
            let (result, writes) = map(&mut tree, single, BASE, 3 * PAGE_2M, DMA, Some(1));
            assert_eq!((result, writes), (Err(host_pte_no_mem(0)), 1));
            assert!(tree.unmapped_record(p0, 1).is_some());
            assert_eq!(entry(&tree, BASE + PAGE_2M), [expected_sysmem_pte(0xb_0000_0000, false), 0]);
            let (result, writes) = map(&mut tree, single, BASE, 3 * PAGE_2M, DMA, None);
            assert_eq!((result, writes), (Ok(()), 1));
            assert_eq!(tree.unmapped_record(p0, 1), None);
            assert!((0..3).all(|w| entry(&tree, BASE + w * PAGE_2M) == pte(w)));

            // 3. Window 2 of 5 has a full table of 4 KiB or of 64 KiB PTEs, and its PDE0 entry must keep pointing at it:
            //    windows 0 and 1 are written before its PTEs, windows 3 and 4 after them. The 512 small PTEs, or the 32
            //    big ones, are one batched write too.
            let failures = [(Some(1), 0), (Some(2), 2), (Some(3), 3), (None, 5)];
            for (slot, old, pte_pages) in [(8, 0xc_0000_1000u64, 1u32), (32, 0xc_0001_0000, 16)] {
                let va = BASE + slot * PAGE_2M;
                for (fail, published) in failures {
                    let case = std::format!("single {single}, {pte_pages} pages per PTE, failure {fail:?}");
                    let (result, _) = map(&mut tree, single, va + 2 * PAGE_2M, PAGE_2M, old, None);
                    assert_eq!(result, Ok(()));
                    let (p0, i0) = tree.pde0_of(va + 2 * PAGE_2M).unwrap();
                    let tables = |tree: &SysmemPageTree| (tree.find_child(p0, i0), tree.find_big_child(p0, i0));
                    let linked = (tables(&tree), entry(&tree, va + 2 * PAGE_2M));
                    let table = match linked.0 {
                        (Some(table), None) if pte_pages == 1 => table,
                        (None, Some(table)) if pte_pages == 16 => table,
                        other => panic!("{case}: {other:?}"),
                    };
                    let (result, writes) = map(&mut tree, single, va, 5 * PAGE_2M, DMA, fail);
                    let want = if fail.is_none() { Ok(()) } else { Err(host_pte_no_mem(published * PAGE_2M)) };
                    assert_eq!((result, writes), (want, fail.unwrap_or(failures.len() - 1)), "{case}");
                    for w in [0, 1, 3, 4] {
                        let want = if w < published { pte(w) } else { [0; 2] };
                        assert_eq!(entry(&tree, va + w * PAGE_2M), want, "{case}, window {w}");
                    }
                    assert_eq!((tables(&tree), entry(&tree, va + 2 * PAGE_2M)), linked, "{case}");
                    let table_dma = if published > 2 { DMA + 2 * PAGE_2M } else { old };
                    for i in 0..512 / pte_pages {
                        let want = expected_sysmem_pte(table_dma + u64::from(i * pte_pages) * PAGE_4K, false);
                        assert_eq!(tree.read64(table, i * 8), Some(want), "{case}, PTE {i}");
                    }
                    roll_back(&mut tree, va, host_pte_no_mem(published * PAGE_2M));
                    assert!([0, 1, 3, 4].iter().all(|w| entry(&tree, va + w * PAGE_2M) == [0; 2]));
                    assert_eq!(tree.read64(table, 0) == Some(0), published > 2);
                }
            }

            // 4. The address of the window decides, not the start of the mapping: from the last 64 KiB of a window on, a
            //    start that is 64 KiB below 2 MiB alignment gives 2 MiB PTEs, and a 2 MiB-aligned start does not.
            for (slot, dma, huge) in [(16, DMA + PAGE_2M - PAGE_64K, true), (20, DMA, false)] {
                let next = BASE + (slot + 1) * PAGE_2M;
                let (result, _) =
                    map(&mut tree, single, next - PAGE_64K, PAGE_64K + 2 * PAGE_2M, dma, None);
                assert_eq!(result, Ok(()));
                for w in 0..2 {
                    let (p0, i0) = tree.pde0_of(next + w * PAGE_2M).unwrap();
                    assert_eq!(tree.find_big_child(p0, i0).is_none(), huge, "single {single}, window {w}");
                    assert!(tree.find_child(p0, i0).is_none());
                    if huge {
                        assert_eq!(entry(&tree, next + w * PAGE_2M), pte(w + 1));
                    }
                }
            }

            // 5. Staged 4 KiB PTEs do not count as mapped either. The window at `next` has a 64 KiB table, and the 4
            //    pages before it and its first 32 get 4 KiB PTEs. The last read of that map is the 64 KiB PTE over
            //    pages 16..32, while pages 0..16 are staged: when it fails, only the 4 pages before are mapped.
            let next = BASE + 41 * PAGE_2M;
            let va = next - 4 * PAGE_4K;
            let (result, _) = map(&mut tree, single, next + 2 * PAGE_64K, PAGE_64K, DMA, None);
            assert_eq!(result, Ok(()));
            let map_36 = |tree: &mut SysmemPageTree, fail_on_read| {
                fake_vid_mem::with(|f| {
                    f.reads = 0;
                    f.fail_on_read = fail_on_read;
                });
                let outcome = map(tree, single, va, 36 * PAGE_4K, DMA + PAGE_4K, None);
                let reads = fake_vid_mem::with(|f| {
                    f.fail_on_read = None;
                    f.reads
                });
                (outcome, reads)
            };
            // The first map attaches the 4 KiB tables, so only the second one makes the same reads as the third.
            let [_, reads] = [0; 2].map(|_| {
                let (outcome, reads) = map_36(&mut tree, None);
                assert_eq!(outcome.0, Ok(()));
                locked(|| assert!(tree.unmap_range(va, 36 * PAGE_4K)));
                reads
            });
            let (outcome, _) = map_36(&mut tree, Some(reads));
            assert_eq!(outcome, (Err(host_pte_no_mem(4 * PAGE_4K)), 1), "single {single}");
            let (p0, i0) = tree.pde0_of(next).unwrap();
            let big = tree.find_big_child(p0, i0).unwrap();
            assert!(tree.pages.as_slice()[big].vid(), "the failing read must go through the fake");
            let table = tree.find_child(p0, i0).unwrap();
            assert!((0..32u32).all(|page| tree.read64(table, page * 8) == Some(0)));
            let before = tree.find_child(p0, i0 - 1).unwrap();
            assert!((508..512u32).all(|page| tree.read64(before, page * 8) != Some(0)));
            roll_back(&mut tree, va, host_pte_no_mem(4 * PAGE_4K));
            assert!((508..512u32).all(|page| tree.read64(before, page * 8) == Some(0)));
            locked(|| tree.destroy(&mut pools));
        }
    }

    #[test]
    fn write_pte_4k_batch_slow_path_tail_failure_reports_and_rolls_back_first_pte() {
        const GPU: u32 = 31;
        let _tlb = TlbInvalidateGuard::completes();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let base = 0x7_0000_0000u64;

        // 1. Valid 2 MiB PTE split slow path: `pde0_split::write_4k` issues batch write #1
        //    (`write_pde`) to publish the new 4 KiB table with `ptes[0]` at slot 4; batch write #2
        //    (`ptes[1..]`) fails. `map_external_vram_segment` must report `Err(PAGE_4K)` so rollback
        //    unmaps the published `ptes[0]` instead of leaving it valid.
        let seed_phys = 0x2000_0000u64;
        let seed = mmu_v2::make_pte_4k_kind(
            seed_phys,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        locked(|| {
            assert_eq!(tree.write_pte_2m(base, seed), HugeMapResult::Mapped);
        });
        let split_va = base + 4 * PAGE_4K;
        let new_phys = 0x9000_0000u64;
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(2);
        });
        let err = locked(|| {
            map_external_vram_segment(
                &mut tree,
                split_va,
                new_phys,
                4 * PAGE_4K,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
        });
        assert_eq!(err, Err(PAGE_4K));
        let (p0, i0) = tree.pde0_of(base).unwrap();
        let pt = tree.find_child(p0, i0).expect("split must publish 4 KiB table");
        let expected_p0 = mmu_v2::make_pte_4k_kind(
            new_phys,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        let expected_split_p5 = mmu_v2::make_pte_4k_kind(
            seed_phys + 5 * PAGE_4K,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(tree.read64(pt, 4 * 8).unwrap(), expected_p0);
        assert_eq!(tree.read64(pt, 5 * 8).unwrap(), expected_split_p5);

        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        let st = locked(|| {
            finish_or_rollback_external_map_with(
                &mut tree,
                split_va,
                err.unwrap_err(),
                Some(status::NO_MEMORY),
                |_| Ok(()),
            )
        });
        assert_eq!(st, status::NO_MEMORY);
        assert_eq!(
            tree.read64(pt, 4 * 8).unwrap(),
            0,
            "rollback must clear the published ptes[0]"
        );
        assert_eq!(
            tree.read64(pt, 5 * 8).unwrap(),
            expected_split_p5,
            "untouched sibling split PTE must stay intact"
        );

        // 2. Existing 4 KiB table with `pending_split_slot`: `write_4k` writes `ptes[0]` via
        //    scalar `write64`, then batch write #1 (`ptes[1..]`) fails. Must also report
        //    `Err(PAGE_4K)` and roll back `ptes[0]`.
        let pending_va = base + 8 * PAGE_4K;
        locked(|| assert!(tree.unmap_range(pending_va, 4 * PAGE_4K)));
        tree.set_pending_split_slot(p0, i0, true);
        fake_vid_mem::with(|f| {
            f.batch_writes = 0;
            f.fail_on_batch_write = Some(1);
        });
        let err2 = locked(|| {
            map_external_vram_segment(
                &mut tree,
                pending_va,
                new_phys + 8 * PAGE_4K,
                4 * PAGE_4K,
                false,
                0,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            )
        });
        assert_eq!(err2, Err(PAGE_4K));
        assert_ne!(tree.read64(pt, 8 * 8).unwrap(), 0);
        assert_eq!(tree.read64(pt, 9 * 8).unwrap(), 0);

        fake_vid_mem::with(|f| f.fail_on_batch_write = None);
        let st2 = locked(|| {
            finish_or_rollback_external_map_with(
                &mut tree,
                pending_va,
                err2.unwrap_err(),
                Some(status::NO_MEMORY),
                |_| Ok(()),
            )
        });
        assert_eq!(st2, status::NO_MEMORY);
        assert_eq!(tree.read64(pt, 8 * 8).unwrap(), 0);
        assert_eq!(tree.read64(pt, 9 * 8).unwrap(), 0);

        locked(|| tree.destroy(&mut pools));
    }

    /// A batch of 2 MiB PTEs that fails after some of its words landed: the failure covers the windows written before
    /// it and those whose PTE may be in place, and the rollback clears these and nothing else.
    #[test]
    fn pde0_2m_batch_failing_after_a_prefix_rolls_back_the_windows_that_landed() {
        const GPU: u32 = 34;
        const VA: u64 = 0x6_0000_0000;
        const PHYS: u64 = 0xa_0000_0000;
        const WINDOWS: u64 = 20;
        let _tlb = TlbInvalidateGuard::completes();
        // The 20 windows are a batch of 16 (32 words) and one of 4 (8 words). The high word of an entry is 0 before the
        // map too, so it always counts as landed. (words of the failing batch, words of it that land, no read-back,
        // windows the failure covers)
        let cases = [
            (32, 0, false, 0),
            (32, 5, false, 3),
            (32, 0, true, 16),
            (8, 0, false, 16),
            (8, 1, false, 17),
            (8, 2, false, 17),
            (8, 5, false, 19),
            (8, 0, true, 20),
        ];
        for writer in ["single segment", "batched lookup", "peer BAR1", "video memory"] {
            for (len, landed, unreadable, covered) in cases {
                for refused_clear in [false, true] {
                    let case = format!(
                        "{writer}, {landed} of {len} landed, unreadable {unreadable}, refused {refused_clear}"
                    );
                    let _vid = fake_vid_mem::install(GPU, 1, 32);
                    let mut pools = SemaphorePoolTable::new();
                    let mut tree = tree_with_root(GPU);
                    let map = |tree: &mut SysmemPageTree| match writer {
                        "peer BAR1" => locked(|| {
                            map_peer_bar1(tree, VA, PHYS, WINDOWS * PAGE_2M, Protection::ReadWrite)
                        })
                        .map_err(|(mapped, st)| (mapped, st)),
                        "video memory" => locked(|| {
                            map_external_vram_segment(
                                tree,
                                VA,
                                PHYS,
                                WINDOWS * PAGE_2M,
                                false,
                                0,
                                Protection::ReadWrite,
                                true,
                                mmu_v2::PTE_KIND_PITCH,
                            )
                        })
                        .map_err(|mapped| (mapped, status::NO_MEMORY)),
                        _ => {
                            let single_seg = writer == "single segment";
                            map_sysmem_from(tree, VA, WINDOWS * 512, single_seg, |page| {
                                PHYS + page * PAGE_4K
                            })
                            .map_err(|failure| (failure.mapped_bytes, failure.status))
                        }
                    };
                    // The last window of the range and the one after it hold an old 2 MiB PTE with an unmapped page.
                    let old = |slot: u64| {
                        let phys = 0x2000_0000 + slot * PAGE_2M;
                        mmu_v2::make_pte_4k_kind(phys, true, Protection::ReadWrite, true, 0)
                    };
                    for slot in [WINDOWS - 1, WINDOWS] {
                        let va = VA + slot * PAGE_2M;
                        assert_eq!(locked(|| tree.write_pte_2m(va, old(slot))), HugeMapResult::Mapped);
                        assert!(locked(|| tree.unmap_range(va + 4 * PAGE_4K, PAGE_4K)));
                    }
                    let (p0, i0) = tree.pde0_of(VA).unwrap();
                    assert_eq!(i0, 0);

                    fail_batch_after(len, landed);
                    fake_vid_mem::with(|f| f.fail_reads = unreadable);
                    let failure = map(&mut tree).unwrap_err();
                    fake_vid_mem::with(|f| {
                        f.fail_batch_write_len = None;
                        f.fail_reads = false;
                        f.fail_nth_batch_zero = refused_clear.then_some(f.batch_zeros);
                    });
                    assert_eq!(failure, (covered * PAGE_2M, status::NO_MEMORY), "{case}");
                    let written: std::vec::Vec<u64> =
                        (0..WINDOWS as u16).map(|slot| tree.pde0_low(p0, slot).unwrap()).collect();
                    if !unreadable {
                        for slot in 0..WINDOWS {
                            let want = slot < covered || slot == WINDOWS - 1;
                            assert_eq!(written[slot as usize] != 0, want, "{case}, slot {slot}");
                        }
                    }

                    let st = Some(failure.1);
                    locked(|| finish_or_rollback_external_map(&mut tree, VA, failure.0, st));
                    // A clear that was refused leaves the PTEs, so the VA space stays closed.
                    let kept = refused_clear && covered > 0;
                    assert_eq!(tree.is_quarantined(), kept, "{case}");
                    assert_eq!(tree.clear_refused, kept, "{case}");
                    for slot in 0..WINDOWS {
                        let want = if kept || slot >= covered { written[slot as usize] } else { 0 };
                        assert_eq!(tree.pde0_low(p0, slot as u16), Some(want), "{case}, slot {slot}");
                    }
                    let last_kept = kept || covered < WINDOWS;
                    assert_eq!(tree.unmapped_record(p0, WINDOWS as u16 - 1).is_some(), last_kept, "{case}");
                    assert_eq!(tree.pde0_low(p0, WINDOWS as u16), Some(old(WINDOWS)), "{case}");
                    assert!(tree.unmapped_record(p0, WINDOWS as u16).is_some(), "{case}");
                    if !refused_clear {
                        assert_eq!(map(&mut tree), Ok(()), "{case}");
                        assert_eq!(tree.unmapped_record(p0, WINDOWS as u16 - 1), None, "{case}");
                    }
                    locked(|| tree.destroy(&mut pools));
                }
            }
        }
    }

    /// One unmap over 2 MiB PTEs and the tables between them, with one of its clears refused: it is reported either
    /// way, only a best-effort unmap goes on after it, and what is still mapped keeps its records for the retry.
    #[test]
    fn unmap_of_a_2m_run_with_a_refused_clear_in_the_middle_is_reported() {
        const GPU: u32 = 35;
        const VA: u64 = 0x6_0000_0000;
        // The slots of each clear in order: 2 MiB PTEs, a 4 KiB table, a 2 MiB PTE, a 64 KiB table, 2 MiB PTEs.
        const CLEARS: [&[u16]; 5] = [&[0, 1], &[2], &[3], &[4], &[5, 6]];
        let _tlb = TlbInvalidateGuard::completes();
        for best_effort in [false, true] {
            for refused in 0..CLEARS.len() {
                let _vid = fake_vid_mem::install(GPU, 1, 32);
                let mut pools = SemaphorePoolTable::new();
                let mut tree = tree_with_root(GPU);
                for slot in 0..7u64 {
                    let va = VA + slot * PAGE_2M;
                    let phys = 0xa_0000_0000 + slot * PAGE_2M;
                    if slot == 2 {
                        assert!(locked(|| tree.map_page_4k(va, phys, true, Protection::ReadWrite, true)));
                        continue;
                    }
                    let pages = if slot == 4 { 16 } else { 512 };
                    let mapped = map_sysmem_from(&mut tree, va, pages, true, |page| phys + page * PAGE_4K);
                    assert_eq!(mapped, Ok(()));
                }
                let (p0, _) = tree.pde0_of(VA).unwrap();
                let small = tree.find_child(p0, 2).unwrap();
                let big = tree.find_big_child(p0, 4).unwrap();
                assert!(locked(|| tree.unmap_range(VA + 3 * PAGE_2M + 4 * PAGE_4K, PAGE_4K)));
                tree.set_pending_split_slot(p0, 3, true);

                fake_vid_mem::with(|f| {
                    f.batch_zeros = 0;
                    f.fail_nth_batch_zero = Some(refused);
                });
                let split = SplitTlb::Locked;
                assert!(!locked(|| tree.unmap_range_with(VA, 7 * PAGE_2M, split, best_effort)));
                let clears = fake_vid_mem::with(|f| {
                    f.fail_nth_batch_zero = None;
                    f.batch_zeros
                });
                assert_eq!(clears, if best_effort { CLEARS.len() } else { refused + 1 });
                let live = |tree: &SysmemPageTree, slot: u16| match slot {
                    2 => table_word(tree, small, 0) != 0,
                    4 => table_word(tree, big, 0) != 0,
                    _ => tree.pde0_low(p0, slot).unwrap() != 0,
                };
                for (nth, slots) in CLEARS.iter().enumerate() {
                    let want = if best_effort { nth == refused } else { nth >= refused };
                    for &slot in *slots {
                        assert_eq!(live(&tree, slot), want, "{best_effort}, {refused}, slot {slot}");
                    }
                }
                assert_eq!(tree.unmapped_record(p0, 3).is_some(), live(&tree, 3));
                assert_eq!(tree.pending_split_slot(p0, 3), live(&tree, 3));

                assert!(locked(|| tree.unmap_range_with(VA, 7 * PAGE_2M, split, best_effort)));
                assert!((0..7).all(|slot| !live(&tree, slot)));
                assert_eq!(tree.unmapped_record(p0, 3), None);
                assert!(!tree.pending_split_slot(p0, 3));
                locked(|| tree.destroy(&mut pools));
            }
        }
    }

    /// Clearing a whole 2 MiB window settles the restore that a failed 64 KiB split in it still owes, so that the retry
    /// does not write the unmapped PTE back. When the clear is refused, the restore stays owed, with a PTE of 0.
    #[test]
    fn unmap_of_a_2m_run_settles_the_split_restore_owed_in_it() {
        const GPU: u32 = 36;
        const VA: u64 = 0x6_0000_0000;
        let _tlb = TlbInvalidateGuard::completes();
        // The clear of the 64 KiB table comes first, then that of the 4 KiB table.
        for refused in [None, Some(0), Some(1)] {
            let _vid = fake_vid_mem::install(GPU, 1, 32);
            let mut pools = SemaphorePoolTable::new();
            let mut tree = tree_with_root(GPU);
            let mapped = map_sysmem_from(&mut tree, VA, 16, true, |page| 0xa_0000_0000 + page * PAGE_4K);
            assert_eq!(mapped, Ok(()));
            let (p0, i0) = tree.pde0_of(VA).unwrap();
            let big = tree.find_big_child(p0, i0).unwrap();
            let small = locked(|| tree.attach_small_table(p0, i0)).unwrap();
            let old = table_word(&tree, big, 0);
            assert!(locked(|| tree.write64(small, 0, old)));
            tree.pending_big_restore = Some(PendingBigRestore {
                big_pt: big as u32,
                small_pt: small as u32,
                big_offset: 0,
                small_offset: 0,
                restore_big: true,
                clear_small: true,
                pte_64k: old,
            });

            fake_vid_mem::with(|f| {
                f.batch_zeros = 0;
                f.fail_nth_batch_zero = refused;
            });
            assert_eq!(locked(|| tree.unmap_pde0_2m_run(p0, i0, 1, true)), refused.is_none());
            fake_vid_mem::with(|f| f.fail_nth_batch_zero = None);
            assert_eq!(table_word(&tree, big, 0) != 0, refused == Some(0));
            assert_eq!(table_word(&tree, small, 0) != 0, refused == Some(1));
            let owed = tree.pending_big_restore.map(|p| (p.restore_big, p.clear_small, p.pte_64k));
            assert_eq!(owed, refused.map(|nth| (nth == 0, nth == 1, 0)));
            assert!(tree.tlb_rollback_pending, "refused {refused:?}");

            assert_eq!(locked(|| tree.ensure_ready()), Ok(()));
            assert_eq!((table_word(&tree, big, 0), table_word(&tree, small, 0)), (0, 0));
            locked(|| tree.destroy(&mut pools));
        }
    }

    #[test]
    fn channel_resource_maps_batch_one_tlb_flush_before_bind() {
        const TOKEN: u64 = 0x55a0_0001;
        let _tlb_ok = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        let flushes = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let flushes_hook = flushes.clone();
        let _hook = TlbInvalidateHookGuard::install(move || {
            flushes_hook.set(flushes_hook.get() + 1);
        });

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.gpu_id = 1;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let resources = [
            ChannelResource {
                id: 1,
                descriptor: 0x1000_0000,
                size: 4 * PAGE_4K,
                alignment: PAGE_4K,
                page_size: PAGE_4K,
            },
            ChannelResource {
                id: 2,
                descriptor: 0x2000_0000,
                size: 8 * PAGE_4K,
                alignment: PAGE_4K,
                page_size: PAGE_4K,
            },
            ChannelResource {
                id: 3,
                descriptor: 0x3000_0000,
                size: 2 * PAGE_4K,
                alignment: PAGE_4K,
                page_size: PAGE_4K,
            },
        ];
        // Mapping 3 channel resources performs ZERO per-resource TLB flushes and marks dirty.
        for (idx, res) in resources.iter().enumerate() {
            let va = 0x4_0000_0000u64 + (idx as u64) * 0x10_0000;
            assert_eq!(backend.map_channel_resource(TOKEN, res, va), Ok(status::OK));
        }
        assert_eq!(
            flushes.get(),
            0,
            "map_channel_resource must defer TLB flush"
        );
        assert!(find_tree_mut(TOKEN).unwrap().channel_tlb_dirty);

        // Failed batched flush leaves channel_tlb_dirty set (fail-closed) and returns TIMEOUT.
        {
            let _tlb_fail = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.flush_channel_resources(TOKEN),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert_eq!(flushes.get(), 1);
        }
        assert!(find_tree_mut(TOKEN).unwrap().channel_tlb_dirty);

        // Subsequent flush succeeds once and clears channel_tlb_dirty; redundant flush is a no-op.
        assert_eq!(backend.flush_channel_resources(TOKEN), Ok(status::OK));
        assert_eq!(flushes.get(), 2);
        assert!(!find_tree_mut(TOKEN).unwrap().channel_tlb_dirty);
        assert_eq!(backend.flush_channel_resources(TOKEN), Ok(status::OK));
        assert_eq!(
            flushes.get(),
            2,
            "clean tree must skip redundant channel flush"
        );

        // Zero-descriptor / zero-size mappings leave channel_tlb_dirty clear and skip flushing.
        let empty = ChannelResource {
            id: 4,
            descriptor: 0,
            size: PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        assert_eq!(
            backend.map_channel_resource(TOKEN, &empty, 0x4_0040_0000),
            Ok(status::OK)
        );
        assert!(!find_tree_mut(TOKEN).unwrap().channel_tlb_dirty);
        assert_eq!(backend.flush_channel_resources(TOKEN), Ok(status::OK));
        assert_eq!(flushes.get(), 2);
    }

    #[test]
    fn unpublished_table_refused_clear_retains_orphan_and_blocks_readiness() {
        const GPU: u32 = 30;
        const TOKEN: u64 = 0x3001;
        const VA: u64 = 0x5_0000_0000;
        let page_trees = PageTreesTestGuard::lock();
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let _tlb = TlbInvalidateGuard::completes();

        let mut tree = tree_with_root(GPU);
        tree.token = TOKEN;
        page_trees.push(tree);

        let resource = ChannelResource {
            id: 1,
            descriptor: 0xa000_0000,
            size: 5 * PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        let mut backend = KernelUvmBackend::default();

        // Both PDE words land in hardware before write_pde reports failure and unlinks the leaf,
        // and the immediate rollback zero64_batch of the orphan leaf table is refused.
        fail_batch_after(2, 2);
        fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(0));
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &resource, VA)),
            Ok(status::NO_MEMORY)
        );
        fake_vid_mem::with(|f| f.fail_batch_write_len = None);

        let orphan_table = {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(VA).unwrap();
            assert_eq!(tree.find_child(p0, i0), None);
            let pending = tree
                .pending_orphan_clear
                .expect("refused unpublished-table clear must retain orphan table");
            assert_eq!(pending.offset, 0);
            assert_eq!(pending.count, 5);
            let table = pending.table as usize;
            for i in 0..5u16 {
                assert_ne!(table_word(tree, table, i) & mmu_v2::PTE_VALID_TRUE, 0);
            }
            assert!(!tree.clear_refused);
            assert!(tree.is_quarantined());
            assert!(backend.external_map_rollback_pending(TOKEN));

            // A standalone TLB flush cannot lift quarantine while orphan leaf PTEs remain valid.
            assert_eq!(locked(|| tree.flush_tlb_checked()), Ok(()));
            assert!(tree.pending_orphan_clear.is_some());
            assert!(tree.is_quarantined());

            // While zero64_batch is still refused, ensure_ready and new maps stay blocked.
            fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(f.batch_zeros));
            assert_eq!(locked(|| tree.ensure_ready()), Err(status::NO_MEMORY));
            assert!(tree.pending_orphan_clear.is_some());
            assert!(tree.is_quarantined());
            table
        };
        fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(f.batch_zeros));
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &resource, VA)),
            Ok(status::NO_MEMORY)
        );

        // Once the clear lands, quarantine still requires a post-clear checked TLB flush.
        fake_vid_mem::with(|f| f.fail_nth_batch_zero = None);
        {
            let _tlb_fail = TlbInvalidateGuard::fails();
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(
                locked(|| tree.ensure_ready()),
                Err(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(tree.pending_orphan_clear.is_none());
            assert!(tree.tlb_rollback_pending && tree.is_quarantined());
            for i in 0..5u16 {
                assert_eq!(table_word(tree, orphan_table, i), 0);
            }
        }

        let tree = find_tree_mut(TOKEN).unwrap();
        assert_eq!(locked(|| tree.ensure_ready()), Ok(()));
        assert!(!tree.is_quarantined());
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &resource, VA)),
            Ok(status::OK)
        );
        let tree = find_tree_mut(TOKEN).unwrap();
        assert_eq!(live_ptes(tree, VA, 5), [true; 5]);
        locked(|| tree.destroy(&mut SemaphorePoolTable::new()));
    }

    #[test]
    fn map_channel_resource_rollback_tlb_failure_latches_tree() {
        const GPU: u32 = 31;
        const TOKEN: u64 = 0x3101;
        const VA: u64 = 0x5_2000_0000;
        let page_trees = PageTreesTestGuard::lock();
        let _vid = fake_vid_mem::install(GPU, 1, 32);

        let mut tree = tree_with_root(GPU);
        tree.token = TOKEN;
        page_trees.push(tree);

        let resource = ChannelResource {
            id: 2,
            descriptor: 0xb000_0000,
            size: 5 * PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        let mut backend = KernelUvmBackend::default();

        // Map one page first so the 4 KiB leaf table exists, then fail a 5-page batch after 3
        // PTEs while the rollback TLB flush fails.
        {
            let _tlb_ok = TlbInvalidateGuard::completes();
            let seed = ChannelResource {
                id: 1,
                descriptor: 0x9000_0000,
                size: PAGE_4K,
                alignment: PAGE_4K,
                page_size: PAGE_4K,
            };
            assert_eq!(
                locked(|| backend.map_channel_resource(TOKEN, &seed, VA)),
                Ok(status::OK)
            );
        }

        let target_va = VA + 16 * PAGE_4K;
        fail_batch_after(5, 3);
        {
            let _tlb_fail = TlbInvalidateGuard::fails();
            assert_eq!(
                locked(|| backend.map_channel_resource(TOKEN, &resource, target_va)),
                Ok(status::NO_MEMORY)
            );
            fake_vid_mem::with(|f| f.fail_batch_write_len = None);

            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(live_ptes(tree, target_va, 5), [false; 5]);
            assert!(!tree.clear_refused);
            assert!(tree.tlb_rollback_pending && tree.is_quarantined());
            assert_eq!(
                locked(|| tree.ensure_ready()),
                Err(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert_eq!(
                locked(|| backend.map_channel_resource(TOKEN, &resource, target_va)),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }

        // Once TLB invalidation recovers, ensure_ready lifts quarantine and the next map succeeds.
        let _tlb_ok = TlbInvalidateGuard::completes();
        let tree = find_tree_mut(TOKEN).unwrap();
        assert_eq!(locked(|| tree.ensure_ready()), Ok(()));
        assert!(!tree.tlb_rollback_pending && !tree.is_quarantined());
        assert_eq!(
            locked(|| backend.map_channel_resource(TOKEN, &resource, target_va)),
            Ok(status::OK)
        );
        let tree = find_tree_mut(TOKEN).unwrap();
        assert_eq!(live_ptes(tree, target_va, 5), [true; 5]);
        locked(|| tree.destroy(&mut SemaphorePoolTable::new()));
    }

    /// The TLB invalidate after an unmap or in the rollback of a prefetch does not complete: the GPU may still use what
    /// was cleared, so the next request repeats the invalidate and is refused until one completes.
    #[test]
    fn a_failed_invalidate_after_an_unmap_prefetch_or_bind_is_retried_before_the_next_request() {
        const GPU: u32 = 34;
        const CLIENT: u32 = 0xc1d0_3401;
        const TOKEN: u64 = ((CLIENT as u64) << 32) | 0x3401;
        const VA: u64 = 0x3_0000_0000;
        let flushes = std::rc::Rc::new(core::cell::Cell::new(0usize));
        let counted = flushes.clone();
        let _hook = TlbInvalidateHookGuard::install(move || counted.set(counted.get() + 1));
        let resource = ChannelResource {
            id: 1,
            descriptor: 0x9000_0000,
            size: 5 * PAGE_4K,
            alignment: PAGE_4K,
            page_size: PAGE_4K,
        };
        for request in ["unmap", "prefetch", "bind"] {
            let _ranges = RealFlushGuard;
            locked(|| {
                let _vid = fake_vid_mem::install(GPU, 1, 16);
                let page_trees = PageTreesTestGuard::lock();
                let mut tree = tree_with_root(GPU);
                tree.token = TOKEN;
                assert!(tree.map_page_4k(VA + PAGE_64K, PAGE_2M, true, Protection::ReadWrite, true));
                page_trees.push(tree);
                let mut backend = KernelUvmBackend::default();
                let next = |backend: &mut KernelUvmBackend| {
                    backend.map_channel_resource(TOKEN, &resource, VA + PAGE_2M).unwrap()
                };

                let tlb = TlbInvalidateGuard::fails();
                flushes.set(0);
                if request == "bind" {
                    // The bind itself needs a live channel; only its status and GPU come back from it.
                    let bound = bind_and_invalidate(TOKEN, || status::OK);
                    assert_eq!(bound, status::OK, "the bind stands");
                } else if request == "prefetch" {
                    // SAFETY: this test holds `PageTreesTestGuard` and the only reference to the ranges.
                    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
                    push_managed_page(ranges, 1, VA);
                    push_managed_page(ranges, 1, VA + PAGE_4K);
                    // The first page lands, the second one does not.
                    fake_vid_mem::with(|f| f.fail_nth_scalar_write = Some(f.scalar_writes + 1));
                    assert_eq!(
                        backend.managed_prefetch_gpu(TOKEN, VA, 2 * PAGE_4K),
                        Ok(status::NO_MEMORY)
                    );
                } else {
                    assert_eq!(backend.unmap_sked_reflected(TOKEN, VA, PAGE_4K), Ok(()));
                }
                assert_eq!(flushes.get(), 1, "{request}");

                assert_eq!(next(&mut backend), nv_rs_core::rmapi::status::TIMEOUT);
                assert_eq!(flushes.get(), 2, "{request}");
                drop(tlb);
                let _tlb = TlbInvalidateGuard::completes();
                assert_eq!(next(&mut backend), status::OK, "{request}");
                assert!(!find_tree_mut(TOKEN).unwrap().is_quarantined());
            });
        }
    }

    /// Two GPU VA spaces of one RM client on one GPU: a channel bind concerns only the one its channel is registered in,
    /// whichever comes first. What the other one owes neither refuses the bind nor is made up by it.
    #[test]
    fn a_channel_bind_concerns_only_the_va_space_it_is_registered_in() {
        const GPU: u32 = 37;
        const CLIENT: u64 = 0xc1d0_3701 << 32;
        const SPACES: [u64; 2] = [CLIENT | 0x3701, CLIENT | 0x3702];
        const CHANNEL: u64 = CLIENT | 0x3710;
        let flushes = std::rc::Rc::new(core::cell::Cell::new(0usize));
        let counted = flushes.clone();
        let _hook = TlbInvalidateHookGuard::install(move || counted.set(counted.get() + 1));
        let owes = |space: u64| find_tree_mut(space).unwrap().tlb_rollback_pending;
        for (space, other) in [(SPACES[0], SPACES[1]), (SPACES[1], SPACES[0])] {
            locked(|| {
                let _vid = fake_vid_mem::install(GPU, 1, 16);
                let page_trees = PageTreesTestGuard::lock();
                for token in SPACES {
                    let mut tree = tree_with_root(GPU);
                    tree.token = token;
                    page_trees.push(tree);
                }
                let mut backend = KernelUvmBackend::default();
                let _tlb = TlbInvalidateGuard::fails();
                flushes.set(0);

                // The bind's own invalidate fails: its VA space owes it.
                assert_eq!(bind_and_invalidate(space, || status::OK), status::OK);
                assert!(owes(space) && !owes(other));
                assert_eq!(flushes.get(), 1);

                // A bind in the other one does not try that invalidate; RM does not know this channel.
                let bound = backend.bind_channel(other, CHANNEL, &[]).unwrap();
                assert!(bound != status::OK && bound != nv_rs_core::rmapi::status::TIMEOUT);
                assert_eq!(flushes.get(), 1);
                assert_eq!(
                    backend.bind_channel(space, CHANNEL, &[]),
                    Ok(nv_rs_core::rmapi::status::TIMEOUT)
                );
                assert_eq!(flushes.get(), 2);
                assert!(owes(space) && !owes(other));
            });
        }
    }

    /// A SKED-reflected page whose clear is refused may keep its translation, and nothing clears it again: the VA space
    /// takes no new mapping, also after a TLB invalidate that completed.
    #[test]
    fn a_refused_sked_clear_quarantines_the_va_space() {
        const GPU: u32 = 35;
        const TOKEN: u64 = 0x3501;
        const VA: u64 = 0x3_0000_0000;
        const LENGTH: u64 = 3 * PAGE_4K;
        // refused while: unmapping, rolling back a failed page, rolling back a failed invalidate
        for case in 0..3 {
            locked(|| {
                let _vid = fake_vid_mem::install(GPU, 1, 16);
                let page_trees = PageTreesTestGuard::lock();
                let mut tree = tree_with_root(GPU);
                tree.token = TOKEN;
                // the 4 KiB table is there already, so every SKED page is one scalar write
                assert!(tree.map_page_4k(VA + PAGE_64K, PAGE_2M, true, Protection::ReadWrite, true));
                page_trees.push(tree);
                let mut backend = KernelUvmBackend::default();
                let refuse = || fake_vid_mem::with(|f| f.fail_nth_batch_zero = Some(f.batch_zeros));
                match case {
                    0 => {
                        let _tlb = TlbInvalidateGuard::completes();
                        assert_eq!(backend.map_sked_reflected(TOKEN, VA, LENGTH), Ok(status::OK));
                        refuse();
                        assert_eq!(backend.unmap_sked_reflected(TOKEN, VA, LENGTH), Ok(()));
                    }
                    1 => {
                        let _tlb = TlbInvalidateGuard::completes();
                        fake_vid_mem::with(|f| f.fail_nth_scalar_write = Some(f.scalar_writes + 2));
                        refuse();
                        let st = backend.map_sked_reflected(TOKEN, VA, LENGTH);
                        assert_eq!(st, Ok(status::NO_MEMORY));
                    }
                    _ => {
                        let _tlb = TlbInvalidateGuard::fails();
                        refuse();
                        let st = backend.map_sked_reflected(TOKEN, VA, LENGTH);
                        assert_eq!(st, Ok(nv_rs_core::rmapi::status::TIMEOUT));
                    }
                }
                let _tlb = TlbInvalidateGuard::completes();
                let tree = find_tree_mut(TOKEN).unwrap();
                assert!(live_ptes(tree, VA, 3)[0], "case {case}: the refused clear left the page");
                assert_eq!(tree.flush_tlb_checked(), Ok(()));
                assert_eq!(tree.ensure_ready(), Err(status::INVALID_STATE), "case {case}");
            });
        }
    }

    #[test]
    fn external_sysmem_map_evicts_l2_only_when_gpu_cacheable_and_nonempty() {
        let mut evicted = 0usize;
        assert_eq!(
            evict_cached_external_sysmem_l2_with(true, PAGE_4K, || {
                evicted += 1;
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(evicted, 1);

        assert_eq!(
            evict_cached_external_sysmem_l2_with(false, PAGE_4K, || {
                evicted += 1;
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(evicted, 1, "uncached external sysmem must not evict L2");

        assert_eq!(
            evict_cached_external_sysmem_l2_with(true, 0, || {
                evicted += 1;
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(evicted, 1, "zero-length external sysmem must not evict L2");

        let err = evict_cached_external_sysmem_l2_with(true, PAGE_4K, || {
            evicted += 1;
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        });
        assert_eq!(err, Err(nv_rs_core::rmapi::status::TIMEOUT));
        assert_eq!(evicted, 2);

        // Missing pre-GSP engine fails closed with INVALID_STATE (only GSP-RM GPUs bypass L2 evict);
        // under `nv_rs_edu_guest`, `evict_sysmem_from_l2` is a no-op stub returning `Ok(())`.
        // SAFETY: host unit test synchronized under the simulated RM API lock.
        let missing = unsafe { with_rmapi_lock(|| rmapi_node::evict_sysmem_from_l2(0)) };
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(missing, Err(status::INVALID_STATE));
        #[cfg(nv_rs_edu_guest)]
        assert_eq!(missing, Ok(()));
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn map_external_cached_sysmem_l2_evict_failure_writes_no_ptes() {
        const GPU: u32 = 41;
        const TOKEN: u64 = 0x4101;
        const H_SYSMEM: u32 = 0x4102;
        const OS_TOKEN: u64 = 0x9410;
        let base = 0x6_0000_0000u64;
        let _vid = fake_vid_mem::install(GPU, 1, 32);
        let _tlb = TlbInvalidateGuard::completes();
        let _l2 = L2EvictGuard::fails(nv_rs_core::rmapi::status::TIMEOUT);
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let _page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            // SAFETY: serialized under `_rm_lock` with an exclusive test RM node.
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            // SAFETY: serialized under `_rm_lock` with an exclusive test RM node.
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        assert_eq!(
            // SAFETY: serialized under `_rm_lock` with an exclusive test RM node.
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM,
                    0,
                    OS_TOKEN,
                    PAGE_4K,
                )
            },
            status::OK
        );
        let mut tree = tree_with_root(GPU);
        tree.token = TOKEN;
        tree.owner = 1;
        // SAFETY: serialized under `_page_trees`.
        unsafe { (*ptr::addr_of_mut!(PAGE_TREES)).push(tree) };

        let writes_before = fake_vid_mem::with(|f| f.scalar_writes);
        let mem = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM,
        };
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1, // ReadWriteAtomic
            caching_type: 2, // ForceCached (GPU-cacheable sysmem)
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        let mut backend = KernelUvmBackend::default();
        assert_eq!(
            backend.map_external(TOKEN, &mem, base, PAGE_4K, 0, &attrs),
            Ok(nv_rs_core::rmapi::status::TIMEOUT)
        );
        assert_eq!(backend.diagnostic.mapped_bytes, 0);
        assert_eq!(
            // SAFETY: `stage` is set to a static NUL-terminated C literal (`c"l2-evict"`).
            unsafe { core::ffi::CStr::from_ptr(backend.diagnostic.stage) },
            c"l2-evict"
        );
        assert_eq!(fake_vid_mem::with(|f| f.scalar_writes), writes_before);
        let tree = find_tree_mut(TOKEN).unwrap();
        assert!(tree.pde0_of(base).is_none());
    }
}
