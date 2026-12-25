//! GA10x kernel-side memory for a GPU run by GSP-RM 580.178.04.
//!
//! With GSP-RM, NVIDIA's kernel side keeps client video memory, page tables and CPU mappings; GSP-RM keeps the
//! engines. This is that memory side (NVIDIA: `gpu_gspclient.c`, `kern_bus_gm107.c`, `kern_gmmu_tu102.c`; nouveau
//! `r535_bar_bar1_init`, `r535_mmu_vaspace_new`):
//!  - facts from `GET_GSP_STATIC_INFO`: the FB regions, GSP-RM's BAR1 / BAR2 root page directories, its internal
//!    client / device / subdevice, the GPU UUID, the engines exposed;
//!  - video memory reached through the BAR0 window (`NV_PBUS_BAR0_WINDOW` 0x1700, 1 MiB at BAR0 0x700000;
//!    `kbusSetBAR0WindowVidOffset_GM107` is still the GA102 path);
//!  - an allocator for kernel-side objects carved from the client heap (page tables, instance blocks, context
//!    buffers): 4 KiB pages, first fit in a bitmap, returned with their objects;
//!  - the BAR1 window: video memory 1:1 under GSP-RM's BAR1 root, 2 MiB pages (MMU format version 2: PDE =
//!    address >> 4 | aperture << 1, a 2 MiB PTE in the low half of a 16-byte PDE0 entry = address >> 4 | valid);
//!  - Hopper and later (`v3`): the window register moved (`NV_XAL_EP_BAR0_WINDOW`, `kbusSetBAR0WindowVidOffset_GH100`)
//!    and the tables are MMU format version 3, with one more directory level above (PDE4, `kgmmuFmtInitLevels_GH10X`);
//!  - TLB invalidates through `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`kgmmuCommitTlbInvalidate_TU102`);
//!  - VA spaces whose page tables the kernel side owns, with GSP-RM's server-reserved range.
//!
//! Callers hold the RM API node's lock, or are the boot before the GPU is published.
use core::ffi::c_void;

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{Bytes, Regs, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, VfTlbInvalidate};
use nv_rs_core::uvm::mmu_v3;

unsafe extern "C" {
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
    fn nv_rs_pci_mmu_invalidate_lock(pci: *mut c_void);
    fn nv_rs_pci_mmu_invalidate_unlock(pci: *mut c_void);
    fn nv_rs_pci_context_wc_flush();
    fn nv_rs_ga10x_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_ga10x_bar0_write_vram_ptes(
        pci: *mut c_void,
        offset: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_ga10x_bar0_write_sysmem_ptes(
        pci: *mut c_void,
        offset: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_zero(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_wc_read64(pci: *mut c_void, rel_off: u64, value: *mut u64) -> i32;
    fn nv_rs_pci_bar1_wc_read_block(pci: *mut c_void, rel_off: u64, vals: *mut u64, count: u32) -> i32;
    fn nv_rs_pci_bar1_wc_write64(pci: *mut c_void, rel_off: u64, value: u64) -> i32;
    #[cfg(not(test))]
    fn nv_rs_pci_bar1_wc_write64_batch(
        pci: *mut c_void,
        rel_off: u64,
        vals: *const u64,
        count: u32,
    ) -> i32;
    #[cfg(not(test))]
    fn nv_rs_pci_bar1_wc_zero64_batch(pci: *mut c_void, rel_off: u64, count: u32) -> i32;
    fn nv_rs_pci_bar1_wc_write_words(
        pci: *mut c_void,
        rel_off: u64,
        words: *const u32,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_fill32(pci: *mut c_void, rel_off: u64, value: u32, count: u32) -> i32;
    fn nv_rs_pci_bar1_wc_write_vram_ptes(
        pci: *mut c_void,
        rel_off: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_write_sysmem_ptes(
        pci: *mut c_void,
        rel_off: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
}

const PBUS_BAR0_WINDOW: u32 = 0x1700;
/// The same window from Hopper on; video memory only, so without a target field.
const XAL_EP_BAR0_WINDOW: u32 = 0x10_fd40;
const PRAMIN: u32 = 0x70_0000;
/// The page of `NV_VIRTUAL_FUNCTION_DOORBELL` (0x30090). Reached as coherent system memory of kind SMSKED_MESSAGE.
const VF_DOORBELL_PAGE: u64 = 0x3_0000;
const BAR1_DOORBELL_BYTES: u64 = 0x1_0000;

/// Queried boot footprints passed to [`Ga10xMem::init`] to size and place the internal VRAM pool.
pub(crate) struct PoolFootprint {
    pub gr_global_bytes: u64,
    pub gr_global_max_align: u64,
    pub gr_ctx_bytes: u64,
    pub has_display: bool,
}
/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE`: GSP-RM's range in a kernel-managed VA space.
pub(crate) const SPLIT_VAS_START: u64 = 0x1_0000_0000;
pub(crate) const SPLIT_VAS_SIZE: u64 = 0x2000_0000;

/// MMU v2 PDE to video memory: address 53:8 = pa >> 12 (pa >> 4), aperture 2:1 = 1.
pub(crate) const fn pde_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x2
}

/// MMU v2 sparse PDE (PD3/PD2/PD1) and PD0 `DUAL_PDE` low qword (`kgmmuFmtFamiliesInit_GM200`
/// 0x290490..0x290624): `APERTURE = INVALID (0)`, `VOL = TRUE (1 << 3)`.
pub(crate) const SPARSE_PDE: u64 = 0x8;

/// MMU v2 sparse PTE (`make_sparse_pte_pascal` / `NV_MMU_VER2_PTE`): `VALID = FALSE (0)`,
/// `VOL = TRUE (1 << 3)`. Reads return 0 and writes are silently dropped without MMU fault.
pub(crate) const SPARSE_PTE: u64 = 0x8;

/// CPU-side list of every 4 KiB page-table / page-directory page allocated from [`Ga10xMem`] for
/// one kernel-managed VA space `root` (including `root` itself).
///
/// Matches NVIDIA `580.178.04` OGKM page-table ownership and teardown (`mmu_walk.c:1107-1285`,
/// `mmu_walk.c:205,1556-1590`, `gmmu_walk.c:107,554`, `gpu_vaspace.c:911,1238-1271,5197-5221`):
/// `_mmuWalkLevelInstAcquire` tracks each allocated table in host RAM (`pLevel->pInstances`), and
/// `gvaspaceDestruct_IMPL -> _gvaspaceGpuStateDestruct -> _gvaspaceForceFreePageLevelInstances ->
/// mmuWalkLevelInstancesForceFree -> _mmuWalkLevelInstRelease -> _gmmuWalkCBLevelFree` (followed
/// by `mmuWalkDestroy` at `mmu_walk.c:130-143`) frees every GPU page-table backing directly from
/// host RAM with zero PCIe BAR1/BAR0 reads. `620.73.04` is identical across `mmu_walk.c` (adding
/// only `mmuWalk{Get,Set}TraceInfo*` helpers) and `_gvaspaceForceFreePageLevelInstances`; `580.178.04`
/// additionally retains UVM root mirroring (`_mirrorLevel`/`pMirroredRoot` in `gmmu_walk.c:66-76,
/// 563-573`), which `620.73.04` removed and single-root [`Ga10xMem`] does not instantiate.
///
/// OOM parity: matching `580.178.04` `_mmuWalkLevelInstAcquire` / `_mmuWalkLevelInstRelease`,
/// host-heap OOM while registering a VAS (`vas_server_pdes`) or recording a newly allocated table
/// (`record_vas_page` / `alloc_vas_page` / `demote_2m_to_64k`) fails the operation with `ENOMEM`
/// and immediately unwinds the newly allocated GPU table page(s) before they are linked into any
/// parent PDE, preserving the existing tracked VAS intact with zero leaked pages. A new table for a
/// root without a list is refused and unwound the same way (`record_vas_page`).
struct VasPageList {
    root: u64,
    pages: crate::kernel_vec::KernelVec<u64>,
    /// Tables nothing points to any more, still allocated until the GPU's TLB has dropped them
    /// ([`Ga10xMem::retire_detached_tables`]).
    detached: crate::kernel_vec::KernelVec<u64>,
}

impl VasPageList {
    fn clear_and_deactivate(&mut self) {
        self.pages.clear_and_free();
        self.detached.clear_and_free();
        self.root = 0;
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_RD64_CALLS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    static TEST_FREE_CALLS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    static TEST_DOUBLE_FREE_CALLS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn test_reset_pt_counters() {
    TEST_RD64_CALLS.with(|c| c.set(0));
    TEST_FREE_CALLS.with(|c| c.set(0));
    TEST_DOUBLE_FREE_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn test_rd64_calls() -> u64 {
    TEST_RD64_CALLS.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn test_free_calls() -> u64 {
    TEST_FREE_CALLS.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn test_double_free_calls() -> u64 {
    TEST_DOUBLE_FREE_CALLS.with(|c| c.get())
}

/// Coherent system-memory pool backing `Ga10xMem` on `ZERO_FB` Blackwell SoC GPUs
/// (`GB10B`/`GB20B`/`GB20C`) where dedicated VRAM and BAR1 are absent (`<= 64 MiB` DMA cap).
pub(crate) const ZERO_FB_INTERNAL_POOL_BYTES: u64 = 32 << 20;

/// Client-heap video memory lent to the kernel-side area in chunks of this size when the area runs short of
/// room for context buffers (#2489). Stock CPU-RM places those buffers anywhere in the FB heap (PMA); only
/// [`Ga10xMem::alloc_ctx`] callers use a chunk, so page tables, instance blocks and USERD stay in the area
/// (stock divergence SD-102).
pub(crate) const SPILL_CHUNK: u64 = 32 << 20;
const SPILL_PAGES: usize = (SPILL_CHUNK >> 12) as usize;
/// At most this many chunks are lent at once (256 MiB).
pub(crate) const SPILL_SLOTS: usize = 8;

/// Zeroes `words` one store at a time: the kernel object may not call `memset`.
fn clear_words(words: &mut [u64]) {
    for w in words {
        *w = core::hint::black_box(0);
    }
}

/// One lent chunk; `base == 0` is a free slot. Valid all-zero.
#[derive(Clone, Copy)]
struct SpillChunk {
    base: u64,
    /// The lender's handle for it (`rmapi_node::spill_lend`).
    token: u64,
    used: u64,
    map: [u64; SPILL_PAGES / 64],
}

impl SpillChunk {
    /// The first free run of `n` pages in the chunk at a multiple of `step` pages.
    fn find_run(&self, n: usize, step: usize) -> Option<usize> {
        let bit = |k: usize| self.map[k / 64] >> (k % 64) & 1 != 0;
        let mut i = 0usize;
        while i + n <= SPILL_PAGES {
            match (i..i + n).find(|&k| bit(k)) {
                None => return Some(i),
                Some(used) => i = (used + 1).next_multiple_of(step),
            }
        }
        None
    }

    fn mark(&mut self, start: usize, n: usize, on: bool) {
        for k in start..start + n {
            if on {
                self.map[k / 64] |= 1 << (k % 64);
            } else {
                self.map[k / 64] &= !(1 << (k % 64));
            }
        }
    }
}

/// The memory side of one GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xMem {
    pub regs: Regs,
    /// Hopper and later: MMU format version 3 (`MmuFormat::Ver3`).
    pub v3: bool,
    /// Integrated `ZERO_FB` Blackwell SoC (`GB10B`/`GB20B`/`GB20C`, `fb_length == 0`):
    /// kernel-side allocations and page tables reside in coherent system memory (`sys_pool`)
    /// instead of local VRAM / BAR0 PRAMIN / BAR1.
    pub zero_fb: bool,
    /// Per-chip sysmembar flush transport (stock 580.178.04 `kbusSendSysmembarSingle`).
    pub flush_mode: fw::SysmembarFlush,
    /// Per-chip BAR1 TLB invalidate mode (`AllPdbs = 0` is valid all-zero).
    pub bar1_invalidate: fw::Bar1Invalidate,
    pub info: fw::StaticInfo,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    /// User video memory nvdriver's allocator hands out: `[client_base, client_last]`.
    pub client_base: u64,
    pub client_last: u64,
    /// Effective `vram_limit_mb` / `vram_limit_mb_map` ceiling in bytes (0 = uncapped).
    pub vram_limit_bytes: u64,
    pub int_floor: u64,
    pub int_top: u64,
    /// The user register access map GSP-RM reports, which the stock CPU-RM's reserved heap includes
    /// (`Ga10xGpu::user_register_access_map`); 0 before the query or when GSP-RM reports none.
    pub access_map: u64,
    pub pma_extra_context: u64,
    /// The GPU's display is not fused off, so the stock CPU-RM has a KernelDisplay and its reserved memory holds
    /// display instance memory (`fb_heap_gmc::cpu_rm_reserved`).
    pub has_display: bool,
    /// Turing on the 580 GSP-RM path: the stock CPU-RM's total memory is not the client heap extent but its
    /// `memmgrCalcReservedFbSpaceHal_GM107` reservation off the GSP-RM heap (`fb_heap_gmc::turing_total_from_usable`).
    pub turing_580_total: bool,
    map: *mut u64,
    pub int_used: u64,
    pub int_peak: u64,
    int_pages: usize,
    /// Coherent sysmem backing `[int_floor, int_top)` when `zero_fb` is true; allocated from
    /// `Ga10xGpu::sys` and freed only after `gsp.fini()` confirms GSP-RM has stopped.
    sys_pool: crate::ga10x_gsp::DmaBuf,
    sys_cpu: *mut u8,
    sys_bytes: u64,
    /// VRAM [0, bar1_mapped) is at BAR1 [0, bar1_mapped).
    pub bar1_mapped: u64,
    /// True when `[pt_wc_floor, int_top)` is write-combining mapped through BAR1 (`nv_rs_pci_bar1_wc_*`).
    pt_wc: bool,
    /// `int_floor`, or higher when only the top of the area is mapped (`fw::BAR1_PT_WINDOW`).
    pt_wc_floor: u64,
    /// Video memory went through the BAR0 window since the last [`Self::flush_pt_writes`], which then reads it once.
    /// False (zeroed state) until then.
    pramin_used: core::cell::Cell<bool>,
    /// Where the doorbell page is in BAR1 (MMU format version 3), 0 = nowhere.
    pub bar1_doorbell: u64,
    /// Turing: client TLB invalidates carry `SYS_MEMBAR` and `ACK_GLOBALLY` (stock divergence SD-24). Set with the
    /// BAR1 window in [`Self::bar1_identity`]; false (zeroed state) until then.
    membar_war: bool,
    /// A TU10x / TU11x, GA100, Ada or GB20x GPU: its engines are exposed by NVIDIA's rule (`gsp_split_turing`), not by the
    /// RTX 3090's answers.
    pub ce_class_db: bool,
    /// SEC2 is an exposed engine: the static 580 class database of the board has a SEC2 class (AD106M [O]), set
    /// in `class_list_580_boot`. False on Turing, GB20x and the 615/GMC path (no evidence there).
    pub sec2_class: bool,
    /// Turing: `NV2080_CTRL_CE_UPDATE_CLASS_DB_PARAMS.stubbedCeMask` (bit i: COPYi has no physical engine), with
    /// the copy engines GSP-RM gave no runlist added.
    pub ce_stubbed: u32,
    /// Direct-mapped CPU-side cache of `(root, va >> 29, pd0_pa)` avoiding 3 BAR1 WC reads
    /// (`PD3 -> PD2 -> PD1`) on repeated maps/unmaps in the same 512 MiB region.
    pd0_cache: [(u64, u64, u64); 64],
    /// Per-VAS CPU-side table tracking (`root != 0` active slots). Valid all-zero.
    vas_pages: crate::kernel_vec::KernelVec<VasPageList>,
    /// Which `init` of any GPU this allocator is (never 0): a table it handed out goes back only to it.
    pub generation: u32,
    /// Client-heap chunks lent for context buffers ([`SPILL_CHUNK`]). Valid all-zero.
    spill: [SpillChunk; SPILL_SLOTS],
    pub spill_used: u64,
    pub spill_peak: u64,
}

/// The last [`Ga10xMem::generation`] handed out.
static GENERATION: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// [`Ga10xMem::pt_window`]: the kernel-side area, or its top, through the BAR1 write-combined window, written without the
/// allocator. Valid until that allocator's [`Ga10xMem::fini`] unmaps it; a UVM page tree drops its copy before then,
/// under the UVM lock it writes under (`uvm_node::nv_rs_uvm_vid_area_lost`).
#[derive(Clone, Copy)]
pub(crate) struct PtWindow {
    pci: *mut c_void,
    floor: u64,
    top: u64,
}

impl PtWindow {
    #[inline]
    fn check_range(&self, fb: u64, count: u32) -> Option<u64> {
        let bytes = u64::from(count).checked_mul(8)?;
        if (fb & 7) != 0 || fb < self.floor || !fb.checked_add(bytes).is_some_and(|e| e <= self.top)
        {
            return None;
        }
        Some(fb - self.floor)
    }

    /// One 8-byte entry at FB address `fb`; false: not written (`fb` unaligned or outside the area, or the write
    /// failed).
    pub fn wr64(&self, fb: u64, v: u64) -> bool {
        let Some(rel) = self.check_range(fb, 1) else {
            return false;
        };
        // SAFETY: `self.pci` is a live `nv_rs_pci` handle whose BAR1 WC window stays mapped until
        // `Ga10xMem::fini` drops all `PtWindow` copies under the UVM lock; `check_range` verified
        // `rel` is 8-byte aligned and `[rel, rel + 8)` lies within `[0, top - floor)`.
        unsafe { nv_rs_pci_bar1_wc_write64(self.pci, rel, v) == 0 }
    }

    /// Contiguous 64-bit non-tearing PTE writes starting at `fb` with a single trailing WC flush.
    #[cfg(not(test))]
    pub fn wr64_batch(&self, fb: u64, vals: &[u64]) -> bool {
        if vals.is_empty() {
            return true;
        }
        let Ok(count) = u32::try_from(vals.len()) else {
            return false;
        };
        let Some(rel) = self.check_range(fb, count) else {
            return false;
        };
        // SAFETY: `self.pci` is a live `nv_rs_pci` handle whose BAR1 WC window stays mapped until
        // `Ga10xMem::fini` drops all `PtWindow` copies under the UVM lock; `check_range` verified
        // `rel` is 8-byte aligned and `[rel, rel + count * 8)` lies within `[0, top - floor)`;
        // `vals` is a valid aligned slice of `count` `u64`s readable for the synchronous C call.
        unsafe { nv_rs_pci_bar1_wc_write64_batch(self.pci, rel, vals.as_ptr(), count) == 0 }
    }

    /// Contiguous 64-bit non-tearing PTE clears starting at `fb` with a single trailing WC flush.
    #[cfg(not(test))]
    pub fn zero64_batch(&self, fb: u64, count: u32) -> bool {
        if count == 0 {
            return true;
        }
        let Some(rel) = self.check_range(fb, count) else {
            return false;
        };
        // SAFETY: `self.pci` is a live `nv_rs_pci` handle whose BAR1 WC window stays mapped until
        // `Ga10xMem::fini` drops all `PtWindow` copies under the UVM lock; `check_range` verified
        // `rel` is 8-byte aligned and `[rel, rel + count * 8)` lies within `[0, top - floor)`.
        unsafe { nv_rs_pci_bar1_wc_zero64_batch(self.pci, rel, count) == 0 }
    }

    /// One 8-byte entry at FB address `fb`, through the same BAR1 window as [`Self::wr64`]. `None`: `fb` is
    /// unaligned or outside the area, or the read failed. A failed read is not a zero entry.
    #[cfg(not(test))]
    pub fn rd64(&self, fb: u64) -> Option<u64> {
        let rel = self.check_range(fb, 1)?;
        let mut v = 0u64;
        // SAFETY: `self.pci` is a live `nv_rs_pci` handle whose BAR1 WC window stays mapped until
        // `Ga10xMem::fini` drops all `PtWindow` copies under the UVM lock; `check_range` verified
        // `rel` is 8-byte aligned and `[rel, rel + 8)` lies within `[0, top - floor)`; `&mut v` is
        // a valid, uniquely borrowed `u64` out-parameter for the synchronous C call.
        if unsafe { nv_rs_pci_bar1_wc_read64(self.pci, rel, &mut v) } == 0 {
            Some(v)
        } else {
            None
        }
    }
}

/// The GPU behind `pci` is removed or its DMA was revoked (lost during a suspend, AER); null counts as removed.
///
/// # Safety
/// `pci` is null or a live PCI adapter handle.
pub(crate) unsafe fn pci_gone(pci: *mut c_void) -> bool {
    // SAFETY: the caller's contract; both accept null
    unsafe { nv_rs_pci_is_removed(pci) || crate::pci::nv_rs_pci_is_suspend_dma_revoked(pci) }
}

impl Ga10xMem {
    /// The stock CPU-RM's `HEAP_SIZE` (CUDA's total memory); 0 when no modeled region table is available.
    /// On the 580 Turing path the region table is not decoded: derive the total from the static-info heap
    /// range and the Turing reserved heap (`fb_heap_gmc::turing_total_from_usable`).
    pub fn pma_total(&self) -> u64 {
        let reserved = nv_rs_core::gpu::fb_heap_gmc::cpu_rm_reserved(self.has_display, self.v3);
        let pma = self
            .info
            .pma
            .total(self.access_map, reserved, self.pma_extra_context);
        if pma != 0 {
            return pma;
        }
        if self.turing_580_total && self.info.heap_limit >= self.info.heap_base {
            let usable = self.info.heap_limit - self.info.heap_base + 1;
            return nv_rs_core::gpu::fb_heap_gmc::turing_total_from_usable(
                usable,
                self.has_display,
            );
        }
        0
    }

    /// Shrinks the client heap to the stock CPU-RM's total when that is smaller (580 Turing): the stock reserved heap
    /// is not client memory, so `HEAP_FREE` and the allocator's capacity match stock instead of exceeding `HEAP_SIZE`.
    pub fn cap_client_to_stock_total(&mut self) {
        let total = self.pma_total();
        self.client_last = nv_rs_core::gpu::fb_heap_gmc::cap_client_extent(
            self.client_base,
            self.client_last,
            total,
        );
    }

    fn clear_vas_pages(&mut self) {
        for entry in self.vas_pages.iter_mut() {
            entry.clear_and_deactivate();
        }
        self.vas_pages.clear_and_free();
    }

    #[inline(never)]
    fn register_vas_pages(&mut self, root: u64, initial: &[u64]) -> Result<(), i32> {
        // Root 0 marks a free slot.
        if root == 0 || self.vas_pages.iter().any(|entry| entry.root == root) {
            return Err(EINVAL);
        }
        let mut pages = crate::kernel_vec::KernelVec::new();
        if !pages.reserve(initial.len()) {
            return Err(ENOMEM);
        }
        for &p in initial {
            if pages.push(p).is_none() {
                pages.clear_and_free();
                return Err(ENOMEM);
            }
        }
        for entry in self.vas_pages.iter_mut() {
            if entry.root == 0 {
                entry.root = root;
                entry.pages = pages;
                entry.detached = crate::kernel_vec::KernelVec::new();
                return Ok(());
            }
        }
        if !self.vas_pages.reserve_one() {
            pages.clear_and_free();
            return Err(ENOMEM);
        }
        if self
            .vas_pages
            .push(VasPageList {
                root,
                pages,
                detached: crate::kernel_vec::KernelVec::new(),
            })
            .is_none()
        {
            return Err(ENOMEM);
        }
        Ok(())
    }

    #[cfg(test)]
    fn test_configure_pool(
        &mut self,
        floor: u64,
        pages: usize,
        map: *mut u64,
        ram: *mut u8,
        reset_state: bool,
    ) {
        if reset_state {
            self.clear_vas_pages();
            self.pd0_cache = [(0, 0, 0); 64];
            self.int_used = 0;
            self.int_peak = 0;
            self.zero_fb = !ram.is_null();
            self.sys_cpu = ram;
            self.sys_bytes = if ram.is_null() {
                0
            } else {
                (pages as u64) * 0x1000
            };
        }
        self.int_floor = floor;
        self.int_top = floor + (pages as u64) * 0x1000;
        self.int_pages = pages;
        self.map = map;
    }

    #[cfg(test)]
    pub(crate) fn test_set_pool(&mut self, floor: u64, pages: usize, map: *mut u64) {
        self.test_configure_pool(floor, pages, map, core::ptr::null_mut(), map.is_null());
    }

    #[cfg(test)]
    pub(crate) fn test_set_ram_backing(
        &mut self,
        floor: u64,
        pages: usize,
        map: *mut u64,
        ram: *mut u8,
        v3: bool,
    ) {
        self.v3 = v3;
        self.test_configure_pool(floor, pages, map, ram, true);
    }

    /// A copy of the allocation bitmap. A test reads it through this, not through the buffer behind the pool's raw
    /// pointer.
    #[cfg(test)]
    pub(crate) fn test_pool_bitmap(&self) -> std::vec::Vec<u64> {
        // SAFETY: a test pool's map has a word per 64 pages and stays allocated until the pool is reset
        // (`test_configure_pool`).
        (0..self.int_pages / 64).map(|i| unsafe { *self.map.add(i) }).collect()
    }

    #[cfg(test)]
    pub(crate) fn test_vas_pages_len(&self) -> usize {
        self.vas_pages.len()
    }

    #[cfg(test)]
    pub(crate) fn test_register_vas_pages(&mut self, root: u64, pages: &[u64]) -> Result<(), i32> {
        self.register_vas_pages(root, pages)
    }

    #[cfg(test)]
    pub(crate) fn test_tracked_vas_count(&self) -> usize {
        self.vas_pages.iter().filter(|e| e.root != 0).count()
    }

    #[cfg(test)]
    pub(crate) fn test_detached_count(&self, root: u64) -> Option<usize> {
        self.vas_pages
            .iter()
            .find(|e| e.root == root)
            .map(|e| e.detached.len())
    }

    #[cfg(test)]
    pub(crate) fn test_vas_page_count(&self, root: u64) -> Option<usize> {
        self.vas_pages
            .iter()
            .find(|e| e.root == root)
            .map(|e| e.pages.len())
    }

    #[cfg(test)]
    pub(crate) fn test_vas_page_cap(&self, root: u64) -> Option<usize> {
        self.vas_pages
            .iter()
            .find(|e| e.root == root)
            .map(|e| e.pages.cap())
    }

    #[cfg(test)]
    pub(crate) fn test_find_pd0(&self, root: u64, va: u64) -> Option<u64> {
        self.find_pd0(root, va)
    }

    #[inline(never)]
    pub fn init(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        bar1_phys: u64,
        bar1_size: u64,
        v3: bool,
        pool: &PoolFootprint,
    ) -> Result<(), i32> {
        self.regs = Regs(pci);
        self.v3 = v3;
        self.has_display = pool.has_display;
        self.info = info;
        self.bar1_phys = bar1_phys;
        self.bar1_size = bar1_size;
        let (bar1_usable, bar1_pt_bytes) =
            fw::bar1_usable_and_pt_bytes(bar1_size, info.fb_length, v3).unwrap_or((0, 0));
        let limit_mb = crate::adapter_start::effective_vram_limit_mb(pci);
        let Some(plan) = fw::plan_internal_vram_split(fw::InternalVramSpec {
            heap_base: info.heap_base,
            heap_limit: info.heap_limit,
            bar1_usable,
            vram_limit_mb: limit_mb,
            gr_global_bytes: pool.gr_global_bytes,
            gr_global_max_align: pool.gr_global_max_align,
            gr_ctx_bytes: pool.gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: pool.has_display,
        }) else {
            return Err(ENOSPC);
        };
        self.int_pages = (plan.internal_bytes >> 12) as usize;
        self.int_floor = plan.int_floor;
        self.int_top = plan.int_top;
        self.client_base = plan.client_base;
        self.client_last = plan.client_last;
        self.vram_limit_bytes =
            nv_rs_core::mmu::vram::effective_vram_limit_bytes(info.fb_length, limit_mb);
        let p = crate::ga10x_gsp::alloc_zeroed(self.int_pages / 8).cast::<u64>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.map = p;
        self.generation = GENERATION.fetch_add(1, core::sync::atomic::Ordering::Relaxed).wrapping_add(1).max(1);
        Ok(())
    }

    /// Initializes `Ga10xMem` for an integrated `ZERO_FB` Blackwell SoC (`GB10B`/`GB20B`/`GB20C`,
    /// `fb_length == 0`) using a coherent system-memory pool from `sys` without touching BAR1.
    #[inline(never)]
    pub fn init_zero_fb(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        v3: bool,
        has_display: bool,
        sys: &mut crate::ga10x_objects::SysPool,
    ) -> Result<(), i32> {
        self.init_zero_fb_sized(pci, info, v3, has_display, sys, ZERO_FB_INTERNAL_POOL_BYTES)
    }

    #[inline(never)]
    pub(crate) fn init_zero_fb_sized(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        v3: bool,
        has_display: bool,
        sys: &mut crate::ga10x_objects::SysPool,
        pool_bytes: u64,
    ) -> Result<(), i32> {
        let aligned = fw::align_up(pool_bytes, 0x1000);
        if aligned < 0x1000 || (aligned & 0xfff) != 0 {
            return Err(EINVAL);
        }
        sys.alloc_dma_buf(&mut self.sys_pool, aligned)?;
        let (cpu_ptr, cpu_bytes) = match unsafe {
            sys.dma()
                .shared_cpu_ptr(&self.sys_pool.backing, &self.sys_pool.mapping)
        } {
            Ok(v) => v,
            Err(e) => {
                sys.free_dma_buf(&mut self.sys_pool);
                return Err(e.0);
            }
        };
        if (cpu_bytes as u64) < aligned {
            sys.free_dma_buf(&mut self.sys_pool);
            return Err(EIO);
        }
        let int_pages = (aligned >> 12) as usize;
        let map_bytes = int_pages.div_ceil(64) * 8;
        let p = crate::ga10x_gsp::alloc_zeroed(map_bytes).cast::<u64>();
        if p.is_null() {
            sys.free_dma_buf(&mut self.sys_pool);
            return Err(ENOMEM);
        }
        let floor = self.sys_pool.addr();
        let Some(top) = floor.checked_add(aligned) else {
            crate::ga10x_gsp::free(p.cast());
            sys.free_dma_buf(&mut self.sys_pool);
            return Err(EINVAL);
        };
        self.regs = Regs(pci);
        self.v3 = v3;
        self.zero_fb = true;
        self.has_display = has_display;
        self.info = info;
        self.bar1_phys = 0;
        self.bar1_size = 0;
        self.bar1_mapped = 0;
        self.bar1_doorbell = 0;
        self.pt_wc = false;
        self.int_pages = int_pages;
        self.int_floor = floor;
        self.int_top = top;
        // Inclusive empty range (`client_base > client_last`): FB-info reports 0 bytes,
        // `start_client_heap_scrub` skips cleanly, and VRAM-only modeset allocations fail `-ENOMEM`.
        self.client_base = 1;
        self.client_last = 0;
        self.vram_limit_bytes = 0;
        self.sys_cpu = cpu_ptr;
        self.sys_bytes = cpu_bytes as u64;
        self.map = p;
        self.generation = GENERATION
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        Ok(())
    }

    /// Releases the coherent `ZERO_FB` internal pool after `gsp.fini()` confirms GSP-RM and
    /// falcons have stopped (matching `CeScrubber::free_ring_after_gsp_stop`).
    #[inline(never)]
    pub fn free_sys_pool_after_gsp_stop(&mut self, sys: &mut crate::ga10x_objects::SysPool) {
        self.sys_cpu = core::ptr::null_mut();
        self.sys_bytes = 0;
        if self.sys_pool.live {
            sys.free_dma_buf(&mut self.sys_pool);
        }
    }

    pub fn fini(&mut self) {
        self.clear_vas_pages();
        for entry in &mut self.pd0_cache {
            *entry = core::hint::black_box((0, 0, 0));
        }
        self.sys_cpu = core::ptr::null_mut();
        self.sys_bytes = 0;
        if self.pt_wc {
            unsafe { nv_rs_pci_bar1_wc_unmap(self.regs.0) };
            self.pt_wc = false;
        }
        if !self.map.is_null() {
            crate::ga10x_gsp::note(
                self.regs.0,
                b"kernel-side video memory: peak, in use at teardown, reserved\0",
                self.int_peak,
                self.int_used,
                (self.int_pages as u64) << 12,
                0,
            );
            if self.spill_peak != 0 {
                crate::ga10x_gsp::note(
                    self.regs.0,
                    b"kernel-side video memory lent by the client heap: peak, in use at teardown\0",
                    self.spill_peak,
                    self.spill_used,
                    0,
                    0,
                );
            }
            // The lender takes the chunks back once GSP-RM has stopped (`rmapi_node::on_ga10x_dma_quiesced`)
            // or with the GPU; nothing here uses them again.
            for c in &mut self.spill {
                c.used = 0;
                clear_words(&mut c.map);
            }
            self.spill_used = 0;
            crate::ga10x_gsp::free(self.map.cast());
            self.map = core::ptr::null_mut();
        }
    }

    #[inline(always)]
    fn sys_pool_ptr(&self, addr: u64, bytes: u64) -> Option<*mut u8> {
        if !self.zero_fb || self.sys_cpu.is_null() || addr < self.int_floor {
            return None;
        }
        let rel = addr - self.int_floor;
        let end = rel.checked_add(bytes)?;
        if end <= self.sys_bytes && addr.checked_add(bytes).is_some_and(|e| e <= self.int_top) {
            Some(unsafe { self.sys_cpu.add(rel as usize) })
        } else {
            None
        }
    }

    #[inline(always)]
    fn pt_wc_off(&self, fb: u64, bytes: u64) -> Option<u64> {
        if self.pt_wc
            && fb >= self.pt_wc_floor
            && fb.checked_add(bytes).is_some_and(|end| end <= self.int_top)
        {
            Some(fb - self.pt_wc_floor)
        } else {
            None
        }
    }

    // ---- video memory through the BAR0 window ----

    /// Points the 1 MiB window at `fb` (64 KiB steps), propagating BAR0 access errors; returns the BAR0 offset of `fb`.
    fn try_window(&self, fb: u64) -> Result<u32, i32> {
        self.pramin_used.set(true);
        let want = (fb >> 16) as u32; // TARGET (25:24) 0: video memory
        let reg = if self.v3 {
            XAL_EP_BAR0_WINDOW
        } else {
            PBUS_BAR0_WINDOW
        };
        if self.regs.try_rd(reg)? != want {
            self.regs.try_wr(reg, want)?;
            let _ = self.regs.try_rd(reg)?;
        }
        Ok(PRAMIN + (fb & 0xffff) as u32)
    }

    /// Points the 1 MiB window at `fb` (64 KiB steps); returns the BAR0 offset of `fb`.
    fn window(&self, fb: u64) -> u32 {
        self.try_window(fb)
            .unwrap_or(PRAMIN + (fb & 0xffff) as u32)
    }

    pub fn rd32(&self, fb: u64) -> u32 {
        if self.zero_fb {
            return self
                .sys_pool_ptr(fb, 4)
                .filter(|_| (fb & 3) == 0)
                .map_or(0, |p| unsafe { core::ptr::read_volatile(p.cast::<u32>()) });
        }
        let a = self.window(fb);
        self.regs.rd(a)
    }

    pub fn try_rd32(&self, fb: u64) -> Result<u32, i32> {
        if self.zero_fb {
            if (fb & 3) != 0 {
                return Err(EINVAL);
            }
            let p = self.sys_pool_ptr(fb, 4).ok_or(EINVAL)?;
            return Ok(unsafe { core::ptr::read_volatile(p.cast::<u32>()) });
        }
        let a = self.try_window(fb)?;
        self.regs.try_rd(a)
    }

    pub fn wr32(&self, fb: u64, v: u32) {
        if self.zero_fb {
            if (fb & 3) == 0
                && let Some(p) = self.sys_pool_ptr(fb, 4)
            {
                unsafe { core::ptr::write_volatile(p.cast::<u32>(), v) };
            }
            return;
        }
        let a = self.window(fb);
        self.regs.wr(a, v);
    }

    pub fn try_wr32(&self, fb: u64, v: u32) -> Result<(), i32> {
        if self.zero_fb {
            if (fb & 3) != 0 {
                return Err(EINVAL);
            }
            let p = self.sys_pool_ptr(fb, 4).ok_or(EINVAL)?;
            unsafe { core::ptr::write_volatile(p.cast::<u32>(), v) };
            return Ok(());
        }
        let a = self.try_window(fb)?;
        self.regs.try_wr(a, v)
    }

    /// Writes `words` sequentially within a single 64 KiB BAR0 window (or via BAR1 WC / coherent sysmem pool).
    pub fn wr32_words(&self, fb: u64, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        if self.zero_fb {
            if (fb & 3) == 0
                && let Some(p) = self.sys_pool_ptr(fb, (words.len() as u64) * 4)
            {
                let dst = p.cast::<u32>();
                for (i, &w) in words.iter().enumerate() {
                    unsafe { core::ptr::write_volatile(dst.add(i), w) };
                }
            }
            return;
        }
        if let Some(rel) = self.pt_wc_off(fb, (words.len() as u64) * 4) {
            if unsafe {
                nv_rs_pci_bar1_wc_write_words(self.regs.0, rel, words.as_ptr(), words.len() as u32)
            } == 0
            {
                return;
            }
        }
        let a = self.window(fb);
        for (i, &w) in words.iter().enumerate() {
            self.regs.wr(a + (i as u32) * 4, w);
        }
    }

    /// Drains any posted BAR1 WC page-table writes (matching `kbusFlushSingle_GV100` BAR1 readback)
    /// or orders CPU stores to the coherent `ZERO_FB` system-memory pool before MMIO flushes.
    pub fn drain_bar1_wc(&self) {
        let _ = self.try_drain_bar1_wc();
    }

    /// [`Self::drain_bar1_wc`], failing when the BAR1 read could not be made (`nv_rs_pci_bar1_wc_read64`'s error, e.g.
    /// `-ENODEV` once the GPU is gone).
    pub fn try_drain_bar1_wc(&self) -> Result<(), i32> {
        if self.zero_fb {
            // Match the ARM64 DMA adapter's full-system mb() before MMIO.
            #[cfg(target_arch = "aarch64")]
            // SAFETY: DSB SY is a barrier with no operands or stack access.
            unsafe {
                core::arch::asm!("dsb sy", options(nostack, preserves_flags));
            }
            #[cfg(not(target_arch = "aarch64"))]
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            return Ok(());
        }
        if self.pt_wc {
            let mut dummy = 0u64;
            let rc = unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, 0, &mut dummy) };
            if rc != 0 {
                return Err(rc);
            }
        }
        Ok(())
    }

    /// Drains any posted BAR1 WC page-table writes and pulses the direct-MMIO sysmembar flush
    /// (`NV_XAL_EP_ZB_UFLUSH_FB_FLUSH` `0x10f800`/`0x10f804` for [`fw::SysmembarFlush::XalUflush`]
    /// or `NV_UFLUSH_FB_FLUSH` `0x70000` for [`fw::SysmembarFlush::LegacyUflush`]). Chips that
    /// require GSP control `0x2080_0a70` ([`fw::SysmembarFlush::GspControl`], GH100/GB100/GB102)
    /// must call [`crate::ga10x::Ga10x::fb_flush`] and fail closed here with `EOPNOTSUPP`.
    pub fn fb_flush(&self) -> Result<(), i32> {
        self.drain_bar1_wc();
        match self.flush_mode {
            fw::SysmembarFlush::XalUflush => {
                let start = self.regs.rd(fw::XAL_UFLUSH_FB_FLUSH);
                if fw::xal_fb_flush_wait(
                    start,
                    || self.regs.rd(fw::XAL_UFLUSH_FB_FLUSH_COMPLETED),
                    crate::ga10x_gsp::now_ns,
                    || crate::ga10x_gsp::busy_us(1),
                ) {
                    Ok(())
                } else {
                    Err(ETIMEDOUT)
                }
            }
            fw::SysmembarFlush::LegacyUflush => {
                self.regs.wr(fw::UFLUSH_FB_FLUSH, 1);
                fw::fb_flush_wait(
                    || self.regs.rd(fw::UFLUSH_FB_FLUSH),
                    crate::ga10x_gsp::now_ns,
                    || crate::ga10x_gsp::busy_us(1),
                )
            }
            fw::SysmembarFlush::GspControl => Err(-95), // -EOPNOTSUPP
        }
    }

    /// Makes the page-table writes made so far reach the GPU before a TLB invalidate, as stock
    /// `kbusFlush_HAL(BUS_FLUSH_VIDEO_MEMORY | BUS_FLUSH_SYSTEM_MEMORY)` does after a page-table update
    /// (`dmaUpdateVASpace_GF100`, `_gvaspaceInternalFree`): `kbusFlushSingle_GV100`, the same in 580.178.04 and
    /// 620.85.02 on every chip from Turing on but Tegra, is a full fence and one read through the aperture the writes
    /// went through (`MEM_RD32(pReadToFlush)` through BAR2 there, `bReadCpuPointerToFlush`; the BAR1 window here), and a
    /// read of `NV_PRAMIN` for writes through the BAR0 window (`BUS_FLUSH_VIDEO_MEMORY_VIA_PRAMIN_WINDOW`). It writes no
    /// `NV_UFLUSH_FB_FLUSH`: stock does not for page tables, and each read over Thunderbolt costs about 3 us. Used on
    /// Turing, Ampere and Ada only ([`crate::ga10x::Ga10xGpu::flush_pt_writes`]).
    ///
    /// A read that fails (a removed GPU) fails the flush, and the `NV_PRAMIN` read stays owed to the next flush.
    pub fn flush_pt_writes(&self) -> Result<(), i32> {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if self.pramin_used.get() {
            self.regs.try_rd(PRAMIN)?;
            self.pramin_used.set(false);
        }
        self.try_drain_bar1_wc()
    }

    pub fn rd64(&self, fb: u64) -> u64 {
        #[cfg(test)]
        TEST_RD64_CALLS.with(|c| c.set(c.get().saturating_add(1)));
        if self.zero_fb {
            if let Some(p) = self.sys_pool_ptr(fb, 8) {
                if (fb & 7) == 0 {
                    return unsafe { core::ptr::read_volatile(p.cast::<u64>()) };
                } else if (fb & 3) == 0 {
                    let lo = unsafe { core::ptr::read_volatile(p.cast::<u32>()) };
                    let hi = unsafe { core::ptr::read_volatile(p.cast::<u32>().add(1)) };
                    return u64::from(lo) | (u64::from(hi) << 32);
                }
            }
            return 0;
        }
        if (fb & 7) == 0 {
            if let Some(rel) = self.pt_wc_off(fb, 8) {
                let mut v = 0u64;
                if unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, rel, &mut v) } == 0 {
                    return v;
                }
            }
        }
        let a = self.window(fb);
        u64::from(self.regs.rd(a)) | u64::from(self.regs.rd(a + 4)) << 32
    }

    /// The BAR1 write-combined window over `[pt_wc_floor, int_top)`; `None`: the area has none.
    pub fn pt_window(&self) -> Option<PtWindow> {
        self.pt_wc.then_some(PtWindow {
            pci: self.regs.0,
            floor: self.pt_wc_floor,
            top: self.int_top,
        })
    }

    /// `out.len()` consecutive words from `fb`. When the BAR1 window holds them and they fill at least one 64-byte
    /// line they come in one copy, which costs about one uncached read per line instead of one per word (#2506);
    /// otherwise each is a [`Self::rd64`].
    /// Every word of `out` is written when it returns.
    fn rd64_block(&self, fb: u64, out: &mut [core::mem::MaybeUninit<u64>]) {
        let count = u32::try_from(out.len()).unwrap_or(0);
        if !self.zero_fb
            && count >= 8
            && (fb & 7) == 0
            && let Some(rel) = self.pt_wc_off(fb, u64::from(count) * 8)
            // SAFETY: `regs.0` is the live PCI adapter handle whose BAR1 WC window is mapped while `pt_wc` holds
            // (`pt_wc_off` checked it and that `[rel, rel + count * 8)` lies in the window); `out` is a valid,
            // uniquely borrowed buffer of `count` words (`MaybeUninit<u64>` has `u64`'s layout), which the call
            // writes in full when it returns 0.
            && unsafe { nv_rs_pci_bar1_wc_read_block(self.regs.0, rel, out.as_mut_ptr().cast(), count) } == 0
        {
            return;
        }
        for (i, o) in out.iter_mut().enumerate() {
            o.write(self.rd64(fb + (i as u64) * 8));
        }
    }

    pub fn wr64(&self, fb: u64, v: u64) {
        if self.zero_fb {
            if let Some(p) = self.sys_pool_ptr(fb, 8) {
                if (fb & 7) == 0 {
                    unsafe { core::ptr::write_volatile(p.cast::<u64>(), v) };
                } else if (fb & 3) == 0 {
                    unsafe {
                        core::ptr::write_volatile(p.cast::<u32>(), v as u32);
                        core::ptr::write_volatile(p.cast::<u32>().add(1), (v >> 32) as u32);
                    }
                }
            }
            return;
        }
        if self.pt_window().is_some_and(|w| w.wr64(fb, v)) {
            return;
        }
        let a = self.window(fb);
        self.regs.wr(a, v as u32);
        self.regs.wr(a + 4, (v >> 32) as u32);
    }

    /// True when the GPU's PCI lease is live and neither removed nor suspend-DMA-revoked,
    /// so BAR1/BAR0 page-table updates and TLB invalidations are safe to issue.
    pub fn bar1_hw_live(&self) -> bool {
        !self.regs.0.is_null() && !self.hw_gone()
    }

    /// The GPU is removed or its DMA was revoked (lost during a suspend, AER): no register or video memory access.
    pub fn hw_gone(&self) -> bool {
        // SAFETY: a non-null `self.regs.0` points to the live PCI adapter lease.
        !self.regs.0.is_null() && unsafe { pci_gone(self.regs.0) }
    }

    /// Checked 64-bit VRAM page-table read using `pt_wc` when mapped, else BAR0/PRAMIN;
    /// fails closed on PCI errors or half-all-ones (`0xffff_ffff`) bus-loss reads.
    pub fn try_rd64(&self, fb: u64) -> Result<u64, nv_rs_abi::NvStatus> {
        use nv_rs_core::rmapi::status;
        if (fb & 7) == 0
            && let Some(rel) = self.pt_wc_off(fb, 8)
        {
            let mut v = 0u64;
            // SAFETY: `rel` is 8-byte aligned and validated within the mapped BAR1 WC PT window by `pt_wc_off`.
            if unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, rel, &mut v) } != 0 {
                return Err(status::INVALID_STATE);
            }
            if (v as u32) == u32::MAX || ((v >> 32) as u32) == u32::MAX {
                return Err(status::INVALID_STATE);
            }
            return Ok(v);
        }
        let a = self.try_window(fb).map_err(|_| status::INVALID_STATE)?;
        let lo = self.regs.try_rd(a).map_err(|_| status::INVALID_STATE)?;
        let hi = self.regs.try_rd(a + 4).map_err(|_| status::INVALID_STATE)?;
        if lo == u32::MAX || hi == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    /// Checked 64-bit VRAM page-table write using single-store `pt_wc` when mapped, else
    /// BAR0/PRAMIN; returns `(status, may_have_stored)` on failure.
    pub fn try_wr64(&self, fb: u64, value: u64) -> Result<(), (nv_rs_abi::NvStatus, bool)> {
        use nv_rs_core::rmapi::status;
        if (fb & 7) == 0
            && let Some(rel) = self.pt_wc_off(fb, 8)
        {
            // SAFETY: `rel` is 8-byte aligned and validated within the mapped BAR1 WC PT window by `pt_wc_off`.
            return if unsafe { nv_rs_pci_bar1_wc_write64(self.regs.0, rel, value) } == 0 {
                Ok(())
            } else {
                Err((status::INVALID_STATE, false))
            };
        }
        let a = self
            .try_window(fb)
            .map_err(|_| (status::INVALID_STATE, false))?;
        self.regs
            .try_wr(a, value as u32)
            .map_err(|_| (status::INVALID_STATE, true))?;
        self.regs
            .try_wr(a + 4, (value >> 32) as u32)
            .map_err(|_| (status::INVALID_STATE, true))?;
        Ok(())
    }

    /// `bytes` (4-byte multiple) of `v` from `fb`.
    #[inline(never)]
    pub fn fill(&self, mut fb: u64, v: u32, mut bytes: u64) -> Result<(), i32> {
        if (fb & 3) != 0 || (bytes & 3) != 0 {
            return Err(EINVAL);
        }
        let end = fb.checked_add(bytes).ok_or(EINVAL)?;
        if self.zero_fb {
            if bytes == 0 {
                return Ok(());
            }
            let p = self.sys_pool_ptr(fb, bytes).ok_or(EINVAL)?;
            let dst = p.cast::<u32>();
            let count = (bytes / 4) as usize;
            for i in 0..count {
                unsafe { core::ptr::write_volatile(dst.add(i), v) };
            }
            return Ok(());
        }
        if bytes > 0 && ((end - 1) >> 16) > 0x00ff_ffff {
            return Err(EINVAL);
        }
        if bytes > 0 && bytes <= u64::from(u32::MAX) * 4 {
            if let Some(rel) = self.pt_wc_off(fb, bytes) {
                if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, v, (bytes / 4) as u32) } == 0
                {
                    return Ok(());
                }
            }
        }
        while bytes > 0 {
            let a = self.window(fb);
            let n = bytes.min(0x10_0000 - (fb & 0xffff));
            let rc =
                unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), v, (n / 4) as u32) };
            if rc != 0 {
                return Err(rc);
            }
            fb += n;
            bytes -= n;
        }
        Ok(())
    }

    #[inline(never)]
    fn write_vram_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u64,
    ) -> Result<(), i32> {
        if count == 0 {
            return Ok(());
        }
        let dst = pt + start_idx * 8;
        if self.zero_fb {
            if (dst & 7) != 0 {
                return Err(EINVAL);
            }
            let p = self.sys_pool_ptr(dst, count * 8).ok_or(EINVAL)?;
            let out = p.cast::<u64>();
            for i in 0..count {
                let pa = phys_start.wrapping_add(i.wrapping_mul(step_bytes));
                unsafe { core::ptr::write_volatile(out.add(i as usize), (pa >> 4) | flags) };
            }
            return Ok(());
        }
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                nv_rs_pci_bar1_wc_write_vram_ptes(
                    self.regs.0,
                    rel,
                    phys_start,
                    step_bytes,
                    flags,
                    count as u32,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            nv_rs_ga10x_bar0_write_vram_ptes(
                self.regs.0,
                a,
                phys_start,
                step_bytes,
                flags,
                count as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn write_sysmem_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        dmas: &[u64],
        flags: u64,
    ) -> Result<(), i32> {
        let count = dmas.len() as u64;
        if count == 0 {
            return Ok(());
        }
        let dst = pt + start_idx * 8;
        if self.zero_fb {
            if (dst & 7) != 0 {
                return Err(EINVAL);
            }
            let p = self.sys_pool_ptr(dst, count * 8).ok_or(EINVAL)?;
            let out = p.cast::<u64>();
            for (i, &dma) in dmas.iter().enumerate() {
                unsafe { core::ptr::write_volatile(out.add(i), (dma >> 4) | flags) };
            }
            return Ok(());
        }
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                nv_rs_pci_bar1_wc_write_sysmem_ptes(
                    self.regs.0,
                    rel,
                    dmas.as_ptr(),
                    flags,
                    count as u32,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            nv_rs_ga10x_bar0_write_sysmem_ptes(self.regs.0, a, dmas.as_ptr(), flags, count as u32)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn zero_ptes(&self, pt: u64, start_idx: u64, count: u64) {
        if count == 0 {
            return;
        }
        let dst = pt + start_idx * 8;
        if self.zero_fb {
            if (dst & 7) == 0
                && let Some(p) = self.sys_pool_ptr(dst, count * 8)
            {
                let out = p.cast::<u64>();
                for i in 0..count as usize {
                    unsafe { core::ptr::write_volatile(out.add(i), 0) };
                }
            }
            return;
        }
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, 0, (count as u32) * 2) } == 0 {
                return;
            }
        }
        let pt_bar0 = self.window(pt);
        let a = pt_bar0 + (start_idx as u32) * 8;
        let _ =
            unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), 0, (count as u32) * 2) };
    }

    // ---- kernel-side video memory: 4 KiB pages, first fit ----

    /// The address of the first page of the area in use at or after `from`.
    pub fn used_page_from(&self, from: u64) -> Option<u64> {
        if self.map.is_null() {
            return None;
        }
        let first = (from.max(self.int_floor) - self.int_floor).div_ceil(0x1000) as usize;
        (first..self.int_pages)
            .find(|&i| self.bit(i))
            .map(|i| self.int_floor + ((i as u64) << 12))
    }

    /// Writes one 4 KiB page through the BAR0 window, which works without anything in video memory. [`Self::wr32_words`]
    /// may go through BAR1, whose page tables are in this area.
    pub fn window_write_page(&self, fb: u64, words: &[u32]) -> Result<(), i32> {
        let a = self.try_window(fb)?;
        for (i, &w) in words.iter().enumerate() {
            self.regs.try_wr(a + (i as u32) * 4, w)?;
        }
        Ok(())
    }

    pub fn window_read_page(&self, fb: u64, words: &mut [u32]) -> Result<(), i32> {
        let a = self.try_window(fb)?;
        for (i, w) in words.iter_mut().enumerate() {
            *w = self.regs.try_rd(a + (i as u32) * 4)?;
        }
        Ok(())
    }

    fn bit(&self, i: usize) -> bool {
        unsafe { *self.map.add(i / 64) >> (i % 64) & 1 != 0 }
    }

    fn set_bits(&mut self, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            let w = unsafe { &mut *self.map.add(i / 64) };
            if on {
                *w |= 1 << (i % 64);
            } else {
                *w &= !(1 << (i % 64));
            }
        }
    }

    /// `size` bytes at an address aligned to `align` (a power of two), zeroed; `None` when the area is full.
    #[inline(never)]
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, false, true, true)
    }

    /// A context buffer: from a lent client-heap chunk ([`Self::spill_add`]) when one has room, else from the area,
    /// but while chunks are lent only above [`Self::ctx_headroom`]: page tables, instance blocks and USERD can go
    /// nowhere else, and context buffers that filled the area failed them (#2489). Not zeroed: the caller zeroes it
    /// faster itself (`ga10x_objects::alloc_ctx_zeroed`, through the CE scrubber). Free it with [`Self::free`].
    #[inline(never)]
    pub fn alloc_ctx(&mut self, size: u64, align: u64) -> Option<u64> {
        if let Some(pa) = self.spill_alloc(size, align) {
            return Some(pa);
        }
        let bytes = fw::align_up(size.min(1 << 40), 0x1000);
        if !self.any_lent() || self.int_free() >= bytes.saturating_add(self.ctx_headroom()) {
            if let Some(pa) = self.alloc_inner(size, align, false, false, false) {
                return Some(pa);
            }
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"kernel-side video memory full (in use, wanted, lent in use, chunks lent)\0",
            self.int_used,
            size,
            self.spill_used,
            self.spill.iter().filter(|c| c.base != 0).count() as u64,
        );
        None
    }

    /// Room the area keeps for what only it can hold while context buffers have lent chunks to go to: an eighth.
    pub fn ctx_headroom(&self) -> u64 {
        ((self.int_pages as u64) << 12) / 8
    }

    pub fn any_lent(&self) -> bool {
        self.spill.iter().any(|c| c.base != 0)
    }

    /// Like [`Self::alloc`], but places the allocation as high as possible in `[int_floor, int_top)`
    /// so permanent 4 KiB BAR1 identity tables do not occupy `int_floor + 0` and push a
    /// large-alignment GR global buffer (such as GB205's 50 MiB Attribute CB) to the next alignment
    /// boundary.
    #[inline(never)]
    fn alloc_top(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, true, true, true)
    }

    /// A zeroed 4 KiB page table inside [`Self::pt_window`], the highest free page; `None` when it is full.
    #[inline(never)]
    pub fn alloc_pt(&mut self) -> Option<u64> {
        if self.map.is_null() || !self.pt_wc {
            return None;
        }
        let first = ((self.pt_wc_floor - self.int_floor) >> 12) as usize;
        let mut end = self.int_pages;
        while end > first {
            // the pages of one bitmap word below `end`
            let base = ((end - 1) / 64 * 64).max(first);
            // SAFETY: `base < int_pages`, and `map` holds a bit for each of them.
            if unsafe { *self.map.add(base / 64) } != u64::MAX
                && let Some(i) = (base..end).rev().find(|&i| !self.bit(i))
            {
                self.set_bits(i, 1, true);
                self.int_used += 0x1000;
                self.int_peak = self.int_peak.max(self.int_used);
                let pa = self.int_floor + ((i as u64) << 12);
                if self.fill(pa, 0, 0x1000).is_err() {
                    self.free(pa, 0x1000);
                    return None;
                }
                return Some(pa);
            }
            end = base;
        }
        None
    }

    #[inline(never)]
    /// The first free run of `n` pages in the area whose address is a multiple of `step` pages.
    fn find_run(&self, n: usize, step: usize) -> Option<usize> {
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let mut i = r;
        while i + n <= self.int_pages {
            if step == 1 && (i & 63) == 0 && i + 64 <= self.int_pages {
                // SAFETY: `i + 64 <= int_pages`, so word `i / 64` lies inside the area's bitmap.
                let w = unsafe { *self.map.add(i / 64) };
                if w == u64::MAX {
                    i += 64;
                    continue;
                }
            }
            match (i..i + n).find(|&k| self.bit(k)) {
                None => return Some(i),
                Some(used) => {
                    // the first aligned index past the used page
                    let next = used + 1;
                    i = next + (r + step - next % step) % step;
                }
            }
        }
        None
    }

    fn alloc_inner(&mut self, size: u64, align: u64, top_down: bool, zero: bool, log_full: bool) -> Option<u64> {
        if self.map.is_null() || size == 0 {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        let step = (align.max(0x1000).next_power_of_two() >> 12) as usize;
        // the first page index whose address is aligned
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let found = if !top_down {
            self.find_run(n, step)
        } else if n <= self.int_pages && self.int_pages - n >= r {
            let max_start = self.int_pages - n;
            let mut i = max_start - (max_start - r) % step;
            let mut res = None;
            loop {
                match (i..i + n).rev().find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        if used < n {
                            break;
                        }
                        let cand = used - n;
                        if cand < r {
                            break;
                        }
                        i = cand - (cand - r) % step;
                    }
                }
            }
            res
        } else {
            None
        };
        if let Some(i) = found {
            self.set_bits(i, n, true);
            self.int_used += (n as u64) << 12;
            self.int_peak = self.int_peak.max(self.int_used);
            let pa = self.int_floor + ((i as u64) << 12);
            if zero && self.fill(pa, 0, (n as u64) << 12).is_err() {
                self.free(pa, size);
                return None;
            }
            return Some(pa);
        }
        if log_full {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side video memory full (in use, wanted)\0",
                self.int_used,
                size,
                0,
                0,
            );
        }
        None
    }

    /// Bytes of the area not in use (fragmentation aside).
    pub fn int_free(&self) -> u64 {
        ((self.int_pages as u64) << 12).saturating_sub(self.int_used)
    }

    /// Whether every buffer of `sizes` (4 KiB aligned, placed one after another, first fit) has room the way
    /// [`Self::alloc_ctx`] would place it: with `chunks` in a lent chunk first, and in the area while it keeps
    /// [`Self::ctx_headroom`] free. Free room alone does not say: a fragmented area with megabytes
    /// free can still have no run for one context buffer. The caller holds the lock; nothing is left marked.
    pub fn fits(&mut self, sizes: &[u64], chunks: bool) -> bool {
        const MAX: usize = 12;
        // where each placed buffer went: (chunk index or usize::MAX for the area, first page, pages)
        // written before read, so no zero fill (the kernel object may not call memset)
        let mut placed = [core::mem::MaybeUninit::<(usize, usize, usize)>::uninit(); MAX];
        let mut count = 0usize;
        let mut area_taken = 0u64;
        let mut ok = !self.map.is_null() && sizes.len() <= MAX;
        for &size in sizes.iter().take(MAX) {
            if !ok {
                break;
            }
            let n = (fw::align_up(size.min(1 << 40), 0x1000) >> 12) as usize;
            if n == 0 {
                continue;
            }
            // as `alloc_ctx`: a lent chunk first, then the area while it keeps its headroom
            let in_chunk = if chunks {
                (0..SPILL_SLOTS)
                    .filter(|&ci| self.spill[ci].base != 0)
                    .find_map(|ci| self.spill[ci].find_run(n, 1).map(|i| (ci, i)))
            } else {
                None
            };
            let bytes = (n as u64) << 12;
            let spot = in_chunk.or_else(|| {
                let room = self.int_free().saturating_sub(area_taken);
                (room >= bytes.saturating_add(self.ctx_headroom()))
                    .then(|| self.find_run(n, 1))
                    .flatten()
                    .map(|i| (usize::MAX, i))
            });
            match spot {
                Some((usize::MAX, i)) => {
                    self.set_bits(i, n, true);
                    area_taken += bytes;
                }
                Some((ci, i)) => self.spill[ci].mark(i, n, true),
                None => {
                    ok = false;
                    continue;
                }
            }
            placed[count].write((spot.map_or(0, |s| s.0), spot.map_or(0, |s| s.1), n));
            count += 1;
        }
        for p in placed[..count].iter() {
            // SAFETY: entries below `count` were written above.
            let (where_, i, n) = unsafe { p.assume_init() };
            if where_ == usize::MAX {
                self.set_bits(i, n, false);
            } else {
                self.spill[where_].mark(i, n, false);
            }
        }
        ok
    }

    /// Whether to lend another chunk before an allocation that may take buffers of `sizes`: they would not all
    /// fit in the area and the chunks already lent, and a slot is free.
    pub fn spill_wanted(&mut self, sizes: &[u64]) -> bool {
        let lent = self.spill.iter().filter(|c| c.base != 0).count();
        !self.map.is_null() && !self.zero_fb && lent < SPILL_SLOTS && !self.fits(sizes, true)
    }

    /// Takes a [`SPILL_CHUNK`] of video memory at `base` (2 MiB aligned, outside the area); false: no free slot
    /// or a bad base, and the caller keeps it.
    pub fn spill_add(&mut self, base: u64, token: u64) -> bool {
        let bad = base == 0
            || base & 0x1f_ffff != 0
            || base.checked_add(SPILL_CHUNK).is_none_or(|end| end > self.int_floor && base < self.int_top);
        let Some(slot) = self.spill.iter_mut().find(|c| c.base == 0).filter(|_| !bad) else {
            return false;
        };
        slot.base = base;
        slot.token = token;
        slot.used = 0;
        clear_words(&mut slot.map);
        true
    }

    /// An empty lent chunk to give back (its token) once the area alone, keeping its headroom, has room for every
    /// buffer of `keep_fitting`.
    pub fn spill_take_empty(&mut self, keep_fitting: &[u64]) -> Option<u64> {
        if !self.spill.iter().any(|c| c.base != 0 && c.used == 0) || !self.fits(keep_fitting, false) {
            return None;
        }
        let slot = self.spill.iter_mut().find(|c| c.base != 0 && c.used == 0)?;
        let token = slot.token;
        slot.base = 0;
        slot.token = 0;
        Some(token)
    }

    /// Every lent chunk's token, in use or not, emptying the slots: at teardown, when the lender takes back all
    /// of this GPU's chunks at once.
    #[cfg(test)]
    pub fn spill_take_all(&mut self) -> [u64; SPILL_SLOTS] {
        let mut out = [0u64; SPILL_SLOTS];
        for (o, c) in out.iter_mut().zip(self.spill.iter_mut()) {
            if c.base != 0 {
                *o = c.token;
                c.base = 0;
                c.token = 0;
                c.used = 0;
            }
        }
        self.spill_used = 0;
        out
    }

    #[inline(never)]
    fn spill_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || size > SPILL_CHUNK {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        // chunk bases are 2 MiB aligned, so any alignment up to that is an index step
        let step = (align.max(0x1000).next_power_of_two().min(0x20_0000) >> 12) as usize;
        for ci in 0..SPILL_SLOTS {
            if self.spill[ci].base == 0 || SPILL_CHUNK - self.spill[ci].used < (n as u64) << 12 {
                continue;
            }
            let Some(i) = self.spill[ci].find_run(n, step) else { continue };
            let c = &mut self.spill[ci];
            c.mark(i, n, true);
            c.used += (n as u64) << 12;
            let pa = c.base + ((i as u64) << 12);
            self.spill_used += (n as u64) << 12;
            self.spill_peak = self.spill_peak.max(self.spill_used);
            return Some(pa);
        }
        None
    }

    /// Returns pages of a lent chunk; false: `pa` is in none.
    fn spill_free(&mut self, pa: u64, size: u64) -> bool {
        let Some(ci) = self
            .spill
            .iter()
            .position(|c| c.base != 0 && pa >= c.base && pa - c.base < SPILL_CHUNK)
        else {
            return false;
        };
        let c = &mut self.spill[ci];
        let start = ((pa - c.base) >> 12) as usize;
        let n = (size >> 12) as usize;
        if pa & 0xfff != 0
            || start + n > SPILL_PAGES
            || (start..start + n).any(|k| c.map[k / 64] >> (k % 64) & 1 == 0)
        {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of lent pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return true;
        }
        for k in start..start + n {
            c.map[k / 64] &= !(1 << (k % 64));
        }
        c.used -= size;
        self.spill_used -= size;
        true
    }

    /// After channel retirement, a new owner may immediately zero the same
    /// pages via the CPU. A sysmembar alone does not evict GPU L2 lines.
    /// Keep the bitmap reservations until GSP stop if eviction fails.
    #[inline(never)]
    pub fn retire_channel_pages(&mut self, ranges: &[(u64, u64)]) {
        if self.zero_fb && ranges.iter().any(|&(pa, len)| pa != 0 && len != 0) {
            self.drain_bar1_wc();
            if self.flush_mode != fw::SysmembarFlush::XalUflush
                || !evict_sysmem_l2(|reg| self.regs.rd(reg))
            {
                crate::ga10x_gsp::error(
                    self.regs.0,
                    b"ZERO_FB: L2 eviction failed, retaining channel pages until stop\0",
                    0, 0, 0, 0,
                );
                return;
            }
        }
        for &(pa, len) in ranges {
            self.free(pa, len);
        }
    }

    /// Returns pages to the area; a range outside it or with free pages in it is refused (logged).
    #[inline(never)]
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || self.map.is_null() {
            return;
        }
        let size = fw::align_up(size, 0x1000);
        if (pa < self.int_floor || pa >= self.int_top) && self.spill_free(pa, size) {
            return;
        }
        if pa < self.int_floor || pa + size > self.int_top || pa & 0xfff != 0 {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free outside the area (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        let start = ((pa - self.int_floor) >> 12) as usize;
        let n = (size >> 12) as usize;
        if (start..start + n).any(|k| !self.bit(k)) {
            #[cfg(test)]
            TEST_DOUBLE_FREE_CALLS.with(|c| c.set(c.get().saturating_add(1)));
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        self.set_bits(start, n, false);
        self.int_used -= size;
        #[cfg(test)]
        TEST_FREE_CALLS.with(|c| c.set(c.get().saturating_add(n as u64)));
    }

    // ---- TLB ----

    fn invalidate_wait(&self) -> Result<(), i32> {
        if crate::ga10x_gsp::poll_busy(200_000, || {
            self.regs.rd(fw::VF_MMU_INVALIDATE) & (1 << 31) == 0
        }) {
            Ok(())
        } else {
            Err(ETIMEDOUT)
        }
    }

    /// `f`, one command sequence on the VF invalidate registers, with no other issuer on the host interleaving it
    /// (`nv_rs_pci_mmu_invalidate_lock`): CPU-RM serializes `kgmmuCommitTlbInvalidate` under its GPU lock, and
    /// nvidia_rs's HMM invalidation callback issues one without the RM API lock. The host lock is a mutex (not an
    /// IRQ-saving spinlock) so the up-to-200-ms busy poll does not keep local interrupts masked; every caller is in
    /// process context.
    fn invalidate_locked<T>(&self, f: impl FnOnce() -> T) -> T {
        // SAFETY: `self.regs.0` is this GPU's PCI adapter (or null in a host fixture, where the stub takes nothing);
        // the lock sleeps if contended, which the callers' process context allows.
        unsafe { nv_rs_pci_mmu_invalidate_lock(self.regs.0) };
        let result = f();
        // SAFETY: the same adapter the lock was taken on.
        unsafe { nv_rs_pci_mmu_invalidate_unlock(self.regs.0) };
        result
    }

    /// TLB invalidate of `pdb` (0 = every PDB), with the Turing membar WAR (stock divergence SD-24).
    #[inline(never)]
    pub fn tlb_invalidate(&self, pdb: u64) -> Result<(), i32> {
        let war = self.membar_war;
        let command = if pdb == 0 {
            VfTlbInvalidate::AllPdbs(war)
        } else if self.zero_fb {
            VfTlbInvalidate::SysmemPdb(pdb)
        } else {
            VfTlbInvalidate::VideoPdb(pdb, war)
        };
        self.invalidate_locked(|| {
            command.issue(
                || self.invalidate_wait(),
                |reg, value| self.regs.wr(reg, value),
            )
        })
    }

    // ---- page-table entries ----

    /// A directory entry to a table in video memory (or coherent sysmem on `ZERO_FB`).
    fn pde(&self, pa: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((pa, !self.zero_fb)), false)
        } else {
            pde_vid(pa)
        }
    }

    /// The table a directory entry points to; `None` for a PTE or an entry without one.
    pub fn pde_target(&self, e: u64) -> Option<u64> {
        if self.v3 {
            mmu_v3::pde_child(e)
        } else if e & 1 != 0 || (e >> 1) & 3 == 0 {
            None
        } else {
            Some(((e >> 8) & ((1 << 46) - 1)) << 12)
        }
    }

    fn pte(&self, pa: u64, sys: bool, kind: u8, priv_only: bool, read_only: bool) -> u64 {
        if self.v3 {
            return mmu_v3::make_rm_pte(pa, sys, kind, priv_only, read_only);
        }
        // valid, aperture 0 video / 2 coherent system (+ VOL), PRIVILEGE (5), READ_ONLY (6), address 53:8, kind 63:56
        (pa >> 4)
            | 1
            | if sys { (2 << 1) | (1 << 3) } else { 0 }
            | if priv_only { 1 << 5 } else { 0 }
            | if read_only { 1 << 6 } else { 0 }
            | (u64::from(kind) << 56)
    }

    /// `va`'s entry in each directory from the root down, as byte offsets: the last one is the small-page half of its
    /// PD0 entry. Version 2: PD3 (4 x 8 B, VA 48:47), PD2 (512 x 8 B, 46:38), PD1 (37:29), PD0 (256 x 16 B, 28:21).
    /// Version 3: PD4 (2 x 8 B, VA 56) above, and PD3 is a full table (55:47).
    fn dirs(&self, va: u64) -> ([u64; 5], usize) {
        let [_, _, pd2, pd1, pd0] = fw::v3_dirs(va);
        if self.v3 {
            (fw::v3_dirs(va), 5)
        } else {
            ([((va >> 47) & 3) * 8, pd2, pd1, pd0, 0], 4)
        }
    }
}

// ---- BAR1 ----

/// Maps video memory 1:1 into BAR1 under GSP-RM's BAR1 root (2 MiB pages), then checks a word both ways.
/// On non-ReBAR MMU v2 GPUs (`fw::plan_gsp_dynamic_bar1`), keeps `[0, static_end)` permanently 1:1
/// (covering GSP-RM reserved low VRAM, `pt_wc`, and a static client prefix) and activates `dyn_bar1`
/// over `[static_end, vram - 4 KiB)` to map arbitrary physical VRAM addresses across the full VRAM heap.
/// When BAR1 stops below the client heap (`client_base >= vram`) the static prefix holds only the
/// minimum 2 MiB and there is no static client page: the root switch is then verified by the dynamic
/// BAR1 round-trip check (`bar1_dyn_check`) inside `activate_dynamic_bar1`, and a failed activation
/// fails this open instead of continuing without a client mapping.
/// The extent is published (`bar1_mapped`) only once the invalidate and the check succeeded; on any failure
/// the tables go back (and dynamic BAR1 falls back cleanly to static 1:1 if its probe fails).
#[inline(never)]
pub(crate) fn bar1_identity(g: &mut Ga10xGpu) -> Result<(), i32> {
    let kind = fw::Bar1Invalidate::from_boot(g.boot_id());
    g.mem.bar1_invalidate = kind;
    g.mem.membar_war = kind.membar_war();
    // The last 2 MiB go to the doorbell in version 3 (`kfifoConstructUsermodeMemdescs_GH100`): `vram` is what is left.
    let doorbell_bytes = if g.mem.v3 { fw::BAR1_DOORBELL_SLOT } else { 0 };
    let Some((len, n_pd0, vram)) =
        fw::bar1_identity_extent(g.mem.bar1_size, g.mem.info.fb_length)
            .and_then(|(len, n)| Some((len, n, len.checked_sub(doorbell_bytes)?)))
            .filter(|e| e.2 != 0)
    else {
        crate::ga10x_gsp::error(
            g.mem.regs.0,
            b"BAR1 window: no usable extent (BAR1 bytes, video memory bytes)\0",
            g.mem.bar1_size,
            g.mem.info.fb_length,
            0,
            0,
        );
        return Err(EINVAL);
    };
    let root = g.mem.info.bar1_pde;
    let old = g.mem.rd64(root);
    if !kind.root_entry_readable(old) {
        crate::ga10x_gsp::error(
            g.mem.regs.0,
            b"BAR1 root: unreadable entry (root, entry)\0",
            root,
            old,
            0,
            0,
        );
        return Err(EIO);
    }
    let dyn_plan = fw::plan_gsp_dynamic_bar1(
        vram,
        g.mem.int_top,
        g.mem.client_base,
        g.mem.client_last,
        g.mem.v3,
    );
    let static_end = dyn_plan.map_or(vram, |p| p.static_end);
    // `bar1_check(static_end)` needs a client page inside the static prefix. A BAR1 that stops
    // below the client heap (`client_base >= vram`) has none: the plan is accepted for exactly
    // that geometry and its root switch is verified by `bar1_dyn_check` in
    // `activate_dynamic_bar1` instead.
    let static_verify = fw::bar1_plan_has_static_client_probe(
        vram,
        static_end,
        g.mem.client_base,
        g.mem.client_last,
    );
    let dyn_verified = dyn_plan.is_some() && !static_verify;
    // the top of the kernel-side area in the BAR1 space the plan left for it (2 MiB entries)
    let pt_slot = dyn_plan.map_or(0, |p| p.dynamic_va_start - p.static_end);
    let pt_slot_fb = g.mem.int_top.saturating_sub(pt_slot);
    let pt_slot = if pt_slot_fb >= g.mem.int_floor && pt_slot_fb & ((2 << 20) - 1) == 0 {
        pt_slot
    } else {
        0
    };
    // the directories between the root and PD0, a page each: PD1, PD2 and, in version 3, PD3.
    // Place them at the top of the internal pool so `int_floor + 0` stays free for aligned GR globals.
    let uppers: u64 = if g.mem.v3 { 3 } else { 2 };
    let Some(pd1) = g.mem.alloc_top(uppers << 12, 0x1000) else {
        return Err(ENOMEM);
    };
    let Some(pd0) = g.mem.alloc_top((n_pd0 as u64) << 12, 0x1000) else {
        g.mem.free(pd1, uppers << 12);
        return Err(ENOMEM);
    };
    let mut va = 0u64;
    while va < len {
        let pte = if va >= static_end && va - static_end < pt_slot {
            g.mem.pte(pt_slot_fb + (va - static_end), false, 0, false, false)
        } else if dyn_plan.is_some() && va >= static_end {
            SPARSE_PDE
        } else {
            g.mem.pte(va, false, 0, false, false)
        };
        g.mem.wr64(pd0 + (va >> 21) * 16, pte);
        va += 2 << 20;
    }
    for i in 0..n_pd0 as u64 {
        let pde = g.mem.pde(pd0 + (i << 12));
        g.mem.wr64(pd1 + 8 * i, pde);
    }
    for i in 1..uppers {
        let pde = g.mem.pde(pd1 + ((i - 1) << 12));
        g.mem.wr64(pd1 + (i << 12), pde);
    }
    let mut small = None;
    if g.mem.v3 {
        let Some(pt) = g.mem.alloc_top(0x1000, 0x1000) else {
            g.mem.free(pd0, (n_pd0 as u64) << 12);
            g.mem.free(pd1, uppers << 12);
            return Err(ENOMEM);
        };
        for i in 0..BAR1_DOORBELL_BYTES >> 12 {
            let reg = VF_DOORBELL_PAGE + (i << 12);
            let pte = g.mem.pte(
                reg,
                true,
                mmu_v3::PTE_KIND_SMSKED_MESSAGE as u8,
                false,
                false,
            );
            g.mem.wr64(pt + 8 * i, pte);
        }
        let [big, small_pde] = mmu_v3::make_dual_pde(None, Some((pt, true)), false);
        g.mem.wr64(pd0 + (vram >> 21) * 16, big);
        g.mem.wr64(pd0 + (vram >> 21) * 16 + 8, small_pde);
        small = Some(pt);
    }
    let top_pd_pa = pd1 + ((uppers - 1) << 12);
    let entry = g.mem.pde(top_pd_pa);
    let fb_len = g.mem.info.fb_length;
    if dyn_plan.is_some() {
        // Bound and revoke any pre-activation dma-bufs extending beyond `static_end`
        // BEFORE switching BAR1 page tables to sparse/dynamic slots (`nv_rs_rmapi_node_lock`
        // is not held here, and dynamic BAR1 admission remains closed until `publish_facts`).
        // SAFETY: Caller (`ga10x::open`) does not hold `nv_rs_rmapi_node_lock`.
        unsafe { crate::rmapi_node::mark_bar1_static_ready(g.gpu_id, static_end) };
    }
    let r = kind.replace_bar1_root(
        g,
        root,
        old,
        entry,
        fb_len,
        |g| {
            if static_verify {
                bar1_check(g, static_end)
            } else if dyn_verified {
                Ok(())
            } else {
                Err(EINVAL)
            }
        },
        |g| log_bar1_failure_diag(g, kind, top_pd_pa, root),
    );
    if let Err((e, rollback)) = r {
        // without the invalidate the GPU may still walk these tables: then they stay allocated
        if rollback.is_ok() {
            g.mem.free(pd0, (n_pd0 as u64) << 12);
            g.mem.free(pd1, uppers << 12);
            if let Some(pt) = small {
                g.mem.free(pt, 0x1000);
            }
            if dyn_plan.is_some() {
                // `old` is back in the root and BAR1 was invalidated: withdraw the static
                // ceiling published before the root switch so a failed open leaves no
                // stale limit behind. If the rollback failed the ceiling stays (fail closed).
                // SAFETY: Caller (`ga10x::open`) does not hold `nv_rs_rmapi_node_lock`.
                unsafe { crate::rmapi_node::clear_bar1_static_state(g.gpu_id) };
            }
        }
        crate::ga10x_gsp::error(
            g.mem.regs.0,
            b"BAR1 window: setup failed (error, rollback error)\0",
            e as u64,
            rollback.err().unwrap_or(0) as u64,
            0,
            0,
        );
        return Err(e);
    }
    g.mem.bar1_mapped = static_end;
    g.mem.bar1_doorbell = if g.mem.v3 { vram } else { 0 };
    if g.mem.int_top <= static_end {
        let floor = g.mem.int_floor;
        g.mem.map_pt_wc(floor, floor);
    }
    if let Some(plan) = dyn_plan {
        fw::activate_with_failure_diag(
            g,
            |g| {
                activate_dynamic_bar1(g, kind, top_pd_pa, root, pd1, vram, plan)?;
                if pt_slot != 0 {
                    map_pt_slot(g, pt_slot_fb, static_end);
                }
                Ok(())
            },
            |g, snap| {
                if let Some(snap) =
                    snap.or_else(|| capture_bar1_failure_diag(&g.mem, kind, top_pd_pa, root))
                {
                    emit_bar1_failure_diag(g.mem.regs.0, snap);
                }
            },
            |g, e| {
                let dyn_torn = g.dyn_bar1.teardown_if_restored(&mut g.mem);
                if !dyn_torn {
                    // Owned PDE0 / PT pages may still be linked from PD1/PDE0 until
                    // `restore_hw_tables` succeeds; mark dynamic BAR1 inactive while keeping
                    // page ownership tracked so GPU teardown can retry unlinking and reclaim.
                    g.dyn_bar1.deactivate_retaining_pt_pages();
                }
                if !static_verify {
                    // No static client page exists to carry the boot round-trip probe: fail the
                    // open closed instead of continuing with an unverified client mapping. The
                    // root switch was deferred to this activation, so put the saved `old` root
                    // back before returning; free our tables and withdraw the early static BAR1
                    // ceiling only once that restore + BAR1 invalidate succeeded. If either fails,
                    // the tables stay allocated and the ceiling stays published (fail closed),
                    // since the GPU may still walk the replacement root.
                    if kind
                        .restore_bar1_root(g, root, old, g.mem.info.fb_length)
                        .is_ok()
                    {
                        if dyn_torn {
                            g.mem.free(pd0, (n_pd0 as u64) << 12);
                            g.mem.free(pd1, uppers << 12);
                            if let Some(pt) = small {
                                g.mem.free(pt, 0x1000);
                            }
                        }
                        // SAFETY: Caller (`ga10x::open`) does not hold `nv_rs_rmapi_node_lock`;
                        // the previous static 1:1 root is active and BAR1 was invalidated.
                        unsafe { crate::rmapi_node::clear_bar1_static_state(g.gpu_id) };
                        crate::ga10x_gsp::error(
                            g.mem.regs.0,
                            b"BAR1 dynamic init failed below the client heap; restored previous root (err, dyn_torn)\0",
                            e as u64,
                            dyn_torn as u64,
                            0,
                            0,
                        );
                    } else {
                        crate::ga10x_gsp::error(
                            g.mem.regs.0,
                            b"BAR1 dynamic init failed below the client heap; root restore failed, keeping tables and static limit (err, static_mapped)\0",
                            e as u64,
                            g.mem.bar1_mapped,
                            0,
                            0,
                        );
                    }
                    return Err(EINVAL);
                }
                if !dyn_torn {
                    crate::ga10x_gsp::error(
                        g.mem.regs.0,
                        b"BAR1 dynamic init failed; teardown incomplete, keeping verified prefix (err, static_mapped)\0",
                        e as u64,
                        g.mem.bar1_mapped,
                        0,
                        0,
                    );
                    return Ok(());
                }
                let mut writes_ok = true;
                let mut fb = static_end;
                while fb < vram {
                    let pte = g.mem.pte(fb, false, 0, false, false);
                    if g.mem.try_wr64(pd0 + (fb >> 21) * 16, pte).is_err()
                        || g.mem.try_wr64(pd0 + (fb >> 21) * 16 + 8, 0).is_err()
                    {
                        writes_ok = false;
                        break;
                    }
                    fb += 2 << 20;
                }
                let restored_hw =
                    writes_ok && g.fb_flush().is_ok() && g.mem.invalidate_locked(|| kind.issue(g, root)).is_ok();
                if restored_hw {
                    let upper_probe = fw::bar1_static_fallback_probe_va(
                        g.mem.client_base,
                        g.mem.client_last,
                        static_end,
                        vram,
                    )
                    .ok_or(EINVAL)
                    .and_then(|va| {
                        let (got, back) = bar1_roundtrip_probe(g, va, va)?;
                        if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
                            Ok(())
                        } else {
                            Err(EIO)
                        }
                    });
                    match upper_probe {
                        Ok(()) => {
                            g.mem.bar1_mapped = vram;
                            crate::ga10x_gsp::error(
                                g.mem.regs.0,
                                b"BAR1 dynamic init failed; restored static 1:1 (err, static_mapped)\0",
                                e as u64,
                                g.mem.bar1_mapped,
                                0,
                                0,
                            );
                        }
                        Err(probe_err) => {
                            crate::ga10x_gsp::error(
                                g.mem.regs.0,
                                b"BAR1 dynamic init failed; static restore check failed, keeping verified prefix (err, probe_err, static_mapped)\0",
                                e as u64,
                                probe_err as u64,
                                g.mem.bar1_mapped,
                                0,
                            );
                        }
                    }
                } else {
                    crate::ga10x_gsp::error(
                        g.mem.regs.0,
                        b"BAR1 dynamic init failed; static restore failed, keeping verified prefix (err, static_mapped)\0",
                        e as u64,
                        g.mem.bar1_mapped,
                        0,
                        0,
                    );
                }
                Ok(())
            },
        )?;
    }
    crate::ga10x_gsp::note(
        g.mem.regs.0,
        b"BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root)\0",
        g.mem.bar1_mapped,
        pd1,
        pd0,
        root,
    );
    Ok(())
}

/// Logs Turing / GA10x bind and VF PRI MMU fault registers only when BAR1 setup fails.
#[derive(Clone, Copy)]
struct Bar1FailureSnapshot {
    diag: fw::Bar1FailureDiag,
    top_pd: u64,
    root: u64,
    invalidate: u32,
}

#[inline(never)]
fn capture_bar1_failure_diag(
    mem: &Ga10xMem,
    kind: fw::Bar1Invalidate,
    top_pd_pa: u64,
    root: u64,
) -> Option<Bar1FailureSnapshot> {
    let diag = kind.read_failure_diag(mem)?;
    Some(Bar1FailureSnapshot {
        diag,
        top_pd: mem.rd64(top_pd_pa),
        root: mem.rd64(root),
        invalidate: mem.regs.rd(fw::VF_MMU_INVALIDATE),
    })
}

#[inline(never)]
fn emit_bar1_failure_diag(pci: *mut core::ffi::c_void, snap: Bar1FailureSnapshot) {
    let d = snap.diag;
    crate::ga10x_gsp::error(
        pci,
        b"BAR1 bind state (VF block, VF status, PBUS block, PBUS status)\0",
        u64::from(d.vf_bar1_block),
        u64::from(d.vf_bind_status),
        u64::from(d.pbus_bar1_block),
        u64::from(d.pbus_bind_status),
    );
    crate::ga10x_gsp::error(
        pci,
        b"BAR1 MMU fault (addr, inst, info, status)\0",
        d.fault_addr,
        d.fault_inst,
        u64::from(d.fault_info),
        u64::from(d.fault_status),
    );
    crate::ga10x_gsp::error(
        pci,
        b"BAR1 state (top PD, root, invalidate)\0",
        snap.top_pd,
        snap.root,
        u64::from(snap.invalidate),
        0,
    );
}

#[inline(never)]
fn log_bar1_failure_diag(g: &Ga10xGpu, kind: fw::Bar1Invalidate, top_pd_pa: u64, root: u64) {
    if let Some(snap) = capture_bar1_failure_diag(&g.mem, kind, top_pd_pa, root) {
        emit_bar1_failure_diag(g.mem.regs.0, snap);
    }
}

/// [`Ga10xMem::map_pt_wc`] for the top of an area above BAR1, after a word went both ways through the
/// slot. Without the window page tables stay in system memory.
#[inline(never)]
fn map_pt_slot(g: &mut Ga10xGpu, floor: u64, bar1_va: u64) {
    let Some(page) = g.mem.alloc_top(0x1000, 0x1000) else {
        return;
    };
    let probe = if page >= floor {
        bar1_roundtrip_probe(g, page, bar1_va + (page - floor))
    } else {
        Err(ENOMEM)
    };
    g.mem.free(page, 0x1000);
    match probe {
        Ok((0x6a10_2b1a, 0x51de_0ba1)) => g.mem.map_pt_wc(floor, bar1_va),
        other => {
            let (got, back) = other.unwrap_or((0, 0));
            crate::ga10x_gsp::error(
                g.mem.regs.0,
                b"BAR1 page-table window: check failed (floor, BAR1 offset, words read)\0",
                floor,
                bar1_va,
                u64::from(got),
                u64::from(back),
            );
        }
    }
}

/// Writes `0x6a10_2b1a` via BAR0 at `phys` and clears `phys + 4`, drains and flushes FB,
/// reads back through `bar1_va`, writes `0x51de_0ba1` through `bar1_va + 4`, reads back via BAR0
/// at `phys + 4` when all BAR1 ops succeed, always unmaps BAR1, and zeroes both words.
#[inline(never)]
fn bar1_roundtrip_probe(g: &mut Ga10xGpu, phys: u64, bar1_va: u64) -> Result<(u32, u32), i32> {
    fw::bar1_roundtrip_probe_with(g, phys, bar1_va)
}

/// A word written through the BAR0 window reads back through BAR1, and the other way round.
#[inline(never)]
fn bar1_check(g: &mut Ga10xGpu, mapped_len: u64) -> Result<(), i32> {
    let va = fw::bar1_probe_va(g.mem.client_base, g.mem.client_last, mapped_len).ok_or(EINVAL)?;
    let (got, back) = bar1_roundtrip_probe(g, va, va)?;
    crate::ga10x_gsp::note(
        g.mem.regs.0,
        b"BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1)\0",
        u64::from(got),
        u64::from(back),
        0,
        0,
    );
    if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
        Ok(())
    } else {
        Err(EIO)
    }
}

#[inline(never)]
fn activate_dynamic_bar1(
    g: &mut Ga10xGpu,
    kind: fw::Bar1Invalidate,
    top_pd_pa: u64,
    root: u64,
    pd1: u64,
    vram: u64,
    plan: fw::GspDynamicBar1Plan,
) -> Result<(), (i32, Option<Bar1FailureSnapshot>)> {
    let probe_phys =
        fw::bar1_dyn_probe_phys(g.mem.client_base, g.mem.client_last, plan.static_end, vram)
            .ok_or((EINVAL, None))?;
    g.dyn_bar1
        .init_range(root, pd1, plan.dynamic_va_start, vram, plan.force_64k)
        .map_err(|_| (ENOMEM, None))?;
    bar1_dyn_check(g, kind, top_pd_pa, root, probe_phys)?;
    crate::ga10x_gsp::note(
        g.mem.regs.0,
        b"BAR1 dynamic window: active (static_end, dyn_start, dyn_end, probe_phys)\0",
        plan.static_end,
        g.dyn_bar1.va_start(),
        g.dyn_bar1.va_end(),
        probe_phys,
    );
    Ok(())
}

/// Boot-time dynamic BAR1 roundtrip self-check: maps 64 KiB of high VRAM at `probe_phys`
/// into `[dyn_bar1.va_start(), dyn_bar1.va_end())`, verifies BAR0 <-> BAR1 read/write, and
/// unmaps cleanly with zero residual pinned spans.
#[inline(never)]
fn bar1_dyn_check(
    g: &mut Ga10xGpu,
    kind: fw::Bar1Invalidate,
    top_pd_pa: u64,
    root: u64,
    probe_phys: u64,
) -> Result<(), (i32, Option<Bar1FailureSnapshot>)> {
    let mut chunks = crate::kernel_vec::AutoKernelVec::new();
    let mut map_snap = None;
    let cookie = g
        .dyn_bar1
        .map_with_on_hw_failure(
            &mut g.mem,
            &[(probe_phys, nv_rs_core::mmu::bar1_dynamic::BAR1_PAGE_64K)],
            false,
            false,
            &mut chunks.0,
            |mem| map_snap = capture_bar1_failure_diag(mem, kind, top_pd_pa, root),
        )
        .map_err(|_| (EIO, map_snap))?;
    let bar1_va = if chunks.0.len() == 1 {
        chunks.0.as_slice()[0].base
    } else {
        let snap = capture_bar1_failure_diag(&g.mem, kind, top_pd_pa, root);
        g.dyn_bar1.unmap(&mut g.mem, cookie);
        return Err((EIO, snap));
    };
    let probe = if bar1_va >= g.dyn_bar1.va_start()
        && bar1_va
            .checked_add(nv_rs_core::mmu::bar1_dynamic::BAR1_PAGE_64K)
            .is_some_and(|end| end <= g.dyn_bar1.va_end())
    {
        bar1_roundtrip_probe(g, probe_phys, bar1_va)
    } else {
        Err(EIO)
    };
    let snap = if !matches!(probe, Ok((0x6a10_2b1a, 0x51de_0ba1))) {
        capture_bar1_failure_diag(&g.mem, kind, top_pd_pa, root)
    } else {
        None
    };
    g.dyn_bar1.unmap(&mut g.mem, cookie);
    let (got, back) = probe.map_err(|e| (e, snap))?;
    crate::ga10x_gsp::note(
        g.mem.regs.0,
        b"BAR1 dynamic check: window->BAR1, BAR1->window (phys, bar1_va)\0",
        u64::from(got),
        u64::from(back),
        probe_phys,
        bar1_va,
    );
    if got == 0x6a10_2b1a && back == 0x51de_0ba1 && !g.dyn_bar1.has_pinned_vram() {
        Ok(())
    } else {
        Err((EIO, snap))
    }
}

impl Ga10xMem {
    /// Maps `[floor, int_top)`, which is at BAR1 `bar1_va`, write-combined for [`Self::pt_window`].
    #[inline(never)]
    fn map_pt_wc(&mut self, floor: u64, bar1_va: u64) {
        let bytes = self.int_top - floor;
        // SAFETY: `regs.0` is the live PCI adapter handle; the call checks the range against BAR1.
        let rc = unsafe { nv_rs_pci_bar1_wc_map(self.regs.0, bar1_va, bytes) };
        if rc == 0 {
            self.pt_wc_floor = floor;
            self.pt_wc = true;
        }
        crate::ga10x_gsp::note(
            self.regs.0,
            b"BAR1 PT pool WC map (floor, bytes, rc, BAR1 offset)\0",
            floor,
            bytes,
            rc as u64,
            bar1_va,
        );
    }

    /// Zeroes newly allocated video memory (4-byte aligned, typically 4 KiB granular): it may hold
    /// what another process left there, and programs rely on it being zero. Uses the fast 1:1 BAR1
    /// window for the prefix below `bar1_mapped` and falls back to the verified BAR0/PRAMIN window
    /// for any tail at or above `bar1_mapped`, failing closed if any byte cannot be zeroed.
    #[inline(never)]
    pub fn zero(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        fw::zero_vram_range(
            phys,
            bytes,
            self.bar1_mapped,
            EINVAL,
            |at, len| unsafe { nv_rs_pci_bar1_zero(self.regs.0, at, len) } == 0,
            |at, len| self.fill(at, 0, len),
        )
    }
    // ---- VA spaces the kernel side manages ----

    /// The page directories of a new kernel-managed VA space down to the PD0 that covers GSP-RM's reserved range,
    /// and `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (0xb8 bytes) for them: levels PD3 0x20 bytes
    /// (shift 47), PD2 / PD1 / PD0 0x1000 bytes (38 / 29 / 21), video memory, 2 MiB pages, as NVIDIA's kernel side
    /// sent them on this card. Version 3: PD4 0x10 bytes (shift 56) above, and PD3 0x1000 bytes. Returns the root.
    #[inline(never)]
    pub fn vas_server_pdes(&mut self, params: &mut [u8]) -> Result<u64, i32> {
        const SHIFT: [u32; 5] = [56, 47, 38, 29, 21];
        let (shift, root_size) = if self.v3 {
            (&SHIFT[..], 0x10)
        } else {
            (&SHIFT[1..], 0x20)
        };
        let n = shift.len();
        let mut pd = [0u64; 5];
        let va = SPLIT_VAS_START;
        if params.len() < 0xb8 {
            return Err(EINVAL);
        }
        for i in 0..n {
            match self.alloc(0x1000, 0x1000) {
                Some(p) => pd[i] = p,
                None => {
                    for &p in pd[..i].iter() {
                        self.free(p, 0x1000);
                    }
                    return Err(ENOMEM);
                }
            }
        }
        // each directory down to PD1 -> the next one (PD0's entries are GSP-RM's)
        let (dirs, _) = self.dirs(va);
        for i in 0..n - 1 {
            self.wr64(pd[i] + dirs[i], self.pde(pd[i + 1]));
        }
        fw::zero(&mut params[..0xb8]);
        let w = |p: &mut [u8], o: usize, v: u64| fw::wr64(p, o, v).map_err(|_| EINVAL);
        w(params, 0x08, 0x20_0000)?;
        w(params, 0x10, va)?;
        w(params, 0x18, va + SPLIT_VAS_SIZE - 1)?;
        fw::wr32(params, 0x20, n as u32).map_err(|_| EINVAL)?;
        let aperture = if self.zero_fb { 4u32 } else { 1u32 }; // GMMU_APERTURE_SYS_COH (4) vs VIDEO (1)
        for i in 0..n {
            let l = 0x28 + 24 * i;
            w(params, l, pd[i])?;
            w(params, l + 8, if i == 0 { root_size } else { 0x1000 })?;
            fw::wr32(params, l + 16, aperture).map_err(|_| EINVAL)?;
            fw::wr32(params, l + 20, shift[i]).map_err(|_| EINVAL)?;
        }
        if let Err(err) = self.register_vas_pages(pd[0], &pd[..n]) {
            for &p in pd[..n].iter().rev() {
                self.free(p, 0x1000);
            }
            return Err(err);
        }
        Ok(pd[0])
    }

    /// Adds the new table `page` to the list of `root`. Every root that is mapped into comes from `vas_server_pdes` and
    /// has its list until [`Self::free_tracked_vas_pages`]. A root without one (0 marks a free slot) is refused with
    /// `EINVAL`: nothing would free the page later. Most callers report that as `ENOMEM`, so it is logged here.
    #[inline(never)]
    fn record_vas_page(&mut self, root: u64, page: u64) -> Result<(), i32> {
        for entry in self.vas_pages.iter_mut() {
            if root != 0 && entry.root == root {
                // Match `580.178.04` `_mmuWalkLevelInstAcquire`: propagate host-heap OOM so the
                // caller unwinds the newly allocated table instance instead of dropping tracking.
                return entry.pages.push(page).map(|_| ()).ok_or(ENOMEM);
            }
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"no table list for a kernel-managed VA space, a new table is refused (root, table)\0",
            root,
            page,
            0,
            0,
        );
        Err(EINVAL)
    }

    /// Records the new, still unlinked table `page` for `root`, or frees it when that fails.
    #[inline(never)]
    fn record_or_free_vas_page(&mut self, root: u64, page: u64) -> Result<u64, i32> {
        if let Err(err) = self.record_vas_page(root, page) {
            self.free(page, 0x1000);
            return Err(err);
        }
        Ok(page)
    }

    /// Whether `page` is one of the tables in `root`'s list.
    fn vas_page_tracked(&self, root: u64, page: u64) -> bool {
        self.vas_pages
            .iter()
            .any(|e| root != 0 && e.root == root && e.pages.iter().any(|&p| p == page))
    }

    /// Room in `root`'s detached tables for `n` more, so that [`Self::detach_vas_page`] cannot fail. `false` when
    /// `root` has no list or the room cannot be had.
    fn reserve_detached(&mut self, root: u64, n: usize) -> bool {
        self.vas_pages
            .iter_mut()
            .find(|e| root != 0 && e.root == root)
            .is_some_and(|e| e.detached.reserve(n))
    }

    /// Moves the table `page`, which nothing points to any more, from `root`'s list to its detached tables: it stays
    /// allocated until [`Self::retire_detached_tables`]. `false`, with nothing changed, when it is not in that list or
    /// there is no room (see [`Self::reserve_detached`]).
    #[inline(never)]
    fn detach_vas_page(&mut self, root: u64, page: u64) -> bool {
        let Some(entry) = self.vas_pages.iter_mut().find(|e| root != 0 && e.root == root) else {
            return false;
        };
        let Some(i) = entry.pages.iter().rposition(|&p| p == page) else {
            return false;
        };
        if !entry.detached.reserve(1) {
            return false;
        }
        let pages = entry.pages.as_mut_slice();
        pages[i] = pages[pages.len() - 1];
        entry.pages.pop();
        let _ = entry.detached.push(page);
        true
    }

    /// Settles the tables [`Self::unsparsify_range`], [`Self::unmap4k_range_opt`] or [`Self::sparsify_range`]
    /// detached from `root`, after its caller flushed FB and invalidated the TLB (`invalidated`: both succeeded). Then
    /// every detached table of `root` is freed: the invalidation also drops any reference an earlier failed one left.
    /// `root` 0, as for the invalidation, stands for every VA space.
    /// Otherwise the GPU may still hold their addresses, so they stay detached until a later call here that follows a
    /// successful invalidation (a sparse reservation or free, an unmap, also of a context buffer, or any DMA map or
    /// unmap through `sync_dma_vas`), or until the VA space is freed (`vas_release`).
    #[inline(never)]
    pub fn retire_detached_tables(&mut self, root: u64, invalidated: bool) {
        if !invalidated {
            return;
        }
        for idx in 0..self.vas_pages.len() {
            if root != 0 && self.vas_pages.as_slice()[idx].root != root {
                continue;
            }
            while let Some(page) = self.vas_pages.as_mut_slice()[idx].detached.pop() {
                self.free(page, 0x1000);
            }
        }
    }

    /// A zeroed table for `root`, recorded in its list. It comes from [`Self::pt_window`] while that has a free page,
    /// else from the rest of the area: on a card whose BAR1 does not reach the area, a table outside the window is
    /// read and written through the BAR0 window, which costs several register accesses for each entry.
    #[inline(never)]
    fn alloc_vas_page(&mut self, root: u64) -> Option<u64> {
        let p = match self.alloc_pt() {
            Some(p) => p,
            None => self.alloc(0x1000, 0x1000)?,
        };
        self.record_or_free_vas_page(root, p).ok()
    }

    /// Frees every 4 KiB page-table / directory page tracked in CPU RAM for `root` with zero PCIe
    /// BAR1/BAR0 reads (matching `580.178.04` `_gvaspaceForceFreePageLevelInstances` /
    /// `mmuWalkLevelInstancesForceFree` / `mmuWalkDestroy`). Returns `true` when `root` was tracked
    /// and all its pages were freed, or `false` when `root` has no list (`vas_server_pdes` did not
    /// make it, or its tables were already freed) and nothing was freed.
    #[inline(never)]
    pub fn free_tracked_vas_pages(&mut self, root: u64) -> bool {
        if root == 0 {
            return false;
        }
        self.invalidate_pd0_cache_root(root);
        let Some(idx) = self.vas_pages.iter().position(|e| e.root == root) else {
            return false;
        };
        let (mut pages, mut detached) = {
            let slot = &mut self.vas_pages.as_mut_slice()[idx];
            slot.root = 0;
            (
                core::mem::replace(&mut slot.pages, crate::kernel_vec::KernelVec::new()),
                core::mem::replace(&mut slot.detached, crate::kernel_vec::KernelVec::new()),
            )
        };
        for list in [&mut pages, &mut detached] {
            for i in (0..list.len()).rev() {
                let pa = list.as_slice()[i];
                if pa >= self.int_floor && pa < self.int_top {
                    self.free(pa, 0x1000);
                }
            }
            list.clear_and_free();
        }
        if self.vas_pages.iter().all(|e| e.root == 0) {
            self.vas_pages.clear();
        }
        true
    }

    #[inline(never)]
    fn fill_ptes(&self, pt: u64, start_idx: u64, count: u64, val: u64) {
        if count == 0 {
            return;
        }
        if val == 0 {
            self.zero_ptes(pt, start_idx, count);
        } else {
            let _ = self.write_vram_ptes(pt, start_idx, 0, 0, val, count);
        }
    }

    #[inline(never)]
    fn fill_sparse_table(&self, table: u64, is_pd0: bool) {
        if is_pd0 {
            // PD0 holds 256 × 16-byte DUAL_PDE entries; sparse pattern is (low = 0x8, high = 0x0)
            // (`kgmmuFmtFamiliesInit_GM200` 0x2905be..0x290624). `table` is zeroed by `alloc`.
            for i in 0..256u64 {
                self.wr64(table + i * 16, SPARSE_PDE);
            }
        } else {
            self.fill_ptes(table, 0, 512, SPARSE_PDE);
        }
    }

    /// The child table an MMU v2 directory entry points to, made (zeroed, or initialized to
    /// sparse entries when splitting a `SPARSE_PDE`) from the kernel-side area when absent.
    #[inline(never)]
    fn pde_child(&mut self, root: u64, table: u64, off: u64, child_is_pd0: bool) -> Option<u64> {
        let e = self.rd64(table + off);
        self.pde_child_seen(root, table, off, e, child_is_pd0)
    }

    /// [`Self::pde_child`] for the entry `e` the caller has just read at `table + off` (and not written since): each
    /// read through the BAR1 window is an uncached round trip over the bus, about 3 us over Thunderbolt (#2506).
    #[inline(never)]
    fn pde_child_seen(&mut self, root: u64, table: u64, off: u64, e: u64, child_is_pd0: bool) -> Option<u64> {
        if (e >> 1) & 3 != 0 {
            return Some(((e >> 8) & ((1 << 46) - 1)) << 12);
        }
        let child = self.alloc_vas_page(root)?;
        if e == SPARSE_PDE {
            self.fill_sparse_table(child, child_is_pd0);
        }
        self.wr64(table + off, pde_vid(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root` (PD3): PD3 (4 x 8 B, VA 48:47), PD2
    /// (512 x 8 B, 46:38), PD1 (512 x 8 B, 37:29), PD0 (256 x 16 B, 28:21; the small-page table in the upper 8
    /// bytes), PT (512 x 8 B, 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_VER2_PTE_KIND` (bits 63:56).
    #[inline(never)]
    pub fn map4k(&mut self, root: u64, va: u64, pa: u64, sys: bool) -> Result<(), i32> {
        self.map4k_kind(root, va, pa, sys, 0)
    }

    /// Walks PD3 -> PD2 -> PD1 for `va`, creating missing directories (splitting sparse PDEs).
    #[inline(never)]
    fn ensure_pd1(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        let pd2 = self
            .pde_child(root, root, ((va >> 47) & 3) * 8, false)
            .ok_or(ENOMEM)?;
        self.pde_child(root, pd2, ((va >> 38) & 0x1ff) * 8, false)
            .ok_or(ENOMEM)
    }

    #[inline(always)]
    fn pd0_slot(root: u64, key: u64) -> usize {
        (((root >> 12).wrapping_mul(0x9e37_79b9)) ^ key) as usize & 63
    }

    /// Invalidates all cached PD0 entries belonging to VA space `root` (called on VAS teardown).
    pub fn invalidate_pd0_cache_root(&mut self, root: u64) {
        for entry in &mut self.pd0_cache {
            if entry.0 == root {
                *entry = core::hint::black_box((0, 0, 0));
            }
        }
    }

    /// Invalidates the cached PD0 entry covering `(root, va)` (called when a PD1 slot is cleared).
    pub fn invalidate_pd0_cache_va(&mut self, root: u64, va: u64) {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        if self.pd0_cache[slot].0 == root && self.pd0_cache[slot].1 == key {
            self.pd0_cache[slot] = core::hint::black_box((0, 0, 0));
        }
    }

    /// Walks PD3 -> PD2 -> PD1 -> PD0 for `va`, creating missing directories, and returns PD0 PA.
    #[inline(never)]
    fn ensure_pd0(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        if let Some(pd0) = self.cached_pd0(root, va) {
            return Ok(pd0);
        }
        let pd1 = self.ensure_pd1(root, va)?;
        let pd0 = self
            .pde_child(root, pd1, ((va >> 29) & 0x1ff) * 8, true)
            .ok_or(ENOMEM)?;
        self.remember_pd0(root, va, pd0);
        Ok(pd0)
    }

    /// Caches `pd0` as the PD0 table of `va`'s region in `root`, which the region's 512 MiB entry points to.
    #[inline(always)]
    fn remember_pd0(&mut self, root: u64, va: u64, pd0: u64) {
        self.pd0_cache[Self::pd0_slot(root, va >> 29)] = (root, va >> 29, pd0);
    }

    /// The PD0 table of `va`'s 512 MiB region in `root` when [`Self::pd0_cache`] holds it: the region's PD1 entry is a
    /// directory pointing to it, as every write that changes that entry drops the cached slot
    /// ([`Self::invalidate_pd0_cache_va`], [`Self::invalidate_pd0_cache_root`]).
    #[inline(always)]
    fn cached_pd0(&self, root: u64, va: u64) -> Option<u64> {
        let key = va >> 29;
        let (c_root, c_key, c_pd0) = self.pd0_cache[Self::pd0_slot(root, key)];
        (c_pd0 != 0 && c_root == root && c_key == key).then_some(c_pd0)
    }

    /// Walks PD3 -> PD2 -> PD1 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd1(&self, root: u64, va: u64) -> Option<u64> {
        let walk = |table: u64, off: u64| -> Option<u64> {
            let e = self.rd64(table + off);
            if (e >> 1) & 3 != 0 {
                Some(((e >> 8) & ((1 << 46) - 1)) << 12)
            } else {
                None
            }
        };
        let pd2 = walk(root, ((va >> 47) & 3) * 8)?;
        walk(pd2, ((va >> 38) & 0x1ff) * 8)
    }

    /// Walks PD3 -> PD2 -> PD1 -> PD0 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd0(&self, root: u64, va: u64) -> Option<u64> {
        if let Some(pd0) = self.cached_pd0(root, va) {
            return Some(pd0);
        }
        let pd1 = self.find_pd1(root, va)?;
        let e = self.rd64(pd1 + ((va >> 29) & 0x1ff) * 8);
        if (e >> 1) & 3 != 0 {
            Some(((e >> 8) & ((1 << 46) - 1)) << 12)
        } else {
            None
        }
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 4 KiB Small-PT at `pd0 + slot_off + 8`.
    #[inline(never)]
    fn demote_2m_to_4k(&mut self, root: u64, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let small_pt = self
            .pde_child(root, pd0, slot_off + 8, false)
            .ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let base_pa = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let flags = low & !0x003f_ffff_ffff_ff00u64;
            self.write_vram_ptes(small_pt, 0, base_pa, 0x1000, flags, 512)?;
            self.wr64(pd0 + slot_off, 0);
        }
        Ok(small_pt)
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 64 KiB Big-PT at `pd0 + slot_off`.
    #[inline(never)]
    fn demote_2m_to_64k(&mut self, root: u64, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let big_pt = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let base_pa = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let flags = low & !0x003f_ffff_ffff_ff00u64;
            if let Err(e) = self.write_vram_ptes(big_pt, 0, base_pa, 0x1_0000, flags, 32) {
                self.free(big_pt, 0x1000);
                return Err(e);
            }
        }
        let big_pt = self.record_or_free_vas_page(root, big_pt)?;
        self.wr64(pd0 + slot_off, pde_vid(big_pt));
        Ok(big_pt)
    }

    /// Demotes one valid 64 KiB Big-PT entry (`big_idx` in `0..32`) into 16 × 4 KiB Small-PT entries.
    #[inline(never)]
    fn demote_64k_to_4k(&self, big_pt: u64, small_pt: u64, big_idx: u64) -> Result<(), i32> {
        let entry = self.rd64(big_pt + big_idx * 8);
        if (entry & 1) != 0 {
            let base_pa = ((entry >> 8) & ((1 << 46) - 1)) << 12;
            let flags = entry & !0x003f_ffff_ffff_ff00u64;
            self.write_vram_ptes(small_pt, big_idx * 16, base_pa, 0x1000, flags, 16)?;
            self.wr64(big_pt + big_idx * 8, 0);
        }
        Ok(())
    }

    /// Ensures the Small-PT for `cur_va` exists and has no overlapping 2 MiB / 64 KiB entries
    /// (including sparse entries) in `[pt_idx .. pt_idx + chunk)`.
    #[inline(never)]
    fn prepare_small_pt_with_pd0(
        &mut self,
        root: u64,
        pd0: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let slot_off = ((cur_va >> 21) & 0xff) * 16;
        let low = self.rd64(pd0 + slot_off);
        if (low & 1) != 0 {
            return self.demote_2m_to_4k(root, pd0, slot_off);
        }
        let high = self.rd64(pd0 + slot_off + 8);
        self.prepare_small_pt_seen(root, pd0, cur_va, pt_idx, chunk, (low, high))
    }

    /// [`Self::prepare_small_pt_with_pd0`] for a slot that holds no 2 MiB page, whose two PD0 words (`low`, `high`)
    /// the caller has just read and not written since.
    #[inline(never)]
    fn prepare_small_pt_seen(
        &mut self,
        root: u64,
        pd0: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
        (low, high): (u64, u64),
    ) -> Result<u64, i32> {
        let slot_off = ((cur_va >> 21) & 0xff) * 16;
        if low == SPARSE_PDE {
            let small_pt = self
                .pde_child_seen(root, pd0, slot_off + 8, high, false)
                .ok_or(ENOMEM)?;
            self.fill_ptes(small_pt, 0, 512, SPARSE_PTE);
            self.wr64(pd0 + slot_off, 0);
            return Ok(small_pt);
        }
        let small_pt = self
            .pde_child_seen(root, pd0, slot_off + 8, high, false)
            .ok_or(ENOMEM)?;
        if (low >> 1) & 3 != 0 {
            let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let b0 = pt_idx >> 4;
            let b1 = (pt_idx + chunk - 1) >> 4;
            for bi in b0..=b1 {
                let entry = self.rd64(big_pt + bi * 8);
                if (entry & 1) != 0 {
                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                } else if entry == SPARSE_PTE {
                    self.fill_ptes(small_pt, bi * 16, 16, SPARSE_PTE);
                    self.wr64(big_pt + bi * 8, 0);
                }
            }
        }
        Ok(small_pt)
    }

    #[inline(never)]
    fn prepare_small_pt(
        &mut self,
        root: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let pd0 = self.ensure_pd0(root, cur_va)?;
        self.prepare_small_pt_with_pd0(root, pd0, cur_va, pt_idx, chunk)
    }

    /// The child table a directory entry points to, made (zeroed, from the kernel-side area) when absent.
    #[inline(never)]
    fn pde_child_v3(&mut self, root: u64, table: u64, off: u64) -> Option<u64> {
        if let Some(child) = self.pde_target(self.rd64(table + off)) {
            return Some(child);
        }
        let child = self.alloc_vas_page(root)?;
        self.wr64(table + off, self.pde(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root`: the directories of `dirs`, then PT
    /// (512 x 8 B, VA 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_PTE_KIND_*`. `priv_only`, `read_only`:
    /// the privilege and read-only bits (version 3: their `PCF` values).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_flags(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
        priv_only: bool,
        read_only: bool,
    ) -> Result<(), i32> {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                pt = self.pde_child_v3(root, pt, off).ok_or(ENOMEM)?;
            }
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, pte);
        } else {
            let pt_idx = (va >> 12) & 0x1ff;
            let pt = self.prepare_small_pt(root, va, pt_idx, 1)?;
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + pt_idx * 8, pte);
        }
        Ok(())
    }

    /// Maps one 4 KiB unprivileged read-write page with explicit `NV_MMU_PTE_KIND_*`.
    #[inline(never)]
    pub fn map4k_kind(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_flags(root, va, pa, sys, kind, false, false)
    }

    /// Batched context-buffer mapper: maps `bytes` (4 KiB pages) from `pa` at `va` with explicit
    /// `sys` / `priv_only` / `read_only` flags, caching PD0/PT lookups across 512-entry chunks and
    /// writing MMU v2 PTEs via BAR1 WC burst writes.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_ctx(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        bytes: u64,
        sys: bool,
        priv_only: bool,
        read_only: bool,
    ) -> Result<(), i32> {
        let pages_n = bytes.div_ceil(0x1000);
        if pages_n == 0 || pa == 0 {
            return Ok(());
        }
        let last_off = (pages_n - 1).checked_mul(0x1000).ok_or(EINVAL)?;
        va.checked_add(bytes - 1).ok_or(EINVAL)?;
        va.checked_add(last_off).ok_or(EINVAL)?;
        pa.checked_add(bytes - 1).ok_or(EINVAL)?;
        pa.checked_add(last_off).ok_or(EINVAL)?;
        let flags = if self.v3 {
            0
        } else {
            self.pte(0, sys, 0, priv_only, read_only)
        };
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let cur_pa = pa + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (pages_n - done).min(512 - pt_idx);
            if self.v3 {
                let (dirs, n) = self.dirs(cur_va);
                let mut pt = root;
                for &off in &dirs[..n] {
                    pt = self.pde_child_v3(root, pt, off).ok_or(ENOMEM)?;
                }
                for j in 0..chunk {
                    let pte = self.pte(cur_pa + (j << 12), sys, 0, priv_only, read_only);
                    self.wr64(pt + (pt_idx + j) * 8, pte);
                }
            } else {
                let pd0_key = cur_va >> 29;
                let pd0 = if pd0_key == cached_pd0_key {
                    cached_pd0
                } else {
                    let p = self.ensure_pd0(root, cur_va)?;
                    cached_pd0_key = pd0_key;
                    cached_pd0 = p;
                    p
                };
                let pt = self.prepare_small_pt_with_pd0(root, pd0, cur_va, pt_idx, chunk)?;
                self.write_vram_ptes(pt, pt_idx, cur_pa, 0x1000, flags, chunk)?;
            }
            done += chunk;
        }
        Ok(())
    }

    /// Maps `pages_n` contiguous 4 KiB VRAM pages starting at `(va, phys_start)` using MMU v2
    /// 2 MiB huge pages (PD0 low leaf PTE) and 64 KiB big pages (PD0 low Big-PT) wherever aligned,
    /// falling back to 4 KiB Small-PT entries for unaligned head/tail regions.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_vram(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags(root, va, phys_start, pages_n, kind, false, false)
    }

    /// Variant of [`Self::map4k_range_vram`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags_tracked(
            root,
            va,
            phys_start,
            pages_n,
            kind,
            read_only,
            volatile,
        )
        .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_vram_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of 4 KiB-equivalent pages whose PTEs were written
    /// before the error (0 if the first writer call rejected before modifying any PTE).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        if self.v3 {
            let mut v3t = V3RootTables { mem: self, root };
            return fw::v3_set_4k(&mut v3t, root, va, pages_n, true, |i, _| {
                fw::v3_range_pte(phys_start + (i << 12), false, kind, read_only, volatile)
            })
            .map_err(|done| (ENOMEM, done));
        }
        let mut flags = 1u64 | (u64::from(kind) << 56);
        if volatile {
            flags |= 1 << 3;
        }
        if read_only {
            flags |= 1 << 6;
        }
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let cur_pa = phys_start + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_rem = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let slot_off = ((cur_va >> 21) & 0xff) * 16;
            let low = self.rd64(pd0 + slot_off);
            let high = self.rd64(pd0 + slot_off + 8);

            // Fast path 1: 2 MiB huge page in PD0 low 8 bytes (0 PT allocs, 1 GPU TLB entry).
            if pt_idx == 0
                && slot_rem == 512
                && (cur_pa & 0x1f_ffff) == 0
                && high == 0
                && (low == 0 || low == SPARSE_PDE || (low & 1) != 0)
            {
                self.wr64(pd0 + slot_off, (cur_pa >> 4) | flags);
                done += 512;
                continue;
            }

            // Fast path 2: 64 KiB big pages in PD0 low Big-PT (32 entries/PD0, 16x fewer TLB entries).
            if (pt_idx & 0xf) == 0 && slot_rem >= 16 && (cur_pa & 0xffff) == 0 {
                let n_big = slot_rem >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if (low & 1) != 0 {
                    self.demote_2m_to_64k(root, pd0, slot_off)
                        .map_err(|e| (e, done))?
                } else if (low >> 1) & 3 != 0 {
                    ((low >> 8) & ((1 << 46) - 1)) << 12
                } else {
                    let p = self.alloc_vas_page(root).ok_or((ENOMEM, done))?;
                    if low == SPARSE_PDE && high == 0 {
                        self.fill_ptes(p, 0, 32, SPARSE_PTE);
                    }
                    self.wr64(pd0 + slot_off, pde_vid(p));
                    p
                };
                self.write_vram_ptes(big_pt, big_idx, cur_pa, 0x1_0000, flags, n_big)
                    .map_err(|e| (e, done))?;
                if (high >> 1) & 3 != 0 {
                    let small_pt = ((high >> 8) & ((1 << 46) - 1)) << 12;
                    self.zero_ptes(small_pt, pt_idx, n_big * 16);
                }
                done += n_big * 16;
                continue;
            }

            // Path 3: 4 KiB small pages (if VA/PA share 64 KiB alignment phase, align up to next 64 KiB boundary).
            let chunk = if ((cur_va ^ cur_pa) & 0xffff) == 0 && (pt_idx & 0xf) != 0 {
                slot_rem.min(16 - (pt_idx & 0xf))
            } else {
                slot_rem
            };
            // `low` and `high` are as read above: neither fast path wrote the slot.
            let small_pt = if (low & 1) != 0 {
                self.prepare_small_pt_with_pd0(root, pd0, cur_va, pt_idx, chunk)
            } else {
                self.prepare_small_pt_seen(root, pd0, cur_va, pt_idx, chunk, (low, high))
            }
            .map_err(|e| (e, done))?;
            self.write_vram_ptes(small_pt, pt_idx, cur_pa, 0x1000, flags, chunk)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Maps a slice of 4 KiB coherent system-memory DMA addresses starting at `va` with MMU v2
    /// PTE `kind` (bits 63:56), demoting any overlapping 2 MiB / 64 KiB entries and writing PTEs
    /// via BAR1 WC (or BAR0 fallback).
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags(root, va, dmas, kind, false, true)
    }

    /// Variant of [`Self::map4k_range_sysmem`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem_flags(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags_tracked(root, va, dmas, kind, read_only, volatile)
            .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_sysmem_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of pages whose PTEs were written before the error.
    #[inline(never)]
    pub fn map4k_range_sysmem_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        if self.v3 {
            let mut v3t = V3RootTables { mem: self, root };
            return fw::v3_set_4k(&mut v3t, root, va, dmas.len() as u64, true, |i, _| {
                fw::v3_range_pte(dmas[i as usize], true, kind, read_only, volatile)
            })
            .map_err(|done| (ENOMEM, done));
        }
        let mut flags = 1u64 | (2 << 1) | (u64::from(kind) << 56);
        if volatile {
            flags |= 1 << 3;
        }
        if read_only {
            flags |= 1 << 6;
        }
        let total = dmas.len() as u64;
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < total {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (total - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let pt = self
                .prepare_small_pt_with_pd0(root, pd0, cur_va, pt_idx, chunk)
                .map_err(|e| (e, done))?;
            let slice = &dmas[done as usize..(done + chunk) as usize];
            self.write_sysmem_ptes(pt, pt_idx, slice, flags)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Marks the entries in `[va, va + len)` as MMU v2 sparse (`SPARSE_PDE` / `SPARSE_PTE`, `VOL = 1, VALID = 0`),
    /// using 512 MiB PD1 and 2 MiB PD0 sparse entries wherever aligned so multi-gigabyte Vulkan sparse pools require
    /// only a handful of page-table writes. Leaf entries in the range are written without being read first, as
    /// stock's `mmuWalkSparsify` does (`mmuWalkFill`: one `FillEntries` over the clipped range of each page table,
    /// no per-entry state test): the range is a VA reservation with nothing mapped in it, and each PTE read is an
    /// uncached read through BAR1 (#2506).
    #[inline(never)]
    pub fn sparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let mut cur_va = va & !0xfff;
        let mut rem = len.div_ceil(0x1000).saturating_mul(0x1000);
        if self.v3 {
            let mut v3t = V3RootTables { mem: self, root };
            return fw::v3_sparsify(&mut v3t, root, cur_va, rem >> 12).map_err(|_| ENOMEM);
        }
        let mut slots = Pd0Slots::new();
        let mut last_slot = u64::MAX;
        // The PD0 table under a region the range covers whole, and its 512 MiB entry, while every slot so far was
        // empty or sparse: at the region's end the entry goes sparse and the table, when it is `root`'s, is detached
        // (freed once the caller has invalidated the TLB, `retire_detached_tables`). Stock would have released the
        // table when it was emptied (`_mmuWalkPdeRelease`) and written the 512 MiB entry alone; stock divergence
        // SD-108.
        let mut empty_pd0: Option<(u64, u64)> = None;
        while rem > 0 {
            if (cur_va & 0x1fff_ffff) == 0
                && let Some((entry, pd0)) = empty_pd0.take()
            {
                self.release_pd0(root, entry, cur_va - 0x2000_0000, pd0, SPARSE_PDE);
            }
            // A slot visited again was written by the visit before.
            if cur_va >> 21 == last_slot {
                slots.forget();
            }
            last_slot = cur_va >> 21;
            // Fast path 1: 512 MiB aligned PD1 sparse entry.
            if (cur_va & 0x1fff_ffff) == 0 && rem >= 0x2000_0000 {
                let pd1 = self.ensure_pd1(root, cur_va)?;
                let idx = (cur_va >> 29) & 0x1ff;
                let e = self.rd64(pd1 + idx * 8);
                if e == 0 {
                    self.wr64(pd1 + idx * 8, SPARSE_PDE);
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                } else if e == SPARSE_PDE {
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                }
                empty_pd0 = self.pde_target(e).map(|t| (pd1 + idx * 8, t));
            }

            // Fast path 2: 2 MiB aligned PD0 sparse DUAL_PDE entry.
            let pd0 = self.ensure_pd0(root, cur_va)?;
            let slot = (cur_va >> 21) & 0xff;
            let slot_off = slot * 16;
            let ahead = ((cur_va & 0x1f_ffff) + rem).div_ceil(0x20_0000);
            let (low, high) = slots.get(self, pd0, slot, ahead);
            if (cur_va & 0x1f_ffff) == 0 && rem >= 0x20_0000 {
                if low == 0 && high == 0 {
                    self.wr64(pd0 + slot_off, SPARSE_PDE);
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                } else if low == SPARSE_PDE && high == 0 {
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                }
            }
            empty_pd0 = None;

            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_pages = (rem >> 12).min(512 - pt_idx);
            if low == SPARSE_PDE && high == 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Fast path 3: 64 KiB aligned Big-PT sparse entries when no Small-PT is present.
            if (pt_idx & 0xf) == 0 && slot_pages >= 16 && high == 0 && (low & 1) == 0 {
                let n_big = slot_pages >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if (low >> 1) & 3 != 0 {
                    ((low >> 8) & ((1 << 46) - 1)) << 12
                } else {
                    let p = self.alloc_vas_page(root).ok_or(ENOMEM)?;
                    self.wr64(pd0 + slot_off, pde_vid(p));
                    p
                };
                self.fill_ptes(big_pt, big_idx, n_big, SPARSE_PTE);
                let step = (n_big * 16) << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Path 4: 4 KiB Small-PT sparse entries.
            if (low & 1) != 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }
            let chunk = if (pt_idx & 0xf) != 0 && high == 0 {
                slot_pages.min(16 - (pt_idx & 0xf))
            } else {
                slot_pages
            };
            // `low` and `high` are as read above: this visit has not written the slot yet.
            let small_pt = self.prepare_small_pt_seen(root, pd0, cur_va, pt_idx, chunk, (low, high))?;
            self.fill_ptes(small_pt, pt_idx, chunk, SPARSE_PTE);
            let step = chunk << 12;
            cur_va += step;
            rem -= step;
        }
        // the range ended with the region
        if let Some((entry, pd0)) = empty_pd0 {
            self.release_pd0(root, entry, cur_va - 0x2000_0000, pd0, SPARSE_PDE);
        }
        Ok(())
    }

    /// Clears all sparse and valid entries in `[va, va + len)` back to `0` (`INVALID`) when a
    /// `FLAG_SPARSE` virtual range is freed. Propagates any page-table allocation error when
    /// splitting a partial 512 MiB / 2 MiB / 64 KiB entry so the caller preserves the reservation.
    #[inline(never)]
    pub fn unsparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let page_off = va & 0xfff;
        let mut cur_va = va & !0xfff;
        let mut rem = page_off
            .saturating_add(len)
            .div_ceil(0x1000)
            .saturating_mul(0x1000);
        if self.v3 {
            let mut v3t = V3RootTables { mem: self, root };
            return fw::v3_unsparsify(&mut v3t, root, cur_va, rem >> 12).map_err(|_| ENOMEM);
        }
        // The 512 MiB entry is read once for all the 2 MiB slots under it: nothing below changes it (stock reads none
        // of these, #2506). The slots of a region are read ahead in blocks: each is visited once and the visit writes
        // only that slot.
        let mut slots = Pd0Slots::new();
        while rem > 0 {
            slots.forget();
            let region = rem.min(0x2000_0000 - (cur_va & 0x1fff_ffff));
            // Part of a region whose PD0 table `pd0_cache` holds: the 512 MiB entry points to that table and only a
            // whole region is released, so neither the walk to the entry nor the entry is read (three reads).
            let cached = if region < 0x2000_0000 {
                self.cached_pd0(root, cur_va)
            } else {
                None
            };
            let (pd0, release_at) = if let Some(table) = cached {
                (Some(table), None)
            } else {
                let Some(pd1) = self.find_pd1(root, cur_va) else {
                    cur_va += region;
                    rem -= region;
                    continue;
                };
                let pd1_idx = (cur_va >> 29) & 0x1ff;
                let pd1_e = self.rd64(pd1 + pd1_idx * 8);
                if pd1_e == 0 {
                    cur_va += region;
                    rem -= region;
                    continue;
                }
                let pd0 = if pd1_e == SPARSE_PDE {
                    if region == 0x2000_0000 {
                        self.wr64(pd1 + pd1_idx * 8, 0);
                        self.invalidate_pd0_cache_va(root, cur_va);
                        cur_va += region;
                        rem -= region;
                        continue;
                    }
                    Some(self.ensure_pd0(root, cur_va)?)
                } else {
                    let pd0 = self.pde_target(pd1_e);
                    // the walk below looks the table up again (`find_pd0`), as the next free in the region does
                    if let Some(table) = pd0
                        && region < 0x2000_0000
                    {
                        self.remember_pd0(root, cur_va, table);
                    }
                    pd0
                };
                // A whole region under a PD0 table of `root`'s is left with nothing in it: its tables are detached
                // (freed once the caller has invalidated the TLB, `retire_detached_tables`) and the 512 MiB entry
                // cleared, so the next reservation over it is one write (stock releases a table that holds nothing,
                // `_mmuWalkPdeRelease`; stock divergence SD-108).
                let release = region == 0x2000_0000
                    && pd1_e != SPARSE_PDE
                    && pd0.is_some_and(|t| self.vas_page_tracked(root, t));
                (pd0, release.then_some(pd1 + pd1_idx * 8))
            };
            let release = release_at.is_some();
            let mut all_released = true;
            let region_start = cur_va;
            let region_end = cur_va + region;
            while cur_va < region_end {
                let step = (region_end - cur_va).min(0x20_0000 - (cur_va & 0x1f_ffff));
                let slot = pd0.map(|pd0| {
                    let idx = (cur_va >> 21) & 0xff;
                    let ahead = ((cur_va & 0x1f_ffff) + (region_end - cur_va)).div_ceil(0x20_0000);
                    let (low, high) = slots.get(self, pd0, idx, ahead);
                    (pd0 + idx * 16, low, high)
                });
                let released = release && slot.is_some_and(|(entry, low, high)| self.release_slot(root, entry, low, high));
                if !released {
                    all_released = false;
                    self.unsparsify_slot(root, slot, cur_va, step)?;
                }
                cur_va += step;
                rem -= step;
            }
            if let Some(entry) = release_at
                && all_released
                && let Some(table) = pd0
            {
                self.release_pd0(root, entry, region_start, table, 0);
            }
        }
        Ok(())
    }

    /// Writes `fill` (0 or [`SPARSE_PDE`]) to the 512 MiB entry at `pd1_entry`, which points to `pd0`, the PD0 table
    /// of the region at `va`, and detaches `pd0` ([`Self::detach_vas_page`]). The caller has seen to it that no slot of
    /// `pd0` holds anything `fill` does not stand for. `false`, with nothing changed, when `pd0` is not a table of
    /// `root`'s or there is no room to detach it.
    #[inline(never)]
    fn release_pd0(&mut self, root: u64, pd1_entry: u64, va: u64, pd0: u64, fill: u64) -> bool {
        if !self.vas_page_tracked(root, pd0) || !self.reserve_detached(root, 1) {
            return false;
        }
        self.wr64(pd1_entry, fill);
        self.invalidate_pd0_cache_va(root, va);
        self.detach_vas_page(root, pd0)
    }

    /// Clears the PD0 entry at `entry` (words `low`, `high`) of a whole 2 MiB slot being freed, and detaches the page
    /// tables it points to ([`Self::detach_vas_page`]). `false`, with nothing changed, when one of them is not a table of
    /// `root`'s or there is no room to detach them.
    #[inline(never)]
    fn release_slot(&mut self, root: u64, entry: u64, low: u64, high: u64) -> bool {
        // a 2 MiB page or a sparse entry points to no table
        let big = self.pde_target(low);
        let small = self.pde_target(high);
        if big.is_some_and(|t| !self.vas_page_tracked(root, t))
            || small.is_some_and(|t| !self.vas_page_tracked(root, t))
            || !self.reserve_detached(root, usize::from(big.is_some()) + usize::from(small.is_some()))
        {
            return false;
        }
        if low != 0 {
            self.wr64(entry, 0);
        }
        if high != 0 {
            self.wr64(entry + 8, 0);
        }
        // a table is zeroed again when it is next allocated
        for t in [big, small].into_iter().flatten() {
            self.detach_vas_page(root, t);
        }
        true
    }

    /// [`Self::unsparsify_range`] for `[va, va + len)` inside one 2 MiB slot: `slot` is its PD0 entry's address and its
    /// low and high words (`None`: the 512 MiB entry is not a directory).
    #[inline(never)]
    fn unsparsify_slot(&mut self, root: u64, slot: Option<(u64, u64, u64)>, va: u64, len: u64) -> Result<(), i32> {
        if let Some((entry, low, high)) = slot {
            if low == SPARSE_PDE && high == 0 {
                if (va & 0x1f_ffff) == 0 && len == 0x20_0000 {
                    self.wr64(entry, 0);
                } else {
                    let pt_idx = (va >> 12) & 0x1ff;
                    let pd0 = entry - ((va >> 21) & 0xff) * 16;
                    let small_pt = self.prepare_small_pt_seen(root, pd0, va, pt_idx, len >> 12, (low, high))?;
                    self.zero_ptes(small_pt, pt_idx, len >> 12);
                }
                return Ok(());
            }
        }
        self.unmap4k_range_seen(root, va, len >> 12, false, slot)
    }

    /// Splits the 2 MiB leaf or 64 KiB entry that `end`, the end of an MMU v2 range to unmap, cuts through. The
    /// translations stay the same. `keep_sparse`: a sparse 64 KiB entry stays whole.
    /// `seen`: a slot's PD0 entry address and words the caller has read and not written since. Returns the PD0 entry
    /// address of the end's slot when it wrote that slot, and when it did not, what it read of it ([`EndSlotWords`]).
    #[inline(never)]
    fn split_unmap_end(
        &mut self,
        root: u64,
        end: u64,
        keep_sparse: bool,
        seen: Option<(u64, u64, u64)>,
    ) -> Result<(Option<u64>, Option<EndSlotWords>), i32> {
        let pt_idx = (end >> 12) & 0x1ff;
        if pt_idx == 0 {
            return Ok((None, None));
        }
        let Some(pd0) = self.find_pd0(root, end) else {
            return Ok((None, None));
        };
        let entry = pd0 + ((end >> 21) & 0xff) * 16;
        let low = match seen {
            Some((at, low, _)) if at == entry => low,
            _ => self.rd64(entry),
        };
        let mut cut = (low & 1) != 0;
        let mut big = None;
        if !cut && (low >> 1) & 3 != 0 && pt_idx & 0xf != 0 {
            let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
            let at = big_pt + (pt_idx >> 4) * 8;
            let value = self.rd64(at);
            big = Some((at, value));
            cut = (value & 1) != 0 || (value == SPARSE_PTE && !keep_sparse);
        }
        if cut {
            self.prepare_small_pt_with_pd0(root, pd0, end, pt_idx, 1)?;
            return Ok((Some(entry), None));
        }
        Ok((None, Some(EndSlotWords { entry, low, big })))
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` across 2 MiB leaf PTEs,
    /// 64 KiB Big-PTs, and 4 KiB Small-PTs (demoting cleanly on partial unmaps). When
    /// `restore_sparse` is true, unmapped entries revert to `SPARSE_PTE` (`0x8`) instead of `0`.
    /// Propagates demotion allocation errors on partial unmaps while keeping whole-leaf clears
    /// allocation-free. After such an error the whole range is still mapped: only the pages the range's ends cut
    /// through need a table, the end's is made first and the start's before the first clear. `EINVAL`, with nothing
    /// changed, for a range whose end is not a 64-bit address.
    #[inline(never)]
    pub fn unmap4k_range_opt(
        &mut self,
        root: u64,
        va: u64,
        pages_n: u64,
        restore_sparse: bool,
    ) -> Result<(), i32> {
        self.unmap4k_range_seen(root, va, pages_n, restore_sparse, None)
    }

    /// [`Self::unmap4k_range_opt`], given in `seen` the PD0 entry address and the two words of a slot (the range's
    /// first) the caller has read and not written since. Each slot is visited once, the end's last, and a visit writes
    /// only its own slot, so what was read of the first slot, and of the end's slot by [`Self::split_unmap_end`] when
    /// it wrote nothing there, is current when the walk reaches it: those words are not read again (#2506).
    #[inline(never)]
    fn unmap4k_range_seen(
        &mut self,
        root: u64,
        va: u64,
        pages_n: u64,
        restore_sparse: bool,
        seen: Option<(u64, u64, u64)>,
    ) -> Result<(), i32> {
        // An empty range has no end to split at.
        if pages_n == 0 {
            return Ok(());
        }
        let end = pages_n
            .checked_mul(0x1000)
            .and_then(|bytes| va.checked_add(bytes))
            .ok_or(EINVAL)?;
        if self.v3 {
            let fill = if restore_sparse {
                mmu_v3::make_sparse_pte()
            } else {
                0
            };
            let mut v3t = V3RootTables { mem: self, root };
            return fw::v3_set_4k(&mut v3t, root, va, pages_n, false, |_, _| fill)
                .map_err(|_| ENOMEM);
        }
        let (cut_at, end_words) = self.split_unmap_end(root, end, restore_sparse, seen)?;
        // A cut wrote the end's slot: what the caller read of that slot is stale.
        let seen = seen.filter(|&(at, ..)| cut_at != Some(at));
        let fill_val = if restore_sparse { SPARSE_PTE } else { 0 };
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0: Option<u64> = None;
        // The tables an unmap leaves with nothing in them are detached (freed once the caller has invalidated the
        // TLB, `retire_detached_tables`) as far as the unmap itself shows them empty: those of a 2 MiB slot it covers
        // whole, and the PD0 table of a 512 MiB region it covers whole when every slot ends up empty. Stock releases
        // every table whose counts reach zero (`_mmuWalkPdeRelease`); stock divergence SD-108.
        let mut pd0_tracked = false;
        let mut empty_region: Option<u64> = None;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0_opt = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.find_pd0(root, cur_va);
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                pd0_tracked = !restore_sparse && p.is_some_and(|t| self.vas_page_tracked(root, t));
                p
            };
            if cur_va & 0x1fff_ffff == 0 {
                empty_region = pd0_opt.filter(|_| pd0_tracked);
            }
            let mut slot_empty = false;
            if let Some(pd0) = pd0_opt {
                let slot_off = ((cur_va >> 21) & 0xff) * 16;
                let at = pd0 + slot_off;
                let seen_here = seen.filter(|s| s.0 == at);
                let low = match (seen_here, end_words) {
                    (Some((_, low, _)), _) => low,
                    (None, Some(w)) if w.entry == at => w.low,
                    _ => self.rd64(at),
                };
                let high = match seen_here {
                    Some((_, _, high)) => high,
                    None => self.rd64(at + 8),
                };
                if (low & 1) != 0 {
                    if pt_idx == 0 && chunk == 512 {
                        self.wr64(pd0 + slot_off, fill_val);
                    } else {
                        let small_pt = self.demote_2m_to_4k(root, pd0, slot_off)?;
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                } else {
                    let mut created_small = false;
                    if (low >> 1) & 3 != 0 {
                        let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
                        let b0 = pt_idx >> 4;
                        let b1 = (pt_idx + chunk - 1) >> 4;
                        for bi in b0..=b1 {
                            let b_start = bi * 16;
                            let b_end = b_start + 16;
                            let u_start = pt_idx.max(b_start);
                            let u_end = (pt_idx + chunk).min(b_end);
                            if u_start == b_start && u_end == b_end {
                                self.wr64(big_pt + bi * 8, if high == 0 { fill_val } else { 0 });
                            } else {
                                let entry = match end_words.and_then(|w| w.big) {
                                    Some((at, value)) if at == big_pt + bi * 8 => value,
                                    _ => self.rd64(big_pt + bi * 8),
                                };
                                if (entry & 1) != 0 {
                                    let small_pt = self
                                        .pde_child(root, pd0, slot_off + 8, false)
                                        .ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                                    self.fill_ptes(small_pt, u_start, u_end - u_start, fill_val);
                                } else if entry == SPARSE_PTE && !restore_sparse {
                                    let small_pt = self
                                        .pde_child(root, pd0, slot_off + 8, false)
                                        .ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.fill_ptes(small_pt, b_start, 16, SPARSE_PTE);
                                    self.wr64(big_pt + bi * 8, 0);
                                    self.zero_ptes(small_pt, u_start, u_end - u_start);
                                }
                            }
                        }
                    }
                    let cur_high = if high != 0 {
                        high
                    } else if created_small {
                        self.rd64(pd0 + slot_off + 8)
                    } else {
                        0
                    };
                    if (cur_high >> 1) & 3 != 0 {
                        let small_pt = ((cur_high >> 8) & ((1 << 46) - 1)) << 12;
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                }
                // A whole slot written invalid: every entry of its tables is 0 now. A sparse slot stays sparse.
                if pd0_tracked && pt_idx == 0 && chunk == 512 {
                    slot_empty = if (low & 1) != 0 {
                        high == 0
                    } else {
                        low != SPARSE_PDE
                            && ((low == 0 && high == 0) || self.release_slot(root, pd0 + slot_off, low, high))
                    };
                }
            }
            if !slot_empty {
                empty_region = None;
            }
            done += chunk;
            if let Some(pd0) = empty_region
                && (cur_va + (chunk << 12)) & 0x1fff_ffff == 0
            {
                empty_region = None;
                if let Some(pd1) = self.find_pd1(root, cur_va) {
                    let entry = pd1 + ((cur_va >> 29) & 0x1ff) * 8;
                    if self.pde_target(self.rd64(entry)) == Some(pd0) {
                        self.release_pd0(root, entry, cur_va & !0x1fff_ffff, pd0, 0);
                    }
                }
            }
        }
        Ok(())
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` to `0` (`INVALID`).
    #[inline(never)]
    pub fn unmap4k_range(&mut self, root: u64, va: u64, pages_n: u64) -> Result<(), i32> {
        self.unmap4k_range_opt(root, va, pages_n, false)
    }

    /// `va`'s small-page entry in the space `root`, read-only (`fw::walk_4k`).
    #[inline(never)]
    pub fn probe4k(&self, root: u64, va: u64) -> (u32, u64, u64) {
        let (dirs, n) = self.dirs(va);
        fw::walk_4k(&dirs[..n], root, va, |a| self.rd64(a), |e| self.pde_target(e))
    }

    /// Clears one 4 KiB PTE at `va` in the kernel-managed space `root` if mapped.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn unmap4k(&mut self, root: u64, va: u64) {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                let Some(child) = self.pde_target(self.rd64(pt + off)) else {
                    return;
                };
                pt = child;
            }
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, 0);
        } else {
            let _ = self.unmap4k_range(root, va, 1);
        }
    }

    /// `GspStaticConfigInfo.engineCaps` by `NV2080_ENGINE_TYPE` (on an RTX 3090: GR0 1, COPY0..4 9..0xd, NVDEC0
    /// 0x13, NVENC0 0x1b, SW 0x22, SEC2 0x26, OFA 0x33). On the RTX 3090 NVIDIA's kernel side exposes all but SEC2 and
    /// COPY4 (its GET_ENGINES_V2 and CE_GET_ALL_CAPS answers on that card; CE4 work faults with RC 71 when a client
    /// uses it); with `ce_class_db` the rule is `ExposurePolicy::ClassDatabase` (SEC2 only with `sec2_class`).
    pub fn exposed_engines(&self) -> nv_rs_core::gpu::gsp_split_turing::ExposedEngines {
        use nv_rs_core::gpu::gsp_split_turing::{ExposedEngines, ExposurePolicy};
        let policy = if self.ce_class_db {
            ExposurePolicy::ClassDatabase {
                stubbed_ce_mask: self.ce_stubbed,
                sec2_class: self.sec2_class,
            }
        } else {
            ExposurePolicy::LegacySplit
        };
        ExposedEngines::from_report(&self.info.engine_caps, policy)
    }
}

/// PD0 slots read ahead: the low and high words of up to [`Pd0Slots::SLOTS`] consecutive 2 MiB slots of one PD0
/// table, read in one [`Ga10xMem::rd64_block`] by a walk that visits them in order. The walk writes only the slot it
/// is on, so the others stay valid; it calls [`Pd0Slots::forget`] before it visits a slot again.
struct Pd0Slots {
    pd0: u64,
    first: u64,
    n: u64,
    /// `words[..2 * n]` are written.
    words: [core::mem::MaybeUninit<u64>; 2 * Pd0Slots::SLOTS as usize],
}

impl Pd0Slots {
    /// Eight slots are two 64-byte lines.
    const SLOTS: u64 = 8;

    fn new() -> Self {
        Self {
            pd0: 0,
            first: 0,
            n: 0,
            words: [const { core::mem::MaybeUninit::uninit() }; 2 * Self::SLOTS as usize],
        }
    }

    fn forget(&mut self) {
        self.n = 0;
    }

    /// The low and high words of `slot` in the table `pd0`; on a miss it reads up to `ahead` slots from `slot`
    /// (`ahead` counts `slot` itself; the walk will visit them).
    fn get(&mut self, mem: &Ga10xMem, pd0: u64, slot: u64, ahead: u64) -> (u64, u64) {
        if self.pd0 != pd0 || slot < self.first || slot >= self.first + self.n {
            let n = ahead.clamp(1, Self::SLOTS).min(256 - slot);
            mem.rd64_block(pd0 + slot * 16, &mut self.words[..(2 * n) as usize]);
            self.pd0 = pd0;
            self.first = slot;
            self.n = n;
        }
        let i = (2 * (slot - self.first)) as usize;
        // SAFETY: `slot` is in `[first, first + n)`, so `i + 1 < 2 * n`, and `rd64_block` wrote `words[..2 * n]`.
        unsafe { (self.words[i].assume_init(), self.words[i + 1].assume_init()) }
    }
}

/// What [`Ga10xMem::split_unmap_end`] read of the 2 MiB slot an unmap's end cuts through and left unwritten: the slot's
/// PD0 entry address, its low word, and the 64 KiB entry it read there (address, value).
#[derive(Clone, Copy)]
struct EndSlotWords {
    entry: u64,
    low: u64,
    big: Option<(u64, u64)>,
}

struct V3RootTables<'a> {
    mem: &'a mut Ga10xMem,
    root: u64,
}

impl fw::V3Tables for V3RootTables<'_> {
    fn rd64(&self, pa: u64) -> u64 {
        Ga10xMem::rd64(self.mem, pa)
    }
    fn wr64(&mut self, pa: u64, v: u64) {
        Ga10xMem::wr64(self.mem, pa, v)
    }
    fn alloc_table(&mut self) -> Option<u64> {
        self.mem.alloc_vas_page(self.root)
    }
    fn tables_in_vidmem(&self) -> bool {
        !self.mem.zero_fb
    }
}

/// A heap buffer for one GSP-RM parameter block (kept off the stack).
pub(crate) fn params(len: usize) -> Result<Bytes, i32> {
    Bytes::zeroed(len.max(16))
}

impl fw::Bar1RootIo for Ga10xMem {
    fn read_reg(&self, reg: u32) -> u32 {
        self.regs.rd(reg)
    }

    fn write_reg(&self, reg: u32, value: u32) {
        self.regs.wr(reg, value)
    }

    fn flush_writes(&self) {
        unsafe { nv_rs_pci_context_wc_flush() }
    }

    fn flush_fb(&mut self) -> Result<(), i32> {
        self.fb_flush()
    }

    fn read_fb32(&self, addr: u64) -> u32 {
        self.rd32(addr)
    }

    fn read_root(&self, addr: u64) -> u64 {
        self.rd64(addr)
    }

    fn write_root(&self, addr: u64, entry: u64) {
        self.wr64(addr, entry)
    }

    fn poll_bind(&self, done: impl FnMut() -> bool) -> bool {
        crate::ga10x_gsp::poll_busy(200_000, done)
    }

    fn invalidate_wait(&self) -> Result<(), i32> {
        Ga10xMem::invalidate_wait(self)
    }
}

impl fw::Bar1RootIo for Ga10xGpu {
    fn read_reg(&self, reg: u32) -> u32 {
        self.mem.regs.rd(reg)
    }

    fn write_reg(&self, reg: u32, value: u32) {
        self.mem.regs.wr(reg, value)
    }

    fn flush_writes(&self) {
        // SAFETY: `nv_rs_pci_context_wc_flush` is a stateless CPU write-combining barrier with no pointer arguments or preconditions.
        unsafe { nv_rs_pci_context_wc_flush() }
    }

    fn flush_fb(&mut self) -> Result<(), i32> {
        self.fb_flush()
    }

    fn read_fb32(&self, addr: u64) -> u32 {
        self.mem.rd32(addr)
    }

    fn read_root(&self, addr: u64) -> u64 {
        self.mem.rd64(addr)
    }

    fn write_root(&self, addr: u64, entry: u64) {
        self.mem.wr64(addr, entry)
    }

    fn poll_bind(&self, done: impl FnMut() -> bool) -> bool {
        crate::ga10x_gsp::poll_busy(200_000, done)
    }

    fn invalidate_wait(&self) -> Result<(), i32> {
        self.mem.invalidate_wait()
    }
}

impl fw::Bar1RoundtripIo for Ga10xGpu {
    fn bar1_map(&mut self, bar1_va: u64, bytes: u64) -> i32 {
        // SAFETY: `self.mem.regs.0` is the live PCI adapter handle; `nv_rs_pci_bar1_map` validates alignment and BAR1 bounds.
        unsafe { nv_rs_pci_bar1_map(self.mem.regs.0, bar1_va, bytes) }
    }

    fn bar1_unmap(&mut self) {
        // SAFETY: `self.mem.regs.0` is the live PCI adapter handle; `nv_rs_pci_bar1_unmap` unmaps any active BAR1 window.
        unsafe { nv_rs_pci_bar1_unmap(self.mem.regs.0) }
    }

    fn bar1_read32(&mut self, offset: u64, value: &mut u32) -> i32 {
        // SAFETY: `self.mem.regs.0` is the live PCI adapter handle and `value` is a valid mutable `u32`; `nv_rs_pci_bar1_read32` checks `p->bar1` and bounds.
        unsafe { nv_rs_pci_bar1_read32(self.mem.regs.0, offset, value) }
    }

    fn bar1_write32(&mut self, offset: u64, value: u32) -> i32 {
        // SAFETY: `self.mem.regs.0` is the live PCI adapter handle; `nv_rs_pci_bar1_write32` checks `p->bar1` and bounds.
        unsafe { nv_rs_pci_bar1_write32(self.mem.regs.0, offset, value) }
    }

    fn bar0_read32(&mut self, phys: u64) -> u32 {
        self.mem.rd32(phys)
    }

    fn bar0_write32(&mut self, phys: u64, value: u32) {
        self.mem.wr32(phys, value);
    }

    fn flush_fb(&mut self) -> Result<(), i32> {
        self.fb_flush()
    }
}

impl crate::bar1_dynamic_hw::DynBar1Io for Ga10xMem {
    fn hw_live(&self) -> bool {
        self.bar1_hw_live()
    }

    fn read64_checked(&self, phys: u64) -> Result<u64, nv_rs_abi::NvStatus> {
        self.try_rd64(phys)
    }

    fn write64_checked(&self, phys: u64, value: u64) -> Result<(), (nv_rs_abi::NvStatus, bool)> {
        self.try_wr64(phys, value)
    }

    fn alloc_pt_page(&mut self) -> Option<u64> {
        self.alloc_top(0x1000, 0x1000)
    }

    fn free_pt_page(&mut self, phys: u64) {
        self.free(phys, 0x1000);
    }

    fn invalidate_bar1(&self, pde3: u64) -> Result<(), nv_rs_abi::NvStatus> {
        use nv_rs_core::rmapi::status;
        if self.regs.0.is_null() || pde3 == 0 {
            return Err(status::INVALID_STATE);
        }
        let map_err = |e: i32| {
            if e == ETIMEDOUT {
                status::TIMEOUT
            } else {
                status::INVALID_STATE
            }
        };
        self.fb_flush().map_err(map_err)?;
        self.invalidate_locked(|| self.bar1_invalidate.issue(self, pde3)).map_err(map_err)?;
        self.fb_flush().map_err(map_err)?;
        Ok(())
    }
}

/// R580 kmemsysCacheOp_GH100 / kmemsysDoCacheOp_GH100, FB_CACHE_SYSTEM_MEMORY.
/// Each read starts one operation. Wait for its ticket before the next
/// read. The VF register pair is relative to FULL_PHYS_OFFSET (dev_vm.h).
fn evict_sysmem_l2(mut read: impl FnMut(u32) -> u32) -> bool {
    const FLUSH_DIRTY: u32 = 0x10_f810;
    const INVALIDATE_SYSMEM: u32 = 0xb8_0000 + 0x0f10;
    for reg in [fw::XAL_UFLUSH_FB_FLUSH, FLUSH_DIRTY, INVALIDATE_SYSMEM] {
        if !fw::xal_fb_flush_wait(
            read(reg),
            || read(reg + 4),
            crate::ga10x_gsp::now_ns,
            || crate::ga10x_gsp::busy_us(1),
        ) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_close(pci: *mut c_void) -> i32;
    }

    #[test]
    fn zero_fb_eviction_orders_tickets_and_stops_on_bus_loss() {
        let expected = [
            0x10f800, 0x10f804, 0x10f804, 0x10f810, 0x10f814, 0x10f814,
            0xb80f10, 0xb80f14, 0xb80f14,
        ];
        for fail_at in 0..=expected.len() {
            let mut i = 0;
            let ok = evict_sysmem_l2(|reg| {
                assert_eq!(reg, expected[i]);
                let value = if i == fail_at { u32::MAX } else { [7, 0x8000_0007, 8][i % 3] };
                i += 1;
                value
            });
            assert_eq!(ok, fail_at == expected.len());
            assert_eq!(i, (fail_at + 1).min(expected.len()));
        }
    }

    unsafe extern "C" {
        /// The kernel-unit fixture's register window on or off (`tests/kernel-unit`).
        fn fixture_gsp_regs(on: bool);
        /// Whether the fixture's register at `offset` was read or written since the window was last switched on.
        fn fixture_gsp_reg_touched(offset: u64) -> bool;
    }

    /// A 64 KiB area at 16 MiB (16 pages, one bitmap word, 8 KiB headroom) with nothing lent.
    fn small_area() -> Ga10xMem {
        // SAFETY: an all-zero Ga10xMem is valid (no area, no chunks); the fields the tests use are set here.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.map = crate::ga10x_gsp::alloc_zeroed(8).cast();
        assert!(!mem.map.is_null());
        mem.int_floor = 16 << 20;
        mem.int_top = mem.int_floor + 0x1_0000;
        mem.int_pages = 16;
        assert_eq!(mem.ctx_headroom(), 0x2000);
        mem
    }

    #[test]
    fn a_sleep_walks_the_pages_in_use() {
        // SAFETY: a fixture switch without arguments; the kernel-unit tests run on one thread.
        unsafe { fixture_gsp_regs(true) };
        let mut mem = small_area();
        assert_eq!(mem.used_page_from(0), None);
        mem.set_bits(2, 2, true);
        mem.set_bits(15, 1, true);
        let mut at = 0;
        let mut pages = std::vec::Vec::new();
        while let Some(page) = mem.used_page_from(at) {
            pages.push((page - mem.int_floor) >> 12);
            at = page + 0x1000;
        }
        assert_eq!(pages, [2, 3, 15]);
        crate::ga10x_gsp::free(mem.map.cast());
    }

    #[test]
    fn context_buffers_go_to_lent_chunks_first_and_leave_the_area_its_headroom() {
        // SAFETY: a fixture switch without arguments; the kernel-unit tests run on one thread.
        unsafe { fixture_gsp_regs(true) };
        let mut mem = small_area();
        let lent = 1u64 << 30;

        // Nothing lent: the area serves context buffers to its last page, and a chunk is wanted.
        assert!(mem.spill_wanted(&[1 << 20]));
        assert_eq!(mem.alloc_ctx(0x2_0000, 0x1000), None);
        let whole = mem.alloc_ctx(0x1_0000, 0x1000).unwrap();
        assert_eq!(whole, mem.int_floor);
        mem.free(whole, 0x1_0000);
        // Chunks must be 2 MiB aligned and outside the area.
        assert!(!mem.spill_add(lent + 0x1000, 1));
        assert!(!mem.spill_add(mem.int_floor - 0x20_0000, 1));
        assert!(!mem.spill_add(0, 1));
        assert!(mem.spill_add(lent, 7));
        assert!(!mem.spill_wanted(&[1 << 20]));

        // With a chunk lent, context buffers go there, zeroed and aligned; everything else stays in the area.
        let small = mem.alloc_ctx(0x8000, 0x1000).unwrap();
        assert_eq!(small, lent);
        let big = mem.alloc_ctx(0x2_0000, 0x1000).unwrap();
        assert_eq!(big, lent + 0x8000);
        let aligned = mem.alloc_ctx(0x1000, 0x1_0000).unwrap();
        assert_eq!(aligned, lent + 0x3_0000);
        let table = mem.alloc(0x1000, 0x1000).unwrap();
        assert_eq!(table, mem.int_floor);
        assert_eq!(mem.spill_used, 0x2_9000);
        assert_eq!(mem.int_used, 0x1000);

        // A chunk in use is never taken back; freed pages return to it, a double free changes nothing.
        assert_eq!(mem.spill_take_empty(&[]), None);
        mem.free(big, 0x2_0000);
        mem.free(big, 0x2_0000);
        assert_eq!(mem.spill_used, 0x9000);
        assert_eq!(mem.alloc_ctx(0x1_0000, 0x1000), Some(lent + 0x8000));
        mem.free(lent + 0x8000, 0x1_0000);
        mem.free(aligned, 0x1000);
        mem.free(small, 0x8000);
        assert_eq!(mem.spill_used, 0);
        // Empty: given back only once the area alone holds the buffers and keeps its headroom
        // (15 pages free: 16 + 2 do not fit, 4 + 2 do).
        assert_eq!(mem.spill_take_empty(&[0x1_0000]), None);
        assert_eq!(mem.spill_take_empty(&[0x4000]), Some(7));
        assert_eq!(mem.spill_take_empty(&[]), None);

        // A full chunk: context buffers take the area only down to its headroom; page tables still get it.
        assert!(mem.spill_add(lent, 8));
        assert_eq!(mem.alloc_ctx(SPILL_CHUNK, 0x1000), Some(lent));
        let a = mem.alloc_ctx(0xc000, 0x1000).unwrap();
        assert_eq!(a, mem.int_floor + 0x1000);
        assert_eq!(mem.int_free(), 0x3000);
        assert_eq!(mem.alloc_ctx(0x2000, 0x1000), None);
        assert!(mem.alloc(0x2000, 0x1000).is_some());

        // At most SPILL_SLOTS chunks; spill_take_all hands every token back.
        assert_eq!(mem.spill_take_all()[0], 8);
        for i in 0..SPILL_SLOTS as u64 {
            assert!(mem.spill_add(lent + i * SPILL_CHUNK, 100 + i));
        }
        assert!(!mem.spill_add(lent + 8 * SPILL_CHUNK, 200));
        assert!(!mem.spill_wanted(&[u64::MAX]));
        assert_eq!(mem.alloc_ctx(SPILL_CHUNK, 0x1000), Some(lent));
        let tokens = mem.spill_take_all();
        assert_eq!(tokens, core::array::from_fn(|i| 100 + i as u64));
        assert_eq!(mem.spill_used, 0);
        mem.fini();
        // SAFETY: as above.
        unsafe { fixture_gsp_regs(false) };
    }

    #[test]
    fn a_fragmented_area_wants_a_chunk_though_its_free_bytes_would_do() {
        // SAFETY: a fixture switch without arguments; the kernel-unit tests run on one thread.
        unsafe { fixture_gsp_regs(true) };
        let mut mem = small_area();
        // fill the area a page at a time, then free two of every four: 8 pages (32 KiB) free, in runs of two
        let held: [u64; 16] = core::array::from_fn(|_| mem.alloc(0x1000, 0x1000).unwrap());
        for (i, &pa) in held.iter().enumerate() {
            if i % 4 < 2 {
                mem.free(pa, 0x1000);
            }
        }
        assert_eq!(mem.int_free(), 0x8000);
        // SAFETY: `map` points at the area's one bitmap word, allocated in `small_area`.
        let before = unsafe { *mem.map };
        // three runs of two fit above the two-page headroom; a fourth would eat into it, a four-page run is nowhere
        assert!(mem.fits(&[0x2000, 0x2000, 0x2000], false));
        assert!(!mem.fits(&[0x2000; 4], false));
        assert!(!mem.fits(&[0x4000], false));
        // SAFETY: as above.
        assert_eq!(unsafe { *mem.map }, before, "a trial placement leaves nothing marked");
        assert!(mem.spill_wanted(&[0x4000]));
        assert!(mem.spill_add(1 << 30, 9));
        assert!(!mem.spill_wanted(&[0x4000, 0x4000]));
        assert!(mem.fits(&[0x4000, 0x2000], true));
        // empty, but the area alone still cannot hold the buffer: kept
        assert_eq!(mem.spill_take_empty(&[0x4000]), None);
        assert_eq!(mem.spill_take_empty(&[0x2000]), Some(9));
        mem.fini();
        // SAFETY: as above.
        unsafe { fixture_gsp_regs(false) };
    }

    #[test]
    fn zero_fb_sysmem_pool_init_vas_map_probe_and_teardown() {
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        let mut sys = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys.open(pci, 0x10000).expect("open test syspool");

        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        let info = fw::StaticInfo {
            fb_length: 0,
            heap_base: 0,
            heap_limit: 0,
            ..Default::default()
        };
        // A 4 KiB GR request on a 64 KiB host must satisfy both alignments.
        for align in [0, 0x800, 0x3000] {
            assert_eq!(sys.alloc_dma_buf_aligned(&mut mem.sys_pool, 0x1000, align), Err(EINVAL));
        }
        for align in [0x1000, 0x10000] {
            sys.alloc_dma_buf_aligned(&mut mem.sys_pool, 0x1000, align).unwrap();
            assert_eq!(mem.sys_pool.backing.alignment, 0x10000);
            assert_eq!(mem.sys_pool.addr() & 0xffff, 0);
            sys.free_dma_buf(&mut mem.sys_pool);
        }
        mem.init_zero_fb_sized(pci, info, true, false, &mut sys, 1 << 20)
            .expect("init_zero_fb");
        assert!(mem.zero_fb);
        assert_eq!(mem.sys_pool.backing.alignment, 0x10000);
        assert_eq!(mem.bar1_mapped, 0);
        assert_eq!(mem.bar1_doorbell, 0);
        assert!(mem.client_base > mem.client_last);
        assert!(mem.int_floor != 0);
        assert_eq!(mem.int_top - mem.int_floor, 1 << 20);

        // Allocation, fill, read/write, and out-of-range refusal stay inside sysmem pool.
        let buf = mem.alloc(0x2000, 0x1000).expect("alloc from zero_fb pool");
        mem.fill(buf, 0xdead_beef, 0x2000).expect("fill zero_fb buf");
        assert_eq!(mem.rd32(buf), 0xdead_beef);
        assert_eq!(mem.try_rd32(buf + 0x1ffc), Ok(0xdead_beef));
        assert_eq!(mem.try_rd32(0), Err(EINVAL));
        // No usable XAL transport: a retired channel cannot be recycled.
        let used = mem.int_used;
        mem.retire_channel_pages(&[(buf, 0x2000)]);
        assert_eq!(mem.int_used, used);
        let next = mem.alloc(0x1000, 0x1000).unwrap();
        assert_ne!(next, buf);
        mem.free(next, 0x1000);
        mem.free(buf, 0x2000);

        // Page tables come from the window only, from its top down, zeroed, until it is full.
        assert_eq!(mem.alloc_pt(), None);
        let (free, top) = (mem.int_used, mem.int_top);
        mem.pt_wc = true;
        mem.pt_wc_floor = top - (70 << 12);
        mem.fill(top - 0x1000, u32::MAX, 0x1000).unwrap();
        for i in 1..=70u64 {
            let page = mem.alloc_pt().expect("a page in the window");
            assert_eq!(page, top - (i << 12));
            assert_eq!(mem.rd32(page + 0xffc), 0);
        }
        assert_eq!(mem.alloc_pt(), None);
        mem.free(top - 0x5000, 0x1000);
        assert_eq!(mem.alloc_pt(), Some(top - 0x5000));
        mem.free(top - (70 << 12), 70 << 12);
        assert_eq!(mem.int_used, free);
        mem.pt_wc = false;

        // Server-reserved VAS PDEs use GMMU_APERTURE_SYS_COH (4) and coherent-sysmem v3 PDEs.
        let mut params = [0u8; 0xb8];
        let root = mem.vas_server_pdes(&mut params).expect("vas_server_pdes");
        assert_eq!(fw::rd32(&params, 0x20), Ok(5));
        for i in 0..5 {
            assert_eq!(fw::rd32(&params, 0x28 + 24 * i + 16), Ok(4));
        }

        // A VA space's tables come from the window while it has a free page, then from the rest of the area.
        mem.pt_wc = true;
        mem.pt_wc_floor = top - (2 << 12);
        assert_eq!(mem.alloc_vas_page(root), Some(top - 0x1000));
        assert_eq!(mem.alloc_vas_page(root), Some(top - 0x2000));
        let rest = mem.alloc_vas_page(root).expect("a page below the window");
        assert!(rest < top - (2 << 12));
        mem.pt_wc = false;

        // Map a 4 KiB coherent sysmem page in the v3 page tree and verify PDE + PTE via probe4k.
        let va = 0x1000_0000u64;
        let target_dma = 0x2_0000_4000u64;
        mem.map4k_range_sysmem(root, va, &[target_dma], 0)
            .expect("map4k_range_sysmem on zero_fb");
        let pd4_entry = mem.rd64(root);
        assert_eq!(
            pd4_entry & mmu_v3::PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY,
            mmu_v3::PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        );
        let (lvl, pte, _) = mem.probe4k(root, va);
        assert_eq!(lvl, 5);
        assert_ne!(pte & mmu_v3::PTE_VALID_TRUE, 0);
        assert_eq!((pte >> 1) & 3, 2); // coherent sysmem aperture

        // `fini()` releases CPU bitmap and clears `sys_cpu` while retaining `sys_pool` until GSP stop.
        mem.fini();
        assert!(mem.sys_pool.live);
        assert_eq!(mem.try_rd32(root), Err(EINVAL));
        mem.free_sys_pool_after_gsp_stop(&mut sys);
        assert!(!mem.sys_pool.live);
        assert!(sys.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn sparsify_range_fills_only_its_own_entries_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // One 2 MiB slot holding a neighbour's 4 KiB pages on both sides of a sparse range that starts off a 64 KiB
        // boundary (Small-PT entries) and runs past one (whole 64 KiB groups, still in the Small-PT).
        let slot = 0x1_0000_0000u64;
        for i in [0u64, 1, 2, 0x25, 0x26] {
            mem.map4k(root, slot + (i << 12), 0x2000_0000 + (i << 12), false).unwrap();
        }
        mem.sparsify_range(root, slot + 0x3000, 0x22000).unwrap();
        for i in 0..0x28u64 {
            let pte = mem.probe4k(root, slot + (i << 12)).1;
            match i {
                0..=2 | 0x25 | 0x26 => assert_eq!(pte, ((0x2000_0000 + (i << 12)) >> 4) | 1, "mapped page {i:#x}"),
                3..=0x24 => assert_eq!(pte, SPARSE_PTE, "sparse page {i:#x}"),
                _ => assert_eq!(pte, 0, "untouched page {i:#x}"),
            }
        }

        // A fresh slot: a 64 KiB aligned range goes to Big-PT entries, the groups around it stay empty.
        let slot2 = 0x1_0020_0000u64;
        mem.sparsify_range(root, slot2 + 0x1_0000, 0x4_0000).unwrap();
        let (level, _, low) = mem.probe4k(root, slot2);
        assert_eq!(level, 3, "no Small-PT in the fresh slot");
        let big_pt = ((low >> 8) & ((1 << 46) - 1)) << 12;
        for bi in 0..6u64 {
            let want = if (1..=4).contains(&bi) { SPARSE_PTE } else { 0 };
            assert_eq!(mem.rd64(big_pt + bi * 8), want, "64 KiB entry {bi}");
        }
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn unsparsify_range_reads_each_512m_entry_once_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // 32 whole 2 MiB slots of one 512 MiB entry go sparse; a neighbour's page sits in the slot after them.
        let base = 0x1_0000_0000u64;
        let next = base + (32 << 21);
        mem.map4k(root, next, 0x2000_0000, false).unwrap();
        mem.sparsify_range(root, base, 32 << 21).unwrap();
        let pd0 = mem.find_pd0(root, base).unwrap();
        for i in 0..32u64 {
            assert_eq!(mem.rd64(pd0 + i * 16), SPARSE_PDE, "slot {i} after sparsify");
        }
        // A mapping 32 GiB up takes the same `pd0_cache` slot, so the free starts with that region's PD0 not cached.
        mem.map4k(root, base + (64 << 29), 0x2000_1000, false).unwrap();

        // Two words a slot, plus the walk to the 512 MiB entry and that entry once (was five reads a slot).
        test_reset_pt_counters();
        mem.unsparsify_range(root, base, 32 << 21).unwrap();
        let reads = test_rd64_calls();
        assert_eq!(reads, 32 * 2 + 3, "{reads} reads");
        for i in 0..32u64 {
            assert_eq!(mem.rd64(pd0 + i * 16), 0, "slot {i} after unsparsify");
        }
        assert_eq!(mem.probe4k(root, next).1, (0x2000_0000 >> 4) | 1);
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn unsparsify_range_frees_the_tables_of_a_whole_region_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // A page in slot 0 that was unmapped again and a page still mapped in slot 7 leave a PD0 table and two
        // Small-PTs, so the reservation over the whole 512 MiB region goes slot by slot.
        let base = 0x1_0000_0000u64;
        mem.map4k(root, base + 0x5000, 0x2000_0000, false).unwrap();
        mem.map4k(root, base + (7 << 21), 0x2000_1000, false).unwrap();
        mem.unmap4k_range(root, base + 0x5000, 1).unwrap();
        let pd1 = mem.find_pd1(root, base).unwrap();
        let pd1_off = ((base >> 29) & 0x1ff) * 8;
        let pd0 = mem.pde_target(mem.rd64(pd1 + pd1_off)).unwrap();
        let tables = mem.test_vas_page_count(root).unwrap();
        mem.sparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.test_vas_page_count(root), Some(tables));
        let used = mem.int_used;

        // Freeing it detaches the PD0 table and both Small-PTs and clears the 512 MiB entry; the tables stay allocated
        // until the TLB has dropped them.
        mem.unsparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.rd64(pd1 + pd1_off), 0);
        assert_eq!(mem.test_vas_page_count(root), Some(tables - 3));
        assert_eq!(mem.test_detached_count(root), Some(3));
        assert_eq!(mem.int_used, used);
        assert!(!mem.vas_page_tracked(root, pd0));
        mem.retire_detached_tables(root, true);
        assert_eq!(mem.test_detached_count(root), Some(0));
        assert_eq!(mem.int_used, used - 3 * 0x1000);
        assert_eq!(mem.find_pd0(root, base), None);
        for va in [base + 0x5000, base + (7 << 21), base + 0x1fff_f000] {
            assert_eq!(mem.probe4k(root, va).1, 0, "{va:#x}");
        }

        // The next reservation over the region is the 512 MiB entry alone.
        test_reset_pt_counters();
        mem.sparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.rd64(pd1 + pd1_off), SPARSE_PDE);
        assert_eq!(mem.test_vas_page_count(root), Some(tables - 3));
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn retire_detached_tables_waits_for_an_invalidation_that_succeeds_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        let base = 0x1_0000_0000u64;
        mem.map4k(root, base + 0x5000, 0x2000_0000, false).unwrap();
        mem.unmap4k_range(root, base + 0x5000, 1).unwrap();
        mem.sparsify_range(root, base, 0x2000_0000).unwrap();
        let tables = mem.test_vas_page_count(root).unwrap();
        let used = mem.int_used;
        mem.unsparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.test_detached_count(root), Some(2));

        // A failed invalidation keeps them detached and allocated; a later one that succeeds frees them.
        mem.retire_detached_tables(root, false);
        assert_eq!(mem.test_detached_count(root), Some(2));
        assert_eq!(mem.test_vas_page_count(root), Some(tables - 2));
        assert_eq!(mem.int_used, used);
        mem.retire_detached_tables(root, true);
        assert_eq!(mem.test_detached_count(root), Some(0));
        assert_eq!(mem.int_used, used - 2 * 0x1000);

        // Tables still detached when the VA space goes are freed with it: the next region's PD0 table and Small-PT.
        let next = base + 0x2000_0000;
        mem.map4k(root, next + 0x5000, 0x2000_0000, false).unwrap();
        mem.unmap4k_range(root, next + 0x5000, 1).unwrap();
        mem.sparsify_range(root, next, 0x2000_0000).unwrap();
        mem.unsparsify_range(root, next, 0x2000_0000).unwrap();
        assert_eq!(mem.test_detached_count(root), Some(2));
        let before = mem.int_used;
        let all = mem.test_vas_page_count(root).unwrap() + 2;
        assert!(mem.free_tracked_vas_pages(root));
        assert_eq!(mem.int_used, before - all as u64 * 0x1000);
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn unsparsify_range_keeps_a_table_it_does_not_track_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // The PD1 table exists (a page in the next region), and the region's PD0 table is a page outside `root`'s list.
        let base = 0x1_0000_0000u64;
        mem.map4k(root, base + 0x2000_0000, 0x2000_0000, false).unwrap();
        let pd1 = mem.find_pd1(root, base).unwrap();
        let pd1_off = ((base >> 29) & 0x1ff) * 8;
        let foreign = mem.alloc(0x1000, 0x1000).unwrap();
        mem.wr64(pd1 + pd1_off, pde_vid(foreign));
        mem.sparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.rd64(foreign), SPARSE_PDE);
        let tables = mem.test_vas_page_count(root).unwrap();

        // Its slots are cleared, and the table and the entry pointing to it stay.
        mem.unsparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.rd64(pd1 + pd1_off), pde_vid(foreign));
        for i in 0..256u64 {
            assert_eq!((mem.rd64(foreign + i * 16), mem.rd64(foreign + i * 16 + 8)), (0, 0), "slot {i}");
        }
        assert_eq!(mem.test_vas_page_count(root), Some(tables));
        mem.free(foreign, 0x1000);
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn unsparsify_range_keeps_a_region_with_a_foreign_page_table_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // Slot 0 has a Small-PT of `root`'s; slot 3 points to a page table outside `root`'s list.
        let base = 0x1_0000_0000u64;
        mem.map4k(root, base + 0x5000, 0x2000_0000, false).unwrap();
        let pd1 = mem.find_pd1(root, base).unwrap();
        let pd1_off = ((base >> 29) & 0x1ff) * 8;
        let pd0_e = mem.rd64(pd1 + pd1_off);
        let pd0 = mem.pde_target(pd0_e).unwrap();
        let foreign = mem.alloc(0x1000, 0x1000).unwrap();
        mem.wr64(pd0 + 3 * 16 + 8, pde_vid(foreign));
        mem.sparsify_range(root, base, 0x2000_0000).unwrap();
        let tables = mem.test_vas_page_count(root).unwrap();

        // Slot 0's Small-PT is freed; slot 3 keeps its table, so the PD0 table and the 512 MiB entry stay.
        mem.unsparsify_range(root, base, 0x2000_0000).unwrap();
        assert_eq!(mem.rd64(pd1 + pd1_off), pd0_e);
        assert_eq!(mem.test_vas_page_count(root), Some(tables - 1));
        assert_eq!((mem.rd64(pd0), mem.rd64(pd0 + 8)), (0, 0), "slot 0");
        assert_eq!(mem.rd64(pd0 + 3 * 16 + 8), pde_vid(foreign), "slot 3");
        for va in [base + 0x5000, base + (3 << 21) + 0x1000, base + (9 << 21)] {
            assert_eq!(mem.probe4k(root, va).1, 0, "{va:#x}");
        }
        mem.free(foreign, 0x1000);
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    /// A host test PCI handle, a 1 MiB `ZERO_FB` kernel-side area and a VA space `root` in it, for `body`.
    fn with_v2_space(body: impl FnOnce(&mut Ga10xMem, u64)) {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this helper.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();
        body(&mut mem, root);
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn unmap_frees_the_tables_of_a_whole_slot_v2() {
        with_v2_space(|mem, root| {
            // Slot 1: 512 pages of 4 KiB (a Small-PT). Slot 3: a 2 MiB range of 64 KiB pages (a Big-PT). Slot 5: two
            // pages, one of them unmapped below. Slot 7: 64 KiB pages and one 4 KiB page (both tables).
            let base = 0x1_0000_0000u64;
            for i in 0..512u64 {
                mem.map4k(root, base + (1 << 21) + (i << 12), 0x2000_0000 + (i << 12), false).unwrap();
            }
            mem.map4k_range_vram(root, base + (3 << 21), 0x2001_0000, 512, 0).unwrap();
            mem.map4k(root, base + (5 << 21), 0x2000_0000, false).unwrap();
            mem.map4k(root, base + (5 << 21) + 0x1000, 0x2000_1000, false).unwrap();
            mem.map4k_range_vram(root, base + (7 << 21), 0x2001_0000, 256, 0).unwrap();
            mem.map4k(root, base + (7 << 21) + 0x10_0000, 0x2000_0000, false).unwrap();
            let pd0 = mem.find_pd0(root, base).unwrap();
            assert_ne!(mem.rd64(pd0 + 3 * 16), 0, "slot 3 has a Big-PT");
            let tables = mem.test_vas_page_count(root).unwrap();
            let used = mem.int_used;

            // The whole slots lose their tables (detached until the TLB has dropped them); the part of slot 5 keeps its
            // Small-PT, and the PD0 table stays for it.
            mem.unmap4k_range(root, base + (1 << 21), 512).unwrap();
            mem.unmap4k_range(root, base + (3 << 21), 512).unwrap();
            mem.unmap4k_range(root, base + (5 << 21), 1).unwrap();
            mem.unmap4k_range(root, base + (7 << 21), 512).unwrap();
            for s in [1u64, 3, 7] {
                assert_eq!((mem.rd64(pd0 + s * 16), mem.rd64(pd0 + s * 16 + 8)), (0, 0), "slot {s}");
            }
            assert_ne!(mem.rd64(pd0 + 5 * 16 + 8), 0, "slot 5 keeps its Small-PT");
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 4));
            assert_eq!(mem.test_detached_count(root), Some(4));
            assert_eq!(mem.int_used, used);
            mem.retire_detached_tables(root, true);
            assert_eq!(mem.int_used, used - 4 * 0x1000);
            assert_eq!(mem.find_pd0(root, base), Some(pd0));
            assert_eq!(mem.probe4k(root, base + (5 << 21) + 0x1000).1, (0x2000_1000 >> 4) | 1);
            for va in [base + (1 << 21), base + (3 << 21) + 0x1_0000, base + (7 << 21) + 0x10_0000] {
                assert_eq!(mem.probe4k(root, va).1, 0, "{va:#x}");
            }

            // An unmap that puts sparse entries back keeps the tables, as stock's do (their entries are sparse).
            for i in 0..512u64 {
                mem.map4k(root, base + (9 << 21) + (i << 12), 0x2000_0000 + (i << 12), false).unwrap();
            }
            let tables = mem.test_vas_page_count(root).unwrap();
            mem.unmap4k_range_opt(root, base + (9 << 21), 512, true).unwrap();
            assert_eq!(mem.test_vas_page_count(root), Some(tables));
            assert_eq!(mem.probe4k(root, base + (9 << 21) + 0x3000).1, SPARSE_PTE);
        });
    }

    #[test]
    fn unmap_frees_the_pd0_table_of_a_whole_region_v2() {
        with_v2_space(|mem, root| {
            // Region 0: pages in slots 0 and 200 and a 2 MiB page in slot 9. Region 1: a page, and slot 4 sparse.
            // A page in region 2 keeps the PD1 table.
            let base = 0x1_0000_0000u64;
            let next = base + 0x2000_0000;
            mem.map4k(root, base + 0x5000, 0x2000_0000, false).unwrap();
            mem.map4k(root, base + (200 << 21), 0x2000_1000, false).unwrap();
            mem.map4k_range_vram(root, base + (9 << 21), 0x2020_0000, 512, 0).unwrap();
            mem.map4k(root, next + 0x5000, 0x2000_0000, false).unwrap();
            mem.sparsify_range(root, next + (4 << 21), 0x20_0000).unwrap();
            mem.map4k(root, next + 0x2000_0000, 0x2000_0000, false).unwrap();
            let pd1 = mem.find_pd1(root, base).unwrap();
            let pd1_off = ((base >> 29) & 0x1ff) * 8;
            let pd0 = mem.pde_target(mem.rd64(pd1 + pd1_off)).unwrap();
            let next_pd0_e = mem.rd64(pd1 + pd1_off + 8);
            let tables = mem.test_vas_page_count(root).unwrap();
            let used = mem.int_used;

            // Unmapping both regions whole frees region 0's PD0 table and its two Small-PTs and clears its 512 MiB
            // entry. Region 1 loses its Small-PT, but its sparse slot keeps the PD0 table.
            mem.unmap4k_range(root, base, 2 * 0x2000_0000 >> 12).unwrap();
            assert_eq!(mem.rd64(pd1 + pd1_off), 0);
            assert!(!mem.vas_page_tracked(root, pd0));
            assert_eq!(mem.rd64(pd1 + pd1_off + 8), next_pd0_e);
            let next_pd0 = mem.pde_target(next_pd0_e).unwrap();
            assert_eq!(mem.rd64(next_pd0 + 4 * 16), SPARSE_PDE);
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 4));
            mem.retire_detached_tables(root, true);
            assert_eq!(mem.int_used, used - 4 * 0x1000);
            assert_eq!(mem.find_pd0(root, base), None);
            assert_eq!(mem.probe4k(root, next + 0x2000_0000).1, (0x2000_0000 >> 4) | 1);
        });
    }

    #[test]
    fn unmap_keeps_the_tables_of_a_pd0_table_it_does_not_track_v2() {
        with_v2_space(|mem, root| {
            // The region's PD0 table is a page outside `root`'s list; the Small-PT under it is `root`'s.
            let base = 0x1_0000_0000u64;
            mem.map4k(root, base + 0x2000_0000, 0x2000_0000, false).unwrap();
            let pd1 = mem.find_pd1(root, base).unwrap();
            let pd1_off = ((base >> 29) & 0x1ff) * 8;
            let foreign = mem.alloc(0x1000, 0x1000).unwrap();
            mem.wr64(pd1 + pd1_off, pde_vid(foreign));
            for i in 0..512u64 {
                mem.map4k(root, base + (i << 12), 0x2000_0000 + (i << 12), false).unwrap();
            }
            let small = mem.pde_target(mem.rd64(foreign + 8)).unwrap();
            assert!(mem.vas_page_tracked(root, small));
            let tables = mem.test_vas_page_count(root).unwrap();

            // The whole region goes: the pages are unmapped, and the tables and the entries pointing to them stay.
            mem.unmap4k_range(root, base, 0x2000_0000 >> 12).unwrap();
            assert_eq!(mem.rd64(pd1 + pd1_off), pde_vid(foreign));
            assert_eq!(mem.rd64(foreign + 8), pde_vid(small));
            assert_eq!(mem.probe4k(root, base + 0x3000).1, 0);
            assert_eq!(mem.test_vas_page_count(root), Some(tables));
            assert_eq!(mem.test_detached_count(root), Some(0));
            mem.free(foreign, 0x1000);
        });
    }

    #[test]
    fn unsparsify_range_frees_the_tables_of_whole_slots_in_part_of_a_region_v2() {
        with_v2_space(|mem, root| {
            // Slots 0 and 2 had a page each (Small-PTs left), slot 6 still has one. A reservation over slots 0..4 goes
            // through the Small-PTs.
            let base = 0x1_0000_0000u64;
            mem.map4k(root, base + 0x5000, 0x2000_0000, false).unwrap();
            mem.map4k(root, base + (2 << 21), 0x2000_1000, false).unwrap();
            mem.map4k(root, base + (6 << 21), 0x2000_2000, false).unwrap();
            mem.unmap4k_range(root, base + 0x5000, 1).unwrap();
            mem.unmap4k_range(root, base + (2 << 21), 1).unwrap();
            mem.sparsify_range(root, base, 4 << 21).unwrap();
            let pd0 = mem.find_pd0(root, base).unwrap();
            assert_eq!(mem.rd64(pd0 + 16), SPARSE_PDE, "slot 1 is one sparse entry");
            assert_eq!(mem.probe4k(root, base + 0x5000).1, SPARSE_PTE);
            let tables = mem.test_vas_page_count(root).unwrap();
            let used = mem.int_used;

            // Freeing it frees both Small-PTs; the PD0 table stays (the free covers only part of its region).
            mem.unsparsify_range(root, base, 4 << 21).unwrap();
            for s in 0..4u64 {
                assert_eq!((mem.rd64(pd0 + s * 16), mem.rd64(pd0 + s * 16 + 8)), (0, 0), "slot {s}");
            }
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 2));
            mem.retire_detached_tables(root, true);
            assert_eq!(mem.int_used, used - 2 * 0x1000);
            assert_eq!(mem.find_pd0(root, base), Some(pd0));
            assert_eq!(mem.probe4k(root, base + (6 << 21)).1, (0x2000_2000 >> 4) | 1);

            // The next reservation over those slots writes one entry each.
            mem.sparsify_range(root, base, 4 << 21).unwrap();
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 2));
            for s in 0..4u64 {
                assert_eq!((mem.rd64(pd0 + s * 16), mem.rd64(pd0 + s * 16 + 8)), (SPARSE_PDE, 0), "slot {s}");
            }
        });
    }

    #[test]
    fn sparsify_range_frees_an_empty_pd0_table_under_a_whole_region_v2() {
        with_v2_space(|mem, root| {
            // A reservation over part of a fresh region makes its PD0 table, and its free leaves the table empty.
            let base = 0x1_0000_0000u64;
            let empty_pd0_of = |mem: &mut Ga10xMem, region: u64| {
                mem.sparsify_range(root, region + (8 << 21), 4 << 21).unwrap();
                mem.unsparsify_range(root, region + (8 << 21), 4 << 21).unwrap();
                mem.find_pd0(root, region).unwrap()
            };
            let pd0 = empty_pd0_of(mem, base);
            let pd1 = mem.find_pd1(root, base).unwrap();
            let pd1_off = ((base >> 29) & 0x1ff) * 8;
            assert_eq!(mem.pde_target(mem.rd64(pd1 + pd1_off)), Some(pd0));
            // and a 2 MiB reservation in it is still there
            mem.sparsify_range(root, base + (20 << 21), 1 << 21).unwrap();
            let tables = mem.test_vas_page_count(root).unwrap();
            let used = mem.int_used;

            // A reservation over it and the next (fresh) region makes both 512 MiB entries sparse and frees the table.
            mem.sparsify_range(root, base, 2 * 0x2000_0000).unwrap();
            assert_eq!(mem.rd64(pd1 + pd1_off), SPARSE_PDE);
            assert_eq!(mem.rd64(pd1 + pd1_off + 8), SPARSE_PDE);
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 1));
            assert_eq!(mem.test_detached_count(root), Some(1));
            mem.retire_detached_tables(root, true);
            assert_eq!(mem.int_used, used - 0x1000);
            assert_eq!(mem.find_pd0(root, base), None);

            // Its free is the two 512 MiB entries alone (each after the walk to it).
            test_reset_pt_counters();
            mem.unsparsify_range(root, base, 2 * 0x2000_0000).unwrap();
            assert_eq!(test_rd64_calls(), 6);
            assert_eq!((mem.rd64(pd1 + pd1_off), mem.rd64(pd1 + pd1_off + 8)), (0, 0));

            // The same where the reservation ends with the region.
            let third = base + 2 * 0x2000_0000;
            empty_pd0_of(mem, third);
            let tables = mem.test_vas_page_count(root).unwrap();
            mem.sparsify_range(root, third, 0x2000_0000).unwrap();
            assert_eq!(mem.rd64(pd1 + pd1_off + 16), SPARSE_PDE);
            assert_eq!(mem.test_vas_page_count(root), Some(tables - 1));
            mem.retire_detached_tables(root, true);

            // A region whose PD0 table has a slot with a table keeps it (slot 3's Small-PT, left by an unmap).
            let next = base + 0x2000_0000;
            mem.map4k(root, next + (3 << 21), 0x2000_0000, false).unwrap();
            mem.unmap4k_range(root, next + (3 << 21), 1).unwrap();
            let next_pd0_e = mem.rd64(pd1 + pd1_off + 8);
            let tables = mem.test_vas_page_count(root).unwrap();
            mem.sparsify_range(root, next, 0x2000_0000).unwrap();
            assert_eq!(mem.rd64(pd1 + pd1_off + 8), next_pd0_e);
            assert_eq!(mem.test_vas_page_count(root), Some(tables));
            assert_eq!(mem.test_detached_count(root), Some(0));
        });
    }

    #[test]
    fn rd64_block_reads_the_window_in_one_copy() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");

        // The window is the top 64 KiB of the area; the fixture's block read returns `0x5 << 60 | offset / 8` for the
        // word at each window offset (`tests/kernel-unit/ffi.c`), and a word read one at a time would abort.
        let floor = mem.int_top - 0x1_0000;
        mem.pt_wc = true;
        mem.pt_wc_floor = floor;
        mem.zero_fb = false;
        let mut out = [const { core::mem::MaybeUninit::<u64>::uninit() }; 16];
        mem.rd64_block(floor + 0x2340, &mut out);
        mem.zero_fb = true;
        mem.pt_wc = false;
        for (i, w) in out.iter().enumerate() {
            // SAFETY: `rd64_block` writes every word of `out`.
            assert_eq!(unsafe { w.assume_init() }, 0x5000_0000_0000_0000 | (0x2340 / 8 + i as u64), "word {i}");
        }

        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        // SAFETY: `pci` came from `fixture_pci_create` above and is closed once.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn sparsify_range_reads_slots_ahead_across_blocks_v2() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null, checked below)
        // paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        // SAFETY: all-zeros is a closed empty `SysPool` before `SysPool::open`.
        let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
        sys_pool.open(pci, 0x10000).expect("open test syspool");
        // SAFETY: all-zeros is a valid uninitialized `Ga10xMem`, initialized by `init_zero_fb_sized` below.
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.init_zero_fb_sized(pci, fw::StaticInfo::default(), false, false, &mut sys_pool, 1 << 20)
            .expect("init_zero_fb");
        let root = mem.alloc(0x1000, 0x1000).unwrap();
        mem.register_vas_pages(root, &[root]).unwrap();

        // Ten slots, more than one block of slots read ahead: slot 3 holds a 4 KiB page (a Small-PT), slot 5 a
        // 2 MiB page, the rest nothing.
        let base = 0x1_0000_0000u64;
        mem.map4k(root, base + (3 << 21) + 0x5000, 0x2000_0000, false).unwrap();
        mem.map4k_range_vram(root, base + (5 << 21), 0x4000_0000, 512, 0).unwrap();
        let pd0 = mem.find_pd0(root, base).unwrap();
        let leaf = mem.rd64(pd0 + 5 * 16);
        assert_eq!(leaf & 1, 1, "slot 5 is a 2 MiB page");
        mem.sparsify_range(root, base, 10 << 21).unwrap();
        for i in 0..10u64 {
            let (low, high) = (mem.rd64(pd0 + i * 16), mem.rd64(pd0 + i * 16 + 8));
            match i {
                3 => {
                    assert_eq!(low, 0, "slot 3 has no Big-PT");
                    assert_eq!(mem.probe4k(root, base + (3 << 21) + 0x9000).1, SPARSE_PTE);
                }
                5 => assert_eq!((low, high), (leaf, 0), "slot 5 keeps its 2 MiB page"),
                _ => assert_eq!((low, high), (SPARSE_PDE, 0), "slot {i}"),
            }
        }
        assert_eq!(mem.rd64(pd0 + 10 * 16), 0, "slot 10 is outside the range");
        // Freeing the range again leaves no page and no sparse entry in any of the ten slots.
        mem.unsparsify_range(root, base, 10 << 21).unwrap();
        for i in 0..10u64 {
            let low = mem.rd64(pd0 + i * 16);
            assert!(low != SPARSE_PDE && low & 1 == 0, "slot {i} after unsparsify: {low:#x}");
            for page in [0u64, 0x5000, 0x9000, 0x1f_f000] {
                assert_eq!(mem.probe4k(root, base + (i << 21) + page).1, 0, "slot {i} page {page:#x}");
            }
        }
        mem.fini();
        mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
        assert!(sys_pool.close());
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    #[test]
    fn map4k_range_ctx_matches_scalar_v2_and_v3_across_2m_boundary() {
        // SAFETY: `fixture_pci_create` returns a freshly allocated host test PCI handle (or null,
        // checked below) paired with `fixture_pci_close` at the end of this test.
        let pci = unsafe { fixture_pci_create() };
        assert!(!pci.is_null());
        let info = fw::StaticInfo {
            fb_length: 0,
            heap_base: 0,
            heap_limit: 0,
            ..Default::default()
        };
        // Cross the 2 MiB boundary (pt_idx = 508..512, then 0..6) with a partial tail length.
        let va = 0x0000_7ff8_001f_c000u64;
        let pa = 0x0000_0002_0000_0000u64;
        let bytes = 9u64 * 0x1000 + 0x123;
        let pages_n = bytes.div_ceil(0x1000);

        for (v3, sys_flag, priv_only, read_only) in [
            (false, false, true, false),
            (false, false, true, true),
            (false, true, true, true),
            (false, false, false, false),
            (true, true, true, true),
        ] {
            // SAFETY: `SysPool` consists solely of raw pointers, integers, booleans, and
            // zero-valid POD structs/arrays (`LinuxDma`, `[DmaBuf; _]`, `[[u64; _]; _]`) where
            // all-zeros represents a closed empty pool before `SysPool::open`.
            let mut sys_pool = unsafe { core::mem::zeroed::<crate::ga10x_objects::SysPool>() };
            sys_pool.open(pci, 0x10000).expect("open test syspool");
            // SAFETY: `Ga10xMem` consists solely of raw pointers, integers, booleans, arrays,
            // zero-valid POD structs (`Regs`, `StaticInfo`, `DmaBuf`), and `#[repr(u8)]` enums
            // with valid 0 discriminants (`SysmembarFlush`, `Bar1Invalidate`), initialized via
            // `init_zero_fb_sized` immediately below.
            let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
            mem.init_zero_fb_sized(pci, info, v3, false, &mut sys_pool, 1 << 20)
                .expect("init_zero_fb");
            let [root_s, root_b] = [(); 2].map(|()| {
                let root = mem.alloc(0x1000, 0x1000).unwrap();
                mem.register_vas_pages(root, &[root]).unwrap();
                root
            });

            let mut off = 0u64;
            while off < bytes {
                mem.map4k_flags(
                    root_s,
                    va + off,
                    pa + off,
                    sys_flag,
                    0,
                    priv_only,
                    read_only,
                )
                .unwrap();
                off += 0x1000;
            }
            mem.map4k_range_ctx(root_b, va, pa, bytes, sys_flag, priv_only, read_only)
                .unwrap();

            for i in 0..pages_n {
                let cur_va = va + (i << 12);
                let (ls, ps, _) = mem.probe4k(root_s, cur_va);
                let (lb, pb, _) = mem.probe4k(root_b, cur_va);
                assert_eq!(lb, ls, "v3={v3} page {i} level mismatch");
                assert_eq!(pb, ps, "v3={v3} page {i} PTE mismatch");
            }
            // Cross a 512 MiB PD0 boundary (`cur_va >> 29` changes mid-call) so cached PD0
            // refresh is exercised against scalar `map4k_flags`.
            let va_512m = 0x0000_7ff8_1fff_c000u64;
            let pa_512m = 0x0000_0002_1000_0000u64;
            let bytes_512m = 8u64 * 0x1000;
            assert_ne!(va_512m >> 29, (va_512m + bytes_512m - 1) >> 29);
            for i in 0..8u64 {
                mem.map4k_flags(
                    root_s,
                    va_512m + (i << 12),
                    pa_512m + (i << 12),
                    sys_flag,
                    0,
                    priv_only,
                    read_only,
                )
                .unwrap();
            }
            mem.map4k_range_ctx(
                root_b, va_512m, pa_512m, bytes_512m, sys_flag, priv_only, read_only,
            )
            .unwrap();
            for i in 0..8u64 {
                let cur_va = va_512m + (i << 12);
                let (ls, ps, _) = mem.probe4k(root_s, cur_va);
                let (lb, pb, _) = mem.probe4k(root_b, cur_va);
                assert_eq!(lb, ls, "v3={v3} 512M-crossing page {i} level mismatch");
                assert_eq!(pb, ps, "v3={v3} 512M-crossing page {i} PTE mismatch");
            }
            // Exercise a full 512-entry (2 MiB aligned) burst plus a 5-page partial following
            // chunk and verify adjacent unmapped entries on both sides remain untouched.
            let va_2m = 0x0000_7ff8_4000_0000u64;
            let pa_2m = 0x0000_0002_2000_0000u64;
            let pages_2m = 517u64;
            let bytes_2m = pages_2m * 0x1000;
            for i in 0..pages_2m {
                mem.map4k_flags(
                    root_s,
                    va_2m + (i << 12),
                    pa_2m + (i << 12),
                    sys_flag,
                    0,
                    priv_only,
                    read_only,
                )
                .unwrap();
            }
            mem.map4k_range_ctx(
                root_b, va_2m, pa_2m, bytes_2m, sys_flag, priv_only, read_only,
            )
            .unwrap();
            for i in 0..pages_2m {
                let cur_va = va_2m + (i << 12);
                let (ls, ps, _) = mem.probe4k(root_s, cur_va);
                let (lb, pb, _) = mem.probe4k(root_b, cur_va);
                assert_eq!(lb, ls, "v3={v3} 2M+tail page {i} level mismatch");
                assert_eq!(pb, ps, "v3={v3} 2M+tail page {i} PTE mismatch");
            }
            let (_, before_pte, _) = mem.probe4k(root_b, va_2m - 0x1000);
            let (_, after_pte, _) = mem.probe4k(root_b, va_2m + (pages_2m << 12));
            assert_eq!(before_pte, 0, "v3={v3} entry before 2M burst must stay unmapped");
            assert_eq!(after_pte, 0, "v3={v3} entry after 2M+tail burst must stay unmapped");
            // No-op on zero bytes or zero pa; EINVAL on aligned or unaligned va/pa overflow
            // with zero partial table allocations.
            let used = mem.int_used;
            assert_eq!(
                mem.map4k_range_ctx(root_b, 0x2000, 0x4000, 0, false, true, false),
                Ok(())
            );
            assert_eq!(
                mem.map4k_range_ctx(root_b, 0x2000, 0, 0x4000, false, true, false),
                Ok(())
            );
            assert_eq!(
                mem.map4k_range_ctx(root_b, 0x2000, u64::MAX - 0x0fff, 0x2000, false, true, false),
                Err(EINVAL)
            );
            assert_eq!(
                mem.map4k_range_ctx(root_b, u64::MAX - 0x0fff, 0x4000, 0x2000, false, true, false),
                Err(EINVAL)
            );
            assert_eq!(
                mem.map4k_range_ctx(
                    root_b,
                    0xffff_ffff_ffff_e800,
                    0x4000,
                    0x2000,
                    false,
                    true,
                    false
                ),
                Err(EINVAL)
            );
            assert_eq!(
                mem.map4k_range_ctx(
                    root_b,
                    0x2000,
                    0xffff_ffff_ffff_f800,
                    0x1000,
                    false,
                    true,
                    false
                ),
                Err(EINVAL)
            );
            assert_eq!(
                mem.map4k_range_ctx(
                    root_b,
                    0x2000,
                    0xffff_ffff_ffff_e800,
                    0x2000,
                    false,
                    true,
                    false
                ),
                Err(EINVAL)
            );
            assert_eq!(mem.int_used, used);

            mem.fini();
            mem.free_sys_pool_after_gsp_stop(&mut sys_pool);
            assert!(sys_pool.close());
        }
        // SAFETY: `pci` is the live fixture handle created above and all pools/mappings using it
        // have been torn down.
        assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
    }

    /// The v2 PTE of a mapped 4 KiB VRAM page: valid, at `pa`.
    fn maps_to(mem: &Ga10xMem, root: u64, va: u64, pa: u64) -> bool {
        let pte = mem.probe4k(root, va).1;
        pte & 1 == 1 && ((pte >> 8) & ((1 << 46) - 1)) == pa >> 12
    }

    #[test]
    fn vulkan_cts_shapes_read_only_the_entries_they_must_v2() {
        with_v2_space(|mem, root| {
            // The shape of the Vulkan CTS memory.allocation cases (#2506): 64 KiB virtual ranges bottom-up, pairs of 64 KiB
            // sparse ranges top-down, an 8 KiB video allocation mapped into each. The last round is measured: each read
            // through the BAR1 window costs about 3 us over Thunderbolt, and stock reads none of these entries.
            let (mut v, mut a, mut b, mut p) = (0, 0, 0, 0);
            let reads = |mem: &mut Ga10xMem, last: bool, op: &mut dyn FnMut(&mut Ga10xMem)| {
                test_reset_pt_counters();
                op(mem);
                if last { test_rd64_calls() } else { 0 }
            };
            let mut got = [0u64; 5];
            for i in 0..4u64 {
                let last = i == 3;
                v = 0x400_0000 + i * 0x1_0000;
                a = 0xdf_ffff_0000 - 2 * i * 0x1_0000;
                b = a - 0x1_0000;
                p = 0x2000_0000 + i * 0x1_0000;
                got[0] = reads(mem, last, &mut |m| m.sparsify_range(root, a, 0x1_0000).unwrap());
                reads(mem, false, &mut |m| m.sparsify_range(root, b, 0x1_0000).unwrap());
                got[1] = reads(mem, last, &mut |m| {
                    m.map4k_range_vram_flags_tracked(root, v, p, 2, 6, false, false).unwrap()
                });
                got[2] = reads(mem, last, &mut |m| {
                    m.map4k_range_vram_flags_tracked(root, a, p, 2, 6, false, false).unwrap()
                });
                reads(mem, false, &mut |m| m.map4k_range_vram_flags_tracked(root, b, p, 2, 6, false, false).unwrap());
            }
            // each entry the walk needs once: the slot's two words, and for a sparse range its 64 KiB entry
            assert_eq!(got[..3], [3, 2, 3], "sparsify, map into a virtual range, map into a sparse range");
            for (va, sparse) in [(v, false), (a, true), (b, true)] {
                assert!(maps_to(mem, root, va, p) && maps_to(mem, root, va + 0x1000, p + 0x1000), "{va:#x}");
                let rest = mem.probe4k(root, va + 0x2000).1;
                assert_eq!(rest, if sparse { SPARSE_PTE } else { 0 }, "{va:#x} past the mapping");
            }

            // unmap: the slot's two words and the 64 KiB entry at the end, once
            got[0] = reads(mem, true, &mut |m| m.unmap4k_range_opt(root, v, 2, false).unwrap());
            got[1] = reads(mem, true, &mut |m| m.unmap4k_range_opt(root, a, 2, true).unwrap());
            reads(mem, false, &mut |m| m.unmap4k_range_opt(root, b, 2, true).unwrap());
            assert_eq!(got[..2], [2, 3], "unmap from a virtual range, from a sparse range");
            assert_eq!(mem.probe4k(root, v).1, 0);
            for va in [a, a + 0x1000, a + 0x2000] {
                assert_eq!(mem.probe4k(root, va).1, SPARSE_PTE, "{va:#x} sparse again");
            }

            // free of a sparse range: the PD0 table of its region is cached, so only the slot's two words
            got[0] = reads(mem, true, &mut |m| m.unsparsify_range(root, a, 0x1_0000).unwrap());
            assert_eq!(got[0], 2, "unsparsify");
            for va in [a, a + 0x1000, a + 0xf000] {
                assert_eq!(mem.probe4k(root, va).1, 0, "{va:#x} freed");
            }
            assert_eq!(mem.probe4k(root, b).1, SPARSE_PTE, "the other range stays");
            // without the cached table the walk reads the 512 MiB entry (and the two above it) too, to the same end
            mem.invalidate_pd0_cache_root(root);
            got[0] = reads(mem, true, &mut |m| m.unsparsify_range(root, b, 0x1_0000).unwrap());
            assert_eq!(got[0], 5, "unsparsify, PD0 table not cached");
            assert_eq!(mem.probe4k(root, b).1, 0);
        });
    }

    #[test]
    fn an_unmap_reads_again_a_slot_its_end_split_v2() {
        with_v2_space(|mem, root| {
            // A sparse 2 MiB slot with a 64 KiB page at its start: a free of the first 32 KiB cuts the 64 KiB page, which
            // rewrites the slot after the walk read it. What is left of the page stays mapped; the freed half is cleared.
            let base = 0x1_0000_0000u64;
            let pa = 0x4000_0000u64;
            mem.sparsify_range(root, base, 0x20_0000).unwrap();
            mem.map4k_range_vram_flags_tracked(root, base, pa, 16, 6, false, false).unwrap();
            let pd0 = mem.find_pd0(root, base).unwrap();
            let low = mem.rd64(pd0);
            assert!((low >> 1) & 3 != 0, "the slot points to a Big-PT");
            mem.unsparsify_range(root, base, 0x8000).unwrap();
            for k in 0..8u64 {
                assert_eq!(mem.probe4k(root, base + k * 0x1000).1, 0, "page {k} freed");
            }
            for k in 8..16u64 {
                assert!(maps_to(mem, root, base + k * 0x1000, pa + k * 0x1000), "page {k} still mapped");
            }
        });
    }

    #[test]
    fn an_unmap_uses_what_was_read_only_for_the_entry_it_was_read_from_v2() {
        with_v2_space(|mem, root| {
            let base = 0x1_0000_0000u64;
            let pa = 0x4000_0000u64;
            // A sparse slot with a 64 KiB page in its first block. An unmap from the middle of that block to the middle
            // of the next, sparse, block: the end's 64 KiB entry is read first, and the first block's is a different one.
            mem.sparsify_range(root, base, 0x20_0000).unwrap();
            mem.map4k_range_vram_flags_tracked(root, base, pa, 16, 6, false, false).unwrap();
            mem.unmap4k_range_opt(root, base + 0x8000, 16, true).unwrap();
            for k in 0..8u64 {
                assert!(maps_to(mem, root, base + k * 0x1000, pa + k * 0x1000), "page {k} still mapped");
            }
            for k in 8..16u64 {
                assert_eq!(mem.probe4k(root, base + k * 0x1000).1, SPARSE_PTE, "page {k} sparse again");
            }

            // The words of one slot given for an unmap in the next: the next slot's own entry is read, and its 64 KiB
            // page cut where the unmap ends.
            let next = base + 0x20_0000;
            mem.map4k_range_vram_flags_tracked(root, next, pa, 16, 6, false, false).unwrap();
            let pd0 = mem.find_pd0(root, base).unwrap();
            let first = (pd0, mem.rd64(pd0), mem.rd64(pd0 + 8));
            assert_ne!(first.1, mem.rd64(pd0 + 16), "the two slots differ");
            mem.unmap4k_range_seen(root, next, 8, false, Some(first)).unwrap();
            for k in 0..8u64 {
                assert_eq!(mem.probe4k(root, next + k * 0x1000).1, 0, "page {k} unmapped");
            }
            for k in 8..16u64 {
                assert!(maps_to(mem, root, next + k * 0x1000, pa + k * 0x1000), "page {k} still mapped");
            }

            // A free of part of a slot that is one sparse entry splits it from the words the walk read: two reads.
            let third = base + 0x40_0000;
            mem.sparsify_range(root, third, 0x20_0000).unwrap();
            assert_eq!(mem.rd64(pd0 + 32), SPARSE_PDE);
            test_reset_pt_counters();
            mem.unsparsify_range(root, third, 0x1_0000).unwrap();
            assert_eq!(test_rd64_calls(), 2, "the slot's two words");
            assert_eq!(mem.probe4k(root, third).1, 0);
            assert_eq!(mem.probe4k(root, third + 0x1_0000).1, SPARSE_PTE);
        });
    }

    #[test]
    fn sparsify_range_reads_again_a_slot_it_comes_back_to_v2() {
        with_v2_space(|mem, root| {
            // Ranges that start off a 64 KiB boundary and end in the same slot: the walk fills the head through a
            // Small-PT, then comes back to the slot for the rest, which it must see has a Small-PT now (one that a
            // second one would replace) and, after 64 KiB entries, a Big-PT.
            let base = 0x1_0000_0000u64;
            mem.map4k(root, base + (8 << 21), 0x2000_0000, false).unwrap();
            for (start, len) in [(base + 0x5000, 0x1_0000u64), (base + (1 << 21) + 0x5000, 0x2_8000)] {
                mem.sparsify_range(root, start, len).unwrap();
                for va in (start..start + len).step_by(0x1000) {
                    assert_eq!(mem.probe4k(root, va).1, SPARSE_PTE, "{va:#x} sparse");
                }
                assert_eq!(mem.probe4k(root, start - 0x1000).1, 0, "{start:#x}: before the range");
                assert_eq!(mem.probe4k(root, start + len).1, 0, "{start:#x}: past the range");
            }
        });
    }

    #[test]
    fn page_table_writes_flush_with_reads_and_no_fb_flush() {
        // SAFETY: a fixture switch without arguments; the kernel-unit tests run on one thread.
        unsafe { fixture_gsp_regs(true) };
        // SAFETY: an all-zero Ga10xMem is valid (no area, no BAR1 window, null register handle the fixture serves).
        let mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        // Nothing went through the BAR0 window: nothing is read, and no flush is written.
        mem.flush_pt_writes().unwrap();
        // SAFETY: plain reads of the fixture's register log.
        assert!(!unsafe { fixture_gsp_reg_touched(u64::from(PRAMIN)) });
        assert!(!unsafe { fixture_gsp_reg_touched(u64::from(fw::UFLUSH_FB_FLUSH)) });
        // A write through the window: the flush reads `NV_PRAMIN` once (stock `VIA_PRAMIN_WINDOW`), and only once.
        mem.try_window(0x1234_0000).unwrap();
        // SAFETY: a fixture switch without arguments.
        unsafe { fixture_gsp_regs(true) };
        mem.flush_pt_writes().unwrap();
        // SAFETY: as above.
        assert!(unsafe { fixture_gsp_reg_touched(u64::from(PRAMIN)) });
        assert!(!unsafe { fixture_gsp_reg_touched(u64::from(fw::UFLUSH_FB_FLUSH)) });
        // SAFETY: a fixture switch without arguments.
        unsafe { fixture_gsp_regs(true) };
        mem.flush_pt_writes().unwrap();
        // SAFETY: as above.
        assert!(!unsafe { fixture_gsp_reg_touched(u64::from(PRAMIN)) });
        // SAFETY: as above.
        unsafe { fixture_gsp_regs(false) };
    }

    #[test]
    fn a_page_table_flush_whose_read_fails_fails_and_owes_the_read() {
        unsafe extern "C" {
            fn fixture_gsp_read_fails_once(offset: u64, rc: i32);
            fn fixture_bar1_read_fails(rc: i32);
        }
        // SAFETY: a fixture switch without arguments; the kernel-unit tests run on one thread.
        unsafe { fixture_gsp_regs(true) };
        // SAFETY: an all-zero Ga10xMem is valid (no area, no BAR1 window, null register handle the fixture serves).
        let mut mem = unsafe { core::mem::zeroed::<Ga10xMem>() };
        mem.try_window(0x1234_0000).unwrap();
        // The `NV_PRAMIN` read fails (the GPU is gone): the flush fails, and the next flush still reads it.
        // SAFETY: fixture switches with plain arguments.
        unsafe { fixture_gsp_read_fails_once(u64::from(PRAMIN), -19) };
        assert_eq!(mem.flush_pt_writes(), Err(-19));
        // SAFETY: a fixture switch without arguments.
        unsafe { fixture_gsp_regs(true) };
        mem.flush_pt_writes().unwrap();
        // SAFETY: a plain read of the fixture's register log.
        assert!(unsafe { fixture_gsp_reg_touched(u64::from(PRAMIN)) });
        // Writes through the BAR1 window whose drain read fails: the flush fails with that error.
        mem.pt_wc = true;
        // SAFETY: as above.
        unsafe { fixture_bar1_read_fails(-19) };
        assert_eq!(mem.flush_pt_writes(), Err(-19));
        // SAFETY: as above.
        unsafe { fixture_bar1_read_fails(0) };
        mem.flush_pt_writes().unwrap();
        mem.pt_wc = false;
        // SAFETY: a fixture switch without arguments.
        unsafe { fixture_gsp_regs(false) };
    }
}
