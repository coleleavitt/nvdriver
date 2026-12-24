//! RM memory in a UVM-managed VA space (580.178.04, GV100):
//!
//! | entry point | inner function | public name |
//! |---|---|---|
//! | `rm_gpu_ops_dup_memory` | `_nv046802rm` -> `_nv026760rm` | nvGpuOpsDupMemory / dupMemory |
//! | `rm_gpu_ops_free_duped_handle` | `_nv046808rm` | nvGpuOpsFreeDupedHandle |
//! | `rm_gpu_ops_get_external_alloc_ptes` | `_nv046815rm` -> `_nv046816rm` -> `_nv046777rm` | nvGpuOpsGetExternalAllocPtes / nvGpuOpsBuildExternalAllocPtes |
//!
//! RM does not write page tables for an externally owned VA space. It describes a memory
//! object as page-table entries of the GPU's format and the UVM side writes them. The
//! builder `build_ptes` is also what `get_channel_resource_ptes` uses for context buffers.
//!
//! The memory objects themselves belong to a slice that does not exist yet; the trait
//! `Memory` is what that slice has to provide. In the oracle
//! (`tools/check_uvm_gpu_ops2_binary.py`, cases `mem-*`) the Memory object is a fixture
//! and its memory descriptor is built by the original's own descriptor functions, so the
//! PTE bytes, statuses and the cache flush are the original's.
//!
//! GV100 version-2 PTE as the original builds it (bits): VALID 0, APERTURE 2:1 (0 video
//! memory, 2 coherent system memory), VOL 3, ENCRYPTED 4, PRIVILEGE 5, READ_ONLY 6,
//! ATOMIC_DISABLE 7, address >> 12 from bit 8, KIND 63:56. A 2 MiB mapping is a 16-byte
//! entry (the PTE in the low half of a dual PD0 slot, the high half zero).
//!
//! No TLB invalidate is issued on this path. A mapping of system memory that is not
//! volatile evicts the framebuffer L2 cache (`Memory::evict_l2_system_memory`).
//!
//! Refused here: compression and format requests, compressible kinds, memory of another
//! GPU (peer mappings), fabric memory, and a mapping page size without a page-table level
//! (the original dereferences a null level format there).
use super::address_space::{AddressSpace, DUP_REJECT_KERNEL_PRIVILEGE};
use super::device::Device;
use super::gpu_ops::{Interface, RmApi, Unavailable};
use super::objects::{LockSet, Locks, Objects, ResourceKind};
use super::status;
use nv_rs_abi::NvStatus;

/// memdescGetAddressSpace of a memory object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemorySpace {
    /// ADDR_SYSMEM (1).
    System,
    /// ADDR_FBMEM (2).
    Video,
    /// ADDR_FABRIC_V2 (6) or ADDR_FABRIC_MC (8).
    Fabric,
    Other,
}

/// What the paths read from a Memory object and its memory descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryView {
    /// Names the descriptor in the other `Memory` calls.
    pub descriptor: u64,
    pub space: MemorySpace,
    /// `gpuId` of the GPU the descriptor belongs to (`pMemDesc->pGpu`), if any.
    pub gpu_id: Option<u32>,
    /// Class of the object's parent (`dynamicCast` of the parent reference).
    pub parent: ResourceKind,
    /// nvGpuOpsMemGetPageSize (`_nv046832rm`): the GPU page size of the descriptor, with
    /// the memory manager's default chosen when none was set.
    pub page_size: u64,
    /// memdescGetSize (+0x30) and `ActualSize` (+0x38).
    pub size: u64,
    pub actual_size: u64,
    /// memdescGetContiguity(AT_GPU).
    pub contiguous: bool,
    /// memdescGetPteKindForGpu (`_nv043728rm`).
    pub pte_kind: u32,
    /// The kind memmgrGetKindComprForGpu (MemoryManager HAL +0x140) reports for the
    /// mapping (on GV100 a kind the chip does not know becomes 0xff).
    pub mapping_kind: u32,
    /// memmgrIsKind(FB_IS_KIND_COMPRESSIBLE) of that kind.
    pub compressible: bool,
    /// The descriptor's GPU cache attribute (+0x74) is NV_MEMORY_UNCACHED.
    pub gpu_uncached: bool,
    /// MEMDESC_FLAGS_DEVICE_READ_ONLY (bit 33), _ENCRYPTED (bit 11), _GPU_PRIVILEGED
    /// (bit 13), _MAP_SYSCOH_OVER_BAR1 (bit 39).
    pub device_read_only: bool,
    pub encrypted: bool,
    pub privileged: bool,
    pub map_syscoh_over_bar1: bool,
    /// memdescIsEgm.
    pub egm: bool,
    /// The root descriptor belongs to a GPU (`deviceDescendant`).
    pub device_descendant: bool,
}

/// The interface of the memory slice.
pub trait Memory {
    /// nvGpuOpsGetMemoryByHandle (`_nv046819rm`: memGetByHandle `_nv043666rm`).
    fn memory(
        &mut self,
        client: u32,
        handle: u32,
    ) -> Result<Result<MemoryView, NvStatus>, Unavailable>;
    /// The view of a memory descriptor that has no Memory object: a context buffer's
    /// shadow descriptor (`resourceDescriptor` of a retained channel).
    fn descriptor(&mut self, descriptor: u64) -> Result<MemoryView, Unavailable>;
    /// _shadowMemdescDestroy: forget a shadow descriptor (memdescDestroy; with its last
    /// reference it leaves the device's descriptor map).
    fn release_descriptor(&mut self, descriptor: u64) -> Result<(), Unavailable>;
    /// memdescGetPtePhysAddrsForGpu (`_nv043731rm`, AT_GPU) for the mapping GPU: the
    /// address of each `page_size` page from `offset`. For video memory these are
    /// framebuffer addresses, for system memory the addresses the GPU uses to reach the
    /// pages (the DMA addresses of the IOMMU mapping `map_iommu` made).
    fn page_addresses(
        &mut self,
        descriptor: u64,
        offset: u64,
        page_size: u64,
        out: &mut [u64],
    ) -> Result<(), Unavailable>;
    /// memdescMapIommu (`_nv043740rm`) for the mapping GPU; reference counted.
    fn map_iommu(&mut self, descriptor: u64) -> Result<NvStatus, Unavailable>;
    /// memdescUnmapIommu (`_nv043774rm`).
    fn unmap_iommu(&mut self, descriptor: u64) -> Result<(), Unavailable>;
    /// gpuGetGidInfo (`_nv030562rm`) of the descriptor's GPU: its SHA-1 UUID, binary.
    fn gpu_uuid(&mut self, descriptor: u64) -> Result<Result<[u8; 16], NvStatus>, Unavailable>;
    /// kmemsysCacheOp(FB_CACHE_SYSTEM_MEMORY, FB_CACHE_EVICT): executed on GV100 it read
    /// 0x70000, 0x70010 and 0x70004 and wrote 1 to each, in that register order (how the
    /// reads and writes interleave was not recorded).
    fn evict_l2_system_memory(&mut self) -> Result<(), Unavailable>;
}

/// `UvmGpuMappingType`.
pub mod mapping {
    pub const DEFAULT: u32 = 0;
    pub const READ_WRITE_ATOMIC: u32 = 1;
    pub const READ_WRITE: u32 = 2;
    pub const READ_ONLY: u32 = 3;
}

/// `UvmGpuCachingType`.
pub mod caching {
    pub const DEFAULT: u32 = 0;
    pub const FORCE_UNCACHED: u32 = 1;
    pub const FORCE_CACHED: u32 = 2;
}

/// The input fields of `UvmGpuExternalMappingInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PteRequest {
    pub caching_type: u32,
    pub mapping_type: u32,
    pub format_type: u32,
    pub element_bits: u32,
    pub compression_type: u32,
    /// 0 = the page size of the allocation.
    pub mapping_page_size: u64,
}

/// The output fields of `UvmGpuExternalMappingInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PteResult {
    pub written: u64,
    pub remaining: u64,
    /// Bytes per entry in the buffer: 8, or 16 for a 2 MiB mapping.
    pub pte_size: u32,
    /// `bNeedL2InvalidateAtUnmap`: 0 in every executed case on this chip.
    pub l2_invalidate_at_unmap: bool,
}

const APERTURE_VIDEO: u64 = 0;
const APERTURE_SYSTEM_COHERENT: u64 = 2;

/// nvGpuOpsBuildExternalAllocPtes (`_nv046777rm`) for memory of the mapping GPU itself.
/// `with_object` says whether a Memory object stands behind the descriptor (external
/// allocations) or not (context buffers): only the former looks at the format request.
#[allow(clippy::too_many_arguments)]
pub fn build_ptes(
    memory: &mut impl Memory,
    view: &MemoryView,
    with_object: bool,
    offset: u64,
    size: u64,
    request: &PteRequest,
    out: &mut [u8],
) -> Result<Result<PteResult, NvStatus>, Unavailable> {
    let page_size = view.page_size;
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(Unavailable(
            "memory provider did not resolve the GPU page size of the descriptor",
        ));
    }
    let mapping_page_size = match request.mapping_page_size {
        0 => page_size,
        requested if requested > page_size || !page_size.is_multiple_of(requested) => {
            return Ok(Err(status::INVALID_ARGUMENT))
        }
        requested => requested,
    };
    let allocation = view.actual_size.wrapping_add(page_size - 1) & !(page_size - 1);
    if offset >= allocation {
        return Ok(Err(status::INVALID_BASE));
    }
    if offset.checked_add(size).is_none_or(|end| end > allocation) {
        return Ok(Err(status::INVALID_LIMIT));
    }
    if (size | offset) & (mapping_page_size - 1) != 0 {
        return Ok(Err(status::INVALID_ARGUMENT));
    }
    let entry_size: usize = match mapping_page_size {
        0x1000 | 0x1_0000 => 8,
        0x20_0000 => 16,
        _ => {
            return Err(Unavailable(
                "mapping page size without a GV100 page-table level \
                 (the original dereferences a null level format)",
            ))
        }
    };
    if with_object
        && (request.compression_type != 0 || request.format_type != 0 || request.element_bits > 1)
    {
        return Err(Unavailable(
            "compression or format request of a mapping (nvGpuOpsGetPteKind) is not \
             implemented",
        ));
    }
    if view.compressible {
        return Err(Unavailable(
            "compressible PTE kind (comptag lines) is not implemented",
        ));
    }
    let aperture = match view.space {
        MemorySpace::Video => APERTURE_VIDEO,
        MemorySpace::System if !view.egm => APERTURE_SYSTEM_COHERENT,
        _ => return Err(Unavailable("peer aperture mappings are not implemented")),
    };
    let volatile = match request.caching_type {
        caching::DEFAULT => view.gpu_uncached,
        caching::FORCE_UNCACHED => true,
        _ => false,
    };
    let (read_only, atomic) = if view.device_read_only {
        if request.mapping_type != mapping::DEFAULT && request.mapping_type != mapping::READ_ONLY {
            return Ok(Err(status::INVALID_ACCESS_TYPE));
        }
        (true, false)
    } else {
        (
            request.mapping_type == mapping::READ_ONLY,
            request.mapping_type == mapping::DEFAULT
                || request.mapping_type == mapping::READ_WRITE_ATOMIC,
        )
    };
    let mapping_size = if size != 0 { size } else { allocation };
    let pages = mapping_size / mapping_page_size;
    let count = pages.min((out.len() / entry_size) as u64);
    if count == 0 {
        return Ok(Err(status::BUFFER_TOO_SMALL));
    }
    if count
        .checked_mul(mapping_page_size)
        .and_then(|bytes| offset.checked_add(bytes))
        .is_none_or(|end| end > allocation)
    {
        return Err(Unavailable(
            "zero-size request at a non-zero offset: the original reads past the descriptor",
        ));
    }
    let template = 1
        | aperture << 1
        | u64::from(volatile) << 3
        | u64::from(view.encrypted) << 4
        | u64::from(view.privileged) << 5
        | u64::from(read_only) << 6
        | u64::from(!atomic) << 7
        | u64::from(view.mapping_kind & 0xff) << 56;
    let mut addresses = [0u64; 32];
    let mut done = 0u64;
    while done < count {
        let chunk = ((count - done) as usize).min(addresses.len());
        memory.page_addresses(
            view.descriptor,
            offset + done * mapping_page_size,
            mapping_page_size,
            &mut addresses[..chunk],
        )?;
        for (index, address) in addresses[..chunk].iter().enumerate() {
            let entry = &mut out[(done as usize + index) * entry_size..][..entry_size];
            entry.fill(0);
            entry[..8].copy_from_slice(&(template | (address >> 12) << 8).to_le_bytes());
        }
        done += chunk as u64;
    }
    if !volatile && aperture == APERTURE_SYSTEM_COHERENT {
        memory.evict_l2_system_memory()?;
    }
    Ok(Ok(PteResult {
        written: count,
        remaining: pages - count,
        pte_size: entry_size as u32,
        l2_invalidate_at_unmap: false,
    }))
}

/// The address-space test the entry points share: system, video and fabric memory only.
fn mappable(view: &MemoryView) -> Result<(), Result<NvStatus, Unavailable>> {
    match view.space {
        MemorySpace::System | MemorySpace::Video => Ok(()),
        MemorySpace::Fabric => Err(Err(Unavailable("fabric memory is not implemented"))),
        MemorySpace::Other => Err(Ok(status::NOT_SUPPORTED)),
    }
}

/// `rm_gpu_ops_get_external_alloc_ptes` -> `_nv046815rm`: the PTEs of `size` bytes of a
/// duplicated memory object from `offset`, written to `out` (the PTE buffer).
#[allow(clippy::too_many_arguments)]
pub fn get_external_alloc_ptes(
    objects: &mut impl Objects,
    memory: &mut impl Memory,
    locks: &mut impl Locks,
    device: &Device,
    space: &AddressSpace,
    handle: u32,
    offset: u64,
    size: u64,
    request: &PteRequest,
    out: &mut [u8],
) -> Result<Result<PteResult, NvStatus>, Unavailable> {
    if handle == 0 {
        return Ok(Err(status::INVALID_ARGUMENT));
    }
    let client = device.session.handle;
    let result = locks.acquire(LockSet::ReadForcedAll, client)?;
    if result != status::OK {
        return Ok(Err(result));
    }
    let mut body = || {
        if let Err(result) = objects.va_space(client, device.handle, space.handle)? {
            return Ok(Err(result));
        }
        let view = match memory.memory(client, handle)? {
            Ok(view) => view,
            Err(result) => return Ok(Err(result)),
        };
        if let Err(refusal) = mappable(&view) {
            return refusal.map(Err);
        }
        let gpu = match objects.gpu_of_device(client, device.handle)? {
            Ok(gpu) => gpu,
            Err(result) => return Ok(Err(result)),
        };
        if view.space == MemorySpace::Video && view.gpu_id != Some(gpu.gpu_id) {
            return Err(Unavailable(
                "video memory of another GPU (peer mapping) is not implemented",
            ));
        }
        build_ptes(memory, &view, true, offset, size, request, out)
    };
    let result = body();
    locks.release()?;
    result
}

pub const MEMORY_INFO_SIZE: usize = 0x38;

/// `UvmGpuMemoryInfo` (0x38 bytes), kept as bytes: the original writes single fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryInfo(pub [u8; MEMORY_INFO_SIZE]);

/// Field offsets of `UvmGpuMemoryInfo`.
pub mod info {
    pub const KIND: usize = 0x00;
    pub const SYSMEM: usize = 0x04;
    pub const EGM: usize = 0x05;
    #[cfg(not(nv_rs_uvm_abi_620))]
    pub const DEVICE_DESCENDANT: usize = 0x06;
    #[cfg(nv_rs_uvm_abi_620)]
    pub const FABRICMEM: usize = 0x06;
    #[cfg(nv_rs_uvm_abi_620)]
    pub const DEVICE_DESCENDANT: usize = 0x07;
    pub const PAGE_SIZE: usize = 0x08;
    pub const CONTIGUOUS: usize = 0x10;
    pub const PHYSICAL_ADDRESS: usize = 0x18;
    pub const SIZE: usize = 0x20;
    pub const UUID: usize = 0x28;
}

/// nvGpuOpsFillGpuMemoryInfo.
fn fill_memory_info(
    memory: &mut impl Memory,
    view: &MemoryView,
    out: &mut MemoryInfo,
) -> Result<NvStatus, Unavailable> {
    out.0[info::PAGE_SIZE..info::PAGE_SIZE + 8].copy_from_slice(&view.page_size.to_le_bytes());
    out.0[info::SIZE..info::SIZE + 8].copy_from_slice(&view.size.to_le_bytes());
    out.0[info::CONTIGUOUS] = u8::from(view.contiguous);
    out.0[info::EGM] = u8::from(view.egm);
    #[cfg(nv_rs_uvm_abi_620)]
    {
        out.0[info::FABRICMEM] = 0;
    }
    if view.contiguous {
        // The first address, encoded for the aperture (no change without a fabric).
        let mut address = [0u64; 1];
        memory.page_addresses(view.descriptor, 0, 0, &mut address)?;
        out.0[info::PHYSICAL_ADDRESS..info::PHYSICAL_ADDRESS + 8]
            .copy_from_slice(&address[0].to_le_bytes());
    }
    out.0[info::KIND..info::KIND + 4].copy_from_slice(&view.pte_kind.to_le_bytes());
    out.0[info::SYSMEM] = u8::from(view.space == MemorySpace::System);
    out.0[info::DEVICE_DESCENDANT] = u8::from(view.device_descendant);
    if view.device_descendant {
        // fillMIGGiUUID fails without MIG; then the GPU's own UUID is reported.
        match memory.gpu_uuid(view.descriptor)? {
            Ok(uuid) => out.0[info::UUID..info::UUID + 16].copy_from_slice(&uuid),
            Err(result) => return Ok(result),
        }
    }
    Ok(status::OK)
}

/// `rm_gpu_ops_dup_memory` -> `_nv046802rm` -> `_nv026760rm`: a reference of the
/// session's client to a user's memory object, and its description. Returns the handle
/// of the duplicate. `out` holds whatever was stored before a failure.
#[allow(clippy::too_many_arguments)]
pub fn dup_memory(
    api: &mut impl RmApi,
    objects: &mut impl Objects,
    memory: &mut impl Memory,
    locks: &mut impl Locks,
    device: &Device,
    user_client: u32,
    user_memory: u32,
    mut out: Option<&mut MemoryInfo>,
) -> Result<Result<u32, NvStatus>, Unavailable> {
    let client = device.session.handle;
    let result = locks.acquire(LockSet::WriteAll, client)?;
    if result != status::OK {
        return Ok(Err(result));
    }
    let mut body = || {
        api.interface(Interface::GpuLockInternal)?;
        let gpu = match objects.gpu_of_device(client, device.handle)? {
            Ok(gpu) => gpu,
            Err(result) => return Ok(Err(result)),
        };
        let view = match memory.memory(user_client, user_memory)? {
            Ok(view) => view,
            Err(result) => return Ok(Err(result)),
        };
        if let Err(refusal) = mappable(&view) {
            return refusal.map(Err);
        }
        if view.gpu_id.is_some_and(|owner| owner != gpu.gpu_id) {
            return Err(Unavailable(
                "memory of another GPU (indirect peer check) is not implemented",
            ));
        }
        // The duplicate made below is shallow: system memory gets its IOMMU mapping for
        // this GPU here, and loses it in free_duped_handle.
        if view.space == MemorySpace::System && !view.map_syscoh_over_bar1 && !view.egm {
            if view.gpu_id.is_none() {
                return Ok(Err(status::INVALID_STATE));
            }
            let result = memory.map_iommu(view.descriptor)?;
            if result != status::OK {
                return Ok(Err(result));
            }
        }
        if let Some(out) = out.as_deref_mut() {
            let result = fill_memory_info(memory, &view, out)?;
            if result != status::OK {
                return Ok(Err(result));
            }
        }
        let parent = match view.parent {
            ResourceKind::Subdevice => device.subhandle,
            ResourceKind::Device => device.handle,
            _ => {
                return Err(Unavailable(
                    "memory object whose parent is neither a device nor a subdevice",
                ))
            }
        };
        let mut duplicate = 0;
        let result = api.dup_object(
            client,
            parent,
            &mut duplicate,
            user_client,
            user_memory,
            DUP_REJECT_KERNEL_PRIVILEGE,
        )?;
        // _enablePeerAccess does nothing before Hopper.
        Ok(if result == status::OK {
            Ok(duplicate)
        } else {
            Err(result)
        })
    };
    let result = body();
    locks.release()?;
    result
}

/// `rm_gpu_ops_free_duped_handle` -> `_nv046808rm`. The handle is freed whatever the
/// lookups say; their status is returned.
pub fn free_duped_handle(
    api: &mut impl RmApi,
    objects: &mut impl Objects,
    memory: &mut impl Memory,
    locks: &mut impl Locks,
    device: &Device,
    handle: u32,
) -> Result<NvStatus, Unavailable> {
    let client = device.session.handle;
    let result = locks.acquire(LockSet::ReadNoGpu, client)?;
    if result != status::OK {
        return Ok(result);
    }
    let mut body = || {
        api.interface(Interface::GpuLockInternal)?;
        if let Err(result) = objects.gpu_of_device(client, device.handle)? {
            return Ok(result);
        }
        let view = match memory.memory(client, handle)? {
            Ok(view) => view,
            Err(result) => return Ok(result),
        };
        if view.space == MemorySpace::System && !view.map_syscoh_over_bar1 && !view.egm {
            memory.unmap_iommu(view.descriptor)?;
        }
        Ok(status::OK)
    };
    let result = body();
    let freed = api.free(client, handle);
    locks.release()?;
    freed?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopMemory;
    impl Memory for NoopMemory {
        fn memory(
            &mut self,
            _client: u32,
            _handle: u32,
        ) -> Result<Result<MemoryView, NvStatus>, Unavailable> {
            Err(Unavailable("unused"))
        }
        fn descriptor(&mut self, _descriptor: u64) -> Result<MemoryView, Unavailable> {
            Err(Unavailable("unused"))
        }
        fn release_descriptor(&mut self, _descriptor: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn page_addresses(
            &mut self,
            _descriptor: u64,
            _offset: u64,
            _page_size: u64,
            _out: &mut [u64],
        ) -> Result<(), Unavailable> {
            Ok(())
        }
        fn map_iommu(&mut self, _descriptor: u64) -> Result<NvStatus, Unavailable> {
            Ok(status::OK)
        }
        fn unmap_iommu(&mut self, _descriptor: u64) -> Result<(), Unavailable> {
            Ok(())
        }
        fn gpu_uuid(
            &mut self,
            _descriptor: u64,
        ) -> Result<Result<[u8; 16], NvStatus>, Unavailable> {
            Err(Unavailable("unused"))
        }
        fn evict_l2_system_memory(&mut self) -> Result<(), Unavailable> {
            Ok(())
        }
    }

    #[test]
    fn build_ptes_rejects_offset_plus_size_u64_wraparound() {
        let mut mem = NoopMemory;
        let view = MemoryView {
            descriptor: 1,
            space: MemorySpace::Video,
            gpu_id: Some(0xb300),
            parent: ResourceKind::Device,
            page_size: 0x1000,
            size: 0x4000,
            actual_size: 0x4000,
            contiguous: true,
            pte_kind: 0,
            mapping_kind: 0,
            compressible: false,
            gpu_uncached: false,
            device_read_only: false,
            encrypted: false,
            privileged: false,
            map_syscoh_over_bar1: false,
            egm: false,
            device_descendant: true,
        };
        let req = PteRequest::default();
        let mut out = [0u8; 64];
        // offset=0x1000, size=u64::MAX - 0xfff wraps wrapping_add to 0 <= 0x4000!
        let res = build_ptes(
            &mut mem,
            &view,
            true,
            0x1000,
            u64::MAX - 0xfff,
            &req,
            &mut out,
        )
        .unwrap();
        assert_eq!(res, Err(status::INVALID_LIMIT));
    }
}
