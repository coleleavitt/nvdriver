//! Copied-kernel-buffer FFI; no userspace address is dereferenced here.
//! C owns storage and serializes calls with registry/removal and RM operations.
use crate::{
    gpu::{GpuLease, KernelGpu},
    system_memory::{GpuLifetime, KernelSystemMemory},
};
use core::{ffi::c_void, mem, ptr, slice};
use nv_rs_abi::{NvStatus, RmAlloc, Wire};
use nv_rs_core::{
    dma::{Constraints, Pin, PinKind},
    system_memory::Policy,
};

impl GpuLifetime for Option<GpuLease> {
    fn hardware_ready(&self) -> bool {
        self.as_ref().is_some_and(GpuLease::hardware_ready)
    }
    fn close(&mut self) -> Result<(), NvStatus> {
        *self = None;
        Ok(())
    }
}
type Owner = KernelSystemMemory<Option<GpuLease>>;
#[repr(C)]
pub struct Config {
    root: u32,
    parent: u32,
    object: u32,
    dma_bits: u32,
    max_segment: u64,
    boundary_mask: u64,
    os_page: u64,
    gpu_page: u64,
    privilege: u32,
    cache_mode: u32,
    flags: u32,
    reserved: u32,
}
#[repr(C)]
pub struct Info {
    root: u32,
    parent: u32,
    object: u32,
    attr: u32,
    attr2: u32,
    reserved: u32,
    size: u64,
    limit: u64,
    device_address: u64,
}
pub struct PinStorage {
    owner: *mut Owner,
    pin: Option<Pin>,
}
const _: [(); 64] = [(); mem::size_of::<Config>()];
const _: [(); 48] = [(); mem::size_of::<Info>()];
fn valid<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize).is_multiple_of(mem::align_of::<T>())
}
fn code(result: Result<(), NvStatus>) -> u32 {
    result.err().unwrap_or(NvStatus::OK).0
}
unsafe extern "C" {
    fn nv_rs_copy_owned(destination: *mut c_void, source: *const c_void, bytes: usize);
}
/// Use the same-module C untyped-copy bridge to preserve pointer bytes and
/// potentially uninitialized padding. Caller forgets the source afterwards.
/// An explicit foreign symbol avoids unsupported compiler memcpy GOT lowering.
unsafe fn transfer_owner(destination: *mut Owner, source: &Owner) {
    unsafe {
        nv_rs_copy_owned(
            destination.cast(),
            (source as *const Owner).cast(),
            mem::size_of::<Owner>(),
        );
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_sysmem_state_size() -> usize {
    mem::size_of::<Owner>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_sysmem_state_align() -> usize {
    mem::align_of::<Owner>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_sysmem_pin_size() -> usize {
    mem::size_of::<PinStorage>()
}
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_sysmem_pin_align() -> usize {
    mem::align_of::<PinStorage>()
}
/// # Safety
/// Caller holds GPU registry lifetime lock and supplies valid kernel storage.
/// config comes from authenticated RM/actual HAL state, not user memory.
/// If initialized=1, close is mandatory even when the returned errno is nonzero.
/// Acquisition and final close run in active VFS/probe/removal or exit-joined
/// worker context, preserving executing module code through the final put.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_prepare(
    pci: *mut c_void,
    gpu: *mut KernelGpu,
    config: *const Config,
    storage: *mut Owner,
    initialized: *mut u32,
) -> i32 {
    unsafe {
        if !valid(config) || !valid(storage) || !valid(initialized) {
            return -22;
        }
        ptr::write(initialized, 0);
        let c = ptr::read(config);
        if c.flags & !15 != 0 || c.reserved != 0 || !(32..=64).contains(&c.dma_bits) {
            return -22;
        }
        let lease = match GpuLease::acquire_pinned(gpu) {
            Ok(lease) => lease,
            Err(error) => return error,
        };
        if !lease.matches_pci(pci) {
            return -22;
        }
        let policy = Policy {
            ready: false,
            privilege: c.privilege,
            vgx_hypervisor: c.flags & 1 != 0,
            virtualized_or_fwclient: c.flags & 2 != 0,
            confidential_computing: c.flags & 4 != 0,
            physical_contiguous: c.flags & 8 != 0,
            os_page_size: c.os_page,
            gpu_page_size: c.gpu_page,
            cpu_cache_mode: c.cache_mode,
        };
        let constraints = Constraints {
            dma_bits: c.dma_bits as u8,
            max_segment_bytes: c.max_segment,
            segment_boundary_mask: c.boundary_mask,
        };
        let preparation = Owner::prepare(
            pci,
            Some(lease),
            c.root,
            c.parent,
            c.object,
            policy,
            constraints,
        );
        let result = match &preparation {
            Ok(owner) => {
                transfer_owner(storage, owner);
                0
            }
            Err(failure) => {
                transfer_owner(storage, &failure.owner);
                failure.error
            }
        };
        // Ownership was copied into C's storage, including its raw/ManuallyDrop
        // fields. Keep explicit transfer semantics if Owner later gains Drop.
        // Wrapping the whole return in ManuallyDrop creates an extra large move
        // which this compiler lowers to an unsupported kernel GOT memcpy call.
        #[allow(clippy::forget_non_drop)]
        mem::forget(preparation);
        ptr::write(initialized, 1);
        result
    }
}
/// # Safety
/// Owner is initialized; buffers are independent copied kernel allocations of
/// the stated lengths. Caller serializes against close and every owner call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_allocate(
    owner: *mut Owner,
    request: *mut u8,
    request_bytes: usize,
    params: *mut u8,
    params_bytes: usize,
) -> u32 {
    // SAFETY: caller upholds this FFI entry's `# Safety` contract (`owner` is initialized and
    // serialized, and `request`/`params` are disjoint writable kernel buffers of their stated
    // lengths once validated non-null and exact-sized below).
    unsafe {
        if !valid(owner)
            || request.is_null()
            || params.is_null()
            || request_bytes != 48
            || params_bytes != 128
        {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let request = slice::from_raw_parts_mut(request, request_bytes);
        let mut decoded = match RmAlloc::decode(request) {
            Ok(request) => request,
            Err(_) => return NvStatus::INVALID_ARGUMENT.0,
        };
        let params = slice::from_raw_parts_mut(params, params_bytes);
        let status = (*owner).allocate(&mut decoded, params);
        nv_rs_core::le::idx::put_u32(request, 40, status.0);
        status.0
    }
}
/// # Safety
/// Pointers are valid independent kernel allocations; owner initialized/locked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_info(owner: *const Owner, output: *mut Info) -> u32 {
    unsafe {
        if !valid(owner) || !valid(output) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let Some(d) = (*owner).descriptor() else {
            return 0x40;
        };
        ptr::write(
            output,
            Info {
                root: d.root,
                parent: d.parent,
                object: d.object,
                attr: d.attr,
                attr2: d.attr2,
                reserved: 0,
                size: d.size,
                limit: d.limit,
                device_address: d.device_address,
            },
        );
        0
    }
}
/// # Safety
/// pin points to uninitialized correctly sized storage and cannot alias owner.
/// Caller retains owner/pin storage until unpin; close cannot consume live pins.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pin(
    owner: *mut Owner,
    kind: u32,
    pin: *mut PinStorage,
) -> u32 {
    unsafe {
        if !valid(owner) || !valid(pin) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let kind = match kind {
            1 => PinKind::GpuMapping,
            2 => PinKind::InFlight,
            _ => return NvStatus::INVALID_ARGUMENT.0,
        };
        match (*owner).pin(kind) {
            Ok(value) => {
                ptr::write(
                    pin,
                    PinStorage {
                        owner,
                        pin: Some(value),
                    },
                );
                0
            }
            Err(error) => error.0,
        }
    }
}
/// # Safety
/// Actual GPU mappings/work represented by pin have completed/been withdrawn.
/// Caller supplies live initialized pin storage and serialized live owner.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_unpin(owner: *mut Owner, pin: *mut PinStorage) -> u32 {
    unsafe {
        if !valid(owner) || !valid(pin) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        if (*pin).owner != owner {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        let Some(value) = (*pin).pin.take() else {
            return NvStatus::INVALID_ARGUMENT.0;
        };
        match (*owner).unpin_after_gpu_quiescence(value) {
            Ok(()) => 0,
            Err(failure) => {
                (*pin).pin = Some(failure.pin);
                0x40
            }
        }
    }
}
/// # Safety
/// Owner is live/serialized; caller establishes proper CPU/device ownership.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_sync(
    owner: *mut Owner,
    direction: u32,
    offset: u64,
    bytes: u64,
) -> u32 {
    unsafe {
        if !valid(owner) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        code(match direction {
            1 => (*owner).sync_for_device(offset, bytes),
            2 => (*owner).sync_for_cpu(offset, bytes),
            _ => Err(NvStatus::INVALID_ARGUMENT),
        })
    }
}
/// # Safety
/// Owner is initialized/serialized; caller frees storage only after NV_OK.
/// Caller remains in active VFS/probe/removal or exit-joined worker context
/// through the final module reference release and function return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_close(owner: *mut Owner) -> u32 {
    unsafe {
        if !valid(owner) {
            return NvStatus::INVALID_ARGUMENT.0;
        }
        code((*owner).close())
    }
}
