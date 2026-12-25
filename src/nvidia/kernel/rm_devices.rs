//! Per-file0080/2080 references to a genuinely initialized GPU owner.
//! This is deliberately not constructed by PCI probe/PfSoftware: the attach
//! registry implementation must supply the completed StatePreInit/Init/Load
//! capability. No caller-ready flag or entire-constructor callback is accepted.
use crate::{
    gpu::GpuLease,
    rm_device_controls::{self, ClassState, HostState},
};
use nv_rs_abi::{NvStatus, RmAlloc, RmControl};
use nv_rs_core::{
    device_resources::{DeviceParams, DEVICE, SUBDEVICE},
    device_share::{ClientSecurityServices, SavedShare, ShareFacts},
    gpu::RuntimeVariant,
    resources::ResourceDescriptor,
    rm::{Object, ResourceBackend},
};
const INVALID_STATE: NvStatus = NvStatus(0x40);
/// Current facts read from the retained initialized runtime under its lock.
#[derive(Clone, Copy)]
pub struct Snapshot {
    pub device_instance: u32,
    pub gpu_mask: u32,
    pub physical_index: u32,
    pub subdevice_instance: u32,
    pub runtime: RuntimeVariant,
    pub firmware_client: bool,
    pub pending_recovery_96d: bool,
    pub limit_fullchip_reset: bool,
    pub fullchip_reset_917: bool,
    pub share: ShareFacts,
}
/// # Safety
/// Implement only for an actual successful initialized-owner lease supplied by
/// attach registration. It owns the complete engine/runtime graph and GPU/module
/// lifetime; PCI prepared or CPU PfSoftware construction is insufficient.
/// Methods read/execute real serialized runtime/OS policy. No success defaults.
pub unsafe trait InitializedGroup {
    type Subdevice: SubdeviceRegistration;
    type Access: GroupAccess<Subdevice = Self::Subdevice>;
    fn lease(&self) -> &GpuLease;
    /// Retain this exact generation/runtime/group identity for child VA/channel
    /// ownership. Never resolve the current registry slot by instance again.
    fn try_clone(&self) -> Result<Self, NvStatus>
    where
        Self: Sized;
    /// Owned, same-GPU operation guard and transitive runtime lease. It must
    /// not borrow this movable Group value; retain all runtime storage itself.
    fn access(&self) -> Result<Self::Access, NvStatus>;
}
/// Owns the real operation mutex and complete runtime lifetime through the
/// whole constructor transaction. Methods must not reacquire that mutex.
pub trait GroupAccess {
    type Subdevice: SubdeviceRegistration;
    fn snapshot(&mut self) -> Result<Snapshot, NvStatus>;
    fn api_lock_owned(&self) -> bool;
    fn host_state(&mut self) -> Result<HostState, NvStatus>;
    /// Own the real registered class rows and initialized suppression cache
    /// through this borrow. Read/initialize SuppressClassList from its actual
    /// registry owner first; missing service is Err, never default-empty.
    fn class_state(&mut self) -> Result<ClassState<'_>, NvStatus>;

    fn accessible(&mut self) -> Result<bool, NvStatus>;
    fn allocation_allowed(&mut self, class_bit: u32) -> Result<bool, NvStatus>;
    /// Allocate stable state and append actual per-GPU registration under this
    /// guard, rechecking removal before commit. Err publishes no registration.
    fn register_subdevice(&mut self, state: SubdeviceState) -> Result<Self::Subdevice, NvStatus>;
}
/// Stable software notification state initialized by actual057381. The registry
/// allocates/owns its stable storage before appending the GPU's subdevice list.
/// Registration callbacks must never borrow the movable per-file backend.
pub struct SubdeviceState {
    pub root: u32,
    pub handle: u32,
    pub device_handle: u32,
    pub device_instance: u32,
    pub subdevice_instance: u32,
    pub notification_actions: [u32; 198],
    pub notifier_memory_handle: u32,
    pub semaphore_memory_handle: u32,
    pub flag_6b2: bool,
}
/// Close removes the actual per-GPU registration and all associated notification
/// state. Err retains complete storage/callback ownership for retry.
pub trait SubdeviceRegistration {
    fn close(&mut self) -> Result<(), NvStatus>;
}
/// Required real attach/global-resource owner. Deviceinstance is a gpumgr
/// device-group index, never the prepared-registry slot/BDF/GPU_ID. Implement
/// acquisition using the real registered group and generational initialized
/// capability. Methods below are narrow ownership/OS operations, not an opaque
/// Device constructor or synthetic completion service.
pub trait RegistryOwner: ClientSecurityServices {
    type Group: InitializedGroup<Subdevice = Self::Subdevice>;
    type Subdevice: SubdeviceRegistration;
    fn acquire_device(&mut self, instance: u32) -> Result<Self::Group, NvStatus>;
    /// Original globally valid subdevice IDs0..7. One-member group resolves its
    /// sole GPU for any valid ID; multi-member resolution needs exact mapping.
    fn acquire_subdevice(
        &mut self,
        parent: &Self::Group,
        instance: u32,
    ) -> Result<Self::Group, NvStatus>;
    fn caller_privilege(&mut self) -> Result<u32, NvStatus>;
    fn release_vaspace(&mut self, token: u64) -> Result<(), NvStatus>;
}
enum Data<S> {
    Device { share: SavedShare },
    Subdevice { registration: S },
}
struct Entry<G, S> {
    object: Object,
    instance: u32,
    group: G,
    data: Data<S>,
}
/// Resource ownership is published in this table only after all construction
/// work succeeds. File teardown must retain this owner on any close failure.
pub struct Devices<R: RegistryOwner, const N: usize> {
    registry: R,
    entries: [Option<Entry<R::Group, R::Subdevice>>; N],
    next_cookie: u64,
}
impl<R: RegistryOwner, const N: usize> Devices<R, N> {
    pub const fn new(registry: R) -> Self {
        Self {
            registry,
            entries: [const { None }; N],
            next_cookie: 1,
        }
    }
    pub fn live_count(&self) -> usize {
        self.entries.iter().flatten().count()
    }
    fn slot(&self, object: Object) -> Option<usize> {
        self.entries
            .iter()
            .position(|x| x.as_ref().is_some_and(|e| e.object == object))
    }
    /// Inherit the actual parent owner for VA/channel construction. The owned
    /// capability must outlive pending DMA/reset/removal cleanup of that child.
    pub fn group_for_object(&self, object: Object) -> Result<R::Group, NvStatus> {
        self.entries[self.slot(object).ok_or(INVALID_STATE)?]
            .as_ref()
            .ok_or(INVALID_STATE)?
            .group
            .try_clone()
    }
    pub fn saved_share(&self, object: Object) -> Option<SavedShare> {
        match &self.entries[self.slot(object)?].as_ref()?.data {
            Data::Device { share } => Some(*share),
            _ => None,
        }
    }
    fn supported(snapshot: Snapshot) -> Result<(), NvStatus> {
        // Concrete ordinary V100/native path. Other real runtimes/groups need
        // their required RPC/SLI algorithms; none are silently skipped.
        if snapshot.runtime != RuntimeVariant::PfMonolithic
            || snapshot.firmware_client
            || snapshot.share.virtualized
            || snapshot.gpu_mask.count_ones() != 1
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if snapshot.physical_index >= 32
            || snapshot.gpu_mask != (1u32 << snapshot.physical_index)
            || snapshot.share.gpu_mask != snapshot.gpu_mask
        {
            return Err(INVALID_STATE);
        }
        Ok(())
    }
}
impl<R: RegistryOwner, const N: usize> ResourceBackend for Devices<R, N> {
    fn create(
        &mut self,
        descriptor: &'static ResourceDescriptor,
        parent: Object,
        request: &RmAlloc,
        params: &mut [u8],
    ) -> Result<u64, NvStatus> {
        if !matches!(descriptor.class, DEVICE | SUBDEVICE) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if parent.root != request.h_root || parent.handle != request.h_parent {
            return Err(NvStatus(0x36));
        }
        let slot = self
            .entries
            .iter()
            .position(Option::is_none)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let cookie = self.next_cookie;
        let next = cookie
            .checked_add(1)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let (instance, group, data, _access) = if descriptor.class == DEVICE {
            if parent.class != 0x41 {
                return Err(NvStatus(0x36));
            }
            let parameters = DeviceParams::decode(params)?;
            let group = self.registry.acquire_device(parameters.instance)?;
            group.lease().identity().map_err(|_| INVALID_STATE)?;
            let mut access = group.access()?;
            let snapshot = access.snapshot()?;
            Self::supported(snapshot)?;
            if snapshot.device_instance != parameters.instance {
                return Err(INVALID_STATE);
            }
            if snapshot.pending_recovery_96d {
                return Err(NvStatus(0x62));
            }
            let share = SavedShare::prepare(
                request.h_root,
                request.h_new,
                parameters,
                snapshot.share,
                &mut self.registry,
            )?;
            if parameters.flags & 0x6000 == 0x4000 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            if self.registry.caller_privilege()? < 2 && !access.accessible()? {
                return Err(NvStatus(0x1b));
            }
            if snapshot.limit_fullchip_reset && snapshot.fullchip_reset_917 {
                return Err(NvStatus(0x10));
            }
            if !access.allocation_allowed(2)? {
                return Err(NvStatus(0xffff));
            }
            (parameters.instance, group, Data::Device { share }, access)
        } else {
            if parent.class != DEVICE {
                return Err(NvStatus(0x36));
            }
            let parent_slot = self.slot(parent).ok_or(INVALID_STATE)?;
            let device = self.entries[parent_slot].as_ref().ok_or(INVALID_STATE)?;
            let instance = match params.len() {
                0 => 0,
                4 => u32::from_le_bytes(params.try_into().unwrap()),
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            };
            if instance >= 8 {
                return Err(NvStatus::INVALID_CLASS);
            }
            let group = self.registry.acquire_subdevice(&device.group, instance)?;
            group.lease().identity().map_err(|_| INVALID_STATE)?;
            let mut access = group.access()?;
            let snapshot = access.snapshot()?;
            Self::supported(snapshot)?;
            if snapshot.device_instance != device.instance {
                return Err(NvStatus::INVALID_CLASS);
            }
            if self.entries.iter().flatten().any(|e| {
                e.object.root == request.h_root
                    && e.object.parent == parent.handle
                    && e.object.class == SUBDEVICE
                    && e.instance == instance
            }) {
                return Err(NvStatus::INSUFFICIENT_RESOURCES);
            }
            if !access.allocation_allowed(4)? {
                return Err(NvStatus(0xffff));
            }
            let registration = access.register_subdevice(SubdeviceState {
                root: request.h_root,
                handle: request.h_new,
                device_handle: parent.handle,
                device_instance: device.instance,
                subdevice_instance: instance,
                notification_actions: [0; 198],
                notifier_memory_handle: 0,
                semaphore_memory_handle: 0,
                flag_6b2: false,
            })?;
            (instance, group, Data::Subdevice { registration }, access)
        };
        // No fallible call after a successful subdevice registration. Its
        // creator must validate removal at commit under the actual owner lock.
        if matches!(&data, Data::Device { .. }) {
            group.lease().identity().map_err(|_| INVALID_STATE)?;
        }
        let object = Object {
            root: request.h_root,
            handle: request.h_new,
            parent: parent.handle,
            class: descriptor.class,
            internal_class: descriptor.internal_class,
            cookie,
        };
        self.entries[slot] = Some(Entry {
            object,
            instance,
            group,
            data,
        });
        self.next_cookie = next;
        Ok(cookie)
    }
    fn destroy(&mut self, object: Object) -> Result<(), NvStatus> {
        let slot = self.slot(object).ok_or(INVALID_STATE)?;
        if self
            .entries
            .iter()
            .flatten()
            .any(|e| e.object.root == object.root && e.object.parent == object.handle)
        {
            return Err(INVALID_STATE);
        }
        let entry = self.entries[slot].as_mut().ok_or(INVALID_STATE)?;
        match &mut entry.data {
            Data::Device { share } => {
                if let Some(token) = share.vaspace {
                    self.registry.release_vaspace(token)?;
                    share.vaspace = None;
                }
            }
            Data::Subdevice { registration } => registration.close()?,
        }
        self.entries[slot] = None;
        Ok(())
    }
    fn control(&mut self, object: Object, request: &RmControl, params: &mut [u8]) -> NvStatus {
        let Some(slot) = self.slot(object) else {
            return INVALID_STATE;
        };
        let Some(entry) = self.entries[slot].as_mut() else {
            return INVALID_STATE;
        };
        if entry.group.lease().identity().is_err() {
            return INVALID_STATE;
        }
        if object.class == DEVICE && matches!(request.cmd, 0x801402 | 0x800292 | 0x800280) {
            let expected = match request.cmd {
                0x801402 => 3,
                0x800292 => rm_device_controls::CLASSLIST_BYTES,
                _ => 4,
            };
            if request.params_size as usize != expected || params.len() != expected {
                return NvStatus::INVALID_ARGUMENT;
            }
            let mut access = match entry.group.access() {
                Ok(a) => a,
                Err(e) => return e,
            };
            if request.cmd == 0x801402 {
                return match access.host_state() {
                    Ok(state) => rm_device_controls::host_caps_v2(params, state),
                    Err(e) => e,
                };
            }
            let api = access.api_lock_owned();
            if !api {
                return NvStatus(0x2f);
            }
            if request.cmd == 0x800292 {
                return match access.class_state() {
                    Ok(state) => rm_device_controls::class_list_v2(params, state, api),
                    Err(e) => e,
                };
            }
            let snapshot = match access.snapshot() {
                Ok(s) => s,
                Err(e) => return e,
            };
            nv_rs_core::le::idx::put_u32(params, 0, snapshot.gpu_mask.count_ones());
            return NvStatus::OK;
        }
        NvStatus::NOT_SUPPORTED
    }
}
impl<R: RegistryOwner, const N: usize> Drop for Devices<R, N> {
    fn drop(&mut self) {
        // Unclosed owners cannot safely drop live registrations. Normal file
        // close uses child-first ResourceBackend::destroy and retained retries.
        // Explicit misuse leaks its resources/module pins rather than UAF.
        for entry in &mut self.entries {
            if let Some(owner) = entry.take() {
                core::mem::forget(owner)
            }
        }
    }
}
