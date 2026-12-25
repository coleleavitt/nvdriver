//! Actual Linux registry base storage, plus mandatory NBSI fallback composition.
//! CPU-only configuration ownership does not establish GPU readiness.
use crate::{pf_software::PfSoftware, system_os::OsReference};
use core::{
    ffi::{c_char, c_void, CStr},
    mem::ManuallyDrop,
    num::NonZeroU64,
    ptr::NonNull,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::mmu::init::{Key, Registry, RegistryRead};
unsafe extern "C" {
    fn nv_rs_registry_write(
        context: *mut c_void,
        local: bool,
        key: *const c_char,
        kind: u32,
        data: *const c_void,
        bytes: usize,
    ) -> i32;
    fn nv_rs_registry_open(out: *mut *mut c_void) -> i32;
    fn nv_rs_registry_close(context: *mut c_void) -> i32;
    fn nv_rs_registry_read_string(
        context: *mut c_void,
        key: *const c_char,
        status: *mut u32,
        buffer: *mut c_void,
        bytes: *mut u32,
    ) -> i32;
    fn nv_rs_registry_read(
        context: *mut c_void,
        key: *const c_char,
        status: *mut u32,
        value: *mut u32,
    ) -> i32;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Parent(i32),
    ForeignParent,
    Backend(i32),
    Closed,
    Key,
}
pub struct Failure {
    pub error: Error,
    pub owner: LinuxRegistry,
}
pub struct LinuxRegistry {
    context: Option<NonNull<c_void>>,
    parent: Option<NonZeroU64>,
    os: Option<ManuallyDrop<OsReference>>,
    last: Option<(Key, NvStatus)>,
    reads: u64,
    device_context: Option<NonZeroU64>,
}
impl LinuxRegistry {
    #[allow(clippy::result_large_err)] // retains the actual system-child reference
    pub fn open(parent: &PfSoftware, os: OsReference) -> Result<Self, Failure> {
        let mut owner = Self {
            context: None,
            parent: None,
            os: Some(ManuallyDrop::new(os)),
            last: None,
            reads: 0,
            device_context: None,
        };
        let result = (|| {
            owner.parent = Some(parent.logical_base().map_err(Error::Parent)?);
            owner.validate_parent(parent)?;
            let mut raw = core::ptr::null_mut();
            let code = unsafe { nv_rs_registry_open(&mut raw) };
            if code != 0 {
                return Err(Error::Backend(code));
            }
            owner.context = Some(NonNull::new(raw).ok_or(Error::Backend(-14))?);
            Ok(())
        })();
        match result {
            Ok(()) => Ok(owner),
            Err(error) => Err(Failure { error, owner }),
        }
    }
    pub(crate) fn validate_parent(&self, parent: &PfSoftware) -> Result<(), Error> {
        if Some(parent.logical_base().map_err(Error::Parent)?) != self.parent {
            return Err(Error::ForeignParent);
        }
        let linked = parent
            .with_image(|image| u64::from_le_bytes(image[0x1e60..0x1e68].try_into().unwrap()))
            .map_err(Error::Parent)?;
        if linked != self.os.as_ref().ok_or(Error::Closed)?.logical_base().get() {
            return Err(Error::ForeignParent);
        }
        if let Some(expected) = self.device_context {
            let device = parent
                .with_image(|image| u64::from_le_bytes(image[0x9d8..0x9e0].try_into().unwrap()))
                .map_err(Error::Parent)?;
            if device != expected.get() {
                return Err(Error::ForeignParent);
            }
        }
        Ok(())
    }
    /// Bind only after the actual same-owner DeviceContext has been installed
    /// at GPU9d8. Legacy standalone contexts remain explicitly unassociated.
    /// # Safety
    /// The per-device owner holds its operation mutex and retains this exact
    /// typed context; logical is not an OBJOS or caller-created ready token.
    pub(crate) unsafe fn bind_device_context(
        &mut self,
        parent: &PfSoftware,
        logical: NonZeroU64,
    ) -> Result<(), Error> {
        self.validate_parent(parent)?;
        if self.device_context.is_some_and(|old| old != logical) {
            return Err(Error::ForeignParent);
        }
        let linked = parent
            .with_image(|image| u64::from_le_bytes(image[0x9d8..0x9e0].try_into().unwrap()))
            .map_err(Error::Parent)?;
        if linked != logical.get() {
            return Err(Error::ForeignParent);
        }
        self.device_context = Some(logical);
        Ok(())
    }
    /// Executes only osReadRegistryDwordBase/RmReadRegistryDword semantics. Any
    /// nonzero executed status requires real NBSI fallback at the outer call.
    pub fn read_base(&mut self, parent: &PfSoftware, key: Key) -> Result<RegistryRead, Error> {
        self.validate_parent(parent)?;
        let name = key.name().as_bytes();
        let mut buffer = [0u8; 64];
        if name.len() >= buffer.len() {
            return Err(Error::Key);
        }
        nv_rs_core::le::idx::copy(&mut buffer[..name.len()], name);
        let name = CStr::from_bytes_until_nul(&buffer).map_err(|_| Error::Key)?;
        let result = self.read_dword_base(parent, name)?;
        self.last = Some((key, result.status));
        Ok(result)
    }
    /// Named actual DWORD base read for constructed non-MMU owners. Missing
    /// values retain executed NV status; this never supplies NBSI/default data.
    /// The last MMU-key record remains unchanged; the actual read counter grows.
    pub fn read_dword_base(
        &mut self,
        parent: &PfSoftware,
        key: &CStr,
    ) -> Result<RegistryRead, Error> {
        self.validate_parent(parent)?;
        let context = self.context.ok_or(Error::Closed)?;
        let mut status = 0x40;
        let mut value = 0;
        let code =
            unsafe { nv_rs_registry_read(context.as_ptr(), key.as_ptr(), &mut status, &mut value) };
        if code != 0 {
            return Err(Error::Backend(code));
        }
        self.reads = self.reads.saturating_add(1);
        Ok(RegistryRead {
            status: NvStatus(status),
            value,
        })
    }
    /// Internal actual configuration producer; serializes with reads/close.
    /// Stores raw STRING bytes including their supplied terminator/length.
    pub fn write_string(
        &mut self,
        parent: &PfSoftware,
        local: bool,
        key: &CStr,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.validate_parent(parent)?;
        let context = self.context.ok_or(Error::Closed)?;
        let status = unsafe {
            nv_rs_registry_write(
                context.as_ptr(),
                local,
                key.as_ptr(),
                3,
                bytes.as_ptr().cast(),
                bytes.len(),
            )
        };
        if status != 0 {
            return Err(Error::Backend(status));
        }
        Ok(())
    }
    /// Actual osReadRegistryStringBase only. Every executed nonzero status
    /// requires the separate real046529 NBSI fallback at the outer call.
    /// Caller serializes this registry owner; key is a trusted terminated key.
    pub fn read_string_base(
        &mut self,
        parent: &PfSoftware,
        key: &CStr,
        buffer: &mut [u8],
        bytes: &mut u32,
    ) -> Result<NvStatus, Error> {
        self.validate_parent(parent)?;
        let context = self.context.ok_or(Error::Closed)?;
        if buffer.is_empty() || *bytes as usize > buffer.len() {
            return Err(Error::Key);
        }
        let mut status = 0x40;
        let code = unsafe {
            nv_rs_registry_read_string(
                context.as_ptr(),
                key.as_ptr(),
                &mut status,
                buffer.as_mut_ptr().cast(),
                bytes,
            )
        };
        if code != 0 {
            return Err(Error::Backend(code));
        }
        Ok(NvStatus(status))
    }
    pub fn last_base_status(&self) -> Option<(Key, NvStatus)> {
        self.last
    }
    pub fn executed_reads(&self) -> u64 {
        self.reads
    }
    pub fn close(&mut self) -> Result<(), Error> {
        if let Some(context) = self.context {
            let code = unsafe { nv_rs_registry_close(context.as_ptr()) };
            if code != 0 {
                return Err(Error::Backend(code));
            }
            self.context = None;
        }
        if let Some(mut os) = self.os.take() {
            unsafe { ManuallyDrop::drop(&mut os) }
        }
        self.parent = None;
        self.device_context = None;
        Ok(())
    }
}
impl Drop for LinuxRegistry {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// A concrete owned NBSI reader must implement this before the whole original
/// osReadRegistryDword can execute on a missing base key. No default exists.
pub trait NbsiRegistry {
    fn read_nbsi(&mut self, parent: &PfSoftware, key: Key) -> Result<RegistryRead, NvStatus>;
}
pub struct CompleteRegistry<'a, 'p, 'n> {
    base: &'a mut LinuxRegistry,
    parent: &'p PfSoftware,
    nbsi: Option<&'n mut dyn NbsiRegistry>,
    missing_nbsi: bool,
    last_base_error: Option<Error>,
}
impl<'a, 'p, 'n> CompleteRegistry<'a, 'p, 'n> {
    pub fn new(
        base: &'a mut LinuxRegistry,
        parent: &'p PfSoftware,
        nbsi: Option<&'n mut dyn NbsiRegistry>,
    ) -> Self {
        Self {
            base,
            parent,
            nbsi,
            missing_nbsi: false,
            last_base_error: None,
        }
    }
    pub fn last_base_error(&self) -> Option<Error> {
        self.last_base_error
    }
    pub fn missing_nbsi(&self) -> bool {
        self.missing_nbsi
    }
}
impl Registry for CompleteRegistry<'_, '_, '_> {
    fn read(&mut self, key: Key) -> Result<RegistryRead, NvStatus> {
        self.last_base_error = None;
        let base = match self.base.read_base(self.parent, key) {
            Ok(value) => value,
            Err(error) => {
                self.last_base_error = Some(error);
                return Err(NvStatus(0x40));
            }
        };
        if base.status == NvStatus::OK {
            return Ok(base);
        }
        match self.nbsi.as_mut() {
            Some(nbsi) => nbsi.read_nbsi(self.parent, key),
            None => {
                self.missing_nbsi = true;
                Err(NvStatus::NOT_SUPPORTED)
            }
        }
    }
}

/// Actual046529 provider is separate from DWORD/NBSI composition. An absent
/// provider is not an executed missing string and cannot initialize an empty
/// SuppressClassList cache. No implementation/default success is installed.
pub trait NbsiStringRegistry {
    fn read_string_nbsi(
        &mut self,
        parent: &PfSoftware,
        key: &CStr,
        buffer: &mut [u8],
        bytes: &mut u32,
    ) -> Result<NvStatus, NvStatus>;
}
pub struct CompleteStringRegistry<'a, 'p, 'n> {
    base: &'a mut LinuxRegistry,
    parent: &'p PfSoftware,
    nbsi: Option<&'n mut dyn NbsiStringRegistry>,
}
impl<'a, 'p, 'n> CompleteStringRegistry<'a, 'p, 'n> {
    pub fn new(
        base: &'a mut LinuxRegistry,
        parent: &'p PfSoftware,
        nbsi: Option<&'n mut dyn NbsiStringRegistry>,
    ) -> Self {
        Self { base, parent, nbsi }
    }
    pub fn read(
        &mut self,
        key: &CStr,
        buffer: &mut [u8],
        bytes: &mut u32,
    ) -> Result<NvStatus, NvStatus> {
        let status = self
            .base
            .read_string_base(self.parent, key, buffer, bytes)
            .map_err(|_| NvStatus(0x40))?;
        if status == NvStatus::OK {
            return Ok(status);
        }
        self.nbsi
            .as_mut()
            .ok_or(NvStatus::NOT_SUPPORTED)?
            .read_string_nbsi(self.parent, key, buffer, bytes)
    }
}

/// Mandatory named NBSI DWORD route for non-MMU policies. No default exists.
pub trait NbsiDwordRegistry {
    fn read_dword_nbsi(
        &mut self,
        parent: &PfSoftware,
        key: &CStr,
    ) -> Result<RegistryRead, NvStatus>;
}
pub struct CompleteDwordRegistry<'a, 'p, 'n> {
    base: &'a mut LinuxRegistry,
    parent: &'p PfSoftware,
    nbsi: &'n mut dyn NbsiDwordRegistry,
    last_base_error: Option<Error>,
}
impl<'a, 'p, 'n> CompleteDwordRegistry<'a, 'p, 'n> {
    pub fn new(
        base: &'a mut LinuxRegistry,
        parent: &'p PfSoftware,
        nbsi: &'n mut dyn NbsiDwordRegistry,
    ) -> Self {
        Self {
            base,
            parent,
            nbsi,
            last_base_error: None,
        }
    }
    pub fn last_base_error(&self) -> Option<Error> {
        self.last_base_error
    }
    pub fn read(&mut self, key: &CStr) -> Result<RegistryRead, NvStatus> {
        self.last_base_error = None;
        let base = self
            .base
            .read_dword_base(self.parent, key)
            .map_err(|error| {
                self.last_base_error = Some(error);
                NvStatus(0x40)
            })?;
        if base.status == NvStatus::OK {
            Ok(base)
        } else {
            self.nbsi.read_dword_nbsi(self.parent, key)
        }
    }
}
