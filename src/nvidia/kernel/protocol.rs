//! Safe copied-buffer control protocol. Never dereferences wire pointers.
use nv_rs_abi::{AllocOsEvent, FreeOsEvent, NvStatus, RmControl, Wire};
use nv_rs_core::events::{EventError, EventTable, FileHandle};
pub const OUTER_MAX: usize = 16_384;
pub const EINVAL: i32 = -22;
pub const ENOTTY: i32 = -25;
pub const ENOSPC: i32 = -28;
pub const MAX_FILES: usize = 64;
pub const MAX_EVENTS: usize = 256;
pub struct Device {
    events: EventTable<MAX_EVENTS, MAX_FILES>,
}
pub struct File {
    pub(crate) handle: Option<FileHandle>,
    rm: nv_rs_core::rm::PerFileRm<64>,
    negotiated_version: [u8; 64],
    negotiated_version_len: u8,
}
pub static EMPTY_FILE: File = File {
    handle: None,
    rm: nv_rs_core::rm::PerFileRm::new(),
    negotiated_version: [0; 64],
    negotiated_version_len: 0,
};
impl Device {
    pub const fn new() -> Self {
        Self {
            events: EventTable::new(),
        }
    }
    pub fn open_handle(&mut self) -> Result<FileHandle, i32> {
        self.events.open_file().map_err(|_| ENOSPC)
    }
    pub fn close(&mut self, file: &mut File) -> i32 {
        let Some(h) = file.handle else { return EINVAL };
        if file.rm.close().is_err() {
            return -16;
        }
        match self.events.close_file(h) {
            Ok(()) => {
                file.handle = None;
                file.negotiated_version[0] = 0;
                file.negotiated_version_len = 0;
                0
            }
            Err(_) => -16,
        }
    }
    pub fn rm_preflight(&mut self, file: &mut File, command: u32, bytes: &mut [u8]) -> i32 {
        if file.handle.is_none() {
            return EINVAL;
        }
        if command != 0x2a {
            return 0;
        }
        match nv_rs_core::transport::preflight_control(bytes, &mut file.rm) {
            Ok(true) => 1,
            Ok(false) => 0,
            Err(_) => EINVAL,
        }
    }
    pub fn rm_ioctl(
        &mut self,
        file: &mut File,
        command: u32,
        bytes: &mut [u8],
        nested: Option<&mut [u8]>,
    ) -> i32 {
        if file.handle.is_none() {
            return EINVAL;
        }
        let root_free = if command == 0x29 {
            nv_rs_abi::RmFree::decode(bytes)
                .ok()
                .filter(|r| r.h_root == r.h_object)
                .map(|r| r.h_root)
        } else {
            None
        };
        let result = rm_ioctl(command, bytes, nested, &mut file.rm);
        if result == 0 {
            if let Some(root) = root_free {
                if nv_rs_abi::RmFree::decode(bytes).is_ok_and(|r| r.status == 0) {
                    self.events.purge_client(root);
                }
            }
        }
        result
    }
    pub fn ioctl(&mut self, file: &mut File, command: u32, bytes: &mut [u8]) -> i32 {
        let Some(h) = file.handle else { return EINVAL };
        if bytes.len() > OUTER_MAX {
            return EINVAL;
        }
        match command {
            200 => nv_rs_core::inventory::card_info(bytes, &nv_rs_core::inventory::EmptyInventory),
            210 => version_check(file, bytes),
            206 => {
                let Ok(mut request) = AllocOsEvent::decode(bytes) else {
                    return EINVAL;
                };
                request.status = match self.events.allocate(h, request.h_client, request.fd) {
                    Ok(_) => 0,
                    Err(EventError::Duplicate | EventError::Capacity | EventError::Overflow) => {
                        0x1a
                    }
                    Err(_) => 0x1f,
                };
                if request.encode(bytes).is_err() {
                    return EINVAL;
                }
                0
            }
            207 => {
                let Ok(mut request) = FreeOsEvent::decode(bytes) else {
                    return EINVAL;
                };
                request.status = match self.events.free(request.h_client, request.fd) {
                    Ok(()) => 0,
                    Err(_) => 0x28,
                };
                if request.encode(bytes).is_err() {
                    return EINVAL;
                }
                0
            }
            0x2a => {
                let Ok(mut request) = RmControl::decode(bytes) else {
                    return EINVAL;
                };
                request.status = nv_rs_core::controls::unsupported_device_control(request.cmd).0;
                if request.encode(bytes).is_err() {
                    return EINVAL;
                }
                0
            }
            _ => ENOTTY,
        }
    }
}
pub fn version_check(file: &mut File, bytes: &mut [u8]) -> i32 {
    let _ver_guard = crate::rmapi_node::VersionLockGuard::acquire();
    let cur_len = usize::from(file.negotiated_version_len).min(63);
    let mut cur_buf = [0u8; 64];
    let mut i = 0usize;
    while i < cur_len {
        cur_buf[i] = core::hint::black_box(file.negotiated_version[i]);
        i += 1;
    }
    let per_file = (cur_len > 0).then_some(&cur_buf[..cur_len]);
    nv_rs_core::rmapi::client::global_version_store().perform_version_check(
        bytes,
        per_file,
        |negotiated| {
            let len = negotiated.len().min(63);
            if len == 0 {
                return false;
            }
            let mut j = 0usize;
            while j < len {
                file.negotiated_version[j] = core::hint::black_box(negotiated[j]);
                j += 1;
            }
            file.negotiated_version[len] = 0;
            file.negotiated_version_len = len as u8;
            true
        },
    )
}
// Keep the status import checked against the core's explicit unsupported result.
const _: u32 = NvStatus::NOT_SUPPORTED.0;

/// Compute a single nested copy from the captured top-level wrapper. Serialized
/// and requested-rights operations are rejected by dispatch without following
/// any pointers. This planning call never changes driver state.
pub fn nested_plan(command: u32, bytes: &[u8]) -> Result<(u64, usize), i32> {
    let (pointer, length) = match command {
        0x2a => {
            let args = RmControl::decode(bytes).map_err(|_| EINVAL)?;
            if nv_rs_core::transport::is_null_control(args.cmd)
                || nv_rs_core::transport::control_flags_status(args.cmd, args.flags).is_some()
            {
                return Ok((0, 0));
            }
            if args.params == 0 && args.params_size != 0 {
                return Ok((0, 0));
            }
            (args.params, args.params_size as usize)
        }
        0x2b => {
            let args = nv_rs_core::transport::decode_alloc(bytes).map_err(|_| EINVAL)?;
            if args.flags != 0 || args.rights != 0 {
                return Ok((0, 0));
            }
            let class = if matches!(args.class, 0 | 1 | 0x41) {
                0x41
            } else {
                args.class
            };
            // the active interface's size, as the server's alloc checks it
            match nv_rs_core::rmapi::abi::parameter_size(class, args.params != 0) {
                Ok(length) => (args.params, length as usize),
                Err(_) => return Ok((0, 0)),
            }
        }
        0x29 => {
            if bytes.len() != 16 {
                return Err(EINVAL);
            }
            return Ok((0, 0));
        }
        _ => return Err(ENOTTY),
    };
    if length != 0 && pointer.checked_add(length as u64).is_none() {
        return Err(-75); // EOVERFLOW: adapter maps failed address range to NV1e.
    }
    Ok((pointer, length))
}

pub fn rm_ioctl<B: nv_rs_core::transport::RmBackend>(
    command: u32,
    bytes: &mut [u8],
    nested: Option<&mut [u8]>,
    backend: &mut B,
) -> i32 {
    use nv_rs_core::transport::{dispatch, TransportError};
    let request = match command {
        0x29 => nv_rs_abi::RM_FREE_IOCTL,
        0x2a => nv_rs_abi::RM_CONTROL_IOCTL,
        0x2b => {
            if bytes.len() == 32 {
                nv_rs_core::transport::RM_ALLOC_LEGACY_IOCTL
            } else {
                nv_rs_abi::RM_ALLOC_IOCTL
            }
        }
        _ => return ENOTTY,
    };
    match dispatch(request, bytes, nested, backend) {
        Ok(_) => 0,
        Err(TransportError::UnsupportedRequest) => ENOTTY,
        Err(_) => EINVAL,
    }
}

/// Nested RM copy faults use the NV status channel; only the outer wrapper
/// copy is a Linux transport failure. Preserve a pre-existing operation error
/// if output copy also fails (rmapi epilogue cpStatus ordering).
pub fn nested_copy_error(command: u32, bytes: &mut [u8], output: bool) -> i32 {
    let offset = match (command, bytes.len()) {
        (0x2a, 32) | (0x2b, 32) => 28,
        (0x2b, 48) => 40,
        _ => return EINVAL,
    };
    let status = nv_rs_core::le::idx::u32(bytes, offset);
    if !output || status == 0 {
        nv_rs_core::le::idx::put_u32(bytes, offset, 0x1e);
    }
    0
}
