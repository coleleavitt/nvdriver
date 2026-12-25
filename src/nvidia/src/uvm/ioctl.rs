//! The `/dev/nvidia-uvm` ioctl interface of nvidia-uvm 580.178.04: command numbers,
//! parameter block sizes and field offsets.
//!
//! Evidence: the public source of the module (`uvm_ioctl.h`, `uvm_linux_ioctl.h`, the
//! routing table of `uvm_ioctl` in `uvm.c`), with sizes and offsets computed by the C
//! compiler from those headers (`tools/check_uvm_ioctl_layout.py`, record
//! `target/uvm/ioctl-layout.txt`, compared by `va_space_tests`). The sizes of the sixteen
//! commands libcuda issues also equal the captured request sizes of the original.
//!
//! The command number carries no size: the module copies `sizeof(params)` bytes in,
//! overwrites `rmStatus`, runs the handler and copies the whole block back. The ioctl
//! system call itself returns 0 whenever that copy succeeded.

/// One entry of the routing table of `uvm_ioctl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub command: u32,
    pub name: &'static str,
    /// `sizeof(<NAME>_PARAMS)`.
    pub size: usize,
    /// Offset of the `NV_STATUS rmStatus` member.
    pub status: usize,
    /// The handler runs only on a file whose `UVM_INITIALIZE` succeeded; otherwise
    /// `rmStatus` is `NV_ERR_ILLEGAL_ACTION`.
    pub needs_va_space: bool,
    /// The module allocates the block from the heap (`UVM_ROUTE_CMD_ALLOC_*`); a failed
    /// allocation makes the system call return `-ENOMEM`.
    pub heap: bool,
}

pub const fn route(
    command: u32,
    name: &'static str,
    size: usize,
    status: usize,
    needs_va_space: bool,
    heap: bool,
) -> Route {
    Route {
        command,
        name,
        size,
        status,
        needs_va_space,
        heap,
    }
}

pub const UVM_INITIALIZE: u32 = 0x3000_0001;
/// Accepted on any file and answered with 0 without touching user memory.
pub const UVM_DEINITIALIZE: u32 = 0x3000_0002;
pub const UVM_RESERVE_VA: u32 = 0x01;
pub const UVM_RELEASE_VA: u32 = 0x02;
pub const UVM_REGION_COMMIT: u32 = 0x03;
pub const UVM_REGION_DECOMMIT: u32 = 0x04;
pub const UVM_REGION_SET_STREAM: u32 = 0x05;
pub const UVM_SET_STREAM_RUNNING: u32 = 0x06;
pub const UVM_SET_STREAM_STOPPED: u32 = 0x07;
pub const UVM_RUN_TEST: u32 = 0x09;
pub const UVM_ADD_SESSION: u32 = 0x0a;
pub const UVM_REMOVE_SESSION: u32 = 0x0b;
pub const UVM_ENABLE_COUNTERS: u32 = 0x0c;
pub const UVM_MAP_COUNTER: u32 = 0x0d;
pub const UVM_CREATE_EVENT_QUEUE: u32 = 0x0e;
pub const UVM_REMOVE_EVENT_QUEUE: u32 = 0x0f;
pub const UVM_MAP_EVENT_QUEUE: u32 = 0x10;
pub const UVM_EVENT_CTRL: u32 = 0x11;
pub const UVM_REGISTER_MPS_SERVER: u32 = 0x12;
pub const UVM_REGISTER_MPS_CLIENT: u32 = 0x13;
pub const UVM_GET_GPU_UUID_TABLE: u32 = 0x14;
pub const UVM_CREATE_RANGE_GROUP: u32 = 0x17;
pub const UVM_MEM_MAP: u32 = 0x23;
pub const UVM_IS_8_SUPPORTED: u32 = 0x7ff;
pub const UVM_DESTROY_RANGE_GROUP: u32 = 0x18;
pub const UVM_REGISTER_GPU_VASPACE: u32 = 0x19;
pub const UVM_UNREGISTER_GPU_VASPACE: u32 = 0x1a;
pub const UVM_REGISTER_CHANNEL: u32 = 0x1b;
pub const UVM_UNREGISTER_CHANNEL: u32 = 0x1c;
pub const UVM_ENABLE_PEER_ACCESS: u32 = 0x1d;
pub const UVM_DISABLE_PEER_ACCESS: u32 = 0x1e;
pub const UVM_SET_RANGE_GROUP: u32 = 0x1f;
pub const UVM_MAP_EXTERNAL_ALLOCATION: u32 = 0x21;
pub const UVM_FREE: u32 = 0x22;
pub const UVM_REGISTER_GPU: u32 = 0x25;
pub const UVM_UNREGISTER_GPU: u32 = 0x26;
pub const UVM_PAGEABLE_MEM_ACCESS: u32 = 0x27;
pub const UVM_PREVENT_MIGRATION_RANGE_GROUPS: u32 = 0x28;
pub const UVM_ALLOW_MIGRATION_RANGE_GROUPS: u32 = 0x29;
pub const UVM_SET_PREFERRED_LOCATION: u32 = 0x2a;
pub const UVM_UNSET_PREFERRED_LOCATION: u32 = 0x2b;
pub const UVM_ENABLE_READ_DUPLICATION: u32 = 0x2c;
pub const UVM_DISABLE_READ_DUPLICATION: u32 = 0x2d;
pub const UVM_SET_ACCESSED_BY: u32 = 0x2e;
pub const UVM_UNSET_ACCESSED_BY: u32 = 0x2f;
pub const UVM_MIGRATE: u32 = 0x33;
pub const UVM_MIGRATE_RANGE_GROUP: u32 = 0x35;
pub const UVM_ENABLE_SYSTEM_WIDE_ATOMICS: u32 = 0x36;
pub const UVM_DISABLE_SYSTEM_WIDE_ATOMICS: u32 = 0x37;
pub const UVM_TOOLS_INIT_EVENT_TRACKER: u32 = 0x38;
pub const UVM_TOOLS_SET_NOTIFICATION_THRESHOLD: u32 = 0x39;
pub const UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS: u32 = 0x3a;
pub const UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS: u32 = 0x3b;
pub const UVM_TOOLS_ENABLE_COUNTERS: u32 = 0x3c;
pub const UVM_TOOLS_DISABLE_COUNTERS: u32 = 0x3d;
pub const UVM_TOOLS_READ_PROCESS_MEMORY: u32 = 0x3e;
pub const UVM_TOOLS_WRITE_PROCESS_MEMORY: u32 = 0x3f;
pub const UVM_TOOLS_GET_PROCESSOR_UUID_TABLE: u32 = 0x40;
pub const UVM_MAP_DYNAMIC_PARALLELISM_REGION: u32 = 0x41;
pub const UVM_UNMAP_EXTERNAL: u32 = 0x42;
pub const UVM_TOOLS_FLUSH_EVENTS: u32 = 0x43;
pub const UVM_ALLOC_SEMAPHORE_POOL: u32 = 0x44;
pub const UVM_CLEAN_UP_ZOMBIE_RESOURCES: u32 = 0x45;
pub const UVM_PAGEABLE_MEM_ACCESS_ON_GPU: u32 = 0x46;
pub const UVM_POPULATE_PAGEABLE: u32 = 0x47;
pub const UVM_VALIDATE_VA_RANGE: u32 = 0x48;
pub const UVM_CREATE_EXTERNAL_RANGE: u32 = 0x49;
pub const UVM_MAP_EXTERNAL_SPARSE: u32 = 0x4a;
pub const UVM_MM_INITIALIZE: u32 = 0x4b;
pub const UVM_TOOLS_INIT_EVENT_TRACKER_V2: u32 = 0x4c;
pub const UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2: u32 = 0x4d;
pub const UVM_ALLOC_DEVICE_P2P: u32 = 0x4e;
pub const UVM_CLEAR_ALL_ACCESS_COUNTERS: u32 = 0x4f;
pub const UVM_DISCARD: u32 = 0x50;

/// `UVM_MAX_GPUS`: capacity of the per-GPU attribute arrays.
pub const MAX_GPUS: usize = 0x100;
/// `sizeof(UvmGpuMappingAttributes)`: UUID (16 bytes), mapping type, caching type, format
/// type, element bits, compression type.
pub const ATTRIBUTES_SIZE: usize = 0x24;
/// `UVM_INIT_FLAGS_MASK` (DISABLE_HMM | MULTI_PROCESS_SHARING_MODE), 580.178.04 `uvm_types.h:69-71`.
pub const INIT_FLAGS_MASK: u64 = 3;
pub const INIT_FLAGS_MULTI_PROCESS_SHARING_MODE: u64 = 2;
/// `UVM_INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS` (bit 0, 615.71.09 `uvm_types.h:66`): the VA space's pageable memory is
/// accessed in place and never migrated (`uvm_va_space_init_pageable_migrations_enabled`, `uvm_va_space.c:205-217`).
pub const INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS: u64 = 1;
/// `UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS`, from R610 on (610.43.02 and 620.73.04
/// `uvm_types.h:68`); 580.178.04, 590.44.01 and 595.112.13 have no such flag.
pub const INIT_FLAGS_DISABLE_PAGEABLE_ACCESS: u64 = 4;
/// `UVM_INIT_FLAGS_MASK` from R610 on (610.43.02, 615.71.09 and 620.73.04 `uvm_types.h:63-69`):
/// DISABLE_PAGEABLE_MIGRATIONS (bit 0, the old DISABLE_HMM) | MULTI_PROCESS_SHARING_MODE |
/// DISABLE_PAGEABLE_ACCESS.
pub const INIT_FLAGS_MASK_R610: u64 = 7;
/// The first RM major whose `UVM_INIT_FLAGS_MASK` is [`INIT_FLAGS_MASK_R610`]. The public
/// releases before it (590.44.01, 590.48.01, 595.44.02 through 595.112.13, `uvm_types.h:62-64`)
/// still have 0x3; there is no public release between 595.112.13 and 610.43.02.
pub const INIT_FLAGS_MASK_R610_MIN_MAJOR: u32 = 610;

/// The `UVM_INIT_FLAGS_MASK` that `uvm_va_space_create` checks (580.178.04 `uvm_va_space.c:188`,
/// 595.112.07 `uvm_va_space.c:191`, 620.73.04 `uvm_va_space.c:253`) in the stock release of the
/// RM major the opening process negotiated: R610's mask from 610 on, 0x3 before it and when no
/// major is known. This is a different cutover from the R595+ `UVM_FREE` and
/// `UVM_UNREGISTER_CHANNEL` layout latch of [`route_for_file`].
pub const fn init_flags_mask_for_rm_major(negotiated_major: Option<u32>) -> u64 {
    match negotiated_major {
        Some(major) if major >= INIT_FLAGS_MASK_R610_MIN_MAJOR => INIT_FLAGS_MASK_R610,
        _ => INIT_FLAGS_MASK,
    }
}

/// The routing table of `uvm_ioctl`, in source order.
pub const ROUTES: [Route; 45] = [
    route(0x30000001, "UVM_INITIALIZE", 0x10, 0x8, false, false),
    route(0x4b, "UVM_MM_INITIALIZE", 0x8, 0x4, false, false),
    route(0x27, "UVM_PAGEABLE_MEM_ACCESS", 0x8, 0x4, true, false),
    route(
        0x46,
        "UVM_PAGEABLE_MEM_ACCESS_ON_GPU",
        0x18,
        0x14,
        true,
        false,
    ),
    route(0x25, "UVM_REGISTER_GPU", 0x28, 0x24, true, false),
    route(0x26, "UVM_UNREGISTER_GPU", 0x14, 0x10, true, false),
    route(0x17, "UVM_CREATE_RANGE_GROUP", 0x10, 0x8, true, false),
    route(0x18, "UVM_DESTROY_RANGE_GROUP", 0x10, 0x8, true, false),
    route(0x1d, "UVM_ENABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x1e, "UVM_DISABLE_PEER_ACCESS", 0x24, 0x20, true, false),
    route(0x1f, "UVM_SET_RANGE_GROUP", 0x20, 0x18, true, false),
    route(0x49, "UVM_CREATE_EXTERNAL_RANGE", 0x18, 0x10, true, false),
    route(
        0x21,
        "UVM_MAP_EXTERNAL_ALLOCATION",
        0x2430,
        0x242c,
        true,
        true,
    ),
    route(0x4a, "UVM_MAP_EXTERNAL_SPARSE", 0x28, 0x20, true, false),
    route(0x22, "UVM_FREE", 0x18, 0x10, true, false),
    route(0x50, "UVM_DISCARD", 0x20, 0x18, true, false),
    route(
        0x28,
        "UVM_PREVENT_MIGRATION_RANGE_GROUPS",
        0x110,
        0x108,
        true,
        false,
    ),
    route(
        0x29,
        "UVM_ALLOW_MIGRATION_RANGE_GROUPS",
        0x110,
        0x108,
        true,
        false,
    ),
    route(0x2a, "UVM_SET_PREFERRED_LOCATION", 0x28, 0x24, true, false),
    route(
        0x2b,
        "UVM_UNSET_PREFERRED_LOCATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x2e, "UVM_SET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x2f, "UVM_UNSET_ACCESSED_BY", 0x28, 0x20, true, false),
    route(0x19, "UVM_REGISTER_GPU_VASPACE", 0x20, 0x1c, true, false),
    route(0x1a, "UVM_UNREGISTER_GPU_VASPACE", 0x14, 0x10, true, false),
    route(0x1b, "UVM_REGISTER_CHANNEL", 0x38, 0x30, true, false),
    route(0x1c, "UVM_UNREGISTER_CHANNEL", 0x1c, 0x18, true, false),
    route(0x2c, "UVM_ENABLE_READ_DUPLICATION", 0x18, 0x10, true, false),
    route(
        0x2d,
        "UVM_DISABLE_READ_DUPLICATION",
        0x18,
        0x10,
        true,
        false,
    ),
    route(0x33, "UVM_MIGRATE", 0x50, 0x48, true, false),
    route(
        0x36,
        "UVM_ENABLE_SYSTEM_WIDE_ATOMICS",
        0x14,
        0x10,
        true,
        false,
    ),
    route(
        0x37,
        "UVM_DISABLE_SYSTEM_WIDE_ATOMICS",
        0x14,
        0x10,
        true,
        false,
    ),
    route(
        0x3e,
        "UVM_TOOLS_READ_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x3f,
        "UVM_TOOLS_WRITE_PROCESS_MEMORY",
        0x28,
        0x20,
        true,
        false,
    ),
    route(
        0x40,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE",
        0x10,
        0x8,
        true,
        false,
    ),
    route(
        0x41,
        "UVM_MAP_DYNAMIC_PARALLELISM_REGION",
        0x28,
        0x20,
        true,
        false,
    ),
    route(0x42, "UVM_UNMAP_EXTERNAL", 0x28, 0x20, true, false),
    route(0x35, "UVM_MIGRATE_RANGE_GROUP", 0x20, 0x18, true, false),
    route(0x43, "UVM_TOOLS_FLUSH_EVENTS", 0x4, 0x0, true, false),
    route(0x44, "UVM_ALLOC_SEMAPHORE_POOL", 0x2420, 0x2418, true, true),
    route(0x45, "UVM_CLEAN_UP_ZOMBIE_RESOURCES", 0x4, 0x0, true, false),
    route(0x47, "UVM_POPULATE_PAGEABLE", 0x18, 0x14, true, false),
    route(0x48, "UVM_VALIDATE_VA_RANGE", 0x18, 0x10, true, false),
    route(
        0x4d,
        "UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2",
        0x10,
        0x8,
        true,
        false,
    ),
    route(0x4e, "UVM_ALLOC_DEVICE_P2P", 0x38, 0x34, true, false),
    route(0x4f, "UVM_CLEAR_ALL_ACCESS_COUNTERS", 0x4, 0x0, true, false),
];

/// The other commands of stock 580.178.04 `uvm_ioctl.h` (MPS, GPU UUID table, UVM_TOOLS, and legacy
/// region/session/test ioctls), with their header sizes. `uvm_ioctl` in `uvm.c` routes none of them on
/// `/dev/nvidia-uvm`; only [`TOOLS_NODE_COMMANDS`] are dispatched under the 580 interface (see [`route_in`]).
/// The table stays complete because `tools/driver_profile.py` and `tools/diff_uvm_ioctls.py` read it as
/// the 580 header inventory.
pub const EXT_ROUTES: [Route; 28] = [
    route(0x01, "UVM_RESERVE_VA", 0x18, 0x10, true, false),
    route(0x02, "UVM_RELEASE_VA", 0x18, 0x10, true, false),
    route(0x03, "UVM_REGION_COMMIT", 0x30, 0x28, true, false),
    route(0x04, "UVM_REGION_DECOMMIT", 0x18, 0x10, true, false),
    route(0x05, "UVM_REGION_SET_STREAM", 0x30, 0x28, true, false),
    route(0x06, "UVM_SET_STREAM_RUNNING", 0x10, 0x08, true, false),
    route(0x07, "UVM_SET_STREAM_STOPPED", 0x110, 0x108, true, false),
    route(0x09, "UVM_RUN_TEST", 0x2c, 0x28, true, false),
    route(0x0a, "UVM_ADD_SESSION", 0x18, 0x14, true, false),
    route(0x0b, "UVM_REMOVE_SESSION", 0x08, 0x04, true, false),
    route(0x0c, "UVM_ENABLE_COUNTERS", 0x38c, 0x388, true, false),
    route(0x0d, "UVM_MAP_COUNTER", 0x30, 0x28, true, false),
    route(0x0e, "UVM_CREATE_EVENT_QUEUE", 0x20, 0x1c, true, false),
    route(0x0f, "UVM_REMOVE_EVENT_QUEUE", 0x0c, 0x08, true, false),
    route(0x10, "UVM_MAP_EVENT_QUEUE", 0x38, 0x30, true, false),
    route(0x11, "UVM_EVENT_CTRL", 0x14, 0x10, true, false),
    route(0x12, "UVM_REGISTER_MPS_SERVER", 0x218, 0x210, true, false),
    route(0x13, "UVM_REGISTER_MPS_CLIENT", 0x10, 0x08, true, false),
    route(0x14, "UVM_GET_GPU_UUID_TABLE", 0x208, 0x204, true, false),
    route(0x23, "UVM_MEM_MAP", 0x18, 0x10, true, false),
    route(
        0x38,
        "UVM_TOOLS_INIT_EVENT_TRACKER",
        0x38,
        0x30,
        false,
        false,
    ),
    route(
        0x39,
        "UVM_TOOLS_SET_NOTIFICATION_THRESHOLD",
        0x08,
        0x04,
        false,
        false,
    ),
    route(
        0x3a,
        "UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(
        0x3b,
        "UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS",
        0x10,
        0x08,
        false,
        false,
    ),
    route(0x3c, "UVM_TOOLS_ENABLE_COUNTERS", 0x10, 0x08, false, false),
    route(0x3d, "UVM_TOOLS_DISABLE_COUNTERS", 0x10, 0x08, false, false),
    route(
        0x4c,
        "UVM_TOOLS_INIT_EVENT_TRACKER_V2",
        0x38,
        0x30,
        false,
        false,
    ),
    route(0x7ff, "UVM_IS_8_SUPPORTED", 0x08, 0x04, true, false),
];

/// The commands stock serves on `/dev/nvidia-uvm-tools` (`uvm_tools.c` `uvm_tools_unlocked_ioctl`:
/// INIT_EVENT_TRACKER(_V2), SET_NOTIFICATION_THRESHOLD, EVENT_QUEUE_ENABLE/DISABLE_EVENTS,
/// ENABLE/DISABLE_COUNTERS). nvidia_rs has no separate tools node and answers them on the UVM file.
pub const TOOLS_NODE_COMMANDS: [u32; 7] = [0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x4c];

pub fn route_of(command: u32) -> Option<&'static Route> {
    ROUTES
        .iter()
        .chain(EXT_ROUTES.iter())
        .find(|route| route.command == command)
}

/// The route 580.178.04 dispatches `command` with: one of the 45 `uvm_ioctl` routes of `uvm.c`, or a
/// tools-node command. Every other number, the legacy ones of [`EXT_ROUTES`] included, falls through
/// to `uvm_test_ioctl`, which returns `-ENOSYS` without reading the block while the module parameter
/// `uvm_enable_builtin_tests` is 0 (`uvm_test.c`).
pub fn route_580(command: u32) -> Option<&'static Route> {
    route_of(command).filter(|route| {
        ROUTES.iter().any(|r| r.command == route.command)
            || TOOLS_NODE_COMMANDS.contains(&route.command)
    })
}

/// The route of `command` under the active RM API (see `rmapi::abi`).
pub fn route_in(abi: crate::rmapi::abi::Abi, command: u32) -> Option<&'static Route> {
    match abi {
        crate::rmapi::abi::Abi::R580 => route_580(command),
        // a GMCAPI release: the profile's routes (blocks that changed, new commands), its removed commands
        // unknown, everything else as 580.178.04 (`tools/driver_profile.py`, from the release's `uvm_ioctl.h`)
        crate::rmapi::abi::Abi::Gmc => {
            let uvm = &crate::profile::current().uvm;
            if uvm.removed.contains(&command) {
                return None;
            }
            uvm.routes
                .iter()
                .find(|route| route.command == command)
                .or_else(|| route_of(command))
        }
    }
}

/// R615+/R620+ `UVM_UNREGISTER_CHANNEL_PARAMS` (`{ hClient: u32, hChannel: u32, rmStatus: u32 }`, 12 bytes, `gpuUuid` removed).
pub const UVM_UNREGISTER_CHANNEL_ROUTE_615: Route =
    route(0x1c, "UVM_UNREGISTER_CHANNEL", 0x0c, 0x08, true, false);

/// R615+/R620+ `UVM_FREE_PARAMS` (`{ base: u64, rmStatus: u32 }`, 16 bytes, `length` removed).
pub const UVM_FREE_ROUTE_615: Route = route(0x22, "UVM_FREE", 0x10, 0x08, true, false);

/// [`route_in`] for the interface the driver presents.
pub fn route_active(command: u32) -> Option<&'static Route> {
    route_in(crate::rmapi::abi::current(), command)
}

/// [`route_active`] with per-file R615+/R620+ layout selection latched at open (#849).
pub fn route_for_file(r615_uvm_free: bool, command: u32) -> Option<&'static Route> {
    let abi = crate::rmapi::abi::current();
    if abi == crate::rmapi::abi::Abi::R580 && r615_uvm_free {
        match command {
            UVM_FREE => return Some(&UVM_FREE_ROUTE_615),
            UVM_UNREGISTER_CHANNEL => return Some(&UVM_UNREGISTER_CHANNEL_ROUTE_615),
            _ => {}
        }
    }
    route_in(abi, command)
}

/// The commands with which a program gives up what it holds: mappings, channels, GPUs, range groups. They go on
/// while the file still owes a PTE removal or a GPU TLB invalidate; everything else, a new command too, is refused
/// as stock does after a fatal error (stock divergence SD-92). Commands that map, that give an address or page a
/// new meaning or that tell the program its memory is ready must stay out of this list.
pub fn is_teardown(command: u32) -> bool {
    matches!(
        command,
        UVM_FREE
            | UVM_UNMAP_EXTERNAL
            | UVM_UNREGISTER_CHANNEL
            | UVM_UNREGISTER_GPU_VASPACE
            | UVM_UNREGISTER_GPU
            | UVM_DISABLE_PEER_ACCESS
            | UVM_DESTROY_RANGE_GROUP
            | UVM_CLEAN_UP_ZOMBIE_RESOURCES
    )
}

/// Linux error numbers the module returns from the system call itself.
pub mod errno {
    pub const ENOSYS: i32 = 38;
    pub const EBADFD: i32 = 77;
    pub const EINVAL: i32 = 22;
    pub const EOPNOTSUPP: i32 = 95;
}

pub fn get32(block: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(block[offset..offset + 4].try_into().unwrap())
}

pub fn get64(block: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(block[offset..offset + 8].try_into().unwrap())
}

pub fn put32(block: &mut [u8], offset: usize, value: u32) {
    block[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn put64(block: &mut [u8], offset: usize, value: u64) {
    block[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub fn uuid(block: &[u8], offset: usize) -> [u8; 16] {
    block[offset..offset + 16].try_into().unwrap()
}

/// `UvmGpuMappingAttributes` as the handlers read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingAttributes {
    pub gpu_uuid: [u8; 16],
    pub mapping_type: u32,
    pub caching_type: u32,
    pub format_type: u32,
    pub element_bits: u32,
    pub compression_type: u32,
}

impl MappingAttributes {
    pub fn read(block: &[u8], offset: usize) -> Self {
        Self {
            gpu_uuid: uuid(block, offset),
            mapping_type: get32(block, offset + 0x10),
            caching_type: get32(block, offset + 0x14),
            format_type: get32(block, offset + 0x18),
            element_bits: get32(block, offset + 0x1c),
            compression_type: get32(block, offset + 0x20),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uvm_tools_device_ioctls_do_not_require_va_space() {
        // Matches stock uvm_tools.c:675-681 (UVM_ROUTE_CMD_STACK_NO_INIT_CHECK).
        for cmd in [
            UVM_TOOLS_INIT_EVENT_TRACKER,
            UVM_TOOLS_SET_NOTIFICATION_THRESHOLD,
            UVM_TOOLS_EVENT_QUEUE_ENABLE_EVENTS,
            UVM_TOOLS_EVENT_QUEUE_DISABLE_EVENTS,
            UVM_TOOLS_ENABLE_COUNTERS,
            UVM_TOOLS_DISABLE_COUNTERS,
            UVM_TOOLS_INIT_EVENT_TRACKER_V2,
        ] {
            let r = route_of(cmd).expect("tools route must exist");
            assert!(
                !r.needs_va_space,
                "{} must not require UVM_INITIALIZE",
                r.name
            );
        }

        // Main-device tools ioctls in uvm.c remain VA-space-bound (UVM_ROUTE_CMD_STACK_INIT_CHECK).
        for cmd in [
            UVM_TOOLS_READ_PROCESS_MEMORY,
            UVM_TOOLS_WRITE_PROCESS_MEMORY,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE,
            UVM_TOOLS_FLUSH_EVENTS,
            UVM_TOOLS_GET_PROCESSOR_UUID_TABLE_V2,
        ] {
            let r = route_of(cmd).expect("main-device tools route must exist");
            assert!(r.needs_va_space, "{} must require UVM_INITIALIZE", r.name);
        }
    }

    #[test]
    fn the_580_dispatcher_routes_what_uvm_c_routes() {
        // uvm.c uvm_ioctl: the 45 UVM_ROUTE_CMD_* entries; the tools node's commands are served on this file.
        for route in ROUTES.iter() {
            assert_eq!(route_580(route.command), Some(route), "{}", route.name);
        }
        for command in TOOLS_NODE_COMMANDS {
            assert!(route_580(command).is_some(), "{command:#x}");
        }
        // Everything else in uvm_ioctl.h reaches uvm_test_ioctl -> -ENOSYS (no builtin tests).
        let legacy: [u32; 21] = [
            UVM_RESERVE_VA,
            UVM_RELEASE_VA,
            UVM_REGION_COMMIT,
            UVM_REGION_DECOMMIT,
            UVM_REGION_SET_STREAM,
            UVM_SET_STREAM_RUNNING,
            UVM_SET_STREAM_STOPPED,
            UVM_RUN_TEST,
            UVM_ADD_SESSION,
            UVM_REMOVE_SESSION,
            UVM_ENABLE_COUNTERS,
            UVM_MAP_COUNTER,
            UVM_CREATE_EVENT_QUEUE,
            UVM_REMOVE_EVENT_QUEUE,
            UVM_MAP_EVENT_QUEUE,
            UVM_EVENT_CTRL,
            UVM_REGISTER_MPS_SERVER,
            UVM_REGISTER_MPS_CLIENT,
            UVM_GET_GPU_UUID_TABLE,
            UVM_MEM_MAP,
            UVM_IS_8_SUPPORTED,
        ];
        for command in legacy {
            assert!(
                route_of(command).is_some(),
                "{command:#x} stays in the header inventory"
            );
            assert_eq!(route_580(command), None, "{command:#x}");
        }
        assert_eq!(
            ROUTES.len() + TOOLS_NODE_COMMANDS.len() + legacy.len(),
            ROUTES.len() + EXT_ROUTES.len()
        );
        assert_eq!(
            route_in(crate::rmapi::abi::Abi::R580, UVM_IS_8_SUPPORTED),
            None
        );
    }
}
