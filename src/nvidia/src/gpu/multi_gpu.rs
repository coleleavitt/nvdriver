//! Multi-GPU P2P topology, NVLink/NVSwitch/C2C fabric routing, and
//! `UvmGpuP2PCapsParams` builder for NVIDIA 580.178.04 (Maxwell–Blackwell);
//! the 620.73.04 atomics field is zero-filled under `cfg(nv_rs_uvm_abi_620)`.
//!
//! Matches `NV0000_MAX_GPUS = 32`, `UVM_LINK_TYPE`, and `UvmGpuP2PCapsParams`
//! verified against `/usr/src/nvidia-srv-580.178.04/common/inc/nv_uvm_types.h`.
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::nvlink::{NvlinkProfile, NvlinkVersion};
use crate::uvm::interface_abi::{UvmGpuP2PCapsParams, UvmLinkType};
use nv_rs_abi::NvStatus;

pub const MAX_GPUS: usize = 32;
pub const MAX_PEER_IDS: usize = 8;
pub const INVALID_PEER_ID: u32 = u32::MAX;

/// Physical interconnect between two GPUs in a multi-GPU system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerLink {
    pub link_type: UvmLinkType,
    pub peer_id_a_to_b: u32,
    pub peer_id_b_to_a: u32,
    pub egm_peer_id_a_to_b: u32,
    pub egm_peer_id_b_to_a: u32,
    pub optimal_write_ce_a: u32,
    pub optimal_write_ce_b: u32,
    pub total_line_rate_mbps: u32,
    pub bar1_dma_addr: [u64; 2],
    pub bar1_dma_size: [u64; 2],
}

impl PeerLink {
    pub const fn none() -> Self {
        Self {
            link_type: UvmLinkType::None,
            peer_id_a_to_b: INVALID_PEER_ID,
            peer_id_b_to_a: INVALID_PEER_ID,
            egm_peer_id_a_to_b: INVALID_PEER_ID,
            egm_peer_id_b_to_a: INVALID_PEER_ID,
            optimal_write_ce_a: 0,
            optimal_write_ce_b: 0,
            total_line_rate_mbps: 0,
            bar1_dma_addr: [0; 2],
            bar1_dma_size: [0; 2],
        }
    }

    /// Encodes this peer link into the exact 580.178.04 `UvmGpuP2PCapsParams` struct.
    pub const fn to_uvm_p2p_caps(&self) -> UvmGpuP2PCapsParams {
        UvmGpuP2PCapsParams {
            peer_ids: [self.peer_id_a_to_b, self.peer_id_b_to_a],
            egm_peer_ids: [self.egm_peer_id_a_to_b, self.egm_peer_id_b_to_a],
            p2p_link: self.link_type as u32,
            optimal_nvlink_write_ces: [self.optimal_write_ce_a, self.optimal_write_ce_b],
            total_link_line_rate_mbps: self.total_line_rate_mbps,
            bar1_dma_address: self.bar1_dma_addr,
            bar1_dma_size: self.bar1_dma_size,
            #[cfg(nv_rs_uvm_abi_620)]
            bar1_pcie_atomics: [0; 2],
        }
    }
}

/// Maps an architecture's NVLink generation to `UvmLinkType`.
pub const fn arch_nvlink_uvm_type(family: ArchFamily) -> UvmLinkType {
    nvlink_uvm_type(NvlinkProfile::for_family(family).version)
}

/// Map a reviewed link protocol independently of the GPU generation.
pub const fn nvlink_uvm_type(version: NvlinkVersion) -> UvmLinkType {
    match version {
        NvlinkVersion::V1_0 => UvmLinkType::NvLink1,
        NvlinkVersion::V2_0 | NvlinkVersion::V2_2 => UvmLinkType::NvLink2,
        NvlinkVersion::V3_0 | NvlinkVersion::V3_1 => UvmLinkType::NvLink3,
        NvlinkVersion::V4_0 => UvmLinkType::NvLink4,
        NvlinkVersion::V5_0 => UvmLinkType::NvLink5,
        NvlinkVersion::None => UvmLinkType::Pcie,
    }
}

/// Computes unidirectional NVLink line rate in MB/s for `active_links` on `family`.
pub const fn nvlink_line_rate_mbps(family: ArchFamily, active_links: u32) -> u32 {
    nvlink_protocol_line_rate_mbps(NvlinkProfile::for_family(family).version, active_links)
}

/// Nominal rate for a reviewed protocol; not a measured link speed.
pub const fn nvlink_protocol_line_rate_mbps(version: NvlinkVersion, active_links: u32) -> u32 {
    let per_link_mbps: u32 = match version {
        NvlinkVersion::V1_0 => 20_000, // Pascal NVLink 1.0: 20 GB/s
        NvlinkVersion::V2_0 | NvlinkVersion::V2_2 => 25_000, // Volta/Turing NVLink 2.0/2.2: 25 GB/s
        NvlinkVersion::V3_0 | NvlinkVersion::V3_1 => 25_000, // Ampere NVLink 3.0: 25 GB/s
        NvlinkVersion::V4_0 => 25_000, // Hopper NVLink 4.0: 25 GB/s
        NvlinkVersion::V5_0 => 50_000, // Blackwell NVLink 5.0: 50 GB/s
        NvlinkVersion::None => 0,
    };
    per_link_mbps.saturating_mul(active_links)
}

// ---------------------------------------------------------------------------
// Pillar 3A: NVSwitch / Fabric Manager & IMEX (NVIDIA 580.178.04 REA parity)
// ---------------------------------------------------------------------------

/// RM class IDs for Fabric Manager & IMEX fabric memory objects.
pub const NV01_FABRIC_MANAGER_SESSION: u32 = 0x000f;
pub const NV_MEMORY_FABRIC_EXPORT_V2: u32 = 0x00f8;
pub const NV_MEMORY_FABRIC_IMPORTED_REF: u32 = 0x00f9;
pub const NV_MEMORY_FABRIC: u32 = 0x00fa;
pub const NV_MEMORY_FABRIC_IMPORT_V2: u32 = 0x00fb;
pub const NV_MEMORY_MULTICAST_FABRIC: u32 = 0x00fd;

/// RM control command IDs verified against `nv-kernel.o_binary` `.rodata` tables.
pub const NV0000_CTRL_CMD_SYSTEM_GET_FABRIC_STATUS: u32 = 0x0000_0136;
pub const NV000F_CTRL_CMD_FM_SESSION_SET_FM_STATE: u32 = 0x000f_0101;
pub const NV000F_CTRL_CMD_FM_SESSION_CLEAR_FM_STATE: u32 = 0x000f_0102;
pub const NV00F8_CTRL_CMD_DESCRIBE: u32 = 0x00f8_0101;
pub const NV00F9_CTRL_CMD_GET_INFO: u32 = 0x00f9_0101;
pub const NV00FB_CTRL_CMD_VALIDATE: u32 = 0x00fb_0101;
pub const NV00FD_CTRL_CMD_GET_INFO: u32 = 0x00fd_0101;
pub const NV00FD_CTRL_CMD_ATTACH_MEM: u32 = 0x00fd_0102;
pub const NV00FD_CTRL_CMD_DETACH_MEM: u32 = 0x00fd_0103;
pub const NV00FD_CTRL_CMD_ATTACH_GPU: u32 = 0x00fd_0104;
pub const NV00FD_CTRL_CMD_REGISTER_EVENT: u32 = 0x00fd_0105;
pub const NV00FD_CTRL_CMD_ATTACH_REMOTE_GPU: u32 = 0x00fd_0106;
pub const NV00FD_CTRL_CMD_SET_FAILURE: u32 = 0x00fd_0107;

/// Valid fabric memory page sizes enforced by `_nv044168rm` (`NV00FB_CTRL_CMD_VALIDATE`).
pub const FABRIC_PAGE_SIZE_2M: u64 = 0x0020_0000;
pub const FABRIC_PAGE_SIZE_512M: u64 = 0x2000_0000;
pub const FABRIC_PAGE_SIZE_256G: u64 = 0x40_0000_0000;

/// Maximum PFNs per `NV00FB_CTRL_CMD_VALIDATE` batch (`< 0x201` in `_nv044168rm`).
pub const FABRIC_VALIDATE_MAX_PFNS: usize = 512;
/// Exact `NV00FB_CTRL_CMD_VALIDATE` parameter block size (`0x858` = 2136 bytes).
pub const NV00FB_VALIDATE_PARAMS_BYTES: usize = 0x858;
/// Exact `NV00FD_CTRL_CMD_GET_INFO` parameter block size (`0x20` = 32 bytes).
pub const NV00FD_GET_INFO_PARAMS_BYTES: usize = 0x20;
/// Exact `NV00F8_CTRL_CMD_DESCRIBE` / `NV00F9_CTRL_CMD_GET_INFO` block size (`0x20` = 32 bytes).
pub const NV00F8_DESCRIBE_PARAMS_BYTES: usize = 0x20;

/// `NV0000_CTRL_CMD_SYSTEM_GET_FABRIC_STATUS` (`0x00000136`, `_nv019698rm`) status codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FabricStatus {
    Skipped = 1,
    Uninitialized = 2,
    InProgress = 3,
    Completed = 4,
}

/// Fabric Manager state mirroring `OBJSYS` (`_nv029075rm`) bytes `+0x6c..=+0x6e`:
/// - `+0x6c`: `fabric_manager_required`
/// - `+0x6d`: `fabric_manager_init_done` (toggled by `_nv028854rm` / `_nv028853rm`)
/// - `+0x6e`: `fabric_manager_in_progress`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FabricManagerState {
    pub required: bool,
    pub init_done: bool,
    pub in_progress: bool,
}

impl FabricManagerState {
    /// Exact `_nv019698rm` (`0x6205540`) algorithm.
    pub const fn query_status(&self) -> FabricStatus {
        if !self.required {
            return FabricStatus::Skipped;
        }
        if self.init_done {
            return FabricStatus::Completed;
        }
        if self.in_progress {
            FabricStatus::InProgress
        } else {
            FabricStatus::Uninitialized
        }
    }

    /// Exact `_nv028854rm` (`NV000F_CTRL_CMD_FM_SESSION_SET_FM_STATE`, `0x000f0101`).
    pub fn set_fm_state(&mut self) -> NvStatus {
        if !self.init_done {
            self.init_done = true;
        }
        NvStatus::OK
    }

    /// Exact `_nv028853rm` (`NV000F_CTRL_CMD_FM_SESSION_CLEAR_FM_STATE`, `0x000f0102`).
    pub fn clear_fm_state(&mut self) -> NvStatus {
        if self.init_done {
            self.init_done = false;
        }
        NvStatus::OK
    }
}

/// Per-GPU fabric probe state (`RmGpuFabricProbe`, `gpu+0x5438 |= 0x8000_0000` in `_nv030844rm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FabricProbeInfo {
    pub probe_regkey_flags: u32,
    pub probe_completed: bool,
    pub fabric_base_addr: u64,
    pub fla_base: u64,
    pub fla_size: u64,
    pub clique_id: u32,
    pub node_id: u16,
    pub cluster_uuid: [u8; 16],
    pub multicast_fla_base: u64,
    pub multicast_fla_size: u64,
}

impl FabricProbeInfo {
    /// Applies the `RmGpuFabricProbe` registry override bit (`| 0x8000_0000`) from `_nv030844rm`.
    pub fn apply_probe_regkey(&mut self, reg_val: u32) {
        self.probe_regkey_flags = reg_val | 0x8000_0000;
    }

    pub const fn fla_contains(&self, addr: u64) -> bool {
        if !self.probe_completed || self.fla_size == 0 {
            return false;
        }
        match self.fla_base.checked_add(self.fla_size) {
            Some(end) => addr >= self.fla_base && addr < end,
            None => false,
        }
    }
}

/// Exact `_nv019699rm` (`0x6201010`) IMEX/system feature bitmask calculation.
///
/// - `objsys_present == false` -> `NV_ERR_INVALID_STATE` (`0x40`)
/// - `api_lock_held == false` -> `NV_ERR_INVALID_LOCK_STATE` (`0x2f`)
/// - `imex_supported && imex_channel_count > 0` -> `0x9` (`0x1 | 0x8`), else `0x1`
/// - `sys_flag_7e` (`OBJSYS+0x7e != 0`) -> `|= 0x10`
pub const fn query_imex_system_features(
    objsys_present: bool,
    api_lock_held: bool,
    imex_supported: bool,
    imex_channel_count: i32,
    sys_flag_7e: bool,
) -> Result<u32, NvStatus> {
    if !objsys_present {
        return Err(NvStatus(0x40));
    }
    if !api_lock_held {
        return Err(NvStatus(0x2f));
    }
    let mut flags: u32 = if imex_supported && imex_channel_count != 0 {
        0x9
    } else {
        0x1
    };
    if sys_flag_7e {
        flags |= 0x10;
    }
    Ok(flags)
}

/// Per-RM-client IMEX channel binding matching `_nv019601rm` (`0x62065b0`, `client+0x258`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImexClientChannel {
    pub bound_channel: i32,
}

impl ImexClientChannel {
    pub const UNBOUND: i32 = -1;

    pub const fn new() -> Self {
        Self {
            bound_channel: Self::UNBOUND,
        }
    }

    /// Exact `_nv019601rm` (`0x62065b0`) client channel subscribe state machine:
    /// - `!imex_supported || imex_channel_count == 0` -> `NV_ERR_NOT_SUPPORTED` (`0x56`)
    /// - `resolved_channel < 0` (from `os_imex_channel_get(fd)`) -> `NV_ERR_INSUFFICIENT_PERMISSIONS` (`0x1b`)
    /// - `bound_channel == resolved_channel` -> `Ok(resolved_channel)` (idempotent)
    /// - `bound_channel == -1` -> binds and returns `Ok(resolved_channel)`
    /// - otherwise -> `NV_ERR_STATE_IN_USE` (`0x63`)
    pub fn bind(
        &mut self,
        imex_supported: bool,
        imex_channel_count: i32,
        resolved_channel: i32,
    ) -> Result<i32, NvStatus> {
        if !imex_supported || imex_channel_count == 0 {
            return Err(NvStatus(0x56));
        }
        if resolved_channel < 0 {
            return Err(NvStatus(0x1b));
        }
        if self.bound_channel == resolved_channel {
            return Ok(self.bound_channel);
        }
        if self.bound_channel == Self::UNBOUND {
            self.bound_channel = resolved_channel;
            return Ok(resolved_channel);
        }
        Err(NvStatus(0x63))
    }
}

impl Default for ImexClientChannel {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact `NV00F8_CTRL_CMD_DESCRIBE` (`_nv044159rm`) / `NV00F9_CTRL_CMD_GET_INFO` (`_nv044175rm`)
/// 32-byte fabric memory descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FabricMemoryDescribe {
    pub size: u64,
    pub page_size: u64,
    pub alloc_flags: u32,
    pub page_attr: u64,
}

impl FabricMemoryDescribe {
    pub fn encode(&self, out: &mut [u8]) -> NvStatus {
        if out.len() < NV00F8_DESCRIBE_PARAMS_BYTES {
            return NvStatus(0x3a);
        }
        for b in out[..NV00F8_DESCRIBE_PARAMS_BYTES].iter_mut() {
            *b = core::hint::black_box(0);
        }
        out[0x00..0x08].copy_from_slice(&self.size.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&self.page_size.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.alloc_flags.to_le_bytes());
        out[0x14..0x1c].copy_from_slice(&self.page_attr.to_le_bytes());
        NvStatus::OK
    }
}

/// Exported fabric memory token entry (`NV_MEMORY_FABRIC` / `NV_MEMORY_FABRIC_EXPORT_V2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FabricExportEntry {
    pub active: bool,
    pub uuid: [u8; 16],
    pub imex_channel: i32,
    pub node_id: u16,
    pub clique_id: u32,
    pub fla_base: u64,
    pub size: u64,
    pub page_size: u64,
    pub ref_count: u32,
}

impl FabricExportEntry {
    pub const fn empty() -> Self {
        Self {
            active: false,
            uuid: [0; 16],
            imex_channel: ImexClientChannel::UNBOUND,
            node_id: 0,
            clique_id: 0,
            fla_base: 0,
            size: 0,
            page_size: 0,
            ref_count: 0,
        }
    }
}

pub const MAX_FABRIC_EXPORTS: usize = 16;

/// Fixed-size export UUID/token lifecycle table for IMEX cross-node memory sharing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FabricExportTable {
    pub entries: [FabricExportEntry; MAX_FABRIC_EXPORTS],
}

impl FabricExportTable {
    pub const fn new() -> Self {
        Self {
            entries: [FabricExportEntry::empty(); MAX_FABRIC_EXPORTS],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_memory(
        &mut self,
        uuid: [u8; 16],
        imex_channel: i32,
        node_id: u16,
        clique_id: u32,
        fla_base: u64,
        size: u64,
        page_size: u64,
    ) -> NvStatus {
        if !is_valid_fabric_page_size(page_size) || size == 0 || (size & (page_size - 1)) != 0 {
            return NvStatus(0x1f);
        }
        if imex_channel < 0 {
            return NvStatus(0x1b);
        }
        for slot in self.entries.iter() {
            if slot.active && slot.uuid == uuid {
                return NvStatus(0x63); // NV_ERR_STATE_IN_USE
            }
        }
        for slot in self.entries.iter_mut() {
            if !slot.active {
                *slot = FabricExportEntry {
                    active: true,
                    uuid,
                    imex_channel,
                    node_id,
                    clique_id,
                    fla_base,
                    size,
                    page_size,
                    ref_count: 1,
                };
                return NvStatus::OK;
            }
        }
        NvStatus(0x1a) // NV_ERR_INSUFFICIENT_RESOURCES
    }

    pub fn import_ref(
        &mut self,
        uuid: &[u8; 16],
        caller_imex_channel: i32,
    ) -> Result<FabricExportEntry, NvStatus> {
        for slot in self.entries.iter_mut() {
            if slot.active && &slot.uuid == uuid {
                if slot.imex_channel != caller_imex_channel {
                    return Err(NvStatus(0x1b)); // NV_ERR_INSUFFICIENT_PERMISSIONS
                }
                slot.ref_count = slot.ref_count.saturating_add(1);
                return Ok(*slot);
            }
        }
        Err(NvStatus(0x57)) // NV_ERR_OBJECT_NOT_FOUND
    }

    pub fn release_ref(&mut self, uuid: &[u8; 16]) -> NvStatus {
        for slot in self.entries.iter_mut() {
            if slot.active && &slot.uuid == uuid {
                if slot.ref_count <= 1 {
                    *slot = FabricExportEntry::empty();
                } else {
                    slot.ref_count -= 1;
                }
                return NvStatus::OK;
            }
        }
        NvStatus(0x57)
    }
}

impl Default for FabricExportTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Checks whether `page_size` is one of the three exact fabric page sizes accepted by
/// `_nv044168rm` (`NV00FB_CTRL_CMD_VALIDATE`): 2 MiB, 512 MiB, or 256 GiB.
pub const fn is_valid_fabric_page_size(page_size: u64) -> bool {
    page_size == FABRIC_PAGE_SIZE_2M
        || page_size == FABRIC_PAGE_SIZE_512M
        || page_size == FABRIC_PAGE_SIZE_256G
}

/// Stateful validator for `NV_MEMORY_FABRIC_IMPORT_V2` (`0x00fb` / `NV00FB_CTRL_CMD_VALIDATE`
/// `0x00fb0101`), matching `_nv044168rm` (`0x61cf900`) bit-for-bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FabricImportV2State {
    pub imported_pfn_count: u64,
    pub total_pfn_count: u64,
    pub page_size: u64,
    pub size: u64,
    pub mem_attr: u32,
    pub done: bool,
    pub aborted: bool,
    pub last_decoded_phys_addr: u64,
}

impl FabricImportV2State {
    pub const fn new() -> Self {
        Self {
            imported_pfn_count: 0,
            total_pfn_count: 0,
            page_size: 0,
            size: 0,
            mem_attr: 0,
            done: false,
            aborted: false,
            last_decoded_phys_addr: 0,
        }
    }

    /// Exact `_nv044168rm` (`NV00FB_CTRL_CMD_VALIDATE`, 2136 bytes) validation & state transition.
    ///
    /// Parameter layout (`0x858` bytes):
    /// - `+0x08`: `page_size` (u64)
    /// - `+0x10`: `size` (u64)
    /// - `+0x38`: `offset` (u64)
    /// - `+0x40`: `total_pfn_count` (u64)
    /// - `+0x48`: `pfn_array: [u32; 512]` (each decoded as `(pfn as u64) << 21`)
    /// - `+0x848`: `num_pfns` (u32, must be `<= 512`)
    /// - `+0x84c`: `mem_attr` (u32)
    /// - `+0x850`: `flags` (u32, bit 0 = abort/invalidate)
    /// - `+0x854`: `bDone` (u8 out)
    pub fn validate(&mut self, params: &mut [u8]) -> NvStatus {
        if params.len() < NV00FB_VALIDATE_PARAMS_BYTES {
            return NvStatus(0x3a);
        }
        params[0x854] = 0;

        let rd32 = |buf: &[u8], off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let rd64 = |buf: &[u8], off: usize| -> u64 {
            u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ])
        };

        let flags = rd32(params, 0x850);
        if (flags & 1) != 0 {
            self.aborted = true;
            return NvStatus::OK;
        }

        let total_pfn_count = rd64(params, 0x40);
        let num_pfns = rd32(params, 0x848) as u64;
        if total_pfn_count == 0
            || self.imported_pfn_count >= total_pfn_count
            || num_pfns > FABRIC_VALIDATE_MAX_PFNS as u64
        {
            return NvStatus(0x1f); // NV_ERR_INVALID_ARGUMENT
        }

        let offset = rd64(params, 0x38);
        match offset.checked_add(num_pfns) {
            Some(end) if end <= total_pfn_count => {}
            _ => return NvStatus(0x5b), // NV_ERR_OUT_OF_RANGE
        }

        let page_size = rd64(params, 0x08);
        let size = rd64(params, 0x10);
        if !is_valid_fabric_page_size(page_size) || size == 0 || (size & (page_size - 1)) != 0 {
            return NvStatus(0x1f); // NV_ERR_INVALID_ARGUMENT
        }

        for i in 0..(num_pfns as usize) {
            let pfn = rd32(params, 0x48 + i * 4);
            self.last_decoded_phys_addr = (pfn as u64) << 21;
        }

        self.total_pfn_count = total_pfn_count;
        self.page_size = page_size;
        self.size = size;
        self.mem_attr = rd32(params, 0x84c);
        self.imported_pfn_count = self.imported_pfn_count.saturating_add(num_pfns);
        let done = self.imported_pfn_count == total_pfn_count;
        self.done = done;
        params[0x854] = done as u8;
        NvStatus::OK
    }
}

/// Multicast fabric group (`NV_MEMORY_MULTICAST_FABRIC = 0x00fd`) matching `_nv044190rm`
/// (`NV00FD_CTRL_CMD_GET_INFO`, `0x00fd0101`) and `_nv014097rm` (`NV00FD_CTRL_CMD_SET_FAILURE`,
/// `0x00fd0107`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MulticastFabricGroup {
    pub size: u64,
    pub alignment: u64,
    pub alloc_flags: u32,
    pub num_max_gpus: u32,
    pub num_attached_gpus: u32,
    pub ready: bool,
    pub failure_status: u32,
}

impl MulticastFabricGroup {
    pub const fn new(size: u64, alignment: u64, alloc_flags: u32, num_max_gpus: u32) -> Self {
        Self {
            size,
            alignment,
            alloc_flags,
            num_max_gpus,
            num_attached_gpus: 0,
            ready: false,
            failure_status: 0,
        }
    }

    /// Exact `_nv044190rm` (`NV00FD_CTRL_CMD_GET_INFO`, 32 bytes) encoding.
    pub fn encode_info(&self, out: &mut [u8]) -> NvStatus {
        if out.len() < NV00FD_GET_INFO_PARAMS_BYTES {
            return NvStatus(0x3a);
        }
        for b in out[..NV00FD_GET_INFO_PARAMS_BYTES].iter_mut() {
            *b = core::hint::black_box(0);
        }
        out[0x00..0x08].copy_from_slice(&self.size.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&self.alignment.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.alloc_flags.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&self.num_max_gpus.to_le_bytes());
        out[0x18..0x1c].copy_from_slice(&self.num_attached_gpus.to_le_bytes());
        NvStatus::OK
    }

    pub fn attach_gpu(&mut self) -> NvStatus {
        if self.num_attached_gpus >= self.num_max_gpus {
            return NvStatus(0x1a); // NV_ERR_INSUFFICIENT_RESOURCES
        }
        self.num_attached_gpus += 1;
        if self.num_attached_gpus == self.num_max_gpus {
            self.ready = true;
        }
        NvStatus::OK
    }

    /// Exact `_nv014097rm` (`NV00FD_CTRL_CMD_SET_FAILURE`, `0x00fd0107`) validation:
    /// - `!has_fm_cap` -> `NV_ERR_INSUFFICIENT_PERMISSIONS` (`0x1b`)
    /// - `self.ready` (`flags & 1 != 0`) -> `NV_ERR_NOT_SUPPORTED` (`0x56`)
    /// - `status == 0 || status == 0x55` (`NV_ERR_NOT_READY`) -> `NV_ERR_INVALID_ARGUMENT` (`0x1f`)
    pub fn set_failure(&mut self, has_fm_cap: bool, status: u32) -> NvStatus {
        if !has_fm_cap {
            return NvStatus(0x1b);
        }
        if self.ready {
            return NvStatus(0x56);
        }
        if status == 0 || status == 0x55 {
            return NvStatus(0x1f);
        }
        self.failure_status = status;
        NvStatus::OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gv100_sxm2_and_blackwell_p2p_caps_match_580_topology() {
        assert_eq!(
            arch_nvlink_uvm_type(ArchFamily::Volta),
            UvmLinkType::NvLink2
        );
        assert_eq!(nvlink_line_rate_mbps(ArchFamily::Volta, 6), 150_000);
        assert_eq!(
            arch_nvlink_uvm_type(ArchFamily::Blackwell1),
            UvmLinkType::NvLink5
        );
        assert_eq!(nvlink_line_rate_mbps(ArchFamily::Blackwell1, 18), 900_000);

        let link = PeerLink {
            link_type: UvmLinkType::NvLink2,
            peer_id_a_to_b: 0,
            peer_id_b_to_a: 1,
            egm_peer_id_a_to_b: INVALID_PEER_ID,
            egm_peer_id_b_to_a: INVALID_PEER_ID,
            optimal_write_ce_a: 2,
            optimal_write_ce_b: 3,
            total_line_rate_mbps: 50_000,
            bar1_dma_addr: [0; 2],
            bar1_dma_size: [0; 2],
        };
        let caps = link.to_uvm_p2p_caps();
        assert_eq!(caps.peer_ids, [0, 1]);
        assert_eq!(caps.p2p_link, UvmLinkType::NvLink2 as u32);
        assert_eq!(caps.total_link_line_rate_mbps, 50_000);
    }

    #[test]
    fn fabric_manager_status_and_session_match_nv019698rm() {
        let mut fm = FabricManagerState::default();
        assert_eq!(fm.query_status(), FabricStatus::Skipped);
        fm.required = true;
        assert_eq!(fm.query_status(), FabricStatus::Uninitialized);
        fm.in_progress = true;
        assert_eq!(fm.query_status(), FabricStatus::InProgress);
        assert_eq!(fm.set_fm_state(), NvStatus::OK);
        assert_eq!(fm.query_status(), FabricStatus::Completed);
        assert_eq!(fm.clear_fm_state(), NvStatus::OK);
        assert_eq!(fm.query_status(), FabricStatus::InProgress);
    }

    #[test]
    fn imex_features_and_channel_bind_match_580_rm() {
        assert_eq!(
            query_imex_system_features(false, true, true, 1, false),
            Err(NvStatus(0x40))
        );
        assert_eq!(
            query_imex_system_features(true, false, true, 1, false),
            Err(NvStatus(0x2f))
        );
        assert_eq!(
            query_imex_system_features(true, true, false, 0, false),
            Ok(0x1)
        );
        assert_eq!(
            query_imex_system_features(true, true, true, 2048, true),
            Ok(0x19)
        );

        let mut ch = ImexClientChannel::new();
        assert_eq!(ch.bind(false, 0, 0), Err(NvStatus(0x56)));
        assert_eq!(ch.bind(true, 16, -1), Err(NvStatus(0x1b)));
        assert_eq!(ch.bind(true, 16, 7), Ok(7));
        assert_eq!(ch.bind(true, 16, 7), Ok(7));
        assert_eq!(ch.bind(true, 16, 8), Err(NvStatus(0x63)));
    }

    #[test]
    fn fabric_import_v2_and_multicast_match_580_rm() {
        let mut st = FabricImportV2State::new();
        let mut params = [0u8; NV00FB_VALIDATE_PARAMS_BYTES];
        params[0x08..0x10].copy_from_slice(&FABRIC_PAGE_SIZE_2M.to_le_bytes());
        params[0x10..0x18].copy_from_slice(&(4 * FABRIC_PAGE_SIZE_2M).to_le_bytes());
        params[0x38..0x40].copy_from_slice(&0u64.to_le_bytes());
        params[0x40..0x48].copy_from_slice(&4u64.to_le_bytes());
        params[0x48..0x4c].copy_from_slice(&0x123u32.to_le_bytes());
        params[0x4c..0x50].copy_from_slice(&0x124u32.to_le_bytes());
        params[0x848..0x84c].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(st.validate(&mut params), NvStatus::OK);
        assert_eq!(params[0x854], 0);
        assert_eq!(st.last_decoded_phys_addr, 0x124u64 << 21);

        // Second batch completes all 4 PFNs.
        params[0x38..0x40].copy_from_slice(&2u64.to_le_bytes());
        assert_eq!(st.validate(&mut params), NvStatus::OK);
        assert_eq!(params[0x854], 1);
        assert!(st.done);

        // Multicast group info & failure validation.
        let mut mc = MulticastFabricGroup::new(0x4000_0000, FABRIC_PAGE_SIZE_2M, 0x3, 2);
        assert_eq!(mc.set_failure(false, 0x40), NvStatus(0x1b));
        assert_eq!(mc.set_failure(true, 0), NvStatus(0x1f));
        assert_eq!(mc.set_failure(true, 0x55), NvStatus(0x1f));
        assert_eq!(mc.set_failure(true, 0x40), NvStatus::OK);
        assert_eq!(mc.attach_gpu(), NvStatus::OK);
        assert_eq!(mc.attach_gpu(), NvStatus::OK);
        assert_eq!(mc.set_failure(true, 0x40), NvStatus(0x56));
        let mut info = [0u8; NV00FD_GET_INFO_PARAMS_BYTES];
        assert_eq!(mc.encode_info(&mut info), NvStatus::OK);
        assert_eq!(u32::from_le_bytes(info[0x14..0x18].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(info[0x18..0x1c].try_into().unwrap()), 2);
    }

    #[test]
    fn fabric_export_uuid_lifecycle() {
        let mut tbl = FabricExportTable::new();
        let uuid = [0xab; 16];
        assert_eq!(
            tbl.export_memory(
                uuid,
                3,
                1,
                7,
                0x10_0000_0000,
                0x2000_0000,
                FABRIC_PAGE_SIZE_2M
            ),
            NvStatus::OK
        );
        assert_eq!(tbl.import_ref(&uuid, 4), Err(NvStatus(0x1b)));
        let imported = tbl.import_ref(&uuid, 3).unwrap();
        assert_eq!(imported.ref_count, 2);
        assert_eq!(tbl.release_ref(&uuid), NvStatus::OK);
        assert_eq!(tbl.release_ref(&uuid), NvStatus::OK);
        assert_eq!(tbl.release_ref(&uuid), NvStatus(0x57));
    }
}
