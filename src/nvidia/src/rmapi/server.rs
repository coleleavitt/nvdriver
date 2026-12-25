//! The resource server's handle database as the original keeps it, and the alloc, free
//! and control entry rules in front of it.
//!
//! Original path (all executed by the oracle):
//! `_nv000646rm`/`_nv000647rm` -> `_nv054201rm` (rmapiAllocWithSecInfo) -> `_nv056297rm`
//! (serverAllocResource) -> client factory or `_nv056299rm` (serverAllocResourceUnderLock);
//! `_nv000641rm` -> `_nv054234rm` -> `_nv056325rm` (serverFreeResourceTree);
//! `_nv000653rm` -> `_nv014199rm` -> `_nv015942rm` (_rmapiRmControl) -> `_nv056303rm`.
//!
//! Rules and where each one comes from are tabulated in
//! `analysis/closed-driver-580/rmapi-implementation-notes.md`. Storage is fixed-size: when a
//! table is full the request fails with INSUFFICIENT_RESOURCES, where the original would
//! only fail on memory exhaustion.
use crate::resources::{self, ResourceDescriptor};
use crate::rmapi::abi;
use crate::rmapi::client::{self, ShareList, SharePolicy, SystemView, UserWrites};
use crate::rmapi::control_access::PrivLevel;
use crate::rmapi::control_table::ControlMethod;
use crate::rmapi::ctrl_ext10;
use crate::rmapi::ctrl_ext3;
use crate::rmapi::ctrl_ext4;
use crate::rmapi::slab::{DefaultAlloc, DynVec, HandleIndex, RmAlloc, Slab};
use crate::rmapi::{escape, r620_translate, status};
use nv_rs_abi::NvStatus;

/// `_nv054244rm` passes this base to `_nv056365rm` (serverSetClientHandleBase).
pub const CLIENT_HANDLE_BASE: u32 = 0xc1d0_0000;
pub const CLIENT_INDEX_MASK: u32 = 0x000f_ffff;
pub const CLIENT_BUCKET_MASK: u32 = 0x3ff;
pub const CLIENT_BUCKET_COUNT: u32 = 0x400;
/// Generated resource handles: RsClient+0xa0 (start) and +0xa4 (count).
pub const RESOURCE_HANDLE_BASE: u32 = 0xcaf0_0000;
pub const RESOURCE_HANDLE_COUNT: u32 = 0x0008_0000;
/// Range a caller may not choose handles from: RsClient+0xa8..=+0xb0, set by the RmClient
/// constructor `_nv054356rm` through `_nv019566rm(client, 0xc9f00000, 0x80000)`.
pub const RESTRICTED_FIRST: u32 = 0xc9f0_0000;
pub const RESTRICTED_LAST: u32 = 0xc9f7_ffff;
/// Reserved range of internal client handles used by the driver outside the user handle
/// allocator (`INTERNAL_CLIENT_MODESET_VRAM`, `INTERNAL_CLIENT_GOLDEN`, `INTERNAL_CLIENT_HMM_VRAM`, and future internal
/// clients). Non-kernel callers may never allocate or collide with any handle in this range.
pub const INTERNAL_CLIENT_FIRST: u32 = 0xc1e0_f000;
pub const INTERNAL_CLIENT_LAST: u32 = 0xc1e0_ffff;
/// Client handles the driver uses outside this server: the GSP-RM golden-context client
/// (`ga10x_objects`), the owner of the modeset scanout records and the owner of the HMM device-page roots
/// (`rmapi_node`).
pub const INTERNAL_CLIENT_GOLDEN: u32 = 0xc1e0_f001;
pub const INTERNAL_CLIENT_MODESET_VRAM: u32 = 0xc1e0_f000;
pub const INTERNAL_CLIENT_HMM_VRAM: u32 = 0xc1e0_f002;

/// Returns `true` if `handle` falls in the driver's reserved internal client range (including
/// the legacy `0xc1d0_f000` modeset handle).
pub const fn is_reserved_internal_client(handle: u32) -> bool {
    (handle >= INTERNAL_CLIENT_FIRST && handle <= INTERNAL_CLIENT_LAST) || handle == 0xc1d0_f000
}
/// NVOC class id of RmClientResource, the class of every client's root object.
pub const CLIENT_CLASS_ID: u32 = 0x37a701;
/// NVOC `classId(GpuResource)`: an object whose class has it among its ancestors (the cast table) takes
/// `gpuresShareCallback_IMPL` (gpu_resource.c).
const GPU_RESOURCE_CLASS_ID: u32 = 0x5d5d9f;
/// The client was created with no OS security token (`RmClient::pSecurityToken == NULL`): kernel clients, and any
/// client whose creator's effective uid is not known.
pub const NO_EUID: u32 = u32::MAX;
pub const ROOT_CLASS: u32 = escape::ROOT_CLIENT_CLASS;

/// Maximum recursion depth of `update_pending` and parent-walk cap of `is_in_subtree`.
pub const MAX_WALK_DEPTH: u8 = 16;

/// Maximum allowed resource nesting depth below a client root (#1953).
///
/// Across every compiled-in RM resource table (580 `resources::RESOURCES` and the 615/620/621
/// profile tables), the non-`any_parent` parent->child hierarchy is acyclic with maximum depth 4
/// below the client root (`0x37a701 -> 0xe0ac20 -> 0x2b5b80 -> 0x5d8d70 -> 0x8c1ce`), and
/// `gpu.rs::depends_on` has maximum acyclic chain length 5 (`VASPACE -> virtual Memory ->
/// ContextDma -> Channel -> PhysicalChannel -> Engine`). Only the five `any_parent: true` classes
/// (`0x02` `NV01_CONTEXT_DMA` and `0x05`/`0x78`/`0x79`/`0x7e` `NV01_EVENT*`) could otherwise nest past
/// [`MAX_WALK_DEPTH`]. Enforcing `MAX_RESOURCE_DEPTH = 8` on every resource insertion leaves
/// 4 extra levels of `any_parent` headroom under the deepest real class and 8 levels of
/// `depends_on` headroom below [`MAX_WALK_DEPTH`], guaranteeing allocation-free `update_pending`
/// never omits a descendant and always destroys descendants before ancestors.
pub const MAX_RESOURCE_DEPTH: u8 = 8;

const CLASS_PRIVILEGED: u32 = 0x200;
const CLASS_KERNEL_PRIVILEGED: u32 = 0x400;
const CLASS_INTERNAL_ONLY: u32 = 0x80;
const ALLOC_FLAG_SERIALIZED: u32 = 1;
const CONTROL_FLAGS_REJECTED: u32 = 3;
pub const CONTROL_FLAG_SERIALIZED: u32 = 4;

/// Owner tag for in-kernel RM API callers (`rm_kernel_rmapi_op` / `nvidia-modeset`).
pub const KERNEL_MODESET_OWNER: u64 = 0x4d4f_4445_5345_5400;

/// Who issued the request: the file it came through (the original compares the client's
/// `nv_file_private_t` with the caller's) and whether the caller is an administrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caller {
    pub owner: u64,
    /// Calling process id (`os_get_current_process`), recorded on client creation for
    /// ChID isolation; 0 falls back to `owner`.
    pub pid: u32,
    pub admin: bool,
    /// Bit n: the calling process holds the device node with minor number n open
    /// (`nv_is_gpu_accessible` of the open layer walks the process's descriptors).
    pub gpu_access: u32,
    /// The request is the kernel-built allocation of `NV_ESC_RM_ALLOC_MEMORY` (class 0x71
    /// with a pinned page array), which user callers cannot issue themselves.
    pub pinned: bool,
}

impl Caller {
    /// True when the request originates from an in-kernel RM client (`RS_PRIV_LEVEL_KERNEL`).
    pub const fn is_kernel(&self) -> bool {
        self.owner == KERNEL_MODESET_OWNER
    }

    /// The privilege level the control prologue checks the caller at (`API_SECURITY_INFO.privLevel`).
    pub const fn priv_level(&self) -> PrivLevel {
        if self.is_kernel() {
            PrivLevel::Kernel
        } else {
            PrivLevel::of_user(self.admin)
        }
    }
}

/// One object as class code sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectRef {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub class: u32,
    pub internal_class: u32,
}

/// What a constructor may ask about the request beyond its own object.
pub struct Scope<'a> {
    pub caller: &'a Caller,
    /// The file that owns a client handle; `None` when no such client exists.
    pub owner_of: &'a dyn Fn(u32) -> Option<u64>,
    /// The ChID isolation id of a client handle (its creation `pid` when non-zero, else
    /// its owning file); `None` when no such client exists.
    pub isolation_of: &'a dyn Fn(u32) -> Option<u64>,
    /// An allocation the constructor makes itself through the internal RM API, as the
    /// original's constructors do (a channel group's graphics context objects, a
    /// channel's physical channel): a child of `parent` (an object of the same client) of
    /// class `class`, with a generated handle, which is returned. The resource exists once
    /// the constructor has succeeded; a failing constructor leaves only the handle
    /// counter advanced. `None` when no handle or no room is left.
    pub internal: &'a dyn Fn(u32, u32) -> Option<u32>,
}

/// Internal allocations one constructor can make (up to 6 for a device-parented channel
/// that creates its own RM-allocated TSG, 0x93, 0x90, 2 legacy shares, and 0xc572).
pub const INTERNAL_PER_REQUEST: usize = 8;

/// Class-specific behaviour behind the resource server. A constructor runs after every
/// server check has passed and the handle has been assigned.
pub trait Objects {
    fn construct(
        &mut self,
        object: &ObjectRef,
        descriptor: &'static ResourceDescriptor,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus;
    fn destruct(&mut self, object: &ObjectRef);
    fn control(
        &mut self,
        object: &ObjectRef,
        method: &ControlMethod,
        params: &mut [u8],
    ) -> NvStatus;
    /// Whether `candidate` has registered itself as a dependant of `object`
    /// (`refAddDependant`). Queried during `clientUpdatePendingFreeList` to enumerate
    /// live dependants in `(internal_class, handle)` order. This is a read-only
    /// predicate; callers may skip candidates that cannot be selected.
    fn depends_on(&self, _candidate: &ObjectRef, _object: &ObjectRef) -> bool {
        false
    }
    /// Fast pre-check before scanning every client resource in `next_dependant`.
    /// Returning `false` promises `depends_on(candidate, object)` is `false` for all
    /// live candidates.
    fn may_have_dependants(&self, _object: &ObjectRef) -> bool {
        true
    }
    /// An internal resource handle that `object`'s destructor frees via a nested
    /// `pRmApi->Free` (e.g., a channel's RM-allocated 0xa06c group, or a group's
    /// 0x90 KernelGraphicsContext when invalidated).
    fn nested_free(&self, _object: &ObjectRef) -> Option<u32> {
        None
    }
    /// A command of the client object that reads other objects of the client (0xd01).
    fn client_control(&mut self, _client: u32, _cmd: u32, _params: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// After a constructor failed: whether `child`, an internal child it was granted, still exists. Stock allocates
    /// internal children through `pRmApi->Alloc`, so they are RM objects of their own, and one under an object that
    /// outlives the failed constructor stays (the SYNC and ASYNC shares `kchangrpapiSetLegacyMode` adds to an
    /// existing channel group, which stays in legacy mode whatever happens to the channel afterwards).
    fn keeps_internal_child(&self, _child: &ObjectRef) -> bool {
        false
    }
    /// The effective uid of the calling process (`os_get_euid`), [`NO_EUID`] when not known.
    fn caller_euid(&self) -> u32 {
        NO_EUID
    }
}

/// No class other than the client is available: constructors and controls answer
/// NOT_SUPPORTED. This is the production table of the first slice.
pub struct NoObjects;
impl Objects for NoObjects {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// NVOS21/NVOS64 fields the server reads and writes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alloc {
    pub root: u32,
    pub parent: u32,
    pub new: u32,
    pub class: u32,
    pub flags: u32,
}

/// NVOS54 fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub client: u32,
    pub object: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params_size: u32,
    pub pointer_nonnull: bool,
}

/// What the adapter does before it calls [`Server::control`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlPlan {
    /// Finished without touching the parameter block.
    Done(NvStatus),
    /// Copy this many bytes of the parameter block in, call `control`, copy them back.
    Copy(usize),
}

/// Classes whose NVOC `resCanCopy` method is `NV_FALSE` (`g_mig_{config,monitor}_session_nvoc.h`;
/// `NV9010_VBLANK_CALLBACK` inherits `resCanCopy_IMPL`, 615 `g_vblank_callback_nvoc.c:231`,
/// `rs_resource.c:335`), so stock `serverCopyResource` (`rs_server.c:1725-1729`) and `RmExportObject`
/// (`rmobjexportimport.c:499-506`) reject duplication/export with `NV_ERR_INVALID_ARGUMENT`.
/// So do the graphics and compute objects (`KernelGraphicsObject`) and the debugger session (`0x83de`):
/// 580.178.04 has `_nv054049rm`, which returns 0, in that slot of both. A copy of either would give
/// its new owner the debugger's view of a context without `RS_ACCESS_DEBUG` on it.
pub(crate) const fn is_non_copyable_class(class: u32) -> bool {
    matches!(class, 0xc639 | 0xc640 | 0x9010 | super::gpu::CLASS_DEBUGGER)
        || super::channel::is_gr_class(class)
}

/// Classes that take no child objects here. `NV9010_VBLANK_CALLBACK` is a CPU-only reservation whose release must
/// stay a leaf free: no pending-free list growth and no event cancellation (which waits for a running callback) under
/// the RM locks. Stock accepts any-parent classes such as events (`0x78`) beneath a `VblankCallback`
/// (`eventapiConstruct_IMPL` checks only `hSrcResource`); no stock caller does so, and nvidia-modeset allocates none.
/// Allocation, duplication, import, internal duplicates and mirroring beneath it are refused with
/// `NV_ERR_INVALID_OBJECT_PARENT`.
pub(crate) const fn is_childless_class(class: u32) -> bool {
    matches!(class, 0x9010)
}

/// Validated destination/source authorization and `resCanCopy` state produced by
/// [`Server::validate_dup`] for [`Server::commit_dup`].
#[derive(Clone, Copy)]
pub(crate) struct ValidatedDup {
    dst_client_slot: usize,
    dst_client: u32,
    dst_parent: u32,
    class: u32,
    internal_class: u32,
    high_priority: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Freed {
    pub status: NvStatus,
    /// The request freed a client itself: the caller purges that client's OS events
    /// (`_nv054153rm`).
    pub client: bool,
}

const MAX_CLIENT_GPUS: usize = 8;

#[derive(Clone, Copy)]
struct Client {
    handle: u32,
    owner: u64,
    pid: u32,
    /// The effective uid of the client's OS security token (`osGetSecurityToken` at `rmclientConstruct_IMPL`,
    /// client.c:177-208), [`NO_EUID`] for none.
    euid: u32,
    /// RsClient+0xb8: next generated resource index.
    generator: u32,
    share: ShareList,
    /// Sticky set of GPUs (`gpu_id != 0`) this client has touched via devices, allocations,
    /// DMA mappings, or GSP sessions (survives remote FREE and GPU teardown).
    gpus: [u32; MAX_CLIENT_GPUS],
    gpus_overflow: bool,
}

impl Client {
    /// Whether the client was allocated through file `owner`.
    fn owned_by(&self, owner: u64) -> bool {
        self.owner == owner
    }
}

/// Most policies the share list of one resource holds (stock's list has no limit).
const MAX_SHARE_POLICIES: usize = 16;

/// One policy of the share list of the resource in `slot` (`RsResourceRef::sharePolicyList`). A list holds one
/// policy per key (`rsSharePolicyEquals`: the type and REQUIRE flag, and the target only for RS_SHARE_TYPE_CLIENT).
/// The policies live in [`Server::share_policies`], not in `Resource`: `Resource` is copied by value throughout the
/// server, and with an inline list every copy became a `memcpy` call, which the kernel object must not contain
/// (`tools/check_kernel_module.py`).
#[derive(Clone, Copy)]
struct SharePolicyEntry {
    slot: usize,
    policy: SharePolicy,
}

/// Which share callback a source object takes ([`Server::share_source`]).
#[derive(Clone, Copy)]
enum ShareSource {
    /// The client object (RmClientResource), or an object this table does not hold.
    Client,
    /// An RmResource that is not a GpuResource.
    Resource,
    GpuResource,
}

/// The list `rsAccessGetActiveShareList` (rs_access_map.c) finds for a resource: the first modified list on it or an
/// ancestor, else the client object's ([`ShareList::active`], the server default while that is unmodified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveShareList {
    Resource(usize),
    Client,
}

#[derive(Clone, Copy)]
struct Resource {
    instance_id: u64,
    client: u32,
    handle: u32,
    parent: u32,
    class: u32,
    internal_class: u32,
    high_priority: bool,
    /// Destroyed as a dependant of another resource; the handle is still assigned.
    invalidated: bool,
    /// `bSharePolicyListModified`: `NV_ESC_RM_SHARE` (`_nv000663rm`) changed the resource's own share list, whose
    /// policies are in [`Server::share_policies`]; until then its ancestors' or its client's list is used.
    share_modified: bool,
    /// Number of live direct child resources (`parent == self.handle`), used to skip
    /// scanning the resource slab in `update_pending` for leaf objects.
    child_count: u32,
}

impl Resource {
    const fn new(
        client: u32,
        handle: u32,
        parent: u32,
        class: u32,
        internal_class: u32,
        high_priority: bool,
    ) -> Self {
        Self {
            instance_id: 0,
            client,
            handle,
            parent,
            class,
            internal_class,
            high_priority,
            invalidated: false,
            share_modified: false,
            child_count: 0,
        }
    }
}

pub struct Server<const C: usize, const R: usize, A: RmAlloc = DefaultAlloc> {
    clients: Slab<Client, C, A>,
    resources: Slab<Resource, R, A>,
    /// The share lists of the resources whose `share_modified` is set.
    share_policies: Slab<SharePolicyEntry, 0, A>,
    /// O(1) chained hash index over `resources` keyed by `(client, handle)`.
    res_index: HandleIndex<A>,
    /// RsServer `clientCurrentHandleIndex`.
    client_index: u32,
    next_instance_id: u64,
    /// Pending-free list of the request being served (slot numbers).
    order: DynVec<usize, A>,
    /// The early-free selection [`Self::high_priority_free_roots`] hands out (handles), held with the same room as
    /// `order`: it lists a subset of one pending-free list, so it never needs more.
    free_roots: DynVec<u32, A>,
    /// Nested frees ([`Objects::nested_free`]) that lie outside the pending-free list being destroyed
    /// (a device-parented channel's RM-allocated group), as `(client, handle)`: freed once that list is
    /// done. One free can take several channels with it (memory → its context DMAs → the channels
    /// naming them as notifier), so this is a list; each `destroy_listed` frees only what it added.
    /// Held with the same room as `order`: every entry names a distinct live resource.
    deferred_nested: DynVec<(u32, u32), A>,
}

impl<const C: usize, const R: usize, A: RmAlloc> Default for Server<C, R, A> {
    fn default() -> Self {
        Self::new()
    }
}

/// A command with a zero command or interface field is a NULL command: it succeeds before
/// any other check.
pub const fn is_null_command(cmd: u32) -> bool {
    cmd & 0x3fff == 0
}

/// R620 (620.73.04) resized RM controls whose parameter struct size changed relative to
/// the 580.178.04 export table (`captures/golden/controls.tsv`, `ctrl2080{gpu,fb,nvlink}.h`).
pub const fn r620_resized_control(cmd: u32) -> Option<u32> {
    match cmd {
        0x0073_010c => Some(20),
        0x0073_1369 => Some(64),
        0x2080_0102 => Some(588),
        0x2080_0110 => Some(68),
        0x2080_012f => Some(1_824),
        0x2080_019f => Some(688),
        0x2080_01a3 => Some(320),
        0x2080_121b => Some(10_264),
        0x2080_1361 => Some(8_208),
        0x2080_3002 => Some(27_704),
        0x2080_3083 => Some(40),
        0x2080_852e => Some(1_432),
        0x2080_852f => Some(844),
        // 620.85.02 sizes (stock `nvidia-smi -q` on an RTX 3090): THERMAL_DEVICE_GET_INFO, 0x2080_a0f1
        0x2080_8536 => Some(24_532),
        0x2080_a0f1 => Some(9_216),
        0x2080_a612 => Some(54_352),
        0x2080_a618 => Some(20_512),
        0x2081_0108 => Some(1_376),
        _ => None,
    }
}

/// R610 (610.43.03) resized RM controls that `r620_translate` maps onto the 580.178.04 layout:
/// sizes from `libnvidia-ml.so.610.43.03` captures on a CMP 50HX (stock 610.43.03 and nvdriver).
/// Only the controls with a verified translation are listed; other 610 resizes stay refused.
pub const fn r610_resized_control(cmd: u32) -> Option<u32> {
    match cmd {
        0x2080_0102 => Some(580),
        0x2080_9019 => Some(12_336),
        0x2080_a0a7 => Some(17_676),
        0x2080_a0a8 => Some(32_908),
        0x2080_a06e => Some(12),
        0x2080_a613 => Some(79_936),
        0x2080_a618 => Some(20_000),
        0x2080_a61a => Some(13_840),
        0x2080_8536 => Some(25_552),
        0x2080_853a => Some(15_352),
        _ => None,
    }
}

/// R595 (595.112.07) resized RM controls that `r620_translate` maps onto the 580.178.04 layout:
/// sizes from the 595 `nv-kernel.o_binary` export table, equal to `libcuda.so.595.112.07`'s
/// paramsSize immediates; the fan and power policy ones are from a stock `nvidia-smi` capture
/// (#2264), and `0x2080_90b0` and `0x2080_a0a8`
/// are recorded from the stock 595.112.07 driver. Other 595
/// resizes stay refused (no verified translation).
pub const fn r595_resized_control(cmd: u32) -> Option<u32> {
    match cmd {
        0x2080_012f => Some(1_664),
        0x2080_019f => Some(400),
        0x2080_3002 => Some(13_864),
        0x2080_852e => Some(596),
        0x2080_8530 => Some(980),
        0x2080_a618 => Some(8_632),
        0x2080_a61a => Some(6_356),
        0x2080_90b0 => Some(1_056),
        0x2080_a0a8 => Some(23_180),
        _ => None,
    }
}

/// Whether `size` is the R620, R610 or R595 size of `cmd` (accepted next to the 580 table size).
pub const fn resized_control_matches(cmd: u32, size: u32) -> bool {
    matches!(r620_resized_control(cmd), Some(s) if s == size)
        || matches!(r610_resized_control(cmd), Some(s) if s == size)
        || matches!(r595_resized_control(cmd), Some(s) if s == size)
}

/// Controls that 580.178.04 exports PRIVILEGED (`RMCTRL_FLAGS_PRIVILEGED`, 0x4) and 615.71.09 and later export
/// NON_PRIVILEGED (0x8) with the same parameter block. `0x2080_2a0c` is `NV2080_CTRL_CMD_CE_GET_LCE_SHIM_INFO`
/// (`subdeviceCtrlCmdCeGetLceShimInfo`, 12 bytes): `g_subdevice_nvoc.c` gives it flags 0x145 through 610.57.04
/// and 0x149 from 615.71.09 on. `libcuda.so` sends it from `cuInit` as any user from those releases on (620.85.02
/// does, 580.178.04's never does) and reports `CUDA_ERROR_NO_DEVICE` when it is refused.
pub const fn r615_unprivileged_control(cmd: u32) -> bool {
    matches!(cmd, 0x2080_2a0c)
}

/// Whether `cmd` may be sent without being an administrator although the active table lists it PRIVILEGED:
/// under the 580.178.04 interface, the commands of [`r615_unprivileged_control`], for every caller, the way
/// the R620 parameter sizes are accepted next to the table's ([`extra_control_size_matches`]).
///
/// The caller's own release is not asked. It cannot be established: `libcuda.so` never sends
/// `NV_ESC_CHECK_VERSION_STR`, and what a client does send is its own claim, so a rule keyed on it would not
/// restrict anyone. This is a deliberate difference from 580.178.04, whose RM refuses these commands to a
/// caller without administrator rights and whose own userspace never sends them. A GMCAPI-generation interface
/// has its own exact table, so nothing is added there.
pub fn unprivileged_since_r615(cmd: u32) -> bool {
    abi::current() == abi::Abi::R580 && r615_unprivileged_control(cmd)
}

/// Whether `size` is a 620.73.04 or 595.112.07 extra size of `cmd`, accepted next to the
/// 580.178.04 table size. The 615.71.09 interface has its own exact table, so nothing extra is
/// accepted there.
pub fn extra_control_size_matches(cmd: u32, size: u32) -> bool {
    match abi::current() {
        abi::Abi::R580 => resized_control_matches(cmd, size),
        abi::Abi::Gmc => false,
    }
}

/// Returns `true` when `size` matches either the active table's size, the 620.73.04 or
/// 595.112.07 resized control size (580 interface only), or the deprecated `0x101` (40-byte)
/// build-version converter.
pub fn control_size_matches(cmd: u32, size: u32) -> bool {
    if cmd == client::CMD_BUILD_VERSION {
        return size == 40;
    }
    control_info(cmd).is_some_and(|m| m.param_size == size || extra_control_size_matches(cmd, size))
}

/// Static synthetic descriptors for controls handled outside the 580 class export table
/// (`0x3d0f` OS-Unix 620 control, `0x20800802` BIOS info v1, `0x20801802` bus info v1,
/// `0x2080183c` PCI info v2).
const SYNTH_CMD_3D0F: ControlMethod = ControlMethod {
    class: CLIENT_CLASS_ID,
    id: 0x0000_3d0f,
    flags: 0x48,
    access_right: 0,
    param_size: 4,
    handler: 0,
};
const SYNTH_CMD_2080_0802: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_0802,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_1802: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_1802,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_183C: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_183c,
    flags: 0x48,
    access_right: 0,
    param_size: 28,
    handler: 0,
};
const SYNTH_CMD_2080_1301: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_1301,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};
const SYNTH_CMD_2080_0101: ControlMethod = ControlMethod {
    class: 0x4b01b3,
    id: 0x2080_0101,
    flags: 0x48,
    access_right: 0,
    param_size: 16,
    handler: 0,
};

/// 580.178.04 open-RM `DispObject` (`0x36aa0b`) and `DispCommon` (`0x41f4f2`) controls
/// extracted from `__nvoc_exported_method_def_DispObject` / `DispCommon` in stock
/// `nv-kernel.o_binary` (used by `nvidia-modeset.ko` on GSP-RM desktop GPUs).
pub(crate) const OPEN_RM_DISP_METHODS: &[ControlMethod] = &[
    ControlMethod {
        class: 0x41f4f2,
        id: 0x0073_02a0,
        flags: 0x44,
        access_right: 0,
        param_size: 48,
        handler: 0,
    },
    ControlMethod {
        class: 0x41f4f2,
        id: 0x0073_136a,
        flags: 0x48,
        access_right: 0,
        param_size: 64,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0115,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0116,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0117,
        flags: 0x40,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0118,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0119,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0202,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0203,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0204,
        flags: 0x48,
        access_right: 0,
        param_size: 24,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0205,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0206,
        flags: 0x40,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020a,
        flags: 0x00,
        access_right: 0,
        param_size: 28,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020b,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020c,
        flags: 0x48,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_020d,
        flags: 0x40,
        access_right: 0,
        param_size: 16,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0422,
        flags: 0x44,
        access_right: 0,
        param_size: 76,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0423,
        flags: 0x44,
        access_right: 0,
        param_size: 76,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0457,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0x5070_0709,
        flags: 0x48,
        access_right: 0,
        param_size: 8,
        handler: 0,
    },
    ControlMethod {
        class: 0x36aa0b,
        id: 0xc370_0401,
        flags: 0x44,
        access_right: 0,
        param_size: 20,
        handler: 0,
    },
];

/// `rmControlValidateClientPrivilegeAccess` for a user caller: an INTERNAL control is refused, a PRIVILEGED one
/// needs admin, and one marked neither NON_PRIVILEGED nor PRIVILEGED is kernel-only. A control with an access right
/// (RS_ACCESS_NICE) needs admin as in the GSP route `validate`, except SET_INTERLEAVE_LEVEL: the kernel adapter
/// gates it before this (`on_interleave_request`, the CAP_SYS_NICE and desktop boost rules). Stock RM also grants
/// RS_ACCESS_NICE to a CAP_SYS_NICE caller (`cliresAccessCallback`); `Caller` carries no such bit yet, so both
/// routes are stricter there.
#[inline(never)]
fn user_control_access(method: &ControlMethod, admin: bool) -> Result<(), NvStatus> {
    const PRIVILEGED: u32 = 0x4;
    const NON_PRIVILEGED: u32 = 0x8;
    const INTERNAL: u32 = 0x80;
    let flags = method.flags;
    if flags & INTERNAL != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if flags & (PRIVILEGED | NON_PRIVILEGED) == 0 || (flags & PRIVILEGED != 0 && !admin) {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if method.access_right != 0 && !admin && !matches!(method.id, 0xa06c_0107 | 0xa06f_0109) {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    Ok(())
}

/// `_nv054283rm` (rmapiutilGetControlInfo): the class is named by the command's upper half
/// and only that class's own export table is searched.
pub fn control_info(cmd: u32) -> Option<&'static ControlMethod> {
    control_info_in(abi::current(), cmd)
}

/// [`control_info`] in the tables of `abi`. The synthetic entries are commands the original
/// answers outside its export tables (the deprecated-command converters); `0x3d0f` is in
/// the 615.71.09 table itself.
pub fn control_info_in(abi: abi::Abi, cmd: u32) -> Option<&'static ControlMethod> {
    let t = abi::tables(abi);
    if let Some(desc) = abi::resource_in(abi, cmd >> 16) {
        if let Some(method) = object_method(&t, desc.internal_class, cmd) {
            return Some(method);
        }
    }
    // The compile-time index is bound to the exact R580 method table. GMC
    // uses the active versioned profile; keep its own table and precedence.
    let global = match abi {
        abi::Abi::R580 => crate::rmapi::control_lookup::first_by_id(cmd),
        abi::Abi::Gmc => t.methods.iter().find(|method| method.id == cmd),
    };
    if let Some(method) = global {
        return Some(method);
    }
    if let Some(method) = t.extra.iter().find(|method| method.id == cmd) {
        return Some(method);
    }
    match cmd {
        0x0000_3d0f => Some(&SYNTH_CMD_3D0F),
        0x2080_0802 => Some(&SYNTH_CMD_2080_0802),
        0x2080_1802 => Some(&SYNTH_CMD_2080_1802),
        0x2080_183c => Some(&SYNTH_CMD_2080_183C),
        0x2080_1301 => Some(&SYNTH_CMD_2080_1301),
        0x2080_0101 => Some(&SYNTH_CMD_2080_0101),
        _ => None,
    }
}

/// Controls on a GSP-RM-mirrored object that nvdriver's own server answers (the kernel's
/// gsp_route.rs does not forward them): v1 pointer control 0x00801401,
/// 0x2080183c (BUS_GET_PCI_INFO_V2, newer than the 580.178.04 export table), 0x20800195
/// GET_COMPUTE_POLICY_CONFIG, a CPU-RM control in 580.178.04 (no ROUTE_TO_PHYSICAL) that GSP-RM
/// refuses with 0x57, 0x208001a3 GET_GPU_FABRIC_PROBE_INFO (flags 0x118, no ROUTE_TO_PHYSICAL in
/// 580 or 615/620/621; `subdeviceCtrlCmdGetGpuFabricProbeInfo_IMPL` answers NV_OK with
/// `state = UNSUPPORTED (0)` locally on direct-attached GPUs), and 0x00801402 HOST_GET_CAPS_V2
/// (flags 0x518, no ROUTE_TO_PHYSICAL), the CPU-RM's own `deviceCtrlCmdHostGetCapsV2_IMPL` ->
/// `kbusGetDeviceCaps` in 580 and 615 alike: the host bridge and the chipset's IO coherence,
/// which GSP-RM does not see (615 GSP-RM set EXPLICIT_CACHE_FLUSH_REQD, trial 615-9);
/// `providers::kernel_bus` answers it, as the v1 form.
/// 0x003e0102/0x003e0103 GET_SURFACE_(NUM_)PHYS_PAGES read the CPU-RM's own page list (flags 0x101).
/// 0x0080180d DMA_GET_CAPS (`_nv022162rm`, flags 0x10109, no ROUTE_TO_PHYSICAL) reads the CPU-RM's own
/// OBJDMA flags, set per chip by the HAL init `_nv005860rm` (ChipHal idx masks, same numbering as `GB10x` 0x3d/0x3e):
/// every Turing, Ampere, Ada, Hopper and Blackwell chip of 580.178.04 (idx 37..47, 52..56, 60..63, 65..66, 69..75)
/// gets +0x12d (0x01), +0x12b (0x08) and +0x12f (0x10), never +0x12a (0x04): 0x19 [A]. GSP-RM's copy answers 0x18
/// (no 0x01) where stock answers 0x19 [O, AD106M capture]. Volta also yields 0x19 [O mock_gv100_diff.py, A].
/// 615.71.09 builds the same 0x0080180d answer: the same `deviceCtrlCmdDmaGetCaps_IMPL` body, flags 0x10109, and the
/// same Turing+ ChipHal set for `bDmaEnforce32BitPointer` / `bDmaIsSupportedSparseVirtual` [S, open RM 615.71.09
/// `dma.c`, `g_device_nvoc.c`, `g_virt_mem_allocator_nvoc.c`].
pub fn gsp_host_side_control(cmd: u32) -> bool {
    GSP_HOST_SIDE_CONTROLS.contains(&cmd)
}

/// The members of [`gsp_host_side_control`], in one place so every route and test iterates the same list.
pub const GSP_HOST_SIDE_CONTROLS: [u32; 8] = [
    0x003e_0102,
    0x003e_0103,
    0x0080_1401,
    0x0080_1402,
    0x0080_180d,
    0x2080_183c,
    0x2080_0195,
    0x2080_01a3,
];

/// Whether a legacy GSP-RM session's escape forwarder keeps `cmd` on nvdriver's own server: a
/// [`gsp_host_side_control`], except a GSS-legacy command (bit 15 set, `abi::gss_legacy`) under 615, which
/// GSP-RM owns there. Shared by both forwarder checks (`ControlNode::gsp_forward_allowed` and
/// `gsp_pointer_controls::escape_forwards_flat`) so the ioctl and kernel-modeset sites agree.
pub fn gsp_forwarder_keeps_host_side(cmd: u32) -> bool {
    gsp_host_side_control(cmd) && !abi::gss_legacy(abi::current(), cmd)
}

fn find_method(t: &abi::Tables, class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    let methods = t.methods;
    if let Some(method) = methods
        .binary_search_by(|method| (method.class, method.id).cmp(&(class, cmd)))
        .ok()
        .map(|index| &methods[index])
    {
        return Some(method);
    }
    t.extra
        .iter()
        .find(|method| method.class == class && method.id == cmd)
}

/// The client's root object (`handle == client`), which has parent 0.
const fn root_object(client: u32) -> ObjectRef {
    ObjectRef {
        client,
        handle: client,
        parent: 0,
        class: ROOT_CLASS,
        internal_class: CLIENT_CLASS_ID,
    }
}

/// The object's class first, then its ancestors, as `resControlLookup` walks them.
fn object_method(t: &abi::Tables, class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    if let Some(method) = find_method(t, class, cmd) {
        return Some(method);
    }
    let ancestors = t.ancestors;
    let ancestors = ancestors
        .binary_search_by(|entry| entry.0.cmp(&class))
        .ok()
        .map(|index| ancestors[index].1)?;
    ancestors
        .iter()
        .find_map(|ancestor| find_method(t, *ancestor, cmd))
}

impl<const C: usize, const R: usize, A: RmAlloc> Server<C, R, A> {
    pub const fn new() -> Self {
        Self {
            clients: Slab::new(),
            resources: Slab::new(),
            share_policies: Slab::new(),
            res_index: HandleIndex::new(),
            client_index: 0,
            next_instance_id: 1,
            order: DynVec::new(),
            free_roots: DynVec::new(),
            deferred_nested: DynVec::new(),
        }
    }
    pub fn client_count(&self) -> usize {
        self.clients.iter().flatten().count()
    }
    pub fn resource_count(&self) -> usize {
        self.resources.iter().flatten().count()
    }
    pub fn client_exists(&self, handle: u32) -> bool {
        self.client_slot(handle).is_some()
    }
    /// The file a client was allocated through.
    pub fn client_owner(&self, handle: u32) -> Option<u64> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.owner)
    }
    /// Collects the handles of all clients allocated through `owner` into `out`,
    /// returning the number written (capped at `out.len()`).
    pub fn clients_of_owner(&self, owner: u64, out: &mut [u32]) -> usize {
        let mut count = 0usize;
        for client in self.clients.iter().flatten() {
            if client.owned_by(owner) && count < out.len() {
                out[count] = client.handle;
                count += 1;
            }
        }
        count
    }
    /// Visits every client handle allocated through `owner`, without any fixed buffer cap.
    pub fn for_each_client_of_owner(&self, owner: u64, mut f: impl FnMut(u32)) {
        for client in self.clients.iter().flatten() {
            if client.owned_by(owner) {
                f(client.handle);
            }
        }
    }
    /// The process a client was allocated by (`RmClient::ProcID`); 0 for a client the kernel made.
    pub fn client_pid(&self, handle: u32) -> Option<u32> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.pid)
    }
    /// Whether `caller` came through the file that allocated `handle`.
    pub fn client_owned_by(&self, handle: u32, caller: &Caller) -> bool {
        self.client_slot(handle)
            .is_some_and(|slot| self.slot_owned_by(slot, caller.owner))
    }
    /// Records that `handle` (a live client) has bound resources, backings, DMA mappings, or
    /// GSP state reachable by `gpu_id`.
    pub fn record_client_gpu(&mut self, handle: u32, gpu_id: u32) {
        if handle == 0 || gpu_id == 0 {
            return;
        }
        let Some(slot) = self.client_slot(handle) else {
            return;
        };
        let Some(client) = self.clients[slot].as_mut() else {
            return;
        };
        if client.gpus_overflow || client.gpus.contains(&gpu_id) {
            return;
        }
        if let Some(empty) = client.gpus.iter_mut().find(|g| **g == 0) {
            *empty = gpu_id;
        } else {
            client.gpus_overflow = true;
        }
    }
    /// Returns `true` if `handle` has recorded a dependency on `gpu_id` (or exceeded
    /// `MAX_CLIENT_GPUS`, falling back conservatively to all GPUs).
    pub fn client_has_gpu_dep(&self, handle: u32, gpu_id: u32) -> bool {
        if handle == 0 || gpu_id == 0 {
            return false;
        }
        let Some(slot) = self.client_slot(handle) else {
            return false;
        };
        self.clients[slot]
            .as_ref()
            .is_some_and(|client| client.gpus_overflow || client.gpus.contains(&gpu_id))
    }
    /// Cross-process share policy that `dup_resource` enforces (`_nv000655rm` ->
    /// `serverDupResource` -> `clientCanShareResource`): same owner, same non-zero PID,
    /// admin, or explicitly shared via `NV_ESC_RM_SHARE` (`_nv000663rm`) or
    /// `CMD_SET_INHERITED_SHARE_POLICY` (`0xd04`). `src` is the source object when this
    /// table holds it; without it only the client-level rules apply. `same_device`: the request is a dup whose
    /// destination parent is under the same device as the source (the RS_SHARE_TYPE_GPU test, which needs a parent).
    fn may_share_from(
        &self,
        caller: &Caller,
        src_client: u32,
        dst_client: Option<u32>,
        src_slot: Option<usize>,
        right: u32,
        same_device: bool,
    ) -> bool {
        let src_pid = self.client_pid(src_client).unwrap_or(0);
        let same_process = caller.pid != 0 && src_pid == caller.pid;
        // RS_SHARE_TYPE_CLIENT matches the client the object goes to (`resShareCallback_IMPL`); 0 names none
        let dst = dst_client.filter(|dc| *dc != 0);
        // the owner has every right (`RS_ACCESS_FLAG_ALLOW_OWNER`); administrator and same-process duplication are
        // nvidia_rs's existing DUP policy and grant nothing else (stock's default PID policy shares only
        // RS_ACCESS_DUP_OBJECT, sharing.c `serverInitGlobalSharePolicies`, and RS_ACCESS_DEBUG has no
        // RS_ACCESS_FLAG_ALLOW_PRIVILEGED, rs_access_rights.c)
        let dup = right == client::ACCESS_DUP_OBJECT;
        let source = self.share_source(src_slot);
        // otherwise only the object's active list decides (`_rsAccessGetSharedRights`): one list, so a plain share on
        // the object replaces what its client shares, and a COMPOSE on it keeps the client's REQUIRE policies it copied
        self.client_owned_by(src_client, caller)
            || (dup && (caller.admin || same_process))
            || self.active_shared_rights(src_client, src_slot, |p| {
                self.share_callback(source, src_client, dst, caller, same_device, p)
            }) & right
                != 0
    }
    /// The share callback the source object's class takes (`resShareCallback` of an RsResource): the
    /// RmClientResource of a client object, `gpuresShareCallback_IMPL` of a GpuResource, `rmresShareCallback_IMPL`
    /// of any other RmResource. An object this table does not hold has only its client's rules. A GpuResource is a
    /// class with `classId(GpuResource)` among its NVOC ancestors (the cast tables decoded from the closed driver).
    fn share_source(&self, slot: Option<usize>) -> ShareSource {
        let Some(class) = slot
            .and_then(|s| self.resources[s].as_ref())
            .map(|r| r.internal_class)
        else {
            return ShareSource::Client;
        };
        if class == CLIENT_CLASS_ID {
            return ShareSource::Client;
        }
        // the NVOC id was stored from the R580 descriptors (`resources::lookup`) under every interface, so its
        // ancestry is R580's too: a profile's table names some classes by other ids, or not at all
        let ancestors = abi::tables(abi::Abi::R580).ancestors;
        let gpu = class == GPU_RESOURCE_CLASS_ID
            || ancestors
                .binary_search_by(|entry| entry.0.cmp(&class))
                .is_ok_and(|i| ancestors[i].1.contains(&GPU_RESOURCE_CLASS_ID));
        if gpu {
            ShareSource::GpuResource
        } else {
            ShareSource::Resource
        }
    }
    /// Whether `p` shares with the destination `dst` (none: a kernel client, which checks the calling process).
    ///
    /// - ALL and CLIENT: `resShareCallback_IMPL` (rs_resource.c:367-386).
    /// - PID and OS_SECURITY_TOKEN: `cliresShareCallback_IMPL` (client_resource.c:160-242), which every RmResource
    ///   reaches through its client (`rmresShareCallback_IMPL` default case, resource.c:144-157). PID compares the
    ///   creator processes of the two clients; OS_SECURITY_TOKEN the tokens `osValidateClientTokens` takes
    ///   (os.c:3907-3931: the effective uids or the pids match), and neither matches a client with no token.
    /// - SMC_PARTITION and GPU: a REQUIRE is met by an object that is not a GpuResource (client_resource.c:232-237,
    ///   resource.c:116-129). For a GpuResource with MIG not in use, a SMC_PARTITION REQUIRE is met and any other
    ///   SMC_PARTITION policy is a GPU one (gpu_resource.c:190-198); GPU matches a dup whose destination parent is
    ///   under the source's device instance (gpu_resource.c:285-321).
    /// - FM_CLIENT: the invoking client must hold NV_RM_CAP_EXT_FABRIC_MGMT (resource.c:131-142), which no client of
    ///   nvidia_rs can acquire.
    ///
    /// The server's internal policies (sharing.c:355-370, a SMC_PARTITION REQUIRE and a FM_CLIENT grant of the dup
    /// right) therefore change nothing here and are not listed. MIG is taken as not in use, and a kernel destination's
    /// token is compared by its process only (stock divergence SD-115).
    fn share_callback(
        &self,
        source: ShareSource,
        src_client: u32,
        dst: Option<u32>,
        caller: &Caller,
        same_device: bool,
        p: &SharePolicy,
    ) -> bool {
        let require = p.action & client::SHARE_ACTION_REQUIRE != 0;
        let src = self
            .client_slot(src_client)
            .and_then(|s| self.clients[s].as_ref());
        // the destination's creator process and token, else the calling process (`bDstKernel`: the current one)
        let dst_client = dst
            .and_then(|d| self.client_slot(d))
            .and_then(|s| self.clients[s].as_ref());
        let (dst_pid, dst_euid) = match (dst, dst_client) {
            (None, _) => (caller.pid, NO_EUID),
            (Some(_), Some(d)) => (d.pid, d.euid),
            (Some(_), None) => (0, NO_EUID),
        };
        let same_pid = |src_pid: u32| src_pid != 0 && src_pid == dst_pid;
        match p.kind {
            client::SHARE_TYPE_ALL => true,
            client::SHARE_TYPE_CLIENT => dst == Some(p.target),
            client::SHARE_TYPE_PID => src.is_some_and(|c| same_pid(c.pid)),
            client::SHARE_TYPE_OS_SECURITY_TOKEN => src.is_some_and(|c| {
                // a kernel destination compares with the current process's token, whose uid is not known here
                let has_token = c.euid != NO_EUID && (dst.is_none() || dst_euid != NO_EUID);
                has_token && ((dst_euid != NO_EUID && c.euid == dst_euid) || same_pid(c.pid))
            }),
            client::SHARE_TYPE_SMC_PARTITION | client::SHARE_TYPE_GPU => match source {
                ShareSource::Client | ShareSource::Resource => require,
                ShareSource::GpuResource => {
                    (p.kind == client::SHARE_TYPE_SMC_PARTITION && require) || same_device
                }
            },
            _ => false,
        }
    }
    /// `rsAccessGetActiveShareList` (rs_access_map.c:431-449) for the resource in `slot` (none: one this table does
    /// not hold, which only its client's list covers): the first resource up the parent chain whose list was
    /// modified, else the client object.
    fn active_share_list(&self, slot: Option<usize>) -> ActiveShareList {
        let mut cur = slot;
        // a parent chain is shorter than the table; the bound only keeps a corrupt one from looping
        let mut steps = 0;
        while let Some(s) = cur {
            let Some(r) = self.resources[s].as_ref() else {
                break;
            };
            if r.share_modified {
                return ActiveShareList::Resource(s);
            }
            if r.parent == 0 || r.parent == r.client || steps >= self.resources.len() {
                break;
            }
            steps += 1;
            cur = self.resource_slot(r.client, r.parent);
        }
        ActiveShareList::Client
    }
    /// The policies of the share list of the resource in `slot`.
    fn resource_share_policies(&self, slot: usize) -> impl Iterator<Item = SharePolicy> + '_ {
        self.share_policies
            .iter()
            .flatten()
            .filter(move |e| e.slot == slot)
            .map(|e| e.policy)
    }
    /// The rights the active list of the resource in `slot` of `src_client` shares with a caller that `matches`
    /// selects ([`client::shared_rights`]).
    fn active_shared_rights(
        &self,
        src_client: u32,
        slot: Option<usize>,
        matches: impl Fn(&SharePolicy) -> bool,
    ) -> u32 {
        match self.active_share_list(slot) {
            ActiveShareList::Resource(s) => {
                client::shared_rights(self.resource_share_policies(s), matches)
            }
            ActiveShareList::Client => match self.share_list(src_client) {
                Some(list) => list.shared_rights(matches),
                None => client::shared_rights([client::DEFAULT_SHARE_POLICY], matches),
            },
        }
    }
    /// `ksmdbgssnConstruct_IMPL` (CPU-RM) for a `GT200_DEBUGGER` (`0x83de`) of a user: the debugged client
    /// (`hAppClient` at +4, 0 = the caller's) must exist and hold `hClass3dObject` (+8), and the caller needs debug
    /// rights on that object (`rsAccessCheckRights` RS_ACCESS_DEBUG, the share policy here).
    #[inline(never)]
    fn debugger_target(&self, caller: &Caller, root: u32, params: &[u8]) -> NvStatus {
        // a short buffer reads as zero: the API checks the application's PID, never the layout
        let field = |at: usize| crate::le::u32(params, at);
        let app = match field(4) {
            0 => root,
            handle => handle,
        };
        let object = field(8);
        if !self.client_exists(app) {
            return status::INVALID_CLIENT;
        }
        if object == app || self.object(app, object).is_none() {
            return status::INVALID_OBJECT_PARENT;
        }
        // RS_ACCESS_DEBUG on the object, not the right to duplicate it (kernel_sm_debugger_session.c:284-301)
        let slot = self
            .resource_slot(app, object)
            .filter(|slot| self.resources[*slot].is_some());
        if !self.may_share_from(caller, app, Some(root), slot, client::ACCESS_DEBUG, false) {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        status::OK
    }

    /// Returns `true` when `(client, handle)` resolves to a live resource whose class has
    /// `resCanCopy == NV_FALSE` (`0xc639`/`0xc640`).
    pub(crate) fn is_non_copyable_resource(&self, client: u32, handle: u32) -> bool {
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .is_some_and(|r| is_non_copyable_class(r.class))
    }
    /// `may_share_from` for `(src_client, src_handle)` into `dst_client`, using the object's share
    /// flags when this table holds it. Declines non-copyable host-side classes (`0xc639`/`0xc640`) so
    /// GSP forwarding falls through to `ControlNode::dup_object` / `validate_dup`.
    pub fn may_dup_from(
        &self,
        caller: &Caller,
        dst_client: u32,
        src_client: u32,
        src_handle: u32,
    ) -> bool {
        self.may_dup_from_device(caller, dst_client, src_client, src_handle, false)
    }
    /// [`Self::may_dup_from`] for a dup whose destination parent is under the source's device when `same_device`
    /// (the RS_SHARE_TYPE_GPU test of [`Self::may_share_from`]).
    pub fn may_dup_from_device(
        &self,
        caller: &Caller,
        dst_client: u32,
        src_client: u32,
        src_handle: u32,
        same_device: bool,
    ) -> bool {
        let src_slot = self
            .resource_slot(src_client, src_handle)
            .filter(|slot| self.resources[*slot].is_some());
        if src_slot.is_some_and(|slot| {
            self.resources[slot]
                .as_ref()
                .is_some_and(|r| is_non_copyable_class(r.class))
        }) {
            return false;
        }
        self.may_share_from(
            caller,
            src_client,
            Some(dst_client),
            src_slot,
            client::ACCESS_DUP_OBJECT,
            same_device,
        )
    }
    /// Parent and class of a live object; the client's root object has parent 0.
    pub fn object(&self, client: u32, handle: u32) -> Option<ObjectRef> {
        self.client_slot(client)?;
        if handle == client {
            return Some(root_object(client));
        }
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .map(|resource| resource.object())
    }
    pub fn resource_instance_id(&self, client: u32, handle: u32) -> Option<u64> {
        let resource = self.resources[self.resource_slot(client, handle)?]?;
        (!resource.invalidated).then_some(resource.instance_id)
    }

    /// The slots of the resources' share-policy slab, live or free (tests: what a share allocates).
    #[cfg(test)]
    pub(crate) fn share_policy_slots(&self) -> usize {
        self.share_policies.len()
    }
    /// The share policies recorded for a client by 0xd04.
    pub fn share_list(&self, client: u32) -> Option<&ShareList> {
        let slot = self.client_slot(client)?;
        self.clients[slot].as_ref().map(|entry| &entry.share)
    }

    /// Whether `caller` may take a reference to `(client, handle)` under the share policy in
    /// [`Self::may_share_from`], after checking the object exists. Returns the resource slot.
    fn share_check(
        &self,
        caller: &Caller,
        client: u32,
        dst_client: Option<u32>,
        handle: u32,
    ) -> Result<usize, NvStatus> {
        let Some(slot) = self.resource_slot(client, handle) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        if self.resources[slot].is_none() {
            return Err(status::OBJECT_NOT_FOUND);
        }
        if !self.may_share_from(
            caller,
            client,
            dst_client,
            Some(slot),
            client::ACCESS_DUP_OBJECT,
            false,
        ) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        Ok(slot)
    }

    /// The share policy of [`Self::dup_resource`] for kernel paths that take a reference to
    /// a user's object without an RM dup of their own (the integrated UVM node's
    /// `uvm_rm_user_object_t` arguments, which the original dups through RM).
    pub fn may_share(&self, caller: &Caller, client: u32, handle: u32) -> Result<(), NvStatus> {
        self.share_check(caller, client, None, handle).map(|_| ())
    }

    /// Validates destination ownership, source lookup, destination parent, `resCanCopy`, and
    /// source share policy without mutating server state, matching stock `serverCopyResource`
    /// (`rs_server.c:1701-1729`) and `clientCopyResource` (`rs_client.c:542-552`) status order.
    /// `dst_parent_in_classes` lets the host preflight recognize a live GSP-forwarded parent
    /// recorded only in `GpuClasses` so non-copyable SMC sources return `INVALID_ARGUMENT`
    /// rather than `INVALID_OBJECT_PARENT`. `same_device`: `dst_parent` is under the source's device
    /// ([`Self::may_share_from`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_dup(
        &self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_parent_in_classes: bool,
        same_device: bool,
        src_client: u32,
        src_handle: u32,
    ) -> Result<ValidatedDup, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(dst_client_slot, caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        let Some(src_slot) = self.resource_slot(src_client, src_handle) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let Some(src) = self.resources[src_slot] else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let parent_in_server = self.object_exists(dst_client, dst_parent);
        if !parent_in_server && !dst_parent_in_classes {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        // `MIGConfigSession` (`0xc639`) and `MIGMonitorSession` (`0xc640`) inherit
        // `resCanCopy_IMPL == NV_FALSE` (`g_mig_{config,monitor}_session_nvoc.h:116-117`);
        // stock `serverCopyResource` returns `NV_ERR_INVALID_ARGUMENT` (`rs_server.c:1725-1729`)
        // before `clientCopyResource` runs `rsAccessCheckRights` (`rs_client.c:551`).
        if is_non_copyable_class(src.class) {
            return Err(status::INVALID_ARGUMENT);
        }
        if !parent_in_server || self.childless_parent(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        if !self.parent_depth_ok(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        if !self.may_share_from(
            caller,
            src_client,
            Some(dst_client),
            Some(src_slot),
            client::ACCESS_DUP_OBJECT,
            same_device,
        ) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        Ok(ValidatedDup {
            dst_client_slot,
            dst_client,
            dst_parent,
            class: src.class,
            internal_class: src.internal_class,
            high_priority: src.high_priority,
        })
    }

    /// Commits a [`ValidatedDup`] by validating/generating `*dst_handle` and inserting the
    /// duplicated resource record.
    pub(crate) fn commit_dup(
        &mut self,
        validated: ValidatedDup,
        dst_handle: &mut u32,
    ) -> Result<ObjectRef, NvStatus> {
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(validated.dst_client_slot)?
        } else {
            if *dst_handle == validated.dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(validated.dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.alloc_resource_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource {
            instance_id: 0,
            client: validated.dst_client,
            handle,
            parent: validated.dst_parent,
            class: validated.class,
            internal_class: validated.internal_class,
            high_priority: validated.high_priority,
            invalidated: false,
            share_modified: false,
            child_count: 0,
        };
        self.insert_resource_at(slot, dup);
        Ok(dup.object())
    }

    /// `serverDupResource` (`NV_ESC_RM_DUP_OBJECT`): duplicates `(src_client, src_handle)`
    /// into `(dst_client, dst_parent, *dst_handle)`.
    pub fn dup_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        src_client: u32,
        src_handle: u32,
    ) -> Result<ObjectRef, NvStatus> {
        // no device table here: a GPU share policy does not match
        let validated = self.validate_dup(
            caller, dst_client, dst_parent, false, false, src_client, src_handle,
        )?;
        self.commit_dup(validated, dst_handle)
    }

    /// Allocates an internal duplicated resource handle (e.g. `semsurfCtrlCmdRefMemory_IMPL`
    /// `0x00da_0001`) under `(dst_client, dst_parent)` without requiring an active source
    /// handle in another client.
    pub fn alloc_internal_resource(
        &mut self,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        class: u32,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.object_exists(dst_client, dst_parent)
            || self.childless_parent(dst_client, dst_parent)
            || !self.parent_depth_ok(dst_client, dst_parent)
        {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.alloc_resource_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let res = Resource::new(dst_client, handle, dst_parent, class, class, false);
        self.insert_resource_at(slot, res);
        Ok(res.object())
    }

    /// Removes a freshly inserted resource handle on caller-side rollback (e.g. when a secondary
    /// table insertion fails after [`Self::dup_resource`]).
    pub fn remove_resource(&mut self, client: u32, handle: u32) {
        if let Some(slot) = self.resource_slot(client, handle) {
            let _ = self.remove_resource_at(slot);
        }
    }

    fn needs_client_target(share_type: u16, action: u16) -> bool {
        share_type == client::SHARE_TYPE_CLIENT
            && action & u16::from(client::SHARE_ACTION_REVOKE) == 0
    }

    /// Validates `NV_ESC_RM_SHARE` policy arguments (`action`, `share_type`, and zero
    /// non-revoke `RS_SHARE_TYPE_CLIENT` target) without inspecting handle existence or
    /// mutating server state.
    pub(crate) fn validate_share_args(target: u32, share_type: u16, action: u16) -> NvStatus {
        // rs_access.h: RS_SHARE_ACTION_FLAG_REVOKE = NVBIT(0), _REQUIRE = NVBIT(1), _COMPOSE = NVBIT(2)
        if action & !0x7 != 0 {
            return status::INVALID_ARGUMENT;
        }
        // `serverShareResourceAccess` (rs_server.c:1908-1910): any type below RS_SHARE_TYPE_MAX
        if share_type >= client::SHARE_TYPE_MAX {
            return status::INVALID_ARGUMENT;
        }
        if Self::needs_client_target(share_type, action) && target == 0 {
            return status::INVALID_ARGUMENT;
        }
        status::OK
    }

    /// `NV_ESC_RM_SHARE` (`_nv000663rm`): updates the share policy of `(client, handle)`.
    pub fn share_resource(
        &mut self,
        caller: &Caller,
        client: u32,
        handle: u32,
        target: u32,
        share_type: u16,
        action: u16,
        access_mask: u32,
    ) -> NvStatus {
        if !self.client_owned_by(client, caller) {
            return status::INVALID_CLIENT;
        }
        let st = Self::validate_share_args(target, share_type, action);
        if st != status::OK {
            return st;
        }
        // the client object has no resource here: its list is the one 0xd04 sets
        let slot = if handle == client {
            None
        } else {
            match self.resource_slot(client, handle) {
                Some(slot) if self.resources[slot].is_some() => Some(slot),
                _ => return status::OBJECT_NOT_FOUND,
            }
        };
        if Self::needs_client_target(share_type, action) && !self.client_exists(target) {
            return status::INVALID_OBJECT_HANDLE;
        }
        let policy = SharePolicy {
            target,
            access_mask,
            kind: share_type,
            action: action as u8,
            retired: 0,
        };
        let Some(slot) = slot else {
            let Some(cs) = self.client_slot(client) else {
                return status::INVALID_CLIENT;
            };
            return match self.clients[cs].as_mut() {
                Some(entry) => entry.share.apply(&policy),
                None => status::INVALID_CLIENT,
            };
        };
        self.share_on_resource(client, slot, &policy)
    }

    /// `clientShareResource_IMPL` (rs_client.c:200-244) on the resource in `slot` of `client`. The first change of
    /// its list starts it from its active list when the policy composes, else from none; a plain share then clears
    /// the list, and the policy is removed from it (`rsShareListRemove`: a policy left with no right goes) or inserted
    /// (`rsShareListInsert`: added to the policy with its key, else appended). Everything that can fail is decided
    /// before anything changes.
    fn share_on_resource(&mut self, client: u32, slot: usize, policy: &SharePolicy) -> NvStatus {
        let revoke = policy.action & client::SHARE_ACTION_REVOKE != 0;
        let compose = policy.action & client::SHARE_ACTION_COMPOSE != 0;
        let modified = self.resources[slot].is_some_and(|r| r.share_modified);
        // the list the policy applies to: none for a plain share (it starts the list over), else the resource's own
        // once modified, or the active list its first change copies
        let base = compose.then(|| {
            if modified {
                ActiveShareList::Resource(slot)
            } else {
                self.active_share_list(Some(slot))
            }
        });
        let mut len = 0;
        let mut keyed = false;
        if let Some(list) = base {
            self.for_each_share_policy(client, list, |p| {
                len += 1;
                keyed |= p.same_key(policy);
            });
        }
        let copied = if modified { 0 } else { len };
        let appended = !revoke && !keyed;
        if len + usize::from(appended) > MAX_SHARE_POLICIES {
            return status::INSUFFICIENT_RESOURCES;
        }
        // a plain share clears the resource's own list (`listClear`) before it inserts, so the slots that list
        // holds take the new policy and only what goes beyond them is allocated
        let cleared = if compose {
            0
        } else {
            self.resource_share_policies(slot).count()
        };
        if !self
            .share_policies
            .reserve_extra((copied + usize::from(appended)).saturating_sub(cleared))
        {
            return status::NO_MEMORY;
        }
        if !modified {
            if let Some(list) = base {
                self.copy_share_list(client, list, slot);
            }
            if let Some(res) = self.resources[slot].as_mut() {
                res.share_modified = true;
            }
        }
        if !compose {
            self.remove_share_policies(slot, |_| true);
        }
        let found = self
            .share_policies
            .iter()
            .position(|e| e.is_some_and(|e| e.slot == slot && e.policy.same_key(policy)));
        if revoke {
            if let Some(idx) = found {
                if self.share_policies[idx]
                    .as_mut()
                    .is_some_and(|e| e.policy.revoke(policy.access_mask))
                {
                    self.share_policies.clear_slot(idx);
                }
            }
            return status::OK;
        }
        match found {
            Some(idx) => {
                if let Some(e) = self.share_policies[idx].as_mut() {
                    e.policy.merge(policy);
                }
            }
            None => {
                // reserved above
                let _ = self.share_policies.insert(SharePolicyEntry {
                    slot,
                    policy: *policy,
                });
            }
        }
        status::OK
    }

    /// Calls `f` with each policy of `list` for a resource of `client`.
    fn for_each_share_policy(
        &self,
        client: u32,
        list: ActiveShareList,
        mut f: impl FnMut(&SharePolicy),
    ) {
        match list {
            ActiveShareList::Resource(s) => {
                for p in self.resource_share_policies(s) {
                    f(&p);
                }
            }
            ActiveShareList::Client => match self.share_list(client) {
                Some(share) => {
                    for p in share.active() {
                        f(&p);
                    }
                }
                None => f(&client::DEFAULT_SHARE_POLICY),
            },
        }
    }

    /// `rsShareListCopy`: the policies of `list` become the share list of the resource in `slot`, into slots
    /// [`Slab::reserve_extra`] set aside. Each is read by index, as the copy may come from the same table.
    fn copy_share_list(&mut self, client: u32, list: ActiveShareList, slot: usize) {
        match list {
            ActiveShareList::Resource(s) => {
                for idx in 0..self.share_policies.len() {
                    if let Some(e) = self.share_policies[idx].filter(|e| e.slot == s) {
                        let _ = self.share_policies.insert(SharePolicyEntry {
                            slot,
                            policy: e.policy,
                        });
                    }
                }
            }
            ActiveShareList::Client => {
                for i in 0..client::SHARE_ENTRIES {
                    let policy = match self.share_list(client) {
                        Some(share) => share.active().nth(i),
                        None => (i == 0).then_some(client::DEFAULT_SHARE_POLICY),
                    };
                    if let Some(policy) = policy {
                        let _ = self
                            .share_policies
                            .insert(SharePolicyEntry { slot, policy });
                    }
                }
            }
        }
    }

    /// Drops the policies of the share list of the resource in `slot` that `matches` selects.
    fn remove_share_policies(&mut self, slot: usize, matches: impl Fn(&SharePolicy) -> bool) {
        for idx in 0..self.share_policies.len() {
            if self.share_policies[idx].is_some_and(|e| e.slot == slot && matches(&e.policy)) {
                self.share_policies.clear_slot(idx);
            }
        }
    }

    /// Returns `(class, internal_class, high_priority)` for a live resource handle.
    pub fn resource_meta(&self, client: u32, handle: u32) -> Option<(u32, u32, bool)> {
        let slot = self.resource_slot(client, handle)?;
        let res = self.resources[slot]?;
        Some((res.class, res.internal_class, res.high_priority))
    }

    /// Inserts a duplicated resource into `(dst_client, dst_parent, *dst_handle)` from
    /// exported metadata (`NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT(S)_FROM_FD`).
    #[allow(clippy::too_many_arguments)]
    pub fn import_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        class: u32,
        internal_class: u32,
        high_priority: bool,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(dst_client_slot, caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        if !self.object_exists(dst_client, dst_parent)
            || self.childless_parent(dst_client, dst_parent)
            || !self.parent_depth_ok(dst_client, dst_parent)
        {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.alloc_resource_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource::new(
            dst_client,
            handle,
            dst_parent,
            class,
            internal_class,
            high_priority,
        );
        self.insert_resource_at(slot, dup);
        Ok(dup.object())
    }

    /// Returns `true` when inserting a child under `(client, parent)` keeps the child's
    /// nesting depth within [`MAX_RESOURCE_DEPTH`] (client root is depth 0; direct children are
    /// depth 1). `outer` and `pending` supply parent links for handles not yet committed to
    /// `self.resources` (the outer resource and earlier `Scope::internal` requests during `alloc`).
    /// Allocation-free O([`MAX_RESOURCE_DEPTH`]) parent walk (#1953).
    fn parent_depth_ok_with(
        &self,
        client: u32,
        parent: u32,
        outer: Option<(u32, u32)>,
        pending: &[(u32, u32, u32)],
    ) -> bool {
        if parent == client {
            return true;
        }
        let mut cur = parent;
        for _ in 0..(MAX_RESOURCE_DEPTH - 1) {
            let next = if let Some((_, op)) = outer.filter(|&(oh, _)| oh == cur) {
                op
            } else if let Some(&(_, pp, _)) = pending.iter().find(|&&(ph, _, _)| ph == cur) {
                pp
            } else {
                let Some(slot) = self.resource_slot(client, cur) else {
                    return false;
                };
                let Some(res) = self.resources[slot] else {
                    return false;
                };
                res.parent
            };
            if next == client {
                return true;
            }
            if next == 0 || next == cur {
                return false;
            }
            cur = next;
        }
        false
    }

    fn parent_depth_ok(&self, client: u32, parent: u32) -> bool {
        self.parent_depth_ok_with(client, parent, None, &[])
    }

    fn insert_resource_at(&mut self, slot: usize, mut res: Resource) {
        res.instance_id = self.next_instance_id;
        self.next_instance_id += 1;
        self.resources[slot] = Some(res);
        self.res_index.insert(res.client, res.handle, slot);
        self.inc_parent_children(res.client, res.parent);
    }

    fn remove_resource_at(&mut self, slot: usize) -> Option<Resource> {
        let res = self.resources.clear_slot(slot)?;
        if res.share_modified {
            self.remove_share_policies(slot, |_| true);
        }
        self.res_index.remove(res.client, res.handle, slot);
        self.dec_parent_children(res.client, res.parent);
        Some(res)
    }

    fn inc_parent_children(&mut self, client: u32, parent: u32) {
        if parent == 0 || parent == client {
            return;
        }
        if let Some(slot) = self.resource_slot(client, parent) {
            if let Some(res) = self.resources[slot].as_mut() {
                res.child_count = res.child_count.saturating_add(1);
            }
        }
    }

    fn dec_parent_children(&mut self, client: u32, parent: u32) {
        if parent == 0 || parent == client {
            return;
        }
        if let Some(slot) = self.resource_slot(client, parent) {
            if let Some(res) = self.resources[slot].as_mut() {
                res.child_count = res.child_count.saturating_sub(1);
            }
        }
    }

    fn client_slot(&self, handle: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|entry| entry.is_some_and(|client| client.handle == handle))
    }
    fn resource_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if self.res_index.is_active() {
            return self.res_index.find(client, handle, |slot| {
                self.resources[slot]
                    .is_some_and(|resource| resource.client == client && resource.handle == handle)
            });
        }
        self.resources.iter().position(|entry| {
            entry.is_some_and(|resource| resource.client == client && resource.handle == handle)
        })
    }
    /// The control target: [`Self::object`] plus the resource's `invalidated` flag, read
    /// from one resource-slab scan (the control path used to scan twice for the same
    /// `(client, handle)`). Fails with `OBJECT_NOT_FOUND`, then `RESOURCE_LOST`.
    fn control_target(&self, client: u32, handle: u32) -> Result<ObjectRef, NvStatus> {
        if self.client_slot(client).is_none() {
            return Err(status::OBJECT_NOT_FOUND);
        }
        let resource = self
            .resource_slot(client, handle)
            .and_then(|slot| self.resources[slot]);
        let object = if handle == client {
            root_object(client)
        } else {
            match resource {
                Some(resource) => resource.object(),
                None => return Err(status::OBJECT_NOT_FOUND),
            }
        };
        if resource.is_some_and(|resource| resource.invalidated) {
            return Err(status::RESOURCE_LOST);
        }
        Ok(object)
    }
    fn object_exists(&self, client: u32, handle: u32) -> bool {
        handle == client || self.resource_slot(client, handle).is_some()
    }

    /// Whether `(client, parent)` is a resource of a class that takes no children ([`is_childless_class`]).
    fn childless_parent(&self, client: u32, parent: u32) -> bool {
        self.resource_slot(client, parent)
            .and_then(|slot| self.resources[slot])
            .is_some_and(|resource| is_childless_class(resource.class))
    }

    /// `_serverCreateEntryAndLockForNewClient` with a zero handle: the index advances once
    /// per attempt; inside a bucket an occupied handle moves on by the bucket count; leaving
    /// the handle prefix means trying the next index.
    fn generate_client_handle(&mut self) -> Result<u32, NvStatus> {
        let mut index = self.client_index;
        let first_bucket = index & CLIENT_BUCKET_MASK;
        loop {
            let start = CLIENT_HANDLE_BASE | index;
            index = if index >= CLIENT_INDEX_MASK {
                0
            } else {
                index + 1
            };
            if index & CLIENT_BUCKET_MASK == first_bucket {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            let mut handle = start;
            let mut steps = 0;
            let max_steps = self.clients.len();
            while self.client_exists(handle) && steps <= max_steps {
                handle = handle.wrapping_add(CLIENT_BUCKET_COUNT);
                steps += 1;
            }
            if handle & !CLIENT_INDEX_MASK == start & !CLIENT_INDEX_MASK {
                self.client_index = index;
                return Ok(handle);
            }
        }
    }

    fn alloc_client(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        params: &mut [u8],
        euid: u32,
    ) -> NvStatus {
        let Some(slot) = self.clients.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let handle = if request.root == 0 {
            match self.generate_client_handle() {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if self.client_exists(request.root) || is_reserved_internal_client(request.root) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.root
        };
        // serverAllocClient stores the handle as hResource before the client object exists;
        // it stays in the reply when construction then fails.
        request.new = handle;
        if request.parent != 0 {
            return status::OBJECT_NOT_FOUND;
        }
        self.clients[slot] = Some(Client {
            handle,
            owner: caller.owner,
            pid: caller.pid,
            // `rmclientConstruct_IMPL` takes the token for a user client and for an NV01_ROOT_NON_PRIV (0x1) one
            euid: if caller.is_kernel() && request.class != 1 {
                NO_EUID
            } else {
                euid
            },
            generator: 0,
            share: ShareList::new(),
            gpus: [0; MAX_CLIENT_GPUS],
            gpus_overflow: false,
        });
        if params.len() >= 4 {
            params[..4].copy_from_slice(&handle.to_le_bytes());
        }
        status::OK
    }

    /// `_nv019538rm` (clientGenResourceHandle).
    fn generate_resource_handle(&mut self, slot: usize) -> Result<u32, NvStatus> {
        let client = self.clients[slot].expect("client slot is live");
        let mut generator = client.generator;
        let mut first = None;
        let result = loop {
            let handle = RESOURCE_HANDLE_BASE + generator % RESOURCE_HANDLE_COUNT;
            generator = generator.wrapping_add(1);
            if !self.object_exists(client.handle, handle) {
                break Ok(handle);
            }
            match first {
                None => first = Some(handle),
                Some(start) if start == handle => break Err(status::INSUFFICIENT_RESOURCES),
                Some(_) => {}
            }
        };
        if let Some(entry) = self.clients[slot].as_mut() {
            entry.generator = generator;
        }
        result
    }

    /// `NV_ESC_RM_ALLOC` after the dispatcher. `pointer_nonnull` says whether the caller
    /// passed a parameter pointer; `params` is the copied-in block, whose length is
    /// `abi::parameter_size(class, pointer_nonnull)` (empty when that fails: the
    /// failure is reported from here). The size field of NVOS64 is not consulted, as in the
    /// original.
    pub fn alloc<O: Objects>(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        pointer_nonnull: bool,
        params: &mut [u8],
        objects: &mut O,
    ) -> NvStatus {
        // serverAllocApiCopyIn (_nv056291rm): class and parameter rules come first.
        let expected = match abi::parameter_size(request.class, pointer_nonnull) {
            Ok(size) => size as usize,
            Err(status) => return status,
        };
        if params.len() != expected {
            // An R620+ userspace sends the 376-byte `NV_CHANNEL_ALLOC_PARAMS` (it added
            // `hHandleVASpace`), which the GSP route translates into this table's 368-byte struct
            // after the handle is placed here; the extra 8 bytes are never read as R580 fields.
            let r620_channel = expected == r620_translate::SIZE_580_CHANNEL_ALLOC
                && params.len() == r620_translate::SIZE_620_CHANNEL_ALLOC;
            if !r620_channel {
                return status::INVALID_ARGUMENT;
            }
        }
        if request.flags & ALLOC_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if escape::is_client_class(request.class) {
            let euid = objects.caller_euid();
            return self.alloc_client(caller, request, params, euid);
        }
        let Some(descriptor) = resources::lookup(request.class) else {
            return status::INVALID_CLASS;
        };
        let Some(client_slot) = self.client_slot(request.root) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        if !self.slot_owned_by(client_slot, caller.owner) {
            return status::INVALID_CLIENT;
        }
        let client = self.clients[client_slot].expect("client slot is live");
        // _nv056299rm from here on.
        if descriptor.flags & CLASS_KERNEL_PRIVILEGED != 0
            || (descriptor.flags & CLASS_PRIVILEGED != 0 && !caller.admin)
        {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        let parent = if request.new == request.root {
            if !descriptor.parents.is_empty() {
                return status::INVALID_OBJECT_PARENT;
            }
            None
        } else {
            match self.object(request.root, request.parent) {
                Some(parent) => Some(parent),
                None => return status::OBJECT_NOT_FOUND,
            }
        };
        if descriptor.flags & CLASS_INTERNAL_ONLY != 0 {
            return status::INVALID_CLASS;
        }
        if let Some(parent) = parent {
            if is_childless_class(parent.class) {
                return status::INVALID_OBJECT_PARENT;
            }
            if !descriptor.multi_instance {
                let parent_has_children = parent.handle == request.root
                    || self
                        .resource_slot(request.root, parent.handle)
                        .and_then(|s| self.resources[s])
                        .is_none_or(|r| r.child_count > 0);
                if parent_has_children
                    && self.resources.iter().flatten().any(|resource| {
                        resource.client == request.root
                            && resource.parent == parent.handle
                            && resource.internal_class == descriptor.internal_class
                    })
                {
                    return status::STATE_IN_USE;
                }
            }
            if !descriptor.any_parent && !descriptor.parents.contains(&parent.internal_class) {
                return status::INVALID_OBJECT_PARENT;
            }
            if !self.parent_depth_ok(request.root, parent.handle) {
                return status::INVALID_OBJECT_PARENT;
            }
        }
        if request.class == 0x83de && !caller.is_kernel() {
            let st = self.debugger_target(caller, request.root, params);
            if st != status::OK {
                return st;
            }
        }
        // clientAssignResourceHandle (_nv019503rm).
        let handle = if request.new == 0 {
            match self.generate_resource_handle(client_slot) {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if request.new == request.root
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(&request.new)
            {
                return status::INVALID_OBJECT_HANDLE;
            }
            if self.object_exists(request.root, request.new) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.new
        };
        request.new = handle;
        let Some(slot) = self.alloc_resource_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        // The constructor's internal children (`Scope::internal`) are granted only while an empty table slot and its
        // pending-free-list entry are already held for each one: both are taken here, before the constructor runs,
        // so every child it is granted can be inserted once it has succeeded. Without room for all it may ask for it is
        // refused its first child, as for a full table.
        let child_room = self.reserve_internal_children();
        let resource = Resource::new(
            request.root,
            handle,
            parent.map_or(request.root, |parent| parent.handle),
            request.class,
            descriptor.internal_class,
            descriptor.free_priority != 0,
        );
        let clients = &self.clients;
        let owner_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| client.owner)
        };
        let isolation_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| {
                    if client.pid != 0 {
                        u64::from(client.pid)
                    } else {
                        client.owner
                    }
                })
        };
        // Internal allocations of the constructor: handles come from the client's
        // generator (`_nv019538rm`), in the order the constructor asks.
        let generator = core::cell::Cell::new(
            self.clients[client_slot].map_or(client.generator, |entry| entry.generator),
        );
        let pending = core::cell::Cell::new([(0u32, 0u32, 0u32); INTERNAL_PER_REQUEST]);
        let count = core::cell::Cell::new(0usize);
        let depth_exceeded = core::cell::Cell::new(false);
        let resources = &self.resources;
        let res_index = &self.res_index;
        let max_tries = resources.len() + INTERNAL_PER_REQUEST + 1;
        let outer = Some((handle, resource.parent));
        let internal = |parent: u32, class: u32| {
            let used_count = count.get();
            if used_count >= child_room {
                return None;
            }
            let mut list = pending.get();
            if !self.parent_depth_ok_with(request.root, parent, outer, &list[..used_count]) {
                depth_exceeded.set(true);
                return None;
            }
            let mut tries = 0;
            let found = loop {
                let candidate = RESOURCE_HANDLE_BASE + generator.get() % RESOURCE_HANDLE_COUNT;
                generator.set(generator.get().wrapping_add(1));
                let used = candidate == handle
                    || list[..used_count].iter().any(|&(ph, _, _)| ph == candidate)
                    || if res_index.is_active() {
                        res_index
                            .find(request.root, candidate, |s| {
                                resources[s].is_some_and(|resource| {
                                    resource.client == request.root && resource.handle == candidate
                                })
                            })
                            .is_some()
                    } else {
                        resources.iter().flatten().any(|resource| {
                            resource.client == request.root && resource.handle == candidate
                        })
                    };
                if !used {
                    break candidate;
                }
                tries += 1;
                if tries > max_tries {
                    return None;
                }
            };
            list[used_count] = (found, parent, class);
            pending.set(list);
            count.set(used_count + 1);
            Some(found)
        };
        let scope = Scope {
            caller,
            owner_of: &owner_of,
            isolation_of: &isolation_of,
            internal: &internal,
        };
        let constructed = objects.construct(&resource.object(), descriptor, params, &scope);
        let (generator, pending, count, depth_exceeded) = (
            generator.get(),
            pending.get(),
            count.get(),
            depth_exceeded.get(),
        );
        if let Some(entry) = self.clients[client_slot].as_mut() {
            entry.generator = generator;
        }
        if constructed != status::OK {
            // An internal child the failed constructor left in place under an object that exists (not the failed
            // object, nor a child of it) is recorded as on success: its handle stays taken and its parent frees it.
            for (child, parent, class) in pending.iter().take(count) {
                let Some(descriptor) = resources::lookup(*class) else {
                    continue;
                };
                let child = ObjectRef {
                    client: request.root,
                    handle: *child,
                    parent: *parent,
                    class: *class,
                    internal_class: descriptor.internal_class,
                };
                if *parent == handle
                    || !self.object_exists(request.root, *parent)
                    || !objects.keeps_internal_child(&child)
                {
                    continue;
                }
                // Room was held for every granted child, so a slot after the hint is free; without one the child is
                // destroyed rather than left without a record.
                let Some(child_slot) = self.resources.alloc_slot() else {
                    objects.destruct(&child);
                    continue;
                };
                self.insert_resource_at(
                    child_slot,
                    Resource::new(
                        request.root,
                        child.handle,
                        child.parent,
                        child.class,
                        child.internal_class,
                        descriptor.free_priority != 0,
                    ),
                );
            }
            // the slot `alloc_resource_slot` took stays empty: the next allocation takes it again
            self.resources.release_empty(slot);
            return if depth_exceeded && constructed == status::INSUFFICIENT_RESOURCES {
                status::INVALID_OBJECT_PARENT
            } else {
                constructed
            };
        }
        self.insert_resource_at(slot, resource);
        for (handle, parent, class) in pending.iter().take(count) {
            // Room was held for every granted child; a class without a record (no constructor asks for one) or a
            // slot gone missing is not skipped: the new object and the children inserted so far are freed again,
            // its destructor undoing what the constructor did, and the allocation fails.
            let child = resources::lookup(*class).zip(self.resources.alloc_slot());
            let Some((descriptor, child_slot)) = child else {
                self.build_free_order(request.root, Some(slot), objects);
                self.destroy_listed(Some(slot), objects);
                return status::INSUFFICIENT_RESOURCES;
            };
            self.insert_resource_at(
                child_slot,
                Resource::new(
                    request.root,
                    *handle,
                    *parent,
                    *class,
                    descriptor.internal_class,
                    descriptor.free_priority != 0,
                ),
            );
        }
        status::OK
    }

    /// Holds room for the internal children of the constructor about to run: [`INTERNAL_PER_REQUEST`] empty table slots
    /// after the slab's free hint (the ones `alloc_slot` takes next, without growing), and the pending-free list for as
    /// many entries as the table then has slots (the invariant of [`Self::alloc_resource_slot`]). The list room for the
    /// table as it will be is taken first, so the table grows only with its list room held and a failure changes
    /// nothing later allocations depend on. All or nothing: `INTERNAL_PER_REQUEST` children (the most one constructor
    /// asks for) when that room is held, else 0, so a constructor that needs none is never refused for want of it.
    /// A constructor is therefore either granted every child it asks for or refused at its first request, before it has
    /// changed any existing object on the strength of an earlier grant (a channel that turned an existing group legacy
    /// with two shares and was then refused its physical channel would leave the group holding shares nobody recorded).
    fn reserve_internal_children(&mut self) -> usize {
        let need = INTERNAL_PER_REQUEST;
        let grow = need - self.resources.free_after_hint(need);
        if !self.reserve_free_lists(self.resources.len() + grow) {
            return 0;
        }
        if !self.resources.grow_after_hint(need) {
            return 0;
        }
        need
    }

    /// Inserts a lightweight mirror `Resource` for an object that GSP-RM already allocated
    /// (e.g. R620 channel groups `0xa06c`, context shares `0x9067`, and GPFIFO channels
    /// `0xc36f..=0xcb6f` whose R620 alloc-param sizes differ from R580's table) without
    /// re-running R580 parameter-size validation or modifying user params.
    pub fn insert_gsp_mirror(
        &mut self,
        caller: &Caller,
        root: u32,
        parent: u32,
        handle: u32,
        class: u32,
    ) -> NvStatus {
        let Some(descriptor) = resources::lookup(class).or_else(|| {
            matches!(class, 0xc76f | 0xcb6f)
                .then(|| resources::lookup(0xc56f))
                .flatten()
        }) else {
            return status::INVALID_CLASS;
        };
        let Some(client_slot) = self.client_slot(root) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        if !self.slot_owned_by(client_slot, caller.owner) {
            return status::INVALID_CLIENT;
        }
        let Some(parent_obj) = self.object(root, parent) else {
            return status::OBJECT_NOT_FOUND;
        };
        if is_childless_class(parent_obj.class)
            || (!descriptor.any_parent && !descriptor.parents.contains(&parent_obj.internal_class))
        {
            return status::INVALID_OBJECT_PARENT;
        }
        if !self.parent_depth_ok(root, parent_obj.handle) {
            return status::INVALID_OBJECT_PARENT;
        }
        if handle == 0 || handle == root || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(&handle) {
            return status::INVALID_OBJECT_HANDLE;
        }
        if self.object_exists(root, handle) {
            return status::INSERT_DUPLICATE_NAME;
        }
        let Some(slot) = self.alloc_resource_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        self.insert_resource_at(
            slot,
            Resource::new(
                root,
                handle,
                parent_obj.handle,
                class,
                descriptor.internal_class,
                descriptor.free_priority != 0,
            ),
        );
        status::OK
    }

    /// A free slot for a new resource, with room in the pending-free list for as many entries as the resource table
    /// then has slots (the list only grows; `build_free_order` clears it without freeing). A pending-free list holds each live resource at most once, so every later free (a subtree, a
    /// client) builds its whole list without allocating: stock prepends list nodes that already exist and its free
    /// cannot omit one for want of memory, and neither can this one. The list room is taken before the table may grow
    /// (`alloc_slot` appends at most one slot), so the table never gets longer than its list covers; without room for
    /// one more, an empty slot the list already covers is still taken. `None` (the allocation fails with
    /// `NV_ERR_INSUFFICIENT_RESOURCES`, as for a full table) when neither can be had; nothing changes then.
    fn alloc_resource_slot(&mut self) -> Option<usize> {
        if self.reserve_free_lists(self.resources.len() + 1) {
            return self.resources.alloc_slot();
        }
        if !self.reserve_free_lists(self.resources.len()) {
            return None;
        }
        self.resources.alloc_slot_in_place()
    }

    /// Room for `total` entries in the pending-free list and in the early-free selection, which lists a subset of
    /// one pending-free list. Both or the allocation is refused, so neither a free nor the GSP-RM pre-free step before
    /// it can find a list shorter than the table.
    fn reserve_free_lists(&mut self, total: usize) -> bool {
        self.order.reserve_total(total)
            && self.free_roots.reserve_total(total)
            && self.deferred_nested.reserve_total(total)
    }

    fn list_len(&self) -> usize {
        self.order.len()
    }
    /// listRemove + listPrependExisting on the pending-free list.
    fn move_to_front(&mut self, slot: usize) {
        let end = match self
            .order
            .as_slice()
            .iter()
            .position(|entry| *entry == slot)
        {
            Some(position) => position,
            None => {
                if !self.order.try_push(slot) {
                    return;
                }
                self.order.len() - 1
            }
        };
        // black_box: a plain shift loop is lowered to memmove, which the kernel build of
        // this crate cannot link.
        let mut index = end;
        while index > 0 {
            self.order[index] = core::hint::black_box(self.order[index - 1]);
            index -= 1;
        }
        self.order[0] = slot;
    }
    /// The next child of `parent` after `after` in the child map's order: NVOC class id,
    /// then handle.
    fn next_child(&self, client: u32, parent: u32, after: Option<(u32, u32)>) -> Option<usize> {
        let mut best: Option<(usize, (u32, u32))> = None;
        for (slot, entry) in self.resources.iter().enumerate() {
            let Some(resource) = entry else { continue };
            if resource.client != client || resource.parent != parent {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if after.is_some_and(|after| key <= after) {
                continue;
            }
            if best.is_none_or(|(_, best_key)| key < best_key) {
                best = Some((slot, key));
            }
        }
        best.map(|(slot, _)| slot)
    }
    /// The next live (non-invalidated) dependant of `object` after `after` in
    /// `(internal_class, handle)` order (`depRefMap`).
    fn next_dependant<O: Objects>(
        &self,
        object: &ObjectRef,
        after: Option<(u32, u32)>,
        objects: &O,
    ) -> Option<usize> {
        let mut entries = self.resources.iter().enumerate();
        // Avoid ordering work until the first matching dependant is found.
        let (first_slot, first) = if let Some(after) = after {
            entries.find_map(|(slot, entry)| {
                let resource = entry.as_ref()?;
                (resource.client == object.client
                    && !resource.invalidated
                    && (resource.internal_class, resource.handle) > after
                    && objects.depends_on(&resource.object(), object))
                .then_some((slot, resource))
            })?
        } else {
            entries.find_map(|(slot, entry)| {
                let resource = entry.as_ref()?;
                (resource.client == object.client
                    && !resource.invalidated
                    && objects.depends_on(&resource.object(), object))
                .then_some((slot, resource))
            })?
        };
        let mut best = (first_slot, (first.internal_class, first.handle));
        for (slot, entry) in entries {
            let Some(resource) = entry else { continue };
            if resource.client != object.client || resource.invalidated {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if key < best.1
                && after.is_none_or(|after| key > after)
                && objects.depends_on(&resource.object(), object)
            {
                best = (slot, key);
            }
        }
        Some(best.0)
    }
    /// `clientUpdatePendingFreeList(target, move)`: prepends `slot` (or moves it to the
    /// front when `move_to_front`), then recurses on its children in `(internal_class,
    /// handle)` order and its live dependants in `(internal_class, handle)` order.
    fn update_pending<O: Objects>(
        &mut self,
        slot: usize,
        move_to_front: bool,
        objects: &O,
        depth: u8,
    ) {
        if depth >= MAX_WALK_DEPTH {
            return;
        }
        let Some(current) = self.resources[slot] else {
            return;
        };
        let present = self.order.as_slice().contains(&slot);
        if !present || move_to_front {
            self.move_to_front(slot);
        }
        let object = current.object();
        if current.child_count > 0 {
            let mut after = None;
            while let Some(child) = self.next_child(current.client, current.handle, after) {
                let child_res = self.resources[child].expect("slot is live");
                after = Some((child_res.internal_class, child_res.handle));
                self.update_pending(child, true, objects, depth + 1);
            }
        }
        if objects.may_have_dependants(&object) {
            let mut after = None;
            while let Some(dep) = self.next_dependant(&object, after, objects) {
                let dep_res = self.resources[dep].expect("slot is live");
                after = Some((dep_res.internal_class, dep_res.handle));
                self.update_pending(dep, true, objects, depth + 1);
            }
        }
    }
    /// Builds the pending-free list for `target` (a resource slot) or, with `None`, for
    /// every resource of `client`: serverFreeResourceTree's clientUpdatePendingFreeList and
    /// the RmClient post-processing `rmclientPostProcessPendingFreeList`, which moves each
    /// high-priority resource (class record `freePriority` 1) and its subtree to the front.
    fn build_free_order<O: Objects>(&mut self, client: u32, target: Option<usize>, objects: &O) {
        self.order.clear();
        match target {
            Some(slot) => self.update_pending(slot, false, objects, 0),
            None => {
                let mut after = None;
                while let Some(child) = self.next_child(client, client, after) {
                    let resource = self.resources[child].expect("slot is live");
                    after = Some((resource.internal_class, resource.handle));
                    self.update_pending(child, true, objects, 0);
                }
            }
        }
        // The walk visits the list as it stood before each move; a moved entry lands in
        // front of the walk, so visiting by handle of the remembered successor is exact.
        let mut position = 0;
        while position < self.list_len() {
            let slot = self.order[position];
            let next = if position + 1 < self.list_len() {
                Some(self.order[position + 1])
            } else {
                None
            };
            if target.is_some_and(|target| target == slot) {
                break;
            }
            if self.resources[slot].is_some_and(|resource| resource.high_priority) {
                self.update_pending(slot, true, objects, 0);
            }
            let Some(next_slot) = next else {
                break;
            };
            position = self
                .order
                .as_slice()
                .iter()
                .position(|entry| *entry == next_slot)
                .unwrap_or(self.order.len());
        }
    }

    /// Whether `slot` is `ancestor` or a descendant of `ancestor` in the parent tree.
    fn is_in_subtree(&self, slot: usize, ancestor: usize) -> bool {
        if slot == ancestor {
            return true;
        }
        let Some(root) = self.resources[ancestor] else {
            return false;
        };
        let mut current = self.resources[slot];
        for _ in 0..MAX_WALK_DEPTH {
            let Some(res) = current else {
                return false;
            };
            if res.client != root.client {
                return false;
            }
            if res.parent == root.handle {
                return true;
            }
            if res.parent == res.client || res.parent == 0 {
                return false;
            }
            current = self
                .resource_slot(res.client, res.parent)
                .and_then(|parent_slot| self.resources[parent_slot]);
        }
        false
    }

    /// `NV_ESC_RM_FREE`. The `hObjectParent` field of NVOS00 is not passed on by the
    /// original thunk `_nv000641rm` and is not looked at here.
    pub fn free<O: Objects>(
        &mut self,
        caller: &Caller,
        root: u32,
        object: u32,
        objects: &mut O,
    ) -> Freed {
        let fail = |status| Freed {
            status,
            client: false,
        };
        let (client_slot, target) = match self.free_target(Some(caller.owner), root, object) {
            Ok(target) => target,
            Err(status) => return fail(status),
        };
        let Some(slot) = target else {
            self.free_client(client_slot, objects);
            return Freed {
                status: status::OK,
                client: true,
            };
        };
        self.build_free_order(root, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
        fail(status::OK)
    }

    fn destroy_listed<O: Objects>(&mut self, target: Option<usize>, objects: &mut O) {
        let deferred_from = self.deferred_nested.len();
        let len = self.order.len();
        for position in 0..len {
            let slot = self.order[position];
            let Some(resource) = self.resources[slot] else {
                continue;
            };
            let object = resource.object();
            let real_free = self.is_freed(slot, target);
            let nested = objects.nested_free(&object);
            if real_free {
                let _ = self.remove_resource_at(slot);
            } else if let Some(entry) = self.resources[slot].as_mut() {
                entry.invalidated = true;
            }
            objects.destruct(&object);
            if let Some(nested_handle) = nested {
                if let Some(nested_slot) = self.resource_slot(object.client, nested_handle) {
                    // If the nested handle is already on our pending list after `position`
                    // (e.g. a group's 0x90 child freed by 0x93 while invalidating a TSG),
                    // destroy and remove it right here so it is gone on later frees.
                    let in_list = self.order.as_slice()[position + 1..].contains(&nested_slot);
                    if in_list {
                        if let Some(nested_res) = self.remove_resource_at(nested_slot) {
                            objects.destruct(&nested_res.object());
                        }
                    } else if target.is_some()
                        // Against the whole list: an outer frame may have queued it already.
                        && !self
                            .deferred_nested
                            .as_slice()
                            .contains(&(object.client, nested_handle))
                    {
                        // Outside the target's list (e.g. a device-parented channel's
                        // RM-allocated 0xa06c group): free after this list completes. The room
                        // is reserved with the resource table's, so the push cannot fail.
                        let pushed = self
                            .deferred_nested
                            .try_push((object.client, nested_handle));
                        debug_assert!(pushed);
                    }
                }
            }
        }
        // Each nested free builds its own list (reusing `order`) and drains only what it adds.
        while self.deferred_nested.len() > deferred_from {
            let Some((client, handle)) = self.deferred_nested.pop() else {
                break;
            };
            self.free_object(client, handle, objects);
        }
    }

    /// Whether the pending-free list of a whole-client free holds every resource of `client`. It holds each at most
    /// once and only resources of `client` (dependants are the client's own), so the counts tell.
    fn lists_every_resource_of(&self, client: u32) -> bool {
        self.resources
            .iter()
            .flatten()
            .filter(|resource| resource.client == client)
            .count()
            == self.order.len()
    }

    fn free_client<O: Objects>(&mut self, client_slot: usize, objects: &mut O) {
        let client = self.clients[client_slot].expect("client slot is live");
        // The list has room for every resource (`alloc_resource_slot`). What the walk's depth limit left out lies below
        // a listed resource, so it goes first, children first; the sweep after the list destroys anything left. A list
        // that holds every resource of the client (the usual case) leaves nothing for either: the listed free destroys
        // all of it, so neither searches the table.
        self.build_free_order(client.handle, None, objects);
        let complete = self.lists_every_resource_of(client.handle);
        if !complete {
            self.destroy_unlisted(client.handle, true, objects);
        }
        self.destroy_listed(None, objects);
        if !complete {
            self.destroy_unlisted(client.handle, false, objects);
        }
        objects.destruct(&ObjectRef {
            client: client.handle,
            handle: client.handle,
            parent: 0,
            class: ROOT_CLASS,
            internal_class: CLIENT_CLASS_ID,
        });
        self.clients[client_slot] = None;
        // `clientFreeAccessBackRefs_IMPL` on every object's list and every client's ([`SharePolicy::forget_client`])
        for idx in 0..self.share_policies.len() {
            if self.share_policies[idx]
                .as_mut()
                .is_some_and(|e| e.policy.forget_client(client.handle))
            {
                self.share_policies.clear_slot(idx);
            }
        }
        for other in self.clients.as_mut_slice().iter_mut().flatten() {
            other.share.remove_client(client.handle);
        }
    }

    /// Destroys resources of `client` that its free list does not hold, children first. The walk that builds the list
    /// stops 16 levels deep, which a chain of `any_parent` classes can pass. With `unlisted_only`, before the listed
    /// free: only the resources the list left out, which are all below a listed one, so they go before their listed
    /// ancestors. Without it, after the listed free: whatever is still in the table, so a later client with the same
    /// handle sees none of it.
    ///
    /// One pass over the table: each childless resource goes, then each ancestor its removal leaves childless, up to
    /// the first one that keeps a child or is listed. A resource whose children are counted but cannot be found is
    /// left by that pass; those go afterwards, leaves first.
    fn destroy_unlisted<O: Objects>(&mut self, client: u32, unlisted_only: bool, objects: &mut O) {
        for start in 0..self.resources.len() {
            let mut next = Some(start);
            while let Some(slot) = next {
                if !self.unlisted_leaf(slot, client, unlisted_only) {
                    break;
                }
                let Some(resource) = self.remove_resource_at(slot) else {
                    break;
                };
                objects.destruct(&resource.object());
                next = self.resource_slot(client, resource.parent);
            }
        }
        loop {
            let mut any = None;
            let mut leaf = None;
            for (slot, entry) in self.resources.iter().enumerate() {
                let Some(resource) = entry else {
                    continue;
                };
                if resource.client != client
                    || (unlisted_only && self.order.as_slice().contains(&slot))
                {
                    continue;
                }
                any.get_or_insert(slot);
                if resource.child_count == 0 {
                    leaf = Some(slot);
                    break;
                }
            }
            let Some(slot) = leaf.or(any) else {
                return;
            };
            if let Some(resource) = self.remove_resource_at(slot) {
                objects.destruct(&resource.object());
            }
        }
    }

    /// Whether `slot` holds a childless resource of `client` that [`Self::destroy_unlisted`] takes (with
    /// `unlisted_only`, one its free list does not hold).
    fn unlisted_leaf(&self, slot: usize, client: u32, unlisted_only: bool) -> bool {
        self.resources[slot].is_some_and(|resource| {
            resource.client == client
                && resource.child_count == 0
                && !(unlisted_only && self.order.as_slice().contains(&slot))
        })
    }

    /// Frees `handle` of `client` and its subtree whoever asks: the adapter of the GPU the
    /// object is bound to is being shut down (public `RmShutdownAdapter`, which deletes the
    /// devices of every client on that GPU before it detaches it).
    pub fn free_object<O: Objects>(&mut self, client: u32, handle: u32, objects: &mut O) -> bool {
        let Some(slot) = self.resource_slot(client, handle) else {
            return false;
        };
        self.build_free_order(client, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
        true
    }

    /// In pending-free-list order, the high-priority resources (class record `freePriority` 1)
    /// whose parent is not high-priority, below `handle` (`handle == client`: in the whole client),
    /// that a free of `handle` through file `owner` (`None`: any) would free. Invalidated dependants
    /// outside the subtree are not listed. Changes nothing but the scratch lists, which a free
    /// rebuilds: the caller frees them from the returned selection, which no free changes. The
    /// selection is complete without allocating: every resource slot comes with room for it
    /// ([`Self::alloc_resource_slot`]), as for the pending-free list it is taken from.
    pub fn high_priority_free_roots<O: Objects>(
        &mut self,
        owner: Option<u64>,
        client: u32,
        handle: u32,
        objects: &O,
    ) -> &[u32] {
        self.free_roots.clear();
        let Ok((_, target)) = self.free_target(owner, client, handle) else {
            return self.free_roots.as_slice();
        };
        self.build_free_order(client, target, objects);
        for position in 0..self.order.len() {
            let slot = self.order[position];
            if target == Some(slot) {
                break;
            }
            let Some(resource) = self.resources[slot] else {
                continue;
            };
            if !resource.high_priority || !self.is_freed(slot, target) {
                continue;
            }
            let parent_high = self
                .resource_meta(resource.client, resource.parent)
                .is_some_and(|(_, _, high)| high);
            // never short: the selection has the room of the list it is taken from
            if !parent_high && !self.free_roots.try_push(resource.handle) {
                break;
            }
        }
        self.free_roots.as_slice()
    }

    /// Whether `slot` holds a client allocated through file `owner`.
    fn slot_owned_by(&self, slot: usize, owner: u64) -> bool {
        self.clients[slot].is_some_and(|client| client.owned_by(owner))
    }

    /// What a free of `handle` (`handle == client`: the whole client) through file `owner` (`None`: any) frees: the
    /// client's slot and the resource's (`None`: the whole client). `Err` is the status [`Self::free`] returns
    /// instead; a handle that is not a resource is `OK` (compatibility mode of
    /// serverFreeResourceTreeLockAndFindResource).
    fn free_target(
        &self,
        owner: Option<u64>,
        client: u32,
        handle: u32,
    ) -> Result<(usize, Option<usize>), NvStatus> {
        let Some(client_slot) = self.client_slot(client) else {
            return Err(status::INVALID_OBJECT_HANDLE);
        };
        if owner.is_some_and(|owner| !self.slot_owned_by(client_slot, owner)) {
            return Err(status::INVALID_CLIENT);
        }
        if handle == client {
            return Ok((client_slot, None));
        }
        match self.resource_slot(client, handle) {
            Some(slot) => Ok((client_slot, Some(slot))),
            None => Err(status::OK),
        }
    }

    /// Whether a free of `target` (`None`: the whole client) frees the listed `slot`, rather than
    /// only invalidating it as a dependant outside the subtree.
    fn is_freed(&self, slot: usize, target: Option<usize>) -> bool {
        target.is_none_or(|ancestor| self.is_in_subtree(slot, ancestor))
    }

    /// Frees every client that was allocated through `owner` (`rm_cleanup_file_private`).
    /// Returns how many clients were freed.
    pub fn close_owner<O: Objects>(&mut self, owner: u64, objects: &mut O) -> usize {
        let mut freed = 0;
        for slot in 0..self.clients.len() {
            if self.slot_owned_by(slot, owner) {
                self.free_client(slot, objects);
                freed += 1;
            }
        }
        freed
    }

    /// Reassigns `client_handle`'s owning file token (used when remote GSP teardown fails on
    /// close so local memory objects and DMA mappings stay pinned under a retired owner).
    pub fn set_client_owner(&mut self, client_handle: u32, new_owner: u64) -> bool {
        let Some(slot) = self.client_slot(client_handle) else {
            return false;
        };
        if let Some(client) = self.clients[slot].as_mut() {
            client.owner = new_owner;
            true
        } else {
            false
        }
    }

    /// Frees a single client by handle regardless of owner (used to retire retained GSP
    /// clients once firmware confirms free or hardware teardown quiesces the GPU).
    pub fn free_client_by_handle<O: Objects>(
        &mut self,
        client_handle: u32,
        objects: &mut O,
    ) -> bool {
        let Some(slot) = self.client_slot(client_handle) else {
            return false;
        };
        self.free_client(slot, objects);
        true
    }

    /// The checks of `_rmapiRmControl` that precede the parameter copy.
    pub fn control_plan(&self, caller: &Caller, request: &Control) -> ControlPlan {
        if is_null_command(request.cmd) {
            return ControlPlan::Done(status::OK);
        }
        if request.flags & CONTROL_FLAGS_REJECTED != 0 {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // Deprecated command: _nv014199rm hands it to a converter that copies its own
            // 40-byte structure whatever size the caller declared.
            if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
                return ControlPlan::Done(status::NOT_SUPPORTED);
            }
            if !request.pointer_nonnull {
                return ControlPlan::Done(status::INVALID_ARGUMENT);
            }
            return ControlPlan::Copy(40);
        }
        let Some(slot) = self.client_slot(request.client) else {
            return ControlPlan::Done(status::INVALID_CLIENT);
        };
        if !self.slot_owned_by(slot, caller.owner) {
            return ControlPlan::Done(status::INVALID_CLIENT);
        }
        // a GSS-legacy command of the 615 interface goes to GSP-RM before any table lookup
        // (`RmDeprecatedGetControlHandler` -> `RmGssLegacyRpcCmd`): an exported row of it sizes nothing
        let table_sized = !abi::gss_legacy(abi::current(), request.cmd);
        if (table_sized
            && control_info(request.cmd).is_some_and(|method| {
                method.param_size != request.params_size
                    && !extra_control_size_matches(request.cmd, request.params_size)
            }))
            || (request.params_size != 0) != request.pointer_nonnull
        {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        ControlPlan::Copy(request.params_size as usize)
    }

    /// `NV_ESC_RM_CONTROL`. `params` holds the bytes [`Self::control_plan`] asked for.
    /// `writes` receives the string copies of 0x101, to be performed by the adapter.
    pub fn control<O: Objects, S: SystemView>(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
        system: &S,
        objects: &mut O,
        writes: &mut UserWrites,
    ) -> NvStatus {
        self.control_with_version(
            caller,
            request,
            params,
            system,
            objects,
            writes,
            client::global_version_store(),
            None,
        )
    }

    /// [`Self::control`] with an explicit [`client::VersionStore`] and optional per-file
    /// negotiated driver version string for `0x101` and `0x13e`.
    #[allow(clippy::too_many_arguments)]
    pub fn control_with_version<O: Objects, S: SystemView>(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
        system: &S,
        objects: &mut O,
        writes: &mut UserWrites,
        version_store: &client::VersionStore,
        negotiated_version: Option<&[u8]>,
    ) -> NvStatus {
        writes.count = 0;
        writes.driver_version_len = 0;
        let expected = match self.control_plan(caller, request) {
            ControlPlan::Done(status) => return status,
            ControlPlan::Copy(size) => size,
        };
        if params.len() != expected {
            return status::INVALID_ARGUMENT;
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // The converter runs 0x13e on (hClient, hClient) with kernel credentials: the
            // client has to exist, the object handle and the calling file are not checked.
            if !self.client_exists(request.client) {
                return status::INVALID_CLIENT;
            }
            return client::build_version_with_version(
                params,
                writes,
                version_store,
                negotiated_version,
            );
        }
        // `embeddedParamCopyIn` checks NVENC UPDATE_INFO's timestamp buffer before the handle lookup and
        // skips kernel callers and serialized requests.
        if request.cmd == ctrl_ext10::CMD_CLS_A0BC_0101
            && !caller.is_kernel()
            && request.flags & CONTROL_FLAG_SERIALIZED == 0
            && ctrl_ext10::nvenc_update_info_entries(params).is_none()
        {
            return status::INVALID_ARGUMENT;
        }
        // It checks the lists of these two at the same place, for the same callers.
        let count = match request.cmd {
            ctrl_ext3::CMD_GPU_0123 => Some(0),
            ctrl_ext3::CMD_GPU_0124 => Some(4),
            _ => None,
        };
        if let (Some(count), 16) = (count, params.len()) {
            let count = crate::le::idx::u32(params, count);
            let list = crate::le::idx::u64(params, 8);
            let refused = if caller.is_kernel() || request.flags & CONTROL_FLAG_SERIALIZED != 0 {
                // stock divergence SD-124: `Node::nested_plan` does not map a longer list.
                list != 0 && count > abi::EMBEDDED_WORDS_MAX
            } else {
                abi::embedded_words_refused(count, list)
            };
            if refused {
                return status::INVALID_ARGUMENT;
            }
        }
        let object = match self.control_target(request.client, request.object) {
            Ok(object) => object,
            Err(status) => return status,
        };
        let synth;
        let mut converted = false;
        // the object's NVOC class in the active interface's tables (named by its external class: a few NVOC ids,
        // e.g. the event classes', differ between 580 and 615)
        let active = abi::current();
        let tables = abi::tables(active);
        let internal = match active {
            abi::Abi::R580 => object.internal_class,
            abi::Abi::Gmc => abi::resource_in(active, object.class)
                .map_or(object.internal_class, |d| d.internal_class),
        };
        let method = if let Some(method) = object_method(&tables, internal, request.cmd) {
            method
        } else if request.cmd == 0x0000_3d0f
            && object.internal_class == CLIENT_CLASS_ID
            && request.params_size == 4
        {
            &SYNTH_CMD_3D0F
        } else if ((request.cmd == crate::rmapi::gpu::CMD_BUS_INFO
            || request.cmd == crate::rmapi::gpu::CMD_BIOS_INFO
            || request.cmd == crate::rmapi::gpu::CMD_FB_INFO_V1)
            && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
            && request.params_size == 16)
            || (request.cmd == crate::rmapi::gpu::CMD_PCI_INFO_V2
                && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
                && request.params_size == 28)
            || (request.cmd == 0x80_1b01
                && object.class == crate::rmapi::gpu::CLASS_DEVICE
                && request.params_size == 16)
            || (request.cmd == 0x80_1c01
                && object.class == crate::rmapi::gpu::CLASS_DEVICE
                && request.params_size == 24)
            || (request.cmd == 0x2080_2002
                && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
                && request.params_size == 24)
        {
            // Deprecated v1 converter commands (not in NVOC_EXPORTED_METHOD_DEF):
            // 0x2080183c BUS_GET_PCI_INFO_V2 (28 B),
            // 0x20801802 BUS_GET_INFO, 0x20800802 BIOS_GET_INFO, 0x00801b01 MSENC_GET_CAPS,
            // 0x00801c01 NVDEC_GET_CAPS (`_nv012973rm`, 24 B),
            // 0x20802002 PERF_GET_LEVEL_INFO (`_nv012984rm`, 24 B).
            converted = true;
            synth = ControlMethod {
                class: object.internal_class,
                id: request.cmd,
                flags: 0,
                access_right: 0,
                param_size: request.params_size,
                handler: 0,
            };
            &synth
        } else {
            return status::NOT_SUPPORTED;
        };
        if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if !abi::native_body_applies(active, request.cmd, request.params_size) {
            return status::NOT_SUPPORTED;
        }
        // R610-only parameter sizes (and the 595 and 620 ones in `gsp_only_size`) are translated onto
        // the 580 layout by the GSP route
        // (`r620_translate::target_580_size`). A request that reaches a native (pre-GSP) body has
        // no translation: the 580 handler would answer OK in the 580 layout, which a 610 reader
        // cannot parse (for example `0x2080_a613` power status at `+0x1558`). Refuse it here
        // instead, keeping the plan admission that lets the GSP route translate it.
        let gsp_only_size = r610_resized_control(request.cmd) == Some(request.params_size)
            || (matches!(
                request.cmd,
                0x2080_852e | 0x2080_a618 | 0x2080_a61a | ctrl_ext4::CMD_CLK_90B0 | 0x2080_a0a8
            ) && r595_resized_control(request.cmd) == Some(request.params_size))
            // The 620 THERMAL_DEVICE_GET_INFO and 0x2080_a0f1 layouts are translated
            // only on the GSP route, like the R610 ones.
            || (matches!(request.cmd, 0x2080_8536 | 0x2080_a0f1)
                && r620_resized_control(request.cmd) == Some(request.params_size));
        if active == abi::Abi::R580
            && gsp_only_size
            && !control_info(request.cmd).is_some_and(|m| m.param_size == request.params_size)
        {
            return status::NOT_SUPPORTED;
        }
        // The flag checks of the original's control prologue (`_nv056312rm`): INTERNAL,
        // privilege flags, and access_right of the exported method. The deprecated v1
        // converters above have no exported method of their own; they keep their synthetic
        // descriptor's answer.
        if !converted {
            if let Err(status) = method.caller_check(caller.priv_level()) {
                return status;
            }
            if !caller.is_kernel()
                && let Err(status) = user_control_access(method, caller.admin)
            {
                return status;
            }
            // No MIG here: a MIG monitor client is let through only on a GSP-RM route that knows that MIG is on.
            if crate::rmapi::providers::kernel_rc::is_error_info_control(request.cmd)
                && !caller.is_kernel()
                && !caller.admin
            {
                return status::INSUFFICIENT_PERMISSIONS;
            }
        }
        if object.internal_class != CLIENT_CLASS_ID {
            return objects.control(&object, method, params);
        }
        match request.cmd {
            client::CMD_BUILD_VERSION_V2 => {
                client::build_version_v2_with_version(params, version_store, negotiated_version)
            }
            client::CMD_SYSTEM_CPU_INFO => client::system_cpu_info(system, params),
            client::CMD_FEATURES => client::features(system, params),
            client::CMD_ATTACHED_IDS => client::attached_ids(system, params),
            client::CMD_ID_INFO => client::id_info(system, params),
            client::CMD_DEVICE_IDS => client::device_ids(system, params),
            client::CMD_ID_INFO_V2 => client::id_info_v2(system, params),
            client::CMD_PROBED_IDS => client::probed_ids(system, params),
            client::CMD_ATTACH_IDS => client::attach_ids(system, params),
            client::CMD_ACTIVE_DEVICE_IDS => client::active_device_ids(system, params),
            client::CMD_GSYNC_ATTACHED_IDS => client::gsync_attached_ids(params),
            client::CMD_BOOST_GROUP_INFO => client::boost_group_info(params),
            client::CMD_GET_ACCOUNTING_STATE => client::get_accounting_state(system, params),
            client::CMD_GET_ACCOUNTING_PIDS => client::get_accounting_pids(system, params),
            client::CMD_GET_PROC_ACCOUNTING_INFO => {
                client::get_proc_accounting_info(system, params)
            }
            client::CMD_MEMOP_ENABLE => client::memop_enable(system, params),
            client::CMD_FABRIC_STATUS => client::fabric_status(system, params),
            client::CMD_P2P_GET_CAPS_V2 | client::CMD_P2P_GET_CAPS_V2_EXT => {
                client::p2p_get_caps_v2(system, params)
            }
            client::CMD_P2P_CAPS_MATRIX => client::p2p_caps_matrix(system, params),
            client::CMD_DETACH_IDS => client::detach_ids(system, params),
            client::CMD_GET_PCI_INFO => client::get_pci_info(system, params),
            client::CMD_QUERY_DRAIN_STATE => client::query_drain_state(system, params),
            client::CMD_WAIT_ATTACH_NODES => client::wait_attach_nodes(system, params),
            client::CMD_SET_INHERITED_SHARE_POLICY => {
                let slot = self
                    .client_slot(request.client)
                    .expect("checked by the plan");
                let (left, rest) = self.clients.as_mut_slice().split_at_mut(slot);
                let (cur, right) = rest.split_at_mut(1);
                let entry = cur[0].as_mut().expect("client slot is live");
                let cur_handle = entry.handle;
                entry.share.set_inherited(request.client, params, |handle| {
                    handle == cur_handle
                        || left.iter().flatten().any(|c| c.handle == handle)
                        || right.iter().flatten().any(|c| c.handle == handle)
                })
            }
            // R620 OS-Unix client control `NV0000_CTRL_CMD_OS_UNIX_MEMACCT_GET_IMPL` (4 bytes):
            // explicitly report `NV0000_CTRL_OS_UNIX_MEMACCT_IMPL_NONE` (0).
            0x0000_3d0f => {
                if params.len() < 4 {
                    return status::INVALID_PARAM_STRUCT;
                }
                params[0..4].copy_from_slice(&0u32.to_le_bytes());
                status::OK
            }
            // The other RmClientResource commands have no body yet, unless the class
            // table answers them from its objects.
            _ => objects.client_control(request.client, request.cmd, params),
        }
    }
}

impl Resource {
    fn object(&self) -> ObjectRef {
        ObjectRef {
            client: self.client,
            handle: self.handle,
            parent: self.parent,
            class: self.class,
            internal_class: self.internal_class,
        }
    }
}

#[cfg(test)]
mod dependant_order_tests {
    extern crate std;
    use super::*;
    use core::cell::Cell;
    use std::vec::Vec;

    struct Probe<'a> {
        handles: &'a [u32],
        calls: Cell<usize>,
    }
    impl Objects for Probe<'_> {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, _: &ObjectRef) {}
        fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn depends_on(&self, candidate: &ObjectRef, _: &ObjectRef) -> bool {
            self.calls.set(self.calls.get() + 1);
            self.handles.contains(&candidate.handle)
        }
    }

    #[test]
    fn dependant_selection_preserves_order_and_skips_ineligible_queries() {
        let mut server = Server::<4, 0>::new();
        let mut expected = Vec::new();
        let mut handles = Vec::new();
        for i in 0..128u32 {
            let slot = server.resources.alloc_slot().unwrap();
            let resource = Resource {
                instance_id: u64::from(i),
                client: if i % 11 == 0 { 2 } else { 1 },
                handle: i + 1,
                parent: 1,
                class: 0x80,
                internal_class: i % 7,
                high_priority: false,
                invalidated: i % 13 == 0,
                share_modified: false,
                child_count: 0,
            };
            if i % 17 == 0 {
                continue;
            }
            server.resources[slot] = Some(resource);
            if i % 3 == 0 {
                handles.push(resource.handle);
                if resource.client == 1 && !resource.invalidated {
                    expected.push(((resource.internal_class, resource.handle), slot));
                }
            }
        }
        expected.sort_unstable_by_key(|e| e.0);
        let object = ObjectRef {
            client: 1,
            handle: 999,
            parent: 1,
            class: 0x80,
            internal_class: 0,
        };
        let probe = Probe {
            handles: &handles,
            calls: Cell::new(0),
        };
        let live = server
            .resources
            .iter()
            .flatten()
            .filter(|r| r.client == 1 && !r.invalidated)
            .count();
        let mut after = None;
        for &(key, slot) in &expected {
            assert_eq!(server.next_dependant(&object, after, &probe), Some(slot));
            after = Some(key);
        }
        assert_eq!(server.next_dependant(&object, after, &probe), None);
        assert!(probe.calls.get() < live * (expected.len() + 1));
        probe.calls.set(0);
        assert_eq!(
            server.next_dependant(&object, Some((u32::MAX, u32::MAX)), &probe),
            None
        );
        assert_eq!(probe.calls.get(), 0);
    }
}
