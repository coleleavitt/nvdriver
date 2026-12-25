//! GV100 PMU command and message transport over queues in the PMU surface.
//!
//! After the light-secure start the PMU and the driver exchange fixed-size
//! elements that live in the surface the driver allocated (framebuffer
//! memory, see `pmu_ls_start`), not in Falcon data memory:
//!
//! | queue | logical | position registers     | elements   | surface offset |
//! |-------|---------|------------------------|------------|----------------|
//! | HPQ   | 0       | head 0x10a800          | 16 x 0x800 | 0x200          |
//! | LPQ   | 1       | head 0x10a804          | 16 x 0x800 | 0x8200         |
//! | MSGQ  | 2       | head 0x10a4c8, tail 0x10a4cc | 16 x 0x40 | 0x10200  |
//!
//! Original functions reproduced: the transport's message function
//! _nv052433rm (INIT branch with _nv051847rm and _nv052416rm; reply branch
//! with _nv028644rm and the queue functions _nv013398rm, _nv013399rm,
//! _nv013410rm, _nv013403rm, _nv013384rm), the synchronous request
//! _nv052461rm with the post _nv052441rm, and the light-secure manager's
//! Falcon request _nv043191rm -> _nv016743rm (region command, bootstrap
//! command).  The wait is the polling wait of _nv052635rm: one interrupt
//! service pass per iteration, under the caller's locks.
//!
//! The reader applies the original's checks in the original's order (see
//! `Transport::receive`); a message the original rejects stays in the queue,
//! as it does there.  Event messages are classified and counted as in
//! `pmu_events` and handed to the provider (`Io::event`); a provider that
//! does not implement the two event functions refuses them.  Requests go to
//! either command queue (`execute_on`); with `interrupt_entry` set every
//! wait pass runs the PMU class's interrupt service (`pmu_irq_service`)
//! instead of the message function alone.
//!
//! Not reproduced, and refused when met: a reply for an unknown sequence, a
//! message with unit 0 or with a length the original never gets past (it
//! reads the same element again without end), and the callback form of a
//! request.  A reply wait
//! of 0x65 cancels that sequence (`_nv028625rm`) and keeps its command
//! memory; a later request is a new sequence, and a late reply for the
//! cancelled one retires the slot without copying to the expired waiter.
//!
//! A command queue holds at most 15 unanswered commands.  As in the original
//! the tail is the driver's own (queue object +0xc0), not the PMU's tail
//! register: the post _nv013406rm marks an element in use, the retirement
//! _nv028653rm -> _nv013390rm clears the mark and moves the tail past every
//! free element, and the post refuses to publish while head + 1 is the tail
//! (_nv013395rm).  A cancelled command therefore keeps its element too.  On a
//! full queue the post waits with the request's own timeout (_nv052635rm at
//! line 0x4ea); on expiry nothing was published and the status is 0x65.  It
//! waits the same way for command memory that unanswered commands still hold
//! (_nv052001rm, line 0xc3).
//! The outer `Err` is a provider failure or one of these refusals; the inner
//! status is what the original returns.
use super::{
    pmu_command_memory::{Allocation, CommandMemory},
    pmu_events, pmu_irq_service,
    pmu_reply::{self, firmware_status},
    pmu_volt,
};
use core::sync::atomic::{AtomicU64, Ordering};
use nv_rs_abi::NvStatus;

static NEXT_TRANSPORT_ID: AtomicU64 = AtomicU64::new(1);

/// `RM_PMU_UNIT_FAN` (`0x12`; stock `580.178.04` `_nv013281rm`).
pub const PMU_UNIT_FAN: u8 = 0x12;
/// Board object classes of `RM_PMU_UNIT_FAN` (`_nv027043rm`, `_nv027079rm`).
const PMU_CLASS_FAN_COOLER: u8 = 0x16;
const PMU_CLASS_FAN_POLICY: u8 = 0x17;
/// `RM_PMU_RPC_ID_FAN_LOAD` (`0x01`; stock `580.178.04` `_nv013281rm`).
const PMU_FUNC_FAN_LOAD: u8 = 0x01;
/// Wire payload size (`0x14` bytes) of `RM_PMU_RPC_STRUCT_FAN_LOAD` (`_nv013281rm`).
const PMU_RPC_SIZE_FAN_LOAD: usize = 0x14;

/// Builds the 20-byte (`0x14`) `RM_PMU_UNIT_FAN` (`0x12`) `RM_PMU_RPC_ID_FAN_LOAD` (`0x01`)
/// RPC payload (`bLoad` at `+0x10`; stock `580.178.04` `_nv013281rm`).
const fn build_pmu_fan_load_rpc(load: bool) -> [u8; PMU_RPC_SIZE_FAN_LOAD] {
    let mut rpc = [0u8; PMU_RPC_SIZE_FAN_LOAD];
    rpc[1] = PMU_UNIT_FAN;
    rpc[2] = PMU_FUNC_FAN_LOAD;
    rpc[0x10] = load as u8;
    rpc
}

const fn is_fan_load_rpc(request: &[u8]) -> bool {
    request.len() >= 3 && request[1] == PMU_UNIT_FAN && request[2] == PMU_FUNC_FAN_LOAD
}

pub const HPQ_OFFSET: u32 = 0x200;
pub const LPQ_OFFSET: u32 = 0x8200;
pub const MSGQ_OFFSET: u32 = 0x1_0200;
pub const COMMAND_ELEMENT: u32 = 0x800;
pub const MESSAGE_ELEMENT: u32 = 0x40;
pub const ELEMENTS: u32 = 16;
/// Messages one `Transport::receive` call takes before it refuses.
pub const RECEIVE_LIMIT: u32 = 2 * ELEMENTS;
/// Build identification the INIT handler reads: 0x34 bytes at 0x10610
/// (magic, 16 bytes, two further 16-byte fields).
pub const BUILD_FIELDS: [u32; 2] = [0x1_0624, 0x1_0634];
pub const BUILD_FIELD_BYTES: usize = 0x10;
pub const HPQ_HEAD: u32 = 0x10_a800;
pub const LPQ_HEAD: u32 = 0x10_a804;
pub const MSGQ_HEAD: u32 = 0x10_a4c8;
pub const MSGQ_TAIL: u32 = 0x10_a4cc;
pub const INIT_MESSAGE_BYTES: usize = 0x3c;
pub const UNIT_INIT: u8 = 0x0f;
pub const UNIT_ACR: u8 = 0x0a;
/// Units are numbered below this (first byte of the queue information).
pub const UNIT_LIMIT: u8 = 0x22;
pub const MESSAGE_BYTES_LIMIT: u8 = 0x30;
/// Offset of the request inside a command element.
pub const REQUEST_OFFSET: u32 = 0x14;
pub const REQUEST_BYTES_LIMIT: usize = 0x7f0;
pub const SEQUENCES: u8 = 64;
pub const REPLY_CHECK_LINE: u32 = 0x3d7;
/// The post's wait for a free command element (_nv052441rm -> _nv055424rm).
pub const QUEUE_CHECK_LINE: u32 = 0x4ea;
/// The post's wait for command memory (_nv052001rm -> _nv055426rm).
pub const MEMORY_CHECK_LINE: u32 = 0xc3;
/// Preset of the request's status word.
pub const STATUS_PRESET: u8 = 0x1b;

pub const TIMEOUT: NvStatus = NvStatus(0x65);
pub const STATE_IN_USE: NvStatus = NvStatus::STATE_IN_USE;
pub const NOT_READY: NvStatus = NvStatus(0x55);
pub const INVALID_STATE: NvStatus = NvStatus(0x40);
pub const NO_MEMORY: NvStatus = NvStatus(0x1a);
pub const TOO_LARGE: NvStatus = NvStatus(0x3f);
pub const NO_CALLBACK: NvStatus = NvStatus(0x3d);
pub const OUT_OF_RANGE: NvStatus = NvStatus(0x3b);
pub const NOT_SUPPORTED: NvStatus = NvStatus(0x56);
pub const GENERIC: NvStatus = NvStatus(0xffff);

pub const FALCON_PMU: u32 = 0;
pub const FALCON_FECS: u32 = 2;
pub const FALCON_GPCCS: u32 = 3;
pub const FALCON_SEC2: u32 = 7;
pub const ACR_FUNCTION_REGION: u8 = 0;
pub const ACR_FUNCTION_BOOTSTRAP: u8 = 2;
pub const ACR_REQUEST_BYTES: usize = 0x18;

/// The two command queues (the last argument of _nv052461rm).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Queue {
    High,
    Low,
}

impl Queue {
    pub const fn head(self) -> u32 {
        match self {
            Self::High => HPQ_HEAD,
            Self::Low => LPQ_HEAD,
        }
    }

    pub const fn offset(self) -> u32 {
        match self {
            Self::High => HPQ_OFFSET,
            Self::Low => LPQ_OFFSET,
        }
    }
}

/// Fixed super-surface regions shared across requests whose host staging
/// storage cannot be overwritten until a cancelled command referencing the
/// region retires via its late reply (or `Transport::shut_down`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedSurface {
    /// `VOLT_RAIL` `CMD_GET_STATUS` (`0x1e6da0`, `0xc10` bytes).
    VoltRailStatus,
    /// `FAN_COOLER` `CMD_GET_STATUS` (`0x12280`, `0x610` bytes).
    FanCoolerStatus,
    /// `THERM_DEVICE` `CMD_SET` (`0x3c4b0`, `0x410` bytes).
    ThermDeviceSet,
    /// `THERM_CHANNEL` `CMD_SET` (`0x394b0`, `0x3000` bytes).
    ThermChannelSet,
    /// `FAN_COOLER` `CMD_SET` (`0x10650`, `0xa10` bytes).
    FanCoolerSet,
    /// `FAN_POLICY` `CMD_SET` (`0x11060`, `0xe10` bytes).
    FanPolicySet,
    /// `VOLT_RAIL` `CMD_SET` (`0x1e5770`, `0xa20` bytes; stock divergence SD-36).
    VoltRailSet,
    /// Full GV100 `CLK_VF_POINT` `CMD_GET_STATUS` output window.
    ClkVfPointStatus,
}

impl FixedSurface {
    const RELEASE_BEFORE_RETIRE: [Self; 5] = [
        Self::FanCoolerStatus,
        Self::ThermDeviceSet,
        Self::ThermChannelSet,
        Self::FanCoolerSet,
        Self::FanPolicySet,
    ];
    /// Group SETs whose cancelled owner only a clean late reply releases, in
    /// addition to `VoltRailSet` (stock divergence SD-142).
    const THERM_AND_FAN_SETS: [Self; 4] = [
        Self::ThermDeviceSet,
        Self::ThermChannelSet,
        Self::FanCoolerSet,
        Self::FanPolicySet,
    ];
    const RELEASE_AFTER_RETIRE: [Self; 3] = [
        Self::VoltRailStatus,
        Self::VoltRailSet,
        Self::ClkVfPointStatus,
    ];

    const fn index(self) -> usize {
        match self {
            Self::VoltRailStatus => 0,
            Self::FanCoolerStatus => 1,
            Self::ThermDeviceSet => 2,
            Self::ThermChannelSet => 3,
            Self::VoltRailSet => 4,
            Self::ClkVfPointStatus => 5,
            Self::FanCoolerSet => 6,
            Self::FanPolicySet => 7,
        }
    }

    /// The region that the `BOARDOBJ_GRP_CMD` SET of a group reads (stock
    /// divergence SD-142). `None` for a group whose region is not tracked, such
    /// as `VOLT_DEVICE` and `VOLT_POLICY`.
    #[must_use]
    pub const fn of_group_set(unit_id: u8, class_id: u8) -> Option<Self> {
        match (unit_id, class_id) {
            (pmu_volt::UNIT_VOLT, pmu_volt::CLASS_VOLT_RAIL) => Some(Self::VoltRailSet),
            (pmu_volt::UNIT_THERM, pmu_volt::CLASS_THERM_DEVICE) => Some(Self::ThermDeviceSet),
            (pmu_volt::UNIT_THERM, pmu_volt::CLASS_THERM_CHANNEL) => Some(Self::ThermChannelSet),
            (PMU_UNIT_FAN, PMU_CLASS_FAN_COOLER) => Some(Self::FanCoolerSet),
            (PMU_UNIT_FAN, PMU_CLASS_FAN_POLICY) => Some(Self::FanPolicySet),
            _ => None,
        }
    }
}

/// How [`Transport::receive`] copied a matched PMU reply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplyCopy {
    /// No matched reply was successfully copied (unpublished, timeout, refusal,
    /// or `surface_read` error).
    None,
    /// `flags & 2 != 0`: 16 bytes copied into private scratch (`_nv052433rm`
    /// `0xa07828`); caller buffer untouched.
    PrivateShort,
    /// `flags & 2 == 0`: full pending request slice copied into caller buffer
    /// (`_nv052433rm` `0xa07b60`).
    CallerFull,
}

impl ReplyCopy {
    #[must_use]
    pub const fn is_caller_full(self) -> bool {
        matches!(self, Self::CallerFull)
    }
}

/// Per-execution outcome and evidence captured from one [`Transport`] command
/// without sticky transport-wide copy state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecuteOutcome {
    pub status: Result<NvStatus, NvStatus>,
    /// Matches [`Transport::last_execute_published`].
    pub published: bool,
    pub reply_copy: ReplyCopy,
    /// True if any newly irregular (number mismatch or bad checksum) or
    /// queue-rejected MSGQ frame (`length + 4 >= MESSAGE_ELEMENT`,
    /// `unit >= UNIT_LIMIT`, or `unit != 0 && bytes > MESSAGE_BYTES_LIMIT`)
    /// was observed during this execution call, including pre-publication waits.
    pub irregular: bool,
}

impl ExecuteOutcome {
    /// Whether the call received a full caller-buffer reply with clean MSGQ framing.
    pub const fn has_clean_caller_reply(self) -> bool {
        self.reply_copy.is_caller_full() && !self.irregular
    }
}

/// Fail-closed replacement classification of a `RM_PMU_RPC_ID_FAN_LOAD` or board
/// object group SET result (stock divergence SD-28: stricter than stock `_nv052461rm`, which maps
/// untouched caller `+5` without requiring full copy or clean MSGQ framing).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PmuFanLoadReply {
    /// Published on a healthy transport with `ReplyCopy::CallerFull`, no newly
    /// irregular or queue-rejected MSGQ frame, and `Ok(NvStatus::OK)`.
    AckOk,
    /// Unpublished exit or clean full-copy non-`OK`, non-`TIMEOUT` rejection.
    Rejected(u32),
    /// Published timeout (host or firmware `0x04`/`0x13`), non-full copy, newly
    /// irregular or queue-rejected frame, failed transport, or
    /// post-publication error (`0x8000_0000 | st`).
    Uncertain(u32),
}

impl PmuFanLoadReply {
    /// 0 for an accepted command, else the code of the failure.
    #[must_use]
    pub const fn status(self) -> u32 {
        match self {
            Self::AckOk => 0,
            Self::Rejected(st) | Self::Uncertain(st) => st,
        }
    }
}

/// Classifies one `RM_PMU_RPC_ID_FAN_LOAD` or board object group SET
/// [`ExecuteOutcome`] under fail-closed replacement policy (stock divergences
/// SD-28 and SD-142).
#[must_use]
pub const fn classify_pmu_fan_load_reply(
    outcome: ExecuteOutcome,
    transport_failed: bool,
) -> PmuFanLoadReply {
    let code = match outcome.status {
        Ok(st) | Err(st) => st.0,
    };
    if !outcome.published {
        return PmuFanLoadReply::Rejected(code);
    }
    // stock divergence SD-28: require full caller copy, healthy transport, and
    // zero newly irregular or queue-rejected MSGQ frames during the call before
    // trusting an ACK or explicit firmware rejection.
    let trusted = !transport_failed && outcome.has_clean_caller_reply();
    match outcome.status {
        Ok(st) if trusted && st.0 == NvStatus::OK.0 => PmuFanLoadReply::AckOk,
        Ok(st) if trusted && st.0 != TIMEOUT.0 => PmuFanLoadReply::Rejected(st.0),
        Ok(_) | Err(_) => PmuFanLoadReply::Uncertain(0x8000_0000 | code),
    }
}

pub trait Io {
    type Timeout;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    /// Write a 32-bit BAR0 register. An `Err` guarantees no hardware store
    /// (`writel`) was issued (e.g. removed device, alignment, or range check
    /// failed pre-store); `Ok(())` means the store was issued.
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
    /// Copy out of the mapped surface.
    fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus>;
    /// Copy into the mapped surface.
    fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus>;
    /// Copy a command element into the mapped surface: `header`, then
    /// `request`, then zeros up to `COMMAND_ELEMENT` bytes. The original
    /// makes one 0x800-byte copy, and so does this default; a provider that
    /// cannot hold an element on its stack writes the three parts itself.
    fn surface_write_command(
        &mut self,
        offset: u32,
        header: &[u8; REQUEST_OFFSET as usize],
        request: &[u8],
    ) -> Result<(), NvStatus> {
        let mut element = [0u8; COMMAND_ELEMENT as usize];
        let end = header.len() + request.len();
        element[..header.len()].copy_from_slice(header);
        element
            .get_mut(header.len()..end)
            .ok_or(INVALID_STATE)?
            .copy_from_slice(request);
        self.surface_write(offset, &element)
    }
    /// KernelBus+4a8 with argument 3 after a command element was written.
    fn bus_flush(&mut self) -> Result<(), NvStatus>;
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus>;
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        line: u32,
    ) -> Result<NvStatus, NvStatus>;
    /// One interrupt service pass; true when the PMU message interrupt was
    /// pending (the caller then runs the message function).
    fn interrupt_pass(&mut self) -> Result<bool, NvStatus>;
    /// _nv053004rm(…, 0x2d) and the client notifications after INIT.
    fn init_done(&mut self) -> Result<(), NvStatus>;
    fn gpu_section(&mut self, begin: bool) -> Result<(), NvStatus>;
    /// The light-secure manager's Falcon lookup (_nv043198rm): `None` when the
    /// Falcon is unknown, else its byte +3ac.
    fn falcon_lookup(&mut self, falcon: u32) -> Result<Option<bool>, NvStatus>;
    /// The timer value _nv052459rm reads for an event (_nv059599rm).
    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The function _nv052457rm selects for an event (`None`: the original
    /// records a diagnostic and drops the message).  The status is reported,
    /// not acted on.
    fn event(
        &mut self,
        _handler: Option<&'static pmu_events::Handler>,
        _message: &[u8; MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The class's state dump (vtable +508) of the interrupt service.
    fn state_dump(&mut self, _kind: u32) -> Result<(), NvStatus> {
        Err(NOT_SUPPORTED)
    }
    /// The halt interrupt's function PMU+2a0 (_nv052476rm), not reproduced.
    fn halted(&mut self) -> Result<(), NvStatus> {
        Err(NOT_SUPPORTED)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InitMessage {
    /// Command memory the PMU hands out: offset and bytes (message +0x20, +0x22).
    pub memory_offset: u16,
    pub memory_bytes: u16,
    /// Stored at Falcon+5d0 (message +0x24).
    pub falcon_value: u16,
    /// Firmware status (message +0x26).
    pub status: u8,
}

impl InitMessage {
    /// The checks of _nv052433rm on the first message: unit 0x0f, type 0.
    pub fn parse(bytes: &[u8; INIT_MESSAGE_BYTES]) -> Option<Self> {
        if bytes[0] != UNIT_INIT || bytes[6] != 0 {
            return None;
        }
        Some(Self {
            memory_offset: u16::from_le_bytes([bytes[0x20], bytes[0x21]]),
            memory_bytes: u16::from_le_bytes([bytes[0x22], bytes[0x23]]),
            falcon_value: u16::from_le_bytes([bytes[0x24], bytes[0x25]]),
            status: bytes[0x26],
        })
    }
}

/// A reply message element as the original's queue reader interprets it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MessageElement {
    pub unit: u8,
    pub bytes: u8,
    /// 16-bit length at +0xa, message number at +0xc.
    pub length: u16,
    pub number: u16,
    /// The 16-bit words of the first (length + 7) & !3 bytes sum to zero.
    pub checksum_ok: bool,
    pub is_reply: bool,
    pub sequence: u8,
    pub flags: u8,
}

impl MessageElement {
    pub fn parse(element: &[u8; MESSAGE_ELEMENT as usize]) -> Self {
        let length = u16::from_le_bytes([element[0xa], element[0xb]]);
        let covered = ((usize::from(length) + 7) & !3).min(element.len());
        let sum = element[..covered]
            .as_chunks::<2>()
            .0
            .iter()
            .fold(0u16, |sum, word| {
                sum.wrapping_add(u16::from_le_bytes(*word))
            });
        let class = u32::from_le_bytes([element[4], element[5], element[6], element[7]]);
        Self {
            unit: element[0],
            bytes: element[1],
            length,
            number: u16::from_le_bytes([element[0xc], element[0xd]]),
            checksum_ok: sum == 0,
            is_reply: class & 0x00ff_ff00 == 0x0004_0f00,
            sequence: element[0x14],
            flags: element[0x15],
        }
    }
}

/// The first 0x14 bytes of the command element the original builds for a
/// request, and the bytes it takes from the PMU's command memory.
pub fn command_header(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
) -> Option<([u8; REQUEST_OFFSET as usize], u16)> {
    command_header_with_scratch(index, heap_offset, sequence, request, 0)
}

/// Same as `command_header`, adding `scratch_bytes` (`_nv052441rm` `param_5`) to
/// the DMEM heap allocation size `(request.len() + scratch_bytes + 0x17) & !3`.
pub fn command_header_with_scratch(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
    scratch_bytes: usize,
) -> Option<([u8; REQUEST_OFFSET as usize], u16)> {
    let heap_bytes = (request.len().checked_add(scratch_bytes)? + 0x17) & !3;
    if request.len() < 4 || heap_bytes >= COMMAND_ELEMENT as usize {
        return None;
    }
    let mut element = [0u8; REQUEST_OFFSET as usize];
    element[..4].copy_from_slice(&index.to_le_bytes());
    element[4..6].copy_from_slice(&(heap_bytes as u16).to_le_bytes());
    element[6..8].copy_from_slice(&heap_offset.to_le_bytes());
    // The 12-byte command: unit, size, control flags, sequence; flags byte of
    // the request; the request's address in command memory.
    element[8] = request[1];
    element[9] = 0x0c;
    element[0xa] = 1;
    element[0xb] = sequence;
    element[0xd] = request[0];
    element[0x10..0x14].copy_from_slice(&(u32::from(heap_offset) + REQUEST_OFFSET).to_le_bytes());
    Some((element, heap_bytes as u16))
}

/// The command element the original builds for a request: the header, the
/// request and zeros.
pub fn command_element(
    index: u32,
    heap_offset: u16,
    sequence: u8,
    request: &[u8],
) -> Option<([u8; COMMAND_ELEMENT as usize], u16)> {
    let (header, heap_bytes) = command_header(index, heap_offset, sequence, request)?;
    let mut element = [0u8; COMMAND_ELEMENT as usize];
    element[..REQUEST_OFFSET as usize].copy_from_slice(&header);
    element[REQUEST_OFFSET as usize..REQUEST_OFFSET as usize + request.len()]
        .copy_from_slice(request);
    Some((element, heap_bytes))
}

/// The region request (function 0) of the ACR unit.
pub fn region_request(region: u32, offset: u32) -> [u8; ACR_REQUEST_BYTES] {
    let mut request = [0u8; ACR_REQUEST_BYTES];
    request[1] = UNIT_ACR;
    request[2] = ACR_FUNCTION_REGION;
    request[0x10..0x14].copy_from_slice(&region.to_le_bytes());
    request[0x14..0x18].copy_from_slice(&offset.to_le_bytes());
    request
}

/// The bootstrap request (function 2) of the ACR unit.
pub fn bootstrap_request(falcon: u32, reset: bool) -> [u8; ACR_REQUEST_BYTES] {
    let mut request = [0u8; ACR_REQUEST_BYTES];
    request[1] = UNIT_ACR;
    request[2] = ACR_FUNCTION_BOOTSTRAP;
    request[0x10..0x14].copy_from_slice(&falcon.to_le_bytes());
    request[0x14] = u8::from(reset);
    request
}

/// What a published command occupies until its reply: the queue element and
/// the command memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Slot {
    queue: Queue,
    index: u32,
    heap_offset: u16,
}

impl Slot {
    /// The queue and element in one byte: the element index, plus 16 for the
    /// low-priority queue.
    const fn element_byte(self) -> u8 {
        (self.queue as u32 * ELEMENTS + self.index % ELEMENTS) as u8
    }

    const fn from_element_byte(element: u8, heap_offset: u16) -> Self {
        let element = element as u32;
        Self {
            queue: if element < ELEMENTS {
                Queue::High
            } else {
                Queue::Low
            },
            index: element % ELEMENTS,
            heap_offset,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pending {
    slot: Slot,
    sequence: u8,
    bytes: usize,
    done: bool,
    reply_copy: ReplyCopy,
    fixed_surface: Option<FixedSurface>,
    /// True when the original outbound request before copy was a live
    /// `RM_PMU_UNIT_VOLT` (`0x0e`) `VOLT_SET_VOLTAGE` (`0x02`) RPC.
    live_voltage_set: bool,
}

impl Pending {
    const fn is_mutating_voltage_command(
        live_voltage_set: bool,
        fixed_surface: Option<FixedSurface>,
    ) -> bool {
        live_voltage_set || matches!(fixed_surface, Some(FixedSurface::VoltRailSet))
    }

    const fn is_mutating_voltage(&self) -> bool {
        Self::is_mutating_voltage_command(self.live_voltage_set, self.fixed_surface)
    }
}

/// The driver's side of one command queue: which elements hold a command
/// whose reply has not arrived, and the oldest element not yet given back.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Elements {
    in_use: u16,
    tail: u32,
}

impl Elements {
    const fn bit(index: u32) -> u16 {
        1 << (index % ELEMENTS)
    }

    /// The advance of `_nv013390rm`: the tail passes free elements until it
    /// meets the head or an element still in use.
    fn advance(&mut self, head: u32) {
        for _ in 0..ELEMENTS {
            if self.tail == head || self.in_use & Self::bit(self.tail) != 0 {
                return;
            }
            self.tail = (self.tail + 1) % ELEMENTS;
        }
    }

    /// `_nv013395rm`: no element is left for a command at `head`.
    const fn is_full(&self, head: u32) -> bool {
        (head + 1) % ELEMENTS == self.tail
    }
}

/// Private authoritative GV100 cooling state embedded on [`Transport`].
///
/// Kept private to `pmu_fbq` so no sibling module or external caller can forge
/// ownership transitions or issue untracked `FAN_LOAD` RPCs (stock divergence SD-29).
#[derive(Default)]
struct TransportFanCooling {
    bound: Option<super::fan_cooler::PmuFanIdentity>,
    /// True only after [`Transport::shut_down`] until a strictly newer generation
    /// binds or [`Transport::receive_init`] reactivates the queue.
    rollover_allowed: bool,
    vbios_summary: Option<super::fan_cooler::VbiosFanTableSummary>,
    ownership: super::fan_cooler::PmuFanOwnership,
}

impl TransportFanCooling {
    const fn vbios(&self) -> super::fan_cooler::VbiosCoolingConfig {
        match self.vbios_summary {
            Some(summary) => super::fan_cooler::VbiosCoolingConfig::from_summary(summary),
            None => super::fan_cooler::VbiosCoolingConfig::Unknown,
        }
    }

    fn bind_fresh(&mut self, device: super::fan_cooler::PmuFanIdentity) {
        *self = Self {
            bound: Some(device),
            ..Self::default()
        };
    }

    fn on_queue_init(&mut self) {
        self.rollover_allowed = false;
        self.ownership = self.ownership.on_topology_change(true);
    }

    fn set_vbios(&mut self, summary: super::fan_cooler::VbiosFanTableSummary) {
        let changed = self.vbios_summary != Some(summary);
        self.ownership = self.ownership.on_topology_change(changed);
        self.vbios_summary = Some(summary);
    }
}

pub struct Transport {
    /// Per-instance transport ID distinguishing distinct allocations and
    /// same-storage `Transport::default()` replacements.
    transport_id: u64,
    memory: Option<CommandMemory>,
    ready: bool,
    failed: bool,
    /// True only when a caller explicitly recorded a validated PMU Falcon halt
    /// via `mark_falcon_halted` (stock divergence SD-36); never set by non-halt
    /// transport failures such as failed `receive_init` or plain `mark_failed`.
    falcon_halted: bool,
    falcon_value: u16,
    last_sequence: u8,
    next_number: u16,
    /// Messages whose number or checksum the original would report.
    pub irregular_messages: u32,
    pending: Option<Pending>,
    /// Sequences `_nv028625rm` cancelled after a 0x65 wait (bit i = sequence i).
    /// Firmware still owns that reservation until a late reply runs
    /// `_nv028653rm` / `_nv028656rm`.
    cancelled_mask: u64,
    /// Subset of cancelled sequence ids belonging to live `VOLT_SET_VOLTAGE`
    /// (`0x0e/0x02`) commands (stock divergence SD-36). Bit `i` is set only in
    /// `cancel_published` for a published `0x0e/0x02` request and cleared only
    /// when that exact sequence retires cleanly in `receive` or on `shut_down`.
    cancelled_volt_set_mask: u64,
    /// Command-heap offset of each cancelled sequence, indexed by sequence
    /// id like stock's 64 slots: every id that can be cancelled has a place
    /// for its offset, so a late reply always returns the memory. An entry
    /// means something only while its bit in `cancelled_mask` is set.
    cancelled_off: [u16; SEQUENCES as usize],
    /// The queue element of the same sequence (`Slot::element_byte`). Not a
    /// `[Slot; 64]`: initialising that in place becomes a memcpy call.
    cancelled_element: [u8; SEQUENCES as usize],
    /// Cancelled sequence that still owns each [`FixedSurface`] super-surface
    /// region: one byte per [`FixedSurface::index`] (`0..SEQUENCES` = owner,
    /// `0xff` = unowned). The scalar keeps `Transport::default()` free of
    /// aggregate `memcpy`/`memset` lowering in the kernel object.
    fixed_surface_owners: u64,
    /// Sticky same-object latch set when `shut_down` clears an active or
    /// cancelled live `0x0e/0x02` `VOLT_SET_VOLTAGE` or `VoltRailSet` command
    /// without confirmed retirement (stock divergence SD-36). Never cleared by
    /// `receive_init`; does not mark generic `failed` and does not prove
    /// cross-session retirement on a newly constructed `Transport`.
    voltage_authority_lost: bool,
    /// The elements of each command queue, indexed by `Queue`.
    elements: [Elements; 2],
    /// The region command was accepted (OBJACR+37d).
    region_sent: bool,
    pub build: [[u8; BUILD_FIELD_BYTES]; 2],
    /// The original's message buffer (transport +1a8).  A message shorter
    /// than the previous one leaves the previous bytes behind it, and the
    /// original classifies it by them.
    message: [u8; MESSAGE_ELEMENT as usize],
    pub statistics: pmu_events::Statistics,
    /// Messages the original's reader rejected and left in the queue.
    pub rejected_messages: u32,
    /// PMU+f70: set by the unload's detach command, cleared by its event.
    pub detach_pending: bool,
    /// When set, a wait pass that sees the PMU interrupt runs the class's
    /// interrupt service with this gate.
    pub interrupt_entry: Option<pmu_irq_service::Gate>,
    /// True when the most recent `execute*` call completed the queue-head
    /// doorbell store (`queue.head()`), false when it returned before the store.
    last_execute_published: bool,
    /// Per-call scratch flag reset on entry and cleared on exit of
    /// `execute_with_scratch_scoped`, tracking newly irregular or
    /// queue-rejected MSGQ frames throughout that call independently of the
    /// saturating diagnostic counters.
    execute_irregular: bool,
    /// Private authoritative GV100 fan cooling record bound to this transport.
    fan_cooling: TransportFanCooling,
    /// True while inside `Transport::poll` (memory, queue, reply, and public
    /// `wait` passes, including the post-expiry pass), restored on every exit
    /// so `receive` retains a corrupt late frame for a cancelled mutating
    /// voltage owner without aborting unrelated waiting passes while direct
    /// `receive`, IRQ service, and `try_acquire_*` still refuse with
    /// `Err(INVALID_STATE)`.
    in_poll: bool,
}

impl Default for Transport {
    fn default() -> Self {
        Self {
            transport_id: NEXT_TRANSPORT_ID.fetch_add(1, Ordering::Relaxed),
            memory: None,
            ready: false,
            failed: false,
            falcon_halted: false,
            falcon_value: 0,
            last_sequence: 0,
            next_number: 1,
            irregular_messages: 0,
            pending: None,
            cancelled_mask: 0,
            cancelled_volt_set_mask: 0,
            // An opaque zero: a constant fill this long sits next to the
            // other zeroed fields and the in-place initialiser would become
            // a memset call, which check_kernel_module.py refuses.
            cancelled_off: [core::hint::black_box(0); SEQUENCES as usize],
            cancelled_element: [core::hint::black_box(0); SEQUENCES as usize],
            fixed_surface_owners: u64::MAX,
            voltage_authority_lost: false,
            elements: [Elements::default(); 2],
            region_sent: false,
            build: [[0; BUILD_FIELD_BYTES]; 2],
            message: [0; MESSAGE_ELEMENT as usize],
            statistics: pmu_events::Statistics::default(),
            rejected_messages: 0,
            detach_pending: false,
            interrupt_entry: None,
            last_execute_published: false,
            execute_irregular: false,
            fan_cooling: TransportFanCooling::default(),
            in_poll: false,
        }
    }
}

impl Transport {
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub fn falcon_value(&self) -> u16 {
        self.falcon_value
    }

    pub fn region_sent(&self) -> bool {
        self.region_sent
    }

    pub fn has_failed(&self) -> bool {
        self.failed
    }

    /// Returns whether this transport has explicitly recorded a validated PMU
    /// Falcon halt via [`Self::mark_falcon_halted`]. Distinct from
    /// [`Self::has_failed`], which also latches on non-halt failures (such as
    /// failed `receive_init` or plain `mark_failed`).
    pub fn is_falcon_halted(&self) -> bool {
        self.falcon_halted
    }

    /// Marks the transport failed so subsequent `execute*` and acquire calls
    /// immediately return `Err(INVALID_STATE)` without allocating or publishing
    /// commands. Does not record a validated PMU Falcon halt; use
    /// [`Self::mark_falcon_halted`] when hardware confirms a halt.
    pub fn mark_failed(&mut self) {
        self.failed = true;
    }

    /// Records a validated PMU Falcon halt and marks the transport failed
    /// (stock divergence SD-36). Sticky across `shut_down` and `receive_init`;
    /// never clears unretired voltage debt or `has_lost_voltage_authority`.
    pub fn mark_falcon_halted(&mut self) {
        self.falcon_halted = true;
        self.mark_failed();
    }

    /// Returns whether the most recent `execute*` call completed its queue-head
    /// doorbell store (`Io::write32` returned `Ok(())`), so the PMU may have observed it.
    pub fn last_execute_published(&self) -> bool {
        self.last_execute_published
    }

    fn fixed_surface_owner(&self, surface: FixedSurface) -> Option<u8> {
        let owner = (self.fixed_surface_owners >> (surface.index() * 8)) as u8;
        (owner < SEQUENCES).then_some(owner)
    }

    fn set_fixed_surface_owner(&mut self, surface: FixedSurface, sequence: u8) {
        let shift = surface.index() * 8;
        self.fixed_surface_owners =
            (self.fixed_surface_owners & !(0xff << shift)) | (u64::from(sequence) << shift);
    }

    /// Returns whether `surface` is still held after cancellation or failed
    /// retirement and therefore cannot be overwritten yet.
    pub fn is_fixed_surface_held(&self, surface: FixedSurface) -> bool {
        self.fixed_surface_owner(surface).is_some()
    }

    /// Returns whether `sequence` currently belongs to a cancelled mutating
    /// voltage command (`FixedSurface::VoltRailSet` or live `0x0e/0x02`
    /// `VOLT_SET_VOLTAGE`).
    fn is_cancelled_mutating_voltage_owner(&self, sequence: u8) -> bool {
        Self::cancelled_bit(sequence).is_some_and(|bit| self.cancelled_volt_set_mask & bit != 0)
            || self.fixed_surface_owner(FixedSurface::VoltRailSet) == Some(sequence)
    }

    /// Returns whether this transport currently tracks any published, unretired
    /// live `VOLT_SET_VOLTAGE` (`0x0e/0x02`) command in its active queue
    /// session (stock divergence SD-36).
    ///
    /// Classified from the original outbound request header (`0x0e/0x02`)
    /// regardless of fixed-surface scoping; disjointness from
    /// [`FixedSurface::VoltRailSet`] (`0x0e/0x00` class `0x12`) assumes callers
    /// leave live `0x0e/0x02` unscoped and scope group `VOLT_RAIL` `CMD_SET`
    /// with `FixedSurface::VoltRailSet`. Returning `false` reports only that
    /// this `Transport` holds no cancelled `0x0e/0x02` sequence in its current
    /// session; it does not prove retirement across `shut_down` or a
    /// replacement `Transport` generation, and does not certify rail effect.
    pub fn has_unretired_voltage_set(&self) -> bool {
        self.cancelled_volt_set_mask != 0
    }

    /// Returns whether `shut_down` on this `Transport` instance previously
    /// cleared an active or cancelled live `VOLT_SET_VOLTAGE` (`0x0e/0x02`) or
    /// `FixedSurface::VoltRailSet` command without confirmed retirement
    /// (stock divergence SD-36).
    ///
    /// Sticky across `shut_down` and `receive_init` on the same `Transport`
    /// object only. Returning `false` on a freshly constructed `Transport`
    /// does not prove retirement across a replaced transport or session.
    pub fn has_lost_voltage_authority(&self) -> bool {
        self.voltage_authority_lost
    }

    /// Returns whether this transport currently tracks any unretired live
    /// `VOLT_SET_VOLTAGE` (`0x0e/0x02`) or [`FixedSurface::VoltRailSet`]
    /// command in its active queue session (stock divergence SD-36).
    ///
    /// Keeps [`Self::has_unretired_voltage_set`] live-only and excludes
    /// [`FixedSurface::VoltRailStatus`]. Applies to this live session only:
    /// returning `false` does not prove retirement across `shut_down` (check
    /// [`Self::has_lost_voltage_authority`] on the same object) or a replaced
    /// `Transport` generation, and does not resolve FBQ wire stale-sequence
    /// aliases (`+0x14` carries no wire generation/cookie).
    pub fn has_unretired_voltage_mutation_or_rail_set(&self) -> bool {
        self.has_unretired_voltage_set() || self.is_fixed_surface_held(FixedSurface::VoltRailSet)
    }

    fn try_acquire_guarded<S: Io>(
        &mut self,
        io: &mut S,
        requires_voltage_authority: bool,
        is_held: impl Fn(&Self) -> bool,
    ) -> Result<NvStatus, NvStatus> {
        // stock divergence SD-36: reject voltage reacquisition once dirty
        // shutdown latched `voltage_authority_lost`, keeping STATUS and
        // unrelated traffic independent.
        if self.failed
            || self.pending.is_some()
            || (requires_voltage_authority && self.voltage_authority_lost)
        {
            return Err(INVALID_STATE);
        }
        if !self.ready {
            return Ok(NOT_READY);
        }
        if !is_held(self) {
            return Ok(NvStatus::OK);
        }
        if io.interrupt_pass()? {
            let mut scratch = [0u8; 0x18];
            self.pass(io, &mut scratch)?;
        }
        Ok(if is_held(self) {
            STATE_IN_USE
        } else {
            NvStatus::OK
        })
    }

    /// Ensures `surface` is not still held by an unretired cancelled command
    /// before the caller writes into that fixed super-surface region.
    ///
    /// When `surface` is held, runs at most one non-blocking interrupt service
    /// pass (if `Io::interrupt_pass()` reports a pending PMU interrupt) so an
    /// already-queued late reply can retire the cancelled owner, then rechecks
    /// ownership. Does not start a timeout wait or publish any command. For
    /// [`FixedSurface::VoltRailSet`], also refuses with `Err(INVALID_STATE)`
    /// once [`Self::has_lost_voltage_authority`] is latched.
    pub fn try_acquire_fixed_surface<S: Io>(
        &mut self,
        io: &mut S,
        surface: FixedSurface,
    ) -> Result<NvStatus, NvStatus> {
        self.try_acquire_guarded(
            io,
            Pending::is_mutating_voltage_command(false, Some(surface)),
            |transport| transport.is_fixed_surface_held(surface),
        )
    }

    /// Ensures neither a live `VOLT_SET_VOLTAGE` (`0x0e/0x02`) nor a
    /// [`FixedSurface::VoltRailSet`] command remains unretired in this
    /// transport session before continuing voltage mutation or recovery
    /// (stock divergence SD-36).
    ///
    /// Runs at most one non-blocking interrupt service pass total when either
    /// blocker is held, never publishes a command or starts a timeout wait,
    /// and refuses with `Err(INVALID_STATE)` once
    /// [`Self::has_lost_voltage_authority`] is latched. `Ok(NvStatus::OK)`
    /// applies to this live session only and does not prove retirement across
    /// a replaced `Transport` generation.
    pub fn try_acquire_voltage_set<S: Io>(&mut self, io: &mut S) -> Result<NvStatus, NvStatus> {
        self.try_acquire_guarded(io, true, Self::has_unretired_voltage_mutation_or_rail_set)
    }

    /// Mask bit of a sequence id. A reply byte of 64 or more has no bit; the
    /// shift only runs once the range check has passed, so it can't overflow.
    fn cancelled_bit(sequence: u8) -> Option<u64> {
        if sequence < SEQUENCES {
            1u64.checked_shl(u32::from(sequence))
        } else {
            None
        }
    }

    /// Command-heap offset still held for a sequence cancelled by a 0x65 wait.
    #[cfg(test)]
    fn cancelled_offset(&self, sequence: u8) -> Option<u16> {
        let bit = Self::cancelled_bit(sequence)?;
        if self.cancelled_mask & bit == 0 {
            return None;
        }
        self.cancelled_off.get(usize::from(sequence)).copied()
    }

    /// The transport's teardown at unload (_nv052443rm with the kernel-side
    /// object's _nv051831rm): nothing is ready or pending afterwards.
    ///
    /// stock divergence SD-36: checks active/cancelled live `0x0e/0x02` and
    /// `VoltRailSet` state before clearing records and latches sticky
    /// `voltage_authority_lost` on this `Transport` instance if any unretired
    /// voltage command was swept away.
    pub fn shut_down(&mut self) {
        let dirty_voltage = self.has_unretired_voltage_mutation_or_rail_set()
            || self
                .pending
                .is_some_and(|pending| !pending.done && pending.is_mutating_voltage());
        if dirty_voltage {
            self.voltage_authority_lost = true;
        }
        self.ready = false;
        self.pending = None;
        self.cancelled_mask = 0;
        self.cancelled_volt_set_mask = 0;
        self.fixed_surface_owners = u64::MAX;
        self.memory = None;
        self.elements = [Elements::default(); 2];
        self.execute_irregular = false;
        self.fan_cooling.rollover_allowed = true;
        self.in_poll = false;
    }

    /// The first message: _nv052433rm with the PMU not yet initialised.
    pub fn receive_init<S: Io>(&mut self, io: &mut S) -> Result<NvStatus, NvStatus> {
        if self.ready || self.failed {
            return Err(INVALID_STATE);
        }
        let tail = io.read32(MSGQ_TAIL)?;
        if tail != 0 {
            return Ok(INVALID_STATE);
        }
        let mut bytes = [0u8; INIT_MESSAGE_BYTES];
        io.surface_read(MSGQ_OFFSET, &mut bytes)?;
        self.message[..INIT_MESSAGE_BYTES].copy_from_slice(&bytes);
        let Some(message) = InitMessage::parse(&bytes) else {
            return Ok(INVALID_STATE);
        };
        io.write32(MSGQ_TAIL, tail + 1)?;
        let status = firmware_status(message.status);
        if status != NvStatus::OK {
            self.failed = true;
            return Ok(status);
        }
        for (field, offset) in self.build.iter_mut().zip(BUILD_FIELDS) {
            io.surface_read(offset, field)?;
        }
        self.memory = CommandMemory::new(
            u32::from(message.memory_offset),
            u32::from(message.memory_bytes),
        )
        .ok();
        self.falcon_value = message.falcon_value;
        // Consume rollover permission and invalidate any prior `Loaded`
        // acknowledgement before `ready = true` becomes visible, including if
        // `io.init_done()` subsequently returns `Err` (stock divergence SD-29).
        self.fan_cooling.on_queue_init();
        self.ready = true;
        io.init_done()?;
        Ok(NvStatus::OK)
    }

    /// The message loop of _nv052433rm: every message present.
    ///
    /// Per message, in the original's order (_nv028644rm, _nv013410rm,
    /// _nv013403rm, _nv013384rm): head and tail (equal: done); tail again;
    /// head; the 0x40-byte element.  The 16-bit number at +0xc and the
    /// 16-bit sum are compared and only reported.  Then:
    ///
    /// * length (+0xa) + 4 >= 0x40: rejected;
    /// * unit (byte 0) at or above 0x22: rejected;
    /// * size (byte 1) above 0x30: rejected;
    /// * size below 5: only the four header bytes are taken;
    /// * otherwise head is read once more and bytes 4..size are taken.
    ///
    /// A rejected message ends the loop with the tail written back
    /// unchanged, so it stays in the queue (`rejected_messages`).  An
    /// accepted one advances the tail only when length + 4 does not exceed
    /// the bytes taken; the original would read any other element again
    /// without end, and so it would for unit 0, which it takes for a rewind
    /// mark.  A zero length with a size above 4 makes it take the body from
    /// the next element.  These three are refused here, after accesses the
    /// original also makes.
    ///
    /// Replacement-only bounds:
    /// * the original's loop has no message cap; one call takes at most
    ///   `RECEIVE_LIMIT` messages (twice the queue) and then refuses with
    ///   `INVALID_STATE`, after the same accesses the original made for them,
    ///   so a PMU that posts as fast as the reader consumes cannot hold the
    ///   caller here (every caller checks its own deadline between calls);
    /// * the original (`_nv028644rm`/`_nv052433rm`) retains its message buffer
    ///   across reads and reads reply `sequence` (+0x14) and `flags` (+0x15)
    ///   without checking that the current element covers them; here the
    ///   retained reply classification (`pmu_events::is_reply`) is preserved,
    ///   and a classified reply must cover bytes +0x14..=0x15 within its
    ///   declared length (`length + 4 <= taken`, checked via
    ///   `pmu_reply::classify`), or it is refused with `NOT_SUPPORTED` after
    ///   advancing `MSGQ_TAIL` without emitting a synthetic event, completing
    ///   an active request, or retiring a cancelled slot.
    pub fn receive<S: Io>(&mut self, io: &mut S, reply: &mut [u8]) -> Result<(), NvStatus> {
        let mut taken_messages = 0u32;
        loop {
            let head = io.read32(MSGQ_HEAD)?;
            if head == io.read32(MSGQ_TAIL)? {
                return Ok(());
            }
            if taken_messages >= RECEIVE_LIMIT {
                return Err(INVALID_STATE);
            }
            taken_messages += 1;
            let position = io.read32(MSGQ_TAIL)?;
            if position >= ELEMENTS {
                return Err(INVALID_STATE);
            }
            io.read32(MSGQ_HEAD)?;
            let mut element = [0u8; MESSAGE_ELEMENT as usize];
            io.surface_read(MSGQ_OFFSET + position * MESSAGE_ELEMENT, &mut element)?;
            let message = MessageElement::parse(&element);
            let expected_number = self.next_number;
            let frame_irregular = message.number != expected_number || !message.checksum_ok;
            if frame_irregular {
                self.irregular_messages = self.irregular_messages.saturating_add(1);
                self.execute_irregular = true;
            }
            if message.checksum_ok {
                self.next_number = message.number.wrapping_add(1);
            }
            let rejected = u32::from(message.length) + 4 >= MESSAGE_ELEMENT
                || message.unit >= UNIT_LIMIT
                || (message.unit != 0 && message.bytes > MESSAGE_BYTES_LIMIT);
            if rejected {
                self.execute_irregular = true;
                io.write32(MSGQ_TAIL, position)?;
                self.rejected_messages = self.rejected_messages.saturating_add(1);
                return Ok(());
            }
            if message.unit == 0 {
                return Err(NOT_SUPPORTED);
            }
            let taken = usize::from(message.bytes).max(4);
            if message.length == 0 && taken > 4 {
                // The original is done with the element after the header
                // and takes the body from the element that follows.
                return Err(NOT_SUPPORTED);
            }
            if taken > 4 {
                io.read32(MSGQ_HEAD)?;
            }
            // Byte by byte through opaque values: the kernel module cannot
            // call the compiler's copy routine.
            for (kept, byte) in self.message[..taken].iter_mut().zip(&element[..taken]) {
                *kept = core::hint::black_box(*byte);
            }
            let declared = usize::from(message.length) + 4;
            if declared > taken {
                io.write32(MSGQ_TAIL, position)?;
                return Err(NOT_SUPPORTED);
            }
            io.write32(MSGQ_TAIL, (position + 1) % ELEMENTS)?;
            // Stock divergence SD-36: count a bad-checksum frame only after
            // consuming its slot, using the expected number as the basis.
            if !message.checksum_ok {
                self.next_number = expected_number.wrapping_add(1);
            }
            if !pmu_events::is_reply(&self.message) {
                let now = io.event_time()?;
                self.statistics.record(now, &self.message);
                let key = (self.message[5], self.message[6]);
                if key == pmu_events::DETACHED {
                    self.detach_pending = false;
                }
                io.event(pmu_events::handler(key.0, key.1), &self.message)?;
                continue;
            }
            let Ok(pmu_reply::Message::Command { sequence, flags }) =
                pmu_reply::classify(&self.message[..declared])
            else {
                return Err(NOT_SUPPORTED);
            };
            let active = self
                .pending
                .filter(|pending| sequence == pending.sequence && !pending.done);
            if frame_irregular {
                let mutating_voltage = match active {
                    Some(pending) => pending.is_mutating_voltage(),
                    None => self.is_cancelled_mutating_voltage_owner(sequence),
                };
                let vf_status = match active {
                    Some(pending) => pending.fixed_surface == Some(FixedSurface::ClkVfPointStatus),
                    None => {
                        self.fixed_surface_owner(FixedSurface::ClkVfPointStatus) == Some(sequence)
                    }
                };
                // Only a late reply: an active one completes, and its outcome
                // says that it was irregular.
                let late_group_set = active.is_none()
                    && FixedSurface::THERM_AND_FAN_SETS
                        .iter()
                        .any(|&surface| self.fixed_surface_owner(surface) == Some(sequence));
                // Stock divergences SD-36, SD-107 and SD-142: irregular replies
                // cannot complete or retire these owners.
                if mutating_voltage || vf_status || late_group_set {
                    // A polling waiter can drain past an unrelated late reply.
                    // Active replies and direct service still report the refusal.
                    if active.is_none() && self.in_poll {
                        continue;
                    }
                    return Err(INVALID_STATE);
                }
            }
            let pending = match active {
                Some(pending) => pending,
                None => {
                    // Phase 3 (`_nv052433rm` 0xa07689): retire without
                    // copying into the caller's buffer. Clear `cancelled_mask`
                    // before `retire` so a partial retirement error cannot
                    // double-release or re-retire the slot. Release late
                    // VOLT and VF ownership only after retirement succeeds.
                    if let Some(slot) = self.take_cancelled(sequence) {
                        self.retire(io, slot)?;
                        self.release_cancelled_after_retire(sequence);
                        continue;
                    }
                    return Err(NOT_SUPPORTED);
                }
            };
            // The message is consumed, so this reply can't come again: the
            // request is over and its slot is given back even when the copy
            // fails. The original also only reports a failed copy (0xa07e58)
            // and retires the sequence.
            self.pending = Some(Pending {
                done: true,
                reply_copy: ReplyCopy::None,
                ..pending
            });
            let copied = Self::copy_reply(io, &pending, flags, reply);
            if let (Ok(reply_copy), Some(active)) = (copied, self.pending.as_mut()) {
                active.reply_copy = reply_copy;
            }
            let retired = self.retire(io, pending.slot);
            if retired.is_err() && pending.fixed_surface == Some(FixedSurface::ClkVfPointStatus) {
                // Retirement may have partially released the command slot.
                // Keep VF output unavailable for the rest of this session.
                self.set_fixed_surface_owner(FixedSurface::ClkVfPointStatus, sequence);
            }
            // The copy failed first, so its status is the one to report.
            copied.map(|_| ()).and(retired)?;
        }
    }

    /// The reply of `pending`, which the PMU wrote over the request in the
    /// command element.
    fn copy_reply<S: Io>(
        io: &mut S,
        pending: &Pending,
        flags: u8,
        reply: &mut [u8],
    ) -> Result<ReplyCopy, NvStatus> {
        let Slot { queue, index, .. } = pending.slot;
        let source = queue.offset() + index * COMMAND_ELEMENT + REQUEST_OFFSET;
        // With flags bit 1 the original copies 0x10 bytes into a buffer
        // of its own: the caller's request keeps what was posted.
        if flags & 2 != 0 {
            let mut short = [0u8; 0x10];
            io.surface_read(source, &mut short)?;
            Ok(ReplyCopy::PrivateShort)
        } else {
            // A caller's buffer shorter than the pending request is a
            // refusal, never an index past its end.
            let target = reply.get_mut(..pending.bytes).ok_or(INVALID_STATE)?;
            io.surface_read(source, target)?;
            Ok(ReplyCopy::CallerFull)
        }
    }

    /// `_nv028653rm` for a reply, in time or late: the command memory, then
    /// the queue element (`_nv013390rm`, which reads the head).
    fn retire<S: Io>(&mut self, io: &mut S, slot: Slot) -> Result<(), NvStatus> {
        let released = match self.memory.as_mut() {
            Some(memory) => memory
                .release(u32::from(slot.heap_offset))
                .map_err(|_| INVALID_STATE),
            None => Ok(()),
        };
        self.elements[slot.queue as usize].in_use &= !Elements::bit(slot.index);
        let head = io.read32(slot.queue.head())?;
        self.elements[slot.queue as usize].advance(head);
        released
    }

    /// What a wait pass runs when the PMU interrupt was pending.
    fn pass<S: Io>(&mut self, io: &mut S, reply: &mut [u8]) -> Result<(), NvStatus> {
        match self.interrupt_entry {
            Some(gate) => pmu_irq_service::service(io, self, &gate, reply).map(|_| ()),
            None => self.receive(io, reply),
        }
    }

    /// Polling wait of _nv052635rm for a condition on the transport: one
    /// interrupt service pass per iteration, one more after expiry.
    pub fn wait<S: Io>(
        &mut self,
        io: &mut S,
        line: u32,
        scratch: &mut [u8],
        done: fn(&Self) -> bool,
    ) -> Result<NvStatus, NvStatus> {
        if done(self) {
            return Ok(NvStatus::OK);
        }
        let mut timeout = io.timeout_start()?;
        self.poll(io, line, scratch, &mut timeout, done)
    }

    /// The loop of _nv052635rm, for a timeout already started.
    fn poll<S: Io>(
        &mut self,
        io: &mut S,
        line: u32,
        scratch: &mut [u8],
        timeout: &mut S::Timeout,
        done: impl Fn(&Self) -> bool,
    ) -> Result<NvStatus, NvStatus> {
        let was_in_poll = self.in_poll;
        self.in_poll = true;
        let status = self.poll_inner(io, line, scratch, timeout, done);
        self.in_poll = was_in_poll;
        status
    }

    fn poll_inner<S: Io>(
        &mut self,
        io: &mut S,
        line: u32,
        scratch: &mut [u8],
        timeout: &mut S::Timeout,
        done: impl Fn(&Self) -> bool,
    ) -> Result<NvStatus, NvStatus> {
        loop {
            if io.interrupt_pass()? {
                self.pass(io, scratch)?;
            }
            if done(self) {
                return Ok(NvStatus::OK);
            }
            let status = io.timeout_check(timeout, line)?;
            if status == TIMEOUT {
                if io.interrupt_pass()? {
                    self.pass(io, scratch)?;
                }
                return Ok(if done(self) { NvStatus::OK } else { TIMEOUT });
            }
            if status != NvStatus::OK {
                return Err(NOT_SUPPORTED);
            }
        }
    }

    /// _nv052461rm: one synchronous request on the low-priority queue.  The
    /// reply overwrites `request`.
    pub fn execute<S: Io>(&mut self, io: &mut S, request: &mut [u8]) -> Result<NvStatus, NvStatus> {
        self.execute_on(io, Queue::Low, request)
    }

    /// Like [`Self::execute`], returning per-execution copy and framing
    /// evidence alongside the transport status without duplicating dispatch.
    pub fn execute_outcome<S: Io>(&mut self, io: &mut S, request: &mut [u8]) -> ExecuteOutcome {
        self.execute_with_scratch_outcome(io, Queue::Low, request, 0, None)
    }

    /// Read the full GV100 VF status window in a single synchronous operation.
    /// The pending command scopes the window until retirement. The exclusive
    /// transport and I/O borrows continue through the copy, so no second
    /// submission on this transport can intervene. A timed-out command holds
    /// the window until a clean matching late reply retires it or teardown
    /// clears the transport's bookkeeping.
    ///
    /// A caller must hold the current mapping stable for the entire call and
    /// establish VFE readiness and queue freshness separately. Use `out` only
    /// on success. A failed I/O copy may have modified part of it.
    pub fn read_gv100_vf_status<S: Io>(
        &mut self,
        io: &mut S,
        out: &mut [u8; super::pmu_clk_vf_status::RM_WINDOW_BYTES],
    ) -> Result<(), NvStatus> {
        use super::pmu_clk_vf_status::{
            build_clk_vf_point_get_status_rpc, CLK_VF_POINT_STATUS_OFFSET, HEADER_BYTES,
        };

        let mut request = build_clk_vf_point_get_status_rpc();
        let outcome = self.execute_with_scratch_outcome(
            io,
            Queue::Low,
            &mut request,
            HEADER_BYTES,
            Some(FixedSurface::ClkVfPointStatus),
        );
        let status = outcome.status?;
        if status != NvStatus::OK {
            return Err(status);
        }
        if self.failed || !outcome.published || !outcome.has_clean_caller_reply() {
            return Err(INVALID_STATE);
        }
        io.surface_read(CLK_VF_POINT_STATUS_OFFSET as u32, out)
    }

    /// _nv052461rm with its queue argument.
    pub fn execute_on<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        self.execute_with_scratch(io, queue, request, 0)
    }

    /// _nv052461rm with explicit DMEM `scratch_bytes` (`param_5`, required by
    /// `BOARDOBJ_GRP_CMD` `_nv012207rm`).
    pub fn execute_with_scratch<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
    ) -> Result<NvStatus, NvStatus> {
        self.execute_with_scratch_scoped(io, queue, request, scratch_bytes, None)
            .status
    }

    /// Like [`Self::execute_with_scratch`], returning the full [`ExecuteOutcome`]
    /// (`status`, `published`, `reply_copy`, `irregular`) and optionally scoping
    /// cancellation ownership to a [`FixedSurface`], so fail-closed callers can
    /// require a full caller-buffer reply copy and clean MSGQ framing (`SD-28`)
    /// and track publication before a timeout or transport error.
    pub fn execute_with_scratch_outcome<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
        fixed_surface: Option<FixedSurface>,
    ) -> ExecuteOutcome {
        self.execute_with_scratch_scoped(io, queue, request, scratch_bytes, fixed_surface)
    }

    /// Like [`Self::execute_with_scratch`], scoped to a shared fixed
    /// super-surface region.
    ///
    /// Returns `Ok(STATE_IN_USE)` without allocating or publishing if `surface`
    /// is still held by an unretired cancelled command. For
    /// [`FixedSurface::VoltRailSet`], returns `Err(INVALID_STATE)` once
    /// [`Self::has_lost_voltage_authority`] is latched. If the published
    /// command exits before its reply arrives, `cancel_published` associates
    /// `surface` with that cancelled sequence until its matching late reply
    /// releases it or `shut_down` runs. Callers must pass
    /// [`FixedSurface::VoltRailSet`] for group `VOLT_RAIL` `CMD_SET` commands
    /// and leave live `0x0e/0x02` unscoped: an unscoped group timeout leaves
    /// the `VoltRailSet` owner unset, while scoping a live `0x0e/0x02` as
    /// `VoltRailSet` records both.
    pub fn execute_with_scratch_for_fixed_surface<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
        surface: FixedSurface,
    ) -> Result<NvStatus, NvStatus> {
        self.execute_with_scratch_scoped(io, queue, request, scratch_bytes, Some(surface))
            .status
    }

    fn execute_with_scratch_scoped<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
        fixed_surface: Option<FixedSurface>,
    ) -> ExecuteOutcome {
        self.execute_with_scratch_gated(io, queue, request, scratch_bytes, fixed_surface, false)
    }

    fn execute_with_scratch_gated<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
        fixed_surface: Option<FixedSurface>,
        allow_fan_load: bool,
    ) -> ExecuteOutcome {
        self.execute_irregular = false;
        self.last_execute_published = false;
        let mut reply_copy = ReplyCopy::None;
        let status = if self.failed {
            Err(INVALID_STATE)
        } else if request.len() < 0x10 {
            Err(NvStatus::INVALID_ARGUMENT)
        } else if !allow_fan_load && is_fan_load_rpc(request) {
            // Refuse untracked raw `FAN_LOAD` on all public `execute*` routes
            // regardless of payload length, flags, `bLoad`, queue, scratch, or
            // fixed surface (stock divergence SD-29).
            Err(NOT_SUPPORTED)
        } else {
            self.execute_with_scratch_inner(
                io,
                queue,
                request,
                scratch_bytes,
                fixed_surface,
                &mut reply_copy,
            )
        };
        let irregular = core::mem::take(&mut self.execute_irregular);
        ExecuteOutcome {
            status,
            published: self.last_execute_published,
            reply_copy,
            irregular,
        }
    }

    fn execute_with_scratch_inner<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        request: &mut [u8],
        scratch_bytes: usize,
        fixed_surface: Option<FixedSurface>,
        reply_copy: &mut ReplyCopy,
    ) -> Result<NvStatus, NvStatus> {
        // Identify live `VOLT_SET_VOLTAGE` (`0x0e/0x02`) from the original
        // outbound request before any wait or reply copy can overwrite it
        // (stock divergence SD-36).
        let live_voltage_set =
            request[1] == pmu_volt::UNIT_VOLT && request[2] == pmu_volt::FUNC_VOLT_SET_VOLTAGE;
        if self.voltage_authority_lost
            && Pending::is_mutating_voltage_command(live_voltage_set, fixed_surface)
        {
            return Err(INVALID_STATE);
        }
        if !self.ready {
            return Ok(NOT_READY);
        }
        if fixed_surface.is_some_and(|surface| self.is_fixed_surface_held(surface)) {
            return Ok(STATE_IN_USE);
        }
        if request.len() > REQUEST_BYTES_LIMIT {
            return Ok(TOO_LARGE);
        }
        request[0xc..0x10].fill(0);
        request[4] = STATUS_PRESET;
        match request[0] & 3 {
            0 => {}
            1 => return Ok(NO_CALLBACK),
            _ => return Err(NOT_SUPPORTED),
        }
        let Some(sequence) = self.next_sequence() else {
            return Ok(NO_MEMORY);
        };
        let mut timeout = io.timeout_start()?;
        let heap_bytes = (request.len().saturating_add(scratch_bytes) + 0x17) & !3;
        if heap_bytes >= COMMAND_ELEMENT as usize {
            return Ok(NO_MEMORY);
        }
        let mut allocation = self.allocate_command(heap_bytes)?;
        if allocation == Allocation::Pending {
            // Unanswered commands hold the memory. Only a message pass can
            // take their late replies, so refusing here without one would
            // refuse every later request too, even from a PMU that answers.
            let waited = self.poll(io, MEMORY_CHECK_LINE, request, &mut timeout, |transport| {
                transport
                    .memory
                    .as_ref()
                    .is_some_and(|memory| memory.largest_free_bytes() as usize >= heap_bytes)
            })?;
            if waited != NvStatus::OK {
                return Ok(TIMEOUT);
            }
            allocation = self.allocate_command(heap_bytes)?;
        }
        let Allocation::Allocated { offset: reserved } = allocation else {
            return Err(NOT_SUPPORTED);
        };
        self.last_sequence = sequence;
        // Until the queue-head store the PMU cannot see the command, and no
        // pending or cancelled record holds its memory: an exit before the
        // store gives the reservation back. `Io::write32` returning `Err`
        // means the store was not issued. After the store the PMU may own
        // the memory and only its reply releases it.
        let published = self.publish(
            io,
            queue,
            reserved,
            sequence,
            request,
            scratch_bytes,
            &mut timeout,
        );
        let slot = match published {
            Ok(Some(slot)) => slot,
            unpublished => {
                // `reserved` is the start `allocate` just returned.
                if let Some(memory) = self.memory.as_mut() {
                    let _ = memory.release(reserved);
                }
                // No element came free within the request's timeout: the
                // original returns that 0x65 (0xa06c51) after giving back
                // the memory and the sequence.
                return unpublished.map(|_| TIMEOUT);
            }
        };
        self.last_execute_published = true;
        self.elements[queue as usize].in_use |= Elements::bit(slot.index);
        self.pending = Some(Pending {
            slot,
            sequence,
            bytes: request.len(),
            done: false,
            reply_copy: ReplyCopy::None,
            fixed_surface,
            live_voltage_set,
        });
        // The pending record ends with this call on every exit: a provider
        // failure inside the wait must not leave it for a later caller's
        // shorter buffer.
        let waited = self.poll(io, REPLY_CHECK_LINE, request, &mut timeout, |transport| {
            transport.pending.is_some_and(|pending| pending.done)
        });
        // `_nv028625rm` (0x5726f2): phase = 3, DMEM kept. `_nv052441rm`
        // (0xa07258) returns 0x65 without a transport-wide failed flag.
        // An `Err` exit with the reply still outstanding is cancelled the
        // same way: the PMU may still own the command, so its sequence and
        // memory stay reserved until the late reply retires them.
        if let Some(pending) = self.pending.take() {
            *reply_copy = pending.reply_copy;
            if !pending.done {
                self.cancel_published(pending);
            }
        }
        let status = waited?;
        if status != NvStatus::OK {
            return Ok(status);
        }
        Ok(match firmware_status(request[5]) {
            NvStatus(0x2a) => NOT_SUPPORTED,
            status => status,
        })
    }

    /// The post of `_nv052441rm` up to and including the queue-head store:
    /// what the published command occupies. `None` means the queue stayed
    /// full until the timeout; then and on `Err` the store was not issued.
    #[allow(clippy::too_many_arguments)]
    fn publish<S: Io>(
        &mut self,
        io: &mut S,
        queue: Queue,
        reserved: u32,
        sequence: u8,
        request: &mut [u8],
        scratch_bytes: usize,
        timeout: &mut S::Timeout,
    ) -> Result<Option<Slot>, NvStatus> {
        let heap_offset = u16::try_from(reserved).map_err(|_| INVALID_STATE)?;
        let index = io.read32(queue.head())?;
        io.read32(queue.head())?;
        io.read32(queue.head())?;
        if index >= ELEMENTS {
            return Err(INVALID_STATE);
        }
        // Only this function moves the head, so `index` stays valid while
        // the passes below retire elements. The advance here is for a head
        // that was not 0 when the queue was set up: elements before it that
        // never held a command of ours are free.
        self.elements[queue as usize].advance(index);
        if self.elements[queue as usize].is_full(index) {
            let waited = self.poll(io, QUEUE_CHECK_LINE, request, timeout, |transport| {
                !transport.elements[queue as usize].is_full(index)
            })?;
            if waited != NvStatus::OK {
                return Ok(None);
            }
        }
        let (header, _) =
            command_header_with_scratch(index, heap_offset, sequence, request, scratch_bytes)
                .ok_or(INVALID_STATE)?;
        io.surface_write_command(queue.offset() + index * COMMAND_ELEMENT, &header, request)?;
        io.bus_flush()?;
        io.write32(queue.head(), (index + 1) % ELEMENTS)?;
        Ok(Some(Slot {
            queue,
            index,
            heap_offset,
        }))
    }

    fn allocate_command(&mut self, bytes: usize) -> Result<Allocation, NvStatus> {
        let memory = self.memory.as_mut().ok_or(NOT_SUPPORTED)?;
        Ok(memory.allocate(bytes as u16))
    }

    fn sequence_in_use(&self, sequence: u8) -> bool {
        self.pending
            .is_some_and(|pending| pending.sequence == sequence)
            || Self::cancelled_bit(sequence)
                .is_some_and(|bit| (self.cancelled_mask | self.cancelled_volt_set_mask) & bit != 0)
            || FixedSurface::RELEASE_AFTER_RETIRE
                .iter()
                .any(|&surface| self.fixed_surface_owner(surface) == Some(sequence))
    }

    /// `_nv028648rm`: successor of the last allocated index, wrapping, skipping
    /// any slot that is not free (including phase 3).
    fn next_sequence(&self) -> Option<u8> {
        let mut sequence = self.last_sequence;
        for _ in 0..SEQUENCES {
            sequence = (sequence + 1) % SEQUENCES;
            if !self.sequence_in_use(sequence) {
                return Some(sequence);
            }
        }
        None
    }

    fn clear_fixed_surface_owner(&mut self, sequence: u8, surfaces: &[FixedSurface]) {
        for &surface in surfaces {
            if self.fixed_surface_owner(surface) == Some(sequence) {
                self.set_fixed_surface_owner(surface, u8::MAX);
            }
        }
    }

    /// What a cancelled sequence still occupies, which the caller retires;
    /// `None` when the sequence was not cancelled. Clears `cancelled_mask`
    /// immediately so a partial retirement failure cannot re-retire or
    /// double-release the slot. Fan and THERM surfaces release here, while
    /// voltage and VF surfaces and live-voltage tracking wait for `retire` to succeed.
    fn take_cancelled(&mut self, sequence: u8) -> Option<Slot> {
        let bit = Self::cancelled_bit(sequence)?;
        if self.cancelled_mask & bit == 0 {
            return None;
        }
        let offset = self.cancelled_off.get(usize::from(sequence)).copied()?;
        let element = self.cancelled_element.get(usize::from(sequence)).copied()?;
        self.cancelled_mask &= !bit;
        self.clear_fixed_surface_owner(sequence, &FixedSurface::RELEASE_BEFORE_RETIRE);
        Some(Slot::from_element_byte(element, offset))
    }

    /// Releases the remaining fixed surfaces and live-voltage ownership for `sequence`
    /// once its matching late reply has cleanly retired.
    fn release_cancelled_after_retire(&mut self, sequence: u8) {
        if let Some(bit) = Self::cancelled_bit(sequence) {
            self.cancelled_volt_set_mask &= !bit;
        }
        self.clear_fixed_surface_owner(sequence, &FixedSurface::RELEASE_AFTER_RETIRE);
    }

    /// `_nv028625rm`: the sequence stays reserved and keeps its command
    /// memory and queue element. The mask bit and the two entries are stored
    /// together or not at all.
    fn cancel_published(&mut self, pending: Pending) {
        let (Some(bit), Some(offset), Some(element)) = (
            Self::cancelled_bit(pending.sequence),
            self.cancelled_off.get_mut(usize::from(pending.sequence)),
            self.cancelled_element
                .get_mut(usize::from(pending.sequence)),
        ) else {
            return;
        };
        *offset = pending.slot.heap_offset;
        *element = pending.slot.element_byte();
        self.cancelled_mask |= bit;
        if pending.live_voltage_set {
            self.cancelled_volt_set_mask |= bit;
        }
        if let Some(surface) = pending.fixed_surface {
            self.set_fixed_surface_owner(surface, pending.sequence);
        }
    }

    /// _nv043191rm -> _nv016743rm for a GPU without SEC2-managed bootstrap:
    /// ask the PMU to start a light-secure Falcon from its authenticated image.
    pub fn falcon_request<S: Io>(
        &mut self,
        io: &mut S,
        falcon: u32,
        flags: u32,
        region: (u32, u32),
    ) -> Result<NvStatus, NvStatus> {
        io.gpu_section(true)?;
        let status = self.falcon_request_body(io, falcon, flags, region);
        io.gpu_section(false)?;
        status
    }

    fn falcon_request_body<S: Io>(
        &mut self,
        io: &mut S,
        falcon: u32,
        flags: u32,
        region: (u32, u32),
    ) -> Result<NvStatus, NvStatus> {
        if falcon > 0x1e {
            return Ok(OUT_OF_RANGE);
        }
        if falcon == FALCON_FECS || falcon == FALCON_GPCCS {
            if flags > 7 {
                return Ok(OUT_OF_RANGE);
            }
        } else if flags != 0 {
            return Ok(OUT_OF_RANGE);
        } else if falcon == FALCON_PMU {
            return Ok(NOT_SUPPORTED);
        }
        if !self.region_sent {
            if !self.ready {
                return Err(NOT_READY);
            }
            let mut request = region_request(region.0, region.1);
            if self.execute(io, &mut request)? != NvStatus::OK {
                return Ok(GENERIC);
            }
            self.region_sent = true;
        }
        let Some(skip_reset) = io.falcon_lookup(falcon)? else {
            return Ok(GENERIC);
        };
        let mut request = bootstrap_request(falcon, !skip_reset);
        Ok(if self.execute(io, &mut request)? == NvStatus::OK {
            NvStatus::OK
        } else {
            GENERIC
        })
    }

    fn is_fan_binding_valid<S: super::fan_cooler::PmuFanIo>(
        &self,
        transport_id: u64,
        device: super::fan_cooler::PmuFanIdentity,
        io: &S,
    ) -> bool {
        self.transport_id == transport_id
            && self.fan_cooling.bound == Some(device)
            && io.pmu_fan_identity(self) == Some(device)
    }

    fn execute_pmu_fan_load_private<S: Io>(&mut self, io: &mut S, load: bool) -> PmuFanLoadReply {
        let mut rpc = build_pmu_fan_load_rpc(load);
        let outcome = self.execute_with_scratch_gated(io, Queue::Low, &mut rpc, 0, None, true);
        classify_pmu_fan_load_reply(outcome, self.failed)
    }

    /// Commits a verified GV100 fan session identity on this transport
    /// immediately (stock divergence SD-29).
    ///
    /// Preserves state for same-identity peer handles and allows replacing an
    /// existing identity only in the shutdown interval (`shut_down()` before
    /// `receive_init()`) on a non-failed transport with a strictly greater
    /// generation.
    pub(super) fn bind_fan_session<S: super::fan_cooler::PmuFanIo>(
        &mut self,
        io: &S,
    ) -> Option<(u64, super::fan_cooler::PmuFanIdentity)> {
        let device = io.pmu_fan_identity(self)?;
        let bind_fresh = match self.fan_cooling.bound {
            Some(current) if current == device => false,
            None => true,
            Some(current) => {
                !self.failed
                    && !self.ready
                    && self.fan_cooling.rollover_allowed
                    && device.generation > current.generation
            }
        };
        if bind_fresh {
            self.fan_cooling.bind_fresh(device);
        } else if self.fan_cooling.bound != Some(device) {
            return None;
        }
        Some((self.transport_id, device))
    }

    pub(super) fn fan_cooling_snapshot<S: super::fan_cooler::PmuFanIo>(
        &self,
        transport_id: u64,
        device: super::fan_cooler::PmuFanIdentity,
        io: &S,
    ) -> Option<(
        super::fan_cooler::VbiosCoolingConfig,
        super::fan_cooler::PmuFanOwnership,
    )> {
        self.is_fan_binding_valid(transport_id, device, io)
            .then(|| (self.fan_cooling.vbios(), self.fan_cooling.ownership))
    }

    pub(super) fn set_bound_fan_vbios<S: super::fan_cooler::PmuFanIo>(
        &mut self,
        transport_id: u64,
        device: super::fan_cooler::PmuFanIdentity,
        io: &S,
        summary: super::fan_cooler::VbiosFanTableSummary,
    ) -> Result<(), u32> {
        if !self.is_fan_binding_valid(transport_id, device, io) {
            return Err(INVALID_STATE.0);
        }
        self.fan_cooling.set_vbios(summary);
        Ok(())
    }

    /// Atomically verifies binding, issues `RM_PMU_RPC_ID_FAN_LOAD(load)` over
    /// LPQ, and records the resulting ownership transition before returning
    /// (stock divergence SD-29).
    pub(super) fn execute_bound_fan_load<S: super::fan_cooler::PmuFanIo>(
        &mut self,
        transport_id: u64,
        device: super::fan_cooler::PmuFanIdentity,
        io: &mut S,
        load: bool,
    ) -> PmuFanLoadReply {
        if !self.is_fan_binding_valid(transport_id, device, io) {
            return PmuFanLoadReply::Rejected(INVALID_STATE.0);
        }
        let reply = self.execute_pmu_fan_load_private(io, load);
        self.fan_cooling.ownership = self.fan_cooling.ownership.transition(load, reply);
        reply
    }
}

#[cfg(test)]
#[path = "pmu_fbq_tests.rs"]
mod tests;
