use core::{
    cell::{Cell, RefCell},
    hint::black_box,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    fan_cooler::{self, PmuFanOwnership},
    gv100_p0_boost::{VID0_PWM_0, VID0_PWM_1},
    gv100_pmu_tables, pmu_bar2, pmu_events,
    pmu_fbq::{
        self, FixedSurface, Io, Queue, Transport, COMMAND_ELEMENT, ELEMENTS, HPQ_HEAD, LPQ_HEAD,
        LPQ_OFFSET, MESSAGE_ELEMENT, MSGQ_HEAD, MSGQ_OFFSET, MSGQ_TAIL, REQUEST_OFFSET,
    },
    pmu_irq_service::{self, self as irq},
    pmu_level, pmu_unload, pmu_volt,
    registers::RegisterIo,
};
use nv_rs_core::mmu::bar2_setup::{self, Inputs, Plan, Wait};
use pmu_volt::{
    SS_OFF_VOLT_RAIL_GET_STATUS as BASE, SS_SIZE_VOLT_RAIL_GET_STATUS as SIZE,
    VOLT_RAIL_STATUS_ENTRY_BYTES as ENTRY, VOLT_RAIL_STATUS_HDR_BYTES as HDR,
};
use std::collections::BTreeMap;

mod clock {
    use super::*;
    thread_local! {
        pub static NS: Cell<u64> = const { Cell::new(0) };
    }
    pub struct LinuxClock;
    impl LinuxClock {
        pub fn monotonic_ns(self) -> u64 {
            NS.get()
        }
    }
}

#[derive(Default)]
struct State {
    transport: RefCell<Transport>,
    budget: RefCell<Option<u64>>,
    volt_pacing: RefCell<pmu_volt::VoltAskPacing>,
    status_shape: RefCell<Option<(u32, u16)>>,
    input_limits: RefCell<gv100_pmu_tables::PwrInputLimits>,
    input_limit_logged: RefCell<bool>,
    power_req_buf: RefCell<Vec<u8>>,
    pmu_vbios: RefCell<Option<PmuVbios>>,
    fan_channel_row: RefCell<Option<(u8, [u8; pmu_volt::THERM_CHANNEL_ENTRY_BYTES])>>,
    fan: RefCell<Option<FanSession>>,
    therm_loaded: RefCell<bool>,
    kernel_state: RefCell<u32>,
    events: RefCell<u32>,
    deferred: RefCell<u32>,
    reset_pending: RefCell<bool>,
}

struct PmuVbios(Vec<u8>);

impl PmuVbios {
    fn tables(&self) -> Option<gv100_pmu_tables::Vbios<'_>> {
        gv100_pmu_tables::Vbios::new(&self.0, 0, 0x400, 0)
    }

    /// One type-1 fan policy names `channel`, which is provider 5 of GPU device 0.
    fn with_fan_policy(channel: u8) -> Self {
        let mut rom = vec![0u8; 0x400];
        rom[..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
        rom[11] = rom[..11].iter().fold(0u8, |sum, b| sum.wrapping_sub(*b));
        rom[12..18].copy_from_slice(&[b'P', 2, 0x60, 0, 0x40, 0]);
        // Thermal devices, thermal channels, fan policies.
        rom[0x54..0x56].copy_from_slice(&[0x00, 0x01]);
        rom[0x88..0x8a].copy_from_slice(&[0x10, 0x01]);
        rom[0x9c..0x9e].copy_from_slice(&[0x00, 0x02]);
        rom[0x100..0x105].copy_from_slice(&[0x10, 4, 3, 1, 1]);
        rom[0x110..0x114].copy_from_slice(&[0x10, 9, 5, 16]);
        for row in rom[0x119..0x169].chunks_exact_mut(5) {
            row.copy_from_slice(&[1, 0, 5, 0, 0]);
        }
        rom[0x200..0x209].copy_from_slice(&[0x10, 4, 54, 1, 1, 0, 0, 200, 0]);
        rom[0x204 + 53] = channel;
        Self(rom)
    }

    /// The policy of `with_fan_policy(0)` with a curve, and the cooler that it names.
    fn with_fan() -> Self {
        let Self(mut rom) = Self::with_fan_policy(0);
        rom[0x209..0x218].copy_from_slice(&[0x42, 0, 0xbe, 0xff, 0x23, 0x2b, 10, 1, 0, 2, 0x80, 0, 50, 50, 50]);
        rom[0x219..0x225].copy_from_slice(&[1, 0, 0x4c, 4, 2, 0, 0x4c, 4, 3, 0, 0x4c, 4]);
        rom[0x204 + 49] = 0xff;
        rom[0x98..0x9a].copy_from_slice(&[0x00, 0x03]);
        rom[0x300..0x304].copy_from_slice(&[0x10, 4, 26, 1]);
        rom[0x304..0x311].copy_from_slice(&[2, 1, 10, 90, 0x3d, 3, 0, 0x10, 0, 0, 9, 0xa8, 0x61]);
        rom[0x311..0x31e].copy_from_slice(&[0, 0xa0, 0x0b, 0xa0, 0x0f, 0, 0x12, 0xb8, 0x0b, 0, 80, 0, 0]);
        // DCB 4.1 and its GPIO table: tach and PWM.
        rom[0x36..0x38].copy_from_slice(&[0x40, 0x03]);
        rom[0x340..0x34c].copy_from_slice(&[0x41, 35, 0, 0, 0, 0, 0xcb, 0xbd, 0xdc, 0x4e, 0x70, 0x03]);
        rom[0x370..0x380].copy_from_slice(&[0x41, 6, 2, 5, 0, 0, 21, 0x3d, 0, 0, 0, 16, 9, 0, 0, 0xa0]);
        Self(rom)
    }
}

// The standalone fixture cannot include the kernel GPU state module.
mod gpu {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PendingPmuVoltRestore {
        pub cur_uv: u32,
        pub target_uv: u32,
    }
}

fn with_parts_transport<R>(state: &State, f: impl FnOnce(&Transport) -> R) -> R {
    f(&state.transport.borrow())
}

struct Reg {
    retained_volt: Vec<gpu::PendingPmuVoltRestore>,
    cpuctl: Cell<u32>,
    pwm0: Cell<u32>,
    pwm1: Cell<u32>,
    pwm_reads: Vec<u32>,
    fail_read: Option<u32>,
    icd_sel: Cell<u32>,
    icd_writes: RefCell<Vec<u32>>,
    fan_source: u32,
    fan_reads: usize,
}

impl RegisterIo for Reg {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.fan_reads += 1;
        Ok(match offset {
            _ if self.fail_read == Some(offset) => return Err(pmu_fbq::INVALID_STATE),
            0x11_8f10 => self.fan_source,
            0x2_04b0 => 0x60,
            other => panic!("unexpected register read {other:#x}"),
        })
    }
    fn write32(&mut self, offset: u32, _: u32) -> Result<(), NvStatus> {
        panic!("unexpected register write {offset:#x}")
    }
}

impl Default for Reg {
    fn default() -> Self {
        Self {
            retained_volt: Vec::new(),
            cpuctl: Cell::new(0),
            pwm0: Cell::new(0x00a0),
            pwm1: Cell::new(0x0043),
            pwm_reads: Vec::new(),
            fail_read: None,
            icd_sel: Cell::new(0),
            icd_writes: RefCell::new(Vec::new()),
            fan_source: 0x0800_0000,
            fan_reads: 0,
        }
    }
}

type LockedGpuRegisters = Reg;

impl Reg {
    fn retain_gv100_pmu_volt(&mut self, pending: gpu::PendingPmuVoltRestore) {
        self.retained_volt.push(pending);
    }

    fn pci_token(&self) -> u32 {
        0
    }
    fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
        if matches!(off, VID0_PWM_0 | VID0_PWM_1) {
            self.pwm_reads.push(off);
        }
        if self.fail_read == Some(off) {
            return Err(pmu_fbq::INVALID_STATE);
        }
        Ok(match off {
            0x0010_a100 => self.cpuctl.get(),
            0x0010_a20c => match self.icd_sel.get() >> 8 {
                0x15 => 0x0002_3695,
                0x14 => 0x0000_ff00,
                0x0e => 0x0000_0042,
                _ => 0,
            },
            fan_cooler::NV_PGC6_SCI_FAN_CFG0 => self.fan_source,
            VID0_PWM_0 => self.pwm0.get(),
            VID0_PWM_1 => self.pwm1.get(),
            other => panic!("unexpected register read {other:#x}"),
        })
    }
    fn write32(&mut self, off: u32, val: u32) -> Result<(), NvStatus> {
        assert_eq!(off, 0x0010_a200);
        self.icd_sel.set(val);
        self.icd_writes.borrow_mut().push(val);
        Ok(())
    }
}

fn nv_rs_pci_gpu_id(_: u32) -> u32 {
    0
}

thread_local! {
    static POWER_LOGS: RefCell<Vec<(u32, u32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    static SCALE_LOGS: RefCell<Vec<(u32, u32, u32, u32, u32)>> = const { RefCell::new(Vec::new()) };
    static FORBID_SET: Cell<bool> = const { Cell::new(false) };
    static FAN_CONTROL: Cell<bool> = const { Cell::new(true) };
    static FAN_LOGS: RefCell<Vec<(u32, u32, bool)>> = const { RefCell::new(Vec::new()) };
    static POWER_UPLOADS: Cell<usize> = const { Cell::new(0) };
}

fn reset_logs() {
    POWER_LOGS.with(|v| v.borrow_mut().clear());
    SCALE_LOGS.with(|v| v.borrow_mut().clear());
    FORBID_SET.set(false);
}

#[test]
fn staged_rail_claim_is_refused_at_unload_entry_and_after_remap() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let io = &mut PmuIo::started(&state, &rpc);
    let base = io.space.surface_offset();
    let claim = io.space.claim_surface().unwrap();
    let mut entry = [0; ENTRY];
    let offset = BASE + HDR as u32;
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Ok(())
    );
    assert_eq!(io.rail_reads, [(offset, ENTRY)]);
    io.rail_reads.clear();
    entry.fill(0x5a);
    let writes = io.bar2_bytes_written;

    unload_entry(io);
    assert_eq!(io.space.surface_offset(), base);
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Err(NvStatus(0x40)),
        "unload entry must reject the acquired claim"
    );
    assert_eq!(runtime_pmu_volt_rail_status(io, 0), (0x84, None));
    assert!(io.posts.is_empty());
    assert!(io.rail_reads.is_empty());
    assert_eq!(io.bar2_bytes_written, writes);

    io.remap_surface();
    assert_eq!(io.space.surface_offset(), base);
    let current = io.space.claim_surface().unwrap();
    assert_ne!(current, claim);
    assert_eq!(
        pmu_read_claimed_surface(io, claim, offset, &mut entry),
        Err(NvStatus(0x40)),
        "a new mapping at the same extent must reject the old claim"
    );
    assert!(io.rail_reads.is_empty());
    assert_eq!(entry, [0x5a; ENTRY]);
    assert_eq!(
        pmu_read_claimed_surface(io, current, offset, &mut entry),
        Ok(())
    );
    assert_eq!(io.rail_reads, [(offset, ENTRY)]);
}

#[test]
fn rail_claim_lost_during_the_command_refuses_the_readback() {
    for loss in [ClaimLoss::Revoked, ClaimLoss::Remapped] {
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        let base = io.space.surface_offset();
        let claim = io.space.claim_surface().unwrap();
        io.claim_loss_on_reply = Some(loss);

        assert_eq!(
            runtime_pmu_volt_rail_status(io, 0),
            (0x85, None),
            "{loss:?}: the readback must use the claim taken before staging"
        );
        assert!(io.rail_reads.is_empty(), "{loss:?}");
        // The command itself completed, and the surface is still mapped at the
        // same offset, so only the lost claim can have refused the readback.
        assert_eq!(io.posts.len(), 1, "{loss:?}");
        assert!(!io.held(), "{loss:?}");
        assert!(base.is_some());
        assert_eq!(io.space.surface_offset(), base, "{loss:?}");
        match loss {
            ClaimLoss::Revoked => assert_eq!(io.space.claim_surface(), None),
            ClaimLoss::Remapped => assert_ne!(io.space.claim_surface().unwrap(), claim),
        }
    }
}

#[test]
fn surface_address_checks_both_relative_and_absolute_end() {
    let invalid = Err(NvStatus::INVALID_ARGUMENT);
    assert_eq!(pmu_surface_at(0x1000, 8, 4, 4), Ok(0x1004));
    assert_eq!(pmu_surface_at(0x1000, 8, 4, 5), invalid);
    assert_eq!(pmu_surface_at(0, u64::MAX, u32::MAX, 1), invalid);
    assert_eq!(pmu_surface_at(u32::MAX, 8, 1, 1), invalid);
    assert_eq!(pmu_surface_at(u32::MAX - 1, 8, 1, 1), invalid);
}

fn nv_rs_v100_fan_control() -> bool {
    FAN_CONTROL.get()
}

fn nv_rs_fan_start_log(_: u32, step: u32, status: u32, open_fails: bool) {
    FAN_LOGS.with(|v| v.borrow_mut().push((step, status, open_fails)));
}

fn runtime_pmu_power_upload_groups(_: &mut PmuIo<'_, '_>) -> Option<(u32, u16, usize)> {
    POWER_UPLOADS.set(POWER_UPLOADS.get() + 1);
    None
}

struct StartP0 {
    touched: bool,
    pending_pmu_volt: Option<()>,
}

mod bar1_bringup {
    #[derive(Debug, PartialEq)]
    pub enum RuntimeHoldError {
        Startup(i32),
    }
}

fn scale_logs() -> Vec<(u32, u32, u32, u32, u32)> {
    SCALE_LOGS.with(|v| v.borrow().clone())
}

fn nv_rs_pmu_power_log(_: u32, stage: u32, a: u32, b: u32, c: u32) {
    POWER_LOGS.with(|v| v.borrow_mut().push((stage, a, b, c)));
}

#[allow(clippy::too_many_arguments)]
fn nv_rs_volt_scale_log(
    _: u32,
    diag_load_st: u32,
    get_st: u32,
    set_st: u32,
    boot_uv: u32,
    target_uv: u32,
    _: u32,
    _: u32,
) {
    SCALE_LOGS.with(|v| {
        v.borrow_mut()
            .push((diag_load_st, get_st, set_st, boot_uv, target_uv))
    });
}

fn nv_rs_os_busy_us(_: u32) {
    if FORBID_SET.get() {
        panic!("unexpected VOLT_SET_VOLTAGE delay");
    }
}

macro_rules! field {
    ($io:ident, volt_rpc_buf) => {
        &mut *$io.rpc.borrow_mut()
    };
    ($io:ident, space) => {
        &mut $io.space
    };
    ($io:ident, $f:ident) => {
        &mut *$io.state.$f.borrow_mut()
    };
}

/* PRODUCTION */

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Silent,
    Reject,
    Before,
    Copy,
    Ack,
    Fw(u8),
    AutoReply,
    ReplyWithClass(u8),
    /// A reply with these flags, this change to its checksum and this firmware status.
    Unclean(u8, u8, u8),
}

const NOTE_PMU_UNLOAD: u32 = 0;
const NOTE_EVENTS: u32 = 0;

struct Parts {
    notes: Notes,
}

struct Notes;

impl Notes {
    fn note(&self, _: u32, _: u32) {}
}

/// How the claim is lost once the reply is queued.
#[derive(Clone, Copy, Debug)]
enum ClaimLoss {
    Revoked,
    Remapped,
}

struct Post {
    seq: u8,
    command: [u8; 4],
}

#[derive(Clone, Copy, Debug)]
enum SetFault {
    Reject,
    Ack(NvStatus),
    Short,
    Irregular,
    Silent,
}

struct PmuIo<'a, 'b> {
    state: &'a State,
    parts: Parts,
    rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>,
    registers: Reg,
    regs: BTreeMap<u32, u32>,
    surface: Vec<u8>,
    space: pmu_bar2::Space,
    mode: Mode,
    live_uv: u32,
    max_limit_uv: u32,
    rail_writes: Vec<(u32, usize)>,
    bar2_bytes_written: usize,
    command_bytes_written: usize,
    rail_set_bytes_written: usize,
    rail_reads: Vec<(u32, usize)>,
    posts: Vec<Post>,
    rail_set_posts: Vec<u8>,
    rail_set_mode: Option<(usize, Mode)>,
    /// The reply mode of one THERM or FAN command, by class. FAN_LOAD has its load byte there.
    therm_set_mode: Option<(u8, Mode)>,
    interrupt_passes: usize,
    pwm_on_message: Option<(u32, u32)>,
    auto_replied: usize,
    set_rpcs: Vec<u32>,
    set_fault: Option<(u32, SetFault)>,
    next_ack_error: Option<NvStatus>,
    voltage_gets: usize,
    irregular_voltage_get: bool,
    /// This GET starts a PWM change, or ends the one that is pending.
    pwm_pending_on_get: Option<usize>,
    /// Where the rail ends after a SET, and the PWM period from then on.
    set_lands: Option<(u32, u32)>,
    halt_after_get: bool,
    sync_pwm: bool,
    fail_on_func: Option<u8>,
    fw_on_func: Option<(u8, u8)>,
    number: u16,
    /// The channel whose copy-out record cannot be read.
    copy_out_read_fails: Option<u8>,
    /// The (channel, mW) that the PMU puts into each copy-out.
    copy_out_power: Vec<(u8, u32)>,
    claim_loss_on_reply: Option<ClaimLoss>,
}

// Standalone host fixture linked against non-test `libnv_rs_core.rlib`, which
// cannot import `pmu_fbq::tests` (`#[cfg(test)]`) frame builders directly.
fn init_message(size: u16) -> [u8; MESSAGE_ELEMENT as usize] {
    let mut msg = [0u8; MESSAGE_ELEMENT as usize];
    msg[0] = 0x0f;
    msg[1] = 0x3c;
    msg[0x20..0x22].copy_from_slice(&0x0100u16.to_le_bytes());
    msg[0x22..0x24].copy_from_slice(&size.to_le_bytes());
    msg[0x24..0x26].copy_from_slice(&0x1234u16.to_le_bytes());
    msg
}

#[allow(clippy::too_many_arguments)]
fn custom_msg(
    unit: u8,
    size: u8,
    length: u16,
    b5: u8,
    b6: u8,
    seq: u8,
    flags: u8,
    number: u16,
) -> [u8; MESSAGE_ELEMENT as usize] {
    let mut msg = [0u8; MESSAGE_ELEMENT as usize];
    msg[0] = unit;
    msg[1] = size;
    msg[3] = seq;
    msg[5] = b5;
    msg[6] = b6;
    msg[0xa..0xc].copy_from_slice(&length.to_le_bytes());
    msg[0xc..0xe].copy_from_slice(&number.to_le_bytes());
    msg[0x14] = seq;
    msg[0x15] = flags;
    let covered = ((usize::from(length) + 7) & !3).min(msg.len());
    let mut sum = 0u16;
    for chunk in msg[..covered].chunks_exact(2) {
        sum = sum.wrapping_add(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    msg[0xe..0x10].copy_from_slice(&0u16.wrapping_sub(sum).to_le_bytes());
    msg
}

impl<'a, 'b> PmuIo<'a, 'b> {
    fn started(state: &'a State, rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>) -> Self {
        Self::started_with_command_bytes(state, rpc, 0x0400)
    }

    fn started_with_command_bytes(
        state: &'a State,
        rpc: &'b RefCell<[u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]>,
        command_bytes: u16,
    ) -> Self {
        let mut io = Self {
            state,
            parts: Parts { notes: Notes },
            rpc,
            registers: Reg::default(),
            regs: BTreeMap::from([
                (MSGQ_TAIL, 0),
                (MSGQ_HEAD, 1),
                (LPQ_HEAD, 0),
                (HPQ_HEAD, 0),
                (irq::IRQSTAT, irq::BIT_MESSAGE),
                (irq::IRQMASK, 0x387d),
                (irq::IRQDEST, 0x1_0072),
                (irq::MAILBOX0, 0),
            ]),
            surface: vec![0xa5; (BASE + SIZE) as usize],
            space: pmu_bar2::Space::new(0x2000, 2),
            mode: Mode::AutoReply,
            live_uv: 800_000,
            max_limit_uv: 875_000,
            rail_writes: Vec::new(),
            bar2_bytes_written: 0,
            command_bytes_written: 0,
            rail_set_bytes_written: 0,
            rail_reads: Vec::new(),
            posts: Vec::new(),
            rail_set_posts: Vec::new(),
            rail_set_mode: None,
            therm_set_mode: None,
            interrupt_passes: 0,
            pwm_on_message: None,
            auto_replied: 0,
            set_rpcs: Vec::new(),
            set_fault: None,
            next_ack_error: None,
            voltage_gets: 0,
            irregular_voltage_get: false,
            pwm_pending_on_get: None,
            set_lands: None,
            halt_after_get: false,
            sync_pwm: false,
            fail_on_func: None,
            fw_on_func: None,
            number: 1,
            copy_out_read_fails: None,
            copy_out_power: Vec::new(),
            claim_loss_on_reply: None,
        };
        io.map_surface();
        let init = init_message(command_bytes);
        io.surface[MSGQ_OFFSET as usize..][..MESSAGE_ELEMENT as usize].copy_from_slice(&init);
        let mut t = state.transport.borrow_mut();
        assert_eq!(t.receive_init(&mut io), Ok(NvStatus::OK));
        t.interrupt_entry = Some(irq::Gate::running(irq::STATE_INIT_DONE));
        *state.status_shape.borrow_mut() = Some((1, 1));
        io
    }

    fn held(&self) -> bool {
        self.surface_held(FixedSurface::VoltRailStatus)
    }

    fn surface_held(&self, surface: FixedSurface) -> bool {
        self.state.transport.borrow().is_fixed_surface_held(surface)
    }

    fn status_bytes_written(&self) -> usize {
        self.rail_writes.iter().map(|(_, n)| *n).sum()
    }

    fn map_surface(&mut self) {
        let plan = v100_plan();
        let mut bus = Quiet::new();
        let space = &mut self.space;
        space.instance_block_zero(&mut bus, &plan, 0x5000).unwrap();
        space
            .surface_zero(&mut bus, &plan, 0x100_0000, self.surface.len() as u64)
            .unwrap();
        assert_eq!(space.map_begin(&mut bus, &plan), Ok(Ok(pmu_bar2::VA_START)));
        assert_eq!(space.map_finish(&mut bus, &plan), Ok(NvStatus::OK));
        space.surface_cpu_map(&mut bus, &plan).unwrap();
    }

    fn remap_surface(&mut self) {
        assert_eq!(
            self.space
                .unmap(&mut Quiet::new(), &v100_plan(), pmu_bar2::VA_START),
            Ok(NvStatus::OK)
        );
        self.space.release().unwrap();
        self.map_surface();
    }

    fn surface_at(&self, off: u32, n: usize) -> Result<u32, NvStatus> {
        pmu_surface_at(
            self.space.surface_offset().unwrap(),
            self.surface.len() as u64,
            off,
            n,
        )
    }

    fn bar2_bytes(&mut self, off: u32, n: usize, f: impl Fn(usize) -> u8) -> Result<(), NvStatus> {
        let off = off - self.space.surface_offset().unwrap();
        if off >= BASE && off < BASE + SIZE {
            self.rail_writes.push((off, n));
        }
        let start = off as usize;
        let overlap = |base: u32, end: u32| {
            (start + n)
                .min(end as usize)
                .saturating_sub(start.max(base as usize))
        };
        self.bar2_bytes_written += n;
        self.command_bytes_written += overlap(pmu_fbq::HPQ_OFFSET, MSGQ_OFFSET);
        let rail = pmu_volt::SS_OFF_VOLT_RAIL_SET;
        self.rail_set_bytes_written += overlap(rail, rail + pmu_volt::SS_SIZE_VOLT_RAIL_SET);
        for (i, dst) in self.surface[start..][..n].iter_mut().enumerate() {
            *dst = f(i);
        }
        Ok(())
    }

    fn bar2_read_bytes(&mut self, off: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        let off = off - self.space.surface_offset().unwrap();
        if self.copy_out_read_fails.map(gv100_pmu_tables::copy_out_power_at) == Some(off) {
            return Err(NvStatus(0xffff));
        }
        if off >= BASE && off < BASE + SIZE {
            self.rail_reads.push((off, out.len()));
        }
        out.copy_from_slice(&self.surface[off as usize..][..out.len()]);
        Ok(())
    }

    fn enqueue_raw(&mut self, raw: &[u8; MESSAGE_ELEMENT as usize]) {
        let head = self.regs[&MSGQ_HEAD];
        let at = (MSGQ_OFFSET + head * MESSAGE_ELEMENT) as usize;
        self.surface[at..at + MESSAGE_ELEMENT as usize].copy_from_slice(raw);
        self.regs.insert(MSGQ_HEAD, (head + 1) % ELEMENTS);
        self.regs.insert(irq::IRQSTAT, irq::BIT_MESSAGE);
    }

    fn reply_frame(&mut self, seq: u8) -> [u8; MESSAGE_ELEMENT as usize] {
        self.reply_frame_with_flags(seq, 0)
    }

    fn reply_frame_with_flags(&mut self, seq: u8, flags: u8) -> [u8; MESSAGE_ELEMENT as usize] {
        let num = self.number;
        self.number += 1;
        custom_msg(0x0f, 24, 20, 0x0f, 4, seq, flags, num)
    }

    fn enqueue_reply(&mut self, seq: u8) {
        let msg = self.reply_frame(seq);
        self.enqueue_raw(&msg);
    }

    fn is_rail_group(&self, req: usize) -> bool {
        self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_BOARDOBJ_GRP_CMD
            && self.surface[req + 0x10] == pmu_volt::CLASS_VOLT_RAIL
    }

    fn posted_reply_mode(&self) -> Mode {
        if let Some((class, mode)) = self.therm_set_mode
            && self.posts.last().is_some_and(|post| matches!(post.command, [0x12 | 0x14, _, of, 0] if of == class))
        {
            return mode;
        }
        self.rail_set_mode
            .filter(|(ordinal, _)| {
                self.rail_set_posts.len() == *ordinal && self.rail_set_posts.last() == self.posts.last().map(|post| &post.seq)
            })
            .map_or(self.mode, |(_, mode)| mode)
    }

    fn set_synced_uv(&mut self, uv: u32) {
        self.live_uv = uv;
        let period = self.registers.pwm0.get() & 0x0fff;
        // The PMU rounds up to the next PWM step.
        let duty = (u64::from(uv - 300_000) * u64::from(period)).div_ceil(1_000_000);
        self.registers.pwm1.set(duty as u32);
    }

    fn record_set_reply(&mut self, target: u32) {
        if let Some((uv, period)) = self.set_lands {
            self.registers.pwm0.set(period);
            self.set_synced_uv(uv);
        } else if self.sync_pwm {
            self.set_synced_uv(target);
        } else {
            self.live_uv = target;
        }
    }

    fn fault_for_set(&self, target: Option<u32>) -> Option<SetFault> {
        self.set_fault
            .filter(|&(fault_uv, _)| Some(fault_uv) == target)
            .map(|(_, fault)| fault)
    }

    fn is_voltage_get(&self, req: usize) -> bool {
        self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_VOLT_RAIL_GET_VOLTAGE
    }

    fn volt_set_target(&self, req: usize) -> Option<u32> {
        (self.surface[req + 1] == pmu_volt::UNIT_VOLT
            && self.surface[req + 2] == pmu_volt::FUNC_VOLT_SET_VOLTAGE)
            .then(|| u32::from_le_bytes(self.surface[req + 0x1c..req + 0x20].try_into().unwrap()))
    }
}

impl Io for PmuIo<'_, '_> {
    type Timeout = ();

    fn read32(&mut self, r: u32) -> Result<u32, NvStatus> {
        if self.mode == Mode::Before && r == MSGQ_HEAD {
            return Err(pmu_fbq::INVALID_STATE);
        }
        Ok(*self.regs.get(&r).unwrap_or(&0))
    }

    fn write32(&mut self, r: u32, v: u32) -> Result<(), NvStatus> {
        if r == LPQ_HEAD || r == HPQ_HEAD {
            let queue_off = if r == LPQ_HEAD {
                LPQ_OFFSET
            } else {
                pmu_fbq::HPQ_OFFSET
            };
            let prev = self.regs[&r];
            let start = queue_off + prev * COMMAND_ELEMENT;
            let req = (start + REQUEST_OFFSET) as usize;
            let func = self.surface[req + 2];
            let set_target = self.volt_set_target(req);
            let set_fault = self.fault_for_set(set_target);
            if self.mode == Mode::Reject
                || self.fail_on_func == Some(func)
                || matches!(set_fault, Some(SetFault::Reject))
            {
                return Err(pmu_fbq::INVALID_STATE);
            }
            let seq = self.surface[start as usize + 0xb];
            self.posts.push(Post {
                seq,
                command: [
                    self.surface[req + 1],
                    func,
                    self.surface[req + 0x10],
                    self.surface[req + 0x11],
                ],
            });
            if self.is_voltage_get(req) {
                self.voltage_gets += 1;
            }
            if self.is_rail_group(req) && self.surface[req + 0x11] == 0 {
                self.rail_set_posts.push(seq);
            }
            if matches!(self.posted_reply_mode(), Mode::Silent | Mode::Before)
                || matches!(set_fault, Some(SetFault::Silent))
            {
                self.auto_replied = self.posts.len();
            }
            if let Some(target) = set_target {
                self.set_rpcs.push(target);
            }
        }
        if self.mode == Mode::Ack && r == irq::IRQSCLR {
            return Err(pmu_fbq::INVALID_STATE);
        }
        if r == irq::IRQSCLR {
            if let Some(error) = self.next_ack_error.take() {
                return Err(error);
            }
            let cur = self.regs[&irq::IRQSTAT];
            self.regs.insert(irq::IRQSTAT, cur & !v);
        } else if r == irq::IRQSSET {
            let cur = self.regs[&irq::IRQSTAT];
            self.regs.insert(irq::IRQSTAT, cur | v);
        } else {
            self.regs.insert(r, v);
        }
        Ok(())
    }

    fn surface_read(&mut self, o: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        if o < MSGQ_OFFSET && self.mode == Mode::Copy {
            return Err(pmu_fbq::INVALID_STATE);
        }
        out.copy_from_slice(&self.surface[o as usize..][..out.len()]);
        Ok(())
    }

    fn surface_write(&mut self, o: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.bar2_bytes(self.surface_at(o, bytes.len())?, bytes.len(), |i| bytes[i])
    }

    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }

    fn timeout_start(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }

    fn timeout_check(&mut self, _: &mut (), _: u32) -> Result<NvStatus, NvStatus> {
        Ok(pmu_fbq::TIMEOUT)
    }

    fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
        self.interrupt_passes += 1;
        if self.mode == Mode::Before || self.regs[&MSGQ_HEAD] != self.regs[&MSGQ_TAIL] {
            if let Some((period, duty)) = self.pwm_on_message.take() {
                self.registers.pwm0.set(period);
                self.registers.pwm1.set(duty);
            }
            self.regs.insert(irq::IRQSTAT, irq::BIT_MESSAGE);
            return Ok(true);
        }
        if matches!(self.mode, Mode::Silent | Mode::Reject)
            || self.posts.len() <= self.auto_replied
        {
            return Ok(false);
        }
        self.auto_replied = self.posts.len();
        let idx = (self.regs[&LPQ_HEAD] + ELEMENTS - 1) % ELEMENTS;
        let at = (LPQ_OFFSET + idx * COMMAND_ELEMENT + REQUEST_OFFSET) as usize;
        let func = self.surface[at + 2];
        let copy_out = self.surface[at + 0x11];
        if copy_out == 1 && self.surface[at + 0x10] == gv100_pmu_tables::COPY_OUT.class {
            for &(channel, mw) in &self.copy_out_power {
                let row = gv100_pmu_tables::COPY_OUT.surface as usize + 0x10 + 0x60 * usize::from(channel);
                self.surface[row + 0xc..][..4].copy_from_slice(&mw.to_le_bytes());
            }
        }
        self.surface[at + 5] = if let Some((target_func, fw)) = self.fw_on_func {
            if func == target_func { fw } else { 0 }
        } else if let Mode::Fw(fw) | Mode::Unclean(_, _, fw) = self.posted_reply_mode() {
            fw
        } else {
            0
        };
        let is_voltage_get = self.is_voltage_get(at);
        let set_target = self.volt_set_target(at);
        if is_voltage_get {
            self.surface[at + 16..at + 20].copy_from_slice(&self.live_uv.to_le_bytes());
            if self.pwm_pending_on_get == Some(self.voltage_gets) {
                self.registers
                    .pwm1
                    .set(self.registers.pwm1.get() ^ (1 << 31));
            }
            if self.halt_after_get {
                self.fw_on_func = Some((pmu_volt::FUNC_BOARDOBJ_GRP_CMD, 0x41));
                self.registers.cpuctl.set(0x10);
            }
        } else if let Some(target) = set_target {
            self.record_set_reply(target);
        } else if self.is_rail_group(at) && copy_out == 1 {
            let entry = BASE as usize + HDR;
            self.surface[entry + 12..entry + 16].copy_from_slice(&self.live_uv.to_le_bytes());
            self.surface[entry + 32..entry + 36]
                .copy_from_slice(&self.max_limit_uv.to_le_bytes());
        }
        if let Mode::ReplyWithClass(reply_class) = self.mode {
            assert_ne!(reply_class, self.surface[at + 0x10]);
            // The LPQ post is visible. Change the echoed class before queuing the reply.
            self.surface[at + 0x10] = reply_class;
        }
        let seq = self.posts.last().unwrap().seq;
        if let Mode::Unclean(flags, bad_checksum, _) = self.posted_reply_mode() {
            let mut frame = custom_msg(0x0f, 24, 20, 0x0f, 4, seq, flags, self.number);
            frame[0xe] ^= bad_checksum;
            self.number += 1;
            self.enqueue_raw(&frame);
        } else {
            let fault = self.fault_for_set(set_target);
            let short = matches!(fault, Some(SetFault::Short));
            let irregular = matches!(fault, Some(SetFault::Irregular))
                || (is_voltage_get && self.irregular_voltage_get);
            let mut frame = self.reply_frame_with_flags(seq, if short { 2 } else { 0 });
            frame[0xe] ^= u8::from(irregular);
            if let Some(SetFault::Ack(error)) = fault {
                self.next_ack_error = Some(error);
            }
            self.enqueue_raw(&frame);
        }
        match self.claim_loss_on_reply {
            Some(ClaimLoss::Revoked) => self.space.revoke_surface_claims(),
            Some(ClaimLoss::Remapped) => self.remap_surface(),
            None => {}
        }
        Ok(true)
    }

    fn init_done(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }

    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }

    fn falcon_lookup(&mut self, _: u32) -> Result<Option<bool>, NvStatus> {
        Ok(None)
    }

    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Ok(0x1010)
    }

    fn event(
        &mut self,
        _: Option<&'static pmu_events::Handler>,
        _: &[u8; MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

#[test]
fn perf_set_diagnostic_requires_a_full_clean_acknowledgment() {
    for (mode, command, reply, expected_status, expected_class) in [
        (Mode::AutoReply, 0, None, 0, Some(0x1c)),
        (Mode::AutoReply, 1, None, 0, Some(0x1b)),
        (Mode::ReplyWithClass(0x1a), 2, None, 0, Some(0x19)),
        (Mode::AutoReply, 3, None, 0, Some(0x1a)),
        (Mode::Silent, 2, Some((2, 0)), 0, None),
        (Mode::Silent, 2, Some((0, 1)), 0, None),
        (Mode::Fw(2), 2, None, NvStatus::INVALID_ARGUMENT.0, None),
        (Mode::Silent, 2, None, pmu_fbq::TIMEOUT.0, None),
        (
            Mode::Reject,
            2,
            None,
            0x8000_0000 | pmu_fbq::INVALID_STATE.0,
            None,
        ),
        (Mode::AutoReply, gv100_pmu_tables::COPY_OUT_CMD, None, 0, None),
    ] {
        reset_logs();
        let state = State::default();
        state
            .power_req_buf
            .borrow_mut()
            .resize(gv100_pmu_tables::REQUEST_MAX, 0);
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started_with_command_bytes(&state, &rpc, 0x0600);
        io.mode = mode;
        if let Some((flags, bad_checksum)) = reply {
            // The new transport will publish sequence 1 before it services this response.
            let mut frame = custom_msg(0x0f, 24, 20, 0x0f, 4, 1, flags, 1);
            frame[0x0e] ^= bad_checksum;
            io.enqueue_raw(&frame);
        }
        assert_eq!(
            pmu_send_built(&mut io, command),
            (expected_status, 0),
            "{mode:?}"
        );
        if let Mode::ReplyWithClass(reply_class) = mode {
            assert_eq!(state.power_req_buf.borrow()[0x10], reply_class);
        }
        POWER_LOGS.with(|logs| {
            let expected: Vec<_> = expected_class
                .into_iter()
                .map(|class| (10, class, 0, 0))
                .collect();
            assert_eq!(*logs.borrow(), expected, "{mode:?}");
        });
    }
}

#[test]
fn silent_timeout_guards_status_surface_and_late_reply_recovers() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    io.mode = Mode::Silent;
    let (st1, rail1) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st1, pmu_fbq::TIMEOUT.0);
    assert!(rail1.is_none());
    assert!(io.held());
    assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    assert_eq!(io.command_bytes_written, COMMAND_ELEMENT as usize);

    // Retry while held: zero BAR2 writes, zero command posts, returns STATE_IN_USE.
    io.rail_writes.clear();
    let bytes_before = io.bar2_bytes_written;
    let posts_before = io.posts.len();
    io.mode = Mode::Reject;
    let (st2, rail2) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st2, pmu_fbq::STATE_IN_USE.0);
    assert!(rail2.is_none());
    assert_eq!(io.status_bytes_written(), 0);
    assert_eq!(io.bar2_bytes_written, bytes_before, "BAR2 writes on refusal");
    assert_eq!(io.posts.len(), posts_before);
    assert!(io.held());

    // Enqueue late reply for seq 1; retry retires it and proceeds to stage & succeed.
    io.enqueue_reply(1);
    io.mode = Mode::AutoReply;
    let (st3, rail3) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st3, 0);
    let parsed = rail3.expect("expected parsed rail status");
    assert_eq!((parsed.cur_uv, parsed.max_limit_uv), (800_000, 875_000));
    assert!(!io.held());
    assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    assert_eq!(io.rail_reads, vec![(BASE + HDR as u32, ENTRY)]);
}

#[test]
fn truncated_foreign_reply_keeps_volt_rail_owner_held_and_blocks_rewrite() {
    for &(size, length) in &[
        (16u8, 12u16),
        (20, 16),
        (21, 17),
        (24, 12),
        (24, 16),
        (24, 17),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);

        // 1. Cancel LPQ VOLT_RAIL_GET_STATUS (seq 1).
        io.mode = Mode::Silent;
        let (st0, _) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st0, pmu_fbq::TIMEOUT.0);
        assert!(io.held());

        // 2. Cancel HPQ inline RPC (seq 2).
        let mut hpq = [0u8; 0x20];
        hpq[1] = pmu_fbq::UNIT_INIT;
        hpq[2] = 0x09;
        let hpq_res = {
            let transport = field!(io, transport);
            transport.execute_on(&mut io, Queue::High, &mut hpq)
        };
        assert_eq!(hpq_res, Ok(pmu_fbq::TIMEOUT));

        // 3. Seed self.message[20]=1 with non-reply event (0xf, 5), then enqueue
        //    a truncated (0xf, 4) reply for seq 2.
        io.rail_writes.clear();
        let num1 = io.number;
        io.number += 1;
        let num2 = io.number;
        io.number += 1;
        let seed = custom_msg(0x0f, 24, 20, 0x0f, 5, 1, 0, num1);
        let trunc = custom_msg(0x0f, size, length, 0x0f, 4, 2, 0, num2);
        io.enqueue_raw(&seed);
        io.enqueue_raw(&trunc);
        io.mode = Mode::Reject;

        let (st, rail) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st, 0x80 | (pmu_fbq::NOT_SUPPORTED.0 & 0x7f), "{size}/{length}");
        assert!(rail.is_none());
        assert!(io.held(), "{size}/{length}");
        assert_eq!(io.status_bytes_written(), 0, "{size}/{length}");

        // 4. Valid 24-byte reply for foreign seq 2 retires only seq 2; owner 1 stays held.
        io.enqueue_reply(2);
        let (st_foreign, rail_foreign) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_foreign, pmu_fbq::STATE_IN_USE.0, "{size}/{length}");
        assert!(rail_foreign.is_none());
        assert!(io.held(), "{size}/{length}");
        assert_eq!(io.status_bytes_written(), 0, "{size}/{length}");

        // 5. Genuine 24-byte reply for seq 1 clears owner and permits restaging.
        io.enqueue_reply(1);
        io.mode = Mode::AutoReply;
        let (st_ok, rail_ok) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_ok, 0);
        assert!(rail_ok.is_some());
        assert!(!io.held());
        assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    }
}

#[test]
fn all_three_callers_block_restaging_and_volt_set_while_held() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.max_limit_uv = 875_000;

    // Seed held owner via silent status call.
    io.mode = Mode::Silent;
    let (st0, _) = runtime_pmu_volt_rail_status(&mut io, 0);
    assert_eq!(st0, pmu_fbq::TIMEOUT.0);
    assert!(io.held());

    // 1) Startup caller (`runtime_pmu_volt_init_and_scale`): zero status writes, zero SET.
    io.rail_writes.clear();
    io.set_rpcs.clear();
    FORBID_SET.set(true);
    io.mode = Mode::AutoReply;
    let init = runtime_pmu_volt_init_and_scale(&mut io, 850_000);
    assert!(!init.raised);
    assert_eq!(init.verified_uv, Some(800_000), "no request went out");
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());
    let logs = scale_logs();
    assert_eq!(logs.last().unwrap().1, 0);
    assert_eq!(logs.last().unwrap().2, 0xee00 | pmu_fbq::STATE_IN_USE.0);

    // 2) Live caller (`runtime_pmu_volt_ask`): zero status writes, zero SET, answered=false.
    clock::NS.set(5_000_000_000);
    let (observed_uv, answered) = runtime_pmu_volt_ask(&mut io, 0, Some(800_000), 850_000);
    assert!(!answered);
    assert_eq!(observed_uv, Some(800_000));
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());

    // 3) Restore caller (`runtime_pmu_volt_restore_to`): Err(cur_uv), zero status writes/SET.
    let rest = runtime_pmu_volt_restore_to(&mut io, 800_000, 750_000, true);
    assert_eq!(rest, Err(800_000));
    assert_eq!(io.status_bytes_written(), 0);
    assert!(io.set_rpcs.is_empty());
    FORBID_SET.set(false);

    // 4) After genuine late reply retires seq 1, live ask issues VOLT_SET and
    //    publication recording and auto-reply both agree on the stepped target.
    io.enqueue_reply(1);
    let (stepped_uv, stepped_answered) = runtime_pmu_volt_ask(&mut io, 0, Some(800_000), 825_000);
    assert!(stepped_answered);
    assert_eq!(stepped_uv, Some(825_000));
    assert!(!io.held());
    assert_eq!(io.set_rpcs, vec![825_000]);
    assert_eq!(io.live_uv, 825_000);
}

#[test]
fn volt_load_uses_shared_encoder_and_checks_halt_on_error() {
    for (name, fail_load, fw_err, cpuctl, expected) in [
        ("ok", false, None, 0u32, (0u32, 0u32)),
        ("fw_56", false, Some(1u8), 0x10, (0x56, 0x56)),
        ("fw_65", false, Some(4u8), 0x00, (0x65, 0x65)),
        ("err_c0", true, None, 0x10, (0xc0, 0xc0)),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.mode = Mode::AutoReply;
        io.registers.cpuctl.set(cpuctl);
        if fail_load {
            io.fail_on_func = Some(pmu_volt::FUNC_VOLT_LOAD);
        }
        if let Some(fw) = fw_err {
            io.fw_on_func = Some((pmu_volt::FUNC_VOLT_LOAD, fw));
        }

        let res = runtime_pmu_volt_load(&mut io, None);
        assert_eq!(res, expected, "case {name}");
        assert_eq!(
            io.state.transport.borrow().has_failed(),
            expected.0 != 0 && cpuctl == 0x10,
            "halt latch case {name}"
        );
    }
}

#[test]
fn therm_channel_group_takes_only_the_fan_policy_row_from_the_rom() {
    const SIZE: usize = pmu_volt::SS_SIZE_THERM_CHANNEL_SET as usize;
    // Header and sixteen startup rows: device 0, provider 0, no range, 125 C.
    let mut startup = [0u8; SIZE];
    startup[..12].copy_from_slice(&[2, 0xff, 0x23, 0, 16, 0, 0, 0, 0xff, 0xff, 0, 0]);
    for row in startup[0x30..0x330].chunks_exact_mut(0x30) {
        (row[0], row[0x11]) = (1, 0x7d);
    }
    let with_rom_row = |slot: usize| {
        let mut group = startup;
        let row = &mut group[0x30 + slot * 0x30..][..0x30];
        // Unity scaling, range valid, -40 to 150 C, provider 5.
        (row[0x07], row[0x0a], row[0x0d], row[0x0e], row[0x0f]) = (1, 1, 0xd8, 0xff, 0xff);
        (row[0x11], row[0x25]) = (0x96, 5);
        group
    };
    let mut broken = PmuVbios::with_fan_policy(0);
    broken.0[0x110] = 0x20;
    for (name, image, rom_slot) in [
        ("no image", None, None),
        ("no policy names a channel", Some(PmuVbios::with_fan_policy(0xff)), None),
        ("bad channel table", Some(broken), None),
        ("no BIT header", Some(PmuVbios(vec![0; 0x400])), None),
        ("channel 0", Some(PmuVbios::with_fan_policy(0)), Some(0)),
        ("channel 15", Some(PmuVbios::with_fan_policy(15)), Some(15)),
    ] {
        reset_logs();
        let want = rom_slot.map_or(startup, with_rom_row);
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        state.pmu_vbios.replace(image);
        // The second load is the one at teardown, after the image is dropped. It sends the
        // groups only if the PMU did not accept both before.
        for (sends, load) in [(1, "startup"), (2, "teardown")] {
            state.therm_loaded.replace(false);
            let at = pmu_volt::SS_OFF_THERM_CHANNEL_SET as usize;
            io.surface[at..at + SIZE].fill(0xa5);
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{name}, {load}");
            assert!(io.surface[at..at + SIZE] == want, "{name}, {load}");
            let sent = io.posts.iter().filter(|p| p.command == [0x14, 0, 0x23, 0]);
            assert_eq!(sent.count(), sends, "{name}, {load}");
            state.pmu_vbios.replace(None);
        }
        let logged = POWER_LOGS.with(|v| v.borrow().clone());
        let line = rom_slot.map(|slot| (11, slot as u32, 5, 0));
        assert_eq!(logged, line.map_or(vec![], |line| vec![line; 2]), "{name}");
    }
}

#[test]
fn therm_channel_row_is_logged_only_after_two_clean_replies() {
    let modes = [
        (Mode::Fw(1), 0x56),
        (Mode::Silent, 0x65),
        // The load goes on after these two, as before.
        (Mode::Unclean(2, 0, 0), 0),
        (Mode::Unclean(0, 1, 0), 0),
    ];
    for (class, (mode, want)) in [pmu_volt::CLASS_THERM_DEVICE, pmu_volt::CLASS_THERM_CHANNEL]
        .into_iter()
        .flat_map(|class| modes.map(|case| (class, case)))
    {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        state.pmu_vbios.replace(Some(PmuVbios::with_fan_policy(0)));
        io.therm_set_mode = Some((class, mode));
        let diag = if want == 0 { 0 } else { 0x0800_0000 | want };
        assert_eq!(runtime_pmu_volt_load(io, None), (want, diag), "{class:#x} {mode:?}");
        assert!(POWER_LOGS.with(|v| v.borrow().is_empty()), "{class:#x} {mode:?}");
    }
}

#[test]
fn silent_therm_set_refuses_the_next_load_before_staging_until_a_clean_late_reply() {
    for (class, surface, posts) in [
        (pmu_volt::CLASS_THERM_DEVICE, FixedSurface::ThermDeviceSet, 1),
        (pmu_volt::CLASS_THERM_CHANNEL, FixedSurface::ThermChannelSet, 2),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let io = &mut PmuIo::started(&state, &rpc);
        let load = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, None);
        io.therm_set_mode = Some((class, Mode::Silent));
        assert_eq!(load(io), (0x65, 0x0800_0065));
        assert_eq!(io.posts.len(), posts);
        assert!(io.surface_held(surface));
        let owner = io.posts[posts - 1].seq;
        io.therm_set_mode = None;

        assert_without_bar2_or_posts(io, load, (0x63, 0x0800_0063), 1);
        let mut corrupt = io.reply_frame(owner);
        corrupt[0xe] ^= 0xff;
        io.enqueue_raw(&corrupt);
        assert_without_bar2_or_posts(io, load, (0xc0, 0x0800_00c0), 1);
        assert!(io.surface_held(surface));

        io.enqueue_reply(owner);
        assert_eq!(load(io), (0, 0));
        assert_eq!(io.posts.len(), posts + 7);
        assert!(!io.surface_held(surface));
    }
}

impl pmu_unload::Io for PmuIo<'_, '_> {
    fn memory_system_quiesce(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn reset_after_failure(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn surface_cpu_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn surface_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn buffer_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

const FAN_ON: [u8; 4] = [0x12, 1, 1, 0];
const FAN_OFF: [u8; 4] = [0x12, 1, 0, 0];
const COOLERS: [u8; 4] = [0x12, 0, 0x16, 0];
const POLICIES: [u8; 4] = [0x12, 0, 0x17, 0];
const DETACH: [u8; 4] = [0x0f, 1, 0, 0];

fn with_fan_image(image: Option<PmuVbios>, test: impl FnOnce(&mut PmuIo<'_, '_>)) {
    let state = State::default();
    state.pmu_vbios.replace(image);
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    test(&mut PmuIo::started(&state, &rpc));
}

#[test]
fn only_a_board_with_a_usable_fan_gets_a_fan_session() {
    let mut passive = PmuVbios::with_fan();
    // Empty tables, and no fan pin in the DCB (SD-144).
    (passive.0[0x204], passive.0[0x304], passive.0[0x37c]) = (0, 0, 0xff);
    let mut unknown = PmuVbios::with_fan();
    unknown.0[0x204] = 2;
    for (name, image, source, opens, reads) in [
        ("no image", None, 0x0800_0000, false, 0),
        ("passive", Some(passive), 0x0800_0000, false, 0),
        ("unknown policy", Some(unknown), 0x0800_0000, false, 0),
        ("fan source off", Some(PmuVbios::with_fan()), 0, false, 2),
        ("fan", Some(PmuVbios::with_fan()), 0x0800_0000, true, 2),
    ] {
        with_fan_image(image, |io| {
            io.registers.fan_source = source;
            assert_eq!(pmu_fan_session_open(io).is_ok(), opens, "{name}");
            assert_eq!((io.registers.fan_reads, io.posts.len()), (reads, 0), "{name}");
            let class = io.state.fan.borrow().as_ref().map(|fan| fan.cooling.vbios(&io.state.transport.borrow(), io));
            assert_eq!(class, opens.then_some(fan_cooler::VbiosCoolingConfig::Active { sci_fan: true }), "{name}");
            // A second open keeps the session and what it posted.
            io.state.fan.borrow_mut().as_mut().map(|fan| fan.posted = true);
            assert_eq!(pmu_fan_session_open(io).is_ok(), opens, "{name}");
            assert_eq!(io.state.fan.borrow().as_ref().map(|fan| fan.posted), opens.then_some(true), "{name}");
            // The image outlives start-up only for the close of a fan session.
            startup_end(io);
            assert_eq!(io.state.pmu_vbios.borrow().is_some(), opens, "{name}");
        });
    }
}

#[test]
fn fan_group_set_stages_the_whole_group_and_records_that_it_was_posted() {
    use gv100_pmu_tables::{Gv100FanPolicyGroupMode::*, GV100_FAN_COOLER_GROUP, GV100_FAN_POLICY_GROUP};
    use pmu_fbq::PmuFanLoadReply::*;
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        pmu_fan_session_open(io).unwrap();
        assert!(fan_cooler::PmuFanIo::pmu_fan_identity(io, &Transport::default()).is_none());
        let mut fan = io.state.fan.take().unwrap();
        for (mode, command, group, row, rom_v1) in [
            (None, COOLERS, GV100_FAN_COOLER_GROUP, 0x50, 0),
            (Some(InitialRomV1), POLICIES, GV100_FAN_POLICY_GROUP, 0x70, 1),
            (Some(RestoreRomV1), POLICIES, GV100_FAN_POLICY_GROUP, 0x70, 0),
        ] {
            let (at, size) = (group.surface as usize, group.region as usize);
            io.surface[at - 1..at + size + 1].fill(0xa5);
            fan.posted = false;
            assert_eq!(pmu_fan_group_set(io, 0, &mut fan, mode), AckOk);
            assert_eq!((fan.posted, io.posts.last().unwrap().command), (true, command));
            // Stock asks for one row of scratch memory.
            let element = LPQ_OFFSET + (io.regs[&LPQ_HEAD] - 1) * COMMAND_ELEMENT;
            assert_eq!(usize::from(io.surface[element as usize + 4]), (0x14 + row + 0x17) & !3);
            // One object in slot 0, 31 empty rows, nothing outside the group.
            let image = &io.surface[at..at + size];
            assert_eq!(image[..0x10], [1, 0xff, group.class, 0, 1, 0, 0, 0, 1, 0, 0, 0, rom_v1, 0, 0, 0]);
            assert!(image[0x10] != 0 && image[0x10 + row..].iter().all(|byte| *byte == 0));
            assert_eq!((io.surface[at - 1], io.surface[at + size]), (0xa5, 0xa5));
        }
        // An unanswered SET counts as posted and keeps its area, not the other one.
        fan.posted = false;
        io.therm_set_mode = Some((COOLERS[2], Mode::Silent));
        assert_eq!(pmu_fan_group_set(io, 0, &mut fan, None), Uncertain(0x8000_0065));
        assert!(fan.posted);
        let again = |io: &mut PmuIo<'_, '_>| pmu_fan_group_set(io, 0, &mut fan, None);
        assert_without_bar2_or_posts(io, again, Rejected(0x63), 1);
        // A write that fails in the middle of a group sends nothing.
        let (whole, posts) = (io.surface.len(), io.posts.len());
        io.surface.truncate(GV100_FAN_POLICY_GROUP.surface as usize + 0x80);
        fan.posted = false;
        assert_eq!(pmu_fan_group_set(io, 0, &mut fan, Some(RestoreRomV1)), Rejected(0x84));
        assert_eq!((io.posts.len(), fan.posted), (posts, false));
        io.surface.resize(whole, 0);
        // Without the image there is nothing to stage.
        io.state.pmu_vbios.take();
        let policies = |io: &mut PmuIo<'_, '_>| pmu_fan_group_set(io, 0, &mut fan, Some(RestoreRomV1));
        assert_without_bar2_or_posts(io, policies, Rejected(0x84), 0);
        assert!(!fan.posted);
    });
}

/// Runs the start-up end and the real unload with `image`. `start` is what the driver did with the fan before.
fn unload_with_fan(
    image: Option<PmuVbios>,
    start: impl FnOnce(&mut PmuIo<'_, '_>),
    check: impl FnOnce(&mut PmuIo<'_, '_>, &[[u8; 4]], Option<(u32, u32, u32)>),
) {
    reset_logs();
    let state = State::default();
    state.kernel_state.replace(irq::STATE_INIT_DONE);
    state.pmu_vbios.replace(image);
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let io = &mut PmuIo::started(&state, &rpc);
    start(io);
    startup_end(io);
    let (opened, reads) = (io.posts.len(), io.registers.fan_reads);
    assert!(pmu_unload_step(io).detached);
    assert_eq!(io.registers.fan_reads, reads, "register read at close");
    let sent: Vec<_> = io.posts[opened..].iter().map(|post| post.command).collect();
    let logs = POWER_LOGS.with(|v| v.borrow().clone());
    assert!(logs.len() <= 1 && logs.iter().all(|line| line.0 == 12));
    check(io, &sent, logs.first().map(|&(_, load, coolers, policies)| (load, coolers, policies)));
}

/// Turns the fan on in stock's order, but goes on after a failure.
fn fan_on(io: &mut PmuIo<'_, '_>) {
    pmu_fan_session_open(io).unwrap();
    let mut fan = io.state.fan.take().unwrap();
    let initial = gv100_pmu_tables::Gv100FanPolicyGroupMode::InitialRomV1;
    for mode in [None, Some(initial)] {
        let _ = pmu_fan_group_set(io, 0, &mut fan, mode);
    }
    let _ = fan.cooling.load_pmu_fan(&mut io.state.transport.borrow_mut(), io);
    io.state.fan.replace(Some(fan));
}

fn fan_ownership(io: &PmuIo<'_, '_>) -> PmuFanOwnership {
    let fan = io.state.fan.borrow();
    fan.as_ref().unwrap().cooling.ownership(&io.state.transport.borrow(), io).unwrap()
}

#[test]
fn fan_close_turns_the_fan_off_and_restores_both_groups_before_the_detach() {
    const GROUPS: std::ops::Range<usize> = 0x1_0650..0x1_1e70;
    let open = RefCell::new(Vec::new());
    let start = |io: &mut PmuIo<'_, '_>| {
        fan_on(io);
        assert_eq!(fan_ownership(io), PmuFanOwnership::Loaded);
        open.replace(io.surface[GROUPS].to_vec());
        io.surface[GROUPS].fill(0xa5);
    };
    unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
        assert_eq!(sent, [FAN_OFF, COOLERS, POLICIES, DETACH]);
        assert_eq!(log, Some((0, 0, 0)));
        assert_eq!(fan_ownership(io), PmuFanOwnership::NotLoaded);
        // Only the ROM v1 byte of the policy header differs from the open.
        let mut want = open.take();
        assert_eq!((want[2], want[0xa12], want[0xa1c]), (0x16, 0x17, 1));
        want[0xa1c] = 0;
        assert!(io.surface[GROUPS] == want);
    });
}

#[test]
fn failed_fan_close_follows_stock_and_never_stops_the_detach() {
    const NOT_SENT: u32 = u32::MAX;
    const LATE: u32 = 0x8000_0065;
    let all: &[_] = &[FAN_OFF, COOLERS, POLICIES, DETACH];
    let off_only: &[_] = &[FAN_OFF, DETACH];
    for (command, mode, want_sent, want_log) in [
        (FAN_OFF, Mode::Fw(1), off_only, (0x56, NOT_SENT, NOT_SENT)),
        (FAN_OFF, Mode::Silent, off_only, (LATE, NOT_SENT, NOT_SENT)),
        (FAN_OFF, Mode::Unclean(0, 1, 0), off_only, (0x8000_0000, NOT_SENT, NOT_SENT)),
        (COOLERS, Mode::Fw(1), all, (0, 0x56, 0)),
        (COOLERS, Mode::Silent, all, (0, LATE, 0)),
        (POLICIES, Mode::Fw(1), all, (0, 0, 0x56)),
        (POLICIES, Mode::Silent, all, (0, 0, LATE)),
    ] {
        let start = |io: &mut PmuIo<'_, '_>| {
            fan_on(io);
            io.therm_set_mode = Some((command[2], mode));
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
            assert_eq!((sent, log), (want_sent, Some(want_log)), "{command:?} {mode:?}");
            let off = fan_ownership(io) == PmuFanOwnership::NotLoaded;
            assert_eq!(off, command != FAN_OFF, "{command:?} {mode:?}");
        });
    }
    // The open failed at one command. The close is sent all the same, but not into an area that the PMU may still
    // read, and no policies unless the PMU accepted the coolers.
    for (command, mode, want_sent, want_log) in [
        (FAN_ON, Mode::Silent, all, (0, 0, 0)),
        (FAN_ON, Mode::Fw(1), all, (0, 0, 0)),
        (COOLERS, Mode::Fw(1), all, (0, 0, 0)),
        (COOLERS, Mode::Silent, off_only, (0, 0x63, 0x40)),
    ] {
        let start = |io: &mut PmuIo<'_, '_>| {
            io.therm_set_mode = Some((command[2], mode));
            fan_on(io);
            let policies = io.posts.iter().any(|post| post.command == POLICIES);
            let held = fan_ownership(io).is_held();
            assert_eq!((policies, held), (command == FAN_ON, !matches!((command, mode), (FAN_ON, Mode::Fw(_)))));
            io.therm_set_mode = None;
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |io, sent, log| {
            assert_eq!((sent, log), (want_sent, Some(want_log)), "{command:?} {mode:?}");
            assert_eq!(fan_ownership(io), PmuFanOwnership::NotLoaded);
        });
    }
}

#[test]
fn failed_fan_stop_checks_for_a_halted_pmu() {
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        reset_logs();
        fan_on(io);
        io.therm_set_mode = Some((FAN_OFF[2], Mode::Silent));
        io.registers.cpuctl.set(0x10);
        teardown_gv100_pmu_fan(io);
        assert!(io.state.transport.borrow().is_falcon_halted());
    });
}

#[test]
fn unload_sends_no_fan_command_without_a_fan_session_of_its_own() {
    let start = |io: &mut PmuIo<'_, '_>| pmu_fan_session_open(io).unwrap();
    unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
        assert_eq!((sent, log), (&[DETACH][..], None), "nothing posted");
    });
    // FAN_LOAD(1) alone is enough for the close, also if the PMU refused it.
    for refusal in [None, Some(Mode::Fw(1)), Some(Mode::Fw(2))] {
        let start = |io: &mut PmuIo<'_, '_>| {
            pmu_fan_session_open(io).unwrap();
            io.therm_set_mode = refusal.map(|mode| (FAN_ON[2], mode));
            let mut fan = io.state.fan.take().unwrap();
            assert_eq!(pmu_fan_load_on(io, &mut fan) != 0, refusal.is_some());
            io.state.fan.replace(Some(fan));
            io.therm_set_mode = None;
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
            assert_eq!((sent, log), (&[FAN_OFF, COOLERS, POLICIES, DETACH][..], Some((0, 0, 0))));
        });
    }
    // A session that was opened on another transport cannot send here.
    let mut foreign = None;
    unload_with_fan(Some(PmuVbios::with_fan()), start, |io, _, _| foreign = io.state.fan.take());
    let start = |io: &mut PmuIo<'_, '_>| drop(io.state.fan.replace(foreign));
    unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
        assert_eq!(sent, [DETACH]);
        assert_eq!(log, Some((pmu_fbq::INVALID_STATE.0, u32::MAX, u32::MAX)));
    });
}

const THERM: [[u8; 4]; 2] = [[0x14, 0, 0x22, 0], [0x14, 0, 0x23, 0]];

#[test]
fn fan_start_sends_the_therm_groups_once_and_then_stock_s_three_commands() {
    for volt_load in [false, true] {
        let start = |io: &mut PmuIo<'_, '_>| {
            pmu_fan_session_open(io).unwrap();
            if volt_load {
                assert_eq!(runtime_pmu_volt_load(io, None), (0, 0));
            }
            let posts = io.posts.len();
            assert_eq!(pmu_fan_start_commands(io, 0), (6, 0));
            let sent: Vec<_> = io.posts[posts..].iter().map(|post| post.command).collect();
            let therm = &THERM[..if volt_load { 0 } else { 2 }];
            assert_eq!(sent, [therm, &[COOLERS, POLICIES, FAN_ON]].concat());
            assert_eq!(io.surface[0x1_106c], 1, "ROM v1 byte of the policies");
            let fan = io.state.fan.borrow();
            assert!(fan.as_ref().unwrap().cooling.cooling_confirmed(&io.state.transport.borrow(), io));
            reset_logs();
        };
        unload_with_fan(Some(PmuVbios::with_fan()), start, |_, sent, log| {
            assert_eq!((sent, log), (&[FAN_OFF, COOLERS, POLICIES, DETACH][..], Some((0, 0, 0))));
        });
    }
}

#[test]
fn a_failed_command_ends_the_fan_start() {
    let all = [THERM[0], THERM[1], COOLERS, POLICIES, FAN_ON];
    for (index, step) in [3, 3, 4, 5, 6].into_iter().enumerate() {
        for (mode, status) in [
            (Mode::Fw(1), 0x56),
            (Mode::Fw(0x15), 0x56),
            (Mode::Fw(2), 0x1f),
            (Mode::Silent, 0x8000_0065),
            (Mode::Unclean(0, 1, 0), 0x8000_0000),
            (Mode::Unclean(0, 1, 1), 0x8000_0056),
        ] {
            // An unclean reply for the device does not stop the THERM load before the channels.
            let sent = if index == 0 && status == 0x8000_0000 { 2 } else { index + 1 };
            with_fan_image(Some(PmuVbios::with_fan()), |io| {
                pmu_fan_session_open(io).unwrap();
                io.therm_set_mode = Some((all[index][2], mode));
                assert_eq!(pmu_fan_start_commands(io, 0), (step, status), "{index} {mode:?}");
                let posts: Vec<_> = io.posts.iter().map(|post| post.command).collect();
                assert_eq!(posts, all[..sent], "{index} {mode:?}");
                // The session stays, so that the close knows what was posted.
                assert_eq!(io.state.fan.borrow().as_ref().map(|fan| fan.posted), Some(index >= 2));
            });
        }
    }
}

/// The fan start as the start-up runs it: how many commands it sent, its log line, and whether the open fails.
fn start_fan(io: &mut PmuIo<'_, '_>) -> (usize, Option<(u32, u32, bool)>, bool) {
    FAN_LOGS.take();
    POWER_UPLOADS.set(0);
    let (posts, mut result) = (io.posts.len(), Ok(()));
    let mut st = StartP0 { touched: false, pending_pmu_volt: Some(()) };
    assert!(startup_fan(io, true, &mut st, &mut result).is_none());
    // With the voltage still raised, a failed open keeps the clock and PWM record of the start for the next one.
    assert_eq!(st.touched, result.is_err());
    assert!(matches!(result, Ok(()) | Err(bar1_bringup::RuntimeHoldError::Startup(-5))));
    // A failed open does not wait for the optional power groups.
    assert_eq!(POWER_UPLOADS.get(), usize::from(result.is_ok()));
    let logs = FAN_LOGS.take();
    assert!(logs.len() <= 1);
    (io.posts.len() - posts, logs.first().copied(), result.is_err())
}

#[test]
fn only_0_and_0x56_let_the_open_go_on() {
    let commands = [(THERM[0], 3), (THERM[1], 3), (FAN_ON, 6)];
    for (mode, status, fails) in [
        (Mode::Ack, 0, false),
        (Mode::Fw(1), 0x56, false),
        (Mode::Fw(2), 0x1f, true),
        (Mode::Silent, 0x8000_0065, true),
        (Mode::Unclean(0, 1, 0), 0x8000_0000, true),
        (Mode::Unclean(0, 1, 1), 0x8000_0056, true),
    ] {
        commands.into_iter().for_each(|(command, step)| with_fan_image(Some(PmuVbios::with_fan()), |io| {
            let step = if status == 0 { 6 } else { step };
            io.therm_set_mode = Some((command[2], mode));
            // Only a failure looks for a halted PMU, so that the close does not wait for it. A SET looks by itself.
            io.registers.cpuctl.set(if command == FAN_ON { 0x10 } else { 0 });
            let (_, log, open_fails) = start_fan(io);
            assert_eq!((log, open_fails), (Some((step, status, fails)), fails), "{command:x?} {mode:?}");
            assert_eq!(io.state.transport.borrow().is_falcon_halted(), fails && command == FAN_ON, "{command:x?} {mode:?}");
            // Both the session and the image are there for the close.
            assert!(io.state.fan.borrow().is_some() && io.state.pmu_vbios.borrow().is_some());
        }));
    }
}

#[test]
fn without_a_fan_session_no_command_is_sent_and_all_but_a_passive_board_log_it() {
    let mut passive = PmuVbios::with_fan();
    (passive.0[0x204], passive.0[0x304], passive.0[0x37c]) = (0, 0, 0xff);
    let mut unknown = PmuVbios::with_fan();
    unknown.0[0x204] = 2;
    let fan = 0x1900_03e8;
    for (name, image, source, control, log) in [
        ("passive", Some(passive), Some(fan), true, None),
        ("unknown", Some(unknown), Some(fan), true, Some((2, 0x56, false))),
        ("fan, failed register read", Some(PmuVbios::with_fan()), None, true, Some((2, 0x56, false))),
        ("fan, controller off", Some(PmuVbios::with_fan()), Some(0), true, Some((2, 0x56, false))),
        ("no image, fan controller off", None, Some(0x0100_00d8), true, Some((1, 0x56, false))),
        ("no image, fan controller on", None, Some(fan), true, Some((1, 0x40, true))),
        ("no image, register fault", None, Some(0xbad0_0100), true, Some((1, 0x40, true))),
        ("no image, failed read", None, None, true, Some((1, 0x40, true))),
        ("no image, parameter off", None, Some(fan), false, Some((0, 0x56, false))),
        ("fan, parameter off", Some(PmuVbios::with_fan()), Some(fan), false, Some((0, 0x56, false))),
    ] {
        with_fan_image(image, |io| {
            io.registers.fan_source = source.unwrap_or(0);
            io.registers.fail_read = source.is_none().then_some(fan_cooler::NV_PGC6_SCI_FAN_CFG0);
            FAN_CONTROL.set(control);
            let got = start_fan(io);
            FAN_CONTROL.set(true);
            assert_eq!(got, (0, log, log.is_some_and(|line: (_, _, bool)| line.2)), "{name}");
            assert!(io.state.fan.borrow().is_none() && io.state.pmu_vbios.borrow().is_none(), "{name}");
        });
    }
}

#[test]
fn a_command_that_cannot_be_sent_does_not_count_as_not_supported() {
    for (therm_loaded, step) in [(false, 3), (true, 4)] {
        let state = State::default();
        state.pmu_vbios.replace(Some(PmuVbios::with_fan()));
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        // More command memory than the driver can use: every command is refused with 0x56 before it is sent.
        let io = &mut PmuIo::started_with_command_bytes(&state, &rpc, 0xf000);
        pmu_fan_session_open(io).unwrap();
        state.therm_loaded.replace(therm_loaded);
        assert_eq!(pmu_fan_start_commands(io, 0), (step, 0x8000_0056));
        // Nor does such a FAN_LOAD(1) add to what was posted, or take from it.
        let mut fan = state.fan.take().unwrap();
        fan.posted = therm_loaded;
        assert_ne!(pmu_fan_load_on(io, &mut fan), 0);
        assert_eq!(fan.posted, therm_loaded);
        assert!(io.posts.is_empty());
    }
}

#[test]
fn a_later_voltage_load_sends_the_therm_groups_only_until_both_are_accepted() {
    let commands = |io: &PmuIo<'_, '_>, from: usize| -> Vec<_> {
        io.posts[from..].iter().map(|post| post.command).collect()
    };
    let not_accepted = THERM.into_iter().flat_map(|command| {
        [(Mode::Fw(1), 0x56), (Mode::Unclean(0, 1, 0), 0)].map(|(mode, st)| Some((command[2], mode, st)))
    });
    for first in [None].into_iter().chain(not_accepted) {
        with_fan_image(Some(PmuVbios::with_fan()), |io| {
            if let Some((class, mode, st)) = first {
                io.therm_set_mode = Some((class, mode));
                let diag = if st == 0 { 0 } else { 0x0800_0000 | st };
                assert_eq!(runtime_pmu_volt_load(io, None), (st, diag), "{first:x?}");
                io.therm_set_mode = None;
            }
            let from = io.posts.len();
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{first:x?}");
            let accepted = commands(io, from);
            assert_eq!(accepted[..2], THERM, "{first:x?}");
            // A start-up retry, then the restore at teardown: the same commands without the groups.
            let from = io.posts.len();
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0), "{first:x?}");
            assert_eq!(commands(io, from), accepted[2..], "{first:x?}");
            let from = io.posts.len();
            io.sync_pwm = true;
            io.set_synced_uv(800_000);
            assert_eq!(runtime_pmu_volt_restore_to(io, 800_000, 725_000, false), Ok(()), "{first:x?}");
            assert!(commands(io, from).starts_with(&accepted[2..]), "{first:x?}");
        });
    }
}

#[test]
fn pacing_and_halt_margins_preserved_across_pre_and_post_retirement_errors() {
    const S: u64 = 1_000_000_000;
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    io.mode = Mode::Silent;
    clock::NS.set(0);
    assert_eq!(
        runtime_pmu_volt_step_live(&mut io, Some(800_000), 850_000),
        Some(800_000)
    );
    assert!(io.held());

    // Sustained pre-retirement service error (Before -> 0xc0) keeps exponential backoff.
    io.mode = Mode::Before;
    let mut now = 0u64;
    for expected_wait_s in [1u64, 2, 4, 8, 16, 32, 32] {
        let due = now + expected_wait_s * S;
        assert!(!io.state.volt_pacing.borrow().due(due - 1));
        assert!(io.state.volt_pacing.borrow().due(due));
        clock::NS.set(due);
        assert_eq!(
            runtime_pmu_volt_step_live(&mut io, Some(800_000), 850_000),
            Some(800_000)
        );
        assert!(io.held());
        now = due;
    }

    // Unconfirmed/PRI-fault CPUCTL does not latch transport failure.
    reset_logs();
    for cpuctl in [0u32, 0xbad0_0010, u32::MAX] {
        io.registers.cpuctl.set(cpuctl);
        assert!(!pmu_handle_if_halted(&mut io, 0));
        assert!(!io.state.transport.borrow().has_failed());
        assert!(!io.state.transport.borrow().is_falcon_halted());
    }
    // Confirmed halt (0x10) latches failure and clears cached status shape.
    *io.state.status_shape.borrow_mut() = Some((1, 2));
    io.registers.cpuctl.set(0x10);
    assert!(pmu_handle_if_halted(&mut io, 0));
    assert!(io.state.transport.borrow().has_failed());
    assert!(io.state.transport.borrow().is_falcon_halted());
    assert!(io.state.status_shape.borrow().is_none());
    assert!(pmu_handle_if_halted(&mut io, 0));
    assert_eq!(*io.registers.icd_writes.borrow(), [0x1508, 0x1408, 0x0e08]);
    POWER_LOGS.with(|logs| {
        assert_eq!(logs.borrow().as_slice(), &[(6, 0x0002_3695, 0xff00, 0x42)]);
    });

    // Post-retirement Ack error on a fresh transport resets backoff (`answered=true`).
    let state2 = State::default();
    let mut io2 = PmuIo::started(&state2, &rpc);
    io2.mode = Mode::Ack;
    clock::NS.set(2 * S);
    let (_, answered2) = runtime_pmu_volt_ask(&mut io2, 0, Some(800_000), 850_000);
    assert!(answered2);
    assert!(!io2.held());

    reset_logs();
    io2.state.transport.borrow_mut().mark_failed();
    *io2.state.status_shape.borrow_mut() = Some((1, 2));
    io2.registers.cpuctl.set(0xbad0_0010);
    assert!(!pmu_handle_if_halted(&mut io2, 0));
    assert!(io2.state.transport.borrow().has_failed());
    assert!(!io2.state.transport.borrow().is_falcon_halted());
    assert_eq!(*io2.state.status_shape.borrow(), Some((1, 2)));

    io2.registers.cpuctl.set(0x10);
    assert!(pmu_handle_if_halted(&mut io2, 0));
    assert!(io2.state.transport.borrow().has_failed());
    assert!(io2.state.transport.borrow().is_falcon_halted());
    assert!(io2.state.status_shape.borrow().is_none());
    assert!(io2.registers.icd_writes.borrow().is_empty());
    POWER_LOGS.with(|logs| assert!(logs.borrow().is_empty()));
}

#[test]
fn pmgr_startup_requires_readable_copy_out_sample() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state
        .power_req_buf
        .borrow_mut()
        .resize(gv100_pmu_tables::REQUEST_MAX, 0);
    let sets = gv100_pmu_tables::GROUPS.len() as u32;
    *state.budget.borrow_mut() = Some(17);
    *state.status_shape.borrow_mut() = None;
    reset_logs();

    // The model answers the COPY_OUT and leaves the zero-filled record readable.
    runtime_pmu_power_poll_status(&mut io, 1, 1, sets);
    assert_eq!(*state.status_shape.borrow(), Some((1, 1)));
    assert_eq!(io.posts.len(), 3);
    assert_eq!(*state.budget.borrow(), Some(17));
    POWER_LOGS.with(|logs| {
        let logs = logs.borrow();
        assert!(logs.contains(&(5, sets + 1, 0, 0)));
        assert_eq!(logs.last(), Some(&(7, sets + 3, 0, 0)));
    });

    *state.status_shape.borrow_mut() = None;
    io.copy_out_read_fails = Some(0);
    reset_logs();
    runtime_pmu_power_poll_status(&mut io, 1, 1, sets);

    assert_eq!(*state.status_shape.borrow(), None);
    assert_eq!(*state.budget.borrow(), Some(17));
    assert_eq!(io.posts.len(), 4);
    assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
    assert!(!state.transport.borrow().has_failed());
    assert_eq!(pmu_power_read(&mut io), None);
    assert_eq!(io.posts.len(), 4);
    POWER_LOGS.with(|logs| {
        assert_eq!(
            logs.borrow().as_slice(),
            &[(4, sets + 1, 0, 0), (8, 0xffff, 0, 0), (7, sets, 0, 0)]
        );
    });
}

#[test]
fn power_input_limits_use_the_rows_of_the_same_copy_out() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state.power_req_buf.borrow_mut().resize(gv100_pmu_tables::REQUEST_MAX, 0);
    let limit = |channel, limit_mw| gv100_pmu_tables::PwrInputLimit { channel, limit_mw };
    // Channel 0, 3 and 6: the total, input 0 and inputs 1 and 2. 5 is only a part of 6.
    let mut read = |mask, limits, rows: &[(u8, u32)], fails| {
        reset_logs();
        *state.status_shape.borrow_mut() = Some((mask, 1));
        *state.input_limits.borrow_mut() = limits;
        *state.input_limit_logged.borrow_mut() = false;
        io.copy_out_power = rows.to_vec();
        io.copy_out_read_fails = fails;
        let posts = io.posts.len();
        let total = pmu_power_read(&mut io);
        assert_eq!(io.posts.len(), posts + 1);
        // Twice: one line in a session.
        let limited = total.map(|total| {
            let first = pmu_check_input_limits(&mut io, 250_000, total);
            assert_eq!(pmu_check_input_limits(&mut io, 250_000, total), first);
            first
        });
        assert_eq!(io.posts.len(), posts + 1);
        (limited, POWER_LOGS.with(|logs| logs.borrow().clone()))
    };
    let quadro = [limit(3, 66_000), limit(6, 175_000), limit(0, 0), limit(0, 0)];
    let rows = [(0, 250_000), (3, 50_000), (5, 131_000), (6, 200_000)];
    // 175 W is 7/8 of 200 W, and 40 W is 4/5 of 50 W.
    assert_eq!(read(0x83ff, quadro, &rows, None), (Some(218_750), vec![(23, 6, 200_000, 250_000)]));
    let low = [limit(3, 40_000), quadro[1], limit(0, 0), limit(0, 0)];
    assert_eq!(read(0x83ff, low, &rows, None), (Some(200_000), vec![(23, 3, 50_000, 250_000)]));
    // No limits, at the limit, inputs not asked for, not measured or not readable.
    let at_limit = [(0, 241_000), (3, 66_000), (6, 175_000)];
    for (mask, limits, rows, fails) in [
        (0x83ff, Default::default(), &rows[..], None),
        (0x83ff, quadro, &at_limit[..], None),
        (0x83b7, quadro, &rows[..], None),
        (0x83ff, quadro, &rows[..1], None),
        (0x83ff, quadro, &rows[..], Some(6)),
    ] {
        assert_eq!(read(mask, limits, rows, fails), (Some(rows[0].1), vec![]));
    }
    assert_eq!(read(0x83ff, quadro, &rows, Some(0)), (None, vec![(8, 0, 0, 0)]));
}

#[test]
fn answered_fw_errors_and_pre_publication_failures_do_not_hold_surface() {
    for mode in [
        Mode::Fw(4),
        Mode::Fw(0x13),
        Mode::Fw(1),
        Mode::Reject,
        Mode::Copy,
        Mode::Ack,
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0u8; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.mode = mode;
        let (st, rail) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_ne!(st, 0, "mode {mode:?}");
        assert!(rail.is_none(), "mode {mode:?}");
        assert!(!io.held(), "mode {mode:?} must not hold surface");

        io.rail_writes.clear();
        io.mode = Mode::AutoReply;
        let (st_ok, rail_ok) = runtime_pmu_volt_rail_status(&mut io, 0);
        assert_eq!(st_ok, 0, "mode {mode:?}");
        assert!(rail_ok.is_some(), "mode {mode:?}");
        assert_eq!(io.status_bytes_written(), SIZE as usize + HDR);
    }
}

const RAIL_SET: FixedSurface = FixedSurface::VoltRailSet;
const RAIL_SET_TIMEOUTS: [(usize, u32); 2] = [(1, 0x6500), (2, 0x0400_6500)];

fn with_rail_set_mode(ordinal: usize, mode: Mode, test: impl FnOnce(&mut PmuIo<'_, '_>)) {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.rail_set_mode = Some((ordinal, mode));
    test(&mut io);
}

fn assert_without_bar2_or_posts<T: std::fmt::Debug + PartialEq>(
    io: &mut PmuIo<'_, '_>,
    call: impl FnOnce(&mut PmuIo<'_, '_>) -> T,
    expected: T,
    passes: usize,
) {
    let before = (io.bar2_bytes_written, io.posts.len(), io.interrupt_passes);
    let result = call(io);
    assert_eq!(io.bar2_bytes_written, before.0, "BAR2 writes on refusal");
    assert_eq!(io.posts.len(), before.1);
    assert_eq!(io.interrupt_passes - before.2, passes, "interrupt passes");
    assert_eq!(result, expected);
}

#[test]
fn silent_rail_sets_refuse_before_staging_until_exact_late_reply() {
    for (ordinal, diag) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Silent, |io| {
            assert_eq!(runtime_pmu_volt_load(io, None), (0x65, diag));
            assert_eq!(io.posts.len(), 3 + ordinal);
            assert_eq!(io.rail_set_posts.len(), ordinal);
            let owner = io.rail_set_posts[ordinal - 1];
            assert!(io.surface_held(RAIL_SET), "SET {ordinal}");
            let retry = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, Some(725_000));

            assert_without_bar2_or_posts(io, retry, (0x63, 0x6300), 1);
            assert_without_bar2_or_posts(
                io,
                |io| runtime_pmu_volt_restore_to(io, 800_000, 725_000, false),
                Err(800_000),
                1,
            );

            // STATUS is independent, including retirement of its own silent request.
            let (command_before, rail_before) =
                (io.command_bytes_written, io.rail_set_bytes_written);
            let (st, status) = runtime_pmu_volt_rail_status(io, 0);
            assert_eq!(st, 0);
            assert_eq!(
                status.map(|r| (r.cur_uv, r.max_limit_uv)),
                Some((800_000, 875_000))
            );
            assert_eq!(
                io.command_bytes_written - command_before,
                COMMAND_ELEMENT as usize
            );
            assert_eq!(io.rail_set_bytes_written, rail_before);
            assert!(io.surface_held(RAIL_SET));
            io.mode = Mode::Silent;
            assert_eq!(runtime_pmu_volt_rail_status(io, 0).0, 0x65);
            assert!(io.held());
            let foreign = io.posts.last().unwrap().seq;
            assert_ne!(foreign, owner);
            io.mode = Mode::AutoReply;
            io.enqueue_reply(foreign);
            assert_without_bar2_or_posts(io, retry, (0x63, 0x6300), 1);
            assert!(!io.held());
            assert!(io.surface_held(RAIL_SET));

            let mut corrupt = io.reply_frame(owner);
            corrupt[0xe] ^= 0xff;
            io.enqueue_raw(&corrupt);
            assert_without_bar2_or_posts(io, retry, (0xc0, 0xc000), 1);
            assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
            assert!(io.surface_held(RAIL_SET));

            // A queued matching reply makes validation order observable.
            io.enqueue_reply(owner);
            let valid_pwm = io.registers.pwm0.replace(0);
            assert_without_bar2_or_posts(io, retry, (0x80, 0x80), 0);
            assert!(io.surface_held(RAIL_SET));
            io.registers.pwm0.set(valid_pwm);

            let posts_before = io.posts.len();
            assert_eq!(retry(io), (0, 0));
            assert_eq!(io.posts.len() - posts_before, 5, "no THERM group twice");
            assert_eq!(io.rail_set_posts.len(), ordinal + 2);
            assert!(io.rail_set_bytes_written > rail_before);
            assert!(!io.surface_held(RAIL_SET));
        });
    }
}

#[test]
fn completed_rail_set_timeout_status_allows_retry_with_status_surface_held() {
    for (ordinal, diag) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Fw(4), |io| {
            io.mode = Mode::Silent;
            assert_eq!(runtime_pmu_volt_rail_status(io, 0).0, 0x65);
            assert!(io.held());
            io.mode = Mode::AutoReply;

            assert_eq!(runtime_pmu_volt_load(io, None), (0x65, diag));
            assert_eq!(io.rail_set_posts.len(), ordinal);
            assert!(!io.surface_held(RAIL_SET));
            assert_eq!(runtime_pmu_volt_load(io, None), (0, 0));
            assert_eq!(io.rail_set_posts.len(), ordinal + 2);
            assert!(io.held());
        });
    }
}

#[test]
fn pmgr_timeout_disables_polling_without_retiring_voltage_status() {
    reset_logs();
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    state
        .power_req_buf
        .borrow_mut()
        .resize(gv100_pmu_tables::REQUEST_MAX, 0);
    *state.budget.borrow_mut() = Some(17);

    io.mode = Mode::Silent;
    assert_eq!(
        runtime_pmu_volt_rail_status(&mut io, 0).0,
        pmu_fbq::TIMEOUT.0
    );
    assert!(io.held());
    let voltage_seq = io.posts[0].seq;

    *state.status_shape.borrow_mut() = None;
    io.mode = Mode::AutoReply;
    runtime_pmu_power_poll_status(&mut io, 1, 1, gv100_pmu_tables::GROUPS.len() as u32);
    assert_eq!(*state.status_shape.borrow(), Some((1, 1)));
    assert_eq!(io.posts.len(), 4);
    assert_eq!(*state.budget.borrow(), Some(17));

    io.mode = Mode::Silent;
    assert_eq!(pmu_power_read(&mut io), None);
    assert_eq!(*state.status_shape.borrow(), None);
    assert_eq!(*state.budget.borrow(), Some(17));
    assert_eq!(io.posts.len(), 5);
    let copy_out = [
        0x18,
        pmu_volt::FUNC_BOARDOBJ_GRP_CMD,
        gv100_pmu_tables::COPY_OUT.class,
        1,
    ];
    for post in &io.posts[1..] {
        assert_eq!(post.command, copy_out, "PMGR sequence {}", post.seq);
    }
    let pmgr_seq = io.posts[4].seq;
    assert_ne!(pmgr_seq, voltage_seq);

    io.mode = Mode::AutoReply;
    assert_eq!(pmu_power_read(&mut io), None);
    assert_eq!(io.posts.len(), 5);
    assert!(!state.transport.borrow().has_failed());
    POWER_LOGS.with(|logs| {
        let logs = logs.borrow();
        let mut failures = logs.iter().filter(|entry| entry.0 == 8);
        assert_eq!(failures.next(), Some(&(8, pmu_fbq::TIMEOUT.0, 0, 0)));
        assert_eq!(failures.next(), None);
    });

    io.rail_writes.clear();
    for status in [pmu_fbq::STATE_IN_USE.0, 0x80 | pmu_fbq::NOT_SUPPORTED.0] {
        io.enqueue_reply(pmgr_seq);
        assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, status);
        assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
        assert!(io.held());
    }
    assert_eq!(io.status_bytes_written(), 0);
    assert_eq!(io.posts.len(), 5);

    io.enqueue_reply(voltage_seq);
    assert_eq!(runtime_pmu_volt_rail_status(&mut io, 0).0, 0);
    assert!(!io.held());
}

#[test]
fn vid_pair_reads_both_words_in_order_on_error() {
    let mut regs = Reg {
        fail_read: Some(VID0_PWM_0),
        ..Reg::default()
    };
    assert_eq!(read_vid0_pwm_pair(&mut regs), (u32::MAX, 0x43));
    assert_eq!(regs.pwm_reads, [VID0_PWM_0, VID0_PWM_1]);
}

#[test]
fn voltage_load_validates_pwm_before_service_and_after_retirement() {
    let load = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_load(io, None);
    for live in [false, true] {
        for duty in [0, 160] {
            with_rail_set_mode(1, Mode::Silent, |io| {
                if live {
                    io.mode = Mode::Silent;
                    let mut rpc = [0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE];
                    pmu_volt::init_volt_set_voltage_rpc(
                        &mut rpc,
                        pmu_volt::VOLT_CLIENT_PERF_CORE_VF_SEQ,
                        0,
                        825_000,
                    );
                    let tr = &mut *io.state.transport.borrow_mut();
                    assert_eq!(tr.execute(io, &mut rpc), Ok(pmu_fbq::TIMEOUT));
                    assert!(tr.has_unretired_voltage_set());
                } else {
                    assert_eq!(load(io), (0x65, 0x6500));
                    assert!(io.surface_held(RAIL_SET));
                }
                io.rail_set_mode = None;
                io.mode = Mode::AutoReply;
                assert_without_bar2_or_posts(io, load, (0x63, 0x6300), 1);
                io.enqueue_reply(io.posts.last().unwrap().seq);

                // This reply must remain queued across all entry paths until PWM is valid.
                let tail = io.regs[&MSGQ_TAIL];
                io.registers.pwm0.set(0);
                assert_without_bar2_or_posts(io, load, (0x80, 0x80), 0);
                assert_without_bar2_or_posts(
                    io,
                    |io| runtime_pmu_volt_init_and_scale(io, 825_000).loaded,
                    false,
                    0,
                );
                assert_eq!(scale_logs().last().unwrap().0, 0x80);
                assert_without_bar2_or_posts(
                    io,
                    |io| runtime_pmu_volt_restore_to(io, 825_000, 750_000, false),
                    Err(825_000),
                    0,
                );
                assert_eq!(io.regs[&MSGQ_TAIL], tail);
                assert_ne!(io.regs[&MSGQ_HEAD], tail);

                io.registers.pwm0.set(160);
                io.registers.pwm_reads.clear();
                io.pwm_on_message = Some((320, duty));
                if duty == 0 {
                    assert_without_bar2_or_posts(io, load, (0x80, 0x80), 1);
                } else {
                    let before = (io.posts.len(), io.interrupt_passes);
                    assert_eq!(load(io), (0, 0));
                    // The load that got no answer had sent the two THERM groups.
                    let posts = if live { 7 } else { 5 };
                    assert_eq!(io.posts.len() - before.0, posts);
                    assert_eq!(io.interrupt_passes - before.1, posts + 1);
                    // Firmware payload fields for VOLT_DEVICE_PWM.rawPeriod and VOLT_RAIL.bootVoltageuV.
                    let device =
                        pmu_volt::SS_OFF_VOLT_DEVICE_SET as usize + pmu_volt::VOLT_DEVICE_HDR_BYTES;
                    let rail =
                        pmu_volt::SS_OFF_VOLT_RAIL_SET as usize + pmu_volt::VOLT_RAIL_HDR_BYTES;
                    assert_eq!(nv_rs_core::le::idx::u32(&io.surface, device + 0x1c), 320);
                    assert_eq!(nv_rs_core::le::idx::u32(&io.surface, rail + 0x38), 800_000);
                }
                assert_eq!(
                    io.registers.pwm_reads,
                    [VID0_PWM_0, VID0_PWM_1, VID0_PWM_0, VID0_PWM_1],
                );
                assert_eq!(io.regs[&MSGQ_HEAD], io.regs[&MSGQ_TAIL]);
                assert!(!io
                    .state
                    .transport
                    .borrow()
                    .has_unretired_voltage_mutation_or_rail_set());

                if duty != 0 {
                    io.registers.pwm_reads.clear();
                    let passes = io.interrupt_passes;
                    assert_eq!(load(io), (0, 0));
                    assert_eq!(io.interrupt_passes - passes, 5);
                    assert_eq!(io.registers.pwm_reads, [VID0_PWM_0, VID0_PWM_1]);
                }
            });
        }
    }
}

#[test]
fn startup_and_restore_preserve_rollback_after_published_error() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.set_fault = Some((850_000, SetFault::Ack(pmu_fbq::INVALID_STATE)));

    let startup = runtime_pmu_volt_init_and_scale(&mut io, 850_000);
    assert!(startup.loaded);
    assert!(!startup.raised);
    assert_eq!(startup.verified_uv, None);
    assert!(startup.volt_ambig_or_changed);
    assert_eq!(startup.rollback_uv, 850_000);

    let original_target = startup.orig_uv;
    io.set_fault = Some((original_target, SetFault::Ack(pmu_fbq::INVALID_STATE)));
    assert_eq!(original_target, 800_000);
    assert_eq!(
        runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, original_target, true),
        Err(850_000)
    );
    assert_eq!(io.set_rpcs, [825_000, 850_000, 825_000, original_target]);

    // The fault left the final request ambiguous. Retry from the last settled step.
    io.set_synced_uv(825_000);
    io.set_fault = None;
    assert_eq!(
        runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, original_target, true),
        Ok(())
    );
    assert_eq!(
        io.set_rpcs,
        [825_000, 850_000, 825_000, original_target, original_target]
    );
}

#[test]
fn strict_get_rejects_irregular_full_copy() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);

    assert_eq!(
        runtime_pmu_volt_get_live_uv_status(&mut io, 0),
        (0, Some(800_000))
    );
    io.irregular_voltage_get = true;
    assert_eq!(
        runtime_pmu_volt_get_live_uv_status(&mut io, 0),
        (pmu_fbq::INVALID_STATE.0, None)
    );
    assert_eq!(io.voltage_gets, 2);
}

#[test]
fn startup_requires_clean_set_replies_and_retains_only_published_debt() {
    for (fault, expected_upper, expected_posts) in [
        (SetFault::Reject, 825_000, &[825_000][..]),
        (SetFault::Short, 850_000, &[825_000, 850_000][..]),
        (SetFault::Irregular, 850_000, &[825_000, 850_000][..]),
    ] {
        reset_logs();
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.sync_pwm = true;
        io.set_synced_uv(800_000);
        io.set_fault = Some((850_000, fault));

        // A mistaken success would post a third SET even though the fixture's PWM stays flat.
        let startup = runtime_pmu_volt_init_and_scale(&mut io, 875_000);
        assert_eq!(scale_logs().last().unwrap().2, 0x40, "{fault:?}");
        assert!(startup.loaded, "{fault:?}");
        assert!(!startup.raised, "{fault:?}");
        assert!(startup.volt_ambig_or_changed, "{fault:?}");
        assert_eq!(startup.orig_uv, 800_000, "{fault:?}");
        assert_eq!(startup.rollback_uv, expected_upper, "{fault:?}");
        // Also with `Reject`: the PMU acknowledged 825,000 uV, but nothing measured it.
        assert_eq!(startup.verified_uv, None, "{fault:?}");
        assert_eq!(io.set_rpcs, expected_posts, "{fault:?}");
        assert_eq!(io.voltage_gets, 1, "{fault:?}");
    }
}

#[test]
fn a_therm_group_that_cannot_be_staged_ends_the_fan_start() {
    with_fan_image(Some(PmuVbios::with_fan()), |io| {
        pmu_fan_session_open(io).unwrap();
        // The surface ends inside the area of the device group, so its staging write fails.
        io.surface.truncate(pmu_volt::SS_OFF_THERM_DEVICE_SET as usize + 4);
        assert_eq!(pmu_fan_start_commands(io, 0), (3, 0x86));
        assert!(io.posts.is_empty() && !*io.state.therm_loaded.borrow());
    });
}

#[test]
fn a_stopped_pmu_gives_0xc0_for_the_first_step_that_is_not_sent() {
    for (therm_loaded, step) in [(false, 3), (true, 4)] {
        with_fan_image(Some(PmuVbios::with_fan()), |io| {
            pmu_fan_session_open(io).unwrap();
            io.state.therm_loaded.replace(therm_loaded);
            io.state.transport.borrow_mut().mark_falcon_halted();
            assert_eq!(pmu_fan_start_commands(io, 0), (step, 0xc0));
            assert!(io.posts.is_empty());
        });
    }
}

#[test]
fn loaded_restore_holds_its_target_until_live_set_retires() {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    io.sync_pwm = true;
    io.set_synced_uv(800_000);
    io.set_fault = Some((825_000, SetFault::Silent));

    let startup = runtime_pmu_volt_init_and_scale(&mut io, 825_000);
    assert!(startup.loaded);
    assert_eq!(startup.orig_uv, 800_000);
    assert_eq!(startup.rollback_uv, 825_000);
    assert_eq!(io.set_rpcs, [825_000]);
    assert!(state.transport.borrow().has_unretired_voltage_set());

    let restore = |io: &mut PmuIo<'_, '_>| {
        runtime_pmu_volt_restore_to(io, startup.rollback_uv, startup.orig_uv, true)
    };
    assert_without_bar2_or_posts(&mut io, restore, Err(825_000), 1);
    let late = io.posts.last().unwrap().seq;
    // The unanswered SET did raise the rail, so the restore has to lower it.
    io.set_synced_uv(825_000);
    io.enqueue_reply(late);
    assert_eq!(restore(&mut io), Ok(()));
    assert!(!state.transport.borrow().has_unretired_voltage_set());
    assert_eq!((io.set_rpcs.as_slice(), io.live_uv), ([825_000, 800_000].as_slice(), 800_000));
    // At its target, it has nothing left to send.
    assert_eq!(restore(&mut io), Ok(()));
    assert_eq!(io.set_rpcs.len(), 2);
}
fn runtime_case(uv: u32, run: impl FnOnce(&mut PmuIo<'_, '_>)) {
    let state = State::default();
    let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
    let mut io = PmuIo::started(&state, &rpc);
    reset_logs();
    clock::NS.set(0);
    io.sync_pwm = true;
    io.set_synced_uv(uv);
    run(&mut io);
}

fn ensure_runtime_floor(
    io: &mut PmuIo<'_, '_>,
    floor: u32,
    pending: &mut Option<gpu::PendingPmuVoltRestore>,
    cached: &mut Option<u32>,
) -> bool {
    let state = io.state;
    runtime_pmu_volt_ensure_for_ndiv(
        io,
        state,
        (725_000u64 << 32) | 1_050_000,
        (u64::from(floor) << 32) | 100,
        pending,
        cached,
    )
}

#[test]
fn runtime_ensure_drops_cached_credit_when_prior_set_retires_before_status_timeout() {
    runtime_case(750_000, |io| {
        io.mode = Mode::Silent;
        assert_eq!(
            pmu_exec_volt_set_strict(io, 0, 775_000),
            (Ok(pmu_fbq::TIMEOUT), true, false)
        );
        assert!(io.state.transport.borrow().has_unretired_voltage_set());

        let mut cached = Some(850_000);
        let seq = io.posts[0].seq;
        assert!(!ensure_runtime_floor(io, 775_000, &mut None, &mut cached));
        assert_eq!(cached, None);
        assert_eq!(io.posts.len(), 1);

        io.enqueue_reply(seq);
        clock::NS.set(1_000_000_000);
        cached = Some(850_000);
        assert!(!ensure_runtime_floor(io, 775_000, &mut None, &mut cached));
        assert_eq!(cached, None);
        assert!(!io.state.transport.borrow().has_unretired_voltage_set());
        assert!(io.held());
        assert_eq!((io.posts.len(), io.voltage_gets), (2, 0));
        assert_eq!(io.set_rpcs, [775_000]);
    });
}

#[test]
fn runtime_voltage_is_unknown_after_an_unanswered_set_or_a_halt() {
    let step = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_step_live(io, Some(750_000), 775_000);
    // The PMU answers the GET after the SET, but the SET may still take effect later.
    runtime_case(750_000, |io| {
        io.set_fault = Some((775_000, SetFault::Silent));
        assert_eq!(runtime_pmu_volt_ask(io, 0, Some(750_000), 775_000), (None, true));
        assert_eq!((io.set_rpcs.as_slice(), io.voltage_gets), ([775_000].as_slice(), 1));
        // Nor does an older value count, before the next request is due or once the late answer is there.
        io.state.volt_pacing.borrow_mut().record(0, false);
        assert_without_bar2_or_posts(io, step, None, 0);
        io.enqueue_reply(io.posts[1].seq);
        io.mode = Mode::Silent;
        assert_eq!(runtime_pmu_volt_ask(io, 0, Some(750_000), 775_000), (None, false));
        assert!(!io.state.transport.borrow().has_unretired_voltage_set());
    });
    // The PMU halts during the status request.
    runtime_case(750_000, |io| {
        io.mode = Mode::Fw(0x41);
        io.registers.cpuctl.set(0x10);
        assert_eq!(runtime_pmu_volt_ask(io, 0, Some(750_000), 775_000), (None, false));
        // The failure stays recorded, also when CPUCTL no longer shows the halt.
        io.registers.cpuctl.set(0);
        io.state.volt_pacing.borrow_mut().record(0, false);
        assert_without_bar2_or_posts(io, step, None, 0);
    });
}

#[test]
fn loaded_restore_sends_nothing_to_a_halted_pmu() {
    runtime_case(825_000, |io| {
        io.registers.cpuctl.set(0x10);
        let restore = |io: &mut PmuIo<'_, '_>| runtime_pmu_volt_restore_to(io, 825_000, 800_000, true);
        assert_without_bar2_or_posts(io, restore, Err(825_000), 0);
    });
}

#[test]
fn final_measurement_must_corroborate_both_startup_and_restore() {
    // 808,000 uV lies between two PWM steps: the PWM shows 812,500, only 808,000 is proven.
    for (target, upper, pending_pwm) in [
        (825_000, 825_000, false),
        (825_000, 825_000, true),
        (808_000, 812_500, false),
    ] {
        let state = State::default();
        let rpc = RefCell::new([0; pmu_volt::RPC_SIZE_VOLT_SET_VOLTAGE]);
        let mut io = PmuIo::started(&state, &rpc);
        io.sync_pwm = true;
        io.set_synced_uv(800_000);
        io.pwm_pending_on_get = pending_pwm.then_some(2);

        let startup = runtime_pmu_volt_init_and_scale(&mut io, target);
        assert_eq!(io.set_rpcs, [target]);
        assert_eq!(startup.raised, !pending_pwm);
        assert_eq!(startup.verified_uv, (!pending_pwm).then_some(target));
        assert_eq!(startup.orig_uv, 800_000);
        assert_eq!(startup.rollback_uv, upper);

        io.set_synced_uv(target);
        io.pwm_pending_on_get = pending_pwm.then_some(4);
        assert_eq!(
            runtime_pmu_volt_restore_to(&mut io, startup.rollback_uv, startup.orig_uv, true),
            if pending_pwm { Err(upper) } else { Ok(()) }
        );
        assert_eq!(io.voltage_gets, 4);
        assert_eq!(io.set_rpcs, [target, startup.orig_uv]);
    }
}

#[test]
fn startup_reports_no_raise_unless_the_rail_reached_the_target() {
    // Boot voltage, target, (voltage, PWM period) after the SET; confirmed voltage, restore start.
    for (boot, target, lands, verified, rollback) in [
        // The rail stops within one PWM step below the target, or goes too far.
        (800_000, 825_000, Some((820_000, 160)), Some(820_000), 825_000),
        (800_000, 825_000, Some((850_000, 160)), Some(850_000), 850_000),
        // The PWM stays where it was, or its period changes.
        (803_000, 806_250, Some((806_250, 160)), Some(806_250), 806_250),
        (800_000, 825_000, Some((850_000, 80)), None, 850_000),
        // No SET: the target lies between the PMU's value and the PWM's, or only the PWM's is in the range.
        (803_000, 805_000, None, Some(803_000), 803_000),
        (648_000, 825_000, None, None, pmu_volt::BOOT_VOLT_UV),
    ] {
        runtime_case(boot, |io| {
            io.set_lands = lands;
            let startup = runtime_pmu_volt_init_and_scale(io, target);
            assert!(startup.loaded && !startup.raised, "{boot} -> {target}");
            assert_eq!(io.set_rpcs.len(), usize::from(lands.is_some()), "{boot} -> {target}");
            assert_eq!((startup.verified_uv, startup.rollback_uv), (verified, rollback), "{boot} -> {target}");
        });
    }
    // The PWM change ends only while the PMU reads the boot voltage.
    runtime_case(800_000, |io| {
        io.registers.pwm1.set(io.registers.pwm1.get() | (1 << 31));
        io.pwm_pending_on_get = Some(1);
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, None, 0));
    });
    // The PMU halts after the boot reading, before a SET. The reading still counts.
    runtime_case(800_000, |io| {
        io.halt_after_get = true;
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert!(io.state.transport.borrow().has_failed());
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, Some(800_000), 0));
    });
    // The PMU refuses the boot reading.
    runtime_case(pmu_volt::BOOT_VOLT_UV, |io| {
        io.fw_on_func = Some((pmu_volt::FUNC_VOLT_RAIL_GET_VOLTAGE, 0x41));
        let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
        assert_eq!((startup.raised, startup.verified_uv, io.set_rpcs.len()), (false, None, 0));
    });
}

#[test]
fn startup_keeps_no_restore_if_a_rail_set_is_unanswered() {
    for (ordinal, _) in RAIL_SET_TIMEOUTS {
        with_rail_set_mode(ordinal, Mode::Silent, |io| {
            let startup = runtime_pmu_volt_init_and_scale(io, 825_000);
            assert!(io.surface_held(RAIL_SET), "SET {ordinal}");
            assert!(!startup.loaded && !startup.volt_ambig_or_changed, "SET {ordinal}");
        });
    }
}

#[test]
fn restore_succeeds_only_if_the_rail_is_measured_at_its_target() {
    // Rail, kept voltage, target, (voltage, PWM period) after a SET; the SETs sent, the result.
    for (rail, kept, target, lands, sets, result) in [
        // The rail ends elsewhere, or the PWM period changes. The highest voltage is kept.
        (825_000, 850_000, 800_000, Some((812_500, 160)), &[800_000][..], Err(850_000)),
        (823_000, 800_000, 800_000, Some((812_500, 160)), &[800_000], Err(825_000)),
        (825_000, 825_000, 800_000, Some((846_000, 160)), &[800_000], Err(850_000)),
        (825_000, 800_000, 800_000, Some((800_000, 80)), &[800_000], Err(825_000)),
        (825_000, 825_000, 800_000, Some((846_000, 80)), &[800_000], Err(846_000)),
        // Only the PMU's value, or only the PWM's, is within one step of the target.
        (825_000, 825_000, 800_000, Some((804_000, 160)), &[800_000], Err(825_000)),
        (825_000, 825_000, 801_000, Some((794_000, 160)), &[801_000], Err(825_000)),
        // The PWM is up to one step above the PMU's value. The value farther from the target counts.
        (823_000, 825_000, 793_750, None, &[800_000, 793_750], Ok(())),
        (803_000, 806_250, 831_250, None, &[828_000], Ok(())),
        (803_000, 806_250, 800_000, None, &[800_000], Ok(())),
    ] {
        runtime_case(rail, |io| {
            io.set_lands = lands;
            assert_eq!(runtime_pmu_volt_restore_to(io, kept, target, true), result, "{rail} -> {target}");
            assert_eq!(io.set_rpcs, sets, "{rail} -> {target}");
        });
    }
    // At its target, one reading is all it needs, also if the PMU would refuse the rail status.
    runtime_case(800_000, |io| {
        io.fw_on_func = Some((pmu_volt::FUNC_BOARDOBJ_GRP_CMD, 0x41));
        assert_eq!(runtime_pmu_volt_restore_to(io, 800_000, 800_000, true), Ok(()));
        assert_eq!((io.posts.len(), io.voltage_gets), (1, 1));
    });
    // A SET upwards without an answer may still raise the rail.
    runtime_case(650_000, |io| {
        io.set_fault = Some((675_000, SetFault::Silent));
        assert_eq!(runtime_pmu_volt_restore_to(io, 650_000, 700_000, true), Err(675_000));
    });
    // No SET: it would exceed the rail's limit, or the PMU and the PWM disagree at the start.
    for (limit, pmu_uv, kept) in
        [(820_000, 850_000, 850_000), (875_000, 800_000, 850_000), (875_000, 860_000, 860_000)]
    {
        runtime_case(850_000, |io| {
            (io.max_limit_uv, io.live_uv) = (limit, pmu_uv);
            assert_eq!(runtime_pmu_volt_restore_to(io, 850_000, 800_000, true), Err(kept));
            assert!(io.set_rpcs.is_empty());
        });
    }
}
