//! Cold POST ("cold devinit") of a Tesla P100 (GP100) from the card's own VBIOS, for the
//! GP100 runtime. Pure decision and sequencing logic over [`Io`]; the kernel supplies the
//! register access, the PMU reset, the 1 ms wait, the bring-up notes and the latch.
//!
//! Order (Nouveau v6.8 `nvkm/subdev/devinit/gm200.c` `gm200_devinit_post`, with the
//! `nvkm/subdev/bios/shadowrom.c` PROM source in front of it):
//! 1. Classify with reads only: warm (POST bit 1 set, `0x100ce0` non-zero) does nothing;
//!    cold (POST clear, `0x100ce0` zero, PMU and PCI identity exactly in the measured
//!    power-on state) is eligible; anything else is refused.
//! 2. Read the PROM (BAR0 `0x300000`) twice with the ROM shadow bit clear, parse it (PR 453
//!    parser, no digest pin) and validate every destination against the PMU HWCFG sizes.
//!    The first device write of the whole sequence is the reversible shadow bit, and only
//!    when it is set; on our cards it is already clear.
//! 3. Claim the per-device latch, then run DEVINIT and PRE_OS (`gp100_cold_devinit`).
//!    After `CPUCTL = 2` nothing resets the PMU or retries, on any path.
//! 4. Require POST bit 1, a stable non-zero `0x100ce0`, and two identical FBPA snapshots
//!    that add up to the `0x100ce0` capacity (PR 453 `gp100_runtime_handoff` rules).

use super::gp100_cold_devinit::{self as seq, Limits, Phase, PlanError, RunError};
use super::gp100_cold_devinit_pio::{self as pio, Backend, Io};
use super::gp100_vbios_devinit as vbios;
use crate::mmu::vram;

/// Bring-up notes `0x4c47_0350..0x4c47_035f` (next to the GP100 runtime's `0x4c47_03xx`).
pub mod note {
    /// Class decided: 1 warm (no action), 2 cold (eligible), 3 refused, 4 spent (latch).
    pub const CLASS: u32 = 0x4c47_0350;
    /// Why it refused or failed: `code << 24 | detail` (see `reason`).
    pub const REASON: u32 = 0x4c47_0351;
    /// Before any write: `0x2240c`, `0x100ce0`, `0x200`, PMU CPUCTL, PMU MAILBOX0.
    pub const POST_BEFORE: u32 = 0x4c47_0352;
    pub const CSTATUS_BEFORE: u32 = 0x4c47_0353;
    pub const PMC_BEFORE: u32 = 0x4c47_0354;
    pub const CPUCTL_BEFORE: u32 = 0x4c47_0355;
    pub const MAILBOX0_BEFORE: u32 = 0x4c47_0356;
    /// PROM bytes validated and compared twice (parsed source end, DWORD-rounded).
    pub const ROM_BYTES: u32 = 0x4c47_0357;
    /// Sequencer phase entered: 0 validate .. 9 complete (`gp100_cold_devinit::Phase`).
    pub const PHASE: u32 = 0x4c47_0358;
    /// DEVINIT wait in ms until PMU MAILBOX0 bit 13; `0xffffffff` on timeout.
    pub const WAIT_MS: u32 = 0x4c47_0359;
    /// After the run: `0x2240c`, `0x100ce0`, FBPA total in MiB (or `0x8000_0000 | error`).
    pub const POST_AFTER: u32 = 0x4c47_035a;
    pub const CSTATUS_AFTER: u32 = 0x4c47_035b;
    pub const FBPA_MIB: u32 = 0x4c47_035c;
    /// Final outcome: 0 posted and checked, 1 warm (nothing done), `0x8000_0000 | code`.
    pub const OUTCOME: u32 = 0x4c47_035d;
    /// ROM shadow word (PCI config 0x50 through the BAR0 mirror `0x88050`) before.
    pub const ROM_SHADOW_BEFORE: u32 = 0x4c47_035e;
    /// PMU MAILBOX0 after the run (bit 13 = DEVINIT done).
    pub const MAILBOX0_AFTER: u32 = 0x4c47_035f;
}

/// Refusal and failure codes (`note::REASON` bits 31:24; the detail is bits 23:0).
pub mod reason {
    /// Two reads of a classification register differ (detail: register).
    pub const UNSTABLE: u32 = 0x01;
    /// A classification register reads all-ones or `0xbad.....` (detail: register).
    pub const SENTINEL: u32 = 0x02;
    /// BOOT0 is not `0x130000a1`.
    pub const BOOT0: u32 = 0x03;
    /// POST and `0x100ce0` disagree (detail: POST[7:0] << 16 | CSTATUS[15:0]).
    pub const MIXED: u32 = 0x04;
    /// PCI identity or PMU not in the measured power-on state (detail: register).
    pub const NOT_POWER_ON: u32 = 0x05;
    /// Latch: 1 an earlier attempt failed or is running, 2 an earlier attempt succeeded but
    /// the card reads cold again, 3 the claim was lost.
    pub const SPENT: u32 = 0x06;
    /// A register access returned an error or was outside the allowlist (detail: register).
    pub const ACCESS: u32 = 0x07;
    /// The caller could not provide a PROM buffer.
    pub const NO_BUFFER: u32 = 0x10;
    /// No `0x55aa` signature at PROM offset 0.
    pub const SIGNATURE: u32 = 0x12;
    /// PR 453 parser refused the image (detail: `gp100_vbios_devinit::Error::code`).
    pub const PARSE: u32 = 0x13;
    /// The plan does not fit the PMU or is malformed (detail: `PlanError::code`).
    pub const PLAN: u32 = 0x14;
    /// The second PROM read differs from the first (detail: byte offset).
    pub const PROM_MISMATCH: u32 = 0x15;
    /// PMU access failed before the PMU was started (detail: register).
    pub const LOAD: u32 = 0x20;
    /// DEVINIT did not set MAILBOX0 bit 13 within 2,000 ms.
    pub const TIMEOUT: u32 = 0x21;
    /// Live `pmu_args` read disagreed with the ROM (detail: field 8 or 0x10).
    pub const ARGS: u32 = 0x22;
    /// PMU access failed after DEVINIT was started (detail: register).
    pub const RUNNING: u32 = 0x23;
    /// After the run POST bit 1 is clear.
    pub const POST_CLEAR: u32 = 0x30;
    /// After the run `0x100ce0` is zero, a sentinel, or below 512 MiB.
    pub const CSTATUS: u32 = 0x31;
    /// The two post-run samples differ.
    pub const POST_UNSTABLE: u32 = 0x32;
    /// FBPA snapshot refused (detail: 1 read, 2 invalid value, 3 geometry).
    pub const FBPA: u32 = 0x33;
    /// FBPA total disagrees with the `0x100ce0` capacity (detail: total MiB).
    pub const CAPACITY: u32 = 0x34;
}

pub const BOOT0: u32 = 0x0000_0000;
pub const GP100_BOOT0: u32 = 0x1300_00a1;
/// PCI config dword 0 through the BAR0 config mirror (Nouveau `subdev/pci/gp100.c`
/// `.cfg.addr = 0x088000`): device `0x15f8`, vendor `0x10de`.
pub const PCI_ID: u32 = 0x0008_8000;
pub const P100_PCI_ID: u32 = 0x15f8_10de;
/// PCI config 0x50 (ROM shadow, bit 0) through the same mirror (`nvkm_pci_rom_shadow`).
pub const ROM_SHADOW: u32 = 0x0008_8050;
pub const POST: u32 = 0x0002_240c;
pub const POST_DONE: u32 = 1 << 1;
pub const CSTATUS: u32 = 0x0010_0ce0;
pub const PMC_ENABLE: u32 = 0x0000_0200;
pub const PROM_BASE: u32 = 0x0030_0000;
/// PROM bytes read in the first pass (PR 453 used the same 256 KiB window).
pub const PROM_BYTES: usize = 0x4_0000;
/// The runtime refuses `0x100ce0` capacities at or below this.
const MIN_BYTES: u64 = 512 << 20;

/// PMU HWCFG of a P100 (48 KiB IMEM, 40 KiB DMEM).
pub const HWCFG_POWER_ON: u32 = 0x400d_40c0;
/// Power-on state measured on a P100 after a full power cut (2026-12-04). A card we
/// already started (MAILBOX0 0x5000/0x2000, BOOTVEC set, CPUCTL changed) never matches.
pub const POWER_ON: [(u32, u32); 9] = [
    (PCI_ID, P100_PCI_ID),
    (PMC_ENABLE, 0x4000_2020),
    (pio::CPUCTL, 0x0000_0020),
    (pio::MAILBOX0, 0x0000_0300),
    (pio::MAILBOX1, 0),
    (pio::BOOTVEC, 0),
    (pio::HWCFG, HWCFG_POWER_ON),
    (pio::DMACTL, 0x0000_0080),
    (pio::SCTL, 0x0000_3002),
];

/// FBPA topology registers, Nouveau `gm200_ram_new_` / `gp100_ram_new_` order (PR 453
/// `capture_gp100_fbpa_snapshot`): FBP count, FBP disable, LTC count, FBPA per FBP,
/// FBPA disable; then LTC masks `0x21d70 + 4 * fbp`, amounts `0x90020c + 0x4000 * fbpa`.
const FBP_COUNT: u32 = 0x0002_2438;
const FBP_DISABLE: u32 = 0x0002_1d38;
const LTC_COUNT: u32 = 0x0002_2450;
const FBPA_PER_FBP: u32 = 0x0002_2458;
const FBPA_DISABLE: u32 = 0x0002_1c14;
const LTC_MASK: u32 = 0x0002_1d70;
const FBPA_AMOUNT: u32 = 0x0090_020c;
const GP100_FBPS: u32 = 8;
const GP100_LTCS: u32 = 2;
const GP100_FBPAS_PER_FBP: u32 = 2;
const GP100_FBPAS: usize = 16;
const FBPA_WORDS: usize = 5 + GP100_FBPS as usize + GP100_FBPAS;

/// Every register this module reads by itself (the PMU backend has its own list).
pub fn read_allowed(register: u32) -> bool {
    // FBPA broadcast: reads there have wedged the PRI bus on our cards.
    if (0x009a_0000..0x009a_1000).contains(&register) {
        return false;
    }
    let prom_end = PROM_BASE + PROM_BYTES as u32;
    let fbpa_last = FBPA_AMOUNT + 0x4000 * (GP100_FBPAS as u32 - 1);
    let fbpa = (FBPA_AMOUNT..=fbpa_last).contains(&register)
        && (register - FBPA_AMOUNT).is_multiple_of(0x4000);
    let ltc = (LTC_MASK..LTC_MASK + 4 * GP100_FBPS).contains(&register) && register & 3 == 0;
    let prom = (PROM_BASE..prom_end).contains(&register) && register & 3 == 0;
    let listed = matches!(
        register,
        BOOT0
            | PCI_ID
            | ROM_SHADOW
            | POST
            | CSTATUS
            | PMC_ENABLE
            | pio::MAILBOX0
            | pio::MAILBOX1
            | pio::CPUCTL
            | pio::BOOTVEC
            | pio::HWCFG
            | pio::DMACTL
            | pio::SCTL
            | FBP_COUNT
            | FBP_DISABLE
            | LTC_COUNT
            | FBPA_PER_FBP
            | FBPA_DISABLE
    );
    listed || fbpa || ltc || prom
}

/// The only register this module writes by itself.
pub const fn write_allowed(register: u32) -> bool {
    register == ROM_SHADOW
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Warm = 1,
    Cold = 2,
    Refused = 3,
    Spent = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Already POSTed: nothing was written.
    Warm,
    /// Cold card POSTed and checked.
    Posted { waited_ms: u32, cstatus: u32 },
}

/// Refused or failed. `reason` is `code << 24 | detail`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub class: Class,
    pub reason: u32,
    /// True once the PMU may have been touched (the latch is then consumed).
    pub wrote_pmu: bool,
}

impl Refusal {
    pub const fn code(self) -> u32 {
        self.reason >> 24
    }
}

const fn why(code: u32, detail: u32) -> u32 {
    code << 24 | (detail & 0x00ff_ffff)
}

/// Per-device one-shot latch, kept by the caller for the module's lifetime.
pub trait Latch {
    /// `None`: never attempted. `Some(true)`: an attempt succeeded. `Some(false)`: an
    /// attempt failed or is still in progress.
    fn attempted(&self) -> Option<bool>;
    /// Take the latch; false if somebody else holds it.
    fn claim(&mut self) -> bool;
    fn finish(&mut self, ok: bool);
}

fn sentinel(value: u32) -> bool {
    value == u32::MAX || value >> 20 == 0xbad
}

fn read<I: Io>(io: &mut I, register: u32) -> Result<u32, u32> {
    if !read_allowed(register) {
        return Err(why(reason::ACCESS, register));
    }
    io.read32(register)
        .map_err(|_| why(reason::ACCESS, register))
}

fn write<I: Io>(io: &mut I, register: u32, value: u32) -> Result<(), u32> {
    if !write_allowed(register) {
        return Err(why(reason::ACCESS, register));
    }
    io.write32(register, value)
        .map_err(|_| why(reason::ACCESS, register))
}

/// Two reads that must agree and must not be bus-error values.
fn stable<I: Io>(io: &mut I, register: u32) -> Result<u32, u32> {
    let first = read(io, register)?;
    let second = read(io, register)?;
    if first != second {
        return Err(why(reason::UNSTABLE, register));
    }
    if sentinel(first) {
        return Err(why(reason::SENTINEL, register));
    }
    Ok(first)
}

fn refuse(class: Class, reason: u32) -> Refusal {
    Refusal {
        class,
        reason,
        wrote_pmu: false,
    }
}

/// Step 1. Reads only. `Ok(Warm)`, `Ok(Cold)` with the ROM shadow word, or a refusal.
#[inline(never)]
fn classify<I: Io>(io: &mut I, attempted: Option<bool>) -> Result<(Class, u32), Refusal> {
    let refused = |reason| refuse(Class::Refused, reason);
    let boot0 = stable(io, BOOT0).map_err(refused)?;
    let post = stable(io, POST).map_err(refused)?;
    let cstatus = stable(io, CSTATUS).map_err(refused)?;
    io.note(note::POST_BEFORE, post);
    io.note(note::CSTATUS_BEFORE, cstatus);
    if attempted == Some(false) {
        return Err(refuse(Class::Spent, why(reason::SPENT, 1)));
    }
    if post & POST_DONE != 0 && cstatus != 0 {
        return Ok((Class::Warm, 0));
    }
    if boot0 != GP100_BOOT0 {
        return Err(refused(why(reason::BOOT0, 0)));
    }
    if post & POST_DONE != 0 || cstatus != 0 {
        let detail = (post & 0xff) << 16 | (cstatus & 0xffff);
        return Err(refused(why(reason::MIXED, detail)));
    }
    if attempted == Some(true) {
        return Err(refuse(Class::Spent, why(reason::SPENT, 2)));
    }
    let mut seen = [0u32; POWER_ON.len()];
    for (slot, &(register, _)) in seen.iter_mut().zip(POWER_ON.iter()) {
        *slot = stable(io, register).map_err(refused)?;
    }
    io.note(note::PMC_BEFORE, seen[1]);
    io.note(note::CPUCTL_BEFORE, seen[2]);
    io.note(note::MAILBOX0_BEFORE, seen[3]);
    for (&value, &(register, expected)) in seen.iter().zip(POWER_ON.iter()) {
        if value != expected {
            return Err(refused(why(reason::NOT_POWER_ON, register)));
        }
    }
    let shadow = stable(io, ROM_SHADOW).map_err(refused)?;
    io.note(note::ROM_SHADOW_BEFORE, shadow);
    Ok((Class::Cold, shadow))
}

/// Parse and validate `rom`; return the byte count that must match between the two reads.
#[inline(never)]
fn checked_extent(rom: &[u8], limits: Limits) -> Result<usize, u32> {
    if rom.len() < 2 || rom[0] != 0x55 || rom[1] != 0xaa {
        return Err(why(reason::SIGNATURE, 0));
    }
    let mut plan = vbios::empty_plan(rom);
    vbios::parse_into(rom, &mut plan).map_err(|e| why(reason::PARSE, e.code()))?;
    seq::validate(&plan, limits).map_err(|e| why(reason::PLAN, e.code()))?;
    let end = plan.source_end().max(plan.declared_end);
    let end = end
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or(why(reason::PLAN, PlanError::DestinationOverflow.code()))?;
    if end > rom.len() {
        return Err(why(reason::PARSE, vbios::Error::Truncated.code()));
    }
    Ok(end)
}

/// Pass 1 (whole buffer), parse + validate, pass 2 (compare up to the parsed extent).
#[inline(never)]
fn read_and_check_prom<I: Io>(io: &mut I, rom: &mut [u8], limits: Limits) -> Result<usize, u32> {
    for (index, chunk) in rom.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = read(io, PROM_BASE + (index as u32) * 4)?.to_le_bytes();
    }
    let end = checked_extent(rom, limits)?;
    for (index, chunk) in rom[..end].as_chunks::<4>().0.iter().enumerate() {
        let word = read(io, PROM_BASE + (index as u32) * 4)?;
        // Integer compare: a slice compare would become a `memcmp` call, which the kernel
        // object check forbids.
        if word != u32::from_le_bytes(*chunk) {
            return Err(why(reason::PROM_MISMATCH, (index * 4) as u32));
        }
    }
    Ok(end)
}

/// Step 2 with Nouveau's ROM-shadow handling (`nvbios_prom_init` clears config 0x50 bit 0,
/// `nvbios_prom_fini` sets it again). We write only when the bit is set, and restore the
/// word we saw, on every path.
#[inline(never)]
fn acquire_prom<I: Io>(
    io: &mut I,
    rom: &mut [u8],
    shadow: u32,
    limits: Limits,
) -> Result<usize, u32> {
    if rom.is_empty() || !rom.len().is_multiple_of(4) || rom.len() > PROM_BYTES {
        return Err(why(reason::NO_BUFFER, rom.len() as u32));
    }
    let cleared = shadow & 1 != 0;
    if cleared {
        write(io, ROM_SHADOW, shadow & !1)?;
    }
    let result = read_and_check_prom(io, rom, limits);
    if cleared {
        let restored = write(io, ROM_SHADOW, shadow);
        if result.is_ok() {
            restored?;
        }
    }
    result
}

/// One post-run sample: POST, CSTATUS, then the FBPA topology words.
struct Sample {
    post: u32,
    cstatus: u32,
    fbpa: [u32; FBPA_WORDS],
    fbpa_error: u32,
}

#[inline(never)]
fn sample<I: Io>(io: &mut I) -> Result<Sample, u32> {
    let mut out = Sample {
        post: read(io, POST)?,
        cstatus: read(io, CSTATUS)?,
        fbpa: [0; FBPA_WORDS],
        fbpa_error: 0,
    };
    let head = [
        FBP_COUNT,
        FBP_DISABLE,
        LTC_COUNT,
        FBPA_PER_FBP,
        FBPA_DISABLE,
    ];
    for (slot, register) in out.fbpa.iter_mut().zip(head) {
        *slot = read(io, register)?;
    }
    if out.fbpa[..5].iter().any(|&v| sentinel(v)) {
        out.fbpa_error = 1;
        return Ok(out);
    }
    // PR 453 `validate_pair`: 8 FBPs, 2 LTCs per FBP, 2 FBPAs per FBP, nothing disabled.
    // Only then are the per-partition registers read, so absent partitions are never read.
    if out.fbpa[0] & 0x1f != GP100_FBPS
        || out.fbpa[2] & 0x1f != GP100_LTCS
        || out.fbpa[3] & 0x1f != GP100_FBPAS_PER_FBP
        || out.fbpa[1] != 0
        || out.fbpa[4] != 0
    {
        out.fbpa_error = 3;
        return Ok(out);
    }
    for fbp in 0..GP100_FBPS {
        let value = read(io, LTC_MASK + 4 * fbp)?;
        out.fbpa[5 + fbp as usize] = value;
        if sentinel(value) {
            out.fbpa_error = 1;
            return Ok(out);
        }
        // `capture_gp100_fbpa_snapshot`: every LTC of the FBP disabled is invalid.
        if (!value) & ((1 << GP100_LTCS) - 1) == 0 {
            out.fbpa_error = 2;
            return Ok(out);
        }
    }
    for fbpa in 0..GP100_FBPAS {
        let value = read(io, FBPA_AMOUNT + 0x4000 * fbpa as u32)?;
        out.fbpa[13 + fbpa] = value;
        if sentinel(value) {
            out.fbpa_error = 1;
            return Ok(out);
        }
        if value & 0x000f_ffff == 0 {
            out.fbpa_error = 2;
            return Ok(out);
        }
    }
    Ok(out)
}

/// Step 4: POST bit, CSTATUS and FBPA agreement over two identical samples.
#[inline(never)]
fn post_check<I: Io>(io: &mut I) -> Result<u32, u32> {
    let first = sample(io)?;
    let second = sample(io)?;
    io.note(note::POST_AFTER, first.post);
    io.note(note::CSTATUS_AFTER, first.cstatus);
    // OR of XORs instead of an array compare (which would become `memcmp`).
    let fbpa_diff = first
        .fbpa
        .iter()
        .zip(second.fbpa.iter())
        .fold(0u32, |acc, (a, b)| acc | (a ^ b));
    if first.post != second.post
        || first.cstatus != second.cstatus
        || fbpa_diff != 0
        || first.fbpa_error != second.fbpa_error
    {
        io.note(note::FBPA_MIB, 0x8000_0000);
        return Err(why(reason::POST_UNSTABLE, 0));
    }
    if sentinel(first.post) || first.post & POST_DONE == 0 {
        return Err(why(reason::POST_CLEAR, first.post));
    }
    let cstatus_bytes = vram::usable_bytes(first.cstatus);
    if sentinel(first.cstatus) || first.cstatus == 0 || cstatus_bytes <= MIN_BYTES {
        return Err(why(reason::CSTATUS, first.cstatus));
    }
    if first.fbpa_error != 0 {
        io.note(note::FBPA_MIB, 0x8000_0000 | first.fbpa_error);
        return Err(why(reason::FBPA, first.fbpa_error));
    }
    let total_mib: u64 = first.fbpa[13..]
        .iter()
        .map(|&amount| u64::from(amount & 0x000f_ffff))
        .sum();
    io.note(note::FBPA_MIB, total_mib as u32);
    if total_mib << 20 != cstatus_bytes {
        return Err(why(reason::CAPACITY, total_mib as u32));
    }
    Ok(first.cstatus)
}

fn run_error(error: RunError<pio::Error>) -> u32 {
    match error {
        RunError::Prom(e) => why(reason::PARSE, e.code()),
        RunError::WrongPost => why(reason::PLAN, 0),
        RunError::BadPlan(e) => why(reason::PLAN, e.code()),
        RunError::Transport { phase, error } => {
            // From DevinitWait on, DEVINIT has been started (Phase is in sequence order).
            let code = if phase as u32 >= Phase::DevinitWait as u32 {
                reason::RUNNING
            } else {
                reason::LOAD
            };
            why(code, error.register())
        }
        RunError::Timeout { .. } => why(reason::TIMEOUT, 0),
        RunError::ArgumentMismatch { field, .. } => why(reason::ARGS, field),
    }
}

/// Step 3 and 4, after the latch is held.
#[inline(never)]
fn run_and_check<I: Io>(io: &mut I, rom: &[u8], limits: Limits) -> Result<Outcome, u32> {
    let mut plan = vbios::empty_plan(rom);
    vbios::parse_into(rom, &mut plan).map_err(|e| why(reason::PARSE, e.code()))?;
    let prepared = seq::validate(&plan, limits).map_err(|e| why(reason::PLAN, e.code()))?;
    let result = {
        let mut backend = Backend::new(io);
        seq::run_plan(&plan, prepared, &mut backend)
    };
    match result {
        Ok(waited) => io.note(note::WAIT_MS, waited),
        Err(RunError::Timeout { .. }) => io.note(note::WAIT_MS, u32::MAX),
        Err(_) => {}
    }
    let mailbox = read(io, pio::MAILBOX0).unwrap_or(u32::MAX);
    io.note(note::MAILBOX0_AFTER, mailbox);
    match result {
        Ok(waited) => {
            let cstatus = post_check(io)?;
            Ok(Outcome::Posted {
                waited_ms: waited,
                cstatus,
            })
        }
        Err(error) => {
            // Snapshot for the report; never touch the PMU again.
            if let Ok(post) = read(io, POST) {
                io.note(note::POST_AFTER, post);
            }
            if let Ok(cstatus) = read(io, CSTATUS) {
                io.note(note::CSTATUS_AFTER, cstatus);
            }
            Err(run_error(error))
        }
    }
}

#[inline(never)]
fn post_inner<I: Io, L: Latch>(
    io: &mut I,
    rom: Option<&mut [u8]>,
    latch: &mut L,
) -> Result<Outcome, Refusal> {
    let (class, shadow) = classify(io, latch.attempted())?;
    if class == Class::Warm {
        io.note(note::CLASS, Class::Warm as u32);
        return Ok(Outcome::Warm);
    }
    io.note(note::CLASS, Class::Cold as u32);
    let refused = |reason| refuse(Class::Refused, reason);
    let rom = rom.ok_or(refused(why(reason::NO_BUFFER, 0)))?;
    // HWCFG was matched against POWER_ON in `classify`.
    let limits = Limits::from_hwcfg(HWCFG_POWER_ON);
    let extent = acquire_prom(io, rom, shadow, limits).map_err(refused)?;
    io.note(note::ROM_BYTES, extent as u32);
    if !latch.claim() {
        return Err(refuse(Class::Spent, why(reason::SPENT, 3)));
    }
    let result = run_and_check(io, rom, limits);
    latch.finish(result.is_ok());
    result.map_err(|reason| Refusal {
        class: Class::Refused,
        reason,
        wrote_pmu: true,
    })
}

/// Cold POST if, and only if, the card is cold and everything checks out. `rom` is a
/// caller-owned buffer of up to [`PROM_BYTES`] (only needed for a cold card; `None` makes a
/// cold card refuse). Writes notes for every decision.
pub fn post_if_cold<I: Io, L: Latch>(
    io: &mut I,
    rom: Option<&mut [u8]>,
    latch: &mut L,
) -> Result<Outcome, Refusal> {
    let result = post_inner(io, rom, latch);
    match result {
        Ok(Outcome::Warm) => io.note(note::OUTCOME, 1),
        Ok(Outcome::Posted { .. }) => io.note(note::OUTCOME, 0),
        Err(refusal) => {
            if refusal.class == Class::Spent || refusal.class == Class::Refused {
                // A cold class note may already be out; the final class wins.
                io.note(note::CLASS, refusal.class as u32);
            }
            io.note(note::REASON, refusal.reason);
            io.note(note::OUTCOME, 0x8000_0000 | refusal.code());
        }
    }
    result
}

#[cfg(test)]
#[path = "gp100_cold_post_tests.rs"]
mod tests;
