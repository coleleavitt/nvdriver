//! Pure GP100 cold DEVINIT/PRE_OS sequencer over an injected transport.
//!
//! Source contract: Linux v6.8 `nvkm/subdev/devinit/gm200.c`:
//! `pmu_code` (lines 32-50 in our nouveau clone), `pmu_data` (52-62), `pmu_args` (64-71),
//! `pmu_exec` (73-80), `pmu_load` (82-112), and
//! `gm200_devinit_post`/`gm200_devinit_preos` (114-176).
//! Parsing follows Linux v6.8 `nvkm/subdev/bios/pmu.c` `nvbios_pmuRm`.
//!
//! Imported from upstream PR 453 (Selten23). Changes for the GP100 runtime's cold POST:
//! * `validate` also bound-checks every IMEM/DMEM destination against the PMU's own
//!   HWCFG sizes (`Limits`, Nouveau `falcon/base.c` `nvkm_falcon_oneinit`), requires
//!   256-byte aligned IMEM images (so the IMEMT tag sequence is exactly `pmu_code`'s), and
//!   predicts the two `pmu_args` destinations from the ROM's own DEVINIT data image;
//! * `run_plan` checks the live `pmu_args` reads against that prediction before the
//!   PMU is started, and returns the DEVINIT wait in milliseconds.
//!
//! This module supplies no MMIO, DMA or timer itself.

use super::gp100_vbios_devinit::{self, LoadPlan, PmuApplication, Region};

const DEVINIT_TYPE: u8 = 0x04;
const PRE_OS_TYPE: u8 = 0x01;
const PMU_TARGET: u8 = 0x01;
pub const DEVINIT_REQUEST: u32 = 0x0000_5000;
pub const DEVINIT_DONE: u32 = 0x0000_2000;
pub const NOUVEAU_TIMEOUT_MS: u32 = 2_000;
/// `pmu_args` offsets: tables destination at +0x08, scripts destination at +0x10.
const ARG_TABLES: u32 = 0x08;
const ARG_SCRIPTS: u32 = 0x10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostState {
    /// A trusted caller established that cold POST is required.
    Required,
    /// Any other state is outside this deliberately cold-only executor.
    NotRequiredOrUnknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Validate,
    DevinitReset,
    DevinitLoad,
    DevinitArguments,
    DevinitExecute,
    DevinitWait,
    PreOsReset,
    PreOsLoad,
    PreOsExecute,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    WrongApplication,
    UnalignedRegion,
    EmptyRegion,
    DestinationOverflow,
    ArgumentOutsideData,
    /// An IMEM image does not start on, or (boot) does not fill, a 256-byte block.
    ImemUnaligned,
    /// An IMEM destination plus its 256-byte padded size passes the HWCFG IMEM size.
    OutsideImem,
    /// A DMEM destination plus its size passes the HWCFG DMEM size.
    OutsideDmem,
    /// The `pmu_args` pointer chain does not resolve inside the DEVINIT data image.
    ArgumentPointer,
    /// An application entry point lies outside the IMEM extent its images are loaded into.
    EntryOutsideImem,
    /// The DEVINIT data image, init tables and boot scripts overlap in DMEM.
    OverlappingDestinations,
}

impl PlanError {
    /// Stable number for bring-up notes (1-based, declaration order).
    pub const fn code(self) -> u32 {
        self as u32 + 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError<E> {
    Prom(gp100_vbios_devinit::Error),
    WrongPost,
    BadPlan(PlanError),
    Transport {
        phase: Phase,
        error: E,
    },
    Timeout {
        phase: Phase,
        polls: u32,
    },
    /// A live `pmu_args` read disagreed with the destination predicted from the ROM.
    /// Raised before `CPUCTL = 2`; the PMU stays halted.
    ArgumentMismatch {
        field: u32,
        expected: u32,
        actual: u32,
    },
}

/// PMU IMEM/DMEM sizes in bytes. Nouveau `nvkm_falcon_oneinit` (`falcon/base.c:273-275`):
/// `code.limit = (HWCFG & 0x1ff) << 8`, `data.limit = (HWCFG & 0x3fe00) >> 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub imem_bytes: u32,
    pub dmem_bytes: u32,
}

impl Limits {
    pub const fn from_hwcfg(hwcfg: u32) -> Self {
        Self {
            imem_bytes: (hwcfg & 0x1ff) << 8,
            dmem_bytes: (hwcfg & 0x3fe00) >> 1,
        }
    }
}

/// DMEM destinations of the init tables and boot scripts, read from the ROM's DEVINIT data
/// image exactly as `pmu_args` will read them from DMEM after the data upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub tables: u32,
    pub scripts: u32,
}

/// Semantic Falcon operations required by the Nouveau v6.8 GM200 path.
pub trait Transport {
    type Error;

    fn phase(&mut self, phase: Phase);
    fn reset_pmu(&mut self) -> Result<(), Self::Error>;
    fn write_imem_word(
        &mut self,
        destination: u32,
        word: u32,
        secure: bool,
    ) -> Result<(), Self::Error>;
    fn write_dmem_word(&mut self, destination: u32, word: u32) -> Result<(), Self::Error>;
    fn read_dmem_word(&mut self, address: u32) -> Result<u32, Self::Error>;
    fn write_devinit_status(&mut self, value: u32) -> Result<(), Self::Error>;
    fn read_devinit_status(&mut self) -> Result<u32, Self::Error>;
    fn execute(&mut self, entry: u32) -> Result<(), Self::Error>;
    fn wait_one_ms(&mut self) -> Result<(), Self::Error>;
}

fn validate_region(region: Region<'_>) -> Result<(), PlanError> {
    if region.bytes.is_empty() {
        return Err(PlanError::EmptyRegion);
    }
    if region.bytes.len() & 3 != 0 || region.logical & 3 != 0 || region.physical & 3 != 0 {
        return Err(PlanError::UnalignedRegion);
    }
    Ok(())
}

fn padded_256(len: usize) -> Result<u32, PlanError> {
    let padded = len
        .checked_add(0xff)
        .ok_or(PlanError::DestinationOverflow)?
        & !0xff;
    u32::try_from(padded).map_err(|_| PlanError::DestinationOverflow)
}

fn validate_app(app: PmuApplication<'_>, expected: u8, limits: Limits) -> Result<(), PlanError> {
    if app.app_type != expected || app.target != PMU_TARGET {
        return Err(PlanError::WrongApplication);
    }
    validate_region(app.boot)?;
    validate_region(app.code)?;
    validate_region(app.data)?;
    for (destination, len) in [
        (app.boot_destination, app.boot.bytes.len()),
        (app.code_destination, app.code.bytes.len()),
        (app.data_destination, app.data.bytes.len()),
    ] {
        if destination & 3 != 0 || destination.checked_add(len as u32).is_none() {
            return Err(PlanError::DestinationOverflow);
        }
    }
    // `pmu_code` writes IMEMT at every 256 bytes counted from the image start and pads the
    // image to 256 bytes. Requiring block-aligned images (and a boot image that fills whole
    // blocks, so the code image that follows it is aligned too) makes that tag sequence and
    // the padding exactly the ones the backend produces, with no overlap between boot and code.
    if app.boot_destination & 0xff != 0
        || app.boot.bytes.len() & 0xff != 0
        || app.code_destination & 0xff != 0
    {
        return Err(PlanError::ImemUnaligned);
    }
    let mut imem_start = u32::MAX;
    let mut imem_end = 0u32;
    for (destination, len) in [
        (app.boot_destination, app.boot.bytes.len()),
        (app.code_destination, app.code.bytes.len()),
    ] {
        let end = destination
            .checked_add(padded_256(len)?)
            .ok_or(PlanError::DestinationOverflow)?;
        if end > limits.imem_bytes {
            return Err(PlanError::OutsideImem);
        }
        imem_start = imem_start.min(destination);
        imem_end = imem_end.max(end);
    }
    // `pmu_exec` writes `entry` to BOOTVEC and starts the Falcon: it must point into the
    // image just loaded, not past it (and so not past the IMEM limit either).
    if app.entry < imem_start || app.entry >= imem_end {
        return Err(PlanError::EntryOutsideImem);
    }
    let data_end = app
        .data_destination
        .checked_add(app.data.bytes.len() as u32)
        .ok_or(PlanError::DestinationOverflow)?;
    if data_end > limits.dmem_bytes {
        return Err(PlanError::OutsideDmem);
    }
    let args_end = app
        .args
        .checked_add(12)
        .ok_or(PlanError::DestinationOverflow)?;
    if app.args < app.data_destination || args_end > data_end || app.args & 3 != 0 {
        return Err(PlanError::ArgumentOutsideData);
    }
    Ok(())
}

/// The DMEM word at `address` as the data upload leaves it, if `address` lies inside the
/// uploaded data image.
fn data_word(app: PmuApplication<'_>, address: u32) -> Result<u32, PlanError> {
    let offset = address
        .checked_sub(app.data_destination)
        .ok_or(PlanError::ArgumentPointer)? as usize;
    let end = offset.checked_add(4).ok_or(PlanError::ArgumentPointer)?;
    if address & 3 != 0 || end > app.data.bytes.len() {
        return Err(PlanError::ArgumentPointer);
    }
    Ok(word(app.data.bytes, offset))
}

fn validate_dmem_target(destination: u32, len: usize, limits: Limits) -> Result<(), PlanError> {
    let end = destination
        .checked_add(u32::try_from(len).map_err(|_| PlanError::DestinationOverflow)?)
        .ok_or(PlanError::DestinationOverflow)?;
    if destination & 3 != 0 {
        return Err(PlanError::UnalignedRegion);
    }
    if end > limits.dmem_bytes {
        return Err(PlanError::OutsideDmem);
    }
    Ok(())
}

/// Every check that can be made from the ROM alone, before the first device write.
pub fn validate(plan: &LoadPlan<'_>, limits: Limits) -> Result<Prepared, PlanError> {
    validate_app(plan.devinit, DEVINIT_TYPE, limits)?;
    validate_app(plan.pre_os, PRE_OS_TYPE, limits)?;
    validate_upload(plan.tables, plan.tables_upload)?;
    validate_upload(plan.scripts, plan.scripts_upload)?;
    // `pmu_args(args + 8, field)`: p = DMEM[args + 8]; destination = DMEM[p + field].
    // At that point DMEM holds only the freshly uploaded data image (the rest was scrubbed),
    // so both words must come from that image.
    let base = data_word(plan.devinit, plan.devinit.args + 8)?;
    let at = |field: u32| base.checked_add(field).ok_or(PlanError::ArgumentPointer);
    let tables = data_word(plan.devinit, at(ARG_TABLES)?)?;
    let scripts = data_word(plan.devinit, at(ARG_SCRIPTS)?)?;
    validate_dmem_target(tables, plan.tables_upload.bytes.len(), limits)?;
    validate_dmem_target(scripts, plan.scripts_upload.bytes.len(), limits)?;
    // Both uploads go to DMEM before the script starts: overlapping spans would let the
    // second upload overwrite the first.
    let end = |destination: u32, len: usize| -> Result<u32, PlanError> {
        let len = u32::try_from(len).map_err(|_| PlanError::DestinationOverflow)?;
        destination
            .checked_add(len)
            .ok_or(PlanError::DestinationOverflow)
    };
    let tables_end = end(tables, plan.tables_upload.bytes.len())?;
    let scripts_end = end(scripts, plan.scripts_upload.bytes.len())?;
    if tables < scripts_end && scripts < tables_end {
        return Err(PlanError::OverlappingDestinations);
    }
    // The tables and scripts are uploaded after the DEVINIT data image: landing on it would
    // overwrite the image `pmu_args` reads (and a tables destination inside it would only be
    // caught by the live argument read, after the reset).
    let data_start = plan.devinit.data_destination;
    let data_end = end(data_start, plan.devinit.data.bytes.len())?;
    for (start, stop) in [(tables, tables_end), (scripts, scripts_end)] {
        if start < data_end && data_start < stop {
            return Err(PlanError::OverlappingDestinations);
        }
    }
    Ok(Prepared { tables, scripts })
}

fn validate_upload(exact: Region<'_>, upload: Region<'_>) -> Result<(), PlanError> {
    let mut prefix_matches = upload.bytes.len() >= exact.bytes.len();
    let mut index = 0;
    while prefix_matches && index < exact.bytes.len() {
        prefix_matches = upload.bytes[index] == exact.bytes[index];
        index += 1;
    }
    if upload.bytes.is_empty()
        || upload.bytes.len() & 3 != 0
        || upload.logical != exact.logical
        || upload.physical != exact.physical
        || upload.bytes.len() != (exact.bytes.len() + 3) & !3
        || !prefix_matches
    {
        return Err(PlanError::DestinationOverflow);
    }
    Ok(())
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    let mut value = 0u32;
    let mut byte = 0;
    while byte < 4 {
        if let Some(current) = bytes.get(offset + byte) {
            value |= u32::from(*current) << (byte * 8);
        }
        byte += 1;
    }
    value
}

#[inline(never)]
fn load_imem<T: Transport>(
    transport: &mut T,
    phase: Phase,
    destination: u32,
    bytes: &[u8],
    secure: bool,
) -> Result<(), RunError<T::Error>> {
    // `pmu_code` pads each image to the next 0x100-byte port boundary.
    let padded = bytes
        .len()
        .checked_add(0xff)
        .map(|v| v & !0xff)
        .ok_or(RunError::BadPlan(PlanError::DestinationOverflow))?;
    for offset in (0..padded).step_by(4) {
        let address = destination
            .checked_add(offset as u32)
            .ok_or(RunError::BadPlan(PlanError::DestinationOverflow))?;
        transport
            .write_imem_word(address, word(bytes, offset), secure)
            .map_err(|error| RunError::Transport { phase, error })?;
    }
    Ok(())
}

#[inline(never)]
fn load_dmem<T: Transport>(
    transport: &mut T,
    phase: Phase,
    destination: u32,
    bytes: &[u8],
) -> Result<(), RunError<T::Error>> {
    for offset in (0..bytes.len()).step_by(4) {
        let address = destination
            .checked_add(offset as u32)
            .ok_or(RunError::BadPlan(PlanError::DestinationOverflow))?;
        transport
            .write_dmem_word(address, word(bytes, offset))
            .map_err(|error| RunError::Transport { phase, error })?;
    }
    Ok(())
}

#[inline(never)]
fn load_app<T: Transport>(
    transport: &mut T,
    phase: Phase,
    app: PmuApplication<'_>,
) -> Result<(), RunError<T::Error>> {
    load_imem(
        transport,
        phase,
        app.boot_destination,
        app.boot.bytes,
        false,
    )?;
    load_imem(transport, phase, app.code_destination, app.code.bytes, true)?;
    load_dmem(transport, phase, app.data_destination, app.data.bytes)
}

fn argument_destination<T: Transport>(
    transport: &mut T,
    app: PmuApplication<'_>,
    field: u32,
    expected: u32,
) -> Result<u32, RunError<T::Error>> {
    let phase = Phase::DevinitArguments;
    let base = transport
        .read_dmem_word(app.args + 8)
        .map_err(|error| RunError::Transport { phase, error })?;
    let address = base
        .checked_add(field)
        .ok_or(RunError::BadPlan(PlanError::DestinationOverflow))?;
    let destination = transport
        .read_dmem_word(address)
        .map_err(|error| RunError::Transport { phase, error })?;
    if destination != expected {
        return Err(RunError::ArgumentMismatch {
            field,
            expected,
            actual: destination,
        });
    }
    Ok(destination)
}

/// DEVINIT part of `gm200_devinit_post`. Returns the number of 1 ms waits before MAILBOX0
/// bit 13 was seen. After `execute` nothing here resets the PMU, on any path.
#[inline(never)]
fn run_devinit<T: Transport>(
    transport: &mut T,
    plan: &LoadPlan<'_>,
    prepared: Prepared,
) -> Result<u32, RunError<T::Error>> {
    transport.phase(Phase::DevinitReset);
    transport.reset_pmu().map_err(|error| RunError::Transport {
        phase: Phase::DevinitReset,
        error,
    })?;
    transport.phase(Phase::DevinitLoad);
    load_app(transport, Phase::DevinitLoad, plan.devinit)?;

    transport.phase(Phase::DevinitArguments);
    let tables = argument_destination(transport, plan.devinit, ARG_TABLES, prepared.tables)?;
    load_dmem(
        transport,
        Phase::DevinitArguments,
        tables,
        plan.tables_upload.bytes,
    )?;
    let scripts = argument_destination(transport, plan.devinit, ARG_SCRIPTS, prepared.scripts)?;
    load_dmem(
        transport,
        Phase::DevinitArguments,
        scripts,
        plan.scripts_upload.bytes,
    )?;

    transport.phase(Phase::DevinitExecute);
    transport
        .write_devinit_status(DEVINIT_REQUEST)
        .map_err(|error| RunError::Transport {
            phase: Phase::DevinitExecute,
            error,
        })?;
    transport
        .execute(plan.devinit.entry)
        .map_err(|error| RunError::Transport {
            phase: Phase::DevinitExecute,
            error,
        })?;

    transport.phase(Phase::DevinitWait);
    let mut polls = 0;
    loop {
        polls += 1;
        let status = transport
            .read_devinit_status()
            .map_err(|error| RunError::Transport {
                phase: Phase::DevinitWait,
                error,
            })?;
        if status & DEVINIT_DONE != 0 {
            break;
        }
        if polls > NOUVEAU_TIMEOUT_MS {
            return Err(RunError::Timeout {
                phase: Phase::DevinitWait,
                polls,
            });
        }
        transport
            .wait_one_ms()
            .map_err(|error| RunError::Transport {
                phase: Phase::DevinitWait,
                error,
            })?;
    }

    Ok(polls - 1)
}

/// `gm200_devinit_preos`: reset, upload and start PRE_OS; no wait (Nouveau parity).
#[inline(never)]
fn run_pre_os<T: Transport>(
    transport: &mut T,
    plan: &LoadPlan<'_>,
) -> Result<(), RunError<T::Error>> {
    transport.phase(Phase::PreOsReset);
    transport.reset_pmu().map_err(|error| RunError::Transport {
        phase: Phase::PreOsReset,
        error,
    })?;
    transport.phase(Phase::PreOsLoad);
    load_app(transport, Phase::PreOsLoad, plan.pre_os)?;
    transport.phase(Phase::PreOsExecute);
    transport
        .execute(plan.pre_os.entry)
        .map_err(|error| RunError::Transport {
            phase: Phase::PreOsExecute,
            error,
        })?;
    transport.phase(Phase::Complete);
    Ok(())
}

/// Run an already parsed and validated plan (see `validate`). Returns the DEVINIT wait in ms.
#[inline(never)]
pub fn run_plan<T: Transport>(
    plan: &LoadPlan<'_>,
    prepared: Prepared,
    transport: &mut T,
) -> Result<u32, RunError<T::Error>> {
    let waited = run_devinit(transport, plan, prepared)?;
    run_pre_os(transport, plan)?;
    Ok(waited)
}

/// Parse, validate and run in one call (used by the unit tests).
#[inline(never)]
pub fn run<T: Transport>(
    rom: &[u8],
    post: PostState,
    limits: Limits,
    transport: &mut T,
) -> Result<u32, RunError<T::Error>> {
    transport.phase(Phase::Validate);
    if post != PostState::Required {
        return Err(RunError::WrongPost);
    }
    let mut plan = gp100_vbios_devinit::empty_plan(rom);
    gp100_vbios_devinit::parse_into(rom, &mut plan).map_err(RunError::Prom)?;
    let prepared = validate(&plan, limits).map_err(RunError::BadPlan)?;
    run_plan(&plan, prepared, transport)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    const LIMITS: Limits = Limits::from_hwcfg(0x400d_40c0);

    #[derive(Default)]
    struct Mock {
        phases: Vec<Phase>,
        resets: u32,
        executions: Vec<u32>,
        status_writes: Vec<u32>,
        status_reads: u32,
        waits: u32,
        done_after: Option<u32>,
        imem: Vec<(u32, u32, bool)>,
        dmem: Vec<(u32, u32)>,
        dmem_override: Option<(u32, u32)>,
    }

    impl Transport for Mock {
        type Error = ();
        fn phase(&mut self, phase: Phase) {
            self.phases.push(phase);
        }
        fn reset_pmu(&mut self) -> Result<(), ()> {
            self.resets += 1;
            // Nouveau's reset scrubs IMEM/DMEM.
            self.dmem.clear();
            Ok(())
        }
        fn write_imem_word(&mut self, at: u32, value: u32, secure: bool) -> Result<(), ()> {
            self.imem.push((at, value, secure));
            Ok(())
        }
        fn write_dmem_word(&mut self, at: u32, value: u32) -> Result<(), ()> {
            if let Some(slot) = self.dmem.iter_mut().find(|slot| slot.0 == at) {
                slot.1 = value;
            } else {
                self.dmem.push((at, value));
            }
            Ok(())
        }
        fn read_dmem_word(&mut self, at: u32) -> Result<u32, ()> {
            if let Some((address, value)) = self.dmem_override {
                if address == at {
                    return Ok(value);
                }
            }
            Ok(self
                .dmem
                .iter()
                .find(|slot| slot.0 == at)
                .map(|slot| slot.1)
                .unwrap_or(0))
        }
        fn write_devinit_status(&mut self, value: u32) -> Result<(), ()> {
            self.status_writes.push(value);
            Ok(())
        }
        fn read_devinit_status(&mut self) -> Result<u32, ()> {
            self.status_reads += 1;
            Ok(if self.done_after.is_some_and(|n| self.status_reads >= n) {
                DEVINIT_DONE
            } else {
                0
            })
        }
        fn execute(&mut self, entry: u32) -> Result<(), ()> {
            self.executions.push(entry);
            Ok(())
        }
        fn wait_one_ms(&mut self) -> Result<(), ()> {
            self.waits += 1;
            Ok(())
        }
    }

    fn p16(b: &mut [u8], a: usize, v: u16) {
        b[a..a + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn p32(b: &mut [u8], a: usize, v: u32) {
        b[a..a + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Physical offset of the DEVINIT descriptor in `fixture()` (logical 0x780 + EFI 0x200).
    const DEVINIT_DESC: usize = 0x980;
    /// Physical offset of the DEVINIT data image (descriptor + 0x30 + data offset 0x200).
    const DEVINIT_DATA: usize = DEVINIT_DESC + 0x30 + 0x200;

    /// Synthetic PROM: legacy image 0x400, EFI image 0x200, PRE_OS (type 1) at logical 0x480,
    /// DEVINIT (type 4) at logical 0x780, each with a 0x100-byte boot image at IMEM 0, a
    /// 0x100-byte secure code image at IMEM 0x100 and a 0x80-byte data image at DMEM 0.
    /// DEVINIT args at DMEM 0x4c; DMEM[0x54] = 0x40, DMEM[0x48] = 0x400 (tables),
    /// DMEM[0x50] = 0x500 (scripts). Tables 6 bytes, scripts 8 bytes.
    fn fixture() -> [u8; 0x2000] {
        let mut b = [0u8; 0x2000];
        for (at, len, kind, last) in [(0, 0x400, 0, false), (0x400, 0x200, 3, true)] {
            b[at..at + 2].copy_from_slice(b"\x55\xaa");
            p16(&mut b, at + 0x18, 0x40);
            b[at + 0x40..at + 0x44].copy_from_slice(b"PCIR");
            p16(&mut b, at + 0x44, 0x10de);
            p16(&mut b, at + 0x46, 0x15f8);
            p16(&mut b, at + 0x4a, 0x16);
            p16(&mut b, at + 0x50, (len / 512) as u16);
            b[at + 0x54] = kind;
            b[at + 0x55] = if last { 0x80 } else { 0 };
        }
        let bit = 0x100;
        b[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        b[bit + 8..bit + 11].copy_from_slice(&[12, 6, 2]);
        b[bit + 12..bit + 14].copy_from_slice(b"p\x02");
        p16(&mut b, bit + 14, 4);
        p16(&mut b, bit + 16, 0x180);
        b[bit + 18..bit + 20].copy_from_slice(b"I\x01");
        p16(&mut b, bit + 20, 0x1c);
        p16(&mut b, bit + 22, 0x1a0);
        p32(&mut b, 0x180, 0x400);
        p16(&mut b, 0x1b4, 0x1000);
        p16(&mut b, 0x1b6, 6);
        p16(&mut b, 0x1b8, 0x1008);
        p16(&mut b, 0x1ba, 8);
        b[0x600..0x604].copy_from_slice(&[1, 4, 6, 2]);
        for (entry, typ, logical, fill) in [
            (0x604usize, 1u8, 0x480u32, 0x11u8),
            (0x60ausize, 4u8, 0x780u32, 0x22u8),
        ] {
            b[entry] = typ;
            b[entry + 1] = 1;
            p32(&mut b, entry + 2, logical);
            let p = logical as usize + 0x200;
            p32(&mut b, p, 0x280);
            p32(&mut b, p + 8, 0x10);
            p32(&mut b, p + 0xc, 0x4c);
            p32(&mut b, p + 0x10, 0);
            p32(&mut b, p + 0x18, 0);
            p32(&mut b, p + 0x1c, 0x100);
            p32(&mut b, p + 0x20, 0x100);
            p32(&mut b, p + 0x24, 0x200);
            p32(&mut b, p + 0x28, 0);
            p32(&mut b, p + 0x2c, 0x80);
            b[p + 0x30..p + 0x30 + 0x280].fill(fill);
            // Argument pointer chain inside the data image.
            let data = p + 0x30 + 0x200;
            p32(&mut b, data + 0x54, 0x40);
            p32(&mut b, data + 0x48, 0x400);
            p32(&mut b, data + 0x50, 0x500);
        }
        b[0x1200..0x1206].copy_from_slice(b"TABLE1");
        b[0x1208..0x1210].copy_from_slice(b"SCRIPT12");
        b
    }

    fn dmem_at(t: &Mock, at: u32) -> Option<u32> {
        t.dmem.iter().find(|slot| slot.0 == at).map(|slot| slot.1)
    }

    #[test]
    fn measured_hwcfg_gives_48k_imem_and_40k_dmem() {
        assert_eq!(
            LIMITS,
            Limits {
                imem_bytes: 0xc000,
                dmem_bytes: 0xa000
            }
        );
    }

    #[test]
    fn executes_nouveau_order_with_bounded_test_transport() {
        let rom = fixture();
        let mut t = Mock {
            done_after: Some(3),
            ..Mock::default()
        };
        assert_eq!(run(&rom, PostState::Required, LIMITS, &mut t), Ok(2));
        assert_eq!(t.resets, 2);
        assert_eq!(t.executions, [0x10, 0x10]);
        assert_eq!(t.status_writes, [DEVINIT_REQUEST]);
        assert_eq!(t.status_reads, 3);
        assert_eq!(t.waits, 2);
        assert_eq!(
            t.phases,
            [
                Phase::Validate,
                Phase::DevinitReset,
                Phase::DevinitLoad,
                Phase::DevinitArguments,
                Phase::DevinitExecute,
                Phase::DevinitWait,
                Phase::PreOsReset,
                Phase::PreOsLoad,
                Phase::PreOsExecute,
                Phase::Complete
            ]
        );
    }

    #[test]
    fn uploads_boot_code_data_tables_and_scripts_to_nouveau_destinations() {
        let rom = fixture();
        let mut t = Mock {
            done_after: Some(1),
            ..Mock::default()
        };
        let mut plan = gp100_vbios_devinit::empty_plan(&rom);
        gp100_vbios_devinit::parse_into(&rom, &mut plan).unwrap();
        let prepared = validate(&plan, LIMITS).unwrap();
        assert_eq!(
            prepared,
            Prepared {
                tables: 0x400,
                scripts: 0x500
            }
        );
        // Stop after DEVINIT so the DMEM model still holds the DEVINIT uploads.
        assert_eq!(run_devinit(&mut t, &plan, prepared), Ok(0));
        // Boot: IMEM 0..0x100 non-secure; code: 0x100..0x200 secure; no padding needed.
        assert_eq!(t.imem.len(), 0x80);
        assert!(t.imem[..0x40]
            .iter()
            .enumerate()
            .all(|(i, w)| *w == (i as u32 * 4, 0x2222_2222, false)));
        assert!(t.imem[0x40..]
            .iter()
            .enumerate()
            .all(|(i, w)| w.0 == 0x100 + i as u32 * 4 && w.2));
        // Data image at DMEM 0, as in the ROM.
        assert_eq!(dmem_at(&t, 0), Some(word(&rom, DEVINIT_DATA)));
        assert_eq!(dmem_at(&t, 0x54), Some(0x40));
        // Tables (6 bytes, DWORD-rounded) at 0x400, scripts at 0x500.
        assert_eq!(dmem_at(&t, 0x400), Some(u32::from_le_bytes(*b"TABL")));
        assert_eq!(
            dmem_at(&t, 0x404),
            Some(u32::from_le_bytes([b'E', b'1', 0, 0]))
        );
        assert_eq!(dmem_at(&t, 0x408), None);
        assert_eq!(dmem_at(&t, 0x500), Some(u32::from_le_bytes(*b"SCRI")));
        assert_eq!(dmem_at(&t, 0x504), Some(u32::from_le_bytes(*b"PT12")));
    }

    #[test]
    fn rejects_wrong_prom_before_reset() {
        let mut rom = fixture();
        rom[0x46] = 0xff;
        let mut t = Mock::default();
        assert!(matches!(
            run(&rom, PostState::Required, LIMITS, &mut t),
            Err(RunError::Prom(_))
        ));
        assert_eq!(t.resets, 0);
    }

    #[test]
    fn timeout_stops_before_pre_os_without_a_second_reset() {
        let rom = fixture();
        let mut t = Mock::default();
        assert_eq!(
            run(&rom, PostState::Required, LIMITS, &mut t),
            Err(RunError::Timeout {
                phase: Phase::DevinitWait,
                polls: 2001
            })
        );
        assert_eq!(t.resets, 1);
        assert_eq!(t.waits, 2000);
        assert_eq!(t.executions, [0x10]);
    }

    #[test]
    fn rejects_unverified_post_before_parse_or_transport() {
        let mut t = Mock::default();
        assert_eq!(
            run(&[], PostState::NotRequiredOrUnknown, LIMITS, &mut t),
            Err(RunError::WrongPost)
        );
        assert_eq!(t.phases, [Phase::Validate]);
        assert_eq!(t.resets, 0);
    }

    fn rejected(rom: &[u8], limits: Limits) -> RunError<()> {
        let mut t = Mock::default();
        let error = run(rom, PostState::Required, limits, &mut t).unwrap_err();
        assert_eq!(t.resets, 0, "no device work before the plan is accepted");
        assert!(t.imem.is_empty() && t.dmem.is_empty());
        error
    }

    #[test]
    fn rejects_images_outside_the_pmu_hwcfg_sizes() {
        let rom = fixture();
        // 0x100 bytes of IMEM cannot hold boot + code (0x200).
        let small_imem = Limits {
            imem_bytes: 0x100,
            dmem_bytes: 0xa000,
        };
        assert_eq!(
            rejected(&rom, small_imem),
            RunError::BadPlan(PlanError::OutsideImem)
        );
        // IMEM fine; DMEM of 0x40 bytes cannot hold the 0x80-byte data image.
        let tiny_dmem = Limits {
            imem_bytes: 0xc000,
            dmem_bytes: 0x40,
        };
        assert_eq!(
            rejected(&rom, tiny_dmem),
            RunError::BadPlan(PlanError::OutsideDmem)
        );
        // Data fits in 0x100, the tables destination 0x400 does not.
        let small_dmem = Limits {
            imem_bytes: 0xc000,
            dmem_bytes: 0x100,
        };
        assert_eq!(
            rejected(&rom, small_dmem),
            RunError::BadPlan(PlanError::OutsideDmem)
        );
    }

    #[test]
    fn rejects_boot_image_that_does_not_fill_whole_imem_blocks() {
        let mut rom = fixture();
        // DEVINIT boot_end 0x80: code would start mid-block.
        p32(&mut rom, DEVINIT_DESC + 0x1c, 0x80);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::ImemUnaligned)
        );
    }

    #[test]
    fn rejects_argument_pointer_outside_the_data_image() {
        let mut rom = fixture();
        p32(&mut rom, DEVINIT_DATA + 0x54, 0x1000);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::ArgumentPointer)
        );
    }

    #[test]
    fn rejects_tables_destination_past_dmem() {
        let mut rom = fixture();
        // Tables (8 rounded bytes) at 0x9ffc would end at 0xa004 > 0xa000.
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x9ffc);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OutsideDmem)
        );
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x402);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::UnalignedRegion)
        );
    }

    #[test]
    fn rejects_entry_points_outside_the_loaded_imem() {
        // Both DEVINIT and PRE_OS entries are checked before any reset.
        for (desc, name) in [(DEVINIT_DESC, "devinit"), (0x480 + 0x200, "pre_os")] {
            let mut rom = fixture();
            p32(&mut rom, desc + 8, 0xc000);
            assert_eq!(
                rejected(&rom, LIMITS),
                RunError::BadPlan(PlanError::EntryOutsideImem),
                "{name}: entry at the IMEM limit"
            );
            p32(&mut rom, desc + 8, 0x200);
            assert_eq!(
                rejected(&rom, LIMITS),
                RunError::BadPlan(PlanError::EntryOutsideImem),
                "{name}: entry right after the loaded images"
            );
            // The entry at the start of the image stays accepted.
            p32(&mut rom, desc + 8, 0);
            let mut plan = gp100_vbios_devinit::empty_plan(&rom);
            gp100_vbios_devinit::parse_into(&rom, &mut plan).unwrap();
            assert!(
                validate(&plan, LIMITS).is_ok(),
                "{name}: entry at the image start"
            );
        }
    }

    #[test]
    fn rejects_overlapping_tables_and_scripts_destinations() {
        let mut rom = fixture();
        // Scripts moved from 0x500 to 0x400: same span as the tables.
        p32(&mut rom, DEVINIT_DATA + 0x50, 0x400);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OverlappingDestinations)
        );
        // Scripts start inside the tables' DWORD-rounded span (0x400..0x408).
        p32(&mut rom, DEVINIT_DATA + 0x50, 0x404);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OverlappingDestinations)
        );
        // Tables moved into the scripts' span (scripts at 0x500..0x508).
        p32(&mut rom, DEVINIT_DATA + 0x50, 0x500);
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x504);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OverlappingDestinations)
        );
        // Tables inside the DEVINIT data image (DMEM 0..0x80): refused before any reset,
        // not left to the live argument read.
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x50);
        p32(&mut rom, DEVINIT_DATA + 0x50, 0x500);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OverlappingDestinations)
        );
        // Scripts at DMEM 0 would overwrite the first data-image words.
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x400);
        p32(&mut rom, DEVINIT_DATA + 0x50, 0);
        assert_eq!(
            rejected(&rom, LIMITS),
            RunError::BadPlan(PlanError::OverlappingDestinations)
        );
        // Adjacent, non-overlapping spans remain accepted.
        p32(&mut rom, DEVINIT_DATA + 0x48, 0x500);
        p32(&mut rom, DEVINIT_DATA + 0x50, 0x508);
        let mut t = Mock {
            done_after: Some(1),
            ..Mock::default()
        };
        assert_eq!(
            run(&rom, PostState::Required, LIMITS, &mut t),
            Ok(0),
            "back-to-back destinations are valid"
        );
    }

    #[test]
    fn live_argument_mismatch_stops_before_the_pmu_is_started() {
        let rom = fixture();
        let mut t = Mock {
            dmem_override: Some((0x48, 0x600)),
            done_after: Some(1),
            ..Mock::default()
        };
        assert_eq!(
            run(&rom, PostState::Required, LIMITS, &mut t),
            Err(RunError::ArgumentMismatch {
                field: 0x08,
                expected: 0x400,
                actual: 0x600
            })
        );
        assert_eq!(t.resets, 1);
        assert!(t.executions.is_empty());
        assert!(t.status_writes.is_empty());
    }
}
