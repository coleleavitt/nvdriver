#![allow(dead_code, unused_variables)]
use nv_rs_abi::NvStatus;
use nv_rs_core::dma::{BackendError, Backing, DeviceMapping};
use nv_rs_core::gpu::{
    acr_inputs as inputs, acr_load::{self, DescriptorRequest}, acr_unload, acr_wpr_region,
    clock_gating, clock_gating_providers as providers, firmware_pack::{self, Pack},
    firmware_unpack::Workspace, level_guard::{self, Reach, Release},
    nvdec_hs_inputs as constructed, nvdec_hs_run as flcn, pmu_unload, registers::RegisterIo,
};
use nv_rs_core::mmu::{engine_discovery::EngineRecord, placement};
use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr::NonNull};

#[derive(Default)]
struct Host {
    registers: HashMap<u32, u32>,
    /// CPUCTL once the PMU was started, and the register whose read fails.
    after_start: u32,
    fail_read: u32,
    /// MAILBOX0 and scratch 6 as the PreOS image leaves them, once the ACR unload is done.
    preos: Option<(u32, u32)>,
    rom_error: i32,
    suspending: bool,
    notes: HashMap<u32, u32>,
    mastering: bool,
    clock: u64,
    events: Vec<&'static str>,
}
const IMAGE_BUS: u32 = 0xabcd_0000;
thread_local!(static HOST: RefCell<Host> = RefCell::default());
fn host<T>(f: impl FnOnce(&mut Host) -> T) -> T {
    HOST.with_borrow_mut(f)
}

struct LockedGpuRegisters;
impl LockedGpuRegisters {
    fn pci_token(&self) -> *mut c_void { std::ptr::null_mut() }
    fn suspending(&self) -> bool { host(|host| host.suspending) }
}
impl RegisterIo for LockedGpuRegisters {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = host(|host| host.registers.get(&offset).copied().unwrap_or(0));
        match offset {
            _ if offset == host(|host| host.fail_read) => Err(NvStatus(0xffff)),
            // DMEMC is read back after each word. With DMEMD to fail: after the image address.
            0x10_a1c0 if host(|h| (h.fail_read, h.registers[&0x10_a1c4]) == (0x10_a1c4, IMAGE_BUS)) => Err(NvStatus(0xffff)),
            PCI_COMMAND => Ok(u32::from(host(|host| host.mastering)) << 2),
            // Region 1 reads as set.
            acr_wpr_region::INDEXED_REGISTER => {
                Ok([0x80000c0, 0x80000c1, 0x7fde802, 0x7fdf403, 4, 5][value as usize])
            }
            _ => Ok(value),
        }
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        let value = match offset {
            PMU_CPUCTL if value & flcn::CPUCTL_STARTCPU != 0 => host(|host| {
                assert!(host.preos.is_none() || host.registers[&PMU_MAILBOX0] & 0x300 == 0);
                host.after_start
            }),
            // The halt request is acknowledged at once.
            0x10_a0a4 => 0x200,
            _ => value,
        };
        host(|host| host.registers.insert(offset, value));
        Ok(())
    }
}
/// The PreOS image comes up late in the 200 ms that the driver waits; its start cleared both bits.
unsafe fn nv_rs_os_busy_us(_: u32) {
    host(|host| if let (Some(up), 0x20, 190_000_000..) = (host.preos, host.registers[&PMU_CPUCTL], host.clock) {
        host.registers.extend([(PMU_MAILBOX0, up.0), (SCRATCH6, up.1)]);
    });
}
unsafe fn nv_rs_pci_bus_master(_: *mut c_void, on: bool) -> i32 { host(|host| host.mastering = on); 0 }
mod clock {
    pub struct LinuxClock;
    impl LinuxClock {
        /// Every look at the clock is past a deadline set before it.
        pub fn monotonic_ns(&mut self) -> u64 { crate::host(|host| { host.clock += 1_000_000; host.clock }) }
        pub fn tick_resolution_ns(&self) -> u64 { 1 }
    }
}
struct Notes;
impl Notes {
    fn note(&self, code: u32, value: u32) { host(|host| host.notes.insert(code, value)); }
}
impl providers::Diagnostics for Notes {
    fn log(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
    fn assert_failed(&mut self, _: u32) -> Result<(), NvStatus> { Ok(()) }
    fn assert_status(&mut self, _: NvStatus, _: u32) -> Result<(), NvStatus> { Ok(()) }
}

/// A context with room for the image. `pmu`: it also holds a buffer of a PMU level.
/// Its end is logged: closed, closed by force, or kept.
struct LinuxDma { live: bool, pmu: bool, open: bool }
type Dma<T = ()> = Result<T, BackendError>;
impl LinuxDma {
    fn end(&mut self, event: &'static str) {
        self.open = false;
        host(|host| host.events.push(event));
    }
    fn close_in_place(&mut self) -> Dma {
        if self.live || self.pmu { Err(BackendError(-16)) } else { Ok(self.end("close")) }
    }
    unsafe fn force_close(&mut self) -> Dma<u32> { self.end("force"); Ok(1) }
    fn allocate(&mut self, bytes: u64, alignment: u64) -> Dma<Backing> {
        assert!(!std::mem::replace(&mut self.live, true));
        Ok(Backing { token: 1, cpu_token: 1, bytes, alignment, coherent: true })
    }
    fn map(&mut self, b: &Backing) -> Dma<DeviceMapping> {
        Ok(DeviceMapping { token: 1, address: IMAGE_BUS.into(), bytes: b.bytes })
    }
    fn sync_for_device(&mut self, _: &Backing, _: &DeviceMapping, _: u64, _: u64) -> Dma { Ok(()) }
    unsafe fn write_backing(&mut self, _: &Backing, _: u64, _: &[u8]) -> Dma { Ok(()) }
    fn unmap(&mut self, _: &Backing, _: &DeviceMapping) -> Dma { Ok(()) }
    fn release(&mut self, _: &Backing) -> Dma { self.live = false; Ok(host(|host| host.events.push("free"))) }
}
impl Drop for LinuxDma { fn drop(&mut self) { if self.open { self.end("keep") } } }
mod devinit_bringup {
    /// The staged image. Its end is logged: released, or kept by the drop.
    pub struct StagedPreos { pub descriptor: [u8; 0x54] }
    impl StagedPreos {
        pub fn read(_: &mut crate::LockedGpuRegisters) -> Result<Self, i32> {
            match crate::host(|host| { host.events.push("read"); host.rom_error }) {
                0 => Ok(Self { descriptor: [0x11; 0x54] }),
                error => Err(error),
            }
        }
        pub unsafe fn release(self) { std::mem::forget(self); crate::host(|host| host.events.push("release")) }
    }
    impl Drop for StagedPreos { fn drop(&mut self) { crate::host(|host| host.events.push("keep image")) } }
}
struct Placed;
struct Software { gpu_4de4: u16 }
struct Extra { gpu_90e: bool }
struct Storage { pointer: NonNull<c_void> }
struct Buffers { workspace: Storage, unload_scratch: Storage }
struct Prepared<'a> {
    pack: &'a Pack<'a>, buffers: &'a Buffers, sizes: (usize, usize, usize), software: Software, extra: Extra,
}

/* PRODUCTION */

/// The records the unload reads, stored unpacked with made-up bytes.
fn container() -> Vec<u8> {
    let (image, signatures) = (acr_unload::BUNDLE_IMAGE, acr_unload::BUNDLE_SIGNATURES);
    // The loader header: entry 1 and, in the fourth word, 0x100 bytes of code.
    let loader = vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
    let records = [
        (acr_unload::LOADER_HEADER, 0, 0, loader), (acr_unload::LOADER_CODE, 0, 0, vec![0; 0x100]),
        (1, image, 0x26, vec![0; 0x200]), (2, image, 0x1a, vec![0; 36]),
        (3, signatures, 0x3b, vec![0; 4]), (4, signatures, 0x3a, vec![0; 4]),
        (5, signatures, 0x39, vec![0; 16]), (6, signatures, 0x3d, vec![0; 16]),
    ];
    let mut out = vec![0; 48 + 64 * records.len()];
    out[..8].copy_from_slice(&firmware_pack::MAGIC);
    (out[8], out[12]) = (firmware_pack::VERSION as u8, records.len() as u8);
    for (index, (descriptor, bundle, tag, stored)) in records.into_iter().enumerate() {
        let size = stored.len() as u32;
        let words = [descriptor, bundle, tag, size, size, 0, out.len() as u32].map(u32::to_le_bytes);
        out[48 + 64 * index..][..28].copy_from_slice(words.as_flattened());
        out.extend(stored);
    }
    out
}

const NONE: u32 = u32::MAX;

/// Runs `unload_step` on a running PMU that accepts the halt request and
/// the reset, then `then`. `held`: the DMA context also holds a buffer of a PMU level.
fn unloaded<T>(
    host: Host, held: bool, byte_3aa: bool,
    then: impl FnOnce(&mut AcrIo<'_>, &mut Prepared<'_>, &mut acr_unload::Inputs, &mut acr_unload::PmuFalcon,
                      Result<NvStatus, acr_load::Error>, bool) -> T,
) -> T {
    let bytes = container();
    let pack = Pack::parse(&bytes).unwrap();
    let size = acr_unload::scratch_bytes(&pack).unwrap();
    // SAFETY: both hold only integers, bools and options of them; zero is valid for each.
    let (mut unload, words): (acr_unload::Inputs, _) = unsafe { std::mem::zeroed() };
    unload.acr = acr_unload::AcrBytes::GV100;
    (unload.gpu.byte_915, unload.mc_present) = (true, true);
    (unload.gpu_e00, unload.max_imem_words) = (1, 0x1_0000);
    let mut registers: HashMap<_, _> = [(PMU_CPUCTL, 0x20), (0x10_a108, 0x400e_0100), (0x10_a3c4, 0x77)].into();
    registers.extend(&host.registers);
    HOST.set(Host { registers, mastering: true, ..host });
    let (mut workspace, mut scratch) = (Box::new(Workspace::new()), vec![0u8; size]);
    let buffers = Buffers {
        workspace: Storage { pointer: NonNull::from(&mut *workspace).cast() },
        unload_scratch: Storage { pointer: NonNull::from(&mut scratch[..]).cast() },
    };
    let mut prepared = Prepared {
        pack: &pack, buffers: &buffers, sizes: (0, 0, size),
        software: Software { gpu_4de4: 0 }, extra: Extra { gpu_90e: false },
    };
    let mut io = AcrIo {
        registers: &mut LockedGpuRegisters, notes: Notes, default_us: 1, deadline_ns: 0,
        gpu_cac: 0x20, records: &[], words, record: Default::default(), gpu_e00: 1,
        check: inputs::GpuCheck { byte_915: true, word_69e4: 1, ..Default::default() }, service: 0,
        heap: placement::InternalHeap::empty(), placed: Placed, granted: Default::default(), flush_saved: None,
        dma: Some(LinuxDma { live: false, pmu: held, open: true }), image: None, flush: None, flush_address: None,
    };
    let mut falcon = acr_unload::PmuFalcon { byte_3aa, ..Default::default() };
    let (result, stopped) = unload_step(&mut io, &prepared, &unload, &mut falcon);
    then(&mut io, &mut prepared, &mut unload, &mut falcon, result, stopped)
}

#[test]
fn image_is_freed_only_unpublished_or_after_a_confirmed_stop() {
    let (freed, kept): (&[_], &[_]) = (&["free", "close"], &["keep"]);
    for (case, after_start, fail_read, status, expected) in [
        ("confirmed stop", 0x10, NONE, Some(0), freed),
        ("halt timeout", 0x20, NONE, Some(0x65), kept),
        ("PRI fault word", 0xbadf_1010, NONE, Some(0), kept),
        // The PMU halts; the status check (SEC2 MAILBOX0 on GV100) reports an error. The rule keeps.
        ("halted with an error", 0x10, NONE, Some(acr_load::GENERIC.0), kept),
        // MAILBOX0 is read before the reset, 0x10ae24 last before the descriptor transfer.
        ("error before the reset", 0x10, 0x10_a040, None, freed),
        ("error before the transfer", 0x10, 0x10_ae24, None, freed),
        ("error after the first word", 0x10, 0x10_a1c0, None, kept),
        ("error after the image address", 0x10, 0x10_a1c4, None, kept),
    ] {
        // Bus mastering as found. `held`: the context still holds a PMU buffer. `retained`: its mapping
        // was retained, after an unconfirmed stop or a failed unmap; else only its release failed.
        for (command, held, retained) in [
            (0, false, false), (0, true, true), (0, true, false),
            (PCI_BUS_MASTER, false, false), (PCI_BUS_MASTER, true, true), (PCI_BUS_MASTER, true, false),
        ] {
            let mailbox = u32::from(case == "halted with an error");
            let before = Host { registers: [(0x8_7040, mailbox)].into(), after_start, fail_read, ..Host::default() };
            let done = unloaded(before, held, true, |io, _, _, _, result, stopped| {
                assert_eq!(result.as_ref().ok().map(|status| status.0), status, "{case}: {result:?}");
                assert_eq!(stopped, case == "confirmed stop", "{case}");
                cleanup(io, command, retained, Preos::Off)
            });
            // The context is closed by force only with bus mastering off and nothing the PMU may use.
            let (events, notes): (&[_], _) = if expected == kept {
                (kept, (3, 5))
            } else if !held {
                (freed, (7, 0))
            } else if retained || command != 0 {
                (&["free", "keep"], (3, 4))
            } else {
                (&["free", "force"], (3, 0))
            };
            host(|host| {
                assert_eq!(host.events, events, "{case}, command {command}, held {held}, retained {retained}");
                let leaked = host.notes.get(&NOTE_LEAKED).copied().unwrap_or(0);
                assert_eq!((done, leaked, host.mastering), (notes.0, notes.1, command != 0));
            });
        }
    }
}

#[test]
fn preos_image_runs_the_fan_after_a_confirmed_stop_and_keeps_what_it_may_read() {
    let up: &[_] = &["free", "read", "release", "free", "close"];
    let kept: &[_] = &["free", "read", "keep image", "keep"];
    let untouched: &[_] = &["free", "free", "close"];
    const OK: (u32, u32) = (0x100, 0x1000);
    const HIGH: u16 = 0x100;
    // The note of the start, and what became of the image, the flush page and the context.
    for (case, preos, fail_read, rom_error, gpu_4de4, start, expected) in [
        ("up", OK, NONE, 0, 0, 0, up),
        ("up, both bits", (0x300, 0x2208_106d), NONE, 0, 0, 0, up),
        ("halted, not up", (0, 0x1000), NONE, 0, 0, 0, kept),
        ("only the state", (0, 0x1000), NONE, 0, 0, 0, kept),
        ("the state of a driver", (0x100, 0x2208_206d), NONE, 0, 0, 0, kept),
        ("fault word in the mailbox", (0xbadf_1100, 0x1000), NONE, 0, 0, 0, kept),
        ("fault word in the state", (0x100, 0xbadf_1100), NONE, 0, 0, 0, kept),
        ("unreadable state", OK, SCRATCH6, 0, 0, 0, kept),
        ("error after the first word", OK, 0x10_a1c0, 0, 0, NONE, kept),
        ("error before the transfer", OK, 0x10_ae24, 0, 0, NONE, up),
        ("no memory", OK, NONE, -12, 0, -12i32 as u32, &["free", "read", "free", "close"]),
        ("GPU+4de5", OK, NONE, 0, HIGH, PREOS_SKIPPED, untouched),
        ("GPU+90e", OK, NONE, 0, 0, PREOS_SKIPPED, untouched),
        ("suspend", OK, NONE, 0, 0, PREOS_SKIPPED, untouched),
        ("no flush page", OK, NONE, 0, 0, PREOS_SKIPPED, &["free", "close"]),
        ("GPU+915", OK, NONE, 0, 0, PREOS_SKIPPED, up),
        ("stop not confirmed", OK, NONE, 0, 0, NONE, untouched),
    ] {
        // The PMU as the ACR level leaves it alone, and as the unload of a PMU level leaves it.
        for (command, byte_3aa) in [(0, true), (0, false), (PCI_BUS_MASTER, true), (PCI_BUS_MASTER, false)] {
            let was = Host { registers: [(0x10_0c10, 7)].into(), after_start: 0x10, fail_read: NONE, ..<_>::default() };
            let done = unloaded(was, false, byte_3aa, |io, prepared, unload, falcon, _, stopped| {
                assert!(stopped, "{case}");
                if case != "no flush page" { setup_flush_page(io) }
                unload.gpu.byte_915 = case != "GPU+915";
                (prepared.software.gpu_4de4, prepared.extra.gpu_90e) = (gpu_4de4, case == "GPU+90e");
                let registers = host(|host| {
                    (host.preos, host.after_start) = (Some(preos), if case == "halted, not up" { 0x10 } else { 0x20 });
                    (host.fail_read, host.rom_error) = (fail_read, rom_error);
                    (host.clock, host.suspending) = (0, case == "suspend");
                    host.registers.insert(PMU_MAILBOX0, 0x300);
                    host.registers.clone()
                });
                let preos = hand_back_fan(io, prepared, unload, falcon, case != "stop not confirmed");
                host(|h| if start == PREOS_SKIPPED || expected == untouched { assert_eq!(h.registers, registers) });
                cleanup(io, command, false, preos)
            });
            host(|host| {
                assert_eq!(host.events, expected, "{case}, command {command}");
                let note = |code| host.notes.get(&code).copied();
                match (case, note(NOTE_PREOS_START)) {
                    ("stop not confirmed", found) => assert_eq!(found, None),
                    (_, Some(found)) if start == NONE => assert!(found >> 31 != 0, "{case}: {found:#x}"),
                    (_, found) => assert_eq!(found, Some(start), "{case}"),
                }
                // Never a failed teardown; bus mastering, the page and its address stay with a kept image.
                let (leaked, page) = if expected == kept { (Some(14), IMAGE_BUS >> 8) } else { (None, 7) };
                assert_eq!((done, note(NOTE_LEAKED), host.registers[&0x10_0c10]), (7, leaked, page), "{case}");
                assert_eq!((host.mastering, host.clock < 220_000_000), (page != 7 || command != 0, true), "{case}");
                if case.starts_with("up") {
                    assert_eq!((note(NOTE_PREOS_MAILBOX0), note(NOTE_PREOS_SCRATCH6)), (Some(preos.0), Some(preos.1)));
                }
            });
        }
    }
}
