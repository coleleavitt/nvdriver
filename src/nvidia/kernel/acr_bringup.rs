//! Direct bring-up level 8 (level 7 until the Graphics level took that
//! number on 2026-11-19): OBJACR Load (core `gpu::acr_load` over
//! `gpu::acr_load_bar2`) followed at once by OBJACR Unload (core
//! `gpu::acr_unload`), which clears the protected-region registers again.
//!
//! The load runs the HS ACR image on SEC2 from framebuffer memory, through
//! the BAR2 space level 4 bound and keeps bound for this level. A successful
//! load leaves the protected-region registers set; the unload runs a second
//! image on the PMU from system memory to clear them. The level never starts
//! the load unless the unload's records and inputs are all present.
//!
//! Sources of the inputs (analysis/closed-driver-580/
//! acr-load-implementation-notes.md, sections 9 and 10): hardware registers,
//! the retained GPU software image and the registry owners of this device,
//! the firmware container, GV100 values the original binders establish, and
//! core `gpu::acr_inputs` for the bodies of other objects. An input without a
//! source makes the level refuse before its first register write and log
//! which one (`NOTE_UNRESOLVED`).
//!
//! The load begins as the original's does, with the PMU function at +2f8
//! (`acr_load::pmu_slot_2f8`): a GPU the original driver released has its
//! PMU running (CPUCTL 0x20, scratch register 6 field 15:12 = 1), and that
//! function asks it to stop and waits 10 ms for the halt. The traced first
//! open never took that branch (its PMU had been halted earlier in the first
//! open); the branch is reproduced from the original's instructions and its
//! register values are logged before and after (`NOTE_PMU_CPUCTL_BEFORE` to
//! `NOTE_SCRATCH6_AFTER`).
//!
//! Declared deviations from the traced original run: the region is copied to
//! its shadow through CPU mappings (OBJACR+385 clear, a genuine original
//! branch) and not with a copy-engine channel; PCI bus mastering, which the
//! original has on from probe, is on only for the duration of this level;
//! the Falcon debug capture after a timed-out wait is replaced by a note.
//!
//! Like the other levels this is hardware execution of verified bodies
//! outside the original initialization path.
use crate::{
    device_software,
    dma::LinuxDma,
    firmware_pack::{self, LoadedPack},
    gpu::{GpuLease, LockedGpuRegisters},
    nvdec_bringup::{self, MaskValues, Notes, Registry, Software, Storage},
    registry::CompleteDwordRegistry,
    timeout_runtime::InitialNbsi,
};
use core::{ffi::c_void, hint::black_box};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        acr_inputs as inputs,
        acr_load::{self, DescriptorRequest},
        acr_load_bar2, acr_unload, acr_wpr_region, clock_gating,
        clock_gating_providers as providers,
        firmware_pack::Pack,
        firmware_unpack::Workspace,
        level_guard::{self, Reach, Regions, Release},
        lsfm_mask as lsfm, nvdec_hs_inputs as constructed, nvdec_hs_run as flcn, pmu_surface_size,
        pmu_unload,
        registers::RegisterIo,
        wpr_blob,
    },
    mmu::{bar2_setup, engine_discovery::EngineRecord, engine_discovery::Topology, placement},
};

unsafe extern "C" {
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
}

/// Note codes of this level. tools/run_hardware_first_open.py names them.
pub(crate) const NOTE_STAGE: u32 = 0x4143_0001;
const NOTE_UNRESOLVED: u32 = 0x4143_0002;
/// Bit 0: the records of the load are present; bit 1: those of the unload.
const NOTE_RECORDS: u32 = 0x4143_0003;
const NOTE_FIRMWARE: u32 = 0x4143_0004;
/// OBJACR bytes after ConstructEngine and PreInitLocked: +37b, +37c, +37f,
/// +385, +386, +38b, +38e, +38f, +390, +391, +529 in bits 0 to 10.
const NOTE_ACR_BYTES: u32 = 0x4143_0005;
/// Fuse word 0x21434 as read.
const NOTE_FUSE: u32 = 0x4143_0006;
/// Addresses in 4 KiB pages: WPR primary, WPR shadow, PMU super surface.
const NOTE_PRIMARY: u32 = 0x4143_0007;
const NOTE_SHADOW: u32 = 0x4143_0008;
const NOTE_PMU_SURFACE: u32 = 0x4143_0009;
/// The PMU instance block the original requests at PMU InitLocked.
const NOTE_PMU_INSTANCE: u32 = 0x4143_0026;
/// Bus address of the unload image, in 256-byte units.
const NOTE_IMAGE_BUS: u32 = 0x4143_000a;
/// PCI command and status (BAR0 mirror 0x88004): at entry, with bus
/// mastering enabled, at the end.
const NOTE_PCI_ENTRY: u32 = 0x4143_000b;
const NOTE_PCI_MASTER: u32 = 0x4143_000c;
const NOTE_PCI_END: u32 = 0x4143_000d;
/// 1 when region 1 read as set at entry: no load, the unload only.
const NOTE_SET_AT_ENTRY: u32 = 0x4143_000f;
/// Plus the index 0 to 5: the words of 0x100cd4 after the load.
const NOTE_AFTER_LOAD: u32 = 0x4143_0010;
const NOTE_SEC2_MAILBOX0: u32 = 0x4143_0020;
const NOTE_SEC2_MAILBOX1: u32 = 0x4143_0021;
const NOTE_PMU_CPUCTL: u32 = 0x4143_0022;
/// SEC2 CPUCTL after the load.
const NOTE_SEC2_CPUCTL: u32 = 0x4143_0023;
/// Addresses in 4 KiB pages: HS image and SEC2 instance block.
const NOTE_HS_IMAGE: u32 = 0x4143_0024;
const NOTE_INSTANCE: u32 = 0x4143_0025;
const NOTE_LOAD_STATUS: u32 = 0x4143_0030;
/// Which `acr_load::Unsupported` branch stopped the load or the unload
/// (`unsupported_code`), when the status is 0x80000001.
const NOTE_LOAD_UNSUPPORTED: u32 = 0x4143_0031;
const NOTE_UNLOAD_UNSUPPORTED: u32 = 0x4143_0044;
/// What the PMU function Load calls first (`acr_load::pmu_slot_2f8`) tests,
/// read just before the load: PMU CPUCTL, PMU SCTL (0x10a240) and scratch
/// registers 1, 5 and 6 (0x1584, 0x1594, 0x1598). A PMU that is not halted
/// (CPUCTL bit 4 clear) with field 15:12 of scratch 6 equal to 1 is asked to
/// stop through bit 9 of scratch 1.
const NOTE_PMU_CPUCTL_BEFORE: u32 = 0x4143_0027;
const NOTE_PMU_SCTL_BEFORE: u32 = 0x4143_0028;
const NOTE_SCRATCH1_BEFORE: u32 = 0x4143_0029;
const NOTE_SCRATCH5_BEFORE: u32 = 0x4143_002a;
const NOTE_SCRATCH6_BEFORE: u32 = 0x4143_002b;
/// The status of that function when it is not zero (0x65: the PMU did not
/// halt within 10 ms of the request). The original logs it and loads anyway;
/// so does this level.
const NOTE_PMU_2F8_STATUS: u32 = 0x4143_002c;
/// Scratch registers 1 and 6 after the load.
const NOTE_SCRATCH1_AFTER: u32 = 0x4143_002d;
const NOTE_SCRATCH6_AFTER: u32 = 0x4143_002e;
/// 1 when region 1 reads as set after the load.
const NOTE_SET_AFTER_LOAD: u32 = 0x4143_0032;
const NOTE_UNLOAD_STATUS: u32 = 0x4143_0040;
const NOTE_PMU_MAILBOX0: u32 = 0x4143_0041;
/// PMU CPUCTL after the unload.
const NOTE_PMU_CPUCTL_AFTER: u32 = 0x4143_0042;
/// A wait of the unload ended by time; the original's Falcon debug capture
/// is not reproduced.
const NOTE_PMU_TIMEOUT: u32 = 0x4143_0043;
/// Plus the index 0 to 5: the words of 0x100cd4 after the unload.
const NOTE_AFTER_UNLOAD: u32 = 0x4143_0050;
/// The start of the PreOS image (`hand_back_fan`): its status, a negative errno when the image
/// could not be staged, or `PREOS_SKIPPED`; then PMU MAILBOX0 and scratch 6 after the wait.
const NOTE_PREOS_START: u32 = 0x4143_0060;
const NOTE_PREOS_MAILBOX0: u32 = 0x4143_0061;
const NOTE_PREOS_SCRATCH6: u32 = 0x4143_0062;
const PREOS_SKIPPED: u32 = 0xffff_0001;
/// The flush-address register as found and the page programmed (>> 8).
const NOTE_FLUSH_SAVED: u32 = 0x4143_0070;
const NOTE_FLUSH_PAGE: u32 = 0x4143_0071;
/// Cleanup results: bit 0 the flush register was restored, bit 1 bus
/// mastering was turned off again, bit 2 the DMA context closed.
const NOTE_CLEANUP: u32 = 0x4143_0072;
/// A service a core routine asked for that this level does not provide.
const NOTE_SERVICE: u32 = 0x4143_0080;
/// SEC2 after a load that did not return 0 and did not leave it halted: bit 0
/// the stop (`acr_load::stop_sec2`) completed, bit 1 PMC enable changed, bit 2
/// SEC2 reads as disabled or halted afterwards. 7 or 5 confirms the stop.
const NOTE_SEC2_STOP: u32 = 0x4143_0033;
/// PMC enable after that stop.
const NOTE_SEC2_STOP_PMC: u32 = 0x4143_0034;
/// Whether a region reads as set after the cleanup, the level's last access.
const NOTE_SET_AT_END: u32 = 0x4143_0073;
/// Whether a region reads as set after first-open teardown restored PMC enable:
/// the last register access of a run at level 8 or 9.
const NOTE_SET_AFTER_RESTORE: u32 = 0x4143_0076;
/// System memory deliberately not freed because the device could still reach
/// it: bit 0 the unload image, bit 1 the flush page, bit 2 the DMA context
/// (with its PCI reference), bit 3 the PreOS image (SD-141).
const NOTE_LEAKED: u32 = 0x4143_0074;
/// The DMA context still held allocations at close and was closed by force
/// after bus mastering was confirmed off: how many were freed then.
const NOTE_FORCED_CLOSE: u32 = 0x4143_0075;
/// Value `REGIONS_STILL_SET`: the unload failed or a region still reads as
/// set. The GPU must not be given another level.
const NOTE_ALARM: u32 = 0x4143_00ff;
const REGIONS_STILL_SET: u32 = 0xdead_0007;

/// Values of `NOTE_STAGE`.
const STAGE_COMPLETED: u32 = 0x0008_0000;
/// Region 1 was set at entry; only the unload ran, and cleared it.
const STAGE_UNLOAD_ONLY: u32 = 0x0008_0001;
const STAGE_REFUSED: u32 = 0xffff_0002;
/// A lower level did not complete.
pub(crate) const STAGE_NOT_RUN: u32 = 0xffff_0003;
const STAGE_FAILED: u32 = 0xffff_0004;

/// Values of `NOTE_UNRESOLVED`. 1 to 13 were the numbers of the list in
/// section 8.5 of the implementation notes; all of them are settled
/// (sections 9 to 11), and 9 and 13 remain as run-time refusals.
///
/// System memory for the unload image or the flush page could not be
/// prepared, or bus mastering could not be enabled.
const UNRESOLVED_SYSTEM_MEMORY: u32 = 9;
/// The requests before the runlist buffers could not be placed by the heap
/// model.
const UNRESOLVED_PLACEMENT: u32 = 13;
/// The registry or the retained GPU image could not be read.
const UNRESOLVED_SOFTWARE: u32 = 14;
/// OBJACR ConstructEngine or PreInitLocked disables ACR on this device
/// (OBJACR+37b), or the PMU constructor fails.
const UNRESOLVED_ACR_DISABLED: u32 = 15;
/// An OBJACR configuration this level does not implement (+391, +38b, +390,
/// +529 set, +37f or +386 clear).
const UNRESOLVED_ACR_CONFIGURATION: u32 = 16;
/// A registry override of the instance locations (RMInstLoc, RMInstLoc2,
/// RMInstLoc3, RMInstLoc4, GlobalSurfaceOverrides, RmConfidentialCompute).
const UNRESOLVED_INSTANCE_LOCATION: u32 = 17;
const UNRESOLVED_STORAGE: u32 = 18;
const UNRESOLVED_ENGINE_TABLE: u32 = 19;
/// A GPU state `_nv031156rm` or the launchers do not accept, or one whose
/// path is not implemented (GPU+69e4 == 1 or 3, GPU+914, GPU+91d, GPU+97c,
/// GPU+4de4, GPU+e00, GPU+cac naming a device slot), or a chip that is not a
/// GV100.
const UNRESOLVED_GPU_STATE: u32 = 20;
/// The image could not be composed from the container.
const UNRESOLVED_IMAGE: u32 = 21;
/// PMC does not have SEC2 enabled, or a Falcon is not halted.
const UNRESOLVED_ENGINE_STATE: u32 = 22;

const PMC_ENABLE: u32 = 0x200;
const PMC_SEC2: u32 = 1 << 14;
const PCI_COMMAND: u32 = 0x8_8004;
const PCI_BUS_MASTER: u32 = 4;
const SEC2_CPUCTL: u32 = acr_load::SEC2_BASE + flcn::CPUCTL;
const SEC2_MAILBOX0: u32 = acr_load::SEC2_BASE + 0x40;
const SEC2_MAILBOX1: u32 = acr_load::SEC2_BASE + 0x44;
const PMU_CPUCTL: u32 = acr_load::PMU_BASE + flcn::CPUCTL;
const PMU_MAILBOX0: u32 = acr_load::PMU_BASE + 0x40;
const PMU_SCTL: u32 = acr_load::PMU_BASE + 0x240;
/// Scratch registers 1, 5 and 6 (`inputs::vbios_slot_238` indexes).
const SCRATCH1: u32 = 0x1584;
const SCRATCH5: u32 = 0x1594;
const SCRATCH6: u32 = 0x1598;
/// The Falcon configuration word the image composer reads (0x10a108, 0x87108).
const FALCON_HWCFG: u32 = 0x108;
const FUSE_WORD: u32 = lsfm::FUSE_BLOCK + lsfm::FUSE_WORD;
/// Bound the original does not have: the boot loaders are 512 bytes.
const MAX_IMEM_WORDS: u32 = 0x400;
const MAX_INDEX_WRITES: u32 = 8;
/// Framebuffer requests alive at once besides the two regions: the image,
/// the instance block and five page levels.
const GRANTS: usize = 8;
/// DMA width of the system memory of this level. The original asks for a
/// 32-bit addressable flush page; the unload image has no such limit, and a
/// 32-bit address satisfies it.
const DMA_BITS: u32 = 32;
/// How long PMU PostUnload waits for MAILBOX0 bit 8 (0x30d40 at a1ac69).
const PREOS_WAIT_US: u32 = 200_000;
const PAGE: u64 = 0x1000;
/// BOOT0 of a GV100 (architecture and implementation in bits 31:20).
const GV100_BOOT0: u32 = 0x1400_00a1;
/// Bytes of a WPR region allocation on a GV100.
const REGION_BYTES: usize = 0xe_0000;

/// A level that runs while the protected regions are set: after an OBJACR
/// Load that returned zero and before OBJACR Unload (level 9). Whatever it
/// does or fails to do, the unload follows.
pub(crate) trait WhileLoaded {
    /// Before the load and before the first write of the ACR level: whether
    /// every input of the level's own start and teardown is present. The
    /// implementation logs its refusal.
    fn prepare(
        &mut self,
        guard: &mut LockedGpuRegisters,
        prepared: &Prepared<'_>,
        composed: &wpr_blob::Composed,
    ) -> bool;
    /// With the regions set. `falcon` is the PMU Falcon state the unload's
    /// launcher starts from; a level that ran the PMU class's Unload stores
    /// what that leaves.
    fn run(
        &mut self,
        io: &mut AcrIo<'_>,
        prepared: &Prepared<'_>,
        composed: &wpr_blob::Composed,
        used: &wpr_blob::Gv100Inputs,
        falcon: &mut acr_unload::PmuFalcon,
    );
    /// Finish the PMU teardown while BAR2 and the DMA context still belong
    /// to the level. Returns whether PMU mappings were retained.
    fn after_unload(&mut self, io: &mut AcrIo<'_>, prepared: &Prepared<'_>, pmu_stopped: bool)
    -> bool;
}

/// Level 8 was asked for but a lower level did not complete.
pub(crate) fn not_run(pci: *mut c_void) {
    Notes(pci).note(NOTE_STAGE, STAGE_NOT_RUN);
}

/// The requests the original makes on the internal heap before the runlist
/// buffers.
#[derive(Clone, Copy)]
pub(crate) struct Placed {
    pub(crate) primary: placement::Allocation,
    pub(crate) shadow: placement::Allocation,
    wpr_request: placement::Request,
    /// The requests of PMU InitLocked: instance block and super surface.
    pub(crate) pmu_instance: placement::Allocation,
    pub(crate) pmu_surface: placement::Allocation,
}

/// The requests of OBJACR InitLocked and PMU InitLocked, in the original
/// order (core `placement::init_locked`), on a copy of `heap`: WPR primary,
/// WPR shadow, the PMU instance block and the PMU super surface. The surface
/// size is the GV100 body of `_nv052179rm`
/// (core `gpu::pmu_surface_size`); the level refuses other chips. None, with
/// nothing changed, when one of them cannot be placed.
pub(crate) fn place_first(
    pci: *mut c_void,
    heap: &placement::InternalHeap<4>,
    nvdec_present: bool,
) -> Option<(placement::InternalHeap<4>, Placed)> {
    let notes = Notes(pci);
    let mut heap = *heap;
    let wpr_request = if nvdec_present {
        placement::WPR_REQUEST_GV100
    } else {
        placement::WPR_REQUEST_GV100_WITHOUT_NVDEC
    };
    let placed = placement::init_locked(
        &mut heap,
        placement::InitLockedRequests {
            wpr: Some(wpr_request),
            wpr_shadow: true,
            pmu_instance_block: true,
            pmu_surface_bytes: Some(pmu_surface_size::GV100_SUPER_SURFACE_BYTES),
        },
    )
    .ok()?;
    let (primary, shadow) = (placed.wpr_primary?, placed.wpr_shadow?);
    let (pmu_instance, pmu_surface) = (placed.pmu_instance_block?, placed.pmu_surface?);
    notes.note(NOTE_PRIMARY, (primary.address >> 12) as u32);
    notes.note(NOTE_SHADOW, (shadow.address >> 12) as u32);
    notes.note(NOTE_PMU_INSTANCE, (pmu_instance.address >> 12) as u32);
    notes.note(NOTE_PMU_SURFACE, (pmu_surface.address >> 12) as u32);
    Some((
        heap,
        Placed {
            primary,
            shadow,
            wpr_request,
            pmu_instance,
            pmu_surface,
        },
    ))
}

/// What the retained GPU image and the registry supply beyond
/// `nvdec_bringup::Software`.
pub(crate) struct Extra {
    pub(crate) check: inputs::GpuCheck,
    pub(crate) gpu_90e: bool,
    pub(crate) gpu_91c: bool,
    pub(crate) gpu_91d: bool,
    pub(crate) gpu_97c: bool,
    pub(crate) gpu_997: bool,
    pub(crate) gpu_e00: u16,
    pub(crate) gpu_252c: u32,
    /// Whether one of the instance-location keys has a value.
    pub(crate) location_override: Result<bool, NvStatus>,
}

#[inline(never)]
fn extra(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<Extra, i32> {
    let pci = guard.pci_token();
    // SAFETY: `guard` is the GPU's register lock, and the callback does not take it again.
    unsafe {
        device_software::with(lease, guard, |view| {
            let mut extra = view.parent.with_image(|image| {
                let dword = |at: usize| {
                    u32::from_le_bytes([image[at], image[at + 1], image[at + 2], image[at + 3]])
                };
                Extra {
                    // The GPU+2430 object is not constructed in this graph.
                    check: inputs::GpuCheck {
                        byte_915: image[0x915] != 0,
                        byte_917: image[0x917] != 0,
                        word_918: u16::from_le_bytes([image[0x918], image[0x919]]),
                        byte_926: image[0x926] != 0,
                        word_908: dword(0x908),
                        word_69e4: dword(0x69e4),
                        byte_963: image[0x963] != 0,
                        byte_949: image[0x949] != 0,
                        byte_90c: image[0x90c] != 0,
                        child_2430_100: false,
                    },
                    gpu_90e: image[0x90e] != 0,
                    gpu_91c: image[0x91c] != 0,
                    gpu_91d: image[0x91d] != 0,
                    gpu_97c: image[0x97c] != 0,
                    gpu_997: image[0x997] != 0,
                    gpu_e00: u16::from_le_bytes([image[0xe00], image[0xe01]]),
                    gpu_252c: dword(0x252c),
                    location_override: Err(NvStatus::NOT_SUPPORTED),
                }
            })?;
            let mut nbsi = InitialNbsi(view.platform);
            let mut registry = Registry {
                complete: CompleteDwordRegistry::new(view.registry, view.parent, &mut nbsi),
                notes: Notes(pci),
            };
            extra.location_override = (|| {
                let mut any = false;
                for key in [
                    "RmConfidentialCompute",
                    "RMInstLoc",
                    "RMInstLoc2",
                    "RMInstLoc3",
                    "RMInstLoc4",
                    "GlobalSurfaceOverrides",
                ] {
                    any |= registry.dword(key)?.is_some();
                }
                Ok(any)
            })();
            Ok(extra)
        })
    }
    .map_err(|error| error.kernel)?
}

/// The two PMU constructor keys, replayed in the order they were read.
struct PmuKeys {
    values: [Option<u32>; 2],
    next: usize,
}
impl providers::Registry for PmuKeys {
    fn registry_dword(&mut self, _key: &'static str) -> Result<Option<u32>, NvStatus> {
        let value = *self.values.get(self.next).ok_or(NvStatus(0x40))?;
        self.next += 1;
        Ok(value)
    }
}

/// Register, BAR2, heap-model, system-memory and cross-object services of
/// both steps.
pub(crate) struct AcrIo<'a> {
    pub(crate) registers: &'a mut LockedGpuRegisters,
    pub(crate) notes: Notes,
    pub(crate) default_us: u32,
    pub(crate) deadline_ns: u64,
    pub(crate) gpu_cac: u32,
    pub(crate) records: &'a [EngineRecord],
    pub(crate) words: providers::FeatureWords,
    pub(crate) record: providers::FeatureRecord,
    pub(crate) check: inputs::GpuCheck,
    pub(crate) gpu_e00: u16,
    pub(crate) heap: placement::InternalHeap<4>,
    pub(crate) placed: Placed,
    pub(crate) granted: [Option<placement::Allocation>; GRANTS],
    pub(crate) dma: Option<LinuxDma>,
    pub(crate) image: Option<(Backing, DeviceMapping)>,
    pub(crate) flush: Option<(Backing, DeviceMapping)>,
    pub(crate) flush_address: Option<u64>,
    pub(crate) flush_saved: Option<u32>,
    /// The first service asked for that this level does not provide.
    pub(crate) service: u32,
}

/// Values of `NOTE_SERVICE`.
const SERVICE_CLOCK: u32 = 1;
const SERVICE_DEVICE_TABLE: u32 = 2;
const SERVICE_FIFO_170: u32 = 3;
const SERVICE_FALCON: u32 = 4;
const SERVICE_MEMORY: u32 = 5;
const SERVICE_GPU_CHECK: u32 = 6;
const SERVICE_FLUSH_PAGE: u32 = 7;
const SERVICE_INTERRUPT: u32 = 8;
const SERVICE_LEVEL2_CACHE: u32 = 9;

impl AcrIo<'_> {
    pub(crate) fn unavailable<T>(&mut self, service: u32) -> Result<T, NvStatus> {
        if self.service == 0 {
            self.service = service;
        }
        Err(NvStatus::NOT_SUPPORTED)
    }
    pub(crate) fn register_read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        RegisterIo::read32(self.registers, offset)
    }
    pub(crate) fn register_write(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self.registers, offset, value)
    }
    pub(crate) fn bar2_word(&mut self, offset: u32) -> Result<u32, NvStatus> {
        crate::bar2_io::read32(self.registers.pci_token(), offset)
    }
    pub(crate) fn bar2_store(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        crate::bar2_io::write32(self.registers.pci_token(), offset, value)
    }
    /// The original stores bytes (`rep movsb`); framebuffer memory holds the
    /// same bytes after whole-word stores, with the bytes outside the range
    /// read first.
    pub(crate) fn bar2_bytes(
        &mut self,
        offset: u32,
        count: usize,
        byte: impl FnMut(usize) -> u8,
    ) -> Result<(), NvStatus> {
        crate::bar2_io::store_bytes(self.registers.pci_token(), offset, count, byte)
    }
    /// The deadline of a wait. The clock advances in ticks (4 ms on this
    /// kernel), so a deadline computed from it can fall up to one tick early.
    /// An explicit interval (the 10 ms of the PMU stop wait is the only one
    /// at this level) gets one tick added, so that the wait is never shorter
    /// than the interval the original asks for; the default interval is
    /// seconds long and is left as it was.
    pub(crate) fn timeout(&mut self, microseconds: u32) -> u64 {
        let mut clock = crate::clock::LinuxClock;
        let duration = if microseconds == 0 {
            u64::from(self.default_us) * 1000
        } else {
            (u64::from(microseconds) * 1000).saturating_add(clock.tick_resolution_ns())
        };
        clock.monotonic_ns().saturating_add(duration)
    }
    pub(crate) fn expired(deadline: u64) -> NvStatus {
        if crate::clock::LinuxClock.monotonic_ns() < deadline {
            NvStatus::OK
        } else {
            flcn::TIMEOUT
        }
    }
    /// _nv031478rm, as at level 5.
    pub(crate) fn section(&mut self) -> Result<(), NvStatus> {
        if self.gpu_cac > 0x1f
            && !constructed::section_uses_thread_state(constructed::section_gpu_count(
                self.gpu_cac,
                None,
            ))
        {
            return Ok(());
        }
        self.unavailable(SERVICE_DEVICE_TABLE)
    }
    /// KernelFifo+1b8 over this GPU's engine records, as at level 5.
    fn lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        if input_type == constructed::INPUT_MMU_FAULT {
            return self.unavailable(SERVICE_FIFO_170);
        }
        constructed::kernel_fifo_slot_1b8(self.records, 0, input_type, input, output_type)
    }
    fn check(&mut self) -> Result<NvStatus, NvStatus> {
        match inputs::gpu_check(self.check) {
            Ok((status, _)) => Ok(status),
            Err(_) => self.unavailable(SERVICE_GPU_CHECK),
        }
    }
    fn grant(&mut self, request: placement::Request) -> Result<Result<u64, NvStatus>, NvStatus> {
        let Some(slot) = self.granted.iter().position(Option::is_none) else {
            return self.unavailable(SERVICE_MEMORY);
        };
        Ok(match self.heap.allocate(request) {
            Ok(allocation) => {
                self.granted[slot] = Some(allocation);
                Ok(allocation.address)
            }
            Err(_) => Err(acr_load::NO_MEMORY),
        })
    }
    /// The PMU class function at vtable +508 with argument 1: the Falcon
    /// debug capture (`_nv009524rm` -> `_nv028796rm`) is not reproduced; the
    /// status of its callers does not depend on it. The PMU's CPUCTL is
    /// logged instead.
    fn pmu_capture(&mut self) -> Result<(), NvStatus> {
        let cpuctl = self.register_read(PMU_CPUCTL).unwrap_or(0xffff_ffff);
        self.notes.note(NOTE_PMU_TIMEOUT, cpuctl);
        Ok(())
    }
    /// The log call of OBJACR Load for a nonzero status of PMU+2f8.
    fn pmu_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        self.notes.note(NOTE_PMU_2F8_STATUS, status.0);
        Ok(())
    }
    /// A page-aligned coherent allocation and its bus address.
    pub(crate) fn system_memory(&mut self, bytes: u64) -> Option<(Backing, DeviceMapping)> {
        let dma = self.dma.as_mut()?;
        let backing = dma.allocate(bytes.max(1), PAGE).ok()?;
        match dma.map(&backing) {
            Ok(mapping) => Some((backing, mapping)),
            Err(_) => {
                let _ = dma.release(&backing);
                None
            }
        }
    }
    pub(crate) fn system_release(&mut self, memory: (Backing, DeviceMapping)) {
        if let Some(dma) = self.dma.as_mut() {
            let _ = dma.unmap(&memory.0, &memory.1);
            let _ = dma.release(&memory.0);
        }
    }
}

impl RegisterIo for AcrIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.register_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.register_write(offset, value)
    }
}

impl bar2_setup::Io for AcrIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.register_read(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.register_write(offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.bar2_word(offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.bar2_store(offset, value)
    }
    /// The mapping is uncached, so stores are not buffered.
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        self.deadline_ns = self.timeout(0);
    }
    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        if Self::expired(self.deadline_ns) == NvStatus::OK {
            NvStatus::OK
        } else {
            bar2_setup::TIMEOUT
        }
    }
    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_LEVEL2_CACHE)
    }
}

impl acr_load_bar2::Io for AcrIo<'_> {
    type Timeout = u64;
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.bar2_bytes(offset, bytes.len(), |index| bytes[index])
    }
    fn bar2_copy_from(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), NvStatus> {
        crate::bar2_io::load_bytes(self.registers.pci_token(), offset, bytes)
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        self.bar2_bytes(offset, bytes as usize, |_| black_box(value))
    }
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        self.bar2_store(offset, value as u32)?;
        self.bar2_store(offset + 4, (value >> 32) as u32)
    }
    /// The regions were placed before the runlist buffers (`place_first`);
    /// every other request goes to the heap model now.
    fn allocate(
        &mut self,
        request: DescriptorRequest,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let shape = match tag {
            acr_load::TAG_HS_IMAGE => placement::hs_image_request(request.bytes as u32),
            acr_load::TAG_INSTANCE => placement::FALCON_INSTANCE_BLOCK_REQUEST,
            _ => acr_load::placement_request(request),
        };
        let region = match tag {
            acr_load::TAG_PRIMARY => Some(self.placed.primary),
            acr_load::TAG_SHADOW => Some(self.placed.shadow),
            _ => None,
        };
        if let Some(region) = region {
            if shape != self.placed.wpr_request {
                return self.unavailable(SERVICE_MEMORY);
            }
            return Ok(Ok(region.address));
        }
        if request.space != acr_load::SPACE_FRAMEBUFFER {
            return self.unavailable(SERVICE_MEMORY);
        }
        let granted = self.grant(shape)?;
        if let Ok(address) = granted {
            let code = match tag {
                acr_load::TAG_HS_IMAGE => NOTE_HS_IMAGE,
                acr_load::TAG_INSTANCE => NOTE_INSTANCE,
                _ => 0,
            };
            if code != 0 {
                self.notes.note(code, (address >> 12) as u32);
            }
        }
        Ok(granted)
    }
    fn allocate_level(&mut self, _level: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        self.grant(placement::PAGE_LEVEL_REQUEST)
    }
    fn release(&mut self, address: u64, _bytes: u64) -> Result<(), NvStatus> {
        if address == self.placed.primary.address || address == self.placed.shadow.address {
            return Ok(());
        }
        for slot in self.granted.iter_mut() {
            if let Some(allocation) = *slot {
                if allocation.address == address {
                    *slot = None;
                    return self
                        .heap
                        .release(allocation)
                        .map_err(|_| NvStatus::INVALID_ARGUMENT);
                }
            }
        }
        Err(NvStatus::INVALID_ARGUMENT)
    }
    /// The caller passes the copy buffer to `acr_load::load`.
    fn copy_buffer(&mut self, _bytes: u64) -> Result<bool, NvStatus> {
        Ok(true)
    }
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn falcon_timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        Ok(self.timeout(microseconds))
    }
    fn falcon_timeout_check(
        &mut self,
        timeout: &mut u64,
        _line: u32,
    ) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        self.lookup(input_type, input, output_type)
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        self.section()
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        inputs::jtag_slot_100(self)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        match inputs::lpwr_child_slot_178(inputs::GV100_LPWR_CHILD_3C4) {
            Ok(_) => Ok(()),
            Err(_) => self.unavailable(SERVICE_FALCON),
        }
    }
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        inputs::vbios_slot_238(self, argument)
    }
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        inputs::vbios_slot_240(self, index, value)
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        self.pmu_capture()
    }
    fn pmu_slot_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        self.pmu_2f8_status(status)
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        self.check()
    }
}

/// The PMU reset of the unload loads the clock-gating tables of register
/// block 0x10a000, with the services level 5 uses for NVDEC.
impl clock_gating::Services for AcrIo<'_> {
    fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
        providers::feature_state(
            &mut self.notes,
            &self.words,
            &mut self.record,
            feature,
            descriptor,
        )
    }
    fn record_feature(
        &mut self,
        feature: u32,
        descriptor: u32,
        flag: bool,
    ) -> Result<(), NvStatus> {
        providers::record_feature(&mut self.notes, &mut self.record, feature, descriptor, flag)
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn child_slot_118(&mut self, _flag: bool) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn child_slot_178(&mut self, _offset: u32) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_CLOCK)
    }
}

impl flcn::Io for AcrIo<'_> {
    type Timeout = u64;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        Ok(self.timeout(microseconds))
    }
    fn timeout_check(&mut self, timeout: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(Self::expired(*timeout))
    }
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        self.lookup(input_type, input, output_type)
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        self.section()
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Ok(constructed::GV100_VBIOS_SLOT_270)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_FALCON)
    }
}

impl acr_wpr_region::Services for AcrIo<'_> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        self.check()
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// The memory services of the unload: one system-memory descriptor, the
/// image the PMU fetches through DMA index 4. Everything else belongs to the
/// load, which uses `acr_load_bar2::Bar2Services`.
impl acr_load::Services for AcrIo<'_> {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        request: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        if request.space != acr_load::SPACE_SYSTEM || !request.contiguous || self.image.is_some() {
            return self.unavailable(SERVICE_MEMORY);
        }
        Ok(match self.system_memory(request.bytes) {
            Some(memory) => {
                self.image = Some(memory);
                Ok(0)
            }
            None => Err(acr_load::NO_MEMORY),
        })
    }
    /// The coherent allocation exists since the creation; this is
    /// `_nv043721rm(descriptor, 1, 0)`, the address the GPU uses.
    fn descriptor_allocate(
        &mut self,
        _descriptor: usize,
        _tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let Some((_, mapping)) = self.image else {
            return Err(NvStatus::INVALID_ARGUMENT);
        };
        self.notes
            .note(NOTE_IMAGE_BUS, (mapping.address >> 8) as u32);
        Ok(Ok(mapping.address))
    }
    /// Stock frees the image here even after a failed halt wait. The PMU may
    /// still fetch it then, so `unload_step` decides (stock divergence SD-116).
    fn descriptor_free(&mut self, _descriptor: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn descriptor_destroy(&mut self, _descriptor: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn map(&mut self, _descriptor: usize, _flags: u32) -> Result<bool, NvStatus> {
        Ok(self.image.is_some())
    }
    fn unmap(&mut self, _descriptor: usize, _flags: u32) -> Result<(), NvStatus> {
        let (Some((backing, mapping)), Some(dma)) = (self.image, self.dma.as_mut()) else {
            return Err(NvStatus::INVALID_ARGUMENT);
        };
        dma.sync_for_device(&backing, &mapping, 0, backing.bytes)
            .map_err(|_| NvStatus(0xffff))
    }
    fn transfer_begin(&mut self, _descriptor: usize, _flags: u32) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn transfer_end(&mut self, _descriptor: usize, _flags: u32) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn copy_to(&mut self, _descriptor: usize, _offset: u64, _bytes: &[u8]) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn store_words(
        &mut self,
        _descriptor: usize,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus> {
        let (Some((backing, _)), Some(dma)) = (self.image, self.dma.as_mut()) else {
            return Err(NvStatus::INVALID_ARGUMENT);
        };
        // The PMU is held in reset or halted until the launch reads this
        // memory, and nothing else was given its address.
        unsafe { dma.write_backing(&backing, offset, bytes) }.map_err(|_| NvStatus(0xffff))
    }
    fn copy_from(
        &mut self,
        _descriptor: usize,
        _offset: u64,
        _bytes: &mut [u8],
    ) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn fill(&mut self, _descriptor: usize, _value: u8) -> Result<NvStatus, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn os_flush(&mut self, _descriptor: usize, _bytes: u64) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn copy_buffer(&mut self, _bytes: u64) -> Result<bool, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_create(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn instance_block_init(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn page_size(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_map(&mut self, _: usize, _: u64) -> Result<Result<u64, NvStatus>, NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_unmap(&mut self, _: u64, _: usize) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        self.unavailable(SERVICE_MEMORY)
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        inputs::jtag_slot_100(self)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        match inputs::lpwr_child_slot_178(inputs::GV100_LPWR_CHILD_3C4) {
            Ok(_) => Ok(()),
            Err(_) => self.unavailable(SERVICE_FALCON),
        }
    }
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        inputs::vbios_slot_238(self, argument)
    }
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        inputs::vbios_slot_240(self, index, value)
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        self.pmu_capture()
    }
    fn pmu_slot_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        self.pmu_2f8_status(status)
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        self.check()
    }
}

impl inputs::FlushServices for AcrIo<'_> {
    /// One page from the 32-bit DMA context; the register as found is kept
    /// for the cleanup.
    fn flush_page(&mut self) -> Result<Result<u64, NvStatus>, NvStatus> {
        let Some(memory) = self.system_memory(inputs::FLUSH_BYTES) else {
            return Ok(Err(acr_load::NO_MEMORY));
        };
        self.flush = Some(memory);
        self.notes
            .note(NOTE_FLUSH_PAGE, (memory.1.address >> 8) as u32);
        Ok(Ok(memory.1.address))
    }
}

impl acr_unload::Services for AcrIo<'_> {
    /// KernelMemorySystem+160 through `_nv041589rm`.
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        if self.flush_saved.is_none() {
            let found = self.register_read(inputs::FLUSH_ADDRESS_REGISTER)?;
            self.flush_saved = Some(found);
            self.notes.note(NOTE_FLUSH_SAVED, found);
        }
        let mut buffer = self.flush_address;
        let result = inputs::flush_buffer(self, self.gpu_e00, &mut buffer)?;
        self.flush_address = buffer;
        match result {
            Ok(status) => Ok(status),
            Err(_) => self.unavailable(SERVICE_FLUSH_PAGE),
        }
    }
    /// `_nv031481rm`: this path has no interrupt table, the state of the
    /// original before Intr InitLocked, so nothing is serviced.
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        let word_908 = self.check.word_908;
        let serviced = inputs::interrupt_service(
            1,
            |_| {
                Ok::<_, ()>(Some(inputs::InterruptGpu {
                    word_908,
                    intr_448: 0,
                }))
            },
            |_| Err(()),
        );
        match serviced {
            Ok(()) => Ok(()),
            Err(()) => self.unavailable(SERVICE_INTERRUPT),
        }
    }
    /// `_nv044353rm` is empty; MemorySystem+8ccf is clear on GV100 anyway.
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    /// `_nv059912rm` releases the descriptor at OBJVBIOS+16d8, which this
    /// path never creates.
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn error_code(error: &acr_load::Error) -> u32 {
    match error {
        acr_load::Error::Provider(status) => 0x9000_0000 | status.0 & 0x0fff_ffff,
        acr_load::Error::Unsupported(_) => 0x8000_0001,
        acr_load::Error::Buffer => 0x8000_0002,
        acr_load::Error::Layout => 0x8000_0003,
        acr_load::Error::Changed(register) => 0xa000_0000 | register & 0x0fff_ffff,
        acr_load::Error::Falcon(_) => 0x8000_0005,
        acr_load::Error::Signature(_) => 0x8000_0006,
    }
}

/// Value of `NOTE_LOAD_UNSUPPORTED` and `NOTE_UNLOAD_UNSUPPORTED`. 6 was the
/// PMU-not-halted branch until 2026-11-20, which is now reproduced.
fn unsupported_code(variant: acr_load::Unsupported) -> u32 {
    match variant {
        acr_load::Unsupported::CopyEngine => 1,
        acr_load::Unsupported::Requests => 2,
        acr_load::Unsupported::SystemPrimary => 3,
        acr_load::Unsupported::ImageType => 4,
        acr_load::Unsupported::SecondImage => 5,
        acr_load::Unsupported::GuestDevice => 7,
        acr_load::Unsupported::Preamble => 8,
    }
}

fn status_code(result: &Result<NvStatus, acr_load::Error>) -> u32 {
    match result {
        Ok(status) => status.0,
        Err(error) => error_code(error),
    }
}

/// The six words of the indexed register 0x100cd4, as `_nv016948rm` reads
/// them: the index is written and the data read above it.
#[inline(never)]
fn log_regions(io: &mut AcrIo<'_>, code: u32) {
    for index in 0..6 {
        let word = io
            .register_write(acr_wpr_region::INDEXED_REGISTER, index)
            .and_then(|()| io.register_read(acr_wpr_region::INDEXED_REGISTER));
        io.notes.note(
            code + index,
            match word {
                Ok(word) => word,
                Err(status) => 0xbad0_0000 | status.0 & 0xffff,
            },
        );
    }
}

/// Whether region 1 or region 2 reads as set (`acr_wpr_region`); an
/// unreadable region counts as set.
#[inline(never)]
fn any_region_set<S: acr_wpr_region::Services>(io: &mut S) -> bool {
    let mut set = false;
    for region in 1..=acr_wpr_region::REGIONS {
        set |= match acr_wpr_region::read_region(io, region) {
            Ok(Ok(found)) => found.end != 0 && found.start <= found.end,
            _ => true,
        };
    }
    set
}

/// The region registers without a level: the registers and nothing else.
struct EndIo<'a>(&'a mut LockedGpuRegisters);
impl RegisterIo for EndIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        RegisterIo::read32(self.0, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self.0, offset, value)
    }
}
impl acr_wpr_region::Services for EndIo<'_> {
    /// The read is made whatever `_nv031156rm` would say: this is the
    /// level's own check, and an unreadable region counts as set.
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// The last look at the region registers of a run at level 8 or 9, after
/// every teardown and restore of first-open `StageOwner::teardown`. Logs
/// `NOTE_SET_AFTER_RESTORE` and raises the alarm when a region reads as set (or cannot be
/// read); returns whether the regions read clear.
pub(crate) fn regions_clear_at_end(guard: &mut LockedGpuRegisters) -> bool {
    let notes = Notes(guard.pci_token());
    let set = any_region_set(&mut EndIo(guard));
    notes.note(NOTE_SET_AFTER_RESTORE, u32::from(set));
    if set {
        notes.note(NOTE_ALARM, REGIONS_STILL_SET);
    }
    !set
}

/// Buffers of both steps.
pub(crate) struct Buffers {
    workspace: Storage,
    composed: Storage,
    description: Storage,
    compose_scratch: Storage,
    copy: Storage,
    load_scratch: Storage,
    unload_scratch: Storage,
    services: Storage,
    cache: Storage,
    topology: Storage,
}
impl Buffers {
    /// `sizes`: scratch bytes of the composer, the load and the unload.
    #[inline(never)]
    fn allocate(sizes: (usize, usize, usize)) -> Option<Self> {
        type Services<'a, 'b> = acr_load_bar2::Bar2Services<'a, AcrIo<'b>>;
        Some(Self {
            workspace: Storage::zeroed(core::mem::size_of::<Workspace>())
                .filter(|storage| storage.aligned_for::<Workspace>())?,
            composed: Storage::zeroed(REGION_BYTES)?,
            description: Storage::zeroed(core::mem::size_of::<wpr_blob::Composed>())
                .filter(|storage| storage.aligned_for::<wpr_blob::Composed>())?,
            compose_scratch: Storage::zeroed(sizes.0.max(1))?,
            copy: Storage::zeroed(REGION_BYTES)?,
            load_scratch: Storage::zeroed(sizes.1.max(1))?,
            unload_scratch: Storage::zeroed(sizes.2.max(1))?,
            services: Storage::zeroed(core::mem::size_of::<Services<'_, '_>>())
                .filter(|storage| storage.aligned_for::<Services<'_, '_>>())?,
            cache: Storage::zeroed(core::mem::size_of::<nvdec_bringup::Cache>())?,
            topology: Storage::zeroed(core::mem::size_of::<Topology>())?,
        })
    }
}

/// Bytes of `storage` as a slice.
/// # Safety
/// `storage` holds at least `bytes` bytes and nothing else refers to them
/// while the slice lives.
unsafe fn slice<'a>(storage: &'a Storage, bytes: usize) -> &'a mut [u8] {
    unsafe { core::slice::from_raw_parts_mut(storage.pointer.cast::<u8>().as_ptr(), bytes) }
}

/// The unload on its own frame: the image preparation the constructor makes
/// and OBJACR Unload.
#[inline(never)]
fn run_unload(
    io: &mut AcrIo<'_>,
    pack: &Pack<'_>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    unload: &acr_unload::Inputs,
    falcon: &mut acr_unload::PmuFalcon,
    state: &mut acr_unload::PmuState,
) -> Result<NvStatus, acr_load::Error> {
    let (mut image, rest) = match acr_unload::prepare(io, pack, workspace, scratch)? {
        Ok(prepared) => prepared,
        Err(status) => return Ok(status),
    };
    let mut acr_37d = true;
    acr_unload::unload(
        io,
        pack,
        workspace,
        &mut image,
        rest,
        falcon,
        state,
        &mut acr_37d,
        unload,
    )
}

/// What `run_load` takes besides the device access.
struct LoadParts<'a> {
    plan: &'a bar2_setup::Plan,
    store: Option<u64>,
    pack: &'a Pack<'a>,
    image: &'a [u8],
    composed: &'a wpr_blob::Composed,
    used: &'a wpr_blob::Gv100Inputs,
    run: acr_load::RunInputs,
    gpu_de0: u32,
}

/// OBJACR InitLocked on the placed regions, on its own frame.
#[inline(never)]
fn load_init<'a, 'b>(
    services: &mut acr_load_bar2::Bar2Services<'a, AcrIo<'b>>,
    parts: &LoadParts<'_>,
) -> Result<acr_load::InitResult<usize>, acr_load::Error> {
    acr_load::init_locked(
        services,
        Some(acr_load::Request::from_image(parts.composed)),
        parts.run.properties,
    )
}

/// OBJACR Load, on its own frame.
#[inline(never)]
fn load_body<'a, 'b>(
    services: &mut acr_load_bar2::Bar2Services<'a, AcrIo<'b>>,
    parts: &LoadParts<'_>,
    regions: &acr_load::Regions<usize>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    copy: &mut [u8],
) -> Result<NvStatus, acr_load::Error> {
    let mut falcon = acr_load::gv100_sec2(parts.gpu_de0);
    let mut state = acr_load::Sec2State::default();
    acr_load::load(
        services,
        parts.pack,
        workspace,
        scratch,
        copy,
        &mut falcon,
        &mut state,
        &acr_load::LoadInputs {
            regions,
            image: parts.image,
            composed: parts.composed,
            used: parts.used,
            run: parts.run,
            after: acr_load::AfterInputs {
                // OBJACR+382 and MemorySystem+8cef as their GV100 property
                // initializers leave them.
                acr_382: true,
                memory_8cef: false,
                store: parts.store,
                max_index_writes: MAX_INDEX_WRITES,
            },
            skip_memory_1058: false,
        },
    )
}

/// The load: OBJACR InitLocked on the placed regions, then OBJACR Load.
/// `services` is storage for the BAR2 services, which are too large for a
/// kernel stack frame.
#[inline(never)]
fn run_load(
    io: &mut AcrIo<'_>,
    services: &Storage,
    parts: &LoadParts<'_>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    copy: &mut [u8],
) -> Result<NvStatus, acr_load::Error> {
    // The lowest BAR2 offset the bus's mapping allocator has free: the two
    // pages below hold the mappings level 4 left (flush page and test page).
    // The storage is large enough, aligned (checked by the caller) and
    // exclusively owned; the services have no destructor.
    let services = unsafe {
        let place = services
            .pointer
            .cast::<acr_load_bar2::Bar2Services<'_, AcrIo<'_>>>()
            .as_ptr();
        place.write(acr_load_bar2::Bar2Services::new(
            io,
            parts.plan,
            2 * PAGE as u32,
        ));
        &mut *place
    };
    let regions = match load_init(services, parts)? {
        Ok(Some(regions)) => regions,
        Ok(None) => return Err(acr_load::Error::Layout),
        Err(status) => return Ok(status),
    };
    load_body(services, parts, &regions, workspace, scratch, copy)
}

/// OBJACR as ConstructEngine and PreInitLocked leave it on this device, and
/// whether PreInitLocked keeps ACR enabled. Reads the Jtag register and the
/// fuse word as `_nv030951rm` does.
#[inline(never)]
fn acr_bytes(
    guard: &mut LockedGpuRegisters,
    notes: &Notes,
    software: &Software,
    mask_values: &MaskValues,
) -> Result<(inputs::AcrBytes, bool), i32> {
    let gpu_4de4 = software.gpu_4de4 & 0xff != 0;
    // OBJACR as ConstructEngine and PreInitLocked leave it. The fuse word is
    // read as `_nv030951rm` reads it, after the Jtag register.
    let fuse = guard
        .read(lsfm::JTAG_REGISTER)
        .and_then(|_| guard.read(FUSE_WORD))?;
    notes.note(NOTE_FUSE, fuse);
    let key =
        |index: usize| (mask_values.present >> index & 1 != 0).then_some(mask_values.values[index]);
    let mut registry: [Option<u32>; 13] = [None; 13];
    for (position, slot) in registry.iter_mut().enumerate() {
        *slot = key(2 + position);
    }
    let mut acr = inputs::acr_construct_gv100(inputs::AcrConstruct {
        registry,
        fuse: fuse & 1 != 0,
        pmu_d8c: Some(lsfm::GV100_PMU_D8C),
        gpu_4de4,
        gpu_4de5: software.gpu_4de4 >> 8 != 0,
        gpu_914: software.gpu_914,
        gpu_92b: mask_values.gpu_92b,
    });
    let pmu_start = lsfm::pmu_constructor_start(
        &mut PmuKeys {
            values: [key(2 + lsfm::ACR_KEYS.len()), key(3 + lsfm::ACR_KEYS.len())],
            next: 0,
        },
        lsfm::GV100_PMU_435,
    );
    let usable = match (&pmu_start, mask_values.gpu_5308) {
        (Ok(start), Some(gpu_5308)) if start.failed.is_none() => {
            let mut flags = lsfm::Acr {
                byte_37b: acr.byte_37b,
                byte_37c: acr.byte_37c,
                byte_391: acr.byte_391,
                ..lsfm::GV100_ACR
            };
            let pmu = lsfm::Pmu {
                word_d8c: lsfm::GV100_PMU_D8C,
                byte_43c: start.byte_43c,
                instance_first: lsfm::instance_first(gpu_5308),
            };
            let enabled = lsfm::acr_pre_init_locked(&mut flags, Some(&pmu)).unwrap_or(false);
            acr.byte_37b = flags.byte_37b;
            enabled
        }
        _ => false,
    };
    notes.note(
        NOTE_ACR_BYTES,
        [
            acr.byte_37b,
            acr.byte_37c,
            acr.byte_37f,
            acr.byte_385,
            acr.byte_386,
            acr.byte_38b,
            acr.byte_38e,
            acr.byte_38f,
            acr.byte_390,
            acr.byte_391,
            acr.byte_529,
        ]
        .iter()
        .enumerate()
        .fold(0, |bits, (index, set)| bits | u32::from(*set) << index),
    );
    Ok((acr, usable))
}

/// What `execute` takes: references and small values only.
pub(crate) struct Prepared<'a> {
    pub(crate) pack: &'a Pack<'a>,
    pub(crate) buffers: &'a Buffers,
    /// Scratch bytes of the composer, the load and the unload.
    pub(crate) sizes: (usize, usize, usize),
    pub(crate) records: &'a [EngineRecord],
    pub(crate) software: &'a Software,
    pub(crate) words: providers::FeatureWords,
    pub(crate) gpu_6d41: bool,
    pub(crate) extra: &'a Extra,
    pub(crate) acr: inputs::AcrBytes,
    pub(crate) plan: &'a bar2_setup::Plan,
    pub(crate) store: Option<u64>,
    pub(crate) placed: Placed,
    /// PCI command and status at entry.
    pub(crate) command: u32,
    /// OBJLSFM+198 as level 5 computes it, when a level above asked for it.
    pub(crate) lsfm_198: Option<u32>,
}

impl<'a> Prepared<'a> {
    /// The composed region image.
    pub(crate) fn region_image(&self) -> &'a [u8] {
        // Written by `compose` before any level above is called; nothing
        // writes it afterwards.
        unsafe { &*slice(&self.buffers.composed, REGION_BYTES) }
    }
    /// The unpacking workspace of the level.
    /// # Safety
    /// No other reference to the workspace is alive: the caller is a level
    /// above, called between the steps of this one.
    pub(crate) unsafe fn workspace(&self) -> &'a mut Workspace {
        unsafe { &mut *self.buffers.workspace.pointer.cast::<Workspace>().as_ptr() }
    }
}

/// Level 8. `plan` is the bound BAR2 space of level 4, `store` the address
/// the placement gives the MemorySystem+13c8 allocation, `heap` the heap
/// model after the runlist buffers of level 6 and `placed` the regions
/// `place_first` put before them.
#[inline(never)]
pub(crate) fn run(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    firmware: &Result<LoadedPack, firmware_pack::Error>,
    plan: &bar2_setup::Plan,
    store: Option<u64>,
    heap: placement::InternalHeap<4>,
    placed: Option<Placed>,
    while_loaded: Option<&mut dyn WhileLoaded>,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let notes = Notes(pci);
    let mut missing = 0u32;
    let mut refuse = |input: u32| {
        notes.note(NOTE_UNRESOLVED, input);
        missing += 1;
    };
    let pack = match firmware {
        Ok(loaded) => loaded.pack().ok(),
        Err(firmware_pack::Error::Request(error)) => {
            notes.note(NOTE_FIRMWARE, *error as u32);
            None
        }
        Err(firmware_pack::Error::Format(_)) => None,
    };
    let records = pack.as_ref().map_or(0, |pack| {
        u32::from(acr_load::records_present(pack))
            | u32::from(acr_unload::records_present(pack)) << 1
    });
    notes.note(NOTE_RECORDS, records);
    if placed.is_none() {
        refuse(UNRESOLVED_PLACEMENT);
    }

    // Software inputs: the retained GPU image and the registry.
    let mut mask_values = MaskValues::empty();
    let software: Software = nvdec_bringup::software(lease, guard, &mut mask_values)?;
    let extra = extra(lease, guard)?;
    if mask_values.status != NvStatus::OK
        || software.overrides.is_err()
        || extra.location_override.is_err()
    {
        refuse(UNRESOLVED_SOFTWARE);
    }
    if extra.location_override == Ok(true) {
        refuse(UNRESOLVED_INSTANCE_LOCATION);
    }
    if matches!(extra.check.word_69e4, 1 | 3)
        || software.gpu_914
        || extra.gpu_91d
        || extra.gpu_97c
        || software.gpu_4de4 & 0xff != 0
        || extra.gpu_e00 != 0
        || software.gpu_cac <= 0x1f
        || software.gpu_de0 >> 20 != GV100_BOOT0 >> 20
        || inputs::gpu_check(extra.check) != Ok((NvStatus::OK, None))
    {
        refuse(UNRESOLVED_GPU_STATE);
    }
    let (acr, usable) = acr_bytes(guard, &notes, &software, &mask_values)?;
    if !usable || acr.byte_37b {
        refuse(UNRESOLVED_ACR_DISABLED);
    }
    if acr.byte_391
        || acr.byte_38b
        || acr.byte_390
        || acr.byte_529
        || !acr.byte_37f
        || !acr.byte_386
    {
        refuse(UNRESOLVED_ACR_CONFIGURATION);
    }

    // Engine state: SEC2 enabled in PMC.
    let pmc = guard.read(PMC_ENABLE)?;
    if pmc & PMC_SEC2 == 0 {
        refuse(UNRESOLVED_ENGINE_STATE);
    }

    // Storage. The sizes come from the container.
    let sizes = pack.as_ref().and_then(|pack| {
        Some((
            wpr_blob::gv100_scratch_bytes(pack).ok()?,
            acr_load::scratch_bytes(pack).ok()?,
            acr_unload::scratch_bytes(pack).ok()?,
        ))
    });
    let buffers = sizes.and_then(|sizes| Buffers::allocate(sizes));
    if buffers.is_none() || records != 3 {
        refuse(UNRESOLVED_STORAGE);
    }
    let published = buffers.as_ref().and_then(|buffers| {
        nvdec_bringup::engine_records(&buffers.cache, &buffers.topology, guard, software.gpu)
    });
    if published.is_none() {
        refuse(UNRESOLVED_ENGINE_TABLE);
    }
    let (Some(pack), Some(buffers), Some(sizes), Some(published), Some(placed), Ok(overrides), 0) = (
        pack.as_ref(),
        buffers.as_ref(),
        sizes,
        published.as_ref(),
        placed,
        software.overrides.as_ref(),
        missing,
    ) else {
        notes.note(NOTE_STAGE, STAGE_REFUSED);
        return Err(-95);
    };
    // Only a level above reads the mask; level 8 makes no access for it.
    let lsfm_198 = match &while_loaded {
        Some(_) => nvdec_bringup::lsfm_mask(guard, &notes, &software, &mask_values, pack).ok(),
        None => None,
    };
    let command = guard.read(PCI_COMMAND)?;
    notes.note(NOTE_PCI_ENTRY, command);
    execute(
        guard,
        heap,
        &Prepared {
            pack,
            buffers,
            sizes,
            records: published.records(),
            software: &software,
            words: overrides.words,
            gpu_6d41: overrides.gpu_6d41,
            extra: &extra,
            acr,
            plan,
            store,
            placed,
            command,
            lsfm_198,
        },
        while_loaded,
    )
}

/// The image of the region, from the registers the original reads when it
/// composes it (OBJLSFM InitLocked), into the storage of `prepared`.
#[inline(never)]
fn compose<'a>(
    guard: &mut LockedGpuRegisters,
    prepared: &Prepared<'a>,
    used: &mut wpr_blob::Gv100Inputs,
) -> Result<Option<&'a wpr_blob::Composed>, i32> {
    used.region_base = prepared.placed.primary.address;
    used.pmu_debug_word = guard.read(flcn::REG_10AC08)?;
    used.nvdec_select_word = if prepared
        .records
        .iter()
        .any(|record| record.descriptor() == flcn::NVDEC_ENGINE)
    {
        Some(guard.read(flcn::REG_21644)?)
    } else {
        None
    };
    used.pmu_hwcfg = guard.read(acr_load::PMU_BASE + FALCON_HWCFG)?;
    used.sec2_hwcfg = guard.read(acr_load::SEC2_BASE + FALCON_HWCFG)?;
    let buffers = prepared.buffers;
    // Every allocation is exclusively owned until the level ends; zeroed
    // storage is a valid workspace (see its definition). The description is
    // written field by field: a value of its size must not be moved.
    let (workspace, image, scratch, composed) = unsafe {
        let composed = buffers
            .description
            .pointer
            .cast::<wpr_blob::Composed>()
            .as_ptr();
        (&raw mut (*composed).total_bytes).write(0);
        (&raw mut (*composed).count).write(0);
        (&raw mut (*composed).request.logical_bytes).write(0);
        (&raw mut (*composed).request.allocation_bytes).write(0);
        (&raw mut (*composed).request.alignment).write(0);
        (&raw mut (*composed).request.attributes).write([0, 0]);
        for index in 0..wpr_blob::MAX_CLIENTS {
            (&raw mut (*composed).clients[index]).write(black_box(None));
        }
        (
            &mut *buffers.workspace.pointer.cast::<Workspace>().as_ptr(),
            slice(&buffers.composed, REGION_BYTES),
            slice(&buffers.compose_scratch, prepared.sizes.0),
            &mut *composed,
        )
    };
    Ok(
        wpr_blob::compose_gv100_into(prepared.pack, used, workspace, scratch, image, composed)
            .ok()
            .map(|()| &*composed),
    )
}

/// The unload inputs of this device.
#[inline(never)]
pub(crate) fn unload_inputs(
    prepared: &Prepared<'_>,
    unload: &mut core::mem::MaybeUninit<acr_unload::Inputs>,
) {
    let (software, extra, acr) = (prepared.software, prepared.extra, prepared.acr);
    unload.write(acr_unload::Inputs {
        acr: acr_unload::AcrBytes {
            byte_37b: acr.byte_37b,
            byte_37f: acr.byte_37f,
            byte_38b: acr.byte_38b,
            byte_390: acr.byte_390,
            byte_391: acr.byte_391,
            ..acr_unload::AcrBytes::GV100
        },
        gpu: software.flags,
        gpu_91d: extra.gpu_91d,
        gpu_69e4: extra.check.word_69e4,
        // Read only with GPU+69e4 == 1, which the level refuses.
        gpu_22c0_1eb: false,
        gpu_914: software.gpu_914,
        gpu_252c: extra.gpu_252c,
        gpu_97c: extra.gpu_97c,
        gpu_4de4: software.gpu_4de4 & 0xff != 0,
        gpu_e00: extra.gpu_e00,
        gpu_997: extra.gpu_997,
        // OBJMC exists on this board (levels 1 and 3 run its bodies).
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: inputs::GV100_JTAG_108,
        lpwr_234: inputs::GV100_LPWR_234,
        memory_8ccf: inputs::GV100_MEMORY_8CCF,
        vbios_2d8: inputs::GV100_VBIOS_2D8,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(providers::GV100_OBJECT_22C8),
            gpu_6d41: prepared.gpu_6d41,
        },
        // The one place where the original's value is undefined: reserved
        // words and argc/argv of the boot loader's descriptor.
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    });
}

/// What the HS run reads from objects the level does not own.
fn run_inputs(prepared: &Prepared<'_>) -> acr_load::RunInputs {
    acr_load::RunInputs {
        properties: acr_load::Properties::GV100_CPU_COPY,
        gpu: prepared.software.flags,
        mc_present: true,
        gpu_91c: prepared.extra.gpu_91c,
        gpu_997: prepared.extra.gpu_997,
        gpu_1e70_108: inputs::GV100_JTAG_108,
        lpwr_234: inputs::GV100_LPWR_234,
        // Framebuffer: GPU+5308 bits 23:22 are 3 without a registry
        // override (`_nv030827rm`; transcript line 141146).
        instance_space: acr_load::SPACE_FRAMEBUFFER,
        stale: [0; 3],
        max_imem_words: MAX_IMEM_WORDS,
    }
}

/// After a load that did not return 0: SEC2 must not be able to set a region
/// after the regions were sampled. A halted SEC2 cannot; one that is not
/// halted (the halt wait timed out, or a provider stopped the launch after
/// the CPU start) is stopped with the disable phase of its own reset.
/// Returns whether SEC2 is neither halted nor confirmed stopped.
#[inline(never)]
fn stop_running_sec2(io: &mut AcrIo<'_>, prepared: &Prepared<'_>) -> bool {
    let quiet = |value: u32| value & flcn::CPUCTL_HALTED != 0 || value >> 20 == 0xbad;
    if io
        .register_read(SEC2_CPUCTL)
        .is_ok_and(|value| value & flcn::CPUCTL_HALTED != 0)
    {
        return false;
    }
    let before = io.register_read(PMC_ENABLE);
    let mut sec2 = acr_load::gv100_sec2(prepared.software.gpu_de0);
    let stopped = acr_load::stop_sec2(io, &mut sec2, &run_inputs(prepared)).is_ok();
    let after = io.register_read(PMC_ENABLE);
    if let Ok(value) = after {
        io.notes.note(NOTE_SEC2_STOP_PMC, value);
    }
    let changed = matches!((before, after), (Ok(before), Ok(after)) if before != after);
    // A disabled engine answers its registers with the PRI error word.
    let silent = io.register_read(SEC2_CPUCTL).is_ok_and(quiet);
    io.notes.note(
        NOTE_SEC2_STOP,
        u32::from(stopped) | u32::from(changed) << 1 | u32::from(silent) << 2,
    );
    !(stopped && silent)
}

/// The load with its logged results.
#[inline(never)]
fn setup_flush_page(io: &mut AcrIo<'_>) {
    if let Ok(found) = io.register_read(inputs::FLUSH_ADDRESS_REGISTER) {
        if let Some(memory) = io.system_memory(inputs::FLUSH_BYTES) {
            let bus_addr = memory.1.address;
            if io
                .register_write(
                    inputs::FLUSH_ADDRESS_REGISTER,
                    (bus_addr >> inputs::FLUSH_ADDRESS_SHIFT) as u32,
                )
                .is_ok()
            {
                io.flush_saved = Some(found);
                io.flush = Some(memory);
                io.flush_address = Some(bus_addr);
                io.notes.note(NOTE_FLUSH_SAVED, found);
                io.notes.note(
                    NOTE_FLUSH_PAGE,
                    (bus_addr >> inputs::FLUSH_ADDRESS_SHIFT) as u32,
                );
            } else {
                io.system_release(memory);
            }
        }
    }
}

#[inline(never)]
fn load_step(
    io: &mut AcrIo<'_>,
    prepared: &Prepared<'_>,
    composed: &wpr_blob::Composed,
    used: &wpr_blob::Gv100Inputs,
) -> Result<NvStatus, acr_load::Error> {
    let (software, buffers) = (prepared.software, prepared.buffers);
    // Exclusively owned storage, as in `compose`.
    let (workspace, image, scratch, copy) = unsafe {
        (
            &mut *buffers.workspace.pointer.cast::<Workspace>().as_ptr(),
            &*slice(&buffers.composed, REGION_BYTES),
            slice(&buffers.load_scratch, prepared.sizes.1),
            slice(&buffers.copy, REGION_BYTES),
        )
    };
    // What the first step of the load tests (`acr_load::pmu_slot_2f8`).
    for (code, register) in [
        (NOTE_PMU_CPUCTL_BEFORE, PMU_CPUCTL),
        (NOTE_PMU_SCTL_BEFORE, PMU_SCTL),
        (NOTE_SCRATCH1_BEFORE, SCRATCH1),
        (NOTE_SCRATCH5_BEFORE, SCRATCH5),
        (NOTE_SCRATCH6_BEFORE, SCRATCH6),
    ] {
        if let Ok(value) = io.register_read(register) {
            io.notes.note(code, value);
        }
    }
    let result = run_load(
        io,
        &buffers.services,
        &LoadParts {
            plan: prepared.plan,
            store: prepared.store,
            pack: prepared.pack,
            image,
            composed,
            used,
            run: run_inputs(prepared),
            gpu_de0: software.gpu_de0,
        },
        workspace,
        scratch,
        copy,
    );
    io.notes.note(NOTE_LOAD_STATUS, status_code(&result));
    if let Err(acr_load::Error::Unsupported(variant)) = &result {
        io.notes
            .note(NOTE_LOAD_UNSUPPORTED, unsupported_code(*variant));
    }
    for (code, register) in [
        (NOTE_SEC2_CPUCTL, SEC2_CPUCTL),
        (NOTE_SEC2_MAILBOX0, SEC2_MAILBOX0),
        (NOTE_SEC2_MAILBOX1, SEC2_MAILBOX1),
        (NOTE_PMU_CPUCTL, PMU_CPUCTL),
        (NOTE_SCRATCH1_AFTER, SCRATCH1),
        (NOTE_SCRATCH6_AFTER, SCRATCH6),
    ] {
        if let Ok(value) = io.register_read(register) {
            io.notes.note(code, value);
        }
    }
    log_regions(io, NOTE_AFTER_LOAD);
    result
}

/// The workspace and the scratch of a launch on the PMU.
/// # Safety
/// Nothing else refers to either while the result lives.
unsafe fn unload_buffers<'a>(prepared: &Prepared<'a>) -> (&'a mut Workspace, &'a mut [u8]) {
    let buffers = prepared.buffers;
    // SAFETY: `Buffers::allocate` sized and aligned both; the caller has them alone.
    unsafe {
        (
            &mut *buffers.workspace.pointer.cast::<Workspace>().as_ptr(),
            slice(&buffers.unload_scratch, prepared.sizes.2),
        )
    }
}

/// The unload with its logged results.
#[inline(never)]
fn unload_step(
    io: &mut AcrIo<'_>,
    prepared: &Prepared<'_>,
    unload: &acr_unload::Inputs,
    falcon: &mut acr_unload::PmuFalcon,
) -> (Result<NvStatus, acr_load::Error>, bool) {
    // SAFETY: exclusively owned storage, as in `compose`.
    let (workspace, scratch) = unsafe { unload_buffers(prepared) };
    let mut state = acr_unload::PmuState::default();
    let result = run_unload(io, prepared.pack, workspace, scratch, unload, falcon, &mut state);
    io.notes.note(NOTE_UNLOAD_STATUS, status_code(&result));
    if let Err(acr_load::Error::Unsupported(variant)) = &result {
        io.notes
            .note(NOTE_UNLOAD_UNSUPPORTED, unsupported_code(*variant));
    }
    for (code, register) in [
        (NOTE_PMU_MAILBOX0, PMU_MAILBOX0),
        (NOTE_PMU_CPUCTL_AFTER, PMU_CPUCTL),
    ] {
        if let Ok(value) = io.register_read(register) {
            io.notes.note(code, value);
        }
    }
    log_regions(io, NOTE_AFTER_UNLOAD);
    let stopped = state.stop_confirmed && result == Ok(NvStatus::OK);
    // Stock divergence SD-116: the rule of the PMU mappings. The PMU may
    // still fetch an image left here, so `cleanup` keeps it.
    if !state.dma_addresses_published || pmu_unload::cleanup_may_release_mappings(stopped, false) {
        if let Some(memory) = io.image.take() {
            io.system_release(memory);
        }
    }
    (result, stopped)
}

/// The PMU after `hand_back_fan`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(nv_rs_edu_guest, allow(dead_code))]
enum Preos {
    /// Not started: the PMU is as the unload left it.
    Off,
    /// The image is up. From there on it makes no system memory access.
    Up,
    /// Started, but not seen up: it may still read system memory.
    Unconfirmed,
}

/// Gives the fan back to the card: PMU PostUnload `_nv052515rm`, which starts the ROM's PreOS image
/// on any board. Only after a confirmed PMU stop. A failure is only noted (a1acb9). See SD-141.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn hand_back_fan(
    io: &mut AcrIo<'_>,
    prepared: &Prepared<'_>,
    inputs: &acr_unload::Inputs,
    falcon: &mut acr_unload::PmuFalcon,
    pmu_stopped: bool,
) -> Preos {
    if !pmu_stopped {
        return Preos::Off;
    }
    // What `gv100_start_preos` leaves to its caller (a1ab90, a1abb0); our suspend and no flush page (SD-141).
    let caller_skips = prepared.extra.gpu_90e || prepared.software.gpu_4de4 != 0;
    if caller_skips || io.registers.suspending() || io.flush_address.is_none() {
        io.notes.note(NOTE_PREOS_START, PREOS_SKIPPED);
        return Preos::Off;
    }
    let staged = match crate::devinit_bringup::StagedPreos::read(io.registers) {
        Ok(staged) => staged,
        Err(errno) => {
            io.notes.note(NOTE_PREOS_START, errno as u32);
            return Preos::Off;
        }
    };
    // SAFETY: exclusively owned storage, as in `compose`; the unload is done with it.
    let (workspace, scratch) = unsafe { unload_buffers(prepared) };
    let mut state = acr_unload::PmuState::default();
    let result = acr_unload::gv100_start_preos(
        io, prepared.pack, workspace, scratch, falcon, &mut state, inputs, &staged.descriptor,
    );
    let status = match &result {
        Ok(None) => PREOS_SKIPPED,
        Ok(Some(status)) => status.0,
        Err(error) => error_code(error),
    };
    io.notes.note(NOTE_PREOS_START, status);
    let preos = if !state.dma_addresses_published {
        Preos::Off
    } else if status == 0 && preos_up(io) {
        Preos::Up
    } else {
        Preos::Unconfirmed
    };
    if preos == Preos::Unconfirmed {
        io.flush_saved = None; // A late image may flush: `0x100c10` stays on the kept page.
    } else {
        // SAFETY: the PMU never got the addresses, or runs the image from its own memory.
        unsafe { staged.release() };
    }
    preos
}

/// Waits for the started image to report itself: field 15:12 of scratch 6 is 1 and MAILBOX0
/// bit 8, which the start cleared, is set again. The image does both after its last transfer.
#[cfg(not(nv_rs_edu_guest))]
fn preos_up(io: &mut AcrIo<'_>) -> bool {
    let deadline = io.timeout(PREOS_WAIT_US);
    loop {
        let expired = AcrIo::expired(deadline) != NvStatus::OK;
        let [mailbox, scratch] = [PMU_MAILBOX0, SCRATCH6].map(|at| io.register_read(at).unwrap_or(u32::MAX));
        let up = ![mailbox, scratch].into_iter().any(nv_rs_core::gpu::bar0_poll::is_pri_fault_word)
            && mailbox & 0x100 != 0
            && scratch >> 12 & 0xf == acr_load::PMU_STATE_RUNNING;
        if up || expired {
            io.notes.note(NOTE_PREOS_MAILBOX0, mailbox);
            io.notes.note(NOTE_PREOS_SCRATCH6, scratch);
            return up;
        }
        // SAFETY: a bounded busy wait.
        unsafe { nv_rs_os_busy_us(100) };
    }
}

/// The flush register, bus mastering as found, then the flush page, then the
/// DMA context. Returns the bits of `NOTE_CLEANUP`.
///
/// Order and rule (review finding F2): the flush page does not go back to the
/// kernel while the device could still write it. Bus mastering is turned off
/// and read back first; the page is freed when that is confirmed, or when the
/// PMU reads as halted or runs the PreOS image, which leaves system memory
/// alone. Otherwise it is kept and `NOTE_LEAKED` says so.
///
/// Stock divergence SD-116: an unload image `unload_step` left and retained
/// PMU mappings stay allocated even with bus mastering confirmed off, because
/// the next open turns it on before it resets the PMU. A DMA context that
/// holds either is never closed by force.
///
/// Stock divergence SD-141: a PreOS image that was not seen up keeps bus mastering, the flush page
/// and its address in the register. The context then stays open on purpose, which counts as done.
#[inline(never)]
fn cleanup(io: &mut AcrIo<'_>, command: u32, pmu_mappings_retained: bool, preos: Preos) -> u32 {
    let pci = io.registers.pci_token();
    let mut done = 0;
    let restored = match io.flush_saved {
        Some(found) => io
            .register_write(inputs::FLUSH_ADDRESS_REGISTER, found)
            .is_ok(),
        None => true,
    };
    if restored {
        done |= 1;
    }
    let found_on = command & PCI_BUS_MASTER != 0 || preos == Preos::Unconfirmed;
    let mastering_off = !found_on
        && unsafe { nv_rs_pci_bus_master(pci, false) } == 0
        && io
            .register_read(PCI_COMMAND)
            .is_ok_and(|value| value & PCI_BUS_MASTER == 0);
    if found_on || mastering_off {
        done |= 2;
    }
    let reach = Reach {
        mastering_off,
        falcons_stopped: preos == Preos::Up
            || preos == Preos::Off
                && io
                    .register_read(PMU_CPUCTL)
                    .is_ok_and(|value| value & flcn::CPUCTL_HALTED != 0),
        // No Falcon mapping of the flush page exists.
        unmapped: true,
    };
    let free = level_guard::dma_release(reach) == Release::Free;
    let image_kept = io.image.take().is_some();
    let mut leaked = u32::from(image_kept);
    if let Some(memory) = io.flush.take() {
        // The register must no longer hold the page's address, unless
        // nothing can use the address any more.
        if free && (restored || mastering_off) {
            io.system_release(memory);
        } else {
            leaked |= 2;
        }
    }
    if let Some(mut dma) = io.dma.take() {
        if dma.close_in_place().is_ok() {
            done |= 4;
        } else if mastering_off && !pmu_mappings_retained && !image_kept {
            // Allocations are still held, none of them by the PMU. With bus
            // mastering off the device cannot reach them.
            match unsafe { dma.force_close() } {
                Ok(freed) => io.notes.note(NOTE_FORCED_CLOSE, freed),
                Err(_) => leaked |= 4,
            }
        } else {
            leaked |= 4;
        }
        if leaked & 4 != 0 {
            // Reported by the context's drop as well; the memory and the
            // PCI reference stay.
            drop(dma);
        }
    }
    if preos == Preos::Unconfirmed {
        done |= 4;
        leaked |= 8;
    }
    if leaked != 0 {
        io.notes.note(NOTE_LEAKED, leaked);
    }
    io.notes.note(NOTE_CLEANUP, done);
    if let Ok(command) = io.register_read(PCI_COMMAND) {
        io.notes.note(NOTE_PCI_END, command);
    }
    done
}

/// The executing part of the level: every input is present.
#[inline(never)]
fn execute(
    guard: &mut LockedGpuRegisters,
    heap: placement::InternalHeap<4>,
    prepared: &Prepared<'_>,
    mut while_loaded: Option<&mut dyn WhileLoaded>,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let notes = Notes(pci);
    let mut used = wpr_blob::Gv100Inputs {
        region_base: 0,
        pmu_debug_word: 0,
        nvdec_select_word: None,
        pmu_hwcfg: 0,
        sec2_hwcfg: 0,
    };
    let Some(composed) = compose(guard, prepared, &mut used)? else {
        notes.note(NOTE_UNRESOLVED, UNRESOLVED_IMAGE);
        notes.note(NOTE_STAGE, STAGE_REFUSED);
        return Err(-95);
    };
    // The level above decides, before anything is written, whether it can
    // run and be torn down; it logs its own reason.
    if let Some(level) = while_loaded.as_mut() {
        if !level.prepare(guard, prepared, composed) {
            notes.note(NOTE_STAGE, STAGE_REFUSED);
            return Err(-95);
        }
    }

    // System memory and bus mastering for the unload, before anything is
    // started: the load must not run when the unload could not.
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, DMA_BITS) }.ok();
    let mastering = dma.is_some() && unsafe { nv_rs_pci_bus_master(pci, true) } == 0;
    if let Ok(command) = guard.read(PCI_COMMAND) {
        notes.note(NOTE_PCI_MASTER, command);
    }
    if !mastering {
        // (Review finding F7.) Nothing was allocated, so a context that was
        // created closes here instead of being dropped open; bus mastering
        // goes back to what it was in case the call changed it and failed.
        if let Some(mut unused) = dma.take() {
            if prepared.command & PCI_BUS_MASTER == 0 {
                let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
            }
            if unused.close_in_place().is_err() {
                notes.note(NOTE_LEAKED, 4);
            }
        }
    }
    let Some(dma) = dma else {
        notes.note(NOTE_UNRESOLVED, UNRESOLVED_SYSTEM_MEMORY);
        notes.note(NOTE_STAGE, STAGE_REFUSED);
        return Err(-95);
    };
    let mut unload = core::mem::MaybeUninit::uninit();
    unload_inputs(prepared, &mut unload);
    // Written completely by `unload_inputs`.
    let unload = unsafe { unload.assume_init_ref() };

    let mut io = AcrIo {
        registers: guard,
        notes: Notes(pci),
        default_us: prepared.software.default_us,
        deadline_ns: 0,
        gpu_cac: prepared.software.gpu_cac,
        records: prepared.records,
        words: prepared.words,
        record: providers::FeatureRecord::default(),
        check: prepared.extra.check,
        gpu_e00: prepared.extra.gpu_e00,
        heap,
        placed: prepared.placed,
        granted: [None, None, None, None, None, None, None, None],
        dma: Some(dma),
        image: None,
        flush: None,
        flush_address: None,
        flush_saved: None,
        service: 0,
    };

    // Program a live coherent DMA sysmem flush page in `NV_PFB_FBHUB_PCIE_FLUSH_SYSMEM_ADDR`
    // (`0x100c10`) before ACR load and keep it mapped through runtime and ACR unload (restored
    // and released in `cleanup()`). On strict-IOMMU hosts (without `iommu=pt`), a stale unmapped
    // IOVA left in `0x100c10` causes DMAR read faults on every `SYS_MEMBAR` / `NV_UFLUSH_FB_FLUSH`.
    setup_flush_page(&mut io);

    // The gate: with region 1 already set the original does not load, it
    // clears (OBJACR PreInitLocked). So does this level.
    let set_at_entry = acr_unload::region_set(&mut io, unload.acr).unwrap_or(true);
    notes.note(NOTE_SET_AT_ENTRY, u32::from(set_at_entry));
    let load_result = if set_at_entry {
        None
    } else {
        Some(load_step(&mut io, prepared, composed, &used))
    };

    // (Review finding F1.) A load that did not return zero — or a lingering
    // WPR region already set at entry — may have left SEC2 running; stop it
    // before sampling regions and running ACR unload.
    let sec2_unconfirmed = (set_at_entry
        || matches!(&load_result, Some(result) if *result != Ok(NvStatus::OK)))
        && stop_running_sec2(&mut io, prepared);

    // The unload: always after a load that returned zero, and after any
    // other outcome when a region reads as set.
    let set_after_load = any_region_set(&mut io);
    notes.note(NOTE_SET_AFTER_LOAD, u32::from(set_after_load));
    let loaded = matches!(load_result, Some(Ok(NvStatus::OK)));
    // The PMU Falcon as its configuration functions leave it on a GV100
    // (reports/gpu-acr-unload-validation.json: +3aa set, the others clear).
    let mut falcon = acr_unload::PmuFalcon {
        byte_3aa: true,
        ..acr_unload::PmuFalcon::default()
    };
    // The level above, only on the state the original has there: the load
    // returned zero and the regions read as set.
    let mut level = while_loaded.filter(|_| loaded && set_after_load && !set_at_entry);
    if let Some(level) = level.as_deref_mut() {
        level.run(&mut io, prepared, composed, &used, &mut falcon);
    }
    let mut unload_report = if level_guard::unload_due(set_at_entry, loaded, set_after_load) {
        Some(unload_step(&mut io, prepared, unload, &mut falcon))
    } else {
        None
    };
    let mut still_set = any_region_set(&mut io);
    if still_set && unload_report.is_none() {
        // A region reads as set although none did after the load.
        unload_report = Some(unload_step(&mut io, prepared, unload, &mut falcon));
        still_set = any_region_set(&mut io);
    }
    let pmu_stopped = unload_report.as_ref().is_some_and(|report| report.1);
    let pmu_mappings_retained =
        level.is_some_and(|level| level.after_unload(&mut io, prepared, pmu_stopped));
    let unload_result = unload_report.map(|report| report.0);
    let unload_failed = matches!(&unload_result, Some(result) if *result != Ok(NvStatus::OK));
    let mut regions = Regions {
        sec2_unconfirmed,
        set_after_unload: still_set,
        unload_failed,
        set_at_end: false,
    };
    if regions.alarm() {
        notes.note(NOTE_ALARM, REGIONS_STILL_SET);
    }
    if io.service != 0 {
        notes.note(NOTE_SERVICE, io.service);
    }
    #[cfg(not(nv_rs_edu_guest))]
    let preos = hand_back_fan(&mut io, prepared, unload, &mut falcon, pmu_stopped);
    #[cfg(nv_rs_edu_guest)]
    let preos = Preos::Off;
    let cleaned = cleanup(&mut io, prepared.command, pmu_mappings_retained, preos);
    // The last access of the level: the regions once more. Nothing can
    // unlock them from here (the image and bus mastering are gone), so a
    // region that reads as set now is the alarm and a failed level.
    regions.set_at_end = any_region_set(&mut io);
    notes.note(NOTE_SET_AT_END, u32::from(regions.set_at_end));
    if regions.set_at_end && !still_set && !unload_failed && !sec2_unconfirmed {
        notes.note(NOTE_ALARM, REGIONS_STILL_SET);
    }

    let refused = |result: &Result<NvStatus, acr_load::Error>| {
        matches!(
            result,
            Err(acr_load::Error::Provider(NvStatus::NOT_SUPPORTED))
                | Err(acr_load::Error::Unsupported(_))
        )
    };
    match (set_at_entry, &load_result, &unload_result) {
        _ if regions.alarm() => {
            notes.note(NOTE_STAGE, STAGE_FAILED);
            Err(-5)
        }
        // (Review finding F4.) An incomplete cleanup fails every outcome.
        _ if cleaned != 7 => {
            notes.note(NOTE_STAGE, STAGE_FAILED);
            Err(-5)
        }
        (true, _, Some(Ok(NvStatus::OK))) => {
            notes.note(NOTE_STAGE, STAGE_UNLOAD_ONLY);
            Ok(())
        }
        (false, Some(Ok(NvStatus::OK)), Some(Ok(NvStatus::OK))) if set_after_load => {
            notes.note(NOTE_STAGE, STAGE_COMPLETED);
            Ok(())
        }
        (false, Some(result), _) if refused(result) => {
            notes.note(NOTE_STAGE, STAGE_REFUSED);
            Err(-95)
        }
        _ => {
            notes.note(NOTE_STAGE, STAGE_FAILED);
            Err(-5)
        }
    }
}
