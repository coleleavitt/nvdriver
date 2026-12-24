//! GV100 Cold-POST / VBIOS Devinit on PMU (`_nv031121rm`, `_nv037435rm`,
//! `_nv000287rm`, `_nv000288rm`, `_nv000286rm` → `_nv052043rm`).
//!
//! The caller's normal-path admission requires scratch 0 bit 0 clear and
//! `read32(0x2240c)` bit 1 clear; this module then rechecks `0x2240c`. If that
//! posted bit is set (e.g., warm bare-metal boot), this is a strict no-op.
//! Otherwise it reads 256 KiB of PROM (`0x300000`), extracts signed Devinit HS
//! IMEM + DMEM/tables/scripts, packs them into two 32 KiB coherent DMA buffers,
//! and executes them on the PMU Falcon via `acr_unload::launch` (`_nv052043rm`).
use core::{ffi::c_void, mem, ptr::NonNull, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, BackendError, Backing, DeviceMapping},
    gpu::{
        acr_load::{self, DescriptorRequest},
        acr_unload, acr_wpr_region, bus_stage, clock_gating, clock_gating_providers as providers,
        firmware_unpack::Workspace,
        nvdec_hs_inputs as constructed,
        nvdec_hs_run::{self as flcn, GpuFlags},
        registers::RegisterIo,
        rom, rom_validate,
        vbios_devinit::{self, PascalDevinitChip, GV100_DEVINIT_PROM_BYTES},
    },
};

use nv_rs_core::gpu::timer::init as timer_init;

use crate::gpu::DevinitProgress;
use crate::{
    dma::LinuxDma,
    firmware_pack::LoadedPack,
    gpu::LockedGpuRegisters,
    rom_acquire::{read_acpi_rom_chunk, AcpiRomReadError},
};

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
}

const NOTE_STAGE: u32 = 0x4449_0001;
const NOTE_POST_REG: u32 = 0x4449_0002;
const NOTE_FB_RANGE: u32 = 0x4449_0003;
const NOTE_STATUS: u32 = 0x4449_0004;
/// Same code as the GV100-Stages timer note in `adapter_start.rs`, so a clean Pascal PTIMER
/// seed on this legacy path reads `0x00000000` and any failure reads `0x8000xxxx` in dmesg.
const NOTE_TIMER_INIT: u32 = 0x544d_0001;
const NOTE_ROM_SOURCE: u32 = 0x4449_0005;

const DMA_BUF_BYTES: usize = 0x8000;

fn pmu_cpuctl_is_halted(read: Result<u32, i32>) -> bool {
    read.is_ok_and(|word| {
        word != u32::MAX && word >> 20 != 0xbad && word & flcn::CPUCTL_HALTED != 0
    })
}

fn finish_gv100_devinit_dma(
    guard: &mut LockedGpuRegisters,
    dma: LinuxDma,
    code_backing: Backing,
    code_map: DeviceMapping,
    data_backing: Backing,
    data_map: DeviceMapping,
    dma_addresses_published: bool,
) -> Result<(), i32> {
    if !dma_addresses_published {
        return release_gv100_devinit_dma(dma, code_backing, code_map, data_backing, data_map);
    }
    let halted = pmu_cpuctl_is_halted(guard.read(acr_load::PMU_BASE + flcn::CPUCTL));
    if !halted {
        let pci = guard.pci_token();
        guard.retain_devinit_dma(dma);
        // SAFETY: `pci` came from the locked live GPU lease held by `guard`.
        unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 0x8000_0003) };
        return Err(-5);
    }

    release_gv100_devinit_dma(dma, code_backing, code_map, data_backing, data_map)
}

fn release_gv100_devinit_dma(
    mut dma: LinuxDma,
    code_backing: Backing,
    code_map: DeviceMapping,
    data_backing: Backing,
    data_map: DeviceMapping,
) -> Result<(), i32> {
    let _ = dma.unmap(&data_backing, &data_map);
    let _ = dma.release(&data_backing);
    let _ = dma.unmap(&code_backing, &code_map);
    let _ = dma.release(&code_backing);
    let _ = dma.close();
    Ok(())
}
const SCRATCH_BYTES: usize = 0x2000;
const MAX_IMEM_WORDS: u32 = 0x4000;
const PCI_COMMAND: u32 = 0x8_8004;
/// Apply the PR's normal-path scratch-0 and posted-bit admission checks.
///
/// The caller reads scratch 0 before 0x2240c. A BAR read error fails closed;
/// stock exposes no matching error channel, and all-ones has bit 0 set. Stock
/// can instead use cached GPU+0x929 when OBJVBIOS+0x1728 is set: cached 1 with
/// live scratch bit 0 clear can make stock skip while this gate admits, but
/// the only known writer sets that flag after the first `_nv000790rm` gate.
/// The unmodelled display refinement can only clear a live 1, so omitting it
/// can only refuse where stock launches. No hardware report observed 0x1580
/// on a cold card.
#[inline]
pub(crate) fn cold_post_needed(
    scratch0: Result<u32, i32>,
    post_reg: Result<u32, i32>,
) -> bool {
    matches!(scratch0, Ok(word) if word & 1 == 0)
        && matches!(
            post_reg
                .ok()
                .and_then(vbios_devinit::decode_devinit_posted_word),
            Some(false)
        )
}

pub(crate) fn cold_post_required(
    scratch0: Result<u32, i32>,
    post_reg: Result<u32, i32>,
    progress: DevinitProgress,
) -> bool {
    cold_post_needed(scratch0, post_reg) || progress == DevinitProgress::PostUnconfirmed
}

pub(crate) struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    pub(crate) fn alloc(len: usize) -> Option<Self> {
        let p = unsafe { nv_rs_clock_store_alloc(len) } as *mut u8;
        let ptr = NonNull::new(p)?;
        let mut buf = Self { ptr, len };
        for b in buf.as_mut_slice().iter_mut() {
            *b = core::hint::black_box(0);
        }
        Some(buf)
    }
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr() as *mut c_void) };
    }
}

struct DevinitIo<'a, R = LockedGpuRegisters> {
    guard: &'a mut R,
}

impl<R: RegisterIo> RegisterIo for DevinitIo<'_, R> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read32(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write32(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl<R: RegisterIo> clock_gating::Services for DevinitIo<'_, R> {
    fn feature_state(&mut self, _feature: u32, _descriptor: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn record_feature(
        &mut self,
        _feature: u32,
        _descriptor: u32,
        _flag: bool,
    ) -> Result<(), NvStatus> {
        Ok(())
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl<R: RegisterIo> flcn::Io for DevinitIo<'_, R> {
    type Timeout = u64;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        let mut clock = crate::clock::LinuxClock;
        // Default pre-compute Linux timeout from _nv049687.
        let duration = if microseconds == 0 {
            4_000_000_000
        } else {
            u64::from(microseconds) * 1000 + clock.tick_resolution_ns()
        };
        Ok(clock.monotonic_ns().saturating_add(duration))
    }
    fn timeout_check(&mut self, token: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        if crate::clock::LinuxClock.monotonic_ns() >= *token {
            Ok(flcn::TIMEOUT)
        } else {
            Ok(NvStatus::OK)
        }
    }
    fn fifo_lookup(&mut self, _: u32, _: u32, _: u32) -> Result<Result<u32, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Ok(constructed::GV100_VBIOS_SLOT_270)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl<R: RegisterIo> acr_wpr_region::Services for DevinitIo<'_, R> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl<R: RegisterIo> acr_load::Services for DevinitIo<'_, R> {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        _: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_allocate(&mut self, _: usize, _: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_free(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn descriptor_destroy(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn map(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn unmap(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_begin(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_end(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_to(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn store_words(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_from(&mut self, _: usize, _: u64, _: &mut [u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn fill(&mut self, _: usize, _: u8) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn os_flush(&mut self, _: usize, _: u64) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_buffer(&mut self, _: u64) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_create(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn instance_block_init(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn page_size(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_map(&mut self, _: usize, _: u64) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_unmap(&mut self, _: u64, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_238(&mut self, index: u32) -> Result<u32, NvStatus> {
        nv_rs_core::gpu::acr_inputs::vbios_slot_238(self, index)
    }
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        nv_rs_core::gpu::acr_inputs::vbios_slot_240(self, index, value)
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        // `_nv009524rm` -> `_nv028796rm` is the Falcon debug capture. The
        // existing PMU bring-up adapter records CPUCTL only; this cold path
        // has no capture sink, so preserve the documented no-op behavior.
        Ok(())
    }
    fn pmu_slot_2f8_status(&mut self, _: NvStatus) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl<R: RegisterIo> acr_unload::Services for DevinitIo<'_, R> {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn gp104_devinit_inputs() -> acr_unload::Inputs {
    acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: false,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: true,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    }
}

#[inline(never)]
pub(crate) fn cold_post_if_needed(
    guard: &mut LockedGpuRegisters,
    firmware: Option<&Result<LoadedPack, crate::firmware_pack::Error>>,
) -> Result<(), i32> {
    if guard.devinit_progress().get() == DevinitProgress::DmaRetained {
        return Err(-5);
    }
    let pci = guard.pci_token();
    let Ok(post_reg) = guard.read(vbios_devinit::REG_DEVINIT_COMPLETED) else {
        return Err(-5);
    };
    // Keep the existing stricter-than-stock refusal for failed reads and
    // all-ones/0xbad PRI-error words at 0x2240c: stock's helper exposes no read
    // error channel and tests bit 1 without filtering those words. No hardware
    // report has observed a 0xbad word at 0x2240c.
    match vbios_devinit::decode_devinit_posted_word(post_reg) {
        None => return Err(-5),
        Some(true) => {
            if guard.devinit_progress().get() == DevinitProgress::PostUnconfirmed {
                guard.devinit_progress().set(DevinitProgress::Idle);
            }
            return Ok(());
        }
        Some(false) => {}
    }
    let retrying_unconfirmed = guard.devinit_progress().get() == DevinitProgress::PostUnconfirmed;
    if retrying_unconfirmed {
        let scratch0 = guard.read(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE);
        if !cold_post_needed(scratch0, Ok(post_reg)) {
            return Err(-5);
        }
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 1) };
    let Some(Ok(loaded)) = firmware else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return setup_exit(retrying_unconfirmed);
    };
    let Ok(pack) = loaded.pack() else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return setup_exit(retrying_unconfirmed);
    };

    let Some(mut rom_buf) = HeapBuf::alloc(GV100_DEVINIT_PROM_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0002) };
        return setup_exit(retrying_unconfirmed);
    };
    let Some(mut code_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0003) };
        return setup_exit(retrying_unconfirmed);
    };
    let Some(mut data_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0004) };
        return setup_exit(retrying_unconfirmed);
    };
    let Some(mut scratch) = HeapBuf::alloc(SCRATCH_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0005) };
        return setup_exit(retrying_unconfirmed);
    };
    let Some(ws_buf) = HeapBuf::alloc(mem::size_of::<Workspace>()) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0006) };
        return setup_exit(retrying_unconfirmed);
    };

    // Read 256 KiB of PROM (0x300000..0x340000)
    let rom_slice = rom_buf.as_mut_slice();
    for (idx, chunk) in rom_slice.chunks_exact_mut(4).enumerate() {
        let Ok(w) = guard.read(rom::PROM_BASE + (idx as u32) * 4) else {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0007) };
            return setup_exit(retrying_unconfirmed);
        };
        chunk.copy_from_slice(&w.to_le_bytes());
    }

    let img = match vbios_devinit::parse_devinit_from_rom(rom_buf.as_slice()) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0008) };
            return setup_exit(retrying_unconfirmed);
        }
    };
    let packed = match vbios_devinit::pack_devinit_buffers(
        rom_buf.as_slice(),
        &img,
        code_stage.as_mut_slice(),
        data_stage.as_mut_slice(),
    ) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
            return setup_exit(retrying_unconfirmed);
        }
    };
    let code_size = packed.code_buf_size as usize;
    let data_size = packed.data_buf_size as usize;
    if code_size == 0 || code_size > DMA_BUF_BYTES || data_size == 0 || data_size > DMA_BUF_BYTES {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
        return setup_exit(retrying_unconfirmed);
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let Ok(mut dma) = (unsafe { LinuxDma::from_owned_pci(pci, 32) }) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000a) };
        return setup_exit(retrying_unconfirmed);
    };
    let Ok(code_backing) = dma.allocate(packed.code_buf_size as u64, 0x1000) else {
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000b) };
        return setup_exit(retrying_unconfirmed);
    };
    let Ok(code_map) = dma.map(&code_backing) else {
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000c) };
        return setup_exit(retrying_unconfirmed);
    };
    let Ok(data_backing) = dma.allocate(packed.data_buf_size as u64, 0x1000) else {
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000d) };
        return setup_exit(retrying_unconfirmed);
    };
    let Ok(data_map) = dma.map(&data_backing) else {
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000e) };
        return setup_exit(retrying_unconfirmed);
    };

    let dma_ready = unsafe {
        dma.write_backing(&code_backing, 0, &code_stage.as_slice()[..code_size])
            .is_ok()
    } && dma
        .sync_for_device(&code_backing, &code_map, 0, packed.code_buf_size as u64)
        .is_ok()
        && unsafe {
            dma.write_backing(&data_backing, 0, &data_stage.as_slice()[..data_size])
                .is_ok()
        }
        && dma
            .sync_for_device(&data_backing, &data_map, 0, packed.data_buf_size as u64)
            .is_ok();
    if !dma_ready {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000f) };
        return setup_exit(retrying_unconfirmed);
    }

    let desc = vbios_devinit::build_pmu_bl_desc(&packed, code_map.address, data_map.address);

    // Stock nv_pci_probe enables PCI bus mastering before any Falcon DMA.
    // On a cold-reset VFIO device, PCI_COMMAND_MASTER is still 0 here.
    let pci_cmd = guard.read(PCI_COMMAND).unwrap_or(u32::MAX);
    if pci_cmd == u32::MAX {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0010) };
        return setup_exit(retrying_unconfirmed);
    }
    let master_was_on = pci_cmd & 4 != 0;
    if !master_was_on && unsafe { nv_rs_pci_bus_master(pci, true) } != 0 {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0011) };
        return setup_exit(retrying_unconfirmed);
    }
    // _nv031068rm (GPU+0x780, called in _nv000283rm right before _nv000286rm).
    let _ = guard.write(0x1100, 0xe);
    let _ = guard.write(0x9084, 0);

    let inputs = acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: true,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: false,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(providers::GV100_OBJECT_22C8),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    };
    let mut flcn_state = acr_unload::PmuFalcon {
        byte_3a7: false,
        byte_3aa: false,
        byte_3af: false,
        byte_3b6: false,
        byte_3bb: false,
        byte_3be: false,
        byte_28c4: false,
    };
    let mut pmu_state = acr_unload::PmuState {
        saved_mailbox: None,
        byte_42f: false,
        word_f60: acr_unload::NO_IMAGE,
        dma_addresses_published: false,
        stop_confirmed: false,
    };
    let ws = unsafe { &mut *(ws_buf.ptr.as_ptr() as *mut Workspace) };
    let mut io = DevinitIo {
        guard,
    };
    let res = acr_unload::gv100_devinit_on_pmu(
        &mut io,
        &pack,
        ws,
        scratch.as_mut_slice(),
        &mut flcn_state,
        &mut pmu_state,
        &inputs,
        &desc,
    );
    let st = match res {
        Ok(s) => s.0,
        Err(_) => 0x8000_00ff,
    };
    let dma_addresses_published = pmu_state.dma_addresses_published;
    let post_after = io.guard.read(vbios_devinit::REG_DEVINIT_COMPLETED);
    let fb_after = io.guard.read(0x10_0ce0).unwrap_or(0);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_STATUS, st);
        nv_rs_bringup_note(pci, NOTE_POST_REG, post_after.unwrap_or(0));
        nv_rs_bringup_note(pci, NOTE_FB_RANGE, fb_after);
    }

    finish_gv100_devinit_dma(
        io.guard,
        dma,
        code_backing,
        code_map,
        data_backing,
        data_map,
        dma_addresses_published,
    )?;
    if st != 0
        || post_after
            .ok()
            .and_then(vbios_devinit::decode_devinit_posted_word)
            != Some(true)
    {
        if dma_addresses_published {
            guard.devinit_progress().set(DevinitProgress::PostUnconfirmed);
        }
        return Err(-5);
    }
    if retrying_unconfirmed {
        guard.devinit_progress().set(DevinitProgress::Idle);
    }
    Ok(())
}

fn setup_exit(retrying_unconfirmed: bool) -> Result<(), i32> {
    if retrying_unconfirmed {
        Err(-5)
    } else {
        Ok(())
    }
}

fn stage_devinit_dma(
    dma: &mut LinuxDma,
    bytes: &[u8],
) -> Result<(Backing, DeviceMapping), BackendError> {
    let length = bytes.len() as u64;
    let backing = dma.allocate(length, 0x1000)?;
    let mapping = match dma.map(&backing) {
        Ok(mapping) => mapping,
        Err(error) => {
            dma.release(&backing)?;
            return Err(error);
        }
    };
    let result = unsafe { dma.write_backing(&backing, 0, bytes) }
        .and_then(|()| dma.sync_for_device(&backing, &mapping, 0, length));
    if let Err(error) = result {
        dma.unmap(&backing, &mapping)?;
        dma.release(&backing)?;
        return Err(error);
    }
    Ok((backing, mapping))
}

/// The ROM's PreOS image (app 1) in a DMA context of its own, so that keeping it does not keep
/// the context of the ACR level.
#[allow(dead_code)] // The next change starts the image.
pub(crate) struct StagedPreos {
    dma: LinuxDma,
    pub(crate) descriptor: [u8; 0x54],
}

#[allow(dead_code)]
impl StagedPreos {
    /// Reads the image from the PROM and builds what the launcher wants. The PMU has to be
    /// stopped: a PROM read halts a running one. Err: an errno, -2 for a ROM without the image.
    #[inline(never)]
    pub(crate) fn read(guard: &mut LockedGpuRegisters) -> Result<Self, i32> {
        let first = guard.read(rom::PROM_BASE)?;
        let rom = read_prom_image(first, &mut |at| guard.read(at), &mut HeapBuf::alloc)?;
        let image = vbios_devinit::parse_preos_from_rom(rom.as_slice())
            .map_err(|_| -22)?
            .ok_or(-2)?;
        // Not shared with `gp104_cold_post`: after a failure there the GPU may have to keep the
        // context (`retain_devinit_dma`); a failure here always frees it.
        let mut code = HeapBuf::alloc(DMA_BUF_BYTES).ok_or(-12)?;
        let mut data = HeapBuf::alloc(DMA_BUF_BYTES).ok_or(-12)?;
        let (code, data) = (code.as_mut_slice(), data.as_mut_slice());
        let packed = vbios_devinit::pack_devinit_buffers(rom.as_slice(), &image, code, data)
            .map_err(|_| -22)?;
        let code = code.get(..packed.code_buf_size as usize).ok_or(-22)?;
        let data = data.get(..packed.data_buf_size as usize).ok_or(-22)?;
        // SAFETY: the lease behind `guard` is live, and its register lock is held.
        let dma = unsafe { LinuxDma::from_owned_pci(guard.pci_token(), 32) };
        let mut dma = dma.map_err(|error| error.0)?;
        let staged = stage_devinit_dma(&mut dma, code)
            .and_then(|code| Ok((code.1.address, stage_devinit_dma(&mut dma, data)?.1.address)));
        let mut staging = Self { dma, descriptor: [0; 0x54] };
        match staged {
            Ok((code, data)) => {
                staging.descriptor = vbios_devinit::build_preos_desc(&packed, image.entry, code, data);
                Ok(staging)
            }
            Err(error) => {
                // SAFETY: no address of this context was given to the device.
                unsafe { staging.release() };
                Err(error.0)
            }
        }
    }

    /// Frees the buffers. Dropping `self` instead keeps and reports them.
    /// # Safety
    /// The PMU never got their addresses, or can no longer use them.
    pub(crate) unsafe fn release(mut self) {
        // SAFETY: passed on to the caller; nothing else is in this context.
        let _ = unsafe { self.dma.force_close() };
    }
}

/// Minimal timer `Io` over the locked registers, for the legacy cold-post PTIMER seed only.
/// Only the GM107/Pascal branch of `initialize_locked_for_chip` runs here: `write_time` calls
/// `system_time` and writes `TIME_HI` then `TIME_LO`; it never reads `0x9430`, so `diagnostic`
/// is unreachable on this path and is intentionally a no-op (it must not emit a `544d00d0`).
struct LegacyTimerInit<'a> {
    registers: &'a mut LockedGpuRegisters,
    clock: crate::clock::LinuxClock,
}
impl RegisterIo for LegacyTimerInit<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}
impl timer_init::Io for LegacyTimerInit<'_> {
    fn system_time(&mut self) -> Result<timer_init::SystemTime, NvStatus> {
        Ok(self.clock.system_time())
    }
    fn diagnostic(&mut self, _event: timer_init::Diagnostic) -> Result<(), NvStatus> {
        Ok(())
    }
}

#[inline(never)]
fn run_gp104_devinit(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    descriptor: &[u8; 0x54],
    chip: PascalDevinitChip,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut io = DevinitIo {
        guard,
    };
    io.guard
        .devinit_progress()
        .set(DevinitProgress::LaunchIncomplete);
    // The chip was validated against PMC_BOOT_0 by gp104_runtime_vram before any
    // chip-specific register is programmed; GP107/GP108 take their stock sequence.
    let prepared = if chip.uses_gp107_sequence() {
        vbios_devinit::gp107_prepare_devinit(&mut io)
    } else {
        vbios_devinit::gp104_prepare_devinit(&mut io, false)
    };
    if prepared.is_err() {
        return Err(-5);
    }
    let mut falcon = acr_unload::PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..acr_unload::PmuFalcon::default()
    };
    let mut pmu = acr_unload::PmuState {
        word_f60: acr_unload::NO_IMAGE,
        ..acr_unload::PmuState::default()
    };
    let inputs = gp104_devinit_inputs();
    // Rank-1 PTIMER seed on the ACTUALLY EXECUTED GP107M cold-post path. `run_gp104_devinit` is
    // reached only from `gp104_runtime_vram`'s cold-post leg (`!posted || LaunchIncomplete`), i.e.
    // exactly when needs_cold_post holds, and only for the Pascal GP10x family. Stock 580.178.04
    // seeds `TIME_HI` (0x9410) then `TIME_LO` (0x9400) ~0.7 ms before the PMU Devinit launch and
    // reads NV_PTIMER_TIME_CTRL (0x9430) ZERO times; the GV100 `program_time` instead faults on the
    // 0x9430 read (0xbad00200) and never seeds, leaving PTIMER frozen for the Devinit delays that
    // follow (Blocker #3). Route ONLY a Pascal `PMC_BOOT_0` through the existing GM107 `write_time`
    // helper (no 0x9430 read); any other/unknown arch or a failed boot0 read leaves the sequence
    // untouched, so this cannot regress non-Pascal boards. The `544d0001` note makes it observable:
    // value 0x00000000 == a clean seed, 0x8000xxxx == an error.
    let pascal_boot0 = io
        .guard
        .read(0x0)
        .ok()
        .filter(|boot0| timer_init::uses_direct_time_seed(*boot0));
    if let Some(boot0) = pascal_boot0 {
        // Cold POST: the timer object is freshly constructed (busy 0, not started), so a fresh
        // selection reaches `write_time` exactly as stock seeds a not-yet-posted board.
        let selection = timer_init::Selection {
            gpu_90b: false,
            timer_24e: false,
            gpu_998: false,
            gpu_69e4: 0,
            gpu_e01: false,
        };
        let mut state = timer_init::InitState::from_owner(0);
        let seeded = {
            let mut timer_io = LegacyTimerInit {
                registers: &mut *io.guard,
                clock: crate::clock::LinuxClock,
            };
            timer_init::initialize_locked_for_chip(&mut timer_io, &mut state, &selection, boot0)
                .map(|executed| executed.status())
        };
        let value = match seeded {
            Ok(status) => status.0,
            Err(status) => 0x8000_0000 | status.0,
        };
        // SAFETY: `pci` is the token of the locked live GPU lease held by `guard` for the whole
        // of `run_gp104_devinit`; `nv_rs_bringup_note` is a fire-and-forget dmesg log against that
        // still-valid device (same invariant as the other `nv_rs_bringup_note` calls in this fn).
        unsafe { nv_rs_bringup_note(pci, NOTE_TIMER_INIT, value) };
    }
    let result = acr_unload::gp104_devinit_on_pmu(
        &mut io,
        pack,
        workspace,
        scratch,
        &mut falcon,
        &mut pmu,
        &inputs,
        descriptor,
    );
    let halted = pmu_cpuctl_is_halted(io.guard.read(acr_load::PMU_BASE + flcn::CPUCTL));
    let status = result.as_ref().map_or(0x8000_00ff, |status| status.0);
    unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, status) };
    if !halted {
        io.guard
            .devinit_progress()
            .set(DevinitProgress::DmaRetained);
        return Err(-5);
    }

    if status == 0 {
        io.guard.devinit_progress().set(DevinitProgress::BusPending);
    }
    let bus = finish_gp104_bus(io.guard);
    if status == 0 && bus.is_ok() {
        io.guard.devinit_progress().set(DevinitProgress::Idle);
        Ok(())
    } else {
        Err(-5)
    }
}

fn finish_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut mask = bus_stage::INTERRUPT_MASK_AT_CONSTRUCT;
    bus_stage::gp104_finish_devinit(
        &mut crate::adapter_start::McReset(guard),
        &mut mask,
        |location, address, detail| unsafe {
            for value in [location, address, detail] {
                nv_rs_bringup_note(pci, 0x4449_00d0, value);
            }
        },
    )
    .map_err(|_| -5)
}

fn reconcile_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    match guard.devinit_progress().get() {
        DevinitProgress::Fresh => {
            if !bus_stage::gp104_devinit_bus_ready(guard).map_err(|_| -5)? {
                finish_gp104_bus(guard)?;
            }
        }
        DevinitProgress::BusPending => finish_gp104_bus(guard)?,
        DevinitProgress::Idle => return Ok(()),
        _ => return Err(-5),
    }
    guard.devinit_progress().set(DevinitProgress::Idle);
    Ok(())
}

/// Captured VBIOS image backing (`BAR0 PROM` or `ACPI _ROM`) with exact valid byte length
/// and source tag so Devinit parsing applies NPDE rules strictly to ACPI captures while
/// keeping legacy PCIR-only translation for raw BAR0 PROM reads.
struct CapturedRom {
    buf: HeapBuf,
    len: usize,
    from_acpi: bool,
}

impl CapturedRom {
    fn as_slice(&self) -> &[u8] {
        &self.buf.as_slice()[..self.len]
    }

    fn from_acpi(&self) -> bool {
        self.from_acpi
    }
}

/// Reads `GV100_DEVINIT_PROM_BYTES` from BAR0 PROM (`0x300000`) starting from the
/// already-fetched first dword.
///
/// Payload dwords are intentionally NOT filtered for `u32::MAX` or `0xbad*`:
/// binary VBIOS payloads (x86 `0xba` opcodes, compressed UEFI GOP, signed HS
/// microcode, and erased `0xff` padding) legitimately contain both patterns
/// (matching `nv_rs_core::gpu::rom::PromSelection::capture` and the GV100 PROM
/// reader). BAR0/PRI aperture health is verified on fixed hardware registers
/// (`PMC_BOOT_0`, `PCI_COMMAND`), PCI transport errors propagate on every read,
/// and Devinit payload integrity is verified by `parse_devinit_from_rom` plus
/// PMU Falcon HS signature checks.
fn read_prom_image(
    first: u32,
    read_prom32: &mut impl FnMut(u32) -> Result<u32, i32>,
    alloc_buf: &mut impl FnMut(usize) -> Option<HeapBuf>,
) -> Result<CapturedRom, i32> {
    let mut buf = alloc_buf(GV100_DEVINIT_PROM_BYTES).ok_or(-12)?;
    let dst = buf.as_mut_slice();
    nv_rs_core::le::idx::put_u32(dst, 0, first);
    let mut index = 1usize;
    while index * 4 < dst.len() {
        let value = read_prom32(rom::PROM_BASE + (index as u32) * 4)?;
        nv_rs_core::le::idx::put_u32(dst, index * 4, value);
        index += 1;
    }
    Ok(CapturedRom {
        buf,
        len: GV100_DEVINIT_PROM_BYTES,
        from_acpi: false,
    })
}

#[inline(never)]
fn parse_devinit_for_source(
    bytes: &[u8],
    from_acpi: bool,
) -> Result<vbios_devinit::DevinitImage, vbios_devinit::Error> {
    if from_acpi {
        vbios_devinit::parse_devinit_from_acpi_rom(bytes)
    } else {
        vbios_devinit::parse_devinit_from_rom(bytes)
    }
}

#[inline(never)]
fn rom_has_devinit_payload(bytes: &[u8], from_acpi: bool) -> bool {
    parse_devinit_for_source(bytes, from_acpi)
        .is_ok_and(|img| vbios_devinit::devinit_packable(bytes, &img))
}

/// Captures the VBIOS image from BAR0 PROM (`0x300000`) when its first word carries a
/// PCI/NVIDIA expansion ROM signature (`0xaa55`, `0x4e56`, `0xbb77`), or falls back to
/// ACPI `_ROM` (`rom_acpi::CAPACITY`, 512 KiB) for Optimus mobile GPUs whose VBIOS is
/// not mapped in BAR0 PROM.
///
/// Steps the ACPI `_ROM` chunk size down (`4096 -> 2048 -> 1024 -> 512`) only on
/// `NvStatus(0xffff)` (`NV_ERR_GENERIC`, which stock `_nv049576rm` /
/// `nv_rs_rom_acpi_read` returns for short-read tails as well as `_ROM` evaluation
/// failures and malformed outputs) so complete non-4 KiB-aligned tails are captured
/// without truncation while every other `NvStatus` exits immediately without retry.
/// Declared PCI/NPDE image extents are validated via [`rom_validate::declared_extent`]
/// before accepting the capture (never treating `0xffff` alone as proof of EOF).
///
/// PCI transport errors (e.g. `-ENODEV` on removal) propagate immediately. If ACPI `_ROM`
/// is unavailable, incomplete, or passes structural validation without containing a
/// parseable Devinit image, falls back to BAR0 PROM whenever BAR0 word 0 is readable
/// non-zero data or the captured raw BAR0 PROM contains a parseable Devinit payload, so
/// both `NVGI`-prefixed and zero-prefixed raw PROM images remain usable by
/// `parse_devinit_from_rom`.
/// Returns `(rom, from_acpi)`.
fn capture_rom_prom_or_acpi_with_alloc(
    mut read_prom32: impl FnMut(u32) -> Result<u32, i32>,
    mut read_acpi_chunk: impl FnMut(u32, &mut [u8]) -> Result<(), AcpiRomReadError>,
    mut alloc_buf: impl FnMut(usize) -> Option<HeapBuf>,
) -> Result<(CapturedRom, bool), i32> {
    let first = read_prom32(rom::PROM_BASE)?;
    if rom_validate::is_image_signature(first & 0xffff) {
        return Ok((
            read_prom_image(first, &mut read_prom32, &mut alloc_buf)?,
            false,
        ));
    }
    let bar0_readable = first != 0 && first != u32::MAX && (first >> 20) != 0xbad;
    let mut acpi_oom = false;
    if let Some(mut buf) = alloc_buf(nv_rs_core::gpu::rom_acpi::CAPACITY) {
        let dst = buf.as_mut_slice();
        let mut off = 0usize;
        let mut step = 4096usize;
        while off < dst.len() && step >= 512 {
            let len = step.min(dst.len() - off);
            let off_u32 = u32::try_from(off).map_err(|_| -22)?;
            match read_acpi_chunk(off_u32, &mut dst[off..off + len]) {
                Ok(()) => {
                    off += len;
                    if !rom_validate::is_image_signature(u32::from(nv_rs_core::le::idx::u16(
                        dst, 0,
                    ))) {
                        break;
                    }
                    if let Some(extent) = rom_validate::declared_extent(&dst[..off]) {
                        if rom_has_devinit_payload(&dst[..extent], true) {
                            return Ok((
                                CapturedRom {
                                    buf,
                                    len: extent,
                                    from_acpi: true,
                                },
                                true,
                            ));
                        }
                        // Drop the payload-free 512 KiB ACPI buffer before attempting
                        // the 256 KiB BAR0 fallback allocation.
                        break;
                    }
                }
                Err(AcpiRomReadError::Transport(rc)) => return Err(rc),
                Err(AcpiRomReadError::Status(0xffff)) => step >>= 1,
                Err(AcpiRomReadError::Status(_)) => break,
            }
        }
    } else {
        acpi_oom = true;
    }
    let bar0 = read_prom_image(first, &mut read_prom32, &mut alloc_buf)?;
    if bar0_readable || rom_has_devinit_payload(bar0.as_slice(), false) {
        return Ok((bar0, false));
    }
    Err(if acpi_oom { -12 } else { -5 })
}

fn capture_rom_prom_or_acpi(
    read_prom32: impl FnMut(u32) -> Result<u32, i32>,
    read_acpi_chunk: impl FnMut(u32, &mut [u8]) -> Result<(), AcpiRomReadError>,
) -> Result<(CapturedRom, bool), i32> {
    capture_rom_prom_or_acpi_with_alloc(read_prom32, read_acpi_chunk, HeapBuf::alloc)
}

#[inline(never)]
fn capture_gp104_prom(guard: &mut LockedGpuRegisters) -> Result<CapturedRom, i32> {
    let pci = guard.pci_token();
    let (rom, from_acpi) = capture_rom_prom_or_acpi(
        |reg| guard.read(reg),
        |off, dst| {
            // SAFETY: `pci` is the live PCI token held by `guard`; `dst` is writable.
            unsafe { read_acpi_rom_chunk(pci, off, dst) }
        },
    )?;
    if !from_acpi {
        // Confirm BAR0/PRI health on fixed `PMC_BOOT_0` after the 256 KiB PROM copy
        // without falsely rejecting binary ROM payload words matching `0xbad*`/`u32::MAX`.
        let boot0 = guard.read(0x0)?;
        if boot0 == u32::MAX || boot0 >> 20 == 0xbad {
            return Err(-5);
        }
    }
    // SAFETY: diagnostic note on live PCI token held by `guard`.
    unsafe { nv_rs_bringup_note(pci, NOTE_ROM_SOURCE, if from_acpi { 2 } else { 1 }) };
    Ok(rom)
}

/// The discrete GP104 first-open Devinit path verified on Tesla P4.
#[inline(never)]
fn gp104_cold_post(
    guard: &mut LockedGpuRegisters,
    firmware: &LoadedPack,
    prom: &CapturedRom,
    chip: PascalDevinitChip,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    // The Pascal startup path has already enabled bus mastering.
    let command = guard.read(PCI_COMMAND)?;
    if command == u32::MAX || command >> 20 == 0xbad || command & 4 == 0 {
        return Err(-5);
    }
    let pack = firmware.pack().map_err(|_| -22)?;
    let prom_bytes = prom.as_slice();
    let image = parse_devinit_for_source(prom_bytes, prom.from_acpi()).map_err(|_| -22)?;
    let mut code = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let mut data = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let packed = vbios_devinit::pack_devinit_buffers(
        prom_bytes,
        &image,
        code.as_mut_slice(),
        data.as_mut_slice(),
    )
    .map_err(|_| -22)?;
    let scratch_bytes = acr_unload::loader_scratch_bytes(&pack).map_err(|_| -22)?;
    let mut scratch = HeapBuf::alloc(scratch_bytes).ok_or(-12)?;
    let workspace = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    let workspace = unsafe { &mut *workspace.ptr.as_ptr().cast::<Workspace>() };
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let code_bytes = code
        .as_slice()
        .get(..packed.code_buf_size as usize)
        .ok_or(-22)?;
    let data_bytes = data
        .as_slice()
        .get(..packed.data_buf_size as usize)
        .ok_or(-22)?;
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|error| error.0)?;
    let mut code_dma = None;
    let mut data_dma = None;
    let result = (|| {
        code_dma = Some(stage_devinit_dma(&mut dma, code_bytes).map_err(|error| error.0)?);
        data_dma = Some(stage_devinit_dma(&mut dma, data_bytes).map_err(|error| error.0)?);
        let descriptor = vbios_devinit::build_pmu_bl_desc(
            &packed,
            code_dma.as_ref().ok_or(-5)?.1.address,
            data_dma.as_ref().ok_or(-5)?.1.address,
        );
        run_gp104_devinit(
            guard,
            &pack,
            workspace,
            scratch.as_mut_slice(),
            &descriptor,
            chip,
        )
    })();
    if guard.devinit_progress().get() != DevinitProgress::DmaRetained {
        for (backing, mapping) in [data_dma, code_dma].into_iter().flatten() {
            if dma.unmap(&backing, &mapping).is_ok() {
                let _ = dma.release(&backing);
            }
        }
        if dma.close_in_place().is_ok() {
            return result;
        }
    }
    guard.retain_devinit_dma(dma);
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 0x8000_0003) };
    Err(-5)
}

#[cfg(test)]
mod rom_capture_tests {
    #[test]
    fn prom_with_aa55_signature_reads_bar0_without_calling_acpi() {
        use super::{capture_rom_prom_or_acpi, rom, GV100_DEVINIT_PROM_BYTES};

        let mut acpi_calls = 0u32;
        let (captured, from_acpi) = capture_rom_prom_or_acpi(
            |reg| {
                let off = (reg - rom::PROM_BASE) as usize;
                Ok(if off == 0 {
                    0x0002_aa55
                } else {
                    0x1000_0000 | (off as u32)
                })
            },
            |_, _| {
                acpi_calls += 1;
                Err(crate::rom_acquire::AcpiRomReadError::Status(0x56))
            },
        )
        .expect("PROM path must succeed");
        assert!(!from_acpi);
        assert_eq!(acpi_calls, 0);
        assert_eq!(captured.as_slice().len(), GV100_DEVINIT_PROM_BYTES);
        assert_eq!(&captured.as_slice()[..4], &[0x55, 0xaa, 0x02, 0x00]);
        assert_eq!(
            u32::from_le_bytes(captured.as_slice()[4..8].try_into().unwrap()),
            0x1000_0004
        );
    }

    pub(super) fn write_pci_rom_header(
        rom: &mut [u8],
        off: usize,
        blocks: u16,
        code_type: u8,
        last: bool,
    ) {
        rom[off..off + 2].copy_from_slice(&0xaa55u16.to_le_bytes());
        rom[off + 0x18..off + 0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
        let pcir = off + 0x40;
        rom[pcir..pcir + 4].copy_from_slice(b"PCIR");
        rom[pcir + 0x0a..pcir + 0x0c].copy_from_slice(&0x0018u16.to_le_bytes());
        rom[pcir + 0x10..pcir + 0x12].copy_from_slice(&blocks.to_le_bytes());
        rom[pcir + 0x14] = code_type;
        rom[pcir + 0x15] = if last { 0x80 } else { 0x00 };
    }

    fn write_npde_header(rom: &mut [u8], off: usize, stride_blocks: u16, last: bool) {
        rom[off..off + 4].copy_from_slice(b"NPDE");
        rom[off + 4..off + 6].copy_from_slice(&0x0100u16.to_le_bytes());
        rom[off + 6..off + 8].copy_from_slice(&0x000cu16.to_le_bytes());
        rom[off + 8..off + 10].copy_from_slice(&stride_blocks.to_le_bytes());
        rom[off + 10] = if last { 0x80 } else { 0x00 };
    }

    fn build_non_4k_multi_image_rom_with_uefi_pcir(
        uefi_pcir_blocks: u16,
        fill_pattern: bool,
    ) -> std::vec::Vec<u8> {
        // 10 KiB + 512 B = 10,752 bytes (21 * 512 B):
        // Image 0 (x86, 4096 B) -> Image 1 (UEFI, NPDE stride 4096 B, continues) -> Image 2 (NVFW, 2560 B).
        let mut rom = std::vec![0u8; 4096 * 2 + 2048 + 512];
        if fill_pattern {
            for (i, b) in rom.iter_mut().enumerate() {
                *b = ((i * 31) ^ 0x5a) as u8;
            }
        }
        write_pci_rom_header(&mut rom, 0, 8, 0x00, false);
        write_pci_rom_header(&mut rom, 4096, uefi_pcir_blocks, 0x03, true);
        // NPDE at 4096 + 0x60 overrides PCIR stride/last so Image 2 starts at physical 0x2000.
        write_npde_header(&mut rom, 4096 + 0x60, 8, false);
        write_pci_rom_header(&mut rom, 8192, 5, 0xe0, true);
        write_minimal_devinit_payload(&mut rom, 0x100, 0x1100, 0x2100);
        rom
    }

    fn build_non_4k_multi_image_rom() -> std::vec::Vec<u8> {
        build_non_4k_multi_image_rom_with_uefi_pcir(8, true)
    }

    fn read_acpi_slice(
        rom: &[u8],
        cutoff: usize,
        off: u32,
        dst: &mut [u8],
    ) -> Result<(), crate::rom_acquire::AcpiRomReadError> {
        let start = off as usize;
        let end = start + dst.len();
        if end > cutoff.min(rom.len()) {
            return Err(crate::rom_acquire::AcpiRomReadError::Status(0xffff));
        }
        dst.copy_from_slice(&rom[start..end]);
        Ok(())
    }

    fn read_bar0_word(bar0: &[u8], reg: u32) -> Result<u32, i32> {
        let off = (reg - super::rom::PROM_BASE) as usize;
        Ok(u32::from_le_bytes(bar0[off..off + 4].try_into().unwrap()))
    }

    #[test]
    fn prom_without_signature_falls_back_to_acpi_and_steps_down_non_4k_tail() {
        use super::capture_rom_prom_or_acpi;

        let fake_rom = build_non_4k_multi_image_rom();
        let mut req_sizes = std::vec::Vec::new();
        let (captured, from_acpi) = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| {
                req_sizes.push(dst.len());
                read_acpi_slice(&fake_rom, fake_rom.len(), off, dst)
            },
        )
        .expect("ACPI _ROM fallback must capture full non-4K-aligned image");
        assert!(from_acpi);
        assert_eq!(captured.as_slice(), fake_rom.as_slice());
        // After two 4096-byte reads (8192), 4096 fails EOF -> 2048 succeeds (10240) ->
        // 2048/1024 fail -> 512 succeeds (10752) -> declared extent matches and returns.
        assert_eq!(req_sizes, [4096, 4096, 4096, 2048, 2048, 1024, 512]);
    }

    #[test]
    fn acpi_truncated_prefix_after_0xffff_is_rejected() {
        use super::capture_rom_prom_or_acpi;

        let fake_rom = build_non_4k_multi_image_rom();
        for cutoff in [4096usize, 8192, 10240] {
            let err = capture_rom_prom_or_acpi(
                |_| Ok(0),
                |off, dst| read_acpi_slice(&fake_rom, cutoff, off, dst),
            );
            assert_eq!(
                err.err(),
                Some(-5),
                "truncated ACPI _ROM prefix at {cutoff} bytes must be rejected"
            );
        }
    }

    #[test]
    fn headerless_readable_bar0_prom_falls_back_when_acpi_unavailable_or_truncated() {
        use super::{capture_rom_prom_or_acpi, rom, GV100_DEVINIT_PROM_BYTES};
        use crate::rom_acquire::AcpiRomReadError;

        let fake_rom = build_non_4k_multi_image_rom();
        // Readable non-zero headerless BAR0 PROM (e.g. NVGI or raw BIT image) falls back
        // to BAR0 when ACPI is unsupported (`0x56`) or truncated (`0xffff` after 4 KiB).
        for acpi_truncated in [false, true] {
            let (captured, from_acpi) = capture_rom_prom_or_acpi(
                |reg| {
                    let off = (reg - rom::PROM_BASE) as usize;
                    Ok(if off == 0 {
                        0x4947_564e // "NVGI" (non-zero, non-aa55, non-bad)
                    } else {
                        0x2000_0000 | (off as u32)
                    })
                },
                |off, dst| {
                    if !acpi_truncated {
                        return Err(AcpiRomReadError::Status(0x56));
                    }
                    read_acpi_slice(&fake_rom, 4096, off, dst)
                },
            )
            .expect("readable headerless BAR0 PROM must remain usable when ACPI fails");
            assert!(!from_acpi);
            assert_eq!(captured.as_slice().len(), GV100_DEVINIT_PROM_BYTES);
            assert_eq!(&captured.as_slice()[..4], b"NVGI");
        }

        // PCI transport failure (`-ENODEV`) must still propagate instead of reading BAR0.
        let transport_err = capture_rom_prom_or_acpi(
            |_| Ok(0x4947_564e),
            |_, _| Err(AcpiRomReadError::Transport(-19)),
        );
        assert_eq!(transport_err.err(), Some(-19));
    }

    #[test]
    fn acpi_buffer_alloc_failure_preserves_headerless_bar0_fallback() {
        use super::{
            capture_rom_prom_or_acpi_with_alloc, rom, HeapBuf, GV100_DEVINIT_PROM_BYTES,
        };
        use crate::rom_acquire::AcpiRomReadError;

        let mut acpi_calls = 0u32;
        let (captured, from_acpi) = capture_rom_prom_or_acpi_with_alloc(
            |reg| {
                let off = (reg - rom::PROM_BASE) as usize;
                Ok(if off == 0 {
                    0x4947_564e // "NVGI" headerless readable BAR0 PROM
                } else {
                    0x3000_0000 | (off as u32)
                })
            },
            |_, _| {
                acpi_calls += 1;
                Err(AcpiRomReadError::Status(0x56))
            },
            |bytes| {
                if bytes > GV100_DEVINIT_PROM_BYTES {
                    None
                } else {
                    HeapBuf::alloc(bytes)
                }
            },
        )
        .expect("512 KiB ACPI buffer OOM must fall back to 256 KiB headerless BAR0 PROM");
        assert!(!from_acpi);
        assert_eq!(acpi_calls, 0);
        assert_eq!(captured.as_slice().len(), GV100_DEVINIT_PROM_BYTES);
        assert_eq!(&captured.as_slice()[..4], b"NVGI");

        // When BAR0 is unreadable/unmapped and the 512 KiB ACPI buffer fails to allocate,
        // preserve `-ENOMEM` (`-12`) instead of masking it as `-EIO`.
        for unreadable_first in [0u32, u32::MAX, 0xbadf_1000] {
            let err = capture_rom_prom_or_acpi_with_alloc(
                |_| Ok(unreadable_first),
                |_, _| Ok(()),
                |_| None,
            );
            assert_eq!(err.err(), Some(-12));
        }

        // If both the 512 KiB ACPI allocation and the 256 KiB BAR0 allocation fail, return `-12`.
        let both_oom =
            capture_rom_prom_or_acpi_with_alloc(|_| Ok(0x4947_564e), |_, _| Ok(()), |_| None);
        assert_eq!(both_oom.err(), Some(-12));
    }

    #[test]
    fn acpi_transport_error_and_non_eof_status_fail_instead_of_truncating() {
        use super::capture_rom_prom_or_acpi;
        use crate::rom_acquire::AcpiRomReadError;

        let fake_rom = build_non_4k_multi_image_rom();
        // PCI removal (`-19` / `-ENODEV`) after first chunk must propagate, never return truncated ROM.
        let err = capture_rom_prom_or_acpi(
            |_| Ok(0xffff_ffff),
            |off, dst| {
                if off == 0 {
                    dst.copy_from_slice(&fake_rom[..dst.len()]);
                    Ok(())
                } else {
                    Err(AcpiRomReadError::Transport(-19))
                }
            },
        );
        assert_eq!(err.err(), Some(-19));

        // Non-0xffff statuses (`0x1f`, `0x3d`, `0x56`, or any other unexpected NvStatus)
        // exit immediately on the first error without halving `step` or retrying.
        for status in [0x1fu32, 0x3d, 0x56, 0x25] {
            let mut calls = 0u32;
            let err_status = capture_rom_prom_or_acpi(
                |_| Ok(0xbadf_1000),
                |off, dst| {
                    calls += 1;
                    if off == 0 {
                        dst.copy_from_slice(&fake_rom[..dst.len()]);
                        Ok(())
                    } else {
                        Err(AcpiRomReadError::Status(status))
                    }
                },
            );
            assert_eq!(err_status.err(), Some(-5));
            assert_eq!(calls, 2, "status {status:#x} must not retry or halve step");
        }

        // Immediate ACPI `_ROM` evaluation failure (`0xffff` at offset 0) is bounded to
        // four halvings (`4096 -> 2048 -> 1024 -> 512`) and returns `-5` on unmapped BAR0.
        let mut eval_fail_sizes = std::vec::Vec::new();
        let eval_fail = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |_, dst| {
                eval_fail_sizes.push(dst.len());
                Err(AcpiRomReadError::Status(0xffff))
            },
        );
        assert_eq!(eval_fail.err(), Some(-5));
        assert_eq!(eval_fail_sizes, [4096, 2048, 1024, 512]);
    }

    #[test]
    fn missing_signature_and_prom_read_errors_fail_cleanly() {
        use super::capture_rom_prom_or_acpi;
        use crate::rom_acquire::AcpiRomReadError;

        // BAR0 read error propagates immediately without touching ACPI _ROM.
        let mut acpi_calls = 0u32;
        let prom_err = capture_rom_prom_or_acpi(
            |_| Err(-19),
            |_, _| {
                acpi_calls += 1;
                Ok(())
            },
        );
        assert_eq!(prom_err.err(), Some(-19));
        assert_eq!(acpi_calls, 0);

        // Missing `0xaa55` signature in both BAR0 PROM and ACPI `_ROM` fails with `-5`.
        let no_sig = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| {
                if off == 0 {
                    dst.fill(0);
                    Ok(())
                } else {
                    Err(AcpiRomReadError::Status(0xffff))
                }
            },
        );
        assert_eq!(no_sig.err(), Some(-5));
    }

    #[test]
    fn prom_capture_preserves_binary_payload_words_matching_bad_or_erased_patterns() {
        use super::{capture_rom_prom_or_acpi, rom};
        use crate::rom_acquire::AcpiRomReadError;

        // Real 256 KiB VBIOS images routinely contain `0xbad*` (e.g. x86 `0xba` opcodes,
        // compressed UEFI, signed HS code) and `0xffff_ffff` (erased flash padding).
        for first_word in [0x0002_aa55u32, 0x4947_564eu32] {
            let (captured, from_acpi) = capture_rom_prom_or_acpi(
                |reg| {
                    let off = (reg - rom::PROM_BASE) as usize;
                    Ok(match off {
                        0 => first_word,
                        4 => 0xbad0_1234,
                        8 => 0xffff_ffff,
                        _ => 0x1234_5678,
                    })
                },
                |_, _| Err(AcpiRomReadError::Status(0x56)),
            )
            .expect("binary ROM payload words must not be rejected as PRI faults");
            assert!(!from_acpi);
            assert_eq!(
                u32::from_le_bytes(captured.as_slice()[4..8].try_into().unwrap()),
                0xbad0_1234
            );
            assert_eq!(
                u32::from_le_bytes(captured.as_slice()[8..12].try_into().unwrap()),
                0xffff_ffff
            );
        }
    }

    pub(super) fn write_minimal_devinit_payload(
        rom: &mut [u8],
        bit_off: usize,
        tbl_logical: u32,
        tbl_phys: usize,
    ) {
        // BIT header + Falcon Data token pointing to `tbl_logical`.
        rom[bit_off..bit_off + 0x40].fill(0);
        rom[tbl_phys..tbl_phys + 0x380].fill(0);
        let ptr_off = bit_off + 0x20;
        rom[bit_off..bit_off + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        rom[bit_off + 8] = 12; // hdr_sz
        rom[bit_off + 9] = 6; // tok_sz
        rom[bit_off + 10] = 1; // tok_cnt
        rom[bit_off + 12] = 0x70; // Falcon Data token
        rom[bit_off + 13] = 2; // dver
        rom[bit_off + 14..bit_off + 16].copy_from_slice(&4u16.to_le_bytes());
        rom[bit_off + 16..bit_off + 18].copy_from_slice(&(ptr_off as u16).to_le_bytes());
        rom[ptr_off..ptr_off + 4].copy_from_slice(&tbl_logical.to_le_bytes());

        // PMU lookup table at `tbl_phys` -> Devinit descriptor at `tbl_logical + 0x100` (`tbl_phys + 0x100`).
        let desc_logical = tbl_logical + 0x100;
        let desc_phys = tbl_phys + 0x100;
        rom[tbl_phys] = 1; // tbl_ver
        rom[tbl_phys + 1] = 6; // tbl_hs
        rom[tbl_phys + 2] = 6; // tbl_es
        rom[tbl_phys + 3] = 1; // tbl_ec
        rom[tbl_phys + 6] = 4; // app_id = Devinit
        rom[tbl_phys + 7] = 1; // tgt_id = PMU
        rom[tbl_phys + 8..tbl_phys + 12].copy_from_slice(&desc_logical.to_le_bytes());

        // FALCON_UCODE_DESC_V1 at `desc_phys` (`ucode_rom_offset = desc_phys + 0x30`, DMEM at `+0xb0`).
        // Contiguous DMEM layout (`dmem_phys_base=0`, `dmem_load_size=0x80`, `tables=0x80..0xc0`,
        // `scripts=0xc0..0x100`) so the packed payload fits within the 0x100-byte DMA upload prefix.
        rom[desc_phys..desc_phys + 4].copy_from_slice(&0x0100u32.to_le_bytes()); // stored_sz
        rom[desc_phys + 0x0c..desc_phys + 0x10].copy_from_slice(&0x0000u32.to_le_bytes()); // interface_off
        rom[desc_phys + 0x14..desc_phys + 0x18].copy_from_slice(&0x0080u32.to_le_bytes()); // imem_load_size
        rom[desc_phys + 0x24..desc_phys + 0x28].copy_from_slice(&0x0080u32.to_le_bytes()); // dmem_offset
        rom[desc_phys + 0x28..desc_phys + 0x2c].copy_from_slice(&0x0000u32.to_le_bytes()); // dmem_phys_base
        rom[desc_phys + 0x2c..desc_phys + 0x30].copy_from_slice(&0x0080u32.to_le_bytes()); // dmem_load_size

        // App Interface Table at `desc_phys + 0xb0` -> Devinit Interface at DMEM 0x20 (`desc_phys + 0xd0`).
        let app = desc_phys + 0xb0;
        let di = desc_phys + 0xd0;
        rom[app] = 1;
        rom[app + 1] = 4;
        rom[app + 2] = 8;
        rom[app + 3] = 1;
        rom[app + 4..app + 8].copy_from_slice(&1u32.to_le_bytes()); // aid = 1
        rom[app + 8..app + 12].copy_from_slice(&0x0020u32.to_le_bytes()); // aoff
        rom[di..di + 2].copy_from_slice(&1u16.to_le_bytes()); // version = 1
        rom[di + 0x08..di + 0x0c].copy_from_slice(&0x0080u32.to_le_bytes()); // tables_dmem_off
        rom[di + 0x0c..di + 0x10].copy_from_slice(&(tbl_logical + 0x300).to_le_bytes());
        rom[di + 0x10..di + 0x14].copy_from_slice(&0x00c0u32.to_le_bytes()); // scripts_dmem_off
        rom[di + 0x14..di + 0x18].copy_from_slice(&(tbl_logical + 0x340).to_le_bytes());
        rom[di + 0x1c..di + 0x1e].copy_from_slice(&0x0040u16.to_le_bytes()); // scripts_size
    }

    #[test]
    fn acpi_multi_image_npde_rom_parses_end_to_end_with_vbios_devinit() {
        use super::{capture_rom_prom_or_acpi, vbios_devinit};

        // Multi-image VBIOS where Image 1 (UEFI) has PCIR blocks=6, last=1 overridden by
        // NPDE stride=8, last=0 so Image 2 (NVFW, non-4K tail) starts at physical 0x2000.
        let rom = build_non_4k_multi_image_rom_with_uefi_pcir(6, false);

        let (captured, from_acpi) = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&rom, rom.len(), off, dst),
        )
        .expect("multi-image NPDE ACPI _ROM capture must succeed");
        assert!(from_acpi);
        assert!(captured.from_acpi());
        let parsed = vbios_devinit::parse_devinit_from_acpi_rom(captured.as_slice()).expect(
            "captured NPDE multi-image ACPI ROM must parse with parse_devinit_from_acpi_rom",
        );
        assert_eq!(parsed.ucode_rom_offset, 0x2230);
        assert_eq!(parsed.tables_rom_off, 0x2400);
        assert_eq!(parsed.scripts_rom_off, 0x2440);
        assert_eq!(parsed.tables_size, 0x40);
        assert_eq!(parsed.scripts_size, 0x40);
        // Raw BAR0 parser (`parse_devinit_from_rom`) keeps legacy PCIR-only stride (`3072`),
        // so it must not apply NPDE (`4096`) to existing raw BAR0 captures.
        assert!(vbios_devinit::parse_devinit_from_rom(captured.as_slice()).is_err());

        // `x86 -> NVFW (0xe0) -> UEFI (0x03)`: trailing UEFI image must NOT advance logical
        // offsets pointing into NVFW, on either BAR0 or ACPI capture/parse paths.
        let mut trailing_uefi_rom = std::vec![0u8; 4096 * 3];
        write_pci_rom_header(&mut trailing_uefi_rom, 0, 8, 0x00, false);
        write_pci_rom_header(&mut trailing_uefi_rom, 4096, 8, 0xe0, false);
        write_pci_rom_header(&mut trailing_uefi_rom, 8192, 8, 0x03, true);
        write_minimal_devinit_payload(&mut trailing_uefi_rom, 0x100, 0x1100, 0x1100);
        let (cap_acpi_trail, from_acpi_trail) = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&trailing_uefi_rom, trailing_uefi_rom.len(), off, dst),
        )
        .expect("x86 -> NVFW -> UEFI ACPI _ROM capture must succeed");
        assert!(from_acpi_trail);
        let parsed_acpi_trail =
            vbios_devinit::parse_devinit_from_acpi_rom(cap_acpi_trail.as_slice())
                .expect("x86 -> NVFW -> UEFI ACPI ROM must parse NVFW offsets");
        assert_eq!(parsed_acpi_trail.ucode_rom_offset, 0x1230);
        assert_eq!(parsed_acpi_trail.tables_rom_off, 0x1400);
        assert_eq!(parsed_acpi_trail.scripts_rom_off, 0x1440);
        let mut bar0_trail = std::vec![0u8; super::GV100_DEVINIT_PROM_BYTES];
        bar0_trail[..trailing_uefi_rom.len()].copy_from_slice(&trailing_uefi_rom);
        let (cap_bar0_trail, from_acpi_bar0_trail) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0_trail, reg),
            |_, _| unreachable!("valid aa55 BAR0 must not query ACPI"),
        )
        .expect("x86 -> NVFW -> UEFI BAR0 capture must succeed");
        assert!(!from_acpi_bar0_trail);
        let parsed_bar0_trail = vbios_devinit::parse_devinit_from_rom(cap_bar0_trail.as_slice())
            .expect("x86 -> NVFW -> UEFI BAR0 ROM must parse NVFW offsets");
        assert_eq!(parsed_bar0_trail.ucode_rom_offset, 0x1230);
        assert_eq!(parsed_bar0_trail.tables_rom_off, 0x1400);
        assert_eq!(parsed_bar0_trail.scripts_rom_off, 0x1440);

        // Descriptors without secure code (`imem_sec_size == 0`, `imem_phys_base == 0`,
        // `imem_virt_base == 0x100`, `imem_sec_base == 0`) must remain accepted and packable
        // on both BAR0 and ACPI paths.
        let mut no_sec_rom = std::vec![0u8; 4096];
        write_pci_rom_header(&mut no_sec_rom, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut no_sec_rom, 0x100, 0x0900, 0x0900);
        let desc_phys = 0x0900 + 0x100;
        no_sec_rom[desc_phys + 0x18..desc_phys + 0x1c]
            .copy_from_slice(&0x0100u32.to_le_bytes()); // imem_virt_base = 0x100
        let mut code_buf = std::vec![0u8; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
        let mut data_buf = std::vec![0u8; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
        let (cap_acpi_nosec, from_acpi_nosec) = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&no_sec_rom, no_sec_rom.len(), off, dst),
        )
        .expect("zero-length secure segment ACPI capture must succeed");
        assert!(from_acpi_nosec);
        let parsed_acpi_nosec =
            vbios_devinit::parse_devinit_from_acpi_rom(cap_acpi_nosec.as_slice()).unwrap();
        let packed_acpi_nosec = vbios_devinit::pack_devinit_buffers(
            cap_acpi_nosec.as_slice(),
            &parsed_acpi_nosec,
            &mut code_buf,
            &mut data_buf,
        )
        .unwrap();
        assert_eq!((packed_acpi_nosec.sec_code_off, packed_acpi_nosec.sec_code_size), (0, 0));

        let mut bar0_nosec = std::vec![0u8; super::GV100_DEVINIT_PROM_BYTES];
        bar0_nosec[..no_sec_rom.len()].copy_from_slice(&no_sec_rom);
        let (cap_bar0_nosec, from_acpi_bar0_nosec) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0_nosec, reg),
            |_, _| unreachable!("valid aa55 BAR0 must not query ACPI"),
        )
        .expect("zero-length secure segment BAR0 capture must succeed");
        assert!(!from_acpi_bar0_nosec);
        let parsed_bar0_nosec =
            vbios_devinit::parse_devinit_from_rom(cap_bar0_nosec.as_slice()).unwrap();
        let packed_bar0_nosec = vbios_devinit::pack_devinit_buffers(
            cap_bar0_nosec.as_slice(),
            &parsed_bar0_nosec,
            &mut code_buf,
            &mut data_buf,
        )
        .unwrap();
        assert_eq!((packed_bar0_nosec.sec_code_off, packed_bar0_nosec.sec_code_size), (0, 0));

        // Empty code DMA upload (`imem_load_size == 0`) in ACPI must be rejected so usable
        // BAR0 fallback wins instead of failing later in `stage_devinit_dma` with `-EINVAL`.
        let mut empty_code_acpi = std::vec![0u8; 4096];
        write_pci_rom_header(&mut empty_code_acpi, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut empty_code_acpi, 0x100, 0x0900, 0x0900);
        empty_code_acpi[desc_phys + 0x14..desc_phys + 0x18]
            .copy_from_slice(&0u32.to_le_bytes()); // imem_load_size = 0
        let mut nvgi_bar0 = std::vec![0u8; super::GV100_DEVINIT_PROM_BYTES];
        nvgi_bar0[0..4].copy_from_slice(b"NVGI");
        write_minimal_devinit_payload(&mut nvgi_bar0, 0x100, 0x0500, 0x0500);
        let (fallback_empty, from_acpi_empty) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&nvgi_bar0, reg),
            |off, dst| read_acpi_slice(&empty_code_acpi, empty_code_acpi.len(), off, dst),
        )
        .expect("empty-code ACPI candidate must fall back to usable BAR0 PROM");
        assert!(!from_acpi_empty);
        assert_eq!(&fallback_empty.as_slice()[..4], b"NVGI");
    }

    #[test]
    fn headerless_bar0_fallback_preserved_when_acpi_lacks_devinit_payload() {
        use super::{capture_rom_prom_or_acpi, vbios_devinit, GV100_DEVINIT_PROM_BYTES};

        // Usable NVGI-prefixed BAR0 PROM with a valid Devinit BIT payload.
        let mut bar0 = std::vec![0u8; GV100_DEVINIT_PROM_BYTES];
        bar0[0..4].copy_from_slice(b"NVGI");
        write_minimal_devinit_payload(&mut bar0, 0x100, 0x0500, 0x0500);

        // ACPI image has a structurally valid terminal PCIR header, but NO BIT / Devinit token.
        let mut acpi_no_bit = std::vec![0u8; 4096];
        write_pci_rom_header(&mut acpi_no_bit, 0, 1, 0x00, true);

        let (captured, from_acpi) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_no_bit, acpi_no_bit.len(), off, dst),
        )
        .expect("must fall back to usable NVGI BAR0 when ACPI lacks Devinit firmware");
        assert!(!from_acpi);
        assert!(!captured.from_acpi());
        assert_eq!(&captured.as_slice()[..4], b"NVGI");
        let parsed_bar0 = vbios_devinit::parse_devinit_from_rom(captured.as_slice())
            .expect("BAR0 fallback image must parse Devinit cleanly");
        assert_eq!(parsed_bar0.ucode_rom_offset, 0x0630);

        // Conversely, when ACPI carries both a valid terminal PCIR chain AND a valid Devinit
        // payload, ACPI is selected cleanly.
        let mut acpi_with_bit = std::vec![0u8; 4096];
        write_pci_rom_header(&mut acpi_with_bit, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut acpi_with_bit, 0x100, 0x0900, 0x0900);
        let (captured_acpi, from_acpi2) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_with_bit, acpi_with_bit.len(), off, dst),
        )
        .expect("valid Devinit-bearing ACPI image must be selected");
        assert!(from_acpi2);
        assert!(captured_acpi.from_acpi());
        let parsed_acpi = vbios_devinit::parse_devinit_from_acpi_rom(captured_acpi.as_slice())
            .expect("selected ACPI image must parse Devinit cleanly");
        assert_eq!(parsed_acpi.ucode_rom_offset, 0x0a30);

        // When ACPI has no Devinit payload and BAR0 is unmapped (all zeros), capture must
        // reject with `-5` rather than returning the unusable ACPI image.
        let no_devinit_err = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&acpi_no_bit, acpi_no_bit.len(), off, dst),
        );
        assert_eq!(no_devinit_err.err(), Some(-5));

        // If the 256 KiB BAR0 fallback allocation fails after rejecting a payload-free ACPI
        // image, preserve `-12` (`-ENOMEM`) instead of returning the unusable ACPI bytes.
        let bar0_oom = super::capture_rom_prom_or_acpi_with_alloc(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_no_bit, acpi_no_bit.len(), off, dst),
            |bytes| {
                if bytes == GV100_DEVINIT_PROM_BYTES {
                    None
                } else {
                    super::HeapBuf::alloc(bytes)
                }
            },
        );
        assert_eq!(bar0_oom.err(), Some(-12));

        // An ACPI image whose parsed Devinit descriptor exceeds `MAX_DEVINIT_DMA_BYTES`
        // (`OversizedImage` in `pack_devinit_buffers`) must also be rejected in favor of
        // a usable BAR0 fallback (and fail with `-5` when BAR0 is unmapped).
        let mut acpi_oversized = std::vec![0u8; 0x1_2000]; // 72 KiB (144 * 512 B)
        write_pci_rom_header(&mut acpi_oversized, 0, 144, 0x00, true);
        write_minimal_devinit_payload(&mut acpi_oversized, 0x100, 0x0900, 0x0900);
        let desc_phys = 0x0900 + 0x100;
        acpi_oversized[desc_phys + 0x14..desc_phys + 0x18]
            .copy_from_slice(&0x0001_0000u32.to_le_bytes()); // imem_load_size == 64 KiB
        let parsed_ov = vbios_devinit::parse_devinit_from_acpi_rom(&acpi_oversized)
            .expect("parser alone accepts 64 KiB IMEM inside a 72 KiB ROM");
        assert!(!vbios_devinit::devinit_packable(&acpi_oversized, &parsed_ov));
        let (fallback_oversized, from_acpi_ov) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_oversized, acpi_oversized.len(), off, dst),
        )
        .expect("oversized ACPI Devinit payload must fall back to usable BAR0 PROM");
        assert!(!from_acpi_ov);
        assert_eq!(&fallback_oversized.as_slice()[..4], b"NVGI");
        let unmapped_oversized = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&acpi_oversized, acpi_oversized.len(), off, dst),
        );
        assert_eq!(unmapped_oversized.err(), Some(-5));

        // An ACPI layout whose packed DMEM/tables/scripts extend beyond the `data_sz` DMA
        // upload prefix (e.g. `dmem_phys_base=0x100` while `data_sz=0x100`) must be rejected
        // by `devinit_packable` so usable BAR0 fallback wins.
        let mut acpi_past_upload = std::vec![0u8; 4096];
        write_pci_rom_header(&mut acpi_past_upload, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut acpi_past_upload, 0x100, 0x0900, 0x0900);
        acpi_past_upload[desc_phys + 0x0c..desc_phys + 0x10]
            .copy_from_slice(&0x0100u32.to_le_bytes()); // interface_off
        acpi_past_upload[desc_phys + 0x28..desc_phys + 0x2c]
            .copy_from_slice(&0x0100u32.to_le_bytes()); // dmem_phys_base
        acpi_past_upload[desc_phys + 0xb0 + 8..desc_phys + 0xb0 + 12]
            .copy_from_slice(&0x0120u32.to_le_bytes()); // aoff
        acpi_past_upload[desc_phys + 0xd0 + 0x08..desc_phys + 0xd0 + 0x0c]
            .copy_from_slice(&0x0200u32.to_le_bytes()); // tables_dmem_off
        acpi_past_upload[desc_phys + 0xd0 + 0x10..desc_phys + 0xd0 + 0x14]
            .copy_from_slice(&0x0240u32.to_le_bytes()); // scripts_dmem_off
        let parsed_past = vbios_devinit::parse_devinit_from_acpi_rom(&acpi_past_upload)
            .expect("parser alone accepts non-contiguous DMEM offsets");
        assert!(!vbios_devinit::devinit_packable(&acpi_past_upload, &parsed_past));
        let (fallback_past, from_acpi_past) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_past_upload, acpi_past_upload.len(), off, dst),
        )
        .expect("ACPI layout extending past DMA upload prefix must fall back to BAR0");
        assert!(!from_acpi_past);
        assert_eq!(&fallback_past.as_slice()[..4], b"NVGI");

        // An ACPI candidate with overlapping DMEM/tables/scripts destinations (all at 0)
        // must be rejected so it cannot suppress a usable BAR0 fallback.
        let mut acpi_overlap_dmem = std::vec![0u8; 4096];
        write_pci_rom_header(&mut acpi_overlap_dmem, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut acpi_overlap_dmem, 0x100, 0x0900, 0x0900);
        acpi_overlap_dmem[desc_phys + 0xd0 + 0x08..desc_phys + 0xd0 + 0x0c]
            .copy_from_slice(&0x0000u32.to_le_bytes()); // tables_dmem_off = 0 (overlaps DMEM)
        acpi_overlap_dmem[desc_phys + 0xd0 + 0x10..desc_phys + 0xd0 + 0x14]
            .copy_from_slice(&0x0000u32.to_le_bytes()); // scripts_dmem_off = 0 (overlaps DMEM/tables)
        let parsed_ov_dmem = vbios_devinit::parse_devinit_from_acpi_rom(&acpi_overlap_dmem)
            .expect("parser alone accepts overlapping DMEM/tables/scripts offsets");
        assert!(!vbios_devinit::devinit_packable(
            &acpi_overlap_dmem,
            &parsed_ov_dmem
        ));
        let (fallback_ov_dmem, from_acpi_ov_dmem) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_overlap_dmem, acpi_overlap_dmem.len(), off, dst),
        )
        .expect("ACPI image with overlapping DMEM/tables/scripts must fall back to BAR0");
        assert!(!from_acpi_ov_dmem);
        assert_eq!(&fallback_ov_dmem.as_slice()[..4], b"NVGI");
        let unmapped_ov_dmem = capture_rom_prom_or_acpi(
            |_| Ok(0),
            |off, dst| read_acpi_slice(&acpi_overlap_dmem, acpi_overlap_dmem.len(), off, dst),
        );
        assert_eq!(unmapped_ov_dmem.err(), Some(-5));

        // Inconsistent secure-code metadata (`imem_sec_size > imem_load_size`) must be
        // rejected as `BadUcodeDesc` by both `pack_devinit_buffers` and `devinit_packable`.
        let mut acpi_bad_sec = std::vec![0u8; 4096];
        write_pci_rom_header(&mut acpi_bad_sec, 0, 8, 0x00, true);
        write_minimal_devinit_payload(&mut acpi_bad_sec, 0x100, 0x0900, 0x0900);
        acpi_bad_sec[desc_phys + 0x20..desc_phys + 0x24]
            .copy_from_slice(&0x0100u32.to_le_bytes()); // imem_sec_size (0x100) > imem_load_size (0x80)
        let parsed_bad_sec = vbios_devinit::parse_devinit_from_acpi_rom(&acpi_bad_sec)
            .expect("parser alone does not check imem_sec_size <= imem_load_size");
        assert!(!vbios_devinit::devinit_packable(&acpi_bad_sec, &parsed_bad_sec));
        let mut code_scratch = std::vec![0u8; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
        let mut data_scratch = std::vec![0u8; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
        assert!(vbios_devinit::pack_devinit_buffers(
            &acpi_bad_sec,
            &parsed_bad_sec,
            &mut code_scratch,
            &mut data_scratch,
        )
        .is_err());
        let (fallback_sec, from_acpi_sec) = capture_rom_prom_or_acpi(
            |reg| read_bar0_word(&bar0, reg),
            |off, dst| read_acpi_slice(&acpi_bad_sec, acpi_bad_sec.len(), off, dst),
        )
        .expect("ACPI image with inconsistent imem_sec_size must fall back to BAR0");
        assert!(!from_acpi_sec);
        assert_eq!(&fallback_sec.as_slice()[..4], b"NVGI");
    }

    #[test]
    fn zero_prefixed_bar0_prom_with_devinit_payload_falls_back_when_acpi_unavailable() {
        use super::{capture_rom_prom_or_acpi, vbios_devinit, GV100_DEVINIT_PROM_BYTES};
        use crate::rom_acquire::AcpiRomReadError;

        // Raw PROM whose first dword is zero, erased (`u32::MAX`), or matches `0xbad*`
        // must still reach `parse_devinit_from_rom` when it carries a valid BIT/Devinit
        // payload and ACPI `_ROM` is unavailable (`0x56`).
        for first_word in [0u32, u32::MAX, 0xbadf_1000] {
            let mut bar0 = std::vec![0u8; GV100_DEVINIT_PROM_BYTES];
            bar0[0..4].copy_from_slice(&first_word.to_le_bytes());
            write_minimal_devinit_payload(&mut bar0, 0x100, 0x0500, 0x0500);

            let (captured, from_acpi) = capture_rom_prom_or_acpi(
                |reg| read_bar0_word(&bar0, reg),
                |_, _| Err(AcpiRomReadError::Status(0x56)),
            )
            .expect("parseable raw BAR0 PROM must remain usable regardless of first dword");
            assert!(!from_acpi);
            assert!(!captured.from_acpi());
            assert_eq!(
                u32::from_le_bytes(captured.as_slice()[0..4].try_into().unwrap()),
                first_word
            );
            let parsed = vbios_devinit::parse_devinit_from_rom(captured.as_slice())
                .expect("zero-prefixed BAR0 fallback image must parse Devinit cleanly");
            assert_eq!(parsed.ucode_rom_offset, 0x0630);
        }
    }
}

/// Run GP104 Devinit before Pascal runtime or framebuffer discovery.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn gp104_runtime_vram(
    guard: &mut LockedGpuRegisters,
    device: u16,
    allow_unverified: bool,
    firmware: &Result<LoadedPack, crate::firmware_pack::Error>,
) -> Result<Option<u64>, i32> {
    const TESLA_P4: u16 = 0x1bb3;
    const GTX_1070: u16 = 0x1b81;
    // Quadro P400 (GP107GL): never POSTed by the system BIOS when it is not the boot display.
    const QUADRO_P400: u16 = 0x1cb3;
    if vbios_devinit::is_gtx_1080(device) {
        return Ok(None);
    }
    let verified_device = matches!(device, TESLA_P4 | GTX_1070 | QUADRO_P400);
    if !allow_unverified && !verified_device {
        return Ok(None);
    }
    let progress = guard.devinit_progress().get();
    let mut prechecked_posted = None;
    if allow_unverified
        && !verified_device
        && matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle)
    {
        // Use PR #1788's posted-marker leg; its additional scratch-bit gate is absent here.
        match vbios_devinit::gp104_posted(guard) {
            Some(false) => prechecked_posted = Some(false),
            Some(true) | None => return Ok(None),
        }
    }
    // Bind the chip-specific Devinit preparation to the device that admitted this path:
    // refuse before programming anything when PMC_BOOT_0 cannot be read or disagrees.
    let chip = PascalDevinitChip::from_boot0(guard.read(0x0).ok()).ok_or(-5)?;
    if verified_device && !chip.matches_verified_device(device) {
        return Err(-5);
    }
    if !vbios_devinit::cold_post_admitted(device, chip, allow_unverified) {
        // #545 reports cold GP102 and GTX 1080 legacy-path failures; #545/#1580 own those boards.
        return Ok(None);
    }
    if progress == DevinitProgress::DmaRetained {
        return Err(-5);
    }
    if matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle) && device == GTX_1070 {
        // A firmware-initialized 1070 can already report usable memory.
        let raw = guard.read(nv_rs_core::mmu::vram::LOCAL_MEMORY_RANGE)?;
        if raw == u32::MAX || raw >> 20 == 0xbad {
            return Err(-5);
        }
        if let Some(bytes) = nv_rs_core::mmu::vram::read_vram_bytes_for_family(
            nv_rs_core::gpu::chip_arch::ArchFamily::Pascal,
            |_| Some(raw),
        ) {
            reconcile_gp104_bus(guard)?;
            return Ok(Some(bytes));
        }
    }
    let posted = match prechecked_posted.or_else(|| vbios_devinit::gp104_posted(guard)) {
        Some(posted) => posted,
        // An unreadable completion marker is not evidence of a cold board: on a P400 that this
        // driver has not touched yet, fall back to the plain geometry probe (the pre-cold-POST
        // behaviour). Only a readable "not posted" marker starts the cold POST.
        None if device == QUADRO_P400
            && matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle) =>
        {
            return Ok(None);
        }
        None => return Err(-5),
    };
    if !posted || progress == DevinitProgress::LaunchIncomplete {
        let firmware = firmware.as_ref().map_err(|e| match e {
            crate::firmware_pack::Error::Request(status) => *status,
            crate::firmware_pack::Error::Format(_) => -22,
        })?;
        let prom = capture_gp104_prom(guard)?;
        gp104_cold_post(guard, firmware, &prom, chip)?;
    } else {
        reconcile_gp104_bus(guard)?;
    }
    vbios_devinit::gp104_posted_vram_bytes(guard)
        .map(Some)
        .ok_or(-5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn pmu_cpuctl_halt_requires_valid_read_and_halted_bit() {
        assert!(pmu_cpuctl_is_halted(Ok(flcn::CPUCTL_HALTED)));
        assert!(!pmu_cpuctl_is_halted(Ok(0)));
        assert!(!pmu_cpuctl_is_halted(Err(-5)));
        assert!(!pmu_cpuctl_is_halted(Ok(u32::MAX)));
        assert!(!pmu_cpuctl_is_halted(Ok(0xbad0_0000 | flcn::CPUCTL_HALTED)));
    }

    struct Registers(BTreeMap<u32, u32>);

    impl RegisterIo for Registers {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.0.get(&offset).unwrap_or(&0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.0.insert(offset, value);
            Ok(())
        }
    }

    #[test]
    fn cold_post_gate_requires_clear_scratch0_and_unposted_word() {
        assert!(cold_post_needed(Ok(0), Ok(0)));
        assert!(cold_post_needed(Ok(0x1580), Ok(0x10)));
        assert!(!cold_post_needed(Ok(1), Ok(0)));
        assert!(!cold_post_needed(Ok(u32::MAX), Ok(0)));
        assert!(!cold_post_needed(Err(-5), Ok(0)));
        assert!(!cold_post_needed(Ok(0), Err(-5)));
        assert!(!cold_post_needed(Ok(0), Ok(u32::MAX)));
        assert!(!cold_post_needed(Ok(0), Ok(0xbadf_3000)));
        assert!(!cold_post_needed(Ok(1), Ok(2)));
        assert!(!cold_post_needed(Ok(0), Ok(2)));
    }

    #[test]
    fn kernel_devinit_io_uses_vbios_scratch_accessors_for_pmu_request() {
        let mut registers = Registers(BTreeMap::from([(0x1584, 0x123)]));
        let mut io = DevinitIo {
            guard: &mut registers,
        };

        let word = acr_load::Services::vbios_slot_238(&mut io, 1).unwrap();
        acr_load::Services::vbios_slot_240(&mut io, 1, word | 0x200).unwrap();

        assert_eq!(io.guard.0.get(&0x1584), Some(&0x323));
        assert_eq!(io.guard.0.get(&0x1580), None);
    }

    #[test]
    fn kernel_devinit_timeout_uses_requested_duration_and_monotonic_checks() {
        let mut registers = Registers(BTreeMap::new());
        let mut io = DevinitIo {
            guard: &mut registers,
        };
        let mut clock = crate::clock::LinuxClock;
        let started = clock.monotonic_ns();
        let tick = clock.tick_resolution_ns();
        let mut deadline = flcn::Io::timeout_start(&mut io, 10_000, 0).unwrap();
        let finished = clock.monotonic_ns();

        // The deadline is read between `started` and `finished`, so bound it by that
        // interval instead of assuming the host schedules this thread promptly.
        assert!(deadline >= started + 10_000_000 + tick);
        assert!(deadline <= finished + 10_000_000 + tick);
        deadline = clock.monotonic_ns() + 1_000_000_000;
        assert_eq!(
            flcn::Io::timeout_check(&mut io, &mut deadline, 0),
            Ok(NvStatus::OK)
        );
        deadline = 0;
        assert_eq!(
            flcn::Io::timeout_check(&mut io, &mut deadline, 0),
            Ok(flcn::TIMEOUT)
        );
    }
}

#[cfg(test)]
#[path = "devinit_bringup_tests.rs"]
mod runtime_vram_tests;
