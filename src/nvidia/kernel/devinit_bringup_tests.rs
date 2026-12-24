// In-crate tests need local callbacks to reach private gp104_runtime_vram; Cargo integration-test fixtures are separate crates.
use super::*;
use crate::gpu::{self, ProbeInfo};
use core::{ffi::c_void, mem::MaybeUninit};
use std::sync::atomic::{AtomicBool, Ordering};

unsafe extern "C" {
    fn fixture_pci_create() -> *mut c_void;
    fn fixture_pci_close(pci: *mut c_void) -> i32;
    fn fixture_pci_remove(pci: *mut c_void);
    fn fixture_mmio_enable();
    fn fixture_mmio_disable();
    fn fixture_mmio_set(offset: u64, value: u32);
    fn fixture_mmio_get(offset: u64) -> u32;
    fn fixture_mmio_fail_read(offset: u64);
    fn fixture_mmio_fail_read_again(offset: u64);
    fn fixture_mmio_fail_read_nth(offset: u64, nth: u32);
    fn fixture_mmio_after_reads(offset: u64, reads: u32, value: u32);
    fn fixture_mmio_after_reads_second(offset: u64, reads: u32, value: u32);
    fn fixture_mmio_halt_on_write(offset: u64, mask: u32);
    fn fixture_mmio_fail_after_write(offset: u64);
    fn fixture_mmio_writes() -> u32;
    fn fixture_live_dma() -> u32;
    fn fixture_dma_counts_reset();
    fn fixture_fail_nth_dma(n: u32);
    fn fixture_dma_unmap_count() -> u32;
    fn fixture_dma_release_count() -> u32;
    fn fixture_dma_close_count() -> u32;
    fn fixture_prom_set(bytes: *const u8, size: usize);
    fn fixture_firmware_set(bytes: *const u8, size: usize);
}

struct Owner {
    storage: *mut MaybeUninit<gpu::KernelGpu>,
    pci: *mut c_void,
}

trait ColdPostOutcome {
    fn refused(self) -> bool;
}
impl ColdPostOutcome for () {
    fn refused(self) -> bool {
        false
    }
}
impl ColdPostOutcome for Result<(), i32> {
    fn refused(self) -> bool {
        self.is_err()
    }
}

unsafe extern "C" fn destroy(raw: *mut c_void) {
    // SAFETY: nv_rs_gpu_release_driver invokes this after the operation guard is dropped.
    unsafe {
        let owner = Box::from_raw(raw.cast::<Owner>());
        assert_eq!(fixture_pci_close(owner.pci), 0);
        drop(Box::from_raw(owner.storage));
    }
}

unsafe extern "C" fn retry(_: *mut c_void) {
    panic!("unexpected cleanup retry")
}
static LOCKED: AtomicBool = AtomicBool::new(false);
unsafe extern "C" fn lock(_: *mut c_void) -> i32 {
    assert!(!LOCKED.swap(true, Ordering::AcqRel));
    0
}
unsafe extern "C" fn unlock(_: *mut c_void) {
    assert!(LOCKED.swap(false, Ordering::AcqRel));
}
fn mmio_writes() -> u32 {
    // SAFETY: the fixture accessor only reads its test-local write counter.
    unsafe { fixture_mmio_writes() }
}
fn mmio_set(offset: u64, value: u32) {
    // SAFETY: the fixture accessor mutates only its isolated test register map.
    unsafe { fixture_mmio_set(offset, value) }
}
fn dma_counts() -> (u32, u32, u32, u32) {
    // SAFETY: fixture counters read only test-local DMA mock state.
    unsafe {
        (
            fixture_live_dma(),
            fixture_dma_unmap_count(),
            fixture_dma_release_count(),
            fixture_dma_close_count(),
        )
    }
}
fn live_dma() -> u32 {
    // SAFETY: the fixture accessor reads only test-local DMA mock state.
    unsafe { fixture_live_dma() }
}
fn fail_fixture_read(offset: u64) {
    // SAFETY: the fixture accessor configures a read failure in its isolated test register map.
    unsafe { fixture_mmio_fail_read_again(offset) }
}

struct Fixture {
    pci: *mut c_void,
    raw: *mut gpu::KernelGpu,
}
impl Fixture {
    fn new(device: u16, state: DevinitProgress, posted: u32, unreadable: bool) -> Self {
        // SAFETY: the fixture owns a fresh PCI object and pinned GPU storage for this test.
        unsafe {
            let boot_family = match device {
                0x1c03 => 0x1360_0000,
                0x1c81 | 0x1cb3 => 0x1370_0000,
                0x1d01 => 0x1380_0000,
                _ => 0x1340_0000,
            };
            let boot0 = boot_family | 0xa1;
            let boot42 = boot_family;
            fixture_mmio_enable();
            fixture_mmio_set(0, boot0);
            fixture_mmio_set(0x2240c, posted);
            fixture_mmio_set(0x100ce0, 0x209);
            fixture_mmio_set(0x1140, 0x8c00_01fe);
            fixture_mmio_set(0x122310, 0x800);
            fixture_mmio_set(0x12232c, 0x800);
            fixture_mmio_set(0x1100, 0);
            fixture_mmio_set(0x9084, 0);
            if unreadable {
                fixture_mmio_fail_read(0x2240c);
            }
            let pci = fixture_pci_create();
            assert!(!pci.is_null());
            let storage = Box::into_raw(Box::new(MaybeUninit::<gpu::KernelGpu>::uninit()));
            let owner = Box::into_raw(Box::new(Owner { storage, pci }));
            let subdevice = if device == 0x1bb3 { 0x11d8 } else { 0 };
            let info = ProbeInfo {
                vendor: 0x10de,
                device,
                subvendor: 0x10de,
                subdevice,
                boot0,
                boot1: 0,
                boot42,
            };
            assert_eq!(
                gpu::nv_rs_gpu_prepare_owned(
                    pci,
                    &info,
                    storage.cast(),
                    owner.cast(),
                    Some(destroy),
                    Some(retry),
                    Some(lock),
                    Some(unlock)
                ),
                0,
                "device={device:#x}"
            );
            let raw = storage.cast::<gpu::KernelGpu>();
            let lease = gpu::GpuLease::acquire_pinned(raw).unwrap();
            // SAFETY: `lease` holds the owner alive while the operation mutex is acquired.
            let guard = lease.lock_register_io().unwrap();
            guard.devinit_progress().set(state);
            drop(guard);
            drop(lease);
            Self { pci, raw }
        }
    }
    fn run(&self, device: u16, allow: bool) -> Result<Option<u64>, i32> {
        // SAFETY: the test fixture retains the driver's base reference and this call is serialized.
        unsafe {
            let lease = gpu::GpuLease::acquire_pinned(self.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            let result = gp104_runtime_vram(
                &mut guard,
                device,
                allow,
                &Err(crate::firmware_pack::Error::Request(-123)),
            );
            drop(guard);
            drop(lease);
            result
        }
    }
    fn capture_prom(&self) -> Result<CapturedRom, i32> {
        // SAFETY: the test fixture retains the driver's base reference and this call is serialized.
        unsafe {
            let lease = gpu::GpuLease::acquire_pinned(self.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            let result = capture_gp104_prom(&mut guard);
            drop(guard);
            drop(lease);
            result
        }
    }
    fn finish_gv100_dma(
        &self,
        cpuctl: Result<u32, i32>,
        dma_addresses_published: bool,
    ) -> Result<(), i32> {
        // SAFETY: the fixture retains the GPU and serializes register access for this test.
        unsafe {
            let lease = gpu::GpuLease::acquire_pinned(self.raw).unwrap();
            if let Ok(value) = cpuctl {
                fixture_mmio_set(acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64, value);
            } else {
                fixture_mmio_fail_read(acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64);
            }
            fixture_dma_counts_reset();
            let mut guard = lease.lock_register_io().unwrap();
            let mut dma = LinuxDma::from_owned_pci(self.pci, 32).unwrap();
            let code = dma.allocate(4096, 4096).unwrap();
            let code_map = dma.map(&code).unwrap();
            let data = dma.allocate(4096, 4096).unwrap();
            let data_map = dma.map(&data).unwrap();
            finish_gv100_devinit_dma(
                &mut guard,
                dma,
                code,
                code_map,
                data,
                data_map,
                dma_addresses_published,
            )
        }
    }
    fn retained_cold_post_retry(&self) -> bool {
        // SAFETY: the fixture retains the GPU and serializes register access for this test.
        unsafe {
            let lease = gpu::GpuLease::acquire_pinned(self.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            cold_post_if_needed(&mut guard, None).refused()
        }
    }
    fn progress(&self) -> DevinitProgress {
        // SAFETY: the fixture holds the GPU owner and serializes register access.
        unsafe {
            let lease = gpu::GpuLease::acquire_pinned(self.raw).unwrap();
            let guard = lease.lock_register_io().unwrap();
            guard.devinit_progress().get()
        }
    }
}

fn synthetic_gv100_firmware(include_loader_header: bool) -> Vec<u8> {
    let payload_start = 48 + 2 * 64;
    let header_payload = [0u8; 16];
    let mut loader_header = header_payload;
    loader_header[0..4].copy_from_slice(&1u32.to_le_bytes());
    loader_header[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    let loader_code = [0x5au8; 0x100];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"NVRSFW01");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(if include_loader_header { 2u32 } else { 1u32 }).to_le_bytes());
    bytes.extend_from_slice(&[0; 32]);
    let descriptors = [
        (0x114_fb00u32, loader_header.as_slice(), payload_start),
        (0x114_fb18u32, loader_code.as_slice(), payload_start + loader_header.len()),
    ];
    for (descriptor, payload, offset) in descriptors.into_iter().skip(usize::from(!include_loader_header)) {
        for word in [descriptor, 0, 0, payload.len() as u32, payload.len() as u32, 0, offset as u32, 0] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&[0; 32]);
    }
    bytes.extend_from_slice(&loader_header);
    bytes.extend_from_slice(&loader_code);
    bytes
}

fn synthetic_gv100_prom() -> Vec<u8> {
    let mut rom = vec![0u8; GV100_DEVINIT_PROM_BYTES];
    rom[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\0");
    rom[0x108] = 12;
    rom[0x109] = 6;
    rom[0x10a] = 1;
    rom[0x10c] = 0x70;
    rom[0x10d] = 2;
    rom[0x10e..0x110].copy_from_slice(&4u16.to_le_bytes());
    rom[0x110..0x112].copy_from_slice(&0x200u16.to_le_bytes());
    rom[0x200..0x204].copy_from_slice(&0x300u32.to_le_bytes());
    rom[0x300..0x306].copy_from_slice(&[1, 6, 6, 1, 4, 1]);
    rom[0x306..0x30c].copy_from_slice(&[4, 1, 0, 4, 0, 0]);
    rom[0x400..0x404].copy_from_slice(&0x104u32.to_le_bytes());
    // The descriptor fields are deliberately synthetic, compact and bounded.
    for (at, value) in [
        (0x40c, 0u32), (0x410, 0u32), (0x414, 0x100u32), (0x418, 0u32),
        (0x41c, 0u32), (0x420, 0u32), (0x424, 0x100u32), (0x428, 0u32),
        (0x42c, 4u32),
    ] {
        rom[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    rom[0x530..0x534].copy_from_slice(&[1, 4, 8, 1]);
    rom[0x534..0x53c].copy_from_slice(&[1, 0, 0, 0, 0x20, 0, 0, 0]);
    rom[0x550..0x552].copy_from_slice(&1u16.to_le_bytes());
    rom[0x558..0x55c].copy_from_slice(&4u32.to_le_bytes());
    rom[0x55c..0x560].copy_from_slice(&0x600u32.to_le_bytes());
    rom[0x560..0x564].copy_from_slice(&8u32.to_le_bytes());
    rom[0x564..0x568].copy_from_slice(&0x610u32.to_le_bytes());
    rom[0x56c..0x56e].copy_from_slice(&4u16.to_le_bytes());
    rom
}
impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: no leases remain; removal consumes the fixture's base reference once.
        unsafe {
            gpu::nv_rs_gpu_mark_removed(self.raw);
            fixture_pci_remove(self.pci);
            gpu::nv_rs_gpu_release_driver(self.raw);
            fixture_mmio_disable();
        }
    }
}

#[test]
fn option_admitted_warm_posted_marker_falls_back_without_writes() {
    for device in [0x1b82, 0x1c03, 0x1c81, 0x1d01] {
        for state in [DevinitProgress::Fresh, DevinitProgress::Idle] {
            let fixture = Fixture::new(device, state, 2, false);
            mmio_set(0x1140, 0);
            mmio_set(0x122310, 0);
            mmio_set(0x12232c, 0);
            assert_eq!(mmio_writes(), 0);
            assert_eq!(fixture.run(device, false), Ok(None), "device={device:#x}");
            assert_eq!(mmio_writes(), 0, "device={device:#x}");
            let result = fixture.run(device, true);
            // The caller's ordinary geometry probe remains after this decision.
            assert_eq!(mmio_writes(), 0, "device={device:#x}");
            assert_eq!(result, Ok(None), "device={device:#x}");
            // A later identity-read fault also cannot add an earlier failure for a warm board.
            fail_fixture_read(0);
            assert_eq!(fixture.run(device, true), Ok(None), "device={device:#x}");
            assert_eq!(mmio_writes(), 0, "device={device:#x}");
        }
    }
}

#[test]
fn option_admitted_unreadable_marker_falls_back_without_writes() {
    for device in [0x1b82, 0x1c03, 0x1c81, 0x1d01] {
        for state in [DevinitProgress::Fresh, DevinitProgress::Idle] {
            let fixture = Fixture::new(device, state, 0, true);
            fail_fixture_read(0);
            assert_eq!(fixture.run(device, false), Ok(None), "device={device:#x}");
            assert_eq!(mmio_writes(), 0, "device={device:#x}");
            assert_eq!(fixture.run(device, true), Ok(None), "device={device:#x}");
            assert_eq!(mmio_writes(), 0, "device={device:#x}");
        }
    }
}

#[test]
fn clear_marker_still_enters_cold_attempt() {
    for device in [0x1b82, 0x1c03, 0x1c81, 0x1d01] {
        for state in [DevinitProgress::Fresh, DevinitProgress::Idle] {
            let fixture = Fixture::new(device, state, 0, false);
            assert_eq!(fixture.run(device, false), Ok(None), "device={device:#x}");
            assert_eq!(fixture.run(device, true), Err(-123), "device={device:#x}");
        }
    }
}

#[test]
fn launched_board_retries_even_with_posted_marker_and_retained_dma_refuses() {
    let retry = Fixture::new(0x1c81, DevinitProgress::LaunchIncomplete, 2, false);
    assert_eq!(retry.run(0x1c81, true), Err(-123));
    let pending = Fixture::new(0x1c81, DevinitProgress::BusPending, 2, false);
    assert!(pending.run(0x1c81, true).is_ok());
    assert!(mmio_writes() > 0);
    let retained = Fixture::new(0x1c81, DevinitProgress::DmaRetained, 2, false);
    assert_eq!(retained.run(0x1c81, true), Err(-5));
}

#[test]
fn gv100_dma_tail_retains_all_mappings_until_halted_is_proven() {
    for cpuctl in [Ok(0), Err(-5), Ok(u32::MAX), Ok(0xbad0_0000)] {
        let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
        assert_eq!(fixture.finish_gv100_dma(cpuctl, true), Err(-5));
        assert_eq!(dma_counts(), (2, 0, 0, 0));
        assert!(fixture.progress() == DevinitProgress::DmaRetained);
    }
}

#[test]
fn gv100_dma_tail_halted_path_cleans_up_normally() {
    let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
    assert_eq!(
        fixture.finish_gv100_dma(Ok(flcn::CPUCTL_HALTED), true),
        Ok(())
    );
    assert_eq!(dma_counts(), (0, 2, 2, 1));
}

#[test]
fn cold_post_real_launch_retains_dma_when_pmu_does_not_halt() {
    let firmware = synthetic_gv100_firmware(true);
    let prom = synthetic_gv100_prom();
    let image = nv_rs_core::gpu::vbios_devinit::parse_devinit_from_rom(&prom).unwrap();
    let mut code = vec![0u8; 0x8000];
    let mut data = vec![0u8; 0x8000];
    let packed = nv_rs_core::gpu::vbios_devinit::pack_devinit_buffers(&prom, &image, &mut code, &mut data).unwrap();
    assert_eq!(packed.code_buf_size, 0x100);
    // SAFETY: both fixture pointers remain valid for the duration of this test.
    unsafe {
        fixture_firmware_set(firmware.as_ptr(), firmware.len());
        fixture_prom_set(prom.as_ptr(), prom.len());
    }
    let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
    for (offset, value) in [
        (0x1728, 0), (0x1724, 0x4000_0000), (0x1594, 0x5000),
        (0x1598, 0x1000), (0x1584, 0), (0x10a100, 0),
    ] {
        mmio_set(offset, value);
    }
    // SAFETY: the fixture owns this GPU and serializes register access.
    let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
    assert!(loaded.is_ok(), "synthetic loader-code-only firmware must load");
    let result = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        fixture_dma_counts_reset();
        cold_post_if_needed(&mut guard, Some(&loaded))
    };
    assert_eq!(result, Err(-5));
    assert!(fixture.progress() == DevinitProgress::DmaRetained);
    assert_eq!(dma_counts(), (2, 0, 0, 0));
    // The CPUCTL START bit remains set because the test PMU never reports HALTED.
    // SAFETY: the fixture accessor reads only its isolated register map.
    let cpuctl = unsafe { fixture_mmio_get(acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64) };
    assert_ne!(cpuctl & flcn::CPUCTL_STARTCPU, 0);
    // SAFETY: clearing the mock pointers prevents later tests from observing these local buffers.
    unsafe {
        fixture_firmware_set(core::ptr::null(), 0);
        fixture_prom_set(core::ptr::null(), 0);
    }
}

#[test]
fn cold_post_real_halted_launch_requires_zero_status_and_valid_set_post() {
    let cases = [
        ("success", Some(2), false, false, false, Ok(())),
        ("clear post", Some(0), false, false, false, Err(-5)),
        ("post clears after launch", Some(2), false, false, true, Err(-5)),
        ("all ones post", Some(u32::MAX), false, false, false, Err(-5)),
        ("bad post", Some(0xbad0_0000), false, false, false, Err(-5)),
        ("post read error", Some(2), true, false, false, Err(-5)),
        ("launch read error", Some(2), false, true, false, Err(-5)),
    ];
    for (name, post, fail_post_read, fail_launch_read, clear_after_launch, expected) in cases {
        let firmware = synthetic_gv100_firmware(true);
        let prom = synthetic_gv100_prom();
        // SAFETY: both fixture pointers remain valid for this iteration.
        unsafe {
            fixture_firmware_set(firmware.as_ptr(), firmware.len());
            fixture_prom_set(prom.as_ptr(), prom.len());
        }
        let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
        for (offset, value) in [
            (0x1728, 0), (0x1724, 0x4000_0000), (0x1594, 0x5000),
            (0x1598, 0x1000), (0x1584, 0), (0x10a100, 0),
        ] {
            mmio_set(offset, value);
        }
        let cpuctl = acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64;
        let posted = vbios_devinit::REG_DEVINIT_COMPLETED as u64;
        // SAFETY: fixture controls only this test's MMIO map.
        unsafe {
            fixture_mmio_halt_on_write(cpuctl, flcn::CPUCTL_HALTED);
            if let Some(value) = post {
                fixture_mmio_after_reads(posted, 2, value);
            }
            if clear_after_launch {
                fixture_mmio_after_reads_second(posted, 3, 0);
            }
            if fail_post_read {
                fixture_mmio_fail_read_nth(posted, 3);
            }
            if fail_launch_read {
                fixture_mmio_fail_after_write(cpuctl);
            }
        }
        // SAFETY: fixture owns the live PCI object for the firmware request.
        let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
        // SAFETY: the fixture serializes this production-path cold-POST call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, Some(&loaded))
        };
        assert_eq!(result, expected, "case={name}");
        assert_eq!(dma_counts(), (0, 2, 2, 1), "case={name}");
        let expected_progress = if matches!(name, "success") {
            DevinitProgress::Fresh
        } else {
            DevinitProgress::PostUnconfirmed
        };
        assert!(fixture.progress() == expected_progress, "case={name}");
        // SAFETY: remove pointers before their backing Vec values leave scope.
        unsafe {
            fixture_firmware_set(core::ptr::null(), 0);
            fixture_prom_set(core::ptr::null(), 0);
        }
    }
}

#[test]
fn missing_firmware_preserves_fresh_behavior_and_refuses_unconfirmed_retry() {
    for (state, expected) in [
        (DevinitProgress::Fresh, Ok(())),
        (DevinitProgress::PostUnconfirmed, Err(-5)),
    ] {
        // SAFETY: this clears any stale fixture pointer before passing no firmware.
        unsafe { fixture_firmware_set(core::ptr::null(), 0) };
        let fixture = Fixture::new(0x1c81, state, 0, false);
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            cold_post_if_needed(&mut guard, None)
        };
        assert_eq!(result, expected);
        assert!(fixture.progress() == state);
    }
}

#[test]
fn unresolved_post_retry_dma_allocate_failure_stays_unconfirmed() {
    let firmware = synthetic_gv100_firmware(true);
    let prom = synthetic_gv100_prom();
    // SAFETY: fixture pointers remain valid for this test.
    unsafe {
        fixture_firmware_set(firmware.as_ptr(), firmware.len());
        fixture_prom_set(prom.as_ptr(), prom.len());
    }
    let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
    // SAFETY: fixture owns the live PCI object for the firmware request.
    let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
    // SAFETY: the fixture owns this GPU and serializes the production-path cold-POST call.
    let result = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        fixture_dma_counts_reset();
        fixture_fail_nth_dma(1);
        cold_post_if_needed(&mut guard, Some(&loaded))
    };
    assert_eq!(result, Err(-5));
    assert!(fixture.progress() == DevinitProgress::PostUnconfirmed);
    assert_eq!(dma_counts(), (0, 0, 0, 1));
    // SAFETY: remove pointers before their backing Vec values leave scope.
    unsafe {
        fixture_firmware_set(core::ptr::null(), 0);
        fixture_prom_set(core::ptr::null(), 0);
    }
}

#[test]
fn preos_image_is_staged_from_the_prom_or_leaves_no_memory() {
    for (app, failing_dma, expected) in [(1, 0, None), (4, 0, Some(-2)), (1, 1, Some(-12)), (1, 2, Some(-12))] {
        let mut prom = synthetic_gv100_prom();
        prom[0x306] = app;
        let fixture = Fixture::new(0x1c81, DevinitProgress::Idle, 2, false);
        // SAFETY: the PROM outlives its use here, and the fixture serializes the register access.
        unsafe {
            fixture_prom_set(prom.as_ptr(), prom.len());
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            fixture_fail_nth_dma(failing_dma);
            let staged = StagedPreos::read(&mut guard);
            fixture_prom_set(core::ptr::null(), 0);
            assert_eq!(staged.as_ref().err().copied(), expected, "app {app}, DMA {failing_dma}");
            if let Ok(staged) = staged {
                let address = |at: usize| u64::from_le_bytes(staged.descriptor[at..at + 8].try_into().unwrap());
                // The code is staged first, and the fixture hands out rising addresses.
                assert!(address(0x24) != 0 && address(0x24) < address(0x40));
                assert_eq!(live_dma(), 2);
                staged.release();
            }
        }
        assert_eq!((live_dma(), mmio_writes()), (0, 0), "app {app}, DMA {failing_dma}");
    }
}

#[test]
fn unresolved_post_retry_with_clear_marker_relaunches_and_finishes_idle() {
    let firmware = synthetic_gv100_firmware(true);
    let prom = synthetic_gv100_prom();
    // SAFETY: fixture pointers remain valid for this test.
    unsafe {
        fixture_firmware_set(firmware.as_ptr(), firmware.len());
        fixture_prom_set(prom.as_ptr(), prom.len());
    }
    let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
    for (offset, value) in [
        (0x1728, 0), (0x1724, 0x4000_0000), (0x1594, 0x5000),
        (0x1598, 0x1000), (0x1584, 0), (0x10a100, 0),
    ] {
        mmio_set(offset, value);
    }
    let cpuctl = acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64;
    let posted = vbios_devinit::REG_DEVINIT_COMPLETED as u64;
    // SAFETY: fixture controls only this test's MMIO map.
    unsafe {
        fixture_mmio_halt_on_write(cpuctl, flcn::CPUCTL_HALTED);
        fixture_mmio_after_reads(posted, 2, 2);
    }
    // SAFETY: fixture owns the live PCI object for the firmware request.
    let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
    // SAFETY: the fixture retains the GPU and serializes register access for this production call.
    let result = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        fixture_dma_counts_reset();
        cold_post_if_needed(&mut guard, Some(&loaded))
    };
    assert_eq!(result, Ok(()), "clear marker must relaunch");
    assert!(fixture.progress() == DevinitProgress::Idle, "successful retry must finish idle");
    assert_eq!(dma_counts(), (0, 2, 2, 1));
    // SAFETY: remove pointers before their backing Vec values leave scope.
    unsafe {
        fixture_firmware_set(core::ptr::null(), 0);
        fixture_prom_set(core::ptr::null(), 0);
    }
}

#[test]
fn unresolved_post_clear_marker_requires_scratch_zero_admission() {
    let firmware = synthetic_gv100_firmware(true);
    let prom = synthetic_gv100_prom();
    // SAFETY: fixture pointers remain valid throughout the loop.
    unsafe {
        fixture_firmware_set(firmware.as_ptr(), firmware.len());
        fixture_prom_set(prom.as_ptr(), prom.len());
    }
    for (name, scratch0, unreadable) in [
        ("unreadable", 0, true),
        ("all ones", u32::MAX, false),
        ("bit set", 1, false),
    ] {
        let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
        mmio_set(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64, scratch0);
        if unreadable {
            // SAFETY: fixture accessor configures only this fixture's scratch read.
            unsafe { fixture_mmio_fail_read(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64) };
        }
        // SAFETY: fixture owns the live PCI object for the firmware request.
        let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
        // SAFETY: the fixture owns the GPU and serializes this production-path call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, Some(&loaded))
        };
        assert_eq!(result, Err(-5), "case={name}");
        assert!(fixture.progress() == DevinitProgress::PostUnconfirmed, "case={name}");
        assert_eq!(dma_counts(), (0, 0, 0, 0), "case={name}: no launch");
    }
    // SAFETY: remove pointers before their backing Vec values leave scope.
    unsafe {
        fixture_firmware_set(core::ptr::null(), 0);
        fixture_prom_set(core::ptr::null(), 0);
    }
}

#[test]
fn unresolved_post_set_marker_resolves_without_scratch_admission() {
    for scratch0 in [u32::MAX, 1] {
        let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 2, false);
        mmio_set(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64, scratch0);
        // SAFETY: the fixture owns the GPU and serializes this production-path call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, None)
        };
        assert_eq!(result, Ok(()));
        assert!(fixture.progress() == DevinitProgress::Idle);
        assert_eq!(dma_counts(), (0, 0, 0, 0));
    }
}

#[test]
fn unresolved_post_retry_requires_valid_completion_evidence() {
    let cases = [
        ("clear after launch", Some(0), false),
        ("invalid after launch", Some(0xbad0_0000), false),
        ("unreadable after launch", None, true),
    ];
    for (name, post_after, fail_post_read) in cases {
        let firmware = synthetic_gv100_firmware(true);
        let prom = synthetic_gv100_prom();
        // SAFETY: both fixture pointers remain valid for this iteration.
        unsafe {
            fixture_firmware_set(firmware.as_ptr(), firmware.len());
            fixture_prom_set(prom.as_ptr(), prom.len());
        }
        let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
        for (offset, value) in [
            (0x1728, 0), (0x1724, 0x4000_0000), (0x1594, 0x5000),
            (0x1598, 0x1000), (0x1584, 0), (0x10a100, 0),
        ] {
            mmio_set(offset, value);
        }
        let cpuctl = acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64;
        let posted = vbios_devinit::REG_DEVINIT_COMPLETED as u64;
        // SAFETY: fixture controls only this test's MMIO map.
        unsafe {
            fixture_mmio_halt_on_write(cpuctl, flcn::CPUCTL_HALTED);
            fixture_mmio_after_reads(posted, 2, 2);
            if let Some(value) = post_after {
                fixture_mmio_after_reads_second(posted, 3, value);
            }
            if fail_post_read {
                fixture_mmio_fail_read_nth(posted, 3);
            }
        }
        // SAFETY: fixture owns the live PCI object for the firmware request.
        let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
        // SAFETY: the fixture serializes this production-path cold-POST call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, Some(&loaded))
        };
        assert_eq!(result, Err(-5), "case={name}");
        assert!(
            fixture.progress() == DevinitProgress::PostUnconfirmed,
            "case={name}: retry without completion evidence must stay unconfirmed"
        );
        assert!(fixture.progress() != DevinitProgress::Idle, "case={name}: must not enter idle");
        assert_eq!(dma_counts(), (0, 2, 2, 1), "case={name}");
        // SAFETY: remove pointers before their backing Vec values leave scope.
        unsafe {
            fixture_firmware_set(core::ptr::null(), 0);
            fixture_prom_set(core::ptr::null(), 0);
        }
    }
}

#[test]
fn unresolved_post_successive_retries_release_dma_until_valid_completion() {
    let firmware = synthetic_gv100_firmware(true);
    let prom = synthetic_gv100_prom();
    // SAFETY: fixture pointers remain valid for this test.
    unsafe {
        fixture_firmware_set(firmware.as_ptr(), firmware.len());
        fixture_prom_set(prom.as_ptr(), prom.len());
    }
    let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
    for (offset, value) in [
        (0x1728, 0), (0x1724, 0x4000_0000), (0x1594, 0x5000),
        (0x1598, 0x1000), (0x1584, 0), (0x10a100, 0),
    ] {
        mmio_set(offset, value);
    }
    let cpuctl = acr_load::PMU_BASE as u64 + flcn::CPUCTL as u64;
    let posted = vbios_devinit::REG_DEVINIT_COMPLETED as u64;
    // SAFETY: fixture controls only this test's MMIO map.
    unsafe { fixture_mmio_halt_on_write(cpuctl, flcn::CPUCTL_HALTED) };
    // SAFETY: fixture owns the live PCI object for the firmware request.
    let loaded = unsafe { LoadedPack::request_gv100(fixture.pci) };
    for attempt in 1..=2 {
        // The first marker read is clear, and the post-launch read is invalid.
        mmio_set(vbios_devinit::REG_DEVINIT_COMPLETED as u64, 0);
        // SAFETY: each schedule applies only to this fixture's marker reads.
        unsafe { fixture_mmio_after_reads(posted, 2, 0xbad0_0000) };
        // SAFETY: the fixture owns the GPU and serializes the production retry call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, Some(&loaded))
        };
        assert_eq!(result, Err(-5), "attempt={attempt}");
        assert!(fixture.progress() == DevinitProgress::PostUnconfirmed, "attempt={attempt}");
        assert_eq!(dma_counts(), (0, 2, 2, 1), "attempt={attempt}: DMA must be released");
    }
    // A third attempt sees a clear entry marker and a valid set completion marker.
    mmio_set(posted, 0);
    // SAFETY: this schedule applies to the next two marker reads only.
    unsafe { fixture_mmio_after_reads(posted, 2, 2) };
    // SAFETY: the fixture owns the GPU and serializes the production retry call.
    let result = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        fixture_dma_counts_reset();
        cold_post_if_needed(&mut guard, Some(&loaded))
    };
    assert_eq!(result, Ok(()));
    assert!(fixture.progress() == DevinitProgress::Idle);
    assert_eq!(dma_counts(), (0, 2, 2, 1));
    // SAFETY: remove pointers before their backing Vec values leave scope.
    unsafe {
        fixture_firmware_set(core::ptr::null(), 0);
        fixture_prom_set(core::ptr::null(), 0);
    }
}

#[test]
fn cold_post_entry_marker_read_error_fails_closed() {
    let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, true);
    // SAFETY: the fixture owns the GPU and serializes the register call.
    let result = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        fixture_dma_counts_reset();
        cold_post_if_needed(&mut guard, None)
    };
    assert_eq!(result, Err(-5));
    assert!(fixture.progress() == DevinitProgress::Fresh);
    assert_eq!(dma_counts(), (0, 0, 0, 0));
}

#[test]
fn cold_post_fresh_invalid_entry_marker_fails_closed() {
    for word in [u32::MAX, 0xbadf_3000] {
        let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, word, false);
        // SAFETY: the fixture owns the GPU and serializes the register call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            fixture_dma_counts_reset();
            cold_post_if_needed(&mut guard, None)
        };
        assert_eq!(result, Err(-5), "word={word:#x}");
        assert!(fixture.progress() == DevinitProgress::Fresh);
        assert_eq!(dma_counts(), (0, 0, 0, 0));
    }
}

#[test]
fn cold_post_progress_marker_and_retry_scratch_row_matrix() {
    let rows = [
        ("fresh read error", DevinitProgress::Fresh, None, true, Err(-5), DevinitProgress::Fresh),
        ("fresh ones", DevinitProgress::Fresh, Some(u32::MAX), false, Err(-5), DevinitProgress::Fresh),
        ("fresh bad", DevinitProgress::Fresh, Some(0xbadf_3000), false, Err(-5), DevinitProgress::Fresh),
        ("fresh clear", DevinitProgress::Fresh, Some(0), false, Ok(()), DevinitProgress::Fresh),
        ("fresh set", DevinitProgress::Fresh, Some(2), false, Ok(()), DevinitProgress::Fresh),
        ("idle read error", DevinitProgress::Idle, None, true, Err(-5), DevinitProgress::Idle),
        ("idle ones", DevinitProgress::Idle, Some(u32::MAX), false, Err(-5), DevinitProgress::Idle),
        ("idle bad", DevinitProgress::Idle, Some(0xbadf_3000), false, Err(-5), DevinitProgress::Idle),
        ("idle clear", DevinitProgress::Idle, Some(0), false, Ok(()), DevinitProgress::Idle),
        ("idle set", DevinitProgress::Idle, Some(2), false, Ok(()), DevinitProgress::Idle),
        ("retry read error", DevinitProgress::PostUnconfirmed, None, true, Err(-5), DevinitProgress::PostUnconfirmed),
        ("retry ones", DevinitProgress::PostUnconfirmed, Some(u32::MAX), false, Err(-5), DevinitProgress::PostUnconfirmed),
        ("retry bad", DevinitProgress::PostUnconfirmed, Some(0xbadf_3000), false, Err(-5), DevinitProgress::PostUnconfirmed),
        ("retry clear", DevinitProgress::PostUnconfirmed, Some(0), false, Err(-5), DevinitProgress::PostUnconfirmed),
        ("retry set", DevinitProgress::PostUnconfirmed, Some(2), false, Ok(()), DevinitProgress::Idle),
    ];
    for (name, state, marker, unreadable, expected, expected_state) in rows {
        let fixture = Fixture::new(0x1c81, state, marker.unwrap_or(0), unreadable);
        // SAFETY: this configures only the isolated fixture MMIO map.
        unsafe {
            fixture_dma_counts_reset();
            if state == DevinitProgress::PostUnconfirmed && marker == Some(0) {
                fixture_mmio_set(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64, 0);
            }
        }
        // SAFETY: the fixture owns the GPU and serializes the production call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            cold_post_if_needed(&mut guard, None)
        };
        assert_eq!(result, expected, "case={name}");
        assert!(fixture.progress() == expected_state, "case={name}");
        assert_eq!(dma_counts(), (0, 0, 0, 0), "case={name}: no firmware launch");
    }

    for (name, scratch, unreadable) in [
        ("retry scratch error", 0, true),
        ("retry scratch ones", u32::MAX, false),
        ("retry scratch bit set", 1, false),
        ("retry scratch valid", 0, false),
    ] {
        let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, false);
        // SAFETY: configure only the isolated retry scratch read.
        unsafe {
            fixture_mmio_set(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64, scratch);
            if unreadable {
                fixture_mmio_fail_read(nv_rs_core::gpu::acr_inputs::SCRATCH_BASE as u64);
            }
            fixture_dma_counts_reset();
        }
        // SAFETY: the fixture owns the GPU and serializes the production call.
        let result = unsafe {
            let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
            let mut guard = lease.lock_register_io().unwrap();
            cold_post_if_needed(&mut guard, None)
        };
        assert_eq!(result, Err(-5), "case={name}");
        assert!(fixture.progress() == DevinitProgress::PostUnconfirmed, "case={name}");
        assert_eq!(dma_counts(), (0, 0, 0, 0), "case={name}: no launch");
    }
}

#[test]
fn unresolved_post_retry_refuses_unreadable_marker_but_warm_post_is_noop() {
    assert!(cold_post_required(
        Ok(0),
        Err(-5),
        DevinitProgress::PostUnconfirmed
    ));
    assert!(!cold_post_required(Ok(0), Err(-5), DevinitProgress::Fresh));
    let fixture = Fixture::new(0x1c81, DevinitProgress::PostUnconfirmed, 0, true);
    // SAFETY: the fixture owns the GPU and serializes the register call.
    let first = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        cold_post_if_needed(&mut guard, None)
    };
    assert_eq!(first, Err(-5));
    assert!(fixture.progress() == DevinitProgress::PostUnconfirmed);

    let warm_fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 2, false);
    // SAFETY: the fixture owns the GPU and serializes the register call.
    let warm = unsafe {
        let lease = gpu::GpuLease::acquire_pinned(warm_fixture.raw).unwrap();
        let mut guard = lease.lock_register_io().unwrap();
        cold_post_if_needed(&mut guard, None)
    };
    assert_eq!(warm, Ok(()));
    assert!(warm_fixture.progress() == DevinitProgress::Fresh);
}

#[test]
fn gv100_unpublished_dma_cleanup_does_not_require_pmu_halt() {
    let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
    assert_eq!(fixture.finish_gv100_dma(Ok(0), false), Ok(()));
    assert!(fixture.progress() == DevinitProgress::Fresh);
    assert_eq!(dma_counts(), (0, 2, 2, 1));
}

#[test]
fn gv100_retained_progress_refuses_retry_without_mmio_or_replacing_owner() {
    let fixture = Fixture::new(0x1c81, DevinitProgress::Fresh, 0, false);
    assert_eq!(fixture.finish_gv100_dma(Ok(0), true), Err(-5));
    let writes = mmio_writes();
    assert_eq!(dma_counts().0, 2);
    assert!(fixture.retained_cold_post_retry());
    assert_eq!(mmio_writes(), writes);
    assert_eq!(dma_counts(), (2, 0, 0, 0));
}

#[test]
fn gv100_retained_progress_refuses_cold_post_before_side_effects() {
    let fixture = Fixture::new(0x1c81, DevinitProgress::DmaRetained, 0, false);
    let live_before = live_dma();
    let writes_before = mmio_writes();
    assert!(fixture.retained_cold_post_retry());
    assert_eq!(mmio_writes(), writes_before);
    assert_eq!(live_dma(), live_before);
}

#[test]
fn verified_models_ignore_option_for_all_states_and_markers() {
    for device in [0x1bb3, 0x1b81, 0x1cb3] {
        for state in [
            DevinitProgress::Fresh,
            DevinitProgress::Idle,
            DevinitProgress::LaunchIncomplete,
            DevinitProgress::BusPending,
            DevinitProgress::DmaRetained,
        ] {
            for (posted, unreadable) in [(0, false), (2, false), (0, true)] {
                let a = Fixture::new(device, state, posted, unreadable);
                let off = a.run(device, false);
                let off_writes = mmio_writes();
                drop(a);
                let b = Fixture::new(device, state, posted, unreadable);
                let on = b.run(device, true);
                let on_writes = mmio_writes();
                assert_eq!(
                    (on, on_writes),
                    (off, off_writes),
                    "device={device:#x} posted={posted} unreadable={unreadable}"
                );
            }
        }
    }
}

#[test]
fn capture_gp104_prom_checks_boot0_only_for_bar0_captures() {
    use super::rom_capture_tests::{write_minimal_devinit_payload, write_pci_rom_header};
    use crate::rom_acquire::acpi_chunk_tests::AcpiImageGuard;

    // BAR0 capture succeeds with healthy PMC_BOOT_0.
    let bar0_ok = Fixture::new(0x1bb3, DevinitProgress::Fresh, 0, false);
    mmio_set(u64::from(rom::PROM_BASE), 0x0002_aa55);
    let captured = bar0_ok
        .capture_prom()
        .expect("healthy PMC_BOOT_0 must accept BAR0 PROM capture");
    assert!(!captured.from_acpi());
    assert_eq!(captured.as_slice().len(), GV100_DEVINIT_PROM_BYTES);
    drop(bar0_ok);

    // BAR0 capture rejects invalid PMC_BOOT_0 values (`u32::MAX`, `0xbad*`) after the copy.
    for bad_boot0 in [u32::MAX, 0xbadf_1000] {
        let bar0_bad = Fixture::new(0x1bb3, DevinitProgress::Fresh, 0, false);
        mmio_set(u64::from(rom::PROM_BASE), 0x0002_aa55);
        mmio_set(0, bad_boot0);
        assert_eq!(
            bar0_bad.capture_prom().err(),
            Some(-5),
            "invalid post-copy PMC_BOOT_0={bad_boot0:#x} must reject BAR0 capture"
        );
    }

    // BAR0 capture rejects a failed post-copy PMC_BOOT_0 register read.
    let bar0_read_fail = Fixture::new(0x1bb3, DevinitProgress::Fresh, 0, false);
    mmio_set(u64::from(rom::PROM_BASE), 0x0002_aa55);
    fail_fixture_read(0);
    assert_eq!(
        bar0_read_fail.capture_prom().err(),
        Some(-5),
        "failed post-copy PMC_BOOT_0 read must reject BAR0 capture"
    );
    drop(bar0_read_fail);

    // ACPI capture must NOT perform the BAR0-only post-copy PMC_BOOT_0 check: it succeeds
    // even when PMC_BOOT_0 returns `u32::MAX`, `0xbad*`, or a failing MMIO read.
    let mut acpi_rom = std::vec![0u8; 4096];
    write_pci_rom_header(&mut acpi_rom, 0, 8, 0x00, true);
    write_minimal_devinit_payload(&mut acpi_rom, 0x100, 0x0900, 0x0900);
    let _acpi_guard = AcpiImageGuard::install(&acpi_rom);

    for bad_boot0 in [Some(u32::MAX), Some(0xbadf_1000), None] {
        let acpi_fx = Fixture::new(0x1bb3, DevinitProgress::Fresh, 0, false);
        mmio_set(u64::from(rom::PROM_BASE), 0);
        match bad_boot0 {
            Some(val) => mmio_set(0, val),
            None => fail_fixture_read(0),
        }
        let rom = acpi_fx
            .capture_prom()
            .expect("ACPI capture must not depend on post-copy PMC_BOOT_0 read");
        assert!(rom.from_acpi());
        assert_eq!(rom.as_slice(), acpi_rom.as_slice());
    }
}
