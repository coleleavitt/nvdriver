#[path = "../../src/nvidia/kernel/dma.rs"]
#[allow(dead_code)]
mod dma;
#[path = "../../src/nvidia/kernel/gpu.rs"]
#[allow(dead_code)]
mod gpu;
#[path = "../../src/nvidia/kernel/rom.rs"]
#[allow(dead_code)]
mod rom;
#[path = "../../src/nvidia/kernel/rom_cache.rs"]
mod rom_cache;
use core::{ffi::c_void, mem::MaybeUninit};
use nv_rs_core::gpu::rom_patch;
struct NoRegisterReads;
impl nv_rs_core::gpu::rom_transform::Registers for NoRegisterReads {
    fn read_selected(&mut self, _: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        panic!("fixture has no register conditions")
    }
}
use nv_rs_core::gpu::RuntimeVariant;
struct DcbLookup {
    calls: usize,
}
impl rom_patch::OffsetLookup for DcbLookup {
    fn legacy_100(&mut self, _: &[u8]) -> Result<u32, rom_patch::OffsetError> {
        self.calls += 1;
        Ok(0x1a0)
    }
    fn bit_108(&mut self, _: &[u8], _: u32) -> Result<u32, rom_patch::OffsetError> {
        panic!("unselected BIT callback")
    }
}
use std::sync::atomic::{AtomicU32, Ordering};
unsafe extern "C" {
    fn fixture_pci_create() -> *mut c_void;
    fn fixture_pci_close(pci: *mut c_void) -> i32;
    fn fixture_pci_remove(pci: *mut c_void);
    fn fixture_module_pins() -> u32;
    fn fixture_rom_reset(failure: u32, allocation_failure: u32);
    fn fixture_rom_buffers() -> u32;
    fn fixture_rom_reads() -> u32;
    fn fixture_rom_valid_image();
    fn fixture_rom_transform_image();
}
static DESTROYED: AtomicU32 = AtomicU32::new(0);
static LOCKED: AtomicU32 = AtomicU32::new(0);
struct Owner {
    gpu: *mut MaybeUninit<gpu::KernelGpu>,
    pci: *mut c_void,
}
unsafe extern "C" fn destroy(raw: *mut c_void) {
    unsafe {
        let owner = Box::from_raw(raw.cast::<Owner>());
        assert_eq!(LOCKED.load(Ordering::Acquire), 0);
        assert_eq!(fixture_pci_close(owner.pci), 0);
        drop(Box::from_raw(owner.gpu));
        DESTROYED.fetch_add(1, Ordering::AcqRel);
    }
}
unsafe extern "C" fn retry(_: *mut c_void) {
    panic!("unexpected cleanup retry")
}
unsafe extern "C" fn lock(_: *mut c_void) -> i32 {
    assert_eq!(LOCKED.swap(1, Ordering::AcqRel), 0);
    0
}
unsafe extern "C" fn unlock(_: *mut c_void) {
    assert_eq!(LOCKED.swap(0, Ordering::AcqRel), 1);
}
unsafe fn prepare() -> (*mut c_void, *mut gpu::KernelGpu, gpu::GpuLease) {
    unsafe {
        let pci = fixture_pci_create();
        let storage = Box::into_raw(Box::new(MaybeUninit::<gpu::KernelGpu>::uninit()));
        let owner = Box::into_raw(Box::new(Owner { gpu: storage, pci }));
        let info = gpu::ProbeInfo {
            vendor: 0x10de,
            device: 0x1db5,
            subvendor: 0x10de,
            subdevice: 0,
            boot0: 0x140000a1,
            boot1: 0,
            boot42: 0x14000000,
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
            0
        );
        let gpu = storage.cast();
        (pci, gpu, gpu::GpuLease::acquire_pinned(gpu).unwrap())
    }
}
#[test]
fn real_lease_capture_failure_cleanup_and_removal() {
    unsafe {
        let (pci, raw, lease) = prepare();
        for (failure, alloc_failure, bytes, expected) in [
            (0, 0, 0, -61),
            (0, 0, 3, -95),
            (0, 1, 16, -12),
            (2, 0, 16, -5),
        ] {
            fixture_rom_reset(failure, alloc_failure);
            let result = rom::PromSnapshot::capture_selected_prom(
                &lease,
                RuntimeVariant::PfMonolithic,
                bytes,
            );
            assert!(matches!(result, Err(e) if e == expected));
            assert_eq!(fixture_rom_buffers(), 0);
            assert_eq!(LOCKED.load(Ordering::Acquire), 0);
            assert_eq!(fixture_module_pins(), 1);
            assert_eq!(fixture_rom_reads(), if failure == 2 { 2 } else { 0 });
        }
        fixture_rom_reset(0, 0);
        fixture_rom_transform_image();
        let mut transformed =
            rom::PromSnapshot::capture_selected_prom(&lease, RuntimeVariant::PfMonolithic, 4096)
                .unwrap();
        assert_eq!(
            transformed
                .transform_candidate(128, &mut NoRegisterReads)
                .unwrap()
                .0,
            0
        );
        let transformed_bytes = transformed.bytes().unwrap();
        assert_eq!(transformed_bytes.len(), 3584);
        assert_eq!(transformed_bytes[2], 2);
        assert_eq!(&transformed_bytes[32..35], &[0xde, 0xad, 0xbe]);
        assert_eq!(
            transformed_bytes[..1024]
                .iter()
                .fold(0u8, |sum, b| sum.wrapping_add(*b)),
            0
        );
        drop(transformed);
        fixture_rom_reset(0, 0);
        fixture_rom_valid_image();
        let mut checked =
            rom::PromSnapshot::capture_selected_prom(&lease, RuntimeVariant::PfMonolithic, 512)
                .unwrap();
        assert_eq!(
            checked
                .validate_image(0x1db510de, 0x21, false, [0; 88])
                .unwrap()
                .status
                .0,
            0
        );
        assert_eq!(checked.descriptors::<4>().unwrap().entries().len(), 1);
        assert_eq!(checked.locate_bit(0).unwrap().offset, 0x80);
        assert_eq!(checked.locate_bit(99).unwrap().offset, 99);
        assert_eq!(checked.check_bit_versions(0x80, false).unwrap().0, 0);
        let mut state = rom_patch::State {
            bit_offset_2f8: 0,
            primary_510: 0xaabbccdd,
            dcb_17c: 0x11223344,
        };
        let mut lookup = DcbLookup { calls: 0 };
        assert_eq!(
            checked
                .verify_replacement(0x1db510de, false, false, &mut state, &mut lookup)
                .unwrap()
                .0,
            0
        );
        assert_eq!(state.bit_offset_2f8, 0x80);
        assert_eq!((state.primary_510, state.dcb_17c), (0xaabbccdd, 0x11223344));
        assert_eq!(lookup.calls, 1);
        state.bit_offset_2f8 = 0;
        assert_eq!(
            checked
                .verify_selected_dcb(RuntimeVariant::PfMonolithic, 0x1db510de, false, &mut state)
                .unwrap()
                .0,
            0
        );
        assert_eq!(state.bit_offset_2f8, 0x80);
        assert_eq!(
            checked.verify_selected_dcb(RuntimeVariant::Vf, 0x1db510de, false, &mut state),
            Err(rom::ImageError::Factory(nv_rs_abi::NvStatus::NOT_SUPPORTED))
        );
        assert_eq!(checked.normalize_prefix().unwrap().bytes, 512);
        drop(checked);
        fixture_rom_reset(0, 0);
        assert!(matches!(
            rom::PromSnapshot::capture_selected_prom(&lease, RuntimeVariant::Vf, 16),
            Err(-95)
        ));
        assert_eq!(fixture_rom_reads(), 0);
        let mut snapshot =
            rom::PromSnapshot::capture_selected_prom(&lease, RuntimeVariant::PfMonolithic, 16)
                .unwrap();
        assert_eq!(snapshot.source().max_bytes(), 0x80000);
        assert_eq!(
            &snapshot.bytes().unwrap()[..4],
            &0x12045678u32.to_le_bytes()
        );
        assert_eq!(fixture_rom_reads(), 4);
        assert_eq!(fixture_rom_buffers(), 1);
        assert_eq!(fixture_module_pins(), 2);
        gpu::nv_rs_gpu_mark_removed(raw);
        fixture_pci_remove(pci);
        gpu::nv_rs_gpu_release_driver(raw);
        assert_eq!(snapshot.bytes(), Err(-19));
        assert_eq!(
            snapshot.validate_image(0, 0, false, [0; 88]),
            Err(rom::ImageError::Unavailable(-19))
        );
        assert_eq!(
            snapshot.descriptors::<4>(),
            Err(rom::ImageError::Unavailable(-19))
        );
        assert_eq!(DESTROYED.load(Ordering::Acquire), 0);
        assert_eq!(
            snapshot.locate_bit(0),
            Err(rom::ImageError::Unavailable(-19))
        );
        assert_eq!(
            snapshot.verify_replacement(0x1db510de, false, false, &mut state, &mut lookup),
            Err(rom::ImageError::Unavailable(-19))
        );
        assert_eq!(lookup.calls, 1);
        assert_eq!(
            snapshot.transform_candidate(0, &mut NoRegisterReads),
            Err(rom::ImageError::Unavailable(-19))
        );
        drop(lease);
        assert_eq!(DESTROYED.load(Ordering::Acquire), 0);
        drop(snapshot);
        assert_eq!(fixture_rom_buffers(), 0);
        assert_eq!(fixture_module_pins(), 0);
        assert_eq!(DESTROYED.load(Ordering::Acquire), 1);
        fixture_rom_reset(0, 0);
        let mut cache = nv_rs_core::gpu::rom_cache::Cache::new(rom_cache::LinuxRomStorage);
        let a = cache
            .handoff(&[1, 0, 0, 0, 9, 0, 0, 0], 10, 1)
            .published
            .unwrap();
        let b = cache
            .handoff(&[2, 0, 0, 0, 8, 0, 0, 0], 10, 2)
            .published
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(cache.bytes(a).unwrap(), [2, 0, 0, 0, 8, 0, 0, 0]);
        assert_eq!(cache.references(a).unwrap(), 2);
        assert_eq!(fixture_rom_buffers(), 1);
        assert_eq!(cache.release(a).0, 0);
        assert_eq!(cache.release(b).0, 0);
        assert_eq!(cache.release(a).0, 0x40);
        assert_eq!(fixture_rom_buffers(), 1);
        drop(cache);
        assert_eq!(fixture_rom_buffers(), 0);
    }
}
