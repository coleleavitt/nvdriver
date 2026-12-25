//! Lifetime of the per-GPU InfoROM slots of the RM API node: claim, publication and release, and
//! the mount of the Pascal InfoROM that the VBIOS `RI` record locates
//! (`docs/gp10x-inforom-lifetime.md`). A submodule of `rmapi_node`, which keeps the slot storage
//! and calls this file from the activation paths.
use super::{
    Node, PciPromRegs, RmapiNodeLockGuard, GP100_INFOROM, GP100_INFOROM_OWNER, GP100_INFOROM_SLOTS,
    TESLA_CLOCKS,
};
use core::ptr;

unsafe extern "C" {
    fn nv_rs_ri_inforom() -> bool;
    fn nv_rs_pci_bdf(
        pci: *mut core::ffi::c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        function: *mut u8,
    ) -> bool;
}

/// Descriptor storage for the RI locator walk, reused under the RM API lock.
#[cfg(not(nv_rs_edu_guest))]
static mut RI_INFOROM_DESCRIPTORS: nv_rs_core::gpu::rom_descriptors::Descriptors<8> =
    nv_rs_core::gpu::rom_descriptors::Descriptors::EMPTY;
/// Private mount staging serialized by the RM API lock; never exposed through `GpuFacts`.
#[cfg(not(nv_rs_edu_guest))]
static mut GP100_INFOROM_READ_SCRATCH: nv_rs_core::gpu::gp100_inforom::Gp100InfoRom =
    nv_rs_core::gpu::gp100_inforom::Gp100InfoRom::EMPTY;

#[cfg(not(nv_rs_edu_guest))]
static mut GP100_INFOROM_FUNCTION: [u8; GP100_INFOROM_SLOTS] = [0; GP100_INFOROM_SLOTS];

/// The InfoROM slot of `(gpu_id, function)`: its own, else a free one (claimed). Runs under
/// the node lock (activation also holds the RM API lock).
///
/// # Safety
/// The caller holds the RMAPI node lock.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn gp100_inforom_slot(gpu_id: u32, function: u8) -> Option<usize> {
    if gpu_id == 0 {
        return None;
    }
    // SAFETY: the node lock protects the function identity paired with every slot owner.
    let functions = unsafe { &mut *ptr::addr_of_mut!(GP100_INFOROM_FUNCTION) };
    // SAFETY: the node lock protects both owner tables.
    if let Some(slot) = unsafe { gp100_inforom_owned_slot(gpu_id, function) } {
        return Some(slot);
    }
    // SAFETY: caller holds the node lock, which protects the owner table.
    let owners = unsafe { &mut *ptr::addr_of_mut!(GP100_INFOROM_OWNER) };
    let slot = owners.iter().position(|&o| o == 0)?;
    owners[slot] = gpu_id;
    functions[slot] = function;
    Some(slot)
}

/// Returns the slot already owned by `gpu_id`, without claiming a free slot.
///
/// # Safety
/// The caller holds the RMAPI node lock.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn gp100_inforom_owned_slot(gpu_id: u32, function: u8) -> Option<usize> {
    if gpu_id == 0 {
        return None;
    }
    // SAFETY: callers hold the node lock while inspecting the shared owner table.
    let owners = unsafe { &*ptr::addr_of!(GP100_INFOROM_OWNER) };
    // SAFETY: the same node lock protects the parallel function table.
    let functions = unsafe { &*ptr::addr_of!(GP100_INFOROM_FUNCTION) };
    owners
        .iter()
        .zip(functions.iter())
        .position(|(&owner, &owner_function)| owner == gpu_id && owner_function == function)
}

/// Registered PCI function for a GPU id, from the same probe record that created its facts row.
#[cfg(not(nv_rs_edu_guest))]
pub(super) fn gp100_inforom_pci_function(node: &Node, gpu_id: u32) -> Option<u8> {
    use nv_rs_core::inventory::CardInventory;

    let mut index = 0;
    while index < node.gpus.registered_count() {
        if let Some(card) = node.gpus.card(index)
            && card.info.gpu_id == gpu_id
        {
            return Some(card.info.pci_info.function);
        }
        index += 1;
    }
    None
}

#[cfg(not(nv_rs_edu_guest))]
pub(super) fn gp100_inforom_seed_function(
    arch: u32,
    gpu_id: u32,
    mut pci_bdf: impl FnMut() -> Option<(u32, u8)>,
) -> Option<u8> {
    if arch != 0x130 {
        return None;
    }
    let (bdf_gpu_id, function) = pci_bdf()?;
    (bdf_gpu_id == gpu_id).then_some(function)
}

/// Copies every semantic field without copying the padded aggregate as bytes.
/// A struct copy or a plain loop can become a `memcpy` call, which the kernel build cannot link;
/// `black_box` keeps each store a scalar one.
/// The exhaustive pattern fails to compile if `Gp100InfoRom` gains a field.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn copy_gp100_inforom(
    destination: &mut nv_rs_core::gpu::gp100_inforom::Gp100InfoRom,
    source: &nv_rs_core::gpu::gp100_inforom::Gp100InfoRom,
) {
    use nv_rs_core::gpu::gp100_inforom::{Gp100InfoRom, ObjectVersion, IMG_SIZE, MAX_OBJECTS, OBD_SIZE};

    let Gp100InfoRom {
        found,
        area,
        area_size,
        img,
        img_valid,
        obd,
        obd_valid,
        een_valid,
        een_on,
        versions,
        version_count,
    } = source;
    destination.found = core::hint::black_box(*found);
    destination.area = core::hint::black_box(*area);
    destination.area_size = core::hint::black_box(*area_size);
    let mut index = 0;
    while index < IMG_SIZE {
        destination.img[index] = core::hint::black_box(img[index]);
        index += 1;
    }
    destination.img_valid = core::hint::black_box(*img_valid);
    index = 0;
    while index < OBD_SIZE {
        destination.obd[index] = core::hint::black_box(obd[index]);
        index += 1;
    }
    destination.obd_valid = core::hint::black_box(*obd_valid);
    destination.een_valid = core::hint::black_box(*een_valid);
    destination.een_on = *een_on;
    index = 0;
    while index < MAX_OBJECTS {
        let ObjectVersion {
            tag,
            version,
            subversion,
        } = &versions[index];
        destination.versions[index].tag[0] = core::hint::black_box(tag[0]);
        destination.versions[index].tag[1] = core::hint::black_box(tag[1]);
        destination.versions[index].tag[2] = core::hint::black_box(tag[2]);
        destination.versions[index].version = core::hint::black_box(*version);
        destination.versions[index].subversion = core::hint::black_box(*subversion);
        index += 1;
    }
    destination.version_count = core::hint::black_box(*version_count);
}

/// Releases an InfoROM slot whose publication is no longer reachable from GPU facts.
/// Removal calls this only after the worker has stopped and GPU facts were removed under the
/// node lock. An activation whose Tesla P40 clock read failed calls it for this registration's
/// slot when that slot holds no InfoROM record, and one whose GV100 InfoROM read failed after it
/// dropped the reference. Runs under the node lock.
///
/// # Safety
/// The caller holds the node lock and has unpublished facts and joined the worker if retiring.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn gp100_inforom_release_slot(gpu_id: u32, slot: usize) {
    // SAFETY: callers hold the node lock, which serializes activation and removal updates to
    // the owner table and ensures no control reader can borrow this slot during clearing.
    let owners = unsafe { &mut *ptr::addr_of_mut!(GP100_INFOROM_OWNER) };
    // Every caller found the slot by GPU ID and PCI function, so the function matches.
    if owners.get(slot) == Some(&gpu_id) {
        owners[slot] = 0;
        // SAFETY: the same node lock protects the function identity paired with each owner.
        unsafe { (&mut *ptr::addr_of_mut!(GP100_INFOROM_FUNCTION))[slot] = 0 };
        // SAFETY: same node lock; the slot was owned by this GPU id and its publication is no
        // longer reachable, so no control reader can refer to it during clearing.
        unsafe { (&mut *ptr::addr_of_mut!(GP100_INFOROM))[slot].clear() };
        // SAFETY: the same node lock protects the clock record that shares this slot; its
        // publication is unreachable for the same reason.
        unsafe { (&mut *ptr::addr_of_mut!(TESLA_CLOCKS))[slot].clear() };
    }
}

/// Reads the Tesla P40 and P4 VBIOS clock tables into the slot shared with this registration's
/// InfoROM, and publishes them. After a failed read nothing is published, also when an earlier
/// activation had published the clocks, and the slot is released unless it holds this card's
/// InfoROM record.
///
/// # Safety
/// The caller holds the RM API lock and the RMAPI node lock, and `facts` is the live row of
/// `gpu_id`.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn activate_tesla_clocks(
    facts: &mut nv_rs_core::rmapi::gpu::GpuFacts,
    gpu_id: u32,
    function: Option<u8>,
    try_rd: impl FnMut(u64) -> Option<u32>,
) {
    facts.vbios_tesla_clocks = None;
    if !facts.has_tesla_clocks() {
        return;
    }
    let Some(function) = function else {
        return;
    };
    // SAFETY: the caller holds the node lock, which protects the shared owner table.
    let Some(slot) = (unsafe { gp100_inforom_slot(gpu_id, function) }) else {
        return;
    };
    // SAFETY: `slot` is owned by this registration and the node lock excludes readers while
    // the record is filled.
    let tables = unsafe { &mut (*ptr::addr_of_mut!(TESLA_CLOCKS))[slot] };
    facts.refresh_tesla_clocks(try_rd, tables);
    // SAFETY: the node lock still excludes every reader; the borrow above ended with the call.
    if unsafe { (&*ptr::addr_of!(TESLA_CLOCKS))[slot].read } {
        return;
    }
    facts.vbios_tesla_clocks = None;
    // SAFETY: the node lock protects the slot and its InfoROM record. `found` is only set
    // before a record is published, so a slot without it is referenced by no facts row.
    if !unsafe { (&*ptr::addr_of!(GP100_INFOROM))[slot].found } {
        // SAFETY: the slot belongs to this registration, its only reference was cleared above
        // and it holds no InfoROM record; the node lock keeps other readers out.
        unsafe { gp100_inforom_release_slot(gpu_id, slot) };
    }
}

/// Reads privately and publishes a Pascal InfoROM in the shared slot during activation.
/// No borrow into `node_ptr` crosses the reader call. The caller holds the RM API lock.
///
/// # Safety
/// The caller owns the RM API lock and `node_ptr` remains live until worker join.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn activate_gp100_inforom(
    node_ptr: *mut Node,
    gpu_id: u32,
    expected_function: u8,
    is_p100: bool,
    mut probe_identity_matches: impl FnMut() -> bool,
    mut read_p100: impl FnMut(&mut nv_rs_core::gpu::gp100_inforom::Gp100InfoRom) -> bool,
    mut read_ri: impl FnMut(&mut nv_rs_core::gpu::gp100_inforom::Gp100InfoRom) -> bool,
) -> bool {
    let function = {
        // SAFETY: the activation worker owns the RM API lock and `node_ptr` remains valid until
        // removal joins it; taking the node lock excludes row removal and control readers here.
        let _node_guard = unsafe { RmapiNodeLockGuard::acquire() };
        // SAFETY: activation's RM API lock keeps this registered node alive until worker join.
        let Some(node) = (unsafe { node_ptr.as_mut() }) else {
            return false;
        };
        // The function lookup below rejects a missing row as well as a mismatched function.
        if gp100_inforom_pci_function(node, gpu_id) != Some(expected_function) {
            return false;
        }
        let function = expected_function;
        // SAFETY: the node lock protects both the slot owner table and slot bytes.
        let cached_slot = if let Some(slot) = unsafe { gp100_inforom_owned_slot(gpu_id, function) }
        {
            // SAFETY: the node lock protects slot bytes from publication and retirement.
            let ir = unsafe { &(*ptr::addr_of!(GP100_INFOROM))[slot] };
            // After a failed read of `EEN` the InfoROM is read again, but only `EEN` is taken from it.
            (ir.found && ir.een_on.is_some()).then_some(slot)
        } else {
            None
        };
        if let Some(slot) = cached_slot {
            // SAFETY: the node lock is held and this slot remains owned by `gpu_id`.
            let ir = unsafe { &(*ptr::addr_of!(GP100_INFOROM))[slot] };
            // SAFETY: the node lock still excludes row removal.
            let Some(facts) = node.gpus.facts_mut(gpu_id) else {
                return false;
            };
            facts.gp100_inforom = Some(ir);
            return true;
        }
        function
    };

    // SAFETY: activation holds the RM API lock, which serializes this staging record; it is
    // private to the in-progress read and is not referenced by any facts row.
    let private = unsafe { &mut *ptr::addr_of_mut!(GP100_INFOROM_READ_SCRATCH) };
    private.clear();
    let found = if is_p100 {
        read_p100(private)
    } else {
        read_ri(private)
    };
    if !found || !private.found {
        return false;
    }
    // Check the attach identity after the complete reader: an MMIO transport can still
    // report success while a removed device returns all ones for PROM data.
    if !probe_identity_matches() {
        return false;
    }

    // SAFETY: activation still owns the RM API lock; the node guard serializes facts/slot
    // publication against removal and control readers.
    let _node_guard = unsafe { RmapiNodeLockGuard::acquire() };
    // SAFETY: activation's RM API lock keeps this registered node alive until worker join.
    let Some(node) = (unsafe { node_ptr.as_mut() }) else {
        return false;
    };
    if gp100_inforom_pci_function(node, gpu_id) != Some(function) {
        return false;
    }
    // The function lookup proves the row exists; facts_mut still checks its facts field
    // defensively, though no production path can make this lookup succeed with that field absent.
    let Some(facts) = node.gpus.facts_mut(gpu_id) else {
        return false;
    };
    // SAFETY: the node lock protects the owner table; claim only after successful private read.
    let Some(slot) = (unsafe { gp100_inforom_slot(gpu_id, function) }) else {
        return false;
    };
    facts.gp100_inforom = None;
    // SAFETY: `slot` is now owned by `gpu_id` and the node lock excludes readers during copy.
    let ir = unsafe { &mut (*ptr::addr_of_mut!(GP100_INFOROM))[slot] };
    if !ir.found {
        copy_gp100_inforom(ir, private);
    } else if ir.een_on.is_none() {
        (ir.een_valid, ir.een_on) = (private.een_valid, private.een_on);
    }
    facts.gp100_inforom = Some(&*ir);
    true
}

/// Retires a removed GPU's InfoROM slot after the runtime worker has joined.
///
/// # Safety
/// The caller must hold the RM API node lock, have removed the GPU facts, and stopped/joined
/// the device's runtime worker before calling this function.
#[cfg(not(nv_rs_edu_guest))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_rmapi_gpu_inforom_remove(gpu_id: u32, function: u8) {
    if gpu_id == 0 {
        return;
    }
    // SAFETY: caller holds the node lock, so owner and function tables remain stable.
    if let Some(slot) = unsafe { gp100_inforom_owned_slot(gpu_id, function) } {
        // SAFETY: facts were unpublished and the runtime worker joined before this entrypoint;
        // the node lock excludes every control reader while the slot is cleared.
        unsafe { gp100_inforom_release_slot(gpu_id, slot) };
    }
}

/// Locates and mounts the VBIOS RI block filesystem for Pascal. The
/// P100 PCIe 16 GB (15f8) also has an `RI` record, and on two boards it gives the offset and size
/// that the magic scan finds (#1454). It keeps the scan because the `RI` path has no run on that board.
///
/// Stock's gates (`inforom_locate::Gates`): `gpu+0x898` is evaluated from `NV_PMC_BOOT_1`.
/// Stock GP102..GP108 and GM10x..GV100 child tables contain Pmgr (`0x894574`,
/// `gpu+0x22e8`) and Spi (`0x824313`, `gpu+0x20f0`); for example, the GP102/GP104
/// table returned by `_nv030449rm` has 0x48 records at 0x05d804a0. `_nv057316rm`
/// returns success on P40 and GP107, and `_nv037150rm` sets `inforom+0x670`.
/// `_nv059935rm` requires only non-null Pmgr and Spi objects. `_nv059940rm`
/// (`0x063caf50`) passes OBJVBIOS `+0x514` as the DCB table offset. `_nv000059rm`
/// Static disassembly [D]: `_nv005958rm` assigns OBJDCB slot `+0x100` to `_nv021800rm`
/// before its chip-tag branches, so GP102..GP108 use the same legacy DCB offset read at
/// image `+0x36`;
/// `_nv000063rm` reads the byte at image+offset; `_nv000055rm` (`0x063bdd70`) stores it
/// into OBJVBIOS `+0x510` / OBJDCB `+0x17c`; `_nv000059rm` (`0x063bdeb0`) compares it
/// with `0x3f` and calls `_nv000057rm` (`0x063bd330`, the InfoROM SPI setup path) only
/// when greater. The Pascal corpus decoder found 347/354 DCB headers at 0x41 and 7/354
/// at 0x40 [I/corpus]. This static result has no dynamic confirmation of the parsed value.
/// The mount applies the same version threshold. Its low-pointer floor and read-error
/// refusals are nvdriver's fail-closed choices; stock behavior for absent, malformed,
/// or truncated DCB data is not established.
/// The later SPI flag/device represent runtime object state with no nvdriver counterpart;
/// allocation and object-construction failures remain unmodelled.
///
/// `_nv051772rm` also refuses (`0x10`) when `byte gpu+0x917`, `word gpu+0x918` or
/// `byte gpu+0x926` is nonzero. These are reset-in-progress flags, set by stock's own reset
/// paths (for example `_nv039110rm`: `0x8c300` bit 4, config `0x718 | 1`, then
/// `+0x917 = 1`); nvdriver performs no such reset, so there is no state to model. Stock
/// handles a lost GPU per register access, not with a gate: the mount is refused when
/// `NV_PMC_BOOT_0` differs from the value read at PCI probe (`_nv049706rm`'s signal, see
/// `inforom_locate::admits_mount`). The DCB-version gate into SPI setup is modelled; later
/// SPI object allocation/construction failures are not. Stock locates once on normal first
/// open and caches the result.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(super) unsafe fn mount_ri_block_fs(
    architecture: u32,
    implementation: u32,
    pci_device_id: u32,
    probe_boot0: u32,
    pci: *mut core::ffi::c_void,
    out: &mut nv_rs_core::gpu::gp100_inforom::Gp100InfoRom,
) -> bool {
    use nv_rs_core::gpu::inforom_locate::{admits_mount, Gates, PMC_BOOT_0, PMC_BOOT_1};
    use nv_rs_core::gpu::registers::RegisterIo;
    if architecture != 0x130 || pci_device_id >> 16 == 0x15f8 {
        return false;
    }
    // SAFETY: reads a module parameter.
    if !unsafe { nv_rs_ri_inforom() } {
        return false;
    }
    let mut regs = PciPromRegs { pci };
    let Ok(boot0) = regs.read32(PMC_BOOT_0) else {
        return false;
    };
    let Ok(boot1) = regs.read32(PMC_BOOT_1) else {
        return false;
    };
    // Pmgr and Spi are children of every chip admitted here. The SPI flag and device are
    // stock runtime state with no nvdriver counterpart; those later allocation/object
    // failures are not modelled (stock divergence SD-97, and inforom_locate's module doc).
    let gates = Gates {
        pmgr: true,
        vbios_path: true,
        spi_flag: true,
        spi_device: true,
    };
    if !admits_mount(boot0, probe_boot0, boot1, &gates) {
        return false;
    }
    let runtime = nv_rs_core::gpu::RuntimeVariant::PfMonolithic;
    let Ok(selection) = nv_rs_core::gpu::rom::PromSelection::select_for_inforom(
        architecture >> 4,
        implementation,
        runtime,
    ) else {
        return false;
    };
    let mut reader = nv_rs_core::gpu::rom_prom::Reader::new(selection, &mut regs);
    // SAFETY: mount_ri_block_fs runs only from activation under the RM API lock, which
    // serialises every use of this scratch descriptor table.
    let descriptors = unsafe { &mut *ptr::addr_of_mut!(RI_INFOROM_DESCRIPTORS) };
    if reader.descriptors_into(descriptors).is_err() {
        return false;
    }
    if !descriptors.is_zero_based() {
        // The Tesla P40 dump and #1454 trace evidence only the zero-based default PROM view.
        // Until a nonzero image base is translated through both RI reads and the mount, refuse it.
        return false;
    }
    // Static stock disassembly [D]: `_nv005958rm` assigns slot +0x100 to `_nv021800rm`
    // before its chip-tag branches, and `_nv021800rm` reads image+0x36 into OBJVBIOS+0x514;
    // `_nv000063rm` reads image+offset, `_nv000055rm` stores the byte into +0x510/+0x17c,
    // and `_nv000059rm` compares > 0x3f before the InfoROM SPI setup path. The helper's
    // low-pointer floor and bounded-read errors are nvdriver fail-closed choices because
    // stock behavior for absent, malformed, or truncated DCB data is not established.
    let dcb_version = nv_rs_core::gpu::rom_dcb::inforom_version(&mut |offset, width| {
        reader.read(offset, width)
    });
    if !matches!(dcb_version, Ok(Some(_))) {
        return false;
    }
    let location = nv_rs_core::gpu::inforom_locate::locate(
        descriptors.entries(),
        &mut |offset, width| reader.read(offset, width),
    );
    drop(reader);
    let Ok(Some(location)) = location else {
        return false;
    };
    if !gates.admit_device() {
        return false;
    }
    let Ok(e208) = regs.read32(nv_rs_core::gpu::inforom_locate::IFR_OFFSET_REGISTER) else {
        return false;
    };
    if location.flash_offset_on_card(e208).is_err() {
        return false;
    }
    let rd32 = |addr: u64| regs.read32(addr as u32).ok();
    nv_rs_core::gpu::gp100_inforom::read_at_into(
        rd32,
        location.offset,
        location.size,
        out,
    )
}

/// Runs `run` without the node lock, then takes the lock again. Returns `-ENODEV` (`-19`) if
/// `gpu_id` no longer names the registration it named before: PCI removal deletes the row before
/// it joins the activation worker, and the ID omits the PCI function, so a row found after `run`
/// can be another device. A GPU that never had a row (its registration failed) passes.
///
/// # Safety
/// `guard` holds the node lock, `node` is the live RM API node and stays live during `run`, and
/// no reference into it is used across this call.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn run_without_node_lock(
    guard: RmapiNodeLockGuard,
    node: *mut Node,
    gpu_id: u32,
    run: impl FnOnce(),
) -> Result<RmapiNodeLockGuard, i32> {
    // SAFETY: the caller's guard holds the node lock and `node` is live.
    let before = unsafe { (*node).gpus.instance_gen(gpu_id) };
    drop(guard);
    run();
    // SAFETY: the lock was released above, and the caller may sleep in RM lock order.
    let guard = unsafe { RmapiNodeLockGuard::acquire() };
    // SAFETY: the node lock is held again and `node` is still live.
    let after = unsafe { (*node).gpus.instance_gen(gpu_id) };
    if after != before {
        return Err(-19);
    }
    Ok(guard)
}

/// What the InfoROM read of a Pascal activation needs from its facts row, copied before the node
/// lock is released.
#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy)]
pub(super) struct LegacyInfoRomSeed {
    architecture: u32,
    implementation: u32,
    pci_device_id: u32,
    probe_boot0: u32,
    is_p100: bool,
    function: u8,
}

/// First InfoROM step of a pre-GSP activation, under the node lock: takes the seed for
/// [`read_legacy_inforom`] and reads the Tesla P40 clock tables. `None` for a Maxwell GPU, and when
/// `pci` does not give the PCI function of `gpu_id`.
///
/// # Safety
/// The caller holds the RM API lock and the RMAPI node lock, `facts` is the live row of `gpu_id`
/// and `pci` is its live PCI device.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn seed_legacy_inforom(
    facts: &mut nv_rs_core::rmapi::gpu::GpuFacts,
    gpu_id: u32,
    pci: *mut core::ffi::c_void,
    try_rd: impl FnMut(u64) -> Option<u32>,
) -> Option<LegacyInfoRomSeed> {
    let [arch, _, _] = facts.arch();
    let [architecture, implementation, _] = facts.arch();
    let pci_device_id = facts.pci_device_id;
    let probe_boot0 = facts.boot0;
    let is_p100 = facts.is_gp100() && pci_device_id >> 16 == 0x15f8;
    let function = gp100_inforom_seed_function(arch, gpu_id, || {
        let mut domain = 0u16;
        let mut bus = 0u8;
        let mut dev = 0u8;
        let mut function = 0u8;
        // SAFETY: `pci` is live for the caller and the outputs are locals of this closure.
        unsafe { nv_rs_pci_bdf(pci, &mut domain, &mut bus, &mut dev, &mut function) }.then_some((
            (u32::from(domain) << 16) | (u32::from(bus) << 8) | u32::from(dev),
            function,
        ))
    });
    // The P40 clock tables share this registration's InfoROM slot: both are claimed
    // under the same (gpu id, PCI function) owner. A failed read claims no slot.
    // SAFETY: the caller holds both locks and `facts` is the live row of `gpu_id`.
    unsafe { activate_tesla_clocks(facts, gpu_id, function, try_rd) };
    function.map(|function| LegacyInfoRomSeed {
        architecture,
        implementation,
        pci_device_id,
        probe_boot0,
        is_p100,
        function,
    })
}

/// Second InfoROM step of a pre-GSP activation: releases the node lock, reads and publishes the
/// InfoROM of a seeded GPU, and takes the lock again. The result is that of
/// [`run_without_node_lock`], also without a seed.
///
/// The private read is long and must not hold the node lock: it runs under the RM
/// API lock only, and `activate_gp100_inforom` takes the node lock itself around the
/// cached-slot lookup and the publication. Holding the guard here would take it twice.
///
/// # Safety
/// As for [`run_without_node_lock`]; the caller also holds the RM API lock, and `pci` is the live
/// PCI device of `gpu_id`.
#[cfg(not(nv_rs_edu_guest))]
pub(super) unsafe fn read_legacy_inforom(
    node_guard: RmapiNodeLockGuard,
    node: *mut Node,
    gpu_id: u32,
    pci: *mut core::ffi::c_void,
    seed: Option<LegacyInfoRomSeed>,
    try_rd: impl Fn(u64) -> Option<u32> + Copy,
) -> Result<RmapiNodeLockGuard, i32> {
    // SAFETY: the caller passes the held guard and the live node, and keeps no reference into it.
    // It holds the RM API lock during the read, so `node` and `pci` stay live until the worker join.
    unsafe {
        run_without_node_lock(node_guard, node, gpu_id, || {
            let Some(LegacyInfoRomSeed {
                architecture,
                implementation,
                pci_device_id,
                probe_boot0,
                is_p100,
                function,
            }) = seed
            else {
                return;
            };
            // Only the private InfoROM read is outside the node lock. The production slot
            // helper rechecks the facts row and PCI function before publishing its copy.
            activate_gp100_inforom(
                node,
                gpu_id,
                function,
                is_p100,
                || {
                    use nv_rs_core::gpu::registers::RegisterIo;
                    let mut regs = PciPromRegs { pci };
                    matches!(regs.read32(nv_rs_core::gpu::inforom_locate::PMC_BOOT_0), Ok(now)
                        if !nv_rs_core::gpu::inforom_locate::gpu_lost(now, probe_boot0))
                },
                |ir| {
                    // The scan finds the area that the board's `RI` record locates (#1454); the `RI`
                    // path has no run on this board, so the established P100 scan stays.
                    nv_rs_core::gpu::gp100_inforom::read_into(try_rd, ir)
                },
                |ir| {
                    mount_ri_block_fs(
                        architecture,
                        implementation,
                        pci_device_id,
                        probe_boot0,
                        pci,
                        ir,
                    )
                },
            );
        })
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
fn test_node_lock_held() -> bool {
    super::test_locks::DEPTH.get() != 0
}

#[cfg(all(test, not(nv_rs_edu_guest), feature = "host"))]
mod gp100_inforom_lifetime_tests {
    use super::super::{
        add_test_gpu, add_test_gpu_with_function, lock_test_engine_pool, nv_rs_rmapi_gpu_remove,
        test_after_next_node_lock, test_rmapi_node,
    };
    use super::{
        activate_gp100_inforom, activate_tesla_clocks, gp100_inforom_owned_slot,
        nv_rs_rmapi_gpu_inforom_remove, run_without_node_lock, test_node_lock_held,
        RmapiNodeLockGuard, GP100_INFOROM, GP100_INFOROM_FUNCTION, GP100_INFOROM_OWNER,
        TESLA_CLOCKS,
    };
    use core::{cell::Cell, ptr};
    use nv_rs_core::gpu::gp100_inforom::Gp100InfoRom;

    std::thread_local! {
        static OBSERVE_NODE: core::cell::Cell<(*mut super::Node, u32)> = const { core::cell::Cell::new((core::ptr::null_mut(), 0)) };
    }

    fn observe_before_publication() {
        assert!(test_node_lock_held());
        OBSERVE_NODE.with(|cell| {
            let (node, gpu_id) = cell.get();
            // The hook runs with the node lock; facts_ptr only reads the live test node.
            assert!(facts_ptr(node, gpu_id).is_none());
        });
    }

    fn facts_ptr(node: *mut super::Node, gpu_id: u32) -> Option<*const Gp100InfoRom> {
        // SAFETY: caller holds the node lock and the test owns this node while using the pointer.
        unsafe {
            (&*node)
                .gpus
                .facts(gpu_id)
                .and_then(|facts| facts.gp100_inforom)
                .map(|facts| facts as *const Gp100InfoRom)
        }
    }

    #[test]
    fn private_read_is_unlocked_full_copy_and_cached_activation_skips_reader() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu(test_node.node, 0x51, 0x1b06, 0x1300_00a2);
        let reads = Cell::new(0);
        let mut source = Gp100InfoRom::EMPTY;
        source.found = true;
        source.area = 0x39600;
        source.area_size = 0x8000;
        for (index, byte) in source.img.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3).wrapping_add(0x31);
        }
        source.img[0] = 0x31;
        source.img[63] = 0xa4;
        source.img_valid = true;
        for (index, byte) in source.obd.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(5).wrapping_add(0x7c);
        }
        source.obd[0] = 0x7c;
        source.obd[127] = 0xe2;
        source.obd_valid = true;
        for (index, version) in source.versions.iter_mut().enumerate() {
            version.tag = [index as u8, (index as u8).wrapping_add(1), 0xa5];
            version.version = index as u8 ^ 0x43;
            version.subversion = index as u8 ^ 0xc7;
        }
        source.versions[0].tag = *b"IMG";
        source.versions[0].version = 4;
        source.versions[0].subversion = 9;
        source.version_count = source.versions.len() as u8;
        OBSERVE_NODE.with(|cell| cell.set((test_node.node, gpu_id)));
        // SAFETY: the test serializes the global slot pool and observes it before publication.
        let slots_before = unsafe { (&*ptr::addr_of!(GP100_INFOROM)).to_vec() };

        // SAFETY: the test owns the node and serializes its test-global slot pool.
        unsafe {
            assert!(activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                reads.set(reads.get() + 1);
                *private = source;
                assert!(!test_node_lock_held(), "reader ran under node lock");
                // SAFETY: activation's node lock is released and the test owns the slot pool.
                assert_eq!(&*ptr::addr_of!(GP100_INFOROM), slots_before.as_slice());
                test_after_next_node_lock(observe_before_publication);
                true
            }));
            assert_eq!(reads.get(), 1);
            let _node_guard = RmapiNodeLockGuard::acquire();
            let published = &*facts_ptr(test_node.node, gpu_id).unwrap();
            assert!(*published == source, "published record differs from complete source");
            assert!(published.found);
            assert_eq!((published.area, published.area_size), (0x39600, 0x8000));
            assert_eq!(published.img[0], 0x31);
            assert_eq!(published.img[63], 0xa4);
            assert!(published.img_valid);
            assert_eq!(published.obd[0], 0x7c);
            assert_eq!(published.obd[127], 0xe2);
            assert!(published.obd_valid);
            assert_eq!(published.versions[0].tag, *b"IMG");
            assert_eq!((published.versions[0].version, published.versions[0].subversion), (4, 9));
            assert_eq!(published.version_count, source.versions.len() as u8);
            let first = published as *const Gp100InfoRom;
            drop(_node_guard);
            assert!(activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |_| {
                panic!("cached activation must not call the reader")
            }));
            let _node_guard = RmapiNodeLockGuard::acquire();
            assert_eq!(facts_ptr(test_node.node, gpu_id).unwrap(), first);
            assert_eq!(reads.get(), 1);
        }
    }

    #[test]
    fn failed_mount_claims_nothing_and_retry_publishes() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu(test_node.node, 0x52, 0x1b06, 0x1300_00a2);
        let reads = Cell::new(0);
        // SAFETY: the test owns the node and serializes its test-global slot pool.
        unsafe {
            assert!(!activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                reads.set(reads.get() + 1);
                private.clear();
                false
            }));
            assert_eq!(reads.get(), 1);
            assert!(facts_ptr(test_node.node, gpu_id).is_none());
            assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));
            assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER))
                .iter()
                .zip((&*ptr::addr_of!(GP100_INFOROM_FUNCTION)).iter())
                .any(|(&owner, &function)| owner == gpu_id && function == 0));
            assert!(activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                reads.set(reads.get() + 1);
                private.found = true;
                private.area = 0x8000;
                true
            }));
            assert_eq!(reads.get(), 2);
            assert_eq!((*facts_ptr(test_node.node, gpu_id).unwrap()).area, 0x8000);
            let _node_guard = RmapiNodeLockGuard::acquire();
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
        }
    }

    #[test]
    fn device_loss_after_either_reader_rejects_private_mount_and_allows_retry() {
        let _pool = lock_test_engine_pool();
        for (bus, is_p100) in [(0x5b, false), (0x5c, true)] {
            let test_node = test_rmapi_node();
            let gpu_id = add_test_gpu(test_node.node, bus, 0x1b06, 0x1300_00a2);
            let identity_checks = Cell::new(0);
            let reads = Cell::new(0);
            // SAFETY: the test owns the node and serializes its test-global slot pool.
            unsafe {
                assert!(!activate_gp100_inforom(
                    test_node.node,
                    gpu_id,
                    0,
                    is_p100,
                    || {
                        identity_checks.set(identity_checks.get() + 1);
                        identity_checks.get() > 1
                    },
                    |private| {
                        reads.set(reads.get() + 1);
                        private.found = true;
                        private.area = 0x8000;
                        true
                    },
                    |private| {
                        reads.set(reads.get() + 1);
                        private.found = true;
                        private.area = 0x8000;
                        true
                    },
                ), "changed BOOT_0 after the reader must reject the private mount");
                assert_eq!(reads.get(), 1);
                assert_eq!(identity_checks.get(), 1);
                assert!(facts_ptr(test_node.node, gpu_id).is_none());
                assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));

                assert!(activate_gp100_inforom(
                    test_node.node,
                    gpu_id,
                    0,
                    is_p100,
                    || {
                        identity_checks.set(identity_checks.get() + 1);
                        identity_checks.get() > 1
                    },
                    |private| {
                        reads.set(reads.get() + 1);
                        private.found = true;
                        private.area = 0x8000;
                        true
                    },
                    |private| {
                        reads.set(reads.get() + 1);
                        private.found = true;
                        private.area = 0x8000;
                        true
                    },
                ));
                assert_eq!(reads.get(), 2, "retry must run the reader again");
                assert_eq!(identity_checks.get(), 2);
                assert_eq!((*facts_ptr(test_node.node, gpu_id).unwrap()).area, 0x8000);
                let _node_guard = RmapiNodeLockGuard::acquire();
                nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
            }
        }
    }

    #[test]
    fn all_ones_prom_payload_is_not_a_device_identity_failure() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu(test_node.node, 0x5d, 0x1b06, 0x1300_00a2);
        // SAFETY: the test owns the node and serializes its test-global slot pool.
        unsafe {
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                true,
                || true,
                |private| {
                    private.found = true;
                    private.area = 0x8000;
                    private.img.fill(0xff);
                    true
                },
                |_| panic!("wrong RI reader"),
            ));
            let _node_guard = RmapiNodeLockGuard::acquire();
            let published = &*facts_ptr(test_node.node, gpu_id).unwrap();
            assert!(published.found);
            assert_eq!(published.img[0], 0xff);
            assert_eq!(published.img[published.img.len() - 1], 0xff);
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
        }
    }

    #[test]
    fn row_removed_during_and_at_publication_boundary_is_not_published() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        for bus in [0x53, 0x54] {
            let gpu_id = add_test_gpu(test_node.node, bus, 0x1b06, 0x1300_00a2);
            let removed = Cell::new(false);
            // SAFETY: this test owns the node and the reader removes only its own test row.
            unsafe {
                assert!(!activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                    private.found = true;
                    let _node_guard = RmapiNodeLockGuard::acquire();
                    assert_eq!(nv_rs_rmapi_gpu_remove(test_node.node, 0, bus, 0), 0);
                    removed.set(true);
                    if bus == 0x53 {
                        // The reader keeps working after removal; final publication must reject it.
                        private.area = 0x8000;
                    }
                    true
                }));
                assert!(removed.get());
                assert!(facts_ptr(test_node.node, gpu_id).is_none());
                assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));
            }
        }
    }

    #[test]
    fn different_function_reusing_gpu_id_cannot_receive_old_read() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x55, 0x1b06, 0x1300_00a2, 0);
        // SAFETY: this test owns the node and serializes its test-global slot pool.
        unsafe {
            assert!(!activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                private.found = true;
                let _node_guard = RmapiNodeLockGuard::acquire();
                assert_eq!(nv_rs_rmapi_gpu_remove(test_node.node, 0, 0x55, 0), 0);
                assert_eq!(add_test_gpu_with_function(test_node.node, 0x55, 0x1b06, 0x1300_00a2, 1), gpu_id);
                true
            }));
            let _node_guard = RmapiNodeLockGuard::acquire();
            assert!(facts_ptr(test_node.node, gpu_id).is_none());
            assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));
        }
    }

    /// The unlocked part of `activate_legacy_runtime`: only the registration that was there
    /// before it may continue, not a row that has the same GPU ID.
    #[test]
    fn unlocked_section_continues_only_with_the_same_registration() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let node = test_node.node;
        let gpu_id = add_test_gpu(node, 0x5b, 0x1b06, 0x1300_00a2);
        let remove = |bus: u8| {
            // SAFETY: the test owns the node; the section under test released the node lock.
            unsafe {
                let _node_guard = RmapiNodeLockGuard::acquire();
                assert_eq!(nv_rs_rmapi_gpu_remove(node, 0, bus, 0), 0);
            }
        };
        let section = |run: &dyn Fn()| {
            // SAFETY: the test owns the node and keeps no reference into it across the call.
            let relocked = unsafe {
                run_without_node_lock(RmapiNodeLockGuard::acquire(), node, gpu_id, || {
                    assert!(!test_node_lock_held());
                    run();
                })
            };
            assert_eq!(test_node_lock_held(), relocked.is_ok());
            relocked.map(drop)
        };

        assert_eq!(section(&|| ()), Ok(()));
        // Another GPU that comes and goes does not end this activation.
        assert_eq!(
            section(&|| {
                add_test_gpu(node, 0x5c, 0x1b06, 0x1300_00a2);
                remove(0x5c);
            }),
            Ok(())
        );
        // Replaced by the same function and by another one: a row exists, but it is not ours.
        for function in [0, 1] {
            let replaced = section(&|| {
                remove(0x5b);
                let new = add_test_gpu_with_function(node, 0x5b, 0x1b06, 0x1300_00a2, function);
                assert_eq!(new, gpu_id);
            });
            assert_eq!(replaced, Err(-19));
            // SAFETY: the test owns the node.
            assert!(unsafe { (*node).gpus.facts(gpu_id).is_some() });
        }
        assert_eq!(section(&|| remove(0x5b)), Err(-19));
        // No row before and none after: a GPU whose registration failed still starts.
        assert_eq!(section(&|| ()), Ok(()));
        // No row before, and another device registers during the section.
        let appeared = section(&|| {
            add_test_gpu(node, 0x5b, 0x1b06, 0x1300_00a2);
        });
        assert_eq!(appeared, Err(-19));
        remove(0x5b);
    }

    #[test]
    fn different_function_replacement_gets_fresh_slot_and_survives_old_retirement() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x5a, 0x1b06, 0x1300_00a2, 0);
        // SAFETY: the test owns the node and serializes the synthetic activation/removal sequence.
        unsafe {
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| false,
                |private| {
                    private.found = true;
                    private.area = 0x1234;
                    true
                },
            ));
            {
                let _node_guard = RmapiNodeLockGuard::acquire();
                assert_eq!(nv_rs_rmapi_gpu_remove(test_node.node, 0, 0x5a, 0), 0);
                assert_eq!(
                    add_test_gpu_with_function(test_node.node, 0x5a, 0x1b06, 0x1300_00a2, 1),
                    gpu_id
                );
            }

            let reads = Cell::new(0);
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                1,
                false,
                || true,
                |_| false,
                |private| {
                    reads.set(reads.get() + 1);
                    private.found = true;
                    private.area = 0x5678;
                    true
                },
            ));
            assert_eq!(
                reads.get(),
                1,
                "function-1 replacement must not reuse function-0's cached record"
            );

            // Both function-specific slots are live for this GPU id until each is retired.
            let function0_slot = (&*ptr::addr_of!(GP100_INFOROM_OWNER))
                .iter()
                .zip((&*ptr::addr_of!(GP100_INFOROM_FUNCTION)).iter())
                .position(|(&owner, &function)| owner == gpu_id && function == 0)
                .unwrap();

            let _node_guard = RmapiNodeLockGuard::acquire();
            let replacement = &*facts_ptr(test_node.node, gpu_id).unwrap();
            assert_eq!(replacement.area, 0x5678);
            let replacement_slot = (&*ptr::addr_of!(GP100_INFOROM_OWNER))
                .iter()
                .zip((&*ptr::addr_of!(GP100_INFOROM_FUNCTION)).iter())
                .position(|(&owner, &function)| owner == gpu_id && function == 1)
                .unwrap();
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 1);
            assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[function0_slot], gpu_id);
            assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[replacement_slot], 0);
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
            assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[function0_slot], 0);
        }
    }

    #[test]
    fn seed_gate_requires_pascal_architecture_and_matching_pci_bdf() {
        use super::gp100_inforom_seed_function;

        assert_eq!(gp100_inforom_seed_function(0x130, 0x123400, || Some((0x123400, 2))), Some(2));
        assert_eq!(gp100_inforom_seed_function(0x130, 0x123400, || Some((0x123500, 2))), None);
        assert_eq!(gp100_inforom_seed_function(0x120, 0x123400, || panic!("non-Pascal queried PCI")), None);
        assert_eq!(gp100_inforom_seed_function(0x130, 0x123400, || None), None);
    }

    #[test]
    fn replacement_before_slot_check_never_reads_for_the_new_function() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x58, 0x1b06, 0x1300_00a2, 1);
        // Activation belongs to function 0, but function 1 already owns the aliased id.
        // SAFETY: the test owns this node and serializes its test-global slot pool.
        unsafe {
            assert!(!activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| panic!("old activation must not run the P100 reader"),
                |_| panic!("old activation must not read for replacement function"),
            ));
            let _node_guard = RmapiNodeLockGuard::acquire();
            assert!(facts_ptr(test_node.node, gpu_id).is_none());
            assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));
        }
    }

    #[test]
    fn retirement_rechecks_owner_and_uses_the_post_join_entrypoint() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu(test_node.node, 0x56, 0x1b06, 0x1300_00a2);
        // SAFETY: test models C's post-worker-join stage; no activation can run in this test.
        unsafe {
            assert!(activate_gp100_inforom(test_node.node, gpu_id, 0, false, || true, |_| panic!("wrong P100 reader"), |private| {
                private.found = true;
                private.area = 0x1234;
                true
            }));
            let _node_guard = RmapiNodeLockGuard::acquire();
            assert_eq!(nv_rs_rmapi_gpu_remove(test_node.node, 0, 0x56, 0), 0);
            let slot = (&*ptr::addr_of!(GP100_INFOROM_OWNER))
                .iter().position(|&owner| owner == gpu_id).unwrap();
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 1);
            assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[slot], gpu_id);
            assert!((&*ptr::addr_of!(GP100_INFOROM))[slot].found);
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
            assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[slot], 0);
            assert!(!(&*ptr::addr_of!(GP100_INFOROM))[slot].found);
        }
    }

    #[test]
    fn p100_magic_reader_uses_the_private_slot_decision() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu(test_node.node, 0x57, 0x15f8, 0x1300_00a2);
        let mut ri_called = false;
        // SAFETY: the injected P100 reader and slot helper execute without a node-lock borrow.
        unsafe {
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                true,
                || true,
                |private| {
                    assert!(!test_node_lock_held());
                    let found = nv_rs_core::gpu::gp100_inforom::read_into(
                        |address| match address - nv_rs_core::gpu::gp100_inforom::PROM_BASE {
                            0 => Some(0x5346_464a),
                            4 => Some(2),
                            8 => Some(0x100),
                            _ => Some(u32::MAX),
                        },
                        private,
                    );
                    assert!(!test_node_lock_held(), "P100 scan ran under node lock");
                    found
                },
                |_| {
                    ri_called = true;
                    false
                },
            ));
            assert!(!ri_called, "P100 activation called RI reader");
            let _node_guard = RmapiNodeLockGuard::acquire();
            let published = &*facts_ptr(test_node.node, gpu_id).unwrap();
            assert!(published.found);
            assert_eq!((published.area, published.area_size), (0, 0x100));
        }
    }

    /// A PROM holding one board's Clock Domains, P-state 5.0 and Virtual P-state 2.0 tables,
    /// with the bytes those tables have in the Tesla P40 (VBIOS `86.02.23.00.01`). This is
    /// `TeslaRom` from `nv_rs_core`'s own tests: they are compiled only for that crate, which
    /// the kernel unit test links as a plain rlib, so the fixture cannot be shared.
    struct TeslaRom {
        clock_programming: [[u8; 2]; 9],
        /// P-state Table 5.0 clock entries of P8 and P0.
        pstates: [[[u8; 6]; 9]; 2],
        vpstate_header: &'static [u8],
        /// Level byte and the GPC2CLK and MCLK words of the four valid entries.
        vpstates: [(u8, u32, u32); 4],
    }

    const P40_ROM: TeslaRom = TeslaRom {
        #[rustfmt::skip]
        clock_programming: [[0x0c, 0x0c], [0x19, 0x19], [0x07, 0x0b], [0x1a, 0x1a], [0x0d, 0x13],
            [0xff, 0xff], [0xff, 0xff], [0x00, 0x06], [0x14, 0x18]],
        #[rustfmt::skip]
        pstates: [
            [[0x40, 0x04, 0x40, 0x04, 0x10, 0x01], [0x40, 0x04, 0x40, 0x04, 0x10, 0x01],
             [0x95, 0x01, 0x95, 0x41, 0x65, 0x00], [0x40, 0x04, 0x40, 0x04, 0x10, 0x01],
             [0x2a, 0x03, 0x2a, 0x83, 0xca, 0x00], [0x58, 0x02, 0x58, 0x02, 0x96, 0x00],
             [0x1c, 0x02, 0x1c, 0x02, 0x87, 0x00], [0x95, 0x01, 0x95, 0x41, 0x65, 0x00],
             [0x01, 0x00, 0x01, 0x40, 0x00, 0x00]],
            [[0x73, 0x04, 0x40, 0x84, 0xfd, 0x02], [0x89, 0x05, 0x89, 0x85, 0xea, 0x02],
             [0x1f, 0x0e, 0x1f, 0xce, 0x87, 0x03], [0x24, 0x05, 0x24, 0xc5, 0xb1, 0x02],
             [0x2a, 0x03, 0x2a, 0x83, 0xca, 0x00], [0x58, 0x02, 0x58, 0x02, 0x96, 0x00],
             [0x1c, 0x02, 0x1c, 0x02, 0x87, 0x00], [0x95, 0x01, 0x95, 0x41, 0x65, 0x00],
             [0x03, 0x00, 0x03, 0xc0, 0x00, 0x00]],
        ],
        #[rustfmt::skip]
        vpstate_header: &[0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x03, 0x02, 0xff, 0xff, 0x01,
            0xff, 0xff, 0xff, 0xff],
        vpstates: [
            (0x0f, 0x028b_ca2f, 0x0387_ce1f),
            (0x0f, 0x02fd_8bf6, 0),
            (0x0f, 0x028b_ca2f, 0),
            (0x0f, 0x02fd_8bf6, 0),
        ],
    };

    impl TeslaRom {
        const CLOCKS: usize = 0x400;
        const PSTATES: usize = 0x500;
        const VPSTATES: usize = 0x600;
        const PERF_TOKEN: usize = 0x300;

        fn prom(&self) -> std::vec::Vec<u8> {
            let mut rom = std::vec![0u8; 0x1000];
            let le32 = |rom: &mut std::vec::Vec<u8>, at: usize, v: usize| {
                rom[at..at + 4].copy_from_slice(&(v as u32).to_le_bytes())
            };
            rom[0x100..0x10b].copy_from_slice(b"\xff\xb8BIT\0\0\0\x0c\x06\x02");
            let sum = rom[0x100..0x10b]
                .iter()
                .fold(0u8, |acc, &b| acc.wrapping_add(b));
            rom[0x10b] = 0u8.wrapping_sub(sum);
            // Tokens 'C' v2 (data 0x200) and 'P' v2 (data 0x300, long enough for +0x98).
            rom[0x10c..0x118].copy_from_slice(b"C\x02\x0c\0\0\x02P\x02\xa0\0\0\x03");
            le32(&mut rom, 0x208, Self::CLOCKS);
            le32(&mut rom, Self::PERF_TOKEN, Self::PSTATES);
            le32(&mut rom, Self::PERF_TOKEN + 0x38, Self::VPSTATES);
            // The voltage rail table: one rail.
            le32(&mut rom, Self::PERF_TOKEN + 0x68, 0xb00);
            // hygiene-allow: test fixture
            rom[0xb00..0xb05].copy_from_slice(&[0x10, 5, 11, 1, 0]);

            rom[Self::CLOCKS..Self::CLOCKS + 7].copy_from_slice(&[0x10, 7, 9, 9, 2, 0xe8, 3]);
            for (i, usage) in [1u8, 2, 1, 2, 2, 0, 0, 1, 2].into_iter().enumerate() {
                let at = Self::CLOCKS + 7 + 9 * i;
                rom[at] = usage;
                rom[at + 1..at + 3].copy_from_slice(&self.clock_programming[i]);
            }
            // The fixed NVDCLK and PWRCLK, 600 and 540 MHz.
            for (i, mhz) in [(5usize, 600u16), (6, 540)] {
                let at = Self::CLOCKS + 7 + 9 * i + 3;
                rom[at..at + 2].copy_from_slice(&mhz.to_le_bytes());
            }

            rom[Self::PSTATES..Self::PSTATES + 6].copy_from_slice(&[0x50, 10, 3, 4, 6, 9]);
            for (slot, level) in [0x07u8, 0xff, 0xff, 0x0f].into_iter().enumerate() {
                let entry = Self::PSTATES + 10 + 57 * slot;
                rom[entry] = level;
                if level != 0xff {
                    let clocks = &self.pstates[usize::from(slot != 0)];
                    rom[entry + 3..entry + 57].copy_from_slice(clocks.as_flattened());
                }
            }

            let header = self.vpstate_header.len();
            rom[Self::VPSTATES..Self::VPSTATES + header].copy_from_slice(self.vpstate_header);
            for index in 0..15 {
                let entry = Self::VPSTATES + header + 41 * index;
                match self.vpstates.get(index) {
                    Some(&(level, gpc, mclk)) => {
                        rom[entry] = level;
                        le32(&mut rom, entry + 1, gpc as usize);
                        le32(&mut rom, entry + 9, mclk as usize);
                    }
                    None => rom[entry] = 0xff,
                }
            }
            rom
        }
    }

    /// The PROM reader `read_prom_vbios_tesla_clocks` takes, for the fixture image.
    fn p40_reading(rom: &[u8]) -> impl FnMut(u64) -> Option<u32> + '_ {
        move |address| {
            let at = (address - 0x30_0000) as usize;
            rom.get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        }
    }

    #[test]
    fn failed_tesla_clock_read_leaves_no_owner() {
        let _pool = lock_test_engine_pool();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x70, 0x1b38, 0x1320_00a1, 0);
        // SAFETY: the test owns the node and serializes the test-global slot pool.
        unsafe {
            let _node_guard = RmapiNodeLockGuard::acquire();
            let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
            assert!(facts.has_tesla_clocks());
            activate_tesla_clocks(facts, gpu_id, Some(0), |_| None);
            assert!(facts.vbios_tesla_clocks.is_none());
            assert!(!(&*ptr::addr_of!(GP100_INFOROM_OWNER)).contains(&gpu_id));
        }
    }

    #[test]
    fn tesla_clocks_and_inforom_share_one_slot_in_both_orders() {
        let _pool = lock_test_engine_pool();
        let rom = P40_ROM.prom();

        // The clock tables claim the slot first; the InfoROM activation uses it.
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x71, 0x1b38, 0x1320_00a1, 0);
        // SAFETY: the test owns the node and serializes the test-global slot pool.
        unsafe {
            let clock_slot = {
                let _node_guard = RmapiNodeLockGuard::acquire();
                let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
                activate_tesla_clocks(facts, gpu_id, Some(0), p40_reading(&rom));
                assert!(facts.vbios_tesla_clocks.unwrap().read);
                gp100_inforom_owned_slot(gpu_id, 0).unwrap()
            };
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| false,
                |private| {
                    private.found = true;
                    true
                },
            ));
            let _node_guard = RmapiNodeLockGuard::acquire();
            assert_eq!(gp100_inforom_owned_slot(gpu_id, 0), Some(clock_slot));
            let facts = (*test_node.node).gpus.facts(gpu_id).unwrap();
            assert!(facts.gp100_inforom.is_some());
            assert!(facts.vbios_tesla_clocks.is_some());
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
        }

        // The InfoROM claims the slot first; the clock tables use it.
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x72, 0x1b38, 0x1320_00a1, 0);
        // SAFETY: the test owns the node and serializes the test-global slot pool.
        unsafe {
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| false,
                |private| {
                    private.found = true;
                    true
                },
            ));
            let _node_guard = RmapiNodeLockGuard::acquire();
            let inforom_slot = gp100_inforom_owned_slot(gpu_id, 0).unwrap();
            let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
            activate_tesla_clocks(facts, gpu_id, Some(0), p40_reading(&rom));
            assert_eq!(gp100_inforom_owned_slot(gpu_id, 0), Some(inforom_slot));
            assert!(facts.vbios_tesla_clocks.unwrap().read);
            assert!((&*ptr::addr_of!(GP100_INFOROM))[inforom_slot].found);
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
        }
    }

    #[test]
    fn removal_releases_the_shared_tesla_clock_slot() {
        let _pool = lock_test_engine_pool();
        let rom = P40_ROM.prom();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x73, 0x1b38, 0x1320_00a1, 0);
        // SAFETY: the test owns the node and serializes the test-global slot pool.
        unsafe {
            let slot = {
                let _node_guard = RmapiNodeLockGuard::acquire();
                let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
                activate_tesla_clocks(facts, gpu_id, Some(0), p40_reading(&rom));
                gp100_inforom_owned_slot(gpu_id, 0).unwrap()
            };
            {
                let _node_guard = RmapiNodeLockGuard::acquire();
                assert_eq!(nv_rs_rmapi_gpu_remove(test_node.node, 0, 0x73, 0), 0);
                nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
                assert_eq!((&*ptr::addr_of!(GP100_INFOROM_OWNER))[slot], 0);
                assert_eq!((&*ptr::addr_of!(GP100_INFOROM_FUNCTION))[slot], 0);
                assert!(!(&*ptr::addr_of!(TESLA_CLOCKS))[slot].read);
            }
        }
    }

    #[test]
    fn a_second_activation_keeps_both_records() {
        let _pool = lock_test_engine_pool();
        let rom = P40_ROM.prom();
        let test_node = test_rmapi_node();
        let gpu_id = add_test_gpu_with_function(test_node.node, 0x74, 0x1b38, 0x1320_00a1, 0);
        // SAFETY: the test owns the node and serializes the test-global slot pool.
        unsafe {
            let first_slot = {
                let _node_guard = RmapiNodeLockGuard::acquire();
                let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
                activate_tesla_clocks(facts, gpu_id, Some(0), p40_reading(&rom));
                gp100_inforom_owned_slot(gpu_id, 0).unwrap()
            };
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| false,
                |private| {
                    private.found = true;
                    true
                },
            ));
            let first_inforom = {
                let _node_guard = RmapiNodeLockGuard::acquire();
                (*test_node.node)
                    .gpus
                    .facts(gpu_id)
                    .unwrap()
                    .gp100_inforom
                    .unwrap() as *const _
            };
            // A second activation re-reads the clock tables and keeps the cached InfoROM.
            {
                let _node_guard = RmapiNodeLockGuard::acquire();
                let facts = (*test_node.node).gpus.facts_mut(gpu_id).unwrap();
                activate_tesla_clocks(facts, gpu_id, Some(0), p40_reading(&rom));
                assert!(facts.vbios_tesla_clocks.unwrap().read);
                assert_eq!(facts.gp100_inforom.unwrap() as *const _, first_inforom);
            }
            assert!(activate_gp100_inforom(
                test_node.node,
                gpu_id,
                0,
                false,
                || true,
                |_| panic!("cached InfoROM must not be re-read"),
                |_| panic!("cached InfoROM must not be re-read"),
            ));
            let _node_guard = RmapiNodeLockGuard::acquire();
            let facts = (*test_node.node).gpus.facts(gpu_id).unwrap();
            assert_eq!(facts.gp100_inforom.unwrap() as *const _, first_inforom);
            assert!(facts.vbios_tesla_clocks.unwrap().read);
            assert_eq!(gp100_inforom_owned_slot(gpu_id, 0), Some(first_slot));
            nv_rs_rmapi_gpu_inforom_remove(gpu_id, 0);
        }
    }
}
