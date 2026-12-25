//! The GPU's class database and the engine removals of the first open.
//!
//! Original (580.178.04), all executed by `tools/check_rmapi_binary.py` on the GPU object
//! its own attach built (case `gpu-slice3b`):
//!
//! * `gpuBuildClassDB` `_nv030181rm` copies the class descriptor list (GPU+0xd90) into the
//!   database (GPU+0xdc8, count GPU+0xdd8), leaving out class 0xffffffff and the engine
//!   descriptor 0xb33b1500.
//! * `gpuStatePreInit` `_nv031220rm` starts with the missing-engine sweep: every engine of
//!   the init list that is not constructed, or whose presence check fails, is destroyed and
//!   passed to `gpuDeleteEngineOnPreInit` `_nv030262rm`, which deletes the database records
//!   of that engine descriptor (`_nv030260rm` -> `_nv013519rm`). On the traced V100 the
//!   sweep removes KernelNvlink (0xce681800), OBJDISP (0xd1755e00), KernelDisplay
//!   (0x55952e00) and OBJHDA (0xd3bfb400), in that order; only KernelDisplay owns records.
//! * The presence check of the two display engines (`_nv030195rm`, GPU+0x128) is the fuse
//!   query 0xff00003b of OBJFUSE (`_nv028946rm` -> `_nv029006rm`: fuse word 0xc04, shift 0,
//!   mask 1; present when the field is 0), read through `_nv029045rm` after the Jtag
//!   function `_nv039060rm` (register 0x1373a0).
//! * `gpuGetClassList` `_nv030463rm` lists the database, skipping a class equal to the one
//!   listed before it.
//!
//! * The copy-engine class update of KernelCE StateLoad (`_nv019120rm`, mirrored by
//!   `_nv039842rm`) deletes the records of each stubbed logical copy engine
//!   (`Stage::Loaded`, mask from `providers::kernel_ce`). On a V100 this removes no class
//!   from the list (0xc3b5 stays through the other engines) but it changes the engine table.
//!
//! Not modelled: the registry key `SuppressClassList` (absent).
use super::class_db_gv100::DESCRIPTORS;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Engine descriptor the database builder leaves out (`ENG_INVALID`).
pub const ENGINE_INVALID: u32 = 0xb33b_1500;
pub const ENGINE_KERNEL_DISPLAY: u32 = 0x5595_2e00;
/// Engine descriptor of copy engine 0 (`ENG_CE(0)`); the instance is the low byte.
pub const ENGINE_COPY: u32 = 0x793c_eb00;
/// Engine descriptor of encoder 0 (`ENG_NVENC(0)`); the instance is the low byte.
const ENGINE_NVENC: u32 = 0xe97b_6c00;
/// Register the Jtag function `_nv039060rm` reads before every fuse word.
pub const JTAG_REGISTER: u32 = 0x13_73a0;
/// Fuse word of id 0xff00003b: fuse block 0x21000 + 0xc04.
pub const DISPLAY_FUSE_REGISTER: u32 = 0x2_1c04;
/// The registers this producer needs from the hardware, in the original's read order.
pub const REGISTERS: [u32; 2] = [JTAG_REGISTER, DISPLAY_FUSE_REGISTER];
/// `NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE`: the capacity the handler `_nv022202rm` declares.
pub const CLASS_LIST_CAPACITY: u32 = 200;

/// What the attach-time fuse query of the display engines read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayFuse {
    /// BAR0 0x1373a0. Bit 3 clear makes `_nv029045rm` log an assertion; the fuse word is
    /// read and used all the same.
    pub jtag: u32,
    /// BAR0 0x21c04.
    pub fuse: u32,
}

impl DisplayFuse {
    /// `_nv028946rm`: the display engines are present when the fuse field is 0
    /// and is not a PCIe bus-loss / PRI fault word (`0xffff_ffff` / `0xbad0_0000..=0xbadf_ffff`).
    pub const fn display_present(&self) -> bool {
        !crate::gpu::bar0_poll::is_pri_fault_word(self.fuse) && (self.fuse & 1 == 0)
    }
}

/// State of the class database of one GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// After the attach: every record of the descriptor list.
    Constructed,
    /// After the missing-engine sweep of PreInit.
    Swept(DisplayFuse),
    /// After the copy-engine class update of KernelCE StateLoad as well: bit i of the mask
    /// names a stubbed logical copy engine (`providers::kernel_ce`).
    Loaded(DisplayFuse, u32),
}

impl Stage {
    /// Whether the records of `engine` have been deleted.
    pub const fn removed(&self, engine: u32) -> bool {
        match self {
            Stage::Constructed => false,
            Stage::Swept(fuse) => engine == ENGINE_KERNEL_DISPLAY && !fuse.display_present(),
            Stage::Loaded(fuse, stubbed) => {
                (engine == ENGINE_KERNEL_DISPLAY && !fuse.display_present())
                    || (engine & !0xff == ENGINE_COPY && (*stubbed >> (engine & 0xff)) & 1 != 0)
            }
        }
    }
}

/// Translates a GV100 class ID to the corresponding Maxwell (`0x110`/`0x120`), Pascal (`0x130`),
/// Turing (`0x160`), Ampere (`0x170`), Hopper (`0x180`), Ada (`0x190`), Blackwell
/// (`0x1a0`/`0x1b0`), or Rubin (`0x1c0`) class ID using the shared `chip_arch::primary_classes`,
/// `chip_arch::ChipProfile::usermode_class` and `gpu::display::MediaEngineProfile` tables, or
/// returns `None` when the class does not exist on that architecture (e.g. the Kepler/Maxwell/
/// Pascal doorbell `0xc361`, the Maxwell fault buffer `0xc369`, or NVENC on GA100/Hopper).
/// Turing's usermode doorbell is `0xc461` and its NVDEC/NVENC classes are `0xc4b0`/`0xc4b7`.
///
/// 3D graphics classes (`0xc397` -> `0xb097`/`0xb197`/`0xc097`/`0xc197`/`0xc597`/`0xc697`/`0xc797`/
/// `0xc997`/`0xcb97`/`0xcd97`/`0xce97`/`0xcf97`) are attached to GR (`0xd334df00`), not
/// `ENGINE_KERNEL_DISPLAY`, so headless and mining cards (`display_present == false`) continue to
/// expose 3D render classes for PRIME offload (#172).
pub const fn map_class_for_arch(arch: [u32; 3], class: u32) -> Option<u32> {
    use crate::gpu::chip_arch::{primary_classes_for_chip, ArchFamily};
    use crate::gpu::display::MediaEngineProfile;
    if (arch[0] & 0xf) != 0 {
        return Some(class);
    }
    let Some(family) = ArchFamily::from_boot42_arch(arch[0] >> 4) else {
        return Some(class);
    };
    let classes = primary_classes_for_chip(family, arch[0] >> 4, arch[1]);
    match class {
        0xc36f => Some(classes.channel as u32),
        0xc3c0 => Some(classes.compute as u32),
        0xc397 => Some(classes.graphics as u32),
        0xc3b5 => Some(classes.copy as u32),
        0xc361 => match family {
            ArchFamily::Kepler
            | ArchFamily::Maxwell1
            | ArchFamily::Maxwell2
            | ArchFamily::Pascal => None,
            ArchFamily::Volta => Some(0xc361),
            ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => Some(0xc461),
            ArchFamily::Hopper | ArchFamily::Blackwell1 => Some(0xc661),
            ArchFamily::Blackwell2 | ArchFamily::Rubin => Some(0xc761),
        },
        0xc369 => match family {
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => None,
            ArchFamily::Pascal => Some(0xb069),
            _ => Some(class),
        },
        // Tegra194 GV11B NVDEC (15480000.nvdec) and NVENC (154c0000.nvenc) are
        // Host1x SoC engines outside 17000000.gpu, not discrete BAR0 engines.
        0xc3b0 | 0xc3b7 if (arch[0] >> 4) == 0x15 => None,
        // Stock 580.178.04 on GM107 lists NVA0B0 (decoder) and NVC0B7 (encoder).
        0xc3b0 if arch[0] == 0x110 && arch[1] == 7 => Some(0xa0b0),
        0xc3b7 if arch[0] == 0x110 && arch[1] == 7 => Some(0xc0b7),
        // Classes of later chips that stock GM107 does not list: access counters, the UVM
        // software object, SEC2, P2P and the Volta display. NVKMS takes its display code from
        // this list. SD-117 names what else differs from stock.
        0xc365
        | 0xc076
        | 0xb6b9
        | 0x503b
        | 0x503c
        | 0xc370..=0xc373
        | 0xc37a
        | 0xc37b
        | 0xc37d
        | 0xc37e
            if arch[0] == 0x110 && arch[1] == 7 =>
        {
            None
        }
        // Only map the media classes through the chip profile for families whose channel
        // allocation path accepts those IDs (Turing and later). On Kepler/Maxwell/Pascal,
        // keep the previous pass-through IDs: GM204/GP100 advertise 0xb6b0/0xd0b7 or
        // 0xc1b0/0xc1b7 under the profile, which their allocator does not accept (#1894).
        0xc3b0 => match family {
            ArchFamily::Kepler
            | ArchFamily::Maxwell1
            | ArchFamily::Maxwell2
            | ArchFamily::Pascal => Some(class),
            _ => Some(MediaEngineProfile::for_chip(family, arch[1]).nvdec_class),
        },
        0xc3b7 => match family {
            ArchFamily::Kepler
            | ArchFamily::Maxwell1
            | ArchFamily::Maxwell2
            | ArchFamily::Pascal => Some(class),
            _ => MediaEngineProfile::for_chip(family, arch[1]).nvenc_class,
        },
        other => Some(other),
    }
}

/// GP102, GP104, GP106, GP107 and GP108: stock binds one class descriptor table to GP102 and
/// GP104 (`_nv030504rm`); those of GP106/GP107 (`_nv030505rm`) and GP108 (`_nv030506rm`) are the
/// same table in the same order without 0xc0e1 and the absent encoders.
const fn is_gp10x(arch: [u32; 3]) -> bool {
    matches!(arch, [0x130, 2 | 4 | 6 | 7 | 8, _])
}

/// Raw engine ownership in attach order, after the stage's engine deletions.
pub(super) fn stage_records(arch: [u32; 3], stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    let descriptors = if is_gp10x(arch) {
        super::class_db_gp104::DESCRIPTORS
    } else {
        &DESCRIPTORS
    };
    // Encoders the chip owns of the up to three in its table (`0xe97b_6c00..=2`): GP102 and
    // GP104 have two in the table itself.
    let encoders = match arch {
        [0x110, 7, _] | [0x130, 6 | 7, _] => 1,
        [0x130, 8, _] => 0,
        _ => 3,
    };
    descriptors.iter().copied().filter(move |(class, engine)| {
        *class != u32::MAX
            && *engine != ENGINE_INVALID
            && !(encoders..3).contains(&engine.wrapping_sub(ENGINE_NVENC))
            && !stage.removed(*engine)
    })
}

/// The database records in order: `_nv030181rm`, then the deletions of the stage.
pub fn records(stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    stage_records([0x140, 0, 0], stage)
}

/// The ECC counter classes of GP102, GP106, GP107 and GP108 differ from stock on purpose. NVML
/// takes them from the class list, and the allocator has no 0xa0e0, 0xa0e1 or 0xc0e1. It has the
/// GV100 pair 0xc3e0/0xc3e1 with its counter controls, so these chips list that pair instead (SD-117).
const fn listed_ecc_class(class: u32) -> Option<u32> {
    match class {
        0xa0e0 => Some(0xc3e0),
        0xa0e1 => Some(0xc3e1),
        0xc0e1 => None,
        other => Some(other),
    }
}

/// The GP10x table holds the chip's own classes; every other chip translates the GV100 table.
pub fn records_for_arch(arch: [u32; 3], stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    let own_table = is_gp10x(arch);
    stage_records(arch, stage).filter_map(move |(class, engine)| {
        let mapped = if own_table && arch[1] != 4 {
            listed_ecc_class(class)?
        } else if own_table {
            class
        } else {
            map_class_for_arch(arch, class)?
        };
        Some((mapped, engine))
    })
}

/// `gpuGetClassList` `_nv030463rm` with a list buffer and every engine accepted: writes the
/// classes to `list` (four bytes each) and returns their number, or status 0x3a when
/// more than `capacity` classes exist (the first `capacity` are still written).
pub fn class_list(stage: Stage, capacity: u32, list: &mut [u8]) -> Result<u32, NvStatus> {
    class_list_for_arch([0x140, 0, 0], stage, capacity, list)
}

pub fn class_list_for_arch(
    arch: [u32; 3],
    stage: Stage,
    capacity: u32,
    list: &mut [u8],
) -> Result<u32, NvStatus> {
    write_class_list(records_for_arch(arch, stage), capacity, Some(list))
}

/// `_nv030463rm` for one engine descriptor; without a list it only counts.
pub fn engine_class_list_for_arch(
    arch: [u32; 3],
    stage: Stage,
    descriptor: u32,
    capacity: u32,
    list: Option<&mut [u8]>,
) -> Result<u32, NvStatus> {
    let records = records_for_arch(arch, stage).filter(move |&(_, engine)| engine == descriptor);
    write_class_list(records, capacity, list)
}

pub fn write_class_list(
    records: impl Iterator<Item = (u32, u32)>,
    capacity: u32,
    mut list: Option<&mut [u8]>,
) -> Result<u32, NvStatus> {
    let mut count = 0u32;
    // The original's "previous class" starts at 0.
    let mut previous = 0u32;
    let mut overflow = false;
    for (class, _) in records {
        if class == previous {
            continue;
        }
        if let Some(list) = list.as_deref_mut() {
            let offset = count as usize * 4;
            if count < capacity && offset + 4 <= list.len() {
                crate::le::idx::put_u32(list, offset, class);
            } else {
                overflow = true;
            }
        }
        count += 1;
        previous = class;
    }
    if overflow {
        Err(status::INVALID_PARAM_STRUCT)
    } else {
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    const ABSENT: DisplayFuse = DisplayFuse { jtag: 0xa, fuse: 1 };
    const PRESENT: DisplayFuse = DisplayFuse { jtag: 0xa, fuse: 0 };

    #[test]
    fn database_sizes_of_a_gv100() {
        assert_eq!(DESCRIPTORS.len(), 121);
        assert_eq!(records(Stage::Constructed).count(), 118);
        assert_eq!(records(Stage::Swept(ABSENT)).count(), 109);
        assert_eq!(records(Stage::Swept(PRESENT)).count(), 118);
        let mut list = [0u8; 800];
        assert_eq!(class_list(Stage::Constructed, 200, &mut list), Ok(108));
        assert_eq!(class_list(Stage::Swept(ABSENT), 200, &mut list), Ok(99));
        // The nine display classes are the ones that go.
        let gone: Vec<u32> = records(Stage::Constructed)
            .filter(|(_, engine)| *engine == ENGINE_KERNEL_DISPLAY)
            .map(|(class, _)| class)
            .collect();
        assert_eq!(
            gone,
            [0x73, 0xc370, 0xc371, 0xc372, 0xc373, 0xc37a, 0xc37b, 0xc37d, 0xc37e]
        );
    }

    #[test]
    fn gp104_copy_classes_and_engine_instances_match_stock_attach() {
        let arch = [0x130, 4, 0xa1];
        let records: Vec<_> = records_for_arch(arch, Stage::Constructed).collect();
        let copy_engines = |class| {
            records
                .iter()
                .filter_map(|&(id, engine)| (id == class).then_some(engine))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            copy_engines(0xc0b5),
            (ENGINE_COPY..ENGINE_COPY + 6).collect::<Vec<_>>()
        );
        assert_eq!(
            copy_engines(0xc1b5),
            (ENGINE_COPY..ENGINE_COPY + 4).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_short_buffer_is_reported_after_filling_it() {
        let mut list = [0xa5u8; 16];
        assert_eq!(
            class_list(Stage::Constructed, 4, &mut list),
            Err(status::INVALID_PARAM_STRUCT)
        );
        assert_eq!(&list[..4], &0xfu32.to_le_bytes());
        assert_eq!(&list[12..], &0x93u32.to_le_bytes());
    }

    #[test]
    fn headless_mining_cards_expose_arch_3d_classes_with_display_fused_off() {
        // Verify Pascal (P106/P104/P102), Turing (CMP 30HX-50HX), Ampere (CMP 70HX/90HX),
        // and Ada expose their architecture's 3D class even when display is fused off (#172).
        let cases = [
            ([0x130, 0, 0xa1], 0xc097u32, 0xc0c0u32), // GP100
            ([0x130, 6, 0xa1], 0xc197u32, 0xc1c0u32), // GP106 (P106-100)
            ([0x130, 4, 0xa1], 0xc197u32, 0xc1c0u32), // GP104 (P104-100)
            ([0x130, 2, 0xa1], 0xc197u32, 0xc1c0u32), // GP102 (P102-100)
            ([0x160, 8, 0xa1], 0xc597u32, 0xc5c0u32), // TU116 (CMP 30HX)
            ([0x170, 2, 0xa1], 0xc797u32, 0xc7c0u32), // GA102 (CMP 90HX)
            ([0x190, 2, 0xa1], 0xc997u32, 0xc9c0u32), // AD102
        ];
        for (arch, expected_3d, expected_compute) in cases {
            let mut list = [0u8; 800];
            let count = class_list_for_arch(arch, Stage::Swept(ABSENT), 200, &mut list)
                .expect("headless class list must succeed");
            let classes: Vec<u32> = (0..count as usize)
                .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
                .collect();
            assert!(
                classes.contains(&expected_3d),
                "arch {arch:#x?} missing 3D class {expected_3d:#x} when display fused off"
            );
            assert!(
                classes.contains(&expected_compute),
                "arch {arch:#x?} missing compute class {expected_compute:#x}"
            );
            assert!(
                !classes.contains(&0x73),
                "display-fused headless board should not expose NV04_DISPLAY_COMMON"
            );
        }
    }

    #[test]
    fn map_class_for_arch_matches_chip_profile_across_all_splits() {
        use crate::gpu::chip_arch::profile_for;
        let cases = [
            (0x0e, 4), // GK104 (Kepler A)
            (0x0e, 6), // GK106 (Kepler A)
            (0x0f, 0), // GK110 (Kepler B)
            (0x10, 6), // GK208B (Kepler B graphics/compute, A channel)
            (0x10, 8), // GK208 (Kepler B graphics/compute, A channel)
            (0x11, 7), // GM107 (Maxwell1)
            (0x12, 4), // GM204 (Maxwell2)
            (0x13, 0), // GP100
            (0x13, 2), // GP102
            (0x14, 0), // GV100
            (0x16, 2), // TU102
            (0x17, 0), // GA100 (copy 0xc6b5)
            (0x17, 2), // GA102 (copy 0xc7b5)
            (0x18, 0), // GH100
            (0x19, 2), // AD102
            (0x1a, 0), // GB100 (Blackwell1)
            (0x1b, 2), // GB202 (Blackwell2)
            (0x1c, 0), // GR100 (Rubin)
        ];
        for (boot42_arch, boot42_impl) in cases {
            let profile = profile_for(boot42_arch, boot42_impl).expect("profile");
            let arch = [boot42_arch << 4, boot42_impl, 0xa1];
            assert_eq!(
                map_class_for_arch(arch, 0xc3c0),
                Some(u32::from(profile.compute_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc397),
                Some(u32::from(profile.three_d_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc36f),
                Some(u32::from(profile.channel_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc3b5),
                Some(u32::from(profile.copy_engine_class))
            );
        }
        // Explicitly assert GA100 vs GA10x copy class split and Blackwell1 vs Blackwell2 split.
        assert_eq!(map_class_for_arch([0x170, 0, 0], 0xc3b5), Some(0xc6b5));
        assert_eq!(map_class_for_arch([0x170, 2, 0], 0xc3b5), Some(0xc7b5));
        assert_eq!(map_class_for_arch([0x1a0, 0, 0], 0xc3c0), Some(0xcdc0));
        assert_eq!(map_class_for_arch([0x1b0, 2, 0], 0xc3c0), Some(0xcec0));
        assert_eq!(map_class_for_arch([0x1b0, 2, 0], 0xc3b5), Some(0xcab5));
        assert_eq!(map_class_for_arch([0x0f0, 0, 0], 0xc397), Some(0xa197));
        assert_eq!(map_class_for_arch([0x100, 6, 0], 0xc3c0), Some(0xa1c0));
        assert_eq!(map_class_for_arch([0x100, 6, 0], 0xc397), Some(0xa197));
        assert_eq!(map_class_for_arch([0x100, 8, 0], 0xc3c0), Some(0xa1c0));
        assert_eq!(map_class_for_arch([0x100, 8, 0], 0xc36f), Some(0xa06f));
    }

    #[test]
    fn map_class_for_arch_maps_doorbell_and_media_classes_per_chip_profile() {
        use crate::gpu::chip_arch::profile_for;
        use crate::gpu::display::MediaEngineProfile;
        // Discrete chips covering every family, with TU102/TU104/TU106 and the TU116/TU117
        // split called out explicitly so a Turing regression that only checks TU102 is caught.
        let cases = [
            (0x0e, 4),   // GK104 (Kepler)
            (0x11, 7),   // GM107: stock 580 reports NVA0B0 / NVC0B7 (special case)
            (0x11, 8),   // GM108
            (0x12, 4),   // GM204
            (0x13, 0),   // GP100
            (0x13, 2),   // GP102
            (0x13, 4),   // GP104
            (0x14, 0),   // GV100
            (0x16, 2),   // TU102
            (0x16, 4),   // TU104
            (0x16, 6),   // TU106
            (0x16, 7),   // TU117
            (0x16, 8),   // TU116
            (0x17, 0),   // GA100 (no NVENC)
            (0x17, 2),   // GA102
            (0x18, 0),   // GH100 (no NVENC)
            (0x19, 2),   // AD102
            (0x1a, 0),   // GB100
            (0x1b, 2),   // GB202
            (0x1b, 0xb), // GB20B
            (0x1c, 0),   // GR100 (Rubin)
        ];
        for (boot42_arch, boot42_impl) in cases {
            let profile = profile_for(boot42_arch, boot42_impl).expect("profile");
            let arch = [boot42_arch << 4, boot42_impl, 0xa1];
            assert_eq!(
                map_class_for_arch(arch, 0xc361),
                profile.usermode_class.map(u32::from),
                "usermode class for arch {boot42_arch:#x} impl {boot42_impl:#x}"
            );
            if (boot42_arch, boot42_impl) == (0x11, 7) {
                assert_eq!(map_class_for_arch(arch, 0xc3b0), Some(0xa0b0));
                assert_eq!(map_class_for_arch(arch, 0xc3b7), Some(0xc0b7));
                continue;
            }
            let legacy = matches!(
                profile.family,
                crate::gpu::chip_arch::ArchFamily::Kepler
                    | crate::gpu::chip_arch::ArchFamily::Maxwell1
                    | crate::gpu::chip_arch::ArchFamily::Maxwell2
                    | crate::gpu::chip_arch::ArchFamily::Pascal
            );
            let media = MediaEngineProfile::for_chip(profile.family, boot42_impl);
            let (nvdec, nvenc) = if legacy {
                (Some(0xc3b0), Some(0xc3b7))
            } else {
                (Some(media.nvdec_class), media.nvenc_class)
            };
            assert_eq!(
                map_class_for_arch(arch, 0xc3b0),
                nvdec,
                "NVDEC class for arch {boot42_arch:#x} impl {boot42_impl:#x}"
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc3b7),
                nvenc,
                "NVENC class for arch {boot42_arch:#x} impl {boot42_impl:#x}"
            );
        }
        // #1894 follow-up: GM204 and GP100 keep the legacy media IDs their allocator accepts;
        // their MediaEngineProfile IDs (0xb6b0/0xd0b7, 0xc1b0/0xc1b7) must not be advertised.
        for (boot42_arch, boot42_impl) in [(0x12u32, 4u32), (0x13, 0)] {
            let arch = [boot42_arch << 4, boot42_impl, 0xa1];
            assert_eq!(map_class_for_arch(arch, 0xc3b0), Some(0xc3b0));
            assert_eq!(map_class_for_arch(arch, 0xc3b7), Some(0xc3b7));
            let prof = MediaEngineProfile::for_chip(
                profile_for(boot42_arch, boot42_impl).unwrap().family,
                boot42_impl,
            );
            if (boot42_arch, boot42_impl) == (0x12, 4) {
                assert_eq!(prof.nvdec_class, 0xb6b0);
                assert_eq!(prof.nvenc_class, Some(0xd0b7));
            } else {
                assert_eq!(prof.nvdec_class, 0xc1b0);
                assert_eq!(prof.nvenc_class, Some(0xc1b7));
            }
        }
        // Turing's class IDs differ from Volta's for all three media/usermode classes.
        let tu106 = [0x160, 6, 0xa1];
        assert_eq!(map_class_for_arch(tu106, 0xc3b0), Some(0xc4b0));
        assert_eq!(map_class_for_arch(tu106, 0xc3b7), Some(0xc4b7));
        assert_eq!(map_class_for_arch(tu106, 0xc361), Some(0xc461));
        // GA100 has no NVENC class; Hopper exposes none either.
        assert_eq!(map_class_for_arch([0x170, 0, 0xa1], 0xc3b7), None);
        assert_eq!(map_class_for_arch([0x180, 0, 0xa1], 0xc3b7), None);
    }

    #[test]
    fn tu106_class_list_maps_turing_media_and_usermode_classes() {
        let classes_for = |impl_: u32| {
            let mut list = [0u8; 800];
            let count =
                class_list_for_arch([0x160, impl_, 0xa1], Stage::Swept(PRESENT), 200, &mut list)
                    .expect("Turing class list");
            (0..count as usize)
                .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        for impl_ in [2u32, 4, 6] {
            let classes = classes_for(impl_);
            for expected in [0xc46f, 0xc5c0, 0xc597, 0xc5b5, 0xc4b0, 0xc4b7, 0xc461] {
                assert!(
                    classes.contains(&expected),
                    "arch 0x160 impl {impl_:#x} missing {expected:#x}"
                );
            }
            for stale in [0xc36f, 0xc3c0, 0xc397, 0xc3b5, 0xc3b0, 0xc3b7, 0xc361] {
                assert!(
                    !classes.contains(&stale),
                    "arch 0x160 impl {impl_:#x} kept Volta class {stale:#x}"
                );
            }
        }
    }

    #[test]
    fn gp102_class_list_and_records_expose_both_pascal_dma_copy_a_and_b() {
        // GP102 (#371): present CE mask 0x0f (CE0..CE3 active, CE4..CE8 stubbed).
        let stage = Stage::Loaded(PRESENT, 0x1f0);
        let mut list = [0u8; 800];
        let count = class_list_for_arch([0x130, 2, 0xa1], stage, 200, &mut list)
            .expect("GP102 class list must succeed");
        let classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert_eq!(classes.iter().filter(|&&c| c == 0xc0b5).count(), 1);
        assert_eq!(classes.iter().filter(|&&c| c == 0xc1b5).count(), 1);

        let records: Vec<(u32, u32)> = records_for_arch([0x130, 2, 0xa1], stage).collect();
        for lce in 0..4u32 {
            assert!(records.contains(&(0xc0b5, ENGINE_COPY | lce)));
            assert!(records.contains(&(0xc1b5, ENGINE_COPY | lce)));
        }
        for lce in 4..9u32 {
            assert!(!records.contains(&(0xc0b5, ENGINE_COPY | lce)));
            assert!(!records.contains(&(0xc1b5, ENGINE_COPY | lce)));
        }

        // All CEs stubbed: neither copy class is exposed.
        let count_none = class_list_for_arch(
            [0x130, 2, 0xa1],
            Stage::Loaded(PRESENT, 0x1ff),
            200,
            &mut list,
        )
        .expect("stubbed-CE class list must succeed");
        let classes_none: Vec<u32> = (0..count_none as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert!(!classes_none.contains(&0xc0b5));
        assert!(!classes_none.contains(&0xc1b5));

        // GP100 exposes 0xc0b5 once and does not expose 0xc1b5.
        let count_gp100 =
            class_list_for_arch([0x130, 0, 0xa1], Stage::Swept(PRESENT), 200, &mut list)
                .expect("GP100 class list must succeed");
        let gp100_classes: Vec<u32> = (0..count_gp100 as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert_eq!(gp100_classes.iter().filter(|&&c| c == 0xc0b5).count(), 1);
        assert!(!gp100_classes.contains(&0xc1b5));
    }

    #[test]
    fn gv11b_filters_discrete_bar0_media_engines() {
        let mut list = [0u8; 800];
        let count = class_list_for_arch([0x150, 0xb, 0xa2], Stage::Swept(ABSENT), 200, &mut list)
            .expect("GV11B class list must succeed");
        let gv11b_classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        for expected in [0xc3c0, 0xc397, 0x902d, 0xc3b5, 0xc36f, 0xc361, 0xc369] {
            assert!(gv11b_classes.contains(&expected), "missing {expected:#x}");
        }
        assert!(!gv11b_classes.contains(&0xc3b0));
        assert!(!gv11b_classes.contains(&0xc3b7));
        assert!(!gv11b_classes.contains(&0x73));

        let gv100_count =
            class_list_for_arch([0x140, 0, 0xa1], Stage::Swept(ABSENT), 200, &mut list)
                .expect("GV100 class list must succeed");
        let gv100_classes: Vec<u32> = (0..gv100_count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert!(gv100_classes.contains(&0xc3b0));
        assert!(gv100_classes.contains(&0xc3b7));
    }

    #[test]
    fn gm107_media_classes_match_stock_gtx_850m() {
        let records: Vec<_> = records_for_arch([0x110, 7, 0xa2], Stage::Swept(ABSENT)).collect();
        let engines = |class| {
            records
                .iter()
                .filter_map(|&(id, engine)| (id == class).then_some(engine))
                .collect::<Vec<_>>()
        };
        assert_eq!(engines(0xa0b0), [0x8f99_e100]);
        assert_eq!(engines(0xc0b7), [0xe97b_6c00]);
        assert!(engines(0xc3b0).is_empty());
        assert!(engines(0xc3b7).is_empty());
    }

    /// The differences are those of SD-117.
    #[test]
    fn gm107_class_list_differs_from_stock_only_as_recorded() {
        let fixture = include_str!("../../../../../tests/oracles/gm107-class-list.txt");
        let mut stock: Vec<u32> = fixture
            .lines()
            .filter(|line| !line.starts_with('#'))
            .flat_map(str::split_whitespace)
            .map(|word| u32::from_str_radix(word, 16).unwrap())
            .collect();
        assert_eq!(stock.len(), 99);
        let mut listed: Vec<u32> = records_for_arch([0x110, 7, 0xa2], Stage::Constructed)
            .map(|(class, _)| class)
            .collect();
        for list in [&mut stock, &mut listed] {
            list.sort_unstable();
            list.dedup();
        }
        let only = |a: &[u32], b: &[u32]| -> Vec<u32> {
            a.iter()
                .copied()
                .filter(|class| !b.contains(class))
                .collect()
        };
        assert_eq!(only(&listed, &stock), [0xb06f, 0xc3e0, 0xc3e1]);
        assert_eq!(
            only(&stock, &listed),
            [0x917a, 0x917b, 0x917e, 0x927c, 0x9470, 0x9471, 0x947d, 0xa06f, 0xa16f]
        );
    }

    #[test]
    fn gp102_advertises_dual_nvenc_instances_and_drops_nvenc2() {
        let nvenc_records = |arch: [u32; 3], stage: Stage| -> Vec<(u32, u32)> {
            records_for_arch(arch, stage)
                .filter(|&(_, engine)| (engine & 0xffff_ff00) == 0xe97b_6c00)
                .collect()
        };

        // GP102 exposes NVENC0 and NVENC1 with the stock Pascal class 0xc2b7 and has no
        // NVENC2 in any stage.
        assert_eq!(
            nvenc_records([0x130, 2, 0xa1], Stage::Swept(ABSENT)),
            [(0xc2b7, 0xe97b_6c00), (0xc2b7, 0xe97b_6c01)]
        );
        assert_eq!(
            nvenc_records([0x130, 2, 0xa1], Stage::Swept(PRESENT)),
            [(0xc2b7, 0xe97b_6c00), (0xc2b7, 0xe97b_6c01)]
        );
        assert_eq!(
            nvenc_records([0x130, 2, 0xa1], Stage::Constructed),
            [(0xc2b7, 0xe97b_6c00), (0xc2b7, 0xe97b_6c01)]
        );
        // GV100 retains all three Volta NVENC descriptors.
        assert_eq!(
            nvenc_records([0x140, 0, 0xa1], Stage::Swept(ABSENT)),
            [
                (0xc3b7, 0xe97b_6c00),
                (0xc3b7, 0xe97b_6c01),
                (0xc3b7, 0xe97b_6c02),
            ]
        );
        let mut list = [0u8; 200 * 4];
        let count = class_list_for_arch([0x130, 2, 0xa1], Stage::Swept(ABSENT), 200, &mut list)
            .expect("GP102 class list must succeed");
        let classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert!(classes.contains(&0xc2b7));
        assert!(!classes.contains(&0xc3b7));
    }

    #[test]
    fn engine_invalid_classes_00f2_b0cc_506f_match_stock_nv030181rm() {
        for cls in [0x00f2u32, 0xb0cc, 0x506f] {
            assert!(
                DESCRIPTORS
                    .iter()
                    .any(|&(c, e)| c == cls && e == ENGINE_INVALID),
                "expected {cls:#x} in DESCRIPTORS with ENGINE_INVALID"
            );
        }
        let mut list = [0u8; 800];
        let count = class_list(Stage::Constructed, 200, &mut list).unwrap();
        let classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        for cls in [0x00f2u32, 0xb0cc, 0x506f] {
            assert!(
                !classes.contains(&cls),
                "stock _nv030181rm excludes ENGINE_INVALID class {cls:#x}"
            );
        }
    }
}
