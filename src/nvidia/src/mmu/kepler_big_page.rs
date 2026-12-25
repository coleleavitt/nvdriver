//! Kepler GK10x big pages: the size switch and the order of the memory behind them.
//!
//! The page tables, the instance block words and the TLB invalidate are the same as Maxwell's
//! in `legacy_hal::mmu_v1`. As on GM10x one bit picks 64 or 128 KiB big pages for the whole
//! GPU, but the matching level 2 cache bit is in another register.
//!
//! Nothing here touches a register.
use crate::gpu::legacy_hal::mmu_v1::{MMU_CTRL_VM_PG_SIZE_64K, NV_PFB_PRI_MMU_CTRL};
use crate::gpu::legacy_hal::{readable_u32, MmioOp};

/// GM10x has this bit at `0x17e264`.
pub const LTC_BIG_PAGE_CTRL: u32 = 0x17_e8c0;
pub const LTC_BIG_PAGE_128K: u32 = 1 << 1;

/// Selects the big page size, 64 or 128 KiB (`_nv030945rm` of 470.256.02, which its installer
/// selects for GK10x; nouveau `gf100_fb_init_page` and `gk104_ltc_init`). `mmu` and `ltc` are
/// the values read from `NV_PFB_PRI_MMU_CTRL` and `LTC_BIG_PAGE_CTRL`. Page tables built for
/// the other size are invalid afterwards.
pub const fn set_size(bytes: u32, mmu: u32, ltc: u32) -> Option<[MmioOp; 2]> {
    if !readable_u32(mmu) || !readable_u32(ltc) {
        return None;
    }
    let (mmu, ltc) = match bytes {
        0x1_0000 => (mmu | MMU_CTRL_VM_PG_SIZE_64K, ltc & !LTC_BIG_PAGE_128K),
        0x2_0000 => (mmu & !MMU_CTRL_VM_PG_SIZE_64K, ltc | LTC_BIG_PAGE_128K),
        _ => return None,
    };
    Some([
        MmioOp::Write32 {
            reg: NV_PFB_PRI_MMU_CTRL,
            val: mmu,
        },
        MmioOp::Write32 {
            reg: LTC_BIG_PAGE_CTRL,
            val: ltc,
        },
    ])
}

/// Where the byte at physical address `addr` of a big page is when the same video memory is
/// read through 4 KiB pages or physical BAR1: bits 13:10 move to 15:12 and bits 15:14 to 11:10.
///
/// Measured on an NVS 510 (GK107) for pitch memory (kind 0), the same for both big page sizes.
/// Other boards may differ. Video memory therefore has to be used through one page size only.
pub const fn small_page_address(addr: u64) -> u64 {
    addr & !0xfc00 | (addr & 0x3c00) << 2 | (addr & 0xc000) >> 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::legacy_hal::{chip::ChipId, mmu_v1::*};

    const fn write(reg: u32, val: u32) -> MmioOp {
        MmioOp::Write32 { reg, val }
    }

    /// The BIOS of the NVS 510 leaves 64 KiB in the MMU and 128 KiB in the cache.
    #[test]
    fn the_size_is_set_in_the_mmu_and_the_cache() {
        let (mmu, ltc) = (0x0020_8001, 0x3f80_0ff3);
        assert_eq!(
            set_size(0x1_0000, mmu, ltc),
            Some([write(0x10_0c80, mmu), write(0x17_e8c0, 0x3f80_0ff1)])
        );
        assert_eq!(
            set_size(0x2_0000, mmu, 0x3f80_0ff1),
            Some([write(0x10_0c80, 0x0020_8000), write(0x17_e8c0, ltc)])
        );
        assert_eq!(set_size(0x1000, mmu, ltc), None);
        assert_eq!(set_size(0x1_0000, u32::MAX, ltc), None);
        assert_eq!(set_size(0x1_0000, mmu, 0xbadf_1000), None);
    }

    /// Places where the copy engine of the NVS 510 put data written through a big page.
    #[test]
    fn big_pages_order_the_memory_as_measured() {
        for (big, small) in [
            (0, 0),
            (0x3fc, 0x3fc),
            (0x1400, 0x5000),
            (0x1_2000, 0x1_8000),
        ] {
            assert_eq!(small_page_address(0x818_0000 + big), 0x818_0000 + small);
        }
        let mut seen = [false; 0x1_0000];
        for a in 0..0x1_0000 {
            let b = small_page_address(a) as usize;
            assert!(!core::mem::replace(&mut seen[b], true));
        }
    }

    /// The Maxwell encoders give the words the MMU of the NVS 510 accepted.
    #[test]
    fn the_maxwell_page_tables_ran_on_gk107() {
        let pde = encode_pde_multi(PdeMultiParams {
            aperture_big: PdeAperture::VideoMemory,
            size: PdeSize::Full,
            addr_big: 0x808_0000,
            vol_big: false,
            aperture_small: PdeAperture::VideoMemory,
            vol_small: false,
            addr_small: 0x804_0000,
        });
        assert_eq!(pde, 0x0008_0401_0008_0801);
        let pte = |valid, privilege, read_only, phys_addr| {
            encode_pte(PteParams {
                valid,
                privilege,
                read_only,
                encrypted: false,
                phys_addr,
                peer_id: 0,
                volatile: false,
                aperture: PteAperture::VideoMemory,
                lock: false,
                kind: NV_MMU_PTE_KIND_PITCH,
                comptagline: 0,
                read_disable: false,
                write_disable: false,
            })
        };
        assert_eq!(pte(true, false, false, 0x818_0000), 0x8_1801);
        // Writes faulted.
        assert_eq!(pte(true, false, true, 0x818_0000), 0x8_1805);
        // An invalid big entry with the privilege bit faulted although the 4 KiB entry was valid.
        assert_eq!(pte(false, true, false, 0), 2);

        let walk = |va, shift| {
            let w = walk_va(va, shift).unwrap();
            (w.pde_index, w.big_pte_index, w.small_pte_index)
        };
        assert_eq!(walk(0x418_0000, 16), (1, 24, 0x180));
        assert_eq!(walk(0x418_0000, 17), (0, 524, 0x4180));

        let vram = PdeAperture::VideoMemory;
        let inst = encode_inst_pdb(ChipId::Gk107, 0x802_0000, vram, false, true, 0, u64::MAX);
        assert_eq!((inst.word_200, inst.word_204), (0x802_0000, 0));
        assert_eq!(inst.va_limit_208, 0xff_ffff_ffff);
        let ops = encode_tlb_invalidate_mmio(TlbInvalidateParams {
            pdb_phys: 0x802_0000,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: false,
            hubtlb_only: false,
            sys_membar: false,
            ack_type: 0,
        });
        let done = MmioOp::Poll32 {
            reg: 0x10_0c80,
            mask: 0x8000,
            expect: 0x8000,
        };
        assert_eq!(
            ops,
            [
                write(0x10_0cb8, 0x8_0200),
                write(0x10_0cbc, 0x8000_0001),
                done
            ]
        );
    }
}
