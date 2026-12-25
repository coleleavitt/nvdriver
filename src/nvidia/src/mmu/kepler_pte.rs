//! Kepler GK10x PTE/PDE boundary cases: pure value encoders and decoders.
//!
//! The 470.256.02 UVM carries the page-table encoders in `nvidia-uvm.ko`, not in
//! `nv-kernel.o_binary`: `uvm_kepler_mmu.c` installs `make_pte_kepler`,
//! `unmapped_pte_kepler`, `poisoned_pte_kepler`, `make_pde_kepler`,
//! `make_sked_reflected_pte_kepler` and `make_sparse_pte_kepler_unsupported` into
//! both `kepler_64_mmu_mode_hal` and `kepler_128_mmu_mode_hal`. The bit layout is
//! `hwref/kepler/gk104/dev_mmu.h`. The compiled 470 UVM bodies are recorded in
//! `analysis/closed-driver-470/evidence/Kepler470UvmKeplerPageTables.txt`;
//! `_nv030945rm` in `nv-kernel.o_binary` selects the 64/128 KiB big-page size
//! these entries describe.
//!
//! `[A]` NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`,
//! from `NVIDIA-Linux-x86_64-470.256.02.run`
//! `d6451862deb695bb0447f3b7cd6268f73e81168c10e2c10597ff3fa01349b1de`):
//! `_nv030945rm` (`0x34b100`, 244 B) switches `NV_PFB_PRI_MMU_CTRL` (`0x100c80`)
//! bit 0 and `LTC_BIG_PAGE_CTRL` (`0x17e8c0`) bit 1 for 64/128 KiB big pages.
//! No `_nv*rm` PTE/PDE encoder exists in that binary; they live in `nvidia-uvm.ko`.
//!
//! `[S]` 470 UVM `uvm_kepler_mmu.c` and `hwref/kepler/gk104/dev_mmu.h`;
//! nouveau `nvkm/subdev/mmu/gk104.c` (40-bit DMA bits) and
//! `nvkm/subdev/mmu/vmmgk104.c` (`gk104_vmm_lpt_invalid`: `VALID_FALSE` + `PRIV`
//! makes the MMU ignore the corresponding 4 KiB PTEs).
//!
//! Only builds and decodes values. Nothing here reads or writes a register or a
//! page table, and nothing calls it yet.
use crate::mmu::{Aperture, Protection};

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_128K: u64 = 1 << 17;
pub const NUM_VA_BITS: u32 = 40;
pub const ENTRY_SIZE: u64 = 8;
pub const PDE_DEPTH: u32 = 0;

/// `NV_MMU_PDE_*`: one 64-bit entry with the BIG half in bits 31:0 and the
/// SMALL half in bits 63:32. `PDE_SIZE` is bits 3:2 (`FULL` = 0).
pub const PDE_APERTURE_BIG_INVALID: u64 = 0;
pub const PDE_APERTURE_BIG_VIDEO: u64 = 1;
pub const PDE_APERTURE_BIG_SYS_COHERENT: u64 = 2;
pub const PDE_APERTURE_SMALL_INVALID: u64 = 0 << 32;
pub const PDE_APERTURE_SMALL_VIDEO: u64 = 1 << 32;
pub const PDE_APERTURE_SMALL_SYS_COHERENT: u64 = 2 << 32;
pub const PDE_VOL_SMALL: u64 = 1 << 34;
pub const PDE_VOL_BIG: u64 = 1 << 35;

/// `NV_MMU_PTE_*`.
pub const PTE_VALID: u64 = 1 << 0;
pub const PTE_PRIVILEGE: u64 = 1 << 1;
pub const PTE_READ_ONLY: u64 = 1 << 2;
pub const PTE_ENCRYPTED: u64 = 1 << 3;
pub const PTE_VOL: u64 = 1 << 32;
pub const PTE_APERTURE_SHIFT: u32 = 33;
pub const PTE_APERTURE_VIDEO: u64 = 0 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_PEER: u64 = 1 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_SYS_COHERENT: u64 = 2 << PTE_APERTURE_SHIFT;
pub const PTE_APERTURE_SYS_NON_COHERENT: u64 = 3 << PTE_APERTURE_SHIFT;
pub const PTE_LOCK: u64 = 1 << 35;
pub const PTE_KIND_SHIFT: u32 = 36;
pub const PTE_KIND_PITCH: u64 = 0;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;
pub const PTE_COMPTAGLINE_SHIFT: u32 = 44;
pub const PTE_READ_DISABLE: u64 = 1 << 62;
pub const PTE_WRITE_DISABLE: u64 = 1 << 63;

/// `NV_MMU_PDE_ADDRESS_SHIFT` and `NV_MMU_PTE_ADDRESS_SHIFT`: physical addresses
/// are shifted right by 12 before being placed in the entry. SYS has 28 frame
/// bits (bits 31:4, 40-bit physical); VID and PEER have 25 (bits 28:4, 37-bit
/// vidmem) plus the 3-bit peer ID in bits 31:29.
pub const ADDRESS_SHIFT: u32 = 12;
/// Bit offset of the low half's `ADDRESS_*` field (`ADDRESS_FIELD_SHIFT` in
/// `dev_mmu.h` terms: bits 31:4, so the frame number shifts left by 4).
pub const ADDRESS_FIELD_SHIFT: u32 = 4;
/// Bit offset of the SMALL half's `ADDRESS_*` field (bits 63:36).
pub const SMALL_ADDRESS_FIELD_SHIFT: u32 = 36;
pub const SYS_FRAME_BITS: u32 = 28;
pub const VID_FRAME_BITS: u32 = 25;
pub const PTE_PEER_ID_SHIFT: u32 = 29;

/// `UVM_MMU_PTE_FLAGS_*`: `ACCESS_COUNTERS_DISABLED` is accepted by the 470
/// assertion but ignored by `make_pte_kepler` (Kepler has no access counters).
pub const PTE_FLAGS_CACHED: u8 = 1 << 0;
pub const PTE_FLAGS_ACCESS_COUNTERS_DISABLED: u8 = 1 << 1;
pub const PTE_FLAGS_MASK: u8 = (1 << 2) - 1;

/// Physical address used by `poisoned_pte_kepler`: 37-bit and page-aligned.
pub const POISON_PHYS: u64 = 0x001b_ad00_0000;

/// Frame number (`phys >> 12`) for an aperture, or `None` for an unsupported
/// aperture, an unaligned address or an address wider than the MMU field.
/// Shared by `make_pte` and both halves of `make_pde`.
const fn frame(aperture: Aperture, phys: u64) -> Option<u64> {
    let bits = match aperture {
        Aperture::SystemCoherent => SYS_FRAME_BITS,
        Aperture::Video | Aperture::Peer(_) => VID_FRAME_BITS,
        Aperture::SystemNonCoherent => return None,
    };
    let frame = phys >> ADDRESS_SHIFT;
    if phys & (PAGE_4K - 1) != 0 || frame >> bits != 0 {
        return None;
    }
    Some(frame)
}

/// `unmapped_pte_kepler`. For a big page, `PRIVILEGE` is set so the MMU ignores
/// the corresponding 4 KiB PTEs and invalidating a mixed PDE range is fast;
/// `VOL` is cleared because an invalid entry with `VOL=1` means sparse.
/// Only 4, 64 and 128 KiB are valid page sizes here.
pub const fn unmapped_pte(page_size: u64) -> Option<u64> {
    match page_size {
        PAGE_4K => Some(0),
        PAGE_64K | PAGE_128K => Some(PTE_PRIVILEGE),
        _ => None,
    }
}

/// `make_pte_kepler`. `flags` is a bitwise-or of `PTE_FLAGS_*`; bits outside
/// `PTE_FLAGS_MASK`, invalid apertures (including `Peer` id > 7 and
/// `SystemNonCoherent`), unaligned addresses and addresses beyond the aperture's
/// frame width are refused. `Protection::ReadWrite` and `ReadWriteAtomic` are
/// interchangeable on Kepler (470 UVM only tests `UVM_PROT_READ_ONLY`).
pub const fn make_pte(aperture: Aperture, phys: u64, prot: Protection, flags: u8) -> Option<u64> {
    if flags & !PTE_FLAGS_MASK != 0 {
        return None;
    }
    let frame = match frame(aperture, phys) {
        Some(frame) => frame,
        None => return None,
    };
    let read_only = matches!(prot, Protection::ReadOnly);
    let mut pte = PTE_VALID
        | if read_only {
            PTE_READ_ONLY | PTE_WRITE_DISABLE
        } else {
            0
        };
    match aperture {
        Aperture::SystemCoherent => {
            pte |= (frame << ADDRESS_FIELD_SHIFT) | PTE_APERTURE_SYS_COHERENT;
        }
        Aperture::Video => {
            pte |= frame << ADDRESS_FIELD_SHIFT;
        }
        Aperture::Peer(id) => {
            if id > 7 {
                return None;
            }
            pte |= (frame << ADDRESS_FIELD_SHIFT)
                | ((id as u64) << PTE_PEER_ID_SHIFT)
                | PTE_APERTURE_PEER;
        }
        Aperture::SystemNonCoherent => return None,
    }
    if flags & PTE_FLAGS_CACHED == 0 {
        pte |= PTE_VOL;
    }
    Some(pte)
}

/// `poisoned_pte_kepler`: a valid, read-only, privileged video PTE pointing at
/// `POISON_PHYS`. Engines with privileged access do not fault on `PRIVILEGE`
/// alone, so the impossible address is the backup detection mechanism.
pub const fn poisoned_pte() -> Option<u64> {
    match make_pte(Aperture::Video, POISON_PHYS, Protection::ReadOnly, 0) {
        Some(pte) => Some(pte | PTE_PRIVILEGE),
        None => None,
    }
}

/// `make_sked_reflected_pte_kepler`: valid, `KIND = SMSKED_MESSAGE`, no address.
pub const fn make_sked_reflected_pte() -> u64 {
    PTE_VALID | (PTE_KIND_SMSKED_MESSAGE << PTE_KIND_SHIFT)
}

/// `make_sparse_pte_kepler_unsupported`: sparse mappings assert on pre-Pascal
/// GPUs, so there is no valid value to build.
pub const fn make_sparse_pte() -> Option<u64> {
    None
}

/// One half of `make_pde_kepler`, with `VOL` and aperture set only when the
/// descriptor is present. 470 UVM asserts on apertures other than SYS and VID.
const fn pde_half(phys: u64, aperture: Aperture, small: bool) -> Option<u64> {
    let frame = match frame(aperture, phys) {
        Some(frame) => frame,
        None => return None,
    };
    let (vol, aperture_shift, address_shift) = if small {
        (PDE_VOL_SMALL, 32, SMALL_ADDRESS_FIELD_SHIFT)
    } else {
        (PDE_VOL_BIG, 0, ADDRESS_FIELD_SHIFT)
    };
    match aperture {
        Aperture::SystemCoherent => {
            Some(vol | (PDE_APERTURE_BIG_SYS_COHERENT << aperture_shift) | (frame << address_shift))
        }
        Aperture::Video => {
            Some(vol | (PDE_APERTURE_BIG_VIDEO << aperture_shift) | (frame << address_shift))
        }
        _ => None,
    }
}

/// `make_pde_kepler`: `big` and `small` are independent halves of the same
/// 64-bit entry (`depth` must be 0; `PDE_SIZE` is `FULL`). Either half may be
/// `None`, leaving its aperture `INVALID` and `VOL` clear.
pub const fn make_pde(
    depth: u32,
    big: Option<(u64, Aperture)>,
    small: Option<(u64, Aperture)>,
) -> Option<u64> {
    if depth != PDE_DEPTH {
        return None;
    }
    let mut pde = 0u64;
    if let Some((phys, aperture)) = big {
        match pde_half(phys, aperture, false) {
            Some(bits) => pde |= bits,
            None => return None,
        }
    }
    if let Some((phys, aperture)) = small {
        match pde_half(phys, aperture, true) {
            Some(bits) => pde |= bits,
            None => return None,
        }
    }
    Some(pde)
}

/// A decoded Kepler PTE. `Mapped.privileged` is true for `poisoned_pte`;
/// `UnmappedBig` is the `PRIVILEGE`-marked invalid big-page entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pte {
    Unmapped4K,
    UnmappedBig,
    Reflected,
    Mapped {
        aperture: Aperture,
        phys: u64,
        protection: Protection,
        cached: bool,
        privileged: bool,
    },
}

/// A decoded Kepler PDE (BIG and SMALL halves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pde {
    pub big: Option<(u64, Aperture)>,
    pub small: Option<(u64, Aperture)>,
}

/// Decodes a PTE value, rejecting invalid apertures, out-of-range addresses,
/// non-`PITCH` kinds except the reflected form, and any reserved or inconsistent
/// field. `WRITE_DISABLE` (bit 63, L1/GCC-only in UVM) is accepted independently
/// of `READ_ONLY` (bit 2), so hardware-only read-only entries such as the
/// `0x8_1805` the NVS 510 ran decode too.
///
/// Pure value decoding: BAR0 transport read-failure words (`readable_u32`)
/// belong to the caller's read path, never to address-field validation.
pub const fn decode_pte(bits: u64) -> Option<Pte> {
    if bits == 0 {
        return Some(Pte::Unmapped4K);
    }
    if bits == PTE_PRIVILEGE {
        return Some(Pte::UnmappedBig);
    }
    if bits == make_sked_reflected_pte() {
        return Some(Pte::Reflected);
    }
    if bits & PTE_VALID == 0 {
        return None;
    }

    let frame_bits = (bits >> ADDRESS_FIELD_SHIFT) & ((1 << SYS_FRAME_BITS) - 1);
    let peer = ((bits >> PTE_PEER_ID_SHIFT) & 7) as u8;
    let aperture = match (bits >> PTE_APERTURE_SHIFT) & 3 {
        0 => Aperture::Video,
        1 => Aperture::Peer(peer),
        2 => Aperture::SystemCoherent,
        _ => return None,
    };
    let frame_width = match aperture {
        Aperture::SystemCoherent => SYS_FRAME_BITS,
        _ => VID_FRAME_BITS,
    };
    let phys = (frame_bits & ((1 << frame_width) - 1)) << ADDRESS_SHIFT;
    let protection = if bits & PTE_READ_ONLY != 0 {
        Protection::ReadOnly
    } else {
        Protection::ReadWrite
    };
    let cached = bits & PTE_VOL == 0;
    let privileged = bits & PTE_PRIVILEGE != 0;
    let flags = if cached { PTE_FLAGS_CACHED } else { 0 };

    // Re-encode to check every remaining field (ENCRYPTED, LOCK, KIND,
    // COMPTAGLINE, READ_DISABLE, peer bits on VID, address width).
    match make_pte(aperture, phys, protection, flags) {
        Some(expected)
            if (expected | if privileged { PTE_PRIVILEGE } else { 0 }) & !PTE_WRITE_DISABLE
                == bits & !PTE_WRITE_DISABLE =>
        {
            Some(Pte::Mapped {
                aperture,
                phys,
                protection,
                cached,
                privileged,
            })
        }
        _ => None,
    }
}

const fn pde_half_fields(
    bits: u64,
    aperture_bits: u64,
    field_shift: u32,
) -> Option<(u64, Aperture)> {
    match aperture_bits {
        1 => Some((
            ((bits >> field_shift) & ((1 << VID_FRAME_BITS) - 1)) << ADDRESS_SHIFT,
            Aperture::Video,
        )),
        2 => Some((
            ((bits >> field_shift) & ((1 << SYS_FRAME_BITS) - 1)) << ADDRESS_SHIFT,
            Aperture::SystemCoherent,
        )),
        _ => None,
    }
}

/// Decodes one 64-bit PDE value. Re-encoding through `make_pde` checks `SIZE`,
/// `VOL` and every reserved bit; 470 UVM only asserts on these and continues.
/// Like `decode_pte`, it checks value structure only, not BAR0 transport words.
pub const fn decode_pde(bits: u64) -> Option<Pde> {
    let big = pde_half_fields(bits, bits & 3, ADDRESS_FIELD_SHIFT);
    let small = pde_half_fields(bits, (bits >> 32) & 3, SMALL_ADDRESS_FIELD_SHIFT);
    match make_pde(PDE_DEPTH, big, small) {
        Some(expected) if expected == bits => Some(Pde { big, small }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmapped_pte_marks_big_pages_privileged_without_vol() {
        assert_eq!(unmapped_pte(PAGE_4K), Some(0));
        assert_eq!(unmapped_pte(PAGE_64K), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(PAGE_128K), Some(PTE_PRIVILEGE));
        assert_eq!(unmapped_pte(1 << 15), None);
        assert_eq!(unmapped_pte(0), None);
        assert_eq!(decode_pte(PTE_PRIVILEGE), Some(Pte::UnmappedBig));
        assert_eq!(decode_pte(0), Some(Pte::Unmapped4K));
        // VOL=1 on an invalid entry would mean sparse.
        assert_eq!(decode_pte(PTE_PRIVILEGE | PTE_VOL), None);
    }

    #[test]
    fn poisoned_reflected_and_sparse_values_match_470_uvm() {
        assert_eq!(poisoned_pte(), Some(0x8000_0001_1bad_0007));
        assert_eq!(make_sked_reflected_pte(), 0x0000_0ca0_0000_0001);
        assert_eq!(make_sparse_pte(), None);
        assert_eq!(
            decode_pte(poisoned_pte().unwrap()),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: POISON_PHYS,
                protection: Protection::ReadOnly,
                cached: false,
                privileged: true,
            })
        );
        assert_eq!(decode_pte(make_sked_reflected_pte()), Some(Pte::Reflected));
    }

    #[test]
    fn make_pte_matches_470_uvm_encodings() {
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0x1_2345_6000,
                Protection::ReadWrite,
                0
            ),
            Some(0x0000_0005_0123_4561)
        );
        assert_eq!(
            make_pte(
                Aperture::Video,
                0x7fdf_0000,
                Protection::ReadOnly,
                PTE_FLAGS_CACHED
            ),
            Some(0x8000_0000_007f_df05)
        );
        assert_eq!(
            make_pte(
                Aperture::Peer(3),
                0x8000_1000,
                Protection::ReadWrite,
                PTE_FLAGS_CACHED
            ),
            Some(0x0000_0002_6080_0011)
        );
        // Extreme valid frame numbers: 28 sys bits at bit 4, 25 vid bits at bit 4.
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0xff_ffff_f000,
                Protection::ReadWrite,
                0
            ),
            Some(0x0000_0005_ffff_fff1)
        );
        assert_eq!(
            make_pte(Aperture::Video, 0x1f_ffff_f000, Protection::ReadWrite, 0),
            Some(0x0000_0001_1fff_fff1)
        );
        // ACCESS_COUNTERS_DISABLED is within the 470 flags mask but ignored.
        assert_eq!(
            make_pte(
                Aperture::Video,
                0x818_0000,
                Protection::ReadWriteAtomic,
                PTE_FLAGS_ACCESS_COUNTERS_DISABLED
            ),
            make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 0)
        );
    }

    #[test]
    fn make_pte_rejects_illegal_fields_and_addresses() {
        assert_eq!(
            make_pte(Aperture::Video, 0x818_0001, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(Aperture::Video, 0x20_0000_0000, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(
                Aperture::SystemCoherent,
                0x100_0000_0000,
                Protection::ReadWrite,
                0
            ),
            None
        );
        assert_eq!(
            make_pte(Aperture::Peer(8), 0x8000_1000, Protection::ReadWrite, 0),
            None
        );
        assert_eq!(
            make_pte(
                Aperture::SystemNonCoherent,
                0x8000_1000,
                Protection::ReadWrite,
                0
            ),
            None
        );
        assert_eq!(
            make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 4),
            None
        );
    }

    #[test]
    fn decode_pte_rejects_invalid_words_and_round_trips() {
        for (aperture, phys, prot, flags) in [
            (
                Aperture::SystemCoherent,
                0x1_2345_6000u64,
                Protection::ReadWrite,
                0u8,
            ),
            (
                Aperture::Video,
                0x7fdf_0000,
                Protection::ReadOnly,
                PTE_FLAGS_CACHED,
            ),
            (Aperture::Peer(7), 0x1f_ffff_f000, Protection::ReadWrite, 0),
        ] {
            let bits = make_pte(aperture, phys, prot, flags).unwrap();
            assert_eq!(
                decode_pte(bits),
                Some(Pte::Mapped {
                    aperture,
                    phys,
                    protection: prot,
                    cached: flags & PTE_FLAGS_CACHED != 0,
                    privileged: false,
                })
            );
        }
        // ENCRYPTED, LOCK, READ_DISABLE, bad KIND, COMPTAGLINE, stray peer bits
        // on VID, SYS_NON_COHERENT aperture, and structurally invalid words.
        let valid = make_pte(Aperture::Video, 0x818_0000, Protection::ReadWrite, 0).unwrap();
        for bad in [
            valid | PTE_ENCRYPTED,
            valid | PTE_LOCK,
            valid | PTE_READ_DISABLE,
            valid | (1 << PTE_KIND_SHIFT),
            valid | (1 << PTE_COMPTAGLINE_SHIFT),
            valid | (1 << PTE_PEER_ID_SHIFT),
            valid | PTE_APERTURE_SYS_NON_COHERENT,
            u64::MAX,
            0xbadf_1000_badf_1000,
        ] {
            assert_eq!(decode_pte(bad), None, "bad word {bad:#x}");
        }
    }

    #[test]
    fn bar0_bad_prefix_address_values_still_round_trip() {
        let phys = 0xba_d000_0000u64;
        assert_eq!(
            make_pte(Aperture::SystemCoherent, phys, Protection::ReadWrite, 0),
            Some(0x0000_0005_bad0_0001)
        );
        assert_eq!(
            decode_pte(0x0000_0005_bad0_0001),
            Some(Pte::Mapped {
                aperture: Aperture::SystemCoherent,
                phys,
                protection: Protection::ReadWrite,
                cached: false,
                privileged: false,
            })
        );
        for (big, small, expected) in [
            (
                Some((phys, Aperture::SystemCoherent)),
                None,
                Pde {
                    big: Some((phys, Aperture::SystemCoherent)),
                    small: None,
                },
            ),
            (
                None,
                Some((phys, Aperture::SystemCoherent)),
                Pde {
                    big: None,
                    small: Some((phys, Aperture::SystemCoherent)),
                },
            ),
        ] {
            let bits = make_pde(PDE_DEPTH, big, small).unwrap();
            assert_eq!(decode_pde(bits), Some(expected));
        }
        assert_eq!(
            make_pde(PDE_DEPTH, Some((phys, Aperture::SystemCoherent)), None),
            Some(0x0000_0008_bad0_0002)
        );
        assert_eq!(
            make_pde(PDE_DEPTH, None, Some((phys, Aperture::SystemCoherent))),
            Some(0xbad0_0006_0000_0000)
        );
    }

    /// `[O]` Words the NVS 510 (GK107) MMU accepted and rejected in
    /// `mmu::kepler_big_page::tests::the_maxwell_page_tables_ran_on_gk107`.
    #[test]
    fn nv_s510_measured_words_decode() {
        assert_eq!(
            decode_pte(0x8_1801),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: 0x818_0000,
                protection: Protection::ReadWrite,
                cached: true,
                privileged: false,
            })
        );
        assert_eq!(
            decode_pte(0x8_1805),
            Some(Pte::Mapped {
                aperture: Aperture::Video,
                phys: 0x818_0000,
                protection: Protection::ReadOnly,
                cached: true,
                privileged: false,
            })
        );
        // This word is what suppressed fallback to the valid 4 KiB entries and
        // faulted on the NVS 510.
        assert_eq!(decode_pte(2), Some(Pte::UnmappedBig));
        // The NVS 510 also accepted the same PDE with VOL clear (UVM's encoder
        // always sets VOL for a present half).
        let hw_pde = 0x0008_0401_0008_0801;
        let uvm_pde = make_pde(
            PDE_DEPTH,
            Some((0x808_0000, Aperture::Video)),
            Some((0x804_0000, Aperture::Video)),
        )
        .unwrap();
        assert_eq!(uvm_pde, hw_pde | PDE_VOL_BIG | PDE_VOL_SMALL);
        assert_eq!(decode_pde(hw_pde), None);
    }

    #[test]
    fn make_pde_builds_independent_halves() {
        // Same words the Maxwell encoder produced for the NVS 510 page tables.
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                Some((0x7ffe_0000, Aperture::Video)),
                Some((0x1_0000_1000, Aperture::SystemCoherent))
            ),
            Some(0x0100_001e_007f_fe01)
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                Some((0x1_0000_0000, Aperture::SystemCoherent)),
                None
            ),
            Some(0x0000_0008_0100_0002)
        );
        assert_eq!(
            make_pde(PDE_DEPTH, None, Some((0x7ffe_0000, Aperture::Video))),
            Some(0x007f_fe05_0000_0000)
        );
        assert_eq!(make_pde(PDE_DEPTH, None, None), Some(0));
        assert_eq!(
            decode_pde(0),
            Some(Pde {
                big: None,
                small: None
            })
        );
    }

    #[test]
    fn make_pde_and_decode_pde_reject_illegal_fields_and_addresses() {
        assert_eq!(make_pde(1, None, None), None);
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x7ffe_0001, Aperture::Video)), None),
            None
        );
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x20_0000_0000, Aperture::Video)), None),
            None
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                None,
                Some((0x100_0000_0000, Aperture::SystemCoherent))
            ),
            None
        );
        assert_eq!(
            make_pde(PDE_DEPTH, Some((0x8000_1000, Aperture::Peer(0))), None),
            None
        );
        assert_eq!(
            make_pde(
                PDE_DEPTH,
                None,
                Some((0x8000_1000, Aperture::SystemNonCoherent))
            ),
            None
        );

        let valid = make_pde(
            PDE_DEPTH,
            Some((0x808_0000, Aperture::Video)),
            Some((0x804_0000, Aperture::Video)),
        )
        .unwrap();
        assert_eq!(valid, 0x0008_040d_0008_0801);
        assert_eq!(
            decode_pde(valid),
            Some(Pde {
                big: Some((0x808_0000, Aperture::Video)),
                small: Some((0x804_0000, Aperture::Video)),
            })
        );
        // PDE_SIZE != FULL, VOL without an aperture, invalid aperture=3,
        // or structurally invalid words.
        for bad in [
            valid | (1 << 2),
            valid ^ PDE_VOL_BIG,
            (valid ^ PDE_APERTURE_SMALL_VIDEO) | PDE_VOL_SMALL,
            valid | 3,
            valid | (3 << 32),
            u64::MAX,
            0xbadf_1000_0000_0000,
        ] {
            assert_eq!(decode_pde(bad), None, "bad word {bad:#x}");
        }
    }
}
