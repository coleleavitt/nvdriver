//! Kepler GK10x LTC color-block (CBC) and ZBC clear encoders: pure value encoders.
//!
//! Maxwell LTC uses different registers (`0x17e26c`/`0x17e270`/`0x17e274` for CBC and
//! `0x17e338`/`0x17e33c..`/`0x17e34c` for ZBC in nouveau `gm107.c`), so the Maxwell
//! sequence cannot be reused here. These encoders target the Kepler `0x17e8c8..`
//! and `0x17ea44..` registers only.
//!
//! Only builds values; nothing calls it yet, and no register access changed.
//!
//! `[A]` NVIDIA 470.256.02 `nv-kernel.o_binary`
//! (SHA-256 `f1a669292097e62ae6255cf5a62b5068cd5fe8a4157e5d0c38852d57d5038a43`):
//! the LTC HAL constructor `_nv002850rm` (`0x88b0a0`, called from `_nv003545rm`)
//! tail-calls installer `_nv003073rm` (`st_value = 0x884390`, 27916 B) on the HAL
//! table rooted through `[obj+0x1b8]`. For the chip group with
//! `([info+0x10] >> 5) == 0` and `(1 << [info+0x10]) & 0xfb8000 != 0` (the Kepler
//! group that uses the `0x17e8xx`/`0x17eaxx` LTC registers), `_nv003073rm` stores:
//! - `_nv030633rm` (`st_value = 0x34ac90`, 129 B) at table offset `+0x1058`
//!   (store at `0x88a22f`, relocation `R_X86_64_32S _nv030633rm`).
//! - `_nv031001rm` (`st_value = 0x3482c0`, 267 B) at `+0x1190` (store at
//!   `0x88a5c4`, relocation `R_X86_64_32S _nv031001rm`).
//! - `_nv031005rm` (`st_value = 0x3483d0`, 136 B) at `+0x1198` (store at
//!   `0x88a6a1`, relocation `R_X86_64_32S _nv031005rm`).
//!
//! In the superset group `& 0x1ffb8000` (which contains `0xfb8000`), slot `+0x11c8`
//! is `_nv030516rm` (`0x3493e0`, 6 B: `mov eax, 0x10; ret`, i.e. ZBC index limit 16,
//! stored at `0x88704b`); the other `+0x11c8` candidate `_nv030515rm` (`0x369bd0`)
//! returns `0x1f` (31). All three functions access BAR0 through `[obj+0x2910]`
//! with read helper `_nv035988rm` (`0x440ee0`) and write helper `_nv035993rm`
//! (`0x440cf0`, the same helper pair used for `_nv030945rm`).
//!
//! Key bodies from `objdump -dr -M intel`:
//! - `_nv030633rm`: `and edx, 0x1ffff` then write `0x17e8cc`; `and r8d, 0x1ffff`
//!   (`r8d = ecx` = limit) then write `0x17e8d0`; read `0x17e8c8`, `or eax, 0x4`,
//!   tail-jump write `0x17e8c8`. There is no comparison between `start` and `limit`.
//! - `_nv031001rm`: indirect call `[ [rsi+0x1b8] + 0x11c8 ]` (limit 16 on Kepler),
//!   unsigned `cmp r14d, eax; jae` (`r14d = edx` = index); `cmp r13b, 0x4; ja`
//!   (`r13b` = low 8 bits of `r8d` = count). Either failure calls `_nv032177rm`
//!   (`esi = 0x0f9b0000` or `0x0f9c0000`) and `_nv031507rm` and jumps back into the
//!   main path (`0x3482fd` / `0x34839e`). Main path reads `0x17ea44`, computes
//!   `(ctrl & 0xfffffff0) | (index & 0xf)`, writes `0x17ea44`, then loops
//!   `count & 0xff` times writing `colors[k]` to `0x17ea48 + 4*k`
//!   (`0x17ea48`, `0x17ea4c`, `0x17ea50`, `0x17ea54` for `count = 4`); `count == 0`
//!   skips only the color loop, after doing the `0x17ea44` RMW.
//! - `_nv031005rm`: `cmp edx, 0xf; ja` -> `_nv032177rm` (`esi = 0x0fb40000`) and
//!   `_nv031507rm`, then `jmp 0x3483e3` back into the main path. Main path RMWs
//!   `0x17ea44 = (ctrl & !0xf) | (index & 0xf)` and writes `0x17ea58 = depth`
//!   (`r13d = ecx`).
//!
//! `[S]` nouveau `drivers/gpu/drm/nouveau/nvkm/subdev/ltc/`:
//! - `gk104.c` (`gk104_ltc`): `.cbc_clear = gf100_ltc_cbc_clear`, `.zbc_color = 16`,
//!   `.zbc_depth = 16`, `.zbc_clear_color = gf100_ltc_zbc_clear_color`,
//!   `.zbc_clear_depth = gf100_ltc_zbc_clear_depth`.
//! - `gf100.c`: `gf100_ltc_cbc_clear` writes unmasked `start` to `0x17e8cc`,
//!   `limit` to `0x17e8d0`, then overwrites `0x17e8c8` with `4` (no RMW).
//!   470 instead truncates `start`/`limit` to `0x1ffff` and sets bit 2 via RMW on
//!   `0x17e8c8`. `gf100_ltc_zbc_clear_color` does `nvkm_mask(0x17ea44, 0xf, i)`
//!   and always writes 4 color words; `gf100_ltc_zbc_clear_depth` does
//!   `nvkm_mask(0x17ea44, 0xf, i)` and writes `0x17ea58` (same register behavior
//!   as 470's main path).
//! - `gm107.c`: Maxwell uses `0x17e270`/`0x17e274`/`0x17e26c` and
//!   `0x17e338`/`0x17e33c..0x17e348`/`0x17e34c`, which do not apply to Kepler.
//!
//! Deliberate differences from 470's out-of-range handling:
//! - 470 logs (`_nv032177rm`/`_nv031507rm`) and continues on out-of-range ZBC
//!   `index` (masked with `0xf`) or `count` (low byte `count & 0xff` loop count);
//!   these encoders return `None` for `index >= 16` or `count > 4` and never emit
//!   register writes for rejected inputs. Callers supply `colors` separately, so
//!   the `count & 0xff` overrun writes of 470 are never reproduced.
//! - `start`/`limit` beyond 17 bits are truncated with `0x1ffff` exactly like
//!   470 (not rejected), and `start > limit` is not refused (470 has no such check).
//!
//! `[O]` No measured register words from these encoders; this code has not run
//! on hardware. Not covered: `cbc_wait` (polling `0x1410c8 + c*0x2000 + s*0x400`
//! for bit 2 to clear), LTC flush/invalidate (`0x70004`/`0x70010`), runtime
//! callers, LTC-slice/LTS distribution, compression formats, interrupts and
//! multi-channel concurrency.
use crate::gpu::legacy_hal::{readable_u32, MmioOp};

pub const LTC_CBC_CTRL: u32 = 0x17_e8c8;
pub const LTC_CBC_START: u32 = 0x17_e8cc;
pub const LTC_CBC_LIMIT: u32 = 0x17_e8d0;
pub const LTC_CBC_RANGE_MASK: u32 = 0x1_ffff;
pub const LTC_CBC_CLEAR_BIT: u32 = 1 << 2;

pub const ZBC_INDEX_CTRL: u32 = 0x17_ea44;
pub const ZBC_COLOR_BASE: u32 = 0x17_ea48;
pub const ZBC_DEPTH: u32 = 0x17_ea58;
pub const ZBC_INDEX_MASK: u32 = 0xf;
/// ZBC entry count from 470 `+0x11c8` = `_nv030516rm` (16) and nouveau
/// `.zbc_color = 16` / `.zbc_depth = 16`.
pub const ZBC_INDEX_LIMIT: u32 = 16;
/// Maximum color words per 470 `zbc_clear_color` call (`cmp r13b, 4`).
pub const ZBC_COLOR_MAX_COUNT: u32 = 4;

const fn write(reg: u32, val: u32) -> MmioOp {
    MmioOp::Write32 { reg, val }
}

/// Shared `0x17ea44` RMW value and input check for the two ZBC clear encoders.
/// `ctrl` is the caller-supplied readback of `ZBC_INDEX_CTRL`; unreadable BAR0
/// values (`0xffff_ffff` or `0xbad*` prefix, per `readable_u32`) or an index
/// outside `0..16` return `None`.
const fn zbc_index_word(ctrl: u32, index: u32) -> Option<u32> {
    if !readable_u32(ctrl) || index >= ZBC_INDEX_LIMIT {
        return None;
    }
    Some((ctrl & !ZBC_INDEX_MASK) | (index & ZBC_INDEX_MASK))
}

/// Kepler CBC clear start (`_nv030633rm` / vtable `+0x1058`): writes masked
/// `start` to `0x17e8cc`, masked `limit` to `0x17e8d0`, then writes `ctrl | 4`
/// to `0x17e8c8`. This pure encoder takes a supplied `ctrl` snapshot, which must
/// pass `readable_u32`. A live caller matching 470 must write start and limit
/// first, then read `0x17e8c8` and use only the last encoded write for the RMW.
/// `start`/`limit` are truncated to 17 bits and `start > limit`
/// is not rejected, matching 470. Differs from nouveau `gf100_ltc_cbc_clear`,
/// which writes unmasked `start`/`limit` and stores `4` without RMW.
pub const fn cbc_clear(ctrl: u32, start: u32, limit: u32) -> Option<[MmioOp; 3]> {
    if !readable_u32(ctrl) {
        return None;
    }
    Some([
        write(LTC_CBC_START, start & LTC_CBC_RANGE_MASK),
        write(LTC_CBC_LIMIT, limit & LTC_CBC_RANGE_MASK),
        write(LTC_CBC_CTRL, ctrl | LTC_CBC_CLEAR_BIT),
    ])
}

/// Kepler ZBC clear color (`_nv031001rm` / vtable `+0x1190`).
///
/// `ctrl` is the `0x17ea44` readback used for the RMW `(ctrl & !0xf) | index`.
/// `count` may be `0..=4` (`count == 0` performs only the `0x17ea44` RMW, as
/// 470 does). Returns `Some((ops, used))` with `used = 1 + count as usize`: only
/// `ops[..used]` is the sequence to execute (`ops[0]` writes `0x17ea44`, followed
/// by `colors[0..count]` written to `0x17ea48 + 4*k`); the remaining tail slots
/// are filler and must not be executed.
///
/// Returns `None` when `!readable_u32(ctrl)`, `index >= 16`, `count > 4`, or
/// `colors.len() < count as usize`. Unlike 470 (which logs and continues with a
/// masked index / `count & 0xff` loop count), invalid inputs produce no writes.
pub const fn zbc_clear_color(
    ctrl: u32,
    index: u32,
    count: u32,
    colors: &[u32],
) -> Option<([MmioOp; 5], usize)> {
    let word = match zbc_index_word(ctrl, index) {
        Some(word) => word,
        None => return None,
    };
    if count > ZBC_COLOR_MAX_COUNT {
        return None;
    }
    let n = count as usize;
    if colors.len() < n {
        return None;
    }
    let mut ops = [
        write(ZBC_INDEX_CTRL, word),
        write(ZBC_COLOR_BASE, 0),
        write(ZBC_COLOR_BASE + 4, 0),
        write(ZBC_COLOR_BASE + 8, 0),
        write(ZBC_COLOR_BASE + 12, 0),
    ];
    let mut k = 0;
    while k < n {
        ops[k + 1] = write(ZBC_COLOR_BASE + 4 * k as u32, colors[k]);
        k += 1;
    }
    Some((ops, n + 1))
}

/// Kepler ZBC clear depth (`_nv031005rm` / vtable `+0x1198`):
/// `0x17ea44 = (ctrl & !0xf) | index`, then `0x17ea58 = depth`.
/// Returns `None` for `!readable_u32(ctrl)` or `index >= 16` (where 470 logs via
/// `_nv032177rm`/`_nv031507rm` and continues with `index & 0xf`). `depth` is an
/// opaque data word and is not range-checked. Matches nouveau
/// `gf100_ltc_zbc_clear_depth` for valid `index`.
pub const fn zbc_clear_depth(ctrl: u32, index: u32, depth: u32) -> Option<[MmioOp; 2]> {
    let word = match zbc_index_word(ctrl, index) {
        Some(word) => word,
        None => return None,
    };
    Some([write(ZBC_INDEX_CTRL, word), write(ZBC_DEPTH, depth)])
}

#[cfg(test)]
mod tests {
    use super::*;

    const CTRL: u32 = 0x3c00_00a8;

    #[test]
    fn cbc_clear_masks_range_and_preserves_ctrl_bits() {
        assert_eq!(
            cbc_clear(CTRL, 0x12_3456, 0x0000_4321),
            Some([
                write(0x17_e8cc, 0x3456),
                write(0x17_e8d0, 0x04321),
                write(0x17_e8c8, CTRL | 4),
            ])
        );
        // Bit 2 already set stays set, and other ctrl bits are untouched.
        assert_eq!(
            cbc_clear(CTRL | 4, 0, 0x1_ffff),
            Some([
                write(0x17_e8cc, 0),
                write(0x17_e8d0, 0x1_ffff),
                write(0x17_e8c8, CTRL | 4),
            ])
        );
    }

    #[test]
    fn cbc_clear_truncates_17_bits_and_does_not_order_check() {
        // Nouveau gf100_ltc_cbc_clear would write these unmasked; 470 masks them.
        assert_eq!(
            cbc_clear(0, 0x2_0000, u32::MAX),
            Some([
                write(0x17_e8cc, 0),
                write(0x17_e8d0, 0x1_ffff),
                write(0x17_e8c8, 4),
            ])
        );
        // 470 has no start > limit comparison.
        assert_eq!(
            cbc_clear(0, 0x1_ffff, 1),
            Some([
                write(0x17_e8cc, 0x1_ffff),
                write(0x17_e8d0, 1),
                write(0x17_e8c8, 4),
            ])
        );
        assert_eq!(cbc_clear(u32::MAX, 0, 0), None);
        assert_eq!(cbc_clear(0xbadf_0000, 0, 0), None);
    }

    #[test]
    fn zbc_clear_color_writes_index_rmw_then_requested_colors() {
        let colors = [
            0x1111_1111,
            0x2222_2222,
            0x3333_3333,
            0x4444_4444,
            0x5555_5555,
        ];
        let (ops, used) = zbc_clear_color(0x1234_567b, 0xf, 4, &colors).unwrap();
        assert_eq!(used, 5);
        assert_eq!(
            &ops[..used],
            &[
                write(0x17_ea44, 0x1234_567f),
                write(0x17_ea48, 0x1111_1111),
                write(0x17_ea4c, 0x2222_2222),
                write(0x17_ea50, 0x3333_3333),
                write(0x17_ea54, 0x4444_4444),
            ]
        );
        // Only the requested count is written; extra slice elements are ignored.
        let (ops, used) = zbc_clear_color(0xffff_fff0, 5, 2, &colors).unwrap();
        assert_eq!(used, 3);
        assert_eq!(
            &ops[..used],
            &[
                write(0x17_ea44, 0xffff_fff5),
                write(0x17_ea48, 0x1111_1111),
                write(0x17_ea4c, 0x2222_2222),
            ]
        );
    }

    #[test]
    fn zbc_clear_color_zero_count_still_rmw_writes_index() {
        let (ops, used) = zbc_clear_color(0x1000_0003, 3, 0, &[]).unwrap();
        assert_eq!(used, 1);
        assert_eq!(&ops[..used], &[write(0x17_ea44, 0x1000_0003)]);
    }

    #[test]
    fn zbc_clear_color_rejects_out_of_range_or_bad_inputs() {
        let colors = [1, 2, 3, 4];
        assert_eq!(zbc_clear_color(CTRL, 16, 1, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0x20, 1, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0, 5, &colors), None);
        // 470's `count & 0xff` wrap is deliberately refused, not reproduced.
        assert_eq!(zbc_clear_color(CTRL, 0, 256, &colors), None);
        assert_eq!(zbc_clear_color(CTRL, 0, 3, &colors[..2]), None);
        assert_eq!(zbc_clear_color(u32::MAX, 0, 1, &colors), None);
        assert_eq!(zbc_clear_color(0xbad0_0000, 0, 1, &colors), None);
    }

    #[test]
    fn zbc_clear_depth_matches_rmw_and_depth_write() {
        assert_eq!(
            zbc_clear_depth(0x1234_5678, 0, 0xdead_beef),
            Some([write(0x17_ea44, 0x1234_5670), write(0x17_ea58, 0xdead_beef)])
        );
        assert_eq!(
            zbc_clear_depth(0x1234_5678, 15, u32::MAX),
            Some([write(0x17_ea44, 0x1234_567f), write(0x17_ea58, u32::MAX)])
        );
        assert_eq!(zbc_clear_depth(CTRL, 16, 0), None);
        assert_eq!(zbc_clear_depth(CTRL, u32::MAX, 0), None);
        assert_eq!(zbc_clear_depth(u32::MAX, 1, 0), None);
        assert_eq!(zbc_clear_depth(0xbad0_1234, 1, 0), None);
    }

    #[test]
    fn encoders_are_const_evaluable() {
        const CBC: Option<[MmioOp; 3]> = cbc_clear(0, 1, 2);
        const DEPTH: Option<[MmioOp; 2]> = zbc_clear_depth(0, 1, 2);
        assert!(CBC.is_some());
        assert!(DEPTH.is_some());
    }
}
