//! L2 cache layout of each memory partition (FBP) on GM20x, Pascal and Volta, for
//! `NV2080_CTRL_CMD_FB_GET_LTC_INFO_FOR_FBP` (`0x20801328`, 580.178.04 `_nv057670rm`) and
//! `NV2080_CTRL_CMD_FB_GET_FS_INFO` (`0x20801346`, `_nv057664rm`).
use super::status;
use crate::le::idx::{put_u32, put_u64, u16, u32};
use nv_rs_abi::NvStatus;

const NUM_FBPS: u64 = 0x2_2438; // NV_PTOP_SCAL_NUM_FBPS
const NUM_LTC_PER_FBP: u64 = 0x2_2450; // NV_PTOP_SCAL_NUM_LTC_PER_FBP
const FUSE_FBP: u64 = 0x2_1d38; // NV_FUSE_STATUS_OPT_FBP: 1 = partition disabled
const FUSE_LTC_FBP: u64 = 0x2_1d70; // One word for each partition: 1 = LTC disabled
const NUM_FBPAS: u64 = 0x2_243c; // NV_PTOP_SCAL_NUM_FBPAS
const NUM_FBPA_PER_FBP: u64 = 0x2_2458; // NV_PTOP_SCAL_NUM_FBPA_PER_FBP
const FUSE_FBIO: u64 = 0x2_1c14; // NV_FUSE_STATUS_OPT_FBIO: 1 = FBPA disabled
const CBC_PARAM: u64 = 0x17_e480; // NV_PLTCG_LTCS_LTSS_CBC_PARAM: slices per LTC in [31:28]

const MAX_FBPS: usize = 8;

/// L2 units (LTCs) and L2 slices of each partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2Layout {
    fbp_mask: u32,
    slice_mask: u32,
    ltc_masks: [u8; MAX_FBPS],
    /// Mask of the present FBPAs and FBPAs per partition; `None` when one of their reads fails,
    /// gives no answer, or shows no FBPA.
    fbpas: Option<[u32; 2]>,
}

impl L2Layout {
    /// Reads the layout after devinit. `None` when one read fails (`try_rd` gives `None`), when a
    /// register does not answer or its value is not possible, and on the other chips: GM107 and
    /// GM108 (`0x110`) need no register. A fuse word of 0 is valid: nothing is disabled.
    pub fn read(architecture: u32, try_rd: impl Fn(u64) -> Option<u32>) -> Option<Self> {
        if !matches!(architecture, 0x120 | 0x130 | 0x140) {
            return None;
        }
        let rd = |offset| try_rd(offset).filter(|v| v >> 20 != 0xbad && *v != u32::MAX);
        let fbps = rd(NUM_FBPS)? & 0x1f;
        let ltcs = rd(NUM_LTC_PER_FBP)? & 0x1f;
        let slices = (rd(CBC_PARAM)? >> 28) * ltcs;
        if !(1..=MAX_FBPS as u32).contains(&fbps) || ltcs > 8 || !(1..32).contains(&slices) {
            return None;
        }
        let mut ltc_masks = [0; MAX_FBPS];
        for (fbp, mask) in (0u64..).zip(ltc_masks.iter_mut().take(fbps as usize)) {
            *mask = (!rd(FUSE_LTC_FBP + 4 * fbp)? & ((1 << ltcs) - 1)) as u8;
        }
        let fbpas = rd(NUM_FBPAS)
            .zip(rd(FUSE_FBIO))
            .zip(rd(NUM_FBPA_PER_FBP))
            .map(|((count, fuse), per_fbp)| [!fuse & ((1 << (count & 0x1f)) - 1), per_fbp & 0x1f])
            .filter(|[mask, per_fbp]| *mask != 0 && *per_fbp != 0);
        Some(Self {
            fbp_mask: !rd(FUSE_FBP)? & ((1 << fbps) - 1),
            slice_mask: (1 << slices) - 1,
            ltc_masks,
            fbpas,
        })
    }

    /// LTC mask and slice mask of one partition; both 0 when the chip has no such partition
    /// (stock divergence SD-122).
    /// As in stock (`_nv044763rm`), a disabled LTC does not change the slice mask.
    pub fn partition(&self, fbp: u8) -> [u32; 2] {
        let Some(&ltcs) = self.ltc_masks.get(usize::from(fbp)) else {
            return [0; 2];
        };
        let present = self.fbp_mask >> fbp & 1 != 0;
        [u32::from(ltcs), if present { self.slice_mask } else { 0 }]
    }

    /// FBPA mask of one partition. Stock (`_nv044745rm`) does not check the partition number.
    fn partition_fbpas(&self, fbp: u8) -> Option<u32> {
        let [mask, per_fbp] = self.fbpas?;
        let shift = (u32::from(fbp) * per_fbp) & 0x3f;
        Some((u64::from(mask) >> shift) as u32 & ((1 << per_fbp) - 1))
    }
}

/// `0x20801346`: up to 120 queries of 0x20 bytes from offset 8, each a type, a status, a
/// partition and a mask. `layout` is `None` on GM107 and GM108, whose masks are constants.
pub fn fs_info(volta: bool, layout: Option<&L2Layout>, params: &mut [u8]) -> NvStatus {
    let count = usize::from(u16(params, 0));
    if count > 0x78 || params.len() < 8 + 0x20 * count {
        return status::INVALID_ARGUMENT;
    }
    if count == 0 {
        return NvStatus(0x10006); // NV_WARN_NOTHING_TO_DO
    }
    for query in params[8..8 + 0x20 * count].as_chunks_mut::<0x20>().0 {
        let kind = u16(query, 0);
        // Stock passes the low byte of the partition on, for each of these types.
        let fbp = u32(query, 8) as u8;
        // The constants are from `_nv044755rm`, `_nv044746rm` and `_nv044744rm`.
        let [ltcs, slices] = layout.map_or([1, 0], |layout| layout.partition(fbp));
        let mask = match kind {
            2 | 5 => Some(ltcs),
            3 => Some(slices),
            4 => layout.map_or(Some(0), |layout| layout.partition_fbpas(fbp)),
            _ => None,
        };
        let result = match kind {
            2..=5 => mask.map_or(status::NOT_SUPPORTED, |mask| {
                put_u32(query, 0xc, mask);
                status::OK
            }),
            1 | 0x12 => {
                let fbps = layout.map_or(0, |layout| layout.fbp_mask);
                put_u64(query, 0x10, if kind == 1 { fbps.into() } else { 1 });
                status::OK
            }
            0xa if !volta => {
                put_u32(query, 0xc, 0);
                status::INVALID_STATE
            }
            0xc if !volta => status::INVALID_STATE,
            // `_nv044985rm` refuses every LTC, and that ends the control.
            0xf if ltcs != 0 => return status::NOT_SUPPORTED,
            0xf => {
                put_u64(query, 0x10, 0);
                status::OK
            }
            6 | 8 | 9 => {
                put_u32(query, 0x10, 0);
                status::NOT_SUPPORTED
            }
            0xb | 0x10 => {
                put_u64(query, 0x10, 0);
                status::NOT_SUPPORTED
            }
            // Also 0xd, 0xe, 0x11, and 0xa and 0xc on GV100: stock divergence SD-123.
            _ => status::NOT_SUPPORTED,
        };
        put_u32(query, 4, result.0);
    }
    status::OK
}
