//! The NVLink error counters of GV100.

use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::nvlink_gv100::{dlpl_base, DLPL_LINK_STATE, GV100_MAX_LINKS};
use crate::rmapi::channel::Engine;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `NV2080_CTRL_CMD_NVLINK_GET_COUNTERS_V2` (`0x20803050`) parameter size in 580.178.04: a `u32` link mask, a link mask
/// structure with a `u64` at `+0x10`, a 128-bit counter mask at `+0x18`, and the counters of 64 links from `+0x28`.
pub const COUNTERS_PARAMS: usize = 28_712;
/// `NV2080_CTRL_CMD_NVLINK_CLEAR_COUNTERS_V2` (`0x20803051`) parameter size in 580.178.04: the masks of the control above.
pub const CLEAR_PARAMS: usize = 40;
const LINKS: usize = 0x28;
/// Counters of one link, each an overflow byte and a `u64` at `+8`.
const COUNTERS: u32 = 28;
const LINK_STRIDE: usize = 0x1c0;

/// Counter mask bits that belong to a counter (`_nv057753rm`).
const KNOWN: u64 = 0x3f_ffff;
/// Bits 0 to 7 and 18: throughput, ECC per lane and refresh. The GV100 methods of stock refuse them.
const REFUSED: u64 = 0x4_00ff;
/// Bits 8 to 15: CRC errors of lanes 0 to 7.
const LANE_CRC: u32 = 8;
const RECOVERY: u32 = 16;
const REPLAY: u32 = 17;
/// Always 0 on GV100.
const CRC_MASKED: u32 = 19;
const CRC_FLIT: u32 = 20;

/// Bits that nvdriver refuses. Stock clears throughput counters for bits 1 and 3 and sets a bit of `0x190` for bit 21,
/// in registers that nvdriver does not use. It gives INVALID_ARGUMENT for bits 0 and 2.
const NOT_CLEARED: u64 = 0x20_000f;
/// The counters, their control register and its clear bits, in the order of stock. On LR10, bit 2 of `0x3280`
/// clears the error rates and all these bits are write-only; for GV100 this is inferred.
const CLEAR: [(u64, u32, u32); 4] = [
    (0xff << LANE_CRC, 0x3280, 0b110),
    (1 << CRC_FLIT, 0x3280, 0b101),
    (1 << REPLAY, 0x2280, 0x100),
    (1 << RECOVERY, 0x80, 0b100),
];

/// Registers of a link, from its DLPL base.
const RECOVERY_COUNT: u32 = 0x8c;
const REPLAY_COUNT: u32 = 0x2288;
const RX_CONFIG: u32 = 0x3000;
const CRC_FLIT_COUNT: u32 = 0x3288;
/// Lanes 0 to 3, one byte each. Lanes 4 to 7 are in the next register.
const LANE_CRC_COUNT: u32 = 0x328c;

/// `0x20803050` on GV100 (`_nv057753rm` -> `_nv047333rm`): the counters of the links in either link mask. Only the values
/// that were asked for are written, not the overflow bytes, and nothing is written with an error.
///
/// `active` tells if nvdriver has started a link. Another link gives NOT_SUPPORTED, and so does a register that cannot be
/// read (stock divergence SD-154).
pub fn counters_gv100(
    active: impl Fn(usize) -> bool,
    mut read32: impl FnMut(u32) -> Result<u32, NvStatus>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() != COUNTERS_PARAMS {
        return status::INVALID_PARAM_STRUCT;
    }
    let links = u64::from(crate::le::idx::u32(params, 0)) | crate::le::idx::u64(params, 0x10);
    let [mask, high] = [0x18, 0x20].map(|at| crate::le::idx::u64(params, at));
    if links.count_ones() as usize > GV100_MAX_LINKS {
        return status::INVALID_ARGUMENT;
    }
    if mask & KNOWN == 0 && mask.count_ones() + high.count_ones() <= COUNTERS {
        return status::OK;
    }
    if mask & !KNOWN != 0 || high != 0 || links >> GV100_MAX_LINKS != 0 {
        return status::INVALID_ARGUMENT;
    }
    if links == 0 {
        return status::OK;
    }
    if mask & REFUSED != 0 {
        return status::NOT_SUPPORTED;
    }
    // `black_box` hides the zero: a plain zero fill becomes a `memset` call, which the kernel object must not make.
    let zero = core::hint::black_box(0u16);
    let mut values = [[zero; (CRC_FLIT - LANE_CRC + 1) as usize]; GV100_MAX_LINKS];
    for (link, values) in values.iter_mut().enumerate() {
        if links & (1 << link) == 0 {
            continue;
        }
        if !active(link) {
            return status::NOT_SUPPORTED;
        }
        if let Err(status) = link_counters(dlpl_base(link as u8), mask, &mut read32, values) {
            return status;
        }
    }
    // By reference: iterating the table by value copies it with a `memcpy` call.
    for (link, values) in values.iter().enumerate() {
        for (bit, &value) in (LANE_CRC..).zip(values) {
            if links & (1 << link) != 0 && mask & (1 << bit) != 0 {
                let at = LINKS + link * LINK_STRIDE + bit as usize * 16 + 8;
                crate::le::idx::put_u64(params, at, value.into());
            }
        }
    }
    status::OK
}

/// `0x20803051` on GV100 (`_nv057508rm` -> `_nv057509rm` -> `_nv038425rm`): clears the counters that `counters_gv100`
/// reads, with the register accesses of stock. Stock gives OK for a link or a counter that GV100 does not have.
///
/// A link that nvdriver has not started and the bits 0 to 3 and 21 give NOT_SUPPORTED with no write. A control register
/// that cannot be read is not written and ends the control; registers before it are cleared by then (stock divergence
/// SD-154).
pub fn clear_counters_gv100(
    engine: &mut dyn Engine,
    gpu: u32,
    active: impl Fn(usize) -> bool,
    params: &[u8],
) -> NvStatus {
    if params.len() != CLEAR_PARAMS {
        return status::INVALID_PARAM_STRUCT;
    }
    let links = u64::from(crate::le::idx::u32(params, 0)) | crate::le::idx::u64(params, 0x10);
    let [mask, high] = [0x18, 0x20].map(|at| crate::le::idx::u64(params, at));
    if links.count_ones() as usize > GV100_MAX_LINKS {
        return status::INVALID_ARGUMENT;
    }
    if mask & KNOWN == 0 {
        return status::OK;
    }
    if mask & !KNOWN != 0 || high != 0 {
        return status::INVALID_ARGUMENT;
    }
    let asked = |link: &usize| links & (1 << link) != 0;
    let mut wanted = (0..GV100_MAX_LINKS).filter(asked);
    if wanted.any(|link| mask & NOT_CLEARED != 0 || !active(link)) {
        return status::NOT_SUPPORTED;
    }
    for link in (0..GV100_MAX_LINKS).filter(asked) {
        for (counters, register, clear) in CLEAR {
            if mask & counters == 0 {
                continue;
            }
            let register = dlpl_base(link as u8) + register;
            let cleared = match engine.read_bar0(gpu, register) {
                Ok(word) if is_pri_fault_word(word) => Err(status::NOT_SUPPORTED),
                Ok(word) => engine.write_bar0(gpu, register, word | clear),
                Err(status) => Err(status),
            };
            if let Err(status) = cleared {
                return status;
            }
        }
    }
    status::OK
}

/// The counters of `mask` for the link at `base`; `values[0]` is counter [`LANE_CRC`].
fn link_counters(
    base: u32,
    mask: u64,
    read32: &mut impl FnMut(u32) -> Result<u32, NvStatus>,
    values: &mut [u16],
) -> Result<(), NvStatus> {
    // A count can look like a PRI fault word. In that case, the link state register tells which one it is: it is in the
    // same block, and a good value of it never looks like a fault.
    let mut read = |register| {
        let word = read32(base + register)?;
        if is_pri_fault_word(word) && is_pri_fault_word(read32(base + DLPL_LINK_STATE)?) {
            return Err(status::NOT_SUPPORTED);
        }
        Ok(word)
    };
    let mut lanes = 0u64;
    if mask & (0xff << LANE_CRC) != 0 {
        // The lane order is a setting, not a count: a fault word is refused, also if the link state is good.
        let config = read(RX_CONFIG)?;
        if is_pri_fault_word(config) {
            return Err(status::NOT_SUPPORTED);
        }
        lanes = u64::from(read(LANE_CRC_COUNT)?) | u64::from(read(LANE_CRC_COUNT + 4)?) << 32;
        // `_nv037860rm`: bit 24 tells if the lanes are reversed if bit 29 is set, else bit 8.
        let reversed = if config & 1 << 29 != 0 { 24 } else { 8 };
        if config & 1 << reversed != 0 {
            lanes = lanes.swap_bytes();
        }
    }
    for (bit, value) in (LANE_CRC..).zip(values) {
        if mask & (1 << bit) == 0 {
            continue;
        }
        *value = match bit {
            RECOVERY => read(RECOVERY_COUNT)? as u16 & 0x3ff,
            REPLAY => (read(REPLAY_COUNT)? >> 16) as u16,
            CRC_MASKED => 0,
            CRC_FLIT => read(CRC_FLIT_COUNT)? as u16,
            lane => (lanes >> (8 * (lane - LANE_CRC))) as u16 & 0xff,
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    const ALL: u64 = 0x1b_ff00;

    /// The registers of each link in the offline runs of stock. Stock took the bases (`0xa10000`, and `0x8000` more
    /// for each link) from the discovery table that was recorded on a V100.
    fn stock(register: u32) -> Option<u32> {
        let offset = register.checked_sub(0xa1_0000).filter(|&o| o < 0x3_0000)?;
        Some(match offset % 0x8000 {
            0x8c => 0x9abc_d6a5,
            0x2288 => 0x4321_f00d,
            0x3000 => 0,
            0x3288 => 0xfeed_5678,
            0x328c => 0x4433_2211,
            0x3290 => 0x8877_6655,
            _ => return None,
        })
    }

    /// The status for the link masks at `+0` and `+0x10` and the counter mask at `+0x18` and `+0x20`, and each 8 bytes
    /// of the block that changed. Link 5 is not active.
    fn ask(
        links: (u32, u64),
        mask: (u64, u64),
        read: impl Fn(u32) -> Option<u32>,
    ) -> (u32, Vec<(usize, u64)>) {
        let mut params = std::vec![0xa5u8; COUNTERS_PARAMS];
        crate::le::idx::put_u32(&mut params, 0, links.0);
        for (at, word) in [(0x10, links.1), (0x18, mask.0), (0x20, mask.1)] {
            crate::le::idx::put_u64(&mut params, at, word);
        }
        let sent = params.clone();
        let read = |register| read(register).ok_or(status::INVALID_STATE);
        let status = counters_gv100(|link| link != 5, read, &mut params);
        let changed = (0..COUNTERS_PARAMS)
            .step_by(8)
            .filter(|&at| params[at..at + 8] != sent[at..at + 8]);
        let changed = changed.map(|at| (at, crate::le::idx::u64(&params, at)));
        (status.0, changed.collect())
    }

    /// Requests and replies of stock 580.178.04, whose `0x20803050` was run offline for GV100.
    #[test]
    fn the_link_counters_are_the_ones_of_the_stock_control() {
        // the counters from `at`: the lanes, then recovery, replay, bit 19 and CRC flit
        let reply = |at: usize, lanes: [u64; 8]| -> Vec<(usize, u64)> {
            let others = [(8, 0x2a5), (9, 0x4321), (11, 0), (12, 0x5678)];
            let counters = (0..).zip(lanes).chain(others);
            counters.map(|(n, value)| (at + 16 * n, value)).collect()
        };
        const LANES: [u64; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        const REVERSED: [u64; 8] = [0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11];
        let link0 = reply(0xb0, LANES);
        assert_eq!(ask((0, 1), (ALL, 0), stock), (0, link0.clone()));
        let both = [link0, reply(0x5f0, LANES)].concat();
        assert_eq!(ask((0, 9), (ALL, 0), stock), (0, both));
        // both link masks count
        let flits = std::vec![(0x170, 0x5678), (0x330, 0x5678)];
        assert_eq!(ask((2, 1), (1 << 20, 0), stock), (0, flits));
        for (config, lanes) in [
            (0x100, REVERSED),
            (0x2000_0000, LANES),
            (0x2100_0000, REVERSED),
            (0x2100_0100, REVERSED),
            (0x2000_0100, LANES),
            (0x0100_0000, LANES),
        ] {
            let read = |r| stock(r).map(|word| if r == 0xa2_3000 { config } else { word });
            let expected = (0, reply(0x430, lanes));
            assert_eq!(ask((0, 4), (ALL, 0), read), expected, "{config:#x}");
        }
        // no counter that stock knows, or no link
        let bits28 = 0x3_ffff_ffc0_0000;
        for mask in [(0, 0), (1 << 21, 0), (1 << 22, 0), (bits28, 0), (0, 1)] {
            assert_eq!(ask((0, 1), mask, stock), (0, Vec::new()), "{mask:x?}");
        }
        assert_eq!(ask((0, 0), (ALL, 0), stock), (0, Vec::new()));
        // refused by stock: unknown bits, links that do not exist, counters that GV100 does not have
        for mask in [(ALL, 1), (ALL | 1 << 22, 0), (bits28, 1)] {
            assert_eq!(ask((0, 1), mask, stock), (0x1f, Vec::new()), "{mask:x?}");
        }
        for links in [(0, 0x40), (0, 0x41), (0, 1 << 63), (0x40, 0)] {
            let reply = ask(links, (1 << 20, 0), stock);
            assert_eq!(reply, (0x1f, Vec::new()), "{links:x?}");
        }
        for bit in [0, 1, 2, 3, 4, 5, 6, 7, 18] {
            let reply = ask((0, 1), (1 << bit, 0), stock);
            assert_eq!(reply, (0x56, Vec::new()), "{bit}");
        }
    }

    #[test]
    fn a_link_counter_that_cannot_be_read_is_an_error() {
        const FAULT: u32 = 0xbadf_1100;
        // link 5 is not active, and nothing of link 0 is written
        assert_eq!(ask((0, 0x21), (ALL, 0), stock), (0x56, Vec::new()));
        // the second link fails
        let read = |r| stock(r).filter(|_| r < 0xa1_8000);
        let failed = (status::INVALID_STATE.0, Vec::new());
        assert_eq!(ask((0, 3), (ALL, 0), read), failed);
        for (word, lanes) in [(FAULT, [0x00, 0xba]), (u32::MAX, [0xff, 0xff])] {
            assert_eq!(ask((0, 1), (ALL, 0), |_| Some(word)), (0x56, Vec::new()));
            // the link state (the value of a recorded V100) can be read: the word is a count
            let state = [(0xa1_0000, 0x890a_0003), (0xa1_328c, word)];
            let read = |r| Some(state.iter().find(|s| s.0 == r).map_or(0, |s| s.1));
            let expected = std::vec![(0xb0, lanes[0]), (0xe0, lanes[1])];
            assert_eq!(ask((0, 1), (0x900, 0), read), (0, expected));
            // the lane order is not a count, and only the lanes need it
            let read = |r| {
                if r == 0xa1_3000 {
                    Some(word)
                } else {
                    stock(r).or(Some(0x890a_0003))
                }
            };
            for mask in [ALL, 0x100, 0x8000] {
                assert_eq!(ask((0, 1), (mask, 0), read), (0x56, Vec::new()));
            }
            let flits = std::vec![(0x170, 0x5678)];
            assert_eq!(ask((0, 1), (1 << 20, 0), read), (0, flits));
        }
    }
}
