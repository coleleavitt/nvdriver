//! Temperature limits of the thermal events on Maxwell, for control `0x20808546` (580.178.04
//! `_nv058647rm`, `_nv016237rm`). `libnvidia-ml` shows event 3 as "GPU Shutdown Temp" and the
//! lowest answer of events 4 to 8 as "GPU Slowdown Temp".
use super::status;
use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::le::idx::put_u32;
use nv_rs_abi::NvStatus;

const EVENT_USE: u64 = 0x2_0798; // One bit for each event: 1 = enabled (`_nv059319rm`)
const EVENT_0: u64 = 0x2_0700; // One word for each event (`_nv059340rm`)
const FIRST: u8 = 3;
const COUNT: usize = 6; // Events 3 to 8

/// The enable word and the words of events 3 to 8, read after devinit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxwellThermalLimits {
    enabled: u32,
    events: [Option<u32>; COUNT],
}

impl MaxwellThermalLimits {
    /// `None` on other chips than GM10x (`0x110`) and GM20x (`0x120`), and when the enable word
    /// cannot be read. An event word that cannot be read removes only that event.
    pub fn read(architecture: u32, try_rd: impl Fn(u64) -> Option<u32>) -> Option<Self> {
        if !matches!(architecture, 0x110 | 0x120) {
            return None;
        }
        let rd = |offset| try_rd(offset).filter(|v| !is_pri_fault_word(*v));
        let enabled = rd(EVENT_USE)?;
        let mut events = [None; COUNT];
        for (event, word) in (u64::from(FIRST)..).zip(&mut events) {
            *word = rd(EVENT_0 + 4 * event);
        }
        Some(Self { enabled, events })
    }

    /// Temperature in degrees C and slowdown factor (`0x100` = full clock) of an enabled event.
    fn event(&self, event: u8) -> Option<[u32; 2]> {
        let word = (*self.events.get(usize::from(event.checked_sub(FIRST)?))?)?;
        let [temperature, divider] = [word & 0xff, (word >> 8 & 0x3f) + 2];
        // Factor: `_nv059330rm` and `_nv059081rm`.
        (self.enabled >> event & 1 != 0 && temperature != 0)
            .then_some([temperature, (0x200 + (divider >> 1)) / divider])
    }
}

/// `0x20808546` on Maxwell. Stock refuses an event that is not enabled with `NOT_SUPPORTED` and
/// writes nothing. Only the request without a sensor offset is answered (byte `0x8` and byte
/// `0x14` are 0): stock divergence SD-147.
pub fn event_temperature(limits: Option<&MaxwellThermalLimits>, params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let limit = limits.and_then(|limits| limits.event(params[0]));
    let Some([temperature, factor]) = limit.filter(|_| params[8] == 0 && params[0x14] == 0) else {
        return status::NOT_SUPPORTED;
    };
    put_u32(params, 0x4, temperature << 8);
    put_u32(params, 0xc, factor);
    put_u32(params, 0x10, 0x100);
    status::OK
}
