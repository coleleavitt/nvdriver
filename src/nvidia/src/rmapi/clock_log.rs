//! The log behind "Clock samples" of `nvidia-smi -q`, `0x20809040` (`_nv057543rm`).
use crate::le::idx::{put_u32, put_u64};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

const RECORDS: usize = 100;
const RECORD_BYTES: usize = 0x30;
/// Memory clock domain, as `0x20809064` names it.
const MCLK_DOMAIN: u32 = 0x10;

#[derive(Clone, Copy)]
struct Record {
    /// PTIMER time; NVML converts it with `0x20800406`.
    time_ns: u64,
    gpc_khz: u32,
    mclk_khz: u32,
}

/// A ring of the last clock changes of one GPU. Like stock's (`_nv031349rm`), its place starts
/// again at 0 after the last record and unused records of the reply are zero.
///
/// Stock logs a change when it programs the clocks. This log holds the changes that the live
/// telemetry reads (stock divergence SD-168).
pub struct ClockLog {
    records: [Record; RECORDS],
    /// Where the next record goes.
    place: usize,
    /// How many records are in the ring; they are the first ones.
    used: usize,
}

impl ClockLog {
    pub const EMPTY: Self = Self {
        records: [Record {
            time_ns: 0,
            gpc_khz: 0,
            mclk_khz: 0,
        }; RECORDS],
        place: 0,
        used: 0,
    };

    pub fn clear(&mut self) {
        self.place = 0;
        self.used = 0;
    }

    /// Adds clocks that were just read, if they differ from the last record. `now` reads PTIMER;
    /// without a time there is no record.
    pub fn note(&mut self, gpc_khz: u32, mclk_khz: u32, now: impl FnOnce() -> Option<u64>) {
        let last = &self.records[(self.place + RECORDS - 1) % RECORDS];
        if self.used != 0 && (last.gpc_khz, last.mclk_khz) == (gpc_khz, mclk_khz) {
            return;
        }
        let Some(time_ns) = now() else {
            return;
        };
        self.records[self.place] = Record {
            time_ns,
            gpc_khz,
            mclk_khz,
        };
        self.place = (self.place + 1) % RECORDS;
        self.used = (self.used + 1).min(RECORDS);
    }

    /// The reply: the byte place in the ring at +4 and all records from +8. Stock leaves the word
    /// at +0 alone. `gpc_domain` runs at `gpc_scale` times GPCCLK. The flags and the source of
    /// each clock stay 0: flags 0 is how stock marks a clock that it read and did not program.
    pub fn reply(&self, gpc_domain: u32, gpc_scale: u32, params: &mut [u8]) -> NvStatus {
        if params.len() != 8 + RECORDS * RECORD_BYTES {
            return status::INVALID_PARAM_STRUCT;
        }
        crate::le::idx::zero(&mut params[4..]);
        put_u32(params, 4, (self.place * RECORD_BYTES) as u32);
        for (i, record) in self.records.iter().take(self.used).enumerate() {
            let at = 8 + i * RECORD_BYTES;
            let gpc_khz = record.gpc_khz.saturating_mul(gpc_scale);
            put_u64(params, at, record.time_ns);
            put_u32(params, at + 0x0c, gpc_domain);
            put_u32(params, at + 0x10, gpc_khz);
            put_u32(params, at + 0x14, gpc_khz);
            put_u32(params, at + 0x20, MCLK_DOMAIN);
            put_u32(params, at + 0x24, record.mclk_khz);
            put_u32(params, at + 0x28, record.mclk_khz);
        }
        status::OK
    }
}
