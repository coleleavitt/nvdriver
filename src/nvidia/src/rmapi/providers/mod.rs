//! Producers of the state the information controls read.
//!
//! Each module reproduces what one original routine leaves in an object, from registers the
//! driver reads and from tables of the original, so that a control handler in
//! `rmapi::gpu` formats values this driver produced itself.
//!
//! | module | original producer | consumed by |
//! |---|---|---|
//! | `class_db` | `gpuConstructEngineTable`, `gpuBuildClassDB` `_nv030181rm`, the missing-engine sweep of `gpuStatePreInit` `_nv031220rm` | 0x800292 |
//! | `kernel_bus` | `kbusGetDeviceCaps` `_nv039407rm` | 0x801402 |
//! | `bif` | the OBJBIF capability words at +0xbf0 | 0x2080182a |
//! | `kernel_rc` | `krcWatchdogChangeState` `_nv042163rm` | 0x2080220c, 0x20802210 |
//! | `nvdec_caps` | the decoder capability table `_nv018405rm` | 0x801c01, 0x801c02 |
//! | `nvlink` | none: the DLPL counters behind `_nv047333rm` | 0x20803050 |
//! | `tmr` | `tmrGetTimeEx_GM107` `_nv059597rm` | 0x20800403 |
//! | `kernel_ce` | the copy-engine class update `_nv019120rm` of KernelCE StateLoad, `gpuUpdateEngineTable` `_nv031235rm` | 0x20800170 |
pub mod bif;
pub mod class_db;
mod class_db_gp104;
pub mod class_db_gv100;
pub mod kernel_bus;
pub mod kernel_ce;
pub mod kernel_rc;
pub mod nvdec_caps;
pub mod nvlink;
pub mod tmr;
