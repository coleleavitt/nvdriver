//! GP100 PMU Falcon register backend for `gp100_cold_devinit`.
//!
//! The register sequence is tied to Linux Nouveau v6.8:
//! * `nvkm/subdev/devinit/gm200.c` for DEVINIT/PRE_OS upload and execution
//!   (`pmu_code`, `pmu_data`, `pmu_args`, `pmu_exec`);
//! * `nvkm/falcon/gm200.c` + `nvkm/subdev/pmu/gm200.c` for the PMU reset, which the
//!   caller supplies through [`Io::reset_pmu`] (the kernel uses the GP100 runtime's own
//!   `gm200_reset_pmu`, already hardware-tested for the ACR load).
//!
//! Imported from upstream PR 453 (Selten23) and adapted:
//! * the reset moved to the caller (see above);
//! * `read_dmem_word` writes DMEMC with the bare address, as Nouveau's `pmu_args` does
//!   (PR 453 added the read auto-increment bit 25 and a read-back);
//! * every access is checked against [`write_allowed`] / [`read_allowed`] first.
//!
//! The read-back checks on IMEMC, IMEMT, DMEMC (upload streams), MAILBOX0, BOOTVEC and
//! DMACTL are PR 453's; per its README they ran on a physical P100. They only read.

use super::gp100_cold_devinit::{Phase, Transport};
use super::gp100_cold_post::note;

pub const PMU_BASE: u32 = 0x0010_a000;
pub const MAILBOX0: u32 = PMU_BASE + 0x040;
pub const MAILBOX1: u32 = PMU_BASE + 0x044;
pub const CPUCTL: u32 = PMU_BASE + 0x100;
pub const BOOTVEC: u32 = PMU_BASE + 0x104;
pub const HWCFG: u32 = PMU_BASE + 0x108;
pub const DMACTL: u32 = PMU_BASE + 0x10c;
pub const IMEMC: u32 = PMU_BASE + 0x180;
pub const IMEMD: u32 = PMU_BASE + 0x184;
pub const IMEMT: u32 = PMU_BASE + 0x188;
pub const DMEMC: u32 = PMU_BASE + 0x1c0;
pub const DMEMD: u32 = PMU_BASE + 0x1c4;
pub const SCTL: u32 = PMU_BASE + 0x240;
const AINCW: u32 = 1 << 24;
const SECURE: u32 = 1 << 28;

/// Registers this backend may write. The PMU reset (`Io::reset_pmu`) is the caller's and
/// writes `0x200`, `0x10a014`, `0x10a040`, `0x10a048`, `0x10a084` itself.
pub const fn write_allowed(register: u32) -> bool {
    matches!(
        register,
        MAILBOX0 | CPUCTL | BOOTVEC | DMACTL | IMEMC | IMEMD | IMEMT | DMEMC | DMEMD
    )
}

/// Registers this backend may read.
pub const fn read_allowed(register: u32) -> bool {
    matches!(
        register,
        MAILBOX0 | BOOTVEC | DMACTL | IMEMC | IMEMT | DMEMC | DMEMD
    )
}

/// Register access for the cold POST. Errors are kernel errno values.
pub trait Io {
    fn read32(&mut self, register: u32) -> Result<u32, i32>;
    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32>;
    /// Busy-wait about one millisecond.
    fn wait_one_ms(&mut self);
    /// Nouveau `nvkm_falcon_reset(pmu)` for GP100: `gm200_flcn_disable` (ITFEN &= ~3,
    /// IRQMCLR = ~0, PMC_ENABLE bit 13 off) then `gm200_flcn_enable` (PMC bit 13 on, wait
    /// for the IMEM/DMEM scrub, PMU 0x084 = BOOT0).
    fn reset_pmu(&mut self) -> Result<(), i32>;
    /// Record a bring-up note.
    fn note(&mut self, code: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io {
        register: u32,
        errno: i32,
    },
    Readback {
        register: u32,
        expected: u32,
        actual: u32,
    },
    Sentinel {
        register: u32,
        value: u32,
    },
    NonContiguous {
        expected: u32,
        actual: u32,
    },
    AddressOverflow {
        address: u32,
    },
    Denied {
        register: u32,
    },
    Reset {
        errno: i32,
    },
}

impl Error {
    /// Register (or 0) for bring-up notes.
    pub const fn register(self) -> u32 {
        match self {
            Self::Io { register, .. }
            | Self::Readback { register, .. }
            | Self::Sentinel { register, .. }
            | Self::Denied { register } => register,
            Self::NonContiguous { actual, .. } => actual,
            Self::AddressOverflow { address } => address,
            Self::Reset { .. } => 0x200,
        }
    }
}

pub struct Backend<'a, I> {
    io: &'a mut I,
    phase: Phase,
    imem_next: Option<(u32, bool)>,
    dmem_next: Option<u32>,
}

impl<'a, I: Io> Backend<'a, I> {
    pub fn new(io: &'a mut I) -> Self {
        Self {
            io,
            phase: Phase::Validate,
            imem_next: None,
            dmem_next: None,
        }
    }

    pub fn phase_reached(&self) -> Phase {
        self.phase
    }

    fn read(&mut self, register: u32) -> Result<u32, Error> {
        if !read_allowed(register) {
            return Err(Error::Denied { register });
        }
        let value = self
            .io
            .read32(register)
            .map_err(|errno| Error::Io { register, errno })?;
        if value == u32::MAX || value >> 16 == 0xbadf {
            return Err(Error::Sentinel { register, value });
        }
        Ok(value)
    }

    fn write(&mut self, register: u32, value: u32) -> Result<(), Error> {
        if !write_allowed(register) {
            return Err(Error::Denied { register });
        }
        self.io
            .write32(register, value)
            .map_err(|errno| Error::Io { register, errno })
    }

    fn write_checked(&mut self, register: u32, value: u32) -> Result<(), Error> {
        self.write(register, value)?;
        let actual = self.read(register)?;
        if actual != value {
            return Err(Error::Readback {
                register,
                expected: value,
                actual,
            });
        }
        Ok(())
    }
}

impl<I: Io> Transport for Backend<'_, I> {
    type Error = Error;

    fn phase(&mut self, phase: Phase) {
        self.phase = phase;
        if matches!(phase, Phase::DevinitLoad | Phase::PreOsLoad) {
            self.imem_next = None;
            self.dmem_next = None;
        }
        self.io.note(note::PHASE, phase as u32);
    }

    fn reset_pmu(&mut self) -> Result<(), Self::Error> {
        self.io
            .reset_pmu()
            .map_err(|errno| Error::Reset { errno })?;
        self.imem_next = None;
        self.dmem_next = None;
        Ok(())
    }

    fn write_imem_word(
        &mut self,
        destination: u32,
        word: u32,
        secure: bool,
    ) -> Result<(), Self::Error> {
        if let Some((expected, _same_secure)) = self.imem_next {
            if destination != expected && destination & 0xff != 0 {
                return Err(Error::NonContiguous {
                    expected,
                    actual: destination,
                });
            }
            // A contiguous boot-to-code transition legitimately changes the
            // secure bit and starts a new IMEM control stream.
        }
        let start = self
            .imem_next
            .is_none_or(|(next, old)| next != destination || old != secure);
        if start {
            // pmu_code: IMEMC = 0x01000000 | sec << 28 | dst, once per image.
            let control = AINCW | destination | if secure { SECURE } else { 0 };
            self.write_checked(IMEMC, control)?;
        }
        if destination & 0xff == 0 {
            // pmu_code: IMEMT = (dst + i) >> 8 every 256 bytes.
            self.write_checked(IMEMT, destination >> 8)?;
        }
        self.write(IMEMD, word)?;
        self.imem_next = Some((
            destination.checked_add(4).ok_or(Error::AddressOverflow {
                address: destination,
            })?,
            secure,
        ));
        Ok(())
    }

    fn write_dmem_word(&mut self, destination: u32, word: u32) -> Result<(), Self::Error> {
        if self.dmem_next != Some(destination) {
            // pmu_data: DMEMC = 0x01000000 | dst, once per block.
            self.write_checked(DMEMC, AINCW | destination)?;
        }
        self.write(DMEMD, word)?;
        self.dmem_next = Some(destination.checked_add(4).ok_or(Error::AddressOverflow {
            address: destination,
        })?);
        Ok(())
    }

    fn read_dmem_word(&mut self, address: u32) -> Result<u32, Self::Error> {
        // pmu_args: DMEMC = address (no auto-increment bits), then read DMEMD.
        self.write(DMEMC, address)?;
        self.dmem_next = None;
        self.read(DMEMD)
    }

    fn write_devinit_status(&mut self, value: u32) -> Result<(), Self::Error> {
        self.write_checked(MAILBOX0, value)
    }

    fn read_devinit_status(&mut self) -> Result<u32, Self::Error> {
        self.read(MAILBOX0)
    }

    fn execute(&mut self, entry: u32) -> Result<(), Self::Error> {
        // pmu_exec: BOOTVEC = entry, DMACTL = 0, CPUCTL = 2 (start).
        self.write_checked(BOOTVEC, entry)?;
        self.write_checked(DMACTL, 0)?;
        // CPUCTL changes as soon as execution begins; no read-back.
        self.write(CPUCTL, 2)
    }

    fn wait_one_ms(&mut self) -> Result<(), Self::Error> {
        self.io.wait_one_ms();
        Ok(())
    }
}
