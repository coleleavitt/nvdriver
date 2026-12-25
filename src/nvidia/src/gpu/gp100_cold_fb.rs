//! Tesla P100 (GP100, `10de:15f8`) after our own cold POST: the memory-controller (FBPA) words
//! NVIDIA's driver sets at every start and that nothing else in this driver sets (report 36).
//! Module parameter `gp100_cold_fb` (a bit mask, default 7 = all three groups, 0 = off), and only
//! reached when `gp100_cold_post` POSTed the card in this load; a card NVIDIA's driver had first
//! already holds these values.
//!
//! **Measured (both cards, one boot per value, 2026-12-05).** Group 2 (`0x9a0450 &= ~6`) alone
//! takes the memory benchmark from 477.1 to 536.6 GB/s; groups 1 and 4 alone do not change it;
//! all three give 536.6 GB/s. The 90 % memory pattern test was clean in every case. The default
//! writes all three because that is the state NVIDIA's driver puts the card in.
//!
//! **Why.** A card we cold-start reads 477.1 GB/s in the memory benchmark; the same card after
//! NVIDIA's driver had it reads 536.6 GB/s at the same clocks. NVIDIA's host makes these writes at
//! every start (mmiotrace of its cold start of card 0a and of warm starts of both cards); after
//! its own VBIOS DEVINIT the words still hold their power-on values (`0x9a0584` reads
//! `0x15004000`, `0x9a0450` reads `0x806`, `0x9a0388` and `0x9a0474` read 0), and later starts
//! read back the values written, so they persist. Whether they cause the speed gap is not proven.
//!
//! **Groups** (bits of `gp100_cold_fb`, applied in NVIDIA's time order: 4, then 2, then 1):
//! - [`GROUP_RAM`] (1): `0x9a0584 &= !0x11000000`, then `0x10ecc0 = 0xffffffff`. The same two
//!   writes, in this order, end nouveau's `gp100_ram_init` (`nvkm/subdev/fb/ramgp100.c`), and
//!   NVIDIA's host makes them at every start (stock cold start 0a: `0x15004000` → `0x04004000`).
//! - [`GROUP_450`] (2): `0x9a0450 &= !6` (`0x806` → `0x800`), right before NVIDIA's clock-gating
//!   writes. No public name.
//! - [`GROUP_388`] (4): `0x9a0388 = 0x81000100`, `0x9a0388 = 0x80000000`, `0x9a0478` and
//!   `0x9a047c` = `0x00060006`, `0x9a0480..=0x9a048c` = 0, then `0x9a0474 |= 3`, as NVIDIA's host
//!   does right after its DEVINIT. No public name.
//! - [`READ_ONLY`] (0x80): read and note the words, write nothing.
//!
//! None of these is a clock source, divider, PLL or voltage. `0x9a0000` is the FBPA broadcast
//! window (nouveau `ramgp100.c` writes `0x9a0584` / `0x9a065c` / `0x9a0160` there); this code
//! never reads it (reads in `0x9a02f0..0x9a0318` have wedged the PRI bus on our cards): it reads
//! the 16 per-FBPA copies at `0x900000 + 0x4000 * n`, requires each to hold a value NVIDIA's host
//! was seen to read there, and writes the broadcast address with the value NVIDIA's host wrote.
//! All checks come before the first write: a refusal writes nothing.

/// `gp100_cold_fb` bits.
pub const GROUP_RAM: u32 = 1;
pub const GROUP_450: u32 = 2;
pub const GROUP_388: u32 = 4;
pub const READ_ONLY: u32 = 0x80;
/// Every bit `gp100_cold_fb` may carry.
pub const KNOWN_BITS: u32 = GROUP_RAM | GROUP_450 | GROUP_388 | READ_ONLY;

/// `NV_PMC_BOOT_0` on GP100 and the PCI identity through the BAR0 config mirror.
pub const BOOT0: u32 = 0x0000_0000;
pub const GP100_BOOT0: u32 = 0x1300_00a1;
pub const PCI_ID: u32 = 0x0008_8000;
pub const P100_PCI_ID: u32 = 0x15f8_10de;

/// FBPA unicast base, stride and count on GP100; the broadcast window.
pub const FBPA_BASE: u32 = 0x0090_0000;
pub const FBPA_STRIDE: u32 = 0x4000;
pub const FBPAS: u32 = 16;
pub const FBPA_BROADCAST: u32 = 0x009a_0000;

/// Word offsets inside an FBPA.
pub const W160: u32 = 0x160;
pub const W388: u32 = 0x388;
pub const W450: u32 = 0x450;
pub const W474: u32 = 0x474;
pub const W478: u32 = 0x478;
pub const W47C: u32 = 0x47c;
pub const W584: u32 = 0x584;
/// Written by NVIDIA's host and by nouveau's `gp100_ram_init` after `0x9a0584`; never read.
pub const R10ECC0: u32 = 0x0010_ecc0;

/// Bring-up notes `0x4c47_0440..0x4c47_0448` (`docs/GPU_BRINGUP_GUIDE.md`).
pub mod note {
    /// Result: the groups written (bits as `gp100_cold_fb`), `0x80` read-only done, or
    /// `0x1000 | code` refused (`super::refusal`).
    pub const RESULT: u32 = 0x4c47_0440;
    /// Refusal detail: the register that refused (0 when none).
    pub const DETAIL: u32 = 0x4c47_0441;
    /// Refusal detail: the value read there.
    pub const VALUE: u32 = 0x4c47_0442;
    /// FBPA 0 before any write: `0x584`, `0x450 << 16 | 0x474`, `0x388`, `0x160`.
    pub const BEFORE_584: u32 = 0x4c47_0443;
    pub const BEFORE_450_474: u32 = 0x4c47_0444;
    pub const BEFORE_388: u32 = 0x4c47_0445;
    pub const BEFORE_160: u32 = 0x4c47_0448;
    /// FBPA 0 after the writes: `0x584`, `0x450 << 16 | 0x474`.
    pub const AFTER_584: u32 = 0x4c47_0446;
    pub const AFTER_450_474: u32 = 0x4c47_0447;
}

/// Refusal codes (`note::RESULT` = `0x1000 | code`).
pub mod refusal {
    /// `gp100_cold_fb` carries an unknown bit.
    pub const UNKNOWN_BITS: u32 = 1;
    /// Not a GP100 Tesla P100 PCIe 16 GB (BOOT0 or PCI identity).
    pub const BOARD: u32 = 2;
    /// An FBPA word holds a value NVIDIA's host was never seen to read there.
    pub const UNEXPECTED: u32 = 3;
    /// A register access failed (detail: register, value: errno).
    pub const ACCESS: u32 = 4;
    /// The 16 FBPA copies of a word disagree (detail: the first that differs from FBPA 0).
    pub const SPREAD: u32 = 5;
}

/// Register access for [`apply`]; the kernel's cold-POST register guard implements it.
pub trait FbIo {
    fn read32(&mut self, register: u32) -> Result<u32, i32>;
    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32>;
    fn note(&mut self, code: u32, value: u32);
}

/// Why [`apply`] wrote nothing (or stopped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub code: u32,
    pub register: u32,
    pub value: u32,
}

/// One host write, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub register: u32,
    pub value: u32,
}

/// The values NVIDIA's host was seen to read in each checked word (card 0a cold, both cards warm).
pub fn expected(word: u32, value: u32) -> bool {
    match word {
        W584 => value == 0x1500_4000 || value == 0x0400_4000,
        W450 => value == 0x806 || value == 0x800,
        W388 => value == 0 || value == 0x8000_0000,
        W474 => value == 0 || value == 3,
        _ => false,
    }
}

/// The words a group checks before writing.
pub fn checked_words(groups: u32) -> impl Iterator<Item = u32> {
    [
        (GROUP_388, W388),
        (GROUP_388, W474),
        (GROUP_450, W450),
        (GROUP_RAM, W584),
    ]
    .into_iter()
    .filter(move |&(group, _)| groups & group != 0)
    .map(|(_, word)| word)
}

/// The writes for `groups`, in NVIDIA's time order (`GROUP_388`, `GROUP_450`, `GROUP_RAM`).
/// `w474` and `w584` are the FBPA values read before (all 16 equal): the read-modify-write
/// results are computed from them, as NVIDIA's host and nouveau's `nvkm_mask` do.
pub fn plan(groups: u32, w450: u32, w474: u32, w584: u32) -> heapless_plan::Plan {
    let mut out = heapless_plan::Plan::new();
    let b = |word: u32| FBPA_BROADCAST + word;
    if groups & GROUP_388 != 0 {
        out.push(b(W388), 0x8100_0100);
        out.push(b(W388), 0x8000_0000);
        out.push(b(W478), 0x0006_0006);
        out.push(b(W47C), 0x0006_0006);
        for word in [0x480, 0x484, 0x488, 0x48c] {
            out.push(b(word), 0);
        }
        out.push(b(W474), w474 | 3);
    }
    if groups & GROUP_450 != 0 {
        out.push(b(W450), w450 & !6);
    }
    if groups & GROUP_RAM != 0 {
        out.push(b(W584), w584 & !0x1100_0000);
        out.push(R10ECC0, 0xffff_ffff);
    }
    out
}

/// A fixed-size write list (no allocation in the kernel).
pub mod heapless_plan {
    use super::Write;

    pub const MAX: usize = 12;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Plan {
        writes: [Write; MAX],
        len: usize,
    }

    impl Default for Plan {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Plan {
        pub const fn new() -> Self {
            Self {
                writes: [Write {
                    register: 0,
                    value: 0,
                }; MAX],
                len: 0,
            }
        }

        pub fn push(&mut self, register: u32, value: u32) {
            if self.len < MAX {
                self.writes[self.len] = Write { register, value };
                self.len += 1;
            }
        }

        pub fn as_slice(&self) -> &[Write] {
            &self.writes[..self.len]
        }
    }
}

fn read<I: FbIo>(io: &mut I, register: u32) -> Result<u32, Refusal> {
    io.read32(register).map_err(|errno| Refusal {
        code: refusal::ACCESS,
        register,
        value: errno as u32,
    })
}

/// Reads one word in all 16 FBPAs; all must be equal.
fn read_fbpas<I: FbIo>(io: &mut I, word: u32) -> Result<u32, Refusal> {
    let first = read(io, FBPA_BASE + word)?;
    for n in 1..FBPAS {
        let register = FBPA_BASE + FBPA_STRIDE * n + word;
        let value = read(io, register)?;
        if value != first {
            return Err(Refusal {
                code: refusal::SPREAD,
                register,
                value,
            });
        }
    }
    Ok(first)
}

fn run<I: FbIo>(io: &mut I, bits: u32) -> Result<u32, Refusal> {
    if bits & !KNOWN_BITS != 0 {
        return Err(Refusal {
            code: refusal::UNKNOWN_BITS,
            register: 0,
            value: bits,
        });
    }
    for (register, want) in [(BOOT0, GP100_BOOT0), (PCI_ID, P100_PCI_ID)] {
        let value = read(io, register)?;
        if value != want {
            return Err(Refusal {
                code: refusal::BOARD,
                register,
                value,
            });
        }
    }
    let groups = bits & !READ_ONLY;
    // Read and note every word (FBPA 0 values), whatever the groups, so read-only mode tells all.
    let w584 = read_fbpas(io, W584)?;
    let w450 = read_fbpas(io, W450)?;
    let w474 = read_fbpas(io, W474)?;
    let w388 = read_fbpas(io, W388)?;
    let w160 = read(io, FBPA_BASE + W160)?;
    io.note(note::BEFORE_584, w584);
    io.note(note::BEFORE_450_474, (w450 << 16) | (w474 & 0xffff));
    io.note(note::BEFORE_388, w388);
    io.note(note::BEFORE_160, w160);
    let value_of = |word: u32| match word {
        W584 => w584,
        W450 => w450,
        W474 => w474,
        _ => w388,
    };
    for word in checked_words(groups) {
        let value = value_of(word);
        if !expected(word, value) {
            return Err(Refusal {
                code: refusal::UNEXPECTED,
                register: FBPA_BASE + word,
                value,
            });
        }
    }
    if bits & READ_ONLY != 0 {
        return Ok(READ_ONLY);
    }
    for write in plan(groups, w450, w474, w584).as_slice() {
        io.write32(write.register, write.value)
            .map_err(|errno| Refusal {
                code: refusal::ACCESS,
                register: write.register,
                value: errno as u32,
            })?;
    }
    let a584 = read(io, FBPA_BASE + W584)?;
    let a450 = read(io, FBPA_BASE + W450)?;
    let a474 = read(io, FBPA_BASE + W474)?;
    io.note(note::AFTER_584, a584);
    io.note(note::AFTER_450_474, (a450 << 16) | (a474 & 0xffff));
    Ok(groups)
}

/// Applies the groups in `bits` (the `gp100_cold_fb` value) after our own cold POST. `bits == 0`
/// does nothing at all (no register access, no note). Returns the groups written, `READ_ONLY`,
/// or the refusal; a refusal before the first write leaves the card untouched.
pub fn apply<I: FbIo>(io: &mut I, bits: u32) -> Result<u32, Refusal> {
    if bits == 0 {
        return Ok(0);
    }
    let result = run(io, bits);
    match result {
        Ok(done) => io.note(note::RESULT, done),
        Err(refusal) => {
            io.note(note::RESULT, 0x1000 | refusal.code);
            io.note(note::DETAIL, refusal.register);
            io.note(note::VALUE, refusal.value);
        }
    }
    result
}

#[cfg(test)]
#[path = "gp100_cold_fb_tests.rs"]
mod tests;
