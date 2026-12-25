extern crate std;

use super::*;
use std::collections::HashMap;
use std::vec::Vec;

/// Marker written to the log for `Io::reset_pmu`.
const RESET: u32 = 0xffff_fffe;
const ROM_LEN: usize = 0x2000;

fn p16(b: &mut [u8], a: usize, v: u16) {
    b[a..a + 2].copy_from_slice(&v.to_le_bytes());
}
fn p32(b: &mut [u8], a: usize, v: u32) {
    b[a..a + 4].copy_from_slice(&v.to_le_bytes());
}

/// Same synthetic layout as the sequencer tests: legacy 0x400 + EFI 0x200, PRE_OS (type 1,
/// entry 0x20) at logical 0x480, DEVINIT (type 4, entry 0x10) at logical 0x780, boot 0x100
/// at IMEM 0, code 0x100 at IMEM 0x100, data 0x80 at DMEM 0, args 0x4c -> 0x40 -> tables
/// 0x400 / scripts 0x500. Parsed source end: 0x1210.
fn rom() -> Vec<u8> {
    let mut b = std::vec![0u8; ROM_LEN];
    for (at, len, kind, last) in [(0, 0x400, 0, false), (0x400, 0x200, 3, true)] {
        b[at..at + 2].copy_from_slice(b"\x55\xaa");
        p16(&mut b, at + 0x18, 0x40);
        b[at + 0x40..at + 0x44].copy_from_slice(b"PCIR");
        p16(&mut b, at + 0x44, 0x10de);
        p16(&mut b, at + 0x46, 0x15f8);
        p16(&mut b, at + 0x4a, 0x16);
        p16(&mut b, at + 0x50, (len / 512) as u16);
        b[at + 0x54] = kind;
        b[at + 0x55] = if last { 0x80 } else { 0 };
    }
    let bit = 0x100;
    b[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
    b[bit + 8..bit + 11].copy_from_slice(&[12, 6, 2]);
    b[bit + 12..bit + 14].copy_from_slice(b"p\x02");
    p16(&mut b, bit + 14, 4);
    p16(&mut b, bit + 16, 0x180);
    b[bit + 18..bit + 20].copy_from_slice(b"I\x01");
    p16(&mut b, bit + 20, 0x1c);
    p16(&mut b, bit + 22, 0x1a0);
    p32(&mut b, 0x180, 0x400);
    p16(&mut b, 0x1b4, 0x1000);
    p16(&mut b, 0x1b6, 6);
    p16(&mut b, 0x1b8, 0x1008);
    p16(&mut b, 0x1ba, 8);
    b[0x600..0x604].copy_from_slice(&[1, 4, 6, 2]);
    for (entry, typ, logical, start, fill) in [
        (0x604usize, 1u8, 0x480u32, 0x20u32, 0x11u8),
        (0x60ausize, 4u8, 0x780u32, 0x10u32, 0x22u8),
    ] {
        b[entry] = typ;
        b[entry + 1] = 1;
        p32(&mut b, entry + 2, logical);
        let d = logical as usize + 0x200;
        p32(&mut b, d, 0x280);
        p32(&mut b, d + 8, start);
        p32(&mut b, d + 0xc, 0x4c);
        p32(&mut b, d + 0x1c, 0x100);
        p32(&mut b, d + 0x20, 0x100);
        p32(&mut b, d + 0x24, 0x200);
        p32(&mut b, d + 0x28, 0);
        p32(&mut b, d + 0x2c, 0x80);
        b[d + 0x30..d + 0x30 + 0x280].fill(fill);
        let data = d + 0x30 + 0x200;
        p32(&mut b, data + 0x54, 0x40);
        p32(&mut b, data + 0x48, 0x400);
        p32(&mut b, data + 0x50, 0x500);
    }
    b[0x1200..0x1206].copy_from_slice(b"TABLE1");
    b[0x1208..0x1210].copy_from_slice(b"SCRIPT12");
    // Bytes past the parsed extent that change between reads (as seen on a real P100).
    b[0x1f00..0x1f04].copy_from_slice(&[1, 2, 3, 4]);
    b
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pmu {
    Halted,
    Devinit,
    PreOs,
}

/// Register model of a P100 at power-on, with a PMU that "runs" DEVINIT by setting
/// MAILBOX0 bit 13, POST and CSTATUS after a configurable number of MAILBOX0 polls.
struct Model {
    regs: HashMap<u32, u32>,
    prom: Vec<u8>,
    /// Byte offset and replacement word for the second read of one PROM word.
    prom_flip: Option<(u32, u32)>,
    prom_reads: HashMap<u32, u32>,
    /// Register whose value alternates on every read.
    flicker: Option<u32>,
    flicker_count: u32,
    reads: Vec<u32>,
    writes: Vec<(u32, u32)>,
    notes: Vec<(u32, u32)>,
    waits: u32,
    dmem: HashMap<u32, u32>,
    dmem_ptr: u32,
    dmem_inc: bool,
    imem: HashMap<u32, (u32, bool)>,
    imem_ptr: u32,
    imem_secure: bool,
    pmu: Pmu,
    polls: u32,
    /// MAILBOX0 polls until DEVINIT completes; `None` never completes.
    done_after: Option<u32>,
    /// Values the DEVINIT "run" leaves (POST, CSTATUS, one FBPA amount).
    after_post: u32,
    after_cstatus: u32,
    after_amount15: u32,
}

impl Model {
    fn cold() -> Self {
        let mut regs = HashMap::new();
        for (register, value) in [
            (BOOT0, GP100_BOOT0),
            (POST, 0),
            (CSTATUS, 0),
            (ROM_SHADOW, 2),
            (FBP_COUNT, 0xbadf_3000),
        ] {
            regs.insert(register, value);
        }
        for (register, value) in POWER_ON {
            regs.insert(register, value);
        }
        Self {
            regs,
            prom: rom(),
            prom_flip: None,
            prom_reads: HashMap::new(),
            flicker: None,
            flicker_count: 0,
            reads: Vec::new(),
            writes: Vec::new(),
            notes: Vec::new(),
            waits: 0,
            dmem: HashMap::new(),
            dmem_ptr: 0,
            dmem_inc: false,
            imem: HashMap::new(),
            imem_ptr: 0,
            imem_secure: false,
            pmu: Pmu::Halted,
            polls: 0,
            done_after: Some(3),
            after_post: 2,
            after_cstatus: 0x209,
            after_amount15: 0x400,
        }
    }

    fn warm() -> Self {
        let mut m = Self::cold();
        m.regs.insert(POST, 2);
        m.regs.insert(CSTATUS, 0x209);
        m.regs.insert(pio::MAILBOX0, 0);
        m
    }

    fn noted(&self, code: u32) -> Option<u32> {
        self.notes
            .iter()
            .rev()
            .find(|(c, _)| *c == code)
            .map(|(_, v)| *v)
    }

    fn pmu_writes(&self) -> Vec<(u32, u32)> {
        self.writes
            .iter()
            .copied()
            .filter(|(r, _)| *r != ROM_SHADOW)
            .collect()
    }

    fn complete(&mut self) {
        let mb0 = self.regs[&pio::MAILBOX0];
        self.regs.insert(pio::MAILBOX0, mb0 | seq::DEVINIT_DONE);
        self.regs.insert(POST, self.after_post);
        self.regs.insert(CSTATUS, self.after_cstatus);
        for (register, value) in [
            (FBP_COUNT, 8),
            (FBP_DISABLE, 0),
            (LTC_COUNT, 2),
            (FBPA_PER_FBP, 2),
            (FBPA_DISABLE, 0),
        ] {
            self.regs.insert(register, value);
        }
        for fbp in 0..8 {
            self.regs.insert(LTC_MASK + 4 * fbp, 0);
        }
        for fbpa in 0..16u32 {
            let amount = if fbpa == 15 {
                self.after_amount15
            } else {
                0x400
            };
            self.regs.insert(FBPA_AMOUNT + 0x4000 * fbpa, amount);
        }
    }
}

impl Io for Model {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        assert!(
            !(0x009a_0000..0x009a_1000).contains(&register),
            "FBPA broadcast read {register:#x}"
        );
        self.reads.push(register);
        if (PROM_BASE..PROM_BASE + PROM_BYTES as u32).contains(&register) {
            let offset = register - PROM_BASE;
            let count = self.prom_reads.entry(offset).or_insert(0);
            *count += 1;
            if let Some((at, value)) = self.prom_flip {
                if at == offset && *count == 2 {
                    return Ok(value);
                }
            }
            let o = offset as usize;
            if o + 4 > self.prom.len() {
                return Ok(u32::MAX);
            }
            let mut word = [0u8; 4];
            word.copy_from_slice(&self.prom[o..o + 4]);
            let mut value = u32::from_le_bytes(word);
            // The tail bytes past the extent change on every read.
            if o == 0x1f00 {
                value = value.wrapping_add(*count);
            }
            return Ok(value);
        }
        if Some(register) == self.flicker {
            self.flicker_count += 1;
            return Ok(self.regs[&register] ^ (self.flicker_count & 1));
        }
        match register {
            pio::DMEMD => {
                let value = *self.dmem.get(&self.dmem_ptr).unwrap_or(&0);
                Ok(value)
            }
            pio::MAILBOX0 if self.pmu == Pmu::Devinit => {
                self.polls += 1;
                if self.done_after.is_some_and(|n| self.polls >= n)
                    && self.regs[&pio::MAILBOX0] & seq::DEVINIT_DONE == 0
                {
                    self.complete();
                }
                Ok(self.regs[&pio::MAILBOX0])
            }
            _ => Ok(*self.regs.get(&register).unwrap_or(&0xbadf_1200)),
        }
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.writes.push((register, value));
        match register {
            pio::IMEMC => {
                self.imem_ptr = value & 0xfffc;
                self.imem_secure = value & (1 << 28) != 0;
            }
            pio::IMEMD => {
                self.imem.insert(self.imem_ptr, (value, self.imem_secure));
                self.imem_ptr += 4;
            }
            pio::DMEMC => {
                self.dmem_ptr = value & 0xfffc;
                self.dmem_inc = value & (1 << 24) != 0;
            }
            pio::DMEMD => {
                self.dmem.insert(self.dmem_ptr, value);
                if self.dmem_inc {
                    self.dmem_ptr += 4;
                }
            }
            pio::CPUCTL if value == 2 => {
                self.pmu = if self.pmu == Pmu::Halted && self.regs[&pio::MAILBOX0] == 0x5000 {
                    Pmu::Devinit
                } else {
                    Pmu::PreOs
                };
            }
            _ => {}
        }
        if register != pio::IMEMD && register != pio::DMEMD {
            self.regs.insert(register, value);
        }
        Ok(())
    }

    fn wait_one_ms(&mut self) {
        self.waits += 1;
    }

    fn reset_pmu(&mut self) -> Result<(), i32> {
        self.writes.push((RESET, 0));
        self.dmem.clear();
        self.imem.clear();
        if self.pmu == Pmu::Devinit {
            self.pmu = Pmu::Halted;
        }
        Ok(())
    }

    fn note(&mut self, code: u32, value: u32) {
        self.notes.push((code, value));
    }
}

#[derive(Default)]
struct FakeLatch {
    attempted: Option<bool>,
    deny: bool,
    claims: u32,
    finished: Option<bool>,
}

impl Latch for FakeLatch {
    fn attempted(&self) -> Option<bool> {
        if self.claims > 0 {
            return Some(self.finished.unwrap_or(false));
        }
        self.attempted
    }
    fn claim(&mut self) -> bool {
        if self.deny || self.claims > 0 {
            return false;
        }
        self.claims += 1;
        true
    }
    fn finish(&mut self, ok: bool) {
        self.finished = Some(ok);
    }
}

fn run(m: &mut Model, latch: &mut FakeLatch) -> Result<Outcome, Refusal> {
    let mut buffer = std::vec![0u8; ROM_LEN];
    post_if_cold(m, Some(&mut buffer), latch)
}

fn assert_refused_without_writes(m: &mut Model, code: u32) -> Refusal {
    let mut latch = FakeLatch::default();
    let refusal = run(m, &mut latch).unwrap_err();
    assert_eq!(refusal.code(), code, "{refusal:x?}");
    assert!(!refusal.wrote_pmu);
    assert!(m.writes.is_empty(), "writes: {:x?}", m.writes);
    assert_eq!(latch.claims, 0);
    assert_eq!(m.noted(note::OUTCOME), Some(0x8000_0000 | code));
    refusal
}

#[test]
fn warm_card_is_left_alone_after_six_reads() {
    let mut m = Model::warm();
    let mut latch = FakeLatch::default();
    assert_eq!(run(&mut m, &mut latch), Ok(Outcome::Warm));
    assert!(m.writes.is_empty());
    assert_eq!(m.reads, [BOOT0, BOOT0, POST, POST, CSTATUS, CSTATUS]);
    assert_eq!(m.noted(note::CLASS), Some(1));
    assert_eq!(m.noted(note::OUTCOME), Some(1));
    assert_eq!(latch.claims, 0);
}

#[test]
fn cold_card_is_posted_in_nouveau_order() {
    let mut m = Model::cold();
    let mut latch = FakeLatch::default();
    assert_eq!(
        run(&mut m, &mut latch),
        Ok(Outcome::Posted {
            waited_ms: 2,
            cstatus: 0x209
        })
    );
    assert_eq!(latch.finished, Some(true));
    // ROM shadow bit already clear: the first write of the whole run is the PMU reset.
    let w = m.writes.clone();
    assert_eq!(w[0], (RESET, 0));
    // DEVINIT boot: IMEMC non-secure at 0, IMEMT 0, 64 words.
    assert_eq!(w[1], (pio::IMEMC, 0x0100_0000));
    assert_eq!(w[2], (pio::IMEMT, 0));
    assert_eq!(w[3], (pio::IMEMD, 0x2222_2222));
    assert_eq!(w[3 + 64], (pio::IMEMC, 0x1100_0100));
    assert_eq!(w[3 + 65], (pio::IMEMT, 1));
    // Then the data image, DMEMC 0x01000000 | 0.
    let data = 3 + 66 + 64;
    assert_eq!(w[data], (pio::DMEMC, 0x0100_0000));
    // pmu_args: bare DMEMC = args + 8, then p + 8; upload tables; same for scripts.
    let args = data + 1 + 32;
    assert_eq!(
        w[args..args + 6],
        [
            (pio::DMEMC, 0x54),
            (pio::DMEMC, 0x48),
            (pio::DMEMC, 0x0100_0400),
            (pio::DMEMD, u32::from_le_bytes(*b"TABL")),
            (pio::DMEMD, u32::from_le_bytes([b'E', b'1', 0, 0])),
            (pio::DMEMC, 0x54),
        ]
    );
    assert_eq!(
        w[args + 6..args + 14],
        [
            (pio::DMEMC, 0x50),
            (pio::DMEMC, 0x0100_0500),
            (pio::DMEMD, u32::from_le_bytes(*b"SCRI")),
            (pio::DMEMD, u32::from_le_bytes(*b"PT12")),
            (pio::MAILBOX0, 0x5000),
            (pio::BOOTVEC, 0x10),
            (pio::DMACTL, 0),
            (pio::CPUCTL, 2),
        ]
    );
    // PRE_OS: reset, boot, code, data, exec; nothing after its CPUCTL = 2.
    assert_eq!(w[args + 14], (RESET, 0));
    let tail = &w[w.len() - 3..];
    assert_eq!(
        tail,
        [(pio::BOOTVEC, 0x20), (pio::DMACTL, 0), (pio::CPUCTL, 2)]
    );
    assert_eq!(w.iter().filter(|x| x.0 == RESET).count(), 2);
    assert_eq!(
        w.iter().filter(|x| **x == (pio::MAILBOX0, 0x5000)).count(),
        1
    );
    assert_eq!(m.pmu, Pmu::PreOs);
    // Notes.
    assert_eq!(m.notes[0], (note::POST_BEFORE, 0));
    assert!(m.notes.contains(&(note::CLASS, 2)));
    assert_eq!(m.noted(note::ROM_BYTES), Some(0x1210));
    assert_eq!(m.noted(note::PHASE), Some(Phase::Complete as u32));
    assert_eq!(m.noted(note::WAIT_MS), Some(2));
    assert_eq!(m.noted(note::MAILBOX0_AFTER), Some(0x7000));
    assert_eq!(m.noted(note::POST_AFTER), Some(2));
    assert_eq!(m.noted(note::CSTATUS_AFTER), Some(0x209));
    assert_eq!(m.noted(note::FBPA_MIB), Some(16 * 1024));
    assert_eq!(m.noted(note::OUTCOME), Some(0));
    assert_eq!(m.noted(note::REASON), None);
    // DEVINIT tables landed where pmu_args pointed (the model keeps DMEM until PRE_OS reset).
    assert_eq!(m.waits, 2);
}

#[test]
fn every_access_is_on_the_allowlists() {
    let mut m = Model::cold();
    m.regs.insert(ROM_SHADOW, 3);
    let mut latch = FakeLatch::default();
    run(&mut m, &mut latch).unwrap();
    for &(register, _) in &m.writes {
        assert!(
            register == RESET || write_allowed(register) || pio::write_allowed(register),
            "write {register:#x}"
        );
    }
    for &register in &m.reads {
        assert!(
            read_allowed(register) || pio::read_allowed(register),
            "read {register:#x}"
        );
    }
}

#[test]
fn rom_shadow_bit_is_cleared_for_the_prom_reads_and_restored() {
    let mut m = Model::cold();
    m.regs.insert(ROM_SHADOW, 3);
    let mut latch = FakeLatch::default();
    run(&mut m, &mut latch).unwrap();
    assert_eq!(m.writes[0], (ROM_SHADOW, 2));
    assert_eq!(m.writes[1], (ROM_SHADOW, 3));
    assert_eq!(m.writes[2], (RESET, 0));
    // All PROM reads happened between the two shadow writes.
    assert_eq!(m.noted(note::ROM_SHADOW_BEFORE), Some(3));
}

#[test]
fn rom_shadow_is_restored_when_the_prom_is_refused() {
    let mut m = Model::cold();
    m.regs.insert(ROM_SHADOW, 3);
    m.prom[0x46] = 0x87; // legacy PCIR device no longer 0x15f8
    let mut latch = FakeLatch::default();
    let refusal = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(refusal.code(), reason::PARSE);
    assert_eq!(m.writes, [(ROM_SHADOW, 2), (ROM_SHADOW, 3)]);
    assert_eq!(latch.claims, 0);
}

#[test]
fn mixed_states_are_refused_before_any_write() {
    let mut m = Model::cold();
    m.regs.insert(POST, 2);
    assert_refused_without_writes(&mut m, reason::MIXED);
    let mut m = Model::cold();
    m.regs.insert(CSTATUS, 0x209);
    let r = assert_refused_without_writes(&mut m, reason::MIXED);
    assert_eq!(r.reason, why(reason::MIXED, 0x209));
    assert_eq!(m.noted(note::CLASS), Some(3));
}

#[test]
fn a_pmu_we_already_started_is_not_power_on() {
    let mut m = Model::cold();
    m.regs.insert(pio::MAILBOX0, 0x7000);
    let r = assert_refused_without_writes(&mut m, reason::NOT_POWER_ON);
    assert_eq!(r.reason, why(reason::NOT_POWER_ON, pio::MAILBOX0));
    let mut m = Model::cold();
    m.regs.insert(pio::BOOTVEC, 0x10);
    assert_refused_without_writes(&mut m, reason::NOT_POWER_ON);
    let mut m = Model::cold();
    m.regs.insert(PCI_ID, 0x1b80_10de);
    let r = assert_refused_without_writes(&mut m, reason::NOT_POWER_ON);
    assert_eq!(r.reason, why(reason::NOT_POWER_ON, PCI_ID));
}

#[test]
fn unstable_sentinel_and_identity_are_refused() {
    let mut m = Model::cold();
    m.flicker = Some(pio::CPUCTL);
    let r = assert_refused_without_writes(&mut m, reason::UNSTABLE);
    assert_eq!(r.reason, why(reason::UNSTABLE, pio::CPUCTL));
    let mut m = Model::cold();
    m.regs.insert(CSTATUS, 0xbadf_3000);
    assert_refused_without_writes(&mut m, reason::SENTINEL);
    let mut m = Model::cold();
    m.regs.insert(BOOT0, 0x1340_00a1);
    assert_refused_without_writes(&mut m, reason::BOOT0);
}

#[test]
fn prom_mismatch_inside_the_extent_is_refused() {
    let mut m = Model::cold();
    m.prom_flip = Some((0x980, 0xdead_beef));
    let r = assert_refused_without_writes(&mut m, reason::PROM_MISMATCH);
    assert_eq!(r.reason, why(reason::PROM_MISMATCH, 0x980));
}

#[test]
fn hwcfg_bounds_are_enforced_before_any_write() {
    let mut m = Model::cold();
    // Tables destination beyond the 40 KiB DMEM of HWCFG 0x400d40c0.
    let data = 0x980 + 0x30 + 0x200;
    p32(&mut m.prom, data + 0x48, 0xa000);
    let r = assert_refused_without_writes(&mut m, reason::PLAN);
    assert_eq!(r.reason, why(reason::PLAN, PlanError::OutsideDmem.code()));
}

#[test]
fn missing_buffer_refuses_a_cold_card() {
    let mut m = Model::cold();
    let mut latch = FakeLatch::default();
    let r = post_if_cold(&mut m, None, &mut latch).unwrap_err();
    assert_eq!(r.code(), reason::NO_BUFFER);
    assert!(m.writes.is_empty());
}

#[test]
fn latch_blocks_a_second_attempt() {
    // An earlier failed attempt: refuse even a card that reads warm now.
    let mut m = Model::warm();
    let mut latch = FakeLatch {
        attempted: Some(false),
        ..FakeLatch::default()
    };
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!((r.class, r.reason), (Class::Spent, why(reason::SPENT, 1)));
    assert!(m.writes.is_empty());
    // An earlier success but the card reads cold again.
    let mut m = Model::cold();
    let mut latch = FakeLatch {
        attempted: Some(true),
        ..FakeLatch::default()
    };
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.reason, why(reason::SPENT, 2));
    assert!(m.writes.is_empty());
    // Claim lost: PROM was read, PMU untouched.
    let mut m = Model::cold();
    let mut latch = FakeLatch {
        deny: true,
        ..FakeLatch::default()
    };
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.reason, why(reason::SPENT, 3));
    assert!(m.writes.is_empty());
    assert_eq!(m.noted(note::CLASS), Some(4));
}

#[test]
fn success_then_reopen_is_warm() {
    let mut m = Model::cold();
    let mut latch = FakeLatch::default();
    run(&mut m, &mut latch).unwrap();
    m.writes.clear();
    assert_eq!(run(&mut m, &mut latch), Ok(Outcome::Warm));
    assert!(m.writes.is_empty());
}

#[test]
fn timeout_does_not_reset_or_retry() {
    let mut m = Model::cold();
    m.done_after = None;
    let mut latch = FakeLatch::default();
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.code(), reason::TIMEOUT);
    assert!(r.wrote_pmu);
    assert_eq!(latch.finished, Some(false));
    assert_eq!(m.noted(note::WAIT_MS), Some(u32::MAX));
    assert_eq!(m.noted(note::PHASE), Some(Phase::DevinitWait as u32));
    assert_eq!(m.waits, 2000);
    let pmu = m.pmu_writes();
    assert_eq!(pmu.iter().filter(|x| x.0 == RESET).count(), 1);
    assert_eq!(*pmu.last().unwrap(), (pio::CPUCTL, 2));
    // A second open refuses without touching anything.
    m.writes.clear();
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.class, Class::Spent);
    assert!(m.writes.is_empty());
}

#[test]
fn post_check_requires_cstatus_and_fbpa_agreement() {
    let mut m = Model::cold();
    m.after_cstatus = 0;
    let mut latch = FakeLatch::default();
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.code(), reason::CSTATUS);
    assert_eq!(latch.finished, Some(false));
    assert_eq!(m.noted(note::CSTATUS_AFTER), Some(0));

    let mut m = Model::cold();
    m.after_amount15 = 0x200;
    let mut latch = FakeLatch::default();
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.reason, why(reason::CAPACITY, 15 * 0x400 + 0x200));

    let mut m = Model::cold();
    m.after_post = 0;
    let mut latch = FakeLatch::default();
    let r = run(&mut m, &mut latch).unwrap_err();
    assert_eq!(r.code(), reason::POST_CLEAR);
}

#[test]
fn allowlists_exclude_the_fbpa_broadcast_window() {
    for register in [0x009a_0000, 0x009a_02f0, 0x009a_065c, 0x009a_0ffc] {
        assert!(!read_allowed(register));
        assert!(!pio::read_allowed(register));
    }
    assert!(read_allowed(0x0093_c20c));
    assert!(!read_allowed(0x0094_020c));
    assert!(!read_allowed(0x0090_0210));
}
