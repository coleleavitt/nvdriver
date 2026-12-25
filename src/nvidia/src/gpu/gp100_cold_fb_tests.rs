extern crate std;

use super::*;
use std::collections::BTreeMap;
use std::vec::Vec;

/// A P100 right after our cold POST, as NVIDIA's host found card 0a after its own DEVINIT.
struct Card {
    regs: BTreeMap<u32, u32>,
    reads: Vec<u32>,
    writes: Vec<(u32, u32)>,
    notes: Vec<(u32, u32)>,
    fail_read: Option<u32>,
}

impl Card {
    fn cold() -> Self {
        let mut regs = BTreeMap::new();
        regs.insert(BOOT0, GP100_BOOT0);
        regs.insert(PCI_ID, P100_PCI_ID);
        for n in 0..FBPAS {
            let base = FBPA_BASE + FBPA_STRIDE * n;
            regs.insert(base + W584, 0x1500_4000);
            regs.insert(base + W450, 0x806);
            regs.insert(base + W474, 0);
            regs.insert(base + W388, 0);
            regs.insert(base + W160, 0x13);
        }
        Self {
            regs,
            reads: Vec::new(),
            writes: Vec::new(),
            notes: Vec::new(),
            fail_read: None,
        }
    }

    fn set_all(&mut self, word: u32, value: u32) {
        for n in 0..FBPAS {
            self.regs.insert(FBPA_BASE + FBPA_STRIDE * n + word, value);
        }
    }

    fn note(&self, code: u32) -> Option<u32> {
        self.notes
            .iter()
            .rev()
            .find(|(c, _)| *c == code)
            .map(|(_, v)| *v)
    }
}

impl FbIo for Card {
    fn read32(&mut self, register: u32) -> Result<u32, i32> {
        assert!(
            !(FBPA_BROADCAST..FBPA_BROADCAST + 0x1000).contains(&register),
            "broadcast read {register:#x}"
        );
        if Some(register) == self.fail_read {
            return Err(-5);
        }
        self.reads.push(register);
        Ok(*self.regs.get(&register).unwrap_or(&0xbadf_5040))
    }

    fn write32(&mut self, register: u32, value: u32) -> Result<(), i32> {
        self.writes.push((register, value));
        if (FBPA_BROADCAST..FBPA_BROADCAST + 0x4000).contains(&register) {
            for n in 0..FBPAS {
                self.regs.insert(
                    FBPA_BASE + FBPA_STRIDE * n + register - FBPA_BROADCAST,
                    value,
                );
            }
        } else {
            self.regs.insert(register, value);
        }
        Ok(())
    }

    fn note(&mut self, code: u32, value: u32) {
        self.notes.push((code, value));
    }
}

#[test]
fn zero_touches_nothing() {
    let mut card = Card::cold();
    assert_eq!(apply(&mut card, 0), Ok(0));
    assert!(card.reads.is_empty() && card.writes.is_empty() && card.notes.is_empty());
}

#[test]
fn all_groups_write_nvidias_values_in_its_order() {
    let mut card = Card::cold();
    assert_eq!(apply(&mut card, 7), Ok(7));
    let expected = [
        (0x9a_0388, 0x8100_0100),
        (0x9a_0388, 0x8000_0000),
        (0x9a_0478, 0x0006_0006),
        (0x9a_047c, 0x0006_0006),
        (0x9a_0480, 0),
        (0x9a_0484, 0),
        (0x9a_0488, 0),
        (0x9a_048c, 0),
        (0x9a_0474, 3),
        (0x9a_0450, 0x800),
        (0x9a_0584, 0x0400_4000),
        (0x10_ecc0, 0xffff_ffff),
    ];
    assert_eq!(card.writes, expected);
    assert_eq!(card.note(note::RESULT), Some(7));
    assert_eq!(card.note(note::BEFORE_584), Some(0x1500_4000));
    assert_eq!(card.note(note::BEFORE_450_474), Some(0x0806_0000));
    assert_eq!(card.note(note::BEFORE_160), Some(0x13));
    assert_eq!(card.note(note::AFTER_584), Some(0x0400_4000));
    assert_eq!(card.note(note::AFTER_450_474), Some(0x0800_0003));
}

#[test]
fn ram_group_alone_is_nouveaus_tail() {
    let mut card = Card::cold();
    assert_eq!(apply(&mut card, GROUP_RAM), Ok(GROUP_RAM));
    assert_eq!(
        card.writes,
        [(0x9a_0584, 0x0400_4000), (0x10_ecc0, 0xffff_ffff)]
    );
}

#[test]
fn warm_values_are_accepted_and_rewritten_unchanged() {
    let mut card = Card::cold();
    card.set_all(W584, 0x0400_4000);
    card.set_all(W450, 0x800);
    card.set_all(W474, 3);
    card.set_all(W388, 0x8000_0000);
    assert_eq!(apply(&mut card, GROUP_450 | GROUP_RAM), Ok(3));
    assert_eq!(card.writes[0], (0x9a_0450, 0x800));
    assert_eq!(card.writes[1], (0x9a_0584, 0x0400_4000));
}

#[test]
fn read_only_writes_nothing_and_notes_the_words() {
    let mut card = Card::cold();
    assert_eq!(apply(&mut card, READ_ONLY | 7), Ok(READ_ONLY));
    assert!(card.writes.is_empty());
    assert_eq!(card.note(note::RESULT), Some(READ_ONLY));
    assert_eq!(card.note(note::BEFORE_388), Some(0));
    // 4 words x 16 FBPAs, 0x160 once, BOOT0 and the PCI identity.
    assert_eq!(card.reads.len(), 4 * 16 + 1 + 2);
}

#[test]
fn unknown_bits_refuse_before_any_read() {
    let mut card = Card::cold();
    let refusal = apply(&mut card, 8).unwrap_err();
    assert_eq!(refusal.code, refusal::UNKNOWN_BITS);
    assert!(card.reads.is_empty() && card.writes.is_empty());
    assert_eq!(card.note(note::RESULT), Some(0x1001));
}

#[test]
fn other_board_refuses() {
    let mut card = Card::cold();
    card.regs.insert(PCI_ID, 0x15f7_10de);
    let refusal = apply(&mut card, 7).unwrap_err();
    assert_eq!((refusal.code, refusal.register), (refusal::BOARD, PCI_ID));
    assert!(card.writes.is_empty());
    let mut card = Card::cold();
    card.regs.insert(BOOT0, 0x1400_00a1);
    assert_eq!(apply(&mut card, 7).unwrap_err().code, refusal::BOARD);
}

#[test]
fn unexpected_value_in_a_selected_group_refuses_with_no_write() {
    let mut card = Card::cold();
    card.set_all(W584, 0x1500_4001);
    let refusal = apply(&mut card, 7).unwrap_err();
    assert_eq!(refusal.code, refusal::UNEXPECTED);
    assert_eq!(refusal.register, FBPA_BASE + W584);
    assert_eq!(refusal.value, 0x1500_4001);
    assert!(card.writes.is_empty());
    assert_eq!(card.note(note::DETAIL), Some(FBPA_BASE + W584));
    // A group that is not selected does not check its word.
    let mut card = Card::cold();
    card.set_all(W584, 0x1500_4001);
    assert_eq!(apply(&mut card, GROUP_450), Ok(GROUP_450));
}

#[test]
fn a_sentinel_refuses() {
    let mut card = Card::cold();
    card.set_all(W450, 0xbadf_5040);
    assert_eq!(
        apply(&mut card, GROUP_450).unwrap_err().code,
        refusal::UNEXPECTED
    );
    assert!(card.writes.is_empty());
}

#[test]
fn fbpas_that_disagree_refuse() {
    let mut card = Card::cold();
    card.regs.insert(FBPA_BASE + FBPA_STRIDE * 9 + W450, 0x800);
    let refusal = apply(&mut card, GROUP_RAM).unwrap_err();
    assert_eq!(refusal.code, refusal::SPREAD);
    assert_eq!(refusal.register, FBPA_BASE + FBPA_STRIDE * 9 + W450);
    assert!(card.writes.is_empty());
}

#[test]
fn a_failed_read_refuses() {
    let mut card = Card::cold();
    card.fail_read = Some(FBPA_BASE + W388);
    let refusal = apply(&mut card, 7).unwrap_err();
    assert_eq!(
        (refusal.code, refusal.value),
        (refusal::ACCESS, -5i32 as u32)
    );
    assert!(card.writes.is_empty());
}

#[test]
fn expected_sets_match_the_traces() {
    assert!(expected(W584, 0x1500_4000) && expected(W584, 0x0400_4000));
    assert!(expected(W450, 0x806) && expected(W450, 0x800));
    assert!(expected(W388, 0) && expected(W388, 0x8000_0000));
    assert!(expected(W474, 0) && expected(W474, 3));
    assert!(!expected(W160, 0x13));
    assert!(!expected(W474, 1));
}

#[test]
fn plan_never_exceeds_its_capacity_or_leaves_the_fbpa_window() {
    let plan = plan(7, 0x806, 0, 0x1500_4000);
    assert_eq!(plan.as_slice().len(), heapless_plan::MAX);
    for write in plan.as_slice() {
        assert!(
            (FBPA_BROADCAST..FBPA_BROADCAST + 0x1000).contains(&write.register)
                || write.register == R10ECC0
        );
        // No clock-area (0x137000) or voltage (0x20340..0x2034c) register.
        assert!(!(0x13_0000..0x14_0000).contains(&write.register));
        assert!(!(0x2_0340..0x2_0350).contains(&write.register));
    }
}
