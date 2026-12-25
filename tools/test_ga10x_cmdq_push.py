#!/usr/bin/env python3
"""Exercise the kernel command queue push with a simulated ring and clock."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from test_ga10x_firmware_request import extract_item


FIXTURE = r'''
#![allow(dead_code)]
use std::cell::{Cell, RefCell};

const GSP: u32 = 0x11_0000;
const GSP_PAGE: u64 = 0x1000;
const EIO: i32 = -5;
const E2BIG: i32 = -7;
const ENODEV: i32 = -19;
const EINVAL: i32 = -22;
const EOPNOTSUPP: i32 = -95;
const ETIMEDOUT: i32 = -110;
#[derive(Clone, Copy)]
enum Abi { R580 }
const RPC_ABI: Abi = Abi::R580;

mod le {
    @LE_GET@
}

mod fw {
    use super::{Abi, GSP_PAGE};
    pub enum Error { Unsupported, NotFound, BadLayout, Truncated }
    pub type Result<T> = core::result::Result<T, Error>;
    const MSGQ_TX_HEADER_BYTES: u64 = 0x20;
    const ELEMENT_HEADER_BYTES: usize = 0x30;
    const RPC_HEADER_BYTES: usize = 0x20;
    pub const MAX_ELEMENT_BYTES: usize = 16 * GSP_PAGE as usize;
    @HELPERS@
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    @QUEUES@
    @IMPL_QUEUES@

    pub fn max_rpc_payload(_: Abi) -> usize {
        MAX_ELEMENT_BYTES - ELEMENT_HEADER_BYTES - RPC_HEADER_BYTES
    }

    pub fn frame_element_abi(buf: &mut [u8], function: u32, payload: &[u8],
                             rpc_seq: u32, elem_seq: u32, _: Abi) -> Result<usize> {
        buf.fill(0);
        let start = ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES;
        buf[start..start + payload.len()].copy_from_slice(payload);
        frame_element(buf, function, payload.len(), rpc_seq, elem_seq)
    }
}

@FW_ERRNO@
thread_local! { static CLOCK: Cell<u64> = const { Cell::new(0) }; }
fn now_ns() -> u64 {
    CLOCK.with(|clock| {
        clock.set(clock.get() + 400_000_000);
        clock.get()
    })
}
fn sleep_us(_: u32) {}

struct G {
    elem: *mut u8,
    cmdq_seq: u32,
    queues: fw::Queues,
    shm: RefCell<Vec<u8>>,
    fail_entry_write: bool,
    fail_wptr_write: bool,
    doorbells: Cell<u32>,
}

impl G {
    fn new() -> Self {
        let queues = fw::Queues::new(5 * GSP_PAGE);
        Self {
            elem: Vec::leak(vec![0; fw::MAX_ELEMENT_BYTES]).as_mut_ptr(),
            cmdq_seq: 7,
            shm: RefCell::new(vec![0; queues.total_bytes() as usize]),
            queues,
            fail_entry_write: false,
            fail_wptr_write: false,
            doorbells: Cell::new(0),
        }
    }

    fn lost(&self) -> bool { false }

    fn shm_rd32(&self, off: u64) -> u32 {
        let off = off as usize;
        u32::from_le_bytes(self.shm.borrow()[off..off + 4].try_into().unwrap())
    }

    fn shm_wr32(&self, off: u64, value: u32) -> Result<(), i32> {
        if self.fail_wptr_write && off == self.queues.cmdq_write_ptr() {
            return Err(EIO);
        }
        let off = off as usize;
        self.shm.borrow_mut()[off..off + 4].copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn shm_write(&mut self, off: u64, src: &[u8]) -> Result<(), i32> {
        if self.fail_entry_write { return Err(EIO); }
        let off = off as usize;
        self.shm.get_mut()[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn wr(&self, addr: u32, _: u32) {
        assert_eq!(addr, GSP + 0xc00);
        self.doorbells.set(self.doorbells.get() + 1);
    }

    fn assert_publication(&self, head: u32, rings: u32) {
        assert_eq!(self.shm_rd32(self.queues.cmdq_write_ptr()), head);
        assert_eq!(self.doorbells.get(), rings);
    }

    @PUSH@
}

#[test]
fn timeout_on_full_queue_keeps_cmdq_seq() {
    let mut g = G::new();
    g.shm_wr32(g.queues.cmdq_read_ptr(), 1).unwrap();
    assert_eq!(g.push(1, &[], 0), Err(ETIMEDOUT));
    g.assert_publication(0, 0);
    assert_eq!(g.cmdq_seq, 7);
}

#[test]
fn no_wait_on_full_queue_returns_at_once() {
    let mut g = G::new();
    g.shm_wr32(g.queues.cmdq_read_ptr(), 1).unwrap();
    let start = now_ns();
    assert_eq!(g.push_with(1, &[], 0, true), Err(ETIMEDOUT));
    // two clock reads: the one that sets the deadline and this one, none from a wait
    assert_eq!(now_ns() - start, 800_000_000);
    g.assert_publication(0, 0);
    assert_eq!(g.cmdq_seq, 7);
}

#[test]
fn no_wait_with_room_publishes() {
    let mut g = G::new();
    g.push_with(1, &[], 0, true).unwrap();
    g.assert_publication(1, 1);
    assert_eq!(g.cmdq_seq, 8);
}

#[test]
fn bad_write_ptr_keeps_cmdq_seq() {
    let mut g = G::new();
    g.shm_wr32(g.queues.cmdq_write_ptr(), g.queues.count).unwrap();
    assert_eq!(g.push(1, &[], 0), Err(EIO));
    g.assert_publication(g.queues.count, 0);
    assert_eq!(g.cmdq_seq, 7);
}

#[test]
fn entry_write_error_keeps_cmdq_seq() {
    let mut g = G::new();
    g.fail_entry_write = true;
    assert_eq!(g.push(1, &[], 0), Err(EIO));
    g.assert_publication(0, 0);
    assert_eq!(g.cmdq_seq, 7);
}

#[test]
fn write_ptr_publish_error_keeps_cmdq_seq() {
    let mut g = G::new();
    g.fail_wptr_write = true;
    assert_eq!(g.push(1, &[], 0), Err(EIO));
    g.assert_publication(0, 0);
    assert_eq!(g.cmdq_seq, 7);
}

#[test]
fn next_published_element_after_failure_has_no_gap() {
    let mut g = G::new();
    g.shm_wr32(g.queues.cmdq_read_ptr(), 1).unwrap();
    assert_eq!(g.push(1, &[], 0), Err(ETIMEDOUT));
    g.assert_publication(0, 0);
    g.shm_wr32(g.queues.cmdq_read_ptr(), 0).unwrap();
    g.push(2, &[], 1).unwrap();
    g.assert_publication(1, 1);
    assert_eq!(g.shm_rd32(g.queues.cmdq_entry(0) + 36), 7);
    assert_eq!(g.cmdq_seq, 8);
}

#[test]
fn success_advances_once_and_wraps() {
    let mut g = G::new();
    g.cmdq_seq = u32::MAX;
    g.push(1, &[], 0).unwrap();
    g.assert_publication(1, 1);
    assert_eq!(g.shm_rd32(g.queues.cmdq_entry(0) + 36), u32::MAX);
    assert_eq!(g.cmdq_seq, 0);
}

#[test]
fn wrapped_two_page_element_advances_once() {
    let mut g = G::new();
    g.shm_wr32(g.queues.cmdq_write_ptr(), 3).unwrap();
    g.shm_wr32(g.queues.cmdq_read_ptr(), 3).unwrap();
    g.push(1, &[0xab; 0x1000], 0).unwrap();
    g.assert_publication(1, 1);
    assert_eq!(g.shm_rd32(g.queues.cmdq_entry(3) + 36), 7);
    assert_eq!(g.shm_rd32(g.queues.cmdq_entry(0)), 0xabababab);
    assert_eq!(g.cmdq_seq, 8);
}

#[test]
fn oversize_payload_keeps_cmdq_seq() {
    let mut g = G::new();
    let payload = vec![0; fw::max_rpc_payload(RPC_ABI) + 1];
    assert_eq!(g.push(1, &payload, 0), Err(E2BIG));
    g.assert_publication(0, 0);
    assert_eq!(g.cmdq_seq, 7);
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("core", type=Path)
    parser.add_argument("--rustc", default="rustc")
    parser.add_argument("--emit-only", type=Path)
    args = parser.parse_args()
    kernel = args.kernel.read_text(encoding="utf-8")
    core = args.core.read_text(encoding="utf-8")
    helpers = [extract_item(core, rf"^pub fn {name}\(")
               for name in ("rd32", "rd64", "wr8", "wr32", "wr64", "frame_element")]
    helpers.append(extract_item(core, r"^pub const fn align_up\("))
    harness = FIXTURE
    for marker, item in {
        "@HELPERS@": "\n".join(helpers),
        "@LE_GET@": extract_item(args.core.parent.parent.joinpath("le.rs").read_text(encoding="utf-8"),
                                 r"^pub\(crate\) mod get\b"),
        "@QUEUES@": extract_item(core, r"^pub struct Queues\b"),
        "@IMPL_QUEUES@": extract_item(core, r"^impl Queues\b"),
        "@FW_ERRNO@": extract_item(kernel, r"^fn fw_errno\("),
        "@PUSH@": "\n".join(extract_item(kernel, rf"^[ \t]*fn {name}\(") for name in ("push", "push_with")),
    }.items():
        harness = harness.replace(marker, item)
    if args.emit_only:
        args.emit_only.write_text(harness, encoding="utf-8")
        return
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "cmdq_push.rs"
        binary = Path(directory) / "cmdq_push_tests"
        source.write_text(harness, encoding="utf-8")
        subprocess.run([args.rustc, "--edition=2021", "--test", "-Dwarnings",
                        str(source), "-o", str(binary)], check=True, timeout=60)
        subprocess.run([str(binary)], check=True, timeout=10)


if __name__ == "__main__":
    main()
