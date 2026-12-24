//! Copies between video memory and the system memory that keeps it during a sleep, on the scrubber's channel.
use super::*;
use core::ffi::c_void;

unsafe extern "C" {
    fn nv_rs_sleep_buffer_alloc(pci: *mut c_void, bytes: u64, out: *mut *mut c_void) -> i32;
    fn nv_rs_sleep_buffer_free(handle: *mut c_void);
    fn nv_rs_sleep_buffer_chunk(handle: *const c_void, index: usize, dma: *mut u64) -> u64;
    fn nv_rs_sleep_buffer_sync(handle: *mut c_void, for_cpu: bool);
    fn nv_rs_sleep_buffer_fill(handle: *mut c_void, seed: u64);
    fn nv_rs_sleep_buffer_mismatches(handle: *const c_void, seed: u64) -> u64;
}

/// System memory for one range of video memory.
pub(crate) struct SleepBuffer {
    handle: *mut c_void,
    bytes: u64,
}

impl SleepBuffer {
    pub(crate) fn new(pci: *mut c_void, bytes: u64) -> Result<Self, i32> {
        let mut handle = core::ptr::null_mut();
        // SAFETY: `pci` is the live adapter handle of the GPU.
        match unsafe { nv_rs_sleep_buffer_alloc(pci, bytes, &mut handle) } {
            0 => Ok(Self { handle, bytes }),
            e => Err(e),
        }
    }

    /// Gives up the memory for good: a copy that did not end may still write it.
    fn leak(self) {
        core::mem::forget(self);
    }
}

impl Drop for SleepBuffer {
    fn drop(&mut self) {
        // SAFETY: `handle` came from `nv_rs_sleep_buffer_alloc` and is freed once.
        unsafe { nv_rs_sleep_buffer_free(self.handle) };
    }
}

/// Copies the whole of `buffer` from (`save`) or to the video memory at `vram`, and waits for the end. On an error
/// copies may still be under way.
#[inline(never)]
pub(crate) fn copy(g: &mut Ga10xGpu, vram: u64, buffer: &SleepBuffer, save: bool) -> Result<(), i32> {
    if !is_active(g) {
        return Err(EINVAL);
    }
    // SAFETY: a live buffer; no copy uses it yet.
    unsafe { nv_rs_sleep_buffer_sync(buffer.handle, false) };
    let (mut done, mut index) = (0u64, 0usize);
    while done < buffer.bytes {
        let mut dma = 0u64;
        // SAFETY: as above
        let chunk = unsafe { nv_rs_sleep_buffer_chunk(buffer.handle, index, &mut dma) };
        let chunk = chunk.min(buffer.bytes - done);
        if chunk == 0 {
            return Err(EINVAL);
        }
        drain_for(g, 1)?;
        let seq = g.scrub.last_submit.wrapping_add(1).max(1);
        // SAFETY: `&mut Ga10xGpu` under the RM API lock serializes `SCRUB_PB_WORDS`.
        let words = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS) };
        let push = ce::encode_vram_sysmem_copy_push(vram + done, dma, save, chunk, SCRUB_SEM_VA, seq, words);
        let (dwords, covered) = push.ok_or(EINVAL)?;
        if covered != chunk {
            return Err(EINVAL);
        }
        submit_push(g, dwords, seq)?;
        done += chunk;
        index += 1;
    }
    wait_seq(g, g.scrub.last_submit, SCRUB_TIMEOUT_US)?;
    // SAFETY: the copies have ended.
    unsafe { nv_rs_sleep_buffer_sync(buffer.handle, true) };
    Ok(())
}

/// Pauses a GPU's programs, saves their video memory, overwrites it and puts it back: a sleep without the sleep.
/// Returns 0 or a negative errno. On an error after the overwrite the programs stay paused, since their memory is lost.
#[inline(never)]
pub(crate) fn exchange_client_memory(g: &mut Ga10xGpu) -> i32 {
    const SEED: u64 = 0xdead_51ee_b000;
    const STEP: u64 = 256 << 20;
    let (base, last) = (g.mem.client_base, g.mem.client_last);
    if last < base || !is_active(g) {
        return EINVAL;
    }
    let bytes = (last - base + 1) & !0xfff;
    if bytes < STEP {
        return EINVAL;
    }
    let (saved, junk) = match (SleepBuffer::new(g.pci, bytes), SleepBuffer::new(g.pci, STEP)) {
        (Ok(saved), Ok(junk)) => (saved, junk),
        (Err(e), _) | (_, Err(e)) => return e,
    };
    // SAFETY: a live buffer that no copy uses.
    unsafe { nv_rs_sleep_buffer_fill(junk.handle, SEED) };
    if let Err(e) = g.pause_user_channels(true) {
        return e;
    }
    let t0 = ga10x_gsp::now_ns();
    if let Err(e) = copy(g, base, &saved, true) {
        saved.leak();
        let _ = g.pause_user_channels(false);
        return e;
    }
    let t1 = ga10x_gsp::now_ns();
    let mut result = Ok(());
    let mut at = 0;
    while result.is_ok() && at + STEP <= bytes {
        result = copy(g, base + at, &junk, false);
        at += STEP;
    }
    // read the last overwritten step back: the programs' data is really gone
    // SAFETY: the copies into the buffer's range have ended.
    unsafe { nv_rs_sleep_buffer_fill(junk.handle, !SEED) };
    let result = result.and_then(|()| copy(g, base + at - STEP, &junk, true));
    // SAFETY: as above
    let kept = unsafe { nv_rs_sleep_buffer_mismatches(junk.handle, SEED) };
    let t2 = ga10x_gsp::now_ns();
    let result = result.and_then(|()| copy(g, base, &saved, false));
    let t3 = ga10x_gsp::now_ns();
    if let Err(e) = result {
        ga10x_gsp::error(g.pci, b"sleep exchange: FAILED, client memory lost (errno, bytes)\0", e as u64, bytes, 0, 0);
        saved.leak();
        junk.leak();
        return e;
    }
    ga10x_gsp::note(
        g.pci,
        b"sleep exchange: done (bytes, words not overwritten in the last step, us to save, us to restore)\0",
        bytes,
        kept,
        (t1 - t0) / 1000,
        (t3 - t2) / 1000,
    );
    g.pause_user_channels(false).err().unwrap_or(0)
}

/// Writes a pattern to `bytes` of video memory at `vram` and reads it back into another buffer. The range must be free;
/// its contents are lost. False when a copy did not end, so the channel may not be used further.
#[inline(never)]
pub(crate) fn selftest(g: &mut Ga10xGpu, vram: u64, bytes: u64) -> bool {
    const SEED: u64 = 0x5afe_51ee_b000;
    let (out, back) = match (SleepBuffer::new(g.pci, bytes), SleepBuffer::new(g.pci, bytes)) {
        (Ok(out), Ok(back)) => (out, back),
        _ => {
            ga10x_gsp::error(g.pci, b"sleep copy self-test: no system memory, skipped\0", bytes, 0, 0, 0);
            return true;
        }
    };
    // SAFETY: live buffers that no copy uses.
    let before = unsafe {
        nv_rs_sleep_buffer_fill(out.handle, SEED);
        nv_rs_sleep_buffer_fill(back.handle, !SEED);
        nv_rs_sleep_buffer_mismatches(back.handle, SEED)
    };
    let t0 = ga10x_gsp::now_ns();
    let restored = copy(g, vram, &out, false);
    let t1 = ga10x_gsp::now_ns();
    let saved = restored.and_then(|()| copy(g, vram, &back, true));
    let t2 = ga10x_gsp::now_ns();
    if let Err(e) = saved {
        ga10x_gsp::error(g.pci, b"sleep copy self-test: FAILED, copy did not end (errno, vram, bytes)\0", e as u64, vram, bytes, 0);
        out.leak();
        back.leak();
        return false;
    }
    // SAFETY: the copies have ended.
    let wrong = unsafe { nv_rs_sleep_buffer_mismatches(back.handle, SEED) };
    ga10x_gsp::note(
        g.pci,
        b"sleep copy self-test: PASSED if 0 (wrong words after, words wrong before, us to VRAM, us from VRAM)\0",
        wrong,
        before,
        (t1 - t0) / 1000,
        (t2 - t1) / 1000,
    );
    true
}
