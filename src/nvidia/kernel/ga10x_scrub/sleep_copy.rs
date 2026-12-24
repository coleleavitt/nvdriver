//! Copies between video memory and the system memory that keeps it during a sleep, on the scrubber's channel.
use super::*;
use core::ffi::c_void;

unsafe extern "C" {
    fn nv_rs_sleep_buffer_alloc(pci: *mut c_void, bytes: u64, out: *mut *mut c_void) -> i32;
    fn nv_rs_sleep_buffer_free(handle: *mut c_void);
    fn nv_rs_sleep_buffer_chunk(handle: *const c_void, index: usize, dma: *mut u64) -> u64;
    fn nv_rs_sleep_buffer_at(handle: *const c_void, offset: u64) -> *mut c_void;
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

    /// The 4 KiB at `offset`. No copy may use the buffer meanwhile.
    fn page(&mut self, offset: u64) -> Result<&mut [u32], i32> {
        if offset >= self.bytes {
            return Err(EINVAL);
        }
        // SAFETY: `handle` is live, and the buffer has whole pages.
        let page = unsafe { nv_rs_sleep_buffer_at(self.handle, offset) };
        if page.is_null() {
            return Err(EINVAL);
        }
        // SAFETY: 4 KiB of the buffer, borrowed for as long as `self`.
        Ok(unsafe { core::slice::from_raw_parts_mut(page.cast::<u32>(), 1024) })
    }

    /// Keeps the memory until [`after_gsp_stop`]: a copy that did not end may still use it. The caller holds the RM API
    /// node's lock.
    fn abandon(self, gpu_id: u32) {
        // SAFETY: the caller's lock.
        match unsafe { &mut *ABANDONED.0.get() }.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some((gpu_id, self)),
            None => core::mem::forget(self),
        }
    }
}

impl Drop for SleepBuffer {
    fn drop(&mut self) {
        // SAFETY: `handle` came from `nv_rs_sleep_buffer_alloc` and is freed once.
        unsafe { nv_rs_sleep_buffer_free(self.handle) };
    }
}

struct Abandoned(core::cell::UnsafeCell<[Option<(u32, SleepBuffer)>; 4]>);
// SAFETY: used only under the RM API node's lock.
unsafe impl Sync for Abandoned {}
static ABANDONED: Abandoned = Abandoned(core::cell::UnsafeCell::new([const { None }; 4]));

/// Frees the buffers of copies that did not end: the DMA of `gpu_id` has stopped. The caller holds the RM API node's lock.
pub(crate) fn after_gsp_stop(gpu_id: u32) {
    // SAFETY: the caller's lock.
    for slot in unsafe { &mut *ABANDONED.0.get() } {
        drop(slot.take_if(|(id, _)| *id == gpu_id));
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
        saved.abandon(g.gpu_id);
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
        saved.abandon(g.gpu_id);
        junk.abandon(g.gpu_id);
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

/// Runs `f` on every page in use of the kernel side's area; `at` is the offset in the area. The number of pages.
fn each_kernel_page(g: &mut Ga10xGpu, mut f: impl FnMut(&mut Ga10xGpu, u64, u64) -> Result<(), i32>) -> Result<u64, i32> {
    let (mut from, mut pages) = (g.mem.int_floor, 0);
    while let Some(page) = g.mem.used_page_from(from) {
        f(g, page, page - g.mem.int_floor)?;
        pages += 1;
        from = page + 0x1000;
    }
    Ok(pages)
}

/// All video memory of a GPU whose GSP-RM has saved itself and stopped.
struct Saved {
    client: SleepBuffer,
    /// The kernel side's area.
    area: SleepBuffer,
}

/// What [`sleep`] saved for [`wake`].
struct Asleep(core::cell::UnsafeCell<Option<(u32, Saved)>>);
// SAFETY: used only under the RM API node's lock.
unsafe impl Sync for Asleep {}
static ASLEEP: Asleep = Asleep(core::cell::UnsafeCell::new(None));

/// Pauses the programs, saves all video memory and lets GSP-RM save itself. On an error the programs go on, except when
/// GSP-RM did not stop properly: then the GPU has to be torn down. `spoil` overwrites the programs' memory after the
/// save, as the self-test wants it.
#[inline(never)]
fn save(g: &mut Ga10xGpu, spoil: bool) -> Result<Saved, i32> {
    const STEP: u64 = 256 << 20;
    let (base, last, floor) = (g.mem.client_base, g.mem.client_last, g.mem.int_floor);
    let area_bytes = g.mem.int_top.saturating_sub(floor);
    if last < base || !is_active(g) || g.mem.zero_fb || area_bytes == 0 || g.mem.any_lent() {
        return Err(EINVAL);
    }
    let bytes = (last - base + 1) & !0xfff;
    let client = SleepBuffer::new(g.pci, bytes)?;
    let mut area = SleepBuffer::new(g.pci, area_bytes)?;
    let junk = if spoil { Some(SleepBuffer::new(g.pci, STEP)?) } else { None };
    g.pause_user_channels(true)?;
    if let Err(e) = g.sleep_register_now() {
        let _ = g.pause_user_channels(false);
        return Err(e);
    }
    let saved = copy(g, base, &client, true).and_then(|()| copy(g, floor, &area, true));
    if let Err(e) = saved {
        client.abandon(g.gpu_id);
        area.abandon(g.gpu_id);
        let _ = g.pause_user_channels(false);
        return Err(e);
    }
    if let Some(junk) = junk {
        let mut at = 0;
        while at + STEP <= bytes {
            if let Err(e) = copy(g, base + at, &junk, false) {
                junk.abandon(g.gpu_id);
                return Err(e);
            }
            at += STEP;
        }
    }
    let stopped = crate::ga10x_events::sleep(g, true)
        .and_then(|()| g.sleep_kernel_channels(true))
        .and_then(|()| {
            // their state went to memory only now
            for page in g.sleep_channel_pages() {
                if page >= floor && page < floor + area_bytes {
                    g.mem.window_read_page(page, area.page(page - floor)?)?;
                }
            }
            Ok(())
        });
    if let Err(e) = stopped {
        let _ = g.sleep_kernel_channels(false);
        let _ = crate::ga10x_events::sleep(g, false);
        if !spoil {
            let _ = g.pause_user_channels(false);
        }
        return Err(e);
    }
    g.sleep_gsp(true)?;
    Ok(Saved { client, area })
}

/// Puts the pages in use of the kernel side's area back. The BAR0 window takes 0.4 ms for a page, so only the top of the
/// area goes through it, where `bar1_identity` put the page tables of BAR1. The rest goes through BAR1 when a first page
/// written there arrives.
#[inline(never)]
fn restore_kernel_side(g: &mut Ga10xGpu, area: &mut SleepBuffer) -> Result<u64, i32> {
    const TOP: u64 = 4 << 20;
    let floor = g.mem.int_floor;
    let split = g.mem.int_top.saturating_sub(TOP).max(floor);
    let mut pages = 0;
    let mut from = split;
    while let Some(page) = g.mem.used_page_from(from) {
        g.mem.window_write_page(page, area.page(page - floor)?)?;
        pages += 1;
        from = page + 0x1000;
    }
    g.mem.fb_flush()?;
    g.mem.tlb_invalidate(0)?;
    let mut bar1 = None;
    from = floor;
    while let Some(page) = g.mem.used_page_from(from).filter(|&page| page < split) {
        let words = area.page(page - floor)?;
        if bar1 != Some(false) {
            g.mem.wr32_words(page, words);
        }
        if bar1.is_none() {
            g.mem.fb_flush()?;
            let mut arrived = g.mem.pt_window().is_some();
            for (i, &word) in words.iter().enumerate() {
                arrived &= g.mem.try_rd32(page + 4 * i as u64)? == word;
            }
            bar1 = Some(arrived);
        }
        if bar1 == Some(false) {
            g.mem.window_write_page(page, words)?;
        }
        pages += 1;
        from = page + 0x1000;
    }
    g.mem.fb_flush()?;
    ga10x_gsp::note(g.pci, b"sleep: kernel side through BAR1 (1 yes, 0 no)\0", u64::from(bar1 == Some(true)), 0, 0, 0);
    Ok(pages)
}

/// Boots GSP-RM from where it saved itself, puts all video memory back and lets the programs go on. The kernel side's
/// area returns through the BAR0 window first: the page tables of BAR1 and the copy engine's channel are in it.
#[inline(never)]
fn restore(g: &mut Ga10xGpu, mut saved: Saved) -> Result<(), i32> {
    let t0 = ga10x_gsp::now_ns();
    g.sleep_gsp(false)?;
    let t1 = ga10x_gsp::now_ns();
    let pages = restore_kernel_side(g, &mut saved.area)?;
    let t2 = ga10x_gsp::now_ns();
    crate::ga10x_events::sleep(g, false)?;
    g.sleep_kernel_channels(false)?;
    let base = g.mem.client_base;
    if let Err(e) = copy(g, base, &saved.client, false) {
        saved.client.abandon(g.gpu_id);
        return Err(e);
    }
    let t3 = ga10x_gsp::now_ns();
    ga10x_gsp::note(
        g.pci,
        b"sleep: restored (kernel-side pages, us of GSP-RM's boot, us for them, us for the programs' memory)\0",
        pages,
        (t1 - t0) / 1000,
        (t2 - t1) / 1000,
        (t3 - t2) / 1000,
    );
    g.pause_user_channels(false)
}

/// Before a system sleep: [`save`], kept for [`wake`]. Returns 0 or a negative errno. The caller holds the RM API node's
/// lock.
pub(crate) fn sleep(g: &mut Ga10xGpu) -> i32 {
    // SAFETY: the caller's lock.
    let slot = unsafe { &mut *ASLEEP.0.get() };
    if slot.is_some() {
        return EINVAL; // one GPU at a time
    }
    let t0 = ga10x_gsp::now_ns();
    match save(g, false) {
        Ok(saved) => {
            *slot = Some((g.gpu_id, saved));
            ga10x_gsp::note(g.pci, b"sleep: saved (us)\0", (ga10x_gsp::now_ns() - t0) / 1000, 0, 0, 0);
            0
        }
        Err(e) => {
            ga10x_gsp::error(g.pci, b"sleep: video memory not saved (errno)\0", e as u64, 0, 0, 0);
            e
        }
    }
}

/// After it: [`restore`], or without `powered` only gives the saved memory back. Returns 0 or a negative errno; after an
/// error the GPU has to be torn down.
pub(crate) fn wake(g: &mut Ga10xGpu, powered: bool) -> i32 {
    // SAFETY: the caller holds the RM API node's lock.
    let slot = unsafe { &mut *ASLEEP.0.get() };
    let saved = match slot.take() {
        Some((gpu_id, saved)) if gpu_id == g.gpu_id => saved,
        other => {
            *slot = other;
            return EINVAL;
        }
    };
    if !powered {
        return EIO;
    }
    match restore(g, saved) {
        Ok(()) => 0,
        Err(e) => {
            ga10x_gsp::error(g.pci, b"sleep: not restored, the programs are lost (errno)\0", e as u64, 0, 0, 0);
            e
        }
    }
}

/// Everything of a sleep except the loss of power, with programs loaded; all video memory is overwritten in between.
/// Returns 0 or a negative errno. After an error past the first overwrite the GPU needs a reboot.
#[inline(never)]
pub(crate) fn cycle(g: &mut Ga10xGpu) -> i32 {
    let t0 = ga10x_gsp::now_ns();
    let result = save(g, true).and_then(|saved| {
        // as after a loss of power: nothing the kernel side had there is left
        each_kernel_page(g, |g, page, _| g.mem.window_fill_page(page, 0x6a6a_6a6a))?;
        restore(g, saved)
    });
    let us = (ga10x_gsp::now_ns() - t0) / 1000;
    match result {
        Ok(()) => {
            ga10x_gsp::note(g.pci, b"sleep cycle: done (us)\0", us, 0, 0, 0);
            0
        }
        Err(e) => {
            ga10x_gsp::error(g.pci, b"sleep cycle: FAILED (errno, us)\0", e as u64, us, 0, 0);
            e
        }
    }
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
        out.abandon(g.gpu_id);
        back.abandon(g.gpu_id);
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
