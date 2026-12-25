//! Concrete Linux-owned SYS-coherent USERD/runlist backing for one channel.
//! No GR/FIFO initialization, BAR2 method mapping or readiness is fabricated.
use crate::{dma::LinuxDma, gpu::GpuLease};
use core::{ffi::c_void, mem::ManuallyDrop};
use nv_rs_core::{
    dma::{self, Constraints, Handle, Manager, Pin, PinKind},
    fifo::{self, RunlistChannel},
    mmu::ramin::Aperture,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Lifetime(i32),
    Dma(dma::Error),
    Backend(dma::BackendError),
    Encoding(fifo::Error),
    State,
}
pub struct Failure {
    pub error: Error,
    pub owner: FifoMemory,
}
pub struct FifoMemory {
    pool: Option<Manager<LinuxDma, 2>>,
    unmanaged: Option<LinuxDma>,
    handles: [Option<Handle>; 2],
    pins: [Option<Pin>; 2],
    configured: bool,
    closing: bool,
    closed: bool,
    entries: u32,
    // Last: retained module/GPU lifetime even if an explicit close is omitted.
    lease: Option<ManuallyDrop<GpuLease>>,
}
impl FifoMemory {
    /// # Safety
    /// pci is the actual driver-owned PCI lease matching this GpuLease, and
    /// creation is serialized with lookup/removal. CPU DMA preparation does not
    /// grant initialized FIFO/GR authority or authorize physical submission.
    #[allow(clippy::result_large_err)] // retain complete OS/GPU cleanup ownership
    pub unsafe fn prepare(lease: GpuLease, pci: *mut c_void, bits: u8) -> Result<Self, Failure> {
        unsafe {
            let mut owner = Self {
                pool: None,
                unmanaged: None,
                handles: [None; 2],
                pins: [None, None],
                configured: false,
                closing: false,
                closed: false,
                entries: 0,
                lease: Some(ManuallyDrop::new(lease)),
            };
            let result = (|| {
                let lease = owner.lease.as_ref().ok_or(Error::State)?;
                if !lease.matches_pci(pci) {
                    return Err(Error::Lifetime(-22));
                }
                lease.identity().map_err(Error::Lifetime)?;
                let _operation = lease.lock_register_io().map_err(Error::Lifetime)?;
                if bits == 0 || bits > 40 {
                    return Err(Error::Lifetime(-22));
                }
                let backend =
                    LinuxDma::from_owned_pci(pci, u32::from(bits)).map_err(Error::Backend)?;
                match Manager::new_retaining(
                    backend,
                    Constraints {
                        dma_bits: bits,
                        max_segment_bytes: 4096,
                        segment_boundary_mask: u64::MAX,
                    },
                ) {
                    Ok(pool) => owner.pool = Some(pool),
                    Err((error, backend)) => {
                        owner.unmanaged = Some(backend);
                        return Err(Error::Dma(error));
                    }
                }
                let pool = owner.pool.as_mut().ok_or(Error::State)?;
                for slot in &mut owner.handles {
                    match pool.allocate(4096, 4096) {
                        Ok(handle) => *slot = Some(handle),
                        Err(failure) => {
                            *slot = failure.retained;
                            return Err(Error::Dma(failure.error));
                        }
                    }
                }
                pool.write_cpu(
                    owner.handles[0].ok_or(Error::State)?,
                    0,
                    &[0; fifo::USERD_BYTES],
                )
                .map_err(Error::Dma)?;
                Ok(())
            })();
            match result {
                Ok(()) => Ok(owner),
                Err(error) => Err(Failure { error, owner }),
            }
        }
    }
    pub fn matches_gpu(&self, gpu: &GpuLease) -> bool {
        !self.closed
            && !self.closing
            && self
                .lease
                .as_ref()
                .is_some_and(|lease| lease.same_owner(gpu))
    }
    fn active(&self) -> Result<(), Error> {
        if self.closed || self.closing {
            return Err(Error::State);
        }
        self.lease
            .as_ref()
            .ok_or(Error::State)?
            .identity()
            .map_err(Error::Lifetime)?;
        Ok(())
    }
    fn address(&self, index: usize) -> Result<u64, Error> {
        self.active()?;
        let info = self
            .pool
            .as_ref()
            .ok_or(Error::State)?
            .info(self.handles[index].ok_or(Error::State)?)
            .map_err(Error::Dma)?;
        if !info.usable || !info.backing.coherent {
            return Err(Error::State);
        }
        Ok(info.mapping.ok_or(Error::State)?.address)
    }
    pub fn userd_address(&self) -> Result<u64, Error> {
        self.address(0)
    }
    pub fn runlist_address(&self) -> Result<u64, Error> {
        self.address(1)
    }
    /// Initialize both real pages before any pin/publication. The USERD address
    /// and aperture always come from this owner's actual DMA mapping. The caller
    /// retains its actual instance/TSG/channel-ID owner separately.
    pub fn configure(
        &mut self,
        mut channel: RunlistChannel,
        gpfifo_entries: u32,
    ) -> Result<(), Error> {
        self.active()?;
        if self.pins.iter().any(Option::is_some) || !gpfifo_entries.is_power_of_two() {
            return Err(Error::State);
        }
        channel.userd_address = self.userd_address()?;
        channel.userd_aperture = Aperture::SystemCoherent;
        let words = fifo::single_channel_runlist(channel).map_err(Error::Encoding)?;
        let mut bytes = [0u8; 32];
        for (word, slot) in words.iter().zip(bytes.as_chunks_mut::<4>().0.iter_mut()) {
            nv_rs_core::le::idx::put_u32(slot, 0, *word);
        }
        let lease = self.lease.as_ref().ok_or(Error::State)?;
        let _operation = unsafe { lease.lock_register_io() }.map_err(Error::Lifetime)?;
        self.configured = false;
        let pool = self.pool.as_mut().ok_or(Error::State)?;
        let userd = self.handles[0].ok_or(Error::State)?;
        let runlist = self.handles[1].ok_or(Error::State)?;
        pool.write_cpu(userd, 0, &[0; fifo::USERD_BYTES])
            .map_err(Error::Dma)?;
        pool.write_cpu(runlist, 0, &bytes).map_err(Error::Dma)?;
        pool.flush_system_memory(userd).map_err(Error::Dma)?;
        pool.flush_system_memory(runlist).map_err(Error::Dma)?;
        self.entries = gpfifo_entries;
        self.configured = true;
        Ok(())
    }
    pub fn freeze(&mut self) -> Result<(), Error> {
        self.active()?;
        if !self.configured {
            return Err(Error::State);
        }
        let pool = self.pool.as_mut().ok_or(Error::State)?;
        for index in 0..2 {
            if self.pins[index].is_none() {
                self.pins[index] = Some(
                    pool.pin(self.handles[index].ok_or(Error::State)?, PinKind::InFlight)
                        .map_err(Error::Dma)?,
                );
            }
        }
        Ok(())
    }
    pub fn frozen(&self) -> bool {
        self.pins.iter().all(Option::is_some)
    }
    pub fn read_unpublished_runlist(&mut self, output: &mut [u8; 32]) -> Result<(), Error> {
        self.active()?;
        self.pool
            .as_mut()
            .ok_or(Error::State)?
            .read_cpu(self.handles[1].ok_or(Error::State)?, 0, output)
            .map_err(Error::Dma)
    }
    /// # Safety
    /// The channel is owned/initialized and GPU GET writes obey the GV100 USERD
    /// coherent32-bit protocol. Reading GET is not compute/engine completion.
    pub unsafe fn read_gp_get(&self) -> Result<u32, Error> {
        unsafe {
            self.active()?;
            if !self.frozen() {
                return Err(Error::State);
            }
            let _operation = self
                .lease
                .as_ref()
                .ok_or(Error::State)?
                .lock_register_io()
                .map_err(Error::Lifetime)?;
            let pool = self.pool.as_ref().ok_or(Error::State)?;
            let info = pool
                .info(self.handles[0].ok_or(Error::State)?)
                .map_err(Error::Dma)?;
            pool.backend()
                .read_shared_word(
                    &info.backing,
                    &info.mapping.ok_or(Error::State)?,
                    fifo::USERD_GP_GET,
                )
                .map_err(Error::Backend)
        }
    }
    /// # Safety
    /// Caller owns the producer lock, has checked ring capacity against actual
    /// GET and published all GPFIFO/pushbuffer writes. GPU never writes GP_PUT.
    /// Doorbell submission remains a separate owned hardware operation.
    pub unsafe fn write_gp_put(&self, value: u32) -> Result<(), Error> {
        unsafe {
            self.active()?;
            if !self.frozen() || value >= self.entries {
                return Err(Error::State);
            }
            let _operation = self
                .lease
                .as_ref()
                .ok_or(Error::State)?
                .lock_register_io()
                .map_err(Error::Lifetime)?;
            let pool = self.pool.as_ref().ok_or(Error::State)?;
            let info = pool
                .info(self.handles[0].ok_or(Error::State)?)
                .map_err(Error::Dma)?;
            pool.backend()
                .write_shared_word(
                    &info.backing,
                    &info.mapping.ok_or(Error::State)?,
                    fifo::USERD_GP_PUT,
                    value,
                )
                .map_err(Error::Backend)?;
            pool.backend()
                .flush_backing(&info.backing)
                .map_err(Error::Backend)
        }
    }
    /// # Safety
    /// The channel/runlist/instance, all engine/context fetches and IRQ/deferred
    /// work are drained; no GPU can reference either page. Not just a semaphore.
    pub unsafe fn thaw_after_quiescence(&mut self) -> Result<(), Error> {
        let pool = self.pool.as_mut().ok_or(Error::State)?;
        for pin in &mut self.pins {
            if let Some(value) = pin.take() {
                if let Err(failure) = pool.unpin(value) {
                    *pin = Some(failure.pin);
                    return Err(Error::Dma(failure.error));
                }
            }
        }
        Ok(())
    }
    /// Close failure retains every outstanding mapping plus its module/GPU pin.
    /// Removal permits cleanup but never substitutes for producer quiescence.
    pub fn close(&mut self) -> Result<(), Error> {
        if self.closed {
            return Ok(());
        }
        if self.pins.iter().any(Option::is_some) {
            return Err(Error::State);
        }
        self.closing = true;
        if let Some(pool) = self.pool.as_mut() {
            pool.release_all().map_err(Error::Dma)?;
            pool.backend_mut_if_empty()
                .map_err(Error::Dma)?
                .close_in_place()
                .map_err(Error::Backend)?;
            self.pool = None;
        }
        if let Some(backend) = self.unmanaged.as_mut() {
            backend.close_in_place().map_err(Error::Backend)?;
            self.unmanaged = None;
        }
        if let Some(mut lease) = self.lease.take() {
            unsafe { ManuallyDrop::drop(&mut lease) }
        }
        self.closed = true;
        Ok(())
    }
}
