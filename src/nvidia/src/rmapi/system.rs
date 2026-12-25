//! Control-node state outside the resource server: the GPUs this driver has bound, and the
//! escapes the original's open kernel interface layer answers itself
//! (`kernel-open/nvidia/nv.c` of the matching public source, which is the code the original
//! module is built from).
use crate::gpu::vbios_devinit::{PblEntries, INFOROM_PBL_MAX_ENTRIES};
use crate::inventory::{CardInventory, InventoryCard};
use crate::rmapi::client::{
    AttachedGpu, HostCpuInfo, IdFlags, ProbedGpu, SystemView, INVALID_ID, MAX_GPUS,
};
use crate::rmapi::clock_log::ClockLog;
use crate::rmapi::gpu::{GpuFacts, SystemProps};
use crate::rmapi::server::Caller;
use nv_rs_abi::{CardInfo, NvStatus};

pub const EINVAL: i32 = -22;
pub const EBUSY: i32 = -16;
pub const ENOSPC: i32 = -28;
pub const ENOENT: i32 = -2;
pub const ENOMEM: i32 = -12;

const NO_SLOT: u8 = u8::MAX;

pub const ESC_CARD_INFO: u32 = 0xc8;
pub const ESC_CHECK_VERSION_STR: u32 = 0xd2;
pub const ESC_ATTACH_GPUS_TO_FD: u32 = 0xd4;
pub const ESC_SYS_PARAMS: u32 = 0xd6;
pub const ESC_NUMA_INFO: u32 = 0xd7;
pub const ESC_WAIT_OPEN_COMPLETE: u32 = 0xda;
/// `NV0000_CTRL_SLI_STATUS_GPU_NOT_SUPPORTED` (`ctrl0000gpu.h`).
pub const SLI_STATUS_GPU_NOT_SUPPORTED: u32 = 0x40;
/// `NV0000_CTRL_SLI_STATUS_INVALID_GPU_COUNT` (`ctrl0000gpu.h`).
pub const SLI_STATUS_INVALID_GPU_COUNT: u32 = 0x1;

/// One GPU bound to this driver. `card` is what `NV_ESC_CARD_INFO` reports for it and
/// carries the GPU id of the probed table; `attached` is present while its device node is
/// open (see [`GpuTable::open`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub card: CardInfo,
    /// Second word of the probed-table entry (see `ProbedGpu::extra`).
    pub extra: u32,
    pub excluded: bool,
    pub attached: Option<AttachedGpu>,
    /// Probe-time identity for the information controls; `None` hides the GPU from them.
    pub facts: Option<GpuFacts>,
    /// Open files of the GPU's device node.
    pub opens: u32,
}

/// The driver's GPUs in probe order, which is the order of both the original's device list
/// (`nv_linux_devices`) and its probed table.
pub struct GpuTable {
    gpus: [Option<Gpu>; MAX_GPUS],
    /// Slots of `gpus` in probe order, [`NO_SLOT`] after the last one. The entries
    /// themselves never move: copying them is lowered to memcpy calls, which the kernel
    /// build of this crate cannot link.
    order: [u8; MAX_GPUS],
    /// Short GPU name populated from GSP-RM static config (stored outside `Gpu` to keep `GpuFacts` compact).
    short_names: [[u8; 64]; MAX_GPUS],
    /// Per-GPU dirty bit set when a RUSD poll-mask update fails so a later request retries
    /// the surviving handles' union mask without needing heap/slab allocation.
    rusd_poll_dirty: [bool; MAX_GPUS],
    /// Per-GPU flag set when the device sits behind a translating IOMMU (non-identity domain),
    /// where raw physical BAR0/BAR1 PCIe P2P DMA would trigger IOMMU faults.
    translating_iommu: [bool; MAX_GPUS],
    /// Monotonic non-zero GPU instance generation assigned on each [`add`], so deferred
    /// releases (e.g. modeset VRAM tokens) cannot act on a reprobed GPU instance that
    /// reused the same `gpu_id`.
    instance_gens: [u32; MAX_GPUS],
    next_instance_gen: u32,
    /// Per-GPU `externalKernelClientCount` (see [`GpuTable::set_external_kernel_client`]).
    kernel_clients: [u32; MAX_GPUS],
    /// Per-GPU retired-page entries parsed from the InfoROM `PBL`
    /// (`apply_live_inforom_retired_pages`), which `0x2080_1322` serializes. Kept outside
    /// `GpuFacts` (as `short_names` is) and dropped when the GPU is removed.
    pbl_entries: [PblEntries; MAX_GPUS],
    /// Per-GPU clock changes since the last activation (`0x20809040`).
    clock_logs: [ClockLog; MAX_GPUS],
    /// `NVreg_ImexChannelCount` where IMEX channels exist; 0 otherwise.
    pub imex_channels: u32,
    /// Configurable PCIe P2P override (`force_p2p`, default `0x11`; `0x211` opts into Atomics).
    pub force_p2p: u32,
    pub props: SystemProps,
}

impl Gpu {
    /// Releasing a file of this GPU now is the last release.
    fn is_last_open(&self) -> bool {
        self.opens == 1
    }
}

impl GpuTable {
    pub const fn new() -> Self {
        Self {
            gpus: [None; MAX_GPUS],
            order: [NO_SLOT; MAX_GPUS],
            short_names: [[0; 64]; MAX_GPUS],
            rusd_poll_dirty: [false; MAX_GPUS],
            translating_iommu: [false; MAX_GPUS],
            instance_gens: [0; MAX_GPUS],
            next_instance_gen: 1,
            kernel_clients: [0; MAX_GPUS],
            pbl_entries: [PblEntries::EMPTY; MAX_GPUS],
            clock_logs: [const { ClockLog::EMPTY }; MAX_GPUS],
            imex_channels: 0,
            force_p2p: crate::rmapi::client::FORCE_P2P_DEFAULT,
            props: SystemProps::new(),
        }
    }
    /// Appends a GPU; a GPU id and minor number may each be present only once.
    pub fn add(&mut self, gpu: Gpu) -> Result<usize, i32> {
        if self.gpus.iter().flatten().any(|entry| {
            entry.card.gpu_id == gpu.card.gpu_id || entry.card.minor_number == gpu.card.minor_number
        }) {
            return Err(EBUSY);
        }
        let slot = self.gpus.iter().position(Option::is_none).ok_or(ENOSPC)?;
        let position = self.len();
        self.gpus[slot] = Some(gpu);
        self.order[position] = slot as u8;
        let mut i = 0usize;
        while i < 64 {
            self.short_names[slot][i] = core::hint::black_box(0);
            i += 1;
        }
        self.rusd_poll_dirty[slot] = false;
        self.translating_iommu[slot] = false;
        let instance_gen = if self.next_instance_gen == 0 {
            1
        } else {
            self.next_instance_gen
        };
        let next = instance_gen.wrapping_add(1);
        self.next_instance_gen = if next == 0 { 1 } else { next };
        self.instance_gens[slot] = instance_gen;
        self.kernel_clients[slot] = 0;
        self.pbl_entries[slot].clear();
        self.clock_logs[slot].clear();
        Ok(position)
    }
    /// The GPU at `index` in probe order.
    fn nth(&self, index: usize) -> Option<&Gpu> {
        let slot = *self.order.get(index)?;
        self.gpus.get(usize::from(slot))?.as_ref()
    }
    /// Removes a GPU and closes the gap, keeping probe order.
    pub fn remove(&mut self, gpu_id: u32) -> Result<(), i32> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
            .ok_or(ENOENT)?;
        self.gpus[slot] = None;
        let mut i = 0usize;
        while i < 64 {
            self.short_names[slot][i] = core::hint::black_box(0);
            i += 1;
        }
        self.rusd_poll_dirty[slot] = false;
        self.translating_iommu[slot] = false;
        self.instance_gens[slot] = 0;
        self.kernel_clients[slot] = 0;
        // The GPU is gone: its PBL entries must not answer for a GPU later reusing the slot.
        self.pbl_entries[slot].clear();
        self.clock_logs[slot].clear();
        let position = self
            .order
            .iter()
            .position(|entry| usize::from(*entry) == slot)
            .ok_or(ENOENT)?;
        for index in position..MAX_GPUS - 1 {
            self.order[index] = core::hint::black_box(self.order[index + 1]);
        }
        self.order[MAX_GPUS - 1] = NO_SLOT;
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.gpus.iter().flatten().count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `gpuSetExternalKernelClientCount_IMPL` ([OGKM 615] `gpu_rmapi.c:43-56`, the same in 580) on the GPU behind
    /// device node `minor`: an external kernel client (`nvidia_dev_get` without `reset_aware`, `nvidia_dev_get_uuid`)
    /// took (`incr`) or released the GPU. Stock refuses to take the count below zero (`NV_ERR_INVALID_OPERATION`,
    /// here `EINVAL`); its increment has no bound, here the count stops at `u32::MAX` (`EBUSY`) instead of wrapping.
    pub fn set_external_kernel_client(&mut self, minor: u32, incr: bool) -> Result<(), i32> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.minor_number == minor))
            .ok_or(ENOENT)?;
        let count = self.kernel_clients[slot];
        self.kernel_clients[slot] = if incr {
            count.checked_add(1).ok_or(EBUSY)?
        } else {
            count.checked_sub(1).ok_or(EINVAL)?
        };
        Ok(())
    }
    /// `pGpu->externalKernelClientCount` of `gpu_id`; 0 for a GPU that is not in the table.
    pub fn external_kernel_clients(&self, gpu_id: u32) -> u32 {
        self.gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
            .map_or(0, |slot| self.kernel_clients[slot])
    }
    pub fn set_attached(&mut self, gpu_id: u32, attached: Option<AttachedGpu>) -> Result<(), i32> {
        let gpu = self
            .gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .ok_or(ENOENT)?;
        gpu.attached = attached;
        Ok(())
    }
    pub fn set_translating_iommu(&mut self, gpu_id: u32, flag: bool) {
        if let Some(slot) = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
        {
            self.translating_iommu[slot] = flag;
        }
    }
    /// Returns the non-zero instance generation of the live GPU `gpu_id`, if present.
    pub fn instance_gen(&self, gpu_id: u32) -> Option<u32> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))?;
        let instance_gen = self.instance_gens[slot];
        (instance_gen != 0).then_some(instance_gen)
    }
    /// Encodes a modeset VRAM allocation token bound to a specific GPU instance generation.
    pub const fn encode_modeset_vram_token(gpu_gen: u32, handle: u32) -> u64 {
        ((gpu_gen as u64) << 32) | (handle as u64)
    }
    /// Decodes a modeset VRAM allocation token into `(gpu_gen, handle)`.
    pub const fn decode_modeset_vram_token(token: u64) -> (u32, u32) {
        ((token >> 32) as u32, token as u32)
    }
    /// Checks whether a deferred modeset VRAM free `(gpu_id, token)` matches the live GPU
    /// instance owning `obj_gpu`. Returns `Some(handle)` iff the live GPU's instance
    /// generation matches the token's generation.
    pub fn modeset_vram_token_matches(&self, gpu_id: u32, obj_gpu: u32, token: u64) -> Option<u32> {
        let (token_gen, handle) = Self::decode_modeset_vram_token(token);
        if token_gen == 0 || handle == 0 {
            return None;
        }
        if gpu_id != 0 && obj_gpu != gpu_id {
            return None;
        }
        if self.instance_gen(obj_gpu) != Some(token_gen) {
            return None;
        }
        Some(handle)
    }
    pub fn has_translating_iommu(&self, gpu_id: u32) -> bool {
        self.gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
            .is_some_and(|slot| self.translating_iommu[slot])
    }
    /// Whether `gpu_id`'s chip is known to have no PCIe P2P mailbox. A GPU without facts, which
    /// no probed GPU is, does not count as one.
    fn lacks_p2p_mailbox(&self, gpu_id: u32) -> bool {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_ref()?.maxwell_pascal_chip())
            .is_some_and(|chip| !chip.id.has_p2p_mailbox())
    }
    /// Returns `true` when raw physical BAR0/BAR1 PCIe P2P is permitted between `gpu_a` and
    /// `gpu_b` (`force_p2p` enabled, both chips have the mailbox it goes through, and neither
    /// GPU sits behind a translating IOMMU).
    pub fn pcie_p2p_allowed_pair(&self, gpu_a: u32, gpu_b: u32) -> bool {
        (self.force_p2p & crate::rmapi::client::FORCE_P2P_DEFAULT) != 0
            && !(self.lacks_p2p_mailbox(gpu_a) || self.lacks_p2p_mailbox(gpu_b))
            && !self.has_translating_iommu(gpu_a)
            && !self.has_translating_iommu(gpu_b)
    }
}

impl GpuTable {
    fn slot_of_minor(&self, minor: u32) -> Option<usize> {
        self.gpus.iter().position(|gpu| {
            gpu.as_ref()
                .is_some_and(|gpu| gpu.card.minor_number == minor)
        })
    }
    fn by_minor(&mut self, minor: u32) -> Option<&mut Gpu> {
        let slot = self.slot_of_minor(minor)?;
        self.gpus[slot].as_mut()
    }
    fn gpu_of_minor(&self, minor: u32) -> Option<&Gpu> {
        self.gpus[self.slot_of_minor(minor)?].as_ref()
    }
    /// The lowest number below 32 for which `used` is false.
    fn lowest_free(&self, used: impl Fn(&AttachedGpu) -> u32) -> Option<u32> {
        (0..MAX_GPUS as u32).find(|candidate| {
            !self
                .gpus
                .iter()
                .flatten()
                .filter_map(|gpu| gpu.attached.as_ref())
                .any(|attached| used(attached) == *candidate)
        })
    }
    /// A file of the GPU's device node was opened. The first one attaches the GPU: it gets
    /// the lowest free GPU instance and device instance (`_nv031359rm`, `_nv031377rm`) and
    /// the identity the original's attach gives a single GPU that no state stage has
    /// touched (board id equal to the GPU id, no NUMA node, flag word 0).
    ///
    /// This is where this driver departs from the original, whose device-node open runs
    /// the whole adapter initialization and fails without it: here the GPU becomes visible
    /// to the attached-GPU controls and to the device classes with its engines absent.
    ///
    /// GP100 (Tesla P100, `0x130:0`): `sliStatus` is `NV0000_CTRL_SLI_STATUS_GPU_NOT_SUPPORTED`
    /// (0x40), as stock 580.178.04 answers 0x202 and 0x205 on a Tesla P100 from the first
    /// call on [O]. Other pre-GSP chips keep 0 (`NV0000_CTRL_SLI_STATUS_OK`).
    ///
    /// A GPU run by GSP-RM (Turing and later) also gets what the attach of the 615 / 580 RM records for it:
    /// `sliStatus` from `RmRunSLISupportCheck` (sli.c) — a GSP client is GPU_NOT_SUPPORTED (0x40), and with no
    /// other GPU attached INVALID_GPU_COUNT (0x1) is added and cached (0x41) — and the BOOT_MASTER bit from
    /// `PDB_PROP_GPU_PRIMARY_DEVICE` (osinit.c: boot VGA or firmware console; [`GpuFacts::primary_device`]).
    /// With more than one GPU attached the SLI search runs on; its result is not derived here and 0x40 stays.
    pub fn open(&mut self, minor: u32) -> Result<(), i32> {
        let free_instance = self.lowest_free(|attached| attached.gpu_instance);
        let free_device = self.lowest_free(|attached| attached.device_instance);
        let others = self
            .gpus
            .iter()
            .flatten()
            .filter(|gpu| gpu.attached.is_some() && gpu.card.minor_number != minor)
            .count();
        let gpu = self.by_minor(minor).ok_or(ENOENT)?;
        let next_opens = gpu.opens.checked_add(1).ok_or(EBUSY)?;
        if gpu.attached.is_none() {
            let gp100 = gpu
                .facts
                .as_ref()
                .is_some_and(|facts| matches!(facts.arch(), [0x130, 0, _]));
            let gsp = gpu.facts.as_ref().is_some_and(|f| f.is_gsp_rm());
            let sli_status = if gsp {
                SLI_STATUS_GPU_NOT_SUPPORTED
                    | if others == 0 {
                        SLI_STATUS_INVALID_GPU_COUNT
                    } else {
                        0
                    }
            } else if gp100 {
                SLI_STATUS_GPU_NOT_SUPPORTED
            } else {
                0
            };
            let mut flags = IdFlags {
                primary: gsp && gpu.facts.as_ref().is_some_and(|f| f.primary_device),
                mobile: gsp && gpu.facts.as_ref().is_some_and(|f| f.mobile),
                ..IdFlags::default()
            };
            flags.set_zero_fb(gpu.facts.as_ref().and_then(|f| f.zero_fb_display));
            gpu.attached = Some(AttachedGpu {
                gpu_id: gpu.card.gpu_id,
                gpu_instance: free_instance.ok_or(ENOSPC)?,
                device_instance: free_device.ok_or(ENOSPC)?,
                subdevice_instance: 0,
                board_id: gpu.card.gpu_id,
                numa_id: INVALID_ID,
                sli_status,
                flags,
            });
        }
        gpu.opens = next_opens;
        Ok(())
    }
    /// `gpuIsInUse` (gpu_rmapi.c) for the IN_USE bit of the GPU id info of `gpu_id`: whether a user client holds
    /// a device of the GPU or an external kernel client holds it (a file it is attached to), which only the
    /// caller knows; set before the id info of that GPU is read. No effect on a GPU that is not attached.
    pub fn set_in_use(&mut self, gpu_id: u32, in_use: bool) {
        for gpu in self.gpus.iter_mut().flatten() {
            if let Some(attached) = gpu.attached.as_mut() {
                if attached.gpu_id == gpu_id {
                    attached.flags.in_use = in_use;
                }
            }
        }
    }
    /// GSP can publish the memory topology after attach. Keep the live flags
    /// and the facts for the next open in sync without disturbing IN_USE.
    pub fn set_zero_fb(&mut self, gpu_id: u32, display: Option<bool>) {
        for gpu in self.gpus.iter_mut().flatten() {
            if gpu.card.gpu_id == gpu_id {
                if let Some(facts) = gpu.facts.as_mut() {
                    facts.zero_fb_display = display;
                }
                if let Some(attached) = gpu.attached.as_mut() {
                    attached.flags.set_zero_fb(display);
                }
            }
        }
    }
    /// `PDB_PROP_GPU_IS_MOBILE` arrived with the GSP-RM static config: the MOBILE bit of an already attached GPU.
    pub fn set_mobile(&mut self, gpu_id: u32, mobile: bool) {
        for gpu in self.gpus.iter_mut().flatten() {
            if let Some(attached) = gpu.attached.as_mut() {
                if attached.gpu_id == gpu_id {
                    attached.flags.mobile = mobile;
                }
            }
        }
    }
    /// The GPU of the device node `minor` when releasing one of its files now is the last release
    /// ([`Self::release`] detaches the GPU).
    pub fn last_open_gpu(&self, minor: u32) -> Option<u32> {
        self.gpu_of_minor(minor)
            .filter(|gpu| gpu.is_last_open())
            .map(|gpu| gpu.card.gpu_id)
    }
    /// A file of the device node was released. Returns the GPU id when it was the last
    /// one: the GPU is detached and the caller frees the devices bound to it.
    pub fn release(&mut self, minor: u32) -> Option<u32> {
        let gpu = self.by_minor(minor)?;
        if gpu.opens == 0 {
            return None;
        }
        let last = gpu.is_last_open();
        gpu.opens -= 1;
        if !last {
            return None;
        }
        gpu.attached = None;
        Some(gpu.card.gpu_id)
    }
    /// GPU id of the attached GPU with this device instance.
    pub fn attached_device(&self, instance: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .filter_map(|gpu| gpu.attached)
            .find(|attached| attached.device_instance == instance)
            .map(|attached| attached.gpu_id)
    }
    /// GPU id of the attached GPU with this GPU instance.
    pub fn attached_instance(&self, instance: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .filter_map(|gpu| gpu.attached)
            .find(|attached| attached.gpu_instance == instance)
            .map(|attached| attached.gpu_id)
    }
    /// Whether the calling process holds the GPU's device node open.
    pub fn accessible(&self, gpu_id: u32, caller: &Caller) -> bool {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .is_some_and(|gpu| {
                gpu.card.minor_number < 32 && caller.gpu_access >> gpu.card.minor_number & 1 != 0
            })
    }
    pub fn facts(&self, gpu_id: u32) -> Option<&GpuFacts> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_ref())
    }
    pub fn facts_mut(&mut self, gpu_id: u32) -> Option<&mut GpuFacts> {
        self.gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_mut())
    }
    /// Records the InfoROM `PBL` retired-page entries that are now in force for `gpu_id`, or why
    /// there are none; this replaces what was recorded. The entries are copied field by field so
    /// the kernel object gets no `memcpy` call.
    pub fn set_pbl_entries(&mut self, gpu_id: u32, entries: &PblEntries) {
        let Some(slot) = self.slot_of_gpu(gpu_id) else {
            return;
        };
        let dst = &mut self.pbl_entries[slot];
        dst.status = entries.status;
        dst.count = entries.count;
        let mut i = 0usize;
        while i < INFOROM_PBL_MAX_ENTRIES {
            dst.ecc_on[i] = core::hint::black_box(entries.ecc_on[i]);
            dst.ecc_off[i] = core::hint::black_box(entries.ecc_off[i]);
            dst.sources[i] = core::hint::black_box(entries.sources[i]);
            dst.rbc[i] = core::hint::black_box(entries.rbc[i]);
            dst.timestamps[i] = core::hint::black_box(entries.timestamps[i]);
            i += 1;
        }
    }
    /// The PBL retired-page entries of `gpu_id`, or `None` when it holds none (no PBL read,
    /// or an empty one). [`Self::pbl_status`] tells the two apart.
    pub fn pbl_entries(&self, gpu_id: u32) -> Option<&PblEntries> {
        let slot = self.slot_of_gpu(gpu_id)?;
        (self.pbl_entries[slot].count != 0).then_some(&self.pbl_entries[slot])
    }
    /// The [`PblEntries::status`] of the list in force for `gpu_id`, or of the last failed read.
    pub fn pbl_status(&self, gpu_id: u32) -> NvStatus {
        self.slot_of_gpu(gpu_id)
            .map_or(PblEntries::NOT_READ, |slot| self.pbl_entries[slot].status)
    }
    pub fn clock_log(&self, gpu_id: u32) -> Option<&ClockLog> {
        Some(&self.clock_logs[self.slot_of_gpu(gpu_id)?])
    }
    pub fn clock_log_mut(&mut self, gpu_id: u32) -> Option<&mut ClockLog> {
        let slot = self.slot_of_gpu(gpu_id)?;
        Some(&mut self.clock_logs[slot])
    }
    fn slot_of_gpu(&self, gpu_id: u32) -> Option<usize> {
        self.gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
    }
    pub fn set_facts(&mut self, gpu_id: u32, facts: GpuFacts) -> Result<(), i32> {
        let gpu = self
            .gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .ok_or(ENOENT)?;
        gpu.facts = Some(facts);
        Ok(())
    }
    /// Attempts to refresh every GPU currently in `CeState::Invalidated` via `read_words`,
    /// returning `true` if any registered GPU (active or parked) still remains invalidated.
    pub fn refresh_invalidated_ce(
        &mut self,
        mut read_words: impl FnMut(u32) -> Option<[u32; 11]>,
    ) -> bool {
        let mut any_remaining = false;
        for gpu in self.gpus.iter_mut().flatten() {
            let gpu_id = gpu.card.gpu_id;
            let Some(facts) = gpu.facts.as_mut() else {
                continue;
            };
            if facts.ce != super::gpu::CeState::Invalidated {
                continue;
            }
            if let Some(mapping) = read_words(gpu_id).and_then(|words| {
                super::providers::kernel_ce::CeMapping::from_registers_for_arch(
                    facts.arch(),
                    &words,
                )
            }) {
                facts.ce = super::gpu::CeState::Loaded(mapping);
            } else {
                any_remaining = true;
            }
        }
        any_remaining
    }
    /// Marks a single registered GPU's CE mapping as `Invalidated` so the next refresh
    /// reconciles its published mapping from live BAR0 CE registers.
    pub fn invalidate_ce_for_gpu(&mut self, gpu_id: u32) {
        if let Some(facts) = self.facts_mut(gpu_id) {
            facts.ce = super::gpu::CeState::Invalidated;
        }
    }
    /// At a runtime start of `gpu_id` without NVLink training: a GV100's published CE map
    /// belongs to the runtime that read it, and this start's bring-up may have installed a
    /// different one (record 0, or the 1:1 fallback when MINION is not ready). A `Loaded` map
    /// is marked `Invalidated` so the caller's [`Self::refresh_invalidated_ce`] re-reads it
    /// from the live registers; if that read fails it stays `Invalidated`, which blocks the CE
    /// queries and copy-class admission instead of serving the earlier runtime's map. Other
    /// chips keep their board map, and a map not loaded yet is left to the attach read.
    /// Returns whether the GPU's CE map now needs that refresh.
    pub fn invalidate_gv100_ce_from_earlier_runtime(&mut self, gpu_id: u32) -> bool {
        let Some(facts) = self.facts_mut(gpu_id) else {
            return false;
        };
        if facts.arch()[0] == 0x140 && matches!(facts.ce, super::gpu::CeState::Loaded(_)) {
            facts.ce = super::gpu::CeState::Invalidated;
        }
        facts.ce == super::gpu::CeState::Invalidated
    }
    /// The runtime of `gpu_id` has ended, or the GPU was removed: its NVLinks are down, and so is
    /// the other end of each on the GPUs that were linked to it. A link between two other GPUs
    /// stays. Stock's unload also marks the other end as disconnected (`_nv042086rm`) and sets the
    /// other GPU's link mask to this one to 0 (`_nv041934rm`). The link state then read as down is
    /// stock divergence SD-164.
    ///
    /// `active_nvlink_mask` only selects the copy engine caps. The stopped GV100 starts again with
    /// a CE map without NVLink, so its mask goes. The other GPUs keep theirs, because their CE map
    /// stays as it was programmed, as on stock. A GP100 keeps the mask it read at its first open.
    pub fn drop_nvlinks_of(&mut self, gpu_id: u32) {
        for gpu in self.gpus.iter_mut().flatten() {
            let own = gpu.card.gpu_id == gpu_id;
            let Some(facts) = gpu.facts.as_mut() else {
                continue;
            };
            for link in facts.nvlink_links.iter_mut() {
                if own || (link.active && link.remote_gpu_id == gpu_id) {
                    *link = crate::gpu::nvlink::NvlinkLiveLinkInfo::default();
                }
            }
            if own && facts.arch()[0] == 0x140 {
                facts.active_nvlink_mask = 0;
            }
        }
    }
    /// Returns `true` if any registered GPU (active or parked) currently has
    /// `CeState::Invalidated`.
    pub fn any_ce_invalidated(&self) -> bool {
        self.gpus
            .iter()
            .flatten()
            .filter_map(|gpu| gpu.facts.as_ref())
            .any(|f| f.ce == super::gpu::CeState::Invalidated)
    }
    /// GPU ID of an attached GPU instance (`device_id` in class `0x80` alloc params).
    pub fn gpu_id_of_instance(&self, instance: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.attached.is_some_and(|a| a.gpu_instance == instance))
            .map(|gpu| gpu.card.gpu_id)
    }
    /// GPU instance of an attached GPU.
    pub fn instance_of(&self, gpu_id: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.attached)
            .map(|attached| attached.gpu_instance)
    }
    pub fn gpu_id_of_minor(&self, minor: u32) -> Option<u32> {
        self.gpu_of_minor(minor).map(|gpu| gpu.card.gpu_id)
    }
    pub fn minor_of(&self, gpu_id: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.minor_number)
    }
    /// Finds a GPU by PCI address: the `nv_get_adapter_state(domain, bus, slot)` lookup
    /// of the original (nv.c:4925), which walks its adapter list comparing `pci_info`.
    pub fn find_by_pci(&self, domain: u32, bus: u8, slot: u8) -> Option<&Gpu> {
        self.gpus.iter().flatten().find(|gpu| {
            gpu.card.pci_info.domain == domain
                && gpu.card.pci_info.bus == bus
                && gpu.card.pci_info.slot == slot
        })
    }
    /// Finds a GPU by its 16-byte UUID, returning `(minor_number, gpu_id)`.
    pub fn find_by_uuid(&self, uuid: &[u8; 16]) -> Option<(u32, u32)> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.facts.as_ref().is_some_and(|f| &f.uuid == uuid))
            .map(|gpu| (gpu.card.minor_number, gpu.card.gpu_id))
    }
    /// PCI BAR0 physical base address of a GPU, if present and non-zero.
    pub fn bar0_phys(&self, gpu_id: u32) -> Option<u64> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.reg_address)
            .filter(|&addr| addr != 0)
    }
    /// PCI BAR1 physical base address of a GPU, if present and non-zero.
    pub fn bar1_phys(&self, gpu_id: u32) -> Option<u64> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.fb_address)
            .filter(|&addr| addr != 0)
    }

    pub fn set_gpu_short_name(&mut self, gpu_id: u32, short_name: &[u8; 64]) {
        if let Some(slot) = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
        {
            let mut i = 0usize;
            while i < 64 {
                self.short_names[slot][i] = core::hint::black_box(short_name[i]);
                i += 1;
            }
        }
    }

    pub fn gpu_short_name(&self, gpu_id: u32) -> [u8; 64] {
        let mut out = [0u8; 64];
        if let Some(slot) = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
        {
            let mut i = 0usize;
            while i < 64 {
                out[i] = core::hint::black_box(self.short_names[slot][i]);
                i += 1;
            }
        }
        out
    }

    pub fn rusd_poll_dirty(&self, gpu_id: u32) -> bool {
        self.gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
            .is_some_and(|slot| self.rusd_poll_dirty[slot])
    }

    pub fn set_rusd_poll_dirty(&mut self, gpu_id: u32, dirty: bool) {
        if let Some(slot) = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
        {
            self.rusd_poll_dirty[slot] = dirty;
        }
    }
}

impl Default for GpuTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemView for GpuTable {
    fn probed(&self, index: usize) -> Option<ProbedGpu> {
        self.nth(index).map(|gpu| ProbedGpu {
            gpu_id: gpu.card.gpu_id,
            extra: gpu.extra,
            excluded: gpu.excluded,
        })
    }
    fn attached(&self, index: usize) -> Option<AttachedGpu> {
        // The index-th attached GPU in ascending GPU-instance order.
        let mut floor: Option<u32> = None;
        let mut found = None;
        for _ in 0..=index {
            found = self
                .gpus
                .iter()
                .flatten()
                .filter_map(|gpu| gpu.attached)
                .filter(|gpu| floor.is_none_or(|floor| gpu.gpu_instance > floor))
                .min_by_key(|gpu| gpu.gpu_instance);
            floor = Some(found?.gpu_instance);
        }
        found
    }
    fn imex_channel_count(&self) -> u32 {
        // The serving path never assigns `imex_channels` (it stays at the
        // hardwired 0 from `GpuTable::new`), which made the 580-path
        // GET_FEATURES reply report IMEX unavailable. Source the count from
        // the active profile's `NVreg_ImexChannelCount` default instead --
        // the same source `imex_channel_count_gmc()` reads on the Gmc path.
        // A nonzero stored value (test fixtures) still wins.
        if self.imex_channels != 0 {
            self.imex_channels
        } else {
            crate::profile::current().defaults.imex_channel_count
        }
    }
    fn cpu_info(&self) -> Option<HostCpuInfo> {
        self.props.cpu_info_valid.then_some(self.props.cpu_info)
    }
    fn memop(&self) -> bool {
        self.props.memop
    }
    fn force_p2p(&self) -> u32 {
        self.force_p2p
    }
    fn pcie_p2p_allowed(&self, gpu_a: u32, gpu_b: u32) -> bool {
        self.pcie_p2p_allowed_pair(gpu_a, gpu_b)
    }
    fn nvlink_link_mask(&self, local_gpu: u32, remote_gpu: u32) -> u8 {
        let Some(gpu) = self
            .gpus
            .iter()
            .flatten()
            .find(|g| g.card.gpu_id == local_gpu)
        else {
            return 0;
        };
        let Some(facts) = gpu.facts.as_ref() else {
            return 0;
        };
        let mut mask = 0u8;
        for (idx, link) in facts.nvlink_links.iter().enumerate() {
            if link.active && link.remote_gpu_id == remote_gpu {
                mask |= 1u8 << idx;
            }
        }
        mask
    }
    fn fabric(&self) -> [bool; 3] {
        self.props.fabric
    }
    fn pci_info(&self, gpu_id: u32) -> Option<(u32, u16, u16)> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| {
                (
                    gpu.card.pci_info.domain,
                    u16::from(gpu.card.pci_info.bus),
                    u16::from(gpu.card.pci_info.slot),
                )
            })
    }
}

impl CardInventory for GpuTable {
    fn registered_count(&self) -> usize {
        self.len()
    }
    fn card(&self, index: usize) -> Option<InventoryCard> {
        self.nth(index).map(|gpu| InventoryCard {
            excluded: gpu.excluded,
            info: gpu.card,
        })
    }
}

/// `NV_ESC_SYS_PARAMS` (nv.c): 8 bytes; the first caller's memory block size is kept and a
/// later different value is refused with EBUSY. The block is returned unchanged.
pub fn sys_params(latched: &mut u64, bytes: &[u8]) -> i32 {
    let Ok(raw) = <[u8; 8]>::try_from(bytes) else {
        return EINVAL;
    };
    let size = u64::from_le_bytes(raw);
    if *latched == 0 {
        *latched = size;
        0
    } else if *latched == size {
        0
    } else {
        EBUSY
    }
}

/// `NV_ESC_WAIT_OPEN_COMPLETE` (`0xda`, `nv.c:2448`): 8 bytes (`rc: i32`, `adapterStatus: u32`).
/// Allowed on both control and device nodes; open is synchronous here, so both fields are 0.
pub fn wait_open_complete(bytes: &mut [u8]) -> i32 {
    if bytes.len() != 8 {
        return EINVAL;
    }
    bytes[0..4].copy_from_slice(&0i32.to_le_bytes());
    bytes[4..8].copy_from_slice(&0u32.to_le_bytes());
    0
}

/// `NV_ESC_NUMA_INFO` (`0xd7`, `nv.c:2626` -> `rm_get_gpu_numa_info`): 560 bytes (`0x230`),
/// device node only. On non-ATS x86_64 GV100: `nid = -1`, `status = 0` (DISABLED),
/// `memblock_size` from `ESC_SYS_PARAMS`, `numa_mem_addr = 0`, `numa_mem_size = 0`,
/// `use_auto_online = 0`, `offline_addresses.numEntries = 0`.
pub fn numa_info(memblock_size: u64, bytes: &mut [u8]) -> i32 {
    if bytes.len() != 0x230 {
        return EINVAL;
    }
    let num_entries = u32::from_le_bytes(bytes[0x228..0x22c].try_into().unwrap());
    if num_entries > 64 {
        return EBUSY;
    }
    bytes[0x00..0x04].copy_from_slice(&(-1i32).to_le_bytes());
    bytes[0x04..0x08].copy_from_slice(&0i32.to_le_bytes());
    bytes[0x08..0x10].copy_from_slice(&memblock_size.to_le_bytes());
    bytes[0x10..0x18].copy_from_slice(&0u64.to_le_bytes());
    bytes[0x18..0x20].copy_from_slice(&0u64.to_le_bytes());
    bytes[0x20] = 0;
    bytes[0x228..0x22c].copy_from_slice(&0u32.to_le_bytes());
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_abi::PciInfo;
    #[test]
    fn gb20b_id_info_reports_integrated_memory_across_open() {
        use crate::rmapi::client::{id_info, id_info_v2};
        use crate::rmapi::gpu::GpuFacts;
        use crate::rmapi::status;
        let mut table = GpuTable::new();
        let mut card = card(1, 0);
        card.fb_size = 0;
        card.fb_address = 0;
        card.pci_info.device_id = 0x2e12;
        table
            .add(Gpu {
                card,
                extra: 0,
                excluded: false,
                attached: None,
                opens: 0,
                facts: Some(GpuFacts::new(0x1bb0_00a1, 0x2e12_10de, 0x10de, 0xa1)),
            })
            .unwrap();
        let check = |table: &GpuTable, expected: u32| {
            let mut legacy = [0u8; 40];
            let mut v2 = [0u8; 32];
            legacy[..4].copy_from_slice(&0x100u32.to_le_bytes());
            v2[..4].copy_from_slice(&legacy[..4]);
            assert_eq!(id_info(table, &mut legacy), status::OK);
            assert_eq!(id_info_v2(table, &mut v2), status::OK);
            assert_eq!(legacy[4..8], expected.to_le_bytes());
            assert_eq!(v2[4..8], expected.to_le_bytes());
        };
        table.open(0).unwrap();
        table.set_in_use(0x100, true);
        check(&table, 1);
        table.set_zero_fb(0x100, Some(true));
        check(&table, 0x1a1);
        table.release(0);
        table.open(0).unwrap();
        check(&table, 0x1a0);
        table.set_zero_fb(0x100, Some(false));
        check(&table, 0x120);
        table.set_zero_fb(0x100, None);
        check(&table, 0);
    }
    pub fn card(bus: u8, minor: u32) -> CardInfo {
        CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: u32::from(bus) << 8,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        }
    }
    /// [OGKM 615] `gpuSetExternalKernelClientCount_IMPL` (`gpu_rmapi.c:43-56`): the count follows each take and
    /// release, never goes below zero, and starts again at zero for a GPU added in a freed slot.
    #[test]
    fn external_kernel_clients_follow_takes_and_releases() {
        let mut table = GpuTable::new();
        let gpu = |bus, minor| Gpu {
            card: card(bus, minor),
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        };
        assert_eq!(table.add(gpu(0x01, 0)), Ok(0));
        assert_eq!(table.add(gpu(0x02, 1)), Ok(1));
        assert_eq!(table.set_external_kernel_client(0, true), Ok(()));
        assert_eq!(table.set_external_kernel_client(0, true), Ok(()));
        assert_eq!(table.external_kernel_clients(0x100), 2);
        assert_eq!(table.external_kernel_clients(0x200), 0);
        assert_eq!(table.set_external_kernel_client(0, false), Ok(()));
        assert_eq!(table.set_external_kernel_client(0, false), Ok(()));
        assert_eq!(table.set_external_kernel_client(0, false), Err(EINVAL));
        assert_eq!(table.external_kernel_clients(0x100), 0);
        assert_eq!(table.set_external_kernel_client(7, true), Err(ENOENT));
        assert_eq!(table.external_kernel_clients(0xdead), 0);
        assert_eq!(table.set_external_kernel_client(1, true), Ok(()));
        assert_eq!(table.remove(0x200), Ok(()));
        assert_eq!(table.add(gpu(0x03, 2)), Ok(1));
        assert_eq!(table.external_kernel_clients(0x300), 0);
    }
    #[test]
    fn table_keeps_probe_order() {
        let mut table = GpuTable::new();
        for (index, bus) in [0xb3u8, 0x1a, 0x3d].into_iter().enumerate() {
            let gpu = Gpu {
                card: card(bus, index as u32),
                extra: 0,
                excluded: false,
                attached: None,
                facts: None,
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(index));
            assert_eq!(table.add(gpu), Err(EBUSY));
        }
        assert_eq!(table.probed(1).unwrap().gpu_id, 0x1a00);
        assert_eq!(table.remove(0x1a00), Ok(()));
        assert_eq!(table.remove(0x1a00), Err(ENOENT));
        assert_eq!(table.probed(1).unwrap().gpu_id, 0x3d00);
        assert!(table.probed(2).is_none());
        assert!(table.attached(0).is_none());
        let mut bytes = [0xa5u8; 144];
        assert_eq!(crate::inventory::card_info(&mut bytes, &table), 0);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[8], 0xb3);
        assert_eq!(bytes[72 + 8], 0x3d);
    }
    #[test]
    fn memory_block_size_is_latched() {
        let mut latched = 0;
        assert_eq!(sys_params(&mut latched, &0x8000_0000u64.to_le_bytes()), 0);
        assert_eq!(sys_params(&mut latched, &0x8000_0000u64.to_le_bytes()), 0);
        assert_eq!(
            sys_params(&mut latched, &0x4000_0000u64.to_le_bytes()),
            EBUSY
        );
        assert_eq!(sys_params(&mut latched, &[0; 4]), EINVAL);
    }

    #[test]
    fn duplicate_minor_and_extra_release_are_rejected() {
        let mut table = GpuTable::new();
        let make = |bus, minor| Gpu {
            card: card(bus, minor),
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        };
        assert_eq!(table.add(make(0xb3, 0)), Ok(0));
        assert_eq!(table.add(make(0x1a, 0)), Err(EBUSY));
        assert_eq!(table.release(0), None);
        assert_eq!(table.open(0), Ok(()));
        assert_eq!(table.release(0), Some(0xb300));
        assert_eq!(table.release(0), None);
    }

    #[test]
    fn last_open_is_the_release_that_detaches() {
        let mut table = GpuTable::new();
        let gpu = Gpu {
            card: card(0xb3, 0),
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        };
        assert_eq!(table.add(gpu), Ok(0));
        assert_eq!(
            (table.last_open_gpu(0), table.last_open_gpu(1)),
            (None, None)
        );
        assert_eq!((table.open(0), table.open(0)), (Ok(()), Ok(())));
        assert_eq!(table.last_open_gpu(0), None);
        assert_eq!(table.release(0), None);
        assert_eq!(table.last_open_gpu(0), Some(0xb300));
        assert_eq!(table.release(0), Some(0xb300));
        assert_eq!(table.last_open_gpu(0), None);
    }

    /// Stock 580.178.04 on a Tesla P100 PCIe (10de:15f8): `sliStatus` 0x40 (GPU not
    /// supported) in 0x205 (+0x10) and 0x202 (+0x18). GV100 and GP102 keep 0.
    #[test]
    fn gp100_sli_status_is_gpu_not_supported() {
        use crate::rmapi::client::{id_info, id_info_v2};
        use crate::rmapi::status;
        let sli = |boot0: u32, pci: u32| {
            let mut table = GpuTable::new();
            let gpu = Gpu {
                card: card(0xb3, 0),
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(GpuFacts::new(boot0, pci, 0x118f_10de, 0xa1)),
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(0));
            assert_eq!(table.open(0), Ok(()));
            let mut v2 = [0u8; 32];
            v2[0..4].copy_from_slice(&0xb300u32.to_le_bytes());
            assert_eq!(id_info_v2(&table, &mut v2), status::OK);
            let mut v1 = [0u8; 40];
            v1[0..4].copy_from_slice(&0xb300u32.to_le_bytes());
            assert_eq!(id_info(&table, &mut v1), status::OK);
            let word = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            (word(&v2, 0x10), word(&v1, 0x18))
        };
        assert_eq!(sli(0x1300_00a1, 0x15f8_10de), (0x40, 0x40));
        assert_eq!(sli(0x1400_00a1, 0x1db5_10de), (0, 0));
        assert_eq!(sli(0x1320_00a1, 0x1b06_10de), (0, 0));
    }

    #[test]
    fn parked_invalidated_ce_gpu_stays_tracked_and_recovers_on_reactivation() {
        use super::super::gpu::CeState;
        let mut table = GpuTable::new();
        for (minor, bus) in [(0u32, 0x04u8), (1u32, 0x06u8)] {
            let mut facts = GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1);
            facts.ce = CeState::Invalidated;
            let gpu = Gpu {
                card: card(bus, minor),
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(minor as usize));
        }
        assert!(table.any_ce_invalidated());

        // Minimal valid GV100 CE register snapshot: PCE_MAP = 0x1, GRCE_CONFIG = 0,
        // PCE2LCE_CONFIG0 = 0x0 (PCE0 -> LCE0).
        let valid_words = [0x1u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

        // GPU 0 (0x0400) is active and refreshes; GPU 1 (0x0600) is parked (returns None).
        let still_invalidated =
            table.refresh_invalidated_ce(|gid| (gid == 0x0400).then_some(valid_words));
        assert!(still_invalidated);
        assert!(table.any_ce_invalidated());
        assert!(matches!(
            table.facts(0x0400).unwrap().ce,
            CeState::Loaded(_)
        ));
        assert_eq!(table.facts(0x0600).unwrap().ce, CeState::Invalidated);

        // Once GPU 1 reactivates, only GPU 1 is queried and recovers; flag clears cleanly.
        let mut queried = [0u32; 2];
        let mut qn = 0usize;
        let still_invalidated = table.refresh_invalidated_ce(|gid| {
            queried[qn] = gid;
            qn += 1;
            Some(valid_words)
        });
        assert!(!still_invalidated);
        assert!(!table.any_ce_invalidated());
        assert_eq!(&queried[..qn], &[0x0600]);
        assert!(matches!(
            table.facts(0x0600).unwrap().ce,
            CeState::Loaded(_)
        ));
    }

    /// A GV100 restarted without NVLink training does not keep the CE map an earlier runtime
    /// published: it is re-read from the live registers, or stays `Invalidated` if that read
    /// fails (#500). Other chips and a map not loaded yet are left alone.
    #[test]
    fn gv100_ce_map_from_an_earlier_runtime_is_reread_on_start() {
        use super::super::gpu::CeState;
        use super::super::providers::kernel_ce::CeMapping;
        let mut table = GpuTable::new();
        let record0 =
            CeMapping::from_registers(&[0xf, 2, 3, 0, 1, 0xf, 0xf, 0xf, 0xf, 0, 0]).unwrap();
        for (minor, bus, boot0) in [(0u32, 0x04u8, 0x1400_00a1u32), (1, 0x06, 0x1300_00a1)] {
            let mut facts = GpuFacts::new(boot0, 0x1db5_10de, 0x1249_10de, 0xa1);
            facts.ce = CeState::Loaded(record0);
            let gpu = Gpu {
                card: card(bus, minor),
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(minor as usize));
        }
        // The earlier runtime published record 0; this start's bring-up wrote the 1:1 map.
        let one_to_one = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0];
        assert!(table.invalidate_gv100_ce_from_earlier_runtime(0x0400));
        assert!(!table.refresh_invalidated_ce(|_| Some(one_to_one)));
        let CeState::Loaded(now) = table.facts(0x0400).unwrap().ce else {
            panic!("GV100 map not re-read");
        };
        assert_eq!(now.pce_mask_for_lce(2), 0x4);
        assert_eq!(record0.pce_mask_for_lce(2), 0x2);

        // A failed read keeps it `Invalidated`, never the earlier map.
        assert!(table.invalidate_gv100_ce_from_earlier_runtime(0x0400));
        assert!(table.refresh_invalidated_ce(|_| None));
        assert_eq!(table.facts(0x0400).unwrap().ce, CeState::Invalidated);

        // Another chip keeps its map; a map not loaded yet is left to the attach read.
        assert!(!table.invalidate_gv100_ce_from_earlier_runtime(0x0600));
        assert_eq!(table.facts(0x0600).unwrap().ce, CeState::Loaded(record0));
        table.facts_mut(0x0400).unwrap().ce = CeState::NotLoaded;
        assert!(!table.invalidate_gv100_ce_from_earlier_runtime(0x0400));
        assert_eq!(table.facts(0x0400).unwrap().ce, CeState::NotLoaded);
        assert!(!table.invalidate_gv100_ce_from_earlier_runtime(0x9900));
    }

    /// Four GPUs, A to D: A is linked to B and C, B also to C, and D is a GP100 on its own.
    #[test]
    fn only_the_nvlinks_of_the_stopped_gpu_go_down() {
        use crate::gpu::nvlink::NvlinkLiveLinkInfo;
        const A: u32 = 0x0400;
        const B: u32 = 0x0500;
        const C: u32 = 0x0600;
        const D: u32 = 0x0700;
        let to = |remote_gpu_id: u32, remote_link: u8| NvlinkLiveLinkInfo {
            active: true,
            remote_gpu_id,
            remote_link,
        };
        let down = NvlinkLiveLinkInfo::default();
        let mut table = GpuTable::new();
        for (minor, (boot0, links, mask)) in [
            (
                0x1400_00a1u32,
                [to(B, 0), to(B, 1), to(C, 5), down, down, down],
                0x07u32,
            ),
            (
                0x1400_00a1,
                [to(A, 0), to(A, 1), to(C, 3), down, down, down],
                0x07,
            ),
            (
                0x1400_00a1,
                [down, down, down, to(B, 2), down, to(A, 2)],
                0x28,
            ),
            (0x1300_00a1, [down; 6], 0x0f),
        ]
        .into_iter()
        .enumerate()
        {
            let mut facts = GpuFacts::new(boot0, 0x1db5_10de, 0x1249_10de, 0xa1);
            facts.nvlink_links = links;
            facts.active_nvlink_mask = mask;
            let gpu = Gpu {
                card: card(0x04 + minor as u8, minor as u32),
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(minor));
        }
        let state = |table: &GpuTable, gpu_id: u32| {
            let facts = table.facts(gpu_id).unwrap();
            (facts.nvlink_links, facts.active_nvlink_mask)
        };
        let before_d = state(&table, D);

        table.drop_nvlinks_of(A);
        assert_eq!(state(&table, A), ([down; 6], 0));
        assert_eq!(
            state(&table, B),
            ([down, down, to(C, 3), down, down, down], 0x07)
        );
        assert_eq!(
            state(&table, C),
            ([down, down, down, to(B, 2), down, down], 0x28)
        );
        assert_eq!(state(&table, D), before_d);

        // The GP100 keeps its mask, and an unknown GPU changes nothing.
        table.drop_nvlinks_of(D);
        table.drop_nvlinks_of(0x9900);
        assert_eq!(state(&table, D), before_d);
        assert_eq!(table.nvlink_link_mask(B, C), 0x04);
        assert_eq!(table.nvlink_link_mask(C, B), 0x08);

        // B was removed: it has no facts any more, and C still loses its end.
        table.remove(B).unwrap();
        table.drop_nvlinks_of(B);
        assert_eq!(state(&table, C), ([down; 6], 0x28));
    }

    /// Deferred modeset VRAM frees from a removed GPU instance must never match or free
    /// an allocation belonging to a reprobed GPU instance that reused the same `gpu_id`,
    /// even if the 32-bit handle value is reused (#1525).
    #[test]
    fn modeset_vram_token_rejects_deferred_free_after_reprobe() {
        let mut table = GpuTable::new();
        let make_gpu = |bus: u8, minor: u32| Gpu {
            card: card(bus, minor),
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        };
        let gpu_id = 0x0400u32;
        assert_eq!(table.add(make_gpu(0x04, 0)), Ok(0));
        let gen1 = table.instance_gen(gpu_id).expect("gen1 assigned");
        assert_ne!(gen1, 0);

        let handle = 42u32;
        let token1 = GpuTable::encode_modeset_vram_token(gen1, handle);
        assert_eq!(
            table.modeset_vram_token_matches(gpu_id, gpu_id, token1),
            Some(handle)
        );
        // Wildcard gpu_id=0 still matches while instance 1 is live.
        assert_eq!(
            table.modeset_vram_token_matches(0, gpu_id, token1),
            Some(handle)
        );

        // Remove GPU: retire MODESET_VRAM_CLIENT objects, clear instance_gen, and verify
        // VRAM occupancy returns to 0 while deferred frees are rejected.
        let mut mem: super::super::memory::Table = super::super::memory::Table::new();
        let modeset_client = 0xc1d0_f000u32;
        mem.insert(super::super::memory::Object {
            client: modeset_client,
            handle,
            gpu: gpu_id,
            size: 0x10_0000,
            backing: super::super::memory::Backing::Video {
                offset: 0x10_0000,
                bytes: 0x10_0000,
                page: 0x1000,
                pte_kind: 0,
                scatter_id: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .expect("insert gen1 modeset vram");
        assert_eq!(mem.video_allocated_bytes(gpu_id), Ok(0x10_0000));
        mem.remove_client_gpu(&mut super::super::memory::NoOs, modeset_client, gpu_id);
        assert_eq!(mem.video_allocated_bytes(gpu_id), Ok(0));
        assert!(mem.find(modeset_client, handle).is_none());

        assert_eq!(table.remove(gpu_id), Ok(()));
        assert_eq!(table.instance_gen(gpu_id), None);
        assert_eq!(
            table.modeset_vram_token_matches(gpu_id, gpu_id, token1),
            None
        );

        // Reprobe GPU at the exact same gpu_id (BDF) and minor.
        assert_eq!(table.add(make_gpu(0x04, 0)), Ok(0));
        let gen2 = table.instance_gen(gpu_id).expect("gen2 assigned");
        assert_ne!(gen2, gen1);

        // Reprobed GPU allocates a new modeset VRAM object reusing the same 32-bit handle.
        mem.insert(super::super::memory::Object {
            client: modeset_client,
            handle,
            gpu: gpu_id,
            size: 0x20_0000,
            backing: super::super::memory::Backing::Video {
                offset: 0x20_0000,
                bytes: 0x20_0000,
                page: 0x1000,
                pte_kind: 0,
                scatter_id: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        })
        .expect("insert gen2 modeset vram");
        assert_eq!(mem.video_allocated_bytes(gpu_id), Ok(0x20_0000));

        // Even with the same handle, the stale token from gen1 must NOT match (neither with
        // explicit gpu_id nor with wildcard gpu_id=0), leaving gen2's allocation intact.
        assert_eq!(
            table.modeset_vram_token_matches(gpu_id, gpu_id, token1),
            None
        );
        assert_eq!(table.modeset_vram_token_matches(0, gpu_id, token1), None);
        assert!(mem.find(modeset_client, handle).is_some());

        // A token issued for gen2 matches normally.
        let token2 = GpuTable::encode_modeset_vram_token(gen2, handle);
        assert_eq!(
            table.modeset_vram_token_matches(gpu_id, gpu_id, token2),
            Some(handle)
        );
        // Zero generation or zero handle tokens are always rejected.
        assert_eq!(
            table.modeset_vram_token_matches(
                gpu_id,
                gpu_id,
                GpuTable::encode_modeset_vram_token(0, handle)
            ),
            None
        );
        assert_eq!(
            table.modeset_vram_token_matches(
                gpu_id,
                gpu_id,
                GpuTable::encode_modeset_vram_token(gen2, 0)
            ),
            None
        );
    }
}
