//! Chain-of-trust (`COTv2`) boot of the GSP-FMC on Blackwell 2 (`GB20x` via FSP, `GB20B`/`GB20C` via SEC2).
//!
//! On these chips the CPU cannot start the GSP's RISC-V core itself: `kfspGspFmcIsEnforced` /
//! `ksec2GspFmcIsEnforced` is always true on silicon, so the GSP-FMC image, its SHA-384 hash,
//! public key and signature go to FSP (`GB202..GB207`) or SEC2 (`GB20B`/`GB20C`) in one
//! `NVDM_TYPE_COT` message, which authenticates and starts it (`kgspBootstrap_GH100`,
//! `kfspSendBootCommands_GH100`, `ksec2SendBootCommands_GB20B`). The FMC then builds WPR2 and
//! starts GSP-RM from the `GSP_FMC_BOOT_PARAMS` it was given.
//!
//! Register offsets and message layouts are the published ones of open-gpu-kernel-modules 580.126.09 /
//! 580.178.04 (MIT): `dev_fsp_pri.h`, `dev_therm_addendum.h`, `fsp_mctp_format.h`, `fsp_nvdm_format.h`,
//! `kern_fsp_cot_payload.h`, `gb20b/dev_sec_pri.h`, `gb20b/dev_boot.h`, `sec2_nvdm_format.h`,
//! `kernel_sec2_gb20b.c`, `g_kernel_sec2_nvoc.c`, and `gspifpub.h`.

use super::ga10x_gsp::{copy, rd32, span, span_mut, wr32, wr64, zero, Error, Result};
use super::gsp_boot::riscv_reg::NV_PGSP_FALCON_HWCFG2;
use super::gsp_boot::GspFirmwareChipFamily;
use super::gsp_rpc::mctp_create_nvdm_header;
use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE` (`dev_therm_addendum.h`, GB202).
const THERM_FSP_BOOT_COMPLETE: u32 = 0x00ad_00bc;
const FSP_BOOT_SUCCESS: u32 = 0xff;
/// `NV_PMC_SCRATCH_RESET_PLUS_2` (`published/blackwell/gb20b/dev_boot.h`, `kernel_sec2_gb20b.c`).
const PMC_SCRATCH_RESET_PLUS_2: u32 = 0x0000_05e0;
/// Channel 0 belongs to RM: `NV_PFSP_EMEMC/EMEMD/QUEUE_HEAD/QUEUE_TAIL/MSGQ_HEAD/MSGQ_TAIL(0)`.
const EMEMC: u32 = 0x008f_2ac0;
const EMEMD: u32 = 0x008f_2ac4;
const QUEUE_HEAD: u32 = 0x008f_2c00;
const QUEUE_TAIL: u32 = 0x008f_2c04;
const MSGQ_HEAD: u32 = 0x008f_2c80;
const MSGQ_TAIL: u32 = 0x008f_2c84;
/// Channel 0 on `GB20B`/`GB20C` SEC2 (`published/blackwell/gb20b/dev_sec_pri.h`).
const SEC2_EMEMC: u32 = 0x0084_0ac0;
const SEC2_EMEMD: u32 = 0x0084_0ac4;
const SEC2_QUEUE_HEAD: u32 = 0x0084_0c00;
const SEC2_QUEUE_TAIL: u32 = 0x0084_0c04;
const SEC2_MSGQ_HEAD: u32 = 0x0084_0c80;
const SEC2_MSGQ_TAIL: u32 = 0x0084_0c84;
const EMEMC_AINCW: u32 = 1 << 24;
const EMEMC_AINCR: u32 = 1 << 25;
/// `NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2(0..3)`: the FSP's own error state.
pub const SCRATCH_GROUP_2: u32 = 0x008f_0320;
/// `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (GB10B, GB20x, GB20B): the address itself, not shifted.
const FBHUB0_FLUSH_SYSMEM_LO: u32 = 0x008a_1d58;
const FBHUB0_FLUSH_SYSMEM_HI: u32 = 0x008a_1d5c;

/// Register set for one RM chain-of-trust EMEM channel (FSP on `GB20x`, SEC2 on `GB20B`/`GB20C`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CotChannel {
    pub boot_complete_reg: u32,
    pub boot_complete_val: u32,
    pub ememc: u32,
    pub ememd: u32,
    pub queue_head: u32,
    pub queue_tail: u32,
    pub msgq_head: u32,
    pub msgq_tail: u32,
    pub scratch_group_2: Option<u32>,
}

/// FSP RM channel 0 (`GB202..GB207`).
pub const FSP_CHANNEL: CotChannel = CotChannel {
    boot_complete_reg: THERM_FSP_BOOT_COMPLETE,
    boot_complete_val: FSP_BOOT_SUCCESS,
    ememc: EMEMC,
    ememd: EMEMD,
    queue_head: QUEUE_HEAD,
    queue_tail: QUEUE_TAIL,
    msgq_head: MSGQ_HEAD,
    msgq_tail: MSGQ_TAIL,
    scratch_group_2: Some(SCRATCH_GROUP_2),
};

/// SEC2 RM channel 0 (`GB20B`/`GB20C`, `kernel_sec2_gb20b.c`).
pub const SEC2_GB20B_CHANNEL: CotChannel = CotChannel {
    boot_complete_reg: PMC_SCRATCH_RESET_PLUS_2,
    boot_complete_val: FSP_BOOT_SUCCESS,
    ememc: SEC2_EMEMC,
    ememd: SEC2_EMEMD,
    queue_head: SEC2_QUEUE_HEAD,
    queue_tail: SEC2_QUEUE_TAIL,
    msgq_head: SEC2_MSGQ_HEAD,
    msgq_tail: SEC2_MSGQ_TAIL,
    scratch_group_2: None,
};

/// `FSP_EMEM_CHANNEL_RM_SIZE`.
const CHANNEL_BYTES: usize = 1024;
/// MCTP header: SOM | EOM, SEID 0, sequence 0 (one packet).
const MCTP_SINGLE_PACKET: u32 = 0xc000_0000;
const NVDM_TYPE_COT: u8 = 0x14;
const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;

/// `sizeof(NVDM_PAYLOAD_COT)` (packed).
const COT_BYTES: usize = 860;
/// The chain-of-trust packet: MCTP header, NVDM header, `NVDM_PAYLOAD_COT`.
pub const COT_PACKET_BYTES: usize = 8 + COT_BYTES;
/// `cotPayloadVersion` on every Blackwell chip.
const COT_VERSION: u32 = 2;
const HASH_BYTES: usize = 48;
const PUBLIC_KEY_BYTES: usize = 97;
const SIGNATURE_BYTES: usize = 96;
/// RSA-3K key and signature lengths used by `GB20B`/`GB20C` SEC2 COT (`g_kernel_sec2_nvoc.c:472-476`).
const RSA3K_PUBLIC_KEY_BYTES: usize = 384;
const RSA3K_SIGNATURE_BYTES: usize = 384;

/// `sizeof(GSP_FMC_BOOT_PARAMS)` on 580 (`fsp_boot` pre-GMCAPI).
pub const FMC_ARGS_BYTES: usize = 88;
/// `sizeof(GSP_FMC_BOOT_PARAMS)` on 615/620 GMCAPI (`kgspAllocBootArgs_GH100` / `kgspSetupGspFmcArgs_GH100`).
pub const FMC_ARGS_GMC_BYTES: usize = 256;
/// `"FMC "` magic word at `+0x00` of 615/620 `GSP_FMC_BOOT_PARAMS`.
pub const FMC_ARGS_GMC_MAGIC: u32 = 0x2043_4d46;
/// `GSP_DMA_TARGET_COHERENT_SYSTEM`.
const DMA_TARGET_COHERENT_SYSTEM: u32 = 1;

/// `kgspGetFrtsSize_TU102`: 1 MiB, also on GB20x.
pub const FRTS_BYTES: u32 = 0x10_0000;
/// `memmgrGetFBEndReserveSizeEstimate_GB100`.
const FB_END_RESERVE: u64 = 0x22_0000;

/// Chips whose GSP-FMC is started by the FSP through this module: GB20x only. GH100 and GB10x use the same mailbox, with
/// another boot-complete register, other key sizes (GH100) and another sysmem flush register. Neither has been tested.
pub const fn boots_through_fsp(family: GspFirmwareChipFamily) -> bool {
    matches!(family, GspFirmwareChipFamily::Gb20x)
}

/// Chips whose GSP-FMC is started by SEC2 `COTv2` (`GB20B`/`GB20C`, `kernel_sec2_gb20b.c`).
pub const fn boots_through_sec2_cot(family: GspFirmwareChipFamily) -> bool {
    matches!(family, GspFirmwareChipFamily::Gb20y)
}

/// Returns the `COTv2` EMEM channel for `family`, or `None` when the chip does not use this transport.
pub const fn cot_channel_for_family(family: GspFirmwareChipFamily) -> Option<CotChannel> {
    match family {
        GspFirmwareChipFamily::Gb20x => Some(FSP_CHANNEL),
        GspFirmwareChipFamily::Gb20y => Some(SEC2_GB20B_CHANNEL),
        _ => None,
    }
}

/// Returns `true` for families that boot GSP-FMC via `NVDM_TYPE_COT` (FSP on `GB20x`, SEC2 on `GB20y`).
pub const fn boots_through_cot(family: GspFirmwareChipFamily) -> bool {
    cot_channel_for_family(family).is_some()
}

const fn fmc_key_sig_sizes(family: GspFirmwareChipFamily) -> Result<(usize, usize)> {
    match family {
        GspFirmwareChipFamily::Gb20x => Ok((PUBLIC_KEY_BYTES, SIGNATURE_BYTES)),
        GspFirmwareChipFamily::Gb20y => Ok((RSA3K_PUBLIC_KEY_BYTES, RSA3K_SIGNATURE_BYTES)),
        _ => Err(Error::Unsupported),
    }
}

/// Distance from the end of FB to the FRTS region on 580, below `kfspPrepareBootCommands_GH100`'s reserve.
pub const fn frts_offset_from_fb_end(pmu_reserved: u64) -> u64 {
    let off = FB_END_RESERVE + pmu_reserved;
    if pmu_reserved == 0 {
        off
    } else {
        (off + 0x1f_ffff) & !0x1f_ffff
    }
}

/// Distance from the end of FB to the FRTS region on 615/620 GMCAPI (`kfspPrepareBootCommands_GH100`:
/// `ALIGN_UP(GH100_VGA_WORKSPACE_SIZE + pmu_reserved, 0x2_0000)`).
pub const fn frts_offset_from_fb_end_gmc(pmu_reserved: u64) -> u64 {
    (0x2_0000 + pmu_reserved + 0x1_ffff) & !0x1_ffff
}

/// The parts of a linux-firmware `fmc-*.bin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmc<'a> {
    pub image: &'a [u8],
    pub hash: &'a [u8],
    pub public_key: &'a [u8],
    pub signature: &'a [u8],
}

/// Byte loop: slice equality lowers to a `bcmp` call.
fn name_is(strings: &[u8], off: usize, want: &[u8]) -> bool {
    let Ok(got) = span(strings, off, want.len() + 1) else {
        return false;
    };
    got[want.len()] == 0 && want.iter().zip(got).all(|(a, b)| a == b)
}

/// Parses the ELF32 container for `family`: sections `image`, `hash`, `publickey` and `signature`.
pub fn parse_fmc_for_family(elf: &[u8], family: GspFirmwareChipFamily) -> Result<Fmc<'_>> {
    let (key_bytes, sig_bytes) = fmc_key_sig_sizes(family)?;
    // ELFCLASS32, little-endian
    if rd32(elf, 0)? != 0x464c_457f || rd32(elf, 4)? & 0xffff != 0x0101 {
        return Err(Error::Unsupported);
    }
    let shoff = rd32(elf, 32)? as usize;
    let shentsize = (rd32(elf, 44)? >> 16) as usize;
    let shnum = (rd32(elf, 48)? & 0xffff) as usize;
    let shstrndx = (rd32(elf, 48)? >> 16) as usize;
    if shentsize < 40 || shstrndx >= shnum {
        return Err(Error::BadLayout);
    }
    let header = |i: usize| -> Result<&[u8]> {
        span(
            elf,
            shoff.checked_add(i * shentsize).ok_or(Error::Truncated)?,
            40,
        )
    };
    let body =
        |h: &[u8]| -> Result<&[u8]> { span(elf, rd32(h, 16)? as usize, rd32(h, 20)? as usize) };
    let strings = body(header(shstrndx)?)?;
    let find = |want: &[u8]| -> Result<&[u8]> {
        for i in 1..shnum {
            let h = header(i)?;
            if name_is(strings, rd32(h, 0)? as usize, want) {
                return body(h);
            }
        }
        Err(Error::BadLayout)
    };
    let fmc = Fmc {
        image: find(b"image")?,
        hash: find(b"hash")?,
        public_key: find(b"publickey")?,
        signature: find(b"signature")?,
    };
    if fmc.image.is_empty()
        || fmc.hash.len() != HASH_BYTES
        || fmc.public_key.len() != key_bytes
        || fmc.signature.len() != sig_bytes
    {
        return Err(Error::BadLayout);
    }
    Ok(fmc)
}

/// Parses a `GB20x` (`ECDSA-P384`) ELF32 FMC container: sections `image`, `hash`, `publickey` and `signature`.
pub fn parse_fmc(elf: &[u8]) -> Result<Fmc<'_>> {
    parse_fmc_for_family(elf, GspFirmwareChipFamily::Gb20x)
}

/// Writes the single-packet `COTv2` message for `family`.
///
/// On `GB20x`, FRTS goes to video memory (`frts_from_fb_end`, `FRTS_BYTES`) and the sysmem copy stays
/// zero (`PDB_PROP_KFSP_DISABLE_FRTS_SYSMEM`). On `GB20y` (`GB20B`/`GB20C`), `ksec2PrepareBootCommands_GB20B`
/// sets both `frtsVidmemOffset` and `frtsVidmemSize` to zero and populates the 384-byte RSA-3K key/signature.
pub fn write_cot_packet_for_family(
    out: &mut [u8],
    family: GspFirmwareChipFamily,
    fmc: &Fmc<'_>,
    fmc_dma: u64,
    args_dma: u64,
    frts_from_fb_end: u64,
) -> Result<()> {
    let (key_bytes, sig_bytes) = fmc_key_sig_sizes(family)?;
    if fmc.hash.len() != HASH_BYTES
        || fmc.public_key.len() != key_bytes
        || fmc.signature.len() != sig_bytes
    {
        return Err(Error::BadLayout);
    }
    let out = span_mut(out, 0, COT_PACKET_BYTES)?;
    zero(out);
    wr32(out, 0, MCTP_SINGLE_PACKET)?;
    wr32(out, 4, mctp_create_nvdm_header(NVDM_TYPE_COT))?;
    let p = span_mut(out, 8, COT_BYTES)?;
    wr32(p, 0, COT_VERSION | (COT_BYTES as u32) << 16)?;
    wr64(p, 4, fmc_dma)?;
    // +12 frtsSysmemOffset, +20 frtsSysmemSize: zero
    if !boots_through_sec2_cot(family) {
        wr64(p, 24, frts_from_fb_end)?;
        wr32(p, 32, FRTS_BYTES)?;
    }
    copy(span_mut(p, 36, HASH_BYTES)?, fmc.hash);
    copy(span_mut(p, 84, key_bytes)?, fmc.public_key);
    copy(span_mut(p, 468, sig_bytes)?, fmc.signature);
    wr64(p, 852, args_dma)
}

/// Turns the message of a normal boot into that of a resume from a system sleep: FRTS is part of what GSP-RM saved, so
/// FSP must not make a new one (`kgspBootstrap_GH100`, boot modes other than normal).
pub fn cot_packet_for_resume(packet: &mut [u8]) -> Result<()> {
    let p = span_mut(packet, 8, COT_BYTES)?;
    wr64(p, 24, 0)?;
    wr32(p, 32, 0)
}

/// Writes the single-packet `GB20x` FSP chain-of-trust message.
pub fn write_cot_packet(
    out: &mut [u8],
    fmc: &Fmc<'_>,
    fmc_dma: u64,
    args_dma: u64,
    frts_from_fb_end: u64,
) -> Result<()> {
    write_cot_packet_for_family(
        out,
        GspFirmwareChipFamily::Gb20x,
        fmc,
        fmc_dma,
        args_dma,
        frts_from_fb_end,
    )
}

/// Writes `GSP_FMC_BOOT_PARAMS` (580 88-byte layout): where the FMC finds `GspFwWprMeta` and where GSP-RM finds its LibOS arguments.
pub fn write_fmc_args(out: &mut [u8], wpr_meta_dma: u64, libos_dma: u64) -> Result<()> {
    let out = span_mut(out, 0, FMC_ARGS_BYTES)?;
    zero(out);
    // bootGspRmParams
    wr32(out, 8, DMA_TARGET_COHERENT_SYSTEM)?;
    wr32(out, 12, 256)?; // sizeof(GspFwWprMeta)
    wr64(out, 16, wpr_meta_dma)?;
    wr32(out, 36, 1)?; // bIsGspRmBoot
                       // gspRmParams
    wr32(out, 40, DMA_TARGET_COHERENT_SYSTEM)?;
    wr64(out, 48, libos_dma)
}

/// Writes `GSP_FMC_BOOT_PARAMS` for 615/620 GMCAPI (`kgspSetupGspFmcArgs_GH100`, 256-byte `"FMC "` layout).
pub fn write_fmc_args_gmc(out: &mut [u8], wpr_meta_dma: u64, libos_dma: u64) -> Result<()> {
    let out = span_mut(out, 0, FMC_ARGS_GMC_BYTES)?;
    zero(out);
    wr32(out, 0x00, FMC_ARGS_GMC_MAGIC)?;
    crate::le::set::u16(out, 0x04, FMC_ARGS_GMC_BYTES as u16);
    // bootGspRmParams
    wr32(out, 0x40, DMA_TARGET_COHERENT_SYSTEM)?;
    wr32(out, 0x44, 256)?; // sizeof(GspFwWprMeta)
    wr64(out, 0x48, wpr_meta_dma)?;
    out[0x5c] = 1; // bIsGspRmBoot (`+0x5e..+0x63` stay 0 on discrete GB20x)
                   // gspRmParams
    wr32(out, 0x80, DMA_TARGET_COHERENT_SYSTEM)?;
    wr64(out, 0x88, libos_dma)
}

/// `kmemsysProgramSysmemFlushBuffer_GB10B`.
pub fn program_sysmem_flush(
    io: &mut impl RegisterIo,
    dma: u64,
) -> core::result::Result<(), NvStatus> {
    io.write32(FBHUB0_FLUSH_SYSMEM_HI, (dma >> 32) as u32 & 0x000f_ffff)?;
    io.write32(FBHUB0_FLUSH_SYSMEM_LO, dma as u32)
}

impl CotChannel {
    /// Checks whether the COT peer (FSP on `GB20x`, FWSEC/SEC2 on `GB20B`) finished secure boot.
    pub fn boot_complete(&self, io: &mut impl RegisterIo) -> core::result::Result<bool, NvStatus> {
        Ok(io.read32(self.boot_complete_reg)? == self.boot_complete_val)
    }

    /// Checks whether both EMEM queues are empty and the GPU still responds.
    pub fn can_send(&self, io: &mut impl RegisterIo) -> core::result::Result<bool, NvStatus> {
        let head = io.read32(self.queue_head)?;
        Ok(head != u32::MAX
            && head == io.read32(self.queue_tail)?
            && io.read32(self.msgq_head)? == io.read32(self.msgq_tail)?)
    }

    /// Writes one packet into channel 0 EMEM and rings `QUEUE_TAIL` then `QUEUE_HEAD`.
    pub fn send(
        &self,
        io: &mut impl RegisterIo,
        packet: &[u8],
    ) -> core::result::Result<(), NvStatus> {
        if packet.is_empty() || packet.len() > CHANNEL_BYTES || !packet.len().is_multiple_of(4) {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        io.write32(self.ememc, EMEMC_AINCW)?;
        let mut off = 0usize;
        while off < packet.len() {
            let word = rd32(packet, off).map_err(|_| NvStatus(0x1f))?;
            io.write32(self.ememd, word)?;
            off += 4;
        }
        // TAIL is the last word written; HEAD goes last because it interrupts the peer
        io.write32(self.queue_tail, packet.len() as u32 - 4)?;
        io.write32(self.queue_head, 0)
    }

    /// Takes the reply out of channel 0's message queue; `None` while there is none.
    pub fn take_reply(
        &self,
        io: &mut impl RegisterIo,
    ) -> core::result::Result<Option<Reply>, NvStatus> {
        let head = io.read32(self.msgq_head)?;
        let tail = io.read32(self.msgq_tail)?;
        if head == tail {
            return Ok(None);
        }
        let bytes = tail.wrapping_sub(head).wrapping_add(4) as usize;
        let mut w = [0u32; 5];
        if (20..=CHANNEL_BYTES).contains(&bytes) {
            io.write32(self.ememc, EMEMC_AINCR)?;
            for v in w.iter_mut() {
                *v = io.read32(self.ememd)?;
            }
        }
        // TAIL = HEAD: the packet was received (TAIL strictly before HEAD)
        io.write32(self.msgq_tail, head)?;
        io.write32(self.msgq_head, head)?;
        if w[0] & MCTP_SINGLE_PACKET != MCTP_SINGLE_PACKET
            || w[1] != mctp_create_nvdm_header(NVDM_TYPE_FSP_RESPONSE)
        {
            return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
        }
        Ok(Some(Reply {
            task_id: w[2],
            command: w[3],
            error: w[4],
        }))
    }
}

/// `_kfspWaitBootCond_GB202`: the FSP finished its own secure boot.
pub fn boot_complete(io: &mut impl RegisterIo) -> core::result::Result<bool, NvStatus> {
    FSP_CHANNEL.boot_complete(io)
}

/// `kfspCanSendPacket_GH100`: both queues are empty (and the GPU still answers).
pub fn can_send(io: &mut impl RegisterIo) -> core::result::Result<bool, NvStatus> {
    FSP_CHANNEL.can_send(io)
}

/// `kfspSendPacket_GH100`: writes one packet into the FSP's EMEM and rings the queue.
pub fn send(io: &mut impl RegisterIo, packet: &[u8]) -> core::result::Result<(), NvStatus> {
    FSP_CHANNEL.send(io, packet)
}

/// `NVDM_PAYLOAD_COMMAND_RESPONSE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reply {
    pub task_id: u32,
    pub command: u32,
    /// `FSP_OK` / `SEC2_OK` is 0.
    pub error: u32,
}

/// Takes the FSP's reply out of the message queue; `None` while there is none.
pub fn take_reply(io: &mut impl RegisterIo) -> core::result::Result<Option<Reply>, NvStatus> {
    FSP_CHANNEL.take_reply(io)
}

/// `_kfspIsGspTargetMaskReleased`: the GSP's registers answer the CPU again (`0xbadf41xx` or 0 while they are
/// the FSP's alone).
pub fn gsp_released(io: &mut impl RegisterIo) -> core::result::Result<bool, NvStatus> {
    let v = io.read32(NV_PGSP_FALCON_HWCFG2)?;
    Ok(v != 0 && v & 0xffff_ff00 != 0xbadf_4100)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::ga10x_gsp::rd64;
    use std::collections::BTreeMap;
    use std::vec;
    use std::vec::Vec;

    fn fmc_elf(parts: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut names = vec![0u8];
        names.extend_from_slice(b".shstrtab\0");
        let shnum = parts.len() + 2;
        let mut elf = vec![0u8; 52 + 40 * shnum];
        elf[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1, 1]);
        wr32(&mut elf, 32, 52).unwrap();
        wr32(&mut elf, 44, 40 << 16).unwrap();
        wr32(&mut elf, 48, shnum as u32 | 1 << 16).unwrap();
        for (i, (name, data)) in parts.iter().enumerate() {
            let h = 52 + 40 * (i + 2);
            let (name_off, off) = (names.len() as u32, elf.len() as u32);
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            elf.extend_from_slice(data);
            wr32(&mut elf, h, name_off).unwrap();
            wr32(&mut elf, h + 16, off).unwrap();
            wr32(&mut elf, h + 20, data.len() as u32).unwrap();
        }
        let off = elf.len() as u32;
        elf.extend_from_slice(&names);
        wr32(&mut elf, 52 + 40 + 16, off).unwrap();
        wr32(&mut elf, 52 + 40 + 20, names.len() as u32).unwrap();
        elf
    }

    fn sample() -> Vec<u8> {
        fmc_elf(&[
            ("hash", vec![0x11; 48]),
            ("signature", vec![0x22; 96]),
            ("publickey", vec![0x33; 97]),
            ("image", vec![0x44; 4096]),
        ])
    }

    #[test]
    fn fmc_container_is_parsed_and_checked() {
        let elf = sample();
        let f = parse_fmc(&elf).unwrap();
        assert_eq!((f.image.len(), f.image[0]), (4096, 0x44));
        assert_eq!(
            (f.hash[0], f.public_key[0], f.signature[0]),
            (0x11, 0x33, 0x22)
        );
        assert_eq!(parse_fmc(&elf[..60]), Err(Error::Truncated));
        assert_eq!(parse_fmc(&[0u8; 64]), Err(Error::Unsupported));
        // a GH100 container (384-byte key) is not one of these chips'
        let gh100 = fmc_elf(&[
            ("hash", vec![0; 48]),
            ("signature", vec![0; 384]),
            ("publickey", vec![0; 384]),
            ("image", vec![0; 16]),
        ]);
        assert_eq!(parse_fmc(&gh100), Err(Error::BadLayout));
        // a name that is only a prefix does not match
        let prefix = fmc_elf(&[
            ("hash2", vec![0; 48]),
            ("signature", vec![0; 96]),
            ("publickey", vec![0; 97]),
            ("image", vec![0; 16]),
        ]);
        assert_eq!(parse_fmc(&prefix), Err(Error::BadLayout));
    }

    #[test]
    fn cot_packet_matches_nvdm_payload_cot() {
        let elf = sample();
        let f = parse_fmc(&elf).unwrap();
        let mut p = [0xffu8; COT_PACKET_BYTES];
        write_cot_packet(&mut p, &f, 0x1_2345_6000, 0x1_2345_7000, 0x1c0_0000).unwrap();
        assert_eq!(rd32(&p, 0).unwrap(), 0xc000_0000);
        assert_eq!(rd32(&p, 4).unwrap(), 0x1410_de7e);
        assert_eq!(rd32(&p, 8).unwrap(), 860 << 16 | 2);
        assert_eq!(rd64(&p, 8 + 4).unwrap(), 0x1_2345_6000);
        assert_eq!(rd64(&p, 8 + 12).unwrap(), 0);
        assert_eq!(rd32(&p, 8 + 20).unwrap(), 0);
        assert_eq!(rd64(&p, 8 + 24).unwrap(), 0x1c0_0000);
        assert_eq!(rd32(&p, 8 + 32).unwrap(), 0x10_0000);
        assert!(p[8 + 36..8 + 84].iter().all(|&b| b == 0x11));
        assert!(p[8 + 84..8 + 84 + 97].iter().all(|&b| b == 0x33));
        assert!(p[8 + 84 + 97..8 + 468].iter().all(|&b| b == 0));
        assert!(p[8 + 468..8 + 468 + 96].iter().all(|&b| b == 0x22));
        assert!(p[8 + 468 + 96..8 + 852].iter().all(|&b| b == 0));
        assert_eq!(rd64(&p, 8 + 852).unwrap(), 0x1_2345_7000);

        let normal = p;
        cot_packet_for_resume(&mut p).unwrap();
        assert!(p[8 + 24..8 + 36].iter().all(|&b| b == 0));
        assert_eq!(p[..8 + 24], normal[..8 + 24]);
        assert_eq!(p[8 + 36..], normal[8 + 36..]);
    }

    #[test]
    fn fmc_args_match_gsp_fmc_boot_params() {
        let mut a = [0xffu8; FMC_ARGS_BYTES];
        write_fmc_args(&mut a, 0x1111_1000, 0x2222_2000).unwrap();
        assert_eq!(rd32(&a, 0).unwrap(), 0);
        assert_eq!((rd32(&a, 8).unwrap(), rd32(&a, 12).unwrap()), (1, 256));
        assert_eq!(rd64(&a, 16).unwrap(), 0x1111_1000);
        assert_eq!(rd64(&a, 24).unwrap(), 0);
        assert_eq!((rd32(&a, 32).unwrap(), rd32(&a, 36).unwrap()), (0, 1));
        assert_eq!(rd32(&a, 40).unwrap(), 1);
        assert_eq!(rd64(&a, 48).unwrap(), 0x2222_2000);
        assert!(a[56..].iter().all(|&b| b == 0));
    }

    #[test]
    fn fmc_args_gmc_match_620_gsp_fmc_boot_params() {
        let mut short = [0u8; FMC_ARGS_GMC_BYTES - 1];
        assert!(write_fmc_args_gmc(&mut short, 0x1111_1000, 0x2222_2000).is_err());

        let mut a = [0xffu8; FMC_ARGS_GMC_BYTES];
        write_fmc_args_gmc(&mut a, 0x1111_1000, 0x2222_2000).unwrap();
        assert_eq!(rd32(&a, 0x00).unwrap(), FMC_ARGS_GMC_MAGIC);
        assert_eq!(crate::le::u16(&a, 0x04), 0x0100);
        assert_eq!(crate::le::u16(&a, 0x06), 0);
        assert!(a[0x08..0x40].iter().all(|&b| b == 0));
        assert_eq!((rd32(&a, 0x40).unwrap(), rd32(&a, 0x44).unwrap()), (1, 256));
        assert_eq!(rd64(&a, 0x48).unwrap(), 0x1111_1000);
        assert!(a[0x50..0x5c].iter().all(|&b| b == 0));
        assert_eq!(a[0x5c], 1);
        assert!(a[0x5d..0x80].iter().all(|&b| b == 0));
        assert_eq!(rd32(&a, 0x80).unwrap(), 1);
        assert_eq!(rd32(&a, 0x84).unwrap(), 0);
        assert_eq!(rd64(&a, 0x88).unwrap(), 0x2222_2000);
        assert!(a[0x90..].iter().all(|&b| b == 0));
    }

    #[test]
    fn frts_sits_below_the_pmu_reserve() {
        assert_eq!(frts_offset_from_fb_end(0), 0x22_0000);
        assert_eq!(frts_offset_from_fb_end(0x192_0000), 0x1c0_0000);
        assert_eq!(frts_offset_from_fb_end_gmc(0), 0x2_0000);
        assert_eq!(frts_offset_from_fb_end_gmc(0x90_0000), 0x92_0000);
    }

    /// A register file with an EMEM channel behind EMEMC / EMEMD.
    struct Mock {
        ememc: u32,
        ememd: u32,
        regs: BTreeMap<u32, u32>,
        emem: Vec<u32>,
        at: usize,
        order: Vec<u32>,
    }

    impl Default for Mock {
        fn default() -> Self {
            Self::for_channel(FSP_CHANNEL)
        }
    }

    impl Mock {
        fn for_channel(ch: CotChannel) -> Self {
            Self {
                ememc: ch.ememc,
                ememd: ch.ememd,
                regs: BTreeMap::new(),
                emem: Vec::new(),
                at: 0,
                order: Vec::new(),
            }
        }
    }

    impl RegisterIo for Mock {
        fn read32(&mut self, offset: u32) -> core::result::Result<u32, NvStatus> {
            if offset == self.ememd {
                assert_eq!(self.regs[&self.ememc], EMEMC_AINCR);
                self.at += 1;
                return Ok(self.emem[self.at - 1]);
            }
            Ok(self.regs.get(&offset).copied().unwrap_or(0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> core::result::Result<(), NvStatus> {
            self.order.push(offset);
            if offset == self.ememd {
                assert_eq!(self.regs[&self.ememc], EMEMC_AINCW);
                self.emem.push(value);
            } else if offset == self.ememc {
                self.at = 0;
                self.regs.insert(offset, value);
            } else {
                self.regs.insert(offset, value);
            }
            Ok(())
        }
    }

    #[test]
    fn packet_goes_out_tail_first_and_reply_is_acknowledged() {
        let mut io = Mock::default();
        assert_eq!(can_send(&mut io), Ok(true));
        assert_eq!(take_reply(&mut io), Ok(None));
        let packet: Vec<u8> = (0..COT_PACKET_BYTES as u32).map(|b| b as u8).collect();
        send(&mut io, &packet).unwrap();
        assert_eq!(io.emem.len(), COT_PACKET_BYTES / 4);
        assert_eq!(io.emem[0], 0x0302_0100);
        assert_eq!(io.regs[&QUEUE_TAIL], COT_PACKET_BYTES as u32 - 4);
        assert_eq!(io.order[io.order.len() - 2..], [QUEUE_TAIL, QUEUE_HEAD]);
        assert_eq!(can_send(&mut io), Ok(false));
        assert!(send(&mut io, &[0u8; 1028]).is_err());
        assert!(send(&mut io, &[0u8; 6]).is_err());

        // a refusal (0xa1, invalid data) is returned, and TAIL = HEAD empties the queue
        io.emem = vec![0xc000_0000, 0x1510_de7e, 2, 0x14, 0xa1];
        io.regs.insert(MSGQ_TAIL, 16);
        assert_eq!(
            take_reply(&mut io),
            Ok(Some(Reply {
                task_id: 2,
                command: 0x14,
                error: 0xa1
            }))
        );
        assert_eq!(take_reply(&mut io), Ok(None));

        // another message type is not a reply, and is dropped too
        io.emem = vec![0xc000_0000, 0x1810_de7e, 0, 0, 0];
        io.regs.insert(MSGQ_TAIL, 16);
        assert!(take_reply(&mut io).is_err());
        assert_eq!(take_reply(&mut io), Ok(None));
    }

    #[test]
    fn readiness_registers() {
        let mut io = Mock::default();
        assert_eq!(boot_complete(&mut io), Ok(false));
        io.regs.insert(THERM_FSP_BOOT_COMPLETE, 0xff);
        assert_eq!(boot_complete(&mut io), Ok(true));
        for (v, released) in [(0, false), (0xbadf_4124, false), (0x8000_2000, true)] {
            io.regs.insert(NV_PGSP_FALCON_HWCFG2, v);
            assert_eq!(gsp_released(&mut io), Ok(released));
        }
    }

    #[test]
    fn gb20b_sec2_rsa3k_fmc_and_cotv2_packet_layout() {
        assert!(boots_through_sec2_cot(GspFirmwareChipFamily::Gb20y));
        assert!(boots_through_cot(GspFirmwareChipFamily::Gb20y));
        assert!(boots_through_cot(GspFirmwareChipFamily::Gb20x));
        assert!(!boots_through_sec2_cot(GspFirmwareChipFamily::Gb20x));
        assert_eq!(
            cot_channel_for_family(GspFirmwareChipFamily::Gb20y),
            Some(SEC2_GB20B_CHANNEL)
        );
        assert_eq!(cot_channel_for_family(GspFirmwareChipFamily::Ad10x), None);

        let gb20b_elf = fmc_elf(&[
            ("hash", vec![0x11; 48]),
            ("signature", vec![0x22; 384]),
            ("publickey", vec![0x33; 384]),
            ("image", vec![0x44; 4096]),
        ]);
        let fmc = parse_fmc_for_family(&gb20b_elf, GspFirmwareChipFamily::Gb20y).unwrap();
        assert_eq!((fmc.public_key.len(), fmc.signature.len()), (384, 384));
        // Cross-family key/signature sizes must be rejected.
        assert_eq!(
            parse_fmc_for_family(&sample(), GspFirmwareChipFamily::Gb20y),
            Err(Error::BadLayout)
        );
        assert_eq!(
            parse_fmc_for_family(&gb20b_elf, GspFirmwareChipFamily::Gb20x),
            Err(Error::BadLayout)
        );

        let mut pkt = [0xffu8; COT_PACKET_BYTES];
        write_cot_packet_for_family(
            &mut pkt,
            GspFirmwareChipFamily::Gb20y,
            &fmc,
            0x2_0000_1000,
            0x2_0000_2000,
            0x1c0_0000,
        )
        .unwrap();
        assert_eq!(rd32(&pkt, 0).unwrap(), 0xc000_0000);
        assert_eq!(rd32(&pkt, 4).unwrap(), 0x1410_de7e);
        assert_eq!(rd32(&pkt, 8).unwrap(), 860 << 16 | 2);
        assert_eq!(rd64(&pkt, 8 + 4).unwrap(), 0x2_0000_1000);
        // GB20B zeros both frtsSysmem and frtsVidmem fields (`ksec2PrepareBootCommands_GB20B`).
        assert_eq!(rd64(&pkt, 8 + 12).unwrap(), 0);
        assert_eq!(rd32(&pkt, 8 + 20).unwrap(), 0);
        assert_eq!(rd64(&pkt, 8 + 24).unwrap(), 0);
        assert_eq!(rd32(&pkt, 8 + 32).unwrap(), 0);
        assert!(pkt[8 + 36..8 + 84].iter().all(|&b| b == 0x11));
        assert!(pkt[8 + 84..8 + 468].iter().all(|&b| b == 0x33));
        assert!(pkt[8 + 468..8 + 852].iter().all(|&b| b == 0x22));
        assert_eq!(rd64(&pkt, 8 + 852).unwrap(), 0x2_0000_2000);
    }

    #[test]
    fn gb20b_sec2_channel_handshake_boundaries_and_wraparound() {
        let ch = SEC2_GB20B_CHANNEL;
        let mut io = Mock::for_channel(ch);

        // NV_PMC_SCRATCH_RESET_PLUS_2 (0x5e0) == 0xff signals FWSEC boot complete.
        assert_eq!(ch.boot_complete(&mut io), Ok(false));
        io.regs.insert(PMC_SCRATCH_RESET_PLUS_2, 0xfe);
        assert_eq!(ch.boot_complete(&mut io), Ok(false));
        io.regs.insert(PMC_SCRATCH_RESET_PLUS_2, 0xff);
        assert_eq!(ch.boot_complete(&mut io), Ok(true));

        // Send on SEC2 channel 0 writes EMEMC/EMEMD then QUEUE_TAIL strictly before QUEUE_HEAD.
        assert_eq!(ch.can_send(&mut io), Ok(true));
        let packet: Vec<u8> = (0..COT_PACKET_BYTES as u32).map(|b| b as u8).collect();
        ch.send(&mut io, &packet).unwrap();
        assert_eq!(io.regs[&SEC2_QUEUE_TAIL], COT_PACKET_BYTES as u32 - 4);
        assert_eq!(io.regs[&SEC2_QUEUE_HEAD], 0);
        assert_eq!(
            io.order[io.order.len() - 2..],
            [SEC2_QUEUE_TAIL, SEC2_QUEUE_HEAD]
        );
        assert_eq!(ch.can_send(&mut io), Ok(false));

        // Nonzero msgq_head with u32 wraparound: head=0xffff_fff8, tail=0x8 => 20 bytes.
        io.emem = vec![0xc000_0000, 0x1510_de7e, 1, 0x14, 0];
        io.regs.insert(SEC2_MSGQ_HEAD, 0xffff_fff8);
        io.regs.insert(SEC2_MSGQ_TAIL, 0x0000_0008);
        io.order.clear();
        assert_eq!(
            ch.take_reply(&mut io),
            Ok(Some(Reply {
                task_id: 1,
                command: 0x14,
                error: 0,
            }))
        );
        // MSGQ_TAIL must be written strictly before MSGQ_HEAD.
        assert_eq!(
            io.order[io.order.len() - 2..],
            [SEC2_MSGQ_TAIL, SEC2_MSGQ_HEAD]
        );
        assert_eq!(io.regs[&SEC2_MSGQ_TAIL], 0xffff_fff8);
        assert_eq!(io.regs[&SEC2_MSGQ_HEAD], 0xffff_fff8);

        // Boundary lengths: 16 bytes rejected, 20 and 1024 accepted, 1028 rejected.
        for (len_bytes, expect_ok) in [(16u32, false), (20, true), (1024, true), (1028, false)] {
            io.emem = vec![0xc000_0000, 0x1510_de7e, 2, 0x14, 0x77];
            io.regs.insert(SEC2_MSGQ_HEAD, 0x100);
            io.regs.insert(SEC2_MSGQ_TAIL, 0x100 + len_bytes - 4);
            let r = ch.take_reply(&mut io);
            if expect_ok {
                assert_eq!(
                    r,
                    Ok(Some(Reply {
                        task_id: 2,
                        command: 0x14,
                        error: 0x77,
                    }))
                );
            } else {
                assert_eq!(r, Err(NvStatus(0x25)));
            }
            assert_eq!(ch.take_reply(&mut io), Ok(None));
        }

        // Bad MCTP single-packet header (w[0] missing SOM|EOM) is rejected and drained.
        io.emem = vec![0x4000_0000, 0x1510_de7e, 1, 0x14, 0];
        io.regs.insert(SEC2_MSGQ_HEAD, 0);
        io.regs.insert(SEC2_MSGQ_TAIL, 16);
        assert_eq!(ch.take_reply(&mut io), Err(NvStatus(0x25)));
        assert_eq!(ch.take_reply(&mut io), Ok(None));
    }

    #[test]
    fn gb20c_boot_id_routes_to_sec2_cotv2_and_gb20b_firmware_while_gb202_stays_fsp() {
        use crate::gpu::chip_arch::BootId;
        use crate::gpu::gsp_boot::{wpr_params_for_profile, GspFirmwareChipFamily};
        use crate::gpu::gsp_ucode::{
            bootloader_firmware_name, fmc_firmware_name, BOOTLOADER_GB20B_FIRMWARE,
            FMC_GB202_FIRMWARE, FMC_GB20B_FIRMWARE,
        };

        for (boot0, boot42) in [(0x1bb0_00a1u32, 0x1bba_1000u32), (0x1bc0_00a1, 0x1bc0_00a1)] {
            let boot = BootId::decode(boot0, boot42);
            let fam = GspFirmwareChipFamily::from_boot_id(&boot);
            assert_eq!(fam, GspFirmwareChipFamily::Gb20y);
            assert!(boots_through_cot(fam));
            assert!(!boots_through_fsp(fam));
            assert_eq!(cot_channel_for_family(fam), Some(SEC2_GB20B_CHANNEL));
            assert_eq!(fmc_firmware_name(fam), Some(FMC_GB20B_FIRMWARE));
            assert_eq!(bootloader_firmware_name(fam), BOOTLOADER_GB20B_FIRMWARE);
            let wp = wpr_params_for_profile(&boot.profile().expect("Gb20y profile"), false);
            assert_eq!(
                (wp.frts_size, wp.non_wpr_heap_size, wp.pmu_reserved_size),
                (0, 0, 0)
            );
        }

        let gb202 = BootId::decode(0x1b20_00a1, 0x1b20_00a1);
        let fam202 = GspFirmwareChipFamily::from_boot_id(&gb202);
        assert_eq!(fam202, GspFirmwareChipFamily::Gb20x);
        assert!(boots_through_fsp(fam202));
        assert!(boots_through_cot(fam202));
        assert_eq!(cot_channel_for_family(fam202), Some(FSP_CHANNEL));
        assert_eq!(fmc_firmware_name(fam202), Some(FMC_GB202_FIRMWARE));
    }
}
