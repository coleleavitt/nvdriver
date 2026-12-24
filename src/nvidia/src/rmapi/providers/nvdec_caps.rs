//! The capability table of a video decoder (OBJBSP), `NV0080_CTRL_CMD_NVDEC_GET_CAPS_V2` (`0x801c02`).
//!
//! 580.178.04 builds the table once for each decoder object (`_nv018405rm`) and copies it for the control
//! (`_nv022147rm`). GM107 and GM200..GV100 have one decoder, GM108 has none.
use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::legacy_hal::chip::ChipId;
use crate::rmapi::gpu::GpuFacts;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const TABLE_BYTES: usize = 8;

/// The answer for chips whose registers are not established here (Kepler, virtual GPUs, the GPUs of GSP-RM): GV100's.
const DEFAULT: [u8; TABLE_BYTES] = [0x01, 0, 0, 0, 0x16, 0, 0, 0];

/// Byte 4: the VP8 bit, and the bit stock sets on GP102..GP108 when VP8 is absent.
const VP8: u32 = 1 << 2;
const NO_VP8: u32 = 1 << 4;

/// The table of decoder `instance` of `gpu`, from its fuses and from the capability register of the decoder.
///
/// A register that does not answer (the decoder is held in reset: `0xbadf1201` on a GTX 750 Ti) gives
/// `NOT_SUPPORTED`. Bytes 1 to 3 and some bits of byte 0 come from VBIOS flags in stock and stay 0 (stock divergence
/// SD-126).
pub fn table(
    gpu: &GpuFacts,
    instance: u32,
    mut read32: impl FnMut(u32) -> Result<u32, NvStatus>,
) -> Result<[u8; TABLE_BYTES], NvStatus> {
    let chip = gpu.maxwell_pascal_chip().map(|profile| profile.id);
    if gpu.props.is_virtual || (chip.is_none() && !gpu.is_gv100()) {
        return Ok(DEFAULT);
    }
    // Stock takes an index above 7 as 0.
    if chip == Some(ChipId::Gm108) || matches!(instance, 1..=7) {
        return Err(status::NOT_SUPPORTED);
    }
    let mut read = |register| match read32(register)? {
        word if is_pri_fault_word(word) => Err(status::NOT_SUPPORTED),
        word => Ok(word),
    };
    let gm107 = chip == Some(ChipId::Gm107);
    // The fuse bit has the opposite sense on GM107.
    let mut flags = u8::from((read(0x2_1500)? & 1 != 0) == gm107);
    let bit6 = if gm107 {
        read(0x2_1218)? & 1 != 0
    } else {
        read(0x2_1644)? & 1 == 0
    };
    flags |= u8::from(bit6) << 6;
    let mut codecs = read(if gm107 { 0x8_4644 } else { 0x8_5304 })?;
    let device = (gpu.pci_device_id >> 16) as u16;
    let fused = match chip {
        // Stock does not look at the fuses on these GP106 boards.
        Some(ChipId::Gp106) if matches!(device & !0x40, 0x1c21 | 0x1c22) => false,
        Some(ChipId::Gp104 | ChipId::Gp106) => (read(0x2_1ea8)? | read(0x2_1eac)?) & 1 != 0,
        _ => false,
    };
    if fused {
        codecs &= !(VP8 | NO_VP8);
    } else if codecs & VP8 == 0
        && matches!(
            chip,
            Some(ChipId::Gp102 | ChipId::Gp104 | ChipId::Gp106 | ChipId::Gp107 | ChipId::Gp108)
        )
    {
        codecs |= NO_VP8;
    }
    let mut table = [flags, 0, 0, 0, 0, 0, 0, 0];
    crate::le::idx::put_u32(&mut table, 4, codecs);
    Ok(table)
}
