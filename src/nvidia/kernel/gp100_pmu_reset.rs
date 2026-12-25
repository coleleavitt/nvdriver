//! GP100 (Tesla P100) PMU Falcon reset for the cold-start stage.
//!
//! Nouveau `gm200_flcn_disable` + `gm200_flcn_enable` for the GM200-style PMU
//! (`gm200_pmu_flcn`: reset_pmc, no reset_eng): stop the falcon, clear its interrupts,
//! cycle its NV_PMC_ENABLE bit, wait for IMEM/DMEM scrubbing, hand it the chip id.
//! The PMU arrives with the stale state of the previous driver (CPUCTL, SCTL and
//! MAILBOX0 left by its ACR unload). Linux v6.8 Nouveau `nvkm/falcon/gm200.c`,
//! `nvkm/subdev/pmu/gm200.c`.
//!
//! This is the minimal helper the opt-in cold POST (`gp100_cold_post`) needs; the
//! full ACR/PMU bring-up stage brings the rest of the Falcon code.
use crate::gpu::LockedGpuRegisters;

/// PMU Falcon block (Nouveau `0x10a000`).
const PMU: u32 = 0x0010_a000;
/// NV_PMC_ENABLE (Nouveau `0x00000200`).
const PMC_ENABLE: u32 = 0x0000_0200;
/// NV_PMC_ENABLE bit of the GP100 PMU (Nouveau `gk104_mc_reset`: PMU = bit 13).
const PMC_ENABLE_PMU: u32 = 1 << 13;

unsafe extern "C" {
    fn nv_rs_os_busy_us(microseconds: u32);
}

/// PRI-safe read-modify-write of one register.
fn masked_write(
    guard: &mut LockedGpuRegisters,
    register: u32,
    mask: u32,
    value: u32,
) -> Result<(), i32> {
    let previous = read_pri_status(guard, register)?;
    guard.write(register, (previous & !mask) | (value & mask))
}

/// The PCIe/PRI bus-fault markers (`0xffffffff`, `0xbad0_0000..=0xbadf_ffff`).
pub(crate) const fn pri_fault(value: u32) -> bool {
    value == u32::MAX || value >> 20 == 0xbad
}

/// Read a register and reject the PCIe/PRI fault markers the original driver treats as an error.
fn read_pri_status(guard: &mut LockedGpuRegisters, register: u32) -> Result<u32, i32> {
    let value = guard.read(register)?;
    if pri_fault(value) {
        return Err(-5);
    }
    Ok(value)
}

/// Reset the PMU Falcon: halt it, clear interrupts, cycle its NV_PMC_ENABLE bit, wait for
/// IMEM/DMEM scrubbing, then copy the boot vector into PMU + 0x084 (`gm200_flcn_enable`).
#[inline(never)]
pub(crate) fn reset_pmu(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    // gm200_flcn_disable: halt, clear interrupts, reset_pmc.
    masked_write(guard, PMU + 0x048, 3, 0)?;
    guard.write(PMU + 0x014, u32::MAX)?;
    masked_write(guard, PMC_ENABLE, PMC_ENABLE_PMU, 0)?;
    let _ = read_pri_status(guard, PMC_ENABLE)?;
    masked_write(guard, PMC_ENABLE, PMC_ENABLE_PMU, PMC_ENABLE_PMU)?;
    let _ = read_pri_status(guard, PMC_ENABLE)?;
    // gm200_flcn_reset_wait_mem_scrubbing: a no-op mask of MAILBOX0, then 10 ms for DMACTL[2:1].
    masked_write(guard, PMU + 0x040, 0, 0)?;
    let mut scrubbed = false;
    for _ in 0..1000 {
        if read_pri_status(guard, PMU + 0x10c)? & 6 == 0 {
            scrubbed = true;
            break;
        }
        unsafe { nv_rs_os_busy_us(10) };
    }
    if !scrubbed {
        return Err(-110);
    }
    let boot0 = read_pri_status(guard, 0)?;
    guard.write(PMU + 0x084, boot0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pri_fault_rejects_all_ones_and_every_bad_marker() {
        for value in [u32::MAX, 0xbad0_0000, 0xbad0_1234, 0xbadf_5040, 0xbadf_ffff] {
            assert!(pri_fault(value), "{value:#x}");
        }
        for value in [0, 0x1, 0x0bad_0000, 0xbad_0000, 0x7fff_ffff, 0xc000_0000] {
            assert!(!pri_fault(value), "{value:#x}");
        }
    }
}
