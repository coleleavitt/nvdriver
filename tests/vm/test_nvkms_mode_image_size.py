"""Pass raw EDID DTDs through the Rust parser and the C NvModeTimings encoder."""

from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd, run_probe
else:
    from cc_helper import cc_cmd, run_probe


ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
MODES = ROOT / "src/nvidia/src/nvkms/modes.rs"
C_TYPES = """
#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
"""
RUST_PROBE = """
use std::io::{Read, Write};
const EINVAL: i32 = -22;
#[allow(dead_code)]
mod modes;

unsafe extern "C" {
    fn nv_rs_modeset_encode_nv_mode_timings(dst: *mut u8, timing: &modes::NvkmsModeTiming);
}

fn main() {
    let mut dtd = [0; 18];
    std::io::stdin().read_exact(&mut dtd).unwrap();
    let timing = modes::parse_dtd(&dtd, 520, 320, true).unwrap();
    let mut wire = [0xffu8; 48];
    unsafe { nv_rs_modeset_encode_nv_mode_timings(wire.as_mut_ptr(), &timing) };
    std::io::stdout().write_all(&wire).unwrap();
}
"""


class DetailedTimingImageSizeTest(unittest.TestCase):
    def test_stock_wire_records(self):
        source = DRIVER.read_text()
        struct = source.index("struct nv_rs_nvkms_mode_timing {")
        encoder = source.index("void nv_rs_modeset_encode_nv_mode_timings(")
        # Give the production encoder external linkage so the probe can call it.
        c = (C_TYPES + source[struct:source.index("\n};", struct) + 3] + "\n"
             + source[encoder:source.index("\n}", encoder) + 2])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "modes.rs").symlink_to(MODES)
            (tmp / "probe.rs").write_text(RUST_PROBE)
            subprocess.run([*cc_cmd(), "-std=c11", "-Wall", "-Werror", "-c", "-x", "c", "-",
                            "-o", "encoder.o"], cwd=tmp, input=c, text=True, check=True)
            subprocess.run(["rustc", "--edition=2024", tmp / "probe.rs", "-C",
                            f"link-arg={tmp / 'encoder.o'}", "-o", tmp / "probe"],
                           cwd=ROOT, check=True)

            # 148.5 MHz, 1920x1080p60. Stock 580.178.04 _nv003335kms decodes
            # DTD bytes 12-14. _nv000614kms returns this 48-byte NvModeTimings.
            dtd = bytearray.fromhex("02 3a 80 18 71 38 2d 40 58 2c 45 00 00 00 00 00 00 1e")
            wire = bytearray.fromhex(
                "20 ee d9 08 00 00 00 00 60 ea 00 00 80 07 d8 07 "
                "04 08 98 08 00 00 38 04 3c 04 41 04 65 04 00 00 "
                "00 00 00 00 01 00 01 00 00 00 00 00 00 00 00 00"
            )
            for image, size_mm in [
                ("01 00 00", "01 00 00 00"),
                ("02 00 00", "02 00 00 00"),
                ("03 00 00", "03 00 00 00"),
                ("04 00 00", "04 00 00 00"),
                ("10 09 00", "00 00 00 00"),  # Exact 16:9 pair
                ("20 12 00", "20 00 12 00"),  # 32 x 18 mm
                ("4b 4a 21", "4b 02 4a 01"),  # 587 x 330 mm
            ]:
                with self.subTest(image=image):
                    dtd[12:15] = bytes.fromhex(image)
                    wire[30:34] = bytes.fromhex(size_mm)
                    res = run_probe(
                        tmp / "probe",
                        f"stock_wire_records[{image}]",
                        input=bytes(dtd),
                        capture_output=True,
                    )
                    self.assertEqual(res.stdout, wire)


if __name__ == "__main__":
    unittest.main()
