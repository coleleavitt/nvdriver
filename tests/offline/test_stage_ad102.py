"""Run the installer's AD102 firmware stage against a synthetic package and PCI tree."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .test_extract_gsp_boot_ucode import ROOT, _make_elf64, _make_full_chip_entries
else:
    from test_extract_gsp_boot_ucode import ROOT, _make_elf64, _make_full_chip_entries


class StageAdaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bdf = "0000:01:00.0"
        device = self.root / "pci" / self.bdf
        device.mkdir(parents=True)
        for name, value in (("vendor", "0x10de"), ("class", "0x030000"), ("device", "0x2684")):
            (device / name).write_text(value)
        self.obj = self.root / "src/nvidia-open-580.178.04/kernel-open/nvidia/nv-kernel.o_binary"
        self.obj.parent.mkdir(parents=True)
        self.obj.write_bytes(_make_elf64(_make_full_chip_entries(["ad102"])))
        self.dest = self.root / "firmware/nvidia/ad102/gsp"
        self.config = self.root / "kernel.config"
        self.config.write_text("CONFIG_FW_LOADER_COMPRESS_ZSTD=y\nCONFIG_FW_LOADER_COMPRESS_XZ=y\n")
        self.parts = ("bootloader", "booter_load", "booter_unload", "scrubber")

    def stage(self, args="pci_target=*", cwd=ROOT, **extra):
        # Drop sudo only for the helper's file installation inside the temporary root.
        return subprocess.run(
            ["bash", "-eu", "-o", "pipefail", "-c",
             'source tools/stage_ad102_firmware.sh; sudo() { command "$@"; }; '
             'stage_ad102_firmware "$1/pci" "$1/src" "$1/firmware" "$2"', "stage", self.root, args],
            env={**os.environ, "GSP_RM_OBJECT": "", "NV_RS_KERNEL_CONFIG": str(self.config), **extra},
            cwd=cwd, text=True, capture_output=True,
        )

    def test_stage_and_preserve_packaged_files(self):
        result = self.stage("pci_target=0000:03:00.0," + self.bdf)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {part + "-580.bin" for part in self.parts}
        self.assertEqual({p.name for p in self.dest.iterdir()}, expected)
        reference = self.root / "reference"
        subprocess.run(["python3", "tools/extract_gsp_boot_ucode.py", "--chip", "ad102",
                        "--rm-object", self.obj, "--out-dir", reference], check=True,
                       cwd=ROOT, capture_output=True)
        for name in expected:
            self.assertEqual((self.dest / name).read_bytes(), (reference / "ad102/gsp" / name).read_bytes())
        (self.dest / "bootloader-580.bin").write_bytes(b"distribution file")
        (self.dest / "scrubber-580.bin").unlink()
        (self.dest / "scrubber-580.bin.zst").write_bytes(b"compressed distribution file")
        (self.dest / "booter_load-580.bin").unlink()
        self.assertEqual(self.stage().returncode, 0)
        self.assertEqual((self.dest / "bootloader-580.bin").read_bytes(), b"distribution file")
        self.assertFalse((self.dest / "scrubber-580.bin").exists())
        self.assertTrue((self.dest / "booter_load-580.bin").is_file())
        self.obj.unlink()
        self.assertEqual(self.stage().returncode, 0)

    @unittest.skipUnless(os.geteuid() == 0, "requires a root-run installer fixture")
    def test_root_install_parses_as_unprivileged_user(self):
        tools = self.root / "tools"
        tools.mkdir()
        (tools / "stage_ad102_firmware.sh").write_bytes((ROOT / "tools/stage_ad102_firmware.sh").read_bytes())
        # Insert an effective-ID assertion immediately before the real parser entry point.
        source = (ROOT / "tools/extract_gsp_boot_ucode.py").read_text()
        entry = 'if __name__ == "__main__":'
        self.assertIn(entry, source)
        (tools / "extract_gsp_boot_ucode.py").write_text(source.replace(
            entry, 'assert os.geteuid() != 0 and os.getegid() != 0\n' + entry
        ))
        result = self.stage(cwd=self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.dest / "bootloader-580.bin").is_file())

    def test_compressed_firmware_requires_kernel_support(self):
        self.obj.unlink()
        cases = (
            ("no-compression-zst", "# CONFIG_FW_LOADER_COMPRESS is not set\n", ".zst"),
            ("no-compression-xz", "# CONFIG_FW_LOADER_COMPRESS is not set\n", ".xz"),
            ("zstd-only-xz", "CONFIG_FW_LOADER_COMPRESS_ZSTD=y\n", ".xz"),
            ("xz-only-zst", "CONFIG_FW_LOADER_COMPRESS_XZ=y\n", ".zst"),
        )
        for name, config_text, suffix in cases:
            with self.subTest(name):
                self.dest.mkdir(parents=True, exist_ok=True)
                for old in self.dest.iterdir():
                    old.unlink()
                for part in self.parts:
                    (self.dest / (part + "-580.bin" + suffix)).write_bytes(b"compressed distribution file")
                config = self.root / (name + ".config")
                config.write_text(config_text)
                result = self.stage(NV_RS_KERNEL_CONFIG=str(config))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Missing Ada firmware", result.stderr)
                for part in self.parts:
                    self.assertFalse((self.dest / (part + "-580.bin")).exists())

    def test_unreadable_kernel_config_override_fails(self):
        self.obj.unlink()
        result = self.stage(NV_RS_KERNEL_CONFIG=str(self.root / "missing.config"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NV_RS_KERNEL_CONFIG is not a readable file", result.stderr)

    def test_empty_kernel_config_override_fails(self):
        self.obj.unlink()
        empty = self.root / "empty.config"
        empty.write_text("")
        result = self.stage(NV_RS_KERNEL_CONFIG=str(empty))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NV_RS_KERNEL_CONFIG is empty", result.stderr)

    def test_alternate_packaged_firmware_needs_no_object(self):
        self.obj.unlink()
        for part in self.parts:
            directory = "sec2" if part == "scrubber" else "gsp"
            path = self.root / "firmware/updates/test-release/nvidia/ad102" / directory
            path.mkdir(parents=True, exist_ok=True)
            (path / (part + "-580.bin.xz")).write_bytes(b"distribution package")
        result = self.stage(KREL="test-release")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.dest.exists())

    def test_missing_and_stripped_object(self):
        self.obj.write_bytes(_make_elf64({"unrelated": b"test"}))
        for _ in range(2):
            result = self.stage()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("kernel-open/nvidia/nv-kernel.o_binary", result.stderr)
            self.assertFalse(self.dest.exists())
            self.obj.unlink(missing_ok=True)

    def test_unselected_ada_and_non_gpu_function(self):
        self.obj.unlink()
        for args in ("pci_target=0000:02:00.0", "pci_target=", "ga10x_gsp=0", "ga10x-gsp=off",
                     "pci-target=0000:02:00.0", "runtime_engines=0",
                     "bringup=0 runtime_engines=0", "runtime_engines=1\npci_target=0000:02:00.0"):
            self.assertEqual(self.stage(args).returncode, 0, args)
        self.assertNotEqual(self.stage("bringup=1 runtime_engines=0").returncode, 0)
        (self.root / "pci" / self.bdf / "class").write_text("0x040300")
        self.assertEqual(self.stage().returncode, 0)
        self.assertFalse(self.dest.exists())



if __name__ == "__main__":
    unittest.main()
