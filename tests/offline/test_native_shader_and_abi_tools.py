#!/usr/bin/env python3
"""Offline tests for check_native_shader, check_system_memory_abi,
check_ramin_oracle, check_root_migration_oracle, and generate_abi.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module spec for {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class NativeShaderAndAbiToolsTest(unittest.TestCase):
    def test_native_shader_fallback_elf_parser_detects_tampered_embedded_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = Path("reports/checkpoints/native-hello-baseline-2da2fe783377")
            for rel in (
                checkpoint / "reports/native-hello-original-580/validation.json",
                checkpoint / "target/hardware-hello/native_hello.sm70.cubin",
                Path("tests/hardware/native_hello.cu"),
                Path("src/nvidia/src/compute/native_hello_sm70.bin"),
            ):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dst)

            child_code = f"""
import importlib.util, io, sys, contextlib
from pathlib import Path
from unittest import mock

# Block pyelftools so _FallbackELFFile is guaranteed to execute even when pyelftools is installed.
sys.modules["elftools"] = None
sys.modules["elftools.elf"] = None
sys.modules["elftools.elf.elffile"] = None

spec = importlib.util.spec_from_file_location("check_native_shader", {str(ROOT / "tools/check_native_shader.py")!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

fallback_calls = 0
orig_cls = mod._FallbackELFFile
class CountingFallback(orig_cls):
    def __init__(self, stream):
        global fallback_calls
        fallback_calls += 1
        super().__init__(stream)
mod._FallbackELFFile = CountingFallback

root = Path({str(root)!r})
checkpoint = root / {str(checkpoint)!r}
with mock.patch.object(mod, "ROOT", root), \\
     mock.patch.object(mod, "BASELINE", checkpoint), \\
     contextlib.redirect_stdout(io.StringIO()):
    mod.main()
    if fallback_calls < 1:
        raise SystemExit("expected _FallbackELFFile to be invoked when pyelftools is blocked")
    emb = root / "src/nvidia/src/compute/native_hello_sm70.bin"
    data = bytearray(emb.read_bytes())
    data[0] ^= 0xFF
    emb.write_bytes(bytes(data))
    try:
        mod.main()
    except SystemExit as exc:
        if "differs from baseline cubin" not in str(exc):
            raise SystemExit(f"unexpected SystemExit: {{exc}}")
    else:
        raise SystemExit("expected SystemExit on tampered embedded binary under -O")
"""
            proc = subprocess.run([sys.executable, "-O", "-c", child_code], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_system_memory_abi_portable_discovery(self):
        mod = _load("check_system_memory_abi", "tools/check_system_memory_abi.py")
        with tempfile.TemporaryDirectory() as tmp:
            sdk_inc = Path(tmp) / "src/common/sdk/nvidia/inc"
            sdk_inc.mkdir(parents=True)
            (sdk_inc / "nvos.h").write_text("/* stub */\n", encoding="utf-8")
            # Unversioned or 620.70.06 checkout must be rejected.
            with mock.patch.dict(os.environ, {"OPEN_GPU_ROOT": tmp, "NV_RS_ANALYSIS_ROOT": str(Path(tmp) / "none")}, clear=True):
                with self.assertRaisesRegex(SystemExit, "nvos.h"):
                    mod.find_sdk_include_dir()
            (Path(tmp) / "version.mk").write_text("NVIDIA_VERSION = 620.70.06\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"OPEN_GPU_ROOT": tmp, "NV_RS_ANALYSIS_ROOT": str(Path(tmp) / "none")}, clear=True):
                with self.assertRaisesRegex(SystemExit, "nvos.h"):
                    mod.find_sdk_include_dir()
            # Matching 580.178.04 checkout is accepted.
            (Path(tmp) / "version.mk").write_text("NVIDIA_VERSION = 580.178.04\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"NV_RS_OPEN_GPU_SRC": tmp}, clear=True):
                self.assertEqual(mod.find_sdk_include_dir(), sdk_inc.resolve())

    def test_ramin_and_root_migration_portable_discovery(self):
        ramin = _load("check_ramin_oracle", "tools/check_ramin_oracle.py")
        root_mig = _load("check_root_migration_oracle", "tools/check_root_migration_oracle.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            for rel in list(ramin.REQUIRED_REL) + [root_mig.VASPACE_REL]:
                p = src / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
            # Wrong release (620.70.06) must be rejected by both helpers.
            (Path(tmp) / "version.mk").write_text("NVIDIA_VERSION = 620.70.06\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"OPEN_GPU_ROOT": tmp, "NV_RS_ANALYSIS_ROOT": str(Path(tmp) / "none")}, clear=True):
                with self.assertRaisesRegex(SystemExit, "RAMIN sources"):
                    ramin.find_open_gpu_src()
                with self.assertRaisesRegex(SystemExit, "gpu_vaspace.c"):
                    root_mig.find_gpu_vaspace_source()
            # Matching 580.178.04 release is accepted.
            (Path(tmp) / "version.mk").write_text("NVIDIA_VERSION = 580.178.04\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"NV_RS_OPEN_GPU_SRC": tmp}, clear=True):
                self.assertEqual(ramin.find_open_gpu_src(), src.resolve())
                self.assertEqual(root_mig.find_gpu_vaspace_source(), (src / root_mig.VASPACE_REL).resolve())

    def test_generate_abi_portable_rustfmt_resolution(self):
        mod = _load("generate_abi", "tools/generate_abi.py")
        with mock.patch.dict(os.environ, {"RUSTFMT": "/custom/rustfmt"}, clear=True):
            self.assertEqual(mod.find_rustfmt(), "/custom/rustfmt")
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "bin/rustfmt"
            fake.parent.mkdir(parents=True)
            fake.write_text("", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"CARGO_HOME": tmp}, clear=True),
                mock.patch.object(shutil, "which", return_value=None),
            ):
                self.assertEqual(mod.find_rustfmt(), str(fake))


if __name__ == "__main__":
    unittest.main()
