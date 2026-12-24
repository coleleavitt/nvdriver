"""Verify incremental builds and compiler failures using the production Makefile."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class KernelMakeFlagsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for name in ("utils.mk", "src/nvidia/Makefile", "tools/timer-timeout-build-product.py",
                     "src/common/abi/src/lib.rs"):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        for name in ("src/nvidia/src", "src/nvidia/kernel", "kernel-open/nvidia", "headers"):
            (root / name).mkdir(parents=True)
        self.library = root / "kernel-open/nvidia/libnv_rs_abi.rlib"
        self.compiler = root / "record arguments"
        self.log = root / "compiler.log"
        # An empty version response keeps the configuration key stable when
        # the fixture compiler disappears, so the cached case stays cached.
        self.compiler.write_text(
            '#!/bin/sh\n[ "$1" != -vV ] || exit 0\n'
            'printf "compile\\n" >> "$COMPILER_LOG"\n'
            'for output do :; done\nprintf "%s\\n" "$@" > "$output"\n'
        )
        self.compiler.chmod(0o755)
        self.env = dict(os.environ, LC_ALL="C", RUSTC=str(self.compiler),
                        COMPILER_LOG=str(self.log), NV_RS_ARCH="x86_64",
                        KERNEL_OUTPUT=str(root / "headers"))
        for name in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "TARGET_STOCK_ABI",
                     "NV_RS_TARGET_STOCK_ABI"):
            self.env.pop(name, None)

    def make(self, *args, check=True):
        return subprocess.run(["make", "-C", str(self.root / "src/nvidia"), *map(str, args)],
                              env=self.env, capture_output=True, text=True, check=check)

    def compile_count(self):
        return self.log.read_text().count("compile\n")

    def test_changing_ibt_rebuilds_an_existing_rust_library_once(self):
        self.make(self.library, "NV_RS_KERNEL_IBT=0")
        self.assertNotIn("cf-protection=branch", self.library.read_text().splitlines())
        self.make(self.library, "NV_RS_KERNEL_IBT=1")
        self.assertIn("cf-protection=branch", self.library.read_text().splitlines())
        before = self.compile_count()
        self.make(self.library, "NV_RS_KERNEL_IBT=1")
        self.assertEqual(self.compile_count(), before)

    def test_target_stock_abi_selects_the_uvm_layouts(self):
        shutil.copyfile(ROOT / "tools/stock_abi.py", self.root / "tools/stock_abi.py")
        shutil.copytree(ROOT / "src/nvidia/src/profile", self.root / "src/nvidia/src/profile")
        probe = self.root / "probe.mk"
        probe.write_text(f"ROOT := {self.root}\ninclude $(ROOT)/utils.mk\n"
                         "word:;@echo $(NV_RS_UVM_ABI_620)\n")

        def word(target, name="TARGET_STOCK_ABI"):
            return subprocess.run(["make", "-s", "-f", str(probe), "word"], cwd=self.root,
                                  env=dict(self.env, **{name: target}), capture_output=True, text=True)

        # 615 and 621 are driver profiles only the modeset bridge serves: no UVM layouts, no parse error.
        for target, expected in (("", "0"), ("580", "0"), ("620", "1"), ("620.73.04", "1"),
                                 ("615", "none"), ("615.71.09", "none"), ("621.73.03", "none")):
            for name in ("TARGET_STOCK_ABI", "NV_RS_TARGET_STOCK_ABI"):
                with self.subTest(target=target, name=name):
                    proc = word(target, name)
                    self.assertEqual((proc.returncode, proc.stdout.strip()), (0, expected), proc.stderr)
        for target in ("570", "620.x", "6200"):
            with self.subTest(target=target):
                proc = word(target)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("unsupported target stock ABI", proc.stderr)

    def test_executable_path_with_spaces(self):
        self.make(self.library, f"RUSTC={self.compiler}")
        before = self.compile_count()
        self.make(self.library, f"RUSTC={self.compiler}")
        self.assertEqual(self.compile_count(), before)
        self.make("-B", self.library, f"RUSTC={self.compiler}")
        self.assertGreater(self.compile_count(), before)

    def test_command_line_path_matches_recipe_lookup(self):
        bindir = self.root / "compiler bin"
        bindir.mkdir()
        compiler = "nvdriver-test-rustc"
        (bindir / compiler).symlink_to(self.compiler)
        inherited = self.env["PATH"]
        override = f"{bindir}:{inherited}"
        args = (f"RUSTC={compiler}", "NV_RS_KERNEL_IBT=0")
        self.make(self.library, *args, f"PATH={override}")
        before = self.compile_count()
        self.make(self.library, *args, f"PATH={override}")
        self.assertEqual(self.compile_count(), before)
        self.make("-B", self.library, *args, f"PATH={override}")
        self.assertGreater(self.compile_count(), before)
        before = self.compile_count()
        original = self.library.read_bytes()
        self.env["PATH"] = override
        for force in ([], ["-B"]):
            with self.subTest(force=force):
                proc = self.make(*force, self.library, *args,
                                 f"PATH={inherited}", check=False)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("rustc not found", proc.stderr)
                self.assertEqual(self.library.read_bytes(), original)
                self.assertEqual(self.compile_count(), before)

    def test_missing_compiler_fails_even_with_cached_library(self):
        self.make(self.library, "NV_RS_KERNEL_IBT=0")
        before = self.compile_count()
        original = self.library.read_bytes()
        self.compiler.unlink()
        for compiler in ("", str(self.compiler)):
            for force in ([], ["-B"]):
                with self.subTest(compiler=compiler, force=force):
                    proc = self.make(*force, self.library, f"RUSTC={compiler}",
                                     "NV_RS_KERNEL_IBT=0", check=False)
                    self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertIn("rustc not found", proc.stderr)
                    self.assertNotIn("(ignored)", proc.stderr)
                    self.assertEqual(self.library.read_bytes(), original)
                    self.assertEqual(self.compile_count(), before)

    def test_non_executable_compiler_is_rejected(self):
        self.compiler.chmod(0o644)
        proc = self.make(self.library, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("rustc not found", proc.stderr)

    def test_clean_does_not_require_compiler(self):
        self.make(self.library)
        self.make("clean", "RUSTC=")
        self.assertFalse(self.library.exists())

    def test_nonzero_compiler_exit_is_fatal(self):
        self.make(self.library)
        original = self.library.read_bytes()
        self.compiler.write_text("#!/bin/sh\n[ \"$1\" != -vV ] || exit 0\nexit 23\n")
        proc = self.make("-B", self.library, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Error 23", proc.stderr)
        self.assertNotIn("(ignored)", proc.stderr)
        self.assertEqual(self.library.read_bytes(), original)

    def configure_arm64_scs(self):
        self.env["NV_RS_ARCH"] = "arm64"
        for name in ("NV_RS_KERNEL_SCS", "NV_RS_KERNEL_ARM64_PAC", "NV_RS_KERNEL_ARM64_BTI"):
            self.env.pop(name, None)
        for name in ("rust-toolchain.toml", "Cargo.lock"):
            shutil.copyfile(ROOT / name, self.root / name)
        cargo = self.root / "record-cargo"
        cargo.write_text(
            '#!/bin/sh\nset -eu\nfor out do :; done\nmkdir -p "$out"\n'
            'printf "%s\\n" "$RUSTFLAGS" > "$out/libcore-test.rlib"\n'
            'touch "$out/libcompiler_builtins-test.rlib"\n'
        )
        cargo.chmod(0o755)
        self.env["CARGO"] = str(cargo)
        (self.root / "headers/.config").write_text(
            "CONFIG_ARM64_PTR_AUTH_KERNEL=y\nCONFIG_SHADOW_CALL_STACK=y\n"
        )

    def test_direct_codegen_prepares_arm64_sysroot_before_first_compile(self):
        self.configure_arm64_scs()
        # Stop at the first rustc invocation, before any host linker is needed.
        self.compiler.write_text(
            '#!/bin/sh\nset -eu\n[ "$1" != -vV ] || exit 0\n'
            'for arg do case "$arg" in --sysroot=*) root=${arg#*=};; esac; done\n'
            'lib="$root/lib/rustlib/aarch64-unknown-none/lib"\n'
            'test -f "$lib/libcompiler_builtins.rlib"\n'
            'grep -q -- "-Z fixed-x18" "$lib/libcore.rlib"\n'
            'echo "sysroot ready" >&2\nexit 42\n'
        )
        for path, command, extra in (
            ("tests/software-manager/codegen.mk", ["make", "-f"], ""),
            ("tools/test_gpu_arch_codegen.sh", ["sh"], "-Cdebuginfo=0"),
        ):
            with self.subTest(path=path):
                script = self.root / path
                script.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, script)
                result = subprocess.run(
                    [*command, str(script)], cwd=self.root,
                    env=dict(self.env, RUST_KERNEL_EXTRA_FLAGS=extra),
                    capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("sysroot ready", result.stderr)

    def test_arm64_scs_uses_fixed_x18_without_unsupported_sanitizer(self):
        self.configure_arm64_scs()
        self.make(self.library)
        flags = self.library.read_text().splitlines()
        self.assertIn("branch-protection=pac-ret", flags)
        self.assertIn("fixed-x18", flags)
        root = Path(next(f.split("=", 1)[1] for f in flags if f.startswith("--sysroot=")))
        core = root / "lib/rustlib/aarch64-unknown-none/lib/libcore.rlib"
        self.assertIn("-Z fixed-x18", core.read_text())
        self.assertIn("-Cllvm-args=--max-store-memcpy=4096", flags)
        self.assertIn("-Cllvm-args=--max-store-memset=4096", flags)
        self.assertIn("-Cllvm-args=--max-store-memmove=32", flags)
        self.assertIn("unsafe-allow-abi-mismatch=branch-protection,fixed-x18", flags)
        self.assertNotIn("sanitizer=shadow-call-stack", flags)
        self.assertNotIn("target-feature=+reserve-x18", flags)


if __name__ == "__main__":
    unittest.main()
