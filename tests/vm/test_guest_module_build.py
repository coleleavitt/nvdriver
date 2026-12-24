"""Exercise the EDU module's staging and Kbuild includes without a kernel toolchain."""

import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GuestModuleBuildTests(unittest.TestCase):
    def _setup_checkout(self, scratch, with_src=False):
        checkout = scratch / "checkout"
        script = checkout / "tools/vm/build_guest_test.sh"
        script.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "tools/vm/build_guest_test.sh", script)
        shutil.copyfile(ROOT / "tools/vm/guest_rust.mk", script.with_name("guest_rust.mk"))
        (checkout / "utils.mk").write_text(
            "nv_rs_shell_quote = '$(1)'\n"
            "ifneq ($(NV_RS_ARCH):$(RUST_KERNEL_TARGET),x86_64:x86_64-unknown-none)\n"
            "$(error unsupported guest architecture)\n"
            "endif\n"
            "NV_RS_KERNEL_SLS ?= 1\n"
            "ifneq ($(NV_RS_KERNEL_SLS)$(VGX_BUILD)$(VGX_KVM_BUILD)$(VGX_DEVICE_VM_BUILD),1)\n"
            "$(error guest inherited a production override)\n"
            "endif\n"
            "NV_RS_ARM_SYSROOT_READY := $(OUT)/fixture.ready\n"
            "$(NV_RS_ARM_SYSROOT_READY):\n"
            "\t@printf ready > $@\n"
            "RUST_KERNEL_FLAGS := --cfg=guest_fixture\n"
            "export RUSTC_BOOTSTRAP := 1\n",
            encoding="utf-8",
        )
        for name in ("abi", "kernel-open"):
            (checkout / name).symlink_to(ROOT / name, target_is_directory=True)
        if with_src:
            (checkout / "tests/dma-mock").mkdir(parents=True)
            shutil.copyfile(
                ROOT / "tests/dma-mock/page_table_oracle.c",
                checkout / "tests/dma-mock/page_table_oracle.c",
            )
            (checkout / "tests/vm").mkdir(parents=True)
            for item in (ROOT / "tests/vm").iterdir():
                if item.is_file():
                    shutil.copyfile(item, checkout / "tests/vm" / item.name)
            (checkout / "tools/prepare_kernel_archive.py").write_text("# stub\n", encoding="utf-8")
            (checkout / "tools/vm/verify_rust_guest.py").write_text("# stub\n", encoding="utf-8")
            for rel, body in (
                ("src/common/abi/src/lib.rs", "// abi v1\n"),
                ("src/nvidia/src/lib.rs", "// core v1\n"),
                ("src/nvidia/kernel/lib.rs", "// kernel v1\n"),
            ):
                p = checkout / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")
        else:
            (checkout / "tests").symlink_to(ROOT / "tests", target_is_directory=True)
        external_target = scratch / "artifacts"
        external_target.mkdir()
        (checkout / "target").symlink_to(external_target, target_is_directory=True)
        kernel = scratch / "kernel"
        header = kernel / "include/linux/timer.h"
        header.parent.mkdir(parents=True)
        header.write_text("int timer_delete_sync(struct timer_list *);\n", encoding="utf-8")
        (kernel / "Makefile").write_text(
            "src := $(realpath $(M))\n"
            "srctree := $(CURDIR)\n"
            "objtree := $(CURDIR)\n"
            "include $(src)/Makefile\n"
            "modules:\n"
            '\t@test -n "$(filter -DNV_RS_HAVE_TIMER_DELETE_SYNC,$(ccflags-y))"\n',
            encoding="utf-8",
        )
        return checkout, script, kernel, external_target

    def test_external_target_uses_guest_kernel_header_probes(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            checkout, script, kernel, external_target = self._setup_checkout(scratch, with_src=False)

            # Run the actual staging commands and Makefile, skipping code generation.
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            # Keep failures inside the fixture even if a selector is ignored.
            make = bin_dir / "make"
            make.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = --no-print-directory ]; then\n'
                '  [ "$#" = 4 ] && [ "$4" = flags ] && [ "$2" = -f ] && [ "$3" = "$EXPECTED_GUEST_MAKEFILE" ] && '
                '[ "$KERNEL_OUTPUT" = "$EXPECTED_TREE" ] || '
                '{ echo "unexpected Rust make delegation" >&2; exit 97; }\n'
                '  printf "rust\\n" >> "$MAKE_LOG"\n'
                f'  exec "{shutil.which("make")}" "$@"\n'
                'fi\n'
                '[ "$1" = -C ] && [ "$2" = "$EXPECTED_TREE" ] || '
                '{ echo "unexpected kernel tree: $2" >&2; exit 98; }\n'
                'printf "kernel\\n" >> "$MAKE_LOG"\n'
                f'exec "{shutil.which("make")}" "$@"\n',
                encoding="utf-8",
            )
            make.chmod(0o755)
            (bin_dir / "rustc").symlink_to(shutil.which("true"))
            for selector in ("KERNEL_OUTPUT", "SYSOUT", "KERNEL_SOURCES", "KDIR", "SYSSRC"):
                with self.subTest(selector=selector):
                    make_log = scratch / "make-calls.txt"
                    make_log.write_text("")
                    env = dict(os.environ, RUSTC="true", EXPECTED_TREE=str(kernel), NV_RS_KERNEL_SLS="0", VGX_BUILD="1", NV_RS_ARCH="arm64",
                               EXPECTED_GUEST_MAKEFILE=str(checkout / "tools/vm/guest_rust.mk"),
                               MAKE_LOG=str(make_log), PATH=f"{bin_dir}:{os.environ['PATH']}")
                    for name in ("KERNEL_OUTPUT", "SYSOUT", "KERNEL_SOURCES", "KDIR", "SYSSRC"):
                        env.pop(name, None)
                    env.pop("NV_RS_KBUILD_JOBS", None)
                    env[selector] = str(kernel)
                    if selector == "KERNEL_OUTPUT":
                        env["RUSTC"] = ""
                        # The public Make target exports command-line variables
                        # (including explicitly empty values) through MAKEFLAGS.
                        result = subprocess.run(
                            [shutil.which("make"), "-f", "-", "RUSTC=",
                             "RUST_KERNEL_FLAGS=bad", "RUST_GUEST_FLAGS=bad"],
                            input=f'all:\n\t@sh "{script}"\n',
                            env=env, capture_output=True, text=True,
                        )
                    else:
                        result = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(make_log.read_text().splitlines(), ["rust", "kernel"])
                    if selector == "KERNEL_OUTPUT":
                        compiler = external_target / "vm-module/rust-compiler.txt"
                        self.assertEqual(compiler.read_text().strip(), str(bin_dir / "rustc"))
                        flags = compiler.with_name("rust-flags.txt").read_text()
                        self.assertIn("--cfg=guest_fixture", flags)
                        self.assertNotIn("bad", flags)
                        # Also exercise an environment-preference override.
                        make_log.write_text("")
                        result = subprocess.run(
                            [shutil.which("make"), "-e", "-f", "-"],
                            input=f'all:\n\t@sh "{script}"\n',
                            env=dict(env, RUST_KERNEL_FLAGS="bad", RUST_GUEST_FLAGS="bad"),
                            capture_output=True, text=True,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertEqual(make_log.read_text().splitlines(), ["rust", "kernel"])
                        self.assertEqual(compiler.read_text().strip(), str(bin_dir / "rustc"))
                        flags = compiler.with_name("rust-flags.txt").read_text()
                        self.assertIn("--cfg=guest_fixture", flags)
                        self.assertNotIn("bad", flags)

            self._check_staged_headers(external_target / "vm-module")

    def test_real_guest_flags_require_lock_and_keep_kernel_policy(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            checkout, script, _, external_target = self._setup_checkout(scratch)
            shutil.copyfile(ROOT / "utils.mk", checkout / "utils.mk")
            shutil.copyfile(ROOT / "tools/timer-timeout-build-product.py",
                            checkout / "tools/timer-timeout-build-product.py")
            kernel = checkout / " kernel $headers"
            kernel.mkdir()
            (kernel / ".config").write_text(
                "CONFIG_X86_KERNEL_IBT=y\nCONFIG_MITIGATION_SLS=y\n"
                "CONFIG_MITIGATION_RETHUNK=y\nCONFIG_CALL_PADDING=y\n"
                "CONFIG_FUNCTION_PADDING_BYTES=32\n",
                encoding="utf-8",
            )
            out = external_target / "vm-module"
            out.mkdir()
            lock = out / ".build.lock"
            lock.touch()
            production = external_target / "build-product"
            production.mkdir()
            sentinel = production / "config.json"
            sentinel.write_text("untouched", encoding="utf-8")
            args = [
                "make", "--no-print-directory", "-f",
                str(script.with_name("guest_rust.mk")),
                "RUSTC=true",
                "RUST_KERNEL_FLAGS=bad", "RUST_GUEST_FLAGS=bad",
                f"RUST_RECEIPT_DIR={production}",
                f"RUST_BUILD_PRODUCT_RECEIPT={sentinel}",
                f"RUST_CALL_PADDING_RECEIPT={production / 'call-padding.txt'}",
                f"RUST_FLAGS_RECEIPT={production / 'rust-flags.txt'}",
                f"RUST_BINUTILS_RECEIPT={production / 'binutils.txt'}",
                "flags",
            ]
            env = dict(os.environ, KERNEL_OUTPUT=kernel.name)
            # Reject an invocation with no descriptor, and one with an open
            # descriptor of the right inode but no lock, before any receipt.
            for invocation in (
                args,
                ["sh", "-c", 'exec 9>>"$1"; shift; exec "$@"', "sh", str(lock), *args],
            ):
                result = subprocess.run(invocation, cwd=checkout, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Run build_guest_test.sh", result.stderr)
                self.assertFalse((out / "build-product").exists())
            result = subprocess.run(
                ["sh", "-c", 'exec 9>>"$1"; flock -x 9; shift; exec "$@"',
                 "sh", str(lock), *args], cwd=checkout, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            flags = (out / "rust-flags.txt").read_text(encoding="utf-8")
            for expected in ("--target=x86_64-unknown-none", "cf-protection=branch",
                             "+harden-sls-ret,+harden-sls-ijmp", "function-return=thunk-extern",
                             "patchable-function-entry=32,32"):
                self.assertIn(expected, flags)
            self.assertNotIn("bad", flags)
            self.assertEqual(sentinel.read_text(), "untouched")
            self.assertEqual(list(production.iterdir()), [sentinel])
            self.assertTrue((out / "build-product/config.json").is_file())

    def _check_staged_headers(self, out):
        # A new #include "x.h" in a staged source needs x.h in the copy lists (a5b77617 broke guest_build so).
        # Includes under #if are skipped: those are the host-fixture mocks (dma_mock.h, ...), never staged.
        def unconditional_includes(text):
            depth = 0
            for line in text.splitlines():
                d = line.strip()
                if d.startswith("#if"):
                    depth += 1
                elif d.startswith("#endif"):
                    depth -= 1
                elif depth == 0 and (m := re.match(r'#include "([^"]+)"', d)):
                    yield m.group(1)

        sources = list(out.glob("*.c"))
        self.assertIn(out / "rmapi_node.c", sources)
        missing = sorted(
            f"{src.name}: {inc}"
            for src in sources
            for inc in unconditional_includes(src.read_text(encoding="utf-8"))
            if not (out / inc).exists()
        )
        self.assertEqual(missing, [])

    def test_kbuild_jobs_validation_and_forwarding(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            _, script, kernel, _ = self._setup_checkout(scratch, with_src=False)
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            make_args_log = scratch / "make_args.log"
            make = bin_dir / "make"
            make.write_text(
                '#!/bin/sh\n'
                f'if [ "$1" = --no-print-directory ]; then exec "{shutil.which("make")}" "$@"; fi\n'
                f'printf "%s\\n" "$*" > "{make_args_log}"\n'
                '[ "$1" = -C ] && [ "$2" = "$EXPECTED_TREE" ] || exit 98\n',
                encoding="utf-8",
            )
            make.chmod(0o755)
            base_env = dict(
                os.environ,
                RUSTC="true",
                KERNEL_OUTPUT=str(kernel),
                EXPECTED_TREE=str(kernel),
                PATH=f"{bin_dir}:{os.environ['PATH']}",
            )
            for bad in ("0", "00", "abc", "-1"):
                with self.subTest(bad=bad):
                    env = dict(base_env, NV_RS_KBUILD_JOBS=bad)
                    res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                    self.assertEqual(res.returncode, 2)
                    self.assertFalse(make_args_log.exists())

            env = dict(base_env, NV_RS_KBUILD_JOBS="3")
            res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn(f"-C {kernel} -j3 ", make_args_log.read_text(encoding="utf-8"))

    def test_incremental_receipts_skip_unchanged_and_invalidate_on_edits(self):
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            checkout, script, kernel, external_target = self._setup_checkout(scratch, with_src=True)
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            log_file = scratch / "invocations.log"
            seq_file = scratch / "seq.log"

            def write_stub(name, body):
                p = bin_dir / name
                p.write_text("#!/bin/sh\n" + body, encoding="utf-8")
                p.chmod(0o755)
                return p

            write_stub(
                "gcc",
                'if [ "${1:-}" = "--version" ]; then echo "gcc (stub) 14.0"; exit 0; fi\n'
                f'echo "gcc" >> "{log_file}"\n'
                'out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    if [ "$1" = "-o" ]; then shift; out=$1; fi\n'
                '    shift\n'
                'done\n'
                'printf "bin" > "$out"\n'
                'chmod +x "$out"\n',
            )
            fake_rustc = write_stub(
                "rustc",
                'if [ "${1:-}" = "-vV" ]; then echo "rustc 1.100.0-stub"; exit 0; fi\n'
                '[ "$RUSTC_BOOTSTRAP" = 1 ] && [ "$1" = --cfg=guest_fixture ] || exit 96\n'
                'crate="" ; out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    case "$1" in\n'
                '        --crate-name) shift; crate=$1 ;;\n'
                '        -o) shift; out=$1 ;;\n'
                '    esac\n'
                '    shift\n'
                'done\n'
                f'echo "rustc:$crate" >> "{log_file}"\n'
                f'echo x >> "{seq_file}"\n'
                f'printf "%s:%s\\n" "$crate" "$(wc -l < "{seq_file}")" > "$out"\n',
            )
            ld_ver_file = scratch / "ld_ver.txt"
            ld_ver_file.write_text("GNU ld (stub) 2.42\n", encoding="utf-8")
            write_stub(
                "ld",
                f'if [ "${{1:-}}" = "--version" ]; then cat "{ld_ver_file}"; exit 0; fi\n'
                f'echo "ld" >> "{log_file}"\n'
                'out=""\n'
                'while [ $# -gt 0 ]; do\n'
                '    if [ "$1" = "-o" ]; then shift; out=$1; fi\n'
                '    shift\n'
                'done\n'
                'printf "obj" > "$out"\n',
            )
            write_stub(
                "objcopy",
                'if [ "${1:-}" = "--version" ]; then echo "GNU objcopy (stub) 2.42"; exit 0; fi\n'
                'exit 0\n',
            )
            py_args = scratch / "python3_args.log"
            write_stub("python3", f'if [ "$1" = -c ]; then exec "{shutil.which("python3")}" "$@"; fi\necho "$*" >> "{py_args}"\nexit 0\n')
            for tool in ("ar", "nm", "llvm-ar-stub"):
                write_stub(tool, f'if [ "${{1:-}}" = "--version" ]; then echo "{tool} (stub) 1.0"; fi\nexit 0\n')
            # Like llvm-nm: the first line is the same for every release, the version follows it.
            nm_ver_file = scratch / "llvm_nm_ver.txt"
            nm_ver_file.write_text("  LLVM version 18.1.8\n", encoding="utf-8")
            write_stub(
                "llvm-nm-stub",
                'if [ "${1:-}" = "--version" ]; then\n'
                '    echo "llvm-nm, compatible with GNU nm"\n'
                f'    cat "{nm_ver_file}"\n'
                'fi\nexit 0\n',
            )
            write_stub(
                "make",
                f'if [ "$1" = --no-print-directory ]; then exec "{shutil.which("make")}" "$@"; fi\n'
                'exit 0\n',
            )

            env = dict(
                os.environ,
                RUSTC=str(fake_rustc),
                KERNEL_OUTPUT=str(kernel),
                NV_RS_KBUILD_JOBS="2",
                PATH=f"{bin_dir}:{os.environ['PATH']}",
            )
            # The defaults are under test first: a developer's own AR or NM must not reach it.
            env.pop("AR", None)
            env.pop("NM", None)

            def run_once():
                log_file.write_text("", encoding="utf-8")
                res = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                return [line for line in log_file.read_text(encoding="utf-8").splitlines() if line]

            # A caller-selected compiler name is an opaque pathname.
            literal_rustc = bin_dir / "rustc$literal\n"
            literal_rustc.symlink_to(fake_rustc)
            env["RUSTC"] = str(literal_rustc)

            # 1. Cold build runs gcc, all 3 Rust stages, and ld.
            self.assertEqual(
                run_once(),
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )
            self.assertEqual(
                (external_target / "vm-module/rust-compiler.txt").read_bytes(),
                os.fsencode(literal_rustc) + b"\n",
            )
            # The archive step gets the default ar and nm when AR and NM are not set.
            def archive_tools():
                calls = [
                    line for line in py_args.read_text(encoding="utf-8").splitlines()
                    if "prepare_kernel_archive.py" in line
                ]
                return calls[-1].split(" --ar ", 1)[1]

            self.assertEqual(archive_tools(), "ar --nm nm")
            # 2. Unchanged warm rebuild skips all cached Rust stages (gcc always rebuilds rmapi_user_test).
            self.assertEqual(run_once(), ["gcc"])
            # 3. Editing kernel-only Rust rebuilds only vm_rust_backing + ld.
            (checkout / "src/nvidia/kernel/lib.rs").write_text("// kernel v2\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 4. Editing ABI Rust invalidates all 3 Rust stages.
            (checkout / "src/common/abi/src/lib.rs").write_text("// abi v2\n", encoding="utf-8")
            self.assertEqual(
                run_once(),
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )
            # 5. Tampering with an output artifact invalidates its receipt.
            (external_target / "vm-module/rust_backing.o_binary").write_bytes(b"corrupt")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 6. Upgrading ld invalidates rust_backing.o_binary even when sources are unchanged.
            ld_ver_file.write_text("GNU ld (stub) 2.43\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 6b. AR and NM select the archive tools, and a different tool invalidates the receipt.
            py_args.write_text("", encoding="utf-8")
            env.update(AR="llvm-ar-stub", NM="llvm-nm-stub")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            self.assertEqual(archive_tools(), "llvm-ar-stub --nm llvm-nm-stub")
            self.assertEqual(run_once(), ["gcc"])
            # A new release of the selected nm behind the same first line invalidates the receipt.
            nm_ver_file.write_text("  LLVM version 19.1.7\n", encoding="utf-8")
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            self.assertEqual(run_once(), ["gcc"])
            del env["AR"], env["NM"]
            self.assertEqual(run_once(), ["gcc", "rustc:vm_rust_backing", "ld"])
            # 7. Changing the flags resolved by guest_rust.mk invalidates all three stages.
            with (checkout / "utils.mk").open("a", encoding="utf-8") as settings:
                settings.write("RUST_KERNEL_FLAGS += --cfg=another_flag\n")
            self.assertEqual(
                run_once(),
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )
            # 8. Without flock, receipts are not reused (all Rust stages rebuild cleanly).
            no_flock_bin = scratch / "no_flock_bin"
            no_flock_bin.mkdir()
            for tool in ("sh", "dirname", "chmod", "uname", "mkdir", "cp", "cmp", "rm", "mv", "cat", "sed", "grep", "head", "nproc", "getconf", "find", "sort", "sha256sum", "ar", "nm", "wc"):
                resolved = shutil.which(tool)
                if resolved:
                    (no_flock_bin / tool).symlink_to(resolved)
            no_flock_env = dict(env, PATH=f"{bin_dir}:{no_flock_bin}")
            log_file.write_text("", encoding="utf-8")
            res = subprocess.run(["sh", str(script)], env=no_flock_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertEqual(
                [line for line in log_file.read_text(encoding="utf-8").splitlines() if line],
                ["gcc", "rustc:nv_rs_abi", "rustc:nv_rs_core", "rustc:vm_rust_backing", "ld"],
            )

    def test_guest_module_stages_and_builds_acpi_power_adapter(self):
        # rmapi_node.c includes acpi_power_adapter.h and its procfs "power" file calls
        # nv_rs_acpi_nvpcf_present() in the EDU build too, so the staging manifest must copy
        # acpi_power_adapter.{c,h} and Kbuild must link acpi_power_adapter.o (the adapter's
        # non-ACPI branch provides the stub that returns false).
        with tempfile.TemporaryDirectory() as work:
            scratch = Path(work)
            _, script, kernel, external_target = self._setup_checkout(scratch, with_src=False)
            bin_dir = scratch / "bin"
            bin_dir.mkdir()
            for name in ("gcc", "ld", "objcopy", "python3"):
                (bin_dir / name).symlink_to(shutil.which("true"))
            env = dict(os.environ, RUSTC="true", KERNEL_OUTPUT=str(kernel),
                       PATH=f"{bin_dir}:{os.environ['PATH']}")
            env.pop("NV_RS_KBUILD_JOBS", None)
            result = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = external_target / "vm-module"
            self.assertEqual((out / "fixture.ready").read_text(), "ready")
            for name in ("acpi_power_adapter.c", "acpi_power_adapter.h"):
                self.assertTrue((out / name).is_file(), f"{name} was not staged")
            makefile = (out / "Makefile").read_text(encoding="utf-8")
            objects = next(line for line in makefile.splitlines()
                           if line.startswith("nv_rs_edu_test-y :="))
            self.assertIn("acpi_power_adapter.o", objects.split())

    def test_guest_backing_exports_and_anchors_the_ga10x_power_symbols(self):
        # The EDU module links rust_backing.o, so it needs stubs for the GA10x hooks called by
        # the adapter's CONFIG_ACPI && CONFIG_X86 branch and -u anchors to retain them.
        script_text = (ROOT / "tools/vm/build_guest_test.sh").read_text(encoding="utf-8")
        backing_text = (ROOT / "tests/vm/rust_backing.rs").read_text(encoding="utf-8")
        for symbol in (
            "nv_rs_ga10x_set_power_source",
            "nv_rs_ga10x_set_aux_power_state",
            "nv_rs_ga10x_nvpcf_event",
            "nv_rs_ga10x_sleep_step",
        ):
            self.assertIn(f"-u {symbol}", script_text, f"{symbol} has no -u anchor")
            self.assertRegex(
                backing_text,
                r'#\[unsafe\(no_mangle\)\]\s*pub extern "C" fn ' + symbol + r"\(",
                f"{symbol} is not exported by the guest rust_backing",
            )


if __name__ == "__main__":
    unittest.main()
