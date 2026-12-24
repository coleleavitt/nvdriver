#!/usr/bin/env python3
"""Offline validation tests for packaging/fedora/ DKMS RPM packaging."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
FEDORA_DIR = REPO_ROOT / "packaging/fedora"
SPEC_PATH = FEDORA_DIR / "nvdriver-dkms.spec"


def _parse_kv_file(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _non_comment_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _extract_spec_section(spec_text: str, section: str) -> str:
    headers = "description|prep|build|install|check|clean|pre|post|preun|postun|files|changelog"
    pattern = re.compile(
        rf"^%{re.escape(section)}\s*$\n(.*?)(?=^%(?:{headers})\b|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(spec_text)
    assert match is not None, f"missing %{section} section in {SPEC_PATH}"
    return match.group(1)


def _extract_install_sh_udev_rules(install_sh_text: str) -> str:
    match = re.search(
        r"/etc/udev/rules\.d/70-nvdriver\.rules[^\n]*<<'EOF'\n(.*?)\nEOF$",
        install_sh_text,
        re.DOTALL | re.MULTILINE,
    )
    assert match is not None, "could not locate 70-nvdriver.rules heredoc in install.sh"
    return match.group(1)


class FedoraPackagingTests(unittest.TestCase):
    def test_required_files_exist_and_no_duplicated_sources(self) -> None:
        for rel in ("nvdriver-dkms.spec", "nvdriver.conf", "README.md"):
            self.assertTrue((FEDORA_DIR / rel).is_file(), f"missing packaging/fedora/{rel}")
        # Generated from root dkms.conf and install.sh during package build (AGENTS.md §4).
        self.assertFalse(
            (FEDORA_DIR / "dkms.conf").exists(),
            "packaging/fedora/dkms.conf must be generated from root dkms.conf, not duplicated",
        )
        self.assertFalse(
            (FEDORA_DIR / "70-nvdriver.rules").exists(),
            "packaging/fedora/70-nvdriver.rules must be generated from install.sh, not duplicated",
        )

    def test_spec_metadata_matches_dkms_conf(self) -> None:
        dkms = _parse_kv_file((REPO_ROOT / "dkms.conf").read_text(encoding="utf-8"))
        expected_version = dkms["PACKAGE_VERSION"].strip('"')
        spec_text = SPEC_PATH.read_text(encoding="utf-8")

        fields: dict[str, str] = {}
        for line in spec_text.splitlines():
            if line.startswith(("%global ", "%define ")):
                continue
            if line.startswith("%"):
                break
            if ":" in line and not line.startswith("#"):
                key, val = line.split(":", 1)
                fields.setdefault(key.strip(), val.strip())

        self.assertEqual(fields["Name"], "nvdriver-dkms")
        self.assertEqual(fields["Version"], expected_version)
        self.assertEqual(fields["License"], "MIT")
        self.assertEqual(fields["Source0"], "nvdriver-%{version}.tar.gz")
        self.assertEqual(fields["Source1"], "nvdriver.conf")
        archs = fields["ExclusiveArch"].split()
        self.assertIn("x86_64", archs)
        self.assertIn("aarch64", archs)

        build_requires = {
            tok.strip(",")
            for line in spec_text.splitlines()
            if line.startswith("BuildRequires:")
            for tok in line.split(":", 1)[1].split()
        }
        self.assertIn("systemd-rpm-macros", build_requires)

        requires_list = [
            tok.strip(",")
            for line in spec_text.splitlines()
            if line.startswith("Requires:")
            for tok in line.split(":", 1)[1].split()
        ]
        self.assertEqual(
            len(requires_list),
            len(set(requires_list)),
            f"duplicate Requires entries found: {requires_list}",
        )
        requires = set(requires_list)
        for dep in (
            "dkms",
            "gcc",
            "make",
            "binutils",
            "kmod",
            "python3",
            "zstd",
            "elfutils-libelf-devel",
            "openssl",
        ):
            self.assertIn(dep, requires)
        self.assertRegex(spec_text, r"(?m)^Requires\(post\):\s*dkms\s*$")
        self.assertRegex(spec_text, r"(?m)^Requires\(preun\):\s*dkms\s*$")

        prep_sec = _extract_spec_section(spec_text, "prep")
        self.assertIn("%autosetup -n nvdriver-%{version}", prep_sec)

        changelog_sec = _extract_spec_section(spec_text, "changelog")
        first_entry = changelog_sec.splitlines()[0]
        release = fields["Release"].removesuffix("%{?dist}")
        self.assertTrue(first_entry.endswith(f"- {expected_version}-{release}"))

        files_sec = _extract_spec_section(spec_text, "files")
        self.assertIn("%{_usrsrc}/nvdriver-%{version}", files_sec)
        self.assertIn("%{_udevrulesdir}/70-nvdriver.rules", files_sec)
        self.assertIn("%config(noreplace) %{_sysconfdir}/modprobe.d/nvdriver.conf", files_sec)
        self.assertIn("%license LICENSE", files_sec)

    def test_install_section_copies_required_dkms_sources(self) -> None:
        install_sec = _extract_spec_section(SPEC_PATH.read_text(encoding="utf-8"), "install")
        for required in (
            "Makefile",
            "utils.mk",
            "version.mk",
            "Cargo.toml",
            "Cargo.lock",
            "rust-toolchain.toml",
            "src",
            "kernel-open",
            "tools/check_kernel_module.py",
            "tools/check_uvm_symbol_conformance.py",
            "tools/check_modeset_symbol_conformance.py",
            "tools/timer-timeout-build-product.py",
            "tools/prepare_kernel_archive.py",
            "tools/bridge_modversions.py",
            "tools/stock_abi.py",
        ):
            self.assertIn(required, install_sec, f"%install missing {required}")

    def test_dkms_conf_awk_validates_version(self) -> None:
        dkms_path = REPO_ROOT / "dkms.conf"
        dkms = _parse_kv_file(dkms_path.read_text(encoding="utf-8"))
        version = dkms["PACKAGE_VERSION"].strip('"')

        install_sec = _extract_spec_section(SPEC_PATH.read_text(encoding="utf-8"), "install")
        match = re.search(r"awk -v ver=\"%\{version\}\" '([^']+)' dkms\.conf", install_sec)
        self.assertIsNotNone(match, "could not find dkms.conf awk recipe in %install")
        assert match is not None
        awk_program = match.group(1)

        ok = subprocess.run(
            ["awk", "-v", f"ver={version}", awk_program, str(dkms_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.stdout, dkms_path.read_text(encoding="utf-8"))

        bad_ver = subprocess.run(
            ["awk", "-v", "ver=9.9.9", awk_program, str(dkms_path)],
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(bad_ver.returncode, 0, "awk recipe should reject mismatched PACKAGE_VERSION")

        with tempfile.TemporaryDirectory() as td:
            for name, content in {
                "missing.conf": 'PACKAGE_NAME="nvdriver"\n',
                "dup.conf": f'PACKAGE_VERSION="{version}"\nPACKAGE_VERSION="{version}"\n',
                "unquoted.conf": f"PACKAGE_VERSION={version}\n",
                "single_quoted.conf": f"PACKAGE_VERSION='{version}'\n",
                "trailing_comment.conf": f'PACKAGE_VERSION="{version}" # comment\n',
            }.items():
                bad = Path(td) / name
                bad.write_text(content, encoding="utf-8")
                self.assertNotEqual(
                    subprocess.run(
                        ["awk", "-v", f"ver={version}", awk_program, str(bad)],
                        capture_output=True,
                        check=False,
                    ).returncode,
                    0,
                    f"awk recipe should reject {name}",
                )

    def test_udev_rules_awk_matches_install_sh(self) -> None:
        install_sec = _extract_spec_section(SPEC_PATH.read_text(encoding="utf-8"), "install")
        match = re.search(r"awk '([^']+)' install\.sh > 70-nvdriver\.rules\.tmp", install_sec)
        self.assertIsNotNone(match, "could not find 70-nvdriver.rules awk recipe in %install")
        assert match is not None
        awk_program = match.group(1).replace("%%", "%")

        install_sh_path = REPO_ROOT / "install.sh"
        expected_rules = _extract_install_sh_udev_rules(install_sh_path.read_text(encoding="utf-8"))
        gen = subprocess.run(
            ["awk", awk_program, str(install_sh_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("nvdriver-dkms", gen.stdout.splitlines()[0])
        self.assertEqual(_non_comment_lines(gen.stdout), _non_comment_lines(expected_rules))
        self.assertEqual(
            _extract_install_sh_udev_rules(
                "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nA=1\nEOF_NOTE=1\nB=2\nEOF\n"
            ),
            "A=1\nEOF_NOTE=1\nB=2",
        )

        with tempfile.TemporaryDirectory() as td:
            bad_cases = {
                "missing.sh": "#!/bin/sh\n",
                "dup.sh": (
                    "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nA=1\nEOF\n"
                    "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nB=2\nEOF\n"
                ),
                "unterm.sh": "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nA=1\n",
                "empty.sh": "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nEOF\n",
                "double_quoted.sh": 'tee /etc/udev/rules.d/70-nvdriver.rules <<"EOF"\nA=1\nEOF\n',
                "extra_double_quoted.sh": (
                    "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\nA=1\nEOF\n"
                    'tee /etc/udev/rules.d/70-nvdriver.rules <<"EOF"\nB=2\nEOF\n'
                ),
                "comments_only.sh": "tee /etc/udev/rules.d/70-nvdriver.rules <<'EOF'\n# just a comment\n\nEOF\n",
            }
            for name, content in bad_cases.items():
                bad = Path(td) / name
                bad.write_text(content, encoding="utf-8")
                self.assertNotEqual(
                    subprocess.run(["awk", awk_program, str(bad)], capture_output=True, check=False).returncode,
                    0,
                    f"awk recipe should reject {name}",
                )

    def test_modprobe_default_matches_safe_autoload_off(self) -> None:
        forbidden = (
            re.compile(r"^(?:blacklist|install|alias)\s+nvidia"),
            re.compile(r"^alias\s+char-major-195\b"),
        )
        lines = _non_comment_lines((FEDORA_DIR / "nvdriver.conf").read_text(encoding="utf-8"))
        for line in lines:
            for pattern in forbidden:
                self.assertNotRegex(line, pattern)
            self.assertNotIn("uvm_sysfs_compat=1", line)
        self.assertEqual(lines, ["options nvidia_rs runtime_engines=1 pci_target=*"])

        for bad in (
            "blacklist nvidia_uvm",
            "install nvidia_drm /bin/false",
            "alias nvidia nvidia_rs",
            "alias char-major-195-* nvidia_rs",
        ):
            self.assertTrue(any(p.search(bad) for p in forbidden), f"guard missed {bad!r}")
        self.assertFalse(any(p.search("softdep nvidia_rs pre: video") for p in forbidden))

    def test_scriptlets_pass_sh_syntax_and_dkms_lifecycle(self) -> None:
        dkms = _parse_kv_file((REPO_ROOT / "dkms.conf").read_text(encoding="utf-8"))
        version = dkms["PACKAGE_VERSION"].strip('"')
        spec_text = SPEC_PATH.read_text(encoding="utf-8")
        for section in ("post", "preun", "postun"):
            script = _extract_spec_section(spec_text, section).replace("%{version}", version)
            proc = subprocess.run(["sh", "-n"], input=script, text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, f"%{section} syntax error: {proc.stderr}")

        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()
            state_dir = Path(td) / "dkms-state"
            state_dir.mkdir()
            running_kver = os.uname().release
            arch = os.uname().machine
            cache = state_dir / "cache" / "nvdriver" / version
            log_path = Path(td) / "dkms.log"
            fake_dkms = bin_dir / "dkms"
            fake_dkms.write_text(
                "#!/bin/sh\n"
                'set -eu\n'
                f'STATE="{state_dir}"\n'
                f'printf "%s\\n" "$*" >> "{log_path}"\n'
                'cmd="$1"; shift\n'
                'ver="" kver="" archive=""\n'
                'while [ $# -gt 0 ]; do\n'
                '  case "$1" in\n'
                '    -v) ver="$2"; shift 2 ;;\n'
                '    -k) kver="$2"; shift 2 ;;\n'
                '    --archive=*) archive="${1#*=}"; shift ;;\n'
                '    *) shift ;;\n'
                '  esac\n'
                'done\n'
                'tree="$STATE/cache/nvdriver/$ver"\n'
                'rel="$kver/$(uname -m)/module"\n'
                'case "$cmd" in\n'
                '  status)\n'
                '    if [ "${FAKE_DKMS_STATUS_FAIL:-0}" = 1 ]; then exit 1; fi\n'
                '    if [ "${FAKE_HIDE_STATUS:-0}" = 1 ]; then exit 0; fi\n'
                '    if [ -z "$ver" ]; then\n'
                '      if [ -n "${FAKE_EXTRA_INSTALLED:-}" ]; then printf "%s\\n" "$FAKE_EXTRA_INSTALLED"; fi\n'
                '      for inst in "$STATE"/inst-*; do\n'
                '        [ -f "$inst" ] || continue\n'
                '        echo "nvdriver/${inst##*/inst-}, $(uname -r), x86_64: installed"\n'
                '      done\n'
                '    fi\n'
                '    if [ -n "$ver" ] && [ -f "$STATE/reg-$ver" ]; then\n'
                '      st="added"\n'
                '      [ -f "$STATE/inst-$ver" ] && st="installed"\n'
                '      echo "nvdriver/$ver, 6.12.0, x86_64: $st"\n'
                '    fi\n'
                '    exit 0\n'
                '    ;;\n'
                '  add)\n'
                '    [ "${FAKE_DKMS_ADD_FAIL:-0}" = 1 ] && exit 1\n'
                '    [ -f "$STATE/reg-$ver" ] && exit 3\n'
                '    : > "$STATE/reg-$ver"\n'
                '    exit 0\n'
                '    ;;\n'
                '  mktarball)\n'
                '    [ "${FAKE_BACKUP_FAIL:-0}" = 1 ] && exit 1\n'
                '    work="$(mktemp -d "$STATE/save.XXXXXXXX")"\n'
                '    mkdir -p "$work/dkms_main_tree/$rel" "$work/dkms_binaries_only"\n'
                '    cp "$tree/source/dkms.conf" "$work/dkms_binaries_only/"\n'
                '    echo "$ver" > "$work/dkms_binaries_only/PACKAGE_VERSION"\n'
                '    cp "$tree/$rel/"* "$work/dkms_main_tree/$rel/"\n'
                '    case "${BAD_BACKUP:-}" in\n'
                '      missing) rm "$work/dkms_main_tree/$rel/nvidia_rs.ko" ;;\n'
                '      corrupt) echo BAD > "$work/dkms_main_tree/$rel/nvidia_rs.ko" ;;\n'
                '      truncated) : > "$work/dkms_main_tree/$rel/nvidia_rs.ko" ;;\n'
                '    esac\n'
                '    COPYFILE_DISABLE=1 tar -czf "$archive" -C "$work" .\n'
                '    ;;\n'
                '  ldtarball)\n'
                '    [ "${FAKE_LOAD_FAIL:-0}" = 1 ] && exit 3\n'
                '    work="$(mktemp -d "$STATE/load.XXXXXXXX")"\n'
                '    tar -xzf "$archive" -C "$work"\n'
                '    ver="$(cat "$work/dkms_binaries_only/PACKAGE_VERSION")"\n'
                '    for saved in "$work"/dkms_main_tree/*; do\n'
                '      kver="${saved##*/}"\n'
                '      dest="$STATE/cache/nvdriver/$ver/$kver/$(uname -m)/module"\n'
                '      cp "$saved/$(uname -m)/module/"* "$dest/"\n'
                '      [ "${BAD_RESTORE:-0}" = 0 ] || echo BAD > "$dest/nvidia_rs.ko"\n'
                '      echo "$ver/$kver" > "$STATE/restored"\n'
                '    done\n'
                '    echo "DKMS tree already contains: nvdriver/$ver" >&2\n'
                '    exit 3\n'
                '    ;;\n'
                '  build)\n'
                '    if [ -d "$tree/$rel" ]; then echo NEW > "$tree/$rel/nvidia_rs.ko"; fi\n'
                '    [ "${FAKE_DKMS_BUILD_FAIL:-0}" = 1 ] && exit 1\n'
                '    : > "$STATE/built-$ver"\n'
                '    exit 0\n'
                '    ;;\n'
                '  install)\n'
                '    if [ "${FAKE_DKMS_INSTALL_FAIL:-0}" = 1 ] || [ "${FAIL_KERNEL:-}" = "$kver" ]; then\n'
                '      rm -f "$STATE/inst-$ver"\n'
                '      [ -f "$STATE/restored" ] && [ "$(cat "$STATE/restored")" = "$ver/$kver" ] || exit 1\n'
                '    fi\n'
                '    : > "$STATE/inst-$ver"\n'
                '    exit 0\n'
                '    ;;\n'
                '  remove)\n'
                '    [ "${FAKE_DKMS_REMOVE_FAIL:-0}" = 1 ] && exit 1\n'
                f'    if [ "${{FAKE_DKMS_REMOVE_NEEDS_SRC:-0}}" = 1 ] && [ ! -d "{td}/usrsrc/nvdriver-$ver" ]; then exit 1; fi\n'
                '    rm -f "$STATE/reg-$ver" "$STATE/built-$ver" "$STATE/inst-$ver"\n'
                '    exit 0\n'
                '    ;;\n'
                'esac\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_dkms.chmod(0o755)
            fake_rpm = bin_dir / "rpm"
            fake_rpm.write_text(
                '#!/bin/sh\n[ "$*" = \'-q --qf %{VERSION}\\n nvdriver-dkms\' ] || exit 1\n'
                '[ "${FAIL_RPM_QUERY:-0}" = 0 ] || exit 1\n'
                f'printf "%s\\n" "{version}" "9.9.9"\n',
                encoding="utf-8",
            )
            fake_rpm.chmod(0o755)
            base_env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', os.defpath)}")

            fake_headers = Path(td) / "headers-present"
            fake_headers.mkdir()
            missing_headers = Path(td) / "headers-missing"
            usrsrc_dir = Path(td) / "usrsrc"
            usrsrc_dir.mkdir()

            def render(
                section: str,
                ver: str,
                *,
                headers_dir: Path = fake_headers,
                modules_root: Path | None = None,
            ) -> str:
                hdr_expr = f"{modules_root}/${{kver}}/build" if modules_root is not None else str(headers_dir)
                return (
                    _extract_spec_section(spec_text, section)
                    .replace("%{version}", ver)
                    .replace("%%{VERSION}", "%{VERSION}")
                    .replace("/var/lib/nvdriver-dkms", str(state_dir))
                    .replace("/etc/dkms", str(state_dir / "etc"))
                    .replace("/var/lib/dkms", str(state_dir / "cache"))
                    .replace("%{_usrsrc}", str(usrsrc_dir))
                    .replace("/lib/modules/${kver}/build", hdr_expr)
                )

            def reset_state() -> None:
                for p in state_dir.iterdir():
                    if p.is_dir():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                for p in usrsrc_dir.iterdir():
                    if p.is_dir():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                log_path.write_text("", encoding="utf-8")
                (cache / "source").mkdir(parents=True)
                shutil.copyfile(REPO_ROOT / "dkms.conf", cache / "source/dkms.conf")
                for kernel in (running_kver, "6.12.99-extra"):
                    modules = cache / kernel / arch / "module"
                    modules.mkdir(parents=True)
                    for key, value in dkms.items():
                        if key.startswith("BUILT_MODULE_NAME["):
                            name = value.strip('"')
                            suffix = ".ko" if name == "nvidia_rs" else ".ko.zst"
                            (modules / (name + suffix)).write_bytes(b"OLD\n")
                    (modules / "Module.symvers").touch()

            # 1) Fresh install: happy path (no --force, no marker).
            reset_state()
            res_ok = subprocess.run(
                ["sh", "-c", render("post", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            calls_ok = log_path.read_text(encoding="utf-8")
            self.assertIn(f"add -m nvdriver -v {version}", calls_ok)
            self.assertIn(f"build -m nvdriver -v {version}", calls_ok)
            self.assertIn(f"install -m nvdriver -v {version}", calls_ok)
            self.assertNotIn("--force", calls_ok)
            self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            # 2) Fresh install: dkms add failure warns, clears stale marker, skips build.
            reset_state()
            (state_dir / ".rpm_upgrade_keep").write_text("replace:9.9.9\n", encoding="utf-8")
            res = subprocess.run(
                ["sh", "-c", render("post", version), "_", "1"],
                env=dict(base_env, FAKE_DKMS_ADD_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0)
            self.assertIn("dkms add failed", res.stderr)
            calls = log_path.read_text(encoding="utf-8")
            self.assertIn(f"add -m nvdriver -v {version}", calls)
            self.assertNotIn("build", calls)
            self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            # 3) Same-version release upgrade (RPM order: new %post 2 -> old %preun 1),
            # including when dkms status misses it and dkms add exits 3.
            for hide_status in ("0", "1"):
                with self.subTest(release_upgrade_hide_status=hide_status):
                    reset_state()
                    (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
                    (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
                    env = dict(base_env, FAKE_HIDE_STATUS=hide_status)
                    post_res = subprocess.run(
                        ["sh", "-c", render("post", version), "_", "2"],
                        env=env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(post_res.returncode, 0, post_res.stderr)
                    preun_res = subprocess.run(
                        ["sh", "-c", render("preun", version), "_", "1"],
                        env=base_env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(preun_res.returncode, 0, preun_res.stderr)
                    self.assertTrue((state_dir / f"reg-{version}").exists())
                    self.assertTrue((state_dir / f"inst-{version}").exists())
                    self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())
                    calls = log_path.read_text(encoding="utf-8")
                    self.assertNotIn("remove ", calls)
                    if hide_status == "1":
                        self.assertIn(f"add -m nvdriver -v {version}", calls)
                        self.assertNotIn("--force", calls)
                    else:
                        self.assertNotIn("add -m nvdriver", calls)
                        self.assertIn(f"build --force -m nvdriver -v {version}", calls)
                        self.assertIn(f"install --force -m nvdriver -v {version}", calls)
                        self.assertFalse(list(state_dir.glob("rollback.*")))

            # A drop-in overrides framework.conf for both the backup and rollback checks.
            quoted_dir = shlex.quote(str(state_dir))
            for assignment, rebuild in (
                (f'dkms_tree="{state_dir}/cache" # override', True),
                (f'dkms_tree="{state_dir}/dir:~/../cache"', True),
                (f"dkms_tree='{state_dir}/dir:~/../cache'", True),
                (f'dkms_tree={quoted_dir}/dir:\\~/../cache', True),
                (f'dkms_tree={quoted_dir}/dir:~/../cache', False),
                (f'export dkms_tree={quoted_dir}/dir#x/../cache # override', True),
                (f'dkms_tree="{state_dir}/cache"\nmok_signing_key="$dkms_tree/mok.key"', True),
                (f'dkms_tree={quoted_dir}/cache\nmok_signing_key=$(printf /etc/dkms/mok.key)', True),
                (f'mok_signing_key="$(printf /etc/dkms/mok.key)"\ndkms_tree={quoted_dir}/cache', True),
                (f'mok_signing_key="first\ndkms_tree=/unused\nlast"\ndkms_tree={quoted_dir}/cache', True),
                (f'dkms_tree={quoted_dir}/cache\nother=some\\\nthing', True),
                (f'dkms_tree={quoted_dir}/cache\nother=$(printf "%s" "$(touch {quoted_dir}/executed)")', True),
                (f'dkms_tree={quoted_dir}/cache\nother="unfinished', False),
                (f'dkms_tree={quoted_dir}/cache\nother=$(printf unfinished', False),
                ('mok_signing_key="${dkms_tree}/key;old"', True),
                ('mok_signing_key="${dkms_tree}/key" # don\'t parse this', True),
                ('mok_signing_key="${dkms_tree}/key" # dkms_tree=/unused', True),
                ('mok_signing_key="/var/lib/dkms_tree=key"', True),
                ("other='1; dkms_tree[0]=/unused'", True),
                (f'dkms_tree={quoted_dir}/cache#missing', False),
                ('dkms_tree="$(false)"', False),
                ('other=1 dkms_tree=/unused', False),
                ('other=1;dkms_tree=/unused', False),
                ('other=1; dkms_tree[0]=/unused', False),
                ('other=1&&dkms_tree+=/unused', False),
                ('other=$((dkms_tree=4))', False),
                ('other=${dkms_tree:=/unused}', False),
                ('other=$(printf value); dkms_tree=/unused', False),
                ('dkms_tree[0]=/unused', False),
                ('dkms_tree+=/unused', False),
                ('other=1 \\\n dkms_tree=/unused', False),
            ):
                with self.subTest(assignment=assignment):
                    reset_state()
                    (state_dir / "dir#x").mkdir()
                    (state_dir / "dir:~").mkdir()
                    dropins = state_dir / "etc/framework.conf.d"
                    dropins.mkdir(parents=True)
                    (dropins.parent / "framework.conf").write_text('dkms_tree="/unused"\n')
                    (dropins / "10-first.conf").write_text(f"dkms_tree={quoted_dir}/cache\n")
                    (dropins / "90-last.conf").write_text(assignment + "\n")
                    (state_dir / f"reg-{version}").touch()
                    (state_dir / f"inst-{version}").touch()
                    script = render("post", version).replace(str(state_dir / "cache"), "/unused-default")
                    res = subprocess.run(
                        ["sh", "-c", script, "_", "2"], env=dict(base_env, FAKE_DKMS_INSTALL_FAIL="1"),
                        capture_output=True, text=True, check=True,
                    )
                    self.assertEqual((state_dir / "restored").exists(), rebuild, res.stderr)
                    self.assertFalse((state_dir / "executed").exists())
                    if "unfinished" in assignment:
                        self.assertIn("Cannot determine DKMS cache directory", res.stderr)
                        self.assertNotIn("Traceback", res.stderr)
                    self.assertEqual("build --force" in log_path.read_text(), rebuild)
                    self.assertFalse(list(state_dir.glob("rollback.*")), res.stderr)

            # 4) Same-version release upgrade with build failure, install failure, or missing headers
            # keeps registration via keep:%{version} without a "preserving DKMS version" warning.
            for label, extra_env, hdr_dir in (
                ("backup_fail", {"FAKE_BACKUP_FAIL": "1"}, fake_headers),
                ("backup_missing", {"BAD_BACKUP": "missing"}, fake_headers),
                ("backup_corrupt", {"BAD_BACKUP": "corrupt"}, fake_headers),
                ("backup_truncated", {"BAD_BACKUP": "truncated"}, fake_headers),
                ("build_fail", {"FAKE_DKMS_BUILD_FAIL": "1"}, fake_headers),
                ("install_fail", {"FAKE_DKMS_INSTALL_FAIL": "1"}, fake_headers),
                ("missing_headers", {}, missing_headers),
            ):
                with self.subTest(release_upgrade_keep=label):
                    reset_state()
                    (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
                    (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
                    post_res = subprocess.run(
                        ["sh", "-c", render("post", version, headers_dir=hdr_dir), "_", "2"],
                        env={**base_env, **extra_env}, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(post_res.returncode, 0, post_res.stderr)
                    if label.startswith("backup_"):
                        self.assertNotIn("build --force", log_path.read_text(encoding="utf-8"))
                    if label in ("build_fail", "install_fail"):
                        self.assertTrue((state_dir / "restored").is_file())
                        self.assertIn("dkms build --force", post_res.stderr)
                        self.assertIn("dkms install --force", post_res.stderr)
                    self.assertEqual((cache / running_kver / arch / "module/nvidia_rs.ko").read_bytes(), b"OLD\n")
                    self.assertFalse(list(state_dir.glob("rollback.*")))
                    self.assertEqual(
                        (state_dir / ".rpm_upgrade_keep").read_text(encoding="utf-8").strip(),
                        f"keep:{version}",
                    )
                    preun_res = subprocess.run(
                        ["sh", "-c", render("preun", version), "_", "1"],
                        env=base_env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(preun_res.returncode, 0, preun_res.stderr)
                    self.assertNotIn("preserving DKMS version", preun_res.stderr)
                    self.assertTrue((state_dir / f"reg-{version}").exists())
                    self.assertTrue((state_dir / f"inst-{version}").exists())
                    self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            # 5) Version-changing upgrade (0.4.0 -> 9.9.9): removes old only if new built/installed.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("post", "9.9.9"), "_", "2"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("preun", version), "_", "1"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertTrue((state_dir / "reg-9.9.9").exists())
            self.assertTrue((state_dir / "inst-9.9.9").exists())
            self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            for label, prereg_new, extra_env, hdr_dir in (
                ("build_fail", False, {"FAKE_DKMS_BUILD_FAIL": "1"}, fake_headers),
                ("build_fail_prereg", True, {"FAKE_DKMS_BUILD_FAIL": "1"}, fake_headers),
                ("missing_headers", False, {}, missing_headers),
                ("stale_replace_add_fail", False, {"FAKE_DKMS_ADD_FAIL": "1"}, fake_headers),
            ):
                with self.subTest(version_upgrade_preserve=label):
                    reset_state()
                    (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
                    (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
                    if prereg_new:
                        (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
                    if label == "stale_replace_add_fail":
                        (state_dir / ".rpm_upgrade_keep").write_text("replace:9.9.9\n", encoding="utf-8")
                    self.assertEqual(
                        subprocess.run(
                            ["sh", "-c", render("post", "9.9.9", headers_dir=hdr_dir), "_", "2"],
                            env={**base_env, **extra_env}, capture_output=True, text=True, check=False,
                        ).returncode,
                        0,
                    )
                    preun_fail = subprocess.run(
                        ["sh", "-c", render("preun", version), "_", "1"],
                        env=base_env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(preun_fail.returncode, 0)
                    self.assertIn(f"preserving DKMS version {version}", preun_fail.stderr)
                    self.assertTrue((state_dir / f"reg-{version}").exists())
                    self.assertTrue((state_dir / f"inst-{version}").exists())
                    self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            # 6) Truncated/corrupt "replace:" marker preserves old version instead of removing it.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / ".rpm_upgrade_keep").write_text("replace:\n", encoding="utf-8")
            res_corrupt = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_corrupt.returncode, 0)
            self.assertIn(f"preserving DKMS version {version}", res_corrupt.stderr)
            self.assertTrue((state_dir / f"reg-{version}").exists())
            self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            # 7) Retained-source survival + cleanup on erase/later upgrade.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
            old_src = usrsrc_dir / f"nvdriver-{version}"
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
            # A -> B missing headers: %post(2) B, %preun(1) A, RPM removes A's /usr/src, %postun(1) A.
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("post", "9.9.9", headers_dir=missing_headers), "_", "2"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            preun_ret = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(preun_ret.returncode, 0, preun_ret.stderr)
            shutil.rmtree(old_src)  # Simulate RPM erasing A's package-owned directory.
            postun_ret = subprocess.run(
                ["sh", "-c", render("postun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(postun_ret.returncode, 0, postun_ret.stderr)
            self.assertTrue((old_src / "dkms.conf").is_file())
            self.assertFalse((state_dir / ".retained-src").exists())
            self.assertIn(version, (state_dir / ".rpm_retained_versions").read_text(encoding="utf-8").splitlines())

            # Final erase of B ($1=0) removes both B and retained A + A's restored sources.
            erase_b = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(erase_b.returncode, 0, erase_b.stderr)
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertFalse((state_dir / "reg-9.9.9").exists())
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".rpm_retained_versions").exists())

            # If dkms remove fails for retained A, keep A recorded and its sources intact for retry.
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
            (state_dir / ".rpm_retained_versions").write_text(f"{version}\n", encoding="utf-8")
            erase_ret_fail = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=dict(base_env, FAKE_DKMS_REMOVE_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(erase_ret_fail.returncode, 0)
            self.assertIn("keeping source tree for retry", erase_ret_fail.stderr)
            self.assertTrue(old_src.is_dir())
            self.assertIn(version, (state_dir / ".rpm_retained_versions").read_text(encoding="utf-8").splitlines())

            # Subsequent successful upgrade B -> C (10.0.0) cleans up retained A as well.
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("post", "10.0.0"), "_", "2"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("preun", "9.9.9"), "_", "1"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertFalse((state_dir / "reg-9.9.9").exists())
            self.assertTrue((state_dir / "reg-10.0.0").exists())
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".rpm_retained_versions").exists())

            # Also verify %postun overlays missing files when an unowned file keeps old_src around.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("post", "9.9.9", headers_dir=missing_headers), "_", "2"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("preun", version), "_", "1"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            (old_src / "dkms.conf").unlink()
            (old_src / "operator-note.txt").write_text("keep\n", encoding="utf-8")
            postun_ov = subprocess.run(
                ["sh", "-c", render("postun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(postun_ov.returncode, 0, postun_ov.stderr)
            self.assertTrue((old_src / "dkms.conf").is_file())
            self.assertEqual((old_src / "operator-note.txt").read_text(encoding="utf-8"), "keep\n")
            self.assertFalse((state_dir / ".retained-src").exists())

            # Successful B-1 -> B-2 release upgrade cleans up previously retained A without removing B.
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            self.assertEqual(
                subprocess.run(
                    ["sh", "-c", render("post", "9.9.9"), "_", "2"],
                    env=base_env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            rel_clean = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(rel_clean.returncode, 0, rel_clean.stderr)
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertTrue((state_dir / "reg-9.9.9").exists())
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".rpm_retained_versions").exists())

            # Chained failure: A -> B (failed, A retained) -> C (failed, B retained too).
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("A\n", encoding="utf-8")
            b_src = usrsrc_dir / "nvdriver-9.9.9"
            b_src.mkdir()
            (b_src / "dkms.conf").write_text("B\n", encoding="utf-8")
            subprocess.run(["sh", "-c", render("post", "9.9.9", headers_dir=missing_headers), "_", "2"], env=base_env, check=True)
            subprocess.run(["sh", "-c", render("preun", version), "_", "1"], env=base_env, check=True)
            shutil.rmtree(old_src)
            subprocess.run(["sh", "-c", render("postun", version), "_", "1"], env=base_env, check=True)
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            subprocess.run(["sh", "-c", render("post", "10.0.0", headers_dir=missing_headers), "_", "2"], env=base_env, check=True)
            subprocess.run(["sh", "-c", render("preun", "9.9.9"), "_", "1"], env=base_env, check=True)
            shutil.rmtree(b_src)
            subprocess.run(["sh", "-c", render("postun", "9.9.9"), "_", "1"], env=base_env, check=True)
            retained_lines = (state_dir / ".rpm_retained_versions").read_text(encoding="utf-8").splitlines()
            self.assertEqual(retained_lines, [version, "9.9.9"])
            self.assertTrue((old_src / "dkms.conf").is_file())
            self.assertTrue((b_src / "dkms.conf").is_file())

            # Backup failure in outgoing %preun (preserve_old=1) must exit nonzero.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
            fail_cp_bin = Path(td) / "fail-cp-bin"
            fail_cp_bin.mkdir()
            fail_cp = fail_cp_bin / "cp"
            fail_cp.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fail_cp.chmod(0o755)
            preun_backup_fail = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "1"],
                env=dict(base_env, PATH=f"{fail_cp_bin}:{base_env['PATH']}"),
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(preun_backup_fail.returncode, 0)
            self.assertIn("aborting pre-uninstall", preun_backup_fail.stderr)
            self.assertTrue((state_dir / f"reg-{version}").exists())
            self.assertTrue((old_src / "dkms.conf").is_file())
            self.assertFalse((state_dir / ".retained-src" / version).exists())
            self.assertEqual(list((state_dir / ".retained-src").glob(".tmp.*")), [])

            # Failed record write during preserve_old=1 -> %postun restores sources while keeping
            # .retained-src/<ver> when record file is unwritable -> subsequent erase discovers <ver>
            # from .retained-src even without .rpm_retained_versions.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            old_src.mkdir()
            (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
            retained_file_path = state_dir / ".rpm_retained_versions"
            retained_file_path.mkdir()  # Force append redirection to fail (Is a directory).
            subprocess.run(
                ["sh", "-c", render("post", "9.9.9", headers_dir=missing_headers), "_", "2"],
                env=base_env, capture_output=True, text=True, check=True,
            )
            preun_unrec = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(preun_unrec.returncode, 0, preun_unrec.stderr)
            self.assertIn("could not record retained version", preun_unrec.stderr)
            shutil.rmtree(old_src)
            postun_unrec = subprocess.run(
                ["sh", "-c", render("postun", version), "_", "1"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(postun_unrec.returncode, 0, postun_unrec.stderr)
            self.assertTrue((old_src / "dkms.conf").is_file())
            self.assertTrue((state_dir / ".retained-src" / version).is_dir())
            self.assertIn("keeping", postun_unrec.stderr)
            retained_file_path.rmdir()  # Remove directory; no record file exists at all.
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            log_path.write_text("", encoding="utf-8")
            erase_disc = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(erase_disc.returncode, 0, erase_disc.stderr)
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertFalse((state_dir / "reg-9.9.9").exists())
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".retained-src").exists())
            disc_calls = log_path.read_text(encoding="utf-8")
            self.assertEqual(disc_calls.count(f"remove -m nvdriver -v {version} --all"), 1)

            # Deduplication when retained version exists in both record file and .retained-src,
            # while ignoring dotfile staging dirs and symlinks, and clearing stale backup for %{version}.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            old_src.mkdir()
            (usrsrc_dir / "nvdriver-9.9.9").mkdir()
            (state_dir / ".retained-src" / version).mkdir(parents=True)
            (state_dir / ".retained-src" / "9.9.9").mkdir()
            (state_dir / ".retained-src" / f".tmp.{version}.12345").mkdir()
            sym_target = Path(td) / "sym-target"
            sym_target.mkdir()
            (state_dir / ".retained-src" / "8.8.8").symlink_to(sym_target)
            (state_dir / ".rpm_retained_versions").write_text(f"{version}\n{version}\n", encoding="utf-8")
            log_path.write_text("", encoding="utf-8")
            erase_dedup = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(erase_dedup.returncode, 0, erase_dedup.stderr)
            dedup_calls = log_path.read_text(encoding="utf-8")
            self.assertEqual(dedup_calls.count(f"remove -m nvdriver -v {version} --all"), 1)
            self.assertNotIn("remove -m nvdriver -v 8.8.8", dedup_calls)
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".retained-src" / version).exists())
            self.assertFalse((state_dir / ".retained-src" / "9.9.9").exists())
            self.assertTrue((state_dir / ".retained-src" / f".tmp.{version}.12345").is_dir())
            self.assertTrue((state_dir / ".retained-src" / "8.8.8").is_symlink())
            self.assertFalse((state_dir / ".rpm_retained_versions").exists())

            # A same-version backup stays while its source tree is missing: it is the only copy.
            reset_state()
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            (state_dir / ".retained-src" / "9.9.9").mkdir(parents=True)
            erase_no_src = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=dict(base_env, FAKE_DKMS_REMOVE_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(erase_no_src.returncode, 0)
            self.assertTrue((state_dir / ".retained-src" / "9.9.9").is_dir())
            # Once DKMS has removed the version, neither the backup nor a source tree may be left.
            (state_dir / ".rpm_upgrade_keep").write_text("replace:10.0.0\n", encoding="utf-8")
            for section in ("preun", "postun"):
                res = subprocess.run(
                    ["sh", "-c", render(section, "9.9.9"), "_", "1"],
                    env=base_env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((state_dir / "reg-9.9.9").exists())
            self.assertFalse((state_dir / ".retained-src").exists())
            self.assertFalse((usrsrc_dir / "nvdriver-9.9.9").exists())

            # Fallback discovery retry when only .retained-src/<ver> exists and dkms remove fails.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            old_src.mkdir()
            (state_dir / ".retained-src" / version).mkdir(parents=True)
            erase_disc_fail = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=dict(base_env, FAKE_DKMS_REMOVE_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(erase_disc_fail.returncode, 0)
            self.assertTrue((state_dir / "reg-9.9.9").exists())
            self.assertTrue(old_src.is_dir())
            self.assertTrue((state_dir / ".retained-src" / version).is_dir())
            self.assertIn(version, (state_dir / ".rpm_retained_versions").read_text(encoding="utf-8").splitlines())

            # 8) Final erase clears the marker and stops RPM if registration cleanup fails.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / f"inst-{version}").write_text("", encoding="utf-8")
            (state_dir / ".rpm_upgrade_keep").write_text(f"keep:{version}\n", encoding="utf-8")
            res_erase = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "0"],
                env=base_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_erase.returncode, 0)
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertFalse((state_dir / f"inst-{version}").exists())
            self.assertFalse((state_dir / ".rpm_upgrade_keep").exists())

            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            res_erase_fail = subprocess.run(
                ["sh", "-c", render("preun", version), "_", "0"],
                env=dict(base_env, FAKE_DKMS_REMOVE_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_erase_fail.returncode, 0)
            self.assertIn("dkms remove", res_erase_fail.stderr)
            self.assertTrue((state_dir / f"reg-{version}").exists())

            # A duplicate-registration result is not proof the old binaries were restored.
            reset_state()
            (state_dir / f"reg-{version}").touch()
            (state_dir / f"inst-{version}").touch()
            res = subprocess.run(
                ["sh", "-c", render("post", version), "_", "2"],
                env=dict(base_env, FAKE_DKMS_BUILD_FAIL="1", BAD_RESTORE="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertIn("DKMS backup mismatch", res.stderr)
            self.assertNotIn("install --force", log_path.read_text())
            self.assertIn(str(next(state_dir.glob("rollback.*/previous.tar.gz"))), res.stderr)

            # 9) Multi-kernel upgrade (A -> B): build/install B for extra installed kernel K2 too.
            mods_root = Path(td) / "multi-mods"
            (mods_root / running_kver / "build").mkdir(parents=True)
            (mods_root / "6.12.99-extra" / "build").mkdir(parents=True)
            (mods_root / "6.12.0-local@host" / "build").mkdir(parents=True)
            extra_status = f"nvdriver/{version}, 6.12.99-extra, x86_64: installed"

            # The fallback for the running kernel must not bypass the ownership check.
            for other, owned in ((running_kver, "6.12.99-extra"), ("6.12.99-extra", running_kver)):
                reset_state()
                (state_dir / ".rpm_retained_versions").write_text("0.3.0\n", encoding="utf-8")
                status = (
                    f"nvdriver/1.2.3, {other}, x86_64: installed\n"
                    f"nvdriver/0.3.0, {owned}, x86_64: installed"
                )
                res = subprocess.run(
                    ["sh", "-c", render("post", "9.9.9", modules_root=mods_root), "_", "2"],
                    env=dict(base_env, FAKE_EXTRA_INSTALLED=status), capture_output=True, text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertNotIn(f"-k {other}", log_path.read_text())
                self.assertIn(f"install --force -m nvdriver -v 9.9.9 -k {owned}", log_path.read_text())

            for load_fail in ("0", "1"):
                with self.subTest(extra_kernel_rollback_failure=load_fail):
                    reset_state()
                    (state_dir / f"reg-{version}").touch()
                    (state_dir / f"inst-{version}").touch()
                    res = subprocess.run(
                        ["sh", "-c", render("post", version, modules_root=mods_root), "_", "2"],
                        env=dict(base_env, FAKE_EXTRA_INSTALLED=extra_status,
                                 FAIL_KERNEL="6.12.99-extra", FAKE_LOAD_FAIL=load_fail),
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual((state_dir / ".rpm_upgrade_keep").read_text().strip(), f"keep:{version}")
                    calls = log_path.read_text()
                    self.assertEqual(calls.count(f"install --force -m nvdriver -v {version} -k {running_kver}"), 1)
                    self.assertEqual(calls.count(f"install --force -m nvdriver -v {version} -k 6.12.99-extra"),
                                     1 if load_fail == "1" else 2)
                    archives = list(state_dir.glob("rollback.*/previous.tar.gz"))
                    if load_fail == "1":
                        self.assertEqual(len(archives), 1)
                        self.assertIn(str(archives[0]), res.stderr)
                        with tarfile.open(archives[0]) as backup:
                            member = f"./dkms_main_tree/6.12.99-extra/{arch}/module/nvidia_rs.ko"
                            self.assertEqual(backup.extractfile(member).read(), b"OLD\n")
                    else:
                        self.assertFalse(archives)
                        self.assertEqual((state_dir / "restored").read_text().strip(), f"{version}/6.12.99-extra")

            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            res_mk_ok = subprocess.run(
                ["sh", "-c", render("post", "9.9.9", modules_root=mods_root), "_", "2"],
                env=dict(base_env, FAKE_EXTRA_INSTALLED=extra_status +
                         f"\nnvdriver/{version}, 6.12.0-local@host, x86_64: installed"),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_mk_ok.returncode, 0, res_mk_ok.stderr)
            mk_calls = log_path.read_text(encoding="utf-8")
            self.assertIn(f"build --force -m nvdriver -v 9.9.9 -k {running_kver}", mk_calls)
            self.assertIn("build --force -m nvdriver -v 9.9.9 -k 6.12.99-extra", mk_calls)
            self.assertIn("install --force -m nvdriver -v 9.9.9 -k 6.12.99-extra", mk_calls)
            self.assertIn("install --force -m nvdriver -v 9.9.9 -k 6.12.0-local@host", mk_calls)
            self.assertEqual(
                (state_dir / ".rpm_upgrade_keep").read_text(encoding="utf-8").strip(),
                "replace:9.9.9",
            )

            # If K2 lacks headers, dkms status fails, or status output is unparseable/unsafe,
            # keep outgoing A instead of replace:B. Also verify DKMS 2.x and comma-note formats.
            for label, status_line in (
                ("dkms2_4field", f"nvdriver, {version}, 6.12.99-extra, x86_64: installed"),
                ("dkms3_comma_note", f"nvdriver/{version}, 6.12.99-extra, x86_64: installed (WARNING! a, b)"),
            ):
                with self.subTest(multi_kernel_format=label):
                    reset_state()
                    (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
                    res_fmt = subprocess.run(
                        ["sh", "-c", render("post", "9.9.9", modules_root=mods_root), "_", "2"],
                        env=dict(base_env, FAKE_EXTRA_INSTALLED=status_line),
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(res_fmt.returncode, 0, res_fmt.stderr)
                    self.assertIn("build --force -m nvdriver -v 9.9.9 -k 6.12.99-extra", log_path.read_text(encoding="utf-8"))
                    self.assertEqual(
                        (state_dir / ".rpm_upgrade_keep").read_text(encoding="utf-8").strip(),
                        "replace:9.9.9",
                    )

            shutil.rmtree(mods_root / "6.12.99-extra" / "build")
            for label, extra_env in (
                ("missing_k2_headers", {"FAKE_EXTRA_INSTALLED": extra_status}),
                ("rpm_query_fail", {"FAKE_EXTRA_INSTALLED": f"nvdriver/{version}, {running_kver}, x86_64: installed",
                                    "FAIL_RPM_QUERY": "1"}),
                ("status_fail", {"FAKE_DKMS_STATUS_FAIL": "1"}),
                ("bad_nf", {"FAKE_EXTRA_INSTALLED": f"nvdriver/{version}, 6.12.99-extra, odd, x86_64: installed"}),
                ("space_kver", {"FAKE_EXTRA_INSTALLED": f"nvdriver/{version}, 6.12.5 bad, x86_64: installed"}),
                ("glob_kver", {"FAKE_EXTRA_INSTALLED": f"nvdriver/{version}, 6.12.*, x86_64: installed"}),
                ("unsafe_version", {"FAKE_EXTRA_INSTALLED": "nvdriver/../bad, 6.12.0, x86_64: installed"}),
                ("at_in_version", {"FAKE_EXTRA_INSTALLED": "nvdriver/1@host, 6.12.0, x86_64: installed"}),
            ):
                with self.subTest(multi_kernel_preserve=label):
                    reset_state()
                    (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
                    old_src.mkdir()
                    (old_src / "dkms.conf").write_text("ok\n", encoding="utf-8")
                    res_mk_keep = subprocess.run(
                        ["sh", "-c", render("post", "9.9.9", modules_root=mods_root), "_", "2"],
                        env={**base_env, **extra_env},
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(res_mk_keep.returncode, 0, res_mk_keep.stderr)
                    if label == "rpm_query_fail":
                        self.assertNotIn("build --force", log_path.read_text())
                    self.assertEqual(
                        (state_dir / ".rpm_upgrade_keep").read_text(encoding="utf-8").strip(),
                        "keep:9.9.9",
                    )
                    preun_mk = subprocess.run(
                        ["sh", "-c", render("preun", version), "_", "1"],
                        env={**base_env, **extra_env}, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(preun_mk.returncode, 0, preun_mk.stderr)
                    self.assertTrue((state_dir / f"reg-{version}").exists())
                    self.assertTrue((state_dir / ".retained-src" / version / "dkms.conf").is_file())

            # 10) Cleanup restores missing /usr/src/nvdriver-<rver> before dkms remove.
            reset_state()
            b_src.mkdir()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            (state_dir / ".retained-src" / version).mkdir(parents=True)
            (state_dir / ".retained-src" / version / "dkms.conf").write_text("ok\n", encoding="utf-8")
            (state_dir / ".rpm_retained_versions").write_text(f"{version}\n", encoding="utf-8")
            erase_restore = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=dict(base_env, FAKE_DKMS_REMOVE_NEEDS_SRC="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(erase_restore.returncode, 0, erase_restore.stderr)
            self.assertFalse((state_dir / f"reg-{version}").exists())
            self.assertFalse(old_src.exists())
            self.assertFalse((state_dir / ".retained-src").exists())

            # 11) Failed dkms status probe during cleanup preserves sources and retry record.
            reset_state()
            (state_dir / f"reg-{version}").write_text("", encoding="utf-8")
            (state_dir / "reg-9.9.9").write_text("", encoding="utf-8")
            old_src.mkdir()
            (state_dir / ".retained-src" / version).mkdir(parents=True)
            (state_dir / ".rpm_retained_versions").write_text(f"{version}\n", encoding="utf-8")
            erase_stat_fail = subprocess.run(
                ["sh", "-c", render("preun", "9.9.9"), "_", "0"],
                env=dict(base_env, FAKE_DKMS_STATUS_FAIL="1"),
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(erase_stat_fail.returncode, 0)
            self.assertTrue((state_dir / "reg-9.9.9").exists())
            self.assertNotIn("remove ", log_path.read_text(encoding="utf-8"))
            self.assertIn("dkms status -m nvdriver", erase_stat_fail.stderr)
            self.assertTrue(old_src.is_dir())
            self.assertTrue((state_dir / ".retained-src" / version).is_dir())
            self.assertIn(version, (state_dir / ".rpm_retained_versions").read_text(encoding="utf-8").splitlines())

    def test_readme_uses_isolated_build_dir_and_valid_sh(self) -> None:
        readme = (FEDORA_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("mktemp -d", readme)
        self.assertIn("dracut --regenerate-all --force", readme)
        self.assertIn("systemd-rpm-macros", readme)
        self.assertIn("rpm -q --qf '%{VERSION}\\n' nvdriver-dkms", readme)
        self.assertIn("kernel-devel-$(uname -r)", readme)
        self.assertIn("dkms add -m nvdriver", readme)
        self.assertIn("Missing headers for kernel", readme)
        self.assertIn("findmnt -rn -o TARGET,SOURCE | grep '^/dev/nvidia'", readme)
        self.assertIn('status="$(sudo dkms status -m nvdriver -v "$VER")" || exit 1', readme)
        self.assertIn("sudo umount -- /dev/nvidia0", readme)
        self.assertIn("[ ! -L /dev/nvidia0 ] && [ -f /dev/nvidia0 ] && [ ! -s /dev/nvidia0 ]", readme)
        self.assertNotIn("sudo dkms autoinstall", readme)
        self.assertNotIn("sudo bash tools/bind_dev_nodes.sh --unbind", readme)
        self.assertNotIn("{SOURCES,SPECS}", readme)
        blocks = re.findall(r"```sh\n(.*?)```", readme, re.DOTALL)
        self.assertTrue(blocks, "README.md should contain sh code blocks")
        for idx, block in enumerate(blocks):
            proc = subprocess.run(["sh", "-n"], input=block, text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, f"README sh block {idx} failed sh -n: {proc.stderr}")
        for required in ("LICENSE", "dkms.conf", "install.sh", "Makefile", "Cargo.toml", "src", "kernel-open", "tools"):
            self.assertIn(required, blocks[0])

        repair = next(b for b in blocks if "sudo dkms build" in b)
        with tempfile.TemporaryDirectory() as td:
            mods_dir = Path(td) / "mod dir"
            mods_dir.mkdir()
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()
            log_path = Path(td) / "calls.log"
            (bin_dir / "rpm").write_text('#!/bin/sh\necho "${VERSIONS:-0.4.0}"\n', encoding="utf-8")
            (bin_dir / "rpm").chmod(0o755)
            (bin_dir / "sudo").write_text(
                f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{log_path}"\n', encoding="utf-8"
            )
            (bin_dir / "sudo").chmod(0o755)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', os.defpath)}")
            repair = repair.replace("/lib/modules", str(mods_dir))
            (mods_dir / "6.12.0-stale").mkdir()
            (mods_dir / "6.12.1-ok" / "build").mkdir(parents=True)
            (mods_dir / "6.12.1-ok" / "vmlinuz").touch()
            (mods_dir / "6.12.2-missing").mkdir()
            (mods_dir / "6.12.2-missing" / "modules.dep").touch()
            (mods_dir / "6.12.3-other" / "build").mkdir(parents=True)
            (mods_dir / "6.12.3-other" / "modules.dep").touch()

            def run(kver, versions="0.4.0"):
                return subprocess.run(
                    ["sh", "-c", repair], env=dict(env, KVER=kver, VERSIONS=versions), capture_output=True, text=True
                )

            for kver in ("", "..", "../6.12.1-ok", "--help", "6.12.0-stale", "6.12.2-missing"):
                self.assertNotEqual(run(kver).returncode, 0, kver)
            self.assertNotEqual(run("6.12.1-ok", "0.4.0\n0.3.0").returncode, 0)
            self.assertFalse(log_path.exists())
            result = run("6.12.1-ok")
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = log_path.read_text(encoding="utf-8")
            self.assertIn("dkms build -m nvdriver -v 0.4.0 --force -k 6.12.1-ok", calls)
            self.assertIn("dkms install -m nvdriver -v 0.4.0 --force -k 6.12.1-ok", calls)
            self.assertNotIn("6.12.2-missing", calls)
            self.assertNotIn("6.12.0-stale", calls)
            self.assertNotIn("6.12.3-other", calls)
            (mods_dir / "6.12.1-ok").rename(mods_dir / "6.12.0-local@host")
            result = run("6.12.0-local@host")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("dkms install -m nvdriver -v 0.4.0 --force -k 6.12.0-local@host", log_path.read_text())

    def test_rpmspec_parse_if_available(self) -> None:
        rpmspec = shutil.which("rpmspec")
        if not rpmspec:
            self.skipTest("rpmspec not installed")
        proc = subprocess.run([rpmspec, "-P", str(SPEC_PATH)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        output = proc.stdout
        if "%{_udevrulesdir}" in output:
            # Non-Fedora hosts (e.g. Ubuntu CI) ship rpmspec without systemd-rpm-macros.
            proc = subprocess.run(
                [rpmspec, "-P", "-D", "_udevrulesdir /usr/lib/udev/rules.d", str(SPEC_PATH)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            output = proc.stdout
        self.assertNotIn("%{_udevrulesdir}", output)
        self.assertIn("/usr/lib/udev/rules.d/70-nvdriver.rules", output)


if __name__ == "__main__":
    unittest.main()
