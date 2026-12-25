"""tools/desktop_release.sh takes its supported releases from the compiled-in driver profiles, not a fixed list."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESKTOP_RELEASE = ROOT / "tools/desktop_release.sh"
PROFILE_DIR = ROOT / "src/nvidia/src/profile"
PROFILE_RS = ROOT / "src/nvidia/src/profile.rs"
_spec = importlib.util.spec_from_file_location("driver_profile", ROOT / "tools/driver_profile.py")
driver_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(driver_profile)


def _bash(
    script: str, *, profile_dir: Path | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    # the registry is read by tools/driver_profile.py, with the interpreter running these tests
    full_env = {"PATH": f"{os.path.dirname(sys.executable)}:/usr/bin:/bin", "LC_ALL": "C"}
    if profile_dir is not None:
        full_env["NV_RS_PROFILE_DIR"] = str(profile_dir)
    full_env.update(env or {})
    return subprocess.run(
        ["bash", "-c", f'. "$1"\n{script}', "test", str(DESKTOP_RELEASE)],
        text=True,
        capture_output=True,
        env=full_env,
        check=False,
    )


def _stem(release: str) -> str:
    return "v" + release.replace(".", "_")


def _registry(releases: list[str], before: str = "pub mod gmc_keys;\n") -> str:
    """A registry whose profile block is what `tools/driver_profile.py generate` writes for `releases`."""
    return before + driver_profile.render_registry(releases) + "\n"


def _fake_profiles(tmp: Path, releases: list[str], unregistered: list[str] | None = None) -> Path:
    """A profile directory and its registry (`<dir>.rs`, the default NV_RS_PROFILE_RS) declaring `releases`; the
    `unregistered` releases get a profile file the registry does not declare."""
    d = tmp / "profile"
    d.mkdir()
    # the profile directory also holds a non-release module and the per-release data directories
    (d / "gmc_keys.rs").write_text("")
    for r in releases + (unregistered or []):
        (d / f"{_stem(r)}.rs").write_text("")
        (d / _stem(r)).mkdir()
    (tmp / "profile.rs").write_text(_registry(releases))
    return d


class DesktopProfileReleaseTests(unittest.TestCase):
    def test_the_tree_lists_its_own_profiles(self):
        registered = set(driver_profile.registered(PROFILE_RS))
        expected = sorted(
            (r for r in (p.stem[1:].replace("_", ".") for p in PROFILE_DIR.glob("v*_*_*.rs")) if r in registered),
            key=lambda r: tuple(int(x) for x in r.split(".")),
        )
        self.assertTrue(expected, "the tree compiles in at least one driver profile")
        r = _bash("nv_rs_profile_releases")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), expected)

    def test_every_profile_release_is_a_form_of_its_major(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _fake_profiles(Path(tmp), ["615.71.09", "620.85.02", "621.73.03"])
            for release, form in [("615.71.09", "615"), ("620.85.02", "620"), ("621.73.03", "621"), ("580.178.04", "580")]:
                r = _bash(
                    'nv_rs_desktop_release test-kernel && printf "%s %s\\n" "$NV_RS_RELEASE" "$NV_RS_FORM"',
                    profile_dir=d,
                    env={"NV_RS_DRIVER_VERSION": release},
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.split(), [release, form])

    def test_a_release_without_a_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _fake_profiles(Path(tmp), ["615.71.09", "620.85.02"])
            # the major alone, another patch level of a profile's major, and a release with no profile
            for release in ["620", "620.85.03", "621.73.03", "615.71.09.1"]:
                r = _bash("nv_rs_desktop_release test-kernel", profile_dir=d, env={"NV_RS_DRIVER_VERSION": release})
                self.assertEqual(r.returncode, 1, release)
                self.assertIn(f"'{release}' is not supported", r.stderr)
                self.assertIn("615.71.09 620.85.02", r.stderr)

    def test_without_a_registry_the_core_decides(self):
        """A checkout without the profile sources (scripts run against installed modules) takes a release of the
        profile form as it is and leaves the decision to nv_rs_check_core_profile; anything else is still refused."""
        with tempfile.TemporaryDirectory() as tmp:
            none = {"NV_RS_PROFILE_RS": str(Path(tmp) / "absent.rs")}
            for env, profile_dir in [(none, Path(tmp) / "absent")]:
                r = _bash(
                    'nv_rs_desktop_release test-kernel && printf "%s %s\\n" "$NV_RS_RELEASE" "$NV_RS_FORM"',
                    profile_dir=profile_dir,
                    env={**env, "NV_RS_DRIVER_VERSION": "621.73.03"},
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.split(), ["621.73.03", "621"])
                self.assertIn("no driver profile sources", r.stderr)
                for release in ["621", "621.73", "621.73.03.1"]:
                    r = _bash(
                        "nv_rs_desktop_release test-kernel",
                        profile_dir=profile_dir,
                        env={**env, "NV_RS_DRIVER_VERSION": release},
                    )
                    self.assertEqual(r.returncode, 1, release)
                    self.assertIn(f"'{release}' is not supported", r.stderr)

    def test_half_of_the_profile_sources_is_read_as_it_is(self):
        """Only a checkout without both the registry and the profile directory leaves the decision to the core: with
        one of them there, the registry decides, and a release it does not offer is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            d = _fake_profiles(Path(tmp), ["615.71.09"])
            cases = [
                # the registry without its directory, and the directory without its registry
                ({"NV_RS_PROFILE_RS": str(Path(tmp) / "profile.rs")}, Path(tmp) / "absent"),
                ({"NV_RS_PROFILE_RS": str(Path(tmp) / "absent.rs")}, d),
            ]
            for env, profile_dir in cases:
                r = _bash(
                    "nv_rs_desktop_release test-kernel",
                    profile_dir=profile_dir,
                    env={**env, "NV_RS_DRIVER_VERSION": "621.73.03"},
                )
                self.assertEqual(r.returncode, 1, (env, profile_dir))
                self.assertIn("'621.73.03' is not supported", r.stderr)
                self.assertNotIn("no driver profile sources", r.stderr)

    def test_a_profile_file_the_registry_does_not_declare_is_not_compiled_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _fake_profiles(Path(tmp), ["615.71.09", "620.85.02"], unregistered=["999.1.1"])
            r = _bash("nv_rs_profile_releases", profile_dir=d)
            self.assertEqual(r.stdout.split(), ["615.71.09", "620.85.02"])
            r = _bash("nv_rs_desktop_release test-kernel", profile_dir=d, env={"NV_RS_DRIVER_VERSION": "999.1.1"})
            self.assertEqual(r.returncode, 1)
            self.assertIn("'999.1.1' is not supported", r.stderr)

    def test_a_hand_edited_registry_compiles_in_nothing(self):
        all_three = ["615.71.09", "620.85.02", "621.73.03"]
        plain = _registry(all_three)
        edited = [
            # (the hand edit, the registry): the block is not what `generate` writes, so no release is taken from it
            ("line comment", plain.replace("pub mod v620_85_02;", "// pub mod v620_85_02;")),
            ("block comment", plain.replace("pub mod v620_85_02;", "/*\npub mod v620_85_02;\n*/")),
            ("cfg attribute", plain.replace("pub mod v620_85_02;", "#[cfg(any())]\npub mod v620_85_02;")),
            ("spaced cfg attribute", plain.replace("pub mod v620_85_02;", "# [cfg(any())]\npub mod v620_85_02;")),
            ("cfg on an element after another",
             plain.replace("    &v615_71_09::PROFILE,\n    &v620_85_02::PROFILE,",
                           "    &v615_71_09::PROFILE, #[cfg(any())] &v620_85_02::PROFILE,")),
            ("cfg on an array element", plain.replace("    &v621_73_03::", "    #[cfg(any())] &v621_73_03::")),
            ("element commented out", plain.replace("    &v621_73_03::PROFILE,", "    // &v621_73_03::PROFILE,")),
            ("initializer on the next line", plain.replace("; 3] = [", "; 3] =\n[")),
            ("declaration dropped", plain.replace("pub mod v620_85_02;\n", "")),
            # what `generate` would write for the parsed list, but not for any list of releases it is given
            ("releases out of order", _registry(["620.85.02", "615.71.09", "621.73.03"])),
            ("a release twice", _registry(["615.71.09", "620.85.02", "620.85.02", "621.73.03"])),
            # outside the block: an attribute before it applies to its first item, an open comment swallows it
            ("cfg attribute before the block", _registry(all_three, "pub mod gmc_keys;\n#[cfg(any())]\n")),
            ("spaced cfg attribute before the block", _registry(all_three, "pub mod gmc_keys;\n# [cfg(any())]\n")),
            ("cfg attribute split over lines", _registry(all_three, "pub mod gmc_keys;\n#[cfg(\n    any())]\n")),
            ("cfg attribute, then a comment", _registry(all_three, "pub mod gmc_keys;\n#[cfg(any())]\n// note\n")),
            ("the block inside a module's braces", _registry(all_three, "mod inner {\n")),
            ("the block inside a comment", _registry(all_three, "pub mod gmc_keys;\n/* until later\n")),
            ("the block inside a string", _registry(all_three, 'const S: &str = "\n')),
        ]
        kept = [
            # hand-written code before the block that leaves it as generated
            ("a doc attribute with a URL", _registry(all_three, '#[doc = "https://example.invalid/p"]\npub mod gmc_keys;\n')),
            ("closed comments, comment marks in a string", _registry(all_three, '/* a /* b */ */\nconst S: &str = "/*";\n')),
            ("a lifetime", _registry(all_three, "fn f<'a>(x: &'a u8) -> &'a u8 { x }\n")),
            ("an attribute its own item consumed", _registry(all_three, "#[allow(dead_code)] pub mod gmc_keys;\n")),
            ("brackets in raw literals",
             _registry(all_three, 'const A: &[u8] = br#"[("#;\nconst C: &CStr = cr#"{"#;\n')),
            ("brackets in literals", _registry(all_three, "const C: char = '{';\nconst S: &str = \"[(\";\n")),
            ("the generated registry", plain),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            d = _fake_profiles(Path(tmp), all_three)
            registry = Path(tmp) / "profile.rs"
            for what, text in edited + kept:
                registry.write_text(text)
                r = _bash("nv_rs_profile_releases", profile_dir=d)
                self.assertEqual(r.returncode, 0, (what, r.stderr))
                if (what, text) in kept:
                    self.assertEqual(r.stdout.split(), all_three, (what, r.stderr))
                    continue
                self.assertEqual(r.stdout, "", what)
                self.assertIn("driver_profile:", r.stderr, what)
            # a release the edited registry would have offered is refused, with the registry's error
            registry.write_text(edited[0][1])
            r = _bash("nv_rs_desktop_release test-kernel", profile_dir=d, env={"NV_RS_DRIVER_VERSION": "615.71.09"})
            self.assertEqual(r.returncode, 1)
            self.assertIn("edited by hand", r.stderr)
            self.assertIn("'615.71.09' is not supported", r.stderr)

    def test_release_args_select_the_profile_for_every_profile_form(self):
        for form, release in [("615", "615.71.09"), ("620", "620.85.02")]:
            r = _bash(f"nv_rs_release_args {form} {release}")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                r.stdout.strip(), f"gsp_abi=580 ga10x_gsp_rm={release} driver_version={release}"
            )
        r = _bash("nv_rs_release_args 580 580.178.04")
        self.assertEqual(r.stdout.strip(), "gsp_abi=580 driver_version=580.178.04")
        for form in ["", "gmc", "62x"]:
            r = _bash(f"nv_rs_release_args '{form}' 620.85.02")
            self.assertEqual(r.returncode, 1, form)
            self.assertIn("unknown desktop release form", r.stderr)

    def test_a_profile_hook_differs_by_form_and_by_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            hook = Path(tmp) / "nvidia-rs-boot.sh"
            # a hook a 615 install wrote (printf %q of FORM= and DRIVER_VER=)
            hook.write_text("PCI_BDF=0000:01:00.0\nFORM=615\nINSTALL_KVER=test-kernel\nDRIVER_VER=615.71.09\n")
            cases = [
                ("615", "615.71.09", 1),
                ("620", "620.85.02", 0),
                ("615", "615.71.10", 0),
                ("580", "580.178.04", 0),
            ]
            for form, release, rc in cases:
                r = _bash(f'NV_RS_BOOT_HOOK="{hook}"\nnv_rs_hook_differs {form} {release}')
                self.assertEqual(r.returncode, rc, (form, release, r.stderr))
            r = _bash(f'NV_RS_BOOT_HOOK="{hook}"\nnv_rs_hook_release')
            self.assertEqual(r.stdout.split(), ["615", "615.71.09"])
            hook.write_text("PCI_BDF=0000:01:00.0\nFORM=620\nINSTALL_KVER=test-kernel\nDRIVER_VER=620.85.02\n")
            r = _bash(f'NV_RS_BOOT_HOOK="{hook}"\nnv_rs_hook_release')
            self.assertEqual(r.stdout.split(), ["620", "620.85.02"])
            r = _bash(f'NV_RS_BOOT_HOOK="{hook}"\nnv_rs_hook_differs 620 620.85.02')
            self.assertEqual(r.returncode, 1, r.stderr)

    def test_only_a_profile_form_needs_the_release_firmware(self):
        stub = "fw_file_exists() { return 1; }\n"
        r = _bash(stub + "nv_rs_release_fw_missing test-kernel 580 580.178.04")
        self.assertEqual((r.returncode, r.stdout), (0, ""), r.stderr)
        r = _bash(stub + "nv_rs_release_fw_missing test-kernel 620 620.85.02")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(
            r.stdout.split(),
            ["nvidia/620.85.02/gsp_ga10x.bin", "(missing)", "nvidia/620.85.02/ucodes_ga10x.bin", "(missing)"],
        )

    def test_the_module_states_the_profiles_the_registry_compiles_in(self):
        # MODULE_INFO(nv_rs_profiles, NV_RS_PROFILES): the header `generate` writes with the registry
        self.assertEqual(
            (ROOT / "kernel-open/nvidia/nv-rs-profiles.h").read_text(),
            driver_profile.render_modinfo_header(driver_profile.registered(PROFILE_RS)),
        )
        self.assertIn(
            "MODULE_INFO(nv_rs_profiles, NV_RS_PROFILES);",
            (ROOT / "kernel-open/nvidia/diagnostic.c").read_text(),
        )

    def test_the_core_must_have_the_release_compiled_in(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin"
            bin_dir.mkdir()
            # modinfo -F nv_rs_profiles KO: the KO's file holds what the module states (empty: nothing)
            modinfo = bin_dir / "modinfo"
            modinfo.write_text('#!/bin/sh\n[ "$1 $2" = "-F nv_rs_profiles" ] || exit 1\ncat -- "$3"\n')
            modinfo.chmod(0o755)
            env = {"PATH": f"{bin_dir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin"}
            ko = Path(td) / "nvidia_rs.ko"
            ko.write_text("615.71.09 620.85.02\n")
            for release in ("615.71.09", "620.85.02"):
                r = _bash(f'nv_rs_check_core_profile "{ko}" {release}', env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
            # a release only the checkout has, and a prefix of a stated one, are refused, naming what the module has
            for release in ("621.73.03", "620.85", "20.85.02"):
                r = _bash(f'nv_rs_check_core_profile "{ko}" {release}', env=env)
                self.assertEqual(r.returncode, 1)
                self.assertIn("has the driver profiles 615.71.09 620.85.02, not " + release, r.stderr)
            # a core built before nv_rs_profiles states none
            ko.write_text("")
            r = _bash(f'nv_rs_check_core_profile "{ko}" 615.71.09', env=env)
            self.assertEqual(r.returncode, 1)
            self.assertIn("states no driver profiles", r.stderr)


if __name__ == "__main__":
    unittest.main()
