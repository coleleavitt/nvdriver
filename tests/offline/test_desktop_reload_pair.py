"""reload_stage1.sh installs and loads nvidia_rs.ko and the modeset bridge as a pair: a bridge that does not load
against the core is refused before anything is replaced or torn down, both files are written before either replaces
the installed one and both are renamed into place as a pair (nv_rs_publish_pair), and a failed teardown restores the
bridge the surviving old core ran with, which must be the running build. A running Stage 2 is restored only from
installed modules that are the running builds (nv_rs_module_runs_file)."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_check_module_pair import consumer, provider
from test_desktop_reload_signature import HOOKS, replaced, run_reload
from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]
PAIR_TOOLS = ("check_module_pair.py", "check_modeset_symbol_conformance.py", "bridge_modversions.py", "stock_abi.py")


def assemble(source):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "m.s").write_text(source)
        subprocess.run(["as", "-o", f"{tmp}/m.o", f"{tmp}/m.s"], check=True)
        return (Path(tmp) / "m.o").read_bytes()


BRIDGE = consumer("nv_rs_modeset_op", "printk", crcs=[("nv_rs_modeset_op", 0x1234ABCD)])


@unittest.skipUnless(sandbox_works() and shutil.which("as") and shutil.which("readelf"),
                     "requires bubblewrap, a usable namespace, GNU as and readelf")
class ReloadPairTests(unittest.TestCase):
    def reload(self, core):
        return run_reload("quiet", bridge=assemble(BRIDGE), core=assemble(core), tools=PAIR_TOOLS, hooks=HOOKS)

    def test_a_bridge_the_core_does_not_export_for_is_refused_before_any_change(self):
        for core, problem in (
            (provider(("nv_rs_modeset_interface", 0x1)), "nv_rs_modeset_op: imported, but not exported"),
            (provider(("nv_rs_modeset_op", 0x0BADF00D)), "nv_rs_modeset_op: imported with CRC 0x1234abcd"),
        ):
            with self.subTest(problem=problem):
                result, ops = self.reload(core)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(problem, result.stderr)
                self.assertIn("do not load together", result.stderr)
                self.assertEqual(ops, [], ops)

    def test_a_matching_pair_is_written_in_full_before_either_file_is_replaced(self):
        result, ops = self.reload(provider(("nv_rs_modeset_op", 0x1234ABCD)))
        self.assertTrue(replaced(ops), result.stdout + result.stderr)
        self.assertTrue(any(op.endswith("/.nvidia_rs_modeset_bridge.ko.new") for op in ops), ops)
        # The sandbox's install only records, so the rename of the first file fails and nothing is torn down.
        self.assertIn("cannot rename the new modules", result.stderr)
        self.assertFalse(any(op.startswith(("rmmod", "insmod")) for op in ops), ops)


@unittest.skipUnless(shutil.which("as") and shutil.which("ld") and shutil.which("objcopy") and shutil.which("readelf"),
                     "requires GNU as, ld, objcopy and readelf")
class ModuleRunsFileTests(unittest.TestCase):
    """The loaded module's build ID, as /sys/module/<name>/notes shows it, against the file's."""

    def runs(self, module, ko_build_id, loaded_build_id="sha1"):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "a.s").write_text(".text\nentry:\nret\n")
            subprocess.run(["as", "-o", work / "a.o", work / "a.s"], check=True)
            for name, build_id in (("loaded.ko", loaded_build_id), ("file.ko", ko_build_id)):
                flags = [f"--build-id={build_id}"] if build_id else []
                subprocess.run(["ld", "-r", *flags, "-o", work / name, work / "a.o"], check=True)
            notes = work / "sys/nvidia_rs_modeset/notes"
            notes.mkdir(parents=True)
            subprocess.run(["objcopy", f"--dump-section=.note.gnu.build-id={notes / '.note.gnu.build-id'}",
                            work / "loaded.ko", work / "scratch.o"], check=True)
            script = (f"source {ROOT / 'tools/desktop_release.sh'}\n"
                      f"nv_rs_module_runs_file {module} {work / 'file.ko'} {work / 'sys'}\n")
            return subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin",
                                  "NV_RS_SYS_MODULE": str(work / "absent")},
                                  capture_output=True, text=True, timeout=10).returncode

    def test_the_same_build_runs(self):
        self.assertEqual(self.runs("nvidia_rs_modeset", "sha1"), 0)

    def test_another_build_does_not(self):
        self.assertEqual(self.runs("nvidia_rs_modeset", "md5"), 1)

    def test_without_a_build_id_on_either_side_nothing_is_confirmed(self):
        self.assertEqual(self.runs("nvidia_rs_modeset", None), 1)
        self.assertEqual(self.runs("nvidia_rs_drm", "sha1"), 1)


class PublishPairTests(unittest.TestCase):
    """nv_rs_publish_pair: both staged copies renamed over their targets, or the previous pair left in place."""

    def publish(self, first_old=b"old core", stage_first=True, stage_second=True, kept=None, restore_fails=False,
                second_old=b"old bridge", pairs=False, link_fails=False):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            first, second = work / "nvidia_rs.ko", work / "nvidia_rs_modeset_bridge.ko"
            if first_old is not None:
                first.write_bytes(first_old)
            second.write_bytes(second_old)
            if kept is not None:
                (work / ".nvidia_rs.ko.old").write_bytes(kept)
            if stage_first:
                (work / ".nvidia_rs.ko.new").write_bytes(b"new core")
            if stage_second:
                (work / ".nvidia_rs_modeset_bridge.ko.new").write_bytes(b"new bridge")
            # a putting back that fails: the kept file cannot be renamed over FIRST
            refuse = ('mv() { case "$*" in *.nvidia_rs.ko.old*) return 1 ;; esac; command mv "$@"; }\n'
                      if restore_fails else "")
            # PAIRS: "X core" goes with "X bridge"; a file that holds "unreadable" cannot be checked (exit 2)
            check = ('pairs() { b="$(cat -- "$1")"; c="$(cat -- "$2")"; case "$b$c" in *unreadable*) return 2 ;; esac\n'
                     '  [ "${b% bridge}" = "${c% core}" ]; }\n' if pairs else "")
            link = 'ln() { return 1; }\n' if link_fails else ""
            script = (f"source {ROOT / 'tools/desktop_release.sh'}\n{refuse}{check}{link}"
                      f"rc=0; nv_rs_publish_pair {first} {second} 0644 {'pairs' if pairs else ''} || rc=$?; echo $rc\n")
            result = subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin"},
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            files = {p.name: p.read_bytes() for p in work.iterdir()}
            return int(result.stdout.split()[-1]), files

    def test_both_files_are_replaced(self):
        rc, files = self.publish()
        self.assertEqual(rc, 0)
        self.assertEqual(files, {"nvidia_rs.ko": b"new core", "nvidia_rs_modeset_bridge.ko": b"new bridge"})

    def test_a_second_rename_that_fails_puts_the_previous_first_back(self):
        rc, files = self.publish(stage_second=False)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"old core", "nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_a_first_file_that_was_not_installed_goes_again(self):
        rc, files = self.publish(first_old=None, stage_second=False)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_a_first_rename_that_fails_changes_nothing(self):
        rc, files = self.publish(stage_first=False)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"old core", "nvidia_rs_modeset_bridge.ko": b"old bridge",
                                 ".nvidia_rs_modeset_bridge.ko.new": b"new bridge"})

    def test_a_failed_putting_back_keeps_the_previous_first(self):
        rc, files = self.publish(stage_second=False, restore_fails=True)
        self.assertEqual(rc, 2)
        self.assertEqual(files, {"nvidia_rs.ko": b"new core", "nvidia_rs_modeset_bridge.ko": b"old bridge",
                                 ".nvidia_rs.ko.old": b"old core"})

    def test_a_kept_first_is_the_one_put_back_not_the_unmatched_one(self):
        # an earlier call left the new core beside the old bridge and kept the old core
        rc, files = self.publish(first_old=b"unmatched core", kept=b"old core", stage_second=False)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"old core", "nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_a_kept_first_goes_once_the_pair_is_published(self):
        rc, files = self.publish(first_old=b"unmatched core", kept=b"old core")
        self.assertEqual(rc, 0)
        self.assertEqual(files, {"nvidia_rs.ko": b"new core", "nvidia_rs_modeset_bridge.ko": b"new bridge"})

    def test_a_kept_first_survives_a_first_rename_that_fails_and_is_put_back(self):
        rc, files = self.publish(first_old=b"unmatched core", kept=b"old core", stage_first=False)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"old core", "nvidia_rs_modeset_bridge.ko": b"old bridge",
                                 ".nvidia_rs_modeset_bridge.ko.new": b"new bridge"})

    def test_a_kept_first_stays_when_it_cannot_be_put_back(self):
        rc, files = self.publish(first_old=b"unmatched core", kept=b"old core", stage_first=False,
                                 restore_fails=True)
        self.assertEqual(rc, 2)
        self.assertEqual(files, {"nvidia_rs.ko": b"unmatched core", "nvidia_rs_modeset_bridge.ko": b"old bridge",
                                 ".nvidia_rs.ko.old": b"old core",
                                 ".nvidia_rs_modeset_bridge.ko.new": b"new bridge"})

    def test_a_kept_first_that_goes_with_the_bridge_is_put_back(self):
        rc, files = self.publish(first_old=b"unmatched core", kept=b"old core", stage_second=False, pairs=True)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"old core", "nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_a_kept_first_an_interrupted_publication_outdated_is_not_put_back(self):
        # a publication of pair b stopped after both renames, before it removed the kept core of pair a
        rc, files = self.publish(first_old=b"b core", second_old=b"b bridge", kept=b"a core", stage_second=False,
                                 pairs=True)
        self.assertEqual(rc, 1)
        self.assertEqual(files, {"nvidia_rs.ko": b"b core", "nvidia_rs_modeset_bridge.ko": b"b bridge"})

    def test_an_outdated_kept_first_goes_with_a_published_pair(self):
        rc, files = self.publish(first_old=b"b core", second_old=b"b bridge", kept=b"a core", pairs=True)
        self.assertEqual(rc, 0)
        self.assertEqual(files, {"nvidia_rs.ko": b"new core", "nvidia_rs_modeset_bridge.ko": b"new bridge"})

    def test_a_kept_first_that_goes_with_nothing_installed_reports_the_pair_apart(self):
        rc, files = self.publish(first_old=b"x core", kept=b"y core", stage_second=False, pairs=True)
        self.assertEqual(rc, 2)
        self.assertEqual(files, {"nvidia_rs.ko": b"x core", "nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_putting_back_a_pair_that_was_apart_already_reports_it_apart(self):
        rc, files = self.publish(first_old=b"x core", stage_second=False, pairs=True)
        self.assertEqual(rc, 2)
        self.assertEqual(files, {"nvidia_rs.ko": b"x core", "nvidia_rs_modeset_bridge.ko": b"old bridge"})

    def test_a_check_that_cannot_be_made_changes_nothing_and_keeps_the_kept_first(self):
        rc, files = self.publish(first_old=b"unreadable core", kept=b"old core", pairs=True)
        self.assertEqual(rc, 3)
        self.assertEqual(files, {"nvidia_rs.ko": b"unreadable core", "nvidia_rs_modeset_bridge.ko": b"old bridge",
                                 ".nvidia_rs.ko.old": b"old core", ".nvidia_rs.ko.new": b"new core",
                                 ".nvidia_rs_modeset_bridge.ko.new": b"new bridge"})

    def test_a_kept_first_that_cannot_be_checked_is_not_removed(self):
        rc, files = self.publish(first_old=b"x core", kept=b"unreadable core", pairs=True)
        self.assertEqual(rc, 3)
        self.assertEqual(files[".nvidia_rs.ko.old"], b"unreadable core")

    def test_a_link_that_fails_beside_a_pair_apart_reports_it_apart(self):
        rc, files = self.publish(first_old=b"x core", pairs=True, link_fails=True)
        self.assertEqual(rc, 2)
        self.assertEqual(files["nvidia_rs.ko"], b"x core")

    def test_the_reload_asks_which_core_goes_with_the_installed_files(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        call = source[source.index('nv_rs_publish_pair "${MOD_DIR}/nvidia_rs.ko"'):]
        self.assertIn("0644 core_goes_with_installed", call[:call.index("PUBLISHED=$?")])
        check = source[source.index("core_goes_with_installed() {"):]
        check = check[:check.index("\n}\n")]
        self.assertIn('nv_rs_core_goes_with "$1" "$2"', check)
        self.assertIn('nv_rs_core_goes_with "${STAGE2_MODESET_KO}" "$2"', check)
        # nvidia_rs_drm.ko imports from the core and from nvidia_rs_modeset.ko
        self.assertIn('nv_rs_core_goes_with "${STAGE2_DRM_KO}" "$2" "${STAGE2_MODESET_KO}"', check)
        self.assertIn('"${PUBLISHED}" -eq 3', source)

    def test_a_reload_without_a_repository_core_takes_the_kept_one_that_goes_with_the_bridge(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        choice = source[source.index("RS_FROM_KEPT=0"):source.index("# A teardown that fails while the old")]
        self.assertIn('[ ! -f "${REPO_ROOT}/kernel-open/nvidia_rs.ko" ]', choice)
        # both cores are checked against the bridge this reload installs, not the installed one
        self.assertIn('nv_rs_core_goes_with "${BRIDGE_SRC}" "${KEPT_RS_KO}"', choice)
        self.assertIn('stage_module "${KEPT_RS_KO}" nvidia_rs.ko', choice)
        # only a mismatch (exit 1) of the installed core selects it, not a check that could not be made (exit 2)
        self.assertIn('nv_rs_core_goes_with "${BRIDGE_SRC}" "${MOD_DIR}/nvidia_rs.ko"; [ "$?" -eq 1 ]; }', choice)
        self.assertLess(source.index("BRIDGE_SRC="), source.index("RS_FROM_KEPT=0"))
        self.assertIn('BRIDGE_KO="$(stage_module "${BRIDGE_SRC}")"', source)
        # chosen before the pair check that would refuse the installed files
        self.assertLess(source.index("RS_FROM_KEPT=1"), source.index('nv_rs_check_module_pair "${BRIDGE_KO}"'))

    def test_the_warning_names_a_kept_core_only_when_it_goes_with_the_bridge(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        name = source.index("the nvidia_rs.ko that goes with the installed bridge is kept at ${KEPT_RS_KO}")
        guard = source[source.rindex("if ", 0, name):name]
        self.assertIn('nv_rs_core_goes_with "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" "${KEPT_RS_KO}"', guard)

    def test_the_staged_stage2_drm_module_is_checked_against_the_core_and_modeset(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        check = source.index('nv_rs_check_module_pair "${STAGE2_DRM_KO}" "${RS_KO}" "${DRM_PAIR}" "${STAGE2_MODESET_KO}"')
        self.assertLess(check, source.index("nv_rs_finish_uninterrupted"))

    def test_the_running_bridge_is_copied_to_run_before_the_installed_one_is_replaced(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        copy = source.index('cp -- "${OLD_BRIDGE_KO}" "${NV_RS_RUNNING_BRIDGE}.new"')
        guard = source[source.rindex("\nif ", 0, copy):copy]
        self.assertIn('nv_rs_module_runs_file nvidia_rs_modeset_bridge "${OLD_BRIDGE_KO}"', guard)
        self.assertLess(copy, source.index("nv_rs_finish_uninterrupted /run"))
        self.assertLess(copy, source.index('nv_rs_publish_pair "${MOD_DIR}/nvidia_rs.ko"'))

    def test_a_restored_old_bridge_is_kept_in_run_for_the_next_reload(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        restore = source[source.index("restore_module() {"):]
        restore = restore[:restore.index("        nvidia_modeset)")]
        self.assertIn('cp -- "${OLD_BRIDGE_KO}" "${NV_RS_RUNNING_BRIDGE}.new"', restore)
        start = source[source.index('OLD_BRIDGE_KO=""\n'):source.index("# That copy is only a recovery")]
        self.assertIn('nv_rs_module_runs_file nvidia_rs_modeset_bridge "${NV_RS_RUNNING_BRIDGE}"', start)
        self.assertLess(source.index('rm -f -- "${NV_RS_RUNNING_BRIDGE}"\n'), source.index("=== Reload complete ==="))

    def test_the_reload_cleans_the_copies_beside_the_targets_on_exit_but_not_the_kept_core(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        trap = source[source.index("trap 'rm -f -- "):]
        trap = trap[:trap.index("EXIT")]
        for path in ('nv_rs_staged "${MOD_DIR}/nvidia_rs.ko"', 'nv_rs_staged "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"'):
            self.assertIn(path, trap)
        # the kept core goes only through nv_rs_publish_pair, once the installed pair is whole again
        self.assertNotIn("nv_rs_pair_keep", trap)
        # An inherited path must never become a root cleanup target, even on an early exit.
        # It is assigned in tools/desktop_release.sh, which the reload reads in before it sets the trap.
        release = (ROOT / "tools/desktop_release.sh").read_text()
        self.assertIn("\nNV_RS_RUNNING_BRIDGE=/run/", release)
        self.assertNotIn("NV_RS_RUNNING_BRIDGE=", source)
        self.assertLess(source.index('. "${REPO_ROOT}/tools/desktop_release.sh"'), source.index("trap 'rm -f -- "))
        self.assertIn('"${NV_RS_RUNNING_BRIDGE}.new"', trap)
        self.assertNotIn('"${NV_RS_RUNNING_BRIDGE}" ', trap)

    def test_the_reload_warns_about_an_installed_pair_left_apart_before_any_change(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        warning = source.index("does not load against the installed")
        self.assertLess(warning, source.index("nv_rs_finish_uninterrupted"))
        self.assertNotIn("exit 1", source[source.rindex("\nif ", 0, warning):source.index("\nfi\n", warning)])

    def test_the_reload_refuses_a_running_bridge_it_holds_no_copy_of(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        check = source.index('nv_rs_module_runs_file nvidia_rs_modeset_bridge "${OLD_BRIDGE_KO}"')
        self.assertLess(check, source.index("nv_rs_finish_uninterrupted"))
        self.assertGreater(check, source.index('OLD_BRIDGE_KO="${STAGE}/running/nvidia_rs_modeset_bridge.ko"'))


class RestoreBridgeTests(unittest.TestCase):
    """restore_module puts the bridge back on whichever core is loaded."""

    def restore(self, old_core, old_bridge="running/bridge.ko", refused=()):
        """Runs restore_module in a private directory, with the bridge files and the /run copy inside it; paths in
        the result and in `refused` are relative to it."""
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        start = source.index("restore_module() {")
        restore_fn = source[start:source.index("\nbind_nvidia_rs()", start)]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            if old_bridge:
                (work / old_bridge).parent.mkdir(parents=True, exist_ok=True)
                (work / old_bridge).write_bytes(b"old bridge")
            (work / "run").mkdir()
            running = work / "run/running-bridge.ko"
            refused_cases = "".join(f"        {work / path}) return 1 ;;\n" for path in refused)
            script = (
                f"OLD_CORE={old_core}\nOLD_BRIDGE_KO=\"{work / old_bridge if old_bridge else ''}\"\n"
                f"BRIDGE_KO=/stage/bridge.ko\nNV_RS_RUNNING_BRIDGE=\"{running}\"\n"
                f'insmod() {{\n    echo "insmod $*"\n    case "$1" in\n{refused_cases}    esac\n}}\n'
                f"{restore_fn}\nrc=0; restore_module nvidia_rs_modeset_bridge || rc=$?\necho rc=$rc\n"
            )
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10, cwd=work)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.running_copy = running.read_bytes() if running.exists() else None
            self.assertFalse(Path(f"{running}.new").exists())
            return [line.replace(f"{work}/", "") for line in result.stdout.splitlines()]

    def test_the_old_core_gets_the_bridge_it_ran_with(self):
        self.assertEqual(self.restore(1), ["insmod running/bridge.ko", "rc=0"])
        # the next reload restores it from its copy in /run
        self.assertEqual(self.running_copy, b"old bridge")

    def test_the_old_core_gets_the_new_bridge_when_the_kernel_refuses_its_own(self):
        self.assertEqual(self.restore(1, refused=["running/bridge.ko"]),
                         ["insmod running/bridge.ko", "insmod /stage/bridge.ko", "rc=0"])
        self.assertIsNone(self.running_copy)

    def test_without_an_installed_bridge_the_old_core_gets_the_new_one(self):
        self.assertEqual(self.restore(1, old_bridge=""), ["insmod /stage/bridge.ko", "rc=0"])

    def test_a_running_stage2_is_restored_from_its_checked_copies(self):
        source = (ROOT / "tools/reload_stage1.sh").read_text()
        start = source.index("restore_module() {")
        restore_fn = source[start:source.index("\nbind_nvidia_rs()", start)]
        self.assertIn('insmod "${STAGE2_MODESET_KO}"', restore_fn)
        self.assertIn('insmod "${STAGE2_DRM_KO}"', restore_fn)
        self.assertNotIn("${MOD_DIR}", restore_fn)

    def test_the_new_core_gets_the_bridge_checked_against_it(self):
        self.assertEqual(self.restore(0), ["insmod /stage/bridge.ko", "rc=0"])
        self.assertIsNone(self.running_copy)
        # an absolute path stays as it is (`Path.__truediv__`)
        self.assertEqual(self.restore(0, refused=["/stage/bridge.ko"]), ["insmod /stage/bridge.ko", "rc=1"])


if __name__ == "__main__":
    unittest.main()
