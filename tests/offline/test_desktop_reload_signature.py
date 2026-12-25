"""reload_stage1.sh replaces the installed modules that the published boot entries load: NV_RS_ALLOW_UNSIGNED=1 is
refused before anything is replaced when one of those entries enforces signatures on its command line."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from desktop_profile_sandbox import profile_registry_binds
from test_uninstall_unbind_order import sandbox_empty_dir_args, sandbox_works

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "615.71.09"

# Every step that would change the running stack or the installed files is recorded. The running kernel loads
# unsigned modules (lockdown none below, no Secure Boot, no sig_enforce parameter) and no signing key is there.
HOOKS = r'''
for cmd in rmmod insmod modprobe sv systemctl install depmod udevadm; do
    eval "$cmd() { echo \"$cmd \$*\" >> /work/ops; }"
done
mokutil() { echo "SecureBoot disabled"; }
modinfo() {
    case "$*" in
        *"-F nv_rs_profiles"*) echo 615.71.09 620.85.02 621.73.03 ;;
        *"-F version"*) echo 615.71.09 ;;
        *"-F depends"*) echo ;;
        *nvidia-modeset*) echo /work/stock/nvidia-modeset.ko ;;
        *nvidia-drm*) echo /work/stock/nvidia-drm.ko ;;
        *) return 1 ;;
    esac
}
'''
# The bridge/core pair check reads real modules (tests/offline/test_check_module_pair.py, test_desktop_reload_pair.py);
# the empty files here pass it. Only that check is stubbed: the release check still reads the profile registry
# (driver_profile.py, tools/desktop_release.sh), and a stub that answered it too would leave no release supported.
PAIR_PASSES = 'python3() { case "$*" in *check_module_pair.py*) return 0 ;; esac; command python3 "$@"; }\n'


def stage1(arguments):
    return ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
            f"\tlinux\t/vmlinuz root=UUID=root-uuid ro {arguments} nv_rs_desktop=stage1\n}}\n")


def run_reload(published_arguments, bridge=b"", core=b"", tools=(), hooks=HOOKS + PAIR_PASSES):
    """Runs the reload with NV_RS_ALLOW_UNSIGNED=1; /boot/grub/grub.cfg offers a Stage 1 entry with
    PUBLISHED_ARGUMENTS on its command line. BRIDGE and CORE are the repository build's modules, TOOLS more scripts of
    tools/ the reload runs. Returns the result and the recorded steps."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "tools").mkdir()
        for script in ("reload_stage1.sh", "desktop_release.sh", *tools):
            shutil.copyfile(ROOT / "tools" / script, work / "tools" / script)
        (work / "tools/sign_modules.sh").write_text("exit 0\n")
        bridge_ko = work / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
        bridge_ko.parent.mkdir(parents=True)
        bridge_ko.write_bytes(bridge)
        (work / "kernel-open/nvidia_rs.ko").write_bytes(core)
        (work / "stock").mkdir()
        (work / "stock/nvidia-modeset.ko").write_text("modeset")
        (work / "stock/nvidia-drm.ko").write_text("drm")
        (work / "boot/grub").mkdir(parents=True)
        (work / "boot/grub/grub.cfg").write_text("menuentry Ubuntu {}\n" + stage1(published_arguments))
        (work / "lockdown").write_text("[none] integrity confidentiality\n")
        (work / "hooks.sh").write_text(hooks)
        result = subprocess.run(
            [shutil.which("bwrap"), "--unshare-all", "--uid", "0", "--gid", "0",
             "--die-with-parent", "--cap-drop", "ALL",
             "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
             "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run",
             "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
             *sandbox_empty_dir_args(("/usr/local/sbin",)),
             "--dir", "/run/systemd/system",
             "--bind", tmp, "/work", *profile_registry_binds(), "--bind", str(work / "boot"), "/boot",
             "--ro-bind", str(work / "lockdown"), "/sys/kernel/security/lockdown",
             "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
             "--setenv", "NV_RS_DRIVER_VERSION", RELEASE,
             "--setenv", "NV_RS_ALLOW_UNSIGNED", "1",
             "--setenv", "NV_RS_ALLOW_MISSING_FW", "1",
             "--setenv", "BASH_ENV", "/work/hooks.sh",
             "/bin/bash", "/work/tools/reload_stage1.sh"],
            capture_output=True, text=True, timeout=30,
        )
        ops = (work / "ops").read_text().splitlines() if (work / "ops").exists() else []
        return result, ops


def replaced(ops):
    """Whether the reload wrote the new nvidia_rs.ko beside the installed one (it renames it over it next)."""
    return any(op.startswith("install -m 0644 ") and op.endswith("/.nvidia_rs.ko.new") for op in ops)


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class ReloadSignaturePolicyTests(unittest.TestCase):
    def test_unsigned_replacement_for_entries_that_load_unsigned_modules(self):
        # The reload goes on to the replacement (the sandbox's install only records it, so the rename stops it).
        result, ops = run_reload("quiet")
        self.assertTrue(replaced(ops), result.stdout + result.stderr)

    def test_unsigned_replacement_refused_for_an_enforcing_entry(self):
        # GRUB removes the quotes before the kernel reads the arguments.
        for arguments in ("quiet module.sig_enforce=1", "lockdown=integrity", "quiet 'module.sig_enforce=1'",
                          "module.sig_enforce='1'", 'lockdown="integrity"'):
            with self.subTest(arguments=arguments):
                result, ops = run_reload(arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("enforces signatures", result.stderr)
                self.assertEqual(ops, [], ops)

    def test_unsigned_replacement_refused_for_an_entry_grub_evaluates_at_boot(self):
        # A variable's value is GRUB's state when the entry boots: it may hold an enforcing argument.
        result, ops = run_reload("quiet $extra_cmdline")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("depends on how GRUB evaluates", result.stderr)
        self.assertEqual(ops, [], ops)


if __name__ == "__main__":
    unittest.main()
