"""Ordering in install_desktop_boot.sh that survives a power loss or keeps a running Stage 1 reloadable: what the menu
withdraws reaches the disk before the first module is replaced, what an entry loads reaches it before the entry is
published, and a Stage 2-only install keeps the bridge a running Stage 1 session loaded for that boot."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class InstallDurabilityTests(unittest.TestCase):
    def setUp(self):
        self.source = (ROOT / "tools/install_desktop_boot.sh").read_text()

    def test_the_withdrawn_menu_is_synced_before_the_first_module_is_replaced(self):
        withdrawal = self.source.index("=== 1b. Withdrawing")
        modules = self.source.index('echo "=== 2. Installing signed modules')
        self.assertIn("\nsync\n", self.source[withdrawal:modules])

    def test_the_installed_files_are_synced_before_the_entries_are_published(self):
        hook = self.source.index('echo "=== 4. Installing early boot loader')
        entries = self.source.index('echo "=== 5. Installing GRUB entries')
        self.assertIn("\nsync\n", self.source[hook:entries])

    def test_a_running_stage1_bridge_is_kept_in_run_before_the_installed_one_goes(self):
        removal = self.source.index('rm -f -- "${BRIDGE_INSTALLED}"')
        keep = self.source.rindex('cp -- "${BRIDGE_INSTALLED}" "${NV_RS_RUNNING_BRIDGE}.new"', 0, removal)
        guard = self.source[self.source.rindex("\n    if ", 0, keep):keep]
        self.assertIn('nv_rs_module_runs_file nvidia_rs_modeset_bridge "${BRIDGE_INSTALLED}"', guard)
        self.assertIn('mv -f -- "${NV_RS_RUNNING_BRIDGE}.new" "${NV_RS_RUNNING_BRIDGE}"', self.source[keep:removal])
        # the path reload_stage1.sh restores from, assigned once in tools/desktop_release.sh
        self.assertNotIn("NV_RS_RUNNING_BRIDGE=", self.source)


if __name__ == "__main__":
    unittest.main()
