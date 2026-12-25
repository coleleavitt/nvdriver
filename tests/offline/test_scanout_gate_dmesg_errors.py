# SPDX-License-Identifier: MIT
"""Offline tests for driver-error classification used by the scanout gate."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AWK = REPO / "tools" / "dmesg-errors.awk"

CONNECTOR_MAP = """\
PROBE card=/dev/dri/card0
BIT  8 dpyId=0x00000100 connectorId=64 name=DP-1 status=disconnected
BIT  9 dpyId=0x00000200 connectorId=66 name=DP-2 status=disconnected
BIT 10 dpyId=0x00000400 connectorId=68 name=HDMI-A-1 status=connected
BIT 14 dpyId=0x00004000 connectorId=76 name=DP-6 status=connected
CONNECTOR_ID_MASK=0x00004f00
CONNECTOR_ID_BITS=8,9,10,14
CONNECTOR_ID_COUNT=4
"""

DPCD_OTHER = (
    "[ 3927.401243] nvidia_rs_modeset: dpy 0x100 DPCD caps: 0x000e=0x00 "
    "ext_block=skipped base 0x00/0x00 (read failed) ext 0x00/0x00 (skipped) "
    "-> bw 0x1e lanes 4 fake"
)
AUX_OTHER = (
    "[ 3927.401339] nvidia_rs_modeset: DP AUX rd addr=0xe len=1 dpy=0x4000 "
    "failed st=0x1f reply=0x0 sz=0"
)
AUX_WR_OTHER = (
    "[ 3927.401400] nvidia_rs_modeset: DP AUX wr addr=0x0 len=1 dpy=0x4000 "
    "failed st=0x1f reply=0x0 sz=0"
)
DPCD_SELECTED = (
    "[ 3927.401500] nvidia_rs_modeset: dpy 0x400 DPCD caps: 0x000e=0x00 "
    "ext_block=skipped base 0x00/0x00 (read failed) ext 0x00/0x00 (skipped) "
    "-> bw 0x1e lanes 4 fake"
)
AUX_SELECTED = (
    "[ 3927.401600] nvidia_rs_modeset: DP AUX rd addr=0xe len=1 dpy=0x400 "
    "failed st=0x1f reply=0x0 sz=0"
)
GENERIC_ERROR = "[ 3927.401700] nvidia_rs: UVM mmap failed rc=-12"
DP_CTRL = (
    "[ 3927.417672] nvidia_rs_modeset: DP ctrl 0x731341 dpy=0x4000 st=0x1f "
    "connect_state st=0x0 mask=0x4000 dpy_up=1 retry_ms=0"
)


class TestDmesgErrors(unittest.TestCase):
    def count(self, lines: list[str], *, selected: str | None,
              mapping: str | None = CONNECTOR_MAP) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("CONNECTOR_MAP", None)
        env.pop("SELECTED_CONNECTOR", None)
        if selected is not None:
            env["SELECTED_CONNECTOR"] = selected
        with tempfile.TemporaryDirectory() as td:
            if mapping is not None:
                path = Path(td) / "display.log"
                path.write_text(mapping)
                env["CONNECTOR_MAP"] = str(path)
            return subprocess.run(
                ["awk", "-f", str(AWK)],
                input="\n".join(lines) + "\n",
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )

    def assert_counts(
        self, proc: subprocess.CompletedProcess[str], *, errors: int, ignored: int = 0
    ) -> None:
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.split(), [str(errors), str(ignored)], proc.stderr)

    def test_ignores_other_dp_connector_dpcd_and_aux_failures(self):
        proc = self.count(
            [DPCD_OTHER, AUX_OTHER, DPCD_SELECTED, AUX_SELECTED, GENERIC_ERROR, DP_CTRL],
            selected="HDMI-A-1",
        )
        self.assert_counts(proc, errors=3, ignored=2)

    def test_ignores_aux_read_but_not_write_on_other_dp(self):
        proc = self.count([AUX_OTHER, AUX_WR_OTHER], selected="HDMI-A-1")
        # Reads are connector probing; writes may be DSC/FEC or teardown of
        # another port and stay actionable.
        self.assert_counts(proc, errors=1, ignored=1)

    def test_counts_selected_dp_connector_failures(self):
        proc = self.count(
            [DPCD_OTHER, AUX_OTHER, DPCD_SELECTED, AUX_SELECTED],
            selected="DP-6",
        )
        # DP-1 is another DP connector; HDMI-A-1 is not a DP connector, so its
        # diagnostics stay actionable even when DP-6 is selected.
        self.assert_counts(proc, errors=3, ignored=1)

    def test_counts_unknown_dpy_and_non_dp_connector_failures(self):
        other_hdmi = DPCD_SELECTED.replace("dpy 0x400", "dpy 0x8000")
        unknown = DPCD_SELECTED.replace("dpy 0x400", "dpy 0x2000")
        proc = self.count([other_hdmi, unknown], selected="HDMI-A-1")
        self.assert_counts(proc, errors=2)

    def test_without_selected_connector_counts_every_failure(self):
        proc = self.count([DPCD_OTHER, AUX_OTHER, DPCD_SELECTED], selected=None)
        self.assert_counts(proc, errors=3)

    def test_without_connector_map_counts_every_failure(self):
        proc = self.count([DPCD_OTHER, AUX_OTHER], selected="HDMI-A-1", mapping=None)
        self.assert_counts(proc, errors=2)

    def test_missing_selected_connector_disables_filtering(self):
        proc = self.count([DPCD_OTHER, AUX_OTHER], selected="DP-9")
        self.assert_counts(proc, errors=2, ignored=0)


if __name__ == "__main__":
    unittest.main()
