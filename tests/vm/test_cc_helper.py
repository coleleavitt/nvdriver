#!/usr/bin/env python3
"""Unit tests for tests/vm/cc_helper.py."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

if __package__:
    from .cc_helper import available_cc_cmds, cc_cmd, run_probe
else:
    from cc_helper import available_cc_cmds, cc_cmd, run_probe


class CcHelperTests(unittest.TestCase):
    def test_unset_empty_and_whitespace_default_to_cc(self) -> None:
        self.assertEqual(cc_cmd({}), ["cc"])
        self.assertEqual(cc_cmd({"CC": ""}), ["cc"])
        self.assertEqual(cc_cmd({"CC": "   "}), ["cc"])

    def test_splits_compiler_with_flags(self) -> None:
        self.assertEqual(cc_cmd({"CC": "cc -m64"}), ["cc", "-m64"])
        self.assertEqual(cc_cmd({"CC": "env cc -std=c11"}), ["env", "cc", "-std=c11"])

    def test_preserves_bare_executable_path_with_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wrapper_dir = Path(td) / "cc dir"
            wrapper_dir.mkdir()
            wrapper = wrapper_dir / "my cc"
            wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(cc_cmd({"CC": str(wrapper)}), [str(wrapper)])

    def test_supports_quoted_executable_path_with_spaces_and_flags(self) -> None:
        self.assertEqual(
            cc_cmd({"CC": "'/tmp/cc dir/my cc' -std=c11"}),
            ["/tmp/cc dir/my cc", "-std=c11"],
        )

    def test_resolves_relative_compiler_paths_for_cwd_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other_cwd:
            wrapper_dir = Path(td) / "cc dir"
            wrapper_dir.mkdir()
            wrapper = wrapper_dir / "my cc"
            wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
            prev_cwd = os.getcwd()
            try:
                os.chdir(td)
                expected = os.path.join(os.getcwd(), "./cc dir/my cc")
                bare = cc_cmd({"CC": "./cc dir/my cc"})
                quoted = cc_cmd({"CC": "'./cc dir/my cc' -std=c11"})
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(bare, [expected])
            self.assertEqual(quoted, [expected, "-std=c11"])
            subprocess.run(bare, cwd=other_cwd, check=True)

    def test_preserves_symlink_parent_traversal_for_relative_compiler_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other_cwd:
            root = Path(td)
            (root / "tools" / "bin").mkdir(parents=True)
            real_cc = root / "tools" / "cc"
            real_cc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            real_cc.chmod(real_cc.stat().st_mode | stat.S_IXUSR)
            work = root / "work"
            work.mkdir()
            (work / "toolchain").symlink_to("../tools/bin")
            prev_cwd = os.getcwd()
            try:
                os.chdir(work)
                resolved = cc_cmd({"CC": "./toolchain/../cc"})
                expected = os.path.join(os.getcwd(), "./toolchain/../cc")
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(resolved, [expected])
            subprocess.run(resolved, cwd=other_cwd, check=True)

    def test_reads_process_environ_when_env_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"CC": "env cc -O1"}, clear=False):
            self.assertEqual(cc_cmd(), ["env", "cc", "-O1"])
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cc_cmd(), ["cc"])

    def test_available_cc_cmds_falls_back_to_configured_cc(self) -> None:
        self.assertEqual(available_cc_cmds({"PATH": "", "CC": "env my-cc"}), [["env", "my-cc"]])
        self.assertEqual(available_cc_cmds({"CC": "other-cc"}), [["other-cc"]])
        with tempfile.TemporaryDirectory() as td:
            clang = Path(td) / "clang"
            clang.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            clang.chmod(clang.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(available_cc_cmds({"PATH": td, "CC": "other-cc"}), [["clang"]])
            gcc = Path(td) / "gcc"
            gcc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            gcc.chmod(gcc.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(available_cc_cmds({"PATH": td, "CC": "other-cc"}), [["gcc"], ["clang"]])
            with mock.patch.dict(os.environ, {"PATH": "", "CC": "env my-cc"}, clear=True):
                self.assertEqual(available_cc_cmds(), [["env", "my-cc"]])

    def test_run_probe_forwards_args_and_returns_completed_process(self) -> None:
        completed = subprocess.CompletedProcess(["/tmp/probe"], 0, stdout="ok\n")
        with mock.patch.object(subprocess, "run", return_value=completed) as run_mock:
            result = run_probe(
                Path("/tmp/probe"),
                "demo_case",
                cwd="/tmp",
                input="payload",
                timeout=30,
                capture_output=True,
                text=True,
            )
        self.assertIs(result, completed)
        run_mock.assert_called_once_with(
            ["/tmp/probe"],
            cwd="/tmp",
            input="payload",
            check=True,
            timeout=30,
            capture_output=True,
            text=True,
        )

    def test_run_probe_timeout_names_case_and_budget(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(["probe"], 15)):
            with self.assertRaisesRegex(AssertionError, r"demo_case probe timed out after 15s"):
                run_probe(Path("probe"), "demo_case")

    def test_run_probe_propagates_called_process_error(self) -> None:
        err = subprocess.CalledProcessError(2, ["probe"])
        with mock.patch.object(subprocess, "run", side_effect=err):
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                run_probe("probe", "failing_case")
        self.assertIs(ctx.exception, err)


if __name__ == "__main__":
    unittest.main()
