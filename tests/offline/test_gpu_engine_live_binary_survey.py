from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import _survey_inputs as survey  # noqa: E402
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import builtins
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch


class EngineLiveSurveyTests(unittest.TestCase):
    def test_survey_with_snapshot_completeness_and_drift_contract(self) -> None:
        import check_gpu_engine_live_binary as production

        def invoke(incomplete=False, allow=False, drift=False):
            captured = {}
            transcript = Path("/original/transcript")
            class FakeRM:
                TRANSCRIPT = transcript
            class FakeDispatch:
                RECORDED = ("Load",)
                @staticmethod
                def construct():
                    return None
            class FakeEngine:
                @staticmethod
                def q(_address):
                    return 0x9000
            entry = {"class_id": "2a", "slot": "Load", "completed": True,
                     "instances_dispatched": 1, "instances_expected": 1,
                     "target_callbacks": [{"status": "0"}], "statuses": ["0"],
                     "register_accesses": [], "transcript_sha256": "digest"}
            stdout = "" if incomplete else "SURVEY " + json.dumps(entry) + "\n"
            process = SimpleNamespace(returncode=1 if incomplete else 0, stdout=stdout)
            def write(_path, report, **_kwargs):
                captured["report"] = report
                if drift:
                    raise SystemExit("drift")
            argv = ["check_gpu_engine_live_binary.py"]
            if drift or not allow:
                argv.append("--check")
            if allow:
                argv.append("--allow-incomplete")
            with (patch.object(production, "R", FakeRM),
                  patch.object(production, "D", FakeDispatch),
                  patch.object(production, "E", FakeEngine),
                  patch.object(production, "world", {"stubs": [(0x9000, "Load", 1)],
                                                        "engstates": {0x9100: 42 << 8}}),
                  patch.object(production, "CHILDREN", {42: {"gv100_instances": 1}}),
                  patch.object(production, "SPINE", {"children": [{"class_id": 42,
                                                                       "name": "test-engine"}]}),
                  patch.object(production, "READ_POLICY_TEXT", "read"),
                  patch.object(production, "WRITE_POLICY_TEXT", "write"),
                  patch.object(production, "READ_FIXTURE_SOURCES", {}),
                  patch.object(production, "WORKER_TIMEOUT_SECONDS", 1),
                  patch.object(production, "reset_transcript_caches"),
                  patch.object(production, "write_or_check_json", side_effect=write),
                  patch("subprocess.run", return_value=process),
                  patch.object(sys, "argv", argv)):
                output = io.StringIO()
                with redirect_stdout(output):
                    if drift:
                        with self.assertRaisesRegex(SystemExit, "drift"):
                            production._survey_with_snapshot(4, "digest")
                    else:
                        result = production._survey_with_snapshot(4, "digest")
                return result if not drift else None, captured, output.getvalue(), FakeRM.TRANSCRIPT

        result, report, _output, restored = invoke()
        self.assertEqual(result, 0, report)
        self.assertEqual(report["report"]["callbacks"][0]["completed"], True)
        self.assertEqual(restored, Path("/original/transcript"))
        result, report, _output, restored = invoke(incomplete=True)
        self.assertEqual(result, 1)
        self.assertIn("test-engine", report["report"]["callbacks"][0]["class"])
        self.assertEqual(restored, Path("/original/transcript"))
        result, report, output, restored = invoke(incomplete=True, allow=True)
        self.assertEqual(result, 0, report)
        self.assertIn("test-engine", output)
        self.assertTrue(report["report"]["callbacks"][0]["incomplete"])
        self.assertEqual(restored, Path("/original/transcript"))
        _, report, output, restored = invoke(incomplete=True, drift=True)
        self.assertEqual(json.loads(output.splitlines()[0])["report_status"], "not_current")
        self.assertTrue(report["report"]["callbacks"][0]["incomplete"])
        self.assertEqual(restored, Path("/original/transcript"))

    def test_empty_internal_snapshot_fd_is_unset(self) -> None:
        import check_gpu_engine_live_binary as production
        with patch.dict(os.environ, {"NV_RS_SURVEY_SNAPSHOT_FD": ""}):
            self.assertIsNone(production.inherited_snapshot_fd())

    def test_setup_failure_emits_stopped_survey_record(self) -> None:
        environment = dict(os.environ)
        environment["NV_KERNEL_O_BINARY"] = "/missing/stock-object"
        environment.pop("NV_RS_RM_OBJECT", None)
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/check_gpu_engine_live_binary.py"),
             "SURVEY-ONE", "3827ff", "Load"], cwd=ROOT, env=environment,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1)
        self.assertIn('"worker_result_state": "harness_error"', result.stdout)
        self.assertIn("pinned stock object, Unicorn, Capstone", result.stdout)
        self.assertIn("emulator prerequisites unavailable", result.stdout)
        self.assertTrue(any(reason in result.stdout for reason in
                            ("No such file or directory", "No module named 'unicorn'",
                             "No module named 'capstone'", "import of unicorn halted",
                             "import of capstone halted")), result.stdout)
        self.assertIn('"earlier_callbacks_context": null', result.stdout)

    def test_check_skips_uncaught_stock_object_open_failures_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ)
            environment["NV_KERNEL_O_BINARY"] = directory
            environment.pop("NV_RS_RM_OBJECT", None)
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/check_gpu_engine_live_binary.py"), "--check"],
                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("SKIP (live oracle not checked)", result.stdout)
        self.assertIn("emulator prerequisites unavailable", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_directory_open_failure_is_wrapped_without_unicorn(self) -> None:
        import check_gpu_engine_live_binary as production
        real_import = builtins.__import__
        def directory_error(name, *args, **kwargs):
            if name == "check_gpu_engine_dispatch_binary":
                raise IsADirectoryError("stock object path is a directory")
            return real_import(name, *args, **kwargs)
        with patch.object(production, "E", None), \
             patch("builtins.__import__", side_effect=directory_error):
            with self.assertRaisesRegex(production.EmulatorPrerequisiteError,
                                        "stock object path is a directory"):
                production.initialize_emulator()

    def test_survey_restores_environment_and_closes_snapshot_on_failure(self) -> None:
        import check_gpu_engine_live_binary as production
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "trace"
            original_bytes = b"R 20 30\n"
            source.write_bytes(original_bytes)
            snapshot, fd, _digest = survey.transcript_snapshot(source)
            original = Path("original-transcript")
            fake_rm = SimpleNamespace(TRANSCRIPT=original, _first_reads={},
                                      _first_reads_identity=None)
            old_env = os.environ.get("NV_RS_SURVEY_SNAPSHOT_FD")
            old_trace = os.environ.get("NV_RS_TRACE_TRANSCRIPT")
            expected_path = survey.resolve_survey_transcript(ROOT, {})
            selected_paths = []
            try:
                os.environ["NV_RS_TRACE_TRANSCRIPT"] = ""
                production.R = fake_rm
                with patch.object(production, "initialize_emulator"), \
                     patch.object(production, "transcript_snapshot",
                                  side_effect=lambda path: (selected_paths.append(path) or
                                                            (snapshot, fd,
                                                             survey.digest_fd(fd)))), \
                     patch.object(production, "_survey_with_snapshot",
                                  side_effect=SystemExit("forced report failure")):
                    with self.assertRaisesRegex(SystemExit, "forced report failure"):
                        production.survey()
                self.assertEqual(fake_rm.TRANSCRIPT, original)
                self.assertEqual(os.environ.get("NV_RS_SURVEY_SNAPSHOT_FD"), old_env)
                self.assertEqual(selected_paths, [expected_path])
                self.assertEqual(os.environ.get("NV_RS_TRACE_TRANSCRIPT"), "")
                with self.assertRaises(OSError):
                    os.fstat(fd)
            finally:
                if old_env is None:
                    os.environ.pop("NV_RS_SURVEY_SNAPSHOT_FD", None)
                else:
                    os.environ["NV_RS_SURVEY_SNAPSHOT_FD"] = old_env
                if old_trace is None:
                    os.environ.pop("NV_RS_TRACE_TRANSCRIPT", None)
                else:
                    os.environ["NV_RS_TRACE_TRANSCRIPT"] = old_trace
                production.R = None

    def test_direct_survey_one_reads_and_reports_its_own_snapshot(self) -> None:
        import check_gpu_engine_live_binary as production
        with tempfile.TemporaryDirectory() as directory:
            selected_path = Path(directory) / "trace"
            original_bytes = b"R 20 30\n"
            altered_bytes = original_bytes + b"W 20 40\n"
            selected_path.write_bytes(original_bytes)
            fake_rm = SimpleNamespace(TRANSCRIPT=selected_path, _first_reads={},
                                      _first_reads_identity=None, state={"diag": []})
            fake_dispatch = SimpleNamespace(run_pass=lambda *_args: 0)
            class_id = 0x3827ff
            old_fd = os.environ.pop("NV_RS_SURVEY_SNAPSHOT_FD", None)
            old_trace = os.environ.get("NV_RS_TRACE_TRANSCRIPT")
            observed = {}
            try:
                production.R = fake_rm

                def replace_source_after_snapshot(_selected):
                    selected_path.write_bytes(altered_bytes)
                    observed["bytes_read"] = Path(fake_rm.TRANSCRIPT).read_bytes()
                    return []
                with patch.object(production, "initialize_emulator"), \
                     patch.object(production, "resolve_survey_transcript", return_value=selected_path), \
                     patch.object(production, "construct", side_effect=replace_source_after_snapshot), \
                     patch.object(production, "D", fake_dispatch), \
                     patch.object(production, "live", {"lines": []}), \
                     redirect_stdout(io.StringIO()) as output:
                    production.survey_one(class_id, "Load", stage_alone=True)
                record = json.loads(output.getvalue().removeprefix("SURVEY "))
                self.assertEqual(observed["bytes_read"], original_bytes)
                self.assertEqual(record["transcript_sha256"], hashlib.sha256(original_bytes).hexdigest())
            finally:
                if old_fd is not None:
                    os.environ["NV_RS_SURVEY_SNAPSHOT_FD"] = old_fd
                if old_trace is None:
                    os.environ.pop("NV_RS_TRACE_TRANSCRIPT", None)
                else:
                    os.environ["NV_RS_TRACE_TRANSCRIPT"] = old_trace
                production.R = None

    def test_write_method_policy_matches_bar2_memory_subrange_behavior(self) -> None:
        import check_gpu_engine_live_binary as production
        old_window = production.BAR0_WIN[0]
        old_vram = production.BAR2_VRAM.copy()
        writes = []
        try:
            production.E = SimpleNamespace(wd=lambda address, value:
                                           writes.append((address, value)))
            production.live = {"active": None}
            production.BAR2_VRAM.clear()
            production.BAR0_WIN[0] = 0x7fff0d000
            production.register_write([None, None, 0x700010, 0x55])
            self.assertEqual(production.BAR2_VRAM, {0x7fff0d010: 0x55})
            self.assertEqual(writes, [])
            production.BAR0_WIN[0] = 0x7fff0e000
            production.register_write([None, None, 0x700000, 0x66])
            self.assertEqual(writes, [(production.BAR2_VA + 0xfa9000, 0x66),
                                      (production.BAR2_VA, 0x66)])
            policy = production.WRITE_POLICY_TEXT
            self.assertIn("0x7fff0e000-0x7fff0f000", policy)
            self.assertIn("0x700000-0x800000", policy)
        finally:
            production.BAR2_VRAM.clear()
            production.BAR2_VRAM.update(old_vram)
            production.BAR0_WIN[0] = old_window
            production.live = {}
            production.E = None

    def test_survey_one_setup_failure_after_emulator_setup_is_nonzero_and_preserved(self) -> None:
        import check_gpu_engine_live_binary as production
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "trace"
            source.write_bytes(b"R 20 30\n")
            fake_rm = SimpleNamespace(TRANSCRIPT=source, _first_reads={},
                                      _first_reads_identity=None, state={"diag": []})
            old_argv = sys.argv
            try:
                production.R = fake_rm
                with patch.object(production, "initialize_emulator"), \
                     patch.object(production, "resolve_survey_transcript", return_value=source), \
                     patch.object(production, "construct",
                                  side_effect=RuntimeError("attach register missing")), \
                     patch.object(production, "reset_transcript_caches"), \
                     patch.object(production, "R", fake_rm), \
                     patch.object(sys, "argv", ["check_gpu_engine_live_binary.py",
                                                 "SURVEY-ONE", "3827ff", "Load"]), \
                     redirect_stdout(io.StringIO()) as output:
                    result = production.main()
                record = json.loads(output.getvalue().removeprefix("SURVEY "))
                self.assertEqual(result, 1)
                self.assertEqual(record["worker_result_state"], "harness_error")
                self.assertEqual(record["stopped"], "attach register missing")
                self.assertTrue(record["incomplete"])
            finally:
                sys.argv = old_argv
                production.R = None

    def test_memfd_unavailable_is_a_stopped_worker_record(self) -> None:
        import check_gpu_engine_live_binary as production
        fake_rm = SimpleNamespace(TRANSCRIPT=Path("original"), _first_reads={},
                                  _first_reads_identity=None, state={"diag": []})
        try:
            with patch.object(production, "initialize_emulator"), \
                 patch.object(production, "R", fake_rm), \
                 patch.object(production, "resolve_survey_transcript", return_value=Path("trace")), \
                 patch.object(survey.os, "memfd_create", None), \
                 redirect_stdout(io.StringIO()) as output:
                result = production._survey_one_impl(0x3827ff, "Load")
            record = json.loads(output.getvalue().removeprefix("SURVEY "))
            self.assertEqual(result, 1)
            self.assertEqual(record["worker_result_state"], "harness_error")
            self.assertIn("memfd_create is required", record["stopped"])
        finally:
            production.R = None

    def test_production_worker_rejects_unsealed_inherited_descriptor(self) -> None:
        import check_gpu_engine_live_binary as production
        read_fd = os.memfd_create("nv-rs-unsealed-test", os.MFD_ALLOW_SEALING)
        old_argv = sys.argv
        old_fd = os.environ.get("NV_RS_SURVEY_SNAPSHOT_FD")
        try:
            os.environ["NV_RS_SURVEY_SNAPSHOT_FD"] = str(read_fd)
            with patch.object(sys, "argv", ["check_gpu_engine_live_binary.py",
                                             "SURVEY-ONE", "9aad0e", "Load"]), \
                 patch.object(production, "initialize_emulator"), \
                 patch.object(production, "R", SimpleNamespace(TRANSCRIPT=Path("unused"),
                                                                _first_reads={},
                                                                _first_reads_identity=None)), \
                 patch.object(production, "live", {}), \
                 redirect_stdout(io.StringIO()) as output:
                result = production.main()
            self.assertEqual(result, 1)
            self.assertIn("lacks write/grow/shrink seals", output.getvalue())
            self.assertIn('"worker_result_state": "harness_error"', output.getvalue())
        finally:
            sys.argv = old_argv
            if old_fd is None:
                os.environ.pop("NV_RS_SURVEY_SNAPSHOT_FD", None)
            else:
                os.environ["NV_RS_SURVEY_SNAPSHOT_FD"] = old_fd
            os.close(read_fd)
            production.R = None

    def test_shared_oracle_loader_ignores_survey_transcript_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "target/trace/b3-bar0.txt"
            sealed = root / "reports/original-mmiotrace-b3-first/b3-bar0.txt"
            sealed.parent.mkdir(parents=True)
            sealed.write_bytes(b"sealed")
            env = {"NV_RS_TRACE_TRANSCRIPT": "/tmp/not-the-oracle-transcript"}
            with patch.dict(os.environ, env):
                self.assertEqual(survey.resolve_repository_transcript(root), sealed)
            local.parent.mkdir(parents=True)
            local.write_bytes(b"local")
            with patch.dict(os.environ, env):
                selected = survey.resolve_repository_transcript(root)
            self.assertEqual(selected, local)
            self.assertNotEqual(selected, Path(env["NV_RS_TRACE_TRANSCRIPT"]))

    def test_repeated_transcript_load_uses_current_bytes(self) -> None:
        import check_gpu_engine_live_binary as production
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "transcript"
            source.write_text("R 20 30\n")
            fake_rm = SimpleNamespace(TRANSCRIPT=source, _first_reads={},
                                      _first_reads_identity=None)
            try:
                with patch.object(production, "R", fake_rm):
                    first = list(production.load_transcript())
                    source.write_text("W 21 31\n")
                    second = production.load_transcript()
                self.assertEqual(first, [(1, "R", 0x20, 0x30)])
                self.assertEqual(second, [(1, "W", 0x21, 0x31)])
            finally:
                production.reset_transcript_caches()

    def test_survey_check_memfd_unavailable_is_named_skip(self) -> None:
        import check_gpu_engine_live_binary as production
        old_argv = sys.argv
        fake_rm = SimpleNamespace(TRANSCRIPT=Path("source"), _first_reads={},
                                  _first_reads_identity=None)
        try:
            with patch.object(sys, "argv", ["check_gpu_engine_live_binary.py", "SURVEY",
                                             "--check"]), \
                 patch.object(production, "initialize_emulator"), \
                 patch.object(production, "R", fake_rm), \
                 patch.object(survey.os, "memfd_create", None), \
                 redirect_stdout(io.StringIO()) as output:
                result = production.main()
            self.assertEqual(result, 2)
            self.assertIn("SKIP (survey report not checked)", output.getvalue())
            self.assertIn("Linux memfd_create is required", output.getvalue())
        finally:
            sys.argv = old_argv
            production.R = None

    def test_survey_rejects_nonzero_and_missing_identity_worker_records(self) -> None:
        import check_gpu_engine_live_binary as production
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "trace"
            original_bytes = b"R 20 30\n"
            altered_bytes = b"W 20 40\n"
            source.write_bytes(original_bytes)
            child = next(item for item in production.SPINE["children"]
                         if item["name"] == "KernelMc")
            class_id = child["class_id"]
            table, state = 0x9000, 0x9100
            fake_rm = SimpleNamespace(TRANSCRIPT=source, _first_reads={},
                                      _first_reads_identity=None)
            fake_dispatch = SimpleNamespace(RECORDED=("Load",),
                                            construct=lambda: None)
            fake_world = {"stubs": [(table, "Load", 1)],
                          "engstates": {state: class_id << 8}}
            fake_engine = SimpleNamespace(q=lambda _address: table)

            digest = hashlib.sha256(original_bytes).hexdigest()
            for returncode, stdout, wanted_state in (
                (-11, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                      '"completed":true}\n', "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":false,"instances_dispatched":0,'
                    '"instances_expected":1,"target_callbacks":[],"statuses":[]}\n',
                    "missing_identity"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":1,'
                    '"instances_expected":1,"target_callbacks":[{"status":null}],'
                    '"statuses":[]}\n', "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":1,'
                    f'"instances_expected":1,"target_callbacks":[{{"status":"0"}}],'
                    f'"statuses":["0"],"transcript_sha256":7}}\n', "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":1,'
                    f'"instances_expected":1,"target_callbacks":[{{"status":"0"}}],'
                    f'"statuses":["0"],"transcript_sha256":"{digest}",'
                    '"incomplete":true,"worker_result_state":"harness_error"}\n',
                    "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":true,'
                    f'"instances_expected":1,"target_callbacks":[{{"status":"0"}}],'
                    f'"statuses":["0"],"transcript_sha256":"{digest}"}}\n',
                    "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":2,'
                    f'"instances_expected":2,"target_callbacks":[{{"status":"0"}},'
                    '{"status":"0"}],"statuses":["0"],'
                    f'"transcript_sha256":"{digest}","register_accesses":[]}}\n',
                    "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":true,"instances_dispatched":1,'
                    f'"instances_expected":1,"target_callbacks":[{{"status":"0"}}],'
                    f'"statuses":["0"],"transcript_sha256":"{digest}",'
                    '"register_accesses":[{"op":"R"}]}\n',
                    "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":false,"incomplete":true,"instances_dispatched":1,'
                    f'"instances_expected":1,"target_callbacks":[{{"status":null}}],'
                    '"statuses":[],"transcript_sha256":"wrong"}\n',
                    "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":false,"instances_dispatched":0,"instances_expected":1,'
                    '"target_callbacks":[],"statuses":[],"stopped":7,'
                    f'"transcript_sha256":"{digest}"}}\n', "harness_error"),
                (0, f'SURVEY {{"class_id":"{class_id:x}","slot":"Load",'
                    '"completed":false,"instances_dispatched":0,"instances_expected":1,'
                    '"target_callbacks":[],"statuses":[],"stopped_in":[1],'
                    f'"transcript_sha256":"{digest}"}}\n', "harness_error"),
            ):
                source.write_bytes(original_bytes)
                captured = {}
                process_result = SimpleNamespace(returncode=returncode, stdout=stdout,
                                                  stderr="worker diagnostic")
                def replace_source_during_worker(*_args, **_kwargs):
                    source.write_bytes(altered_bytes)
                    return process_result
                with patch.object(production, "initialize_emulator"), \
                     patch.object(production, "resolve_survey_transcript", return_value=source), \
                     patch.object(production, "R", fake_rm), \
                     patch.object(production, "D", fake_dispatch), \
                     patch.object(production, "E", fake_engine), \
                     patch.object(production, "world", fake_world), \
                     patch.object(subprocess, "run",
                                  side_effect=replace_source_during_worker), \
                     patch.object(production, "write_or_check_json",
                                  side_effect=lambda _path, report, **_kwargs:
                                  captured.update(report=report)):
                    with redirect_stdout(io.StringIO()):
                        result = production.survey()
                row = captured["report"]["callbacks"][0]
                self.assertIn("Write effects: " + production.WRITE_POLICY_TEXT,
                              captured["report"]["method"])
                self.assertNotIn("update emulated BAR2 state and memory",
                                 captured["report"]["method"])
                self.assertEqual(result, 1)
                self.assertEqual(row["worker_result_state"], wanted_state, row)
                self.assertFalse(row["completed"])
                if wanted_state == "harness_error" and '"transcript_sha256":"wrong"' in stdout:
                    self.assertIn("transcript identity differs", row["stopped"])
                if '"register_accesses":[{"op":"R"}]' in stdout:
                    self.assertIn("register_accesses[0] has invalid op/offset/value",
                                  row["stopped"])
                expected_digest = hashlib.sha256(original_bytes).hexdigest()
                self.assertEqual(captured["report"]["selected_transcript_sha256"],
                                 expected_digest)
                if wanted_state == "missing_identity":
                    self.assertEqual(captured["report"]["worker_result_totals"][
                        "missing_identity"], 1)
    def test_import_does_not_load_segment_map_for_other_modes(self) -> None:
        code = """
from pathlib import Path
read_text = Path.read_text
def guarded(self, *args, **kwargs):
    if self.name == 'original-trace-b3-segment-map.json':
        raise AssertionError('segment map read during import')
    return read_text(self, *args, **kwargs)
Path.read_text = guarded
import check_gpu_engine_live_binary
import sys
assert 'unicorn' not in sys.modules
assert 'capstone' not in sys.modules
assert check_gpu_engine_live_binary.E is None
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "tools")
        environment["NV_KERNEL_O_BINARY"] = "/nonexistent/stock-object"
        for name in ("NV_RS_RM_OBJECT", "NV_RS_KERNEL_SRC", "NV_RS_ANALYSIS_ROOT"):
            environment.pop(name, None)
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stop_fields_are_used_for_returned_worker_paths(self) -> None:
        result = survey.survey_stop_fields(
            {}, [{"status": "1a"}], None,
            {"slot": "PreInitLocked", "body": 10}, "Load", 9)
        self.assertFalse(result["completed"])
        self.assertEqual(result["instances_dispatched"], 1)
        self.assertEqual(result["instances_expected"], 9)
        self.assertIn("1 of 9 expected instances", result["stopped"])
        result = survey.survey_stop_fields(
            {}, [{"status": "0"}], None, None, "Load", 1)
        self.assertTrue(result["completed"])
        result = survey.survey_stop_fields(
            {}, [], None, {"slot": "PreInitLocked", "body": 10}, "Load", 1)
        self.assertEqual(result["last_callback"], {"slot": "PreInitLocked", "body": 10})
        self.assertNotIn("stopped_in", result)
        stopped = survey.survey_stop_fields(
            {"stopped_in": "Load"}, [], None, {"slot": "Load", "body": 11}, "Load", 1)
        self.assertEqual(stopped["stopped_in"], "Load")

    def test_prior_emulation_error_is_not_replaced_by_not_dispatched_text(self) -> None:
        row = {"stopped": "missing register 0x1234"}
        survey.survey_stop_fields(row, [], None, None, "Load", 1)
        self.assertEqual(row["stopped"], "missing register 0x1234")
        contextual = {"stopped": "missing register 0x1234"}
        survey.survey_stop_fields(
            contextual, [], None, {"slot": "PreInitLocked", "body": 10}, "Load", 1)
        self.assertEqual(contextual["stopped"], "missing register 0x1234")
        self.assertEqual(contextual["last_callback"],
                         {"slot": "PreInitLocked", "body": 10})

    def test_timeout_worker_record_has_unknown_context(self) -> None:
        row = survey.incomplete_worker_result(0x123456, "Load", "timeout", "timeout")
        self.assertFalse(row["completed"])
        self.assertIsNone(row["earlier_callbacks_context"])
        self.assertFalse(row["transcript_identity_verified"])
        self.assertEqual(row["context_state"], "not_returned")
        self.assertIsNone(row["target_attempted"])
        self.assertIsNone(row["target_dispatched"])

    def test_not_dispatched_callback_is_not_reported_as_stopped_in(self) -> None:
        result = survey.target_not_dispatched_fields(
            {}, {"slot": "PreInitLocked", "body": 37356}, "Load")
        self.assertNotIn("stopped_in", result)
        self.assertEqual(result["last_callback"], {"slot": "PreInitLocked", "body": 37356})

    def test_worker_transcript_snapshot_survives_selected_path_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b3-bar0.txt"
            original = b"R 1373a0 0xa\n"
            path.write_bytes(original)
            snapshot, fd, digest = survey.transcript_snapshot(path)
            try:
                path.write_bytes(b"W 1373a0 0xb\n")
                self.assertEqual(digest, hashlib.sha256(original).hexdigest())
                self.assertEqual(Path(f"/proc/self/fd/{fd}").read_bytes(), original)
                with self.assertRaises(OSError):
                    with open(f"/proc/self/fd/{fd}", "r+b") as writable:
                        writable.write(b"W")
                self.assertEqual(survey.digest_fd(fd), digest)
            finally:
                snapshot.close()

    def test_empty_transcript_override_uses_same_default_as_unset(self) -> None:
        default = survey.resolve_survey_transcript(ROOT, {})
        empty = survey.resolve_survey_transcript(ROOT, {"NV_RS_TRACE_TRANSCRIPT": ""})
        self.assertEqual(empty, default)

    def test_read_policy_rules_match_register_selection_behavior(self) -> None:
        history = [(2, 10), (8, 11)]
        prior = survey.transcript_register_value(history, 0x20, 5)
        first = survey.transcript_register_value([(10, 6), (14, 7)], 0x20, 1)
        self.assertEqual((prior[0], prior[2]), (10, "last-before-pass"))
        self.assertEqual((first[0], first[2]), (6, "first-in-transcript"))
        self.assertIn("last-before-pass", survey.READ_PROVENANCE_RULES)
        bar2 = survey.register_read_value(0x700004, [], 0, {}, 0x2000,
                                         {0x2004: 0xabcdef})
        fixture = survey.register_read_value(0x1234, [], 0,
                                            {0x1234: ("fixture", 0x55)}, 0, {})
        missing = survey.register_read_value(0x1234, [], 0, {}, 0, {})
        self.assertEqual(bar2[2], "emulator-derived")
        self.assertEqual(fixture[2], "constant")
        self.assertIsNone(missing)
        import check_gpu_engine_live_binary as production
        for rule in survey.READ_PROVENANCE_RULES:
            self.assertIn(rule, production.READ_POLICY_TEXT)
        report = json.loads((ROOT / "reports/gv100-engine-callback-survey.json").read_text())
        for rule in survey.READ_PROVENANCE_RULES.values():
            self.assertIn(rule, report["method"])
        self.assertIn("preceding slots in the Load pass", report["method"])
        self.assertIn("not an assertion that each callback is a prerequisite",
                      report["method"])

    def test_partial_instance_dispatch_stays_incomplete(self) -> None:
        result = survey.survey_stop_fields(
            {}, [{"status": "0"}], None, None, "Load", expected_instances=2)
        self.assertFalse(result["completed"])
        self.assertEqual(result["instances_dispatched"], 1)
        self.assertEqual(result["instances_expected"], 2)

    def test_production_entry_emits_transcript_record_for_live_callback(self) -> None:
        import check_gpu_engine_live_binary as production
        callback = (production.OBJMC, "InitLocked")
        body = production.LIVE[callback]
        engstate = 0x9000
        entered_windows = []

        def one_live_callback(_name, _callbacks):
            dispatch = SimpleNamespace(
                class_body=lambda _state, target: (target,),
                number=lambda _symbol: body,
                symbol=lambda _target: "test-body")
            engine = SimpleNamespace(nested=lambda _target, _args, after: after(0))
            production.D, production.R, production.E = dispatch, SimpleNamespace(), engine
            production.ARGS = ()
            production.world = {"engstates": {engstate: callback[0] << 8}, "locked": True}
            production.world["events"] = []
            production.live.clear()
            production.live.update(
                stubs=[(0x1000, callback[1], body)], selected=production.LIVE,
                lines=[], active=None, callee=None, snapshot={},
                registers=SimpleNamespace(enter=lambda window, _floor:
                                          entered_windows.append(window)),
                production_walk=True,
                **{"pass": "_nv031215rm"})
            production.live_hook(SimpleNamespace(reg_read=lambda _reg: engstate),
                                 production.LIVE_STUBS, 1, None)
            return production.live["lines"]

        try:
            with patch.object(production, "initialize_emulator"), \
                 patch.object(production, "case", side_effect=one_live_callback), \
                 patch.object(production, "body_delta"), \
                 patch.object(production, "snapshot", return_value={}), \
                 patch.object(production, "compare_with_transcript",
                              return_value="transcript 48161-48181 equal"), \
                 patch.object(production, "write_or_check_text"), \
                 patch.object(sys, "argv", ["check_gpu_engine_live_binary.py"]), \
                 redirect_stdout(io.StringIO()) as output:
                production.main()
            report = json.loads(output.getvalue())
            self.assertEqual(report["live_callbacks"], 1)
            # `case()` calls this same production live_hook path; its enter() argument
            # must carry the master callback window into read selection.
            lines, windows = production.live["lines"], entered_windows
            self.assertIn("transcript 48161-48181 equal", lines)
            self.assertEqual(windows, [(48161, 48181)])
        finally:
            production.D = production.R = production.E = production.world = None

    def test_production_entry_uses_master_window_fallback_for_untraced_callback_read(self) -> None:
        import check_gpu_engine_live_binary as production
        offset = 0x10a0a4
        callback = (production.OBJMC, "InitLocked")
        records = [(40000, "R", offset, 0x11), (48000, "R", offset, 0x22)]
        selected = []

        def production_walk(_name, _callbacks):
            registers = production.Registers()
            registers.lines = records
            registers.reads = {offset: [(line, value) for line, kind, address, value in records
                                        if kind == "R" and address == offset]}
            registers.enter(production.WINDOWS.get(callback),
                            production.PASS_START["_nv031215rm"])
            selected.append(registers.read(offset)[0])
            return ["case first-open-live"]

        try:
            with patch.object(production, "initialize_emulator"), \
                 patch.object(production, "load_transcript", return_value=records), \
                 patch.object(production, "case", side_effect=production_walk), \
                 patch.object(production, "write_or_check_text"), \
                 patch.object(sys, "argv", ["check_gpu_engine_live_binary.py"]), \
                 redirect_stdout(io.StringIO()):
                self.assertIsNone(production.main())
            # No 0x10a0a4 sample belongs to this callback's window; master reuses the
            # last earlier transcript value, rather than the earlier pass-floor value.
            self.assertEqual(selected, [0x22])
        finally:
            production.D = production.R = production.E = production.world = None


if __name__ == "__main__":
    unittest.main()
