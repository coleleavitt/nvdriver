"""Offline regression tests for --check mode in RMAPI and UVM binary oracle checkers."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    "tools/check_rmapi_binary.py",
    "tools/check_rmapi_channel_binary.py",
    "tools/check_rmapi_memory_binary.py",
    "tools/check_uvm_gpu_ops_binary.py",
    "tools/check_uvm_gpu_ops2_binary.py",
)


def _extract_functions(rel: str, names: tuple[str, ...], extra_globals: dict) -> dict:
    path = ROOT / rel
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if len(wanted) != len(names):
        raise AssertionError(f"Expected {names} in {rel}, found {[n.name for n in wanted]}")
    mod_ast = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns = dict(extra_globals)
    exec(compile(mod_ast, str(path), "exec"), ns)
    return ns


class TestRmapiAndUvmBinaryCheckMode(unittest.TestCase):
    def test_entire_scripts_have_no_asserts_and_only_mkdir_in_write_branch(self):
        for rel in SCRIPTS:
            path = ROOT / rel
            tree = ast.parse(path.read_text(), filename=str(path))
            all_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(
                all_asserts,
                [],
                f"-O-elidable asserts found in {rel}: {all_asserts}",
            )
            main_fn = next(
                (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"),
                None,
            )
            self.assertIsNotNone(main_fn, f"Missing main() in {rel}")
            for stmt in main_fn.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    func = stmt.value.func
                    if isinstance(func, ast.Attribute) and func.attr == "mkdir":
                        self.fail(f"Unconditional mkdir() in main() of {rel} line {stmt.lineno}")

    def test_verify_or_write_oracle_enforces_check_under_O_without_side_effects(self):
        ns = _extract_functions("tools/check_rmapi_binary.py", ("_verify_or_write_oracle",), {})
        fn = ns["_verify_or_write_oracle"]
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nested" / "oracle.txt"
            with self.assertRaises(SystemExit):
                fn(target, "hello\n", True, "oracle")
            self.assertFalse(target.parent.exists())

            fn(target, "hello\n", False, "oracle")
            self.assertEqual(target.read_text(), "hello\n")

            fn(target, "hello\n", True, "oracle")

            with self.assertRaises(SystemExit):
                fn(target, "drifted\n", True, "oracle")
            self.assertEqual(target.read_text(), "hello\n")

    def test_all_five_main_entrypoints_check_write_and_only_branches(self):
        fake_case = types.SimpleNamespace(lines=["A 1 2", "F 1 2"], cases=1, calls=2)

        def run_main(rel: str, argv: list[str], tmp_root: Path, variant: str = "v1") -> list[Path]:
            out_dir = tmp_root / "out"
            case_v = types.SimpleNamespace(lines=[f"A {variant}"], cases=1, calls=1)
            fake_sys = types.SimpleNamespace(argv=[rel, *argv], stdout=io.StringIO())
            common = {
                "sys": fake_sys,
                "json": json,
                "hashlib": hashlib,
                "ROOT": tmp_root,
                "OUT": out_dir,
                "DIGEST": "0" * 64,
            }
            if rel == "tools/check_rmapi_binary.py":
                extra = {
                    **common,
                    "initialize_emulator": lambda: None,
                    "dispatcher_table": lambda: [f"D {variant}"],
                    "client_sequences": lambda: [case_v],
                    "gpu_sequences": lambda: [case_v],
                }
                ns = _extract_functions(rel, ("_verify_or_write_oracle", "main"), extra)
                targets = [out_dir / "original-rmapi.txt", out_dir / "original-rmapi-gpu.txt"]
            elif rel == "tools/check_rmapi_channel_binary.py":
                target = out_dir / "original-rmapi-channel.txt"
                extra = {
                    **common,
                    "TARGET": target,
                    "sequences": lambda: [case_v],
                    "summary": lambda lines: lines,
                }
                ns = _extract_functions(rel, ("main",), extra)
                targets = [target]
            elif rel == "tools/check_rmapi_memory_binary.py":
                extra = {
                    **common,
                    "sequences": lambda: ([case_v], {"compared": 1, "differences": 0}),
                }
                ns = _extract_functions(rel, ("main",), extra)
                targets = [out_dir / "original-rmapi-memory.txt"]
            elif rel == "tools/check_uvm_gpu_ops_binary.py":
                extra = {
                    **common,
                    "install_recording": lambda: {"recording": False},
                    "thunk_table": lambda: [f"thunk {variant}"],
                    "deep_session_cases": lambda: [f"case {variant}"],
                    "class_table": lambda _w: [f"class {variant}"],
                    "session_cases": lambda: [f"call {variant}"],
                    "gpu_info_cases": lambda: [],
                }
                ns = _extract_functions(rel, ("main",), extra)
                targets = [out_dir / "original-gpu-ops.txt"]
            else:
                class FakeWorld:
                    def __init__(self, _name):
                        pass

                    def snapshot(self):
                        pass

                extra = {
                    **common,
                    "install": lambda: None,
                    "World": FakeWorld,
                    "device_cases": lambda _w: case_v,
                    "address_space_cases": lambda _w: fake_case,
                    "memory_cases": lambda _w: fake_case,
                    "channel_cases": lambda _w: fake_case,
                }
                ns = _extract_functions(rel, ("main",), extra)
                targets = [out_dir / "original-gpu-ops2.txt"]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ns["main"]()
            return targets

        for rel in SCRIPTS:
            with self.subTest(script=rel), tempfile.TemporaryDirectory() as td:
                tmp_root = Path(td)
                # 1. --check on missing oracle fails without creating OUT.
                with self.assertRaises(SystemExit):
                    run_main(rel, ["--check"], tmp_root, "v1")
                self.assertFalse((tmp_root / "out").exists(), f"{rel} --check created OUT")

                # 2. Normal mode writes oracle(s).
                targets = run_main(rel, [], tmp_root, "v1")
                saved = {t: t.read_text() for t in targets}
                self.assertTrue(all(t.is_file() for t in targets))

                # 3. --check passes on matching oracle(s).
                run_main(rel, ["--check"], tmp_root, "v1")

                # 4. --check detects drift and leaves files untouched.
                with self.assertRaises(SystemExit):
                    run_main(rel, ["--check"], tmp_root, "v2")
                for t, content in saved.items():
                    self.assertEqual(t.read_text(), content, f"{rel} --check modified {t}")

                # 5. --only mode on channel/memory scripts never overwrites existing oracle.
                if rel in (
                    "tools/check_rmapi_channel_binary.py",
                    "tools/check_rmapi_memory_binary.py",
                ):
                    run_main(rel, ["--only", "video_rules"], tmp_root, "v2")
                    for t, content in saved.items():
                        self.assertEqual(t.read_text(), content, f"{rel} --only overwrote {t}")


if __name__ == "__main__":
    unittest.main()
