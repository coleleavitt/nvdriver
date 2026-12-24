#!/usr/bin/env python3
"""Offline unit tests for benchmark, parity, arch-gate, and register-sampling tools."""
from __future__ import annotations

import ast
import importlib.util
import io
import json
from contextlib import redirect_stdout
import os
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    with mock.patch.object(sys, "path", [str(path.parent), *sys.path]):
        spec.loader.exec_module(mod)
    return mod


class TestArchGate(unittest.TestCase):
    def setUp(self):
        self.mod = _load_tool("arch_gate")

    def test_valid_gv100_and_blackwell_decode(self):
        res = self.mod.from_inventory({"000a00": "140100a1"}, expect_arch=0x14, forbid_impl=0xb)
        self.assertTrue(res["passed"])
        self.assertEqual(res["family"], "Volta")

    def test_rejects_bus_error_and_malformed_values(self):
        for bad in ("ffffffff", "00000000", "badf1234", "not-hex", "100000000"):
            res = self.mod.from_inventory({"000a00": bad})
            self.assertFalse(res["passed"], f"expected failure for {bad!r}")
            self.assertIn("reason", res)
        res = self.mod.from_inventory({"000a00": 123})
        self.assertFalse(res["passed"])

    def test_cli_can_require_one_implementation_within_a_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "inventory.json"
            # The A4500 field report records this GA102 word.
            report.write_text(json.dumps({"inventory": {"000a00": "172a1000"}}))
            for expected, rc in (("0x2", 0), ("0x4", 1), ("0", 1)):
                with self.subTest(expected=expected):
                    command = [sys.executable, REPO / "tools/arch_gate.py", report,
                               "--expect-arch", "0x17", "--expect-impl", expected]
                    result = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(result.returncode, rc, result.stderr)
                    verdict = json.loads(result.stdout)
                    self.assertEqual(verdict["passed"], rc == 0)
                    self.assertEqual(verdict["implementation"], 2)

    def test_cli_handles_missing_and_corrupt_report(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/arch_gate.py"), "/nonexistent/report.json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1)
        data = json.loads(proc.stdout)
        self.assertFalse(data["passed"])

    def test_boot42_kepler_arch_decodes_to_kepler(self):
        # PMC_BOOT_42 = 0x10800000: the GK208 word the 470 dispatcher
        # `_nv026030rm` selects chip-table row 22 for.
        res = self.mod.from_inventory({"000a00": "10800000"}, expect_arch=0x10)
        self.assertTrue(res["passed"])
        self.assertEqual(res["family"], "Kepler")
        self.assertEqual(res["implementation"], 8)

    def test_boot0_kepler_chipset_identifies_gk208(self):
        # This host's card: nouveau logs `NVIDIA GK208 (108120a1)`; register word
        # `000000` is PMC_BOOT_0 = 0x108120a1, whose bits 20-28 are chipset 0x108.
        res = self.mod.from_boot0_inventory({"000000": "108120a1"}, expect_chip=0x108)
        self.assertTrue(res["passed"])
        self.assertEqual(res["family"], "Kepler")
        self.assertEqual(res["chipset"], "GK208")
        self.assertEqual(res["chip"], 0x108)
        self.assertEqual(res["revision"], 0xa1)

    def test_boot0_chipset_gate_rejects_other_chips_and_bad_words(self):
        self.assertFalse(self.mod.from_boot0_inventory({"000000": "117120a1"}, 0x108)["passed"])
        self.assertFalse(self.mod.from_boot0_inventory({"000000": "badf1234"}, 0x1ad)["passed"])
        for bad in ({}, {"000000": "zzzz"}, {"000000": "00000000"}, {"000000": 123}):
            self.assertFalse(self.mod.from_boot0_inventory(bad, 0x108)["passed"])

    def test_boot0_cli_gates_a_gk208_report(self):
        with tempfile.TemporaryDirectory() as td:
            report = Path(td) / "hardware-first-open-gk208.json"
            report.write_text(json.dumps({"inventory": {"000000": "108120a1"}}))
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/arch_gate.py"), str(report),
                 "--expect-boot0-chip", "0x108"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertEqual(json.loads(proc.stdout)["chipset"], "GK208")
            for flag in ("--expect-arch", "--expect-impl", "--forbid-impl"):
                proc = subprocess.run(
                    [sys.executable, str(REPO / "tools/arch_gate.py"), str(report),
                     "--expect-boot0-chip", "0x108", flag, "0"],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 2, flag)


class TestLlamaAndPerfBench(unittest.TestCase):
    def perf_tool(self):
        torch = mock.MagicMock()
        torch.__version__ = "fixture"
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_name.return_value = "fixture"
        with mock.patch.dict(sys.modules, {"torch": torch}):
            return _load_tool("perf_bench"), torch

    def test_perf_bench_reports_failures_as_json(self):
        mod, torch = self.perf_tool()
        with (
            mock.patch.object(mod, "bench_pcie_and_d2d", return_value={"copy": 12}) as copy,
            mock.patch.object(mod, "bench_pytorch", return_value={}) as pytorch,
            mock.patch.object(mod, "bench_llama_cpp", return_value={}) as llama,
        ):
            for stage, error in (
                (torch.cuda.synchronize, RuntimeError("context failed")),
                (copy, RuntimeError("transfer failed")),
                (pytorch, RuntimeError("allocation failed")),
                (llama, FileNotFoundError("missing model")),
                (llama, subprocess.TimeoutExpired("llama-bench", 120)),
            ):
                with self.subTest(error=error), redirect_stdout(io.StringIO()) as output:
                    stage.side_effect = error
                    try:
                        self.assertEqual(mod.main([]), 1)
                    finally:
                        stage.side_effect = None
                    report = json.loads(output.getvalue())
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["error"], str(error))
                    self.assertEqual("copy" in report, stage is pytorch or stage is llama)

    def test_perf_bench_requests_evidence_and_queued_copies_together(self):
        mod, _ = self.perf_tool()
        with (
            mock.patch.object(mod, "bench_pcie_and_d2d", return_value={}) as copy,
            mock.patch.object(mod, "bench_pytorch", return_value={}),
            mock.patch.object(mod, "bench_llama_cpp", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(mod.main(["--queued-transfers", "--transfer-evidence"]), 0)
            copy.assert_called_once_with(include_queued=True, include_evidence=True)

    def test_perf_bench_rejects_unusable_cuda_event_times(self):
        mod, torch = self.perf_tool()
        with mock.patch.dict(sys.modules, {"torch": torch}):
            with (
                mock.patch.object(mod, "bench_pcie_and_d2d", return_value={}),
                mock.patch.object(mod, "bench_llama_cpp", return_value={}),
            ):
                for elapsed_ms in (0.0, -1.0, float("nan"), float("inf"), 25.0):
                    with self.subTest(elapsed_ms=elapsed_ms), redirect_stdout(io.StringIO()) as output:
                        torch.cuda.Event.return_value.elapsed_time.return_value = elapsed_ms
                        valid = elapsed_ms == 25.0
                        self.assertEqual(mod.main([]), 0 if valid else 1)
                        report = json.loads(output.getvalue())
                        self.assertEqual(report["passed"], valid)
                        if valid:
                            self.assertEqual(report["stream_triad_gbps"], 1610.61)
                        else:
                            self.assertIn("CUDA event", report["error"])
                            self.assertNotIn("stream_triad_gbps", report)

    def test_perf_bench_skips_missing_llama_cleanly(self):
        mod = _load_tool("perf_bench")
        with tempfile.TemporaryDirectory() as td:
            env = {
                "LLAMA_BENCH": str(Path(td) / "missing-bench"),
                "LLAMA_MODEL": str(Path(td) / "missing-model.gguf"),
                "LLAMA_REQUIRED": "",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                out = mod.bench_llama_cpp()
                self.assertIn("llama_skipped", out)

    def test_perf_bench_requires_both_requested_llama_workloads(self):
        mod = _load_tool("perf_bench")
        prompt = {"n_prompt": 512, "n_gen": 0, "avg_ts": 123.456}
        generation = {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.678}
        short_prompt = dict(prompt, n_prompt=64, avg_ts=99)
        short_generation = dict(generation, n_gen=16, avg_ts=88)
        asset = Path(__file__)
        with mock.patch.object(mod, "resolve_llama_paths", return_value=(asset, asset, "")), \
             mock.patch.object(mod.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stderr = ("load_tensors: offloaded 31/31 layers to GPU\n"
                                       "load_tensors: CUDA0 model buffer size = 1856.50 MiB\n")
            run.return_value.stdout = json.dumps([generation, prompt, short_prompt, short_generation])
            self.assertEqual(mod.bench_llama_cpp(), {"llama_pp512_tps": 123.46, "llama_tg128_tps": 45.68})
            for rows in ([], [prompt], [generation], [short_prompt, short_generation]):
                with self.subTest(rows=rows):
                    run.return_value.stdout = json.dumps(rows)
                    with self.assertRaisesRegex(RuntimeError, "missing"):
                        mod.bench_llama_cpp()

    def test_perf_bench_rejects_cpu_llama_throughput(self):
        mod = _load_tool("perf_bench")
        rows = [{"n_prompt": 512, "n_gen": 0, "avg_ts": 123.4},
                {"n_prompt": 0, "n_gen": 128, "avg_ts": 45.6}]
        asset = Path(__file__)
        with mock.patch.object(mod, "resolve_llama_paths", return_value=(asset, asset, "")), \
             mock.patch.object(mod.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(rows)
            for log in ("", "load_tensors: CPU_Mapped model buffer size = 1.12 MiB",
                        "load_tensors: offloaded 31/31 layers to GPU\n"
                        "load_tensors: Vulkan0 model buffer size = 1856.50 MiB"):
                with self.subTest(log=log):
                    run.return_value.stderr = log
                    with self.assertRaisesRegex(RuntimeError, "CUDA.*offload"):
                        mod.bench_llama_cpp()
            self.assertIn("--verbose", run.call_args.args[0])

    def test_perf_bench_resolves_relative_override_paths(self):
        mod = _load_tool("perf_bench")
        with mock.patch.dict(
            os.environ,
            {"LLAMA_BENCH": "./llama-bench", "LLAMA_MODEL": "./model.gguf"},
            clear=False,
        ):
            bin_path, model_path, _ = mod.resolve_llama_paths()
            self.assertTrue(bin_path.is_absolute())
            self.assertTrue(model_path.is_absolute())
            self.assertEqual(bin_path, Path("./llama-bench").resolve())
            self.assertEqual(model_path, Path("./model.gguf").resolve())

    def test_llama_parity_requires_cuda_model_offload(self):
        mod = _load_tool("llama_cpp_parity")
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "llama-completion"
            model = Path(td) / "model.gguf"
            binary.touch()
            model.touch()
            cuda = "load_tensors:        CUDA2 model buffer size =   68.25 MiB"
            offload = "load_tensors: offloaded 25/25 layers to GPU"
            verbose = "\n".join(f"load_tensors: layer {i} assigned to device CUDA2" for i in range(25))
            empty = "load_tensors: CUDA0 model buffer size = 0.00 MiB"
            for log, expected in (
                ("ggml_cuda_init: found 0 CUDA devices", False),
                ("load_tensors: offloaded 0/25 layers to GPU\n" + cuda, False),
                (offload + "\nload_tensors: CUDA_Host model buffer size = 68.25 MiB", False),
                (offload + "\nload_tensors: CUDA2 model buffer size = 0.00 MiB", False),
                ("\n".join((verbose, empty, offload, cuda)), True),
                (offload + "\n" + cuda, True),
            ):
                with self.subTest(log=log):
                    def complete(cmd, *, loader_log=log, **kwargs):
                        # Recent builds suppress loader diagnostics by default.
                        stderr = loader_log if "--verbose" in cmd else "common_perf_print: graphs reused = 62"
                        return subprocess.CompletedProcess(cmd, 0, "A complete deterministic answer.", stderr)

                    with (mock.patch.dict(os.environ, {}, clear=True),
                          mock.patch.object(mod, "resolve_llama_paths", return_value=(binary, model, "")),
                          mock.patch.object(mod.subprocess, "run", side_effect=complete),
                          mock.patch("builtins.print") as output):
                        rc = mod.main()
                    self.assertEqual(rc, 0 if expected else 1)
                    payload = json.loads(output.call_args.args[0])
                    self.assertIs(payload["passed"], expected)
                    self.assertLessEqual(len(payload["cuda_devices"]), 10)
                    if expected:
                        self.assertIn(offload, payload["cuda_devices"])
                        self.assertIn(cuda, payload["cuda_devices"])

    def test_llama_parity_requires_selected_vulkan_device_offload(self):
        mod = _load_tool("llama_cpp_parity")
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "llama-completion"
            model = Path(td) / "model.gguf"
            binary.touch()
            model.touch()
            for layers, buffer_device, size, expected in (
                (25, "Vulkan1", 68.25, True),
                (25, "Vulkan0", 68.25, False),
                (25, "Vulkan_Host", 68.25, False),
                (25, "CUDA1", 68.25, False),
                (25, "Vulkan1", 0.0, False),
                (0, "Vulkan1", 68.25, False),
            ):
                with self.subTest(layers=layers, buffer_device=buffer_device, size=size):
                    log = (f"load_tensors: offloaded {layers}/25 layers to GPU\n"
                           f"load_tensors: {buffer_device} model buffer size = {size} MiB")
                    result = subprocess.CompletedProcess([], 0, "A complete deterministic answer.", log)
                    with (mock.patch.dict(os.environ, {"LLAMA_VULKAN_DEVICE": "Vulkan1"}),
                          mock.patch.object(mod, "resolve_llama_paths", return_value=(binary, model, "")),
                          mock.patch.object(mod.subprocess, "run", return_value=result) as run,
                          mock.patch("builtins.print") as output):
                        rc = mod.main()
                    self.assertEqual(run.call_args.args[0][-2:], ["--device", "Vulkan1"])
                    self.assertEqual(run.call_args.args[0].count("--verbose"), 1)
                    self.assertEqual(rc, 0 if expected else 1)
                    payload = json.loads(output.call_args.args[0])
                    self.assertIs(payload["passed"], expected)
                    self.assertEqual(payload["vulkan_device"], "Vulkan1")

    def test_llama_parity_rejects_invalid_vulkan_device(self):
        mod = _load_tool("llama_cpp_parity")
        with (mock.patch.dict(os.environ, {"LLAMA_VULKAN_DEVICE": "CPU"}),
              mock.patch.object(mod.subprocess, "run") as run,
              mock.patch("builtins.print") as output):
            self.assertEqual(mod.main(), 1)
        run.assert_not_called()
        self.assertIn("LLAMA_VULKAN_DEVICE", json.loads(output.call_args.args[0])["error"])

    def test_llama_parity_emits_json_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env.pop("LLAMA_VULKAN_DEVICE", None)
            env["LLAMA_COMPLETION"] = str(Path(td) / "missing-completion")
            env["LLAMA_MODEL"] = str(Path(td) / "missing-model.gguf")
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools/llama_cpp_parity.py")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            payload = json.loads(proc.stdout)
            self.assertFalse(payload["passed"])
            self.assertIn("not found", payload["error"])

    def test_sample_gpu_registers_validates_args(self):
        mod = _load_tool("sample_gpu_registers")
        with self.assertRaises(SystemExit):
            mod.parse_args(["--pci", "0000:01:00.0", "--seconds", "0"])
        with self.assertRaises(SystemExit):
            mod.parse_args(["--pci", "0000:01:00.0", "--distinct", "0"])
        args = mod.parse_args(["--pci", "0000:01:00.0", "--seconds", "1.5", "--distinct", "4"])
        self.assertEqual(args.distinct, 4)

    def test_syntax_clean_across_all_five_tools(self):
        for rel in (
            "tools/perf_bench.py",
            "tools/llama_cpp_parity.py",
            "tools/pytorch_nccl_cudnn_parity.py",
            "tools/arch_gate.py",
            "tools/sample_gpu_registers.py",
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(REPO / rel)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"py_compile failed for {rel}: {proc.stderr}")

    @staticmethod
    def _find_deleted_closure_vars(src: str, filename: str = "<fixture>") -> list[tuple[str, list[str]]]:
        tree = ast.parse(src, filename=filename)
        table = symtable.symtable(src, filename, "exec")

        def _index_fn_scopes(st):
            scopes = {}
            for ch in st.get_children():
                if isinstance(ch, symtable.Function):
                    key = (ch.get_name(), ch.get_lineno())
                    scopes.setdefault(key, []).append(ch)
                for k, v in _index_fn_scopes(ch).items():
                    scopes.setdefault(k, []).extend(v)
            return scopes

        def _child_free_vars(st):
            frees = set()
            for ch in st.get_children():
                if isinstance(ch, symtable.Function):
                    frees.update(ch.get_frees())
                elif ch.get_type() == "class":
                    frees.update(_child_free_vars(ch))
            return frees

        def _del_target_names(target):
            if isinstance(target, ast.Name):
                return {target.id}
            if isinstance(target, (ast.Tuple, ast.List)):
                names = set()
                for elt in target.elts:
                    names.update(_del_target_names(elt))
                return names
            return set()

        def _collect_direct_dels(stmts):
            dels = set()
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(s, ast.Delete):
                    for t in s.targets:
                        dels.update(_del_target_names(t))
                for ch in ast.iter_child_nodes(s):
                    if not isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        dels.update(_collect_direct_dels([ch]))
            return dels

        fn_scopes = _index_fn_scopes(table)
        deleted_free = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            direct_dels = _collect_direct_dels(node.body)
            if not direct_dels:
                continue
            matches = fn_scopes.get((node.name, node.lineno), [])
            if len(matches) != 1:
                raise AssertionError(
                    f"expected unique symtable scope for {node.name} at line {node.lineno}, got {len(matches)}"
                )
            bad = sorted(direct_dels & _child_free_vars(matches[0]))
            if bad:
                deleted_free.append((node.name, bad))
        return sorted(deleted_free)

    def test_no_undefined_or_deleted_closure_vars_in_perf_bench_and_hbm_gate(self):
        import builtins

        builtin_names = set(dir(builtins)) | {
            "__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__",
        }
        for rel in ("tools/perf_bench.py", "tools/hbm_gate.py"):
            path = REPO / rel
            src = path.read_text(encoding="utf-8")
            table = symtable.symtable(src, str(path), "exec")
            mod_bound = {
                s.get_name()
                for s in table.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_namespace()
            }

            undef = []

            def walk_sym(st, enc):
                loc = set(enc)
                for s in st.get_symbols():
                    if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_namespace():
                        loc.add(s.get_name())
                for s in st.get_symbols():
                    if s.is_referenced() and s.get_name() not in loc and s.get_name() not in builtin_names:
                        undef.append((st.get_name(), s.get_name()))
                for ch in st.get_children():
                    walk_sym(ch, loc if st.get_type() != "class" else enc)

            walk_sym(table, mod_bound)
            self.assertEqual(undef, [], f"{rel} has undefined names: {undef}")
            deleted_free = self._find_deleted_closure_vars(src, str(path))
            self.assertEqual(deleted_free, [], f"{rel} deletes closure-captured vars: {deleted_free}")

    def test_deleted_closure_guard_handles_genexpr_shadowing_and_depth(self):
        # Generator expression capture must be flagged.
        genexpr_bad = (
            "def f():\n"
            "    x = 1\n"
            "    g = (x for _ in range(2))\n"
            "    del x\n"
            "    return list(g)\n"
        )
        self.assertEqual(self._find_deleted_closure_vars(genexpr_bad), [("f", ["x"])])

        # Tuple del target capturing variable in deeper nested function and class method.
        tuple_and_deep = (
            "def f():\n"
            "    a = 1\n"
            "    b = 2\n"
            "    def g():\n"
            "        def h():\n"
            "            return a\n"
            "        return h\n"
            "    class C:\n"
            "        def m(self):\n"
            "            return b\n"
            "    del (a, b)\n"
            "    return g, C\n"
        )
        self.assertEqual(self._find_deleted_closure_vars(tuple_and_deep), [("f", ["a", "b"])])

        # Nested local shadowing must NOT false-positive.
        shadow_local = (
            "def f():\n"
            "    x = 1\n"
            "    del x\n"
            "    def g():\n"
            "        x = 2\n"
            "        return x\n"
            "    return g\n"
        )
        self.assertEqual(self._find_deleted_closure_vars(shadow_local), [])

        # Intermediate shadowing shields the outer deleted variable.
        intermediate_shadow = (
            "def f():\n"
            "    x = 1\n"
            "    del x\n"
            "    def g():\n"
            "        x = 2\n"
            "        def h():\n"
            "            return x\n"
            "        return h\n"
            "    return g\n"
        )
        self.assertEqual(self._find_deleted_closure_vars(intermediate_shadow), [])

    def test_perf_bench_pytorch_returns_expected_keys(self):
        mod, torch = self.perf_tool()
        torch.float16 = "fp16"
        torch.float32 = "fp32"
        fake_event = mock.MagicMock()
        fake_event.elapsed_time.side_effect = [500.0, 300.0, 400.0, 60.0, 200.0]
        torch.cuda.Event.return_value = fake_event
        fake_graph = mock.MagicMock()
        torch.cuda.CUDAGraph.return_value = fake_graph
        fake_cm = mock.MagicMock()
        fake_cm.__enter__.return_value = None
        fake_cm.__exit__.return_value = False
        torch.cuda.graph.return_value = fake_cm
        fake_tensor = mock.MagicMock()
        fake_tensor.grad = None
        torch.randn.return_value = fake_tensor
        torch.ones.return_value = fake_tensor
        torch.full.return_value = fake_tensor
        torch.empty_like.return_value = fake_tensor
        torch.nn.TransformerEncoderLayer.return_value.return_value = fake_tensor
        with (
            mock.patch.dict(sys.modules, {"torch": torch}),
            mock.patch.object(mod, "cuda_event_bench", wraps=mod.cuda_event_bench) as spy,
        ):
            res = mod.bench_pytorch()
        self.assertEqual(
            set(res.keys()),
            {
                "stream_triad_gbps",
                "fp16_gemm_tflops",
                "fp32_gemm_tflops",
                "eager_launch_us",
                "cuda_graph_50ops_us",
                "membound_ln_gelu_ms",
                "transformer_fwdbwd_ms",
            },
        )
        self.assertEqual(res["stream_triad_gbps"], 80.53)
        self.assertEqual(res["fp16_gemm_tflops"], 109.95)
        self.assertEqual(res["fp32_gemm_tflops"], 54.98)
        self.assertEqual(res["membound_ln_gelu_ms"], 2.0)
        self.assertEqual(res["transformer_fwdbwd_ms"], 10.0)
        self.assertEqual(
            [(c.kwargs["warmup"], c.kwargs["iters"]) for c in spy.call_args_list],
            [(10, 50), (10, 30), (5, 20), (10, 30), (5, 20)],
        )
        randn_shapes_dtypes = [
            (c.args[0], c.kwargs.get("dtype")) for c in torch.randn.call_args_list
        ]
        self.assertEqual(
            randn_shapes_dtypes[:4],
            [
                ((8192, 8192), "fp16"),
                ((8192, 8192), "fp16"),
                ((8192, 8192), "fp32"),
                ((8192, 8192), "fp32"),
            ],
        )
        torch.manual_seed.assert_called_once_with(42)
        torch.cuda.empty_cache.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
