"""Expanded unit, codegen, static analysis, PackedRecords, and CLI end-to-end tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pyblitz import PackedRecords, SpeculativeCompiler
from pyblitz.cli import main as cli_main
from pyblitz.models import GatePolicy
from pyblitz.static_analyzer import analyze_function


# ---------------------------------------------------------------------------
# Codegen test kernels (module-level so inspect.getsource works cleanly)
# ---------------------------------------------------------------------------


def _int_floordiv_mod(a: int, b: int) -> int:
    q = a // b
    r = a % b
    return q * 100 + r


def _int_floordiv_only(a: int, b: int) -> int:
    return a // b


def _int_mod_only(a: int, b: int) -> int:
    return a % b


def _int_abs_only(a: int) -> int:
    return abs(a)


def _float_floordiv(a: float, b: float) -> float:
    return a // b


def _float_mod(a: float, b: float) -> float:
    return a % b


def _float_pow(a: float, b: float) -> float:
    return a ** b


def _math_log1(x: float) -> float:
    return math.log(x)


def _math_log2(x: float, base: float) -> float:
    return math.log(x, base)


def _math_sin_val(x: float) -> float:
    return math.sin(x)


def _math_exp_val(x: float) -> float:
    return math.exp(x)


def _range_step_sum(start: int, stop: int, step: int) -> int:
    total = 0
    for i in range(start, stop, step):
        total += i
    return total


def _neg_index_lookup(xs: list[float], idx: int) -> float:
    return xs[idx]


def _neg_index_last(xs: list[float]) -> float:
    return xs[-1]


def _bytes_count_target(data: bytes, target: int) -> int:
    count = 0
    n = len(data)
    for i in range(n):
        if data[i] == target:
            count += 1
    return count


def _bytes_iter_sum(data: bytes) -> int:
    total = 0
    for b in data:
        total += b
    return total


def _chained_cmp_range(x: int) -> int:
    if 0 <= x < 10:
        return 1
    return 0


def _chained_cmp_triple(a: float, b: float, c: float) -> int:
    if a < b <= c:
        return 1
    return 0


def _bool_logic_kernel(a: int, b: int, c: int) -> int:
    if (a > 0 and b > 0) or (not (c == 0)):
        return 1
    return 0


def _while_break_continue_kernel(n: int) -> int:
    i = 0
    total = 0
    while i < n:
        i += 1
        if i % 2 == 0:
            continue
        if i > 15:
            break
        total += i
    return total


def _floor_ceil_kernel(x: float) -> float:
    return math.floor(x) + math.ceil(x)


# ---------------------------------------------------------------------------
# Static analyzer refusal test fixtures
# ---------------------------------------------------------------------------

_GLOBAL_COUNTER = 0


def _uses_global(x: int) -> int:
    global _GLOBAL_COUNTER
    _GLOBAL_COUNTER += x
    return _GLOBAL_COUNTER


def _make_nonlocal_fn():
    acc = 0

    def _uses_nonlocal(x: int) -> int:
        nonlocal acc
        acc += x
        return acc

    return _uses_nonlocal


def _uses_try_except(x: int) -> int:
    try:
        return 100 // x
    except ZeroDivisionError:
        return 0


def _uses_lambda(x: int) -> int:
    f = lambda v: v + 1
    return f(x)


def _uses_listcomp(n: int) -> list[int]:
    return [i * i for i in range(n)]


def _uses_default_arg(x: int, y: int = 1) -> int:
    return x + y


def _uses_varargs(*args) -> int:
    return len(args)


def _uses_kwargs(**kwargs) -> int:
    return len(kwargs)


def _uses_eval(expr: str) -> int:
    return eval(expr)


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------


class TestCodegenEdgeAndTrapCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(provider="offline", cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_python_exact_negative_int_floordiv_and_mod(self) -> None:
        cf = self.compiler.compile_function(_int_floordiv_mod)
        pairs = [
            (7, 3),
            (-7, 3),
            (7, -3),
            (-7, -3),
            (-9, 3),
            (9, -3),
            (-9, -3),
            (0, 5),
            (0, -5),
            (-1, 2),
            (1, -2),
        ]
        for a, b in pairs:
            cf.reset_stats()
            self.assertEqual(cf(a, b), _int_floordiv_mod(a, b), f"Mismatch for ({a}, {b})")
            self.assertEqual(cf.stats()["tier2_hits"], 1)

        with self.assertRaises(ZeroDivisionError):
            cf(7, 0)

    def test_python_exact_negative_float_floordiv_and_mod(self) -> None:
        cf_fd = self.compiler.compile_function(_float_floordiv)
        cf_md = self.compiler.compile_function(_float_mod)
        pairs = [
            (7.5, 2.0),
            (-7.5, 2.0),
            (7.5, -2.0),
            (-7.5, -2.0),
            (-6.0, 2.0),
            (6.0, -2.0),
            (-1.25, 0.5),
            (1.25, -0.5),
        ]
        for a, b in pairs:
            self.assertAlmostEqual(cf_fd(a, b), _float_floordiv(a, b), places=12)
            self.assertAlmostEqual(cf_md(a, b), _float_mod(a, b), places=12)

        with self.assertRaises(ZeroDivisionError):
            cf_fd(5.0, 0.0)
        with self.assertRaises(ZeroDivisionError):
            cf_md(5.0, 0.0)

    def test_int64_min_floordiv_mod_and_abs_overflow_traps(self) -> None:
        int64_min = -(1 << 63)

        cf_div = self.compiler.compile_function(_int_floordiv_only)
        cf_div.reset_stats()
        self.assertEqual(cf_div(int64_min, -1), _int_floordiv_only(int64_min, -1))
        self.assertEqual(cf_div(int64_min, -1), 1 << 63)
        self.assertGreater(cf_div.stats()["deopt_overflow"], 0)

        cf_mod = self.compiler.compile_function(_int_mod_only)
        self.assertEqual(cf_mod(int64_min, -1), 0)

        cf_abs = self.compiler.compile_function(_int_abs_only)
        cf_abs.reset_stats()
        self.assertEqual(cf_abs(-42), 42)
        self.assertEqual(cf_abs.stats()["tier2_hits"], 1)

        cf_abs.reset_stats()
        self.assertEqual(cf_abs(int64_min), 1 << 63)
        self.assertGreater(cf_abs.stats()["deopt_overflow"], 0)

    def test_float_pow_domain_and_overflow_traps(self) -> None:
        cf = self.compiler.compile_function(_float_pow)
        self.assertAlmostEqual(cf(2.0, 3.0), 8.0, places=12)
        self.assertAlmostEqual(cf(-2.0, 3.0), -8.0, places=12)

        # 0.0 ** -1.0 -> ZeroDivisionError
        cf.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf(0.0, -1.0)
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

        # (-2.0) ** 0.5 -> complex result matching CPython
        cf.reset_stats()
        res = cf(-2.0, 0.5)
        ref = _float_pow(-2.0, 0.5)
        self.assertIsInstance(res, complex)
        self.assertAlmostEqual(res.real, ref.real, places=12)
        self.assertAlmostEqual(res.imag, ref.imag, places=12)
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

        # Overflow trap -> OverflowError
        cf.reset_stats()
        with self.assertRaises(OverflowError):
            cf(10.0, 400.0)
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

    def test_math_domain_traps_log_sin_exp(self) -> None:
        cf_log1 = self.compiler.compile_function(_math_log1)
        self.assertAlmostEqual(cf_log1(math.e), 1.0, places=12)
        cf_log1.reset_stats()
        with self.assertRaises(ValueError):
            cf_log1(0.0)
        self.assertGreater(cf_log1.stats()["deopt_numeric"], 0)

        cf_log2 = self.compiler.compile_function(_math_log2)
        self.assertAlmostEqual(cf_log2(8.0, 2.0), 3.0, places=12)
        cf_log2.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf_log2(2.0, 1.0)
        self.assertGreater(cf_log2.stats()["deopt_numeric"], 0)

        cf_sin = self.compiler.compile_function(_math_sin_val)
        self.assertAlmostEqual(cf_sin(0.5), math.sin(0.5), places=12)
        cf_sin.reset_stats()
        with self.assertRaises(ValueError):
            cf_sin(float("inf"))
        self.assertGreater(cf_sin.stats()["deopt_numeric"], 0)

        cf_exp = self.compiler.compile_function(_math_exp_val)
        self.assertAlmostEqual(cf_exp(2.0), math.exp(2.0), places=12)
        cf_exp.reset_stats()
        with self.assertRaises(OverflowError):
            cf_exp(1000.0)
        self.assertGreater(cf_exp.stats()["deopt_numeric"], 0)

    def test_range_zero_step_value_error_and_reverse_step(self) -> None:
        cf = self.compiler.compile_function(_range_step_sum)
        self.assertEqual(cf(0, 10, 2), _range_step_sum(0, 10, 2))
        self.assertEqual(cf(10, 0, -2), _range_step_sum(10, 0, -2))
        self.assertEqual(cf(0, 10, -1), 0)

        with self.assertRaises(ValueError):
            cf(0, 10, 0)

    def test_negative_list_indexing_and_oob_trap(self) -> None:
        cf_last = self.compiler.compile_function(_neg_index_last)
        xs = [1.5, 2.5, 3.5, 4.5]
        cf_last.reset_stats()
        self.assertEqual(cf_last(xs), 4.5)
        self.assertGreater(cf_last.stats()["tier2_hits"] + cf_last.stats()["tier3_hits"], 0)
        with self.assertRaises(IndexError):
            cf_last([])

        cf_idx = self.compiler.compile_function(_neg_index_lookup)
        self.assertEqual(cf_idx(xs, -1), 4.5)
        self.assertEqual(cf_idx(xs, -4), 1.5)
        self.assertEqual(cf_idx(xs, 0), 1.5)
        with self.assertRaises(IndexError):
            cf_idx(xs, -99)
        with self.assertRaises(IndexError):
            cf_idx(xs, 99)

    def test_bytes_and_bytearray_scanning(self) -> None:
        cf_cnt = self.compiler.compile_function(_bytes_count_target)
        payload = b"abracadabra! pyblitz bytes test"
        ba = bytearray(payload)

        cf_cnt.reset_stats()
        self.assertEqual(cf_cnt(payload, ord("a")), _bytes_count_target(payload, ord("a")))
        self.assertGreater(cf_cnt.stats()["tier2_hits"] + cf_cnt.stats()["tier3_hits"], 0)

        cf_cnt.reset_stats()
        self.assertEqual(cf_cnt(ba, ord("a")), _bytes_count_target(ba, ord("a")))
        self.assertGreater(cf_cnt.stats()["tier2_hits"] + cf_cnt.stats()["tier3_hits"], 0)

        # Empty bytes/bytearray
        self.assertEqual(cf_cnt(b"", 65), 0)
        self.assertEqual(cf_cnt(bytearray(), 65), 0)

        # Iteration over bytes & bytearray
        cf_sum = self.compiler.compile_function(_bytes_iter_sum)
        self.assertEqual(cf_sum(payload), _bytes_iter_sum(payload))
        self.assertEqual(cf_sum(ba), _bytes_iter_sum(ba))

        # Non-bytes list fallback
        self.assertEqual(cf_sum([1, 2, 3, 4]), 10)

    def test_chained_comparisons(self) -> None:
        cf_range = self.compiler.compile_function(_chained_cmp_range)
        for x in (-10, -1, 0, 1, 9, 10, 11):
            self.assertEqual(cf_range(x), _chained_cmp_range(x), f"Mismatch at x={x}")

        cf_tri = self.compiler.compile_function(_chained_cmp_triple)
        for args in [
            (1.0, 2.0, 3.0),
            (1.0, 2.0, 2.0),
            (2.0, 2.0, 3.0),
            (3.0, 2.0, 1.0),
            (-5.0, 0.0, 0.0),
        ]:
            self.assertEqual(cf_tri(*args), _chained_cmp_triple(*args), f"Mismatch at {args}")


class TestStaticAnalyzerCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(provider="offline", cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_refuses_dynamic_hazards_and_unsupported_constructs(self) -> None:
        nonlocal_fn = _make_nonlocal_fn()

        hazard_cases = [
            (_uses_global, "global:_GLOBAL_COUNTER"),
            (nonlocal_fn, "nonlocal:acc"),
            (_uses_eval, "call:eval"),
        ]
        for fn, expected_tag in hazard_cases:
            facts = analyze_function(fn)
            self.assertTrue(facts.has_dynamic_hazards, f"{fn.__name__} should have dynamic_hazards")
            self.assertIn(expected_tag, facts.dynamic_hazards)
            self.assertEqual(facts.recommended_max_tier, 0)
            cf = self.compiler.compile_function(fn)
            self.assertEqual(cf.plan.gate_policy, GatePolicy.KEEP_PYTHON)
            self.assertIsNone(cf.native_module)

        unsupported_cases = [
            (_uses_try_except, "try_except"),
            (_uses_lambda, "lambda"),
            (_uses_listcomp, "comprehension"),
            (_uses_default_arg, "default_args"),
            (_uses_varargs, "varargs_or_kwargs"),
            (_uses_kwargs, "varargs_or_kwargs"),
        ]
        for fn, expected_tag in unsupported_cases:
            facts = analyze_function(fn)
            self.assertIn(expected_tag, facts.unsupported_constructs, f"{fn.__name__} missing {expected_tag}")
            self.assertEqual(facts.recommended_max_tier, 0)
            cf = self.compiler.compile_function(fn)
            self.assertEqual(cf.plan.gate_policy, GatePolicy.KEEP_PYTHON)
            self.assertIsNone(cf.native_module)

    def test_detects_while_break_continue_boolops_and_floor_ceil(self) -> None:
        # while / break / continue
        facts_w = analyze_function(_while_break_continue_kernel)
        self.assertTrue(facts_w.is_pure)
        self.assertEqual(facts_w.loop_depth, 1)
        self.assertEqual(facts_w.unsupported_constructs, [])
        cf_w = self.compiler.compile_function(_while_break_continue_kernel)
        for n in (0, 1, 6, 15, 30):
            self.assertEqual(cf_w(n), _while_break_continue_kernel(n))

        # and / or / not
        facts_b = analyze_function(_bool_logic_kernel)
        self.assertTrue(facts_b.is_pure)
        self.assertEqual(facts_b.unsupported_constructs, [])
        cf_b = self.compiler.compile_function(_bool_logic_kernel)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    self.assertEqual(cf_b(a, b, c), _bool_logic_kernel(a, b, c))

        # math.floor / math.ceil detection
        facts_fc = analyze_function(_floor_ceil_kernel)
        self.assertTrue(facts_fc.is_pure)
        self.assertIn("math.floor", facts_fc.pure_builtins_used)
        self.assertIn("math.ceil", facts_fc.pure_builtins_used)
        self.assertEqual(facts_fc.unknown_callees, [])
        self.assertFalse(facts_fc.has_dynamic_hazards)


class TestPackedRecordsCoverage(unittest.TestCase):
    def test_empty_packed_records(self) -> None:
        pr = PackedRecords.from_dicts([])
        self.assertEqual(len(pr), 0)
        self.assertEqual(pr.columns, {})
        self.assertEqual(list(pr), [])
        with self.assertRaises(IndexError):
            _ = pr[0]
        with self.assertRaises(IndexError):
            _ = pr[-1]

        pr_fields = PackedRecords.from_dicts([], fields=["x", "y"])
        self.assertEqual(len(pr_fields), 0)
        self.assertEqual(set(pr_fields.columns.keys()), {"x", "y"})

    def test_indexing_negative_oob_view_methods_and_iteration(self) -> None:
        raw = [
            {"x": 1.0, "y": -2.5, "mass": 3.0},
            {"x": 4.0, "y": 5.5, "mass": 6.0},
            {"x": -7.0, "y": 8.25, "mass": 9.0},
        ]
        pr = PackedRecords.from_dicts(raw)
        self.assertEqual(len(pr), 3)

        # Positive and negative indexing
        self.assertEqual(pr[0]["x"], 1.0)
        self.assertEqual(pr[-1]["x"], -7.0)
        self.assertEqual(pr[-3]["y"], -2.5)

        # Out-of-bounds IndexError
        with self.assertRaises(IndexError):
            _ = pr[3]
        with self.assertRaises(IndexError):
            _ = pr[-4]

        # _RecordView keys(), __contains__, to_dict(), KeyError
        row = pr[-1]
        self.assertEqual(set(row.keys()), {"x", "y", "mass"})
        self.assertIn("x", row)
        self.assertNotIn("z", row)
        self.assertEqual(row.to_dict(), raw[-1])
        with self.assertRaises(KeyError):
            _ = row["missing_key"]

        # __iter__
        iterated = [r.to_dict() for r in pr]
        self.assertEqual(iterated, raw)


class TestCLIEndToEndCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_inspect_missing_manifest_and_valid_artifact(self) -> None:
        # Missing manifest returns 1
        rc_missing = cli_main(["inspect", str(self.tmp_dir / "does_not_exist")])
        self.assertEqual(rc_missing, 1)

        # Valid artifact build + inspect returns 0
        script = self.tmp_dir / "tiny_sum.py"
        script.write_text(
            "def sum_vec(xs):\n"
            "    total = 0.0\n"
            "    for x in xs:\n"
            "        total += x\n"
            "    return total\n",
            encoding="utf-8",
        )
        out_dir = self.tmp_dir / "out_mod"
        self.assertEqual(cli_main(["build", str(script), "--as-module", "-o", str(out_dir)]), 0)
        self.assertEqual(cli_main(["inspect", str(out_dir / "tiny_sum")]), 0)

    def test_cli_run_no_compare(self) -> None:
        script = self.tmp_dir / "sample_run.py"
        script.write_text(
            "def quad_sum(n):\n"
            "    total = 0.0\n"
            "    for i in range(n):\n"
            "        total += i * 0.5\n"
            "    return total\n\n"
            "def main():\n"
            "    return quad_sum(100)\n",
            encoding="utf-8",
        )
        rc = cli_main(["run", str(script), "--no-compare"])
        self.assertEqual(rc, 0)

    def test_cli_check_json_out_and_markdown_summary(self) -> None:
        json_out = self.tmp_dir / "gate_report.json"
        md_out = self.tmp_dir / "gate_summary.md"
        rc = cli_main(
            [
                "check",
                "--skip-tests",
                "--max-regression-pct",
                "200",
                "--json-out",
                str(json_out),
                "--markdown-summary",
                str(md_out),
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(json_out.exists())
        self.assertTrue(md_out.exists())

        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertIn("summary", data)
        self.assertIn("benchmarks", data)
        summary = data["summary"]
        for key in (
            "boxed_geomean_speedup",
            "zerocopy_geomean_speedup",
            "peak_boxed_speedup",
            "peak_zerocopy_speedup",
            "direct_scalar_dispatch_ns",
            "soundness_kernels_passed",
            "soundness_kernels_total",
            "soundness_traps_passed",
            "soundness_traps_total",
        ):
            self.assertIn(key, summary, f"Missing summary key: {key}")

        self.assertEqual(summary["soundness_kernels_passed"], summary["soundness_kernels_total"])
        self.assertEqual(summary["soundness_traps_passed"], summary["soundness_traps_total"])
        self.assertGreater(summary["direct_scalar_dispatch_ns"], 0.0)

        # Verify all expected expanded benchmarks are present
        for bname in (
            "spectral_norm_AtAv_boxed",
            "spectral_norm_AtAv_zc",
            "float_bench_boxed",
            "log_sum_exp_boxed",
            "log_sum_exp_zc",
            "saxpy_list_boxed",
            "saxpy_list_zc",
            "int_cubic_direct_ns",
            "conv1d_unequal_zc",
        ):
            self.assertIn(bname, data["benchmarks"], f"Missing benchmark: {bname}")

        md_text = md_out.read_text(encoding="utf-8")
        self.assertIn("| Benchmark | Base ms | Curr ms | Delta % | Speedup vs CPython | Status |", md_text)
        self.assertIn("conv1d_unequal_zc", md_text)
        self.assertIn("int_cubic_direct_ns", md_text)

    def test_cli_install_hooks_in_temp_git_repo(self) -> None:
        repo = self.tmp_dir / "fake_repo"
        hooks_dir = repo / ".githooks"
        hooks_dir.mkdir(parents=True)
        hook_file = hooks_dir / "pre-commit"
        hook_file.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        # Intentionally start non-executable to verify install-hooks sets +x
        hook_file.chmod(0o644)

        subprocess.run(["git", "init"], cwd=str(repo), capture_output=True, check=True)
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        proc = subprocess.run(
            [sys.executable, "-m", "pyblitz", "install-hooks"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(os.access(hook_file, os.X_OK))
        cfg = subprocess.run(
            ["git", "config", "--get", "core.hooksPath"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(cfg.stdout.strip(), ".githooks")


if __name__ == "__main__":
    unittest.main()
