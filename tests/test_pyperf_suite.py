"""Comprehensive test suite for benchmarks/pyperf_suite.py and expanded AST/C codegen."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from benchmarks.pyperf_suite import build_pyperf_suite, run_pyperf_suite, safe_auto_fuzz_cases
from blitzpy import SpeculativeCompiler
from blitzpy.verifier import TestCase, generate_auto_fuzz_cases, verify_compiled_function
from blitzpy.workloads import WeirdFloat, WeirdInt


# ---------------------------------------------------------------------------
# Dedicated helper kernels testing every newly added AST / C codegen feature
# ---------------------------------------------------------------------------


def _math_transcendentals(x):
    return math.sin(x) + math.cos(x) + math.exp(x * 0.1) + math.log(x) + math.fabs(-x)


def _math_fabs_int(n):
    return math.fabs(n)


def _float_pow_kernel(a, b):
    return a ** b + 0.0


def _int_pow_kernel(a, b):
    return a ** b


def _tuple_swap_fib(n):
    a, b = 0, 1
    for i in range(n):
        a, b = b, a + b
    return a


def _tuple_swap_params(a, b):
    a, b = b + 1.0, a * 2.0
    return a - b


def _neg_index_and_abs(xs):
    if len(xs) == 0:
        return 0.0
    first = xs[0]
    last = xs[-1]
    return abs(last - first) + xs[-1]


def _neg_index_empty_raises(xs):
    return xs[-1] + 0.0


def _int_abs_kernel(x):
    return abs(x)


def _range_3arg_sum(start, stop, step):
    total = 0
    for i in range(start, stop, step):
        total += i
    return total


def _casts_int_float_kernel(x):
    a = float(x)
    b = int(a * 2.5)
    return float(b) + a


class TestPyPerfSuiteAndCodegen(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(provider="offline", cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_pyperf_kernels_compile_verify_and_pass_traps(self) -> None:
        specs = build_pyperf_suite()
        self.assertGreaterEqual(len(specs), 12)

        for spec in specs:
            with self.subTest(kernel=spec.name):
                cf = self.compiler.compile_function(
                    spec.fn,
                    helper_functions=spec.helpers,
                    test_cases=None,
                )
                self.assertEqual(cf.plan.compile_decision, "compile")
                self.assertIsNotNone(cf.native_module)

                fuzz_cases = safe_auto_fuzz_cases(cf.facts, cf.plan)
                all_cases = list(spec.test_cases) + list(fuzz_cases)
                report = verify_compiled_function(cf, all_cases)

                self.assertTrue(
                    report.all_passed,
                    f"{spec.name} failed verification: {[c for c in report.cases if not c.passed]}",
                )
                self.assertEqual(
                    report.disabled_tiers,
                    {},
                    f"{spec.name} unexpectedly disabled tiers: {report.disabled_tiers}",
                )
                self.assertIn(2, report.active_tiers)

                # Verify zero-copy fast path where applicable
                if spec.zerocopy_args is not None and 3 in report.active_tiers:
                    cf.set_max_tier(3)
                    cf.reset_stats()
                    zc_res = cf(*spec.zerocopy_args)
                    py_res = spec.fn(*spec.bench_args)
                    if isinstance(py_res, list):
                        self.assertEqual(len(zc_res), len(py_res))
                        self.assertAlmostEqual(zc_res[0], py_res[0], places=6)
                        self.assertAlmostEqual(zc_res[-1], py_res[-1], places=6)
                    else:
                        self.assertTrue(
                            math.isclose(zc_res, py_res, rel_tol=1e-6, abs_tol=1e-9),
                            f"{spec.name} zero-copy mismatch: {zc_res} vs {py_res}",
                        )
                    self.assertGreater(cf.stats().get("zerocopy_hits", 0), 0)

    def test_math_transcendentals_and_domain_guards(self) -> None:
        cf = self.compiler.compile_function(
            _math_transcendentals,
            force_tier3=True,
            test_cases=[
                TestCase("normal_pos", "normal", (2.5,), float_rtol=1e-7),
                TestCase("log_zero_trap", "numeric_trap", (0.0,)),
                TestCase("log_neg_trap", "numeric_trap", (-3.0,)),
                TestCase("exp_overflow_trap", "numeric_trap", (10000.0,)),
                TestCase("sin_inf_trap", "numeric_trap", (float("inf"),)),
                TestCase("nan_trap", "numeric_trap", (float("nan"),)),
                TestCase("subclass_trap", "subclass_trap", (WeirdFloat(2.0),)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2, 3])

        # Verify Tier 1, Tier 2, and Tier 3 individually on normal & domain-error traps
        for tier in (1, 2, 3):
            cf.set_max_tier(tier)
            self.assertAlmostEqual(cf(2.5), _math_transcendentals(2.5), places=10)
            with self.assertRaises(ValueError):
                cf(0.0)
            with self.assertRaises(ValueError):
                cf(-1.5)
            with self.assertRaises(OverflowError):
                cf(10000.0)

        # Verify math.fabs(-5) returns exact float 5.0 (not int) across all tiers
        cf_fabs = self.compiler.compile_function(_math_fabs_int)
        for tier in (1, 2):
            cf_fabs.set_max_tier(tier)
            res = cf_fabs(-5)
            self.assertEqual(res, 5.0)
            self.assertIsInstance(res, float)

    def test_pow_float_and_int_with_traps(self) -> None:
        cf_f = self.compiler.compile_function(
            _float_pow_kernel,
            force_tier3=True,
            test_cases=[
                TestCase("normal", "normal", (2.5, 3.0)),
                TestCase("neg_base_int_exp", "normal", (-2.0, 3.0)),
                TestCase("neg_base_frac_exp_complex", "numeric_trap", (-2.0, 0.5)),
                TestCase("zero_neg_exp_div0", "numeric_trap", (0.0, -1.0)),
                TestCase("float_overflow", "numeric_trap", (10.0, 1000.0)),
            ],
        )
        self.assertTrue(cf_f.verification.all_passed)
        self.assertEqual(cf_f.verification.active_tiers, [0, 1, 2, 3])
        for tier in (1, 2, 3):
            cf_f.set_max_tier(tier)
            self.assertAlmostEqual(cf_f(2.5, 3.0), 15.625, places=10)
            self.assertIsInstance(cf_f(-2.0, 0.5), complex)
            with self.assertRaises(ZeroDivisionError):
                cf_f(0.0, -1.0)
            with self.assertRaises(OverflowError):
                cf_f(10.0, 1000.0)

        cf_i = self.compiler.compile_function(
            _int_pow_kernel,
            test_cases=[
                TestCase("normal", "normal", (3, 10)),
                TestCase("zero_zero", "edge", (0, 0)),
                TestCase("neg_exp_float", "numeric_trap", (2, -1)),
                TestCase("overflow_bigint", "overflow_trap", (2, 80)),
                TestCase("subclass", "subclass_trap", (WeirdInt(2), 3)),
            ],
        )
        self.assertTrue(cf_i.verification.all_passed)
        self.assertEqual(cf_i.verification.active_tiers, [0, 1, 2])
        cf_i.reset_stats()
        self.assertEqual(cf_i(3, 10), 59049)
        self.assertEqual(cf_i.stats()["tier2_hits"], 1)
        cf_i.reset_stats()
        self.assertEqual(cf_i(2, 80), 2**80)
        self.assertGreater(cf_i.stats()["deopt_overflow"], 0)
        self.assertEqual(cf_i(2, -1), 0.5)

    def test_tuple_unpacking_and_param_reassignment(self) -> None:
        cf_fib = self.compiler.compile_function(
            _tuple_swap_fib,
            test_cases=[
                TestCase("normal_30", "normal", (30,)),
                TestCase("overflow_100", "overflow_trap", (100,)),
                TestCase("edge_zero", "edge", (0,)),
            ],
        )
        self.assertTrue(cf_fib.verification.all_passed)
        self.assertEqual(cf_fib(30), _tuple_swap_fib(30))
        self.assertEqual(cf_fib(100), _tuple_swap_fib(100))

        cf_swap = self.compiler.compile_function(
            _tuple_swap_params,
            force_tier3=True,
            test_cases=[
                TestCase("normal", "normal", (3.5, 7.0)),
                TestCase("subclass", "subclass_trap", (WeirdFloat(3.5), 7.0)),
            ],
        )
        self.assertTrue(cf_swap.verification.all_passed)
        for tier in (1, 2, 3):
            cf_swap.set_max_tier(tier)
            self.assertAlmostEqual(cf_swap(3.5, 7.0), _tuple_swap_params(3.5, 7.0), places=10)

    def test_negative_list_indexing_and_abs_guards(self) -> None:
        cf = self.compiler.compile_function(
            _neg_index_and_abs,
            force_tier3=True,
            test_cases=[
                TestCase("normal", "normal", ([10.0, 2.0, -3.5],)),
                TestCase("single", "edge", ([4.0],)),
                TestCase("empty", "edge", ([],)),
                TestCase("bad_elem", "type_trap", ([1.0, "trap"],)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        for tier in (1, 2, 3):
            cf.set_max_tier(tier)
            self.assertAlmostEqual(cf([10.0, 2.0, -3.5]), _neg_index_and_abs([10.0, 2.0, -3.5]), places=10)

        cf_err = self.compiler.compile_function(_neg_index_empty_raises, force_tier3=True)
        for tier in (1, 2, 3):
            cf_err.set_max_tier(tier)
            with self.assertRaises(IndexError):
                cf_err([])

        cf_abs = self.compiler.compile_function(
            _int_abs_kernel,
            test_cases=[
                TestCase("normal_neg", "normal", (-42,)),
                TestCase("int64_min_overflow", "overflow_trap", (-(2**63),)),
                TestCase("bigint", "overflow_trap", (-(2**80),)),
            ],
        )
        self.assertTrue(cf_abs.verification.all_passed)
        self.assertEqual(cf_abs(-(2**63)), 2**63)

    def test_range_3arg_positive_negative_and_zero_step(self) -> None:
        cf = self.compiler.compile_function(
            _range_3arg_sum,
            test_cases=[
                TestCase("pos_step", "normal", (0, 20, 3)),
                TestCase("neg_step", "normal", (20, -2, -3)),
                TestCase("empty_neg", "edge", (0, 10, -1)),
                TestCase("zero_step_trap", "numeric_trap", (0, 10, 0)),
                TestCase("overflow_trap", "overflow_trap", (2**62, 2**62 + 5, 1)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        for tier in (1, 2):
            cf.set_max_tier(tier)
            self.assertEqual(cf(0, 20, 3), _range_3arg_sum(0, 20, 3))
            self.assertEqual(cf(20, -2, -3), _range_3arg_sum(20, -2, -3))
            with self.assertRaises(ValueError):
                cf(0, 10, 0)

    def test_int_and_float_casts_in_tier1_tier2_tier3(self) -> None:
        cf = self.compiler.compile_function(
            _casts_int_float_kernel,
            force_tier3=True,
            test_cases=[
                TestCase("normal_float", "normal", (3.7,)),
                TestCase("normal_int", "normal", (4,)),
                TestCase("nan_trap", "numeric_trap", (float("nan"),)),
                TestCase("inf_trap", "numeric_trap", (float("inf"),)),
                TestCase("huge_float_bigint_int", "numeric_trap", (1e25,)),
                TestCase("subclass_trap", "subclass_trap", (WeirdFloat(3.7),)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        for tier in (1, 2, 3):
            cf.set_max_tier(tier)
            self.assertAlmostEqual(cf(3.7), _casts_int_float_kernel(3.7), places=10)
            with self.assertRaises(ValueError):
                cf(float("nan"))
            with self.assertRaises(OverflowError):
                cf(float("inf"))

    def test_results_json_schema_if_present(self) -> None:
        results_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results_blitzpy.json"
        if results_path.exists():
            data = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertIn("metadata", data)
            self.assertIn("summary", data)
            self.assertIn("kernels", data)
            self.assertGreaterEqual(len(data["kernels"]), 12)
            self.assertEqual(data["summary"]["all_verified_count"], data["summary"]["total_kernels"])
            self.assertEqual(data["summary"]["traps_passed"], data["summary"]["traps_total"])


if __name__ == "__main__":
    unittest.main()
