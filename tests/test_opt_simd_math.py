"""Exhaustive numerical accuracy, edge-case trap, and SIMD vectorization tests for Optimization 2 (opt_simd_math)."""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import platform
import random
import subprocess
import sysconfig
import tempfile
import unittest

from blitzpy import SpeculativeCompiler, opt_simd_math
from blitzpy.verifier import TestCase, verify_compiled_function
from blitzpy.workloads import WeirdFloat, WeirdInt
from benchmarks.pyperf_suite import float_bench, inv_dist, log_sum_exp, nbody_energy


# ---------------------------------------------------------------------------
# Pure Python test kernels exercising every Tier 3 SIMD math path
# ---------------------------------------------------------------------------

def scalar_exp(x):
    return math.exp(x)


def inv_exp(x):
    return 1.0 / math.exp(x)


def scalar_sin(x):
    return math.sin(x)


def scalar_cos(x):
    return math.cos(x)


def scalar_log(x):
    return math.log(x)


def scalar_log_base(x, b):
    return math.log(x, b)


def sum_exp_list(xs):
    total = 0.0
    n = len(xs)
    for i in range(n):
        total += math.exp(xs[i])
    return total


def sum_exp_shifted(xs, bias):
    total = 0.0
    n = len(xs)
    for i in range(n):
        total += math.exp(xs[i] - bias)
    return total


def sum_sincos_loop(n, scale):
    total = 0.0
    for i in range(n):
        t = i * scale
        s = math.sin(t)
        c = math.cos(t)
        total += s * s + c * c + s - 0.5 * c
    return total


def sum_cossin_reverse(n, scale):
    total = 0.0
    for i in range(n):
        t = i * scale
        c = math.cos(t) * 2.0
        s = math.sin(t) + 1.0
        total += c + s
    return total


def log_sum_exp_forward(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = xs[0]
    for i in range(1, n):
        v = xs[i]
        if v > m:
            m = v
    s = 0.0
    for i in range(n):
        s += math.exp(xs[i] - m)
    return m + math.log(s)


def max_with_post_v(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = xs[-1]
    v = m
    for i in range(n - 2, -1, -1):
        v = xs[i]
        if v > m:
            m = v
    return m + 0.1 * v + 0.0 * math.exp(0.0)


def min_forward_list(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = xs[0]
    for i in range(1, n):
        v = xs[i]
        if v < m:
            m = v
    return m + 0.0 * math.exp(0.0)


def tuple_shared_div(x, y, z, r):
    a, b, c = x / r, y / r, z / r
    return a + b + c + 0.0 * math.exp(0.0)


def helper_math_caller(xs):
    total = 0.0
    n = len(xs)
    for i in range(n):
        total += helper_exp_sin(xs[i])
    return total


def helper_exp_sin(x):
    return math.exp(-x * x * 0.1) + math.sin(x)


class TestOptSimdMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.compiler = SpeculativeCompiler(provider="offline", cache_dir=Path(cls._tmpdir.name), rebuild=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _assert_close_or_same_exc(self, py_fn, cf, args, rtol=1e-7, atol=1e-12):
        py_exc = None
        cf_exc = None
        py_val = None
        cf_val = None
        try:
            py_val = py_fn(*args)
        except Exception as exc:
            py_exc = type(exc)
        try:
            cf_val = cf(*args)
        except Exception as exc:
            cf_exc = type(exc)
        if py_exc is not None or cf_exc is not None:
            self.assertEqual(cf_exc, py_exc, f"Exception mismatch for args={args!r}: py={py_exc}, cf={cf_exc}")
            return
        if isinstance(py_val, float) and math.isnan(py_val):
            self.assertTrue(math.isnan(cf_val), f"Expected NaN for args={args!r}, got {cf_val!r}")
        elif isinstance(py_val, float) and math.isinf(py_val):
            self.assertEqual(cf_val, py_val, f"Inf mismatch for args={args!r}: py={py_val}, cf={cf_val}")
        else:
            self.assertTrue(
                math.isclose(cf_val, py_val, rel_tol=rtol, abs_tol=atol),
                f"Value mismatch for args={args!r}: py={py_val!r}, cf={cf_val!r}, "
                f"rel={abs(cf_val - py_val) / max(abs(py_val), 1e-300):.3e}",
            )

    def test_exp_domain_accuracy_and_traps(self) -> None:
        cf = self.compiler.compile_function(scalar_exp, force_tier3=True)
        cf_inv = self.compiler.compile_function(inv_exp, force_tier3=True)
        self.assertIn("_blitzpy_fast_exp", cf.c_source)
        cf.reset_stats()

        # Full-domain sweep over [-700, 700] + boundary points
        max_rel = 0.0
        pts = [-708.0, -700.0, -100.0, -1.0, -1e-8, 0.0, 1e-8, 1.0, 100.0, 700.0, 708.0]
        pts.extend(-700.0 + i * 0.5 for i in range(2801))
        for x in pts:
            ref = math.exp(x)
            got = cf(x)
            if x == 0.0:
                self.assertEqual(got, 1.0)
            rel = abs(got - ref) / max(abs(ref), 1e-300)
            if rel > max_rel:
                max_rel = rel
        self.assertGreater(cf.stats()["tier3_hits"], 2000, "exp sweep must execute on Tier 3!")
        self.assertLess(max_rel, 1e-9, f"exp worst rel error too high: {max_rel:.3e}")

        # Underflow, finite near-overflow (709.5 -> deopts to Tier 2), overflow, ±Inf, NaN
        for x in [-1000.0, -1e9, float("-inf"), -720.0, 709.5, 800.0, 1e9, float("inf"), float("nan")]:
            self._assert_close_or_same_exc(scalar_exp, cf, (x,), rtol=1e-7)

        # Crucial trap: 1.0 / exp(NaN) MUST be NaN (never 0.0 from returning +Inf for NaN!)
        self.assertTrue(math.isnan(cf_inv(float("nan"))))
        self.assertEqual(cf_inv(float("inf")), 0.0)
        self._assert_close_or_same_exc(inv_exp, cf_inv, (800.0,))
        self._assert_close_or_same_exc(inv_exp, cf_inv, (-1000.0,))

    def test_sin_cos_domain_accuracy_and_traps(self) -> None:
        cf_sin = self.compiler.compile_function(scalar_sin, force_tier3=True)
        cf_cos = self.compiler.compile_function(scalar_cos, force_tier3=True)
        self.assertIn("_blitzpy_fast_sin", cf_sin.c_source)
        self.assertIn("_blitzpy_fast_cos", cf_cos.c_source)
        cf_sin.reset_stats()
        cf_cos.reset_stats()

        self.assertEqual(cf_sin(0.0), 0.0)
        self.assertEqual(cf_cos(0.0), 1.0)

        max_sin_abs = 0.0
        max_cos_abs = 0.0
        pts = [i * 9.9731 for i in range(-10_000, 10_001)]
        pts.extend(k * math.pi for k in [1, 2, 10, 1000, 31830, 318309])
        pts.extend(k * (math.pi / 2.0) for k in [-1001, -3, -1, 1, 3, 1001, 636619])
        for x in pts:
            s_err = abs(cf_sin(x) - math.sin(x))
            c_err = abs(cf_cos(x) - math.cos(x))
            if s_err > max_sin_abs:
                max_sin_abs = s_err
            if c_err > max_cos_abs:
                max_cos_abs = c_err
        self.assertGreater(cf_sin.stats()["tier3_hits"], 15_000, "sin sweep must execute on Tier 3!")
        self.assertGreater(cf_cos.stats()["tier3_hits"], 15_000, "cos sweep must execute on Tier 3!")
        self.assertLess(max_sin_abs, 5e-10, f"sin worst abs error too high: {max_sin_abs:.3e}")
        self.assertLess(max_cos_abs, 5e-10, f"cos worst abs error too high: {max_cos_abs:.3e}")

        # Huge-angle Payne-Hanek (> 1e6 -> Tier 3 returns NaN -> deopts to Tier 2/0) + Inf/NaN traps
        for x in [1e7, -1e7, 1e12, -1e15, float("inf"), float("-inf"), float("nan")]:
            self._assert_close_or_same_exc(scalar_sin, cf_sin, (x,), rtol=1e-12, atol=1e-12)
            self._assert_close_or_same_exc(scalar_cos, cf_cos, (x,), rtol=1e-12, atol=1e-12)

    def test_log_domain_accuracy_and_traps(self) -> None:
        cf = self.compiler.compile_function(scalar_log, force_tier3=True)
        cf_b = self.compiler.compile_function(scalar_log_base, force_tier3=True)
        self.assertIn("_blitzpy_fast_log", cf.c_source)
        cf.reset_stats()

        self.assertEqual(cf(1.0), 0.0)
        max_rel = 0.0
        pts = [10.0 ** (i * 0.2) for i in range(-1500, 1501)]
        pts.extend([math.e, 2.0, 0.5, math.sqrt(0.5), math.sqrt(2.0), 2.2250738585072014e-308, 1.7976931348623157e+308])
        for x in pts:
            ref = math.log(x)
            got = cf(x)
            rel = abs(got - ref) / max(abs(ref), 1.0)
            if rel > max_rel:
                max_rel = rel
        self.assertGreater(cf.stats()["tier3_hits"], 2500, "log sweep must execute on Tier 3!")
        self.assertLess(max_rel, 1e-10, f"log worst rel error too high: {max_rel:.3e}")

        # Subnormal (deopts cleanly to Tier 2), zero, -0.0, negative, NaN, ±Inf
        for x in [1e-320, 5e-324, 0.0, -0.0, -1.0, -1e100, float("nan"), float("inf"), float("-inf")]:
            self._assert_close_or_same_exc(scalar_log, cf, (x,), rtol=1e-7)

        # 2-arg math.log(x, base) including base == 1.0 trap
        for x, b in [(8.0, 2.0), (1000.0, 10.0), (2.0, 1.0), (0.0, 2.0), (2.0, -3.0), (float("nan"), 2.0)]:
            self._assert_close_or_same_exc(scalar_log_base, cf_b, (x, b), rtol=1e-7)

    def test_tier2_remains_strict_ieee754_libm(self) -> None:
        """Tier 2 MUST stay 100% strict IEEE-754 libm and never call _blitzpy_fast_* or _helper_t3_*."""
        for fn, helpers in [
            (float_bench, {}),
            (log_sum_exp, {}),
            (helper_math_caller, {"helper_exp_sin": helper_exp_sin}),
        ]:
            cf = self.compiler.compile_function(fn, helper_functions=helpers)
            src = cf.c_source
            t2_start = src.find("static ExecStatus _tier2_kernel")
            t2_end = src.find("static ExecStatus _tier2_entry", t2_start)
            self.assertGreater(t2_start, 0)
            t2_body = src[t2_start:t2_end]
            self.assertNotIn("_blitzpy_fast_", t2_body, f"Tier 2 must not use fast math in {fn.__name__}")
            self.assertNotIn("_helper_t3_", t2_body, f"Tier 2 must not call _helper_t3_ in {fn.__name__}")

        # Verify bit-exact / 1e-14 IEEE-754 match when clamped to Tier 2
        cf_fb = self.compiler.compile_function(float_bench)
        cf_fb.set_max_tier(2)
        try:
            self.assertTrue(math.isclose(cf_fb(500), float_bench(500), rel_tol=1e-14))
        finally:
            cf_fb.set_max_tier(3)

        cf_hm = self.compiler.compile_function(helper_math_caller, helper_functions={"helper_exp_sin": helper_exp_sin})
        xs = [0.5, -1.2, 3.7, 0.0]
        self._assert_close_or_same_exc(helper_math_caller, cf_hm, (xs,), rtol=1e-7)
        self._assert_close_or_same_exc(helper_math_caller, cf_hm, ([1e12, 1.0],), rtol=1e-12)

    def test_log_sum_exp_boxed_and_zerocopy_exhaustive(self) -> None:
        rng = random.Random(12345)
        for fn in (log_sum_exp, log_sum_exp_forward):
            cf = self.compiler.compile_function(fn)
            self.assertIn("_blitzpy_fast_online_max_exp_f64", cf.c_source)
            self.assertIn("_blitzpy_fast_online_max_exp_pylist_f64", cf.c_source)

            # Normal sizes across tile & 4-way boundaries
            for n in [0, 1, 2, 3, 4, 5, 7, 16, 63, 64, 65, 83, 84, 255, 256, 257, 1000]:
                xs = [rng.uniform(-10.0, 10.0) for _ in range(n)]
                self._assert_close_or_same_exc(fn, cf, (xs,), rtol=1e-7)
                self._assert_close_or_same_exc(fn, cf, (array("d", xs),), rtol=1e-7)

            # Verify Tier 3 & zero-copy hits on normal input
            cf.reset_stats()
            big = [rng.uniform(-5.0, 5.0) for _ in range(2000)]
            self._assert_close_or_same_exc(fn, cf, (big,), rtol=1e-7)
            self._assert_close_or_same_exc(fn, cf, (array("d", big),), rtol=1e-7)
            st = cf.stats()
            self.assertGreaterEqual(st["tier3_hits"], 2)
            self.assertGreaterEqual(st["zerocopy_hits"], 1)

            # Ascending (triggers running-max rescale repeatedly), descending, constant, mixed int/float
            asc = [float(i) * 0.05 for i in range(500)]
            desc = list(reversed(asc))
            const = [42.0] * 300
            mixed_ints = [1, 2.5, 3, -4, 5.25] * 30
            for data in [asc, desc, const, mixed_ints]:
                self._assert_close_or_same_exc(fn, cf, (data,), rtol=1e-7)
                if data is not mixed_ints:
                    self._assert_close_or_same_exc(fn, cf, (array("d", data),), rtol=1e-7)

            # Extreme magnitudes & wide spreads (> 708 triggering underflow cold path)
            extremes = [
                [1000.0, 1001.0],
                [-1000.0, -999.0],
                [-1000.0, 1000.0],
                [1000.0, -1000.0],
                [-1e300, 1e300],
                [0.0, -750.0, -1000.0] * 40,
                [1000.0 + (i % 5) * 0.25 for i in range(300)],
                [-1000.0 - (i % 5) * 0.25 for i in range(300)],
            ]
            for data in extremes:
                self._assert_close_or_same_exc(fn, cf, (data,), rtol=1e-7)
                self._assert_close_or_same_exc(fn, cf, (array("d", data),), rtol=1e-7)

            # Traps: NaN at beginning/middle/end, +Inf, -Inf, all -Inf, WeirdFloat, str, bigint
            traps = [
                [float("nan"), 1.0],
                [1.0, float("nan")],
                [0.0] * 100 + [float("nan")] + [0.0] * 100,
                [1.0, float("inf")],
                [0.0] * 100 + [float("inf")] + [0.0] * 100,
                [float("-inf"), 0.0],
                [0.0] * 100 + [float("-inf")] + [0.0] * 100,
                [float("-inf"), float("-inf")],
                [WeirdFloat(2.0), 1.0],
                [0.0] * 100 + [WeirdFloat(2.0)] + [0.0] * 100,
                [1.0, "trap"],
                [0.0] * 100 + ["trap"],
                [2**100, 1.0],
                "not_a_list",
            ]
            for data in traps:
                self._assert_close_or_same_exc(fn, cf, (data,), rtol=1e-7)
                if isinstance(data, list) and all(type(x) is float for x in data):
                    self._assert_close_or_same_exc(fn, cf, (array("d", data),), rtol=1e-7)

    def test_float_bench_and_sincos_fusion_and_shared_div(self) -> None:
        cf_fb = self.compiler.compile_function(float_bench)
        self.assertIn("_blitzpy_fast_sincos", cf_fb.c_source)
        self.assertIn("_blitzpy_fast_exp", cf_fb.c_source)
        self.assertIn("_blitzpy_fast_log", cf_fb.c_source)
        for n in [0, 1, 2, 3, 4, 5, 17, 500, 5000]:
            self._assert_close_or_same_exc(float_bench, cf_fb, (n,), rtol=1e-7)
        self._assert_close_or_same_exc(float_bench, cf_fb, (WeirdInt(5),), rtol=1e-7)
        self._assert_close_or_same_exc(float_bench, cf_fb, (5.5,), rtol=1e-7)

        # Fused sincos in both orders (sin-then-cos and cos-then-sin) + huge-angle/Inf/NaN traps
        cf_sc = self.compiler.compile_function(sum_sincos_loop)
        cf_cs = self.compiler.compile_function(sum_cossin_reverse)
        self.assertIn("_blitzpy_fast_sincos", cf_sc.c_source)
        self.assertIn("_blitzpy_fast_sincos", cf_cs.c_source)
        for n, scale in [(0, 0.1), (1, 0.5), (200, 0.01), (10, 1e9), (5, float("inf")), (5, float("nan"))]:
            self._assert_close_or_same_exc(sum_sincos_loop, cf_sc, (n, scale), rtol=1e-7)
            self._assert_close_or_same_exc(sum_cossin_reverse, cf_cs, (n, scale), rtol=1e-7)

        # Shared denominator tuple unpacking (a, b, c = x/r, y/r, z/r) + r=0 / NaN / Inf traps
        cf_sd = self.compiler.compile_function(tuple_shared_div)
        for args in [(1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0, 0.0), (0.0, 0.0, 0.0, 0.0),
                     (1.0, 2.0, 3.0, float("nan")), (1.0, 2.0, 3.0, float("inf"))]:
            self._assert_close_or_same_exc(tuple_shared_div, cf_sd, args, rtol=1e-7)

    def test_standalone_minmax_and_exp_sum_loops(self) -> None:
        # Standalone exp sum loops (unshifted and shifted)
        cf_e1 = self.compiler.compile_function(sum_exp_list)
        cf_e2 = self.compiler.compile_function(sum_exp_shifted)
        self.assertIn("_blitzpy_fast_exp_sum_f64", cf_e1.c_source)
        self.assertIn("_blitzpy_fast_exp_sum_f64", cf_e2.c_source)

        rng = random.Random(7)
        xs = [rng.uniform(-3.0, 3.0) for _ in range(250)]
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, (xs,), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, (array("d", xs),), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, ([],), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, ([-1000.0, 0.0, -800.0] * 10,), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, ([0.0, 800.0],), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_list, cf_e1, ([0.0, float("nan")],), rtol=1e-7)

        self._assert_close_or_same_exc(sum_exp_shifted, cf_e2, (xs, 2.0), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_shifted, cf_e2, (array("d", xs), 2.0), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_shifted, cf_e2, ([1000.0, 1001.0], 1001.0), rtol=1e-7)
        self._assert_close_or_same_exc(sum_exp_shifted, cf_e2, ([1000.0, 1001.0], 0.0), rtol=1e-7)

        # Standalone min/max with post-loop `v` preservation + NaN in every position!
        cf_mx = self.compiler.compile_function(max_with_post_v)
        cf_mn = self.compiler.compile_function(min_forward_list)
        self.assertIn("_blitzpy_fast_minmax_f64", cf_mx.c_source)
        self.assertIn("_blitzpy_fast_minmax_f64", cf_mn.c_source)
        for data in [
            [],
            [3.5],
            [1.0, 5.0, -2.0, 4.0],
            xs,
            [float("nan"), 1.0, 2.0],
            [1.0, float("nan"), 2.0],
            [1.0, 2.0, float("nan")],
            [WeirdFloat(3.0), 1.0],
        ]:
            self._assert_close_or_same_exc(max_with_post_v, cf_mx, (data,), rtol=1e-7)
            self._assert_close_or_same_exc(min_forward_list, cf_mn, (data,), rtol=1e-7)
            if isinstance(data, list) and all(type(x) is float for x in data):
                self._assert_close_or_same_exc(max_with_post_v, cf_mx, (array("d", data),), rtol=1e-7)
                self._assert_close_or_same_exc(min_forward_list, cf_mn, (array("d", data),), rtol=1e-7)

    def test_nbody_energy_soundness_preserved(self) -> None:
        cf_nb = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        cases = [
            TestCase("normal_4", "normal", ([0.0, 1.0, -1.0, 2.0], [0.0, 1.5, 0.5, -1.0], [0.0, 0.5, -0.5, 1.0], [1.0, 2.0, 1.5, 0.5]), float_rtol=1e-7),
            TestCase("nan_trap", "numeric_trap", ([0.0, float("nan")], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
            TestCase("weird_float", "subclass_trap", ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [WeirdFloat(1.0), 2.0])),
        ]
        rep = verify_compiled_function(cf_nb, cases)
        self.assertTrue(rep.all_passed, f"nbody verification failed: {rep}")
        self.assertEqual(rep.disabled_tiers, {})

    def test_c11_portability_and_x86_64_compile(self) -> None:
        """Verify EMIT_C_HELPERS compiles cleanly under -std=c11 -Wall -Wextra -Werror on native & x86_64 AVX2."""
        inc = sysconfig.get_paths()["include"]
        src = (
            "#define PY_SSIZE_T_CLEAN\n"
            "#include <Python.h>\n"
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <math.h>\n"
            "typedef enum { EXEC_OK=0, DEOPT_TYPE=1, DEOPT_OVERFLOW=2, DEOPT_ELEMENT=3, "
            "DEOPT_DICT_SHAPE=4, DEOPT_LENGTH=5, EXEC_PYERR=6, DEOPT_NUMERIC=7 } ExecStatus;\n"
            + opt_simd_math.EMIT_C_HELPERS
            + "\ndouble _probe(double x, const double *xs, Py_ssize_t n, PyObject *lst) {\n"
            "    double s, c, m1, s1, m2, s2, es, mm;\n"
            "    _blitzpy_fast_sincos(x, &s, &c);\n"
            "    _blitzpy_fast_online_max_exp_f64(xs, n, &m1, &s1);\n"
            "    _blitzpy_fast_online_max_exp_pylist_f64(lst, n, &m2, &s2);\n"
            "    _blitzpy_fast_exp_sum_pylist_f64(lst, 0, n, 0.0, &es);\n"
            "    _blitzpy_fast_minmax_pylist_f64(lst, 0, n, 0.0, 1, &mm);\n"
            "    return s + c + _blitzpy_fast_sin(x) + _blitzpy_fast_cos(x) + _blitzpy_fast_exp(x) + _blitzpy_fast_log(x)\n"
            "         + _blitzpy_fast_minmax_f64(xs, 0, n, 0.0, 1) + _blitzpy_fast_exp_sum_f64(xs, 0, n, 0.0)\n"
            "         + m1 + s1 + m2 + s2 + es + mm;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "probe.c"
            o_path = Path(td) / "probe.o"
            c_path.write_text(src, encoding="utf-8")
            targets: list[list[str]] = [[]]
            if platform.system() == "Darwin" and platform.machine() == "arm64":
                targets.append(["-target", "x86_64-apple-macos", "-mavx2"])
            for extra in targets:
                proc = subprocess.run(
                    [
                        "clang", "-std=c11", "-O3", "-fno-math-errno", "-fno-trapping-math",
                        "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        f"-I{inc}", "-c", str(c_path), "-o", str(o_path), *extra,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, f"Compile failed ({extra}):\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
