"""Comprehensive unit, accuracy, trap, concurrency, and portability tests for
Round-2 Optimization A:
  - Multi-core scalar-bound transcendental float loops (`float_bench`)
  - Multi-core zero-copy `log_sum_exp` & standalone `exp_sum` loops
  - Recalibrated flat zero-copy parallel thresholds (`dot_product`, `particle_kinetic_energy`)
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import platform
import random
import subprocess
import sysconfig
import tempfile
import threading
import unittest

from benchmarks.pyperf_suite import (
    dot_product,
    float_bench,
    log_sum_exp,
    particle_kinetic_energy,
)
from pyblitz import PackedRecords, SpeculativeCompiler, opt_parallel, opt_simd_math
from pyblitz.workloads import WeirdFloat, WeirdInt


def _log_sum_exp_forward(xs):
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


def _standalone_exp_sum_with_guard(xs, bias):
    """Non-fused exp_sum loop (early return prevents outer parallel wrapper) to test
    `try_emit_tier3_exp_sum_loop` multi-core dispatch directly."""
    n = len(xs)
    if n == 0:
        return 0.0
    s = 0.0
    for i in range(n):
        s += math.exp(xs[i] - bias)
    return s


def _scalar_log_shifted(n, offset):
    """Scalar-bound transcendental loop that raises ValueError when offset <= 0."""
    total = 0.0
    for i in range(n):
        total += math.log(i + offset)
    return total


def _scalar_poly_sum(n):
    """Scalar-bound non-transcendental float loop (uses flat 65536 threshold)."""
    total = 0.0
    for i in range(n):
        x = i * 0.001
        total += x * x + 0.5 * x
    return total


class _BadLenRecords:
    """Fake PackedRecords with mismatched column lengths for DEOPT_LENGTH testing."""

    def __init__(self, cols: dict[str, array]) -> None:
        self._pyblitz_soa_columns = cols
        self._len = len(next(iter(cols.values())))

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        keys = list(self._pyblitz_soa_columns.keys())
        for i in range(self._len):
            yield {k: self._pyblitz_soa_columns[k][i] for k in keys}


class TestOptParFloatZc(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.cache_dir = Path(cls._tmp.name)
        cls.compiler = SpeculativeCompiler(provider="offline", cache_dir=cls.cache_dir, rebuild=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. Multi-Core Scalar-Bound Transcendental Float Loops (float_bench)
    # ------------------------------------------------------------------

    def test_float_bench_sizes_threshold_and_traps(self) -> None:
        cf = self.compiler.compile_function(float_bench)

        for n in (0, -5, 1, 17, 2047, 2048, 50_000):
            expected = float_bench(n)
            cf.reset_stats()
            got = cf(n)
            st = cf.stats()
            self.assertTrue(
                math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"float_bench({n}): got={got}, expected={expected}",
            )
            self.assertEqual(st["tier3_hits"], 1, f"n={n}: stats={st}")
            if n >= 2048:
                self.assertGreaterEqual(st["parallel_hits"], 1, f"n={n} should parallelize: {st}")
            else:
                self.assertEqual(st["parallel_hits"], 0, f"n={n} should stay sequential: {st}")

        # WeirdInt subclass trap: must reject Tier 3/2 CheckExact and match CPython
        cf.reset_stats()
        w_got = cf(WeirdInt(2500))
        w_exp = float_bench(WeirdInt(2500))
        self.assertTrue(math.isclose(w_got, w_exp, rel_tol=1e-7, abs_tol=1e-12))
        self.assertEqual(cf.stats()["tier3_hits"], 0)
        self.assertGreaterEqual(cf.stats()["deopt_type"], 1)

        # int64 overflow trap (negative huge int completes immediately in Python with 0.0)
        cf.reset_stats()
        ov_got = cf(-(2**80))
        self.assertEqual(ov_got, 0.0)
        self.assertEqual(cf.stats()["tier3_hits"], 0)
        self.assertGreaterEqual(cf.stats()["deopt_overflow"], 1)

        # Non-int type trap
        with self.assertRaises(TypeError):
            cf(3.5)
        with self.assertRaises(TypeError):
            cf("bad")

    def test_scalar_transcendental_nan_domain_trap_and_non_transcendental_threshold(self) -> None:
        # Domain error inside parallel worker slice must propagate NaN -> DEOPT_NUMERIC -> ValueError
        cf_log = self.compiler.compile_function(_scalar_log_shifted)
        cf_log.reset_stats()
        got = cf_log(4096, 1.0)
        exp = _scalar_log_shifted(4096, 1.0)
        self.assertTrue(math.isclose(got, exp, rel_tol=1e-7, abs_tol=1e-12))
        self.assertGreaterEqual(cf_log.stats()["parallel_hits"], 1)

        cf_log.reset_stats()
        with self.assertRaises(ValueError):
            cf_log(4096, -2000.0)  # log(<=0) inside worker slices!
        self.assertGreaterEqual(cf_log.stats()["deopt_numeric"], 1)

        # Non-transcendental scalar loop uses 65536 threshold (stays sequential at 4096, parallel at 70000)
        cf_poly = self.compiler.compile_function(_scalar_poly_sum)
        cf_poly.reset_stats()
        self.assertTrue(math.isclose(cf_poly(4096), _scalar_poly_sum(4096), rel_tol=1e-7))
        self.assertEqual(cf_poly.stats()["parallel_hits"], 0)

        cf_poly.reset_stats()
        self.assertTrue(math.isclose(cf_poly(70_000), _scalar_poly_sum(70_000), rel_tol=1e-7))
        self.assertGreaterEqual(cf_poly.stats()["parallel_hits"], 1)

    # ------------------------------------------------------------------
    # 2. Multi-Core Zero-Copy log_sum_exp & Standalone exp_sum Loops
    # ------------------------------------------------------------------

    def test_log_sum_exp_zc_sizes_shifts_and_traps(self) -> None:
        cf_rev = self.compiler.compile_function(log_sum_exp)
        cf_fwd = self.compiler.compile_function(_log_sum_exp_forward)
        rng = random.Random(2026)

        for label, cf, py_fn in (("reverse", cf_rev, log_sum_exp), ("forward", cf_fwd, _log_sum_exp_forward)):
            for n in (0, 1, 7, 8191, 8192, 100_000):
                xs = array("d", (rng.uniform(-50.0, 50.0) for _ in range(n)))
                expected = py_fn(xs)
                cf.reset_stats()
                got = cf(xs)
                st = cf.stats()
                self.assertTrue(
                    math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                    f"{label} N={n}: got={got}, expected={expected}",
                )
                self.assertEqual(st["tier3_hits"], 1, f"{label} N={n}: {st}")
                self.assertEqual(st["zerocopy_hits"], 1, f"{label} N={n}: {st}")
                if n >= 8192:
                    self.assertGreaterEqual(st["parallel_hits"], 1, f"{label} N={n}: {st}")
                else:
                    self.assertEqual(st["parallel_hits"], 0, f"{label} N={n}: {st}")

        # Extreme shift cases (both small and parallel sizes)
        extreme_inputs = [
            array("d", [1000.0, 1001.0]),
            array("d", [-1000.0, -999.0]),
            array("d", [1000.0, 1001.0] * 5000),
            array("d", [-1000.0, -999.0] * 5000),
            # Wide dynamic range (hi - lo = 1000 > 708 -> block-checked path + cross-slice underflow)
            array("d", [0.0] * 5000 + [1000.0] * 5000),
            array("d", [1000.0] * 5000 + [0.0] * 5000),
            array("d", [-500.0] * 4096 + [500.0] * 4096 + [-1200.0] * 2048),
        ]
        for arr in extreme_inputs:
            expected = log_sum_exp(arr)
            got = cf_rev(arr)
            self.assertTrue(
                math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"extreme len={len(arr)}: got={got}, expected={expected}",
            )

        # NaN / +Inf / -Inf traps at first, middle, and last indices on parallel size N=10_000
        # Interleave a clean call between traps so the adaptive circuit breaker stays active.
        n_trap = 10_000
        clean_arr = array("d", [1.0, 2.0, 3.0])
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            for idx in (0, n_trap // 2, n_trap - 1):
                cf_rev(clean_arr)
                arr = array("d", [1.0] * n_trap)
                arr[idx] = bad_val
                cf_rev.reset_stats()
                got = cf_rev(arr)
                expected = log_sum_exp(arr)
                if math.isnan(expected):
                    self.assertTrue(math.isnan(got), f"val={bad_val} idx={idx}: got={got}")
                else:
                    self.assertTrue(
                        math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                        f"val={bad_val} idx={idx}: got={got}, expected={expected}",
                    )
                self.assertGreaterEqual(cf_rev.stats()["deopt_numeric"], 1)

    def test_standalone_exp_sum_zc_parallel_and_traps(self) -> None:
        cf = self.compiler.compile_function(_standalone_exp_sum_with_guard)
        rng = random.Random(77)

        for n in (0, 1, 7, 8191, 8192, 20_000):
            xs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
            expected = _standalone_exp_sum_with_guard(xs, 1.5)
            cf.reset_stats()
            got = cf(xs, 1.5)
            st = cf.stats()
            self.assertTrue(math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12))
            self.assertEqual(st["tier3_hits"], 1)
            self.assertEqual(st["zerocopy_hits"], 1)
            if n >= 8192:
                self.assertGreaterEqual(st["parallel_hits"], 1, f"n={n}: {st}")
            else:
                self.assertEqual(st["parallel_hits"], 0, f"n={n}: {st}")

        # NaN and OverflowError (>708) traps inside parallel slices
        for idx in (0, 5000, 9999):
            arr_nan = array("d", [0.5] * 10_000)
            arr_nan[idx] = float("nan")
            self.assertTrue(math.isnan(cf(arr_nan, 0.0)))

            arr_ov = array("d", [0.5] * 10_000)
            arr_ov[idx] = 800.0
            with self.assertRaises(OverflowError):
                cf(arr_ov, 0.0)

    # ------------------------------------------------------------------
    # 3. Recalibrated Flat ZC Thresholds (dot_product & particle_ke_soa)
    # ------------------------------------------------------------------

    def test_dot_product_zc_sizes_threshold_and_traps(self) -> None:
        cf = self.compiler.compile_function(dot_product)
        rng = random.Random(101)

        # 2 double* buffers -> threshold = 65536 // 2 = 32768
        for n in (0, 1, 7, 32_767, 32_768, 100_000):
            a = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
            b = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
            expected = dot_product(a, b)
            cf.reset_stats()
            got = cf(a, b)
            st = cf.stats()
            self.assertTrue(
                math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"dot_product N={n}: got={got}, expected={expected}",
            )
            self.assertEqual(st["tier3_hits"], 1)
            self.assertEqual(st["zerocopy_hits"], 1)
            if n >= 32_768:
                self.assertGreaterEqual(st["parallel_hits"], 1, f"N={n}: {st}")
            else:
                self.assertEqual(st["parallel_hits"], 0, f"N={n}: {st}")

        # NaN / Inf traps at first, middle, last on parallel size N=40_000
        # Interleave a clean call between traps so the adaptive circuit breaker stays active.
        n_t = 40_000
        b_ok = array("d", [1.0] * n_t)
        clean_a = array("d", [1.0, 2.0])
        clean_b = array("d", [3.0, 4.0])
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            for idx in (0, n_t // 2, n_t - 1):
                cf(clean_a, clean_b)
                a_bad = array("d", [1.0] * n_t)
                a_bad[idx] = bad_val
                cf.reset_stats()
                got = cf(a_bad, b_ok)
                if math.isnan(bad_val):
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertEqual(got, bad_val)
                self.assertGreaterEqual(cf.stats()["deopt_numeric"], 1)

        # Mismatched lengths: len(b) < len(a) -> IndexError; len(b) > len(a) -> ok
        a_long = array("d", [1.0] * 40_000)
        b_short = array("d", [1.0] * 39_999)
        with self.assertRaises(IndexError):
            cf(a_long, b_short)

        b_longer = array("d", [2.0] * 40_005)
        self.assertTrue(math.isclose(cf(a_long, b_longer), 80_000.0, rel_tol=1e-9))

    def test_particle_ke_soa_sizes_threshold_and_traps(self) -> None:
        cf = self.compiler.compile_function(particle_kinetic_energy)
        rng = random.Random(202)

        # 4 double* columns (mass, vx, vy, vz) -> threshold = 65536 // 4 = 16384
        for n in (0, 1, 7, 16_383, 16_384, 50_000):
            cols = {
                "mass": array("d", (rng.uniform(0.5, 5.0) for _ in range(n))),
                "vx": array("d", (rng.uniform(-10.0, 10.0) for _ in range(n))),
                "vy": array("d", (rng.uniform(-10.0, 10.0) for _ in range(n))),
                "vz": array("d", (rng.uniform(-10.0, 10.0) for _ in range(n))),
            }
            soa = PackedRecords(cols, n)
            expected = sum(
                0.5 * cols["mass"][i] * (cols["vx"][i] ** 2 + cols["vy"][i] ** 2 + cols["vz"][i] ** 2)
                for i in range(n)
            )
            cf.reset_stats()
            got = cf(soa)
            st = cf.stats()
            self.assertTrue(
                math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"particle_ke N={n}: got={got}, expected={expected}",
            )
            self.assertEqual(st["tier3_hits"], 1)
            self.assertEqual(st["zerocopy_hits"], 1)
            if n >= 16_384:
                self.assertGreaterEqual(st["parallel_hits"], 1, f"N={n}: {st}")
            else:
                self.assertEqual(st["parallel_hits"], 0, f"N={n}: {st}")

        # Mismatched SoA column lengths -> DEOPT_LENGTH -> IndexError in Python fallback
        bad_cols = {
            "mass": array("d", [1.0] * 20_000),
            "vx": array("d", [1.0] * 20_000),
            "vy": array("d", [1.0] * 19_999),
            "vz": array("d", [1.0] * 20_000),
        }
        cf.reset_stats()
        with self.assertRaises(IndexError):
            cf(_BadLenRecords(bad_cols))
        self.assertGreaterEqual(cf.stats()["deopt_length"], 1)

        # NaN & +Inf traps at first, middle, last on parallel size N=20_000
        # Interleave a clean call between traps so the adaptive circuit breaker stays active.
        n_t = 20_000
        clean_soa = PackedRecords(
            {
                "mass": array("d", [1.0] * 100),
                "vx": array("d", [1.0] * 100),
                "vy": array("d", [0.0] * 100),
                "vz": array("d", [0.0] * 100),
            },
            100,
        )
        for bad_val in (float("nan"), float("inf")):
            for idx in (0, n_t // 2, n_t - 1):
                cf(clean_soa)
                cols = {
                    "mass": array("d", [1.0] * n_t),
                    "vx": array("d", [1.0] * n_t),
                    "vy": array("d", [1.0] * n_t),
                    "vz": array("d", [1.0] * n_t),
                }
                cols["vx"][idx] = bad_val
                soa = PackedRecords(cols, n_t)
                cf.reset_stats()
                got = cf(soa)
                if math.isnan(bad_val):
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertTrue(math.isinf(got) and got > 0)
                self.assertGreaterEqual(cf.stats()["deopt_numeric"], 1)

        # Boxed WeirdFloat subclass trap still passes cleanly (matches CPython's overridden ops)
        weird_particles = [{"mass": WeirdFloat(2.0), "vx": 3.0, "vy": 4.0, "vz": 0.0}]
        self.assertAlmostEqual(cf(weird_particles), particle_kinetic_energy(weird_particles), places=9)

    # ------------------------------------------------------------------
    # 4. 4-Thread Concurrent Stress Test (Trylock Fallback & Soundness)
    # ------------------------------------------------------------------

    def test_4thread_concurrent_par_float_zc_stress(self) -> None:
        cf_fb = self.compiler.compile_function(float_bench)
        cf_lse = self.compiler.compile_function(log_sum_exp)
        cf_dot = self.compiler.compile_function(dot_product)
        cf_ke = self.compiler.compile_function(particle_kinetic_energy)

        rng = random.Random(999)
        arr_a = array("d", (rng.uniform(-4.0, 4.0) for _ in range(100_000)))
        arr_b = array("d", (rng.uniform(-4.0, 4.0) for _ in range(100_000)))
        lse_arr = array("d", (rng.uniform(-30.0, 30.0) for _ in range(20_000)))
        ke_soa = PackedRecords(
            {
                "mass": array("d", (rng.uniform(0.5, 3.0) for _ in range(50_000))),
                "vx": array("d", (rng.uniform(-5.0, 5.0) for _ in range(50_000))),
                "vy": array("d", (rng.uniform(-5.0, 5.0) for _ in range(50_000))),
                "vz": array("d", (rng.uniform(-5.0, 5.0) for _ in range(50_000))),
            },
            50_000,
        )

        exp_fb = float_bench(10_000)
        exp_lse = log_sum_exp(lse_arr)
        exp_dot = dot_product(arr_a, arr_b)
        exp_ke = cf_ke(ke_soa)

        n_threads = 4
        iters = 12
        barrier = threading.Barrier(n_threads)

        def worker(_tid: int) -> None:
            barrier.wait()
            for _ in range(iters):
                assert math.isclose(cf_fb(10_000), exp_fb, rel_tol=1e-7)
                assert math.isclose(cf_lse(lse_arr), exp_lse, rel_tol=1e-7)
                assert math.isclose(cf_dot(arr_a, arr_b), exp_dot, rel_tol=1e-7)
                assert math.isclose(cf_ke(ke_soa), exp_ke, rel_tol=1e-7)

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

    # ------------------------------------------------------------------
    # 5. C11 -Wall -Wextra -Werror Portability (arm64 + x86_64)
    # ------------------------------------------------------------------

    def test_combined_simd_math_and_spin_pool_c11_werror_portable(self) -> None:
        """Verify EMIT_C_HELPERS + emit_spin_pool_runtime() compile together cleanly
        with -std=c11 -O3 -Wall -Wextra -Werror on native & x86_64 AVX2."""
        inc = sysconfig.get_path("include")
        src = (
            "#include <Python.h>\n"
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <math.h>\n"
            "#include <pthread.h>\n"
            "#include <stdatomic.h>\n"
            f"#define PYBLITZ_MAX_THREADS {opt_parallel.PYBLITZ_MAX_THREADS}\n"
            "typedef enum { EXEC_OK = 0, DEOPT_TYPE = 1, DEOPT_OVERFLOW = 2, "
            "DEOPT_ELEMENT = 3, DEOPT_DICT_SHAPE = 4, DEOPT_LENGTH = 5, "
            "EXEC_PYERR = 6, DEOPT_NUMERIC = 7 } ExecStatus;\n"
            + opt_simd_math.EMIT_C_HELPERS
            + "\n"
            + opt_parallel.emit_spin_pool_runtime()
            + "\nvoid _pyblitz_ref(void) {\n"
            + "    (void)_pyblitz_fast_sin;\n"
            + "    (void)_pyblitz_fast_cos;\n"
            + "    (void)_pyblitz_fast_sincos;\n"
            + "    (void)_pyblitz_fast_log;\n"
            + "    (void)_pyblitz_fast_exp;\n"
            + "    (void)_pyblitz_fast_exp_sum_f64;\n"
            + "    (void)_pyblitz_fast_exp_sum_pylist_f64;\n"
            + "    (void)_pyblitz_fast_minmax_f64;\n"
            + "    (void)_pyblitz_fast_minmax_pylist_f64;\n"
            + "    (void)_pyblitz_fast_online_max_exp_f64;\n"
            + "    (void)_pyblitz_fast_online_max_exp_pylist_f64;\n"
            + "    (void)_pyblitz_pool_run;\n"
            + "    (void)_pyblitz_exp_sum_par_trampoline;\n"
            + "    (void)_pyblitz_online_lse_par_trampoline;\n"
            + "}\n"
        )
        cfile = self.cache_dir / "combined_par_simd_check.c"
        cfile.write_text(src)

        # Native strict C11 syntax + warning check
        subprocess.run(
            [
                "clang", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                "-fsyntax-only", f"-I{inc}", str(cfile),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # Cross-arch x86_64 AVX2 check on macOS
        if platform.system() == "Darwin":
            subprocess.run(
                [
                    "clang", "-target", "x86_64-apple-macos", "-mavx2", "-mfma",
                    "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-fsyntax-only", f"-I{inc}", str(cfile),
                ],
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()
