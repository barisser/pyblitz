"""Comprehensive unit, soundness, overflow-trap, and concurrency tests for
Optimization 1: Wait-Free Spin-Then-Park Worker Pool + Dynamic Core Sizing +
Integer & Multi-Loop Parallel Reductions.
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
import subprocess
import tempfile
import threading
import unittest

from blitzpy import opt_parallel

from benchmarks.pyperf_suite import (
    dot_product,
    inv_dist,
    mandelbrot_count,
    nbody_energy,
    spectral_norm_AtAv_norm,
    spectral_norm_eval_A,
    sum_squares_range,
)
from blitzpy import SpeculativeCompiler
from blitzpy.static_analyzer import analyze_function
from blitzpy.workloads import WeirdFloat, WeirdInt


def _sum_grid_scaled(rows, cols, val):
    total = 0
    for i in range(rows):
        for j in range(cols):
            total += val + i + j
    return total


def _sum_grid_alt_sign(rows, cols, big):
    total = 0
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                total += big
            else:
                total += -big
    return total


def _sum_grid_div_trap(rows, cols, divisor_shift):
    total = 0
    for i in range(rows):
        for j in range(cols):
            total += 100 // (i - divisor_shift)
    return total


def _outer_break_int(rows, cols):
    total = 0
    for i in range(rows):
        if i == 10:
            break
        for j in range(cols):
            total += 1
    return total


def _loop_carried_local_int(rows, cols):
    total = 0
    for i in range(rows):
        if i == 0:
            carry = 7
        for j in range(cols):
            total += carry
    return total


def _pre_loop_early_return_int(rows, cols):
    if rows == 20:
        return 42
    total = 0
    for i in range(rows):
        for j in range(cols):
            total += 1
    return total


def _inner_return_int(rows, cols):
    total = 0
    for i in range(rows):
        for j in range(cols):
            if i == 5 and j == 2:
                return total
            total += 1
    return total


class TestOptSpinPool(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(provider="offline", cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. Static Analysis Soundness for Integer & Float Parallel Detection
    # ------------------------------------------------------------------

    def test_static_analyzer_parallel_detection_and_rejections(self) -> None:
        self.assertEqual(analyze_function(mandelbrot_count).parallel_reduction_var, "count")
        self.assertEqual(analyze_function(_sum_grid_scaled).parallel_reduction_var, "total")
        self.assertEqual(
            analyze_function(nbody_energy, module_functions={"inv_dist"}).parallel_reduction_var,
            "total",
        )

        # Unsafe patterns MUST be rejected statically
        self.assertIsNone(analyze_function(_outer_break_int).parallel_reduction_var)
        self.assertIsNone(analyze_function(_loop_carried_local_int).parallel_reduction_var)
        self.assertIsNone(analyze_function(_pre_loop_early_return_int).parallel_reduction_var)
        self.assertIsNone(analyze_function(_inner_return_int).parallel_reduction_var)

        # Verify rejected functions still compile and execute identically to CPython
        cf_ob = self.compiler.compile_function(_outer_break_int)
        self.assertEqual(cf_ob(30, 5), _outer_break_int(30, 5))

        cf_er = self.compiler.compile_function(_pre_loop_early_return_int)
        self.assertEqual(cf_er(20, 5), 42)
        self.assertEqual(cf_er(25, 5), 125)

    def test_sum_squares_range_stays_sequential(self) -> None:
        """Single-level O(1) int128-proven loops like sum_squares_range must not dispatch to pool."""
        cf_sq = self.compiler.compile_function(sum_squares_range)
        cf_sq.reset_stats()
        self.assertEqual(cf_sq(0, 200_000), sum_squares_range(0, 200_000))
        st = cf_sq.stats()
        self.assertEqual(st["tier2_hits"], 1)
        self.assertEqual(st["parallel_hits"], 0)

    # ------------------------------------------------------------------
    # 2. Mandelbrot Count (Tier 2 Exact Integer Parallel)
    # ------------------------------------------------------------------

    def test_mandelbrot_count_sizes_and_traps(self) -> None:
        cf = self.compiler.compile_function(mandelbrot_count)
        cf.reset_stats()

        # Edge & zero/negative bounds + below threshold (< 16)
        small_cases = [
            (0, 0, 10),
            (10, 0, 10),
            (0, 20, 10),
            (20, 20, 0),
            (-5, 20, 10),
            (20, -5, 10),
            (20, 20, -3),
            (1, 1, 10),
            (7, 7, 25),
            (15, 15, 30),
        ]
        for args in small_cases:
            self.assertEqual(cf(*args), mandelbrot_count(*args), f"Failed on {args}")
        # Only (0, 20, 10), (20, 20, 0), (-5, 20, 10), (20, 20, -3) have height >= 16
        st_small = cf.stats()
        self.assertEqual(st_small["tier2_hits"], len(small_cases))

        # Parallel sizes (>= 16)
        cf.reset_stats()
        par_cases = [(16, 16, 30), (32, 32, 40), (80, 60, 50), (128, 128, 25)]
        for args in par_cases:
            self.assertEqual(cf(*args), mandelbrot_count(*args), f"Failed on {args}")
        st_par = cf.stats()
        self.assertEqual(st_par["tier2_hits"], len(par_cases))
        self.assertEqual(st_par["parallel_hits"], len(par_cases))

        # Below-threshold check: height=15 must NOT trigger parallel_hits
        cf.reset_stats()
        self.assertEqual(cf(40, 15, 30), mandelbrot_count(40, 15, 30))
        self.assertEqual(cf.stats()["parallel_hits"], 0)

        # Subclass & type & overflow traps
        self.assertEqual(cf(WeirdInt(4), 4, 10), mandelbrot_count(WeirdInt(4), 4, 10))
        self.assertEqual(cf(4, WeirdInt(20), 10), mandelbrot_count(4, WeirdInt(20), 10))
        with self.assertRaises(TypeError):
            cf(4.5, 20, 10)
        with self.assertRaises(TypeError):
            cf("bad", 20, 10)

    # ------------------------------------------------------------------
    # 3. Spectral Norm AtAv (Multi-Loop Tier 3 Parallel Map + Multi-Reduce)
    # ------------------------------------------------------------------

    def test_spectral_norm_sizes_and_traps(self) -> None:
        cf = self.compiler.compile_function(
            spectral_norm_AtAv_norm,
            helper_functions={"spectral_norm_eval_A": spectral_norm_eval_A},
        )
        rng = random.Random(123)

        # Empty, N=1, N=7, N=127 (seq), N=128 (par stack), N=200 (par stack), N=350 (par heap > 256)
        for n in (0, 1, 7, 127, 128, 200, 350):
            u_list = [rng.uniform(0.1, 2.0) for _ in range(n)]
            u_arr = array("d", u_list)
            expected = spectral_norm_AtAv_norm(u_list)

            cf.reset_stats()
            got_list = cf(u_list)
            st_list = cf.stats()
            self.assertTrue(
                math.isclose(got_list, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"N={n} boxed: {got_list} != {expected}",
            )
            self.assertEqual(st_list["tier3_hits"], 1)
            if n >= 128:
                # Two parallel loops (map + multi-reduce)
                self.assertEqual(st_list["parallel_hits"], 2)
            else:
                self.assertEqual(st_list["parallel_hits"], 0)

            cf.reset_stats()
            got_arr = cf(u_arr)
            st_arr = cf.stats()
            self.assertTrue(
                math.isclose(got_arr, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"N={n} zc: {got_arr} != {expected}",
            )
            self.assertEqual(st_arr["tier3_hits"], 1)
            self.assertEqual(st_arr["zerocopy_hits"], 1)
            if n >= 128:
                self.assertEqual(st_arr["parallel_hits"], 2)

        # Early zero-norm branch on stack (N=200) and heap (N=300) buffers
        for n in (200, 300):
            zeros = [0.0] * n
            self.assertEqual(cf(zeros), 0.0)
            self.assertEqual(cf(array("d", zeros)), 0.0)

        # NaN traps (both stack N=200 and heap N=300 -> must deopt cleanly with zero leaks!)
        for n in (2, 200, 300):
            bad = [1.0] * n
            bad[n // 2] = float("nan")
            self.assertTrue(math.isnan(cf(bad)))
            self.assertTrue(math.isnan(cf(array("d", bad))))

        # Subclass & mixed-type traps above threshold
        weird = [WeirdFloat(1.0)] + [1.0] * 149
        self.assertAlmostEqual(cf(weird), spectral_norm_AtAv_norm(weird), places=7)

        mixed = [1.0] * 149 + ["bad"]
        with self.assertRaises(TypeError):
            cf(mixed)

    # ------------------------------------------------------------------
    # 4. N-Body Energy (Lowered Threshold 128 + Dynamic Spin-Pool)
    # ------------------------------------------------------------------

    def test_nbody_energy_sizes_and_traps(self) -> None:
        cf = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        rng = random.Random(99)

        for n in (0, 1, 7, 127, 128, 350, 1000):
            xs = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            ys = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            zs = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            ms = [rng.uniform(0.5, 2.0) for _ in range(n)]
            expected = nbody_energy(xs, ys, zs, ms)

            cf.reset_stats()
            got_b = cf(xs, ys, zs, ms)
            self.assertTrue(math.isclose(got_b, expected, rel_tol=1e-7, abs_tol=1e-12))
            self.assertEqual(cf.stats()["tier3_hits"], 1)
            self.assertEqual(cf.stats()["parallel_hits"], 1 if n >= 128 else 0)

            cf.reset_stats()
            got_z = cf(array("d", xs), array("d", ys), array("d", zs), array("d", ms))
            self.assertTrue(math.isclose(got_z, expected, rel_tol=1e-7, abs_tol=1e-12))
            self.assertEqual(cf.stats()["zerocopy_hits"], 1)
            self.assertEqual(cf.stats()["parallel_hits"], 1 if n >= 128 else 0)

        # NaN, WeirdFloat, mixed-type traps at N=150 (parallel size)
        xs = [1.0] * 150
        ys = [2.0] * 150
        zs = [3.0] * 150
        ms = [1.0] * 150
        xs_nan = list(xs)
        xs_nan[75] = float("nan")
        self.assertTrue(math.isnan(cf(xs_nan, ys, zs, ms)))

        ms_weird = [WeirdFloat(1.0)] + [1.0] * 149
        self.assertTrue(
            math.isclose(cf(xs, ys, zs, ms_weird), nbody_energy(xs, ys, zs, ms_weird), rel_tol=1e-7)
        )

        xs_bad = list(xs)
        xs_bad[100] = "trap"
        with self.assertRaises(TypeError):
            cf(xs_bad, ys, zs, ms)

    # ------------------------------------------------------------------
    # 5. Tier 2 Integer Parallel Overflow & Numeric Deopt Traps
    # ------------------------------------------------------------------

    def test_tier2_parallel_int_worker_and_combine_overflow(self) -> None:
        cf = self.compiler.compile_function(_sum_grid_scaled)

        # Normal parallel execution (fits in int64; depth-2 threshold is 48)
        cf.reset_stats()
        self.assertEqual(cf(64, 10, 100), _sum_grid_scaled(64, 10, 100))
        self.assertEqual(cf.stats()["tier2_hits"], 1)
        self.assertEqual(cf.stats()["parallel_hits"], 1)

        # Edge cases: empty / negative / small
        for args in [(0, 10, 5), (-4, 10, 5), (32, 0, 5), (1, 1, 5), (7, 3, 5)]:
            self.assertEqual(cf(*args), _sum_grid_scaled(*args))

        # Overflow INSIDE worker slice -> must return DEOPT_OVERFLOW and compute exact Python bigint!
        cf.reset_stats()
        big_slice = 2**61
        expected_slice_ov = _sum_grid_scaled(64, 8, big_slice)
        self.assertEqual(cf(64, 8, big_slice), expected_slice_ov)
        self.assertGreaterEqual(cf.stats()["deopt_overflow"], 1)

        # Overflow during FINAL partial combination across threads (each chunk fits in int64!)
        cf.reset_stats()
        big_combine = (2**63 - 1) // 20  # 64 rows * 1 col * (INT64_MAX // 20) > INT64_MAX
        expected_comb_ov = _sum_grid_scaled(64, 1, big_combine)
        self.assertEqual(cf(64, 1, big_combine), expected_comb_ov)
        self.assertGreaterEqual(cf.stats()["deopt_overflow"], 1)

        # Negative overflow (INT64_MIN underflow)
        cf.reset_stats()
        neg_big = -(2**61)
        self.assertEqual(cf(64, 8, neg_big), _sum_grid_scaled(64, 8, neg_big))
        self.assertGreaterEqual(cf.stats()["deopt_overflow"], 1)

        # Alternating +INT64_MAX / -INT64_MAX canceling across slices -> exact 0 (via deopt or exact int64)
        cf_alt = self.compiler.compile_function(_sum_grid_alt_sign)
        self.assertEqual(cf_alt(64, 4, 2**62), _sum_grid_alt_sign(64, 4, 2**62))
        self.assertEqual(cf_alt(64, 4, 2**62), 0)

        # Worker slice ZeroDivisionError propagation
        cf_div = self.compiler.compile_function(_sum_grid_div_trap)
        self.assertEqual(cf_div(64, 4, -5), _sum_grid_div_trap(64, 4, -5))
        with self.assertRaises(ZeroDivisionError):
            cf_div(64, 4, 10)  # triggers div-by-zero inside slice containing i=10!

    # ------------------------------------------------------------------
    # 6. Multi-Threaded Stress Test (8 Python Threads, Trylock Fallback)
    # ------------------------------------------------------------------

    def test_8thread_concurrent_spinpool_stress_and_trylock(self) -> None:
        """8 Python threads concurrently hammer parallel Tier 2 & Tier 3 kernels + overflow traps."""
        cf_mb = self.compiler.compile_function(mandelbrot_count)
        cf_spec = self.compiler.compile_function(
            spectral_norm_AtAv_norm,
            helper_functions={"spectral_norm_eval_A": spectral_norm_eval_A},
        )
        cf_nb = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        cf_dot = self.compiler.compile_function(dot_product)
        cf_grid = self.compiler.compile_function(_sum_grid_scaled)

        rng = random.Random(2026)
        spec_arr = array("d", (1.0 + 0.01 * (i % 7) for i in range(200)))
        nb_xs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(350)))
        nb_ys = array("d", (rng.uniform(-5.0, 5.0) for _ in range(350)))
        nb_zs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(350)))
        nb_ms = array("d", (rng.uniform(0.5, 2.0) for _ in range(350)))
        dot_a = array("d", (rng.uniform(-3.0, 3.0) for _ in range(150_000)))
        dot_b = array("d", (rng.uniform(-3.0, 3.0) for _ in range(150_000)))

        exp_mb = mandelbrot_count(80, 60, 50)
        exp_spec = spectral_norm_AtAv_norm(spec_arr)
        exp_nb = nbody_energy(nb_xs, nb_ys, nb_zs, nb_ms)
        exp_dot = dot_product(dot_a, dot_b)
        exp_grid_ok = _sum_grid_scaled(32, 8, 100)
        exp_grid_ov = _sum_grid_scaled(32, 8, 2**61)

        n_threads = 8
        iters = 15
        barrier = threading.Barrier(n_threads)

        def worker(tid: int) -> None:
            barrier.wait()
            for j in range(iters):
                assert cf_mb(80, 60, 50) == exp_mb
                assert math.isclose(cf_spec(spec_arr), exp_spec, rel_tol=1e-7)
                assert math.isclose(cf_nb(nb_xs, nb_ys, nb_zs, nb_ms), exp_nb, rel_tol=1e-7)
                assert math.isclose(cf_dot(dot_a, dot_b), exp_dot, rel_tol=1e-7)
                if (tid + j) % 3 == 0:
                    assert cf_grid(32, 8, 2**61) == exp_grid_ov
                else:
                    assert cf_grid(32, 8, 100) == exp_grid_ok

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

        self.assertGreaterEqual(cf_mb.stats()["parallel_hits"], n_threads * iters)
        self.assertGreaterEqual(cf_spec.stats()["parallel_hits"], 2 * n_threads * iters)
        self.assertGreaterEqual(cf_nb.stats()["parallel_hits"], n_threads * iters)
        self.assertGreaterEqual(cf_dot.stats()["parallel_hits"], n_threads * iters)

    def test_process_wide_shared_spin_pool_capsule_and_contention_recovery(self) -> None:
        """Multiple compiled parallel modules share one PyCapsule pool and recover after MT contention."""
        import sys
        import time

        cf_nb = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        cf_mb = self.compiler.compile_function(mandelbrot_count)
        self.assertIn("_blitzpy_shared_spin_pool_v1", cf_nb.c_source or "")
        self.assertIn("_blitzpy_shared_spin_pool_v1", cf_mb.c_source or "")
        self.assertTrue(hasattr(sys, "_blitzpy_shared_spin_pool_v1"))

        # Verify both modules execute cleanly on the shared pool
        self.assertEqual(cf_mb(80, 60, 50), mandelbrot_count(80, 60, 50))
        rng = random.Random(99)
        xs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(200)))
        ys = array("d", (rng.uniform(-5.0, 5.0) for _ in range(200)))
        zs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(200)))
        ms = array("d", (rng.uniform(0.5, 2.0) for _ in range(200)))
        self.assertAlmostEqual(cf_nb(xs, ys, zs, ms), nbody_energy(xs, ys, zs, ms), places=6)

        # Trigger contention via 4 threads, then wait >1ms and confirm single-threaded parallel resumes
        a = array("d", (rng.uniform(-1.0, 1.0) for _ in range(50_000)))
        b = array("d", (rng.uniform(-1.0, 1.0) for _ in range(50_000)))
        cf_dot = self.compiler.compile_function(dot_product)
        expected_dot = dot_product(a, b)
        with ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(ex.map(lambda _: [cf_dot(a, b) for _ in range(8)], range(4)))
        for batch in outs:
            for val in batch:
                self.assertAlmostEqual(val, expected_dot, places=4)

        time.sleep(0.005)
        cf_dot.reset_stats()
        self.assertAlmostEqual(cf_dot(a, b), expected_dot, places=4)
        self.assertGreaterEqual(cf_dot.stats()["parallel_hits"], 1)

    def test_spin_pool_runtime_c11_werror_portable(self) -> None:
        """Verify emitted spin-pool C11 compiles cleanly with -Wall -Wextra -Werror."""
        src = (
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "#include <pthread.h>\n"
            "#include <stdatomic.h>\n"
            f"#define BLITZPY_MAX_THREADS {opt_parallel.BLITZPY_MAX_THREADS}\n"
            + opt_parallel.emit_spin_pool_runtime()
            + "\nvoid _blitzpy_ref(void) { (void)_blitzpy_pool_run; }\n"
        )
        cfile = self.cache_dir / "pool_check.c"
        cfile.write_text(src)
        subprocess.run(
            ["clang", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(cfile)],
            check=True,
            capture_output=True,
            text=True,
        )


if __name__ == "__main__":
    unittest.main()
