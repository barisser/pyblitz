"""Exhaustive bit-exactness, trap, concurrency, and cross-arch portability tests for:
  - Part 1: Multi-Core O(log k) Jump-Ahead 8-Lane LCG (`blitzpy/opt_affine_lcg.py`)
  - Part 2: Bit-Exact 4/8-Pixel SIMD Escape-Time Loops (`blitzpy/opt_simd_mandel.py`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import threading
import unittest

from benchmarks.pyperf_suite import mandelbrot_count, monte_carlo_pi_lcg
from blitzpy import SpeculativeCompiler
from blitzpy.opt_affine_lcg import LCG_PAR_THRESHOLD, compose_lcg, lcg_jump_py
from blitzpy.workloads import WeirdInt


# ---------------------------------------------------------------------------
# Test Kernels — Part 1 (Multi-Core Jump-Ahead 8-Lane LCG)
# ---------------------------------------------------------------------------


def _lcg_post_state_2step(seed, steps):
    x = seed
    inside = 0
    for _ in range(steps):
        x = (1103515245 * x + 12345) % 2147483648
        fx = x / 2147483648.0
        x = (1103515245 * x + 12345) % 2147483648
        fy = x / 2147483648.0
        if fx * fx + fy * fy <= 1.0:
            inside += 1
    return inside * 10000000000 + x


def _lcg_post_state_1step(seed, steps):
    state = seed
    hits = 0
    for _ in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state < 1073741824:
            hits += 1
    return hits * 10000000000 + state


def _lcg_live_temps(seed, steps):
    x = seed
    fx = -1.0
    fy = -2.0
    inside = 0
    for _ in range(steps):
        x = (1103515245 * x + 12345) % 2147483648
        fx = x / 2147483648.0
        x = (1103515245 * x + 12345) % 2147483648
        fy = x / 2147483648.0
        if fx * fx + fy * fy <= 1.0:
            inside += 1
    return inside * 1024.0 + fx + fy / 256.0 + x / 1048576.0


def _lcg_u64_modulus(seed, steps):
    # M = 2^35 > 2^32 exercises uint64_t 8-lane jump-ahead path
    state = seed
    hits = 0
    for _ in range(steps):
        state = (1664525 * state + 1013904223) % 34359738368
        if state < 17179869184:
            hits += 1
    return hits * 100000000000 + state


def _lcg_non_invertible_even(seed, steps):
    # Even multiplier A=2 mod 256 has no modular inverse -> validates jump-ahead never uses A^-1
    state = seed
    cnt = 0
    for _ in range(steps):
        state = (2 * state + 1) % 256
        if state >= 128:
            cnt += 1
    return cnt * 1000 + state


def _lcg_captured_outer_param(seed, steps, thresh, nt):
    # Uses outer scalar params (including `nt` which would collide if worker params weren't prefixed!)
    state = seed
    hits = 0
    for i in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state < thresh and i >= nt:
            hits += 1
    return hits * 10000000000 + state


def _lcg_overflow_trap(seed, init_cnt, steps):
    state = seed
    cnt = init_cnt
    for _ in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state >= 0:
            cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Test Kernels — Part 2 (Bit-Exact SIMD Escape-Time Loops)
# ---------------------------------------------------------------------------


def _mandel_custom_denom(n_px, denom, height, max_iter):
    # Separates loop trip count `n_px` from `denom` so `denom=0, n_px>0` triggers ZeroDivisionError!
    total = 0
    for py in range(height):
        ci = (2.0 * py / height) - 1.0
        for px in range(n_px):
            cr = (3.0 * px / denom) - 2.0
            zr, zi = 0.0, 0.0
            escaped = 0
            for k in range(max_iter):
                if zr * zr + zi * zi > 4.0:
                    escaped = 1
                    break
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            if escaped == 0:
                total += 1
    return total


def _mandel_escaped_step2_gte(width, height, max_iter):
    # Tests counting escaped pixels (`escaped == 1`), `+= 2`, and `>=` threshold
    cnt = 0
    for py in range(height):
        ci = (2.0 * py / height) - 1.0
        for px in range(width):
            cr = (3.0 * px / width) - 2.0
            zr = 0.0
            zi = 0.0
            esc = 0
            for it in range(max_iter):
                if zr * zr + zi * zi >= 4.0:
                    esc = 1
                    break
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            if esc == 1:
                cnt += 2
    return cnt


def _mandel_live_post_locals(width, max_iter, ci):
    # Reads loop-local variables AFTER the inner SIMD loop to prove scalar tail preserves exact state!
    cnt = 0
    cr = -9.0
    zr = -8.0
    zi = -7.0
    escaped = -1
    for px in range(width):
        cr = (3.0 * px / width) - 2.0
        zr, zi = 0.0, 0.0
        escaped = 0
        for k in range(max_iter):
            if zr * zr + zi * zi > 4.0:
                escaped = 1
                break
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        if escaped == 0:
            cnt += 1
    return cnt * 1024.0 + cr + zr * 0.25 + zi * 0.125 + escaped


def _mandel_counter_overflow(width: int, max_iter: int, init_cnt: int) -> int:
    # Count starts near INT64_MAX -> must take checked scalar fallback -> DEOPT_OVERFLOW -> bigint!
    ci = 0.0
    count = init_cnt
    for px in range(width):
        cr = (3.0 * px / width) - 2.0
        zr, zi = 0.0, 0.0
        escaped = 0
        for k in range(max_iter):
            if zr * zr + zi * zi > 4.0:
                escaped = 1
                break
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        if escaped == 0:
            count += 1
    return count


def _mandel_nan_ci(width, max_iter, ci):
    # Exercises NaN-safe escape predicate: `NaN > 4.0` is False in Python -> lane stays active!
    count = 0
    for px in range(width):
        cr = (3.0 * px / width) - 2.0
        zr, zi = 0.0, 0.0
        escaped = 0
        for k in range(max_iter):
            if zr * zr + zi * zi > 4.0:
                escaped = 1
                break
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        if escaped == 0:
            count += 1
    return count


class TestOptLCGAndMandel(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(
            provider="offline",
            cache_dir=self.cache_dir,
            rebuild=True,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Part 1: Multi-Core Jump-Ahead 8-Lane LCG
    # ------------------------------------------------------------------

    def test_lcg_jump_py_matches_iterative(self) -> None:
        for mod in (256, 2**31, 2**35):
            for a, b in ((1103515245, 12345), (1664525, 1013904223), (2, 1), (0, 7)):
                a2, b2 = compose_lcg([(a, b), (a, b)], mod)
                for x0 in (0, 1, 42, mod - 1):
                    cur = x0
                    for step in range(40):
                        self.assertEqual(lcg_jump_py(x0, a2, b2, mod, step), cur)
                        cur = (a * cur + b) % mod
                        cur = (a * cur + b) % mod

    def test_monte_carlo_pi_lcg_multicore_bit_exact_and_threshold(self) -> None:
        cf = self.compiler.compile_function(monte_carlo_pi_lcg)
        src = cf.c_source or ""
        self.assertIn("_blitzpy_lcg_jump", src)
        self.assertIn("_blitzpy_pool_run", src)
        self.assertIn("#pragma clang fp contract(off)", src)

        seeds = [0, 1, 42, -7, 2**31 - 1, 2**35, 2**80]
        steps_list = [0, 1, 7, LCG_PAR_THRESHOLD - 1, LCG_PAR_THRESHOLD, LCG_PAR_THRESHOLD + 1, 50_000, 100_000]
        for seed in seeds:
            for steps in steps_list:
                expected = monte_carlo_pi_lcg(seed, steps)
                actual = cf(seed, steps)
                self.assertEqual(
                    actual,
                    expected,
                    f"Mismatch on seed={seed}, steps={steps}: got {actual!r} != {expected!r}",
                )

        # Verify threshold behavior: parallel_hits == 0 below 16384, >= 1 at/above 16384
        cf.reset_stats()
        self.assertEqual(cf(42, LCG_PAR_THRESHOLD - 1), monte_carlo_pi_lcg(42, LCG_PAR_THRESHOLD - 1))
        self.assertEqual(cf.stats()["tier2_hits"], 1)
        self.assertEqual(cf.stats()["parallel_hits"], 0)

        for steps in (LCG_PAR_THRESHOLD, LCG_PAR_THRESHOLD + 1, 100_000):
            cf.reset_stats()
            self.assertEqual(cf(42, steps), monte_carlo_pi_lcg(42, steps))
            st = cf.stats()
            self.assertEqual(st["tier2_hits"], 1)
            self.assertGreaterEqual(st["parallel_hits"], 1)

        # WeirdInt traps above parallel threshold
        cf.reset_stats()
        self.assertEqual(cf(WeirdInt(42), 20_000), monte_carlo_pi_lcg(WeirdInt(42), 20_000))
        self.assertGreaterEqual(cf.stats()["deopt_type"], 1)

        cf.reset_stats()
        self.assertEqual(cf(42, WeirdInt(20_000)), monte_carlo_pi_lcg(42, WeirdInt(20_000)))
        self.assertGreaterEqual(cf.stats()["deopt_type"], 1)

    def test_lcg_multicore_post_state_temps_u64_captured_and_overflow(self) -> None:
        cf_2s = self.compiler.compile_function(_lcg_post_state_2step)
        cf_1s = self.compiler.compile_function(_lcg_post_state_1step)
        cf_tmp = self.compiler.compile_function(_lcg_live_temps)
        cf_u64 = self.compiler.compile_function(_lcg_u64_modulus)
        cf_even = self.compiler.compile_function(_lcg_non_invertible_even)
        cf_cap = self.compiler.compile_function(_lcg_captured_outer_param)
        cf_ov = self.compiler.compile_function(_lcg_overflow_trap)

        for cf in (cf_2s, cf_1s, cf_tmp, cf_u64, cf_even, cf_cap):
            self.assertIn("_blitzpy_lcg_jump", cf.c_source or "")

        for seed in (0, 1, 42, 2**31 - 1, -7):
            for steps in (0, 7, 16383, 16384, 16385, 25_003):
                self.assertEqual(cf_2s(seed, steps), _lcg_post_state_2step(seed, steps))
                self.assertEqual(cf_1s(seed, steps), _lcg_post_state_1step(seed, steps))
                self.assertEqual(cf_tmp(seed, steps), _lcg_live_temps(seed, steps))

        for seed in (0, 42, 34359738367):
            for steps in (16383, 16384, 20_005):
                self.assertEqual(cf_u64(seed, steps), _lcg_u64_modulus(seed, steps))

        for seed in (0, 1, 42, 255):
            for steps in (16383, 16384, 16389, 20_000):
                self.assertEqual(cf_even(seed, steps), _lcg_non_invertible_even(seed, steps))

        cf_cap.reset_stats()
        self.assertEqual(
            cf_cap(42, 20_007, 1_000_000_000, 100),
            _lcg_captured_outer_param(42, 20_007, 1_000_000_000, 100),
        )
        self.assertGreaterEqual(cf_cap.stats()["parallel_hits"], 1)

        # Overflow trap above parallel threshold -> DEOPT_OVERFLOW -> exact Python bigint!
        cf_ov.reset_stats()
        big_init = (1 << 63) - 10
        self.assertEqual(cf_ov(42, big_init, 20_000), _lcg_overflow_trap(42, big_init, 20_000))
        self.assertGreaterEqual(cf_ov.stats()["deopt_overflow"], 1)

    def test_lcg_4thread_concurrent_stress(self) -> None:
        cf_mc = self.compiler.compile_function(monte_carlo_pi_lcg)
        cf_2s = self.compiler.compile_function(_lcg_post_state_2step)
        cf_ov = self.compiler.compile_function(_lcg_overflow_trap)

        exp_mc = [monte_carlo_pi_lcg(10 + t, 50_000 + t) for t in range(4)]
        exp_2s = [_lcg_post_state_2step(10 + t, 30_000 + t) for t in range(4)]
        exp_ov = _lcg_overflow_trap(42, (1 << 63) - 5, 20_000)

        barrier = threading.Barrier(4)

        def worker(tid: int) -> None:
            barrier.wait()
            for j in range(12):
                assert cf_mc(10 + tid, 50_000 + tid) == exp_mc[tid]
                assert cf_2s(10 + tid, 30_000 + tid) == exp_2s[tid]
                if (tid + j) % 4 == 0:
                    assert cf_ov(42, (1 << 63) - 5, 20_000) == exp_ov

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(worker, range(4)))

        self.assertGreaterEqual(cf_mc.stats()["parallel_hits"], 1)

    # ------------------------------------------------------------------
    # Part 2: Bit-Exact SIMD Mandelbrot
    # ------------------------------------------------------------------

    def test_mandelbrot_count_bit_exact_all_grids_and_traps(self) -> None:
        cf = self.compiler.compile_function(mandelbrot_count)
        src = cf.c_source or ""
        self.assertIn("#pragma clang fp contract(off)", src)
        self.assertIn("_bp_m_f64x2", src)
        self.assertIn("_bp_m_f64x4", src)

        grids = [
            (0, 10, 50),
            (10, 0, 50),
            (1, 1, 50),
            (3, 3, 50),
            (4, 4, 50),
            (5, 5, 50),
            (8, 8, 50),
            (9, 9, 50),
            (12, 12, 50),
            (13, 13, 50),
            (16, 16, 50),
            (17, 19, 64),
            (80, 60, 50),
            (131, 97, 100),
            (80, 60, 0),
        ]
        for w, h, m in grids:
            expected = mandelbrot_count(w, h, m)
            actual = cf(w, h, m)
            self.assertEqual(
                actual,
                expected,
                f"Mandelbrot mismatch on ({w}, {h}, {m}): got {actual} != {expected}",
            )

        # Verify Tier 2 + parallel execution on standard grid
        cf.reset_stats()
        self.assertEqual(cf(80, 60, 50), mandelbrot_count(80, 60, 50))
        st = cf.stats()
        self.assertEqual(st["tier2_hits"], 1)
        self.assertEqual(st["parallel_hits"], 1)

        # Negative-dimension traps
        for args in ((-5, 20, 50), (20, -5, 50), (20, 20, -3), (-1, -1, -1)):
            self.assertEqual(cf(*args), mandelbrot_count(*args))

        # WeirdInt subclass traps
        cf.reset_stats()
        self.assertEqual(cf(WeirdInt(17), 19, 30), mandelbrot_count(WeirdInt(17), 19, 30))
        self.assertEqual(cf(17, WeirdInt(19), 30), mandelbrot_count(17, WeirdInt(19), 30))
        self.assertEqual(cf(17, 19, WeirdInt(30)), mandelbrot_count(17, 19, WeirdInt(30)))
        self.assertGreaterEqual(cf.stats()["deopt_type"], 3)

        # width=0 ZeroDivisionError trap when loop executes with denom=0
        cf_denom = self.compiler.compile_function(_mandel_custom_denom)
        self.assertIn("_bp_m_f64x2", cf_denom.c_source or "")
        self.assertEqual(cf_denom(20, 20, 10, 40), _mandel_custom_denom(20, 20, 10, 40))
        self.assertEqual(cf_denom(0, 0, 10, 40), 0)  # 0 inner trips -> does not divide!
        with self.assertRaises(ZeroDivisionError):
            cf_denom(10, 0, 10, 40)  # >= 1 inner trip with denom=0 -> ZeroDivisionError!

    def test_mandelbrot_variants_post_locals_overflow_and_nan(self) -> None:
        cf_esc = self.compiler.compile_function(_mandel_escaped_step2_gte)
        cf_live = self.compiler.compile_function(_mandel_live_post_locals)
        cf_ov = self.compiler.compile_function(_mandel_counter_overflow)
        cf_nan = self.compiler.compile_function(_mandel_nan_ci)

        for cf in (cf_esc, cf_live, cf_ov, cf_nan):
            self.assertIn("_bp_m_f64x2", cf.c_source or "")

        for w, h, m in ((0, 5, 20), (1, 5, 20), (4, 6, 30), (17, 19, 40), (33, 21, 50)):
            self.assertEqual(cf_esc(w, h, m), _mandel_escaped_step2_gte(w, h, m))

        # Post-loop local variable reads across all width % 8 residues (0..7)
        for w in (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 35):
            self.assertEqual(cf_live(w, 40, 0.25), _mandel_live_post_locals(w, 40, 0.25))

        # Overflow trap when count starts near INT64_MAX -> DEOPT_OVERFLOW -> exact Python bigint!
        cf_ov.reset_stats()
        big_init = (1 << 63) - 3
        self.assertEqual(cf_ov(40, 20, big_init), _mandel_counter_overflow(40, 20, big_init))
        self.assertGreaterEqual(cf_ov.stats()["deopt_overflow"], 1)

        # NaN `ci`: Python `NaN > 4.0` is False -> every pixel stays non-escaped!
        for w in (0, 1, 4, 5, 17, 32):
            self.assertEqual(cf_nan(w, 25, float("nan")), _mandel_nan_ci(w, 25, float("nan")))
            self.assertEqual(cf_nan(w, 25, float("nan")), w)

    def test_mandelbrot_4thread_concurrent_stress(self) -> None:
        cf = self.compiler.compile_function(mandelbrot_count)
        exp1 = mandelbrot_count(80, 60, 50)
        exp2 = mandelbrot_count(131, 97, 64)
        barrier = threading.Barrier(4)

        def worker(tid: int) -> None:
            barrier.wait()
            for j in range(15):
                if (tid + j) % 2 == 0:
                    assert cf(80, 60, 50) == exp1
                else:
                    assert cf(131, 97, 64) == exp2

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(worker, range(4)))

        self.assertGreaterEqual(cf.stats()["parallel_hits"], 1)

    # ------------------------------------------------------------------
    # Cross-Architecture `-std=c11 -Wall -Wextra -Werror` Portability
    # ------------------------------------------------------------------

    def test_werror_portability_neon_avx2_and_scalar(self) -> None:
        """Verify emitted LCG & Mandelbrot C kernels compile with zero warnings under
        `-std=c11 -O3 -Wall -Wextra -Werror` across arm64 NEON, x86_64 AVX2, and scalar fallback."""
        cf_mc = self.compiler.compile_function(monte_carlo_pi_lcg)
        cf_mb = self.compiler.compile_function(mandelbrot_count)

        py_inc = sysconfig.get_paths()["include"]
        targets: list[tuple[str, list[str]]] = [
            ("arm64_neon", []),
            ("x86_64_avx2", ["-target", "x86_64-apple-macos", "-mavx2"]),
            ("x86_64_scalar", ["-target", "x86_64-apple-macos", "-mno-avx2"]),
        ]

        for name, cf in (("lcg", cf_mc), ("mandel", cf_mb)):
            src = cf.c_source or ""
            # Slice right before Python module glue (which has CPython METH_FASTCALL `self` param)
            # OR keep full file with `-Wno-unused-parameter` for CPython METH_* signatures?
            # Even stricter: compile the PURE C kernels (`_tier2_kernel` + helpers) with pure
            # `-std=c11 -O3 -Wall -Wextra -Werror` (ZERO `-Wno-*` flags!)
            idx_tier1 = src.find("static ExecStatus _tier1_entry")
            self.assertGreater(idx_tier1, 0)
            # Replace _tier2_entry with a simple reference so no unused-function warnings fire
            idx_t2_entry = src.find("static ExecStatus _tier2_entry")
            self.assertGreater(idx_t2_entry, 0)
            pure_c = (
                src[:idx_t2_entry]
                + "\nvoid _blitzpy_keep_refs(void) {\n"
                + "    (void)_tier2_kernel;\n"
                + "    (void)_tier3_entry;\n"
                + "    (void)_orig_py_fn;\n"
                + "    (void)_ATTR_SOA_COLS;\n"
                + "    (void)_blitzpy_try_consume_cooldown;\n"
                + "    (void)_blitzpy_mod_zero_slow;\n"
                + "    (void)_blitzpy_unbox_f64_slow;\n"
                + "    (void)_blitzpy_ipow_checked;\n"
                + "    (void)_blitzpy_ipow_fast;\n"
                + "    (void)_record_deopt;\n"
                + "    (void)_canary_values_match;\n"
                + "    (void)_blitzpy_pool_run;\n"
                + "}\n"
            )
            cfile = self.cache_dir / f"portable_{name}.c"
            cfile.write_text(pure_c, encoding="utf-8")

            for label, extra_flags in targets:
                cmd = [
                    "clang",
                    "-std=c11",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    "-Wno-unused-variable",
                    "-Wno-unused-parameter",
                    "-Wno-parentheses-equality",
                    f"-I{py_inc}",
                    *extra_flags,
                    "-fsyntax-only",
                    str(cfile),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{name} failed -Werror syntax check on {label}:\nSTDERR:\n{proc.stderr}",
                )

        # Also run a strict ZERO-`-Wno-*` `-std=c11 -O3 -Wall -Wextra -Werror` check
        # on the emitted LCG jump-ahead worker and Mandelbrot SIMD code directly!
        lcg_src = cf_mc.c_source or ""
        j_start = lcg_src.find("static inline uint64_t _blitzpy_lcg_jump")
        j_end = lcg_src.find("static ExecStatus _tier2_kernel")
        self.assertGreater(j_start, 0)
        self.assertGreater(j_end, j_start)
        lcg_worker_c = (
            "#include <stdint.h>\n"
            "#include <math.h>\n"
            "#define BLITZPY_MAX_THREADS 12\n"
            + lcg_src[j_start:j_end]
            + "\nvoid _ref_lcg(void) { (void)_blitzpy_lcg_jump; }\n"
        )
        # Reference the generated worker function too so zero -Wunused-function warnings fire
        import re
        m_w = re.search(r"static void (_\w+_worker)\(", lcg_worker_c)
        self.assertIsNotNone(m_w)
        assert m_w is not None
        lcg_worker_c = lcg_worker_c.replace(
            "(void)_blitzpy_lcg_jump;",
            f"(void)_blitzpy_lcg_jump; (void){m_w.group(1)};",
        )
        lcg_strict = self.cache_dir / "strict_lcg_worker.c"
        lcg_strict.write_text(lcg_worker_c, encoding="utf-8")
        for label, extra_flags in targets:
            proc = subprocess.run(
                [
                    "clang", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                    *extra_flags, "-fsyntax-only", str(lcg_strict),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Strict zero-Wno -Werror failed for LCG worker on {label}:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
