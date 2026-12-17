"""Comprehensive soundness, bit-exactness, and OOB trap tests for Optimization 4:
  - Part A: Entry-Hoisted Affine Bounds Proofs (`conv1d` & 1D/2D stencils)
  - Part B: Exact 8-Lane Skip-Ahead LCG Vectorization (`monte_carlo_pi_lcg` & custom LCGs)
  - Part C: Pre-Sized Output List Buffers (`saxpy_list` & general `out.append` loops)
"""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import random
import tempfile
import unittest

from benchmarks.pyperf_suite import monte_carlo_pi_lcg, saxpy_list, spectral_norm_AtAv_norm, spectral_norm_eval_A
from benchmarks.regression_gate import conv1d_sum
from blitzpy import SpeculativeCompiler
from blitzpy.opt_affine_lcg import affine_slice_key, compose_lcg, parse_affine_expr, pow_lcg
from blitzpy.workloads import WeirdFloat, WeirdInt


# ---------------------------------------------------------------------------
# Test Kernels — Part A (Affine Bounds Proofs & OOB Traps)
# ---------------------------------------------------------------------------


def _stencil_1d_plus(xs):
    n = len(xs)
    total = 0.0
    for i in range(n - 2):
        total += 0.25 * xs[i] + 0.5 * xs[i + 1] + 0.25 * xs[i + 2]
    return total


def _stencil_1d_minus(xs):
    n = len(xs)
    total = 0.0
    for i in range(1, n):
        total += xs[i] - xs[i - 1]
    return total


def _stencil_1d_offset(xs, offset, count):
    total = 0.0
    for i in range(count):
        total += xs[i + offset]
    return total


def _triangular_conv(sig, kern):
    n = len(sig)
    m = len(kern)
    total = 0.0
    for i in range(n):
        lim = min(m, n - i)
        for j in range(lim):
            total += sig[i + j] * kern[j]
    return total


def _oob_stencil_trap(sig):
    n = len(sig)
    total = 0.0
    for i in range(n):
        total += sig[i + 1]
    return total


def _oob_nested_conv_trap(sig, kern):
    n = len(sig)
    m = len(kern)
    total = 0.0
    for i in range(n):
        for j in range(m):
            total += sig[i + j] * kern[j]
    return total


def _oob_neg_stencil_trap(sig):
    n = len(sig)
    total = 0.0
    for i in range(n):
        total += sig[i - 2]
    return total


def _reused_inner_var_oob(sig, kern, extra):
    n = len(sig)
    m = len(kern)
    total = 0.0
    for i in range(n - m + 1):
        for j in range(m):
            total += sig[i + j] * kern[j]
        for j in range(extra):
            total += sig[i + j]
    return total


def _guarded_conditional_stencil(xs):
    n = len(xs)
    total = 0.0
    for i in range(n):
        if i + 1 < n:
            total += xs[i + 1]
    return total


# ---------------------------------------------------------------------------
# Test Kernels — Part B (Exact Multi-Lane Skip-Ahead LCG)
# ---------------------------------------------------------------------------


def _lcg_return_post_state_2step(seed, steps):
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


def _lcg_return_post_state_1step(seed, steps):
    state = seed
    hits = 0
    for _ in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state < 1073741824:
            hits += 1
    return hits * 10000000000 + state


def _lcg_live_post_temps(seed, steps):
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
    # Combine with exact powers of 2 so clang cannot contract into FMA on return
    return inside * 1024.0 + fx + fy / 256.0 + x / 1048576.0


def _lcg_48bit_u64(seed, steps):
    # Exercises uint64_t 8-lane path (M = 2^35 > 2^32, (M-1)*A + B <= INT64_MAX)
    state = seed
    hits = 0
    for _ in range(steps):
        state = (1664525 * state + 1013904223) % 34359738368
        if state < 17179869184:
            hits += 1
    return hits * 100000000000 + state


def _lcg_read_before_update_and_else(seed, steps):
    state = seed
    lo = 0
    hi = 0
    for _ in range(steps):
        if state < 1073741824:
            lo += 1
        else:
            hi += 2
        state = (1103515245 * state + 12345) % 2147483648
    return lo * 1000000 + hi + state


def _lcg_even_multiplier(seed, steps):
    # Non-invertible A=2 mod 256 verifies post-loop state never relies on A^-1!
    state = seed
    cnt = 0
    for _ in range(steps):
        state = (2 * state + 1) % 256
        if state >= 128:
            cnt += 1
    return cnt * 1000 + state


def _lcg_counter_overflow_trap(seed, init_cnt, steps):
    state = seed
    cnt = init_cnt
    for _ in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state >= 0:
            cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Test Kernels — Part C (Pre-Sized Output List Buffers)
# ---------------------------------------------------------------------------


def _int_list_presized(n):
    out = []
    for i in range(n):
        out.append(i * i + 1)
    return out


def _conditional_presized_append(xs, thresh):
    out = []
    n = len(xs)
    for i in range(n):
        if xs[i] > thresh:
            out.append(xs[i] * 2.0)
    return out


def _self_ref_presized_append(n):
    out = []
    if n <= 0:
        return out
    out.append(1.0)
    for i in range(1, n):
        out.append(out[i - 1] + 0.5)
    return out


def _nested_presized_append(rows, cols):
    out = []
    for i in range(rows):
        for j in range(cols):
            out.append(i * 10.0 + j)
    return out


class TestOptAffineLCG(unittest.TestCase):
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

    # -----------------------------------------------------------------------
    # Part A: Entry-Hoisted Affine Bounds Proofs
    # -----------------------------------------------------------------------

    def test_affine_expr_parser_and_canonical_keys(self) -> None:
        import ast

        def _parse(expr_str: str):
            return parse_affine_expr(ast.parse(expr_str, mode="eval").body)

        def _key(expr_str: str):
            return affine_slice_key(ast.parse(expr_str, mode="eval").body)

        self.assertEqual(_parse("i + j"), (0, (("i", 1), ("j", 1))))
        self.assertEqual(_key("i + j"), _key("j + i"))
        self.assertEqual(_parse("i + 1"), (1, (("i", 1),)))
        self.assertEqual(_parse("i - 2"), (-2, (("i", 1),)))
        self.assertEqual(_parse("n - 1 - i"), (-1, (("i", -1), ("n", 1))))
        self.assertIsNone(_parse("42"))  # constant-only not affine loop index
        self.assertIsNone(_parse("i * 2"))  # non-unit multiplier
        self.assertIsNone(_parse("i + i"))  # coeff 2 rejected
        self.assertIsNone(_parse("i + j + k"))  # >2 vars rejected

    def test_conv1d_normal_edge_and_traps(self) -> None:
        cf = self.compiler.compile_function(conv1d_sum)
        src = cf.c_source or ""
        # Verify entry-hoisted __int128 affine bounds check is emitted in Tier 3
        self.assertIn("(__int128)_len_sig", src)
        self.assertIn("_buf_sig[((int64_t)(i) + (int64_t)(j))]", src)

        rng = random.Random(101)
        # Normal unequal-length cases (both boxed list and zero-copy array('d'))
        for n, m in [(1, 1), (10, 1), (10, 4), (10, 10), (200, 7), (4000, 16)]:
            sig_list = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            kern_list = [rng.uniform(-1.0, 1.0) for _ in range(m)]
            sig_arr = array("d", sig_list)
            kern_arr = array("d", kern_list)
            expected = conv1d_sum(sig_list, kern_list)

            cf.reset_stats()
            got_box = cf(sig_list, kern_list)
            self.assertAlmostEqual(got_box, expected, delta=max(1e-9, abs(expected) * 1e-7))
            self.assertEqual(cf.stats()["tier3_hits"], 1)

            cf.reset_stats()
            got_zc = cf(sig_arr, kern_arr)
            self.assertAlmostEqual(got_zc, expected, delta=max(1e-9, abs(expected) * 1e-7))
            self.assertEqual(cf.stats()["tier3_hits"], 1)
            self.assertEqual(cf.stats()["zerocopy_hits"], 1)

        # Edge cases: empty inputs and len(kern) > len(sig)
        for sig, kern in [
            ([], []),
            ([1.0, 2.0, 3.0], []),
            ([], [1.0, 2.0]),
            ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0]),
            (array("d", [1.0, 2.0]), array("d", [1.0, 2.0, 3.0])),
            (array("d", [1.0, 2.0]), array("d", [])),
        ]:
            self.assertEqual(cf(sig, kern), conv1d_sum(sig, kern))

        # Traps: NaN, WeirdFloat, type error
        self.assertTrue(math.isnan(cf([1.0, float("nan"), 2.0], [1.0, 1.0])))
        wf_sig = [WeirdFloat(1.0), 2.0, 3.0]
        self.assertAlmostEqual(cf(wf_sig, [1.0, 2.0]), conv1d_sum(wf_sig, [1.0, 2.0]), places=10)
        with self.assertRaises(TypeError):
            cf([1.0, "bad", 2.0], [1.0, 1.0])

    def test_stencils_and_triangular_conv_hoisting(self) -> None:
        cf_plus = self.compiler.compile_function(_stencil_1d_plus)
        cf_minus = self.compiler.compile_function(_stencil_1d_minus)
        cf_off = self.compiler.compile_function(_stencil_1d_offset)
        cf_tri = self.compiler.compile_function(_triangular_conv)
        cf_guard = self.compiler.compile_function(_guarded_conditional_stencil)

        self.assertIn("(__int128)_len_xs", cf_plus.c_source or "")
        self.assertIn("(__int128)_len_xs", cf_minus.c_source or "")
        self.assertIn("(__int128)_len_sig", cf_tri.c_source or "")

        rng = random.Random(202)
        for n in (0, 1, 2, 3, 15, 250):
            xs = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            xarr = array("d", xs)
            for fn, cf in (
                (_stencil_1d_plus, cf_plus),
                (_stencil_1d_minus, cf_minus),
                (_guarded_conditional_stencil, cf_guard),
            ):
                exp = fn(xs)
                self.assertAlmostEqual(cf(xs), exp, delta=max(1e-10, abs(exp) * 1e-9))
                self.assertAlmostEqual(cf(xarr), exp, delta=max(1e-10, abs(exp) * 1e-9))

        # Offset stencil: positive offset (fast branch) AND negative offset (checked fallback!)
        xs = [float(i) for i in range(20)]
        xarr = array("d", xs)
        self.assertAlmostEqual(cf_off(xs, 3, 10), _stencil_1d_offset(xs, 3, 10), places=10)
        self.assertAlmostEqual(cf_off(xarr, 3, 10), _stencil_1d_offset(xarr, 3, 10), places=10)
        # Negative offset triggers Python negative indexing (-1 -> last element)!
        self.assertAlmostEqual(cf_off(xs, -1, 5), _stencil_1d_offset(xs, -1, 5), places=10)
        self.assertAlmostEqual(cf_off(xarr, -1, 5), _stencil_1d_offset(xarr, -1, 5), places=10)

        # Triangular conv (inner-loop hoisting)
        sig = [rng.uniform(-3.0, 3.0) for _ in range(40)]
        kern = [rng.uniform(-1.0, 1.0) for _ in range(8)]
        self.assertAlmostEqual(cf_tri(sig, kern), _triangular_conv(sig, kern), places=9)
        self.assertAlmostEqual(cf_tri(array("d", sig), array("d", kern)), _triangular_conv(sig, kern), places=9)

    def test_oob_traps_must_deopt_and_raise_indexerror(self) -> None:
        cf_oob1 = self.compiler.compile_function(_oob_stencil_trap)
        cf_oob2 = self.compiler.compile_function(_oob_nested_conv_trap)
        cf_oob3 = self.compiler.compile_function(_oob_neg_stencil_trap)
        cf_oob4 = self.compiler.compile_function(_reused_inner_var_oob)

        # 1. Single-loop OOB `sig[i + 1]` over `range(n)` (both boxed list & zero-copy array)
        for data in ([1.0, 2.0, 3.0], array("d", [1.0, 2.0, 3.0])):
            cf_oob1.reset_stats()
            with self.assertRaises(IndexError):
                cf_oob1(data)
            self.assertGreater(cf_oob1.stats()["deopt_length"], 0)

        # Empty input has 0 iterations -> does NOT raise
        self.assertEqual(cf_oob1([]), 0.0)
        self.assertEqual(cf_oob1(array("d", [])), 0.0)

        # 2. Nested-loop OOB `sig[i + j]` over `range(n)` x `range(m)`
        for s_in, k_in in (
            ([1.0, 2.0, 3.0], [1.0, 2.0]),
            (array("d", [1.0, 2.0, 3.0]), array("d", [1.0, 2.0])),
        ):
            cf_oob2.reset_stats()
            with self.assertRaises(IndexError):
                cf_oob2(s_in, k_in)
            self.assertGreater(cf_oob2.stats()["deopt_length"], 0)

        # 3. Negative OOB `sig[i - 2]` when len(sig) == 1
        with self.assertRaises(IndexError):
            cf_oob3([1.0])
        with self.assertRaises(IndexError):
            cf_oob3(array("d", [1.0]))

        # 4. Reused inner loop variable `j` where second loop goes OOB!
        with self.assertRaises(IndexError):
            cf_oob4([1.0, 2.0, 3.0, 4.0], [1.0, 2.0], 5)
        with self.assertRaises(IndexError):
            cf_oob4(array("d", [1.0, 2.0, 3.0, 4.0]), array("d", [1.0, 2.0]), 5)
        # In-bounds case still works cleanly
        self.assertAlmostEqual(
            cf_oob4([1.0, 2.0, 3.0, 4.0], [1.0, 2.0], 2),
            _reused_inner_var_oob([1.0, 2.0, 3.0, 4.0], [1.0, 2.0], 2),
            places=10,
        )

    # -----------------------------------------------------------------------
    # Part B: Exact 8-Lane Skip-Ahead LCG Vectorization
    # -----------------------------------------------------------------------

    def test_lcg_compose_and_pow_identities(self) -> None:
        for mod in (256, 2**31, 2**48):
            for a, b in [(1103515245, 12345), (2, 1), (0, 7), (1, 13)]:
                a2, b2 = compose_lcg([(a, b), (a, b)], mod)
                a8, b8 = pow_lcg(a2, b2, 4, mod)
                for x0 in (0, 1, 42, mod - 1):
                    # Apply L 8 times directly
                    cur = x0
                    for _ in range(8):
                        cur = (a * cur + b) % mod
                    self.assertEqual((a8 * x0 + b8) % mod, cur)

    def test_monte_carlo_pi_lcg_bit_exact_all_seeds_and_steps(self) -> None:
        cf = self.compiler.compile_function(monte_carlo_pi_lcg)
        src = cf.c_source or ""
        # Verify 8-lane vectorized skip-ahead LCG + fp contract(off) emitted
        self.assertIn("#pragma clang fp contract(off)", src)
        self.assertIn("uint32_t __lcg_s", src)
        self.assertIn("& (int64_t)2147483647LL", src)

        seeds = [0, 1, 42, 2**31 - 1, -7, 2**35, 2**80]
        step_counts = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 10_000]
        for seed in seeds:
            for steps in step_counts:
                expected = monte_carlo_pi_lcg(seed, steps)
                actual = cf(seed, steps)
                self.assertEqual(
                    actual,
                    expected,
                    f"Bit-exact mismatch on seed={seed}, steps={steps}: got {actual!r} != {expected!r}",
                )

        # WeirdInt subclass trap
        cf.reset_stats()
        self.assertEqual(cf(WeirdInt(42), 25), monte_carlo_pi_lcg(WeirdInt(42), 25))
        self.assertGreater(cf.stats()["deopt_type"], 0)

    def test_lcg_post_loop_state_and_temps_bit_exact(self) -> None:
        cf_2s = self.compiler.compile_function(_lcg_return_post_state_2step)
        cf_1s = self.compiler.compile_function(_lcg_return_post_state_1step)
        cf_tmp = self.compiler.compile_function(_lcg_live_post_temps)
        cf_u64 = self.compiler.compile_function(_lcg_48bit_u64)
        cf_rbu = self.compiler.compile_function(_lcg_read_before_update_and_else)
        cf_even = self.compiler.compile_function(_lcg_even_multiplier)
        cf_ov = self.compiler.compile_function(_lcg_counter_overflow_trap)

        self.assertIn("uint32_t __lcg_s", cf_2s.c_source or "")
        self.assertIn("uint32_t __lcg_s", cf_1s.c_source or "")
        self.assertIn("uint64_t __lcg_s", cf_u64.c_source or "")
        self.assertIn("uint32_t __lcg_s", cf_rbu.c_source or "")
        self.assertIn("uint32_t __lcg_s", cf_even.c_source or "")

        seeds = [0, 1, 42, 2**31 - 1, -7, 2**35, 2**80]
        step_counts = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 10_000]
        for seed in seeds:
            for steps in step_counts:
                self.assertEqual(cf_2s(seed, steps), _lcg_return_post_state_2step(seed, steps))
                self.assertEqual(cf_1s(seed, steps), _lcg_return_post_state_1step(seed, steps))
                self.assertEqual(cf_tmp(seed, steps), _lcg_live_post_temps(seed, steps))

        # 48-bit / >2^32 uint64_t LCG lane path
        for seed in (0, 1, 42, 34359738367, -5, 2**50):
            for steps in (0, 1, 7, 8, 9, 33, 500):
                self.assertEqual(cf_u64(seed, steps), _lcg_48bit_u64(seed, steps))

        # Read-before-update + if/else counters + even (non-invertible) multiplier
        for seed in (0, 1, 42, 255, -3):
            for steps in (0, 1, 4, 7, 8, 9, 16, 17, 200):
                self.assertEqual(cf_rbu(seed, steps), _lcg_read_before_update_and_else(seed, steps))
                self.assertEqual(cf_even(seed, steps), _lcg_even_multiplier(seed, steps))

        # Counter overflow near INT64_MAX -> MUST deopt cleanly to Tier 1 bigint!
        cf_ov.reset_stats()
        expected_ov = _lcg_counter_overflow_trap(42, (1 << 63) - 5, 20)
        actual_ov = cf_ov(42, (1 << 63) - 5, 20)
        self.assertEqual(actual_ov, expected_ov)
        self.assertGreater(cf_ov.stats()["deopt_overflow"], 0)

    # -----------------------------------------------------------------------
    # Part C: Pre-Sized Output List Buffers (`saxpy_list` & `out.append`)
    # -----------------------------------------------------------------------

    def test_saxpy_list_presized_normal_edge_and_traps(self) -> None:
        cf = self.compiler.compile_function(saxpy_list)
        src = cf.c_source or ""
        # Verify pre-sized buffer allocation & 4-way unrolled boxed append emitted
        self.assertIn("__need_out_", src)
        self.assertIn("__dst_out_", src)
        self.assertIn("__builtin_prefetch", src)

        rng = random.Random(303)
        for n in (0, 1, 2, 3, 4, 17, 19, 20, 24, 64, 65, 10_000):
            a = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            b = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            a_arr = array("d", a)
            b_arr = array("d", b)
            exp = saxpy_list(a, b, 2.5)

            cf.reset_stats()
            got_box = cf(a, b, 2.5)
            self.assertEqual(len(got_box), n)
            if n > 0:
                max_err = max(abs(x - y) for x, y in zip(got_box, exp))
                self.assertLess(max_err, 1e-11)
            self.assertEqual(cf.stats()["tier3_hits"], 1)

            cf.reset_stats()
            got_zc = cf(a_arr, b_arr, 2.5)
            self.assertEqual(len(got_zc), n)
            if n > 0:
                max_err_zc = max(abs(x - y) for x, y in zip(got_zc, exp))
                self.assertLess(max_err_zc, 1e-11)
            self.assertEqual(cf.stats()["tier3_hits"], 1)
            self.assertEqual(cf.stats()["zerocopy_hits"], 1)

        # Mixed int/float lists across 4-pack and tail
        for n in (1, 5, 25):
            a = [i if i % 3 == 0 else float(i) + 0.5 for i in range(n)]
            b = [float(i) - 0.25 if i % 2 == 0 else i for i in range(n)]
            self.assertEqual(cf(a, b, 2.0), saxpy_list(a, b, 2.0))

        # Length-mismatch trap (len(b) < len(a)) -> IndexError
        with self.assertRaises(IndexError):
            cf([1.0, 2.0, 3.0], [1.0], 2.0)
        with self.assertRaises(IndexError):
            cf(array("d", [1.0, 2.0, 3.0]), array("d", [1.0]), 2.0)

        # NaN & Inf traps (repeated to verify leak-free deopt cleanup)
        for _ in range(20):
            cf.reset_stats()
            res_nan = cf([1.0, 2.0, float("nan"), 4.0], [1.0, 1.0, 1.0, 1.0], 2.0)
            self.assertEqual(len(res_nan), 4)
            self.assertTrue(math.isnan(res_nan[2]))
            self.assertGreater(cf.stats()["deopt_numeric"], 0)

        # WeirdFloat subclass trap at 4-pack and tail positions
        for pos in (0, 2, 4, 18):
            a = [1.5] * 21
            b = [2.0] * 21
            a[pos] = WeirdFloat(2.0)
            cf.reset_stats()
            self.assertEqual(cf(a, b, 3.0), saxpy_list(a, b, 3.0))
            self.assertGreater(cf.stats()["deopt_element"], 0)

        # TypeError trap inside 4-pack and tail
        for pos in (1, 17):
            a = [1.0] * 20
            b = [2.0] * 20
            b[pos] = "bad"
            with self.assertRaises(TypeError):
                cf(a, b, 2.0)

    def test_general_presized_append_variants(self) -> None:
        cf_int = self.compiler.compile_function(_int_list_presized)
        cf_cond = self.compiler.compile_function(_conditional_presized_append)
        cf_self = self.compiler.compile_function(_self_ref_presized_append)
        cf_nest = self.compiler.compile_function(_nested_presized_append)
        cf_spec = self.compiler.compile_function(
            spectral_norm_AtAv_norm,
            helper_functions={"spectral_norm_eval_A": spectral_norm_eval_A},
        )

        # Verify pre-sized reservation is emitted for all general append loops
        for cf in (cf_int, cf_cond, cf_self, cf_nest):
            self.assertIn("__need_out_", cf.c_source or "")
        self.assertIn("__need_v_", cf_spec.c_source or "")

        for n in (0, 1, 5, 64, 100, 300):
            self.assertEqual(cf_int(n), _int_list_presized(n))
            self.assertEqual(cf_self(n), _self_ref_presized_append(n))

        xs = [float(i) - 50.0 for i in range(200)]
        self.assertEqual(cf_cond(xs, 10.0), _conditional_presized_append(xs, 10.0))
        self.assertEqual(cf_cond(array("d", xs), 10.0), _conditional_presized_append(xs, 10.0))

        for rows, cols in [(0, 5), (5, 0), (1, 1), (10, 20), (30, 15)]:
            self.assertEqual(cf_nest(rows, cols), _nested_presized_append(rows, cols))

        u = [1.0 + 0.01 * (i % 7) for i in range(50)]
        self.assertAlmostEqual(cf_spec(u), spectral_norm_AtAv_norm(u), places=10)
        self.assertAlmostEqual(cf_spec(array("d", u)), spectral_norm_AtAv_norm(u), places=10)


if __name__ == "__main__":
    unittest.main()
