"""Comprehensive safety, soundness, and codegen tests for PyPy-gap optimizations.

Covers all 4 soundness-preserving compiler optimizations:
  1. Two-Phase Atomic Validate-Then-Mutate for elementwise in-place mutations
     (both exact PyList and zero-copy writable array('d'), with zero partial mutation on traps!)
  2. Entry-Hoisted `__int128` Interval/Overflow Proofs & Power-of-2 Modulo Strength Reduction
     (sum_squares_range, linear range sums, monte_carlo_pi_lcg, proven loop counters)
  3. 4-Way Unrolled Guard-Coalescing + Prefetching for single-pass boxed `list[float]`
     (dot_product, safe_div_sqrt across all tail lengths, mixed int/float, subclasses, NaN/Inf)
  4. Fast `METH_O` entry point for 1-argument functions (int_cubic, particle_kinetic_energy, etc.)
"""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import random
import tempfile
import unittest

from benchmarks.pyperf_suite import monte_carlo_pi_lcg, sum_squares_range
from blitzpy import SpeculativeCompiler
from blitzpy.models import GatePolicy
from blitzpy.static_analyzer import analyze_function
from blitzpy.verifier import TestCase
from blitzpy.workloads import (
    WeirdFloat,
    WeirdInt,
    dot_product,
    impure_scale_in_place,
    int_cubic,
    particle_kinetic_energy,
)


def _atomic_affine_in_place(xs, a, b):
    n = len(xs)
    for i in range(n):
        xs[i] = xs[i] * a + b
    return n


def _atomic_augassign_scale(xs, factor):
    for i in range(len(xs)):
        xs[i] *= factor


def _atomic_div_in_place(xs, denom):
    for i in range(len(xs)):
        xs[i] = xs[i] / denom
    return len(xs)


def _non_atomic_multi_mutate(xs, ys):
    for i in range(len(xs)):
        xs[i] = xs[i] * 2.0
        ys[i] = ys[i] * 2.0
    return len(xs)


def _non_atomic_loop_carried(xs):
    for i in range(1, len(xs)):
        xs[i] = xs[i - 1] + 1.0
    return len(xs)


def _non_atomic_append(xs, v):
    xs.append(v)
    return len(xs)


def _linear_range_sum(start, count):
    total = 0
    for i in range(start, start + count):
        total += i
    return total


def _lcg_literal_seed(steps):
    state = 42
    acc = 0
    for i in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        if state < 1073741824:
            acc += 1
    return acc


def _safe_div_sqrt_local(xs):
    total = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total


class _WeirdList(list):
    """Custom list subclass to verify PyList_CheckExact rejects list subclasses."""

    def __setitem__(self, idx, val):
        super().__setitem__(idx, val + 100.0)


class TestPyPyGapOptimizations(unittest.TestCase):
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
    # 1. Two-Phase Atomic Validate-Then-Mutate for Elementwise In-Place Loops
    # -----------------------------------------------------------------------

    def test_static_analyzer_atomic_inplace_detection_and_exclusions(self) -> None:
        facts_ok = analyze_function(impure_scale_in_place)
        self.assertFalse(facts_ok.is_pure)
        self.assertTrue(facts_ok.mutates_containers)
        self.assertEqual(facts_ok.atomic_inplace_target, "xs")
        self.assertIn("atomic_inplace_elementwise:xs", facts_ok.certain_facts)

        facts_aff = analyze_function(_atomic_affine_in_place)
        self.assertFalse(facts_aff.is_pure)
        self.assertEqual(facts_aff.atomic_inplace_target, "xs")

        facts_aug = analyze_function(_atomic_augassign_scale)
        self.assertFalse(facts_aug.is_pure)
        self.assertEqual(facts_aug.atomic_inplace_target, "xs")

        # Non-atomic mutations MUST NOT be classified as atomic_inplace_target
        for fn in (_non_atomic_multi_mutate, _non_atomic_loop_carried, _non_atomic_append):
            f_bad = analyze_function(fn)
            self.assertFalse(f_bad.is_pure)
            self.assertIsNone(f_bad.atomic_inplace_target, f"{fn.__name__} should not be atomic_inplace")

    def test_atomic_inplace_partial_mutation_trap_zero_bytes_modified(self) -> None:
        cf = self.compiler.compile_function(impure_scale_in_place)
        self.assertEqual(cf.plan.gate_policy, GatePolicy.CONSERVATIVE_ONLY)
        self.assertIn("atomic_validate_then_commit(xs)", cf.plan.tiers[1].entry_gates)

        # Trap 1: string element in the middle of a float list -> MUST raise TypeError AND leave xs UNTOUCHED!
        xs = [1.0, 2.0, "trap", 4.0]
        cf.reset_stats()
        with self.assertRaises(TypeError):
            cf(xs, 3.0)
        self.assertEqual(xs, [1.0, 2.0, "trap", 4.0], "List MUST be 100% unmodified after atomic deopt!")
        self.assertGreater(cf.stats()["deopt_element"], 0)

        # Trap 2: larger list (> 256 stack threshold) with trap near the end -> heap buffer freed, ZERO mutation!
        big = [float(i) for i in range(400)]
        big[350] = "boom"
        big_snap = list(big)
        with self.assertRaises(TypeError):
            cf(big, 2.5)
        self.assertEqual(big, big_snap, "Heap-backed list MUST be 100% unmodified after atomic deopt!")

        # Trap 3: division by zero in atomic div-in-place -> ZERO mutation + ZeroDivisionError!
        cf_div = self.compiler.compile_function(_atomic_div_in_place)
        xs_div = [2.0, 4.0, 6.0]
        with self.assertRaises(ZeroDivisionError):
            cf_div(xs_div, 0.0)
        self.assertEqual(xs_div, [2.0, 4.0, 6.0])

    def test_atomic_inplace_subclasses_mixed_types_and_nan(self) -> None:
        cf = self.compiler.compile_function(impure_scale_in_place)

        # WeirdFloat element subclass trap -> exact Python result!
        xs_wf = [WeirdFloat(2.0), 3.0]
        xs_wf_ref = [WeirdFloat(2.0), 3.0]
        self.assertEqual(cf(xs_wf, 4.0), impure_scale_in_place(xs_wf_ref, 4.0))
        self.assertEqual(xs_wf, xs_wf_ref)
        self.assertAlmostEqual(xs_wf[0], 50.0, places=10)
        self.assertAlmostEqual(xs_wf[1], 12.0, places=10)

        # WeirdFloat factor subclass trap
        xs_f2 = [2.0, 3.0]
        xs_f2_ref = [2.0, 3.0]
        self.assertEqual(cf(xs_f2, WeirdFloat(4.0)), impure_scale_in_place(xs_f2_ref, WeirdFloat(4.0)))
        self.assertEqual(xs_f2, xs_f2_ref)

        # Pure int list with int factor -> preserves exact `int` element types!
        xs_ints = [1, 2, 3, 4]
        self.assertEqual(cf(xs_ints, 5), 4)
        self.assertEqual(xs_ints, [5, 10, 15, 20])
        self.assertTrue(all(type(v) is int for v in xs_ints))

        # Int list with float factor -> produces floats cleanly
        xs_if = [1, 2, 3]
        self.assertEqual(cf(xs_if, 2.5), 3)
        self.assertEqual(xs_if, [2.5, 5.0, 7.5])
        self.assertTrue(all(type(v) is float for v in xs_if))

        # NaN and Inf elements -> deopt cleanly to generic atomic fallback, exact IEEE-754 result
        xs_nan = [1.0, float("nan"), float("inf")]
        self.assertEqual(cf(xs_nan, 2.0), 3)
        self.assertEqual(xs_nan[0], 2.0)
        self.assertTrue(math.isnan(xs_nan[1]))
        self.assertTrue(math.isinf(xs_nan[2]) and xs_nan[2] > 0)

        # Empty list
        xs_empty: list[float] = []
        self.assertEqual(cf(xs_empty, 3.0), 0)
        self.assertEqual(xs_empty, [])

        # Large float list (> 256 elements, exercises heap path & refcount correctness)
        big_f = [float(i) * 0.5 for i in range(1000)]
        big_ref = list(big_f)
        self.assertEqual(cf(big_f, 3.0), impure_scale_in_place(big_ref, 3.0))
        self.assertEqual(big_f, big_ref)

        # Custom list subclass -> PyList_CheckExact rejects, generic fallback preserves __setitem__
        wl = _WeirdList([1.0, 2.0])
        wl_ref = _WeirdList([1.0, 2.0])
        self.assertEqual(cf(wl, 3.0), impure_scale_in_place(wl_ref, 3.0))
        self.assertEqual(list(wl), list(wl_ref))

        # Immutable tuple -> raises TypeError
        with self.assertRaises(TypeError):
            cf((1.0, 2.0), 3.0)

        # AugAssign and affine variants
        cf_aff = self.compiler.compile_function(_atomic_affine_in_place)
        d1 = [1.0, 2.0, 3.0]
        self.assertEqual(cf_aff(d1, 2.0, 10.0), 3)
        self.assertEqual(d1, [12.0, 14.0, 16.0])

        cf_aug = self.compiler.compile_function(_atomic_augassign_scale)
        d2 = [1.0, 2.0, 3.0]
        self.assertIsNone(cf_aug(d2, 4.0))
        self.assertEqual(d2, [4.0, 8.0, 12.0])

    def test_atomic_inplace_zerocopy_writable_array_d(self) -> None:
        cf = self.compiler.compile_function(impure_scale_in_place)

        # Small writable array('d') (stack buffer path)
        arr = array("d", [1.5, -2.0, 3.25, 4.0])
        cf.reset_stats()
        self.assertEqual(cf(arr, 2.0), 4)
        self.assertEqual(list(arr), [3.0, -4.0, 6.5, 8.0])
        self.assertEqual(cf.stats()["zerocopy_hits"], 1)
        self.assertEqual(cf.stats()["tier1_hits"], 1)

        # Large writable array('d') (heap buffer path)
        big_arr = array("d", [float(i) for i in range(2000)])
        cf.reset_stats()
        self.assertEqual(cf(big_arr, 0.5), 2000)
        self.assertEqual(big_arr[0], 0.0)
        self.assertEqual(big_arr[1999], 999.5)
        self.assertEqual(cf.stats()["zerocopy_hits"], 1)

        # Writable array('d') with NaN -> falls back cleanly with exact IEEE-754 result
        arr_nan = array("d", [1.0, float("nan"), 3.0])
        self.assertEqual(cf(arr_nan, 2.0), 3)
        self.assertEqual(arr_nan[0], 2.0)
        self.assertTrue(math.isnan(arr_nan[1]))
        self.assertEqual(arr_nan[2], 6.0)

        # Read-only memoryview over array('d') -> rejects PyBUF_WRITABLE and raises TypeError
        ro_arr = array("d", [1.0, 2.0, 3.0])
        ro_mv = memoryview(ro_arr).toreadonly()
        with self.assertRaises(TypeError):
            cf(ro_mv, 2.0)
        self.assertEqual(list(ro_arr), [1.0, 2.0, 3.0])

    # -----------------------------------------------------------------------
    # 2. Entry-Hoisted __int128 Interval Proofs & Power-of-2 Modulo Reduction
    # -----------------------------------------------------------------------

    def test_int128_sum_squares_range_proof_and_overflow_traps(self) -> None:
        cf = self.compiler.compile_function(sum_squares_range)
        self.assertIn("unsigned __int128", cf.c_source or "")
        self.assertIn("3037000499ULL", cf.c_source or "")

        # Normal cases (fast proven overflow-free Tier 2 path)
        for start, count in [
            (0, 0),
            (5, 0),
            (5, -3),
            (0, 100),
            (1000, 500),
            (-500, 1000),
            (0, 200_000),
            (3037000499, 1),  # Exact max |i| whose square fits in signed int64!
        ]:
            cf.reset_stats()
            self.assertEqual(cf(start, count), sum_squares_range(start, count))
            self.assertEqual(cf.stats()["tier2_hits"], 1, f"Expected Tier 2 hit on ({start}, {count})")

        # Overflow boundary traps -> MUST deopt cleanly to Tier 1 bigint with exact Python answers!
        for start, count in [
            (3037000500, 1),     # 3037000500^2 > INT64_MAX by 1!
            (-3037000500, 1),    # (-3037000500)^2 > INT64_MAX!
            (2**32, 10),
            (-(2**32), 10),
            (2**80, 5),
            (0, 3_050_000),      # sum_{i=0}^{3049999} i^2 = ~9.457e18 > INT64_MAX!
        ]:
            cf.reset_stats()
            expected = sum_squares_range(start, count)
            actual = cf(start, count)
            self.assertEqual(actual, expected, f"Overflow trap mismatch on ({start}, {count})")
            self.assertGreater(cf.stats()["deopt_overflow"], 0, f"Expected DEOPT_OVERFLOW on ({start}, {count})")

        # Subclass trap
        cf.reset_stats()
        self.assertEqual(cf(WeirdInt(0), 5), sum_squares_range(WeirdInt(0), 5))
        self.assertGreater(cf.stats()["deopt_type"], 0)

    def test_int128_linear_range_sum_and_overflow_traps(self) -> None:
        cf = self.compiler.compile_function(_linear_range_sum)
        self.assertIn("unsigned __int128", cf.c_source or "")

        for start, count in [(0, 100_000), (-50_000, 100_000), (0, 0), (10, -5)]:
            cf.reset_stats()
            self.assertEqual(cf(start, count), _linear_range_sum(start, count))
            self.assertEqual(cf.stats()["tier2_hits"], 1)

        # Overflow trap near INT64_MAX
        cf.reset_stats()
        self.assertEqual(cf(2**62, 10), _linear_range_sum(2**62, 10))
        self.assertGreater(cf.stats()["deopt_overflow"], 0)

    def test_bounded_modulo_lcg_strength_reduction_and_traps(self) -> None:
        cf = self.compiler.compile_function(monte_carlo_pi_lcg)
        # Verify power-of-2 bitmask strength reduction emitted in C source
        self.assertIn("& (int64_t)2147483647LL", cf.c_source or "")

        # Normal positive seeds (fast bitmask-reduced Tier 2 path)
        for seed, steps in [(42, 1000), (0, 500), (2147483647, 500), (42, 0), (42, -10)]:
            cf.reset_stats()
            self.assertAlmostEqual(cf(seed, steps), monte_carlo_pi_lcg(seed, steps), places=12)
            self.assertEqual(cf.stats()["tier2_hits"], 1)

        # Negative seed -> checked fallback branch in Tier 2 -> exact Python result!
        self.assertAlmostEqual(cf(-17, 200), monte_carlo_pi_lcg(-17, 200), places=12)

        # Huge seed overflow trap -> DEOPT_OVERFLOW -> Tier 1 bigint exact Python result!
        cf.reset_stats()
        self.assertAlmostEqual(cf(2**50, 20), monte_carlo_pi_lcg(2**50, 20), places=12)
        self.assertGreater(cf.stats()["deopt_overflow"], 0)

        # Huge bigint seed (> int64) -> entry overflow deopt -> Tier 1 bigint exact result!
        cf.reset_stats()
        self.assertAlmostEqual(cf(2**80, 10), monte_carlo_pi_lcg(2**80, 10), places=12)
        self.assertGreater(cf.stats()["deopt_overflow"], 0)

        # WeirdInt subclass trap
        cf.reset_stats()
        self.assertAlmostEqual(cf(WeirdInt(42), 10), monte_carlo_pi_lcg(WeirdInt(42), 10), places=12)
        self.assertGreater(cf.stats()["deopt_type"], 0)

        # Literal-seeded LCG function
        cf_lit = self.compiler.compile_function(_lcg_literal_seed)
        self.assertIn("& (int64_t)2147483647LL", cf_lit.c_source or "")
        self.assertEqual(cf_lit(5000), _lcg_literal_seed(5000))
        self.assertEqual(cf_lit(-5), _lcg_literal_seed(-5))

    # -----------------------------------------------------------------------
    # 3. 4-Way Unrolled Guard-Coalescing + Prefetching for Boxed list[float]
    # -----------------------------------------------------------------------

    def test_unrolled4_dot_product_all_lengths_and_traps(self) -> None:
        cf = self.compiler.compile_function(dot_product)
        self.assertIn("__builtin_prefetch", cf.c_source or "")
        self.assertIn("PyFloat_CheckExact", cf.c_source or "")

        rng = random.Random(12345)
        # Test lengths covering 0, 1, 2, 3, exact 4, tails 5/7/17, prefetch boundary 19/20/24, and 100
        for n in (0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 19, 20, 24, 100):
            a = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            b = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            cf.reset_stats()
            self.assertAlmostEqual(cf(a, b), dot_product(a, b), places=9, msg=f"Failed at length {n}")
            self.assertEqual(cf.stats()["tier3_hits"], 1)

        # Mixed [int, float] across both 4-pack fast path fallback and tail
        for n in (1, 3, 4, 5, 9, 25):
            a = [i if i % 3 == 0 else float(i) + 0.5 for i in range(n)]
            b = [float(i) - 0.25 if i % 2 == 0 else i for i in range(n)]
            self.assertAlmostEqual(cf(a, b), dot_product(a, b), places=9)

        # WeirdFloat subclass trap at index 0, 2 (inside 4-pack), 4 (tail), and 18
        for pos in (0, 2, 4, 18):
            a = [1.5] * 21
            b = [2.0] * 21
            a[pos] = WeirdFloat(2.0)
            cf.reset_stats()
            self.assertAlmostEqual(cf(a, b), dot_product(a, b), places=9)
            self.assertGreater(cf.stats()["deopt_element"], 0)

        # TypeError trap at index 1 and index 17
        for pos in (1, 17):
            a = [1.0] * 20
            b = [2.0] * 20
            b[pos] = "trap"
            with self.assertRaises(TypeError):
                cf(a, b)

        # NaN and Inf traps -> DEOPT_NUMERIC -> exact IEEE-754 result
        cf.reset_stats()
        self.assertTrue(math.isnan(cf([1.0, 2.0, 3.0, 4.0, float("nan")], [1.0, 1.0, 1.0, 1.0, 1.0])))
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

        cf.reset_stats()
        res_inf = cf([1.0, 2.0, float("inf"), 4.0, 5.0], [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertTrue(math.isinf(res_inf) and res_inf > 0)
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

        # Also check single-list 4-way unrolled reduction (_safe_div_sqrt_local)
        cf_sq = self.compiler.compile_function(_safe_div_sqrt_local)
        self.assertIn("__builtin_prefetch", cf_sq.c_source or "")
        xs = [1.0 + i * 0.25 for i in range(37)]
        self.assertAlmostEqual(cf_sq(xs), _safe_div_sqrt_local(xs), places=9)
        with self.assertRaises(ZeroDivisionError):
            cf_sq([1.0, 2.0, 3.0, 0.0, 5.0])
        with self.assertRaises(ValueError):
            cf_sq([1.0, 2.0, -4.0, 4.0, 5.0])

    # -----------------------------------------------------------------------
    # 4. Fast METH_O Entry Point for 1-Argument Functions
    # -----------------------------------------------------------------------

    def test_meth_o_entry_point_for_single_arg_functions(self) -> None:
        cf_cubic = self.compiler.compile_function(int_cubic)
        self.assertIn("METH_O", cf_cubic.c_source or "")
        self.assertIn("dispatch_call_o", cf_cubic.c_source or "")

        # Normal, overflow, and subclass calls work cleanly
        self.assertEqual(cf_cubic(12345), int_cubic(12345))
        self.assertEqual(cf_cubic(10**10), int_cubic(10**10))
        self.assertEqual(cf_cubic(WeirdInt(5)), int_cubic(WeirdInt(5)))

        # Wrong arity (0 args or 2 args) MUST raise TypeError just like Python!
        with self.assertRaises(TypeError):
            cf_cubic()
        with self.assertRaises(TypeError):
            cf_cubic(1, 2)

        # 1-arg container function also uses METH_O
        cf_ke = self.compiler.compile_function(particle_kinetic_energy)
        self.assertIn("METH_O", cf_ke.c_source or "")
        sample = [{"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0}]
        self.assertAlmostEqual(cf_ke(sample), particle_kinetic_energy(sample), places=10)
        with self.assertRaises(TypeError):
            cf_ke()
        with self.assertRaises(TypeError):
            cf_ke(sample, sample)

        # 2-arg function keeps METH_FASTCALL
        cf_dot = self.compiler.compile_function(dot_product)
        self.assertIn("METH_FASTCALL", cf_dot.c_source or "")


if __name__ == "__main__":
    unittest.main()
