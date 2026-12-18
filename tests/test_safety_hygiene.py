"""Tests for Round-2 Safety & Hygiene:
1. Tier 1 non-atomic impure `_did_mutate` no-replay exception propagation (SOUNDNESS.md §5.4).
2. Preservation of Tier 1 atomic in-place 0-byte partial mutation guarantee (`impure_scale_in_place`).
3. Gated C preamble emission (fast-math & spin-pool runtime emitted only when referenced).
4. Cross-architecture compiler flags (`get_platform_arch_flags`).
"""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import tempfile
import unittest

from benchmarks.pyperf_suite import log_sum_exp
from blitzpy.compiler import SpeculativeCompiler
from blitzpy.models import GatePolicy
from blitzpy.native_builder import get_platform_arch_flags
from blitzpy.static_analyzer import analyze_function
from blitzpy.workloads import (
    impure_scale_in_place,
    int_cubic,
    inv_dist,
    nbody_energy,
    sum_squares_range,
)


def scale_two_containers(a: list, b: list) -> None:
    """General non-atomic impure function mutating two passed-in lists."""
    for i in range(len(a)):
        a[i] = a[i] * 2.0
        b[i] = b[i] + 1.0


def tuple_unpack_two_containers(a: list, b: list) -> None:
    """Tuple-unpacking subscript assignment across two containers."""
    for i in range(len(a)):
        a[i], b[i] = a[i] * 2.0, a[i] + 1.0


def conditional_append_reciprocals(xs: list, vals: list) -> None:
    """Conditional append onto a caller-owned list."""
    for i in range(len(vals)):
        v = vals[i]
        if v >= 0.0:
            xs.append(1.0 / v)


def append_sqrts(xs: list, vals: list) -> None:
    """Caller-owned list append with math.sqrt domain check mid-loop."""
    for i in range(len(vals)):
        xs.append(math.sqrt(vals[i]))


def mutating_set_add_reciprocals(out: set, vals: list) -> None:
    """Caller-owned set mutation via generic MUTATING_METHODS (.add)."""
    for i in range(len(vals)):
        out.add(1.0 / vals[i])


class TestTier1ImpureNoReplay(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.compiler = SpeculativeCompiler(cache_dir=Path(self._td.name))

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_multi_container_mid_loop_typeerror_no_replay(self) -> None:
        facts = analyze_function(scale_two_containers)
        self.assertFalse(facts.is_pure)
        self.assertIsNone(facts.atomic_inplace_target)

        cf = self.compiler.compile_function(scale_two_containers)
        self.assertEqual(cf.plan.gate_policy, GatePolicy.CONSERVATIVE_ONLY)
        self.assertIsNotNone(cf.c_source)
        self.assertIn("int _did_mutate = 0;", cf.c_source or "")

        # Happy path runs in Tier 1
        a_ok, b_ok = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
        a_ref_ok, b_ref_ok = list(a_ok), list(b_ok)
        cf.reset_stats()
        cf(a_ok, b_ok)
        scale_two_containers(a_ref_ok, b_ref_ok)
        self.assertEqual(a_ok, a_ref_ok)
        self.assertEqual(b_ok, b_ref_ok)
        self.assertEqual(cf.stats()["tier1_hits"], 1)
        self.assertEqual(cf.stats()["tier0_hits"], 0)

        # Mid-loop trap at index 2: elements 0 and 1 must be mutated EXACTLY ONCE (no Tier 0 replay!)
        a_nat, b_nat = [1.0, 2.0, "trap", 4.0], [10.0, 20.0, 30.0, 40.0]
        a_py, b_py = list(a_nat), list(b_nat)

        cf.reset_stats()
        with self.assertRaises(TypeError):
            cf(a_nat, b_nat)
        with self.assertRaises(TypeError):
            scale_two_containers(a_py, b_py)

        self.assertEqual(a_nat, [2.0, 4.0, "trap", 4.0])
        self.assertEqual(b_nat, [11.0, 21.0, 30.0, 40.0])
        self.assertEqual(a_nat, a_py)
        self.assertEqual(b_nat, b_py)
        # Propagated EXEC_PYERR directly from Tier 1 without falling back to Tier 0!
        self.assertEqual(cf.stats()["tier0_hits"], 0)

    def test_multi_container_pre_mutation_error_deopts_cleanly(self) -> None:
        cf = self.compiler.compile_function(scale_two_containers)
        a_nat, b_nat = ["trap", 2.0], [10.0, 20.0]
        a_py, b_py = list(a_nat), list(b_nat)

        cf.reset_stats()
        with self.assertRaises(TypeError):
            cf(a_nat, b_nat)
        with self.assertRaises(TypeError):
            scale_two_containers(a_py, b_py)

        self.assertEqual(a_nat, a_py)
        self.assertEqual(b_nat, b_py)
        # Before any mutation (_did_mutate == 0), Tier 1 still deopts cleanly to Tier 0
        self.assertEqual(cf.stats()["tier0_hits"], 1)

    def test_tuple_unpack_mid_statement_indexerror_no_replay(self) -> None:
        cf = self.compiler.compile_function(tuple_unpack_two_containers)
        # b is shorter than a: at i=2, a[2] succeeds (setting _did_mutate=1), then b[2] raises IndexError!
        a_nat, b_nat = [1.0, 2.0, 3.0], [10.0, 20.0]
        a_py, b_py = list(a_nat), list(b_nat)

        cf.reset_stats()
        with self.assertRaises(IndexError):
            cf(a_nat, b_nat)
        with self.assertRaises(IndexError):
            tuple_unpack_two_containers(a_py, b_py)

        self.assertEqual(a_nat, [2.0, 4.0, 6.0])
        self.assertEqual(b_nat, [2.0, 3.0])
        self.assertEqual(a_nat, a_py)
        self.assertEqual(b_nat, b_py)
        self.assertEqual(cf.stats()["tier0_hits"], 0)

    def test_conditional_append_zerodivision_no_double_append(self) -> None:
        facts = analyze_function(conditional_append_reciprocals)
        self.assertFalse(facts.is_pure)
        self.assertIsNone(facts.atomic_inplace_target)

        cf = self.compiler.compile_function(conditional_append_reciprocals)
        self.assertEqual(cf.plan.gate_policy, GatePolicy.CONSERVATIVE_ONLY)

        xs_nat: list[float] = []
        xs_py: list[float] = []
        vals = [2.0, -5.0, 4.0, 0.0, 8.0]

        cf.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf(xs_nat, vals)
        with self.assertRaises(ZeroDivisionError):
            conditional_append_reciprocals(xs_py, vals)

        self.assertEqual(xs_nat, [0.5, 0.25])
        self.assertEqual(xs_nat, xs_py)
        self.assertEqual(cf.stats()["tier0_hits"], 0)

        # Pre-mutation ZeroDivisionError (at index 0) falls back cleanly to Tier 0
        xs_pre: list[float] = []
        cf.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf(xs_pre, [0.0, 2.0])
        self.assertEqual(xs_pre, [])
        self.assertEqual(cf.stats()["tier0_hits"], 1)

    def test_append_math_domain_error_mid_loop_no_replay(self) -> None:
        cf = self.compiler.compile_function(append_sqrts)
        xs_nat: list[float] = []
        xs_py: list[float] = []
        vals = [4.0, 9.0, -1.0, 16.0]

        cf.reset_stats()
        with self.assertRaises(ValueError):
            cf(xs_nat, vals)
        with self.assertRaises(ValueError):
            append_sqrts(xs_py, vals)

        self.assertEqual(xs_nat, [2.0, 3.0])
        self.assertEqual(xs_nat, xs_py)
        self.assertEqual(cf.stats()["tier0_hits"], 0)

    def test_generic_mutating_method_no_replay(self) -> None:
        cf = self.compiler.compile_function(mutating_set_add_reciprocals)
        out_nat: set[float] = set()
        out_py: set[float] = set()
        vals = [2.0, 4.0, 0.0, 8.0]

        cf.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf(out_nat, vals)
        with self.assertRaises(ZeroDivisionError):
            mutating_set_add_reciprocals(out_py, vals)

        self.assertEqual(out_nat, {0.5, 0.25})
        self.assertEqual(out_nat, out_py)
        self.assertEqual(cf.stats()["tier0_hits"], 0)

    def test_atomic_inplace_preserves_zero_byte_partial_mutation(self) -> None:
        facts = analyze_function(impure_scale_in_place)
        self.assertFalse(facts.is_pure)
        self.assertEqual(facts.atomic_inplace_target, "xs")

        cf = self.compiler.compile_function(impure_scale_in_place)
        self.assertEqual(cf.plan.gate_policy, GatePolicy.CONSERVATIVE_ONLY)

        # Trap at index 2 must leave elements 0 and 1 100% untouched (stronger atomic contract!)
        xs = [1.0, 2.0, "trap", 4.0]
        cf.reset_stats()
        with self.assertRaises(TypeError):
            cf(xs, 3.0)
        self.assertEqual(xs, [1.0, 2.0, "trap", 4.0])
        self.assertEqual(cf.stats()["tier0_hits"], 0)

        # Writable array('d') fast path still succeeds zero-copy
        arr = array("d", [1.0, 2.0, 3.0, 4.0])
        cf.reset_stats()
        cf(arr, 2.5)
        self.assertEqual(list(arr), [2.5, 5.0, 7.5, 10.0])
        self.assertEqual(cf.stats()["zerocopy_hits"], 1)


class TestGatedCPreambleEmission(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.compiler = SpeculativeCompiler(cache_dir=Path(self._td.name))

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_sequential_non_transcendental_omits_pool_and_simd_math(self) -> None:
        for fn, sample_args in ((int_cubic, (7,)), (sum_squares_range, (0, 100))):
            cf = self.compiler.compile_function(fn)
            src = cf.c_source or ""
            self.assertNotIn("_blitzpy_pool_run", src, f"{fn.__name__} should not emit spin pool runtime")
            self.assertNotIn("_blitzpy_fast_exp", src, f"{fn.__name__} should not emit SIMD math helpers")
            self.assertNotIn("arm_neon.h", src, f"{fn.__name__} should not pull in <arm_neon.h>")
            self.assertLess(len(src.splitlines()), 800, f"{fn.__name__} generated C should stay lean")
            self.assertEqual(cf(*sample_args), fn(*sample_args))

    def test_parallel_kernel_emits_spin_pool_only(self) -> None:
        cf = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        src = cf.c_source or ""
        self.assertIn("_blitzpy_pool_run", src)
        self.assertNotIn("_blitzpy_fast_exp", src)
        xs = [0.0, 1.0, 2.0, 3.0]
        ys = [0.5, 1.5, 2.5, 3.5]
        zs = [1.0, 0.0, 1.0, 0.0]
        ms = [1.0, 2.0, 1.5, 0.5]
        self.assertAlmostEqual(cf(xs, ys, zs, ms), nbody_energy(xs, ys, zs, ms), places=10)

    def test_transcendental_kernel_emits_simd_math_only(self) -> None:
        def seq_exp_recurrence(x: float, n: int) -> float:
            acc = x
            for _ in range(n):
                acc = math.sin(acc) + 0.5 * math.exp(-abs(acc))
            return acc

        cf = self.compiler.compile_function(seq_exp_recurrence)
        src = cf.c_source or ""
        self.assertIn("_blitzpy_fast_exp", src)
        self.assertNotIn("_blitzpy_pool_run", src)
        self.assertAlmostEqual(cf(0.75, 20), seq_exp_recurrence(0.75, 20), places=9)

        # log_sum_exp uses both SIMD math and the spin pool for multi-core online LSE
        cf_lse = self.compiler.compile_function(log_sum_exp)
        src_lse = cf_lse.c_source or ""
        self.assertIn("_blitzpy_fast_exp", src_lse)
        self.assertIn("_blitzpy_pool_run", src_lse)
        xs = [0.1 * i for i in range(64)]
        self.assertAlmostEqual(cf_lse(xs), log_sum_exp(xs), places=8)


class TestCrossArchCompilerFlags(unittest.TestCase):
    def test_darwin_arm64(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("Darwin", "arm64"),
            ["-undefined", "dynamic_lookup", "-mcpu=native"],
        )
        self.assertEqual(
            get_platform_arch_flags("Darwin", "ARM64"),
            ["-undefined", "dynamic_lookup", "-mcpu=native"],
        )

    def test_darwin_x86_64(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("Darwin", "x86_64"),
            ["-undefined", "dynamic_lookup", "-march=native"],
        )

    def test_darwin_other(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("Darwin", "ppc64"),
            ["-undefined", "dynamic_lookup"],
        )

    def test_linux_x86_64(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("Linux", "x86_64"),
            ["-march=native"],
        )

    def test_linux_aarch64_and_arm64(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("Linux", "aarch64"),
            ["-mcpu=native"],
        )
        self.assertEqual(
            get_platform_arch_flags("Linux", "arm64"),
            ["-mcpu=native"],
        )
        self.assertEqual(
            get_platform_arch_flags("Linux", "AARCH64"),
            ["-mcpu=native"],
        )

    def test_other_posix(self) -> None:
        self.assertEqual(
            get_platform_arch_flags("FreeBSD", "amd64"),
            ["-march=native"],
        )


if __name__ == "__main__":
    unittest.main()
