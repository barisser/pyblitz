"""Tests for pure integer parallel reductions, fast exact divisibility, and BoolOp short-circuiting."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from benchmarks.pyperf_suite import mandelbrot_count
from pyblitz import SpeculativeCompiler
from pyblitz.static_analyzer import analyze_function
from pyblitz.workloads import WeirdInt


def _count_primes_range(start, count):
    total = 0
    for n in range(start, start + count):
        if n < 2:
            continue
        if n == 2 or n == 3:
            total += 1
            continue
        if n % 2 == 0 or n % 3 == 0:
            continue
        is_prime = 1
        d = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                is_prime = 0
                break
            d += 6
        if is_prime:
            total += 1
    return total


def _short_circuit_and(a, b):
    if b != 0 and a % b == 0:
        return 1
    return 0


def _short_circuit_or(a, b):
    if b == 0 or a % b == 0:
        return 1
    return 0


def _divisibility_cases(a, b):
    score = 0
    if a % 2 == 0:
        score += 1
    if a % 4 != 0:
        score += 2
    if 0 == a % 3:
        score += 4
    if a % -3 == 0:
        score += 8
    if a % -1 == 0:
        score += 16
    if a % b == 0:
        score += 32
    if 0 != a % b:
        score += 64
    return score


def _huge_parallel_sum(n, inc):
    total = 0
    for i in range(n):
        s = 0
        for j in range(2):
            s += inc
        total += s
    return total


def _bad_outer_break(n):
    total = 0
    for i in range(n):
        if i == 10:
            break
        for j in range(2):
            total += j
    return total


def _bad_loop_carried_local(n):
    total = 0
    for i in range(n):
        if i == 0:
            prev = 1
        for j in range(2):
            total += prev
        prev = i
    return total


def _bad_nonzero_init(n):
    total = 5
    for i in range(n):
        for j in range(2):
            total += 1
    return total


def _bad_read_acc(n):
    total = 0
    for i in range(n):
        for j in range(2):
            if total < 10:
                total += 1
    return total


class TestIntParallelAndDivisibility(unittest.TestCase):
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

    def test_static_analyzer_parallel_int_detection_and_rejections(self) -> None:
        self.assertEqual(analyze_function(_count_primes_range).parallel_reduction_var, "total")
        self.assertEqual(analyze_function(mandelbrot_count).parallel_reduction_var, "count")
        self.assertEqual(analyze_function(_huge_parallel_sum).parallel_reduction_var, "total")

        self.assertIsNone(analyze_function(_bad_outer_break).parallel_reduction_var)
        self.assertIsNone(analyze_function(_bad_loop_carried_local).parallel_reduction_var)
        self.assertIsNone(analyze_function(_bad_nonzero_init).parallel_reduction_var)
        self.assertIsNone(analyze_function(_bad_read_acc).parallel_reduction_var)

    def test_short_circuit_boolop_avoids_rhs_div_zero(self) -> None:
        cf_and = self.compiler.compile_function(_short_circuit_and)
        cf_or = self.compiler.compile_function(_short_circuit_or)

        for a, b in [(10, 0), (10, 5), (10, 3), (-12, 4), (0, 0), (0, 7)]:
            self.assertEqual(cf_and(a, b), _short_circuit_and(a, b))
            self.assertEqual(cf_or(a, b), _short_circuit_or(a, b))

        # Short-circuiting on b == 0 must stay on Tier 2 without deopting to Tier 1/0!
        self.assertEqual(cf_and.stats()["deopt_numeric"], 0)
        self.assertEqual(cf_or.stats()["deopt_numeric"], 0)
        self.assertGreater(cf_and.stats()["tier2_hits"], 0)
        self.assertGreater(cf_or.stats()["tier2_hits"], 0)

    def test_fast_divisibility_exactness_including_negatives_and_int64_min(self) -> None:
        cf = self.compiler.compile_function(_divisibility_cases)
        int64_min = -(1 << 63)
        pairs = [
            (0, 1),
            (0, -1),
            (12, 3),
            (12, -3),
            (-12, 3),
            (-12, -3),
            (-7, 3),
            (-7, -3),
            (7, -3),
            (int64_min, -1),
            (int64_min, 2),
            (int64_min, 3),
            (int64_min + 1, -1),
        ]
        for a, b in pairs:
            self.assertEqual(cf(a, b), _divisibility_cases(a, b), f"Mismatch for ({a}, {b})")

        with self.assertRaises(ZeroDivisionError):
            cf(10, 0)

    def test_parallel_primes_accuracy_and_traps(self) -> None:
        cf = self.compiler.compile_function(_count_primes_range)
        self.assertIn("_tier2_trampoline", cf.c_source)

        # Sequential (< 48) and empty/negative ranges
        for args in [(0, 30), (0, 0), (10, -5), (-20, 40), (100, 20)]:
            self.assertEqual(cf(*args), _count_primes_range(*args), f"Mismatch for {args}")
        self.assertEqual(cf.stats()["parallel_hits"], 0)

        # Parallel (>= 48), including negative start and 13-digit primes
        for args in [(-50, 150), (0, 500), (1_000_000_000_000, 1000)]:
            self.assertEqual(cf(*args), _count_primes_range(*args), f"Mismatch for {args}")
        self.assertGreaterEqual(cf.stats()["parallel_hits"], 3)

        # Trap 1: > int64 bigint input (21-digit numbers) -> clean DEOPT_OVERFLOW
        self.assertEqual(cf(10**20 + 2, 5), _count_primes_range(10**20 + 2, 5))
        self.assertGreater(cf.stats()["deopt_overflow"], 0)

        # Trap 2: start + count overflows INT64_MAX (both args fit in int64!)
        self.assertEqual(
            cf((1 << 63) - 4, 8),
            _count_primes_range((1 << 63) - 4, 8),
        )

        # Trap 3: WeirdInt subclass -> caught by PyLong_CheckExact
        self.assertEqual(
            cf(WeirdInt(100), 20),
            _count_primes_range(WeirdInt(100), 20),
        )

    def test_parallel_partial_sum_overflow_deopts_cleanly(self) -> None:
        cf = self.compiler.compile_function(_huge_parallel_sum)
        # Normal parallel execution fits in int64
        self.assertEqual(cf(200, 3), _huge_parallel_sum(200, 3))
        self.assertGreater(cf.stats()["parallel_hits"], 0)

        # Overflowing parallel reduction -> clean DEOPT_OVERFLOW -> exact Python bigint!
        big_inc = 1 << 60
        self.assertEqual(cf(100, big_inc), _huge_parallel_sum(100, big_inc))
        self.assertGreater(cf.stats()["deopt_overflow"], 0)

    def test_mandelbrot_parallel_exact_match(self) -> None:
        cf = self.compiler.compile_function(mandelbrot_count)
        for args in [(16, 16, 20), (64, 64, 40), (80, 60, 50), (10, 0, 10)]:
            self.assertEqual(cf(*args), mandelbrot_count(*args))
        self.assertGreater(cf.stats()["parallel_hits"], 0)
        self.assertEqual(cf(WeirdInt(4), 4, 10), mandelbrot_count(WeirdInt(4), 4, 10))

    def test_demo_big_primes_cli_end_to_end(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        demo_path = repo_root / "examples" / "demo_big_primes.py"
        out_json = self.cache_dir / "demo_primes.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(demo_path),
                "--only",
                "cpython,pyblitz",
                "--seconds",
                "0.3",
                "--start",
                "1000000000000",
                "--json",
                str(out_json),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(out_json.exists())
        data = json.loads(out_json.read_text(encoding="utf-8"))
        by_tech = {row["tech"]: row for row in data["results"]}
        self.assertIn("cpython", by_tech)
        self.assertIn("pyblitz", by_tech)
        self.assertTrue(by_tech["cpython"]["ok"])
        self.assertTrue(by_tech["pyblitz"]["ok"])
        self.assertTrue(by_tech["cpython"]["prefix_ok"])
        self.assertTrue(by_tech["pyblitz"]["prefix_ok"])
        self.assertGreater(
            by_tech["pyblitz"]["primes_per_sec"],
            by_tech["cpython"]["primes_per_sec"] * 20.0,
        )
        for trap_name, trap_res in by_tech["pyblitz"]["traps"].items():
            self.assertEqual(trap_res["status"], "PASS", f"pyblitz failed trap {trap_name}: {trap_res}")


if __name__ == "__main__":
    unittest.main()
