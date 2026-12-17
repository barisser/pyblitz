"""Multi-thread & multi-process concurrency and hardening stress tests for blitzpy."""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import unittest

from blitzpy import SpeculativeCompiler, spec_compile
from blitzpy.workloads import (
    WeirdFloat,
    WeirdInt,
    dot_product,
    impure_scale_in_place,
    int_cubic,
    inv_dist,
    nbody_energy,
    particle_pairwise_repulsion,
    sum_squares_range,
)


class _DriftingCanarySynth:
    def synthesize_tier3_kernel(self, facts, kernel_sig, feedback=None):
        return (
            """
double total = 5.0; /* biased kernel to trigger concurrent canary self-healing */
for (Py_ssize_t i = 0; i < _len_a; i++) {
    PyObject *oa = PyList_GET_ITEM(a, i);
    PyObject *ob = PyList_GET_ITEM(b, i);
    if (!PyFloat_CheckExact(oa) || !PyFloat_CheckExact(ob)) return DEOPT_ELEMENT;
    total += PyFloat_AS_DOUBLE(oa) * PyFloat_AS_DOUBLE(ob);
}
*_out_val = total;
return EXEC_OK;
""",
            "drifting canary test kernel",
        )


class TestThreadSafetyHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(provider="offline", cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_concurrent_parallel_nbody_and_zerocopy_atomic_stats(self) -> None:
        """8 threads concurrently invoke parallel 8-core nbody_energy (N=550) & zero-copy dot_product."""
        cf_nb = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        cf_dot = self.compiler.compile_function(dot_product)

        rng = random.Random(7)
        n = 550  # >= 512 threshold -> triggers persistent 8-core pthread worker pool!
        xs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
        ys = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
        zs = array("d", (rng.uniform(-5.0, 5.0) for _ in range(n)))
        ms = array("d", (rng.uniform(0.5, 2.0) for _ in range(n)))
        expected_nb = nbody_energy(xs, ys, zs, ms)

        a = array("d", (rng.uniform(-3.0, 3.0) for _ in range(2000)))
        b = array("d", (rng.uniform(-3.0, 3.0) for _ in range(2000)))
        expected_dot = dot_product(a, b)

        cf_nb.reset_stats()
        cf_dot.reset_stats()

        n_threads = 8
        iters = 15
        barrier = threading.Barrier(n_threads)

        def worker(_tid: int) -> None:
            barrier.wait()
            for _ in range(iters):
                r_nb = cf_nb(xs, ys, zs, ms)
                assert math.isclose(r_nb, expected_nb, rel_tol=1e-7), f"{r_nb} != {expected_nb}"
                r_dot = cf_dot(a, b)
                assert math.isclose(r_dot, expected_dot, rel_tol=1e-7), f"{r_dot} != {expected_dot}"

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

        total_calls = n_threads * iters
        st_nb = cf_nb.stats()
        self.assertEqual(st_nb["tier3_hits"], total_calls)
        self.assertEqual(st_nb["zerocopy_hits"], total_calls)
        self.assertEqual(st_nb["parallel_hits"], total_calls)

        st_dot = cf_dot.stats()
        self.assertEqual(st_dot["tier3_hits"], total_calls)
        self.assertEqual(st_dot["zerocopy_hits"], total_calls)

    def test_concurrent_mixed_normal_and_traps_circuit_breaker(self) -> None:
        """8 threads concurrently send normal ints, overflow bigints, and WeirdInt subclasses."""
        cf_sq = self.compiler.compile_function(sum_squares_range)
        cf_cb = self.compiler.compile_function(int_cubic)
        cf_sq.reset_stats()
        cf_cb.reset_stats()

        exp_sq_ok = sum_squares_range(0, 500)
        exp_sq_ov = sum_squares_range(2**35, 8)
        exp_cb_ok = int_cubic(1234)
        exp_cb_ov = int_cubic(10**12)
        exp_cb_weird = int_cubic(WeirdInt(5))

        n_threads = 8
        iters = 30
        barrier = threading.Barrier(n_threads)

        def worker(tid: int) -> None:
            barrier.wait()
            for j in range(iters):
                if (tid + j) % 3 == 0:
                    assert cf_sq(2**35, 8) == exp_sq_ov
                    assert cf_cb(10**12) == exp_cb_ov
                elif (tid + j) % 3 == 1:
                    assert cf_sq(0, 500) == exp_sq_ok
                    assert cf_cb(WeirdInt(5)) == exp_cb_weird
                else:
                    assert cf_sq(0, 500) == exp_sq_ok
                    assert cf_cb(1234) == exp_cb_ok

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

        total_calls = n_threads * iters
        st_sq = cf_sq.stats()
        self.assertEqual(
            st_sq["tier3_hits"] + st_sq["tier2_hits"] + st_sq["tier1_hits"] + st_sq["tier0_hits"],
            total_calls,
        )
        st_cb = cf_cb.stats()
        self.assertEqual(
            st_cb["tier3_hits"] + st_cb["tier2_hits"] + st_cb["tier1_hits"] + st_cb["tier0_hits"],
            total_calls,
        )

    def test_concurrent_atomic_inplace_mutation_and_partial_traps(self) -> None:
        """8 threads concurrently run atomic in-place scaling (lists, array('d'), subclasses, and traps)."""
        cf = self.compiler.compile_function(impure_scale_in_place)
        cf.reset_stats()

        n_threads = 8
        iters = 25
        barrier = threading.Barrier(n_threads)

        def worker(tid: int) -> None:
            barrier.wait()
            for j in range(iters):
                mode = (tid + j) % 4
                if mode == 0:
                    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
                    assert cf(xs, 3.0) == 5
                    assert xs == [3.0, 6.0, 9.0, 12.0, 15.0]
                elif mode == 1:
                    arr = array("d", [2.0, 4.0, 6.0, 8.0])
                    assert cf(arr, 0.5) == 4
                    assert list(arr) == [1.0, 2.0, 3.0, 4.0]
                elif mode == 2:
                    trap = [1.0, 2.0, "trap", 4.0]
                    try:
                        cf(trap, 3.0)
                        raise AssertionError("Expected TypeError")
                    except TypeError:
                        # ZERO bytes modified!
                        assert trap == [1.0, 2.0, "trap", 4.0]
                else:
                    sub = [WeirdFloat(2.0), 3.0]
                    assert cf(sub, 4.0) == 2
                    assert sub == [50.0, 12.0]

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

        self.assertGreater(cf.stats()["zerocopy_hits"], 0)

    def test_concurrent_canary_self_healing_latch(self) -> None:
        """8 threads concurrently hit a drifting Tier 3 kernel; canary atomically latches Tier 3 off."""
        cf = self.compiler.compile_function(
            dot_product,
            synthesizer=_DriftingCanarySynth(),
            test_cases=None,
        )
        cf.set_canary(interval=4, rtol=1e-7)
        cf.reset_stats()

        a, b, expected = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 32.0
        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(_tid: int) -> None:
            barrier.wait()
            for _ in range(20):
                _ = cf(a, b)

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(worker, range(n_threads)))

        st = cf.stats()
        self.assertGreaterEqual(st["canary_trips"], 1)

        # Once latched off, ALL subsequent calls across all threads MUST hit Tier 2 with exact 32.0!
        cf.reset_stats()
        for _ in range(20):
            self.assertAlmostEqual(cf(a, b), expected, places=10)
        st_after = cf.stats()
        self.assertEqual(st_after["tier3_hits"], 0)
        self.assertEqual(st_after["tier2_hits"], 20)

    def test_concurrent_build_cache_threads_and_subprocesses(self) -> None:
        """8 threads + 4 OS processes race compiling the same uncached function into one cache dir."""
        # Part 1: 8 threads in-process
        t_cache = self.cache_dir / "thread_cache"
        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def compile_worker(_tid: int) -> tuple[bool, float]:
            comp = SpeculativeCompiler(provider="offline", cache_dir=t_cache)
            barrier.wait()
            cf = comp.compile_function(dot_product)
            return cf.from_cache, cf([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            results = list(ex.map(compile_worker, range(n_threads)))

        cache_hits = sum(1 for hit, _ in results if hit)
        self.assertEqual(cache_hits, n_threads - 1)  # Compiled once, 7 cache hits!
        for _, val in results:
            self.assertAlmostEqual(val, 32.0, places=10)

        # Zero orphan temp .c/.so files left behind
        orphans = [p.name for p in t_cache.iterdir() if p.name.startswith("._blitzpy_") and not p.name.endswith(".lock")]
        self.assertEqual(orphans, [])

        # Part 2: 4 separate OS subprocesses racing on a fresh shared cache dir
        p_cache = self.cache_dir / "proc_cache"
        root = Path(__file__).resolve().parent.parent
        code = (
            "from pathlib import Path; "
            "from blitzpy import SpeculativeCompiler; "
            "from blitzpy.workloads import particle_pairwise_repulsion; "
            f"comp = SpeculativeCompiler(cache_dir=Path({str(p_cache)!r})); "
            "cf = comp.compile_function(particle_pairwise_repulsion); "
            "pts = [{'x': 0.0, 'y': 0.0, 'mass': 1.0}, {'x': 1.0, 'y': 2.0, 'mass': 2.0}]; "
            "print(round(cf(pts), 6))"
        )
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", code],
                cwd=str(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        outputs = []
        for pr in procs:
            out, err = pr.communicate(timeout=30)
            self.assertEqual(pr.returncode, 0, f"Subprocess failed: {err}")
            outputs.append(out.strip())
        self.assertEqual(len(set(outputs)), 1)
        orphans_p = [p.name for p in p_cache.iterdir() if p.name.startswith("._blitzpy_") and not p.name.endswith(".lock")]
        self.assertEqual(orphans_p, [])

    def test_lazy_spec_compile_thread_safe_init(self) -> None:
        """8 threads race on the very first call to a lazy @spec_compile function."""
        lazy_cache = self.cache_dir / "lazy_cache"

        @spec_compile(lazy=True, cache_dir=lazy_cache)
        def lazy_norm_sq(xs):
            total = 0.0
            for i in range(len(xs)):
                total += xs[i] * xs[i]
            return total

        n_threads = 8
        barrier = threading.Barrier(n_threads)
        xs = [1.5, -2.5, 3.0, 4.0]
        expected = sum(x * x for x in xs)

        def worker(_tid: int) -> float:
            barrier.wait()
            return lazy_norm_sq(xs)

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            vals = list(ex.map(worker, range(n_threads)))

        for v in vals:
            self.assertAlmostEqual(v, expected, places=10)
        self.assertEqual(lazy_norm_sq.stats()["tier3_hits"], n_threads)


if __name__ == "__main__":
    unittest.main()
