"""Regression & soundness tests for Sprint 1 improvements:
- CLI cache path resolution & portable AOT module builds
- Tier 3 unequal-length multi-list execution & proven bounds safety
- Subprocess crash-isolated verification for LLM-synthesized C kernels
- Tier 1 atomic in-place TLS scratch + branchless SIMD non-finite detection & thread safety
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest

from blitzpy import SpeculativeCompiler, build_aot_artifact
from blitzpy.cli import _default_cache_dir
from blitzpy.verifier import TestCase
from blitzpy.workloads import dot_product, impure_scale_in_place


def _conv1d_sum(sig: list[float], kern: list[float]) -> float:
    n = len(sig)
    m = len(kern)
    total = 0.0
    for i in range(n - m + 1):
        for j in range(m):
            total += sig[i + j] * kern[j]
    return total


def _oob_range_sum(xs: list[float], n: int) -> float:
    total = 0.0
    for i in range(n):
        total += xs[i]
    return total


class _CrashingThenValidSynthesizer:
    """Attempt 1 triggers SIGSEGV; attempt 2 returns a valid dot product kernel."""

    def __init__(self) -> None:
        self.attempts = 0
        self.feedbacks: list[str | None] = []

    def synthesize_tier3_kernel(self, facts, kernel_sig, feedback=None):
        self.attempts += 1
        self.feedbacks.append(feedback)
        if self.attempts == 1:
            return "volatile int *p = (volatile int *)0; *p = 42; return EXEC_OK;", "segfault kernel"
        return (
            """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_a; i++) {
    PyObject *oa = PyList_GET_ITEM(a, i);
    PyObject *ob = PyList_GET_ITEM(b, i);
    if (!PyFloat_CheckExact(oa) || !PyFloat_CheckExact(ob)) return DEOPT_ELEMENT;
    total += PyFloat_AS_DOUBLE(oa) * PyFloat_AS_DOUBLE(ob);
}
*_out_val = total;
return EXEC_OK;
""",
            "repaired valid dot product kernel",
        )


class _AlwaysCrashingSynthesizer:
    """Always triggers SIGSEGV to verify clean fallback to deterministic AST codegen."""

    def __init__(self) -> None:
        self.attempts = 0

    def synthesize_tier3_kernel(self, facts, kernel_sig, feedback=None):
        self.attempts += 1
        return "volatile int *p = (volatile int *)0; *p = 99; return EXEC_OK;", "always segfault"


class TestSprint1Improvements(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_default_cache_dir_env_override(self) -> None:
        prev = os.environ.get("BLITZPY_CACHE_DIR")
        try:
            custom = str(self.cache_dir / "custom_cache")
            os.environ["BLITZPY_CACHE_DIR"] = custom
            self.assertEqual(_default_cache_dir().resolve(), Path(custom).resolve())
        finally:
            if prev is None:
                os.environ.pop("BLITZPY_CACHE_DIR", None)
            else:
                os.environ["BLITZPY_CACHE_DIR"] = prev

    def test_portable_aot_module_omits_local_paths(self) -> None:
        script = self.cache_dir / "mini_math.py"
        script.write_text(
            "def sum_sq(xs):\n"
            "    total = 0.0\n"
            "    for x in xs:\n"
            "        total += x * x\n"
            "    return total\n",
            encoding="utf-8",
        )
        res = build_aot_artifact(
            script_path=script,
            output_dir=self.cache_dir / "dist_portable",
            as_module=True,
            portable=True,
        )
        self.assertTrue(res.all_verified)
        manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["pythonpath_hints"], [])

    def test_tier3_unequal_length_lists_and_zerocopy(self) -> None:
        cf = self.compiler.compile_function(
            _conv1d_sum,
            test_cases=[
                TestCase("unequal_boxed", "normal", ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.5, -1.0, 2.0])),
                TestCase("empty_sig", "edge", ([], [1.0, 2.0])),
            ],
        )
        self.assertTrue(cf.verification is not None and cf.verification.all_passed)
        self.assertIn(3, cf.verification.active_tiers)

        sig = [float(i % 13) * 0.25 for i in range(200)]
        kern = [0.2, -0.5, 1.0, -0.5, 0.2]
        expected = _conv1d_sum(sig, kern)

        cf.reset_stats()
        self.assertAlmostEqual(cf(sig, kern), expected, places=9)
        self.assertEqual(cf.stats()["tier3_hits"], 1)

        cf.reset_stats()
        self.assertAlmostEqual(cf(array("d", sig), array("d", kern)), expected, places=9)
        st = cf.stats()
        self.assertEqual(st["tier3_hits"], 1)
        self.assertEqual(st["zerocopy_hits"], 1)

    def test_tier3_coindexed_and_unbounded_oob_safety(self) -> None:
        # 1. Co-indexed lists: len(b) > len(a) runs on Tier 3; len(b) < len(a) deopts & raises IndexError
        cf_dot = self.compiler.compile_function(dot_product)
        cf_dot.reset_stats()
        self.assertAlmostEqual(cf_dot([1.0, 2.0], [3.0, 4.0, 5.0]), 11.0, places=10)
        self.assertEqual(cf_dot.stats()["tier3_hits"], 1)

        cf_dot.reset_stats()
        with self.assertRaises(IndexError):
            cf_dot([1.0, 2.0, 3.0], [4.0])
        self.assertGreaterEqual(cf_dot.stats()["deopt_length"], 1)

        # 2. Range bounded by int param `n` > len(xs) must NOT read out of bounds in Tier 3
        cf_oob = self.compiler.compile_function(_oob_range_sum, force_tier3=True)
        cf_oob.reset_stats()
        self.assertAlmostEqual(cf_oob([1.0, 2.0, 3.0], 3), 6.0, places=10)
        self.assertEqual(cf_oob.stats()["tier3_hits"], 1)

        cf_oob.reset_stats()
        with self.assertRaises(IndexError):
            cf_oob([1.0, 2.0, 3.0], 10)
        self.assertGreaterEqual(cf_oob.stats()["deopt_length"], 1)

    def test_subprocess_crash_isolation_repairs_and_falls_back(self) -> None:
        # Case A: attempt 1 segfaults in child process -> caught & repaired on attempt 2
        synth_ok = _CrashingThenValidSynthesizer()
        cf = self.compiler.compile_function(
            dot_product,
            test_cases=[TestCase("normal", "normal", ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))],
            synthesizer=synth_ok,
        )
        self.assertEqual(synth_ok.attempts, 2)
        self.assertIn("Crash/hang", synth_ok.feedbacks[1] or "")
        self.assertTrue(cf.verification is not None and cf.verification.all_passed)
        self.assertAlmostEqual(cf([1.0, 2.0], [3.0, 4.0]), 11.0, places=10)

        # Case B: all attempts segfault -> parent survives and falls back cleanly to AST codegen
        synth_bad = _AlwaysCrashingSynthesizer()
        cf_fb = self.compiler.compile_function(
            dot_product,
            test_cases=[TestCase("normal", "normal", ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))],
            synthesizer=synth_bad,
        )
        self.assertEqual(synth_bad.attempts, self.compiler.max_repair_attempts + 1)
        self.assertTrue(cf_fb.verification is not None and cf_fb.verification.all_passed)
        self.assertAlmostEqual(cf_fb([2.0, 3.0], [5.0, 7.0]), 31.0, places=10)

    def test_atomic_inplace_tls_simd_nonfinite_and_multithreaded(self) -> None:
        cf = self.compiler.compile_function(impure_scale_in_place)

        # 1. Zero-copy array('d') fast path with N=10,000
        arr = array("d", (float(i) * 0.5 for i in range(10_000)))
        cf.reset_stats()
        n = cf(arr, 2.5)
        self.assertEqual(n, 10_000)
        self.assertEqual(cf.stats()["zerocopy_hits"], 1)
        self.assertAlmostEqual(arr[9999], 9999 * 0.5 * 2.5, places=6)

        # 2. Non-finite trap (overflow to Inf) triggers DEOPT_NUMERIC & matches Python
        arr_inf = array("d", [1.0, 1e308, 3.0])
        py_inf = array("d", [1.0, 1e308, 3.0])
        cf.reset_stats()
        cf(arr_inf, 10.0)
        impure_scale_in_place(py_inf, 10.0)
        self.assertGreaterEqual(cf.stats()["deopt_numeric"], 1)
        self.assertEqual(list(arr_inf), list(py_inf))

        # 3. Concurrent calls across 4 threads verify TLS scratch isolation
        def _worker(tid: int) -> bool:
            factor = float(tid + 2)
            for _ in range(25):
                a = array("d", (float(i + tid) for i in range(4096)))
                cf(a, factor)
                if a[0] != float(tid) * factor or a[4095] != float(4095 + tid) * factor:
                    return False
                xs = [float(i + tid) for i in range(512)]
                cf(xs, factor)
                if xs[0] != float(tid) * factor or xs[511] != float(511 + tid) * factor:
                    return False
            return True

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(4)))
        self.assertTrue(all(results))


if __name__ == "__main__":
    unittest.main()
