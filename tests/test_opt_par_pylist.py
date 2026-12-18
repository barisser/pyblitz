"""Exhaustive soundness, trap, concurrency, and portability tests for `pyblitz.opt_par_pylist`.

Covers:
  1. GIL-held read-only multi-core `PyList[float]` reductions (`dot_product` and 1..4-list
     expressions with captured scalars, loop index `i`, aliased lists, and inline helpers)
     across boundary sizes 0, 1, 3, 17, 16383, 16384, 16385, 50_000, 100_000.
  2. Exact threshold verification (`parallel_hits == 0` for `< 16384`, `>= 1` for `>= 16384`).
  3. Mixed `list[float | int]` at index 0, middle, and N-1 (clean parallel abort -> sequential
     `_pyblitz_unbox_f64_slow` computes exact result in Tier 3).
  4. Adversarial traps at index 0, middle, and N-1 on parallel sizes (`N = 20_000`):
     `WeirdFloat`, `"trap"`, `None`, `NaN`, `+Inf`, `-Inf`, `2**80` bigint, and mismatched
     lengths (`len(b) < len(a)` -> `IndexError`).
  5. 4-thread concurrent stress testing (`trylock` non-blocking fallback, zero crashes/corruption).
  6. Standalone verification of `emit_par_pylist_online_lse_helper()` (`log_sum_exp` boxed
     parallel online `(max, sum_exp)`) across boundary sizes, extreme shifts, traps, and
     4-thread concurrency.
  7. `-std=c11 -Wall -Wextra -Werror` portability checks for normal, `#define Py_GIL_DISABLED`,
     and cross-target `x86_64` compilation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import math
import os
import platform
import random
import subprocess
import sysconfig
import tempfile
import unittest

from pyblitz import SpeculativeCompiler, opt_par_pylist, opt_parallel, opt_simd_math
from pyblitz.workloads import WeirdFloat
from benchmarks.pyperf_suite import dot_product, log_sum_exp


def l2_norm_sq(xs):
    total = 0.0
    n = len(xs)
    for i in range(n):
        total += xs[i] * xs[i]
    return total


def weighted_triple_sum(a, b, c, alpha, beta):
    total = 0.0
    scale = alpha + beta
    n = len(a)
    for i in range(n):
        total += scale * (a[i] * b[i] + c[i])
    return total


def quad_list_indexed(a, b, c, d, bias):
    total = 0.0
    n = len(a)
    for i in range(n):
        total += (a[i] * b[i] + c[i] * d[i]) + (i * 0.0001 + bias)
    return total


def _square_helper(x):
    return x * x + 0.5


def helper_boxed_sum(xs):
    total = 0.0
    n = len(xs)
    for i in range(n):
        total += _square_helper(xs[i])
    return total


def _assert_close(tc: unittest.TestCase, got: float, ref: float, rtol: float = 1e-9) -> None:
    if math.isnan(ref):
        tc.assertTrue(math.isnan(got), f"Expected NaN, got {got!r}")
        return
    if math.isinf(ref):
        tc.assertEqual(got, ref)
        return
    tol = rtol * max(abs(ref), abs(got), 1.0) + 1e-12
    tc.assertLessEqual(abs(got - ref), tol, f"got={got!r}, ref={ref!r}, diff={abs(got - ref)!r}")


class TestParBoxedListReductions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comp = SpeculativeCompiler(rebuild=True)
        cls.dot_art = cls.comp.compile_function(dot_product)
        cls.l2_art = cls.comp.compile_function(l2_norm_sq)
        cls.triple_art = cls.comp.compile_function(weighted_triple_sum)
        cls.quad_art = cls.comp.compile_function(quad_list_indexed)
        cls.helper_art = cls.comp.compile_function(
            helper_boxed_sum,
            helper_functions={"_square_helper": _square_helper},
        )

    def test_generated_c_contains_gil_held_guard_and_no_allow_threads(self) -> None:
        src = self.dot_art.c_source
        self.assertIn("#ifndef Py_GIL_DISABLED", src)
        self.assertIn("_par_pylist_tramp_", src)
        self.assertIn("_pyblitz_pool_run(_par_pylist_tramp_", src)
        # Ensure _tier3_kernel does NOT release the GIL around boxed PyList parallel execution
        k_start = src.index("static ExecStatus _tier3_kernel(")
        k_end = src.index("static ExecStatus _tier3_simd_kernel(", k_start)
        kernel_chunk = src[k_start:k_end]
        self.assertNotIn("Py_BEGIN_ALLOW_THREADS", kernel_chunk)

    def test_dot_product_sizes_and_threshold(self) -> None:
        rng = random.Random(12345)
        sizes = [0, 1, 3, 17, 16383, 16384, 16385, 50_000, 100_000]
        for n in sizes:
            a = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            b = [rng.uniform(-10.0, 10.0) for _ in range(n)]
            ref = dot_product(a, b)
            self.dot_art.reset_stats()
            got = self.dot_art(a, b)
            st = self.dot_art.stats()
            _assert_close(self, got, ref)
            self.assertEqual(st["tier3_hits"], 1, f"n={n}, stats={st}")
            if n >= opt_par_pylist.PAR_PYLIST_THRESHOLD:
                self.assertGreaterEqual(st["parallel_hits"], 1, f"Expected parallel hit for n={n}, stats={st}")
            else:
                self.assertEqual(st["parallel_hits"], 0, f"Expected no parallel hit for n={n}, stats={st}")

    def test_aliased_list_dot_product(self) -> None:
        rng = random.Random(77)
        a = [rng.uniform(-5.0, 5.0) for _ in range(25_000)]
        self.dot_art.reset_stats()
        got = self.dot_art(a, a)
        ref = dot_product(a, a)
        _assert_close(self, got, ref)
        self.assertGreaterEqual(self.dot_art.stats()["parallel_hits"], 1)

    def test_multi_list_and_captured_scalars_and_helpers(self) -> None:
        rng = random.Random(99)
        n = 20_000
        a = [rng.uniform(-3.0, 3.0) for _ in range(n)]
        b = [rng.uniform(-3.0, 3.0) for _ in range(n)]
        c = [rng.uniform(-3.0, 3.0) for _ in range(n)]
        d = [rng.uniform(-3.0, 3.0) for _ in range(n)]

        # 1-list
        self.l2_art.reset_stats()
        _assert_close(self, self.l2_art(a), l2_norm_sq(a))
        self.assertGreaterEqual(self.l2_art.stats()["parallel_hits"], 1)

        # 3-list with captured local scalar `scale`
        self.triple_art.reset_stats()
        _assert_close(self, self.triple_art(a, b, c, 1.25, -0.5), weighted_triple_sum(a, b, c, 1.25, -0.5))
        self.assertGreaterEqual(self.triple_art.stats()["parallel_hits"], 1)

        # 4-list with loop index `i` and captured param `bias`
        self.quad_art.reset_stats()
        _assert_close(self, self.quad_art(a, b, c, d, 0.75), quad_list_indexed(a, b, c, d, 0.75))
        self.assertGreaterEqual(self.quad_art.stats()["parallel_hits"], 1)

        # 1-list with inline helper call
        self.helper_art.reset_stats()
        _assert_close(self, self.helper_art(a), helper_boxed_sum(a))
        self.assertGreaterEqual(self.helper_art.stats()["parallel_hits"], 1)

    def test_mixed_float_and_int_elements_at_all_positions(self) -> None:
        n = 20_000
        base_a = [float(i % 13) * 0.25 for i in range(n)]
        base_b = [float((i * 3) % 11) * 0.5 for i in range(n)]
        for pos in (0, 1, 15, 16, n // 2, n - 18, n - 2, n - 1):
            a = list(base_a)
            b = list(base_b)
            a[pos] = 7  # exact Python int inside list[float]
            ref = dot_product(a, b)
            self.dot_art.reset_stats()
            got = self.dot_art(a, b)
            st = self.dot_art.stats()
            _assert_close(self, got, ref)
            # Parallel cleanly aborts and falls back to sequential slow unboxer in Tier 3
            self.assertEqual(st["parallel_hits"], 0, f"pos={pos}, stats={st}")
            self.assertEqual(st["tier3_hits"], 1, f"pos={pos}, stats={st}")

    def test_adversarial_traps_on_parallel_size(self) -> None:
        n = 20_000
        base_a = [1.25 for _ in range(n)]
        base_b = [2.5 for _ in range(n)]

        for pos in (0, n // 2, n - 1):
            # 1. WeirdFloat subclass -> MUST deopt and preserve subclass __mul__ semantics!
            a = list(base_a)
            b = list(base_b)
            a[pos] = WeirdFloat(2.0)
            ref = dot_product(a, b)
            self.dot_art.reset_stats()
            got = self.dot_art(a, b)
            _assert_close(self, got, ref)
            self.assertEqual(self.dot_art.stats()["tier3_hits"], 0, f"WeirdFloat must deopt from T3 at pos={pos}")

            # 2. String trap -> MUST raise TypeError matching CPython
            a = list(base_a)
            b = list(base_b)
            b[pos] = "trap"
            with self.assertRaises(TypeError):
                self.dot_art(a, b)

            # 3. None trap -> MUST raise TypeError
            a = list(base_a)
            b = list(base_b)
            a[pos] = None
            with self.assertRaises(TypeError):
                self.dot_art(a, b)

            # 4. NaN, +Inf, -Inf -> MUST match CPython (caught by Tier 3 isfinite barrier)
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                a = list(base_a)
                b = list(base_b)
                a[pos] = bad_val
                ref = dot_product(a, b)
                got = self.dot_art(a, b)
                _assert_close(self, got, ref)

            # 5. Huge bigint (2**80) -> overflows int64 unboxer, must match CPython
            a = list(base_a)
            b = list(base_b)
            a[pos] = 2**80
            ref = dot_product(a, b)
            got = self.dot_art(a, b)
            _assert_close(self, got, ref, rtol=1e-12)

        # 6. Mismatched lengths: len(b) < len(a) -> MUST raise IndexError (never OOB read!)
        with self.assertRaises(IndexError):
            self.dot_art(base_a, base_b[: n - 1])
        with self.assertRaises(IndexError):
            self.dot_art(base_a, [])

    def test_concurrent_4_threads_stress(self) -> None:
        rng = random.Random(2026)
        datasets = [
            (
                [rng.uniform(-10.0, 10.0) for _ in range(30_000)],
                [rng.uniform(-10.0, 10.0) for _ in range(30_000)],
            )
            for _ in range(4)
        ]
        expected = [dot_product(a, b) for a, b in datasets]

        def worker(idx: int) -> None:
            a, b = datasets[idx]
            ref = expected[idx]
            for _ in range(40):
                got = self.dot_art(a, b)
                if abs(got - ref) > 1e-8 * max(abs(ref), 1.0) + 1e-10:
                    raise AssertionError(f"thread {idx} mismatch: got={got}, ref={ref}")

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(worker, i) for i in range(4)]
            for f in futs:
                f.result()

    def test_strict_c11_werror_and_gil_disabled_portability(self) -> None:
        inc = sysconfig.get_path("include")
        c_src = self.dot_art.c_source
        base_flags = [
            "-fsyntax-only",
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-Wno-missing-field-initializers",
            f"-I{inc}",
        ]
        with tempfile.TemporaryDirectory() as td:
            c_norm = os.path.join(td, "dot_norm.c")
            c_ft = os.path.join(td, "dot_ft.c")
            with open(c_norm, "w") as f:
                f.write(c_src)
            with open(c_ft, "w") as f:
                f.write(c_src.replace("#include <Python.h>", "#include <Python.h>\n#define Py_GIL_DISABLED 1"))

            for path in (c_norm, c_ft):
                r = subprocess.run(["clang"] + base_flags + [path], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"clang failed for {path}:\n{r.stderr}")

            if platform.system() == "Darwin":
                for path in (c_norm, c_ft):
                    r = subprocess.run(
                        ["clang", "-target", "x86_64-apple-macos"] + base_flags + [path],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(r.returncode, 0, f"x86_64 clang failed for {path}:\n{r.stderr}")


class TestParBoxedOnlineLseHelper(unittest.TestCase):
    """Verify standalone `emit_par_pylist_online_lse_helper()` end-to-end."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        inc = sysconfig.get_path("include")
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        c_src = f"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

#define PYBLITZ_MAX_THREADS {opt_parallel.PYBLITZ_MAX_THREADS}
#define PYBLITZ_STAT_INC(v) atomic_fetch_add_explicit(&(v), (uint64_t)1, memory_order_relaxed)
#define PYBLITZ_STAT_LOAD(v) atomic_load_explicit(&(v), memory_order_relaxed)
#define PYBLITZ_STAT_ZERO(v) atomic_store_explicit(&(v), (uint64_t)0, memory_order_relaxed)

typedef enum {{
    EXEC_OK = 0,
    DEOPT_TYPE = 1,
    DEOPT_OVERFLOW = 2,
    DEOPT_ELEMENT = 3,
    DEOPT_DICT_SHAPE = 4,
    DEOPT_LENGTH = 5,
    EXEC_PYERR = 6,
    DEOPT_NUMERIC = 7
}} ExecStatus;

static _Atomic uint64_t _stat_parallel_hits = 0;

{opt_simd_math.EMIT_C_HELPERS}
{opt_parallel.emit_spin_pool_runtime()}
{opt_par_pylist.emit_par_pylist_online_lse_helper()}

static PyObject *run_lse(PyObject *self, PyObject *arg) {{
    (void)self;
    if (!PyList_CheckExact(arg)) {{
        return Py_BuildValue("(iO)", (int)DEOPT_TYPE, Py_None);
    }}
    Py_ssize_t n = PyList_GET_SIZE(arg);
    if (n == 0) {{
        return Py_BuildValue("(id)", (int)EXEC_OK, 0.0);
    }}
    double m = 0.0, s = 0.0;
    ExecStatus st = _pyblitz_par_online_max_exp_pylist_f64(arg, n, &m, &s);
    if (st != EXEC_OK) {{
        return Py_BuildValue("(iO)", (int)st, Py_None);
    }}
    double out = m + _pyblitz_fast_log(s);
    if (!isfinite(out)) {{
        return Py_BuildValue("(iO)", (int)DEOPT_NUMERIC, Py_None);
    }}
    return Py_BuildValue("(id)", (int)EXEC_OK, out);
}}

static PyObject *reset_hits(PyObject *self, PyObject *Py_UNUSED(ign)) {{
    (void)self;
    PYBLITZ_STAT_ZERO(_stat_parallel_hits);
    Py_RETURN_NONE;
}}

static PyObject *get_hits(PyObject *self, PyObject *Py_UNUSED(ign)) {{
    (void)self;
    return PyLong_FromUnsignedLongLong(PYBLITZ_STAT_LOAD(_stat_parallel_hits));
}}

static PyMethodDef methods[] = {{
    {{"run_lse", run_lse, METH_O, ""}},
    {{"reset_hits", reset_hits, METH_NOARGS, ""}},
    {{"get_hits", get_hits, METH_NOARGS, ""}},
    {{NULL, NULL, 0, NULL}}
}};
static struct PyModuleDef moddef = {{
    PyModuleDef_HEAD_INIT, "_test_par_lse_mod", "", -1, methods, NULL, NULL, NULL, NULL
}};
PyMODINIT_FUNC PyInit__test_par_lse_mod(void) {{ return PyModule_Create(&moddef); }}
"""
        cls.c_src = c_src
        c_path = os.path.join(cls._tmpdir.name, "_test_par_lse_mod.c")
        so_path = os.path.join(cls._tmpdir.name, "_test_par_lse_mod" + ext_suffix)
        with open(c_path, "w") as f:
            f.write(c_src)

        link_flags = ["-undefined", "dynamic_lookup"] if platform.system() == "Darwin" else []
        cmd = [
            "clang",
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-fno-math-errno",
            "-fno-trapping-math",
            "-shared",
            "-fPIC",
            *link_flags,
            f"-I{inc}",
            c_path,
            "-o",
            so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile _test_par_lse_mod:\n{res.stderr}")
        spec = importlib.util.spec_from_file_location("_test_par_lse_mod", so_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.mod = mod

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_lse_sizes_and_threshold(self) -> None:
        rng = random.Random(2026)
        for n in (0, 1, 7, 63, 64, 65, 16383, 16384, 16385, 50_000, 100_000):
            xs = [rng.uniform(-5.0, 5.0) for _ in range(n)]
            ref = log_sum_exp(xs)
            self.mod.reset_hits()
            st, got = self.mod.run_lse(xs)
            self.assertEqual(st, 0, f"n={n}, st={st}")
            _assert_close(self, got, ref, rtol=1e-7)
            if n >= opt_par_pylist.PAR_PYLIST_LSE_THRESHOLD:
                self.assertGreaterEqual(self.mod.get_hits(), 1, f"Expected parallel hit for n={n}")
            else:
                self.assertEqual(self.mod.get_hits(), 0, f"Expected seq path for n={n}")

    def test_lse_extreme_shifts_and_monotonic_max(self) -> None:
        n = 20_000
        cases = [
            [1000.0 + (i % 5) * 0.25 for i in range(n)],
            [-1000.0 + (i % 5) * 0.25 for i in range(n)],
            # Monotonically increasing so workers encounter new maxima continuously
            [-100.0 + i * 0.01 for i in range(n)],
            # Huge dynamic range (> 708 spread across slices)
            [-1500.0 if i < n // 2 else 1500.0 for i in range(n)],
        ]
        for xs in cases:
            ref = log_sum_exp(xs)
            self.mod.reset_hits()
            st, got = self.mod.run_lse(xs)
            self.assertEqual(st, 0)
            self.assertGreaterEqual(self.mod.get_hits(), 1)
            _assert_close(self, got, ref, rtol=1e-7)

    def test_lse_mixed_int_and_traps(self) -> None:
        n = 20_000
        base = [float(i % 7) - 3.0 for i in range(n)]

        # Exact int mixed in -> aborts parallel cleanly, sequential finishes with EXEC_OK
        for pos in (0, 64, n // 2, n - 1):
            xs = list(base)
            xs[pos] = 5
            st, got = self.mod.run_lse(xs)
            self.assertEqual(st, 0, f"pos={pos}")
            _assert_close(self, got, log_sum_exp(xs), rtol=1e-7)

        # Traps: WeirdFloat / string -> DEOPT_ELEMENT (3); 2**80 -> DEOPT_OVERFLOW (2); NaN/±Inf -> DEOPT_NUMERIC (7)
        for pos in (0, n // 2, n - 1):
            xs = list(base)
            xs[pos] = WeirdFloat(1.0)
            self.assertEqual(self.mod.run_lse(xs)[0], 3)

            xs = list(base)
            xs[pos] = "trap"
            self.assertEqual(self.mod.run_lse(xs)[0], 3)

            xs = list(base)
            xs[pos] = 2**80
            self.assertEqual(self.mod.run_lse(xs)[0], 2)

            for bad in (float("nan"), float("inf"), float("-inf")):
                xs = list(base)
                xs[pos] = bad
                self.assertEqual(self.mod.run_lse(xs)[0], 7)

    def test_lse_concurrent_4_threads_stress(self) -> None:
        rng = random.Random(42)
        lists = [[rng.uniform(-8.0, 8.0) for _ in range(30_000)] for _ in range(4)]
        refs = [log_sum_exp(xs) for xs in lists]

        def worker(idx: int) -> None:
            xs = lists[idx]
            ref = refs[idx]
            for _ in range(40):
                st, got = self.mod.run_lse(xs)
                if st != 0 or abs(got - ref) > 1e-7 * max(abs(ref), 1.0) + 1e-10:
                    raise AssertionError(f"thread {idx} mismatch: st={st}, got={got}, ref={ref}")

        with ThreadPoolExecutor(max_workers=4) as ex:
            for f in [ex.submit(worker, i) for i in range(4)]:
                f.result()

    def test_lse_helper_gil_disabled_and_x86_64_werror(self) -> None:
        inc = sysconfig.get_path("include")
        base_flags = [
            "-fsyntax-only",
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            f"-I{inc}",
        ]
        with tempfile.TemporaryDirectory() as td:
            c_ft = os.path.join(td, "lse_ft.c")
            with open(c_ft, "w") as f:
                f.write(self.c_src.replace("#include <Python.h>", "#include <Python.h>\n#define Py_GIL_DISABLED 1"))
            r = subprocess.run(["clang"] + base_flags + [c_ft], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"Py_GIL_DISABLED compile failed:\n{r.stderr}")

            if platform.system() == "Darwin":
                c_norm = os.path.join(td, "lse_norm.c")
                with open(c_norm, "w") as f:
                    f.write(self.c_src)
                for path in (c_norm, c_ft):
                    r = subprocess.run(
                        ["clang", "-target", "x86_64-apple-macos"] + base_flags + [path],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(r.returncode, 0, f"x86_64 compile failed for {path}:\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
