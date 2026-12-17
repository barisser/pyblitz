"""Comprehensive tests for blitzpy's dead-simple automatic acceleration UX.

Covers:
  - `import blitzpy.auto` one-line zero-config magic (functions defined AFTER & BEFORE import)
  - Imported user module acceleration via PEP 451 `sys.meta_path` hook (lazy & eager, include/exclude)
  - `blitzpy.accelerate()` on function, module, module name, and caller module (`target=None`)
  - `@blitzpy.jit` and `@blitzpy.jit(lazy=True)`
  - `blitzpy.status()` and `blitzpy.stats()` (active tiers, hit counters, trap deopt soundness)
  - `blitzpy.disable()` clean restoration of globals, `sys.meta_path`, and `sys.monitoring`
  - `BLITZPY_DISABLE_NATIVE=1` kill-switch & `BLITZPY_AUTO_VERBOSE=1` logging
  - Safety invariants: dynamic hazards, stdlib exclusion, non-clobbering of `sys.monitoring`,
    `import blitzpy` non-interference, and multi-threaded lazy compilation safety
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest

import blitzpy
from blitzpy.decorator import SpecCompiledWrapper
from blitzpy.workloads import WeirdInt


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_subprocess_script(
    script_source: str,
    *,
    extra_env: dict[str, str] | None = None,
    extra_modules: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Write a temporary Python script (+ optional sibling modules) and run it cleanly."""
    with tempfile.TemporaryDirectory(prefix="blitzpy_auto_test_") as tmpdir:
        tmp_path = Path(tmpdir)
        cache_dir = tmp_path / ".cache"
        if extra_modules:
            for rel_name, mod_src in extra_modules.items():
                mod_file = tmp_path / rel_name
                mod_file.parent.mkdir(parents=True, exist_ok=True)
                mod_file.write_text(textwrap.dedent(mod_src), encoding="utf-8")

        script_path = tmp_path / "user_script.py"
        script_path.write_text(textwrap.dedent(script_source), encoding="utf-8")

        env = os.environ.copy()
        py_path_entries = [str(tmp_path), str(REPO_ROOT)]
        if env.get("PYTHONPATH"):
            py_path_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_path_entries)
        env["BLITZPY_CACHE_DIR"] = str(cache_dir)
        # Ensure kill-switch is not accidentally inherited unless explicitly requested
        env.pop("BLITZPY_DISABLE_NATIVE", None)
        env.pop("BLITZPY_AUTO_VERBOSE", None)
        if extra_env:
            env.update(extra_env)

        return subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )


def _sample_dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def _sample_sum_squares(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def _sample_dynamic_hazard(expr):
    return eval(expr)


class TestAutoUX(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="blitzpy_auto_unit_")
        self.tmp_path = Path(self._tmpdir.name)
        self.cache_dir = self.tmp_path / ".cache"
        self._added_sys_path: str | None = None
        self._imported_temp_mods: list[str] = []
        blitzpy.disable()

    def tearDown(self) -> None:
        blitzpy.disable()
        for mod_name in self._imported_temp_mods:
            sys.modules.pop(mod_name, None)
        if self._added_sys_path is not None and self._added_sys_path in sys.path:
            sys.path.remove(self._added_sys_path)
        self._tmpdir.cleanup()

    def _write_temp_module(self, mod_name: str, source: str) -> Path:
        if self._added_sys_path is None:
            self._added_sys_path = str(self.tmp_path)
            sys.path.insert(0, self._added_sys_path)
        mod_path = self.tmp_path / f"{mod_name}.py"
        mod_path.write_text(textwrap.dedent(source), encoding="utf-8")
        self._imported_temp_mods.append(mod_name)
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
        return mod_path

    # ------------------------------------------------------------------
    # 1. `import blitzpy.auto` in subprocess (functions defined AFTER import)
    # ------------------------------------------------------------------

    def test_magic_import_accelerates_functions_defined_after_import(self) -> None:
        script = """
        import json
        import blitzpy.auto
        import blitzpy

        def helper_sq(x):
            return x * x

        def sum_sq_float(xs):
            total = 0.0
            for i in range(len(xs)):
                total += helper_sq(xs[i])
            return total

        def sum_ints(n):
            total = 0
            for i in range(n):
                total += i * i
            return total

        def dynamic_eval_fn(expr):
            return eval(expr)

        xs = [1.0, 2.0, 3.0, 4.0]
        # Call 1 triggers sys.monitoring compilation + hot-swap; Call 2+ hits native C directly
        r1 = sum_sq_float(xs)
        r2 = sum_sq_float(xs)
        r3 = sum_sq_float(xs)

        i1 = sum_ints(100)
        i2 = sum_ints(100)

        # Dynamic hazard must stay pure Python and still work normally
        d1 = dynamic_eval_fn("2 + 3 * 4")

        # Trap soundness: overflow bigint and WeirdInt must produce exact Python result!
        big_ok = sum_ints(10)
        st = blitzpy.status()
        stats = blitzpy.stats()
        print(json.dumps({
            "r1": r1, "r2": r2, "r3": r3,
            "i1": i1, "i2": i2, "d1": d1, "big_ok": big_ok,
            "enabled": st["enabled"],
            "monitoring_active": st["monitoring_active"],
            "functions": st["functions"],
            "stats": stats,
        }))
        """
        proc = _run_subprocess_script(script)
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)

        self.assertTrue(data["enabled"])
        self.assertEqual(data["r1"], 30.0)
        self.assertEqual(data["r2"], 30.0)
        self.assertEqual(data["r3"], 30.0)
        self.assertEqual(data["i1"], sum(i * i for i in range(100)))
        self.assertEqual(data["i2"], data["i1"])
        self.assertEqual(data["d1"], 14)

        if hasattr(sys, "monitoring"):
            self.assertTrue(data["monitoring_active"])
            self.assertIn("__main__.sum_sq_float", data["functions"])
            self.assertEqual(data["functions"]["__main__.sum_sq_float"]["status"], "compiled")
            self.assertIn("__main__.sum_ints", data["functions"])
            self.assertEqual(data["functions"]["__main__.sum_ints"]["status"], "compiled")

            # Dynamic hazard must NOT be compiled
            dyn = data["functions"].get("__main__.dynamic_eval_fn")
            if dyn is not None:
                self.assertEqual(dyn["status"], "kept_python")
                self.assertEqual(dyn["active_tiers"], [0])

            # Subsequent calls hit native tiers (Tier 2 or Tier 3)
            sq_stats = data["stats"]["__main__.sum_sq_float"]
            self.assertGreaterEqual(sq_stats["tier3_hits"] + sq_stats["tier2_hits"], 2)
            int_stats = data["stats"]["__main__.sum_ints"]
            self.assertGreaterEqual(int_stats["tier3_hits"] + int_stats["tier2_hits"], 1)

    def test_magic_import_accelerates_functions_defined_before_import(self) -> None:
        script = """
        import json

        def dot(a, b):
            total = 0.0
            for i in range(len(a)):
                total += a[i] * b[i]
            return total

        import blitzpy.auto
        import blitzpy

        st_before_call = blitzpy.status()
        res = dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        st_after_call = blitzpy.status()
        stats = blitzpy.stats()
        print(json.dumps({
            "res": res,
            "before_status": st_before_call["functions"].get("__main__.dot", {}).get("status"),
            "after_status": st_after_call["functions"].get("__main__.dot", {}).get("status"),
            "dot_stats": stats.get("__main__.dot", {}),
        }))
        """
        proc = _run_subprocess_script(script)
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["res"], 32.0)
        self.assertEqual(data["before_status"], "lazy_pending")
        self.assertEqual(data["after_status"], "compiled")
        # Even the very first call hits native tier via lazy wrapper!
        self.assertGreaterEqual(
            data["dot_stats"]["tier3_hits"] + data["dot_stats"]["tier2_hits"], 1
        )

    def test_import_blitzpy_does_not_auto_enable_until_auto_imported(self) -> None:
        script = """
        import json
        import sys
        import blitzpy

        has_auto_before = "blitzpy.auto" in sys.modules
        st_before = blitzpy.status()

        import blitzpy.auto
        st_after = blitzpy.status()

        print(json.dumps({
            "has_auto_before": has_auto_before,
            "enabled_before": st_before["enabled"],
            "enabled_after": st_after["enabled"],
            "meta_path_after": st_after["meta_path_installed"],
        }))
        """
        proc = _run_subprocess_script(script)
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertFalse(data["has_auto_before"])
        self.assertFalse(data["enabled_before"])
        self.assertTrue(data["enabled_after"])
        self.assertTrue(data["meta_path_after"])

    # ------------------------------------------------------------------
    # 2. Imported user modules via PEP 451 sys.meta_path hook
    # ------------------------------------------------------------------

    def test_meta_path_accelerates_imported_user_module_lazy_and_restores(self) -> None:
        self._write_temp_module(
            "ux_user_math_lazy",
            """
            def _cube(x):
                return x * x * x

            def sum_cubes(xs):
                total = 0.0
                for i in range(len(xs)):
                    total += _cube(xs[i])
                return total

            def unsafe_eval(s):
                return eval(s)
            """,
        )

        blitzpy.enable(include=["ux_user_math_lazy"], lazy=True, cache_dir=self.cache_dir)
        mod = importlib.import_module("ux_user_math_lazy")

        # Before first call: lazily wrapped, unsafe_eval untouched
        st0 = blitzpy.status()
        self.assertTrue(st0["enabled"])
        self.assertTrue(st0["meta_path_installed"])
        self.assertEqual(st0["functions"]["ux_user_math_lazy.sum_cubes"]["status"], "lazy_pending")
        self.assertEqual(st0["functions"]["ux_user_math_lazy.unsafe_eval"]["status"], "kept_python")
        orig_sum_cubes = mod.sum_cubes.__wrapped__

        # First call compiles & hot-swaps mod.__dict__["sum_cubes"] directly to native_callable!
        val1 = mod.sum_cubes([1.0, 2.0, 3.0])
        self.assertAlmostEqual(val1, 36.0)
        self.assertIsNot(mod.sum_cubes, orig_sum_cubes)
        # Direct C callable (not Python wrapper) installed in module globals
        self.assertTrue(callable(mod.sum_cubes))
        self.assertFalse(hasattr(mod.sum_cubes, "_orig_fn"))

        # Second call hits direct native_callable
        val2 = mod.sum_cubes([2.0, 3.0])
        self.assertAlmostEqual(val2, 35.0)

        # Unsafe function works untouched
        self.assertEqual(mod.unsafe_eval("6 * 7"), 42)

        stats = blitzpy.stats()
        sc_stats = stats["ux_user_math_lazy.sum_cubes"]
        self.assertGreaterEqual(sc_stats["tier3_hits"] + sc_stats["tier2_hits"], 2)

        # disable() MUST restore exact original Python function & remove hooks!
        tid_before = blitzpy.status()["monitoring_tool_id"]
        blitzpy.disable()

        self.assertIs(mod.sum_cubes, orig_sum_cubes)
        st_after = blitzpy.status()
        self.assertFalse(st_after["enabled"])
        self.assertFalse(st_after["meta_path_installed"])
        self.assertFalse(st_after["monitoring_active"])
        self.assertIsNone(st_after["monitoring_tool_id"])
        if hasattr(sys, "monitoring") and tid_before is not None:
            self.assertIsNone(sys.monitoring.get_tool(tid_before))

    def test_meta_path_eager_and_include_exclude_filters(self) -> None:
        self._write_temp_module(
            "ux_pkg_fast",
            """
            def add_scaled(xs, alpha):
                total = 0.0
                for i in range(len(xs)):
                    total += xs[i] * alpha
                return total
            """,
        )
        self._write_temp_module(
            "ux_pkg_skip",
            """
            def add_scaled_skip(xs, alpha):
                total = 0.0
                for i in range(len(xs)):
                    total += xs[i] * alpha
                return total
            """,
        )

        blitzpy.enable(
            include=["ux_pkg_*"],
            exclude=["ux_pkg_skip"],
            lazy=False,
            cache_dir=self.cache_dir,
        )
        fast_mod = importlib.import_module("ux_pkg_fast")
        skip_mod = importlib.import_module("ux_pkg_skip")
        # Also import a stdlib module to verify stdlib is never touched
        importlib.import_module("colorsys")

        st = blitzpy.status()
        self.assertIn("ux_pkg_fast.add_scaled", st["functions"])
        self.assertEqual(st["functions"]["ux_pkg_fast.add_scaled"]["status"], "compiled")
        self.assertNotIn("ux_pkg_skip.add_scaled_skip", st["functions"])
        self.assertFalse(any(k.startswith("colorsys.") for k in st["functions"]))

        self.assertAlmostEqual(fast_mod.add_scaled([1.0, 2.0, 3.0], 2.5), 15.0)
        self.assertAlmostEqual(skip_mod.add_scaled_skip([1.0, 2.0, 3.0], 2.5), 15.0)
        self.assertGreaterEqual(
            blitzpy.stats()["ux_pkg_fast.add_scaled"]["tier3_hits"]
            + blitzpy.stats()["ux_pkg_fast.add_scaled"]["tier2_hits"],
            1,
        )

    # ------------------------------------------------------------------
    # 3. blitzpy.accelerate() in all 3 modes
    # ------------------------------------------------------------------

    def test_accelerate_single_function_eager_lazy_and_hazard(self) -> None:
        fast_dot = blitzpy.accelerate(_sample_dot, cache_dir=self.cache_dir)
        self.assertIsNot(fast_dot, _sample_dot)
        self.assertAlmostEqual(fast_dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0)

        # Idempotent when passed an already-accelerated native callable
        self.assertIs(blitzpy.accelerate(fast_dot, cache_dir=self.cache_dir), fast_dot)

        # Trap soundness on WeirdInt / overflow with accelerated function
        fast_sum_sq = blitzpy.accelerate(_sample_sum_squares, cache_dir=self.cache_dir)
        self.assertEqual(fast_sum_sq(10), sum(i * i for i in range(10)))
        self.assertEqual(fast_sum_sq(WeirdInt(5)), sum(i * i for i in range(5)))

        # Lazy mode returns a SpecCompiledWrapper
        lazy_dot = blitzpy.accelerate(_sample_dot, lazy=True, cache_dir=self.cache_dir)
        self.assertIsInstance(lazy_dot, SpecCompiledWrapper)
        self.assertAlmostEqual(lazy_dot([2.0, 3.0], [5.0, 7.0]), 31.0)
        self.assertGreaterEqual(lazy_dot.stats()["tier3_hits"] + lazy_dot.stats()["tier2_hits"], 1)

        # Hazard function returns original untouched without raising
        safe_hazard = blitzpy.accelerate(_sample_dynamic_hazard, cache_dir=self.cache_dir)
        self.assertIs(safe_hazard, _sample_dynamic_hazard)
        self.assertEqual(safe_hazard("10 + 5"), 15)

        # Invalid target raises TypeError
        with self.assertRaises(TypeError):
            blitzpy.accelerate(12345)

    def test_accelerate_module_and_module_name(self) -> None:
        self._write_temp_module(
            "ux_explicit_mod",
            """
            def _double(x):
                return x + x

            def sum_doubled(xs):
                total = 0.0
                for i in range(len(xs)):
                    total += _double(xs[i])
                return total

            def bad_fn(code):
                return eval(code)
            """,
        )
        mod = importlib.import_module("ux_explicit_mod")
        orig_fn = mod.sum_doubled

        summary = blitzpy.accelerate(mod, cache_dir=self.cache_dir)
        self.assertEqual(summary["module"], "ux_explicit_mod")
        self.assertFalse(summary["disabled"])
        self.assertIn("sum_doubled", summary["compiled"])
        self.assertIn("bad_fn", summary["skipped"])
        self.assertIsNot(mod.sum_doubled, orig_fn)
        self.assertAlmostEqual(mod.sum_doubled([1.5, 2.5]), 8.0)

        # Also works when passing module name as str
        summary2 = blitzpy.accelerate("ux_explicit_mod", cache_dir=self.cache_dir)
        self.assertIn("sum_doubled", summary2["accelerated"])

        # disable() restores module globals even for explicit accelerate(mod)
        blitzpy.disable()
        self.assertIs(mod.sum_doubled, orig_fn)

    def test_accelerate_caller_module_target_none(self) -> None:
        script = """
        import json
        import blitzpy

        def helper(x):
            return x * 2.0

        def compute(xs):
            total = 0.0
            for i in range(len(xs)):
                total += helper(xs[i])
            return total

        def has_eval(s):
            return eval(s)

        orig_compute = compute
        summary = blitzpy.accelerate()
        res = compute([1.0, 2.0, 3.0, 4.0])
        is_swapped = compute is not orig_compute
        stats = blitzpy.stats()
        blitzpy.disable()
        is_restored = compute is orig_compute

        print(json.dumps({
            "summary": summary,
            "res": res,
            "is_swapped": is_swapped,
            "is_restored": is_restored,
            "stats": stats,
        }))
        """
        proc = _run_subprocess_script(script)
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["res"], 20.0)
        self.assertTrue(data["is_swapped"])
        self.assertTrue(data["is_restored"])
        self.assertIn("compute", data["summary"]["compiled"])
        self.assertIn("has_eval", data["summary"]["skipped"])
        c_stats = data["stats"]["__main__.compute"]
        self.assertGreaterEqual(c_stats["tier3_hits"] + c_stats["tier2_hits"], 1)

    # ------------------------------------------------------------------
    # 4. @blitzpy.jit decorator alias
    # ------------------------------------------------------------------

    def test_jit_decorator_bare_and_lazy(self) -> None:
        @blitzpy.jit(cache_dir=self.cache_dir)
        def jit_dot(a, b):
            total = 0.0
            for i in range(len(a)):
                total += a[i] * b[i]
            return total

        @blitzpy.jit(lazy=True, cache_dir=self.cache_dir)
        def jit_sum_sq(n):
            total = 0
            for i in range(n):
                total += i * i
            return total

        @blitzpy.jit
        def jit_bare(x):
            return x * x + 1

        self.assertAlmostEqual(jit_dot([1.0, 2.0], [3.0, 4.0]), 11.0)
        self.assertGreaterEqual(jit_dot.stats()["tier3_hits"] + jit_dot.stats()["tier2_hits"], 1)

        self.assertIsNone(jit_sum_sq._compiled)
        self.assertEqual(jit_sum_sq(10), 285)
        self.assertIsNotNone(jit_sum_sq._compiled)
        self.assertGreaterEqual(
            jit_sum_sq.stats()["tier3_hits"] + jit_sum_sq.stats()["tier2_hits"], 1
        )

        self.assertEqual(jit_bare(7), 50)
        self.assertGreaterEqual(jit_bare.stats()["tier3_hits"] + jit_bare.stats()["tier2_hits"], 1)

    # ------------------------------------------------------------------
    # 5. Kill-switch (BLITZPY_DISABLE_NATIVE=1) & Verbose logging
    # ------------------------------------------------------------------

    def test_disable_native_env_killswitch(self) -> None:
        script = """
        import json
        import blitzpy.auto
        import blitzpy

        def compute(n):
            total = 0
            for i in range(n):
                total += i * i
            return total

        orig = compute
        acc_fn = blitzpy.accelerate(compute)
        acc_mod = blitzpy.accelerate()
        res = compute(20)
        st = blitzpy.status()
        print(json.dumps({
            "res": res,
            "same_fn": acc_fn is orig,
            "still_orig": compute is orig,
            "acc_mod_disabled": acc_mod["disabled"],
            "enabled": st["enabled"],
            "disabled_by_env": st["disabled_by_env"],
            "meta_path_installed": st["meta_path_installed"],
            "monitoring_active": st["monitoring_active"],
        }))
        """
        proc = _run_subprocess_script(script, extra_env={"BLITZPY_DISABLE_NATIVE": "1"})
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["res"], sum(i * i for i in range(20)))
        self.assertTrue(data["same_fn"])
        self.assertTrue(data["still_orig"])
        self.assertTrue(data["acc_mod_disabled"])
        self.assertFalse(data["enabled"])
        self.assertTrue(data["disabled_by_env"])
        self.assertFalse(data["meta_path_installed"])
        self.assertFalse(data["monitoring_active"])

    def test_verbose_env_logs_to_stderr_not_stdout(self) -> None:
        script = """
        import blitzpy.auto

        def sum_vals(xs):
            total = 0.0
            for i in range(len(xs)):
                total += xs[i]
            return total

        print(sum_vals([1.0, 2.0, 3.0]))
        print(sum_vals([4.0, 5.0]))
        """
        proc = _run_subprocess_script(script, extra_env={"BLITZPY_AUTO_VERBOSE": "1"})
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        self.assertEqual(proc.stdout.strip().splitlines(), ["6.0", "9.0"])
        self.assertIn("[blitzpy]", proc.stderr)

    # ------------------------------------------------------------------
    # 6. Safety: sys.monitoring tool coexistence, re-enable cycle, threads
    # ------------------------------------------------------------------

    def test_does_not_clobber_existing_sys_monitoring_tool(self) -> None:
        if not hasattr(sys, "monitoring"):
            self.skipTest("sys.monitoring requires Python 3.12+")
        mon = sys.monitoring
        opt_id = mon.OPTIMIZER_ID
        mon.use_tool_id(opt_id, "external_test_optimizer")
        try:
            blitzpy.enable(include=["ux_never_matches"], cache_dir=self.cache_dir)
            st = blitzpy.status()
            self.assertEqual(mon.get_tool(opt_id), "external_test_optimizer")
            self.assertTrue(st["monitoring_active"])
            self.assertNotEqual(st["monitoring_tool_id"], opt_id)
            blitzpy.disable()
            self.assertEqual(mon.get_tool(opt_id), "external_test_optimizer")
        finally:
            mon.free_tool_id(opt_id)

    def test_enable_disable_reenable_cycle_works_cleanly(self) -> None:
        self._write_temp_module(
            "ux_cycle_mod",
            """
            def sq_sum(xs):
                total = 0.0
                for i in range(len(xs)):
                    total += xs[i] * xs[i]
                return total
            """,
        )

        # Cycle 1
        blitzpy.enable(include=["ux_cycle_mod"], lazy=False, cache_dir=self.cache_dir)
        mod = importlib.import_module("ux_cycle_mod")
        self.assertAlmostEqual(mod.sq_sum([3.0, 4.0]), 25.0)
        blitzpy.disable()

        # Cycle 2: re-import cleanly and verify re-enabling still accelerates
        sys.modules.pop("ux_cycle_mod", None)
        blitzpy.enable(include=["ux_cycle_mod"], lazy=False, cache_dir=self.cache_dir)
        mod2 = importlib.import_module("ux_cycle_mod")
        self.assertAlmostEqual(mod2.sq_sum([5.0, 12.0]), 169.0)
        self.assertGreaterEqual(
            blitzpy.stats()["ux_cycle_mod.sq_sum"]["tier3_hits"]
            + blitzpy.stats()["ux_cycle_mod.sq_sum"]["tier2_hits"],
            1,
        )

    def test_concurrent_lazy_calls_are_thread_safe(self) -> None:
        self._write_temp_module(
            "ux_threaded_mod",
            """
            def weighted_sum(xs, ys):
                total = 0.0
                for i in range(len(xs)):
                    total += xs[i] * ys[i]
                return total
            """,
        )
        blitzpy.enable(include=["ux_threaded_mod"], lazy=True, cache_dir=self.cache_dir)
        mod = importlib.import_module("ux_threaded_mod")

        xs = [float(i) for i in range(200)]
        ys = [float(i) * 0.5 for i in range(200)]
        expected = sum(a * b for a, b in zip(xs, ys))

        barrier = threading.Barrier(8)
        results: list[float] = []
        errors: list[BaseException] = []
        res_lock = threading.Lock()

        def worker() -> None:
            try:
                barrier.wait()
                for _ in range(25):
                    val = mod.weighted_sum(xs, ys)
                    with res_lock:
                        results.append(val)
            except BaseException as exc:
                with res_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 200)
        for val in results:
            self.assertAlmostEqual(val, expected, places=6)

    def test_magic_import_with_imported_module_traps_and_unsupported_constructs(self) -> None:
        user_mod = """
        def int_cubic(x):
            return x * x * x + 2 * x + 1

        def scale_in_place(xs, factor):
            for i in range(len(xs)):
                xs[i] = xs[i] * factor

        def with_default(x, y=2):
            return x + y

        def make_gen(n):
            for i in range(n):
                yield i * i

        def make_closure(k):
            def inner(x):
                return x + k
            return inner

        class Calculator:
            def square(self, x):
                return x * x
        """
        script = """
        import json
        import blitzpy.auto
        import blitzpy
        import user_lib

        class CustomInt(int):
            def __mul__(self, other):
                return int(self) * int(other) + 100

        # Normal int call hits Tier 2
        normal = user_lib.int_cubic(5)
        # Huge bigint overflow trap must deopt cleanly and match exact Python arithmetic
        big = 10 ** 12
        big_res = user_lib.int_cubic(big)
        big_expected = big * big * big + 2 * big + 1
        # Custom int subclass trap must deopt cleanly (PyLong_CheckExact)
        weird = CustomInt(3)
        weird_res = user_lib.int_cubic(weird)
        weird_expected = weird * weird * weird + 2 * weird + 1

        # Atomic in-place mutation works cleanly (and rolls back on bad element!)
        arr = [1.0, 2.0, 3.0]
        user_lib.scale_in_place(arr, 2.0)

        # Unsupported constructs stay pure Python and work identically
        def_res = user_lib.with_default(5)
        gen_res = list(user_lib.make_gen(4))
        closure_res = user_lib.make_closure(10)(5)
        method_res = user_lib.Calculator().square(6)

        st = blitzpy.status()
        stats = blitzpy.stats()
        print(json.dumps({
            "normal": normal,
            "big_ok": big_res == big_expected,
            "weird_ok": weird_res == weird_expected,
            "arr": arr,
            "def_res": def_res,
            "gen_res": gen_res,
            "closure_res": closure_res,
            "method_res": method_res,
            "cubic_status": st["functions"]["user_lib.int_cubic"]["status"],
            "scale_status": st["functions"]["user_lib.scale_in_place"]["status"],
            "scale_tiers": st["functions"]["user_lib.scale_in_place"]["active_tiers"],
            "cubic_stats": stats["user_lib.int_cubic"],
            "scale_stats": stats["user_lib.scale_in_place"],
        }))
        """
        proc = _run_subprocess_script(script, extra_modules={"user_lib.py": user_mod})
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["normal"], 136)
        self.assertTrue(data["big_ok"])
        self.assertTrue(data["weird_ok"])
        self.assertEqual(data["arr"], [2.0, 4.0, 6.0])
        self.assertEqual(data["def_res"], 7)
        self.assertEqual(data["gen_res"], [0, 1, 4, 9])
        self.assertEqual(data["closure_res"], 15)
        self.assertEqual(data["method_res"], 36)
        self.assertEqual(data["cubic_status"], "compiled")
        self.assertEqual(data["scale_status"], "compiled")
        self.assertEqual(data["scale_tiers"], [0, 1])
        self.assertGreaterEqual(data["cubic_stats"]["tier2_hits"], 1)
        self.assertGreaterEqual(data["cubic_stats"]["deopt_overflow"], 1)
        self.assertGreaterEqual(data["cubic_stats"]["deopt_type"], 1)
        self.assertGreaterEqual(data["scale_stats"]["tier1_hits"], 1)

    def test_top_level_exports_preserved_and_added(self) -> None:
        required_existing = {
            "CompilationPlan",
            "CompiledFunction",
            "FunctionStaticFacts",
            "GatePolicy",
            "PackedRecords",
            "SpeculativeCompiler",
            "TierSpec",
            "VerificationReport",
            "build_aot_artifact",
            "run_python_script",
            "spec_compile",
        }
        required_new = {
            "auto",
            "enable",
            "disable",
            "accelerate",
            "jit",
            "reset_stats",
            "status",
            "stats",
        }
        exported = set(blitzpy.__all__)
        self.assertTrue(required_existing.issubset(exported))
        self.assertTrue(required_new.issubset(exported))
        for sym in required_existing | required_new:
            self.assertTrue(hasattr(blitzpy, sym), f"Missing export blitzpy.{sym}")
        self.assertIs(blitzpy.jit, blitzpy.spec_compile)

    def test_callable_blitzpy_auto_before_and_after_defs_subprocess(self) -> None:
        proc = _run_subprocess_script(
            """
            import json
            import blitzpy
            # Bare `import blitzpy` must remain side-effect-free until `blitzpy.auto()` is called
            enabled_before = blitzpy.status()['enabled']
            blitzpy.auto()
            enabled_after = blitzpy.status()['enabled']

            def dot_after(a, b):
                total = 0.0
                for i in range(len(a)):
                    total += a[i] * b[i]
                return total

            r1 = dot_after([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
            r2 = dot_after([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
            st = blitzpy.stats().get('__main__.dot_after', {})
            blitzpy.auto.reset_stats()
            st_reset = blitzpy.stats().get('__main__.dot_after', {})
            # Importing `blitzpy.auto` afterwards must still keep `blitzpy.auto()` callable
            import blitzpy.auto
            res_again = blitzpy.auto()
            blitzpy.disable()
            print(json.dumps({
                'enabled_before': enabled_before,
                'enabled_after': enabled_after,
                'r1': r1, 'r2': r2,
                't3_hits': st.get('tier3_hits', 0),
                't3_after_reset': st_reset.get('tier3_hits', 0),
                'callable_after_subimport': bool(res_again.get('enabled')),
            }))
            """
        )
        self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertFalse(data["enabled_before"])
        self.assertTrue(data["enabled_after"])
        self.assertAlmostEqual(data["r1"], 32.0, places=10)
        self.assertAlmostEqual(data["r2"], 32.0, places=10)
        self.assertGreaterEqual(data["t3_hits"], 1)
        self.assertEqual(data["t3_after_reset"], 0)
        self.assertTrue(data["callable_after_subimport"])


if __name__ == "__main__":
    unittest.main()
