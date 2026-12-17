"""Comprehensive regression & safety test suite for blitzpy."""

from __future__ import annotations

from array import array
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from blitzpy import (
    PackedRecords,
    SpeculativeCompiler,
    build_aot_artifact,
    run_python_script,
    spec_compile,
)
from blitzpy.cli import main as cli_main
from blitzpy.models import GatePolicy
from blitzpy.static_analyzer import analyze_function
from blitzpy.verifier import TestCase, generate_auto_fuzz_cases, verify_compiled_function
from blitzpy.workloads import (
    TrackedDict,
    WeirdFloat,
    WeirdInt,
    dot_product,
    dynamic_eval_compute,
    impure_scale_in_place,
    int_cubic,
    inv_dist,
    nbody_energy,
    particle_kinetic_energy,
    particle_pairwise_repulsion,
    sum_squares_range,
)


def _helper_square(x):
    return x * x


@spec_compile
def _decorated_sum_sq_float(xs):
    total = 0.0
    for i in range(len(xs)):
        total += _helper_square(xs[i])
    return total


def _while_clamped_sum(xs, limit):
    total = 0.0
    i = 0
    n = len(xs)
    while i < n:
        v = xs[i]
        i += 1
        if v < 0.0:
            continue
        total += min(v, limit)
        if total > 100.0:
            break
    return total


def _count_spaces_ascii(text: str) -> int:
    count = 0
    for ch in text:
        if ch == " " or ch == "\n":
            count += 1
    return count


def _safe_div_sqrt(xs):
    total = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total


def _saxpy_list(a: list[float], b: list[float], alpha: float) -> list[float]:
    out = []
    n = len(a)
    for i in range(n):
        out.append(alpha * a[i] + b[i])
    return out


class _MockRepairSynthesizer:
    """Simulates an LLM that fails syntax on attempt 0, fails semantics on attempt 1, and succeeds on attempt 2."""

    def __init__(self) -> None:
        self.attempts = 0
        self.feedbacks: list[str | None] = []

    def synthesize_tier3_kernel(self, facts, kernel_sig, feedback=None):
        self.attempts += 1
        self.feedbacks.append(feedback)
        if self.attempts == 1:
            return "double total = 0.0; SYNTAX ERROR HERE;;;", "broken syntax"
        if self.attempts == 2:
            return "*_out_val = -9999.0; return EXEC_OK;", "buggy constant"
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


class _DriftingCanarySynthesizer:
    """Synthesizes a subtly drifting Tier 3 kernel (+1.0 bias) to test runtime canary self-healing."""

    def synthesize_tier3_kernel(self, facts, kernel_sig, feedback=None):
        return (
            """
double total = 1.0; /* subtle bug! */
for (Py_ssize_t i = 0; i < _len_a; i++) {
    PyObject *oa = PyList_GET_ITEM(a, i);
    PyObject *ob = PyList_GET_ITEM(b, i);
    if (!PyFloat_CheckExact(oa) || !PyFloat_CheckExact(ob)) return DEOPT_ELEMENT;
    total += PyFloat_AS_DOUBLE(oa) * PyFloat_AS_DOUBLE(ob);
}
*_out_val = total;
return EXEC_OK;
""",
            "intentionally biased kernel for canary test",
        )


class TestBlitzPy(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.compiler = SpeculativeCompiler(
            provider="offline",
            cache_dir=self.cache_dir,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dynamic_hazard_refused(self) -> None:
        facts = analyze_function(dynamic_eval_compute)
        self.assertTrue(facts.has_dynamic_hazards)
        cf = self.compiler.compile_function(dynamic_eval_compute)
        self.assertEqual(cf.plan.gate_policy, GatePolicy.KEEP_PYTHON)
        self.assertIsNone(cf.native_module)
        self.assertEqual(cf("x * 3 + 1", 7), 22)

    def test_impure_restricted_to_conservative_only(self) -> None:
        facts = analyze_function(impure_scale_in_place)
        self.assertFalse(facts.is_pure)
        self.assertTrue(facts.mutates_containers)
        cf = self.compiler.compile_function(
            impure_scale_in_place,
            test_cases=[TestCase("mutate", "normal", ([1.0, 2.0, 3.0], 2.0))],
        )
        self.assertEqual(cf.plan.gate_policy, GatePolicy.CONSERVATIVE_ONLY)
        self.assertEqual(cf.verification.active_tiers, [0, 1])
        data = [1.0, 2.0, 3.0]
        self.assertEqual(cf(data, 4.0), 3)
        self.assertEqual(data, [4.0, 8.0, 12.0])

    def test_integer_overflow_deopts_safely(self) -> None:
        cf = self.compiler.compile_function(
            int_cubic,
            test_cases=[
                TestCase("normal", "normal", (10,)),
                TestCase("overflow", "overflow_trap", (10**10,)),
                TestCase("weird", "subclass_trap", (WeirdInt(5),)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2])
        cf.reset_stats()
        self.assertEqual(cf(10), int_cubic(10))
        self.assertEqual(cf.stats()["tier2_hits"], 1)
        cf.reset_stats()
        self.assertEqual(cf(10**10), int_cubic(10**10))
        self.assertGreater(cf.stats()["deopt_overflow"], 0)
        self.assertEqual(cf.stats()["tier1_hits"], 1)
        cf.reset_stats()
        self.assertEqual(cf(WeirdInt(5)), int_cubic(WeirdInt(5)))
        self.assertGreater(cf.stats()["deopt_type"], 0)

    def test_overconfident_tier3_auto_demoted(self) -> None:
        cf = self.compiler.compile_function(
            sum_squares_range,
            test_cases=[
                TestCase("normal", "normal", (0, 100)),
                TestCase("overflow", "overflow_trap", (2**32, 10)),
            ],
            force_tier3=True,
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertIn(3, cf.verification.disabled_tiers)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2])
        self.assertEqual(cf(2**32, 10), sum_squares_range(2**32, 10))

    def test_tier3_inlined_helper_and_traps(self) -> None:
        cf = self.compiler.compile_function(
            nbody_energy,
            helper_functions={"inv_dist": inv_dist},
            test_cases=[
                TestCase("normal", "normal", ([0.0, 1.0, 2.0], [0.0, 1.0, -1.0], [0.0, 0.5, 1.5], [1.0, 2.0, 3.0])),
                TestCase("subclass", "subclass_trap", ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [WeirdFloat(1.0), 2.0])),
                TestCase("bad_elem", "type_trap", ([0.0, "x"], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2, 3])
        cf.reset_stats()
        res = cf([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 2.0])
        self.assertAlmostEqual(res, nbody_energy([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 2.0]), places=10)
        self.assertEqual(cf.stats()["tier3_hits"], 1)

    def test_dict_as_struct_and_cache_hit(self) -> None:
        cf = self.compiler.compile_function(
            particle_pairwise_repulsion,
            test_cases=[
                TestCase("normal", "normal", ([{"x": 0.0, "y": 0.0, "mass": 1.0}, {"x": 1.0, "y": 2.0, "mass": 2.0}],)),
                TestCase("tracked", "subclass_trap", ([TrackedDict(x=1.0, y=2.0, mass=3.0), TrackedDict(x=2.0, y=1.0, mass=1.0)],)),
                TestCase("missing_key", "type_trap", ([{"x": 0.0, "mass": 1.0}],)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2, 3])
        cf2 = self.compiler.compile_function(particle_pairwise_repulsion)
        self.assertTrue(cf2.from_cache)

    def test_dot_product_mixed_type_raises_typeerror(self) -> None:
        cf = self.compiler.compile_function(dot_product)
        with self.assertRaises(TypeError):
            cf([1.0, 2.0], [3.0, "trap"])

    def test_decorator_with_auto_sibling_helper(self) -> None:
        _decorated_sum_sq_float.reset_stats()
        res = _decorated_sum_sq_float([1.5, 2.5, 3.0])
        self.assertAlmostEqual(res, 1.5**2 + 2.5**2 + 3.0**2, places=10)
        self.assertEqual(_decorated_sum_sq_float.stats()["tier3_hits"], 1)

    def test_whole_script_runner_examples(self) -> None:
        root = Path(__file__).resolve().parent.parent
        res_phys = run_python_script(
            root / "examples" / "physics_sim.py",
            cache_dir=self.cache_dir,
            compare_cpython=False,
        )
        self.assertIn("nbody_energy", res_phys.compiled_functions)
        self.assertIn("particle_kinetic_energy", res_phys.compiled_functions)
        self.assertGreater(res_phys.compiled_functions["nbody_energy"].stats()["zerocopy_hits"], 0)
        self.assertGreater(res_phys.compiled_functions["particle_kinetic_energy"].stats()["zerocopy_hits"], 0)

        res_txt = run_python_script(
            root / "examples" / "text_scan.py",
            cache_dir=self.cache_dir,
            compare_cpython=False,
        )
        self.assertEqual(res_txt.return_value[1], 4)
        self.assertGreater(res_txt.compiled_functions["count_ascii_words"].stats()["tier2_hits"], 0)

    def test_ai_kernel_synthesis_self_repair_loop(self) -> None:
        mock = _MockRepairSynthesizer()
        cf = self.compiler.compile_function(
            dot_product,
            test_cases=[
                TestCase("normal", "normal", ([1.5, 2.0, -3.0], [4.0, -1.0, 2.0])),
                TestCase("bad_elem", "type_trap", ([1.0, 2.0], [3.0, "trap"])),
            ],
            synthesizer=mock,
        )
        self.assertEqual(mock.attempts, 3)
        self.assertIn("clang compilation error", mock.feedbacks[1] or "")
        self.assertIn("Verification failed", mock.feedbacks[2] or "")
        self.assertTrue(cf.verification.all_passed)
        self.assertIn(3, cf.verification.active_tiers)
        cf.reset_stats()
        self.assertAlmostEqual(cf([2.0, 3.0], [5.0, 7.0]), 31.0, places=10)
        self.assertEqual(cf.stats()["tier3_hits"], 1)

    def test_adaptive_deopt_circuit_breaker(self) -> None:
        cf = self.compiler.compile_function(int_cubic)
        cf.native_module.set_circuit_breaker(3, 10)
        cf.reset_stats()
        for _ in range(15):
            self.assertEqual(cf(WeirdInt(5)), int_cubic(WeirdInt(5)))
        st = cf.stats()
        self.assertEqual(st["tier1_hits"], 15)
        self.assertGreaterEqual(st["t2_bypassed"], 10)
        self.assertLessEqual(st["deopt_type"], 5)

        for _ in range(15):
            self.assertEqual(cf(7), int_cubic(7))
        self.assertGreater(cf.stats()["tier2_hits"], 0)

    def test_zerocopy_array_and_packed_records(self) -> None:
        cf_dot = self.compiler.compile_function(dot_product)
        a = array("d", [1.5, -2.0, 3.25, 4.0])
        b = array("d", [2.0, 5.0, -4.0, 0.5])
        cf_dot.reset_stats()
        self.assertAlmostEqual(cf_dot(a, b), dot_product(a, b), places=10)
        st = cf_dot.stats()
        self.assertEqual(st["tier3_hits"], 1)
        self.assertEqual(st["zerocopy_hits"], 1)

        cf_ke = self.compiler.compile_function(particle_kinetic_energy)
        raw = [
            {"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0},
            {"vx": -1.5, "vy": 0.5, "vz": 0.25, "mass": 4.0},
        ]
        packed = PackedRecords.from_dicts(raw)
        cf_ke.reset_stats()
        self.assertAlmostEqual(cf_ke(packed), particle_kinetic_energy(raw), places=10)
        st_ke = cf_ke.stats()
        self.assertEqual(st_ke["tier3_hits"], 1)
        self.assertEqual(st_ke["zerocopy_hits"], 1)

    def test_while_break_continue_min(self) -> None:
        cf = self.compiler.compile_function(
            _while_clamped_sum,
            test_cases=[
                TestCase("normal", "normal", ([-5.0, 10.0, 50.0, 60.0, 30.0, 20.0], 45.0)),
                TestCase("empty", "edge", ([], 10.0)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        xs = [-5.0, 10.0, 50.0, 60.0, 30.0, 20.0]
        self.assertAlmostEqual(cf(xs, 45.0), _while_clamped_sum(xs, 45.0), places=10)

    def test_ascii_str_scanning_and_unicode_deopt(self) -> None:
        cf = self.compiler.compile_function(
            _count_spaces_ascii,
            test_cases=[
                TestCase("ascii", "normal", ("hello world\nfrom python",)),
                TestCase("unicode_trap", "type_trap", ("café 🚀 world\n",)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        cf.reset_stats()
        self.assertEqual(cf("a b c\nd"), 3)
        self.assertGreater(cf.stats()["tier2_hits"] + cf.stats()["tier3_hits"], 0)
        cf.reset_stats()
        self.assertEqual(cf("café 🚀\n"), 2)
        self.assertGreater(cf.stats()["deopt_type"], 0)

    def test_runtime_canary_self_healing_latch(self) -> None:
        cf = self.compiler.compile_function(
            dot_product,
            synthesizer=_DriftingCanarySynthesizer(),
            test_cases=None,
        )
        cf.set_canary(interval=3, rtol=1e-7)
        cf.reset_stats()
        a, b, expected = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 32.0
        _ = cf(a, b)
        _ = cf(a, b)
        r3 = cf(a, b)
        self.assertAlmostEqual(r3, expected, places=10)
        st = cf.stats()
        self.assertEqual(st["canary_checks"], 1)
        self.assertEqual(st["canary_trips"], 1)
        cf.reset_stats()
        for _ in range(5):
            self.assertAlmostEqual(cf(a, b), expected, places=10)
        self.assertEqual(cf.stats()["tier3_hits"], 0)
        self.assertEqual(cf.stats()["tier2_hits"], 5)

    def test_numeric_deopt_divzero_sqrt_and_nan(self) -> None:
        cf = self.compiler.compile_function(_safe_div_sqrt)
        cf.reset_stats()
        self.assertAlmostEqual(cf([1.0, 4.0, 16.0]), 1.75, places=10)
        self.assertEqual(cf.stats()["tier3_hits"], 1)
        cf.reset_stats()
        with self.assertRaises(ValueError):
            cf([1.0, -4.0])
        self.assertGreater(cf.stats()["deopt_numeric"], 0)
        cf.reset_stats()
        with self.assertRaises(ZeroDivisionError):
            cf([1.0, 0.0])
        self.assertGreater(cf.stats()["deopt_numeric"], 0)
        cf.reset_stats()
        self.assertTrue(math.isnan(cf([1.0, float("nan")])))
        self.assertGreater(cf.stats()["deopt_numeric"], 0)

    def test_auto_fuzzer_verifies_without_manual_cases(self) -> None:
        cf = self.compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
        cases = generate_auto_fuzz_cases(cf.facts, cf.plan)
        self.assertGreaterEqual(len(cases), 8)
        report = verify_compiled_function(cf, cases)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.active_tiers, [0, 1, 2, 3])

    def test_list_producer_compilation(self) -> None:
        cf = self.compiler.compile_function(
            _saxpy_list,
            test_cases=[
                TestCase("normal", "normal", ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], 2.5)),
                TestCase("zerocopy", "normal", (array("d", [1.0, -2.0, 4.0]), array("d", [0.5, 1.5, -1.0]), 3.0)),
                TestCase("empty", "edge", ([], [], 2.0)),
                TestCase("nan_trap", "numeric_trap", ([1.0, float("nan")], [2.0, 3.0], 1.5)),
                TestCase("bad_elem", "type_trap", ([1.0, "trap"], [2.0, 3.0], 1.5)),
            ],
        )
        self.assertTrue(cf.verification.all_passed)
        self.assertEqual(cf.verification.active_tiers, [0, 1, 2, 3])
        cf.reset_stats()
        out = cf(array("d", [1.0, 2.0, 3.0]), array("d", [4.0, 5.0, 6.0]), 2.0)
        self.assertEqual(out, [6.0, 9.0, 12.0])
        self.assertEqual(cf.stats()["zerocopy_hits"], 1)

    def test_aot_standalone_artifact_and_tamper_fallback(self) -> None:
        root = Path(__file__).resolve().parent.parent
        art_dir = self.cache_dir / "physics_artifact"
        res = build_aot_artifact(
            script_path=root / "examples" / "physics_sim.py",
            output_dir=art_dir,
            as_module=False,
            default_canary_interval=1,
        )
        self.assertTrue(res.all_verified)
        proc = subprocess.run(
            [sys.executable, str(res.entrypoint_path), "--quiet"],
            capture_output=True,
            text=True,
            check=True,
        )
        out1 = json.loads(proc.stdout.strip())
        self.assertEqual(out1["load_statuses"]["nbody_energy"], "native_verified")
        self.assertEqual(out1["load_statuses"]["dot_product"], "native_verified")

        manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        so_path = art_dir / manifest["functions"]["dot_product"]["so_file"]
        so_path.write_bytes(so_path.read_bytes() + b"CORRUPTED")

        proc2 = subprocess.run(
            [sys.executable, str(res.entrypoint_path), "--quiet"],
            capture_output=True,
            text=True,
            check=True,
        )
        out2 = json.loads(proc2.stdout.strip())
        self.assertEqual(out2["load_statuses"]["dot_product"], "fallback_sha256_mismatch")
        self.assertAlmostEqual(out1["return_value"], out2["return_value"], places=5)

    def test_dropin_module_import_killswitch_and_tamper_fallback(self) -> None:
        root = Path(__file__).resolve().parent.parent
        dist_dir = self.cache_dir / "dist_mod"
        res = build_aot_artifact(
            script_path=root / "examples" / "physics_sim.py",
            output_dir=dist_dir,
            as_module=True,
            default_canary_interval=1,
        )
        self.assertTrue(res.all_verified)
        self.assertEqual(res.output_dir, (dist_dir / "physics_sim").resolve())
        self.assertTrue((res.output_dir / "__init__.py").exists())

        probe_code = (
            "import json, physics_sim; "
            "val = physics_sim.main(); "
            "print(json.dumps({'val': val, 'status': physics_sim.__blitzpy_status__(), 'stats': physics_sim.__blitzpy_stats__()}))"
        )

        # 1. Normal import: hits verified native Tier 3 + zero-copy!
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{dist_dir}:{root}"
        env.pop("BLITZPY_DISABLE_NATIVE", None)
        p1 = subprocess.run([sys.executable, "-c", probe_code], env=env, capture_output=True, text=True, check=True)
        d1 = json.loads(p1.stdout.strip())
        self.assertEqual(d1["status"]["nbody_energy"], "native_verified")
        self.assertEqual(d1["status"]["dot_product"], "native_verified")
        self.assertGreater(d1["stats"]["nbody_energy"]["zerocopy_hits"], 0)
        self.assertGreater(d1["stats"]["particle_kinetic_energy"]["zerocopy_hits"], 0)

        # 2. Emergency kill-switch BLITZPY_DISABLE_NATIVE=1: 100% pure Python, exact same result!
        env_kill = dict(env)
        env_kill["BLITZPY_DISABLE_NATIVE"] = "1"
        p2 = subprocess.run([sys.executable, "-c", probe_code], env=env_kill, capture_output=True, text=True, check=True)
        d2 = json.loads(p2.stdout.strip())
        self.assertEqual(d2["status"]["nbody_energy"], "disabled_by_env_killswitch")
        self.assertEqual(d2["stats"], {})
        self.assertAlmostEqual(d1["val"], d2["val"], places=5)

        # 3. Tampered .so inside drop-in module -> SHA-256 fallback to Tier 0, exact same result!
        manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        so_path = res.output_dir / manifest["functions"]["particle_kinetic_energy"]["so_file"]
        so_path.write_bytes(so_path.read_bytes() + b"TAMPER")
        p3 = subprocess.run([sys.executable, "-c", probe_code], env=env, capture_output=True, text=True, check=True)
        d3 = json.loads(p3.stdout.strip())
        self.assertEqual(d3["status"]["particle_kinetic_energy"], "fallback_sha256_mismatch")
        self.assertEqual(d3["status"]["nbody_energy"], "native_verified")
        self.assertAlmostEqual(d1["val"], d3["val"], places=5)

    def test_cli_build_and_inspect(self) -> None:
        root = Path(__file__).resolve().parent.parent
        dist_dir = self.cache_dir / "cli_dist"
        rc_build = cli_main(
            ["build", str(root / "examples" / "text_scan.py"), "--as-module", "-o", str(dist_dir)]
        )
        self.assertEqual(rc_build, 0)
        rc_inspect = cli_main(["inspect", str(dist_dir / "text_scan")])
        self.assertEqual(rc_inspect, 0)


if __name__ == "__main__":
    unittest.main()
