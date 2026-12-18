"""Verification tests for the real compiler baselines harness & JSON schema."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.baseline_harness import run_all_baselines


class TestBaselinesHarness(unittest.TestCase):
    def test_quick_harness_and_json_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_json = td_path / "results_baselines.json"
            report = run_all_baselines(
                cache_dir=td_path / "cache",
                output_json=out_json,
                quick=True,
                rebuild=False,
            )

            self.assertTrue(out_json.exists())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))

            # Top-level schema keys
            for key in (
                "schema_version",
                "timestamp_utc",
                "environment",
                "baselines",
                "axis1_compatibility",
                "axis2_steady_state",
                "axis3_startup_warmup",
                "axis4_adversarial_traps",
            ):
                self.assertIn(key, loaded)

            # Axis 1: pyblitz achieves 100% unmodified compatibility (normal + all traps)
            bp_compat = loaded["axis1_compatibility"]["pyblitz_boxed"]
            self.assertEqual(bp_compat["normal_compatibility_pct"], 100.0)
            self.assertEqual(bp_compat["full_sound_compatibility_pct"], 100.0)
            self.assertFalse(bp_compat["requires_manual_rewrite"])

            # Axis 2: boxed & zero-copy timings exist and are positive
            boxed = loaded["axis2_steady_state"]["boxed"]
            for wl in (
                "dot_product",
                "nbody_energy",
                "particle_kinetic_energy",
                "safe_div_sqrt",
                "mandelbrot_count",
                "float_bench",
                "monte_carlo_pi_lcg",
                "ascii_wordcount",
            ):
                self.assertIn(wl, boxed)
            self.assertGreater(boxed["dot_product"]["cpython_312_ms"], 0.0)
            self.assertGreater(boxed["dot_product"]["speedups_vs_cpython"]["pyblitz_boxed"], 1.0)

            zc = loaded["axis2_steady_state"]["zerocopy"]
            self.assertGreater(len(zc), 0)
            for label, row in zc.items():
                self.assertGreater(row["timings_ms"]["pyblitz_zerocopy"], 0.0)
                self.assertGreater(row["speedups_vs_cpython"]["pyblitz_zerocopy"], 1.0)

            # Axis 3: cold startup timings populated
            startup = loaded["axis3_startup_warmup"]["baselines"]
            self.assertIn("cpython_312", startup)
            self.assertIn("pyblitz_aot_deploy_boxed", startup)
            self.assertIn("pyblitz_aot_cached", startup)
            self.assertGreater(startup["pyblitz_aot_deploy_boxed"]["import_and_first_call_ms"], 0.0)
            if loaded["baselines"]["numba_unmodified"]["available"]:
                self.assertIn("numba_cold_jit", startup)
                self.assertGreater(
                    startup["numba_cold_jit"]["import_and_first_call_ms"],
                    startup["pyblitz_aot_deploy_boxed"]["import_and_first_call_ms"],
                )

            # Axis 4: pyblitz passes 100% of adversarial traps with zero silent wrong results
            trap_summary = loaded["axis4_adversarial_traps"]["summary"]
            self.assertEqual(trap_summary["pyblitz_boxed"]["soundness_rate_pct"], 100.0)
            self.assertEqual(trap_summary["pyblitz_boxed"]["silent_wrong_result"], 0)
            self.assertEqual(trap_summary["pyblitz_boxed"]["wrong_exception"], 0)
            self.assertGreaterEqual(trap_summary["pyblitz_boxed"]["total_traps"], 40)

            # If Cython & mypyc are installed in this venv, verify unmodified compiles 100%
            if loaded["baselines"]["cython_unmodified"]["available"]:
                self.assertEqual(loaded["axis1_compatibility"]["cython_unmodified"]["normal_compatibility_pct"], 100.0)
            if loaded["baselines"]["mypyc_unmodified"]["available"]:
                self.assertEqual(loaded["axis1_compatibility"]["mypyc_unmodified"]["normal_compatibility_pct"], 100.0)

            # If Numba is installed in this venv, verify it genuinely records silent wrong results & compile refusals
            if loaded["baselines"]["numba_unmodified"]["available"]:
                nb_traps = trap_summary["numba_unmodified"]
                self.assertGreater(nb_traps["silent_wrong_result"], 0)
                self.assertGreater(nb_traps["compile_refused"], 0)
                self.assertLess(nb_traps["soundness_rate_pct"], 100.0)

            # Ensure report returned equals JSON on disk
            self.assertEqual(report["schema_version"], loaded["schema_version"])


if __name__ == "__main__":
    unittest.main()
