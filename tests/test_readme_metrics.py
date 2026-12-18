"""Tests for scripts/update_readme_metrics.py and README.md topline metrics tracking."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "update_readme_metrics.py"
README_PATH = REPO_ROOT / "README.md"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("update_readme_metrics", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MINIMAL_BASELINE = {
    "schema_version": "1.0",
    "platform": "Darwin-arm64",
    "python_version": "3.14.6",
    "cpu_count": 12,
    "benchmarks": {
        "dot_product_boxed_100k": {
            "pyblitz_ms": 0.12,
            "cpython_ms": 3.6,
            "speedup": 30.0,
        },
        "dot_product_zc_100k": {
            "pyblitz_ms": 0.02,
            "cpython_ms": 5.0,
            "speedup": 250.0,
        },
        "impure_scale_zc_10k": {
            "pyblitz_ms": 0.004,
            "cpython_ms": 0.48,
            "speedup": 120.0,
        },
        "nbody_energy_zc_1000_8core": {
            "pyblitz_ms": 0.07,
            "cpython_ms": 105.0,
            "speedup": 1500.0,
        },
        "sum_squares_range_boxed": {
            "pyblitz_ms": 0.0001,
            "cpython_ms": 8.0,
            "speedup": 80000.0,
        },
    },
}

EXPANDED_BASELINE = {
    "schema_version": "1.1",
    "platform": "Linux-x86_64",
    "python_version": "3.12.9",
    "cpu_count": 16,
    "summary": {
        "boxed_geomean_speedup": 95.4,
        "zerocopy_geomean_speedup": 310.2,
        "peak_boxed_speedup": 84146.13,
        "peak_zerocopy_speedup": 1520.5,
        "direct_scalar_dispatch_ns": 38.5,
        "unit_tests_passed": 128,
        "soundness_kernels_passed": 14,
        "soundness_kernels_total": 14,
        "soundness_traps_passed": 134,
        "soundness_traps_total": 134,
    },
    "benchmarks": {
        "conv1d_unequal_zc": {
            "pyblitz_ms": 0.031,
            "cpython_ms": 6.2,
            "speedup": 200.0,
        },
        "float_bench_boxed": {
            "pyblitz_ms": 0.78,
            "cpython_ms": 24.18,
            "speedup": 31.0,
        },
        "impure_scale_zc_10k": {
            "pyblitz_ms": 0.0039,
            "cpython_ms": 0.4875,
            "speedup": 125.0,
        },
        "int_cubic_direct_ns": {
            "pyblitz_ms": 0.0000385,
            "cpython_ms": 0.000096,
            "speedup": 2.49,
        },
        "log_sum_exp_boxed": {
            "pyblitz_ms": 0.41,
            "cpython_ms": 7.38,
            "speedup": 18.0,
        },
        "nbody_energy_zc_1000_8core": {
            "pyblitz_ms": 0.069,
            "cpython_ms": 104.91,
            "speedup": 1520.5,
        },
        "spectral_norm_AtAv_zc": {
            "pyblitz_ms": 0.039,
            "cpython_ms": 10.53,
            "speedup": 270.0,
        },
        "sum_squares_range_boxed": {
            "pyblitz_ms": 0.00009,
            "cpython_ms": 7.573,
            "speedup": 84146.13,
        },
    },
}

MOCK_BASELINES = {
    "axis2_steady_state": {
        "geomean_speedup_boxed_compute": {
            "pyblitz_boxed": 52.1,
            "pypy": 13.8,
            "numba_unmodified": 8.85,
        },
        "geomean_speedup_zerocopy": {
            "pyblitz_zerocopy": 259.9,
            "numba_numpy": 78.5,
            "cython_typed": 80.2,
        },
    },
    "axis4_adversarial_traps": {
        "summary": {
            "pyblitz_boxed": {
                "passed": 45,
                "total_traps": 45,
                "silent_wrong_result": 0,
            }
        }
    },
}

TEMPLATE_README = """# Example Header

Intro text before metrics.

<!-- PYBLITZ_METRICS_START -->
placeholder
<!-- PYBLITZ_METRICS_END -->

Footer text after metrics.
"""


class TestReadmeMetricsScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_script_module()

    def test_minimal_schema_without_summary(self) -> None:
        block = self.mod.render_metrics_block(
            baseline_data=MINIMAL_BASELINE,
            pyblitz_results=None,
            baselines_results=None,
            tests_dir=None,
        )
        self.assertTrue(block.startswith(self.mod.START_MARKER))
        self.assertTrue(block.endswith(self.mod.END_MARKER))
        # Computed geomean of [30.0, 80000.0] = sqrt(2_400_000) = 1549.19 -> 1,549×
        self.assertIn("**Boxed Compute Geomean Speedup** | **1,549×**", block)
        # Computed geomean of [250.0, 120.0, 1500.0] = (45_000_000)**(1/3) = 355.7×
        self.assertIn("**Zero-Copy SIMD Geomean Speedup** | **355.7×**", block)
        self.assertIn("**Peak Multi-Core SIMD Speedup** | **1,500×**", block)
        self.assertIn("**Peak Boxed Speedup** | **80,000×**", block)
        self.assertIn("**Zero-Copy Atomic In-Place (`array('d')`)** | **120.0×**", block)
        # Absent direct_ns should omit the direct scalar dispatch row
        self.assertNotIn("Direct C `METH_O` Scalar Dispatch Latency", block)
        # Metadata & per-kernel rows
        self.assertIn("Platform: `Darwin-arm64` · Python `3.14.6` · `12` CPU cores", block)
        for bench_name in MINIMAL_BASELINE["benchmarks"]:
            self.assertIn(f"`{bench_name}`", block)

    def test_expanded_schema_with_summary_and_baselines(self) -> None:
        block = self.mod.render_metrics_block(
            baseline_data=EXPANDED_BASELINE,
            pyblitz_results=None,
            baselines_results=MOCK_BASELINES,
            tests_dir=None,
        )
        self.assertIn("**Boxed Compute Geomean Speedup** | **95.4×**", block)
        self.assertIn("PyPy 13.8×", block)
        self.assertIn("Numba 8.85×", block)
        self.assertIn("**Zero-Copy SIMD Geomean Speedup** | **310.2×**", block)
        self.assertIn("Numba+NumPy 78.5×", block)
        self.assertIn("**Peak Multi-Core SIMD Speedup** | **1,520×**", block)
        self.assertIn("**Peak Boxed Speedup** | **84,146×**", block)
        self.assertIn("**Direct C `METH_O` Scalar Dispatch Latency** | **38.5 ns**", block)
        self.assertIn("`14/14` PyPerformance kernels · `134/134` PyPerf traps · `45/45` baseline traps", block)
        self.assertIn("**Automated Test Suite** | **128 passing**", block)
        self.assertIn("Platform: `Linux-x86_64` · Python `3.12.9` · `16` CPU cores", block)
        self.assertIn("`conv1d_unequal_zc`", block)
        self.assertIn("`int_cubic_direct_ns`", block)

    def test_update_and_check_roundtrip_minimal_and_full(self) -> None:
        for label, payload in [("minimal", MINIMAL_BASELINE), ("expanded", EXPANDED_BASELINE)]:
            with self.subTest(schema=label), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                readme = tmp_path / "README.md"
                baseline = tmp_path / "baseline_gate.json"
                readme.write_text(TEMPLATE_README, encoding="utf-8")
                baseline.write_text(json.dumps(payload), encoding="utf-8")

                # Initially stale -> --check must fail with helpful instructions
                err_buf = io.StringIO()
                with patch.object(sys, "stderr", err_buf):
                    rc_stale = self.mod.main(["--check", "--readme", str(readme), "--baseline", str(baseline)])
                self.assertEqual(rc_stale, 1)
                self.assertIn("python3 scripts/update_readme_metrics.py", err_buf.getvalue())

                # Update in place -> succeeds and preserves surrounding text
                rc_update = self.mod.main(["--readme", str(readme), "--baseline", str(baseline)])
                self.assertEqual(rc_update, 0)
                updated_text = readme.read_text(encoding="utf-8")
                self.assertIn("# Example Header\n\nIntro text before metrics.", updated_text)
                self.assertIn("Footer text after metrics.", updated_text)
                self.assertNotIn("placeholder", updated_text)

                # --check now passes
                rc_ok = self.mod.main(["--check", "--readme", str(readme), "--baseline", str(baseline)])
                self.assertEqual(rc_ok, 0)

                # Mutating baseline JSON makes README stale again -> --check fails
                mutated = json.loads(json.dumps(payload))
                mutated["benchmarks"]["impure_scale_zc_10k"]["speedup"] = 999.9
                baseline.write_text(json.dumps(mutated), encoding="utf-8")
                err_buf2 = io.StringIO()
                with patch.object(sys, "stderr", err_buf2):
                    rc_stale2 = self.mod.main(["--check", "--readme", str(readme), "--baseline", str(baseline)])
                self.assertEqual(rc_stale2, 1)

    def test_direct_scalar_ns_without_summary(self) -> None:
        data_ms = json.loads(json.dumps(MINIMAL_BASELINE))
        data_ms["benchmarks"]["int_cubic_direct_ns"] = {
            "pyblitz_ms": 0.000042,
            "cpython_ms": 0.000105,
            "speedup": 2.5,
        }
        block_ms = self.mod.render_metrics_block(baseline_data=data_ms)
        self.assertIn("**Direct C `METH_O` Scalar Dispatch Latency** | **42.0 ns**", block_ms)
        self.assertIn("vs 105 ns CPython", block_ms)

        data_ns = json.loads(json.dumps(MINIMAL_BASELINE))
        data_ns["benchmarks"]["int_cubic_direct_ns"] = {
            "pyblitz_ns": 39.2,
            "cpython_ns": 98.0,
            "speedup": 2.5,
        }
        block_ns = self.mod.render_metrics_block(baseline_data=data_ns)
        self.assertIn("**Direct C `METH_O` Scalar Dispatch Latency** | **39.2 ns**", block_ns)
        self.assertIn("vs 98.0 ns CPython", block_ns)

    def test_missing_markers_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            readme = tmp_path / "README.md"
            baseline = tmp_path / "baseline_gate.json"
            readme.write_text("# No markers here\n", encoding="utf-8")
            baseline.write_text(json.dumps(MINIMAL_BASELINE), encoding="utf-8")
            err_buf = io.StringIO()
            with patch.object(sys, "stderr", err_buf):
                rc = self.mod.main(["--readme", str(readme), "--baseline", str(baseline)])
            self.assertEqual(rc, 1)
            self.assertIn("PYBLITZ_METRICS_START", err_buf.getvalue())

    def test_repo_readme_passes_check_and_has_new_ux_docs(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"README metrics check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        readme_text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("<!-- PYBLITZ_METRICS_START -->", readme_text)
        self.assertIn("<!-- PYBLITZ_METRICS_END -->", readme_text)
        self.assertIn("import pyblitz.auto", readme_text)
        self.assertIn("@pyblitz.jit", readme_text)
        self.assertIn("pyblitz.accelerate(", readme_text)
        self.assertIn("pyblitz.enable(", readme_text)
        self.assertIn("pyblitz.disable(", readme_text)
        self.assertIn("pyblitz.status()", readme_text)
        self.assertIn("pyblitz.stats()", readme_text)
        self.assertIn("pyblitz install-hooks", readme_text)
        self.assertIn("python3 scripts/update_readme_metrics.py", readme_text)


if __name__ == "__main__":
    unittest.main()
