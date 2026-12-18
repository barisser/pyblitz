"""CLI runner for the pyblitz real compiler baselines benchmark suite.

Usage:
    .bench_venv/bin/python -m benchmarks.run_baselines [--quick] [--rebuild] [--output PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from benchmarks.baseline_harness import run_all_baselines


def _fmt_sp(val: float | None) -> str:
    if val is None:
        return "   —   "
    return f"{val:6.1f}x"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "    —    "
    if val < 0.01:
        return f"{val * 1000.0:7.2f}µs"
    return f"{val:7.3f}ms"


def print_summary_tables(report: dict[str, Any]) -> None:
    env = report["environment"]
    print("=" * 112)
    print("  PYBLITZ REAL COMPILER BASELINES BENCHMARK SUITE")
    print(f"  Host: {env['cpu']} ({env['cpu_cores']} cores, {env['ram_gb']} GB) | {env['os']}")
    print(f"  Python: {env['python_version']} | Versions: {env['versions']}")
    print("=" * 112)

    # Axis 1: Compatibility
    print("\n[AXIS 1] UNMODIFIED COMPATIBILITY COVERAGE")
    print("-" * 112)
    print(f"{'Baseline':<24} {'ManualRewrite':<14} {'NormalPass':>11} {'AllTrapsPass':>13} {'Normal%':>9} {'Sound%':>9}")
    print("-" * 112)
    for bname, row in report["axis1_compatibility"].items():
        rw = "YES" if row["requires_manual_rewrite"] else "no"
        print(
            f"{bname:<24} {rw:<14} "
            f"{row['compiled_and_passed_normal']:>4}/{row['total_workloads']:<6} "
            f"{row['passed_normal_and_all_traps']:>5}/{row['total_workloads']:<7} "
            f"{row['normal_compatibility_pct']:>8.1f}% "
            f"{row['full_sound_compatibility_pct']:>8.1f}%"
        )

    # Axis 2a: Steady-state boxed speedups
    print("\n[AXIS 2A] STEADY-STATE SPEEDUP VS CPYTHON 3.12 (UNMODIFIED BOXED INPUTS)")
    print("-" * 112)
    cols = ["pyblitz_boxed", "cython_unmodified", "mypyc_unmodified", "numba_unmodified", "pypy", "cpython_314", "mypyc_typed"]
    header = f"{'Workload':<28} {'CP3.12':>9} " + " ".join(f"{c[:10]:>10}" for c in cols)
    print(header)
    print("-" * 112)
    for wl_name, row in report["axis2_steady_state"]["boxed"].items():
        sp = row["speedups_vs_cpython"]
        vals = " ".join(f"{_fmt_sp(sp.get(c)):>10}" for c in cols)
        print(f"{wl_name:<28} {_fmt_ms(row['cpython_312_ms']):>9} {vals}")
    gm = report["axis2_steady_state"]["geomean_speedup_boxed_compute"]
    gm_vals = " ".join(f"{_fmt_sp(gm.get(c)):>10}" for c in cols)
    print("-" * 112)
    print(f"{'Geomean (compute)':<28} {'1.0x':>9} {gm_vals}")

    # Axis 2b: Steady-state zero-copy speedups
    print("\n[AXIS 2B] STEADY-STATE SPEEDUP VS CPYTHON 3.12 (ZERO-COPY LAYOUTS)")
    print("-" * 112)
    zc_cols = ["pyblitz_zerocopy", "hand_c", "numba_numpy", "cython_typed"]
    print(f"{'Workload (Zero-Copy)':<36} {'CP3.12':>9} " + " ".join(f"{c:>16}" for c in zc_cols) + f" {'BP/HandC':>10}")
    print("-" * 112)
    for label, row in report["axis2_steady_state"]["zerocopy"].items():
        sp = row["speedups_vs_cpython"]
        vals = " ".join(f"{_fmt_sp(sp.get(c)):>16}" for c in zc_cols)
        ratio = f"{row['pyblitz_vs_hand_c_ratio']:.2f}x" if row["pyblitz_vs_hand_c_ratio"] else "   —   "
        print(f"{label:<36} {_fmt_ms(row['cpython_312_ms']):>9} {vals} {ratio:>10}")

    # Axis 3: Startup / Warmup
    print(f"\n[AXIS 3] COLD STARTUP / WARMUP TIME ({report['axis3_startup_warmup']['benchmark_kernels']})")
    print("-" * 112)
    print(f"{'Baseline':<26} {'Proc->1stRes (ms)':>18} {'Import+1stCall (ms)':>20} {'Notes'}")
    print("-" * 112)
    for bname, row in report["axis3_startup_warmup"]["baselines"].items():
        print(
            f"{bname:<26} {row['cold_process_to_first_result_ms']:>18.1f} "
            f"{row['import_and_first_call_ms']:>20.1f}   {row.get('notes', '')[:50]}"
        )

    # Axis 4: Adversarial Traps
    print("\n[AXIS 4] ADVERSARIAL TRAP SOUNDNESS SUMMARY")
    print("-" * 112)
    print(f"{'Baseline':<24} {'Pass':>6} {'SilentWrong':>12} {'WrongExc':>10} {'Refused':>9} {'Soundness%':>11}")
    print("-" * 112)
    for bname, row in report["axis4_adversarial_traps"]["summary"].items():
        print(
            f"{bname:<24} {row['passed']:>3}/{row['total_traps']:<2} "
            f"{row['silent_wrong_result']:>12} {row['wrong_exception']:>10} "
            f"{row['compile_refused']:>9} {row['soundness_rate_pct']:>10.1f}%"
        )
    print("=" * 112)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pyblitz real compiler baselines benchmark suite.")
    parser.add_argument("--quick", action="store_true", help="Run scaled-down fast mode for smoke testing.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of all native baseline extensions.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results_baselines.json",
        help="Path to write structured JSON results.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress formatted table output.")
    args = parser.parse_args(argv)

    report = run_all_baselines(
        output_json=args.output,
        quick=args.quick,
        rebuild=args.rebuild,
    )
    if not args.quiet:
        print_summary_tables(report)
        print(f"Wrote baseline results JSON to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
