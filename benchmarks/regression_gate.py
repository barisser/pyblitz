"""Every-improvement CI & performance regression gate (`blitzpy check`).

Runs 3 mandatory gates on every compiler change:
  1. Full unit, safety, trap, AOT tamper, and multi-thread/process concurrency test suite.
  2. 14-kernel PyPerformance soundness & trap verification gate (0 silent bugs, 0 unexpected demotions).
  3. Curated speed regression benchmark gate (boxed + zero-copy + 8-core parallel + multi-thread throughput)
     compared against `benchmarks/baseline_gate.json`, failing if any kernel regresses beyond threshold.

Usage:
    python3 -m blitzpy check
    python3 -m blitzpy check --max-regression-pct 25
    python3 -m blitzpy check --update-baseline
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

from blitzpy import PackedRecords, SpeculativeCompiler
from blitzpy.verifier import verify_compiled_function
from blitzpy.workloads import (
    dot_product,
    impure_scale_in_place,
    inv_dist,
    nbody_energy,
    particle_kinetic_energy,
    particle_pairwise_repulsion,
    sum_squares_range,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_GATE_PATH = REPO_ROOT / "benchmarks" / "baseline_gate.json"


def _median_ms(fn: Any, args: tuple[Any, ...], iters: int, samples: int = 5, mutate_arg0: bool = False) -> float:
    if mutate_arg0:
        # Pre-copy outside timing window so we measure pure mutation time
        def make_copy(x: Any) -> Any:
            return array("d", x) if isinstance(x, array) else list(x)

        fn(make_copy(args[0]), *args[1:])
        vals = []
        for _ in range(samples):
            copies = [make_copy(args[0]) for _ in range(iters)]
            t0 = time.perf_counter()
            for c in copies:
                fn(c, *args[1:])
            vals.append(((time.perf_counter() - t0) / iters) * 1000.0)
        return statistics.median(vals)

    fn(*args)
    vals = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        vals.append(((time.perf_counter() - t0) / iters) * 1000.0)
    return statistics.median(vals)


def _stage1_unit_tests() -> tuple[bool, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    summary = lines[-1] if lines else "no output"
    ran_line = next((ln for ln in reversed(lines) if ln.startswith("Ran ")), "")
    ok = proc.returncode == 0
    if not ok:
        print(proc.stderr[-2000:] if proc.stderr else proc.stdout[-2000:])
    return ok, f"{ran_line} ({summary}, {dt:.1f}s)"


def _stage2_pyperf_soundness(cache_dir: Path, rebuild: bool) -> tuple[bool, str]:
    from benchmarks.pyperf_suite import build_pyperf_suite, safe_auto_fuzz_cases

    compiler = SpeculativeCompiler(provider="offline", cache_dir=cache_dir, rebuild=rebuild)
    kernels = build_pyperf_suite()
    total_traps = 0
    passed_traps = 0
    failed_kernels: list[str] = []

    for k in kernels:
        cf = compiler.compile_function(k.fn, helper_functions=k.helpers)
        cases = list(k.test_cases) + safe_auto_fuzz_cases(cf.facts, cf.plan)
        rep = verify_compiled_function(cf, cases)
        for c in rep.cases:
            if c.category != "normal":
                total_traps += 1
                if c.passed:
                    passed_traps += 1
        if not rep.all_passed or rep.disabled_tiers:
            failed_kernels.append(f"{k.name}(disabled={rep.disabled_tiers})")

    ok = not failed_kernels and (passed_traps == total_traps)
    detail = f"{len(kernels) - len(failed_kernels)}/{len(kernels)} kernels verified, {passed_traps}/{total_traps} traps PASS"
    if failed_kernels:
        detail += f" | FAILED: {', '.join(failed_kernels)}"
    return ok, detail


def _stage3_perf_benchmarks(cache_dir: Path, rebuild: bool) -> dict[str, dict[str, float]]:
    import random
    from benchmarks.pyperf_suite import ascii_wordcount, mandelbrot_count, monte_carlo_pi_lcg

    compiler = SpeculativeCompiler(provider="offline", cache_dir=cache_dir, rebuild=rebuild)
    rng = random.Random(42)

    vec_a = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    vec_b = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    arr_a = array("d", vec_a)
    arr_b = array("d", vec_b)

    nb_xs = [rng.uniform(-5.0, 5.0) for _ in range(350)]
    nb_ys = [rng.uniform(-5.0, 5.0) for _ in range(350)]
    nb_zs = [rng.uniform(-5.0, 5.0) for _ in range(350)]
    nb_ms = [rng.uniform(0.5, 2.0) for _ in range(350)]

    nb1k_xs = array("d", (nb_xs * 3)[:1000])
    nb1k_ys = array("d", (nb_ys * 3)[:1000])
    nb1k_zs = array("d", (nb_zs * 3)[:1000])
    nb1k_ms = array("d", (nb_ms * 3)[:1000])

    p_pair = [
        {"x": rng.uniform(-5.0, 5.0), "y": rng.uniform(-5.0, 5.0), "mass": rng.uniform(0.5, 2.5)}
        for _ in range(300)
    ]
    p_ke_raw = [
        {
            "vx": rng.uniform(-5.0, 5.0),
            "vy": rng.uniform(-5.0, 5.0),
            "vz": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 3.0),
        }
        for _ in range(50_000)
    ]
    p_ke_soa = PackedRecords.from_dicts(p_ke_raw)

    imp_list = [rng.uniform(-5.0, 5.0) for _ in range(10_000)]
    imp_arr = array("d", imp_list)
    ascii_text = ("alpha beta gamma\tdelta\nepsilon zeta eta theta\n" * 4000)

    cf_sq = compiler.compile_function(sum_squares_range)
    cf_mc = compiler.compile_function(monte_carlo_pi_lcg)
    cf_mb = compiler.compile_function(mandelbrot_count)
    cf_dot = compiler.compile_function(dot_product)
    cf_nb = compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
    cf_pp = compiler.compile_function(particle_pairwise_repulsion)
    cf_ke = compiler.compile_function(particle_kinetic_energy)
    cf_imp = compiler.compile_function(impure_scale_in_place)
    cf_aw = compiler.compile_function(ascii_wordcount)

    specs: list[tuple[str, Any, Any, tuple[Any, ...], int, int, bool]] = [
        ("sum_squares_range_boxed", sum_squares_range, cf_sq, (0, 200_000), 5, 50, False),
        ("monte_carlo_pi_lcg_boxed", monte_carlo_pi_lcg, cf_mc, (42, 100_000), 3, 15, False),
        ("mandelbrot_count_boxed", mandelbrot_count, cf_mb, (80, 60, 50), 3, 15, False),
        ("dot_product_boxed_100k", dot_product, cf_dot, (vec_a, vec_b), 5, 25, False),
        ("dot_product_zc_100k", dot_product, cf_dot, (arr_a, arr_b), 5, 60, False),
        ("nbody_energy_boxed_350", nbody_energy, cf_nb, (nb_xs, nb_ys, nb_zs, nb_ms), 3, 20, False),
        ("nbody_energy_zc_1000_8core", nbody_energy, cf_nb, (nb1k_xs, nb1k_ys, nb1k_zs, nb1k_ms), 2, 10, False),
        ("particle_pairwise_boxed_300", particle_pairwise_repulsion, cf_pp, (p_pair,), 3, 20, False),
        ("particle_ke_zc_soa_50k", particle_kinetic_energy, cf_ke, (p_ke_soa,), 3, 60, False),
        ("impure_scale_boxed_10k", impure_scale_in_place, cf_imp, (imp_list, 2.5), 5, 20, True),
        ("impure_scale_zc_10k", impure_scale_in_place, cf_imp, (imp_arr, 2.5), 5, 40, True),
        ("ascii_wordcount_188kb", ascii_wordcount, cf_aw, (ascii_text,), 3, 20, False),
    ]

    metrics: dict[str, dict[str, float]] = {}
    for name, py_fn, cf_fn, args, py_iters, cf_iters, mut in specs:
        py_ms = _median_ms(py_fn, args, py_iters, samples=3, mutate_arg0=mut)
        cf_ms = _median_ms(cf_fn, args, cf_iters, samples=5, mutate_arg0=mut)
        metrics[name] = {
            "cpython_ms": round(py_ms, 5),
            "blitzpy_ms": round(cf_ms, 5),
            "speedup": round(py_ms / cf_ms, 2) if cf_ms > 0 else 0.0,
        }

    # Multi-thread concurrent throughput check (4 Python threads calling ZC dot_product concurrently)
    def mt_dot() -> float:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(cf_dot, arr_a, arr_b) for _ in range(16)]
            return sum(f.result() for f in futs)

    mt_ms = _median_ms(mt_dot, (), iters=5, samples=3)
    metrics["mt_4threads_16x_dot_zc"] = {
        "cpython_ms": round(metrics["dot_product_zc_100k"]["cpython_ms"] * 16.0, 5),
        "blitzpy_ms": round(mt_ms, 5),
        "speedup": round((metrics["dot_product_zc_100k"]["cpython_ms"] * 16.0) / mt_ms, 2) if mt_ms > 0 else 0.0,
    }
    return metrics


def run_regression_gate(
    max_regression_pct: float = 25.0,
    update_baseline: bool = False,
    rebuild: bool = False,
    skip_tests: bool = False,
) -> int:
    cache_dir = REPO_ROOT / ".blitzpy_cache"
    print("=" * 100)
    print(
        f"  BLITZPY IMPROVEMENT REGRESSION GATE  "
        f"(Python {sys.version.split()[0]}, {platform.system()}-{platform.machine()})"
    )
    print("=" * 100)

    overall_ok = True

    # Stage 1: Full test suite
    if not skip_tests:
        print("\n[STAGE 1/3] FULL UNIT, SAFETY, TRAP & CONCURRENCY TEST SUITE")
        t_ok, t_msg = _stage1_unit_tests()
        print(f"  -> {'PASS' if t_ok else 'FAIL'}: {t_msg}")
        if not t_ok:
            overall_ok = False
    else:
        print("\n[STAGE 1/3] SKIPPED (--skip-tests)")

    # Stage 2: 14-kernel PyPerformance soundness & trap gate
    print("\n[STAGE 2/3] 14-KERNEL PYPERFORMANCE SOUNDNESS & TRAP GATE")
    s_ok, s_msg = _stage2_pyperf_soundness(cache_dir, rebuild=rebuild)
    print(f"  -> {'PASS' if s_ok else 'FAIL'}: {s_msg}")
    if not s_ok:
        overall_ok = False

    # Stage 3: Speed regression benchmark gate
    print(f"\n[STAGE 3/3] SPEED REGRESSION BENCHMARK GATE (max allowed slowdown: {max_regression_pct:.0f}%)")
    current = _stage3_perf_benchmarks(cache_dir, rebuild=rebuild)

    baseline_data: dict[str, Any] | None = None
    if BASELINE_GATE_PATH.exists():
        baseline_data = json.loads(BASELINE_GATE_PATH.read_text(encoding="utf-8"))

    print("-" * 100)
    print(
        f"{'Benchmark':<30} {'Base ms':>10} {'Curr ms':>10} {'Delta':>9} "
        f"{'vs CPython':>11} {'Status':>10}"
    )
    print("-" * 100)

    regressions: list[str] = []
    base_metrics = (baseline_data or {}).get("benchmarks", {})

    for name, cur in current.items():
        c_ms = cur["blitzpy_ms"]
        sp = cur["speedup"]
        b = base_metrics.get(name)
        if b and b.get("blitzpy_ms", 0) > 0:
            b_ms = float(b["blitzpy_ms"])
            # Guard ultra-fast sub-5us folded loops with a tiny 0.005ms absolute noise floor
            noise_floor_ms = 0.005
            delta_pct = ((c_ms - b_ms) / max(b_ms, noise_floor_ms)) * 100.0
            regressed = (c_ms - b_ms) > noise_floor_ms and delta_pct > max_regression_pct
            status = "REGRESS" if regressed else ("FASTER" if delta_pct < -10.0 else "OK")
            if regressed:
                regressions.append(f"{name} (+{delta_pct:.1f}%: {b_ms:.4f}ms -> {c_ms:.4f}ms)")
            base_s = f"{b_ms:10.4f}"
            delta_s = f"{delta_pct:+8.1f}%"
        else:
            base_s = "     (new)"
            delta_s = "       —"
            status = "NEW"
        print(f"{name:<30} {base_s} {c_ms:10.4f} {delta_s:>9} {sp:10.1f}x {status:>10}")

    if regressions and not update_baseline:
        overall_ok = False
        print("\n  REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"    - {r}")

    if update_baseline or not BASELINE_GATE_PATH.exists():
        payload = {
            "schema_version": "1.0",
            "python_version": sys.version.split()[0],
            "platform": f"{platform.system()}-{platform.machine()}",
            "cpu_count": os.cpu_count(),
            "benchmarks": current,
        }
        BASELINE_GATE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\n  Saved baseline gate snapshot to {BASELINE_GATE_PATH}")

    print("\n" + "=" * 100)
    print(f"  BLITZPY CHECK RESULT: {'PASS' if overall_ok else 'FAIL'}")
    print("=" * 100)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run blitzpy improvement regression gate")
    ap.add_argument("--max-regression-pct", type=float, default=25.0)
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    raise SystemExit(
        run_regression_gate(
            max_regression_pct=a.max_regression_pct,
            update_baseline=a.update_baseline,
            rebuild=a.rebuild,
            skip_tests=a.skip_tests,
        )
    )
