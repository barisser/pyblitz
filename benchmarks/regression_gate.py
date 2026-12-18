"""Every-improvement CI & performance regression gate (`pyblitz check`).

Runs 3 mandatory gates on every compiler change:
  1. Full unit, safety, trap, AOT tamper, and multi-thread/process concurrency test suite.
  2. 14-kernel PyPerformance soundness & trap verification gate (0 silent bugs, 0 unexpected demotions).
  3. Curated speed regression benchmark gate (boxed + zero-copy + 8-core parallel + multi-thread throughput)
     compared against `benchmarks/baseline_gate.json`, failing if any kernel regresses beyond threshold.

Usage:
    python3 -m pyblitz check
    python3 -m pyblitz check --max-regression-pct 25
    python3 -m pyblitz check --update-baseline
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any

from pyblitz import PackedRecords, SpeculativeCompiler
from pyblitz.verifier import verify_compiled_function
from pyblitz.workloads import (
    dot_product,
    impure_scale_in_place,
    int_cubic,
    inv_dist,
    nbody_energy,
    particle_kinetic_energy,
    particle_pairwise_repulsion,
    sum_squares_range,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_GATE_PATH = REPO_ROOT / "benchmarks" / "baseline_gate.json"


def conv1d_sum(sig: list[float], kern: list[float]) -> float:
    """Unequal-length 1D convolution sum (verifies Tier 3 unequal-length lists + zero-copy)."""
    n = len(sig)
    m = len(kern)
    total = 0.0
    for i in range(n - m + 1):
        for j in range(m):
            total += sig[i + j] * kern[j]
    return total


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0.0]
    if not pos:
        return None
    return round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 2)


def _median_direct_1arg_ms(fn: Any, arg: Any, iters: int, samples: int = 5) -> float:
    """Measure direct 1-argument call latency without tuple `*args` unpacking overhead."""
    fn(arg)
    vals = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(arg)
        vals.append(((time.perf_counter() - t0) / iters) * 1000.0)
    return statistics.median(vals)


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


def _stage1_unit_tests() -> tuple[bool, str, int | None]:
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
    tests_ran: int | None = None
    m = re.match(r"Ran\s+(\d+)\s+test", ran_line)
    if m:
        tests_ran = int(m.group(1))
    if not ok:
        print(proc.stderr[-2000:] if proc.stderr else proc.stdout[-2000:])
    return ok, f"{ran_line} ({summary}, {dt:.1f}s)", (tests_ran if ok else None)


def _stage2_pyperf_soundness(cache_dir: Path, rebuild: bool) -> tuple[bool, str, dict[str, int]]:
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

    kernels_total = len(kernels)
    kernels_passed = kernels_total - len(failed_kernels)
    ok = not failed_kernels and (passed_traps == total_traps)
    detail = f"{kernels_passed}/{kernels_total} kernels verified, {passed_traps}/{total_traps} traps PASS"
    if failed_kernels:
        detail += f" | FAILED: {', '.join(failed_kernels)}"
    counts = {
        "soundness_kernels_passed": kernels_passed,
        "soundness_kernels_total": kernels_total,
        "soundness_traps_passed": passed_traps,
        "soundness_traps_total": total_traps,
    }
    return ok, detail, counts


def _stage3_perf_benchmarks(cache_dir: Path, rebuild: bool) -> dict[str, dict[str, float]]:
    import random
    from benchmarks.pyperf_suite import (
        ascii_wordcount,
        float_bench,
        log_sum_exp,
        mandelbrot_count,
        monte_carlo_pi_lcg,
        saxpy_list,
        spectral_norm_AtAv_norm,
        spectral_norm_eval_A,
    )

    compiler = SpeculativeCompiler(provider="offline", cache_dir=cache_dir, rebuild=rebuild)
    rng = random.Random(42)

    vec_a = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    vec_b = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    arr_a = array("d", vec_a)
    arr_b = array("d", vec_b)

    lse_xs = [rng.uniform(-5.0, 5.0) for _ in range(100_000)]
    lse_arr = array("d", lse_xs)

    spec_u = [1.0 + 0.01 * (i % 7) for i in range(200)]
    spec_u_arr = array("d", spec_u)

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

    conv_sig_arr = array("d", (rng.uniform(-5.0, 5.0) for _ in range(4_000)))
    conv_kern_arr = array("d", (rng.uniform(-1.0, 1.0) for _ in range(16)))

    cf_sq = compiler.compile_function(sum_squares_range)
    cf_mc = compiler.compile_function(monte_carlo_pi_lcg)
    cf_mb = compiler.compile_function(mandelbrot_count)
    cf_dot = compiler.compile_function(dot_product)
    cf_nb = compiler.compile_function(nbody_energy, helper_functions={"inv_dist": inv_dist})
    cf_pp = compiler.compile_function(particle_pairwise_repulsion)
    cf_ke = compiler.compile_function(particle_kinetic_energy)
    cf_imp = compiler.compile_function(impure_scale_in_place)
    cf_aw = compiler.compile_function(ascii_wordcount)
    cf_spec = compiler.compile_function(
        spectral_norm_AtAv_norm,
        helper_functions={"spectral_norm_eval_A": spectral_norm_eval_A},
    )
    cf_fb = compiler.compile_function(float_bench)
    cf_lse = compiler.compile_function(log_sum_exp)
    cf_saxpy = compiler.compile_function(saxpy_list)
    cf_cubic = compiler.compile_function(int_cubic)
    cf_conv = compiler.compile_function(conv1d_sum)

    # Verify Tier 3 unequal-length zero-copy hit on conv1d_sum
    cf_conv.reset_stats()
    _ = cf_conv(conv_sig_arr, conv_kern_arr)
    conv_stats = cf_conv.stats()
    if conv_stats.get("tier3_hits", 0) < 1 or conv_stats.get("zerocopy_hits", 0) < 1:
        raise RuntimeError(
            f"conv1d_unequal_zc failed to hit Tier 3 zero-copy (stats={conv_stats})"
        )

    specs: list[tuple[str, Any, Any, tuple[Any, ...], int, int, bool]] = [
        ("sum_squares_range_boxed", sum_squares_range, cf_sq, (0, 200_000), 5, 200, False),
        ("monte_carlo_pi_lcg_boxed", monte_carlo_pi_lcg, cf_mc, (42, 100_000), 3, 150, False),
        ("mandelbrot_count_boxed", mandelbrot_count, cf_mb, (80, 60, 50), 3, 120, False),
        ("dot_product_boxed_100k", dot_product, cf_dot, (vec_a, vec_b), 5, 80, False),
        ("dot_product_zc_100k", dot_product, cf_dot, (arr_a, arr_b), 5, 200, False),
        ("nbody_energy_boxed_350", nbody_energy, cf_nb, (nb_xs, nb_ys, nb_zs, nb_ms), 3, 120, False),
        ("nbody_energy_zc_1000_8core", nbody_energy, cf_nb, (nb1k_xs, nb1k_ys, nb1k_zs, nb1k_ms), 2, 40, False),
        ("particle_pairwise_boxed_300", particle_pairwise_repulsion, cf_pp, (p_pair,), 3, 100, False),
        ("particle_ke_zc_soa_50k", particle_kinetic_energy, cf_ke, (p_ke_soa,), 3, 250, False),
        ("impure_scale_boxed_10k", impure_scale_in_place, cf_imp, (imp_list, 2.5), 5, 25, True),
        ("impure_scale_zc_10k", impure_scale_in_place, cf_imp, (imp_arr, 2.5), 5, 100, True),
        ("ascii_wordcount_188kb", ascii_wordcount, cf_aw, (ascii_text,), 3, 200, False),
        # Expanded high-signal workloads
        ("spectral_norm_AtAv_boxed", spectral_norm_AtAv_norm, cf_spec, (spec_u,), 3, 120, False),
        ("spectral_norm_AtAv_zc", spectral_norm_AtAv_norm, cf_spec, (spec_u_arr,), 3, 150, False),
        ("float_bench_boxed", float_bench, cf_fb, (50_000,), 3, 60, False),
        ("log_sum_exp_boxed", log_sum_exp, cf_lse, (lse_xs,), 3, 100, False),
        ("log_sum_exp_zc", log_sum_exp, cf_lse, (lse_arr,), 3, 160, False),
        ("saxpy_list_boxed", saxpy_list, cf_saxpy, (vec_a, vec_b, 2.5), 3, 20, False),
        ("saxpy_list_zc", saxpy_list, cf_saxpy, (arr_a, arr_b, 2.5), 3, 30, False),
        ("conv1d_unequal_zc", conv1d_sum, cf_conv, (conv_sig_arr, conv_kern_arr), 3, 200, False),
    ]

    metrics: dict[str, dict[str, float]] = {}
    for name, py_fn, cf_fn, args, py_iters, cf_iters, mut in specs:
        py_ms = _median_ms(py_fn, args, py_iters, samples=3, mutate_arg0=mut)
        cf_ms = _median_ms(cf_fn, args, cf_iters, samples=5, mutate_arg0=mut)
        metrics[name] = {
            "cpython_ms": round(py_ms, 5),
            "pyblitz_ms": round(cf_ms, 5),
            "speedup": round(py_ms / cf_ms, 2) if cf_ms > 0 else 0.0,
        }

    # Direct C METH_O scalar dispatch latency (cf.native_callable(7) vs int_cubic(7))
    native_cubic = cf_cubic.native_callable or cf_cubic
    py_cubic_ms = _median_direct_1arg_ms(int_cubic, 7, iters=200_000, samples=3)
    cf_cubic_ms = _median_direct_1arg_ms(native_cubic, 7, iters=200_000, samples=5)
    metrics["int_cubic_direct_ns"] = {
        "cpython_ms": round(py_cubic_ms, 7),
        "pyblitz_ms": round(cf_cubic_ms, 7),
        "cpython_ns": round(py_cubic_ms * 1_000_000.0, 2),
        "pyblitz_ns": round(cf_cubic_ms * 1_000_000.0, 2),
        "speedup": round(py_cubic_ms / cf_cubic_ms, 2) if cf_cubic_ms > 0 else 0.0,
    }

    # Multi-thread concurrent throughput check (4 Python threads calling ZC dot_product concurrently)
    def mt_dot() -> float:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(cf_dot, arr_a, arr_b) for _ in range(16)]
            return sum(f.result() for f in futs)

    mt_ms = _median_ms(mt_dot, (), iters=5, samples=3)
    metrics["mt_4threads_16x_dot_zc"] = {
        "cpython_ms": round(metrics["dot_product_zc_100k"]["cpython_ms"] * 16.0, 5),
        "pyblitz_ms": round(mt_ms, 5),
        "speedup": round((metrics["dot_product_zc_100k"]["cpython_ms"] * 16.0) / mt_ms, 2) if mt_ms > 0 else 0.0,
    }
    return metrics


def _compute_summary(
    benchmarks: dict[str, dict[str, float]],
    soundness_counts: dict[str, int],
    unit_tests_passed: int | None,
) -> dict[str, Any]:
    boxed_entries: list[tuple[str, float]] = []
    zc_entries: list[tuple[str, float]] = []
    for name, m in benchmarks.items():
        sp = float(m.get("speedup", 0.0))
        if sp <= 0.0:
            continue
        if name.endswith("_direct_ns"):
            continue
        if "_zc" in name:
            zc_entries.append((name, sp))
        else:
            boxed_entries.append((name, sp))

    peak_boxed_name, peak_boxed_sp = max(boxed_entries, key=lambda kv: kv[1]) if boxed_entries else ("", 0.0)
    peak_zc_name, peak_zc_sp = max(zc_entries, key=lambda kv: kv[1]) if zc_entries else ("", 0.0)

    cubic_m = benchmarks.get("int_cubic_direct_ns", {})
    if "pyblitz_ns" in cubic_m:
        direct_ns = round(float(cubic_m["pyblitz_ns"]), 2)
    elif "pyblitz_ms" in cubic_m:
        direct_ns = round(float(cubic_m["pyblitz_ms"]) * 1_000_000.0, 2)
    else:
        direct_ns = None

    summary: dict[str, Any] = {
        "boxed_geomean_speedup": _geomean([sp for _, sp in boxed_entries]),
        "zerocopy_geomean_speedup": _geomean([sp for _, sp in zc_entries]),
        "peak_boxed_speedup": round(peak_boxed_sp, 2),
        "peak_boxed_benchmark": peak_boxed_name,
        "peak_zerocopy_speedup": round(peak_zc_sp, 2),
        "peak_zerocopy_benchmark": peak_zc_name,
        "direct_scalar_dispatch_ns": direct_ns,
        "unit_tests_passed": unit_tests_passed,
        "soundness_kernels_passed": soundness_counts["soundness_kernels_passed"],
        "soundness_kernels_total": soundness_counts["soundness_kernels_total"],
        "soundness_traps_passed": soundness_counts["soundness_traps_passed"],
        "soundness_traps_total": soundness_counts["soundness_traps_total"],
        "benchmarks_total": len(benchmarks),
    }
    return summary


def _fmt_ms_col(ms: float) -> str:
    return f"{ms:.4f}" if ms >= 0.001 else f"{ms:.6f}"


def _render_markdown_summary(
    *,
    overall_ok: bool,
    stage1_status: str,
    stage2_status: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    regressions: list[str],
    max_regression_pct: float,
) -> str:
    status_badge = "PASS" if overall_ok else "FAIL"
    lines: list[str] = [
        f"## pyblitz Regression Gate: **{status_badge}**",
        "",
        f"- **Platform:** `{platform.system()}-{platform.machine()}` | **Python:** `{sys.version.split()[0]}` | **CPUs:** `{os.cpu_count()}`",
        f"- **Stage 1 (Unit Tests):** {stage1_status}",
        f"- **Stage 2 (PyPerf Soundness):** {stage2_status}",
        f"- **Stage 3 (Speed Gate, threshold `+{max_regression_pct:.0f}%`):** {len(rows)} benchmarks ({len(regressions)} regressions)",
        "",
        "### Topline Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Boxed Geomean Speedup | **{summary['boxed_geomean_speedup']}x** |",
        f"| Zero-Copy SIMD Geomean Speedup | **{summary['zerocopy_geomean_speedup']}x** |",
        f"| Peak Boxed Speedup (`{summary['peak_boxed_benchmark']}`) | **{summary['peak_boxed_speedup']}x** |",
        f"| Peak Zero-Copy Speedup (`{summary['peak_zerocopy_benchmark']}`) | **{summary['peak_zerocopy_speedup']}x** |",
    ]
    if summary.get("direct_scalar_dispatch_ns") is not None:
        lines.append(f"| Direct C `METH_O` Scalar Dispatch (`int_cubic`) | **{summary['direct_scalar_dispatch_ns']:.1f} ns** |")
    lines.append(
        f"| Soundness & Traps | **{summary['soundness_kernels_passed']}/{summary['soundness_kernels_total']}** kernels, "
        f"**{summary['soundness_traps_passed']}/{summary['soundness_traps_total']}** traps |"
    )
    if summary.get("unit_tests_passed") is not None:
        lines.append(f"| Unit Tests Passed | **{summary['unit_tests_passed']}** |")

    lines.extend(
        [
            "",
            "### Benchmark Scorecard",
            "",
            "| Benchmark | Base ms | Curr ms | Delta % | Speedup vs CPython | Status |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for r in rows:
        base_s = _fmt_ms_col(r["base_ms"]) if r["base_ms"] is not None else "(new)"
        curr_s = _fmt_ms_col(r["curr_ms"])
        delta_s = f"{r['delta_pct']:+.1f}%" if r["delta_pct"] is not None else "—"
        sp_s = f"{r['speedup']:.1f}x"
        lines.append(f"| `{r['name']}` | {base_s} | {curr_s} | {delta_s} | {sp_s} | {r['status']} |")

    if regressions:
        lines.extend(["", "### Regressions Detected", ""])
        for reg in regressions:
            lines.append(f"- {reg}")

    lines.append("")
    return "\n".join(lines)


def run_regression_gate(
    max_regression_pct: float = 25.0,
    update_baseline: bool = False,
    rebuild: bool = False,
    skip_tests: bool = False,
    json_out: str | Path | None = None,
    markdown_summary: str | Path | None = None,
) -> int:
    cache_dir = REPO_ROOT / ".pyblitz_cache"
    print("=" * 100)
    print(
        f"  PYBLITZ IMPROVEMENT REGRESSION GATE  "
        f"(Python {sys.version.split()[0]}, {platform.system()}-{platform.machine()})"
    )
    print("=" * 100)

    overall_ok = True
    unit_tests_passed: int | None = None

    # Stage 1: Full test suite
    if not skip_tests:
        print("\n[STAGE 1/3] FULL UNIT, SAFETY, TRAP & CONCURRENCY TEST SUITE")
        t_ok, t_msg, unit_tests_passed = _stage1_unit_tests()
        stage1_status = f"{'PASS' if t_ok else 'FAIL'}: {t_msg}"
        print(f"  -> {stage1_status}")
        if not t_ok:
            overall_ok = False
    else:
        stage1_status = "SKIPPED (--skip-tests)"
        print(f"\n[STAGE 1/3] {stage1_status}")

    # Stage 2: 14-kernel PyPerformance soundness & trap gate
    print("\n[STAGE 2/3] 14-KERNEL PYPERFORMANCE SOUNDNESS & TRAP GATE")
    s_ok, s_msg, soundness_counts = _stage2_pyperf_soundness(cache_dir, rebuild=rebuild)
    stage2_status = f"{'PASS' if s_ok else 'FAIL'}: {s_msg}"
    print(f"  -> {stage2_status}")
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
    rows: list[dict[str, Any]] = []
    base_metrics = (baseline_data or {}).get("benchmarks", {})

    for name, cur in current.items():
        c_ms = cur["pyblitz_ms"]
        sp = cur["speedup"]
        b = base_metrics.get(name)
        if b and b.get("pyblitz_ms", 0) > 0:
            b_ms = float(b["pyblitz_ms"])
            # Guard ultra-fast sub-10us kernels with a 0.010ms absolute noise floor
            noise_floor_ms = 0.010
            delta_pct = ((c_ms - b_ms) / max(b_ms, noise_floor_ms)) * 100.0
            regressed = (c_ms - b_ms) > noise_floor_ms and delta_pct > max_regression_pct
            status = "REGRESS" if regressed else ("FASTER" if delta_pct < -10.0 else "OK")
            if regressed:
                regressions.append(f"{name} (+{delta_pct:.1f}%: {b_ms:.4f}ms -> {c_ms:.4f}ms)")
            base_s = f"{_fmt_ms_col(b_ms):>10}"
            delta_s = f"{delta_pct:+8.1f}%"
            rows.append(
                {
                    "name": name,
                    "base_ms": b_ms,
                    "curr_ms": c_ms,
                    "delta_pct": round(delta_pct, 2),
                    "speedup": sp,
                    "status": status,
                }
            )
        else:
            base_s = "     (new)"
            delta_s = "       —"
            status = "NEW"
            rows.append(
                {
                    "name": name,
                    "base_ms": None,
                    "curr_ms": c_ms,
                    "delta_pct": None,
                    "speedup": sp,
                    "status": status,
                }
            )
        print(f"{name:<30} {base_s} {_fmt_ms_col(c_ms):>10} {delta_s:>9} {sp:10.1f}x {status:>10}")

    if regressions and not update_baseline:
        overall_ok = False
        print("\n  REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"    - {r}")

    summary = _compute_summary(current, soundness_counts, unit_tests_passed)

    print("-" * 100)
    print("  TOPLINE SUMMARY:")
    print(
        f"    Boxed geomean: {summary['boxed_geomean_speedup']}x  |  "
        f"Zero-copy geomean: {summary['zerocopy_geomean_speedup']}x  |  "
        f"Peak boxed: {summary['peak_boxed_speedup']}x ({summary['peak_boxed_benchmark']})"
    )
    direct_str = (
        f"{summary['direct_scalar_dispatch_ns']:.1f}ns"
        if summary.get("direct_scalar_dispatch_ns") is not None
        else "n/a"
    )
    unit_str = (
        str(summary["unit_tests_passed"])
        if summary.get("unit_tests_passed") is not None
        else "skipped"
    )
    print(
        f"    Peak zero-copy: {summary['peak_zerocopy_speedup']}x ({summary['peak_zerocopy_benchmark']})  |  "
        f"Direct C scalar: {direct_str}  |  "
        f"Soundness: {summary['soundness_kernels_passed']}/{summary['soundness_kernels_total']} kernels, "
        f"{summary['soundness_traps_passed']}/{summary['soundness_traps_total']} traps  |  "
        f"Unit tests: {unit_str}"
    )

    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "python_version": sys.version.split()[0],
        "platform": f"{platform.system()}-{platform.machine()}",
        "cpu_count": os.cpu_count(),
        "summary": summary,
        "benchmarks": current,
    }

    if update_baseline or not BASELINE_GATE_PATH.exists():
        BASELINE_GATE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\n  Saved baseline gate snapshot to {BASELINE_GATE_PATH}")

    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        report_payload = dict(payload)
        report_payload["passed"] = overall_ok
        report_payload["stage1_status"] = stage1_status
        report_payload["stage2_status"] = stage2_status
        report_payload["rows"] = rows
        report_payload["regressions"] = regressions
        out_p.write_text(json.dumps(report_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  Wrote JSON report to {out_p}")

    if markdown_summary:
        md_p = Path(markdown_summary)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_text = _render_markdown_summary(
            overall_ok=overall_ok,
            stage1_status=stage1_status,
            stage2_status=stage2_status,
            rows=rows,
            summary=summary,
            regressions=regressions,
            max_regression_pct=max_regression_pct,
        )
        md_p.write_text(md_text, encoding="utf-8")
        print(f"  Wrote Markdown summary to {md_p}")

    print("\n" + "=" * 100)
    print(f"  PYBLITZ CHECK RESULT: {'PASS' if overall_ok else 'FAIL'}")
    print("=" * 100)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run pyblitz improvement regression gate")
    ap.add_argument("--max-regression-pct", type=float, default=25.0)
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--json-out", default=None, help="Write full JSON report to this path")
    ap.add_argument("--markdown-summary", default=None, help="Write Markdown scorecard summary to this path")
    a = ap.parse_args()
    raise SystemExit(
        run_regression_gate(
            max_regression_pct=a.max_regression_pct,
            update_baseline=a.update_baseline,
            rebuild=a.rebuild,
            skip_tests=a.skip_tests,
            json_out=a.json_out,
            markdown_summary=a.markdown_summary,
        )
    )
