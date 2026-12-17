#!/usr/bin/env python3
"""Interactive demo: see real blitzpy speedups on your own machine in ~3 seconds.

Run:
    python3 examples/demo_speedup.py

What this demo does:
  1. Times 7 plain, unmodified Python functions under standard CPython.
  2. Activates blitzpy with one line (`import blitzpy.auto`), which compiles
     and hot-swaps every eligible function in-place with zero code changes.
  3. Re-times the exact same functions, verifies numerical equivalence +
     adversarial trap safety (custom float subclass & NaN), and prints your
     machine's live speedup table.
"""

from __future__ import annotations

from array import array
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any, Callable

# Allow running directly from a repo checkout without pip install
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from blitzpy import PackedRecords  # noqa: E402


# ---------------------------------------------------------------------------
# Plain, unmodified Python functions (no decorators, no type annotations!)
# ---------------------------------------------------------------------------

def dot_product(a, b):
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def inv_dist(dx, dy, dz):
    return 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + 0.01)


def nbody_energy(xs, ys, zs, masses):
    total = 0.0
    n = len(xs)
    for i in range(n):
        xi = xs[i]
        yi = ys[i]
        zi = zs[i]
        mi = masses[i]
        for j in range(i + 1, n):
            dx = xi - xs[j]
            dy = yi - ys[j]
            dz = zi - zs[j]
            total += mi * masses[j] * inv_dist(dx, dy, dz)
    return total


def kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx = p["vx"]
        vy = p["vy"]
        vz = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total


def monte_carlo_pi(seed, steps):
    x = seed
    inside = 0
    for _ in range(steps):
        x = (1103515245 * x + 12345) % 2147483648
        fx = x / 2147483648.0
        x = (1103515245 * x + 12345) % 2147483648
        fy = x / 2147483648.0
        if fx * fx + fy * fy <= 1.0:
            inside += 1
    return 4.0 * inside / steps


def count_ascii_words(text):
    words = 0
    in_word = 0
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words


def scale_in_place(xs, factor):
    n = len(xs)
    for i in range(n):
        xs[i] = xs[i] * factor
    return n


# ---------------------------------------------------------------------------
# Timing & verification helpers
# ---------------------------------------------------------------------------

def _median_ms(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    iters: int,
    samples: int = 5,
    mutate_arg0: bool = False,
) -> tuple[float, Any]:
    if mutate_arg0:
        def _clone(x: Any) -> Any:
            return array("d", x) if isinstance(x, array) else list(x)

        out_sample = _clone(args[0])
        fn(out_sample, *args[1:])
        vals: list[float] = []
        for _ in range(samples):
            copies = [_clone(args[0]) for _ in range(iters)]
            t0 = time.perf_counter()
            for c in copies:
                fn(c, *args[1:])
            vals.append(((time.perf_counter() - t0) / iters) * 1000.0)
        return statistics.median(vals), out_sample[0] + out_sample[-1]

    out = fn(*args)  # warmup
    vals = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn(*args)
        vals.append(((time.perf_counter() - t0) / iters) * 1000.0)
    return statistics.median(vals), out


def _fmt_ms(ms: float) -> str:
    if ms < 0.01:
        return f"{ms * 1000.0:7.2f} µs"
    return f"{ms:7.3f} ms"


def _describe_path(stat: dict[str, int]) -> str:
    if stat.get("parallel_hits", 0) > 0:
        return "T3 8-Core SIMD"
    if stat.get("tier3_hits", 0) > 0:
        return "T3 Zero-Copy SIMD" if stat.get("zerocopy_hits", 0) > 0 else "T3 Boxed SIMD"
    if stat.get("tier2_hits", 0) > 0:
        return "T2 Gated Speculative"
    if stat.get("tier1_hits", 0) > 0:
        return "T1 Atomic Zero-Copy" if stat.get("zerocopy_hits", 0) > 0 else "T1 Atomic In-Place"
    return "T0 CPython"


class _WeirdFloat(float):
    def __mul__(self, other: Any) -> float:
        return float(self) * float(other) + 100.0

    def __rmul__(self, other: Any) -> float:
        return float(other) * float(self) + 100.0


def main() -> int:
    rng = random.Random(2026)

    # Prepare datasets
    vec_a = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    vec_b = [rng.uniform(-10.0, 10.0) for _ in range(100_000)]
    arr_a = array("d", vec_a)
    arr_b = array("d", vec_b)

    nb350 = tuple([rng.uniform(-5.0, 5.0) for _ in range(350)] for _ in range(3)) + (
        [rng.uniform(0.5, 2.0) for _ in range(350)],
    )
    nb1000_zc = tuple(array("d", (col * 3)[:1000]) for col in nb350)

    particles_raw = [
        {
            "vx": rng.uniform(-5.0, 5.0),
            "vy": rng.uniform(-5.0, 5.0),
            "vz": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 3.0),
        }
        for _ in range(50_000)
    ]
    particles_soa = PackedRecords.from_dicts(particles_raw)
    text = "alpha beta gamma\tdelta\nepsilon zeta eta theta\n" * 4000
    scale_arr = array("d", (rng.uniform(-5.0, 5.0) for _ in range(10_000)))

    benchmarks: list[tuple[str, str, tuple[Any, ...], int, int, bool]] = [
        ("dot_product (list[float], 100k)", "dot_product", (vec_a, vec_b), 3, 25, False),
        ("dot_product (array('d'), 100k)", "dot_product", (arr_a, arr_b), 3, 60, False),
        ("nbody_energy (list[float], N=350)", "nbody_energy", nb350, 2, 20, False),
        ("nbody_energy (array('d'), N=1000)", "nbody_energy", nb1000_zc, 1, 10, False),
        ("kinetic_energy (PackedRecords, 50k)", "kinetic_energy", (particles_soa,), 2, 60, False),
        ("monte_carlo_pi (100k steps)", "monte_carlo_pi", (42, 100_000), 2, 15, False),
        ("count_ascii_words (188 KB text)", "count_ascii_words", (text,), 2, 20, False),
        ("scale_in_place (array('d'), 10k)", "scale_in_place", (scale_arr, 2.5), 3, 40, True),
    ]

    print("=" * 98)
    print(
        f"  BLITZPY LIVE SPEEDUP DEMO  "
        f"(Python {sys.version.split()[0]} · {platform.system()}-{platform.machine()} · {os.cpu_count()} CPU cores)"
    )
    print("=" * 98)

    # 1. Measure unmodified CPython baseline
    py_orig_fns = {fn_name: globals()[fn_name] for _, fn_name, *_ in benchmarks}
    py_results: dict[str, tuple[float, Any]] = {}
    for label, fn_name, args, py_iters, _bp_iters, mut in benchmarks:
        py_results[label] = _median_ms(py_orig_fns[fn_name], args, iters=py_iters, samples=3, mutate_arg0=mut)

    # 2. Activate blitzpy in ONE line (auto-compiles & hot-swaps eligible functions!)
    t_enable0 = time.perf_counter()
    import blitzpy  # noqa: E402
    import blitzpy.auto  # noqa: F401, E402
    blitzpy.accelerate()
    enable_ms = (time.perf_counter() - t_enable0) * 1000.0

    # 3. Re-time the exact same functions (now native C / SIMD / 8-core!)
    print(f"\n  Activated `import blitzpy.auto` in {enable_ms:.1f} ms (disk-cached on repeat runs!)\n")
    print(f"{'Workload':<36} {'CPython':>11} {'blitzpy':>11} {'Speedup':>10}  {'Path':<21} {'Match'}")
    print("-" * 98)

    speedups: list[float] = []
    total_py_ms = 0.0
    total_bp_ms = 0.0
    all_ok = True

    for label, fn_name, args, _py_iters, bp_iters, mut in benchmarks:
        py_ms, py_val = py_results[label]
        blitzpy.auto.reset_stats()
        bp_ms, bp_val = _median_ms(globals()[fn_name], args, iters=bp_iters, samples=5, mutate_arg0=mut)
        st = blitzpy.stats().get(f"__main__.{fn_name}", {})

        ok = math.isclose(float(py_val), float(bp_val), rel_tol=1e-6, abs_tol=1e-9)
        if not ok:
            all_ok = False
        sp = py_ms / bp_ms if bp_ms > 0 else 0.0
        speedups.append(sp)
        total_py_ms += py_ms
        total_bp_ms += bp_ms

        print(
            f"{label:<36} {_fmt_ms(py_ms):>11} {_fmt_ms(bp_ms):>11} {sp:9.1f}x  "
            f"{_describe_path(st):<21} {'PASS' if ok else 'FAIL'}"
        )

    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print("-" * 98)
    print(
        f"  Geometric mean speedup : {geomean:.1f}x   |   "
        f"Peak speedup: {max(speedups):.1f}x   |   "
        f"Total per-pass: {total_py_ms:.1f} ms -> {total_bp_ms:.2f} ms ({total_py_ms / total_bp_ms:.1f}x)"
    )

    # 4. Quick live soundness proof: adversarial subclass & NaN deopt transparently
    wf_py = py_orig_fns["dot_product"]([_WeirdFloat(2.0), 3.0], [4.0, 5.0])
    wf_bp = dot_product([_WeirdFloat(2.0), 3.0], [4.0, 5.0])
    nan_bp = dot_product([1.0, float("nan")], [2.0, 3.0])
    sound_ok = (wf_py == wf_bp) and math.isnan(nan_bp)
    print(
        f"  Adversarial trap check : WeirdFloat subclass ({wf_bp} == {wf_py}) + NaN deopt -> "
        f"{'PASS (0 silent bugs)' if sound_ok else 'FAIL'}"
    )
    print("=" * 98)
    return 0 if (all_ok and sound_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
