"""Standard PyPerformance & scientific Python benchmark suite for pyblitz.

All 14 kernels are written in plain, untyped Python (zero Cython/Numba/typing
decorators). Running `python3 -m benchmarks.pyperf_suite` compiles every kernel,
verifies it against CPython (Tier 0) on both manual adversarial traps and
auto-generated fuzz cases, benchmarks Tier 0 vs Tier 1 vs Tier 2 vs Tier 3
(plus zero-copy `array('d')` / `PackedRecords` where applicable), and writes
structured JSON results to `benchmarks/results_pyblitz.json`.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

from pyblitz import PackedRecords, SpeculativeCompiler
from pyblitz.verifier import TestCase, generate_auto_fuzz_cases, verify_compiled_function
from pyblitz.workloads import TrackedDict, WeirdFloat, WeirdInt


# ---------------------------------------------------------------------------
# 14 Plain Untyped Python Kernels (PyPerformance & Scientific Compute)
# ---------------------------------------------------------------------------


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


def spectral_norm_eval_A(i, j):
    ij = i + j
    return 1.0 / (ij * (ij + 1.0) * 0.5 + i + 1.0)


def spectral_norm_AtAv_norm(u):
    n = len(u)
    v = []
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += spectral_norm_eval_A(i, j) * u[j]
        v.append(s)
    vBv = 0.0
    vv = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += spectral_norm_eval_A(j, i) * v[j]
        vBv += u[i] * s
        vv += s * s
    if vv == 0.0:
        return 0.0
    return math.sqrt(vBv / vv)


def mandelbrot_count(width, height, max_iter):
    count = 0
    for py in range(height):
        ci = (2.0 * py / height) - 1.0
        for px in range(width):
            cr = (3.0 * px / width) - 2.0
            zr, zi = 0.0, 0.0
            escaped = 0
            for k in range(max_iter):
                if zr * zr + zi * zi > 4.0:
                    escaped = 1
                    break
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            if escaped == 0:
                count += 1
    return count


def monte_carlo_pi_lcg(seed, steps):
    if steps <= 0:
        return 0.0
    state = seed
    inside = 0
    for i in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        x = state / 2147483648.0
        state = (1103515245 * state + 12345) % 2147483648
        y = state / 2147483648.0
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / steps


def float_bench(n):
    total = 0.0
    for i in range(n):
        t = i * 0.001
        x = math.sin(t)
        y = math.cos(t) * 3.0
        z = (x * x) / 2.0
        r = math.sqrt(x * x + y * y + z * z + 1.0)
        x, y, z = x / r, y / r, z / r
        total += math.fabs(x) + math.exp(-y * y * 0.1) + math.log(r + 1.0)
    return total


def chaos_logistic(x0, r, steps):
    x = x0
    acc = 0.0
    for i in range(steps):
        x = r * x * (1.0 - x)
        acc += abs(x)
    return acc


def dot_product(a, b):
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def particle_kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx = p["vx"]
        vy = p["vy"]
        vz = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total


def particle_pairwise_repulsion(particles):
    total = 0.0
    for a in particles:
        ax = a["x"]
        ay = a["y"]
        am = a["mass"]
        for b in particles:
            dx = ax - b["x"]
            dy = ay - b["y"]
            dist2 = dx * dx + dy * dy + 0.01
            total += (am * b["mass"]) / dist2
    return total


def ascii_wordcount(text):
    words = 0
    in_word = 0
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words


def saxpy_list(a, b, alpha):
    out = []
    scale = float(alpha)
    n = len(a)
    for i in range(n):
        out.append(scale * a[i] + b[i])
    return out


def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total


def log_sum_exp(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = xs[-1]
    for i in range(n - 2, -1, -1):
        v = xs[i]
        if v > m:
            m = v
    s = 0.0
    for i in range(n):
        s += math.exp(xs[i] - m)
    return m + math.log(s)


# ---------------------------------------------------------------------------
# Benchmark Registry & Adversarial Trap Definitions
# ---------------------------------------------------------------------------


@dataclass
class PyPerfKernelSpec:
    name: str
    category: str
    description: str
    fn: Callable[..., Any]
    helpers: dict[str, Callable[..., Any]]
    bench_args: tuple[Any, ...]
    bench_iters: int
    test_cases: list[TestCase]
    zerocopy_args: tuple[Any, ...] | None = None


def build_pyperf_suite() -> list[PyPerfKernelSpec]:
    rng = random.Random(2026)

    # Datasets sized for crisp timing (~5-50 ms in CPython per call)
    nbody_n = 350
    nb_xs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_ys = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_zs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
    nb_ms = [rng.uniform(0.5, 2.0) for _ in range(nbody_n)]

    spec_n = 200
    spec_u = [1.0 + 0.01 * (i % 7) for i in range(spec_n)]

    vec_n = 100_000
    vec_a = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]
    vec_b = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]

    lse_xs = [rng.uniform(-5.0, 5.0) for _ in range(vec_n)]

    p_ke_n = 50_000
    particles_ke = [
        {
            "vx": rng.uniform(-5.0, 5.0),
            "vy": rng.uniform(-5.0, 5.0),
            "vz": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 3.0),
        }
        for _ in range(p_ke_n)
    ]

    p_pair_n = 300
    particles_pair = [
        {
            "x": rng.uniform(-5.0, 5.0),
            "y": rng.uniform(-5.0, 5.0),
            "mass": rng.uniform(0.5, 2.5),
        }
        for _ in range(p_pair_n)
    ]

    ascii_text = "alpha beta gamma delta epsilon\nzeta eta theta\tiota kappa " * 4000

    return [
        PyPerfKernelSpec(
            name="nbody_energy",
            category="PyPerformance",
            description="O(N^2) N-body gravitational potential energy with inlined inv_dist helper",
            fn=nbody_energy,
            helpers={"inv_dist": inv_dist},
            bench_args=(nb_xs, nb_ys, nb_zs, nb_ms),
            zerocopy_args=(array("d", nb_xs), array("d", nb_ys), array("d", nb_zs), array("d", nb_ms)),
            bench_iters=5,
            test_cases=[
                TestCase("normal_4_bodies", "normal", ([0.0, 1.0, -1.0, 2.0], [0.0, 1.5, 0.5, -1.0], [0.0, 0.5, -0.5, 1.0], [1.0, 2.0, 1.5, 0.5]), float_rtol=1e-7),
                TestCase("edge_single_body", "edge", ([1.0], [2.0], [3.0], [4.0])),
                TestCase("numeric_nan_trap", "numeric_trap", ([0.0, float("nan")], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
                TestCase("type_mixed_element", "type_trap", ([0.0, "bad"], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
                TestCase("subclass_weird_float", "subclass_trap", ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [WeirdFloat(1.0), 2.0])),
            ],
        ),
        PyPerfKernelSpec(
            name="spectral_norm_eval_A",
            category="PyPerformance",
            description="PyPerformance spectral_norm matrix element A(i, j)",
            fn=spectral_norm_eval_A,
            helpers={},
            bench_args=(120, 340),
            bench_iters=50_000,
            test_cases=[
                TestCase("normal_ints", "normal", (10, 25)),
                TestCase("edge_zero", "edge", (0, 0)),
                TestCase("numeric_divzero_trap", "numeric_trap", (-1, 0)),
                TestCase("numeric_nan_trap", "numeric_trap", (float("nan"), 1.0)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(2), 3)),
                TestCase("subclass_weird_float", "subclass_trap", (WeirdFloat(2.0), 3.0)),
                TestCase("type_str_trap", "type_trap", ("bad", 1)),
            ],
        ),
        PyPerfKernelSpec(
            name="spectral_norm_AtAv_norm",
            category="PyPerformance",
            description="PyPerformance spectral_norm A^T * A * v norm with inlined eval_A helper",
            fn=spectral_norm_AtAv_norm,
            helpers={"spectral_norm_eval_A": spectral_norm_eval_A},
            bench_args=(spec_u,),
            zerocopy_args=(array("d", spec_u),),
            bench_iters=5,
            test_cases=[
                TestCase("normal_vec8", "normal", ([1.0, 0.5, 1.5, 2.0, 0.25, 1.0, 0.75, 1.25],), float_rtol=1e-7),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("edge_single", "edge", ([1.0],)),
                TestCase("numeric_nan_trap", "numeric_trap", ([1.0, float("nan")],)),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(1.0), 2.0],)),
                TestCase("type_mixed_trap", "type_trap", ([1.0, "trap"],)),
            ],
        ),
        PyPerfKernelSpec(
            name="mandelbrot_count",
            category="PyPerformance",
            description="Mandelbrot set escape-time count with tuple-unpacking complex iteration",
            fn=mandelbrot_count,
            helpers={},
            bench_args=(80, 80, 50),
            bench_iters=5,
            test_cases=[
                TestCase("normal_grid", "normal", (12, 12, 30)),
                TestCase("edge_zero_height", "edge", (10, 0, 10)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(4), 4, 10)),
                TestCase("type_float_trap", "type_trap", (4.5, 4, 10)),
            ],
        ),
        PyPerfKernelSpec(
            name="monte_carlo_pi_lcg",
            category="Scientific / Numeric",
            description="Monte Carlo Pi estimation using LCG integer recurrence (overflow-guarded)",
            fn=monte_carlo_pi_lcg,
            helpers={},
            bench_args=(42, 100_000),
            bench_iters=5,
            test_cases=[
                TestCase("normal_1000", "normal", (42, 1000), float_rtol=1e-7),
                TestCase("edge_zero", "edge", (42, 0)),
                TestCase("edge_neg_seed", "edge", (-17, 200), float_rtol=1e-7),
                TestCase("overflow_huge_seed", "overflow_trap", (2**50, 20), float_rtol=1e-7),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(42), 10)),
                TestCase("type_str_trap", "type_trap", ("bad", 10)),
            ],
        ),
        PyPerfKernelSpec(
            name="float_bench",
            category="PyPerformance",
            description="PyPerformance bm_float-style sin/cos/sqrt/fabs/exp/log normalization loop",
            fn=float_bench,
            helpers={},
            bench_args=(50_000,),
            bench_iters=5,
            test_cases=[
                TestCase("normal_500", "normal", (500,), float_rtol=1e-7),
                TestCase("edge_zero", "edge", (0,)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(5),)),
                TestCase("type_float_trap", "type_trap", (5.5,)),
            ],
        ),
        PyPerfKernelSpec(
            name="chaos_logistic",
            category="PyPerformance",
            description="Chaotic logistic map recurrence with loop-carried state and abs()",
            fn=chaos_logistic,
            helpers={},
            bench_args=(0.37, 3.99, 200_000),
            bench_iters=5,
            test_cases=[
                TestCase("normal_500", "normal", (0.37, 3.9, 500), float_rtol=1e-7),
                TestCase("edge_zero_steps", "edge", (0.5, 3.9, 0)),
                TestCase("numeric_nan_trap", "numeric_trap", (float("nan"), 3.9, 10)),
                TestCase("numeric_diverge_inf", "numeric_trap", (1.5, 10.0, 200)),
                TestCase("subclass_weird_float", "subclass_trap", (WeirdFloat(0.5), 3.9, 5)),
                TestCase("type_str_trap", "type_trap", ("bad", 3.9, 5)),
            ],
        ),
        PyPerfKernelSpec(
            name="dot_product",
            category="Scientific / Numeric",
            description="Vector dot product over float lists / zero-copy array('d')",
            fn=dot_product,
            helpers={},
            bench_args=(vec_a, vec_b),
            zerocopy_args=(array("d", vec_a), array("d", vec_b)),
            bench_iters=15,
            test_cases=[
                TestCase("normal_floats", "normal", ([1.5, -2.0, 3.25], [4.0, 0.5, -2.0])),
                TestCase("normal_ints_as_floats", "normal", ([1, 2, 3], [4, 5, 6])),
                TestCase("edge_empty", "edge", ([], [])),
                TestCase("numeric_nan_trap", "numeric_trap", ([1.0, float("nan")], [2.0, 3.0])),
                TestCase("type_mixed_str", "type_trap", ([1.0, 2.0], [3.0, "trap"])),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(2.0), 3.0], [4.0, 5.0])),
            ],
        ),
        PyPerfKernelSpec(
            name="particle_kinetic_energy",
            category="Dict-as-Struct",
            description="O(N) dict-record kinetic energy / zero-copy PackedRecords SoA",
            fn=particle_kinetic_energy,
            helpers={},
            bench_args=(particles_ke,),
            zerocopy_args=(PackedRecords.from_dicts(particles_ke),),
            bench_iters=15,
            test_cases=[
                TestCase("normal_dicts", "normal", ([{"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0}, {"vx": -1.5, "vy": 0.5, "vz": 0.0, "mass": 4.0}],)),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("numeric_nan_field", "numeric_trap", ([{"vx": float("nan"), "vy": 1.0, "vz": 1.0, "mass": 1.0}],)),
                TestCase("type_missing_key", "type_trap", ([{"vx": 1.0, "vy": 2.0}],)),
                TestCase("subclass_tracked_dict", "subclass_trap", ([TrackedDict(vx=1.0, vy=2.0, vz=3.0, mass=2.0)],)),
            ],
        ),
        PyPerfKernelSpec(
            name="particle_pairwise_repulsion",
            category="Dict-as-Struct",
            description="O(N^2) pairwise dict-record repulsion / zero-copy PackedRecords SoA",
            fn=particle_pairwise_repulsion,
            helpers={},
            bench_args=(particles_pair,),
            zerocopy_args=(PackedRecords.from_dicts(particles_pair),),
            bench_iters=5,
            test_cases=[
                TestCase("normal_3_particles", "normal", ([{"x": 0.0, "y": 0.0, "mass": 1.0}, {"x": 1.0, "y": 2.0, "mass": 2.0}, {"x": -1.0, "y": 0.5, "mass": 1.5}],)),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("numeric_nan_field", "numeric_trap", ([{"x": float("nan"), "y": 0.0, "mass": 1.0}],)),
                TestCase("type_missing_key", "type_trap", ([{"x": 0.0, "mass": 1.0}],)),
                TestCase("subclass_tracked_dict", "subclass_trap", ([TrackedDict(x=1.0, y=2.0, mass=3.0), TrackedDict(x=2.0, y=1.0, mass=1.0)],)),
            ],
        ),
        PyPerfKernelSpec(
            name="ascii_wordcount",
            category="Text / Sequence",
            description="ASCII whitespace word counter with Unicode fallback deopt",
            fn=ascii_wordcount,
            helpers={},
            bench_args=(ascii_text,),
            bench_iters=10,
            test_cases=[
                TestCase("normal_ascii", "normal", ("hello world\nfrom\tpyblitz  compiler",)),
                TestCase("edge_empty", "edge", ("",)),
                TestCase("edge_spaces_only", "edge", ("   \n\t  ",)),
                TestCase("type_unicode_trap", "type_trap", ("café 🚀 world\nnaïve résumé",)),
                TestCase("type_int_trap", "type_trap", (12345,)),
            ],
        ),
        PyPerfKernelSpec(
            name="saxpy_list",
            category="Scientific / Numeric",
            description="List-producing SAXPY (alpha * a[i] + b[i]) with float() cast & zero-copy",
            fn=saxpy_list,
            helpers={},
            bench_args=(vec_a, vec_b, 2.5),
            zerocopy_args=(array("d", vec_a), array("d", vec_b), 2.5),
            bench_iters=10,
            test_cases=[
                TestCase("normal_floats", "normal", ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], 2.5)),
                TestCase("edge_empty", "edge", ([], [], 2.0)),
                TestCase("numeric_nan_trap", "numeric_trap", ([1.0, float("nan")], [2.0, 3.0], 1.5)),
                TestCase("type_mixed_elem", "type_trap", ([1.0, "trap"], [2.0, 3.0], 1.5)),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(2.0), 3.0], [1.0, 2.0], 2.0)),
                TestCase("type_length_mismatch", "type_trap", ([1.0, 2.0], [3.0], 2.0)),
            ],
        ),
        PyPerfKernelSpec(
            name="sum_squares_range",
            category="Scientific / Numeric",
            description="Integer sum-of-squares range loop with bigint overflow trap",
            fn=sum_squares_range,
            helpers={},
            bench_args=(0, 200_000),
            bench_iters=10,
            test_cases=[
                TestCase("normal_small", "normal", (0, 100)),
                TestCase("normal_offset", "normal", (1000, 500)),
                TestCase("edge_empty", "edge", (5, 0)),
                TestCase("overflow_bigint_loop", "overflow_trap", (2**32, 10)),
                TestCase("overflow_huge_input", "overflow_trap", (2**80, 5)),
                TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(0), 5)),
            ],
        ),
        PyPerfKernelSpec(
            name="log_sum_exp",
            category="Scientific / Numeric",
            description="Numerically-stable log-sum-exp using negative indexing xs[-1] & reverse 3-arg range",
            fn=log_sum_exp,
            helpers={},
            bench_args=(lse_xs,),
            zerocopy_args=(array("d", lse_xs),),
            bench_iters=10,
            test_cases=[
                TestCase("normal_floats", "normal", ([1.0, -2.5, 3.25, 0.5, 2.0],), float_rtol=1e-7),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("edge_single", "edge", ([3.5],)),
                TestCase("numeric_nan_trap", "numeric_trap", ([1.0, float("nan")],)),
                TestCase("numeric_inf_trap", "numeric_trap", ([1.0, float("inf")],)),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(2.0), 1.0],)),
                TestCase("type_mixed_trap", "type_trap", ([1.0, "trap"],)),
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# Benchmarking & JSON Report Runner
# ---------------------------------------------------------------------------


def _time_callable_ms(fn: Callable[..., Any], args: tuple[Any, ...], iters: int, rounds: int = 3) -> float:
    """Warm up and measure median per-call latency in milliseconds."""
    # Warmup
    fn(*args)
    samples: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        t1 = time.perf_counter()
        samples.append(((t1 - t0) * 1000.0) / max(1, iters))
    return round(statistics.median(samples), 6)


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0.0]
    if not pos:
        return None
    return round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 3)


def _get_clang_version() -> str:
    try:
        proc = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=False)
        first = (proc.stdout or "").strip().splitlines()
        return first[0] if first else "unknown"
    except Exception:
        return "unknown"


_LOOP_BOUND_PARAMS = {"n", "count", "steps", "width", "height", "max_iter", "iters", "k", "m"}


def safe_auto_fuzz_cases(facts: Any, plan: Any, seed: int = 2026) -> list[TestCase]:
    """Generate auto-fuzz cases while bounding loop-count parameters in overflow traps."""
    raw = generate_auto_fuzz_cases(facts, plan, seed=seed)
    safe: list[TestCase] = []
    for tc in raw:
        if tc.name == "fuzz_int_overflow":
            clamped = []
            for p, v in zip(facts.params, tc.args):
                if p in _LOOP_BOUND_PARAMS and isinstance(v, int) and abs(v) > 16:
                    clamped.append(6)
                else:
                    clamped.append(v)
            safe.append(
                TestCase(
                    name=tc.name,
                    category=tc.category,
                    args=tuple(clamped),
                    float_rtol=tc.float_rtol,
                    float_atol=tc.float_atol,
                )
            )
        else:
            safe.append(tc)
    return safe


def run_pyperf_suite(
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    rebuild: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    out_file = output_path or (root / "benchmarks" / "results_pyblitz.json")
    cdir = cache_dir or (root / ".pyblitz_cache" / "pyperf_suite")

    compiler = SpeculativeCompiler(provider="offline", cache_dir=cdir, rebuild=rebuild)
    specs = build_pyperf_suite()

    kernel_results: list[dict[str, Any]] = []
    total_manual = 0
    total_fuzz = 0
    traps_passed = 0
    traps_total = 0

    best_boxed_speedups: list[float] = []
    tier2_speedups: list[float] = []
    tier3_speedups: list[float] = []
    zerocopy_speedups: list[float] = []

    if not quiet:
        print("=" * 104)
        print(f"  PYBLITZ PYPERFORMANCE & SCIENTIFIC SUITE ({len(specs)} plain untyped Python kernels)")
        print("=" * 104)
        print(
            f"{'Kernel':28s} {'Tiers':11s} {'Verify':10s} {'T0 (ms)':>9s} {'T1 (ms)':>9s} "
            f"{'T2 (ms)':>9s} {'T3 (ms)':>9s} {'Best':>8s} {'ZC':>8s}"
        )
        print("-" * 104)

    for spec in specs:
        cf = compiler.compile_function(
            spec.fn,
            helper_functions=spec.helpers,
            test_cases=None,
        )

        fuzz_cases = safe_auto_fuzz_cases(cf.facts, cf.plan)
        all_cases = list(spec.test_cases) + list(fuzz_cases)
        report = verify_compiled_function(cf, all_cases)

        manual_n = len(spec.test_cases)
        fuzz_n = len(fuzz_cases)
        manual_res = report.cases[:manual_n]
        fuzz_res = report.cases[manual_n:]
        trap_res = [c for c in report.cases if "trap" in c.category]

        total_manual += manual_n
        total_fuzz += fuzz_n
        traps_total += len(trap_res)
        traps_passed += sum(1 for c in trap_res if c.passed)

        active = set(report.active_tiers)

        # Tier 0 (pure CPython)
        t0_ms = _time_callable_ms(spec.fn, spec.bench_args, spec.bench_iters)

        # Tier 1 (Conservative Native)
        t1_ms: float | None = None
        if 1 in active:
            cf.set_max_tier(1)
            t1_ms = _time_callable_ms(cf, spec.bench_args, spec.bench_iters)

        # Tier 2 (Gated Speculative)
        t2_ms: float | None = None
        if 2 in active:
            cf.set_max_tier(2)
            t2_ms = _time_callable_ms(cf, spec.bench_args, spec.bench_iters)

        # Tier 3 (Elided High-Confidence)
        t3_ms: float | None = None
        if 3 in active:
            cf.set_max_tier(3)
            t3_ms = _time_callable_ms(cf, spec.bench_args, spec.bench_iters)

        # Restore max tier and capture bench hit stats
        cf.set_max_tier(3)
        cf.reset_stats()
        cf(*spec.bench_args)
        bench_stats = cf.stats()

        # Zero-copy Tier 3 (PEP 3118 array('d') / PackedRecords)
        zc_ms: float | None = None
        zc_hits = 0
        if spec.zerocopy_args is not None and 3 in active:
            cf.set_max_tier(3)
            cf.reset_stats()
            zc_ms = _time_callable_ms(cf, spec.zerocopy_args, spec.bench_iters)
            zc_hits = cf.stats().get("zerocopy_hits", 0)

        s_t1 = round(t0_ms / t1_ms, 2) if (t1_ms and t1_ms > 0) else None
        s_t2 = round(t0_ms / t2_ms, 2) if (t2_ms and t2_ms > 0) else None
        s_t3 = round(t0_ms / t3_ms, 2) if (t3_ms and t3_ms > 0) else None
        s_zc = round(t0_ms / zc_ms, 2) if (zc_ms and zc_ms > 0) else None

        boxed_candidates = [x for x in (t1_ms, t2_ms, t3_ms) if x is not None and x > 0]
        best_boxed_ms = min(boxed_candidates) if boxed_candidates else t0_ms
        s_best_boxed = round(t0_ms / best_boxed_ms, 2) if best_boxed_ms > 0 else 1.0

        best_boxed_speedups.append(s_best_boxed)
        if s_t2 is not None:
            tier2_speedups.append(s_t2)
        if s_t3 is not None:
            tier3_speedups.append(s_t3)
        if s_zc is not None:
            zerocopy_speedups.append(s_zc)

        entry = {
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "compile_decision": cf.plan.compile_decision,
            "gate_policy": cf.plan.gate_policy.value,
            "static_confidence": cf.facts.static_confidence,
            "recommended_max_tier": cf.facts.recommended_max_tier,
            "active_tiers": report.active_tiers,
            "disabled_tiers": {str(k): v for k, v in report.disabled_tiers.items()},
            "compile_time_ms": round(cf.compile_time_ms, 2),
            "verification": {
                "all_passed": report.all_passed,
                "manual_cases_total": manual_n,
                "manual_cases_passed": sum(1 for c in manual_res if c.passed),
                "trap_cases_total": len(trap_res),
                "trap_cases_passed": sum(1 for c in trap_res if c.passed),
                "auto_fuzz_cases_total": fuzz_n,
                "auto_fuzz_cases_passed": sum(1 for c in fuzz_res if c.passed),
            },
            "timings_ms": {
                "tier0_cpython": t0_ms,
                "tier1_conservative": t1_ms,
                "tier2_gated": t2_ms,
                "tier3_elided": t3_ms,
                "tier3_zerocopy": zc_ms,
            },
            "speedups_vs_cpython": {
                "tier1": s_t1,
                "tier2": s_t2,
                "tier3": s_t3,
                "best_boxed": s_best_boxed,
                "zerocopy": s_zc,
            },
            "bench_iters": spec.bench_iters,
            "tier_hits_bench": {
                "tier3_hits": bench_stats.get("tier3_hits", 0),
                "tier2_hits": bench_stats.get("tier2_hits", 0),
                "tier1_hits": bench_stats.get("tier1_hits", 0),
                "tier0_hits": bench_stats.get("tier0_hits", 0),
                "parallel_hits": bench_stats.get("parallel_hits", 0),
                "zerocopy_hits": zc_hits,
            },
        }
        kernel_results.append(entry)

        if not quiet:
            tiers_str = ",".join(f"T{t}" for t in report.active_tiers)
            v_str = f"{'PASS' if report.all_passed else 'FAIL'}({len(all_cases)})"
            fmt_ms = lambda v: f"{v:9.4f}" if v is not None else f"{'-':>9s}"
            fmt_sx = lambda v: f"{v:7.1f}x" if v is not None else f"{'-':>8s}"
            print(
                f"{spec.name:28s} {tiers_str:11s} {v_str:10s} "
                f"{fmt_ms(t0_ms)} {fmt_ms(t1_ms)} {fmt_ms(t2_ms)} {fmt_ms(t3_ms)} "
                f"{fmt_sx(s_best_boxed)} {fmt_sx(s_zc)}"
            )

    payload: dict[str, Any] = {
        "metadata": {
            "suite": "pyblitz_pyperf_suite",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "compiler": _get_clang_version(),
            "kernel_count": len(kernel_results),
        },
        "summary": {
            "total_kernels": len(kernel_results),
            "all_verified_count": sum(1 for k in kernel_results if k["verification"]["all_passed"]),
            "total_manual_tests": total_manual,
            "total_auto_fuzz_tests": total_fuzz,
            "traps_passed": traps_passed,
            "traps_total": traps_total,
            "geomean_speedup_best_boxed": _geomean(best_boxed_speedups),
            "geomean_speedup_tier2": _geomean(tier2_speedups),
            "geomean_speedup_tier3": _geomean(tier3_speedups),
            "geomean_speedup_zerocopy": _geomean(zerocopy_speedups),
            "max_speedup_boxed": max(best_boxed_speedups) if best_boxed_speedups else None,
            "max_speedup_zerocopy": max(zerocopy_speedups) if zerocopy_speedups else None,
        },
        "kernels": kernel_results,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not quiet:
        print("-" * 104)
        s = payload["summary"]
        print(
            f"  Verified: {s['all_verified_count']}/{s['total_kernels']} kernels | "
            f"Traps: {s['traps_passed']}/{s['traps_total']} | "
            f"Geomean boxed: {s['geomean_speedup_best_boxed']}x | "
            f"Geomean zero-copy: {s['geomean_speedup_zerocopy']}x"
        )
        print(f"  Results written to: {out_file}")
        print("=" * 104)

    return payload


if __name__ == "__main__":
    run_pyperf_suite()
