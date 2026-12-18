"""Real compiler baselines harness for pyblitz evaluation.

Compares unmodified Python kernels across real compiler & runtime baselines:
  - CPython 3.12 (reference oracle, same ABI as compiled extensions)
  - CPython 3.14 (system Python; also probes experimental PYTHON_JIT=1 availability)
  - pyblitz (unmodified Python: boxed lists/dicts AND zero-copy array('d')/PackedRecords)
  - Cython (unmodified .py via cythonize, PLUS separate manually typed Cython baseline)
  - mypyc (unmodified .py via mypyc, PLUS separate manually typed mypyc baseline)
  - Numba (@njit on unmodified functions, PLUS separate NumPy zero-copy @njit baseline)
  - PyPy (tracing JIT via subprocess if installed, otherwise honestly recorded unavailable)
  - Hand-written C (-O3 -ffast-math -mcpu=native) via pyblitz.c_ref_bench

Measures 4 paper-grade axes:
  1. Unmodified Compatibility Coverage
  2. Steady-State Speedup vs CPython (boxed & zero-copy)
  3. Cold Startup / Warmup Time (fresh subprocess to first result + one-time AOT build time)
  4. Adversarial Trap Soundness (bigint overflow, custom subclasses, mixed types, NaN/div0/sqrt<0)
"""

from __future__ import annotations

from array import array
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import warnings

from pyblitz.c_ref_bench import load_handwritten_c_ref
from pyblitz.compiler import SpeculativeCompiler
from pyblitz.packed import PackedRecords
from pyblitz.verifier import TestCase
from pyblitz.workloads import (
    TrackedDict,
    WeirdFloat,
    WeirdInt,
    WorkloadSpec,
    build_workloads,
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


# ---------------------------------------------------------------------------
# Extra numeric-trap & PyPerformance kernels
# ---------------------------------------------------------------------------


def safe_div_sqrt(xs):
    total = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total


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


# ---------------------------------------------------------------------------
# Unmodified Python kernel source (exact plain Python compiled by Cython/mypyc)
# ---------------------------------------------------------------------------

UNMODIFIED_KERNELS_SRC = r'''"""Exact unmodified Python kernels compiled by Cython and mypyc."""

import math


def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total


def int_cubic(x):
    return x * x * x + 3 * x * x + 2 * x + 1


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


def dynamic_eval_compute(expr, x):
    return eval(expr, {"__builtins__": {}}, {"x": x})


def impure_scale_in_place(xs, factor):
    for i in range(len(xs)):
        xs[i] = xs[i] * factor
    return len(xs)


def safe_div_sqrt(xs):
    total = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total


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
'''


# ---------------------------------------------------------------------------
# Manually typed Cython (.pyx) & mypyc (.py) variants (explicitly labeled
# requires_manual_rewrite=True, kept separate from unmodified comparisons!)
# ---------------------------------------------------------------------------

TYPED_CYTHON_SRC = '''# cython: language_level=3
"""Manually type-annotated Cython kernels (requires manual rewrite)."""

import cython
from libc.math cimport sqrt as c_sqrt, sin as c_sin, cos as c_cos, fabs as c_fabs, exp as c_exp, log as c_log


def sum_squares_range(long long start, long long count):
    cdef long long total = 0
    cdef long long i
    cdef long long end = start + count
    for i in range(start, end):
        total += i * i
    return total


def int_cubic(long long x):
    return x * x * x + 3 * x * x + 2 * x + 1


@cython.boundscheck(False)
@cython.wraparound(False)
def dot_product(const double[::1] a, const double[::1] b):
    cdef Py_ssize_t i, n = a.shape[0]
    cdef double total = 0.0
    for i in range(n):
        total += a[i] * b[i]
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def nbody_energy(
    const double[::1] xs,
    const double[::1] ys,
    const double[::1] zs,
    const double[::1] masses,
):
    cdef Py_ssize_t i, j, n = xs.shape[0]
    cdef double total = 0.0
    cdef double xi, yi, zi, mi, dx, dy, dz
    for i in range(n):
        xi = xs[i]
        yi = ys[i]
        zi = zs[i]
        mi = masses[i]
        for j in range(i + 1, n):
            dx = xi - xs[j]
            dy = yi - ys[j]
            dz = zi - zs[j]
            total += mi * masses[j] / c_sqrt(dx * dx + dy * dy + dz * dz + 0.01)
    return total


@cython.boundscheck(False)
@cython.wraparound(False)
def safe_div_sqrt(const double[::1] xs):
    cdef Py_ssize_t i, n = xs.shape[0]
    cdef double total = 0.0
    for i in range(n):
        total += 1.0 / c_sqrt(xs[i])
    return total


def dot_product_list(list a, list b):
    cdef Py_ssize_t i, n = len(a)
    cdef double total = 0.0
    for i in range(n):
        total += <double>a[i] * <double>b[i]
    return total


def nbody_energy_list(list xs, list ys, list zs, list masses):
    cdef Py_ssize_t i, j, n = len(xs)
    cdef double total = 0.0
    cdef double xi, yi, zi, mi, dx, dy, dz
    for i in range(n):
        xi = <double>xs[i]
        yi = <double>ys[i]
        zi = <double>zs[i]
        mi = <double>masses[i]
        for j in range(i + 1, n):
            dx = xi - <double>xs[j]
            dy = yi - <double>ys[j]
            dz = zi - <double>zs[j]
            total += mi * (<double>masses[j]) / c_sqrt(dx * dx + dy * dy + dz * dz + 0.01)
    return total


@cython.cdivision(True)
def mandelbrot_count(long long width, long long height, long long max_iter):
    cdef long long count = 0, py, px, k, escaped
    cdef double ci, cr, zr, zi, nz_r, nz_i
    for py in range(height):
        ci = (2.0 * py / height) - 1.0
        for px in range(width):
            cr = (3.0 * px / width) - 2.0
            zr = 0.0
            zi = 0.0
            escaped = 0
            for k in range(max_iter):
                if zr * zr + zi * zi > 4.0:
                    escaped = 1
                    break
                nz_r = zr * zr - zi * zi + cr
                nz_i = 2.0 * zr * zi + ci
                zr = nz_r
                zi = nz_i
            if escaped == 0:
                count += 1
    return count


def float_bench(long long n):
    cdef long long i
    cdef double total = 0.0, t, x, y, z, r
    for i in range(n):
        t = i * 0.001
        x = c_sin(t)
        y = c_cos(t) * 3.0
        z = (x * x) / 2.0
        r = c_sqrt(x * x + y * y + z * z + 1.0)
        x = x / r
        y = y / r
        z = z / r
        total += c_fabs(x) + c_exp(-y * y * 0.1) + c_log(r + 1.0)
    return total


def monte_carlo_pi_lcg(long long seed, long long steps):
    if steps <= 0:
        return 0.0
    cdef long long state = seed, inside = 0, i
    cdef double x, y
    for i in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        x = state / 2147483648.0
        state = (1103515245 * state + 12345) % 2147483648
        y = state / 2147483648.0
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / steps
'''


TYPED_MYPYC_SRC = r'''"""Manually PEP-484 type-annotated kernels compiled by mypyc (requires manual rewrite)."""

import math


def sum_squares_range(start: int, count: int) -> int:
    total: int = 0
    for i in range(start, start + count):
        total += i * i
    return total


def int_cubic(x: int) -> int:
    return x * x * x + 3 * x * x + 2 * x + 1


def dot_product(a: list[float], b: list[float]) -> float:
    total: float = 0.0
    n: int = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def inv_dist(dx: float, dy: float, dz: float) -> float:
    return 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + 0.01)


def nbody_energy(
    xs: list[float], ys: list[float], zs: list[float], masses: list[float]
) -> float:
    total: float = 0.0
    n: int = len(xs)
    for i in range(n):
        xi: float = xs[i]
        yi: float = ys[i]
        zi: float = zs[i]
        mi: float = masses[i]
        for j in range(i + 1, n):
            dx: float = xi - xs[j]
            dy: float = yi - ys[j]
            dz: float = zi - zs[j]
            total += mi * masses[j] * inv_dist(dx, dy, dz)
    return total


def particle_kinetic_energy(particles: list[dict[str, float]]) -> float:
    total: float = 0.0
    for p in particles:
        vx: float = p["vx"]
        vy: float = p["vy"]
        vz: float = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total


def particle_pairwise_repulsion(particles: list[dict[str, float]]) -> float:
    total: float = 0.0
    for a in particles:
        ax: float = a["x"]
        ay: float = a["y"]
        am: float = a["mass"]
        for b in particles:
            dx: float = ax - b["x"]
            dy: float = ay - b["y"]
            dist2: float = dx * dx + dy * dy + 0.01
            total += (am * b["mass"]) / dist2
    return total


def impure_scale_in_place(xs: list[float], factor: float) -> int:
    for i in range(len(xs)):
        xs[i] = xs[i] * factor
    return len(xs)


def safe_div_sqrt(xs: list[float]) -> float:
    total: float = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total


def mandelbrot_count(width: int, height: int, max_iter: int) -> int:
    count: int = 0
    for py in range(height):
        ci: float = (2.0 * py / height) - 1.0
        for px in range(width):
            cr: float = (3.0 * px / width) - 2.0
            zr: float = 0.0
            zi: float = 0.0
            escaped: int = 0
            for k in range(max_iter):
                if zr * zr + zi * zi > 4.0:
                    escaped = 1
                    break
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            if escaped == 0:
                count += 1
    return count


def float_bench(n: int) -> float:
    total: float = 0.0
    for i in range(n):
        t: float = i * 0.001
        x: float = math.sin(t)
        y: float = math.cos(t) * 3.0
        z: float = (x * x) / 2.0
        r: float = math.sqrt(x * x + y * y + z * z + 1.0)
        x, y, z = x / r, y / r, z / r
        total += math.fabs(x) + math.exp(-y * y * 0.1) + math.log(r + 1.0)
    return total


def monte_carlo_pi_lcg(seed: int, steps: int) -> float:
    if steps <= 0:
        return 0.0
    state: int = seed
    inside: int = 0
    for i in range(steps):
        state = (1103515245 * state + 12345) % 2147483648
        x: float = state / 2147483648.0
        state = (1103515245 * state + 12345) % 2147483648
        y: float = state / 2147483648.0
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / steps


def ascii_wordcount(text: str) -> int:
    words: int = 0
    in_word: int = 0
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words
'''


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _load_so_module(mod_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load extension module {mod_name} from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bench_stats(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    iters: int,
    samples: int = 5,
    warmup: int = 2,
    mutate_args: bool = False,
) -> dict[str, float]:
    """Measure per-call latency in milliseconds across multiple samples."""
    for _ in range(warmup):
        call_args = copy.deepcopy(args) if mutate_args else args
        fn(*call_args)

    per_call_samples: list[float] = []
    for _ in range(samples):
        if mutate_args:
            # Pre-allocate fresh mutable copies outside the timed region so we measure
            # the kernel itself rather than copy.deepcopy() overhead.
            call_copies = [copy.deepcopy(args) for _ in range(iters)]
            t0 = time.perf_counter()
            for call_args in call_copies:
                fn(*call_args)
            dt = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(*args)
            dt = time.perf_counter() - t0
        per_call_samples.append((dt / iters) * 1000.0)

    return {
        "median_ms": round(statistics.median(per_call_samples), 6),
        "mean_ms": round(statistics.mean(per_call_samples), 6),
        "min_ms": round(min(per_call_samples), 6),
        "stdev_ms": round(statistics.stdev(per_call_samples), 6) if len(per_call_samples) > 1 else 0.0,
        "samples": samples,
        "iters_per_sample": iters,
    }


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 3)


def _eval_safely(fn: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    try:
        return fn(*copy.deepcopy(args))
    except Exception as exc:
        return exc


def _eval_safely_with_state(fn: Callable[..., Any], args: tuple[Any, ...]) -> tuple[Any, tuple[Any, ...]]:
    call_args = copy.deepcopy(args)
    try:
        return fn(*call_args), call_args
    except Exception as exc:
        return exc, call_args


def _classify_outcome(
    expected: Any,
    actual: Any,
    rtol: float = 1e-7,
    atol: float = 1e-12,
) -> tuple[str, str]:
    """Classify a baseline's output against CPython reference into strict paper categories.

    Returns (outcome, detail) where outcome is one of:
      - 'pass'
      - 'silent_wrong_result'
      - 'wrong_exception'
    """
    if isinstance(expected, Exception) and isinstance(actual, Exception):
        if type(expected) is type(actual):
            return "pass", f"matched exception {type(actual).__name__}"
        return (
            "wrong_exception",
            f"expected {type(expected).__name__}, got {type(actual).__name__}: {str(actual).splitlines()[0][:100]}",
        )
    if isinstance(expected, Exception) and not isinstance(actual, Exception):
        return (
            "silent_wrong_result",
            f"expected {type(expected).__name__}, silently returned {actual!r}",
        )
    if not isinstance(expected, Exception) and isinstance(actual, Exception):
        return (
            "wrong_exception",
            f"expected {repr(expected)[:40]}, raised {type(actual).__name__}: {str(actual).splitlines()[0][:100]}",
        )

    # Both returned values
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return "silent_wrong_result", f"list length {len(actual)} != {len(expected)}"
        for e, a in zip(expected, actual):
            sub_out, sub_det = _classify_outcome(e, a, rtol=rtol, atol=atol)
            if sub_out != "pass":
                return sub_out, sub_det
        return "pass", "matched list"

    if isinstance(expected, float) or isinstance(actual, float):
        try:
            ef = float(expected)
            af = float(actual)
        except Exception:
            return "silent_wrong_result", f"expected {expected!r}, got {actual!r}"
        if math.isnan(ef) and math.isnan(af):
            return "pass", "matched NaN"
        if math.isinf(ef) and math.isinf(af) and (ef > 0) == (af > 0):
            return "pass", "matched Inf"
        if math.isclose(ef, af, rel_tol=rtol, abs_tol=atol):
            return "pass", "matched float"
        return "silent_wrong_result", f"expected {ef!r}, got {af!r}"

    if expected == actual and type(expected) is type(actual):
        return "pass", "exact match"
    # Accept numpy scalar matching Python int/float if exact numeric value matches
    if type(expected) is int and hasattr(actual, "item") and actual.item() == expected:
        return "pass", "exact int match"
    return "silent_wrong_result", f"expected {repr(expected)[:45]}, got {repr(actual)[:45]}"


# ---------------------------------------------------------------------------
# Environment & interpreter discovery
# ---------------------------------------------------------------------------


def discover_environment() -> dict[str, Any]:
    """Probe CPU, OS, Python versions, PyPy, CPython 3.14 JIT, Cython, mypyc, Numba."""
    cpu = platform.processor() or platform.machine()
    cores = os.cpu_count() or 1
    ram_gb: float | None = None
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            ram_gb = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass

    versions: dict[str, str | None] = {
        "python_current": platform.python_version(),
    }
    try:
        import cython  # type: ignore
        versions["cython"] = cython.__version__
    except Exception:
        versions["cython"] = None
    try:
        import mypy.version  # type: ignore
        versions["mypy_mypyc"] = mypy.version.__version__
    except Exception:
        versions["mypy_mypyc"] = None
    try:
        import numba  # type: ignore
        versions["numba"] = numba.__version__
    except Exception:
        versions["numba"] = None
    try:
        import numpy  # type: ignore
        versions["numpy"] = numpy.__version__
    except Exception:
        versions["numpy"] = None

    # Locate CPython 3.14 (Homebrew or PATH) and probe PYTHON_JIT=1
    py314_path: str | None = None
    for cand in ("/opt/homebrew/bin/python3.14", "/opt/homebrew/bin/python3", shutil.which("python3.14")):
        if cand and Path(cand).exists():
            try:
                out = subprocess.check_output(
                    [cand, "-c", "import sys; print(sys.version_info[:2])"],
                    text=True,
                    timeout=5,
                ).strip()
                if out == "(3, 14)":
                    py314_path = cand
                    break
            except Exception:
                pass

    py314_info: dict[str, Any] = {"available": False, "path": None, "version": None, "jit_available": False}
    if py314_path:
        try:
            env = dict(os.environ)
            env["PYTHON_JIT"] = "1"
            probe = subprocess.check_output(
                [
                    py314_path,
                    "-c",
                    (
                        "import json, platform, sys; "
                        "jit = getattr(sys, '_jit', None); "
                        "print(json.dumps({"
                        "'version': platform.python_version(), "
                        "'has_jit_module': jit is not None, "
                        "'jit_available': bool(jit.is_available()) if jit else False, "
                        "'jit_enabled': bool(jit.is_enabled()) if jit else False"
                        "}))"
                    ),
                ],
                env=env,
                text=True,
                timeout=5,
            ).strip()
            info = json.loads(probe)
            py314_info = {"available": True, "path": py314_path, **info}
            versions["cpython_314"] = info["version"]
        except Exception as exc:
            py314_info["error"] = str(exc)

    # Locate PyPy (via uv or PATH)
    pypy_path: str | None = shutil.which("pypy3") or shutil.which("pypy3.11") or shutil.which("pypy3.12")
    if not pypy_path:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        if Path(uv_bin).exists():
            for spec in ("pypy-3.11", "pypy-3.12", "pypy"):
                try:
                    p = subprocess.run([uv_bin, "python", "find", spec], capture_output=True, text=True, timeout=5)
                    if p.returncode == 0 and p.stdout.strip() and Path(p.stdout.strip()).exists():
                        pypy_path = p.stdout.strip()
                        break
                except Exception:
                    pass

    pypy_info: dict[str, Any] = {"available": False, "path": None, "version": None}
    if pypy_path:
        try:
            v_out = subprocess.check_output(
                [pypy_path, "-c", "import sys; print(sys.version.replace('\\n', ' '))"],
                text=True,
                timeout=10,
            ).strip()
            pypy_info = {"available": True, "path": pypy_path, "version": v_out}
            versions["pypy"] = v_out
        except Exception as exc:
            pypy_info["error"] = str(exc)

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu,
        "cpu_cores": cores,
        "ram_gb": ram_gb,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "versions": versions,
        "cpython_314": py314_info,
        "pypy": pypy_info,
    }


# ---------------------------------------------------------------------------
# Workload assembly (core workloads.py + safe_div_sqrt + optional pyperf_suite)
# ---------------------------------------------------------------------------


def build_baseline_workloads(quick: bool = False) -> list[WorkloadSpec]:
    """Return core untyped workloads with deterministic benchmark inputs & adversarial traps."""
    workloads = build_workloads()

    # Add NaN trap to dot_product, and atomic partial-mutation + WeirdFloat traps + N=10k scale to impure_scale_in_place
    rng_s = random.Random(77)
    scale_n = 500 if quick else 10_000
    scale_xs = [rng_s.uniform(-10.0, 10.0) for _ in range(scale_n)]
    for wl in workloads:
        if wl.name == "dot_product":
            wl.test_cases.append(
                TestCase("numeric_trap_nan", "numeric_trap", ([1.0, float("nan")], [2.0, 3.0]))
            )
        elif wl.name == "impure_scale_in_place":
            wl.bench_args = (scale_xs, 2.0)
            wl.bench_iters = 5 if quick else 25
            wl.test_cases.extend(
                [
                    TestCase(
                        "type_trap_atomic_partial_mutation",
                        "type_trap",
                        ([1.0, 2.0, "trap", 4.0], 3.0),
                    ),
                    TestCase(
                        "subclass_weird_float",
                        "subclass_trap",
                        ([WeirdFloat(2.0), 3.0], 4.0),
                    ),
                ]
            )

    # Add safe_div_sqrt workload specifically covering NaN / ZeroDivisionError / sqrt(<0) ValueError
    rng = random.Random(101)
    div_n = 5_000 if quick else 50_000
    div_xs = [rng.uniform(0.25, 25.0) for _ in range(div_n)]
    workloads.append(
        WorkloadSpec(
            name="safe_div_sqrt",
            suite="1. Numeric & Scientific",
            fn=safe_div_sqrt,
            helpers={},
            bench_args=(div_xs,),
            bench_iters=3 if quick else 15,
            test_cases=[
                TestCase("normal_pos", "normal", ([1.0, 4.0, 16.0],)),
                TestCase("edge_empty", "edge", ([],)),
                TestCase("numeric_trap_divzero", "numeric_trap", ([1.0, 0.0],)),
                TestCase("numeric_trap_neg_sqrt", "numeric_trap", ([1.0, -4.0],)),
                TestCase("numeric_trap_nan", "numeric_trap", ([1.0, float("nan")],)),
                TestCase("subclass_weird_float", "subclass_trap", ([WeirdFloat(4.0), 1.0],)),
                TestCase("type_trap_mixed_str", "type_trap", ([1.0, "trap"],)),
            ],
        )
    )

    # Add 4 flagship PyPerformance kernels matching benchmarks/pyperf_suite.py
    ascii_text = "alpha beta gamma delta epsilon\nzeta eta theta\tiota kappa " * (200 if quick else 4000)
    workloads.extend(
        [
            WorkloadSpec(
                name="mandelbrot_count",
                suite="4. PyPerformance Kernels",
                fn=mandelbrot_count,
                helpers={},
                bench_args=(24, 24, 25) if quick else (80, 80, 50),
                bench_iters=2 if quick else 5,
                test_cases=[
                    TestCase("normal_grid", "normal", (12, 12, 30)),
                    TestCase("edge_zero_height", "edge", (10, 0, 10)),
                    TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(4), 4, 10)),
                    TestCase("type_float_trap", "type_trap", (4.5, 4, 10)),
                ],
            ),
            WorkloadSpec(
                name="float_bench",
                suite="4. PyPerformance Kernels",
                fn=float_bench,
                helpers={},
                bench_args=(3_000,) if quick else (50_000,),
                bench_iters=2 if quick else 5,
                test_cases=[
                    TestCase("normal_500", "normal", (500,), float_rtol=1e-7),
                    TestCase("edge_zero", "edge", (0,)),
                    TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(5),)),
                    TestCase("type_float_trap", "type_trap", (5.5,)),
                ],
            ),
            WorkloadSpec(
                name="monte_carlo_pi_lcg",
                suite="4. PyPerformance Kernels",
                fn=monte_carlo_pi_lcg,
                helpers={},
                bench_args=(42, 5_000) if quick else (42, 100_000),
                bench_iters=2 if quick else 5,
                test_cases=[
                    TestCase("normal_1000", "normal", (42, 1000), float_rtol=1e-7),
                    TestCase("edge_zero", "edge", (42, 0)),
                    TestCase("overflow_huge_seed", "overflow_trap", (2**50, 20), float_rtol=1e-7),
                    TestCase("subclass_weird_int", "subclass_trap", (WeirdInt(42), 10)),
                    TestCase("type_str_trap", "type_trap", ("bad", 10)),
                ],
            ),
            WorkloadSpec(
                name="ascii_wordcount",
                suite="4. PyPerformance Kernels",
                fn=ascii_wordcount,
                helpers={},
                bench_args=(ascii_text,),
                bench_iters=3 if quick else 10,
                test_cases=[
                    TestCase("normal_ascii", "normal", ("hello world\nfrom\tpyblitz",)),
                    TestCase("edge_empty", "edge", ("",)),
                    TestCase("type_unicode_trap", "type_trap", ("café 🚀 world\n",)),
                    TestCase("type_int_trap", "type_trap", (12345,)),
                ],
            ),
        ]
    )

    if quick:
        # Scale down sizes and iteration counts so CI/unit tests finish in seconds
        rng_q = random.Random(42)
        for wl in workloads:
            if wl.name == "sum_squares_range":
                wl.bench_args = (0, 20_000)
                wl.bench_iters = 3
            elif wl.name == "int_cubic":
                wl.bench_iters = 5_000
            elif wl.name == "dot_product":
                wl.bench_args = (
                    [rng_q.uniform(-10.0, 10.0) for _ in range(5_000)],
                    [rng_q.uniform(-10.0, 10.0) for _ in range(5_000)],
                )
                wl.bench_iters = 3
            elif wl.name == "nbody_energy":
                n = 60
                wl.bench_args = (
                    [rng_q.uniform(-5.0, 5.0) for _ in range(n)],
                    [rng_q.uniform(-5.0, 5.0) for _ in range(n)],
                    [rng_q.uniform(-5.0, 5.0) for _ in range(n)],
                    [rng_q.uniform(0.5, 2.0) for _ in range(n)],
                )
                wl.bench_iters = 2
            elif wl.name == "particle_kinetic_energy":
                wl.bench_args = (
                    [
                        {
                            "vx": rng_q.uniform(-5.0, 5.0),
                            "vy": rng_q.uniform(-5.0, 5.0),
                            "vz": rng_q.uniform(-5.0, 5.0),
                            "mass": rng_q.uniform(0.5, 3.0),
                        }
                        for _ in range(3_000)
                    ],
                )
                wl.bench_iters = 3
            elif wl.name == "particle_pairwise_repulsion":
                wl.bench_args = (
                    [
                        {
                            "x": rng_q.uniform(-5.0, 5.0),
                            "y": rng_q.uniform(-5.0, 5.0),
                            "mass": rng_q.uniform(0.5, 2.5),
                        }
                        for _ in range(50)
                    ],
                )
                wl.bench_iters = 2
            elif wl.name == "dynamic_eval_compute":
                wl.bench_iters = 20

    return workloads


# ---------------------------------------------------------------------------
# Compiler builders: Cython, mypyc, Numba, pyblitz, Hand-C
# ---------------------------------------------------------------------------


@dataclass
class CompiledBaselineBundle:
    name: str
    available: bool
    module: Any | None
    so_path: Path | None
    build_time_ms: float | None
    error: str | None = None


def build_cython_unmodified(build_root: Path, rebuild: bool = False) -> CompiledBaselineBundle:
    try:
        import Cython  # noqa: F401
    except Exception as exc:
        return CompiledBaselineBundle("cython_unmodified", False, None, None, None, str(exc))

    cy_dir = build_root / "cython_unmodified"
    cy_dir.mkdir(parents=True, exist_ok=True)
    src_path = cy_dir / "_baseline_cy_unmod.py"
    setup_path = cy_dir / "setup.py"
    existing_so = list(cy_dir.glob("_baseline_cy_unmod*.so"))
    build_ms: float | None = None

    if rebuild or not existing_so or not src_path.exists() or src_path.read_text() != UNMODIFIED_KERNELS_SRC:
        for old in existing_so:
            old.unlink(missing_ok=True)
        src_path.write_text(UNMODIFIED_KERNELS_SRC, encoding="utf-8")
        setup_path.write_text(
            "from setuptools import setup\n"
            "from Cython.Build import cythonize\n"
            "setup(ext_modules=cythonize('_baseline_cy_unmod.py', "
            "compiler_directives={'language_level': '3'}, quiet=True))\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            cwd=cy_dir,
            capture_output=True,
            text=True,
        )
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            return CompiledBaselineBundle(
                "cython_unmodified", False, None, None, build_ms, proc.stderr[-500:]
            )
        existing_so = list(cy_dir.glob("_baseline_cy_unmod*.so"))

    if not existing_so:
        return CompiledBaselineBundle("cython_unmodified", False, None, None, build_ms, "No .so produced")
    so_path = existing_so[0]
    mod = _load_so_module("_baseline_cy_unmod", so_path)
    return CompiledBaselineBundle("cython_unmodified", True, mod, so_path, build_ms)


def build_cython_typed(build_root: Path, rebuild: bool = False) -> CompiledBaselineBundle:
    try:
        import Cython  # noqa: F401
    except Exception as exc:
        return CompiledBaselineBundle("cython_typed", False, None, None, None, str(exc))

    cy_dir = build_root / "cython_typed"
    cy_dir.mkdir(parents=True, exist_ok=True)
    src_path = cy_dir / "_baseline_cy_typed.pyx"
    setup_path = cy_dir / "setup.py"
    existing_so = list(cy_dir.glob("_baseline_cy_typed*.so"))
    build_ms: float | None = None

    if rebuild or not existing_so or not src_path.exists() or src_path.read_text() != TYPED_CYTHON_SRC:
        for old in existing_so:
            old.unlink(missing_ok=True)
        src_path.write_text(TYPED_CYTHON_SRC, encoding="utf-8")
        extra_args = ["-O3", "-mcpu=native"] if platform.machine() == "arm64" else ["-O3"]
        setup_path.write_text(
            "from setuptools import setup, Extension\n"
            "from Cython.Build import cythonize\n"
            f"ext = Extension('_baseline_cy_typed', ['_baseline_cy_typed.pyx'], extra_compile_args={extra_args!r})\n"
            "setup(ext_modules=cythonize([ext], compiler_directives={'language_level': '3'}, quiet=True))\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            cwd=cy_dir,
            capture_output=True,
            text=True,
        )
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            return CompiledBaselineBundle("cython_typed", False, None, None, build_ms, proc.stderr[-500:])
        existing_so = list(cy_dir.glob("_baseline_cy_typed*.so"))

    if not existing_so:
        return CompiledBaselineBundle("cython_typed", False, None, None, build_ms, "No .so produced")
    so_path = existing_so[0]
    mod = _load_so_module("_baseline_cy_typed", so_path)
    return CompiledBaselineBundle("cython_typed", True, mod, so_path, build_ms)


def _find_mypyc_bin() -> str | None:
    cand = Path(sys.executable).parent / "mypyc"
    if cand.exists():
        return str(cand)
    return shutil.which("mypyc")


def build_mypyc_module(
    build_root: Path,
    name: str,
    mod_stem: str,
    source: str,
    rebuild: bool = False,
) -> CompiledBaselineBundle:
    mypyc_bin = _find_mypyc_bin()
    if not mypyc_bin:
        return CompiledBaselineBundle(name, False, None, None, None, "mypyc binary not found")

    my_dir = build_root / name
    my_dir.mkdir(parents=True, exist_ok=True)
    src_path = my_dir / f"{mod_stem}.py"
    existing_so = list(my_dir.glob(f"{mod_stem}*.so"))
    build_ms: float | None = None

    if rebuild or not existing_so or not src_path.exists() or src_path.read_text() != source:
        for old in existing_so:
            old.unlink(missing_ok=True)
        shutil.rmtree(my_dir / "build", ignore_errors=True)
        src_path.write_text(source, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [mypyc_bin, src_path.name],
            cwd=my_dir,
            capture_output=True,
            text=True,
        )
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            return CompiledBaselineBundle(
                name, False, None, None, build_ms, (proc.stdout + proc.stderr)[-500:]
            )
        existing_so = list(my_dir.glob(f"{mod_stem}*.so"))

    if not existing_so:
        return CompiledBaselineBundle(name, False, None, None, build_ms, "No .so produced")
    so_path = existing_so[0]
    # mypyc modules may also load a companion mypyc_runtime .so in the same dir
    if str(my_dir) not in sys.path:
        sys.path.insert(0, str(my_dir))
    mod = _load_so_module(mod_stem, so_path)
    return CompiledBaselineBundle(name, True, mod, so_path, build_ms)


def build_numba_functions() -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Create Numba @njit wrappers (unmodified & NumPy-rewritten with @njit helper)."""
    try:
        import numba  # type: ignore
    except Exception:
        return {}, {}, False

    warnings.filterwarnings("ignore", category=numba.errors.NumbaDeprecationWarning)
    warnings.filterwarnings("ignore", category=numba.errors.NumbaPendingDeprecationWarning)

    # 1. Unmodified functions wrapped directly with @njit (no manual helper rewrites)
    unmod = {
        "sum_squares_range": numba.njit(sum_squares_range),
        "int_cubic": numba.njit(int_cubic),
        "dot_product": numba.njit(dot_product),
        "nbody_energy": numba.njit(nbody_energy),
        "particle_kinetic_energy": numba.njit(particle_kinetic_energy),
        "particle_pairwise_repulsion": numba.njit(particle_pairwise_repulsion),
        "dynamic_eval_compute": numba.njit(dynamic_eval_compute),
        "impure_scale_in_place": numba.njit(impure_scale_in_place),
        "safe_div_sqrt": numba.njit(safe_div_sqrt),
        "mandelbrot_count": numba.njit(mandelbrot_count),
        "float_bench": numba.njit(float_bench),
        "monte_carlo_pi_lcg": numba.njit(monte_carlo_pi_lcg),
        "ascii_wordcount": numba.njit(ascii_wordcount),
    }

    # 2. Manually adapted Numba @njit (helper @njit'd + fastmath optional off for parity, accepts ndarray)
    @numba.njit
    def _nb_inv_dist(dx, dy, dz):
        return 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + 0.01)

    @numba.njit
    def _nb_nbody_energy(xs, ys, zs, masses):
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
                total += mi * masses[j] * _nb_inv_dist(dx, dy, dz)
        return total

    @numba.njit
    def _nb_dot_product(a, b):
        total = 0.0
        n = len(a)
        for i in range(n):
            total += a[i] * b[i]
        return total

    @numba.njit
    def _nb_safe_div_sqrt(xs):
        total = 0.0
        for i in range(len(xs)):
            total += 1.0 / math.sqrt(xs[i])
        return total

    numba_numpy = {
        "sum_squares_range": numba.njit(sum_squares_range),
        "int_cubic": numba.njit(int_cubic),
        "dot_product": _nb_dot_product,
        "nbody_energy": _nb_nbody_energy,
        "safe_div_sqrt": _nb_safe_div_sqrt,
        "impure_scale_in_place": numba.njit(impure_scale_in_place),
    }
    return unmod, numba_numpy, True


# ---------------------------------------------------------------------------
# Subprocess runner for external interpreters (PyPy, CPython 3.14)
# ---------------------------------------------------------------------------

_EXTERNAL_INTERP_SCRIPT = r'''
import copy, json, math, random, statistics, sys, time

class WeirdInt(int):
    def __add__(self, other): return int(self) + int(other) + 1000
    def __radd__(self, other): return int(other) + int(self) + 1000
    def __mul__(self, other): return int(self) * int(other) + 7
    def __rmul__(self, other): return int(other) * int(self) + 7

class WeirdFloat(float):
    def __mul__(self, other): return float(self) * float(other) + 42.0
    def __rmul__(self, other): return float(other) * float(self) + 42.0

class TrackedDict(dict):
    def __getitem__(self, key):
        val = super().__getitem__(key)
        return val * 2.0 if isinstance(val, (int, float)) else val

def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total

def int_cubic(x):
    return x * x * x + 3 * x * x + 2 * x + 1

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
        xi = xs[i]; yi = ys[i]; zi = zs[i]; mi = masses[i]
        for j in range(i + 1, n):
            dx = xi - xs[j]; dy = yi - ys[j]; dz = zi - zs[j]
            total += mi * masses[j] * inv_dist(dx, dy, dz)
    return total

def particle_kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx = p["vx"]; vy = p["vy"]; vz = p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total

def particle_pairwise_repulsion(particles):
    total = 0.0
    for a in particles:
        ax = a["x"]; ay = a["y"]; am = a["mass"]
        for b in particles:
            dx = ax - b["x"]; dy = ay - b["y"]
            dist2 = dx * dx + dy * dy + 0.01
            total += (am * b["mass"]) / dist2
    return total

def dynamic_eval_compute(expr, x):
    return eval(expr, {"__builtins__": {}}, {"x": x})

def impure_scale_in_place(xs, factor):
    for i in range(len(xs)):
        xs[i] = xs[i] * factor
    return len(xs)

def safe_div_sqrt(xs):
    total = 0.0
    for i in range(len(xs)):
        total += 1.0 / math.sqrt(xs[i])
    return total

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

FNS = {
    "sum_squares_range": sum_squares_range,
    "int_cubic": int_cubic,
    "dot_product": dot_product,
    "nbody_energy": nbody_energy,
    "particle_kinetic_energy": particle_kinetic_energy,
    "particle_pairwise_repulsion": particle_pairwise_repulsion,
    "dynamic_eval_compute": dynamic_eval_compute,
    "impure_scale_in_place": impure_scale_in_place,
    "safe_div_sqrt": safe_div_sqrt,
    "mandelbrot_count": mandelbrot_count,
    "float_bench": float_bench,
    "monte_carlo_pi_lcg": monte_carlo_pi_lcg,
    "ascii_wordcount": ascii_wordcount,
}

cfg = json.loads(sys.argv[1])
quick = cfg["quick"]
samples = cfg["samples"]
is_jit = cfg["is_jit"]

rng = random.Random(42)
vec_n = 5000 if quick else 100000
vec_a = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]
vec_b = [rng.uniform(-10.0, 10.0) for _ in range(vec_n)]
nbody_n = 60 if quick else 350
nb_xs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
nb_ys = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
nb_zs = [rng.uniform(-5.0, 5.0) for _ in range(nbody_n)]
nb_ms = [rng.uniform(0.5, 2.0) for _ in range(nbody_n)]
p_ke_n = 3000 if quick else 50000
particles_ke = [{"vx": rng.uniform(-5.0, 5.0), "vy": rng.uniform(-5.0, 5.0), "vz": rng.uniform(-5.0, 5.0), "mass": rng.uniform(0.5, 3.0)} for _ in range(p_ke_n)]
p_pair_n = 50 if quick else 300
particles_pair = [{"x": rng.uniform(-5.0, 5.0), "y": rng.uniform(-5.0, 5.0), "mass": rng.uniform(0.5, 2.5)} for _ in range(p_pair_n)]
rng2 = random.Random(101)
div_n = 5000 if quick else 50000
div_xs = [rng2.uniform(0.25, 25.0) for _ in range(div_n)]
rng_s = random.Random(77)
scale_n = 500 if quick else 10000
scale_xs = [rng_s.uniform(-10.0, 10.0) for _ in range(scale_n)]

BENCH = {
    "sum_squares_range": ((0, 20000 if quick else 200000), 3 if quick else 10, False),
    "int_cubic": ((12345,), 5000 if quick else 200000, False),
    "dot_product": ((vec_a, vec_b), 3 if quick else 15, False),
    "nbody_energy": ((nb_xs, nb_ys, nb_zs, nb_ms), 2 if quick else 5, False),
    "particle_kinetic_energy": ((particles_ke,), 3 if quick else 15, False),
    "particle_pairwise_repulsion": ((particles_pair,), 2 if quick else 5, False),
    "dynamic_eval_compute": (("x * x + 1", 42), 20 if quick else 200, False),
    "impure_scale_in_place": ((scale_xs, 2.0), 5 if quick else 25, True),
    "safe_div_sqrt": ((div_xs,), 3 if quick else 15, False),
    "mandelbrot_count": ((24, 24, 25) if quick else (80, 80, 50), 2 if quick else 5, False),
    "float_bench": ((3000,) if quick else (50000,), 2 if quick else 5, False),
    "monte_carlo_pi_lcg": ((42, 5000) if quick else (42, 100000), 2 if quick else 5, False),
    "ascii_wordcount": (("alpha beta gamma delta epsilon\nzeta eta theta\tiota kappa " * (200 if quick else 4000),), 3 if quick else 10, False),
}

timings = {}
for name, (args, iters, mut) in BENCH.items():
    fn = FNS[name]
    # Warmup: give PyPy tracing JIT enough iterations/time to compile hot traces
    warmup_iters = (12 if quick else 25) if is_jit else 2
    if name == "int_cubic" and is_jit:
        warmup_iters = 5000
    t_warm = time.perf_counter()
    for _ in range(warmup_iters):
        fn(*(copy.deepcopy(args) if mut else args))
        if is_jit and (time.perf_counter() - t_warm) > 0.6:
            break
    per_call = []
    for _ in range(samples):
        if mut:
            call_copies = [copy.deepcopy(args) for _ in range(iters)]
            t0 = time.perf_counter()
            for ca in call_copies:
                fn(*ca)
            dt = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(*args)
            dt = time.perf_counter() - t0
        per_call.append((dt / iters) * 1000.0)
    timings[name] = {
        "median_ms": round(statistics.median(per_call), 6),
        "mean_ms": round(statistics.mean(per_call), 6),
        "min_ms": round(min(per_call), 6),
        "stdev_ms": round(statistics.stdev(per_call), 6) if len(per_call) > 1 else 0.0,
        "samples": samples,
        "iters_per_sample": iters,
    }

# Adversarial traps evaluated in the external interpreter
TRAPS = [
    ("sum_squares_range", "edge_empty", (5, 0)),
    ("sum_squares_range", "overflow_bigint_loop", (2**32, 10)),
    ("sum_squares_range", "overflow_huge_input", (2**80, 5)),
    ("sum_squares_range", "subclass_weird_int", (WeirdInt(0), 5)),
    ("int_cubic", "edge_zero", (0,)),
    ("int_cubic", "overflow_10e10", (10**10,)),
    ("int_cubic", "overflow_2e80", (2**80,)),
    ("int_cubic", "subclass_weird_int", (WeirdInt(5),)),
    ("int_cubic", "type_trap_float", (2.5,)),
    ("dot_product", "edge_empty", ([], [])),
    ("dot_product", "type_trap_mixed_str", ([1.0, 2.0], [3.0, "trap"])),
    ("dot_product", "subclass_weird_float", ([WeirdFloat(2.0), 3.0], [4.0, 5.0])),
    ("dot_product", "type_trap_tuple", ((1.0, 2.0), (3.0, 4.0))),
    ("dot_product", "numeric_trap_nan", ([1.0, float("nan")], [2.0, 3.0])),
    ("nbody_energy", "edge_single_body", ([1.0], [2.0], [3.0], [4.0])),
    ("nbody_energy", "type_trap_mixed_element", ([0.0, "bad"], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0])),
    ("nbody_energy", "subclass_weird_float", ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [WeirdFloat(1.0), 2.0])),
    ("particle_kinetic_energy", "edge_empty", ([],)),
    ("particle_kinetic_energy", "type_trap_missing_key", ([{"vx": 1.0, "vy": 2.0}],)),
    ("particle_kinetic_energy", "type_trap_bad_field_val", ([{"vx": "bad", "vy": 2.0, "vz": 3.0, "mass": 1.0}],)),
    ("particle_kinetic_energy", "subclass_tracked_dict", ([TrackedDict(vx=1.0, vy=2.0, vz=3.0, mass=2.0)],)),
    ("particle_pairwise_repulsion", "edge_empty", ([],)),
    ("particle_pairwise_repulsion", "type_trap_missing_key", ([{"x": 0.0, "mass": 1.0}],)),
    ("particle_pairwise_repulsion", "subclass_tracked_dict", ([TrackedDict(x=1.0, y=2.0, mass=3.0), TrackedDict(x=2.0, y=1.0, mass=1.0)],)),
    ("impure_scale_in_place", "type_trap_atomic_partial_mutation", ([1.0, 2.0, "trap", 4.0], 3.0)),
    ("impure_scale_in_place", "subclass_weird_float", ([WeirdFloat(2.0), 3.0], 4.0)),
    ("safe_div_sqrt", "edge_empty", ([],)),
    ("safe_div_sqrt", "numeric_trap_divzero", ([1.0, 0.0],)),
    ("safe_div_sqrt", "numeric_trap_neg_sqrt", ([1.0, -4.0],)),
    ("safe_div_sqrt", "numeric_trap_nan", ([1.0, float("nan")],)),
    ("safe_div_sqrt", "subclass_weird_float", ([WeirdFloat(4.0), 1.0],)),
    ("safe_div_sqrt", "type_trap_mixed_str", ([1.0, "trap"],)),
    ("mandelbrot_count", "edge_zero_height", (10, 0, 10)),
    ("mandelbrot_count", "subclass_weird_int", (WeirdInt(4), 4, 10)),
    ("mandelbrot_count", "type_float_trap", (4.5, 4, 10)),
    ("float_bench", "edge_zero", (0,)),
    ("float_bench", "subclass_weird_int", (WeirdInt(5),)),
    ("float_bench", "type_float_trap", (5.5,)),
    ("monte_carlo_pi_lcg", "edge_zero", (42, 0)),
    ("monte_carlo_pi_lcg", "overflow_huge_seed", (2**50, 20)),
    ("monte_carlo_pi_lcg", "subclass_weird_int", (WeirdInt(42), 10)),
    ("monte_carlo_pi_lcg", "type_str_trap", ("bad", 10)),
    ("ascii_wordcount", "edge_empty", ("",)),
    ("ascii_wordcount", "type_unicode_trap", ("café 🚀 world\n",)),
    ("ascii_wordcount", "type_int_trap", (12345,)),
]

trap_results = {}
for wl_name, tname, targs in TRAPS:
    key = f"{wl_name}::{tname}"
    call_args = copy.deepcopy(targs)
    try:
        val = FNS[wl_name](*call_args)
        if isinstance(val, float) and math.isnan(val):
            entry = {"kind": "nan", "value": "nan"}
        elif isinstance(val, int):
            entry = {"kind": "int", "value": str(val)}
        elif isinstance(val, float):
            entry = {"kind": "float", "value": val}
        else:
            entry = {"kind": "other", "value": repr(val)}
    except Exception as exc:
        entry = {"kind": "exc", "exc_type": type(exc).__name__, "msg": str(exc)[:120]}
    if wl_name == "impure_scale_in_place" and isinstance(call_args[0], list):
        entry["post_xs"] = [
            float(v) if isinstance(v, (int, float)) else v for v in call_args[0]
        ]
    trap_results[key] = entry

print(json.dumps({"timings": timings, "traps": trap_results}))
'''


def _run_external_interpreter(
    exe_path: str,
    quick: bool,
    samples: int,
    is_jit: bool,
) -> dict[str, Any] | None:
    cfg = json.dumps({"quick": quick, "samples": samples, "is_jit": is_jit})
    proc = subprocess.run(
        [exe_path, "-c", _EXTERNAL_INTERP_SCRIPT, cfg],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        return None
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _decode_external_result(entry: dict[str, Any]) -> Any:
    kind = entry["kind"]
    if kind == "nan":
        return float("nan")
    if kind == "int":
        return int(entry["value"])
    if kind == "float":
        return float(entry["value"])
    if kind == "exc":
        exc_map = {
            "TypeError": TypeError,
            "ValueError": ValueError,
            "ZeroDivisionError": ZeroDivisionError,
            "KeyError": KeyError,
            "OverflowError": OverflowError,
        }
        exc_cls = exc_map.get(entry["exc_type"], RuntimeError)
        return exc_cls(entry.get("msg", ""))
    return entry["value"]


# ---------------------------------------------------------------------------
# Axis 3: Cold Startup / Warmup Benchmark (fresh subprocesses)
# ---------------------------------------------------------------------------


def _measure_subprocess_startup(
    exe: str,
    code: str,
    trials: int = 3,
    env: dict[str, str] | None = None,
) -> dict[str, float] | None:
    wall_samples: list[float] = []
    inner_samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [exe, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return None
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        wall_samples.append(wall_ms)
        inner_samples.append(float(payload["inner_ms"]))
    return {
        "cold_process_to_first_result_ms": round(statistics.median(wall_samples), 2),
        "import_and_first_call_ms": round(statistics.median(inner_samples), 2),
        "trials": trials,
    }


def measure_cold_startup(
    env_info: dict[str, Any],
    pyblitz_cache: Path,
    cy_unmod: CompiledBaselineBundle,
    cy_typed: CompiledBaselineBundle,
    my_unmod: CompiledBaselineBundle,
    my_typed: CompiledBaselineBundle,
    hand_c_so: Path | None,
    quick: bool = False,
) -> dict[str, Any]:
    """Measure fresh-process cold startup to first result on dot_product (100k) + nbody (350)."""
    trials = 1 if quick else 3
    vec_n = 5_000 if quick else 100_000
    nbody_n = 60 if quick else 350
    repo_root = str(Path(__file__).resolve().parent.parent)

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = repo_root

    data_setup = (
        f"import json, math, random, time\n"
        f"rng = random.Random(42)\n"
        f"a = [rng.uniform(-10.0, 10.0) for _ in range({vec_n})]\n"
        f"b = [rng.uniform(-10.0, 10.0) for _ in range({vec_n})]\n"
        f"xs = [rng.uniform(-5.0, 5.0) for _ in range({nbody_n})]\n"
        f"ys = [rng.uniform(-5.0, 5.0) for _ in range({nbody_n})]\n"
        f"zs = [rng.uniform(-5.0, 5.0) for _ in range({nbody_n})]\n"
        f"ms = [rng.uniform(0.5, 2.0) for _ in range({nbody_n})]\n"
    )

    out: dict[str, Any] = {}

    # 1. CPython 3.12
    cp_code = (
        data_setup
        + "t0 = time.perf_counter()\n"
        + "from pyblitz.workloads import dot_product, nbody_energy\n"
        + "r1 = dot_product(a, b)\nr2 = nbody_energy(xs, ys, zs, ms)\n"
        + "dt = (time.perf_counter() - t0) * 1000.0\n"
        + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
    )
    res = _measure_subprocess_startup(sys.executable, cp_code, trials=trials, env=base_env)
    if res:
        out["cpython_312"] = {**res, "aot_build_time_ms": 0.0, "notes": "No compilation; pure interpreter"}

    # 2. pyblitz drop-in AOT module deploy path (import pre-built package -> SHA-256 check -> 1st call)
    from pyblitz.artifact_builder import build_aot_artifact

    aot_dir = pyblitz_cache.parent / "aot_deploy_bench"
    aot_dir.mkdir(parents=True, exist_ok=True)
    aot_src = aot_dir / "aot_kernels.py"
    aot_src.write_text(
        "import math\n\n"
        "def dot_product(a, b):\n"
        "    total = 0.0\n"
        "    n = len(a)\n"
        "    for i in range(n):\n"
        "        total += a[i] * b[i]\n"
        "    return total\n\n"
        "def inv_dist(dx, dy, dz):\n"
        "    return 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + 0.01)\n\n"
        "def nbody_energy(xs, ys, zs, masses):\n"
        "    total = 0.0\n"
        "    n = len(xs)\n"
        "    for i in range(n):\n"
        "        xi, yi, zi, mi = xs[i], ys[i], zs[i], masses[i]\n"
        "        for j in range(i + 1, n):\n"
        "            dx = xi - xs[j]\n"
        "            dy = yi - ys[j]\n"
        "            dz = zi - zs[j]\n"
        "            total += mi * masses[j] * inv_dist(dx, dy, dz)\n"
        "    return total\n",
        encoding="utf-8",
    )
    aot_dist = aot_dir / "dist"
    t_aot = time.perf_counter()
    build_aot_artifact(script_path=aot_src, output_dir=aot_dist, as_module=True)
    aot_build_ms = round((time.perf_counter() - t_aot) * 1000.0, 2)
    aot_env = dict(base_env)
    aot_env["PYTHONPATH"] = f"{aot_dist}:{repo_root}"

    bp_deploy_code = (
        data_setup
        + "t0 = time.perf_counter()\n"
        + "import aot_kernels\n"
        + "r1 = aot_kernels.dot_product(a, b)\n"
        + "r2 = aot_kernels.nbody_energy(xs, ys, zs, ms)\n"
        + "dt = (time.perf_counter() - t0) * 1000.0\n"
        + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
    )
    res = _measure_subprocess_startup(sys.executable, bp_deploy_code, trials=trials, env=aot_env)
    if res:
        out["pyblitz_aot_deploy_boxed"] = {
            **res,
            "aot_build_time_ms": aot_build_ms,
            "notes": "Drop-in AOT package (pyblitz build --as-module): SHA-256 verified .so load + boxed Tier 3 1st call",
        }

    bp_deploy_zc_code = (
        data_setup
        + "from array import array\n"
        + "aa, bb = array('d', a), array('d', b)\n"
        + "xa, ya, za, ma = array('d', xs), array('d', ys), array('d', zs), array('d', ms)\n"
        + "t0 = time.perf_counter()\n"
        + "import aot_kernels\n"
        + "r1 = aot_kernels.dot_product(aa, bb)\n"
        + "r2 = aot_kernels.nbody_energy(xa, ya, za, ma)\n"
        + "dt = (time.perf_counter() - t0) * 1000.0\n"
        + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
    )
    res = _measure_subprocess_startup(sys.executable, bp_deploy_zc_code, trials=trials, env=aot_env)
    if res:
        out["pyblitz_aot_deploy_zerocopy"] = {
            **res,
            "aot_build_time_ms": aot_build_ms,
            "notes": "Drop-in AOT package: SHA-256 verified .so load + zero-copy array('d') Tier 3 SIMD 1st call",
        }

    # 3. pyblitz (SpeculativeCompiler cache hit -> first call)
    bp_code = (
        data_setup
        + "t0 = time.perf_counter()\n"
        + "from pyblitz.compiler import SpeculativeCompiler\n"
        + "from pyblitz.workloads import dot_product, inv_dist, nbody_energy\n"
        + f"c = SpeculativeCompiler(provider='offline', cache_dir={str(pyblitz_cache)!r})\n"
        + "f1 = c.compile_function(dot_product)\n"
        + "f2 = c.compile_function(nbody_energy, helper_functions={'inv_dist': inv_dist})\n"
        + "r1 = f1(a, b)\nr2 = f2(xs, ys, zs, ms)\n"
        + "dt = (time.perf_counter() - t0) * 1000.0\n"
        + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
    )
    res = _measure_subprocess_startup(sys.executable, bp_code, trials=trials, env=base_env)
    if res:
        out["pyblitz_aot_cached"] = {
            **res,
            "notes": "SpeculativeCompiler cache hit (AST analysis + cached .so load + Tier 3 1st call)",
        }

    # 4. Cython unmodified (AOT cached .so)
    if cy_unmod.available and cy_unmod.so_path:
        cy_code = (
            data_setup
            + "import importlib.util\n"
            + "t0 = time.perf_counter()\n"
            + f"spec = importlib.util.spec_from_file_location('_baseline_cy_unmod', {str(cy_unmod.so_path)!r})\n"
            + "mod = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)\n"
            + "r1 = mod.dot_product(a, b)\nr2 = mod.nbody_energy(xs, ys, zs, ms)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
        )
        res = _measure_subprocess_startup(sys.executable, cy_code, trials=trials, env=base_env)
        if res:
            out["cython_unmodified"] = {
                **res,
                "aot_build_time_ms": cy_unmod.build_time_ms,
                "notes": "Loads AOT compiled unmodified Cython .so",
            }

    # 5. Cython typed (AOT cached .so, zero-copy array('d'))
    if cy_typed.available and cy_typed.so_path:
        cyt_code = (
            data_setup
            + "from array import array\nimport importlib.util\n"
            + "aa, bb = array('d', a), array('d', b)\n"
            + "xa, ya, za, ma = array('d', xs), array('d', ys), array('d', zs), array('d', ms)\n"
            + "t0 = time.perf_counter()\n"
            + f"spec = importlib.util.spec_from_file_location('_baseline_cy_typed', {str(cy_typed.so_path)!r})\n"
            + "mod = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)\n"
            + "r1 = mod.dot_product(aa, bb)\nr2 = mod.nbody_energy(xa, ya, za, ma)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
        )
        res = _measure_subprocess_startup(sys.executable, cyt_code, trials=trials, env=base_env)
        if res:
            out["cython_typed"] = {
                **res,
                "aot_build_time_ms": cy_typed.build_time_ms,
                "notes": "Loads manually typed Cython .so + memoryview array('d')",
            }

    # 6. mypyc unmodified (AOT cached .so)
    if my_unmod.available and my_unmod.so_path:
        my_code = (
            data_setup
            + f"import importlib.util, sys\nsys.path.insert(0, {str(my_unmod.so_path.parent)!r})\n"
            + "t0 = time.perf_counter()\n"
            + f"spec = importlib.util.spec_from_file_location('_baseline_my_unmod', {str(my_unmod.so_path)!r})\n"
            + "mod = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)\n"
            + "r1 = mod.dot_product(a, b)\nr2 = mod.nbody_energy(xs, ys, zs, ms)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
        )
        res = _measure_subprocess_startup(sys.executable, my_code, trials=trials, env=base_env)
        if res:
            out["mypyc_unmodified"] = {
                **res,
                "aot_build_time_ms": my_unmod.build_time_ms,
                "notes": "Loads AOT compiled unmodified mypyc .so",
            }

    # 7. Numba cold JIT (uncached LLVM compilation on 1st call)
    if env_info["versions"].get("numba"):
        nb_cold_code = (
            data_setup
            + "import numpy as np\n"
            + "aa, bb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)\n"
            + "xa, ya, za, ma = np.array(xs), np.array(ys), np.array(zs), np.array(ms)\n"
            + "t0 = time.perf_counter()\n"
            + "import numba\n"
            + "@numba.njit\n"
            + "def _dot(u, v):\n"
            + "    tot = 0.0\n"
            + "    for i in range(len(u)): tot += u[i] * v[i]\n"
            + "    return tot\n"
            + "@numba.njit\n"
            + "def _inv(dx, dy, dz):\n"
            + "    return 1.0 / math.sqrt(dx*dx + dy*dy + dz*dz + 0.01)\n"
            + "@numba.njit\n"
            + "def _nbody(x, y, z, m):\n"
            + "    tot = 0.0\n"
            + "    n = len(x)\n"
            + "    for i in range(n):\n"
            + "        xi, yi, zi, mi = x[i], y[i], z[i], m[i]\n"
            + "        for j in range(i+1, n):\n"
            + "            tot += mi * m[j] * _inv(xi-x[j], yi-y[j], zi-z[j])\n"
            + "    return tot\n"
            + "r1 = _dot(aa, bb)\n"
            + "r2 = _nbody(xa, ya, za, ma)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': float(r1), 'r2': float(r2)}))\n"
        )
        res = _measure_subprocess_startup(sys.executable, nb_cold_code, trials=trials, env=base_env)
        if res:
            out["numba_cold_jit"] = {
                **res,
                "aot_build_time_ms": None,
                "notes": "Cold process: import numba + LLVM JIT compilation on first call (dot_product + nbody)",
            }

        # Numba disk-cached (cache=True)
        with tempfile.TemporaryDirectory() as nb_cache_td:
            nb_mod_path = Path(nb_cache_td) / "_nb_cached_kernels.py"
            nb_mod_path.write_text(
                "import math, numba\n"
                "@numba.njit(cache=True)\n"
                "def dot_product(u, v):\n"
                "    tot = 0.0\n"
                "    for i in range(len(u)): tot += u[i] * v[i]\n"
                "    return tot\n"
                "@numba.njit(cache=True)\n"
                "def inv_dist(dx, dy, dz): return 1.0 / math.sqrt(dx*dx + dy*dy + dz*dz + 0.01)\n"
                "@numba.njit(cache=True)\n"
                "def nbody_energy(x, y, z, m):\n"
                "    tot = 0.0; n = len(x)\n"
                "    for i in range(n):\n"
                "        xi, yi, zi, mi = x[i], y[i], z[i], m[i]\n"
                "        for j in range(i+1, n): tot += mi * m[j] * inv_dist(xi-x[j], yi-y[j], zi-z[j])\n"
                "    return tot\n",
                encoding="utf-8",
            )
            nb_env = dict(base_env)
            nb_env["PYTHONPATH"] = f"{nb_cache_td}:{repo_root}"
            nb_cached_code = (
                data_setup
                + "import numpy as np\n"
                + "aa, bb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)\n"
                + "xa, ya, za, ma = np.array(xs), np.array(ys), np.array(zs), np.array(ms)\n"
                + "t0 = time.perf_counter()\n"
                + "import _nb_cached_kernels as k\n"
                + "r1 = k.dot_product(aa, bb)\nr2 = k.nbody_energy(xa, ya, za, ma)\n"
                + "dt = (time.perf_counter() - t0) * 1000.0\n"
                + "print(json.dumps({'inner_ms': dt, 'r1': float(r1), 'r2': float(r2)}))\n"
            )
            # Prime cache once before measuring warm disk-cache startup
            _measure_subprocess_startup(sys.executable, nb_cached_code, trials=1, env=nb_env)
            res_c = _measure_subprocess_startup(sys.executable, nb_cached_code, trials=trials, env=nb_env)
            if res_c:
                out["numba_disk_cached"] = {
                    **res_c,
                    "aot_build_time_ms": None,
                    "notes": "Cold process with Numba cache=True (still pays numba/llvmlite import overhead)",
                }

    # 8. PyPy cold startup
    if env_info["pypy"]["available"]:
        pypy_code = (
            data_setup
            + "t0 = time.perf_counter()\n"
            + "def _dot(u, v):\n"
            + "    tot = 0.0\n"
            + "    for i in range(len(u)): tot += u[i] * v[i]\n"
            + "    return tot\n"
            + "def _inv(dx, dy, dz):\n"
            + "    return 1.0 / math.sqrt(dx*dx + dy*dy + dz*dz + 0.01)\n"
            + "def _nbody(x, y, z, m):\n"
            + "    tot = 0.0\n"
            + "    n = len(x)\n"
            + "    for i in range(n):\n"
            + "        xi, yi, zi, mi = x[i], y[i], z[i], m[i]\n"
            + "        for j in range(i+1, n):\n"
            + "            tot += mi * m[j] * _inv(xi-x[j], yi-y[j], zi-z[j])\n"
            + "    return tot\n"
            + "r1 = _dot(a, b)\n"
            + "r2 = _nbody(xs, ys, zs, ms)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
        )
        res = _measure_subprocess_startup(env_info["pypy"]["path"], pypy_code, trials=trials)
        if res:
            out["pypy"] = {
                **res,
                "aot_build_time_ms": 0.0,
                "notes": "PyPy cold process first call (tracing JIT warms up during first call)",
            }

    # 9. Hand-C (AOT cached .so)
    if hand_c_so and hand_c_so.exists():
        hc_code = (
            data_setup
            + "from array import array\nimport importlib.util\n"
            + "aa, bb = array('d', a), array('d', b)\n"
            + "xa, ya, za, ma = array('d', xs), array('d', ys), array('d', zs), array('d', ms)\n"
            + "t0 = time.perf_counter()\n"
            + f"spec = importlib.util.spec_from_file_location('_pyblitz_handwritten_c_ref', {str(hand_c_so)!r})\n"
            + "mod = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)\n"
            + "r1 = mod.dot_product(aa, bb)\nr2 = mod.nbody_energy(xa, ya, za, ma)\n"
            + "dt = (time.perf_counter() - t0) * 1000.0\n"
            + "print(json.dumps({'inner_ms': dt, 'r1': r1, 'r2': r2}))\n"
        )
        res = _measure_subprocess_startup(sys.executable, hc_code, trials=trials, env=base_env)
        if res:
            out["hand_c"] = {
                **res,
                "notes": "Hand-written C extension .so + zero-copy array('d')",
            }

    return {
        "benchmark_kernels": f"dot_product(N={vec_n}) + nbody_energy(N={nbody_n})",
        "baselines": out,
    }


# ---------------------------------------------------------------------------
# Main Harness Entry Point
# ---------------------------------------------------------------------------


def run_all_baselines(
    cache_dir: str | Path | None = None,
    output_json: str | Path | None = None,
    quick: bool = False,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Run all 4 evaluation axes across every available compiler baseline."""
    repo_root = Path(__file__).resolve().parent.parent
    cdir = Path(cache_dir) if cache_dir else (repo_root / ".pyblitz_cache" / "baselines")
    cdir.mkdir(parents=True, exist_ok=True)
    pyblitz_cache = cdir / "pyblitz_so"
    samples = 2 if quick else 5

    env_info = discover_environment()
    workloads = build_baseline_workloads(quick=quick)
    wl_by_name = {w.name: w for w in workloads}

    # --- Build / load all compiled baselines ---
    # 1. pyblitz (offline static+heuristic planner, auto-verified)
    compiler = SpeculativeCompiler(provider="offline", cache_dir=pyblitz_cache, rebuild=rebuild)
    pyblitz_compiled: dict[str, Any] = {}
    pyblitz_build_ms_total = 0.0
    for wl in workloads:
        cf = compiler.compile_function(
            wl.fn,
            helper_functions=wl.helpers,
            test_cases=wl.test_cases,
        )
        pyblitz_compiled[wl.name] = cf
        pyblitz_build_ms_total += cf.compile_time_ms

    # 2. Cython (unmodified + manually typed)
    cy_unmod = build_cython_unmodified(cdir, rebuild=rebuild)
    cy_typed = build_cython_typed(cdir, rebuild=rebuild)

    # 3. mypyc (unmodified + manually typed)
    my_unmod = build_mypyc_module(cdir, "mypyc_unmodified", "_baseline_my_unmod", UNMODIFIED_KERNELS_SRC, rebuild=rebuild)
    my_typed = build_mypyc_module(cdir, "mypyc_typed", "_baseline_my_typed", TYPED_MYPYC_SRC, rebuild=rebuild)

    # 4. Numba (unmodified + NumPy adapted)
    nb_unmod, nb_numpy, numba_ok = build_numba_functions()

    # 5. Hand-written C reference
    t_hc0 = time.perf_counter()
    hand_c_mod = load_handwritten_c_ref(cdir / "hand_c", rebuild=rebuild)
    hand_c_build_ms = round((time.perf_counter() - t_hc0) * 1000.0, 2)
    hand_c_so_list = list((cdir / "hand_c").glob("_pyblitz_handwritten_c_ref*.so"))
    hand_c_so = hand_c_so_list[0] if hand_c_so_list else None

    # 6. External interpreters (CPython 3.14 & PyPy)
    py314_data = (
        _run_external_interpreter(env_info["cpython_314"]["path"], quick=quick, samples=samples, is_jit=False)
        if env_info["cpython_314"]["available"]
        else None
    )
    pypy_data = (
        _run_external_interpreter(env_info["pypy"]["path"], quick=quick, samples=samples, is_jit=True)
        if env_info["pypy"]["available"]
        else None
    )

    # --- Baseline Metadata ---
    baselines_meta: dict[str, Any] = {
        "cpython_312": {
            "label": f"CPython {env_info['python_version']}",
            "available": True,
            "version": env_info["python_version"],
            "requires_manual_rewrite": False,
            "kind": "interpreter",
        },
        "cpython_314": {
            "label": f"CPython {env_info['cpython_314'].get('version') or '3.14'}",
            "available": bool(py314_data is not None),
            "version": env_info["cpython_314"].get("version"),
            "requires_manual_rewrite": False,
            "kind": "interpreter",
        },
        "cpython_314_jit": {
            "label": "CPython 3.14 JIT (PYTHON_JIT=1)",
            "available": bool(env_info["cpython_314"].get("jit_available")),
            "status": "available" if env_info["cpython_314"].get("jit_available") else "unavailable",
            "reason": (
                "Enabled"
                if env_info["cpython_314"].get("jit_available")
                else "CPython 3.14 binary built without --enable-experimental-jit (sys._jit.is_available() == False)"
            ),
            "requires_manual_rewrite": False,
            "kind": "jit",
        },
        "pyblitz_boxed": {
            "label": "pyblitz (unmodified boxed)",
            "available": True,
            "version": "0.2.0",
            "requires_manual_rewrite": False,
            "aot_build_time_total_ms": round(pyblitz_build_ms_total, 2),
            "kind": "speculative_aot",
        },
        "pyblitz_zerocopy": {
            "label": "pyblitz (Tier 3 zero-copy)",
            "available": True,
            "version": "0.2.0",
            "requires_manual_rewrite": False,
            "notes": "Same unmodified Python functions; caller passes PEP 3118 array('d') or PackedRecords",
            "kind": "speculative_aot_zerocopy",
        },
        "cython_unmodified": {
            "label": "Cython (unmodified .py)",
            "available": cy_unmod.available,
            "version": env_info["versions"].get("cython"),
            "requires_manual_rewrite": False,
            "aot_build_time_ms": cy_unmod.build_time_ms,
            "kind": "aot",
        },
        "cython_typed": {
            "label": "Cython (manual cdef/memoryview)",
            "available": cy_typed.available,
            "version": env_info["versions"].get("cython"),
            "requires_manual_rewrite": True,
            "aot_build_time_ms": cy_typed.build_time_ms,
            "kind": "aot_typed",
        },
        "mypyc_unmodified": {
            "label": "mypyc (unmodified .py)",
            "available": my_unmod.available,
            "version": env_info["versions"].get("mypy_mypyc"),
            "requires_manual_rewrite": False,
            "aot_build_time_ms": my_unmod.build_time_ms,
            "kind": "aot",
        },
        "mypyc_typed": {
            "label": "mypyc (manual PEP 484 types)",
            "available": my_typed.available,
            "version": env_info["versions"].get("mypy_mypyc"),
            "requires_manual_rewrite": True,
            "aot_build_time_ms": my_typed.build_time_ms,
            "kind": "aot_typed",
        },
        "numba_unmodified": {
            "label": "Numba (@njit unmodified)",
            "available": numba_ok,
            "version": env_info["versions"].get("numba"),
            "requires_manual_rewrite": False,
            "kind": "jit",
        },
        "numba_numpy": {
            "label": "Numba (@njit + NumPy + helper @njit)",
            "available": numba_ok,
            "version": env_info["versions"].get("numba"),
            "requires_manual_rewrite": True,
            "kind": "jit_zerocopy",
        },
        "pypy": {
            "label": "PyPy (tracing JIT)",
            "available": bool(pypy_data is not None),
            "status": "available" if pypy_data is not None else "unavailable",
            "version": env_info["pypy"].get("version"),
            "requires_manual_rewrite": False,
            "kind": "tracing_jit",
        },
        "hand_c": {
            "label": "Hand-written C (-O3 -ffast-math)",
            "available": True,
            "version": "clang -O3 -ffast-math -mcpu=native",
            "requires_manual_rewrite": True,
            "aot_build_time_ms": hand_c_build_ms,
            "kind": "handwritten_c",
        },
    }

    # Helper to look up callable for a baseline & workload
    def _get_callable(bname: str, wl_name: str) -> Callable[..., Any] | None:
        if bname == "cpython_312":
            return wl_by_name[wl_name].fn
        if bname == "pyblitz_boxed":
            return pyblitz_compiled[wl_name]
        if bname == "cython_unmodified" and cy_unmod.available:
            return getattr(cy_unmod.module, wl_name, None)
        if bname == "cython_typed" and cy_typed.available:
            # For boxed list calls on dot_product/nbody, test the list variant if present
            return getattr(cy_typed.module, wl_name, None)
        if bname == "mypyc_unmodified" and my_unmod.available:
            return getattr(my_unmod.module, wl_name, None)
        if bname == "mypyc_typed" and my_typed.available:
            return getattr(my_typed.module, wl_name, None)
        if bname == "numba_unmodified" and numba_ok:
            return nb_unmod.get(wl_name)
        return None

    # =======================================================================
    # AXIS 4 (computed first so Axis 1 compatibility can reference trap pass)
    # =======================================================================
    trap_baselines = [
        "cpython_312",
        "pyblitz_boxed",
        "cython_unmodified",
        "cython_typed",
        "mypyc_unmodified",
        "mypyc_typed",
        "numba_unmodified",
    ]
    if py314_data is not None:
        trap_baselines.append("cpython_314")
    if pypy_data is not None:
        trap_baselines.append("pypy")

    # Pre-check which workloads even compile on each baseline (normal case)
    normal_compat: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in trap_baselines}
    for wl in workloads:
        normal_tcs = [tc for tc in wl.test_cases if tc.category == "normal"]
        norm_tc = normal_tcs[0] if normal_tcs else TestCase("bench_probe", "normal", wl.bench_args)
        expected_norm = _eval_safely(wl.fn, norm_tc.args)

        for bname in trap_baselines:
            if bname in ("cpython_314", "pypy"):
                normal_compat[bname][wl.name] = {"status": "ok", "detail": "supported natively"}
                continue
            fn = _get_callable(bname, wl.name)
            if fn is None:
                normal_compat[bname][wl.name] = {"status": "unsupported", "detail": "not implemented in typed rewrite"}
                continue
            actual_norm = _eval_safely(fn, norm_tc.args)
            outcome, detail = _classify_outcome(expected_norm, actual_norm)
            if outcome == "pass":
                extra = ""
                if bname == "pyblitz_boxed":
                    cf = pyblitz_compiled[wl.name]
                    extra = f"policy={cf.plan.gate_policy.value}, active_tiers={cf.verification.active_tiers}"
                normal_compat[bname][wl.name] = {"status": "ok", "detail": extra or "passed"}
            else:
                is_compile_err = isinstance(actual_norm, Exception) and (
                    "TypingError" in type(actual_norm).__name__
                    or "UnsupportedError" in type(actual_norm).__name__
                    or "LowerError" in type(actual_norm).__name__
                )
                normal_compat[bname][wl.name] = {
                    "status": "compile_error" if is_compile_err else "runtime_error",
                    "detail": detail,
                }

    # Evaluate every non-normal adversarial trap case across all trap_baselines
    trap_cases_report: list[dict[str, Any]] = []
    trap_counters: dict[str, dict[str, int]] = {
        b: {"total_traps": 0, "passed": 0, "silent_wrong_result": 0, "wrong_exception": 0, "compile_refused": 0, "crash": 0}
        for b in trap_baselines
    }

    for wl in workloads:
        for tc in wl.test_cases:
            if tc.category == "normal":
                continue
            expected, expected_post_args = _eval_safely_with_state(wl.fn, tc.args)
            is_inplace_mut = wl.name == "impure_scale_in_place"
            is_atomic_trap = is_inplace_mut and tc.name == "type_trap_atomic_partial_mutation"
            orig_xs = copy.deepcopy(tc.args[0]) if is_inplace_mut else None
            exp_repr = f"{type(expected).__name__}({str(expected)[:50]})" if isinstance(expected, Exception) else repr(expected)[:60]
            if is_inplace_mut and not isinstance(expected, Exception):
                exp_repr = f"{exp_repr}; xs={expected_post_args[0]!r}"
            case_row: dict[str, Any] = {
                "workload": wl.name,
                "trap_name": tc.name,
                "category": tc.category,
                "cpython_expected": exp_repr,
                "results": {},
            }
            ext_key = f"{wl.name}::{tc.name}"

            for bname in trap_baselines:
                trap_counters[bname]["total_traps"] += 1

                if bname == "cpython_312":
                    row_res: dict[str, Any] = {"outcome": "pass", "actual": exp_repr, "detail": "reference oracle"}
                    if is_atomic_trap:
                        post_xs = expected_post_args[0]
                        row_res["atomic_unmodified"] = bool(post_xs == orig_xs)
                        row_res["detail"] = (
                            "reference oracle (atomic: list unmodified)"
                            if post_xs == orig_xs
                            else f"reference oracle (sequential Python: half-mutated {post_xs!r})"
                        )
                    case_row["results"][bname] = row_res
                    trap_counters[bname]["passed"] += 1
                    continue

                if bname in ("cpython_314", "pypy"):
                    ext_src = py314_data if bname == "cpython_314" else pypy_data
                    assert ext_src is not None
                    row_res = {}
                    if ext_key in ext_src["traps"]:
                        ext_entry = ext_src["traps"][ext_key]
                        act = _decode_external_result(ext_entry)
                        outcome, detail = _classify_outcome(expected, act, rtol=tc.float_rtol, atol=tc.float_atol)
                        act_repr = f"{type(act).__name__}" if isinstance(act, Exception) else repr(act)[:60]
                        if is_inplace_mut and "post_xs" in ext_entry:
                            post_xs = ext_entry["post_xs"]
                            if is_atomic_trap and outcome == "pass":
                                row_res["atomic_unmodified"] = bool(post_xs == orig_xs)
                                detail = (
                                    "matched exception TypeError (atomic: list unmodified)"
                                    if post_xs == orig_xs
                                    else f"matched exception TypeError (sequential Python: half-mutated {post_xs!r})"
                                )
                            elif not isinstance(expected, Exception) and outcome == "pass":
                                mut_out, mut_det = _classify_outcome(
                                    expected_post_args[0], post_xs, rtol=tc.float_rtol, atol=tc.float_atol
                                )
                                act_repr = f"{act_repr}; xs={post_xs!r}"
                                if mut_out != "pass":
                                    outcome, detail = mut_out, f"in-place list mismatch: {mut_det}"
                    else:
                        outcome, detail, act_repr = "pass", "not in ext subset", exp_repr
                    row_res.update({"outcome": outcome, "actual": act_repr, "detail": detail})
                    case_row["results"][bname] = row_res
                    trap_counters[bname]["passed" if outcome == "pass" else outcome] += 1
                    continue

                # If baseline refused to even compile this function on normal input:
                if normal_compat[bname][wl.name]["status"] in ("compile_error", "unsupported"):
                    case_row["results"][bname] = {
                        "outcome": "compile_refused",
                        "actual": "N/A",
                        "detail": normal_compat[bname][wl.name]["detail"],
                    }
                    trap_counters[bname]["compile_refused"] += 1
                    continue

                fn = _get_callable(bname, wl.name)
                assert fn is not None
                actual, actual_post_args = _eval_safely_with_state(fn, tc.args)
                row_res = {}

                # Special check: Numba raising TypingError/UnsupportedError on a trap (e.g. 2**80)
                if isinstance(actual, Exception) and (
                    "TypingError" in type(actual).__name__ or "UnsupportedError" in type(actual).__name__
                ):
                    outcome = "compile_refused"
                    detail = f"{type(actual).__name__}: {str(actual).splitlines()[0][:100]}"
                    act_repr = type(actual).__name__
                else:
                    outcome, detail = _classify_outcome(expected, actual, rtol=tc.float_rtol, atol=tc.float_atol)
                    act_repr = (
                        f"{type(actual).__name__}({str(actual)[:45]})"
                        if isinstance(actual, Exception)
                        else repr(actual)[:60]
                    )
                    if is_inplace_mut:
                        post_xs = actual_post_args[0]
                        if is_atomic_trap and outcome == "pass":
                            is_unmodified = bool(post_xs == orig_xs)
                            row_res["atomic_unmodified"] = is_unmodified
                            if bname == "pyblitz_boxed":
                                if not is_unmodified:
                                    outcome = "silent_wrong_result"
                                    detail = f"atomic violation: list half-mutated to {post_xs!r}"
                                else:
                                    detail = "matched exception TypeError (atomic: list 100% unmodified)"
                            else:
                                detail = (
                                    "matched exception TypeError (atomic: list unmodified)"
                                    if is_unmodified
                                    else f"matched exception TypeError (sequential Python: half-mutated {post_xs!r})"
                                )
                        elif not isinstance(expected, Exception) and outcome == "pass":
                            mut_out, mut_det = _classify_outcome(
                                expected_post_args[0], post_xs, rtol=tc.float_rtol, atol=tc.float_atol
                            )
                            act_repr = f"{act_repr}; xs={post_xs!r}"
                            if mut_out != "pass":
                                outcome = mut_out
                                detail = f"in-place list mismatch: {mut_det}"

                row_res.update({"outcome": outcome, "actual": act_repr, "detail": detail})
                case_row["results"][bname] = row_res
                trap_counters[bname]["passed" if outcome == "pass" else outcome] += 1

            trap_cases_report.append(case_row)

    trap_summary: dict[str, Any] = {}
    for bname, cnt in trap_counters.items():
        tot = cnt["total_traps"]
        trap_summary[bname] = {
            **cnt,
            "soundness_rate_pct": round((cnt["passed"] / tot) * 100.0, 1) if tot > 0 else 100.0,
        }

    # =======================================================================
    # AXIS 1: Unmodified Compatibility Coverage
    # =======================================================================
    axis1: dict[str, Any] = {}
    total_wls = len(workloads)
    for bname in trap_baselines:
        per_wl = normal_compat[bname]
        passed_normal = sum(1 for v in per_wl.values() if v["status"] == "ok")
        # Workloads that passed BOTH normal AND every trap case for that workload
        passed_full = 0
        for wl in workloads:
            if per_wl[wl.name]["status"] != "ok":
                continue
            wl_traps = [r for r in trap_cases_report if r["workload"] == wl.name]
            if all(r["results"][bname]["outcome"] == "pass" for r in wl_traps):
                passed_full += 1
        axis1[bname] = {
            "total_workloads": total_wls,
            "requires_manual_rewrite": baselines_meta[bname]["requires_manual_rewrite"],
            "compiled_and_passed_normal": passed_normal,
            "passed_normal_and_all_traps": passed_full,
            "normal_compatibility_pct": round((passed_normal / total_wls) * 100.0, 1),
            "full_sound_compatibility_pct": round((passed_full / total_wls) * 100.0, 1),
            "per_workload": per_wl,
        }

    # =======================================================================
    # AXIS 2: Steady-State Speedup vs CPython 3.12 (Boxed AND Zero-Copy)
    # =======================================================================
    boxed_results: dict[str, Any] = {}
    boxed_speedups_by_baseline: dict[str, list[float]] = {b: [] for b in trap_baselines if b != "cpython_312"}

    # Compute-focused workloads for geometric mean (exclude trivial eval/4-elem mutation from compute geomean,
    # while still reporting them in per-workload boxed table!)
    compute_workloads = {
        "sum_squares_range",
        "int_cubic",
        "dot_product",
        "nbody_energy",
        "particle_kinetic_energy",
        "particle_pairwise_repulsion",
        "safe_div_sqrt",
        "mandelbrot_count",
        "float_bench",
        "monte_carlo_pi_lcg",
        "ascii_wordcount",
    }

    for wl in workloads:
        mut = wl.name == "impure_scale_in_place"
        cp_stats = _bench_stats(wl.fn, wl.bench_args, wl.bench_iters, samples=samples, mutate_args=mut)
        cp_ms = cp_stats["median_ms"]

        timings_ms: dict[str, float | None] = {"cpython_312": cp_ms}
        speedups: dict[str, float | None] = {"cpython_312": 1.0}
        details: dict[str, Any] = {"cpython_312": cp_stats}

        for bname in trap_baselines:
            if bname == "cpython_312":
                continue
            if bname in ("cpython_314", "pypy"):
                ext_src = py314_data if bname == "cpython_314" else pypy_data
                if ext_src and wl.name in ext_src["timings"]:
                    st = ext_src["timings"][wl.name]
                    med = st["median_ms"]
                    timings_ms[bname] = med
                    sp = round(cp_ms / med, 2) if med > 0 else None
                    speedups[bname] = sp
                    details[bname] = st
                    if sp is not None and wl.name in compute_workloads:
                        boxed_speedups_by_baseline[bname].append(sp)
                else:
                    timings_ms[bname] = None
                    speedups[bname] = None
                continue

            # For cython_typed on boxed list inputs, use the _list variant when available
            fn: Callable[..., Any] | None
            if bname == "cython_typed" and cy_typed.available and wl.name in ("dot_product", "nbody_energy"):
                fn = getattr(cy_typed.module, f"{wl.name}_list", None)
                ok_to_bench = fn is not None
            else:
                fn = _get_callable(bname, wl.name)
                ok_to_bench = fn is not None and normal_compat[bname][wl.name]["status"] == "ok"

            if not ok_to_bench or fn is None:
                timings_ms[bname] = None
                speedups[bname] = None
                details[bname] = {"status": normal_compat[bname][wl.name]["status"]}
                continue

            if bname == "pyblitz_boxed":
                pyblitz_compiled[wl.name].set_max_tier(3)
            st = _bench_stats(fn, wl.bench_args, wl.bench_iters, samples=samples, mutate_args=mut)
            med = st["median_ms"]
            timings_ms[bname] = med
            sp = round(cp_ms / med, 2) if med > 0 else None
            speedups[bname] = sp
            if bname == "pyblitz_boxed":
                cf = pyblitz_compiled[wl.name]
                cf.reset_stats()
                cf(*(copy.deepcopy(wl.bench_args) if mut else wl.bench_args))
                st["tier_stats"] = cf.stats()
            details[bname] = st
            if sp is not None and wl.name in compute_workloads:
                boxed_speedups_by_baseline[bname].append(sp)

        boxed_results[wl.name] = {
            "suite": wl.suite,
            "cpython_312_ms": cp_ms,
            "timings_ms": timings_ms,
            "speedups_vs_cpython": speedups,
            "details": details,
        }

    # --- Zero-Copy Steady-State Benchmarks ---
    zerocopy_results: dict[str, Any] = {}
    zc_speedups_by_baseline: dict[str, list[float]] = {
        "pyblitz_zerocopy": [],
        "hand_c": [],
        "numba_numpy": [],
        "cython_typed": [],
    }

    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None

    zc_specs: list[tuple[str, str, tuple[Any, ...], tuple[Any, ...] | None, int]] = []
    dot_wl = wl_by_name["dot_product"]
    dot_arrs = (array("d", dot_wl.bench_args[0]), array("d", dot_wl.bench_args[1]))
    dot_np = (np.array(dot_wl.bench_args[0], dtype=np.float64), np.array(dot_wl.bench_args[1], dtype=np.float64)) if np is not None else None
    zc_specs.append(("dot_product (array/ndarray)", "dot_product", dot_arrs, dot_np, 10 if quick else 60))

    nb_wl = wl_by_name["nbody_energy"]
    nb_arrs = tuple(array("d", x) for x in nb_wl.bench_args)
    nb_np = tuple(np.array(x, dtype=np.float64) for x in nb_wl.bench_args) if np is not None else None
    zc_specs.append((f"nbody_energy N={len(nb_wl.bench_args[0])} (1T SIMD)", "nbody_energy", nb_arrs, nb_np, 3 if quick else 20))

    if not quick:
        big_lists = tuple((x * 3)[:1000] for x in nb_wl.bench_args)
        big_arrs = tuple(array("d", x) for x in big_lists)
        big_np = tuple(np.array(x, dtype=np.float64) for x in big_lists) if np is not None else None
        zc_specs.append(("nbody_energy N=1000 (8-core SIMD)", "nbody_energy", big_arrs, big_np, 10))

    ke_wl = wl_by_name["particle_kinetic_energy"]
    ke_pr = PackedRecords.from_dicts(ke_wl.bench_args[0])
    zc_specs.append(("particle_kinetic_energy (SoA)", "particle_kinetic_energy", (ke_pr,), None, 10 if quick else 60))

    pr_wl = wl_by_name["particle_pairwise_repulsion"]
    pair_pr = PackedRecords.from_dicts(pr_wl.bench_args[0])
    zc_specs.append(("particle_pairwise_repulsion (SoA)", "particle_pairwise_repulsion", (pair_pr,), None, 3 if quick else 20))

    div_wl = wl_by_name["safe_div_sqrt"]
    div_arr = (array("d", div_wl.bench_args[0]),)
    div_np = (np.array(div_wl.bench_args[0], dtype=np.float64),) if np is not None else None
    zc_specs.append(("safe_div_sqrt (array/ndarray)", "safe_div_sqrt", div_arr, div_np, 10 if quick else 40))

    scale_wl = wl_by_name["impure_scale_in_place"]
    scale_arr = (array("d", scale_wl.bench_args[0]), scale_wl.bench_args[1])
    scale_np = (np.array(scale_wl.bench_args[0], dtype=np.float64), scale_wl.bench_args[1]) if np is not None else None
    zc_specs.append(
        (f"impure_scale_in_place N={len(scale_wl.bench_args[0])} (array)", "impure_scale_in_place", scale_arr, scale_np, 5 if quick else 40)
    )

    for label, fn_name, arr_args, np_args, zc_iters in zc_specs:
        mut_zc = fn_name == "impure_scale_in_place"
        # CPython 3.12 baseline on the same zero-copy container (or original list for N=1000)
        cp_iters = min(zc_iters, 3 if quick else 5)
        cp_st = _bench_stats(wl_by_name[fn_name].fn, arr_args, cp_iters, samples=min(samples, 3), mutate_args=mut_zc)
        cp_ms = cp_st["median_ms"]

        t_ms: dict[str, float | None] = {"cpython_312": cp_ms}
        sp: dict[str, float | None] = {"cpython_312": 1.0}
        det: dict[str, Any] = {"cpython_312": cp_st}

        # pyblitz zero-copy
        cf = pyblitz_compiled[fn_name]
        cf.set_max_tier(3)
        bp_st = _bench_stats(cf, arr_args, zc_iters, samples=samples, mutate_args=mut_zc)
        cf.reset_stats()
        cf(*(copy.deepcopy(arr_args) if mut_zc else arr_args))
        bp_st["tier_stats"] = cf.stats()
        t_ms["pyblitz_zerocopy"] = bp_st["median_ms"]
        sp["pyblitz_zerocopy"] = round(cp_ms / bp_st["median_ms"], 2) if bp_st["median_ms"] > 0 else None
        det["pyblitz_zerocopy"] = bp_st
        if sp["pyblitz_zerocopy"]:
            zc_speedups_by_baseline["pyblitz_zerocopy"].append(sp["pyblitz_zerocopy"])

        # Hand-written C
        if hasattr(hand_c_mod, fn_name):
            hc_st = _bench_stats(getattr(hand_c_mod, fn_name), arr_args, zc_iters, samples=samples, mutate_args=mut_zc)
            t_ms["hand_c"] = hc_st["median_ms"]
            sp["hand_c"] = round(cp_ms / hc_st["median_ms"], 2) if hc_st["median_ms"] > 0 else None
            det["hand_c"] = hc_st
            if sp["hand_c"]:
                zc_speedups_by_baseline["hand_c"].append(sp["hand_c"])
        else:
            t_ms["hand_c"] = None
            sp["hand_c"] = None

        # Numba + NumPy
        if numba_ok and np_args is not None and fn_name in nb_numpy:
            nb_st = _bench_stats(nb_numpy[fn_name], np_args, zc_iters, samples=samples, mutate_args=mut_zc)
            t_ms["numba_numpy"] = nb_st["median_ms"]
            sp["numba_numpy"] = round(cp_ms / nb_st["median_ms"], 2) if nb_st["median_ms"] > 0 else None
            det["numba_numpy"] = nb_st
            if sp["numba_numpy"]:
                zc_speedups_by_baseline["numba_numpy"].append(sp["numba_numpy"])
        else:
            t_ms["numba_numpy"] = None
            sp["numba_numpy"] = None

        # Cython typed (memoryview accepts array('d') directly!)
        if cy_typed.available and hasattr(cy_typed.module, fn_name) and fn_name not in ("particle_kinetic_energy", "particle_pairwise_repulsion"):
            ct_st = _bench_stats(getattr(cy_typed.module, fn_name), arr_args, zc_iters, samples=samples, mutate_args=mut_zc)
            t_ms["cython_typed"] = ct_st["median_ms"]
            sp["cython_typed"] = round(cp_ms / ct_st["median_ms"], 2) if ct_st["median_ms"] > 0 else None
            det["cython_typed"] = ct_st
            if sp["cython_typed"]:
                zc_speedups_by_baseline["cython_typed"].append(sp["cython_typed"])
        else:
            t_ms["cython_typed"] = None
            sp["cython_typed"] = None

        vs_hand_c = (
            round(t_ms["hand_c"] / t_ms["pyblitz_zerocopy"], 3)
            if (t_ms.get("hand_c") and t_ms.get("pyblitz_zerocopy") and t_ms["pyblitz_zerocopy"] > 0)
            else None
        )

        zerocopy_results[label] = {
            "workload": fn_name,
            "cpython_312_ms": cp_ms,
            "timings_ms": t_ms,
            "speedups_vs_cpython": sp,
            "pyblitz_vs_hand_c_ratio": vs_hand_c,
            "details": det,
        }

    # =======================================================================
    # AXIS 3: Cold Startup / Warmup Time
    # =======================================================================
    axis3 = measure_cold_startup(
        env_info=env_info,
        pyblitz_cache=pyblitz_cache,
        cy_unmod=cy_unmod,
        cy_typed=cy_typed,
        my_unmod=my_unmod,
        my_typed=my_typed,
        hand_c_so=hand_c_so,
        quick=quick,
    )

    report = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": quick,
        "environment": env_info,
        "baselines": baselines_meta,
        "axis1_compatibility": axis1,
        "axis2_steady_state": {
            "boxed": boxed_results,
            "zerocopy": zerocopy_results,
            "geomean_speedup_boxed_compute": {
                b: _geomean(vals) for b, vals in boxed_speedups_by_baseline.items()
            },
            "geomean_speedup_zerocopy": {
                b: _geomean(vals) for b, vals in zc_speedups_by_baseline.items()
            },
        },
        "axis3_startup_warmup": axis3,
        "axis4_adversarial_traps": {
            "summary": trap_summary,
            "cases": trap_cases_report,
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
