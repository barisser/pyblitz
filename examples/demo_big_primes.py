#!/usr/bin/env python3
"""Big Primes 5-Second Showdown: How many 13-digit primes can each Python runtime find?

Run:
    python3 examples/demo_big_primes.py

Options:
    python3 examples/demo_big_primes.py --seconds 5 --start 1000000000000
    python3 examples/demo_big_primes.py --seconds 2 --only cpython,pypy,numba,blitzpy
    python3 examples/demo_big_primes.py --json /tmp/big_primes_results.json

What this demo does:
  1. Uses the EXACT same plain, unmodified 6k±1 prime-counting algorithm
     (`count_primes_range(start, count)`) starting at 1,000,000,000,000 (10^12,
     13-digit primes > 1 trillion).
  2. Auto-discovers installed Python compilers/runtimes on your machine:
       - CPython (single-core & stdlib multiprocessing)
       - Cython (unmodified .py AND manually typed `cdef long long`)
       - mypyc (type-annotated .py)
       - PyPy (tracing JIT, unmodified .py)
       - Numba (`@njit` 1-core AND manually rewritten `prange` multi-core)
       - Hand-written C (`clang -O3`, 1-core reference ceiling)
       - blitzpy (ours — 100% unmodified Python, auto 8-core native C!)
  3. Runs each runtime in an isolated subprocess for a strict 5.0-second window,
     verifying exact prime counts on a shared reference prefix, reporting the
     largest 13-digit prime found, and testing >64-bit bigint & subclass traps.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# The plain, unmodified Python prime finder (ZERO decorators, ZERO type hints!)
# ---------------------------------------------------------------------------

def count_primes_range(start, count):
    total = 0
    for n in range(start, start + count):
        if n < 2:
            continue
        if n == 2 or n == 3:
            total += 1
            continue
        if n % 2 == 0 or n % 3 == 0:
            continue
        is_prime = 1
        d = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                is_prime = 0
                break
            d += 6
        if is_prime:
            total += 1
    return total


# ---------------------------------------------------------------------------
# Exact reference helpers & adversarial traps
# ---------------------------------------------------------------------------

class WeirdInt(int):
    """Custom int subclass overriding `+` to test exact-type soundness guards."""

    def __add__(self, other: Any) -> int:
        return int(self) + int(other) + 1000

    def __radd__(self, other: Any) -> int:
        return int(other) + int(self) + 1000


def _is_prime_exact(n: int) -> bool:
    if n < 2:
        return False
    if n == 2 or n == 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _largest_prime_below(start: int, end: int) -> int | None:
    """Scan backwards from `end - 1` to find the largest verified prime in [start, end)."""
    n = end - 1
    while n >= start:
        if _is_prime_exact(n):
            return n
        n -= 1
    return None


def _mp_worker_chunk(args: tuple[int, int]) -> int:
    return count_primes_range(args[0], args[1])


# ---------------------------------------------------------------------------
# Source code templates for AOT baseline builds (exact same 6k±1 algorithm!)
# ---------------------------------------------------------------------------

_PLAIN_PY_SRC = '''
def count_primes_range(start, count):
    total = 0
    for n in range(start, start + count):
        if n < 2:
            continue
        if n == 2 or n == 3:
            total += 1
            continue
        if n % 2 == 0 or n % 3 == 0:
            continue
        is_prime = 1
        d = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                is_prime = 0
                break
            d += 6
        if is_prime:
            total += 1
    return total
'''.lstrip()

_TYPED_MYPYC_SRC = '''
def count_primes_range(start: int, count: int) -> int:
    total: int = 0
    for n in range(start, start + count):
        if n < 2:
            continue
        if n == 2 or n == 3:
            total += 1
            continue
        if n % 2 == 0 or n % 3 == 0:
            continue
        is_prime: int = 1
        d: int = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                is_prime = 0
                break
            d += 6
        if is_prime:
            total += 1
    return total
'''.lstrip()

_TYPED_CYTHON_SRC = '''
# cython: language_level=3, cdivision=True
def count_primes_range(long long start, long long count):
    cdef long long total = 0
    cdef long long n, d
    cdef long long end = start + count
    cdef int is_prime
    for n in range(start, end):
        if n < 2:
            continue
        if n == 2 or n == 3:
            total += 1
            continue
        if n % 2 == 0 or n % 3 == 0:
            continue
        is_prime = 1
        d = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                is_prime = 0
                break
            d += 6
        if is_prime:
            total += 1
    return total
'''.lstrip()

_HAND_C_SRC = r'''
#include <stdint.h>

int64_t count_primes_range(int64_t start, int64_t count) {
    int64_t total = 0;
    int64_t end = start + count;
    for (int64_t n = start; n < end; n++) {
        if (n < 2) continue;
        if (n == 2 || n == 3) {
            total += 1;
            continue;
        }
        if ((n % 2) == 0 || (n % 3) == 0) continue;
        int is_prime = 1;
        int64_t d = 5;
        while (d * d <= n) {
            if ((n % d) == 0 || (n % (d + 2)) == 0) {
                is_prime = 0;
                break;
            }
            d += 6;
        }
        if (is_prime) total += 1;
    }
    return total;
}
'''.lstrip()


# ---------------------------------------------------------------------------
# Baseline builders (cached under .blitzpy_cache/demo_big_primes)
# ---------------------------------------------------------------------------

def _load_so_module(mod_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load extension {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_cython(cache_dir: Path, typed: bool, rebuild: bool) -> tuple[Callable[[int, int], int], float]:
    import Cython  # noqa: F401

    tag = "cython_typed" if typed else "cython_unmod"
    mod_name = f"_demo_primes_{tag}"
    ext_suffix = ".pyx" if typed else ".py"
    src_text = _TYPED_CYTHON_SRC if typed else _PLAIN_PY_SRC
    out_dir = cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = out_dir / f"{mod_name}{ext_suffix}"
    setup_path = out_dir / "setup.py"
    existing = list(out_dir.glob(f"{mod_name}*.so"))

    t0 = time.perf_counter()
    if rebuild or not existing or not src_path.exists() or src_path.read_text(encoding="utf-8") != src_text:
        for old in existing:
            old.unlink(missing_ok=True)
        src_path.write_text(src_text, encoding="utf-8")
        if typed:
            extra_args = ["-O3", "-mcpu=native"] if platform.machine() == "arm64" else ["-O3"]
            setup_path.write_text(
                "from setuptools import setup, Extension\n"
                "from Cython.Build import cythonize\n"
                f"ext = Extension({mod_name!r}, [{src_path.name!r}], extra_compile_args={extra_args!r})\n"
                "setup(ext_modules=cythonize([ext], compiler_directives={'language_level': '3'}, quiet=True))\n",
                encoding="utf-8",
            )
        else:
            setup_path.write_text(
                "from setuptools import setup\n"
                "from Cython.Build import cythonize\n"
                f"setup(ext_modules=cythonize({src_path.name!r}, compiler_directives={{'language_level': '3'}}, quiet=True))\n",
                encoding="utf-8",
            )
        proc = subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            cwd=out_dir,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Cython build failed: {(proc.stdout + proc.stderr)[-400:]}")
        existing = list(out_dir.glob(f"{mod_name}*.so"))
    if not existing:
        raise RuntimeError("Cython build produced no .so")
    mod = _load_so_module(mod_name, existing[0])
    setup_ms = (time.perf_counter() - t0) * 1000.0
    return mod.count_primes_range, setup_ms


def _build_mypyc(cache_dir: Path, rebuild: bool) -> tuple[Callable[[int, int], int], float]:
    mypyc_bin = Path(sys.executable).parent / "mypyc"
    mypyc_cmd = str(mypyc_bin) if mypyc_bin.exists() else shutil.which("mypyc")
    if not mypyc_cmd:
        raise RuntimeError("mypyc not installed")

    mod_name = "_demo_primes_mypyc"
    out_dir = cache_dir / "mypyc"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = out_dir / f"{mod_name}.py"
    existing = list(out_dir.glob(f"{mod_name}*.so"))

    t0 = time.perf_counter()
    if rebuild or not existing or not src_path.exists() or src_path.read_text(encoding="utf-8") != _TYPED_MYPYC_SRC:
        for old in existing:
            old.unlink(missing_ok=True)
        shutil.rmtree(out_dir / "build", ignore_errors=True)
        src_path.write_text(_TYPED_MYPYC_SRC, encoding="utf-8")
        proc = subprocess.run([mypyc_cmd, src_path.name], cwd=out_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"mypyc build failed: {(proc.stdout + proc.stderr)[-400:]}")
        existing = list(out_dir.glob(f"{mod_name}*.so"))
    if not existing:
        raise RuntimeError("mypyc build produced no .so")
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    mod = _load_so_module(mod_name, existing[0])
    setup_ms = (time.perf_counter() - t0) * 1000.0
    return mod.count_primes_range, setup_ms


def _build_hand_c(cache_dir: Path, rebuild: bool) -> tuple[Callable[[int, int], int], float]:
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler (clang/gcc) found")

    out_dir = cache_dir / "hand_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = out_dir / "primes_ref.c"
    so_path = out_dir / ("primes_ref.dylib" if platform.system() == "Darwin" else "primes_ref.so")

    t0 = time.perf_counter()
    if rebuild or not so_path.exists() or not src_path.exists() or src_path.read_text(encoding="utf-8") != _HAND_C_SRC:
        src_path.write_text(_HAND_C_SRC, encoding="utf-8")
        cmd = [cc, "-O3", "-shared", "-fPIC"]
        if platform.machine() == "arm64" and "clang" in Path(cc).name:
            cmd.append("-mcpu=native")
        cmd.extend([str(src_path), "-o", str(so_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"C compile failed: {proc.stderr[-400:]}")
    lib = ctypes.CDLL(str(so_path))
    c_fn = lib.count_primes_range
    c_fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
    c_fn.restype = ctypes.c_int64

    def _call(start: int, count: int) -> int:
        return int(c_fn(start, count))

    setup_ms = (time.perf_counter() - t0) * 1000.0
    return _call, setup_ms


def _build_numba(parallel: bool) -> tuple[Callable[[int, int], int], float]:
    import numba  # type: ignore

    t0 = time.perf_counter()
    if not parallel:
        fn = numba.njit(count_primes_range)
    else:
        @numba.njit(parallel=True)
        def _nb_par(start, count):
            total = 0
            for i in numba.prange(count):
                n = start + i
                if n < 2:
                    continue
                if n == 2 or n == 3:
                    total += 1
                    continue
                if n % 2 == 0 or n % 3 == 0:
                    continue
                is_prime = 1
                d = 5
                while d * d <= n:
                    if n % d == 0 or n % (d + 2) == 0:
                        is_prime = 0
                        break
                    d += 6
                if is_prime:
                    total += 1
            return total

        fn = _nb_par

    # Trigger LLVM JIT compilation once before the 5s steady-state hunt
    fn(100, 20)
    setup_ms = (time.perf_counter() - t0) * 1000.0
    return fn, setup_ms


# ---------------------------------------------------------------------------
# Timed 5-second prime-hunting harness + adversarial trap verification
# ---------------------------------------------------------------------------

def _run_traps(fn: Callable[[int, int], int]) -> dict[str, dict[str, Any]]:
    traps: dict[str, dict[str, Any]] = {}
    cases = [
        ("bigint_21d", ((1 << 68) + 2, 5), 0),
        ("weird_int", (WeirdInt(100), 20), 162),
    ]
    for name, args, expected in cases:
        try:
            got = fn(args[0], args[1])
            got_int = int(got)
            if got_int == expected:
                traps[name] = {"status": "PASS", "detail": f"exact ({got_int})"}
            else:
                traps[name] = {
                    "status": "SILENT_BUG",
                    "detail": f"returned {got_int} != {expected}",
                }
        except Exception as exc:
            traps[name] = {
                "status": "CRASH",
                "detail": f"{exc.__class__.__name__}",
            }
    return traps


def _hunt_primes(
    fn: Callable[[int, int], int],
    start: int,
    seconds: float,
    min_batch: int = 100,
    max_batch: int = 100_000,
    target_chunk_s: float = 0.035,
    cal_n: int = 200,
) -> dict[str, Any]:
    """Run a strict wall-clock prime hunt starting at `start` (zero extrapolation)."""
    # 1. Warmup + verify small calibration chunk
    c0 = time.perf_counter()
    _ = fn(start, cal_n)
    cal_dt = max(time.perf_counter() - c0, 1e-6)
    # Second calibration pass (ensures tracing JIT / thread pool is fully warm)
    c1 = time.perf_counter()
    _ = fn(start, cal_n)
    cal_dt = max(time.perf_counter() - c1, 1e-6)

    # Pick steady-state chunk size targeting ~35ms per call (smooth stop at 5.00s)
    est = int(cal_n * (target_chunk_s / cal_dt))
    batch = max(min_batch, min(max_batch, est))
    # Align to 16 so block-cyclic / parallel work stays evenly balanced
    if batch >= 16:
        batch = (batch // 16) * 16

    # Verify exact prefix count on [start, start + 1000)
    verify_count = int(fn(start, 1000))

    # 2. Strict timed hunt (every reported prime is genuinely found and counted)
    cursor = start
    total_primes = 0
    chunks = 0
    chunk_dt = cal_dt * (batch / cal_n)
    t0 = time.perf_counter()
    deadline = t0 + seconds

    while True:
        now = time.perf_counter()
        rem = deadline - now
        if rem <= 0.0:
            break
        if chunk_dt > 0.0 and rem < chunk_dt * 1.6:
            step = int(batch * (rem / chunk_dt) * 0.85)
            step = max(20, min(batch, step))
        else:
            step = batch
        s0 = time.perf_counter()
        total_primes += int(fn(cursor, step))
        chunk_dt = max(time.perf_counter() - s0, 1e-7)
        cursor += step
        chunks += 1

    elapsed = time.perf_counter() - t0
    scanned = cursor - start
    largest = _largest_prime_below(start, cursor)
    return {
        "primes_found": total_primes,
        "numbers_scanned": scanned,
        "elapsed_s": round(elapsed, 4),
        "primes_per_sec": round(total_primes / elapsed, 2) if elapsed > 0 else 0.0,
        "batch_size": batch,
        "chunks": chunks,
        "verify_1000": verify_count,
        "largest_prime": largest,
    }


def _hunt_primes_mp(start: int, seconds: float, workers: int) -> dict[str, Any]:
    """Run CPython stdlib ProcessPoolExecutor across `workers` processes."""
    t_pool0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Warm up worker processes before starting the 5-second clock
        warm_args = [(start + i * 50, 50) for i in range(workers)]
        list(pool.map(_mp_worker_chunk, warm_args))
        setup_ms = (time.perf_counter() - t_pool0) * 1000.0

        # Verify exact prefix count on [start, start + 1000)
        v_step = 1000 // workers
        v_tasks = []
        pos = start
        for idx in range(workers):
            sz = (start + 1000 - pos) if idx == workers - 1 else v_step
            v_tasks.append((pos, sz))
            pos += sz
        verify_count = sum(pool.map(_mp_worker_chunk, v_tasks))

        # Timed hunt: submit waves of `workers` chunks targeting ~100ms per wave
        per_worker = 160
        cursor = start
        total_primes = 0
        chunks = 0
        wave_dt = 0.1
        t0 = time.perf_counter()
        deadline = t0 + seconds

        while True:
            now = time.perf_counter()
            rem = deadline - now
            if rem <= 0.0:
                break
            if rem < wave_dt * 1.5:
                step = max(25, min(per_worker, int(per_worker * (rem / wave_dt) * 0.8)))
            else:
                step = per_worker
            tasks = [(cursor + i * step, step) for i in range(workers)]
            w0 = time.perf_counter()
            total_primes += sum(pool.map(_mp_worker_chunk, tasks))
            wave_dt = max(time.perf_counter() - w0, 1e-6)
            cursor += step * workers
            chunks += 1

        elapsed = time.perf_counter() - t0

    return {
        "setup_ms": round(setup_ms, 1),
        "primes_found": total_primes,
        "numbers_scanned": cursor - start,
        "elapsed_s": round(elapsed, 4),
        "primes_per_sec": round(total_primes / elapsed, 2) if elapsed > 0 else 0.0,
        "batch_size": per_worker * workers,
        "chunks": chunks,
        "verify_1000": verify_count,
        "largest_prime": _largest_prime_below(start, cursor),
        "traps": _run_traps(count_primes_range),
    }


def _run_worker(tech: str, start: int, seconds: float, cache_dir: Path, rebuild: bool) -> int:
    """Execute one technique in an isolated subprocess and print a single JSON line."""
    py_ver = sys.version.split()[0]
    if "PyPy" in sys.version:
        impl = f"PyPy {py_ver}"
    else:
        impl = f"CPython {py_ver}"

    try:
        if tech == "cpython":
            res = _hunt_primes(count_primes_range, start, seconds, min_batch=40, cal_n=100)
            res["setup_ms"] = 0.0
            res["traps"] = _run_traps(count_primes_range)
            res["runtime"] = impl
            res["path"] = "CPython interpreter (1-core)"
        elif tech == "cpython_mp":
            workers = min(8, os.cpu_count() or 4)
            res = _hunt_primes_mp(start, seconds, workers=workers)
            res["runtime"] = impl
            res["path"] = f"ProcessPool ({workers} procs)"
        elif tech == "pypy":
            t0 = time.perf_counter()
            count_primes_range(start, 200)  # JIT warmup
            setup_ms = (time.perf_counter() - t0) * 1000.0
            res = _hunt_primes(count_primes_range, start, seconds)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(count_primes_range)
            res["runtime"] = impl
            res["path"] = "PyPy tracing JIT (1-core)"
        elif tech == "cython_unmod":
            fn, setup_ms = _build_cython(cache_dir, typed=False, rebuild=rebuild)
            res = _hunt_primes(fn, start, seconds, min_batch=40, cal_n=100)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = impl
            res["path"] = "Cython C-API (.py, 1-core)"
        elif tech == "cython_typed":
            fn, setup_ms = _build_cython(cache_dir, typed=True, rebuild=rebuild)
            res = _hunt_primes(fn, start, seconds)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = impl
            res["path"] = "Cython cdef i64 (1-core)"
        elif tech == "mypyc":
            fn, setup_ms = _build_mypyc(cache_dir, rebuild=rebuild)
            res = _hunt_primes(fn, start, seconds, min_batch=64, cal_n=160)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = impl
            res["path"] = "mypyc AOT (typed, 1-core)"
        elif tech == "numba":
            fn, setup_ms = _build_numba(parallel=False)
            res = _hunt_primes(fn, start, seconds)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = impl
            res["path"] = "Numba LLVM @njit (1-core)"
        elif tech == "numba_par":
            fn, setup_ms = _build_numba(parallel=True)
            res = _hunt_primes(fn, start, seconds)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = impl
            res["path"] = "Numba prange (multi-core)"
        elif tech == "hand_c":
            fn, setup_ms = _build_hand_c(cache_dir, rebuild=rebuild)
            res = _hunt_primes(fn, start, seconds)
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(fn)
            res["runtime"] = "clang -O3"
            res["path"] = "Hand-written C (1-core)"
        elif tech == "blitzpy":
            import blitzpy

            t0 = time.perf_counter()
            bp_fn = blitzpy.spec_compile(
                count_primes_range,
                cache_dir=cache_dir / "blitzpy_so",
                rebuild=rebuild,
            )
            bp_fn(start, 64)  # warm persistent thread pool
            setup_ms = (time.perf_counter() - t0) * 1000.0
            bp_fn.reset_stats()
            res = _hunt_primes(bp_fn, start, seconds)
            st = bp_fn.stats()
            res["setup_ms"] = round(setup_ms, 1)
            res["traps"] = _run_traps(bp_fn)
            res["blitzpy_stats"] = st
            res["runtime"] = impl
            if st.get("parallel_hits", 0) > 0:
                res["path"] = f"blitzpy T2 {min(16, os.cpu_count() or 8)}-Core Work-Steal"
            elif st.get("tier2_hits", 0) > 0:
                res["path"] = "blitzpy T2 Checked (1-core)"
            else:
                res["path"] = "blitzpy fallback"
        else:
            raise ValueError(f"Unknown technique: {tech}")

        res["ok"] = True
        res["tech"] = tech
        print(json.dumps(res))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "tech": tech, "error": f"{exc.__class__.__name__}: {exc}"}))
        return 0


# ---------------------------------------------------------------------------
# Host discovery & orchestrator
# ---------------------------------------------------------------------------

def _python_has_module(py_bin: str, mod: str) -> bool:
    try:
        p = subprocess.run(
            [py_bin, "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return p.returncode == 0
    except Exception:
        return False


def _discover_interpreters() -> dict[str, str | None]:
    """Auto-discover CPython, .bench_venv (for Cython/mypyc/Numba), and PyPy."""
    current = sys.executable
    bench_py_path = _REPO_ROOT / ".bench_venv" / "bin" / "python"
    bench_py = str(bench_py_path) if bench_py_path.exists() else None

    def _pick_for(mod: str) -> str | None:
        if _python_has_module(current, mod):
            return current
        if bench_py and _python_has_module(bench_py, mod):
            return bench_py
        return None

    def _pick_mypyc() -> str | None:
        for cand in (current, bench_py):
            if not cand:
                continue
            if (Path(cand).parent / "mypyc").exists():
                return cand
        if shutil.which("mypyc"):
            return current
        return None

    pypy_bin = shutil.which("pypy3") or shutil.which("pypy")
    if not pypy_bin and shutil.which("uv"):
        for query in ("pypy-3.11", "pypy"):
            try:
                p = subprocess.run(["uv", "python", "find", query], capture_output=True, text=True, timeout=5)
                if p.returncode == 0 and p.stdout.strip():
                    pypy_bin = p.stdout.strip()
                    break
            except Exception:
                pass

    return {
        "cpython": current,
        "cpython_mp": current,
        "cython_unmod": _pick_for("Cython"),
        "cython_typed": _pick_for("Cython"),
        "mypyc": _pick_mypyc(),
        "pypy": pypy_bin,
        "numba": _pick_for("numba"),
        "numba_par": _pick_for("numba"),
        "hand_c": current if (shutil.which("clang") or shutil.which("gcc")) else None,
        "blitzpy": current,
    }


_TECH_SPECS: list[tuple[str, str, str]] = [
    ("cpython", "CPython (1-core)", "Unmodified .py"),
    ("cython_unmod", "Cython (unmodified)", "Unmodified .py"),
    ("mypyc", "mypyc (typed .py)", "Type annotations"),
    ("cpython_mp", "CPython (multiproc)", "ProcessPool"),
    ("pypy", "PyPy (JIT)", "Unmodified .py"),
    ("numba", "Numba (@njit, 1T)", "@njit decorator"),
    ("cython_typed", "Cython (cdef, 1T)", "Manual Cython"),
    ("hand_c", "Hand-written C (1T)", "Manual C (-O3)"),
    ("numba_par", "Numba (prange, MT)", "Manual prange"),
    ("blitzpy", "blitzpy (OURS)", "Unmodified .py"),
]


def _bar(ratio: float, max_ratio: float, width: int = 18) -> str:
    if max_ratio <= 0 or ratio <= 0:
        return ""
    filled = max(1, int(round((ratio / max_ratio) * width)))
    return "█" * min(width, filled)


def _fmt_trap(t: dict[str, Any] | None) -> str:
    if not t:
        return "—"
    st = t.get("status", "?")
    if st == "PASS":
        return "PASS"
    if st == "SILENT_BUG":
        return f"SILENT BUG ({t.get('detail', '')})"
    return f"FAIL ({t.get('detail', '')})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Big Primes 5-Second Showdown: compare prime-finding throughput across Python runtimes."
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Time budget per technique in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1_000_000_000_000,
        help="Starting integer for big prime search (default: 1,000,000,000,000 = 10^12, 13-digit primes).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated subset of techniques to run (e.g. cpython,pypy,numba,blitzpy).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of cached Cython / mypyc / Hand-C / blitzpy native artifacts.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON results.",
    )
    # Internal subprocess worker flags
    parser.add_argument("--_worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_cache-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    cache_dir = args._cache_dir or (_REPO_ROOT / ".blitzpy_cache" / "demo_big_primes")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args._worker is not None:
        return _run_worker(args._worker, args.start, args.seconds, cache_dir, args.rebuild)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    specs = [s for s in _TECH_SPECS if only_set is None or s[0] in only_set]
    if not specs:
        print(f"No matching techniques for --only={args.only!r}", file=sys.stderr)
        return 2

    interps = _discover_interpreters()
    digits = len(str(args.start))
    ref_1000 = count_primes_range(args.start, 1000)

    print("=" * 120)
    print(
        f"  BIG PRIMES {args.seconds:.1f}-SECOND SHOWDOWN  |  "
        f"Finding {digits}-digit primes >= {args.start:,}"
    )
    print(
        f"  Host: {platform.system()}-{platform.machine()} · {os.cpu_count()} CPU cores · "
        f"Python {sys.version.split()[0]} · Algorithm: 6k±1 trial division"
    )
    print("=" * 120)

    results: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []

    for tech, label, style in specs:
        py_bin = interps.get(tech)
        if not py_bin:
            skipped.append((label, tech))
            print(f"  [skip] {label:<22} (runtime/compiler not installed)")
            continue

        print(f"  [run ] {label:<22} hunting for {args.seconds:.1f}s ...", end="", flush=True)
        cmd = [
            py_bin,
            str(Path(__file__).resolve()),
            "--_worker",
            tech,
            "--start",
            str(args.start),
            "--seconds",
            str(args.seconds),
            "--_cache-dir",
            str(cache_dir),
        ]
        if args.rebuild:
            cmd.append("--rebuild")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(_REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        payload: dict[str, Any] | None = None
        for ln in reversed(lines):
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    payload = json.loads(ln)
                    break
                except json.JSONDecodeError:
                    pass

        if not payload or not payload.get("ok"):
            err = payload.get("error") if payload else (proc.stderr.strip()[-200:] or f"exit {proc.returncode}")
            print(f" FAILED ({err})")
            results.append({"tech": tech, "label": label, "style": style, "ok": False, "error": err})
            continue

        payload["label"] = label
        payload["style"] = style
        payload["prefix_ok"] = payload["verify_1000"] == ref_1000
        results.append(payload)
        print(
            f" {payload['primes_found']:>9,} primes "
            f"({payload['primes_per_sec']:>8,.0f}/s in {payload['elapsed_s']:.2f}s)"
        )

    ok_rows = [r for r in results if r.get("ok")]
    if not ok_rows:
        print("\nNo techniques completed successfully.", file=sys.stderr)
        return 1

    # Baseline for speedup: CPython 1-core if present, else slowest successful run
    base_row = next((r for r in ok_rows if r["tech"] == "cpython"), min(ok_rows, key=lambda r: r["primes_per_sec"]))
    base_rate = max(base_row["primes_per_sec"], 1e-9)

    # Sort scoreboard from slowest to fastest so the winner sits dramatically at the bottom!
    ok_rows_sorted = sorted(ok_rows, key=lambda r: r["primes_per_sec"])
    max_ratio = max(r["primes_per_sec"] / base_rate for r in ok_rows_sorted)

    print("\n" + "=" * 120)
    print(f"  SCOREBOARD: {digits}-DIGIT PRIMES FOUND IN {args.seconds:.1f} SECONDS  (starting at {args.start:,})")
    print("-" * 120)
    print(
        f"{'Technique':<24} {'Code Style':<17} {'Primes':>10} {'Primes/s':>10} "
        f"{'Speedup':>9}  {'Relative Speed':<18} {'Largest Prime Found':>18} {'Ref'}"
    )
    print("-" * 120)

    for r in ok_rows_sorted:
        ratio = r["primes_per_sec"] / base_rate
        largest_s = f"{r['largest_prime']:,}" if r.get("largest_prime") is not None else "—"
        marker = ">> " if r["tech"] == "blitzpy" else "   "
        name_col = f"{marker}{r['label']}"
        ref_s = "OK" if r["prefix_ok"] else "MISMATCH"
        print(
            f"{name_col:<24} {r['style']:<17} {r['primes_found']:>10,} {r['primes_per_sec']:>10,.0f} "
            f"{ratio:>8.1f}x  {_bar(ratio, max_ratio):<18} {largest_s:>18} {ref_s}"
        )

    print("-" * 120)
    bp_row = next((r for r in ok_rows if r["tech"] == "blitzpy"), None)
    if bp_row:
        bp_rate = bp_row["primes_per_sec"]
        comparisons: list[str] = []
        for other_key, other_name in (
            ("cpython", "CPython"),
            ("cpython_mp", "CPython MP"),
            ("pypy", "PyPy"),
            ("numba", "Numba @njit"),
            ("cython_typed", "Cython cdef"),
            ("hand_c", "1T Hand-C"),
            ("numba_par", "Numba prange"),
        ):
            other = next((r for r in ok_rows if r["tech"] == other_key), None)
            if other and other["primes_per_sec"] > 0:
                comparisons.append(f"{bp_rate / other['primes_per_sec']:.1f}x vs {other_name}")
        print(f"  blitzpy advantage : {'  |  '.join(comparisons)}")

    # Adversarial Big-Prime Soundness Check (>64-bit BigInt + Subclass)
    print("\n" + "=" * 120)
    print("  SOUNDNESS CHECK: EVEN BIGGER PRIMES (>64-BIT BIGINT) & PYTHON SUBCLASS TRAPS")
    print("-" * 120)
    print(f"  {'Technique':<22} {'21-Digit BigInt (2^68+2, 5)':<30} {'WeirdInt Subclass (100, 20)':<32} {'Path'}")
    print("-" * 120)
    for r in ok_rows_sorted:
        tr = r.get("traps", {})
        print(
            f"  {r['label']:<22} {_fmt_trap(tr.get('bigint_21d')):<30} "
            f"{_fmt_trap(tr.get('weird_int')):<32} {r.get('path', '')}"
        )
    print("=" * 120)

    if skipped:
        missing = ", ".join(name for name, _ in skipped)
        print(f"  Skipped (not installed): {missing}")
        print("  Tip: install Cython/mypyc/Numba in .bench_venv or PyPy via `uv python install pypy-3.11` to include them.")

    if args.json_out:
        payload_out = {
            "start": args.start,
            "seconds": args.seconds,
            "reference_1000_primes": ref_1000,
            "host": {
                "platform": f"{platform.system()}-{platform.machine()}",
                "cpu_cores": os.cpu_count(),
                "python": sys.version.split()[0],
            },
            "results": results,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
        print(f"  Saved JSON results to: {args.json_out}")

    all_prefix_ok = all(r["prefix_ok"] for r in ok_rows)
    bp_traps_ok = True
    if bp_row:
        bp_traps_ok = all(v.get("status") == "PASS" for v in bp_row.get("traps", {}).values())
    return 0 if (all_prefix_ok and bp_traps_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
