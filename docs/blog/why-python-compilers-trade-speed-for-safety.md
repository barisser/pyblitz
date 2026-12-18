# Why Python Compilers Trade Speed for Safety (and How We Built One That Doesn't)

You write a five-line Python loop:

```python
def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total
```

It is readable, works on lists or arrays, and takes 4.88 ms on 100,000 floats in CPython 3.14. Compiled to native C, that same function takes 38 µs on a plain list (129× faster) and 5.5 µs on an `array('d')` (1,431× faster than CPython's 7.93 ms).

Every Python developer eventually hits this wall and reaches for a compiler. Today, that leaves you with three frustrating options.

## The Three Frustrating Options Today

We benchmarked 13 unmodified Python workloads and 45 edge-case traps (Apple M2 Max, Python 3.12) across Cython, mypyc, Numba, and PyPy. Each forces a painful trade-off.

### 1. Unmodified Cython and mypyc: safe, stuck near 1×

Compile plain `.py` files with Cython or mypyc and all 45 traps pass. Speed barely budges: unmodified Cython hit a 1.17× boxed geometric mean, and unmodified mypyc hit 0.79×.

Without runtime speculation, an AOT compiler has to assume any `+` or `a[i]` could hit a bigint, custom subclass, or string, so it emits generic CPython C-API calls everywhere. Going fast means rewriting with `cdef` types and memoryviews, which drops Python's safety net (typed Cython hit 8 silent wrong results and 13 wrong exceptions across our 45 traps).

### 2. Numba `@njit`: fast, until it silently lies or refuses to compile

Numba compiles numeric loops via LLVM and flies on NumPy arrays, but two problems show up immediately on plain Python.

First, it rejects dynamic containers. Unmodified `@njit` compiled only 9 of our 13 workloads, throwing `TypingError` on `list[dict]` kernels and undecorated Python helpers.

Second, it assumes 64-bit integers never overflow and ignores subclasses. Consider this four-line loop:

```python
def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total
```

Call `sum_squares_range(2**32, 10)`. Both arguments fit inside `int64`. Python returns `184467441123642573085`; Numba silently wraps in 64-bit arithmetic and returns `386547056925` (off by `10 * 2**64`). Pass `2**60` and the same wraparound happens. Across our 45 traps, Numba passed 19 and produced **10 silent wrong results**, including ignoring `WeirdInt`/`WeirdFloat` subclasses and returning `nan` where Python raises `ValueError` on `math.sqrt(-1.0)`.

### 3. PyPy: solid 13.8×, wrong ecosystem

PyPy hit a 13.8× boxed geometric mean across our 13 workloads with 45/45 traps passing and zero silent bugs. The catch is leaving CPython: C extensions like NumPy, PyTorch, and pandas go through `cpyext` emulation (bringing compatibility friction and call overhead), and execution stays single-threaded under its GIL.

## Fencing Off the Fast Path

The idea behind `pyblitz` is simple: stay inside CPython, put a fence around the fast C code, and bail out whenever an assumption fails.

Each compiled function lives in a CPython C extension with a four-tier fallback ladder:

```text
call f(*args)
  -> Tier 3 (Turbo):   Hoisted guards, SIMD, multi-core pthreads, zero-copy buffers
       on deopt / NaN ->
  -> Tier 2 (Strict):  Exact type checks, strict IEEE-754, checked int64 overflow
       on deopt / overflow ->
  -> Tier 1 (C-API):   Native CPython C-API + two-phase atomic in-place commit
       on unsupported case ->
  -> Tier 0 (Python):  Your original untouched Python function
```

Here is what happens at runtime on `sum_squares_range` and `dot_product`:

- **Normal call:** Entry guards check exact built-in types (`PyLong_CheckExact`, `PyFloat_CheckExact`, `PyList_CheckExact`, never `Py*_Check`). In `sum_squares_range`, an entry `__int128` interval check proves `i * i` and `total` stay inside `int64_t`, letting `clang` fold the loop safely in Tier 2. In `dot_product`, Tier 3 streams `list[float]` across CPU cores using 4-way unrolled C loops, or reads raw `double *` memory directly on `array('d')`, `memoryview`, or 1D NumPy arrays.
- **Huge integer (`2**80` or `2**32`):** Passing `2**80` fails the `int64` entry check (`DEOPT_OVERFLOW`). Passing `2**32` fails the `__int128` headroom proof, runs the checked loop (`__builtin_*_overflow`), catches overflow on the first iteration, and hands off cleanly to Tier 1/0 for exact bigint math.
- **Non-finite floats (`NaN` or `±Inf`):** Tier 3 uses scoped fast math (`#pragma clang fp reassociate(on) contract(fast)`, never global `-ffast-math`) for NEON/AVX2 SIMD. Outside that kernel, an `isfinite()` exit barrier catches any `NaN` or `±Inf`, discards the speculative result, and re-runs strict IEEE-754 Tier 2/0.
- **Custom subclass (`WeirdInt(5)` or `WeirdFloat(2.0)`):** `CheckExact` rejects it on entry (`DEOPT_TYPE`), so Tier 1/0 runs your overridden `__add__` or `__mul__`.

Mutating loops like `scale_in_place` (`xs[i] = xs[i] * factor`) need one more guarantee. Speculative Tiers 2 and 3 refuse impure functions outright because half-written memory cannot be rolled back after a deopt. Instead, Tier 1 runs a two-phase atomic commit: phase one validates every element and computes all outputs into a scratch buffer without touching `xs`; phase two writes everything at once (pre-allocating every `PyFloat` first for lists, or a single `memcpy` for writable `array('d')`, running 112.9× faster than CPython). If a `"trap"` string sits halfway through `xs`, Python raises `TypeError` with zero slots modified.

On call sites that repeatedly trigger deopts, an adaptive circuit breaker skips the speculative tier for 64 calls after 4 consecutive misses so guard checks never thrash.

## Wait: How Does It Work Without AI?

By default, `pyblitz` runs 100% locally with zero AI, zero API keys, and zero network calls. A deterministic pure-Python compiler parses your function via `inspect` and `ast`, checks purity and loop bounds, and emits C11 with targeted passes (multi-core reductions, GIL-held read-only `PyList` streaming, SIMD math and ASCII scans, `O(log k)` jump-ahead LCGs, and bit-exact SIMD Mandelbrot loops). Local `clang -O3` compiles the result into `.pyblitz_cache/`, and an automatic differential fuzzer tests every native tier against Python on edge cases, `NaN`, bigints, and subclasses, disabling any tier that disagrees. (An optional BYO-key or local Ollama LLM mode exists as an experimental side option for custom C99 synthesis, bound by the same static vetoes and verifier.)

## A Real War Story: 63 Spinning Threads vs. One `PyCapsule`

On macOS arm64, waking sleeping `pthread` workers with `pthread_cond_broadcast` costs 20 to 25 µs. When a compiled kernel finishes in 15 µs, wakeup overhead swamps the computation. In our second optimization round, we switched to a spin-then-park pool: workers spin briefly with `yield`/`pause` before parking, cutting dispatch latency to a couple of microseconds.

Single-kernel benchmarks flew. Then we ran the full multi-kernel suite, and pipelines got 2× to 3× *slower*.

Profiling exposed the mistake immediately. `pyblitz` compiles each function into its own `.so` extension. On an 8-performance-core Apple M2 Max, every parallel `.so` spawned its own 7-thread spin pool. Running 9 compiled functions in sequence meant 9 × 7 = 63 threads spinning at once, fighting over 8 physical P-cores while the next kernel tried to execute. Multi-threaded Python callers ran into the same contention.

Two fixes (~70 lines of C) solved it:

1. **One process-wide pool via `PyCapsule`:** The first parallel `.so` registers its pool dispatcher pointer in a `PyCapsule` on `sys._pyblitz_shared_spin_pool_v1`. Every later `.so` loads that capsule in `PyInit_*` and shares the same 7 workers.
2. **500 µs contention auto-yield:** Dispatch uses non-blocking `pthread_mutex_trylock`. If another Python thread holds the pool, the caller sets an atomic quiet window (`_par_quiet_until_us = now + 500 µs`) and runs sequentially; idle workers see the flag, skip spinning, and park immediately on `pthread_cond_wait`.

The contention vanished. Across our 22-benchmark gate (Python 3.14.6), the boxed geometric mean jumped from 196.5× to **374.1×**, zero-copy rose from 227.6× to **399.3×** (peaking at 2,748× on `PackedRecords` kinetic energy and 3,736× on Monte Carlo pi), and 4-thread `dot_product` hit **171.1×**, with 196/196 unit tests and 134/134 PyPerformance traps passing.

## Where Not to Use `pyblitz`

- **Requires `clang` at compile time** (Xcode Command Line Tools on macOS; `clang` + `python3-dev` on Linux). Pre-built AOT packages (`pyblitz build --as-module`) deploy without `clang` or `pyblitz`.
- **CPU-bound loops only:** `pyblitz` targets math, arrays, simulations, and text scans. I/O, web endpoints, database calls, and heavy OOP glue stay in standard Python (Tier 0).
- **Single-call micro-helpers:** Functions without loops (like `int_cubic(x)`) hit CPython's call floor (38 ns vs. 116 ns, ~3.1×).
- **Bit-exact float sums:** Tier 3 reassociates additions across SIMD lanes and threads while catching `NaN`/`±Inf`. Clamp to Tier 2 (`set_max_tier(2)`) for bit-exact sequential IEEE-754 order.

## Try It in 30 Seconds

Install from PyPI (Python 3.11+, zero runtime dependencies):

```bash
pip install pyblitz
```

Drop one line at the top of a script with numeric or text loops:

```python
import pyblitz
pyblitz.auto()  # compiles eligible functions and caches .so files in .pyblitz_cache/
```

Or decorate one function with `@pyblitz.jit` and call `fn.stats()` to see Tier 3 hits, zero-copy SIMD dispatches, multi-core runs, and deopts.

- [Getting Started](../getting-started.md) (installation, `@pyblitz.jit`, `array('d')`, `PackedRecords`)
- [How It Works](../how-it-works.md) (4-tier architecture and AOT caching)
- [Benchmarks](../benchmarks.md) (full per-kernel table and Cython/Numba/PyPy comparisons)
- [Safety & Soundness](../SOUNDNESS.md) (formal threat model and deopt guarantees)
- Source code and issues on [GitHub (`barisser/pyblitz`)](https://github.com/barisser/pyblitz)
