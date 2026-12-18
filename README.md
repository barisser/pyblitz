# pyblitz

**Make plain Python functions 100×–1,000× faster with one line of code — no C rewrites, no new syntax, and zero silent bugs.**

**[Read the Documentation](https://barisser.github.io/pyblitz/)** · **[Blog Post](https://barisser.github.io/pyblitz/blog/why-python-compilers-trade-speed-for-safety/)** · **[PyPI](https://pypi.org/project/pyblitz/)** · **[GitHub](https://github.com/barisser/pyblitz)**

![pyblitz live speedup demo](https://raw.githubusercontent.com/barisser/pyblitz/master/docs/assets/demo.gif)

## What is `pyblitz`?

Python is great for writing code quickly, but tight loops over numbers, lists, arrays, and text can be slow. **`pyblitz`** speeds up your ordinary Python functions automatically by compiling them behind the scenes into fast, multi-core native C code (using `clang`) and caching the compiled result on disk.

- **Keep writing normal Python:** Works on plain Python functions using `list`, `dict`, `array('d')`, `memoryview`, NumPy arrays, strings, and `math` — no Cython type syntax, no Numba rewrites, and no external runtime dependencies.
- **One line to get started:** Add `import pyblitz; pyblitz.auto()` at the top of your script, or put `@pyblitz.jit` on any slow function.
- **100% safe by design (zero silent bugs):** `pyblitz` checks your inputs before running fast native code. If your function ever receives something unexpected — huge arbitrary-precision integers, `NaN`/`Inf`, mixed types, custom subclasses, or a runtime error — it automatically falls back to standard Python so you always get the exact same answer or exception.
- **Full Python ecosystem compatibility:** Runs right inside regular CPython (3.11–3.14) alongside NumPy, PyTorch, pandas, and any pip package.

## Quick 30-Second Example

```bash
pip install pyblitz
```

*(Requires Python 3.11+ and `clang` — Xcode Command Line Tools on macOS, or `apt install clang python3-dev` on Linux.)*

Drop this at the top of your script — `pyblitz` automatically finds and speeds up eligible pure-Python loops while safely leaving everything else in standard Python:

```python
import pyblitz
pyblitz.auto()  # That's it! (Or as a single line: `import pyblitz.auto`)

def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

print(dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))  # Runs native multi-core C / SIMD!
```

Or speed up a single function explicitly with a decorator:

```python
import pyblitz

@pyblitz.jit
def sum_of_squares(n):
    total = 0
    for i in range(n):
        total += i * i
    return total

print(sum_of_squares(1_000_000))  # Native C speed on normal ints; safe Python fallback on huge ints!
```

Want to see the live speedup on your own machine right now (from a git clone)?

```bash
python3 examples/demo_speedup.py       # 8-kernel live speedup & soundness demo (~3s)
python3 examples/demo_big_primes.py    # 5-second big-primes showdown: CPython vs PyPy vs Numba vs Cython vs mypyc vs pyblitz
```

## How Does It Stay Both Fast and Safe?

Think of `pyblitz` as a **4-level safety net**. When you call a compiled function, it tries the fastest path first and cleanly steps down if an edge case appears:

1. **Tier 3 — Turbo Native:** Uses SIMD vector math, all your CPU cores, and zero-copy array access for maximum speed, then checks that the result is valid (no `NaN`/`Inf` surprises).
2. **Tier 2 — Strict Native:** Runs fast C code with exact IEEE-754 math and integer overflow checks.
3. **Tier 1 — Safe C-API:** Handles arbitrary-precision Python integers, mixed types, custom subclasses, and safe in-place updates.
4. **Tier 0 — Original Python:** Runs your untouched Python function if anything else is unusual.

```text
  call f(*args)  [METH_FASTCALL / METH_O C dispatcher]
    ├─► Tier 3 (Turbo Elided)       Hoisted entry gate · NEON/AVX SIMD · 8-core pthreads · zero-copy buffers
    │     └─► DEOPT / !isfinite / canary trip? ──┐
    ├─► Tier 2 (Gated Speculative)  ◄────────────┘  Strict IEEE-754 · CheckExact · __int128 / checked int64
    │     └─► DEOPT (overflow / subclass / div0)? ──┐
    ├─► Tier 1 (Conservative)       ◄───────────────┘  CPython C-API + Two-Phase Atomic In-Place Commit
    │     └─► unsupported protocol / exception? ──┐
    └─► Tier 0 (CPython Fallback)   ◄─────────────┘  Original untouched Python (100% compatibility)
```

*(Under the hood, `pyblitz` compiles verified C11 extensions locally via `clang -O3` and seals them into SHA-256 artifacts with zero AI or compiler dependencies required at runtime.)*

### Why Safety Ring-Fencing Wins

Every other Python accelerator gets stuck in one of three traps:

- **Play it safe → stay slow** *(unmodified Cython / mypyc)*: Without speculative ring-fencing, a compiler has to assume every `+` or `xs[i]` could see a 500-digit integer, a custom subclass, or a string — emitting generic CPython calls everywhere (`~1–2×` unless you rewrite with static C types).
- **Go fast → break Python or silently corrupt results** *(Numba `@njit`)*: Rejects large parts of Python (`TypingError` on `list[dict]`, dynamic helpers, mixed types) and silently wraps 64-bit integer overflows (`10` silent wrong answers in our 45-trap suite).
- **Replace the runtime → fight the ecosystem** *(PyPy)*: Fast on boxed single-threaded loops (`~14×`), but a separate runtime whose C-API emulation (`cpyext`) clashes with CPython wheels and stays single-threaded under the GIL.

Because `pyblitz` **ring-fences** its fast paths (exact type guards, pure-before-commit execution, `isfinite()` exit barriers, and automatic fallback down to original Python), it can optimize the common path far more aggressively without risking silent bugs:

- **Automatic multi-core parallelism** across your CPU cores (both on zero-copy buffers and safely on read-only plain `list[float]`).
- **Scoped SIMD & vector math** only inside ring-fenced Tier 3 kernels — if `NaN`/`±Inf` appears, it discards the result and transparently re-runs strict IEEE-754 Tier 2.
- **Same plain Python code for lists and zero-copy arrays:** Pass a `list[float]` for multi-core boxed streaming (~130–800×), or pass `array('d')`, `memoryview`, 1D NumPy arrays, or `PackedRecords` to the *exact same function* for zero-copy SIMD (~1,000–4,000×).
- **Honest scope:** Ring-fencing excels on **CPU-bound loops** (math, simulations, arrays, records, text scanning). I/O, network calls, and heavy OOP/framework glue simply stay untouched in standard CPython at zero risk.

### Works 100% Locally — No AI or API Keys Required

By default (`provider="offline"`), `pyblitz` makes **zero network calls and uses no AI or API keys**:

1. **AST Analysis:** Parses your Python function locally using Python's built-in `ast` module to detect loops, types, purity, and bounds.
2. **Deterministic Compiler Passes:** Translates the AST directly into C11 with pattern-matched SIMD, multi-core `pthread`, and bounds-hoisting passes.
3. **Local `clang -O3` Build & Cache:** Compiles a native `.so` extension on your machine and caches it in `.pyblitz_cache/`.
4. **Automatic Equivalence Verification:** Fuzz-tests every compiled tier against your original Python function (including edge cases like `0`, `NaN`, bigints, and subclasses) and disables any tier that disagrees.

An optional LLM backend (`--provider gemini|openai|ollama`) is available strictly opt-in (using your own `GEMINI_API_KEY`, `OPENAI_API_KEY`, or local Ollama) for experimental C99 synthesis — still protected by the exact same static vetoes and verifier.

---

## Why `pyblitz`?

| Property | CPython | PyPy | Numba (`@njit`) | Cython / mypyc (`.py`) | **`pyblitz` (AOT)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unmodified Python compatibility | 100% | 100% | Partial (`TypingError`) | 100% | **100%** |
| Full CPython C-API ecosystem (PyTorch/NumPy/wheels) | Yes | Slow `cpyext` | Yes | Yes | **Yes** |
| Cold startup / warmup | Low | Low | High (~370 ms JIT) | Low | **~8 ms (AOT)** |
| Adversarial trap soundness (45 traps: bigints, subclasses, NaN, partial mutation) | 45/45 | 45/45 | 19/45 (**10 silent bugs**) | 45/45 (unmod) | **45/45 (0 silent bugs)** |
| Boxed compute geomean vs CPython 3.12 | 1.0× | 13.8× | 8.9×* | 0.8–1.2× | **52.1×** |
| Zero-copy (`array('d')` / NumPy / `PackedRecords`) | 1.0× | — | 38–84× | 37–153× (typed) | **260× (up to 1,000×+)** |

*\*Numba fails to compile `list[dict]` kernels and undecorated helpers, and silently wraps `int64` overflows.*

---

<!-- PYBLITZ_METRICS_START -->
## Live Topline Metrics Scorecard

_Tracked automatically from [`benchmarks/baseline_gate.json`](benchmarks/baseline_gate.json) · Platform: `Darwin-arm64` · Python `3.14.6` · `12` CPU cores · 22 regression-gate benchmarks_

| Metric | Current Best | Details / Comparison |
| :--- | ---: | :--- |
| **Boxed Compute Geomean Speedup** | **374.1×** | 12 boxed gate kernels vs CPython · 13-kernel baseline suite: pyblitz 52.1×, PyPy 13.8×, Numba 8.85× |
| **Zero-Copy SIMD Geomean Speedup** | **399.3×** | 9 zero-copy gate kernels vs CPython · cross-compiler ZC suite: pyblitz 259.9×, Numba+NumPy 78.5×, Cython typed 80.2× |
| **Peak Multi-Core SIMD Speedup** | **2,748×** | `particle_ke_zc_soa_50k` (0.00844 ms vs 23.182 ms CPython) |
| **Peak Boxed Speedup** | **86,234×** | `sum_squares_range_boxed` (0.00013 ms vs 11.516 ms CPython) |
| **Zero-Copy Atomic In-Place (`array('d')`)** | **112.9×** | `impure_scale_zc_10k` (0.00659 ms vs 0.7443 ms CPython · Two-Phase Atomic T1) |
| **Direct C `METH_O` Scalar Dispatch Latency** | **38.0 ns** | `int_cubic_direct_ns` (vs 116 ns CPython · 3.06×) |
| **Soundness & Trap Pass Rate** | **100% (0 silent bugs)** | `14/14` PyPerformance kernels · `134/134` PyPerf traps · `45/45` baseline traps |
| **Automated Test Suite** | **196 passing** | Unit, safety, adversarial trap, AOT tamper & concurrency suite (`baseline_gate.json`) |

### Per-Kernel Current Best (`benchmarks/baseline_gate.json`)

| Benchmark | Category / Layout | pyblitz (ms) | CPython (ms) | Speedup vs CPython |
| :--- | :--- | ---: | ---: | ---: |
| `ascii_wordcount_188kb` | Boxed (ASCII Text Scan) | 0.00676 | 7.864 | **1,163×** |
| `conv1d_unequal_zc` | Zero-Copy (Unequal-Len `array('d')`) | 0.0126 | 7.899 | **628.2×** |
| `dot_product_boxed_100k` | Boxed (`list[float]` 4× Unrolled) | 0.0377 | 4.884 | **129.4×** |
| `dot_product_zc_100k` | Zero-Copy (PEP 3118 `array('d')`) | 0.00554 | 7.926 | **1,431×** |
| `float_bench_boxed` | Boxed (Transcendental Float) | 0.0643 | 23.877 | **371.5×** |
| `impure_scale_boxed_10k` | Boxed (Atomic In-Place T1) | 0.1311 | 0.3129 | **2.39×** |
| `impure_scale_zc_10k` | Zero-Copy (Atomic In-Place T1) | 0.00659 | 0.7443 | **112.9×** |
| `int_cubic_direct_ns` | Direct Scalar (`METH_O`) | 0.00004 | 0.00012 | **3.06×** |
| `log_sum_exp_boxed` | Boxed (Neg-Index / Reverse Range) | 0.0402 | 10.553 | **262.6×** |
| `log_sum_exp_zc` | Zero-Copy (PEP 3118 `array('d')`) | 0.0256 | 15.256 | **596.5×** |
| `mandelbrot_count_boxed` | Boxed (Escape-Time Loop) | 0.0180 | 9.715 | **539.8×** |
| `monte_carlo_pi_lcg_boxed` | Boxed (Integer LCG Loop) | 0.0114 | 42.722 | **3,736×** |
| `mt_4threads_16x_dot_zc` | Zero-Copy (4-Thread `array('d')`) | 0.7413 | 126.82 | **171.1×** |
| `nbody_energy_boxed_350` | Boxed (O(N²) `list[float]`) | 0.0174 | 14.279 | **822.7×** |
| `nbody_energy_zc_1000_8core` | Zero-Copy (8-Core SIMD `array('d')`) | 0.0599 | 143.22 | **2,392×** |
| `particle_ke_zc_soa_50k` | Zero-Copy (`PackedRecords` SoA) | 0.00844 | 23.182 | **2,748×** |
| `particle_pairwise_boxed_300` | Boxed (`list[dict]` Records) | 0.0210 | 14.111 | **672.2×** |
| `saxpy_list_boxed` | Boxed (List-Producing `list[float]`) | 1.972 | 6.279 | **3.18×** |
| `saxpy_list_zc` | Zero-Copy (List-Producing `array('d')`) | 1.703 | 8.855 | **5.20×** |
| `spectral_norm_AtAv_boxed` | Boxed (Helper Inlining) | 0.0186 | 13.029 | **700.3×** |
| `spectral_norm_AtAv_zc` | Zero-Copy (PEP 3118 `array('d')`) | 0.0188 | 13.688 | **729.2×** |
| `sum_squares_range_boxed` | Boxed (Int Range / Closed-Form) | 0.00013 | 11.516 | **86,234×** |

_To refresh after an optimization: `python3 -m pyblitz check --update-baseline && python3 scripts/update_readme_metrics.py`._
<!-- PYBLITZ_METRICS_END -->

---

## Quickstart: How to Use `pyblitz`

### Prerequisites
- **Python 3.11+** (tested on Python 3.12 and 3.14, macOS `arm64` and Linux)
- **`clang`** with Python development headers (`python3-dev` on Linux; Xcode Command Line Tools on macOS)
- **Zero Python runtime dependencies** (pure stdlib!)

### 1. Install
```bash
pip install pyblitz
```
*(Or install the latest development branch from GitHub: `pip install git+https://github.com/barisser/pyblitz.git`)*

For local development from a clone:
```bash
git clone https://github.com/barisser/pyblitz.git
cd pyblitz
pip install -e .
```
Verify the CLI works:
```bash
pyblitz --version
pyblitz --help
# or via module entrypoint:
python3 -m pyblitz --help
```

---

### 2. Dead-Simple 1-Line Acceleration (Zero Config!)

Add **one line** at the top of your script or app — `pyblitz` automatically discovers and compiles eligible pure-Python functions in your imported user modules and `__main__` (while safely skipping stdlib, `site-packages`, and dynamic/unsafe functions):

```python
import pyblitz
pyblitz.auto()  # That's it — pure Python loops auto-accelerate! (Or: `import pyblitz.auto`)

def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

print(dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))  # Runs native C / SIMD!
```

Prefer explicit control? Use any of the concise top-level helpers:

```python
import pyblitz

# Option A: Decorator on specific hot functions (concise alias for @spec_compile)
@pyblitz.jit  # or @pyblitz.jit(lazy=True)
def sum_squares(n):
    total = 0
    for i in range(n):
        total += i * i
    return total

# Option B: Accelerate all eligible functions in the current module (or a target module/function)
pyblitz.accelerate()            # accelerates caller's module globals in-place
pyblitz.accelerate(my_module)   # accelerates an already-imported module in-place
fast_fn = pyblitz.accelerate(plain_fn)

# Option C: Programmatic toggle for imported user modules + __main__
pyblitz.enable(include=["my_app*"], exclude=["my_app.tests*"], lazy=True, verbose=False)
# ... import & run your modules ...
print(pyblitz.status())         # accelerated functions & active tiers
print(pyblitz.stats())          # live tier hits, zero-copy hits, deopts
pyblitz.disable()               # cleanly restores original Python functions & hooks
```

Runtime environment controls work out of the box:
- `PYBLITZ_DISABLE_NATIVE=1`: instant kill-switch (turns `pyblitz.auto` / `enable()` into a pure-Python no-op).
- `PYBLITZ_AUTO_VERBOSE=1`: prints a concise summary of auto-accelerated functions.
- Local script runner with wall-clock comparison: `pyblitz run examples/text_scan.py`.

---

### 3. Production Workflow: Sealed AOT Build → Normal Python `import`

For production deployments where you want **no AI, no `clang`, and 0 ms JIT warmup**, compile any Python module **once** (locally or in CI) into a drop-in importable Python package:

```bash
# 1. Build a drop-in compiled module (runs static analysis, clang -O3, and auto-fuzz verification):
pyblitz build examples/physics_sim.py --as-module -o dist/ --canary 100

# 2. Inspect the sealed manifest, active tiers, fuzz pass counts, and SHA-256 hashes:
pyblitz inspect dist/physics_sim
```

Now import and use it like any regular Python module:

```python
# Run with: PYTHONPATH=dist python3 your_app.py
import physics_sim

result = physics_sim.main()
print("Result:", result)
print("Load status:", physics_sim.__pyblitz_status__())
print("Telemetry:", physics_sim.__pyblitz_stats__())
```

#### Production Runtime Controls (No Code Changes Required)
- **Emergency pure-Python kill-switch:** Force 100% Tier 0 CPython immediately if you ever suspect a native issue:
  ```bash
  PYBLITZ_DISABLE_NATIVE=1 PYTHONPATH=dist python3 -c "import physics_sim; print(physics_sim.main())"
  ```
- **Runtime canary self-healing:** Shadow-check Tier 3 against strict Tier 2/0 every `N` calls. If any divergence is ever observed, `pyblitz` returns the safe reference value on that call and permanently latches Tier 3 off:
  ```bash
  PYBLITZ_CANARY=500 PYTHONPATH=dist python3 your_app.py
  ```
- **Tamper & platform protection:** Every `.so` binary and `_original.py` is SHA-256 verified against `manifest.json` on import. Missing, incompatible-arch, or tampered `.so` files automatically fall back to Tier 0 Python.

Omit `--as-module` to emit a standalone runnable script bundle with `run_artifact.py`:

```bash
pyblitz build examples/physics_sim.py -o dist/physics_sim_app --canary 100
python3 dist/physics_sim_app/run_artifact.py
```

#### Export Standalone C11 Code (Zero `pyblitz` Dependency!)
Want to use `pyblitz` locally to design, optimize, and auto-fuzz C extensions for an existing repository **without adding `pyblitz` as a dependency**? Export a clean, single-file `<Python.h>` C extension directly:

```bash
pyblitz export-c examples/text_scan.py -o _text_fast.c --emit-wrapper --emit-setup
```

The emitted `_text_fast.c` contains zero `pyblitz` symbols, `<pthread.h>`, `<stdatomic.h>`, or runtime dependencies, preserves all `CheckExact`/overflow/`isfinite()` safety guards, guards all compiler-specific pragmas/intrinsics/`__int128` behind portable C11 fallbacks for **Clang, GCC, and Windows MSVC** (64-bit & 32-bit), and returns `NotImplemented` on unsupported edge cases so a 3-line pure-Python wrapper can fall back seamlessly. By default `export-c` verifies the exported `.c` file twice under strict C11 warnings + trapping UBSan (`-fsanitize=undefined -fsanitize-trap=undefined`): once natively and once with `-DFAST_PORTABLE_FALLBACK -DFAST_NO_INT128` to exercise the MSVC/32-bit code paths. Pass `--parallel` for POSIX pthreads, or `--functions fn1,fn2` to export a subset.

---

### 4. Unlock Maximum C/SIMD Speed with Zero-Copy Layouts

The **exact same plain Python function** runs both boxed (`list`, `list[dict]`) and zero-copy (`array('d')`, `memoryview`, NumPy 1D arrays, `PackedRecords`):

```python
from array import array
import pyblitz
from pyblitz import PackedRecords

@pyblitz.jit
def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

# Plain list -> boxed 4-way unrolled path (~15-28x over CPython)
dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])

# Zero-copy array('d') -> raw double* NEON/AVX SIMD (~200-300x over CPython, ~1.0x Hand-C!)
dot_product(array("d", [1.0, 2.0, 3.0]), array("d", [4.0, 5.0, 6.0]))

# Dict-as-struct records -> PackedRecords SoA (~800x over CPython, 100% CPython-compatible!)
@pyblitz.jit
def kinetic_energy(particles):
    total = 0.0
    for p in particles:
        vx, vy, vz = p["vx"], p["vy"], p["vz"]
        total += 0.5 * p["mass"] * (vx * vx + vy * vy + vz * vz)
    return total

records = PackedRecords.from_dicts([
    {"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0},
    {"vx": -1.5, "vy": 0.5, "vz": 0.0, "mass": 4.0},
])
print(kinetic_energy(records))
```

---

### 5. Using Live LLMs (Gemini, OpenAI, Local Ollama)

By default, `pyblitz` uses its deterministic `offline` static planner (zero API keys, zero network calls). To use a live LLM planner (and optional Tier 3 C99 kernel synthesis + compiler/verifier self-repair loop):

```bash
# Google Gemini
GEMINI_API_KEY=... pyblitz build examples/physics_sim.py --as-module -o dist/ --provider gemini

# OpenAI-compatible API
OPENAI_API_KEY=... pyblitz run examples/physics_sim.py --provider openai --model gpt-4o-mini

# Local Ollama
pyblitz run examples/physics_sim.py --provider ollama --model qwen2.5-coder:7b
```

Every LLM proposal is treated as **untrusted**: hard static safety vetoes, subprocess crash-isolated verification, adversarial fuzzing, and runtime gates guarantee an overconfident or hallucinating LLM can never silently corrupt outputs.

---

## Per-Commit Regression Checks & PR Metric Tracking

Every commit and pull request can verify soundness, tests, and topline speed automatically:

```bash
# 1. One-time setup: enable per-commit soundness + speed checks (.githooks/pre-commit):
pyblitz install-hooks
# (Set PYBLITZ_FULL_PRECOMMIT=1 to run the full unittest suite on every commit.)

# 2. Run the full regression gate locally (tests + 14-kernel soundness + speed benchmarks):
python3 -m pyblitz check

# 3. Fast soundness + speed loop while iterating (~4-15s):
python3 -m pyblitz check --skip-tests

# 4. After landing an optimization, refresh the baseline snapshot AND README topline metrics for your PR diff:
python3 -m pyblitz check --update-baseline && python3 scripts/update_readme_metrics.py

# 5. Verify README metrics are fresh (enforced in CI):
python3 scripts/update_readme_metrics.py --check
```

GitHub Actions CI automatically runs the full unit suite, executes `pyblitz check --skip-tests --markdown-summary ...` to publish a live benchmark & soundness scorecard in `$GITHUB_STEP_SUMMARY`, and verifies `scripts/update_readme_metrics.py --check`.

---

## Benchmarks, Paper & Soundness Documentation

- **Formal Soundness & Threat Model:** [`docs/SOUNDNESS.md`](docs/SOUNDNESS.md)
- **Technical Report & LaTeX Manuscript:** [`paper/pyblitz_technical_report.md`](paper/pyblitz_technical_report.md) · [`paper/pyblitz.tex`](paper/pyblitz.tex)
- **Contributor Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Notes for AI Coding Agents:** [`AGENTS.md`](AGENTS.md)

### Reproducible Benchmark Suites
```bash
# Quick built-in benchmark & Hand-Written C parity suite:
python3 -m pyblitz bench

# 14-kernel PyPerformance / scientific suite (writes benchmarks/results_pyblitz.json):
python3 -m benchmarks.pyperf_suite

# 4-way LLM grounding + self-repair ablation (writes benchmarks/results_llm_ablation.json):
python3 -m benchmarks.llm_ablation

# Cross-compiler baselines vs CPython, PyPy, Cython, mypyc, Numba, Hand-C:
python3 -m benchmarks.run_baselines

# Regenerate Markdown & LaTeX tables from JSON results:
python3 paper/generate_tables.py --format both
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Contributions welcome; please read [`CONTRIBUTING.md`](CONTRIBUTING.md).
