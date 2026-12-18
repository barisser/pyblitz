# pyblitz

**Make plain Python functions 100×–1,000× faster with one line of code — no C rewrites, no new syntax, and zero silent bugs.**

![pyblitz live speedup demo](assets/demo.gif)

## What is `pyblitz`?

Python is easy to write, but loops over numbers, lists, arrays, and text can be slow. **`pyblitz`** automatically compiles your normal Python functions behind the scenes into fast, multi-core native C code (using `clang`) and caches the compiled result on disk.

- **Zero rewrites:** Keep writing ordinary Python (`list`, `dict`, `array('d')`, `memoryview`, NumPy arrays, strings, and `math`) — no Cython syntax, no Numba rewrites, and zero Python runtime dependencies.
- **Dead-simple 1-line setup:** Drop `import pyblitz; pyblitz.auto()` at the top of your script, or put `@pyblitz.jit` on a single function.
- **100% safe by design (safety ring-fencing):** Every fast native path is ring-fenced with entry guards, pure-before-commit execution, and exit checks. That safety net lets `pyblitz` aggressively apply multi-core parallelism and SIMD on the common path while automatically falling back to standard Python on huge integers, `NaN`/`Inf`, mixed types, custom subclasses, or runtime errors — **zero silent bugs**.
- **100% local & offline by default:** Powered by a deterministic Python AST-to-C11 compiler + your local `clang -O3`. **No AI, no API keys, and zero network calls** are used by default (an optional BYO-key/Ollama LLM mode exists only if you explicitly opt in).
- **Full CPython compatibility:** Works right inside standard CPython (3.11–3.14) alongside NumPy, PyTorch, pandas, and any pip package.

---

## 30-Second Quickstart

Install from PyPI:

```bash
pip install pyblitz
```

*(Requires Python 3.11+ and `clang` — Xcode Command Line Tools on macOS, or `sudo apt install clang python3-dev` on Linux.)*

### Option 1: Automatic Mode (1 Line)

```python
import pyblitz
pyblitz.auto()  # Or as a single line: `import pyblitz.auto`

def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

print(dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))  # Runs native multi-core C / SIMD!
```

### Option 2: Explicit Decorator

```python
import pyblitz

@pyblitz.jit
def sum_of_squares(n):
    total = 0
    for i in range(n):
        total += i * i
    return total

print(sum_of_squares(1_000_000))  # Native C on normal ints; safe fallback on huge ints!
```

---

## Headline Numbers

Measured on Darwin-arm64 (Apple Silicon, 12 cores, Python 3.14.6) across the 22-benchmark regression gate:

| Metric | Current Best | Details |
| :--- | ---: | :--- |
| **Plain Python (`list`/`dict`/int) Geomean** | **374.1×** | 12 boxed workloads vs CPython |
| **Zero-Copy (`array('d')`/SoA) Geomean** | **399.3×** | 9 zero-copy workloads vs CPython |
| **Peak Multi-Core SIMD** | **2,748×** | `particle_ke_zc_soa_50k` (`PackedRecords` SoA) |
| **Peak Boxed Speedup** | **86,234×** | `sum_squares_range_boxed` |
| **Soundness & Adversarial Traps** | **100% (0 silent bugs)** | `14/14` PyPerf kernels · `134/134` PyPerf traps · `45/45` baseline traps |
| **Automated Tests** | **196 passing** | Unit, safety, concurrency, packaging, and adversarial trap tests |

---

## Where to Go Next

- **[Getting Started](getting-started.md)** — Installation, `pyblitz.auto()`, `@pyblitz.jit`, zero-copy arrays, and telemetry.
- **[How It Works](how-it-works.md)** — Plain-English guide to the 4-tier safety net and AOT caching.
- **[API & CLI Reference](api-and-cli.md)** — Full Python API and `pyblitz` command-line tools.
- **[Benchmarks](benchmarks.md)** — Per-kernel timings and comparisons against PyPy, Numba, Cython, and mypyc.
- **[Safety & Soundness](SOUNDNESS.md)** — Formal guarantees, deoptimization model, and trap coverage.
- **[Blog: Why Python Compilers Trade Speed for Safety](blog/why-python-compilers-trade-speed-for-safety.md)** — Engineering deep dive on Cython/Numba/PyPy trade-offs, safety ring-fencing, and our shared spin-pool war story.
