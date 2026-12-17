# blitzpy

**Soundness-preserving, AI-guided multi-tier speculative AOT compiler for Python.**

`blitzpy` compiles plain, unmodified Python functions into SIMD + multi-core CPython C extensions (`clang -O3`) that match or beat hand-written C — sealed into deterministic, SHA-256-verified artifacts with **zero AI and zero compiler dependencies at runtime**, and **automatic fallback to safer tiers** if any runtime assumption fails.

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

---

## Why `blitzpy`?

| Property | CPython | PyPy | Numba (`@njit`) | Cython / mypyc (`.py`) | **`blitzpy` (AOT)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unmodified Python compatibility | 100% | 100% | Partial (`TypingError`) | 100% | **100%** |
| Full CPython C-API ecosystem (PyTorch/NumPy/wheels) | Yes | Slow `cpyext` | Yes | Yes | **Yes** |
| Cold startup / warmup | Low | Low | High (~370 ms JIT) | Low | **~8 ms (AOT)** |
| Adversarial trap soundness (45 traps: bigints, subclasses, NaN, partial mutation) | 45/45 | 45/45 | 19/45 (**10 silent bugs**) | 45/45 (unmod) | **45/45 (0 silent bugs)** |
| Boxed compute geomean vs CPython 3.12 | 1.0× | 13.8× | 9.3×* | 0.8–1.2× | **52.1×** |
| Zero-copy (`array('d')` / NumPy / `PackedRecords`) | 1.0× | — | 38–84× | 37–153× (typed) | **260× (up to 1,000×+)** |

*\*Numba fails to compile `list[dict]` kernels and undecorated helpers, and silently wraps `int64` overflows.*

---

## Quickstart: How to Use `blitzpy`

### Prerequisites
- **Python 3.11+** (tested on Python 3.12 and 3.14, macOS `arm64` and Linux)
- **`clang`** with Python development headers (`python3-dev` on Linux; Xcode Command Line Tools on macOS)
- **Zero Python runtime dependencies** (pure stdlib!)

### 1. Install
```bash
git clone https://github.com/barisser/blitzpy.git
cd blitzpy
pip install --no-build-isolation -e .
```
Verify the CLI works:
```bash
python3 -m blitzpy --help
# or if installed on PATH:
blitzpy --help
```

---

### 2. Recommended Production Workflow: AOT Build → Normal Python `import`

Compile any Python module **once** (locally or in CI) into a drop-in importable Python package:

```bash
# 1. Build a drop-in compiled module (runs static analysis, clang -O3, and auto-fuzz verification):
blitzpy build examples/physics_sim.py --as-module -o dist/ --canary 100

# 2. Inspect the sealed manifest, active tiers, fuzz pass counts, and SHA-256 hashes:
blitzpy inspect dist/physics_sim
```

Now import and use it like any regular Python module — **no AI, no `clang`, 0 ms JIT warmup**:

```python
# Run with: PYTHONPATH=dist python3 your_app.py
import physics_sim

result = physics_sim.main()
print("Result:", result)
print("Load status:", physics_sim.__blitzpy_status__())
print("Telemetry:", physics_sim.__blitzpy_stats__())
```

#### Production Runtime Controls (No Code Changes Required)
- **Emergency pure-Python kill-switch:** Force 100% Tier 0 CPython immediately if you ever suspect a native issue:
  ```bash
  BLITZPY_DISABLE_NATIVE=1 PYTHONPATH=dist python3 -c "import physics_sim; print(physics_sim.main())"
  ```
- **Runtime canary self-healing:** Shadow-check Tier 3 against strict Tier 2/0 every `N` calls. If any divergence is ever observed, `blitzpy` returns the safe reference value on that call and permanently latches Tier 3 off:
  ```bash
  BLITZPY_CANARY=500 PYTHONPATH=dist python3 your_app.py
  ```
- **Tamper & platform protection:** Every `.so` binary and `_original.py` is SHA-256 verified against `manifest.json` on import. Missing, incompatible-arch, or tampered `.so` files automatically fall back to Tier 0 Python.

---

### 3. Standalone Script Bundle (For Batch Jobs / CLIs)

Omit `--as-module` to emit a self-contained runnable folder with `run_artifact.py`:

```bash
blitzpy build examples/physics_sim.py -o dist/physics_sim_app --canary 100
python3 dist/physics_sim_app/run_artifact.py
```

---

### 4. Local Development: Cached `run` and `@spec_compile`

While iterating locally, skip the manual build step:

```bash
# Compile eligible functions (disk-cached by AST hash) and compare wall-clock vs CPython:
blitzpy run examples/text_scan.py
```

Or accelerate specific functions inside an existing codebase with `@spec_compile`:

```python
from blitzpy import spec_compile

@spec_compile  # or @spec_compile(lazy=True)
def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

print(dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))  # 32.0 (boxed fast path)
print(dot_product.stats())                             # tier hits, deopts, etc.
```

---

### 5. Unlock Maximum C/SIMD Speed with Zero-Copy Layouts

The **exact same plain Python function** runs both boxed (`list`, `list[dict]`) and zero-copy (`array('d')`, `memoryview`, NumPy 1D arrays, `PackedRecords`):

```python
from array import array
from blitzpy import PackedRecords, spec_compile

@spec_compile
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
@spec_compile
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

### 6. Using Live LLMs (Gemini, OpenAI, Local Ollama)

By default, `blitzpy` uses its deterministic `offline` static planner (zero API keys, zero network calls). To use a live LLM planner (and optional Tier 3 C99 kernel synthesis + compiler/verifier self-repair loop):

```bash
# Google Gemini
GEMINI_API_KEY=... blitzpy build examples/physics_sim.py --as-module -o dist/ --provider gemini

# OpenAI-compatible API
OPENAI_API_KEY=... blitzpy run examples/physics_sim.py --provider openai --model gpt-4o-mini

# Local Ollama
blitzpy run examples/physics_sim.py --provider ollama --model qwen2.5-coder:7b
```

Every LLM proposal is treated as **untrusted**: hard static safety vetoes, subprocess crash-isolated verification, adversarial fuzzing, and runtime gates guarantee an overconfident or hallucinating LLM can never silently corrupt outputs.

---

## Benchmarks, Paper & Soundness Documentation

- **Formal Soundness & Threat Model:** [`docs/SOUNDNESS.md`](docs/SOUNDNESS.md)
- **Technical Report & LaTeX Manuscript:** [`paper/blitzpy_technical_report.md`](paper/blitzpy_technical_report.md) · [`paper/blitzpy.tex`](paper/blitzpy.tex)
- **Contributor Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Notes for AI Coding Agents:** [`AGENTS.md`](AGENTS.md)

### Reproducible Benchmark Suites
```bash
# Quick built-in benchmark & Hand-Written C parity suite:
python3 -m blitzpy bench

# 14-kernel PyPerformance / scientific suite (writes benchmarks/results_blitzpy.json):
python3 -m benchmarks.pyperf_suite

# 4-way LLM grounding + self-repair ablation (writes benchmarks/results_llm_ablation.json):
python3 -m benchmarks.llm_ablation

# Cross-compiler baselines vs CPython, PyPy, Cython, mypyc, Numba, Hand-C:
python3 -m benchmarks.run_baselines

# Regenerate Markdown & LaTeX tables from JSON results:
python3 paper/generate_tables.py --format both
```

---

## Every-Improvement Regression Gate & Tests

Run before and after every compiler change to verify all **54 unit/trap/concurrency tests**, **14-kernel soundness (134 traps)**, and **13 speed/multi-thread benchmarks** against [`benchmarks/baseline_gate.json`](benchmarks/baseline_gate.json):

```bash
# Full gate (recommended before every PR/commit):
python3 -m blitzpy check

# Fast soundness + speed loop while iterating (~4s):
python3 -m blitzpy check --skip-tests

# Update baseline snapshot after landing an intentional speedup:
python3 -m blitzpy check --update-baseline
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Contributions welcome; please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
