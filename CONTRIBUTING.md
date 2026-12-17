# Contributing to `blitzpy`

Thank you for your interest in contributing to **`blitzpy`**!

`blitzpy` follows one non-negotiable engineering rule:

> **Speedups must never compromise soundness.**
> An aggressive optimization or untrusted AI proposal may fail a guard and fall back to a slower tier, or fail build-time verification and be auto-demoted — it must **never** silently return a wrong value, silently wrap an integer, silently bypass a subclass override, or leave a container half-mutated on error.

---

## Development Setup

### Prerequisites
- Python 3.11+ (3.12 or 3.14 recommended)
- `clang` + Python C headers (`python3-dev` on Debian/Ubuntu, Xcode Command Line Tools on macOS)
- Optional: `uv` for creating an isolated `.bench_venv` with Cython, mypyc, Numba, NumPy, and PyPy

### Clone & Editable Install
```bash
git clone https://github.com/barisser/blitzpy.git
cd blitzpy
pip install --no-build-isolation -e .
```

### Verify Your Environment
```bash
python3 -m blitzpy check
```
This runs:
1. All unit, adversarial trap, AOT tamper, LLM ablation, and multi-thread/multi-process concurrency tests (`tests/`).
2. The 14-kernel PyPerformance soundness gate (`benchmarks/pyperf_suite.py`).
3. The 13-benchmark speed regression gate compared against `benchmarks/baseline_gate.json`.

---

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| `blitzpy/static_analyzer.py` | Deterministic AST analysis: hard facts (purity, hazards, loop depth, atomic in-place targets, parallel reductions) vs speculative clues |
| `blitzpy/ai_planner.py` | Pluggable planner (`offline`, `gemini`, `openai`, `ollama`, calibrated stress profiles) + ablation modes & metrics |
| `blitzpy/c_codegen.py` | Multi-tier CPython C-API extension generator (Tier 3 SIMD/pthreads/zero-copy, Tier 2 strict guarded, Tier 1 conservative + atomic in-place, Tier 0 fallback, C11 atomics, canary latch) |
| `blitzpy/native_builder.py` | Thread/process-safe `clang -O3` compiler + lock-guarded atomic `os.replace()` `.so` disk cache |
| `blitzpy/verifier.py` | Differential equivalence verifier + adversarial auto-fuzzer (`generate_auto_fuzz_cases`) + automatic tier demotion |
| `blitzpy/artifact_builder.py` | AOT artifact & `--as-module` drop-in package builder with SHA-256 sealing & `BLITZPY_DISABLE_NATIVE=1` kill-switch |
| `blitzpy/compiler.py` | Top-level `SpeculativeCompiler` orchestrator + AI C-kernel self-repair loop |
| `blitzpy/packed.py` | `PackedRecords` zero-copy Structure-of-Arrays (SoA) container |
| `blitzpy/decorator.py` / `runner.py` / `cli.py` | `@spec_compile` decorator, whole-script runner, and `blitzpy` CLI |
| `benchmarks/` | PyPerformance suite, LLM ablation, cross-compiler baselines (`Cython`/`mypyc`/`Numba`/`PyPy`/`Hand-C`), and `regression_gate.py` |
| `docs/SOUNDNESS.md` | Formal threat model, 3-level soundness classification, proof sketch, and known limitations |
| `paper/` | Technical report (`blitzpy_technical_report.md`), LaTeX manuscript (`blitzpy.tex`), and table generator (`generate_tables.py`) |

---

## Making Changes & PR Workflow

### 1. Adding a New AST Construct or Optimization
When extending `static_analyzer.py` or `c_codegen.py`:
- Support the construct across **all relevant tiers** (or cleanly fall back to Tier 1/0 on unsupported edges).
- Guard every semantic trap explicitly:
  - Use `PyLong_CheckExact` / `PyFloat_CheckExact` / `PyList_CheckExact` / `PyDict_CheckExact` (never `Py*_Check`, which silently accepts subclasses!).
  - Guard integer overflows (`__builtin_*_overflow` or entry-hoisted `__int128` proofs) and negative/zero steps or divisors.
  - Keep `#pragma clang fp reassociate(on) contract(fast)` scoped strictly inside Tier 3 pure kernels, with `isfinite()` checked **outside** that scope.
  - Preserve **pure-before-DEOPT** (or Two-Phase Atomic Validate-Then-Mutate with zero partial writes on failure).
  - Use C11 `<stdatomic.h>` (`BLITZPY_STAT_INC`, `BLITZPY_LOAD_INT`, `BLITZPY_STORE_INT`) for any module-level mutable state.
  - Free all temporary heap allocations on every early `DEOPT` exit path.
- Add dedicated adversarial tests covering:
  - Normal inputs + empty/odd SIMD tail lengths (`0, 1, 2, 3, 4, 7, 17`)
  - `int64` overflow (`2**32`, `-2**32`, `2**80`)
  - Numeric domain traps (`0.0` division, `sqrt(-1.0)`, `log(0.0)`, `NaN`, `Inf`)
  - Custom subclasses (`WeirdInt`, `WeirdFloat`, `TrackedDict`)
  - Mixed-type containers (`[1.0, "trap"]`) and partial-mutation atomicity (if mutating)

### 2. Adding a New AI Provider Backend
- Implement the provider inside `LiveLLMPlanner` in `blitzpy/ai_planner.py` using stdlib `urllib.request` (zero mandatory third-party deps).
- Never bypass `static_analyzer.py` hard safety vetoes.
- Always tag real API/local runs `provider_mode="live"` and deterministic mocks `provider_mode="simulated_calibration"` — never mix or mislabel them.

### 3. Updating Benchmarks & Paper Tables
If your change meaningfully changes performance or coverage:
1. Run `python3 -m blitzpy check` to verify zero regressions and 100% test/trap pass rate.
2. If you landed an intentional speedup, refresh the gate snapshot with `python3 -m blitzpy check --update-baseline`.
3. Optionally refresh full paper suites (`benchmarks/pyperf_suite.py`, `benchmarks/run_baselines.py`) and regenerate tables with `python3 paper/generate_tables.py --format both`.
4. Update `docs/SOUNDNESS.md` if you added or changed any safety invariant or limitation.

---

## Pull Request Checklist
- [ ] `python3 -m blitzpy check` exits `0` (all tests, 134+ PyPerf traps, and speed gate PASS)
- [ ] New adversarial trap tests added for any new optimization or AST feature
- [ ] No personal paths, API keys, or `.blitzpy_cache/` / `.bench_venv/` / `dist/` artifacts committed
- [ ] `docs/SOUNDNESS.md` updated if safety guarantees or limitations changed
- [ ] Code stays dependency-free at runtime (Python stdlib + C11 / CPython C-API only)
