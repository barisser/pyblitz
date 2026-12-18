# AGENTS.md — Technical Handoff & Context for Future AI Agents

This file gives future coding agents the architectural mental model, non-negotiable safety invariants, exact verification commands, and subtle gotchas of **`pyblitz`**.

---

## 1. Core Thesis & Architecture

`pyblitz` is an **AI-guided multi-tier speculative AOT compiler for Python** (pure Python stdlib + C11 / CPython C-API + `clang -O3`). Its central design principle is decoupling **untrusted AI optimization** from **runtime soundness**:

```text
Python AST ──► static_analyzer.py (hard facts vs speculative clues)
           ──► ai_planner.py      (4-tier gate policy + optional LLM C99 synthesis)
           ──► c_codegen.py       (T3 elided SIMD/pthreads/ZC, T2 strict guarded, T1 conservative/atomic, T0 fallback)
           ──► native_builder.py  (thread/process-safe clang -O3 + atomic os.replace .so cache)
           ──► verifier.py        (differential equivalence + auto-fuzzer + auto-demotion of unsafe tiers)
           ──► artifact_builder.py (SHA-256 sealed drop-in Python module `--as-module` or standalone script)
```

### The 4 Execution Tiers
- **Tier 3 (Turbo Elided):** Scoped `#pragma clang fp reassociate(on) contract(fast)`, NEON/AVX SIMD, persistent 8-thread `pthread` pool for pure float additive reductions, zero-copy PEP 3118 buffers (`array('d')`, `memoryview`, NumPy 1D) & `PackedRecords` SoA, 4-way unrolled guard-coalesced boxed `PyList` streaming, gate-free `static inline` internal helpers, post-kernel `isfinite()` exit barrier (`DEOPT_NUMERIC`), and optional runtime shadow-check canary self-healing latch.
- **Tier 2 (Gated Speculative):** Strict IEEE-754 order (no fast-math!), `Py*_CheckExact` gates (rejects subclasses), checked `int64` arithmetic (`__builtin_*_overflow` or mathematically proven entry-hoisted `__int128` interval/headroom proofs & bounded power-of-2 modulo strength reduction), explicit `/ 0.0`, `sqrt(< 0)`, `log(<= 0)`, `abs(INT64_MIN)`, and Python-exact negative `//` / `%` semantics.
- **Tier 1 (Conservative Native):** Native CPython C-API (`PyNumber_*`, `PyObject_GetItem`) preserving arbitrary-precision `int`, mixed types, and custom subclasses. For single-container elementwise in-place loops (`atomic_inplace_target`), runs a **Two-Phase Atomic Validate-Then-Mutate** fast path (supporting both `PyList` and writable PEP 3118 `array('d')`) plus an atomic two-phase generic C-API fallback.
- **Tier 0 (CPython Fallback):** Original untouched Python function (`PyObject_Vectorcall`).

---

## 2. Non-Negotiable Safety Invariants (NEVER Break These!)

1. **Zero silent corruptions:** Every optimization must preserve 100% trap soundness (`tests/test_*.py` + 45 baseline traps + 134 PyPerf traps). If an edge case cannot be handled natively, return `DEOPT_*` cleanly without raising a Python exception or mutating state, and let lower tiers handle it.
2. **Always use `CheckExact`, never `Check`:** In Tiers 2 & 3, always use `PyLong_CheckExact`, `PyFloat_CheckExact`, `PyList_CheckExact`, `PyDict_CheckExact`, `PyUnicode_CheckExact`, `PyBytes_CheckExact`. Using `Py*_Check` silently bypasses custom subclasses (`WeirdInt`, `WeirdFloat`, `TrackedDict`).
3. **Pure-before-DEOPT / Atomic Commit:** Speculative Tiers 2 & 3 only run on pure functions (`is_pure=True`). Single-container elementwise mutations (`atomic_inplace_target`) stay under `GatePolicy.CONSERVATIVE_ONLY` (Tier 1) and MUST validate/compute all elements before modifying a single slot (pre-allocating all `PyFloat`s before swapping `PyList` items so even OOM leaves the list untouched).
4. **Scoped fast-math ONLY:** Never pass `-ffast-math` globally to `clang` (it breaks `isfinite()`/`isnan()` and strict Tier 2!). Keep `-fno-math-errno -fno-trapping-math` at file level, put `#pragma clang fp reassociate(on) contract(fast)` ONLY at the start of Tier 3 pure kernel compound bodies, and run `isfinite()` checks **outside** those functions.
5. **Hard static vetoes override LLMs:** Never let a live LLM bypass dynamic-hazard (`eval`/`exec`/`globals`/unknown callees) or non-atomic impurity restrictions. Always verify untrusted LLM-synthesized C kernels in a **crash-isolated subprocess** (`benchmarks/llm_ablation.py` pattern — real small LLMs can emit `SIGSEGV` C kernels!).
6. **Honest evaluation labeling:** Never label simulated/offline calibration runs as `live`. Keep `provider_mode` strictly `"static"`, `"live"`, or `"simulated_calibration"`.
7. **Thread & process safety:**
   - Every mutable C module global (`_stat_*`, `_tier*_enabled`, `_t*_cooldown`, `_canary_*`) MUST remain C11 `_Atomic` (`<stdatomic.h>`).
   - Never decrement `_t*_cooldown` without CAS (`_pyblitz_try_consume_cooldown`).
   - Keep `_par_spawned` tracking in `_pyblitz_pool_run` so failed `pthread_create` never deadlocks.
   - Keep `native_builder.py` cache writes behind `_cache_key_lock` + unique temp files + atomic `os.replace()`.
   - Do **not** declare `Py_MOD_GIL_NOT_USED` until container accesses are wrapped in `Py_BEGIN_CRITICAL_SECTION` and stress-tested under a real `3.13t`/`3.14t` free-threaded build.
8. **Zero runtime dependencies & zero personal info:** Keep `pyblitz/` pure Python stdlib + C11. Never commit absolute user home paths (`/Users/...`), API keys, `.pyblitz_cache/`, `.bench_venv/`, or `dist/`.

---

## 3. Essential Commands

Run all commands from the repository root:

```bash
# 1. Mandatory every-improvement gate (54+ tests + 14-kernel soundness + 13 speed benchmarks):
python3 -m pyblitz check

# 2. Fast soundness + speed check while iterating (~4s):
python3 -m pyblitz check --skip-tests

# 3. Record new speed baseline after an intentional speedup:
python3 -m pyblitz check --update-baseline

# 4. Run full unittest suite directly:
python3 -m unittest discover -s tests -v

# 5. Run individual benchmark suites:
python3 -m pyblitz bench --rebuild
python3 -m benchmarks.pyperf_suite
python3 -m benchmarks.llm_ablation
.bench_venv/bin/python -m benchmarks.run_baselines   # if .bench_venv is installed

# 6. Regenerate Markdown & LaTeX paper tables and verify LaTeX build:
python3 paper/generate_tables.py --format both
tectonic -X compile --outdir /tmp paper/pyblitz.tex && rm -f /tmp/pyblitz.pdf
```

---

## 4. Known Gotchas & Subtle Technical Details

- **Apple Clang `#pragma clang fp` placement:** Must appear at file scope or as the **first statement** of a compound `{ ... }` block — placing it mid-function before a `for` loop causes a compile error.
- **macOS `/var` vs `/private/var`:** `tempfile.TemporaryDirectory()` returns `/var/folders/...`, while `Path.resolve()` returns `/private/var/folders/...`. Always `.resolve()` both sides in path equality tests.
- **Boxed `list[float]` in-place mutation ceiling:** On CPython, `float` is immutable; mutating 10,000 list elements requires 10,000 `PyFloat_FromDouble` + 10,000 `Py_DECREF` calls (~75–90 µs). Do **not** overwrite `PyFloatObject.ob_fval` in place even when `Py_REFCNT == 1` — that violates CPython's immutability contract. Use writable `array('d')` for zero-copy speed (already faster than PyPy).
- **1-arg functions use `METH_O`:** `c_codegen.py` emits `dispatch_call_o` (`METH_O`) for 1-parameter functions and `METH_FASTCALL` otherwise. Preserve Python's arity `TypeError` behavior.
- **`impure_scale_in_place` oracle stability:** `tests/test_pyblitz.py` and `benchmarks/llm_ablation.py` expect `impure_scale_in_place` to remain under `GatePolicy.CONSERVATIVE_ONLY` (`active_tiers=[0, 1]`), with its atomic fast path living inside Tier 1. Do not change its `GatePolicy` without updating the oracle and re-running live LLM ablations.
- **Local Ollama in proxied environments:** If HTTP `localhost:11434` is blocked by a proxy, `LiveLLMPlanner` falls back to `ollama run --format json --hidethinking --think=false` via subprocess.
- **Parallel threshold calibration:** On macOS arm64, waking 7 `pthread` workers via `pthread_cond_broadcast` costs ~20–25 µs. Keep `threshold = 512` for `loop_depth >= 2` and `131072` for `loop_depth == 1` so small loops stay single-threaded and beat 1T Hand-C without wakeup overhead.
- **`baselines` isolated venv (`.bench_venv`):** Numba wheels may lag bleeding-edge Python (e.g., 3.14); `.bench_venv` typically uses Python 3.12 (`uv venv --python 3.12 .bench_venv`) with `cython`, `mypy`, `numba`, `numpy`, plus `pypy` via `uv python find pypy-3.11`. Always redact `$HOME` before committing any new `results_baselines.json`.

---

## 5. High-ROI Next Directions

1. **Free-threaded CPython (`3.13t` / `3.14t`) support:** Wrap container reads/writes in `Py_BEGIN_CRITICAL_SECTION`, test under a real free-threaded build, then opt into `Py_MOD_GIL_NOT_USED`.
2. **Broader Python container & OOP coverage:** Classes/dataclasses (`@dataclass` → C struct with exact type guard), 2D arrays/NumPy slices, dict/set construction, list comprehensions, and string slicing.
3. **Whole-module call-graph specialization:** Compile caller loops + cross-function calls together (eliminating the CPython call boundary on tiny 1-line helpers like `int_cubic`).
4. **Rust (`rustc` / PyO3) alternative backend:** Optional codegen backend alongside C for safe memory-managed allocations and `rayon` parallelism.
5. **Profile-guided feedback loop:** Feed runtime type/shape histograms from Tier 0/1 telemetry back into the AOT AI planner on rebuild.
