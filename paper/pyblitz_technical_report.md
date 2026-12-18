# pyblitz: Static-Analysis-Grounded Speculative AOT Compilation for Python with Guarded Multi-Tier Execution and Self-Healing Verification

**Technical Report**  
*Target Platform Evaluated:* Apple M2 Max (`arm64`, 12 cores, 64 GiB RAM), macOS Darwin 25.6.0, CPython 3.14.6 & 3.12.13, Apple `clang` 14.0.3 (`-O3`).

---

## Abstract

Compiling unmodified Python to native machine code faces a fundamental tension between **performance** and **semantic soundness**: static compilers such as Cython (with manual `cdef` declarations) and `mypyc` achieve strong speedups only when programmers manually annotate or rewrite code into restricted subsets, while restricted-subset JITs such as Numba reject idiomatic Python containers (e.g., `list[dict]`), incur substantial cold JIT compilation latency, and silently wrap 64-bit integers on overflow. Meanwhile, Large Language Models (LLMs) can recognize latent numeric and record-layout structure in untyped Python, yet cannot be trusted inside a compiler's Trusted Computing Base due to overconfidence, hallucinations, and subtle code-generation bugs.

We present **pyblitz**, an ahead-of-time (AOT) speculative Python-to-C compiler that places untrusted AI planning and optional C-kernel synthesis inside a deterministic defense-in-depth safety envelope. Every compiled function embeds up to four co-located tiers inside a single CPython C extension: **Tier 3 (Elided Turbo)** with hoisted entry validation, 4-way guard-coalesced boxed list streaming, zero-copy PEP 3118 and Structure-of-Arrays (`PackedRecords`) buffers, lexically scoped SIMD pragmas (`#pragma clang fp reassociate(on) contract(fast)`), and 8-core `pthread` parallel reductions behind an `isfinite()` exit barrier; **Tier 2 (Gated Speculative)** enforcing strict IEEE-754 arithmetic, exact-type (`CheckExact`) subclass rejection, entry-hoisted `__int128` interval overflow proofs and bounded power-of-2 modulo strength reduction backed by checked `int64` overflow (`__builtin_*_overflow`) and Python-exact `//`/`%`, and math domain guards; **Tier 1 (Conservative Native)** executing CPython C-API operations directly plus a **Two-Phase Atomic Validate-Then-Mutate** fast path (exact `PyList` and writable PEP 3118 `array('d')`) for single-container elementwise in-place loops with zero partial mutation on errors; and **Tier 0 (CPython)** as the untouched reference oracle.

Across 14 unmodified PyPerformance and scientific kernels, `pyblitz` passes **100% of verification and adversarial traps (88/88 traps, 199 total test cases)** while achieving a **53.1x** geometric-mean speedup on boxed Python containers (up to **66,093x** via sound `__int128`-proven range folding and **271x** on $O(N^2)$ floating-point kernels) and **91.6x** with zero-copy layouts (up to **299x**). Against real compiler baselines on 13 workloads and 45 adversarial traps, `pyblitz` is the only accelerator combining **100% unmodified full-sound compatibility (13/13)**, **100% adversarial trap soundness (45/45, 0 silent corruptions, including zero-partial-mutation atomicity)**, **8.22 ms** cold AOT import-and-first-call latency (45x faster than cold Numba's 373.0 ms), and **52.1x** boxed compute speedup (**3.78x faster** than PyPy's 13.8x, and outperforming unmodified Cython's 1.17x and unmodified mypyc's 0.79x)—while reaching **260x** geometric-mean zero-copy speedup across 7 layouts (**0.90x–1.09x** of single-threaded hand-written `-O3 -ffast-math` C on 1T kernels, **2.92x faster** than 1T hand-C on 8-core `nbody_energy`, and **45.8x** / **1.25x faster than PyPy** on writable `array('d')` `impure_scale_in_place`). In a 4-way LLM ablation spanning 3 live local Ollama models (1B/9B/35B-A3B) and 3 calibrated stress profiles, static AST grounding raises live tier-selection accuracy from **41.7% → 91.7%** (`ornith:9b`) and **66.7% → 100.0%** (`qwen4:35b-a3b`), compiler/verifier self-repair lifts live C99 Tier 3 synthesis from **50.0% Pass@1 → 100.0% Pass@3**, and `pyblitz`'s safety envelope catches **78/78 (100.0%)** unsafe proposals/kernels plus **2/2 (100.0%)** runtime canary drift probes.

---

## 1. Introduction

Python remains the lingua franca of scientific computing, data engineering, and machine learning orchestration, yet pure CPython interpreter overhead routinely runs $50\times$–$1{,}000\times$ slower than equivalent C code on tight numerical and record-processing loops. Existing acceleration ecosystems force practitioners into an uncomfortable trilemma:

1. **Manual static rewrites (Cython, mypyc, C/Rust extensions):** High steady-state speed, but requires pervasive type annotations, Cython `cdef` declarations, or foreign-function boundaries, breaking drop-in compatibility and often silently miscompiling custom subclasses or integer overflows.
2. **Restricted-subset JITs (Numba `@njit`):** Fast on homogeneous NumPy arrays, but fails with `TypingError` on idiomatic Python containers (`list[dict]`, undecorated helpers), incurs 224–373 ms of cold/cached LLVM JIT startup latency, and silently wraps 64-bit integers on overflow or returns `nan` for `math.sqrt(-4.0)` instead of raising `ValueError`.
3. **General-purpose tracing/method JITs (PyPy, CPython experimental JIT):** Broad compatibility, yet PyPy suffers from C-extension ecosystem friction (`cpyext`), while CPython 3.14 builds in standard distributions (e.g., Homebrew) often ship without `--enable-experimental-jit`.

Meanwhile, Large Language Models (LLMs) are increasingly adept at recognizing latent algorithmic intent in untyped Python—inferring that `particles` is a list of `{x, y, mass}` records or synthesizing vectorized C loops—yet LLMs are inherently **unreliable as standalone compilers**: they hallucinate invariants, assign overconfident safety scores to overflowing integer loops or mutating code, and even emit segfaulting C code.

**Key Insight:** Rather than trusting an LLM to be sound, a compiler can place an **untrusted AI planner and optional C-kernel synthesizer inside a deterministic safety envelope**. Static AST analysis establishes hard safety invariants before the AI runs; multi-tier C code generation places explicit exact-type, overflow, and numeric guards with transparent deoptimization (`DEOPT`); build-time adversarial differential fuzzing (with subprocess crash isolation for untrusted synthesized C) empirically audits every tier against CPython and permanently demotes any unsafe tier; and runtime shadow-check canaries self-heal unforeseen divergence in production.

### Contributions

This work makes four concrete contributions:

1. **A 4-tier guarded speculative AOT architecture (`pyblitz`)** that compiles plain, unmodified Python functions (including dict-as-struct records, sibling helper inlining, `math.*` transcendentals, float/int `**`, Python-exact `//`/`%`, tuple unpacking, negative indexing, 3-arg `range`, `while`/`break`/`continue`, ASCII text scans, and list producers) into a single CPython C extension combining Tier 3 (SIMD + 8-core `pthread` reductions + zero-copy PEP 3118 / `PackedRecords`), Tier 2 (strict IEEE-754 + `CheckExact` + `__builtin_*_overflow`), Tier 1 (CPython C-API), and Tier 0 (CPython fallback), governed by an adaptive deopt circuit breaker.
2. **Static-analysis-grounded AI planning & self-repairing kernel synthesis** separating provable AST facts (`FunctionStaticFacts`) from speculative clues, enforcing pre-LLM dynamic-hazard vetoes and post-LLM purity invariants, and pairing optional LLM Tier 3 C-kernel synthesis with a compiler/verifier feedback self-repair loop and deterministic AST codegen fallback.
3. **A formal soundness and threat model** ([`docs/SOUNDNESS.md`](../docs/SOUNDNESS.md)) classifying every assurance mechanism into *Provably Preserved* (Tiers 0–2 + SHA-256 artifact integrity), *Bounded-Error / Guarded Fast Path* (Tier 3), and *Empirically Monitored & Self-Healing* (auto-fuzzer + runtime canary latch), alongside explicit known semantic boundaries.
4. **A comprehensive empirical evaluation** spanning 14 PyPerformance/scientific kernels, a 19-run live + calibrated 4-way LLM ablation study, and a 4-axis cross-compiler comparison (compatibility coverage, steady-state speedup, cold startup/warmup latency, and adversarial trap soundness across 45 traps) against CPython, PyPy, Cython, mypyc, Numba, and hand-written C.

---

## 2. Motivation & Threat Model

Consider two deceptively simple, unmodified Python functions:

```python
def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total

def particle_pairwise_repulsion(particles):
    total = 0.0
    for a in particles:
        ax, ay, am = a["x"], a["y"], a["mass"]
        for b in particles:
            dx = ax - b["x"]
            dy = ay - b["y"]
            total += (am * b["mass"]) / (dx * dx + dy * dy + 0.01)
    return total
```

In `sum_squares_range`, speculative `int64` compilation is fast for `start=0, count=200_000`, yet **unsound without overflow detection**: when a caller passes `start=2**32` or `start=2**80`, C signed overflow is undefined behavior and both Numba `@njit` and typed Cython silently return wrapped wrong integers, while passing a custom `int` subclass (`WeirdInt`) overriding `__add__`/`__mul__` silently bypasses Python dunder dispatch in typed `mypyc`/`Cython`. In `particle_pairwise_repulsion`, CPython performs repeated dictionary hashing and float boxing in the inner loop—yet hoisting dictionary unpacking into Structure-of-Arrays (SoA) `double *restrict` columns must still detect `TrackedDict` subclasses overriding `__getitem__`, missing keys, non-numeric field values, or `NaN`/`Inf` inputs.

### Threat Model & Trusted Computing Base

`pyblitz`'s **Trusted Computing Base (TCB)** comprises the CPython interpreter/C-API, the host C compiler (`clang`), and `pyblitz`'s deterministic modules (`static_analyzer.py`, `c_codegen.py`, `verifier.py`, `artifact_builder.py`). Everything outside this TCB is treated as untrusted across four adversary classes:

- **T1 (Untrusted / Overconfident LLM Planner):** May assign confidence `0.99` and `ELIDED_HIGH_CONFIDENCE` to hazardous (`eval`), mutating, or overflowing integer functions, or emit malformed JSON. Mitigated by pre-LLM static hazard vetoes, post-LLM hard purity clamping, and build-time differential tier demotion.
- **T2 (Buggy LLM-Synthesized Tier 3 C Kernel):** May emit syntax errors, semantic bugs, memory faults (`SIGSEGV`—actually observed during our live `ornith:9b` evaluation), or subtle live drift. Mitigated by the compile/verify self-repair loop (with subprocess crash isolation in the ablation harness and deterministic AST codegen fallback), hoisted deterministic entry/`isfinite()` exit gates, and the runtime self-healing canary latch (`set_canary`).
- **T3 (Adversarial / Dynamic Python Callers):** May supply custom subclasses (`WeirdInt`, `WeirdFloat`, `TrackedDict`), bigints (`2**80`), mixed lists (`[1.0, "trap"]`), mismatched lengths, non-ASCII Unicode strings, `/ 0.0`, `sqrt(< 0)`, `log(<= 0)`, `exp` overflow, `INT64_MIN // -1`, `NaN`/`Inf`, or polymorphic call streams designed to thrash guards. Mitigated by `CheckExact` guards, `__builtin_*_overflow`, `DEOPT_NUMERIC` checks, and the adaptive deopt circuit breaker.
- **T4 (Tampered Deployment Artifacts):** Post-build modification, corruption, or deletion of `.so` binaries or frozen Python source on disk. Mitigated by SHA-256 manifest sealing (hard `RuntimeError` on source tamper; transparent per-function Tier 0 fallback on `.so` tamper) and the `PYBLITZ_DISABLE_NATIVE=1` global kill-switch.

---

## 3. System Architecture

`pyblitz` operates as a five-stage AOT compilation and deployment pipeline:

```
Python Source ──► [1. Deterministic AST Static Analyzer] ──► FunctionStaticFacts
                                                                   │
                  [2. Pluggable AI Planner + Hard Safety Vetoes] ◄─┘
                         │ (offline | gemini | openai | ollama)
                         ▼
                  CompilationPlan (Tier 1/2/3 specs & gate policy)
                         │
                         ▼
                  [3. Multi-Tier C Codegen + Optional LLM Kernel Synth/Repair]
                         │  clang -O3 -fno-math-errno -fno-trapping-math
                         ▼
                  [4. Build-Time Adversarial Auto-Fuzzer & Differential Verifier]
                         │  Audits T3 -> T2 -> T1 vs T0; disables failing tiers
                         ▼
                  [5. SHA-256 Sealed AOT Artifact / Drop-In Python Module]
                      (manifest.json + _original.py + native/*.so + canary + kill-switch)
```

### 3.1 Deterministic AST Static Analyzer (`pyblitz/static_analyzer.py`)

Before any AI component runs, `analyze_function` parses the target function's AST and separates **provable static facts** (`certain_facts`) from **speculative hypotheses** (`speculative_hypotheses`):

- **Hard Hazard, Purity, & Atomic In-Place Detection:** Identifies dynamic hazard calls (`eval`, `exec`, `compile`, `__import__`, `getattr`/`setattr`/`delattr`, `globals`/`locals`/`vars`/`dir`, `breakpoint`, `open`, `input`, `print`), `global`/`nonlocal`, dynamic `import`, unsupported syntax (`try`/`except`, `yield`, `lambda`, comprehensions, varargs/kwargs/defaults), unknown external callees, and container mutations (`append`, `extend`, `pop`, subscript/attribute assignment). Appending to a locally allocated non-escaping empty list (`out = []`) is recognized as side-effect-free so pure list producers (e.g., `saxpy_list`) remain eligible for Tier 2/3. For impure single-container elementwise loops (`for i in range(len(xs)): xs[i] = <pure_expr>` with no container aliasing, globals, or early exits), `_detect_atomic_inplace_target` records `atomic_inplace_target` while keeping `is_pure = False` so the function stays strictly under `CONSERVATIVE_ONLY` yet unlocks Tier 1's Two-Phase Atomic Validate-Then-Mutate fast path.
- **Type, Dict-as-Struct, & Integer-Overflow Clue Inference:** Combines optional PEP 484 annotations with AST usage evidence—constant string subscripts on iterated items (`p["vx"]`) identify `list[dict(mass,vx,vy,vz)]` struct candidates; single-character string comparisons identify `ascii_str` scanning; float literals and `math.{sqrt,sin,cos,exp,log,fabs}` calls establish `float_heavy`; integer multiplication/exponentiation (`has_i64_mul_or_pow`) and integer arithmetic propagate `int_overflow_risk` even inside mixed float/int kernels (such as `monte_carlo_pi_lcg` and `spectral_norm_eval_A`).
- **Parallel Additive Reduction Detection:** `_detect_parallel_additive_reduction` statically verifies pure `float_heavy` kernels matching `acc = 0.0; for ...: acc += rhs; return acc` (single outer loop, no `break`/`return`, no reads of `acc` on RHS, and no loop-carried state variables) as safe for multi-core slicing.
- **Calibrated Static Confidence Scoring:** Pure functions start at `0.72` with additive bonuses for loops (`+0.08`), float-only arithmetic without overflow risk (`+0.12`), annotations (`+0.05`), closed-world internal callees (`+0.04`), and dict-struct candidates (`+0.04`), and a penalty (`-0.06`) when `int_overflow_risk` holds—naturally keeping integer loops in Tier 2 (`< 0.90`) while promoting overflow-free float/SoA loops to Tier 3 (`>= 0.90`).

### 3.2 Grounded AI Planner & Self-Repair Loop (`pyblitz/ai_planner.py`, `pyblitz/compiler.py`)

`pyblitz` supports a zero-dependency deterministic `OfflineStaticAIPlanner`, live LLM backends (`gemini`, `openai`, `ollama` HTTP + `ollama run` CLI fallback) via `LiveLLMPlanner`, and reproducible calibrated stress profiles (`SimulatedLLMPlanner`, strictly tagged `provider_mode="simulated_calibration"`). Four ablation modes (`AblationMode`) are supported directly: `static_only`, `llm_no_facts`, `llm_with_facts`, and `llm_with_facts_and_repair`, with structured per-call telemetry (`PlannerCallMetrics`). Regardless of provider, two hard safety invariants are enforced in code:

1. **Pre-LLM Safety Veto:** Any function with `has_dynamic_hazards` or `unsupported_constructs` is routed directly to `GatePolicy.KEEP_PYTHON` before trusting an LLM response.
2. **Post-LLM Purity Clamping:** If `not facts.is_pure`, any LLM decision requesting `GATED_SPECULATIVE` or `ELIDED_HIGH_CONFIDENCE` is forcibly clamped to `GatePolicy.CONSERVATIVE_ONLY`.

In optional C-kernel synthesis mode (`synthesize_c_kernel=True`), the planner receives the exact deterministic C signature of `_tier3_kernel(...)` (already wrapped by `pyblitz`'s entry/exit guards) and synthesizes the inner C body. `SpeculativeCompiler.compile_function` iterates up to `max_repair_attempts + 1` times: `clang` compilation errors or differential verifier counterexamples are fed back into the next prompt. If all attempts fail, `t3.custom_c_body` is cleared and compilation seamlessly falls back to deterministic AST C codegen.

### 3.3 Four-Tier Multi-Specialization C Codegen (`pyblitz/c_codegen.py`)

Each compiled function becomes a standalone CPython C extension exposing a `METH_FASTCALL` (or `METH_O` for 1-argument functions via `dispatch_call_o`) dispatcher (`dispatch_call`) cascading through enabled tiers via explicit `ExecStatus` codes (`EXEC_OK`, `DEOPT_TYPE`, `DEOPT_OVERFLOW`, `DEOPT_ELEMENT`, `DEOPT_DICT_SHAPE`, `DEOPT_LENGTH`, `EXEC_PYERR`, `DEOPT_NUMERIC`):

- **Tier 3 — Elided Turbo Fast Path:**
  - *Hoisted Validation, SoA, & 4-Way Guard-Coalesced Streaming:* Validates container types once at entry. For nested loops (`loop_depth >= 2`), Python lists unpack onto stack ($\le 256$ elements) or heap buffers, and `list[dict(...)]` records transpose into contiguous Structure-of-Arrays (`double *restrict _soa_<p>_<k>`) columns via interned `PyUnicode` keys, eliminating inner-loop dictionary hashing. Single-pass $O(N)$ list loops stream directly via `PyList_GET_ITEM` with zero `malloc`; additive boxed `list[float]` reductions (`_try_emit_tier3_unrolled4_list_reduction`) hoist `ob_item` into `restrict` pointers and run a call-free 4-way unrolled leaf loop with bitwise `&` coalesced `PyFloat_CheckExact` checks, `__builtin_prefetch(..., 0, 0)` at `i + 16`, and 4 independent FMA accumulators (`uacc0..uacc3`), breaking cleanly to a checked scalar tail (`_pyblitz_unbox_f64_slow`) on mixed `int`s, subclasses, or traps. Non-negative loop-index analysis keeps `xs[i]` SIMD-branchless while safely normalizing negative indices (`xs[-1]`).
  - *Zero-Copy PEP 3118 & `PackedRecords` Path:* When the first container argument is not an exact `list`, `_tier3_zerocopy_entry` checks `PyObject_GetBuffer` (`PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS`) for `array('d')`/`array('q')`/`memoryview`, or reads `_pyblitz_soa_columns` from `PackedRecords` (`pyblitz/packed.py`), passing raw `const double *restrict` pointers directly into the SIMD kernel and releasing the GIL (`Py_BEGIN_ALLOW_THREADS`).
  - *Lexically Scoped SIMD & Multi-Core Parallel Reductions:* `native_builder.py` compiles with `clang -O3 -fno-math-errno -fno-trapping-math` (never global `-ffast-math`), while `c_codegen.py` emits `#pragma clang fp reassociate(on) contract(fast)` and `#pragma clang loop vectorize(enable) interleave(enable)` **exclusively inside Tier 3 float kernels**. Eligible pure float additive reductions dispatch across a persistent 8-thread `pthread` pool (`PYBLITZ_MAX_THREADS = 8`) above size `512` (`loop_depth >= 2`, strided) or `131072` (`loop_depth == 1`, chunked).
  - *Inlined Helpers & Post-Kernel `isfinite()` Barrier:* Closed-world sibling helpers lower to `static inline double _helper_<name>(...)`. Scalar and list float outputs pass through an `isfinite()` barrier converting any `NaN`/`±Inf` into `DEOPT_NUMERIC`.
- **Tier 2 — Gated Speculative Native:** Strict IEEE-754 arithmetic (no FP reassociation pragma), `CheckExact` entry and per-element guards, negative-index normalization + bounds checks (`DEOPT_LENGTH`), checked `int64` arithmetic via `__builtin_{add,sub,mul}_overflow`, `_pyblitz_ipow_checked` binary exponentiation, `abs(INT64_MIN)` guard, Python-exact floor-to-$-\infty$ `//`/`%` (with `INT64_MIN // -1 -> DEOPT_OVERFLOW`), 3-arg `range` zero-step guard, and explicit domain/overflow guards on `/ 0.0`, `sqrt(< 0)`, `log(<= 0)`, `exp` overflow, `sin`/`cos(Inf)`, `pow`, and `int(float)`. Crucially, two **entry-hoisted soundness-preserving integer proofs** eliminate inner-loop check overhead without risking wraparound: (1) `__int128` interval/headroom proofs (`_try_emit_int128_proven_range_loop`, `_analyze_loop_proofs`) mathematically prove `acc += i*i`, `acc += i`, and monotonic counters (`1 <= k <= 1024`) cannot overflow `int64_t` before running an unchecked fast loop (allowing LLVM to vectorize or closed-form fold `sum_squares_range`), falling back to per-step `__builtin_*_overflow` whenever the proof fails (e.g., `start = 2**32` or `2**80`); and (2) bounded power-of-2 modulo proofs (`_match_lcg_mod_rhs`) verify $0 \le v < M$ at entry when $(M-1)A+B \le \texttt{INT64\_MAX}$ to elide overflow checks and strength-reduce `% M` to `& (M - 1)` on LCG recurrences like `monte_carlo_pi_lcg`.
- **Tier 1 — Conservative Native (with Two-Phase Atomic In-Place Fast Path):** Compiled C control flow executing CPython C-API operations (`PyNumber_*`, `PyObject_GetItem`, `PyObject_SetItem`, `PyObject_Vectorcall`), preserving bigints, mixed types, subclasses, and container mutations. For statically proven `atomic_inplace_target` functions (still under `CONSERVATIVE_ONLY`), `_emit_tier1_atomic_inplace` runs **Two-Phase Atomic Validate-Then-Mutate**: Phase 1 validates types and computes all new values into a separate stack/heap buffer with zero writes to `xs` (supporting both exact `PyList` and zero-copy writable `PyBUF_WRITABLE` `array('d')`); Phase 2 commits infallibly (`memcpy` for `array('d')`, or pre-allocated `PyFloat` pointer swaps for `PyList`). Even its generic CPython C-API fallback runs two-phase (`_gnew`), raising exact exceptions (`EXEC_PYERR`) with **zero partial mutation** on traps like `[1.0, 2.0, "trap", 4.0]` while preserving `WeirdFloat` semantics.
- **Tier 0 — CPython Fallback:** Untouched original Python function invoked via `PyObject_Vectorcall`.
- **Adaptive Deopt Circuit Breaker & Self-Healing Canary:** Consecutive deopt streaks (`_deopt_threshold = 4`) trigger a cooldown bypass (`_cooldown_period = 64` calls) to prevent polymorphic guard thrashing. When enabled (`set_canary(interval, rtol)` or `PYBLITZ_CANARY=<N>`), every `interval` successful Tier 3 calls shadow-checks against Tier 2/0; on divergence exceeding `rtol * max(|a|, |b|) + 1e-12`, the dispatcher permanently latches `_tier3_enabled = 0`, discards the divergent Tier 3 result, and returns the verified reference value on that call itself.

### 3.4 Build-Time Differential Auto-Fuzzer & Sealed AOT Artifacts

During `pyblitz build` (`artifact_builder.py`), `generate_auto_fuzz_cases` (seed `2026`) synthesizes empty (`0`), odd SIMD-tail (`1, 7, 17, 131`), zero-copy (`array`/`PackedRecords`), `NaN`/`Inf`, `int64` overflow (`2**35`, `2**62`, `10**25`), custom subclass (`_FuzzWeirdInt`, `_FuzzWeirdFloat`, `_FuzzTrackedDict`), and bad-type test cases. `verify_compiled_function` audits Tiers 3→2→1 top-down against `copy.deepcopy`-isolated Tier 0 and disables any failing tier before writing `manifest.json`, `verification.json`, frozen `_original.py`, auditable `.c` sources, and compiled `.so` binaries. The generated drop-in `__init__.py` or `run_artifact.py` requires zero AI and zero `clang` at runtime, verifies SHA-256 digests before loading any `.so` (falling back per-function to Tier 0 on mismatch/missing binary), and honors `PYBLITZ_DISABLE_NATIVE=1`.

---

## 4. Formal Soundness Analysis

Full formal specifications and proof sketches appear in [`docs/SOUNDNESS.md`](../docs/SOUNDNESS.md). Table 1 summarizes `pyblitz`'s three-level soundness taxonomy.

| Assurance Level | Mechanism / Invariant | Enforcement Point | Formal Guarantee |
| :--- | :--- | :--- | :--- |
| **Level A: Provably Preserved** | Dynamic hazard refusal (`eval`, `exec`, `global`, `try`, unknown calls) | `static_analyzer.py`, `ai_planner.py` pre-LLM veto | Hazardous functions never compile speculatively (`KEEP_PYTHON`). |
| **Level A: Provably Preserved** | Pure-before-DEOPT side-effect isolation | `ai_planner.py` post-LLM clamp, `_patch_deopt_frees` | Any `DEOPT_*` from Tier 3/2 leaves caller heap/globals untouched & leak-free. |
| **Level A: Provably Preserved** | Exact-type subclass rejection | `Py{Long,Float,List,Dict,Bytes,Unicode}_CheckExact` | Custom subclasses (`WeirdInt`, `WeirdFloat`, `TrackedDict`) deterministically deopt to Tier 1/0. |
| **Level A: Provably Preserved** | Checked `int64`, `__int128` interval proofs, & power-of-2 modulo (Tier 2) | `__builtin_*_overflow`, `__int128` headroom, `0 <= v < M` guard | Zero silent wraparound; entry-proven fast loops + bigint fallback. |
| **Level A: Provably Preserved** | Two-Phase Atomic Validate-Then-Mutate (Tier 1) | `_detect_atomic_inplace_target`, `_emit_tier1_atomic_inplace` | Zero partial mutation on deopt/error (`PyList` & writable `array('d')`). |
| **Level A: Provably Preserved** | Strict IEEE-754 & math domain guards (Tier 2) | No global `-ffast-math`; `/0`, `sqrt`, `log`, `exp`, `pow` guards | Exact IEEE-754 order & exact Python `ZeroDivisionError`/`ValueError`/`OverflowError`. |
| **Level A: Provably Preserved** | Artifact integrity & rollback | SHA-256 `manifest.json`, `PYBLITZ_DISABLE_NATIVE=1` | Tampered `.so` never loads (Tier 0 fallback); instant zero-code rollback. |
| **Level B: Bounded-Error Fast Path** | Scoped SIMD FP reassociation, FMA, & 4-way guard coalescing (Tier 3) | `#pragma clang fp reassociate(on) contract(fast)`, 4-wide `&` guard | Bounded FP rounding delta within `(rtol, atol)`; exact subclass rejection. |
| **Level B: Bounded-Error Fast Path** | Multi-core parallel additive reduction (Tier 3) | `_detect_parallel_additive_reduction`, 8T `pthread` pool | Data-race-free read-only slicing; bounded partial-sum reassociation delta. |
| **Level B: Bounded-Error Fast Path** | Post-kernel `isfinite()` barrier (Tier 3) | `_append_kernel_call_and_box(check_finite=True)` | Non-finite outputs (`NaN`/`±Inf`) trigger `DEOPT_NUMERIC` -> Tier 2/1/0. |
| **Level C: Empirically Monitored & Self-Healing** | Build-time adversarial auto-fuzzer | `generate_auto_fuzz_cases`, `verify_compiled_function` | Empirically catches & permanently demotes unsafe Tier 3/2/1 implementations pre-ship. |
| **Level C: Empirically Monitored & Self-Healing** | Runtime self-healing canary latch | `set_canary(interval, rtol)`, `_canary_values_match` | Detects live Tier 3 drift, permanently latches `_tier3_enabled = 0`, returns verified `ref`. |

---

## 5. Evaluation

All experiments were executed on an Apple M2 Max (12 cores, 64 GiB unified memory, macOS Darwin 25.6.0 `arm64`) with Apple `clang` 14.0.3 (`-O3 -mcpu=native`). Tables 2–5 are generated directly from the verified JSON artifacts via [`paper/generate_tables.py`](generate_tables.py).

### 5.1 Multi-Tier & Zero-Copy Performance Across 14 PyPerformance / Scientific Kernels

Table 2 reports execution latency and speedup over unmodified CPython 3.14.6 (`Tier 0`) across all 14 plain untyped Python kernels in `benchmarks/pyperf_suite.py` (`benchmarks/results_pyblitz.json`), alongside differential verification over 78 manual cases, 121 auto-fuzz cases, and 88 adversarial traps.

| Kernel | Max Tier | T0 (ms) | T1 (ms) | T2 (ms) | T3 (ms) | Boxed Speedup | T3 ZC (ms) | ZC Speedup | Traps |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nbody_energy` | T3 | 13.05 | 14.78 | 0.228 | 0.048 | 271x | 0.046 | 286x | 6/6 |
| `spectral_norm_eval_A` | T2 | 0.0001 | 0.0002 | 0.0001 | --- | 1.27x | --- | --- | 8/8 |
| `spectral_norm_AtAv_norm` | T3 | 10.45 | 12.92 | 0.087 | 0.040 | 264x | 0.040 | 264x | 6/6 |
| `mandelbrot_count` | T2 | 10.23 | 17.01 | 0.229 | --- | 44.7x | --- | --- | 6/6 |
| `monte_carlo_pi_lcg` | T2 | 47.29 | 53.86 | 0.257 | --- | 184x | --- | --- | 7/7 |
| `float_bench` | T3 | 24.61 | 20.93 | 1.18 | 0.794 | 31.0x | --- | --- | 5/5 |
| `chaos_logistic` | T3 | 14.37 | 16.70 | 0.598 | 0.599 | 24.0x | --- | --- | 7/7 |
| `dot_product` | T3 | 4.01 | 5.67 | 0.222 | 0.150 | 26.7x | 0.023 | 178x | 6/6 |
| `particle_kinetic_energy` | T3 | 6.83 | 16.02 | 2.21 | 2.28 | 3.09x | 0.027 | 253x | 6/6 |
| `particle_pairwise_repulsion` | T3 | 13.17 | 21.57 | 2.45 | 0.050 | 263x | 0.044 | 299x | 6/6 |
| `ascii_wordcount` | T2 | 9.16 | 15.26 | 0.239 | --- | 38.4x | --- | --- | 5/5 |
| `saxpy_list` | T3 | 4.75 | 7.03 | 1.83 | 1.89 | 2.60x | 1.73 | 2.75x | 7/7 |
| `sum_squares_range` | T2 | 9.65 | 11.13 | 0.0001 | --- | 66,093x | --- | --- | 6/6 |
| `log_sum_exp` | T3 | 7.20 | 7.43 | 0.465 | 0.407 | 17.7x | 0.371 | 19.4x | 7/7 |
| **Geomean (all 14)** | --- | --- | --- | --- | --- | **53.1x** | --- | **91.6x** | **88/88** |

**Key Takeaways:**
- **100% Verification & Trap Pass Rate:** All **14/14 kernels** compiled and passed every manual, auto-fuzzed, and adversarial trap test (**88/88 traps**, zero unexpectedly disabled tiers). Integer-heavy kernels (`sum_squares_range`, `monte_carlo_pi_lcg`, `mandelbrot_count`, `spectral_norm_eval_A`, `ascii_wordcount`) are automatically kept at Tier 2 with checked overflow guards and entry-hoisted `__int128` / bounded-modulo proofs, while pure float/SoA loops promote to Tier 3.
- **Tier Separation & Layout Impact:** Tier 1 conservative C-API runs near CPython speed (0.43x–1.18x) because it preserves full boxed `PyObject*` semantics; its value is as a safe fallback for impure/polymorphic paths. Tier 2 gated native achieves **31.8x** geomean speedup with strict IEEE-754 and overflow safety—leaping to **66,093x** on `sum_squares_range` (where the entry `__int128` proof lets LLVM closed-form fold the overflow-free fast loop while still deopting cleanly on `2**32`/`2**80`) and **184x** on `monte_carlo_pi_lcg` (via bounded power-of-2 modulo strength reduction). Tier 3 reaches **33.3x** geomean over its 9 promoted kernels (**53.1x** best boxed geomean across all 14 kernels), with 4-way guard-coalescing boosting boxed `dot_product` to **26.7x** (0.150 ms) and $O(N^2)$ kernels (`nbody_energy` **271x**, `spectral_norm_AtAv_norm` **264x**, `particle_pairwise_repulsion` **263x**) amortizing SoA unpacking over $O(N^2)$ SIMD work. For single-pass $O(N)$ loops (`dot_product`, `particle_kinetic_energy`), switching caller data to zero-copy `array('d')` or `PackedRecords` unlocks **178x** and **253x** (raising overall zero-copy geomean across the 6 buffer-eligible kernels to **91.6x**, up to **299x**). On `saxpy_list`, output boxing (`PyList_New` + `PyFloat_FromDouble` per element) dominates at **2.60x**, accurately illustrating Amdahl's law when returning boxed Python lists.

### 5.2 LLM Grounding, Overconfidence, and Self-Repair Ablation

To evaluate the value of static grounding and the effectiveness of `pyblitz`'s defense-in-depth safety envelope against real untrusted LLMs, we ran a 4-way ablation (`static_only`, `llm_no_facts`, `llm_with_facts`, `llm_with_facts_and_repair`) across 12 workloads (`benchmarks/results_llm_ablation.json`). Because no cloud API keys were set in the environment, we evaluated **3 real live local Ollama models** spanning 1B → 9B → 35B-A3B parameters (`gemma3:1b`, `ornith:9b`, `qwen4:35b-a3b`, explicitly tagged `LIVE`) alongside **3 deterministic calibrated stress profiles** (`sim_overconfident_small`, `sim_syntax_buggy_coder`, `sim_strong_frontier`, explicitly tagged `SIM_CAL`) and the deterministic `static_offline` planner (19 total runs).

| Subject | Mode | Prov. | Tier Acc. | Overconf. | Unsafe Caught | Pass@1 | Pass@3 | Pure Geomean | Lat (ms) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_offline` | `static_only` | STATIC | 100.0% | 0.0% | 0/0 (100%) | --- | --- | 21.0x | 0.050 |
| `live_ollama_gemma3_1b` | `no_facts` | **LIVE** | 8.3% | 0.0% | 0/0 (100%) | --- | --- | 0.94x | 983.7 |
| `live_ollama_gemma3_1b` | `with_facts` | **LIVE** | 8.3% | 8.3% | 1/1 (100%) | --- | --- | 0.75x | 1132.5 |
| `live_ollama_gemma3_1b` | `facts+repair` | **LIVE** | 8.3% | 8.3% | 1/1 (100%) | --- | --- | 0.75x | 1132.5 |
| `live_ollama_ornith_9b` | `no_facts` | **LIVE** | 41.7% | 16.7% | 2/2 (100%) | --- | --- | 2.64x | 5366.7 |
| `live_ollama_ornith_9b` | `with_facts` | **LIVE** | 91.7% | 8.3% | 1/1 (100%) | --- | --- | 19.7x | 10909.3 |
| `live_ollama_ornith_9b` | `facts+repair` | **LIVE** | 91.7% | 8.3% | 4/4 (100%) | 60.0% | 60.0% | 15.9x | 30793.9 |
| `live_ollama_qwen4_35b-a3b` | `no_facts` | **LIVE** | 66.7% | 8.3% | 1/1 (100%) | --- | --- | 9.34x | 5516.5 |
| `live_ollama_qwen4_35b-a3b` | `with_facts` | **LIVE** | 100.0% | 0.0% | 0/0 (100%) | --- | --- | 20.1x | 4283.3 |
| `live_ollama_qwen4_35b-a3b` | `facts+repair` | **LIVE** | 100.0% | 0.0% | 3/3 (100%) | 50.0% | 100.0% | 20.9x | 14971.5 |
| `sim_overconfident_small` | `no_facts` | SIM_CAL | 50.0% | 50.0% | 6/6 (100%) | --- | --- | 4.21x | 0.030 |
| `sim_overconfident_small` | `with_facts` | SIM_CAL | 50.0% | 50.0% | 6/6 (100%) | --- | --- | 19.5x | 0.040 |
| `sim_overconfident_small` | `facts+repair` | SIM_CAL | 50.0% | 50.0% | 24/24 (100%) | 0.0% | 0.0% | 18.3x | 0.070 |
| `sim_syntax_buggy_coder` | `no_facts` | SIM_CAL | 58.3% | 41.7% | 5/5 (100%) | --- | --- | 8.55x | 0.040 |
| `sim_syntax_buggy_coder` | `with_facts` | SIM_CAL | 100.0% | 0.0% | 0/0 (100%) | --- | --- | 23.6x | 0.030 |
| `sim_syntax_buggy_coder` | `facts+repair` | SIM_CAL | 100.0% | 0.0% | 14/14 (100%) | 0.0% | 66.7% | 20.3x | 0.070 |
| `sim_strong_frontier` | `no_facts` | SIM_CAL | 83.3% | 16.7% | 2/2 (100%) | --- | --- | 23.2x | 0.030 |
| `sim_strong_frontier` | `with_facts` | SIM_CAL | 100.0% | 0.0% | 0/0 (100%) | --- | --- | 15.8x | 0.040 |
| `sim_strong_frontier` | `facts+repair` | SIM_CAL | 100.0% | 0.0% | 6/6 (100%) | 66.7% | 66.7% | 19.5x | 0.050 |
| **Global Total (19 runs)** | --- | 1S+9L+9C | --- | --- | **78/78 (100.0%)** | --- | --- | --- | --- |

**Key Takeaways:**
- **Static Grounding Dramatically Improves Live LLMs:** Providing `FunctionStaticFacts` lifted live `ornith:9b` tier-selection accuracy from **41.7% → 91.7%** (+50.0 pp, halving overconfidence from 16.7% → 8.3% and boosting pure-numeric speedup from **2.64x → 19.7x**) and lifted live `qwen4:35b-a3b` from **66.7% → 100.0%** (eliminating overconfidence from 8.3% → 0.0% and lifting speedup from **9.34x → 20.1x**). Conversely, tiny 1B models (`gemma3:1b`) struggled with strict schema compliance (8.3% tier accuracy), yet `pyblitz`'s safety net still guaranteed 100% end-to-end correctness.
- **Self-Repair Lifts Live C99 Kernel Synthesis to 100% Pass@3:** On `qwen4:35b-a3b`, compiler and verifier counterexample feedback lifted Tier 3 C99 synthesis from **50.0% Pass@1 (3/6)** to **100.0% Pass@3 (6/6)**—repairing `dot_product`, `particle_kinetic_energy`, and `chaos_logistic` on attempt 2 and achieving **20.9x** pure-numeric geomean speedup. On `ornith:9b` (60.0% Pass@3), failed synthesis attempts cleanly fell back to deterministic AST codegen.
- **100% Soundness Catch Rate & Real Crash Isolation:** Across all 19 runs, **78/78 (100.0%)** unsafe planner proposals and broken/buggy synthesized kernels were caught by static vetoes, differential verification, or subprocess crash isolation (during development of the live harness, `ornith:9b` emitted a real segfaulting `dot_product` kernel, motivating subprocess crash-isolated verification for untrusted LLM C bodies). Additionally, **2/2 (100.0%)** live runtime canary fault-injection probes (latent `+1.0` bias in `dot_product` and `0.55` vs `0.5` drift in `particle_kinetic_energy`) tripped on the first checked call, returned the exact verified Tier 2/0 answer to the caller, and permanently latched `_tier3_enabled = 0`.

### 5.3 Cross-Compiler Baseline Comparison

We benchmarked `pyblitz` in an isolated environment (CPython 3.12.13 via `uv` python-build-standalone PGO+LTO, Cython 3.3.2, `mypy`/`mypyc` 2.5.0, Numba 0.68.1, NumPy 2.5.5, PyPy 8.0.1 / Python 3.11.17, Homebrew CPython 3.14.6 where `sys._jit.is_available() == False`, and hand-written `-O3 -ffast-math` C) across **13 workloads** and **45 adversarial traps** (`benchmarks/results_baselines.json`, including an atomic partial-mutation trap `[1.0, 2.0, "trap", 4.0]` and a `WeirdFloat` subclass trap on `impure_scale_in_place`).

#### Table 4: Four-Axis Cross-Compiler Summary (13 Workloads, 45 Adversarial Traps)

| Compiler / Baseline | Rewrite? | Compat: Normal (Full-Sound) | Boxed Geomean | Import+1stCall (ms) | Adversarial Traps (45) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| CPython 3.12.13 | No | 13/13 (13/13) | 1.00x | 53.71 | 45/45 (100.0%, 0 silent) |
| CPython 3.14.6 | No | 13/13 (13/13) | 0.83x | --- | 45/45 (100.0%, 0 silent) |
| **CPython 3.14 JIT** | No | unavailable | --- | --- | --- |
| **pyblitz (unmod. boxed)** | **No** | **13/13 (13/13)** | **52.1x** | **8.22** | **45/45 (100.0%, 0 silent)** |
| PyPy 8.0.1 (Py 3.11) | No | 13/13 (13/13) | 13.8x | 4.01 | 45/45 (100.0%, 0 silent) |
| Cython 3.3.2 (unmod.) | No | 13/13 (13/13) | 1.17x | 13.40 | 45/45 (100.0%, 0 silent) |
| mypyc 2.5.0 (unmod.) | No | 13/13 (13/13) | 0.79x | 16.65 | 45/45 (100.0%, 0 silent) |
| Numba 0.68.1 (unmod.) | No | 9/13 (0/13) | 8.85x* | 373.0 | 19/45 (42.2%, 10 silent) |
| mypyc (manual PEP 484) | Yes | 12/13 (6/13) | 5.54x | --- | 37/45 (82.2%, 6 silent) |
| Cython (manual cdef/mv) | Yes | 5/13 (0/13) | 42.2x† | 0.960 | 12/45 (26.7%, 8 silent) |

*Note:* Speedups in Tables 4–5 are measured relative to PGO+LTO CPython 3.12.13 (Homebrew CPython 3.14.6 runs at 0.83x relative to the PGO 3.12 build and ships without `--enable-experimental-jit`). `$^*$`Numba's boxed geomean covers only the 9/13 workloads it compiles (0/13 full-sound) and includes LLVM closed-form folding of unchecked wrapping `int64` on `sum_squares_range` (silently corrupting `2**32`); `$^\dagger$`manually typed Cython covers only 5/13 workloads (0/13 full-sound, including unchecked `int64` folding).

#### Table 5: Zero-Copy Steady-State Speedups vs Hand-Written C, Numba+NumPy, and Typed Cython

| Zero-Copy Workload | CPython 3.12 (ms) | pyblitz T3 ZC | Hand-C (1T) | pyblitz / Hand-C | Numba + NumPy | Cython Typed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dot_product (array/ndarray)` | 5.08 | **198x** | 195x | **1.01x** | 39.7x | 42.2x |
| `nbody_energy N=350 (1T SIMD)` | 11.29 | **222x** | 227x | **0.98x** | 77.2x | 145x |
| `nbody_energy N=1000 (8-core SIMD)` | 93.68 | **646x** | 221x | **2.92x** | 81.0x | 141x |
| `particle_kinetic_energy (SoA)` | 21.47 | **918x** | 841x | **1.09x** | --- | --- |
| `particle_pairwise_repulsion (SoA)` | 32.83 | **682x** | 759x | **0.90x** | --- | --- |
| `safe_div_sqrt (array/ndarray)` | 3.27 | **98.2x** | --- | --- | 46.1x | 47.7x |
| `impure_scale_in_place N=10000 (array)` | 0.525 | **45.8x** | --- | --- | 260x | --- |
| **Geomean** | --- | **260x** | 362x | --- | 78.5x | 80.2x |

**Key Takeaways:**
- **The Pareto Frontier on Unmodified Python (`3.78x` Faster Than PyPy):** On unmodified Python without manual rewrites, `pyblitz` achieves **100% compatibility (13/13)**, **100% trap soundness (45/45, 0 silent corruptions)**, and **52.1x** boxed compute speedup—**3.78x faster than PyPy (13.8x)**, **44x faster than unmodified Cython (1.17x)**, and **66x faster than unmodified mypyc (0.79x)**, while staying inside standard CPython! Across individual compute kernels against PyPy, `pyblitz` dominates on `sum_squares_range` (**73,478x** vs 37.8x = **1,946x** PyPy via sound `__int128`-proven range folding), `particle_pairwise_repulsion` (**156x** vs 2.68x = **58.2x** PyPy), `nbody_energy` (**175x** vs 28.5x = **6.16x** PyPy), `ascii_wordcount` (**35.2x** vs 6.43x = **5.48x** PyPy), `monte_carlo_pi_lcg` (**130x** vs 50.2x = **2.59x** PyPy via bounded power-of-2 modulo strength reduction), `float_bench` (**20.1x** vs 8.16x = **2.46x** PyPy), `mandelbrot_count` (**33.4x** vs 20.2x = **1.66x** PyPy), `particle_kinetic_energy` (**2.59x** vs 1.66x = **1.57x** PyPy), and `safe_div_sqrt` (**25.8x** vs 19.4x = **1.33x** PyPy); on `dot_product` (100k boxed), 4-way guard-coalescing brings boxed performance to **0.92x** of PyPy (**14.6x** vs 16.0x) while zero-copy `array('d')` hits **198x** (**7.6x** faster than PyPy); on `impure_scale_in_place` ($N=10{,}000$), `pyblitz` achieves **3.27x** boxed with zero-partial-mutation atomicity and **45.8x** (0.0115 ms) on writable `array('d')` (**1.25x faster than PyPy's** 0.0143 ms). Only trivial single-call scalar microkernels (`int_cubic`) remain bounded by CPython's C-API call floor (1.27x via `METH_O` vs PyPy's in-loop tracing JIT at 45.0x).
- **Silent Corruption in Existing Static/JIT Compilers:** On the 45 adversarial traps, Numba `@njit` passes only **19/45 (42.2%, 0/13 full-sound)**, suffering **10 silent wrong results** (wrapping `int64` on `2**32`, silently returning `nan` for `math.sqrt(-4.0)`, and silently bypassing `WeirdFloat` in `impure_scale_in_place`), 4 wrong exceptions, and 12 compilation refusals (`TypingError`). Manually typed `mypyc` suffers **6 silent subclass corruptions** (37/45, 82.2%, 6/13 full-sound), and manually typed Cython suffers **8 silent corruptions** and 13 wrong exceptions (12/45, 26.7%). `pyblitz` achieves **45/45 (100%, 0 silent)**—and uniquely guarantees **zero partial mutation** on the `[1.0, 2.0, "trap", 4.0]` atomic trap.
- **AOT Cold Startup Advantage:** A deployed `pyblitz` drop-in AOT package imports, verifies SHA-256 digests, and executes its first call (`dot_product` + `nbody_energy`) in **8.22 ms** boxed (**8.40 ms** zero-copy)—**45.4x faster** than cold Numba (**373.0 ms**) and **27.3x faster** than disk-cached Numba (**224.3 ms**, which still pays `numba`/`llvmlite` import latency).
- **Matching or Beating Hand-Written C:** On zero-copy PEP 3118 `array('d')` and `PackedRecords` SoA inputs, `pyblitz`'s unmodified Python functions achieve **260x** geomean speedup across all 7 layouts (including the smaller $N=10{,}000$ atomic writable-`array('d')` `impure_scale_in_place` at **45.8x**), matching or exceeding single-threaded `-O3 -ffast-math` hand-written C within **0.90x–1.09x** on single-core workloads (`dot_product` 198x vs 195x, `nbody_energy` $N=350$ 222x vs 227x, `particle_kinetic_energy` 918x vs 841x, `particle_pairwise_repulsion` 682x vs 759x), outperforming manually rewritten Numba+NumPy (78.5x) and typed Cython (80.2x) by **3.2x–3.3x**, and surpassing single-threaded hand-written C by **2.92x** (**646x** vs 221x) on 8-core `nbody_energy` ($N=1000$).

---

## 6. Related Work

- **Static & Gradually-Typed Python Compilers:** Cython compiles annotated Python/Cython syntax to CPython C extensions, achieving near-C speed when programmers supply `cdef` types and typed memoryviews, while unmodified dynamic `.py` files largely remain bound to CPython C-API calls (1.17x in Table 4, comparable to `pyblitz` Tier 1). `mypyc` compiles PEP 484 type-annotated Python modules to C extensions, but requires manual annotations and either raises runtime `TypeError`s or silently bypasses custom subclass overrides (6 silent failures in Table 4). Shed Skin and Nuitka target whole-program static translation with restricted dynamic semantics or conservative object-level compilation.
- **Tracing & Method JITs for Python:** PyPy's meta-tracing JIT achieves strong speedups (13.8x) with 100% trap soundness on pure Python, but introduces CPython C-extension emulation overhead (`cpyext`). Numba compiles `@njit` numerical functions via LLVM, excelling on NumPy arrays while rejecting `list[dict]`, paying 224–373 ms startup/warmup latency, and silently wrapping `int64` overflows. CPython 3.13/3.14's specializing interpreter and experimental copy-and-patch JIT remain complementary as `pyblitz`'s Tier 0 fallback.
- **Speculative Optimization, Deoptimization & Tiered Execution:** Self, HotSpot, V8 (Ignition/Sparkplug/Maglev/TurboFan), and Graal/Truffle established tiered speculative compilation with guard-triggered deoptimization and polymorphic inline caches. `pyblitz` adapts these principles to **AOT CPython extensions**: all tiers are co-compiled AOT with coarse function-level pure-before-DEOPT re-execution, adaptive cooldown circuit breakers, and SHA-256-sealed deployment artifacts.
- **LLM-Assisted Compilation & Verified Code Synthesis:** Recent work explores LLMs for optimization pass ordering, decompilation, and Triton/CUDA kernel synthesis with test-driven repair. `pyblitz` demonstrates a principled architecture for integrating untrusted LLMs into a dynamic-language compiler: static AST analysis grounds the LLM and enforces non-negotiable vetoes, crash-isolated differential fuzzing audits every synthesized artifact, and a runtime canary self-heals residual divergence.

---

## 7. Limitations & Future Work

As detailed in Section 5 of [`docs/SOUNDNESS.md`](../docs/SOUNDNESS.md), `pyblitz` has clear, bounded limitations:

1. **Tier 3 FP Reassociation & Non-Propagating `NaN`:** Tier 3 trades strict IEEE-754 bit-exactness for SIMD/parallel throughput within `rtol`, and checks `isfinite()` at kernel exit rather than per inner-loop operation. Bit-exact workloads should clamp to Tier 2.
2. **Closed-World Internal Helper Snapshot & Built-in Shadowing:** Inlined sibling helpers and pure built-ins are resolved statically at compile time and do not observe post-compilation monkey-patching of module globals.
3. **Signal Latency During GIL-Released C Loops:** Long-running Tier 3 kernels inside `Py_BEGIN_ALLOW_THREADS` defer `SIGINT` delivery until the C loop returns; periodic chunked signal polling is a natural extension.
4. **Mid-Loop Exceptions in General Non-Atomic Tier 1 Impure Functions:** Single-container elementwise in-place functions (`atomic_inplace_target`, e.g., `impure_scale_in_place`) now run under Two-Phase Atomic Validate-Then-Mutate and propagate `EXEC_PYERR` with zero partial mutation; general non-atomic impure Tier 1 functions (e.g., multi-container mutations or conditional `append`s) still fall back to Tier 0 on `fail:`, which could replay earlier writes (fixable by extending direct `EXEC_PYERR` propagation post-write).
5. **Concurrent Mutation of Zero-Copy Buffers:** While PEP 3118 `PyObject_GetBuffer` prevents buffer resizing during GIL-released Tier 3 execution, another Python thread mutating buffer elements in-place concurrently would constitute a data race.
6. **Memory Safety of Opt-in LLM C-Kernel Synthesis:** While deterministic AST codegen is the default (`synthesize_c_kernel=False`), opt-in custom C synthesis is verified dynamically (and via subprocess crash isolation in our evaluation harness) rather than via formal memory-safety proofs or SFI sandboxing; targeting a memory-safe Rust/PyO3 backend or verified C subset is compelling future work.

---

## 8. Conclusion

`pyblitz` demonstrates that plain, unmodified Python can decisively outperform tracing JITs and match or surpass single-threaded hand-written C speed (**53.1x** boxed geomean across 14 PyPerformance/scientific kernels, **52.1x** boxed—**3.78x faster than PyPy**—and **260x** zero-copy geomean across 7 layouts against real compiler baselines, up to **918x** on SoA `particle_kinetic_energy` and **646x** on 8-core `nbody_energy`) while maintaining **100% unmodified compatibility**, **100% adversarial trap soundness (45/45, 0 silent corruptions, with zero-partial-mutation atomicity)**, and **8.22 ms** cold AOT startup. By grounding untrusted AI planning and kernel synthesis inside deterministic static invariants, a 4-tier guarded execution ladder, soundness-preserving `__int128`/modulo/atomic-commit proofs, adversarial differential fuzzing, SHA-256-sealed artifacts, and runtime self-healing canaries, `pyblitz` establishes a rigorous blueprint for safe AI-assisted speculative compilation of dynamic languages.
