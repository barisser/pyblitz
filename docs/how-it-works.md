# How It Works

Most Python accelerators force a painful trade-off: either stay slow and 100% compatible (CPython), or rewrite your code in a restricted subset where edge cases can crash or silently return wrong answers.

`pyblitz` solves this through **safety ring-fencing** — separating aggressive native optimization from runtime correctness.

---

## Why Safety Ring-Fencing Wins

Other Python acceleration tools fall into one of three traps:

1. **Play it safe → stay slow** *(Cython / mypyc on unmodified `.py`)*: Without speculative ring-fencing, a compiler must assume every `+` or `xs[i]` might receive a huge arbitrary-precision integer, a custom subclass, or a string. It falls back to generic CPython calls everywhere (`~1–2×` speedup) unless you manually rewrite your code with static C types.
2. **Go fast → break compatibility or silently lie** *(Numba `@njit`)*: Rejects dynamic Python features (`TypingError` on `list[dict]`, undecorated helpers, mixed types) and assumes fixed 64-bit integers never overflow — causing **10 silent wrong results** in our 45-trap benchmark suite.
3. **Replace the runtime → split the ecosystem** *(PyPy)*: Fast on single-threaded boxed loops (`~14×`), but a separate interpreter whose C-API emulation (`cpyext`) adds friction with CPython wheels (PyTorch/NumPy) and stays single-threaded under the GIL.

Because `pyblitz` **ring-fences** its fast native tiers — checking inputs at entry, never mutating state before commit, verifying results at exit (`isfinite()`), and falling back cleanly to strict native or original Python — it can optimize the common path far more aggressively with **zero silent bugs**:

- **Automatic multi-core parallelism:** Releases the GIL on pure loops and safely streams read-only `list[float]` across all CPU cores without manual `prange`/OpenMP rewrites.
- **Scoped SIMD & vector math:** Applies NEON/AVX2 SIMD and fast math *only* inside ring-fenced Tier 3 kernels; if `NaN` or `±Inf` ever occurs, it discards the speculative result and re-runs strict IEEE-754 Tier 2.
- **Zero-copy polymorphism on unmodified code:** Pass a `list[float]` for multi-core boxed streaming (~130–800×), or pass `array('d')`, `memoryview`, 1D NumPy arrays, or `PackedRecords` to the *exact same function* for zero-copy SIMD (~1,000–4,000×).
- **Atomic in-place safety:** Even mutating loops (`xs[i] *= scale`) validate every element before modifying a single slot, so mid-loop errors leave your container 100% untouched.

!!! note "Where `pyblitz` shines (and where it stays out of the way)"
    Ring-fencing shines on **CPU-bound loops** — numerical math, simulations, array/vector processing, record scans, and string parsing. It won't speed up I/O, network calls, or heavy object-oriented framework glue; those automatically remain in standard CPython (Tier 0) with zero risk.

---

## How It Works Without AI (100% Local, Zero API Keys)

By default (`provider="offline"`), **`pyblitz` uses no AI, no API keys, and makes zero network calls.** Every benchmark speedup comes from a deterministic pure-Python compiler running locally on your machine:

1. **AST Static Analysis (`static_analyzer.py`):** Uses Python's built-in `inspect.getsource()` and `ast.parse()` to inspect loops, inferred types, purity, overflow headroom, and container layouts.
2. **Offline Tier Policy (`ai_planner.py`):** Deterministic rules select which safety tiers to compile based on the static facts.
3. **C11 Code Generation & Optimization Passes (`c_codegen.py`, `opt_*.py`):** Emits a CPython C extension with entry type guards plus pattern-matched optimization passes:
   - `opt_parallel.py` — Persistent `pthread` spin-pool for multi-core loop reductions.
   - `opt_par_pylist.py` — Safe GIL-held multi-core read-only streaming for plain `list[float]`.
   - `opt_simd_math.py` — Vectorizable C approximations for `exp`/`sin`/`cos`/`log` in Tier 3 loops.
   - `opt_simd_scan.py` — 64-byte NEON / 32-byte AVX2 string & byte scanning.
   - `opt_affine_lcg.py` & `opt_simd_mandel.py` — Bounds-check hoisting, bit-exact multi-core `O(log k)` jump-ahead LCG, and bit-exact SIMD escape-time loops.
4. **Local Compilation (`native_builder.py`):** Invokes your local `clang -O3` to build a native `.so` binary and caches it in `.pyblitz_cache/`.
5. **Differential Auto-Verification (`verifier.py`):** Fuzz-tests each native tier against your original Python function on normal inputs and adversarial traps (`0`, negative values, `NaN`, bigints, subclasses), automatically disabling any tier that disagrees.

!!! info "What about the optional AI mode?"
    `pyblitz` also includes an optional, opt-in LLM planner (`--provider gemini|openai|ollama`) for research and experimental custom C99 kernel synthesis. It only activates if you explicitly request it and provide **your own** `GEMINI_API_KEY`, `OPENAI_API_KEY`, or local Ollama server — and its output is still subject to hard static vetoes, crash-isolated subprocess verification, and the 4-tier fallback. Once compiled, cached `.so` files and sealed AOT artifacts have **zero AI calls at runtime**.

---

## The 4-Tier Safety Net

Every compiled function is wrapped in a fast C dispatcher (`METH_O` or `METH_FASTCALL`) that tries the fastest valid execution tier first and cleanly falls back if any assumption doesn't hold:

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

### Tier 3 — Turbo Native (Fastest)
- Runs only on **pure functions** (no side effects before completion).
- Uses scoped fast floating-point math (`#pragma clang fp reassociate(on) contract(fast)` — never global `-ffast-math`), NEON/AVX2 SIMD vectorization, a process-wide persistent spin-then-park worker pool across CPU performance cores, and zero-copy buffer access (`array('d')`, `memoryview`, 1D NumPy `float64`, `PackedRecords`).
- Runs an `isfinite()` exit barrier outside the fast-math kernel: if `NaN` or `±Inf` ever appears, it discards the speculative result and transparently re-runs in Tier 2.

### Tier 2 — Strict Guarded Native
- Uses **exact CPython type checks** (`PyLong_CheckExact`, `PyFloat_CheckExact`, `PyList_CheckExact`, `PyDict_CheckExact`, `PyUnicode_CheckExact`) so custom Python subclasses (`class WeirdInt(int)`) are never silently bypassed.
- Strict IEEE-754 floating-point order (no fast-math) and checked 64-bit integer arithmetic (`__builtin_*_overflow` or proven `__int128` range bounds) with Python-exact floor division `//` and modulo `%`.
- If an integer overflows 64 bits, a list contains an unexpected type, or division by zero occurs, Tier 2 returns a clean `DEOPT_*` status without mutating state or raising early.

### Tier 1 — Conservative Native (CPython C-API)
- Uses the CPython C-API (`PyNumber_*`, `PyObject_GetItem`) natively, handling arbitrary-precision Python `int`, mixed numeric types, and custom subclasses.
- For single-container elementwise in-place mutations (`xs[i] = ...`), runs a **Two-Phase Atomic Validate-Then-Mutate** kernel: every element is validated and computed before a single slot is written, so an exception mid-loop leaves the container 100% untouched.
- For general multi-container mutations, tracks `_did_mutate` so post-mutation exceptions propagate directly without ever replaying side effects in Tier 0.

### Tier 0 — Original Python
- Your original, unmodified Python function. Guarantees 100% Python semantics for any unsupported type, exception, or dynamic feature.

---

## Built-In Runtime Safeguards

- **Adaptive Deopt Circuit-Breaker:** If a caller repeatedly passes inputs that trigger deoptimization (e.g., bigints or mixed-type lists), `pyblitz` automatically cools down speculative tiers to avoid repeated guard overhead, then periodically probes again when normal inputs return.
- **Shadow-Check Canary (Optional):** When enabled (`--canary N`), every *N*-th Tier 3 call is shadow-checked against Tier 2/0; any unexpected divergence atomically latches Tier 3 off.
- **Static Hard Vetoes:** Functions using dynamic hazards (`eval`, `exec`, `globals`, unknown external callees) are automatically kept in Python (Tier 0) and never speculatively compiled.
- **Process-Wide Shared Spin-Pool:** All compiled functions in a process share a single persistent worker pool (via `PyCapsule`) with contention auto-yield, preventing thread explosion and avoiding oversubscription when your own Python threads call compiled kernels concurrently.

---

## Sealed AOT Artifacts (Zero Runtime Dependencies)

Beyond interactive `pyblitz.auto()` and `@pyblitz.jit`, you can compile a Python module ahead of time into a self-contained, SHA-256-verified package:

```bash
pyblitz build my_kernels.py -o dist/ --as-module --portable
```

The generated package contains:

- Verified native `.so` binaries for each compiled function
- A drop-in `__init__.py` loader that verifies SHA-256 checksums before loading
- `manifest.json` and `verification.json` recording the fuzz/equivalence proofs
- **Zero dependency on `pyblitz`, `clang`, or any AI provider at deployment time**
