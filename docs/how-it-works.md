# How It Works

Most Python accelerators force a painful trade-off: either stay slow and 100% compatible (CPython), or rewrite your code in a restricted subset where edge cases can crash or silently return wrong answers.

`pyblitz` solves this by separating **speculative native optimization** from **runtime correctness**.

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
