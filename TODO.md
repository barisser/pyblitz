# blitzpy Engineering Roadmap & TODO

Vision: Make plain Python approach C/Rust speed via **static-analysis-grounded AI compilation** with a **4-tier gated execution ladder**, **confidence-driven gate elision**, **zero-copy native layouts**, and **adversarial verification**.

## Milestone 1: Foundation & Regression Tests
- [x] Deterministic AST static analyzer (`static_analyzer.py`) separating hard facts vs speculative clues
- [x] Pluggable AI planner (`ai_planner.py`: `offline`, `gemini`, `openai`, `ollama`) with 4-tier gate policy
- [x] Multi-tier CPython 3.14 C-API extension codegen + `clang -O3` cache (`c_codegen.py`, `native_builder.py`)
- [x] Adversarial differential verifier with auto-demotion of unsafe tiers (`verifier.py`)
- [x] Automated `unittest` regression suite covering all tiers, traps, cache hits, and auto-demotion (`tests/test_compiler.py`)

## Milestone 2: Real-World Ergonomics (`@spec_compile` & Whole-Script Runner)
- [x] `@spec_compile` decorator (`decorator.py`) with automatic sibling module helper discovery & telemetry
- [x] Whole-script CLI runner (`runner.py` / `python3 -m blitzpy.cli <script.py>`) with CPython wall-clock comparison

## Milestone 3: AI Kernel Synthesis + Automated Self-Repair Loop
- [x] Live LLM C-kernel synthesis mode (`synthesize_tier3_kernel`) injecting custom C bodies inside the verified DEOPT harness
- [x] Compiler-error & verifier-counterexample self-repair loop (`compiler.py`, `max_repair_attempts`) with deterministic fallback
- [x] Offline mock-LLM repair test proving recovery from both broken C syntax and semantic bugs

## Milestone 4: Adaptive Runtime Gate Controller (Polymorphic Call-Site Protection)
- [x] Track consecutive deopt streaks (`_t3_deopt_streak`, `_t2_deopt_streak`) inside the C dispatcher
- [x] Circuit-breaker cooldown (`_deopt_threshold`, `_cooldown_period`) bypassing failing aggressive tiers with periodic re-probing
- [x] Expose bypass telemetry (`t3_bypassed`, `t2_bypassed`) and verify polymorphic recovery in tests

## Milestone 5: Zero-Copy Native Layouts (True C Speed on $O(N)$ Workloads)
- [x] PEP 3118 buffer protocol fast path in Tier 3 (`array('d')`, `array('q')`, `memoryview`) via `PyObject_GetBuffer`
- [x] `PackedRecords` SoA container (`packed.py`) enabling zero-copy `double *restrict` SIMD on record loops while staying 100% CPython-compatible

## Milestone 6: Expanded Python Language Coverage & End-to-End Benchmarks
- [x] Support `while` loops, `break`, `continue`, `min`/`max`, `and`/`or`/`not`, and zero-copy ASCII `bytes`/`bytearray`/`str` scanning (`PyUnicode_1BYTE_DATA`) with safe non-ASCII Unicode DEOPT
- [x] Standalone runnable examples (`examples/physics_sim.py`, `examples/text_scan.py`)
- [x] Full end-to-end verification + benchmark report (boxed Python lists/dicts + zero-copy `array`/`PackedRecords`)

## Next Horizons (v2)
- [ ] Rust (`rustc` / PyO3) alternative backend for safe multithreading (`rayon`) & memory-safe allocations
- [ ] Background async JIT tiering (compile cold→hot in worker thread while Tier 0 runs, atomic pointer swap)
- [ ] Profile-guided feedback loop feeding observed runtime type histograms back to the static AI planner
- [ ] List/dict allocation & return-value support (functions that construct and return new lists/arrays/dicts)
