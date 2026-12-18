# API & CLI Reference

## Python API

All public helpers are exported directly from the top-level `pyblitz` package.

### `pyblitz.auto(...)` / `import pyblitz.auto`

Enable automatic native acceleration for `__main__` and subsequently imported user modules.

```python
pyblitz.auto(
    include: str | Iterable[str] | None = None,
    exclude: str | Iterable[str] | None = None,
    lazy: bool = True,
    verbose: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]
```

- **`include`**: Module name(s) or prefix(es) to restrict acceleration to (default: all non-stdlib, non-`site-packages` user modules).
- **`exclude`**: Module name(s) or prefix(es) to skip.
- **`lazy`**: If `True` (default), compile each function on first call; if `False`, compile eagerly on import.
- **`verbose`**: Print a line whenever a function is accelerated or skipped.
- **`cache_dir`**: Override the compiled `.so` cache directory (default: `$PYBLITZ_CACHE_DIR`, `./.pyblitz_cache`, or system temp dir).

`import pyblitz.auto` is a 1-line shorthand for `import pyblitz; pyblitz.auto()`.

---

### `pyblitz.enable(...)` and `pyblitz.disable()`

- `pyblitz.enable(...)` accepts the same arguments as `pyblitz.auto(...)`.
- `pyblitz.disable()` removes the `sys.meta_path` import hook and cleanly restores every accelerated function to its original Python function.

---

### `@pyblitz.jit` / `@pyblitz.spec_compile`

Decorator to explicitly compile a single Python function into a multi-tier native extension.

```python
@pyblitz.jit
def my_kernel(xs: list[float]) -> float:
    ...
```

The returned callable supports:

- `fn(*args)` — Execute through the multi-tier native dispatcher.
- `fn.stats() -> dict[str, int]` — Live telemetry counters (`tier3_hits`, `tier2_hits`, `tier1_hits`, `tier0_hits`, `zerocopy_hits`, `parallel_hits`, `deopt_*`, `canary_*`).
- `fn.reset_stats()` — Reset counters to zero.

---

### `pyblitz.accelerate(...)`

Accelerate a single function, a module (or module name), or the caller's module globals on demand:

```python
pyblitz.accelerate(
    target: Any = None,
    *,
    lazy: bool = False,
    verbose: bool = False,
    cache_dir: str | Path | None = None,
) -> Any
```

---

### Telemetry: `status()`, `stats()`, `reset_stats()`

- `pyblitz.status() -> dict[str, Any]` — Active auto-mode state, tracked modules, and compiled function summary.
- `pyblitz.stats() -> dict[str, dict[str, int]]` — Per-function tier hits, zero-copy hits, parallel hits, and deopt counts across all auto-accelerated functions.
- `pyblitz.reset_stats() -> None` — Reset all auto-accelerated telemetry counters.

---

### `pyblitz.PackedRecords`

Zero-copy Structure-of-Arrays (SoA) container for `list[dict[str, float]]` record collections:

```python
from pyblitz import PackedRecords

soa = PackedRecords.from_dicts([{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}])
len(soa)        # 2
soa[0]["x"]     # 1.0 (full Python sequence compatibility)
```

Passing `soa` to any compiled `list[dict]` kernel automatically activates zero-copy SIMD + multi-core execution with zero code changes to the kernel.

---

### `pyblitz.SpeculativeCompiler` & `pyblitz.build_aot_artifact`

Lower-level programmatic APIs for custom compilation pipelines, helper-function binding, or generating sealed AOT modules:

```python
from pyblitz import SpeculativeCompiler, build_aot_artifact

compiler = SpeculativeCompiler(provider="offline")
cf = compiler.compile_function(my_fn, helper_functions={"helper": helper_fn})
result = cf(arg1, arg2)
```

---

## Command-Line Interface (`pyblitz`)

Invoke via `pyblitz <command>` (or `python3 -m pyblitz <command>`).

| Command | Description |
| :--- | :--- |
| `pyblitz --version` | Print installed `pyblitz` version. |
| `pyblitz run <script.py> [--no-compare] [--rebuild]` | Compile (cached) and execute a Python script with live tier telemetry and optional CPython comparison. |
| `pyblitz build <script.py> -o <out_dir> [--as-module] [--portable] [--canary N]` | Compile a Python file into a SHA-256-sealed standalone AOT artifact or drop-in importable package (`--as-module`). |
| `pyblitz inspect <artifact_dir>` | Inspect a built artifact's `manifest.json`, active tiers, fuzz proofs, and SHA-256 hashes. |
| `pyblitz bench [--rebuild] [--show-c <fn>]` | Run the built-in compiler verification, adversarial trap, and Hand-C parity benchmark suite. |
| `pyblitz check [--skip-tests] [--rebuild] [--update-baseline]` | *(Source checkout)* Run the full unit test, 14-kernel / 134-trap soundness, and 22-benchmark speed regression gate. |
| `pyblitz install-hooks` | *(Source checkout)* Install the repository pre-commit verification hook (`core.hooksPath=.githooks`). |

### Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `PYBLITZ_CACHE_DIR` | Directory for cached native `.so` builds (default: `./.pyblitz_cache` or system temp dir). |
| `PYBLITZ_FULL_PRECOMMIT=1` | Run the full unittest suite inside `.githooks/pre-commit`. |
