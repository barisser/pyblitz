"""Whole-script compiler & runner (`cli.py run <script.py>`).

Loads a target Python script, statically analyzes all top-level functions, compiles
eligible functions with cross-function helper inlining, injects multi-tier native
dispatchers back into the script's globals, runs `main()` (or `__main__` block),
and reports telemetry + optional CPython wall-clock speedup.
"""

from __future__ import annotations

import ast
import inspect
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .compiler import SpeculativeCompiler
from .models import CompiledFunction


@dataclass
class ScriptRunResult:
    script_path: str
    compiled_functions: dict[str, CompiledFunction]
    skipped_functions: dict[str, str]
    native_wall_ms: float
    cpython_wall_ms: float | None
    return_value: Any


def _load_script_namespace(script_path: Path, run_main_guard: bool = False) -> dict[str, Any]:
    source = script_path.read_text(encoding="utf-8")
    code = compile(source, str(script_path), "exec")
    mod_name = "__main__" if run_main_guard else "_pyblitz_loaded_script"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(script_path)
    prev = sys.modules.get(mod_name)
    if not run_main_guard:
        sys.modules[mod_name] = mod
    try:
        exec(code, mod.__dict__)
    finally:
        if not run_main_guard:
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
    return mod.__dict__


def _extract_main_guard_ast(source: str) -> ast.Module | None:
    tree = ast.parse(source)
    main_stmts: list[ast.stmt] = []
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ):
            main_stmts.extend(node.body)
    if not main_stmts:
        return None
    mod = ast.Module(body=main_stmts, type_ignores=[])
    ast.fix_missing_locations(mod)
    return mod


def run_python_script(
    script_path: str | Path,
    provider: str = "offline",
    model: str | None = None,
    cache_dir: str | Path | None = None,
    compare_cpython: bool = True,
    rebuild: bool = False,
) -> ScriptRunResult:
    path = Path(script_path).resolve()
    source = path.read_text(encoding="utf-8")

    # 1. Load module definitions without triggering `if __name__ == "__main__":`
    ns = _load_script_namespace(path, run_main_guard=False)

    # 2. Collect all top-level user functions defined in this script
    user_funcs: dict[str, Callable[..., Any]] = {}
    for name, obj in ns.items():
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == "_pyblitz_loaded_script":
            user_funcs[name] = obj

    compiler = SpeculativeCompiler(
        provider=provider,
        model=model,
        cache_dir=cache_dir,
        rebuild=rebuild,
    )

    compiled_funcs: dict[str, CompiledFunction] = {}
    skipped_funcs: dict[str, str] = {}

    for name, fn in user_funcs.items():
        if name == "main":
            skipped_funcs[name] = "entrypoint_orchestrator"
            continue
        helpers = {hname: hfn for hname, hfn in user_funcs.items() if hname != name}
        try:
            cf = compiler.compile_function(fn, helper_functions=helpers)
            if cf.native_module is not None:
                compiled_funcs[name] = cf
                ns[name] = cf  # Hot-swap into module globals!
            else:
                skipped_funcs[name] = f"{cf.plan.gate_policy.value}: {cf.plan.rationale}"
        except Exception as exc:
            skipped_funcs[name] = f"codegen_fallback({exc})"

    # 3. Execute script with compiled functions injected
    main_guard = _extract_main_guard_ast(source)
    t0 = time.perf_counter()
    ret_val = None
    if "main" in ns and callable(ns["main"]):
        ret_val = ns["main"]()
    elif main_guard is not None:
        exec(compile(main_guard, str(path), "exec"), ns)
    native_wall_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Optional unmodified CPython comparison run
    cpython_wall_ms: float | None = None
    if compare_cpython:
        py_ns = _load_script_namespace(path, run_main_guard=False)
        t1 = time.perf_counter()
        if "main" in py_ns and callable(py_ns["main"]):
            py_ns["main"]()
        elif main_guard is not None:
            exec(compile(main_guard, str(path), "exec"), py_ns)
        cpython_wall_ms = (time.perf_counter() - t1) * 1000.0

    return ScriptRunResult(
        script_path=str(path),
        compiled_functions=compiled_funcs,
        skipped_functions=skipped_funcs,
        native_wall_ms=native_wall_ms,
        cpython_wall_ms=cpython_wall_ms,
        return_value=ret_val,
    )
