"""Standalone AOT Artifact & Drop-In Importable Module Builder (`pyblitz build`).

Supports two output modes:
  1. Drop-in Python package (`--as-module`):
       <out_dir>/<module_name>/
         ├── __init__.py        # Standard `import <module_name>` shim (SHA-256 verified,
         │                      # PYBLITZ_DISABLE_NATIVE=1 kill-switch, runtime canary)
         ├── _original.py       # Frozen original Python source (SHA-256 verified)
         ├── manifest.json      # Deterministic manifest with SHA-256 of every .so & .c
         ├── verification.json  # Auto-fuzzer differential verification proof log
         └── native/            # Frozen compiled .so binaries + auditable .c sources
  2. Standalone script bundle (default):
       <out_dir>/
         ├── run_artifact.py    # Zero-AI, zero-clang standalone CLI launcher
         ├── original_script.py
         ├── manifest.json
         ├── verification.json
         └── native/
"""

from __future__ import annotations

import hashlib
import inspect
import json
import platform
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .compiler import SpeculativeCompiler
from .models import CompiledFunction
from .runner import _load_script_namespace
from .verifier import generate_auto_fuzz_cases, verify_compiled_function


@dataclass
class ArtifactBuildResult:
    output_dir: Path
    manifest_path: Path
    verification_path: Path
    entrypoint_path: Path  # run_artifact.py or __init__.py
    as_module: bool
    module_name: str
    compiled_count: int
    kept_python_count: int
    all_verified: bool


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _clang_version() -> str:
    try:
        out = subprocess.check_output(["clang", "--version"], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip()
    except Exception:
        return "unknown"


MODULE_INIT_TEMPLATE = '''"""Auto-generated drop-in pyblitz AOT compiled module (zero AI, zero clang at runtime).

Usage:
    import {module_name}

Runtime controls:
    PYBLITZ_DISABLE_NATIVE=1   Emergency kill-switch (forces 100% Tier 0 pure Python)
    PYBLITZ_CANARY=<N>         Shadow-check Tier 3 every N calls & self-heal on divergence
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent
__pyblitz_manifest__: dict[str, Any] = json.loads(
    (_PKG_DIR / "manifest.json").read_text(encoding="utf-8")
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _load_verified_native(
    entry: dict[str, Any],
    orig_fn: Any,
    helpers: dict[str, Any],
    canary_interval: int,
    disable_native: bool,
) -> tuple[Any | None, Any | None, str]:
    if disable_native:
        return None, None, "disabled_by_env_killswitch"
    so_rel = entry.get("so_file")
    if not so_rel:
        return None, None, "kept_python"
    so_path = _PKG_DIR / so_rel
    if not so_path.exists():
        return None, None, "fallback_missing_so"
    if _sha256_file(so_path) != entry.get("so_sha256", ""):
        return None, None, "fallback_sha256_mismatch"

    mod_name = entry["module_name"]
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            return None, None, "fallback_load_error"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.register_fallbacks(orig_fn, helpers)
        active = set(entry.get("active_tiers", [0]))
        for t in (3, 2, 1):
            if t not in active:
                mod.disable_tier(t)
        if canary_interval > 0 and hasattr(mod, "set_canary"):
            mod.set_canary(canary_interval, 1e-7)
        return mod, mod.call, "native_verified"
    except Exception as exc:
        return None, None, f"fallback_exception({{exc.__class__.__name__}})"


# Verify frozen source integrity and execute it directly into this module's globals
# so internal calls (e.g., main() -> nbody_energy()) automatically invoke native tiers.
_ORIG_PATH = _PKG_DIR / "_original.py"
if _sha256_file(_ORIG_PATH) != __pyblitz_manifest__["source_sha256"]:
    raise RuntimeError("pyblitz artifact integrity error: _original.py SHA-256 mismatch!")

for _hint in __pyblitz_manifest__.get("pythonpath_hints", []):
    if _hint and os.path.isdir(_hint) and _hint not in sys.path:
        sys.path.insert(0, _hint)

_orig_source = _ORIG_PATH.read_text(encoding="utf-8")
_saved_name = __name__
__name__ = "_pyblitz_module_origin"
try:
    exec(compile(_orig_source, str(_ORIG_PATH), "exec"), globals())
finally:
    __name__ = _saved_name

_user_funcs = {{
    _k: _v
    for _k, _v in list(globals().items())
    if callable(_v) and getattr(_v, "__module__", None) == "_pyblitz_module_origin"
}}
for _fn in _user_funcs.values():
    try:
        _fn.__module__ = __name__
    except Exception:
        pass

_disable_native = _env_truthy("PYBLITZ_DISABLE_NATIVE")
_env_canary = os.environ.get("PYBLITZ_CANARY")
_canary_interval = (
    int(_env_canary)
    if (_env_canary is not None and _env_canary.strip().isdigit())
    else int(__pyblitz_manifest__.get("default_canary_interval", 0))
)

_pyblitz_loaded_mods: dict[str, Any] = {{}}
_pyblitz_load_statuses: dict[str, str] = {{}}

for _fn_name, _entry in __pyblitz_manifest__.get("functions", {{}}).items():
    if _fn_name not in _user_funcs:
        continue
    _orig_fn = _user_funcs[_fn_name]
    _helpers = {{_k: _v for _k, _v in _user_funcs.items() if _k != _fn_name}}
    _mod, _call, _status = _load_verified_native(
        _entry, _orig_fn, _helpers, _canary_interval, _disable_native
    )
    _pyblitz_load_statuses[_fn_name] = _status
    if _mod is not None and _call is not None:
        _pyblitz_loaded_mods[_fn_name] = _mod
        globals()[_fn_name] = _call


def __pyblitz_status__() -> dict[str, str]:
    """Return per-function native load / fallback status."""
    return dict(_pyblitz_load_statuses)


def __pyblitz_stats__() -> dict[str, dict[str, int]]:
    """Return per-function tier-hit, zero-copy, parallel, deopt, and canary counters."""
    return {{_k: _m.get_stats() for _k, _m in _pyblitz_loaded_mods.items()}}


def __pyblitz_reset_stats__() -> None:
    """Reset runtime telemetry counters for all compiled functions in this module."""
    for _m in _pyblitz_loaded_mods.values():
        _m.reset_stats()
'''


LAUNCHER_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated standalone pyblitz AOT launcher (zero AI, zero clang at runtime).

Verifies SHA-256 integrity of every compiled native `.so` against `manifest.json`,
supports `PYBLITZ_DISABLE_NATIVE=1` emergency kill-switch and runtime canary
self-healing, and transparently falls back to Tier 0 CPython if any binary is
missing, tampered, or fails to load.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


ARTIFACT_DIR = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _load_verified_native(
    entry: dict[str, Any],
    orig_fn: Any,
    helpers: dict[str, Any],
    canary_interval: int,
    disable_native: bool,
) -> tuple[Any | None, Any | None, str]:
    if disable_native:
        return None, None, "disabled_by_env_killswitch"
    so_rel = entry.get("so_file")
    if not so_rel:
        return None, None, "kept_python"
    so_path = ARTIFACT_DIR / so_rel
    if not so_path.exists():
        return None, None, "fallback_missing_so"
    if _sha256_file(so_path) != entry.get("so_sha256", ""):
        return None, None, "fallback_sha256_mismatch"

    mod_name = entry["module_name"]
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            return None, None, "fallback_load_error"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.register_fallbacks(orig_fn, helpers)
        active = set(entry.get("active_tiers", [0]))
        for t in (3, 2, 1):
            if t not in active:
                mod.disable_tier(t)
        if canary_interval > 0 and hasattr(mod, "set_canary"):
            mod.set_canary(canary_interval, 1e-7)
        return mod, mod.call, "native_verified"
    except Exception as exc:
        return None, None, f"fallback_exception({exc.__class__.__name__})"


def run_artifact(canary_interval: int | None = None, show_stats: bool = True) -> dict[str, Any]:
    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    if canary_interval is None:
        env_c = os.environ.get("PYBLITZ_CANARY")
        canary_interval = (
            int(env_c)
            if (env_c is not None and env_c.strip().isdigit())
            else int(manifest.get("default_canary_interval", 0))
        )
    disable_native = _env_truthy("PYBLITZ_DISABLE_NATIVE")

    for extra in manifest.get("pythonpath_hints", []):
        if extra and os.path.isdir(extra) and extra not in sys.path:
            sys.path.insert(0, extra)

    script_path = ARTIFACT_DIR / "original_script.py"
    source = script_path.read_text(encoding="utf-8")

    if _sha256_file(script_path) != manifest["source_sha256"]:
        raise RuntimeError("pyblitz artifact integrity error: original_script.py SHA-256 mismatch!")

    ns: dict[str, Any] = {"__name__": "_pyblitz_artifact_target", "__file__": str(script_path)}
    exec(compile(source, str(script_path), "exec"), ns)

    user_funcs = {
        name: obj
        for name, obj in ns.items()
        if callable(obj) and getattr(obj, "__module__", None) == "_pyblitz_artifact_target"
    }

    loaded_mods: dict[str, Any] = {}
    load_statuses: dict[str, str] = {}
    for fn_name, entry in manifest.get("functions", {}).items():
        if fn_name not in user_funcs:
            continue
        orig_fn = user_funcs[fn_name]
        helpers = {k: v for k, v in user_funcs.items() if k != fn_name}
        mod, fn_call, status = _load_verified_native(
            entry, orig_fn, helpers, canary_interval, disable_native
        )
        load_statuses[fn_name] = status
        if mod is not None and fn_call is not None:
            loaded_mods[fn_name] = mod
            ns[fn_name] = fn_call

    t0 = time.perf_counter()
    ret = None
    if "main" in ns and callable(ns["main"]):
        ret = ns["main"]()
    else:
        tree = ast.parse(source)
        main_stmts = []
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
        if main_stmts:
            m = ast.Module(body=main_stmts, type_ignores=[])
            ast.fix_missing_locations(m)
            exec(compile(m, str(script_path), "exec"), ns)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    telemetry = {name: mod.get_stats() for name, mod in loaded_mods.items()}
    if show_stats:
        print("=" * 94)
        print(f"  PYBLITZ AOT ARTIFACT RUN: {manifest['script_name']}  (wall={wall_ms:.2f}ms, canary={canary_interval})")
        print("=" * 94)
        print(f"{'Function':<28} {'Status':<26} {'T3':>5} {'T2':>5} {'T1':>5} {'T0':>5} {'ZC':>5} {'Par':>5} {'CanTrip':>7}")
        print("-" * 94)
        for fn_name, status in load_statuses.items():
            st = telemetry.get(fn_name, {})
            print(
                f"{fn_name:<28} {status:<26} "
                f"{st.get('tier3_hits', 0):>5} {st.get('tier2_hits', 0):>5} "
                f"{st.get('tier1_hits', 0):>5} {st.get('tier0_hits', 0):>5} "
                f"{st.get('zerocopy_hits', 0):>5} {st.get('parallel_hits', 0):>5} "
                f"{st.get('canary_trips', 0):>7}"
            )
        print("=" * 94)

    return {
        "return_value": ret,
        "wall_ms": wall_ms,
        "load_statuses": load_statuses,
        "telemetry": telemetry,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Run verified pyblitz AOT compiled artifact")
    p.add_argument("--canary", type=int, default=None, help="Override runtime canary interval (0=off)")
    p.add_argument("--quiet", action="store_true", help="Suppress telemetry table")
    args = p.parse_args()
    out = run_artifact(canary_interval=args.canary, show_stats=not args.quiet)
    if args.quiet:
        print(json.dumps({"return_value": out["return_value"], "load_statuses": out["load_statuses"]}))
'''


def build_aot_artifact(
    script_path: str | Path,
    output_dir: str | Path,
    as_module: bool = False,
    provider: str = "offline",
    model: str | None = None,
    default_canary_interval: int = 0,
    trust_elide_entry_gates: bool = False,
    portable: bool = False,
) -> ArtifactBuildResult:
    """Compile a Python file into a verified, SHA-256-sealed AOT artifact or drop-in Python module."""
    src_path = Path(script_path).resolve()
    module_name = src_path.stem.replace("-", "_")
    raw_out = Path(output_dir).resolve()
    out_dir = (raw_out / module_name) if (as_module and raw_out.name != module_name) else raw_out
    native_dir = out_dir / "native"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    native_dir.mkdir(parents=True, exist_ok=True)

    frozen_name = "_original.py" if as_module else "original_script.py"
    frozen_script = out_dir / frozen_name
    shutil.copy2(src_path, frozen_script)

    ns = _load_script_namespace(src_path, run_main_guard=False)
    user_funcs: dict[str, Callable[..., Any]] = {
        name: obj
        for name, obj in ns.items()
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == "_pyblitz_loaded_script"
    }

    compiler = SpeculativeCompiler(
        provider=provider,
        model=model,
        cache_dir=native_dir,
        trust_elide_entry_gates=trust_elide_entry_gates,
        rebuild=True,
    )

    manifest_functions: dict[str, Any] = {}
    verification_log: dict[str, Any] = {}
    compiled_count = 0
    kept_count = 0
    all_verified = True

    for name, fn in sorted(user_funcs.items()):
        if name == "main":
            continue
        helpers = {hname: hfn for hname, hfn in user_funcs.items() if hname != name}
        try:
            cf: CompiledFunction = compiler.compile_function(fn, helper_functions=helpers)
            fuzz_cases = generate_auto_fuzz_cases(cf.facts, cf.plan)
            report = verify_compiled_function(cf, fuzz_cases)
            if not report.all_passed:
                all_verified = False
                if cf.native_module is not None:
                    for t in (3, 2, 1):
                        cf.native_module.disable_tier(t)
                    report.active_tiers = [0]

            entry: dict[str, Any] = {
                "compile_decision": cf.plan.compile_decision,
                "provider": cf.plan.provider,
                "gate_policy": cf.plan.gate_policy.value,
                "confidence": cf.plan.confidence,
                "rationale": cf.plan.rationale,
                "parallel_reduction_var": cf.facts.parallel_reduction_var,
                "active_tiers": report.active_tiers,
                "disabled_tiers": report.disabled_tiers,
                "verified": report.all_passed,
            }

            if cf.so_path and cf.native_module is not None and any(t > 0 for t in report.active_tiers):
                so_p = Path(cf.so_path)
                c_p = so_p.with_name(cf.native_module.__name__ + ".c")
                entry["module_name"] = cf.native_module.__name__
                entry["so_file"] = f"native/{so_p.name}"
                entry["so_sha256"] = _sha256_file(so_p)
                if c_p.exists():
                    entry["c_file"] = f"native/{c_p.name}"
                    entry["c_sha256"] = _sha256_file(c_p)
                compiled_count += 1
            else:
                kept_count += 1

            manifest_functions[name] = entry
            verification_log[name] = {
                "all_passed": report.all_passed,
                "active_tiers": report.active_tiers,
                "disabled_tiers": report.disabled_tiers,
                "cases": [
                    {
                        "name": c.name,
                        "category": c.category,
                        "passed": c.passed,
                        "tier_used": c.tier_used,
                        "deopt_reason": c.deopt_reason,
                    }
                    for c in report.cases
                ],
            }
        except Exception as exc:
            kept_count += 1
            manifest_functions[name] = {
                "compile_decision": "keep_python",
                "gate_policy": "keep_python",
                "active_tiers": [0],
                "rationale": f"Build-time fallback to Tier 0: {exc}",
                "verified": True,
            }

    pkg_root = str(Path(__file__).resolve().parent.parent)
    manifest = {
        "schema_version": "1.0",
        "artifact_kind": "drop_in_module" if as_module else "standalone_script",
        "module_name": module_name,
        "script_name": src_path.name,
        "source_file": frozen_name,
        "source_sha256": _sha256_file(frozen_script),
        "python_version": sys.version.split()[0],
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX") or ".so",
        "platform": f"{platform.system()}-{platform.machine()}",
        "clang_version": _clang_version(),
        "default_canary_interval": default_canary_interval,
        "pythonpath_hints": [] if portable else [pkg_root],
        "functions": manifest_functions,
    }

    manifest_path = out_dir / "manifest.json"
    verification_path = out_dir / "verification.json"

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verification_path.write_text(
        json.dumps(verification_log, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if as_module:
        entrypoint_path = out_dir / "__init__.py"
        entrypoint_path.write_text(
            MODULE_INIT_TEMPLATE.format(module_name=module_name),
            encoding="utf-8",
        )
    else:
        entrypoint_path = out_dir / "run_artifact.py"
        entrypoint_path.write_text(LAUNCHER_TEMPLATE, encoding="utf-8")
        entrypoint_path.chmod(0o755)

    return ArtifactBuildResult(
        output_dir=out_dir,
        manifest_path=manifest_path,
        verification_path=verification_path,
        entrypoint_path=entrypoint_path,
        as_module=as_module,
        module_name=module_name,
        compiled_count=compiled_count,
        kept_python_count=kept_count,
        all_verified=all_verified,
    )
