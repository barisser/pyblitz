"""AI-guided multi-tiered speculative compiler for Python."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import Any, Iterable

from ._version import __version__
from .artifact_builder import build_aot_artifact
from .c_exporter import CExportResult, export_c_module
from .compiler import SpeculativeCompiler
from .decorator import spec_compile
from .models import (
    CompilationPlan,
    CompiledFunction,
    FunctionStaticFacts,
    GatePolicy,
    TierSpec,
    VerificationReport,
)
from .packed import PackedRecords
from .runner import run_python_script

jit = spec_compile
export_c = export_c_module

_AUTO_IMPL_LOCK = threading.Lock()


def _get_auto_runtime() -> ModuleType:
    """Return the auto-acceleration runtime without triggering `import pyblitz.auto` side effects."""
    mod = sys.modules.get("pyblitz.auto")
    if mod is not None:
        return mod
    mod = sys.modules.get("pyblitz._auto_impl")
    if mod is not None:
        return mod
    with _AUTO_IMPL_LOCK:
        mod = sys.modules.get("pyblitz.auto") or sys.modules.get("pyblitz._auto_impl")
        if mod is not None:
            return mod
        auto_path = Path(__file__).resolve().parent / "auto.py"
        spec = importlib.util.spec_from_file_location("pyblitz._auto_impl", str(auto_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load pyblitz auto runtime from {auto_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["pyblitz._auto_impl"] = mod
        spec.loader.exec_module(mod)
        return mod


def enable(
    include: str | Iterable[str] | None = None,
    exclude: str | Iterable[str] | None = None,
    lazy: bool = True,
    verbose: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Enable automatic native acceleration for imported modules and ``__main__`` functions."""
    return _get_auto_runtime().enable(
        include=include,
        exclude=exclude,
        lazy=lazy,
        verbose=verbose,
        cache_dir=cache_dir,
    )


def disable() -> None:
    """Disable automatic acceleration and cleanly restore all original functions & hooks."""
    mod = sys.modules.get("pyblitz.auto") or sys.modules.get("pyblitz._auto_impl")
    if mod is not None:
        mod.disable()


def accelerate(
    target: Any = None,
    *,
    lazy: bool = False,
    verbose: bool = False,
    cache_dir: str | Path | None = None,
) -> Any:
    """Accelerate a function, module (or module name), or caller's module globals."""
    return _get_auto_runtime().accelerate(
        target,
        lazy=lazy,
        verbose=verbose,
        cache_dir=cache_dir,
    )


def status() -> dict[str, Any]:
    """Return auto-acceleration status, active tiers, and tracked functions."""
    return _get_auto_runtime().status()


def stats() -> dict[str, dict[str, int]]:
    """Return live per-function tier-hit, zero-copy, parallel, and deopt counters."""
    return _get_auto_runtime().stats()


def reset_stats() -> None:
    """Reset live runtime telemetry counters for all auto-accelerated functions."""
    mod = sys.modules.get("pyblitz.auto") or sys.modules.get("pyblitz._auto_impl")
    if mod is not None:
        mod.reset_stats()


class _AutoEntrypoint:
    """Callable entrypoint supporting `import pyblitz; pyblitz.auto()` with zero side effects on import."""

    def __call__(
        self,
        include: str | Iterable[str] | None = None,
        exclude: str | Iterable[str] | None = None,
        lazy: bool = True,
        verbose: bool = False,
        cache_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        return enable(
            include=include,
            exclude=exclude,
            lazy=lazy,
            verbose=verbose,
            cache_dir=cache_dir,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(_get_auto_runtime(), name)

    def __repr__(self) -> str:
        return "<pyblitz.auto entrypoint (call pyblitz.auto() to enable)>"


auto = _AutoEntrypoint()


__all__ = [
    "__version__",
    "CExportResult",
    "CompilationPlan",
    "CompiledFunction",
    "FunctionStaticFacts",
    "GatePolicy",
    "PackedRecords",
    "SpeculativeCompiler",
    "TierSpec",
    "VerificationReport",
    "accelerate",
    "auto",
    "build_aot_artifact",
    "disable",
    "enable",
    "export_c",
    "export_c_module",
    "jit",
    "reset_stats",
    "run_python_script",
    "spec_compile",
    "stats",
    "status",
]
