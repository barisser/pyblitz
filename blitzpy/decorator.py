"""@spec_compile decorator for transparent multi-tier compilation of Python functions."""

from __future__ import annotations

import functools
import inspect
from pathlib import Path
import threading
from typing import Any, Callable

from .compiler import SpeculativeCompiler
from .models import CompiledFunction


def _discover_module_helpers(fn: Callable[..., Any]) -> dict[str, Callable[..., Any]]:
    helpers: dict[str, Callable[..., Any]] = {}
    mod_name = getattr(fn, "__module__", None)
    fn_globals = getattr(fn, "__globals__", None) or {}
    for name, obj in fn_globals.items():
        if name == fn.__name__ or not callable(obj):
            continue
        # Unwrap already-decorated @spec_compile functions
        raw = getattr(obj, "__wrapped__", obj)
        if inspect.isfunction(raw) and getattr(raw, "__module__", None) == mod_name:
            helpers[name] = raw
    return helpers


class SpecCompiledWrapper:
    """Callable wrapper preserving Python function metadata + compiler telemetry."""

    def __init__(
        self,
        fn: Callable[..., Any],
        compiler: SpeculativeCompiler,
        lazy: bool = False,
        force_tier3: bool = False,
    ) -> None:
        self.__wrapped__ = fn
        self._compiler = compiler
        self._lazy = lazy
        self._force_tier3 = force_tier3
        self._compiled: CompiledFunction | None = None
        self._compile_lock = threading.Lock()
        functools.update_wrapper(self, fn)
        if not lazy:
            self._ensure_compiled()

    def _ensure_compiled(self) -> CompiledFunction:
        if self._compiled is None:
            with self._compile_lock:
                if self._compiled is None:
                    helpers = _discover_module_helpers(self.__wrapped__)
                    self._compiled = self._compiler.compile_function(
                        self.__wrapped__,
                        helper_functions=helpers,
                        force_tier3=self._force_tier3,
                    )
        return self._compiled

    @property
    def compiled(self) -> CompiledFunction:
        return self._ensure_compiled()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            return self.__wrapped__(*args, **kwargs)
        cf = self._ensure_compiled()
        return cf(*args)

    def stats(self) -> dict[str, Any]:
        return self._ensure_compiled().stats()

    def reset_stats(self) -> None:
        self._ensure_compiled().reset_stats()

    def set_max_tier(self, max_tier: int) -> None:
        self._ensure_compiled().set_max_tier(max_tier)


def spec_compile(
    fn: Callable[..., Any] | None = None,
    *,
    provider: str = "offline",
    model: str | None = None,
    cache_dir: str | Path = ".blitzpy_cache",
    tier3_confidence_threshold: float = 0.90,
    trust_elide_entry_gates: bool = False,
    lazy: bool = False,
    force_tier3: bool = False,
    rebuild: bool = False,
) -> Any:
    """Decorate any Python function to compile it via the multi-tier speculative compiler.

    Usage:
        @spec_compile
        def dot(a, b): ...

        @spec_compile(provider="gemini", lazy=True)
        def energy(particles): ...
    """
    compiler = SpeculativeCompiler(
        provider=provider,
        model=model,
        cache_dir=cache_dir,
        tier3_confidence_threshold=tier3_confidence_threshold,
        trust_elide_entry_gates=trust_elide_entry_gates,
        rebuild=rebuild,
    )

    def decorator(target: Callable[..., Any]) -> SpecCompiledWrapper:
        return SpecCompiledWrapper(
            target,
            compiler=compiler,
            lazy=lazy,
            force_tier3=force_tier3,
        )

    if fn is not None:
        return decorator(fn)
    return decorator
