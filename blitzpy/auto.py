"""Dead-simple zero-config automatic acceleration for blitzpy.

Supports three zero-friction workflows:

1. One-line zero-config magic import:
       import blitzpy.auto

   Automatically calls ``enable()``, accelerating both:
   - Newly imported user Python modules via a PEP 451 ``sys.meta_path`` hook
   - Top-level functions in ``__main__`` (already defined or defined later) via
     caller-globals scanning and Python 3.12+ ``sys.monitoring`` (``PY_START``)

2. Programmatic control & targeted acceleration:
       import blitzpy
       blitzpy.enable(include=..., exclude=..., lazy=True, verbose=False)
       blitzpy.accelerate()            # accelerates caller's module globals in-place
       blitzpy.accelerate(my_module)   # accelerates a module or module name in-place
       fast_fn = blitzpy.accelerate(fn)
       blitzpy.status()
       blitzpy.stats()
       blitzpy.disable()               # cleanly restores all original functions & hooks

3. Concise JIT decorator:
       @blitzpy.jit
       def dot(a, b): ...

Environment variables:
   BLITZPY_DISABLE_NATIVE=1   Emergency kill-switch (all auto-acceleration is a no-op)
   BLITZPY_AUTO_VERBOSE=1     Print concise acceleration summaries to stderr
   BLITZPY_CACHE_DIR=<path>   Override default native extension cache directory
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import importlib
import importlib.abc
import importlib.machinery
import inspect
import os
from pathlib import Path
import site
import sys
import sysconfig
import tempfile
import threading
from types import FrameType, ModuleType
from typing import Any, Callable, Iterable

class _CallableAutoModule(ModuleType):
    """Module subclass making `blitzpy.auto(...)` callable even after `import blitzpy.auto`."""

    def __call__(
        self,
        include: str | Iterable[str] | None = None,
        exclude: str | Iterable[str] | None = None,
        lazy: bool = True,
        verbose: bool = False,
        cache_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        return self.enable(
            include=include,
            exclude=exclude,
            lazy=lazy,
            verbose=verbose,
            cache_dir=cache_dir,
        )


# If blitzpy/__init__.py already loaded the runtime under `blitzpy._auto_impl`,
# re-export its exact symbols/classes/manager when `import blitzpy.auto` runs,
# and trigger `enable()` automatically without duplicating classes or state.
if __name__ == "blitzpy.auto" and "blitzpy._auto_impl" in sys.modules:
    _impl = sys.modules["blitzpy._auto_impl"]
    for _attr in getattr(_impl, "__all__", ()):
        globals()[_attr] = getattr(_impl, _attr)
    _MANAGER = _impl._MANAGER
    _BlitzpyMetaPathFinder = _impl._BlitzpyMetaPathFinder
    _BlitzpyLoaderWrapper = _impl._BlitzpyLoaderWrapper
    _LazyAutoCallable = _impl._LazyAutoCallable
    _AutoManager = _impl._AutoManager
    __all__ = list(getattr(_impl, "__all__", ()))
    sys.modules[__name__].__class__ = _CallableAutoModule
    enable()  # type: ignore[name-defined]  # noqa: F821
else:
    from blitzpy.ai_planner import create_planner
    from blitzpy.compiler import SpeculativeCompiler
    from blitzpy.decorator import SpecCompiledWrapper, _discover_module_helpers, spec_compile
    from blitzpy.models import CompiledFunction, GatePolicy
    from blitzpy.static_analyzer import analyze_function

    jit = spec_compile

    __all__ = [
        "accelerate",
        "disable",
        "enable",
        "jit",
        "reset_stats",
        "stats",
        "status",
    ]

    # ------------------------------------------------------------------
    # Environment & cache helpers
    # ------------------------------------------------------------------

    _TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

    def _env_truthy(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in _TRUTHY_VALUES

    def _is_native_disabled() -> bool:
        return _env_truthy("BLITZPY_DISABLE_NATIVE")

    def _is_env_verbose() -> bool:
        return _env_truthy("BLITZPY_AUTO_VERBOSE")

    def _default_cache_dir(cache_dir: str | Path | None = None) -> Path:
        if cache_dir is not None:
            return Path(cache_dir)
        env_dir = os.environ.get("BLITZPY_CACHE_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
        try:
            cwd_cache = Path.cwd() / ".blitzpy_cache"
            if cwd_cache.exists():
                if os.access(cwd_cache, os.W_OK):
                    return cwd_cache
            elif os.access(cwd_cache.parent, os.W_OK):
                return cwd_cache
        except OSError:
            pass
        uid = getattr(os, "getuid", lambda: "user")()
        return Path(tempfile.gettempdir()) / f"blitzpy_cache_{uid}"

    # ------------------------------------------------------------------
    # Module & path filtering (strictly skip stdlib, site-packages, blitzpy, test runners)
    # ------------------------------------------------------------------

    _STDLIB_NAMES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))
    _BUILTIN_NAMES: frozenset[str] = frozenset(sys.builtin_module_names)
    _SKIP_TOP_LEVEL: frozenset[str] = (
        _STDLIB_NAMES
        | _BUILTIN_NAMES
        | frozenset(
            {
                "blitzpy",
                "unittest",
                "pytest",
                "_pytest",
                "pluggy",
                "coverage",
                "pip",
                "setuptools",
                "pkg_resources",
                "distutils",
                "wheel",
                "packaging",
                "importlib",
                "_frozen_importlib",
                "_frozen_importlib_external",
                "IPython",
                "ipykernel",
                "jupyter",
                "numpy",
                "scipy",
                "pandas",
                "cython",
                "Cython",
                "numba",
                "llvmlite",
                "mypy",
                "mypyc",
            }
        )
    )

    _SKIP_PATH_PREFIXES_CACHE: tuple[str, ...] | None = None
    _SKIP_PATH_LOCK = threading.RLock()

    def _get_skip_path_prefixes() -> tuple[str, ...]:
        global _SKIP_PATH_PREFIXES_CACHE
        if _SKIP_PATH_PREFIXES_CACHE is not None:
            return _SKIP_PATH_PREFIXES_CACHE
        with _SKIP_PATH_LOCK:
            if _SKIP_PATH_PREFIXES_CACHE is not None:
                return _SKIP_PATH_PREFIXES_CACHE
            prefixes: set[str] = set()
            paths = sysconfig.get_paths()
            for key in ("stdlib", "platstdlib", "purelib", "platlib"):
                val = paths.get(key)
                if val:
                    prefixes.add(os.path.realpath(val))
            try:
                for sp in site.getsitepackages():
                    if sp:
                        prefixes.add(os.path.realpath(sp))
            except Exception:
                pass
            try:
                usp = site.getusersitepackages()
                if usp:
                    prefixes.add(os.path.realpath(usp))
            except Exception:
                pass
            # Always exclude blitzpy's own package directory
            blitzpy_pkg_dir = os.path.realpath(str(Path(__file__).resolve().parent))
            prefixes.add(blitzpy_pkg_dir)
            _SKIP_PATH_PREFIXES_CACHE = tuple(sorted(prefixes))
            return _SKIP_PATH_PREFIXES_CACHE

    def _normalize_patterns(patterns: str | Iterable[str] | None) -> tuple[str, ...] | None:
        if patterns is None:
            return None
        if isinstance(patterns, str):
            return (patterns,)
        result = tuple(str(p) for p in patterns if p)
        return result if result else None

    def _matches_patterns(name: str, patterns: tuple[str, ...]) -> bool:
        for pat in patterns:
            if name == pat or name.startswith(pat + ".") or fnmatch.fnmatch(name, pat):
                return True
        return False

    def _is_eligible_module_name(
        mod_name: str,
        include: tuple[str, ...] | None = None,
        exclude: tuple[str, ...] | None = None,
    ) -> bool:
        if not mod_name:
            return False
        top = mod_name.split(".", 1)[0]
        if top == "blitzpy" or top.startswith("_blitzpy_") or top.startswith("_sysconfigdata"):
            return False
        if top in _SKIP_TOP_LEVEL:
            return False
        if exclude and _matches_patterns(mod_name, exclude):
            return False
        if include is not None:
            return _matches_patterns(mod_name, include)
        return True

    def _is_eligible_origin(origin: str | None) -> bool:
        if not origin:
            return False
        if origin in ("built-in", "frozen") or origin.startswith("<"):
            return False
        lower = origin.lower()
        if lower.endswith((".so", ".pyd", ".dylib", ".dll")):
            return False
        if "/site-packages/" in origin or "/dist-packages/" in origin:
            return False
        if "\\site-packages\\" in origin or "\\dist-packages\\" in origin:
            return False
        real = os.path.realpath(origin)
        for prefix in _get_skip_path_prefixes():
            if real == prefix or real.startswith(prefix + os.sep):
                return False
        return True

    def _is_candidate_function(
        obj: Any,
        expected_mod_name: str | None = None,
        expected_name: str | None = None,
    ) -> bool:
        if not inspect.isfunction(obj):
            return False
        if expected_mod_name is not None and getattr(obj, "__module__", None) != expected_mod_name:
            return False
        name = getattr(obj, "__name__", "")
        if not name or name == "<lambda>":
            return False
        if expected_name is not None and name != expected_name:
            return False
        if name.startswith("__") and name.endswith("__"):
            return False
        if "<locals>" in getattr(obj, "__qualname__", ""):
            return False
        if obj.__closure__ or obj.__code__.co_freevars:
            return False
        if (
            inspect.isgeneratorfunction(obj)
            or inspect.iscoroutinefunction(obj)
            or inspect.isasyncgenfunction(obj)
        ):
            return False
        if obj.__defaults__ is not None or obj.__kwdefaults__ is not None:
            return False
        return True

    def _active_tiers_from_compiled(cf: CompiledFunction) -> list[int]:
        if cf.native_callable is None:
            return [0]
        tiers = [0]
        for t in (1, 2, 3):
            spec = cf.plan.tiers.get(t)
            if spec is not None and spec.enabled:
                tiers.append(t)
        return tiers

    def _is_internal_caller_frame(frame: FrameType) -> bool:
        mod_name = frame.f_globals.get("__name__", "")
        if not isinstance(mod_name, str):
            return False
        if mod_name == "blitzpy" or mod_name.startswith("blitzpy."):
            return True
        if (
            mod_name == "importlib"
            or mod_name.startswith("importlib.")
            or mod_name.startswith("_frozen_importlib")
        ):
            return True
        filename = frame.f_code.co_filename or ""
        if filename.startswith("<frozen importlib"):
            return True
        return False

    def _find_caller_frame() -> FrameType | None:
        frame = inspect.currentframe()
        try:
            if frame is not None:
                frame = frame.f_back
            while frame is not None and _is_internal_caller_frame(frame):
                frame = frame.f_back
            return frame
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Tracked entries & lazy wrappers
    # ------------------------------------------------------------------

    @dataclass
    class _AcceleratedEntry:
        key: str
        module_name: str
        fn_name: str
        orig_fn: Callable[..., Any]
        namespace: dict[str, Any] | None
        status: str  # "compiled" | "lazy_pending" | "kept_python" | "fallback"
        gate_policy: str | None = None
        active_tiers: list[int] = field(default_factory=lambda: [0])
        compiled: CompiledFunction | None = None
        reason: str | None = None
        installed_callables: list[Any] = field(default_factory=list)
        lazy_wrapper: _LazyAutoCallable | None = None

        def to_status_dict(self) -> dict[str, Any]:
            cf = self.compiled
            return {
                "module": self.module_name,
                "name": self.fn_name,
                "status": self.status,
                "gate_policy": self.gate_policy,
                "active_tiers": list(self.active_tiers),
                "from_cache": cf.from_cache if cf is not None else False,
                "compile_time_ms": cf.compile_time_ms if cf is not None else 0.0,
                "reason": self.reason,
            }

    class _LazyAutoCallable:
        """Lazy first-call compiler that hot-swaps module.__dict__[name] to native_callable."""

        def __init__(
            self,
            orig_fn: Callable[..., Any],
            namespace: dict[str, Any],
            module_name: str,
            fn_name: str,
            manager: _AutoManager,
            cache_dir: Path,
            verbose: bool,
        ) -> None:
            self.__wrapped__ = orig_fn
            self._orig_fn = orig_fn
            self._namespace = namespace
            self._module_name = module_name
            self._fn_name = fn_name
            self._manager = manager
            self._cache_dir = cache_dir
            self._verbose = verbose
            self._compile_lock = threading.Lock()
            self._native_callable: Callable[..., Any] | None = None
            self._compiled: CompiledFunction | None = None
            self._attempted = False
            self._disabled = False

            self.__name__ = getattr(orig_fn, "__name__", fn_name)
            self.__qualname__ = getattr(orig_fn, "__qualname__", fn_name)
            self.__doc__ = getattr(orig_fn, "__doc__", None)
            self.__module__ = getattr(orig_fn, "__module__", module_name)
            self.__annotations__ = dict(getattr(orig_fn, "__annotations__", {}))

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            if self._disabled:
                return self._orig_fn(*args, **kwargs)
            nc = self._native_callable
            if nc is not None and not kwargs:
                return nc(*args)
            if not self._attempted:
                self._manager._materialize_lazy(self)
                if self._disabled:
                    return self._orig_fn(*args, **kwargs)
                nc = self._native_callable
                if nc is not None and not kwargs:
                    return nc(*args)
            return self._orig_fn(*args, **kwargs)

        def __repr__(self) -> str:
            state = "compiled" if self._native_callable is not None else "lazy"
            return f"<blitzpy.auto {self._module_name}.{self._fn_name} ({state})>"

    class _TrackedSpecWrapper(SpecCompiledWrapper):
        """SpecCompiledWrapper that also records telemetry into blitzpy.status()/stats()."""

        def __init__(
            self,
            fn: Callable[..., Any],
            compiler: SpeculativeCompiler,
            manager: _AutoManager,
            lazy: bool = True,
        ) -> None:
            self._manager = manager
            self._entry_key = f"{getattr(fn, '__module__', '<unknown>')}.{fn.__name__}"
            super().__init__(fn, compiler=compiler, lazy=lazy)
            if lazy and self._compiled is None:
                self._manager._record_external_lazy(fn, self._entry_key)

        def _ensure_compiled(self) -> CompiledFunction:
            was_none = self._compiled is None
            cf = super()._ensure_compiled()
            if was_none:
                self._manager._record_external_compiled(self.__wrapped__, cf, self._entry_key)
            return cf

    # ------------------------------------------------------------------
    # PEP 451 MetaPathFinder & Loader Wrapper
    # ------------------------------------------------------------------

    class _BlitzpyLoaderWrapper:
        """Wraps an existing PEP 451 loader to auto-accelerate eligible functions after exec_module."""

        def __init__(self, loader: Any, manager: _AutoManager) -> None:
            self._loader = loader
            self._manager = manager

        def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
            create_fn = getattr(self._loader, "create_module", None)
            if create_fn is not None:
                return create_fn(spec)
            return None

        def exec_module(self, module: ModuleType) -> None:
            self._loader.exec_module(module)
            # Never break user imports if acceleration encounters any unexpected issue.
            try:
                if self._manager.is_enabled:
                    self._manager._on_module_imported(module)
            except Exception:
                pass

        def __getattr__(self, name: str) -> Any:
            return getattr(self._loader, name)

    class _BlitzpyMetaPathFinder(importlib.abc.MetaPathFinder):
        """PEP 451 sys.meta_path finder that wraps loaders for eligible user Python modules."""

        def __init__(self, manager: _AutoManager) -> None:
            self._manager = manager
            self._tls = threading.local()

        def _in_progress_set(self) -> set[str]:
            s = getattr(self._tls, "in_progress", None)
            if s is None:
                s = set()
                self._tls.in_progress = s
            return s

        def find_spec(
            self,
            fullname: str,
            path: Any,
            target: ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if not self._manager.is_enabled:
                return None
            if not self._manager._module_name_allowed(fullname):
                return None

            in_progress = self._in_progress_set()
            if fullname in in_progress:
                return None

            in_progress.add(fullname)
            try:
                spec: importlib.machinery.ModuleSpec | None = None
                for finder in list(sys.meta_path):
                    if finder is self or isinstance(finder, _BlitzpyMetaPathFinder):
                        continue
                    find_spec_fn = getattr(finder, "find_spec", None)
                    if find_spec_fn is None:
                        continue
                    try:
                        spec = find_spec_fn(fullname, path, target)
                    except Exception:
                        continue
                    if spec is not None:
                        break

                if spec is None or spec.loader is None:
                    return None
                if not hasattr(spec.loader, "exec_module"):
                    return spec
                if isinstance(spec.loader, _BlitzpyLoaderWrapper):
                    return spec
                if not _is_eligible_origin(spec.origin):
                    return spec

                spec.loader = _BlitzpyLoaderWrapper(spec.loader, self._manager)  # type: ignore[assignment]
                return spec
            finally:
                in_progress.discard(fullname)

    # ------------------------------------------------------------------
    # Core Thread-Safe AutoManager
    # ------------------------------------------------------------------

    class _AutoManager:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._enabled = False
            self._include: tuple[str, ...] | None = None
            self._exclude: tuple[str, ...] | None = None
            self._lazy = True
            self._verbose = False
            self._cache_dir: Path = _default_cache_dir()

            self._finder: _BlitzpyMetaPathFinder | None = None
            self._monitoring_tool_id: int | None = None
            self._monitoring_tls = threading.local()

            # Registry: key ("mod.fn") -> _AcceleratedEntry
            self._entries: dict[str, _AcceleratedEntry] = {}
            # Original Python functions by (mod_name, fn_name) so sibling helper discovery
            # always sees original Python functions even after hot-swapping.
            self._module_originals: dict[str, dict[str, Callable[..., Any]]] = {}
            # Reverse map id(native_callable) -> _AcceleratedEntry for idempotent accelerate(fn)
            self._native_id_to_entry: dict[int, _AcceleratedEntry] = {}
            # Per-key compilation locks to deduplicate concurrent compilations without holding _lock
            self._compile_locks: dict[str, threading.Lock] = {}
            # Cache of co_filename -> bool for fast sys.monitoring filtering
            self._filename_eligible_cache: dict[str, bool] = {}

        @property
        def is_enabled(self) -> bool:
            return self._enabled

        def _get_compile_lock(self, key: str) -> threading.Lock:
            with self._lock:
                lk = self._compile_locks.get(key)
                if lk is None:
                    lk = threading.Lock()
                    self._compile_locks[key] = lk
                return lk

        def _effective_verbose(self, verbose: bool | None = None) -> bool:
            if verbose is True:
                return True
            return self._verbose or _is_env_verbose()

        def _log(self, msg: str, verbose: bool | None = None) -> None:
            if self._effective_verbose(verbose):
                try:
                    sys.stderr.write(f"[blitzpy] {msg}\n")
                except Exception:
                    pass

        def _module_name_allowed(self, mod_name: str) -> bool:
            with self._lock:
                include = self._include
                exclude = self._exclude
            return _is_eligible_module_name(mod_name, include=include, exclude=exclude)

        def _filename_eligible(self, filename: str | None) -> bool:
            if not filename:
                return False
            cached = self._filename_eligible_cache.get(filename)
            if cached is not None:
                return cached
            ok = _is_eligible_origin(filename)
            with self._lock:
                self._filename_eligible_cache[filename] = ok
            return ok

        # --------------------------------------------------------------
        # Enable / Disable
        # --------------------------------------------------------------

        def enable(
            self,
            include: str | Iterable[str] | None = None,
            exclude: str | Iterable[str] | None = None,
            lazy: bool = True,
            verbose: bool = False,
            cache_dir: str | Path | None = None,
            caller_frame: FrameType | None = None,
        ) -> dict[str, Any]:
            if _is_native_disabled():
                self._log("BLITZPY_DISABLE_NATIVE is set; auto-acceleration disabled.", verbose)
                return self.status()

            # Pre-warm stdlib/site-packages skip prefixes BEFORE installing import/monitoring hooks
            # (sysconfig.get_paths() may lazily import _sysconfigdata_* on first call).
            _get_skip_path_prefixes()

            with self._lock:
                self._include = _normalize_patterns(include)
                self._exclude = _normalize_patterns(exclude)
                self._lazy = bool(lazy)
                self._verbose = bool(verbose)
                self._cache_dir = _default_cache_dir(cache_dir)
                self._enabled = True

                # Mechanism 1: PEP 451 sys.meta_path finder
                if self._finder is None or self._finder not in sys.meta_path:
                    self._finder = _BlitzpyMetaPathFinder(self)
                    sys.meta_path.insert(0, self._finder)

                # Mechanism 2: Python 3.12+ sys.monitoring (PY_START)
                self._install_monitoring_locked()

                resolved_cache = self._cache_dir
                eff_lazy = self._lazy
                eff_verbose = self._effective_verbose(verbose)

            self._log(
                f"auto-acceleration enabled (lazy={eff_lazy}, "
                f"monitoring={'on' if self._monitoring_tool_id is not None else 'off'}, "
                f"cache={resolved_cache})",
                eff_verbose,
            )

            # Immediately scan caller's module globals for any already-defined eligible functions
            if caller_frame is not None:
                try:
                    caller_globals = caller_frame.f_globals
                    caller_mod_name = caller_globals.get("__name__")
                    caller_file = caller_globals.get("__file__")
                    if (
                        isinstance(caller_mod_name, str)
                        and self._module_name_allowed(caller_mod_name)
                        and (caller_file is None or self._filename_eligible(caller_file))
                    ):
                        self.accelerate_namespace(
                            caller_globals,
                            mod_name=caller_mod_name,
                            lazy=eff_lazy,
                            verbose=eff_verbose,
                            cache_dir=resolved_cache,
                        )
                except Exception:
                    pass

            return self.status()

        def disable(self) -> None:
            with self._lock:
                self._enabled = False

                # 1. Remove PEP 451 finder(s) from sys.meta_path
                sys.meta_path[:] = [
                    f
                    for f in sys.meta_path
                    if f is not self._finder and not isinstance(f, _BlitzpyMetaPathFinder)
                ]
                self._finder = None

                # 2. Release sys.monitoring tool ID & callbacks
                self._uninstall_monitoring_locked()

                # 3. Restore every patched module.__dict__[name] to its original Python function
                for entry in list(self._entries.values()):
                    if entry.lazy_wrapper is not None:
                        entry.lazy_wrapper._disabled = True
                    ns = entry.namespace
                    if ns is not None:
                        current = ns.get(entry.fn_name)
                        if current is not None and any(
                            current is inst for inst in entry.installed_callables
                        ):
                            ns[entry.fn_name] = entry.orig_fn

                self._entries.clear()
                self._module_originals.clear()
                self._native_id_to_entry.clear()

        # --------------------------------------------------------------
        # sys.monitoring lifecycle (Python 3.12+)
        # --------------------------------------------------------------

        def _install_monitoring_locked(self) -> None:
            if self._monitoring_tool_id is not None:
                return
            monitoring = getattr(sys, "monitoring", None)
            if monitoring is None:
                return
            # Prefer OPTIMIZER_ID (5), then unused general slots (4, 3), never clobbering active tools.
            preferred = [
                getattr(monitoring, "OPTIMIZER_ID", 5),
                4,
                3,
                getattr(monitoring, "PROFILER_ID", 2),
                getattr(monitoring, "COVERAGE_ID", 1),
                getattr(monitoring, "DEBUGGER_ID", 0),
            ]
            seen: set[int] = set()
            candidates: list[int] = []
            for tid in preferred:
                if isinstance(tid, int) and tid not in seen:
                    seen.add(tid)
                    candidates.append(tid)

            chosen_tid: int | None = None
            for tid in candidates:
                try:
                    if monitoring.get_tool(tid) is None:
                        monitoring.use_tool_id(tid, "blitzpy_auto")
                        chosen_tid = tid
                        break
                except ValueError:
                    continue
                except Exception:
                    continue

            if chosen_tid is None:
                return

            try:
                monitoring.register_callback(
                    chosen_tid,
                    monitoring.events.PY_START,
                    self._on_py_start,
                )
                monitoring.set_events(chosen_tid, monitoring.events.PY_START)
                # Ensure code objects disabled in an earlier enable/disable cycle can fire again.
                monitoring.restart_events()
                self._monitoring_tool_id = chosen_tid
            except Exception:
                try:
                    monitoring.set_events(chosen_tid, 0)
                    monitoring.register_callback(chosen_tid, monitoring.events.PY_START, None)
                    monitoring.free_tool_id(chosen_tid)
                except Exception:
                    pass
                self._monitoring_tool_id = None

        def _uninstall_monitoring_locked(self) -> None:
            tid = self._monitoring_tool_id
            if tid is None:
                return
            self._monitoring_tool_id = None
            monitoring = getattr(sys, "monitoring", None)
            if monitoring is None:
                return
            try:
                monitoring.set_events(tid, 0)
            except Exception:
                pass
            try:
                monitoring.register_callback(tid, monitoring.events.PY_START, None)
            except Exception:
                pass
            try:
                monitoring.free_tool_id(tid)
            except Exception:
                pass

        def _find_top_level_function_for_code(
            self,
            code: Any,
            co_name: str,
            co_filename: str,
        ) -> tuple[ModuleType, Callable[..., Any]] | None:
            # Fast check: __main__ first (most common target for functions defined after import)
            main_mod = sys.modules.get("__main__")
            if main_mod is not None:
                obj = main_mod.__dict__.get(co_name)
                if inspect.isfunction(obj) and getattr(obj, "__code__", None) is code:
                    return main_mod, obj

            # Otherwise scan loaded non-stdlib user modules
            real_target: str | None = None
            for mod_name, mod in list(sys.modules.items()):
                if mod is None or mod is main_mod:
                    continue
                if not isinstance(mod_name, str) or not self._module_name_allowed(mod_name):
                    continue
                mod_dict = getattr(mod, "__dict__", None)
                if not isinstance(mod_dict, dict):
                    continue
                obj = mod_dict.get(co_name)
                if inspect.isfunction(obj) and getattr(obj, "__code__", None) is code:
                    mod_file = mod_dict.get("__file__")
                    if mod_file is None or mod_file == co_filename:
                        return mod, obj
                    if real_target is None:
                        real_target = os.path.realpath(co_filename)
                    if os.path.realpath(str(mod_file)) == real_target:
                        return mod, obj
            return None

        def _on_py_start(self, code: Any, instruction_offset: int) -> Any:
            # Re-entrancy guard: never recurse while our own compiler / analyzer is running.
            if getattr(self._monitoring_tls, "in_hook", False):
                return None

            monitoring = getattr(sys, "monitoring", None)
            disable_sentinel = monitoring.DISABLE if monitoring is not None else None

            if not self._enabled:
                return disable_sentinel

            co_name = code.co_name
            if not co_name or co_name.startswith("<"):
                return disable_sentinel
            if co_name.startswith("__") and co_name.endswith("__"):
                return disable_sentinel
            if code.co_freevars:
                return disable_sentinel

            co_filename = code.co_filename
            if not co_filename or co_filename.startswith("<"):
                return disable_sentinel

            self._monitoring_tls.in_hook = True
            try:
                if not self._filename_eligible(co_filename):
                    return disable_sentinel

                match = self._find_top_level_function_for_code(code, co_name, co_filename)
                if match is None:
                    return disable_sentinel

                mod, fn = match
                mod_name = mod.__name__
                if not self._module_name_allowed(mod_name):
                    return disable_sentinel
                if not _is_candidate_function(
                    fn,
                    expected_mod_name=mod_name,
                    expected_name=co_name,
                ):
                    return disable_sentinel

                # Record original & attempt safe compilation + hot-swap into mod.__dict__
                with self._lock:
                    cache_dir = self._cache_dir
                    verbose = self._effective_verbose()
                    self._module_originals.setdefault(mod_name, {})[co_name] = fn

                self._compile_and_swap(
                    namespace=mod.__dict__,
                    mod_name=mod_name,
                    fn_name=co_name,
                    orig_fn=fn,
                    cache_dir=cache_dir,
                    verbose=verbose,
                    require_enabled=True,
                )
            except Exception:
                pass
            finally:
                self._monitoring_tls.in_hook = False

            # Permanently disable PY_START on this code object -> ZERO overhead on subsequent calls!
            return disable_sentinel

        # --------------------------------------------------------------
        # Module import callback & sibling helper discovery
        # --------------------------------------------------------------

        def _on_module_imported(self, module: ModuleType) -> None:
            if not self._enabled or _is_native_disabled():
                return
            mod_name = getattr(module, "__name__", "")
            if not self._module_name_allowed(mod_name):
                return
            mod_file = getattr(module, "__file__", None)
            if mod_file is not None and not self._filename_eligible(str(mod_file)):
                return
            with self._lock:
                lazy = self._lazy
                verbose = self._effective_verbose()
                cache_dir = self._cache_dir
            self.accelerate_namespace(
                module.__dict__,
                mod_name=mod_name,
                lazy=lazy,
                verbose=verbose,
                cache_dir=cache_dir,
            )

        def _collect_module_originals(
            self,
            namespace: dict[str, Any],
            mod_name: str,
        ) -> dict[str, Callable[..., Any]]:
            originals: dict[str, Callable[..., Any]] = {}
            with self._lock:
                saved = dict(self._module_originals.get(mod_name, {}))
            originals.update(saved)
            for name, obj in list(namespace.items()):
                raw = getattr(obj, "__wrapped__", obj)
                if (
                    inspect.isfunction(raw)
                    and getattr(raw, "__module__", None) == mod_name
                    and getattr(raw, "__name__", None) == name
                ):
                    originals[name] = raw
            with self._lock:
                self._module_originals.setdefault(mod_name, {}).update(originals)
            return originals

        # --------------------------------------------------------------
        # Eligibility & Compilation Engine
        # --------------------------------------------------------------

        def _check_eligibility(
            self,
            fn: Callable[..., Any],
            helpers: dict[str, Callable[..., Any]],
        ) -> tuple[bool, str | None, GatePolicy | None]:
            try:
                facts = analyze_function(fn, module_functions=set(helpers.keys()))
            except Exception as exc:
                return False, f"analysis_skipped({exc.__class__.__name__})", None

            if facts.has_dynamic_hazards:
                return False, "dynamic_hazards", GatePolicy.KEEP_PYTHON
            if facts.unsupported_constructs:
                return (
                    False,
                    f"unsupported({','.join(facts.unsupported_constructs)})",
                    GatePolicy.KEEP_PYTHON,
                )
            if facts.recommended_max_tier == 0:
                return False, "keep_python", GatePolicy.KEEP_PYTHON

            try:
                planner = create_planner(provider="offline")
                plan = planner.plan(facts)
            except Exception as exc:
                return False, f"planner_skipped({exc.__class__.__name__})", None

            if plan.compile_decision != "compile" or plan.gate_policy == GatePolicy.KEEP_PYTHON:
                return False, f"keep_python({plan.rationale})", plan.gate_policy

            return True, None, plan.gate_policy

        def _compile_and_swap(
            self,
            namespace: dict[str, Any],
            mod_name: str,
            fn_name: str,
            orig_fn: Callable[..., Any],
            cache_dir: Path,
            verbose: bool,
            require_enabled: bool = False,
            expected_current: Any | None = None,
        ) -> _AcceleratedEntry:
            key = f"{mod_name}.{fn_name}"
            clk = self._get_compile_lock(key)
            with clk:
                # Re-check if already compiled for this exact orig_fn
                with self._lock:
                    existing = self._entries.get(key)
                    if (
                        existing is not None
                        and existing.orig_fn is orig_fn
                        and existing.status == "compiled"
                        and existing.compiled is not None
                        and existing.compiled.native_callable is not None
                    ):
                        return existing

                all_originals = self._collect_module_originals(namespace, mod_name)
                helpers = {k: v for k, v in all_originals.items() if k != fn_name}

                eligible, skip_reason, policy = self._check_eligibility(orig_fn, helpers)
                if not eligible:
                    entry = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="kept_python",
                        gate_policy=policy.value if policy is not None else GatePolicy.KEEP_PYTHON.value,
                        active_tiers=[0],
                        compiled=None,
                        reason=skip_reason,
                    )
                    with self._lock:
                        self._entries[key] = entry
                    return entry

                try:
                    compiler = SpeculativeCompiler(provider="offline", cache_dir=cache_dir)
                    cf = compiler.compile_function(orig_fn, helper_functions=helpers)
                except Exception as exc:
                    entry = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="fallback",
                        gate_policy=policy.value if policy is not None else None,
                        active_tiers=[0],
                        compiled=None,
                        reason=f"compile_fallback({exc.__class__.__name__})",
                    )
                    with self._lock:
                        self._entries[key] = entry
                    return entry

                if cf.native_callable is None:
                    entry = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="kept_python",
                        gate_policy=cf.plan.gate_policy.value,
                        active_tiers=[0],
                        compiled=cf,
                        reason=cf.plan.rationale,
                    )
                    with self._lock:
                        self._entries[key] = entry
                    return entry

                tiers = _active_tiers_from_compiled(cf)
                with self._lock:
                    if require_enabled and not self._enabled:
                        return _AcceleratedEntry(
                            key=key,
                            module_name=mod_name,
                            fn_name=fn_name,
                            orig_fn=orig_fn,
                            namespace=None,
                            status="fallback",
                            reason="disabled_during_compile",
                        )

                    prev_entry = self._entries.get(key)
                    installed = list(prev_entry.installed_callables) if prev_entry is not None else []
                    lazy_w = prev_entry.lazy_wrapper if prev_entry is not None else None
                    installed.append(cf.native_callable)

                    # Hot-swap into module.__dict__[fn_name] for minimal C call overhead!
                    current_obj = namespace.get(fn_name)
                    target_check = expected_current if expected_current is not None else orig_fn
                    if current_obj is target_check or current_obj is orig_fn:
                        namespace[fn_name] = cf.native_callable

                    entry = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=namespace,
                        status="compiled",
                        gate_policy=cf.plan.gate_policy.value,
                        active_tiers=tiers,
                        compiled=cf,
                        reason=None,
                        installed_callables=installed,
                        lazy_wrapper=lazy_w,
                    )
                    self._entries[key] = entry
                    self._native_id_to_entry[id(cf.native_callable)] = entry

                cache_tag = "cached" if cf.from_cache else f"{cf.compile_time_ms:.1f}ms"
                self._log(
                    f"compiled {key} -> tiers {tiers} ({cache_tag})",
                    verbose,
                )
                return entry

        def _materialize_lazy(self, wrapper: _LazyAutoCallable) -> None:
            with wrapper._compile_lock:
                if wrapper._attempted or wrapper._disabled:
                    return
                self._monitoring_tls.in_hook = True
                try:
                    entry = self._compile_and_swap(
                        namespace=wrapper._namespace,
                        mod_name=wrapper._module_name,
                        fn_name=wrapper._fn_name,
                        orig_fn=wrapper._orig_fn,
                        cache_dir=wrapper._cache_dir,
                        verbose=wrapper._verbose,
                        require_enabled=False,
                        expected_current=wrapper,
                    )
                    if entry.compiled is not None and entry.compiled.native_callable is not None:
                        wrapper._compiled = entry.compiled
                        wrapper._native_callable = entry.compiled.native_callable
                    else:
                        # Restore original Python function so future calls avoid wrapper overhead
                        if wrapper._namespace.get(wrapper._fn_name) is wrapper:
                            wrapper._namespace[wrapper._fn_name] = wrapper._orig_fn
                except Exception:
                    if wrapper._namespace.get(wrapper._fn_name) is wrapper:
                        wrapper._namespace[wrapper._fn_name] = wrapper._orig_fn
                finally:
                    wrapper._attempted = True
                    self._monitoring_tls.in_hook = False

        # --------------------------------------------------------------
        # Public accelerate() implementations
        # --------------------------------------------------------------

        def accelerate_namespace(
            self,
            namespace: dict[str, Any],
            mod_name: str,
            *,
            lazy: bool = False,
            verbose: bool = False,
            cache_dir: str | Path | None = None,
        ) -> dict[str, Any]:
            if _is_native_disabled():
                return {
                    "module": mod_name,
                    "accelerated": [],
                    "compiled": [],
                    "lazy": [],
                    "skipped": {},
                    "disabled": True,
                }

            resolved_cache = _default_cache_dir(cache_dir)
            eff_verbose = self._effective_verbose(verbose)
            all_originals = self._collect_module_originals(namespace, mod_name)

            accelerated: list[str] = []
            compiled_names: list[str] = []
            lazy_names: list[str] = []
            skipped: dict[str, str] = {}

            for name, obj in list(namespace.items()):
                # Skip already-wrapped or already-compiled callables
                if isinstance(obj, _LazyAutoCallable):
                    if obj._native_callable is not None:
                        accelerated.append(name)
                        compiled_names.append(name)
                    else:
                        accelerated.append(name)
                        lazy_names.append(name)
                    continue
                if id(obj) in self._native_id_to_entry:
                    accelerated.append(name)
                    compiled_names.append(name)
                    continue
                if isinstance(obj, SpecCompiledWrapper):
                    continue
                if not _is_candidate_function(
                    obj,
                    expected_mod_name=mod_name,
                    expected_name=name,
                ):
                    continue

                helpers = {k: v for k, v in all_originals.items() if k != name}
                eligible, skip_reason, policy = self._check_eligibility(obj, helpers)
                if not eligible:
                    skipped[name] = skip_reason or "keep_python"
                    key = f"{mod_name}.{name}"
                    with self._lock:
                        self._entries[key] = _AcceleratedEntry(
                            key=key,
                            module_name=mod_name,
                            fn_name=name,
                            orig_fn=obj,
                            namespace=None,
                            status="kept_python",
                            gate_policy=(
                                policy.value if policy is not None else GatePolicy.KEEP_PYTHON.value
                            ),
                            active_tiers=[0],
                            compiled=None,
                            reason=skip_reason,
                        )
                    continue

                if lazy:
                    wrapper = _LazyAutoCallable(
                        orig_fn=obj,
                        namespace=namespace,
                        module_name=mod_name,
                        fn_name=name,
                        manager=self,
                        cache_dir=resolved_cache,
                        verbose=eff_verbose,
                    )
                    key = f"{mod_name}.{name}"
                    with self._lock:
                        namespace[name] = wrapper
                        self._entries[key] = _AcceleratedEntry(
                            key=key,
                            module_name=mod_name,
                            fn_name=name,
                            orig_fn=obj,
                            namespace=namespace,
                            status="lazy_pending",
                            gate_policy=policy.value if policy is not None else None,
                            active_tiers=[0],
                            compiled=None,
                            reason=None,
                            installed_callables=[wrapper],
                            lazy_wrapper=wrapper,
                        )
                    accelerated.append(name)
                    lazy_names.append(name)
                else:
                    entry = self._compile_and_swap(
                        namespace=namespace,
                        mod_name=mod_name,
                        fn_name=name,
                        orig_fn=obj,
                        cache_dir=resolved_cache,
                        verbose=eff_verbose,
                        require_enabled=False,
                    )
                    if entry.status == "compiled":
                        accelerated.append(name)
                        compiled_names.append(name)
                    else:
                        skipped[name] = entry.reason or "fallback"

            if accelerated:
                self._log(
                    f"accelerated {mod_name}: {len(compiled_names)} compiled, "
                    f"{len(lazy_names)} lazy, {len(skipped)} skipped",
                    eff_verbose,
                )

            return {
                "module": mod_name,
                "accelerated": accelerated,
                "compiled": compiled_names,
                "lazy": lazy_names,
                "skipped": skipped,
                "disabled": False,
            }

        def accelerate_function(
            self,
            fn: Callable[..., Any],
            *,
            lazy: bool = False,
            verbose: bool = False,
            cache_dir: str | Path | None = None,
        ) -> Callable[..., Any]:
            # Already a compiled blitzpy native callable -> return idempotently
            if id(fn) in self._native_id_to_entry:
                return fn

            orig_fn: Callable[..., Any] = getattr(fn, "__wrapped__", fn)
            if _is_native_disabled():
                return orig_fn

            if not inspect.isfunction(orig_fn):
                return fn

            resolved_cache = _default_cache_dir(cache_dir)
            eff_verbose = self._effective_verbose(verbose)
            mod_name = getattr(orig_fn, "__module__", None) or "<unknown>"
            fn_name = orig_fn.__name__
            key = f"{mod_name}.{fn_name}"

            # Discover sibling helpers from module originals or fn.__globals__
            mod = sys.modules.get(mod_name)
            if mod is not None and isinstance(getattr(mod, "__dict__", None), dict):
                all_originals = self._collect_module_originals(mod.__dict__, mod_name)
                helpers = {k: v for k, v in all_originals.items() if k != fn_name}
            else:
                helpers = _discover_module_helpers(orig_fn)

            eligible, skip_reason, policy = self._check_eligibility(orig_fn, helpers)
            if not eligible:
                with self._lock:
                    self._entries[key] = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="kept_python",
                        gate_policy=(
                            policy.value if policy is not None else GatePolicy.KEEP_PYTHON.value
                        ),
                        active_tiers=[0],
                        compiled=None,
                        reason=skip_reason,
                    )
                return orig_fn

            if lazy:
                compiler = SpeculativeCompiler(provider="offline", cache_dir=resolved_cache)
                return _TrackedSpecWrapper(orig_fn, compiler=compiler, manager=self, lazy=True)

            try:
                compiler = SpeculativeCompiler(provider="offline", cache_dir=resolved_cache)
                cf = compiler.compile_function(orig_fn, helper_functions=helpers)
            except Exception as exc:
                with self._lock:
                    self._entries[key] = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="fallback",
                        gate_policy=policy.value if policy is not None else None,
                        active_tiers=[0],
                        compiled=None,
                        reason=f"compile_fallback({exc.__class__.__name__})",
                    )
                return orig_fn

            if cf.native_callable is None:
                with self._lock:
                    self._entries[key] = _AcceleratedEntry(
                        key=key,
                        module_name=mod_name,
                        fn_name=fn_name,
                        orig_fn=orig_fn,
                        namespace=None,
                        status="kept_python",
                        gate_policy=cf.plan.gate_policy.value,
                        active_tiers=[0],
                        compiled=cf,
                        reason=cf.plan.rationale,
                    )
                return orig_fn

            tiers = _active_tiers_from_compiled(cf)
            entry = _AcceleratedEntry(
                key=key,
                module_name=mod_name,
                fn_name=fn_name,
                orig_fn=orig_fn,
                namespace=None,
                status="compiled",
                gate_policy=cf.plan.gate_policy.value,
                active_tiers=tiers,
                compiled=cf,
                reason=None,
                installed_callables=[cf.native_callable],
            )
            with self._lock:
                self._entries[key] = entry
                self._native_id_to_entry[id(cf.native_callable)] = entry

            cache_tag = "cached" if cf.from_cache else f"{cf.compile_time_ms:.1f}ms"
            self._log(f"compiled {key} -> tiers {tiers} ({cache_tag})", eff_verbose)
            return cf.native_callable

        def _record_external_lazy(self, orig_fn: Callable[..., Any], key: str) -> None:
            mod_name = getattr(orig_fn, "__module__", None) or "<unknown>"
            with self._lock:
                self._entries[key] = _AcceleratedEntry(
                    key=key,
                    module_name=mod_name,
                    fn_name=orig_fn.__name__,
                    orig_fn=orig_fn,
                    namespace=None,
                    status="lazy_pending",
                    gate_policy=None,
                    active_tiers=[0],
                    compiled=None,
                )

        def _record_external_compiled(
            self,
            orig_fn: Callable[..., Any],
            cf: CompiledFunction,
            key: str,
        ) -> None:
            mod_name = getattr(orig_fn, "__module__", None) or "<unknown>"
            tiers = _active_tiers_from_compiled(cf)
            status_str = "compiled" if cf.native_callable is not None else "kept_python"
            entry = _AcceleratedEntry(
                key=key,
                module_name=mod_name,
                fn_name=orig_fn.__name__,
                orig_fn=orig_fn,
                namespace=None,
                status=status_str,
                gate_policy=cf.plan.gate_policy.value,
                active_tiers=tiers,
                compiled=cf,
                reason=None if status_str == "compiled" else cf.plan.rationale,
                installed_callables=[cf.native_callable] if cf.native_callable is not None else [],
            )
            with self._lock:
                self._entries[key] = entry
                if cf.native_callable is not None:
                    self._native_id_to_entry[id(cf.native_callable)] = entry

        # --------------------------------------------------------------
        # Telemetry: status() / stats() / reset_stats()
        # --------------------------------------------------------------

        def status(self) -> dict[str, Any]:
            with self._lock:
                fns = {k: e.to_status_dict() for k, e in sorted(self._entries.items())}
                compiled_count = sum(1 for e in self._entries.values() if e.status == "compiled")
                lazy_count = sum(1 for e in self._entries.values() if e.status == "lazy_pending")
                skipped_count = sum(
                    1 for e in self._entries.values() if e.status in ("kept_python", "fallback")
                )
                return {
                    "enabled": self._enabled,
                    "disabled_by_env": _is_native_disabled(),
                    "lazy": self._lazy,
                    "cache_dir": str(self._cache_dir),
                    "meta_path_installed": (
                        self._finder is not None and self._finder in sys.meta_path
                    ),
                    "monitoring_active": self._monitoring_tool_id is not None,
                    "monitoring_tool_id": self._monitoring_tool_id,
                    "counts": {
                        "compiled": compiled_count,
                        "lazy_pending": lazy_count,
                        "skipped": skipped_count,
                    },
                    "functions": fns,
                }

        def stats(self) -> dict[str, dict[str, int]]:
            with self._lock:
                entries = list(sorted(self._entries.items()))
            out: dict[str, dict[str, int]] = {}
            for key, entry in entries:
                if entry.compiled is not None and entry.compiled.native_module is not None:
                    out[key] = entry.compiled.stats()
            return out

        def reset_stats(self) -> None:
            with self._lock:
                entries = list(self._entries.values())
            for entry in entries:
                if entry.compiled is not None:
                    entry.compiled.reset_stats()

    # ------------------------------------------------------------------
    # Singleton Manager + Public Module Functions
    # ------------------------------------------------------------------

    _blitzpy_pkg = sys.modules.get("blitzpy")
    _existing_mgr = getattr(_blitzpy_pkg, "_auto_manager", None) if _blitzpy_pkg is not None else None
    if isinstance(_existing_mgr, _AutoManager):
        _MANAGER = _existing_mgr
    else:
        _MANAGER = _AutoManager()
        if _blitzpy_pkg is not None:
            setattr(_blitzpy_pkg, "_auto_manager", _MANAGER)

    def enable(
        include: str | Iterable[str] | None = None,
        exclude: str | Iterable[str] | None = None,
        lazy: bool = True,
        verbose: bool = False,
        cache_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Enable automatic native acceleration for imported modules and ``__main__`` functions."""
        caller = _find_caller_frame()
        try:
            return _MANAGER.enable(
                include=include,
                exclude=exclude,
                lazy=lazy,
                verbose=verbose,
                cache_dir=cache_dir,
                caller_frame=caller,
            )
        finally:
            del caller

    def disable() -> None:
        """Disable automatic acceleration and cleanly restore all original functions & hooks."""
        _MANAGER.disable()

    def accelerate(
        target: Any = None,
        *,
        lazy: bool = False,
        verbose: bool = False,
        cache_dir: str | Path | None = None,
    ) -> Any:
        """Accelerate a function, a module (or module name), or the caller's module globals.

        - ``accelerate(fn)``: returns native callable (or ``SpecCompiledWrapper`` when ``lazy=True``),
          falling back safely to ``fn`` if ineligible.
        - ``accelerate(mod)`` or ``accelerate("pkg.mod")``: accelerates all eligible top-level
          functions in that module in-place and returns a summary dict.
        - ``accelerate()`` (``target=None``): inspects the caller's frame and accelerates all
          eligible top-level functions in the caller's module globals in-place.
        """
        if target is None:
            caller = _find_caller_frame()
            try:
                if caller is None:
                    return {
                        "module": "<unknown>",
                        "accelerated": [],
                        "compiled": [],
                        "lazy": [],
                        "skipped": {},
                        "disabled": _is_native_disabled(),
                    }
                ns = caller.f_globals
                mod_name = ns.get("__name__", "__main__")
                return _MANAGER.accelerate_namespace(
                    ns,
                    mod_name=str(mod_name),
                    lazy=lazy,
                    verbose=verbose,
                    cache_dir=cache_dir,
                )
            finally:
                del caller

        if isinstance(target, ModuleType):
            return _MANAGER.accelerate_namespace(
                target.__dict__,
                mod_name=target.__name__,
                lazy=lazy,
                verbose=verbose,
                cache_dir=cache_dir,
            )

        if isinstance(target, str):
            mod = sys.modules.get(target)
            if mod is None:
                mod = importlib.import_module(target)
            return _MANAGER.accelerate_namespace(
                mod.__dict__,
                mod_name=mod.__name__,
                lazy=lazy,
                verbose=verbose,
                cache_dir=cache_dir,
            )

        if callable(target):
            return _MANAGER.accelerate_function(
                target,
                lazy=lazy,
                verbose=verbose,
                cache_dir=cache_dir,
            )

        raise TypeError(
            "blitzpy.accelerate() expects a function, module, module name str, or None; "
            f"got {type(target).__name__}"
        )

    def status() -> dict[str, Any]:
        """Return a summary dict of auto-acceleration state, active tiers, and tracked functions."""
        return _MANAGER.status()

    def stats() -> dict[str, dict[str, int]]:
        """Return live per-function tier-hit, zero-copy, parallel, and deopt counters."""
        return _MANAGER.stats()

    def reset_stats() -> None:
        """Reset live runtime telemetry counters for all auto-accelerated functions."""
        _MANAGER.reset_stats()

    # Zero-config magic: `import blitzpy.auto` enables automatic acceleration immediately
    # and keeps `blitzpy.auto(...)` callable too!
    if __name__ == "blitzpy.auto":
        sys.modules[__name__].__class__ = _CallableAutoModule
        enable()
