"""Compiles generated C extensions with clang -O3 and manages thread/process-safe on-disk .so cache."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sysconfig
import tempfile
import threading
import time
from types import ModuleType
from typing import Callable, Iterator
import uuid

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from .c_codegen import generate_c_extension
from .models import CompilationPlan, CompiledFunction, FunctionStaticFacts

# In-process lock registry (fcntl.flock is per-process, so we pair it with per-key threading locks)
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}
_LOAD_LOCK = threading.Lock()


def get_platform_arch_flags(
    system: str | None = None,
    machine: str | None = None,
) -> list[str]:
    """Return platform- and architecture-appropriate clang linker/target flags."""
    sys_name = platform.system() if system is None else system
    mach = (platform.machine() if machine is None else machine).lower()
    if sys_name == "Darwin":
        flags = ["-undefined", "dynamic_lookup"]
        if mach in ("arm64", "aarch64"):
            flags.append("-mcpu=native")
        elif mach in ("x86_64", "amd64"):
            flags.append("-march=native")
        return flags
    if sys_name == "Linux" and mach in ("aarch64", "arm64"):
        return ["-mcpu=native"]
    return ["-march=native"]


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve a writable cache directory without ever writing into site-packages."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("BLITZPY_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    try:
        cwd = Path.cwd()
        cwd_cache = cwd / ".blitzpy_cache"
        if cwd_cache.exists():
            if os.access(cwd_cache, os.W_OK):
                return cwd_cache
        elif os.access(cwd, os.W_OK):
            return cwd_cache
    except OSError:
        pass
    uid = getattr(os, "getuid", lambda: "user")()
    return Path(tempfile.gettempdir()) / f"blitzpy_cache_{uid}"


def _get_thread_lock(lock_key: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        lk = _KEY_LOCKS.get(lock_key)
        if lk is None:
            lk = threading.Lock()
            _KEY_LOCKS[lock_key] = lk
        return lk


@contextmanager
def _cache_key_lock(cache_dir: Path, module_name: str) -> Iterator[None]:
    """Acquire both an in-process thread lock and a cross-process advisory file lock."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / f".{module_name}.lock"
    tlock = _get_thread_lock(str(lock_path.resolve()))
    with tlock:
        if fcntl is None:
            yield
            return
        with open(lock_path, "a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def load_built_extension(
    fn: Callable[..., object],
    facts: FunctionStaticFacts,
    plan: CompilationPlan,
    so_path: str | Path,
    c_source: str,
    helper_functions: dict[str, Callable[..., object]] | None = None,
    compile_time_ms: float = 0.0,
    from_cache: bool = False,
) -> CompiledFunction:
    """Load an already-compiled native .so extension into the current process."""
    so_p = Path(so_path)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    module_name = so_p.name[: -len(ext_suffix)] if so_p.name.endswith(ext_suffix) else so_p.stem
    with _LOAD_LOCK:
        native_mod = _load_extension(module_name, so_p)
        native_mod.register_fallbacks(fn, helper_functions or {})
    return CompiledFunction(
        name=facts.name,
        original_fn=fn,
        facts=facts,
        plan=plan,
        native_module=native_mod,
        native_callable=native_mod.call,
        so_path=str(so_p),
        c_source=c_source,
        compile_time_ms=round(compile_time_ms, 2),
        from_cache=from_cache,
    )


def build_native_extension(
    fn: Callable[..., object],
    facts: FunctionStaticFacts,
    plan: CompilationPlan,
    cache_dir: Path,
    helper_functions: dict[str, Callable[..., object]] | None = None,
    rebuild: bool = False,
    load: bool = True,
) -> CompiledFunction:
    """Compile a CompilationPlan into a cached native CPython .so extension (thread/process-safe)."""
    if plan.compile_decision != "compile":
        return CompiledFunction(
            name=facts.name,
            original_fn=fn,
            facts=facts,
            plan=plan,
            native_module=None,
            native_callable=None,
            so_path=None,
            c_source=None,
            compile_time_ms=0.0,
            from_cache=False,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    t3 = plan.tiers.get(3)
    custom_body_hash = (
        hashlib.sha256(t3.custom_c_body.encode("utf-8")).hexdigest()[:8]
        if (t3 and t3.custom_c_body)
        else "ast"
    )
    cache_key_payload = (
        f"{facts.source_hash}:{plan.gate_policy.value}:{plan.confidence:.2f}:"
        f"{plan.trust_elide_entry_gates}:{custom_body_hash}:"
        f"{sorted((k, v.enabled) for k, v in plan.tiers.items())}"
    )
    key_hash = hashlib.sha256(cache_key_payload.encode("utf-8")).hexdigest()[:12]
    module_name = f"_blitzpy_{facts.name}_{key_hash}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    c_path = cache_dir / f"{module_name}.c"
    so_path = cache_dir / f"{module_name}{ext_suffix}"

    c_source = generate_c_extension(
        facts=facts,
        plan=plan,
        module_name=module_name,
        helper_functions=helper_functions,
    )

    from_cache = False
    compile_ms = 0.0

    with _cache_key_lock(cache_dir, module_name):
        if (
            not rebuild
            and so_path.exists()
            and c_path.exists()
            and c_path.read_text(encoding="utf-8") == c_source
        ):
            from_cache = True
        else:
            uniq = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
            c_tmp = cache_dir / f".{module_name}.{uniq}.c"
            so_tmp = cache_dir / f".{module_name}.{uniq}{ext_suffix}"
            try:
                c_tmp.write_text(c_source, encoding="utf-8")
                include_dir = sysconfig.get_paths()["include"]
                cmd = [
                    "clang",
                    "-O3",
                    "-fno-math-errno",
                    "-fno-trapping-math",
                    "-pthread",
                    "-shared",
                    "-fPIC",
                    f"-I{include_dir}",
                    str(c_tmp),
                    "-o",
                    str(so_tmp),
                    "-lm",
                ]
                cmd.extend(get_platform_arch_flags())

                t0 = time.perf_counter()
                proc = subprocess.run(cmd, capture_output=True, text=True)
                compile_ms = (time.perf_counter() - t0) * 1000.0
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"clang failed for {facts.name} (exit {proc.returncode}):\n"
                        f"STDERR:\n{proc.stderr}\nC SOURCE:\n{c_source}"
                    )

                # Atomic publication: readers never observe partial .c or .so files
                os.replace(c_tmp, c_path)
                os.replace(so_tmp, so_path)
            finally:
                _safe_unlink(c_tmp)
                _safe_unlink(so_tmp)

    if not load:
        return CompiledFunction(
            name=facts.name,
            original_fn=fn,
            facts=facts,
            plan=plan,
            native_module=None,
            native_callable=None,
            so_path=str(so_path),
            c_source=c_source,
            compile_time_ms=round(compile_ms, 2),
            from_cache=from_cache,
        )

    return load_built_extension(
        fn=fn,
        facts=facts,
        plan=plan,
        so_path=so_path,
        c_source=c_source,
        helper_functions=helper_functions,
        compile_time_ms=compile_ms,
        from_cache=from_cache,
    )


def _load_extension(module_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load native extension at {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
