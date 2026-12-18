"""Export verified, standalone, zero-dependency C11 CPython C extensions.

Unlike `pyblitz build` (which emits a multi-tier runtime bundle), `export-c`
produces a clean, human-readable, single-file `<Python.h>` C extension with:
  - ZERO runtime dependency on `pyblitz` (and zero `pyblitz` symbols/telemetry)
  - Multi-function `PyModuleDef` exporting all selected/eligible functions
  - Exact-type (`CheckExact`), bounds, overflow (`__builtin_*_overflow`), and
    `isfinite()` guards preserved verbatim
  - Idiomatic CPython fallback contract: returns `Py_NotImplemented` on any
    unsupported input/overflow/subclass so a 3-line pure-Python wrapper can
    fall back transparently to the original Python implementation
  - Optional automatic build + differential auto-fuzz verification against the
    actual exported `.c` file before finishing
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
import inspect
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sysconfig
import tempfile
from typing import Any, Callable

from . import opt_parallel, opt_simd_math, opt_simd_scan
from .ai_planner import create_planner
from .c_codegen import (
    _collect_all_dict_keys,
    _emit_inline_helper_c,
    _emit_tier1_atomic_inplace,
    _emit_tier2_gated,
    _emit_tier3_wrapper_and_kernel,
)
from .models import CompilationPlan, FunctionStaticFacts
from .runner import _load_script_namespace
from .static_analyzer import analyze_function
from .verifier import generate_auto_fuzz_cases


@dataclass
class ExportedFunctionInfo:
    """Metadata for a single function exported into the standalone C extension."""

    name: str
    params: list[str]
    policy: str
    tiers_included: list[int]
    uses_meth_o: bool
    verified: bool = False
    fuzz_passed: int = 0
    fuzz_total: int = 0
    failure_detail: str | None = None


@dataclass
class CExportResult:
    """Result summary for `export_c_module` / `pyblitz export-c`."""

    source_path: Path
    output_c_path: Path
    module_name: str
    exported_functions: list[ExportedFunctionInfo] = field(default_factory=list)
    skipped_functions: dict[str, str] = field(default_factory=dict)
    c_source: str = ""
    wrapper_path: Path | None = None
    setup_path: Path | None = None
    verified: bool = False
    portable_verified: bool = False
    ubsan_enabled: bool = False
    compiler_warnings: list[str] = field(default_factory=list)
    all_passed: bool = True


_HELPER_MOD_ZERO_SLOW = """
static FAST_NOINLINE_COLD int64_t _fast_mod_zero_slow(int64_t a, int64_t b) {
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}
""".lstrip()

_HELPER_UNBOX_F64_SLOW = """
static FAST_NOINLINE_COLD ExecStatus _fast_unbox_f64_slow(PyObject *obj, double *out) {
    if (PyFloat_CheckExact(obj)) {
        *out = PyFloat_AS_DOUBLE(obj);
        return EXEC_OK;
    }
    if (PyLong_CheckExact(obj)) {
        int _ov = 0;
        long long _lv = PyLong_AsLongLongAndOverflow(obj, &_ov);
        if (_ov) return DEOPT_OVERFLOW;
        *out = (double)_lv;
        return EXEC_OK;
    }
    return DEOPT_ELEMENT;
}
""".lstrip()

_HELPER_IPOW_CHECKED = """
static inline ExecStatus _fast_ipow_checked(int64_t base, int64_t exp, int64_t *out) {
    if (exp < 0) return DEOPT_NUMERIC;
    int64_t res = 1;
    int64_t b = base;
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) {
            if (_fast_mul_ov_i64(res, b, &res)) return DEOPT_OVERFLOW;
        }
        e >>= 1;
        if (e > 0) {
            if (_fast_mul_ov_i64(b, b, &b)) return DEOPT_OVERFLOW;
        }
    }
    *out = res;
    return EXEC_OK;
}
""".lstrip()

_HELPER_IPOW_FAST = """
static inline int64_t _fast_ipow_fast(int64_t base, int64_t exp) {
    int64_t res = 1;
    int64_t b = base;
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        e >>= 1;
        if (e > 0) b *= b;
    }
    return res;
}
""".lstrip()

_SINGLE_THREAD_POOL_SHIM = """
#ifndef FAST_MAX_THREADS
#define FAST_MAX_THREADS 1
#endif
typedef void (*_fast_work_fn)(void *ctx, int tid, int nt);
static inline int _fast_detect_threads(void) { return 1; }
static inline int _fast_pool_run(_fast_work_fn fn, void *ctx, int nt) {
    (void)nt;
    fn(ctx, 0, 1);
    return 1;
}
""".lstrip()


def _strip_telemetry(code: str) -> str:
    """Remove internal pyblitz telemetry and deopt counter macros from emitted C."""
    code = re.sub(r"PYBLITZ_STAT_INC\([^)]*\)\s*;", "", code)
    code = re.sub(r"_record_deopt\([^)]*\)\s*;", "", code)
    return code


def _namespace_function_code(code: str, fn_name: str) -> str:
    """Prefix per-function static C identifiers so multiple functions share one .c file."""
    pfx = f"_fn_{fn_name}"
    # Order longest/most-specific names first to prevent partial prefix matches
    replacements = [
        ("_tier3_zerocopy_entry", f"{pfx}_t3_zc_entry"),
        ("_tier3_simd_kernel_ParCtx", f"{pfx}_t3_simd_ParCtx"),
        ("_tier3_simd_kernel_trampoline", f"{pfx}_t3_simd_trampoline"),
        ("_tier3_simd_kernel_slice", f"{pfx}_t3_simd_slice"),
        ("_tier3_simd_kernel_seq", f"{pfx}_t3_simd_seq"),
        ("_tier3_simd_kernel", f"{pfx}_t3_simd_kernel"),
        ("_tier3_kernel_simd_ParCtx", f"{pfx}_t3_simd_ParCtx"),
        ("_tier3_kernel_simd_trampoline", f"{pfx}_t3_simd_trampoline"),
        ("_tier3_kernel_simd_slice", f"{pfx}_t3_simd_slice"),
        ("_tier3_kernel_simd_seq", f"{pfx}_t3_simd_seq"),
        ("_tier3_kernel_simd", f"{pfx}_t3_kernel_simd"),
        ("_tier3_kernel_ParCtx", f"{pfx}_t3_ParCtx"),
        ("_tier3_kernel_trampoline", f"{pfx}_t3_trampoline"),
        ("_tier3_kernel_slice", f"{pfx}_t3_slice"),
        ("_tier3_kernel_seq", f"{pfx}_t3_seq"),
        ("_tier3_kernel", f"{pfx}_t3_kernel"),
        ("_tier3_entry", f"{pfx}_t3_entry"),
        ("_tier2_kernel_slice", f"{pfx}_t2_kernel_slice"),
        ("_tier2_kernel_seq", f"{pfx}_t2_kernel_seq"),
        ("_tier2_trampoline", f"{pfx}_t2_trampoline"),
        ("_tier2_ParCtx", f"{pfx}_t2_ParCtx"),
        ("_tier2_kernel", f"{pfx}_t2_kernel"),
        ("_tier2_entry", f"{pfx}_t2_entry"),
        ("_tier1_entry", f"{pfx}_t1_entry"),
        ("_pyblitz_acquire_tls_f64", f"{pfx}_acquire_tls_f64"),
        ("_pyblitz_acquire_tls_obj", f"{pfx}_acquire_tls_obj"),
        ("_tls_f64_buf", f"{pfx}_tls_f64_buf"),
        ("_tls_f64_cap", f"{pfx}_tls_f64_cap"),
        ("_tls_obj_buf", f"{pfx}_tls_obj_buf"),
        ("_tls_obj_cap", f"{pfx}_tls_obj_cap"),
        ("_pyblitz_lcg_jump", f"{pfx}_lcg_jump"),
        ("_pyblitz_par_online_max_exp_pylist_f64", f"{pfx}_par_online_max_exp_pylist_f64"),
        ("_par_pylist_", f"{pfx}_par_pylist_"),
        ("_ParPyListCtx_", f"{pfx}_ParPyListCtx_"),
        ("_tier3_loop", f"{pfx}_t3_loop"),
        ("_par_float_", f"{pfx}_par_float_"),
        ("_bp_lcg_par_", f"{pfx}_lcg_par_"),
        ("___lcg_par_", f"{pfx}_lcg_par_"),
        ("_par_mandel_", f"{pfx}_par_mandel_"),
    ]
    out = _strip_telemetry(code)
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def _neutralize_branding(code: str) -> str:
    """Replace internal pyblitz symbol prefixes with neutral standalone C identifiers."""
    code = code.replace("_pyblitz_", "_fast_")
    code = code.replace("PYBLITZ_", "FAST_")
    code = code.replace("_PYBLITZ_", "_FAST_")
    return code


def _make_portable_c(code: str) -> str:
    """Rewrite GCC/Clang-specific extensions to portable C11/MSVC/GCC/Clang shims."""
    code = code.replace("__builtin_expect(", "FAST_EXPECT(")
    code = code.replace("__builtin_prefetch(", "FAST_PREFETCH(")
    code = code.replace("__attribute__((noinline, cold))", "FAST_NOINLINE_COLD")
    code = code.replace("__builtin_add_overflow(", "_fast_add_ov_i64(")
    code = code.replace("__builtin_sub_overflow(", "_fast_sub_ov_i64(")
    code = code.replace("__builtin_mul_overflow(", "_fast_mul_ov_i64(")
    code = code.replace("__builtin_popcount(", "_fast_popcount32(")
    code = re.sub(r"\*\s*restrict\b", "*FAST_RESTRICT", code)
    code = re.sub(r"\b_Thread_local\b", "FAST_THREAD_LOCAL", code)
    return code


def _emit_portability_shim(code: str) -> str:
    """Emit minimal cross-compiler portability macros & overflow helpers used by `code`."""
    parts: list[str] = []
    if "FAST_EXPECT(" in code:
        parts.append(
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "#define FAST_EXPECT(x, v) __builtin_expect((x), (v))\n"
            "#else\n"
            "#define FAST_EXPECT(x, v) (x)\n"
            "#endif"
        )
    if "FAST_PREFETCH(" in code:
        parts.append(
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "#define FAST_PREFETCH(addr, rw, loc) __builtin_prefetch((addr), (rw), (loc))\n"
            "#else\n"
            "#define FAST_PREFETCH(addr, rw, loc) ((void)(addr), (void)(rw), (void)(loc))\n"
            "#endif"
        )
    if "FAST_NOINLINE_COLD" in code:
        parts.append(
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "#define FAST_NOINLINE_COLD __attribute__((noinline, cold))\n"
            "#elif defined(_MSC_VER)\n"
            "#define FAST_NOINLINE_COLD __declspec(noinline)\n"
            "#else\n"
            "#define FAST_NOINLINE_COLD\n"
            "#endif"
        )
    if "FAST_RESTRICT" in code:
        parts.append(
            "#if defined(_MSC_VER)\n"
            "#define FAST_RESTRICT __restrict\n"
            "#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L && !defined(FAST_PORTABLE_FALLBACK)\n"
            "#define FAST_RESTRICT restrict\n"
            "#else\n"
            "#define FAST_RESTRICT\n"
            "#endif"
        )
    if "FAST_THREAD_LOCAL" in code:
        parts.append(
            "#if defined(_MSC_VER)\n"
            "#define FAST_THREAD_LOCAL __declspec(thread)\n"
            "#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L\n"
            "#define FAST_THREAD_LOCAL _Thread_local\n"
            "#elif defined(__GNUC__) || defined(__clang__)\n"
            "#define FAST_THREAD_LOCAL __thread\n"
            "#else\n"
            "#define FAST_THREAD_LOCAL\n"
            "#endif"
        )
    if "_fast_add_ov_i64(" in code:
        parts.append(
            "static inline int _fast_add_ov_i64(int64_t a, int64_t b, int64_t *out) {\n"
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "    return __builtin_add_overflow(a, b, out);\n"
            "#else\n"
            "    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 1;\n"
            "    *out = a + b;\n"
            "    return 0;\n"
            "#endif\n"
            "}"
        )
    if "_fast_sub_ov_i64(" in code:
        parts.append(
            "static inline int _fast_sub_ov_i64(int64_t a, int64_t b, int64_t *out) {\n"
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "    return __builtin_sub_overflow(a, b, out);\n"
            "#else\n"
            "    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return 1;\n"
            "    *out = a - b;\n"
            "    return 0;\n"
            "#endif\n"
            "}"
        )
    if "_fast_mul_ov_i64(" in code:
        parts.append(
            "static inline int _fast_mul_ov_i64(int64_t a, int64_t b, int64_t *out) {\n"
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "    return __builtin_mul_overflow(a, b, out);\n"
            "#else\n"
            "    if (a == 0 || b == 0) { *out = 0; return 0; }\n"
            "    if ((a == -1 && b == INT64_MIN) || (b == -1 && a == INT64_MIN)) return 1;\n"
            "    if (a > 0) {\n"
            "        if (b > 0) { if (a > INT64_MAX / b) return 1; }\n"
            "        else       { if (b < INT64_MIN / a) return 1; }\n"
            "    } else {\n"
            "        if (b > 0) { if (a < INT64_MIN / b) return 1; }\n"
            "        else       { if (a < INT64_MAX / b) return 1; }\n"
            "    }\n"
            "    *out = a * b;\n"
            "    return 0;\n"
            "#endif\n"
            "}"
        )
    if "_fast_popcount32(" in code:
        parts.append(
            "static inline int _fast_popcount32(uint32_t x) {\n"
            "#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)\n"
            "    return __builtin_popcount(x);\n"
            "#else\n"
            "    x = x - ((x >> 1) & 0x55555555U);\n"
            "    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);\n"
            "    return (int)((((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24);\n"
            "#endif\n"
            "}"
        )
    return "\n".join(parts) + ("\n" if parts else "")


def _validate_exported_c(c_source: str, *, include_parallel: bool) -> None:
    """Run defensive static portability & cleanliness assertions on emitted standalone C."""
    if "pyblitz" in c_source.lower():
        raise RuntimeError("Defensive check failed: leaked internal `pyblitz` identifier in exported C.")
    if not include_parallel:
        if "#include <pthread.h>" in c_source:
            raise RuntimeError("Defensive check failed: `<pthread.h>` emitted in single-threaded export.")
        if "#include <stdatomic.h>" in c_source:
            raise RuntimeError("Defensive check failed: `<stdatomic.h>` emitted in single-threaded export.")

    in_clang_guard = False
    int128_guard_depth = 0
    if_depth = 0
    int128_guard_depths: list[int] = []
    for lineno, line in enumerate(c_source.splitlines(), start=1):
        stripped = line.strip()
        if stripped in ("#ifdef __clang__", "#if defined(__clang__)"):
            in_clang_guard = True
            if_depth += 1
        elif stripped.startswith("#if"):
            if_depth += 1
            if "defined(__SIZEOF_INT128__)" in stripped and "!defined(FAST_NO_INT128)" in stripped:
                int128_guard_depths.append(if_depth)
                int128_guard_depth += 1
        elif stripped.startswith("#else") or stripped.startswith("#elif"):
            if int128_guard_depths and int128_guard_depths[-1] == if_depth:
                int128_guard_depths.pop()
                int128_guard_depth -= 1
        elif stripped.startswith("#endif"):
            in_clang_guard = False
            if int128_guard_depths and int128_guard_depths[-1] == if_depth:
                int128_guard_depths.pop()
                int128_guard_depth -= 1
            if_depth = max(0, if_depth - 1)
        elif stripped.startswith("#pragma clang") and not in_clang_guard:
            raise RuntimeError(
                f"Defensive check failed: unguarded `#pragma clang` at line {lineno} in exported C."
            )
        if not include_parallel and "__int128" in stripped and int128_guard_depth == 0:
            raise RuntimeError(
                f"Defensive check failed: unguarded `__int128` at line {lineno} in exported C."
            )


def _emit_wrapper_py(module_name: str, source_name: str, funcs: list[ExportedFunctionInfo]) -> str:
    lines = [
        f'"""Drop-in pure-Python fallback wrapper for standalone C module `{module_name}`."""',
        "",
        "from __future__ import annotations",
        "",
        "try:",
        f"    import {module_name} as _c_ext",
        "except ImportError:",
        "    _c_ext = None",
        "",
        f"# Paste or adapt the pattern below inside `{source_name}`:",
        "",
    ]
    for fn in funcs:
        sig = ", ".join(fn.params)
        lines.extend(
            [
                f"def {fn.name}({sig}):",
                "    if _c_ext is not None:",
                f"        _res = _c_ext.{fn.name}({sig})",
                "        if _res is not NotImplemented:",
                "            return _res",
                f"    # ... original pure-Python body of {fn.name} ...",
                "    raise NotImplementedError",
                "",
            ]
        )
    return "\n".join(lines)


def _emit_setup_py(module_name: str, c_filename: str, include_parallel: bool) -> str:
    unix_args = ["-O3", "-std=c11", "-fno-math-errno", "-fno-trapping-math"]
    if include_parallel:
        unix_args.append("-pthread")
    msvc_args = ["/O2", "/std:c11"]
    return (
        "from setuptools import Extension, setup\n"
        "from setuptools.command.build_ext import build_ext\n\n"
        "class PortableBuildExt(build_ext):\n"
        "    def build_extensions(self):\n"
        "        ctype = self.compiler.compiler_type\n"
        f"        flags = {msvc_args!r} if ctype == 'msvc' else {unix_args!r}\n"
        "        for ext in self.extensions:\n"
        "            ext.extra_compile_args = list(flags)\n"
        "        super().build_extensions()\n\n"
        "ext = Extension(\n"
        f"    {module_name!r},\n"
        f"    sources=[{c_filename!r}],\n"
        ")\n\n"
        "setup(\n"
        f"    name={module_name!r},\n"
        "    version='0.1.0',\n"
        "    ext_modules=[ext],\n"
        "    cmdclass={'build_ext': PortableBuildExt},\n"
        ")\n"
    )


def _select_c_compiler() -> str:
    env_cc = os.environ.get("CC")
    if env_cc and shutil.which(env_cc.split()[0]):
        return env_cc.split()[0]
    for candidate in ("clang", "gcc", "cc"):
        if shutil.which(candidate):
            return candidate
    raise RuntimeError("No C compiler found on PATH (tried $CC, clang, gcc, cc).")


def _compile_standalone_c(
    c_source: str,
    module_name: str,
    build_dir: Path,
    include_parallel: bool,
    *,
    strict: bool = True,
    sanitize: bool = True,
    extra_defines: list[str] | None = None,
    compiler: str | None = None,
) -> tuple[Path, list[str], bool]:
    """Compile a standalone exported `.c` file with zero pyblitz dependencies.

    Returns ``(so_path, warnings_list, ubsan_used)``.
    """
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    c_path = build_dir / f"{module_name}.c"
    so_path = build_dir / f"{module_name}{ext_suffix}"
    c_path.write_text(c_source, encoding="utf-8")

    cc = compiler or _select_c_compiler()
    include_dir = sysconfig.get_paths()["include"]

    def _build_cmd(use_ubsan: bool) -> list[str]:
        cmd = [
            cc,
            "-O2" if use_ubsan else "-O3",
            "-std=c11",
            "-fno-math-errno",
            "-fno-trapping-math",
            "-shared",
            "-fPIC",
        ]
        if strict:
            cmd.extend(
                [
                    "-Wall",
                    "-Wextra",
                    "-Wunknown-pragmas",
                    "-Werror=implicit-function-declaration",
                    "-Werror=return-type",
                    "-Werror=incompatible-pointer-types",
                ]
            )
        if use_ubsan:
            cmd.extend(["-fsanitize=undefined", "-fsanitize-trap=undefined"])
        for d in extra_defines or ():
            cmd.append(f"-D{d}")
        cmd.extend([f"-I{include_dir}", str(c_path), "-o", str(so_path), "-lm"])
        if include_parallel:
            cmd.append("-pthread")
        if platform.system() == "Darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
            if platform.machine() == "arm64" and not extra_defines:
                cmd.append("-mcpu=native")
        elif not extra_defines:
            cmd.append("-march=native")
        return cmd

    ubsan_used = bool(sanitize)
    proc = subprocess.run(_build_cmd(ubsan_used), capture_output=True, text=True)
    if proc.returncode != 0 and ubsan_used and (
        "sanitize" in proc.stderr.lower() or "unrecognized" in proc.stderr.lower()
    ):
        ubsan_used = False
        proc = subprocess.run(_build_cmd(False), capture_output=True, text=True)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Standalone C compilation failed (compiler={cc}, exit {proc.returncode}):\n{proc.stderr}"
        )
    warnings_list = [ln for ln in proc.stderr.splitlines() if "warning:" in ln.lower()]
    return so_path, warnings_list, ubsan_used


def _values_equal(expected: Any, actual: Any, rtol: float = 1e-6) -> bool:
    import math

    if isinstance(expected, Exception) or isinstance(actual, Exception):
        return type(expected) is type(actual)
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(expected, (int, float)) or not isinstance(actual, (int, float)):
            return False
        fe, fa = float(expected), float(actual)
        if math.isnan(fe) and math.isnan(fa):
            return True
        if math.isinf(fe) or math.isinf(fa):
            return fe == fa
        return math.isclose(fe, fa, rel_tol=rtol, abs_tol=1e-9)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_equal(x, y, rtol=rtol) for x, y in zip(expected, actual)
        )
    return expected == actual


def _eval_with_fallback(
    c_fn: Callable[..., Any],
    py_fn: Callable[..., Any],
    args: tuple[Any, ...],
) -> Any:
    try:
        res = c_fn(*args)
        if res is not NotImplemented:
            return res
        return py_fn(*args)
    except Exception as exc:
        return exc


def _eval_py(py_fn: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    try:
        return py_fn(*args)
    except Exception as exc:
        return exc


def _clone_arg(arg: Any) -> Any:
    from array import array

    if isinstance(arg, list):
        return [dict(x) if isinstance(x, dict) else x for x in arg]
    if isinstance(arg, array):
        return array(arg.typecode, arg)
    return arg


def export_c_module(
    source_path: str | Path,
    output_c_path: str | Path,
    *,
    module_name: str | None = None,
    functions: list[str] | None = None,
    include_parallel: bool = False,
    verify: bool = True,
    verify_portable: bool = True,
    emit_wrapper: bool = False,
    emit_setup: bool = False,
    provider: str = "offline",
    model: str | None = None,
) -> CExportResult:
    """Export eligible pure-Python functions from `source_path` into a standalone C11 `.c` extension.

    The emitted `.c` file has zero runtime dependency on `pyblitz` and returns
    `NotImplemented` whenever an input falls outside the verified fast path
    (subclasses, bigint overflow, NaN/Inf, bad types) so callers fall back
    cleanly to the original Python function.
    """
    src_path = Path(source_path).resolve()
    out_c = Path(output_c_path).resolve()
    out_c.parent.mkdir(parents=True, exist_ok=True)
    mod_name = (module_name or out_c.stem).replace("-", "_")
    if not mod_name.isidentifier():
        raise ValueError(f"Invalid C module name: {mod_name!r}")

    ns = _load_script_namespace(src_path, run_main_guard=False)
    user_funcs: dict[str, Callable[..., Any]] = {
        name: obj
        for name, obj in ns.items()
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == "_pyblitz_loaded_script"
    }

    selected_names = set(functions) if functions else None
    if selected_names is not None:
        missing = sorted(selected_names - set(user_funcs.keys()))
        if missing:
            raise ValueError(f"Requested function(s) not found in {src_path.name}: {', '.join(missing)}")

    planner = create_planner(provider=provider, model=model)

    exported_infos: list[ExportedFunctionInfo] = []
    skipped: dict[str, str] = {}
    plans_by_name: dict[str, tuple[Callable[..., Any], FunctionStaticFacts, CompilationPlan]] = {}

    emitted_inline_helpers: dict[str, str] = {}
    all_dict_keys: set[str] = set()
    fn_code_blocks: list[str] = []
    py_entry_blocks: list[str] = []
    method_defs: list[str] = []
    any_byte_scan = False
    any_soa_attr = False

    for name, fn in sorted(user_funcs.items()):
        if selected_names is not None and name not in selected_names:
            continue
        if selected_names is None and name == "main":
            skipped[name] = "entrypoint_orchestrator"
            continue

        helpers = {hname: hfn for hname, hfn in user_funcs.items() if hname != name}
        facts = analyze_function(fn, module_functions=set(helpers.keys()))
        plan = planner.plan(facts)

        if plan.compile_decision != "compile":
            skipped[name] = f"{plan.gate_policy.value}: {plan.rationale}"
            continue

        t1 = plan.tiers.get(1)
        t2 = plan.tiers.get(2)
        t3 = plan.tiers.get(3)

        # In standalone C export, we only emit genuine fast native paths
        # (Tier 3, Tier 2, or Tier 1 two-phase atomic in-place). Generic Tier 1
        # C-API fallback is omitted because returning NotImplemented lets the
        # upstream Python implementation run directly with zero bloat!
        use_t3 = bool(t3 and t3.enabled)
        use_t2 = bool(t2 and t2.enabled)
        use_t1_atomic = bool(t1 and t1.enabled and facts.atomic_inplace_target is not None and not use_t2 and not use_t3)

        if not (use_t3 or use_t2 or use_t1_atomic):
            skipped[name] = "no_fast_native_tier (falls back to pure Python)"
            continue

        tree = ast.parse(facts.source)
        fn_node = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
        active_helpers = {h: hfn for h, hfn in helpers.items() if h in facts.internal_callees}
        helper_names = set(active_helpers.keys())

        for hname in sorted(helper_names):
            if hname not in emitted_inline_helpers:
                emitted_inline_helpers[hname] = _emit_inline_helper_c(active_helpers[hname])

        all_dict_keys.update(_collect_all_dict_keys(plan))
        if any(
            pt in ("bytes", "ascii_str")
            for ts in plan.tiers.values()
            for pt in ts.param_types.values()
        ):
            any_byte_scan = True

        par_var = facts.parallel_reduction_var if include_parallel else None
        per_fn_sections: list[str] = []
        tiers_included: list[int] = []

        if use_t3 and t3 is not None:
            per_fn_sections.append(
                _emit_tier3_wrapper_and_kernel(
                    fn_node,
                    t3,
                    helper_names,
                    plan.trust_elide_entry_gates,
                    facts.loop_depth,
                    parallel_reduction_var=par_var,
                    allow_parallel=include_parallel,
                )
            )
            tiers_included.append(3)

        if use_t2 and t2 is not None:
            per_fn_sections.append(
                _emit_tier2_gated(
                    fn_node,
                    t2,
                    helper_names,
                    loop_depth=facts.loop_depth,
                    parallel_reduction_var=par_var,
                    allow_parallel=include_parallel,
                )
            )
            tiers_included.append(2)

        if use_t1_atomic and facts.atomic_inplace_target is not None:
            per_fn_sections.append(
                _emit_tier1_atomic_inplace(
                    fn_node,
                    facts.atomic_inplace_target,
                    sorted(helper_names),
                )
            )
            tiers_included.append(1)

        raw_fn_code = "\n".join(per_fn_sections)
        if "_ATTR_SOA_COLS" in raw_fn_code:
            any_soa_attr = True
        ns_fn_code = _namespace_function_code(raw_fn_code, name)
        fn_code_blocks.append(f"/* === {name}({', '.join(facts.params)}) === */\n" + ns_fn_code)

        # Clean CPython entrypoint: try fastest verified tier(s), else Py_RETURN_NOTIMPLEMENTED
        pfx = f"_fn_{name}"
        use_meth_o = len(facts.params) == 1
        disp_lines = [
            f"static PyObject *py_{name}(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {{",
            "    (void)self;",
            "    PyObject *out = NULL;",
            "    ExecStatus st = DEOPT_TYPE;",
        ]
        if 3 in tiers_included:
            disp_lines.extend(
                [
                    f"    st = {pfx}_t3_entry(args, nargs, &out);",
                    "    if (__builtin_expect(st == EXEC_OK, 1)) return out;",
                    "    if (st == EXEC_PYERR) return NULL;",
                ]
            )
        if 2 in tiers_included:
            disp_lines.extend(
                [
                    f"    st = {pfx}_t2_entry(args, nargs, &out);",
                    "    if (__builtin_expect(st == EXEC_OK, 1)) return out;",
                    "    if (st == EXEC_PYERR) return NULL;",
                ]
            )
        if 1 in tiers_included:
            disp_lines.extend(
                [
                    f"    st = {pfx}_t1_entry(args, nargs, &out);",
                    "    if (__builtin_expect(st == EXEC_OK, 1)) return out;",
                    "    if (st == EXEC_PYERR) return NULL;",
                ]
            )
        disp_lines.append("    Py_RETURN_NOTIMPLEMENTED;")
        disp_lines.append("}")

        if use_meth_o:
            disp_lines.extend(
                [
                    f"static PyObject *py_{name}_o(PyObject *self, PyObject *arg) {{",
                    "    PyObject *args[1] = {arg};",
                    f"    return py_{name}(self, args, 1);",
                    "}",
                ]
            )
            method_defs.append(
                f'    {{"{name}", (PyCFunction)py_{name}_o, METH_O, "Native accelerated {name} (returns NotImplemented on fallback)"}},'
            )
        else:
            method_defs.append(
                f'    {{"{name}", (PyCFunction)(void (*)(void))py_{name}, METH_FASTCALL, "Native accelerated {name} (returns NotImplemented on fallback)"}},'
            )

        py_entry_blocks.append("\n".join(disp_lines))
        exported_infos.append(
            ExportedFunctionInfo(
                name=name,
                params=list(facts.params),
                policy=plan.gate_policy.value,
                tiers_included=tiers_included,
                uses_meth_o=use_meth_o,
            )
        )
        plans_by_name[name] = (fn, facts, plan)

    if not exported_infos:
        raise RuntimeError(
            f"No eligible functions to export from {src_path.name}. Skipped: {skipped}"
        )

    combined_body = _make_portable_c(
        _neutralize_branding(
            "\n".join(emitted_inline_helpers.values())
            + "\n"
            + "\n".join(fn_code_blocks)
            + "\n"
            + "\n".join(py_entry_blocks)
        )
    )

    needs_simd_math = (
        "_fast_fast_" in combined_body
        or "_fast_vexp_" in combined_body
        or "_fast_u64_to_f64" in combined_body
        or "_fast_f64_to_u64" in combined_body
    )
    needs_pool = (
        "_fast_pool_run" in combined_body
        or "_fast_detect_threads" in combined_body
        or "_fast_cpu_pause" in combined_body
    )
    needs_mod_zero_slow = "_fast_mod_zero_slow" in combined_body
    needs_unbox_f64_slow = "_fast_unbox_f64_slow" in combined_body
    needs_ipow_checked = "_fast_ipow_checked" in combined_body
    needs_ipow_fast = "_fast_ipow_fast" in combined_body
    needs_critical = "FAST_CRITICAL_BEGIN" in combined_body

    simd_math_code = (
        _make_portable_c(_neutralize_branding(opt_simd_math.EMIT_C_HELPERS))
        if needs_simd_math
        else ""
    )
    pool_code = ""
    if needs_pool:
        if include_parallel:
            pool_code = _make_portable_c(
                _neutralize_branding(
                    _strip_telemetry(
                        opt_parallel.emit_spin_pool_runtime(
                            include_simd_math_trampolines=needs_simd_math
                        )
                    )
                )
            )
        else:
            pool_code = _SINGLE_THREAD_POOL_SHIM

    extra_helpers_code = "".join(
        [
            _HELPER_MOD_ZERO_SLOW if needs_mod_zero_slow else "",
            _HELPER_UNBOX_F64_SLOW if needs_unbox_f64_slow else "",
            _HELPER_IPOW_CHECKED if needs_ipow_checked else "",
            _HELPER_IPOW_FAST if needs_ipow_fast else "",
        ]
    )
    all_code_for_shim = simd_math_code + pool_code + extra_helpers_code + combined_body
    portability_shim = _emit_portability_shim(all_code_for_shim)

    # Assemble clean minimal header
    header_lines = [
        f"/* Standalone portable C11 CPython extension: {mod_name}",
        f" * Exported functions: {', '.join(f.name for f in exported_infos)}",
        " * Zero external runtime dependencies — returns NotImplemented on fallback.",
        " */",
        "#define PY_SSIZE_T_CLEAN",
        "#include <Python.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <math.h>",
    ]
    needs_atomics = bool(
        re.search(
            r"\b(_Atomic|atomic_(?:init|load|store|fetch_add|fetch_sub|exchange|compare_exchange))\b",
            all_code_for_shim,
        )
    )
    if include_parallel and needs_pool:
        header_lines.extend(
            [
                "#if defined(_WIN32)",
                '#error "Parallel export (--parallel) requires POSIX pthreads; re-export without --parallel for Windows MSVC builds."',
                "#endif",
                "#include <pthread.h>",
                "#include <stdatomic.h>",
                "#include <unistd.h>",
            ]
        )
    elif needs_atomics:
        header_lines.append("#include <stdatomic.h>")
    if any_byte_scan:
        header_lines.append(opt_simd_scan.SIMD_HEADERS.strip())
    if include_parallel and needs_pool:
        header_lines.append(f"#define FAST_MAX_THREADS {opt_parallel.PYBLITZ_MAX_THREADS}")
    if needs_critical:
        header_lines.extend(
            [
                "#ifdef Py_GIL_DISABLED",
                "#define FAST_CRITICAL_BEGIN(obj) Py_BEGIN_CRITICAL_SECTION(obj)",
                "#define FAST_CRITICAL_END() Py_END_CRITICAL_SECTION()",
                "#else",
                "#define FAST_CRITICAL_BEGIN(obj) do {",
                "#define FAST_CRITICAL_END() } while (0)",
                "#endif",
            ]
        )

    header_lines.extend(
        [
            "",
            "typedef enum {",
            "    EXEC_OK = 0,",
            "    DEOPT_TYPE = 1,",
            "    DEOPT_OVERFLOW = 2,",
            "    DEOPT_ELEMENT = 3,",
            "    DEOPT_DICT_SHAPE = 4,",
            "    DEOPT_LENGTH = 5,",
            "    EXEC_PYERR = 6,",
            "    DEOPT_NUMERIC = 7",
            "} ExecStatus;",
            "",
        ]
    )

    sections = ["\n".join(header_lines)]
    if portability_shim:
        sections.append(portability_shim)
    if simd_math_code:
        sections.append(simd_math_code)
    if pool_code:
        sections.append(pool_code)

    if any_soa_attr:
        sections.append("static PyObject *_ATTR_SOA_COLS = NULL;")
    for k in sorted(all_dict_keys):
        sections.append(f"static PyObject *_KEY_{k} = NULL;")

    if extra_helpers_code:
        sections.append(extra_helpers_code)

    sections.append(combined_body)

    # Module definition & PyInit (all 9 PyModuleDef fields initialized cleanly)
    init_lines = [
        "",
        f"static PyMethodDef {mod_name}_methods[] = {{",
        *method_defs,
        "    {NULL, NULL, 0, NULL}",
        "};",
        "",
        f"static struct PyModuleDef {mod_name}_module = {{",
        "    PyModuleDef_HEAD_INIT,",
        f'    "{mod_name}",',
        f'    "Standalone native C11 acceleration module for {src_path.name}",',
        "    -1,",
        f"    {mod_name}_methods,",
        "    NULL,",
        "    NULL,",
        "    NULL,",
        "    NULL",
        "};",
        "",
        f"PyMODINIT_FUNC PyInit_{mod_name}(void) {{",
    ]
    if any_soa_attr:
        init_lines.append('    _ATTR_SOA_COLS = PyUnicode_InternFromString("_fast_soa_columns");')
        init_lines.append("    if (!_ATTR_SOA_COLS) return NULL;")
    for k in sorted(all_dict_keys):
        init_lines.append(f'    _KEY_{k} = PyUnicode_InternFromString("{k}");')
        init_lines.append(f"    if (!_KEY_{k}) return NULL;")
    init_lines.extend(
        [
            f"    return PyModule_Create(&{mod_name}_module);",
            "}",
            "",
        ]
    )
    sections.append("\n".join(init_lines))

    c_source = "\n".join(sections)
    _validate_exported_c(c_source, include_parallel=include_parallel)
    out_c.write_text(c_source, encoding="utf-8")

    wrapper_path: Path | None = None
    if emit_wrapper:
        wrapper_path = out_c.with_name(f"{mod_name}_wrapper.py")
        wrapper_path.write_text(
            _emit_wrapper_py(mod_name, src_path.name, exported_infos),
            encoding="utf-8",
        )

    setup_path: Path | None = None
    if emit_setup:
        setup_path = out_c.with_name("setup.py")
        setup_path.write_text(
            _emit_setup_py(mod_name, out_c.name, include_parallel=include_parallel),
            encoding="utf-8",
        )

    all_passed = True
    portable_verified = False
    ubsan_enabled = False
    compiler_warnings: list[str] = []

    def _run_fuzz_pass(so_path: Path, tag: str) -> bool:
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to import compiled standalone extension {so_path}")
        ext_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext_mod)

        pass_ok = True
        for info in exported_infos:
            orig_fn, facts, plan = plans_by_name[info.name]
            c_fn = getattr(ext_mod, info.name)
            fuzz_cases = generate_auto_fuzz_cases(facts, plan)
            passed = 0
            first_fail: str | None = None
            for tc in fuzz_cases:
                args_py = tuple(_clone_arg(a) for a in tc.args)
                args_c = tuple(_clone_arg(a) for a in tc.args)
                exp = _eval_py(orig_fn, args_py)
                act = _eval_with_fallback(c_fn, orig_fn, args_c)
                ok = _values_equal(exp, act, rtol=tc.float_rtol)
                if ok and facts.mutates_containers:
                    ok = _values_equal(args_py[0], args_c[0], rtol=tc.float_rtol)
                if ok:
                    passed += 1
                elif first_fail is None:
                    first_fail = f"[{tag}] {tc.name} ({tc.category}): expected {exp!r}, got {act!r}"
            if tag == "native":
                info.fuzz_passed = passed
                info.fuzz_total = len(fuzz_cases)
                info.verified = passed == len(fuzz_cases)
                info.failure_detail = first_fail
            elif passed != len(fuzz_cases):
                info.verified = False
                info.failure_detail = first_fail
            if passed != len(fuzz_cases):
                pass_ok = False
        return pass_ok

    if verify:
        with tempfile.TemporaryDirectory() as tmp_native:
            so_native, warns_native, ubsan_native = _compile_standalone_c(
                c_source,
                mod_name,
                Path(tmp_native),
                include_parallel=include_parallel,
                strict=True,
                sanitize=True,
            )
            compiler_warnings.extend(warns_native)
            ubsan_enabled = ubsan_native
            if not _run_fuzz_pass(so_native, "native"):
                all_passed = False

        if verify_portable:
            with tempfile.TemporaryDirectory() as tmp_port:
                so_port, warns_port, ubsan_port = _compile_standalone_c(
                    c_source,
                    mod_name,
                    Path(tmp_port),
                    include_parallel=include_parallel,
                    strict=True,
                    sanitize=True,
                    extra_defines=["FAST_PORTABLE_FALLBACK", "FAST_NO_INT128"],
                )
                compiler_warnings.extend(warns_port)
                ubsan_enabled = ubsan_enabled and ubsan_port
                portable_ok = _run_fuzz_pass(so_port, "portable")
                portable_verified = portable_ok
                if not portable_ok:
                    all_passed = False

    return CExportResult(
        source_path=src_path,
        output_c_path=out_c,
        module_name=mod_name,
        exported_functions=exported_infos,
        skipped_functions=skipped,
        c_source=c_source,
        wrapper_path=wrapper_path,
        setup_path=setup_path,
        verified=verify,
        portable_verified=portable_verified,
        ubsan_enabled=ubsan_enabled,
        compiler_warnings=compiler_warnings,
        all_passed=all_passed,
    )
