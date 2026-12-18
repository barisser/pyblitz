"""Safe GIL-held read-only multi-core `PyList[float]` streaming reductions.

Why this is 100% sound on standard GIL-enabled CPython (`#ifndef Py_GIL_DISABLED`):
  1. The parallel path is strictly guarded by `#ifndef Py_GIL_DISABLED`. On
     free-threaded builds (3.13t/3.14t), it compiles out cleanly and falls back
     to the sequential 4-way unrolled loop.
  2. On standard GIL-enabled CPython, the calling thread HOLDS THE GIL for the
     entire duration of `_pyblitz_pool_run(...)` (NEVER calling
     `Py_BEGIN_ALLOW_THREADS`). Because the GIL is held while waiting for
     workers to join, NO Python code on any other thread can run, resize or
     mutate the `PyList`, or modify any `PyFloatObject` refcount.
  3. Worker threads NEVER call any CPython C-API function, NEVER touch
     refcounts, and NEVER allocate. They perform strictly read-only memory
     loads:
       - `items[i]` from `((PyListObject *)p)->ob_item`
       - `PyFloat_CheckExact(o)` -> pure inline `Py_TYPE(o) == &PyFloat_Type`
       - `PyFloat_AS_DOUBLE(o)`  -> pure inline `((PyFloatObject *)o)->ob_fval`
  4. If ANY worker encounters `!PyFloat_CheckExact(o)` (mixed `int`,
     `WeirdFloat`, `"trap"`, `None`, bigint, etc.), it atomically sets
     `abort_flag = 1`, records `statuses[tid] = DEOPT_ELEMENT`, and exits.
     The main thread (still holding the GIL) falls back cleanly with ZERO
     partial mutation to the existing checked sequential path, which handles
     mixed exact `int`s via `_pyblitz_unbox_f64_slow` or deopts cleanly to
     Tier 2/1/0.
  5. If `_pyblitz_pool_run` returns 0 (`pthread_mutex_trylock` busy under
     multi-threaded Python callers), the main thread falls back immediately to
     the sequential loop without blocking.
  6. Any `NaN`/`±Inf` in any element propagates through `partials[0..nt-1]` into
     the accumulated result and is caught by Tier 3's post-kernel `isfinite()`
     exit barrier (`DEOPT_NUMERIC` -> Tier 2/0).
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

PAR_PYLIST_THRESHOLD = 16384
PAR_PYLIST_LSE_THRESHOLD = 16384


def _collect_captured_vars(
    expr: ast.expr,
    ivar: str,
    list_params: set[str],
    var_types: dict[str, str],
    local_list_vars: dict[str, str],
    call_name_fn: Callable[[ast.Call], str | None],
) -> dict[str, str] | None:
    """Collect free C scalar / length variables referenced by `expr`.

    Returns `{c_var_name: c_type}` or `None` if `expr` references anything that
    cannot be safely captured by value into a read-only worker context struct.
    """
    captures: dict[str, str] = {}

    def _visit(node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            # `node.value` is already verified to be a `list[f64]` param indexed by `ivar`.
            return _visit(node.slice)
        if isinstance(node, ast.Call):
            cname = call_name_fn(node)
            if cname == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                lname = node.args[0].id
                if lname in local_list_vars:
                    captures[f"_outlen_{lname}"] = "Py_ssize_t"
                elif lname in var_types:
                    captures[f"_len_{lname}"] = "Py_ssize_t"
                else:
                    return False
                return True
            for arg in node.args:
                if not _visit(arg):
                    return False
            for kw in node.keywords:
                if not _visit(kw.value):
                    return False
            return True
        if isinstance(node, ast.Name):
            name = node.id
            if name == ivar:
                return True
            vt = var_types.get(name)
            if vt == "f64":
                captures[name] = "double"
                return True
            if vt == "i64":
                captures[name] = "int64_t"
                return True
            return False
        for child in ast.iter_child_nodes(node):
            if not _visit(child):
                return False
        return True

    if not _visit(expr):
        return None
    return captures


def try_emit_parallel_pylist_reduction(
    emitter: Any,
    rhs_node: ast.expr,
    rhs_tpl: str,
    acc: str,
    ivar: str,
    stop_tmp: str,
    list_params: list[str],
    item_ptrs: dict[str, str],
) -> str | None:
    """Emit a file-scope GIL-held read-only parallel trampoline + dispatch for a boxed `PyList[float]` reduction.

    Assumes the caller has ALREADY emitted:
      - `if (__builtin_expect({stop_tmp} > _len_{p}, 0)) return DEOPT_LENGTH;` for all `p in list_params`
      - `PyObject *const *restrict {item_ptrs[p]} = ((PyListObject *){p})->ob_item;` for all `p in list_params`

    Returns the C variable name `par_done_var` (int, 1 if parallel succeeded else 0) so the caller
    can wrap its existing sequential 4-way unrolled + checked scalar tail in `if (!{par_done_var}) { ... }`.
    Returns `None` if this reduction cannot be safely parallelized.
    """
    if not hasattr(emitter, "hoisted_file_code"):
        return None
    if not list_params or len(list_params) > 4:
        return None
    # Defense-in-depth: worker expression must NEVER invoke any CPython C-API symbol.
    if "Py" in rhs_tpl:
        return None
    if ivar.startswith("_bp_"):
        return None

    captures = _collect_captured_vars(
        rhs_node,
        ivar,
        set(list_params),
        emitter.var_types,
        emitter.local_list_vars,
        emitter._call_name,
    )
    if captures is None:
        return None
    if any(k.startswith("_bp_") for k in captures):
        return None

    tag = emitter._next_tmp("par_pylist")
    ctx_type = f"_ParPyListCtx_{tag}"
    tramp_fn = f"_par_pylist_tramp_{tag}"

    # Build file-scope context struct + worker trampoline (guarded by #ifndef Py_GIL_DISABLED)
    fl: list[str] = []
    fl.append("#ifndef Py_GIL_DISABLED")
    fl.append("typedef struct {")
    for p in list_params:
        fl.append(f"    PyObject *const *items_{p};")
    for k, ct in sorted(captures.items()):
        fl.append(f"    {ct} cap_{k};")
    fl.append("    int64_t stop;")
    fl.append("    _Atomic int abort_flag;")
    fl.append("    _Alignas(64) double partials[PYBLITZ_MAX_THREADS];")
    fl.append("    ExecStatus statuses[PYBLITZ_MAX_THREADS];")
    fl.append(f"}} {ctx_type};")
    fl.append("")
    fl.append(f"static void {tramp_fn}(void *_bp_vctx, int _bp_tid, int _bp_nt) {{")
    fl.append("#if defined(__clang__)")
    fl.append("    #pragma clang fp reassociate(on) contract(fast)")
    fl.append("#endif")
    fl.append(f"    {ctx_type} *_bp_c = ({ctx_type} *)_bp_vctx;")
    fl.append("    const int64_t _bp_stop = _bp_c->stop;")
    fl.append("    const int64_t _bp_q = _bp_stop / (int64_t)_bp_nt;")
    fl.append("    const int64_t _bp_r = _bp_stop % (int64_t)_bp_nt;")
    fl.append(
        "    const int64_t _bp_cs = (int64_t)_bp_tid * _bp_q + ((int64_t)_bp_tid < _bp_r ? (int64_t)_bp_tid : _bp_r);"
    )
    fl.append("    const int64_t _bp_ce = _bp_cs + _bp_q + ((int64_t)_bp_tid < _bp_r ? 1 : 0);")
    for p in list_params:
        fl.append(f"    PyObject *const *restrict _bp_items_{p} = _bp_c->items_{p};")
    for k, ct in sorted(captures.items()):
        fl.append(f"    const {ct} {k} = _bp_c->cap_{k};")
    fl.append("    double _bp_acc0 = 0.0, _bp_acc1 = 0.0, _bp_acc2 = 0.0, _bp_acc3 = 0.0;")
    fl.append(f"    int64_t {ivar} = _bp_cs;")
    fl.append("    const int64_t _bp_npf = (_bp_ce - _bp_cs > 19) ? (_bp_ce - 19) : _bp_cs;")
    fl.append("    int _bp_bad = 0;")
    fl.append(f"    for (; {ivar} < _bp_npf; {ivar} += 4) {{")
    fl.append(
        f"        if (__builtin_expect(((({ivar} - _bp_cs) & 2047) == 0) && "
        "atomic_load_explicit(&_bp_c->abort_flag, memory_order_relaxed), 0)) {"
    )
    fl.append("            _bp_bad = 1;")
    fl.append("            break;")
    fl.append("        }")
    for p in list_params:
        fl.append(f"        __builtin_prefetch(_bp_items_{p}[{ivar} + 16], 0, 0);")
        fl.append(f"        __builtin_prefetch(_bp_items_{p}[{ivar} + 18], 0, 0);")

    guard_terms: list[str] = []
    for p in list_params:
        fl.append(
            f"        PyObject *_bp_o_{p}_0 = _bp_items_{p}[{ivar}], "
            f"*_bp_o_{p}_1 = _bp_items_{p}[{ivar} + 1], "
            f"*_bp_o_{p}_2 = _bp_items_{p}[{ivar} + 2], "
            f"*_bp_o_{p}_3 = _bp_items_{p}[{ivar} + 3];"
        )
        for lane in range(4):
            guard_terms.append(f"PyFloat_CheckExact(_bp_o_{p}_{lane})")
    fl.append(f"        if (__builtin_expect(!({' & '.join(guard_terms)}), 0)) {{")
    fl.append("            _bp_bad = 1;")
    fl.append("            break;")
    fl.append("        }")

    for lane in range(4):
        lane_expr = rhs_tpl
        for p in list_params:
            lane_expr = lane_expr.replace(f"_buf_{p}[{ivar}]", f"PyFloat_AS_DOUBLE(_bp_o_{p}_{lane})")
        if lane > 0:
            lane_expr = re.sub(rf"\b{re.escape(ivar)}\b", f"({ivar} + {lane})", lane_expr)
        fl.append(f"        _bp_acc{lane} += {lane_expr};")
    fl.append("    }")
    fl.append("    double _bp_sum = (_bp_acc0 + _bp_acc1) + (_bp_acc2 + _bp_acc3);")
    fl.append("    if (__builtin_expect(!_bp_bad, 1)) {")
    fl.append(f"        for (; {ivar} < _bp_ce; {ivar}++) {{")
    scalar_guards: list[str] = []
    scalar_expr = rhs_tpl
    for p in list_params:
        fl.append(f"            PyObject *_bp_so_{p} = _bp_items_{p}[{ivar}];")
        scalar_guards.append(f"PyFloat_CheckExact(_bp_so_{p})")
        scalar_expr = scalar_expr.replace(f"_buf_{p}[{ivar}]", f"PyFloat_AS_DOUBLE(_bp_so_{p})")
    fl.append(f"            if (__builtin_expect(!({' & '.join(scalar_guards)}), 0)) {{")
    fl.append("                _bp_bad = 1;")
    fl.append("                break;")
    fl.append("            }")
    fl.append(f"            _bp_sum += {scalar_expr};")
    fl.append("        }")
    fl.append("    }")
    fl.append("    if (__builtin_expect(_bp_bad, 0)) {")
    fl.append("        atomic_store_explicit(&_bp_c->abort_flag, 1, memory_order_relaxed);")
    fl.append("        _bp_c->statuses[_bp_tid] = DEOPT_ELEMENT;")
    fl.append("        _bp_c->partials[_bp_tid] = 0.0;")
    fl.append("        return;")
    fl.append("    }")
    fl.append("    _bp_c->partials[_bp_tid] = _bp_sum;")
    fl.append("    _bp_c->statuses[_bp_tid] = EXEC_OK;")
    fl.append("}")
    fl.append("#endif /* !Py_GIL_DISABLED */")
    emitter.hoisted_file_code.append("\n".join(fl))

    # Emit inline GIL-held parallel dispatch inside _tier3_kernel
    par_done_var = emitter._next_tmp("par_done")
    pctx_var = emitter._next_tmp("pctx")
    pnt_var = emitter._next_tmp("pnt")
    pok_var = emitter._next_tmp("pok")
    psum_var = emitter._next_tmp("psum")
    pt_var = emitter._next_tmp("pt")

    emitter._emit(f"int {par_done_var} = 0;")
    emitter.lines.append("#ifndef Py_GIL_DISABLED")
    emitter._emit(f"if (__builtin_expect({stop_tmp} >= {PAR_PYLIST_THRESHOLD}, 0)) {{")
    emitter.indent += 1
    emitter._emit(f"{ctx_type} {pctx_var};")
    for p in list_params:
        emitter._emit(f"{pctx_var}.items_{p} = {item_ptrs[p]};")
    for k in sorted(captures):
        emitter._emit(f"{pctx_var}.cap_{k} = {k};")
    emitter._emit(f"{pctx_var}.stop = {stop_tmp};")
    emitter._emit(f"atomic_init(&{pctx_var}.abort_flag, 0);")
    emitter._emit(
        f"int {pnt_var} = _pyblitz_pool_run({tramp_fn}, &{pctx_var}, PYBLITZ_MAX_THREADS);"
    )
    emitter._emit(f"if ({pnt_var} > 0) {{")
    emitter.indent += 1
    emitter._emit(f"int {pok_var} = 1;")
    emitter._emit(f"double {psum_var} = 0.0;")
    emitter._emit(f"for (int {pt_var} = 0; {pt_var} < {pnt_var}; {pt_var}++) {{")
    emitter.indent += 1
    emitter._emit(f"if (__builtin_expect({pctx_var}.statuses[{pt_var}] != EXEC_OK, 0)) {{")
    emitter.indent += 1
    emitter._emit(f"{pok_var} = 0;")
    emitter._emit("break;")
    emitter.indent -= 1
    emitter._emit("}")
    emitter._emit(f"{psum_var} += {pctx_var}.partials[{pt_var}];")
    emitter.indent -= 1
    emitter._emit("}")
    emitter._emit(f"if (__builtin_expect({pok_var}, 1)) {{")
    emitter.indent += 1
    emitter._emit("PYBLITZ_STAT_INC(_stat_parallel_hits);")
    emitter._emit(f"{acc} += {psum_var};")
    emitter._emit(f"{par_done_var} = 1;")
    emitter.indent -= 1
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    emitter.lines.append("#endif /* !Py_GIL_DISABLED */")
    return par_done_var


def emit_par_pylist_online_lse_helper() -> str:
    """Return file-scope C helper `_pyblitz_par_online_max_exp_pylist_f64` for parallel GIL-held `log_sum_exp`.

    Must be emitted AFTER `opt_simd_math.EMIT_C_HELPERS` and `opt_parallel.emit_spin_pool_runtime()`
    (e.g. via `emitter.hoisted_file_code` right before `_tier3_kernel`).

    Signature matches `_pyblitz_fast_online_max_exp_pylist_f64`:
        `ExecStatus _pyblitz_par_online_max_exp_pylist_f64(PyObject *list_obj, Py_ssize_t n, double *out_m, double *out_s)`
    """
    return f"""
#ifndef Py_GIL_DISABLED
typedef struct {{
    PyObject *const *items;
    Py_ssize_t n;
    _Atomic int abort_flag;
    _Alignas(64) double partial_m[PYBLITZ_MAX_THREADS];
    double partial_s[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _ParPyListLseCtx;

static void _par_pylist_lse_tramp(void *_bp_vctx, int _bp_tid, int _bp_nt) {{
#if defined(__clang__)
    #pragma clang fp reassociate(on) contract(fast)
#endif
    _ParPyListLseCtx *c = (_ParPyListLseCtx *)_bp_vctx;
    const Py_ssize_t n = c->n;
    const Py_ssize_t q = n / (Py_ssize_t)_bp_nt;
    const Py_ssize_t r = n % (Py_ssize_t)_bp_nt;
    const Py_ssize_t cs = (Py_ssize_t)_bp_tid * q + ((Py_ssize_t)_bp_tid < r ? (Py_ssize_t)_bp_tid : r);
    const Py_ssize_t ce = cs + q + ((Py_ssize_t)_bp_tid < r ? 1 : 0);
    if (__builtin_expect(ce <= cs, 0)) {{
        c->partial_m[_bp_tid] = -INFINITY;
        c->partial_s[_bp_tid] = 0.0;
        c->statuses[_bp_tid] = EXEC_OK;
        return;
    }}
    PyObject *const *restrict items = c->items;
    double blk[64];
    const Py_ssize_t slice_n = ce - cs;
    const Py_ssize_t seed_n = (slice_n < 64) ? slice_n : 64;
    double m = -INFINITY;
    double bmin = INFINITY;
    for (Py_ssize_t k = 0; k < seed_n; k++) {{
        PyObject *it = items[cs + k];
        if (__builtin_expect(!PyFloat_CheckExact(it), 0)) {{
            atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        double v = PyFloat_AS_DOUBLE(it);
        blk[k] = v;
        if (v > m || v != v) m = v;
        if (v < bmin || v != v) bmin = v;
    }}
    if (__builtin_expect(!isfinite(m) || !isfinite(bmin), 0)) {{
        atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
        c->statuses[_bp_tid] = DEOPT_NUMERIC;
        return;
    }}
    double s = ((m - bmin) <= 708.0)
        ? _pyblitz_fast_exp_sum_unchecked_f64(blk, seed_n, -m)
        : _pyblitz_fast_exp_sum_f64(blk, 0, seed_n, -m);

    Py_ssize_t i = cs + seed_n;
    const Py_ssize_t npf = (ce - cs > 19) ? (ce - 19) : cs;
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t vm = vdupq_n_f64(m);
    double m_lo = m - 708.0;
    for (; i < npf; i += 4) {{
        if (__builtin_expect((((i - cs) & 2047) == 0) &&
                atomic_load_explicit(&c->abort_flag, memory_order_relaxed), 0)) {{
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 17], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        __builtin_prefetch(items[i + 19], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1];
        PyObject *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) {{
            atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        float64x2_t a = {{ PyFloat_AS_DOUBLE(o0), PyFloat_AS_DOUBLE(o1) }};
        float64x2_t b = {{ PyFloat_AS_DOUBLE(o2), PyFloat_AS_DOUBLE(o3) }};
        double qmax = vmaxvq_f64(vmaxq_f64(a, b));
        double qmin = vminvq_f64(vminq_f64(a, b));
        if (__builtin_expect((qmax <= m) & (qmin >= m_lo), 1)) {{
            acc0 = vaddq_f64(acc0, _pyblitz_vexp_unchecked_f64x2(vsubq_f64(a, vm)));
            acc1 = vaddq_f64(acc1, _pyblitz_vexp_unchecked_f64x2(vsubq_f64(b, vm)));
        }} else {{
            if (__builtin_expect(!isfinite(qmax) || !isfinite(qmin), 0)) {{
                atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
                c->statuses[_bp_tid] = DEOPT_NUMERIC;
                return;
            }}
            if (qmax > m) {{
                s = (s + vaddvq_f64(vaddq_f64(acc0, acc1))) * _pyblitz_fast_exp(m - qmax);
                acc0 = vdupq_n_f64(0.0);
                acc1 = vdupq_n_f64(0.0);
                m = qmax;
                vm = vdupq_n_f64(m);
                m_lo = m - 708.0;
            }}
            s += _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o0) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o1) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o2) - m)
               + _pyblitz_fast_exp(PyFloat_AS_DOUBLE(o3) - m);
        }}
    }}
    s += vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double m_lo = m - 708.0;
    for (; i < npf; i += 4) {{
        if (__builtin_expect((((i - cs) & 2047) == 0) &&
                atomic_load_explicit(&c->abort_flag, memory_order_relaxed), 0)) {{
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        __builtin_prefetch(items[i + 16], 0, 0);
        __builtin_prefetch(items[i + 18], 0, 0);
        PyObject *o0 = items[i], *o1 = items[i + 1];
        PyObject *o2 = items[i + 2], *o3 = items[i + 3];
        if (__builtin_expect(!(PyFloat_CheckExact(o0) & PyFloat_CheckExact(o1) &
                               PyFloat_CheckExact(o2) & PyFloat_CheckExact(o3)), 0)) {{
            atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        double v0 = PyFloat_AS_DOUBLE(o0), v1 = PyFloat_AS_DOUBLE(o1);
        double v2 = PyFloat_AS_DOUBLE(o2), v3 = PyFloat_AS_DOUBLE(o3);
        if (__builtin_expect((v0 <= m) & (v1 <= m) & (v2 <= m) & (v3 <= m) &
                             (v0 >= m_lo) & (v1 >= m_lo) & (v2 >= m_lo) & (v3 >= m_lo), 1)) {{
            s0 += _pyblitz_fast_exp_unchecked(v0 - m);
            s1 += _pyblitz_fast_exp_unchecked(v1 - m);
            s2 += _pyblitz_fast_exp_unchecked(v2 - m);
            s3 += _pyblitz_fast_exp_unchecked(v3 - m);
        }} else {{
            double qmax = v0;
            if (v1 > qmax || v1 != v1) qmax = v1;
            if (v2 > qmax || v2 != v2) qmax = v2;
            if (v3 > qmax || v3 != v3) qmax = v3;
            if (__builtin_expect(!isfinite(qmax) || !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3), 0)) {{
                atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
                c->statuses[_bp_tid] = DEOPT_NUMERIC;
                return;
            }}
            if (qmax > m) {{
                s = (s + (s0 + s1) + (s2 + s3)) * _pyblitz_fast_exp(m - qmax);
                s0 = s1 = s2 = s3 = 0.0;
                m = qmax;
                m_lo = m - 708.0;
            }}
            s += _pyblitz_fast_exp(v0 - m) + _pyblitz_fast_exp(v1 - m)
               + _pyblitz_fast_exp(v2 - m) + _pyblitz_fast_exp(v3 - m);
        }}
    }}
    s += (s0 + s1) + (s2 + s3);
#endif
    for (; i < ce; i++) {{
        PyObject *it = items[i];
        if (__builtin_expect(!PyFloat_CheckExact(it), 0)) {{
            atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
            c->statuses[_bp_tid] = DEOPT_ELEMENT;
            return;
        }}
        double v = PyFloat_AS_DOUBLE(it);
        if (__builtin_expect(!isfinite(v), 0)) {{
            atomic_store_explicit(&c->abort_flag, 1, memory_order_relaxed);
            c->statuses[_bp_tid] = DEOPT_NUMERIC;
            return;
        }}
        if (v > m) {{
            s = s * _pyblitz_fast_exp(m - v) + 1.0;
            m = v;
        }} else {{
            s += _pyblitz_fast_exp(v - m);
        }}
    }}
    c->partial_m[_bp_tid] = m;
    c->partial_s[_bp_tid] = s;
    c->statuses[_bp_tid] = EXEC_OK;
}}
#endif /* !Py_GIL_DISABLED */

static inline ExecStatus _pyblitz_par_online_max_exp_pylist_f64(
    PyObject *list_obj, Py_ssize_t n, double *out_m, double *out_s
) {{
    if (n <= 0) return DEOPT_LENGTH;
#ifndef Py_GIL_DISABLED
    if (__builtin_expect(n >= {PAR_PYLIST_LSE_THRESHOLD}, 0)) {{
        _ParPyListLseCtx ctx;
        ctx.items = ((PyListObject *)list_obj)->ob_item;
        ctx.n = n;
        atomic_init(&ctx.abort_flag, 0);
        int nt = _pyblitz_pool_run(_par_pylist_lse_tramp, &ctx, PYBLITZ_MAX_THREADS);
        if (nt > 0) {{
            int has_elem_deopt = 0;
            int has_num_deopt = 0;
            for (int t = 0; t < nt; t++) {{
                if (__builtin_expect(ctx.statuses[t] != EXEC_OK, 0)) {{
                    if (ctx.statuses[t] == DEOPT_NUMERIC) has_num_deopt = 1;
                    else has_elem_deopt = 1;
                }}
            }}
            if (__builtin_expect(has_elem_deopt, 0)) {{
                return _pyblitz_fast_online_max_exp_pylist_f64(list_obj, n, out_m, out_s);
            }}
            if (__builtin_expect(has_num_deopt, 0)) {{
                return DEOPT_NUMERIC;
            }}
            double global_m = -INFINITY;
            int found_any = 0;
            for (int t = 0; t < nt; t++) {{
                if (ctx.partial_s[t] == 0.0 && ctx.partial_m[t] == -INFINITY) continue;
                if (!found_any || ctx.partial_m[t] > global_m) {{
                    global_m = ctx.partial_m[t];
                    found_any = 1;
                }}
            }}
            double global_s = 0.0;
            for (int t = 0; t < nt; t++) {{
                if (ctx.partial_s[t] == 0.0 && ctx.partial_m[t] == -INFINITY) continue;
                global_s += ctx.partial_s[t] * _pyblitz_fast_exp(ctx.partial_m[t] - global_m);
            }}
            if (__builtin_expect(!found_any || !isfinite(global_m) || !isfinite(global_s), 0)) {{
                return DEOPT_NUMERIC;
            }}
            PYBLITZ_STAT_INC(_stat_parallel_hits);
            *out_m = global_m;
            *out_s = global_s;
            return EXEC_OK;
        }}
    }}
#endif /* !Py_GIL_DISABLED */
    return _pyblitz_fast_online_max_exp_pylist_f64(list_obj, n, out_m, out_s);
}}
"""


def ensure_par_pylist_online_lse_helper(emitter: Any) -> bool:
    """Idempotently register `_pyblitz_par_online_max_exp_pylist_f64` on `emitter.hoisted_file_code`."""
    if not hasattr(emitter, "hoisted_file_code"):
        return False
    marker = "_pyblitz_par_online_max_exp_pylist_f64("
    if not any(marker in chunk for chunk in emitter.hoisted_file_code):
        emitter.hoisted_file_code.append(emit_par_pylist_online_lse_helper())
    return True
