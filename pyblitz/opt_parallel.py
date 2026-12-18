"""Wait-free spin-then-park worker pool & parallel integer/float kernel emitters.

Provides:
1. Low-latency spin-then-park C11 pthread worker pool (`emit_spin_pool_runtime`):
   - Dynamic core sizing via `sysconf(_SC_NPROCESSORS_ONLN)` capped at `PYBLITZ_MAX_THREADS` (12).
   - Brief adaptive spin (`arm64` `yield` / `x86_64` `__builtin_ia32_pause` / `sched_yield`)
     before Dekker-safe `seq_cst` parking on `pthread_cond_wait` (~1-2us wakeup vs ~25us).
   - Non-blocking `pthread_mutex_trylock(&_par_dispatch_mu)` so concurrent Python threads
     immediately run sequential kernels instead of serializing on a global pool mutex.
   - `_par_spawned` tracking so failed `pthread_create` never deadlocks.
2. Dynamic work-stealing chunked parallel float SIMD reductions (`emit_parallel_float_simd_kernel`):
   - Lowered O(N^2) threshold (128 vs 512) while keeping O(N) threshold at 131072.
   - Atomic chunk queue balances heterogeneous P-core + E-core CPUs and triangular/irregular loops.
3. Multi-loop Tier 3 parallelization (`try_emit_parallel_multi_loop_tier3_kernel`):
   - Parallelizes nested local-list map loops (e.g. `v = []; for i in range(n): ... v.append(s)`)
     and multi-accumulator float additive reductions (e.g. `spectral_norm_AtAv_norm`).
4. Tier 2 exact integer parallel reductions (`try_emit_tier2_parallel_int_kernel`):
   - Strict IEEE-754 + checked `int64_t` overflow (`__builtin_add_overflow`) inside slices and
     during partial combination; propagates `DEOPT_OVERFLOW` cleanly to Tier 1/0 on any overflow.
"""

from __future__ import annotations

import ast
from typing import Any, Callable

from . import opt_simd_math
from .models import TierSpec

PYBLITZ_MAX_THREADS = 12
FLOAT_NESTED_THRESHOLD = 128
FLOAT_FLAT_THRESHOLD = 65536
FLOAT_TRANSCENDENTAL_THRESHOLD = 2048
INT_NESTED_THRESHOLD = 16

_TRANSCENDENTAL_CALLS = frozenset({
    "sin", "math.sin",
    "cos", "math.cos",
    "tan", "math.tan",
    "exp", "math.exp",
    "log", "math.log",
    "log2", "math.log2",
    "log10", "math.log10",
    "sqrt", "math.sqrt",
    "pow", "math.pow",
    "atan", "math.atan",
    "atan2", "math.atan2",
    "asin", "math.asin",
    "acos", "math.acos",
    "sinh", "math.sinh",
    "cosh", "math.cosh",
    "tanh", "math.tanh",
})


def _has_transcendental_call(fn_node: ast.FunctionDef) -> bool:
    """Return True if the function body contains any transcendental/pow math op."""
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and _call_name(node) in _TRANSCENDENTAL_CALLS:
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return True
    return False


def emit_spin_pool_runtime(include_simd_math_trampolines: bool = True) -> str:
    """Emit the C11 wait-free spin-then-park persistent worker pool runtime."""
    simd_math_trampolines = (
        """
#ifdef PYBLITZ_HAS_SIMD_MATH
typedef struct {
    const double *xs;
    Py_ssize_t lo;
    Py_ssize_t hi;
    double bias;
    int unchecked;
    double partials[PYBLITZ_MAX_THREADS];
} _PyBlitzExpSumParCtx;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static void _pyblitz_exp_sum_par_trampoline(void *vctx, int tid, int nt) {
    _PyBlitzExpSumParCtx *c = (_PyBlitzExpSumParCtx *)vctx;
    Py_ssize_t n = c->hi - c->lo;
    Py_ssize_t cs = c->lo + (n * (Py_ssize_t)tid) / (Py_ssize_t)nt;
    Py_ssize_t ce = c->lo + (n * (Py_ssize_t)(tid + 1)) / (Py_ssize_t)nt;
    if (c->unchecked) {
        c->partials[tid] = _pyblitz_fast_exp_sum_unchecked_f64(c->xs + cs, ce - cs, c->bias);
    } else {
        c->partials[tid] = _pyblitz_fast_exp_sum_f64(c->xs, cs, ce, c->bias);
    }
}

typedef struct {
    const double *xs;
    Py_ssize_t n;
    double maxs[PYBLITZ_MAX_THREADS];
    double sums[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
} _PyBlitzOnlineLseParCtx;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static void _pyblitz_online_lse_par_trampoline(void *vctx, int tid, int nt) {
    _PyBlitzOnlineLseParCtx *c = (_PyBlitzOnlineLseParCtx *)vctx;
    Py_ssize_t cs = (c->n * (Py_ssize_t)tid) / (Py_ssize_t)nt;
    Py_ssize_t ce = (c->n * (Py_ssize_t)(tid + 1)) / (Py_ssize_t)nt;
    double m = 0.0, s = 0.0;
    ExecStatus st = _pyblitz_fast_online_max_exp_f64(c->xs + cs, ce - cs, &m, &s);
    c->maxs[tid] = m;
    c->sums[tid] = s;
    c->statuses[tid] = st;
}
#endif
"""
        if include_simd_math_trampolines
        else ""
    )
    return f"""#include <unistd.h>
#include <sched.h>
#include <time.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#if defined(__aarch64__) || defined(__arm64__)
#define PYBLITZ_WORKER_FAST_SPIN  32000
#define PYBLITZ_WORKER_YIELD_SPIN 96
#define PYBLITZ_MAIN_FAST_SPIN    120000
#define PYBLITZ_MAIN_YIELD_SPIN   64
#else
#define PYBLITZ_WORKER_FAST_SPIN  8000
#define PYBLITZ_WORKER_YIELD_SPIN 96
#define PYBLITZ_MAIN_FAST_SPIN    4000
#define PYBLITZ_MAIN_YIELD_SPIN   64
#endif

static inline void _pyblitz_cpu_pause(void) {{
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    sched_yield();
#endif
}}

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

static int _pyblitz_detect_threads(void) {{
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) == 0 && pcores >= 1) {{
        if (pcores > PYBLITZ_MAX_THREADS) pcores = PYBLITZ_MAX_THREADS;
        return pcores;
    }}
#endif
#ifdef _SC_NPROCESSORS_ONLN
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    /* Leave headroom cores on large symmetric hosts so spinning workers never starve OS threads */
    if (n >= 10) {{
        n = n - 2;
    }} else if (n >= 6) {{
        n = n - 1;
    }}
    if (n > PYBLITZ_MAX_THREADS) n = PYBLITZ_MAX_THREADS;
    return (int)n;
#else
    return 4;
#endif
}}

/* Wait-free spin-then-park persistent pthread worker pool */
typedef void (*_pyblitz_work_fn)(void *ctx, int tid, int nt);
static pthread_mutex_t _par_dispatch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t _par_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t _par_start_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t _par_done_cv = PTHREAD_COND_INITIALIZER;

static _Atomic int _par_inited = 0;
static _Atomic int _par_spawned = 0;
static _Alignas(64) _Atomic uint64_t _par_gen = 0;
static _Alignas(64) _Atomic int _par_remaining = 0;
static _Atomic int _par_sleeping = 0;
static _Atomic int _par_main_sleeping = 0;
static _Atomic int _par_active_nt = 1;
static _Alignas(64) _Atomic uint64_t _par_quiet_until_us = 0;
static _pyblitz_work_fn _par_fn = NULL;
static void *_par_ctx = NULL;

static inline uint64_t _pyblitz_now_us(void) {{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}}

static void *_pyblitz_worker_loop(void *arg) {{
    int tid = (int)(intptr_t)arg;
#ifdef __APPLE__
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    uint64_t my_gen = 0;
    for (;;) {{
        /* Phase 1a: short wait-free spin (skip immediately if multi-threaded callers are contending) */
        uint64_t g = atomic_load_explicit(&_par_gen, memory_order_acquire);
        if (g == my_gen && atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed) == 0) {{
            for (int spin = 0; spin < PYBLITZ_WORKER_FAST_SPIN; spin++) {{
                _pyblitz_cpu_pause();
                g = atomic_load_explicit(&_par_gen, memory_order_acquire);
                if (g != my_gen || atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed) != 0) break;
            }}
        }}
        /* Phase 1b: cooperative yield spin (stays warm without starving sibling threads) */
        if (g == my_gen && atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed) == 0) {{
            for (int y = 0; y < PYBLITZ_WORKER_YIELD_SPIN; y++) {{
                sched_yield();
                for (int s = 0; s < 64; s++) {{
                    _pyblitz_cpu_pause();
                    g = atomic_load_explicit(&_par_gen, memory_order_acquire);
                    if (g != my_gen || atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed) != 0) break;
                }}
                if (g != my_gen || atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed) != 0) break;
            }}
        }}
        /* Phase 2: Dekker-safe park on condition variable */
        if (g == my_gen) {{
            pthread_mutex_lock(&_par_mu);
            atomic_fetch_add_explicit(&_par_sleeping, 1, memory_order_seq_cst);
            while ((g = atomic_load_explicit(&_par_gen, memory_order_seq_cst)) == my_gen) {{
                pthread_cond_wait(&_par_start_cv, &_par_mu);
            }}
            atomic_fetch_sub_explicit(&_par_sleeping, 1, memory_order_seq_cst);
            pthread_mutex_unlock(&_par_mu);
        }}
        my_gen = g;
        _pyblitz_work_fn fn = _par_fn;
        void *ctx = _par_ctx;
        int nt = atomic_load_explicit(&_par_active_nt, memory_order_relaxed);

        if (tid < nt && fn) {{
            fn(ctx, tid, nt);
        }}

        int rem = atomic_fetch_sub_explicit(&_par_remaining, 1, memory_order_seq_cst) - 1;
        if (rem == 0) {{
            if (atomic_load_explicit(&_par_main_sleeping, memory_order_seq_cst)) {{
                pthread_mutex_lock(&_par_mu);
                pthread_cond_signal(&_par_done_cv);
                pthread_mutex_unlock(&_par_mu);
            }}
        }}
    }}
    return NULL;
}}

/* Returns effective thread count (>= 1) if executed, or 0 if pool is busy/contended. */
static int _pyblitz_local_pool_run(_pyblitz_work_fn fn, void *ctx, int nt) {{
    if (nt <= 1) {{
        fn(ctx, 0, 1);
        return 1;
    }}
    if (nt > PYBLITZ_MAX_THREADS) nt = PYBLITZ_MAX_THREADS;
    uint64_t quiet_until = atomic_load_explicit(&_par_quiet_until_us, memory_order_relaxed);
    if (__builtin_expect(quiet_until != 0, 0)) {{
        if (_pyblitz_now_us() < quiet_until) {{
            return 0;
        }}
        atomic_store_explicit(&_par_quiet_until_us, 0, memory_order_relaxed);
    }}
    if (pthread_mutex_trylock(&_par_dispatch_mu) != 0) {{
        atomic_store_explicit(&_par_quiet_until_us, _pyblitz_now_us() + 500ULL, memory_order_relaxed);
        return 0;
    }}
    if (!atomic_load_explicit(&_par_inited, memory_order_acquire)) {{
        int target_nt = _pyblitz_detect_threads();
        int spawned = 0;
        for (int i = 1; i < target_nt; i++) {{
            pthread_t th;
            if (pthread_create(&th, NULL, _pyblitz_worker_loop, (void *)(intptr_t)(spawned + 1)) == 0) {{
                pthread_detach(th);
                spawned++;
            }}
        }}
        atomic_store_explicit(&_par_spawned, spawned, memory_order_release);
        atomic_store_explicit(&_par_inited, 1, memory_order_release);
    }}
    int spawned = atomic_load_explicit(&_par_spawned, memory_order_relaxed);
    if (spawned <= 0) {{
        pthread_mutex_unlock(&_par_dispatch_mu);
        fn(ctx, 0, 1);
        return 1;
    }}
    int eff_nt = (spawned + 1 < nt) ? (spawned + 1) : nt;
    _par_fn = fn;
    _par_ctx = ctx;
    atomic_store_explicit(&_par_active_nt, eff_nt, memory_order_relaxed);
    atomic_store_explicit(&_par_remaining, spawned, memory_order_relaxed);
    atomic_fetch_add_explicit(&_par_gen, (uint64_t)1, memory_order_seq_cst);

    if (__builtin_expect(atomic_load_explicit(&_par_sleeping, memory_order_seq_cst) > 0, 0)) {{
        pthread_mutex_lock(&_par_mu);
        pthread_cond_broadcast(&_par_start_cv);
        pthread_mutex_unlock(&_par_mu);
    }}

    /* Calling thread executes slice 0 directly */
    fn(ctx, 0, eff_nt);

    /* Phase 1a: short wait-free spin for fast worker completion */
    if (atomic_load_explicit(&_par_remaining, memory_order_acquire) > 0) {{
        for (int spin = 0; spin < PYBLITZ_MAIN_FAST_SPIN; spin++) {{
            _pyblitz_cpu_pause();
            if (atomic_load_explicit(&_par_remaining, memory_order_acquire) == 0) break;
        }}
    }}
    /* Phase 1b: cooperative yield so any preempted worker gets scheduled immediately */
    if (__builtin_expect(atomic_load_explicit(&_par_remaining, memory_order_acquire) > 0, 0)) {{
        for (int y = 0; y < PYBLITZ_MAIN_YIELD_SPIN; y++) {{
            sched_yield();
            if (atomic_load_explicit(&_par_remaining, memory_order_acquire) == 0) break;
        }}
    }}
    /* Phase 2: Dekker-safe park if a worker is genuinely long-running */
    if (__builtin_expect(atomic_load_explicit(&_par_remaining, memory_order_acquire) > 0, 0)) {{
        pthread_mutex_lock(&_par_mu);
        atomic_store_explicit(&_par_main_sleeping, 1, memory_order_seq_cst);
        while (atomic_load_explicit(&_par_remaining, memory_order_seq_cst) > 0) {{
            pthread_cond_wait(&_par_done_cv, &_par_mu);
        }}
        atomic_store_explicit(&_par_main_sleeping, 0, memory_order_seq_cst);
        pthread_mutex_unlock(&_par_mu);
    }}
    pthread_mutex_unlock(&_par_dispatch_mu);
    return eff_nt;
}}

typedef int (*_pyblitz_pool_run_fn)(_pyblitz_work_fn fn, void *ctx, int nt);
static _Atomic uintptr_t _pyblitz_shared_pool_run_ptr = 0;

static inline int _pyblitz_pool_run(_pyblitz_work_fn fn, void *ctx, int nt) {{
    uintptr_t p_raw = atomic_load_explicit(&_pyblitz_shared_pool_run_ptr, memory_order_acquire);
    if (__builtin_expect(p_raw != 0, 1)) {{
        return ((_pyblitz_pool_run_fn)p_raw)(fn, ctx, nt);
    }}
    return _pyblitz_local_pool_run(fn, ctx, nt);
}}
{simd_math_trampolines}"""


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return f"{node.func.value.id}.{node.func.attr}"
    return None


def _strip_docstrings(stmts: list[ast.stmt]) -> list[ast.stmt]:
    return [
        s
        for s in stmts
        if not (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        )
    ]


def _const_int_expr(expr: ast.expr) -> int | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.USub)
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, int)
        and not isinstance(expr.operand.value, bool)
    ):
        return -int(expr.operand.value)
    return None


def _resolve_scalar_bound_c(
    expr: ast.expr,
    param_types: dict[str, str],
    aliases: dict[str, str],
) -> str | None:
    """Resolve a side-effect-free int64 C expression for an outer range bound."""
    ci = _const_int_expr(expr)
    if ci is not None:
        return f"((int64_t){ci}LL)"
    if isinstance(expr, ast.Name):
        name = expr.id
        if name in aliases:
            return aliases[name]
        if param_types.get(name) == "i64":
            return name
        return None
    if (
        isinstance(expr, ast.Call)
        and _call_name(expr) == "len"
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Name)
    ):
        pname = expr.args[0].id
        pt = param_types.get(pname, "")
        if pt.startswith("list[") or pt in ("bytes", "ascii_str"):
            return f"((int64_t)_len_{pname})"
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        lc = _resolve_scalar_bound_c(expr.left, param_types, aliases)
        rc = _resolve_scalar_bound_c(expr.right, param_types, aliases)
        if lc is not None and rc is not None:
            op_s = "+" if isinstance(expr.op, ast.Add) else "-"
            return f"((__int128)({lc}) {op_s} (__int128)({rc}))"
    return None


def _extract_outer_loop_bounds_c(
    fn_node: ast.FunctionDef,
    param_types: dict[str, str],
) -> tuple[str, str] | None:
    """Return `(start_c, stop_c)` int64 C expressions for the single top-level outer loop."""
    stmts = _strip_docstrings(fn_node.body)
    aliases: dict[str, str] = {}
    outer_for: ast.For | None = None
    for s in stmts:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            tname = s.targets[0].id
            resolved = _resolve_scalar_bound_c(s.value, param_types, aliases)
            if resolved is not None:
                aliases[tname] = resolved
            else:
                aliases.pop(tname, None)
        elif isinstance(s, ast.For):
            outer_for = s
            break
        else:
            break
    if outer_for is None:
        return None

    if isinstance(outer_for.iter, ast.Call) and _call_name(outer_for.iter) == "range":
        rargs = outer_for.iter.args
        if len(rargs) == 1:
            stop_c = _resolve_scalar_bound_c(rargs[0], param_types, aliases)
            if stop_c is not None:
                return "((int64_t)0LL)", stop_c
        elif len(rargs) == 2:
            start_c = _resolve_scalar_bound_c(rargs[0], param_types, aliases)
            stop_c = _resolve_scalar_bound_c(rargs[1], param_types, aliases)
            if start_c is not None and stop_c is not None:
                return start_c, stop_c
        return None

    if isinstance(outer_for.iter, ast.Name):
        pname = outer_for.iter.id
        pt = param_types.get(pname, "")
        if pt.startswith("list[") or pt in ("bytes", "ascii_str"):
            return "((int64_t)0LL)", f"((int64_t)_len_{pname})"

    return None


def emit_parallel_float_simd_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    loop_depth: int,
    kernel_name: str,
    *,
    build_tier3_kernel_signature: Callable[..., tuple[str, bool]],
    parse_dict_keys: Callable[[str], list[str] | None],
    c_scalar_type: Callable[[str], str],
    collect_coindexed_length_guards: Callable[..., tuple[dict[str, str], set[tuple[str, str]]]],
    emitter_cls: type[Any],
) -> str:
    """Emit a SIMD + dynamic work-stealing spin-pool parallel kernel for pure float reductions."""
    params = [a.arg for a in fn_node.args.args]
    k_sig, _ = build_tier3_kernel_signature(fn_node, spec, loop_depth, force_unpacked=True)
    k_sig = k_sig.replace("_tier3_kernel", kernel_name, 1)

    param_decls: list[tuple[str, str]] = []
    len_var_for_threshold: str | None = None
    num_bufs = 0
    for p in params:
        pt = spec.param_types[p]
        dict_keys = parse_dict_keys(pt)
        if dict_keys is not None:
            param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            if len_var_for_threshold is None:
                len_var_for_threshold = f"_len_{p}"
            num_bufs += len(dict_keys)
            for k in dict_keys:
                param_decls.append((f"const double *restrict _soa_{p}_{k}", f"_soa_{p}_{k}"))
        elif pt == "list[f64]":
            param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            if len_var_for_threshold is None:
                len_var_for_threshold = f"_len_{p}"
            num_bufs += 1
            param_decls.append((f"const double *restrict _buf_{p}", f"_buf_{p}"))
        elif pt == "list[i64]":
            param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            if len_var_for_threshold is None:
                len_var_for_threshold = f"_len_{p}"
            num_bufs += 1
            param_decls.append((f"const int64_t *restrict _buf_{p}", f"_buf_{p}"))
        elif pt in ("bytes", "ascii_str"):
            param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            if len_var_for_threshold is None:
                len_var_for_threshold = f"_len_{p}"
            num_bufs += 1
            param_decls.append((f"const uint8_t *restrict _buf_{p}", f"_buf_{p}"))
        else:
            param_decls.append((f"{c_scalar_type(pt)} {p}", p))

    has_transcendental = _has_transcendental_call(fn_node)
    use_static_chunks = (loop_depth < 2)
    if loop_depth >= 2:
        threshold = FLOAT_NESTED_THRESHOLD
        max_chunks = 64
        max_div = 64
    elif has_transcendental:
        threshold = FLOAT_TRANSCENDENTAL_THRESHOLD
        max_chunks = PYBLITZ_MAX_THREADS
        max_div = PYBLITZ_MAX_THREADS
    else:
        threshold = max(16384, FLOAT_FLAT_THRESHOLD // max(1, num_bufs))
        max_chunks = PYBLITZ_MAX_THREADS
        max_div = PYBLITZ_MAX_THREADS

    all_seq_params = [
        p
        for p, t in spec.param_types.items()
        if (t.startswith("list[") and not parse_dict_keys(t)) or t in ("bytes", "ascii_str")
    ]
    len_aliases, coindexed_pairs = collect_coindexed_length_guards(fn_node, all_seq_params)
    hoisted_ge = set(coindexed_pairs)

    slice_emitter = emitter_cls(
        tier=3,
        param_types=spec.param_types,
        return_type="f64",
        helper_names=helper_names,
        checked_overflow=False,
        use_unpacked_buffers=True,
        simd_pragmas=True,
        parallel_slice_mode="chunked",
        hoisted_len_ge=hoisted_ge,
        len_aliases=len_aliases,
    )
    opt_simd_math.emit_tier3_body(slice_emitter, fn_node.body)

    seq_emitter = emitter_cls(
        tier=3,
        param_types=spec.param_types,
        return_type="f64",
        helper_names=helper_names,
        checked_overflow=False,
        use_unpacked_buffers=True,
        simd_pragmas=True,
        parallel_slice_mode=None,
        hoisted_len_ge=hoisted_ge,
        len_aliases=len_aliases,
    )
    opt_simd_math.emit_tier3_body(seq_emitter, fn_node.body)

    slice_params = ", ".join(
        [d for d, _ in param_decls] + ["int _par_tid", "int _par_nt", "double *_out_val"]
    )
    struct_fields = "\n".join(f"    {d.replace('restrict ', '')};" for d, _ in param_decls)
    ctx_init = "\n".join(f"    ctx.{n} = {n};" for _, n in param_decls)
    tramp_args = ", ".join(f"c->{n}" for _, n in param_decls)
    seq_call_args = ", ".join([n for _, n in param_decls] + ["_out_val"])

    bounds_c = _extract_outer_loop_bounds_c(fn_node, spec.param_types)
    if bounds_c is not None:
        start_c, stop_c = bounds_c
        trip_setup = (
            f"    const __int128 _par_st128 = (__int128)({start_c});\n"
            f"    const __int128 _par_sp128 = (__int128)({stop_c});\n"
            f"    if (_par_st128 < (__int128)INT64_MIN || _par_st128 > (__int128)INT64_MAX ||\n"
            f"        _par_sp128 < (__int128)INT64_MIN || _par_sp128 > (__int128)INT64_MAX) {{\n"
            f"        return {kernel_name}_seq({seq_call_args});\n"
            f"    }}\n"
            f"    const __int128 _par_trips = _par_sp128 - _par_st128;\n"
            f"    if (_par_trips < {threshold} || _par_trips > (INT64_MAX / {max_div})) {{\n"
            f"        return {kernel_name}_seq({seq_call_args});\n"
            f"    }}"
        )
        can_dispatch = True
    elif len_var_for_threshold is not None:
        trip_setup = (
            f"    const __int128 _par_trips = (__int128)({len_var_for_threshold});\n"
            f"    if (_par_trips < {threshold} || _par_trips > (INT64_MAX / {max_div})) {{\n"
            f"        return {kernel_name}_seq({seq_call_args});\n"
            f"    }}"
        )
        can_dispatch = True
    else:
        trip_setup = ""
        can_dispatch = False

    if use_static_chunks:
        par_ctx_and_trampoline = f"""typedef struct {{
{struct_fields}
    double partials[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _{kernel_name}_ParCtx;

static void _{kernel_name}_trampoline(void *vctx, int tid, int nt) {{
    _{kernel_name}_ParCtx *c = (_{kernel_name}_ParCtx *)vctx;
    double _p = 0.0;
    c->statuses[tid] = {kernel_name}_slice({tramp_args}, tid, nt, &_p);
    c->partials[tid] = _p;
}}"""
        if has_transcendental:
            req_nt_code = (
                "    int _req_nt = (_par_trips < PYBLITZ_MAX_THREADS) ? (int)_par_trips : PYBLITZ_MAX_THREADS;"
            )
        else:
            min_chunk = max(4096, 16384 // max(1, num_bufs))
            req_nt_code = (
                f"    int _req_nt = (int)(_par_trips / {min_chunk});\n"
                f"    if (_req_nt < 1) _req_nt = 1;\n"
                f"    if (_req_nt > PYBLITZ_MAX_THREADS) _req_nt = PYBLITZ_MAX_THREADS;"
            )
        ctx_queue_init = ""
    else:
        par_ctx_and_trampoline = f"""typedef struct {{
{struct_fields}
    int _n_chunks;
    _Alignas(64) _Atomic int _next_chunk;
    _Atomic int _abort;
    double partials[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _{kernel_name}_ParCtx;

static void _{kernel_name}_trampoline(void *vctx, int tid, int nt) {{
    (void)nt;
    _{kernel_name}_ParCtx *c = (_{kernel_name}_ParCtx *)vctx;
    double _acc = 0.0;
    ExecStatus _st = EXEC_OK;
    int _n_chunks = c->_n_chunks;
    for (;;) {{
        if (__builtin_expect(atomic_load_explicit(&c->_abort, memory_order_relaxed), 0)) break;
        int _cid = atomic_fetch_add_explicit(&c->_next_chunk, 1, memory_order_relaxed);
        if (_cid >= _n_chunks) break;
        double _p = 0.0;
        ExecStatus _cst = {kernel_name}_slice({tramp_args}, _cid, _n_chunks, &_p);
        if (__builtin_expect(_cst != EXEC_OK, 0)) {{
            _st = _cst;
            atomic_store_explicit(&c->_abort, 1, memory_order_relaxed);
            break;
        }}
        _acc += _p;
    }}
    c->partials[tid] = _acc;
    c->statuses[tid] = _st;
}}"""
        req_nt_code = (
            "    int _req_nt = (_par_trips < PYBLITZ_MAX_THREADS) ? (int)_par_trips : PYBLITZ_MAX_THREADS;"
        )
        ctx_queue_init = (
            f"    ctx._n_chunks = (_par_trips < {max_chunks}) ? (int)_par_trips : {max_chunks};\n"
            f"    atomic_store_explicit(&ctx._next_chunk, 0, memory_order_relaxed);\n"
            f"    atomic_store_explicit(&ctx._abort, 0, memory_order_relaxed);\n"
        )

    code = f"""
static ExecStatus {kernel_name}_seq({', '.join([d for d, _ in param_decls] + ['double *_out_val'])}) {{
#ifdef __clang__
    #pragma clang fp reassociate(on) contract(fast)
#endif
{chr(10).join(seq_emitter.render_lines())}
    return EXEC_OK;
}}

static ExecStatus {kernel_name}_slice({slice_params}) {{
#ifdef __clang__
    #pragma clang fp reassociate(on) contract(fast)
#endif
{chr(10).join(slice_emitter.render_lines())}
    return EXEC_OK;
}}

{par_ctx_and_trampoline}

{k_sig} {{
"""
    if can_dispatch:
        code += f"""{trip_setup}
    _{kernel_name}_ParCtx ctx;
{ctx_init}
{ctx_queue_init}{req_nt_code}
    int nt = _pyblitz_pool_run(_{kernel_name}_trampoline, &ctx, _req_nt);
    PYBLITZ_STAT_INC(_stat_parallel_hits);
    if (__builtin_expect(nt == 0, 0)) {{
        return {kernel_name}_seq({seq_call_args});
    }}
    double _acc = 0.0;
    for (int _t = 0; _t < nt; _t++) {{
        if (ctx.statuses[_t] != EXEC_OK) return ctx.statuses[_t];
        _acc += ctx.partials[_t];
    }}
    *_out_val = _acc;
    return EXEC_OK;
}}
"""
    else:
        code += f"""    return {kernel_name}_seq({seq_call_args});
}}
"""
    return code


def try_emit_tier2_parallel_int_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    loop_depth: int,
    parallel_reduction_var: str | None,
    *,
    c_scalar_type: Callable[[str], str],
    emitter_cls: type[Any],
    patch_deopt_frees: Callable[[Any], list[str]],
) -> tuple[str, bool] | None:
    """Emit a strict Tier 2 exact-int64 parallel reduction kernel if eligible.

    Returns `(kernel_code, release_gil)` or `None` if sequential Tier 2 should be used.
    """
    if (
        not parallel_reduction_var
        or spec.return_type != "i64"
        or loop_depth < 2
        or spec.custom_c_body
    ):
        return None

    # Tier 2 container params are un-unpacked PyObject*; only parallelize pure C params
    if any(t.startswith("list[") for t in spec.param_types.values()):
        return None

    bounds_c = _extract_outer_loop_bounds_c(fn_node, spec.param_types)
    if bounds_c is None:
        return None
    start_c, stop_c = bounds_c

    params = [a.arg for a in fn_node.args.args]
    param_decls: list[tuple[str, str]] = []
    for p in params:
        pt = spec.param_types[p]
        if pt in ("bytes", "ascii_str"):
            param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            param_decls.append((f"const uint8_t *restrict _buf_{p}", f"_buf_{p}"))
        else:
            param_decls.append((f"{c_scalar_type(pt)} {p}", p))

    seq_emitter = emitter_cls(
        tier=2,
        param_types=spec.param_types,
        return_type="i64",
        helper_names=helper_names,
        checked_overflow=True,
        use_unpacked_buffers=False,
        parallel_slice_mode=None,
    )
    for stmt in fn_node.body:
        seq_emitter.emit_stmt(stmt)

    slice_emitter = emitter_cls(
        tier=2,
        param_types=spec.param_types,
        return_type="i64",
        helper_names=helper_names,
        checked_overflow=True,
        use_unpacked_buffers=False,
        parallel_slice_mode="chunked",
    )
    for stmt in fn_node.body:
        slice_emitter.emit_stmt(stmt)

    eff_threshold = INT_NESTED_THRESHOLD if loop_depth >= 3 else 48
    max_chunks = 64
    k_params = ", ".join([d for d, _ in param_decls] + ["int64_t *_out_val"])
    slice_params = ", ".join([d for d, _ in param_decls] + ["int _par_tid", "int _par_nt", "int64_t *_out_val"])
    struct_fields = "\n".join(f"    {d.replace('restrict ', '')};" for d, _ in param_decls)
    ctx_init = "\n".join(f"    ctx.{n} = {n};" for _, n in param_decls)
    tramp_args = ", ".join(f"c->{n}" for _, n in param_decls)
    seq_call_args = ", ".join([n for _, n in param_decls] + ["_out_val"])

    code = f"""
static ExecStatus _tier2_kernel_seq({k_params}) {{
{chr(10).join(patch_deopt_frees(seq_emitter))}
    return EXEC_OK;
}}

static ExecStatus _tier2_kernel_slice({slice_params}) {{
{chr(10).join(patch_deopt_frees(slice_emitter))}
    return EXEC_OK;
}}

typedef struct {{
{struct_fields}
    int _n_chunks;
    _Alignas(64) _Atomic int _next_chunk;
    _Atomic int _abort;
    int64_t partials[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} __tier2_kernel_ParCtx;

static void _tier2_trampoline(void *vctx, int tid, int nt) {{
    (void)nt;
    __tier2_kernel_ParCtx *c = (__tier2_kernel_ParCtx *)vctx;
    int64_t _acc = 0;
    ExecStatus _st = EXEC_OK;
    int _n_chunks = c->_n_chunks;
    for (;;) {{
        if (__builtin_expect(atomic_load_explicit(&c->_abort, memory_order_relaxed), 0)) break;
        int _cid = atomic_fetch_add_explicit(&c->_next_chunk, 1, memory_order_relaxed);
        if (_cid >= _n_chunks) break;
        int64_t _p = 0;
        ExecStatus _cst = _tier2_kernel_slice({tramp_args}, _cid, _n_chunks, &_p);
        if (__builtin_expect(_cst != EXEC_OK, 0)) {{
            _st = _cst;
            atomic_store_explicit(&c->_abort, 1, memory_order_relaxed);
            break;
        }}
        if (__builtin_add_overflow(_acc, _p, &_acc)) {{
            _st = DEOPT_OVERFLOW;
            atomic_store_explicit(&c->_abort, 1, memory_order_relaxed);
            break;
        }}
    }}
    c->partials[tid] = _acc;
    c->statuses[tid] = _st;
}}

static ExecStatus _tier2_kernel({k_params}) {{
    const __int128 _par_st128 = (__int128)({start_c});
    const __int128 _par_sp128 = (__int128)({stop_c});
    if (_par_st128 < (__int128)INT64_MIN || _par_st128 > (__int128)INT64_MAX ||
        _par_sp128 < (__int128)INT64_MIN || _par_sp128 > (__int128)INT64_MAX) {{
        return _tier2_kernel_seq({seq_call_args});
    }}
    const __int128 _par_trips = _par_sp128 - _par_st128;
    if (_par_trips < {eff_threshold} || _par_trips > (INT64_MAX / {max_chunks})) {{
        return _tier2_kernel_seq({seq_call_args});
    }}
    __tier2_kernel_ParCtx ctx;
{ctx_init}
    ctx._n_chunks = (_par_trips < {max_chunks}) ? (int)_par_trips : {max_chunks};
    atomic_store_explicit(&ctx._next_chunk, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx._abort, 0, memory_order_relaxed);
    int _req_nt = (_par_trips < PYBLITZ_MAX_THREADS) ? (int)_par_trips : PYBLITZ_MAX_THREADS;
    int nt = _pyblitz_pool_run(_tier2_trampoline, &ctx, _req_nt);
    PYBLITZ_STAT_INC(_stat_parallel_hits);
    if (__builtin_expect(nt == 0, 0)) {{
        return _tier2_kernel_seq({seq_call_args});
    }}
    int64_t _acc = 0;
    for (int _t = 0; _t < nt; _t++) {{
        if (ctx.statuses[_t] != EXEC_OK) return ctx.statuses[_t];
        if (__builtin_add_overflow(_acc, ctx.partials[_t], &_acc)) {{
            return DEOPT_OVERFLOW;
        }}
    }}
    *_out_val = _acc;
    return EXEC_OK;
}}
"""
    return code, True


# ---------------------------------------------------------------------------
# Multi-Loop Tier 3 Parallelization (Map-to-Local-List + Multi-Acc Reduction)
# ---------------------------------------------------------------------------


def _has_inner_loop(stmts: list[ast.stmt]) -> bool:
    for s in stmts:
        for node in ast.walk(s):
            if isinstance(node, (ast.For, ast.While)):
                return True
    return False


def _has_outer_break_or_any_return(stmts: list[ast.stmt], inside_inner_loop: bool = False) -> bool:
    for s in stmts:
        if isinstance(s, ast.Return):
            return True
        if isinstance(s, ast.Break) and not inside_inner_loop:
            return True
        if isinstance(s, (ast.For, ast.While)):
            if _has_outer_break_or_any_return(s.body, inside_inner_loop=True):
                return True
            if _has_outer_break_or_any_return(s.orelse, inside_inner_loop=inside_inner_loop):
                return True
        elif isinstance(s, ast.If):
            if _has_outer_break_or_any_return(s.body, inside_inner_loop=inside_inner_loop):
                return True
            if _has_outer_break_or_any_return(s.orelse, inside_inner_loop=inside_inner_loop):
                return True
        elif isinstance(s, (ast.With, ast.Try)):
            return True
    return False


def _is_range_0_to_stop(for_stmt: ast.For) -> ast.expr | None:
    if for_stmt.orelse or not isinstance(for_stmt.target, ast.Name):
        return None
    if not (isinstance(for_stmt.iter, ast.Call) and _call_name(for_stmt.iter) == "range"):
        return None
    rargs = for_stmt.iter.args
    if len(rargs) == 1:
        return rargs[0]
    if len(rargs) == 2 and _const_int_expr(rargs[0]) == 0:
        return rargs[1]
    return None


def _analyze_parallel_loop_kind(
    for_stmt: ast.For,
    pre_loop_scalars: dict[str, str],
    empty_local_lists: set[str],
    filled_local_lists: set[str],
) -> tuple[str, Any] | None:
    """Classify a top-level nested `for i in range(stop)` loop as:
      - ("map_list", (list_var, append_expr, body_prefix))
      - ("multi_reduce", [acc1, acc2, ...])
      - None if not safely parallelizable
    """
    stop_expr = _is_range_0_to_stop(for_stmt)
    if stop_expr is None:
        return None
    if not _has_inner_loop(for_stmt.body):
        return None
    if _has_outer_break_or_any_return(for_stmt.body):
        return None

    assert isinstance(for_stmt.target, ast.Name)
    ivar = for_stmt.target.id
    if ivar in pre_loop_scalars or ivar in empty_local_lists or ivar in filled_local_lists:
        return None

    # Check Pattern M: last statement is `v.append(expr)` on an empty local list `v`
    last = for_stmt.body[-1]
    if (
        isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call)
        and isinstance(last.value.func, ast.Attribute)
        and last.value.func.attr == "append"
        and isinstance(last.value.func.value, ast.Name)
        and last.value.func.value.id in empty_local_lists
        and len(last.value.args) == 1
        and not last.value.keywords
    ):
        list_var = last.value.func.value.id
        append_expr = last.value.args[0]
        prefix = for_stmt.body[:-1]
        # Ensure `list_var` is never referenced anywhere in prefix or append_expr,
        # and no pre-loop scalar or other local list is mutated!
        for node in [*prefix, append_expr]:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == list_var:
                    return None
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr == "append":
                        return None
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        for tn in ast.walk(t):
                            if isinstance(tn, ast.Name) and (
                                tn.id in pre_loop_scalars or tn.id in filled_local_lists or tn.id in empty_local_lists
                            ):
                                return None
                elif isinstance(sub, ast.AugAssign):
                    if isinstance(sub.target, ast.Name) and sub.target.id in pre_loop_scalars:
                        return None
        return ("map_list", (list_var, append_expr, prefix))

    # Check Pattern R: multi-accumulator float additive reduction on pre-loop f64 scalars
    acc_vars: list[str] = []
    acc_set: set[str] = set()
    for sub in ast.walk(for_stmt):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append":
            return None
        if isinstance(sub, ast.AugAssign):
            if isinstance(sub.target, ast.Name) and sub.target.id in pre_loop_scalars:
                if pre_loop_scalars[sub.target.id] != "f64" or not isinstance(sub.op, ast.Add):
                    return None
                if sub.target.id not in acc_set:
                    acc_set.add(sub.target.id)
                    acc_vars.append(sub.target.id)
        elif isinstance(sub, ast.Assign):
            for t in sub.targets:
                for tn in ast.walk(t):
                    if isinstance(tn, ast.Name) and (
                        tn.id in pre_loop_scalars or tn.id in empty_local_lists or tn.id in filled_local_lists
                    ):
                        return None

    if not acc_vars:
        return None

    # Verify acc_vars are NEVER read anywhere inside for_stmt (including RHS of +=)
    for sub in ast.walk(for_stmt):
        if isinstance(sub, ast.Name) and sub.id in acc_set and isinstance(sub.ctx, ast.Load):
            return None

    return ("multi_reduce", acc_vars)


def try_emit_parallel_multi_loop_tier3_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    loop_depth: int,
    kernel_sig: str,
    *,
    parse_dict_keys: Callable[[str], list[str] | None],
    c_scalar_type: Callable[[str], str],
    collect_coindexed_length_guards: Callable[..., tuple[dict[str, str], set[tuple[str, str]]]],
    emitter_cls: type[Any],
    patch_deopt_frees: Callable[[Any], list[str]],
) -> str | None:
    """Emit a parallel Tier 3 kernel for multi-loop float functions (e.g. spectral_norm_AtAv_norm).

    Supports top-level nested loops that either:
      - Map into a freshly initialized local list `v = []` via final `v.append(expr)`, OR
      - Accumulate into one or more pre-loop `f64` variables via `acc += expr`.
    """
    if spec.return_type != "f64" or loop_depth < 2 or spec.custom_c_body:
        return None

    stmts = _strip_docstrings(fn_node.body)
    if len(stmts) < 2:
        return None

    # Only support functions with clean unpacked parameter types (no list[dict] needed here yet)
    params = [a.arg for a in fn_node.args.args]
    base_param_decls: list[tuple[str, str]] = []
    pre_loop_scalars: dict[str, str] = {}
    for p in params:
        pt = spec.param_types[p]
        if parse_dict_keys(pt) is not None:
            return None
        if pt == "list[f64]":
            base_param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            base_param_decls.append((f"const double *restrict _buf_{p}", f"_buf_{p}"))
        elif pt == "list[i64]":
            base_param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            base_param_decls.append((f"const int64_t *restrict _buf_{p}", f"_buf_{p}"))
        elif pt in ("bytes", "ascii_str"):
            base_param_decls.append((f"Py_ssize_t _len_{p}", f"_len_{p}"))
            base_param_decls.append((f"const uint8_t *restrict _buf_{p}", f"_buf_{p}"))
        elif pt in ("i64", "f64"):
            base_param_decls.append((f"{c_scalar_type(pt)} {p}", p))
            pre_loop_scalars[p] = pt
        else:
            return None

    # First pass: walk top-level statements to classify parallel loops and track types/lists
    empty_lists: set[str] = set()
    filled_lists: dict[str, str | None] = {}  # list_var -> length alias scalar name if any
    scalar_types: dict[str, str] = dict(pre_loop_scalars)
    loop_plans: dict[int, tuple[str, Any, dict[str, str], dict[str, str | None]]] = {}

    for idx, s in enumerate(stmts):
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            tname = s.targets[0].id
            if isinstance(s.value, ast.List) and len(s.value.elts) == 0:
                empty_lists.add(tname)
                continue
            # Infer simple scalar type for pre-loop local
            if isinstance(s.value, ast.Constant):
                if isinstance(s.value.value, float):
                    scalar_types[tname] = "f64"
                elif isinstance(s.value.value, int) and not isinstance(s.value.value, bool):
                    scalar_types[tname] = "i64"
            elif isinstance(s.value, ast.Call) and _call_name(s.value) == "len":
                scalar_types[tname] = "i64"
            else:
                scalar_types[tname] = "f64"
        elif isinstance(s, ast.For):
            res = _analyze_parallel_loop_kind(s, scalar_types, empty_lists, set(filled_lists.keys()))
            if res is not None:
                kind, payload = res
                loop_plans[idx] = (kind, payload, dict(scalar_types), dict(filled_lists))
                if kind == "map_list":
                    list_var = payload[0]
                    empty_lists.discard(list_var)
                    stop_expr = _is_range_0_to_stop(s)
                    len_alias_var = stop_expr.id if isinstance(stop_expr, ast.Name) else None
                    filled_lists[list_var] = len_alias_var
            else:
                # Non-parallel loop could mutate empty_lists; disqualify if it touches them
                for sub in ast.walk(s):
                    if isinstance(sub, ast.Name) and sub.id in empty_lists:
                        empty_lists.discard(sub.id)
                        filled_lists[sub.id] = None

    if not loop_plans:
        return None

    all_seq_params = [
        p
        for p, t in spec.param_types.items()
        if (t.startswith("list[") and not parse_dict_keys(t)) or t in ("bytes", "ascii_str")
    ]
    len_aliases, coindexed_pairs = collect_coindexed_length_guards(fn_node, all_seq_params)
    hoisted_ge = set(coindexed_pairs)

    helper_sections: list[str] = []
    # Main emitter handles all non-parallel statements cleanly
    main_emitter = emitter_cls(
        tier=3,
        param_types=spec.param_types,
        return_type="f64",
        helper_names=helper_names,
        checked_overflow=False,
        use_unpacked_buffers=True,
        simd_pragmas=True,
        hoisted_len_ge=hoisted_ge,
        len_aliases=len_aliases,
    )
    # Track which local lists are stack-backed (`_stack_v[256]`) so we free safely
    stack_lists: set[str] = set()
    for _, (kind, payload, _, _) in loop_plans.items():
        if kind == "map_list":
            stack_lists.add(payload[0])

    # Pre-declare top-level scalar locals used across loops
    for idx, s in enumerate(stmts):
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id in stack_lists
            and isinstance(s.value, ast.List)
            and len(s.value.elts) == 0
        ):
            lv = s.targets[0].id
            main_emitter.local_list_vars[lv] = "f64"
            main_emitter._emit(f"double _stack_{lv}[256];")
            main_emitter._emit(f"double *_outbuf_{lv} = _stack_{lv};")
            main_emitter._emit(f"Py_ssize_t _outlen_{lv} = 0;")
            continue

        if idx not in loop_plans:
            main_emitter.emit_stmt(s)
            continue

        assert isinstance(s, ast.For) and isinstance(s.target, ast.Name)
        ivar = s.target.id
        stop_expr = _is_range_0_to_stop(s)
        assert stop_expr is not None
        stop_c, _ = main_emitter.emit_expr(stop_expr)
        kind, payload, snap_scalars, snap_filled = loop_plans[idx]
        tag = f"_tier3_loop{idx}"

        # Collect active scalar locals (non-param) that exist before this loop
        extra_scalars = [
            (vn, vt)
            for vn, vt in sorted(snap_scalars.items())
            if vn not in spec.param_types
            and (kind != "multi_reduce" or vn not in payload)
        ]

        # Build slice parameter list + slice emitter environment
        slice_decls: list[tuple[str, str]] = list(base_param_decls)
        slice_param_types: dict[str, str] = dict(spec.param_types)
        slice_len_aliases: dict[str, str] = dict(len_aliases)

        for flv, fl_alias in sorted(snap_filled.items()):
            slice_decls.append((f"Py_ssize_t _len_{flv}", f"_outlen_{flv}"))
            slice_decls.append((f"const double *restrict _buf_{flv}", f"_outbuf_{flv}"))
            slice_param_types[flv] = "list[f64]"
            if fl_alias is not None:
                slice_len_aliases[fl_alias] = flv

        for vn, vt in extra_scalars:
            slice_decls.append((f"{c_scalar_type(vt)} {vn}", vn))
            slice_param_types[vn] = vt

        if kind == "map_list":
            list_var, append_expr, body_prefix = payload
            slice_decls.append((f"double *restrict _outbuf_{list_var}", f"_outbuf_{list_var}"))

            sl_em = emitter_cls(
                tier=3,
                param_types=slice_param_types,
                return_type="f64",
                helper_names=helper_names,
                checked_overflow=False,
                use_unpacked_buffers=True,
                simd_pragmas=True,
                hoisted_len_ge=hoisted_ge,
                len_aliases=slice_len_aliases,
            )
            sl_em.var_types[ivar] = "i64"
            sl_em.nonneg_loop_vars.add(ivar)
            if isinstance(stop_expr, ast.Name) and stop_expr.id in slice_len_aliases:
                sl_em.var_bound_list[ivar] = slice_len_aliases[stop_expr.id]
            sl_em._emit(f"for (int64_t {ivar} = _cs; {ivar} < _ce; {ivar}++) {{")
            sl_em.indent += 1
            for bstmt in body_prefix:
                sl_em.emit_stmt(bstmt)
            val_c, _ = sl_em.emit_expr(append_expr)
            sl_em._emit(f"_outbuf_{list_var}[{ivar}] = (double)({val_c});")
            sl_em.indent -= 1
            sl_em._emit("}")

            sl_sig_params = ", ".join([d for d, _ in slice_decls] + ["int64_t _cs", "int64_t _ce"])
            ctx_fields = "\n".join(f"    {d.replace('restrict ', '')};" for d, _ in slice_decls)
            tramp_args = ", ".join(f"c->{d.split()[-1].lstrip('*')}" for d, _ in slice_decls)
            ctx_init = "\n".join(
                f"    _ctx_{tag}.{d.split()[-1].lstrip('*')} = {expr_n};"
                for d, expr_n in slice_decls
            )
            seq_args = ", ".join([expr_n for _, expr_n in slice_decls] + ["0", f"_stop_{tag}"])

            helper_sections.append(f"""
static ExecStatus {tag}_slice({sl_sig_params}) {{
#ifdef __clang__
    #pragma clang fp reassociate(on) contract(fast)
#endif
{chr(10).join(sl_em.render_lines())}
    return EXEC_OK;
}}

typedef struct {{
{ctx_fields}
    int64_t _stop;
    int _n_chunks;
    _Alignas(64) _Atomic int _next_chunk;
    _Atomic int _abort;
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _{tag}_ParCtx;

static void _{tag}_trampoline(void *vctx, int tid, int nt) {{
    (void)nt;
    _{tag}_ParCtx *c = (_{tag}_ParCtx *)vctx;
    ExecStatus _st = EXEC_OK;
    int _n_chunks = c->_n_chunks;
    int64_t _stop = c->_stop;
    for (;;) {{
        if (__builtin_expect(atomic_load_explicit(&c->_abort, memory_order_relaxed), 0)) break;
        int _cid = atomic_fetch_add_explicit(&c->_next_chunk, 1, memory_order_relaxed);
        if (_cid >= _n_chunks) break;
        int64_t _cs = (_stop * (int64_t)_cid) / (int64_t)_n_chunks;
        int64_t _ce = (_stop * (int64_t)(_cid + 1)) / (int64_t)_n_chunks;
        ExecStatus _cst = {tag}_slice({tramp_args}, _cs, _ce);
        if (__builtin_expect(_cst != EXEC_OK, 0)) {{
            _st = _cst;
            atomic_store_explicit(&c->_abort, 1, memory_order_relaxed);
            break;
        }}
    }}
    c->statuses[tid] = _st;
}}
""")
            main_emitter._emit(f"const int64_t _stop_{tag} = (int64_t)({stop_c});")
            main_emitter._emit(f"if (_stop_{tag} > 0) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"if (_stop_{tag} > 256) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"_outbuf_{list_var} = (double *)malloc((size_t)_stop_{tag} * sizeof(double));")
            main_emitter._emit(f"if (!_outbuf_{list_var}) return DEOPT_TYPE;")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter._emit(f"_outlen_{list_var} = (Py_ssize_t)_stop_{tag};")
            main_emitter._emit(f"if (_stop_{tag} >= {FLOAT_NESTED_THRESHOLD} && _stop_{tag} <= (INT64_MAX / 64)) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"_{tag}_ParCtx _ctx_{tag};")
            for ln in ctx_init.splitlines():
                main_emitter._emit(ln.strip())
            main_emitter._emit(f"_ctx_{tag}._stop = _stop_{tag};")
            main_emitter._emit(f"_ctx_{tag}._n_chunks = (_stop_{tag} < 64) ? (int)_stop_{tag} : 64;")
            main_emitter._emit(f"atomic_store_explicit(&_ctx_{tag}._next_chunk, 0, memory_order_relaxed);")
            main_emitter._emit(f"atomic_store_explicit(&_ctx_{tag}._abort, 0, memory_order_relaxed);")
            main_emitter._emit(f"int _req_{tag} = (_stop_{tag} < PYBLITZ_MAX_THREADS) ? (int)_stop_{tag} : PYBLITZ_MAX_THREADS;")
            main_emitter._emit(f"int _nt_{tag} = _pyblitz_pool_run(_{tag}_trampoline, &_ctx_{tag}, _req_{tag});")
            main_emitter._emit("PYBLITZ_STAT_INC(_stat_parallel_hits);")
            main_emitter._emit(f"if (__builtin_expect(_nt_{tag} == 0, 0)) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"ExecStatus _ls_{tag} = {tag}_slice({seq_args});")
            main_emitter._emit(f"if (_ls_{tag} != EXEC_OK) return _ls_{tag};")
            main_emitter.indent -= 1
            main_emitter._emit("} else {")
            main_emitter.indent += 1
            main_emitter._emit(f"for (int _t = 0; _t < _nt_{tag}; _t++) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"if (_ctx_{tag}.statuses[_t] != EXEC_OK) return _ctx_{tag}.statuses[_t];")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("} else {")
            main_emitter.indent += 1
            main_emitter._emit(f"ExecStatus _ls_{tag} = {tag}_slice({seq_args});")
            main_emitter._emit(f"if (_ls_{tag} != EXEC_OK) return _ls_{tag};")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("}")

        elif kind == "multi_reduce":
            acc_vars: list[str] = payload
            sl_em = emitter_cls(
                tier=3,
                param_types=slice_param_types,
                return_type="f64",
                helper_names=helper_names,
                checked_overflow=False,
                use_unpacked_buffers=True,
                simd_pragmas=True,
                hoisted_len_ge=hoisted_ge,
                len_aliases=slice_len_aliases,
            )
            for av in acc_vars:
                sl_em.var_types[av] = "f64"
                sl_em.hoisted_scalars[av] = "double"
            sl_em.var_types[ivar] = "i64"
            sl_em.nonneg_loop_vars.add(ivar)
            if isinstance(stop_expr, ast.Name) and stop_expr.id in slice_len_aliases:
                sl_em.var_bound_list[ivar] = slice_len_aliases[stop_expr.id]
            sl_em._emit(f"for (int64_t {ivar} = _cs; {ivar} < _ce; {ivar}++) {{")
            sl_em.indent += 1
            for bstmt in s.body:
                sl_em.emit_stmt(bstmt)
            sl_em.indent -= 1
            sl_em._emit("}")
            for av in acc_vars:
                sl_em._emit(f"*_out_{av} = {av};")

            out_decls = [f"double *_out_{av}" for av in acc_vars]
            sl_sig_params = ", ".join([d for d, _ in slice_decls] + ["int64_t _cs", "int64_t _ce"] + out_decls)
            ctx_fields = "\n".join(f"    {d.replace('restrict ', '')};" for d, _ in slice_decls)
            partials_fields = "\n".join(f"    double partials_{av}[PYBLITZ_MAX_THREADS];" for av in acc_vars)
            tramp_args = ", ".join(f"c->{d.split()[-1].lstrip('*')}" for d, _ in slice_decls)
            ctx_init = "\n".join(
                f"    _ctx_{tag}.{d.split()[-1].lstrip('*')} = {expr_n};"
                for d, expr_n in slice_decls
            )

            tramp_init_accs = "\n".join(f"    double _a_{av} = 0.0;" for av in acc_vars)
            tramp_p_decls = " ".join(f"double _p_{av} = 0.0;" for av in acc_vars)
            tramp_p_ptrs = ", ".join(f"&_p_{av}" for av in acc_vars)
            tramp_p_adds = "\n".join(f"        _a_{av} += _p_{av};" for av in acc_vars)
            tramp_store_accs = "\n".join(f"    c->partials_{av}[tid] = _a_{av};" for av in acc_vars)

            helper_sections.append(f"""
static ExecStatus {tag}_slice({sl_sig_params}) {{
#ifdef __clang__
    #pragma clang fp reassociate(on) contract(fast)
#endif
{chr(10).join(sl_em.render_lines())}
    return EXEC_OK;
}}

typedef struct {{
{ctx_fields}
    int64_t _stop;
    int _n_chunks;
    _Alignas(64) _Atomic int _next_chunk;
    _Atomic int _abort;
{partials_fields}
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _{tag}_ParCtx;

static void _{tag}_trampoline(void *vctx, int tid, int nt) {{
    (void)nt;
    _{tag}_ParCtx *c = (_{tag}_ParCtx *)vctx;
{tramp_init_accs}
    ExecStatus _st = EXEC_OK;
    int _n_chunks = c->_n_chunks;
    int64_t _stop = c->_stop;
    for (;;) {{
        if (__builtin_expect(atomic_load_explicit(&c->_abort, memory_order_relaxed), 0)) break;
        int _cid = atomic_fetch_add_explicit(&c->_next_chunk, 1, memory_order_relaxed);
        if (_cid >= _n_chunks) break;
        int64_t _cs = (_stop * (int64_t)_cid) / (int64_t)_n_chunks;
        int64_t _ce = (_stop * (int64_t)(_cid + 1)) / (int64_t)_n_chunks;
        {tramp_p_decls}
        ExecStatus _cst = {tag}_slice({tramp_args}, _cs, _ce, {tramp_p_ptrs});
        if (__builtin_expect(_cst != EXEC_OK, 0)) {{
            _st = _cst;
            atomic_store_explicit(&c->_abort, 1, memory_order_relaxed);
            break;
        }}
{tramp_p_adds}
    }}
{tramp_store_accs}
    c->statuses[tid] = _st;
}}
""")
            seq_p_decls = " ".join(f"double _s_{tag}_{av} = 0.0;" for av in acc_vars)
            seq_p_ptrs = ", ".join(f"&_s_{tag}_{av}" for av in acc_vars)
            seq_call_args = ", ".join([expr_n for _, expr_n in slice_decls] + ["0", f"_stop_{tag}", seq_p_ptrs])

            main_emitter._emit(f"const int64_t _stop_{tag} = (int64_t)({stop_c});")
            main_emitter._emit(f"if (_stop_{tag} > 0) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"if (_stop_{tag} >= {FLOAT_NESTED_THRESHOLD} && _stop_{tag} <= (INT64_MAX / 64)) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"_{tag}_ParCtx _ctx_{tag};")
            for ln in ctx_init.splitlines():
                main_emitter._emit(ln.strip())
            main_emitter._emit(f"_ctx_{tag}._stop = _stop_{tag};")
            main_emitter._emit(f"_ctx_{tag}._n_chunks = (_stop_{tag} < 64) ? (int)_stop_{tag} : 64;")
            main_emitter._emit(f"atomic_store_explicit(&_ctx_{tag}._next_chunk, 0, memory_order_relaxed);")
            main_emitter._emit(f"atomic_store_explicit(&_ctx_{tag}._abort, 0, memory_order_relaxed);")
            main_emitter._emit(f"int _req_{tag} = (_stop_{tag} < PYBLITZ_MAX_THREADS) ? (int)_stop_{tag} : PYBLITZ_MAX_THREADS;")
            main_emitter._emit(f"int _nt_{tag} = _pyblitz_pool_run(_{tag}_trampoline, &_ctx_{tag}, _req_{tag});")
            main_emitter._emit("PYBLITZ_STAT_INC(_stat_parallel_hits);")
            main_emitter._emit(f"if (__builtin_expect(_nt_{tag} == 0, 0)) {{")
            main_emitter.indent += 1
            main_emitter._emit(seq_p_decls)
            main_emitter._emit(f"ExecStatus _ls_{tag} = {tag}_slice({seq_call_args});")
            main_emitter._emit(f"if (_ls_{tag} != EXEC_OK) return _ls_{tag};")
            for av in acc_vars:
                main_emitter._emit(f"{av} += _s_{tag}_{av};")
            main_emitter.indent -= 1
            main_emitter._emit("} else {")
            main_emitter.indent += 1
            main_emitter._emit(f"for (int _t = 0; _t < _nt_{tag}; _t++) {{")
            main_emitter.indent += 1
            main_emitter._emit(f"if (_ctx_{tag}.statuses[_t] != EXEC_OK) return _ctx_{tag}.statuses[_t];")
            for av in acc_vars:
                main_emitter._emit(f"{av} += _ctx_{tag}.partials_{av}[_t];")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("} else {")
            main_emitter.indent += 1
            main_emitter._emit(seq_p_decls)
            main_emitter._emit(f"ExecStatus _ls_{tag} = {tag}_slice({seq_call_args});")
            main_emitter._emit(f"if (_ls_{tag} != EXEC_OK) return _ls_{tag};")
            for av in acc_vars:
                main_emitter._emit(f"{av} += _s_{tag}_{av};")
            main_emitter.indent -= 1
            main_emitter._emit("}")
            main_emitter.indent -= 1
            main_emitter._emit("}")

    # Patch frees so stack-backed buffers `_outbuf_v` only call `free()` when heap-allocated!
    raw_lines = patch_deopt_frees(main_emitter)
    safe_lines: list[str] = []
    declared_stack: set[str] = set()
    for ln in raw_lines:
        for lv in stack_lists:
            if f"*_outbuf_{lv} =" in ln:
                declared_stack.add(lv)
        patched = ln
        for lv in sorted(declared_stack):
            patched = patched.replace(
                f"free(_outbuf_{lv});",
                f"if (_outbuf_{lv} != _stack_{lv}) free(_outbuf_{lv});",
            )
        if ("return _ls_" in patched or "return _ctx_" in patched) and declared_stack:
            frees = " ".join(
                f"if (_outbuf_{lv} != _stack_{lv}) free(_outbuf_{lv});"
                for lv in sorted(declared_stack)
            )
            idx_ret = patched.find("return ")
            patched = patched[:idx_ret] + "{ " + frees + " " + patched[idx_ret:] + " }"
        safe_lines.append(patched)

    kernel_code = (
        "\n".join(helper_sections)
        + f"\n{kernel_sig} {{\n#ifdef __clang__\n    #pragma clang fp reassociate(on) contract(fast)\n#endif\n"
        + "\n".join(safe_lines)
        + "\n    return EXEC_OK;\n}\n"
    )
    return kernel_code
