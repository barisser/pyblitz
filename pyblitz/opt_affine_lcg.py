"""Compiler optimizations: affine bounds hoisting, 8-lane skip-ahead LCG vectorization,
and pre-sized output list buffers.

All three optimizations preserve pyblitz's non-negotiable soundness invariants:
  1. Part A — Entry-Hoisted Affine Bounds Proofs (Tier 3 only):
     Proves `0 <= affine_index < _len_container` in `__int128` once before a unit-step
     `range` loop (including invariant nested loops like `conv1d`), falling back to the
     exact per-element checked loop whenever the proof fails (preserving OOB `IndexError`
     and Python negative-index semantics).
  2. Part B — Exact 8-Lane Skip-Ahead LCG Vectorization (Tier 2 bit-exact IEEE-754):
     Composes power-of-2 LCG maps `L(x) = (A*x + B) mod M` at compile time into 8
     independent parallel lanes (`L_step^8`), emitting portable C11 auto-vectorizable
     code with strict IEEE-754 non-contracted float arithmetic + exact scalar tail loop,
     matching CPython bit-for-bit on every seed, step count, and post-loop state.
  3. Part C — Pre-Sized Output Buffer Allocation (Tiers 2 & 3):
     Pre-reserves `_outbuf_<var>` capacity once before unit-step `range` loops containing
     `.append(...)`, eliminating repeated `realloc` growth and per-iteration capacity
     branches (plus 4-way guard-coalesced boxed `out.append(expr)` streaming in Tier 3).
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Callable


# ============================================================================
# Part A: Entry-Hoisted Affine Bounds Proofs (`conv1d` & 1D/2D stencils)
# ============================================================================

_MAX_AFFINE_CONST = 1 << 30
_CONTAINER_TYPES = frozenset({"list[f64]", "list[i64]", "bytes", "ascii_str"})


def parse_affine_expr(node: ast.expr) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    """Parse an integer affine expression `c0 + sum(s_k * var_k)` using `+`/`-`.

    Returns `(const_offset, sorted_var_coeffs)` if valid, else `None`.
    Only accepts unit coefficients (`+1` / `-1`), at most 2 variable terms,
    and `abs(const_offset) <= 2^30` so C `int64_t` intermediate overflow is
    strictly provable.
    """

    def _rec(n: ast.expr) -> tuple[int, dict[str, int]] | None:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, int) and not isinstance(n.value, bool):
                return int(n.value), {}
            return None
        if isinstance(n, ast.Name):
            return 0, {n.id: 1}
        if isinstance(n, ast.UnaryOp):
            inner = _rec(n.operand)
            if inner is None:
                return None
            c, coeffs = inner
            if isinstance(n.op, ast.UAdd):
                return c, coeffs
            if isinstance(n.op, ast.USub):
                return -c, {k: -v for k, v in coeffs.items()}
            return None
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            left = _rec(n.left)
            right = _rec(n.right)
            if left is None or right is None:
                return None
            lc, lcoeffs = left
            rc, rcoeffs = right
            sign = 1 if isinstance(n.op, ast.Add) else -1
            out_c = lc + sign * rc
            out_coeffs = dict(lcoeffs)
            for k, v in rcoeffs.items():
                nv = out_coeffs.get(k, 0) + sign * v
                if nv == 0:
                    out_coeffs.pop(k, None)
                else:
                    out_coeffs[k] = nv
            return out_c, out_coeffs
        return None

    res = _rec(node)
    if res is None:
        return None
    const_val, coeffs = res
    if abs(const_val) > _MAX_AFFINE_CONST:
        return None
    if not coeffs or len(coeffs) > 2:
        return None
    if any(abs(v) != 1 for v in coeffs.values()):
        return None
    return const_val, tuple(sorted(coeffs.items()))


def affine_slice_key(node: ast.expr) -> str | None:
    """Return a canonical string key for an affine subscript slice, or `None`."""
    parsed = parse_affine_expr(node)
    if parsed is None:
        return None
    const_val, terms = parsed
    parts = [f"{'+' if coeff > 0 else '-'}{name}" for name, coeff in terms]
    if const_val != 0:
        parts.append(f"{const_val:+d}")
    return "".join(parts)


def _collect_written_names(stmts: list[ast.stmt]) -> tuple[set[str], dict[str, int]]:
    """Return `(non_for_target_writes, for_target_counts)` across `stmts`."""
    non_for_writes: set[str] = set()
    for_target_counts: dict[str, int] = {}

    def _walk(nodes: list[ast.stmt]) -> None:
        for s in nodes:
            if isinstance(s, ast.Assign):
                for tgt in s.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name):
                            non_for_writes.add(sub.id)
            elif isinstance(s, ast.AugAssign):
                if isinstance(s.target, ast.Name):
                    non_for_writes.add(s.target.id)
            elif isinstance(s, ast.If):
                _walk(s.body)
                _walk(s.orelse)
            elif isinstance(s, ast.While):
                _walk(s.body)
                _walk(s.orelse)
            elif isinstance(s, ast.For):
                for sub in ast.walk(s.target):
                    if isinstance(sub, ast.Name):
                        for_target_counts[sub.id] = for_target_counts.get(sub.id, 0) + 1
                _walk(s.body)
                _walk(s.orelse)

    _walk(stmts)
    return non_for_writes, for_target_counts


def _pure_invariant_i64_c_expr(
    node: ast.expr,
    emitter: Any,
    forbidden_vars: set[str],
) -> str | None:
    """Return a side-effect-free C `int64_t` expression for a simple invariant range bound."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        if -(1 << 62) <= node.value <= (1 << 62):
            return f"((int64_t){node.value}LL)"
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
            v = int(node.operand.value) if isinstance(node.op, ast.UAdd) else -int(node.operand.value)
            if -(1 << 62) <= v <= (1 << 62):
                return f"((int64_t){v}LL)"
        return None
    if isinstance(node, ast.Name):
        if node.id in forbidden_vars:
            return None
        if emitter.var_types.get(node.id) == "i64":
            return node.id
        return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
    ):
        pname = node.args[0].id
        if emitter.param_types.get(pname) in _CONTAINER_TYPES:
            return f"((int64_t)_len_{pname})"
    return None


def _is_trivial_inner_self_bound(
    container: str,
    terms: tuple[tuple[str, int], ...],
    const_val: int,
    inner_len_bounds: dict[str, str],
    emitter: Any,
) -> bool:
    """True if `container[j]` is already bounded by `for j in range(0, len(container))`."""
    if const_val != 0 or len(terms) != 1:
        return False
    vname, coeff = terms[0]
    if coeff != 1:
        return False
    bound_p = inner_len_bounds.get(vname)
    if bound_p is None:
        return False
    return bound_p == container or (container, bound_p) in emitter.hoisted_len_ge


def try_emit_affine_hoisted_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    start_c: str,
    stop_tmp: str,
    emit_loop_header: Callable[[str], None],
) -> bool:
    """Try to hoist affine subscript bounds checks before a Tier 3 unit-step `range` loop.

    Checks `0 <= min_idx` and `max_idx < _len_p` in `__int128` ONCE before entering
    the loop (including invariant nested unit-step `range` loops such as `conv1d`).
    If the proof succeeds at runtime, enters the branchless fast loop with proven
    subscripts added to `emitter.proven_affine_subscripts`; otherwise falls back to
    the exact checked loop (preserving OOB `IndexError` and negative-index semantics).
    """
    if emitter.tier != 3 or getattr(emitter, "_in_affine_fallback", False):
        return False

    non_for_writes, for_target_counts = _collect_written_names(stmt.body)
    forbidden_for_invariant = non_for_writes | set(for_target_counts.keys()) | {ivar}

    # Discover invariant nested unit-step `range` loops whose loop var is unique & unshadowed
    inner_loop_bounds: dict[str, tuple[str, str]] = {}  # jvar -> (start_c_expr, stop_c_expr)
    inner_len_bounds: dict[str, str] = {}  # jvar -> container param p when range(len(p))
    container_params = {p for p, t in emitter.param_types.items() if t in _CONTAINER_TYPES}

    def _resolve_len_param(expr: ast.expr) -> str | None:
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "len"
            and len(expr.args) == 1
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id in container_params
        ):
            return expr.args[0].id
        if isinstance(expr, ast.Name) and expr.id in emitter.len_aliases:
            return emitter.len_aliases[expr.id]
        return None

    def _scan_subscripts(
        stmts: list[ast.stmt],
        active_inner: dict[str, tuple[str, str]],
        candidates: dict[tuple[str, str], tuple[int, tuple[tuple[str, int], ...], tuple[str, ...]]],
    ) -> None:
        for s in stmts:
            if isinstance(s, ast.For):
                if (
                    isinstance(s.target, ast.Name)
                    and isinstance(s.iter, ast.Call)
                    and emitter._call_name(s.iter) == "range"
                    and len(s.iter.args) in (1, 2)
                ):
                    jvar = s.target.id
                    rargs = s.iter.args
                    if (
                        jvar != ivar
                        and jvar not in non_for_writes
                        and for_target_counts.get(jvar, 0) == 1
                        and jvar not in emitter.var_range_bounds
                        and jvar not in active_inner
                    ):
                        if len(rargs) == 1:
                            jst = "((int64_t)0LL)"
                            jsp = _pure_invariant_i64_c_expr(rargs[0], emitter, forbidden_for_invariant)
                            stop_ast = rargs[0]
                            st_is_zero = True
                        else:
                            jst = _pure_invariant_i64_c_expr(rargs[0], emitter, forbidden_for_invariant)
                            jsp = _pure_invariant_i64_c_expr(rargs[1], emitter, forbidden_for_invariant)
                            stop_ast = rargs[1]
                            st_is_zero = emitter._const_int_value(rargs[0]) == 0
                        if jst is not None and jsp is not None:
                            inner_loop_bounds[jvar] = (jst, jsp)
                            if st_is_zero:
                                bp = _resolve_len_param(stop_ast)
                                if bp is not None:
                                    inner_len_bounds[jvar] = bp
                            next_inner = dict(active_inner)
                            next_inner[jvar] = (jst, jsp)
                            _scan_subscripts(s.body, next_inner, candidates)
                            _scan_subscripts(s.orelse, active_inner, candidates)
                            continue
                # Non-hoistable inner loop: skip its body (the inner loop itself will hoist later)
                continue
            if isinstance(s, ast.While):
                continue
            if isinstance(s, ast.If):
                # Inspect condition expression + both branches
                _scan_expr_subscripts(s.test, active_inner, candidates)
                _scan_subscripts(s.body, active_inner, candidates)
                _scan_subscripts(s.orelse, active_inner, candidates)
                continue
            _scan_expr_subscripts(s, active_inner, candidates)

    def _scan_expr_subscripts(
        node: ast.AST,
        active_inner: dict[str, tuple[str, str]],
        candidates: dict[tuple[str, str], tuple[int, tuple[tuple[str, int], ...], tuple[str, ...]]],
    ) -> None:
        for sub in ast.walk(node):
            if not (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name)):
                continue
            cname = sub.value.id
            if cname in emitter.local_list_vars or cname in emitter.iter_dict_map:
                continue
            if emitter.var_types.get(cname) not in _CONTAINER_TYPES:
                continue
            if emitter._is_proven_in_bounds(cname, sub.slice):
                continue
            parsed = parse_affine_expr(sub.slice)
            if parsed is None:
                continue
            const_val, terms = parsed
            if _is_trivial_inner_self_bound(cname, terms, const_val, inner_len_bounds, emitter):
                continue
            # Check that every referenced variable is either `ivar`, an active invariant inner loop var,
            # or an in-scope loop-invariant `i64` scalar (which includes enclosing outer loop vars!).
            used_inner: list[str] = []
            ok = True
            for vname, _coeff in terms:
                if vname == ivar:
                    continue
                if vname in active_inner:
                    used_inner.append(vname)
                    continue
                if (
                    vname not in forbidden_for_invariant
                    and emitter.var_types.get(vname) == "i64"
                ):
                    continue
                ok = False
                break
            if not ok:
                continue
            akey = affine_slice_key(sub.slice)
            if akey is None:
                continue
            pair = (cname, akey)
            if pair in emitter.proven_affine_subscripts:
                continue
            candidates[pair] = (const_val, terms, tuple(sorted(set(used_inner))))

    candidates: dict[tuple[str, str], tuple[int, tuple[tuple[str, int], ...], tuple[str, ...]]] = {}
    _scan_subscripts(stmt.body, {}, candidates)
    if not candidates:
        return False

    st_tmp = emitter._next_tmp("ast")
    emitter._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
    emitter._emit(f"if ({stop_tmp} > {st_tmp}) {{")
    emitter.indent += 1
    emitter._emit("#if defined(__SIZEOF_INT128__) && !defined(FAST_NO_INT128)")

    # Materialize inner loop bounds into local `const int64_t` temps once before the outer loop
    inner_tmps: dict[str, tuple[str, str]] = {}
    needed_inners: set[str] = set()
    for _c, _terms, u_inners in candidates.values():
        needed_inners.update(u_inners)
    for jvar in sorted(needed_inners):
        jst_c, jsp_c = inner_loop_bounds[jvar]
        jst_t = emitter._next_tmp(f"ist_{jvar}")
        jsp_t = emitter._next_tmp(f"isp_{jvar}")
        emitter._emit(f"const int64_t {jst_t} = (int64_t)({jst_c});")
        emitter._emit(f"const int64_t {jsp_t} = (int64_t)({jsp_c});")
        inner_tmps[jvar] = (jst_t, jsp_t)

    def _var_lo_hi_i128(vname: str) -> tuple[str, str]:
        if vname == ivar:
            return f"((__int128){st_tmp})", f"((__int128){stop_tmp} - 1)"
        if vname in inner_tmps:
            jt_st, jt_sp = inner_tmps[vname]
            return f"((__int128){jt_st})", f"((__int128){jt_sp} - 1)"
        return f"((__int128){vname})", f"((__int128){vname})"

    conds: list[str] = []
    for (cname, _akey), (const_val, terms, u_inners) in sorted(candidates.items()):
        min_parts: list[str] = []
        max_parts: list[str] = []
        extra_safe: list[str] = []
        for vname, coeff in terms:
            lo_e, hi_e = _var_lo_hi_i128(vname)
            if coeff > 0:
                min_parts.append(lo_e)
                max_parts.append(hi_e)
            else:
                min_parts.append(f"(-{hi_e})")
                max_parts.append(f"(-{lo_e})")
            # For 2-variable + nonzero constant (3-term AST), guard intermediate C int64_t safety
            if len(terms) == 2 and const_val != 0:
                extra_safe.append(f"({lo_e} >= -((__int128)INT64_MAX >> 2) && {hi_e} <= ((__int128)INT64_MAX >> 2))")
        if const_val != 0:
            c_s = f"((__int128){const_val}LL)"
            min_parts.append(c_s)
            max_parts.append(c_s)

        min_expr = " + ".join(min_parts)
        max_expr = " + ".join(max_parts)
        bounds_chk = f"(({min_expr}) >= 0 && ({max_expr}) < (__int128)_len_{cname})"
        if extra_safe:
            bounds_chk = f"({' && '.join(extra_safe)} && {bounds_chk})"
        if u_inners:
            empty_guards = [f"({inner_tmps[jv][1]} <= {inner_tmps[jv][0]})" for jv in u_inners]
            conds.append(f"({' || '.join(empty_guards)} || {bounds_chk})")
        else:
            conds.append(bounds_chk)

    emitter._emit(f"if (__builtin_expect({' && '.join(conds)}, 1)) {{")
    emitter.indent += 1

    prev_proven = set(emitter.proven_affine_subscripts)
    prev_range_entry = emitter.var_range_bounds.get(ivar)
    emitter.proven_affine_subscripts.update(candidates.keys())
    emitter.var_range_bounds[ivar] = (st_tmp, f"({stop_tmp} - 1)")

    emit_loop_header(st_tmp)
    emitter.indent += 1
    for s in stmt.body:
        emitter.emit_stmt(s)
    emitter.indent -= 1
    emitter._emit("}")

    emitter.proven_affine_subscripts = prev_proven
    emitter.indent -= 1
    emitter._emit("} else {")
    emitter.indent += 1
    emitter._emit("#else")
    emitter._emit("{")
    emitter.indent += 1
    emitter._emit("#endif")

    prev_in_fb = getattr(emitter, "_in_affine_fallback", False)
    emitter._in_affine_fallback = True
    emit_loop_header(st_tmp)
    emitter.indent += 1
    for s in stmt.body:
        emitter.emit_stmt(s)
    emitter.indent -= 1
    emitter._emit("}")
    emitter._in_affine_fallback = prev_in_fb

    if prev_range_entry is None:
        emitter.var_range_bounds.pop(ivar, None)
    else:
        emitter.var_range_bounds[ivar] = prev_range_entry

    emitter.indent -= 2
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    return True


# ============================================================================
# Part B: Exact 8-Lane Skip-Ahead LCG Vectorization (`monte_carlo_pi_lcg`)
# ============================================================================

_LCG_LANES = 8
LCG_PAR_THRESHOLD = 16384

_LCG_JUMP_C_HELPER = """static inline uint64_t _pyblitz_lcg_jump(
    uint64_t x, uint64_t a, uint64_t b, uint64_t mask, uint64_t steps
) {
    uint64_t a_res = 1ULL & mask;
    uint64_t b_res = 0ULL;
    uint64_t a_pow = a & mask;
    uint64_t b_pow = b & mask;
    while (steps > 0ULL) {
        if (steps & 1ULL) {
            a_res = (a_pow * a_res) & mask;
            b_res = (a_pow * b_res + b_pow) & mask;
        }
        b_pow = (a_pow * b_pow + b_pow) & mask;
        a_pow = (a_pow * a_pow) & mask;
        steps >>= 1;
    }
    return (a_res * (x & mask) + b_res) & mask;
}
"""


def lcg_jump_py(x: int, a: int, b: int, modulus: int, steps: int) -> int:
    """Reference exact O(log steps) affine LCG jump-ahead mod `modulus`."""
    ak, bk = pow_lcg(a, b, steps, modulus)
    return (ak * (x % modulus) + bk) % modulus


def compose_lcg(steps: list[tuple[int, int]], modulus: int) -> tuple[int, int]:
    """Compose affine maps `x -> (a * x + b) % modulus` in sequence order."""
    a_cur = 1 % modulus
    b_cur = 0
    for a, b in steps:
        a_cur = (a * a_cur) % modulus
        b_cur = (a * b_cur + b) % modulus
    return a_cur, b_cur


def pow_lcg(a: int, b: int, k: int, modulus: int) -> tuple[int, int]:
    """Compute exact k-fold composition `L^k(x) = (A_k * x + B_k) % modulus`."""
    a_res = 1 % modulus
    b_res = 0
    a_pow = a % modulus
    b_pow = b % modulus
    rem = k
    while rem > 0:
        if rem & 1:
            a_res = (a_pow * a_res) % modulus
            b_res = (a_pow * b_res + b_pow) % modulus
        b_pow = (a_pow * b_pow + b_pow) % modulus
        a_pow = (a_pow * a_pow) % modulus
        rem >>= 1
    return a_res, b_res


def _is_exact_pow2_float(val: float) -> bool:
    """True if `val` is a positive exact power of 2 in `[2^-500, 2^500]`."""
    if not (math.isfinite(val) and val > 0.0):
        return False
    mant, exp = math.frexp(val)
    return mant == 0.5 and -500 <= exp <= 500


def _const_number_value(node: ast.expr) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            if isinstance(node.op, ast.USub):
                return -node.operand.value
            if isinstance(node.op, ast.UAdd):
                return +node.operand.value
    return None


def _match_counter_inc(stmt: ast.stmt, pcnts: dict[str, int]) -> tuple[str, int] | None:
    """Match `c += K` or `c = c + K` for a proven monotonic counter `c in pcnts`."""
    if (
        isinstance(stmt, ast.AugAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id in pcnts
        and isinstance(stmt.op, ast.Add)
    ):
        kv = _const_int(stmt.value)
        if kv is not None and 1 <= kv <= 1024:
            return stmt.target.id, kv
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id in pcnts
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Add)
    ):
        cname = stmt.targets[0].id
        if isinstance(stmt.value.left, ast.Name) and stmt.value.left.id == cname:
            kv = _const_int(stmt.value.right)
            if kv is not None and 1 <= kv <= 1024:
                return cname, kv
        if isinstance(stmt.value.right, ast.Name) and stmt.value.right.id == cname:
            kv = _const_int(stmt.value.left)
            if kv is not None and 1 <= kv <= 1024:
                return cname, kv
    return None


def _const_int(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
            if isinstance(node.op, ast.USub):
                return -int(node.operand.value)
            if isinstance(node.op, ast.UAdd):
                return int(node.operand.value)
    return None


def try_emit_vectorized_lcg_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    st_tmp: str,
    stop_tmp: str,
    cnt_tmp: str,
    bmod: dict[str, int],
    pcnts: dict[str, int],
) -> bool:
    """Emit an exact 8-lane skip-ahead LCG loop + scalar bitmask tail inside the proven fast branch.

    Preconditions guaranteed by caller:
      - `0 <= lcg_var < M` at loop entry
      - `stop_tmp > st_tmp` (`cnt_tmp >= 1`)
      - All counters in `pcnts` have proven `int64_t` overflow headroom for `cnt_tmp` iterations
      - `emitter._active_bounded_mod_vars` and `emitter._active_proven_counters` are active
    """
    if len(bmod) != 1:
        return False
    lcg_var, mod_val = next(iter(bmod.items()))
    if mod_val < 2 or mod_val > (1 << 62) or (mod_val & (mod_val - 1)) != 0:
        return False

    # Reject loops containing unsupported control flow or subscripts
    for sub in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
        if isinstance(sub, (ast.For, ast.While, ast.Break, ast.Continue, ast.Return, ast.Subscript)):
            return False

    # Parse top-level statements into a structured IR:
    #   ("lcg", step_idx, a, b)
    #   ("assign", tmp_name, expr, stage_idx)
    #   ("inc", cname, k_val, cond_stack_of_(expr, negate, stage_idx))
    lcg_steps: list[tuple[int, int]] = []
    ir_ops: list[tuple[Any, ...]] = []
    local_temps_order: list[str] = []
    local_temps_set: set[str] = set()
    read_stages: set[int] = set()
    ivar_read = False

    def _check_names_in_expr(expr: ast.expr, cur_stage: int) -> bool:
        nonlocal ivar_read
        for n in ast.walk(expr):
            if isinstance(n, ast.Name):
                nm = n.id
                if nm == lcg_var:
                    read_stages.add(cur_stage)
                elif nm == ivar:
                    ivar_read = True
                elif nm in local_temps_set:
                    continue
                elif nm in pcnts:
                    # Reading a counter inside the loop body creates a cross-lane dependency!
                    return False
                elif nm in emitter.var_types and emitter.var_types[nm] in ("i64", "f64"):
                    continue
                else:
                    return False
            elif isinstance(n, ast.Call):
                cname = emitter._call_name(n)
                if cname not in ("float", "abs", "fabs", "math.fabs"):
                    return False
                if len(n.args) != 1:
                    return False
        return True

    def _collect_if_ops(
        if_stmt: ast.If,
        cur_stage: int,
        cond_stack: list[tuple[ast.expr, bool, int]],
    ) -> bool:
        if not _check_names_in_expr(if_stmt.test, cur_stage):
            return False
        for b_s in if_stmt.body:
            inc = _match_counter_inc(b_s, pcnts)
            if inc is not None:
                ir_ops.append(("inc", inc[0], inc[1], cond_stack + [(if_stmt.test, False, cur_stage)]))
            elif isinstance(b_s, ast.If):
                if not _collect_if_ops(b_s, cur_stage, cond_stack + [(if_stmt.test, False, cur_stage)]):
                    return False
            else:
                return False
        for e_s in if_stmt.orelse:
            inc = _match_counter_inc(e_s, pcnts)
            if inc is not None:
                ir_ops.append(("inc", inc[0], inc[1], cond_stack + [(if_stmt.test, True, cur_stage)]))
            elif isinstance(e_s, ast.If):
                if not _collect_if_ops(e_s, cur_stage, cond_stack + [(if_stmt.test, True, cur_stage)]):
                    return False
            else:
                return False
        return True

    cur_stage = 0
    for s in stmt.body:
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id == lcg_var
        ):
            m = emitter._match_lcg_mod_rhs(lcg_var, s.value)
            if m is None or m[2] != mod_val:
                return False
            a_v, b_v, _m_v = m
            lcg_steps.append((a_v, b_v))
            cur_stage += 1
            ir_ops.append(("lcg", cur_stage, a_v, b_v))
            continue

        inc = _match_counter_inc(s, pcnts)
        if inc is not None:
            ir_ops.append(("inc", inc[0], inc[1], []))
            continue

        if isinstance(s, ast.If):
            if not _collect_if_ops(s, cur_stage, []):
                return False
            continue

        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
        ):
            tname = s.targets[0].id
            if tname == ivar or tname in pcnts or tname in emitter.param_types:
                return False
            if not _check_names_in_expr(s.value, cur_stage):
                return False
            if tname not in local_temps_set:
                local_temps_set.add(tname)
                local_temps_order.append(tname)
            ir_ops.append(("assign", tname, s.value, cur_stage))
            continue

        return False

    num_steps = len(lcg_steps)
    if num_steps < 1 or num_steps > 4:
        return False

    # Do not vectorize if an outer variable with the same name as a local temp was read before write
    # (already prevented because we checked `_check_names_in_expr` before adding `tname` to `local_temps_set`,
    # except if `tname` already existed in `emitter.var_types` before the loop and was read before this assign!)
    for idx_op, op in enumerate(ir_ops):
        if op[0] == "assign":
            tname = op[1]
            # Verify `tname` is never read in any earlier op before its first assign
            first_assign_seen = any(
                prev[0] == "assign" and prev[1] == tname for prev in ir_ops[:idx_op]
            )
            if not first_assign_seen:
                for prev in ir_ops[:idx_op]:
                    exprs_to_check: list[ast.expr] = []
                    if prev[0] == "assign":
                        exprs_to_check.append(prev[2])
                    elif prev[0] == "inc":
                        exprs_to_check.extend(c_expr for c_expr, _, _ in prev[3])
                    for ex in exprs_to_check:
                        if any(isinstance(n, ast.Name) and n.id == tname for n in ast.walk(ex)):
                            return False

    # Build lane expression translator (pure, non-deopting, strict IEEE-754)
    use_u32 = mod_val <= (1 << 32)
    lane_c_type = "uint32_t" if use_u32 else "uint64_t"
    lit_sfx = "U" if use_u32 else "ULL"
    mask_val = mod_val - 1

    # Always track `num_steps` (final stage) so we recover exact post-loop `lcg_var` state
    tracked_stages = sorted(read_stages | {num_steps})

    stream_vars: dict[int, str] = {
        st_idx: emitter._next_tmp(f"lcg_s{st_idx}") for st_idx in tracked_stages
    }
    temp_lane_vars: dict[str, str] = {
        tn: emitter._next_tmp(f"lcg_t_{tn}") for tn in local_temps_order
    }
    temp_types: dict[str, str] = {}

    k_var = emitter._next_tmp("k")
    q_var = emitter._next_tmp("q")
    nvec_var = emitter._next_tmp("nvec")
    ibase_var = emitter._next_tmp("ib") if ivar_read else ""
    captured_outer_vars: dict[str, str] = {}

    def _emit_lane_expr(node: ast.expr, cur_st: int) -> tuple[str, str] | None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("1" if node.value else "0"), "i64"
            if isinstance(node.value, int):
                if -(1 << 62) <= node.value <= (1 << 62):
                    return f"((int64_t){node.value}LL)", "i64"
                return None
            if isinstance(node.value, float):
                if not math.isfinite(node.value):
                    return None
                return repr(float(node.value)), "f64"
            return None

        if isinstance(node, ast.Name):
            nm = node.id
            if nm == lcg_var:
                return f"((int64_t){stream_vars[cur_st]}[{k_var}])", "i64"
            if nm == ivar:
                return f"((int64_t)({ibase_var} + (int64_t){k_var}))", "i64"
            if nm in temp_types:
                return temp_lane_vars[nm], temp_types[nm]
            vt = emitter.var_types.get(nm)
            if vt in ("i64", "f64"):
                captured_outer_vars[nm] = "double" if vt == "f64" else "int64_t"
                return nm, vt
            return None

        if isinstance(node, ast.UnaryOp):
            inner = _emit_lane_expr(node.operand, cur_st)
            if inner is None:
                return None
            iv, it = inner
            if isinstance(node.op, ast.Not):
                return f"(!({iv}))", "i64"
            if isinstance(node.op, ast.UAdd):
                return f"(+({iv}))", it
            if isinstance(node.op, ast.USub):
                if it == "f64":
                    return f"(-({iv}))", "f64"
                # Only allow unary minus on `lcg_var` (known >= 0, cannot be INT64_MIN)
                if isinstance(node.operand, ast.Name) and node.operand.id == lcg_var:
                    return f"(-({iv}))", "i64"
                return None
            return None

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                denom = _const_number_value(node.right)
                if denom is None:
                    return None
                df = float(denom)
                if not (math.isfinite(df) and df != 0.0):
                    return None
                left = _emit_lane_expr(node.left, cur_st)
                if left is None:
                    return None
                lv, _lt = left
                if _is_exact_pow2_float(df):
                    return f"((double)({lv}) * {repr(1.0 / df)})", "f64"
                return f"((double)({lv}) / {repr(df)})", "f64"

            left = _emit_lane_expr(node.left, cur_st)
            right = _emit_lane_expr(node.right, cur_st)
            if left is None or right is None:
                return None
            lv, lt = left
            rv, rt = right
            if lt == "f64" or rt == "f64":
                op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
                op_s = op_map.get(type(node.op))
                if op_s is None:
                    return None
                return f"((double)({lv}) {op_s} (double)({rv}))", "f64"
            # Reject arbitrary i64 arithmetic inside vector lanes to guarantee zero silent overflow
            return None

        if isinstance(node, ast.BoolOp):
            op_s = " && " if isinstance(node.op, ast.And) else " || "
            parts: list[str] = []
            for v in node.values:
                ev = _emit_lane_expr(v, cur_st)
                if ev is None:
                    return None
                parts.append(f"({ev[0]})")
            return f"({op_s.join(parts)})", "i64"

        if isinstance(node, ast.Compare):
            op_map = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }
            if len(node.ops) != 1 or len(node.comparators) != 1:
                return None
            op_s = op_map.get(type(node.ops[0]))
            if op_s is None:
                return None
            left = _emit_lane_expr(node.left, cur_st)
            right = _emit_lane_expr(node.comparators[0], cur_st)
            if left is None or right is None:
                return None
            lv, lt = left
            rv, rt = right
            if lt == "f64" or rt == "f64":
                return f"((double)({lv}) {op_s} (double)({rv}))", "i64"
            return f"((int64_t)({lv}) {op_s} (int64_t)({rv}))", "i64"

        if isinstance(node, ast.Call):
            cname = emitter._call_name(node)
            if len(node.args) != 1:
                return None
            arg = _emit_lane_expr(node.args[0], cur_st)
            if arg is None:
                return None
            av, at = arg
            if cname == "float":
                return f"((double)({av}))", "f64"
            if cname in ("fabs", "math.fabs") or (cname == "abs" and at == "f64"):
                return f"fabs((double)({av}))", "f64"
            return None

        return None

    # Dry-run translate all IR operations to verify 100% translatability before emitting any C code!
    lane_body_lines: list[str] = []
    acc_vars: dict[str, str] = {}
    used_counters: list[str] = []
    declared_lane_temps: set[str] = set()

    for op in ir_ops:
        kind = op[0]
        if kind == "lcg":
            continue
        if kind == "assign":
            _, tname, expr_ast, stage_idx = op
            tr = _emit_lane_expr(expr_ast, stage_idx)
            if tr is None:
                return False
            c_expr, c_tag = tr
            c_t = "double" if c_tag == "f64" else "int64_t"
            if tname not in declared_lane_temps:
                temp_types[tname] = c_tag
                declared_lane_temps.add(tname)
                lane_body_lines.append(f"{c_t} {temp_lane_vars[tname]} = ({c_t})({c_expr});")
            else:
                if temp_types[tname] != c_tag:
                    return False
                lane_body_lines.append(f"{temp_lane_vars[tname]} = ({c_t})({c_expr});")
            continue
        if kind == "inc":
            _, cname, kval, cond_stack = op
            if cname not in acc_vars:
                acc_vars[cname] = emitter._next_tmp(f"lcg_acc_{cname}")
                used_counters.append(cname)
            if not cond_stack:
                lane_body_lines.append(f"{acc_vars[cname]}[{k_var}] += (int64_t){kval}LL;")
            else:
                c_parts: list[str] = []
                for c_ast, neg, c_stage in cond_stack:
                    tr = _emit_lane_expr(c_ast, c_stage)
                    if tr is None:
                        return False
                    c_expr, _ = tr
                    c_parts.append(f"(!({c_expr}))" if neg else f"({c_expr})")
                full_cond = " && ".join(c_parts)
                if kval == 1:
                    lane_body_lines.append(f"{acc_vars[cname]}[{k_var}] += (int64_t)(({full_cond}) ? 1LL : 0LL);")
                else:
                    lane_body_lines.append(f"{acc_vars[cname]}[{k_var}] += (int64_t)(({full_cond}) ? {kval}LL : 0LL);")
            continue

    if not lane_body_lines:
        return False

    # Register local temp types on emitter so hoisted function-scope declarations match
    for tname in local_temps_order:
        if tname not in emitter.var_types:
            t_tag = temp_types[tname]
            emitter.var_types[tname] = t_tag
            if tname not in emitter.param_types:
                emitter.hoisted_scalars[tname] = "double" if t_tag == "f64" else "int64_t"

    # Compute exact jump-ahead (A_jump, B_jump) for each tracked stage stream:
    # Stage `r` advances by `compose(lcg_steps[r:] + lcg_steps[:r])^_LCG_LANES` mod M!
    stage_jumps: dict[int, tuple[int, int]] = {}
    for st_idx in tracked_stages:
        rotated = lcg_steps[st_idx:] + lcg_steps[:st_idx]
        a1, b1 = compose_lcg(rotated, mod_val)
        stage_jumps[st_idx] = pow_lcg(a1, b1, _LCG_LANES, mod_val)

    # Compute exact single-iteration affine map (A_iter, B_iter) mod M for O(log k) jump-ahead
    a_iter, b_iter = compose_lcg(lcg_steps, mod_val)

    # Leave >= 1 iteration for the scalar tail whenever local temps are assigned,
    # guaranteeing every post-loop local variable matches CPython bit-for-bit!
    if local_temps_order:
        emitter._emit(f"const uint64_t {nvec_var} = (uint64_t)(({cnt_tmp} - 1) / (unsigned __int128){_LCG_LANES}ULL);")
    else:
        emitter._emit(f"const uint64_t {nvec_var} = (uint64_t)({cnt_tmp} / (unsigned __int128){_LCG_LANES}ULL);")

    # Multi-core jump-ahead 8-lane dispatch for large additive counter LCG reductions (>= LCG_PAR_THRESHOLD)
    can_parallel = bool(
        getattr(emitter, "allow_parallel_lcg", False)
        and emitter.parallel_slice_mode is None
        and used_counters
    )
    zeros = ", ".join(["0"] * _LCG_LANES)

    if can_parallel:
        file_code: list[str] = getattr(emitter, "file_scope_code", None)
        if file_code is None:
            file_code = []
            emitter.file_scope_code = file_code
        if not getattr(emitter, "_emitted_lcg_jump_helper", False):
            file_code.append(_LCG_JUMP_C_HELPER)
            emitter._emitted_lcg_jump_helper = True

        uid = emitter._next_tmp("lcgp")
        ctx_type = f"_{uid}_Ctx"
        worker_fn = f"_{uid}_worker"

        struct_lines = [
            f"typedef struct {{",
            f"    uint64_t x_init;",
            f"    uint64_t nvec;",
        ]
        if ivar_read:
            struct_lines.append("    int64_t st_base;")
        for cap_nm, cap_ct in sorted(captured_outer_vars.items()):
            struct_lines.append(f"    {cap_ct} cap_{cap_nm};")
        for cname in used_counters:
            struct_lines.append(f"    int64_t partials_{cname}[PYBLITZ_MAX_THREADS];")
        struct_lines.append(f"}} {ctx_type};\n")

        w_lines: list[str] = [
            f"static void {worker_fn}(void *_bp_vctx, int _bp_tid, int _bp_nt) {{",
            "#ifdef __clang__",
            "    #pragma clang fp contract(off)",
            "#endif",
            f"    {ctx_type} *_bp_c = ({ctx_type} *)_bp_vctx;",
            "    const uint64_t _bp_bs = (uint64_t)(((unsigned __int128)_bp_c->nvec * (unsigned __int128)(uint64_t)_bp_tid) / (unsigned __int128)(uint64_t)_bp_nt);",
            "    const uint64_t _bp_be = (uint64_t)(((unsigned __int128)_bp_c->nvec * (unsigned __int128)(uint64_t)(_bp_tid + 1)) / (unsigned __int128)(uint64_t)_bp_nt);",
            "    if (_bp_bs >= _bp_be) {",
        ]
        for cname in used_counters:
            w_lines.append(f"        _bp_c->partials_{cname}[_bp_tid] = 0;")
        w_lines.append("        return;")
        w_lines.append("    }")
        w_lines.append(
            f"    const uint64_t _bp_xs = _pyblitz_lcg_jump(_bp_c->x_init, {a_iter}ULL, {b_iter}ULL, {mask_val}ULL, _bp_bs * (uint64_t){_LCG_LANES}ULL);"
        )
        if ivar_read:
            w_lines.append(f"    const int64_t {st_tmp} = _bp_c->st_base;")
        for cap_nm, cap_ct in sorted(captured_outer_vars.items()):
            w_lines.append(f"    const {cap_ct} {cap_nm} = _bp_c->cap_{cap_nm};")
        for st_idx in tracked_stages:
            w_lines.append(f"    {lane_c_type} {stream_vars[st_idx]}[{_LCG_LANES}];")
        w_lines.append("    {")
        w_lines.append(f"        {lane_c_type} _bp_ic = ({lane_c_type})_bp_xs;")
        w_lines.append(f"        for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) {{")
        if 0 in stream_vars:
            w_lines.append(f"            {stream_vars[0]}[{k_var}] = _bp_ic;")
        for s_idx, (a_v, b_v) in enumerate(lcg_steps, start=1):
            a_m = a_v % mod_val
            b_m = b_v % mod_val
            w_lines.append(
                f"            _bp_ic = (({lane_c_type}){a_m}{lit_sfx} * _bp_ic + ({lane_c_type}){b_m}{lit_sfx}) & ({lane_c_type}){mask_val}{lit_sfx};"
            )
            if s_idx in stream_vars:
                w_lines.append(f"            {stream_vars[s_idx]}[{k_var}] = _bp_ic;")
        w_lines.append("        }")
        w_lines.append("    }")
        for cname in used_counters:
            w_lines.append(f"    int64_t {acc_vars[cname]}[{_LCG_LANES}] = {{{zeros}}};")
        w_lines.append("    const uint64_t _bp_nb = _bp_be - _bp_bs;")
        w_lines.append(f"    for (uint64_t {q_var} = 0; {q_var} < _bp_nb; {q_var}++) {{")
        if ivar_read:
            w_lines.append(
                f"        const int64_t {ibase_var} = (int64_t)((__int128){st_tmp} + (__int128)(_bp_bs + {q_var}) * {_LCG_LANES});"
            )
        w_lines.append("#ifdef __clang__")
        w_lines.append("        #pragma clang loop vectorize(enable)")
        w_lines.append("#endif")
        w_lines.append(f"        for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) {{")
        for ln in lane_body_lines:
            w_lines.append(f"            {ln}")
        for st_idx in tracked_stages:
            aj, bj = stage_jumps[st_idx]
            sv = stream_vars[st_idx]
            w_lines.append(
                f"            {sv}[{k_var}] = (({lane_c_type}){aj}{lit_sfx} * {sv}[{k_var}] + ({lane_c_type}){bj}{lit_sfx}) & ({lane_c_type}){mask_val}{lit_sfx};"
            )
        w_lines.append("        }")
        w_lines.append("    }")
        for cname in used_counters:
            w_lines.append(f"    int64_t _bp_sum_{cname} = 0;")
            w_lines.append(f"    for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) _bp_sum_{cname} += {acc_vars[cname]}[{k_var}];")
            w_lines.append(f"    _bp_c->partials_{cname}[_bp_tid] = _bp_sum_{cname};")
        w_lines.append("}\n")

        file_code.append("\n".join(struct_lines) + "\n" + "\n".join(w_lines))

        ctx_var = emitter._next_tmp("lcg_ctx")
        nt_var = emitter._next_tmp("lcg_nt")
        used_pool_var = emitter._next_tmp("lcg_pool")
        t_var = emitter._next_tmp("t")

        emitter._emit(f"if ({nvec_var} > 0) {{")
        emitter.indent += 1
        emitter._emit(f"if ({cnt_tmp} >= (unsigned __int128){LCG_PAR_THRESHOLD}ULL) {{")
        emitter.indent += 1
        emitter._emit(f"{ctx_type} {ctx_var};")
        emitter._emit(f"{ctx_var}.x_init = (uint64_t){lcg_var};")
        emitter._emit(f"{ctx_var}.nvec = {nvec_var};")
        if ivar_read:
            emitter._emit(f"{ctx_var}.st_base = {st_tmp};")
        for cap_nm, _cap_ct in sorted(captured_outer_vars.items()):
            emitter._emit(f"{ctx_var}.cap_{cap_nm} = {cap_nm};")
        emitter._emit(f"int {nt_var} = 0;")
        emitter._emit(f"int {used_pool_var} = 0;")
        emitter._emit("Py_BEGIN_ALLOW_THREADS")
        emitter._emit(f"{nt_var} = _pyblitz_pool_run({worker_fn}, &{ctx_var}, PYBLITZ_MAX_THREADS);")
        emitter._emit(f"if ({nt_var} > 0) {{")
        emitter.indent += 1
        emitter._emit(f"{used_pool_var} = 1;")
        emitter.indent -= 1
        emitter._emit("} else {")
        emitter.indent += 1
        emitter._emit(f"{worker_fn}(&{ctx_var}, 0, 1);")
        emitter._emit(f"{nt_var} = 1;")
        emitter.indent -= 1
        emitter._emit("}")
        emitter._emit("Py_END_ALLOW_THREADS")
        emitter._emit(f"if ({used_pool_var}) {{ PYBLITZ_STAT_INC(_stat_parallel_hits); }}")
        emitter._emit(f"for (int {t_var} = 0; {t_var} < {nt_var}; {t_var}++) {{")
        emitter.indent += 1
        for cname in used_counters:
            emitter._emit(
                f"if (__builtin_add_overflow({cname}, {ctx_var}.partials_{cname}[{t_var}], &{cname})) return DEOPT_OVERFLOW;"
            )
        emitter.indent -= 1
        emitter._emit("}")
        emitter._emit(
            f"{lcg_var} = (int64_t)_pyblitz_lcg_jump((uint64_t){lcg_var}, {a_iter}ULL, {b_iter}ULL, {mask_val}ULL, {nvec_var} * (uint64_t){_LCG_LANES}ULL);"
        )
        emitter.indent -= 1
        emitter._emit("} else {")
        emitter.indent += 1
    else:
        emitter._emit(f"if ({nvec_var} > 0) {{")
        emitter.indent += 1

    emitter._emit("#ifdef __clang__")
    emitter._emit("#pragma clang fp contract(off)")
    emitter._emit("#endif")

    for st_idx in tracked_stages:
        emitter._emit(f"{lane_c_type} {stream_vars[st_idx]}[{_LCG_LANES}];")

    init_c = emitter._next_tmp("ic")
    emitter._emit("{")
    emitter.indent += 1
    emitter._emit(f"{lane_c_type} {init_c} = ({lane_c_type}){lcg_var};")
    emitter._emit(f"for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) {{")
    emitter.indent += 1
    if 0 in stream_vars:
        emitter._emit(f"{stream_vars[0]}[{k_var}] = {init_c};")
    for s_idx, (a_v, b_v) in enumerate(lcg_steps, start=1):
        a_m = a_v % mod_val
        b_m = b_v % mod_val
        emitter._emit(
            f"{init_c} = (({lane_c_type}){a_m}{lit_sfx} * {init_c} + ({lane_c_type}){b_m}{lit_sfx}) & ({lane_c_type}){mask_val}{lit_sfx};"
        )
        if s_idx in stream_vars:
            emitter._emit(f"{stream_vars[s_idx]}[{k_var}] = {init_c};")
    emitter.indent -= 1
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")

    for cname in used_counters:
        emitter._emit(f"int64_t {acc_vars[cname]}[{_LCG_LANES}] = {{{zeros}}};")

    last_st_var = emitter._next_tmp("last_st")
    final_stream = stream_vars[num_steps]
    emitter._emit(f"{lane_c_type} {last_st_var} = 0;")
    emitter._emit(f"for (uint64_t {q_var} = 0; {q_var} < {nvec_var}; {q_var}++) {{")
    emitter.indent += 1
    if ivar_read:
        emitter._emit(
            f"const int64_t {ibase_var} = (int64_t)((__int128){st_tmp} + (__int128){q_var} * {_LCG_LANES});"
        )
    emitter._emit(f"{last_st_var} = {final_stream}[{_LCG_LANES - 1}];")
    emitter._emit("#ifdef __clang__")
    emitter._emit("#pragma clang loop vectorize(enable)")
    emitter._emit("#endif")
    emitter._emit(f"for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) {{")
    emitter.indent += 1
    for ln in lane_body_lines:
        emitter._emit(ln)
    for st_idx in tracked_stages:
        aj, bj = stage_jumps[st_idx]
        sv = stream_vars[st_idx]
        emitter._emit(
            f"{sv}[{k_var}] = (({lane_c_type}){aj}{lit_sfx} * {sv}[{k_var}] + ({lane_c_type}){bj}{lit_sfx}) & ({lane_c_type}){mask_val}{lit_sfx};"
        )
    emitter.indent -= 1
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")

    for cname in used_counters:
        emitter._emit(f"for (int {k_var} = 0; {k_var} < {_LCG_LANES}; {k_var}++) {cname} += {acc_vars[cname]}[{k_var}];")
    emitter._emit(f"{lcg_var} = (int64_t){last_st_var};")

    if can_parallel:
        emitter.indent -= 1
        emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")

    # Scalar bitmask tail loop handles remaining 0..7 (or 1..8) iterations identically
    emitter._emit(
        f"for (int64_t {ivar} = (int64_t)((__int128){st_tmp} + (__int128){nvec_var} * {_LCG_LANES}); {ivar} < {stop_tmp}; {ivar}++) {{"
    )
    emitter.indent += 1
    for s in stmt.body:
        emitter.emit_stmt(s)
    emitter.indent -= 1
    emitter._emit("}")
    return True


# ============================================================================
# Part C: Pre-Sized Output Buffer Allocation (`saxpy_list` & `out.append`)
# ============================================================================


def find_presized_append_targets(
    body: list[ast.stmt],
    local_list_vars: dict[str, str],
) -> dict[str, int]:
    """Return `{local_list_var: max_appends_per_iter}` for local lists safely pre-sizable before a loop.

    A local list `lv` is eligible if:
      - `lv` is already declared in `local_list_vars`
      - `lv.append(...)` appears >= 1 time in `body` (outside nested `for`/`while` loops)
      - `lv` is never appended inside a nested `for`/`while` loop and never reset (`lv = []`) in `body`.
    """
    if not local_list_vars:
        return {}

    counts: dict[str, int] = {}
    disqualified: set[str] = set()

    def _walk(stmts: list[ast.stmt], in_nested_loop: bool) -> None:
        for s in stmts:
            if (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Call)
                and isinstance(s.value.func, ast.Attribute)
                and s.value.func.attr == "append"
                and isinstance(s.value.func.value, ast.Name)
                and s.value.func.value.id in local_list_vars
                and len(s.value.args) == 1
            ):
                lv = s.value.func.value.id
                if in_nested_loop:
                    disqualified.add(lv)
                else:
                    counts[lv] = counts.get(lv, 0) + 1
            elif isinstance(s, ast.Assign):
                for tgt in s.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name) and sub.id in local_list_vars:
                            disqualified.add(sub.id)
            elif isinstance(s, ast.If):
                # Conservative upper bound: sum both branches (or max of branches)
                if in_nested_loop:
                    _walk(s.body, True)
                    _walk(s.orelse, True)
                else:
                    before = dict(counts)
                    counts_b: dict[str, int] = {}
                    counts_e: dict[str, int] = {}
                    # Walk body
                    _walk(s.body, False)
                    for k, v in counts.items():
                        diff = v - before.get(k, 0)
                        if diff > 0:
                            counts_b[k] = diff
                    # Reset to before and walk orelse
                    counts.clear()
                    counts.update(before)
                    _walk(s.orelse, False)
                    for k, v in counts.items():
                        diff = v - before.get(k, 0)
                        if diff > 0:
                            counts_e[k] = diff
                    counts.clear()
                    counts.update(before)
                    for k in set(counts_b) | set(counts_e):
                        counts[k] = counts.get(k, 0) + max(counts_b.get(k, 0), counts_e.get(k, 0))
            elif isinstance(s, (ast.For, ast.While)):
                _walk(s.body, True)
                _walk(s.orelse, True)

    _walk(body, False)
    return {lv: k for lv, k in counts.items() if k > 0 and lv not in disqualified}


def emit_presized_list_reserve(
    emitter: Any,
    stmt: ast.For,
    start_c: str,
    stop_tmp: str,
) -> tuple[str | None, set[str]]:
    """Pre-reserve `_outbuf_<lv>` capacity once before a unit-step `range` loop.

    Returns `(st_tmp_or_None, newly_presized_var_names)`.
    """
    targets = find_presized_append_targets(stmt.body, emitter.local_list_vars)
    # Exclude any already pre-sized by an outer scope
    targets = {lv: k for lv, k in targets.items() if lv not in emitter._active_presized_lists}
    if not targets:
        return None, set()

    st_tmp = emitter._next_tmp("pst")
    emitter._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
    emitter._emit(f"if ({stop_tmp} > {st_tmp}) {{")
    emitter.indent += 1
    trip_tmp = emitter._next_tmp("ptrip")
    emitter._emit(
        f"const uint64_t {trip_tmp} = (uint64_t){stop_tmp} - (uint64_t){st_tmp};"
    )
    for lv, k_max in sorted(targets.items()):
        elem_t = emitter.local_list_vars[lv]
        c_et = "int64_t" if elem_t == "i64" else "double"
        max_tmp = emitter._next_tmp(f"maxe_{lv}")
        need_tmp = emitter._next_tmp(f"need_{lv}")
        ncap_tmp = emitter._next_tmp(f"ncap_{lv}")
        dbl_tmp = emitter._next_tmp(f"dbl_{lv}")
        nb_tmp = emitter._next_tmp(f"nb_{lv}")
        emitter._emit(
            f"const uint64_t {max_tmp} = (uint64_t)(PY_SSIZE_T_MAX / (Py_ssize_t)sizeof({c_et}));"
        )
        emitter._emit(
            f"if (__builtin_expect((uint64_t)_outlen_{lv} > {max_tmp} || {trip_tmp} > ({max_tmp} - (uint64_t)_outlen_{lv}) / (uint64_t){k_max}ULL, 0)) return DEOPT_LENGTH;"
        )
        emitter._emit(
            f"const Py_ssize_t {need_tmp} = _outlen_{lv} + (Py_ssize_t)({trip_tmp} * (uint64_t){k_max}ULL);"
        )
        emitter._emit(f"if ({need_tmp} > _outcap_{lv}) {{")
        emitter.indent += 1
        emitter._emit(
            f"const Py_ssize_t {dbl_tmp} = (_outcap_{lv} <= (PY_SSIZE_T_MAX / (Py_ssize_t)sizeof({c_et})) / 2) ? (_outcap_{lv} * 2) : {need_tmp};"
        )
        emitter._emit(
            f"const Py_ssize_t {ncap_tmp} = ({need_tmp} > {dbl_tmp}) ? {need_tmp} : {dbl_tmp};"
        )
        emitter._emit(
            f"{c_et} *{nb_tmp} = ({c_et} *)realloc(_outbuf_{lv}, (size_t){ncap_tmp} * sizeof({c_et}));"
        )
        emitter._emit(f"if (!{nb_tmp}) return DEOPT_TYPE;")
        emitter._emit(f"_outbuf_{lv} = {nb_tmp};")
        emitter._emit(f"_outcap_{lv} = {ncap_tmp};")
        emitter.indent -= 1
        emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    return st_tmp, set(targets.keys())


def try_emit_presized_unrolled4_append_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    start_is_zero: bool,
    stop_tmp: str,
) -> bool:
    """Emit a pre-sized, 4-way guard-coalesced, prefetched Tier 3 boxed `out.append(expr)` loop.

    Matches loops like `saxpy_list`:
        for i in range(n):
            out.append(scale * a[i] + b[i])
    Pre-allocates `_outbuf_out` once, coalesces `PyFloat_CheckExact` across 4 elements,
    prefetches `ob_item[i + 16]`, and falls back to `_pyblitz_unbox_f64_slow` for tails,
    mixed `int`/`float` lists, and trap elements (freeing all local list buffers cleanly!).
    """
    if not (emitter.tier == 3 and not emitter.use_unpacked_buffers and start_is_zero):
        return False
    if len(stmt.body) != 1:
        return False
    s0 = stmt.body[0]
    if not (
        isinstance(s0, ast.Expr)
        and isinstance(s0.value, ast.Call)
        and isinstance(s0.value.func, ast.Attribute)
        and s0.value.func.attr == "append"
        and isinstance(s0.value.func.value, ast.Name)
        and s0.value.func.value.id in emitter.local_list_vars
        and len(s0.value.args) == 1
    ):
        return False

    lv = s0.value.func.value.id
    if emitter.local_list_vars[lv] != "f64":
        return False
    arg_expr = s0.value.args[0]

    # Collect all list[f64] subscripts; every subscript must be `p[ivar]` and not reference `lv`
    list_params: list[str] = []
    seen_params: set[str] = set()
    for sub in ast.walk(arg_expr):
        if isinstance(sub, ast.Name) and sub.id == lv:
            return False
        if isinstance(sub, ast.Subscript):
            if not (
                isinstance(sub.value, ast.Name)
                and emitter.var_types.get(sub.value.id) == "list[f64]"
                and sub.value.id not in emitter.local_list_vars
                and isinstance(sub.slice, ast.Name)
                and sub.slice.id == ivar
            ):
                return False
            pname = sub.value.id
            if pname not in seen_params:
                seen_params.add(pname)
                list_params.append(pname)
    if not list_params or len(list_params) > 4:
        return False

    # Use a temporary sub-emitter of the same class to emit the pure expression over `_buf_<p>[ivar]`
    sub_em = type(emitter)(
        tier=3,
        param_types=emitter.param_types,
        return_type=emitter.return_type,
        helper_names=emitter.helper_names,
        checked_overflow=False,
        use_unpacked_buffers=True,
        hoisted_len_ge={(p, list_params[0]) for p in list_params[1:]},
    )
    sub_em.var_types.update(emitter.var_types)
    sub_em.nonneg_loop_vars.add(ivar)
    sub_em.var_bound_list[ivar] = list_params[0]
    try:
        rhs_tpl, _ = sub_em.emit_expr(arg_expr)
    except Exception:
        return False
    if sub_em.lines:
        return False

    # Entry guard: skip completely if stop <= 0; check bounds for all co-indexed lists once
    emitter._emit(f"if ({stop_tmp} > 0) {{")
    emitter.indent += 1
    for p in list_params:
        emitter._emit(f"if (__builtin_expect({stop_tmp} > _len_{p}, 0)) return DEOPT_LENGTH;")

    # Single pre-sized allocation for `_outbuf_<lv>`
    max_tmp = emitter._next_tmp(f"maxe_{lv}")
    need_tmp = emitter._next_tmp(f"need_{lv}")
    ncap_tmp = emitter._next_tmp(f"ncap_{lv}")
    dbl_tmp = emitter._next_tmp(f"dbl_{lv}")
    nb_tmp = emitter._next_tmp(f"nb_{lv}")
    emitter._emit(
        f"const uint64_t {max_tmp} = (uint64_t)(PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(double));"
    )
    emitter._emit(
        f"if (__builtin_expect((uint64_t)_outlen_{lv} > {max_tmp} || (uint64_t){stop_tmp} > ({max_tmp} - (uint64_t)_outlen_{lv}), 0)) return DEOPT_LENGTH;"
    )
    emitter._emit(
        f"const Py_ssize_t {need_tmp} = _outlen_{lv} + (Py_ssize_t){stop_tmp};"
    )
    emitter._emit(f"if ({need_tmp} > _outcap_{lv}) {{")
    emitter.indent += 1
    emitter._emit(
        f"const Py_ssize_t {dbl_tmp} = (_outcap_{lv} <= (PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(double)) / 2) ? (_outcap_{lv} * 2) : {need_tmp};"
    )
    emitter._emit(
        f"const Py_ssize_t {ncap_tmp} = ({need_tmp} > {dbl_tmp}) ? {need_tmp} : {dbl_tmp};"
    )
    emitter._emit(f"double *{nb_tmp} = (double *)realloc(_outbuf_{lv}, (size_t){ncap_tmp} * sizeof(double));")
    emitter._emit(f"if (!{nb_tmp}) return DEOPT_TYPE;")
    emitter._emit(f"_outbuf_{lv} = {nb_tmp};")
    emitter._emit(f"_outcap_{lv} = {ncap_tmp};")
    emitter.indent -= 1
    emitter._emit("}")

    dst_ptr = emitter._next_tmp(f"dst_{lv}")
    emitter._emit(f"double *restrict {dst_ptr} = _outbuf_{lv} + _outlen_{lv};")
    item_ptrs: dict[str, str] = {}
    for p in list_params:
        ip = emitter._next_tmp(f"items_{p}")
        item_ptrs[p] = ip
        emitter._emit(f"PyObject *const *restrict {ip} = ((PyListObject *){p})->ob_item;")

    npf_tmp = emitter._next_tmp("npf")
    emitter._emit(f"int64_t {ivar} = 0;")
    emitter._emit(f"const int64_t {npf_tmp} = ({stop_tmp} > 19) ? ({stop_tmp} - 19) : 0;")

    # 4-way unrolled guard-coalesced + prefetched main loop
    emitter._emit(f"for (; {ivar} < {npf_tmp}; {ivar} += 4) {{")
    emitter.indent += 1
    for p in list_params:
        emitter._emit(f"__builtin_prefetch({item_ptrs[p]}[{ivar} + 16], 0, 0);")
    obj_vars: dict[str, list[str]] = {}
    guard_terms: list[str] = []
    for p in list_params:
        p_objs = [emitter._next_tmp(f"o_{p}_{lane}") for lane in range(4)]
        obj_vars[p] = p_objs
        ip = item_ptrs[p]
        emitter._emit(
            f"PyObject *{p_objs[0]} = {ip}[{ivar}], "
            f"*{p_objs[1]} = {ip}[{ivar} + 1], "
            f"*{p_objs[2]} = {ip}[{ivar} + 2], "
            f"*{p_objs[3]} = {ip}[{ivar} + 3];"
        )
        for ov in p_objs:
            guard_terms.append(f"PyFloat_CheckExact({ov})")
    emitter._emit(f"if (__builtin_expect(!({' & '.join(guard_terms)}), 0)) break;")
    for lane in range(4):
        lane_expr = rhs_tpl
        for p in list_params:
            lane_expr = lane_expr.replace(f"_buf_{p}[{ivar}]", f"PyFloat_AS_DOUBLE({obj_vars[p][lane]})")
        if lane > 0:
            lane_expr = re.sub(rf"\b{re.escape(ivar)}\b", f"({ivar} + {lane})", lane_expr)
        emitter._emit(f"{dst_ptr}[{ivar} + {lane}] = (double)({lane_expr});")
    emitter.indent -= 1
    emitter._emit("}")

    # Checked scalar tail loop (explicitly frees all local_list_vars on non-OK status!)
    all_frees = " ".join(f"free(_outbuf_{v});" for v in sorted(emitter.local_list_vars))
    emitter._emit(f"for (; {ivar} < {stop_tmp}; {ivar}++) {{")
    emitter.indent += 1
    tail_expr = rhs_tpl
    for p in list_params:
        vt = emitter._next_tmp(f"tv_{p}")
        st = emitter._next_tmp(f"tst_{p}")
        emitter._emit(f"double {vt}; ExecStatus {st} = _pyblitz_unbox_f64_slow({item_ptrs[p]}[{ivar}], &{vt});")
        emitter._emit(f"if (__builtin_expect({st} != EXEC_OK, 0)) {{ {all_frees} return {st}; }}")
        tail_expr = tail_expr.replace(f"_buf_{p}[{ivar}]", vt)
    emitter._emit(f"{dst_ptr}[{ivar}] = (double)({tail_expr});")
    emitter.indent -= 1
    emitter._emit("}")
    emitter._emit(f"_outlen_{lv} += (Py_ssize_t){stop_tmp};")
    emitter.indent -= 1
    emitter._emit("}")
    return True
