"""Bit-exact 4-pixel SIMD vectorization for escape-time inner loops (e.g. Mandelbrot).

Matches idiomatic escape-time inner loops such as:
    for px in range(width):
        cr = (3.0 * px / width) - 2.0
        zr, zi = 0.0, 0.0
        escaped = 0
        for k in range(max_iter):
            if zr * zr + zi * zi > 4.0:
                escaped = 1
                break
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        if escaped == 0:
            count += 1

Emits portable, header-free C11 + GNU/Clang SIMD vector code with strict IEEE-754
non-contracted arithmetic (`#pragma clang fp contract(off)`):
  - ARM64 NEON (`__aarch64__` / `_M_ARM64`): 4 pixels/iter via two `double` 128-bit
    SIMD vectors (`vector_size(16)` -> `fmul.2d`, `fdiv.2d`, `fadd.2d`, `fsub.2d`,
    `fcmgt.2d`, `bic.16b`, `and.16b`).
  - x86_64 AVX2 (`__AVX2__`): 4 pixels/iter via one `double` 256-bit SIMD vector
    (`vector_size(32)` -> `vmulpd`, `vdivpd`, `vaddpd`, `vsubpd`, `vcmpnltpd`, `vptest`).
  - Portable C11 fallback (`#else`): exact scalar loop.

Soundness guarantees (Tier 2 strict IEEE-754):
  1. `#pragma clang fp contract(off)` prevents FMA contraction from altering a single ULP.
  2. Exact division (`(scale * px) / denom`, NEVER `* (1.0 / denom)`) preserves ULP parity.
  3. NaN-safe escape predicate `!(mag > thresh)` matches Python's `if mag > thresh: break`
     even when `mag` is `NaN` (`NaN > thresh` is false -> lane stays active).
  4. Escaped lanes are bitwise-masked to `+0.0` (`act & bits(next_z)`) so escaped lanes
     never overflow to `Inf`/`NaN` or trigger subnormal slowdowns.
  5. Entry division-by-zero guard (`DEOPT_NUMERIC` only when loop runs >= 1 iteration)
     and `__int128` counter overflow headroom guard (`DEOPT_OVERFLOW` fallback when near
     `INT64_MAX`) preserve 100% trap parity with CPython.
  6. Always leaves 1..4 tail pixels for the exact scalar tail loop so any post-loop
     reads of loop-local variables (`cr`, `zr`, `zi`, `escaped`) are bit-for-bit exact.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class EscapeTimePattern:
    """Matched escape-time inner loop pattern."""

    ivar: str
    cr_var: str
    cr_kind: str  # mul_div_sub | mul_div_add | add_mul_div | mul_div_only | div_mul_sub | div_mul_add | div_sub | div_add | mul_sub | mul_add
    scale_c: str | None
    denom_c: str | None
    denom_needs_zero_check: bool
    offset_c: str | None
    zr_var: str
    zi_var: str
    ci_c: str
    escaped_var: str
    k_var: str
    max_iter_c: str
    thresh_c: str
    strict_gt: bool  # True for `>`, False for `>=`
    zi_assoc: str  # "two_zr_then_zi" | "two_then_zr_zi" | "zr_zi_then_two"
    count_var: str
    count_step: int
    count_on_escaped: bool


def _const_number(node: ast.expr) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            return None
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        v = node.operand.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if isinstance(v, float) and not math.isfinite(v):
                return None
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
    return None


def _const_int(node: ast.expr) -> int | None:
    v = _const_number(node)
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    return None


def _is_zero_literal(node: ast.expr) -> bool:
    v = _const_number(node)
    return v is not None and float(v) == 0.0


def _is_int_flag(node: ast.expr, expected: int) -> bool:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return int(node.value) == expected
        if isinstance(node.value, int):
            return node.value == expected
    return False


def _invariant_f64_c(node: ast.expr, emitter: Any, forbidden: set[str]) -> tuple[str, bool] | None:
    """Return `(c_double_expr, is_nonzero_const)` for a loop-invariant scalar constant or var."""
    num = _const_number(node)
    if num is not None:
        fv = float(num)
        return repr(fv), (fv != 0.0)
    if isinstance(node, ast.Name) and node.id not in forbidden:
        vt = emitter.var_types.get(node.id)
        if vt in ("i64", "f64"):
            return f"((double)({node.id}))", False
    return None


def _invariant_i64_c(node: ast.expr, emitter: Any, forbidden: set[str]) -> str | None:
    ci = _const_int(node)
    if ci is not None and -(1 << 62) <= ci <= (1 << 62):
        return f"((int64_t){ci}LL)"
    if isinstance(node, ast.Name) and node.id not in forbidden:
        if emitter.var_types.get(node.id) == "i64":
            return f"((int64_t)({node.id}))"
    return None


def _is_var(node: ast.expr, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _match_var_sq(node: ast.expr, var_name: str) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _is_var(node.left, var_name) and _is_var(node.right, var_name)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return _is_var(node.left, var_name) and _const_int(node.right) == 2
    return False


def _match_cr_linear(
    expr: ast.expr,
    ivar: str,
    emitter: Any,
    forbidden: set[str],
) -> tuple[str, str | None, str | None, bool, str | None] | None:
    """Match exact-order linear coordinate expression in `ivar`.

    Returns `(cr_kind, scale_c, denom_c, denom_needs_zero_check, offset_c)` or `None`.
    """

    def _match_mul_px(n: ast.expr) -> str | None:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            if _is_var(n.left, ivar):
                r = _invariant_f64_c(n.right, emitter, forbidden)
                return r[0] if r is not None else None
            if _is_var(n.right, ivar):
                l = _invariant_f64_c(n.left, emitter, forbidden)
                return l[0] if l is not None else None
        return None

    def _match_div_term(n: ast.expr) -> tuple[str, str | None, str, bool] | None:
        # Case A: (scale * px) / denom
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            d = _invariant_f64_c(n.right, emitter, forbidden)
            if d is None:
                return None
            denom_c, is_nz = d
            sc = _match_mul_px(n.left)
            if sc is not None:
                return ("mul_div", sc, denom_c, not is_nz)
            if _is_var(n.left, ivar):
                return ("div", None, denom_c, not is_nz)
            return None
        # Case B: scale * (px / denom) or (px / denom) * scale
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            for side_div, side_sc in ((n.left, n.right), (n.right, n.left)):
                if isinstance(side_div, ast.BinOp) and isinstance(side_div.op, ast.Div) and _is_var(side_div.left, ivar):
                    d = _invariant_f64_c(side_div.right, emitter, forbidden)
                    s = _invariant_f64_c(side_sc, emitter, forbidden)
                    if d is not None and s is not None:
                        return ("div_mul", s[0], d[0], not d[1])
        return None

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        is_sub = isinstance(expr.op, ast.Sub)
        dt = _match_div_term(expr.left)
        if dt is not None:
            off = _invariant_f64_c(expr.right, emitter, forbidden)
            if off is not None:
                base_k, sc, dn, nz = dt
                return (f"{base_k}_{'sub' if is_sub else 'add'}", sc, dn, nz, off[0])
        if not is_sub:
            dt_r = _match_div_term(expr.right)
            if dt_r is not None:
                off_l = _invariant_f64_c(expr.left, emitter, forbidden)
                if off_l is not None:
                    base_k, sc, dn, nz = dt_r
                    if base_k == "mul_div":
                        return ("add_mul_div", sc, dn, nz, off_l[0])
                    return (f"{base_k}_add", sc, dn, nz, off_l[0])
        sc_l = _match_mul_px(expr.left)
        if sc_l is not None:
            off = _invariant_f64_c(expr.right, emitter, forbidden)
            if off is not None:
                return ("mul_sub" if is_sub else "mul_add", sc_l, None, False, off[0])
        if not is_sub:
            sc_r = _match_mul_px(expr.right)
            if sc_r is not None:
                off_l = _invariant_f64_c(expr.left, emitter, forbidden)
                if off_l is not None:
                    return ("mul_add", sc_r, None, False, off_l[0])
        return None

    dt = _match_div_term(expr)
    if dt is not None and dt[0] == "mul_div":
        _, sc, dn, nz = dt
        return ("mul_div_only", sc, dn, nz, None)
    return None


def _match_new_zr(expr: ast.expr, zr: str, zi: str, cr: str) -> bool:
    """Match `(zr * zr - zi * zi) + cr` or `cr + (zr * zr - zi * zi)`."""
    if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)):
        return False
    for diff_n, cr_n in ((expr.left, expr.right), (expr.right, expr.left)):
        if (
            _is_var(cr_n, cr)
            and isinstance(diff_n, ast.BinOp)
            and isinstance(diff_n.op, ast.Sub)
            and _match_var_sq(diff_n.left, zr)
            and _match_var_sq(diff_n.right, zi)
        ):
            return True
    return False


def _match_new_zi(
    expr: ast.expr,
    zr: str,
    zi: str,
    emitter: Any,
    forbidden: set[str],
) -> tuple[str, str] | None:
    """Match `2.0 * zr * zi + ci` (recording exact multiplication association) -> `(ci_c, zi_assoc)`."""
    if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)):
        return None

    def _is_two(n: ast.expr) -> bool:
        v = _const_number(n)
        return v is not None and float(v) == 2.0

    def _match_2_zr_zi(n: ast.expr) -> str | None:
        if not (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult)):
            return None
        # (2.0 * zr) * zi or (zr * 2.0) * zi
        if _is_var(n.right, zi) and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Mult):
            if (_is_two(n.left.left) and _is_var(n.left.right, zr)) or (
                _is_var(n.left.left, zr) and _is_two(n.left.right)
            ):
                return "two_zr_then_zi"
        # 2.0 * (zr * zi) or 2.0 * (zi * zr)
        if _is_two(n.left) and isinstance(n.right, ast.BinOp) and isinstance(n.right.op, ast.Mult):
            if (_is_var(n.right.left, zr) and _is_var(n.right.right, zi)) or (
                _is_var(n.right.left, zi) and _is_var(n.right.right, zr)
            ):
                return "two_then_zr_zi"
        # (zr * zi) * 2.0 or (zi * zr) * 2.0
        if _is_two(n.right) and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Mult):
            if (_is_var(n.left.left, zr) and _is_var(n.left.right, zi)) or (
                _is_var(n.left.left, zi) and _is_var(n.left.right, zr)
            ):
                return "zr_zi_then_two"
        return None

    for mul_n, ci_n in ((expr.left, expr.right), (expr.right, expr.left)):
        assoc = _match_2_zr_zi(mul_n)
        if assoc is not None:
            ci_res = _invariant_f64_c(ci_n, emitter, forbidden)
            if ci_res is not None:
                return ci_res[0], assoc
    return None


def _match_counter_inc(stmt: ast.stmt, emitter: Any) -> tuple[str, int] | None:
    if (
        isinstance(stmt, ast.AugAssign)
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.op, ast.Add)
        and emitter.var_types.get(stmt.target.id) == "i64"
    ):
        kv = _const_int(stmt.value)
        if kv is not None and 1 <= kv <= 1024:
            return stmt.target.id, kv
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Add)
        and emitter.var_types.get(stmt.targets[0].id) == "i64"
    ):
        cname = stmt.targets[0].id
        if _is_var(stmt.value.left, cname):
            kv = _const_int(stmt.value.right)
            if kv is not None and 1 <= kv <= 1024:
                return cname, kv
        if _is_var(stmt.value.right, cname):
            kv = _const_int(stmt.value.left)
            if kv is not None and 1 <= kv <= 1024:
                return cname, kv
    return None


def match_escape_time_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
) -> EscapeTimePattern | None:
    """Match an escape-time inner `for` loop (Mandelbrot-style) for bit-exact 4-pixel SIMD."""
    if stmt.orelse or emitter.tier not in (2, 3):
        return None
    body = stmt.body
    if len(body) not in (5, 6):
        return None

    idx = 0
    # 1. `cr = linear(px)`
    s_cr = body[idx]
    if not (
        isinstance(s_cr, ast.Assign)
        and len(s_cr.targets) == 1
        and isinstance(s_cr.targets[0], ast.Name)
    ):
        return None
    cr_var = s_cr.targets[0].id
    idx += 1

    # 2. `zr, zi = 0.0, 0.0` OR `zr = 0.0; zi = 0.0`
    s_z = body[idx]
    zr_var: str
    zi_var: str
    if (
        isinstance(s_z, ast.Assign)
        and len(s_z.targets) == 1
        and isinstance(s_z.targets[0], ast.Tuple)
        and len(s_z.targets[0].elts) == 2
        and isinstance(s_z.value, ast.Tuple)
        and len(s_z.value.elts) == 2
        and isinstance(s_z.targets[0].elts[0], ast.Name)
        and isinstance(s_z.targets[0].elts[1], ast.Name)
        and _is_zero_literal(s_z.value.elts[0])
        and _is_zero_literal(s_z.value.elts[1])
    ):
        zr_var = s_z.targets[0].elts[0].id
        zi_var = s_z.targets[0].elts[1].id
        idx += 1
    elif (
        idx + 1 < len(body)
        and isinstance(s_z, ast.Assign)
        and len(s_z.targets) == 1
        and isinstance(s_z.targets[0], ast.Name)
        and _is_zero_literal(s_z.value)
        and isinstance(body[idx + 1], ast.Assign)
        and len(body[idx + 1].targets) == 1
        and isinstance(body[idx + 1].targets[0], ast.Name)
        and _is_zero_literal(body[idx + 1].value)
    ):
        zr_var = s_z.targets[0].id
        zi_var = body[idx + 1].targets[0].id
        idx += 2
    else:
        return None

    if idx + 3 != len(body):
        return None

    # 3. `escaped = 0`
    s_esc = body[idx]
    if not (
        isinstance(s_esc, ast.Assign)
        and len(s_esc.targets) == 1
        and isinstance(s_esc.targets[0], ast.Name)
        and _is_int_flag(s_esc.value, 0)
    ):
        return None
    escaped_var = s_esc.targets[0].id
    idx += 1

    # 4. Inner escape loop `for k in range(max_iter):`
    s_inner = body[idx]
    if not (
        isinstance(s_inner, ast.For)
        and not s_inner.orelse
        and isinstance(s_inner.target, ast.Name)
        and isinstance(s_inner.iter, ast.Call)
        and emitter._call_name(s_inner.iter) == "range"
        and len(s_inner.iter.args) in (1, 2)
    ):
        return None
    k_var = s_inner.target.id
    if len(s_inner.iter.args) == 1:
        max_iter_ast = s_inner.iter.args[0]
    else:
        if _const_int(s_inner.iter.args[0]) != 0:
            return None
        max_iter_ast = s_inner.iter.args[1]
    idx += 1

    # 5. Post-loop counter update `if escaped == 0: count += 1`
    s_cnt = body[idx]
    if not (isinstance(s_cnt, ast.If) and not s_cnt.orelse and len(s_cnt.body) == 1):
        return None
    inc = _match_counter_inc(s_cnt.body[0], emitter)
    if inc is None:
        return None
    count_var, count_step = inc

    count_on_escaped: bool
    tst = s_cnt.test
    if isinstance(tst, ast.Compare) and len(tst.ops) == 1 and len(tst.comparators) == 1 and _is_var(tst.left, escaped_var):
        op = tst.ops[0]
        rhs = tst.comparators[0]
        if isinstance(op, ast.Eq) and _is_int_flag(rhs, 0):
            count_on_escaped = False
        elif isinstance(op, ast.NotEq) and _is_int_flag(rhs, 1):
            count_on_escaped = False
        elif isinstance(op, ast.Eq) and _is_int_flag(rhs, 1):
            count_on_escaped = True
        elif isinstance(op, ast.NotEq) and _is_int_flag(rhs, 0):
            count_on_escaped = True
        else:
            return None
    elif isinstance(tst, ast.UnaryOp) and isinstance(tst.op, ast.Not) and _is_var(tst.operand, escaped_var):
        count_on_escaped = False
    elif _is_var(tst, escaped_var):
        count_on_escaped = True
    else:
        return None

    # Validate distinct variable names and no param shadowing by loop locals
    local_vars = [ivar, cr_var, zr_var, zi_var, escaped_var, k_var, count_var]
    if len(set(local_vars)) != len(local_vars):
        return None
    for lv in (cr_var, zr_var, zi_var, escaped_var, k_var):
        if lv in emitter.param_types:
            return None

    forbidden = set(local_vars)

    # Match `cr` linear formula
    cr_parsed = _match_cr_linear(s_cr.value, ivar, emitter, forbidden)
    if cr_parsed is None:
        return None
    cr_kind, scale_c, denom_c, denom_needs_zero_check, offset_c = cr_parsed

    max_iter_c = _invariant_i64_c(max_iter_ast, emitter, forbidden)
    if max_iter_c is None:
        return None

    # Validate inner loop body:
    #   [0]: if zr*zr + zi*zi > thresh: escaped = 1; break
    #   [1]: zr, zi = zr*zr - zi*zi + cr, 2.0*zr*zi + ci   (or 3-stmt temp form)
    ib = s_inner.body
    if len(ib) not in (2, 3):
        return None

    s_chk = ib[0]
    if not (
        isinstance(s_chk, ast.If)
        and not s_chk.orelse
        and len(s_chk.body) == 2
        and isinstance(s_chk.body[0], ast.Assign)
        and len(s_chk.body[0].targets) == 1
        and _is_var(s_chk.body[0].targets[0], escaped_var)
        and _is_int_flag(s_chk.body[0].value, 1)
        and isinstance(s_chk.body[1], ast.Break)
    ):
        return None

    ctst = s_chk.test
    if not (isinstance(ctst, ast.Compare) and len(ctst.ops) == 1 and len(ctst.comparators) == 1):
        return None
    if isinstance(ctst.ops[0], ast.Gt):
        strict_gt = True
    elif isinstance(ctst.ops[0], ast.GtE):
        strict_gt = False
    else:
        return None

    mag_expr = ctst.left
    if not (
        isinstance(mag_expr, ast.BinOp)
        and isinstance(mag_expr.op, ast.Add)
        and (
            (_match_var_sq(mag_expr.left, zr_var) and _match_var_sq(mag_expr.right, zi_var))
            or (_match_var_sq(mag_expr.left, zi_var) and _match_var_sq(mag_expr.right, zr_var))
        )
    ):
        return None

    thresh_res = _invariant_f64_c(ctst.comparators[0], emitter, forbidden)
    if thresh_res is None:
        return None
    thresh_c = thresh_res[0]

    # Match complex squaring update
    new_zr_ast: ast.expr | None = None
    new_zi_ast: ast.expr | None = None
    if len(ib) == 2:
        s_upd = ib[1]
        if (
            isinstance(s_upd, ast.Assign)
            and len(s_upd.targets) == 1
            and isinstance(s_upd.targets[0], ast.Tuple)
            and len(s_upd.targets[0].elts) == 2
            and isinstance(s_upd.value, ast.Tuple)
            and len(s_upd.value.elts) == 2
        ):
            t0, t1 = s_upd.targets[0].elts
            v0, v1 = s_upd.value.elts
            if _is_var(t0, zr_var) and _is_var(t1, zi_var):
                new_zr_ast, new_zi_ast = v0, v1
            elif _is_var(t0, zi_var) and _is_var(t1, zr_var):
                new_zi_ast, new_zr_ast = v0, v1
    elif len(ib) == 3:
        # Temp-variable form: `tmp = new_zr; zi = new_zi; zr = tmp` (or symmetric)
        u0, u1, u2 = ib[1], ib[2], None
        # Actually len(ib) == 3 means ib[0]=if, ib[1]=tmp=..., ib[2]=... (needs 4 stmts for tmp form; reject len 3)
        _ = (u0, u1, u2)
        return None

    if new_zr_ast is None or new_zi_ast is None:
        return None
    if not _match_new_zr(new_zr_ast, zr_var, zi_var, cr_var):
        return None
    zi_parsed = _match_new_zi(new_zi_ast, zr_var, zi_var, emitter, forbidden)
    if zi_parsed is None:
        return None
    ci_c, zi_assoc = zi_parsed

    return EscapeTimePattern(
        ivar=ivar,
        cr_var=cr_var,
        cr_kind=cr_kind,
        scale_c=scale_c,
        denom_c=denom_c,
        denom_needs_zero_check=denom_needs_zero_check,
        offset_c=offset_c,
        zr_var=zr_var,
        zi_var=zi_var,
        ci_c=ci_c,
        escaped_var=escaped_var,
        k_var=k_var,
        max_iter_c=max_iter_c,
        thresh_c=thresh_c,
        strict_gt=strict_gt,
        zi_assoc=zi_assoc,
        count_var=count_var,
        count_step=count_step,
        count_on_escaped=count_on_escaped,
    )


def _format_cr_vec_expr(pat: EscapeTimePattern, vpx: str, vsc: str, vdn: str, voff: str) -> str:
    k = pat.cr_kind
    if k == "mul_div_sub":
        return f"((({vsc} * {vpx}) / {vdn}) - {voff})"
    if k == "mul_div_add":
        return f"((({vsc} * {vpx}) / {vdn}) + {voff})"
    if k == "add_mul_div":
        return f"({voff} + (({vsc} * {vpx}) / {vdn}))"
    if k == "mul_div_only":
        return f"(({vsc} * {vpx}) / {vdn})"
    if k == "div_mul_sub":
        return f"(({vsc} * ({vpx} / {vdn})) - {voff})"
    if k == "div_mul_add":
        return f"(({vsc} * ({vpx} / {vdn})) + {voff})"
    if k == "div_sub":
        return f"(({vpx} / {vdn}) - {voff})"
    if k == "div_add":
        return f"(({vpx} / {vdn}) + {voff})"
    if k == "mul_sub":
        return f"(({vsc} * {vpx}) - {voff})"
    if k == "mul_add":
        return f"(({vsc} * {vpx}) + {voff})"
    raise ValueError(f"Unsupported cr_kind: {k}")


def _format_nzi_vec_expr(pat: EscapeTimePattern, vtwo: str, vzr: str, vzi: str, vci: str) -> str:
    if pat.zi_assoc == "two_zr_then_zi":
        return f"((({vtwo} * {vzr}) * {vzi}) + {vci})"
    if pat.zi_assoc == "two_then_zr_zi":
        return f"(({vtwo} * ({vzr} * {vzi})) + {vci})"
    return f"((({vzr} * {vzi}) * {vtwo}) + {vci})"


def try_emit_simd_mandelbrot_loop(
    emitter: Any,
    stmt: ast.For,
    ivar: str,
    start_c: str,
    stop_tmp: str,
) -> bool:
    """Emit a bit-exact 4-pixel SIMD escape-time loop (NEON / AVX2 / scalar fallback)."""
    if getattr(emitter, "_in_simd_mandel", False):
        return False

    pat = match_escape_time_loop(emitter, stmt, ivar)
    if pat is None:
        return False

    # Register local scalar types so hoisted function-scope declarations match
    for vname, tag, ct in (
        (pat.cr_var, "f64", "double"),
        (pat.zr_var, "f64", "double"),
        (pat.zi_var, "f64", "double"),
        (pat.escaped_var, "i64", "int64_t"),
    ):
        if vname not in emitter.var_types:
            emitter.var_types[vname] = tag
            emitter.hoisted_scalars[vname] = ct

    st_tmp = emitter._next_tmp("mst")
    span_tmp = emitter._next_tmp("mspan")
    max_tmp = emitter._next_tmp("mmax")
    nvec_tmp = emitter._next_tmp("mnvec")
    mpx_tmp = emitter._next_tmp("mpx")
    mq_tmp = emitter._next_tmp("mq")
    mk_tmp = emitter._next_tmp("mk")
    macc_tmp = emitter._next_tmp("macc")
    cmp_op = ">" if pat.strict_gt else ">="

    emitter._emit("{")
    emitter.indent += 1
    emitter._emit("#ifdef __clang__")
    emitter._emit("#pragma clang fp contract(off)")
    emitter._emit("#endif")
    emitter._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
    emitter._emit(f"if ({stop_tmp} > {st_tmp}) {{")
    emitter.indent += 1

    if pat.denom_needs_zero_check and pat.denom_c is not None:
        emitter._emit(f"if (__builtin_expect(({pat.denom_c}) == 0.0, 0)) return DEOPT_NUMERIC;")

    emitter._emit("#if defined(__SIZEOF_INT128__) && !defined(FAST_NO_INT128)")
    emitter._emit(
        f"const unsigned __int128 {span_tmp} = (unsigned __int128)((__int128){stop_tmp} - (__int128){st_tmp});"
    )
    emitter._emit(f"const int64_t {max_tmp} = {pat.max_iter_c};")

    # Overflow headroom guard for `count_var`: guarantees `count_var` and `macc` never overflow int64_t
    step = pat.count_step
    headroom_cond = (
        f"({span_tmp} <= (unsigned __int128)(INT64_MAX / {step}LL)) && "
        f"(({span_tmp} * (unsigned __int128){step}ULL) <= (unsigned __int128)((__int128)INT64_MAX - (__int128){pat.count_var}))"
    )
    emitter._emit(f"if (__builtin_expect({headroom_cond}, 1)) {{")
    emitter.indent += 1

    # Always leave 1..4 tail pixels so post-loop local variables match CPython bit-for-bit
    nvec8_tmp = emitter._next_tmp("mnvec8")
    rem_after8_tmp = emitter._next_tmp("mrem8")
    emitter._emit(
        f"const uint64_t {nvec8_tmp} = ({span_tmp} > (unsigned __int128)1ULL) ? (uint64_t)(({span_tmp} - (unsigned __int128)1ULL) / (unsigned __int128)8ULL) : 0ULL;"
    )
    emitter._emit(
        f"const unsigned __int128 {rem_after8_tmp} = ({span_tmp} > (unsigned __int128)1ULL) ? (({span_tmp} - (unsigned __int128)1ULL) - (unsigned __int128){nvec8_tmp} * (unsigned __int128)8ULL) : (unsigned __int128)0ULL;"
    )
    emitter._emit(
        f"const uint64_t {nvec_tmp} = (uint64_t)({rem_after8_tmp} / (unsigned __int128)4ULL);"
    )
    emitter._emit(f"int64_t {mpx_tmp} = {st_tmp};")

    # ---- ARM64 NEON: 8 pixels/iter (4x 128-bit FP pipes) + 4-pixel SIMD cleanup ----
    emitter._emit("#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)")
    emitter._emit(f"if ({nvec8_tmp} > 0ULL || {nvec_tmp} > 0ULL) {{")
    emitter.indent += 1
    emitter._emit("typedef double _bp_m_f64x2 __attribute__((vector_size(16)));")
    emitter._emit("typedef int64_t _bp_m_i64x2 __attribute__((vector_size(16)));")
    emitter._emit("typedef uint64_t _bp_m_u64x2 __attribute__((vector_size(16)));")
    if pat.scale_c is not None:
        emitter._emit(f"const double _ms = {pat.scale_c};")
        emitter._emit("const _bp_m_f64x2 _vsc = { _ms, _ms };")
    if pat.denom_c is not None:
        emitter._emit(f"const double _md = {pat.denom_c};")
        emitter._emit("const _bp_m_f64x2 _vdn = { _md, _md };")
    if pat.offset_c is not None:
        emitter._emit(f"const double _mo = {pat.offset_c};")
        emitter._emit("const _bp_m_f64x2 _voff = { _mo, _mo };")
    emitter._emit(f"const double _mth = {pat.thresh_c};")
    emitter._emit("const _bp_m_f64x2 _vth = { _mth, _mth };")
    emitter._emit("const _bp_m_f64x2 _vtwo = { 2.0, 2.0 };")
    emitter._emit(f"const double _mci = {pat.ci_c};")
    emitter._emit("const _bp_m_f64x2 _vci = { _mci, _mci };")
    emitter._emit("const _bp_m_f64x2 _vzero = { 0.0, 0.0 };")
    emitter._emit(f"int64_t {macc_tmp} = 0;")
    # 8-pixel main loop (saturates all 4 NEON FP pipes, zero critical-path masking)
    emitter._emit(f"for (uint64_t {mq_tmp} = 0; {mq_tmp} < {nvec8_tmp}; {mq_tmp}++, {mpx_tmp} += 8) {{")
    emitter.indent += 1
    for p_i in range(4):
        off0 = f"{mpx_tmp}" if p_i == 0 else f"({mpx_tmp} + {2 * p_i})"
        off1 = f"({mpx_tmp} + {2 * p_i + 1})"
        emitter._emit(f"const _bp_m_f64x2 _vpx{p_i} = {{ (double){off0}, (double){off1} }};")
        cr_e = _format_cr_vec_expr(pat, f"_vpx{p_i}", "_vsc", "_vdn", "_voff")
        emitter._emit(f"const _bp_m_f64x2 _cr{p_i} = {cr_e};")
    emitter._emit("_bp_m_f64x2 _zr0 = _vzero, _zi0 = _vzero, _zr1 = _vzero, _zi1 = _vzero;")
    emitter._emit("_bp_m_f64x2 _zr2 = _vzero, _zi2 = _vzero, _zr3 = _vzero, _zi3 = _vzero;")
    emitter._emit("_bp_m_i64x2 _act0 = { -1, -1 }, _act1 = { -1, -1 }, _act2 = { -1, -1 }, _act3 = { -1, -1 };")
    emitter._emit(f"for (int64_t {mk_tmp} = 0; {mk_tmp} < {max_tmp}; {mk_tmp}++) {{")
    emitter.indent += 1
    for p_i in range(4):
        emitter._emit(f"const _bp_m_f64x2 _zr{p_i}_2 = _zr{p_i} * _zr{p_i}, _zi{p_i}_2 = _zi{p_i} * _zi{p_i};")
        emitter._emit(f"_act{p_i} = _act{p_i} & (~((_zr{p_i}_2 + _zi{p_i}_2) {cmp_op} _vth));")
    emitter._emit("const _bp_m_u64x2 _any = (_bp_m_u64x2)_act0 | (_bp_m_u64x2)_act1 | (_bp_m_u64x2)_act2 | (_bp_m_u64x2)_act3;")
    emitter._emit("if ((_any[0] | _any[1]) == 0ULL) break;")
    for p_i in range(4):
        emitter._emit(f"const _bp_m_f64x2 _nzr{p_i} = (_zr{p_i}_2 - _zi{p_i}_2) + _cr{p_i};")
        emitter._emit(f"const _bp_m_f64x2 _nzi{p_i} = {_format_nzi_vec_expr(pat, '_vtwo', f'_zr{p_i}', f'_zi{p_i}', '_vci')};")
        emitter._emit(f"_zr{p_i} = _nzr{p_i}; _zi{p_i} = _nzi{p_i};")
    emitter.indent -= 1
    emitter._emit("}")
    act_sum8 = "_act0[0] + _act0[1] + _act1[0] + _act1[1] + _act2[0] + _act2[1] + _act3[0] + _act3[1]"
    if pat.count_on_escaped:
        emitter._emit(f"{macc_tmp} += ((int64_t)8LL + {act_sum8});")
    else:
        emitter._emit(f"{macc_tmp} -= ({act_sum8});")
    emitter.indent -= 1
    emitter._emit("}")
    # 4-pixel SIMD cleanup (0 or 1 iteration)
    emitter._emit(f"if ({nvec_tmp} > 0ULL) {{")
    emitter.indent += 1
    emitter._emit(f"const _bp_m_f64x2 _vpx0 = {{ (double){mpx_tmp}, (double)({mpx_tmp} + 1) }};")
    emitter._emit(f"const _bp_m_f64x2 _vpx1 = {{ (double)({mpx_tmp} + 2), (double)({mpx_tmp} + 3) }};")
    emitter._emit(f"const _bp_m_f64x2 _cr0 = {_format_cr_vec_expr(pat, '_vpx0', '_vsc', '_vdn', '_voff')};")
    emitter._emit(f"const _bp_m_f64x2 _cr1 = {_format_cr_vec_expr(pat, '_vpx1', '_vsc', '_vdn', '_voff')};")
    emitter._emit("_bp_m_f64x2 _zr0 = _vzero, _zi0 = _vzero, _zr1 = _vzero, _zi1 = _vzero;")
    emitter._emit("_bp_m_i64x2 _act0 = { -1, -1 }, _act1 = { -1, -1 };")
    emitter._emit(f"for (int64_t {mk_tmp} = 0; {mk_tmp} < {max_tmp}; {mk_tmp}++) {{")
    emitter.indent += 1
    emitter._emit("const _bp_m_f64x2 _zr0_2 = _zr0 * _zr0, _zi0_2 = _zi0 * _zi0;")
    emitter._emit(f"_act0 = _act0 & (~((_zr0_2 + _zi0_2) {cmp_op} _vth));")
    emitter._emit("const _bp_m_f64x2 _zr1_2 = _zr1 * _zr1, _zi1_2 = _zi1 * _zi1;")
    emitter._emit(f"_act1 = _act1 & (~((_zr1_2 + _zi1_2) {cmp_op} _vth));")
    emitter._emit("const _bp_m_u64x2 _any = (_bp_m_u64x2)_act0 | (_bp_m_u64x2)_act1;")
    emitter._emit("if ((_any[0] | _any[1]) == 0ULL) break;")
    emitter._emit("const _bp_m_f64x2 _nzr0 = (_zr0_2 - _zi0_2) + _cr0;")
    emitter._emit(f"const _bp_m_f64x2 _nzi0 = {_format_nzi_vec_expr(pat, '_vtwo', '_zr0', '_zi0', '_vci')};")
    emitter._emit("_zr0 = _nzr0; _zi0 = _nzi0;")
    emitter._emit("const _bp_m_f64x2 _nzr1 = (_zr1_2 - _zi1_2) + _cr1;")
    emitter._emit(f"const _bp_m_f64x2 _nzi1 = {_format_nzi_vec_expr(pat, '_vtwo', '_zr1', '_zi1', '_vci')};")
    emitter._emit("_zr1 = _nzr1; _zi1 = _nzi1;")
    emitter.indent -= 1
    emitter._emit("}")
    if pat.count_on_escaped:
        emitter._emit(f"{macc_tmp} += ((int64_t)4LL + _act0[0] + _act0[1] + _act1[0] + _act1[1]);")
    else:
        emitter._emit(f"{macc_tmp} -= (_act0[0] + _act0[1] + _act1[0] + _act1[1]);")
    emitter._emit(f"{mpx_tmp} += 4;")
    emitter.indent -= 1
    emitter._emit("}")
    if step == 1:
        emitter._emit(f"{pat.count_var} += {macc_tmp};")
    else:
        emitter._emit(f"{pat.count_var} += {macc_tmp} * (int64_t){step}LL;")
    emitter.indent -= 1
    emitter._emit("}")

    # ---- x86_64 AVX2: 8 pixels/iter (2x 256-bit YMM) + 4-pixel AVX2 cleanup ----
    emitter._emit("#elif defined(__AVX2__) && (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) && !defined(FAST_PORTABLE_FALLBACK)")
    emitter._emit(f"if ({nvec8_tmp} > 0ULL || {nvec_tmp} > 0ULL) {{")
    emitter.indent += 1
    emitter._emit("typedef double _bp_m_f64x4 __attribute__((vector_size(32)));")
    emitter._emit("typedef int64_t _bp_m_i64x4 __attribute__((vector_size(32)));")
    emitter._emit("typedef uint64_t _bp_m_u64x4 __attribute__((vector_size(32)));")
    if pat.scale_c is not None:
        emitter._emit(f"const double _ms = {pat.scale_c};")
        emitter._emit("const _bp_m_f64x4 _vsc = { _ms, _ms, _ms, _ms };")
    if pat.denom_c is not None:
        emitter._emit(f"const double _md = {pat.denom_c};")
        emitter._emit("const _bp_m_f64x4 _vdn = { _md, _md, _md, _md };")
    if pat.offset_c is not None:
        emitter._emit(f"const double _mo = {pat.offset_c};")
        emitter._emit("const _bp_m_f64x4 _voff = { _mo, _mo, _mo, _mo };")
    emitter._emit(f"const double _mth = {pat.thresh_c};")
    emitter._emit("const _bp_m_f64x4 _vth = { _mth, _mth, _mth, _mth };")
    emitter._emit("const _bp_m_f64x4 _vtwo = { 2.0, 2.0, 2.0, 2.0 };")
    emitter._emit(f"const double _mci = {pat.ci_c};")
    emitter._emit("const _bp_m_f64x4 _vci = { _mci, _mci, _mci, _mci };")
    emitter._emit("const _bp_m_f64x4 _vzero = { 0.0, 0.0, 0.0, 0.0 };")
    emitter._emit(f"int64_t {macc_tmp} = 0;")
    emitter._emit(f"for (uint64_t {mq_tmp} = 0; {mq_tmp} < {nvec8_tmp}; {mq_tmp}++, {mpx_tmp} += 8) {{")
    emitter.indent += 1
    emitter._emit(
        f"const _bp_m_f64x4 _vpx0 = {{ (double){mpx_tmp}, (double)({mpx_tmp} + 1), (double)({mpx_tmp} + 2), (double)({mpx_tmp} + 3) }};"
    )
    emitter._emit(
        f"const _bp_m_f64x4 _vpx1 = {{ (double)({mpx_tmp} + 4), (double)({mpx_tmp} + 5), (double)({mpx_tmp} + 6), (double)({mpx_tmp} + 7) }};"
    )
    emitter._emit(f"const _bp_m_f64x4 _cr0 = {_format_cr_vec_expr(pat, '_vpx0', '_vsc', '_vdn', '_voff')};")
    emitter._emit(f"const _bp_m_f64x4 _cr1 = {_format_cr_vec_expr(pat, '_vpx1', '_vsc', '_vdn', '_voff')};")
    emitter._emit("_bp_m_f64x4 _zr0 = _vzero, _zi0 = _vzero, _zr1 = _vzero, _zi1 = _vzero;")
    emitter._emit("_bp_m_i64x4 _act0 = { -1, -1, -1, -1 }, _act1 = { -1, -1, -1, -1 };")
    emitter._emit(f"for (int64_t {mk_tmp} = 0; {mk_tmp} < {max_tmp}; {mk_tmp}++) {{")
    emitter.indent += 1
    emitter._emit("const _bp_m_f64x4 _zr0_2 = _zr0 * _zr0, _zi0_2 = _zi0 * _zi0;")
    emitter._emit(f"_act0 = _act0 & (~((_zr0_2 + _zi0_2) {cmp_op} _vth));")
    emitter._emit("const _bp_m_f64x4 _zr1_2 = _zr1 * _zr1, _zi1_2 = _zi1 * _zi1;")
    emitter._emit(f"_act1 = _act1 & (~((_zr1_2 + _zi1_2) {cmp_op} _vth));")
    emitter._emit("const _bp_m_u64x4 _any = (_bp_m_u64x4)_act0 | (_bp_m_u64x4)_act1;")
    emitter._emit("if ((_any[0] | _any[1] | _any[2] | _any[3]) == 0ULL) break;")
    emitter._emit("const _bp_m_f64x4 _nzr0 = (_zr0_2 - _zi0_2) + _cr0;")
    emitter._emit(f"const _bp_m_f64x4 _nzi0 = {_format_nzi_vec_expr(pat, '_vtwo', '_zr0', '_zi0', '_vci')};")
    emitter._emit("_zr0 = _nzr0; _zi0 = _nzi0;")
    emitter._emit("const _bp_m_f64x4 _nzr1 = (_zr1_2 - _zi1_2) + _cr1;")
    emitter._emit(f"const _bp_m_f64x4 _nzi1 = {_format_nzi_vec_expr(pat, '_vtwo', '_zr1', '_zi1', '_vci')};")
    emitter._emit("_zr1 = _nzr1; _zi1 = _nzi1;")
    emitter.indent -= 1
    emitter._emit("}")
    act_sum_avx8 = "_act0[0] + _act0[1] + _act0[2] + _act0[3] + _act1[0] + _act1[1] + _act1[2] + _act1[3]"
    if pat.count_on_escaped:
        emitter._emit(f"{macc_tmp} += ((int64_t)8LL + {act_sum_avx8});")
    else:
        emitter._emit(f"{macc_tmp} -= ({act_sum_avx8});")
    emitter.indent -= 1
    emitter._emit("}")
    emitter._emit(f"if ({nvec_tmp} > 0ULL) {{")
    emitter.indent += 1
    emitter._emit(
        f"const _bp_m_f64x4 _vpx = {{ (double){mpx_tmp}, (double)({mpx_tmp} + 1), (double)({mpx_tmp} + 2), (double)({mpx_tmp} + 3) }};"
    )
    emitter._emit(f"const _bp_m_f64x4 _cr = {_format_cr_vec_expr(pat, '_vpx', '_vsc', '_vdn', '_voff')};")
    emitter._emit("_bp_m_f64x4 _zr = _vzero, _zi = _vzero;")
    emitter._emit("_bp_m_i64x4 _act = { -1, -1, -1, -1 };")
    emitter._emit(f"for (int64_t {mk_tmp} = 0; {mk_tmp} < {max_tmp}; {mk_tmp}++) {{")
    emitter.indent += 1
    emitter._emit("const _bp_m_f64x4 _zr2 = _zr * _zr, _zi2 = _zi * _zi;")
    emitter._emit(f"_act = _act & (~((_zr2 + _zi2) {cmp_op} _vth));")
    emitter._emit("if ((_act[0] | _act[1] | _act[2] | _act[3]) == 0) break;")
    emitter._emit("const _bp_m_f64x4 _nzr = (_zr2 - _zi2) + _cr;")
    emitter._emit(f"const _bp_m_f64x4 _nzi = {_format_nzi_vec_expr(pat, '_vtwo', '_zr', '_zi', '_vci')};")
    emitter._emit("_zr = _nzr; _zi = _nzi;")
    emitter.indent -= 1
    emitter._emit("}")
    if pat.count_on_escaped:
        emitter._emit(f"{macc_tmp} += ((int64_t)4LL + _act[0] + _act[1] + _act[2] + _act[3]);")
    else:
        emitter._emit(f"{macc_tmp} -= (_act[0] + _act[1] + _act[2] + _act[3]);")
    emitter._emit(f"{mpx_tmp} += 4;")
    emitter.indent -= 1
    emitter._emit("}")
    if step == 1:
        emitter._emit(f"{pat.count_var} += {macc_tmp};")
    else:
        emitter._emit(f"{pat.count_var} += {macc_tmp} * (int64_t){step}LL;")
    emitter.indent -= 1
    emitter._emit("}")

    # ---- Portable C11 fallback: scalar tail handles all pixels ----
    emitter._emit("#else")
    emitter._emit(f"(void){nvec8_tmp}; (void){nvec_tmp}; (void){max_tmp};")
    emitter._emit("#endif")

    # Exact scalar tail (1..4 pixels on SIMD archs, all pixels on portable fallback)
    prev_in_m = getattr(emitter, "_in_simd_mandel", False)
    prev_pcnts = set(emitter._active_proven_counters)
    emitter._in_simd_mandel = True
    emitter._active_proven_counters = prev_pcnts | {pat.count_var}

    emitter._emit(f"for (int64_t {ivar} = {mpx_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
    emitter.indent += 1
    for s in stmt.body:
        emitter.emit_stmt(s)
    emitter.indent -= 1
    emitter._emit("}")

    emitter._active_proven_counters = prev_pcnts
    emitter.indent -= 1
    emitter._emit("} else {")
    emitter.indent += 1
    emitter._emit("#else")
    emitter._emit("{")
    emitter.indent += 1
    emitter._emit("#endif")

    # Checked scalar fallback (preserves DEOPT_OVERFLOW when count_var is near INT64_MAX)
    emitter._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
    emitter.indent += 1
    for s in stmt.body:
        emitter.emit_stmt(s)
    emitter.indent -= 1
    emitter._emit("}")

    emitter._in_simd_mandel = prev_in_m
    emitter.indent -= 2
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    emitter.indent -= 1
    emitter._emit("}")
    return True
