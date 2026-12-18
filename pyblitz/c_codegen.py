"""Multi-tier Python AST -> CPython C-API extension code generator.

Emits a single CPython C extension per compiled function containing:
  - Tier 3 (Elided / High-Confidence): Hoisted entry validation + SoA/contiguous
    restrict buffers + gate-free SIMD inner loop + gate-free inlined helpers.
  - Tier 2 (Gated Speculative): Exact-type entry gates (catching subclasses) +
    per-element checks + checked int64 overflow (__builtin_*_overflow) -> DEOPT.
  - Tier 1 (Conservative Native): Statically-certain loop/dispatch compilation
    using CPython C-API PyNumber_* (preserves bigints, mixed types, subclasses).
  - Tier 0 (CPython Fallback): Original untouched Python function.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Callable

from . import opt_par_pylist, opt_parallel, opt_simd_mandel, opt_simd_math, opt_simd_scan
from .models import CompilationPlan, FunctionStaticFacts, TierSpec
from .opt_affine_lcg import (
    affine_slice_key,
    emit_presized_list_reserve,
    try_emit_affine_hoisted_loop,
    try_emit_presized_unrolled4_append_loop,
    try_emit_vectorized_lcg_loop,
)


def _parse_dict_keys(type_str: str) -> list[str] | None:
    m = re.match(r"^list\[dict\(([^)]+)\)\]$", type_str)
    if not m:
        return None
    return [k.strip() for k in m.group(1).split(",") if k.strip()]


def _c_scalar_type(t: str) -> str:
    if t == "i64":
        return "int64_t"
    if t == "f64":
        return "double"
    return "double"


def _collect_len_aliases(fn_node: ast.FunctionDef, container_params: set[str]) -> dict[str, str]:
    """Find local variables assigned `len(p)` once and never reassigned anywhere in `fn_node`."""
    write_counts: dict[str, int] = {}
    len_candidates: dict[str, str] = {}

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        write_counts[sub.id] = write_counts.get(sub.id, 0) + 1
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "len"
                and len(node.value.args) == 1
                and isinstance(node.value.args[0], ast.Name)
                and node.value.args[0].id in container_params
            ):
                len_candidates[node.targets[0].id] = node.value.args[0].id
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                write_counts[node.target.id] = write_counts.get(node.target.id, 0) + 1
        elif isinstance(node, ast.For):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name):
                    write_counts[sub.id] = write_counts.get(sub.id, 0) + 1

    return {
        var: p
        for var, p in len_candidates.items()
        if write_counts.get(var, 0) == 1 and var not in container_params
    }


def _resolve_bound_container(
    stop_expr: ast.expr,
    container_params: set[str],
    len_aliases: dict[str, str],
) -> str | None:
    if (
        isinstance(stop_expr, ast.Call)
        and isinstance(stop_expr.func, ast.Name)
        and stop_expr.func.id == "len"
        and len(stop_expr.args) == 1
        and isinstance(stop_expr.args[0], ast.Name)
        and stop_expr.args[0].id in container_params
    ):
        return stop_expr.args[0].id
    if isinstance(stop_expr, ast.Name) and stop_expr.id in len_aliases:
        return len_aliases[stop_expr.id]
    return None


def _collect_coindexed_length_guards(
    fn_node: ast.FunctionDef,
    list_params: list[str],
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return (len_aliases, required `(other_param, bound_param)` pairs needing `_len_other >= _len_bound`).

    Instead of forcing all list parameters to have identical lengths (which breaks unequal-length
    kernels like 1D convolution or polynomial evaluation), we only hoist `_len_other >= _len_bound`
    when `other_param[ivar]` is indexed by a `range(..., len(bound_param))` loop variable `ivar`.
    """
    container_set = set(list_params)
    len_aliases = _collect_len_aliases(fn_node, container_set)
    required: set[tuple[str, str]] = set()

    def _walk_stmts(stmts: list[ast.stmt], active_bounds: dict[str, str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                new_bounds = dict(active_bounds)
                if (
                    isinstance(stmt.target, ast.Name)
                    and isinstance(stmt.iter, ast.Call)
                    and isinstance(stmt.iter.func, ast.Name)
                    and stmt.iter.func.id == "range"
                    and len(stmt.iter.args) in (1, 2)
                ):
                    rargs = stmt.iter.args
                    stop_expr = rargs[0] if len(rargs) == 1 else rargs[1]
                    bound_p = _resolve_bound_container(stop_expr, container_set, len_aliases)
                    if bound_p is not None:
                        new_bounds[stmt.target.id] = bound_p
                _walk_stmts(stmt.body, new_bounds)
                _walk_stmts(stmt.orelse, active_bounds)
            elif isinstance(stmt, ast.While):
                _walk_stmts(stmt.body, active_bounds)
                _walk_stmts(stmt.orelse, active_bounds)
            elif isinstance(stmt, ast.If):
                _walk_stmts(stmt.body, active_bounds)
                _walk_stmts(stmt.orelse, active_bounds)
            else:
                if active_bounds:
                    for sub in ast.walk(stmt):
                        if (
                            isinstance(sub, ast.Subscript)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id in container_set
                            and isinstance(sub.slice, ast.Name)
                            and sub.slice.id in active_bounds
                        ):
                            bound_p = active_bounds[sub.slice.id]
                            if sub.value.id != bound_p:
                                required.add((sub.value.id, bound_p))

    _walk_stmts(fn_node.body, {})
    return len_aliases, sorted(required)


class _NativeExprEmitter:
    """Emits C expressions and statements for Tier 2 (checked) and Tier 3 (elided)."""

    def __init__(
        self,
        tier: int,
        param_types: dict[str, str],
        return_type: str,
        helper_names: set[str],
        checked_overflow: bool,
        use_unpacked_buffers: bool,
        simd_pragmas: bool = False,
        parallel_slice_mode: str | None = None,
        hoisted_len_ge: set[tuple[str, str]] | None = None,
        len_aliases: dict[str, str] | None = None,
        use_fast_math: bool | None = None,
        allow_parallel: bool = True,
    ) -> None:
        self.tier = tier
        self.use_fast_math = (tier == 3) if use_fast_math is None else use_fast_math
        self.param_types = param_types
        self.return_type = return_type
        self.helper_names = helper_names
        self.checked_overflow = checked_overflow
        self.use_unpacked_buffers = use_unpacked_buffers
        self.simd_pragmas = simd_pragmas
        self.parallel_slice_mode = parallel_slice_mode
        self.allow_parallel = allow_parallel
        self._outer_loop_sliced = False
        self.hoisted_len_ge: set[tuple[str, str]] = set(hoisted_len_ge or ())
        self.len_aliases: dict[str, str] = dict(len_aliases or {})

        self.var_types: dict[str, str] = {}
        self.hoisted_scalars: dict[str, str] = {}  # local scalar name -> c_type
        self.local_list_vars: dict[str, str] = {}  # var -> elem_type ("f64" | "i64")
        self.nonneg_loop_vars: set[str] = set()
        self.var_bound_list: dict[str, str] = {}  # loop var -> container param p where 0 <= var < _len_p
        self._active_bounded_mod_vars: dict[str, int] = {}  # var -> power-of-2 modulus M (0 <= var < M)
        self._active_proven_counters: set[str] = set()  # var names with proven overflow-free += K
        self.var_range_bounds: dict[str, tuple[str, str]] = {}  # loop var -> (lo_c, hi_c) in active range loop
        self.proven_affine_subscripts: set[tuple[str, str]] = set()  # (container, canonical_affine_key)
        self._active_presized_lists: set[str] = set()  # local_list_vars pre-sized for current loop
        self.iter_dict_map: dict[str, tuple[str, str, list[str]]] = {}  # item_var -> (list_param, idx_var, keys)
        self.iter_scalar_map: dict[str, tuple[str, str, str]] = {}  # item_var -> (list_param, idx_var, elem_type)
        self.tmp_counter = 0
        self.hoisted_file_code: list[str] = []
        self.lines: list[str] = []
        self.indent = 1

        for p, pt in param_types.items():
            self.var_types[p] = pt

    def render_lines(self) -> list[str]:
        """Return hoisted function-scope scalar declarations followed by emitted body lines."""
        decls = [f"    {c_t} {name} = 0;" for name, c_t in self.hoisted_scalars.items()]
        return decls + self.lines

    @staticmethod
    def _const_int_value(node: ast.expr) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
                if isinstance(node.op, ast.USub):
                    return -int(node.operand.value)
                if isinstance(node.op, ast.UAdd):
                    return int(node.operand.value)
        return None

    @staticmethod
    def _const_nonzero_number(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            v = float(node.value)
            return v != 0.0 and (v == v) and abs(v) != float("inf")
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
                v = float(node.operand.value)
                return v != 0.0 and (v == v) and abs(v) != float("inf")
        return False

    @classmethod
    def _match_lcg_mod_rhs(cls, var_name: str, expr: ast.expr) -> tuple[int, int, int] | None:
        """Match `(A * var + B) % M` where M is a power-of-2 constant, A,B >= 0, and (M-1)*A + B <= INT64_MAX."""
        if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod)):
            return None
        m_val = cls._const_int_value(expr.right)
        if m_val is None or m_val <= 0 or (m_val & (m_val - 1)) != 0:
            return None

        lhs = expr.left
        a_val: int | None = None
        b_val: int | None = None

        def _match_mul(node: ast.expr) -> int | None:
            if isinstance(node, ast.Name) and node.id == var_name:
                return 1
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if isinstance(node.left, ast.Name) and node.left.id == var_name:
                    return cls._const_int_value(node.right)
                if isinstance(node.right, ast.Name) and node.right.id == var_name:
                    return cls._const_int_value(node.left)
            return None

        if isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Add):
            ma = _match_mul(lhs.left)
            cb = cls._const_int_value(lhs.right)
            if ma is not None and cb is not None:
                a_val, b_val = ma, cb
            else:
                ma2 = _match_mul(lhs.right)
                cb2 = cls._const_int_value(lhs.left)
                if ma2 is not None and cb2 is not None:
                    a_val, b_val = ma2, cb2
        else:
            ma = _match_mul(lhs)
            if ma is not None:
                a_val, b_val = ma, 0

        if a_val is None or b_val is None or a_val < 0 or b_val < 0:
            return None
        if (m_val - 1) * a_val + b_val > 9223372036854775807:
            return None
        return (a_val, b_val, m_val)

    def _analyze_loop_proofs(
        self,
        body: list[ast.stmt],
        ivar: str,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Analyze a loop body for bounded-modulo power-of-2 recurrences and monotonic counters."""
        writes: dict[str, list[tuple[ast.stmt, bool]]] = {}  # var -> [(stmt, inside_nested_loop)]

        def _collect_writes(stmts: list[ast.stmt], in_nested: bool) -> None:
            for s in stmts:
                if isinstance(s, ast.Assign):
                    for t in s.targets:
                        for sub in ast.walk(t):
                            if isinstance(sub, ast.Name):
                                writes.setdefault(sub.id, []).append((s, in_nested))
                elif isinstance(s, ast.AugAssign):
                    if isinstance(s.target, ast.Name):
                        writes.setdefault(s.target.id, []).append((s, in_nested))
                elif isinstance(s, ast.If):
                    _collect_writes(s.body, in_nested)
                    _collect_writes(s.orelse, in_nested)
                elif isinstance(s, (ast.For, ast.While)):
                    if isinstance(s, ast.For):
                        for sub in ast.walk(s.target):
                            if isinstance(sub, ast.Name):
                                writes.setdefault(sub.id, []).append((s, True))
                    _collect_writes(s.body, True)
                    _collect_writes(s.orelse, True)

        _collect_writes(body, False)

        bounded_mod: dict[str, int] = {}
        proven_counters: dict[str, int] = {}

        for vname, wlist in writes.items():
            if vname == ivar or self.var_types.get(vname) != "i64":
                continue

            # 1. Check bounded power-of-2 LCG/modulo recurrence
            lcg_matches: list[tuple[int, int, int]] = []
            all_lcg = True
            for wstmt, _in_nested in wlist:
                if (
                    isinstance(wstmt, ast.Assign)
                    and len(wstmt.targets) == 1
                    and isinstance(wstmt.targets[0], ast.Name)
                    and wstmt.targets[0].id == vname
                ):
                    m = self._match_lcg_mod_rhs(vname, wstmt.value)
                    if m is not None:
                        lcg_matches.append(m)
                        continue
                all_lcg = False
                break
            if all_lcg and lcg_matches:
                m_max = max(m for _, _, m in lcg_matches)
                if all(((m_max - 1) * a + b) <= 9223372036854775807 for a, b, _ in lcg_matches):
                    bounded_mod[vname] = m_max
                    continue

            # 2. Check monotonic small-constant counter (no nested-loop mutations)
            max_inc = 0
            all_inc = True
            for wstmt, in_nested in wlist:
                if in_nested:
                    all_inc = False
                    break
                if (
                    isinstance(wstmt, ast.AugAssign)
                    and isinstance(wstmt.target, ast.Name)
                    and wstmt.target.id == vname
                    and isinstance(wstmt.op, ast.Add)
                ):
                    kv = self._const_int_value(wstmt.value)
                    if kv is not None and 1 <= kv <= 1024:
                        max_inc += kv
                        continue
                if (
                    isinstance(wstmt, ast.Assign)
                    and len(wstmt.targets) == 1
                    and isinstance(wstmt.targets[0], ast.Name)
                    and wstmt.targets[0].id == vname
                    and isinstance(wstmt.value, ast.BinOp)
                    and isinstance(wstmt.value.op, ast.Add)
                ):
                    if isinstance(wstmt.value.left, ast.Name) and wstmt.value.left.id == vname:
                        kv = self._const_int_value(wstmt.value.right)
                        if kv is not None and 1 <= kv <= 1024:
                            max_inc += kv
                            continue
                    if isinstance(wstmt.value.right, ast.Name) and wstmt.value.right.id == vname:
                        kv = self._const_int_value(wstmt.value.left)
                        if kv is not None and 1 <= kv <= 1024:
                            max_inc += kv
                            continue
                all_inc = False
                break
            if all_inc and max_inc > 0:
                proven_counters[vname] = max_inc

        return bounded_mod, proven_counters

    def _try_emit_int128_proven_range_loop(
        self,
        stmt: ast.For,
        ivar: str,
        start_c: str,
        stop_tmp: str,
    ) -> bool:
        """Emit entry-hoisted `__int128` overflow proof for `acc += i*i` or `acc += i` range loops."""
        if len(stmt.body) != 1:
            return False
        s0 = stmt.body[0]
        acc: str | None = None
        is_sub = False
        rhs: ast.expr | None = None

        if isinstance(s0, ast.AugAssign) and isinstance(s0.target, ast.Name) and isinstance(s0.op, (ast.Add, ast.Sub)):
            acc = s0.target.id
            is_sub = isinstance(s0.op, ast.Sub)
            rhs = s0.value
        elif (
            isinstance(s0, ast.Assign)
            and len(s0.targets) == 1
            and isinstance(s0.targets[0], ast.Name)
            and isinstance(s0.value, ast.BinOp)
            and isinstance(s0.value.op, (ast.Add, ast.Sub))
            and isinstance(s0.value.left, ast.Name)
            and s0.value.left.id == s0.targets[0].id
        ):
            acc = s0.targets[0].id
            is_sub = isinstance(s0.value.op, ast.Sub)
            rhs = s0.value.right

        if acc is None or rhs is None or acc == ivar or self.var_types.get(acc) != "i64":
            return False

        # Classify RHS: sum-of-squares (`i * i` or `i ** 2`) vs linear (`i`)
        kind: str | None = None
        if (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, ast.Mult)
            and isinstance(rhs.left, ast.Name)
            and rhs.left.id == ivar
            and isinstance(rhs.right, ast.Name)
            and rhs.right.id == ivar
        ) or (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, ast.Pow)
            and isinstance(rhs.left, ast.Name)
            and rhs.left.id == ivar
            and self._const_int_value(rhs.right) == 2
        ):
            kind = "sq"
        elif isinstance(rhs, ast.Name) and rhs.id == ivar:
            kind = "lin"
        else:
            return False

        st_tmp = self._next_tmp("st")
        cnt_tmp = self._next_tmp("cnt")
        a0_tmp = self._next_tmp("a0")
        a1_tmp = self._next_tmp("a1")
        abs0_tmp = self._next_tmp("abs0")
        abs1_tmp = self._next_tmp("abs1")
        m_tmp = self._next_tmp("m")
        acc_tmp = self._next_tmp("acc")
        op_s = "-=" if is_sub else "+="

        self._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
        self._emit(f"if ({stop_tmp} > {st_tmp}) {{")
        self.indent += 1
        self._emit("#if defined(__SIZEOF_INT128__) && !defined(FAST_NO_INT128)")
        self._emit(f"const unsigned __int128 {cnt_tmp} = (unsigned __int128)((__int128){stop_tmp} - (__int128){st_tmp});")
        self._emit(f"const __int128 {a0_tmp} = (__int128){st_tmp};")
        self._emit(f"const __int128 {a1_tmp} = (__int128){stop_tmp} - 1;")
        self._emit(f"const unsigned __int128 {abs0_tmp} = ({a0_tmp} < 0) ? (unsigned __int128)(-{a0_tmp}) : (unsigned __int128){a0_tmp};")
        self._emit(f"const unsigned __int128 {abs1_tmp} = ({a1_tmp} < 0) ? (unsigned __int128)(-{a1_tmp}) : (unsigned __int128){a1_tmp};")
        self._emit(f"const unsigned __int128 {m_tmp} = ({abs0_tmp} > {abs1_tmp}) ? {abs0_tmp} : {abs1_tmp};")

        if kind == "sq":
            hr_tmp = self._next_tmp("hr")
            if is_sub:
                self._emit(f"const unsigned __int128 {hr_tmp} = (unsigned __int128)((__int128){acc} - (__int128)INT64_MIN);")
            else:
                self._emit(f"const unsigned __int128 {hr_tmp} = (unsigned __int128)((__int128)INT64_MAX - (__int128){acc});")
            self._emit(
                f"if (__builtin_expect({m_tmp} <= (unsigned __int128)3037000499ULL && ({cnt_tmp} * ({m_tmp} * {m_tmp})) <= {hr_tmp}, 1)) {{"
            )
            self.indent += 1
            self._emit(f"int64_t {acc_tmp} = {acc};")
            self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
            self.indent += 1
            self._emit(f"{acc_tmp} {op_s} ({ivar} * {ivar});")
            self.indent -= 1
            self._emit("}")
            self._emit(f"{acc} = {acc_tmp};")
            self.indent -= 1
            self._emit("} else {")
            self.indent += 1
            self._emit("#else")
            self._emit("{")
            self.indent += 1
            self._emit("#endif")
            self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
            self.indent += 1
            sq_tmp = self._next_tmp("sq")
            self._emit(f"int64_t {sq_tmp};")
            self._emit(f"if (__builtin_mul_overflow({ivar}, {ivar}, &{sq_tmp})) return DEOPT_OVERFLOW;")
            ov_fn = "__builtin_sub_overflow" if is_sub else "__builtin_add_overflow"
            self._emit(f"if ({ov_fn}({acc}, {sq_tmp}, &{acc})) return DEOPT_OVERFLOW;")
            self.indent -= 1
            self._emit("}")
            self.indent -= 2
            self._emit("}")
        else:
            # Linear sum: acc += i or acc -= i (check BOTH upper & lower headroom since i may change sign)
            up_tmp = self._next_tmp("up")
            dn_tmp = self._next_tmp("dn")
            md_tmp = self._next_tmp("md")
            self._emit(f"const unsigned __int128 {up_tmp} = (unsigned __int128)((__int128)INT64_MAX - (__int128){acc});")
            self._emit(f"const unsigned __int128 {dn_tmp} = (unsigned __int128)((__int128){acc} - (__int128)INT64_MIN);")
            self._emit(f"const unsigned __int128 {md_tmp} = {cnt_tmp} * {m_tmp};")
            self._emit(f"if (__builtin_expect({md_tmp} <= {up_tmp} && {md_tmp} <= {dn_tmp}, 1)) {{")
            self.indent += 1
            self._emit(f"int64_t {acc_tmp} = {acc};")
            self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
            self.indent += 1
            self._emit(f"{acc_tmp} {op_s} {ivar};")
            self.indent -= 1
            self._emit("}")
            self._emit(f"{acc} = {acc_tmp};")
            self.indent -= 1
            self._emit("} else {")
            self.indent += 1
            self._emit("#else")
            self._emit("{")
            self.indent += 1
            self._emit("#endif")
            self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
            self.indent += 1
            ov_fn = "__builtin_sub_overflow" if is_sub else "__builtin_add_overflow"
            self._emit(f"if ({ov_fn}({acc}, {ivar}, &{acc})) return DEOPT_OVERFLOW;")
            self.indent -= 1
            self._emit("}")
            self.indent -= 2
            self._emit("}")

        self.indent -= 1
        self._emit("}")
        return True

    def _try_emit_tier3_unrolled4_list_reduction(
        self,
        stmt: ast.For,
        ivar: str,
        start_is_zero: bool,
        stop_tmp: str,
    ) -> bool:
        """Emit 4-way unrolled, guard-coalesced, prefetched loop for Tier 3 single-pass boxed list[float] reductions."""
        if not (self.tier == 3 and not self.use_unpacked_buffers and start_is_zero):
            return False
        if len(stmt.body) != 1:
            return False
        s0 = stmt.body[0]
        if not (
            isinstance(s0, ast.AugAssign)
            and isinstance(s0.target, ast.Name)
            and isinstance(s0.op, ast.Add)
        ):
            return False
        acc = s0.target.id
        if acc == ivar or self.var_types.get(acc) != "f64":
            return False

        # Collect all list[f64] subscripts in RHS; every subscript must be `p[ivar]`
        list_params: list[str] = []
        seen_params: set[str] = set()
        for sub in ast.walk(s0.value):
            if isinstance(sub, ast.Name) and sub.id == acc:
                return False
            if isinstance(sub, ast.Subscript):
                if not (
                    isinstance(sub.value, ast.Name)
                    and self.var_types.get(sub.value.id) == "list[f64]"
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

        # Emit RHS as a pure expression over `_buf_<p>[<ivar>]` via a temporary sub-emitter
        # (bounds checks are hoisted right below at lines 572-573 for every `p in list_params`).
        sub_em = _NativeExprEmitter(
            tier=3,
            param_types=self.param_types,
            return_type=self.return_type,
            helper_names=self.helper_names,
            checked_overflow=False,
            use_unpacked_buffers=True,
            hoisted_len_ge={(p, list_params[0]) for p in list_params[1:]},
        )
        sub_em.var_types.update(self.var_types)
        sub_em.nonneg_loop_vars.add(ivar)
        sub_em.var_bound_list[ivar] = list_params[0]
        try:
            rhs_tpl, _ = sub_em.emit_expr(s0.value)
        except Exception:
            return False
        if sub_em.lines:
            return False  # Only apply to pure single-expression reductions

        # Entry bounds check (guards against stop > len(list) with a single branch)
        for p in list_params:
            self._emit(f"if (__builtin_expect({stop_tmp} > _len_{p}, 0)) return DEOPT_LENGTH;")

        acc0 = self._next_tmp("uacc0")
        acc1 = self._next_tmp("uacc1")
        acc2 = self._next_tmp("uacc2")
        acc3 = self._next_tmp("uacc3")
        npf_tmp = self._next_tmp("npf")

        # Hoist ob_item pointers into restrict locals so clang avoids reloading list->ob_item each iteration
        item_ptrs: dict[str, str] = {}
        for p in list_params:
            ip = self._next_tmp(f"items_{p}")
            item_ptrs[p] = ip
            self._emit(f"PyObject *const *restrict {ip} = ((PyListObject *){p})->ob_item;")

        par_done_var = (
            opt_par_pylist.try_emit_parallel_pylist_reduction(
                self,
                s0.value,
                rhs_tpl,
                acc,
                ivar,
                stop_tmp,
                list_params,
                item_ptrs,
            )
            if self.allow_parallel
            else None
        )
        if par_done_var is not None:
            self._emit(f"if (!{par_done_var}) {{")
            self.indent += 1

        self._emit(f"double {acc0} = 0.0, {acc1} = 0.0, {acc2} = 0.0, {acc3} = 0.0;")
        self._emit(f"int64_t {ivar} = 0;")
        self._emit(f"const int64_t {npf_tmp} = ({stop_tmp} > 19) ? ({stop_tmp} - 19) : 0;")

        # Main 4-way unrolled leaf loop (ZERO calls inside loop -> zero register spills!).
        # On any non-float element (e.g. mixed int/float or trap), break straight to checked scalar tail.
        self._emit(f"for (; {ivar} < {npf_tmp}; {ivar} += 4) {{")
        self.indent += 1
        for p in list_params:
            self._emit(f"__builtin_prefetch({item_ptrs[p]}[{ivar} + 16], 0, 0);")
        obj_vars: dict[str, list[str]] = {}
        guard_terms: list[str] = []
        for p in list_params:
            p_objs = [self._next_tmp(f"o_{p}_{lane}") for lane in range(4)]
            obj_vars[p] = p_objs
            ip = item_ptrs[p]
            self._emit(
                f"PyObject *{p_objs[0]} = {ip}[{ivar}], "
                f"*{p_objs[1]} = {ip}[{ivar} + 1], "
                f"*{p_objs[2]} = {ip}[{ivar} + 2], "
                f"*{p_objs[3]} = {ip}[{ivar} + 3];"
            )
            for ov in p_objs:
                guard_terms.append(f"PyFloat_CheckExact({ov})")
        self._emit(f"if (__builtin_expect(!({' & '.join(guard_terms)}), 0)) break;")
        acc_names = [acc0, acc1, acc2, acc3]
        for lane in range(4):
            lane_expr = rhs_tpl
            for p in list_params:
                lane_expr = lane_expr.replace(f"_buf_{p}[{ivar}]", f"PyFloat_AS_DOUBLE({obj_vars[p][lane]})")
            if lane > 0:
                lane_expr = re.sub(rf"\b{re.escape(ivar)}\b", f"({ivar} + {lane})", lane_expr)
            self._emit(f"{acc_names[lane]} += {lane_expr};")
        self.indent -= 1
        self._emit("}")
        self._emit(f"{acc} += ({acc0} + {acc1}) + ({acc2} + {acc3});")

        # Checked scalar tail loop (handles remaining elements <= 19 OR any mixed int/trap fallback from `break`)
        self._emit(f"for (; {ivar} < {stop_tmp}; {ivar}++) {{")
        self.indent += 1
        tail_expr = rhs_tpl
        for p in list_params:
            vt = self._next_tmp(f"tv_{p}")
            st = self._next_tmp(f"tst_{p}")
            self._emit(f"double {vt}; ExecStatus {st} = _pyblitz_unbox_f64_slow({item_ptrs[p]}[{ivar}], &{vt});")
            self._emit(f"if (__builtin_expect({st} != EXEC_OK, 0)) return {st};")
            tail_expr = tail_expr.replace(f"_buf_{p}[{ivar}]", vt)
        self._emit(f"{acc} += {tail_expr};")
        self.indent -= 1
        self._emit("}")
        if par_done_var is not None:
            self.indent -= 1
            self._emit("}")
        return True

    def _is_known_nonneg_index(self, node: ast.expr) -> bool:
        cval = self._const_int_value(node)
        if cval is not None:
            return cval >= 0
        if isinstance(node, ast.Name):
            return node.id in self.nonneg_loop_vars
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._is_known_nonneg_index(node.left) and self._is_known_nonneg_index(node.right)
        return False

    def _is_proven_in_bounds(self, container_var: str, node: ast.expr) -> bool:
        """True iff `node` is statically proven to satisfy `0 <= node < _len_{container_var}`."""
        if self.tier == 3 and self.proven_affine_subscripts:
            akey = affine_slice_key(node)
            if akey is not None and (container_var, akey) in self.proven_affine_subscripts:
                return True
        if not isinstance(node, ast.Name) or node.id not in self.nonneg_loop_vars:
            return False
        bound_p = self.var_bound_list.get(node.id)
        if bound_p is None:
            return False
        return bound_p == container_var or (container_var, bound_p) in self.hoisted_len_ge

    def _next_tmp(self, prefix: str = "t") -> str:
        self.tmp_counter += 1
        return f"__{prefix}_{self.tmp_counter}"

    def _emit(self, line: str) -> None:
        self.lines.append("    " * self.indent + line)

    def _infer_expr_type(self, node: ast.expr) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                return "f64"
            if isinstance(node.value, int):
                return "i64"
        if isinstance(node, ast.Name):
            return self.var_types.get(node.id, "f64")
        if isinstance(node, ast.UnaryOp):
            return self._infer_expr_type(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                return "f64"
            lt = self._infer_expr_type(node.left)
            rt = self._infer_expr_type(node.right)
            if lt == "f64" or rt == "f64":
                return "f64"
            return "i64"
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name):
                v = node.value.id
                if v in self.iter_dict_map:
                    return "f64"
                pt = self.var_types.get(v, "")
                if pt == "list[f64]":
                    return "f64"
                if pt == "list[i64]":
                    return "i64"
        if isinstance(node, ast.Call):
            cname = self._call_name(node)
            if cname == "len":
                return "i64"
            if cname in (
                "sqrt",
                "sin",
                "cos",
                "exp",
                "log",
                "fabs",
                "math.sqrt",
                "math.sin",
                "math.cos",
                "math.exp",
                "math.log",
                "math.fabs",
                "float",
            ):
                return "f64"
            if cname in ("int", "ord"):
                return "i64"
            if cname == "abs" and node.args:
                return self._infer_expr_type(node.args[0])
            if cname in ("min", "max") and len(node.args) == 2:
                at = self._infer_expr_type(node.args[0])
                bt = self._infer_expr_type(node.args[1])
                return "f64" if (at == "f64" or bt == "f64") else "i64"
            if cname in self.helper_names:
                return "f64"
        return "f64"

    @staticmethod
    def _call_name(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            return f"{node.func.value.id}.{node.func.attr}"
        return None

    def emit_expr(self, node: ast.expr) -> tuple[str, str]:
        """Emit any preliminary checks and return (c_expr, c_type_tag)."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("1" if node.value else "0"), "i64"
            if isinstance(node.value, int):
                return f"((int64_t){node.value}LL)", "i64"
            if isinstance(node.value, float):
                return repr(float(node.value)), "f64"
            if isinstance(node.value, str) and len(node.value) == 1 and ord(node.value) < 128:
                return f"((int64_t){ord(node.value)}LL)", "i64"
            raise ValueError(f"Unsupported constant: {node.value!r}")

        if isinstance(node, ast.Name):
            return node.id, self.var_types.get(node.id, "f64")

        if isinstance(node, ast.UnaryOp):
            val, vtype = self.emit_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return f"(!({val}))", "i64"
            if isinstance(node.op, ast.USub):
                if vtype == "i64" and self.checked_overflow:
                    tmp = self._next_tmp("neg")
                    self._emit(f"int64_t {tmp};")
                    self._emit(
                        f"if (__builtin_sub_overflow((int64_t)0, {val}, &{tmp})) return DEOPT_OVERFLOW;"
                    )
                    return tmp, "i64"
                return f"(-({val}))", vtype
            if isinstance(node.op, ast.UAdd):
                return f"(+({val}))", vtype
            raise ValueError(f"Unsupported unary op: {ast.dump(node.op)}")

        if isinstance(node, ast.BinOp):
            lval, lt = self.emit_expr(node.left)
            rval, rt = self.emit_expr(node.right)
            if isinstance(node.op, ast.Div):
                if self.tier == 2 and not self._const_nonzero_number(node.right):
                    dtmp = self._next_tmp("den")
                    self._emit(f"double {dtmp} = (double)({rval});")
                    self._emit(f"if (__builtin_expect({dtmp} == 0.0, 0)) return DEOPT_NUMERIC;")
                    return f"((double)({lval}) / {dtmp})", "f64"
                return f"((double)({lval}) / (double)({rval}))", "f64"

            is_float = lt == "f64" or rt == "f64"
            if is_float:
                if isinstance(node.op, ast.Add):
                    return f"((double)({lval}) + (double)({rval}))", "f64"
                if isinstance(node.op, ast.Sub):
                    return f"((double)({lval}) - (double)({rval}))", "f64"
                if isinstance(node.op, ast.Mult):
                    return f"((double)({lval}) * (double)({rval}))", "f64"
                if isinstance(node.op, ast.Pow):
                    if self.tier == 2:
                        btmp = self._next_tmp("pb")
                        etmp = self._next_tmp("pe")
                        rtmp = self._next_tmp("pr")
                        self._emit(f"double {btmp} = (double)({lval}); double {etmp} = (double)({rval});")
                        self._emit(
                            f"if (__builtin_expect(({btmp} == 0.0 && {etmp} < 0.0) || ({btmp} < 0.0 && floor({etmp}) != {etmp}), 0)) return DEOPT_NUMERIC;"
                        )
                        self._emit(f"double {rtmp} = pow({btmp}, {etmp});")
                        self._emit(
                            f"if (__builtin_expect(isinf({rtmp}) && isfinite({btmp}) && isfinite({etmp}), 0)) return DEOPT_NUMERIC;"
                        )
                        return rtmp, "f64"
                    return f"pow((double)({lval}), (double)({rval}))", "f64"
                if isinstance(node.op, ast.FloorDiv):
                    if self.tier == 2:
                        dtmp = self._next_tmp("fden")
                        self._emit(f"double {dtmp} = (double)({rval});")
                        self._emit(f"if (__builtin_expect({dtmp} == 0.0, 0)) return DEOPT_NUMERIC;")
                        return f"floor((double)({lval}) / {dtmp})", "f64"
                    return f"floor((double)({lval}) / (double)({rval}))", "f64"
                if isinstance(node.op, ast.Mod):
                    atmp = self._next_tmp("fma")
                    btmp = self._next_tmp("fmb")
                    rtmp = self._next_tmp("fmr")
                    self._emit(f"double {atmp} = (double)({lval}); double {btmp} = (double)({rval});")
                    if self.tier == 2:
                        self._emit(f"if (__builtin_expect({btmp} == 0.0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"double {rtmp} = fmod({atmp}, {btmp});")
                    self._emit(f"if ({rtmp} != 0.0 && (({rtmp} < 0.0) != ({btmp} < 0.0))) {rtmp} += {btmp};")
                    return rtmp, "f64"
                raise ValueError(f"Unsupported float BinOp: {ast.dump(node.op)}")

            # Integer arithmetic (i64)
            if self.checked_overflow:
                tmp = self._next_tmp("i64")
                self._emit(f"int64_t {tmp};")
                if isinstance(node.op, ast.Add):
                    self._emit(
                        f"if (__builtin_add_overflow((int64_t)({lval}), (int64_t)({rval}), &{tmp})) return DEOPT_OVERFLOW;"
                    )
                    return tmp, "i64"
                if isinstance(node.op, ast.Sub):
                    self._emit(
                        f"if (__builtin_sub_overflow((int64_t)({lval}), (int64_t)({rval}), &{tmp})) return DEOPT_OVERFLOW;"
                    )
                    return tmp, "i64"
                if isinstance(node.op, ast.Mult):
                    self._emit(
                        f"if (__builtin_mul_overflow((int64_t)({lval}), (int64_t)({rval}), &{tmp})) return DEOPT_OVERFLOW;"
                    )
                    return tmp, "i64"
                if isinstance(node.op, ast.Pow):
                    pst = self._next_tmp("pst")
                    self._emit(
                        f"ExecStatus {pst} = _pyblitz_ipow_checked((int64_t)({lval}), (int64_t)({rval}), &{tmp});"
                    )
                    self._emit(f"if (__builtin_expect({pst} != EXEC_OK, 0)) return {pst};")
                    return tmp, "i64"
                if isinstance(node.op, ast.FloorDiv):
                    la = self._next_tmp("fda")
                    rb = self._next_tmp("fdb")
                    rem = self._next_tmp("fdr")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} == 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"if (__builtin_expect({la} == INT64_MIN && {rb} == -1, 0)) return DEOPT_OVERFLOW;")
                    self._emit(f"{tmp} = {la} / {rb}; int64_t {rem} = {la} % {rb};")
                    self._emit(f"if ({rem} != 0 && (({rem} < 0) != ({rb} < 0))) {tmp} -= 1;")
                    return tmp, "i64"
                if isinstance(node.op, ast.Mod):
                    la = self._next_tmp("mda")
                    rb = self._next_tmp("mdb")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} == 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"if (__builtin_expect({la} == INT64_MIN && {rb} == -1, 0)) {{ {tmp} = 0; }} else {{ {tmp} = {la} % {rb}; if ({tmp} != 0 && (({tmp} < 0) != ({rb} < 0))) {tmp} += {rb}; }}")
                    return tmp, "i64"
                if isinstance(node.op, ast.BitAnd):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) & (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.BitOr):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) | (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.BitXor):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) ^ (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.LShift):
                    la = self._next_tmp("lsa")
                    rb = self._next_tmp("lsb")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} < 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"if ({la} == 0) {{ {tmp} = 0; }}")
                    self._emit(
                        f"else if (__builtin_expect({la} < 0 || {rb} >= 63 || ((uint64_t){la} > ((uint64_t)INT64_MAX >> (unsigned){rb})), 0)) return DEOPT_OVERFLOW;"
                    )
                    self._emit(f"else {{ {tmp} = (int64_t)((uint64_t){la} << (unsigned){rb}); }}")
                    return tmp, "i64"
                if isinstance(node.op, ast.RShift):
                    la = self._next_tmp("rsa")
                    rb = self._next_tmp("rsb")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} < 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"if ({rb} >= 63) {{ {tmp} = ({la} < 0) ? -1 : 0; }}")
                    self._emit(
                        f"else {{ {tmp} = ({la} >= 0) ? (int64_t)((uint64_t){la} >> (unsigned){rb}) : ~((int64_t)((uint64_t)(~{la}) >> (unsigned){rb})); }}"
                    )
                    return tmp, "i64"
            else:
                if isinstance(node.op, ast.Add):
                    return f"((int64_t)({lval}) + (int64_t)({rval}))", "i64"
                if isinstance(node.op, ast.Sub):
                    return f"((int64_t)({lval}) - (int64_t)({rval}))", "i64"
                if isinstance(node.op, ast.Mult):
                    return f"((int64_t)({lval}) * (int64_t)({rval}))", "i64"
                if isinstance(node.op, ast.Pow):
                    etmp = self._next_tmp("pe")
                    self._emit(f"int64_t {etmp} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({etmp} < 0, 0)) return DEOPT_NUMERIC;")
                    return f"_pyblitz_ipow_fast((int64_t)({lval}), {etmp})", "i64"
                if isinstance(node.op, ast.FloorDiv):
                    la = self._next_tmp("fda")
                    rb = self._next_tmp("fdb")
                    q = self._next_tmp("fdq")
                    rem = self._next_tmp("fdr")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"int64_t {q} = {la} / {rb}; int64_t {rem} = {la} % {rb};")
                    self._emit(f"if ({rem} != 0 && (({rem} < 0) != ({rb} < 0))) {q} -= 1;")
                    return q, "i64"
                if isinstance(node.op, ast.Mod):
                    la = self._next_tmp("mda")
                    rb = self._next_tmp("mdb")
                    rem = self._next_tmp("mdr")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"int64_t {rem} = {la} % {rb};")
                    self._emit(f"if ({rem} != 0 && (({rem} < 0) != ({rb} < 0))) {rem} += {rb};")
                    return rem, "i64"
                if isinstance(node.op, ast.BitAnd):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) & (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.BitOr):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) | (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.BitXor):
                    return f"((int64_t)((uint64_t)(int64_t)({lval}) ^ (uint64_t)(int64_t)({rval})))", "i64"
                if isinstance(node.op, ast.LShift):
                    la = self._next_tmp("lsa")
                    rb = self._next_tmp("lsb")
                    tmp = self._next_tmp("lsv")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} < 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(f"int64_t {tmp} = ({rb} < 63 && {la} >= 0) ? (int64_t)((uint64_t){la} << (unsigned){rb}) : 0;")
                    return tmp, "i64"
                if isinstance(node.op, ast.RShift):
                    la = self._next_tmp("rsa")
                    rb = self._next_tmp("rsb")
                    tmp = self._next_tmp("rsv")
                    self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                    self._emit(f"if (__builtin_expect({rb} < 0, 0)) return DEOPT_NUMERIC;")
                    self._emit(
                        f"int64_t {tmp} = ({rb} >= 63) ? (({la} < 0) ? -1 : 0) : (({la} >= 0) ? (int64_t)((uint64_t){la} >> (unsigned){rb}) : ~((int64_t)((uint64_t)(~{la}) >> (unsigned){rb})));"
                    )
                    return tmp, "i64"
            raise ValueError(f"Unsupported int BinOp: {ast.dump(node.op)}")

        if isinstance(node, ast.BoolOp):
            if len(node.values) == 1:
                v, _ = self.emit_expr(node.values[0])
                return f"((int64_t)(({v}) != 0))", "i64"
            is_and = isinstance(node.op, ast.And)
            bo_tmp = self._next_tmp("bo")
            v0, _ = self.emit_expr(node.values[0])
            self._emit(f"int64_t {bo_tmp} = (({v0}) != 0) ? 1 : 0;")
            for v_node in node.values[1:]:
                guard = bo_tmp if is_and else f"!{bo_tmp}"
                self._emit(f"if ({guard}) {{")
                self.indent += 1
                vi, _ = self.emit_expr(v_node)
                self._emit(f"{bo_tmp} = (({vi}) != 0) ? 1 : 0;")
                self.indent -= 1
                self._emit("}")
            return bo_tmp, "i64"

        if isinstance(node, ast.Compare):
            op_map = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }
            if len(node.ops) == 1 and len(node.comparators) == 1:
                # Fast exact integer divisibility: (a % b) == 0 / != 0 (or 0 == a % b).
                # In both C and Python, (a % b == 0) iff b divides a (no sign-fixup needed).
                if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    mod_node: ast.BinOp | None = None
                    if (
                        isinstance(node.left, ast.BinOp)
                        and isinstance(node.left.op, ast.Mod)
                        and self._const_int_value(node.comparators[0]) == 0
                    ):
                        mod_node = node.left
                    elif (
                        isinstance(node.comparators[0], ast.BinOp)
                        and isinstance(node.comparators[0].op, ast.Mod)
                        and self._const_int_value(node.left) == 0
                    ):
                        mod_node = node.comparators[0]
                    if (
                        mod_node is not None
                        and self._infer_expr_type(mod_node.left) == "i64"
                        and self._infer_expr_type(mod_node.right) == "i64"
                    ):
                        lval, lt = self.emit_expr(mod_node.left)
                        rval, rt = self.emit_expr(mod_node.right)
                        cmp_s = "==" if isinstance(node.ops[0], ast.Eq) else "!="
                        if lt == "i64" and rt == "i64":
                            const_r = self._const_int_value(mod_node.right)
                            if const_r is not None and -9223372036854775807 <= const_r <= 9223372036854775807:
                                if const_r == 0:
                                    self._emit("return DEOPT_NUMERIC;")
                                    return "0", "i64"
                                if 1 <= const_r <= (1 << 62) and (const_r & (const_r - 1)) == 0:
                                    return f"((((int64_t)({lval})) & (int64_t){const_r - 1}LL) {cmp_s} 0)", "i64"
                                if const_r == -1:
                                    return ("1" if cmp_s == "==" else "0"), "i64"
                                return f"((((int64_t)({lval})) % (int64_t){const_r}LL) {cmp_s} 0)", "i64"
                            la = self._next_tmp("dva")
                            rb = self._next_tmp("dvb")
                            rem = self._next_tmp("dvr")
                            self._emit(f"int64_t {la} = (int64_t)({lval}); int64_t {rb} = (int64_t)({rval});")
                            self._emit(f"if (__builtin_expect({rb} == 0, 0)) return DEOPT_NUMERIC;")
                            self._emit(
                                f"int64_t {rem} = __builtin_expect(({la} | {rb}) >= 0, 1) ? (int64_t)((uint64_t){la} % (uint64_t){rb}) : _pyblitz_mod_zero_slow({la}, {rb});"
                            )
                            return f"({rem} {cmp_s} 0)", "i64"
                        atmp = self._next_tmp("fma")
                        btmp = self._next_tmp("fmb")
                        self._emit(f"double {atmp} = (double)({lval}); double {btmp} = (double)({rval});")
                        if self.tier == 2:
                            self._emit(f"if (__builtin_expect({btmp} == 0.0, 0)) return DEOPT_NUMERIC;")
                        return f"(fmod({atmp}, {btmp}) {cmp_s} 0.0)", "i64"

                lval, _ = self.emit_expr(node.left)
                rval, _ = self.emit_expr(node.comparators[0])
                op_s = op_map[type(node.ops[0])]
                return f"(({lval}) {op_s} ({rval}))", "i64"
            # Chained comparison: evaluate each intermediate operand once
            cur_val, cur_t = self.emit_expr(node.left)
            parts: list[str] = []
            for idx_op, (op, comp) in enumerate(zip(node.ops, node.comparators)):
                nxt_val, nxt_t = self.emit_expr(comp)
                if idx_op < len(node.ops) - 1:
                    tmp_m = self._next_tmp("cmp")
                    self._emit(f"{_c_scalar_type(nxt_t)} {tmp_m} = ({_c_scalar_type(nxt_t)})({nxt_val});")
                    nxt_val = tmp_m
                parts.append(f"(({cur_val}) {op_map[type(op)]} ({nxt_val}))")
                cur_val, cur_t = nxt_val, nxt_t
            return f"({' && '.join(parts)})", "i64"

        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name):
                var = node.value.id
                # Dict-as-struct field access: p["x"]
                if (
                    var in self.iter_dict_map
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                ):
                    list_param, idx_var, _keys = self.iter_dict_map[var]
                    key = node.slice.value
                    if self.use_unpacked_buffers:
                        # Tier 3: SoA direct restrict array load (zero hashing, SIMD-ready!)
                        return f"_soa_{list_param}_{key}[{idx_var}]", "f64"
                    else:
                        # Tier 2: Gated PyDict_GetItem + exact float/int check
                        tmp_obj = self._next_tmp("dobj")
                        tmp_val = self._next_tmp("dval")
                        self._emit(f"PyObject *{tmp_obj} = PyDict_GetItem({var}, _KEY_{key});")
                        self._emit(f"if ({tmp_obj} == NULL) return DEOPT_DICT_SHAPE;")
                        self._emit(f"double {tmp_val};")
                        self._emit(f"if (PyFloat_CheckExact({tmp_obj})) {{ {tmp_val} = PyFloat_AS_DOUBLE({tmp_obj}); }}")
                        self._emit(f"else if (PyLong_CheckExact({tmp_obj})) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow({tmp_obj}, &_ov); if (_ov) return DEOPT_OVERFLOW; {tmp_val} = (double)_lv; }}")
                        self._emit(f"else {{ return DEOPT_DICT_SHAPE; }}")
                        return tmp_val, "f64"

                # Local list variable indexing: v[i] / v[-1]
                if var in self.local_list_vars:
                    elem_t = self.local_list_vars[var]
                    idx_expr, _ = self.emit_expr(node.slice)
                    if self.tier == 3 and self._is_known_nonneg_index(node.slice):
                        return f"_outbuf_{var}[{idx_expr}]", elem_t
                    idx_tmp = self._next_tmp("idx")
                    self._emit(f"Py_ssize_t {idx_tmp} = (Py_ssize_t)({idx_expr});")
                    self._emit(f"if (__builtin_expect({idx_tmp} < 0, 0)) {idx_tmp} += _outlen_{var};")
                    self._emit(f"if (__builtin_expect({idx_tmp} < 0 || {idx_tmp} >= _outlen_{var}, 0)) return DEOPT_LENGTH;")
                    return f"_outbuf_{var}[{idx_tmp}]", elem_t

                # List or byte/ASCII-string indexing: xs[i] / xs[-1] / s[i]
                pt = self.var_types.get(var, "")
                idx_expr, _ = self.emit_expr(node.slice)
                known_nonneg = self._is_known_nonneg_index(node.slice)
                proven_in_bounds = self._is_proven_in_bounds(var, node.slice)
                if pt in ("bytes", "ascii_str"):
                    if self.tier == 3 and proven_in_bounds:
                        return f"((int64_t)_buf_{var}[{idx_expr}])", "i64"
                    idx_tmp = self._next_tmp("idx")
                    self._emit(f"Py_ssize_t {idx_tmp} = (Py_ssize_t)({idx_expr});")
                    if known_nonneg:
                        self._emit(f"if (__builtin_expect((size_t){idx_tmp} >= (size_t)_len_{var}, 0)) return DEOPT_LENGTH;")
                    else:
                        self._emit(f"if (__builtin_expect({idx_tmp} < 0, 0)) {idx_tmp} += _len_{var};")
                        self._emit(f"if (__builtin_expect({idx_tmp} < 0 || {idx_tmp} >= _len_{var}, 0)) return DEOPT_LENGTH;")
                    return f"((int64_t)_buf_{var}[{idx_tmp}])", "i64"
                if pt in ("list[f64]", "list[i64]"):
                    elem_t = "f64" if pt == "list[f64]" else "i64"
                    if self.use_unpacked_buffers:
                        # Tier 3 (loop_depth >= 2 or zero-copy): direct contiguous restrict pointer access!
                        if proven_in_bounds:
                            return f"_buf_{var}[{idx_expr}]", elem_t
                        idx_tmp = self._next_tmp("idx")
                        self._emit(f"Py_ssize_t {idx_tmp} = (Py_ssize_t)({idx_expr});")
                        if known_nonneg:
                            self._emit(f"if (__builtin_expect((size_t){idx_tmp} >= (size_t)_len_{var}, 0)) return DEOPT_LENGTH;")
                        else:
                            self._emit(f"if (__builtin_expect({idx_tmp} < 0, 0)) {idx_tmp} += _len_{var};")
                            self._emit(f"if (__builtin_expect({idx_tmp} < 0 || {idx_tmp} >= _len_{var}, 0)) return DEOPT_LENGTH;")
                        return f"_buf_{var}[{idx_tmp}]", elem_t
                    elif self.tier == 3:
                        # Tier 3 (loop_depth == 1): streaming fast path (zero malloc, elides bounds checks when proven)
                        tmp_item = self._next_tmp("item")
                        tmp_v = self._next_tmp("val")
                        if proven_in_bounds:
                            self._emit(f"PyObject *{tmp_item} = PyList_GET_ITEM({var}, (Py_ssize_t)({idx_expr}));")
                        else:
                            idx_tmp = self._next_tmp("idx")
                            self._emit(f"Py_ssize_t {idx_tmp} = (Py_ssize_t)({idx_expr});")
                            if known_nonneg:
                                self._emit(f"if (__builtin_expect((size_t){idx_tmp} >= (size_t)_len_{var}, 0)) return DEOPT_LENGTH;")
                            else:
                                self._emit(f"if (__builtin_expect({idx_tmp} < 0, 0)) {idx_tmp} += _len_{var};")
                                self._emit(f"if (__builtin_expect({idx_tmp} < 0 || {idx_tmp} >= _len_{var}, 0)) return DEOPT_LENGTH;")
                            self._emit(f"PyObject *{tmp_item} = PyList_GET_ITEM({var}, {idx_tmp});")
                        if elem_t == "f64":
                            self._emit(f"double {tmp_v};")
                            self._emit(f"if (__builtin_expect(PyFloat_CheckExact({tmp_item}), 1)) {{ {tmp_v} = PyFloat_AS_DOUBLE({tmp_item}); }}")
                            self._emit(f"else if (PyLong_CheckExact({tmp_item})) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow({tmp_item}, &_ov); if (_ov) return DEOPT_OVERFLOW; {tmp_v} = (double)_lv; }}")
                            self._emit(f"else {{ return DEOPT_ELEMENT; }}")
                            return tmp_v, "f64"
                        else:
                            self._emit(f"if (!__builtin_expect(PyLong_CheckExact({tmp_item}), 1)) return DEOPT_ELEMENT;")
                            self._emit(f"int _ov_{tmp_v} = 0;")
                            self._emit(f"long long {tmp_v} = PyLong_AsLongLongAndOverflow({tmp_item}, &_ov_{tmp_v});")
                            self._emit(f"if (_ov_{tmp_v}) return DEOPT_OVERFLOW;")
                            return f"((int64_t){tmp_v})", "i64"
                    else:
                        # Tier 2: guarded PyList_GET_ITEM with negative-index normalization + bounds + exact type check
                        tmp_item = self._next_tmp("item")
                        tmp_v = self._next_tmp("val")
                        idx_tmp = self._next_tmp("idx")
                        self._emit(f"Py_ssize_t {idx_tmp} = (Py_ssize_t)({idx_expr});")
                        self._emit(f"if (__builtin_expect({idx_tmp} < 0, 0)) {idx_tmp} += _len_{var};")
                        self._emit(f"if (__builtin_expect({idx_tmp} < 0 || {idx_tmp} >= _len_{var}, 0)) return DEOPT_LENGTH;")
                        self._emit(f"PyObject *{tmp_item} = PyList_GET_ITEM({var}, {idx_tmp});")
                        if elem_t == "f64":
                            self._emit(f"double {tmp_v};")
                            self._emit(f"if (PyFloat_CheckExact({tmp_item})) {{ {tmp_v} = PyFloat_AS_DOUBLE({tmp_item}); }}")
                            self._emit(f"else if (PyLong_CheckExact({tmp_item})) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow({tmp_item}, &_ov); if (_ov) return DEOPT_OVERFLOW; {tmp_v} = (double)_lv; }}")
                            self._emit(f"else {{ return DEOPT_ELEMENT; }}")
                            return tmp_v, "f64"
                        else:
                            self._emit(f"if (!PyLong_CheckExact({tmp_item})) return DEOPT_ELEMENT;")
                            self._emit(f"int _ov_{tmp_v} = 0;")
                            self._emit(f"long long {tmp_v} = PyLong_AsLongLongAndOverflow({tmp_item}, &_ov_{tmp_v});")
                            self._emit(f"if (_ov_{tmp_v}) return DEOPT_OVERFLOW;")
                            return f"((int64_t){tmp_v})", "i64"

        if isinstance(node, ast.Call):
            cname = self._call_name(node)
            if cname == "len" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                lname = node.args[0].id
                if lname in self.local_list_vars:
                    return f"((int64_t)_outlen_{lname})", "i64"
                return f"((int64_t)_len_{lname})", "i64"
            if cname in ("sqrt", "math.sqrt") and len(node.args) == 1:
                a, _ = self.emit_expr(node.args[0])
                if self.tier == 2:
                    stmp = self._next_tmp("sq")
                    self._emit(f"double {stmp} = (double)({a});")
                    self._emit(f"if (__builtin_expect({stmp} < 0.0, 0)) return DEOPT_NUMERIC;")
                    return f"sqrt({stmp})", "f64"
                return f"sqrt((double)({a}))", "f64"
            if cname in ("sin", "math.sin") and len(node.args) == 1:
                overrides = getattr(self, "_math_call_overrides", None)
                if overrides and isinstance(node.args[0], ast.Name) and ("sin", node.args[0].id) in overrides:
                    return overrides[("sin", node.args[0].id)], "f64"
                a, _ = self.emit_expr(node.args[0])
                if self.tier == 2:
                    mtmp = self._next_tmp("sn")
                    self._emit(f"double {mtmp} = (double)({a});")
                    self._emit(f"if (__builtin_expect(isinf({mtmp}), 0)) return DEOPT_NUMERIC;")
                    return f"sin({mtmp})", "f64"
                if self.use_fast_math:
                    return f"_pyblitz_fast_sin((double)({a}))", "f64"
                return f"sin((double)({a}))", "f64"
            if cname in ("cos", "math.cos") and len(node.args) == 1:
                overrides = getattr(self, "_math_call_overrides", None)
                if overrides and isinstance(node.args[0], ast.Name) and ("cos", node.args[0].id) in overrides:
                    return overrides[("cos", node.args[0].id)], "f64"
                a, _ = self.emit_expr(node.args[0])
                if self.tier == 2:
                    mtmp = self._next_tmp("cs")
                    self._emit(f"double {mtmp} = (double)({a});")
                    self._emit(f"if (__builtin_expect(isinf({mtmp}), 0)) return DEOPT_NUMERIC;")
                    return f"cos({mtmp})", "f64"
                if self.use_fast_math:
                    return f"_pyblitz_fast_cos((double)({a}))", "f64"
                return f"cos((double)({a}))", "f64"
            if cname in ("exp", "math.exp") and len(node.args) == 1:
                a, _ = self.emit_expr(node.args[0])
                if self.tier == 2:
                    mtmp = self._next_tmp("ex")
                    rtmp = self._next_tmp("exr")
                    self._emit(f"double {mtmp} = (double)({a});")
                    self._emit(f"double {rtmp} = exp({mtmp});")
                    self._emit(f"if (__builtin_expect(isinf({rtmp}) && !isinf({mtmp}), 0)) return DEOPT_NUMERIC;")
                    return rtmp, "f64"
                if self.use_fast_math:
                    return f"_pyblitz_fast_exp((double)({a}))", "f64"
                return f"exp((double)({a}))", "f64"
            if cname in ("log", "math.log") and len(node.args) in (1, 2):
                a, _ = self.emit_expr(node.args[0])
                if len(node.args) == 1:
                    if self.tier == 2:
                        mtmp = self._next_tmp("lg")
                        self._emit(f"double {mtmp} = (double)({a});")
                        self._emit(f"if (__builtin_expect({mtmp} <= 0.0, 0)) return DEOPT_NUMERIC;")
                        return f"log({mtmp})", "f64"
                    if self.use_fast_math:
                        return f"_pyblitz_fast_log((double)({a}))", "f64"
                    return f"log((double)({a}))", "f64"
                b, _ = self.emit_expr(node.args[1])
                if self.tier == 2:
                    mtmp = self._next_tmp("lg")
                    btmp = self._next_tmp("lgb")
                    self._emit(f"double {mtmp} = (double)({a}); double {btmp} = (double)({b});")
                    self._emit(f"if (__builtin_expect({mtmp} <= 0.0 || {btmp} <= 0.0 || {btmp} == 1.0, 0)) return DEOPT_NUMERIC;")
                    return f"(log({mtmp}) / log({btmp}))", "f64"
                if self.use_fast_math:
                    return f"(_pyblitz_fast_log((double)({a})) / _pyblitz_fast_log((double)({b})))", "f64"
                return f"(log((double)({a})) / log((double)({b})))", "f64"
            if cname in ("math.fabs", "fabs") and len(node.args) == 1:
                a, _ = self.emit_expr(node.args[0])
                return f"fabs((double)({a}))", "f64"
            if cname == "abs" and len(node.args) == 1:
                a, at = self.emit_expr(node.args[0])
                if at == "f64":
                    return f"fabs((double)({a}))", "f64"
                if self.checked_overflow:
                    atmp = self._next_tmp("abs")
                    self._emit(f"int64_t {atmp} = (int64_t)({a});")
                    self._emit(f"if (__builtin_expect({atmp} == INT64_MIN, 0)) return DEOPT_OVERFLOW;")
                    return f"({atmp} < 0 ? -{atmp} : {atmp})", "i64"
                return f"llabs((long long)({a}))", "i64"
            if cname == "float" and len(node.args) == 1:
                a, _ = self.emit_expr(node.args[0])
                return f"((double)({a}))", "f64"
            if cname == "int" and len(node.args) == 1:
                a, at = self.emit_expr(node.args[0])
                if self.tier == 2 and at == "f64":
                    itmp = self._next_tmp("icv")
                    self._emit(f"double {itmp} = (double)({a});")
                    self._emit(
                        f"if (__builtin_expect(!isfinite({itmp}) || {itmp} <= -9223372036854775808.0 || {itmp} >= 9223372036854775808.0, 0)) return DEOPT_NUMERIC;"
                    )
                    return f"((int64_t){itmp})", "i64"
                return f"((int64_t)({a}))", "i64"
            if cname in ("min", "max") and len(node.args) == 2:
                a, at = self.emit_expr(node.args[0])
                b, bt = self.emit_expr(node.args[1])
                rt = "f64" if (at == "f64" or bt == "f64") else "i64"
                c_t = _c_scalar_type(rt)
                ta = self._next_tmp("mm_a")
                tb = self._next_tmp("mm_b")
                cmp_op = "<" if cname == "min" else ">"
                self._emit(f"{c_t} {ta} = ({c_t})({a}); {c_t} {tb} = ({c_t})({b});")
                return f"(({ta} {cmp_op} {tb}) ? {ta} : {tb})", rt
            if cname == "ord" and len(node.args) == 1:
                a, _ = self.emit_expr(node.args[0])
                return f"((int64_t)({a}))", "i64"
            if cname in self.helper_names:
                c_args = []
                for arg in node.args:
                    av, _ = self.emit_expr(arg)
                    c_args.append(f"(double)({av})")
                # Direct gate-free static inline C helper call (strict libm for Tier 2, SIMD fast math for Tier 3)
                prefix = "_helper_t3_" if self.use_fast_math else "_helper_"
                return f"{prefix}{cname}({', '.join(c_args)})", "f64"

        raise ValueError(f"Unsupported expression in native emitter: {ast.dump(node)}")

    def emit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("Only single-target Assign supported in pure native emitter")
            target = stmt.targets[0]
            # Tuple/list unpacking: a, b = x, y (simultaneous evaluation!)
            if isinstance(target, (ast.Tuple, ast.List)):
                if not isinstance(stmt.value, (ast.Tuple, ast.List)) or len(target.elts) != len(stmt.value.elts):
                    raise ValueError("Tuple unpacking requires matching tuple/list RHS in native emitter")
                if opt_simd_math.try_emit_tier3_shared_div_tuple(self, target, stmt.value):
                    return
                tmps: list[tuple[str, str, str]] = []
                for tgt_elt, val_elt in zip(target.elts, stmt.value.elts):
                    if not isinstance(tgt_elt, ast.Name):
                        raise ValueError("Tuple unpacking only supports Name targets in native emitter")
                    val, vtype = self.emit_expr(val_elt)
                    tmp = self._next_tmp("tup")
                    self._emit(f"{_c_scalar_type(vtype)} {tmp} = ({_c_scalar_type(vtype)})({val});")
                    tmps.append((tgt_elt.id, tmp, vtype))
                for name, tmp, vtype in tmps:
                    if name not in self.var_types:
                        self.var_types[name] = vtype
                        if name not in self.param_types:
                            self.hoisted_scalars[name] = _c_scalar_type(vtype)
                    self._emit(f"{name} = ({_c_scalar_type(self.var_types[name])})({tmp});")
                return

            if not isinstance(target, ast.Name):
                raise ValueError("Only simple variable or tuple assignment supported in pure native emitter")
            name = target.id
            if isinstance(stmt.value, ast.List) and len(stmt.value.elts) == 0:
                if name in self.local_list_vars:
                    self._emit(f"_outlen_{name} = 0;")
                    return
                elem_t = "i64" if self.return_type == "list[i64]" else "f64"
                c_et = _c_scalar_type(elem_t)
                self.local_list_vars[name] = elem_t
                self.var_types[name] = f"list[{elem_t}]"
                self._emit(f"Py_ssize_t _outcap_{name} = 64, _outlen_{name} = 0;")
                self._emit(f"{c_et} *_outbuf_{name} = ({c_et} *)malloc((size_t)_outcap_{name} * sizeof({c_et}));")
                self._emit(f"if (!_outbuf_{name}) return DEOPT_TYPE;")
                return
            if name in self._active_bounded_mod_vars:
                lcg = self._match_lcg_mod_rhs(name, stmt.value)
                if lcg is not None:
                    a_v, b_v, m_v = lcg
                    mask = m_v - 1
                    if a_v == 1 and b_v == 0:
                        self._emit(f"{name} = ({name}) & (int64_t){mask}LL;")
                    elif a_v == 1:
                        self._emit(f"{name} = ({name} + (int64_t){b_v}LL) & (int64_t){mask}LL;")
                    elif b_v == 0:
                        self._emit(f"{name} = ((int64_t){a_v}LL * {name}) & (int64_t){mask}LL;")
                    else:
                        self._emit(f"{name} = ((int64_t){a_v}LL * {name} + (int64_t){b_v}LL) & (int64_t){mask}LL;")
                    return
            if (
                name in self._active_proven_counters
                and isinstance(stmt.value, ast.BinOp)
                and isinstance(stmt.value.op, ast.Add)
            ):
                if isinstance(stmt.value.left, ast.Name) and stmt.value.left.id == name:
                    kv = self._const_int_value(stmt.value.right)
                    if kv is not None and 1 <= kv <= 1024:
                        self._emit(f"{name} += (int64_t){kv}LL;")
                        return
                if isinstance(stmt.value.right, ast.Name) and stmt.value.right.id == name:
                    kv = self._const_int_value(stmt.value.left)
                    if kv is not None and 1 <= kv <= 1024:
                        self._emit(f"{name} += (int64_t){kv}LL;")
                        return
            val, vtype = self.emit_expr(stmt.value)
            if name not in self.var_types:
                self.var_types[name] = vtype
                if name not in self.param_types:
                    self.hoisted_scalars[name] = _c_scalar_type(vtype)
            self._emit(f"{name} = {val};")
            return

        if isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise ValueError("Only local scalar AugAssign supported")
            name = stmt.target.id
            if name in self._active_proven_counters and isinstance(stmt.op, ast.Add):
                kv = self._const_int_value(stmt.value)
                if kv is not None and 1 <= kv <= 1024:
                    self._emit(f"{name} += (int64_t){kv}LL;")
                    return
            fake_binop = ast.BinOp(
                left=ast.Name(id=name, ctx=ast.Load()),
                op=stmt.op,
                right=stmt.value,
            )
            val, vtype = self.emit_expr(fake_binop)
            if name not in self.var_types:
                self.var_types[name] = vtype
            self._emit(f"{name} = {val};")
            return

        if isinstance(stmt, ast.If):
            cond, _ = self.emit_expr(stmt.test)
            self._emit(f"if ({cond}) {{")
            self.indent += 1
            for s in stmt.body:
                self.emit_stmt(s)
            self.indent -= 1
            if stmt.orelse:
                self._emit("} else {")
                self.indent += 1
                for s in stmt.orelse:
                    self.emit_stmt(s)
                self.indent -= 1
            self._emit("}")
            return

        if isinstance(stmt, ast.While):
            self._emit("while (1) {")
            self.indent += 1
            cond, _ = self.emit_expr(stmt.test)
            self._emit(f"if (!({cond})) break;")
            for s in stmt.body:
                self.emit_stmt(s)
            self.indent -= 1
            self._emit("}")
            return

        if isinstance(stmt, ast.Break):
            self._emit("break;")
            return

        if isinstance(stmt, ast.Continue):
            self._emit("continue;")
            return

        if isinstance(stmt, ast.For):
            # Case 1: for i in range(...)
            if (
                isinstance(stmt.target, ast.Name)
                and isinstance(stmt.iter, ast.Call)
                and self._call_name(stmt.iter) == "range"
            ):
                ivar = stmt.target.id
                rargs = stmt.iter.args
                const_step: int | None = 1
                start_known_nonneg = False
                if len(rargs) == 1:
                    start_c = "((int64_t)0)"
                    stop_c, _ = self.emit_expr(rargs[0])
                    step_c = "((int64_t)1)"
                    start_known_nonneg = True
                elif len(rargs) == 2:
                    start_known_nonneg = self._is_known_nonneg_index(rargs[0])
                    start_c, _ = self.emit_expr(rargs[0])
                    stop_c, _ = self.emit_expr(rargs[1])
                    step_c = "((int64_t)1)"
                elif len(rargs) == 3:
                    start_known_nonneg = self._is_known_nonneg_index(rargs[0])
                    start_c, _ = self.emit_expr(rargs[0])
                    stop_c, _ = self.emit_expr(rargs[1])
                    step_c, _ = self.emit_expr(rargs[2])
                    const_step = self._const_int_value(rargs[2])
                else:
                    raise ValueError("Unsupported range() arity")

                stop_tmp = self._next_tmp("stop")
                self.var_types[ivar] = "i64"
                self._emit(f"const int64_t {stop_tmp} = (int64_t)({stop_c});")
                added_nonneg = False
                prev_bound_entry = self.var_bound_list.get(ivar)
                if start_known_nonneg and const_step is not None and const_step > 0:
                    if ivar not in self.nonneg_loop_vars:
                        self.nonneg_loop_vars.add(ivar)
                        added_nonneg = True
                    stop_ast = rargs[0] if len(rargs) == 1 else rargs[1]
                    container_params = {
                        p for p, t in self.param_types.items()
                        if t in ("list[f64]", "list[i64]", "bytes", "ascii_str")
                    }
                    bound_p = _resolve_bound_container(stop_ast, container_params, self.len_aliases)
                    if bound_p is not None:
                        self.var_bound_list[ivar] = bound_p
                    else:
                        self.var_bound_list.pop(ivar, None)
                else:
                    self.var_bound_list.pop(ivar, None)

                added_presized: set[str] = set()

                def _restore_loop_bounds() -> None:
                    if added_nonneg:
                        self.nonneg_loop_vars.discard(ivar)
                    if prev_bound_entry is None:
                        self.var_bound_list.pop(ivar, None)
                    else:
                        self.var_bound_list[ivar] = prev_bound_entry
                    if added_presized:
                        self._active_presized_lists.difference_update(added_presized)

                if self.parallel_slice_mode and not self._outer_loop_sliced and len(rargs) <= 2:
                    self._outer_loop_sliced = True
                    if self.parallel_slice_mode == "work_steal":
                        ps_start = self._next_tmp("ws_st")
                        ws_margin = self._next_tmp("ws_mg")
                        ws_span = self._next_tmp("ws_sp")
                        ws_blk = self._next_tmp("ws_blk")
                        ws_off = self._next_tmp("ws_off")
                        ws_base = self._next_tmp("ws_base")
                        ws_end = self._next_tmp("ws_end")
                        self._emit(f"const int64_t {ps_start} = (int64_t)({start_c});")
                        self._emit(f"const int64_t {ws_margin} = (int64_t)_par_nt * (int64_t)32LL + (int64_t)64LL;")
                        self._emit(
                            f"if (__builtin_expect({ps_start} > INT64_MAX - {ws_margin} || {stop_tmp} > INT64_MAX - {ws_margin}, 0)) return DEOPT_OVERFLOW;"
                        )
                        self._emit(f"if ({stop_tmp} > {ps_start}) {{")
                        self.indent += 1
                        self._emit(
                            f"const unsigned __int128 {ws_span} = (unsigned __int128)((__int128){stop_tmp} - (__int128){ps_start});"
                        )
                        self._emit(
                            f"if (__builtin_expect({ws_span} > (unsigned __int128)(INT64_MAX - {ws_margin}), 0)) return DEOPT_OVERFLOW;"
                        )
                        self._emit(
                            f"const int64_t {ws_blk} = ({ws_span} >= (unsigned __int128)512ULL) ? (int64_t)32LL : (int64_t)2LL;"
                        )
                        self._emit("for (;;) {")
                        self.indent += 1
                        self._emit(
                            f"const int64_t {ws_off} = atomic_fetch_add_explicit(_par_cursor, {ws_blk}, memory_order_relaxed);"
                        )
                        self._emit(f"if ((unsigned __int128){ws_off} >= {ws_span}) break;")
                        self._emit(f"const int64_t {ws_base} = {ps_start} + {ws_off};")
                        self._emit(f"int64_t {ws_end} = {ws_base} + {ws_blk};")
                        self._emit(f"if ({ws_end} > {stop_tmp}) {ws_end} = {stop_tmp};")
                        self._emit(f"for (int64_t {ivar} = {ws_base}; {ivar} < {ws_end}; {ivar}++) {{")
                        self.indent += 1
                        for s in stmt.body:
                            self.emit_stmt(s)
                        self.indent -= 1
                        self._emit("}")
                        self.indent -= 1
                        self._emit("}")
                        self.indent -= 1
                        self._emit("}")
                        _restore_loop_bounds()
                        return
                    if self.parallel_slice_mode == "block_cyclic":
                        ps_start = self._next_tmp("ps_st")
                        bc_mstep = self._next_tmp("bc_ms")
                        bc_span = self._next_tmp("bc_sp")
                        bc_blk = self._next_tmp("bc_blk")
                        bc_step = self._next_tmp("bc_step")
                        bc_base = self._next_tmp("bc_base")
                        bc_end = self._next_tmp("bc_end")
                        self._emit(f"const int64_t {ps_start} = (int64_t)({start_c});")
                        self._emit(f"const int64_t {bc_mstep} = (int64_t)_par_nt * (int64_t)16LL;")
                        self._emit(
                            f"if (__builtin_expect({ps_start} > INT64_MAX - {bc_mstep} || {stop_tmp} > INT64_MAX - {bc_mstep}, 0)) return DEOPT_OVERFLOW;"
                        )
                        self._emit(f"if ({stop_tmp} > {ps_start}) {{")
                        self.indent += 1
                        self._emit(
                            f"const unsigned __int128 {bc_span} = (unsigned __int128)((__int128){stop_tmp} - (__int128){ps_start});"
                        )
                        self._emit(
                            f"const int64_t {bc_blk} = ({bc_span} >= (unsigned __int128)((int64_t)_par_nt * (int64_t)32LL)) ? (int64_t)16LL : (int64_t)2LL;"
                        )
                        self._emit(f"const int64_t {bc_step} = (int64_t)_par_nt * {bc_blk};")
                        self._emit(
                            f"for (int64_t {bc_base} = {ps_start} + (int64_t)_par_tid * {bc_blk}; {bc_base} < {stop_tmp}; {bc_base} += {bc_step}) {{"
                        )
                        self.indent += 1
                        self._emit(f"int64_t {bc_end} = {bc_base} + {bc_blk};")
                        self._emit(f"if ({bc_end} > {stop_tmp}) {bc_end} = {stop_tmp};")
                        self._emit(f"for (int64_t {ivar} = {bc_base}; {ivar} < {bc_end}; {ivar}++) {{")
                        self.indent += 1
                        for s in stmt.body:
                            self.emit_stmt(s)
                        self.indent -= 1
                        self._emit("}")
                        self.indent -= 1
                        self._emit("}")
                        self.indent -= 1
                        self._emit("}")
                        _restore_loop_bounds()
                        return

                    def _emit_par_header(st_expr: str) -> None:
                        if self.parallel_slice_mode == "strided":
                            self._emit(
                                f"for (int64_t {ivar} = (int64_t)({st_expr}) + (int64_t)_par_tid; {ivar} < {stop_tmp}; {ivar} += (int64_t)_par_nt) {{"
                            )
                        else:
                            cs = self._next_tmp("cs")
                            ce = self._next_tmp("ce")
                            self._emit(f"const int64_t {cs} = (int64_t)({st_expr}) + ((({stop_tmp} - (int64_t)({st_expr})) * (int64_t)_par_tid) / (int64_t)_par_nt);")
                            self._emit(f"const int64_t {ce} = (int64_t)({st_expr}) + ((({stop_tmp} - (int64_t)({st_expr})) * ((int64_t)_par_tid + 1)) / (int64_t)_par_nt);")
                            if self.simd_pragmas:
                                self._emit("#ifdef __clang__")
                                self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                                self._emit("#endif")
                            self._emit(f"for (int64_t {ivar} = {cs}; {ivar} < {ce}; {ivar} += (int64_t)({step_c})) {{")

                    if try_emit_affine_hoisted_loop(self, stmt, ivar, start_c, stop_tmp, _emit_par_header):
                        _restore_loop_bounds()
                        return
                    _emit_par_header(start_c)
                elif len(rargs) == 3:
                    if const_step is not None:
                        if const_step == 0:
                            self._emit("return DEOPT_NUMERIC;")
                            _restore_loop_bounds()
                            return
                        if opt_simd_math.try_emit_tier3_minmax_range_loop(self, stmt, ivar, start_c, stop_tmp, const_step):
                            _restore_loop_bounds()
                            return
                        cmp_op = "<" if const_step > 0 else ">"
                        if self.simd_pragmas:
                            self._emit("#ifdef __clang__")
                            self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                            self._emit("#endif")
                        self._emit(
                            f"for (int64_t {ivar} = (int64_t)({start_c}); {ivar} {cmp_op} {stop_tmp}; {ivar} += (int64_t){const_step}LL) {{"
                        )
                    else:
                        step_tmp = self._next_tmp("step")
                        self._emit(f"const int64_t {step_tmp} = (int64_t)({step_c});")
                        self._emit(f"if (__builtin_expect({step_tmp} == 0, 0)) return DEOPT_NUMERIC;")
                        self._emit(
                            f"for (int64_t {ivar} = (int64_t)({start_c}); ({step_tmp} > 0 ? ({ivar} < {stop_tmp}) : ({ivar} > {stop_tmp})); {ivar} += {step_tmp}) {{"
                        )
                else:
                    # Optimization 3: 4-way unrolled guard-coalesced + prefetched Tier 3 boxed list[float] reduction
                    if opt_simd_math.try_emit_tier3_minmax_range_loop(self, stmt, ivar, start_c, stop_tmp, 1):
                        _restore_loop_bounds()
                        return
                    if opt_simd_math.try_emit_tier3_exp_sum_loop(self, stmt, ivar, start_c, stop_tmp):
                        _restore_loop_bounds()
                        return
                    start_is_zero = (len(rargs) == 1) or (len(rargs) == 2 and self._const_int_value(rargs[0]) == 0)
                    if self._try_emit_tier3_unrolled4_list_reduction(stmt, ivar, start_is_zero, stop_tmp):
                        _restore_loop_bounds()
                        return

                    # Optimization 4C (fast boxed): pre-sized 4-way unrolled Tier 3 boxed `out.append(expr)` loop
                    if try_emit_presized_unrolled4_append_loop(self, stmt, ivar, start_is_zero, stop_tmp):
                        _restore_loop_bounds()
                        return

                    # Optimization 2A: Entry-hoisted __int128 interval proof for sum-of-squares / linear range loops
                    if self.checked_overflow and self._try_emit_int128_proven_range_loop(stmt, ivar, start_c, stop_tmp):
                        _restore_loop_bounds()
                        return

                    # Optimization 5: Bit-exact 4-pixel SIMD escape-time inner loop (Mandelbrot)
                    if opt_simd_mandel.try_emit_simd_mandelbrot_loop(self, stmt, ivar, start_c, stop_tmp):
                        _restore_loop_bounds()
                        return

                    # Optimization 2B + 4B: Bounded power-of-2 modulo strength reduction + 8-lane skip-ahead LCG + proven counters
                    if self.checked_overflow and not self._active_bounded_mod_vars and not self._active_proven_counters:
                        bmod, pcnts = self._analyze_loop_proofs(stmt.body, ivar)
                        if bmod or pcnts:
                            st_tmp = self._next_tmp("st")
                            cnt_tmp = self._next_tmp("cnt")
                            self._emit(f"const int64_t {st_tmp} = (int64_t)({start_c});")
                            self._emit(f"if ({stop_tmp} > {st_tmp}) {{")
                            self.indent += 1
                            self._emit("#if defined(__SIZEOF_INT128__) && !defined(FAST_NO_INT128)")
                            self._emit(f"const unsigned __int128 {cnt_tmp} = (unsigned __int128)((__int128){stop_tmp} - (__int128){st_tmp});")
                            conds: list[str] = []
                            for vname, m_val in sorted(bmod.items()):
                                conds.append(f"({vname} >= 0 && {vname} < (int64_t){m_val}LL)")
                            for cname, max_inc in sorted(pcnts.items()):
                                conds.append(
                                    f"(({cnt_tmp} * (unsigned __int128){max_inc}ULL) <= (unsigned __int128)((__int128)INT64_MAX - (__int128){cname}))"
                                )
                            self._emit(f"if (__builtin_expect({' && '.join(conds)}, 1)) {{")
                            self.indent += 1
                            prev_bmod = self._active_bounded_mod_vars
                            prev_pcnts = self._active_proven_counters
                            self._active_bounded_mod_vars = bmod
                            self._active_proven_counters = set(pcnts.keys())
                            if not try_emit_vectorized_lcg_loop(self, stmt, ivar, st_tmp, stop_tmp, cnt_tmp, bmod, pcnts):
                                self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
                                self.indent += 1
                                for s in stmt.body:
                                    self.emit_stmt(s)
                                self.indent -= 1
                                self._emit("}")
                            self._active_bounded_mod_vars = prev_bmod
                            self._active_proven_counters = prev_pcnts
                            self.indent -= 1
                            self._emit("} else {")
                            self.indent += 1
                            self._emit("#else")
                            self._emit("{")
                            self.indent += 1
                            self._emit("#endif")
                            self._emit(f"for (int64_t {ivar} = {st_tmp}; {ivar} < {stop_tmp}; {ivar}++) {{")
                            self.indent += 1
                            for s in stmt.body:
                                self.emit_stmt(s)
                            self.indent -= 1
                            self._emit("}")
                            self.indent -= 2
                            self._emit("}")
                            self.indent -= 1
                            self._emit("}")
                            _restore_loop_bounds()
                            return

                    # Optimization 4C (general): Pre-size output list buffers once before unit-step range loops
                    pst_tmp, newly_presized = emit_presized_list_reserve(self, stmt, start_c, stop_tmp)
                    if newly_presized:
                        added_presized = newly_presized
                        self._active_presized_lists.update(newly_presized)
                    eff_start_c = pst_tmp if pst_tmp is not None else start_c
                    want_simd = self.simd_pragmas or bool(newly_presized and self.use_unpacked_buffers and self.tier == 3)

                    def _emit_seq_header(st_expr: str) -> None:
                        if want_simd:
                            self._emit("#ifdef __clang__")
                            self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                            self._emit("#endif")
                        self._emit(
                            f"for (int64_t {ivar} = (int64_t)({st_expr}); {ivar} < {stop_tmp}; {ivar} += (int64_t)({step_c})) {{"
                        )

                    # Optimization 4A: Entry-hoisted affine subscript bounds proofs (Tier 3)
                    if try_emit_affine_hoisted_loop(self, stmt, ivar, eff_start_c, stop_tmp, _emit_seq_header):
                        _restore_loop_bounds()
                        return

                    _emit_seq_header(eff_start_c)
                self.indent += 1
                if self.use_fast_math:
                    opt_simd_math.emit_tier3_body(self, stmt.body)
                else:
                    for s in stmt.body:
                        self.emit_stmt(s)
                self.indent -= 1
                self._emit("}")
                _restore_loop_bounds()
                return

            # Case 2: for item in container
            if isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Name):
                item_var = stmt.target.id
                list_param = stmt.iter.id
                pt = self.var_types.get(list_param, "")
                idx_var = self._next_tmp("idx")

                dict_keys = _parse_dict_keys(pt)
                if dict_keys is not None:
                    self.iter_dict_map[item_var] = (list_param, idx_var, dict_keys)
                    if self.parallel_slice_mode and not self._outer_loop_sliced:
                        self._outer_loop_sliced = True
                        if self.parallel_slice_mode == "strided":
                            self._emit(f"for (Py_ssize_t {idx_var} = (Py_ssize_t)_par_tid; {idx_var} < _len_{list_param}; {idx_var} += (Py_ssize_t)_par_nt) {{")
                        else:
                            cs = self._next_tmp("cs")
                            ce = self._next_tmp("ce")
                            self._emit(f"const Py_ssize_t {cs} = (_len_{list_param} * (Py_ssize_t)_par_tid) / (Py_ssize_t)_par_nt;")
                            self._emit(f"const Py_ssize_t {ce} = (_len_{list_param} * ((Py_ssize_t)_par_tid + 1)) / (Py_ssize_t)_par_nt;")
                            if self.simd_pragmas:
                                self._emit("#ifdef __clang__")
                                self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                                self._emit("#endif")
                            self._emit(f"for (Py_ssize_t {idx_var} = {cs}; {idx_var} < {ce}; {idx_var}++) {{")
                    else:
                        if self.simd_pragmas:
                            self._emit("#ifdef __clang__")
                            self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                            self._emit("#endif")
                        self._emit(f"for (Py_ssize_t {idx_var} = 0; {idx_var} < _len_{list_param}; {idx_var}++) {{")
                    self.indent += 1
                    if not self.use_unpacked_buffers:
                        self._emit(f"PyObject *{item_var} = PyList_GET_ITEM({list_param}, {idx_var});")
                        self._emit(f"if (!PyDict_CheckExact({item_var})) return DEOPT_DICT_SHAPE;")
                    for s in stmt.body:
                        self.emit_stmt(s)
                    self.indent -= 1
                    self._emit("}")
                    return

                if pt in ("bytes", "ascii_str"):
                    self.var_types[item_var] = "i64"
                    if opt_simd_scan.try_emit_simd_byte_scan(self, stmt, item_var, list_param, pt):
                        return
                    if self.checked_overflow and not self._active_bounded_mod_vars and not self._active_proven_counters:
                        _bmod, pcnts = self._analyze_loop_proofs(stmt.body, item_var)
                        if pcnts:
                            conds = [
                                f"(((unsigned __int128)_len_{list_param} * (unsigned __int128){max_inc}ULL) <= (unsigned __int128)((__int128)INT64_MAX - (__int128){cname}))"
                                for cname, max_inc in sorted(pcnts.items())
                            ]
                            self._emit("#if defined(__SIZEOF_INT128__) && !defined(FAST_NO_INT128)")
                            self._emit(f"if (__builtin_expect({' && '.join(conds)}, 1)) {{")
                            self.indent += 1
                            prev_pcnts = self._active_proven_counters
                            self._active_proven_counters = set(pcnts.keys())
                            self._emit(f"for (Py_ssize_t {idx_var} = 0; {idx_var} < _len_{list_param}; {idx_var}++) {{")
                            self.indent += 1
                            self._emit(f"int64_t {item_var} = (int64_t)_buf_{list_param}[{idx_var}];")
                            for s in stmt.body:
                                self.emit_stmt(s)
                            self.indent -= 1
                            self._emit("}")
                            self._active_proven_counters = prev_pcnts
                            self.indent -= 1
                            self._emit("} else {")
                            self.indent += 1
                            self._emit("#else")
                            self._emit("{")
                            self.indent += 1
                            self._emit("#endif")
                            self._emit(f"for (Py_ssize_t {idx_var} = 0; {idx_var} < _len_{list_param}; {idx_var}++) {{")
                            self.indent += 1
                            self._emit(f"int64_t {item_var} = (int64_t)_buf_{list_param}[{idx_var}];")
                            for s in stmt.body:
                                self.emit_stmt(s)
                            self.indent -= 1
                            self._emit("}")
                            self.indent -= 2
                            self._emit("}")
                            return
                    self._emit(f"for (Py_ssize_t {idx_var} = 0; {idx_var} < _len_{list_param}; {idx_var}++) {{")
                    self.indent += 1
                    self._emit(f"int64_t {item_var} = (int64_t)_buf_{list_param}[{idx_var}];")
                    for s in stmt.body:
                        self.emit_stmt(s)
                    self.indent -= 1
                    self._emit("}")
                    return

                if pt in ("list[f64]", "list[i64]"):
                    elem_t = "f64" if pt == "list[f64]" else "i64"
                    self.var_types[item_var] = elem_t
                    self._emit(f"for (Py_ssize_t {idx_var} = 0; {idx_var} < _len_{list_param}; {idx_var}++) {{")
                    self.indent += 1
                    if self.use_unpacked_buffers:
                        self._emit(f"{_c_scalar_type(elem_t)} {item_var} = _buf_{list_param}[{idx_var}];")
                    else:
                        raw_tmp = self._next_tmp("raw")
                        self._emit(f"PyObject *{raw_tmp} = PyList_GET_ITEM({list_param}, {idx_var});")
                        if elem_t == "f64":
                            self._emit(f"double {item_var};")
                            self._emit(f"if (PyFloat_CheckExact({raw_tmp})) {{ {item_var} = PyFloat_AS_DOUBLE({raw_tmp}); }}")
                            self._emit(f"else if (PyLong_CheckExact({raw_tmp})) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow({raw_tmp}, &_ov); if (_ov) return DEOPT_OVERFLOW; {item_var} = (double)_lv; }}")
                            self._emit(f"else {{ return DEOPT_ELEMENT; }}")
                        else:
                            self._emit(f"if (!PyLong_CheckExact({raw_tmp})) return DEOPT_ELEMENT;")
                            self._emit(f"int _ov_{item_var} = 0;")
                            self._emit(f"int64_t {item_var} = (int64_t)PyLong_AsLongLongAndOverflow({raw_tmp}, &_ov_{item_var});")
                            self._emit(f"if (_ov_{item_var}) return DEOPT_OVERFLOW;")
                    for s in stmt.body:
                        self.emit_stmt(s)
                    self.indent -= 1
                    self._emit("}")
                    return

            raise ValueError(f"Unsupported for-loop in native emitter: {ast.dump(stmt)}")

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                for lv in sorted(self.local_list_vars):
                    self._emit(f"free(_outbuf_{lv});")
                self._emit("*_out_val = 0; return EXEC_OK;")
                return
            if (
                self.return_type in ("list[f64]", "list[i64]")
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id in self.local_list_vars
            ):
                lv = stmt.value.id
                for other_lv in sorted(self.local_list_vars):
                    if other_lv != lv:
                        self._emit(f"free(_outbuf_{other_lv});")
                self._emit(f"*_out_buf = _outbuf_{lv}; *_out_len = _outlen_{lv};")
                self._emit("return EXEC_OK;")
                return
            val, _ = self.emit_expr(stmt.value)
            if self.return_type == "i64":
                self._emit(f"*_out_val = (int64_t)({val});")
            else:
                self._emit(f"*_out_val = (double)({val});")
            for lv in sorted(self.local_list_vars):
                self._emit(f"free(_outbuf_{lv});")
            self._emit("return EXEC_OK;")
            return

        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "append"
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id in self.local_list_vars
            and len(stmt.value.args) == 1
        ):
            lv = stmt.value.func.value.id
            elem_t = self.local_list_vars[lv]
            c_et = _c_scalar_type(elem_t)
            val, _ = self.emit_expr(stmt.value.args[0])
            if lv not in self._active_presized_lists:
                self._emit(f"if (__builtin_expect(_outlen_{lv} >= _outcap_{lv}, 0)) {{")
                self._emit(f"    _outcap_{lv} *= 2;")
                self._emit(f"    {c_et} *_nb = ({c_et} *)realloc(_outbuf_{lv}, (size_t)_outcap_{lv} * sizeof({c_et}));")
                self._emit(f"    if (!_nb) {{ free(_outbuf_{lv}); return DEOPT_TYPE; }}")
                self._emit(f"    _outbuf_{lv} = _nb;")
                self._emit("}")
            self._emit(f"_outbuf_{lv}[_outlen_{lv}++] = ({c_et})({val});")
            return

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            # Docstring — ignore
            return

        raise ValueError(f"Unsupported statement in native emitter: {ast.dump(stmt)}")


class _Tier1ConservativeEmitter:
    """Emits Tier 1 conservative C-API code (PyObject* arithmetic, preserves bigints/subclasses)."""

    _MUTATING_METHODS = frozenset({
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "sort",
        "reverse",
        "update",
        "setdefault",
        "popitem",
        "add",
        "discard",
    })

    def __init__(
        self,
        fn_node: ast.FunctionDef,
        helper_py_names: list[str],
        track_mutations: bool = False,
    ) -> None:
        self.fn_node = fn_node
        self.params = [a.arg for a in fn_node.args.args]
        self.helper_py_names = set(helper_py_names)
        self.track_mutations = track_mutations
        self.locals_set: set[str] = set()
        self.tmp_counter = 0
        self.lines: list[str] = []
        self.indent = 1
        self._collect_locals(fn_node)

    def _mark_mutated(self) -> None:
        if self.track_mutations:
            self._emit("_did_mutate = 1;")

    def _collect_target_names(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            if target.id not in self.params:
                self.locals_set.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._collect_target_names(elt)

    def _collect_locals(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Assign):
                for t in child.targets:
                    self._collect_target_names(t)
            elif isinstance(child, ast.For):
                self._collect_target_names(child.target)

    def _next_tmp(self, prefix: str = "o") -> str:
        self.tmp_counter += 1
        return f"__{prefix}_{self.tmp_counter}"

    def _emit(self, line: str) -> None:
        self.lines.append("    " * self.indent + line)

    @staticmethod
    def _call_name(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            return f"{node.func.value.id}.{node.func.attr}"
        return None

    def emit_expr_newref(self, node: ast.expr) -> str:
        """Emit code producing a NEW PyObject* reference stored in a temp variable."""
        out = self._next_tmp("obj")
        if isinstance(node, ast.List) and len(node.elts) == 0:
            self._emit(f"PyObject *{out} = PyList_New(0); if (!{out}) goto fail;")
            return out
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                self._emit(f"PyObject *{out} = PyBool_FromLong({1 if node.value else 0});")
            elif isinstance(node.value, int):
                self._emit(f"PyObject *{out} = PyLong_FromLongLong({node.value}LL);")
            elif isinstance(node.value, float):
                self._emit(f"PyObject *{out} = PyFloat_FromDouble({repr(float(node.value))});")
            elif isinstance(node.value, str):
                self._emit(f"PyObject *{out} = PyUnicode_FromString({json.dumps(node.value)});")
            else:
                raise ValueError(f"Tier 1 unsupported constant: {node.value!r}")
            self._emit(f"if (!{out}) goto fail;")
            return out

        if isinstance(node, ast.Name):
            self._emit(
                f'if (!v_{node.id}) {{ PyErr_SetString(PyExc_UnboundLocalError, "cannot access local variable"); goto fail; }}'
            )
            self._emit(f"PyObject *{out} = Py_NewRef(v_{node.id});")
            return out

        if isinstance(node, ast.UnaryOp):
            opv = self.emit_expr_newref(node.operand)
            if isinstance(node.op, ast.USub):
                self._emit(f"PyObject *{out} = PyNumber_Negative({opv}); Py_DECREF({opv});")
            elif isinstance(node.op, ast.UAdd):
                self._emit(f"PyObject *{out} = PyNumber_Positive({opv}); Py_DECREF({opv});")
            else:
                self._emit(f"Py_DECREF({opv}); goto fail;")
                return out
            self._emit(f"if (!{out}) goto fail;")
            return out

        if isinstance(node, ast.BinOp):
            lv = self.emit_expr_newref(node.left)
            rv = self.emit_expr_newref(node.right)
            fn_map = {
                ast.Add: "PyNumber_Add",
                ast.Sub: "PyNumber_Subtract",
                ast.Mult: "PyNumber_Multiply",
                ast.Div: "PyNumber_TrueDivide",
                ast.FloorDiv: "PyNumber_FloorDivide",
                ast.Mod: "PyNumber_Remainder",
                ast.BitAnd: "PyNumber_And",
                ast.BitOr: "PyNumber_Or",
                ast.BitXor: "PyNumber_Xor",
                ast.LShift: "PyNumber_Lshift",
                ast.RShift: "PyNumber_Rshift",
            }
            if isinstance(node.op, ast.Pow):
                self._emit(f"PyObject *{out} = PyNumber_Power({lv}, {rv}, Py_None);")
            else:
                capi = fn_map[type(node.op)]
                self._emit(f"PyObject *{out} = {capi}({lv}, {rv});")
            self._emit(f"Py_DECREF({lv}); Py_DECREF({rv});")
            self._emit(f"if (!{out}) goto fail;")
            return out

        if isinstance(node, ast.Subscript):
            container = self.emit_expr_newref(node.value)
            key = self.emit_expr_newref(node.slice)
            self._emit(f"PyObject *{out} = PyObject_GetItem({container}, {key});")
            self._emit(f"Py_DECREF({container}); Py_DECREF({key});")
            self._emit(f"if (!{out}) goto fail;")
            return out

        if isinstance(node, ast.Call):
            cname = self._call_name(node)
            if cname == "len" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                lvar = self._next_tmp("len")
                self._emit(f"Py_ssize_t {lvar} = PyObject_Length({a}); Py_DECREF({a});")
                self._emit(f"if ({lvar} < 0) goto fail;")
                self._emit(f"PyObject *{out} = PyLong_FromSsize_t({lvar}); if (!{out}) goto fail;")
                return out
            if cname in ("sqrt", "math.sqrt") and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f'if ({dv} < 0.0) {{ PyErr_SetString(PyExc_ValueError, "math domain error"); goto fail; }}')
                self._emit(f"PyObject *{out} = PyFloat_FromDouble(sqrt({dv})); if (!{out}) goto fail;")
                return out
            if cname in ("sin", "math.sin") and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f'if (isinf({dv})) {{ PyErr_SetString(PyExc_ValueError, "math domain error"); goto fail; }}')
                self._emit(f"PyObject *{out} = PyFloat_FromDouble(sin({dv})); if (!{out}) goto fail;")
                return out
            if cname in ("cos", "math.cos") and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f'if (isinf({dv})) {{ PyErr_SetString(PyExc_ValueError, "math domain error"); goto fail; }}')
                self._emit(f"PyObject *{out} = PyFloat_FromDouble(cos({dv})); if (!{out}) goto fail;")
                return out
            if cname in ("exp", "math.exp") and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                rv = self._next_tmp("dr")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f"double {rv} = exp({dv});")
                self._emit(f'if (isinf({rv}) && !isinf({dv})) {{ PyErr_SetString(PyExc_OverflowError, "math range error"); goto fail; }}')
                self._emit(f"PyObject *{out} = PyFloat_FromDouble({rv}); if (!{out}) goto fail;")
                return out
            if cname in ("log", "math.log") and len(node.args) in (1, 2):
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f'if ({dv} <= 0.0) {{ PyErr_SetString(PyExc_ValueError, "math domain error"); goto fail; }}')
                if len(node.args) == 1:
                    self._emit(f"PyObject *{out} = PyFloat_FromDouble(log({dv})); if (!{out}) goto fail;")
                else:
                    b = self.emit_expr_newref(node.args[1])
                    bv = self._next_tmp("db")
                    self._emit(f"double {bv} = PyFloat_AsDouble({b}); Py_DECREF({b});")
                    self._emit("if (PyErr_Occurred()) goto fail;")
                    self._emit(f'if ({bv} <= 0.0) {{ PyErr_SetString(PyExc_ValueError, "math domain error"); goto fail; }}')
                    self._emit(f'if ({bv} == 1.0) {{ PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero"); goto fail; }}')
                    self._emit(f"PyObject *{out} = PyFloat_FromDouble(log({dv}) / log({bv})); if (!{out}) goto fail;")
                return out
            if cname in ("fabs", "math.fabs") and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                dv = self._next_tmp("d")
                self._emit(f"double {dv} = PyFloat_AsDouble({a}); Py_DECREF({a});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                self._emit(f"PyObject *{out} = PyFloat_FromDouble(fabs({dv})); if (!{out}) goto fail;")
                return out
            if cname == "abs" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                self._emit(f"PyObject *{out} = PyNumber_Absolute({a}); Py_DECREF({a});")
                self._emit(f"if (!{out}) goto fail;")
                return out
            if cname == "int" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                self._emit(f"PyObject *{out} = PyNumber_Long({a}); Py_DECREF({a});")
                self._emit(f"if (!{out}) goto fail;")
                return out
            if cname == "float" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                self._emit(f"PyObject *{out} = PyNumber_Float({a}); Py_DECREF({a});")
                self._emit(f"if (!{out}) goto fail;")
                return out
            if cname == "bool" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                tv = self._next_tmp("bt")
                self._emit(f"int {tv} = PyObject_IsTrue({a}); Py_DECREF({a});")
                self._emit(f"if ({tv} < 0) goto fail;")
                self._emit(f"PyObject *{out} = PyBool_FromLong({tv}); if (!{out}) goto fail;")
                return out
            if cname in ("min", "max") and len(node.args) == 2:
                a = self.emit_expr_newref(node.args[0])
                b = self.emit_expr_newref(node.args[1])
                op = "Py_LT" if cname == "min" else "Py_GT"
                cv = self._next_tmp("mmcmp")
                self._emit(f"int {cv} = PyObject_RichCompareBool({a}, {b}, {op});")
                self._emit(f"if ({cv} < 0) {{ Py_DECREF({a}); Py_DECREF({b}); goto fail; }}")
                self._emit(f"PyObject *{out} = {cv} ? {a} : {b}; Py_DECREF({cv} ? {b} : {a});")
                return out
            if cname == "ord" and len(node.args) == 1:
                a = self.emit_expr_newref(node.args[0])
                self._emit(
                    f'if (!PyUnicode_Check({a}) || PyUnicode_GET_LENGTH({a}) != 1) {{ Py_DECREF({a}); PyErr_SetString(PyExc_TypeError, "ord() expected a character"); goto fail; }}'
                )
                self._emit(f"PyObject *{out} = PyLong_FromUnsignedLong((unsigned long)PyUnicode_READ_CHAR({a}, 0)); Py_DECREF({a});")
                self._emit(f"if (!{out}) goto fail;")
                return out
            if cname in self.helper_py_names:
                arg_vars = [self.emit_expr_newref(a) for a in node.args]
                arr = self._next_tmp("hargs")
                self._emit(f"PyObject *{arr}[{len(arg_vars)}] = {{{', '.join(arg_vars)}}};")
                self._emit(
                    f"PyObject *{out} = PyObject_Vectorcall(_py_helper_{cname}, {arr}, {len(arg_vars)}, NULL);"
                )
                for av in arg_vars:
                    self._emit(f"Py_DECREF({av});")
                self._emit(f"if (!{out}) goto fail;")
                self._mark_mutated()
                return out

        raise ValueError(f"Tier 1 unsupported expr: {ast.dump(node)}")

    def _emit_cond_int(self, test: ast.expr) -> str:
        """Emit C code evaluating a Python truth condition into an `int` (0/1), or `goto fail`."""
        if isinstance(test, ast.Compare):
            op_map = {
                ast.Lt: "Py_LT",
                ast.LtE: "Py_LE",
                ast.Gt: "Py_GT",
                ast.GtE: "Py_GE",
                ast.Eq: "Py_EQ",
                ast.NotEq: "Py_NE",
            }
            if len(test.ops) == 1:
                lv = self.emit_expr_newref(test.left)
                rv = self.emit_expr_newref(test.comparators[0])
                cmp_v = self._next_tmp("cmp")
                self._emit(f"int {cmp_v} = PyObject_RichCompareBool({lv}, {rv}, {op_map[type(test.ops[0])]});")
                self._emit(f"Py_DECREF({lv}); Py_DECREF({rv});")
                self._emit(f"if ({cmp_v} < 0) goto fail;")
                return cmp_v
            res_v = self._next_tmp("chcmp")
            self._emit(f"int {res_v} = 1;")
            cur = self.emit_expr_newref(test.left)
            for idx_op, (op, comp) in enumerate(zip(test.ops, test.comparators)):
                nxt = self.emit_expr_newref(comp)
                cv = self._next_tmp("cmp")
                self._emit(f"if ({res_v}) {{")
                self.indent += 1
                self._emit(f"int {cv} = PyObject_RichCompareBool({cur}, {nxt}, {op_map[type(op)]});")
                self._emit(f"if ({cv} < 0) {{ Py_DECREF({cur}); Py_DECREF({nxt}); goto fail; }}")
                self._emit(f"{res_v} = {cv};")
                self.indent -= 1
                self._emit("}")
                self._emit(f"Py_DECREF({cur});")
                cur = nxt
            self._emit(f"Py_DECREF({cur});")
            return res_v
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._emit_cond_int(test.operand)
            nv = self._next_tmp("not")
            self._emit(f"int {nv} = !{inner};")
            return nv
        if isinstance(test, ast.BoolOp):
            res_v = self._next_tmp("bool")
            is_and = isinstance(test.op, ast.And)
            self._emit(f"int {res_v} = {1 if is_and else 0};")
            for sub in test.values:
                if is_and:
                    self._emit(f"if ({res_v}) {{")
                else:
                    self._emit(f"if (!{res_v}) {{")
                self.indent += 1
                sv = self._emit_cond_int(sub)
                self._emit(f"{res_v} = {sv};")
                self.indent -= 1
                self._emit("}")
            return res_v
        obj = self.emit_expr_newref(test)
        tv = self._next_tmp("truth")
        self._emit(f"int {tv} = PyObject_IsTrue({obj}); Py_DECREF({obj});")
        self._emit(f"if ({tv} < 0) goto fail;")
        return tv

    def emit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return

        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "append"
            and isinstance(stmt.value.func.value, ast.Name)
            and len(stmt.value.args) == 1
            and not stmt.value.keywords
        ):
            lv = stmt.value.func.value.id
            val_obj = self.emit_expr_newref(stmt.value.args[0])
            rc = self._next_tmp("aprc")
            res_v = self._next_tmp("apres")
            self._emit(
                f'if (!v_{lv}) {{ Py_DECREF({val_obj}); PyErr_SetString(PyExc_UnboundLocalError, "cannot access local variable"); goto fail; }}'
            )
            self._emit(f"int {rc};")
            self._emit(
                f'if (PyList_Check(v_{lv})) {{ {rc} = PyList_Append(v_{lv}, {val_obj}); }} else {{ PyObject *{res_v} = PyObject_CallMethod(v_{lv}, "append", "O", {val_obj}); {rc} = ({res_v} != NULL) ? 0 : -1; Py_XDECREF({res_v}); }}'
            )
            self._emit(f"Py_DECREF({val_obj});")
            self._emit(f"if ({rc} < 0) goto fail;")
            self._mark_mutated()
            return

        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr in self._MUTATING_METHODS
            and not stmt.value.keywords
        ):
            obj_ref = self.emit_expr_newref(stmt.value.func.value)
            mname = stmt.value.func.attr
            arg_vars = [self.emit_expr_newref(a) for a in stmt.value.args]
            fn_v = self._next_tmp("meth")
            res_v = self._next_tmp("mres")
            self._emit(f"PyObject *{fn_v} = PyObject_GetAttrString({obj_ref}, {json.dumps(mname)}); Py_DECREF({obj_ref});")
            if arg_vars:
                arr = self._next_tmp("margs")
                decref_args = " ".join(f"Py_DECREF({av});" for av in arg_vars)
                self._emit(f"if (!{fn_v}) {{ {decref_args} goto fail; }}")
                self._emit(f"PyObject *{arr}[{len(arg_vars)}] = {{{', '.join(arg_vars)}}};")
                self._emit(f"PyObject *{res_v} = PyObject_Vectorcall({fn_v}, {arr}, {len(arg_vars)}, NULL);")
                self._emit(f"Py_DECREF({fn_v});")
                for av in arg_vars:
                    self._emit(f"Py_DECREF({av});")
            else:
                self._emit(f"if (!{fn_v}) goto fail;")
                self._emit(f"PyObject *{res_v} = PyObject_Vectorcall({fn_v}, NULL, 0, NULL);")
                self._emit(f"Py_DECREF({fn_v});")
            self._emit(f"if (!{res_v}) goto fail;")
            self._emit(f"Py_DECREF({res_v});")
            self._mark_mutated()
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("Tier 1 only supports single-target Assign")
            target = stmt.targets[0]
            if isinstance(target, (ast.Tuple, ast.List)):
                if isinstance(stmt.value, (ast.Tuple, ast.List)) and len(target.elts) == len(stmt.value.elts):
                    vals = [self.emit_expr_newref(v) for v in stmt.value.elts]
                else:
                    seq = self.emit_expr_newref(stmt.value)
                    fast = self._next_tmp("seq")
                    self._emit(f'PyObject *{fast} = PySequence_Fast({seq}, "cannot unpack"); Py_DECREF({seq});')
                    self._emit(f"if (!{fast}) goto fail;")
                    self._emit(
                        f'if (PySequence_Fast_GET_SIZE({fast}) != {len(target.elts)}) {{ Py_DECREF({fast}); PyErr_SetString(PyExc_ValueError, "wrong number of values to unpack"); goto fail; }}'
                    )
                    vals = []
                    for i_elt in range(len(target.elts)):
                        tv = self._next_tmp("unp")
                        self._emit(f"PyObject *{tv} = Py_NewRef(PySequence_Fast_GET_ITEM({fast}, {i_elt}));")
                        vals.append(tv)
                    self._emit(f"Py_DECREF({fast});")
                for idx_t, (t_elt, val) in enumerate(zip(target.elts, vals)):
                    if isinstance(t_elt, ast.Name):
                        self._emit(f"Py_XDECREF(v_{t_elt.id}); v_{t_elt.id} = {val};")
                    elif isinstance(t_elt, ast.Subscript):
                        container = self.emit_expr_newref(t_elt.value)
                        key = self.emit_expr_newref(t_elt.slice)
                        rc = self._next_tmp("setrc")
                        self._emit(f"int {rc} = PyObject_SetItem({container}, {key}, {val});")
                        self._emit(f"Py_DECREF({container}); Py_DECREF({key}); Py_DECREF({val});")
                        rem_decrefs = " ".join(f"Py_DECREF({rv});" for rv in vals[idx_t + 1 :])
                        if rem_decrefs:
                            self._emit(f"if ({rc} < 0) {{ {rem_decrefs} goto fail; }}")
                        else:
                            self._emit(f"if ({rc} < 0) goto fail;")
                        self._mark_mutated()
                    else:
                        raise ValueError("Tier 1 tuple unpacking only supports Name or Subscript targets")
                return
            if isinstance(target, ast.Subscript):
                container = self.emit_expr_newref(target.value)
                key = self.emit_expr_newref(target.slice)
                val = self.emit_expr_newref(stmt.value)
                rc = self._next_tmp("setrc")
                self._emit(f"int {rc} = PyObject_SetItem({container}, {key}, {val});")
                self._emit(f"Py_DECREF({container}); Py_DECREF({key}); Py_DECREF({val});")
                self._emit(f"if ({rc} < 0) goto fail;")
                self._mark_mutated()
                return
            if isinstance(target, ast.Attribute):
                obj_ref = self.emit_expr_newref(target.value)
                val = self.emit_expr_newref(stmt.value)
                rc = self._next_tmp("satrc")
                self._emit(f"int {rc} = PyObject_SetAttrString({obj_ref}, {json.dumps(target.attr)}, {val});")
                self._emit(f"Py_DECREF({obj_ref}); Py_DECREF({val});")
                self._emit(f"if ({rc} < 0) goto fail;")
                self._mark_mutated()
                return
            if not isinstance(target, ast.Name):
                raise ValueError("Tier 1 only supports Name, Tuple, Subscript, or Attribute Assign")
            name = target.id
            val = self.emit_expr_newref(stmt.value)
            self._emit(f"Py_XDECREF(v_{name}); v_{name} = {val};")
            return

        if isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise ValueError("Tier 1 only supports local AugAssign")
            name = stmt.target.id
            fake = ast.BinOp(left=ast.Name(id=name, ctx=ast.Load()), op=stmt.op, right=stmt.value)
            val = self.emit_expr_newref(fake)
            self._emit(f"Py_XDECREF(v_{name}); v_{name} = {val};")
            return

        if isinstance(stmt, ast.If):
            cmp_v = self._emit_cond_int(stmt.test)
            self._emit(f"if ({cmp_v}) {{")
            self.indent += 1
            for s in stmt.body:
                self.emit_stmt(s)
            self.indent -= 1
            if stmt.orelse:
                self._emit("} else {")
                self.indent += 1
                for s in stmt.orelse:
                    self.emit_stmt(s)
                self.indent -= 1
            self._emit("}")
            return

        if isinstance(stmt, ast.While):
            self._emit("while (1) {")
            self.indent += 1
            cmp_v = self._emit_cond_int(stmt.test)
            self._emit(f"if (!{cmp_v}) break;")
            for s in stmt.body:
                self.emit_stmt(s)
            self.indent -= 1
            self._emit("}")
            return

        if isinstance(stmt, ast.Break):
            self._emit("break;")
            return

        if isinstance(stmt, ast.Continue):
            self._emit("continue;")
            return

        if isinstance(stmt, ast.For):
            if (
                isinstance(stmt.target, ast.Name)
                and isinstance(stmt.iter, ast.Call)
                and self._call_name(stmt.iter) == "range"
            ):
                ivar = stmt.target.id
                rargs = stmt.iter.args
                if len(rargs) == 1:
                    start_s = "0"
                    stop_obj = self.emit_expr_newref(rargs[0])
                    step_s = "1"
                elif len(rargs) == 2:
                    start_obj = self.emit_expr_newref(rargs[0])
                    start_v = self._next_tmp("st")
                    self._emit(f"int _ov_{start_v} = 0; long long {start_v} = PyLong_AsLongLongAndOverflow({start_obj}, &_ov_{start_v}); Py_DECREF({start_obj});")
                    self._emit(f"if (PyErr_Occurred() || _ov_{start_v}) goto fail;")
                    start_s = start_v
                    stop_obj = self.emit_expr_newref(rargs[1])
                    step_s = "1"
                elif len(rargs) == 3:
                    start_obj = self.emit_expr_newref(rargs[0])
                    start_v = self._next_tmp("st")
                    self._emit(f"int _ov_{start_v} = 0; long long {start_v} = PyLong_AsLongLongAndOverflow({start_obj}, &_ov_{start_v}); Py_DECREF({start_obj});")
                    self._emit(f"if (PyErr_Occurred() || _ov_{start_v}) goto fail;")
                    start_s = start_v
                    stop_obj = self.emit_expr_newref(rargs[1])
                    step_obj = self.emit_expr_newref(rargs[2])
                    step_v = self._next_tmp("stp")
                    self._emit(f"int _ov_{step_v} = 0; long long {step_v} = PyLong_AsLongLongAndOverflow({step_obj}, &_ov_{step_v}); Py_DECREF({step_obj});")
                    self._emit(f"if (PyErr_Occurred() || _ov_{step_v}) {{ Py_DECREF({stop_obj}); goto fail; }}")
                    self._emit(
                        f'if ({step_v} == 0) {{ Py_DECREF({stop_obj}); PyErr_SetString(PyExc_ValueError, "range() arg 3 must not be zero"); goto fail; }}'
                    )
                    step_s = step_v
                else:
                    raise ValueError("Tier 1 range() supports 1, 2, or 3 args")

                stop_v = self._next_tmp("sp")
                idx_v = self._next_tmp("ri")
                self._emit(f"int _ov_{stop_v} = 0; long long {stop_v} = PyLong_AsLongLongAndOverflow({stop_obj}, &_ov_{stop_v}); Py_DECREF({stop_obj});")
                self._emit(f"if (PyErr_Occurred() || _ov_{stop_v}) goto fail;")
                if len(rargs) == 3:
                    self._emit(
                        f"for (long long {idx_v} = {start_s}; ({step_s} > 0 ? ({idx_v} < {stop_v}) : ({idx_v} > {stop_v})); {idx_v} += {step_s}) {{"
                    )
                else:
                    self._emit(f"for (long long {idx_v} = {start_s}; {idx_v} < {stop_v}; {idx_v} += {step_s}) {{")
                self.indent += 1
                self._emit(f"Py_XDECREF(v_{ivar}); v_{ivar} = PyLong_FromLongLong({idx_v}); if (!v_{ivar}) goto fail;")
                for s in stmt.body:
                    self.emit_stmt(s)
                self.indent -= 1
                self._emit("}")
                return

            if isinstance(stmt.target, ast.Name):
                ivar = stmt.target.id
                seq_obj = self.emit_expr_newref(stmt.iter)
                iter_v = self._next_tmp("it")
                nxt_v = self._next_tmp("nx")
                self._emit(f"PyObject *{iter_v} = PyObject_GetIter({seq_obj}); Py_DECREF({seq_obj});")
                self._emit(f"if (!{iter_v}) goto fail;")
                self._emit(f"PyObject *{nxt_v};")
                self._emit(f"while (({nxt_v} = PyIter_Next({iter_v})) != NULL) {{")
                self.indent += 1
                self._emit(f"Py_XDECREF(v_{ivar}); v_{ivar} = {nxt_v};")
                for s in stmt.body:
                    self.emit_stmt(s)
                self.indent -= 1
                self._emit("}")
                self._emit(f"Py_DECREF({iter_v});")
                self._emit("if (PyErr_Occurred()) goto fail;")
                return

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                self._emit("ret_obj = Py_NewRef(Py_None); goto cleanup;")
            else:
                rv = self.emit_expr_newref(stmt.value)
                self._emit(f"ret_obj = {rv}; goto cleanup;")
            return

        raise ValueError(f"Tier 1 unsupported stmt: {ast.dump(stmt)}")


def _collect_all_dict_keys(plan: CompilationPlan) -> list[str]:
    keys: set[str] = set()
    for tspec in plan.tiers.values():
        for st in tspec.structs:
            for f in st.fields:
                keys.add(f.name)
    return sorted(keys)


def _emit_inline_helper_c(helper_fn: Callable[..., object]) -> str:
    """Compile a pure numeric helper function into strict (`_helper_`) and Tier 3 fast-math (`_helper_t3_`) C helpers."""
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(helper_fn))
    tree = ast.parse(src)
    fn_node = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
    params = [a.arg for a in fn_node.args.args]
    param_types = {p: "f64" for p in params}
    sig = ", ".join(f"double {p}" for p in params)

    def _render_variant(c_name: str, use_fast_math: bool) -> str:
        emitter = _NativeExprEmitter(
            tier=3,
            param_types=param_types,
            return_type="f64",
            helper_names=set(),
            checked_overflow=False,
            use_unpacked_buffers=True,
            use_fast_math=use_fast_math,
        )
        opt_simd_math.emit_tier3_body(emitter, fn_node.body)

        # Rewrite `*_out_val = X; return EXEC_OK;` into `return X;`
        rendered = emitter.render_lines()
        body_lines: list[str] = []
        i = 0
        while i < len(rendered):
            line = rendered[i]
            m = re.match(r"^(\s*)\*_out_val = (.*);$", line)
            if m and i + 1 < len(rendered) and "return EXEC_OK;" in rendered[i + 1]:
                body_lines.append(f"{m.group(1)}return {m.group(2)};")
                i += 2
                continue
            body_lines.append(line)
            i += 1

        return (
            f"static inline double {c_name}({sig}) {{\n"
            + "\n".join(body_lines)
            + "\n    return 0.0;\n}\n"
        )

    return _render_variant(f"_helper_{fn_node.name}", False) + "\n" + _render_variant(f"_helper_t3_{fn_node.name}", True)


def _is_list_return(ret_type: str) -> bool:
    return ret_type in ("list[f64]", "list[i64]")


def _list_ret_elem_c(ret_type: str) -> str:
    return "int64_t" if ret_type == "list[i64]" else "double"


def _patch_deopt_frees(emitter: _NativeExprEmitter) -> list[str]:
    """Ensure any early DEOPT return frees locally allocated output list buffers."""
    all_lines = emitter.render_lines()
    if not emitter.local_list_vars:
        return all_lines
    declared: set[str] = set()
    patched: list[str] = []
    for ln in all_lines:
        for lv in emitter.local_list_vars:
            if f"*_outbuf_{lv} =" in ln:
                declared.add(lv)
        if "return DEOPT_" in ln and "free(_outbuf_" not in ln and declared:
            frees = " ".join(f"free(_outbuf_{lv});" for lv in sorted(declared))
            patched.append(re.sub(r"return (DEOPT_[A-Z_]+);", f"{{ {frees} return \\1; }}", ln))
        else:
            patched.append(ln)
    return patched


def _append_kernel_call_and_box(
    w: list[str],
    kernel_name: str,
    call_args: list[str],
    return_type: str,
    release_gil: bool,
    check_finite: bool,
    is_zerocopy: bool,
    cleanup_label: str | None = None,
) -> None:
    if _is_list_return(return_type):
        ec = _list_ret_elem_c(return_type)
        w.append(f"    {ec} *_out_buf = NULL; Py_ssize_t _out_len = 0;")
        full_args = call_args + ["&_out_buf", "&_out_len"]
        if release_gil:
            w.append("    Py_BEGIN_ALLOW_THREADS")
            w.append(f"    _st = {kernel_name}({', '.join(full_args)});")
            w.append("    Py_END_ALLOW_THREADS")
        else:
            w.append(f"    _st = {kernel_name}({', '.join(full_args)});")
        if check_finite and return_type == "list[f64]":
            w.append("    if (_st == EXEC_OK && _out_buf) {")
            w.append("        for (Py_ssize_t _fi = 0; _fi < _out_len; _fi++) {")
            w.append("            if (!isfinite(_out_buf[_fi])) { free(_out_buf); _out_buf = NULL; _st = DEOPT_NUMERIC; break; }")
            w.append("        }")
            w.append("    }")
        w.append("    if (_st == EXEC_OK) {")
        if is_zerocopy:
            w.append("        PYBLITZ_STAT_INC(_stat_zerocopy_hits);")
        w.append("        PyObject *_lst = PyList_New(_out_len);")
        w.append("        if (!_lst) { free(_out_buf); _st = EXEC_PYERR; }")
        w.append("        else {")
        w.append("            for (Py_ssize_t _oi = 0; _oi < _out_len; _oi++) {")
        if return_type == "list[i64]":
            w.append("                PyObject *_el = PyLong_FromLongLong((long long)_out_buf[_oi]);")
        else:
            w.append("                PyObject *_el = PyFloat_FromDouble(_out_buf[_oi]);")
        w.append("                if (!_el) { Py_DECREF(_lst); free(_out_buf); _st = EXEC_PYERR; _lst = NULL; break; }")
        w.append("                PyList_SET_ITEM(_lst, _oi, _el);")
        w.append("            }")
        w.append("            if (_lst) { free(_out_buf); *out_obj = _lst; }")
        w.append("        }")
        w.append("    }")
        return

    ret_c = _c_scalar_type(return_type)
    w.append(f"    {ret_c} _res = 0;")
    full_args = call_args + ["&_res"]
    if release_gil:
        w.append("    Py_BEGIN_ALLOW_THREADS")
        w.append(f"    _st = {kernel_name}({', '.join(full_args)});")
        w.append("    Py_END_ALLOW_THREADS")
    else:
        w.append(f"    _st = {kernel_name}({', '.join(full_args)});")
    if check_finite and return_type == "f64":
        w.append("    if (_st == EXEC_OK && !isfinite(_res)) { _st = DEOPT_NUMERIC; }")
    w.append("    if (_st == EXEC_OK) {")
    if is_zerocopy:
        w.append("        PYBLITZ_STAT_INC(_stat_zerocopy_hits);")
    if return_type == "i64":
        w.append("        *out_obj = PyLong_FromLongLong((long long)_res);")
    else:
        w.append("        *out_obj = PyFloat_FromDouble(_res);")
    w.append("        if (!*out_obj) _st = EXEC_PYERR;")
    w.append("    }")


def build_tier3_kernel_signature(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    loop_depth: int,
    force_unpacked: bool = False,
) -> tuple[str, bool]:
    """Return the exact C signature for `_tier3_kernel(...)` and whether SoA unpacking is used."""
    params = [a.arg for a in fn_node.args.args]
    ret_c = _c_scalar_type(spec.return_type)
    use_unpacked = force_unpacked or (loop_depth >= 2)
    k_params: list[str] = []
    for p in params:
        pt = spec.param_types[p]
        dict_keys = _parse_dict_keys(pt)
        if use_unpacked and dict_keys is not None:
            k_params.append(f"Py_ssize_t _len_{p}")
            for k in dict_keys:
                k_params.append(f"const double *restrict _soa_{p}_{k}")
        elif use_unpacked and pt == "list[f64]":
            k_params.append(f"Py_ssize_t _len_{p}")
            k_params.append(f"const double *restrict _buf_{p}")
        elif use_unpacked and pt == "list[i64]":
            k_params.append(f"Py_ssize_t _len_{p}")
            k_params.append(f"const int64_t *restrict _buf_{p}")
        elif pt in ("bytes", "ascii_str"):
            k_params.append(f"Py_ssize_t _len_{p}")
            k_params.append(f"const uint8_t *restrict _buf_{p}")
        elif pt.startswith("list["):
            k_params.append(f"PyObject *{p}")
            k_params.append(f"Py_ssize_t _len_{p}")
        else:
            k_params.append(f"{_c_scalar_type(pt)} {p}")
    if _is_list_return(spec.return_type):
        ec = _list_ret_elem_c(spec.return_type)
        k_params.append(f"{ec} **_out_buf")
        k_params.append("Py_ssize_t *_out_len")
    else:
        k_params.append(f"{ret_c} *_out_val")
    return f"static ExecStatus _tier3_kernel({', '.join(k_params)})", use_unpacked


def _emit_tier3_zerocopy_entry(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    simd_kernel_name: str,
) -> str:
    """Emit zero-copy PEP 3118 buffer (`array('d')`/`memoryview`) & `PackedRecords` SoA entry."""
    params = [a.arg for a in fn_node.args.args]
    ret_c = _c_scalar_type(spec.return_type)
    has_containers = any(t.startswith("list[") for t in spec.param_types.values())
    if not has_containers:
        return ""

    w: list[str] = []
    w.append("static ExecStatus _tier3_zerocopy_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) {")
    w.append(f"    if (nargs != {len(params)}) return DEOPT_TYPE;")

    # Declare Py_buffer slots + acquisition flags upfront for leak-free cleanup
    buf_vars: list[tuple[str, str]] = []  # (buf_name, acquired_flag)
    obj_refs: list[str] = []
    for p in params:
        pt = spec.param_types[p]
        dict_keys = _parse_dict_keys(pt)
        if dict_keys is not None:
            w.append(f"    PyObject *_soa_dict_{p} = NULL;")
            obj_refs.append(f"_soa_dict_{p}")
            for k in dict_keys:
                bname = f"_view_{p}_{k}"
                fname = f"_has_{p}_{k}"
                w.append(f"    Py_buffer {bname}; int {fname} = 0;")
                buf_vars.append((bname, fname))
        elif pt in ("list[f64]", "list[i64]"):
            bname = f"_view_{p}"
            fname = f"_has_{p}"
            w.append(f"    Py_buffer {bname}; int {fname} = 0;")
            buf_vars.append((bname, fname))

    w.append("    ExecStatus _st = EXEC_OK;")
    call_args: list[str] = []

    for idx, p in enumerate(params):
        pt = spec.param_types[p]
        dict_keys = _parse_dict_keys(pt)
        if pt == "i64":
            w.append(f"    if (!PyLong_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    int _ov_{p} = 0;")
            w.append(f"    int64_t {p} = (int64_t)PyLong_AsLongLongAndOverflow(args[{idx}], &_ov_{p});")
            w.append(f"    if (_ov_{p}) {{ _st = DEOPT_OVERFLOW; goto zc_cleanup; }}")
            call_args.append(p)
        elif pt == "f64":
            w.append(f"    double {p};")
            w.append(f"    if (PyFloat_CheckExact(args[{idx}])) {{ {p} = PyFloat_AS_DOUBLE(args[{idx}]); }}")
            w.append(f"    else if (PyLong_CheckExact(args[{idx}])) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(args[{idx}], &_ov); if (_ov) {{ _st = DEOPT_OVERFLOW; goto zc_cleanup; }} {p} = (double)_lv; }}")
            w.append(f"    else {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            call_args.append(p)
        elif pt == "list[f64]":
            w.append(f"    if (!PyObject_CheckBuffer(args[{idx}])) {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    if (PyObject_GetBuffer(args[{idx}], &_view_{p}, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {{ PyErr_Clear(); _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    _has_{p} = 1;")
            w.append(f"    if (_view_{p}.ndim != 1 || _view_{p}.itemsize != (Py_ssize_t)sizeof(double) || !_view_{p}.format || _view_{p}.format[0] != 'd') {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = _view_{p}.shape[0];")
            call_args.extend([f"_len_{p}", f"(const double *)_view_{p}.buf"])
        elif pt == "list[i64]":
            w.append(f"    if (!PyObject_CheckBuffer(args[{idx}])) {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    if (PyObject_GetBuffer(args[{idx}], &_view_{p}, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {{ PyErr_Clear(); _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    _has_{p} = 1;")
            w.append(f"    if (_view_{p}.ndim != 1 || _view_{p}.itemsize != (Py_ssize_t)sizeof(int64_t) || !_view_{p}.format || (_view_{p}.format[0] != 'q' && _view_{p}.format[0] != 'l')) {{ _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = _view_{p}.shape[0];")
            call_args.extend([f"_len_{p}", f"(const int64_t *)_view_{p}.buf"])
        elif dict_keys is not None:
            w.append(f"    _soa_dict_{p} = PyObject_GetAttr(args[{idx}], _ATTR_SOA_COLS);")
            w.append(f"    if (!_soa_dict_{p}) {{ PyErr_Clear(); _st = DEOPT_TYPE; goto zc_cleanup; }}")
            w.append(f"    if (!PyDict_CheckExact(_soa_dict_{p})) {{ _st = DEOPT_DICT_SHAPE; goto zc_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = -1;")
            for k in dict_keys:
                w.append(f"    PyObject *_col_{p}_{k} = PyDict_GetItem(_soa_dict_{p}, _KEY_{k});")
                w.append(f"    if (!_col_{p}_{k} || !PyObject_CheckBuffer(_col_{p}_{k})) {{ _st = DEOPT_DICT_SHAPE; goto zc_cleanup; }}")
                w.append(f"    if (PyObject_GetBuffer(_col_{p}_{k}, &_view_{p}_{k}, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {{ PyErr_Clear(); _st = DEOPT_DICT_SHAPE; goto zc_cleanup; }}")
                w.append(f"    _has_{p}_{k} = 1;")
                w.append(f"    if (_view_{p}_{k}.ndim != 1 || _view_{p}_{k}.itemsize != (Py_ssize_t)sizeof(double) || !_view_{p}_{k}.format || _view_{p}_{k}.format[0] != 'd') {{ _st = DEOPT_DICT_SHAPE; goto zc_cleanup; }}")
                w.append(f"    if (_len_{p} < 0) {{ _len_{p} = _view_{p}_{k}.shape[0]; }} else if (_view_{p}_{k}.shape[0] != _len_{p}) {{ _st = DEOPT_LENGTH; goto zc_cleanup; }}")
            w.append(f"    if (_len_{p} < 0) _len_{p} = 0;")
            call_args.append(f"_len_{p}")
            for k in dict_keys:
                call_args.append(f"(const double *)_view_{p}_{k}.buf")

    list_params = [p for p, t in spec.param_types.items() if t.startswith("list[") and not _parse_dict_keys(t)]
    if spec.custom_c_body:
        if len(list_params) >= 2:
            p0 = list_params[0]
            for other in list_params[1:]:
                w.append(f"    if (_len_{other} != _len_{p0}) {{ _st = DEOPT_LENGTH; goto zc_cleanup; }}")
    else:
        _, coindexed_pairs = _collect_coindexed_length_guards(fn_node, list_params)
        for other, bound_p in coindexed_pairs:
            w.append(f"    if (_len_{other} < _len_{bound_p}) {{ _st = DEOPT_LENGTH; goto zc_cleanup; }}")

    _append_kernel_call_and_box(
        w,
        kernel_name=simd_kernel_name,
        call_args=call_args,
        return_type=spec.return_type,
        release_gil=True,
        check_finite=True,
        is_zerocopy=True,
    )
    w.append("zc_cleanup:")
    for bname, fname in buf_vars:
        w.append(f"    if ({fname}) PyBuffer_Release(&{bname});")
    for oref in obj_refs:
        w.append(f"    Py_XDECREF({oref});")
    w.append("    return _st;")
    w.append("}\n")
    return "\n".join(w)


def _emit_parallel_simd_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    loop_depth: int,
    kernel_name: str,
) -> str:
    """Emit a SIMD + multi-core spin-pool parallel reduction kernel for pure float reductions."""
    return opt_parallel.emit_parallel_float_simd_kernel(
        fn_node,
        spec,
        helper_names,
        loop_depth,
        kernel_name,
        build_tier3_kernel_signature=build_tier3_kernel_signature,
        parse_dict_keys=_parse_dict_keys,
        c_scalar_type=_c_scalar_type,
        collect_coindexed_length_guards=_collect_coindexed_length_guards,
        emitter_cls=_NativeExprEmitter,
    )


def _emit_tier3_wrapper_and_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    trust_elide_entry_gates: bool,
    loop_depth: int,
    parallel_reduction_var: str | None = None,
    allow_parallel: bool = True,
) -> str:
    """Emit Tier 3: Turbo SIMD + optional multi-core pthread parallel reduction + zero-copy."""
    params = [a.arg for a in fn_node.args.args]
    ret_c = _c_scalar_type(spec.return_type)
    has_containers = any(t.startswith("list[") for t in spec.param_types.values())
    kernel_sig, use_unpacked = build_tier3_kernel_signature(fn_node, spec, loop_depth)
    can_parallel = bool(allow_parallel and parallel_reduction_var and spec.return_type == "f64" and not spec.custom_c_body)
    fp_pragma = (
        "#ifdef __clang__\n    #pragma clang fp reassociate(on) contract(fast)\n#endif\n"
        if spec.return_type == "f64"
        else ""
    )
    all_seq_params = [
        p for p, t in spec.param_types.items()
        if (t.startswith("list[") and not _parse_dict_keys(t)) or t in ("bytes", "ascii_str")
    ]
    len_aliases, coindexed_pairs = _collect_coindexed_length_guards(fn_node, all_seq_params)
    hoisted_ge = set(coindexed_pairs)

    multi_par_code = (
        opt_parallel.try_emit_parallel_multi_loop_tier3_kernel(
            fn_node,
            spec,
            helper_names,
            loop_depth,
            kernel_sig,
            parse_dict_keys=_parse_dict_keys,
            c_scalar_type=_c_scalar_type,
            collect_coindexed_length_guards=_collect_coindexed_length_guards,
            emitter_cls=_NativeExprEmitter,
            patch_deopt_frees=_patch_deopt_frees,
        )
        if (allow_parallel and not spec.custom_c_body and not can_parallel and use_unpacked)
        else None
    )

    if spec.custom_c_body:
        indented = "\n".join("    " + ln for ln in spec.custom_c_body.strip().splitlines())
        kernel_code = f"{kernel_sig} {{\n{fp_pragma}{indented}\n    return EXEC_OK;\n}}\n"
    elif can_parallel and (use_unpacked or not has_containers):
        kernel_code = _emit_parallel_simd_kernel(
            fn_node, spec, helper_names, loop_depth, "_tier3_kernel"
        )
    elif multi_par_code is not None:
        kernel_code = multi_par_code
    else:
        emitter = _NativeExprEmitter(
            tier=3,
            param_types=spec.param_types,
            return_type=spec.return_type,
            helper_names=helper_names,
            checked_overflow=False,  # Gate-elided inner loop!
            use_unpacked_buffers=use_unpacked,
            simd_pragmas=(spec.return_type == "f64" and (use_unpacked or not has_containers)),
            hoisted_len_ge=hoisted_ge,
            len_aliases=len_aliases,
            allow_parallel=allow_parallel,
        )
        opt_simd_math.emit_tier3_body(emitter, fn_node.body)

        hoisted_prefix = (
            "\n".join(emitter.hoisted_file_code) + "\n"
            if emitter.hoisted_file_code
            else ""
        )
        kernel_code = (
            f"{hoisted_prefix}{kernel_sig} {{\n{fp_pragma}"
            + "\n".join(_patch_deopt_frees(emitter))
            + "\n    return EXEC_OK;\n}\n"
        )

    # Also emit a pure SIMD (+ parallel) restrict-pointer kernel for zero-copy buffers on O(N) loops
    extra_simd_code = ""
    simd_kernel_name = "_tier3_kernel"
    if has_containers and not use_unpacked:
        simd_kernel_name = "_tier3_simd_kernel"
        if can_parallel:
            extra_simd_code = "\n" + _emit_parallel_simd_kernel(
                fn_node, spec, helper_names, loop_depth, "_tier3_simd_kernel"
            )
        else:
            simd_sig, _ = build_tier3_kernel_signature(fn_node, spec, loop_depth, force_unpacked=True)
            simd_sig = simd_sig.replace("_tier3_kernel", "_tier3_simd_kernel", 1)
            simd_emitter = _NativeExprEmitter(
                tier=3,
                param_types=spec.param_types,
                return_type=spec.return_type,
                helper_names=helper_names,
                checked_overflow=False,
                use_unpacked_buffers=True,
                simd_pragmas=(spec.return_type == "f64"),
                hoisted_len_ge=hoisted_ge,
                len_aliases=len_aliases,
                allow_parallel=allow_parallel,
            )
            opt_simd_math.emit_tier3_body(simd_emitter, fn_node.body)
            extra_simd_code = (
                f"\n{simd_sig} {{\n{fp_pragma}"
                + "\n".join(_patch_deopt_frees(simd_emitter))
                + "\n    return EXEC_OK;\n}\n"
            )

    zerocopy_code = _emit_tier3_zerocopy_entry(fn_node, spec, simd_kernel_name)

    # 2. Entry gate + optional zero-copy dispatch + optional hoisted unpacker wrapper
    w: list[str] = []
    w.append("static ExecStatus _tier3_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) {")
    w.append(f"    if (nargs != {len(params)}) return DEOPT_TYPE;")
    if has_containers:
        # Try zero-copy PEP 3118 buffer / PackedRecords SoA fast path first if arg0 is not a plain PyList
        first_c_idx = next(i for i, p in enumerate(params) if spec.param_types[p].startswith("list["))
        w.append(f"    if (!PyList_CheckExact(args[{first_c_idx}])) {{")
        w.append("        return _tier3_zerocopy_entry(args, nargs, out_obj);")
        w.append("    }")

    cleanup_frees: list[str] = []
    call_args: list[str] = []
    has_containers = any(t.startswith("list[") for t in spec.param_types.values())

    # Declare pointers upfront so `goto t3_cleanup` can safely free everything
    if use_unpacked:
        for p in params:
            pt = spec.param_types[p]
            dict_keys = _parse_dict_keys(pt)
            if dict_keys is not None:
                for k in dict_keys:
                    w.append(f"    double *_soa_{p}_{k} = NULL;")
                    cleanup_frees.append(f"_soa_{p}_{k}")
            elif pt == "list[f64]":
                w.append(f"    double _stack_{p}[256];")
                w.append(f"    double *_buf_{p} = NULL;")
                cleanup_frees.append(f"(_buf_{p} != _stack_{p} ? _buf_{p} : NULL)")
            elif pt == "list[i64]":
                w.append(f"    int64_t _stack_{p}[256];")
                w.append(f"    int64_t *_buf_{p} = NULL;")
                cleanup_frees.append(f"(_buf_{p} != _stack_{p} ? _buf_{p} : NULL)")

    w.append("    ExecStatus _st = EXEC_OK;")

    for idx, p in enumerate(params):
        pt = spec.param_types[p]
        dict_keys = _parse_dict_keys(pt)
        if pt == "i64":
            if trust_elide_entry_gates and not has_containers:
                w.append(f"    int64_t {p} = (int64_t)PyLong_AsLongLong(args[{idx}]);")
                w.append(f"    if (PyErr_Occurred()) {{ PyErr_Clear(); _st = DEOPT_OVERFLOW; goto t3_cleanup; }}")
            else:
                w.append(f"    if (!PyLong_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
                w.append(f"    int _ov_{p} = 0;")
                w.append(f"    int64_t {p} = (int64_t)PyLong_AsLongLongAndOverflow(args[{idx}], &_ov_{p});")
                w.append(f"    if (_ov_{p}) {{ _st = DEOPT_OVERFLOW; goto t3_cleanup; }}")
            call_args.append(p)
        elif pt == "f64":
            if trust_elide_entry_gates and not has_containers:
                w.append(f"    double {p} = PyFloat_CheckExact(args[{idx}]) ? PyFloat_AS_DOUBLE(args[{idx}]) : PyFloat_AsDouble(args[{idx}]);")
                w.append(f"    if (PyErr_Occurred()) {{ PyErr_Clear(); _st = DEOPT_TYPE; goto t3_cleanup; }}")
            else:
                w.append(f"    double {p};")
                w.append(f"    if (PyFloat_CheckExact(args[{idx}])) {{ {p} = PyFloat_AS_DOUBLE(args[{idx}]); }}")
                w.append(f"    else if (PyLong_CheckExact(args[{idx}])) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(args[{idx}], &_ov); if (_ov) {{ _st = DEOPT_OVERFLOW; goto t3_cleanup; }} {p} = (double)_lv; }}")
                w.append(f"    else {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            call_args.append(p)
        elif pt == "bytes":
            w.append(f"    const uint8_t *_buf_{p} = NULL; Py_ssize_t _len_{p} = 0;")
            w.append(f"    if (PyBytes_CheckExact(args[{idx}])) {{ _buf_{p} = (const uint8_t *)PyBytes_AS_STRING(args[{idx}]); _len_{p} = PyBytes_GET_SIZE(args[{idx}]); }}")
            w.append(f"    else if (PyByteArray_CheckExact(args[{idx}])) {{ _buf_{p} = (const uint8_t *)PyByteArray_AS_STRING(args[{idx}]); _len_{p} = PyByteArray_GET_SIZE(args[{idx}]); }}")
            w.append(f"    else {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif pt == "ascii_str":
            w.append(f"    if (!PyUnicode_CheckExact(args[{idx}]) || !PyUnicode_IS_ASCII(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = PyUnicode_GET_LENGTH(args[{idx}]);")
            w.append(f"    const uint8_t *_buf_{p} = (const uint8_t *)PyUnicode_1BYTE_DATA(args[{idx}]);")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif not use_unpacked and pt.startswith("list["):
            # Zero-malloc streaming entry gate for single-pass O(N) loops
            w.append(f"    if (!PyList_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = PyList_GET_SIZE(args[{idx}]);")
            call_args.extend([f"args[{idx}]", f"_len_{p}"])
        elif pt == "list[f64]":
            w.append(f"    if (!PyList_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = PyList_GET_SIZE(args[{idx}]);")
            w.append(f"    _buf_{p} = (_len_{p} <= 256) ? _stack_{p} : (double *)malloc((size_t)(_len_{p} > 0 ? _len_{p} : 1) * sizeof(double));")
            w.append(f"    if (!_buf_{p}) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    for (Py_ssize_t _i = 0; _i < _len_{p}; _i++) {{")
            w.append(f"        PyObject *_it = PyList_GET_ITEM(args[{idx}], _i);")
            w.append(f"        if (PyFloat_CheckExact(_it)) {{ _buf_{p}[_i] = PyFloat_AS_DOUBLE(_it); }}")
            w.append(f"        else if (PyLong_CheckExact(_it)) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(_it, &_ov); if (_ov) {{ _st = DEOPT_OVERFLOW; goto t3_cleanup; }} _buf_{p}[_i] = (double)_lv; }}")
            w.append(f"        else {{ _st = DEOPT_ELEMENT; goto t3_cleanup; }}")
            w.append("    }")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif pt == "list[i64]":
            w.append(f"    if (!PyList_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = PyList_GET_SIZE(args[{idx}]);")
            w.append(f"    _buf_{p} = (_len_{p} <= 256) ? _stack_{p} : (int64_t *)malloc((size_t)(_len_{p} > 0 ? _len_{p} : 1) * sizeof(int64_t));")
            w.append(f"    if (!_buf_{p}) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    for (Py_ssize_t _i = 0; _i < _len_{p}; _i++) {{")
            w.append(f"        PyObject *_it = PyList_GET_ITEM(args[{idx}], _i);")
            w.append(f"        if (!PyLong_CheckExact(_it)) {{ _st = DEOPT_ELEMENT; goto t3_cleanup; }}")
            w.append(f"        int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(_it, &_ov);")
            w.append(f"        if (_ov) {{ _st = DEOPT_OVERFLOW; goto t3_cleanup; }}")
            w.append(f"        _buf_{p}[_i] = (int64_t)_lv;")
            w.append("    }")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif dict_keys is not None:
            w.append(f"    if (!PyList_CheckExact(args[{idx}])) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    Py_ssize_t _len_{p} = PyList_GET_SIZE(args[{idx}]);")
            w.append(f"    size_t _alloc_{p} = (size_t)(_len_{p} > 0 ? _len_{p} : 1);")
            for k in dict_keys:
                w.append(f"    _soa_{p}_{k} = (double *)malloc(_alloc_{p} * sizeof(double));")
                w.append(f"    if (!_soa_{p}_{k}) {{ _st = DEOPT_TYPE; goto t3_cleanup; }}")
            w.append(f"    for (Py_ssize_t _i = 0; _i < _len_{p}; _i++) {{")
            w.append(f"        PyObject *_d = PyList_GET_ITEM(args[{idx}], _i);")
            w.append(f"        if (!PyDict_CheckExact(_d)) {{ _st = DEOPT_DICT_SHAPE; goto t3_cleanup; }}")
            for k in dict_keys:
                w.append(f"        PyObject *_v_{k} = PyDict_GetItem(_d, _KEY_{k});")
                w.append(f"        if (!_v_{k}) {{ _st = DEOPT_DICT_SHAPE; goto t3_cleanup; }}")
                w.append(f"        if (PyFloat_CheckExact(_v_{k})) {{ _soa_{p}_{k}[_i] = PyFloat_AS_DOUBLE(_v_{k}); }}")
                w.append(f"        else if (PyLong_CheckExact(_v_{k})) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(_v_{k}, &_ov); if (_ov) {{ _st = DEOPT_OVERFLOW; goto t3_cleanup; }} _soa_{p}_{k}[_i] = (double)_lv; }}")
                w.append(f"        else {{ _st = DEOPT_DICT_SHAPE; goto t3_cleanup; }}")
            w.append("    }")
            call_args.append(f"_len_{p}")
            for k in dict_keys:
                call_args.append(f"_soa_{p}_{k}")

    # Hoisted length compatibility checks only for co-indexed container pairs
    list_params = [p for p, t in spec.param_types.items() if t.startswith("list[") and not _parse_dict_keys(t)]
    if spec.custom_c_body:
        if len(list_params) >= 2:
            p0 = list_params[0]
            for other in list_params[1:]:
                w.append(f"    if (_len_{other} != _len_{p0}) {{ _st = DEOPT_LENGTH; goto t3_cleanup; }}")
    else:
        for other, bound_p in coindexed_pairs:
            w.append(f"    if (_len_{other} < _len_{bound_p}) {{ _st = DEOPT_LENGTH; goto t3_cleanup; }}")

    _append_kernel_call_and_box(
        w,
        kernel_name="_tier3_kernel",
        call_args=call_args,
        return_type=spec.return_type,
        release_gil=use_unpacked or (
            can_parallel and all(t in ("i64", "f64") for t in spec.param_types.values())
        ),
        check_finite=True,
        is_zerocopy=False,
    )
    w.append("t3_cleanup:")
    for free_expr in cleanup_frees:
        w.append(f"    free({free_expr});")
    w.append("    return _st;")
    w.append("}\n")
    return kernel_code + extra_simd_code + "\n" + zerocopy_code + "\n" + "\n".join(w)


def _emit_tier2_parallel_i64_kernel(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    k_params: list[str],
    outer_for_idx: int,
    stmts: list[ast.stmt],
    outer_for: ast.For,
) -> str:
    """Emit a multi-core pthread block-cyclic parallel Tier 2 checked i64 reduction kernel."""
    params = [a.arg for a in fn_node.args.args]
    param_decls = [(f"{_c_scalar_type(spec.param_types[p])} {p}", p) for p in params]

    seq_emitter = _NativeExprEmitter(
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

    slice_emitter = _NativeExprEmitter(
        tier=2,
        param_types=spec.param_types,
        return_type="i64",
        helper_names=helper_names,
        checked_overflow=True,
        use_unpacked_buffers=False,
        parallel_slice_mode="work_steal",
    )
    for stmt in fn_node.body:
        slice_emitter.emit_stmt(stmt)

    # Pre-loop emitter to compute exact outer range bounds with full overflow checks
    pre_emitter = _NativeExprEmitter(
        tier=2,
        param_types=spec.param_types,
        return_type="i64",
        helper_names=helper_names,
        checked_overflow=True,
        use_unpacked_buffers=False,
        parallel_slice_mode=None,
    )
    for pre_s in stmts[:outer_for_idx]:
        pre_emitter.emit_stmt(pre_s)
    assert isinstance(outer_for.iter, ast.Call)
    rargs = outer_for.iter.args
    if len(rargs) == 1:
        par_start_c = "((int64_t)0)"
        par_stop_c, _ = pre_emitter.emit_expr(rargs[0])
    else:
        par_start_c, _ = pre_emitter.emit_expr(rargs[0])
        par_stop_c, _ = pre_emitter.emit_expr(rargs[1])
    pre_emitter._emit(f"const int64_t __par_start = (int64_t)({par_start_c});")
    pre_emitter._emit(f"const int64_t __par_stop = (int64_t)({par_stop_c});")
    for hname in sorted(pre_emitter.hoisted_scalars):
        pre_emitter._emit(f"(void){hname};")

    slice_params = ", ".join(
        [d for d, _ in param_decls]
        + ["int _par_tid", "int _par_nt", "_Atomic int64_t *_par_cursor", "int64_t *_out_val"]
    )
    struct_fields = "\n".join(f"    {d};" for d, _ in param_decls)
    ctx_init = "\n".join(f"    ctx.{n} = {n};" for _, n in param_decls)
    tramp_args = ", ".join(f"c->{n}" for _, n in param_decls)
    seq_call_args = ", ".join([n for _, n in param_decls] + ["_out_val"])

    return f"""
static ExecStatus _tier2_kernel_seq({', '.join(k_params)}) {{
{chr(10).join(_patch_deopt_frees(seq_emitter))}
    return EXEC_OK;
}}

static ExecStatus _tier2_kernel_slice({slice_params}) {{
    (void)_par_tid;
{chr(10).join(_patch_deopt_frees(slice_emitter))}
    return EXEC_OK;
}}

typedef struct {{
{struct_fields}
    _Atomic int64_t cursor;
    int64_t partials[PYBLITZ_MAX_THREADS];
    ExecStatus statuses[PYBLITZ_MAX_THREADS];
}} _tier2_ParCtx;

static void _tier2_trampoline(void *vctx, int tid, int nt) {{
    _tier2_ParCtx *c = (_tier2_ParCtx *)vctx;
    c->partials[tid] = 0;
    c->statuses[tid] = _tier2_kernel_slice({tramp_args}, tid, nt, &c->cursor, &c->partials[tid]);
}}

static ExecStatus _tier2_kernel({', '.join(k_params)}) {{
{chr(10).join(pre_emitter.render_lines())}
    const int64_t __par_margin = (int64_t)(PYBLITZ_MAX_THREADS * 32 + 64);
    if (__par_stop <= __par_start ||
        __par_start > INT64_MAX - __par_margin ||
        __par_stop > INT64_MAX - __par_margin) {{
        return _tier2_kernel_seq({seq_call_args});
    }}
    const unsigned __int128 __par_span = (unsigned __int128)((__int128)__par_stop - (__int128)__par_start);
    if (__par_span < (unsigned __int128)48ULL ||
        __par_span > (unsigned __int128)(INT64_MAX - __par_margin)) {{
        return _tier2_kernel_seq({seq_call_args});
    }}
    _tier2_ParCtx ctx;
{ctx_init}
    atomic_init(&ctx.cursor, (int64_t)0);
    int req_nt = (__par_span < (unsigned __int128)256ULL) ? 8 : PYBLITZ_MAX_THREADS;
    int nt = 1;
    Py_BEGIN_ALLOW_THREADS
    nt = _pyblitz_pool_run(_tier2_trampoline, &ctx, req_nt);
    Py_END_ALLOW_THREADS
    PYBLITZ_STAT_INC(_stat_parallel_hits);
    int64_t _acc = 0;
    for (int _t = 0; _t < nt; _t++) {{
        if (ctx.statuses[_t] != EXEC_OK) return ctx.statuses[_t];
        if (__builtin_add_overflow(_acc, ctx.partials[_t], &_acc)) return DEOPT_OVERFLOW;
    }}
    *_out_val = _acc;
    return EXEC_OK;
}}
"""


def _emit_tier2_gated(
    fn_node: ast.FunctionDef,
    spec: TierSpec,
    helper_names: set[str],
    loop_depth: int = 0,
    parallel_reduction_var: str | None = None,
    allow_parallel: bool = True,
) -> str:
    """Emit Tier 2: gated speculative C function with exact-type & overflow guards."""
    params = [a.arg for a in fn_node.args.args]
    ret_c = _c_scalar_type(spec.return_type)

    par_int_res = (
        opt_parallel.try_emit_tier2_parallel_int_kernel(
            fn_node,
            spec,
            helper_names,
            loop_depth,
            parallel_reduction_var,
            c_scalar_type=_c_scalar_type,
            emitter_cls=_NativeExprEmitter,
            patch_deopt_frees=_patch_deopt_frees,
        )
        if allow_parallel
        else None
    )
    release_gil_t2 = False
    if par_int_res is not None:
        kernel_code, release_gil_t2 = par_int_res
    else:
        k_params: list[str] = []
        for p in params:
            pt = spec.param_types[p]
            if pt in ("bytes", "ascii_str"):
                k_params.append(f"Py_ssize_t _len_{p}")
                k_params.append(f"const uint8_t *restrict _buf_{p}")
            elif pt.startswith("list["):
                k_params.append(f"PyObject *{p}")
                k_params.append(f"Py_ssize_t _len_{p}")
            else:
                k_params.append(f"{_c_scalar_type(pt)} {p}")
        if _is_list_return(spec.return_type):
            ec = _list_ret_elem_c(spec.return_type)
            k_params.append(f"{ec} **_out_buf")
            k_params.append("Py_ssize_t *_out_len")
        else:
            k_params.append(f"{ret_c} *_out_val")

        emitter = _NativeExprEmitter(
            tier=2,
            param_types=spec.param_types,
            return_type=spec.return_type,
            helper_names=helper_names,
            checked_overflow=True,  # Always check int64 overflow in Tier 2!
            use_unpacked_buffers=False,  # Per-element guarded access!
            allow_parallel=allow_parallel,
        )
        emitter.allow_parallel_lcg = allow_parallel
        for stmt in fn_node.body:
            emitter.emit_stmt(stmt)
        file_scope_prefix = "\n".join(getattr(emitter, "file_scope_code", []))
        if file_scope_prefix:
            file_scope_prefix += "\n"
        kernel_code = (
            file_scope_prefix
            + f"static ExecStatus _tier2_kernel({', '.join(k_params)}) {{\n"
            + "\n".join(_patch_deopt_frees(emitter))
            + "\n    return EXEC_OK;\n}\n"
        )

    w: list[str] = []
    w.append("static ExecStatus _tier2_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) {")
    w.append(f"    if (nargs != {len(params)}) return DEOPT_TYPE;")
    call_args: list[str] = []
    for idx, p in enumerate(params):
        pt = spec.param_types[p]
        if pt == "i64":
            w.append(f"    if (!PyLong_CheckExact(args[{idx}])) return DEOPT_TYPE;")
            w.append(f"    int _ov_{p} = 0;")
            w.append(f"    int64_t {p} = (int64_t)PyLong_AsLongLongAndOverflow(args[{idx}], &_ov_{p});")
            w.append(f"    if (_ov_{p}) return DEOPT_OVERFLOW;")
            call_args.append(p)
        elif pt == "f64":
            w.append(f"    double {p};")
            w.append(f"    if (PyFloat_CheckExact(args[{idx}])) {{ {p} = PyFloat_AS_DOUBLE(args[{idx}]); }}")
            w.append(f"    else if (PyLong_CheckExact(args[{idx}])) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(args[{idx}], &_ov); if (_ov) return DEOPT_OVERFLOW; {p} = (double)_lv; }}")
            w.append(f"    else return DEOPT_TYPE;")
            call_args.append(p)
        elif pt == "bytes":
            w.append(f"    const uint8_t *_buf_{p} = NULL; Py_ssize_t _len_{p} = 0;")
            w.append(f"    if (PyBytes_CheckExact(args[{idx}])) {{ _buf_{p} = (const uint8_t *)PyBytes_AS_STRING(args[{idx}]); _len_{p} = PyBytes_GET_SIZE(args[{idx}]); }}")
            w.append(f"    else if (PyByteArray_CheckExact(args[{idx}])) {{ _buf_{p} = (const uint8_t *)PyByteArray_AS_STRING(args[{idx}]); _len_{p} = PyByteArray_GET_SIZE(args[{idx}]); }}")
            w.append(f"    else return DEOPT_TYPE;")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif pt == "ascii_str":
            w.append(f"    if (!PyUnicode_CheckExact(args[{idx}]) || !PyUnicode_IS_ASCII(args[{idx}])) return DEOPT_TYPE;")
            w.append(f"    Py_ssize_t _len_{p} = PyUnicode_GET_LENGTH(args[{idx}]);")
            w.append(f"    const uint8_t *_buf_{p} = (const uint8_t *)PyUnicode_1BYTE_DATA(args[{idx}]);")
            call_args.extend([f"_len_{p}", f"_buf_{p}"])
        elif pt.startswith("list["):
            w.append(f"    if (!PyList_CheckExact(args[{idx}])) return DEOPT_TYPE;")
            w.append(f"    Py_ssize_t _len_{p} = PyList_GET_SIZE(args[{idx}]);")
            call_args.extend([f"args[{idx}]", f"_len_{p}"])

    w.append("    ExecStatus _st = EXEC_OK;")
    _append_kernel_call_and_box(
        w,
        kernel_name="_tier2_kernel",
        call_args=call_args,
        return_type=spec.return_type,
        release_gil=release_gil_t2,
        check_finite=False,
        is_zerocopy=False,
    )
    w.append("    return _st;")
    w.append("}\n")
    return kernel_code + "\n" + "\n".join(w)


def _emit_tier1_atomic_inplace(
    fn_node: ast.FunctionDef,
    target_param: str,
    helper_py_names: list[str],
) -> str:
    """Emit Tier 1 with Two-Phase Atomic Validate-Then-Mutate for single-container elementwise loops.

    Guarantees:
      1. Fast Path A (zero-copy writable PEP 3118 `array('d')`):
         Phase 1 computes all new doubles into a temporary buffer while checking domain & `isfinite`.
         Phase 2 commits via `memcpy` only if every element succeeds.
      2. Fast Path B (`PyList_CheckExact`):
         Phase 1 validates exact float/int types & computes all new doubles into a temporary buffer
         with ZERO writes to `xs`.
         Phase 2 pre-allocates all `PyFloat` objects first (OOM leaves `xs` untouched), then
         infallibly swaps pointers and decrefs old elements.
      3. Generic Atomic Fallback (`PyObject*` C-API):
         Also runs two-phase (compute all `PyObject*` results via `PyNumber_*` first, commit only
         if all succeed). On any exception (e.g. `TypeError` on `[1.0, 2.0, "trap", 4.0]`), frees
         temporary results and propagates the exact Python exception (`EXEC_PYERR`) with ZERO
         elements of `xs` modified!
    """
    params = [a.arg for a in fn_node.args.args]
    target_idx = params.index(target_param)
    scalar_params = [(idx, p) for idx, p in enumerate(params) if p != target_param]

    stmts = [
        s
        for s in fn_node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    for_pos = next(idx for idx, s in enumerate(stmts) if isinstance(s, ast.For))
    pre_stmts = stmts[:for_pos]
    for_stmt = stmts[for_pos]
    assert isinstance(for_stmt, ast.For) and isinstance(for_stmt.target, ast.Name)
    ivar = for_stmt.target.id
    post_stmt = stmts[for_pos + 1] if (for_pos + 1 < len(stmts)) else None

    # Identify the single elementwise mutation statement inside `for_stmt.body`
    mut_idx = -1
    mut_rhs: ast.expr | None = None
    for b_idx, b_stmt in enumerate(for_stmt.body):
        if isinstance(b_stmt, ast.Assign) and len(b_stmt.targets) == 1 and isinstance(b_stmt.targets[0], ast.Subscript):
            mut_idx = b_idx
            mut_rhs = b_stmt.value
            break
        if isinstance(b_stmt, ast.AugAssign) and isinstance(b_stmt.target, ast.Subscript):
            mut_idx = b_idx
            mut_rhs = ast.BinOp(
                left=ast.Subscript(
                    value=ast.Name(id=target_param, ctx=ast.Load()),
                    slice=ast.Name(id=ivar, ctx=ast.Load()),
                    ctx=ast.Load(),
                ),
                op=b_stmt.op,
                right=b_stmt.value,
            )
            break
    assert mut_idx >= 0 and mut_rhs is not None

    # Determine whether the RHS expression is safe for the float64 boxing fast path
    def _is_float_producing_ast(expr: ast.expr) -> tuple[bool, bool, bool]:
        """Return (has_static_float, references_target_elem, may_return_int_from_float)."""
        has_float = False
        refs_elem = False
        may_int = False
        for node in ast.walk(expr):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                has_float = True
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                has_float = True
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == target_param:
                refs_elem = True
            elif isinstance(node, ast.Call):
                cn = _NativeExprEmitter._call_name(node)
                if cn in (
                    "sqrt", "sin", "cos", "exp", "log", "fabs", "float",
                    "math.sqrt", "math.sin", "math.cos", "math.exp", "math.log", "math.fabs",
                ):
                    has_float = True
                elif cn in ("int", "bool", "ord"):
                    may_int = True
        return has_float, refs_elem, may_int

    static_float_rhs, rhs_refs_elem, rhs_may_int = _is_float_producing_ast(mut_rhs)
    allow_fast_float = not rhs_may_int

    # Build native C lines for pre_stmts, loop body (computing `_new_v`), and post_stmt
    native_param_types: dict[str, str] = {target_param: "list[f64]"}
    for _, sp in scalar_params:
        native_param_types[sp] = "f64"

    # Detect return type for fast path
    fast_ret_kind = "none"  # "none" | "len_target" | "i64" | "f64"
    len_aliases: set[str] = set()
    for ps in pre_stmts:
        if (
            isinstance(ps, ast.Assign)
            and len(ps.targets) == 1
            and isinstance(ps.targets[0], ast.Name)
            and isinstance(ps.value, ast.Call)
            and _NativeExprEmitter._call_name(ps.value) == "len"
            and len(ps.value.args) == 1
            and isinstance(ps.value.args[0], ast.Name)
            and ps.value.args[0].id == target_param
        ):
            len_aliases.add(ps.targets[0].id)

    if isinstance(post_stmt, ast.Return) and post_stmt.value is not None:
        rv_node = post_stmt.value
        if (
            isinstance(rv_node, ast.Call)
            and _NativeExprEmitter._call_name(rv_node) == "len"
            and len(rv_node.args) == 1
            and isinstance(rv_node.args[0], ast.Name)
            and rv_node.args[0].id == target_param
        ) or (isinstance(rv_node, ast.Name) and rv_node.id in len_aliases):
            fast_ret_kind = "len_target"
        else:
            fast_ret_kind = "expr"

    def _rewrite_deopts(lines: list[str], label: str) -> list[str]:
        out_l: list[str] = []
        for ln in lines:
            if "return DEOPT_" in ln:
                out_l.append(re.sub(r"return (DEOPT_[A-Z_]+);", f"{{ _deopt_st = \\1; goto {label}; }}", ln))
            else:
                out_l.append(ln)
        return out_l

    # Emit fast-path pre-loop & loop-body C via _NativeExprEmitter (if supported)
    fast_ok = allow_fast_float
    pre_decls: list[str] = []
    pre_code: list[str] = []
    body_decls: list[str] = []
    body_code_zc: list[str] = []
    body_code_list: list[str] = []
    ret_code: list[str] = []
    ret_is_i64 = False

    if fast_ok:
        try:
            pre_em = _NativeExprEmitter(
                tier=2,
                param_types=native_param_types,
                return_type="f64",
                helper_names=set(),
                checked_overflow=True,
                use_unpacked_buffers=True,
            )
            for ps in pre_stmts:
                pre_em.emit_stmt(ps)
            pre_decls = [f"        {ct} {nm} = 0;" for nm, ct in pre_em.hoisted_scalars.items()]
            pre_code = ["    " + ln for ln in pre_em.lines]

            body_em = _NativeExprEmitter(
                tier=2,
                param_types=native_param_types,
                return_type="f64",
                helper_names=set(),
                checked_overflow=True,
                use_unpacked_buffers=True,
            )
            body_em.var_types.update(pre_em.var_types)
            body_em.var_types[ivar] = "i64"
            body_em.nonneg_loop_vars.add(ivar)
            body_em.var_bound_list[ivar] = target_param
            for b_idx, b_stmt in enumerate(for_stmt.body):
                if b_idx == mut_idx:
                    rhs_val, _ = body_em.emit_expr(mut_rhs)
                    body_em._emit(f"double _new_v = (double)({rhs_val});")
                else:
                    body_em.emit_stmt(b_stmt)
            body_decls = [f"            {ct} {nm} = 0;" for nm, ct in body_em.hoisted_scalars.items()]
            raw_body_lines = ["        " + ln for ln in body_em.lines]
            body_code_zc = _rewrite_deopts(raw_body_lines, "atomic_zc_deopt")
            elem_pat = f"_buf_{target_param}[{ivar}]"
            body_code_list = _rewrite_deopts(
                [ln.replace(elem_pat, "_elem_v") for ln in raw_body_lines],
                "atomic_list_deopt",
            )

            if fast_ret_kind == "expr" and isinstance(post_stmt, ast.Return) and post_stmt.value is not None:
                ret_em = _NativeExprEmitter(
                    tier=2,
                    param_types=native_param_types,
                    return_type="f64",
                    helper_names=set(),
                    checked_overflow=True,
                    use_unpacked_buffers=True,
                )
                ret_em.var_types.update(pre_em.var_types)
                rval, rtype = ret_em.emit_expr(post_stmt.value)
                ret_is_i64 = rtype == "i64"
                ret_code = ["    " + ln for ln in ret_em.render_lines()]
                if ret_is_i64:
                    ret_code.append(f"        *out_obj = PyLong_FromLongLong((long long)({rval}));")
                else:
                    ret_code.append(f"        *out_obj = PyFloat_FromDouble((double)({rval}));")
                ret_code.append("        return *out_obj ? EXEC_OK : EXEC_PYERR;")
        except Exception:
            fast_ok = False

    def _emit_fast_return(indent: str = "        ") -> list[str]:
        if fast_ret_kind == "none":
            return [f"{indent}*out_obj = Py_NewRef(Py_None);", f"{indent}return EXEC_OK;"]
        if fast_ret_kind == "len_target":
            return [
                f"{indent}*out_obj = PyLong_FromSsize_t(_len_{target_param});",
                f"{indent}return *out_obj ? EXEC_OK : EXEC_PYERR;",
            ]
        return _rewrite_deopts(ret_code, "atomic_generic_fallback")

    w: list[str] = []
    if fast_ok:
        w.append("""
static _Thread_local double *_pyblitz_tls_f64_buf = NULL;
static _Thread_local Py_ssize_t _pyblitz_tls_f64_cap = 0;
static _Thread_local PyObject **_pyblitz_tls_obj_buf = NULL;
static _Thread_local Py_ssize_t _pyblitz_tls_obj_cap = 0;

static inline double *_pyblitz_acquire_tls_f64(Py_ssize_t n, int *is_heap_temp) {
    if (n <= 0) { *is_heap_temp = 0; return NULL; }
    if (__builtin_expect(n <= (1 << 20), 1)) {
        if (__builtin_expect(n > _pyblitz_tls_f64_cap, 0)) {
            Py_ssize_t new_cap = _pyblitz_tls_f64_cap ? _pyblitz_tls_f64_cap : 1024;
            while (new_cap < n) new_cap *= 2;
            if (new_cap > (1 << 20)) new_cap = (1 << 20);
            double *nb = (double *)realloc(_pyblitz_tls_f64_buf, (size_t)new_cap * sizeof(double));
            if (!nb) return NULL;
            _pyblitz_tls_f64_buf = nb;
            _pyblitz_tls_f64_cap = new_cap;
        }
        *is_heap_temp = 0;
        return _pyblitz_tls_f64_buf;
    }
    *is_heap_temp = 1;
    return (double *)malloc((size_t)n * sizeof(double));
}

static inline PyObject **_pyblitz_acquire_tls_obj(Py_ssize_t n, int *is_heap_temp) {
    if (n <= 0) { *is_heap_temp = 0; return NULL; }
    if (__builtin_expect(n <= (1 << 20), 1)) {
        if (__builtin_expect(n > _pyblitz_tls_obj_cap, 0)) {
            Py_ssize_t new_cap = _pyblitz_tls_obj_cap ? _pyblitz_tls_obj_cap : 1024;
            while (new_cap < n) new_cap *= 2;
            if (new_cap > (1 << 20)) new_cap = (1 << 20);
            PyObject **nb = (PyObject **)realloc(_pyblitz_tls_obj_buf, (size_t)new_cap * sizeof(PyObject *));
            if (!nb) return NULL;
            _pyblitz_tls_obj_buf = nb;
            _pyblitz_tls_obj_cap = new_cap;
        }
        *is_heap_temp = 0;
        return _pyblitz_tls_obj_buf;
    }
    *is_heap_temp = 1;
    return (PyObject **)malloc((size_t)n * sizeof(PyObject *));
}
""")
    w.append("static ExecStatus _tier1_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) {")
    w.append(f"    if (nargs != {len(params)}) return DEOPT_TYPE;")

    if fast_ok:
        can_vectorize_zc = not any("atomic_zc_deopt" in ln for ln in body_code_zc)
        w.append("    /* --- Two-Phase Atomic Validate-Then-Mutate Fast Path (Zero partial mutation on deopt) --- */")
        w.append("    {")
        w.append("        ExecStatus _deopt_st = DEOPT_TYPE;")
        w.append(f"        int _has_float_param = {1 if static_float_rhs else 0};")
        w.append("        int _scalars_ok = 1;")
        for s_idx, sp in scalar_params:
            w.append(f"        double {sp} = 0.0;")
            w.append(f"        if (PyFloat_CheckExact(args[{s_idx}])) {{ {sp} = PyFloat_AS_DOUBLE(args[{s_idx}]); _has_float_param = 1; }}")
            w.append(f"        else if (PyLong_CheckExact(args[{s_idx}])) {{ int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(args[{s_idx}], &_ov); if (_ov) {{ _deopt_st = DEOPT_OVERFLOW; _scalars_ok = 0; }} else {{ {sp} = (double)_lv; }} }}")
            w.append("        else { _deopt_st = DEOPT_TYPE; _scalars_ok = 0; }")

        w.append("        if (_scalars_ok) {")
        w.append(f"            PyObject *_tgt_obj = args[{target_idx}];")

        # Fast Path B: Exact Python list (most common in boxed workloads)
        w.append("            if (__builtin_expect(PyList_CheckExact(_tgt_obj), 1)) {")
        w.append(f"                Py_ssize_t _len_{target_param} = PyList_GET_SIZE(_tgt_obj);")
        w.append("                int _tmp_is_heap = 0;")
        w.append(f"                double *_tmp_buf = _pyblitz_acquire_tls_f64(_len_{target_param}, &_tmp_is_heap);")
        w.append(f"                if (__builtin_expect(_len_{target_param} > 0 && _tmp_buf == NULL, 0)) {{ PyErr_NoMemory(); return EXEC_PYERR; }}")
        for d in pre_decls:
            w.append("        " + d)
        for ln in _rewrite_deopts(pre_code, "atomic_list_deopt"):
            w.append("        " + ln)
        w.append("                /* Phase 1: Read-only validation & computation (ZERO writes to list!) */")
        w.append(f"                for (Py_ssize_t {ivar} = 0; {ivar} < _len_{target_param}; {ivar}++) {{")
        w.append(f"                    PyObject *_it = PyList_GET_ITEM(_tgt_obj, {ivar});")
        w.append("                    double _elem_v;")
        if rhs_refs_elem:
            w.append("                    if (__builtin_expect(PyFloat_CheckExact(_it), 1)) { _elem_v = PyFloat_AS_DOUBLE(_it); }")
            w.append("                    else if (_has_float_param && PyLong_CheckExact(_it)) { int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(_it, &_ov); if (_ov) { _deopt_st = DEOPT_OVERFLOW; goto atomic_list_deopt; } _elem_v = (double)_lv; }")
            w.append("                    else { _deopt_st = DEOPT_ELEMENT; goto atomic_list_deopt; }")
        else:
            w.append("                    if (!_has_float_param) { _deopt_st = DEOPT_ELEMENT; goto atomic_list_deopt; }")
            w.append("                    _elem_v = 0.0;")
        for d in body_decls:
            w.append("        " + d)
        for ln in body_code_list:
            w.append("        " + ln)
        w.append("                    if (__builtin_expect(!isfinite(_new_v), 0)) { _deopt_st = DEOPT_NUMERIC; goto atomic_list_deopt; }")
        w.append(f"                    _tmp_buf[{ivar}] = _new_v;")
        w.append("                }")
        w.append("                /* Phase 2: Pre-allocate all PyFloats first, then infallibly commit */")
        w.append("                int _objs_is_heap = 0;")
        w.append(f"                PyObject **_new_objs = _pyblitz_acquire_tls_obj(_len_{target_param}, &_objs_is_heap);")
        w.append(f"                if (__builtin_expect(_len_{target_param} > 0 && _new_objs == NULL, 0)) {{")
        w.append("                    if (_tmp_is_heap) free(_tmp_buf);")
        w.append("                    PyErr_NoMemory();")
        w.append("                    return EXEC_PYERR;")
        w.append("                }")
        w.append(f"                for (Py_ssize_t _ci = 0; _ci < _len_{target_param}; _ci++) {{")
        w.append("                    PyObject *_fo = PyFloat_FromDouble(_tmp_buf[_ci]);")
        w.append("                    if (__builtin_expect(!_fo, 0)) {")
        w.append("                        for (Py_ssize_t _cj = 0; _cj < _ci; _cj++) Py_DECREF(_new_objs[_cj]);")
        w.append("                        if (_objs_is_heap) free(_new_objs);")
        w.append("                        if (_tmp_is_heap) free(_tmp_buf);")
        w.append("                        return EXEC_PYERR;")
        w.append("                    }")
        w.append("                    _new_objs[_ci] = _fo;")
        w.append("                }")
        w.append(f"                for (Py_ssize_t _ci = 0; _ci < _len_{target_param}; _ci++) {{")
        w.append("                    PyObject *_old = PyList_GET_ITEM(_tgt_obj, _ci);")
        w.append("                    PyList_SET_ITEM(_tgt_obj, _ci, _new_objs[_ci]);")
        w.append("                    Py_DECREF(_old);")
        w.append("                }")
        w.append("                if (_objs_is_heap) free(_new_objs);")
        w.append("                if (_tmp_is_heap) free(_tmp_buf);")
        w.extend(_emit_fast_return("                "))
        w.append("            atomic_list_deopt:")
        w.append("                if (_tmp_is_heap) free(_tmp_buf);")
        w.append("                _record_deopt(_deopt_st);")
        w.append("                goto atomic_generic_fallback;")
        w.append("            }")

        # Fast Path A: Zero-copy writable PEP 3118 array('d') / memoryview buffer
        w.append("            if (PyObject_CheckBuffer(_tgt_obj)) {")
        w.append("                Py_buffer _view_tgt;")
        w.append("                if (PyObject_GetBuffer(_tgt_obj, &_view_tgt, PyBUF_WRITABLE | PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {")
        w.append("                    if (_view_tgt.ndim == 1 && _view_tgt.itemsize == (Py_ssize_t)sizeof(double) && _view_tgt.format && _view_tgt.format[0] == 'd') {")
        w.append(f"                        Py_ssize_t _len_{target_param} = _view_tgt.shape[0];")
        w.append(f"                        const double *restrict _buf_{target_param} = (const double *)_view_tgt.buf;")
        w.append("                        int _tmp_is_heap = 0;")
        w.append(f"                        double *_tmp_buf = _pyblitz_acquire_tls_f64(_len_{target_param}, &_tmp_is_heap);")
        w.append(f"                        if (__builtin_expect(_len_{target_param} > 0 && _tmp_buf == NULL, 0)) {{")
        w.append("                            PyBuffer_Release(&_view_tgt);")
        w.append("                            PyErr_NoMemory();")
        w.append("                            return EXEC_PYERR;")
        w.append("                        }")
        for d in pre_decls:
            w.append("                " + d)
        for ln in _rewrite_deopts(pre_code, "atomic_zc_deopt"):
            w.append("                " + ln)
        if can_vectorize_zc:
            w.append("                        /* Phase 1: Branchless SIMD read-only compute into TLS scratch (ZERO writes to array('d')!) */")
            w.append("                        double *restrict _tmp_out = _tmp_buf;")
            w.append("                        uint64_t _nonfinite_bits = 0;")
            w.append("                        #ifdef __clang__")
            w.append("                        #pragma clang loop vectorize(enable) interleave(enable)")
            w.append("                        #endif")
            w.append(f"                        for (Py_ssize_t {ivar} = 0; {ivar} < _len_{target_param}; {ivar}++) {{")
            for d in body_decls:
                w.append("                " + d)
            for ln in body_code_zc:
                w.append("                " + ln)
            w.append(f"                            _tmp_out[{ivar}] = _new_v;")
            w.append("                            uint64_t _fb_u = 0;")
            w.append("                            memcpy(&_fb_u, &_new_v, sizeof(uint64_t));")
            w.append("                            _nonfinite_bits |= (uint64_t)((_fb_u & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL);")
            w.append("                        }")
            w.append("                        if (__builtin_expect(_nonfinite_bits != 0, 0)) { _deopt_st = DEOPT_NUMERIC; goto atomic_zc_deopt; }")
        else:
            w.append("                        /* Phase 1: Read-only compute into TLS scratch (ZERO writes to array('d')!) */")
            w.append(f"                        for (Py_ssize_t {ivar} = 0; {ivar} < _len_{target_param}; {ivar}++) {{")
            for d in body_decls:
                w.append("                " + d)
            for ln in body_code_zc:
                w.append("                " + ln)
            w.append("                            if (__builtin_expect(!isfinite(_new_v), 0)) { _deopt_st = DEOPT_NUMERIC; goto atomic_zc_deopt; }")
            w.append(f"                            _tmp_buf[{ivar}] = _new_v;")
            w.append("                        }")
        w.append("                        /* Phase 2: Infallible contiguous memcpy commit */")
        w.append(f"                        if (_len_{target_param} > 0) memcpy(_view_tgt.buf, _tmp_buf, (size_t)_len_{target_param} * sizeof(double));")
        w.append("                        if (_tmp_is_heap) free(_tmp_buf);")
        w.append("                        PyBuffer_Release(&_view_tgt);")
        w.append("                        PYBLITZ_STAT_INC(_stat_zerocopy_hits);")
        w.extend(_emit_fast_return("                        "))
        w.append("                    atomic_zc_deopt:")
        w.append("                        if (_tmp_is_heap) free(_tmp_buf);")
        w.append("                        PyBuffer_Release(&_view_tgt);")
        w.append("                        _record_deopt(_deopt_st);")
        w.append("                        goto atomic_generic_fallback;")
        w.append("                    }")
        w.append("                    PyBuffer_Release(&_view_tgt);")
        w.append("                } else {")
        w.append("                    PyErr_Clear();")
        w.append("                }")
        w.append("            }")
        w.append("        } else {")
        w.append("            _record_deopt(_deopt_st);")
        w.append("        }")
        w.append("    }")

    # Generic Two-Phase Atomic C-API Fallback (preserves exact Python semantics AND zero partial mutation on errors!)
    gen_em = _Tier1ConservativeEmitter(fn_node, helper_py_names)
    # Build generic pre_stmts, loop body (capturing RHS into _gnew[_gi]), and post_stmt
    gen_pre = _Tier1ConservativeEmitter(fn_node, helper_py_names)
    for ps in pre_stmts:
        gen_pre.emit_stmt(ps)

    gen_body = _Tier1ConservativeEmitter(fn_node, helper_py_names)
    gen_body.tmp_counter = gen_pre.tmp_counter + 10
    gen_body.indent = 2
    for b_idx, b_stmt in enumerate(for_stmt.body):
        if b_idx == mut_idx:
            rhs_ref = gen_body.emit_expr_newref(mut_rhs)
            gen_body._emit(f"_gnew[_gi] = {rhs_ref};")
            gen_body._emit("_gfilled = _gi + 1;")
        else:
            gen_body.emit_stmt(b_stmt)

    gen_post = _Tier1ConservativeEmitter(fn_node, helper_py_names)
    gen_post.tmp_counter = gen_body.tmp_counter + 10
    if post_stmt is not None:
        gen_post.emit_stmt(post_stmt)

    def _remap_fail_to_pyerr(lines: list[str]) -> list[str]:
        return [ln.replace("goto fail;", "goto atomic_pyerr;").replace("goto cleanup;", "goto atomic_cleanup;") for ln in lines]

    w.append("atomic_generic_fallback: ;")
    for idx, p in enumerate(params):
        w.append(f"    PyObject *v_{p} = Py_NewRef(args[{idx}]);")
    for lvar in sorted(gen_em.locals_set):
        w.append(f"    PyObject *v_{lvar} = NULL;")
    w.append("    PyObject *ret_obj = NULL;")
    w.append("    PyObject *_gstack[256];")
    w.append("    PyObject **_gnew = NULL;")
    w.append("    Py_ssize_t _gfilled = 0;")
    w.extend(_remap_fail_to_pyerr(gen_pre.lines))
    w.append(f"    Py_ssize_t _glen = PyObject_Length(v_{target_param});")
    w.append("    if (_glen < 0) goto atomic_pyerr;")
    w.append("    _gnew = (_glen <= 256) ? _gstack : (PyObject **)malloc((size_t)_glen * sizeof(PyObject *));")
    w.append("    if (!_gnew) { PyErr_NoMemory(); goto atomic_pyerr; }")
    w.append("    /* Generic Phase 1: Compute all PyObject* results read-only via CPython C-API */")
    w.append("    for (Py_ssize_t _gi = 0; _gi < _glen; _gi++) {")
    w.append(f"        Py_XDECREF(v_{ivar});")
    w.append(f"        v_{ivar} = PyLong_FromSsize_t(_gi);")
    w.append(f"        if (!v_{ivar}) goto atomic_pyerr;")
    w.extend(_remap_fail_to_pyerr(gen_body.lines))
    w.append("    }")
    w.append("    /* Generic Phase 2: Atomic commit (all computations succeeded!) */")
    w.append(f"    if (PyList_CheckExact(v_{target_param}) && PyList_GET_SIZE(v_{target_param}) == _glen) {{")
    w.append("        for (Py_ssize_t _gi = 0; _gi < _glen; _gi++) {")
    w.append(f"            PyObject *_old = PyList_GET_ITEM(v_{target_param}, _gi);")
    w.append(f"            PyList_SET_ITEM(v_{target_param}, _gi, _gnew[_gi]);")
    w.append("            Py_DECREF(_old);")
    w.append("        }")
    w.append("        _gfilled = 0;")
    w.append("    } else {")
    w.append("        for (Py_ssize_t _gi = 0; _gi < _glen; _gi++) {")
    w.append("            PyObject *_gk = PyLong_FromSsize_t(_gi);")
    w.append("            if (!_gk) {")
    w.append("                for (Py_ssize_t _gr = _gi; _gr < _glen; _gr++) Py_DECREF(_gnew[_gr]);")
    w.append("                _gfilled = 0;")
    w.append("                goto atomic_pyerr;")
    w.append("            }")
    w.append(f"            int _grc = PyObject_SetItem(v_{target_param}, _gk, _gnew[_gi]);")
    w.append("            Py_DECREF(_gk);")
    w.append("            Py_DECREF(_gnew[_gi]);")
    w.append("            if (_grc < 0) {")
    w.append("                for (Py_ssize_t _gr = _gi + 1; _gr < _glen; _gr++) Py_DECREF(_gnew[_gr]);")
    w.append("                _gfilled = 0;")
    w.append("                goto atomic_pyerr;")
    w.append("            }")
    w.append("        }")
    w.append("        _gfilled = 0;")
    w.append("    }")
    w.append("    if (_gnew && _gnew != _gstack) { free(_gnew); }")
    w.append("    _gnew = NULL;")
    w.extend(_remap_fail_to_pyerr(gen_post.lines))
    w.append("    ret_obj = Py_NewRef(Py_None);")
    w.append("atomic_cleanup:")
    w.append("    for (Py_ssize_t _gj = 0; _gj < _gfilled; _gj++) Py_DECREF(_gnew[_gj]);")
    w.append("    if (_gnew && _gnew != _gstack) free(_gnew);")
    for p in params:
        w.append(f"    Py_XDECREF(v_{p});")
    for lvar in sorted(gen_em.locals_set):
        w.append(f"    Py_XDECREF(v_{lvar});")
    w.append("    *out_obj = ret_obj;")
    w.append("    return EXEC_OK;")
    w.append("atomic_pyerr:")
    w.append("    for (Py_ssize_t _gj = 0; _gj < _gfilled; _gj++) Py_DECREF(_gnew[_gj]);")
    w.append("    if (_gnew && _gnew != _gstack) free(_gnew);")
    for p in params:
        w.append(f"    Py_XDECREF(v_{p});")
    for lvar in sorted(gen_em.locals_set):
        w.append(f"    Py_XDECREF(v_{lvar});")
    w.append("    Py_XDECREF(ret_obj);")
    w.append("    if (PyErr_Occurred()) return EXEC_PYERR;")
    w.append("    return DEOPT_TYPE;")
    w.append("}\n")
    return "\n".join(w)


def _emit_tier1_conservative(
    fn_node: ast.FunctionDef,
    helper_py_names: list[str],
) -> str:
    params = [a.arg for a in fn_node.args.args]
    emitter = _Tier1ConservativeEmitter(fn_node, helper_py_names, track_mutations=True)
    for stmt in fn_node.body:
        emitter.emit_stmt(stmt)

    w: list[str] = []
    w.append("static ExecStatus _tier1_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) {")
    w.append(f"    if (nargs != {len(params)}) return DEOPT_TYPE;")
    for idx, p in enumerate(params):
        w.append(f"    PyObject *v_{p} = Py_NewRef(args[{idx}]);")
    for lvar in sorted(emitter.locals_set):
        w.append(f"    PyObject *v_{lvar} = NULL;")
    w.append("    PyObject *ret_obj = NULL;")
    w.append("    int _did_mutate = 0;")
    w.append("    (void)_did_mutate;")
    w.extend(emitter.lines)
    w.append("    ret_obj = Py_NewRef(Py_None);")
    w.append("cleanup:")
    for p in params:
        w.append(f"    Py_XDECREF(v_{p});")
    for lvar in sorted(emitter.locals_set):
        w.append(f"    Py_XDECREF(v_{lvar});")
    w.append("    *out_obj = ret_obj;")
    w.append("    return EXEC_OK;")
    w.append("fail: {")
    w.append("    int _propagate_err = (_did_mutate && PyErr_Occurred() != NULL);")
    w.append("    if (!_propagate_err) PyErr_Clear();")
    for p in params:
        w.append(f"    Py_XDECREF(v_{p});")
    for lvar in sorted(emitter.locals_set):
        w.append(f"    Py_XDECREF(v_{lvar});")
    w.append("    Py_XDECREF(ret_obj);")
    w.append("    return _propagate_err ? EXEC_PYERR : DEOPT_TYPE;")
    w.append("}")
    w.append("}\n")
    return "\n".join(w)


def generate_c_extension(
    facts: FunctionStaticFacts,
    plan: CompilationPlan,
    module_name: str,
    helper_functions: dict[str, Callable[..., object]] | None = None,
) -> str:
    """Generate complete CPython 3.14 C extension source for a CompilationPlan."""
    tree = ast.parse(facts.source)
    fn_node = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
    helpers = helper_functions or {}
    active_helpers = {
        name: fn for name, fn in helpers.items() if name in facts.internal_callees
    }
    helper_names = set(active_helpers.keys())
    dict_keys = _collect_all_dict_keys(plan)

    t1 = plan.tiers.get(1)
    t2 = plan.tiers.get(2)
    t3 = plan.tiers.get(3)

    max_pool_threads = (
        16
        if (
            t2
            and t2.enabled
            and facts.parallel_reduction_var is not None
            and t2.return_type == "i64"
            and facts.loop_depth >= 2
            and all(t in ("i64", "f64") for t in t2.param_types.values())
        )
        else 8
    )
    has_byte_scan = any(
        pt in ("bytes", "ascii_str")
        for ts in plan.tiers.values()
        for pt in ts.param_types.values()
    )
    simd_scan_headers = opt_simd_scan.SIMD_HEADERS if has_byte_scan else ""

    # Emit helpers and Tiers 3, 2, 1 first so we can gate optional heavy C preambles
    # (SIMD transcendental math helpers + <arm_neon.h>, spin-then-park pthread pool runtime)
    # strictly on whether the generated body actually references them.
    body_sections: list[str] = []

    # Emit gate-free static inline C helpers for Tier 2/3
    for hname in sorted(helper_names):
        body_sections.append(_emit_inline_helper_c(active_helpers[hname]))

    # Emit Tier 3 (Elided High-Confidence)
    if t3 and t3.enabled:
        body_sections.append(
            _emit_tier3_wrapper_and_kernel(
                fn_node,
                t3,
                helper_names,
                plan.trust_elide_entry_gates,
                facts.loop_depth,
                parallel_reduction_var=facts.parallel_reduction_var,
            )
        )
    else:
        body_sections.append(
            "static ExecStatus _tier3_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) { return DEOPT_TYPE; }\n"
        )

    # Emit Tier 2 (Gated Speculative)
    if t2 and t2.enabled:
        body_sections.append(
            _emit_tier2_gated(
                fn_node,
                t2,
                helper_names,
                loop_depth=facts.loop_depth,
                parallel_reduction_var=facts.parallel_reduction_var,
            )
        )
    else:
        body_sections.append(
            "static ExecStatus _tier2_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) { return DEOPT_TYPE; }\n"
        )

    # Emit Tier 1 (Conservative Native, with Two-Phase Atomic Validate-Then-Mutate when eligible)
    if t1 and t1.enabled:
        if facts.atomic_inplace_target is not None:
            body_sections.append(
                _emit_tier1_atomic_inplace(
                    fn_node, facts.atomic_inplace_target, sorted(helper_names)
                )
            )
        else:
            body_sections.append(_emit_tier1_conservative(fn_node, sorted(helper_names)))
    else:
        body_sections.append(
            "static ExecStatus _tier1_entry(PyObject *const *args, Py_ssize_t nargs, PyObject **out_obj) { return DEOPT_TYPE; }\n"
        )

    body_code = "\n".join(body_sections)
    needs_simd_math = (
        "_pyblitz_fast_" in body_code
        or "_pyblitz_vexp_" in body_code
        or "_pyblitz_u64_to_f64" in body_code
        or "_pyblitz_f64_to_u64" in body_code
    )
    needs_spin_pool = (
        "_pyblitz_pool_run" in body_code
        or "_pyblitz_detect_threads" in body_code
        or "_pyblitz_cpu_pause" in body_code
    )
    simd_math_helpers = opt_simd_math.EMIT_C_HELPERS if needs_simd_math else ""

    sections: list[str] = []
    sections.append(f"""/* Auto-generated by pyblitz
 * Function: {facts.name}
 * Provider: {plan.provider}
 * Policy:   {plan.gate_policy.value} (confidence={plan.confidence:.2f})
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#ifndef _WIN32
#include <unistd.h>
#endif
{simd_scan_headers}

#define PYBLITZ_MAX_THREADS {opt_parallel.PYBLITZ_MAX_THREADS}
#define PYBLITZ_STAT_INC(v) atomic_fetch_add_explicit(&(v), (uint64_t)1, memory_order_relaxed)
#define PYBLITZ_STAT_LOAD(v) atomic_load_explicit(&(v), memory_order_relaxed)
#define PYBLITZ_STAT_ZERO(v) atomic_store_explicit(&(v), (uint64_t)0, memory_order_relaxed)
#define PYBLITZ_LOAD_INT(v) atomic_load_explicit(&(v), memory_order_acquire)
#define PYBLITZ_LOAD_INT_RELAXED(v) atomic_load_explicit(&(v), memory_order_relaxed)
#define PYBLITZ_STORE_INT(v, val) atomic_store_explicit(&(v), (val), memory_order_release)
#define PYBLITZ_RESET_STREAK(v) do {{ \\
    if (__builtin_expect(atomic_load_explicit(&(v), memory_order_relaxed) != 0, 0)) {{ \\
        atomic_store_explicit(&(v), 0, memory_order_relaxed); \\
    }} \\
}} while (0)

#ifdef Py_GIL_DISABLED
#define PYBLITZ_CRITICAL_BEGIN(obj) Py_BEGIN_CRITICAL_SECTION(obj)
#define PYBLITZ_CRITICAL_END() Py_END_CRITICAL_SECTION()
#else
#define PYBLITZ_CRITICAL_BEGIN(obj) do {{
#define PYBLITZ_CRITICAL_END() }} while (0)
#endif

typedef enum {{
    EXEC_OK = 0,
    DEOPT_TYPE = 1,
    DEOPT_OVERFLOW = 2,
    DEOPT_ELEMENT = 3,
    DEOPT_DICT_SHAPE = 4,
    DEOPT_LENGTH = 5,
    EXEC_PYERR = 6,
    DEOPT_NUMERIC = 7
}} ExecStatus;
{simd_math_helpers}

static PyObject *_orig_py_fn = NULL;
static _Atomic int _max_tier_clamp = 3;
static _Atomic int _tier3_enabled = {1 if (t3 and t3.enabled) else 0};
static _Atomic int _tier2_enabled = {1 if (t2 and t2.enabled) else 0};
static _Atomic int _tier1_enabled = {1 if (t1 and t1.enabled) else 0};

static _Atomic uint64_t _stat_tier3_hits = 0;
static _Atomic uint64_t _stat_tier2_hits = 0;
static _Atomic uint64_t _stat_tier1_hits = 0;
static _Atomic uint64_t _stat_tier0_hits = 0;
static _Atomic uint64_t _stat_zerocopy_hits = 0;
static _Atomic uint64_t _stat_parallel_hits = 0;
static _Atomic uint64_t _stat_t3_bypassed = 0;
static _Atomic uint64_t _stat_t2_bypassed = 0;
static _Atomic uint64_t _stat_deopt_overflow = 0;
static _Atomic uint64_t _stat_deopt_type = 0;
static _Atomic uint64_t _stat_deopt_element = 0;
static _Atomic uint64_t _stat_deopt_dict_shape = 0;
static _Atomic uint64_t _stat_deopt_length = 0;
static _Atomic uint64_t _stat_deopt_numeric = 0;
static _Atomic uint64_t _stat_canary_checks = 0;
static _Atomic uint64_t _stat_canary_trips = 0;

/* Adaptive runtime deopt circuit-breaker state (C11 atomic) */
static _Atomic int _t3_deopt_streak = 0;
static _Atomic int _t3_cooldown = 0;
static _Atomic int _t2_deopt_streak = 0;
static _Atomic int _t2_cooldown = 0;
static _Atomic int _deopt_threshold = 4;
static _Atomic int _cooldown_period = 64;

/* Runtime shadow-check canary self-healing state (C11 atomic) */
static _Atomic int _canary_interval = 0;
static _Atomic double _canary_rtol = 1e-7;
static _Atomic uint64_t _canary_counter = 0;

static inline int _pyblitz_try_consume_cooldown(_Atomic int *cd) {{
    int cur = atomic_load_explicit(cd, memory_order_relaxed);
    while (cur > 0) {{
        if (atomic_compare_exchange_weak_explicit(
                cd, &cur, cur - 1, memory_order_relaxed, memory_order_relaxed)) {{
            return 1;
        }}
    }}
    return 0;
}}

static PyObject *_ATTR_SOA_COLS = NULL;
""")
    if needs_spin_pool:
        sections.append(
            opt_parallel.emit_spin_pool_runtime(
                include_simd_math_trampolines=needs_simd_math
            )
        )

    # Interned Python unicode keys for Dict-as-Struct fast path
    for k in dict_keys:
        sections.append(f"static PyObject *_KEY_{k} = NULL;")

    # Python helper references for Tier 1 conservative fallback
    for hname in sorted(helper_names):
        sections.append(f"static PyObject *_py_helper_{hname} = NULL;")

    sections.append("""
static __attribute__((noinline, cold)) int64_t _pyblitz_mod_zero_slow(int64_t a, int64_t b) {
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}

static __attribute__((noinline, cold)) ExecStatus _pyblitz_unbox_f64_slow(PyObject *obj, double *out) {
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

static inline ExecStatus _pyblitz_ipow_checked(int64_t base, int64_t exp, int64_t *out) {
    if (exp < 0) return DEOPT_NUMERIC;
    int64_t res = 1;
    int64_t b = base;
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) {
            if (__builtin_mul_overflow(res, b, &res)) return DEOPT_OVERFLOW;
        }
        e >>= 1;
        if (e > 0) {
            if (__builtin_mul_overflow(b, b, &b)) return DEOPT_OVERFLOW;
        }
    }
    *out = res;
    return EXEC_OK;
}

static inline int64_t _pyblitz_ipow_fast(int64_t base, int64_t exp) {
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

static inline void _record_deopt(ExecStatus st) {
    switch (st) {
        case DEOPT_OVERFLOW: PYBLITZ_STAT_INC(_stat_deopt_overflow); break;
        case DEOPT_TYPE: PYBLITZ_STAT_INC(_stat_deopt_type); break;
        case DEOPT_ELEMENT: PYBLITZ_STAT_INC(_stat_deopt_element); break;
        case DEOPT_DICT_SHAPE: PYBLITZ_STAT_INC(_stat_deopt_dict_shape); break;
        case DEOPT_LENGTH: PYBLITZ_STAT_INC(_stat_deopt_length); break;
        case DEOPT_NUMERIC: PYBLITZ_STAT_INC(_stat_deopt_numeric); break;
        default: break;
    }
}

static int _canary_values_match(PyObject *a, PyObject *b, double rtol) {
    if ((PyFloat_Check(a) || PyLong_Check(a)) && (PyFloat_Check(b) || PyLong_Check(b))) {
        double da = PyFloat_AsDouble(a);
        double db = PyFloat_AsDouble(b);
        if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
        if (isnan(da) && isnan(db)) return 1;
        if (!isfinite(da) || !isfinite(db)) return da == db;
        double diff = fabs(da - db);
        double tol = rtol * fmax(fabs(da), fabs(db)) + 1e-12;
        return diff <= tol;
    }
    int eq = PyObject_RichCompareBool(a, b, Py_EQ);
    if (eq < 0) { PyErr_Clear(); return 0; }
    return eq;
}
""")

    sections.append(body_code)

    # Emit Fastcall / METH_O Multi-Tier Dispatcher + Controls + Telemetry
    use_meth_o = len(facts.params) == 1
    sections.append(f"""
static inline PyObject *dispatch_call(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {{
    PyObject *out = NULL;
    ExecStatus st = DEOPT_TYPE;
    int max_clamp = PYBLITZ_LOAD_INT_RELAXED(_max_tier_clamp);

    if (PYBLITZ_LOAD_INT_RELAXED(_tier3_enabled) && max_clamp >= 3) {{
        if (__builtin_expect(_pyblitz_try_consume_cooldown(&_t3_cooldown), 0)) {{
            PYBLITZ_STAT_INC(_stat_t3_bypassed);
        }} else {{
            st = _tier3_entry(args, nargs, &out);
            if (__builtin_expect(st == EXEC_OK, 1)) {{
                PYBLITZ_RESET_STREAK(_t3_deopt_streak);
                int c_int = PYBLITZ_LOAD_INT_RELAXED(_canary_interval);
                if (__builtin_expect(c_int > 0, 0)) {{
                    uint64_t cnt = atomic_fetch_add_explicit(&_canary_counter, (uint64_t)1, memory_order_relaxed) + 1;
                    if ((cnt % (uint64_t)c_int) == 0) {{
                        PYBLITZ_STAT_INC(_stat_canary_checks);
                        PyObject *ref = NULL;
                        ExecStatus ref_st = DEOPT_TYPE;
                        if (PYBLITZ_LOAD_INT(_tier2_enabled)) ref_st = _tier2_entry(args, nargs, &ref);
                        if (ref_st != EXEC_OK && _orig_py_fn) {{
                            ref = PyObject_Vectorcall(_orig_py_fn, args, (size_t)nargs, NULL);
                            if (!ref) {{ PyErr_Clear(); }}
                        }}
                        if (ref != NULL) {{
                            double rtol = atomic_load_explicit(&_canary_rtol, memory_order_acquire);
                            if (!_canary_values_match(out, ref, rtol)) {{
                                /* SELF-HEALING LATCH: permanently disable Tier 3 and return safe ref! */
                                PYBLITZ_STAT_INC(_stat_canary_trips);
                                PYBLITZ_STORE_INT(_tier3_enabled, 0);
                                Py_DECREF(out);
                                return ref;
                            }}
                            Py_DECREF(ref);
                        }}
                    }}
                }}
                PYBLITZ_STAT_INC(_stat_tier3_hits);
                return out;
            }}
            if (st == EXEC_PYERR) return NULL;
            _record_deopt(st);
            int thresh = PYBLITZ_LOAD_INT_RELAXED(_deopt_threshold);
            if (thresh > 0) {{
                int streak = atomic_fetch_add_explicit(&_t3_deopt_streak, 1, memory_order_relaxed) + 1;
                if (streak >= thresh) {{
                    PYBLITZ_STORE_INT(_t3_cooldown, PYBLITZ_LOAD_INT_RELAXED(_cooldown_period));
                    atomic_store_explicit(&_t3_deopt_streak, 0, memory_order_relaxed);
                }}
            }}
        }}
    }}

    if (PYBLITZ_LOAD_INT_RELAXED(_tier2_enabled) && max_clamp >= 2) {{
        if (__builtin_expect(_pyblitz_try_consume_cooldown(&_t2_cooldown), 0)) {{
            PYBLITZ_STAT_INC(_stat_t2_bypassed);
        }} else {{
            st = _tier2_entry(args, nargs, &out);
            if (__builtin_expect(st == EXEC_OK, 1)) {{
                PYBLITZ_RESET_STREAK(_t2_deopt_streak);
                PYBLITZ_STAT_INC(_stat_tier2_hits);
                return out;
            }}
            if (st == EXEC_PYERR) return NULL;
            _record_deopt(st);
            int thresh = PYBLITZ_LOAD_INT_RELAXED(_deopt_threshold);
            if (thresh > 0) {{
                int streak = atomic_fetch_add_explicit(&_t2_deopt_streak, 1, memory_order_relaxed) + 1;
                if (streak >= thresh) {{
                    PYBLITZ_STORE_INT(_t2_cooldown, PYBLITZ_LOAD_INT_RELAXED(_cooldown_period));
                    atomic_store_explicit(&_t2_deopt_streak, 0, memory_order_relaxed);
                }}
            }}
        }}
    }}

    if (PYBLITZ_LOAD_INT_RELAXED(_tier1_enabled) && max_clamp >= 1) {{
        st = _tier1_entry(args, nargs, &out);
        if (st == EXEC_OK) {{
            PYBLITZ_STAT_INC(_stat_tier1_hits);
            return out;
        }}
        if (st == EXEC_PYERR) return NULL;
        _record_deopt(st);
    }}

    PYBLITZ_STAT_INC(_stat_tier0_hits);
    if (!_orig_py_fn) {{
        PyErr_SetString(PyExc_RuntimeError, "Tier 0 fallback function not registered");
        return NULL;
    }}
    return PyObject_Vectorcall(_orig_py_fn, args, (size_t)nargs, NULL);
}}
""" + ("""
static PyObject *dispatch_call_o(PyObject *self, PyObject *arg) {
    PyObject *args[1] = {arg};
    return dispatch_call(self, args, 1);
}
""" if use_meth_o else "") + """
static PyObject *register_fallbacks(PyObject *self, PyObject *args) {
    PyObject *orig_fn = NULL;
    PyObject *helpers_dict = NULL;
    if (!PyArg_ParseTuple(args, "O|O", &orig_fn, &helpers_dict)) return NULL;
    Py_XSETREF(_orig_py_fn, Py_NewRef(orig_fn));
""")
    for hname in sorted(helper_names):
        sections.append(
            f'    if (helpers_dict && PyDict_Check(helpers_dict)) {{ PyObject *_h = PyDict_GetItemString(helpers_dict, "{hname}"); if (_h) Py_XSETREF(_py_helper_{hname}, Py_NewRef(_h)); }}'
        )
    sections.append("""    Py_RETURN_NONE;
}

static PyObject *set_max_tier(PyObject *self, PyObject *arg) {
    long v = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return NULL;
    PYBLITZ_STORE_INT(_max_tier_clamp, (int)v);
    Py_RETURN_NONE;
}

static PyObject *disable_tier(PyObject *self, PyObject *arg) {
    long t = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return NULL;
    if (t == 3) PYBLITZ_STORE_INT(_tier3_enabled, 0);
    else if (t == 2) PYBLITZ_STORE_INT(_tier2_enabled, 0);
    else if (t == 1) PYBLITZ_STORE_INT(_tier1_enabled, 0);
    Py_RETURN_NONE;
}

static PyObject *set_circuit_breaker(PyObject *self, PyObject *args) {
    int threshold = 4;
    int cooldown = 64;
    if (!PyArg_ParseTuple(args, "ii", &threshold, &cooldown)) return NULL;
    PYBLITZ_STORE_INT(_deopt_threshold, threshold);
    PYBLITZ_STORE_INT(_cooldown_period, cooldown);
    PYBLITZ_STORE_INT(_t3_deopt_streak, 0);
    PYBLITZ_STORE_INT(_t3_cooldown, 0);
    PYBLITZ_STORE_INT(_t2_deopt_streak, 0);
    PYBLITZ_STORE_INT(_t2_cooldown, 0);
    Py_RETURN_NONE;
}

static PyObject *set_canary(PyObject *self, PyObject *args) {
    int interval = 0;
    double rtol = 1e-7;
    if (!PyArg_ParseTuple(args, "i|d", &interval, &rtol)) return NULL;
    PYBLITZ_STORE_INT(_canary_interval, interval);
    atomic_store_explicit(&_canary_rtol, rtol, memory_order_release);
    PYBLITZ_STAT_ZERO(_canary_counter);
    Py_RETURN_NONE;
}

static PyObject *reset_stats(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    PYBLITZ_STAT_ZERO(_stat_tier3_hits);
    PYBLITZ_STAT_ZERO(_stat_tier2_hits);
    PYBLITZ_STAT_ZERO(_stat_tier1_hits);
    PYBLITZ_STAT_ZERO(_stat_tier0_hits);
    PYBLITZ_STAT_ZERO(_stat_zerocopy_hits);
    PYBLITZ_STAT_ZERO(_stat_parallel_hits);
    PYBLITZ_STAT_ZERO(_stat_t3_bypassed);
    PYBLITZ_STAT_ZERO(_stat_t2_bypassed);
    PYBLITZ_STAT_ZERO(_stat_deopt_overflow);
    PYBLITZ_STAT_ZERO(_stat_deopt_type);
    PYBLITZ_STAT_ZERO(_stat_deopt_element);
    PYBLITZ_STAT_ZERO(_stat_deopt_dict_shape);
    PYBLITZ_STAT_ZERO(_stat_deopt_length);
    PYBLITZ_STAT_ZERO(_stat_deopt_numeric);
    PYBLITZ_STAT_ZERO(_stat_canary_checks);
    PYBLITZ_STAT_ZERO(_stat_canary_trips);
    PYBLITZ_STORE_INT(_t3_deopt_streak, 0);
    PYBLITZ_STORE_INT(_t3_cooldown, 0);
    PYBLITZ_STORE_INT(_t2_deopt_streak, 0);
    PYBLITZ_STORE_INT(_t2_cooldown, 0);
    PYBLITZ_STAT_ZERO(_canary_counter);
    Py_RETURN_NONE;
}

static PyObject *get_stats(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    PyObject *v;
#define PUT_STAT(k, var) v = PyLong_FromUnsignedLongLong(PYBLITZ_STAT_LOAD(var)); PyDict_SetItemString(d, k, v); Py_DECREF(v);
    PUT_STAT("tier3_hits", _stat_tier3_hits);
    PUT_STAT("tier2_hits", _stat_tier2_hits);
    PUT_STAT("tier1_hits", _stat_tier1_hits);
    PUT_STAT("tier0_hits", _stat_tier0_hits);
    PUT_STAT("zerocopy_hits", _stat_zerocopy_hits);
    PUT_STAT("parallel_hits", _stat_parallel_hits);
    PUT_STAT("t3_bypassed", _stat_t3_bypassed);
    PUT_STAT("t2_bypassed", _stat_t2_bypassed);
    PUT_STAT("deopt_overflow", _stat_deopt_overflow);
    PUT_STAT("deopt_type", _stat_deopt_type);
    PUT_STAT("deopt_element", _stat_deopt_element);
    PUT_STAT("deopt_dict_shape", _stat_deopt_dict_shape);
    PUT_STAT("deopt_length", _stat_deopt_length);
    PUT_STAT("deopt_numeric", _stat_deopt_numeric);
    PUT_STAT("canary_checks", _stat_canary_checks);
    PUT_STAT("canary_trips", _stat_canary_trips);
#undef PUT_STAT
    return d;
}

static PyMethodDef module_methods[] = {
    """ + (
        '{"call", (PyCFunction)dispatch_call_o, METH_O, "Multi-tier guarded native dispatcher (METH_O fast path)"},'
        if use_meth_o
        else '{"call", (PyCFunction)(void (*)(void))dispatch_call, METH_FASTCALL, "Multi-tier guarded native dispatcher"},'
    ) + """
    {"register_fallbacks", register_fallbacks, METH_VARARGS, "Register Tier 0 Python fallback and helpers"},
    {"set_max_tier", set_max_tier, METH_O, "Clamp maximum tier for benchmarking"},
    {"disable_tier", disable_tier, METH_O, "Disable a specific tier after verification failure"},
    {"set_circuit_breaker", set_circuit_breaker, METH_VARARGS, "Configure adaptive deopt circuit-breaker"},
    {"set_canary", set_canary, METH_VARARGS, "Configure runtime shadow-check canary self-healing"},
    {"reset_stats", reset_stats, METH_NOARGS, "Reset tier hit and deopt telemetry counters"},
    {"get_stats", get_stats, METH_NOARGS, "Return telemetry counters"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    \"""" + module_name + """\",
    "AI-guided multi-tiered speculative CPython extension",
    -1,
    module_methods
};

PyMODINIT_FUNC PyInit_""" + module_name + """(void) {
""")
    sections.append('    _ATTR_SOA_COLS = PyUnicode_InternFromString("_pyblitz_soa_columns");')
    for k in dict_keys:
        sections.append(f'    _KEY_{k} = PyUnicode_InternFromString("{k}");')
    if needs_spin_pool:
        sections.append("""    {
        PyObject *_sys_mod = PyImport_ImportModule("sys");
        if (_sys_mod) {
            PyObject *_cap = PyObject_GetAttrString(_sys_mod, "_pyblitz_shared_spin_pool_v1");
            if (_cap && PyCapsule_IsValid(_cap, "pyblitz.spin_pool.v1")) {
                uintptr_t _p = (uintptr_t)PyCapsule_GetPointer(_cap, "pyblitz.spin_pool.v1");
                if (_p != 0) {
                    atomic_store_explicit(&_pyblitz_shared_pool_run_ptr, _p, memory_order_release);
                }
                Py_DECREF(_cap);
            } else {
                Py_XDECREF(_cap);
                PyErr_Clear();
                PyObject *_new_cap = PyCapsule_New(
                    (void *)(uintptr_t)_pyblitz_local_pool_run, "pyblitz.spin_pool.v1", NULL
                );
                if (_new_cap) {
                    if (PyObject_SetAttrString(_sys_mod, "_pyblitz_shared_spin_pool_v1", _new_cap) == 0) {
                        atomic_store_explicit(
                            &_pyblitz_shared_pool_run_ptr, (uintptr_t)_pyblitz_local_pool_run, memory_order_release
                        );
                    } else {
                        PyErr_Clear();
                    }
                    Py_DECREF(_new_cap);
                } else {
                    PyErr_Clear();
                }
            }
            Py_DECREF(_sys_mod);
        } else {
            PyErr_Clear();
        }
    }""")
    sections.append("""    return PyModule_Create(&module_def);
}
""")

    return "\n".join(sections)
