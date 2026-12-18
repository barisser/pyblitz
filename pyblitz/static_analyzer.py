"""Deterministic AST static analyzer for Python functions and modules.

Separates hard, statically provable facts (for conservative Tier 1) from
strong heuristic clues (for speculative Tier 2 and gate-elided Tier 3).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from typing import Callable

from .models import FunctionStaticFacts

DYNAMIC_HAZARD_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "open",
    "input",
    "print",
}

MUTATING_METHODS = {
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
}

PURE_BUILTINS = {
    "abs",
    "min",
    "max",
    "len",
    "range",
    "int",
    "float",
    "bool",
    "ord",
    "sum",
    "sqrt",
    "sin",
    "cos",
    "exp",
    "log",
    "fabs",
    "math.sqrt",
    "math.fabs",
    "math.sin",
    "math.cos",
    "math.exp",
    "math.log",
    "math.floor",
    "math.ceil",
}


def _annotation_to_str(node: ast.expr | None) -> str | None:
    if node is None:
        return None
    return ast.unparse(node)


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return f"{node.func.value.id}.{node.func.attr}"
    return None


class _FunctionAnalyzer(ast.NodeVisitor):
    def __init__(self, fn_node: ast.FunctionDef, module_functions: set[str]) -> None:
        self.fn_node = fn_node
        self.module_functions = module_functions
        self.params = [a.arg for a in fn_node.args.args]
        self.param_set = set(self.params)

        self.dynamic_hazards: list[str] = []
        self.unsupported: list[str] = []
        self.mutates_containers = False
        self.mutates_globals = False

        self.cur_loop_depth = 0
        self.max_loop_depth = 0
        self.uses_range_loops = False

        self.internal_callees: set[str] = set()
        self.pure_builtins: set[str] = set()
        self.unknown_callees: set[str] = set()

        self.local_literal_types: dict[str, str] = {}
        self.local_empty_lists: set[str] = set()
        self.param_aliases: dict[str, str] = {}
        self.var_evidence: dict[str, set[str]] = {p: set() for p in self.params}
        self.iter_item_to_container: dict[str, str] = {}
        self.dict_keys_by_var: dict[str, set[str]] = {}
        self.non_const_dict_access: set[str] = set()

        self.int_ops_count = 0
        self.float_ops_count = 0
        self.has_i64_mul_or_pow = False
        self.return_exprs: list[ast.expr] = []

    def _add_evidence(self, var: str, tag: str) -> None:
        self.var_evidence.setdefault(var, set()).add(tag)
        if var in self.param_aliases:
            self.var_evidence.setdefault(self.param_aliases[var], set()).add(tag)

    def analyze(self) -> None:
        if self.fn_node.args.vararg or self.fn_node.args.kwarg:
            self.unsupported.append("varargs_or_kwargs")
        if self.fn_node.args.kwonlyargs:
            self.unsupported.append("kwonly_args")
        if self.fn_node.args.defaults:
            self.unsupported.append("default_args")
        for stmt in self.fn_node.body:
            self.visit(stmt)

    def visit_Global(self, node: ast.Global) -> None:
        self.mutates_globals = True
        self.dynamic_hazards.append(f"global:{','.join(node.names)}")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.mutates_globals = True
        self.dynamic_hazards.append(f"nonlocal:{','.join(node.names)}")

    def visit_Import(self, node: ast.Import) -> None:
        self.dynamic_hazards.append("dynamic_import")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.dynamic_hazards.append("dynamic_import")

    def visit_Try(self, node: ast.Try) -> None:
        self.unsupported.append("try_except")
        self.generic_visit(node)

    def visit_Yield(self, node: ast.Yield) -> None:
        self.unsupported.append("generator_yield")

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.unsupported.append("generator_yield_from")

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.unsupported.append("lambda")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self.unsupported.append("comprehension")

    def visit_For(self, node: ast.For) -> None:
        self.cur_loop_depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.cur_loop_depth)

        if isinstance(node.iter, ast.Call) and _call_name(node.iter) == "range":
            self.uses_range_loops = True
            if isinstance(node.target, ast.Name):
                self.local_literal_types[node.target.id] = "i64"
            for arg in node.iter.args:
                if isinstance(arg, ast.Name):
                    self._add_evidence(arg.id, "int_bound")
        elif isinstance(node.iter, ast.Name):
            self._add_evidence(node.iter.id, "sequence")
            if isinstance(node.target, ast.Name):
                self.iter_item_to_container[node.target.id] = node.iter.id

        self.generic_visit(node)
        self.cur_loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self.cur_loop_depth += 1
        self.max_loop_depth = max(self.max_loop_depth, self.cur_loop_depth)
        self.generic_visit(node)
        self.cur_loop_depth -= 1

    def _handle_assign_target(self, target: ast.expr, value: ast.expr | None) -> None:
        if isinstance(target, (ast.Subscript, ast.Attribute)):
            self.mutates_containers = True
        elif isinstance(target, ast.Name):
            if value is not None:
                self._record_literal_assignment(target.id, value)
                if isinstance(value, ast.Name) and value.id in self.param_set:
                    self.param_aliases[target.id] = value.id
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
                for t_elt, v_elt in zip(target.elts, value.elts):
                    self._handle_assign_target(t_elt, v_elt)
            else:
                for t_elt in target.elts:
                    self._handle_assign_target(t_elt, None)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._handle_assign_target(target, node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, (ast.Subscript, ast.Attribute)):
            self.mutates_containers = True
        if isinstance(node.op, (ast.Div,)):
            self.float_ops_count += 1
        elif isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            self._classify_arith_operand(node.value)
        self.generic_visit(node)

    def _record_literal_assignment(self, name: str, value: ast.expr) -> None:
        if isinstance(value, ast.List) and len(value.elts) == 0:
            self.local_empty_lists.add(name)
            return
        if isinstance(value, ast.Constant):
            if isinstance(value.value, bool):
                self.local_literal_types[name] = "bool"
            elif isinstance(value.value, int):
                self.local_literal_types[name] = "i64"
            elif isinstance(value.value, float):
                self.local_literal_types[name] = "f64"
                self.float_ops_count += 1
        elif isinstance(value, ast.UnaryOp) and isinstance(value.operand, ast.Constant):
            if isinstance(value.operand.value, int):
                self.local_literal_types[name] = "i64"
            elif isinstance(value.operand.value, float):
                self.local_literal_types[name] = "f64"
                self.float_ops_count += 1

    def _classify_arith_operand(self, expr: ast.expr) -> None:
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, float):
                self.float_ops_count += 1
            elif isinstance(expr.value, int):
                self.int_ops_count += 1
        elif isinstance(expr, ast.Name):
            t = self.local_literal_types.get(expr.id)
            if t == "f64":
                self.float_ops_count += 1
            elif t == "i64":
                self.int_ops_count += 1

    def _expr_is_known_i64(self, expr: ast.expr) -> bool:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
            return True
        if isinstance(expr, ast.Name):
            if self.local_literal_types.get(expr.id) == "i64":
                return True
            ev = self.var_evidence.get(expr.id, set())
            if "int_arith" in ev or "int_bound" in ev:
                return True
        return False

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Div):
            self.float_ops_count += 1
        elif isinstance(
            node.op,
            (
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Pow,
                ast.FloorDiv,
                ast.Mod,
                ast.BitAnd,
                ast.BitOr,
                ast.BitXor,
                ast.LShift,
                ast.RShift,
            ),
        ):
            self._classify_arith_operand(node.left)
            self._classify_arith_operand(node.right)
            if isinstance(
                node.op,
                (ast.Add, ast.Sub, ast.Mult, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift),
            ):
                self.int_ops_count += 1
            if isinstance(node.op, ast.LShift):
                self.has_i64_mul_or_pow = True

        # Propagate integer clues for integer modulo / floor division / bitwise ops with int constants
        if isinstance(node.op, (ast.Mod, ast.FloorDiv, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool):
                for sub in ast.walk(node.left):
                    if isinstance(sub, ast.Name):
                        self._add_evidence(sub.id, "int_arith")

        # Detect non-trivial integer multiply/power on i64 vars (real int64 overflow risk even in float_heavy fns)
        if isinstance(node.op, (ast.Mult, ast.Pow)):
            l_is_const_int = isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and not isinstance(node.left.value, bool)
            r_is_const_int = isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool)
            if self._expr_is_known_i64(node.left) and self._expr_is_known_i64(node.right) and not (l_is_const_int and r_is_const_int):
                self.has_i64_mul_or_pow = True

        # Propagate float clues to named operands when combined with float literals
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, float):
            if isinstance(node.right, ast.Name):
                self._add_evidence(node.right.id, "float_arith")
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, float):
            if isinstance(node.left, ast.Name):
                self._add_evidence(node.left.id, "float_arith")

        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        # Detect ASCII string scanning: e.g. s[i] == " " or ch == "\n"
        operands = [node.left] + list(node.comparators)
        has_single_char_str = any(
            isinstance(op, ast.Constant) and isinstance(op.value, str) and len(op.value) == 1
            for op in operands
        )
        if has_single_char_str:
            for op in operands:
                if isinstance(op, ast.Subscript) and isinstance(op.value, ast.Name):
                    self._add_evidence(op.value.id, "ascii_str_scan")
                elif isinstance(op, ast.Name) and op.id in self.iter_item_to_container:
                    self._add_evidence(self.iter_item_to_container[op.id], "ascii_str_scan")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.value, ast.Name):
            var = node.value.id
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                # Constant string key -> dict-as-struct candidate!
                self.dict_keys_by_var.setdefault(var, set()).add(node.slice.value)
                self._add_evidence(var, "dict_const_keys")
                if var in self.iter_item_to_container:
                    parent = self.iter_item_to_container[var]
                    self.dict_keys_by_var.setdefault(parent, set()).add(node.slice.value)
                    self._add_evidence(parent, "list_of_dicts")
            else:
                self._add_evidence(var, "indexed_sequence")
                if var in self.dict_keys_by_var:
                    self.non_const_dict_access.add(var)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        cname = _call_name(node)
        if cname in DYNAMIC_HAZARD_CALLS:
            self.dynamic_hazards.append(f"call:{cname}")
        elif cname in PURE_BUILTINS:
            self.pure_builtins.add(cname)
            if cname == "len" and node.args and isinstance(node.args[0], ast.Name):
                self._add_evidence(node.args[0].id, "sequence")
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
                self.float_ops_count += 2
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        self._add_evidence(arg.id, "float_arith")
        elif cname and cname in self.module_functions and cname != self.fn_node.name:
            self.internal_callees.add(cname)
        elif isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_METHODS:
            # Appending to a locally allocated `out = []` list has no observable side effects!
            if (
                node.func.attr == "append"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.local_empty_lists
            ):
                pass
            else:
                self.mutates_containers = True
        else:
            self.unknown_callees.add(cname or ast.unparse(node.func))
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            self.return_exprs.append(node.value)
        self.generic_visit(node)


def _infer_param_clue(
    param: str,
    annotation: str | None,
    evidence: set[str],
    dict_keys: set[str] | None,
    float_heavy: bool,
) -> str:
    # 1. Explicit annotation is a strong (though unverified) clue
    if annotation:
        ann = annotation.replace(" ", "")
        if ann in ("int",):
            return "i64"
        if ann in ("float",):
            return "f64"
        if ann in ("bytes", "bytearray"):
            return "bytes"
        if ann in ("str",):
            return "ascii_str"
        if ann in ("list[float]", "Sequence[float]"):
            return "list[f64]"
        if ann in ("list[int]", "Sequence[int]"):
            return "list[i64]"
        if ann.startswith("list[dict"):
            if dict_keys:
                keys = ",".join(sorted(dict_keys))
                return f"list[dict({keys})]"
            return "list[dict]"

    # 1b. Byte / ASCII string scanning clues
    if "ascii_str_scan" in evidence:
        return "ascii_str"
    if "bytes_scan" in evidence:
        return "bytes"

    # 2. Dict-as-struct clue from constant string subscript analysis
    if "list_of_dicts" in evidence and dict_keys:
        keys = ",".join(sorted(dict_keys))
        return f"list[dict({keys})]"
    if "dict_const_keys" in evidence and dict_keys:
        keys = ",".join(sorted(dict_keys))
        return f"dict({keys})"

    # 3. Sequence / list clues
    if "indexed_sequence" in evidence or "sequence" in evidence:
        return "list[f64]" if float_heavy else "list[i64]"

    # 4. Scalar clues
    if "int_bound" in evidence:
        return "i64"
    if "int_arith" in evidence:
        return "i64"
    if "float_arith" in evidence:
        return "f64"

    # 5. Naming / arithmetic fallback clues
    if param in ("n", "k", "m", "count", "steps", "limit", "idx", "seed", "max_iter", "width", "height", "iters", "start", "stop", "step"):
        return "i64"
    if float_heavy and param in ("x", "y", "z", "dx", "dy", "dz", "dt", "mass", "eps", "alpha", "beta"):
        return "f64"
    return "f64" if float_heavy else "i64"


def _stmt_always_exits_iter(stmts: list[ast.stmt]) -> bool:
    """Return True if a statement block unconditionally continues/breaks/returns."""
    for s in stmts:
        if isinstance(s, (ast.Continue, ast.Break, ast.Return)):
            return True
        if isinstance(s, ast.If) and s.orelse:
            if _stmt_always_exits_iter(s.body) and _stmt_always_exits_iter(s.orelse):
                return True
    return False
def _detect_parallel_additive_reduction(
    fn_node: ast.FunctionDef,
    is_pure: bool,
    float_heavy: bool,
    ret_clue: str = "f64",
    allowed_callees: set[str] | None = None,
) -> str | None:
    """Detect pure float or integer additive reductions safe for multi-core parallel slicing.

    Pattern:
      acc = 0.0   # or acc = 0 for i64 reductions
      ... (optional pure scalar setup like `n = len(a)`)
      for ...:    # single outer loop; no outer break; no return; no loop-carried state
          ...     # inner loops may use `break` safely; `acc` only updated via `acc += ...`
      return acc
    """
    if not is_pure:
        return None
    if ret_clue == "f64":
        if not float_heavy:
            return None
        expect_int_zero = False
    elif ret_clue == "i64":
        expect_int_zero = True
    else:
        return None

    stmts = [
        s
        for s in fn_node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if len(stmts) < 3 or not isinstance(stmts[-1], ast.Return):
        return None
    ret = stmts[-1].value
    if not isinstance(ret, ast.Name):
        return None
    acc_name = ret.id

    # Must initialize acc = 0.0 (float) or acc = 0 (int) before the outer for-loop,
    # with only pure Assign statements prior to the single outer For loop.
    init_found = False
    outer_for: ast.For | None = None
    pre_loop_vars: set[str] = {a.arg for a in fn_node.args.args}
    for s in stmts[:-1]:
        if outer_for is not None:
            return None  # statements after outer loop before return
        if isinstance(s, ast.Assign):
            assigned_names: set[str] = set()
            for t in s.targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        pre_loop_vars.add(sub.id)
                        assigned_names.add(sub.id)
            if acc_name in assigned_names:
                if (
                    len(s.targets) == 1
                    and isinstance(s.targets[0], ast.Name)
                    and s.targets[0].id == acc_name
                    and isinstance(s.value, ast.Constant)
                    and not isinstance(s.value.value, bool)
                    and (
                        (expect_int_zero and type(s.value.value) is int and s.value.value == 0)
                        or (not expect_int_zero and isinstance(s.value.value, (int, float)) and s.value.value == 0.0)
                    )
                ):
                    init_found = True
                else:
                    init_found = False
        elif isinstance(s, ast.For):
            outer_for = s
        else:
            return None  # non-assign control flow before outer loop
    if not init_found or outer_for is None or outer_for.orelse:
        return None
    if not isinstance(outer_for.target, ast.Name):
        return None

    # Do not parallelize 3-arg range loops (non-unit or negative step)
    if (
        isinstance(outer_for.iter, ast.Call)
        and _call_name(outer_for.iter) == "range"
        and len(outer_for.iter.args) == 3
    ):
        return None

    loop_targets: set[str] = set()
    for node in ast.walk(outer_for):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            loop_targets.add(node.target.id)

    # Check inside outer_for:
    # - No `return` anywhere; no `break` targeting `outer_for` (inner-loop `break` is safe!)
    # - No mutations to pre-loop variables (except `acc_name += ...` and inner loop targets)
    # - `acc_name` is ONLY updated via `acc += ...` and never read
    # - Every local read inside `outer_for` is definitely assigned in the same iteration
    #   (prevents implicit loop-carried local variables)
    has_add_update = False
    global_allowed = (
        {"math"}
        | {b.split(".")[0] for b in PURE_BUILTINS}
        | set(allowed_callees or set())
    )

    def _check_expr_reads(expr: ast.AST, defined: set[str]) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id == acc_name:
                    return False
                if sub.id not in defined and sub.id not in global_allowed:
                    return False
        return True

    def _walk_block(
        block: list[ast.stmt],
        defined: set[str],
        in_inner_loop: bool,
    ) -> set[str] | None:
        nonlocal has_add_update
        cur_def = set(defined)
        for st in block:
            if isinstance(st, ast.Return):
                return None
            if isinstance(st, ast.Break):
                if not in_inner_loop:
                    return None  # breaking outer loop prevents parallel slicing
                continue
            if isinstance(st, ast.Continue):
                continue
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.AugAssign):
                if not isinstance(st.target, ast.Name):
                    return None
                tname = st.target.id
                if tname == acc_name:
                    if not isinstance(st.op, ast.Add):
                        return None
                    if not _check_expr_reads(st.value, cur_def):
                        return None
                    has_add_update = True
                else:
                    if tname in pre_loop_vars:
                        return None  # loop-carried state mutation
                    if tname not in cur_def:
                        return None  # reading unassigned local (loop-carried!)
                    if not _check_expr_reads(st.value, cur_def):
                        return None
            elif isinstance(st, ast.Assign):
                if not _check_expr_reads(st.value, cur_def):
                    return None
                for t in st.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name):
                            if sub.id == acc_name:
                                return None
                            if sub.id in pre_loop_vars and sub.id not in loop_targets:
                                return None  # loop-carried state mutation
                            cur_def.add(sub.id)
            elif isinstance(st, ast.If):
                if not _check_expr_reads(st.test, cur_def):
                    return None
                b_def = _walk_block(st.body, cur_def, in_inner_loop)
                if b_def is None:
                    return None
                e_def = _walk_block(st.orelse, cur_def, in_inner_loop) if st.orelse else set(cur_def)
                if e_def is None:
                    return None
                b_exits = _stmt_always_exits_iter(st.body)
                e_exits = _stmt_always_exits_iter(st.orelse) if st.orelse else False
                if b_exits and not e_exits:
                    cur_def = e_def
                elif e_exits and not b_exits:
                    cur_def = b_def
                else:
                    cur_def = b_def & e_def
            elif isinstance(st, ast.For):
                if st.orelse or not isinstance(st.target, ast.Name):
                    return None
                if not _check_expr_reads(st.iter, cur_def):
                    return None
                inner_def = set(cur_def)
                inner_def.add(st.target.id)
                if _walk_block(st.body, inner_def, in_inner_loop=True) is None:
                    return None
            elif isinstance(st, ast.While):
                if st.orelse:
                    return None
                if not _check_expr_reads(st.test, cur_def):
                    return None
                if _walk_block(st.body, cur_def, in_inner_loop=True) is None:
                    return None
            else:
                return None
        return cur_def

    init_defined = (pre_loop_vars - {acc_name}) | {outer_for.target.id}
    if not _check_expr_reads(outer_for.iter, pre_loop_vars - {acc_name}):
        return None
    if _walk_block(outer_for.body, init_defined, in_inner_loop=False) is None:
        return None

    if not has_add_update:
        return None

    return acc_name


def _detect_atomic_inplace_target(
    fn_node: ast.FunctionDef,
    visitor: _FunctionAnalyzer,
) -> str | None:
    """Detect single-container elementwise in-place mutation safe for two-phase atomic execution.

    Pattern:
      [optional pure scalar setup, e.g. n = len(xs)]
      for i in range(len(xs)):   # or range(0, len(xs)) / range(n)
          [optional pure scalar locals reading only xs[i] and scalar params]
          xs[i] = <pure_expr(xs[i], i, scalar_params)>   # or xs[i] <op>= ...
      [optional pure return, e.g. return len(xs) or return None]

    Soundness invariants enforced statically:
      - No global/nonlocal mutations, no dynamic hazards, no unsupported constructs, no unknown/internal calls.
      - `xs` is a parameter and is the ONLY mutated container (no aliasing with other containers).
      - Every subscript anywhere in the loop is `xs[i]` at the exact loop index `i` (no loop-carried reads).
      - No early exit (`break`/`continue`/`return`) or branches/nested loops inside the mutation loop.
    """
    if (
        not visitor.mutates_containers
        or visitor.mutates_globals
        or visitor.dynamic_hazards
        or visitor.unsupported
        or visitor.unknown_callees
        or visitor.internal_callees
    ):
        return None

    stmts = [
        s
        for s in fn_node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if not stmts:
        return None

    # Locate the single top-level for-loop and validate pre-loop / post-loop statements
    len_aliases: dict[str, str] = {}  # local var -> param name for `n = len(param)`
    for_idx: int | None = None
    for idx, s in enumerate(stmts):
        if isinstance(s, ast.For):
            if for_idx is not None:
                return None  # multiple top-level loops
            for_idx = idx
            break
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            tname = s.targets[0].id
            if tname in visitor.param_set:
                return None  # do not allow reassigning params before loop
            if isinstance(s.value, ast.Name) and s.value.id in visitor.param_set:
                # Track alias; disallow aliasing a container param
                pass
            if (
                isinstance(s.value, ast.Call)
                and _call_name(s.value) == "len"
                and len(s.value.args) == 1
                and isinstance(s.value.args[0], ast.Name)
                and s.value.args[0].id in visitor.param_set
            ):
                len_aliases[tname] = s.value.args[0].id
            # Disallow any subscript or mutating call in pre-loop setup
            for sub in ast.walk(s.value):
                if isinstance(sub, (ast.Subscript, ast.Attribute)):
                    if not (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and f"{sub.value.id}.{sub.attr}" in PURE_BUILTINS):
                        return None
        else:
            return None

    if for_idx is None:
        return None

    # Validate post-loop statements: at most a single Return with no mutations/subscripts
    post_stmts = stmts[for_idx + 1 :]
    if len(post_stmts) > 1:
        return None
    if len(post_stmts) == 1:
        ret_s = post_stmts[0]
        if not isinstance(ret_s, ast.Return):
            return None
        if ret_s.value is not None:
            for sub in ast.walk(ret_s.value):
                if isinstance(sub, ast.Subscript):
                    return None
                if isinstance(sub, ast.Attribute):
                    if not (isinstance(sub.value, ast.Name) and f"{sub.value.id}.{sub.attr}" in PURE_BUILTINS):
                        return None

    for_stmt = stmts[for_idx]
    assert isinstance(for_stmt, ast.For)
    if for_stmt.orelse or not isinstance(for_stmt.target, ast.Name):
        return None
    ivar = for_stmt.target.id
    if ivar in visitor.param_set:
        return None

    # Validate range(len(target)) / range(0, len(target)) / range(n) / range(0, n)
    if not (isinstance(for_stmt.iter, ast.Call) and _call_name(for_stmt.iter) == "range"):
        return None
    rargs = for_stmt.iter.args
    if len(rargs) == 1:
        bound_expr = rargs[0]
    elif len(rargs) == 2:
        if not (isinstance(rargs[0], ast.Constant) and rargs[0].value == 0 and not isinstance(rargs[0].value, bool)):
            return None
        bound_expr = rargs[1]
    else:
        return None

    target_param: str | None = None
    if (
        isinstance(bound_expr, ast.Call)
        and _call_name(bound_expr) == "len"
        and len(bound_expr.args) == 1
        and isinstance(bound_expr.args[0], ast.Name)
        and bound_expr.args[0].id in visitor.param_set
    ):
        target_param = bound_expr.args[0].id
    elif isinstance(bound_expr, ast.Name) and bound_expr.id in len_aliases:
        target_param = len_aliases[bound_expr.id]
    if target_param is None:
        return None

    # Ensure target_param is not aliased to another local before the loop
    if target_param in visitor.param_aliases.values():
        return None

    # Validate loop body: pure local scalar assigns + EXACTLY ONE elementwise `target[i] = expr` (or `target[i] <op>= expr`)
    mutation_count = 0
    for body_stmt in for_stmt.body:
        if isinstance(body_stmt, ast.Assign) and len(body_stmt.targets) == 1:
            tgt = body_stmt.targets[0]
            if (
                isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == target_param
                and isinstance(tgt.slice, ast.Name)
                and tgt.slice.id == ivar
            ):
                mutation_count += 1
            elif isinstance(tgt, ast.Name) and tgt.id not in visitor.param_set and tgt.id != ivar:
                pass
            else:
                return None
        elif isinstance(body_stmt, ast.AugAssign):
            tgt = body_stmt.target
            if (
                isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == target_param
                and isinstance(tgt.slice, ast.Name)
                and tgt.slice.id == ivar
            ):
                mutation_count += 1
            else:
                return None
        else:
            return None

        # Validate every expression node inside this statement
        for sub in ast.walk(body_stmt):
            if isinstance(sub, (ast.For, ast.While, ast.If, ast.Break, ast.Continue, ast.Return)):
                return None
            if isinstance(sub, ast.Subscript):
                if not (
                    isinstance(sub.value, ast.Name)
                    and sub.value.id == target_param
                    and isinstance(sub.slice, ast.Name)
                    and sub.slice.id == ivar
                ):
                    return None
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                if cn not in PURE_BUILTINS:
                    return None
            if isinstance(sub, ast.Attribute):
                if not (isinstance(sub.value, ast.Name) and f"{sub.value.id}.{sub.attr}" in PURE_BUILTINS):
                    return None

    if mutation_count != 1:
        return None

    # Ensure no other parameter is used as a container (prevents container aliasing)
    for other_p in visitor.params:
        if other_p == target_param:
            continue
        ev = visitor.var_evidence.get(other_p, set())
        if ev & {"sequence", "indexed_sequence", "list_of_dicts", "dict_const_keys", "ascii_str_scan", "bytes_scan"}:
            return None

    return target_param


def analyze_function(
    fn: Callable[..., object],
    module_functions: set[str] | None = None,
) -> FunctionStaticFacts:
    """Run deterministic AST static analysis on a Python function."""
    raw_source = inspect.getsource(fn)
    source = textwrap.dedent(raw_source)
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]

    tree = ast.parse(source)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        raise ValueError(f"Could not find FunctionDef for {fn.__name__}")
    fn_node = fn_nodes[0]

    sibling_fns = set(module_functions or set())
    visitor = _FunctionAnalyzer(fn_node, sibling_fns)
    visitor.analyze()

    param_annotations = {
        a.arg: _annotation_to_str(a.annotation)
        for a in fn_node.args.args
        if a.annotation is not None
    }
    ret_ann = _annotation_to_str(fn_node.returns)

    # Determine float vs int dominance
    float_heavy = visitor.float_ops_count > 0 or any(
        t == "f64" for t in visitor.local_literal_types.values()
    )
    if ret_ann in ("float", "list[float]") or any(
        "float" in a for a in param_annotations.values()
    ):
        float_heavy = True

    dict_candidates: dict[str, list[str]] = {}
    for var, keys in visitor.dict_keys_by_var.items():
        if var not in visitor.non_const_dict_access and len(keys) >= 1:
            dict_candidates[var] = sorted(keys)

    param_clues: dict[str, str] = {}
    for p in visitor.params:
        param_clues[p] = _infer_param_clue(
            p,
            param_annotations.get(p),
            visitor.var_evidence.get(p, set()),
            visitor.dict_keys_by_var.get(p),
            float_heavy,
        )

    # Infer return type clue
    returns_sequence = False
    output_elem_type: str | None = None
    if ret_ann in ("list[float]", "list[int]"):
        returns_sequence = True
        output_elem_type = "f64" if "float" in ret_ann else "i64"
        ret_clue = f"list[{output_elem_type}]"
    elif ret_ann == "int":
        ret_clue = "i64"
    elif ret_ann == "float":
        ret_clue = "f64"
    elif visitor.return_exprs:
        ret0 = visitor.return_exprs[0]
        if isinstance(ret0, ast.Name) and ret0.id in visitor.local_empty_lists:
            returns_sequence = True
            output_elem_type = "f64" if float_heavy else "i64"
            ret_clue = f"list[{output_elem_type}]"
        elif isinstance(ret0, ast.Name) and ret0.id in visitor.local_literal_types:
            ret_clue = visitor.local_literal_types[ret0.id]
        else:
            ret_clue = "f64" if float_heavy else "i64"
    else:
        ret_clue = "pyobj"

    is_pure = (
        not visitor.mutates_containers
        and not visitor.mutates_globals
        and not visitor.dynamic_hazards
        and not visitor.unknown_callees
    )
    has_hazards = bool(visitor.dynamic_hazards) or bool(visitor.unknown_callees)
    atomic_inplace_target = _detect_atomic_inplace_target(fn_node, visitor)

    # Integer overflow risk exists whenever integer arithmetic runs on inputs/loops
    int_overflow_risk = (
        (not float_heavy and visitor.int_ops_count > 0)
        or (ret_clue == "i64" and visitor.int_ops_count > 0)
        or visitor.has_i64_mul_or_pow
    )

    certain_facts: list[str] = []
    speculative_hypotheses: list[str] = []

    if is_pure:
        certain_facts.append("pure_no_observable_side_effects")
    if atomic_inplace_target is not None:
        certain_facts.append(f"atomic_inplace_elementwise:{atomic_inplace_target}")
    if not has_hazards:
        certain_facts.append("no_dynamic_hazards_or_reflection")
    if visitor.uses_range_loops:
        certain_facts.append("bounded_range_loop_counters")
    for lname, ltype in sorted(visitor.local_literal_types.items()):
        certain_facts.append(f"local_init:{lname}={ltype}")
    for callee in sorted(visitor.internal_callees):
        certain_facts.append(f"closed_world_internal_callee:{callee}")
    if visitor.pure_builtins:
        certain_facts.append(f"pure_builtins:{','.join(sorted(visitor.pure_builtins))}")

    for p, clue in param_clues.items():
        if clue.startswith("list[dict("):
            speculative_hypotheses.append(f"param:{p}_is_homogeneous_dict_struct:{clue}")
        elif clue.startswith("list["):
            speculative_hypotheses.append(f"param:{p}_is_homogeneous_{clue}")
        else:
            speculative_hypotheses.append(f"param:{p}_is_exact_{clue}")
    if int_overflow_risk:
        speculative_hypotheses.append("int_arithmetic_fits_in_int64_requires_overflow_guard_unless_elided")

    # Compute deterministic static confidence score and recommended max tier
    if has_hazards or visitor.unsupported:
        confidence = 0.05
        max_tier = 0
    elif not is_pure:
        confidence = 0.45
        max_tier = 1
    else:
        score = 0.72
        if visitor.uses_range_loops or visitor.max_loop_depth >= 1:
            score += 0.08
        if float_heavy and not int_overflow_risk:
            # Float64 IEEE-754 matches Python float directly (no bigint overflow trap!)
            score += 0.12
        if param_annotations:
            score += 0.05
        if visitor.internal_callees:
            score += 0.04
        if dict_candidates:
            score += 0.04
        if int_overflow_risk:
            # Integer loops have real overflow risk -> slightly lower confidence than pure float
            score -= 0.06
        confidence = round(max(0.0, min(0.99, score)), 2)

        if confidence >= 0.90:
            max_tier = 3  # High-confidence gate-elided fast path eligible
        elif confidence >= 0.65:
            max_tier = 2  # Gated speculative eligible
        else:
            max_tier = 1  # Conservative only

    parallel_red_var = (
        None
        if visitor.local_empty_lists
        else _detect_parallel_additive_reduction(
            fn_node,
            is_pure,
            float_heavy,
            ret_clue=ret_clue,
            allowed_callees=visitor.internal_callees,
        )
    )
    if parallel_red_var:
        certain_facts.append(f"parallel_additive_reduction:{parallel_red_var}")

    return FunctionStaticFacts(
        name=fn_node.name,
        source=source,
        source_hash=source_hash,
        params=visitor.params,
        param_annotations=param_annotations,
        return_annotation=ret_ann,
        is_pure=is_pure,
        mutates_containers=visitor.mutates_containers,
        mutates_globals=visitor.mutates_globals,
        atomic_inplace_target=atomic_inplace_target,
        has_dynamic_hazards=has_hazards,
        dynamic_hazards=visitor.dynamic_hazards,
        unsupported_constructs=visitor.unsupported,
        loop_depth=visitor.max_loop_depth,
        uses_range_loops=visitor.uses_range_loops,
        internal_callees=sorted(visitor.internal_callees),
        pure_builtins_used=sorted(visitor.pure_builtins),
        unknown_callees=sorted(visitor.unknown_callees),
        local_literal_types=visitor.local_literal_types,
        inferred_param_clues=param_clues,
        inferred_return_clue=ret_clue,
        dict_struct_candidates=dict_candidates,
        int_overflow_risk=int_overflow_risk,
        float_heavy=float_heavy,
        parallel_reduction_var=parallel_red_var,
        returns_sequence=returns_sequence,
        output_elem_type=output_elem_type,
        certain_facts=certain_facts,
        speculative_hypotheses=speculative_hypotheses,
        static_confidence=confidence,
        recommended_max_tier=max_tier,
    )
