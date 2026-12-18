"""Differential & adversarial verification gate for compiled functions.

Verifies every active tier against original CPython (Tier 0) on both normal inputs
and adversarial trap inputs (int64 overflow, mixed-type lists, custom subclasses,
malformed dicts, empty containers). Automatically disables any tier that produces
a wrong result!
"""

from __future__ import annotations

from array import array
import ast
import copy
import math
import os
import pickle
import random
import re
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import (
    CompilationPlan,
    CompiledFunction,
    FunctionStaticFacts,
    VerificationCaseResult,
    VerificationReport,
)
from .packed import PackedRecords


@dataclass
class TestCase:
    name: str
    category: str  # "normal" | "overflow_trap" | "type_trap" | "subclass_trap" | "edge"
    args: tuple[Any, ...]
    float_rtol: float = 1e-9
    float_atol: float = 1e-12


def _results_match(expected: Any, actual: Any, rtol: float, atol: float) -> bool:
    if isinstance(expected, Exception) and isinstance(actual, Exception):
        return type(expected) is type(actual)
    if isinstance(expected, Exception) or isinstance(actual, Exception):
        return False
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_results_match(e, a, rtol, atol) for e, a in zip(expected, actual))
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            ef = float(expected)
            af = float(actual)
        except Exception:
            return False
        if math.isnan(ef) and math.isnan(af):
            return True
        return math.isclose(ef, af, rel_tol=rtol, abs_tol=atol)
    return expected == actual and type(expected) is type(actual)


def _eval_safely(fn: Any, args: tuple[Any, ...]) -> Any:
    try:
        args_copy = copy.deepcopy(args)
        return fn(*args_copy)
    except Exception as exc:
        return exc


def _detect_tier_and_deopt(stats: dict[str, int]) -> tuple[str, str]:
    if stats.get("tier3_hits", 0) > 0:
        tier = "Tier 3 (Elided)"
    elif stats.get("tier2_hits", 0) > 0:
        tier = "Tier 2 (Gated)"
    elif stats.get("tier1_hits", 0) > 0:
        tier = "Tier 1 (Conservative)"
    else:
        tier = "Tier 0 (CPython)"

    deopts = []
    for k in (
        "deopt_overflow",
        "deopt_type",
        "deopt_element",
        "deopt_dict_shape",
        "deopt_length",
        "deopt_numeric",
    ):
        if stats.get(k, 0) > 0:
            deopts.append(k.replace("deopt_", ""))
    return tier, (", ".join(deopts) if deopts else "none")


class _FuzzWeirdInt(int):
    def __add__(self, other: Any) -> int:
        return int(self) + int(other) + 999

    def __radd__(self, other: Any) -> int:
        return int(other) + int(self) + 999

    def __mul__(self, other: Any) -> int:
        return int(self) * int(other) + 13

    def __rmul__(self, other: Any) -> int:
        return int(other) * int(self) + 13


class _FuzzWeirdFloat(float):
    def __mul__(self, other: Any) -> float:
        return float(self) * float(other) + 37.0

    def __rmul__(self, other: Any) -> float:
        return float(other) * float(self) + 37.0


class _FuzzTrackedDict(dict):
    def __getitem__(self, key: str) -> Any:
        val = super().__getitem__(key)
        return val * 2.0 if isinstance(val, (int, float)) else val


def _sample_arg_for_type(
    ptype: str,
    mode: str,
    length: int,
    rng: random.Random,
) -> Any:
    m_dict = re.match(r"^list\[dict\(([^)]+)\)\]$", ptype)
    if m_dict:
        keys = [k.strip() for k in m_dict.group(1).split(",") if k.strip()]
        if mode == "empty":
            return []
        if mode == "packed":
            rows = [{k: rng.uniform(-5.0, 5.0) for k in keys} for _ in range(length)]
            return PackedRecords.from_dicts(rows, fields=keys)
        if mode == "nan_inf":
            rows = [{k: (float("nan") if i == 0 else 1.0) for k in keys} for i in range(max(2, length))]
            return rows
        if mode == "subclass":
            return [_FuzzTrackedDict({k: rng.uniform(0.5, 3.0) for k in keys}) for _ in range(max(2, length))]
        if mode == "bad_type":
            return [{keys[0]: "trap"}]
        return [{k: rng.uniform(-5.0, 5.0) for k in keys} for _ in range(length)]

    if ptype == "list[f64]":
        if mode == "empty":
            return []
        if mode == "zerocopy":
            return array("d", (rng.uniform(-5.0, 5.0) for _ in range(length)))
        if mode == "nan_inf":
            return [1.0, float("inf"), -2.0] + [1.0] * max(0, length - 3)
        if mode == "subclass":
            return [_FuzzWeirdFloat(2.0)] + [1.5] * max(1, length - 1)
        if mode == "bad_type":
            return [1.0, "trap"]
        return [rng.uniform(-5.0, 5.0) for _ in range(length)]

    if ptype == "list[i64]":
        if mode == "empty":
            return []
        if mode == "zerocopy":
            return array("q", (rng.randint(-50, 50) for _ in range(length)))
        if mode == "overflow":
            return [2**62, 2**62, 10**25]
        if mode == "subclass":
            return [_FuzzWeirdInt(3), 4, 5]
        if mode == "bad_type":
            return [1, "trap"]
        return [rng.randint(-50, 50) for _ in range(length)]

    if ptype == "i64":
        if mode == "empty":
            return 0
        if mode == "overflow":
            return 10**10
        if mode == "subclass":
            return _FuzzWeirdInt(5)
        if mode == "bad_type":
            return 2.5
        return rng.randint(1, 25)

    if ptype == "f64":
        if mode == "empty":
            return 0.0
        if mode == "nan_inf":
            return float("nan")
        if mode == "subclass":
            return _FuzzWeirdFloat(2.5)
        if mode == "bad_type":
            return "trap"
        return rng.uniform(-10.0, 10.0)

    if ptype == "ascii_str":
        if mode == "empty":
            return ""
        if mode == "bad_type":
            return "café 🚀 world\n"
        return "alpha beta\tgamma\ndelta " * max(1, length // 10)

    if ptype == "bytes":
        if mode == "empty":
            return b""
        if mode == "bad_type":
            return "not_bytes"
        return (b"a,b,c\nd,e,f\n" * max(1, length // 10))

    return 1


def generate_auto_fuzz_cases(
    facts: FunctionStaticFacts,
    plan: CompilationPlan,
    seed: int = 2026,
) -> list[TestCase]:
    """Synthesize deterministic normal, SIMD-tail, zero-copy, and adversarial fuzz cases."""
    rng = random.Random(seed)
    t3 = plan.tiers.get(3)
    t2 = plan.tiers.get(2)
    ptypes = (
        t3.param_types
        if (t3 and t3.enabled)
        else (t2.param_types if (t2 and t2.enabled) else facts.inferred_param_clues)
    )
    if not ptypes:
        return []

    cases: list[TestCase] = []
    # Normal + odd SIMD tail sizes (0, 1, 3, 17, 131 to trigger tail & parallel slicing!)
    for label, sz in [("fuzz_empty", 0), ("fuzz_n1", 1), ("fuzz_n7", 7), ("fuzz_n17", 17), ("fuzz_n131", 131)]:
        mode = "empty" if sz == 0 else "normal"
        # Avoid huge O(N^2) fuzz runtimes for N=131 when loop_depth>=2 by capping at 25 unless needed
        eff_sz = min(sz, 35) if (facts.loop_depth >= 2 and sz > 35) else sz
        args = tuple(_sample_arg_for_type(ptypes.get(p, "f64"), mode, eff_sz, rng) for p in facts.params)
        cases.append(TestCase(label, "edge" if sz <= 1 else "normal", args, float_rtol=1e-7))

    # Zero-copy buffer / PackedRecords verification
    has_list_f = any(t in ("list[f64]", "list[i64]") for t in ptypes.values())
    has_dict_l = any(t.startswith("list[dict(") for t in ptypes.values())
    if has_list_f or has_dict_l:
        zc_mode = "packed" if has_dict_l else "zerocopy"
        args = tuple(_sample_arg_for_type(ptypes.get(p, "f64"), zc_mode, 19, rng) for p in facts.params)
        cases.append(TestCase("fuzz_zerocopy", "normal", args, float_rtol=1e-7))

    # Numeric NaN/Inf trap (verifies DEOPT_NUMERIC catches non-finite results!)
    if facts.float_heavy:
        args = tuple(_sample_arg_for_type(ptypes.get(p, "f64"), "nan_inf", 5, rng) for p in facts.params)
        cases.append(TestCase("fuzz_nan_inf_trap", "numeric_trap", args, float_rtol=1e-7))

    # Integer overflow trap (avoid huge positive loop counts so Tier 0 Python finishes instantly)
    if facts.int_overflow_risk:
        range_start_params: set[str] = set()
        try:
            tree = ast.parse(facts.source)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "range"
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and isinstance(node.args[1], ast.BinOp)
                    and isinstance(node.args[1].op, ast.Add)
                ):
                    s_name = node.args[0].id
                    b = node.args[1]
                    if (isinstance(b.left, ast.Name) and b.left.id == s_name) or (
                        isinstance(b.right, ast.Name) and b.right.id == s_name
                    ):
                        range_start_params.add(s_name)
        except Exception:
            pass

        ov_args = []
        used_big_start = False
        used_neg_bigint = False
        for idx, p in enumerate(facts.params):
            pt = ptypes.get(p, "i64")
            if pt == "i64" and p in range_start_params and not used_big_start:
                # Shifts range(start, start + count) to ~2^35 while keeping trip count tiny (5)
                ov_args.append(2**35)
                used_big_start = True
            elif pt == "i64" and facts.uses_range_loops:
                if not used_big_start and not used_neg_bigint:
                    # Negative >64-bit bigint: triggers DEOPT_OVERFLOW while range(n) runs 0 iterations!
                    ov_args.append(-(2**70))
                    used_neg_bigint = True
                else:
                    ov_args.append(5)
            elif pt == "i64" and idx == 0:
                ov_args.append(2**35)
            else:
                ov_args.append(_sample_arg_for_type(pt, "overflow", 4, rng))
        cases.append(TestCase("fuzz_int_overflow", "overflow_trap", tuple(ov_args)))

    # Subclass trap (verifies CheckExact catches custom overrides)
    sub_args = []
    for idx, p in enumerate(facts.params):
        pt = ptypes.get(p, "f64")
        if idx == 0:
            sub_args.append(_sample_arg_for_type(pt, "subclass", 4, rng))
        else:
            sub_args.append(_sample_arg_for_type(pt, "normal", 4, rng))
    cases.append(TestCase("fuzz_subclass_trap", "subclass_trap", tuple(sub_args), float_rtol=1e-7))

    # Bad element / type trap (verifies graceful deopt + exact Python exception)
    bad_args = []
    for idx, p in enumerate(facts.params):
        pt = ptypes.get(p, "f64")
        if idx == 0:
            bad_args.append(_sample_arg_for_type(pt, "bad_type", 2, rng))
        else:
            bad_args.append(_sample_arg_for_type(pt, "normal", 2, rng))
    cases.append(TestCase("fuzz_bad_type_trap", "type_trap", tuple(bad_args), float_rtol=1e-7))

    return cases


def verify_compiled_function(
    compiled: CompiledFunction,
    test_cases: list[TestCase],
) -> VerificationReport:
    """Run differential verification; auto-disable any tier that fails a trap or normal case."""
    if compiled.native_module is None:
        # Tier 0 only (kept in Python)
        results: list[VerificationCaseResult] = []
        for tc in test_cases:
            exp = _eval_safely(compiled.original_fn, tc.args)
            results.append(
                VerificationCaseResult(
                    name=tc.name,
                    category=tc.category,
                    passed=True,
                    expected=repr(exp)[:60],
                    actual=repr(exp)[:60],
                    tier_used="Tier 0 (CPython)",
                    deopt_reason="kept_python",
                    detail="Function kept in CPython by static analyzer/planner",
                )
            )
        report = VerificationReport(
            function_name=compiled.name,
            all_passed=True,
            active_tiers=[0],
            disabled_tiers={},
            cases=results,
        )
        compiled.verification = report
        return report

    disabled_tiers: dict[int, str] = {}

    # Phase 1: Audit each enabled tier from highest (3) down to lowest (1)
    for tier in (3, 2, 1):
        tspec = compiled.plan.tiers.get(tier)
        if not tspec or not tspec.enabled:
            continue

        compiled.set_max_tier(tier)
        tier_failed_reason: str | None = None
        for tc in test_cases:
            expected = _eval_safely(compiled.original_fn, tc.args)
            compiled.reset_stats()
            actual = _eval_safely(compiled, tc.args)
            if not _results_match(expected, actual, tc.float_rtol, tc.float_atol):
                tier_failed_reason = (
                    f"Mismatch on '{tc.name}' ({tc.category}): "
                    f"expected={expected!r}, got={actual!r}"
                )
                break

        if tier_failed_reason is not None:
            compiled.native_module.disable_tier(tier)
            tspec.enabled = False
            disabled_tiers[tier] = tier_failed_reason

    # Phase 2: Restore full clamp=3 and run final verification recording actual tier & deopt reasons
    compiled.set_max_tier(3)
    case_results: list[VerificationCaseResult] = []
    all_passed = True
    for tc in test_cases:
        expected = _eval_safely(compiled.original_fn, tc.args)
        compiled.reset_stats()
        actual = _eval_safely(compiled, tc.args)
        stats = compiled.stats()
        tier_used, deopt_reason = _detect_tier_and_deopt(stats)
        ok = _results_match(expected, actual, tc.float_rtol, tc.float_atol)
        if not ok:
            all_passed = False
        case_results.append(
            VerificationCaseResult(
                name=tc.name,
                category=tc.category,
                passed=ok,
                expected=repr(expected)[:60],
                actual=repr(actual)[:60],
                tier_used=tier_used,
                deopt_reason=deopt_reason,
                detail="" if ok else f"Expected {expected!r}, got {actual!r}",
            )
        )

    active_tiers = [0] + [
        t for t in (1, 2, 3) if t in compiled.plan.tiers and compiled.plan.tiers[t].enabled
    ]
    compiled.reset_stats()

    report = VerificationReport(
        function_name=compiled.name,
        all_passed=all_passed,
        active_tiers=sorted(active_tiers),
        disabled_tiers=disabled_tiers,
        cases=case_results,
    )
    compiled.verification = report
    return report


_SUBPROCESS_PROBE_SCRIPT = r"""
import importlib.util, pickle, sys, sysconfig
from pathlib import Path

payload = pickle.loads(sys.stdin.buffer.read())
so_path = Path(payload["so_path"])
ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
mod_name = so_path.name[:-len(ext_suffix)] if so_path.name.endswith(ext_suffix) else so_path.stem

spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
if spec is None or spec.loader is None:
    sys.stderr.write("Failed to create module spec for synthesized .so\n")
    sys.exit(2)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.register_fallbacks(lambda *a: None, {})
mod.set_max_tier(3)

for args in payload["probe_args"]:
    try:
        mod.call(*args)
    except Exception:
        pass
"""


def probe_so_in_subprocess(
    so_path: str | Path,
    facts: FunctionStaticFacts,
    plan: CompilationPlan,
    test_cases: list[TestCase] | None = None,
    timeout_s: float = 15.0,
) -> tuple[bool, str | None]:
    """Execute untrusted compiled `.so` in a crash-isolated child process before parent load.

    Catches native crashes (`SIGSEGV`, `SIGBUS`, `SIGABRT`, `SIGFPE`) and infinite loops
    (timeouts) in LLM-synthesized C kernels without bringing down the host Python process.
    """
    probe_args: list[tuple[Any, ...]] = []
    for tc in generate_auto_fuzz_cases(facts, plan):
        try:
            pickle.dumps(tc.args)
            probe_args.append(tc.args)
        except Exception:
            pass
    for tc in test_cases or []:
        try:
            pickle.dumps(tc.args)
            probe_args.append(tc.args)
        except Exception:
            pass

    payload = pickle.dumps({"so_path": str(so_path), "probe_args": probe_args})
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_PROBE_SCRIPT],
            input=payload,
            capture_output=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return (
            False,
            f"Synthesized Tier 3 kernel timed out after {timeout_s:.1f}s (possible infinite loop)",
        )

    if proc.returncode != 0:
        stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        if proc.returncode < 0:
            sig = -proc.returncode
            return (
                False,
                f"Synthesized Tier 3 kernel crashed child process with signal {sig} (rc={proc.returncode})"
                + (f": {stderr_txt}" if stderr_txt else ""),
            )
        return (
            False,
            f"Synthesized Tier 3 kernel probe exited with code {proc.returncode}"
            + (f": {stderr_txt}" if stderr_txt else ""),
        )
    return True, None
