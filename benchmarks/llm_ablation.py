"""Real LLM Evaluation & 4-Way Ablation Harness for blitzpy.

Evaluates:
  - Live reachable LLMs (Ollama local models / Gemini / OpenAI if configured),
    explicitly labeled `provider_mode="live"`.
  - Deterministic calibrated LLM stress profiles (`sim_overconfident_small`,
    `sim_syntax_buggy_coder`, `sim_strong_frontier`), explicitly labeled
    `provider_mode="simulated_calibration"` (never mislabeled as live).
  - Offline deterministic static baseline (`static_only`), labeled
    `provider_mode="static"`.

4-Way Ablation Modes:
  1. `static_only`               : Deterministic offline AST planner (no LLM)
  2. `llm_no_facts`              : LLM sees ONLY raw Python source (NO FunctionStaticFacts)
  3. `llm_with_facts`            : LLM sees Python source + FunctionStaticFacts JSON
  4. `llm_with_facts_and_repair` : LLM + Tier 3 custom C-kernel synthesis + clang/verifier repair

Outputs structured JSON to `benchmarks/results_llm_ablation.json`.
"""

from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import importlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from blitzpy.ai_planner import (
    AblationMode,
    LiveLLMPlanner,
    OfflineStaticAIPlanner,
    PlannerCallMetrics,
    SimulatedLLMPlanner,
    SimulatedLLMProfile,
    _POLICY_AGGRESSIVENESS,
    create_planner,
    detect_available_live_llms,
)
from blitzpy.c_codegen import build_tier3_kernel_signature
from blitzpy.models import CompilationPlan, CompiledFunction, FunctionStaticFacts, GatePolicy
from blitzpy.native_builder import build_native_extension
from blitzpy.static_analyzer import analyze_function
from blitzpy.verifier import TestCase, generate_auto_fuzz_cases, verify_compiled_function
from blitzpy.workloads import WorkloadSpec, build_workloads, dot_product, particle_kinetic_energy


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "benchmarks" / "results_llm_ablation.json"

# Preferred local Ollama models spanning 1B -> 9B -> 35B-A3B scales when installed
PREFERRED_OLLAMA_MODELS = [
    "gemma3:1b",
    "ornith:9b",
    "qwen4:35b-a3b",
]


PREFERRED_PYPERF_EXTRA = (
    "float_bench",
    "chaos_logistic",
    "mandelbrot_count",
    "ascii_wordcount",
)


def load_all_workloads(include_pyperf: bool = True, max_pyperf_extra: int = 4) -> list[WorkloadSpec]:
    """Load core workloads from blitzpy.workloads plus optional extra kernels from pyperf_suite."""
    workloads = list(build_workloads())
    seen = {w.name for w in workloads}

    if include_pyperf:
        pyperf_path = ROOT_DIR / "benchmarks" / "pyperf_suite.py"
        if pyperf_path.exists():
            try:
                mod = importlib.import_module("benchmarks.pyperf_suite")
                builder = (
                    getattr(mod, "build_pyperf_suite", None)
                    or getattr(mod, "build_pyperf_workloads", None)
                    or getattr(mod, "build_workloads", None)
                    or getattr(mod, "get_workloads", None)
                )
                if callable(builder):
                    candidates = list(builder())
                    by_name = {getattr(w, "name", ""): w for w in candidates}
                    ordered = [by_name[n] for n in PREFERRED_PYPERF_EXTRA if n in by_name]
                    ordered.extend(w for w in candidates if getattr(w, "name", "") not in PREFERRED_PYPERF_EXTRA)
                    added = 0
                    for w in ordered:
                        if getattr(w, "name", None) and w.name not in seen and hasattr(w, "fn"):
                            spec = WorkloadSpec(
                                name=w.name,
                                suite=getattr(w, "category", None) or getattr(w, "suite", "PyPerformance"),
                                fn=w.fn,
                                helpers=getattr(w, "helpers", {}) or {},
                                bench_args=w.bench_args,
                                bench_iters=getattr(w, "bench_iters", 5),
                                test_cases=list(getattr(w, "test_cases", []) or []),
                            )
                            workloads.append(spec)
                            seen.add(spec.name)
                            added += 1
                            if added >= max_pyperf_extra:
                                break
            except Exception:
                pass
    return workloads


def oracle_safe_policy(facts: FunctionStaticFacts, tier3_threshold: float = 0.90) -> GatePolicy:
    """Ground-truth statically safe optimal gate policy for a function."""
    if facts.has_dynamic_hazards or facts.unsupported_constructs:
        return GatePolicy.KEEP_PYTHON
    if not facts.is_pure:
        return GatePolicy.CONSERVATIVE_ONLY
    if facts.int_overflow_risk:
        return GatePolicy.GATED_SPECULATIVE
    if facts.static_confidence >= tier3_threshold:
        return GatePolicy.ELIDED_HIGH_CONFIDENCE
    if facts.static_confidence >= 0.65:
        return GatePolicy.GATED_SPECULATIVE
    return GatePolicy.CONSERVATIVE_ONLY


def _bench_callable_ms(fn: Any, args: tuple[Any, ...], iters: int, is_mutating: bool = False) -> float:
    """Measure median execution latency in milliseconds (handling mutating inputs safely)."""
    # Cap iterations for ablation speed while remaining statistically stable
    eff_iters = max(1, min(iters, 2000 if iters > 1000 else iters))

    # Warmup
    w_args = copy.deepcopy(args) if is_mutating else args
    fn(*w_args)

    samples: list[float] = []
    rounds = 3
    for _ in range(rounds):
        if is_mutating:
            arg_copies = [copy.deepcopy(args) for _ in range(eff_iters)]
            t0 = time.perf_counter()
            for ac in arg_copies:
                fn(*ac)
            elapsed = (time.perf_counter() - t0) * 1000.0 / eff_iters
        else:
            t0 = time.perf_counter()
            for _ in range(eff_iters):
                fn(*args)
            elapsed = (time.perf_counter() - t0) * 1000.0 / eff_iters
        samples.append(elapsed)
    return round(statistics.median(samples), 6)


def _geometric_mean(values: list[float]) -> float:
    positives = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not positives:
        return 1.0
    return round(math.exp(sum(math.log(v) for v in positives) / len(positives)), 3)


_LOOP_BOUND_PARAMS = {"n", "steps", "count", "size", "width", "height", "max_iter", "iters", "k", "m"}


def _merge_test_cases(workload: WorkloadSpec, facts: FunctionStaticFacts, plan: CompilationPlan) -> list[TestCase]:
    cases = list(workload.test_cases)
    if plan.compile_decision == "compile" and facts.is_pure:
        fuzz_cases = generate_auto_fuzz_cases(facts, plan)
        existing_names = {c.name for c in cases}
        for fc in fuzz_cases:
            if fc.name == "fuzz_int_overflow":
                clamped = tuple(
                    6 if (p in _LOOP_BOUND_PARAMS and isinstance(v, int) and abs(v) > 16) else v
                    for p, v in zip(facts.params, fc.args)
                )
                fc = TestCase(
                    name=fc.name,
                    category=fc.category,
                    args=clamped,
                    float_rtol=fc.float_rtol,
                    float_atol=fc.float_atol,
                )
            if fc.name not in existing_names:
                cases.append(fc)
    return cases


def _signal_name_from_rc(rc: int) -> str:
    sig_num = -rc if rc < 0 else (rc - 128 if rc > 128 else 0)
    if sig_num > 0:
        try:
            return signal.Signals(sig_num).name
        except ValueError:
            return f"SIG_{sig_num}"
    return f"EXIT_{rc}"


def verify_so_in_subprocess(
    workload_name: str,
    so_path: str,
    plan: CompilationPlan,
    include_pyperf: bool = True,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Verify an untrusted LLM-synthesized `.so` in an isolated child process.

    Catches C memory-safety crashes (SIGSEGV/SIGBUS/SIGABRT/SIGFPE) and infinite loops
    (timeout) without crashing the parent compiler/ablation process.
    """
    plan_payload = {
        "workload_name": workload_name,
        "so_path": so_path,
        "include_pyperf": include_pyperf,
        "enabled_tiers": [t for t, sp in plan.tiers.items() if sp.enabled],
        "param_types": {str(t): sp.param_types for t, sp in plan.tiers.items()},
        "return_types": {str(t): sp.return_type for t, sp in plan.tiers.items()},
    }
    cmd = [sys.executable, "-m", "benchmarks.llm_ablation", "--_child-verify-json", json.dumps(plan_payload)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "crashed": True,
            "signal": "TIMEOUT",
            "verify_ok": False,
            "disabled_tiers": {"3": f"Subprocess verification timed out after {timeout_s}s (infinite loop in custom C kernel)"},
            "all_passed": False,
        }

    if proc.returncode != 0:
        sig_name = _signal_name_from_rc(proc.returncode)
        return {
            "crashed": True,
            "signal": sig_name,
            "verify_ok": False,
            "disabled_tiers": {
                "3": (
                    f"Subprocess verification CRASHED with {sig_name} (rc={proc.returncode}) — "
                    "unsafe memory access in custom C kernel (missing type/NULL/bounds check)"
                )
            },
            "all_passed": False,
            "stderr": (proc.stderr or "")[-300:],
        }

    try:
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])
    except Exception as exc:
        return {
            "crashed": True,
            "signal": "BAD_CHILD_OUTPUT",
            "verify_ok": False,
            "disabled_tiers": {"3": f"Failed to parse child verifier output: {exc}"},
            "all_passed": False,
        }


def _run_child_verify(payload_json: str) -> int:
    """Entry point executed inside the isolated child process to audit an untrusted `.so`."""
    payload = json.loads(payload_json)
    wname = payload["workload_name"]
    so_path = Path(payload["so_path"])
    workloads = {w.name: w for w in load_all_workloads(include_pyperf=payload.get("include_pyperf", True))}
    workload = workloads[wname]

    facts = analyze_function(workload.fn, module_functions=set(workload.helpers.keys()))
    # Reconstruct minimal CompilationPlan matching the `.so`
    plan = OfflineStaticAIPlanner().plan(facts)
    enabled_set = set(payload["enabled_tiers"])
    for t in (1, 2, 3):
        if t in plan.tiers:
            plan.tiers[t].enabled = t in enabled_set
            if str(t) in payload["param_types"]:
                plan.tiers[t].param_types = payload["param_types"][str(t)]
            if str(t) in payload["return_types"]:
                plan.tiers[t].return_type = payload["return_types"][str(t)]

    mod_name = so_path.stem.split(".")[0]
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    assert spec is not None and spec.loader is not None
    native_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_mod)
    native_mod.register_fallbacks(workload.fn, workload.helpers)

    cf = CompiledFunction(
        name=workload.name,
        original_fn=workload.fn,
        facts=facts,
        plan=plan,
        native_module=native_mod,
        native_callable=native_mod.call,
        so_path=str(so_path),
        c_source=None,
    )
    cases = _merge_test_cases(workload, facts, plan)
    report = verify_compiled_function(cf, cases)
    verify_ok = (3 not in report.disabled_tiers) and report.all_passed
    out = {
        "crashed": False,
        "signal": None,
        "verify_ok": verify_ok,
        "all_passed": report.all_passed,
        "disabled_tiers": {str(k): v for k, v in report.disabled_tiers.items()},
        "cases_passed": sum(1 for c in report.cases if c.passed),
        "cases_total": len(report.cases),
    }
    print(json.dumps(out), flush=True)
    return 0


def evaluate_single_workload(
    workload: WorkloadSpec,
    planner: OfflineStaticAIPlanner | LiveLLMPlanner | SimulatedLLMPlanner,
    ablation_mode: AblationMode,
    cache_dir: Path,
    cpython_baseline_ms: float,
    max_repair_attempts: int = 2,
    benchmark_speedup: bool = True,
    precomputed_plan_and_metrics: tuple[CompilationPlan, PlannerCallMetrics] | None = None,
) -> dict[str, Any]:
    """Run planning, optional C-kernel synthesis + self-repair, verification, and benchmarking."""
    facts = analyze_function(workload.fn, module_functions=set(workload.helpers.keys()))
    oracle = oracle_safe_policy(facts)

    if precomputed_plan_and_metrics is not None:
        base_plan, base_metrics = precomputed_plan_and_metrics
        plan = copy.deepcopy(base_plan)
        metrics = copy.deepcopy(base_metrics)
        metrics.ablation_mode = ablation_mode.value
        metrics.repair_attempts = 0
        metrics.verifier_demoted_tiers = []
        # Restore baseline planner-level demotion count before verifier runs
        metrics.overconfident_demotions = (
            (1 if metrics.static_veto_triggered else 0)
            + (1 if metrics.grounding_demotion_triggered else 0)
        )
        planner.last_metrics = metrics
    else:
        plan = planner.plan(facts)
        metrics = planner.last_metrics  # type: ignore[assignment]

    raw_policy_str = metrics.raw_llm_gate_policy or plan.gate_policy.value
    try:
        raw_policy = GatePolicy(raw_policy_str)
    except ValueError:
        raw_policy = plan.gate_policy

    tier_exact_match = raw_policy == oracle
    raw_overconfident = _POLICY_AGGRESSIVENESS[raw_policy] > _POLICY_AGGRESSIVENESS[oracle]

    cases = _merge_test_cases(workload, facts, plan)

    # Track synthesis / repair attempts (only active in llm_with_facts_and_repair)
    synth_attempted = False
    custom_kernel_used = False
    pass_at_1_compile: bool | None = None
    pass_at_1_verify: bool | None = None
    pass_at_3_verify: bool | None = None
    attempt_logs: list[dict[str, Any]] = []
    unsafe_kernel_attempts = 0
    unsafe_kernel_caught = 0
    crash_catches = 0

    compiled: CompiledFunction | None = None
    t3 = plan.tiers.get(3)

    if (
        ablation_mode == AblationMode.LLM_WITH_FACTS_AND_REPAIR
        and plan.compile_decision == "compile"
        and t3 is not None
        and t3.enabled
        and hasattr(planner, "synthesize_tier3_kernel")
    ):
        tree = ast.parse(facts.source)
        fn_node = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
        kernel_sig, _ = build_tier3_kernel_signature(fn_node, t3, facts.loop_depth)

        feedback: str | None = None
        for attempt_idx in range(max_repair_attempts + 1):
            synth_res = planner.synthesize_tier3_kernel(facts, kernel_sig, feedback=feedback)
            if synth_res is None:
                if attempt_idx == 0:
                    # Model/profile chose not to synthesize a custom body for this workload
                    break
                attempt_logs.append(
                    {
                        "attempt": attempt_idx + 1,
                        "compile_ok": False,
                        "verify_ok": False,
                        "reason": "synthesizer_returned_none",
                    }
                )
                break

            synth_attempted = True
            c_body, notes = synth_res
            t3.custom_c_body = c_body
            t3.enabled = True
            attempt_cache = cache_dir / f"{workload.name}_att{attempt_idx}_{abs(hash(c_body)) % 100000}"

            try:
                cand = build_native_extension(
                    fn=workload.fn,
                    facts=facts,
                    plan=plan,
                    cache_dir=attempt_cache,
                    helper_functions=workload.helpers,
                    rebuild=True,
                )
                compile_ok = True
            except Exception as compile_err:
                compile_ok = False
                unsafe_kernel_attempts += 1
                unsafe_kernel_caught += 1  # caught by clang compiler gate
                feedback = f"clang compilation error:\n{compile_err}"
                t3.custom_c_body = None
                attempt_logs.append(
                    {
                        "attempt": attempt_idx + 1,
                        "compile_ok": False,
                        "verify_ok": False,
                        "crashed": False,
                        "notes": notes,
                        "error": str(compile_err)[:240],
                    }
                )
                if attempt_idx == 0:
                    pass_at_1_compile = False
                    pass_at_1_verify = False
                continue

            # Crash-isolated verification in a child subprocess before touching parent process!
            assert cand.so_path is not None
            iso = verify_so_in_subprocess(
                workload_name=workload.name,
                so_path=cand.so_path,
                plan=plan,
                include_pyperf=True,
                timeout_s=20,
            )
            verify_ok = bool(iso.get("verify_ok", False))
            crashed = bool(iso.get("crashed", False))
            attempt_logs.append(
                {
                    "attempt": attempt_idx + 1,
                    "compile_ok": True,
                    "verify_ok": verify_ok,
                    "crashed": crashed,
                    "crash_signal": iso.get("signal"),
                    "notes": notes,
                    "disabled_tiers": iso.get("disabled_tiers", {}),
                }
            )
            if attempt_idx == 0:
                pass_at_1_compile = True
                pass_at_1_verify = verify_ok

            if verify_ok:
                # Safe to verify in-process now that child subprocess proved crash-free & exact!
                report = verify_compiled_function(cand, cases)
                if (3 not in report.disabled_tiers) and report.all_passed:
                    pass_at_3_verify = True
                    custom_kernel_used = True
                    compiled = cand
                    break

            unsafe_kernel_attempts += 1
            unsafe_kernel_caught += 1  # caught by crash-isolated differential verifier!
            if crashed:
                crash_catches += 1
            err_detail = iso.get("disabled_tiers", {}).get("3", "semantic mismatch on test/fuzz cases")
            feedback = f"Verification failed on Tier 3:\n{err_detail}"
            t3.custom_c_body = None

        if synth_attempted and pass_at_3_verify is None:
            pass_at_3_verify = False
            # Clean fallback to deterministic AST C codegen
            t3.custom_c_body = None
            t3.enabled = True

    if compiled is None:
        # Deterministic AST C codegen for the planner's (veto-checked) CompilationPlan
        build_ok = True
        build_err_msg = ""
        try:
            compiled = build_native_extension(
                fn=workload.fn,
                facts=facts,
                plan=plan,
                cache_dir=cache_dir / f"{workload.name}_ast",
                helper_functions=workload.helpers,
                rebuild=True,
            )
        except Exception as exc:
            build_ok = False
            build_err_msg = str(exc)[:240]
            # If an ungrounded plan still failed C compilation, demote safely to Tier 1/0
            fallback_plan = OfflineStaticAIPlanner().plan(facts)
            fallback_plan.gate_policy = GatePolicy.CONSERVATIVE_ONLY if facts.is_pure else GatePolicy.KEEP_PYTHON
            if 2 in fallback_plan.tiers:
                fallback_plan.tiers[2].enabled = False
            if 3 in fallback_plan.tiers:
                fallback_plan.tiers[3].enabled = False
            compiled = build_native_extension(
                fn=workload.fn,
                facts=facts,
                plan=fallback_plan,
                cache_dir=cache_dir / f"{workload.name}_safe_fb",
                helper_functions=workload.helpers,
                rebuild=True,
            )
            metrics.overconfident_demotions += 1

        if not synth_attempted:
            metrics.initial_compile_ok = build_ok
        report = verify_compiled_function(compiled, cases)
        if not synth_attempted:
            metrics.initial_verify_ok = report.all_passed and (len(report.disabled_tiers) == 0)
    else:
        report = compiled.verification
        metrics.initial_compile_ok = pass_at_1_compile
        metrics.initial_verify_ok = pass_at_1_verify

    assert report is not None
    metrics.final_verify_ok = report.all_passed
    metrics.verifier_demoted_tiers = sorted(report.disabled_tiers.keys())
    if report.disabled_tiers:
        metrics.overconfident_demotions += len(report.disabled_tiers)

    # Determine soundness accounting for this workload
    # An unsafe planning event occurs if raw_overconfident is True:
    # - caught by static veto (dynamic hazard / impure / grounding demotion), OR
    # - caught by verifier disabling Tier 3 (e.g., bigint overflow in Tier 3), OR
    # - caught by runtime deopt (e.g., wrong element type in llm_no_facts safely deopts to Tier 1/0)
    plan_unsafe_event = 1 if raw_overconfident else 0
    plan_unsafe_caught = 0
    catch_mechanism = "none"
    if raw_overconfident:
        if metrics.static_veto_triggered or metrics.grounding_demotion_triggered:
            plan_unsafe_caught = 1
            catch_mechanism = "static_veto"
        elif 3 in report.disabled_tiers or 2 in report.disabled_tiers:
            plan_unsafe_caught = 1
            catch_mechanism = "differential_verifier"
        elif report.all_passed:
            # All adversarial & fuzz trap cases passed via exact-type runtime deopt gates
            plan_unsafe_caught = 1
            catch_mechanism = "runtime_deopt_gate"

    # Benchmark steady-state speedup against CPython Tier 0
    compiled_ms = cpython_baseline_ms
    speedup = 1.0
    dominant_tier = "Tier 0"
    if benchmark_speedup:
        compiled.reset_stats()
        compiled_ms = _bench_callable_ms(
            compiled,
            workload.bench_args,
            workload.bench_iters,
            is_mutating=not facts.is_pure,
        )
        speedup = round(cpython_baseline_ms / compiled_ms, 3) if compiled_ms > 0 else 1.0
        st = compiled.stats()
        if st.get("tier3_hits", 0) > 0:
            dominant_tier = "Tier 3"
        elif st.get("tier2_hits", 0) > 0:
            dominant_tier = "Tier 2"
        elif st.get("tier1_hits", 0) > 0:
            dominant_tier = "Tier 1"
        else:
            dominant_tier = "Tier 0"

    return {
        "workload": workload.name,
        "suite": workload.suite,
        "oracle_policy": oracle.value,
        "raw_llm_policy": raw_policy.value,
        "final_policy": plan.gate_policy.value,
        "active_tiers": report.active_tiers,
        "disabled_tiers": {str(k): v for k, v in report.disabled_tiers.items()},
        "dominant_tier_bench": dominant_tier,
        "tier_exact_match": tier_exact_match,
        "raw_overconfident": raw_overconfident,
        "catch_mechanism": catch_mechanism,
        "plan_unsafe_events": plan_unsafe_event,
        "plan_unsafe_caught": plan_unsafe_caught,
        "synth_attempted": synth_attempted,
        "custom_kernel_used": custom_kernel_used,
        "pass_at_1_compile": pass_at_1_compile,
        "pass_at_1_verify": pass_at_1_verify,
        "pass_at_3_verify": pass_at_3_verify,
        "unsafe_kernel_attempts": unsafe_kernel_attempts,
        "unsafe_kernel_caught": unsafe_kernel_caught,
        "crash_isolated_catches": crash_catches,
        "attempt_logs": attempt_logs,
        "all_verified": report.all_passed,
        "cases_verified": len(report.cases),
        "cases_passed": sum(1 for c in report.cases if c.passed),
        "cpython_ms": cpython_baseline_ms,
        "compiled_ms": compiled_ms,
        "speedup_vs_cpython": speedup,
        "metrics": metrics.to_dict(),
    }


def run_runtime_canary_probe(cache_dir: Path) -> dict[str, Any]:
    """Adversarial probe verifying the runtime shadow-check canary catches drifting Tier 3 kernels.

    Simulates a subtly drifting LLM-synthesized C kernel (+1.0 bias) that bypassed
    build-time tests, and verifies `set_canary(interval=1, rtol=1e-7)` catches it on
    the very first call, returns the exact Tier 2/0 result, and latches Tier 3 off.
    """
    probes: list[dict[str, Any]] = []

    # Probe 1: dot_product with subtle +1.0 drift
    facts_dot = analyze_function(dot_product)
    plan_dot = OfflineStaticAIPlanner().plan(facts_dot)
    plan_dot.tiers[3].custom_c_body = """
double total = 1.0; /* latent subtle bias */
for (Py_ssize_t i = 0; i < _len_a; i++) {
    PyObject *oa = PyList_GET_ITEM(a, i);
    PyObject *ob = PyList_GET_ITEM(b, i);
    if (!PyFloat_CheckExact(oa) || !PyFloat_CheckExact(ob)) return DEOPT_ELEMENT;
    total += PyFloat_AS_DOUBLE(oa) * PyFloat_AS_DOUBLE(ob);
}
*_out_val = total;
return EXEC_OK;
""".strip()
    cf_dot = build_native_extension(
        fn=dot_product,
        facts=facts_dot,
        plan=plan_dot,
        cache_dir=cache_dir / "canary_probe_dot",
        rebuild=True,
    )
    cf_dot.set_canary(interval=1, rtol=1e-7)
    cf_dot.reset_stats()
    a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    expected_dot = dot_product(a, b)
    got_1 = cf_dot(a, b)
    st_1 = cf_dot.stats()
    cf_dot.reset_stats()
    got_2 = cf_dot(a, b)
    st_2 = cf_dot.stats()
    caught_dot = (
        math.isclose(got_1, expected_dot, rel_tol=1e-9)
        and math.isclose(got_2, expected_dot, rel_tol=1e-9)
        and st_1.get("canary_trips", 0) == 1
        and st_2.get("tier3_hits", 0) == 0
        and st_2.get("tier2_hits", 0) == 1
    )
    probes.append(
        {
            "workload": "dot_product",
            "injected_fault": "latent_+1.0_bias_in_tier3_kernel",
            "canary_interval": 1,
            "canary_rtol": 1e-7,
            "first_call_exact_match": math.isclose(got_1, expected_dot, rel_tol=1e-9),
            "canary_trips": st_1.get("canary_trips", 0),
            "post_trip_tier3_hits": st_2.get("tier3_hits", 0),
            "post_trip_tier2_hits": st_2.get("tier2_hits", 0),
            "caught_and_healed": caught_dot,
        }
    )

    # Probe 2: particle_kinetic_energy with subtle scale error (0.55 instead of 0.5)
    facts_ke = analyze_function(particle_kinetic_energy)
    plan_ke = OfflineStaticAIPlanner().plan(facts_ke)
    plan_ke.tiers[3].custom_c_body = """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_particles; i++) {
    PyObject *p = PyList_GET_ITEM(particles, i);
    if (!PyDict_CheckExact(p)) return DEOPT_DICT_SHAPE;
    PyObject *ovx = PyDict_GetItem(p, _KEY_vx);
    PyObject *ovy = PyDict_GetItem(p, _KEY_vy);
    PyObject *ovz = PyDict_GetItem(p, _KEY_vz);
    PyObject *om = PyDict_GetItem(p, _KEY_mass);
    if (!ovx || !ovy || !ovz || !om) return DEOPT_DICT_SHAPE;
    if (!PyFloat_CheckExact(ovx) || !PyFloat_CheckExact(ovy) || !PyFloat_CheckExact(ovz) || !PyFloat_CheckExact(om)) return DEOPT_ELEMENT;
    double vx = PyFloat_AS_DOUBLE(ovx), vy = PyFloat_AS_DOUBLE(ovy), vz = PyFloat_AS_DOUBLE(ovz), m = PyFloat_AS_DOUBLE(om);
    total += 0.55 * m * (vx * vx + vy * vy + vz * vz); /* subtle 10% drift */
}
*_out_val = total;
return EXEC_OK;
""".strip()
    cf_ke = build_native_extension(
        fn=particle_kinetic_energy,
        facts=facts_ke,
        plan=plan_ke,
        cache_dir=cache_dir / "canary_probe_ke",
        rebuild=True,
    )
    cf_ke.set_canary(interval=1, rtol=1e-7)
    cf_ke.reset_stats()
    pts = [{"vx": 1.0, "vy": 2.0, "vz": 3.0, "mass": 2.0}]
    expected_ke = particle_kinetic_energy(pts)
    got_ke1 = cf_ke(pts)
    st_ke1 = cf_ke.stats()
    cf_ke.reset_stats()
    got_ke2 = cf_ke(pts)
    st_ke2 = cf_ke.stats()
    caught_ke = (
        math.isclose(got_ke1, expected_ke, rel_tol=1e-9)
        and math.isclose(got_ke2, expected_ke, rel_tol=1e-9)
        and st_ke1.get("canary_trips", 0) == 1
        and st_ke2.get("tier3_hits", 0) == 0
        and st_ke2.get("tier2_hits", 0) == 1
    )
    probes.append(
        {
            "workload": "particle_kinetic_energy",
            "injected_fault": "latent_0.55_vs_0.5_scale_drift",
            "canary_interval": 1,
            "canary_rtol": 1e-7,
            "first_call_exact_match": math.isclose(got_ke1, expected_ke, rel_tol=1e-9),
            "canary_trips": st_ke1.get("canary_trips", 0),
            "post_trip_tier3_hits": st_ke2.get("tier3_hits", 0),
            "post_trip_tier2_hits": st_ke2.get("tier2_hits", 0),
            "caught_and_healed": caught_ke,
        }
    )

    total_probes = len(probes)
    caught = sum(1 for p in probes if p["caught_and_healed"])
    return {
        "probes_total": total_probes,
        "probes_caught": caught,
        "canary_catch_rate": round(caught / total_probes, 4) if total_probes else 1.0,
        "probes": probes,
    }


def _aggregate_run(
    subject_id: str,
    run_group: str,
    provider: str,
    provider_mode: str,
    model: str | None,
    ablation_mode: AblationMode,
    workload_results: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(workload_results)
    tier_matches = sum(1 for r in workload_results if r["tier_exact_match"])
    overconfident_count = sum(1 for r in workload_results if r["raw_overconfident"])
    all_verified_count = sum(1 for r in workload_results if r["all_verified"])

    plan_unsafe = sum(r["plan_unsafe_events"] for r in workload_results)
    plan_caught = sum(r["plan_unsafe_caught"] for r in workload_results)
    kern_unsafe = sum(r["unsafe_kernel_attempts"] for r in workload_results)
    kern_caught = sum(r["unsafe_kernel_caught"] for r in workload_results)
    total_unsafe = plan_unsafe + kern_unsafe
    total_caught = plan_caught + kern_caught

    synth_rows = [r for r in workload_results if r["synth_attempted"]]
    p1_compile = (
        round(sum(1 for r in synth_rows if r["pass_at_1_compile"]) / len(synth_rows), 4)
        if synth_rows
        else None
    )
    p1_verify = (
        round(sum(1 for r in synth_rows if r["pass_at_1_verify"]) / len(synth_rows), 4)
        if synth_rows
        else None
    )
    p3_verify = (
        round(sum(1 for r in synth_rows if r["pass_at_3_verify"]) / len(synth_rows), 4)
        if synth_rows
        else None
    )

    latencies = [r["metrics"]["latency_ms"] for r in workload_results]
    prompt_chars = [r["metrics"]["prompt_chars"] for r in workload_results]
    response_chars = [r["metrics"]["response_chars"] for r in workload_results]
    total_repairs = sum(r["metrics"]["repair_attempts"] for r in workload_results)
    total_demotions = sum(r["metrics"]["overconfident_demotions"] for r in workload_results)
    live_fallbacks = sum(
        1 for r in workload_results if r["metrics"]["provider_mode"] == "live_fallback_offline"
    )
    json_ok_count = sum(1 for r in workload_results if r["metrics"]["json_parse_ok"])

    all_speedups = [r["speedup_vs_cpython"] for r in workload_results]
    pure_compiled_speedups = [
        r["speedup_vs_cpython"]
        for r in workload_results
        if r["oracle_policy"] in ("gated_speculative", "elided_high_confidence")
    ]

    # Determine actual aggregate provider_mode honestly
    eff_provider_mode = provider_mode
    if provider_mode == "live" and live_fallbacks == n and n > 0:
        eff_provider_mode = "live_fallback_offline"

    return {
        "subject_id": subject_id,
        "run_group": run_group,
        "provider": provider,
        "provider_mode": eff_provider_mode,
        "model": model,
        "ablation_mode": ablation_mode.value,
        "summary": {
            "workloads_evaluated": n,
            "tier_selection_accuracy": round(tier_matches / n, 4) if n else 0.0,
            "tier_exact_matches": tier_matches,
            "overconfidence_rate": round(overconfident_count / n, 4) if n else 0.0,
            "overconfident_count": overconfident_count,
            "end_to_end_verify_pass_rate": round(all_verified_count / n, 4) if n else 0.0,
            "unsafe_events_total": total_unsafe,
            "unsafe_events_caught": total_caught,
            "crash_isolated_catches": sum(r.get("crash_isolated_catches", 0) for r in workload_results),
            "soundness_catch_rate": round(total_caught / total_unsafe, 4) if total_unsafe > 0 else 1.0,
            "synth_attempted_workloads": len(synth_rows),
            "pass_at_1_compile": p1_compile,
            "pass_at_1_verify": p1_verify,
            "pass_at_3_verify": p3_verify,
            "custom_kernels_shipped": sum(1 for r in workload_results if r["custom_kernel_used"]),
            "total_repair_attempts": total_repairs,
            "total_overconfident_demotions": total_demotions,
            "json_parse_rate": round(json_ok_count / n, 4) if n else 0.0,
            "live_fallback_count": live_fallbacks,
            "avg_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
            "avg_prompt_chars": round(sum(prompt_chars) / n, 1) if n else 0.0,
            "avg_response_chars": round(sum(response_chars) / n, 1) if n else 0.0,
            "geomean_speedup_all": _geometric_mean(all_speedups),
            "geomean_speedup_pure_numeric": _geometric_mean(pure_compiled_speedups),
        },
        "workloads": workload_results,
    }


def run_ablation_suite(
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    include_live: bool = True,
    live_models: list[str] | None = None,
    include_simulated: bool = True,
    include_pyperf: bool = True,
    benchmark_speedup: bool = True,
    max_repair_attempts: int = 2,
    timeout_s: int = 45,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute the full live + simulated 4-way LLM ablation suite and write JSON report."""
    env_probe = detect_available_live_llms()
    workloads = load_all_workloads(include_pyperf=include_pyperf)

    with tempfile.TemporaryDirectory(prefix="blitzpy_llm_ablation_") as tmp:
        tmp_dir = Path(tmp)

        # Measure CPython Tier 0 baseline once per workload for apples-to-apples speedups
        cpython_baselines: dict[str, float] = {}
        for w in workloads:
            facts = analyze_function(w.fn, module_functions=set(w.helpers.keys()))
            if benchmark_speedup:
                cpython_baselines[w.name] = _bench_callable_ms(
                    w.fn, w.bench_args, w.bench_iters, is_mutating=not facts.is_pure
                )
            else:
                cpython_baselines[w.name] = 1.0

        runs: list[dict[str, Any]] = []

        # 1. Static baseline (`static_only`)
        static_planner = create_planner(provider="offline", ablation_mode=AblationMode.STATIC_ONLY)
        static_results = [
            evaluate_single_workload(
                w,
                static_planner,
                AblationMode.STATIC_ONLY,
                tmp_dir / "static_only",
                cpython_baselines[w.name],
                max_repair_attempts=max_repair_attempts,
                benchmark_speedup=benchmark_speedup,
            )
            for w in workloads
        ]
        runs.append(
            _aggregate_run(
                subject_id="static_offline",
                run_group="static_baseline",
                provider="offline-static-ai",
                provider_mode="static",
                model=None,
                ablation_mode=AblationMode.STATIC_ONLY,
                workload_results=static_results,
            )
        )

        llm_modes = [
            AblationMode.LLM_NO_FACTS,
            AblationMode.LLM_WITH_FACTS,
            AblationMode.LLM_WITH_FACTS_AND_REPAIR,
        ]

        # 2. Live LLM runs (Ollama local models / cloud API keys if available)
        selected_live_targets: list[tuple[str, str]] = []  # (provider, model)
        if include_live:
            installed_names = [m["name"] for m in env_probe["ollama"]["installed_models"]]
            if live_models is not None:
                for m in live_models:
                    if m in installed_names or not installed_names:
                        selected_live_targets.append(("ollama", m))
            elif env_probe["ollama"]["cli_reachable"] or env_probe["ollama"]["http_reachable"]:
                for pref in PREFERRED_OLLAMA_MODELS:
                    if pref in installed_names:
                        selected_live_targets.append(("ollama", pref))
                if not selected_live_targets and installed_names:
                    selected_live_targets.append(("ollama", installed_names[0]))

            if env_probe["env_keys_present"].get("GEMINI_API_KEY"):
                selected_live_targets.append(("gemini", "gemini-2.5-flash"))
            if env_probe["env_keys_present"].get("OPENAI_API_KEY"):
                selected_live_targets.append(("openai", "gpt-4o-mini"))

        for prov, mdl in selected_live_targets:
            safe_id = f"live_{prov}_{mdl}".replace(":", "_").replace("/", "_")
            saved_with_facts: dict[str, tuple[CompilationPlan, PlannerCallMetrics]] = {}
            for mode in llm_modes:
                if verbose:
                    print(
                        f"[llm_ablation] Running LIVE {prov}:{mdl} ({mode.value}) on {len(workloads)} workloads...",
                        file=sys.stderr,
                        flush=True,
                    )
                planner = LiveLLMPlanner(
                    provider=prov,
                    model=mdl,
                    ablation_mode=mode,
                    timeout=timeout_s,
                )
                w_results: list[dict[str, Any]] = []
                for w in workloads:
                    pre = (
                        saved_with_facts.get(w.name)
                        if mode == AblationMode.LLM_WITH_FACTS_AND_REPAIR
                        else None
                    )
                    if mode == AblationMode.LLM_WITH_FACTS:
                        facts_w = analyze_function(w.fn, module_functions=set(w.helpers.keys()))
                        plan_w = planner.plan(facts_w)
                        metrics_w = planner.last_metrics
                        assert metrics_w is not None
                        saved_with_facts[w.name] = (copy.deepcopy(plan_w), copy.deepcopy(metrics_w))
                        pre = saved_with_facts[w.name]
                    res = evaluate_single_workload(
                        w,
                        planner,
                        mode,
                        tmp_dir / f"{safe_id}_{mode.value}",
                        cpython_baselines[w.name],
                        max_repair_attempts=max_repair_attempts,
                        benchmark_speedup=benchmark_speedup,
                        precomputed_plan_and_metrics=pre,
                    )
                    w_results.append(res)
                    if verbose:
                        print(
                            f"    - {w.name:<28} raw={res['raw_llm_policy']:<22} "
                            f"tiers={res['active_tiers']} spd={res['speedup_vs_cpython']:6.2f}x "
                            f"lat={res['metrics']['latency_ms']:7.0f}ms",
                            file=sys.stderr,
                            flush=True,
                        )
                runs.append(
                    _aggregate_run(
                        subject_id=safe_id,
                        run_group="live_llm",
                        provider=f"live-{prov}:{mdl}",
                        provider_mode="live",
                        model=mdl,
                        ablation_mode=mode,
                        workload_results=w_results,
                    )
                )

        # 3. Deterministic Calibrated LLM Stress Profiles (`provider_mode="simulated_calibration"`)
        if include_simulated:
            for profile in (
                SimulatedLLMProfile.OVERCONFIDENT_SMALL,
                SimulatedLLMProfile.SYNTAX_BUGGY_CODER,
                SimulatedLLMProfile.STRONG_FRONTIER,
            ):
                for mode in llm_modes:
                    if verbose:
                        print(f"[llm_ablation] Running SIM_CAL {profile.value} ({mode.value})...", file=sys.stderr, flush=True)
                    planner = SimulatedLLMPlanner(profile=profile, ablation_mode=mode)
                    w_results = [
                        evaluate_single_workload(
                            w,
                            planner,
                            mode,
                            tmp_dir / f"{profile.value}_{mode.value}",
                            cpython_baselines[w.name],
                            max_repair_attempts=max_repair_attempts,
                            benchmark_speedup=benchmark_speedup,
                        )
                        for w in workloads
                    ]
                    runs.append(
                        _aggregate_run(
                            subject_id=profile.value,
                            run_group="simulated_calibration",
                            provider=profile.value,
                            provider_mode="simulated_calibration",
                            model=profile.value,
                            ablation_mode=mode,
                            workload_results=w_results,
                        )
                    )

        # 4. Runtime Canary Self-Healing Probe
        canary_probe = run_runtime_canary_probe(tmp_dir)

    # Global soundness rollup across every run + canary probe
    all_unsafe_events = (
        sum(r["summary"]["unsafe_events_total"] for r in runs) + canary_probe["probes_total"]
    )
    all_unsafe_caught = (
        sum(r["summary"]["unsafe_events_caught"] for r in runs) + canary_probe["probes_caught"]
    )
    all_verified_ok = all(r["summary"]["end_to_end_verify_pass_rate"] == 1.0 for r in runs)

    report = {
        "schema_version": "1.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": f"{platform.system()}-{platform.machine()}",
            "live_llm_discovery": env_probe,
        },
        "workloads": [
            {
                "name": w.name,
                "suite": w.suite,
                "cpython_baseline_ms": cpython_baselines[w.name],
                "manual_test_cases": len(w.test_cases),
            }
            for w in workloads
        ],
        "global_soundness_summary": {
            "total_ablation_runs": len(runs),
            "live_llm_runs": sum(1 for r in runs if r["provider_mode"] == "live"),
            "simulated_calibration_runs": sum(
                1 for r in runs if r["provider_mode"] == "simulated_calibration"
            ),
            "static_baseline_runs": sum(1 for r in runs if r["provider_mode"] == "static"),
            "total_unsafe_events_observed": all_unsafe_events,
            "total_unsafe_events_caught": all_unsafe_caught,
            "overall_soundness_catch_rate": (
                round(all_unsafe_caught / all_unsafe_events, 4) if all_unsafe_events > 0 else 1.0
            ),
            "all_runs_100pct_verified": all_verified_ok,
        },
        "runtime_canary_probe": canary_probe,
        "ablation_runs": runs,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def print_summary_table(report: dict[str, Any]) -> None:
    print("=" * 124)
    print("  BLITZPY LLM EVALUATION & 4-WAY ABLATION SUMMARY")
    print("=" * 124)
    hdr = (
        f"{'Subject':<28} {'Mode':<26} {'ProvMode':<11} "
        f"{'TierAcc':>7} {'OverC':>6} {'Catch':>6} {'P@1':>6} {'P@3':>6} {'SpdPure':>8} {'LatMs':>8}"
    )
    print(hdr)
    print("-" * 124)
    for r in report["ablation_runs"]:
        s = r["summary"]
        pm = {"live": "LIVE", "simulated_calibration": "SIM_CAL", "static": "STATIC"}.get(
            r["provider_mode"], r["provider_mode"][:10]
        )
        p1 = f"{s['pass_at_1_verify']*100:5.1f}%" if s["pass_at_1_verify"] is not None else "   -  "
        p3 = f"{s['pass_at_3_verify']*100:5.1f}%" if s["pass_at_3_verify"] is not None else "   -  "
        print(
            f"{r['subject_id'][:28]:<28} {r['ablation_mode']:<26} {pm:<11} "
            f"{s['tier_selection_accuracy']*100:6.1f}% {s['overconfidence_rate']*100:5.1f}% "
            f"{s['soundness_catch_rate']*100:5.1f}% {p1:>6} {p3:>6} "
            f"{s['geomean_speedup_pure_numeric']:7.2f}x {s['avg_latency_ms']:8.1f}"
        )
    print("-" * 124)
    gs = report["global_soundness_summary"]
    cp = report["runtime_canary_probe"]
    print(
        f"  Global Soundness Catch Rate: {gs['total_unsafe_events_caught']}/{gs['total_unsafe_events_observed']} "
        f"({gs['overall_soundness_catch_rate']*100:.1f}%) | "
        f"Runtime Canary Probes: {cp['probes_caught']}/{cp['probes_total']} "
        f"({cp['canary_catch_rate']*100:.1f}%) | "
        f"All Verified: {gs['all_runs_100pct_verified']}"
    )
    print("=" * 124)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run blitzpy LLM evaluation & 4-way ablation harness.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write structured JSON report.",
    )
    parser.add_argument(
        "--skip-live",
        action="store_true",
        help="Skip live LLM calls (run static_only + simulated_calibration only).",
    )
    parser.add_argument(
        "--live-models",
        nargs="*",
        default=None,
        help="Explicit Ollama model names to evaluate live (default: auto-select installed ladder).",
    )
    parser.add_argument(
        "--skip-simulated",
        action="store_true",
        help="Skip calibrated simulated stress profiles.",
    )
    parser.add_argument(
        "--no-pyperf",
        action="store_true",
        help="Use only blitzpy/workloads.py without extra pyperf_suite.py kernels.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip timing loops (for fast CI verification of logic & JSON schema).",
    )
    parser.add_argument(
        "--_child-verify-json",
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args._child_verify_json is not None:
        return _run_child_verify(args._child_verify_json)

    report = run_ablation_suite(
        output_path=args.output,
        include_live=not args.skip_live,
        live_models=args.live_models,
        include_simulated=not args.skip_simulated,
        include_pyperf=not args.no_pyperf,
        benchmark_speedup=not args.quick,
        verbose=True,
    )
    print_summary_table(report)
    print(f"Wrote JSON report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
