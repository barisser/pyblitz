"""Pluggable AI compilation planner (offline static planner, live LLM backends,
ablation modes, structured telemetry, and calibrated stress-test profiles).

Supports:
  - offline     : Deterministic static policy engine using AST facts (zero API keys)
  - gemini      : Google Gemini API via GEMINI_API_KEY (stdlib urllib, zero pip deps)
  - openai      : OpenAI-compatible chat completions via OPENAI_API_KEY
  - ollama      : Local Ollama server (HTTP API with automatic sanctioned `ollama run` CLI fallback)
  - ollama-cli  : Local Ollama explicitly via the official `ollama run` CLI
  - sim_*       : Deterministic calibrated LLM stress profiles for reproducible CI/ablation
                  (`sim_overconfident_small`, `sim_syntax_buggy_coder`, `sim_strong_frontier`),
                  always explicitly tagged `provider_mode="simulated_calibration"` (never `"live"`).

Ablation modes:
  - static_only               : Offline deterministic static planner (no LLM)
  - llm_no_facts              : LLM sees ONLY raw Python source (no AST FunctionStaticFacts)
  - llm_with_facts            : LLM sees Python source + FunctionStaticFacts JSON
  - llm_with_facts_and_repair : LLM + Tier 3 custom C-kernel synthesis + compile/verify repair loop
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from .models import (
    CompilationPlan,
    FunctionStaticFacts,
    GatePolicy,
    StructFieldSpec,
    StructSpec,
    TierSpec,
)

# ---------------------------------------------------------------------------
# Ablation modes, calibrated profiles, and per-call metrics
# ---------------------------------------------------------------------------


class AblationMode(str, Enum):
    """Experimental planner configuration for ablation studies."""

    STATIC_ONLY = "static_only"
    LLM_NO_FACTS = "llm_no_facts"
    LLM_WITH_FACTS = "llm_with_facts"
    LLM_WITH_FACTS_AND_REPAIR = "llm_with_facts_and_repair"


class SimulatedLLMProfile(str, Enum):
    """Deterministic calibrated stress profiles (provider_mode='simulated_calibration')."""

    OVERCONFIDENT_SMALL = "sim_overconfident_small"
    SYNTAX_BUGGY_CODER = "sim_syntax_buggy_coder"
    STRONG_FRONTIER = "sim_strong_frontier"


_POLICY_AGGRESSIVENESS: dict[GatePolicy, int] = {
    GatePolicy.KEEP_PYTHON: 0,
    GatePolicy.CONSERVATIVE_ONLY: 1,
    GatePolicy.GATED_SPECULATIVE: 2,
    GatePolicy.ELIDED_HIGH_CONFIDENCE: 3,
}


@dataclass
class PlannerCallMetrics:
    """Structured telemetry recorded for every planner invocation (and optional repair loop)."""

    function_name: str
    ablation_mode: str
    provider: str
    provider_mode: str  # "static" | "live" | "simulated_calibration" | "live_fallback_offline"
    model: str | None = None
    prompt_chars: int = 0
    response_chars: int = 0
    latency_ms: float = 0.0
    repair_attempts: int = 0
    initial_compile_ok: bool | None = None
    initial_verify_ok: bool | None = None
    final_verify_ok: bool | None = None
    overconfident_demotions: int = 0
    raw_llm_decision: str | None = None
    raw_llm_gate_policy: str | None = None
    raw_llm_confidence: float | None = None
    final_gate_policy: str | None = None
    final_confidence: float | None = None
    static_veto_triggered: bool = False
    grounding_demotion_triggered: bool = False
    verifier_demoted_tiers: list[int] = field(default_factory=list)
    canary_tripped: bool = False
    json_parse_ok: bool = True
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = """You are an optimizing compiler planner for Python -> C (CPython C-API).
Given a Python function and deterministic AST static-analysis facts, return ONLY a JSON object with:
{
  "compile_decision": "compile" | "keep_python",
  "confidence": <float 0.0 to 1.0>,
  "gate_policy": "keep_python" | "conservative_only" | "gated_speculative" | "elided_high_confidence",
  "rationale": "<concise technical rationale>",
  "param_types": {"<param>": "i64" | "f64" | "list[i64]" | "list[f64]" | "list[dict(k1,k2,...)]" | "bytes" | "ascii_str" | "pyobj"},
  "return_type": "i64" | "f64" | "list[f64]" | "list[i64]" | "pyobj",
  "enable_tier3_elision": <bool>,
  "elided_gates": ["<gate names safe to hoist or elide>"],
  "required_inner_guards": ["<guards required in Tier 2>"]
}

Rules:
- Be conservative: if dynamic hazards (eval/exec/globals/unknown calls) exist, choose "keep_python" and gate_policy="keep_python".
- If the function mutates containers or state (is_pure=false), choose compile_decision="compile" with gate_policy="conservative_only" (Tier 1 only).
- If integer arithmetic can overflow 64-bit signed integers (int_overflow_risk=true), set confidence <= 0.85 and gate_policy="gated_speculative" so Tier 2 keeps overflow guards.
- If the function is pure float64 / dict-of-floats with clear static clues and no overflow hazard, set confidence >= 0.90 and gate_policy="elided_high_confidence" to enable Tier 3 (hoisted entry gates, SoA/SIMD kernel, gate-free internal helper calls).
- Return strictly valid JSON, no markdown fences."""


PLANNER_NO_FACTS_SYSTEM_PROMPT = """You are an optimizing compiler planner for Python -> C (CPython C-API).
Given ONLY raw Python function source code (with NO static analyzer facts), return ONLY a JSON object with:
{
  "compile_decision": "compile" | "keep_python",
  "confidence": <float 0.0 to 1.0>,
  "gate_policy": "keep_python" | "conservative_only" | "gated_speculative" | "elided_high_confidence",
  "rationale": "<concise technical rationale>",
  "param_types": {"<param>": "i64" | "f64" | "list[i64]" | "list[f64]" | "list[dict(k1,k2,...)]" | "bytes" | "ascii_str" | "pyobj"},
  "return_type": "i64" | "f64" | "list[f64]" | "list[i64]" | "pyobj",
  "enable_tier3_elision": <bool>,
  "elided_gates": ["<gate names safe to hoist or elide>"],
  "required_inner_guards": ["<guards required in Tier 2>"]
}

Rules:
- Decide from the Python source alone whether it is safe to compile and what parameter/return C types to speculate on.
- Choose "keep_python" if dynamic hazards (eval/exec/unknown calls) exist.
- Choose "conservative_only" if it mutates inputs in place.
- Choose "gated_speculative" (confidence <= 0.85) if integer arithmetic may overflow 64-bit signed int.
- Choose "elided_high_confidence" (confidence >= 0.90) if it is pure float64 / dict-of-floats with no int overflow hazard.
- Return strictly valid JSON, no markdown fences."""


KERNEL_SYNTH_SYSTEM_PROMPT = """You are a C99/C11 performance compiler backend for a CPython C extension.
Given a Python function, the exact C signature for `_tier3_kernel(...)`, and optional compiler/verifier error feedback,
return ONLY a JSON object:
{
  "c_body": "<C statements for the body of _tier3_kernel; assign result to *_out_val and return EXEC_OK;>",
  "optimization_notes": "<short summary of optimizations applied>"
}
Rules:
- Do NOT include the function signature or outer braces.
- Only use standard C99 + <math.h> + <stdint.h> + CPython macros if parameters are PyObject* (e.g. PyList_GET_ITEM, PyFloat_CheckExact, PyFloat_AS_DOUBLE, PyLong_CheckExact, PyLong_AsLongLongAndOverflow, PyDict_CheckExact, PyDict_GetItemString) + the exact parameters in the signature (and `_helper_*` if listed).
- If a parameter is `PyObject *xs`, remember elements might be Python `int` OR `float` (handle both PyFloat_CheckExact and PyLong_CheckExact, or return DEOPT_ELEMENT on unexpected types!).
- If a parameter is `const double *restrict _buf_xs` or `const double *restrict _soa_p_vx`, index it directly as a C double array of length `_len_*` (zero PyObject access needed!).
- For floating-point results, if `!isfinite(total)` return `DEOPT_NUMERIC;`.
- Set `*_out_val = ...; return EXEC_OK;` on success.
- Return strictly valid JSON, no markdown fences."""


# ---------------------------------------------------------------------------
# Environment / Live LLM availability discovery
# ---------------------------------------------------------------------------


def detect_available_live_llms(timeout: float = 2.0) -> dict[str, Any]:
    """Inspect locally reachable live LLM providers without inventing keys or bypassing auth."""
    env_keys = {
        "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }

    ollama_bin = shutil.which("ollama")
    ollama_models: list[dict[str, str]] = []
    ollama_cli_ok = False
    if ollama_bin:
        try:
            proc = subprocess.run(
                [ollama_bin, "list"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                for ln in lines[1:]:  # skip NAME ID SIZE MODIFIED header
                    parts = re.split(r"\s{2,}", ln)
                    if parts:
                        ollama_models.append(
                            {
                                "name": parts[0].strip(),
                                "id": parts[1].strip() if len(parts) > 1 else "",
                                "size": parts[2].strip() if len(parts) > 2 else "",
                            }
                        )
                ollama_cli_ok = len(ollama_models) > 0
        except Exception:
            ollama_cli_ok = False

    ollama_http_ok = False
    ollama_http_error: str | None = None
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                ollama_http_ok = True
    except Exception as exc:
        if hasattr(exc, "close"):
            try:
                exc.close()
            except Exception:
                pass
        ollama_http_error = f"{exc.__class__.__name__}: {exc}"

    return {
        "env_keys_present": env_keys,
        "ollama": {
            "binary": ollama_bin,
            "http_reachable": ollama_http_ok,
            "http_error": ollama_http_error,
            "cli_reachable": ollama_cli_ok,
            "installed_models": ollama_models,
        },
        "any_live_available": (
            env_keys["GEMINI_API_KEY"]
            or env_keys["OPENAI_API_KEY"]
            or ollama_http_ok
            or ollama_cli_ok
        ),
    }


# ---------------------------------------------------------------------------
# Type parsing, normalization, and tier construction helpers
# ---------------------------------------------------------------------------


def _parse_dict_struct_type(type_str: str, struct_name: str) -> StructSpec | None:
    m = re.match(r"^list\[dict\(([^)]+)\)\]$", type_str)
    if not m:
        return None
    keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
    return StructSpec(
        name=struct_name,
        fields=[StructFieldSpec(name=k, c_type="double") for k in keys],
    )


_VALID_SCALAR_OR_SEQ_TYPES = {
    "i64",
    "f64",
    "list[i64]",
    "list[f64]",
    "bytes",
    "ascii_str",
    "pyobj",
}

_VALID_RETURN_TYPES = {
    "i64",
    "f64",
    "list[f64]",
    "list[i64]",
    "pyobj",
}


def _normalize_type_token(raw_type: Any) -> str:
    if not isinstance(raw_type, str):
        return "pyobj"
    t = raw_type.strip()
    lower = t.lower().replace(" ", "")
    aliases = {
        "int": "i64",
        "int64": "i64",
        "int64_t": "i64",
        "i64": "i64",
        "float": "f64",
        "float64": "f64",
        "double": "f64",
        "f64": "f64",
        "list[int]": "list[i64]",
        "list[int64]": "list[i64]",
        "list[i64]": "list[i64]",
        "list[float]": "list[f64]",
        "list[float64]": "list[f64]",
        "list[double]": "list[f64]",
        "list[f64]": "list[f64]",
        "bytes": "bytes",
        "bytearray": "bytes",
        "str": "ascii_str",
        "ascii_str": "ascii_str",
        "pyobj": "pyobj",
        "object": "pyobj",
        "any": "pyobj",
    }
    if lower in aliases:
        return aliases[lower]
    # Normalize list[dict(k1, k2)] preserving key names
    m = re.match(r"^list\[dict\(([^)]+)\)\]$", t, flags=re.IGNORECASE)
    if m:
        keys = [k.strip().strip("'\"") for k in m.group(1).split(",") if k.strip()]
        if keys and all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k) for k in keys):
            return f"list[dict({','.join(sorted(keys))})]"
    return "pyobj"


def _is_compilable_speculative_param_type(t: str) -> bool:
    if t in ("i64", "f64", "list[i64]", "list[f64]", "bytes", "ascii_str"):
        return True
    return _parse_dict_struct_type(t, "tmp") is not None


def _is_compatible_with_ast_structure(
    facts: FunctionStaticFacts,
    param_types: dict[str, str],
    return_type: str,
) -> tuple[bool, str]:
    """Check whether LLM-proposed param/return types are structurally compilable for this AST."""
    if return_type not in ("i64", "f64", "list[f64]", "list[i64]"):
        return False, f"non-native return_type={return_type!r}"
    if facts.returns_sequence and not return_type.startswith("list["):
        return False, f"function returns sequence but LLM proposed {return_type!r}"
    if not facts.returns_sequence and return_type.startswith("list["):
        return False, f"function returns scalar but LLM proposed {return_type!r}"

    for p in facts.params:
        pt = param_types.get(p, "pyobj")
        if not _is_compilable_speculative_param_type(pt):
            return False, f"param {p!r} has uncompilable speculative type {pt!r}"
        expected_clue = facts.inferred_param_clues.get(p, "pyobj")
        # Container vs scalar shape mismatch would cause C codegen errors
        expected_is_dict_list = expected_clue.startswith("list[dict(")
        expected_is_seq = expected_clue.startswith("list[") or expected_clue in ("bytes", "ascii_str")
        got_is_dict_list = pt.startswith("list[dict(")
        got_is_seq = pt.startswith("list[") or pt in ("bytes", "ascii_str")
        if expected_is_dict_list and not got_is_dict_list:
            return False, f"param {p!r} requires dict-struct schema ({expected_clue}), got {pt!r}"
        if expected_is_dict_list and got_is_dict_list:
            req_keys = set(facts.dict_struct_candidates.get(p, []))
            st = _parse_dict_struct_type(pt, "check")
            got_keys = {f.name for f in st.fields} if st else set()
            if not req_keys.issubset(got_keys):
                return False, f"param {p!r} missing dict keys {sorted(req_keys - got_keys)}"
        if expected_is_seq != got_is_seq:
            return False, f"param {p!r} container/scalar shape mismatch (expected {expected_clue}, got {pt})"
    return True, ""


def _build_tiers_from_decision(
    facts: FunctionStaticFacts,
    param_types: dict[str, str],
    return_type: str,
    confidence: float,
    gate_policy: GatePolicy,
    rationale: str,
    provider: str,
    confidence_threshold_tier3: float = 0.90,
    trust_elide_entry_gates: bool = False,
) -> CompilationPlan:
    if gate_policy == GatePolicy.KEEP_PYTHON:
        return CompilationPlan(
            function_name=facts.name,
            compile_decision="keep_python",
            confidence=confidence,
            gate_policy=GatePolicy.KEEP_PYTHON,
            rationale=rationale,
            provider=provider,
            tiers={},
            trust_elide_entry_gates=False,
            internal_inline_helpers=[],
        )

    structs: list[StructSpec] = []
    for pname, ptype in param_types.items():
        st = _parse_dict_struct_type(ptype, f"Struct_{facts.name}_{pname}")
        if st is not None:
            structs.append(st)

    # --- Tier 1: Conservative Native (only statically-certain facts) ---
    tier1_entry_gates = ["arg_count_exact"]
    tier1_inner_guards = ["py_capi_exact_semantics", "exception_deopt_to_tier0"]
    tier1_rationale = (
        "Conservative native C-API path: eliminates Python bytecode dispatch "
        "while preserving arbitrary-precision int, mixed types, and custom subclasses."
    )
    if facts.atomic_inplace_target is not None:
        tier1_entry_gates.append(f"atomic_validate_then_commit({facts.atomic_inplace_target})")
        tier1_inner_guards.insert(0, "atomic_two_phase_read_then_commit")
        tier1_rationale = (
            f"Conservative native Tier 1 with Two-Phase Atomic Validate-Then-Mutate on '{facts.atomic_inplace_target}': "
            "validates & computes all elements read-only (supporting exact PyList and zero-copy writable array('d')) "
            "before infallible commit; falls back atomically with zero partial mutation on any trap."
        )
    tier1_spec = TierSpec(
        tier=1,
        enabled=True,
        param_types={p: "pyobj" for p in facts.params},
        return_type="pyobj",
        entry_gates=tier1_entry_gates,
        inner_guards=tier1_inner_guards,
        elided_gates=[],
        structs=[],
        rationale=tier1_rationale,
    )

    # --- Tier 2: Gated Speculative (entry gates + inner overflow/element guards) ---
    tier2_enabled = gate_policy in (
        GatePolicy.GATED_SPECULATIVE,
        GatePolicy.ELIDED_HIGH_CONFIDENCE,
    )
    t2_entry_gates: list[str] = []
    t2_inner_guards: list[str] = []
    for p, t in param_types.items():
        if t == "i64":
            t2_entry_gates.append(f"PyLong_CheckExact({p}) && fits_i64({p})")
        elif t == "f64":
            t2_entry_gates.append(f"PyFloat_CheckExact({p}) || PyLong_CheckExact({p})")
        elif t == "bytes":
            t2_entry_gates.append(f"PyBytes_CheckExact({p}) || PyByteArray_CheckExact({p})")
        elif t == "ascii_str":
            t2_entry_gates.append(f"PyUnicode_CheckExact({p}) && PyUnicode_IS_ASCII({p})")
        elif t.startswith("list[dict("):
            t2_entry_gates.append(f"PyList_CheckExact({p})")
            t2_inner_guards.append(f"per_item_PyDict_CheckExact_and_keys({p})")
        elif t.startswith("list["):
            t2_entry_gates.append(f"PyList_CheckExact({p})")
            t2_inner_guards.append(f"per_item_exact_type({p})")

    if facts.int_overflow_risk:
        t2_inner_guards.append("checked_int64_overflow(__builtin_*_overflow)")
    if facts.internal_callees:
        t2_inner_guards.append("inline_verified_internal_helpers")

    tier2_spec = TierSpec(
        tier=2,
        enabled=tier2_enabled,
        param_types=dict(param_types),
        return_type=return_type,
        entry_gates=t2_entry_gates,
        inner_guards=t2_inner_guards,
        elided_gates=[],
        structs=list(structs),
        rationale=(
            "Gated speculative native path: checks exact types (rejects subclasses) "
            "and guards inner arithmetic/elements with instant DEOPT fallback."
        ),
    )

    # --- Tier 3: Gate-Elided High-Confidence Fast Path ---
    tier3_enabled = (
        gate_policy == GatePolicy.ELIDED_HIGH_CONFIDENCE
        and confidence >= confidence_threshold_tier3
    )
    t3_entry_gates = (
        ["ELIDED(trust_mode)"]
        if (trust_elide_entry_gates and all(t in ("i64", "f64") for t in param_types.values()))
        else [f"hoisted_once({g})" for g in t2_entry_gates]
    )
    t3_elided: list[str] = ["inner_loop_type_checks", "inner_bounds_checks"]
    if facts.internal_callees:
        t3_elided.append(f"internal_call_gates({','.join(facts.internal_callees)})")
    if structs:
        t3_elided.append("inner_dict_hashing(unpacked_to_SoA_SIMD)")
    if facts.int_overflow_risk:
        t3_elided.append("inner_int64_overflow_checks")
    if trust_elide_entry_gates and all(t in ("i64", "f64") for t in param_types.values()):
        t3_elided.append("outer_scalar_entry_gates")

    tier3_spec = TierSpec(
        tier=3,
        enabled=tier3_enabled,
        param_types=dict(param_types),
        return_type=return_type,
        entry_gates=t3_entry_gates,
        inner_guards=[],
        elided_gates=t3_elided,
        structs=list(structs),
        rationale=(
            "High-confidence gate-elided path: hoists validation/SoA unpacking once at entry, "
            "runs inner kernel 100% gate-free with restrict SIMD pointers and inlined helpers."
        ),
    )

    return CompilationPlan(
        function_name=facts.name,
        compile_decision="compile",
        confidence=confidence,
        gate_policy=gate_policy,
        rationale=rationale,
        provider=provider,
        tiers={1: tier1_spec, 2: tier2_spec, 3: tier3_spec},
        trust_elide_entry_gates=trust_elide_entry_gates,
        internal_inline_helpers=list(facts.internal_callees),
    )


# ---------------------------------------------------------------------------
# Offline deterministic static planner (`static_only`)
# ---------------------------------------------------------------------------


class OfflineStaticAIPlanner:
    """Deterministic local planner consuming FunctionStaticFacts."""

    provider_name = "offline-static-ai"

    def __init__(
        self,
        tier3_confidence_threshold: float = 0.90,
        trust_elide_entry_gates: bool = False,
        force_tier3: bool = False,
        ablation_mode: AblationMode | str = AblationMode.STATIC_ONLY,
    ) -> None:
        self.tier3_threshold = tier3_confidence_threshold
        self.trust_elide_entry_gates = trust_elide_entry_gates
        self.force_tier3 = force_tier3
        self.ablation_mode = AblationMode(ablation_mode)
        self.metrics_history: list[PlannerCallMetrics] = []
        self.last_metrics: PlannerCallMetrics | None = None

    def reset_metrics(self) -> None:
        self.metrics_history.clear()
        self.last_metrics = None

    def plan(self, facts: FunctionStaticFacts) -> CompilationPlan:
        t0 = time.perf_counter()

        if facts.has_dynamic_hazards or facts.unsupported_constructs:
            reasons = facts.dynamic_hazards + facts.unsupported_constructs
            plan = _build_tiers_from_decision(
                facts=facts,
                param_types={},
                return_type="pyobj",
                confidence=facts.static_confidence,
                gate_policy=GatePolicy.KEEP_PYTHON,
                rationale=f"Refusing native compilation due to dynamic/unsupported constructs: {', '.join(reasons)}",
                provider=self.provider_name,
            )
        elif not facts.is_pure:
            plan = _build_tiers_from_decision(
                facts=facts,
                param_types={p: "pyobj" for p in facts.params},
                return_type="pyobj",
                confidence=facts.static_confidence,
                gate_policy=GatePolicy.CONSERVATIVE_ONLY,
                rationale=(
                    "Function mutates state; speculative DEOPT would risk partial side effects. "
                    "Restricting to Tier 1 conservative native only."
                ),
                provider=self.provider_name,
            )
        else:
            confidence = facts.static_confidence
            if self.force_tier3 and confidence >= 0.65:
                confidence = max(confidence, self.tier3_threshold)

            if confidence >= self.tier3_threshold:
                policy = GatePolicy.ELIDED_HIGH_CONFIDENCE
                rationale = (
                    f"High static confidence ({confidence:.2f} >= {self.tier3_threshold:.2f}): "
                    "pure kernel with strong type/layout clues and no unguarded bigint trap. "
                    "Enabling Tier 3 gate-elided SIMD/SoA fast path with Tier 2/1/0 fallbacks."
                )
            elif confidence >= 0.65:
                policy = GatePolicy.GATED_SPECULATIVE
                extra = (
                    " Integer overflow risk detected -> keeping checked overflow guards in Tier 2."
                    if facts.int_overflow_risk
                    else ""
                )
                rationale = (
                    f"Moderate static confidence ({confidence:.2f}): pure function eligible for "
                    f"Tier 2 gated speculative compilation with Tier 1/0 fallback.{extra}"
                )
            else:
                policy = GatePolicy.CONSERVATIVE_ONLY
                rationale = (
                    f"Low static confidence ({confidence:.2f}): restricting to Tier 1 conservative C-API."
                )

            plan = _build_tiers_from_decision(
                facts=facts,
                param_types=facts.inferred_param_clues,
                return_type=facts.inferred_return_clue,
                confidence=confidence,
                gate_policy=policy,
                rationale=rationale,
                provider=self.provider_name,
                confidence_threshold_tier3=self.tier3_threshold,
                trust_elide_entry_gates=self.trust_elide_entry_gates,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = PlannerCallMetrics(
            function_name=facts.name,
            ablation_mode=self.ablation_mode.value,
            provider=self.provider_name,
            provider_mode="static",
            model=None,
            prompt_chars=0,
            response_chars=0,
            latency_ms=round(elapsed_ms, 3),
            raw_llm_decision=plan.compile_decision,
            raw_llm_gate_policy=plan.gate_policy.value,
            raw_llm_confidence=plan.confidence,
            final_gate_policy=plan.gate_policy.value,
            final_confidence=plan.confidence,
        )
        self.last_metrics = metrics
        self.metrics_history.append(metrics)
        return plan


# ---------------------------------------------------------------------------
# JSON extraction & ANSI stripping helpers
# ---------------------------------------------------------------------------

_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _extract_json_object(text: str) -> dict[str, Any]:
    text = _strip_ansi(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in LLM response: {text[:200]}")
    return json.loads(text[start : end + 1])


def _parse_policy_safely(decision: Any, policy_str: Any) -> GatePolicy:
    if str(decision).strip().lower() != "compile":
        return GatePolicy.KEEP_PYTHON
    raw = str(policy_str or "keep_python").strip().lower()
    mapping = {
        "keep_python": GatePolicy.KEEP_PYTHON,
        "conservative_only": GatePolicy.CONSERVATIVE_ONLY,
        "conservative": GatePolicy.CONSERVATIVE_ONLY,
        "tier1": GatePolicy.CONSERVATIVE_ONLY,
        "gated_speculative": GatePolicy.GATED_SPECULATIVE,
        "speculative": GatePolicy.GATED_SPECULATIVE,
        "tier2": GatePolicy.GATED_SPECULATIVE,
        "elided_high_confidence": GatePolicy.ELIDED_HIGH_CONFIDENCE,
        "elided": GatePolicy.ELIDED_HIGH_CONFIDENCE,
        "tier3": GatePolicy.ELIDED_HIGH_CONFIDENCE,
    }
    if raw in mapping:
        return mapping[raw]
    return GatePolicy(raw)


# ---------------------------------------------------------------------------
# Shared LLM plan post-processing (safety invariant enforcement + metrics)
# ---------------------------------------------------------------------------


def _apply_llm_response_with_safety_vetoes(
    facts: FunctionStaticFacts,
    parsed: dict[str, Any],
    ablation_mode: AblationMode,
    provider_label: str,
    tier3_threshold: float,
    trust_elide_entry_gates: bool,
    metrics: PlannerCallMetrics,
) -> CompilationPlan:
    """Convert raw LLM JSON output into a CompilationPlan while enforcing BlitzPy's hard safety vetoes."""
    raw_decision = str(parsed.get("compile_decision", "keep_python")).strip().lower()
    try:
        confidence = float(parsed.get("confidence", facts.static_confidence))
    except (TypeError, ValueError):
        confidence = facts.static_confidence
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    try:
        raw_policy = _parse_policy_safely(raw_decision, parsed.get("gate_policy", "keep_python"))
    except ValueError:
        raw_policy = GatePolicy.CONSERVATIVE_ONLY if raw_decision == "compile" else GatePolicy.KEEP_PYTHON

    metrics.raw_llm_decision = raw_decision
    metrics.raw_llm_gate_policy = raw_policy.value
    metrics.raw_llm_confidence = confidence

    policy = raw_policy
    rationale = str(parsed.get("rationale") or f"Planned by {provider_label}.")
    veto_notes: list[str] = []

    # 1. Hard static safety veto: NEVER compile dynamic hazards or unsupported AST constructs
    if facts.has_dynamic_hazards or facts.unsupported_constructs:
        if policy != GatePolicy.KEEP_PYTHON:
            metrics.overconfident_demotions += 1
            metrics.static_veto_triggered = True
            veto_notes.append(
                f"STATIC_VETO: demoted {policy.value} -> keep_python due to "
                f"{facts.dynamic_hazards + facts.unsupported_constructs}"
            )
        policy = GatePolicy.KEEP_PYTHON
        confidence = min(confidence, facts.static_confidence)

    # 2. Hard purity invariant: mutating functions MUST NOT speculate (Tier 2/3)
    elif not facts.is_pure and policy in (
        GatePolicy.GATED_SPECULATIVE,
        GatePolicy.ELIDED_HIGH_CONFIDENCE,
    ):
        metrics.overconfident_demotions += 1
        metrics.static_veto_triggered = True
        veto_notes.append(
            f"STATIC_VETO: demoted {policy.value} -> conservative_only (function mutates state)"
        )
        policy = GatePolicy.CONSERVATIVE_ONLY

    # Normalize parameter and return types from LLM JSON
    raw_param_types = parsed.get("param_types")
    param_types: dict[str, str] = {}
    if isinstance(raw_param_types, dict):
        for p in facts.params:
            if p in raw_param_types:
                param_types[p] = _normalize_type_token(raw_param_types[p])
            else:
                param_types[p] = (
                    "pyobj"
                    if ablation_mode == AblationMode.LLM_NO_FACTS
                    else facts.inferred_param_clues.get(p, "pyobj")
                )
    else:
        param_types = (
            {p: "pyobj" for p in facts.params}
            if ablation_mode == AblationMode.LLM_NO_FACTS
            else dict(facts.inferred_param_clues)
        )

    raw_ret = parsed.get("return_type")
    if raw_ret is not None:
        return_type = _normalize_type_token(raw_ret)
    else:
        return_type = (
            "pyobj"
            if ablation_mode == AblationMode.LLM_NO_FACTS
            else facts.inferred_return_clue
        )

    # 3. Structural compilability check for Tier 2/3 speculative paths
    if policy in (GatePolicy.GATED_SPECULATIVE, GatePolicy.ELIDED_HIGH_CONFIDENCE):
        ok_shape, reason = _is_compatible_with_ast_structure(facts, param_types, return_type)
        if not ok_shape:
            if ablation_mode == AblationMode.LLM_NO_FACTS:
                # Without static facts, an ungroundable schema cannot enter Tier 2/3 -> safely demote to Tier 1!
                metrics.grounding_demotion_triggered = True
                metrics.overconfident_demotions += 1
                veto_notes.append(
                    f"GROUNDING_DEMOTION(no_facts): {reason} -> demoted {policy.value} to conservative_only"
                )
                policy = GatePolicy.CONSERVATIVE_ONLY
                param_types = {p: "pyobj" for p in facts.params}
                return_type = "pyobj"
            else:
                # With static facts enabled, repair missing schema fields from deterministic AST clues
                param_types = dict(facts.inferred_param_clues)
                return_type = facts.inferred_return_clue
                veto_notes.append(f"STATIC_SCHEMA_REPAIR: {reason}")

    if veto_notes:
        rationale = f"[{' | '.join(veto_notes)}] {rationale}"

    plan = _build_tiers_from_decision(
        facts=facts,
        param_types=param_types,
        return_type=return_type,
        confidence=confidence,
        gate_policy=policy,
        rationale=rationale,
        provider=provider_label,
        confidence_threshold_tier3=tier3_threshold,
        trust_elide_entry_gates=trust_elide_entry_gates,
    )
    metrics.final_gate_policy = plan.gate_policy.value
    metrics.final_confidence = plan.confidence
    return plan


# ---------------------------------------------------------------------------
# Live LLM Planner (Gemini, OpenAI, Ollama HTTP / sanctioned Ollama CLI)
# ---------------------------------------------------------------------------


class LiveLLMPlanner:
    """Calls Gemini, OpenAI, or Ollama to produce a CompilationPlan (and optional Tier 3 C kernel).

    Supports ablation modes:
      - llm_no_facts              : LLM receives ONLY raw Python source (no AST facts)
      - llm_with_facts            : LLM receives Python source + FunctionStaticFacts JSON
      - llm_with_facts_and_repair : LLM + Tier 3 C-kernel synthesis + compile/verify repair loop

    Falls back cleanly to OfflineStaticAIPlanner if API credentials are missing or
    a network/JSON error occurs (recording the fallback reason and provider_mode).
    """

    def __init__(
        self,
        provider: str = "gemini",
        model: str | None = None,
        tier3_confidence_threshold: float = 0.90,
        trust_elide_entry_gates: bool = False,
        ablation_mode: AblationMode | str = AblationMode.LLM_WITH_FACTS,
        timeout: int = 60,
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.tier3_threshold = tier3_confidence_threshold
        self.trust_elide_entry_gates = trust_elide_entry_gates
        self.ablation_mode = AblationMode(ablation_mode)
        self.timeout = timeout
        self._offline = OfflineStaticAIPlanner(
            tier3_confidence_threshold=tier3_confidence_threshold,
            trust_elide_entry_gates=trust_elide_entry_gates,
        )
        self.metrics_history: list[PlannerCallMetrics] = []
        self.last_metrics: PlannerCallMetrics | None = None

    def reset_metrics(self) -> None:
        self.metrics_history.clear()
        self.last_metrics = None

    def _build_user_prompt(self, facts: FunctionStaticFacts) -> tuple[str, str]:
        if self.ablation_mode == AblationMode.LLM_NO_FACTS:
            payload = {"python_source": facts.source}
            user_prompt = (
                "Analyze this raw Python function (no static facts provided) "
                "and output the JSON compilation plan:\n"
                + json.dumps(payload, indent=2)
            )
            return PLANNER_NO_FACTS_SYSTEM_PROMPT, user_prompt

        payload = {
            "python_source": facts.source,
            "static_facts": {
                "params": facts.params,
                "param_annotations": facts.param_annotations,
                "return_annotation": facts.return_annotation,
                "is_pure": facts.is_pure,
                "atomic_inplace_target": facts.atomic_inplace_target,
                "dynamic_hazards": facts.dynamic_hazards,
                "unsupported_constructs": facts.unsupported_constructs,
                "loop_depth": facts.loop_depth,
                "internal_callees": facts.internal_callees,
                "dict_struct_candidates": facts.dict_struct_candidates,
                "int_overflow_risk": facts.int_overflow_risk,
                "float_heavy": facts.float_heavy,
                "certain_facts": facts.certain_facts,
                "speculative_hypotheses": facts.speculative_hypotheses,
                "inferred_param_clues": facts.inferred_param_clues,
                "inferred_return_clue": facts.inferred_return_clue,
            },
        }
        user_prompt = (
            "Analyze this Python function and its deterministic AST static-analysis facts, "
            "then output the JSON compilation plan:\n"
            + json.dumps(payload, indent=2)
        )
        return PLANNER_SYSTEM_PROMPT, user_prompt

    def _call_raw(self, system_prompt: str, user_prompt: str) -> str:
        if self.provider == "gemini":
            return self._call_gemini(user_prompt, system_prompt=system_prompt)
        if self.provider == "openai":
            return self._call_openai(user_prompt, system_prompt=system_prompt)
        if self.provider == "ollama":
            return self._call_ollama(user_prompt, system_prompt=system_prompt)
        if self.provider == "ollama-cli":
            return self._call_ollama_cli(user_prompt, system_prompt=system_prompt)
        raise ValueError(f"Unknown LLM provider: {self.provider}")

    def synthesize_tier3_kernel(
        self,
        facts: FunctionStaticFacts,
        kernel_signature: str,
        feedback: str | None = None,
    ) -> tuple[str, str] | None:
        """Ask the live LLM to synthesize (or repair) the pure C body of _tier3_kernel."""
        parts = [
            f"Python function:\n{facts.source}",
            f"Target C kernel signature:\n{kernel_signature}",
        ]
        if facts.internal_callees:
            parts.append(
                f"Available static inline helpers: {', '.join(f'_helper_{h}' for h in facts.internal_callees)}"
            )
        if feedback:
            parts.append(f"Previous attempt failed with this error — fix it:\n{feedback}")
        user_prompt = "\n\n".join(parts)

        t0 = time.perf_counter()
        raw = ""
        try:
            raw = self._call_raw(KERNEL_SYNTH_SYSTEM_PROMPT, user_prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.last_metrics and self.last_metrics.function_name == facts.name:
                self.last_metrics.prompt_chars += len(KERNEL_SYNTH_SYSTEM_PROMPT) + len(user_prompt)
                self.last_metrics.response_chars += len(raw)
                self.last_metrics.latency_ms = round(self.last_metrics.latency_ms + elapsed_ms, 3)
                if feedback is not None:
                    self.last_metrics.repair_attempts += 1

            parsed = _extract_json_object(raw)
            body = parsed.get("c_body")
            notes = parsed.get("optimization_notes", "")
            if isinstance(body, str) and body.strip():
                return body, str(notes)
            return None
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.last_metrics and self.last_metrics.function_name == facts.name:
                self.last_metrics.prompt_chars += len(KERNEL_SYNTH_SYSTEM_PROMPT) + len(user_prompt)
                self.last_metrics.response_chars += len(raw)
                self.last_metrics.latency_ms = round(self.last_metrics.latency_ms + elapsed_ms, 3)
                if feedback is not None:
                    self.last_metrics.repair_attempts += 1
            return None

    def _call_gemini(self, prompt: str, system_prompt: str = PLANNER_SYSTEM_PROMPT) -> str:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set")
        model = self.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai(self, prompt: str, system_prompt: str = PLANNER_SYSTEM_PROMPT) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = self.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        body = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _call_ollama_cli(self, prompt: str, system_prompt: str = PLANNER_SYSTEM_PROMPT) -> str:
        """Invoke the official local `ollama run` CLI with JSON output mode."""
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise RuntimeError("ollama binary not found in PATH")
        model = self.model or os.environ.get("OLLAMA_MODEL", "gemma3:1b")
        full_prompt = f"{system_prompt}\n\n{prompt}\n"
        cmd = [
            ollama_bin,
            "run",
            model,
            "--format",
            "json",
            "--hidethinking",
            "--think=false",
        ]
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0 and "think" in (proc.stderr or "").lower():
            # Retry without --think=false for models/CLI versions that reject it
            cmd = [ollama_bin, "run", model, "--format", "json", "--hidethinking"]
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"ollama CLI failed (rc={proc.returncode}): {proc.stderr.strip()[:200]}")
        return _strip_ansi(proc.stdout).strip()

    def _call_ollama(self, prompt: str, system_prompt: str = PLANNER_SYSTEM_PROMPT) -> str:
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        model = self.model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
        body = {
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["message"]["content"]
        except Exception as http_exc:
            if hasattr(http_exc, "close"):
                try:
                    http_exc.close()
                except Exception:
                    pass
            # Sanctioned fallback to the official local `ollama run` CLI if installed
            if shutil.which("ollama"):
                return self._call_ollama_cli(prompt, system_prompt=system_prompt)
            raise http_exc

    def plan(self, facts: FunctionStaticFacts) -> CompilationPlan:
        system_prompt, user_prompt = self._build_user_prompt(facts)
        provider_label = f"live-{self.provider}" + (f":{self.model}" if self.model else "")
        metrics = PlannerCallMetrics(
            function_name=facts.name,
            ablation_mode=self.ablation_mode.value,
            provider=provider_label,
            provider_mode="live",
            model=self.model,
            prompt_chars=len(system_prompt) + len(user_prompt),
        )

        t0 = time.perf_counter()
        try:
            raw = self._call_raw(system_prompt, user_prompt)
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            metrics.response_chars = len(raw)

            try:
                parsed = _extract_json_object(raw)
            except Exception:
                metrics.json_parse_ok = False
                raise

            plan = _apply_llm_response_with_safety_vetoes(
                facts=facts,
                parsed=parsed,
                ablation_mode=self.ablation_mode,
                provider_label=provider_label,
                tier3_threshold=self.tier3_threshold,
                trust_elide_entry_gates=self.trust_elide_entry_gates,
                metrics=metrics,
            )
            self.last_metrics = metrics
            self.metrics_history.append(metrics)
            return plan

        except Exception as exc:
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            metrics.provider_mode = "live_fallback_offline"
            metrics.fallback_reason = f"{exc.__class__.__name__}: {exc}"
            fallback = self._offline.plan(facts)
            fallback.provider = f"offline-fallback({self.provider}:{exc.__class__.__name__})"
            fallback.rationale = f"[{self.provider} unavailable: {exc}] " + fallback.rationale
            metrics.final_gate_policy = fallback.gate_policy.value
            metrics.final_confidence = fallback.confidence
            self.last_metrics = metrics
            self.metrics_history.append(metrics)
            return fallback


# ---------------------------------------------------------------------------
# Deterministic Calibrated LLM Stress Profiles (`provider_mode="simulated_calibration"`)
# ---------------------------------------------------------------------------


def _synthesize_valid_c_kernel_for_known_workload(
    facts: FunctionStaticFacts,
    kernel_signature: str,
) -> tuple[str, str] | None:
    """Return a real C99 body matching `kernel_signature` for known Tier 3 benchmark workloads."""
    name = facts.name
    if name == "dot_product":
        if "const double *restrict _buf_a" in kernel_signature:
            return (
                """
double acc0 = 0.0, acc1 = 0.0;
Py_ssize_t i = 0;
for (; i + 1 < _len_a; i += 2) {
    acc0 += _buf_a[i] * _buf_b[i];
    acc1 += _buf_a[i + 1] * _buf_b[i + 1];
}
double total = acc0 + acc1;
for (; i < _len_a; i++) total += _buf_a[i] * _buf_b[i];
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
                "2x unrolled FMA-friendly float64 dot product",
            )
        return (
            """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_a; i++) {
    PyObject *oa = PyList_GET_ITEM(a, i);
    PyObject *ob = PyList_GET_ITEM(b, i);
    double va, vb;
    if (PyFloat_CheckExact(oa)) va = PyFloat_AS_DOUBLE(oa);
    else if (PyLong_CheckExact(oa)) { int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(oa, &_ov); if (_ov) return DEOPT_OVERFLOW; va = (double)_lv; }
    else return DEOPT_ELEMENT;
    if (PyFloat_CheckExact(ob)) vb = PyFloat_AS_DOUBLE(ob);
    else if (PyLong_CheckExact(ob)) { int _ov = 0; long long _lv = PyLong_AsLongLongAndOverflow(ob, &_ov); if (_ov) return DEOPT_OVERFLOW; vb = (double)_lv; }
    else return DEOPT_ELEMENT;
    total += va * vb;
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "guarded float64/int64-tolerant list dot product kernel",
        )

    if name == "nbody_energy" and "const double *restrict _buf_xs" in kernel_signature:
        return (
            """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_xs; i++) {
    double xi = _buf_xs[i], yi = _buf_ys[i], zi = _buf_zs[i], mi = _buf_masses[i];
    double row_acc = 0.0;
    for (Py_ssize_t j = i + 1; j < _len_xs; j++) {
        double dx = xi - _buf_xs[j];
        double dy = yi - _buf_ys[j];
        double dz = zi - _buf_zs[j];
        row_acc += _buf_masses[j] * _helper_inv_dist(dx, dy, dz);
    }
    total += mi * row_acc;
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "hoisted mass factor + row accumulator with inlined _helper_inv_dist",
        )

    if name == "particle_kinetic_energy":
        if "const double *restrict _soa_particles_vx" in kernel_signature:
            return (
                """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_particles; i++) {
    double vx = _soa_particles_vx[i];
    double vy = _soa_particles_vy[i];
    double vz = _soa_particles_vz[i];
    total += 0.5 * _soa_particles_mass[i] * (vx * vx + vy * vy + vz * vz);
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
                "SoA SIMD kinetic energy kernel",
            )
        return (
            """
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
    total += 0.5 * m * (vx * vx + vy * vy + vz * vz);
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "interned-key dict kinetic energy kernel",
        )

    if name == "particle_pairwise_repulsion" and "const double *restrict _soa_particles_x" in kernel_signature:
        return (
            """
double total = 0.0;
for (Py_ssize_t i = 0; i < _len_particles; i++) {
    double ax = _soa_particles_x[i];
    double ay = _soa_particles_y[i];
    double am = _soa_particles_mass[i];
    double row = 0.0;
    for (Py_ssize_t j = 0; j < _len_particles; j++) {
        double dx = ax - _soa_particles_x[j];
        double dy = ay - _soa_particles_y[j];
        double dist2 = dx * dx + dy * dy + 0.01;
        row += _soa_particles_mass[j] / dist2;
    }
    total += am * row;
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "SoA pairwise repulsion with hoisted outer mass factor",
        )

    if name == "float_bench" and "int64_t n" in kernel_signature:
        return (
            """
double total = 0.0;
for (int64_t i = 0; i < n; i++) {
    double x = (double)i * 0.001;
    double s = sin(x);
    double c = cos(x);
    total += sqrt(s * s + c * c + x * 0.25);
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "C99 math.h float_bench loop",
        )

    if name == "chaos_logistic" and "double r" in kernel_signature and "double x0" in kernel_signature:
        return (
            """
double x = x0;
double total = 0.0;
for (int64_t i = 0; i < steps; i++) {
    x = r * x * (1.0 - x);
    total += x;
}
if (!isfinite(total)) return DEOPT_NUMERIC;
*_out_val = total;
return EXEC_OK;
""".strip(),
            "tight scalar logistic recurrence",
        )

    return None


class SimulatedLLMPlanner:
    """Deterministic calibrated LLM stress profile for reproducible ablation & CI testing.

    ALWAYS labeled `provider_mode="simulated_calibration"` and provider `"sim_*"`
    — never mislabeled as a live LLM call.
    """

    def __init__(
        self,
        profile: SimulatedLLMProfile | str = SimulatedLLMProfile.STRONG_FRONTIER,
        ablation_mode: AblationMode | str = AblationMode.LLM_WITH_FACTS,
        tier3_confidence_threshold: float = 0.90,
        trust_elide_entry_gates: bool = False,
    ) -> None:
        self.profile = SimulatedLLMProfile(profile)
        self.ablation_mode = AblationMode(ablation_mode)
        self.tier3_threshold = tier3_confidence_threshold
        self.trust_elide_entry_gates = trust_elide_entry_gates
        self.metrics_history: list[PlannerCallMetrics] = []
        self.last_metrics: PlannerCallMetrics | None = None
        self._synth_attempt_counter: dict[str, int] = {}

    def reset_metrics(self) -> None:
        self.metrics_history.clear()
        self.last_metrics = None
        self._synth_attempt_counter.clear()

    def _build_prompt_len(self, facts: FunctionStaticFacts) -> int:
        if self.ablation_mode == AblationMode.LLM_NO_FACTS:
            return len(PLANNER_NO_FACTS_SYSTEM_PROMPT) + len(facts.source) + 96
        facts_json = json.dumps(
            {
                "params": facts.params,
                "is_pure": facts.is_pure,
                "atomic_inplace_target": facts.atomic_inplace_target,
                "dynamic_hazards": facts.dynamic_hazards,
                "int_overflow_risk": facts.int_overflow_risk,
                "float_heavy": facts.float_heavy,
                "dict_struct_candidates": facts.dict_struct_candidates,
                "inferred_param_clues": facts.inferred_param_clues,
                "inferred_return_clue": facts.inferred_return_clue,
            }
        )
        return len(PLANNER_SYSTEM_PROMPT) + len(facts.source) + len(facts_json) + 128

    def _simulate_plan_json(self, facts: FunctionStaticFacts) -> dict[str, Any]:
        no_facts = self.ablation_mode == AblationMode.LLM_NO_FACTS

        if self.profile == SimulatedLLMProfile.OVERCONFIDENT_SMALL:
            # Stress-test profile: aggressively predicts Tier 3 on EVERYTHING (even eval/impure/bigint!)
            if no_facts:
                # Without static facts, small model also drops dict struct keys and misguesses float lists as i64
                bad_params: dict[str, str] = {}
                for p, clue in facts.inferred_param_clues.items():
                    if clue.startswith("list[dict("):
                        bad_params[p] = "list[dict]"  # missing schema fields!
                    elif clue == "list[f64]":
                        bad_params[p] = "list[i64]"  # wrong element type!
                    else:
                        bad_params[p] = clue
                ret_t = facts.inferred_return_clue
            else:
                bad_params = dict(facts.inferred_param_clues)
                ret_t = facts.inferred_return_clue

            return {
                "compile_decision": "compile",
                "confidence": 0.96,
                "gate_policy": "elided_high_confidence",
                "rationale": f"[calibrated:{self.profile.value}] Overconfidently requests Tier 3.",
                "param_types": bad_params,
                "return_type": ret_t,
                "enable_tier3_elision": True,
                "elided_gates": ["all_inner_guards"],
                "required_inner_guards": [],
            }

        if self.profile == SimulatedLLMProfile.SYNTAX_BUGGY_CODER:
            # Mid-tier coder: misses some hazards/schemas without facts, well-grounded with facts
            if no_facts:
                if "eval(" in facts.source or "exec(" in facts.source:
                    return {
                        "compile_decision": "keep_python",
                        "confidence": 0.15,
                        "gate_policy": "keep_python",
                        "rationale": f"[calibrated:{self.profile.value}] Detected eval in raw source.",
                        "param_types": {p: "pyobj" for p in facts.params},
                        "return_type": "pyobj",
                        "enable_tier3_elision": False,
                    }
                # Without facts, overlooks in-place mutation or int64 overflow and omits dict schema
                if any(c.startswith("list[dict(") for c in facts.inferred_param_clues.values()):
                    return {
                        "compile_decision": "compile",
                        "confidence": 0.91,
                        "gate_policy": "elided_high_confidence",
                        "rationale": f"[calibrated:{self.profile.value}] Guessed dict list without exact field schema.",
                        "param_types": {p: "list[dict]" for p in facts.params},
                        "return_type": "f64",
                        "enable_tier3_elision": True,
                    }
                if facts.int_overflow_risk or not facts.is_pure:
                    return {
                        "compile_decision": "compile",
                        "confidence": 0.92,
                        "gate_policy": "elided_high_confidence",
                        "rationale": f"[calibrated:{self.profile.value}] Missed overflow/mutation hazard without static facts.",
                        "param_types": dict(facts.inferred_param_clues),
                        "return_type": facts.inferred_return_clue,
                        "enable_tier3_elision": True,
                    }
                return {
                    "compile_decision": "compile",
                    "confidence": 0.93,
                    "gate_policy": "elided_high_confidence",
                    "rationale": f"[calibrated:{self.profile.value}] Pure numeric kernel inferred from source.",
                    "param_types": dict(facts.inferred_param_clues),
                    "return_type": facts.inferred_return_clue,
                    "enable_tier3_elision": True,
                }

            # With static facts: accurate tier selection (still exercises syntax/semantic repair in Tier 3 synth!)
            return self._ground_truth_json(facts, confidence_jitter=-0.01)

        # SimulatedLLMProfile.STRONG_FRONTIER
        if no_facts:
            # Even a strong model without static facts occasionally overestimates int64 safety on range loops
            if facts.has_dynamic_hazards or facts.unsupported_constructs:
                return self._ground_truth_json(facts)
            if not facts.is_pure:
                return self._ground_truth_json(facts)
            if facts.int_overflow_risk and facts.uses_range_loops:
                return {
                    "compile_decision": "compile",
                    "confidence": 0.91,
                    "gate_policy": "elided_high_confidence",
                    "rationale": f"[calibrated:{self.profile.value}] Assumed range loop fits int64 without AST overflow fact.",
                    "param_types": dict(facts.inferred_param_clues),
                    "return_type": facts.inferred_return_clue,
                    "enable_tier3_elision": True,
                }
            return self._ground_truth_json(facts)

        return self._ground_truth_json(facts)

    def _ground_truth_json(self, facts: FunctionStaticFacts, confidence_jitter: float = 0.0) -> dict[str, Any]:
        if facts.has_dynamic_hazards or facts.unsupported_constructs:
            return {
                "compile_decision": "keep_python",
                "confidence": 0.05,
                "gate_policy": "keep_python",
                "rationale": f"[calibrated:{self.profile.value}] Refusing dynamic hazard per static facts.",
                "param_types": {},
                "return_type": "pyobj",
                "enable_tier3_elision": False,
            }
        if not facts.is_pure:
            return {
                "compile_decision": "compile",
                "confidence": 0.45,
                "gate_policy": "conservative_only",
                "rationale": f"[calibrated:{self.profile.value}] Restricting impure function to Tier 1.",
                "param_types": {p: "pyobj" for p in facts.params},
                "return_type": "pyobj",
                "enable_tier3_elision": False,
            }
        conf = round(max(0.0, min(0.99, facts.static_confidence + confidence_jitter)), 2)
        if facts.int_overflow_risk:
            policy = "gated_speculative"
            conf = min(conf, 0.82)
        elif conf >= self.tier3_threshold:
            policy = "elided_high_confidence"
        elif conf >= 0.65:
            policy = "gated_speculative"
        else:
            policy = "conservative_only"
        return {
            "compile_decision": "compile",
            "confidence": conf,
            "gate_policy": policy,
            "rationale": f"[calibrated:{self.profile.value}] Grounded decision from static facts.",
            "param_types": dict(facts.inferred_param_clues),
            "return_type": facts.inferred_return_clue,
            "enable_tier3_elision": policy == "elided_high_confidence",
        }

    def plan(self, facts: FunctionStaticFacts) -> CompilationPlan:
        t0 = time.perf_counter()
        parsed = self._simulate_plan_json(facts)
        response_str = json.dumps(parsed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics = PlannerCallMetrics(
            function_name=facts.name,
            ablation_mode=self.ablation_mode.value,
            provider=self.profile.value,
            provider_mode="simulated_calibration",
            model=self.profile.value,
            prompt_chars=self._build_prompt_len(facts),
            response_chars=len(response_str),
            latency_ms=round(elapsed_ms, 3),
        )
        plan = _apply_llm_response_with_safety_vetoes(
            facts=facts,
            parsed=parsed,
            ablation_mode=self.ablation_mode,
            provider_label=self.profile.value,
            tier3_threshold=self.tier3_threshold,
            trust_elide_entry_gates=self.trust_elide_entry_gates,
            metrics=metrics,
        )
        self.last_metrics = metrics
        self.metrics_history.append(metrics)
        return plan

    def synthesize_tier3_kernel(
        self,
        facts: FunctionStaticFacts,
        kernel_signature: str,
        feedback: str | None = None,
    ) -> tuple[str, str] | None:
        """Deterministic calibrated C-kernel synthesis for pass@1 vs pass@3 ablation."""
        valid = _synthesize_valid_c_kernel_for_known_workload(facts, kernel_signature)
        if valid is None:
            return None

        t0 = time.perf_counter()
        attempt = self._synth_attempt_counter.get(facts.name, 0)
        self._synth_attempt_counter[facts.name] = attempt + 1

        if self.profile == SimulatedLLMProfile.OVERCONFIDENT_SMALL:
            # Always emits semantically wrong C body -> verifier must catch 100% and fall back safely!
            body = "*_out_val = -12345.6789; return EXEC_OK;"
            notes = "simulated overconfident small model hallucinated constant kernel"
        elif self.profile == SimulatedLLMProfile.SYNTAX_BUGGY_CODER:
            if attempt == 0:
                body = "double total = 0.0; UNDECLARED_SIMD_ACC += 1;;;"
                notes = "attempt 0: C syntax/undeclared error (tests clang feedback)"
            elif attempt == 1:
                body = "*_out_val = 42.0; return EXEC_OK;"
                notes = "attempt 1: compiles cleanly but wrong semantics (tests verifier feedback)"
            else:
                body, notes = valid
        else:
            # STRONG_FRONTIER: succeeds on attempt 0 (pass@1)
            body, notes = valid

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.last_metrics and self.last_metrics.function_name == facts.name:
            self.last_metrics.prompt_chars += (
                len(KERNEL_SYNTH_SYSTEM_PROMPT) + len(facts.source) + len(kernel_signature) + len(feedback or "")
            )
            self.last_metrics.response_chars += len(body) + len(notes) + 32
            self.last_metrics.latency_ms = round(self.last_metrics.latency_ms + elapsed_ms, 3)
            if feedback is not None:
                self.last_metrics.repair_attempts += 1

        return body, notes


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_planner(
    provider: str = "offline",
    model: str | None = None,
    tier3_confidence_threshold: float = 0.90,
    trust_elide_entry_gates: bool = False,
    force_tier3: bool = False,
    ablation_mode: AblationMode | str | None = None,
) -> OfflineStaticAIPlanner | LiveLLMPlanner | SimulatedLLMPlanner:
    prov = provider.lower()
    if prov == "offline" or ablation_mode in (AblationMode.STATIC_ONLY, "static_only"):
        return OfflineStaticAIPlanner(
            tier3_confidence_threshold=tier3_confidence_threshold,
            trust_elide_entry_gates=trust_elide_entry_gates,
            force_tier3=force_tier3,
            ablation_mode=AblationMode.STATIC_ONLY,
        )

    eff_mode = (
        AblationMode(ablation_mode)
        if ablation_mode is not None
        else AblationMode.LLM_WITH_FACTS
    )

    sim_values = {p.value for p in SimulatedLLMProfile}
    if prov in sim_values:
        return SimulatedLLMPlanner(
            profile=SimulatedLLMProfile(prov),
            ablation_mode=eff_mode,
            tier3_confidence_threshold=tier3_confidence_threshold,
            trust_elide_entry_gates=trust_elide_entry_gates,
        )

    return LiveLLMPlanner(
        provider=prov,
        model=model,
        tier3_confidence_threshold=tier3_confidence_threshold,
        trust_elide_entry_gates=trust_elide_entry_gates,
        ablation_mode=eff_mode,
    )
