"""Core data models for static analysis, AI planning, compilation, and verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable


class GatePolicy(str, Enum):
    """Controls how aggressively runtime gates are placed or elided."""

    KEEP_PYTHON = "keep_python"
    CONSERVATIVE_ONLY = "conservative_only"
    GATED_SPECULATIVE = "gated_speculative"
    ELIDED_HIGH_CONFIDENCE = "elided_high_confidence"


@dataclass
class StructFieldSpec:
    name: str
    c_type: str  # "double" or "int64_t"


@dataclass
class StructSpec:
    name: str
    fields: list[StructFieldSpec]


@dataclass
class FunctionStaticFacts:
    """Deterministic facts and heuristic clues extracted from Python AST."""

    name: str
    source: str
    source_hash: str
    params: list[str]
    param_annotations: dict[str, str] = field(default_factory=dict)
    return_annotation: str | None = None

    # Hard static safety facts
    is_pure: bool = True
    mutates_containers: bool = False
    mutates_globals: bool = False
    atomic_inplace_target: str | None = None
    has_dynamic_hazards: bool = False
    dynamic_hazards: list[str] = field(default_factory=list)
    unsupported_constructs: list[str] = field(default_factory=list)

    # Control flow & call graph
    loop_depth: int = 0
    uses_range_loops: bool = False
    internal_callees: list[str] = field(default_factory=list)
    pure_builtins_used: list[str] = field(default_factory=list)
    unknown_callees: list[str] = field(default_factory=list)

    # Local facts vs speculative clues
    local_literal_types: dict[str, str] = field(default_factory=dict)
    inferred_param_clues: dict[str, str] = field(default_factory=dict)
    inferred_return_clue: str = "pyobj"
    dict_struct_candidates: dict[str, list[str]] = field(default_factory=dict)
    int_overflow_risk: bool = False
    float_heavy: bool = False
    parallel_reduction_var: str | None = None
    returns_sequence: bool = False
    output_elem_type: str | None = None  # "f64" or "i64" for list/array producers

    # Summary lists for AI & humans
    certain_facts: list[str] = field(default_factory=list)
    speculative_hypotheses: list[str] = field(default_factory=list)
    static_confidence: float = 0.0
    recommended_max_tier: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TierSpec:
    """Specification for a single compiled execution tier (Tier 1, 2, or 3)."""

    tier: int  # 1 = conservative, 2 = gated speculative, 3 = elided high-confidence
    enabled: bool
    param_types: dict[str, str]  # e.g. {"a": "list[f64]", "n": "i64"}
    return_type: str  # "i64", "f64", "pyobj"
    entry_gates: list[str] = field(default_factory=list)
    inner_guards: list[str] = field(default_factory=list)
    elided_gates: list[str] = field(default_factory=list)
    structs: list[StructSpec] = field(default_factory=list)
    rationale: str = ""
    custom_c_body: str | None = None


@dataclass
class CompilationPlan:
    """AI-produced tiered compilation strategy for a single Python function."""

    function_name: str
    compile_decision: str  # "compile" or "keep_python"
    confidence: float
    gate_policy: GatePolicy
    rationale: str
    provider: str
    tiers: dict[int, TierSpec] = field(default_factory=dict)  # keys: 1, 2, 3
    trust_elide_entry_gates: bool = False
    internal_inline_helpers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gate_policy"] = self.gate_policy.value
        return d


@dataclass
class VerificationCaseResult:
    name: str
    category: str  # "normal" | "overflow_trap" | "type_trap" | "subclass_trap" | "edge"
    passed: bool
    expected: Any
    actual: Any
    tier_used: str
    deopt_reason: str
    detail: str = ""


@dataclass
class VerificationReport:
    function_name: str
    all_passed: bool
    active_tiers: list[int]
    disabled_tiers: dict[int, str] = field(default_factory=dict)
    cases: list[VerificationCaseResult] = field(default_factory=list)


@dataclass
class CompiledFunction:
    """Runtime wrapper exposing the multi-tiered native dispatcher + telemetry."""

    name: str
    original_fn: Callable[..., Any]
    facts: FunctionStaticFacts
    plan: CompilationPlan
    native_module: Any | None
    native_callable: Callable[..., Any] | None
    so_path: str | None
    c_source: str | None
    verification: VerificationReport | None = None
    compile_time_ms: float = 0.0
    from_cache: bool = False

    def __call__(self, *args: Any) -> Any:
        if self.native_callable is not None:
            return self.native_callable(*args)
        return self.original_fn(*args)

    def stats(self) -> dict[str, Any]:
        if self.native_module is not None and hasattr(self.native_module, "get_stats"):
            return self.native_module.get_stats()
        return {
            "tier3_hits": 0,
            "tier2_hits": 0,
            "tier1_hits": 0,
            "tier0_hits": 0,
            "deopt_overflow": 0,
            "deopt_type": 0,
            "deopt_element": 0,
            "deopt_dict_shape": 0,
            "deopt_length": 0,
        }

    def reset_stats(self) -> None:
        if self.native_module is not None and hasattr(self.native_module, "reset_stats"):
            self.native_module.reset_stats()

    def set_max_tier(self, max_tier: int) -> None:
        """Clamp execution to <= max_tier (0, 1, 2, or 3) for head-to-head benchmarking."""
        if self.native_module is not None and hasattr(self.native_module, "set_max_tier"):
            self.native_module.set_max_tier(max_tier)

    def set_canary(self, interval: int, rtol: float = 1e-7) -> None:
        """Enable runtime shadow-check canary self-healing on Tier 3."""
        if self.native_module is not None and hasattr(self.native_module, "set_canary"):
            self.native_module.set_canary(interval, rtol)
