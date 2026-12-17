"""AI-guided multi-tiered speculative compiler for Python."""

from .artifact_builder import build_aot_artifact
from .compiler import SpeculativeCompiler
from .decorator import spec_compile
from .models import (
    CompilationPlan,
    CompiledFunction,
    FunctionStaticFacts,
    GatePolicy,
    TierSpec,
    VerificationReport,
)
from .packed import PackedRecords
from .runner import run_python_script

__all__ = [
    "CompilationPlan",
    "CompiledFunction",
    "FunctionStaticFacts",
    "GatePolicy",
    "PackedRecords",
    "SpeculativeCompiler",
    "TierSpec",
    "VerificationReport",
    "build_aot_artifact",
    "run_python_script",
    "spec_compile",
]
