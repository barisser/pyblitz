"""High-level SpeculativeCompiler facade tying together analysis, AI planning,
optional AI C-kernel synthesis with self-repair, native compilation, and
differential verification.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable

from .ai_planner import create_planner
from .c_codegen import build_tier3_kernel_signature
from .models import CompiledFunction
from .native_builder import build_native_extension, load_built_extension, resolve_cache_dir
from .static_analyzer import analyze_function
from .verifier import TestCase, probe_so_in_subprocess, verify_compiled_function


class SpeculativeCompiler:
    """AI-guided multi-tiered speculative compiler for Python functions."""

    def __init__(
        self,
        provider: str = "offline",
        model: str | None = None,
        cache_dir: str | Path | None = None,
        tier3_confidence_threshold: float = 0.90,
        trust_elide_entry_gates: bool = False,
        rebuild: bool = False,
        synthesize_c_kernel: bool = False,
        max_repair_attempts: int = 2,
    ) -> None:
        self.provider = provider
        self.model = model
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.tier3_threshold = tier3_confidence_threshold
        self.trust_elide_entry_gates = trust_elide_entry_gates
        self.rebuild = rebuild
        self.synthesize_c_kernel = synthesize_c_kernel
        self.max_repair_attempts = max_repair_attempts

    def compile_function(
        self,
        fn: Callable[..., object],
        helper_functions: dict[str, Callable[..., object]] | None = None,
        test_cases: list[TestCase] | None = None,
        force_tier3: bool = False,
        trust_elide_entry_gates: bool | None = None,
        synthesizer: Any | None = None,
    ) -> CompiledFunction:
        helpers = helper_functions or {}
        facts = analyze_function(fn, module_functions=set(helpers.keys()))

        planner = create_planner(
            provider=self.provider,
            model=self.model,
            tier3_confidence_threshold=self.tier3_threshold,
            trust_elide_entry_gates=(
                self.trust_elide_entry_gates
                if trust_elide_entry_gates is None
                else trust_elide_entry_gates
            ),
            force_tier3=force_tier3,
        )
        plan = planner.plan(facts)

        # Optional AI C-kernel synthesis + automated compile/verifier self-repair loop
        active_synth = synthesizer or (
            planner if (self.synthesize_c_kernel and hasattr(planner, "synthesize_tier3_kernel")) else None
        )
        t3 = plan.tiers.get(3)
        if active_synth is not None and plan.compile_decision == "compile" and t3 and t3.enabled:
            tree = ast.parse(facts.source)
            fn_node = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
            kernel_sig, _ = build_tier3_kernel_signature(fn_node, t3, facts.loop_depth)

            feedback: str | None = None
            for attempt in range(self.max_repair_attempts + 1):
                synth_res = active_synth.synthesize_tier3_kernel(
                    facts, kernel_sig, feedback=feedback
                )
                if synth_res is None:
                    break
                c_body, _notes = synth_res
                t3.custom_c_body = c_body
                t3.enabled = True
                try:
                    built = build_native_extension(
                        fn=fn,
                        facts=facts,
                        plan=plan,
                        cache_dir=self.cache_dir,
                        helper_functions=helpers,
                        rebuild=True,
                        load=False,
                    )
                except RuntimeError as compile_err:
                    feedback = f"clang compilation error:\n{compile_err}"
                    t3.custom_c_body = None
                    continue

                # Crash-isolated subprocess probe before loading untrusted synthesized C into parent process
                assert built.so_path is not None and built.c_source is not None
                probe_ok, crash_detail = probe_so_in_subprocess(
                    so_path=built.so_path,
                    facts=facts,
                    plan=plan,
                    test_cases=test_cases,
                )
                if not probe_ok:
                    feedback = f"Crash/hang in isolated Tier 3 probe:\n{crash_detail}"
                    t3.custom_c_body = None
                    continue

                compiled = load_built_extension(
                    fn=fn,
                    facts=facts,
                    plan=plan,
                    so_path=built.so_path,
                    c_source=built.c_source,
                    helper_functions=helpers,
                    compile_time_ms=built.compile_time_ms,
                    from_cache=built.from_cache,
                )

                if test_cases:
                    report = verify_compiled_function(compiled, test_cases)
                    if 3 not in report.disabled_tiers and report.all_passed:
                        return compiled
                    feedback = (
                        f"Verification failed on Tier 3:\n"
                        f"{report.disabled_tiers.get(3, 'unknown mismatch')}"
                    )
                    t3.custom_c_body = None
                else:
                    return compiled

            # All synthesis/repair attempts failed -> fall back cleanly to deterministic AST C codegen
            t3.custom_c_body = None
            t3.enabled = True

        compiled = build_native_extension(
            fn=fn,
            facts=facts,
            plan=plan,
            cache_dir=self.cache_dir,
            helper_functions=helpers,
            rebuild=self.rebuild,
        )

        if test_cases:
            verify_compiled_function(compiled, test_cases)

        return compiled
