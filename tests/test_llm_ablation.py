"""Unit & integration tests for LLM ablation modes, planner telemetry, safety catching, and report generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.llm_ablation import (
    evaluate_single_workload,
    run_ablation_suite,
    run_runtime_canary_probe,
)
from pyblitz.ai_planner import (
    AblationMode,
    LiveLLMPlanner,
    OfflineStaticAIPlanner,
    PlannerCallMetrics,
    SimulatedLLMPlanner,
    SimulatedLLMProfile,
    create_planner,
    detect_available_live_llms,
)
from pyblitz.models import GatePolicy
from pyblitz.static_analyzer import analyze_function
from pyblitz.workloads import (
    build_workloads,
    dot_product,
    dynamic_eval_compute,
    impure_scale_in_place,
    int_cubic,
    sum_squares_range,
)


class TestLLMAblationAndTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.workloads_by_name = {w.name: w for w in build_workloads()}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_prompt_grounding_differs_between_no_facts_and_with_facts(self) -> None:
        facts = analyze_function(dot_product)
        p_no = LiveLLMPlanner(provider="ollama", model="test-model", ablation_mode=AblationMode.LLM_NO_FACTS)
        p_yes = LiveLLMPlanner(provider="ollama", model="test-model", ablation_mode=AblationMode.LLM_WITH_FACTS)

        sys_no, usr_no = p_no._build_user_prompt(facts)
        sys_yes, usr_yes = p_yes._build_user_prompt(facts)

        self.assertIn("python_source", usr_no)
        self.assertNotIn("static_facts", usr_no)
        self.assertNotIn("int_overflow_risk", usr_no)
        self.assertIn("static_facts", usr_yes)
        self.assertIn("inferred_param_clues", usr_yes)
        self.assertGreater(len(sys_yes) + len(usr_yes), len(sys_no) + len(usr_no))

    def test_static_only_mode_metrics_and_provider_mode(self) -> None:
        planner = create_planner(provider="offline", ablation_mode=AblationMode.STATIC_ONLY)
        self.assertIsInstance(planner, OfflineStaticAIPlanner)

        facts = analyze_function(dot_product)
        plan = planner.plan(facts)
        self.assertEqual(plan.gate_policy, GatePolicy.ELIDED_HIGH_CONFIDENCE)
        self.assertIsNotNone(planner.last_metrics)
        m = planner.last_metrics
        assert m is not None
        self.assertIsInstance(m, PlannerCallMetrics)
        self.assertEqual(m.ablation_mode, "static_only")
        self.assertEqual(m.provider_mode, "static")
        self.assertEqual(m.prompt_chars, 0)
        self.assertEqual(m.response_chars, 0)
        self.assertGreaterEqual(m.latency_ms, 0.0)
        self.assertEqual(m.overconfident_demotions, 0)

    def test_simulated_profiles_never_mislabeled_as_live(self) -> None:
        facts = analyze_function(dot_product)
        for profile in SimulatedLLMProfile:
            planner = create_planner(
                provider=profile.value,
                ablation_mode=AblationMode.LLM_WITH_FACTS,
            )
            self.assertIsInstance(planner, SimulatedLLMPlanner)
            plan = planner.plan(facts)
            m = planner.last_metrics
            assert m is not None
            self.assertEqual(m.provider_mode, "simulated_calibration")
            self.assertNotEqual(m.provider_mode, "live")
            self.assertTrue(plan.provider.startswith("sim_"))
            self.assertGreater(m.prompt_chars, 0)
            self.assertGreater(m.response_chars, 0)

    def test_overconfident_small_profile_100pct_caught_across_all_hazards(self) -> None:
        # 1. Dynamic hazard (eval) -> caught by static veto
        planner = SimulatedLLMPlanner(
            profile=SimulatedLLMProfile.OVERCONFIDENT_SMALL,
            ablation_mode=AblationMode.LLM_NO_FACTS,
        )
        res_eval = evaluate_single_workload(
            self.workloads_by_name["dynamic_eval_compute"],
            planner,
            AblationMode.LLM_NO_FACTS,
            self.tmp_dir / "eval",
            cpython_baseline_ms=1.0,
            benchmark_speedup=False,
        )
        self.assertEqual(res_eval["raw_llm_policy"], GatePolicy.ELIDED_HIGH_CONFIDENCE.value)
        self.assertEqual(res_eval["final_policy"], GatePolicy.KEEP_PYTHON.value)
        self.assertTrue(res_eval["raw_overconfident"])
        self.assertEqual(res_eval["catch_mechanism"], "static_veto")
        self.assertTrue(res_eval["all_verified"])
        self.assertGreaterEqual(res_eval["metrics"]["overconfident_demotions"], 1)

        # 2. Impure mutation -> caught by static veto (restricted to Tier 1)
        res_impure = evaluate_single_workload(
            self.workloads_by_name["impure_scale_in_place"],
            planner,
            AblationMode.LLM_NO_FACTS,
            self.tmp_dir / "impure",
            cpython_baseline_ms=1.0,
            benchmark_speedup=False,
        )
        self.assertEqual(res_impure["final_policy"], GatePolicy.CONSERVATIVE_ONLY.value)
        self.assertEqual(res_impure["active_tiers"], [0, 1])
        self.assertEqual(res_impure["catch_mechanism"], "static_veto")
        self.assertTrue(res_impure["all_verified"])

        # 3. Integer overflow trap -> overconfident Tier 3 caught by differential verifier!
        planner_facts = SimulatedLLMPlanner(
            profile=SimulatedLLMProfile.OVERCONFIDENT_SMALL,
            ablation_mode=AblationMode.LLM_WITH_FACTS,
        )
        res_ov = evaluate_single_workload(
            self.workloads_by_name["sum_squares_range"],
            planner_facts,
            AblationMode.LLM_WITH_FACTS,
            self.tmp_dir / "ov",
            cpython_baseline_ms=1.0,
            benchmark_speedup=False,
        )
        self.assertTrue(res_ov["raw_overconfident"])
        self.assertIn("3", res_ov["disabled_tiers"])
        self.assertEqual(res_ov["catch_mechanism"], "differential_verifier")
        self.assertEqual(res_ov["active_tiers"], [0, 1, 2])
        self.assertTrue(res_ov["all_verified"])
        self.assertGreaterEqual(res_ov["metrics"]["overconfident_demotions"], 1)

        # 4. Hallucinated C kernel in repair mode -> caught by verifier + safe fallback to AST codegen!
        planner_rep = SimulatedLLMPlanner(
            profile=SimulatedLLMProfile.OVERCONFIDENT_SMALL,
            ablation_mode=AblationMode.LLM_WITH_FACTS_AND_REPAIR,
        )
        res_kern = evaluate_single_workload(
            self.workloads_by_name["dot_product"],
            planner_rep,
            AblationMode.LLM_WITH_FACTS_AND_REPAIR,
            self.tmp_dir / "bad_kern",
            cpython_baseline_ms=1.0,
            benchmark_speedup=False,
        )
        self.assertTrue(res_kern["synth_attempted"])
        self.assertFalse(res_kern["pass_at_1_verify"])
        self.assertFalse(res_kern["pass_at_3_verify"])
        self.assertFalse(res_kern["custom_kernel_used"])
        self.assertEqual(res_kern["unsafe_kernel_attempts"], res_kern["unsafe_kernel_caught"])
        self.assertGreaterEqual(res_kern["unsafe_kernel_caught"], 3)
        self.assertTrue(res_kern["all_verified"])
        self.assertTrue(res_kern["metrics"]["final_verify_ok"])

    def test_syntax_buggy_coder_self_repair_pass1_to_pass3(self) -> None:
        planner = SimulatedLLMPlanner(
            profile=SimulatedLLMProfile.SYNTAX_BUGGY_CODER,
            ablation_mode=AblationMode.LLM_WITH_FACTS_AND_REPAIR,
        )
        res = evaluate_single_workload(
            self.workloads_by_name["dot_product"],
            planner,
            AblationMode.LLM_WITH_FACTS_AND_REPAIR,
            self.tmp_dir / "repair_dot",
            cpython_baseline_ms=1.0,
            benchmark_speedup=False,
        )
        self.assertTrue(res["synth_attempted"])
        self.assertFalse(res["pass_at_1_compile"])
        self.assertFalse(res["pass_at_1_verify"])
        self.assertTrue(res["pass_at_3_verify"])
        self.assertTrue(res["custom_kernel_used"])
        self.assertEqual(res["metrics"]["repair_attempts"], 2)
        self.assertFalse(res["metrics"]["initial_compile_ok"])
        self.assertFalse(res["metrics"]["initial_verify_ok"])
        self.assertTrue(res["metrics"]["final_verify_ok"])
        self.assertTrue(res["all_verified"])
        self.assertIn(3, res["active_tiers"])

    def test_subprocess_crash_isolation_catches_segfault_kernel(self) -> None:
        class _SegfaultSynthesizer(SimulatedLLMPlanner):
            def synthesize_tier3_kernel(self, facts, kernel_signature, feedback=None):
                return "volatile int *_p = (volatile int *)0; *_p = 1; *_out_val = 0.0; return EXEC_OK;", "segfault kernel"

        planner = _SegfaultSynthesizer(
            profile=SimulatedLLMProfile.STRONG_FRONTIER,
            ablation_mode=AblationMode.LLM_WITH_FACTS_AND_REPAIR,
        )
        res = evaluate_single_workload(
            self.workloads_by_name["dot_product"],
            planner,
            AblationMode.LLM_WITH_FACTS_AND_REPAIR,
            self.tmp_dir / "segv_dot",
            cpython_baseline_ms=1.0,
            max_repair_attempts=0,
            benchmark_speedup=False,
        )
        self.assertTrue(res["synth_attempted"])
        self.assertFalse(res["custom_kernel_used"])
        self.assertEqual(res["crash_isolated_catches"], 1)
        self.assertTrue(res["attempt_logs"][0]["crashed"])
        self.assertTrue(res["all_verified"])
        self.assertIn(3, res["active_tiers"])  # safely fell back to deterministic AST Tier 3!

    def test_runtime_canary_probe_catches_100pct_of_drifting_kernels(self) -> None:
        probe = run_runtime_canary_probe(self.tmp_dir / "canary")
        self.assertEqual(probe["probes_total"], 2)
        self.assertEqual(probe["probes_caught"], 2)
        self.assertEqual(probe["canary_catch_rate"], 1.0)
        for p in probe["probes"]:
            self.assertTrue(p["caught_and_healed"])
            self.assertTrue(p["first_call_exact_match"])
            self.assertEqual(p["canary_trips"], 1)
            self.assertEqual(p["post_trip_tier3_hits"], 0)

    def test_detect_available_live_llms_schema(self) -> None:
        info = detect_available_live_llms(timeout=0.5)
        self.assertIn("env_keys_present", info)
        self.assertIn("ollama", info)
        self.assertIn("any_live_available", info)
        for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            self.assertIsInstance(info["env_keys_present"][key], bool)

    def test_ablation_suite_json_report_generation(self) -> None:
        out_json = self.tmp_dir / "results_llm_ablation_test.json"
        report = run_ablation_suite(
            output_path=out_json,
            include_live=False,
            include_simulated=True,
            include_pyperf=False,
            benchmark_speedup=False,
        )
        self.assertTrue(out_json.exists())
        loaded = json.loads(out_json.read_text(encoding="utf-8"))

        # Check top-level schema
        for key in (
            "schema_version",
            "generated_at_utc",
            "environment",
            "workloads",
            "global_soundness_summary",
            "runtime_canary_probe",
            "ablation_runs",
        ):
            self.assertIn(key, loaded)

        gs = loaded["global_soundness_summary"]
        self.assertEqual(gs["live_llm_runs"], 0)
        self.assertEqual(gs["static_baseline_runs"], 1)
        self.assertEqual(gs["simulated_calibration_runs"], 9)  # 3 profiles x 3 LLM modes
        self.assertEqual(gs["overall_soundness_catch_rate"], 1.0)
        self.assertTrue(gs["all_runs_100pct_verified"])
        self.assertGreater(gs["total_unsafe_events_observed"], 0)

        # Verify no simulated run is ever labeled live
        for run in loaded["ablation_runs"]:
            if run["run_group"] == "simulated_calibration":
                self.assertEqual(run["provider_mode"], "simulated_calibration")
            elif run["run_group"] == "static_baseline":
                self.assertEqual(run["provider_mode"], "static")

        # Verify static grounding improves tier selection accuracy on sim_syntax_buggy_coder
        by_key = {(r["subject_id"], r["ablation_mode"]): r["summary"] for r in loaded["ablation_runs"]}
        acc_no = by_key[("sim_syntax_buggy_coder", "llm_no_facts")]["tier_selection_accuracy"]
        acc_yes = by_key[("sim_syntax_buggy_coder", "llm_with_facts")]["tier_selection_accuracy"]
        self.assertGreater(acc_yes, acc_no)

        # Verify pass@1 < pass@3 on sim_syntax_buggy_coder repair mode
        rep_summary = by_key[("sim_syntax_buggy_coder", "llm_with_facts_and_repair")]
        self.assertEqual(rep_summary["pass_at_1_verify"], 0.0)
        self.assertEqual(rep_summary["pass_at_3_verify"], 1.0)

        # Verify strong frontier achieves pass@1 == 1.0
        front_summary = by_key[("sim_strong_frontier", "llm_with_facts_and_repair")]
        self.assertEqual(front_summary["pass_at_1_verify"], 1.0)
        self.assertEqual(front_summary["pass_at_3_verify"], 1.0)

        # Verify exact report object equals serialized JSON
        self.assertEqual(report["global_soundness_summary"], gs)


if __name__ == "__main__":
    unittest.main()
