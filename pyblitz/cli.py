"""pyblitz CLI: build (AOT artifact / drop-in module), run, bench, and inspect."""

from __future__ import annotations

import argparse
from array import array
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

from ._version import __version__
from .artifact_builder import build_aot_artifact
from .c_exporter import export_c_module
from .c_ref_bench import load_handwritten_c_ref
from .compiler import SpeculativeCompiler
from .models import CompiledFunction
from .packed import PackedRecords
from .runner import run_python_script
from .workloads import build_workloads


def _bench_ms(fn: Any, args: tuple[Any, ...], iters: int) -> float:
    fn(*args)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    dt = time.perf_counter() - t0
    return (dt / iters) * 1000.0


def _fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "   —   "
    if ms < 0.01:
        return f"{ms * 1000.0:6.2f}µs"
    return f"{ms:6.3f}ms"


def _fmt_speedup(base: float, val: float | None) -> str:
    if val is None or val <= 0:
        return "  —  "
    return f"{base / val:6.1f}x"


def _default_cache_dir() -> Path:
    """Resolve a writable cache directory without writing into installed site-packages."""
    env_dir = os.environ.get("PYBLITZ_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    cwd_cache = Path.cwd() / ".pyblitz_cache"
    if os.access(Path.cwd(), os.W_OK):
        return cwd_cache
    return Path(tempfile.gettempdir()) / "pyblitz_cache"


def run_bench(
    provider: str = "offline",
    model: str | None = None,
    trust_elide_entry_gates: bool = False,
    rebuild: bool = False,
    show_c: str | None = None,
) -> int:
    cache_dir = _default_cache_dir()
    compiler = SpeculativeCompiler(
        provider=provider,
        model=model,
        cache_dir=cache_dir,
        trust_elide_entry_gates=trust_elide_entry_gates,
        rebuild=rebuild,
    )

    workloads = build_workloads()
    compiled_map: dict[str, CompiledFunction] = {}

    print("=" * 98)
    print(f"  PYBLITZ MULTI-TIER SPECULATIVE COMPILER BENCHMARK  (provider={provider})")
    print("=" * 98)

    print("\n[1] STATIC ANALYSIS, AI GATE POLICY & VERIFICATION")
    print("-" * 98)
    print(
        f"{'Function':<28} {'Policy':<23} {'Conf':>5} {'Active Tiers':<14} "
        f"{'Build':>8} {'Verified':>9}"
    )
    print("-" * 98)

    all_ok = True
    for wl in workloads:
        cf = compiler.compile_function(
            wl.fn,
            helper_functions=wl.helpers,
            test_cases=wl.test_cases,
        )
        compiled_map[wl.name] = cf
        v = cf.verification
        assert v is not None
        if not v.all_passed:
            all_ok = False
        tiers_str = ",".join(f"T{t}" for t in v.active_tiers)
        build_str = "cache" if cf.from_cache else f"{cf.compile_time_ms:.0f}ms"
        if cf.native_module is None:
            build_str = "py-only"
        status_str = "PASS" if v.all_passed else "FAIL"
        print(
            f"{wl.name:<28} {cf.plan.gate_policy.value:<23} {cf.plan.confidence:>5.2f} "
            f"{tiers_str:<14} {build_str:>8} {status_str:>9}"
        )

    print("\n[2] ADVERSARIAL TRAP & SAFE DEOPT FALLBACK REPORT")
    print("-" * 98)
    print(f"{'Function':<26} {'Trap Case':<24} {'Result':<6} {'Executed At':<22} {'Deopt Trigger'}")
    print("-" * 98)
    for wl in workloads:
        cf = compiled_map[wl.name]
        assert cf.verification is not None
        for c in cf.verification.cases:
            if c.category != "normal":
                res = "PASS" if c.passed else "FAIL"
                print(f"{wl.name:<26} {c.name:<24} {res:<6} {c.tier_used:<22} {c.deopt_reason}")

    print("\n[3] OVERCONFIDENT-AI SAFETY GATE DEMO (Forcing Tier 3 Gate-Elision on Integer Functions)")
    print("-" * 98)
    for wl in workloads:
        if not wl.demo_overconfident_tier3:
            continue
        cf_over = compiler.compile_function(
            wl.fn,
            helper_functions=wl.helpers,
            test_cases=wl.test_cases,
            force_tier3=True,
        )
        v = cf_over.verification
        assert v is not None
        print(f"  * {wl.name}: AI forced Tier 3 (elided overflow checks)")
        if 3 in v.disabled_tiers:
            print("      -> VERIFIER CAUGHT UNSAFE ELISION & AUTO-DEMOTED TIER 3!")
            print(f"      -> Reason: {v.disabled_tiers[3]}")
            print(f"      -> Remaining verified tiers: {['T' + str(t) for t in v.active_tiers]}")

    print("\n[4] HEAD-TO-HEAD BENCHMARK: Tier 0 (CPython) vs Tier 1 vs Tier 2 vs Tier 3 (Elided SIMD)")
    print("-" * 98)
    print(
        f"{'Function':<28} {'T0 CPython':>10} {'T1 Conserv':>10} {'T2 Gated':>10} "
        f"{'T3 Elided':>10} {'Best Speedup':>13} {'Hit Tier'}"
    )
    print("-" * 98)

    for wl in workloads:
        cf = compiled_map[wl.name]
        if cf.native_module is None or wl.suite.startswith("3."):
            continue
        t0_ms = _bench_ms(wl.fn, wl.bench_args, wl.bench_iters)
        t1_ms = t2_ms = t3_ms = None
        if 1 in cf.plan.tiers and cf.plan.tiers[1].enabled:
            cf.set_max_tier(1)
            t1_ms = _bench_ms(cf, wl.bench_args, wl.bench_iters)
        if 2 in cf.plan.tiers and cf.plan.tiers[2].enabled:
            cf.set_max_tier(2)
            t2_ms = _bench_ms(cf, wl.bench_args, wl.bench_iters)
        if 3 in cf.plan.tiers and cf.plan.tiers[3].enabled:
            cf.set_max_tier(3)
            t3_ms = _bench_ms(cf, wl.bench_args, wl.bench_iters)

        cf.set_max_tier(3)
        cf.reset_stats()
        cf(*wl.bench_args)
        st = cf.stats()
        hit = (
            "Tier 3"
            if st["tier3_hits"]
            else ("Tier 2" if st["tier2_hits"] else ("Tier 1" if st["tier1_hits"] else "Tier 0"))
        )
        best_ms = min(x for x in (t0_ms, t1_ms, t2_ms, t3_ms) if x is not None)
        print(
            f"{wl.name:<28} {_fmt_ms(t0_ms):>10} {_fmt_ms(t1_ms):>10} {_fmt_ms(t2_ms):>10} "
            f"{_fmt_ms(t3_ms):>10} {_fmt_speedup(t0_ms, best_ms):>13} {hit}"
        )

    print("\n[5] TURBO TIER 3 (SIMD + 8-CORE) vs CPYTHON vs HAND-WRITTEN C (-O3 -ffast-math)")
    print("-" * 98)
    print(
        f"{'Workload (Zero-Copy Layout)':<36} {'T0 CPython':>10} {'Hand-C 1T':>10} "
        f"{'T3 Turbo':>10} {'vs CPython':>11} {'vs Hand-C':>10} {'Par':>5}"
    )
    print("-" * 98)
    c_ref = load_handwritten_c_ref(cache_dir, rebuild=rebuild)
    zc_pairs: list[tuple[str, str, tuple[Any, ...], int]] = []
    for wl in workloads:
        if wl.name == "dot_product":
            a_arr = array("d", wl.bench_args[0])
            b_arr = array("d", wl.bench_args[1])
            zc_pairs.append(("dot_product (array('d'))", wl.name, (a_arr, b_arr), 60))
        elif wl.name == "nbody_energy":
            arrs = tuple(array("d", x) for x in wl.bench_args)
            zc_pairs.append(("nbody_energy N=350 (1T SIMD)", wl.name, arrs, 20))
            big_arrs = tuple(array("d", (x * 3)[:1000]) for x in wl.bench_args)
            zc_pairs.append(("nbody_energy N=1000 (8-core SIMD)", wl.name, big_arrs, 10))
        elif wl.name == "particle_kinetic_energy":
            pr = PackedRecords.from_dicts(wl.bench_args[0])
            zc_pairs.append(("particle_kinetic_energy (SoA)", wl.name, (pr,), 60))
        elif wl.name == "particle_pairwise_repulsion":
            pr = PackedRecords.from_dicts(wl.bench_args[0])
            zc_pairs.append(("particle_pairwise (SoA)", wl.name, (pr,), 20))

    for label, fn_name, zc_args, zc_iters in zc_pairs:
        cf = compiled_map[fn_name]
        cf.set_max_tier(3)
        t0_zc = _bench_ms(cf.original_fn, zc_args, min(zc_iters, 5))
        c_ms = _bench_ms(getattr(c_ref, fn_name), zc_args, zc_iters)
        cf.reset_stats()
        t3_zc = _bench_ms(cf, zc_args, zc_iters)
        par_hits = cf.stats().get("parallel_hits", 0)
        vs_c = f"{c_ms / t3_zc:6.2f}x" if t3_zc > 0 else "  —  "
        print(
            f"{label:<36} {_fmt_ms(t0_zc):>10} {_fmt_ms(c_ms):>10} "
            f"{_fmt_ms(t3_zc):>10} {_fmt_speedup(t0_zc, t3_zc):>11} {vs_c:>10} {par_hits:>5}"
        )

    if show_c and show_c in compiled_map and compiled_map[show_c].c_source:
        print(f"\n[GENERATED C SOURCE FOR {show_c}]")
        print("-" * 98)
        print(compiled_map[show_c].c_source)

    print("\n" + "=" * 98)
    print(f"  ALL VERIFICATION CHECKS: {'PASSED' if all_ok else 'FAILED'}")
    print("=" * 98)
    return 0 if all_ok else 1


def run_script_cli(
    script_path: str,
    provider: str = "offline",
    model: str | None = None,
    compare_cpython: bool = True,
    rebuild: bool = False,
) -> int:
    cache_dir = _default_cache_dir()
    res = run_python_script(
        script_path=script_path,
        provider=provider,
        model=model,
        cache_dir=cache_dir,
        compare_cpython=compare_cpython,
        rebuild=rebuild,
    )
    print("=" * 98)
    print(f"  PYBLITZ WHOLE-SCRIPT RUN: {Path(res.script_path).name} (provider={provider})")
    print("=" * 98)
    print(f"{'Function':<28} {'Policy':<23} {'T3':>6} {'T2':>6} {'T1':>6} {'T0':>6} {'Build':>8}")
    print("-" * 98)
    for name, cf in res.compiled_functions.items():
        st = cf.stats()
        bstr = "cache" if cf.from_cache else f"{cf.compile_time_ms:.0f}ms"
        print(
            f"{name:<28} {cf.plan.gate_policy.value:<23} "
            f"{st['tier3_hits']:>6} {st['tier2_hits']:>6} {st['tier1_hits']:>6} {st['tier0_hits']:>6} {bstr:>8}"
        )
    for name, reason in res.skipped_functions.items():
        print(f"{name:<28} {'kept-python':<23} {'—':>6} {'—':>6} {'—':>6} {'—':>6}   {reason[:30]}")
    print("-" * 98)
    if res.cpython_wall_ms is not None and res.native_wall_ms > 0:
        speedup = res.cpython_wall_ms / res.native_wall_ms
        print(
            f"  Wall-clock: CPython={res.cpython_wall_ms:.2f}ms  vs  pyblitz={res.native_wall_ms:.2f}ms  "
            f"({speedup:.1f}x faster!)"
        )
    else:
        print(f"  Wall-clock (pyblitz): {res.native_wall_ms:.2f}ms")
    print("=" * 98)
    return 0


def inspect_artifact_cli(artifact_dir: str) -> int:
    p = Path(artifact_dir).resolve()
    manifest_p = p / "manifest.json"
    verif_p = p / "verification.json"
    if not manifest_p.exists():
        print(f"Error: {manifest_p} not found.")
        return 1
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    v = json.loads(verif_p.read_text(encoding="utf-8")) if verif_p.exists() else {}

    print("=" * 96)
    print(f"  PYBLITZ ARTIFACT MANIFEST: {p}")
    print("=" * 96)
    print(f"  Kind         : {m.get('artifact_kind')}  (module={m.get('module_name')}, script={m.get('script_name')})")
    print(f"  Platform     : {m.get('platform')} | Python {m.get('python_version')} | {m.get('clang_version')}")
    print(f"  Source SHA256: {m.get('source_sha256')[:16]}... | Default Canary: {m.get('default_canary_interval')}")
    print("-" * 96)
    print(f"{'Function':<26} {'Policy':<23} {'Conf':>5} {'Tiers':<12} {'Fuzz':>6} {'SO SHA256':<16}")
    print("-" * 96)
    for fn_name, entry in m.get("functions", {}).items():
        tiers = ",".join(f"T{t}" for t in entry.get("active_tiers", [0]))
        cases = v.get(fn_name, {}).get("cases", [])
        passed = sum(1 for c in cases if c.get("passed"))
        fuzz_s = f"{passed}/{len(cases)}" if cases else "—"
        sha = (entry.get("so_sha256") or "py-only")[:14]
        print(
            f"{fn_name:<26} {entry.get('gate_policy', ''):<23} {entry.get('confidence', 0.0):>5.2f} "
            f"{tiers:<12} {fuzz_s:>6} {sha:<16}"
        )
    print("=" * 96)
    return 0


def install_hooks_cli() -> int:
    """Configure git core.hooksPath to `.githooks` and ensure pre-commit is executable."""
    rev = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0 or not rev.stdout.strip():
        print("Error: not inside a git repository; cannot install git hooks.")
        return 1

    repo_root = Path(rev.stdout.strip())
    hook_path = repo_root / ".githooks" / "pre-commit"
    if not hook_path.exists():
        print(f"Error: hook script not found at {hook_path}")
        return 1

    # Ensure executable bit is set on .githooks/pre-commit
    if not os.access(hook_path, os.X_OK):
        mode = hook_path.stat().st_mode
        hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if not os.access(hook_path, os.X_OK):
        print(f"Error: {hook_path} is not executable.")
        return 1

    cfg = subprocess.run(
        ["git", "config", "core.hooksPath", ".githooks"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if cfg.returncode != 0:
        err = (cfg.stderr or cfg.stdout).strip()
        print(f"Error configuring git hooksPath: {err}")
        return 1

    print("=" * 80)
    print("  PYBLITZ GIT HOOKS INSTALLED")
    print("=" * 80)
    print("  core.hooksPath : .githooks")
    print(f"  pre-commit     : {hook_path} (executable)")
    print("  Tip            : Set PYBLITZ_FULL_PRECOMMIT=1 for full suite, or git commit --no-verify to bypass.")
    print("=" * 80)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyblitz",
        description="AI-guided multi-tier speculative AOT compiler for Python",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pyblitz build <script.py> -o <out_dir> [--as-module] [--canary N]
    p_build = sub.add_parser("build", help="Compile a Python file into a verified SHA-256-sealed AOT artifact or drop-in module")
    p_build.add_argument("script", help="Path to source .py file")
    p_build.add_argument("-o", "--out", required=True, help="Output directory")
    p_build.add_argument(
        "--as-module",
        action="store_true",
        help="Emit a drop-in importable Python package (<out>/<module>/__init__.py)",
    )
    p_build.add_argument("--canary", type=int, default=0, help="Default runtime canary check interval (0=off)")
    p_build.add_argument("--provider", choices=["offline", "gemini", "openai", "ollama"], default="offline")
    p_build.add_argument("--model", default=None)
    p_build.add_argument("--trust-elide-entry-gates", action="store_true")
    p_build.add_argument(
        "--portable",
        action="store_true",
        help="Omit local build-machine pythonpath_hints from manifest.json for relocatable deployments",
    )

    # pyblitz export-c <script.py> -o <_fast.c>
    p_exp = sub.add_parser(
        "export-c",
        help="Export verified standalone C11 CPython extension (.c) with zero pyblitz runtime dependency",
    )
    p_exp.add_argument("script", help="Path to source .py file")
    p_exp.add_argument("-o", "--out", required=True, help="Output .c file path (e.g. _fast.c)")
    p_exp.add_argument("--module", default=None, help="C extension module name (default: stem of --out)")
    p_exp.add_argument(
        "--functions",
        default=None,
        help="Comma-separated list of function names to export (default: all eligible functions)",
    )
    p_exp.add_argument(
        "--parallel",
        action="store_true",
        help="Include multi-core pthread worker pool (default: clean single-threaded SIMD C)",
    )
    p_exp.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip compiling and auto-fuzzing the exported .c file",
    )
    p_exp.add_argument(
        "--emit-wrapper",
        action="store_true",
        help="Also write a <module>_wrapper.py fallback template next to the .c file",
    )
    p_exp.add_argument(
        "--emit-setup",
        action="store_true",
        help="Also write a minimal setuptools setup.py next to the .c file",
    )
    p_exp.add_argument("--provider", choices=["offline", "gemini", "openai", "ollama"], default="offline")
    p_exp.add_argument("--model", default=None)

    # pyblitz run <script.py>
    p_run = sub.add_parser("run", help="Compile (cached) and execute a Python script with live telemetry")
    p_run.add_argument("script", help="Path to source .py file")
    p_run.add_argument("--provider", choices=["offline", "gemini", "openai", "ollama"], default="offline")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--no-compare", action="store_true", help="Skip baseline CPython comparison run")
    p_run.add_argument("--rebuild", action="store_true", help="Ignore .so cache and recompile")

    # pyblitz bench
    p_bench = sub.add_parser("bench", help="Run full verification, adversarial trap, and Hand-C parity benchmark suite")
    p_bench.add_argument("--provider", choices=["offline", "gemini", "openai", "ollama"], default="offline")
    p_bench.add_argument("--model", default=None)
    p_bench.add_argument("--trust-elide-entry-gates", action="store_true")
    p_bench.add_argument("--rebuild", action="store_true")
    p_bench.add_argument("--show-c", default=None, help="Print generated C source for a named function")

    # pyblitz inspect <artifact_dir>
    p_insp = sub.add_parser("inspect", help="Inspect a built pyblitz AOT artifact manifest and verification proof")
    p_insp.add_argument("artifact_dir", help="Path to artifact directory containing manifest.json")

    # pyblitz check (every-improvement safety + concurrency + speed regression gate)
    p_check = sub.add_parser(
        "check",
        help="Run full test, trap soundness, concurrency, and speed regression gate against baseline_gate.json",
    )
    p_check.add_argument(
        "--max-regression-pct",
        type=float,
        default=25.0,
        help="Fail if any benchmark regresses slower than baseline by more than this %% (default: 25)",
    )
    p_check.add_argument("--update-baseline", action="store_true", help="Record current timings as the new baseline")
    p_check.add_argument("--rebuild", action="store_true", help="Ignore .so cache and recompile before checking")
    p_check.add_argument("--skip-tests", action="store_true", help="Skip unittest discovery (run soundness + perf gates only)")
    p_check.add_argument("--json-out", default=None, help="Write full check JSON report to this path")
    p_check.add_argument("--markdown-summary", default=None, help="Write Markdown scorecard summary to this path")

    # pyblitz install-hooks
    sub.add_parser(
        "install-hooks",
        help="Configure git core.hooksPath=.githooks and verify .githooks/pre-commit is executable",
    )

    args = parser.parse_args(argv)

    if args.command == "build":
        res = build_aot_artifact(
            script_path=args.script,
            output_dir=args.out,
            as_module=args.as_module,
            provider=args.provider,
            model=args.model,
            default_canary_interval=args.canary,
            trust_elide_entry_gates=args.trust_elide_entry_gates,
            portable=args.portable,
        )
        kind = "DROP-IN PYTHON MODULE" if res.as_module else "STANDALONE AOT ARTIFACT"
        print("=" * 94)
        print(f"  PYBLITZ {kind} BUILT: {res.output_dir}")
        print("=" * 94)
        print(f"  Compiled native functions : {res.compiled_count}")
        print(f"  Kept in Python (Tier 0)   : {res.kept_python_count}")
        print(f"  Auto-fuzzer verified      : {'PASS' if res.all_verified else 'FAIL'}")
        print(f"  Manifest                  : {res.manifest_path}")
        print(f"  Verification proof log    : {res.verification_path}")
        if res.as_module:
            print(f"  Import usage              : PYTHONPATH={res.output_dir.parent} python3 -c \"import {res.module_name}\"")
        else:
            print(f"  Run usage                 : python3 {res.entrypoint_path}")
        print("=" * 94)
        return 0 if res.all_verified else 1

    if args.command == "export-c":
        fn_list = [x.strip() for x in args.functions.split(",") if x.strip()] if args.functions else None
        res = export_c_module(
            source_path=args.script,
            output_c_path=args.out,
            module_name=args.module,
            functions=fn_list,
            include_parallel=args.parallel,
            verify=not args.no_verify,
            emit_wrapper=args.emit_wrapper,
            emit_setup=args.emit_setup,
            provider=args.provider,
            model=args.model,
        )
        print("=" * 94)
        print(f"  STANDALONE C11 EXTENSION EXPORTED: {res.output_c_path}")
        print("=" * 94)
        print(f"  Module name          : {res.module_name} (zero pyblitz runtime dependency)")
        if res.verified:
            ubsan_s = "trapping UBSan ON" if res.ubsan_enabled else "UBSan unavailable"
            port_s = "PASS" if res.portable_verified else "skipped/FAIL"
            print(
                f"  Verification         : strict C11 ({ubsan_s}) + portable MSVC/32-bit fallback ({port_s})"
            )
            if res.compiler_warnings:
                print(f"  Compiler warnings    : {len(res.compiler_warnings)}")
        print(f"  Exported functions   : {len(res.exported_functions)}")
        for info in res.exported_functions:
            tiers_s = ",".join(f"T{t}" for t in info.tiers_included)
            ver_s = (
                f"{info.fuzz_passed}/{info.fuzz_total} PASS"
                if res.verified and info.verified
                else (f"FAIL ({info.failure_detail})" if res.verified else "skipped")
            )
            print(f"    - {info.name:<28} [{tiers_s:<6}]  verify: {ver_s}")
        if res.skipped_functions:
            print(f"  Skipped functions    : {', '.join(sorted(res.skipped_functions))}")
        if res.wrapper_path:
            print(f"  Wrapper template     : {res.wrapper_path}")
        if res.setup_path:
            print(f"  Setup script         : {res.setup_path}")
        print("=" * 94)
        return 0 if res.all_passed else 1

    if args.command == "run":
        return run_script_cli(
            script_path=args.script,
            provider=args.provider,
            model=args.model,
            compare_cpython=not args.no_compare,
            rebuild=args.rebuild,
        )

    if args.command == "bench":
        return run_bench(
            provider=args.provider,
            model=args.model,
            trust_elide_entry_gates=args.trust_elide_entry_gates,
            rebuild=args.rebuild,
            show_c=args.show_c,
        )

    if args.command == "inspect":
        return inspect_artifact_cli(args.artifact_dir)

    if args.command == "check":
        try:
            from benchmarks.regression_gate import run_regression_gate
        except ModuleNotFoundError:
            print(
                "Error: `pyblitz check` requires the source repository checkout (the `benchmarks/` suite "
                "is not bundled in the installed wheel).\n"
                "Use `pyblitz bench` to run the built-in compiler verification & benchmark suite.",
                file=sys.stderr,
            )
            return 2

        return run_regression_gate(
            max_regression_pct=args.max_regression_pct,
            update_baseline=args.update_baseline,
            rebuild=args.rebuild,
            skip_tests=args.skip_tests,
            json_out=args.json_out,
            markdown_summary=args.markdown_summary,
        )

    if args.command == "install-hooks":
        return install_hooks_cli()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
