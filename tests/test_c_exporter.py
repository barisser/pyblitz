"""Tests for standalone zero-dependency C11 extension export (`pyblitz export-c`)."""

from __future__ import annotations

import ast
from array import array
import importlib.util
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import pyblitz
from pyblitz.c_exporter import _compile_standalone_c, _validate_exported_c, export_c_module
from pyblitz.workloads import WeirdFloat, WeirdInt

_SAMPLE_MODULE_SRC = '''
def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def sum_squares_range(start, count):
    total = 0
    for i in range(start, start + count):
        total += i * i
    return total


def checked_int_ops(a, b):
    return (a + b) + (a - b) + (a * b)


def bitwise_crc_step(x, y):
    return ((x & 255) << 8) ^ (y >> 1) | (x & 15)


def count_ascii_words(text):
    words = 0
    in_word = 0
    for ch in text:
        if ch == " " or ch == "\\n" or ch == "\\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words


def scale_in_place(xs, factor):
    n = len(xs)
    for i in range(n):
        xs[i] = xs[i] * factor
    return n


def dynamic_eval(expr):
    return eval(expr)
'''.lstrip()


class TestCExporter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.src_py = self.tmp_dir / "sample_kernels.py"
        self.src_py.write_text(_SAMPLE_MODULE_SRC, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_function_standalone_export_zero_pyblitz_symbols_and_traps(self) -> None:
        out_c = self.tmp_dir / "_sample_fast.c"
        res = pyblitz.export_c(
            self.src_py,
            out_c,
            verify=True,
            emit_wrapper=True,
            emit_setup=True,
        )
        self.assertTrue(res.all_passed)
        self.assertTrue(res.verified)
        self.assertTrue(res.portable_verified)
        self.assertTrue(out_c.is_file())
        self.assertIsNotNone(res.wrapper_path)
        self.assertIsNotNone(res.setup_path)
        assert res.wrapper_path is not None and res.setup_path is not None
        self.assertTrue(res.wrapper_path.is_file())
        self.assertTrue(res.setup_path.is_file())

        # Exported setup.py must be valid Python and handle both MSVC and GCC/Clang flags
        setup_src = res.setup_path.read_text(encoding="utf-8")
        ast.parse(setup_src)
        self.assertIn("msvc", setup_src)
        self.assertIn("/O2", setup_src)
        self.assertIn("-std=c11", setup_src)

        exported_names = {f.name for f in res.exported_functions}
        self.assertEqual(
            exported_names,
            {
                "dot_product",
                "sum_squares_range",
                "checked_int_ops",
                "bitwise_crc_step",
                "count_ascii_words",
                "scale_in_place",
            },
        )
        self.assertIn("dynamic_eval", res.skipped_functions)
        for info in res.exported_functions:
            self.assertTrue(info.verified, f"{info.name} failed verification: {info.failure_detail}")
            self.assertGreater(info.fuzz_total, 0)

        # Must contain ZERO pyblitz runtime references, internal telemetry, pthreads, or C11 atomics
        c_lower = res.c_source.lower()
        self.assertNotIn("pyblitz", c_lower)
        self.assertNotIn("_stat_", res.c_source)
        self.assertNotIn("_canary_", res.c_source)
        self.assertNotIn("register_fallbacks", res.c_source)
        self.assertNotIn("#include <pthread.h>", res.c_source)
        self.assertNotIn("#include <stdatomic.h>", res.c_source)
        # Defensive static portability check must pass cleanly
        _validate_exported_c(res.c_source, include_parallel=False)

        # Compile & load standalone .c (strict + trapping UBSan) and verify fast paths + NotImplemented traps
        so_path, _warns, _ubsan = _compile_standalone_c(
            res.c_source, "_sample_fast", self.tmp_dir, include_parallel=False, strict=True, sanitize=True
        )
        spec = importlib.util.spec_from_file_location("_sample_fast", str(so_path))
        assert spec is not None and spec.loader is not None
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

        # Normal fast paths (boxed + zero-copy array('d') + int + ASCII + atomic in-place)
        self.assertAlmostEqual(ext.dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0)
        self.assertAlmostEqual(
            ext.dot_product(array("d", [1.0, 2.0, 3.0]), array("d", [4.0, 5.0, 6.0])),
            32.0,
        )
        self.assertEqual(ext.sum_squares_range(0, 100), sum(i * i for i in range(100)))
        self.assertEqual(ext.count_ascii_words("alpha beta\tgamma\ndelta"), 4)

        arr = array("d", [1.0, -2.0, 3.5])
        self.assertEqual(ext.scale_in_place(arr, 2.0), 3)
        self.assertEqual(list(arr), [2.0, -4.0, 7.0])

        # Adversarial traps MUST return NotImplemented (never silently corrupt!)
        self.assertIs(ext.dot_product([WeirdFloat(2.0), 3.0], [4.0, 5.0]), NotImplemented)
        self.assertIs(ext.dot_product([1.0, "trap"], [2.0, 3.0]), NotImplemented)
        # Tier 3 deopts NaN -> strict IEEE-754 Tier 2 returns exact NaN directly!
        self.assertTrue(math.isnan(ext.dot_product([1.0, float("nan")], [2.0, 3.0])))
        self.assertIs(ext.sum_squares_range(WeirdInt(0), 5), NotImplemented)
        self.assertIs(ext.sum_squares_range(2**80, 5), NotImplemented)
        self.assertIs(ext.count_ascii_words("héllo world"), NotImplemented)

    def test_portable_msvc_and_32bit_fallback_overflow_boundaries(self) -> None:
        """Simulate Windows MSVC / 32-bit builds (-DFAST_PORTABLE_FALLBACK -DFAST_NO_INT128) with trapping UBSan."""
        out_c = self.tmp_dir / "_portable_sample.c"
        res = export_c_module(
            self.src_py,
            out_c,
            module_name="_portable_sample",
            include_parallel=False,
            verify=True,
            verify_portable=True,
        )
        self.assertTrue(res.all_passed)
        self.assertTrue(res.portable_verified)

        port_dir = self.tmp_dir / "portable_build"
        port_dir.mkdir()
        so_path, _warns, _ubsan = _compile_standalone_c(
            res.c_source,
            "_portable_sample",
            port_dir,
            include_parallel=False,
            strict=True,
            sanitize=True,
            extra_defines=["FAST_PORTABLE_FALLBACK", "FAST_NO_INT128"],
        )
        spec = importlib.util.spec_from_file_location("_portable_sample", str(so_path))
        assert spec is not None and spec.loader is not None
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

        # Verify pure-C11 fallback overflow checks handle every extreme int64 boundary with ZERO UB!
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        self.assertEqual(ext.checked_int_ops(10, 7), (10 + 7) + (10 - 7) + (10 * 7))
        self.assertEqual(ext.checked_int_ops(0, i64_min), NotImplemented)  # 0 - INT64_MIN overflows
        self.assertIs(ext.checked_int_ops(i64_max, 1), NotImplemented)     # INT64_MAX + 1 overflows
        self.assertIs(ext.checked_int_ops(i64_min, 1), NotImplemented)     # INT64_MIN - 1 overflows
        self.assertIs(ext.checked_int_ops(i64_min, -1), NotImplemented)    # INT64_MIN * -1 overflows
        self.assertIs(ext.checked_int_ops(-1, i64_min), NotImplemented)    # -1 * INT64_MIN overflows
        self.assertIs(ext.checked_int_ops(1 << 32, 1 << 32), NotImplemented)
        self.assertIs(ext.checked_int_ops(-(1 << 32), -(1 << 32)), NotImplemented)
        self.assertEqual(ext.bitwise_crc_step(0xABCD, 42), ((0xABCD & 255) << 8) ^ (42 >> 1) | (0xABCD & 15))
        self.assertEqual(ext.bitwise_crc_step(-5, -7), ((-5 & 255) << 8) ^ (-7 >> 1) | (-5 & 15))
        self.assertEqual(ext.sum_squares_range(0, 50), sum(i * i for i in range(50)))
        self.assertIs(ext.sum_squares_range(1 << 35, 5), NotImplemented)
        self.assertEqual(ext.count_ascii_words("one two\tthree\nfour"), 4)
        self.assertAlmostEqual(ext.dot_product([1.5, -2.5, 4.0], [2.0, 3.0, -1.0]), -8.5)

        # Ensure every `#pragma clang` in exported C is guarded and no raw builtins leak outside the shim
        for line in res.c_source.splitlines():
            if "__builtin_" in line:
                # Must only appear inside our portability shim implementations
                self.assertTrue(
                    any(
                        tok in line
                        for tok in (
                            "#define FAST_EXPECT",
                            "#define FAST_PREFETCH",
                            "return __builtin_add_overflow",
                            "return __builtin_sub_overflow",
                            "return __builtin_mul_overflow",
                            "return __builtin_popcount",
                        )
                    ),
                    f"Unexpected raw __builtin_ outside portability shim: {line}",
                )
        self.assertIsNone(re.search(r"\*\s*restrict\b", res.c_source))

    def test_function_filter_and_parallel_export(self) -> None:
        out_c = self.tmp_dir / "_par_dot.c"
        res = export_c_module(
            self.src_py,
            out_c,
            module_name="_par_dot",
            functions=["dot_product"],
            include_parallel=True,
            verify=True,
        )
        self.assertTrue(res.all_passed)
        self.assertEqual([f.name for f in res.exported_functions], ["dot_product"])
        self.assertNotIn("pyblitz", res.c_source.lower())

    def test_cli_export_c_command(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        out_c = self.tmp_dir / "_cli_text.c"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pyblitz",
                "export-c",
                str(repo_root / "examples" / "text_scan.py"),
                "-o",
                str(out_c),
                "--emit-wrapper",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(out_c.is_file())
        self.assertIn("STANDALONE C11 EXTENSION EXPORTED", proc.stdout)
        self.assertNotIn("pyblitz", out_c.read_text(encoding="utf-8").lower())


if __name__ == "__main__":
    unittest.main()
