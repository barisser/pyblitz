"""Exhaustive correctness, fuzzing, boundary, and trap tests for SIMD byte/ASCII scanning."""

from __future__ import annotations

import ast
import ctypes
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.pyperf_suite import ascii_wordcount
from pyblitz import opt_simd_scan
from pyblitz.compiler import SpeculativeCompiler


class _MyStr(str):
    pass


class _MyBytes(bytes):
    pass


def _make_compiler(tmp: str) -> SpeculativeCompiler:
    return SpeculativeCompiler(cache_dir=Path(tmp), rebuild=True)


# ---------------------------------------------------------------------------
# Candidate Python kernels covering all Pattern A & Pattern B idioms
# ---------------------------------------------------------------------------


def wc_inverted_ne(text: str) -> int:
    words = 0
    in_word = 0
    for ch in text:
        if ch != " " and ch != "\n" and ch != "\t":
            if in_word == 0:
                in_word = 1
                words += 1
        else:
            in_word = 0
    return words


def wc_negated_not(text: str) -> int:
    words = 0
    in_word = 0
    for ch in text:
        if not (ch == " " or ch == "\n"):
            if in_word == 0:
                words += 1
            in_word = 1
        else:
            in_word = 0
    return words


def wc_bool_flag(text: str) -> int:
    words = 0
    in_word = False
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = False
        elif not in_word:
            words = words + 1
            in_word = True
    return words


def wc_was_space(text: str) -> int:
    words = 0
    was_space = 1
    for ch in text:
        if ch == " " or ch == "\n":
            was_space = 1
        elif was_space == 1:
            was_space = 0
            words += 1
    return words


def wc_resume_state(text: str, words: int, in_word: int) -> int:
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words * 10 + in_word


def wc_resume_always_set(text: str, words: int, in_word: int) -> int:
    for ch in text:
        if ch == " ":
            in_word = 0
        else:
            if in_word == 0:
                words += 1
            in_word = 1
    return words * 10 + in_word


def wc_step3(text: str) -> int:
    score = 0
    in_word = 0
    for ch in text:
        if ch == " ":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            score += 3
    return score


def wc_csv_delims(text: str) -> int:
    # span = 44 - 10 = 34 >= 32 -> NEON eqN strategy
    fields = 0
    in_field = 0
    for ch in text:
        if ch == "," or ch == "\n":
            in_field = 0
        elif in_field == 0:
            in_field = 1
            fields += 1
    return fields


def wc_many_delims_nib(text: str) -> int:
    # 7 delimiters with span >= 32 -> NEON 2-nibble vqtbl1q_u8 + vtstq_u8 strategy
    tokens = 0
    in_tok = 0
    for ch in text:
        if (
            ch == " "
            or ch == "\n"
            or ch == "\t"
            or ch == ","
            or ch == ";"
            or ch == ":"
            or ch == "|"
        ):
            in_tok = 0
        elif in_tok == 0:
            in_tok = 1
            tokens += 1
    return tokens


def wc_bytes_ws(data: bytes) -> int:
    words = 0
    in_word = 0
    for b in data:
        if b == 32 or b == 10 or b == 9:
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    return words


def wc_bytes_8delims_fullrange(data: bytes) -> int:
    # 8 delimiters spanning full 0..255 byte range -> NEON 2-nibble strategy
    segs = 0
    in_seg = 0
    for b in data:
        if (
            b == 0
            or b == 9
            or b == 10
            or b == 32
            or b == 127
            or b == 128
            or b == 200
            or b == 255
        ):
            in_seg = 0
        elif in_seg == 0:
            in_seg = 1
            segs += 1
    return segs


def wc_bytes_tbl1_high(data: bytes) -> int:
    # lo=240, hi=255 -> span=15 < 16, tests unsigned vsubq_u8 wraparound near 255
    segs = 0
    in_seg = 0
    for b in data:
        if b == 240 or b == 255:
            in_seg = 0
        elif in_seg == 0:
            in_seg = 1
            segs += 1
    return segs


def wc_bytes_tbl1_zero(data: bytes) -> int:
    # lo=0, hi=13 -> span=13 < 16 with lo==0 (tbl1_raw)
    segs = 0
    in_seg = 0
    for b in data:
        if b == 0 or b == 10 or b == 13:
            in_seg = 0
        elif in_seg == 0:
            in_seg = 1
            segs += 1
    return segs


def wc_bytes_tbl2_zero(data: bytes) -> int:
    # lo=0, hi=31 -> span=31 < 32 with lo==0 (tbl2_raw)
    segs = 0
    in_seg = 0
    for b in data:
        if b == 0 or b == 10 or b == 31:
            in_seg = 0
        elif in_seg == 0:
            in_seg = 1
            segs += 1
    return segs


def count_spaces_ascii(text: str) -> int:
    cnt = 0
    for ch in text:
        if ch == " " or ch == "\n":
            cnt += 1
    return cnt


def count_non_spaces_ascii(text: str) -> int:
    cnt = 0
    for ch in text:
        if ch != " " and ch != "\n" and ch != "\t":
            cnt += 1
    return cnt


def count_continue_skip(text: str) -> int:
    cnt = 0
    for ch in text:
        if ch == " " or ch == "\n":
            continue
        cnt += 1
    return cnt


def count_bytes_newlines(data: bytes) -> int:
    cnt = 0
    for b in data:
        if b == 10:
            cnt += 1
    return cnt


def count_bytes_sub(data: bytes, start: int) -> int:
    rem = start
    for b in data:
        if b == 0 or b == 255:
            rem -= 2
    return rem


def count_ord_ascii(text: str) -> int:
    cnt = 0
    for ch in text:
        if ord(ch) == 32 or ord(ch) == 10:
            cnt += 1
    return cnt


def two_scans_in_one_fn(text: str) -> int:
    words = 0
    in_word = 0
    for ch in text:
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        elif in_word == 0:
            in_word = 1
            words += 1
    spaces = 0
    for ch in text:
        if ch == " ":
            spaces += 1
    return words * 1000 + spaces


class TestSimdByteScanPatterns(unittest.TestCase):
    """Unit tests for AST pattern recognition including `in` / `not in`."""

    def test_extract_byte_predicate_in_operators(self) -> None:
        cases = [
            ('ch in " \\n\\t"', "ascii_str", (frozenset({9, 10, 32}), False)),
            ('ch not in " \\n\\t"', "ascii_str", (frozenset({9, 10, 32}), True)),
            ('ch in (",", ";", "\\n")', "ascii_str", (frozenset({10, 44, 59}), False)),
            ('ch in (10, 13, 32)', "bytes", (frozenset({10, 13, 32}), False)),
            ('ch not in b"\\x00\\xff"', "bytes", (frozenset({0, 255}), True)),
            ('ord(ch) in (9, 10, 32)', "ascii_str", (frozenset({9, 10, 32}), False)),
        ]
        for expr_src, pt, expected in cases:
            node = ast.parse(expr_src, mode="eval").body
            got = opt_simd_scan.extract_byte_predicate(node, "ch", pt)
            self.assertEqual(got, expected, f"Failed for {expr_src!r}")

    def test_match_wordcount_in_operator(self) -> None:
        src = (
            "for ch in text:\n"
            "    if ch in ' \\n\\t':\n"
            "        in_word = 0\n"
            "    elif in_word == 0:\n"
            "        in_word = 1\n"
            "        words += 1\n"
        )
        for_stmt = ast.parse(src).body[0]
        assert isinstance(for_stmt, ast.For)
        pat = opt_simd_scan.match_wordcount_pattern(
            for_stmt, "ch", "ascii_str", "text", {"words": "i64", "in_word": "i64"}
        )
        self.assertIsNotNone(pat)
        assert pat is not None
        self.assertEqual(pat.delims, (9, 10, 32))
        self.assertEqual(pat.state_var, "in_word")
        self.assertEqual(pat.count_var, "words")
        self.assertEqual(pat.delim_val, 0)
        self.assertEqual(pat.step, 1)

    def test_reject_over_8_delimiters(self) -> None:
        node = ast.parse('ch in "abcdefghi"', mode="eval").body
        self.assertIsNone(opt_simd_scan.extract_byte_predicate(node, "ch", "ascii_str"))

    def test_reject_non_ascii_str_delimiter(self) -> None:
        node = ast.parse('ch == "é"', mode="eval").body
        self.assertIsNone(opt_simd_scan.extract_byte_predicate(node, "ch", "ascii_str"))


class TestSimdWordCountCorrectness(unittest.TestCase):
    """Exhaustive boundary, fuzz, and trap tests for SIMD word-count kernels."""

    def test_ascii_wordcount_emits_simd_and_matches_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cf = _make_compiler(tmp).compile_function(ascii_wordcount)
            assert cf.c_source is not None
            self.assertIn("defined(__aarch64__)", cf.c_source)
            self.assertIn("defined(__AVX2__)", cf.c_source)
            self.assertIn("vqtbl2q_u8", cf.c_source)
            self.assertIn("vbicq_u8", cf.c_source)
            self.assertIn("vaddlvq_u8", cf.c_source)

            rng = random.Random(202604)
            alphabet = "abcde   \n\t"

            # 1. Exhaustive lengths 0..600 (every mod 16 / 32 / 64 alignment)
            for length in range(601):
                s = "".join(rng.choice(alphabet) for _ in range(length))
                self.assertEqual(cf(s), ascii_wordcount(s), f"mismatch at len={length}")

            # 2. Exact NEON batch boundaries: 4080..4120 and 16300..16360 and 32620..32660
            for base in (4080, 16300, 32620):
                for length in range(base, base + 41):
                    # Max density alternating "a b " + random tail
                    s_alt = ("a " * (length // 2 + 1))[:length]
                    self.assertEqual(cf(s_alt), ascii_wordcount(s_alt), f"alt mismatch at len={length}")
                    s_alt2 = (" a" * (length // 2 + 1))[:length]
                    self.assertEqual(cf(s_alt2), ascii_wordcount(s_alt2), f"alt2 mismatch at len={length}")
                    s_rnd = "".join(rng.choice(alphabet) for _ in range(length))
                    self.assertEqual(cf(s_rnd), ascii_wordcount(s_rnd), f"rnd mismatch at len={length}")

            # 3. Special structural patterns
            specials = [
                "",
                " ",
                "\n",
                "\t",
                "a",
                "   \n\t   ",
                "a" * 1000,
                " " * 1000,
                "\t" * 64 + "word" + "\n" * 64,
                "a " * 20000,  # 40KB max-density word transitions across multiple 16320B batches
                " a" * 20000,
                # All 128 ASCII chars repeated (checks neighbor bytes 0, 8, 11, 31, 33, 127)
                "".join(chr(c) for c in range(128)) * 200,
            ]
            for s in specials:
                self.assertEqual(cf(s), ascii_wordcount(s))

            # 4. 200KB random ASCII string
            big = "".join(rng.choice("xyz0123456789 \n\t  \n") for _ in range(200_000))
            self.assertEqual(cf(big), ascii_wordcount(big))

            # Verify Tier 2 actually handled all ASCII calls (zero Tier 0 fallbacks)
            stats = cf.stats()
            self.assertGreater(stats["tier2_hits"], 700)
            self.assertEqual(stats["tier0_hits"], 0)

    def test_ascii_wordcount_non_ascii_and_subclass_traps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cf = _make_compiler(tmp).compile_function(ascii_wordcount)
            traps = [
                "café 🚀 world\nnaïve résumé",
                "hello\u00a0world",  # NBSP (non-ASCII)
                "日本語 テスト\n文字列",
                "a" * 100 + "é" + " b" * 100,
                _MyStr("hello world from subclass"),
            ]
            for t in traps:
                self.assertEqual(cf(t), ascii_wordcount(t), f"trap failed: {t!r}")

            stats = cf.stats()
            # Adaptive circuit breaker trips after 4 consecutive deopts (5th bypasses Tier 2)
            self.assertEqual(stats["tier2_hits"], 0)
            self.assertGreaterEqual(stats["deopt_type"], 4)
            self.assertGreaterEqual(stats["deopt_type"] + stats["t2_bypassed"], len(traps))

            # Non-string type trap raises exact Python TypeError
            with self.assertRaises(TypeError):
                cf(12345)

    def test_wordcount_syntactic_variants_and_all_neon_strategies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = _make_compiler(tmp)
            rng = random.Random(99)
            str_fns = [
                wc_inverted_ne,
                wc_negated_not,
                wc_bool_flag,
                wc_was_space,
                wc_step3,
                wc_csv_delims,
                wc_many_delims_nib,
            ]
            test_strings = [
                "",
                "a",
                " ",
                ",",
                ";",
                " ,;:\t\n|",
                "".join(chr(c) for c in range(128)) * 5,
                "".join(rng.choice("abc ,;:\t\n|") for _ in range(73)),
                "".join(rng.choice("abc ,;:\t\n|") for _ in range(16400)),
                "café,world;🚀",
            ]
            for fn in str_fns:
                cf = comp.compile_function(fn)
                assert cf.c_source is not None
                self.assertIn("defined(__aarch64__)", cf.c_source, f"{fn.__name__} did not emit SIMD")
                for s in test_strings:
                    self.assertEqual(cf(s), fn(s), f"{fn.__name__} failed on len={len(s)}")

    def test_post_loop_in_word_preservation_and_overflow_trap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = _make_compiler(tmp)
            for fn in (wc_resume_state, wc_resume_always_set):
                cf = comp.compile_function(fn)
                assert cf.c_source is not None
                self.assertIn("defined(__aarch64__)", cf.c_source)

                samples = [
                    "",
                    "a",
                    " ",
                    "hello",
                    "hello ",
                    " hello",
                    " hello world\n",
                    "a " * 100 + "z",
                    "a " * 100,
                    "x" * 200,
                    " " * 200,
                    "a b c " * 3000 + "end",
                ]
                for init_w in (0, 7, -50):
                    for init_state in (0, 1, 5):  # 5 exercises exact scalar fallback!
                        for s in samples:
                            self.assertEqual(
                                cf(s, init_w, init_state),
                                fn(s, init_w, init_state),
                                f"{fn.__name__}({len(s)}, {init_w}, {init_state})",
                            )

                # INT64_MAX overflow trap: MUST deopt cleanly and compute exact Python bigint!
                i64_max = (1 << 63) - 1
                self.assertEqual(
                    cf("hello world", i64_max, 0),
                    fn("hello world", i64_max, 0),
                )
                # Edge: INT64_MAX with empty string or all-space string does NOT overflow
                self.assertEqual(cf("", i64_max, 0), fn("", i64_max, 0))
                self.assertEqual(cf("   ", i64_max, 0), fn("   ", i64_max, 0))
                # Negative INT64_MIN headroom check
                i64_min = -(1 << 63)
                self.assertEqual(cf("a b c " * 30, i64_min, 0), fn("a b c " * 30, i64_min, 0))

    def test_bytes_and_bytearray_all_256_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = _make_compiler(tmp)
            rng = random.Random(777)
            byte_fns = [
                wc_bytes_ws,
                wc_bytes_8delims_fullrange,
                wc_bytes_tbl1_high,
                wc_bytes_tbl1_zero,
                wc_bytes_tbl2_zero,
            ]
            all256 = bytes(range(256))
            inputs = [
                b"",
                b"\x00",
                b"\xff",
                b" ",
                all256,
                all256 * 70,  # 17920 bytes > 16320B batch boundary
                bytes(rng.randrange(256) for _ in range(129)),
                bytes(rng.choice([0, 9, 10, 13, 31, 32, 65, 127, 128, 200, 240, 255]) for _ in range(16500)),
            ]
            for fn in byte_fns:
                cf = comp.compile_function(fn)
                assert cf.c_source is not None
                self.assertIn("defined(__aarch64__)", cf.c_source, f"{fn.__name__} did not emit SIMD")
                for b in inputs:
                    self.assertEqual(cf(b), fn(b), f"{fn.__name__}(bytes len={len(b)})")
                    ba = bytearray(b)
                    self.assertEqual(cf(ba), fn(ba), f"{fn.__name__}(bytearray len={len(b)})")
                # Subclass trap
                sub = _MyBytes(b"hello\x00world\xfftest")
                self.assertEqual(cf(sub), fn(sub))


class TestSimdByteCountCorrectness(unittest.TestCase):
    """Tests for Pattern B (byte-predicate counting) and multi-loop functions."""

    def test_pattern_b_ascii_and_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            comp = _make_compiler(tmp)
            rng = random.Random(1234)
            str_inputs = [
                "",
                " ",
                "a",
                " \n\t" * 30,
                "".join(rng.choice("abc \n\t") for _ in range(71)),
                "".join(rng.choice("abc \n\t") for _ in range(16400)),
                "café \n🚀",
            ]
            for fn in (
                count_spaces_ascii,
                count_non_spaces_ascii,
                count_continue_skip,
                count_ord_ascii,
                two_scans_in_one_fn,
            ):
                cf = comp.compile_function(fn)
                assert cf.c_source is not None
                self.assertIn("defined(__aarch64__)", cf.c_source, f"{fn.__name__} did not emit SIMD")
                for s in str_inputs:
                    self.assertEqual(cf(s), fn(s), f"{fn.__name__} failed on len={len(s)}")

            cf_nl = comp.compile_function(count_bytes_newlines)
            assert cf_nl.c_source is not None
            self.assertIn("vceqq_u8", cf_nl.c_source)
            for data in (b"", b"\n", b"abc", bytes(range(256)) * 70, bytearray(b"a\nb\n" * 5000)):
                self.assertEqual(cf_nl(data), count_bytes_newlines(data))

            cf_sub = comp.compile_function(count_bytes_sub)
            assert cf_sub.c_source is not None
            self.assertIn("defined(__aarch64__)", cf_sub.c_source)
            i64_min = -(1 << 63)
            for data in (b"", b"\x00\xff" * 100, bytes(range(256)) * 70):
                self.assertEqual(cf_sub(data, 1000), count_bytes_sub(data, 1000))
            # Underflow trap below INT64_MIN -> MUST deopt and produce exact Python bigint!
            self.assertEqual(cf_sub(b"\x00\xff", i64_min), count_bytes_sub(b"\x00\xff", i64_min))

    def test_portable_scalar_fallback_compiles_and_matches(self) -> None:
        """Verify the `#else` portable C11 fallback compiles cleanly and matches CPython."""
        with tempfile.TemporaryDirectory() as tmp:
            cf = _make_compiler(tmp).compile_function(ascii_wordcount)
            assert cf.c_source is not None
            # Extract _tier2_kernel and compile standalone with __aarch64__ undefined!
            k_start = cf.c_source.index("static ExecStatus _tier2_kernel")
            k_end = cf.c_source.index("\n}\n", k_start) + 3
            kernel_src = cf.c_source[k_start:k_end]

            harness = (
                "#include <stdint.h>\n"
                "#include <stddef.h>\n"
                "#undef __aarch64__\n"
                "#undef __AVX2__\n"
                "typedef ptrdiff_t Py_ssize_t;\n"
                "typedef enum { EXEC_OK = 0, DEOPT_OVERFLOW = 2 } ExecStatus;\n"
                + kernel_src
                + "\nint64_t run_wc(const uint8_t *buf, ptrdiff_t n) {\n"
                "    int64_t out = -1;\n"
                "    _tier2_kernel(n, buf, &out);\n"
                "    return out;\n"
                "}\n"
            )
            c_file = Path(tmp) / "portable.c"
            so_file = Path(tmp) / "portable.so"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.run(
                ["clang", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_file), "-o", str(so_file)],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(so_file))
            lib.run_wc.argtypes = [ctypes.c_char_p, ctypes.c_ssize_t]
            lib.run_wc.restype = ctypes.c_int64
            for s in ("", " ", "hello world\nfrom\tpyblitz", "a " * 5000 + "end"):
                b = s.encode("ascii")
                self.assertEqual(lib.run_wc(b, len(b)), ascii_wordcount(s))

    def test_portable_scalar_fallback_pattern_b(self) -> None:
        """Verify Pattern B portable C11 fallback compiles cleanly and matches CPython."""
        with tempfile.TemporaryDirectory() as tmp:
            cf = _make_compiler(tmp).compile_function(count_spaces_ascii)
            assert cf.c_source is not None
            k_start = cf.c_source.index("static ExecStatus _tier2_kernel")
            k_end = cf.c_source.index("\n}\n", k_start) + 3
            kernel_src = cf.c_source[k_start:k_end]

            harness = (
                "#include <stdint.h>\n"
                "#include <stddef.h>\n"
                "#undef __aarch64__\n"
                "#undef __AVX2__\n"
                "typedef ptrdiff_t Py_ssize_t;\n"
                "typedef enum { EXEC_OK = 0, DEOPT_OVERFLOW = 2 } ExecStatus;\n"
                + kernel_src
                + "\nint64_t run_cnt(const uint8_t *buf, ptrdiff_t n) {\n"
                "    int64_t out = -1;\n"
                "    _tier2_kernel(n, buf, &out);\n"
                "    return out;\n"
                "}\n"
            )
            c_file = Path(tmp) / "portable_b.c"
            so_file = Path(tmp) / "portable_b.so"
            c_file.write_text(harness, encoding="utf-8")
            subprocess.run(
                ["clang", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_file), "-o", str(so_file)],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(so_file))
            lib.run_cnt.argtypes = [ctypes.c_char_p, ctypes.c_ssize_t]
            lib.run_cnt.restype = ctypes.c_int64
            for s in ("", " ", "hello world\nfrom\tpyblitz", "a \n" * 4000):
                b = s.encode("ascii")
                self.assertEqual(lib.run_cnt(b, len(b)), count_spaces_ascii(s))


if __name__ == "__main__":
    unittest.main()
