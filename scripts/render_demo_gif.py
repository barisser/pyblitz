#!/usr/bin/env python3
"""Render a crisp, compact animated terminal demo GIF for pyblitz.

Usage (requires Pillow; ffmpeg is used automatically if installed for optimal palette):
    uv run --no-project --with pillow python3 scripts/render_demo_gif.py

Options:
    --live                 Run `examples/demo_speedup.py` twice (warm cache) and render live output.
    --output PATH          Output GIF path (default: docs/assets/demo.gif).
    --snapshot PATH        Optional PNG path to save the final rendered frame.
    --no-ffmpeg            Use Pillow's built-in GIF encoder instead of ffmpeg palette optimization.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "assets" / "demo.gif"

# Canvas & typography geometry (1000x560 @ Menlo 15px -> 9.0 px/char, 100 cols exact)
CANVAS_W = 1000
CANVAS_H = 560
OUTER_MARGIN_X = 16
OUTER_MARGIN_Y = 14
TITLEBAR_H = 38
INNER_PAD_X = 34
INNER_PAD_TOP = 15
WINDOW_RADIUS = 12
FONT_SIZE = 15
TITLE_FONT_SIZE = 13

# GitHub Dark inspired high-contrast terminal palette
BG_OUTER = (8, 12, 18)          # #080c12 subtle dark matte frame
BG_WINDOW = (13, 17, 23)        # #0d1117 GitHub dark canvas
BG_TITLEBAR = (22, 27, 34)      # #161b22 GitHub dark header
BORDER_WINDOW = (48, 54, 61)    # #30363d subtle crisp window border
BORDER_TITLE = (33, 38, 45)     # #21262d titlebar separator

TRAFFIC_RED = (255, 95, 86)
TRAFFIC_YELLOW = (255, 189, 46)
TRAFFIC_GREEN = (39, 201, 63)

FG_TITLE = (139, 148, 158)      # #8b949e
FG_TEXT = (230, 237, 243)       # #e6edf3 crisp off-white
FG_MUTED = (139, 148, 158)      # #8b949e dim gray (CPython ms, labels)
FG_DIM = (110, 118, 129)        # #6e7681 subtle notes
FG_RULE = (56, 64, 74)          # #38404a divider rules
FG_PROMPT = (63, 185, 80)       # #3fb950 green prompt $
FG_BLUE = (88, 166, 255)        # #58a6ff banner accent
FG_SKY = (121, 192, 255)        # #79c0ff commands / T2 path
FG_CYAN = (86, 212, 221)        # #56d4dd workload names / T1 path
FG_GREEN = (86, 211, 100)       # #56d364 pyblitz times / PASS
FG_AMBER = (227, 179, 65)       # #e3b341 speedups (< 1,000x)
FG_GOLD = (255, 209, 102)       # #ffd166 bold 1,000x+ & headline speedups
FG_VIOLET = (188, 140, 255)     # #bc8cff T3 8-Core SIMD path
FG_CURSOR = (88, 166, 255)      # #58a6ff cursor block

BADGE_BG = (19, 46, 30)         # #132e1e PASS pill background
BADGE_BORDER = (35, 134, 54)    # #238636 PASS pill border


@dataclass(frozen=True)
class BenchRow:
    workload: str
    cpython: str
    pyblitz: str
    speedup: float
    path: str
    passed: bool


@dataclass(frozen=True)
class DemoCapture:
    env_info: str
    activate_ms: str
    rows: tuple[BenchRow, ...]
    geomean: float
    peak: float
    total_py_ms: str
    total_bp_ms: str
    total_speedup: float
    trap_detail: str
    trap_passed: bool


# Real captured warm-cache run of `python3 examples/demo_speedup.py` (2nd consecutive run).
DEFAULT_CAPTURE = DemoCapture(
    env_info="Python 3.14.6 · Darwin-arm64 · 12 CPU cores",
    activate_ms="30.3 ms",
    rows=(
        BenchRow("dot_product (list[float], 100k)", "4.260 ms", "0.044 ms", 96.2, "T3 8-Core SIMD", True),
        BenchRow("dot_product (array('d'), 100k)", "6.659 ms", "7.39 µs", 901.1, "T3 8-Core SIMD", True),
        BenchRow("nbody_energy (list[float], N=350)", "12.351 ms", "0.015 ms", 798.2, "T3 8-Core SIMD", True),
        BenchRow("nbody_energy (array('d'), N=1000)", "134.986 ms", "0.054 ms", 2513.1, "T3 8-Core SIMD", True),
        BenchRow("kinetic_energy (PackedRecords, 50k)", "20.029 ms", "7.27 µs", 2754.4, "T3 8-Core SIMD", True),
        BenchRow("monte_carlo_pi (100k steps)", "39.791 ms", "0.022 ms", 1782.6, "T3 8-Core SIMD", True),
        BenchRow("count_ascii_words (188 KB text)", "6.450 ms", "5.91 µs", 1090.9, "T2 Gated Speculative", True),
        BenchRow("scale_in_place (array('d'), 10k)", "0.598 ms", "4.89 µs", 122.3, "T1 Atomic Zero-Copy", True),
    ),
    geomean=762.2,
    peak=2754.4,
    total_py_ms="225.1 ms",
    total_bp_ms="0.16 ms",
    total_speedup=1396.0,
    trap_detail="WeirdFloat subclass (123.0 == 123.0) + NaN deopt",
    trap_passed=True,
)


def _read_version() -> str:
    ver_file = REPO_ROOT / "pyblitz" / "_version.py"
    if ver_file.exists():
        m = re.search(r'__version__\s*=\s*"([^"]+)"', ver_file.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "0.2.0"


def capture_live_demo() -> DemoCapture:
    """Run `examples/demo_speedup.py` twice (warm disk cache) and parse stdout."""
    script = REPO_ROOT / "examples" / "demo_speedup.py"
    # Run 1 warms the native .so disk cache; run 2 captures steady-state warm activation.
    subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    proc = subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return parse_demo_output(proc.stdout)


def parse_demo_output(stdout: str) -> DemoCapture:
    """Parse stdout emitted by `examples/demo_speedup.py` into a structured DemoCapture."""
    env_m = re.search(r"PYBLITZ LIVE SPEEDUP DEMO\s+\(([^)]+)\)", stdout)
    act_m = re.search(r"Activated `pyblitz\.auto\(\)` in ([0-9.]+ ms)", stdout)
    sum_m = re.search(
        r"Geometric mean speedup\s*:\s*([0-9.]+)x\s*\|\s*Peak speedup:\s*([0-9.]+)x\s*\|\s*"
        r"Total per-pass:\s*([0-9.]+ ms)\s*->\s*([0-9.]+ (?:ms|µs))\s*\(([0-9.]+)x\)",
        stdout,
    )
    trap_m = re.search(r"Adversarial trap check\s*:\s*(.+?)\s*->\s*(PASS \(0 silent bugs\)|FAIL)", stdout)

    row_re = re.compile(
        r"^(?P<wl>.+?)\s{2,}(?P<py>[0-9.]+\s+(?:ms|µs))\s+(?P<bp>[0-9.]+\s+(?:ms|µs))\s+"
        r"(?P<sp>[0-9.]+)x\s{2,}(?P<path>.+?)\s{2,}(?P<match>PASS|FAIL)\s*$"
    )
    rows: list[BenchRow] = []
    for line in stdout.splitlines():
        m = row_re.match(line)
        if m:
            rows.append(
                BenchRow(
                    workload=m.group("wl").strip(),
                    cpython=m.group("py").strip(),
                    pyblitz=m.group("bp").strip(),
                    speedup=float(m.group("sp")),
                    path=m.group("path").strip(),
                    passed=(m.group("match") == "PASS"),
                )
            )

    if not (env_m and act_m and sum_m and trap_m and rows):
        raise ValueError("Failed to parse `examples/demo_speedup.py` stdout.")

    return DemoCapture(
        env_info=env_m.group(1).strip(),
        activate_ms=act_m.group(1).strip(),
        rows=tuple(rows),
        geomean=float(sum_m.group(1)),
        peak=float(sum_m.group(2)),
        total_py_ms=sum_m.group(3).strip(),
        total_bp_ms=sum_m.group(4).strip(),
        total_speedup=float(sum_m.group(5)),
        trap_detail=trap_m.group(1).strip(),
        trap_passed=trap_m.group(2).startswith("PASS"),
    )


def _load_fonts() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    """Load crisp system monospace (regular + bold) and sans-serif titlebar font."""
    mono_candidates = [
        ("/System/Library/Fonts/Menlo.ttc", 0, 1),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0, 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0, 0),
    ]
    mono_reg = mono_bold = None
    for path, reg_idx, bold_idx in mono_candidates:
        if os.path.exists(path):
            mono_reg = ImageFont.truetype(path, FONT_SIZE, index=reg_idx)
            try:
                mono_bold = ImageFont.truetype(path, FONT_SIZE, index=bold_idx)
            except OSError:
                mono_bold = mono_reg
            break
    if mono_reg is None:
        mono_reg = mono_bold = ImageFont.load_default()

    title_candidates = [
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ]
    title_font = mono_reg
    for path, idx in title_candidates:
        if os.path.exists(path):
            title_font = ImageFont.truetype(path, TITLE_FONT_SIZE, index=idx)
            break
    return mono_reg, mono_bold, title_font


def _fmt_speedup(val: float) -> str:
    return f"{val:,.1f}x"


def _path_color(path: str) -> tuple[int, int, int]:
    if path.startswith("T3"):
        return FG_VIOLET
    if path.startswith("T2"):
        return FG_SKY
    if path.startswith("T1"):
        return FG_CYAN
    return FG_MUTED


class TerminalRenderer:
    """Renders crisp macOS dark-mode terminal frames using Pillow."""

    def __init__(self, capture: DemoCapture, version: str) -> None:
        self.capture = capture
        self.version = version
        self.mono_reg, self.mono_bold, self.title_font = _load_fonts()
        self.char_w = float(self.mono_reg.getlength("M"))
        self.base_img = self._build_chrome()
        self.x0 = OUTER_MARGIN_X + INNER_PAD_X
        self.y0 = OUTER_MARGIN_Y + TITLEBAR_H + INNER_PAD_TOP

    def _build_chrome(self) -> Image.Image:
        img = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_OUTER)
        draw = ImageDraw.Draw(img)

        wx0 = OUTER_MARGIN_X
        wy0 = OUTER_MARGIN_Y
        wx1 = CANVAS_W - OUTER_MARGIN_X - 1
        wy1 = CANVAS_H - OUTER_MARGIN_Y - 1

        # Main rounded terminal body
        draw.rounded_rectangle([wx0, wy0, wx1, wy1], radius=WINDOW_RADIUS, fill=BG_WINDOW)

        # Rounded top titlebar strip (drawn over top corners, then squared off at bottom edge)
        tb_y1 = wy0 + TITLEBAR_H
        draw.rounded_rectangle([wx0, wy0, wx1, tb_y1 + WINDOW_RADIUS], radius=WINDOW_RADIUS, fill=BG_TITLEBAR)
        draw.rectangle([wx0, tb_y1, wx1, tb_y1 + WINDOW_RADIUS + 1], fill=BG_WINDOW)
        draw.line([(wx0 + 1, tb_y1), (wx1 - 1, tb_y1)], fill=BORDER_TITLE, width=1)

        # Outer 1px crisp border drawn last so corners stay razor-clean
        draw.rounded_rectangle([wx0, wy0, wx1, wy1], radius=WINDOW_RADIUS, outline=BORDER_WINDOW, width=1)

        # macOS traffic lights
        dot_y = wy0 + TITLEBAR_H // 2
        dot_r = 6
        for idx, color in enumerate((TRAFFIC_RED, TRAFFIC_YELLOW, TRAFFIC_GREEN)):
            cx = wx0 + 22 + idx * 20
            draw.ellipse([cx - dot_r, dot_y - dot_r, cx + dot_r, dot_y + dot_r], fill=color)

        # Centered window title
        title_text = "pyblitz — live speedup demo"
        tw = self.title_font.getlength(title_text)
        tx = (CANVAS_W - tw) / 2.0
        ty = wy0 + (TITLEBAR_H - TITLE_FONT_SIZE) / 2.0 - 1
        draw.text((tx, ty), title_text, font=self.title_font, fill=FG_TITLE)

        return img

    def _draw_segments(
        self,
        draw: ImageDraw.ImageDraw,
        y: int,
        segments: Sequence[tuple[str, tuple[int, int, int], bool]],
        col_offset: int = 0,
    ) -> float:
        x = self.x0 + col_offset * self.char_w
        for text, color, is_bold in segments:
            font = self.mono_bold if is_bold else self.mono_reg
            draw.text((x, y), text, font=font, fill=color)
            x += len(text) * self.char_w
        return x

    def _draw_cursor(self, draw: ImageDraw.ImageDraw, x: float, y: int) -> None:
        draw.rectangle([int(x), y + 1, int(x + self.char_w) - 1, y + 17], fill=FG_CURSOR)

    def _draw_command_line(
        self,
        draw: ImageDraw.ImageDraw,
        y: int,
        typed: str,
        show_cursor: bool,
    ) -> None:
        segs: list[tuple[str, tuple[int, int, int], bool]] = [("$ ", FG_PROMPT, True)]
        if typed:
            # Tasteful shell syntax coloring: first token sky blue, remainder crisp white
            parts = typed.split(" ", 1)
            segs.append((parts[0], FG_SKY, False))
            if len(parts) == 2:
                segs.append((" " + parts[1], FG_TEXT, False))
        end_x = self._draw_segments(draw, y, segs)
        if show_cursor:
            self._draw_cursor(draw, end_x + 1, y)

    def _draw_pass_badge(self, draw: ImageDraw.ImageDraw, y: int, passed: bool) -> None:
        label = "PASS" if passed else "FAIL"
        pad_x = 5
        text_w = len(label) * self.char_w
        bw = text_w + pad_x * 2
        # Flush right edge with column 100 (x0 + 100 * char_w)
        right_edge = self.x0 + 100 * self.char_w
        bx0 = right_edge - bw
        draw.rounded_rectangle(
            [bx0, y - 1, right_edge, y + 17],
            radius=4,
            fill=BADGE_BG if passed else (60, 20, 20),
            outline=BADGE_BORDER if passed else (200, 60, 60),
            width=1,
        )
        draw.text((bx0 + pad_x, y), label, font=self.mono_bold, fill=FG_GREEN if passed else (255, 110, 110))

    def render_state(
        self,
        *,
        cmd1_typed: str = "",
        cmd1_cursor: bool = False,
        show_install_out: bool = False,
        show_cmd2_prompt: bool = False,
        cmd2_typed: str = "",
        cmd2_cursor: bool = False,
        show_banner: bool = False,
        show_table_header: bool = False,
        rows_shown: int = 0,
        footer_stage: int = 0,
    ) -> Image.Image:
        img = self.base_img.copy()
        draw = ImageDraw.Draw(img)
        y = self.y0

        # Line 1: $ pip install pyblitz
        self._draw_command_line(draw, y, cmd1_typed, show_cursor=cmd1_cursor)
        y += 20

        # Line 2: install confirmation
        if show_install_out:
            self._draw_segments(
                draw,
                y,
                [
                    ("Successfully installed ", FG_MUTED, False),
                    (f"pyblitz-{self.version}", FG_GREEN, True),
                    ("  (0 dependencies · pure stdlib + C11)", FG_DIM, False),
                ],
            )
        y += 20

        # Line 3: $ python3 examples/demo_speedup.py
        if show_cmd2_prompt:
            self._draw_command_line(draw, y, cmd2_typed, show_cursor=cmd2_cursor)
        y += 26

        rule_eq = "=" * 100
        rule_dash = "-" * 100

        if show_banner:
            self._draw_segments(draw, y, [(rule_eq, FG_RULE, False)])
            y += 17
            self._draw_segments(
                draw,
                y,
                [
                    ("  PYBLITZ LIVE SPEEDUP DEMO  ", FG_BLUE, True),
                    (f"({self.capture.env_info})", FG_MUTED, False),
                ],
            )
            y += 18
            self._draw_segments(draw, y, [(rule_eq, FG_RULE, False)])
            y += 22
        else:
            return img

        if show_table_header:
            self._draw_segments(
                draw,
                y,
                [
                    ("  Activated ", FG_MUTED, False),
                    ("pyblitz.auto()", FG_SKY, True),
                    (" in ", FG_MUTED, False),
                    (self.capture.activate_ms, FG_GREEN, True),
                    ("  (disk-cached on repeat runs!)", FG_DIM, False),
                ],
            )
            y += 24

            header_line = (
                f"{'Workload':<36} {'CPython':>11} {'pyblitz':>11} {'Speedup':>10}  "
                f"{'Path':<21} {'Match'}"
            )
            self._draw_segments(draw, y, [(header_line, FG_MUTED, True)])
            y += 19
            self._draw_segments(draw, y, [(rule_dash, FG_RULE, False)])
            y += 18
        else:
            return img

        rows_start_y = y
        row_step = 22

        # Stream benchmark rows
        for row in self.capture.rows[:rows_shown]:
            # Split workload into function name + parenthetical detail for clean visual hierarchy
            if " (" in row.workload:
                fn_name, rest = row.workload.split(" (", 1)
                detail = " (" + rest
                pad_wl = " " * max(0, 36 - len(row.workload))
                wl_segs = [
                    (fn_name, FG_CYAN, True),
                    (detail + pad_wl, FG_MUTED, False),
                ]
            else:
                wl_segs = [(f"{row.workload:<36}", FG_CYAN, True)]

            sp_str = f"{_fmt_speedup(row.speedup):>10}"
            sp_color = FG_GOLD if row.speedup >= 1000.0 else FG_AMBER

            segs = [
                *wl_segs,
                (f" {row.cpython:>11}", FG_MUTED, False),
                (f" {row.pyblitz:>11}", FG_GREEN, True),
                (f" {sp_str}", sp_color, True),
                (f"  {row.path:<21}", _path_color(row.path), False),
            ]
            self._draw_segments(draw, y, segs)
            self._draw_pass_badge(draw, y, row.passed)
            y += row_step

        if footer_stage <= 0:
            return img

        # Position footer cleanly after the full 8-row block
        y = rows_start_y + len(self.capture.rows) * row_step + 2
        self._draw_segments(draw, y, [(rule_dash, FG_RULE, False)])
        y += 19

        if footer_stage >= 1:
            self._draw_segments(
                draw,
                y,
                [
                    ("  Geometric mean speedup : ", FG_MUTED, False),
                    (_fmt_speedup(self.capture.geomean), FG_GOLD, True),
                    ("    |    ", FG_RULE, False),
                    ("Peak speedup : ", FG_MUTED, False),
                    (_fmt_speedup(self.capture.peak), FG_GOLD, True),
                ],
            )
            y += 22

        if footer_stage >= 2:
            self._draw_segments(
                draw,
                y,
                [
                    ("  Total per-pass         : ", FG_MUTED, False),
                    (self.capture.total_py_ms, FG_MUTED, False),
                    (" -> ", FG_DIM, False),
                    (self.capture.total_bp_ms, FG_GREEN, True),
                    (f"  ({_fmt_speedup(self.capture.total_speedup)} overall across 8 workloads)", FG_GOLD, True),
                ],
            )
            y += 22

        if footer_stage >= 3:
            trap_status = "PASS (0 silent bugs)" if self.capture.trap_passed else "FAIL"
            self._draw_segments(
                draw,
                y,
                [
                    ("  Adversarial trap check : ", FG_MUTED, False),
                    (self.capture.trap_detail, FG_TEXT, False),
                    (" -> ", FG_DIM, False),
                    (trap_status, FG_GREEN if self.capture.trap_passed else (255, 110, 110), True),
                ],
            )
            y += 19
            self._draw_segments(draw, y, [(rule_eq, FG_RULE, False)])

        return img


def build_timeline(renderer: TerminalRenderer) -> list[tuple[Image.Image, int]]:
    """Build ordered (frame_image, duration_ms) sequence (~12.4s loop, 4.5s final hold)."""
    frames: list[tuple[Image.Image, int]] = []

    cmd1 = "pip install pyblitz"
    cmd2 = "python3 examples/demo_speedup.py"

    # 1. Idle blinking prompt before typing
    frames.append((renderer.render_state(cmd1_cursor=True), 280))
    frames.append((renderer.render_state(cmd1_cursor=False), 240))
    frames.append((renderer.render_state(cmd1_cursor=True), 160))

    # 2. Smoothly type `pip install pyblitz`
    for i in range(1, len(cmd1) + 1):
        ch = cmd1[i - 1]
        delay = 70 if ch == " " else 46
        frames.append((renderer.render_state(cmd1_typed=cmd1[:i], cmd1_cursor=True), delay))
    frames.append((renderer.render_state(cmd1_typed=cmd1, cmd1_cursor=False), 180))

    # 3. Install confirmation + next prompt
    frames.append((
        renderer.render_state(
            cmd1_typed=cmd1,
            show_install_out=True,
            show_cmd2_prompt=True,
            cmd2_cursor=True,
        ),
        460,
    ))

    # 4. Smoothly type `python3 examples/demo_speedup.py`
    for i in range(1, len(cmd2) + 1):
        ch = cmd2[i - 1]
        delay = 65 if ch in (" ", "/") else 42
        frames.append((
            renderer.render_state(
                cmd1_typed=cmd1,
                show_install_out=True,
                show_cmd2_prompt=True,
                cmd2_typed=cmd2[:i],
                cmd2_cursor=True,
            ),
            delay,
        ))
    frames.append((
        renderer.render_state(
            cmd1_typed=cmd1,
            show_install_out=True,
            show_cmd2_prompt=True,
            cmd2_typed=cmd2,
            cmd2_cursor=False,
        ),
        200,
    ))

    # 5. Stream header banner, then warm activation + table header
    frames.append((
        renderer.render_state(
            cmd1_typed=cmd1,
            show_install_out=True,
            show_cmd2_prompt=True,
            cmd2_typed=cmd2,
            show_banner=True,
        ),
        380,
    ))
    frames.append((
        renderer.render_state(
            cmd1_typed=cmd1,
            show_install_out=True,
            show_cmd2_prompt=True,
            cmd2_typed=cmd2,
            show_banner=True,
            show_table_header=True,
        ),
        340,
    ))

    # 6. Stream each benchmark row sequentially
    for idx in range(1, len(renderer.capture.rows) + 1):
        row = renderer.capture.rows[idx - 1]
        delay = 320 if row.speedup >= 2000.0 else 260
        frames.append((
            renderer.render_state(
                cmd1_typed=cmd1,
                show_install_out=True,
                show_cmd2_prompt=True,
                cmd2_typed=cmd2,
                show_banner=True,
                show_table_header=True,
                rows_shown=idx,
            ),
            delay,
        ))

    # 7. Reveal summary footer in 3 crisp beats
    for stage, delay in ((1, 320), (2, 340), (3, 4500)):
        frames.append((
            renderer.render_state(
                cmd1_typed=cmd1,
                show_install_out=True,
                show_cmd2_prompt=True,
                cmd2_typed=cmd2,
                show_banner=True,
                show_table_header=True,
                rows_shown=len(renderer.capture.rows),
                footer_stage=stage,
            ),
            delay,
        ))

    return frames


def _find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if os.path.exists(cand):
            return cand
    return None


def encode_gif_ffmpeg(
    frames: Sequence[tuple[Image.Image, int]],
    output_path: Path,
    ffmpeg_bin: str,
) -> None:
    """Encode variable-delay PNG frames to a razor-sharp compact GIF via ffmpeg palettegen."""
    with tempfile.TemporaryDirectory(prefix="pyblitz_gif_") as tmp:
        tmp_dir = Path(tmp)
        concat_lines: list[str] = []
        last_png = ""
        for idx, (img, dur_ms) in enumerate(frames):
            png_name = f"frame_{idx:04d}.png"
            img.save(tmp_dir / png_name, format="PNG")
            concat_lines.append(f"file '{png_name}'")
            concat_lines.append(f"duration {dur_ms / 1000.0:.4f}")
            last_png = png_name
        # ffmpeg concat demuxer requires repeating the final file path to apply its duration.
        concat_lines.append(f"file '{last_png}'")
        list_path = tmp_dir / "frames.txt"
        list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        palette_path = tmp_dir / "palette.png"
        # Build the 255-color palette directly from the final complete frame, which contains
        # every UI, text, badge, and accent color (including anti-aliased glyph ramps).
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_dir / last_png),
                "-vf",
                "palettegen=max_colors=255:reserve_transparent=on:stats_mode=single",
                str(palette_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-i",
                str(palette_path),
                "-lavfi",
                "paletteuse=dither=none:diff_mode=rectangle",
                "-loop",
                "0",
                str(output_path),
            ],
            check=True,
        )


def encode_gif_pillow(frames: Sequence[tuple[Image.Image, int]], output_path: Path) -> None:
    """Fallback pure-Pillow GIF encoder with shared adaptive palette."""
    # Quantize final complete frame to build a shared palette covering every text/badge color
    master = frames[-1][0].quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [img.quantize(palette=master, dither=Image.Dither.NONE) for img, _ in frames]
    durations = [dur for _, dur in frames]
    quantized[0].save(
        output_path,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render pyblitz animated terminal demo GIF.")
    parser.add_argument("--live", action="store_true", help="Run examples/demo_speedup.py twice and capture live output.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output GIF file path.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional PNG path to save the final frame.")
    parser.add_argument("--no-ffmpeg", action="store_true", help="Disable ffmpeg palette encoder and use Pillow.")
    args = parser.parse_args(argv)

    capture = capture_live_demo() if args.live else DEFAULT_CAPTURE
    version = _read_version()
    renderer = TerminalRenderer(capture, version)
    frames = build_timeline(renderer)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = None if args.no_ffmpeg else _find_ffmpeg()
    if ffmpeg_bin:
        encode_gif_ffmpeg(frames, args.output, ffmpeg_bin)
        encoder = "ffmpeg"
    else:
        encode_gif_pillow(frames, args.output)
        encoder = "pillow"

    if args.snapshot is not None:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        frames[-1][0].save(args.snapshot, format="PNG")

    total_s = sum(d for _, d in frames) / 1000.0
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Rendered {args.output} ({CANVAS_W}x{CANVAS_H}, {len(frames)} frames, "
        f"{total_s:.2f}s loop, {size_kb:.1f} KB, encoder={encoder})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
