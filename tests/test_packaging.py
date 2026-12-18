"""Packaging, metadata, CLI version, and installed-wheel safety tests for pyblitz."""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import pyblitz
from pyblitz._version import __version__
from pyblitz.cli import main as cli_main
from pyblitz.native_builder import resolve_cache_dir

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPackaging(unittest.TestCase):
    def test_pyproject_metadata_and_single_source_version(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        proj = data["project"]
        self.assertEqual(proj["name"], "pyblitz")
        self.assertIn("version", proj.get("dynamic", []))
        self.assertEqual(proj["dependencies"], [])
        self.assertEqual(proj["scripts"]["pyblitz"], "pyblitz.cli:main")
        self.assertIn("Homepage", proj["urls"])
        self.assertIn("Repository", proj["urls"])

        self.assertEqual(pyblitz.__version__, __version__)
        self.assertRegex(pyblitz.__version__, r"^\d+\.\d+\.\d+")

    def test_py_typed_marker_present(self) -> None:
        py_typed = Path(pyblitz.__file__).resolve().parent / "py.typed"
        self.assertTrue(py_typed.is_file(), f"Missing PEP 561 marker at {py_typed}")

    def test_cli_version_flag(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pyblitz", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(__version__, proc.stdout)

    def test_resolve_cache_dir_env_and_readonly_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            explicit = Path(tmp) / "explicit_cache"
            self.assertEqual(resolve_cache_dir(explicit), explicit)

            env_target = Path(tmp) / "env_cache"
            with patch.dict(os.environ, {"PYBLITZ_CACHE_DIR": str(env_target)}):
                self.assertEqual(resolve_cache_dir(), env_target)

            with (
                patch.dict(os.environ, {"PYBLITZ_CACHE_DIR": ""}),
                patch("pyblitz.native_builder.os.access", return_value=False),
            ):
                fallback = resolve_cache_dir()
                self.assertTrue(str(fallback).startswith(tempfile.gettempdir()))
                self.assertIn("pyblitz_cache", fallback.name)

    def test_cli_check_graceful_error_when_benchmarks_not_installed(self) -> None:
        real_import = builtins.__import__

        def _block_benchmarks(name, *args, **kwargs):
            if name == "benchmarks.regression_gate" or name.startswith("benchmarks."):
                raise ModuleNotFoundError("No module named 'benchmarks'")
            return real_import(name, *args, **kwargs)

        stderr_buf = io.StringIO()
        with (
            patch("builtins.__import__", side_effect=_block_benchmarks),
            patch("sys.stderr", stderr_buf),
        ):
            rc = cli_main(["check"])

        self.assertEqual(rc, 2)
        self.assertIn("pyblitz bench", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
