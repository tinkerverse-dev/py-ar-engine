"""CLI smoke check verifying AR PNG output."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestArCliDemo(unittest.TestCase):
    def test_cli_exports_png(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ar.png"
            proc = subprocess.run(
                [sys.executable, "-m", "ar_engine.cli", "--out", str(out)],
                cwd=root,
                env={"PYTHONPATH": str(root / "src")},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
