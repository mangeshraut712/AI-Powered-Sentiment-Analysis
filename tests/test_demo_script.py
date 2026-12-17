"""Regression tests for demo.py.

The demo printed "Web Application is serving at http://localhost:3000" without
checking anything, even when no server was running. It now tells the reader how
to start the web app instead.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_demo():
    return subprocess.run(
        [sys.executable, "demo.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_demo_does_not_claim_the_web_app_is_serving():
    result = run_demo()
    assert result.returncode == 0, result.stderr
    assert "is serving at" not in result.stdout
    assert "npm run dev" in result.stdout


def test_demo_source_has_no_placeholder_assignment():
    source = (REPO_ROOT / "demo.py").read_text(encoding="utf-8")
    assert "# placeholder" not in source
