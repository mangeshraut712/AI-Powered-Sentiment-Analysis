"""Check scripts/verify_setup.py on a fresh checkout layout."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fresh_checkout(tmp_path):
    for name in ("src", "notebooks", "docs", "scripts"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def run_verify(cwd):
    return subprocess.run(
        [sys.executable, str(cwd / "scripts" / "verify_setup.py")],
        cwd=cwd, capture_output=True, text=True, timeout=120,
    )


def test_structure_check_creates_generated_directories(tmp_path):
    root = fresh_checkout(tmp_path)
    result = run_verify(root)

    assert "PASS - Project Structure" in result.stdout, result.stdout
    for rel in ("data/raw", "data/processed", "results/figures", "results/models", "results/metrics"):
        assert (root / rel).is_dir(), rel
    structure = result.stdout.split("Checking Project Structure", 1)[1].split("Checking Data Files", 1)[0]
    assert structure.count("docs/") == 1
    assert structure.count("results/metrics/") == 1


def test_missing_dataset_is_still_reported(tmp_path):
    root = fresh_checkout(tmp_path)
    result = run_verify(root)

    assert "FAIL - Data Files" in result.stdout
    assert result.returncode == 1
