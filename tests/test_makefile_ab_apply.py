"""`make ab-analysis` passes --apply only for AB_APPLY=1 (Issue 7, review finding I7-02).

Runs `make -n` (prints the command, executes nothing) on the host where GNU Make and the
Makefile are available; the stand containers have neither, so there the test is skipped.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")

pytestmark = pytest.mark.skipif(not MAKE or not (ROOT / "Makefile").exists(),
                                reason="GNU Make and the Makefile are needed (host check)")


def dry_run(*assignments):
    return subprocess.run([MAKE, "-n", "ab-analysis", *assignments], cwd=ROOT,
                          capture_output=True, text=True)


@pytest.mark.parametrize("assignments", [(), ("AB_APPLY=",), ("AB_APPLY=0",),
                                         ("AB_APPLY=false",)])
def test_compute_only_without_explicit_one(assignments):
    done = dry_run(*assignments)
    assert done.returncode == 0, done.stderr
    assert "python -m src.analysis" in done.stdout and "--apply" not in done.stdout


def test_one_enables_apply():
    done = dry_run("AB_APPLY=1")
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("--apply") == 1


@pytest.mark.parametrize("value", ["yes", "true", "2", "FALSE", "1 1", "0 1"])
def test_other_values_are_refused_before_any_command(value):
    done = dry_run(f"AB_APPLY={value}")
    assert done.returncode != 0
    assert "AB_APPLY must be 1" in done.stderr and "src.analysis" not in done.stdout
