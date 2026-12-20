"""Commands of the Issue 8 Makefile targets: up waits, down keeps volumes, demo runs S0-S3.

Runs `make -n` (prints the commands, executes nothing) on the host where GNU Make and the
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


def commands(target, *assignments):
    done = subprocess.run([MAKE, "-n", target, "COMPOSE=dc", *assignments], cwd=ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def test_up_waits_for_healthy_services():
    assert commands("up") == ["dc up -d --wait"]


def test_down_keeps_volumes():
    assert commands("down") == ["dc down"]


def test_init_runs_s0_in_the_scheduler():
    assert commands("init") == ["dc exec -T scheduler python -m src.demo init"]


def test_demo_runs_s0_to_s3_in_order():
    assert commands("demo") == [
        "dc exec -T scheduler python -m src.demo init",
        "dc exec -T scheduler python -m src.demo s1",
        "dc exec -T scheduler python -m src.demo s2",
        "dc exec -T router python -m src.demo s3 --router-url http://localhost:5001",
        "dc exec -T router python -m src.demo summary",
    ]


def test_ab_analysis_of_the_demo_experiment():
    line = " ".join(commands("ab-analysis", "AB_DESIGN=data/demo/ab_design.json",
                             "AB_OUT=logs/ab-analysis/recheck"))
    assert "dc exec -T router python -m src.analysis" in line
    assert "--design data/demo/ab_design.json" in line and "--apply" not in line
