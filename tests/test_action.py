"""The compare step of ``action.yml``, run with bash as GitHub runs it.

``.github/workflows/action-selftest.yml`` covers the action end to end; this covers its
outputs when the gate itself cannot run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason="needs a POSIX bash"
)
def test_outputs_come_from_this_run_not_an_earlier_one(tmp_path: Path) -> None:
    step = (ROOT / "action.yml").read_text(encoding="utf-8").split("id: compare\n")[1]
    script = textwrap.dedent(step.split("      run: |\n")[1].split("    - name:")[0])
    shim = tmp_path / "toolkit-eval"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m toolkit_eval_harness "$@"\n')
    shim.chmod(0o755)
    for name, score in (("good", 1.0), ("bad", 0.0)):
        cases = [{"id": "c1", "score": score, "passed": score == 1.0}]
        report = {"suite": {}, "summary": {"score": score}, "cases": cases}
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")

    def gate(candidate: str) -> tuple[list[str], str]:
        out, page = tmp_path / "outputs", tmp_path / "page.md"
        out.write_text("")
        page.write_text("")
        env = {
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(ROOT / "src"),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(out),
            "GITHUB_STEP_SUMMARY": str(page),
            "BASELINE": "good.json",
            "CANDIDATE": candidate,
            "MAX_PCT": "2",
            "CONFIDENCE": "0.95",
            "ITERATIONS": "100",
            "SEED": "0",
            "MAX_NEW": "",
            "METHOD": "bootstrap",
            "ALLOW_MISMATCH": "false",
            "OUT": "eval-compare.json",
        }
        subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, env=env, check=True)
        return out.read_text().splitlines()[:2], page.read_text()

    assert gate("bad.json")[0] == ["exit-code=1", "verdict=fail"]
    assert gate("good.json")[0] == ["exit-code=0", "verdict=pass"]
    # Nothing is written for a missing input, so the passing files are still there.
    outputs, page = gate("missing.json")
    assert outputs == ["exit-code=2", "verdict=error"]
    assert "Eval gate error" in page
    assert "passed" not in page
