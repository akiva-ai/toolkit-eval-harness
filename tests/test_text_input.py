"""Input and output text that is valid but unusual: separators, byte order marks, code pages."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from toolkit_eval_harness.cli import main
from toolkit_eval_harness.io import jsonl_lines
from toolkit_eval_harness.runner import run_suite
from toolkit_eval_harness.suite import read_suite_dir


def _write(tmp_path: Path, text: str, *, name: str = "s", encoding: str = "utf-8") -> list[str]:
    """A one-case suite whose expected answer and prediction are both *text*."""
    suite = tmp_path / "suite"
    suite.mkdir()
    preds = tmp_path / "preds.jsonl"
    files = {
        suite / "suite.json": {"name": name},
        suite / "cases.jsonl": {"id": "c1", "expected": text},
        preds: {"id": "c1", "prediction": text},
    }
    for path, obj in files.items():
        path.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding=encoding)
    return ["run", "--suite", str(suite), "--predictions", str(preds)]


@pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
def test_unicode_line_separators_do_not_end_a_jsonl_line(tmp_path: Path, char: str) -> None:
    _write(tmp_path, f"one{char}two")
    report = run_suite(
        suite=read_suite_dir(tmp_path / "suite"), predictions_path=tmp_path / "preds.jsonl"
    )
    assert report.cases[0]["passed"] is True


def test_jsonl_line_endings_and_numbers() -> None:
    assert jsonl_lines("\ufeffa\r\n\r\nb\rc") == [(1, "a\n"), (3, "b\n"), (4, "c")]


def test_byte_order_marks_are_accepted(tmp_path: Path) -> None:
    run = _write(tmp_path, "x", encoding="utf-8-sig")
    out = tmp_path / "report.json"
    assert main([*run, "--out", str(out)]) == 0
    out.write_text(out.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert main(["compare", "--baseline", str(out), "--candidate", str(out)]) == 0


def test_stdout_is_utf8_whatever_the_console_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redirected stdout on Windows is cp1252, which cannot hold this suite name."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert main(["--format", "table", *_write(tmp_path, "x", name="模型")]) == 0
    sys.stdout.flush()
    assert "Suite: 模型" in raw.getvalue().decode("utf-8")
