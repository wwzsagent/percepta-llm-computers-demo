from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

from run_lp_morning_orchestrator import build_steps, run_pipeline, validate_report_paths


class _FakeResult:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_build_steps_order_and_count():
    steps = build_steps(python_exec="python")
    labels = [s[0] for s in steps]
    assert labels == [
        "LP toy benchmark",
        "LP scaling study",
        "LP cross-seed stability",
        "LP per-scale variance",
        "LP pre6am report",
        "LP report consistency",
    ]


def test_orchestrator_dry_run_executes_no_steps(tmp_path: Path):
    calls: list[list[str]] = []

    def fake_runner(*args, **kwargs):
        calls.append(kwargs.get("args", args[0]))
        return _FakeResult()

    code = run_pipeline(dry_run=True, runner=fake_runner)
    assert code == 0
    assert calls == []


def test_validate_report_paths_missing_and_present(tmp_path: Path):
    md = tmp_path / "x.md"
    summary = tmp_path / "x.summary.json"

    ok, msg = validate_report_paths(md, summary)
    assert ok is False
    assert "missing expected report artifact" in msg

    md.write_text("ok", encoding="utf-8")
    summary.write_text("{}", encoding="utf-8")
    ok2, _ = validate_report_paths(md, summary)
    assert ok2 is True


def test_orchestrator_fail_fast_stops_on_first_error(tmp_path: Path):
    md = tmp_path / "report.md"
    summary = tmp_path / "report.summary.json"
    calls = 0

    def fake_runner(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            return _FakeResult(returncode=1, stderr="boom")
        return _FakeResult(returncode=0, stdout="ok")

    code = run_pipeline(
        dry_run=False,
        runner=fake_runner,
        report_md=md,
        report_summary=summary,
    )
    assert code == 1
    assert calls == 2
