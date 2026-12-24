"""Keep published fixtures, SVG claims, and docs/walkthrough.md doctests reproducible."""

from __future__ import annotations

import doctest
import json
from pathlib import Path

import pytest

from rlvr_qa_harness import audit_fault_matrix, load_rubric_matrix_spec
from rlvr_qa_harness.cli import EXIT_QA_FAILED, main

ROOT = Path(__file__).resolve().parents[1]
RUBRIC_FIXTURE = ROOT / "examples" / "billing_rubric.json"
GRADER_FIXTURE = ROOT / "examples" / "leaky_verifier"
SVG_DIAGRAM = ROOT / "docs" / "fault_matrix.svg"


def test_walkthrough_doctests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    result = doctest.testfile(
        str(ROOT / "docs" / "walkthrough.md"),
        module_relative=False,
        encoding="utf-8",
    )
    assert result.attempted > 0
    assert result.failed == 0


def test_billing_rubric_fixture_matches_svg_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert SVG_DIAGRAM.is_file()
    svg_text = SVG_DIAGRAM.read_text(encoding="utf-8")
    expected_labels = (
        "c1_parse",
        "c2_tax",
        "c3_total",
        "c4_margin",
        "c5_memo",
        "6.0 (3.0x)",
        "0.0 (blind)",
    )
    for label in expected_labels:
        assert label in svg_text

    raw = json.loads(RUBRIC_FIXTURE.read_text(encoding="utf-8"))
    criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(raw)
    report = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips, noop_verdicts=noop)
    assert report.golden_score == 10.0
    assert report.noop_score == 0.0
    assert report.matrix_rank == 3
    assert report.rank_deficiency == 2

    by_slip = {s.slip_id: s for s in report.slip_summaries}
    assert by_slip["s1_parse"].point_loss == 2.0
    assert by_slip["s2_tax"].point_loss == 6.0
    assert by_slip["s3_rounding"].point_loss == 4.0
    assert by_slip["s4_memo_stale"].point_loss == 0.0

    assert main(["rubric", str(RUBRIC_FIXTURE)]) == EXIT_QA_FAILED
    out = capsys.readouterr().out
    assert "Rubric QA [FAIL]: 5 criteria (10.00 pts), 4 slips, rank=3/5" in out
    assert "CASCADE_DOUBLE_CHARGE (s2_tax)" in out
    assert "BLIND_SPOT (s4_memo_stale)" in out
    assert "DEAD_CRITERION (c5_memo)" in out
    assert "DUPLICATE_CRITERION (c3_total,c4_margin)" in out


def test_leaky_verifier_fixture_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grader", str(GRADER_FIXTURE)]) == EXIT_QA_FAILED
    out = capsys.readouterr().out
    assert "Grader Isolation QA [FAIL]: scanned 1 file(s), findings=4" in out
    for code in (
        "IN_PROCESS_SOLVER_IMPORT",
        "DUCKTYPE_EQUALITY_ORACLE",
        "UNGUARDED_ARTIFACT_SYMLINK",
        "INNER_TIMEOUT_OVERFLOW",
    ):
        assert code in out
