"""Keep published fixtures, SVG claims, and docs/walkthrough.md doctests reproducible."""

from __future__ import annotations

import doctest
import json
import tomllib
from pathlib import Path
from typing import get_args

import pytest

from rlvr_qa_harness import (
    HarnessVulnKind,
    TaskIssueKind,
    __version__,
    audit_fault_matrix,
    load_rubric_matrix_spec,
)
from rlvr_qa_harness.cli import EXIT_QA_FAILED, main

ROOT = Path(__file__).resolve().parents[1]
RUBRIC_FIXTURE = ROOT / "examples" / "billing_rubric.json"
GRADER_FIXTURE = ROOT / "examples" / "leaky_verifier"
TASK_FIXTURE = ROOT / "examples" / "leaky_harbor_task"
PYPROJECT_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
    "version"
]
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


def test_leaky_harbor_task_fixture_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["task", str(TASK_FIXTURE)]) == EXIT_QA_FAILED
    out = capsys.readouterr().out
    assert "Task Bundle QA [FAIL]: scanned 1 task(s), failed=1, errors=6, warnings=2" in out
    assert "leaky_harbor_task [FAIL]: mode=shared, files=4, findings=8" in out
    for located in (
        "ENV_SECRET_EXPOSED_TO_AGENT (Dockerfile:3)",
        "DOCKERFILE_ORACLE_OR_TEST_LEAK (Dockerfile:5)",
        "AGENT_WORKDIR_IMPORT_HIJACK (tests/test.sh:4)",
        "EXIT_STATUS_MASKED (tests/test.sh:4)",
        "TIMEOUT_BUDGET_MISMATCH (tests/test.sh:4)",
        "REWARD_CHANNEL_UNSAFE (tests/test.sh:4)",
        "UNGUARDED_ARTIFACT_SYMLINK (tests/test_outputs.py:11)",
        "UNSAFE_CANDIDATE_DESERIALIZATION (tests/test_outputs.py:11)",
    ):
        assert located in out

    assert main(["task", str(ROOT / "examples"), "--dataset", "--json"]) == EXIT_QA_FAILED
    payload = json.loads(capsys.readouterr().out)
    assert [t["task"] for t in payload["tasks"]] == ["leaky_harbor_task", "leaky_verifier"]
    assert payload["tool_version"] == __version__ == PYPROJECT_VERSION


def test_readme_rule_counts_match_the_code() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(get_args(HarnessVulnKind)) == 13
    assert "thirteen static rules" in readme
    assert len(get_args(TaskIssueKind)) == 8
    assert "plus eight that cross" in readme
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## {__version__}" in changelog
    for kind in (*get_args(TaskIssueKind), *get_args(HarnessVulnKind)[9:]):
        assert kind in changelog
