"""End-to-end CLI tests for ``rlvr-qa`` subcommands and exit-code contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlvr_qa_harness.cli import EXIT_INPUT_ERROR, EXIT_OK, EXIT_QA_FAILED, main
from rlvr_qa_harness.xlsx_audit import build_minimal_xlsx


def test_cli_rubric_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_path = tmp_path / "clean_rubric.json"
    clean_path.write_text(
        json.dumps(
            {
                "criteria": [
                    {"id": "c1", "weight": 5},
                    {"id": "c2", "weight": 5},
                ],
                "golden": {"c1": True, "c2": True},
                "noop": {"c1": False, "c2": False},
                "slips": [
                    {"id": "s1", "root_criteria": ["c1"]},
                    {"id": "s2", "root_criteria": ["c2"]},
                ],
                "slip_verdicts": {
                    "s1": {"c1": False, "c2": True},
                    "s2": {"c1": True, "c2": False},
                },
            }
        ),
        encoding="utf-8",
    )
    assert main(["rubric", str(clean_path), "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["gate_passed"] is True

    flawed_path = tmp_path / "flawed_rubric.json"
    flawed_path.write_text(
        json.dumps(
            {
                "criteria": [{"id": "c1", "weight": 5}],
                "golden": {"c1": True},
                "slip_verdicts": {"blind_slip": {"c1": True}},
            }
        ),
        encoding="utf-8",
    )
    assert main(["rubric", str(flawed_path)]) == EXIT_QA_FAILED
    assert "BLIND_SPOT" in capsys.readouterr().out


def test_cli_xlsx_pass_and_hardcoded_fail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good_wb = build_minimal_xlsx(
        tmp_path / "good.xlsx",
        {
            "Model": {
                "A1": (100.0, None),
                "A2": (50.0, None),
                "B1": (150.0, "A1+A2"),
            }
        },
    )
    rc = main(["xlsx", str(good_wb), "-i", "Model!A1", "-o", "Model!B1", "--json"])
    assert rc == EXIT_OK
    assert json.loads(capsys.readouterr().out)["gate_passed"] is True

    bad_wb = build_minimal_xlsx(
        tmp_path / "bad.xlsx",
        {
            "Model": {
                "A1": (100.0, None),
                "B1": (150.0, None),
            }
        },
    )
    rc_bad = main(["xlsx", str(bad_wb), "-i", "Model!A1", "-o", "Model!B1"])
    assert rc_bad == EXIT_QA_FAILED
    assert "HARDCODED_OUTPUT" in capsys.readouterr().out


def test_cli_grader_and_cnf_and_input_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    digest_hex = "a3f0" * 16
    vuln_py = tmp_path / "test_vuln.py"
    vuln_py.write_text(
        "import hashlib\nfrom solution import solve\n"
        "def test_1():\n"
        f"    assert hashlib.sha256(str(solve()).encode()).hexdigest() == '{digest_hex}'\n",
        encoding="utf-8",
    )
    assert main(["grader", str(vuln_py)]) == EXIT_QA_FAILED
    out = capsys.readouterr().out
    assert "IN_PROCESS_SOLVER_IMPORT" in out
    assert "WEAK_HASH_ANSWER_ORACLE" in out

    cnf_path = tmp_path / "sat.cnf"
    cnf_path.write_text("p cnf 2 2\n1 2 0\n-1 2 0\n", encoding="utf-8")
    assert main(["cnf", str(cnf_path), "--json"]) == EXIT_OK
    cnf_data = json.loads(capsys.readouterr().out)
    assert cnf_data["status"] == "SAT"

    assert main(["cnf", str(cnf_path), "--fail-if-sat"]) == EXIT_QA_FAILED
    _ = capsys.readouterr()

    assert main(["--bad-flag"]) == EXIT_INPUT_ERROR
    assert "error:" in capsys.readouterr().err
