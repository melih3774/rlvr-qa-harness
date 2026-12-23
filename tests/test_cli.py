"""End-to-end CLI tests for ``rlvr-qa`` subcommands and exit-code contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlvr_qa_harness.cli import (
    EXIT_INPUT_ERROR,
    EXIT_OK,
    EXIT_QA_FAILED,
    _parse_dimacs_cnf,
    main,
)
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

    timeout_py = tmp_path / "test_timeout.py"
    timeout_py.write_text(
        "import subprocess\ndef test_t():\n    subprocess.run(['true'], timeout=300)\n",
        encoding="utf-8",
    )
    assert main(["grader", str(timeout_py), "--outer-timeout", "180"]) == EXIT_QA_FAILED
    assert "INNER_TIMEOUT_OVERFLOW" in capsys.readouterr().out

    cnf_path = tmp_path / "sat.cnf"
    cnf_path.write_text("p cnf 2 2\n1 2 0\n-1 2 0\n", encoding="utf-8")
    assert main(["cnf", str(cnf_path), "--json"]) == EXIT_OK
    cnf_data = json.loads(capsys.readouterr().out)
    assert cnf_data["status"] == "SAT"

    assert main(["cnf", str(cnf_path), "--fail-if-sat"]) == EXIT_QA_FAILED
    _ = capsys.readouterr()

    assert main(["--bad-flag"]) == EXIT_INPUT_ERROR
    assert "error:" in capsys.readouterr().err


def test_cli_dimacs_strict_parsing_var_count_and_budget_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    solver = _parse_dimacs_cnf("c test\np cnf 3 2\n1 -2 0\n2 3 0\n")
    assert solver.num_vars == 3

    no_header = tmp_path / "no_header.cnf"
    no_header.write_text("1 2 0\n", encoding="utf-8")
    assert main(["cnf", str(no_header)]) == EXIT_INPUT_ERROR
    _ = capsys.readouterr()

    unterminated = tmp_path / "unterminated.cnf"
    unterminated.write_text("p cnf 2 1\n1 2\n", encoding="utf-8")
    assert main(["cnf", str(unterminated)]) == EXIT_INPUT_ERROR
    _ = capsys.readouterr()

    bad_count = tmp_path / "bad_count.cnf"
    bad_count.write_text("p cnf 2 3\n1 2 0\n", encoding="utf-8")
    assert main(["cnf", str(bad_count)]) == EXIT_INPUT_ERROR
    _ = capsys.readouterr()

    # PHP(4, 3) requires nontrivial conflicts; --max-conflicts 1 forces BUDGET_EXCEEDED
    clauses: list[list[int]] = []
    for p in range(4):
        clauses.append([p * 3 + h + 1 for h in range(3)])
    for h in range(3):
        for p1 in range(4):
            for p2 in range(p1 + 1, 4):
                clauses.append([-(p1 * 3 + h + 1), -(p2 * 3 + h + 1)])
    php_lines = [f"p cnf 12 {len(clauses)}"] + [
        " ".join(str(x) for x in cl) + " 0" for cl in clauses
    ]
    php_path = tmp_path / "php43.cnf"
    php_path.write_text("\n".join(php_lines) + "\n", encoding="utf-8")

    assert main(["cnf", str(php_path), "--max-conflicts", "1"]) == EXIT_OK
    _ = capsys.readouterr()
    assert (
        main(["cnf", str(php_path), "--max-conflicts", "1", "--fail-on-budget"]) == EXIT_QA_FAILED
    )
    _ = capsys.readouterr()
    assert main(["cnf", str(php_path), "--max-conflicts", "1", "--fail-if-sat"]) == EXIT_QA_FAILED
    _ = capsys.readouterr()
