"""Command-line interface for ``rlvr-qa`` rubric, workbook, grader, task, and SAT checks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NoReturn, get_args

from . import __version__
from ._suppress import normalize_rule_ids
from .rubric import (
    FindingSeverity,
    RubricIssueKind,
    audit_fault_matrix,
    load_rubric_matrix_spec,
    loads_rubric_json,
)
from .sandbox_probe import DEFAULT_CANDIDATE_MODULES, HarnessVulnKind, audit_grader_path
from .shortcut import MiniCDCL
from .task_bundle import TaskIssueKind, audit_task_dataset
from .xlsx_audit import RecalcBackend, audit_workbook

EXIT_OK: int = 0
EXIT_INPUT_ERROR: int = 1
EXIT_QA_FAILED: int = 2

TASK_JSON_SCHEMA_VERSION: str = "1.0"

_KNOWN_RULE_IDS: frozenset[str] = frozenset(
    (*get_args(RubricIssueKind), *get_args(HarnessVulnKind), *get_args(TaskIssueKind))
)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``rlvr-qa`` CLI."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (None, 0) else EXIT_INPUT_ERROR
    except _CliArgumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    try:
        if args.command == "rubric":
            return _cmd_rubric(args)
        if args.command == "xlsx":
            return _cmd_xlsx(args)
        if args.command == "grader":
            return _cmd_grader(args)
        if args.command == "task":
            return _cmd_task(args)
        if args.command == "cnf":
            return _cmd_cnf(args)
        raise _CliArgumentError(f"unknown subcommand: {args.command!r}")
    except (
        _CliArgumentError,
        FileNotFoundError,
        KeyError,
        OSError,
        SyntaxError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR


def _cmd_rubric(args: argparse.Namespace) -> int:
    ignore = _ignore_rules(args)
    raw = loads_rubric_json(Path(args.matrix_json).read_text(encoding="utf-8"))
    criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(raw)
    report = audit_fault_matrix(
        criteria,
        golden,
        slip_verdicts,
        slips=slips,
        noop_verdicts=noop,
        max_noop_ratio=args.max_noop_ratio,
        max_cascade_multiplier=args.max_cascade_multiplier,
        ignore_rules=ignore,
    )
    gate_ok = _check_gate(
        [f.severity for f in report.findings],
        strict_warnings=bool(args.strict_warnings),
    )
    if args.as_json:
        payload = report.to_dict()
        payload["gate_passed"] = gate_ok
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if gate_ok else "FAIL"
        print(
            f"Rubric QA [{status}]: {report.criterion_count} criteria "
            f"({report.total_weight:.2f} pts), {report.slip_count} slips, "
            f"rank={report.matrix_rank}/{report.criterion_count}"
        )
        for f in report.findings:
            print(f"  [{f.severity}] {f.kind} ({f.subject}): {f.message}")
    return EXIT_OK if gate_ok else EXIT_QA_FAILED


def _cmd_xlsx(args: argparse.Namespace) -> int:
    backend_val: RecalcBackend = args.backend
    report = audit_workbook(
        args.workbook,
        graded_outputs=tuple(args.outputs or ()),
        mutable_inputs=tuple(args.inputs or ()),
        backend=backend_val,
        cache_tolerance=float(args.tolerance),
        require_input_coupling=not bool(args.no_coupling_check),
    )
    gate_ok = _check_gate(
        [f.severity for f in report.findings],
        strict_warnings=bool(args.strict_warnings),
    )
    if args.as_json:
        payload = report.to_dict()
        payload["gate_passed"] = gate_ok
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if gate_ok else "FAIL"
        print(
            f"Workbook QA [{status}]: sheets={list(report.sheet_names)}, "
            f"formulas={report.formula_cells}/{report.total_cells}, "
            f"backend={report.recalc_backend_used}"
        )
        for f in report.findings:
            print(f"  [{f.severity}] {f.kind} ({f.cell_ref}): {f.message}")
    return EXIT_OK if gate_ok else EXIT_QA_FAILED


def _cmd_grader(args: argparse.Namespace) -> int:
    mods = tuple(args.candidate_modules) if args.candidate_modules else DEFAULT_CANDIDATE_MODULES
    outer_t = float(args.outer_timeout) if args.outer_timeout is not None else None
    report = audit_grader_path(
        args.target,
        candidate_modules=mods,
        outer_timeout_s=outer_t,
        ignore_rules=_ignore_rules(args),
    )
    gate_ok = _check_gate(
        [f.severity for f in report.findings],
        strict_warnings=bool(args.strict_warnings),
    )
    if args.as_json:
        payload = report.to_dict()
        payload["gate_passed"] = gate_ok
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if gate_ok else "FAIL"
        print(
            f"Grader Isolation QA [{status}]: scanned {report.files_scanned} file(s), "
            f"findings={len(report.findings)}"
        )
        for f in report.findings:
            print(f"  [{f.severity}] {f.kind} ({f.file}:{f.line}): {f.message}")
    return EXIT_OK if gate_ok else EXIT_QA_FAILED


def _cmd_task(args: argparse.Namespace) -> int:
    mods = tuple(args.candidate_modules) if args.candidate_modules else DEFAULT_CANDIDATE_MODULES
    outer_t = float(args.outer_timeout) if args.outer_timeout is not None else None
    strict = bool(args.strict_warnings)
    report = audit_task_dataset(
        args.target,
        dataset_mode=bool(args.dataset),
        candidate_modules=mods,
        outer_timeout_s=outer_t,
        ignore_rules=_ignore_rules(args),
    )
    task_gates = [
        _check_gate([f.severity for f in task.findings], strict_warnings=strict)
        for task in report.tasks
    ]
    gate_ok = all(task_gates)
    summary = report.summary()
    summary["tasks_failed"] = task_gates.count(False)
    if args.as_json:
        tasks: list[dict[str, Any]] = []
        for task, task_ok in zip(report.tasks, task_gates, strict=True):
            entry = task.to_dict()
            entry["gate_passed"] = task_ok
            tasks.append(entry)
        payload: dict[str, Any] = {
            "schema_version": TASK_JSON_SCHEMA_VERSION,
            "tool_version": __version__,
            "command": "task",
            "target": report.target,
            "passed": report.passed,
            "gate_passed": gate_ok,
            "summary": summary,
            "tasks": tasks,
        }
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if gate_ok else "FAIL"
        print(
            f"Task Bundle QA [{status}]: scanned {summary['tasks_scanned']} task(s), "
            f"failed={summary['tasks_failed']}, errors={summary['errors']}, "
            f"warnings={summary['warnings']}"
        )
        for task, task_ok in zip(report.tasks, task_gates, strict=True):
            partial = sorted(k for k, v in task.coverage.items() if v == "partial")
            note = f", partial={','.join(partial)}" if partial else ""
            print(
                f"  {task.task} [{'PASS' if task_ok else 'FAIL'}]: "
                f"mode={task.context.verifier_mode}, files={task.files_scanned}, "
                f"findings={len(task.findings)}{note}"
            )
            for f in task.findings:
                where = f"{f.file}:{f.line}" if f.line else f.file
                print(f"    [{f.severity}] {f.kind} ({where}): {f.message}")
    return EXIT_OK if gate_ok else EXIT_QA_FAILED


def _ignore_rules(args: argparse.Namespace) -> tuple[str, ...]:
    rules = normalize_rule_ids(args.ignore or ())
    unknown = sorted(rules - _KNOWN_RULE_IDS)
    if unknown:
        raise _CliArgumentError(f"unknown rule ID for --ignore: {', '.join(unknown)}")
    return tuple(sorted(rules))


def _cmd_cnf(args: argparse.Namespace) -> int:
    text = Path(args.dimacs_path).read_text(encoding="utf-8")
    solver = _parse_dimacs_cnf(text)
    result = solver.solve(
        max_conflicts=int(args.max_conflicts),
        time_limit_s=float(args.time_limit),
    )
    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(
            f"CDCL [{result.status}]: conflicts={result.conflicts}, "
            f"propagations={result.propagations}, elapsed={result.elapsed_s:.4f}s"
        )
    if args.fail_if_sat and result.status in ("SAT", "BUDGET_EXCEEDED"):
        return EXIT_QA_FAILED
    if args.fail_on_budget and result.status == "BUDGET_EXCEEDED":
        return EXIT_QA_FAILED
    return EXIT_OK


class _CliArgumentError(Exception):
    """Raised on CLI argument parsing errors so exit code 1 is used instead of 2."""


class _CleanArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _CliArgumentError(message)


def _finite_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


def _non_negative_float(text: str) -> float:
    value = _finite_float(text)
    if value < 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text!r}")
    return value


def _positive_float(text: str) -> float:
    value = _finite_float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text!r}")
    return value


def _non_negative_threshold(text: str) -> Decimal:
    """Parse a rubric threshold exactly, so digits beyond float precision still count."""
    _non_negative_float(text)
    try:
        return Decimal(text.strip())
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from None


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text!r}")
    return value


def _check_gate(severities: Sequence[FindingSeverity], *, strict_warnings: bool) -> bool:
    if any(sev == "ERROR" for sev in severities):
        return False
    return not (strict_warnings and any(sev == "WARNING" for sev in severities))


def _parse_dimacs_cnf(text: str) -> MiniCDCL:
    header_seen = False
    declared_vars = 0
    declared_clauses = 0
    clauses: list[list[int]] = []
    cur: list[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("c", "%")):
            continue
        if line.startswith("p"):
            if header_seen:
                raise ValueError("duplicate DIMACS header line")
            parts = line.split()
            if len(parts) != 4 or parts[1] != "cnf":
                raise ValueError(f"invalid DIMACS header: {line!r}")
            declared_vars = int(parts[2])
            declared_clauses = int(parts[3])
            if declared_vars < 0 or declared_clauses < 0:
                raise ValueError("DIMACS variable and clause counts must be non-negative")
            header_seen = True
            continue
        if not header_seen:
            raise ValueError("DIMACS clauses appeared before 'p cnf <vars> <clauses>' header")
        for tok in line.split():
            lit = int(tok)
            if lit == 0:
                clauses.append(cur)
                cur = []
            else:
                if abs(lit) > declared_vars:
                    raise ValueError(
                        f"DIMACS literal {lit} exceeds declared variable count {declared_vars}"
                    )
                cur.append(lit)
    if not header_seen:
        raise ValueError("missing DIMACS 'p cnf <vars> <clauses>' header")
    if cur:
        raise ValueError("unterminated final DIMACS clause (missing trailing 0)")
    if len(clauses) != declared_clauses:
        raise ValueError(f"DIMACS declared {declared_clauses} clauses, parsed {len(clauses)}")
    solver = MiniCDCL(declared_vars)
    for cl in clauses:
        solver.add_clause(cl)
    return solver


def _build_parser() -> _CleanArgumentParser:
    parser = _CleanArgumentParser(
        prog="rlvr-qa",
        description="Quality-assurance and anti-shortcut checks for RLVR tasks and rubrics.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rub = sub.add_parser("rubric", help="Audit a JSON rubric [slip x criterion] fault matrix.")
    p_rub.add_argument("matrix_json", help="Path to rubric fault-matrix JSON file.")
    p_rub.add_argument("--max-noop-ratio", type=_non_negative_threshold, default=0.20)
    p_rub.add_argument("--max-cascade-multiplier", type=_non_negative_threshold, default=2.0)
    _add_ignore_argument(p_rub)
    p_rub.add_argument("--strict-warnings", action="store_true")
    p_rub.add_argument("--json", dest="as_json", action="store_true")

    p_xlsx = sub.add_parser("xlsx", help="Audit an OpenXML .xlsx workbook and formula graph.")
    p_xlsx.add_argument("workbook", help="Path to .xlsx file.")
    p_xlsx.add_argument("-o", "--output", dest="outputs", action="append", default=None)
    p_xlsx.add_argument("-i", "--input", dest="inputs", action="append", default=None)
    p_xlsx.add_argument(
        "--backend",
        choices=("auto", "builtin", "libreoffice"),
        default="auto",
    )
    p_xlsx.add_argument("--tolerance", type=_non_negative_float, default=1e-6)
    p_xlsx.add_argument("--no-coupling-check", action="store_true")
    p_xlsx.add_argument("--strict-warnings", action="store_true")
    p_xlsx.add_argument("--json", dest="as_json", action="store_true")

    p_grd = sub.add_parser("grader", help="Scan Python grading scripts for isolation flaws.")
    p_grd.add_argument("target", help="Path to grader .py file or test directory.")
    p_grd.add_argument("-m", "--candidate-module", dest="candidate_modules", action="append")
    p_grd.add_argument(
        "--outer-timeout",
        type=_positive_float,
        default=None,
        help="Outer container/supervisor verifier timeout in seconds.",
    )
    _add_ignore_argument(p_grd)
    p_grd.add_argument("--strict-warnings", action="store_true")
    p_grd.add_argument("--json", dest="as_json", action="store_true")

    p_task = sub.add_parser(
        "task",
        help="Audit a task bundle (task.toml, Dockerfile, tests/test.sh, tests/*.py).",
    )
    p_task.add_argument("target", help="Path to one task directory or a dataset of tasks.")
    p_task.add_argument(
        "--dataset",
        action="store_true",
        help="Treat target as a dataset and audit every task.toml one or two levels below it.",
    )
    p_task.add_argument("-m", "--candidate-module", dest="candidate_modules", action="append")
    p_task.add_argument(
        "--outer-timeout",
        type=_positive_float,
        default=None,
        help="Override [verifier].timeout_sec from task.toml, in seconds.",
    )
    _add_ignore_argument(p_task)
    p_task.add_argument("--strict-warnings", action="store_true")
    p_task.add_argument("--json", dest="as_json", action="store_true")

    p_cnf = sub.add_parser("cnf", help="Solve a DIMACS CNF instance with MiniCDCL.")
    p_cnf.add_argument("dimacs_path", help="Path to DIMACS .cnf file.")
    p_cnf.add_argument("--max-conflicts", type=_non_negative_int, default=20_000)
    p_cnf.add_argument("--time-limit", type=_positive_float, default=2.0)
    p_cnf.add_argument("--fail-if-sat", action="store_true")
    p_cnf.add_argument("--fail-on-budget", action="store_true")
    p_cnf.add_argument("--json", dest="as_json", action="store_true")

    return parser


def _add_ignore_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ignore",
        action="append",
        metavar="RULE_ID",
        default=None,
        help="Drop findings of this rule. Repeatable.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
