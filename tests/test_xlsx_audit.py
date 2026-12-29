"""Verification suite for the zero-dependency OpenXML ``.xlsx`` formula-graph auditor."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from rlvr_qa_harness import xlsx_audit
from rlvr_qa_harness.xlsx_audit import (
    CellValue,
    InputPerturbation,
    WorkbookAuditReport,
    XlsxSecurityError,
    audit_workbook,
    build_minimal_xlsx,
    load_xlsx_cells,
    mutate_xlsx_inputs,
)


def test_clean_multisheet_financial_workbook_passes_with_sensitivity(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "clean_financial.xlsx",
        {
            "Inputs": {
                "A2": ("Unit Price", None),
                "B2": (50.0, None),
                "A3": ("Volume", None),
                "B3": (12.0, None),
                "B4": (True, None),
            },
            "Calc": {
                "C2": (62.0, "Inputs!B2 + Inputs!B3"),
                "C3": (100.0, "Inputs!$B$2 * 2"),
                "C4": (36.0, "Inputs!B3 * 3"),
                "C5": (20.0, "AVERAGE(C2:C4) - 46"),
            },
            "Summary": {
                "B4": (
                    250.7,
                    "ROUND(IF(SUM(Calc!C2:C5)>100, SUM(Calc!C2:C5)*1.15, 0), 2)",
                ),
                "B5": (100.0, "MAX(Calc!C2:C5) - MIN(Calc!C2:C5) + 20"),
            },
        },
    )

    cells = load_xlsx_cells(wb_path)
    assert cells["Inputs!A2"].cached_value == "Unit Price"
    assert cells["Inputs!A2"].data_type == "s"
    assert cells["Inputs!B4"].cached_value is True
    assert cells["Summary!B4"].cached_value == pytest.approx(250.7)

    report = audit_workbook(
        wb_path,
        graded_outputs=("Summary!B4", "Summary!B5"),
        mutable_inputs=("Inputs!B2", "Inputs!B3"),
        backend="builtin",
    )

    assert report.passed is True
    assert report.findings == ()
    assert report.sheet_names == ("Inputs", "Calc", "Summary")
    assert report.formula_cells == 6
    assert report.recalc_backend_used == "builtin"
    assert len(report.mutation_outcomes) == 2
    assert all("Summary!B4" in m.changed_outputs for m in report.mutation_outcomes)

    payload = report.to_dict()
    assert payload["passed"] is True
    assert payload["sheet_names"] == ["Inputs", "Calc", "Summary"]


def test_quoted_sheet_names_and_extended_builtin_functions(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "quoted_sheets.xlsx",
        {
            "Raw Data": {
                "A1": ("North", None),
                "A2": ("South", None),
                "A3": ("North", None),
                "B1": (120.0, None),
                "B2": (80.0, None),
                "B3": (150.0, None),
                "C1": (True, None),
                "C2": (False, None),
            },
            "Revenue Summary": {
                "D10": (
                    270.0,
                    "IF(AND(NOT('Raw Data'!C2), OR('Raw Data'!C1, FALSE)), "
                    "SUMIF('Raw Data'!A1:A3, \"North\", 'Raw Data'!B1:B3), 0)",
                ),
                "D11": (
                    4.0,
                    "COUNT('Raw Data'!B1:B3) + MAXA('Raw Data'!C1:C2) + MINA('Raw Data'!C1:C2)",
                ),
                "D12": (25.0, "ABS(-25) + 0"),
            },
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("'Revenue Summary'!$D$10",),
        mutable_inputs=("'Raw Data'!B1",),
        backend="builtin",
    )

    assert report.passed is True
    assert report.findings == ()
    assert report.graded_outputs == ("Revenue Summary!D10",)
    assert report.mutation_outcomes[0].changed_outputs == ("Revenue Summary!D10",)


def test_hardcoded_output_cell_triggers_error(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "hardcoded.xlsx",
        {
            "Inputs": {"B2": (100.0, None)},
            "Summary": {"B4": (53042.0, None)},
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Summary!B4",),
        mutable_inputs=("Inputs!B2",),
        backend="builtin",
    )

    assert report.passed is False
    kinds = [f.kind for f in report.findings]
    assert kinds == ["HARDCODED_OUTPUT"]
    assert report.findings[0].cell_ref == "Summary!B4"
    assert report.findings[0].severity == "ERROR"


def test_disconnected_output_respects_require_input_coupling(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "disconnected.xlsx",
        {
            "Inputs": {"B2": (25.0, None)},
            "Summary": {"B4": (300.0, "100 + 200")},
        },
    )

    strict_report = audit_workbook(
        wb_path,
        graded_outputs=("Summary!B4",),
        mutable_inputs=("Inputs!B2",),
        backend="builtin",
        require_input_coupling=True,
    )
    assert strict_report.passed is False
    assert any(
        f.kind == "DISCONNECTED_OUTPUT" and f.severity == "ERROR" for f in strict_report.findings
    )

    warn_report = audit_workbook(
        wb_path,
        graded_outputs=("Summary!B4",),
        mutable_inputs=("Inputs!B2",),
        backend="builtin",
        require_input_coupling=False,
    )
    assert warn_report.passed is True
    assert [f.kind for f in warn_report.findings] == ["DISCONNECTED_OUTPUT"]
    assert warn_report.findings[0].severity == "WARNING"


def test_stale_cached_value_detected(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "stale_cache.xlsx",
        {
            "Sheet1": {
                "A1": (10.0, None),
                "A2": (20.0, None),
                "A3": (999.0, "A1+A2"),
            }
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!A3",),
        mutable_inputs=("Sheet1!A1",),
        backend="builtin",
    )

    assert report.passed is False
    stale = [f for f in report.findings if f.kind == "STALE_CACHED_VALUE"]
    assert len(stale) == 1
    assert stale[0].cell_ref == "Sheet1!A3"
    assert stale[0].details["cached_value"] == 999.0
    assert stale[0].details["recalculated_value"] == pytest.approx(30.0)


def test_dead_if_branch_triggers_insensitive_output(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "dead_branch.xlsx",
        {
            "Inputs": {"B2": (40.0, None)},
            "Summary": {"B4": (500.0, "IF(1=1, 500, Inputs!B2)")},
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Summary!B4",),
        mutable_inputs=("Inputs!B2",),
        backend="builtin",
    )

    assert report.passed is False
    assert [f.kind for f in report.findings] == ["INSENSITIVE_OUTPUT"]
    assert report.findings[0].cell_ref == "Summary!B4"
    assert report.mutation_outcomes[0].unchanged_outputs == ("Summary!B4",)


def test_circular_dependency_detected_without_infinite_loop(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "cycle.xlsx",
        {
            "Sheet1": {
                "A1": (1.0, "B1 + 1"),
                "B1": (2.0, "A1 + 1"),
                "C1": (4.0, "A1 * 2"),
            }
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!C1",),
        backend="builtin",
    )

    assert report.passed is False
    cyc = [f for f in report.findings if f.kind == "CIRCULAR_DEPENDENCY"]
    assert len(cyc) == 1
    assert cyc[0].details["cycle"] == ["Sheet1!A1", "Sheet1!B1", "Sheet1!A1"]


def test_volatile_formula_severity_and_error_cells(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "volatile_and_err.xlsx",
        {
            "Sheet1": {
                "A1": (0.42, "RAND()"),
                "A2": (42.0, "A1 * 100"),
                "B1": (0.15, "TODAY()"),
                "C1": ("#DIV/0!", "1/0"),
            }
        },
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!A2",),
        backend="builtin",
    )

    assert report.passed is False
    vol_by_ref = {f.cell_ref: f for f in report.findings if f.kind == "VOLATILE_FORMULA"}
    assert vol_by_ref["Sheet1!A1"].severity == "ERROR"
    assert vol_by_ref["Sheet1!B1"].severity == "WARNING"

    err_findings = [f for f in report.findings if f.kind == "FORMULA_ERROR_CELL"]
    assert len(err_findings) == 1
    assert err_findings[0].cell_ref == "Sheet1!C1"


def test_missing_libreoffice_binary_emits_recalc_backend_error(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "lo_missing.xlsx",
        {"Sheet1": {"A1": (10.0, None), "A2": (20.0, "A1 * 2")}},
    )

    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!A2",),
        mutable_inputs=("Sheet1!A1",),
        backend="libreoffice",
        soffice_path="definitely_missing_soffice_executable_xyz",
    )

    assert report.passed is False
    assert report.recalc_backend_used == "none"
    assert any(f.kind == "RECALC_BACKEND_ERROR" for f in report.findings)


def test_zipslip_and_decompression_bomb_caught_as_security_archive_error(tmp_path: Path) -> None:
    base_path = build_minimal_xlsx(
        tmp_path / "clean_base.xlsx",
        {"Sheet1": {"A1": (1.0, None)}},
    )

    zipslip_path = tmp_path / "zipslip.xlsx"
    with (
        zipfile.ZipFile(base_path, "r") as src_zf,
        zipfile.ZipFile(zipslip_path, "w") as dst_zf,
    ):
        for info in src_zf.infolist():
            dst_zf.writestr(info.filename, src_zf.read(info.filename))
        dst_zf.writestr("../evil.xml", b"<evil/>")

    with pytest.raises(XlsxSecurityError, match="SECURITY_ARCHIVE_ERROR"):
        load_xlsx_cells(zipslip_path)

    slip_report = audit_workbook(zipslip_path, backend="builtin")
    assert slip_report.passed is False
    assert [f.kind for f in slip_report.findings] == ["SECURITY_ARCHIVE_ERROR"]

    bomb_report = audit_workbook(base_path, backend="builtin", max_uncompressed_bytes=128)
    assert bomb_report.passed is False
    assert [f.kind for f in bomb_report.findings] == ["SECURITY_ARCHIVE_ERROR"]

    dtd_path = tmp_path / "xml_entity_bomb.xlsx"
    with (
        zipfile.ZipFile(base_path, "r") as src_zf,
        zipfile.ZipFile(dtd_path, "w") as dst_zf,
    ):
        for info in src_zf.infolist():
            if info.filename == "xl/workbook.xml":
                malicious = b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "x">]><workbook/>'
                dst_zf.writestr(info.filename, malicious)
            else:
                dst_zf.writestr(info.filename, src_zf.read(info.filename))

    dtd_report = audit_workbook(dtd_path, backend="builtin")
    assert dtd_report.passed is False
    assert [f.kind for f in dtd_report.findings] == ["SECURITY_ARCHIVE_ERROR"]


def test_mutate_xlsx_inputs_and_shared_formula_expansion(tmp_path: Path) -> None:
    src_path = build_minimal_xlsx(
        tmp_path / "shared_src.xlsx",
        {"Sheet1": {"A1": (10.0, None), "A2": (20.0, None), "B1": (30.0, "A1*3")}},
    )
    mut_path = tmp_path / "mutated.xlsx"
    applied = mutate_xlsx_inputs(
        src_path,
        mut_path,
        perturbations=(
            InputPerturbation(cell_ref="Sheet1!A1", delta=5.0),
            InputPerturbation(cell_ref="Sheet1!A5", new_value=42.0),
        ),
        strip_dependent_caches=True,
    )

    assert applied["Sheet1!A1"] == (10.0, 15.0)
    assert applied["Sheet1!A5"] == (None, 42.0)

    reloaded = load_xlsx_cells(mut_path)
    assert reloaded["Sheet1!A1"].cached_value == pytest.approx(15.0)
    assert reloaded["Sheet1!A5"].cached_value == pytest.approx(42.0)
    assert reloaded["Sheet1!B1"].cached_value is None
    assert reloaded["Sheet1!B1"].formula == "A1*3"

    # Inject a shared formula master + follower to verify OpenXML shared-formula shifting
    shared_path = tmp_path / "shared_formula.xlsx"
    shared_ws = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<sheetData>"
        b'<row r="1"><c r="A1"><v>5</v></c><c r="B1"><v>10</v></c>'
        b'<c r="C1"><f t="shared" ref="C1:C2" si="0">$A$1 + B1</f><v>15</v></c></row>'
        b'<row r="2"><c r="B2"><v>25</v></c>'
        b'<c r="C2"><f t="shared" si="0"/><v>30</v></c></row>'
        b"</sheetData></worksheet>"
    )
    with (
        zipfile.ZipFile(src_path, "r") as zf_in,
        zipfile.ZipFile(shared_path, "w") as zf_out,
    ):
        for info in zf_in.infolist():
            if info.filename == "xl/worksheets/sheet1.xml":
                zf_out.writestr(info.filename, shared_ws)
            else:
                zf_out.writestr(info.filename, zf_in.read(info.filename))

    shared_report = audit_workbook(
        shared_path,
        graded_outputs=("Sheet1!C2",),
        mutable_inputs=("Sheet1!A1", "Sheet1!B2"),
        backend="builtin",
    )
    assert shared_report.passed is True
    assert shared_report.findings == ()


def test_far_corner_range_expansion_dos_caught_cleanly(tmp_path: Path) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "far_corner_range.xlsx",
        {
            "Sheet1": {
                "A1": (1.0, None),
                "XFD1048576": (2.0, None),
                "B1": (3.0, "SUM(A1:XFD1048576)"),
            }
        },
    )
    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!B1",),
        backend="builtin",
    )
    assert report.passed is False
    assert [f.kind for f in report.findings] == ["SECURITY_ARCHIVE_ERROR"]


def test_deep_1500_cell_formula_chain_traverses_iteratively(tmp_path: Path) -> None:
    chain_cells: dict[str, tuple[float | int | str | bool | None, str | None]] = {"A1": (1.0, None)}
    for row in range(2, 1501):
        chain_cells[f"A{row}"] = (float(row), f"A{row - 1} + 1")

    wb_path = build_minimal_xlsx(
        tmp_path / "deep_chain_1500.xlsx",
        {"Sheet1": chain_cells},
    )
    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!A1500",),
        mutable_inputs=("Sheet1!A1",),
        backend="builtin",
    )
    assert report.passed is True
    assert report.findings == ()
    assert report.formula_cells == 1499
    assert report.mutation_outcomes[0].changed_outputs == ("Sheet1!A1500",)


def _audit_output(
    tmp_path: Path,
    formula: str,
    cached: CellValue,
    *,
    extra: dict[str, tuple[CellValue, str | None]] | None = None,
    inputs: tuple[str, ...] = ("Sheet1!A1",),
    values: tuple[CellValue, ...] = (),
) -> WorkbookAuditReport:
    """Audit graded output ``B1`` over inputs ``A1=10`` and ``A2=5`` with the builtin backend."""
    wb_path = build_minimal_xlsx(
        tmp_path / "output.xlsx",
        {
            "Sheet1": {
                "A1": (10.0, None),
                "A2": (5.0, None),
                "B1": (cached, formula),
                **(extra or {}),
            }
        },
    )
    return audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!B1",),
        mutable_inputs=inputs,
        perturbations=tuple(InputPerturbation("Sheet1!A1", new_value=v) for v in values),
        backend="builtin",
    )


def test_mutation_to_error_is_reported_and_not_counted_as_sensitivity(tmp_path: Path) -> None:
    report = _audit_output(tmp_path, "IF(A1=10, 20, 1/0)", 20.0)
    (finding,) = report.findings
    assert (finding.kind, finding.severity) == ("FORMULA_ERROR_CELL", "ERROR")
    assert finding.cell_ref == "Sheet1!B1"
    assert "'#DIV/0!' when Sheet1!A1 changes from 10.0 to 11.0" in finding.message
    assert finding.details == {
        "evaluated_value": "#DIV/0!",
        "baseline_value": 20.0,
        "perturbation_ref": "Sheet1!A1",
        "old_input": 10.0,
        "new_input": 11.0,
        "formula": "IF(A1=10, 20, 1/0)",
    }
    assert report.passed is False
    assert report.mutation_outcomes[0].changed_outputs == ("Sheet1!B1",)
    assert report.mutation_outcomes[0].output_values == {"Sheet1!B1": "#DIV/0!"}


def test_mutation_errors_deduplicate_per_output_and_error(tmp_path: Path) -> None:
    formula = "IF(A1=10, 20, IF(A1<0, SQRT(A1), 1/0))"
    same = _audit_output(tmp_path, formula, 20.0, values=tuple(float(v) for v in range(11, 21)))
    assert len(same.mutation_outcomes) == 10
    assert [f.kind for f in same.findings] == ["FORMULA_ERROR_CELL"]
    assert same.findings[0].details["new_input"] == 11.0

    mixed = _audit_output(tmp_path, formula, 20.0, values=(11.0, -1.0, 12.0, -2.0))
    assert [f.details["evaluated_value"] for f in mixed.findings] == ["#DIV/0!", "#NUM!"]


def test_mutation_error_is_reported_for_an_otherwise_sensitive_output(tmp_path: Path) -> None:
    report = _audit_output(tmp_path, "100/A1", 10.0, values=(20.0, 0.0))
    assert [f.kind for f in report.findings] == ["FORMULA_ERROR_CELL"]
    assert report.passed is False
    assert _audit_output(tmp_path, "100/A1", 10.0, values=(20.0,)).findings == ()


def test_baseline_error_output_is_not_reported_again_under_mutation(tmp_path: Path) -> None:
    report = _audit_output(tmp_path, "IF(A1=10, 1/0, SQRT(-1))", "#DIV/0!")
    assert [f.kind for f in report.findings] == ["FORMULA_ERROR_CELL"]
    assert "stores an error value" in report.findings[0].message


def test_unsupported_function_is_inconclusive_not_insensitive(tmp_path: Path) -> None:
    # The cached value is wrong on purpose: no cache verdict is possible either.
    report = _audit_output(tmp_path, "SUMSQ(A1, A2)", 999.0)
    (finding,) = report.findings
    assert (finding.kind, finding.severity) == ("UNEVALUABLE_FORMULA", "WARNING")
    assert finding.cell_ref == "Sheet1!B1"
    assert finding.message == (
        "Builtin evaluator could not evaluate formula in Sheet1!B1 ('SUMSQ(A1, A2)'); sensitivity "
        "and cache checks on dependent outputs are inconclusive without LibreOffice."
    )
    assert finding.details == {"formula": "SUMSQ(A1, A2)", "backend": "builtin"}
    assert report.passed is True


def test_output_depending_on_unsupported_formula_is_inconclusive(tmp_path: Path) -> None:
    report = _audit_output(
        tmp_path,
        "C1 * 2",
        250.0,
        extra={"C1": (125.0, "SUMSQ(A1, A2)"), "D1": (1.0, "SUMSQ(1)")},
        inputs=("Sheet1!A1", "Sheet1!A2"),
    )
    assert [(f.kind, f.cell_ref) for f in report.findings] == [
        ("UNEVALUABLE_FORMULA", "Sheet1!B1"),
        ("UNEVALUABLE_FORMULA", "Sheet1!C1"),
        ("UNEVALUABLE_FORMULA", "Sheet1!D1"),
    ]


def test_formula_unevaluable_only_under_mutation(tmp_path: Path) -> None:
    formula = "IF(A1=10, 5 + 0*A2, SUMSQ(A1))"
    report = _audit_output(tmp_path, formula, 5.0, values=(11.0, 12.0))
    assert [f.kind for f in report.findings] == ["UNEVALUABLE_FORMULA"]

    # A2 is evaluable and leaves the output unchanged; only that probe supports the claim.
    partial = _audit_output(tmp_path, formula, 5.0, inputs=("Sheet1!A1", "Sheet1!A2"))
    assert [f.kind for f in partial.findings] == ["UNEVALUABLE_FORMULA", "INSENSITIVE_OUTPUT"]
    assert "all 1 evaluable input perturbation(s)" in partial.findings[1].message
    assert partial.findings[1].details["tested_perturbations"] == ["Sheet1!A2"]
    assert partial.findings[1].details["inconclusive_perturbations"] == ["Sheet1!A1"]


def test_volatile_and_cyclic_formulas_are_not_reported_as_unevaluable(tmp_path: Path) -> None:
    report = _audit_output(
        tmp_path,
        "A1 + RAND()",
        10.5,
        extra={"C1": (1.0, "D1"), "D1": (1.0, "C1")},
    )
    assert [f.kind for f in report.findings] == ["CIRCULAR_DEPENDENCY", "VOLATILE_FORMULA"]
    assert report.passed is False


def test_constant_and_sensitive_outputs_keep_their_verdicts(tmp_path: Path) -> None:
    constant = _audit_output(tmp_path, "A1*0 + 7", 7.0, values=(11.0, 12.0))
    (finding,) = constant.findings
    assert finding.kind == "INSENSITIVE_OUTPUT"
    assert finding.message == (
        "Graded output Sheet1!B1 remained invariant across all 2 input perturbation(s)."
    )
    assert finding.details == {
        "baseline_value": 7.0,
        "tested_perturbations": ["Sheet1!A1", "Sheet1!A1"],
        "statically_coupled": True,
    }
    assert _audit_output(tmp_path, "A1 + A2", 15.0).findings == ()


def test_mutation_to_error_with_libreoffice_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wb_path = build_minimal_xlsx(
        tmp_path / "lo.xlsx",
        {"Sheet1": {"A1": (10.0, None), "B1": (20.0, "IF(A1=10, 20, 1/0)")}},
    )

    def fake_recalc(
        *, perturbations: tuple[InputPerturbation, ...], **_: object
    ) -> tuple[dict[str, CellValue], None]:
        if perturbations:
            return {"Sheet1!A1": perturbations[0].new_value, "Sheet1!B1": "#DIV/0!"}, None
        return {"Sheet1!A1": 10.0, "Sheet1!B1": 20.0}, None

    monkeypatch.setattr(xlsx_audit, "_recalculate_with_libreoffice", fake_recalc)
    report = audit_workbook(
        wb_path,
        graded_outputs=("Sheet1!B1",),
        mutable_inputs=("Sheet1!A1",),
        backend="libreoffice",
        soffice_path=str(wb_path),
    )
    assert report.recalc_backend_used == "libreoffice"
    assert [f.kind for f in report.findings] == ["FORMULA_ERROR_CELL"]
    assert report.passed is False
