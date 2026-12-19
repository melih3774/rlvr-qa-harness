"""Verification suite for the zero-dependency OpenXML ``.xlsx`` formula-graph auditor."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from rlvr_qa_harness.xlsx_audit import (
    InputPerturbation,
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
