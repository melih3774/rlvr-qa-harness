"""Zero-dependency OpenXML ``.xlsx`` formula-graph and input-mutation sensitivity auditor.

Inspects ``.xlsx`` archives using only the Python standard library to detect structural and
dynamic grading defects in spreadsheet benchmarks: ZipSlip and decompression bombs, hardcoded
literal outputs, disconnected formula graphs, formula error cells, non-deterministic volatile
functions, circular dependencies, stale cached ``<v>`` values, dead-branch outputs that stay
invariant across live input mutations, and outputs that turn into errors under them. Formulas the
builtin evaluator does not support are reported as inconclusive.
"""

from __future__ import annotations

import math
import posixpath
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from rlvr_qa_harness.rubric import FindingSeverity

XlsxIssueKind = Literal[
    "HARDCODED_OUTPUT",
    "DISCONNECTED_OUTPUT",
    "FORMULA_ERROR_CELL",
    "VOLATILE_FORMULA",
    "CIRCULAR_DEPENDENCY",
    "STALE_CACHED_VALUE",
    "INSENSITIVE_OUTPUT",
    "UNEVALUABLE_FORMULA",
    "RECALC_BACKEND_ERROR",
    "SECURITY_ARCHIVE_ERROR",
]
RecalcBackend = Literal["auto", "builtin", "libreoffice"]
RecalcBackendUsed = Literal["builtin", "libreoffice", "none"]
CellValue = float | str | bool | None


class XlsxSecurityError(ValueError):
    """Raised when an ``.xlsx`` archive violates path-safety or decompression limits."""


@dataclass(frozen=True, slots=True)
class CellRecord:
    """Parsed formula, cached value, and OpenXML type metadata for one worksheet cell."""

    sheet: str
    coord: str
    ref: str
    formula: str | None
    cached_value: CellValue
    data_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet": self.sheet,
            "coord": self.coord,
            "ref": self.ref,
            "formula": self.formula,
            "cached_value": self.cached_value,
            "data_type": self.data_type,
        }


@dataclass(frozen=True, slots=True)
class InputPerturbation:
    """Single-cell mutation probe applied to test downstream graded-output sensitivity."""

    cell_ref: str
    delta: float | None = None
    new_value: CellValue = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_ref": self.cell_ref,
            "delta": self.delta,
            "new_value": self.new_value,
        }


@dataclass(frozen=True, slots=True)
class MutationOutcome:
    """Observed response of graded output cells after applying one input perturbation.

    ``changed_outputs`` records every observed change, including a change to an error value. An
    output the evaluator could not compute keeps its baseline value and is listed as unchanged.
    """

    perturbation_ref: str
    old_input: CellValue
    new_input: CellValue
    changed_outputs: tuple[str, ...]
    unchanged_outputs: tuple[str, ...]
    output_values: dict[str, CellValue]

    def to_dict(self) -> dict[str, Any]:
        return {
            "perturbation_ref": self.perturbation_ref,
            "old_input": self.old_input,
            "new_input": self.new_input,
            "changed_outputs": list(self.changed_outputs),
            "unchanged_outputs": list(self.unchanged_outputs),
            "output_values": dict(self.output_values),
        }


@dataclass(frozen=True, slots=True)
class XlsxFinding:
    """Diagnostic issue discovered while auditing an ``.xlsx`` workbook."""

    kind: XlsxIssueKind
    severity: FindingSeverity
    cell_ref: str
    message: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "cell_ref": self.cell_ref,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class WorkbookAuditReport:
    """Complete static-DAG, cache-consistency, and mutation-sensitivity audit report."""

    sheet_names: tuple[str, ...]
    total_cells: int
    formula_cells: int
    graded_outputs: tuple[str, ...]
    mutable_inputs: tuple[str, ...]
    recalc_backend_used: RecalcBackendUsed
    mutation_outcomes: tuple[MutationOutcome, ...]
    findings: tuple[XlsxFinding, ...]

    @property
    def passed(self) -> bool:
        return not any(f.severity == "ERROR" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "sheet_names": list(self.sheet_names),
            "total_cells": self.total_cells,
            "formula_cells": self.formula_cells,
            "graded_outputs": list(self.graded_outputs),
            "mutable_inputs": list(self.mutable_inputs),
            "recalc_backend_used": self.recalc_backend_used,
            "mutation_outcomes": [m.to_dict() for m in self.mutation_outcomes],
            "findings": [f.to_dict() for f in self.findings],
        }


def audit_workbook(
    path: Path | str,
    *,
    graded_outputs: Sequence[str] = (),
    mutable_inputs: Sequence[str] = (),
    perturbations: Sequence[InputPerturbation] = (),
    backend: RecalcBackend = "auto",
    cache_tolerance: float = 1e-6,
    require_input_coupling: bool = True,
    soffice_path: str | None = None,
    max_uncompressed_bytes: int = 32 * 1024 * 1024,
) -> WorkbookAuditReport:
    """Audit an ``.xlsx`` workbook for structural formula defects and input sensitivity."""
    workbook_path = Path(path)
    try:
        bundle = _load_workbook_bundle(workbook_path, max_uncompressed_bytes=max_uncompressed_bytes)
    except (XlsxSecurityError, zipfile.BadZipFile) as exc:
        finding = XlsxFinding(
            kind="SECURITY_ARCHIVE_ERROR",
            severity="ERROR",
            cell_ref="<archive>",
            message=f"Archive validation failed: {exc}",
            details={"error": str(exc)},
        )
        return WorkbookAuditReport(
            sheet_names=(),
            total_cells=0,
            formula_cells=0,
            graded_outputs=tuple(graded_outputs),
            mutable_inputs=tuple(mutable_inputs),
            recalc_backend_used="none",
            mutation_outcomes=(),
            findings=(finding,),
        )

    sheet_names = bundle.sheet_names
    cells = bundle.cells
    sheet_lookup = {name.upper(): name for name in sheet_names}
    default_sheet = sheet_names[0] if sheet_names else "Sheet1"

    norm_outputs = tuple(
        _normalize_cell_ref(ref, default_sheet, sheet_lookup) for ref in graded_outputs
    )
    norm_inputs = tuple(
        _normalize_cell_ref(ref, default_sheet, sheet_lookup) for ref in mutable_inputs
    )

    findings: list[XlsxFinding] = []
    formula_cells_map: dict[str, CellRecord] = {}
    populated_bounds = _compute_populated_bounds(cells, sheet_names)

    # 1. Inspect stored error cells and collect formula ASTs + dependency edges
    asts: dict[str, _AstNode] = {}
    deps: dict[str, set[str]] = {}
    called_funcs: dict[str, set[str]] = {}
    error_cell_refs: set[str] = set()

    for ref, cell in cells.items():
        if _is_error_cell(cell):
            error_cell_refs.add(ref)
            findings.append(
                XlsxFinding(
                    kind="FORMULA_ERROR_CELL",
                    severity="ERROR",
                    cell_ref=ref,
                    message=(
                        f"Cell {ref} stores an error value ({cell.cached_value!r}, "
                        f"type={cell.data_type!r})."
                    ),
                    details={
                        "cached_value": cell.cached_value,
                        "data_type": cell.data_type,
                        "formula": cell.formula,
                    },
                )
            )
        if cell.formula is not None and cell.formula.strip():
            formula_cells_map[ref] = cell
            ast = _parse_formula_safe(cell.formula)
            try:
                if ast is not None:
                    asts[ref] = ast
                    c_deps, c_funcs = _analyze_ast(
                        ast,
                        current_sheet=cell.sheet,
                        sheet_lookup=sheet_lookup,
                        populated_bounds=populated_bounds,
                    )
                else:
                    c_deps, c_funcs = _regex_fallback_dependencies(
                        cell.formula,
                        current_sheet=cell.sheet,
                        sheet_lookup=sheet_lookup,
                        populated_bounds=populated_bounds,
                    )
            except XlsxSecurityError as exc:
                sec_finding = XlsxFinding(
                    kind="SECURITY_ARCHIVE_ERROR",
                    severity="ERROR",
                    cell_ref=ref,
                    message=str(exc),
                    details={"error": str(exc)},
                )
                return WorkbookAuditReport(
                    sheet_names=sheet_names,
                    total_cells=len(cells),
                    formula_cells=len(formula_cells_map),
                    graded_outputs=norm_outputs,
                    mutable_inputs=norm_inputs,
                    recalc_backend_used="none",
                    mutation_outcomes=(),
                    findings=(*findings, sec_finding),
                )
            deps[ref] = c_deps
            called_funcs[ref] = c_funcs

    # 2. Detect circular dependencies via 3-color DFS
    cycles = _find_dependency_cycles(deps)
    cycle_members: set[str] = set()
    for cycle in cycles:
        cycle_members.update(cycle)
        findings.append(
            XlsxFinding(
                kind="CIRCULAR_DEPENDENCY",
                severity="ERROR",
                cell_ref=cycle[0],
                message=f"Circular formula dependency detected: {' -> '.join(cycle)}.",
                details={"cycle": list(cycle)},
            )
        )

    # 3. Check volatile functions (ERROR on graded outputs or upstream ancestors, WARNING elsewhere)
    graded_and_upstream = set(norm_outputs) | _collect_ancestors(norm_outputs, deps)
    volatile_cells: set[str] = set()
    for ref in sorted(formula_cells_map):
        vol_hits = sorted(called_funcs.get(ref, set()) & _VOLATILE_FUNCTIONS)
        if vol_hits:
            volatile_cells.add(ref)
            sev: FindingSeverity = "ERROR" if ref in graded_and_upstream else "WARNING"
            findings.append(
                XlsxFinding(
                    kind="VOLATILE_FORMULA",
                    severity=sev,
                    cell_ref=ref,
                    message=(
                        f"Formula in {ref} calls volatile or opaque function(s): "
                        f"{', '.join(vol_hits)}."
                    ),
                    details={"functions": vol_hits, "formula": formula_cells_map[ref].formula},
                )
            )

    # 4. Graded output static checks: HARDCODED_OUTPUT and DISCONNECTED_OUTPUT
    hardcoded_outputs: set[str] = set()
    input_set = set(norm_inputs)
    ancestors_by_output: dict[str, set[str]] = {}
    for out_ref in norm_outputs:
        out_cell = cells.get(out_ref)
        if out_cell is None or out_cell.formula is None or not out_cell.formula.strip():
            hardcoded_outputs.add(out_ref)
            findings.append(
                XlsxFinding(
                    kind="HARDCODED_OUTPUT",
                    severity="ERROR",
                    cell_ref=out_ref,
                    message=(
                        f"Graded output {out_ref} has no formula and stores literal "
                        f"{None if out_cell is None else out_cell.cached_value!r}."
                    ),
                    details={
                        "cached_value": None if out_cell is None else out_cell.cached_value,
                        "present": out_cell is not None,
                    },
                )
            )
            continue

        out_ancestors = _collect_ancestors((out_ref,), deps)
        ancestors_by_output[out_ref] = out_ancestors
        if input_set and not (out_ancestors & input_set) and out_ref not in input_set:
            disc_sev: FindingSeverity = "ERROR" if require_input_coupling else "WARNING"
            findings.append(
                XlsxFinding(
                    kind="DISCONNECTED_OUTPUT",
                    severity=disc_sev,
                    cell_ref=out_ref,
                    message=(
                        f"Graded output {out_ref} has no directed formula dependency path "
                        f"from any mutable input in {list(norm_inputs)}."
                    ),
                    details={
                        "mutable_inputs": list(norm_inputs),
                        "upstream_cells": sorted(out_ancestors),
                    },
                )
            )

    # 5. Resolve recalculation backend and run baseline evaluation
    resolved_backend, resolved_soffice, backend_err = _resolve_backend(backend, soffice_path)
    if backend_err is not None:
        findings.append(backend_err)

    unresolvable = _collect_downstream(cycle_members | volatile_cells, deps)
    topo_order = _topological_order(formula_cells_map.keys(), deps, cycle_members)

    baseline_values: dict[str, CellValue | _Unevaluable] = {}
    if resolved_backend == "builtin":
        baseline_values = _evaluate_workbook_builtin(
            cells=cells,
            asts=asts,
            topo_order=topo_order,
            sheet_lookup=sheet_lookup,
            unresolvable=unresolvable,
        )
    elif resolved_backend == "libreoffice" and resolved_soffice is not None:
        lo_vals, lo_err = _recalculate_with_libreoffice(
            source_path=workbook_path,
            soffice_bin=resolved_soffice,
            perturbations=(),
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
        if lo_err is not None:
            findings.append(lo_err)
            resolved_backend = "none"
        else:
            baseline_values = dict(lo_vals)

    # 6. Stale cached value check (and uncaught formula error check when <v> was omitted)
    unevaluable_formulas: set[str] = set()
    if resolved_backend != "none":
        for ref in sorted(formula_cells_map):
            if ref in unresolvable:
                continue
            cell = formula_cells_map[ref]
            recalc_val = baseline_values.get(ref, _UNEVALUABLE)
            if isinstance(recalc_val, _Unevaluable):
                if resolved_backend == "builtin":
                    unevaluable_formulas.add(ref)
                    findings.append(_unevaluable_formula_finding(cell))
                continue

            if (
                isinstance(recalc_val, str)
                and recalc_val in _ERROR_TOKENS
                and ref not in error_cell_refs
            ):
                error_cell_refs.add(ref)
                findings.append(
                    XlsxFinding(
                        kind="FORMULA_ERROR_CELL",
                        severity="ERROR",
                        cell_ref=ref,
                        message=(f"Formula in {ref} evaluates to error {recalc_val!r}."),
                        details={
                            "evaluated_value": recalc_val,
                            "cached_value": cell.cached_value,
                            "formula": cell.formula,
                        },
                    )
                )
                continue

            if ref in error_cell_refs or cell.cached_value is None:
                continue

            if _values_differ(cell.cached_value, recalc_val, cache_tolerance):
                findings.append(
                    XlsxFinding(
                        kind="STALE_CACHED_VALUE",
                        severity="ERROR",
                        cell_ref=ref,
                        message=(
                            f"Cached <v> in {ref} ({cell.cached_value!r}) disagrees with "
                            f"recalculated formula result ({recalc_val!r})."
                        ),
                        details={
                            "cached_value": cell.cached_value,
                            "recalculated_value": recalc_val,
                            "tolerance": cache_tolerance,
                            "formula": cell.formula,
                        },
                    )
                )

    # 7. Live input-mutation sensitivity sweep
    effective_perturbations = _prepare_perturbations(
        perturbations=perturbations,
        norm_inputs=norm_inputs,
        cells=cells,
        default_sheet=default_sheet,
        sheet_lookup=sheet_lookup,
    )

    mutation_outcomes: list[MutationOutcome] = []
    # Only changes to a non-error value count as evidence of sensitivity.
    changed_at_least_once: set[str] = set()
    changed_to_error: set[str] = set()
    reported_mutation_errors: set[tuple[str, str]] = set()
    # Per mutation outcome, the outputs whose mutated value the builtin evaluator could not compute.
    inconclusive_outputs: list[set[str]] = []

    if resolved_backend != "none" and effective_perturbations:
        baseline_outputs: dict[str, CellValue] = {}
        for out_ref in norm_outputs:
            b_val = baseline_values.get(out_ref, _UNEVALUABLE)
            if isinstance(b_val, _Unevaluable):
                out_c = cells.get(out_ref)
                baseline_outputs[out_ref] = None if out_c is None else out_c.cached_value
            else:
                baseline_outputs[out_ref] = b_val

        for pert in effective_perturbations:
            p_ref = _normalize_cell_ref(pert.cell_ref, default_sheet, sheet_lookup)
            old_val = cells[p_ref].cached_value if p_ref in cells else None
            new_val = _compute_perturbed_value(old_val, pert)

            mutated_eval: dict[str, CellValue | _Unevaluable] = {}
            if resolved_backend == "builtin":
                mutated_eval = _evaluate_workbook_builtin(
                    cells=cells,
                    asts=asts,
                    topo_order=topo_order,
                    sheet_lookup=sheet_lookup,
                    unresolvable=unresolvable,
                    overrides={p_ref: new_val},
                )
                for ref in sorted(formula_cells_map.keys() - unresolvable - unevaluable_formulas):
                    if isinstance(mutated_eval.get(ref), _Unevaluable):
                        unevaluable_formulas.add(ref)
                        findings.append(_unevaluable_formula_finding(formula_cells_map[ref]))
            elif resolved_backend == "libreoffice" and resolved_soffice is not None:
                norm_pert = InputPerturbation(cell_ref=p_ref, new_value=new_val)
                lo_mut, lo_mut_err = _recalculate_with_libreoffice(
                    source_path=workbook_path,
                    soffice_bin=resolved_soffice,
                    perturbations=(norm_pert,),
                    max_uncompressed_bytes=max_uncompressed_bytes,
                )
                if lo_mut_err is not None:
                    findings.append(lo_mut_err)
                    resolved_backend = "none"
                    break
                mutated_eval = dict(lo_mut)

            changed_list: list[str] = []
            unchanged_list: list[str] = []
            out_snapshot: dict[str, CellValue] = {}
            for out_ref in norm_outputs:
                m_raw = mutated_eval.get(out_ref, _UNEVALUABLE)
                m_val = baseline_outputs[out_ref] if isinstance(m_raw, _Unevaluable) else m_raw
                out_snapshot[out_ref] = m_val
                if not _values_differ(baseline_outputs[out_ref], m_val, cache_tolerance):
                    unchanged_list.append(out_ref)
                    continue
                changed_list.append(out_ref)
                if not (isinstance(m_val, str) and m_val in _ERROR_TOKENS):
                    changed_at_least_once.add(out_ref)
                    continue
                changed_to_error.add(out_ref)
                if (
                    out_ref in error_cell_refs
                    or out_ref in hardcoded_outputs
                    or (out_ref, m_val) in reported_mutation_errors
                ):
                    continue
                reported_mutation_errors.add((out_ref, m_val))
                findings.append(
                    XlsxFinding(
                        kind="FORMULA_ERROR_CELL",
                        severity="ERROR",
                        cell_ref=out_ref,
                        message=(
                            f"Graded output {out_ref} evaluates to error {m_val!r} when {p_ref} "
                            f"changes from {old_val!r} to {new_val!r}."
                        ),
                        details={
                            "evaluated_value": m_val,
                            "baseline_value": baseline_outputs[out_ref],
                            "perturbation_ref": p_ref,
                            "old_input": old_val,
                            "new_input": new_val,
                            "formula": cells[out_ref].formula,
                        },
                    )
                )

            mutation_outcomes.append(
                MutationOutcome(
                    perturbation_ref=p_ref,
                    old_input=old_val,
                    new_input=new_val,
                    changed_outputs=tuple(changed_list),
                    unchanged_outputs=tuple(unchanged_list),
                    output_values=out_snapshot,
                )
            )
            inconclusive_outputs.append(
                {
                    out_ref
                    for out_ref in norm_outputs
                    if resolved_backend == "builtin"
                    and isinstance(mutated_eval.get(out_ref), _Unevaluable)
                }
            )

    if resolved_backend != "none" and mutation_outcomes:
        perturbed_refs = {m.perturbation_ref for m in mutation_outcomes} | input_set
        for out_ref in norm_outputs:
            if out_ref in hardcoded_outputs or out_ref in cycle_members:
                continue
            out_anc = ancestors_by_output.get(out_ref, set())
            statically_coupled = bool(out_anc & perturbed_refs) or (out_ref in perturbed_refs)

            # Without a computed value, or after a reported error, invariance cannot be claimed.
            touching = [
                out_ref in skipped
                for m, skipped in zip(mutation_outcomes, inconclusive_outputs, strict=True)
                if m.perturbation_ref in out_anc or m.perturbation_ref == out_ref
            ]
            unevaluable_output = resolved_backend == "builtin" and (
                isinstance(baseline_values.get(out_ref), _Unevaluable)
                or (bool(touching) and all(touching))
            )
            if unevaluable_output or out_ref in changed_to_error:
                continue

            if (statically_coupled or require_input_coupling) and (
                out_ref not in changed_at_least_once
            ):
                tested: list[str] = []
                inconclusive: list[str] = []
                for m, skipped in zip(mutation_outcomes, inconclusive_outputs, strict=True):
                    (inconclusive if out_ref in skipped else tested).append(m.perturbation_ref)
                details: dict[str, Any] = {
                    "baseline_value": mutation_outcomes[0].output_values.get(out_ref),
                    "tested_perturbations": tested,
                    "statically_coupled": statically_coupled,
                }
                if inconclusive:
                    details["inconclusive_perturbations"] = inconclusive
                findings.append(
                    XlsxFinding(
                        kind="INSENSITIVE_OUTPUT",
                        severity="ERROR",
                        cell_ref=out_ref,
                        message=(
                            f"Graded output {out_ref} remained invariant across all "
                            f"{len(tested)} {'evaluable ' if inconclusive else ''}"
                            f"input perturbation(s)."
                        ),
                        details=details,
                    )
                )

    return WorkbookAuditReport(
        sheet_names=sheet_names,
        total_cells=len(cells),
        formula_cells=len(formula_cells_map),
        graded_outputs=norm_outputs,
        mutable_inputs=norm_inputs,
        recalc_backend_used=resolved_backend,
        mutation_outcomes=tuple(mutation_outcomes),
        findings=tuple(findings),
    )


def load_xlsx_cells(
    path: Path | str,
    *,
    max_uncompressed_bytes: int = 32 * 1024 * 1024,
) -> dict[str, CellRecord]:
    """Safely parse all populated cells from an OpenXML ``.xlsx`` workbook."""
    bundle = _load_workbook_bundle(Path(path), max_uncompressed_bytes=max_uncompressed_bytes)
    return bundle.cells


def build_minimal_xlsx(
    path: Path | str,
    sheets: Mapping[str, Mapping[str, tuple[CellValue, str | None]]],
) -> Path:
    """Construct a valid zero-dependency OpenXML ``.xlsx`` file from sheet cell specs."""
    if not sheets:
        raise ValueError("sheets mapping must contain at least one worksheet")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shared_strings: list[str] = []
    shared_index: dict[str, int] = {}
    sheet_xml_blobs: list[tuple[str, bytes]] = []

    for sheet_name, cell_map in sheets.items():
        if not sheet_name:
            raise ValueError("worksheet name must be non-empty")
        rows_by_num: dict[int, list[tuple[int, str, CellValue, str | None]]] = {}
        for raw_coord, (val, formula) in cell_map.items():
            row_idx, col_idx = _split_coord(raw_coord)
            canon_coord = f"{_idx_to_col(col_idx)}{row_idx}"
            rows_by_num.setdefault(row_idx, []).append((col_idx, canon_coord, val, formula))

        ws_el = ET.Element("worksheet", {"xmlns": _MAIN_NS})
        sd_el = ET.SubElement(ws_el, "sheetData")

        for row_idx in sorted(rows_by_num):
            row_el = ET.SubElement(sd_el, "row", {"r": str(row_idx)})
            for _col_idx, canon_coord, val, formula in sorted(
                rows_by_num[row_idx], key=lambda item: item[0]
            ):
                c_el = ET.SubElement(row_el, "c", {"r": canon_coord})
                clean_formula = _strip_leading_equals(formula)
                if clean_formula is not None:
                    f_el = ET.SubElement(c_el, "f")
                    f_el.text = clean_formula

                if val is None:
                    continue
                if isinstance(val, bool):
                    c_el.set("t", "b")
                    v_el = ET.SubElement(c_el, "v")
                    v_el.text = "1" if val else "0"
                elif isinstance(val, (int, float)):
                    if not math.isfinite(val):
                        raise ValueError(f"non-finite numeric value in {sheet_name}!{canon_coord}")
                    v_el = ET.SubElement(c_el, "v")
                    v_el.text = str(val)
                elif isinstance(val, str):
                    if val in _ERROR_TOKENS:
                        c_el.set("t", "e")
                        v_el = ET.SubElement(c_el, "v")
                        v_el.text = val
                    elif clean_formula is not None:
                        c_el.set("t", "str")
                        v_el = ET.SubElement(c_el, "v")
                        v_el.text = val
                    else:
                        s_idx = shared_index.get(val)
                        if s_idx is None:
                            s_idx = len(shared_strings)
                            shared_strings.append(val)
                            shared_index[val] = s_idx
                        c_el.set("t", "s")
                        v_el = ET.SubElement(c_el, "v")
                        v_el.text = str(s_idx)

        sheet_xml_blobs.append((sheet_name, _xml_bytes(ws_el)))

    # Assemble package parts
    ct_el = ET.Element("Types", {"xmlns": _CT_NS})
    ET.SubElement(
        ct_el,
        "Default",
        {
            "Extension": "rels",
            "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
        },
    )
    ET.SubElement(ct_el, "Default", {"Extension": "xml", "ContentType": "application/xml"})
    ET.SubElement(
        ct_el,
        "Override",
        {
            "PartName": "/xl/workbook.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
            ),
        },
    )
    for idx in range(1, len(sheet_xml_blobs) + 1):
        ET.SubElement(
            ct_el,
            "Override",
            {
                "PartName": f"/xl/worksheets/sheet{idx}.xml",
                "ContentType": (
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
                ),
            },
        )
    ET.SubElement(
        ct_el,
        "Override",
        {
            "PartName": "/xl/sharedStrings.xml",
            "ContentType": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
            ),
        },
    )

    root_rels_el = ET.Element("Relationships", {"xmlns": _PKG_RELS_NS})
    ET.SubElement(
        root_rels_el,
        "Relationship",
        {
            "Id": "rId1",
            "Type": f"{_OD_RELS_NS}/officeDocument",
            "Target": "xl/workbook.xml",
        },
    )

    wb_el = ET.Element("workbook", {"xmlns": _MAIN_NS, "xmlns:r": _OD_RELS_NS})
    sheets_el = ET.SubElement(wb_el, "sheets")
    wb_rels_el = ET.Element("Relationships", {"xmlns": _PKG_RELS_NS})

    for idx, (sheet_name, _blob) in enumerate(sheet_xml_blobs, start=1):
        rid = f"rId{idx}"
        ET.SubElement(
            sheets_el,
            "sheet",
            {"name": sheet_name, "sheetId": str(idx), "r:id": rid},
        )
        ET.SubElement(
            wb_rels_el,
            "Relationship",
            {
                "Id": rid,
                "Type": f"{_OD_RELS_NS}/worksheet",
                "Target": f"worksheets/sheet{idx}.xml",
            },
        )

    ss_rid = f"rId{len(sheet_xml_blobs) + 1}"
    ET.SubElement(
        wb_rels_el,
        "Relationship",
        {
            "Id": ss_rid,
            "Type": f"{_OD_RELS_NS}/sharedStrings",
            "Target": "sharedStrings.xml",
        },
    )

    sst_el = ET.Element(
        "sst",
        {
            "xmlns": _MAIN_NS,
            "count": str(len(shared_strings)),
            "uniqueCount": str(len(shared_strings)),
        },
    )
    for text in shared_strings:
        si_el = ET.SubElement(sst_el, "si")
        t_el = ET.SubElement(si_el, "t")
        if text.startswith(" ") or text.endswith(" "):
            t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t_el.text = text

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _xml_bytes(ct_el))
        zf.writestr("_rels/.rels", _xml_bytes(root_rels_el))
        zf.writestr("xl/workbook.xml", _xml_bytes(wb_el))
        zf.writestr("xl/_rels/workbook.xml.rels", _xml_bytes(wb_rels_el))
        zf.writestr("xl/sharedStrings.xml", _xml_bytes(sst_el))
        for idx, (_sheet_name, blob) in enumerate(sheet_xml_blobs, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", blob)

    return out_path


def mutate_xlsx_inputs(
    source_path: Path | str,
    target_path: Path | str,
    perturbations: Sequence[InputPerturbation],
    *,
    strip_dependent_caches: bool = True,
    max_uncompressed_bytes: int = 32 * 1024 * 1024,
) -> dict[str, tuple[CellValue, CellValue]]:
    """Write a mutated copy of ``source_path`` with updated input cells and optional cache purge."""
    src = Path(source_path)
    dst = Path(target_path)
    entries = _validate_and_read_zip(src, max_uncompressed_bytes=max_uncompressed_bytes)
    bundle = _parse_workbook_entries(entries)

    sheet_lookup = {name.upper(): name for name in bundle.sheet_names}
    default_sheet = bundle.sheet_names[0] if bundle.sheet_names else "Sheet1"

    applied: dict[str, tuple[CellValue, CellValue]] = {}
    updates_by_sheet: dict[str, dict[str, CellValue]] = {}

    for pert in perturbations:
        norm_ref = _normalize_cell_ref(pert.cell_ref, default_sheet, sheet_lookup)
        sheet_name, coord = _split_ref(norm_ref)
        if sheet_name not in bundle.sheet_paths:
            raise KeyError(f"worksheet {sheet_name!r} not found in workbook")
        old_val = bundle.cells[norm_ref].cached_value if norm_ref in bundle.cells else None
        new_val = _compute_perturbed_value(old_val, pert)
        applied[norm_ref] = (old_val, new_val)
        updates_by_sheet.setdefault(sheet_name, {})[coord] = new_val

    updated_entries = dict(entries)
    for sheet_name, entry_path in bundle.sheet_paths.items():
        sheet_updates = updates_by_sheet.get(sheet_name, {})
        if not sheet_updates and not strip_dependent_caches:
            continue
        ws_root = _safe_parse_xml(updated_entries[entry_path], entry_path)
        _mutate_worksheet_xml(
            ws_root,
            cell_updates=sheet_updates,
            strip_formula_caches=strip_dependent_caches,
        )
        updated_entries[entry_path] = _xml_bytes(ws_root)

    if strip_dependent_caches and "xl/workbook.xml" in updated_entries:
        wb_root = _safe_parse_xml(updated_entries["xl/workbook.xml"], "xl/workbook.xml")
        _force_full_calc_on_load(wb_root)
        updated_entries["xl/workbook.xml"] = _xml_bytes(wb_root)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in updated_entries.items():
            zf.writestr(name, data)

    return applied


# Private constants, OpenXML readers, AST parser, and evaluation helpers

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OD_RELS_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"}
)
_VOLATILE_FUNCTIONS: frozenset[str] = frozenset(
    {"RAND", "RANDBETWEEN", "NOW", "TODAY", "OFFSET", "INDIRECT"}
)
_MAX_EXCEL_COL = 16384
_MAX_EXCEL_ROW = 1048576
_MAX_RANGE_EXPANSION = 50000

_COORD_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?([1-9][0-9]*)$")
_COL_ONLY_RE = re.compile(r"^\$?([A-Za-z]{1,3})$")
_SHARED_COORD_SHIFT_RE = re.compile(
    r"""
    "(?:[^"]|"")*"
    | '(?:[^']|'')*'!
    | ([A-Za-z_][A-Za-z0-9_.]*!)
    | (\$?)([A-Za-z]{1,3})(\$?)([1-9][0-9]*)(?!\s*\()
    """,
    re.VERBOSE,
)


class _Unevaluable:
    """Sentinel marking cells whose formulas cannot be deterministically evaluated offline."""


_UNEVALUABLE = _Unevaluable()


@dataclass(frozen=True, slots=True)
class _ExcelError:
    code: str


@dataclass(frozen=True, slots=True)
class _WorkbookBundle:
    sheet_names: tuple[str, ...]
    sheet_paths: dict[str, str]
    cells: dict[str, CellRecord]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_bytes(root: ET.Element) -> bytes:
    body = ET.tostring(root, encoding="unicode")
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + body.encode("utf-8")


def _strip_leading_equals(formula: str | None) -> str | None:
    if formula is None:
        return None
    stripped = formula.strip()
    if stripped.startswith("="):
        stripped = stripped[1:].strip()
    return stripped


def _validate_and_read_zip(path: Path, *, max_uncompressed_bytes: int) -> dict[str, bytes]:
    if not path.is_file():
        raise XlsxSecurityError(f"workbook path does not exist or is not a file: {path.name}")

    entries: dict[str, bytes] = {}
    total_declared = 0
    total_actual = 0

    with zipfile.ZipFile(path, "r") as zf:
        infolist = zf.infolist()
        if len(infolist) > 4096:
            raise XlsxSecurityError(
                f"SECURITY_ARCHIVE_ERROR: archive entry count {len(infolist)} exceeds limit 4096"
            )
        for info in infolist:
            raw_name = info.filename
            if (
                not raw_name
                or raw_name.startswith(("/", "\\"))
                or "\\" in raw_name
                or ":" in raw_name
            ):
                raise XlsxSecurityError(
                    f"SECURITY_ARCHIVE_ERROR: unsafe archive entry path {raw_name!r}"
                )
            segments = raw_name.split("/")
            if any(seg == ".." for seg in segments):
                raise XlsxSecurityError(
                    f"SECURITY_ARCHIVE_ERROR: path traversal segment in {raw_name!r}"
                )
            if info.is_dir():
                continue

            if info.file_size < 0:
                raise XlsxSecurityError(
                    f"SECURITY_ARCHIVE_ERROR: negative uncompressed size on {raw_name!r}"
                )
            total_declared += info.file_size
            if total_declared > max_uncompressed_bytes:
                raise XlsxSecurityError(
                    f"SECURITY_ARCHIVE_ERROR: declared uncompressed size {total_declared} "
                    f"exceeds limit {max_uncompressed_bytes}"
                )

            chunks: list[bytes] = []
            with zf.open(info, "r") as handle:
                while True:
                    block = handle.read(65536)
                    if not block:
                        break
                    total_actual += len(block)
                    if total_actual > max_uncompressed_bytes:
                        raise XlsxSecurityError(
                            f"SECURITY_ARCHIVE_ERROR: decompressed stream exceeded "
                            f"{max_uncompressed_bytes} bytes"
                        )
                    chunks.append(block)
            entries[raw_name] = b"".join(chunks)

    if "xl/workbook.xml" not in entries:
        raise XlsxSecurityError("SECURITY_ARCHIVE_ERROR: archive missing xl/workbook.xml")

    return entries


def _safe_parse_xml(raw: bytes, entry_name: str) -> ET.Element:
    upper_head = raw.upper()
    if b"<!DOCTYPE" in upper_head or b"<!ENTITY" in upper_head:
        raise XlsxSecurityError(
            f"SECURITY_ARCHIVE_ERROR: XML DTD or entity declaration forbidden in {entry_name!r}"
        )
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise XlsxSecurityError(
            f"SECURITY_ARCHIVE_ERROR: malformed XML in {entry_name!r}: {exc}"
        ) from exc


def _load_workbook_bundle(path: Path, *, max_uncompressed_bytes: int) -> _WorkbookBundle:
    entries = _validate_and_read_zip(path, max_uncompressed_bytes=max_uncompressed_bytes)
    return _parse_workbook_entries(entries)


def _parse_workbook_entries(entries: Mapping[str, bytes]) -> _WorkbookBundle:
    rels_map: dict[str, str] = {}
    rels_raw = entries.get("xl/_rels/workbook.xml.rels")
    if rels_raw is not None:
        rels_root = _safe_parse_xml(rels_raw, "xl/_rels/workbook.xml.rels")
        for elem in rels_root:
            if _local_name(elem.tag) != "Relationship":
                continue
            rid = elem.attrib.get("Id")
            target = elem.attrib.get("Target")
            if rid and target:
                norm_target = (
                    posixpath.normpath(target.lstrip("/"))
                    if target.startswith("/")
                    else posixpath.normpath(posixpath.join("xl", target))
                )
                if norm_target.startswith("..") or "/../" in f"/{norm_target}/":
                    raise XlsxSecurityError(
                        f"SECURITY_ARCHIVE_ERROR: relationship target escapes root: {target!r}"
                    )
                rels_map[rid] = norm_target

    shared_strings: list[str] = []
    ss_path = next(
        (p for p in rels_map.values() if p.endswith("sharedStrings.xml") and p in entries),
        "xl/sharedStrings.xml" if "xl/sharedStrings.xml" in entries else None,
    )
    if ss_path is not None:
        ss_root = _safe_parse_xml(entries[ss_path], ss_path)
        for si in ss_root:
            if _local_name(si.tag) != "si":
                continue
            shared_strings.append(_extract_si_text(si))

    wb_root = _safe_parse_xml(entries["xl/workbook.xml"], "xl/workbook.xml")
    sheet_names: list[str] = []
    sheet_paths: dict[str, str] = {}

    for child in wb_root:
        if _local_name(child.tag) != "sheets":
            continue
        for idx, sheet_el in enumerate(child, start=1):
            if _local_name(sheet_el.tag) != "sheet":
                continue
            name = sheet_el.attrib.get("name", f"Sheet{idx}")
            rid = _find_rel_id_attr(sheet_el)
            target_path = rels_map.get(rid) if rid else None
            if target_path is None or target_path not in entries:
                fallback = f"xl/worksheets/sheet{idx}.xml"
                if fallback in entries:
                    target_path = fallback
            sheet_names.append(name)
            if target_path is not None and target_path in entries:
                sheet_paths[name] = target_path

    cells: dict[str, CellRecord] = {}
    for sheet_name in sheet_names:
        ws_path = sheet_paths.get(sheet_name)
        if ws_path is None:
            continue
        ws_root = _safe_parse_xml(entries[ws_path], ws_path)
        for rec in _parse_worksheet_cells(sheet_name, ws_root, shared_strings):
            cells[rec.ref] = rec

    return _WorkbookBundle(
        sheet_names=tuple(sheet_names),
        sheet_paths=sheet_paths,
        cells=cells,
    )


def _find_rel_id_attr(elem: ET.Element) -> str | None:
    for key, val in elem.attrib.items():
        if key == "r:id" or key.endswith("}id"):
            return val
    return None


def _extract_si_text(si_elem: ET.Element) -> str:
    parts: list[str] = []
    for child in si_elem:
        lname = _local_name(child.tag)
        if lname == "t":
            parts.append(child.text or "")
        elif lname == "r":
            for r_child in child:
                if _local_name(r_child.tag) == "t":
                    parts.append(r_child.text or "")
    return "".join(parts)


def _parse_worksheet_cells(
    sheet_name: str,
    ws_root: ET.Element,
    shared_strings: Sequence[str],
) -> list[CellRecord]:
    records: list[CellRecord] = []
    shared_masters: dict[str, tuple[int, int, str]] = {}

    for section in ws_root:
        if _local_name(section.tag) != "sheetData":
            continue
        for auto_row_idx, row_el in enumerate(section, start=1):
            if _local_name(row_el.tag) != "row":
                continue
            r_attr = row_el.attrib.get("r")
            row_num = int(r_attr) if r_attr and r_attr.isdigit() else auto_row_idx
            col_cursor = 0
            for c_el in row_el:
                if _local_name(c_el.tag) != "c":
                    continue
                raw_coord = c_el.attrib.get("r")
                if raw_coord:
                    c_row, c_col = _split_coord(raw_coord)
                    col_cursor = c_col
                else:
                    col_cursor += 1
                    c_row, c_col = row_num, col_cursor
                coord = f"{_idx_to_col(c_col)}{c_row}"
                cell_type = c_el.attrib.get("t", "n")

                f_el: ET.Element | None = None
                v_el: ET.Element | None = None
                is_el: ET.Element | None = None
                for sub in c_el:
                    sname = _local_name(sub.tag)
                    if sname == "f":
                        f_el = sub
                    elif sname == "v":
                        v_el = sub
                    elif sname == "is":
                        is_el = sub

                formula_text: str | None = None
                if f_el is not None:
                    f_type = f_el.attrib.get("t")
                    si_key = f_el.attrib.get("si")
                    raw_f = _strip_leading_equals(f_el.text)
                    if f_type == "shared" and si_key is not None:
                        if raw_f:
                            shared_masters[si_key] = (c_row, c_col, raw_f)
                            formula_text = raw_f
                        elif si_key in shared_masters:
                            m_row, m_col, m_formula = shared_masters[si_key]
                            formula_text = _shift_shared_formula(
                                m_formula,
                                d_row=c_row - m_row,
                                d_col=c_col - m_col,
                            )
                    else:
                        formula_text = raw_f

                cached_val, effective_type = _decode_cell_value(
                    cell_type=cell_type,
                    v_el=v_el,
                    is_el=is_el,
                    shared_strings=shared_strings,
                )
                records.append(
                    CellRecord(
                        sheet=sheet_name,
                        coord=coord,
                        ref=f"{sheet_name}!{coord}",
                        formula=formula_text,
                        cached_value=cached_val,
                        data_type=effective_type,
                    )
                )
    return records


def _decode_cell_value(
    *,
    cell_type: str,
    v_el: ET.Element | None,
    is_el: ET.Element | None,
    shared_strings: Sequence[str],
) -> tuple[CellValue, str]:
    if cell_type == "inlineStr":
        if is_el is None:
            return ("", "inlineStr")
        return (_extract_si_text(is_el), "inlineStr")

    if v_el is None:
        return (None, cell_type)

    raw_text = v_el.text or ""
    if cell_type == "s":
        try:
            idx = int(raw_text.strip())
            resolved = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
        except ValueError:
            resolved = raw_text
        return (resolved, "s")
    if cell_type == "b":
        return (raw_text.strip().lower() in {"1", "true"}, "b")
    if cell_type == "e":
        return (raw_text.strip(), "e")
    if cell_type == "str":
        if raw_text.strip() in _ERROR_TOKENS:
            return (raw_text.strip(), "e")
        return (raw_text, "str")

    stripped = raw_text.strip()
    if not stripped:
        return (None, cell_type)
    if stripped in _ERROR_TOKENS:
        return (stripped, "e")
    try:
        return (float(stripped), "n")
    except ValueError:
        return (raw_text, cell_type)


def _shift_shared_formula(formula: str, *, d_row: int, d_col: int) -> str:
    if d_row == 0 and d_col == 0:
        return formula

    def _repl(match: re.Match[str]) -> str:
        col_anchor = match.group(2)
        col_letters = match.group(3)
        row_anchor = match.group(4)
        row_digits = match.group(5)
        if col_letters is None or row_digits is None:
            return match.group(0)
        col_idx = _col_to_idx(col_letters)
        row_idx = int(row_digits)
        if col_idx > _MAX_EXCEL_COL or row_idx > _MAX_EXCEL_ROW:
            return match.group(0)
        new_col = col_idx if col_anchor == "$" else max(1, col_idx + d_col)
        new_row = row_idx if row_anchor == "$" else max(1, row_idx + d_row)
        return f"{col_anchor}{_idx_to_col(new_col)}{row_anchor}{new_row}"

    return _SHARED_COORD_SHIFT_RE.sub(_repl, formula)


def _mutate_worksheet_xml(
    ws_root: ET.Element,
    *,
    cell_updates: Mapping[str, CellValue],
    strip_formula_caches: bool,
) -> None:
    ns_prefix = ""
    if ws_root.tag.startswith("{"):
        ns_prefix = ws_root.tag.split("}", 1)[0] + "}"

    sd_el: ET.Element | None = None
    for child in ws_root:
        if _local_name(child.tag) == "sheetData":
            sd_el = child
            break
    if sd_el is None:
        sd_el = ET.SubElement(ws_root, f"{ns_prefix}sheetData")

    remaining = dict(cell_updates)
    rows_by_num: dict[int, ET.Element] = {}

    for row_el in list(sd_el):
        if _local_name(row_el.tag) != "row":
            continue
        r_str = row_el.attrib.get("r", "")
        if r_str.isdigit():
            rows_by_num[int(r_str)] = row_el
        for c_el in list(row_el):
            if _local_name(c_el.tag) != "c":
                continue
            raw_r = c_el.attrib.get("r")
            if raw_r:
                r_num, c_num = _split_coord(raw_r)
                canon = f"{_idx_to_col(c_num)}{r_num}"
                if canon in remaining:
                    _apply_xml_cell_literal(c_el, remaining.pop(canon), ns_prefix)
                    continue
            if strip_formula_caches and any(_local_name(ch.tag) == "f" for ch in c_el):
                for ch in list(c_el):
                    if _local_name(ch.tag) in {"v", "is"}:
                        c_el.remove(ch)

    for coord, new_val in remaining.items():
        r_num, c_num = _split_coord(coord)
        target_row_el = rows_by_num.get(r_num)
        if target_row_el is None:
            target_row_el = ET.Element(f"{ns_prefix}row", {"r": str(r_num)})
            _insert_row_sorted(sd_el, target_row_el, r_num)
            rows_by_num[r_num] = target_row_el
        c_el = ET.Element(f"{ns_prefix}c", {"r": f"{_idx_to_col(c_num)}{r_num}"})
        _apply_xml_cell_literal(c_el, new_val, ns_prefix)
        _insert_cell_sorted(target_row_el, c_el, c_num)


def _apply_xml_cell_literal(c_el: ET.Element, val: CellValue, ns_prefix: str) -> None:
    for ch in list(c_el):
        c_el.remove(ch)
    c_el.attrib.pop("t", None)

    if val is None:
        return
    if isinstance(val, bool):
        c_el.set("t", "b")
        v_el = ET.SubElement(c_el, f"{ns_prefix}v")
        v_el.text = "1" if val else "0"
    elif isinstance(val, (int, float)):
        v_el = ET.SubElement(c_el, f"{ns_prefix}v")
        v_el.text = str(val)
    elif isinstance(val, str):
        if val in _ERROR_TOKENS:
            c_el.set("t", "e")
            v_el = ET.SubElement(c_el, f"{ns_prefix}v")
            v_el.text = val
        else:
            c_el.set("t", "inlineStr")
            is_el = ET.SubElement(c_el, f"{ns_prefix}is")
            t_el = ET.SubElement(is_el, f"{ns_prefix}t")
            t_el.text = val


def _insert_row_sorted(sd_el: ET.Element, new_row: ET.Element, target_row: int) -> None:
    children = list(sd_el)
    for idx, child in enumerate(children):
        r_attr = child.attrib.get("r", "")
        if r_attr.isdigit() and int(r_attr) > target_row:
            sd_el.insert(idx, new_row)
            return
    sd_el.append(new_row)


def _insert_cell_sorted(row_el: ET.Element, new_cell: ET.Element, target_col: int) -> None:
    children = list(row_el)
    for idx, child in enumerate(children):
        c_attr = child.attrib.get("r")
        if c_attr:
            _, c_num = _split_coord(c_attr)
            if c_num > target_col:
                row_el.insert(idx, new_cell)
                return
    row_el.append(new_cell)


def _force_full_calc_on_load(wb_root: ET.Element) -> None:
    ns_prefix = ""
    if wb_root.tag.startswith("{"):
        ns_prefix = wb_root.tag.split("}", 1)[0] + "}"
    for child in wb_root:
        if _local_name(child.tag) == "calcPr":
            child.set("fullCalcOnLoad", "1")
            child.set("forceFullCalc", "1")
            return
    ET.SubElement(
        wb_root,
        f"{ns_prefix}calcPr",
        {"calcId": "0", "fullCalcOnLoad": "1", "forceFullCalc": "1"},
    )


def _col_to_idx(col: str) -> int:
    acc = 0
    for ch in col.upper():
        acc = acc * 26 + (ord(ch) - ord("A") + 1)
    return acc


def _idx_to_col(idx: int) -> str:
    if idx < 1:
        raise ValueError(f"column index must be >= 1, got {idx}")
    chars: list[str] = []
    cur = idx
    while cur > 0:
        cur, rem = divmod(cur - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _split_coord(coord: str) -> tuple[int, int]:
    match = _COORD_RE.match(coord.strip())
    if match is None:
        raise ValueError(f"invalid Excel cell coordinate: {coord!r}")
    col_idx = _col_to_idx(match.group(1))
    row_idx = int(match.group(2))
    if col_idx > _MAX_EXCEL_COL or row_idx > _MAX_EXCEL_ROW:
        raise ValueError(f"cell coordinate out of Excel bounds: {coord!r}")
    return (row_idx, col_idx)


def _unquote_sheet_name(raw_sheet: str) -> str:
    trimmed = raw_sheet.strip()
    if len(trimmed) >= 2 and trimmed.startswith("'") and trimmed.endswith("'"):
        return trimmed[1:-1].replace("''", "'")
    return trimmed


def _normalize_cell_ref(
    raw_ref: str,
    default_sheet: str,
    sheet_lookup: Mapping[str, str],
) -> str:
    text = raw_ref.strip()
    if "!" in text:
        raw_sheet, raw_coord = text.rsplit("!", 1)
        unquoted = _unquote_sheet_name(raw_sheet)
        resolved_sheet = sheet_lookup.get(unquoted.upper(), unquoted)
    else:
        resolved_sheet = default_sheet
        raw_coord = text
    row_idx, col_idx = _split_coord(raw_coord)
    return f"{resolved_sheet}!{_idx_to_col(col_idx)}{row_idx}"


def _split_ref(canonical_ref: str) -> tuple[str, str]:
    sheet, coord = canonical_ref.rsplit("!", 1)
    return (sheet, coord)


def _is_error_cell(cell: CellRecord) -> bool:
    if cell.data_type == "e":
        return True
    return isinstance(cell.cached_value, str) and cell.cached_value in _ERROR_TOKENS


def _unevaluable_formula_finding(cell: CellRecord) -> XlsxFinding:
    return XlsxFinding(
        kind="UNEVALUABLE_FORMULA",
        severity="WARNING",
        cell_ref=cell.ref,
        message=(
            f"Builtin evaluator could not evaluate formula in {cell.ref} ({cell.formula!r}); "
            f"sensitivity and cache checks on dependent outputs are inconclusive without "
            f"LibreOffice."
        ),
        details={"formula": cell.formula, "backend": "builtin"},
    )


def _compute_populated_bounds(
    cells: Mapping[str, CellRecord],
    sheet_names: Sequence[str],
) -> dict[str, tuple[int, int]]:
    bounds: dict[str, tuple[int, int]] = dict.fromkeys(sheet_names, (1, 1))
    for cell in cells.values():
        r_idx, c_idx = _split_coord(cell.coord)
        prev_r, prev_c = bounds.get(cell.sheet, (1, 1))
        bounds[cell.sheet] = (max(prev_r, r_idx), max(prev_c, c_idx))
    return bounds


# Formula tokenizer and recursive-descent AST parser

_TokKind = Literal[
    "NUM",
    "STR",
    "BOOL",
    "ERR",
    "SHEET",
    "COORD",
    "COL",
    "FUNC",
    "NAME",
    "OP",
    "LPAREN",
    "RPAREN",
    "COMMA",
    "COLON",
    "EOF",
]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: _TokKind
    value: str


@dataclass(frozen=True, slots=True)
class _NumNode:
    value: float


@dataclass(frozen=True, slots=True)
class _StrNode:
    value: str


@dataclass(frozen=True, slots=True)
class _BoolNode:
    value: bool


@dataclass(frozen=True, slots=True)
class _ErrNode:
    code: str


@dataclass(frozen=True, slots=True)
class _NameNode:
    name: str


@dataclass(frozen=True, slots=True)
class _CellNode:
    sheet: str | None
    coord: str


@dataclass(frozen=True, slots=True)
class _RangeNode:
    sheet: str | None
    start_coord: str
    end_coord: str
    whole_col: bool = False


@dataclass(frozen=True, slots=True)
class _UnaryNode:
    op: str
    operand: _AstNode


@dataclass(frozen=True, slots=True)
class _BinaryNode:
    op: str
    left: _AstNode
    right: _AstNode


@dataclass(frozen=True, slots=True)
class _FuncNode:
    name: str
    args: tuple[_AstNode, ...]


_AstNode = (
    _NumNode
    | _StrNode
    | _BoolNode
    | _ErrNode
    | _NameNode
    | _CellNode
    | _RangeNode
    | _UnaryNode
    | _BinaryNode
    | _FuncNode
)

_NUM_PREFIX_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ERR_PREFIX_RE = re.compile(r"^#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!)", re.IGNORECASE)
_IDENT_PREFIX_RE = re.compile(r"^[A-Za-z_$][A-Za-z0-9_.$]*")


def _tokenize_formula(formula: str) -> list[_Token]:
    src = _strip_leading_equals(formula) or ""
    n = len(src)
    pos = 0
    tokens: list[_Token] = []

    while pos < n:
        ch = src[pos]
        if ch.isspace():
            pos += 1
            continue

        if ch == '"':
            pos += 1
            buf: list[str] = []
            while pos < n:
                if src[pos] == '"':
                    if pos + 1 < n and src[pos + 1] == '"':
                        buf.append('"')
                        pos += 2
                        continue
                    pos += 1
                    break
                buf.append(src[pos])
                pos += 1
            tokens.append(_Token("STR", "".join(buf)))
            continue

        if ch == "'":
            pos += 1
            sbuf: list[str] = []
            while pos < n:
                if src[pos] == "'":
                    if pos + 1 < n and src[pos + 1] == "'":
                        sbuf.append("'")
                        pos += 2
                        continue
                    pos += 1
                    break
                sbuf.append(src[pos])
                pos += 1
            if pos < n and src[pos] == "!":
                pos += 1
                tokens.append(_Token("SHEET", "".join(sbuf)))
                continue
            raise ValueError("unterminated or invalid single-quoted sheet reference")

        if ch == "#":
            err_m = _ERR_PREFIX_RE.match(src[pos:])
            if err_m is None:
                raise ValueError(f"unrecognized error literal at {src[pos : pos + 10]!r}")
            tokens.append(_Token("ERR", err_m.group(0).upper()))
            pos += len(err_m.group(0))
            continue

        num_m = _NUM_PREFIX_RE.match(src[pos:])
        if num_m is not None:
            tokens.append(_Token("NUM", num_m.group(0)))
            pos += len(num_m.group(0))
            continue

        if ch == "(":
            tokens.append(_Token("LPAREN", "("))
            pos += 1
            continue
        if ch == ")":
            tokens.append(_Token("RPAREN", ")"))
            pos += 1
            continue
        if ch in {",", ";"}:
            tokens.append(_Token("COMMA", ","))
            pos += 1
            continue
        if ch == ":":
            tokens.append(_Token("COLON", ":"))
            pos += 1
            continue

        if src[pos : pos + 2] in {"<>", "<=", ">="}:
            tokens.append(_Token("OP", src[pos : pos + 2]))
            pos += 2
            continue
        if ch in {"+", "-", "*", "/", "^", "&", "=", "<", ">", "%"}:
            tokens.append(_Token("OP", ch))
            pos += 1
            continue

        id_m = _IDENT_PREFIX_RE.match(src[pos:])
        if id_m is not None:
            ident = id_m.group(0)
            end_pos = pos + len(ident)
            if end_pos < n and src[end_pos] == "!":
                tokens.append(_Token("SHEET", ident))
                pos = end_pos + 1
                continue

            prev_is_sheet = bool(tokens and tokens[-1].kind == "SHEET")
            look = end_pos
            while look < n and src[look].isspace():
                look += 1
            next_ch = src[look] if look < n else ""

            if not prev_is_sheet and next_ch == "(":
                func_name = ident.upper()
                if func_name.startswith("_XLFN."):
                    func_name = func_name[6:]
                tokens.append(_Token("FUNC", func_name))
                pos = end_pos
                continue

            upper_ident = ident.upper()
            if not prev_is_sheet and upper_ident in {"TRUE", "FALSE"}:
                tokens.append(_Token("BOOL", upper_ident))
                pos = end_pos
                continue

            coord_m = _COORD_RE.match(ident)
            if coord_m is not None:
                c_idx = _col_to_idx(coord_m.group(1))
                r_idx = int(coord_m.group(2))
                if c_idx <= _MAX_EXCEL_COL and r_idx <= _MAX_EXCEL_ROW:
                    tokens.append(_Token("COORD", f"{_idx_to_col(c_idx)}{r_idx}"))
                    pos = end_pos
                    continue

            col_m = _COL_ONLY_RE.match(ident)
            if col_m is not None and (next_ch == ":" or (tokens and tokens[-1].kind == "COLON")):
                c_idx = _col_to_idx(col_m.group(1))
                if c_idx <= _MAX_EXCEL_COL:
                    tokens.append(_Token("COL", _idx_to_col(c_idx)))
                    pos = end_pos
                    continue

            tokens.append(_Token("NAME", ident))
            pos = end_pos
            continue

        raise ValueError(f"unexpected character {ch!r} in formula")

    tokens.append(_Token("EOF", ""))
    return tokens


class _FormulaParser:
    def __init__(self, tokens: Sequence[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> _AstNode:
        node = self._parse_comparison()
        if self._peek().kind != "EOF":
            raise ValueError(f"unexpected trailing token {self._peek()!r}")
        return node

    def _parse_comparison(self) -> _AstNode:
        left = self._parse_concat()
        while self._peek().kind == "OP" and self._peek().value in {
            "=",
            "<>",
            "<",
            "<=",
            ">",
            ">=",
        }:
            op = self._advance().value
            right = self._parse_concat()
            left = _BinaryNode(op=op, left=left, right=right)
        return left

    def _parse_concat(self) -> _AstNode:
        left = self._parse_additive()
        while self._peek().kind == "OP" and self._peek().value == "&":
            op = self._advance().value
            right = self._parse_additive()
            left = _BinaryNode(op=op, left=left, right=right)
        return left

    def _parse_additive(self) -> _AstNode:
        left = self._parse_multiplicative()
        while self._peek().kind == "OP" and self._peek().value in {"+", "-"}:
            op = self._advance().value
            right = self._parse_multiplicative()
            left = _BinaryNode(op=op, left=left, right=right)
        return left

    def _parse_multiplicative(self) -> _AstNode:
        left = self._parse_power()
        while self._peek().kind == "OP" and self._peek().value in {"*", "/"}:
            op = self._advance().value
            right = self._parse_power()
            left = _BinaryNode(op=op, left=left, right=right)
        return left

    def _parse_power(self) -> _AstNode:
        left = self._parse_unary()
        while self._peek().kind == "OP" and self._peek().value == "^":
            op = self._advance().value
            right = self._parse_unary()
            left = _BinaryNode(op=op, left=left, right=right)
        return left

    def _parse_unary(self) -> _AstNode:
        if self._peek().kind == "OP" and self._peek().value in {"+", "-"}:
            op = self._advance().value
            return _UnaryNode(op=op, operand=self._parse_unary())
        return self._parse_postfix()

    def _parse_postfix(self) -> _AstNode:
        node = self._parse_primary()
        while self._peek().kind == "OP" and self._peek().value == "%":
            self._advance()
            node = _UnaryNode(op="%", operand=node)
        return node

    def _parse_primary(self) -> _AstNode:
        tok = self._peek()

        if tok.kind == "NUM":
            self._advance()
            return _NumNode(float(tok.value))
        if tok.kind == "STR":
            self._advance()
            return _StrNode(tok.value)
        if tok.kind == "BOOL":
            self._advance()
            return _BoolNode(tok.value == "TRUE")
        if tok.kind == "ERR":
            self._advance()
            return _ErrNode(tok.value)
        if tok.kind == "LPAREN":
            self._advance()
            inner = self._parse_comparison()
            if self._peek().kind != "RPAREN":
                raise ValueError("expected closing ')'")
            self._advance()
            return inner
        if tok.kind == "FUNC":
            func_name = self._advance().value
            if self._peek().kind != "LPAREN":
                raise ValueError(f"expected '(' after function {func_name}")
            self._advance()
            args: list[_AstNode] = []
            if self._peek().kind != "RPAREN":
                while True:
                    if self._peek().kind == "COMMA":
                        args.append(_NumNode(0.0))
                    else:
                        args.append(self._parse_comparison())
                    if self._peek().kind == "COMMA":
                        self._advance()
                        continue
                    break
            if self._peek().kind != "RPAREN":
                raise ValueError(f"expected ')' closing function {func_name}")
            self._advance()
            return _FuncNode(name=func_name, args=tuple(args))

        sheet_name: str | None = None
        if tok.kind == "SHEET":
            sheet_name = self._advance().value
            tok = self._peek()

        if tok.kind == "COORD":
            start_coord = self._advance().value
            if self._peek().kind == "COLON":
                self._advance()
                if self._peek().kind == "SHEET":
                    self._advance()
                if self._peek().kind != "COORD":
                    raise ValueError("expected end coordinate after ':'")
                end_coord = self._advance().value
                return _RangeNode(
                    sheet=sheet_name,
                    start_coord=start_coord,
                    end_coord=end_coord,
                )
            return _CellNode(sheet=sheet_name, coord=start_coord)

        if tok.kind == "COL":
            start_col = self._advance().value
            if self._peek().kind != "COLON":
                raise ValueError("expected ':' in whole-column reference")
            self._advance()
            if self._peek().kind == "SHEET":
                self._advance()
            if self._peek().kind != "COL":
                raise ValueError("expected end column in whole-column reference")
            end_col = self._advance().value
            return _RangeNode(
                sheet=sheet_name,
                start_coord=start_col,
                end_coord=end_col,
                whole_col=True,
            )

        if tok.kind == "NAME":
            name_val = self._advance().value
            return _NameNode(name=f"{sheet_name}!{name_val}" if sheet_name else name_val)

        raise ValueError(f"unexpected token {tok!r}")


def _parse_formula_safe(formula: str) -> _AstNode | None:
    try:
        tokens = _tokenize_formula(formula)
        return _FormulaParser(tokens).parse()
    except ValueError:
        return None


def _resolve_sheet(raw_sheet: str | None, current_sheet: str, lookup: Mapping[str, str]) -> str:
    if raw_sheet is None:
        return current_sheet
    return lookup.get(raw_sheet.upper(), raw_sheet)


def _expand_range_refs(
    node: _RangeNode,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
) -> list[str]:
    target_sheet = _resolve_sheet(node.sheet, current_sheet, sheet_lookup)
    max_pop_row, max_pop_col = populated_bounds.get(target_sheet, (1, 1))
    if node.whole_col:
        r1, r2 = 1, max(max_pop_row, 1)
        c1, c2 = _col_to_idx(node.start_coord), _col_to_idx(node.end_coord)
    else:
        r1, c1 = _split_coord(node.start_coord)
        r2, c2 = _split_coord(node.end_coord)

    min_r, max_r = min(r1, r2), max(r1, r2)
    min_c, max_c = min(c1, c2), max(c1, c2)
    span = (max_r - min_r + 1) * (max_c - min_c + 1)
    if span > _MAX_RANGE_EXPANSION:
        max_r = min(max_r, max(min_r, max_pop_row))
        max_c = min(max_c, max(min_c, max_pop_col))
        clamped_span = (max_r - min_r + 1) * (max_c - min_c + 1)
        if clamped_span > _MAX_RANGE_EXPANSION:
            raise XlsxSecurityError(
                f"SECURITY_ARCHIVE_ERROR: formula range span {clamped_span} exceeds "
                f"{_MAX_RANGE_EXPANSION} cells"
            )

    refs: list[str] = []
    for r_idx in range(min_r, max_r + 1):
        for c_idx in range(min_c, max_c + 1):
            refs.append(f"{target_sheet}!{_idx_to_col(c_idx)}{r_idx}")
    return refs


def _analyze_ast(
    node: _AstNode,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
) -> tuple[set[str], set[str]]:
    refs: set[str] = set()
    funcs: set[str] = set()

    def _walk(cur: _AstNode) -> None:
        if isinstance(cur, _CellNode):
            sh = _resolve_sheet(cur.sheet, current_sheet, sheet_lookup)
            refs.add(f"{sh}!{cur.coord}")
        elif isinstance(cur, _RangeNode):
            refs.update(
                _expand_range_refs(
                    cur,
                    current_sheet=current_sheet,
                    sheet_lookup=sheet_lookup,
                    populated_bounds=populated_bounds,
                )
            )
        elif isinstance(cur, _UnaryNode):
            _walk(cur.operand)
        elif isinstance(cur, _BinaryNode):
            _walk(cur.left)
            _walk(cur.right)
        elif isinstance(cur, _FuncNode):
            funcs.add(cur.name)
            for arg in cur.args:
                _walk(arg)

    _walk(node)
    return (refs, funcs)


_FALLBACK_FUNC_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(")
_FALLBACK_REF_RE = re.compile(
    r"(?:(?:'((?:[^']|'')+)'|([A-Za-z_][A-Za-z0-9_.]*))!)?"
    r"(\$?[A-Za-z]{1,3}\$?[1-9][0-9]*)"
    r"(?::(?:(?:'(?:[^']|'')+'|[A-Za-z_][A-Za-z0-9_.]*)!)?(\$?[A-Za-z]{1,3}\$?[1-9][0-9]*))?"
    r"(?!\s*\()"
)


def _regex_fallback_dependencies(
    formula: str,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
) -> tuple[set[str], set[str]]:
    scrubbed = re.sub(r'"(?:[^"]|"")*"', '""', formula)
    funcs = {m.group(1).upper() for m in _FALLBACK_FUNC_RE.finditer(scrubbed)}
    refs: set[str] = set()
    for match in _FALLBACK_REF_RE.finditer(scrubbed):
        quoted_sh, plain_sh, c_start, c_end = match.groups()
        raw_sh = quoted_sh.replace("''", "'") if quoted_sh else plain_sh
        try:
            r1, col1 = _split_coord(c_start)
            start_canon = f"{_idx_to_col(col1)}{r1}"
            if c_end:
                r2, col2 = _split_coord(c_end)
                end_canon = f"{_idx_to_col(col2)}{r2}"
                refs.update(
                    _expand_range_refs(
                        _RangeNode(sheet=raw_sh, start_coord=start_canon, end_coord=end_canon),
                        current_sheet=current_sheet,
                        sheet_lookup=sheet_lookup,
                        populated_bounds=populated_bounds,
                    )
                )
            else:
                sh = _resolve_sheet(raw_sh, current_sheet, sheet_lookup)
                refs.add(f"{sh}!{start_canon}")
        except ValueError:
            continue
    return (refs, funcs)


# Dependency graph analysis


def _find_dependency_cycles(deps: Mapping[str, set[str]]) -> list[tuple[str, ...]]:
    all_nodes = sorted(set(deps.keys()) | {d for dset in deps.values() for d in dset})
    color: dict[str, int] = dict.fromkeys(all_nodes, 0)
    path: list[str] = []
    path_pos: dict[str, int] = {}
    seen_canonical: set[tuple[str, ...]] = set()
    cycles: list[tuple[str, ...]] = []

    for start in all_nodes:
        if color[start] != 0:
            continue
        color[start] = 1
        path_pos[start] = 0
        path.append(start)
        frames: list[tuple[str, list[str], int]] = [(start, sorted(deps.get(start, ())), 0)]
        while frames:
            node, neighbors, idx = frames[-1]
            if idx < len(neighbors):
                frames[-1] = (node, neighbors, idx + 1)
                nxt = neighbors[idx]
                nxt_state = color.get(nxt, 0)
                if nxt_state == 0:
                    color[nxt] = 1
                    path_pos[nxt] = len(path)
                    path.append(nxt)
                    frames.append((nxt, sorted(deps.get(nxt, ())), 0))
                elif nxt_state == 1:
                    ring = path[path_pos[nxt] :]
                    min_pos = min(range(len(ring)), key=lambda i: ring[i])
                    rotated = tuple(ring[min_pos:] + ring[:min_pos])
                    if rotated not in seen_canonical:
                        seen_canonical.add(rotated)
                        cycles.append((*rotated, rotated[0]))
            else:
                frames.pop()
                path.pop()
                path_pos.pop(node, None)
                color[node] = 2
    return cycles


def _collect_ancestors(targets: Iterable[str], deps: Mapping[str, set[str]]) -> set[str]:
    visited: set[str] = set()
    frontier = list(targets)
    while frontier:
        cur = frontier.pop()
        for up in deps.get(cur, ()):
            if up not in visited:
                visited.add(up)
                frontier.append(up)
    return visited


def _collect_downstream(seeds: Iterable[str], deps: Mapping[str, set[str]]) -> set[str]:
    rev: dict[str, list[str]] = {}
    for node, up_set in deps.items():
        for up in up_set:
            rev.setdefault(up, []).append(node)
    visited = set(seeds)
    frontier = list(visited)
    while frontier:
        cur = frontier.pop()
        for down in rev.get(cur, ()):
            if down not in visited:
                visited.add(down)
                frontier.append(down)
    return visited


def _topological_order(
    formula_refs: Iterable[str],
    deps: Mapping[str, set[str]],
    cycle_members: set[str],
) -> list[str]:
    formula_set = set(formula_refs) - cycle_members
    visited: set[str] = set()
    order: list[str] = []

    for root in sorted(formula_set):
        if root in visited:
            continue
        visited.add(root)
        frames: list[tuple[str, list[str], int]] = [
            (root, [d for d in sorted(deps.get(root, ())) if d in formula_set], 0)
        ]
        while frames:
            node, children, idx = frames[-1]
            if idx < len(children):
                frames[-1] = (node, children, idx + 1)
                child = children[idx]
                if child not in visited:
                    visited.add(child)
                    frames.append(
                        (child, [d for d in sorted(deps.get(child, ())) if d in formula_set], 0)
                    )
            else:
                frames.pop()
                order.append(node)
    return order


# Built-in pure-Python formula evaluator

_EvalVal = float | str | bool | None | _ExcelError | _Unevaluable


def _evaluate_workbook_builtin(
    *,
    cells: Mapping[str, CellRecord],
    asts: Mapping[str, _AstNode],
    topo_order: Sequence[str],
    sheet_lookup: Mapping[str, str],
    unresolvable: set[str],
    overrides: Mapping[str, CellValue] | None = None,
) -> dict[str, CellValue | _Unevaluable]:
    env: dict[str, _EvalVal] = {}
    for ref, rec in cells.items():
        if rec.formula is None or not rec.formula.strip():
            env[ref] = _to_eval_val(rec.cached_value, rec.data_type)
    if overrides:
        for ref, over_val in overrides.items():
            dtype = "e" if isinstance(over_val, str) and over_val in _ERROR_TOKENS else ""
            env[ref] = _to_eval_val(over_val, dtype)

    populated_bounds = _compute_populated_bounds(cells, tuple(sheet_lookup.values()))

    for ref in topo_order:
        if overrides and ref in overrides:
            continue
        if ref in unresolvable or ref not in asts:
            env[ref] = _UNEVALUABLE
            continue
        sheet_name, _ = _split_ref(ref)
        env[ref] = _eval_ast(
            asts[ref],
            current_sheet=sheet_name,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )

    results: dict[str, CellValue | _Unevaluable] = {}
    for ref, eval_val in env.items():
        if isinstance(eval_val, _ExcelError):
            results[ref] = eval_val.code
        else:
            results[ref] = eval_val
    for ref in unresolvable:
        results[ref] = _UNEVALUABLE
    return results


def _to_eval_val(val: CellValue, data_type: str) -> _EvalVal:
    if data_type == "e" and isinstance(val, str):
        return _ExcelError(val)
    if isinstance(val, str) and val in _ERROR_TOKENS:
        return _ExcelError(val)
    return val


def _eval_ast(
    node: _AstNode,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
    env: Mapping[str, _EvalVal],
) -> _EvalVal:
    if isinstance(node, _NumNode):
        return node.value
    if isinstance(node, _StrNode):
        return node.value
    if isinstance(node, _BoolNode):
        return node.value
    if isinstance(node, _ErrNode):
        return _ExcelError(node.code)
    if isinstance(node, _NameNode):
        return _UNEVALUABLE
    if isinstance(node, _CellNode):
        sh = _resolve_sheet(node.sheet, current_sheet, sheet_lookup)
        return env.get(f"{sh}!{node.coord}", None)
    if isinstance(node, _RangeNode):
        return _ExcelError("#VALUE!")
    if isinstance(node, _UnaryNode):
        sub = _eval_ast(
            node.operand,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(sub, (_ExcelError, _Unevaluable)):
            return sub
        num = _coerce_number(sub)
        if isinstance(num, _ExcelError):
            return num
        if node.op == "-":
            return -num
        if node.op == "%":
            return num / 100.0
        return num
    if isinstance(node, _BinaryNode):
        left = _eval_ast(
            node.left,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(left, (_ExcelError, _Unevaluable)):
            return left
        right = _eval_ast(
            node.right,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(right, (_ExcelError, _Unevaluable)):
            return right
        return _eval_binary_op(node.op, left, right)
    if isinstance(node, _FuncNode):
        return _eval_func(
            node,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
    return _UNEVALUABLE


def _coerce_number(val: _EvalVal) -> float | _ExcelError:
    if isinstance(val, _ExcelError):
        return val
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return 0.0
        try:
            return float(stripped)
        except ValueError:
            return _ExcelError("#VALUE!")
    return _ExcelError("#VALUE!")


def _coerce_bool(val: _EvalVal) -> bool | _ExcelError:
    if isinstance(val, _ExcelError):
        return val
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0.0
    if isinstance(val, str):
        up = val.strip().upper()
        if up == "TRUE":
            return True
        if up == "FALSE":
            return False
    return _ExcelError("#VALUE!")


def _coerce_text(val: _EvalVal) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _eval_binary_op(op: str, left: _EvalVal, right: _EvalVal) -> _EvalVal:
    if op == "&":
        return _coerce_text(left) + _coerce_text(right)

    if op in {"=", "<>", "<", "<=", ">", ">="}:
        if isinstance(left, (_ExcelError, _Unevaluable)):
            return left
        if isinstance(right, (_ExcelError, _Unevaluable)):
            return right
        cmp_val = _excel_compare(left, right)
        if op == "=":
            return cmp_val == 0
        if op == "<>":
            return cmp_val != 0
        if op == "<":
            return cmp_val < 0
        if op == "<=":
            return cmp_val <= 0
        if op == ">":
            return cmp_val > 0
        return cmp_val >= 0

    ln = _coerce_number(left)
    if isinstance(ln, _ExcelError):
        return ln
    rn = _coerce_number(right)
    if isinstance(rn, _ExcelError):
        return rn

    if op == "+":
        return ln + rn
    if op == "-":
        return ln - rn
    if op == "*":
        return ln * rn
    if op == "/":
        if rn == 0.0:
            return _ExcelError("#DIV/0!")
        return ln / rn
    if op == "^":
        try:
            res = float(ln**rn)
        except (ZeroDivisionError, ValueError, OverflowError):
            return _ExcelError("#NUM!")
        if isinstance(res, complex) or not math.isfinite(res):
            return _ExcelError("#NUM!")
        return res
    return _UNEVALUABLE


def _normalize_cmp_operand(
    val: CellValue,
    other: CellValue,
) -> float | str | bool:
    if val is None:
        if isinstance(other, bool):
            return False
        if isinstance(other, str):
            return ""
        return 0.0
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val
    return float(val)


def _excel_compare(left: CellValue, right: CellValue) -> int:
    l_norm = _normalize_cmp_operand(left, right)
    r_norm = _normalize_cmp_operand(right, left)

    l_rank = _excel_type_rank(l_norm)
    r_rank = _excel_type_rank(r_norm)
    if l_rank != r_rank:
        return -1 if l_rank < r_rank else 1

    if isinstance(l_norm, bool) and isinstance(r_norm, bool):
        return (1 if l_norm else 0) - (1 if r_norm else 0)
    if isinstance(l_norm, str) and isinstance(r_norm, str):
        lu, ru = l_norm.upper(), r_norm.upper()
        return -1 if lu < ru else (1 if lu > ru else 0)
    lf, rf = float(l_norm), float(r_norm)
    if math.isclose(lf, rf, rel_tol=0.0, abs_tol=1e-12):
        return 0
    return -1 if lf < rf else 1


def _excel_type_rank(val: float | str | bool) -> int:
    if isinstance(val, bool):
        return 3
    if isinstance(val, str):
        return 2
    return 1


def _expand_arg_values(
    arg: _AstNode,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
    env: Mapping[str, _EvalVal],
) -> tuple[list[_EvalVal], bool]:
    if isinstance(arg, _RangeNode):
        refs = _expand_range_refs(
            arg,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
        )
        return ([env.get(r, None) for r in refs], True)
    if isinstance(arg, _CellNode):
        sh = _resolve_sheet(arg.sheet, current_sheet, sheet_lookup)
        return ([env.get(f"{sh}!{arg.coord}", None)], True)
    return (
        [
            _eval_ast(
                arg,
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
        ],
        False,
    )


def _collect_numeric_args(
    args: Sequence[_AstNode],
    *,
    include_logical_and_text_in_refs: bool,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
    env: Mapping[str, _EvalVal],
) -> list[float] | _ExcelError | _Unevaluable:
    nums: list[float] = []
    for arg in args:
        vals, from_ref = _expand_arg_values(
            arg,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        for item in vals:
            if isinstance(item, (_ExcelError, _Unevaluable)):
                return item
            if from_ref:
                if item is None:
                    continue
                if isinstance(item, bool):
                    if include_logical_and_text_in_refs:
                        nums.append(1.0 if item else 0.0)
                elif isinstance(item, (int, float)):
                    nums.append(float(item))
                elif isinstance(item, str) and include_logical_and_text_in_refs:
                    nums.append(0.0)
            else:
                coerced = _coerce_number(item)
                if isinstance(coerced, _ExcelError):
                    return coerced
                nums.append(coerced)
    return nums


def _eval_func(
    node: _FuncNode,
    *,
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
    env: Mapping[str, _EvalVal],
) -> _EvalVal:
    fn = node.name
    args = node.args

    if fn in _VOLATILE_FUNCTIONS:
        return _UNEVALUABLE

    if fn == "TRUE" and not args:
        return True
    if fn == "FALSE" and not args:
        return False

    if fn == "IF":
        if len(args) < 2 or len(args) > 3:
            return _ExcelError("#VALUE!")
        cond_raw = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(cond_raw, (_ExcelError, _Unevaluable)):
            return cond_raw
        cond = _coerce_bool(cond_raw)
        if isinstance(cond, _ExcelError):
            return cond
        if cond:
            return _eval_ast(
                args[1],
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
        if len(args) == 3:
            return _eval_ast(
                args[2],
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
        return False

    if fn == "IFERROR":
        if len(args) != 2:
            return _ExcelError("#VALUE!")
        primary = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(primary, _Unevaluable):
            return primary
        if isinstance(primary, _ExcelError):
            return _eval_ast(
                args[1],
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
        return primary

    if fn in {"SUM", "AVERAGE", "MIN", "MAX", "MINA", "MAXA"}:
        include_extra = fn in {"MINA", "MAXA"}
        nums = _collect_numeric_args(
            args,
            include_logical_and_text_in_refs=include_extra,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(nums, (_ExcelError, _Unevaluable)):
            return nums
        if fn == "SUM":
            return float(sum(nums))
        if fn == "AVERAGE":
            return _ExcelError("#DIV/0!") if not nums else float(sum(nums) / len(nums))
        if fn in {"MIN", "MINA"}:
            return 0.0 if not nums else float(min(nums))
        return 0.0 if not nums else float(max(nums))

    if fn in {"COUNT", "COUNTA"}:
        count = 0
        for arg in args:
            vals, from_ref = _expand_arg_values(
                arg,
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
            for item in vals:
                if isinstance(item, _Unevaluable):
                    return item
                if fn == "COUNTA":
                    if item is not None:
                        count += 1
                elif isinstance(item, (int, float)) and not isinstance(item, bool):
                    count += 1
                elif not from_ref and isinstance(item, (bool, str)):
                    coerced = _coerce_number(item)
                    if not isinstance(coerced, _ExcelError):
                        count += 1
        return float(count)

    if fn in {"AND", "OR"}:
        if not args:
            return _ExcelError("#VALUE!")
        bools: list[bool] = []
        for arg in args:
            vals, from_ref = _expand_arg_values(
                arg,
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
            for item in vals:
                if isinstance(item, (_ExcelError, _Unevaluable)):
                    return item
                if from_ref and (item is None or isinstance(item, str)):
                    continue
                b = _coerce_bool(item)
                if isinstance(b, _ExcelError):
                    return b
                bools.append(b)
        if not bools:
            return _ExcelError("#VALUE!")
        return all(bools) if fn == "AND" else any(bools)

    if fn == "NOT":
        if len(args) != 1:
            return _ExcelError("#VALUE!")
        v = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(v, (_ExcelError, _Unevaluable)):
            return v
        b = _coerce_bool(v)
        return b if isinstance(b, _ExcelError) else (not b)

    if fn in {"ABS", "SQRT", "INT"}:
        if len(args) != 1:
            return _ExcelError("#VALUE!")
        v = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(v, (_ExcelError, _Unevaluable)):
            return v
        n = _coerce_number(v)
        if isinstance(n, _ExcelError):
            return n
        if fn == "ABS":
            return abs(n)
        if fn == "INT":
            return float(math.floor(n))
        return _ExcelError("#NUM!") if n < 0.0 else math.sqrt(n)

    if fn in {"ROUND", "ROUNDUP", "ROUNDDOWN"}:
        if len(args) not in {1, 2}:
            return _ExcelError("#VALUE!")
        val_raw = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(val_raw, (_ExcelError, _Unevaluable)):
            return val_raw
        num = _coerce_number(val_raw)
        if isinstance(num, _ExcelError):
            return num
        digits = 0
        if len(args) == 2:
            dig_raw = _eval_ast(
                args[1],
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
            if isinstance(dig_raw, (_ExcelError, _Unevaluable)):
                return dig_raw
            dig_num = _coerce_number(dig_raw)
            if isinstance(dig_num, _ExcelError):
                return dig_num
            digits = math.trunc(dig_num)
        mode = ROUND_HALF_UP if fn == "ROUND" else (ROUND_UP if fn == "ROUNDUP" else ROUND_DOWN)
        return _excel_round(num, digits, mode)

    if fn in {"MOD", "POWER"}:
        if len(args) != 2:
            return _ExcelError("#VALUE!")
        a_raw = _eval_ast(
            args[0],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(a_raw, (_ExcelError, _Unevaluable)):
            return a_raw
        b_raw = _eval_ast(
            args[1],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if isinstance(b_raw, (_ExcelError, _Unevaluable)):
            return b_raw
        an, bn = _coerce_number(a_raw), _coerce_number(b_raw)
        if isinstance(an, _ExcelError):
            return an
        if isinstance(bn, _ExcelError):
            return bn
        if fn == "MOD":
            return _ExcelError("#DIV/0!") if bn == 0.0 else float(an - bn * math.floor(an / bn))
        return _eval_binary_op("^", an, bn)

    if fn in {"SUMIF", "COUNTIF"}:
        return _eval_sumif_or_countif(
            fn=fn,
            args=args,
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )

    if fn == "SUMPRODUCT" and args:
        arrays: list[list[_EvalVal]] = []
        for arg in args:
            vals, _ = _expand_arg_values(
                arg,
                current_sheet=current_sheet,
                sheet_lookup=sheet_lookup,
                populated_bounds=populated_bounds,
                env=env,
            )
            arrays.append(vals)
        length = len(arrays[0])
        if any(len(arr) != length for arr in arrays):
            return _ExcelError("#VALUE!")
        total = 0.0
        for idx in range(length):
            prod = 1.0
            for arr in arrays:
                item = arr[idx]
                if isinstance(item, (_ExcelError, _Unevaluable)):
                    return item
                factor = (
                    float(item)
                    if isinstance(item, (int, float)) and not isinstance(item, bool)
                    else 0.0
                )
                prod *= factor
            total += prod
        return total

    return _UNEVALUABLE


def _excel_round(value: float, digits: int, rounding_mode: str) -> float | _ExcelError:
    try:
        dec = Decimal(str(value))
        quant = Decimal(10) ** (-digits)
        return float(dec.quantize(quant, rounding=rounding_mode))
    except (InvalidOperation, ValueError, OverflowError):
        return _ExcelError("#NUM!")


def _eval_sumif_or_countif(
    *,
    fn: str,
    args: Sequence[_AstNode],
    current_sheet: str,
    sheet_lookup: Mapping[str, str],
    populated_bounds: Mapping[str, tuple[int, int]],
    env: Mapping[str, _EvalVal],
) -> _EvalVal:
    if (fn == "COUNTIF" and len(args) != 2) or (fn == "SUMIF" and len(args) not in {2, 3}):
        return _ExcelError("#VALUE!")

    crit_cells, from_ref = _expand_arg_values(
        args[0],
        current_sheet=current_sheet,
        sheet_lookup=sheet_lookup,
        populated_bounds=populated_bounds,
        env=env,
    )
    if not from_ref:
        return _ExcelError("#VALUE!")

    criteria_val = _eval_ast(
        args[1],
        current_sheet=current_sheet,
        sheet_lookup=sheet_lookup,
        populated_bounds=populated_bounds,
        env=env,
    )
    if isinstance(criteria_val, (_ExcelError, _Unevaluable)):
        return criteria_val

    sum_cells = crit_cells
    if fn == "SUMIF" and len(args) == 3:
        sum_cells, sum_from_ref = _expand_arg_values(
            args[2],
            current_sheet=current_sheet,
            sheet_lookup=sheet_lookup,
            populated_bounds=populated_bounds,
            env=env,
        )
        if not sum_from_ref:
            return _ExcelError("#VALUE!")

    acc = 0.0
    hits = 0
    for idx, cell_val in enumerate(crit_cells):
        if isinstance(cell_val, _Unevaluable):
            return cell_val
        if _matches_excel_criteria(cell_val, criteria_val):
            hits += 1
            if fn == "SUMIF" and idx < len(sum_cells):
                s_item = sum_cells[idx]
                if isinstance(s_item, (_ExcelError, _Unevaluable)):
                    return s_item
                if isinstance(s_item, (int, float)) and not isinstance(s_item, bool):
                    acc += float(s_item)

    return float(hits) if fn == "COUNTIF" else acc


def _matches_excel_criteria(candidate: _EvalVal, criteria: _EvalVal) -> bool:
    if isinstance(candidate, (_ExcelError, _Unevaluable)) or isinstance(
        criteria, (_ExcelError, _Unevaluable)
    ):
        return False

    op = "="
    rhs: CellValue = criteria
    if isinstance(criteria, str):
        for prefix in ("<>", "<=", ">=", "<", ">", "="):
            if criteria.startswith(prefix):
                op = prefix
                raw_rhs = criteria[len(prefix) :].strip()
                rhs = _parse_criteria_literal(raw_rhs)
                break
        else:
            rhs = _parse_criteria_literal(criteria)

    if op == "=" and isinstance(rhs, str) and ("*" in rhs or "?" in rhs):
        if not isinstance(candidate, str):
            return False
        pattern = "^" + re.escape(rhs).replace(r"\*", ".*").replace(r"\?", ".") + "$"
        return re.match(pattern, candidate, flags=re.IGNORECASE) is not None

    if candidate is None:
        return op == "=" and (rhs is None or rhs == "")
    if rhs is None:
        return False

    if op in {"<", "<=", ">", ">="} and (
        not isinstance(candidate, (int, float))
        or isinstance(candidate, bool)
        or not isinstance(rhs, (int, float))
        or isinstance(rhs, bool)
    ):
        if isinstance(candidate, str) and isinstance(rhs, str):
            cmp_s = _excel_compare(candidate, rhs)
        else:
            return False
    else:
        cmp_s = _excel_compare(candidate, rhs)

    if op == "=":
        return cmp_s == 0
    if op == "<>":
        return cmp_s != 0
    if op == "<":
        return cmp_s < 0
    if op == "<=":
        return cmp_s <= 0
    if op == ">":
        return cmp_s > 0
    return cmp_s >= 0


def _parse_criteria_literal(text: str) -> float | str | bool:
    up = text.upper()
    if up == "TRUE":
        return True
    if up == "FALSE":
        return False
    try:
        return float(text)
    except ValueError:
        return text


# Backend resolution, headless LibreOffice runner, and perturbation utilities


def _resolve_backend(
    backend: RecalcBackend,
    soffice_path: str | None,
) -> tuple[RecalcBackendUsed, str | None, XlsxFinding | None]:
    if backend == "builtin":
        return ("builtin", None, None)

    located = _locate_soffice(soffice_path)
    if backend == "libreoffice":
        if located is None:
            err = XlsxFinding(
                kind="RECALC_BACKEND_ERROR",
                severity="ERROR",
                cell_ref="<workbook>",
                message=(
                    "LibreOffice recalculation backend was requested, "
                    "but soffice binary was not found."
                ),
                details={"soffice_path": soffice_path},
            )
            return ("none", None, err)
        return ("libreoffice", located, None)

    if located is not None:
        return ("libreoffice", located, None)
    return ("builtin", None, None)


def _locate_soffice(soffice_path: str | None) -> str | None:
    if soffice_path is not None:
        candidate = Path(soffice_path)
        if candidate.is_file():
            return str(candidate)
        return shutil.which(soffice_path)
    return shutil.which("soffice")


def _recalculate_with_libreoffice(
    *,
    source_path: Path,
    soffice_bin: str,
    perturbations: Sequence[InputPerturbation],
    max_uncompressed_bytes: int,
    timeout_seconds: float = 30.0,
) -> tuple[dict[str, CellValue], XlsxFinding | None]:
    with tempfile.TemporaryDirectory(prefix="xlsx_audit_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        staged_xlsx = tmp_root / "staged_input.xlsx"
        out_dir = tmp_root / "recalc_out"
        profile_dir = tmp_root / "lo_profile"
        out_dir.mkdir(parents=True, exist_ok=True)
        profile_dir.mkdir(parents=True, exist_ok=True)

        mutate_xlsx_inputs(
            source_path,
            staged_xlsx,
            perturbations,
            strip_dependent_caches=True,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )

        cmd = [
            soffice_bin,
            f"-env:UserInstallation={profile_dir.as_uri()}",
            "--headless",
            "--norestore",
            "--nolockcheck",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(staged_xlsx),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (
                {},
                XlsxFinding(
                    kind="RECALC_BACKEND_ERROR",
                    severity="ERROR",
                    cell_ref="<workbook>",
                    message=f"Headless soffice recalculation failed: {exc}",
                    details={"error": str(exc)},
                ),
            )

        recalc_file = out_dir / staged_xlsx.name
        if proc.returncode != 0 or not recalc_file.is_file():
            return (
                {},
                XlsxFinding(
                    kind="RECALC_BACKEND_ERROR",
                    severity="ERROR",
                    cell_ref="<workbook>",
                    message=(
                        f"Headless soffice exited with status {proc.returncode} "
                        f"without producing recalculated workbook."
                    ),
                    details={
                        "returncode": proc.returncode,
                        "stderr": proc.stderr.strip(),
                    },
                ),
            )

        reloaded = load_xlsx_cells(recalc_file, max_uncompressed_bytes=max_uncompressed_bytes)
        return ({ref: rec.cached_value for ref, rec in reloaded.items()}, None)


def _prepare_perturbations(
    *,
    perturbations: Sequence[InputPerturbation],
    norm_inputs: Sequence[str],
    cells: Mapping[str, CellRecord],
    default_sheet: str,
    sheet_lookup: Mapping[str, str],
) -> tuple[InputPerturbation, ...]:
    if perturbations:
        return tuple(
            InputPerturbation(
                cell_ref=_normalize_cell_ref(p.cell_ref, default_sheet, sheet_lookup),
                delta=p.delta,
                new_value=p.new_value,
            )
            for p in perturbations
        )

    generated: list[InputPerturbation] = []
    for ref in norm_inputs:
        cur = cells[ref].cached_value if ref in cells else None
        if isinstance(cur, bool):
            generated.append(InputPerturbation(cell_ref=ref, new_value=not cur))
        elif isinstance(cur, (int, float)):
            delta = max(1.0, abs(float(cur)) * 0.1)
            generated.append(InputPerturbation(cell_ref=ref, delta=delta))
        elif cur is None:
            generated.append(InputPerturbation(cell_ref=ref, delta=1.0))
        elif isinstance(cur, str):
            generated.append(InputPerturbation(cell_ref=ref, new_value=f"{cur}_mutated"))
    return tuple(generated)


def _compute_perturbed_value(old_val: CellValue, pert: InputPerturbation) -> CellValue:
    if pert.delta is not None:
        if old_val is None:
            return float(pert.delta)
        if isinstance(old_val, bool) or not isinstance(old_val, (int, float)):
            raise ValueError(
                f"cannot apply numeric delta={pert.delta} to non-numeric cell "
                f"{pert.cell_ref!r} with value {old_val!r}"
            )
        return float(old_val) + float(pert.delta)
    return pert.new_value


def _values_differ(a: CellValue, b: CellValue, tolerance: float) -> bool:
    if a is None and b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is not type(b) or a != b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return True
        return abs(float(a) - float(b)) > tolerance
    return a != b
