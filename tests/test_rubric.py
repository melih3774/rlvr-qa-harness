"""Tests for weighted rubric fault-sensitivity, cascade detection, and rank analysis."""

from __future__ import annotations

import json
import math

import pytest

from rlvr_qa_harness.rubric import (
    CriterionSpec,
    SlipCase,
    audit_fault_matrix,
    evaluate_callable_rubric,
    load_rubric_matrix_spec,
)


def test_clean_follow_through_rubric_passes() -> None:
    criteria = [
        CriterionSpec("c1_rate", 4.0, "Applicable tariff rate", artifact="workbook"),
        CriterionSpec("c2_subtotal", 4.0, "Line subtotal with follow-through", artifact="workbook"),
        CriterionSpec(
            "c3_memo_match",
            2.0,
            "Memo cites workbook total",
            artifact="memo",
            depends_on=("c2_subtotal",),
        ),
    ]
    golden = {"c1_rate": True, "c2_subtotal": True, "c3_memo_match": True}
    noop = {"c1_rate": False, "c2_subtotal": False, "c3_memo_match": False}
    slips = [
        SlipCase("wrong_rate", root_criteria=("c1_rate",), max_expected_point_loss=4.0),
        SlipCase("broken_subtotal", root_criteria=("c2_subtotal",)),
        SlipCase("stale_memo", root_criteria=("c3_memo_match",)),
    ]
    slip_verdicts = {
        "wrong_rate": {"c1_rate": False, "c2_subtotal": True, "c3_memo_match": True},
        "broken_subtotal": {"c1_rate": True, "c2_subtotal": False, "c3_memo_match": True},
        "stale_memo": {"c1_rate": True, "c2_subtotal": True, "c3_memo_match": False},
    }

    report = audit_fault_matrix(
        criteria,
        golden,
        slip_verdicts,
        slips=slips,
        noop_verdicts=noop,
    )
    assert report.passed
    assert report.total_weight == 10.0
    assert report.golden_score == 10.0
    assert report.noop_score == 0.0
    assert report.matrix_rank == 3
    assert report.rank_deficiency == 0
    assert report.findings == ()


def test_detects_cascade_double_charge_duplicate_dead_blindspot_and_noop() -> None:
    criteria = [
        CriterionSpec("c1_root", 2.0, "Root unit conversion"),
        CriterionSpec("c2_dup", 3.0, "Identical check to c1"),
        CriterionSpec("c3_downstream", 5.0, "Hardcoded total without follow-through"),
        CriterionSpec("c4_dead", 2.0, "Format check that never fails"),
    ]
    golden = {"c1_root": True, "c2_dup": True, "c3_downstream": True, "c4_dead": True}
    # Noop gets c4_dead + c3_downstream = 7/12 = 58.3% (> 20% floor)
    noop = {"c1_root": False, "c2_dup": False, "c3_downstream": True, "c4_dead": True}
    slips = [
        SlipCase("unit_slip", root_criteria=("c1_root",)),
        SlipCase("uncaught_rounding_slip", root_criteria=("c3_downstream",)),
    ]
    slip_verdicts = {
        # Single 2-pt root slip breaks c1, c2, and c3 for 10 pts (5.0x > 2.0x)
        "unit_slip": {
            "c1_root": False,
            "c2_dup": False,
            "c3_downstream": False,
            "c4_dead": True,
        },
        # Blind spot: all pass
        "uncaught_rounding_slip": {
            "c1_root": True,
            "c2_dup": True,
            "c3_downstream": True,
            "c4_dead": True,
        },
    }

    report = audit_fault_matrix(
        criteria,
        golden,
        slip_verdicts,
        slips=slips,
        noop_verdicts=noop,
    )
    assert not report.passed
    kinds = {f.kind for f in report.findings}
    assert "NOOP_INFLATION" in kinds
    assert "CASCADE_DOUBLE_CHARGE" in kinds
    assert "BLIND_SPOT" in kinds
    assert "DEAD_CRITERION" in kinds
    assert "DUPLICATE_CRITERION" in kinds
    assert report.matrix_rank == 1
    assert report.rank_deficiency == 3


def test_cross_artifact_desync_and_json_loader() -> None:
    spec_dict = {
        "criteria": [
            {"id": "wb_npv", "weight": 5, "artifact": "workbook"},
            {
                "id": "memo_recommendation",
                "weight": 5,
                "artifact": "memo",
                "depends_on": ["wb_npv"],
            },
        ],
        "golden": {"wb_npv": True, "memo_recommendation": True},
        "slips": [
            {
                "id": "wb_only_edit",
                "root_criteria": ["wb_npv"],
                "mutated_artifacts": ["workbook"],
            }
        ],
        "slip_verdicts": {
            "wb_only_edit": {"wb_npv": False, "memo_recommendation": True},
        },
    }
    criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(spec_dict)
    report = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips, noop_verdicts=noop)
    assert any(f.kind == "ARTIFACT_DESYNC" for f in report.findings)


def test_evaluate_callable_rubric_and_validation_errors() -> None:
    criteria = [
        CriterionSpec("sum_ok", 5.0),
        CriterionSpec("margin_ok", 5.0),
    ]
    preds = {
        "sum_ok": lambda d: d["total"] == d["a"] + d["b"],
        "margin_ok": lambda d: round(d["margin"], 4) == round(d["total"] * 0.15, 4),
    }
    golden = {"a": 100.0, "b": 200.0, "total": 300.0, "margin": 45.0}
    noop = {"a": 0.0, "b": 0.0, "total": 1.0, "margin": 0.0}
    slips_cand = {
        "bad_sum_with_follow_through": {"a": 100.0, "b": 200.0, "total": 280.0, "margin": 42.0},
        "bad_margin": {"a": 100.0, "b": 200.0, "total": 300.0, "margin": 30.0},
    }
    report = evaluate_callable_rubric(
        criteria,
        preds,
        golden,
        slips_cand,
        noop_candidate=noop,
    )
    assert report.passed
    assert report.matrix_rank == 2

    with pytest.raises(ValueError, match="bool"):
        load_rubric_matrix_spec(
            {
                "criteria": [{"id": "c1", "weight": 1}],
                "golden": {"c1": 1},
                "slip_verdicts": {},
            }
        )


def test_invalid_zero_and_infinite_weights_avoid_zero_division_and_nan_json() -> None:
    criteria = [
        CriterionSpec("c_zero", 0.0, "Zero-weight root criterion"),
        CriterionSpec("c_inf", float("inf"), "Non-finite root criterion"),
        CriterionSpec("c_valid", 4.0, "Positive downstream criterion"),
    ]
    golden = {"c_zero": True, "c_inf": True, "c_valid": True}
    slips = [
        SlipCase("zero_root_slip", root_criteria=("c_zero",)),
        SlipCase("inf_root_slip", root_criteria=("c_inf",)),
    ]
    slip_verdicts = {
        "zero_root_slip": {"c_zero": False, "c_inf": True, "c_valid": False},
        "inf_root_slip": {"c_zero": True, "c_inf": False, "c_valid": False},
    }

    report = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips)
    assert not report.passed
    invalid_subjects = {f.subject for f in report.findings if f.kind == "INVALID_WEIGHT"}
    assert invalid_subjects == {"c_zero", "c_inf"}
    assert math.isfinite(report.total_weight)
    assert math.isfinite(report.golden_score)
    serialized = json.dumps(report.to_dict(), allow_nan=False)
    assert '"INVALID_WEIGHT"' in serialized
