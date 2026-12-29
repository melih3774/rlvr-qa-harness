"""Tests for weighted rubric fault-sensitivity, cascade detection, and rank analysis."""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import math
import pickle
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from fractions import Fraction

import pytest

from rlvr_qa_harness.rubric import (
    CriterionSpec,
    RubricAuditReport,
    RubricFinding,
    SlipCase,
    audit_fault_matrix,
    evaluate_callable_rubric,
    load_rubric_matrix_spec,
    loads_rubric_json,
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


def _audit(
    criteria: Sequence[CriterionSpec],
    failures: Mapping[str, Sequence[str]],
    *,
    slips: Sequence[SlipCase] = (),
    golden_failed: Sequence[str] = (),
    noop_passed: Sequence[str] | None = None,
    ignore_rules: Sequence[str] = (),
) -> RubricAuditReport:
    """Audit a matrix given as ``slip_id -> failing criterion IDs``."""
    ids = [c.id for c in criteria]
    report = audit_fault_matrix(
        criteria,
        {cid: cid not in golden_failed for cid in ids},
        {sid: {cid: cid not in failing for cid in ids} for sid, failing in failures.items()},
        slips=slips,
        noop_verdicts=None if noop_passed is None else {cid: cid in noop_passed for cid in ids},
        ignore_rules=ignore_rules,
    )
    json.dumps(report.to_dict(), allow_nan=False)
    return report


def _umbrella_audit(
    signatures: Mapping[str, str],
    depends_on: Mapping[str, tuple[str, ...]] | None = None,
) -> RubricAuditReport:
    """Audit unit-weight criteria given as ``criterion_id -> one character per failing slip``."""
    deps = depends_on or {}
    criteria = [CriterionSpec(cid, 1.0, depends_on=deps.get(cid, ())) for cid in signatures]
    slip_ids = sorted(set("".join(signatures.values())))
    return _audit(
        criteria,
        {sid: [cid for cid, sig in signatures.items() if sid in sig] for sid in slip_ids},
    )


def _of_kind(report: RubricAuditReport, kind: str) -> list[RubricFinding]:
    return [f for f in report.findings if f.kind == kind]


def test_loads_rubric_json_keeps_exact_numbers() -> None:
    raw = loads_rubric_json('{"a": 0.1, "b": 3, "c": 1e2}')
    assert raw == {"a": Decimal("0.1"), "b": 3, "c": Decimal("1e2")}
    assert isinstance(raw["a"], Decimal)
    assert isinstance(raw["b"], int)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('{"golden": {}, "golden": {}}', "duplicate key 'golden'"),
        ('{"golden": {"c1": true, "c1": false}}', "duplicate key 'c1'"),
        ('{"criteria": [{"weight": NaN}]}', "constant NaN"),
        ('{"x": Infinity}', "constant Infinity"),
        ('{"x": -Infinity}', "constant -Infinity"),
        ("[1, 2]", "root must be an object"),
        ('{"x": 1e99999999999999999999}', "exponent range"),
        ("{", "Expecting"),
    ],
)
def test_loads_rubric_json_rejects_ambiguous_input(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        loads_rubric_json(text)


def test_numeric_fields_accept_decimal_and_reject_bool() -> None:
    crit = CriterionSpec.from_dict({"id": "c", "weight": Decimal("0.1")})
    assert crit.weight == 0.1
    assert isinstance(crit.weight, float)
    with pytest.raises(ValueError, match="weight"):
        CriterionSpec.from_dict({"id": "c", "weight": True})
    for field in ("min_expected_point_loss", "max_expected_point_loss"):
        with pytest.raises(ValueError, match=field):
            SlipCase.from_dict({"id": "s", field: True})
        with pytest.raises(ValueError, match=field):
            _audit([CriterionSpec("c", 1.0)], {}, slips=[SlipCase("s", **{field: True})])
    with pytest.raises(ValueError, match="weight"):
        _audit([CriterionSpec("c", True)], {})


def test_audit_accepts_decimal_and_int_values_from_direct_constructors() -> None:
    criteria = [
        CriterionSpec("a", Decimal("0.1")),
        CriterionSpec("b", Decimal("0.2")),
        CriterionSpec("c", 1),
    ]
    slip = SlipCase("s", max_expected_point_loss=Decimal("0.2"))
    report = _audit(criteria, {"s": ["a", "b"]}, slips=[slip])
    assert report.total_weight == 1.3
    assert _of_kind(report, "CASCADE_DOUBLE_CHARGE")[0].details["max_expected_point_loss"] == 0.2


@pytest.mark.parametrize("weight", ["NaN", "sNaN", "Infinity", "1e999999999", "1e-999999999"])
def test_unrepresentable_decimal_weight_is_invalid(weight: str) -> None:
    criteria = [
        CriterionSpec("bad", Decimal(weight)),
        CriterionSpec("ok", 1.0),
    ]
    report = _audit(criteria, {"s": ["ok"]})
    assert [f.subject for f in _of_kind(report, "INVALID_WEIGHT")] == ["bad"]
    assert report.total_weight == 1.0


def test_decimal_boundaries_have_no_float_drift() -> None:
    assert 0.1 + 0.2 > 0.3
    slip = SlipCase("s", max_expected_point_loss=0.3, min_expected_point_loss=0.3)
    criteria = [CriterionSpec("a", 0.1), CriterionSpec("b", 0.2), CriterionSpec("c", 0.7)]
    text = json.dumps(
        {
            "criteria": [c.to_dict() for c in criteria],
            "golden": {"a": True, "b": True, "c": True},
            "slips": [slip.to_dict()],
            "slip_verdicts": {"s": {"a": False, "b": False, "c": True}},
        }
    )
    for raw in (json.loads(text), loads_rubric_json(text)):
        loaded, golden, verdicts, slips, _ = load_rubric_matrix_spec(raw)
        assert loaded == tuple(criteria)
        assert slips == (slip,)
        report = audit_fault_matrix(loaded, golden, verdicts, slips=slips)
        assert report.slip_summaries[0].point_loss == 0.3
        assert report.total_weight == 1.0
        assert not _of_kind(report, "CASCADE_DOUBLE_CHARGE")
        assert not _of_kind(report, "UNDERPENALIZED_SLIP")

    # A difference far below the old 1e-9 tolerance is now visible.
    tight = SlipCase("s", max_expected_point_loss=0.2999999999999)
    assert _of_kind(_audit(criteria, {"s": ["a", "b"]}, slips=[tight]), "CASCADE_DOUBLE_CHARGE")


def test_noop_ratio_and_cascade_multiplier_boundaries_are_exact() -> None:
    criteria = [CriterionSpec(cid, 0.1) for cid in "abcdefghij"]
    assert not _of_kind(_audit(criteria, {}, noop_passed=["a", "b"]), "NOOP_INFLATION")
    assert _of_kind(_audit(criteria, {}, noop_passed=["a", "b", "c"]), "NOOP_INFLATION")

    weighted = [CriterionSpec("root", 0.15), CriterionSpec("x", 0.1), CriterionSpec("y", 0.05)]
    slips = [SlipCase("s", root_criteria=("root",))]
    at_limit = _audit(weighted, {"s": ["root", "x", "y"]}, slips=slips)
    assert not _of_kind(at_limit, "CASCADE_DOUBLE_CHARGE")
    weighted[2] = CriterionSpec("y", 0.0500000000001)
    over_limit = _audit(weighted, {"s": ["root", "x", "y"]}, slips=slips)
    assert _of_kind(over_limit, "CASCADE_DOUBLE_CHARGE")


def test_min_expected_point_loss_round_trip_and_positional_compatibility() -> None:
    slip = SlipCase.from_dict({"id": "s", "min_expected_point_loss": 2})
    assert slip.min_expected_point_loss == 2.0
    assert slip.to_dict()["min_expected_point_loss"] == 2.0
    assert SlipCase.from_dict(slip.to_dict()) == slip
    assert SlipCase.from_dict({"id": "s"}).min_expected_point_loss is None
    assert SlipCase("s", "d", ("c",), 1.0, ("wb",)).mutated_artifacts == ("wb",)


@pytest.mark.parametrize(
    ("deps", "cycles"),
    [
        ({"a": ("a",)}, [["a"]]),
        ({"a": ("b",), "b": ("a",)}, [["a", "b"]]),
        ({"a": ("b",), "b": ("c",), "c": ("a",)}, [["a", "b", "c"]]),
        ({"a": ("b",), "b": ("c",), "c": ("b",)}, [["b", "c"]]),
        ({"a": ("b", "c"), "b": ("a",), "c": ("a",)}, [["a", "b"], ["a", "c"]]),
        ({"a": ("b", "c"), "b": ("d",), "c": ("d",), "d": ()}, []),
    ],
)
def test_dependency_cycles(deps: dict[str, tuple[str, ...]], cycles: list[list[str]]) -> None:
    criteria = [CriterionSpec(cid, 1.0, depends_on=dep) for cid, dep in deps.items()]
    found = _of_kind(_audit(criteria, {}), "DEPENDENCY_CYCLE")
    assert [f.details["cycle"] for f in found] == cycles
    assert [f.subject for f in found] == ["->".join(c) for c in cycles]
    assert all(f.severity == "ERROR" for f in found)


def test_long_dependency_chain_does_not_recurse() -> None:
    size = 5000
    chain = [
        CriterionSpec(f"c{i}", 1.0, depends_on=(f"c{i + 1}",) if i + 1 < size else ())
        for i in range(size)
    ]
    assert [f.kind for f in _audit(chain, {}).findings] == ["EMPTY_SLIP_MATRIX"]
    chain[-1] = CriterionSpec(f"c{size - 1}", 1.0, depends_on=("c0",))
    assert len(_of_kind(_audit(chain, {}), "DEPENDENCY_CYCLE")[0].details["cycle"]) == size


def test_golden_fail_suppresses_slip_matrix_findings() -> None:
    criteria = [
        CriterionSpec("a", 1.0, artifact="wb"),
        CriterionSpec("b", 1.0),
        CriterionSpec("c", 1.0),
        CriterionSpec("dead", 1.0),
        CriterionSpec("memo", 1.0, artifact="memo", depends_on=("a",)),
        CriterionSpec("zero", 0.0, depends_on=("zero",)),
    ]
    failures = {"blind": [], "wide": ["a", "b", "c"], "narrow": ["c"], "partial": ["b"]}
    slips = [
        SlipCase("wide", root_criteria=("a", "dead"), mutated_artifacts=("wb",)),
        SlipCase("narrow", min_expected_point_loss=5.0, max_expected_point_loss=1.0),
    ]
    healthy = _audit(criteria, failures, slips=slips, noop_passed=["a", "b"])
    suppressed = {
        "BLIND_SPOT",
        "ROOT_CRITERION_UNTRIGGERED",
        "UNDERPENALIZED_SLIP",
        "ARTIFACT_DESYNC",
        "DEAD_CRITERION",
        "IMPLIED_CRITERION",
        "CONTRADICTORY_LOSS_BOUNDS",
    }
    assert suppressed <= {f.kind for f in healthy.findings}

    broken = _audit(criteria, failures, slips=slips, noop_passed=["a", "b"], golden_failed=["dead"])
    assert [f.kind for f in broken.findings] == [
        "INVALID_WEIGHT",
        "DEPENDENCY_CYCLE",
        "GOLDEN_FAIL",
        "NOOP_INFLATION",
    ]
    assert broken.golden_score == 4.0
    assert broken.slip_summaries == healthy.slip_summaries
    assert broken.matrix_rank == healthy.matrix_rank == 3
    assert broken.max_slip_loss == 3.0


def test_golden_fail_suppresses_cascade_and_duplicate_noise() -> None:
    criteria = [CriterionSpec(cid, 1.0) for cid in "abc"]
    failures = {"s": ["a", "b", "c"]}
    kinds = {f.kind for f in _audit(criteria, failures).findings}
    assert kinds == {"CASCADE_DOUBLE_CHARGE", "DUPLICATE_CRITERION"}
    broken = _audit(criteria, failures, golden_failed=["a"])
    assert [f.kind for f in broken.findings] == ["GOLDEN_FAIL"]


def test_root_criterion_untriggered() -> None:
    criteria = [CriterionSpec(cid, 1.0) for cid in "abc"]
    slips = [SlipCase("s", root_criteria=("a", "b"))]
    report = _audit(criteria, {"s": ["b", "c"]}, slips=slips)
    (finding,) = _of_kind(report, "ROOT_CRITERION_UNTRIGGERED")
    assert (finding.severity, finding.subject) == ("ERROR", "s")
    assert finding.details == {
        "root_criteria": ["a", "b"],
        "untriggered_roots": ["a"],
        "failing_criteria": ["b", "c"],
    }

    triggered = _audit(criteria, {"s": ["a", "b"]}, slips=slips)
    assert not _of_kind(triggered, "ROOT_CRITERION_UNTRIGGERED")
    blind = _audit(criteria, {"s": []}, slips=slips)
    assert _of_kind(blind, "BLIND_SPOT")
    assert not _of_kind(blind, "ROOT_CRITERION_UNTRIGGERED")


def test_underpenalized_slip() -> None:
    criteria = [CriterionSpec("a", 1.0), CriterionSpec("b", 9.0)]
    slips = [SlipCase("s", min_expected_point_loss=2.5)]
    (finding,) = _of_kind(_audit(criteria, {"s": ["a"]}, slips=slips), "UNDERPENALIZED_SLIP")
    assert (finding.severity, finding.subject) == ("ERROR", "s")
    assert finding.details == {
        "point_loss": 1.0,
        "min_expected_point_loss": 2.5,
        "failing_criteria": ["a"],
    }

    at_bound = [SlipCase("s", min_expected_point_loss=1.0)]
    assert not _of_kind(_audit(criteria, {"s": ["a"]}, slips=at_bound), "UNDERPENALIZED_SLIP")
    assert not _of_kind(_audit(criteria, {"s": []}, slips=slips), "UNDERPENALIZED_SLIP")


@pytest.mark.parametrize(
    ("low", "high", "reason"),
    [
        (-1.0, None, "negative"),
        (None, -1.0, "negative"),
        (math.inf, None, "not finite"),
        (None, math.nan, "not finite"),
        (3.0, 2.0, "exceeds max_expected_point_loss"),
        (10.5, None, "exceeds total weight"),
        (10.0, 10.0, None),
        (0.0, 0.0, None),
        (None, 50.0, None),
    ],
)
def test_per_slip_loss_bound_validity(
    low: float | None, high: float | None, reason: str | None
) -> None:
    criteria = [CriterionSpec("a", 4.0), CriterionSpec("b", 6.0)]
    slip = SlipCase("s", min_expected_point_loss=low, max_expected_point_loss=high)
    found = _of_kind(_audit(criteria, {"s": ["a"]}, slips=[slip]), "CONTRADICTORY_LOSS_BOUNDS")
    assert [f.subject for f in found] == ([] if reason is None else ["s"])
    assert all(reason is not None and reason in f.message for f in found)


def test_total_weight_bound_is_skipped_when_a_weight_is_invalid() -> None:
    criteria = [CriterionSpec("a", 4.0), CriterionSpec("b", 0.0)]
    slip = SlipCase("s", min_expected_point_loss=5.0)
    report = _audit(criteria, {"s": ["a"]}, slips=[slip])
    assert not _of_kind(report, "CONTRADICTORY_LOSS_BOUNDS")


def test_pairwise_loss_bounds() -> None:
    criteria = [CriterionSpec(cid, 2.0) for cid in "abc"]
    slips = [
        SlipCase("wide", max_expected_point_loss=1.0),
        SlipCase("narrow", min_expected_point_loss=2.0),
    ]
    report = _audit(criteria, {"wide": ["a", "b"], "narrow": ["a"]}, slips=slips)
    (finding,) = _of_kind(report, "CONTRADICTORY_LOSS_BOUNDS")
    assert (finding.severity, finding.subject) == ("ERROR", "narrow,wide")
    assert finding.details["slips"] == ["narrow", "wide"]

    equal = _audit(criteria, {"wide": ["a"], "narrow": ["a"]}, slips=slips)
    assert len(_of_kind(equal, "CONTRADICTORY_LOSS_BOUNDS")) == 1

    # The reverse inclusion and disjoint failures are both satisfiable.
    for failures in (
        {"wide": ["a"], "narrow": ["a", "b"]},
        {"wide": ["b"], "narrow": ["a"]},
    ):
        assert not _of_kind(_audit(criteria, failures, slips=slips), "CONTRADICTORY_LOSS_BOUNDS")

    consistent = [slips[0], SlipCase("narrow", min_expected_point_loss=1.0)]
    report = _audit(criteria, {"wide": ["a", "b"], "narrow": ["a"]}, slips=consistent)
    assert not _of_kind(report, "CONTRADICTORY_LOSS_BOUNDS")


def test_slip_with_invalid_bounds_is_excluded_from_pairwise_check() -> None:
    criteria = [CriterionSpec(cid, 2.0) for cid in "ab"]
    slips = [
        SlipCase("bad", min_expected_point_loss=3.0, max_expected_point_loss=1.0),
        SlipCase("other", min_expected_point_loss=2.0),
    ]
    report = _audit(criteria, {"bad": ["a"], "other": ["a"]}, slips=slips)
    assert [f.subject for f in _of_kind(report, "CONTRADICTORY_LOSS_BOUNDS")] == ["bad"]


def test_umbrella_overlap_reports_witnesses_and_suppresses_implications() -> None:
    report = _umbrella_audit({"x": "12", "total": "123", "y": "23", "sub": "1"})
    (finding,) = _of_kind(report, "UMBRELLA_OVERLAP")
    assert (finding.severity, finding.subject) == ("INFO", "total")
    assert finding.details == {
        "components": ["x", "y"],
        "witness_slips": {"x": ["1"], "y": ["3"]},
        "umbrella_slips": ["1", "2", "3"],
    }
    # Every "-> total" line is folded into the umbrella; the unrelated one remains.
    assert [f.subject for f in _of_kind(report, "IMPLIED_CRITERION")] == ["sub->x"]


def test_umbrella_prunes_candidate_made_redundant_by_later_picks() -> None:
    # Greedy takes "mid" first, then needs both "lo" and "hi", which cover "mid" together.
    report = _umbrella_audit({"mid": "2345", "lo": "123", "hi": "456", "total": "123456"})
    (finding,) = _of_kind(report, "UMBRELLA_OVERLAP")
    assert finding.details["components"] == ["lo", "hi"]
    assert finding.details["witness_slips"] == {"lo": ["1", "2", "3"], "hi": ["4", "5", "6"]}


def test_umbrella_requires_full_cover_by_distinct_proper_subsets() -> None:
    for signatures in (
        {"x": "1", "total": "123", "y": "2"},
        {"x": "123", "total": "123"},
        {"x": "124", "total": "123", "y": "3"},
    ):
        report = _umbrella_audit(signatures)
        assert "total" not in [f.subject for f in _of_kind(report, "UMBRELLA_OVERLAP")]
    partial = _umbrella_audit({"x": "1", "total": "123", "y": "2"})
    implied = [f.subject for f in _of_kind(partial, "IMPLIED_CRITERION")]
    assert implied == ["x->total", "y->total"]


def test_umbrella_excludes_transitive_ancestors() -> None:
    signatures = {"x": "1", "mid": "4", "y": "2", "total": "12"}
    assert _of_kind(_umbrella_audit(signatures), "UMBRELLA_OVERLAP")
    linked = _umbrella_audit(signatures, {"total": ("mid",), "mid": ("x",)})
    assert not _of_kind(linked, "UMBRELLA_OVERLAP")
    cyclic = _umbrella_audit(signatures, {"total": ("mid",), "mid": ("total",)})
    assert _of_kind(cyclic, "UMBRELLA_OVERLAP")


def test_umbrella_deduplicates_identical_masks() -> None:
    report = _umbrella_audit({"x": "1", "x_copy": "1", "y": "2", "total": "12"})
    (finding,) = _of_kind(report, "UMBRELLA_OVERLAP")
    assert finding.details["components"] == ["x", "y"]
    assert not _of_kind(report, "IMPLIED_CRITERION")


def test_umbrella_witnesses_are_private_for_every_small_matrix() -> None:
    subsets = ["1", "2", "3", "12", "13", "23"]
    for size in range(1, 5):
        for combo in itertools.combinations(subsets, size):
            signatures = {f"c{i}": sig for i, sig in enumerate(combo)}
            report = _umbrella_audit({**signatures, "total": "123"})
            found = [f for f in _of_kind(report, "UMBRELLA_OVERLAP") if f.subject == "total"]
            assert bool(found) == (set("".join(combo)) == set("123"))
            for finding in found:
                components = finding.details["components"]
                assert len(components) >= 2
                assert set("".join(signatures[c] for c in components)) == set("123")
                for cid in components:
                    others = "".join(signatures[c] for c in components if c != cid)
                    witnesses = finding.details["witness_slips"][cid]
                    assert witnesses == sorted(set(signatures[cid]) - set(others))
                    assert witnesses


def test_ignore_rules_filters_findings_and_passed() -> None:
    criteria = [CriterionSpec("a", 1.0), CriterionSpec("b", 1.0)]
    failures = {"blind": [], "s": ["a"]}
    assert not _audit(criteria, failures).passed
    report = _audit(criteria, failures, ignore_rules=["blind_spot"])
    assert report.passed
    assert [f.kind for f in report.findings] == ["DEAD_CRITERION"]
    assert _audit(criteria, failures, ignore_rules=["Blind_Spot, dead_criterion"]).findings == ()

    called = evaluate_callable_rubric(
        [CriterionSpec("positive", 1.0)],
        {"positive": lambda n: n > 0},
        1,
        {"missed": 2},
        ignore_rules=("BLIND_SPOT", "DEAD_CRITERION"),
    )
    assert called.findings == ()


def test_ignoring_umbrella_does_not_restore_implied_findings() -> None:
    criteria = [CriterionSpec(cid, 1.0) for cid in ("x", "y", "total")]
    failures = {"1": ["x", "total"], "2": ["y", "total"]}
    assert _audit(criteria, failures, ignore_rules=["UMBRELLA_OVERLAP"]).findings == ()


@pytest.mark.parametrize("key", ["criteria", "slips"])
@pytest.mark.parametrize(
    ("item", "type_name"), [(None, "NoneType"), ("c1", "str"), (3, "int"), ([], "list")]
)
def test_matrix_spec_rejects_non_object_items(key: str, item: object, type_name: str) -> None:
    valid = {"criteria": {"id": "c", "weight": 1}, "slips": {"id": "s"}}
    spec: dict[str, object] = {
        "criteria": [valid["criteria"]],
        "golden": {"c": True},
        "slips": [valid["slips"]],
        "slip_verdicts": {"s": {"c": False}},
    }
    load_rubric_matrix_spec(spec)
    spec[key] = [valid[key], item]
    message = f"matrix spec '{key}[1]' must be an object, got {type_name}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        load_rubric_matrix_spec(spec)


def test_duplicate_criterion_references_are_rejected() -> None:
    with pytest.raises(ValueError, match="depends_on contains duplicate criterion ID 'c1'"):
        CriterionSpec("c2", 1.0, depends_on=("c1", "c1"))
    with pytest.raises(ValueError, match="depends_on contains duplicate"):
        CriterionSpec.from_dict({"id": "c2", "weight": 1, "depends_on": ["c1", "c3", "c1"]})
    with pytest.raises(ValueError, match="root_criteria contains duplicate criterion ID 'c1'"):
        SlipCase("s", root_criteria=("c1", "c1"))
    with pytest.raises(ValueError, match="root_criteria contains duplicate"):
        SlipCase.from_dict({"id": "s", "root_criteria": ["c1", "c1"]})


def test_slip_metadata_without_verdicts_is_rejected() -> None:
    criteria = [CriterionSpec("a", 1.0)]
    message = "SlipCase 'typo' is missing from slip_verdicts"
    for failures in ({}, {"real": ["a"]}):
        with pytest.raises(ValueError, match=message):
            _audit(criteria, failures, slips=[SlipCase("typo")])
    with pytest.raises(ValueError, match=message):
        _audit(criteria, {"real": ["a"]}, slips=[SlipCase("typo")], golden_failed=["a"])
    with pytest.raises(ValueError, match=message):
        evaluate_callable_rubric(
            criteria, {"a": lambda n: n > 0}, 1, {"real": 0}, slips=[SlipCase("typo")]
        )


def test_empty_slip_matrix_warns_without_failing() -> None:
    criteria = [CriterionSpec("a", 1.0)]
    report = _audit(criteria, {})
    (finding,) = report.findings
    assert (finding.kind, finding.severity) == ("EMPTY_SLIP_MATRIX", "WARNING")
    assert (finding.subject, finding.details) == ("slip_verdicts", {})
    assert finding.message == (
        "No slip verdicts were supplied; fault sensitivity and criterion independence "
        "were not exercised."
    )
    assert report.passed

    assert _audit(criteria, {}, ignore_rules=["empty_slip_matrix"]).findings == ()
    assert not _of_kind(_audit(criteria, {"s": ["a"]}), "EMPTY_SLIP_MATRIX")
    broken = _audit(criteria, {}, golden_failed=["a"])
    assert [f.kind for f in broken.findings] == ["GOLDEN_FAIL"]


JUST_ABOVE = "0.10000000000000000001"


def _single_slip_kinds(weight: str, **bounds: str) -> list[str]:
    """Audit one failing criterion plus one unit-weight control, loaded from JSON text."""
    fields = "".join(f', "{name}": {value}' for name, value in bounds.items())
    raw = loads_rubric_json(
        f'''{{
            "criteria": [{{"id": "a", "weight": {weight}}}, {{"id": "b", "weight": 1}}],
            "golden": {{"a": true, "b": true}},
            "slips": [{{"id": "s"{fields}}}],
            "slip_verdicts": {{"s": {{"a": false, "b": true}}, "t": {{"a": true, "b": false}}}}
        }}'''
    )
    criteria, golden, verdicts, slips, _ = load_rubric_matrix_spec(raw)
    return [f.kind for f in audit_fault_matrix(criteria, golden, verdicts, slips=slips).findings]


def test_json_bounds_beyond_float_precision() -> None:
    assert float(JUST_ABOVE) == 0.1
    assert _single_slip_kinds(JUST_ABOVE, max_expected_point_loss="0.1") == [
        "CASCADE_DOUBLE_CHARGE"
    ]
    assert _single_slip_kinds("0.1", min_expected_point_loss=JUST_ABOVE) == ["UNDERPENALIZED_SLIP"]
    assert _single_slip_kinds(
        "0.1", min_expected_point_loss=JUST_ABOVE, max_expected_point_loss="0.1"
    ) == ["CONTRADICTORY_LOSS_BOUNDS", "UNDERPENALIZED_SLIP"]
    for weight in ("0.1", JUST_ABOVE):
        assert (
            _single_slip_kinds(
                weight, min_expected_point_loss=weight, max_expected_point_loss=weight
            )
            == []
        )


def test_pairwise_bounds_beyond_float_precision() -> None:
    criteria = [CriterionSpec("a", 1.0)]
    failures = {"low": ["a"], "high": ["a"]}
    high = SlipCase("high", max_expected_point_loss=Decimal("0.1"))
    above = SlipCase("low", min_expected_point_loss=Decimal(JUST_ABOVE))
    equal = SlipCase("low", min_expected_point_loss=Decimal("0.1"))
    found = _of_kind(_audit(criteria, failures, slips=[above, high]), "CONTRADICTORY_LOSS_BOUNDS")
    assert [f.subject for f in found] == ["low,high"]
    report = _audit(criteria, failures, slips=[equal, high])
    assert not _of_kind(report, "CONTRADICTORY_LOSS_BOUNDS")


def test_fraction_weights_and_thresholds_are_exact() -> None:
    third = Fraction(1, 3)
    assert Fraction(str(float(third))) != third
    criteria = [CriterionSpec(cid, third) for cid in "abc"]
    golden = dict.fromkeys("abc", True)
    noop = {"a": True, "b": False, "c": False}
    verdicts = {"s": dict.fromkeys("abc", False)}
    rooted = [SlipCase("s", root_criteria=("a",))]
    bounded = [dataclasses.replace(rooted[0], min_expected_point_loss=1, max_expected_point_loss=1)]

    def kinds(
        slips: Sequence[SlipCase], ratio: Decimal | Fraction, multiplier: Decimal | Fraction
    ) -> set[str]:
        report = audit_fault_matrix(
            criteria,
            golden,
            verdicts,
            slips=slips,
            noop_verdicts=noop,
            max_noop_ratio=ratio,
            max_cascade_multiplier=multiplier,
        )
        assert report.total_weight == 1.0
        json.dumps(report.to_dict(), allow_nan=False)
        return {f.kind for f in report.findings} - {"DUPLICATE_CRITERION"}

    assert kinds(bounded, third, Fraction(3)) == set()
    assert kinds(rooted, third, Fraction(3)) == set()
    below = Fraction(1, 10**30)
    assert kinds(rooted, third - below, Fraction(3)) == {"NOOP_INFLATION"}
    assert kinds(rooted, third, Decimal("2." + "9" * 25)) == {"CASCADE_DOUBLE_CHARGE"}

    called = evaluate_callable_rubric(
        criteria,
        {cid: (lambda cand, cid=cid: cid in cand) for cid in "abc"},
        "abc",
        {"s": ""},
        noop_candidate="a",
        max_noop_ratio=third - below,
        max_cascade_multiplier=Decimal(3),
    )
    assert _of_kind(called, "NOOP_INFLATION")


def test_exact_fields_stay_private_and_survive_copies() -> None:
    exact = Decimal(JUST_ABOVE)
    crit = CriterionSpec("a", exact, depends_on=())
    slip = SlipCase("s", min_expected_point_loss=exact, max_expected_point_loss=Fraction(1, 3))
    assert type(crit.weight) is float
    assert type(slip.min_expected_point_loss) is float
    assert type(slip.max_expected_point_loss) is float
    assert "_exact" not in repr(crit) + repr(slip)
    assert crit == CriterionSpec("a", 0.1)
    assert hash(crit) == hash(CriterionSpec("a", 0.1))
    json.dumps([crit.to_dict(), slip.to_dict()], allow_nan=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        crit.weight = 2.0  # type: ignore[misc]

    for clone in (copy.deepcopy(crit), pickle.loads(pickle.dumps(crit))):
        assert clone._exact_weight == Fraction(exact)
    # replace() copies the public float, so the caller must pass an exact value again.
    assert dataclasses.replace(crit, description="d")._exact_weight == Fraction(1, 10)
    assert dataclasses.replace(crit, weight=exact)._exact_weight == Fraction(exact)
    assert dataclasses.replace(slip, id="t").id == "t"
