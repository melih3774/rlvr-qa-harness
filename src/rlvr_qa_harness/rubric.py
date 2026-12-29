"""Fault-sensitivity, cascade double-charging, and rank analysis for weighted rubrics.

Analyzes binary ``[slip x criterion]`` evaluation matrices to catch structural grading flaws
before benchmark deployment: failing golden baselines, inflated noop scores, zero-loss blind
spots, unexercised dead criteria, duplicate failure signatures, double-charging error cascades,
cross-artifact desynchronization, dependency cycles, contradictory loss bounds, and umbrella
criteria that restate the union of narrower ones.

Weights, loss bounds, and thresholds are compared as exact ``Fraction`` values, including
``Decimal`` and ``Fraction`` inputs beyond float precision; report fields stay ``float``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal, TypeVar

from ._suppress import normalize_rule_ids

__all__ = [
    "CriterionSpec",
    "FindingSeverity",
    "RubricAuditReport",
    "RubricFinding",
    "RubricIssueKind",
    "SlipCase",
    "SlipScoreSummary",
    "audit_fault_matrix",
    "evaluate_callable_rubric",
    "load_rubric_matrix_spec",
    "loads_rubric_json",
]

T = TypeVar("T")

FindingSeverity = Literal["ERROR", "WARNING", "INFO"]
RubricIssueKind = Literal[
    "GOLDEN_FAIL",
    "NOOP_INFLATION",
    "BLIND_SPOT",
    "DEAD_CRITERION",
    "DUPLICATE_CRITERION",
    "IMPLIED_CRITERION",
    "CASCADE_DOUBLE_CHARGE",
    "ARTIFACT_DESYNC",
    "INVALID_WEIGHT",
    "DEPENDENCY_CYCLE",
    "ROOT_CRITERION_UNTRIGGERED",
    "UNDERPENALIZED_SLIP",
    "CONTRADICTORY_LOSS_BOUNDS",
    "UMBRELLA_OVERLAP",
    "EMPTY_SLIP_MATRIX",
]

_Number = int | float | Decimal | Fraction


@dataclass(frozen=True, slots=True, init=False)
class CriterionSpec:
    """Metadata and scoring weight for an atomic rubric criterion.

    ``weight`` accepts ``Decimal`` and ``Fraction`` and reads back as ``float``. Audits use the
    exact value. ``to_dict`` and ``dataclasses.replace`` copy the public ``float``; to keep
    precision through ``replace``, pass the exact ``weight`` again.
    """

    id: str
    weight: float
    description: str = ""
    artifact: str = "primary"
    depends_on: tuple[str, ...] = ()
    # Exact weight, or None when it is non-finite.
    _exact_weight: Fraction | None = field(init=False, repr=False, compare=False, hash=False)

    # Written out so type checkers accept exact numbers while the attribute reads as float.
    def __init__(
        self,
        id: str,
        weight: _Number,
        description: str = "",
        artifact: str = "primary",
        depends_on: tuple[str, ...] = (),
    ) -> None:
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "artifact", artifact)
        object.__setattr__(self, "depends_on", depends_on)
        self.__post_init__()

    def __post_init__(self) -> None:
        weight = _check_number(self.weight, "CriterionSpec.weight")
        object.__setattr__(self, "_exact_weight", _exact(weight))
        object.__setattr__(self, "weight", _as_float(weight))
        _reject_duplicate_ids(self.depends_on, f"CriterionSpec {self.id!r} depends_on")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "weight": self.weight,
            "description": self.description,
            "artifact": self.artifact,
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CriterionSpec:
        raw_deps = data.get("depends_on", ())
        if isinstance(raw_deps, (str, bytes)) or not isinstance(raw_deps, Sequence):
            raise ValueError("CriterionSpec.depends_on must be a sequence of criterion IDs")
        return cls(
            id=_req_str(data.get("id"), "CriterionSpec.id"),
            weight=_check_number(data.get("weight"), "CriterionSpec.weight"),
            description=str(data.get("description", "")),
            artifact=str(data.get("artifact", "primary")),
            depends_on=tuple(_req_str(item, "CriterionSpec.depends_on[]") for item in raw_deps),
        )


@dataclass(frozen=True, slots=True, init=False)
class SlipCase:
    """Single-fault perturbation case used to probe rubric sensitivity and isolation.

    Loss bounds follow the same exact-input, ``float``-attribute rule as ``CriterionSpec.weight``.
    """

    id: str
    description: str = ""
    root_criteria: tuple[str, ...] = ()
    max_expected_point_loss: float | None = None
    mutated_artifacts: tuple[str, ...] = ()
    min_expected_point_loss: float | None = None
    # Exact bounds, or None when the bound is absent or non-finite.
    _exact_min_loss: Fraction | None = field(init=False, repr=False, compare=False, hash=False)
    _exact_max_loss: Fraction | None = field(init=False, repr=False, compare=False, hash=False)

    def __init__(
        self,
        id: str,
        description: str = "",
        root_criteria: tuple[str, ...] = (),
        max_expected_point_loss: _Number | None = None,
        mutated_artifacts: tuple[str, ...] = (),
        min_expected_point_loss: _Number | None = None,
    ) -> None:
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "root_criteria", root_criteria)
        object.__setattr__(self, "max_expected_point_loss", max_expected_point_loss)
        object.__setattr__(self, "mutated_artifacts", mutated_artifacts)
        object.__setattr__(self, "min_expected_point_loss", min_expected_point_loss)
        self.__post_init__()

    def __post_init__(self) -> None:
        for name, exact_name in (
            ("min_expected_point_loss", "_exact_min_loss"),
            ("max_expected_point_loss", "_exact_max_loss"),
        ):
            bound = _opt_number(getattr(self, name), f"SlipCase.{name}")
            object.__setattr__(self, exact_name, _exact(bound))
            object.__setattr__(self, name, None if bound is None else _as_float(bound))
        _reject_duplicate_ids(self.root_criteria, f"SlipCase {self.id!r} root_criteria")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "root_criteria": list(self.root_criteria),
            "max_expected_point_loss": self.max_expected_point_loss,
            "mutated_artifacts": list(self.mutated_artifacts),
            "min_expected_point_loss": self.min_expected_point_loss,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SlipCase:
        raw_roots = data.get("root_criteria", ())
        if isinstance(raw_roots, (str, bytes)) or not isinstance(raw_roots, Sequence):
            raise ValueError("SlipCase.root_criteria must be a sequence of criterion IDs")
        raw_arts = data.get("mutated_artifacts", ())
        if isinstance(raw_arts, (str, bytes)) or not isinstance(raw_arts, Sequence):
            raise ValueError("SlipCase.mutated_artifacts must be a sequence of artifact names")
        return cls(
            id=_req_str(data.get("id"), "SlipCase.id"),
            description=str(data.get("description", "")),
            root_criteria=tuple(_req_str(x, "SlipCase.root_criteria[]") for x in raw_roots),
            max_expected_point_loss=_opt_number(
                data.get("max_expected_point_loss"), "SlipCase.max_expected_point_loss"
            ),
            mutated_artifacts=tuple(_req_str(x, "SlipCase.mutated_artifacts[]") for x in raw_arts),
            min_expected_point_loss=_opt_number(
                data.get("min_expected_point_loss"), "SlipCase.min_expected_point_loss"
            ),
        )


@dataclass(frozen=True, slots=True)
class RubricFinding:
    """Diagnostic issue discovered while auditing a rubric fault matrix."""

    kind: RubricIssueKind
    severity: FindingSeverity
    subject: str
    message: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "subject": self.subject,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class SlipScoreSummary:
    """Score and failing-criterion breakdown for one single-fault slip case."""

    slip_id: str
    earned_weight: float
    point_loss: float
    loss_ratio: float
    failing_criteria: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slip_id": self.slip_id,
            "earned_weight": round(self.earned_weight, 6),
            "point_loss": round(self.point_loss, 6),
            "loss_ratio": round(self.loss_ratio, 6),
            "failing_criteria": list(self.failing_criteria),
        }


@dataclass(frozen=True, slots=True)
class RubricAuditReport:
    """Complete structural and fault-sensitivity audit report for a weighted rubric."""

    total_weight: float
    criterion_count: int
    slip_count: int
    golden_score: float
    noop_score: float | None
    min_slip_loss: float
    max_slip_loss: float
    matrix_rank: int
    rank_deficiency: int
    slip_summaries: tuple[SlipScoreSummary, ...]
    findings: tuple[RubricFinding, ...]

    @property
    def passed(self) -> bool:
        return not any(f.severity == "ERROR" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_weight": round(self.total_weight, 6),
            "criterion_count": self.criterion_count,
            "slip_count": self.slip_count,
            "golden_score": round(self.golden_score, 6),
            "noop_score": None if self.noop_score is None else round(self.noop_score, 6),
            "min_slip_loss": round(self.min_slip_loss, 6),
            "max_slip_loss": round(self.max_slip_loss, 6),
            "matrix_rank": self.matrix_rank,
            "rank_deficiency": self.rank_deficiency,
            "slip_summaries": [s.to_dict() for s in self.slip_summaries],
            "findings": [f.to_dict() for f in self.findings],
        }


def audit_fault_matrix(
    criteria: Sequence[CriterionSpec],
    golden_verdicts: Mapping[str, bool],
    slip_verdicts: Mapping[str, Mapping[str, bool]],
    *,
    slips: Sequence[SlipCase] = (),
    noop_verdicts: Mapping[str, bool] | None = None,
    max_noop_ratio: float | Decimal | Fraction = 0.20,
    max_cascade_multiplier: float | Decimal | Fraction = 2.0,
    max_unscoped_failures: int = 2,
    ignore_rules: Sequence[str] = (),
) -> RubricAuditReport:
    """Audit a weighted rubric against golden, optional noop, and single-fault slip verdicts.

    Findings come in a fixed order: ``INVALID_WEIGHT``, ``DEPENDENCY_CYCLE``, ``GOLDEN_FAIL``,
    ``NOOP_INFLATION``, ``EMPTY_SLIP_MATRIX``, invalid per-slip loss bounds, per-slip findings
    in slip order
    (``BLIND_SPOT`` alone, or ``ROOT_CRITERION_UNTRIGGERED``, ``UNDERPENALIZED_SLIP``,
    ``CASCADE_DOUBLE_CHARGE``, ``ARTIFACT_DESYNC``), pairwise loss-bound contradictions,
    ``DEAD_CRITERION``, ``DUPLICATE_CRITERION``/``IMPLIED_CRITERION``, ``UMBRELLA_OVERLAP``.

    When the golden reference fails, every finding derived from the slip matrix is withheld,
    because slip verdicts mean nothing against a broken baseline. Scores and rank are still
    reported. ``ignore_rules`` drops finding kinds from the final report. Every ``SlipCase``
    needs a row in ``slip_verdicts``.
    """
    if not criteria:
        raise ValueError("criteria sequence must be non-empty")
    _check_number(max_noop_ratio, "max_noop_ratio")
    _check_number(max_cascade_multiplier, "max_cascade_multiplier")
    # Fraction supports format specs such as ".1%" only from Python 3.12.
    noop_limit = _as_float(max_noop_ratio)
    cascade_limit = _as_float(max_cascade_multiplier)

    crit_by_id: dict[str, CriterionSpec] = {}
    findings: list[RubricFinding] = []
    # Exact weight per criterion; invalid weights contribute nothing to any score.
    exact_weights: dict[str, Fraction] = {}

    for c in criteria:
        if c.id in crit_by_id:
            raise ValueError(f"duplicate criterion ID: {c.id!r}")
        crit_by_id[c.id] = c
        exact_weight = c._exact_weight
        if exact_weight is None or exact_weight <= 0:
            exact_weights[c.id] = Fraction(0)
            findings.append(
                RubricFinding(
                    kind="INVALID_WEIGHT",
                    severity="ERROR",
                    subject=c.id,
                    message=f"Criterion {c.id!r} has non-positive or non-finite weight {c.weight}.",
                    details={"weight": _json_number(c.weight)},
                )
            )
        else:
            exact_weights[c.id] = exact_weight

    has_invalid_weight = bool(findings)
    total_exact = sum(exact_weights.values(), Fraction(0))
    total_weight = _as_float(total_exact)

    for c in criteria:
        for dep in c.depends_on:
            if dep not in crit_by_id:
                raise ValueError(f"criterion {c.id!r} depends_on unknown criterion {dep!r}")

    for cycle in _dependency_cycles(criteria, crit_by_id):
        findings.append(
            RubricFinding(
                kind="DEPENDENCY_CYCLE",
                severity="ERROR",
                subject="->".join(cycle),
                message=f"Criteria depend on each other in a cycle: {'->'.join(cycle)}.",
                details={"cycle": cycle},
            )
        )

    crit_ids = tuple(c.id for c in criteria)

    # 1. Golden baseline check
    golden_exact = Fraction(0)
    golden_failed: list[str] = []
    for c in criteria:
        if c.id not in golden_verdicts:
            raise KeyError(f"golden_verdicts missing criterion {c.id!r}")
        if _req_bool(golden_verdicts[c.id], f"golden_verdicts[{c.id}]"):
            golden_exact += exact_weights[c.id]
        else:
            golden_failed.append(c.id)

    if golden_failed:
        findings.append(
            RubricFinding(
                kind="GOLDEN_FAIL",
                severity="ERROR",
                subject="golden",
                message=(
                    f"Golden reference failed {len(golden_failed)} criterion/criteria: "
                    f"{', '.join(golden_failed)}."
                ),
                details={"failed_criteria": golden_failed},
            )
        )

    # 2. Optional noop / trivial submission floor check
    noop_score: float | None = None
    if noop_verdicts is not None:
        noop_exact = Fraction(0)
        noop_passed: list[str] = []
        for c in criteria:
            if c.id not in noop_verdicts:
                raise KeyError(f"noop_verdicts missing criterion {c.id!r}")
            if _req_bool(noop_verdicts[c.id], f"noop_verdicts[{c.id}]"):
                noop_exact += exact_weights[c.id]
                noop_passed.append(c.id)
        noop_score = _as_float(noop_exact)
        noop_ratio_exact = noop_exact / total_exact if total_exact > 0 else Fraction(0)
        noop_ratio = _as_float(noop_ratio_exact)
        if _exceeds(noop_ratio_exact, _exact(max_noop_ratio), noop_limit):
            findings.append(
                RubricFinding(
                    kind="NOOP_INFLATION",
                    severity="ERROR",
                    subject="noop",
                    message=(
                        f"Noop baseline earns {noop_score:.2f}/{total_weight:.2f} "
                        f"({noop_ratio:.1%}), exceeding max_noop_ratio={noop_limit:.1%}."
                    ),
                    details={
                        "noop_score": noop_score,
                        "noop_ratio": noop_ratio,
                        "passing_criteria": noop_passed,
                    },
                )
            )

    # Organize slip metadata in deterministic order
    slip_meta_map: dict[str, SlipCase] = {}
    for sc in slips:
        if sc.id in slip_meta_map:
            raise ValueError(f"duplicate SlipCase ID: {sc.id!r}")
        for rc in sc.root_criteria:
            if rc not in crit_by_id:
                raise ValueError(f"SlipCase {sc.id!r} references unknown root criterion {rc!r}")
        if sc.id not in slip_verdicts:
            raise ValueError(f"SlipCase {sc.id!r} is missing from slip_verdicts")
        slip_meta_map[sc.id] = sc

    ordered_slip_ids: list[str] = list(slip_meta_map)
    for sid in slip_verdicts:
        if sid not in slip_meta_map:
            ordered_slip_ids.append(sid)

    if not ordered_slip_ids and not golden_failed:
        findings.append(
            RubricFinding(
                kind="EMPTY_SLIP_MATRIX",
                severity="WARNING",
                subject="slip_verdicts",
                message=(
                    "No slip verdicts were supplied; fault sensitivity and criterion "
                    "independence were not exercised."
                ),
                details={},
            )
        )

    consistent_bounds: list[SlipCase] = []
    if not golden_failed:
        loss_cap = total_exact if total_exact > 0 and not has_invalid_weight else None
        for sc in slips:
            bound_finding = _loss_bound_finding(sc, loss_cap)
            if bound_finding is not None:
                findings.append(bound_finding)
            else:
                consistent_bounds.append(sc)

    # 3. Evaluate slip matrix, blind spots, double-charging cascades, and artifact desync
    fail_signatures: dict[str, set[str]] = {cid: set() for cid in crit_ids}
    binary_rows: list[list[int]] = []
    slip_summaries: list[SlipScoreSummary] = []

    # Precompute cross-artifact dependency expectations: if criterion B in artifact Y
    # depends_on criterion A in artifact X (X != Y), mutating X alone while B still passes
    # indicates missing or broken cross-artifact reconciliation.
    cross_dependents_by_artifact: dict[str, list[CriterionSpec]] = {}
    for c in criteria:
        for dep_id in c.depends_on:
            dep_c = crit_by_id[dep_id]
            if dep_c.artifact != c.artifact:
                cross_dependents_by_artifact.setdefault(dep_c.artifact, []).append(c)

    for sid in ordered_slip_ids:
        verdict_map = slip_verdicts[sid]
        earned_exact = Fraction(0)
        failing: list[str] = []
        row: list[int] = []
        for c in criteria:
            if c.id not in verdict_map:
                raise KeyError(f"slip_verdicts[{sid!r}] missing criterion {c.id!r}")
            passed_c = _req_bool(verdict_map[c.id], f"slip_verdicts[{sid}][{c.id}]")
            if passed_c:
                earned_exact += exact_weights[c.id]
                row.append(0)
            else:
                failing.append(c.id)
                fail_signatures[c.id].add(sid)
                row.append(1)

        binary_rows.append(row)
        loss_exact = total_exact - earned_exact
        loss = _as_float(loss_exact)
        loss_ratio = _as_float(loss_exact / total_exact) if total_exact > 0 else 0.0
        slip_summaries.append(
            SlipScoreSummary(
                slip_id=sid,
                earned_weight=_as_float(earned_exact),
                point_loss=loss,
                loss_ratio=loss_ratio,
                failing_criteria=tuple(failing),
            )
        )

        if golden_failed:
            continue

        if not failing:
            findings.append(
                RubricFinding(
                    kind="BLIND_SPOT",
                    severity="ERROR",
                    subject=sid,
                    message=f"Slip {sid!r} lost 0 points; rubric failed to detect the fault.",
                    details={"slip_id": sid},
                )
            )
            continue

        sc_meta = slip_meta_map.get(sid)
        if sc_meta is not None:
            untriggered = [rc for rc in sc_meta.root_criteria if rc not in failing]
            if untriggered:
                findings.append(
                    RubricFinding(
                        kind="ROOT_CRITERION_UNTRIGGERED",
                        severity="ERROR",
                        subject=sid,
                        message=(
                            f"Slip {sid!r} failed {failing} but its declared root criteria "
                            f"{untriggered} still passed."
                        ),
                        details={
                            "root_criteria": list(sc_meta.root_criteria),
                            "untriggered_roots": untriggered,
                            "failing_criteria": failing,
                        },
                    )
                )

            min_loss_exact = sc_meta._exact_min_loss
            if (
                sc_meta.min_expected_point_loss is not None
                and min_loss_exact is not None
                and loss_exact < min_loss_exact
            ):
                findings.append(
                    RubricFinding(
                        kind="UNDERPENALIZED_SLIP",
                        severity="ERROR",
                        subject=sid,
                        message=(
                            f"Slip {sid!r} lost only {loss:.2f} points across {failing}, below "
                            f"min_expected_point_loss={sc_meta.min_expected_point_loss:.2f}."
                        ),
                        details={
                            "point_loss": loss,
                            "min_expected_point_loss": _json_number(
                                sc_meta.min_expected_point_loss
                            ),
                            "failing_criteria": failing,
                        },
                    )
                )

            if sc_meta.max_expected_point_loss is not None and _exceeds(
                loss_exact, sc_meta._exact_max_loss, sc_meta.max_expected_point_loss
            ):
                findings.append(
                    RubricFinding(
                        kind="CASCADE_DOUBLE_CHARGE",
                        severity="ERROR",
                        subject=sid,
                        message=(
                            f"Slip {sid!r} lost {loss:.2f} points across {failing}, exceeding "
                            f"max_expected_point_loss={sc_meta.max_expected_point_loss:.2f}."
                        ),
                        details={
                            "point_loss": loss,
                            "max_expected_point_loss": _json_number(
                                sc_meta.max_expected_point_loss
                            ),
                            "failing_criteria": failing,
                        },
                    )
                )
            elif sc_meta.root_criteria:
                root_exact = sum((exact_weights[rc] for rc in sc_meta.root_criteria), Fraction(0))
                root_weight = _as_float(root_exact)
                unscoped = [cid for cid in failing if cid not in sc_meta.root_criteria]
                if (
                    root_exact > 0
                    and unscoped
                    and _exceeds(
                        loss_exact,
                        _exact(max_cascade_multiplier),
                        cascade_limit,
                        scale=root_exact,
                    )
                ):
                    findings.append(
                        RubricFinding(
                            kind="CASCADE_DOUBLE_CHARGE",
                            severity="ERROR",
                            subject=sid,
                            message=(
                                f"Slip {sid!r} targeting {list(sc_meta.root_criteria)} "
                                f"({root_weight:.2f} pts) cascaded into {unscoped} for "
                                f"{loss:.2f} pts ({loss / root_weight:.2f}x > "
                                f"{cascade_limit:.2f}x)."
                            ),
                            details={
                                "root_criteria": list(sc_meta.root_criteria),
                                "unscoped_failures": unscoped,
                                "root_weight": root_weight,
                                "point_loss": loss,
                            },
                        )
                    )
            elif len(failing) > max_unscoped_failures:
                findings.append(
                    RubricFinding(
                        kind="CASCADE_DOUBLE_CHARGE",
                        severity="WARNING",
                        subject=sid,
                        message=(
                            f"Unscoped slip {sid!r} failed {len(failing)} criteria ({failing}); "
                            f"verify downstream criteria award follow-through credit."
                        ),
                        details={"failing_criteria": failing, "point_loss": loss},
                    )
                )

            if sc_meta.mutated_artifacts:
                mut_set = set(sc_meta.mutated_artifacts)
                failing_set = set(failing)
                # Check if an upstream root in mutated_artifacts failed while a declared
                # cross-artifact dependent in an unmutated artifact still passed.
                desynced: list[str] = []
                for art in mut_set:
                    for dep_crit in cross_dependents_by_artifact.get(art, ()):
                        if (
                            dep_crit.artifact not in mut_set
                            and dep_crit.id not in failing_set
                            and any(
                                up in failing_set and crit_by_id[up].artifact in mut_set
                                for up in dep_crit.depends_on
                            )
                        ):
                            desynced.append(dep_crit.id)
                if desynced:
                    uniq_desync = sorted(set(desynced))
                    findings.append(
                        RubricFinding(
                            kind="ARTIFACT_DESYNC",
                            severity="WARNING",
                            subject=sid,
                            message=(
                                f"Slip {sid!r} mutated {sorted(mut_set)} and broke upstream "
                                f"inputs, but cross-artifact criteria {uniq_desync} "
                                f"remained passing."
                            ),
                            details={
                                "mutated_artifacts": sorted(mut_set),
                                "desynced_criteria": sorted(set(desynced)),
                            },
                        )
                    )

        elif len(failing) > max_unscoped_failures:
            findings.append(
                RubricFinding(
                    kind="CASCADE_DOUBLE_CHARGE",
                    severity="WARNING",
                    subject=sid,
                    message=(
                        f"Slip {sid!r} failed {len(failing)} criteria ({failing}); "
                        f"verify downstream criteria award follow-through credit."
                    ),
                    details={"failing_criteria": failing, "point_loss": loss},
                )
            )

    findings.extend(_pairwise_bound_findings(consistent_bounds, fail_signatures))

    # 4. Dead criteria, duplicate failure signatures, strict implication, and umbrella unions
    if ordered_slip_ids and not golden_failed:
        umbrella_findings = _umbrella_findings(
            criteria, crit_by_id, fail_signatures, ordered_slip_ids
        )
        # An umbrella finding already names its components, so the pairwise
        # component -> umbrella implications would only repeat it.
        umbrella_ids = {f.subject for f in umbrella_findings}

        for c in criteria:
            if not fail_signatures[c.id]:
                findings.append(
                    RubricFinding(
                        kind="DEAD_CRITERION",
                        severity="WARNING",
                        subject=c.id,
                        message=(
                            f"Criterion {c.id!r} passed across the golden reference and all "
                            f"{len(ordered_slip_ids)} slip cases."
                        ),
                        details={"weight": _json_number(c.weight)},
                    )
                )

        for idx_a in range(len(criteria)):
            ca = criteria[idx_a]
            sig_a = fail_signatures[ca.id]
            if not sig_a:
                continue
            for idx_b in range(idx_a + 1, len(criteria)):
                cb = criteria[idx_b]
                sig_b = fail_signatures[cb.id]
                if not sig_b:
                    continue
                explicit_link = (ca.id in cb.depends_on) or (cb.id in ca.depends_on)
                if sig_a == sig_b and not explicit_link:
                    findings.append(
                        RubricFinding(
                            kind="DUPLICATE_CRITERION",
                            severity="WARNING",
                            subject=f"{ca.id},{cb.id}",
                            message=(
                                f"Criteria {ca.id!r} and {cb.id!r} have identical failure "
                                f"signatures across {sorted(sig_a)} without an explicit "
                                f"depends_on link."
                            ),
                            details={
                                "criteria": [ca.id, cb.id],
                                "shared_slips": sorted(sig_a),
                                "combined_weight": _combined_weight(ca, cb),
                            },
                        )
                    )
                elif sig_a < sig_b and ca.id not in cb.depends_on:
                    if cb.id in umbrella_ids:
                        continue
                    findings.append(
                        RubricFinding(
                            kind="IMPLIED_CRITERION",
                            severity="INFO",
                            subject=f"{ca.id}->{cb.id}",
                            message=(
                                f"Every slip failing {ca.id!r} also fails {cb.id!r} "
                                f"({sorted(sig_a)} subset of {sorted(sig_b)})."
                            ),
                            details={"upstream": ca.id, "downstream": cb.id},
                        )
                    )
                elif sig_b < sig_a and cb.id not in ca.depends_on:
                    if ca.id in umbrella_ids:
                        continue
                    findings.append(
                        RubricFinding(
                            kind="IMPLIED_CRITERION",
                            severity="INFO",
                            subject=f"{cb.id}->{ca.id}",
                            message=(
                                f"Every slip failing {cb.id!r} also fails {ca.id!r} "
                                f"({sorted(sig_b)} subset of {sorted(sig_a)})."
                            ),
                            details={"upstream": cb.id, "downstream": ca.id},
                        )
                    )

        findings.extend(umbrella_findings)

    rank = _exact_rational_rank(binary_rows, len(criteria))
    rank_deficiency = len(criteria) - rank
    losses = [s.point_loss for s in slip_summaries]
    min_loss = min(losses) if losses else 0.0
    max_loss = max(losses) if losses else 0.0
    ignored = normalize_rule_ids(ignore_rules)

    return RubricAuditReport(
        total_weight=total_weight,
        criterion_count=len(criteria),
        slip_count=len(ordered_slip_ids),
        golden_score=_as_float(golden_exact),
        noop_score=noop_score,
        min_slip_loss=min_loss,
        max_slip_loss=max_loss,
        matrix_rank=rank,
        rank_deficiency=rank_deficiency,
        slip_summaries=tuple(slip_summaries),
        findings=tuple(f for f in findings if f.kind not in ignored),
    )


def evaluate_callable_rubric(
    criteria: Sequence[CriterionSpec],
    predicates: Mapping[str, Callable[[T], bool]],
    golden_candidate: T,
    slip_candidates: Mapping[str, T],
    *,
    slips: Sequence[SlipCase] = (),
    noop_candidate: T | None = None,
    max_noop_ratio: float | Decimal | Fraction = 0.20,
    max_cascade_multiplier: float | Decimal | Fraction = 2.0,
    max_unscoped_failures: int = 2,
    ignore_rules: Sequence[str] = (),
) -> RubricAuditReport:
    """Evaluate criterion predicates over golden/slip candidates and audit the fault matrix."""
    for c in criteria:
        if c.id not in predicates:
            raise KeyError(f"predicates missing callable for criterion {c.id!r}")

    golden_verdicts = {c.id: bool(predicates[c.id](golden_candidate)) for c in criteria}
    noop_verdicts = (
        None
        if noop_candidate is None
        else {c.id: bool(predicates[c.id](noop_candidate)) for c in criteria}
    )
    slip_verdicts = {
        sid: {c.id: bool(predicates[c.id](cand)) for c in criteria}
        for sid, cand in slip_candidates.items()
    }
    return audit_fault_matrix(
        criteria,
        golden_verdicts,
        slip_verdicts,
        slips=slips,
        noop_verdicts=noop_verdicts,
        max_noop_ratio=max_noop_ratio,
        max_cascade_multiplier=max_cascade_multiplier,
        max_unscoped_failures=max_unscoped_failures,
        ignore_rules=ignore_rules,
    )


def loads_rubric_json(text: str) -> dict[str, Any]:
    """Parse rubric matrix JSON with exact decimals, rejecting ambiguous or non-finite input.

    Non-integer numbers become ``Decimal``. Duplicate object keys, ``NaN``/``Infinity``
    constants, and a non-object root raise ``ValueError``.
    """
    try:
        raw = json.loads(
            text,
            parse_float=Decimal,
            parse_constant=_reject_nonfinite_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except InvalidOperation as exc:
        raise ValueError("rubric matrix JSON number exceeds the supported exponent range") from exc
    if not isinstance(raw, dict):
        raise ValueError("rubric matrix JSON root must be an object")
    return raw


def load_rubric_matrix_spec(
    data: Mapping[str, Any],
) -> tuple[
    tuple[CriterionSpec, ...],
    dict[str, bool],
    dict[str, dict[str, bool]],
    tuple[SlipCase, ...],
    dict[str, bool] | None,
]:
    """Parse a JSON-compatible dictionary into ``audit_fault_matrix`` inputs."""
    raw_criteria = data.get("criteria")
    if isinstance(raw_criteria, (str, bytes)) or not isinstance(raw_criteria, Sequence):
        raise ValueError("matrix spec 'criteria' must be a list of criterion objects")
    criteria = tuple(
        CriterionSpec.from_dict(_req_object(item, f"criteria[{idx}]"))
        for idx, item in enumerate(raw_criteria)
    )

    raw_golden = data.get("golden")
    if not isinstance(raw_golden, Mapping):
        raise ValueError("matrix spec 'golden' must be a mapping of criterion_id -> bool")
    golden = {str(k): _req_bool(v, f"golden[{k}]") for k, v in raw_golden.items()}

    raw_slips_meta = data.get("slips", ())
    if isinstance(raw_slips_meta, (str, bytes)) or not isinstance(raw_slips_meta, Sequence):
        raise ValueError("matrix spec 'slips' must be a list of SlipCase objects")
    slips = tuple(
        SlipCase.from_dict(_req_object(item, f"slips[{idx}]"))
        for idx, item in enumerate(raw_slips_meta)
    )

    raw_matrix = data.get("slip_verdicts")
    if not isinstance(raw_matrix, Mapping):
        raise ValueError("matrix spec 'slip_verdicts' must be a mapping of slip_id -> verdicts")
    slip_verdicts: dict[str, dict[str, bool]] = {}
    for sid, vmap in raw_matrix.items():
        if not isinstance(vmap, Mapping):
            raise ValueError(f"slip_verdicts[{sid!r}] must be a mapping")
        slip_verdicts[str(sid)] = {
            str(cid): _req_bool(val, f"slip_verdicts[{sid}][{cid}]") for cid, val in vmap.items()
        }

    raw_noop = data.get("noop")
    noop: dict[str, bool] | None = None
    if raw_noop is not None:
        if not isinstance(raw_noop, Mapping):
            raise ValueError("matrix spec 'noop' must be a mapping of criterion_id -> bool")
        noop = {str(k): _req_bool(v, f"noop[{k}]") for k, v in raw_noop.items()}

    return criteria, golden, slip_verdicts, slips, noop


# Private graph and loss-bound helpers


def _dependency_cycles(
    criteria: Sequence[CriterionSpec],
    crit_by_id: Mapping[str, CriterionSpec],
) -> list[list[str]]:
    """Return one cycle per back edge of an iterative DFS over ``depends_on``."""
    cycles: list[list[str]] = []
    done: set[str] = set()
    for root in criteria:
        if root.id in done:
            continue
        path = [root.id]
        path_index = {root.id: 0}
        stack: list[Iterator[str]] = [iter(dict.fromkeys(root.depends_on))]
        while stack:
            dep = next(stack[-1], None)
            if dep is None:
                stack.pop()
                finished = path.pop()
                del path_index[finished]
                done.add(finished)
            elif dep in path_index:
                cycles.append(path[path_index[dep] :])
            elif dep not in done:
                path_index[dep] = len(path)
                path.append(dep)
                stack.append(iter(dict.fromkeys(crit_by_id[dep].depends_on)))
    return cycles


def _dependency_ancestors(cid: str, crit_by_id: Mapping[str, CriterionSpec]) -> set[str]:
    """Return every criterion reachable from ``cid`` through ``depends_on``."""
    seen: set[str] = set()
    pending = list(crit_by_id[cid].depends_on)
    while pending:
        dep = pending.pop()
        if dep not in seen:
            seen.add(dep)
            pending.extend(crit_by_id[dep].depends_on)
    return seen


def _loss_bound_finding(sc: SlipCase, loss_cap: Fraction | None) -> RubricFinding | None:
    """Report loss bounds no slip could satisfy; ``loss_cap`` is the total weight if usable."""
    reasons: list[str] = []
    lower = sc._exact_min_loss
    upper = sc._exact_max_loss
    details: dict[str, Any] = {
        "slip_id": sc.id,
        "min_expected_point_loss": None,
        "max_expected_point_loss": None,
    }
    for name, raw, exact in (
        ("min_expected_point_loss", sc.min_expected_point_loss, lower),
        ("max_expected_point_loss", sc.max_expected_point_loss, upper),
    ):
        if raw is None:
            continue
        details[name] = _json_number(raw)
        if exact is None:
            reasons.append(f"{name}={raw} is not finite")
        elif exact < 0:
            reasons.append(f"{name}={raw} is negative")
    if lower is not None and loss_cap is not None and lower > loss_cap:
        details["total_weight"] = _as_float(loss_cap)
        reasons.append(
            f"min_expected_point_loss={sc.min_expected_point_loss} exceeds "
            f"total weight {_as_float(loss_cap)}"
        )
    if lower is not None and upper is not None and lower > upper:
        reasons.append(
            f"min_expected_point_loss={sc.min_expected_point_loss} exceeds "
            f"max_expected_point_loss={sc.max_expected_point_loss}"
        )
    if not reasons:
        return None
    return RubricFinding(
        kind="CONTRADICTORY_LOSS_BOUNDS",
        severity="ERROR",
        subject=sc.id,
        message=f"Slip {sc.id!r} declares unsatisfiable loss bounds: {'; '.join(reasons)}.",
        details=details,
    )


def _pairwise_bound_findings(
    slips: Sequence[SlipCase],
    fail_signatures: Mapping[str, set[str]],
) -> list[RubricFinding]:
    """Report slip pairs whose bounds contradict the inclusion of their failing criteria.

    If every criterion failing on ``sa`` also fails on ``sb``, then ``sa`` cannot lose more
    points than ``sb`` under any non-negative weights, so ``min(sa) > max(sb)`` is impossible.
    """
    masks = {
        sc.id: sum(1 << idx for idx, sig in enumerate(fail_signatures.values()) if sc.id in sig)
        for sc in slips
    }
    findings: list[RubricFinding] = []
    for idx, first in enumerate(slips):
        for second in slips[idx + 1 :]:
            # Each slip satisfies min <= max, so at most one orientation can contradict.
            for sa, sb in ((first, second), (second, first)):
                lower = sa._exact_min_loss
                upper = sb._exact_max_loss
                if lower is None or upper is None or lower <= upper:
                    continue
                if masks[sa.id] & masks[sb.id] != masks[sa.id]:
                    continue
                findings.append(
                    RubricFinding(
                        kind="CONTRADICTORY_LOSS_BOUNDS",
                        severity="ERROR",
                        subject=f"{sa.id},{sb.id}",
                        message=(
                            f"Every criterion failing on slip {sa.id!r} also fails on {sb.id!r}, "
                            f"but min_expected_point_loss={sa.min_expected_point_loss} of "
                            f"{sa.id!r} exceeds max_expected_point_loss="
                            f"{sb.max_expected_point_loss} of {sb.id!r}."
                        ),
                        details={
                            "slips": [sa.id, sb.id],
                            "min_expected_point_loss": _as_float(lower),
                            "max_expected_point_loss": _as_float(upper),
                        },
                    )
                )
    return findings


def _umbrella_findings(
    criteria: Sequence[CriterionSpec],
    crit_by_id: Mapping[str, CriterionSpec],
    fail_signatures: Mapping[str, set[str]],
    ordered_slip_ids: Sequence[str],
) -> list[RubricFinding]:
    """Report criteria whose failure set is exactly the union of narrower criteria."""
    masks = {
        cid: sum(1 << bit for bit, sid in enumerate(ordered_slip_ids) if sid in sig)
        for cid, sig in fail_signatures.items()
    }

    def slips_in(mask: int) -> list[str]:
        return [sid for bit, sid in enumerate(ordered_slip_ids) if mask >> bit & 1]

    findings: list[RubricFinding] = []
    for cu in criteria:
        target = masks[cu.id]
        if target.bit_count() < 2:
            continue
        ancestors = _dependency_ancestors(cu.id, crit_by_id)
        # Distinct proper-subset masks, each keyed to its first criterion in declaration order.
        candidates: dict[int, str] = {}
        union = 0
        for c in criteria:
            mask = masks[c.id]
            if mask and mask != target and mask & target == mask and c.id not in ancestors:
                candidates.setdefault(mask, c.id)
                union |= mask
        if union != target:
            continue

        chosen: list[int] = []
        uncovered = target
        while uncovered:
            # max() keeps the first maximum, so ties resolve to criterion order.
            gains = {mask: (mask & uncovered).bit_count() for mask in candidates}
            best = max(gains, key=gains.__getitem__)
            chosen.append(best)
            uncovered &= ~best
        for mask in tuple(chosen):
            if _union_except(chosen, mask) == target:
                chosen.remove(mask)

        # After pruning, each remaining component must fail on a slip no other component fails.
        private = {mask: mask & ~_union_except(chosen, mask) for mask in chosen}
        if len(chosen) < 2 or not all(private.values()):
            continue

        members = [mask for mask in candidates if mask in private]
        components = [candidates[mask] for mask in members]
        findings.append(
            RubricFinding(
                kind="UMBRELLA_OVERLAP",
                severity="INFO",
                subject=cu.id,
                message=(
                    f"Criterion {cu.id!r} fails on exactly the union of slips failing "
                    f"{components}; it may charge the same faults twice."
                ),
                details={
                    "components": components,
                    "witness_slips": {
                        candidates[mask]: slips_in(private[mask]) for mask in members
                    },
                    "umbrella_slips": slips_in(target),
                },
            )
        )
    return findings


def _union_except(masks: Sequence[int], excluded: int) -> int:
    union = 0
    for mask in masks:
        if mask != excluded:
            union |= mask
    return union


# Private linear-algebra, numeric, and schema helpers


def _exact_rational_rank(rows: Sequence[Sequence[int]], num_cols: int) -> int:
    """Compute exact rank over Q of an integer matrix via fraction-exact Gaussian elimination."""
    if not rows or num_cols == 0:
        return 0
    mat: list[list[Fraction]] = [[Fraction(v) for v in r] for r in rows]
    m = len(mat)
    pivot_row = 0
    for col in range(num_cols):
        if pivot_row >= m:
            break
        sel = -1
        for r in range(pivot_row, m):
            if mat[r][col] != 0:
                sel = r
                break
        if sel == -1:
            continue
        if sel != pivot_row:
            mat[pivot_row], mat[sel] = mat[sel], mat[pivot_row]
        piv = mat[pivot_row][col]
        for c in range(col, num_cols):
            mat[pivot_row][c] /= piv
        for r in range(m):
            if r != pivot_row and mat[r][col] != 0:
                factor = mat[r][col]
                for c in range(col, num_cols):
                    mat[r][c] -= factor * mat[pivot_row][c]
        pivot_row += 1
    return pivot_row


def _req_str(val: object, label: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return val


def _req_bool(val: object, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be a bool, got {type(val).__name__}")
    return val


def _req_object(item: object, label: str) -> Mapping[str, Any]:
    if not isinstance(item, Mapping):
        raise ValueError(f"matrix spec '{label}' must be an object, got {type(item).__name__}")
    return item


def _reject_duplicate_ids(ids: Sequence[str], label: str) -> None:
    seen: set[str] = set()
    for cid in ids:
        if cid in seen:
            raise ValueError(f"{label} contains duplicate criterion ID {cid!r}")
        seen.add(cid)


def _check_number(val: object, label: str) -> _Number:
    if isinstance(val, bool) or not isinstance(val, (int, float, Decimal, Fraction)):
        raise ValueError(f"{label} must be an int or float, got {type(val).__name__}")
    return val


def _opt_number(val: object, label: str) -> _Number | None:
    return None if val is None else _check_number(val, label)


def _as_float(val: _Number) -> float:
    """Convert to ``float``, mapping out-of-range magnitudes to infinity and sNaN to NaN."""
    try:
        return float(val)
    except OverflowError:
        return math.inf if val > 0 else -math.inf
    except ValueError:
        return math.nan


def _exact(val: _Number | None) -> Fraction | None:
    """Return the exact rational value, or ``None`` when absent or outside the float range.

    ``str`` of a float is its shortest round-trip decimal, so ``0.1`` maps to exactly ``1/10``.
    Checking the float range first also keeps a ``Decimal`` such as ``1e-999999999`` from
    expanding into a billion-digit denominator.
    """
    if val is None:
        return None
    approx = _as_float(val)
    if not math.isfinite(approx):
        return None
    if approx == 0.0:
        return Fraction(0)
    return Fraction(str(approx)) if isinstance(val, float) else Fraction(val)


def _exceeds(
    value: Fraction, exact_limit: Fraction | None, limit: float, *, scale: Fraction | None = None
) -> bool:
    """Compare ``value > exact_limit * scale``; ``limit`` decides when it is infinite or NaN."""
    if exact_limit is None:
        return limit == -math.inf
    return value > (exact_limit if scale is None else exact_limit * scale)


def _json_number(val: float) -> float | str:
    """Return a strict-JSON value: non-finite numbers become strings."""
    return val if math.isfinite(val) else str(val)


def _combined_weight(a: CriterionSpec, b: CriterionSpec) -> float | str:
    exact_a, exact_b = a._exact_weight, b._exact_weight
    if exact_a is None or exact_b is None:
        return _json_number(a.weight + b.weight)
    return _json_number(_as_float(exact_a + exact_b))


def _reject_nonfinite_constant(name: str) -> Any:
    raise ValueError(f"rubric matrix JSON contains non-finite constant {name}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"rubric matrix JSON contains duplicate key {key!r}")
        out[key] = value
    return out
