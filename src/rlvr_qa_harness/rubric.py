"""Fault-sensitivity, cascade double-charging, and rank analysis for weighted rubrics.

Analyzes binary ``[slip x criterion]`` evaluation matrices to catch structural grading flaws
before benchmark deployment: failing golden baselines, inflated noop scores, zero-loss blind
spots, unexercised dead criteria, duplicate failure signatures, double-charging error cascades,
and cross-artifact desynchronization.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, TypeVar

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
]


@dataclass(frozen=True, slots=True)
class CriterionSpec:
    """Metadata and scoring weight for an atomic rubric criterion."""

    id: str
    weight: float
    description: str = ""
    artifact: str = "primary"
    depends_on: tuple[str, ...] = ()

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
            weight=_req_number(data.get("weight"), "CriterionSpec.weight"),
            description=str(data.get("description", "")),
            artifact=str(data.get("artifact", "primary")),
            depends_on=tuple(_req_str(item, "CriterionSpec.depends_on[]") for item in raw_deps),
        )


@dataclass(frozen=True, slots=True)
class SlipCase:
    """Single-fault perturbation case used to probe rubric sensitivity and isolation."""

    id: str
    description: str = ""
    root_criteria: tuple[str, ...] = ()
    max_expected_point_loss: float | None = None
    mutated_artifacts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "root_criteria": list(self.root_criteria),
            "max_expected_point_loss": self.max_expected_point_loss,
            "mutated_artifacts": list(self.mutated_artifacts),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SlipCase:
        raw_roots = data.get("root_criteria", ())
        if isinstance(raw_roots, (str, bytes)) or not isinstance(raw_roots, Sequence):
            raise ValueError("SlipCase.root_criteria must be a sequence of criterion IDs")
        raw_arts = data.get("mutated_artifacts", ())
        if isinstance(raw_arts, (str, bytes)) or not isinstance(raw_arts, Sequence):
            raise ValueError("SlipCase.mutated_artifacts must be a sequence of artifact names")
        max_loss_raw = data.get("max_expected_point_loss")
        max_loss = (
            None
            if max_loss_raw is None
            else _req_number(max_loss_raw, "SlipCase.max_expected_point_loss")
        )
        return cls(
            id=_req_str(data.get("id"), "SlipCase.id"),
            description=str(data.get("description", "")),
            root_criteria=tuple(_req_str(x, "SlipCase.root_criteria[]") for x in raw_roots),
            max_expected_point_loss=max_loss,
            mutated_artifacts=tuple(_req_str(x, "SlipCase.mutated_artifacts[]") for x in raw_arts),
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
    max_noop_ratio: float = 0.20,
    max_cascade_multiplier: float = 2.0,
    max_unscoped_failures: int = 2,
) -> RubricAuditReport:
    """Audit a weighted rubric against golden, optional noop, and single-fault slip verdicts."""
    if not criteria:
        raise ValueError("criteria sequence must be non-empty")

    crit_by_id: dict[str, CriterionSpec] = {}
    findings: list[RubricFinding] = []
    total_weight = 0.0

    for c in criteria:
        if c.id in crit_by_id:
            raise ValueError(f"duplicate criterion ID: {c.id!r}")
        crit_by_id[c.id] = c
        if not math.isfinite(c.weight) or c.weight <= 0.0:
            findings.append(
                RubricFinding(
                    kind="INVALID_WEIGHT",
                    severity="ERROR",
                    subject=c.id,
                    message=f"Criterion {c.id!r} has non-positive or non-finite weight {c.weight}.",
                    details={"weight": c.weight if math.isfinite(c.weight) else str(c.weight)},
                )
            )
        else:
            total_weight += c.weight

    for c in criteria:
        for dep in c.depends_on:
            if dep not in crit_by_id:
                raise ValueError(f"criterion {c.id!r} depends_on unknown criterion {dep!r}")

    crit_ids = tuple(c.id for c in criteria)

    # 1. Golden baseline check
    golden_score = 0.0
    golden_failed: list[str] = []
    for c in criteria:
        if c.id not in golden_verdicts:
            raise KeyError(f"golden_verdicts missing criterion {c.id!r}")
        if _req_bool(golden_verdicts[c.id], f"golden_verdicts[{c.id}]"):
            if math.isfinite(c.weight) and c.weight > 0.0:
                golden_score += c.weight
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
        noop_acc = 0.0
        noop_passed: list[str] = []
        for c in criteria:
            if c.id not in noop_verdicts:
                raise KeyError(f"noop_verdicts missing criterion {c.id!r}")
            if _req_bool(noop_verdicts[c.id], f"noop_verdicts[{c.id}]"):
                if math.isfinite(c.weight) and c.weight > 0.0:
                    noop_acc += c.weight
                noop_passed.append(c.id)
        noop_score = noop_acc
        noop_ratio = (noop_score / total_weight) if total_weight > 0 else 0.0
        if noop_ratio > max_noop_ratio + 1e-12:
            findings.append(
                RubricFinding(
                    kind="NOOP_INFLATION",
                    severity="ERROR",
                    subject="noop",
                    message=(
                        f"Noop baseline earns {noop_score:.2f}/{total_weight:.2f} "
                        f"({noop_ratio:.1%}), exceeding max_noop_ratio={max_noop_ratio:.1%}."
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
        slip_meta_map[sc.id] = sc

    ordered_slip_ids: list[str] = [sc.id for sc in slips if sc.id in slip_verdicts]
    for sid in slip_verdicts:
        if sid not in slip_meta_map:
            ordered_slip_ids.append(sid)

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
        earned = 0.0
        failing: list[str] = []
        row: list[int] = []
        for c in criteria:
            if c.id not in verdict_map:
                raise KeyError(f"slip_verdicts[{sid!r}] missing criterion {c.id!r}")
            passed_c = _req_bool(verdict_map[c.id], f"slip_verdicts[{sid}][{c.id}]")
            if passed_c:
                if math.isfinite(c.weight) and c.weight > 0.0:
                    earned += c.weight
                row.append(0)
            else:
                failing.append(c.id)
                fail_signatures[c.id].add(sid)
                row.append(1)

        binary_rows.append(row)
        loss = max(0.0, total_weight - earned)
        loss_ratio = (loss / total_weight) if total_weight > 0 else 0.0
        slip_summaries.append(
            SlipScoreSummary(
                slip_id=sid,
                earned_weight=earned,
                point_loss=loss,
                loss_ratio=loss_ratio,
                failing_criteria=tuple(failing),
            )
        )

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
            if (
                sc_meta.max_expected_point_loss is not None
                and loss > sc_meta.max_expected_point_loss + 1e-9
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
                            "max_expected_point_loss": sc_meta.max_expected_point_loss,
                            "failing_criteria": failing,
                        },
                    )
                )
            elif sc_meta.root_criteria:
                root_weight = sum(
                    crit_by_id[rc].weight
                    for rc in sc_meta.root_criteria
                    if math.isfinite(crit_by_id[rc].weight) and crit_by_id[rc].weight > 0.0
                )
                unscoped = [cid for cid in failing if cid not in sc_meta.root_criteria]
                if (
                    root_weight > 0.0
                    and unscoped
                    and loss > max_cascade_multiplier * root_weight + 1e-9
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
                                f"{max_cascade_multiplier:.2f}x)."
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

    # 4. Dead criteria, duplicate failure signatures, and strict implication
    if ordered_slip_ids:
        for c in criteria:
            if not fail_signatures[c.id] and c.id not in golden_failed:
                findings.append(
                    RubricFinding(
                        kind="DEAD_CRITERION",
                        severity="WARNING",
                        subject=c.id,
                        message=(
                            f"Criterion {c.id!r} passed across the golden reference and all "
                            f"{len(ordered_slip_ids)} slip cases."
                        ),
                        details={"weight": c.weight if math.isfinite(c.weight) else str(c.weight)},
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
                                "combined_weight": ca.weight + cb.weight,
                            },
                        )
                    )
                elif sig_a < sig_b and ca.id not in cb.depends_on:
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

    rank = _exact_rational_rank(binary_rows, len(criteria))
    rank_deficiency = len(criteria) - rank
    losses = [s.point_loss for s in slip_summaries]
    min_loss = min(losses) if losses else 0.0
    max_loss = max(losses) if losses else 0.0

    return RubricAuditReport(
        total_weight=total_weight,
        criterion_count=len(criteria),
        slip_count=len(ordered_slip_ids),
        golden_score=golden_score,
        noop_score=noop_score,
        min_slip_loss=min_loss,
        max_slip_loss=max_loss,
        matrix_rank=rank,
        rank_deficiency=rank_deficiency,
        slip_summaries=tuple(slip_summaries),
        findings=tuple(findings),
    )


def evaluate_callable_rubric(
    criteria: Sequence[CriterionSpec],
    predicates: Mapping[str, Callable[[T], bool]],
    golden_candidate: T,
    slip_candidates: Mapping[str, T],
    *,
    slips: Sequence[SlipCase] = (),
    noop_candidate: T | None = None,
    max_noop_ratio: float = 0.20,
    max_cascade_multiplier: float = 2.0,
    max_unscoped_failures: int = 2,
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
    )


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
    criteria = tuple(CriterionSpec.from_dict(item) for item in raw_criteria)

    raw_golden = data.get("golden")
    if not isinstance(raw_golden, Mapping):
        raise ValueError("matrix spec 'golden' must be a mapping of criterion_id -> bool")
    golden = {str(k): _req_bool(v, f"golden[{k}]") for k, v in raw_golden.items()}

    raw_slips_meta = data.get("slips", ())
    if isinstance(raw_slips_meta, (str, bytes)) or not isinstance(raw_slips_meta, Sequence):
        raise ValueError("matrix spec 'slips' must be a list of SlipCase objects")
    slips = tuple(SlipCase.from_dict(item) for item in raw_slips_meta)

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


# Private linear-algebra and schema helpers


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


def _req_number(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be an int or float, got {type(val).__name__}")
    return float(val)
