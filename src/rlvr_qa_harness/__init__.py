"""Adversarial quality-assurance toolkit for RLVR environments and rubric benchmarks."""

from .rubric import (
    CriterionSpec,
    FindingSeverity,
    RubricAuditReport,
    RubricFinding,
    RubricIssueKind,
    SlipCase,
    SlipScoreSummary,
    audit_fault_matrix,
    evaluate_callable_rubric,
    load_rubric_matrix_spec,
)

__version__ = "0.1.0"
