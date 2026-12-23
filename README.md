# rlvr-qa-harness

Adversarial quality-assurance checks for RLVR environments, programmatic code graders, and
multi-criterion rubric benchmarks.

Pure Python 3.11+ standard library (`zero` runtime dependencies).

## Motivation

Training and evaluating frontier agents on verifiable rewards (RLVR) or weighted rubrics fails
silently when the grading harness itself contains structural shortcuts or scoring defects:

1. **Rubric scoring pathologies (`rubric`)**: Single atomic slips cascade across multiple
   dependent criteria without follow-through tolerance (double-charging), unexercised criteria
   inflate the `noop` baseline floor above `0.20`, or cross-artifact checks (`workbook` vs.
   `memo`) fail to trip when only one deliverable is edited.
2. **Dead spreadsheet formulas (`xlsx_audit`)**: Graded `.xlsx` output cells hold hardcoded
   constants that match the static answer key, cache stale `<v>` values out of sync with `<f>`
   formulas, call volatile functions (`RAND`, `TODAY`, `INDIRECT`), or remain invariant across
   single-input perturbation sweeps.
3. **Grader isolation & answer-oracle leaks (`sandbox_probe`)**: Python test harnesses import
   candidate code in-process (exposing caller stack frames and `time` monkeypatching), compare
   discrete answers against non-stretched `sha256` digests inside a readable test file (~1.2M
   candidates/s brute-forceable in-sandbox even with a static salt), lack parent `timeout=`
   guards, or read verdicts over spoofable `stdout` pipes.
4. **Algebraic & SAT shortcut collapse (`shortcut`)**: Candidate bit-vector, mixer, or constraint
   tasks intended to test domain algorithms collapse in seconds when an agent writes an
   in-sandbox $\mathbb{F}_2$ Gaussian elimination script or a 200-line watched-literal CDCL SAT
   solver.

## Modules

- `rlvr_qa_harness.rubric`: Audits `[slip x criterion]` boolean fault matrices (`CriterionSpec`,
  `SlipCase`, `audit_fault_matrix`, `evaluate_callable_rubric`). Reports exact rational matrix
  rank over $\mathbb{Q}$, rank deficiency, `GOLDEN_FAIL`, `NOOP_INFLATION`, `BLIND_SPOT`,
  `DEAD_CRITERION`, `DUPLICATE_CRITERION`, `IMPLIED_CRITERION`, `CASCADE_DOUBLE_CHARGE`, and
  `ARTIFACT_DESYNC`.
- `rlvr_qa_harness.xlsx_audit`: Zero-dependency OpenXML `.xlsx` archive reader, ZipSlip /
  decompression-bomb guard, static formula-DAG analyzer, topological built-in Excel formula
  evaluator (`SUM`, `IF`, `IFERROR`, `ROUND`, `SUMIF`, `COUNTIF`, `SUMPRODUCT`, ranges, and
  cross-sheet references), and optional headless LibreOffice (`soffice`) recalculation backend
  for live input-perturbation sweeps.
- `rlvr_qa_harness.sandbox_probe`: Two-pass Python `ast` scanner (`audit_grader_source`,
  `audit_grader_path`, `estimate_hash_oracle_crack_seconds`) flagging
  `IN_PROCESS_SOLVER_IMPORT`, `DUCKTYPE_EQUALITY_ORACLE`, `WEAK_HASH_ANSWER_ORACLE`,
  `CHILD_CLOCK_TRUST`, `INNER_TIMEOUT_OVERFLOW` (with automatic `task.toml`
  `[verifier].timeout_sec` discovery), `UNGUARDED_ARTIFACT_SYMLINK`, `STDOUT_VERDICT_CHANNEL`,
  `UNSEEDED_RANDOMNESS`, and `MUTABLE_GLOBAL_TEST_DATA`.
- `rlvr_qa_harness.shortcut`: Self-contained two-watched-literal 1-UIP CDCL SAT solver
  (`MiniCDCL` with recursive conflict-clause minimization, VSIDS heap, phase saving, and Luby
  restarts), Tseitin bit-vector circuit compiler (`BitVecBuilder`), basis + sampled BLR/RREF
  $\mathbb{F}_2$ linearity / preimage probe (`probe_gf2_linearity`), and `run_shortcut_battery`.

## Installation

```bash
git clone https://github.com/melih3774/rlvr-qa-harness.git
cd rlvr-qa-harness
pip install .
pip install -e ".[dev]"  # pytest, ruff, mypy
```

## Python Quickstart

```python
from pathlib import Path
from rlvr_qa_harness import (
    BitVecBuilder,
    CriterionSpec,
    ShortcutTarget,
    SlipCase,
    audit_fault_matrix,
    audit_grader_source,
    audit_workbook,
    build_minimal_xlsx,
    run_shortcut_battery,
)

# 1. Rubric fault-sensitivity audit
criteria = [
    CriterionSpec("c1_rate", weight=4.0, artifact="workbook"),
    CriterionSpec("c2_total", weight=4.0, artifact="workbook"),
]
rubric_report = audit_fault_matrix(
    criteria,
    golden_verdicts={"c1_rate": True, "c2_total": True},
    noop_verdicts={"c1_rate": False, "c2_total": False},
    slips=[
        SlipCase("rate_slip", root_criteria=("c1_rate",)),
        SlipCase("total_slip", root_criteria=("c2_total",)),
    ],
    slip_verdicts={
        "rate_slip": {"c1_rate": False, "c2_total": True},
        "total_slip": {"c1_rate": True, "c2_total": False},
    },
)
assert rubric_report.passed and rubric_report.rank_deficiency == 0

# 2. OpenXML .xlsx live formula & input-mutation audit
wb_path = build_minimal_xlsx(
    Path("sample_model.xlsx"),
    {"Model": {"A1": (120.0, None), "A2": (30.0, None), "B1": (172.5, "ROUND((A1+A2)*1.15, 2)")}},
)
wb_report = audit_workbook(wb_path, mutable_inputs=["Model!A1"], graded_outputs=["Model!B1"])
assert wb_report.passed

# 3. Grader AST isolation check
findings = audit_grader_source("from solution import solve\n")
assert any(f.kind == "IN_PROCESS_SOLVER_IMPORT" for f in findings)

# 4. Anti-shortcut probe (16-bit ARX step collapses to pure-Python 1-UIP CDCL bit-blasting)
mask16 = 0xFFFF
secret = 0xBEEF
eval_arx = lambda x: (((x + 0x1234) & mask16) ^ ((x << 3) & mask16))


def blast_arx(bv: BitVecBuilder, x_bits: tuple[int, ...]) -> tuple[int, ...]:
    summed = bv.add_mod2w(x_bits, bv.const(0x1234, 16))
    return bv.xor_bits(summed, bv.shl(x_bits, 3))


battery = run_shortcut_battery(
    ShortcutTarget("arx16", 16, 16, eval_arx, eval_arx(secret), bitblast_fn=blast_arx)
)
assert battery.collapsed and eval_arx(battery.witness or 0) == eval_arx(secret)
```

## CLI Usage (`rlvr-qa`)

```bash
# Audit a JSON [slip x criterion] fault matrix
rlvr-qa rubric fault_matrix.json --max-noop-ratio 0.20 --max-cascade-multiplier 2.0

# Audit an .xlsx workbook for hardcoded outputs, stale caches, and dead formula branches
rlvr-qa xlsx model.xlsx -i Inputs!B2 -i Inputs!B3 -o Summary!F10 --backend auto

# Scan a Python grading harness or hidden_tests/ directory for reward-hacking vectors
rlvr-qa grader tests/hidden_tests/ --strict-warnings

# Run the built-in 1-UIP CDCL SAT solver on a DIMACS CNF encoding
rlvr-qa cnf instance.cnf --max-conflicts 50000 --time-limit 5.0 --json
```

| Exit Code | Meaning |
| ---: | :--- |
| `0` | Audit passed (or CNF run completed without `--fail-if-sat` / `--fail-on-budget` failure). |
| `1` | Invalid CLI flag, missing file, or malformed JSON / strict DIMACS input. |
| `2` | `ERROR` finding detected (`WARNING` under `--strict-warnings`), or CNF gate failed. |

## Limitations

- The built-in `.xlsx` evaluator covers standard arithmetic, comparison, range, conditional, and
  conditional-aggregation formulas (`SUM`, `AVERAGE`, `MIN`, `MAX`, `COUNT`, `COUNTA`, `ROUND`,
  `ROUNDUP`, `ROUNDDOWN`, `IF`, `IFERROR`, `AND`, `OR`, `NOT`, `SUMIF`, `COUNTIF`, `SUMPRODUCT`).
  Workbooks relying on lookup or financial functions (`XLOOKUP`, `INDEX`/`MATCH`, `IRR`) should
  run with LibreOffice installed (`--backend libreoffice`).
- `sandbox_probe` performs static AST analysis on Python grading scripts; container/OS-level
  isolation (read-only mounts, network namespaces, process subreapers) must still be enforced by
  the container runtime.

## License

MIT License ([LICENSE](LICENSE)).
