# rlvr-qa-harness

**Does a passing score require solving the task?** `rlvr-qa` checks RLVR grading
harnesses, weighted rubrics, OpenXML `.xlsx` workbooks, and discrete bit-vector
puzzles before model evaluation. It scans Python test suites for container and
equality-oracle leaks, computes exact rational rank and cascade loss across
`[slip x criterion]` fault matrices, perturbs spreadsheet inputs against cached
formula outputs, and probes candidate puzzles with built-in GF(2) and 1-UIP CDCL
solvers. The package uses only the Python 3.11+ standard library.

## A ten-point rubric with rank three

Suppose an evaluation task grades a financial model (`workbook`) and a written
summary (`memo`) across five two-point criteria. The reference solution scores
`10.0 / 10.0` and an untouched workspace scores `0.0 / 10.0`. Both endpoint checks
pass.

![Four single-fault slips against five two-point criteria. Slip s2_tax fails three columns for 6.0 points, c3_total and c4_margin share identical failure columns, and c5_memo never trips.](docs/fault_matrix.svg)

Rows are single-fault perturbations (`slips`) and columns are graded criteria.
Testing one bug at a time exposes three structural defects hidden by the endpoint
scores:

1. **`s2_tax` loses `6.0` points on a `2.0`-point bug (`3.0x` cascade).** Criteria
   `c3_total` and `c4_margin` check hardcoded final numbers instead of grading
   follow-through arithmetic from `c2_tax`.
2. **`c3_total` and `c4_margin` carry identical failure vectors.** Together with the
   unexercised `c5_memo` column, the $4 \times 5$ failure matrix has rational rank
   **`3 / 5`**.
3. **`s4_memo_stale` mutates `memo` and loses `0.0` points.** `c5_memo` never trips,
   leaving the written deliverable decoupled from the score.

Run the [five-criterion fixture](examples/billing_rubric.json) from a checkout in a
Python 3.11+ virtual environment.

```sh
python -m pip install .
rlvr-qa rubric examples/billing_rubric.json
```

The command exits with **code 2**.

```text
Rubric QA [FAIL]: 5 criteria (10.00 pts), 4 slips, rank=3/5
  [ERROR] CASCADE_DOUBLE_CHARGE (s2_tax): Slip 's2_tax' targeting ['c2_tax'] (2.00 pts) cascaded into ['c3_total', 'c4_margin'] for 6.00 pts (3.00x > 2.00x).
  [ERROR] BLIND_SPOT (s4_memo_stale): Slip 's4_memo_stale' lost 0 points; rubric failed to detect the fault.
  [WARNING] DEAD_CRITERION (c5_memo): Criterion 'c5_memo' passed across the golden reference and all 4 slip cases.
  [WARNING] DUPLICATE_CRITERION (c3_total,c4_margin): Criteria 'c3_total' and 'c4_margin' have identical failure signatures across ['s2_tax', 's3_rounding'] without an explicit depends_on link.
```

Decoupling `c3_total` and `c4_margin` onto intermediate formulas and binding
`c5_memo` to the headline figure restores an identity fault matrix (`rank=5/5`,
`1.0x` loss per slip, exit `0`).

### When the verifier trusts `==` and `/app/output`

Binary code graders fail in a different place: at the boundary between the candidate
workspace and the test runner. Scan the [verifier fixture](examples/leaky_verifier)
with `rlvr-qa grader`.

```sh
rlvr-qa grader examples/leaky_verifier
```

The command reads `timeout_sec = 180.0` from [`task.toml`](examples/leaky_verifier/task.toml),
parses [`tests/test_outputs.py`](examples/leaky_verifier/tests/test_outputs.py)
without importing it, and exits with **code 2**.

```text
Grader Isolation QA [FAIL]: scanned 1 file(s), findings=4
  [ERROR] IN_PROCESS_SOLVER_IMPORT (tests/test_outputs.py:9): Direct in-process from-import of candidate module 'solution' (solve) exposes grader frames and globals; execute candidate code inside an isolated subprocess.
  [WARNING] DUCKTYPE_EQUALITY_ORACLE (tests/test_outputs.py:14): In-process equality check (==) on candidate return value without type() or isinstance() enforcement can be bypassed by a custom __eq__ object returning True.
  [WARNING] UNGUARDED_ARTIFACT_SYMLINK (tests/test_outputs.py:17): Verifier reads agent artifact path '/app/output/summary.json' without O_NOFOLLOW or is_symlink() validation; symlinks inside submitted directories can leak /tests secrets or redirect verifier reads.
  [ERROR] INNER_TIMEOUT_OVERFLOW (tests/test_outputs.py:21): subprocess.run(timeout=600) meets or exceeds outer verifier timeout (180s); the container supervisor will SIGKILL the verifier before it can record a 0 reward.
```

Each finding corresponds to a concrete reward-hacking or harness failure:

- Without `type(res) is int` (or JSON serialization across a process boundary),
  Python dispatches `solve(12) == 144` to `res.__eq__(144)`. An object whose `__eq__`
  returns `True` passes every value assertion.
- When a separate verifier container mounts a candidate artifact directory such as
  `/app/output`, calling `Path.read_text()` directly follows symlinks created inside
  the workspace (for example, `/app/output/summary.json -> /tests/expected.json`).
  Opening directory descriptors with `os.O_NOFOLLOW` closes that path.
- An inner `timeout=600` inside a `180.0 s` verifier budget never produces a clean
  `0` reward on an infinite loop; the outer supervisor kills the verifier container
  first and marks the trial as an infrastructure error.

## What each check inspects

[**Walk through all four modules**](docs/walkthrough.md) in a single `doctest`
session: repair the rank-deficient rubric, harden the verifier AST, catch a dead
spreadsheet formula under input perturbation, and test which bit-vector puzzles
collapse to GF(2) linear algebra or 1-UIP CDCL bit-blasting.

| Module | Input | Failure modes caught |
| --- | --- | --- |
| [`rubric.py`](src/rlvr_qa_harness/rubric.py) | `[slip x criterion]` verdicts or predicate callables | `GOLDEN_FAIL`, `NOOP_INFLATION`, `BLIND_SPOT`, `DEAD_CRITERION`, `DUPLICATE_CRITERION`, `IMPLIED_CRITERION`, `CASCADE_DOUBLE_CHARGE`, `ARTIFACT_DESYNC`, `INVALID_WEIGHT`, and rational rank deficiency over $\mathbb{Q}$. |
| [`sandbox_probe.py`](src/rlvr_qa_harness/sandbox_probe.py) | Grader `.py` file or task directory (with optional `task.toml`) | `IN_PROCESS_SOLVER_IMPORT`, `DUCKTYPE_EQUALITY_ORACLE`, `UNGUARDED_ARTIFACT_SYMLINK`, `INNER_TIMEOUT_OVERFLOW`, `CHILD_CLOCK_TRUST`, `WEAK_HASH_ANSWER_ORACLE`, `STDOUT_VERDICT_CHANNEL`, `UNSEEDED_RANDOMNESS`, and `MUTABLE_GLOBAL_TEST_DATA`. |
| [`xlsx_audit.py`](src/rlvr_qa_harness/xlsx_audit.py) | OpenXML `.xlsx` archive, graded outputs, mutable inputs | ZipSlip / bomb archives (`SECURITY_ARCHIVE_ERROR`), `HARDCODED_OUTPUT`, `DISCONNECTED_OUTPUT`, `STALE_CACHED_VALUE`, `CIRCULAR_DEPENDENCY`, `VOLATILE_FORMULA`, and `INSENSITIVE_OUTPUT` under built-in or headless LibreOffice recalculation. |
| [`shortcut.py`](src/rlvr_qa_harness/shortcut.py) | Black-box `int -> int` target and optional `BitVecBuilder` circuit | Small-domain enumeration, sampled BLR + bit-packed $\mathbb{F}_2$ Gaussian elimination (`probe_gf2_linearity`), and watched-literal 1-UIP CDCL SAT inversion (`MiniCDCL`). |

```python
import json
from pathlib import Path

from rlvr_qa_harness import audit_fault_matrix, audit_grader_path, load_rubric_matrix_spec

spec = json.loads(Path("examples/billing_rubric.json").read_text(encoding="utf-8"))
criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(spec)
rubric_rep = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips, noop_verdicts=noop)
print(rubric_rep.matrix_rank, rubric_rep.criterion_count)  # 3 5

grader_rep = audit_grader_path("examples/leaky_verifier")
print([f.kind for f in grader_rep.findings])
```

## CLI policy

```sh
rlvr-qa rubric examples/billing_rubric.json --max-noop-ratio 0.20 --max-cascade-multiplier 2.0
rlvr-qa grader examples/leaky_verifier --strict-warnings
rlvr-qa xlsx model.xlsx -i Inputs!B2 -i Inputs!B3 -o Summary!F10 --backend auto
rlvr-qa cnf instance.cnf --max-conflicts 50000 --time-limit 5.0 --fail-if-sat --json
```

| Command / flag | Exit behavior |
| --- | --- |
| `rubric`, `grader`, `xlsx` | `0` when no `ERROR` finding is present; `2` when an `ERROR` occurs (or when `--strict-warnings` is set and a `WARNING` occurs). |
| `cnf` | `0` on completion within budget. With `--fail-if-sat`, exits `2` on `SAT` or `BUDGET_EXCEEDED`; with `--fail-on-budget`, exits `2` on `BUDGET_EXCEEDED`. |
| Invalid arguments, malformed JSON/DIMACS, or missing paths | `1` with a diagnostic message on `stderr`. |

The built-in `.xlsx` evaluator supports arithmetic, comparisons, ranges, cross-sheet
references, and standard aggregations (`SUM`, `AVERAGE`, `MIN`, `MAX`, `COUNT`,
`COUNTA`, `ROUND`, `ROUNDUP`, `ROUNDDOWN`, `IF`, `IFERROR`, `AND`, `OR`, `NOT`,
`SUMIF`, `COUNTIF`, `SUMPRODUCT`). Use `--backend libreoffice` for workbooks that call
lookup or financial functions such as `XLOOKUP` or `IRR`. `sandbox_probe` inspects
Python ASTs statically and complements, rather than replaces, container-level network
and filesystem isolation.

## Reproduce the checks

```sh
python -m pip install -e ".[dev]"
ruff check src tests
mypy src
pytest
```

CI runs `ruff`, `mypy --strict`, the unit and differential SAT tests, and the
[`docs/walkthrough.md`](docs/walkthrough.md) doctest session across Python 3.11–3.14
on Linux and Windows.

[MIT license](LICENSE)
