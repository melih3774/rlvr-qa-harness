# rlvr-qa-harness

`rlvr-qa` tests the grader before you run a model evaluation. Introduce one
mistake at a time and see which checks catch it and how many points it costs.

## Six points off for a tax error, none for a stale memo

The [billing rubric](examples/billing_rubric.json) gives two points each for
parsing quantities, calculating tax, computing the total and margin, and reporting
the total in a memo. The reference earns 10/10. An empty submission earns 0/10.

Now change one thing at a time. Each row below is one such change (a *slip*).
A **FAIL** means the criterion deducted its two points.

![The tax slip loses six points across tax, total and margin. Rounding loses four. A stale memo still earns full credit.](docs/fault_matrix.svg)

A single tax error trips three checks. If the invoice uses the wrong tax but
adds it correctly, should it also lose points for arithmetic? In the last row,
the memo still earns full credit even though it quotes the wrong total.

### Reproduce the score

From a checkout, install into a Python 3.11+ virtual environment. The package has
no third-party runtime dependencies.

```sh
python -m pip install .
rlvr-qa rubric examples/billing_rubric.json
```

The fixture contains **recorded verdicts**. The CLI reads those verdicts and
reports a failed audit (exit code `2`).

```text
Rubric QA [FAIL]: 5 criteria (10.00 pts), 4 slips, rank=3/5
```

| Finding | What to review |
| --- | --- |
| `CASCADE_DOUBLE_CHARGE` | The tax slip loses 3× its weight, above the default 2× limit. |
| `BLIND_SPOT` | Changing the memo alone costs zero points. |
| `DEAD_CRITERION` | No slip in this sample fails the memo check. |
| `DUPLICATE_CRITERION` | Total and margin fail on exactly the same two slips. |

A slip can also carry `min_expected_point_loss`. The audit then reports a slip
that loses too little (`UNDERPENALIZED_SLIP`), a slip whose named root criterion
still passes (`ROOT_CRITERION_UNTRIGGERED`), bounds that no weighting can satisfy
(`CONTRADICTORY_LOSS_BOUNDS`) and cycles in `depends_on` (`DEPENDENCY_CYCLE`).
Weights and bounds are compared as exact decimals, so 0.1 + 0.2 equals 0.3.
The CLI rejects a rubric file with duplicate keys or `NaN`.

The matrix has rank three over the rationals. Four slips could never establish
five independent columns. Add a margin-only mistake, then check each calculation
against the values the submission actually used.
[The executable walkthrough](docs/walkthrough.md) does this with Python
predicates and checks that each mistake now costs two points.

## Choose a check

| You have | Start with | What you get |
| --- | --- | --- |
| Weighted criteria and sample submissions | [`rubric`](src/rlvr_qa_harness/rubric.py) | Per-slip losses, failure patterns and exact matrix rank. Use `evaluate_callable_rubric` to run your own predicates. |
| A Python verifier | [`grader`](src/rlvr_qa_harness/sandbox_probe.py) | File and line numbers for thirteen static rules. The scanner parses source without importing it. |
| A task directory | [`task`](src/rlvr_qa_harness/task_bundle.py) | The same rules plus eight that cross `task.toml`, the Dockerfile and `tests/test.sh`. Nothing is built or run. |
| An Excel workbook | [`xlsx`](src/rlvr_qa_harness/xlsx_audit.py) | Formula dependencies, cache discrepancies and the outputs that change when inputs move. |
| A constraint problem | [`cnf`](src/rlvr_qa_harness/shortcut.py) | SAT, UNSAT or a budget limit for DIMACS input. The Python API also probes small functions for shortcuts. |

### Read a verifier report

```sh
rlvr-qa grader examples/leaky_verifier
```

The [example verifier](examples/leaky_verifier/tests/test_outputs.py) imports
the submission on line 9 and compares its return value with `144` on line 14.
That makes the comparison depend on the submitted object's equality method.
Line 17 reads an artifact through a path that may follow a symlink. Line 21
gives a child 600 seconds inside a [180-second verifier budget](examples/leaky_verifier/task.toml).

These four findings produce exit code `2`. Treat a clean scan as a starting
point for review. For example, the scanner recognizes some guards anywhere in
a file and cannot tell whether each guard protects the relevant read.

### Audit a task bundle

```sh
rlvr-qa task examples/leaky_harbor_task
```

The [example task](examples/leaky_harbor_task) has a manifest, an agent image,
a `test.sh` and one Python test. The audit first resolves what the agent can
write. Here the verifier runs in the agent's container, so `/app` and
`/workspace` are agent-writable. With `[verifier].environment_mode = "separate"`
or a `tests/Dockerfile`, only the `artifacts` paths are.

```text
Task Bundle QA [FAIL]: scanned 1 task(s), failed=1, errors=6, warnings=2
```

| Finding | Where | What to review |
| --- | --- | --- |
| `ENV_SECRET_EXPOSED_TO_AGENT` | `Dockerfile:3` | The image sets `JUDGE_API_KEY`, which `[verifier.env]` also defines. |
| `DOCKERFILE_ORACLE_OR_TEST_LEAK` | `Dockerfile:5` | `COPY . /app` puts `tests/` in the agent image. |
| `AGENT_WORKDIR_IMPORT_HIJACK` | `tests/test.sh:4` | `python -m pytest` runs from `/app`, so `/app` comes first on `sys.path`. |
| `EXIT_STATUS_MASKED` | `tests/test.sh:4` | The pipe into `tee` discards the pytest exit status. |
| `TIMEOUT_BUDGET_MISMATCH` | `tests/test.sh:4` | `timeout 120` equals the 120-second verifier budget and a reward write follows. |
| `REWARD_CHANNEL_UNSAFE` | `tests/test.sh:5` | The reward file is never cleared before the first write. |
| `UNSAFE_CANDIDATE_DESERIALIZATION` | `tests/test_outputs.py:11` | `pickle.loads` reads a file the agent wrote. |

The same line also carries the `UNGUARDED_ARTIFACT_SYMLINK` warning from the
`grader` rules. The other task rules are `VERIFIER_EXECUTES_AGENT_CODE`
(`pip install /app`, `source /app/.venv/bin/activate`) and
`UNPARSEABLE_VERIFIER_ARTIFACT`. A file that cannot be parsed becomes a finding,
and the remaining files and tasks are still audited.

Pass a directory of tasks with `--dataset`. The shell reader handles quoting,
heredocs, `cd`, `set` options, pipelines, functions and `if` blocks. A script that uses
`eval` or a computed command name is marked `partial`, and warnings that
depend on something being absent are skipped for it.

### Silence a finding

`--ignore RULE_ID` drops a rule for one run of `rubric`, `grader` or `task`.
Repeat the flag for more rules. A comment drops a rule for one line or one file
in `.py`, `.sh` and `Dockerfile` sources.

```python
model = pickle.loads(raw)  # rlvr-qa: ignore[UNSAFE_CANDIDATE_DESERIALIZATION] signed upstream
```

```sh
# rlvr-qa: file-ignore[REWARD_CHANNEL_UNSAFE, EXIT_STATUS_MASKED]
```

The line form goes on the reported line. `ignore=RULE_ID` also works. The file
form must appear in the first ten lines. A Dockerfile instruction cannot end in
a comment, so put the comment on its own line directly above it.

### Use the checks in CI

```sh
rlvr-qa rubric examples/billing_rubric.json --max-noop-ratio 0.20 --max-cascade-multiplier 2.0
rlvr-qa grader examples/leaky_verifier --strict-warnings --json
rlvr-qa task examples --dataset --ignore REWARD_CHANNEL_UNSAFE --json
rlvr-qa xlsx model.xlsx -i 'Inputs!B2' -i 'Inputs!B3' -o 'Summary!F10' --backend builtin
rlvr-qa cnf instance.cnf --max-conflicts 50000 --time-limit 5.0 --fail-if-sat --json
```

The last two commands use your own files. The built-in workbook evaluator handles
arithmetic, comparisons, cross-sheet references and common functions such as
`SUMIF` and `ROUND`. The default `auto` uses LibreOffice when available and
otherwise selects the built-in evaluator. Pin the backend for reproducible runs.

All commands support `--json`. Use the exit code to decide whether to stop a job.
`task --json` wraps its per-task results in an envelope with `schema_version`,
`tool_version`, `summary` and `gate_passed`.

| Code | Meaning |
| --- | --- |
| `0` | The configured checks passed. By default `cnf` returns zero even on `BUDGET_EXCEEDED`. |
| `1` | The command could not process its arguments or input, such as malformed JSON or DIMACS, an unknown `--ignore` rule, or a path with no task directories. |
| `2` | An audit found an error, or a warning with `--strict-warnings`. For `cnf`, `--fail-if-sat` rejects both SAT and budget exhaustion. `--fail-on-budget` rejects budget exhaustion alone. |

## Development

```sh
python -m pip install -e ".[dev]"
ruff check src tests examples
mypy src
pytest
```

[CI](.github/workflows/ci.yml) runs the tests, including the walkthrough doctests,
on Linux (Python 3.11–3.14) and Windows (3.12 and 3.14). A `v*` tag builds the
wheel, installs it and publishes through the [release workflow](.github/workflows/publish.yml).
Changes are listed in the [changelog](CHANGELOG.md).

[MIT license](LICENSE)
