# Test a grader with known mistakes

Run this walkthrough from the repository root after installing the package.
The examples share one Python session. Each section checks an observable result.

```sh
python -m doctest docs/walkthrough.md
```

## 1. Charge once for each invoice error

Start with the [recorded verdicts](../examples/billing_rubric.json). The reference
and the empty submission score exactly as intended.

```pycon
>>> import json
>>> from pathlib import Path
>>> from rlvr_qa_harness import audit_fault_matrix, load_rubric_matrix_spec
>>> raw = json.loads(Path("examples/billing_rubric.json").read_text(encoding="utf-8"))
>>> criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(raw)
>>> bad = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips, noop_verdicts=noop)
>>> bad.golden_score, bad.noop_score, bad.matrix_rank, bad.rank_deficiency
(10.0, 0.0, 3, 2)
>>> [(s.slip_id, s.point_loss) for s in bad.slip_summaries]
[('s1_parse', 2.0), ('s2_tax', 6.0), ('s3_rounding', 4.0), ('s4_memo_stale', 0.0)]
>>> [f.kind for f in bad.findings if f.severity in ("ERROR", "WARNING")]
['CASCADE_DOUBLE_CHARGE', 'BLIND_SPOT', 'DEAD_CRITERION', 'DUPLICATE_CRITERION']

```

The [fault matrix](fault_matrix.svg) has a one for every failed criterion.
Total and margin have identical columns, and the memo column is all zeros.
The rank of three describes these four examples. A margin-only slip would
help distinguish two genuinely different checks.

### Grade the calculation on the submitted inputs

Use a small invoice with two units at 50 each, tax of 5 per unit and a fixed
cost of 60. The memo should quote the submitted total. If the tax is wrong
but the total uses that tax correctly, only the tax check should fail.

```pycon
>>> from rlvr_qa_harness import SlipCase, evaluate_callable_rubric
>>> invoice = dict(units=2, tax=10, total=110, margin=40, memo=110)
>>> has_nums = lambda r, *ks: all(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) for k in ks)
>>> checks = {
...     "c1_parse": lambda r: has_nums(r, "units") and r["units"] == 2,
...     "c2_tax": lambda r: has_nums(r, "units", "tax") and r["tax"] == 5 * r["units"],
...     "c3_total": lambda r: has_nums(r, "units", "tax", "total") and r["total"] == 50 * r["units"] + r["tax"],
...     "c4_margin": lambda r: has_nums(r, "total", "tax", "margin") and r["margin"] == r["total"] - r["tax"] - 60,
...     "c5_memo": lambda r: has_nums(r, "total", "memo") and r["memo"] == r["total"],
... }
>>> cases = {
...     "s1_parse": dict(units=3, tax=15, total=165, margin=90, memo=165),
...     "s2_tax": dict(invoice, tax=8, total=108, memo=108),
...     "s3_rounding": dict(invoice, total=109, margin=39, memo=109),
...     "s4_memo_stale": dict(invoice, memo=109),
...     "s5_margin": dict(invoice, margin=39),
... }
>>> margin = SlipCase("s5_margin", root_criteria=("c4_margin",), mutated_artifacts=("workbook",))
>>> fixed = evaluate_callable_rubric(
...     criteria, checks, invoice, cases, slips=(*slips, margin), noop_candidate={},
... )
>>> fixed.golden_score, fixed.noop_score, fixed.matrix_rank, fixed.findings
(10.0, 0.0, 5, ())
>>> for slip in fixed.slip_summaries:
...     print(slip.slip_id, slip.failing_criteria)
s1_parse ('c1_parse',)
s2_tax ('c2_tax',)
s3_rounding ('c3_total',)
s4_memo_stale ('c5_memo',)
s5_margin ('c4_margin',)
>>> {s.point_loss for s in fixed.slip_summaries}
{2.0}
>>> checks["c3_total"](dict(invoice, tax=None)), checks["c5_memo"]({"total": None}), checks["c5_memo"]({"total": None, "memo": None})
(False, False, False)

```

`has_nums` checks that each required field is an `int` or `float` (and not a
`bool`) before doing arithmetic or comparing values. Otherwise `tax=None` raises
`TypeError`, and `r.get("memo") == r.get("total")` awards memo credit to `{}` or
`{"total": None}` because both sides are `None`.

This last check matters. A full-rank matrix can still charge too much for
one mistake. The loss check tests the grading policy directly.

### Bound the loss from both sides

A slip can state the least and the most it should cost. Load the file with
`loads_rubric_json`. It keeps decimals exact and rejects duplicate keys.
Subtotal and tax together weigh 0.2 + 0.1, which a float sum reports as
`0.30000000000000004`. The audit compares exact fractions, so the first slip
meets its bound of 0.3 on both sides.

```pycon
>>> from rlvr_qa_harness import loads_rubric_json
>>> spec = loads_rubric_json("""{
...   "criteria": [
...     {"id": "subtotal", "weight": 0.2}, {"id": "tax", "weight": 0.1}, {"id": "memo", "weight": 0.7}
...   ],
...   "golden": {"subtotal": true, "tax": true, "memo": true},
...   "slips": [
...     {"id": "wrong_subtotal", "root_criteria": ["subtotal"],
...      "min_expected_point_loss": 0.3, "max_expected_point_loss": 0.3},
...     {"id": "stale_memo", "root_criteria": ["memo"], "min_expected_point_loss": 0.7}
...   ],
...   "slip_verdicts": {
...     "wrong_subtotal": {"subtotal": false, "tax": false, "memo": true},
...     "stale_memo": {"subtotal": true, "tax": false, "memo": true}
...   }
... }""")
>>> crit, gold, verdicts, cases_meta, _ = load_rubric_matrix_spec(spec)
>>> tight = audit_fault_matrix(crit, gold, verdicts, slips=cases_meta)
>>> [(s.slip_id, s.point_loss) for s in tight.slip_summaries]
[('wrong_subtotal', 0.3), ('stale_memo', 0.1)]
>>> for f in tight.findings:
...     if f.severity == "ERROR":
...         print(f.kind, f.subject)
ROOT_CRITERION_UNTRIGGERED stale_memo
UNDERPENALIZED_SLIP stale_memo
CONTRADICTORY_LOSS_BOUNDS stale_memo,wrong_subtotal

```

The stale memo fails only the tax check. Its own criterion still passes, and it
loses 0.1 where at least 0.7 was expected. The last line needs no weights at
all. Every criterion the memo slip fails, the subtotal slip fails too, so the
memo slip can never cost more. A minimum of 0.7 for one and a maximum of 0.3
for the other cannot both hold.

```pycon
>>> loads_rubric_json('{"criteria": [], "criteria": []}')
Traceback (most recent call last):
    ...
ValueError: rubric matrix JSON contains duplicate key 'criteria'
>>> quiet = audit_fault_matrix(crit, gold, verdicts, slips=cases_meta, ignore_rules=["CONTRADICTORY_LOSS_BOUNDS"])
>>> sorted({f.kind for f in quiet.findings if f.severity == "ERROR"})
['ROOT_CRITERION_UNTRIGGERED', 'UNDERPENALIZED_SLIP']

```

## 2. Review the verifier before running it

The [fixture](../examples/leaky_verifier) sets a 180-second verifier timeout
in `task.toml`. The scanner reads Python source without importing the submission.

```pycon
>>> from rlvr_qa_harness import audit_grader_path, audit_grader_source
>>> report = audit_grader_path("examples/leaky_verifier")
>>> for f in report.findings:
...     print(f.line, f.severity, f.kind)
9 ERROR IN_PROCESS_SOLVER_IMPORT
14 WARNING DUCKTYPE_EQUALITY_ORACLE
17 WARNING UNGUARDED_ARTIFACT_SYMLINK
21 ERROR INNER_TIMEOUT_OVERFLOW

```

Line 21 lets a child run for 600 seconds. To check the fix in isolation,
scan a minimal call with the same deadline, then shorten the child timeout.
The scanner never launches the worker.

```pycon
>>> def scan_timeout(seconds):
...     source = f'import subprocess\nsubprocess.run(["worker"], timeout={seconds}, check=True)'
...     return [f.kind for f in audit_grader_source(source, outer_timeout_s=180)]
>>> scan_timeout(600), scan_timeout(180), scan_timeout(45)
(['INNER_TIMEOUT_OVERFLOW'], ['INNER_TIMEOUT_OVERFLOW'], [])

```

Leave time for the parent to record the result. The other three findings
need separate review. Keep candidate code out of the grader process, validate
the types of decoded results, and review how the verifier opens submitted
files. The [scanner](../src/rlvr_qa_harness/sandbox_probe.py) tracks some
type and symlink checks at file scope. An empty report cannot establish
that every read and comparison is guarded.

### Follow data from the submission into the verifier

Four rules track where a value came from. A path under `/app` or `/workspace`
is agent-written. A path under `/tests` or next to `__file__` is trusted.
Anything else is unknown and stays silent.

```pycon
>>> risky = """import pickle
... from pathlib import Path
...
... def test_model():
...     model = pickle.loads(Path("/app/model.pkl").read_bytes())
...     assert (model.ok, "model must load")
... """
>>> [(f.line, f.kind) for f in audit_grader_source(risky) if f.severity == "ERROR"]
[(5, 'UNSAFE_CANDIDATE_DESERIALIZATION'), (6, 'VACUOUS_ASSERTION_OR_SKIP')]
>>> [(f.line, f.kind) for f in audit_grader_source(risky.replace("/app/", "/tests/"))]
[(6, 'VACUOUS_ASSERTION_OR_SKIP')]

```

Line 6 asserts a tuple, which is always true. Reading the fixture from `/tests`
clears line 5. The other two rules are `SYS_PATH_AGENT_INSERTION` and
`SHELL_INJECTION_IN_VERIFIER`. To accept a finding, name its rule in a comment
on the reported line or pass `ignore_rules`.

```pycon
>>> accepted = risky.replace("read_bytes())", "read_bytes())  # rlvr-qa: ignore[UNSAFE_CANDIDATE_DESERIALIZATION]")
>>> [f.kind for f in audit_grader_source(accepted, ignore_rules=["UNGUARDED_ARTIFACT_SYMLINK"])]
['VACUOUS_ASSERTION_OR_SKIP']

```

## 3. Distinguish a live total from a pasted number

Both workbooks display `172.5` in `Summary!B1`. Only one recalculates that
total when the first input changes from 120 to 130.

```pycon
>>> import tempfile
>>> from rlvr_qa_harness import InputPerturbation, audit_workbook, build_minimal_xlsx
>>> def check_total(folder, filename, formula):
...     path = build_minimal_xlsx(Path(folder) / filename, {
...         "Inputs": {"A1": (120.0, None), "A2": (30.0, None)},
...         "Summary": {"B1": (172.5, formula)},
...     })
...     return audit_workbook(
...         path, graded_outputs=("Summary!B1",), mutable_inputs=("Inputs!A1",),
...         perturbations=(InputPerturbation("Inputs!A1", new_value=130.0),), backend="builtin",
...     )
>>> with tempfile.TemporaryDirectory() as tmp:
...     pasted = check_total(tmp, "pasted.xlsx", None)
...     live = check_total(tmp, "live.xlsx", "ROUND((Inputs!A1+Inputs!A2)*1.15, 2)")
>>> pasted.passed, [f.kind for f in pasted.findings]
(False, ['HARDCODED_OUTPUT'])
>>> live.passed, live.mutation_outcomes[0].output_values["Summary!B1"]
(True, 184.0)

```

## 4. Interpret a shortcut probe

The [Python API](../src/rlvr_qa_harness/shortcut.py) reports which method
found a matching input. These three small examples illustrate how to read the
result.

- The 32-bit example uses shifts, rotation and XOR. The affine probe finds a match.
- The 12-bit example adds a constant and combines the result with a shifted copy.
  Here we supply a circuit and limit the search to 64 function evaluations.
- The final example supplies only a function. A negative result says the methods
  tried within this budget found no match. It says little about task difficulty.

```pycon
>>> from rlvr_qa_harness import BitVecBuilder, ShortcutTarget, run_shortcut_battery
>>> def xor_rot32(x: int) -> int:
...     v = x & 0xFFFF_FFFF
...     v ^= (v << 13) & 0xFFFF_FFFF
...     v ^= v >> 17
...     return (((v << 7) | (v >> 25)) ^ 0x5A5A_F00D) & 0xFFFF_FFFF
>>> r_lin = run_shortcut_battery(ShortcutTarget("xor32", 32, 32, xor_rot32, xor_rot32(0xCAFE_BABE)))
>>> r_lin.collapsed, r_lin.winning_method, hex(r_lin.witness or 0)
(True, 'gf2_affine', '0xcafebabe')

>>> def arx12(x: int) -> int:
...     v = ((x & 0xFFF) + 0x5A3) & 0xFFF
...     return (v ^ ((v << 5) & 0xFFF)) & 0xFFF
>>> def arx12_circuit(bv: BitVecBuilder, x_bits: tuple[int, ...]) -> tuple[int, ...]:
...     v = bv.add_mod2w(x_bits, bv.const(0x5A3, 12))
...     return bv.xor_bits(v, bv.shl(v, 5))
>>> r_arx = run_shortcut_battery(
...     ShortcutTarget("arx12", 12, 12, arx12, arx12(0x7B9), bitblast_fn=arx12_circuit),
...     max_evals=64,
... )
>>> r_arx.collapsed, r_arx.winning_method, arx12(r_arx.witness or 0) == arx12(0x7B9)
(True, 'cdcl_bitblast', True)

>>> def splitmix64(x: int) -> int:
...     m = 0xFFFF_FFFF_FFFF_FFFF
...     z = (x + 0x9E37_79B9_7F4A_7C15) & m
...     z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & m
...     z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & m
...     return (z ^ (z >> 31)) & m
>>> r_hard = run_shortcut_battery(
...     ShortcutTarget("splitmix64", 64, 64, splitmix64, splitmix64(0x1234_5678_9ABC_DEF0)),
...     max_evals=512,
... )
>>> r_hard.collapsed, r_hard.winning_method
(False, None)

```

## 5. Audit the task around the verifier

A verifier file can be sound and still run in an unsafe place. The
[task fixture](../examples/leaky_harbor_task) adds a manifest, an agent image
and a `test.sh`. The audit reads all of them and builds or runs nothing.

```pycon
>>> from rlvr_qa_harness import audit_task_bundle, audit_task_dataset
>>> task = audit_task_bundle("examples/leaky_harbor_task")
>>> ctx = task.context
>>> ctx.verifier_mode, ctx.agent_writable_roots, ctx.verifier_initial_workdir
('shared', ('/app', '/workspace'), '/app')
>>> for f in task.findings:
...     print(f"{f.file}:{f.line}", f.severity, f.kind)
Dockerfile:3 ERROR ENV_SECRET_EXPOSED_TO_AGENT
Dockerfile:5 ERROR DOCKERFILE_ORACLE_OR_TEST_LEAK
tests/test.sh:4 ERROR AGENT_WORKDIR_IMPORT_HIJACK
tests/test.sh:4 ERROR EXIT_STATUS_MASKED
tests/test.sh:4 WARNING REWARD_CHANNEL_UNSAFE
tests/test.sh:4 ERROR TIMEOUT_BUDGET_MISMATCH
tests/test_outputs.py:11 WARNING UNGUARDED_ARTIFACT_SYMLINK
tests/test_outputs.py:11 ERROR UNSAFE_CANDIDATE_DESERIALIZATION

```

The manifest sets no `environment_mode` and has no `[verifier.environment]`
table, so the verifier runs in the agent's container. The image has
`WORKDIR /app`, so it starts in the directory the agent wrote to. Four findings
sit in `test.sh`. Rewrite it and audit a copy. Drop `set -e` so a failing run
still reaches the reward write, leave `/app`, keep the pytest exit status and
leave time to record the result.

```pycon
>>> import shutil
>>> fixed_sh = """#!/bin/bash
... set -uo pipefail
... rm -f /logs/verifier/reward.txt
... cd /tests
... timeout 100 python -I -m pytest /tests/test_outputs.py -rA
... status=$?
... if [ "$status" -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
... """
>>> with tempfile.TemporaryDirectory() as tmp:
...     copy = Path(shutil.copytree("examples/leaky_harbor_task", Path(tmp) / "task"))
...     _ = (copy / "tests" / "test.sh").write_text(fixed_sh, encoding="utf-8", newline="\n")
...     retry = audit_task_bundle(copy)
>>> [f.kind for f in retry.findings if f.file == "tests/test.sh"]
[]
>>> retry.coverage["shell"], retry.effective_outer_timeout_s
('complete', 100.0)

```

The shell timeout of 100 seconds now bounds the Python tests, so a
`subprocess.run(..., timeout=110)` inside them would be reported against 100
and not against the 120 seconds in `task.toml`. With several runners, each
file is checked against the timeout of the runner that executes it. The
Dockerfile and pickle findings remain. They need changes to the image and the
test.

A dataset is a directory of tasks. Each task gets its own report, and a file
that cannot be parsed is a finding on that task.

```pycon
>>> batch = audit_task_dataset("examples", dataset_mode=True)
>>> [(t.task, t.passed, len(t.findings)) for t in batch.tasks]
[('leaky_harbor_task', False, 8), ('leaky_verifier', False, 4)]
>>> batch.summary()
{'tasks_scanned': 2, 'tasks_failed': 2, 'errors': 8, 'warnings': 4, 'infos': 0}

```

The [shell reader](../src/rlvr_qa_harness/_shell.py) follows `cd`, `set`
options, pipelines, functions, `if` blocks and exported variables. It does not expand
variables it never saw assigned, and it skips a rule when it cannot resolve a
path. A clean report covers the patterns the reader recognizes.

[Back to the CLI guide](../README.md)
