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
>>> checks = {
...     "c1_parse": lambda r: r.get("units") == 2,
...     "c2_tax": lambda r: "units" in r and r.get("tax") == 5 * r["units"],
...     "c3_total": lambda r: {"units", "tax"} <= r.keys() and r.get("total") == 50 * r["units"] + r["tax"],
...     "c4_margin": lambda r: {"total", "tax"} <= r.keys() and r.get("margin") == r["total"] - r["tax"] - 60,
...     "c5_memo": lambda r: "total" in r and r.get("memo") == r["total"],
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

```

This last check matters. A full-rank matrix can still charge too much for
one mistake. The loss check tests the grading policy directly.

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

[Back to the CLI guide](../README.md)
