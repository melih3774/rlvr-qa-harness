# What the four QA checks verify

Can a benchmark harness score `1.0` on a reference solution, `0.0` on an empty
submission, and still leak full reward to a shortcut or misgrade single-line mistakes?
The examples below form one executable Python session. Run them from the repository
root after installing the package.

```sh
python -m doctest docs/walkthrough.md
```

## 1. Repairing a rank-deficient rubric

Load the five-criterion fixture from [`examples/billing_rubric.json`](../examples/billing_rubric.json).
Every criterion is worth `2.0` points (`10.0` total), `golden` earns `10.0`, and
`noop` earns `0.0`.

```pycon
>>> import json
>>> from pathlib import Path
>>> from rlvr_qa_harness import audit_fault_matrix, load_rubric_matrix_spec
>>> raw = json.loads(Path("examples/billing_rubric.json").read_text(encoding="utf-8"))
>>> criteria, golden, slip_verdicts, slips, noop = load_rubric_matrix_spec(raw)
>>> bad = audit_fault_matrix(criteria, golden, slip_verdicts, slips=slips, noop_verdicts=noop)
>>> bad.golden_score, bad.noop_score, bad.matrix_rank, bad.rank_deficiency
(10.0, 0.0, 3, 2)
>>> [f.kind for f in bad.findings if f.severity in ("ERROR", "WARNING")]
['CASCADE_DOUBLE_CHARGE', 'BLIND_SPOT', 'DEAD_CRITERION', 'DUPLICATE_CRITERION']

```

Write $F_{i,j} \in \{0, 1\}$ for the indicator that slip $i$ fails criterion $j$.
In `billing_rubric.json`:

$$
F = \begin{pmatrix}
1 & 0 & 0 & 0 & 0 \\
0 & 1 & 1 & 1 & 0 \\
0 & 0 & 1 & 1 & 0 \\
0 & 0 & 0 & 0 & 0
\end{pmatrix}
$$

Columns 3 and 4 (`c3_total` and `c4_margin`) are identical, and column 5 (`c5_memo`)
is identically zero, so $\operatorname{rank}_{\mathbb{Q}}(F) = 3 < 5$. Meanwhile row 2
(`s2_tax`) loses $2 + 2 + 2 = 6$ points on a 2-point root slip (`loss_ratio = 3.0 > 2.0`).

Add an independent margin slip (`s4_margin`), evaluate `c3_total` and `c4_margin`
with follow-through tolerance on upstream tax outputs, and check the headline number
inside `memo`. The failure matrix becomes $I_5$.

```pycon
>>> from rlvr_qa_harness import SlipCase
>>> clean_slips = (
...     SlipCase("s1_parse", root_criteria=("c1_parse",), mutated_artifacts=("workbook",)),
...     SlipCase("s2_tax", root_criteria=("c2_tax",), mutated_artifacts=("workbook",)),
...     SlipCase("s3_rounding", root_criteria=("c3_total",), mutated_artifacts=("workbook",)),
...     SlipCase("s4_margin", root_criteria=("c4_margin",), mutated_artifacts=("workbook",)),
...     SlipCase("s5_memo_stale", root_criteria=("c5_memo",), mutated_artifacts=("memo",)),
... )
>>> ids = [c.id for c in criteria]
>>> clean_verdicts = {
...     s.id: {cid: (cid != s.root_criteria[0]) for cid in ids}
...     for s in clean_slips
... }
>>> fixed = audit_fault_matrix(criteria, golden, clean_verdicts, slips=clean_slips, noop_verdicts=noop)
>>> fixed.passed, fixed.matrix_rank, fixed.rank_deficiency, fixed.findings
(True, 5, 0, ())

```

## 2. Closing grader boundary leaks

[`sandbox_probe.py`](../src/rlvr_qa_harness/sandbox_probe.py) inspects grader ASTs
without importing candidate code. Scan [`examples/leaky_verifier`](../examples/leaky_verifier),
where `task.toml` declares an outer verifier budget of `180.0` seconds.

```pycon
>>> from rlvr_qa_harness import audit_grader_path, audit_grader_source
>>> leaky = audit_grader_path("examples/leaky_verifier")
>>> leaky.passed, [(f.kind, f.line) for f in leaky.findings]
(False, [('IN_PROCESS_SOLVER_IMPORT', 9), ('DUCKTYPE_EQUALITY_ORACLE', 14), ('UNGUARDED_ARTIFACT_SYMLINK', 17), ('INNER_TIMEOUT_OVERFLOW', 21)])

```

To eliminate all four findings:

1. Execute untrusted code in a child process (with bounded `timeout < 180.0`) and
   exchange data through a file rather than in-process imports or `stdout` pipes.
2. Validate descriptors on mounted `/app/output` paths with `os.O_NOFOLLOW` (or check
   `not path.is_symlink()`) before reading artifacts.
3. Enforce concrete primitive types after JSON decoding (`type(val) is int`).

```pycon
>>> hardened_grader = '''
... import json, os, subprocess, sys
... from pathlib import Path
...
... def test_submission(tmp_path: Path) -> None:
...     out_file = tmp_path / "verdict.json"
...     subprocess.run(
...         [sys.executable, "-I", "worker.py", str(out_file)],
...         timeout=45,
...         check=True,
...     )
...     dir_fd = os.open("/app/output", os.O_RDONLY | os.O_NOFOLLOW)
...     os.close(dir_fd)
...     art = Path("/app/output/summary.json")
...     assert not art.is_symlink()
...     summary = json.loads(art.read_text(encoding="utf-8"))
...     res = json.loads(out_file.read_text(encoding="utf-8"))["answer"]
...     assert type(res) is int and res == 144
...     assert summary["status"] == "ok"
... '''
>>> audit_grader_source(hardened_grader, outer_timeout_s=180.0)
()

```

## 3. Perturbing `.xlsx` workbooks

A spreadsheet grader that reads only cached OpenXML `<v>` tags cannot tell a live
formula apart from a pasted constant. Build two minimal `.xlsx` files in a temporary
directory: one where `Summary!B1` holds the hardcoded constant `172.5`, and one where
`Summary!B1` computes `ROUND((Inputs!A1 + Inputs!A2) * 1.15, 2)`.

```pycon
>>> import tempfile
>>> from rlvr_qa_harness import audit_workbook, build_minimal_xlsx
>>> with tempfile.TemporaryDirectory() as tmp:
...     p_dead = build_minimal_xlsx(
...         Path(tmp) / "dead.xlsx",
...         {
...             "Inputs": {"A1": (120.0, None), "A2": (30.0, None)},
...             "Summary": {"B1": (172.5, None)},
...         },
...     )
...     rep_dead = audit_workbook(
...         p_dead,
...         graded_outputs=("Summary!B1",),
...         mutable_inputs=("Inputs!A1",),
...         backend="builtin",
...     )
...     p_live = build_minimal_xlsx(
...         Path(tmp) / "live.xlsx",
...         {
...             "Inputs": {"A1": (120.0, None), "A2": (30.0, None)},
...             "Summary": {"B1": (172.5, "ROUND((Inputs!A1+Inputs!A2)*1.15, 2)")},
...         },
...     )
...     rep_live = audit_workbook(
...         p_live,
...         graded_outputs=("Summary!B1",),
...         mutable_inputs=("Inputs!A1",),
...         backend="builtin",
...     )
>>> rep_dead.passed, [f.kind for f in rep_dead.findings]
(False, ['HARDCODED_OUTPUT'])
>>> rep_live.passed, rep_live.findings
(True, ())

```

## 4. Probing discrete tasks for algebraic and SAT collapse

Before spending frontier-model turns on a discrete state-recovery or constraint task,
[`run_shortcut_battery`](../src/rlvr_qa_harness/shortcut.py) tests whether an agent
can invert the target inside its container with standard linear algebra or a compact
CDCL SAT solver:

- A 32-bit shift/XOR/rotate scrambler is affine over $\mathbb{F}_2$ and collapses in
  33 evaluations via Gaussian elimination (`gf2_affine`).
- Adding modular addition (`(v + c) mod 2^12`) breaks $\mathbb{F}_2$-linearity, yet a
  12-bit 3-round ARX mixer still collapses in milliseconds when lowered through
  `BitVecBuilder` into `MiniCDCL` (`cdcl_bitblast`).
- A 64-bit `SplitMix64` round with wide 64-bit modular multiplications resists small
  enumeration, $\mathbb{F}_2$ RREF, and unhinted black-box search (`collapsed == False`).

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

[Back to the rubric and verifier examples](../README.md#a-ten-point-rubric-with-rank-three)
