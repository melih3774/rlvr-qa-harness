# Changelog

Versions follow [semantic versioning](https://semver.org/).

## 0.2.1

### Fixed

- `task`: the verifier mode follows Harbor v0.32.0. `[verifier].environment_mode` decides when
  it is set, and any value other than `"separate"` means `shared`. Without it, a
  `[verifier.environment]` table selects `separate`. A `tests/Dockerfile` alone does not.
- `task`: a bundle with neither `tests/test.sh` nor a Python file under `tests/` reports
  `UNPARSEABLE_VERIFIER_ARTIFACT` and no longer passes. So does a `task.toml` or
  `tests/test.sh` that is not a regular file. Such a `task.toml` still marks a task directory.
- `REWARD_CHANNEL_UNSAFE`: Harbor's stock `test.sh` no longer gets the stale-reward warning.
  That variant now requires a reward path outside `/logs/verifier`, or an agent Dockerfile
  that puts `/logs` or `/logs/verifier` in the image. The `set -e` variant now covers
  pipelines and any fallible command before the first reward write.
- `EXIT_STATUS_MASKED`: `if pytest ... | tee log; then ...` without `pipefail` is reported.
  So is a failure branch that falls through to an unconditional reward of 1, such as
  `pytest || echo 0 > reward.txt` followed by `echo 1 > reward.txt`. An `exit` inside a
  subshell and a `return` inside a function no longer count as leaving the script.
- `task`: each Python file is checked for `INNER_TIMEOUT_OVERFLOW` against the timeout of the
  runner that executes it. `effective_outer_timeout_s` is the smallest runner budget, where
  it was the largest.
- Shell reader: commands in `a && { ...; }` and in functions called after `&&` or `||` are
  marked conditional.
- `xlsx`: an output that turns into an Excel error under a perturbation reports
  `FORMULA_ERROR_CELL` and does not count as sensitive.
- `xlsx`: the builtin backend no longer reports `INSENSITIVE_OUTPUT` for an output it cannot
  evaluate.
- `rubric`: a `criteria` or `slips` item that is not an object raises `ValueError`. So do
  duplicate IDs in `depends_on` or `root_criteria`, and a `SlipCase` with no row in
  `slip_verdicts`.
- `rubric`: `Decimal` and `Fraction` weights, loss bounds and thresholds are compared exactly.
  They were rounded to `float` first. `--max-noop-ratio` and `--max-cascade-multiplier` are
  parsed exactly as well.
- `UNGUARDED_ARTIFACT_SYMLINK` uses `agent_roots` and `verifier_cwd_is_agent_root`. It was
  limited to `/app` and `/workspace`. It now also follows `os.path.join` and f-string paths.
- CLI: `nan`, `inf` and out-of-range values for `--max-noop-ratio`,
  `--max-cascade-multiplier`, `--tolerance`, `--outer-timeout`, `--time-limit` and
  `--max-conflicts` exit with `1`.
- `docs/walkthrough.md`: the memo check no longer passes when the total and memo are both
  `None`.

### Added

- `UNEVALUABLE_FORMULA` (`WARNING`): the builtin `xlsx` backend could not evaluate a formula.
- `EMPTY_SLIP_MATRIX` (`WARNING`): a rubric was audited with no slip verdicts.
- `VACUOUS_ASSERTION_OR_SKIP` variants `constant_assert` (`assert True`) and
  `uncalled_target` (`assert path.exists`).
- `CriterionSpec`, `SlipCase`, `audit_fault_matrix` and `evaluate_callable_rubric` accept
  `Decimal` and `Fraction`. The dataclass attributes still read as `float`.
- `docs/corpus_notes.md` with notes from auditing the `terminal-bench` task corpus.

### Changed

- `README.md` uses absolute links and separates installing from PyPI from running the
  `examples/` commands in a checkout.
- In `examples/leaky_harbor_task`, `REWARD_CHANNEL_UNSAFE` is reported on `tests/test.sh:4`
  (`set -e` before the reward write). It was on line 5.

## 0.2.0

### Added

- `rlvr-qa task <target> [--dataset]` audits a task bundle across `task.toml`, the agent
  `Dockerfile`, `tests/test.sh` and `tests/**/*.py`. Python API: `audit_task_bundle`,
  `audit_task_dataset`, `build_task_context`, `discover_task_dirs`.
- Eight task rules: `UNPARSEABLE_VERIFIER_ARTIFACT`, `AGENT_WORKDIR_IMPORT_HIJACK`,
  `VERIFIER_EXECUTES_AGENT_CODE`, `DOCKERFILE_ORACLE_OR_TEST_LEAK`, `EXIT_STATUS_MASKED`,
  `REWARD_CHANNEL_UNSAFE`, `TIMEOUT_BUDGET_MISMATCH`, `ENV_SECRET_EXPOSED_TO_AGENT`.
- Four grader rules, all `ERROR`: `UNSAFE_CANDIDATE_DESERIALIZATION`,
  `SYS_PATH_AGENT_INSERTION`, `VACUOUS_ASSERTION_OR_SKIP`, `SHELL_INJECTION_IN_VERIFIER`.
  They classify each path as agent-written, trusted or unknown and fire only on agent data.
- `audit_grader_source` and `audit_grader_path` accept `agent_roots`,
  `verifier_cwd_is_agent_root` and `ignore_rules`. `audit_grader_path` accepts `exclude_files`.
- Five rubric findings: `DEPENDENCY_CYCLE`, `ROOT_CRITERION_UNTRIGGERED`,
  `UNDERPENALIZED_SLIP`, `CONTRADICTORY_LOSS_BOUNDS` (all `ERROR`) and `UMBRELLA_OVERLAP`
  (`INFO`).
- `SlipCase.min_expected_point_loss`.
- `loads_rubric_json` parses rubric files with exact decimals and rejects duplicate keys and
  `NaN` / `Infinity`. The `rubric` command uses it and exits with `1` on such files.
- `--ignore RULE_ID` on `rubric`, `grader` and `task`. `ignore_rules` on
  `audit_fault_matrix` and `evaluate_callable_rubric`.
- Inline suppression in `.py`, `.sh` and `Dockerfile` files: `# rlvr-qa: ignore[RULE]` on the
  reported line and `# rlvr-qa: file-ignore[RULE]` in the first ten lines.
- `examples/leaky_harbor_task`, a release workflow and this changelog.

### Changed

- Rubric scores and thresholds (`max_noop_ratio`, `max_cascade_multiplier`,
  `max_expected_point_loss`) are compared as exact fractions. The former tolerances of
  `1e-12` and `1e-9` are gone, so a value exactly on a threshold passes and any value above it
  fails. Report fields stay `float`.
- A failing golden reference now reports `GOLDEN_FAIL` and suppresses the findings derived
  from the slip matrix. Weights, dependency cycles and the noop score are still checked, and
  slip summaries and rank are still computed.
- `UMBRELLA_OVERLAP` replaces the pairwise `IMPLIED_CRITERION` lines that point at the
  umbrella criterion.
- Weights, bounds and thresholds passed as `bool` raise `ValueError`.

All v0.1.0 functions, CLI flags, exit codes and fixture results are unchanged.

## 0.1.0

- Initial release: `rubric`, `grader`, `xlsx` and `cnf` commands.
