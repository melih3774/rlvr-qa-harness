# Changelog

Versions follow [semantic versioning](https://semver.org/).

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
