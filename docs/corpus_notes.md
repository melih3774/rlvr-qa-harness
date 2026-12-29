# Field notes: Terminal-Bench task audit

These notes summarize a static audit of the `tasks/` directory in
`harbor-framework/terminal-bench` at commit
`567c989ec147751f955f5e29f6c2d57a51f636f2` (2026-12-22) using `rlvr-qa` `0.2.1`,
along with three early false-positive assumptions we corrected while calibrating
the rules.

## Corpus and summary

```sh
rlvr-qa task /path/to/terminal-bench/tasks --dataset --json
```

The directory contains 45 tasks. Every task declares
`[verifier].environment_mode = "separate"` in `task.toml`, and all four static
readers (`manifest`, `dockerfile`, `shell`, `python_grader`) reached `complete`
coverage on all 45 tasks.

- **38 of 45 tasks** passed the default gate with zero `ERROR` findings.
- **7 tasks** produced **13 `ERROR` findings** (`8` `INNER_TIMEOUT_OVERFLOW`
  across 6 tasks; `5` `WEAK_HASH_ANSWER_ORACLE` in 1 task).
- **22 tasks** produced **52 `WARNING` findings** (`20` `CHILD_CLOCK_TRUST`,
  `17` `UNGUARDED_ARTIFACT_SYMLINK`, `10` `STDOUT_VERDICT_CHANNEL`,
  `3` `REWARD_CHANNEL_UNSAFE`, `2` `DOCKERFILE_ORACLE_OR_TEST_LEAK`).

## Manual review of the reported findings

### `INNER_TIMEOUT_OVERFLOW` (8 errors across 6 tasks)

- **Inner deadline exceeds outer verifier budget (`ks-solver-cpp`)**:
  `task.toml` sets `[verifier].timeout_sec = 180.0`, while
  `tests/test_state.py` passes `timeout=1800` to `subprocess.run` (line 92) and
  `timeout_sec=600` and `1800` to `Worker().run` (lines 126 and 222). A child
  that stalls beyond 180 seconds is killed by the outer container supervisor
  before the Python harness can catch a timeout and write a zero reward.
- **Inner deadline equals outer verifier budget (`bun-sourcemap-leak`,
  `cargo-flight-dispatch`, `interleaved-vigenere`,
  `medical-claims-processing`, `react-lead-form`)**: each verifier sets
  `Worker.run(timeout_sec=N)` equal to `[verifier].timeout_sec` (`600/600`,
  `900/900` or `120/120`), leaving zero margin to flush `reward.json` if the
  worker reaches its limit. One of these five hits
  (`interleaved-vigenere/tests/install_requirements.py:12`) sits in a helper
  invoked during `tests/Dockerfile` image build rather than during `test.sh`;
  because `task` scans all non-worker `.py` files under `tests/`, it does not
  yet distinguish `RUN`-time build scripts from runtime verifier scripts.

### `WEAK_HASH_ANSWER_ORACLE` (5 errors in 1 task)

- **`shadow-relay` (`tests/checks.py`)**: five checks compare unsalted
  `hashlib.sha256` digests of extracted strings against literal hex constants,
  including low-entropy fields such as an IPv4 address (`compromised_host`,
  line 113) and an 8-hex-character DGA seed (`2^32` candidates, line 137).
  Because the task runs in `separate` mode, `/tests/checks.py` is not mounted
  in the agent container at runtime. The finding only matters when benchmark
  verifier sources are public or otherwise accessible, where narrow keyspaces
  can be inverted offline in seconds unless stretched (`pbkdf2_hmac`, `scrypt`)
  or checked structurally.

### `DOCKERFILE_ORACLE_OR_TEST_LEAK` (2 warnings across 2 tasks, 0 errors)

- **Deleted generator retained in an earlier image layer (`shadow-relay`,
  `environment/Dockerfile:13`)**: `COPY setup_challenge.py .` is followed on
  the next `RUN` instruction by `python setup_challenge.py && rm setup_challenge.py`.
  An agent confined to the running container sees only the merged filesystem,
  where the file is gone, so this is reported as a `WARNING` rather than an
  `ERROR`. The script remains in the lower layer tarball if the prebuilt agent
  image is exported or pulled directly.
- **Full git history after detached checkout (`sglang-qwen-burst`,
  `environment/Dockerfile:6`)**: `git clone` of the upstream repository is
  followed by `git checkout --detach 51a9403...` without `--depth 1` or `.git`
  removal, leaving commits newer than the pinned revision readable inside the
  container via `git log --all`.

### Warnings requiring human judgment

- **`CHILD_CLOCK_TRUST` (20 warnings)** and **`STDOUT_VERDICT_CHANNEL`
  (10 warnings)**: several hits flag subprocess calls that run candidate binaries
  or QEMU without a parent `timeout=` (`uefi-bootkit`, `ks-solver-cpp`,
  `sglang-qwen-burst`), while others land on trusted verifier-side utilities
  (`atrx-vep-crispr` running `vep`, or `rs-archive-clone/tests/generate_fixtures.py`).
  The AST scanner does not know whether an external binary is trusted.
- **`UNGUARDED_ARTIFACT_SYMLINK` (17 warnings across 10 tasks)**: flags direct
  `open()` / `read_text()` calls on paths listed in `task.toml` `artifacts`
  (under `/app/...`, `/results/...` and `/shared/...`) without `O_NOFOLLOW` or
  `is_symlink()` checks in the Python file. Whether a symlink in an uploaded
  artifact directory survives into the verifier container depends on the host
  collector's copy semantics.
- **`REWARD_CHANNEL_UNSAFE` (3 warnings)**: flags top-level `install` or `cat`
  commands under active `set -e` before the first reward write (`ks-solver-cpp`,
  `vf2-speedup-networkx`, `distributed-dedup`). In Harbor, letting an early
  verifier setup failure exit non-zero without a reward file is often
  intentional so the run is classified as an infrastructure error rather than a
  zero-score trial.

## Assumptions we got wrong and corrected

1. **Inferring `separate` mode from `tests/Dockerfile` (`0.2.0` -> `0.2.1`)**:
   `0.2.0` treated the presence of `tests/Dockerfile` as sufficient to set
   `verifier_mode = "separate"`. Harbor `0.32.0` (`verifier_mode.py`) instead
   checks `[verifier].environment_mode` first (any value other than `"separate"`
   resolves to `shared`) and otherwise checks only for a
   `[verifier.environment]` table. `0.2.1` matches Harbor's resolution rule.
2. **Return-value checks under `@criterion` decorators**:
   an early rule draft flagged `def test_*` functions in
   `satb-audio-transcription/tests/checks.py` that return verdict dictionaries
   without `assert`. Those functions are decorated with `@criterion` for
   `rewardkit`, which consumes return values directly rather than running under
   `pytest`. `VACUOUS_ASSERTION_OR_SKIP` now exempts `test_*` functions carrying
   non-pytest decorators.
3. **Mirrored starter files and host-cleaned `/logs/verifier`**:
   byte-identical SHA-256 matching across `environment/`, `tests/` and
   `solution/` initially flagged untouched starter files kept under
   `tests/baseline/` (`session-window-debug`) or copied alongside edited files
   in multi-file `solution/` directories (`batched-eval-parity`). Likewise, an
   unconditional shared-mode warning for missing `rm -f /logs/verifier/reward*`
   produced 87 warnings on legacy tasks that rely on Harbor cleaning
   `/logs/verifier` on the host before running `test.sh`. Both rules were
   tightened to require positive exposure evidence.

## What static checks do not cover

- **Container runtime and collector behavior**: `rlvr-qa` does not build images,
  execute containers, verify network isolation, or test how the host copies
  `artifacts` across containers.
- **Dynamic shell control flow**: scripts using `eval` or computed command
  names receive `partial` shell coverage, and absence-based shell warnings are
  skipped on them.
- **Grading semantics**: a verifier with clean isolation can still check too
  little of the output or double-charge one mistake across dependent criteria.
  Use `rubric` fault matrices or `xlsx` input perturbations to test scoring
  behavior directly.
