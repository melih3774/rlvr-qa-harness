"""Tests for the cross-layer task-bundle audit (manifest, Dockerfile, test.sh, verifier)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rlvr_qa_harness._dockerfile import parse_dockerfile
from rlvr_qa_harness._shell import analyze_shell, parse_duration, strip_wrappers
from rlvr_qa_harness._suppress import parse_inline_suppressions
from rlvr_qa_harness.cli import EXIT_INPUT_ERROR, EXIT_OK, EXIT_QA_FAILED, main
from rlvr_qa_harness.task_bundle import (
    TaskAuditReport,
    audit_task_bundle,
    audit_task_dataset,
    build_task_context,
    discover_task_dirs,
)

SHARED_DOCKERFILE = "FROM python:3.12-slim\nWORKDIR /app\n"
SAFE_TEST_SH = """#!/bin/bash
set -uo pipefail
rm -f /logs/verifier/reward.txt
cd /tests
timeout 300 python -I -m pytest /tests/test_outputs.py -rA
status=$?
if [ "$status" -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
exit "$status"
"""
SAFE_TEST_PY = """import json
import os


def test_report() -> None:
    fd = os.open("/app/output/report.json", os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as handle:
        data = json.load(handle)
    assert isinstance(data, dict)
    assert data.get("status") == "ok"
"""
FILLER = "# reference implementation, kept away from the agent image\n" * 3


def make_task(root: Path, files: dict[str, str | bytes]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_bytes(content.encode("utf-8"))
    return root


def shell_task(
    tmp_path: Path,
    script: str,
    *,
    dockerfile: str = SHARED_DOCKERFILE,
    toml: str = "[verifier]\ntimeout_sec = 120.0\n",
    extra: dict[str, str | bytes] | None = None,
) -> TaskAuditReport:
    files: dict[str, str | bytes] = {
        "task.toml": toml,
        "environment/Dockerfile": dockerfile,
        "tests/test.sh": script,
    }
    files.update(extra or {})
    return audit_task_bundle(make_task(tmp_path / "task", files))


def kinds(report: TaskAuditReport, *, file: str | None = None) -> list[str]:
    return [f.kind for f in report.findings if file is None or f.file == file]


def of_kind(report: TaskAuditReport, kind: str) -> list[tuple[str, int, str]]:
    return [(f.file, f.line, f.severity) for f in report.findings if f.kind == kind]


# -- discovery -------------------------------------------------------------------------------


def test_discover_single_task_predicates(tmp_path: Path) -> None:
    by_manifest = make_task(tmp_path / "a", {"task.toml": ""})
    by_root_dockerfile = make_task(tmp_path / "b", {"Dockerfile": "FROM x\n", "tests/t.py": ""})
    by_env_dockerfile = make_task(
        tmp_path / "c", {"environment/Dockerfile": "FROM x\n", "tests/t.py": ""}
    )
    for task in (by_manifest, by_root_dockerfile, by_env_dockerfile):
        assert discover_task_dirs(task) == (task,)
    assert discover_task_dirs(str(by_manifest)) == (by_manifest,)


def test_discover_dataset_depth_order_and_skips(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    make_task(root / "zeta", {"task.toml": ""})
    make_task(root / "group" / "beta", {"task.toml": ""})
    make_task(root / "group" / "alpha", {"task.toml": "", "nested/inner/task.toml": ""})
    make_task(root / "alpha" / "deep" / "too_deep", {"task.toml": ""})
    for skipped in (".git", ".venv", "node_modules", "__pycache__"):
        make_task(root / skipped / "hidden", {"task.toml": ""})
        make_task(root / "group" / skipped, {"task.toml": ""})

    found = discover_task_dirs(root)
    assert [p.relative_to(root).as_posix() for p in found] == [
        "group/alpha",
        "group/beta",
        "zeta",
    ]
    # --dataset on a directory that is itself a task looks below it instead.
    with pytest.raises(ValueError, match="no task directories found"):
        discover_task_dirs(root / "zeta", dataset_mode=True)
    assert discover_task_dirs(root / "group", dataset_mode=True) == (
        root / "group" / "alpha",
        root / "group" / "beta",
    )


def test_discover_errors_and_symlinks(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_task_dirs(tmp_path / "missing")
    a_file = tmp_path / "file.txt"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        discover_task_dirs(a_file)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no task directories found"):
        discover_task_dirs(empty)

    real = make_task(tmp_path / "outside" / "real", {"task.toml": ""})
    dataset = tmp_path / "linked"
    dataset.mkdir()
    try:
        os.symlink(real, dataset / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform")
    with pytest.raises(ValueError, match="no task directories found"):
        discover_task_dirs(dataset)


# -- context ---------------------------------------------------------------------------------


def test_context_shared_mode(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": (
                '[verifier]\ntimeout_sec = 90\n[verifier.env]\nJUDGE = "x"\n'
                '[environment.env]\nA = "1"\n[agent.env]\nB = "2"\n'
            ),
            "environment/Dockerfile": "FROM x\nWORKDIR /srv\nWORKDIR project\n",
        },
    )
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "shared"
    assert ctx.verifier_timeout_sec == 90.0
    assert ctx.agent_final_workdir == "/srv/project"
    assert ctx.agent_writable_roots == ("/app", "/srv/project", "/workspace")
    assert ctx.verifier_initial_workdir == "/srv/project"
    assert ctx.agent_env_map == {"A": "1", "B": "2"}
    assert ctx.verifier_env_keys == ("JUDGE",)
    assert ctx.agent_build_context == task / "environment"

    bare = build_task_context(make_task(tmp_path / "bare", {"Dockerfile": "FROM x\n"}))
    assert bare.agent_writable_roots == ("/app", "/workspace")
    assert bare.verifier_initial_workdir == "/"
    assert bare.agent_build_context == tmp_path / "bare"
    assert bare.verifier_timeout_sec is None


@pytest.mark.parametrize(
    ("artifacts", "roots"),
    [
        ('["/app/ubpf_guard/"]', ("/app/ubpf_guard",)),
        ('["/app/output/report.json"]', ("/app/output/report.json",)),
        ('[{ source = "/app/" }, "/data/out"]', ("/app", "/data/out")),
        ('["/"]', ("/",)),
        ("[]", ()),
    ],
)
def test_context_separate_mode_roots_come_from_artifacts(
    tmp_path: Path, artifacts: str, roots: tuple[str, ...]
) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": f'artifacts = {artifacts}\n[verifier]\nenvironment_mode = "separate"\n',
            "environment/Dockerfile": "FROM x\nWORKDIR /app\n",
            "tests/Dockerfile": "FROM y\nWORKDIR /verifier\n",
        },
    )
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "separate"
    assert ctx.agent_writable_roots == roots
    assert ctx.verifier_initial_workdir == "/verifier"


def test_context_verifier_environment_table_implies_separate_mode(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {"task.toml": '[verifier.environment]\ndocker_image = "y"\n', "Dockerfile": "FROM x\n"},
    )
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "separate"
    assert ctx.verifier_initial_workdir == "/"
    assert ctx.agent_writable_roots == ()


def test_context_tests_dockerfile_alone_stays_shared(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": "",
            "environment/Dockerfile": "FROM x\nWORKDIR /app\n",
            "tests/Dockerfile": "FROM y\nWORKDIR /verifier\n",
        },
    )
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "shared"
    assert ctx.verifier_initial_workdir == "/app"
    assert ctx.agent_writable_roots == ("/app", "/workspace")
    assert ctx.verifier_dockerfile == task / "tests" / "Dockerfile"


@pytest.mark.parametrize("mode", ['"shared"', '"Separate"', '"other"', "1", "false"])
def test_context_explicit_environment_mode_wins(tmp_path: Path, mode: str) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": (
                f"[verifier]\nenvironment_mode = {mode}\n"
                '[verifier.environment]\ndocker_image = "y"\n'
            ),
            "environment/Dockerfile": "FROM x\nWORKDIR /app\n",
            "tests/Dockerfile": "FROM y\nWORKDIR /verifier\n",
        },
    )
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "shared"
    assert ctx.verifier_initial_workdir == "/app"


def test_context_explicit_separate_needs_no_verifier_environment(tmp_path: Path) -> None:
    task = make_task(tmp_path / "t", {"task.toml": SEPARATE_TOML, "Dockerfile": "FROM x\n"})
    ctx = build_task_context(task)
    assert ctx.verifier_mode == "separate"
    assert ctx.agent_writable_roots == ("/app/out",)


# -- Dockerfile parser -----------------------------------------------------------------------


def test_dockerfile_parser_instructions_and_stage_graph() -> None:
    model = parse_dockerfile(
        "# syntax=docker/dockerfile:1\n"
        "ARG BASE=python:3.12\n"
        "FROM ${BASE} AS build\n"
        "WORKDIR /src\n"
        'ENV A=1 B="two words" \\\n'
        "    # a comment inside a continuation\n"
        "    C=$A\n"
        "ENV LEGACY some value\n"
        'COPY ["a b.txt", "dest dir/"]\n'
        "RUN --mount=type=bind,source=tests,target=/t <<EOF\n"
        "echo one\n"
        "rm -rf /src/tests\n"
        "EOF\n"
        "FROM scratch AS unused\n"
        "COPY secret /secret\n"
        "FROM build AS final\n"
        "WORKDIR sub\n"
        "COPY --from=build --chown=1:1 /src/out ./out\n"
    )
    build, unused, final = model.stages
    assert (build.name, build.base, build.parent) == ("build", "python:3.12", None)
    assert build.env == {"A": "1", "B": "two words", "C": "1", "LEGACY": "some value"}
    copy_op, run_op = build.ops
    assert copy_op.sources == ("a b.txt",)
    assert copy_op.dest == "/src/dest dir"
    assert copy_op.dest_is_dir
    assert "rm -rf /src/tests" in run_op.command
    assert run_op.mounts == ("type=bind,source=tests,target=/t",)
    assert final.parent == 0
    assert final.final_workdir == "/src/sub"
    assert final.env["B"] == "two words"
    assert final.ops[0].from_ref == "build"
    assert model.reachable() == {0, 2}
    assert unused.index == 1
    assert model.ancestry(2) == [0, 2]


def test_dockerfile_escape_directive_and_build_args() -> None:
    model = parse_dockerfile(
        "# escape=`\nFROM base\nARG TOKEN\nARG TAG=v1\nENV KEY=${TOKEN} NAME=app-${TAG} `\n  X=1\n"
    )
    stage = model.stages[0]
    by_name = {e.name: e for e in stage.env_sets}
    assert by_name["KEY"].build_arg
    assert by_name["KEY"].value == "${TOKEN}"
    assert not by_name["NAME"].build_arg
    assert stage.env["NAME"] == "app-v1"
    assert stage.env["X"] == "1"


# -- shell analyzer --------------------------------------------------------------------------


def test_shell_analyzer_tracks_state_and_structure() -> None:
    analysis = analyze_shell(
        "#!/bin/bash\n"
        "# Don't trip on this apostrophe\n"
        "set -euo pipefail\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        "cat <<'EOF' > /tmp/x\n"
        "pytest | tee  # not a command (\n"
        "EOF\n"
        'cd "$HERE"\n'
        "if [ -d /app ]; then cd /app; fi\n"
        "pytest \\\n"
        "  -q || true\n"
        "set +e\n"
        "(cd /workspace && pytest a) | tee log\n"
        "pytest b\n",
        initial_cwd="/app",
    )
    assert not analysis.partial
    runs = [c for c in analysis.commands if c.argv and c.argv[0] == "pytest"]
    first, second, third = runs
    assert first.argv == ("pytest", "-q")
    assert (first.line, first.end_line) == (10, 11)
    assert first.cwds == frozenset({"/tests", "/app"})
    assert first.errexit
    assert first.pipefail
    assert first.status_swallowed
    assert first.guarded
    assert second.cwds == frozenset({"/workspace"})
    assert (second.pipe_index, second.pipe_len) == (0, 2)
    assert not second.errexit
    assert third.cwds == frozenset({"/tests", "/app"})
    assert not any("tee" in c.argv and c.line == 6 for c in analysis.commands)


def test_shell_analyzer_partial_on_eval_and_dynamic_command() -> None:
    assert analyze_shell('eval "$CMD"\n').partial_reasons == ("eval",)
    assert analyze_shell('"$RUNNER" --flag\n').partial_reasons == ("dynamic command name",)
    assert not analyze_shell('PY=python3\n"$PY" -m pytest /tests\n').partial
    assert not analyze_shell("source $HOME/.local/bin/env\n$HOME/.local/bin/uv --version\n").partial


def test_timeout_wrapper_and_duration_parsing() -> None:
    assert parse_duration("90") == 90
    assert parse_duration("1.5m") == 90
    assert parse_duration("2h") == 7200
    assert parse_duration("1d") == 86400
    assert parse_duration("0") == 0
    assert parse_duration("soon") is None
    for prefix in (
        ["timeout", "-k", "5"],
        ["timeout", "-k=5"],
        ["timeout", "--kill-after=5", "-s", "KILL"],
        ["timeout", "--signal=TERM", "-v", "--foreground", "--preserve-status"],
        ["env", "A=1", "timeout", "-sKILL"],
    ):
        info = strip_wrappers([*prefix, "2m", "nice", "-n", "5", "pytest", "-q"])
        assert info.argv == ("pytest", "-q")
        assert [u.seconds for u in info.timeouts] == [120]
    info = strip_wrappers(["env", "-i", "-u", "X", "-C", "/tests", "K=v", "python", "x.py"])
    assert (info.env_clear, info.chdir, info.env_set) == (True, "/tests", (("K", "v"),))
    assert info.env_unset == frozenset({"X"})


# -- clean bundle ----------------------------------------------------------------------------


def clean_files() -> dict[str, str | bytes]:
    return {
        "task.toml": "[verifier]\ntimeout_sec = 600.0\n",
        "environment/Dockerfile": SHARED_DOCKERFILE + "COPY app/ /app/\n",
        "environment/app/main.py": "print('hello')\n",
        "solution/solve.sh": "#!/bin/bash\n" + FILLER,
        "tests/test.sh": SAFE_TEST_SH,
        "tests/test_outputs.py": SAFE_TEST_PY,
    }


def test_clean_bundle_has_no_findings(tmp_path: Path) -> None:
    report = audit_task_bundle(make_task(tmp_path / "clean", clean_files()))
    assert report.findings == ()
    assert report.passed
    assert report.files_scanned == 4
    assert report.effective_outer_timeout_s == 300.0
    assert report.coverage == {
        "manifest": "complete",
        "dockerfile": "complete",
        "shell": "complete",
        "python_grader": "complete",
    }


def test_bundle_without_verifier_scripts_does_not_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = make_task(tmp_path / "empty", {"task.toml": ""})
    report = audit_task_bundle(empty)
    assert report.coverage == {
        "manifest": "complete",
        "dockerfile": "not_applicable",
        "shell": "not_applicable",
        "python_grader": "not_applicable",
    }
    assert [(f.kind, f.severity, f.file, f.line) for f in report.findings] == [
        ("UNPARSEABLE_VERIFIER_ARTIFACT", "ERROR", "tests", 0)
    ]
    assert report.findings[0].details == {"error": "NoVerifierScripts"}
    assert "tests/test.sh" in report.findings[0].message
    assert not report.passed
    assert main(["task", str(empty)]) == EXIT_QA_FAILED
    assert "[ERROR] UNPARSEABLE_VERIFIER_ARTIFACT (tests): " in capsys.readouterr().out

    # Files under tests/ that are not verifier scripts do not count.
    data_only = make_task(
        tmp_path / "data",
        {"task.toml": "", "Dockerfile": "FROM x\n", "tests/expected.json": "{}\n"},
    )
    assert kinds(audit_task_bundle(data_only)) == ["UNPARSEABLE_VERIFIER_ARTIFACT"]

    for name, files in (
        ("shell", {"tests/test.sh": SAFE_TEST_SH}),
        ("python", {"tests/test_outputs.py": SAFE_TEST_PY}),
        ("nested", {"tests/unit/test_outputs.py": SAFE_TEST_PY}),
    ):
        ok = audit_task_bundle(make_task(tmp_path / name, {"task.toml": "", **files}))
        assert ok.findings == (), name

    quiet = audit_task_bundle(empty, ignore_rules=["UNPARSEABLE_VERIFIER_ARTIFACT"])
    assert quiet.passed


# -- UNPARSEABLE_VERIFIER_ARTIFACT -----------------------------------------------------------


def test_unparseable_artifacts_do_not_abort_the_task(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "broken",
        {
            "task.toml": "[verifier\ntimeout_sec = 1\n",
            "environment/Dockerfile": b"FROM x\nENV A=\xff\xfe\n",
            "tests/test.sh": "cd /app\npython -m pytest /tests/test_ok.py\n",
            "tests/test_syntax.py": "def test_x(:\n    pass\n",
            "tests/test_binary.py": b"\xff\xfe\x00\x00",
            "tests/test_ok.py": "from solution import solve\n",
        },
    )
    report = audit_task_bundle(task)
    broken = {f.file: f for f in report.findings if f.kind == "UNPARSEABLE_VERIFIER_ARTIFACT"}
    assert set(broken) == {
        "task.toml",
        "environment/Dockerfile",
        "tests/test_syntax.py",
        "tests/test_binary.py",
    }
    assert all(f.severity == "ERROR" for f in broken.values())
    assert broken["tests/test_syntax.py"].line == 1
    assert report.coverage["manifest"] == "partial"
    assert report.coverage["dockerfile"] == "partial"
    assert report.coverage["python_grader"] == "partial"
    # The remaining layers are still audited.
    assert ("tests/test_ok.py", 1, "ERROR") in of_kind(report, "IN_PROCESS_SOLVER_IMPORT")
    assert of_kind(report, "AGENT_WORKDIR_IMPORT_HIJACK") == [("tests/test.sh", 2, "ERROR")]


def test_unparseable_shell_and_verifier_dockerfile(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": "",
            "tests/Dockerfile": b"FROM x\n\xc3\x28\n",
            "tests/test.sh": b"echo \xff\n",
        },
    )
    report = audit_task_bundle(task)
    assert of_kind(report, "UNPARSEABLE_VERIFIER_ARTIFACT") == [
        ("tests/Dockerfile", 0, "ERROR"),
        ("tests/test.sh", 0, "ERROR"),
    ]
    assert report.coverage["shell"] == "partial"


def test_unparseable_task_does_not_abort_the_batch(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    make_task(root / "a_broken", {"task.toml": "= = =\n", "tests/test_x.py": "def (:\n"})
    make_task(root / "b_clean", clean_files())
    make_task(
        root / "c_leaky",
        {
            "task.toml": "",
            "Dockerfile": "FROM x\nCOPY . /app\n",
            "tests/test_outputs.py": "x = 1\n",
        },
    )
    report = audit_task_dataset(root)
    assert [t.task for t in report.tasks] == ["a_broken", "b_clean", "c_leaky"]
    assert kinds(report.tasks[0]) == ["UNPARSEABLE_VERIFIER_ARTIFACT"] * 2
    assert report.tasks[1].findings == ()
    assert kinds(report.tasks[2]) == ["DOCKERFILE_ORACLE_OR_TEST_LEAK"]
    assert not report.passed
    assert report.summary() == {
        "tasks_scanned": 3,
        "tasks_failed": 2,
        "errors": 3,
        "warnings": 0,
        "infos": 0,
    }


# -- AGENT_WORKDIR_IMPORT_HIJACK -------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        "python -m pytest /tests/test_outputs.py -rA\n",
        "python3 -um pytest /tests/test_outputs.py\n",
        'python3 -c "import checks; checks.main()"\n',
        "python - <<'EOF'\nimport checks\nEOF\n",
        "pytest\n",
        "pytest -q -x\n",
        "pytest tests/\n",
        "pytest ./tests/test_outputs.py::test_one\n",
        "cd /tests\npytest /app/tests\n",
        "uv run pytest /tests/test_outputs.py\n",
        "uvx pytest\n",
        "cd /tests && env -C /app python -m pytest /tests/test_outputs.py\n",
        "export PYTHONPATH=/app\ncd /tests\npytest test_outputs.py\n",
        "cd /tests\nPYTHONPATH=/app/src pytest test_outputs.py\n",
        "PYTHONPATH=. pytest /tests/test_outputs.py\n",
        "cd /tests\nenv PYTHONPATH=/workspace/lib python /tests/checks.py\n",
        "if [ -d /app/src ]; then cd /app/src; else cd /tests; fi\npython -m pytest /tests\n",
        'bash -c "cd /workspace && python -m pytest /tests"\n',
        "RESULT=$(cd /app && python -m unittest discover /tests)\n",
        "cd /tests\npytest --rootdir=/app test_outputs.py\n",
    ],
)
def test_import_hijack_positive(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    found = of_kind(report, "AGENT_WORKDIR_IMPORT_HIJACK")
    assert len(found) == 1, report.findings
    assert found[0][0] == "tests/test.sh"
    assert found[0][2] == "ERROR"


@pytest.mark.parametrize(
    "script",
    [
        "pytest /tests/test_outputs.py -rA\n",
        "python /tests/checks.py\n",
        "python3 -I -m pytest /tests/test_outputs.py\n",
        "python3 -P -m pytest /tests/test_outputs.py\n",
        "PYTHONSAFEPATH=1 python -m pytest /tests/test_outputs.py\n",
        "export PYTHONSAFEPATH=1\npython -m pytest /tests/test_outputs.py\n",
        "cd /tests && python -m pytest\n",
        "cd /tests\npytest\n",
        '# Don\'t run from the agent dir\ncd "$(dirname "$0")"\npython -m pytest -q\n',
        "uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest "
        "--ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n",
        "uv run --no-project pytest /tests/test_outputs.py\n",
        "uv run --isolated pytest /tests/test_outputs.py\n",
        "uv run --directory /tests pytest test_outputs.py\n",
        "export PYTHONPATH=/tests:$PYTHONPATH\npytest /tests/test_outputs.py\n",
        "export PYTHONPATH=/app\nunset PYTHONPATH\npytest /tests/test_outputs.py\n",
        "export PYTHONPATH=/app\nenv -u PYTHONPATH pytest /tests/test_outputs.py\n",
        "export PYTHONPATH=/app\npython -I /tests/checks.py\n",
        "pytest --some-plugin-option value /tests/test_outputs.py\n",
        "cd /application\npython -m pytest /tests\n",
        "(cd /tests && python -m pytest)\n",
        "echo 'python -m pytest'\n",
    ],
)
def test_import_hijack_negative(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    assert of_kind(report, "AGENT_WORKDIR_IMPORT_HIJACK") == []


def test_import_hijack_image_pythonpath_and_unknown_workdir(tmp_path: Path) -> None:
    dockerfile = SHARED_DOCKERFILE + "ENV PYTHONPATH=/app/src\n"
    script = "cd /tests\npytest test_outputs.py\n"
    report = shell_task(tmp_path / "a", script, dockerfile=dockerfile)
    assert of_kind(report, "AGENT_WORKDIR_IMPORT_HIJACK") == [("tests/test.sh", 2, "ERROR")]
    cleared = shell_task(tmp_path / "b", "unset PYTHONPATH\n" + script, dockerfile=dockerfile)
    assert of_kind(cleared, "AGENT_WORKDIR_IMPORT_HIJACK") == []
    # No WORKDIR in the agent image: the verifier starts in "/", which is not agent-writable.
    unknown = shell_task(tmp_path / "c", "python -m pytest\n", dockerfile="FROM x\n")
    assert of_kind(unknown, "AGENT_WORKDIR_IMPORT_HIJACK") == []


def test_import_hijack_separate_mode_uses_artifact_roots(tmp_path: Path) -> None:
    def run(name: str, artifacts: str) -> TaskAuditReport:
        return shell_task(
            tmp_path / name,
            "python -m pytest /tests/test_outputs.py\n",
            toml=f'artifacts = {artifacts}\n[verifier]\nenvironment_mode = "separate"\n',
            extra={"tests/Dockerfile": "FROM x\nWORKDIR /app\n"},
        )

    for name, artifacts in (
        ("file", '["/app/output/report.json"]'),
        ("dir", '["/app/ubpf_guard/"]'),
    ):
        assert of_kind(run(name, artifacts), "AGENT_WORKDIR_IMPORT_HIJACK") == []
    for name, artifacts in (("app", '["/app/"]'), ("root", '["/"]')):
        assert len(of_kind(run(name, artifacts), "AGENT_WORKDIR_IMPORT_HIJACK")) == 1


# -- VERIFIER_EXECUTES_AGENT_CODE ------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "action"),
    [
        ("pip install /app\n", "pip_install"),
        ("pip install -e /app\n", "pip_install"),
        ("pip3 install --no-deps --editable=/workspace/pkg\n", "pip_install"),
        ("pip install .\n", "pip_install"),
        ("pip install '.[test]'\n", "pip_install"),
        ("cd /tests\npip install -r /app/requirements.txt\n", "pip_install"),
        ("pip install -r requirements.txt\n", "pip_install"),
        ("python -I -m pip install /app/dist/pkg-1.0-py3-none-any.whl\n", "pip_install"),
        ("uv pip install --system -e .\n", "pip_install"),
        ("source /app/.venv/bin/activate\n", "source"),
        ("cd /tests\n. /app/env.sh\n", "source"),
        ("source .venv/bin/activate\n", "source"),
        ("/app/.venv/bin/pytest /tests/test_outputs.py\n", "entrypoint"),
        ("cd /tests\n/app/.venv/bin/python -I /tests/checks.py\n", "entrypoint"),
        ("cd /tests\ntimeout 60 /workspace/run_tests.sh\n", "entrypoint"),
        ("./node_modules/.bin/jest /tests\n", "entrypoint"),
    ],
)
def test_verifier_executes_agent_code_positive(tmp_path: Path, script: str, action: str) -> None:
    report = shell_task(tmp_path, script)
    found = [f for f in report.findings if f.kind == "VERIFIER_EXECUTES_AGENT_CODE"]
    assert len(found) == 1, report.findings
    assert found[0].severity == "ERROR"
    assert found[0].details["action"] == action


@pytest.mark.parametrize(
    "script",
    [
        "pip install pytest==8.4.1 numpy\n",
        "cd /tests\npip install -r /tests/requirements.txt\n",
        "cd /tests\npip install -r requirements.txt .\n",
        "pip install git+https://example.invalid/repo.git\n",
        "pip install --index-url https://example.invalid/simple pkg\n",
        "source $HOME/.local/bin/env\n",
        "source /opt/venv/bin/activate\n",
        "cd /tests\n/usr/local/bin/pytest /tests/test_outputs.py\n",
        # Exercising the submitted program is the task, not a verifier-toolchain hijack.
        "/app/solution < /tests/input.txt > /tmp/out.txt\n",
        "./main --help\n",
    ],
)
def test_verifier_executes_agent_code_negative(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    assert of_kind(report, "VERIFIER_EXECUTES_AGENT_CODE") == []


# -- EXIT_STATUS_MASKED ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "variant"),
    [
        ("pytest /tests/test_outputs.py | tee /logs/verifier/log.txt\n", "pipeline"),
        ("set -e\npython /tests/checks.py 2>&1 | tee -a log | tail -n 5\n", "pipeline"),
        ("{ pytest /tests/test_outputs.py; } | tee log\n", "pipeline"),
        (
            "pytest /tests/test_outputs.py || true\necho 1 > /logs/verifier/reward.txt\n",
            "unconditional_reward",
        ),
        (
            "set -e\npytest /tests/test_outputs.py || :\nREWARD=/logs/verifier/reward.txt\n"
            'echo "1" > "$REWARD"\n',
            "unconditional_reward",
        ),
        (
            "pytest /tests/test_outputs.py\necho 1 > /logs/verifier/reward.txt\n",
            "unconditional_reward",
        ),
        ("cp /app/reward.txt /logs/verifier/reward.txt\n", "agent_reward_copy"),
        ("cp score.json /logs/verifier/reward.json\n", "agent_reward_copy"),
        ("ln -sf /app/out/reward.txt /logs/verifier/\n", "agent_reward_copy"),
        ("cat /workspace/result > /logs/verifier/reward.txt\n", "agent_reward_copy"),
    ],
)
def test_exit_status_masked_positive(tmp_path: Path, script: str, variant: str) -> None:
    report = shell_task(tmp_path, script)
    found = [f for f in report.findings if f.kind == "EXIT_STATUS_MASKED"]
    assert len(found) == 1, report.findings
    assert found[0].severity == "ERROR"
    assert found[0].details["variant"] == variant


@pytest.mark.parametrize(
    "script",
    [
        "set -o pipefail\npytest /tests/test_outputs.py | tee log\n",
        "set -euo pipefail\npytest /tests/test_outputs.py | tee log\n",
        "set -uo pipefail\npytest /tests/test_outputs.py | tee log\n",
        "pytest /tests/test_outputs.py | tee log\nexit ${PIPESTATUS[0]}\n",
        "pip list | grep pytest\n",
        "pytest /tests/test_outputs.py || true\n"
        "if grep -q failed log; then echo 0 > /logs/verifier/reward.txt; "
        "else echo 1 > /logs/verifier/reward.txt; fi\n",
        "pytest /tests/test_outputs.py\n"
        "if [ $? -eq 0 ]; then\n  echo 1 > /logs/verifier/reward.txt\n"
        "else\n  echo 0 > /logs/verifier/reward.txt\nfi\n",
        "pytest /tests/test_outputs.py\nif [ $? -ne 0 ]; then echo 0 > /logs/verifier/reward.txt; "
        "exit 1; fi\necho 1 > /logs/verifier/reward.txt\n",
        "pytest /tests/test_outputs.py && echo 1 > /logs/verifier/reward.txt\n",
        "set -e\npytest /tests/test_outputs.py\necho 1 > /logs/verifier/reward.txt\n",
        "if pytest /tests/test_outputs.py; then echo 1 > /logs/verifier/reward.txt; fi\n",
        "pytest /tests/test_outputs.py\necho $? > /logs/verifier/reward.txt\n",
        "cp /tests/expected_reward.txt /logs/verifier/reward.txt\n",
        "cp /app/output.log /logs/verifier/output.log\n",
    ],
)
def test_exit_status_masked_negative(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    assert of_kind(report, "EXIT_STATUS_MASKED") == []


R = "/logs/verifier/reward.txt"


@pytest.mark.parametrize(
    "script",
    [
        # `if` and `&&` branch on the status of `tee`, not of pytest.
        f"if pytest /tests/t.py | tee run.log; then echo 1 > {R}; else echo 0 > {R}; fi\n",
        f"if ! pytest /tests/t.py | tee run.log; then echo 0 > {R}; exit 1; fi\necho 1 > {R}\n",
        f"pytest /tests/t.py | tee run.log && echo 1 > {R} || echo 0 > {R}\n",
        f"set -e\nif timeout 60 pytest /tests/t.py 2>&1 | tee run.log; then\n  echo 1 > {R}\n"
        f"else\n  echo 0 > {R}\nfi\n",
    ],
)
def test_exit_status_masked_pipeline_in_condition(tmp_path: Path, script: str) -> None:
    found = [f for f in shell_task(tmp_path, script).findings if f.kind == "EXIT_STATUS_MASKED"]
    assert [(f.severity, f.details["variant"]) for f in found] == [("ERROR", "pipeline")]


@pytest.mark.parametrize(
    "script",
    [
        f"set -o pipefail\nif pytest /tests/t.py | tee run.log; then echo 1 > {R}; "
        f"else echo 0 > {R}; fi\n",
        f"if pytest /tests/t.py | tee run.log; [ ${{PIPESTATUS[0]}} -eq 0 ]; then echo 1 > {R}; "
        f"else echo 0 > {R}; fi\n",
        # `|| true` discards the status and the log decides.
        f"pytest /tests/t.py | tee run.log || true\n"
        f"if grep -q failed run.log; then echo 0 > {R}; else echo 1 > {R}; fi\n",
    ],
)
def test_exit_status_masked_pipeline_in_condition_negative(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "EXIT_STATUS_MASKED") == []


@pytest.mark.parametrize(
    ("script", "overwritten"),
    [
        # The failure branch does not leave, so the last line overwrites its 0.
        (f"pytest /tests/t.py || echo 0 > {R}\necho 1 > {R}\n", 1),
        (f"set -e\npytest /tests/t.py || echo 0 > {R}\necho 1 > {R}\n", 2),
        (f"pytest /tests/t.py || {{ echo 0 > {R}; }}\necho 1 > {R}\n", 1),
        (f"if ! pytest /tests/t.py; then\n  echo 0 > {R}\nfi\necho 1 > {R}\n", 2),
        (f"pytest /tests/t.py\nif [ $? -ne 0 ]; then echo 0 > {R}; fi\necho 1 > {R}\n", 2),
        (f"trap 'echo 0 > {R}' ERR\npytest /tests/t.py\necho 1 | tee {R}\n", None),
        # The status is tested, but no branch records anything.
        (f"if pytest /tests/t.py; then echo passed; fi\necho 1 > {R}\n", None),
        (f"pytest /tests/t.py && echo passed\necho 1 > {R}\n", None),
        (f"set -e\nset +e\npytest /tests/t.py\necho 1 > {R}\n", None),
        # `exit` leaves only the subshell and `return` only the function.
        (f"( cd /tests && pytest t.py || exit 1 )\necho 1 > {R}\n", None),
        (f"run() {{ pytest /tests/t.py || return 1; }}\nrun\necho 1 > {R}\n", None),
        (f"pytest /tests/t.py || echo failed | (cat; exit 1)\necho 1 > {R}\n", None),
    ],
)
def test_exit_status_masked_fallthrough_to_unconditional_reward(
    tmp_path: Path, script: str, overwritten: int | None
) -> None:
    found = [f for f in shell_task(tmp_path, script).findings if f.kind == "EXIT_STATUS_MASKED"]
    assert [(f.severity, f.details["variant"]) for f in found] == [
        ("ERROR", "unconditional_reward")
    ]
    assert found[0].details.get("overwritten_line") == overwritten
    if overwritten is not None:
        assert f"line {overwritten} is overwritten" in found[0].message


@pytest.mark.parametrize(
    "script",
    [
        # The failure branch leaves the script.
        f"pytest /tests/t.py || exit 1\necho 1 > {R}\n",
        f"pytest /tests/t.py || {{ echo 0 > {R}; exit 1; }}\necho 1 > {R}\n",
        f"if ! pytest /tests/t.py; then echo 0 > {R}; exit 1; fi\necho 1 > {R}\n",
        f"fail() {{ echo 0 > {R}; exit 1; }}\npytest /tests/t.py || fail\necho 1 > {R}\n",
        # A saved status decides later.
        f"set -e\nrc=0\npytest /tests/t.py || rc=$?\n"
        f'if [ "$rc" -ne 0 ]; then echo 0 > {R}; exit "$rc"; fi\necho 1 > {R}\n',
        f'pytest /tests/t.py || failed=1\necho 1 > {R}\n[ -z "$failed" ] || echo 0 > {R}\n',
        # The output is graded and the script leaves on a failure.
        f"pytest /tests/t.py > /tmp/out 2>&1\n"
        f"if grep -q FAILED /tmp/out; then echo 0 > {R}; exit 0; fi\necho 1 > {R}\n",
        # `set -e` or an exiting ERR trap stops a failing run first.
        f"set -e\npytest /tests/t.py\necho 1 > {R}\n",
        f"set -eo pipefail\npytest /tests/t.py | tee run.log\necho 1 > {R}\n",
        f"trap 'echo 0 > {R}; exit 1' ERR\npytest /tests/t.py\necho 1 > {R}\n",
        # The write of 1 is conditional or does not replace the recorded failure.
        f"pytest /tests/t.py && {{ echo 1 > {R}; }}\n",
        f"ok() {{ echo 1 > {R}; }}\npytest /tests/t.py && ok\n",
        f"pytest /tests/t.py || echo 0 > {R}\necho 1 >> {R}\n",
        f"echo 1 > {R}\npytest /tests/t.py || echo 0 > {R}\n",
        # A bare `exec` only redirects.
        f"pytest /tests/t.py || exit 1\nexec 3>&1\necho 1 > {R}\n",
        # Under `set -e` a failing subshell or function call ends the script.
        f"set -e\n( cd /tests && pytest t.py || exit 1 )\necho 1 > {R}\n",
        f"set -e\nrun() {{ pytest /tests/t.py || return 1; }}\nrun\necho 1 > {R}\n",
        # The caller checks the function or subshell status and leaves.
        f"run() {{ pytest /tests/t.py || return 1; }}\nrun || exit 1\necho 1 > {R}\n",
        f"( pytest /tests/t.py || exit 1 ) || exit 1\necho 1 > {R}\n",
        f"fail() {{ echo 0 > {R}; exit 1; }}\nrun() {{ pytest /tests/t.py || fail; }}\nrun\n"
        f"echo 1 > {R}\n",
    ],
)
def test_exit_status_masked_fallthrough_negative(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "EXIT_STATUS_MASKED") == []


def test_exit_status_masked_bare_exec_is_not_an_exit(tmp_path: Path) -> None:
    script = f"pytest /tests/t.py || echo 0 > {R}\nexec 3>&1\necho 1 > {R}\n"
    assert of_kind(shell_task(tmp_path, script), "EXIT_STATUS_MASKED") == [
        ("tests/test.sh", 1, "ERROR")
    ]


# -- REWARD_CHANNEL_UNSAFE -------------------------------------------------------------------

CANONICAL_TEST_SH = """#!/bin/bash
apt-get update
apt-get install -y curl
curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh
source $HOME/.local/bin/env
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set."
    exit 1
fi
uvx -p 3.13 -w pytest==8.4.1 pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""
SEPARATE_TOML = 'artifacts = ["/app/out"]\n[verifier]\nenvironment_mode = "separate"\n'


def test_reward_channel_errexit_before_reward_write(tmp_path: Path) -> None:
    script = "set -e\ncd /tests\npytest test_outputs.py\necho 1 > /logs/verifier/reward.txt\n"
    for name, toml in (("shared", ""), ("separate", SEPARATE_TOML)):
        report = shell_task(tmp_path / name, script, toml=toml)
        found = [f for f in report.findings if f.kind == "REWARD_CHANNEL_UNSAFE"]
        assert [(f.line, f.severity, f.details["variant"]) for f in found] == [
            (3, "WARNING", "errexit_before_reward")
        ]
        assert report.passed


@pytest.mark.parametrize(
    "script",
    [
        # EXIT trap records the failure.
        "set -e\ntrap 'echo 0 > /logs/verifier/reward.txt' EXIT\ncd /tests\npytest t.py\n"
        "echo 1 > /logs/verifier/reward.txt\n",
        "set -e\ntrap cleanup ERR\ncd /tests\npytest t.py\necho 1 > /logs/verifier/reward.txt\n",
        # Default 0 written first.
        "set -e\necho 0 > /logs/verifier/reward.txt\ncd /tests\npytest t.py\n"
        "echo 1 > /logs/verifier/reward.txt\n",
        # The runner is guarded, so set -e does not abort.
        "set -e\nrm -f /logs/verifier/reward.txt\ncd /tests\n"
        "if pytest t.py; then echo 1 > /logs/verifier/reward.txt; "
        "else echo 0 > /logs/verifier/reward.txt; fi\n",
        "set -e\nrm -f /logs/verifier/reward*\ncd /tests\nrc=0\npytest t.py || rc=$?\n"
        'echo "$rc" > /logs/verifier/reward.txt\n',
        # Reward writing is delegated to Python.
        "set -e\ncd /tests\npytest t.py\n",
        "set -e\ncd /tests\npython /tests/grade.py --out /logs/verifier/reward.json\n",
    ],
)
def test_reward_channel_negative(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    assert of_kind(report, "REWARD_CHANNEL_UNSAFE") == []


LOGS_DOCKERFILE = SHARED_DOCKERFILE + "RUN mkdir -p /logs/verifier && chmod 777 /logs/verifier\n"


def test_reward_channel_canonical_harbor_template_is_quiet(tmp_path: Path) -> None:
    # Harbor clears /logs/verifier before it runs test.sh, so the stock template is safe.
    for name, toml in (("shared", ""), ("separate", SEPARATE_TOML)):
        report = shell_task(tmp_path / name, CANONICAL_TEST_SH, toml=toml)
        assert report.findings == (), name


@pytest.mark.parametrize(
    "dockerfile",
    [
        LOGS_DOCKERFILE,
        SHARED_DOCKERFILE + "RUN mkdir -p /logs/{agent,verifier}\n",
        SHARED_DOCKERFILE + "RUN apt-get update && chown -R agent:agent /logs\n",
        SHARED_DOCKERFILE + "RUN install -d -m 0777 /logs/verifier\n",
        SHARED_DOCKERFILE + "RUN echo 1 > /logs/verifier/reward.txt\n",
        SHARED_DOCKERFILE + "COPY seed/ /logs/verifier/\n",
        "FROM python:3.12-slim\nWORKDIR /logs/verifier\nWORKDIR /app\n",
        "FROM x AS base\nRUN mkdir -p /logs/verifier\nFROM base\nWORKDIR /app\n",
    ],
)
def test_reward_channel_stale_reward_when_agent_image_has_logs_dir(
    tmp_path: Path, dockerfile: str
) -> None:
    shared = shell_task(tmp_path / "shared", CANONICAL_TEST_SH, dockerfile=dockerfile)
    found = [f for f in shared.findings if f.kind == "REWARD_CHANNEL_UNSAFE"]
    assert [(f.line, f.severity, f.details["variant"]) for f in found] == [
        (12, "WARNING", "stale_reward")
    ]
    assert found[0].details["reason"] == "logs_dir_in_agent_image"
    assert found[0].details["first_fallible_line"] == 2
    assert "Harbor clears /logs/verifier before verification" in found[0].message
    assert kinds(shared) == ["REWARD_CHANNEL_UNSAFE"]

    separate = shell_task(
        tmp_path / "separate", CANONICAL_TEST_SH, dockerfile=dockerfile, toml=SEPARATE_TOML
    )
    assert separate.findings == ()


def test_reward_channel_stale_reward_reports_the_dockerfile_line(tmp_path: Path) -> None:
    report = shell_task(tmp_path, CANONICAL_TEST_SH, dockerfile=LOGS_DOCKERFILE)
    (finding,) = report.findings
    assert finding.details["dockerfile_line"] == 3
    assert "(line 3)" in finding.message


@pytest.mark.parametrize(
    "dockerfile",
    [
        SHARED_DOCKERFILE + "RUN mkdir -p /var/logs/verifier /app/logs /logs/agent\n",
        SHARED_DOCKERFILE + "RUN ls /logs/verifier || true\n",
        SHARED_DOCKERFILE + "RUN rm -rf /logs/verifier\n",
        SHARED_DOCKERFILE + "COPY logs/ /app/logs/verifier/\n",
        "FROM x AS scratchpad\nRUN mkdir -p /logs/verifier\nFROM x\nWORKDIR /app\n",
    ],
)
def test_reward_channel_ignores_unrelated_logs_paths(tmp_path: Path, dockerfile: str) -> None:
    report = shell_task(tmp_path, CANONICAL_TEST_SH, dockerfile=dockerfile)
    assert of_kind(report, "REWARD_CHANNEL_UNSAFE") == []


def test_reward_channel_stale_reward_cleared_or_defaulted(tmp_path: Path) -> None:
    for name, prefix in (
        ("cleared", "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json\n"),
        ("glob", "rm -rf /logs/verifier/*\n"),
        ("default", "echo 0 > /logs/verifier/reward.txt\n"),
        ("trap", "trap 'echo 0 > /logs/verifier/reward.txt' EXIT\n"),
    ):
        report = shell_task(
            tmp_path / name,
            "#!/bin/bash\n" + prefix + CANONICAL_TEST_SH,
            dockerfile=LOGS_DOCKERFILE,
        )
        assert of_kind(report, "REWARD_CHANNEL_UNSAFE") == [], name


@pytest.mark.parametrize(
    ("script", "line", "path"),
    [
        (
            "cd /tests\npytest t.py\necho $? > /app/reward.txt\n",
            3,
            "/app/reward.txt",
        ),
        (
            "cd /tmp\npytest /tests/t.py\n"
            "if [ $? -eq 0 ]; then echo 1 > reward.json; else echo 0 > reward.json; fi\n",
            3,
            "/tmp/reward.json",
        ),
        (
            "cd /tests\npytest t.py\necho $? | tee /tmp/reward.txt\n",
            3,
            "/tmp/reward.txt",
        ),
    ],
)
def test_reward_channel_stale_reward_outside_logs_verifier(
    tmp_path: Path, script: str, line: int, path: str
) -> None:
    shared = shell_task(tmp_path / "shared", script)
    found = [f for f in shared.findings if f.kind == "REWARD_CHANNEL_UNSAFE"]
    assert [(f.line, f.severity, f.details["variant"]) for f in found] == [
        (line, "WARNING", "stale_reward")
    ]
    assert found[0].details["reason"] == "reward_outside_logs_verifier"
    assert found[0].details["reward_path"] == path
    assert "Harbor clears only /logs/verifier" in found[0].message

    separate = shell_task(tmp_path / "separate", script, toml=SEPARATE_TOML)
    assert of_kind(separate, "REWARD_CHANNEL_UNSAFE") == []


@pytest.mark.parametrize(
    "script",
    [
        "rm -f /app/reward.txt\ncd /tests\npytest t.py\necho $? > /app/reward.txt\n",
        "echo 0 > /app/reward.txt\ncd /tests\npytest t.py\necho $? > /app/reward.txt\n",
        "cd /tests\npytest t.py\necho $? > /logs/verifier/reward.txt\n",
        # The target is not known statically.
        'cd /tests\npytest t.py\necho $? > "$REWARD_FILE"\n',
        # Nothing can fail before the first write.
        "echo 0 > /app/reward.txt\ncd /tests\npytest t.py && echo 1 > /app/reward.txt\n",
    ],
)
def test_reward_channel_stale_reward_outside_negative(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "REWARD_CHANNEL_UNSAFE") == []


@pytest.mark.parametrize(
    ("script", "line"),
    [
        # A pipeline is one statement under `set -e`.
        (
            "set -e\ncd /tests\ntimeout 60 python -I -m pytest /tests/t.py | tee /tmp/log\n"
            "echo 1 > /logs/verifier/reward.txt\n",
            3,
        ),
        (
            "set -eo pipefail\ncd /tests\npytest t.py | tee /tmp/log\n"
            "echo 1 > /logs/verifier/reward.txt\n",
            3,
        ),
        # Any fallible command before the first write aborts the script the same way.
        (
            "set -e\napt-get update\ncd /tests\npytest t.py || rc=$?\n"
            'echo "${rc:-0}" > /logs/verifier/reward.txt\n',
            2,
        ),
        # The runner is the better anchor when both qualify.
        (
            "set -e\napt-get update\ncd /tests\npytest t.py\necho 1 > /logs/verifier/reward.txt\n",
            4,
        ),
    ],
)
def test_reward_channel_errexit_covers_pipelines_and_setup_commands(
    tmp_path: Path, script: str, line: int
) -> None:
    for name, toml in (("shared", ""), ("separate", SEPARATE_TOML)):
        report = shell_task(tmp_path / name, script, toml=toml)
        found = [f for f in report.findings if f.kind == "REWARD_CHANNEL_UNSAFE"]
        assert [(f.line, f.severity, f.details["variant"]) for f in found] == [
            (line, "WARNING", "errexit_before_reward")
        ]


@pytest.mark.parametrize(
    "script",
    [
        # A fallible command after the reward is written cannot lose it.
        "set -e\ncd /tests\npytest t.py || rc=$?\n"
        'echo "${rc:-0}" > /logs/verifier/reward.txt\ncp /tmp/log /logs/verifier/\n',
        "set -e\napt-get update || true\ncd /tests\npytest t.py || rc=$?\n"
        'echo "${rc:-0}" > /logs/verifier/reward.txt\n',
        "set -e\nif ! apt-get update; then echo skipped; fi\ncd /tests\npytest t.py || rc=$?\n"
        'echo "${rc:-0}" > /logs/verifier/reward.txt\n',
        "set +e\napt-get update\ncd /tests\npytest t.py\necho $? > /logs/verifier/reward.txt\n",
    ],
)
def test_reward_channel_errexit_negative_for_guarded_setup(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "REWARD_CHANNEL_UNSAFE") == []


def test_partial_shell_coverage_abstains_from_absence_based_warnings(tmp_path: Path) -> None:
    script = 'set -e\neval "$SETUP"\ncd /tests\npytest t.py\necho 1 > /logs/verifier/reward.txt\n'
    report = shell_task(tmp_path, script)
    assert report.coverage["shell"] == "partial"
    assert of_kind(report, "REWARD_CHANNEL_UNSAFE") == []
    # Presence-based rules still run.
    masked = shell_task(tmp_path / "m", 'eval "$SETUP"\npytest /tests/t.py | tee log\n')
    assert masked.coverage["shell"] == "partial"
    assert len(of_kind(masked, "EXIT_STATUS_MASKED")) == 1


# -- TIMEOUT_BUDGET_MISMATCH -----------------------------------------------------------------

REWARD_TAIL = "echo $? > /logs/verifier/reward.txt\n"


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("timeout 0 pytest /tests/t.py\n", "ERROR"),
        ("timeout 300 pytest /tests/t.py\n", "ERROR"),
        ("timeout 5m pytest /tests/t.py\n", "ERROR"),
        ("timeout 120.5s pytest /tests/t.py\n", "ERROR"),
        ("timeout -k 5 300 pytest /tests/t.py\n", "ERROR"),
        ("timeout -k=5 300 pytest /tests/t.py\n", "ERROR"),
        ("timeout --kill-after=5 -s KILL 1h pytest /tests/t.py\n", "ERROR"),
        (
            "timeout --signal=KILL --preserve-status -v --foreground 121 pytest /tests/t.py\n",
            "ERROR",
        ),
        # inner == outer is allowed for an exit-code verifier ...
        ("timeout 120 pytest /tests/t.py\n", None),
        ("timeout 2m pytest /tests/t.py\n", None),
        ("timeout 119.5 pytest /tests/t.py\n", None),
        # ... but leaves no time for a reward write that follows.
        ("timeout 120 pytest /tests/t.py\n" + REWARD_TAIL, "ERROR"),
        ("timeout 2m pytest /tests/t.py\n" + REWARD_TAIL, "ERROR"),
        ("timeout 119 pytest /tests/t.py\n" + REWARD_TAIL, "WARNING"),
        ("timeout 118.5 pytest /tests/t.py\n" + REWARD_TAIL, "WARNING"),
        ("timeout 118 pytest /tests/t.py\n" + REWARD_TAIL, None),
        ("timeout 60 pytest /tests/t.py\n" + REWARD_TAIL, None),
        ("echo 0 > /logs/verifier/reward.txt\ntimeout 120 pytest /tests/t.py\n", None),
        # Durations of separate commands are never summed.
        ("timeout 70 pytest /tests/a.py\ntimeout 70 pytest /tests/b.py\n" + REWARD_TAIL, None),
        ('timeout "$LIMIT" pytest /tests/t.py\n' + REWARD_TAIL, None),
    ],
)
def test_timeout_budget(tmp_path: Path, script: str, expected: str | None) -> None:
    report = shell_task(tmp_path, "rm -f /logs/verifier/reward.txt\ncd /tests\n" + script)
    found = of_kind(report, "TIMEOUT_BUDGET_MISMATCH")
    assert [sev for _, _, sev in found] == ([] if expected is None else [expected])


def test_timeout_without_outer_budget_and_override(tmp_path: Path) -> None:
    script = "cd /tests\ntimeout 300 pytest t.py\ntimeout 0 pytest t.py\n"
    task = make_task(tmp_path / "t", {"task.toml": "", "tests/test.sh": script})
    assert of_kind(audit_task_bundle(task), "TIMEOUT_BUDGET_MISMATCH") == [
        ("tests/test.sh", 3, "ERROR")
    ]
    overridden = audit_task_bundle(task, outer_timeout_s=200)
    assert of_kind(overridden, "TIMEOUT_BUDGET_MISMATCH") == [
        ("tests/test.sh", 2, "ERROR"),
        ("tests/test.sh", 3, "ERROR"),
    ]
    with pytest.raises(ValueError, match="positive"):
        audit_task_bundle(task, outer_timeout_s=0)


def test_effective_outer_timeout_feeds_python_timeout_rule(tmp_path: Path) -> None:
    py = (
        "import subprocess\n\ndef test_x():\n    subprocess.run(['true'], timeout=90, check=True)\n"
    )

    def run(name: str, script: str) -> TaskAuditReport:
        return shell_task(tmp_path / name, script, extra={"tests/test_outputs.py": py})

    wrapped = run("wrapped", "cd /tests\ntimeout 60 pytest test_outputs.py\n")
    assert wrapped.effective_outer_timeout_s == 60.0
    assert of_kind(wrapped, "INNER_TIMEOUT_OVERFLOW") == [("tests/test_outputs.py", 4, "ERROR")]
    assert of_kind(wrapped, "TIMEOUT_BUDGET_MISMATCH") == []

    plain = run("plain", "cd /tests\npytest test_outputs.py\n")
    assert plain.effective_outer_timeout_s == 120.0
    assert of_kind(plain, "INNER_TIMEOUT_OVERFLOW") == []

    # The report carries the tightest runner budget; each file is checked against its own.
    mixed = run("mixed", "cd /tests\ntimeout 60 pytest a.py\npytest test_outputs.py\n")
    assert mixed.effective_outer_timeout_s == 60.0
    assert of_kind(mixed, "INNER_TIMEOUT_OVERFLOW") == []


def test_python_timeout_rule_uses_the_budget_of_each_runner(tmp_path: Path) -> None:
    def py(seconds: int) -> str:
        return (
            "import subprocess\n\ndef test_x():\n"
            f"    subprocess.run(['true'], timeout={seconds}, check=True)\n"
        )

    def overflow(
        name: str, script: str, files: dict[str, str | bytes], toml: str = ""
    ) -> list[str]:
        task = make_task(
            tmp_path / name,
            {"task.toml": toml, "environment/Dockerfile": SHARED_DOCKERFILE, **files},
        )
        task.joinpath("tests", "test.sh").write_bytes(script.encode())
        report = audit_task_bundle(task)
        return [f.file for f in report.findings if f.kind == "INNER_TIMEOUT_OVERFLOW"]

    outer = "[verifier]\ntimeout_sec = 900.0\n"
    pair: dict[str, str | bytes] = {"tests/setup.py": py(400), "tests/test_outputs.py": py(90)}

    # A generous timeout on one runner no longer hides the overflow under another.
    two: dict[str, str | bytes] = {"tests/run_checks.py": py(400), "tests/test_outputs.py": py(90)}
    script = "timeout 600 python /tests/run_checks.py\ntimeout 30 pytest /tests/test_outputs.py\n"
    assert overflow("runners", script, two, outer) == ["tests/test_outputs.py"]
    # A setup script is not a test runner, but its file still gets the budget it runs under.
    script = "timeout 600 python /tests/setup.py\ntimeout 30 pytest /tests/test_outputs.py\n"
    assert overflow("masked", script, pair, outer) == ["tests/test_outputs.py"]
    swapped = "timeout 30 python /tests/setup.py\ntimeout 600 pytest /tests/test_outputs.py\n"
    assert overflow("swapped", swapped, pair, outer) == ["tests/setup.py"]

    # Without an outer timeout, an unwrapped runner leaves the wrapped one checked.
    script = "python /tests/setup.py\ntimeout 30 pytest /tests/test_outputs.py\n"
    assert overflow("unwrapped", script, pair) == ["tests/test_outputs.py"]

    # A file run twice is held to the tighter budget; relative paths follow `cd`.
    twice = (
        "cd /tests\ntimeout 600 pytest test_outputs.py\ntimeout 30 pytest test_outputs.py::test_x\n"
    )
    assert overflow("twice", twice, {"tests/test_outputs.py": py(90)}, outer) == [
        "tests/test_outputs.py"
    ]

    # Directory targets and bare `pytest` cover every file below them.
    nested: dict[str, str | bytes] = {
        "tests/unit/test_a.py": py(90),
        "tests/slow/test_b.py": py(90),
        "tests/helpers.py": py(90),
    }
    by_dir = "timeout 30 pytest /tests/unit\ntimeout 600 pytest /tests/slow\n"
    assert overflow("by_dir", by_dir, nested, outer) == ["tests/helpers.py", "tests/unit/test_a.py"]
    suite = "cd /tests\ntimeout 600 pytest\ntimeout 30 pytest unit/test_a.py\n"
    assert overflow("suite", suite, nested, outer) == ["tests/unit/test_a.py"]
    roomy = "timeout 600 pytest /tests\n"
    assert overflow("roomy", roomy, nested, outer) == []
    tight = "timeout 30 python -m pytest /tests\n"
    assert sorted(overflow("tight", tight, nested, outer)) == sorted(nested)

    # The scalar on the report is the tightest known budget.
    script = "timeout 600 python /tests/run_checks.py\ntimeout 30 pytest /tests/test_outputs.py\n"
    task = make_task(tmp_path / "scalar", {"task.toml": outer, "tests/test.sh": script})
    assert audit_task_bundle(task).effective_outer_timeout_s == 30.0
    unbounded = make_task(tmp_path / "unbounded", {"task.toml": "", "tests/test.sh": script[12:]})
    assert audit_task_bundle(unbounded).effective_outer_timeout_s == 30.0


# -- ENV_SECRET_EXPOSED_TO_AGENT -------------------------------------------------------------

LIVE_TOKEN = "sk-" + "ant-" + "a1b2c3" * 5
AWS_STYLE_ID = "AKIA" + "ABCDEFGHIJKLMNOP"


def secret_findings(report: TaskAuditReport) -> list[tuple[str, str]]:
    return [
        (f.file, f.details["variable"])
        for f in report.findings
        if f.kind == "ENV_SECRET_EXPOSED_TO_AGENT"
    ]


def test_env_secret_cross_layer_sources(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": (
                '[verifier.env]\nJUDGE_ENDPOINT_KEY = "${JUDGE_ENDPOINT_KEY}"\n'
                '[environment.env]\nANTHROPIC_API_KEY = "${ANTHROPIC_API_KEY}"\nMODE = "fast"\n'
                '[agent.env]\nGRADER_TOKEN = "host-supplied"\nDATA_DIR = "data"\n'
            ),
            "environment/Dockerfile": (
                "FROM python:3.12 AS old\n"
                "ENV XAI_API_KEY=not-reachable-value\n"
                "FROM python:3.12\n"
                "ARG JUDGE_ENDPOINT_KEY\n"
                f"ARG BUILD_ID={AWS_STYLE_ID}\n"
                "ENV JUDGE_ENDPOINT_KEY=$JUDGE_ENDPOINT_KEY \\\n"
                f"    SERVICE_URL={LIVE_TOKEN}\n"
                "ENV HIDDEN_SECRET=from-image CHECK_PASSWORD=from-image\n"
            ),
            "tests/test.sh": 'curl -H "x: $CHECK_PASSWORD" localhost\n',
            "tests/test_outputs.py": (
                "import os\n\nTOKEN = os.environ['GRADER_TOKEN']\n"
                "OTHER = os.getenv('DATA_DIR')\nMORE = os.environ.get('HIDDEN_SECRET')\n"
            ),
        },
    )
    report = audit_task_bundle(task)
    assert sorted(secret_findings(report)) == [
        ("environment/Dockerfile", "BUILD_ID"),
        ("environment/Dockerfile", "CHECK_PASSWORD"),
        ("environment/Dockerfile", "HIDDEN_SECRET"),
        ("environment/Dockerfile", "JUDGE_ENDPOINT_KEY"),
        ("environment/Dockerfile", "SERVICE_URL"),
        ("task.toml", "ANTHROPIC_API_KEY"),
        ("task.toml", "GRADER_TOKEN"),
    ]
    by_var = {
        f.details["variable"]: f for f in report.findings if f.kind == "ENV_SECRET_EXPOSED_TO_AGENT"
    }
    assert by_var["JUDGE_ENDPOINT_KEY"].line == 6
    assert by_var["ANTHROPIC_API_KEY"].line == 4
    assert by_var["GRADER_TOKEN"].line == 7
    assert all(f.severity == "ERROR" for f in by_var.values())
    serialized = json.dumps(report.to_dict())
    for secret in (LIVE_TOKEN, AWS_STYLE_ID, "host-supplied", "from-image"):
        assert secret not in serialized


@pytest.mark.parametrize(
    "value",
    [
        "",
        "dummy",
        "changeme",
        "TEST",
        "fake",
        "none",
        "null",
        "placeholder",
        "example",
        "dummy-key",
        "test_api_key",
        "/run/secrets/openai",
    ],
)
def test_env_secret_ignores_placeholders_and_paths(tmp_path: Path, value: str) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": (
                '[verifier.env]\nOPENAI_API_KEY = "x"\n'
                f'[environment.env]\nOPENAI_API_KEY = "{value}"\n'
            ),
            "environment/Dockerfile": f'FROM x\nENV OPENAI_API_KEY="{value}"\n',
        },
    )
    assert secret_findings(audit_task_bundle(task)) == []


def test_env_secret_never_flags_verifier_side(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": '[verifier.env]\nOPENAI_API_KEY = "${OPENAI_API_KEY}"\n',
            "environment/Dockerfile": "FROM x\nENV APP_MODE=production PORT=8080\n",
            "tests/Dockerfile": f"FROM y\nENV OPENAI_API_KEY={LIVE_TOKEN}\n",
            "tests/test_outputs.py": "import os\nKEY = os.environ['OPENAI_API_KEY']\n",
        },
    )
    assert secret_findings(audit_task_bundle(task)) == []


# -- DOCKERFILE_ORACLE_OR_TEST_LEAK ----------------------------------------------------------

ROOT_FILES: dict[str, str | bytes] = {
    "task.toml": "",
    "solve.sh": "#!/bin/bash\necho solved\n",
    "solution/solve.py": "print('answer')\n",
    "tests/test.sh": "cd /tests\npytest /tests/test_outputs.py\n",
    "tests/test_outputs.py": "def test_x():\n    assert 1 + 1 == 2\n",
    "app/main.py": "print('app')\n",
}


def leak_findings(task: Path) -> list[tuple[int, str, str]]:
    return [
        (f.line, f.severity, f.details["exposure"])
        for f in audit_task_bundle(task).findings
        if f.kind == "DOCKERFILE_ORACLE_OR_TEST_LEAK"
    ]


@pytest.mark.parametrize(
    ("dockerfile", "expected"),
    [
        ("FROM x\nWORKDIR /app\nCOPY . .\n", [(3, "ERROR", "final_image")]),
        ("FROM x\nCOPY tests/ /opt/tests/\n", [(2, "ERROR", "final_image")]),
        ("FROM x\nADD solution /opt/solution\n", [(2, "ERROR", "final_image")]),
        ("FROM x\nCOPY solve.sh /usr/local/bin/\n", [(2, "ERROR", "final_image")]),
        ('FROM x\nCOPY ["app", "tests/test_outputs.py", "/srv/"]\n', [(2, "ERROR", "final_image")]),
        ("FROM x\nCOPY *.sh /srv/\n", [(2, "ERROR", "final_image")]),
        (
            "FROM x\nWORKDIR /app\nCOPY . /app\nRUN pip install . && rm -rf /app/tests solution "
            "/app/solve.sh\n",
            [(3, "WARNING", "layer_history")],
        ),
        (
            "FROM x\nWORKDIR /app\nCOPY . /app\nRUN rm -rf /app/tests\n",
            [(3, "ERROR", "final_image")],
        ),
        (
            "FROM x AS build\nCOPY solution /src/solution\nRUN make -C /src\n"
            "FROM x\nCOPY --from=build /src/out/tool /usr/bin/tool\n",
            [(2, "WARNING", "builder_stage")],
        ),
        (
            "FROM x AS build\nCOPY solution /src/solution\n"
            "FROM x\nCOPY --from=build /src /opt/src\n",
            [(2, "ERROR", "final_image")],
        ),
        (
            "FROM x AS base\nCOPY tests /tests\nFROM base\nRUN rm -rf /tests\n",
            [(2, "WARNING", "layer_history")],
        ),
        ("FROM x\nCOPY app /app\n", []),
        ("FROM x AS scratchpad\nCOPY . /all\nFROM x\nCOPY app /app\n", []),
        ("FROM x\nRUN --mount=type=bind,source=tests,target=/t pytest /t\nCOPY app /app\n", []),
        ("FROM x\nADD https://example.invalid/solution/solve.py /app/\n", []),
        ("FROM x\nCOPY --from=ghcr.io/example/tools:1 /solution /tools\n", []),
    ],
)
def test_dockerfile_leak_root_context(
    tmp_path: Path, dockerfile: str, expected: list[tuple[int, str, str]]
) -> None:
    task = make_task(tmp_path / "t", {**ROOT_FILES, "Dockerfile": dockerfile})
    assert leak_findings(task) == expected


def test_dockerfile_leak_respects_dockerignore(tmp_path: Path) -> None:
    files = {**ROOT_FILES, "Dockerfile": "FROM x\nCOPY . /app\n"}
    ignored = make_task(
        tmp_path / "ignored",
        {**files, ".dockerignore": "# keep oracles out\ntests\n/solution/\n*.sh\n"},
    )
    assert leak_findings(ignored) == []

    negated = make_task(
        tmp_path / "negated",
        {**files, ".dockerignore": "tests\nsolution\nsolve.sh\n!tests/test_outputs.py\n"},
    )
    report = audit_task_bundle(negated)
    (finding,) = [f for f in report.findings if f.kind == "DOCKERFILE_ORACLE_OR_TEST_LEAK"]
    assert finding.details["leaked_files"] == ["tests/test_outputs.py"]

    last_wins = make_task(
        tmp_path / "last_wins",
        {**files, ".dockerignore": "!tests\n**/*.py\ntests\nsolution\nsolve.sh\n"},
    )
    assert leak_findings(last_wins) == []


def test_dockerfile_leak_byte_identical_copy_in_environment_context(tmp_path: Path) -> None:
    oracle = "def solve(n):\n    return n * n\n" + FILLER
    files: dict[str, str | bytes] = {
        "task.toml": "",
        "environment/Dockerfile": "FROM x\nWORKDIR /app\nCOPY . /app/\n",
        "environment/ref/impl.py": oracle,
        "environment/checks.py": "def test_x():\n    assert 1 + 1 == 2\n" + FILLER,
        "environment/tiny.py": "x = 1\n",
        "environment/main.py": "print('different')\n" + FILLER,
        "solution/solve.py": oracle,
        "solution/tiny.py": "x = 1\n",
        "tests/test_outputs.py": "def test_x():\n    assert 1 + 1 == 2\n" + FILLER,
        "tests/data.json": "print('different')\n" + FILLER,
        "tests/Dockerfile.unused": "FROM x\nCOPY . /tests\n",
    }
    report = audit_task_bundle(make_task(tmp_path / "t", files))
    (finding,) = [f for f in report.findings if f.kind == "DOCKERFILE_ORACLE_OR_TEST_LEAK"]
    assert (finding.file, finding.line, finding.severity) == ("environment/Dockerfile", 3, "ERROR")
    assert finding.details["leaked_files"] == ["environment/checks.py", "environment/ref/impl.py"]
    assert finding.details["reasons"] == [
        "identical to solution/solve.py",
        "identical to tests/test_outputs.py",
    ]


def test_dockerfile_leak_never_checks_verifier_dockerfile(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": "",
            "tests/Dockerfile": "FROM x\nCOPY . /tests\n",
            "tests/test_outputs.py": "def test_x():\n    assert 1 + 1 == 2\n",
        },
    )
    assert leak_findings(task) == []


def test_dockerfile_git_history_warnings(tmp_path: Path) -> None:
    files = {
        **ROOT_FILES,
        ".git/HEAD": "ref: refs/heads/main\n",
        ".dockerignore": "tests\nsolution\nsolve.sh\n",
    }
    copied = make_task(tmp_path / "copied", {**files, "Dockerfile": "FROM x\nCOPY . /app\n"})
    assert leak_findings(copied) == [(2, "WARNING", "git_history")]
    cleaned = make_task(
        tmp_path / "cleaned",
        {**files, "Dockerfile": "FROM x\nCOPY . /app\nRUN rm -rf /app/.git\n"},
    )
    assert leak_findings(cleaned) == []

    def clone(name: str, run: str) -> list[tuple[int, str, str]]:
        return leak_findings(
            make_task(
                tmp_path / name, {"task.toml": "", "Dockerfile": f"FROM x\nWORKDIR /app\n{run}\n"}
            )
        )

    base = "RUN git clone https://example.invalid/repo.git . && git checkout abc123"
    assert clone("full", base) == [(3, "WARNING", "git_history")]
    assert clone(
        "reset", "RUN git clone https://example.invalid/r.git .\nRUN git reset --hard abc"
    ) == [(3, "WARNING", "git_history")]
    assert clone("removed", base + " && rm -rf .git") == []
    assert (
        clone(
            "shallow", "RUN git clone --depth 1 https://example.invalid/r.git . && git checkout x"
        )
        == []
    )
    assert clone("tip", "RUN git clone https://example.invalid/repo.git .") == []


# -- Python verifier scope -------------------------------------------------------------------


def test_python_scope_is_limited_to_tests_directory(tmp_path: Path) -> None:
    leaky = "from solution import solve\n"
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": "",
            "solution/solve.py": leaky,
            "environment/app/check.py": leaky,
            "environment/Dockerfile": "FROM x\n",
            "tests/nested/test_deep.py": leaky,
            "tests/__pycache__/cached.py": leaky,
        },
    )
    report = audit_task_bundle(task)
    assert [(f.kind, f.file) for f in report.findings] == [
        ("IN_PROCESS_SOLVER_IMPORT", "tests/nested/test_deep.py")
    ]
    assert report.files_scanned == 3


def test_spawned_worker_files_skip_in_process_rules(tmp_path: Path) -> None:
    worker = "import sys\nsys.path.insert(0, '/app')\nimport solution\nprint(solution.solve(3))\n"
    spawner = (
        "import subprocess\nimport sys\nfrom pathlib import Path\n\n"
        "WORKER = Path(__file__).parent / 'worker.py'\n\n"
        "def test_x():\n"
        "    subprocess.run([sys.executable, str(WORKER)], timeout=30, check=True)\n"
    )
    base: dict[str, str | bytes] = {"task.toml": "", "tests/worker.py": worker}

    spawned = audit_task_bundle(
        make_task(tmp_path / "a", {**base, "tests/test_outputs.py": spawner})
    )
    assert kinds(spawned, file="tests/worker.py") == []

    unspawned = audit_task_bundle(
        make_task(
            tmp_path / "b",
            {**base, "tests/test_outputs.py": "def test_x():\n    assert 1 + 1 == 2\n"},
        )
    )
    assert kinds(unspawned, file="tests/worker.py") == [
        "SYS_PATH_AGENT_INSERTION",
        "IN_PROCESS_SOLVER_IMPORT",
    ]

    executed = audit_task_bundle(
        make_task(
            tmp_path / "c",
            {
                **base,
                "tests/test_outputs.py": spawner,
                "tests/test.sh": "cd /tests\npython worker.py\n",
            },
        )
    )
    assert len(kinds(executed, file="tests/worker.py")) == 2

    as_test_module = audit_task_bundle(
        make_task(
            tmp_path / "d",
            {
                "task.toml": "",
                "tests/test_worker.py": worker,
                "tests/test_outputs.py": spawner.replace("worker.py", "test_worker.py"),
            },
        )
    )
    assert len(kinds(as_test_module, file="tests/test_worker.py")) == 2


def test_local_test_modules_are_not_candidate_modules(tmp_path: Path) -> None:
    test_py = "import audit\nfrom solver import run\n\ndef test_x():\n    assert audit.ok()\n"
    local = audit_task_bundle(
        make_task(
            tmp_path / "local",
            {
                "task.toml": "",
                "tests/test_outputs.py": test_py,
                "tests/audit.py": "def ok():\n    return True\n",
            },
        )
    )
    assert of_kind(local, "IN_PROCESS_SOLVER_IMPORT") == [("tests/test_outputs.py", 2, "ERROR")]
    absent = audit_task_bundle(
        make_task(tmp_path / "absent", {"task.toml": "", "tests/test_outputs.py": test_py})
    )
    assert [line for _, line, _ in of_kind(absent, "IN_PROCESS_SOLVER_IMPORT")] == [1, 2]
    custom = audit_task_bundle(
        make_task(tmp_path / "custom", {"task.toml": "", "tests/test_outputs.py": test_py}),
        candidate_modules=("audit",),
    )
    assert [line for _, line, _ in of_kind(custom, "IN_PROCESS_SOLVER_IMPORT")] == [1]


def test_agent_roots_and_runner_cwd_reach_the_python_rules(tmp_path: Path) -> None:
    py = (
        "import pickle\nfrom pathlib import Path\n\n"
        "def test_a():\n    pickle.loads(Path('/app/out/model.pkl').read_bytes())\n\n"
        "def test_b():\n    pickle.loads(Path('/app/other/model.pkl').read_bytes())\n\n"
        "def test_c():\n    pickle.loads(Path('model.pkl').read_bytes())\n"
    )
    kind = "UNSAFE_CANDIDATE_DESERIALIZATION"

    def lines(name: str, script: str, toml: str = "") -> list[int]:
        report = shell_task(tmp_path / name, script, toml=toml, extra={"tests/test_outputs.py": py})
        return [line for _, line, _ in of_kind(report, kind)]

    assert lines("shared_tests_cwd", "cd /tests\npytest test_outputs.py\n") == [5, 8]
    assert lines("shared_agent_cwd", "pytest /tests/test_outputs.py\n") == [5, 8, 11]
    assert lines("separate", "cd /tests\npytest test_outputs.py\n", SEPARATE_TOML) == [5]


# -- suppression -----------------------------------------------------------------------------


def test_inline_suppression_parsing() -> None:
    text = (
        "# rlvr-qa: file-ignore[RULE_F, rule_g]\n"
        "x = 1  # rlvr-qa: ignore[RULE_A, RULE_B] reviewed\n"
        "y = 2  # rlvr-qa: ignore=RULE_C\n"
        "z = '# rlvr-qa: ignore[RULE_D]'\n" + "\n" * 7 + "# rlvr-qa: file-ignore[RULE_LATE]\n"
    )
    parsed = parse_inline_suppressions(text, syntax="python")
    assert parsed.file_rules == frozenset({"RULE_F", "RULE_G"})
    assert parsed.suppresses("RULE_A", 2)
    assert parsed.suppresses("RULE_B", 2)
    assert not parsed.suppresses("RULE_A", 3)
    assert parsed.suppresses("RULE_C", 3)
    assert not parsed.suppresses("RULE_D", 4)
    assert not parsed.suppresses("RULE_LATE", 12)
    assert parsed.suppresses("RULE_G", 99)
    assert parsed.suppresses("RULE_C", 1, 3)

    docker = parse_inline_suppressions(
        "FROM x\n# rlvr-qa: ignore[RULE_A]\n\nCOPY . /app\nCOPY b /b\n", syntax="dockerfile"
    )
    assert docker.suppresses("RULE_A", 4)
    assert not docker.suppresses("RULE_A", 5)


def test_inline_and_argument_suppression_across_layers(tmp_path: Path) -> None:
    files: dict[str, str | bytes] = {
        "task.toml": '[verifier.env]\nJUDGE_KEY = "x"\n',
        "Dockerfile": (
            "FROM x\nWORKDIR /app\nARG JUDGE_KEY\n"
            "# rlvr-qa: ignore[ENV_SECRET_EXPOSED_TO_AGENT] rotated per run\n"
            "ENV JUDGE_KEY=$JUDGE_KEY\n"
            "# rlvr-qa: ignore[DOCKERFILE_ORACLE_OR_TEST_LEAK] public tests\n"
            "COPY . /app\n"
        ),
        "tests/test.sh": (
            "rm -f /logs/verifier/reward.txt\n"
            "python -m pytest /tests/test_outputs.py | tee log  "
            "# rlvr-qa: ignore[EXIT_STATUS_MASKED, AGENT_WORKDIR_IMPORT_HIJACK]\n"
            "pytest tests | tee log\n"
        ),
        "tests/test_outputs.py": (
            "from solution import solve  # rlvr-qa: ignore[IN_PROCESS_SOLVER_IMPORT]\n"
            "import solver\n"
        ),
    }
    report = audit_task_bundle(make_task(tmp_path / "t", files))
    assert [(f.kind, f.file, f.line) for f in report.findings] == [
        ("AGENT_WORKDIR_IMPORT_HIJACK", "tests/test.sh", 3),
        ("EXIT_STATUS_MASKED", "tests/test.sh", 3),
        ("IN_PROCESS_SOLVER_IMPORT", "tests/test_outputs.py", 2),
    ]

    files["tests/test.sh"] = "# rlvr-qa: file-ignore[EXIT_STATUS_MASKED]\n" + str(
        files["tests/test.sh"]
    )
    report = audit_task_bundle(
        make_task(tmp_path / "t2", files),
        ignore_rules=["agent_workdir_import_hijack", "IN_PROCESS_SOLVER_IMPORT"],
    )
    assert report.findings == ()
    assert report.passed


# -- CLI -------------------------------------------------------------------------------------


def test_cli_task_exit_codes_and_human_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean = make_task(tmp_path / "clean", clean_files())
    assert main(["task", str(clean)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Task Bundle QA [PASS]: scanned 1 task(s), failed=0, errors=0, warnings=0" in out
    assert "clean [PASS]: mode=shared, files=4, findings=0" in out

    warn = make_task(
        tmp_path / "warn",
        {
            "task.toml": "",
            "environment/Dockerfile": LOGS_DOCKERFILE,
            "tests/test.sh": CANONICAL_TEST_SH,
        },
    )
    assert main(["task", str(warn)]) == EXIT_OK
    assert "[WARNING] REWARD_CHANNEL_UNSAFE (tests/test.sh:12)" in capsys.readouterr().out
    assert main(["task", str(warn), "--strict-warnings"]) == EXIT_QA_FAILED
    assert "warn [FAIL]" in capsys.readouterr().out
    assert (
        main(["task", str(warn), "--strict-warnings", "--ignore", "REWARD_CHANNEL_UNSAFE"])
        == EXIT_OK
    )
    capsys.readouterr()

    assert main(["task", str(tmp_path / "missing")]) == EXIT_INPUT_ERROR
    assert "does not exist" in capsys.readouterr().err
    (tmp_path / "empty").mkdir()
    assert main(["task", str(tmp_path / "empty")]) == EXIT_INPUT_ERROR
    assert "no task directories found" in capsys.readouterr().err
    assert main(["task", str(clean), "--ignore", "NOT_A_RULE"]) == EXIT_INPUT_ERROR
    assert "unknown rule ID" in capsys.readouterr().err
    assert main(["task", str(clean), "--outer-timeout", "-5"]) == EXIT_INPUT_ERROR
    capsys.readouterr()
    assert main(["task"]) == EXIT_INPUT_ERROR
    capsys.readouterr()


def test_cli_task_json_envelope_for_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "dataset"
    make_task(root / "clean", clean_files())
    make_task(
        root / "group" / "leaky",
        {
            "task.toml": "[verifier]\ntimeout_sec = 60\n",
            "environment/Dockerfile": SHARED_DOCKERFILE,
            "tests/test.sh": "timeout 90 python -m pytest /tests/test_outputs.py\n",
            "tests/test_outputs.py": "def test_x(:\n",
        },
    )
    assert main(["task", str(root), "--dataset", "--json", "-m", "solution"]) == EXIT_QA_FAILED
    payload = json.loads(capsys.readouterr().out)
    assert list(payload) == [
        "schema_version",
        "tool_version",
        "command",
        "target",
        "passed",
        "gate_passed",
        "summary",
        "tasks",
    ]
    assert payload["schema_version"] == "1.0"
    assert payload["tool_version"] == "0.2.1"
    assert payload["command"] == "task"
    assert payload["target"] == root.as_posix()
    assert payload["passed"] is False
    assert payload["gate_passed"] is False
    assert payload["summary"] == {
        "tasks_scanned": 2,
        "tasks_failed": 1,
        "errors": 3,
        "warnings": 0,
        "infos": 0,
    }
    clean, leaky = payload["tasks"]
    assert (clean["task"], clean["passed"], clean["gate_passed"]) == ("clean", True, True)
    assert leaky["task"] == "group/leaky"
    assert leaky["verifier_mode"] == "shared"
    assert leaky["agent_writable_roots"] == ["/app", "/workspace"]
    assert leaky["verifier_initial_workdir"] == "/app"
    assert leaky["coverage"]["python_grader"] == "partial"
    assert [(f["kind"], f["file"], f["line"]) for f in leaky["findings"]] == [
        ("AGENT_WORKDIR_IMPORT_HIJACK", "tests/test.sh", 1),
        ("TIMEOUT_BUDGET_MISMATCH", "tests/test.sh", 1),
        ("UNPARSEABLE_VERIFIER_ARTIFACT", "tests/test_outputs.py", 1),
    ]
    assert set(leaky["findings"][0]) == {"kind", "severity", "file", "line", "message", "details"}


def test_cli_ignore_flag_on_rubric_and_grader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rubric = tmp_path / "rubric.json"
    rubric.write_text(
        json.dumps(
            {
                "criteria": [{"id": "c1", "weight": 5}],
                "golden": {"c1": True},
                "slip_verdicts": {"blind": {"c1": True}},
            }
        ),
        encoding="utf-8",
    )
    assert main(["rubric", str(rubric)]) == EXIT_QA_FAILED
    capsys.readouterr()
    args = ["rubric", str(rubric), "--ignore", "BLIND_SPOT", "--ignore", "dead_criterion", "--json"]
    assert main(args) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["findings"] == []

    grader = tmp_path / "test_g.py"
    grader.write_text("from solution import solve\n", encoding="utf-8")
    assert main(["grader", str(grader)]) == EXIT_QA_FAILED
    capsys.readouterr()
    assert main(["grader", str(grader), "--ignore", "IN_PROCESS_SOLVER_IMPORT"]) == EXIT_OK
    assert "findings=0" in capsys.readouterr().out
    assert main(["grader", str(grader), "--ignore", "NOPE"]) == EXIT_INPUT_ERROR
    capsys.readouterr()

    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"criteria": [], "criteria": []}', encoding="utf-8")
    assert main(["rubric", str(duplicate)]) == EXIT_INPUT_ERROR
    assert "duplicate" in capsys.readouterr().err.lower()
    not_finite = tmp_path / "nan.json"
    not_finite.write_text('{"criteria": [{"id": "c", "weight": NaN}]}', encoding="utf-8")
    assert main(["rubric", str(not_finite)]) == EXIT_INPUT_ERROR
    capsys.readouterr()


# -- regression cases from adversarial review ------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        "echo \u00b2>f\n",
        "echo " + "9" * 5000 + ">f\n",
        "timeout " + "9" * 5000 + " pytest /tests/t.py\n",
        "A=xxxxxxxx\n" + "A=$A$A\n" * 40 + "echo $A\n",
        "".join(f"[ -d /l{i} ] && export PYTHONPATH=$PYTHONPATH:/l{i}\n" for i in range(60)),
        "(" * 5000 + "\n",
        "((" * 2000 + "\n",
        "$(" * 3000 + "\n",
        "if then fi done esac } ) ;; \n",
        "cat <<EOF\nnever closed\n",
        "echo 'unterminated\n",
        "f() { f; }\nf\n",
        "case x in\n",
        "for ((;;)); do :; done\n[[ a < b ]] && (( x > 1 ))\n",
        "\x00\x01\n",
        "",
    ],
)
def test_shell_layer_never_raises(tmp_path: Path, script: str) -> None:
    report = shell_task(tmp_path, script)
    assert of_kind(report, "UNPARSEABLE_VERIFIER_ARTIFACT") == []
    assert report.coverage["shell"] in {"complete", "partial"}


@pytest.mark.parametrize(
    "toml",
    [
        "[verifier]\ntimeout_sec = inf\n",
        "[verifier]\ntimeout_sec = nan\n",
        "[verifier]\ntimeout_sec = 1" + "0" * 400 + "\n",
        "[verifier]\ntimeout_sec = -5\n",
        "a = " + "1" * 5001 + "\n",
        "a = " + "[" * 20000 + "\n",
        's = """\n[' + " " * 3000 + '\n"""\n[environment.env]\nMODE = "fast"\n',
        "artifacts = [1, {}, { source = 3 }, '']\nverifier = 3\nenvironment = []\n",
    ],
)
def test_manifest_layer_never_raises(tmp_path: Path, toml: str) -> None:
    report = shell_task(tmp_path, "timeout 60 pytest /tests/t.py\n", toml=toml)
    assert report.context.verifier_timeout_sec is None
    assert set(kinds(report)) <= {"UNPARSEABLE_VERIFIER_ARTIFACT"}


@pytest.mark.parametrize(
    "dockerfile",
    [
        "FROM x\nCOPY --from=\u00b2 /a /b\n",
        "FROM x\nCOPY --from=" + "9" * 5000 + " /a /b\n",
        "FROM x\nRUN " + "[" * 50000 + "\n",
        "FROM x\nCOPY " + "[" * 50000 + "\n",
        "FROM x\nENV A=xxxxxxxx\n" + "ENV A=$A$A\n" * 40,
        "FROM x\nRUN " + "git reset " * 20000 + "\n",
        "FROM x\nENV A=" + "${a:-" * 20000 + "\n",
        "FROM\nCOPY onlyone\nWORKDIR\nENV\nARG\nRUN\n",
        "# only a comment \\\n",
        "COPY a /b\nRUN rm -rf /\n",
        "FROM x\nRUN cat <<EOF\nnever closed\n",
        "",
    ],
)
def test_dockerfile_layer_never_raises(tmp_path: Path, dockerfile: str) -> None:
    files: dict[str, str | bytes] = {
        "task.toml": "",
        "Dockerfile": dockerfile,
        "app/x": "y",
        "tests/test.sh": SAFE_TEST_SH,
    }
    report = audit_task_bundle(make_task(tmp_path / "t", files))
    assert report.findings == ()


def test_slow_patterns_stay_bounded(tmp_path: Path) -> None:
    files: dict[str, str | bytes] = {
        "task.toml": "",
        "Dockerfile": "FROM x\nCOPY . /app\n",
        ".dockerignore": "*a" * 8 + "b\n",
        "a" * 60: "x",
        "tests/deep.py": "x = " + "-" * 20000 + "1\n",
    }
    report = audit_task_bundle(make_task(tmp_path / "t", files))
    assert {f.kind for f in report.findings} <= {
        "UNPARSEABLE_VERIFIER_ARTIFACT",
        "DOCKERFILE_ORACLE_OR_TEST_LEAK",
    }


def test_odd_filesystem_shapes(tmp_path: Path) -> None:
    task = make_task(tmp_path / "t", {"tests": "a file, not a directory", "environment": "file"})
    (task / "task.toml").mkdir()
    report = audit_task_bundle(task)
    assert [(f.kind, f.severity, f.file, f.details["error"]) for f in report.findings] == [
        ("UNPARSEABLE_VERIFIER_ARTIFACT", "ERROR", "task.toml", "NotARegularFile"),
        ("UNPARSEABLE_VERIFIER_ARTIFACT", "ERROR", "tests", "NoVerifierScripts"),
    ]
    assert report.coverage["manifest"] == "partial"
    assert not report.passed
    assert discover_task_dirs(task) == (task,)
    assert main(["task", str(task)]) == EXIT_QA_FAILED
    assert main(["task", str(tmp_path), "--dataset"]) == EXIT_QA_FAILED

    # A directory named test.sh is not a verifier script, even with Python files inside it.
    other = audit_task_bundle(
        make_task(tmp_path / "o", {"task.toml": "", "tests/test.sh/inner.py": "x = 1\n"})
    )
    assert [(f.file, f.details["error"]) for f in other.findings] == [
        ("tests/test.sh", "NotARegularFile")
    ]
    assert other.coverage["shell"] == "partial"
    assert not other.passed

    bare = make_task(tmp_path / "b", {"task.toml": ""})
    (bare / "tests" / "test.sh").mkdir(parents=True)
    assert [(f.file, f.details["error"]) for f in audit_task_bundle(bare).findings] == [
        ("tests/test.sh", "NotARegularFile"),
        ("tests", "NoVerifierScripts"),
    ]


def test_unexpected_failure_in_one_task_does_not_stop_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rlvr_qa_harness.task_bundle as task_bundle

    root = tmp_path / "dataset"
    make_task(root / "a", clean_files())
    make_task(root / "b", clean_files())
    real_load = task_bundle._load_bundle

    def flaky_load(task_dir: Path) -> object:
        if task_dir.name == "a":
            raise OverflowError("simulated")
        return real_load(task_dir)

    monkeypatch.setattr(task_bundle, "_load_bundle", flaky_load)
    report = audit_task_dataset(root)
    first, second = report.tasks
    assert [(f.kind, f.file, f.details) for f in first.findings] == [
        ("UNPARSEABLE_VERIFIER_ARTIFACT", ".", {"error": "OverflowError"})
    ]
    assert second.findings == ()
    quiet = audit_task_dataset(root, ignore_rules=["UNPARSEABLE_VERIFIER_ARTIFACT"])
    assert quiet.passed
    with pytest.raises(ValueError, match="positive"):
        audit_task_dataset(root, outer_timeout_s=float("inf"))


@pytest.mark.parametrize(
    "script",
    [
        "mkdir -p /logs/verifier && cd /tests\npython -m pytest test_outputs.py\n",
        "cd /app && make && cd /tests\npython -m pytest t.py\n",
        "pushd /app && make && popd\ncd /tests\npython -m pytest t.py\n",
        "run_tests() { python -m pytest /tests/test_outputs.py; }\ncd /tests\nrun_tests\n",
        "setup() { cd /tests; }\nsetup\npython -m pytest t.py\n",
        "unused() { cd /app; python -m pytest; }\ncd /tests\npython -m pytest\n",
        "python3 --version\npython -V\npytest --version\npython -m pytest --version\n",
        "cd /tests\nif [ ! -f /app/x ]; then cd /app; ls; exit 1; fi\npython -m pytest\n",
        "cd /tests\n[ -f /app/x ] || { cd /app; exit 1; }\npython -m pytest\n",
        "case $1 in a) cd /tests ;; *) cd /tests ;; esac\npython -m pytest\n",
        "cd /tests\nf=/app/a.py\nfor f in /tests/t1.py; do pytest $f; done\n",
    ],
)
def test_shell_state_does_not_invent_agent_working_directories(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "AGENT_WORKDIR_IMPORT_HIJACK") == []


@pytest.mark.parametrize(
    "script",
    [
        "cd /tests\nrun() { python -m pytest /tests; }\ncd /app\nrun\n",
        "case $1 in a) cd /tests ;; esac\npython -m pytest /tests\n",
        "cd /tests\nbash -euo pipefail -c 'cd /app && python -m pytest /tests'\n",
        "cd /tests\nbash <<'EOF'\ncd /app\npython -m pytest /tests\nEOF\n",
        "cd /tests\ncommand cd /app\npython -m pytest /tests\n",
        "cd /tests\n((cd /app; python -m pytest /tests); true)\n",
        "cd /tests\n[ -d /app/src ] && cd /app/src\npython -m pytest /tests\n",
    ],
)
def test_shell_state_follows_equivalent_spellings(tmp_path: Path, script: str) -> None:
    assert len(of_kind(shell_task(tmp_path, script), "AGENT_WORKDIR_IMPORT_HIJACK")) == 1


@pytest.mark.parametrize(
    "script",
    [
        # The log, not the exit status, decides the reward.
        "cd /tests\npytest t.py | tee /tmp/log\nif grep -q failed /tmp/log; then "
        "echo 0 > /logs/verifier/reward.txt; else echo 1 > /logs/verifier/reward.txt; fi\n",
        "cd /tests\npytest t.py | tee /tmp/log\n"
        "python /tests/parse_log.py /tmp/log > /logs/verifier/reward.txt\n",
        'cd /tests\nOUT=$(pytest t.py 2>&1 | tail -1)\n[ -n "$OUT" ] && echo ok\n',
        "cd /tests\npython /tests/compute_reward.py | tee /logs/verifier/reward.txt\n",
        # fail() exits, so the final write of 1 is not unconditional.
        "fail() { echo 0 > /logs/verifier/reward.txt; exit 1; }\ncd /tests\npytest t.py\n"
        "if [ $? -ne 0 ]; then fail; fi\necho 1 > /logs/verifier/reward.txt\n",
        "cd /tests\nbash -c 'apt-get install -y jq' | tee log\nnode -e 'console.log(1)' | tee l\n",
        "pytest --version | head -1\n",
        "cp /app/reward_model.json /logs/verifier/\n",
    ],
)
def test_exit_status_masked_abstains_when_output_is_graded(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "EXIT_STATUS_MASKED") == []


@pytest.mark.parametrize(
    ("script", "variant"),
    [
        (
            "cd /tests\npytest t.py | tee log\nrc=$?\n"
            'if [ "$rc" -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; '
            "else echo 0 > /logs/verifier/reward.txt; fi\n",
            "pipeline",
        ),
        (
            "set -o pipefail\ncd /tests\npytest t.py | tee log || true\n"
            "echo 1 > /logs/verifier/reward.txt\n",
            "unconditional_reward",
        ),
        (
            "set -o pipefail\ncd /tests\npytest t.py | tee log\n"
            "echo 1 > /logs/verifier/reward.txt\n",
            "unconditional_reward",
        ),
        (
            "cd /tests\npytest t.py || true\necho '{\"reward\": 1}' > /logs/verifier/reward.json\n",
            "unconditional_reward",
        ),
        (
            "cd /tests\npytest t.py || /bin/true\nprintf '%s\\n' 1 > /logs/verifier/reward.txt\n",
            "unconditional_reward",
        ),
        (
            "pass() { echo 1 > /logs/verifier/reward.txt; }\ncd /tests\n"
            "pytest t.py || true\npass\n",
            "unconditional_reward",
        ),
        ("cat /app/r | tee /logs/verifier/reward.txt\n", "agent_reward_copy"),
    ],
)
def test_exit_status_masked_equivalent_spellings(tmp_path: Path, script: str, variant: str) -> None:
    found = [f for f in shell_task(tmp_path, script).findings if f.kind == "EXIT_STATUS_MASKED"]
    assert [f.details["variant"] for f in found] == [variant]


def test_verifier_executes_agent_code_name_matching(tmp_path: Path) -> None:
    quiet = shell_task(tmp_path / "a", "./spellcheck\n/app/bin/latest\n./gradlew build\n")
    assert of_kind(quiet, "VERIFIER_EXECUTES_AGENT_CODE") == []
    bootstrap = shell_task(
        tmp_path / "b",
        "source /root/.local/bin/env\ncd /tests\npytest t.py\n",
        dockerfile="FROM x\nWORKDIR /root\n",
    )
    assert of_kind(bootstrap, "VERIFIER_EXECUTES_AGENT_CODE") == []
    agent_tests = shell_task(tmp_path / "c", "cd /tests\nbash /app/run_tests.sh\n")
    assert of_kind(agent_tests, "VERIFIER_EXECUTES_AGENT_CODE") == [("tests/test.sh", 2, "ERROR")]


@pytest.mark.parametrize(
    "script",
    [
        "set -e\necho '{\"reward\": 0}' > /logs/verifier/reward.json\ncd /tests\npytest t.py\n"
        "echo '{\"reward\": 1}' > /logs/verifier/reward.json\n",
        "set -e\nprintf '%s\\n' 0 > /logs/verifier/reward.txt\ncd /tests\npytest t.py\n"
        "echo 1 > /logs/verifier/reward.txt\n",
        'set -e\ncat > /logs/verifier/reward.json <<EOF\n{"reward": 0.0}\nEOF\ncd /tests\n'
        "pytest t.py\necho 1 > /logs/verifier/reward.txt\n",
        "if [ -f /logs/verifier/reward.txt ]; then rm /logs/verifier/reward.txt; fi\n"
        "cd /tests\npytest t.py\necho $? > /logs/verifier/reward.txt\n",
        "init() { rm -f /logs/verifier/reward.txt; }\ninit\ncd /tests\npytest t.py\n"
        "echo $? > /logs/verifier/reward.txt\n",
    ],
)
def test_reward_channel_recognizes_default_and_clearing_forms(tmp_path: Path, script: str) -> None:
    assert of_kind(shell_task(tmp_path, script), "REWARD_CHANNEL_UNSAFE") == []


def test_env_secret_skips_routine_settings_and_placeholders(tmp_path: Path) -> None:
    task = make_task(
        tmp_path / "t",
        {
            "task.toml": (
                '[verifier.env]\nPYTHONUNBUFFERED = "1"\nLANG = "C.UTF-8"\n'
                'TOKENIZERS_PARALLELISM = "false"\nDEBUG_LEVEL = "2"\n'
            ),
            "environment/Dockerfile": (
                "FROM x\n"
                "ENV PYTHONUNBUFFERED=1 LANG=C.UTF-8 TOKENIZERS_PARALLELISM=false DEBUG_LEVEL=2\n"
                'ENV MAX_TOKENS=4096 PROJECT="my-task-proj-1" MONKEY=banana-split\n'
                'ENV A_KEY=your-api-key-here B_KEY="<your-key>" C_KEY=EMPTY D_KEY=xxx\n'
                "ENV E_KEY=not-needed F_KEY=sk-xxxx\n"
            ),
            "tests/test_outputs.py": (
                "import os\n"
                "NAMES = [os.environ[n] for n in ()]\n"
                "A = os.environ['MAX_TOKENS'], os.environ['TOKENIZERS_PARALLELISM']\n"
                "B = os.environ['A_KEY'], os.environ['MONKEY'], os.environ['PROJECT']\n"
            ),
        },
    )
    assert secret_findings(audit_task_bundle(task)) == []


def test_findings_never_repeat_credential_values(tmp_path: Path) -> None:
    secret = "hunter2-" + "s3cr3t" * 3
    script = (
        f'python -m pytest /tests --api-key "$JUDGE_KEY"\n'
        f"K={secret}\npython -m pytest /tests --api-key $K\n"
        f"python -m pytest /tests --api-key={secret} --token {secret}\n"
        f"pip install --index-url https://user:{secret}@host.invalid/simple /app\n"
        f"python -c \"k='{secret}'\"\n"
        f"env T={secret} pip install /app\n"
        f"OPENAI_API_KEY={secret} python -m pytest\n"
        f"source /app/{LIVE_TOKEN}/activate\n"
    )
    report = shell_task(
        tmp_path,
        script,
        toml=f'[verifier.env]\nJUDGE_KEY = "{secret}"\n',
        dockerfile=SHARED_DOCKERFILE + f"ENV JUDGE_KEY={secret}\n",
    )
    assert len(report.findings) >= 8
    serialized = json.dumps(report.to_dict())
    assert secret not in serialized
    assert LIVE_TOKEN not in serialized
    assert "--api-key ***" in serialized


@pytest.mark.parametrize(
    ("dockerfile", "expected"),
    [
        # A quoted shift operator is not a heredoc and must not swallow later instructions.
        ('FROM x\nRUN python3 -c "print(1 << n)"\nCOPY tests /t\n', [(3, "ERROR", "final_image")]),
        ("FROM x\nRUN echo $((1<<4))\nCOPY tests /t\n", [(3, "ERROR", "final_image")]),
        # A glob stops at a path separator.
        (
            "FROM x\nCOPY . /app\nRUN rm -f /app/*.py /app/*.sh\n",
            [(2, "ERROR", "final_image")],
        ),
        (
            "FROM x\nCOPY . /app\nRUN rm -rf /app/*/ /app/*.sh\n",
            [(2, "WARNING", "layer_history")],
        ),
        (
            "FROM x\nCOPY . /app\nRUN cd /app && rm -rf tests solution solve.sh\n",
            [(2, "WARNING", "layer_history")],
        ),
        (
            "FROM x\nENV H=/app\nCOPY . /app\nRUN rm -rf $H/tests ${H}/solution $H/solve.sh\n",
            [(3, "WARNING", "layer_history")],
        ),
        (
            "FROM x\nCOPY . /app\n"
            "RUN if true; then rm -rf /app/tests /app/solution /app/solve.sh; fi\n",
            [(2, "WARNING", "layer_history")],
        ),
        (
            "FROM x\nCOPY . /app\nRUN rm -rf $UNSET/tests /app/solution /app/solve.sh\n",
            [(2, "ERROR", "final_image")],
        ),
    ],
)
def test_dockerfile_leak_parsing_regressions(
    tmp_path: Path, dockerfile: str, expected: list[tuple[int, str, str]]
) -> None:
    task = make_task(tmp_path / "t", {**ROOT_FILES, "Dockerfile": dockerfile})
    assert leak_findings(task) == expected


def test_dockerfile_git_and_manifest_regressions(tmp_path: Path) -> None:
    base: dict[str, str | bytes] = {
        "task.toml": "",
        "Dockerfile": "FROM x\nCOPY . /app\n",
        "app/main.py": "print('app')\n",
        ".git/HEAD": "ref: refs/heads/main\n",
        "repos/a/.git/HEAD": "ref: refs/heads/main\n",
    }
    for index, pattern in enumerate((".git/*\nrepos", "**/.git/**", "**/.git")):
        task = make_task(tmp_path / f"ignored{index}", {**base, ".dockerignore": pattern + "\n"})
        assert leak_findings(task) == [], pattern
    nested = make_task(
        tmp_path / "nested",
        {**base, "Dockerfile": "FROM x\nCOPY repos /app\nRUN rm -rf /app/a/.git\n"},
    )
    assert leak_findings(nested) == []
    kept = make_task(
        tmp_path / "kept", {**base, "Dockerfile": "FROM x\nCOPY repos /app\nRUN rm -rf /app/.git\n"}
    )
    assert leak_findings(kept) == [(2, "WARNING", "git_history")]

    shared_manifest = (
        "pytest==8.4.1\nnumpy==2.1.0\npandas==2.2.3\nscipy==1.14.1\nrequests==2.32.3\n"
    )
    manifests = make_task(
        tmp_path / "manifests",
        {
            "task.toml": "",
            "environment/Dockerfile": "FROM x\nCOPY . /app\n",
            "environment/requirements.txt": shared_manifest,
            "solution/requirements.txt": shared_manifest,
        },
    )
    assert leak_findings(manifests) == []


def test_dockerfile_starter_mirrors_ignored_unless_deleted_in_layer(tmp_path: Path) -> None:
    unchanged_starter = "class Schema:\n    version: int = 1\n" + FILLER
    edited_starter = "def compute(x: int) -> int:\n    return x\n" + FILLER
    solved_impl = "def compute(x: int) -> int:\n    return x * 2 + 1\n" + FILLER
    setup_gen = "def build_challenge() -> bytes:\n    return b'secret-seed'\n" + FILLER

    clean_separate = make_task(
        tmp_path / "clean_separate",
        {
            "task.toml": '[verifier]\nenvironment_mode = "separate"\n',
            "environment/Dockerfile": "FROM x\nWORKDIR /app\nCOPY pkg/ /app/pkg/\n",
            "environment/pkg/types.py": unchanged_starter,
            "environment/pkg/core.py": edited_starter,
            "solution/types.py": unchanged_starter,
            "solution/core.py": solved_impl,
            "tests/Dockerfile": "FROM x\nCOPY . /tests\n",
            "tests/baseline/types.py": unchanged_starter,
            "tests/test_core.py": "def test_ok():\n    assert 1 + 1 == 2\n" + FILLER,
        },
    )
    assert leak_findings(clean_separate) == []

    layer_deleted_mirror = make_task(
        tmp_path / "layer_deleted_mirror",
        {
            "task.toml": '[verifier]\nenvironment_mode = "separate"\n',
            "environment/Dockerfile": (
                "FROM x\nWORKDIR /app\nCOPY setup_challenge.py /app/\n"
                "RUN python /app/setup_challenge.py && rm /app/setup_challenge.py\n"
            ),
            "environment/setup_challenge.py": setup_gen,
            "tests/Dockerfile": "FROM x\nCOPY . /tests\n",
            "tests/setup_challenge.py": setup_gen,
            "tests/test_out.py": "def test_ok():\n    assert 1 + 1 == 2\n" + FILLER,
        },
    )
    assert leak_findings(layer_deleted_mirror) == [(3, "WARNING", "layer_history")]
