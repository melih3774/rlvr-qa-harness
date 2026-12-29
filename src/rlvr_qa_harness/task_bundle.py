"""Cross-layer static audit of a task bundle: manifest, Dockerfiles, ``test.sh`` and verifier.

A task bundle is a directory with a ``task.toml`` manifest, an agent image ``Dockerfile``
(``environment/Dockerfile`` or a root ``Dockerfile``) and a ``tests/`` directory holding
``test.sh`` plus Python verifier files. The audit reads those files and reports where the
verifier trusts something the agent can write: import paths, executables, the reward file,
copied oracle files, timeouts and credentials.

Nothing is built, imported or executed. A file that cannot be parsed becomes an
``UNPARSEABLE_VERIFIER_ARTIFACT`` finding and the audit continues with the remaining files.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import itertools
import math
import os
import posixpath
import re
import shlex
import tomllib
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from ._dockerfile import CopyOp, DockerfileModel, RunOp, expand_vars, parse_dockerfile
from ._shell import (
    UNKNOWN,
    UNKNOWN_CWD,
    ShellAnalysis,
    ShellCommand,
    WrapperInfo,
    analyze_shell,
    is_known,
    resolve_paths,
    strip_wrappers,
)
from ._suppress import InlineSuppressions, normalize_rule_ids, parse_inline_suppressions
from .rubric import FindingSeverity
from .sandbox_probe import DEFAULT_CANDIDATE_MODULES, HarnessVulnKind, audit_grader_source

__all__ = [
    "CoverageLevel",
    "TaskAuditReport",
    "TaskContext",
    "TaskDatasetReport",
    "TaskFinding",
    "TaskFindingKind",
    "TaskIssueKind",
    "VerifierMode",
    "audit_task_bundle",
    "audit_task_dataset",
    "build_task_context",
    "discover_task_dirs",
]

CoverageLevel = Literal["complete", "partial", "not_applicable"]
VerifierMode = Literal["shared", "separate"]
TaskIssueKind = Literal[
    "UNPARSEABLE_VERIFIER_ARTIFACT",
    "AGENT_WORKDIR_IMPORT_HIJACK",
    "VERIFIER_EXECUTES_AGENT_CODE",
    "DOCKERFILE_ORACLE_OR_TEST_LEAK",
    "EXIT_STATUS_MASKED",
    "REWARD_CHANNEL_UNSAFE",
    "TIMEOUT_BUDGET_MISMATCH",
    "ENV_SECRET_EXPOSED_TO_AGENT",
]
TaskFindingKind = TaskIssueKind | HarnessVulnKind

_TESTS_DIR = "/tests"
_SKIP_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__", "node_modules"})
_MAX_CONTEXT_FILES = 20_000
_MIN_IDENTICAL_BYTES = 64
_MAX_LISTED_FILES = 10

_PYTHON_NAME_RE = re.compile(r"(?:python|pypy)[0-9.]*")
_PIP_NAME_RE = re.compile(r"pip[0-9.]*")
_PYTEST_NAMES: frozenset[str] = frozenset({"pytest", "py.test"})
_TEST_MODULES: frozenset[str] = frozenset({"pytest", "py.test", "unittest", "nose", "nose2"})
_SCRIPT_INTERPRETERS: frozenset[str] = frozenset(
    {"bash", "sh", "dash", "zsh", "node", "ruby", "perl", "php", "Rscript", "deno", "bun"}
)
_TESTISH_TOKENS: frozenset[str] = frozenset(
    {
        "testing",
        "runtests",
        "checker",
        "verify",
        "verifier",
        "grade",
        "grader",
        "grading",
        "eval",
        "evaluate",
        "evaluator",
        "score",
        "scorer",
        "scoring",
        "judge",
        "validate",
        "validator",
        "reward",
    }
)
_TESTISH_TOKEN_RE = re.compile(r"(?:test|check)s?\d*")
_SETUP_TOKENS: frozenset[str] = frozenset(
    {"setup", "install", "prepare", "bootstrap", "init", "build", "deps", "requirements", "env"}
)
_INFO_FLAGS: frozenset[str] = frozenset({"--version", "-V", "-VV", "--help", "-h", "-?"})
_INLINE_CODE_FLAG_RE = re.compile(r"-[A-Za-z]*[ce]|--eval|--print|-p")
_TOOLCHAIN_NAME_RE = re.compile(
    r"(?:python|pypy|pip)[0-9.]*|pytest|py\.test|uvx?|tox|nox|poetry|pdm|hatch|node|npm|npx|"
    r"yarn|pnpm|bash|sh|ruby|perl|java|go|cargo|make|jest|mocha|vitest|bats|activate"
)
_VENV_SEGMENTS: frozenset[str] = frozenset(
    {".venv", "venv", ".tox", ".nox", "node_modules", "site-packages"}
)
_BENIGN_COMMANDS: frozenset[str] = frozenset(
    {
        "echo",
        "printf",
        ":",
        "true",
        "false",
        "set",
        "export",
        "unset",
        "cd",
        "pushd",
        "popd",
        "trap",
        "local",
        "declare",
        "typeset",
        "readonly",
        "mkdir",
        "chmod",
        "chown",
        "touch",
        "umask",
        "shopt",
        "[",
        "[[",
        "test",
        "alias",
        "hash",
        "type",
        "which",
        "command",
        "exit",
        "return",
        "rm",
        "date",
        "pwd",
        "read",
        "shift",
        "sleep",
        "break",
        "continue",
    }
)
_OUTPUT_REDIRS: frozenset[str] = frozenset({">", ">>", ">|", "&>", "&>>"})
_COPY_COMMANDS: frozenset[str] = frozenset({"cp", "mv", "ln", "install", "rsync"})

_UV_VALUE_OPTS: frozenset[str] = frozenset(
    {
        "--with",
        "-w",
        "--with-requirements",
        "--with-editable",
        "--python",
        "-p",
        "--directory",
        "--project",
        "--extra",
        "--group",
        "--only-group",
        "--no-group",
        "--index",
        "--default-index",
        "--index-url",
        "-i",
        "--extra-index-url",
        "--find-links",
        "-f",
        "--env-file",
        "--from",
        "--cache-dir",
        "--config-file",
        "--package",
        "--color",
        "--python-preference",
        "--resolution",
        "--prerelease",
        "--exclude-newer",
        "--link-mode",
        "--index-strategy",
        "--constraints",
        "-c",
        "--overrides",
    }
)
_PYTEST_VALUE_OPTS: frozenset[str] = frozenset(
    {
        "-k",
        "-m",
        "-p",
        "-c",
        "-o",
        "-n",
        "-W",
        "-r",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--junitxml",
        "--junit-xml",
        "--junit-prefix",
        "--ctrf",
        "--json-report-file",
        "--html",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--cov-fail-under",
        "--tb",
        "--maxfail",
        "--durations",
        "--durations-min",
        "--timeout",
        "--timeout-method",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--import-mode",
        "--log-file",
        "--log-level",
        "--log-cli-level",
        "--log-format",
        "--color",
        "--capture",
        "--show-capture",
        "--override-ini",
        "--dist",
        "--numprocesses",
        "--maxprocesses",
        "--report-log",
        "--reruns",
        "--reruns-delay",
        "--code-highlight",
        "--doctest-glob",
        "--verbosity",
        "--assert",
        "--seed",
        "--random-order-seed",
    }
)
_PYTEST_FLAGS: frozenset[str] = frozenset(
    {
        "--collect-only",
        "--co",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
        "--nf",
        "--new-first",
        "--sw",
        "--stepwise",
        "--cache-clear",
        "--fixtures",
        "--markers",
        "--setup-show",
        "--setup-only",
        "--setup-plan",
        "--strict-markers",
        "--strict-config",
        "--strict",
        "--pdb",
        "--trace",
        "--no-header",
        "--no-summary",
        "--disable-warnings",
        "--exitfirst",
        "--verbose",
        "--quiet",
        "--showlocals",
        "--full-trace",
        "--runxfail",
        "--pyargs",
        "--no-cov",
        "--forked",
        "--doctest-modules",
        "--continue-on-collection-errors",
        "--noconftest",
        "--keep-duplicates",
        "--version",
        "--help",
        "--json-report",
        "--self-contained-html",
        "--cov-append",
        "--cov-branch",
        "--no-cov-on-fail",
    }
)
_PIP_VALUE_OPTS: frozenset[str] = frozenset(
    {
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "-t",
        "--target",
        "--prefix",
        "--root",
        "--python",
        "--python-version",
        "--python-platform",
        "--platform",
        "--implementation",
        "--abi",
        "--no-binary",
        "--only-binary",
        "--trusted-host",
        "--cache-dir",
        "--src",
        "--upgrade-strategy",
        "--progress-bar",
        "--config-settings",
        "-C",
        "--report",
        "--log",
        "--proxy",
        "--retries",
        "--timeout",
        "--cert",
        "--client-cert",
        "--exists-action",
        "--use-feature",
        "--use-deprecated",
        "-c",
        "--constraint",
        "--build-constraint",
        "--index",
        "--default-index",
        "--exclude-newer",
        "--resolution",
        "--prerelease",
    }
)

_KNOWN_CREDENTIAL_NAMES: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "XAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_BEARER_TOKEN_BEDROCK",
        "HF_TOKEN",
    }
)
_SECRET_NAME_SEGMENTS: frozenset[str] = frozenset(
    {
        "KEY",
        "APIKEY",
        "ACCESSKEY",
        "SECRETKEY",
        "SECRET",
        "TOKEN",
        "AUTHTOKEN",
        "ACCESSTOKEN",
        "PASSWORD",
        "PASSWD",
        "CREDENTIAL",
        "CREDENTIALS",
    }
)
_LIVE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:sk-ant-|sk-proj-|ghp_|github_pat_|xox[bp]-)[A-Za-z0-9_\-]{4,}|AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_\-]{35}|hf_[A-Za-z0-9]{20,})"
)
_SECRET_OPTION_RE = re.compile(
    r"--?[A-Za-z0-9-]*(?:key|token|secret|passw|credential|auth)[A-Za-z0-9-]*", re.IGNORECASE
)
_URL_CREDENTIAL_RE = re.compile(r"://[^/@\s]{1,256}@")
_VISIBLE_ASSIGNMENTS: frozenset[str] = frozenset({"PYTHONPATH", "PYTHONSAFEPATH"})
_ROUTINE_ENV_PREFIXES: tuple[str, ...] = (
    "PYTHON",
    "LANG",
    "LC_",
    "TZ",
    "PATH",
    "HOME",
    "TERM",
    "DEBIAN_",
    "PIP_",
    "UV_",
    "NODE_",
    "NPM_",
    "SHELL",
    "USER",
    "DISPLAY",
    "TMPDIR",
    "XDG_",
    "OMP_",
    "MKL_",
    "CUDA_",
    "TOKENIZERS_",
)
_TRIVIAL_VALUE_RE = re.compile(r"\d{1,6}|true|false|yes|no|on|off", re.IGNORECASE)
_MIN_SENSITIVE_CHARS = 6
_MAX_RUN_CHARS = 200_000
_RM_PREFIX_WORDS: frozenset[str] = frozenset({"sudo", "then", "do", "else", "{", "(", "!"})
_ORACLE_SKIP_NAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "package-lock.json",
        "uv.lock",
        "poetry.lock",
        "cargo.toml",
        "cargo.lock",
        "go.mod",
        "go.sum",
        "license",
        "readme.md",
        ".gitignore",
        "dockerfile",
        "makefile",
        "setup.cfg",
    }
)
_TOKEN_SCRUB_RE = re.compile(
    r"(?:sk-ant-|sk-proj-|ghp_|github_pat_|xox[bp]-|hf_|AKIA|AIza)[A-Za-z0-9_\-]{8,}"
)
_PLACEHOLDER_WORDS: frozenset[str] = frozenset(
    {"dummy", "changeme", "test", "fake", "none", "null", "placeholder", "example"}
)
_GENERIC_VALUE_WORDS: frozenset[str] = frozenset(
    {
        "key",
        "api",
        "token",
        "secret",
        "password",
        "value",
        "your",
        "here",
        "my",
        "the",
        "sk",
        "empty",
        "not",
        "needed",
        "set",
        "unset",
        "todo",
        "tbd",
        "insert",
        "replace",
        "me",
    }
)
_PY_ENV_READ_RE = re.compile(
    r"(?:environ(?:\.get)?\s*[\[(]|getenv\s*\()\s*[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']"
)
_SH_ENV_READ_RE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
_ERROR_LINE_RE = re.compile(r"\bline (\d+)")
_CLAUSE_SPLIT_RE = re.compile(r"&&|\|\||;|\n|\|")
_NUMBER_RE = re.compile(r"[+-]?(?:\d{1,18}(?:\.\d{0,18})?|\.\d{1,18})")
_JSON_VALUE_RE = re.compile(r":\s*([+-]?(?:\d{1,18}(?:\.\d{0,18})?|\.\d{1,18}))\s*(?=[,}])")
_SUBPROCESS_SPAWNERS: frozenset[str] = frozenset(
    {"run", "call", "check_call", "check_output", "Popen"}
)

_AUDIT_ERRORS = (
    SyntaxError,
    ValueError,
    OSError,
    RecursionError,
    MemoryError,
    OverflowError,
)

_FILE_RANK: dict[str, int] = {
    "task.toml": 0,
    "Dockerfile": 1,
    "environment/Dockerfile": 1,
    "tests/Dockerfile": 2,
    "tests/test.sh": 3,
}


# --------------------------------------------------------------------------------------------
# Public data model
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Facts resolved from ``task.toml`` and the Dockerfiles of one task bundle."""

    task_dir: Path
    verifier_mode: VerifierMode
    verifier_timeout_sec: float | None
    artifacts: tuple[str, ...]
    agent_env_map: dict[str, str]
    verifier_env_keys: tuple[str, ...]
    agent_dockerfile: Path | None
    agent_build_context: Path | None
    verifier_dockerfile: Path | None
    agent_final_workdir: str | None
    verifier_final_workdir: str | None
    agent_writable_roots: tuple[str, ...]
    verifier_initial_workdir: str

    def to_dict(self) -> dict[str, Any]:
        root = self.task_dir

        def rel(path: Path | None) -> str | None:
            return None if path is None else (path.relative_to(root).as_posix() or ".")

        return {
            "verifier_mode": self.verifier_mode,
            "verifier_timeout_sec": self.verifier_timeout_sec,
            "artifacts": list(self.artifacts),
            "agent_env_keys": sorted(self.agent_env_map),
            "verifier_env_keys": list(self.verifier_env_keys),
            "agent_dockerfile": rel(self.agent_dockerfile),
            "agent_build_context": rel(self.agent_build_context),
            "verifier_dockerfile": rel(self.verifier_dockerfile),
            "agent_final_workdir": self.agent_final_workdir,
            "verifier_final_workdir": self.verifier_final_workdir,
            "agent_writable_roots": list(self.agent_writable_roots),
            "verifier_initial_workdir": self.verifier_initial_workdir,
        }


@dataclass(frozen=True, slots=True)
class TaskFinding:
    """One finding in a task bundle. ``file`` is relative to the task directory."""

    kind: TaskFindingKind
    severity: FindingSeverity
    file: str
    line: int
    message: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class TaskAuditReport:
    """Audit result for one task bundle."""

    task: str
    context: TaskContext
    effective_outer_timeout_s: float | None
    coverage: dict[str, CoverageLevel]
    files_scanned: int
    findings: tuple[TaskFinding, ...]

    @property
    def passed(self) -> bool:
        return not any(f.severity == "ERROR" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "passed": self.passed,
            "verifier_mode": self.context.verifier_mode,
            "agent_writable_roots": list(self.context.agent_writable_roots),
            "verifier_initial_workdir": self.context.verifier_initial_workdir,
            "effective_outer_timeout_s": self.effective_outer_timeout_s,
            "coverage": dict(self.coverage),
            "files_scanned": self.files_scanned,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class TaskDatasetReport:
    """Audit result for one task or a dataset of tasks."""

    target: str
    tasks: tuple[TaskAuditReport, ...]

    @property
    def passed(self) -> bool:
        return all(t.passed for t in self.tasks)

    @property
    def findings(self) -> tuple[TaskFinding, ...]:
        return tuple(f for t in self.tasks for f in t.findings)

    def summary(self) -> dict[str, int]:
        severities = [f.severity for f in self.findings]
        return {
            "tasks_scanned": len(self.tasks),
            "tasks_failed": sum(1 for t in self.tasks if not t.passed),
            "errors": severities.count("ERROR"),
            "warnings": severities.count("WARNING"),
            "infos": severities.count("INFO"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "passed": self.passed,
            "summary": self.summary(),
            "tasks": [t.to_dict() for t in self.tasks],
        }


# --------------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------------


def discover_task_dirs(target: Path | str, *, dataset_mode: bool = False) -> tuple[Path, ...]:
    """Return the task directories under ``target``.

    ``target`` is a single task when it holds ``task.toml``, or a ``tests/`` directory next to
    a ``Dockerfile`` (root or ``environment/``). Otherwise, or when ``dataset_mode`` is set,
    directories holding ``task.toml`` one or two levels below ``target`` are returned, sorted
    by relative path. Symlinked directories are never followed. A ``task.toml`` that is not a
    regular file still marks a task, so the audit can report it.
    """
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"task path does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"task path is not a directory: {root}")
    if not dataset_mode and _is_single_task(root):
        return (root,)

    found: list[tuple[str, Path]] = []
    for child in _child_dirs(root):
        if _has_manifest(child):
            found.append((child.relative_to(root).as_posix(), child))
            continue
        for grandchild in _child_dirs(child):
            if _has_manifest(grandchild):
                found.append((grandchild.relative_to(root).as_posix(), grandchild))
    if not found:
        raise ValueError(f"no task directories found under {root}")
    found.sort(key=lambda item: item[0])
    return tuple(path for _, path in found)


def _has_manifest(d: Path) -> bool:
    manifest = d / "task.toml"
    return manifest.exists() or _is_link(manifest)


def _is_single_task(d: Path) -> bool:
    if _has_manifest(d):
        return True
    return (d / "tests").is_dir() and (
        (d / "Dockerfile").is_file() or (d / "environment" / "Dockerfile").is_file()
    )


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(is_junction is not None and is_junction())


def _child_dirs(parent: Path) -> list[Path]:
    try:
        entries = sorted(parent.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    return [p for p in entries if p.name not in _SKIP_DIRS and not _is_link(p) and p.is_dir()]


# --------------------------------------------------------------------------------------------
# Loading: manifest, Dockerfiles, context
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Bundle:
    context: TaskContext
    findings: list[TaskFinding]
    coverage: dict[str, CoverageLevel]
    manifest_text: str | None
    agent_model: DockerfileModel | None
    agent_text: str | None
    verifier_model: DockerfileModel | None
    verifier_env: dict[str, str]
    sensitive: frozenset[str]


def _read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").removeprefix("\ufeff")


def _error_line(exc: BaseException) -> int:
    lineno = getattr(exc, "lineno", None)
    if isinstance(lineno, int) and lineno > 0:
        return lineno
    match = _ERROR_LINE_RE.search(str(exc))
    return int(match.group(1)) if match else 0


def _unparseable(file: str, exc: BaseException) -> TaskFinding:
    reason = type(exc).__name__
    return TaskFinding(
        kind="UNPARSEABLE_VERIFIER_ARTIFACT",
        severity="ERROR",
        file=file,
        line=_error_line(exc),
        message=(
            f"{file} could not be parsed ({reason}); rules that depend on this file were skipped."
        ),
        details={"error": reason},
    )


def _not_a_file(file: str) -> TaskFinding:
    return TaskFinding(
        kind="UNPARSEABLE_VERIFIER_ARTIFACT",
        severity="ERROR",
        file=file,
        line=0,
        message=f"{file} exists but is not a regular file; it could not be read.",
        details={"error": "NotARegularFile"},
    )


def _table(data: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, Mapping):
            return {}
        cur = cur.get(key)
    return cur if isinstance(cur, Mapping) else {}


def _positive_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and 0.0 < number <= 1e9 else None


def _load_dockerfile(
    path: Path,
    label: str,
    findings: list[TaskFinding],
) -> tuple[DockerfileModel | None, str | None]:
    try:
        text = _read_text(path)
        return parse_dockerfile(text), text
    except (UnicodeDecodeError, OSError, ValueError, RecursionError) as exc:
        findings.append(_unparseable(label, exc))
        return None, None


def _load_bundle(task_dir: Path) -> _Bundle:
    findings: list[TaskFinding] = []
    coverage: dict[str, CoverageLevel] = {
        "manifest": "not_applicable",
        "dockerfile": "not_applicable",
        "shell": "not_applicable",
        "python_grader": "not_applicable",
    }

    manifest: Mapping[str, Any] = {}
    manifest_text: str | None = None
    manifest_path = task_dir / "task.toml"
    if manifest_path.is_file():
        coverage["manifest"] = "complete"
        try:
            manifest_text = _read_text(manifest_path)
            manifest = tomllib.loads(manifest_text)
        except (ValueError, OSError, RecursionError) as exc:
            findings.append(_unparseable("task.toml", exc))
            coverage["manifest"] = "partial"
            manifest = {}
    elif manifest_path.exists() or _is_link(manifest_path):
        findings.append(_not_a_file("task.toml"))
        coverage["manifest"] = "partial"

    agent_dockerfile: Path | None = None
    agent_context: Path | None = None
    if (task_dir / "environment" / "Dockerfile").is_file():
        agent_dockerfile = task_dir / "environment" / "Dockerfile"
        agent_context = task_dir / "environment"
    elif (task_dir / "Dockerfile").is_file():
        agent_dockerfile = task_dir / "Dockerfile"
        agent_context = task_dir
    verifier_dockerfile: Path | None = None
    if (task_dir / "tests" / "Dockerfile").is_file():
        verifier_dockerfile = task_dir / "tests" / "Dockerfile"

    agent_model: DockerfileModel | None = None
    agent_text: str | None = None
    verifier_model: DockerfileModel | None = None
    if agent_dockerfile is not None or verifier_dockerfile is not None:
        coverage["dockerfile"] = "complete"
    if agent_dockerfile is not None:
        label = agent_dockerfile.relative_to(task_dir).as_posix()
        agent_model, agent_text = _load_dockerfile(agent_dockerfile, label, findings)
        if agent_model is None:
            coverage["dockerfile"] = "partial"
    if verifier_dockerfile is not None:
        verifier_model, _ = _load_dockerfile(verifier_dockerfile, "tests/Dockerfile", findings)
        if verifier_model is None:
            coverage["dockerfile"] = "partial"

    # Harbor resolves the mode from the manifest alone: an explicit `environment_mode` wins,
    # otherwise a `[verifier.environment]` table selects a separate verifier container. A
    # `tests/Dockerfile` on its own changes nothing.
    verifier_table = _table(manifest, "verifier")
    raw_mode = verifier_table.get("environment_mode")
    if raw_mode is not None:
        separate = raw_mode == "separate"
    else:
        separate = isinstance(verifier_table.get("environment"), Mapping)
    mode: VerifierMode = "separate" if separate else "shared"

    agent_workdir = _final_workdir(agent_model)
    verifier_workdir = _final_workdir(verifier_model)

    artifacts: list[str] = []
    raw_artifacts = manifest.get("artifacts")
    if isinstance(raw_artifacts, list):
        for item in raw_artifacts:
            source = item.get("source") if isinstance(item, Mapping) else item
            if isinstance(source, str) and source.strip():
                path = source.strip()
                if not path.startswith("/"):
                    path = posixpath.join(agent_workdir or "/app", path)
                path = posixpath.normpath(path)
                if path not in artifacts:
                    artifacts.append(path)

    agent_env: dict[str, str] = {}
    for section in ("environment", "agent"):
        for key, value in _table(manifest, section, "env").items():
            if isinstance(value, str):
                agent_env[str(key)] = value
    verifier_env_table = _table(manifest, "verifier", "env")

    if mode == "shared":
        roots = {agent_workdir or "/app", "/app", "/workspace"} - {"/"}
        initial_workdir = agent_workdir or "/"
        image_model = agent_model
    else:
        roots = set(artifacts)
        initial_workdir = verifier_workdir or "/"
        image_model = verifier_model

    # Credential-looking variables stay out of the shell model, so no rule can echo them.
    verifier_env: dict[str, str] = {}
    sensitive: set[str] = set()
    image_env = image_model.stages[-1].env if image_model is not None and image_model.stages else {}
    agent_image_env = agent_model.stages[-1].env if agent_model and agent_model.stages else {}
    for key, value in (*image_env.items(), *verifier_env_table.items()):
        if not isinstance(value, str) or "$" in value:
            continue
        if _is_credential(str(key), value):
            sensitive.add(value)
        else:
            verifier_env[str(key)] = value
    for key, value in (*agent_image_env.items(), *agent_env.items()):
        if "$" not in value and _is_credential(key, value):
            sensitive.add(value)

    context = TaskContext(
        task_dir=task_dir,
        verifier_mode=mode,
        verifier_timeout_sec=_positive_number(verifier_table.get("timeout_sec")),
        artifacts=tuple(artifacts),
        agent_env_map=agent_env,
        verifier_env_keys=tuple(str(k) for k in verifier_env_table),
        agent_dockerfile=agent_dockerfile,
        agent_build_context=agent_context,
        verifier_dockerfile=verifier_dockerfile,
        agent_final_workdir=agent_workdir,
        verifier_final_workdir=verifier_workdir,
        agent_writable_roots=tuple(sorted(roots)),
        verifier_initial_workdir=initial_workdir,
    )
    return _Bundle(
        context=context,
        findings=findings,
        coverage=coverage,
        manifest_text=manifest_text,
        agent_model=agent_model,
        agent_text=agent_text,
        verifier_model=verifier_model,
        verifier_env=verifier_env,
        sensitive=frozenset(v for v in sensitive if len(v) >= _MIN_SENSITIVE_CHARS),
    )


def _final_workdir(model: DockerfileModel | None) -> str | None:
    if model is None or not model.stages:
        return None
    return model.stages[-1].final_workdir


def build_task_context(task_dir: Path | str) -> TaskContext:
    """Resolve the verifier mode, writable roots, timeouts and env maps of one task bundle."""
    root = Path(task_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"task directory does not exist: {root}")
    return _load_bundle(root).context


def _is_secret_name(name: str) -> bool:
    return bool(_SECRET_NAME_SEGMENTS & set(re.split(r"[^A-Z0-9]+", name.upper())))


def _is_credential(name: str, value: str) -> bool:
    named = _is_secret_name(name) or name in _KNOWN_CREDENTIAL_NAMES
    return (named and not _is_placeholder(value)) or bool(_LIVE_TOKEN_RE.search(value))


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def _is_testish(name: str) -> bool:
    return any(t in _TESTISH_TOKENS or _TESTISH_TOKEN_RE.fullmatch(t) for t in _tokens(name))


def _is_setup_name(name: str) -> bool:
    return bool(_SETUP_TOKENS & set(_tokens(name)))


def _inside(path: str, roots: Iterable[str]) -> bool:
    for root in roots:
        if root == "/" or path == root or path.startswith(root.rstrip("/") + "/"):
            return True
    return False


# --------------------------------------------------------------------------------------------
# Shell layer: command classification
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PyInvoke:
    mode: str
    target: str
    args: tuple[str, ...]
    safe_path: bool
    ignore_env: bool


@dataclass(frozen=True, slots=True)
class _UvRun:
    detached: bool
    project: str | None


@dataclass(frozen=True, slots=True)
class _Invocation:
    record: ShellCommand
    wrappers: WrapperInfo
    argv: tuple[str, ...]
    cwds: frozenset[str]
    env: dict[str, str]
    uv_run: _UvRun | None
    python: _PyInvoke | None
    pytest_args: tuple[str, ...] | None
    pip_args: tuple[str, ...] | None

    @property
    def name(self) -> str:
        return posixpath.basename(self.argv[0]) if self.argv else ""


def _parse_python(args: Sequence[str]) -> _PyInvoke:
    safe = ignore_env = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _INFO_FLAGS:
            return _PyInvoke("info", "", (), safe, ignore_env)
        if arg == "-":
            return _PyInvoke("stdin", "", tuple(args[i + 1 :]), safe, ignore_env)
        if arg.startswith("--"):
            i += 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            cluster = arg[1:]
            for j, ch in enumerate(cluster):
                if ch == "I":
                    safe = ignore_env = True
                elif ch == "P":
                    safe = True
                elif ch == "E":
                    ignore_env = True
                elif ch in "mc":
                    attached = cluster[j + 1 :]
                    if attached:
                        target, tail = attached, args[i + 1 :]
                    else:
                        target = args[i + 1] if i + 1 < len(args) else ""
                        tail = args[i + 2 :]
                    mode = "module" if ch == "m" else "code"
                    return _PyInvoke(mode, target, tuple(tail), safe, ignore_env)
                elif ch in "WX":
                    if not cluster[j + 1 :]:
                        i += 1
                    break
            i += 1
            continue
        return _PyInvoke("script", arg, tuple(args[i + 1 :]), safe, ignore_env)
    return _PyInvoke("stdin", "", (), safe, ignore_env)


def _parse_uv(argv: Sequence[str]) -> tuple[str, dict[str, str], set[str], tuple[str, ...]]:
    """Split a ``uv`` command line into subcommand, valued options, flags and the remainder."""
    opts: dict[str, str] = {}
    flags: set[str] = set()

    def consume(i: int) -> int:
        while i < len(argv):
            arg = argv[i]
            if arg == "--":
                return i + 1
            if not arg.startswith("-") or arg == "-":
                return i
            key, has_value, value = arg.partition("=")
            if has_value:
                opts[key] = value
            elif arg in _UV_VALUE_OPTS and i + 1 < len(argv):
                opts[arg] = argv[i + 1]
                i += 1
            else:
                flags.add(arg)
            i += 1
        return i

    i = consume(1)
    if i >= len(argv):
        return "", opts, flags, ()
    sub = argv[i]
    i += 1
    if sub in {"tool", "pip"} and i < len(argv):
        sub = f"{sub} {argv[i]}"
        i += 1
    if sub != "pip install":
        i = consume(i)
    return sub, opts, flags, tuple(argv[i:])


def _resolve_invocation(record: ShellCommand) -> _Invocation:
    info = strip_wrappers(record.argv)
    argv = info.argv
    cwds = record.cwds
    if info.chdir is not None:
        cwds = resolve_paths(info.chdir, cwds) or frozenset({UNKNOWN_CWD})
    env: dict[str, str] = {} if info.env_clear else dict(record.env)
    for key in info.env_unset:
        env.pop(key, None)
    env.update(info.env_set)

    uv_run: _UvRun | None = None
    python: _PyInvoke | None = None
    pytest_args: tuple[str, ...] | None = None
    pip_args: tuple[str, ...] | None = None

    for _ in range(4):
        if not argv:
            break
        name = posixpath.basename(argv[0])
        if name in {"uv", "uvx"}:
            line = argv if name == "uv" else ("uv", "tool", "run", *argv[1:])
            sub, opts, flags, rest = _parse_uv(line)
            if "--directory" in opts:
                cwds = resolve_paths(opts["--directory"], cwds) or frozenset({UNKNOWN_CWD})
            if sub == "run":
                detached = bool(flags & {"--no-project", "--isolated", "--script", "-s"})
                uv_run = _UvRun(detached=detached, project=opts.get("--project"))
                if flags & {"-m", "--module"}:
                    python = _PyInvoke("module", rest[0] if rest else "", rest[1:], False, False)
                elif rest and rest[0].endswith(".py"):
                    python = _PyInvoke("script", rest[0], rest[1:], False, False)
                else:
                    argv = rest
                    continue
            elif sub == "tool run" and rest:
                argv = (rest[0].partition("@")[0], *rest[1:])
                continue
            elif sub == "pip install":
                pip_args = rest
            break
        if name in {"poetry", "pdm", "hatch", "pipenv", "pipx"} and argv[1:2] == ("run",):
            rest = argv[2:]
            while rest and rest[0].startswith("-"):
                rest = rest[1:]
            argv = rest
            continue
        if _PYTHON_NAME_RE.fullmatch(name):
            python = _parse_python(argv[1:])
        elif name in _PYTEST_NAMES:
            pytest_args = argv[1:]
        elif _PIP_NAME_RE.fullmatch(name) and argv[1:2] == ("install",):
            pip_args = argv[2:]
        break

    if python is not None and python.mode == "module":
        if python.target in _PYTEST_NAMES:
            pytest_args = python.args
        elif python.target == "pip" and python.args[:1] == ("install",):
            pip_args = python.args[1:]
    if pytest_args is not None and _INFO_FLAGS & set(pytest_args):
        # `pytest --version` collects nothing and decides nothing.
        pytest_args = None
        python = None if python is None else _PyInvoke("info", "", (), True, True)

    return _Invocation(
        record=record,
        wrappers=info,
        argv=argv,
        cwds=cwds,
        env=env,
        uv_run=uv_run,
        python=python,
        pytest_args=pytest_args,
        pip_args=pip_args,
    )


def _pytest_paths(args: Sequence[str]) -> tuple[list[str], bool, list[str]]:
    """Return positional paths, whether an unknown option hid one, and config-file paths."""
    positionals: list[str] = []
    config_paths: list[str] = []
    ambiguous = False
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            positionals.extend(args[i:])
            break
        if not arg.startswith("-") or arg == "-":
            positionals.append(arg)
            continue
        key, has_value, value = arg.partition("=")
        if has_value:
            if key in {"--rootdir", "-c", "--confcutdir"}:
                config_paths.append(value)
            continue
        if arg in _PYTEST_VALUE_OPTS:
            if i < len(args):
                if arg in {"--rootdir", "-c", "--confcutdir"}:
                    config_paths.append(args[i])
                i += 1
            continue
        unknown_long = arg.startswith("--") and arg not in _PYTEST_FLAGS
        if unknown_long and i < len(args) and not args[i].startswith("-"):
            ambiguous = True
            i += 1
    return positionals, ambiguous, config_paths


def _pip_local_targets(args: Sequence[str]) -> list[str]:
    """Return ``pip install`` arguments that name local paths (not index requirements)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg in {"-e", "--editable", "-r", "--requirement", "--requirements"}:
            if i < len(args):
                out.append(args[i])
                i += 1
        elif arg.startswith(("--editable=", "--requirement=", "--requirements=")):
            out.append(arg.partition("=")[2])
        elif arg[:2] in {"-e", "-r"} and len(arg) > 2 and not arg.startswith("--"):
            out.append(arg[2:])
        elif arg in _PIP_VALUE_OPTS:
            i += 1
        elif not arg.startswith("-") and _looks_like_local_spec(arg):
            out.append(arg)
    cleaned: list[str] = []
    for target in out:
        if target.startswith("file://"):
            target = target[len("file://") :]
        if "://" in target or target.startswith("git+"):
            continue
        cleaned.append(re.sub(r"\[[^\]]*\]$", "", target))
    return cleaned


def _looks_like_local_spec(spec: str) -> bool:
    spec = re.sub(r"\[[^\]]*\]$", "", spec)
    if spec in {".", ".."} or spec.startswith(("/", "./", "../", "file://")):
        return True
    if spec.endswith((".whl", ".tar.gz", ".zip")):
        return True
    return "/" in spec and "://" not in spec and "@" not in spec


def _show(record: ShellCommand, limit: int = 8) -> str:
    """Render a command for a finding from its unexpanded words, masking credential values."""
    words = record.raw or record.argv
    shown: list[str] = []
    mask_next = False
    for word in words[:limit]:
        text = _URL_CREDENTIAL_RE.sub("://***@", word.replace(UNKNOWN, "$?").replace("\n", " "))
        name, has_value, _ = text.partition("=")
        if mask_next:
            text, mask_next = "***", False
        elif has_value and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            if name not in _VISIBLE_ASSIGNMENTS:
                text = f"{name}=***"
        elif has_value and _SECRET_OPTION_RE.fullmatch(name):
            text = f"{name}=***"
        elif _SECRET_OPTION_RE.fullmatch(text) or re.fullmatch(r"-[A-Za-z]*c", text):
            mask_next = True
        shown.append(text if len(text) <= 80 else text[:77] + "...")
    return " ".join(shown) + (" ..." if len(words) > limit else "")


@dataclass(frozen=True, slots=True)
class _RewardWrite:
    record: ShellCommand
    value: str


def _is_reward_target(target: str, raw: str) -> bool:
    name = posixpath.basename(target.replace(UNKNOWN, ""))
    if name.startswith("reward") and name.endswith((".txt", ".json")):
        return True
    return not is_known(target) and "reward" in raw.lower()


def _write_value(record: ShellCommand) -> str:
    """Classify what a reward write stores: ``"1"``, ``"0"``, ``"number"`` or ``"other"``."""
    if record.name == "echo":
        words = [a for a in record.argv[1:] if not re.fullmatch(r"-[neE]+", a)]
    elif record.name == "printf":
        args = list(record.argv[1:])
        words = args[1:] if args and "%" in args[0] else args
    elif record.name == "cat":
        words = [r.heredoc or "" for r in record.redirects if r.op in {"<<", "<<-"}]
    else:
        return "other"
    text = " ".join(words).replace("\\n", "").strip().strip("'\"").strip()
    if not is_known(text) or len(text) > 512:
        return "other"
    number: float | None = None
    if _NUMBER_RE.fullmatch(text):
        number = float(text)
    elif text.startswith("{") and text.endswith("}"):
        values = _JSON_VALUE_RE.findall(text)
        if len(values) == 1:
            number = float(values[0])
    if number is None:
        return "other"
    if number == 1.0:
        return "1"
    return "0" if number == 0.0 else "number"


def _truncates_reward(record: ShellCommand) -> bool:
    """Whether a reward write replaces the file content instead of appending to it."""
    if record.name == "tee":
        return not any(a in {"-a", "--append"} for a in record.argv[1:])
    return any(
        r.op in {">", ">|", "&>"} and r.fd in {None, 1} and _is_reward_target(r.target, r.raw)
        for r in record.redirects
    )


def _reward_paths(record: ShellCommand) -> frozenset[str]:
    """Absolute paths of the reward files a write targets, when they are statically known."""
    targets = [
        r.target
        for r in record.redirects
        if r.op in _OUTPUT_REDIRS and r.fd in {None, 1} and _is_reward_target(r.target, r.raw)
    ]
    if not targets and record.name == "tee":
        targets = [a for a in record.argv[1:] if not a.startswith("-") and _is_reward_target(a, a)]
    if not targets and record.name in _COPY_COMMANDS and len(record.argv) > 2:
        targets = [record.argv[-1]]
    paths: set[str] = set()
    for target in targets:
        paths.update(resolve_paths(target, record.cwds))
    return frozenset(paths)


def _leaves_script(record: ShellCommand, before: ShellCommand) -> bool:
    """Whether the command can end the script before ``before`` runs.

    ``exit`` and ``exec`` of a command end the shell they run in, and ``return`` ends one
    function call. Inside a subshell or a function they end the script only through ``set -e``.
    """
    if record.nested:
        return False
    if record.name == "return":
        return record.call == before.call or record.errexit_maybe
    if record.name == "exec" and len(record.argv) < 2:
        return False
    if record.name not in {"exit", "exec"}:
        return False
    return record.subshell in {0, before.subshell} or record.errexit_maybe


_LOGS_PATH_RE = re.compile(r"(?<![\w./$}-])/logs(?:/[^\s;&|<>'\"()]*)?")
_LOGS_DIR_COMMANDS: frozenset[str] = frozenset(
    {"mkdir", "install", "chmod", "chown", "chgrp", "setfacl", "touch", "tee"}
)


def _is_verifier_logs_path(path: str) -> bool:
    """Whether ``path`` is ``/logs`` or lies at or under ``/logs/verifier``."""
    path = path.strip()
    if path != "/logs" and not path.startswith("/logs/"):
        return False
    first = path[len("/logs") :].strip("/").split("/", 1)[0]
    # Globs, brace lists and variables can all expand to `verifier`.
    return first in {"", "verifier"} or any(ch in first for ch in "*?[{$")


def _agent_image_logs_line(model: DockerfileModel | None) -> int | None:
    """Line of the first instruction that puts ``/logs`` or ``/logs/verifier`` in the agent image.

    Covers ``WORKDIR``, ``COPY`` / ``ADD`` destinations and ``RUN`` clauses that create the
    directory, change its mode or owner, or write into it.
    """
    if model is None or not model.stages:
        return None
    chain = model.ancestry(len(model.stages) - 1)
    hits: list[int] = []
    for index in chain:
        stage = model.stages[index]
        for op in stage.ops:
            if isinstance(op, CopyOp):
                if _is_verifier_logs_path(op.dest):
                    hits.append(op.line)
            elif len(op.command) <= _MAX_RUN_CHARS and _run_touches_verifier_logs(op.command):
                hits.append(op.line)
        if any(_is_verifier_logs_path(d) for d in stage.known_dirs):
            # WORKDIR and directory destinations are resolved by the Dockerfile model.
            later = [s.line for s in model.stages if s.line > stage.line]
            stop = min(later, default=math.inf)
            hits.append(
                next(
                    (
                        ins.line
                        for ins in model.instructions
                        if stage.line < ins.line < stop
                        and ins.keyword in {"WORKDIR", "COPY", "ADD"}
                        and "logs" in ins.args
                    ),
                    stage.line,
                )
            )
    return min(hits, default=None)


def _run_touches_verifier_logs(command: str) -> bool:
    for clause in _CLAUSE_SPLIT_RE.split(command):
        redirected = re.search(r">>?\s*(/logs[^\s;&|<>'\"()]*)", clause)
        if redirected and _is_verifier_logs_path(redirected.group(1)):
            return True
        tokens = _clause_tokens(clause)
        if not tokens:
            continue
        name = posixpath.basename(tokens[0])
        operands = [t for t in tokens[1:] if not t.startswith("-")]
        if name in _COPY_COMMANDS and name != "install":
            operands = operands[-1:]
        elif name not in _LOGS_DIR_COMMANDS:
            continue
        if any(
            _is_verifier_logs_path(m.group(0))
            for operand in operands
            for m in _LOGS_PATH_RE.finditer(operand)
        ):
            return True
    return False


# --------------------------------------------------------------------------------------------
# Shell layer: rules
# --------------------------------------------------------------------------------------------


class _ShellRules:
    """Evaluate the ``tests/test.sh`` rules over an interpreted command sequence."""

    file = "tests/test.sh"

    def __init__(
        self,
        context: TaskContext,
        analysis: ShellAnalysis,
        outer_timeout: Fraction | None,
        agent_logs_line: int | None = None,
    ) -> None:
        self.roots = context.agent_writable_roots
        self.mode = context.verifier_mode
        self.analysis = analysis
        self.outer = outer_timeout
        self.agent_logs_line = agent_logs_line
        self.invocations = [_resolve_invocation(r) for r in analysis.commands]
        self.runners = [inv for inv in self.invocations if self._is_runner(inv)]
        self.writes = self._reward_writes()
        self.findings: list[TaskFinding] = []
        self._seen: set[tuple[str, int]] = set()

    def run(self) -> list[TaskFinding]:
        self._check_import_hijack()
        self._check_agent_code()
        self._check_status_masked()
        self._check_timeouts()
        if not self.analysis.partial:
            self._check_reward_channel()
        return self.findings

    def _emit(
        self,
        kind: TaskIssueKind,
        severity: FindingSeverity,
        record: ShellCommand,
        message: str,
        details: dict[str, Any],
    ) -> None:
        key = (kind, record.line)
        if key in self._seen:
            return
        self._seen.add(key)
        details.setdefault("end_line", record.end_line)
        self.findings.append(
            TaskFinding(
                kind=kind,
                severity=severity,
                file=self.file,
                line=record.line,
                message=message,
                details=details,
            )
        )

    def _in_roots(self, paths: Iterable[str]) -> bool:
        return any(_inside(p, self.roots) for p in paths)

    def _agent_cwd(self, inv: _Invocation) -> bool:
        return self._in_roots(c for c in inv.cwds if c != UNKNOWN_CWD)

    def _is_runner(self, inv: _Invocation) -> bool:
        if inv.pytest_args is not None:
            return True
        py = inv.python
        if py is not None:
            if py.mode == "module":
                return py.target in _TEST_MODULES
            if py.mode == "script":
                return self._is_verifier_script(py.target, inv.cwds)
            return False
        script = _interpreted_script(inv)
        if script is None:
            if not inv.argv or "/" not in inv.argv[0] or not is_known(inv.argv[0]):
                return False
            script = inv.argv[0]
        if _is_setup_name(posixpath.basename(script)):
            return False
        return any(_inside(p, (_TESTS_DIR,)) for p in resolve_paths(script, inv.cwds))

    def _is_verifier_script(self, script: str, cwds: frozenset[str]) -> bool:
        name = posixpath.basename(script.replace(UNKNOWN, ""))
        if _is_setup_name(name):
            return False
        resolved = resolve_paths(script, cwds)
        if self._in_roots(resolved):
            return False
        if any(_inside(p, (_TESTS_DIR,)) for p in resolved):
            return True
        return _is_testish(name)

    def _reward_writes(self) -> list[_RewardWrite]:
        by_pipe: dict[tuple[int, int], ShellCommand] = {
            (r.pipeline, r.pipe_index): r for r in self.analysis.commands
        }
        writes: list[_RewardWrite] = []
        for record in self.analysis.commands:
            redirected = any(
                r.op in _OUTPUT_REDIRS and r.fd in {None, 1} and _is_reward_target(r.target, r.raw)
                for r in record.redirects
            )
            if redirected:
                writes.append(_RewardWrite(record, _write_value(record)))
            elif record.name == "tee" and any(
                _is_reward_target(a, a) for a in record.argv[1:] if not a.startswith("-")
            ):
                source = by_pipe.get((record.pipeline, record.pipe_index - 1))
                value = _write_value(source) if source is not None else "other"
                writes.append(_RewardWrite(record, value))
            elif (
                record.name in _COPY_COMMANDS
                and len(record.argv) > 2
                and _is_reward_target(record.argv[-1], record.argv[-1])
            ):
                writes.append(_RewardWrite(record, "other"))
        return writes

    # -- AGENT_WORKDIR_IMPORT_HIJACK ---------------------------------------------------------

    def _check_import_hijack(self) -> None:
        for inv in self.invocations:
            py = inv.python
            if py is None and inv.pytest_args is None and inv.uv_run is None:
                continue
            reasons: list[str] = []
            agent_cwd = self._agent_cwd(inv)

            python_path = "" if py is not None and py.ignore_env else inv.env.get("PYTHONPATH", "")
            if python_path:
                for entry in python_path.split(":"):
                    if not is_known(entry):
                        continue
                    if entry in {"", "."}:
                        hit = agent_cwd
                    else:
                        hit = self._in_roots(resolve_paths(entry, inv.cwds))
                    if hit:
                        reasons.append(f"PYTHONPATH entry {entry or '.'!r} is agent-writable")
                        break

            if agent_cwd:
                uv = inv.uv_run
                if uv is not None and not uv.detached:
                    project = uv.project
                    if project is None or self._in_roots(resolve_paths(project, inv.cwds)):
                        reasons.append(
                            "uv run resolves the project in the agent-writable working directory"
                        )
                safe = py is not None and (
                    py.safe_path or inv.env.get("PYTHONSAFEPATH", "") not in {"", UNKNOWN}
                )
                if py is not None and py.mode in {"module", "code", "stdin"} and not safe:
                    form = {"module": f"-m {py.target}", "code": "-c", "stdin": "stdin"}[py.mode]
                    reasons.append(
                        f"python {form} puts the agent-writable working directory on sys.path"
                    )

            if inv.pytest_args is not None:
                positionals, ambiguous, config_paths = _pytest_paths(inv.pytest_args)
                if not positionals and not ambiguous and agent_cwd:
                    reasons.append(
                        "pytest has no path argument and collects from the agent-writable "
                        "working directory"
                    )
                for raw in (*positionals, *config_paths):
                    target = raw.split("::", 1)[0]
                    if self._in_roots(resolve_paths(target, inv.cwds)):
                        reasons.append(f"pytest path {target!r} is agent-writable")
                        break

            if reasons:
                self._emit(
                    "AGENT_WORKDIR_IMPORT_HIJACK",
                    "ERROR",
                    inv.record,
                    (
                        f"`{_show(inv.record)}` can import agent-written modules: "
                        f"{'; '.join(reasons)}. Run it from {_TESTS_DIR} with an explicit test "
                        f"path, or pass -I / -P / PYTHONSAFEPATH=1."
                    ),
                    {
                        "command": _show(inv.record, 32),
                        "cwd": sorted(inv.cwds),
                        "reasons": reasons,
                    },
                )

    # -- VERIFIER_EXECUTES_AGENT_CODE --------------------------------------------------------

    def _check_agent_code(self) -> None:
        for inv in self.invocations:
            argv = inv.argv
            if not argv:
                continue
            action: str | None = None
            target = ""
            if inv.pip_args is not None:
                for spec in _pip_local_targets(inv.pip_args):
                    if self._in_roots(resolve_paths(spec, inv.cwds)):
                        action, target = "pip_install", spec
                        break
            if (
                action is None
                and argv[0] in {"source", "."}
                and len(argv) > 1
                and not argv[1].endswith(("/.local/bin/env", "/.cargo/env"))
                and self._in_roots(resolve_paths(argv[1], inv.cwds))
            ):
                action, target = "source", argv[1]
            script = _interpreted_script(inv)
            if (
                action is None
                and script is not None
                and _is_testish(posixpath.basename(script))
                and self._in_roots(resolve_paths(script, inv.cwds))
            ):
                action, target = "entrypoint", script
            if (
                action is None
                and "/" in argv[0]
                and is_known(argv[0])
                and _is_toolchain_entry(argv[0])
                and self._in_roots(resolve_paths(argv[0], inv.cwds))
            ):
                action, target = "entrypoint", argv[0]
            if action is None:
                continue
            what = {
                "pip_install": f"installs the agent-writable path {target!r}",
                "source": f"sources the agent-writable file {target!r}",
                "entrypoint": f"runs verifier tooling from the agent-writable path {target!r}",
            }[action]
            self._emit(
                "VERIFIER_EXECUTES_AGENT_CODE",
                "ERROR",
                inv.record,
                (
                    f"`{_show(inv.record)}` {what}; build hooks, activation scripts and "
                    f"entrypoints there run with verifier privileges before the reward is "
                    f"written."
                ),
                {"command": _show(inv.record, 32), "action": action, "path": target},
            )

    # -- EXIT_STATUS_MASKED ------------------------------------------------------------------

    def _check_status_masked(self) -> None:
        commands = self.analysis.commands
        runner_ids = {id(inv.record) for inv in self.runners}
        reward_ids = {id(w.record) for w in self.writes}
        by_pipeline: dict[int, list[ShellCommand]] = {}
        for record in commands:
            by_pipeline.setdefault(record.pipeline, []).append(record)

        for inv in self.runners:
            record = inv.record
            if record.nested:
                continue
            later = [w for w in self.writes if w.record.order > record.order]
            if record.pipe_len > 1 and record.pipe_index < record.pipe_len - 1:
                downstream = [
                    m for m in by_pipeline[record.pipeline] if m.pipe_index > record.pipe_index
                ]
                # The output, not the exit status, is the verdict when a later pipeline stage
                # grades or records it, or when a later reward depends on something other
                # than `$?`.
                graded = any(
                    id(m) in runner_ids or id(m) in reward_ids for m in downstream
                ) or self._graded_without_status(record, later, by_pipeline[record.pipeline])
                if not record.pipefail and not self.analysis.mentions_pipestatus and not graded:
                    tail = downstream[-1].name if downstream else "..."
                    self._emit(
                        "EXIT_STATUS_MASKED",
                        "ERROR",
                        record,
                        (
                            f"`{_show(record)}` is piped into `{tail}` without "
                            f"`set -o pipefail` or a ${{PIPESTATUS[0]}} check; the pipeline "
                            f"reports the last command's status and a failing run passes."
                        ),
                        {"variant": "pipeline", "command": _show(record, 32)},
                    )
                    continue

            unconditional, overwritten = self._unconditional_pass(later)
            if unconditional is None or self._aborts_on_failure(record):
                continue
            # A failing run reaches the write unless the script can leave first. Any exit in
            # between counts, because a saved status (`rc=$?`) can decide it much later.
            exits_between = any(
                _leaves_script(r, unconditional.record)
                for r in commands
                if record.order < r.order < unconditional.record.order
            )
            if exits_between:
                continue
            if record.status_swallowed:
                how = "`|| true`"
            elif record.guarded or record.in_condition:
                how = "a status check that does not stop the script"
            else:
                how = "an unchecked exit status"
            details: dict[str, Any] = {
                "variant": "unconditional_reward",
                "command": _show(record, 32),
                "reward_line": unconditional.record.line,
            }
            if overwritten is None:
                outcome = "no branch records a failure."
            else:
                outcome = f"the reward written on line {overwritten.record.line} is overwritten."
                details["overwritten_line"] = overwritten.record.line
            self._emit(
                "EXIT_STATUS_MASKED",
                "ERROR",
                record,
                (
                    f"`{_show(record)}` ends with {how} and line "
                    f"{unconditional.record.line} then writes reward 1 unconditionally; "
                    f"{outcome}"
                ),
                details,
            )

        for record in commands:
            sources: list[str] = []
            if record.name in _COPY_COMMANDS and len(record.argv) > 2:
                dest = record.argv[-1]
                operands = [a for a in record.argv[1:-1] if not a.startswith("-")]
                resolved = resolve_paths(dest, record.cwds)
                if any(p.startswith("/logs/verifier/reward") for p in resolved):
                    sources = operands
                elif "/logs/verifier" in resolved:
                    sources = [
                        s
                        for s in operands
                        if posixpath.basename(s) in {"reward.txt", "reward.json"}
                    ]
            elif record.name == "cat" and id(record) in reward_ids:
                sources = [a for a in record.argv[1:] if not a.startswith("-")]
            elif record.name == "tee" and id(record) in reward_ids:
                feeder = next(
                    (
                        m
                        for m in by_pipeline[record.pipeline]
                        if m.pipe_index == record.pipe_index - 1 and m.name == "cat"
                    ),
                    None,
                )
                if feeder is not None:
                    sources = [a for a in feeder.argv[1:] if not a.startswith("-")]
            agent_sources = [s for s in sources if self._in_roots(resolve_paths(s, record.cwds))]
            if agent_sources:
                self._emit(
                    "EXIT_STATUS_MASKED",
                    "ERROR",
                    record,
                    (
                        f"`{_show(record)}` copies the agent-writable path "
                        f"{agent_sources[0]!r} into the reward file; the agent sets its own "
                        f"reward."
                    ),
                    {"variant": "agent_reward_copy", "sources": agent_sources},
                )

    def _graded_without_status(
        self,
        record: ShellCommand,
        later: list[_RewardWrite],
        stages: Sequence[ShellCommand],
    ) -> bool:
        """Whether later reward writes exist and none of them can depend on the exit status."""
        if not later or all(w.value == "1" for w in later):
            return False
        # `if a | b; then`, `a | b && ...` and `a | b || ...` branch on the pipeline status
        # without reading `$?`. `a | b || true` discards it.
        branches = any(m.in_condition or m.guarded for m in stages)
        if branches and not any(m.status_swallowed for m in stages):
            return False
        last = max(w.record.order for w in later)
        return not any(record.order <= read < last for read in self.analysis.status_reads)

    def _unconditional_pass(
        self, later: list[_RewardWrite]
    ) -> tuple[_RewardWrite | None, _RewardWrite | None]:
        """Return the top-level write of reward 1 that every run reaches, if it has the last word.

        The second item is the earlier write of another value that it overwrites, if any.
        """
        for idx, write in enumerate(later):
            rec = write.record
            if (
                write.value != "1"
                or rec.depth != 0
                or rec.conditional
                or rec.guarded
                or rec.in_condition
                or rec.nested
            ):
                continue
            if any(w.value != "1" for w in later[idx + 1 :]):
                continue
            earlier = [w for w in later[:idx] if w.value != "1"]
            if not earlier:
                return write, None
            # Appending to a recorded failure does not replace it.
            if _truncates_reward(rec):
                return write, earlier[-1]
        return None, None

    def _aborts_on_failure(self, record: ShellCommand) -> bool:
        """Whether a failure of this command ends the script through ``set -e`` or an ERR trap."""
        if record.guarded or record.in_condition or record.status_swallowed:
            return False
        if record.pipe_index != record.pipe_len - 1 and not record.pipefail:
            return False
        if record.errexit:
            return True
        helpers = self.analysis.function_names
        for trap in self.analysis.traps:
            if trap.order >= record.order or "ERR" not in trap.signals:
                continue
            words = trap.handler.split()
            if re.search(r"\b(?:exit|return)\b", trap.handler) or (words and words[0] in helpers):
                return True
        return False

    # -- TIMEOUT_BUDGET_MISMATCH -------------------------------------------------------------

    def _check_timeouts(self) -> None:
        for inv in self.invocations:
            for use in inv.wrappers.timeouts:
                seconds = use.seconds
                if seconds is None:
                    continue
                record = inv.record
                details: dict[str, Any] = {
                    "inner_timeout_s": float(seconds),
                    "outer_timeout_s": None if self.outer is None else float(self.outer),
                }
                if seconds == 0:
                    self._emit(
                        "TIMEOUT_BUDGET_MISMATCH",
                        "ERROR",
                        record,
                        (
                            f"`timeout {use.text}` disables the time limit; the wrapped command "
                            f"can run until the outer verifier timeout kills the script."
                        ),
                        details,
                    )
                    continue
                if self.outer is None:
                    continue
                outer = self.outer
                if seconds > outer:
                    self._emit(
                        "TIMEOUT_BUDGET_MISMATCH",
                        "ERROR",
                        record,
                        (
                            f"`timeout {use.text}` ({float(seconds):g}s) exceeds the outer "
                            f"verifier timeout ({float(outer):g}s); the supervisor kills "
                            f"test.sh first."
                        ),
                        details,
                    )
                    continue
                grace = outer - seconds
                if grace >= 2 or not any(w.record.order > record.order for w in self.writes):
                    continue
                details["grace_s"] = float(grace)
                self._emit(
                    "TIMEOUT_BUDGET_MISMATCH",
                    "ERROR" if grace == 0 else "WARNING",
                    record,
                    (
                        f"`timeout {use.text}` ({float(seconds):g}s) leaves {float(grace):g}s "
                        f"of the {float(outer):g}s verifier timeout for the reward write that "
                        f"follows; a timed-out run is killed before it records a reward."
                    ),
                    details,
                )

    # -- REWARD_CHANNEL_UNSAFE ---------------------------------------------------------------

    def _check_reward_channel(self) -> None:
        writes = [w for w in self.writes if not w.record.nested]
        if not writes:
            return
        commands = self.analysis.commands
        write_ids = {id(w.record) for w in writes}
        helpers = self.analysis.function_names
        fallible = [
            r
            for r in commands
            if r.argv
            and not r.nested
            and r.name not in _BENIGN_COMMANDS
            and r.argv[0] not in helpers
            and id(r) not in write_ids
        ]
        first_fallible = fallible[0].order if fallible else None

        def is_default_write(write: _RewardWrite) -> bool:
            rec = write.record
            return (
                write.value == "0"
                and rec.depth == 0
                and not rec.conditional
                and not rec.in_condition
            )

        def protected_before(order: int) -> bool:
            if any(
                t.order < order and set(t.signals) & {"EXIT", "ERR"} for t in self.analysis.traps
            ):
                return True
            return any(is_default_write(w) and w.record.order < order for w in writes)

        def cleared_before(order: int) -> bool:
            for rec in commands:
                if rec.order >= order or rec.name != "rm":
                    continue
                for arg in rec.argv[1:]:
                    if arg.startswith("-"):
                        continue
                    cleaned = arg.replace(UNKNOWN, "")
                    if "reward" in cleaned or cleaned.rstrip("/*") == "/logs/verifier":
                        return True
            return False

        # `set -e` ends the script at the first failing statement. A pipeline is one statement.
        first_write = writes[0]
        runner_ids = {id(inv.record) for inv in self.runners}

        def aborts_before_reward(rec: ShellCommand) -> bool:
            if not (
                rec.errexit
                and rec.depth == 0
                and not rec.in_condition
                and not rec.guarded
                and not rec.status_swallowed
                and not rec.nested
            ):
                return False
            if id(rec) in runner_ids:
                reward_follows = any(w.record.order > rec.order for w in writes)
            else:
                reward_follows = rec.order < first_write.record.order
            return reward_follows and not protected_before(rec.order)

        runner_records = [inv.record for inv in self.runners]
        exposed = [r for r in (*runner_records, *fallible) if aborts_before_reward(r)]
        if exposed:
            rec = next((r for r in exposed if id(r) in runner_ids), exposed[0])
            if id(rec) not in runner_ids:
                what = "a failure there"
            elif rec.pipe_index == rec.pipe_len - 1 or rec.pipefail:
                what = "a failing run"
            else:
                what = "a failing pipeline"
            self._emit(
                "REWARD_CHANNEL_UNSAFE",
                "WARNING",
                rec,
                (
                    f"`set -e` is active at `{_show(rec)}` and the reward file is "
                    f"written later; {what} aborts test.sh before any reward is "
                    f"recorded. Write a default 0 first or add an EXIT trap."
                ),
                {"variant": "errexit_before_reward", "command": _show(rec, 32)},
            )
            return

        # Harbor clears /logs/verifier before it runs test.sh, so a stale reward needs either
        # a reward path elsewhere or a /logs/verifier that the agent image itself provides.
        if self.mode != "shared" or first_fallible is None:
            return
        if protected_before(first_fallible) or cleared_before(first_fallible):
            return
        details: dict[str, Any] = {
            "variant": "stale_reward",
            "first_fallible_line": fallible[0].line,
        }
        for write in writes:
            paths = _reward_paths(write.record)
            if not paths or any(_inside(p, ("/logs/verifier",)) for p in paths):
                continue
            if write.record.order < first_fallible:
                break
            shown = sorted(paths)[0]
            details.update(reason="reward_outside_logs_verifier", reward_path=shown)
            self._emit(
                "REWARD_CHANNEL_UNSAFE",
                "WARNING",
                write.record,
                (
                    f"The reward file {shown!r} is outside /logs/verifier, is first written "
                    f"after commands that can fail and is never cleared. Harbor clears only "
                    f"/logs/verifier before verification, so in shared mode a file the agent "
                    f"left at that path survives an early exit. Write the reward under "
                    f"/logs/verifier, or start test.sh with `rm -f` on it or a default 0."
                ),
                details,
            )
            return
        if self.agent_logs_line is None or first_write.record.order < first_fallible:
            return
        details.update(reason="logs_dir_in_agent_image", dockerfile_line=self.agent_logs_line)
        self._emit(
            "REWARD_CHANNEL_UNSAFE",
            "WARNING",
            first_write.record,
            (
                f"The agent Dockerfile (line {self.agent_logs_line}) puts /logs/verifier in the "
                f"agent image, and the reward file is first written after commands that can "
                f"fail and is never cleared. Harbor clears /logs/verifier before verification, "
                f"but a runner that executes test.sh in place without that cleanup keeps a "
                f"reward file planted by the agent after an early exit. Start test.sh with "
                f"`rm -f /logs/verifier/reward*` or a default 0."
            ),
            details,
        )

    # -- facts for the Python layer ----------------------------------------------------------

    def python_runner_facts(self) -> _RunnerFacts:
        """Return what the Python layer needs to know about how ``test.sh`` runs it."""
        python_runners = [
            inv for inv in self.runners if inv.pytest_args is not None or inv.python is not None
        ]
        scripts = {
            posixpath.basename(inv.python.target)
            for inv in self.invocations
            if inv.python is not None and inv.python.mode == "script"
        }
        if not python_runners:
            return _RunnerFacts(None, self.outer, scripts, {}, (), self.outer)
        agent_cwd = any(self._agent_cwd(inv) for inv in python_runners)
        runner_ids = {id(inv) for inv in python_runners}
        files: dict[str, list[Fraction | None]] = {}
        dirs: list[tuple[str, Fraction | None]] = []
        budgets: list[Fraction | None] = []
        for inv in self.invocations:
            is_runner = id(inv) in runner_ids
            # A script that is not a test runner (`python /tests/setup.py`) still runs under
            # its own wrapper, so its file gets that budget.
            if not is_runner and (inv.python is None or inv.python.mode != "script"):
                continue
            wraps = [u.seconds for u in inv.wrappers.timeouts if u.seconds is not None]
            wrap = min((w for w in wraps if w > 0), default=None)
            if wrap is None:
                budget = self.outer
            else:
                budget = wrap if self.outer is None else min(wrap, self.outer)
            if is_runner:
                budgets.append(budget)
            for target in self._runner_targets(inv):
                if target.endswith(".py"):
                    files.setdefault(target, []).append(budget)
                elif is_runner:
                    dirs.append((target, budget))
        known = [b for b in budgets if b is not None]
        tightest = min(known) if known else self.outer
        return _RunnerFacts(agent_cwd, tightest, scripts, files, tuple(dirs), tightest)

    @staticmethod
    def _runner_targets(inv: _Invocation) -> set[str]:
        """Absolute files and directories one Python runner covers. ``/`` means everything."""
        py = inv.python
        if inv.pytest_args is not None:
            positionals, ambiguous, _ = _pytest_paths(inv.pytest_args)
            raw_targets = [p.split("::", 1)[0] for p in positionals]
            if not raw_targets or ambiguous:
                raw_targets.append(".")
        elif py is not None and py.mode == "script":
            raw_targets = [py.target]
        else:
            return {"/"}
        targets: set[str] = set()
        for raw in raw_targets:
            resolved = resolve_paths(raw, inv.cwds)
            if not resolved or (UNKNOWN_CWD in inv.cwds and not raw.startswith("/")):
                return {"/"}
            targets.update(resolved)
        return targets


@dataclass(frozen=True, slots=True)
class _RunnerFacts:
    """How ``test.sh`` runs the Python verifier files.

    ``effective`` is the tightest budget of any Python runner. ``files`` and ``dirs`` map the
    absolute paths each runner was given to that runner's budget, where ``None`` is unbounded.
    """

    agent_cwd: bool | None
    effective: Fraction | None
    scripts: set[str]
    files: Mapping[str, Sequence[Fraction | None]]
    dirs: tuple[tuple[str, Fraction | None], ...]
    fallback: Fraction | None

    def budget_for(self, rel: str) -> Fraction | None:
        """Outer budget of the runner that executes ``rel``; the tightest one if several do."""
        path = "/" + rel
        covering = [*self.files.get(path, ())]
        covering.extend(budget for root, budget in self.dirs if _inside(path, (root,)))
        if not covering:
            return self.fallback
        known = [b for b in covering if b is not None]
        return min(known) if known else None


def _is_toolchain_entry(path: str) -> bool:
    name = posixpath.basename(path)
    if _TOOLCHAIN_NAME_RE.fullmatch(name) or _is_testish(name):
        return True
    return bool(_VENV_SEGMENTS & set(path.split("/")))


def _interpreted_script(inv: _Invocation) -> str | None:
    """Return the script file a shell or language interpreter is asked to run, if any."""
    if inv.python is not None:
        return inv.python.target if inv.python.mode == "script" else None
    if inv.name not in _SCRIPT_INTERPRETERS:
        return None
    for arg in inv.argv[1:]:
        if _INLINE_CODE_FLAG_RE.fullmatch(arg):
            return None
        if not arg.startswith("-"):
            return arg if is_known(arg) else None
    return None


# --------------------------------------------------------------------------------------------
# Dockerfile layer: oracle and test leaks
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Leak:
    image_path: str
    host_rel: str
    reason: str
    origin: tuple[int, int]
    removed: bool = False


class _BuildContext:
    """Files a Dockerfile can copy from its build context, after ``.dockerignore``."""

    def __init__(self, root: Path, dockerfile: Path) -> None:
        self.root = root
        self.files: list[str] = []
        self.dirs: set[str] = set()
        self.git_dirs: list[str] = []
        self.truncated = False
        rules = _load_dockerignore(root, dockerfile)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(dirpath)
            rel_dir = base.relative_to(root).as_posix()
            prefix = "" if rel_dir == "." else rel_dir + "/"
            kept: list[str] = []
            for name in sorted(dirnames):
                rel = prefix + name
                if _is_link(base / name):
                    continue
                if name == ".git":
                    if not (_ignored(rel, rules) or _ignored(rel + "/HEAD", rules)):
                        self.git_dirs.append(rel)
                    continue
                kept.append(name)
                self.dirs.add(rel)
            dirnames[:] = kept
            for name in sorted(filenames):
                rel = prefix + name
                if (base / name).is_symlink() or _ignored(rel, rules):
                    continue
                self.files.append(rel)
                if len(self.files) >= _MAX_CONTEXT_FILES:
                    self.truncated = True
                    return

    def _contents(self, directory: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        prefix = directory + "/" if directory else ""
        pairs = [(f, f[len(prefix) :]) for f in self.files if f.startswith(prefix)]
        gits = [(g, g[len(prefix) :]) for g in self.git_dirs if g.startswith(prefix)]
        return pairs, gits

    def match(self, source: str) -> tuple[list[tuple[str, str]], bool, list[tuple[str, str]]]:
        """Resolve one ``COPY`` source into (host path, path below the destination) pairs.

        Returns the file pairs, whether the source named a single file, and the same kind of
        pairs for ``.git`` directories the copy carries along.
        """
        norm = posixpath.normpath("/" + source).lstrip("/")
        if any(ch in norm for ch in "*?["):
            pattern = norm.split("/")
            pairs: list[tuple[str, str]] = []
            gits: list[tuple[str, str]] = []
            for entry in sorted(self.dirs | set(self.files) | set(self.git_dirs)):
                parts = entry.split("/")
                if len(parts) != len(pattern) or not all(
                    fnmatch.fnmatchcase(p, q) for p, q in zip(parts, pattern, strict=True)
                ):
                    continue
                if entry in self.git_dirs:
                    gits.append((entry, ""))
                elif entry in self.dirs:
                    sub_pairs, sub_gits = self._contents(entry)
                    pairs.extend(sub_pairs)
                    gits.extend(sub_gits)
                else:
                    pairs.append((entry, posixpath.basename(entry)))
            return pairs, False, gits
        if norm in self.git_dirs:
            return [], False, [(norm, "")]
        if norm and norm not in self.dirs:
            if norm in self.files:
                return [(norm, posixpath.basename(norm))], True, []
            return [], False, []
        pairs, gits = self._contents(norm)
        return pairs, False, gits


def _load_dockerignore(root: Path, dockerfile: Path) -> list[tuple[bool, tuple[str, ...]]]:
    candidates = (dockerfile.with_name(dockerfile.name + ".dockerignore"), root / ".dockerignore")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            text = _read_text(candidate)
        except (UnicodeDecodeError, OSError):
            return []
        rules: list[tuple[bool, tuple[str, ...]]] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negated = line.startswith("!")
            if negated:
                line = line[1:].strip()
            pattern = posixpath.normpath("/" + line).lstrip("/")
            if pattern:
                rules.append((negated, tuple(pattern.split("/"))))
        return rules
    return []


def _dockerignore_match(pattern: Sequence[str], parts: Sequence[str]) -> bool:
    """Whether a ``.dockerignore`` pattern matches a path or one of its parent directories.

    Matching is per path segment, with ``**`` standing for any number of segments.
    """
    size = len(pattern)

    def closure(states: set[int]) -> set[int]:
        todo = list(states)
        while todo:
            i = todo.pop()
            if i < size and pattern[i] == "**" and i + 1 not in states:
                states.add(i + 1)
                todo.append(i + 1)
        return states

    states = closure({0})
    for part in parts:
        advanced: set[int] = set()
        for i in states:
            if i >= size:
                continue
            if pattern[i] == "**":
                advanced.add(i)
            elif fnmatch.fnmatchcase(part, pattern[i]):
                advanced.add(i + 1)
        states = closure(advanced)
        if size in states:
            return True
        if not states:
            return False
    return False


def _ignored(rel: str, rules: Sequence[tuple[bool, tuple[str, ...]]]) -> bool:
    ignored = False
    parts = rel.split("/")
    for negated, pattern in rules:
        if _dockerignore_match(pattern, parts):
            ignored = not negated
    return ignored


def _sha256(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 16), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _walk_files(root: Path) -> list[Path]:
    out: list[Path] = []
    if not root.is_dir() or _is_link(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not _is_link(base / d))
        out.extend(base / name for name in sorted(filenames) if not (base / name).is_symlink())
    return out


_PRIMARY_VERIFIER_STEMS: frozenset[str] = frozenset(
    {
        "conftest",
        "check",
        "checks",
        "verify",
        "verifier",
        "grader",
        "grade",
        "evaluate",
        "evaluator",
        "score",
        "scorer",
    }
)
_ORACLE_STEM_SUBSTRINGS: tuple[str, ...] = (
    "oracle",
    "solution",
    "solve",
    "secret",
    "answer",
    "gold",
)


def _is_primary_verifier_script(path: Path) -> bool:
    name = path.name.lower()
    if name == "test.sh" or name.startswith("test_") or name.endswith("_test.py"):
        return True
    stem = path.stem.lower()
    if stem in _PRIMARY_VERIFIER_STEMS:
        return True
    return any(tok in stem for tok in _ORACLE_STEM_SUBSTRINGS)


def _oracle_index(
    task_dir: Path,
    context_dir: Path | None = None,
) -> dict[int, dict[str, tuple[str, bool]]]:
    """Map file size -> sha256 -> (task-relative path, is_starter_mirror) for oracles and tests.

    Dependency manifests and untouched starter modules mirrored across ``environment/`` and
    ``solution/`` (when ``solution/`` modifies other files) are excluded. Non-test helper modules
    under ``tests/`` are tagged ``is_starter_mirror=True`` so they only flag when placed under
    ``tests/``/``solution/`` in the context, renamed, or deleted via ``RUN rm``.
    """
    sol_candidates = [
        p
        for p in _walk_files(task_dir / "solution")
        if p.name.lower() not in _ORACLE_SKIP_NAMES
        and not (p.name.lower().startswith("requirements") and p.suffix == ".txt")
    ]

    env_name_digests: set[tuple[str, str]] = set()
    if context_dir is not None and context_dir != task_dir:
        for ep in _walk_files(context_dir):
            try:
                esize = ep.stat().st_size
            except OSError:
                continue
            if esize < _MIN_IDENTICAL_BYTES:
                continue
            edigest = _sha256(ep)
            if edigest is not None:
                env_name_digests.add((ep.name, edigest))

    sol_entries: list[tuple[Path, int, str, bool]] = []
    for sp in sol_candidates:
        try:
            ssize = sp.stat().st_size
        except OSError:
            continue
        if ssize < _MIN_IDENTICAL_BYTES:
            continue
        sdigest = _sha256(sp)
        if sdigest is None:
            continue
        always_oracle = sp.name == "solve.sh" or any(
            tok in sp.stem.lower() for tok in _ORACLE_STEM_SUBSTRINGS
        )
        sol_entries.append((sp, ssize, sdigest, always_oracle))

    has_unshipped_edits = bool(env_name_digests) and any(
        (sp.name, sdigest) not in env_name_digests for sp, _, sdigest, _ in sol_entries
    )

    index: dict[int, dict[str, tuple[str, bool]]] = {}
    for sp, ssize, sdigest, always_oracle in sol_entries:
        if not always_oracle and has_unshipped_edits and (sp.name, sdigest) in env_name_digests:
            continue
        rel_str = sp.relative_to(task_dir).as_posix()
        index.setdefault(ssize, {}).setdefault(sdigest, (rel_str, False))

    for tp in _walk_files(task_dir / "tests"):
        if tp.suffix != ".py" and tp.name != "test.sh":
            continue
        try:
            tsize = tp.stat().st_size
        except OSError:
            continue
        if tsize < _MIN_IDENTICAL_BYTES:
            continue
        tdigest = _sha256(tp)
        if tdigest is None:
            continue
        rel_str = tp.relative_to(task_dir).as_posix()
        mirror = not _is_primary_verifier_script(tp)
        bucket = index.setdefault(tsize, {})
        existing = bucket.get(tdigest)
        if existing is None or (existing[1] and not mirror):
            bucket[tdigest] = (rel_str, mirror)
    return index


def _clause_tokens(clause: str) -> list[str]:
    try:
        tokens = shlex.split(clause)
    except ValueError:
        tokens = clause.split()
    while tokens and tokens[0] in _RM_PREFIX_WORDS:
        tokens = tokens[1:]
    return tokens


def _rm_targets(
    command: str,
    workdir: str | None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Absolute paths (possibly globs) that ``rm`` deletes in a ``RUN`` command.

    Follows ``cd`` between clauses and expands variables set by earlier ``ENV`` instructions.
    """
    if len(command) > _MAX_RUN_CHARS:
        return []
    scope: dict[str, str | None] = dict(env or {})
    targets: list[str] = []
    cwd = workdir or "/"
    for clause in _CLAUSE_SPLIT_RE.split(command):
        tokens = _clause_tokens(clause)
        expanded: list[str] = []
        for token in tokens:
            names = re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", token)
            if names and all(name in scope for name in names):
                token = expand_vars(token, scope)[0]
            expanded.append(token)
        if not expanded:
            continue
        name = posixpath.basename(expanded[0])
        if name == "cd" and len(expanded) > 1 and "$" not in expanded[1]:
            cwd = posixpath.normpath(posixpath.join(cwd, expanded[1]))
            continue
        if name not in {"rm", "unlink", "rmdir"}:
            continue
        for token in expanded[1:]:
            if not token.startswith("-") and "$" not in token:
                targets.append(posixpath.normpath(posixpath.join(cwd, token)))
    return targets


def _rm_covers(target: str, path: str) -> bool:
    """Whether deleting ``target`` (a path or per-segment glob) removes ``path``."""
    target = target.rstrip("/") or "/"
    if not any(ch in target for ch in "*?["):
        return target == "/" or path == target or path.startswith(target + "/")
    pattern = target.split("/")
    parts = path.split("/")
    return len(parts) >= len(pattern) and all(
        fnmatch.fnmatchcase(p, q) for p, q in zip(parts, pattern, strict=False)
    )


def _git_action(clause: str) -> str | None:
    """Classify a ``RUN`` clause as a full-history ``clone``, a ``checkout``, or neither."""
    tokens = clause.split()
    if "git" not in tokens:
        return None
    rest = tokens[tokens.index("git") + 1 :]
    if "clone" in rest:
        shallow = "--depth=1" in rest or any(
            a == "--depth" and b == "1" for a, b in itertools.pairwise(rest)
        )
        return None if shallow else "clone"
    if "checkout" in rest or "switch" in rest or ("reset" in rest and "--hard" in rest):
        return "checkout"
    return None


def _dockerfile_leaks(bundle: _Bundle) -> tuple[list[TaskFinding], bool]:
    """Find oracle, test and git-history files copied into the agent image."""
    ctx = bundle.context
    model = bundle.agent_model
    context_dir = ctx.agent_build_context
    if model is None or not model.stages or ctx.agent_dockerfile is None or context_dir is None:
        return [], False
    task_dir = ctx.task_dir
    label = ctx.agent_dockerfile.relative_to(task_dir).as_posix()
    context_is_task = context_dir == task_dir
    host_prefix = "" if context_is_task else "environment/"
    build = _BuildContext(context_dir, ctx.agent_dockerfile)
    oracle: dict[int, dict[str, tuple[str, bool]]] | None = None

    def classify(rel: str) -> tuple[str, bool] | None:
        nonlocal oracle
        if context_is_task:
            if rel.startswith("tests/"):
                return ("tests", False)
            if rel.startswith("solution/"):
                return ("solution", False)
            if rel in {"solve.sh", "test.sh"}:
                return ("root_script", False)
        path = context_dir / rel
        try:
            size = path.stat().st_size
        except OSError:
            return None
        if size < _MIN_IDENTICAL_BYTES:
            return None
        if oracle is None:
            oracle = _oracle_index(task_dir, context_dir)
        bucket = oracle.get(size)
        if not bucket:
            return None
        digest = _sha256(path)
        hit = bucket.get(digest) if digest is not None else None
        if hit is None:
            return None
        match, is_mirror = hit
        if match == host_prefix + rel:
            return None
        if is_mirror and (
            rel.startswith(("tests/", "solution/"))
            or posixpath.basename(rel) != posixpath.basename(match)
        ):
            is_mirror = False
        return (f"identical to {match}", is_mirror)

    final = len(model.stages) - 1
    reachable = model.reachable()
    live: dict[int, list[_Leak]] = {}
    origins: dict[tuple[int, int], CopyOp] = {}

    for stage in model.stages:
        if stage.index not in reachable:
            continue
        current: list[_Leak] = []
        if stage.parent is not None:
            current = [
                _Leak(x.image_path, x.host_rel, x.reason, x.origin, x.removed)
                for x in live.get(stage.parent, [])
            ]
        for op in stage.ops:
            if isinstance(op, RunOp):
                targets = _rm_targets(op.command, op.workdir, op.env)
                for leak in current:
                    if not leak.removed and any(_rm_covers(t, leak.image_path) for t in targets):
                        leak.removed = True
                continue
            if op.from_ref is not None:
                source_stage = model.resolve_stage(op.from_ref, stage.index)
                if source_stage is None:
                    continue
                source_workdir = model.stages[source_stage].final_workdir or "/"
                for src in op.sources:
                    src_abs = posixpath.normpath(posixpath.join(source_workdir, src))
                    for leak in live.get(source_stage, []):
                        if leak.removed:
                            continue
                        if not _rm_covers(src_abs, leak.image_path):
                            continue
                        name = posixpath.basename(leak.image_path)
                        if any(ch in src_abs for ch in "*?["):
                            dest = posixpath.join(op.dest, name)
                        elif leak.image_path == src_abs:
                            dest = posixpath.join(op.dest, name) if op.dest_is_dir else op.dest
                        else:
                            tail = posixpath.relpath(leak.image_path, src_abs)
                            dest = posixpath.join(op.dest, tail)
                        current.append(_Leak(dest, leak.host_rel, leak.reason, leak.origin))
                continue
            origin = (stage.index, op.line)
            for src in op.sources:
                if "://" in src:
                    continue
                pairs, single_file, gits = build.match(src)
                for rel, below in pairs:
                    classified = classify(rel)
                    if classified is None:
                        continue
                    reason, mirror_only_if_removed = classified
                    if single_file and not op.dest_is_dir:
                        image_path = op.dest
                    else:
                        image_path = posixpath.join(op.dest, below)
                    tag_reason = f"mirror:{reason}" if mirror_only_if_removed else reason
                    current.append(_Leak(image_path, host_prefix + rel, tag_reason, origin))
                    origins[origin] = op
                for git_dir, below in gits:
                    image_path = posixpath.normpath(posixpath.join(op.dest, below))
                    current.append(_Leak(image_path, git_dir, "git_history", origin))
                    origins[origin] = op
        live[stage.index] = current

    findings: list[TaskFinding] = []
    final_live = live.get(final, [])
    all_leaks = [leak for stage_leaks in live.values() for leak in stage_leaks]
    for origin in sorted(origins):
        op = origins[origin]
        stage = model.stages[origin[0]]
        raw_mine = [x for x in all_leaks if x.origin == origin]
        raw_final = [x for x in final_live if x.origin == origin and x.reason != "git_history"]

        def _keep_leak(item: _Leak, final_items: list[_Leak] = raw_final) -> bool:
            if not item.reason.startswith("mirror:"):
                return True
            # Starter mirrors in tests/ are only leaks if a later RUN deleted them in the image.
            return any(f.host_rel == item.host_rel and f.removed for f in final_items)

        mine = [
            _Leak(
                x.image_path,
                x.host_rel,
                x.reason.removeprefix("mirror:"),
                x.origin,
                x.removed,
            )
            for x in raw_mine
            if _keep_leak(x)
        ]
        in_final = [
            _Leak(
                x.image_path,
                x.host_rel,
                x.reason.removeprefix("mirror:"),
                x.origin,
                x.removed,
            )
            for x in raw_final
            if _keep_leak(x)
        ]
        oracle_files = sorted({x.host_rel for x in mine if x.reason != "git_history"})
        if oracle_files:
            reasons = sorted({x.reason for x in mine if x.reason != "git_history"})
            if any(not x.removed for x in in_final):
                severity: FindingSeverity = "ERROR"
                exposure = "final_image"
                tail = "the agent can read them in the final image"
            elif in_final:
                severity = "WARNING"
                exposure = "layer_history"
                tail = "a later RUN deletes them, but the earlier layer still holds them"
            else:
                severity = "WARNING"
                exposure = "builder_stage"
                tail = (
                    f"stage {stage.label!r} feeds the final image; confirm no derived "
                    f"artifact reaches it"
                )
            shown = ", ".join(oracle_files[:3]) + (" ..." if len(oracle_files) > 3 else "")
            findings.append(
                TaskFinding(
                    kind="DOCKERFILE_ORACLE_OR_TEST_LEAK",
                    severity=severity,
                    file=label,
                    line=op.line,
                    message=(
                        f"{op.keyword} {' '.join(op.sources)} copies {len(oracle_files)} "
                        f"solution or verifier file(s) into the agent image ({shown}); {tail}."
                    ),
                    details={
                        "end_line": op.end_line,
                        "stage": stage.label,
                        "sources": list(op.sources),
                        "exposure": exposure,
                        "reasons": reasons,
                        "leaked_files": oracle_files[:_MAX_LISTED_FILES],
                        "leaked_count": len(oracle_files),
                    },
                )
            )
        git_live = [x for x in final_live if x.origin == origin and x.reason == "git_history"]
        if any(not x.removed for x in git_live):
            findings.append(
                TaskFinding(
                    kind="DOCKERFILE_ORACLE_OR_TEST_LEAK",
                    severity="WARNING",
                    file=label,
                    line=op.line,
                    message=(
                        f"{op.keyword} {' '.join(op.sources)} copies a .git directory into the "
                        f"agent image; commits newer than the task state stay readable unless "
                        f".git is removed."
                    ),
                    details={
                        "end_line": op.end_line,
                        "stage": stage.label,
                        "exposure": "git_history",
                        "git_dirs": sorted({x.host_rel for x in git_live}),
                    },
                )
            )

    clone: RunOp | None = None
    checked_out = False
    for index in model.ancestry(final):
        for op in model.stages[index].ops:
            if not isinstance(op, RunOp):
                continue
            if len(op.command) > _MAX_RUN_CHARS:
                continue
            for clause in _CLAUSE_SPLIT_RE.split(op.command):
                action = _git_action(clause)
                if action == "clone":
                    clone, checked_out = op, False
                elif clone is not None and action == "checkout":
                    checked_out = True
                elif clone is not None and any(
                    t.rstrip("/").endswith(".git") for t in _rm_targets(clause, op.workdir)
                ):
                    clone, checked_out = None, False
    if clone is not None and checked_out:
        findings.append(
            TaskFinding(
                kind="DOCKERFILE_ORACLE_OR_TEST_LEAK",
                severity="WARNING",
                file=label,
                line=clone.line,
                message=(
                    "RUN clones a repository with full history and checks out another "
                    "revision without removing .git; later commits (including a fix) stay "
                    "readable in the agent image."
                ),
                details={"end_line": clone.end_line, "exposure": "git_history"},
            )
        )
    return findings, build.truncated


# --------------------------------------------------------------------------------------------
# Environment secrets
# --------------------------------------------------------------------------------------------


def _is_placeholder(value: str) -> bool:
    """Whether a value is an obvious stand-in such as ``dummy``, ``changeme`` or ``<your-key>``."""
    if "$" in value:
        return False
    tokens = _tokens(value.strip().strip("'\""))
    return all(
        t in _PLACEHOLDER_WORDS or t in _GENERIC_VALUE_WORDS or set(t) <= {"x"} for t in tokens
    )


def _toml_key_line(text: str | None, section: str, key: str) -> int:
    if text is None:
        return 0
    current = ""
    key_re = re.compile(r"\s*[\"']?" + re.escape(key) + r"[\"']?\s*=")
    parent = section.rsplit(".", 1)[0]
    fallback = 0
    for lineno, line in enumerate(text.split("\n"), start=1):
        stripped = line.split("#", 1)[0].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped.strip("[]").replace(" ", "").replace('"', "")
            continue
        if current == section and key_re.match(line):
            return lineno
        if current == parent and key in line and not fallback:
            fallback = lineno
    return fallback


def _verifier_env_reads(py_sources: Mapping[str, str], shell_text: str | None) -> set[str]:
    names: set[str] = set()
    for source in py_sources.values():
        names.update(_PY_ENV_READ_RE.findall(source))
    if shell_text is not None:
        names.update(_SH_ENV_READ_RE.findall(shell_text))
    return names


def _env_secret_findings(
    bundle: _Bundle,
    py_sources: Mapping[str, str],
    shell_text: str | None,
) -> list[TaskFinding]:
    ctx = bundle.context
    verifier_keys = set(ctx.verifier_env_keys)
    reads = _verifier_env_reads(py_sources, shell_text)
    # (name, value, source label, file, line, end_line, name rules apply)
    entries: list[tuple[str, str, str, str, int, int, bool]] = []

    model = bundle.agent_model
    if model is not None and model.stages and ctx.agent_dockerfile is not None:
        label = ctx.agent_dockerfile.relative_to(ctx.task_dir).as_posix()
        effective: dict[str, tuple[str, int, int]] = {}
        for index in model.ancestry(len(model.stages) - 1):
            for item in model.stages[index].env_sets:
                effective[item.name] = (item.value, item.line, item.end_line)
        for name, (value, line, end_line) in effective.items():
            entries.append((name, value, "Dockerfile ENV", label, line, end_line, True))
        args = list(model.global_args)
        for index in model.ancestry(len(model.stages) - 1):
            args.extend(model.stages[index].arg_sets)
        for arg in args:
            if not arg.build_arg:
                entries.append(
                    (arg.name, arg.value, "Dockerfile ARG", label, arg.line, arg.end_line, False)
                )

    for name, value in ctx.agent_env_map.items():
        table_name = "environment.env"
        line = _toml_key_line(bundle.manifest_text, table_name, name)
        if not line:
            agent_line = _toml_key_line(bundle.manifest_text, "agent.env", name)
            if agent_line:
                table_name, line = "agent.env", agent_line
        entries.append((name, value, f"task.toml [{table_name}]", "task.toml", line, line, True))

    findings: list[TaskFinding] = []
    seen: set[tuple[str, str, int]] = set()
    for name, value, source, file, line, end_line, by_name in entries:
        stripped = value.strip()
        if not stripped or stripped.startswith("/") or _is_placeholder(stripped):
            continue
        reasons: list[str] = []
        if by_name and not _TRIVIAL_VALUE_RE.fullmatch(stripped):
            routine = name.upper().startswith(_ROUTINE_ENV_PREFIXES) and not _is_secret_name(name)
            if name in verifier_keys and not routine:
                reasons.append("the same variable is set in [verifier.env]")
            if name in _KNOWN_CREDENTIAL_NAMES:
                reasons.append("the name is a known LLM or judge credential")
            if name in reads and _is_secret_name(name):
                reasons.append("the verifier reads this credential-like variable")
        if _LIVE_TOKEN_RE.search(stripped):
            reasons.append("the value matches a live token format")
        key = (name, file, line)
        if not reasons or key in seen:
            continue
        seen.add(key)
        findings.append(
            TaskFinding(
                kind="ENV_SECRET_EXPOSED_TO_AGENT",
                severity="ERROR",
                file=file,
                line=line,
                message=(
                    f"{source} exposes {name} to the agent: {'; '.join(reasons)}. Keep verifier "
                    f"credentials in [verifier.env] only."
                ),
                details={
                    "end_line": end_line,
                    "variable": name,
                    "source": source,
                    "reasons": reasons,
                },
            )
        )
    return findings


# --------------------------------------------------------------------------------------------
# Python layer
# --------------------------------------------------------------------------------------------


def _script_names_in(node: ast.AST, variables: Mapping[str, set[str]]) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value.endswith(".py"):
                names.add(posixpath.basename(sub.value.replace("\\", "/")))
        elif isinstance(sub, ast.Name):
            names.update(variables.get(sub.id, ()))
    return names


def _spawned_scripts(tree: ast.Module) -> set[str]:
    """Return basenames of ``.py`` files this module passes to a subprocess call."""
    variables: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                found = _script_names_in(node.value, {})
                if found:
                    variables.setdefault(target.id, set()).update(found)
    spawned: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        leaf = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if leaf not in _SUBPROCESS_SPAWNERS:
            continue
        command: ast.expr | None = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg == "args":
                command = kw.value
        if command is not None:
            spawned.update(_script_names_in(command, variables))
    return spawned


def _is_test_module_name(name: str) -> bool:
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


# --------------------------------------------------------------------------------------------
# Audit entry points
# --------------------------------------------------------------------------------------------


def audit_task_bundle(
    task_dir: Path | str,
    *,
    candidate_modules: Sequence[str] = DEFAULT_CANDIDATE_MODULES,
    outer_timeout_s: float | None = None,
    ignore_rules: Sequence[str] = (),
    task_name: str | None = None,
) -> TaskAuditReport:
    """Audit one task bundle across its manifest, Dockerfiles, ``test.sh`` and Python verifier.

    ``outer_timeout_s`` overrides ``[verifier].timeout_sec`` from ``task.toml``.
    """
    root = Path(task_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"task directory does not exist: {root}")
    _check_outer_timeout(outer_timeout_s)
    ignored = normalize_rule_ids(ignore_rules)

    bundle = _load_bundle(root)
    ctx = bundle.context
    findings = list(bundle.findings)
    coverage = bundle.coverage
    layer_files = (root / "task.toml", ctx.agent_dockerfile, ctx.verifier_dockerfile)
    files_scanned = sum(1 for p in layer_files if p is not None and p.is_file())

    outer_value = outer_timeout_s if outer_timeout_s is not None else ctx.verifier_timeout_sec
    outer = None if outer_value is None else Fraction(str(outer_value))

    # Shell layer
    shell_text: str | None = None
    shell_rules: _ShellRules | None = None
    shell_path = root / "tests" / "test.sh"
    if shell_path.is_file():
        files_scanned += 1
        try:
            shell_text = _read_text(shell_path)
        except (UnicodeDecodeError, OSError) as exc:
            findings.append(_unparseable("tests/test.sh", exc))
            coverage["shell"] = "partial"
    elif shell_path.exists() or _is_link(shell_path):
        findings.append(_not_a_file("tests/test.sh"))
        coverage["shell"] = "partial"
    if shell_text is not None:
        try:
            analysis = analyze_shell(
                shell_text,
                initial_cwd=ctx.verifier_initial_workdir,
                initial_env=bundle.verifier_env,
                script_path=f"{_TESTS_DIR}/test.sh",
            )
            rules = _ShellRules(ctx, analysis, outer, _agent_image_logs_line(bundle.agent_model))
            shell_findings = rules.run()
        except _AUDIT_ERRORS as exc:
            findings.append(_unparseable("tests/test.sh", exc))
            coverage["shell"] = "partial"
        else:
            shell_rules = rules
            coverage["shell"] = "partial" if analysis.partial else "complete"
            suppress = parse_inline_suppressions(shell_text, syntax="shell")
            findings.extend(_apply_inline(shell_findings, suppress))

    # Dockerfile layer
    leak_findings: list[TaskFinding] = []
    try:
        leak_findings, truncated = _dockerfile_leaks(bundle)
    except _AUDIT_ERRORS as exc:
        truncated = True
        if ctx.agent_dockerfile is not None:
            label = ctx.agent_dockerfile.relative_to(root).as_posix()
            findings.append(_unparseable(label, exc))
    if truncated:
        coverage["dockerfile"] = "partial"
    docker_suppress = (
        parse_inline_suppressions(bundle.agent_text, syntax="dockerfile")
        if bundle.agent_text is not None
        else InlineSuppressions()
    )
    findings.extend(_apply_inline(leak_findings, docker_suppress))

    # Python layer
    py_sources: dict[str, str] = {}
    py_trees: dict[str, ast.Module] = {}
    py_files = [p for p in _walk_files(root / "tests") if p.suffix == ".py"]
    if py_files:
        coverage["python_grader"] = "complete"
    elif not shell_path.is_file():
        findings.append(
            TaskFinding(
                kind="UNPARSEABLE_VERIFIER_ARTIFACT",
                severity="ERROR",
                file="tests",
                line=0,
                message=(
                    "The task bundle has no verifier scripts under tests/: neither "
                    "tests/test.sh nor tests/**/*.py exists, so nothing was audited."
                ),
                details={"error": "NoVerifierScripts"},
            )
        )
    for path in py_files:
        rel = path.relative_to(root).as_posix()
        files_scanned += 1
        try:
            source = _read_text(path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                py_trees[rel] = ast.parse(source, filename=rel)
            py_sources[rel] = source
        except _AUDIT_ERRORS as exc:
            findings.append(_unparseable(rel, exc))
            coverage["python_grader"] = "partial"

    facts = _RunnerFacts(None, outer, set(), {}, (), outer)
    if shell_rules is not None:
        facts = shell_rules.python_runner_facts()
    agent_cwd = facts.agent_cwd
    effective = facts.effective
    executed_scripts = facts.scripts
    if agent_cwd is None:
        agent_cwd = _inside(ctx.verifier_initial_workdir, ctx.agent_writable_roots)

    spawned_by = {rel: _spawned_scripts(tree) for rel, tree in py_trees.items()}
    workers: set[str] = set()
    for rel in py_sources:
        name = posixpath.basename(rel)
        if _is_test_module_name(name) or name in executed_scripts:
            continue
        if any(name in spawned for other, spawned in spawned_by.items() if other != rel):
            workers.add(rel)

    local_modules = {posixpath.basename(rel)[:-3] for rel in py_sources if rel.count("/") == 1}
    local_modules.update(
        rel.split("/")[1]
        for rel in py_sources
        if rel.count("/") == 2 and rel.endswith("/__init__.py")
    )
    modules = tuple(m for m in candidate_modules if m.strip() and m.strip() not in local_modules)
    effective_seconds = None if effective is None else float(effective)

    for rel, source in py_sources.items():
        extra: tuple[str, ...] = ()
        if rel in workers:
            extra = ("IN_PROCESS_SOLVER_IMPORT", "SYS_PATH_AGENT_INSERTION")
        # Each file is checked against the runner that executes it, so a generous timeout on
        # one runner never hides an overflow under another.
        budget = facts.budget_for(rel)
        try:
            harness = audit_grader_source(
                source,
                filename=rel,
                candidate_modules=modules,
                outer_timeout_s=None if budget is None else float(budget),
                agent_roots=ctx.agent_writable_roots,
                verifier_cwd_is_agent_root=agent_cwd,
                ignore_rules=extra,
            )
        except _AUDIT_ERRORS as exc:
            findings.append(_unparseable(rel, exc))
            coverage["python_grader"] = "partial"
            continue
        for f in harness:
            findings.append(
                TaskFinding(
                    kind=f.kind,
                    severity=f.severity,
                    file=rel,
                    line=f.line,
                    message=f.message,
                    details=dict(f.details),
                )
            )

    # Environment secrets (manifest + agent Dockerfile, cross-checked against the verifier)
    secret_findings = _env_secret_findings(bundle, py_sources, shell_text)
    findings.extend(_apply_inline(secret_findings, docker_suppress, exempt_file="task.toml"))

    secrets = sorted(bundle.sensitive, key=len, reverse=True)
    kept = [
        TaskFinding(
            f.kind,
            f.severity,
            f.file,
            f.line,
            _scrub(f.message, secrets),
            _scrub(f.details, secrets),
        )
        for f in findings
        if f.kind not in ignored
    ]
    kept.sort(key=lambda f: (_FILE_RANK.get(f.file, 4), f.file, f.line, f.kind))
    return TaskAuditReport(
        task=task_name if task_name is not None else root.resolve().name,
        context=ctx,
        effective_outer_timeout_s=effective_seconds,
        coverage=coverage,
        files_scanned=files_scanned,
        findings=tuple(kept),
    )


def _scrub(value: Any, secrets: Sequence[str] = ()) -> Any:
    """Replace token-shaped substrings and known credential values in finding text."""
    if isinstance(value, str):
        value = _TOKEN_SCRUB_RE.sub("***", value)
        for secret in secrets:
            value = value.replace(secret, "***")
        return value
    if isinstance(value, dict):
        return {k: _scrub(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v, secrets) for v in value]
    return value


def _apply_inline(
    findings: Iterable[TaskFinding],
    suppress: InlineSuppressions,
    *,
    exempt_file: str | None = None,
) -> list[TaskFinding]:
    """Drop findings silenced by an inline comment in the file they were reported in."""
    out: list[TaskFinding] = []
    for finding in findings:
        end_line = finding.details.get("end_line")
        if finding.file != exempt_file and suppress.suppresses(
            finding.kind, finding.line, end_line if isinstance(end_line, int) else None
        ):
            continue
        out.append(finding)
    return out


def audit_task_dataset(
    target: Path | str,
    *,
    dataset_mode: bool = False,
    candidate_modules: Sequence[str] = DEFAULT_CANDIDATE_MODULES,
    outer_timeout_s: float | None = None,
    ignore_rules: Sequence[str] = (),
) -> TaskDatasetReport:
    """Discover task bundles under ``target`` and audit each one.

    A task whose files cannot be read or parsed reports ``UNPARSEABLE_VERIFIER_ARTIFACT`` and
    the remaining tasks are still audited.
    """
    root = Path(target)
    _check_outer_timeout(outer_timeout_s)
    task_dirs = discover_task_dirs(root, dataset_mode=dataset_mode)
    reports: list[TaskAuditReport] = []
    for task_dir in task_dirs:
        rel = task_dir.relative_to(root).as_posix()
        name = task_dir.resolve().name if rel in {"", "."} else rel
        try:
            report = audit_task_bundle(
                task_dir,
                candidate_modules=candidate_modules,
                outer_timeout_s=outer_timeout_s,
                ignore_rules=ignore_rules,
                task_name=name,
            )
        except _AUDIT_ERRORS as exc:
            report = _failed_report(task_dir, name, exc, ignore_rules)
        reports.append(report)
    return TaskDatasetReport(target=root.as_posix(), tasks=tuple(reports))


def _check_outer_timeout(outer_timeout_s: float | None) -> None:
    if outer_timeout_s is not None and not (0.0 < outer_timeout_s <= 1e9):
        raise ValueError("outer_timeout_s must be positive and finite when specified")


def _failed_report(
    task_dir: Path,
    name: str,
    exc: BaseException,
    ignore_rules: Sequence[str],
) -> TaskAuditReport:
    """Report a task that could not be audited at all, so a batch keeps going."""
    reason = type(exc).__name__
    finding = TaskFinding(
        kind="UNPARSEABLE_VERIFIER_ARTIFACT",
        severity="ERROR",
        file=".",
        line=0,
        message=f"The task could not be audited ({reason}); its files were skipped.",
        details={"error": reason},
    )
    context = TaskContext(
        task_dir=task_dir,
        verifier_mode="shared",
        verifier_timeout_sec=None,
        artifacts=(),
        agent_env_map={},
        verifier_env_keys=(),
        agent_dockerfile=None,
        agent_build_context=None,
        verifier_dockerfile=None,
        agent_final_workdir=None,
        verifier_final_workdir=None,
        agent_writable_roots=("/app", "/workspace"),
        verifier_initial_workdir="/",
    )
    skipped = finding.kind in normalize_rule_ids(ignore_rules)
    coverage: dict[str, CoverageLevel] = dict.fromkeys(
        ("manifest", "dockerfile", "shell", "python_grader"), "partial"
    )
    return TaskAuditReport(
        task=name,
        context=context,
        effective_outer_timeout_s=None,
        coverage=coverage,
        files_scanned=0,
        findings=() if skipped else (finding,),
    )
