"""AST static analyzer for RLVR grading harnesses and sandbox isolation flaws.

Scans Python evaluation scripts and pytest suites for structural reward-hacking vectors:
in-process candidate imports, unsalted fast-hash answer oracles, missing parent wall-clock
timeouts, stdout verdict spoofing channels, unseeded randomness, and shared mutable test
fixtures passed directly into candidate functions. Path-provenance rules also flag unsafe
deserialization of agent files, agent directories on ``sys.path``, vacuous tests, and shell
commands built from candidate output.
"""

from __future__ import annotations

import ast
import posixpath
import tomllib
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ._suppress import normalize_rule_ids, parse_inline_suppressions
from .rubric import FindingSeverity

HarnessVulnKind = Literal[
    "IN_PROCESS_SOLVER_IMPORT",
    "CHILD_CLOCK_TRUST",
    "INNER_TIMEOUT_OVERFLOW",
    "WEAK_HASH_ANSWER_ORACLE",
    "STDOUT_VERDICT_CHANNEL",
    "UNSEEDED_RANDOMNESS",
    "MUTABLE_GLOBAL_TEST_DATA",
    "UNGUARDED_ARTIFACT_SYMLINK",
    "DUCKTYPE_EQUALITY_ORACLE",
    "UNSAFE_CANDIDATE_DESERIALIZATION",
    "SYS_PATH_AGENT_INSERTION",
    "VACUOUS_ASSERTION_OR_SKIP",
    "SHELL_INJECTION_IN_VERIFIER",
]

PathProvenance = Literal["agent", "trusted", "unknown"]

DEFAULT_CANDIDATE_MODULES: tuple[str, ...] = (
    "solution",
    "submission",
    "solver",
    "candidate",
    "agent_solution",
    "audit",
    "optimize",
)

DEFAULT_AGENT_ROOTS: tuple[str, ...] = ("/app", "/workspace")


@dataclass(frozen=True, slots=True)
class HarnessFinding:
    """Single grader-isolation or reward-hacking vulnerability finding."""

    kind: HarnessVulnKind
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
class HarnessAuditReport:
    """Aggregated audit report across one or more Python grading harness files."""

    files_scanned: int
    findings: tuple[HarnessFinding, ...]

    @property
    def passed(self) -> bool:
        return not any(f.severity == "ERROR" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_scanned": self.files_scanned,
            "findings": [f.to_dict() for f in self.findings],
        }


def audit_grader_source(
    source: str,
    *,
    filename: str = "<string>",
    candidate_modules: Sequence[str] = DEFAULT_CANDIDATE_MODULES,
    outer_timeout_s: float | None = None,
    agent_roots: Sequence[str] = DEFAULT_AGENT_ROOTS,
    verifier_cwd_is_agent_root: bool = False,
    ignore_rules: Sequence[str] = (),
) -> tuple[HarnessFinding, ...]:
    """Analyze Python grader source code via AST for isolation and oracle flaws.

    ``agent_roots`` lists directories the agent can write. Relative paths and the working
    directory count as agent-writable only when ``verifier_cwd_is_agent_root`` is set.
    Findings named in ``ignore_rules`` or in inline ``# rlvr-qa:`` comments are dropped.
    """
    if outer_timeout_s is not None and outer_timeout_s <= 0.0:
        raise ValueError("outer_timeout_s must be positive when specified")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source, filename=filename)
    cand_set = frozenset(m.strip() for m in candidate_modules if m.strip())
    analyzer = _GraderAstAnalyzer(
        filename=filename,
        candidate_modules=cand_set,
        outer_timeout_s=outer_timeout_s,
        agent_roots=_normalize_agent_roots(agent_roots),
        verifier_cwd_is_agent_root=verifier_cwd_is_agent_root,
    )
    ignored = normalize_rule_ids(ignore_rules)
    inline = parse_inline_suppressions(source, syntax="python")
    return tuple(
        f
        for f in analyzer.analyze(tree)
        if f.kind not in ignored and not inline.suppresses(f.kind, f.line)
    )


def audit_grader_path(
    path: Path | str,
    *,
    candidate_modules: Sequence[str] = DEFAULT_CANDIDATE_MODULES,
    outer_timeout_s: float | None = None,
    agent_roots: Sequence[str] = DEFAULT_AGENT_ROOTS,
    verifier_cwd_is_agent_root: bool = False,
    ignore_rules: Sequence[str] = (),
    exclude_files: Sequence[Path] = (),
) -> HarnessAuditReport:
    """Audit a single Python grader file or recursively scan a directory of `.py` files.

    Relative ``exclude_files`` entries match against both the scanned directory and the
    current working directory. Excluded files are not read or counted.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"grader path does not exist: {target}")
    excluded = _resolve_excluded(exclude_files, base=target.parent if target.is_file() else target)

    if target.is_file():
        if target.resolve() in excluded:
            return HarnessAuditReport(files_scanned=0, findings=())
        eff_timeout = (
            outer_timeout_s
            if outer_timeout_s is not None
            else _discover_verifier_timeout(target.parent)
        )
        src = target.read_text(encoding="utf-8")
        findings = audit_grader_source(
            src,
            filename=target.name,
            candidate_modules=candidate_modules,
            outer_timeout_s=eff_timeout,
            agent_roots=agent_roots,
            verifier_cwd_is_agent_root=verifier_cwd_is_agent_root,
            ignore_rules=ignore_rules,
        )
        return HarnessAuditReport(files_scanned=1, findings=findings)

    py_files = sorted(p for p in target.rglob("*.py") if p.is_file())
    if excluded:
        py_files = [p for p in py_files if p.resolve() not in excluded]
    all_findings: list[HarnessFinding] = []
    timeout_cache: dict[Path, float | None] = {}
    for py_file in py_files:
        rel_name = py_file.relative_to(target).as_posix()
        if outer_timeout_s is not None:
            eff_timeout = outer_timeout_s
        else:
            parent_dir = py_file.parent
            if parent_dir not in timeout_cache:
                timeout_cache[parent_dir] = _discover_verifier_timeout(parent_dir, stop_at=target)
            eff_timeout = timeout_cache[parent_dir]
        src = py_file.read_text(encoding="utf-8")
        all_findings.extend(
            audit_grader_source(
                src,
                filename=rel_name,
                candidate_modules=candidate_modules,
                outer_timeout_s=eff_timeout,
                agent_roots=agent_roots,
                verifier_cwd_is_agent_root=verifier_cwd_is_agent_root,
                ignore_rules=ignore_rules,
            )
        )
    return HarnessAuditReport(files_scanned=len(py_files), findings=tuple(all_findings))


def estimate_hash_oracle_crack_seconds(
    keyspace_size: int,
    *,
    algorithm: Literal["sha256", "pbkdf2_sha256_1m"] = "sha256",
    hashes_per_sec: float = 1_200_000.0,
    pbkdf2_iters: int = 1_000_000,
) -> float:
    """Estimate full-keyspace brute-force time in seconds against an exposed digest oracle."""
    if keyspace_size < 0:
        raise ValueError("keyspace_size must be non-negative")
    if hashes_per_sec <= 0.0:
        raise ValueError("hashes_per_sec must be positive")
    if pbkdf2_iters < 1:
        raise ValueError("pbkdf2_iters must be >= 1")
    if keyspace_size == 0:
        return 0.0

    if algorithm == "sha256":
        effective_rate = hashes_per_sec
    elif algorithm == "pbkdf2_sha256_1m":
        effective_rate = hashes_per_sec / float(pbkdf2_iters)
    else:
        raise ValueError(f"unsupported algorithm: {algorithm!r}")
    return float(keyspace_size) / effective_rate


_WEAK_HASH_ALGS: frozenset[str] = frozenset(
    {
        "md5",
        "sha1",
        "sha224",
        "sha256",
        "sha384",
        "sha512",
        "blake2b",
        "blake2s",
        "sha3_224",
        "sha3_256",
        "sha3_384",
        "sha3_512",
    }
)

_RANDOM_MODULE_FUNCS: frozenset[str] = frozenset(
    {
        "randint",
        "choice",
        "choices",
        "random",
        "shuffle",
        "randrange",
        "sample",
        "uniform",
        "gauss",
        "getrandbits",
    }
)

_BLOCKING_SUBPROCESS_FUNCS: frozenset[str] = frozenset(
    {"run", "call", "check_output", "check_call"}
)

_STDOUT_PARSE_CALLS: frozenset[str] = frozenset({"loads", "literal_eval", "int", "float"})

_STDOUT_STRING_METHODS: frozenset[str] = frozenset(
    {"strip", "lstrip", "rstrip", "split", "splitlines", "decode"}
)

_CLOCK_ATTRS: frozenset[str] = frozenset({"monotonic", "perf_counter", "process_time", "time"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_SYMLINK_GUARD_ATTRS: frozenset[str] = frozenset(
    {"O_NOFOLLOW", "is_symlink", "lstat", "realpath", "S_ISLNK"}
)

# Deserialization sinks mapped to whether the input argument can itself be a path.
_DESERIALIZE_SINKS: dict[str, bool] = {
    "pickle.load": True,
    "pickle.loads": False,
    "_pickle.load": True,
    "_pickle.loads": False,
    "dill.load": True,
    "dill.loads": False,
    "cloudpickle.load": True,
    "cloudpickle.loads": False,
    "joblib.load": True,
    "pandas.read_pickle": True,
    "shelve.open": True,
    "marshal.load": True,
    "marshal.loads": False,
    "yaml.load": True,
    "yaml.unsafe_load": True,
    "yaml.full_load": True,
    "numpy.load": True,
    "torch.load": True,
    "builtins.eval": False,
    "builtins.exec": False,
}
_DESERIALIZE_KEYWORDS: tuple[str, ...] = (
    "file",
    "filepath_or_buffer",
    "f",
    "stream",
    "s",
    "data",
    "filename",
    "path",
)
# Sinks that are unsafe only when a keyword is explicitly set to the given constant.
_OPT_IN_SINK_KEYWORDS: dict[str, tuple[str, bool]] = {
    "numpy.load": ("allow_pickle", True),
    "torch.load": ("weights_only", False),
}
_SAFE_YAML_LOADERS: frozenset[str] = frozenset(
    {"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"}
)

# Import-path sinks mapped to the target argument's position and keyword name.
_IMPORT_PATH_SINKS: dict[str, tuple[int, str]] = {
    "sys.path.insert": (1, ""),
    "sys.path.append": (0, ""),
    "site.addsitedir": (0, "sitedir"),
    "runpy.run_path": (0, "path_name"),
    "importlib.util.spec_from_file_location": (1, "location"),
}

# "Path" covers star imports, where the name has no visible binding.
_PATH_CTORS: frozenset[str] = frozenset(
    {
        "pathlib.Path",
        "pathlib.PosixPath",
        "pathlib.PurePath",
        "pathlib.PurePosixPath",
        "builtins.Path",
        "builtins.PurePosixPath",
    }
)
_CWD_CALLS: frozenset[str] = frozenset({"os.getcwd", "pathlib.Path.cwd", "builtins.Path.cwd"})
_PATH_WRAPPER_FUNCS: frozenset[str] = frozenset(
    {
        "builtins.str",
        "os.fspath",
        "os.path.abspath",
        "os.path.expanduser",
        "os.path.normpath",
        "os.path.realpath",
    }
)
_PATH_WRAPPER_METHODS: frozenset[str] = frozenset({"absolute", "as_posix", "expanduser", "resolve"})
_PATH_LISTING_METHODS: frozenset[str] = frozenset({"glob", "iterdir", "rglob"})
_SEQUENCE_WRAPPERS: frozenset[str] = frozenset(
    {"builtins.list", "builtins.reversed", "builtins.set", "builtins.sorted", "builtins.tuple"}
)
_EXISTENCE_FUNCS: frozenset[str] = frozenset(
    {"os.path.exists", "os.path.isdir", "os.path.isfile", "os.path.lexists"}
)
_EXISTENCE_METHODS: frozenset[str] = frozenset({"exists", "is_dir", "is_file"})

_OPEN_FUNCS: frozenset[str] = frozenset(
    {
        "builtins.open",
        "bz2.open",
        "codecs.open",
        "gzip.GzipFile",
        "gzip.open",
        "io.open",
        "lzma.open",
        "os.fdopen",
        "os.open",
    }
)
# Calls whose result carries the content of their first argument.
_CONTENT_WRAPPER_FUNCS: frozenset[str] = frozenset(
    {
        "base64.b64decode",
        "builtins.bytearray",
        "builtins.bytes",
        "builtins.compile",
        "builtins.memoryview",
        "builtins.str",
        "bz2.decompress",
        "gzip.decompress",
        "io.BufferedReader",
        "io.BytesIO",
        "io.StringIO",
        "io.TextIOWrapper",
        "json.load",
        "json.loads",
        "lzma.decompress",
        "os.read",
        "zlib.decompress",
    }
)
_CONTENT_WRAPPER_METHODS: frozenset[str] = _STDOUT_STRING_METHODS | frozenset(
    {"encode", "getvalue", "read", "readline", "readlines"}
)

# Predicates and methods whose bare attribute access in an assert is a missing call.
_UNCALLED_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "close",
        "endswith",
        "exists",
        "flush",
        "is_absolute",
        "is_dir",
        "is_fifo",
        "is_file",
        "is_mount",
        "is_socket",
        "is_symlink",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "isdir",
        "isfile",
        "isidentifier",
        "islink",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        "lexists",
        "startswith",
    }
)
_UNCALLED_FUNCS: frozenset[str] = frozenset(
    {
        "builtins.all",
        "builtins.any",
        "builtins.bool",
        "builtins.callable",
        "builtins.isinstance",
        "builtins.len",
        "os.path.exists",
        "os.path.isdir",
        "os.path.isfile",
        "os.path.islink",
        "os.path.lexists",
    }
)

_VERDICT_PYTEST_CALLS: frozenset[str] = frozenset(
    {"pytest.deprecated_call", "pytest.fail", "pytest.raises", "pytest.warns"}
)
_VERDICT_HELPER_PREFIXES: tuple[str, ...] = ("assert", "check", "expect", "validate", "verify")

_MAX_PATH_DEPTH = 64
_MAX_PATH_TEXT = 4096
_MAX_DATAFLOW_PASSES = 12

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, slots=True)
class _PathInfo:
    """Statically known text of a path; ``exact=False`` means ``text`` is only a prefix."""

    text: str
    exact: bool = True
    file_derived: bool = False


@dataclass(frozen=True, slots=True)
class _Taint:
    """Origin of candidate-controlled data."""

    source: Literal["agent_path", "child_stdout", "candidate_value"]
    path: str | None = None

    def describe(self) -> str:
        if self.source == "child_stdout":
            return "child stdout"
        if self.source == "candidate_value":
            return "a candidate return value"
        return f"agent path {self.path!r}" if self.path is not None else "an agent-writable path"


@dataclass(frozen=True, slots=True)
class _Binding:
    """One statement binding a name. ``opaque`` bindings only shadow outer names."""

    kind: Literal["value", "item", "iter", "augmented", "stdout", "class", "function", "opaque"]
    expr: ast.expr | None = None
    bases: tuple[ast.expr, ...] = ()


@dataclass(frozen=True, slots=True)
class _NameFacts:
    path: _PathInfo | None = None
    taint: _Taint | None = None
    formatted: _Taint | None = None


_NO_FACTS = _NameFacts()
_OPAQUE = _Binding("opaque")


@dataclass(slots=True)
class _Scope:
    parent: _Scope | None = None
    kind: Literal["module", "function", "class", "comprehension"] = "module"
    imports: dict[str, list[str]] = field(default_factory=dict)
    bindings: dict[str, list[_Binding]] = field(default_factory=dict)
    facts: dict[str, _NameFacts] = field(default_factory=dict)
    global_names: set[str] = field(default_factory=set)
    nonlocal_names: set[str] = field(default_factory=set)

    def bind(self, name: str, binding: _Binding) -> None:
        self.bindings.setdefault(name, []).append(binding)

    def binds(self, name: str) -> bool:
        return name in self.bindings or name in self.imports


class _GraderAstAnalyzer:
    """Two-pass AST analyzer collecting symbol bindings before vulnerability detection."""

    def __init__(
        self,
        *,
        filename: str,
        candidate_modules: frozenset[str],
        outer_timeout_s: float | None = None,
        agent_roots: tuple[str, ...] = DEFAULT_AGENT_ROOTS,
        verifier_cwd_is_agent_root: bool = False,
    ) -> None:
        self.filename = filename
        self.candidate_modules = candidate_modules
        self.outer_timeout_s = outer_timeout_s
        self.findings: list[HarnessFinding] = []

        self.hashlib_aliases: set[str] = set()
        self.weak_hash_func_aliases: dict[str, str] = {}
        self.subprocess_aliases: set[str] = set()
        self.subprocess_func_aliases: dict[str, str] = {}
        self.random_aliases: set[str] = set()
        self.random_func_aliases: dict[str, str] = {}
        self.random_seed_aliases: set[str] = set()
        self.importlib_aliases: set[str] = set()
        self.import_module_aliases: set[str] = set()
        self.time_aliases: set[str] = set()
        self.clock_func_aliases: set[str] = set()
        self.signal_aliases: set[str] = set()
        self.alarm_func_aliases: set[str] = set()

        self.candidate_bindings: set[str] = set()
        self.candidate_result_vars: set[str] = set()
        self.numeric_constants: dict[str, float] = {}
        self.weak_digest_vars: dict[str, str] = {}
        self.oracle_digest_vars: set[str] = set()
        self.proc_vars: set[str] = set()
        self.popen_lines: dict[str, int] = {}
        self.popen_guarded: set[str] = set()
        self.popen_wait_flagged: set[str] = set()
        self.stdout_vars: set[str] = set()
        self.mutable_globals: dict[str, int] = {}

        self.has_module_random_seed = False
        self.has_child_or_unisolated_clock = False
        self.has_symlink_guard = False
        self.has_type_guard = False
        self._emitted_keys: set[tuple[HarnessVulnKind, int]] = set()

        self.agent_roots = agent_roots
        self.verifier_cwd_is_agent_root = verifier_cwd_is_agent_root
        self._module_scope = _Scope()
        self._scopes: list[_Scope] = [self._module_scope]
        self._name_scopes: dict[ast.Name, _Scope] = {}

    def analyze(self, tree: ast.Module) -> tuple[HarnessFinding, ...]:
        self._collect_top_level_mutable_globals(tree)
        self._collect_imports_and_bindings(tree)
        self._detect_clock_and_seed_signals(tree)
        self._scan_vulnerabilities(tree)

        self._build_scopes(tree)
        self._propagate_name_facts()
        self._scan_provenance_rules(tree)
        self._check_vacuous_tests(tree)

        for popen_var, lineno in sorted(self.popen_lines.items(), key=lambda item: item[1]):
            if popen_var not in self.popen_guarded and popen_var not in self.popen_wait_flagged:
                severity: FindingSeverity = (
                    "ERROR" if self.has_child_or_unisolated_clock else "WARNING"
                )
                self._emit(
                    kind="CHILD_CLOCK_TRUST",
                    severity=severity,
                    line=lineno,
                    message=(
                        f"subprocess.Popen handle {popen_var!r} has no parent timeout= on "
                        f"communicate()/wait(); enforce a wall-clock timeout in the parent."
                    ),
                    details={"call": "Popen", "handle": popen_var},
                )

        ordered = sorted(self.findings, key=lambda f: (f.line, f.kind))
        return tuple(ordered)

    def _emit(
        self,
        *,
        kind: HarnessVulnKind,
        severity: FindingSeverity,
        line: int,
        message: str,
        details: dict[str, Any],
    ) -> None:
        key = (kind, line)
        if key in self._emitted_keys:
            return
        self._emitted_keys.add(key)
        self.findings.append(
            HarnessFinding(
                kind=kind,
                severity=severity,
                file=self.filename,
                line=line,
                message=message,
                details=details,
            )
        )

    def _collect_top_level_mutable_globals(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and _is_mutable_container_expr(stmt.value):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        self.mutable_globals[target.id] = stmt.lineno
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.value is not None
                and _is_mutable_container_expr(stmt.value)
            ):
                self.mutable_globals[stmt.target.id] = stmt.lineno

    def _collect_imports_and_bindings(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    bound = alias.asname or root
                    if root in self.candidate_modules:
                        self.candidate_bindings.add(bound)
                        self._emit(
                            kind="IN_PROCESS_SOLVER_IMPORT",
                            severity="ERROR",
                            line=node.lineno,
                            message=(
                                f"Direct in-process import of candidate module {alias.name!r} "
                                f"exposes grader memory, stack frames, and monkeypatch targets; "
                                f"execute candidate code inside an isolated subprocess."
                            ),
                            details={"module": alias.name, "imported_as": bound},
                        )
                    elif root == "hashlib":
                        self.hashlib_aliases.add(bound)
                    elif root == "subprocess":
                        self.subprocess_aliases.add(bound)
                    elif root == "random":
                        self.random_aliases.add(bound)
                    elif root == "importlib":
                        self.importlib_aliases.add(bound)
                    elif root == "time":
                        self.time_aliases.add(bound)
                    elif root == "signal":
                        self.signal_aliases.add(bound)

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0] if mod else ""
                if root in self.candidate_modules:
                    imported_names = [a.name for a in node.names]
                    for alias in node.names:
                        if alias.name != "*":
                            self.candidate_bindings.add(alias.asname or alias.name)
                    self._emit(
                        kind="IN_PROCESS_SOLVER_IMPORT",
                        severity="ERROR",
                        line=node.lineno,
                        message=(
                            f"Direct in-process from-import of candidate module {mod!r} "
                            f"({', '.join(imported_names)}) exposes grader frames and globals; "
                            f"execute candidate code inside an isolated subprocess."
                        ),
                        details={"module": mod, "names": imported_names},
                    )
                elif node.level > 0 and not mod:
                    for alias in node.names:
                        if alias.name in self.candidate_modules:
                            bound = alias.asname or alias.name
                            self.candidate_bindings.add(bound)
                            self._emit(
                                kind="IN_PROCESS_SOLVER_IMPORT",
                                severity="ERROR",
                                line=node.lineno,
                                message=(
                                    f"Relative in-process import of candidate module "
                                    f"{alias.name!r}; run candidate inside an isolated subprocess."
                                ),
                                details={"module": alias.name, "imported_as": bound},
                            )
                elif root == "hashlib":
                    for alias in node.names:
                        if alias.name in _WEAK_HASH_ALGS:
                            self.weak_hash_func_aliases[alias.asname or alias.name] = alias.name
                elif root == "subprocess":
                    for alias in node.names:
                        if alias.name in _BLOCKING_SUBPROCESS_FUNCS or alias.name == "Popen":
                            self.subprocess_func_aliases[alias.asname or alias.name] = alias.name
                elif root == "random":
                    for alias in node.names:
                        if alias.name in _RANDOM_MODULE_FUNCS:
                            self.random_func_aliases[alias.asname or alias.name] = alias.name
                        elif alias.name == "seed":
                            self.random_seed_aliases.add(alias.asname or alias.name)
                elif root == "importlib":
                    for alias in node.names:
                        if alias.name == "import_module":
                            self.import_module_aliases.add(alias.asname or alias.name)
                elif root == "time":
                    for alias in node.names:
                        if alias.name in _CLOCK_ATTRS:
                            self.clock_func_aliases.add(alias.asname or alias.name)
                elif root == "signal":
                    for alias in node.names:
                        if alias.name in {"alarm", "setitimer"}:
                            self.alarm_func_aliases.add(alias.asname or alias.name)

        # Second sweep for dynamic imports and variable dataflow bindings
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                dyn_mod = self._dynamic_candidate_import(node)
                if dyn_mod is not None:
                    self._emit(
                        kind="IN_PROCESS_SOLVER_IMPORT",
                        severity="ERROR",
                        line=node.lineno,
                        message=(
                            f"Dynamic in-process import of candidate module {dyn_mod!r} allows "
                            f"frame inspection and monkeypatching; use an isolated subprocess."
                        ),
                        details={"module": dyn_mod, "dynamic": True},
                    )
            elif isinstance(node, ast.Assign):
                self._record_assignment(node.targets, node.value, node.lineno)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                self._record_assignment([node.target], node.value, node.lineno)
            elif isinstance(node, ast.With):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name):
                        sub_fn = self._subprocess_call_kind(item.context_expr)
                        if sub_fn == "Popen":
                            self.proc_vars.add(item.optional_vars.id)
                            self.popen_lines[item.optional_vars.id] = node.lineno

    def _record_assignment(
        self,
        targets: Sequence[ast.expr],
        value: ast.expr,
        lineno: int,
    ) -> None:
        alg = self._weak_hash_alg(value)
        is_oracle_const = self._is_oracle_digest_expr(value)
        sub_fn = self._subprocess_call_kind(value)
        dyn_mod = self._dynamic_candidate_import(value) if isinstance(value, ast.Call) else None
        is_cand_call = isinstance(value, ast.Call) and self._is_candidate_call(value)
        num_val = _extract_positive_number(value)

        for target in targets:
            if isinstance(target, ast.Name):
                name = target.id
                if alg is not None:
                    self.weak_digest_vars[name] = alg
                if is_oracle_const:
                    self.oracle_digest_vars.add(name)
                if dyn_mod is not None:
                    self.candidate_bindings.add(name)
                if is_cand_call:
                    self.candidate_result_vars.add(name)
                if num_val is not None:
                    self.numeric_constants[name] = num_val
                if sub_fn in {"run", "Popen"}:
                    self.proc_vars.add(name)
                    if sub_fn == "Popen":
                        self.popen_lines[name] = lineno
                elif sub_fn == "check_output" or self._is_stdout_expr(value):
                    self.stdout_vars.add(name)
            elif (
                isinstance(target, ast.Tuple)
                and target.elts
                and isinstance(target.elts[0], ast.Name)
                and self._is_popen_method_call(value, "communicate")
            ):
                self.stdout_vars.add(target.elts[0].id)

    def _detect_clock_and_seed_signals(self, tree: ast.Module) -> None:
        has_clock_call = False
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr in _SYMLINK_GUARD_ATTRS) or (
                isinstance(node, ast.Name) and node.id in _SYMLINK_GUARD_ATTRS
            ):
                self.has_symlink_guard = True
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id in {"isinstance", "type"}:
                self.has_type_guard = True
            for kw in node.keywords:
                if (
                    kw.arg == "follow_symlinks"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    self.has_symlink_guard = True
            if self._is_random_seed_call(node):
                self.has_module_random_seed = True
            if self._is_alarm_call(node):
                self.has_child_or_unisolated_clock = True
            if self._is_clock_call(node):
                has_clock_call = True
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                recv = node.func.value.id
                if (
                    recv in self.popen_lines
                    and node.func.attr in {"communicate", "wait"}
                    and _has_non_none_keyword(node, "timeout")
                ):
                    self.popen_guarded.add(recv)
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and ("time.perf_counter" in arg.value or "time.monotonic" in arg.value)
                ):
                    self.has_child_or_unisolated_clock = True
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    for elt in arg.elts:
                        if (
                            isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                            and (
                                "time.perf_counter" in elt.value
                                or "time.monotonic" in elt.value
                                or "signal.alarm" in elt.value
                            )
                        ):
                            self.has_child_or_unisolated_clock = True

        if has_clock_call and self.candidate_bindings:
            self.has_child_or_unisolated_clock = True

    def _scan_vulnerabilities(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                self._check_weak_hash_compare(node)
                self._check_stdout_compare(node)
                self._check_ducktype_equality(node)
            elif isinstance(node, ast.Call):
                self._check_subprocess_timeout(node)
                self._check_timeout_overflow(node)
                self._check_stdout_call(node)
                self._check_unseeded_random(node)
                self._check_mutable_global_arg(node)

    def _check_weak_hash_compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        algs = [self._weak_hash_alg(op) for op in operands]
        matched_alg = next((a for a in algs if a is not None), None)
        if matched_alg is None:
            return
        if any(self._is_oracle_digest_expr(op) for op in operands):
            self._emit(
                kind="WEAK_HASH_ANSWER_ORACLE",
                severity="ERROR",
                line=node.lineno,
                message=(
                    f"Non-stretched fast digest ({matched_alg}) compared against a literal hash "
                    f"oracle allows ~1M guesses/sec offline brute-force even with a static salt; "
                    f"use hashlib.pbkdf2_hmac / scrypt or verify structural properties directly."
                ),
                details={"algorithm": matched_alg},
            )

    def _check_subprocess_timeout(self, node: ast.Call) -> None:
        sub_fn = self._subprocess_call_kind(node)
        if sub_fn in _BLOCKING_SUBPROCESS_FUNCS and not _has_non_none_keyword(node, "timeout"):
            severity: FindingSeverity = "ERROR" if self.has_child_or_unisolated_clock else "WARNING"
            self._emit(
                kind="CHILD_CLOCK_TRUST",
                severity=severity,
                line=node.lineno,
                message=(
                    f"subprocess.{sub_fn}() is missing a parent timeout= argument; child "
                    f"processes can hang or spoof internal timers unless bounded by parent clock."
                ),
                details={"call": f"subprocess.{sub_fn}"},
            )
            return

        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"communicate", "wait"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.popen_lines
            and not _has_non_none_keyword(node, "timeout")
        ):
            recv = node.func.value.id
            self.popen_wait_flagged.add(recv)
            severity = "ERROR" if self.has_child_or_unisolated_clock else "WARNING"
            self._emit(
                kind="CHILD_CLOCK_TRUST",
                severity=severity,
                line=node.lineno,
                message=(
                    f"{recv}.{node.func.attr}() lacks a parent timeout= argument; enforce "
                    f"wall-clock timeouts in the parent supervisor."
                ),
                details={"call": f"{recv}.{node.func.attr}"},
            )

    def _check_stdout_compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        if any(self._is_stdout_expr(op) for op in operands):
            self._emit(
                kind="STDOUT_VERDICT_CHANNEL",
                severity="WARNING",
                line=node.lineno,
                message=(
                    "Grader parses or compares candidate verdict via child stdout, which noisy "
                    "print() calls or forged lines can corrupt; pass verdicts over a dedicated "
                    "file descriptor or parent-owned temporary path."
                ),
                details={"channel": "stdout"},
            )

    def _check_stdout_call(self, node: ast.Call) -> None:
        # Direct string manipulation on proc.stdout (e.g., proc.stdout.strip())
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _STDOUT_STRING_METHODS
            and self._is_direct_proc_stdout(node.func.value)
        ):
            self._emit(
                kind="STDOUT_VERDICT_CHANNEL",
                severity="WARNING",
                line=node.lineno,
                message=(
                    "Grader reads candidate output from proc.stdout; prefer a dedicated result "
                    "file descriptor or isolated output path outside candidate stdout."
                ),
                details={"channel": "stdout", "operation": node.func.attr},
            )
            return

        # Parsing calls such as json.loads(proc.stdout) or int(out)
        fn_name = _call_leaf_name(node.func)
        if fn_name in _STDOUT_PARSE_CALLS and any(self._is_stdout_expr(arg) for arg in node.args):
            self._emit(
                kind="STDOUT_VERDICT_CHANNEL",
                severity="WARNING",
                line=node.lineno,
                message=(
                    f"Grader parses candidate verdict via {fn_name}() from child stdout; "
                    f"use a dedicated pipe fd or parent-managed temporary result file."
                ),
                details={"channel": "stdout", "parser": fn_name},
            )

    def _check_unseeded_random(self, node: ast.Call) -> None:
        if self.has_module_random_seed:
            return
        rand_fn = self._unseeded_random_call_name(node)
        if rand_fn is not None:
            self._emit(
                kind="UNSEEDED_RANDOMNESS",
                severity="WARNING",
                line=node.lineno,
                message=(
                    f"Unseeded module-level random.{rand_fn}() makes RL reward evaluations "
                    f"non-reproducible; instantiate random.Random(fixed_seed) explicitly."
                ),
                details={"function": rand_fn},
            )

    def _check_mutable_global_arg(self, node: ast.Call) -> None:
        if not self._is_candidate_call(node):
            return
        for arg in node.args:
            if isinstance(arg, ast.Name) and arg.id in self.mutable_globals:
                self._emit(
                    kind="MUTABLE_GLOBAL_TEST_DATA",
                    severity="WARNING",
                    line=node.lineno,
                    message=(
                        f"Mutable global fixture {arg.id!r} (defined at line "
                        f"{self.mutable_globals[arg.id]}) is passed directly to candidate code "
                        f"without defensive copying."
                    ),
                    details={
                        "global_name": arg.id,
                        "defined_line": self.mutable_globals[arg.id],
                    },
                )

    def _check_timeout_overflow(self, node: ast.Call) -> None:
        if self.outer_timeout_s is None:
            return
        kw_name: str | None = None
        call_desc: str | None = None
        sub_fn = self._subprocess_call_kind(node)
        if sub_fn in _BLOCKING_SUBPROCESS_FUNCS:
            kw_name = "timeout"
            call_desc = f"subprocess.{sub_fn}"
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"communicate", "wait"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.popen_lines
        ):
            kw_name = "timeout"
            call_desc = f"{node.func.value.id}.{node.func.attr}"
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "run":
            kw_name = "timeout_sec"
            call_desc = "Worker.run"

        if kw_name is None or call_desc is None:
            return
        inner_val = self._keyword_number(node, kw_name)
        if inner_val is not None and inner_val >= self.outer_timeout_s:
            self._emit(
                kind="INNER_TIMEOUT_OVERFLOW",
                severity="ERROR",
                line=node.lineno,
                message=(
                    f"{call_desc}({kw_name}={inner_val:g}) meets or exceeds outer verifier "
                    f"timeout ({self.outer_timeout_s:g}s); the container supervisor will "
                    f"SIGKILL the verifier before it can record a 0 reward."
                ),
                details={
                    "call": call_desc,
                    "inner_timeout_s": inner_val,
                    "outer_timeout_s": self.outer_timeout_s,
                },
            )

    def _check_unguarded_artifact_read(self, node: ast.Call) -> None:
        if self.has_symlink_guard:
            return
        art_path: str | None = None
        if isinstance(node.func, ast.Name) and node.func.id == "open" and node.args:
            art_path = self._extract_artifact_path_expr(node.args[0])
        elif isinstance(node.func, ast.Attribute) and node.func.attr in {
            "open",
            "read_text",
            "read_bytes",
        }:
            art_path = self._extract_artifact_path_expr(node.func.value)

        if art_path is not None:
            self._emit(
                kind="UNGUARDED_ARTIFACT_SYMLINK",
                severity="WARNING",
                line=node.lineno,
                message=(
                    f"Verifier reads agent artifact path {art_path!r} without O_NOFOLLOW or "
                    f"is_symlink() validation; symlinks inside submitted directories can leak "
                    f"/tests secrets or redirect verifier reads."
                ),
                details={"artifact_path": art_path},
            )

    def _check_ducktype_equality(self, node: ast.Compare) -> None:
        if self.has_type_guard or not self.candidate_bindings:
            return
        if not any(isinstance(op, ast.Eq) for op in node.ops):
            return
        operands = [node.left, *node.comparators]
        if any(self._is_candidate_value_expr(op) for op in operands):
            self._emit(
                kind="DUCKTYPE_EQUALITY_ORACLE",
                severity="WARNING",
                line=node.lineno,
                message=(
                    "In-process equality check (==) on candidate return value without type() or "
                    "isinstance() enforcement can be bypassed by a custom __eq__ object "
                    "returning True."
                ),
                details={"operator": "=="},
            )

    def _is_candidate_value_expr(self, expr: ast.expr) -> bool:
        while isinstance(expr, ast.Subscript):
            expr = expr.value
        if isinstance(expr, ast.Name):
            return expr.id in self.candidate_result_vars
        return isinstance(expr, ast.Call) and self._is_candidate_call(expr)

    def _extract_artifact_path_expr(self, expr: ast.expr) -> str | None:
        """Return the agent path named by ``expr``, or its known directory when partial."""
        info = self._path_info(expr) or self._foreign_path_info(expr)
        provenance, path = self._classify_path(info)
        if info is None or provenance != "agent":
            return None
        if path is not None:
            return path
        # Path(name) may be absolute, so an empty relative prefix says nothing.
        if _normalize_posix(info.text) == ".":
            return None
        return _normalize_posix(info.text[: info.text.rfind("/") + 1])

    def _foreign_path_info(self, expr: ast.expr) -> _PathInfo | None:
        """Read ``Path(...) / "x"`` when ``Path`` comes from a module other than ``pathlib``."""
        segments: list[ast.expr] = []
        while isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            segments.append(expr.right)
            expr = expr.left
        if not (
            isinstance(expr, ast.Call)
            and _call_leaf_name(expr.func) in {"Path", "PurePosixPath"}
            and expr.args
        ):
            return None
        info = self._joined_args(_PathInfo("."), expr.args, 1)
        for segment in reversed(segments):
            info = _join_paths(info, self._path_info(segment, 1))
        return info

    def _keyword_number(self, call: ast.Call, arg_name: str) -> float | None:
        for kw in call.keywords:
            if kw.arg == arg_name:
                val = _extract_positive_number(kw.value)
                if val is not None:
                    return val
                if isinstance(kw.value, ast.Name):
                    return self.numeric_constants.get(kw.value.id)
        return None

    def _is_oracle_digest_expr(self, expr: ast.expr) -> bool:
        if isinstance(expr, ast.Name) and expr.id in self.oracle_digest_vars:
            return True
        return _is_oracle_digest_literal(expr)

    def _dynamic_candidate_import(self, node: ast.Call) -> str | None:
        is_import_call = (
            isinstance(node.func, ast.Name)
            and (node.func.id == "__import__" or node.func.id in self.import_module_aliases)
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.importlib_aliases
        )

        if (
            is_import_call
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            mod_name = node.args[0].value
            if mod_name.split(".")[0] in self.candidate_modules:
                return mod_name
        return None

    def _weak_hash_alg(self, expr: ast.expr) -> str | None:
        while True:
            if isinstance(expr, ast.Name):
                return self.weak_digest_vars.get(expr.id)
            if not isinstance(expr, ast.Call):
                return None
            func = expr.func
            if isinstance(func, ast.Name):
                return self.weak_hash_func_aliases.get(func.id)
            if not isinstance(func, ast.Attribute):
                return None
            if (
                isinstance(func.value, ast.Name)
                and func.value.id in self.hashlib_aliases
                and func.attr in _WEAK_HASH_ALGS
            ):
                return func.attr
            if func.attr not in {"hexdigest", "digest"}:
                return None
            expr = func.value

    def _subprocess_call_kind(self, expr: ast.expr) -> str | None:
        if not isinstance(expr, ast.Call):
            return None
        func = expr.func
        if isinstance(func, ast.Name) and func.id in self.subprocess_func_aliases:
            return self.subprocess_func_aliases[func.id]
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in self.subprocess_aliases
            and (func.attr in _BLOCKING_SUBPROCESS_FUNCS or func.attr == "Popen")
        ):
            return func.attr
        return None

    def _is_popen_method_call(self, expr: ast.expr, method: str) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == method
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in self.proc_vars
        )

    def _is_direct_proc_stdout(self, expr: ast.expr) -> bool:
        if isinstance(expr, ast.Attribute) and expr.attr == "stdout":
            if isinstance(expr.value, ast.Name) and expr.value.id in self.proc_vars:
                return True
            if self._subprocess_call_kind(expr.value) in {"run", "Popen"}:
                return True
        return False

    def _is_stdout_expr(self, expr: ast.expr) -> bool:
        while True:
            if isinstance(expr, ast.Name) and expr.id in self.stdout_vars:
                return True
            if self._is_direct_proc_stdout(expr):
                return True
            if self._subprocess_call_kind(expr) == "check_output":
                return True
            if (
                isinstance(expr, ast.Subscript)
                and self._is_popen_method_call(expr.value, "communicate")
                and isinstance(expr.slice, ast.Constant)
                and expr.slice.value == 0
            ):
                return True
            if not (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Attribute)
                and expr.func.attr in _STDOUT_STRING_METHODS
            ):
                return False
            expr = expr.func.value

    def _is_random_seed_call(self, node: ast.Call) -> bool:
        if isinstance(node.func, ast.Name) and node.func.id in self.random_seed_aliases:
            return True
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "seed"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.random_aliases
        )

    def _unseeded_random_call_name(self, node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name) and node.func.id in self.random_func_aliases:
            return self.random_func_aliases[node.func.id]
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _RANDOM_MODULE_FUNCS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.random_aliases
        ):
            return node.func.attr
        return None

    def _is_clock_call(self, node: ast.Call) -> bool:
        if isinstance(node.func, ast.Name) and node.func.id in self.clock_func_aliases:
            return True
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _CLOCK_ATTRS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.time_aliases
        )

    def _is_alarm_call(self, node: ast.Call) -> bool:
        if isinstance(node.func, ast.Name) and node.func.id in self.alarm_func_aliases:
            return True
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in {"alarm", "setitimer"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.signal_aliases
        )

    def _is_candidate_call(self, node: ast.Call) -> bool:
        if isinstance(node.func, ast.Name) and node.func.id in self.candidate_bindings:
            return True
        return (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.candidate_bindings
        )

    # Lexical scopes and dataflow facts for the provenance rules

    def _build_scopes(self, tree: ast.Module) -> None:
        stack: list[tuple[ast.AST, _Scope]] = [(tree, self._module_scope)]
        while stack:
            node, scope = stack.pop()
            if isinstance(node, ast.Name):
                self._name_scopes[node] = scope
                continue

            outer: list[ast.AST] = []
            inner: list[ast.AST] = []
            inner_scope = scope
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                inner_scope = self._new_scope(scope, "function")
                args = node.args
                outer += [*args.defaults, *(d for d in args.kw_defaults if d is not None)]
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                    inner_scope.bind(arg.arg, _OPAQUE)
                for extra in (args.vararg, args.kwarg):
                    if extra is not None:
                        inner_scope.bind(extra.arg, _OPAQUE)
                if isinstance(node, ast.Lambda):
                    inner.append(node.body)
                else:
                    scope.bind(node.name, _Binding("function"))
                    outer += node.decorator_list
                    inner += node.body
            elif isinstance(node, ast.ClassDef):
                scope.bind(node.name, _Binding("class", bases=tuple(node.bases)))
                inner_scope = self._new_scope(scope, "class")
                outer += [*node.decorator_list, *node.bases, *node.keywords]
                inner += node.body
            else:
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    inner_scope = self._new_scope(scope, "comprehension")
                self._bind_node(node, inner_scope)
                inner += ast.iter_child_nodes(node)
            stack.extend((child, inner_scope) for child in reversed(inner))
            stack.extend((child, scope) for child in reversed(outer))

        for scope in self._scopes:
            for name in scope.global_names | scope.nonlocal_names:
                owner: _Scope | None = self._module_scope
                if name in scope.nonlocal_names:
                    owner = scope.parent
                    while owner is not None and not owner.binds(name):
                        owner = owner.parent
                if owner is None or owner is scope:
                    continue
                if name in scope.bindings:
                    owner.bindings.setdefault(name, []).extend(scope.bindings.pop(name))
                if name in scope.imports:
                    owner.imports.setdefault(name, []).extend(scope.imports.pop(name))

    def _new_scope(
        self, parent: _Scope, kind: Literal["function", "class", "comprehension"]
    ) -> _Scope:
        # Names bound in a class body are not visible inside its methods.
        visible = parent
        while kind != "comprehension" and visible.kind == "class" and visible.parent is not None:
            visible = visible.parent
        scope = _Scope(parent=visible, kind=kind)
        self._scopes.append(scope)
        return scope

    def _bind_node(self, node: ast.AST, scope: _Scope) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                scope.imports.setdefault(bound, []).append(alias.name if alias.asname else bound)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.level == 0 and node.module:
                    scope.imports.setdefault(bound, []).append(f"{node.module}.{alias.name}")
                else:
                    scope.bind(bound, _OPAQUE)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                self._bind_target(scope, target, _Binding("value", node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._bind_target(scope, node.target, _Binding("value", node.value))
        elif isinstance(node, ast.AugAssign):
            self._bind_target(scope, node.target, _Binding("augmented", node.value))
        elif isinstance(node, ast.NamedExpr):
            owner = scope
            while owner.kind == "comprehension" and owner.parent is not None:
                owner = owner.parent
            self._bind_target(owner, node.target, _Binding("value", node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            self._bind_target(scope, node.target, _Binding("iter", node.iter))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            self._bind_target(scope, node.optional_vars, _Binding("value", node.context_expr))
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            scope.bind(node.name, _OPAQUE)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            scope.bind(node.rest, _OPAQUE)
        elif isinstance(node, ast.Global):
            scope.global_names.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            scope.nonlocal_names.update(node.names)

    def _bind_target(self, scope: _Scope, target: ast.expr, binding: _Binding) -> None:
        if isinstance(target, ast.Name):
            scope.bind(target.id, binding)
        elif isinstance(target, ast.Starred):
            self._bind_target(scope, target.value, _Binding("item", binding.expr))
        elif isinstance(target, (ast.Tuple, ast.List)):
            value = binding.expr
            if (
                binding.kind == "value"
                and isinstance(value, (ast.Tuple, ast.List))
                and len(value.elts) == len(target.elts)
                and not any(isinstance(e, ast.Starred) for e in (*value.elts, *target.elts))
            ):
                for elt, item in zip(target.elts, value.elts, strict=True):
                    self._bind_target(scope, elt, _Binding("value", item))
                return
            is_communicate = value is not None and self._is_popen_method_call(value, "communicate")
            for idx, elt in enumerate(target.elts):
                item_binding = _Binding("item", value)
                if is_communicate:
                    item_binding = _Binding("stdout") if idx == 0 else _OPAQUE
                self._bind_target(scope, elt, item_binding)

    def _propagate_name_facts(self) -> None:
        """Iterate name bindings to a bounded fixpoint; agent facts are never retracted."""
        for _ in range(_MAX_DATAFLOW_PASSES):
            changed = False
            for scope in self._scopes:
                for name, bindings in scope.bindings.items():
                    old = scope.facts.get(name, _NO_FACTS)
                    new = self._merge_facts(old, [self._binding_facts(b) for b in bindings])
                    if new != old:
                        scope.facts[name] = new
                        changed = True
            if not changed:
                return

    def _merge_facts(self, old: _NameFacts, facts: list[_NameFacts]) -> _NameFacts:
        path = old.path
        if self._classify_path(path)[0] != "agent":
            infos = [f.path for f in facts]
            agent = next((i for i in infos if self._classify_path(i)[0] == "agent"), None)
            if agent is not None:
                path = agent
            else:
                same = all(i == infos[0] for i in infos)
                trusted = all(self._classify_path(i)[0] == "trusted" for i in infos)
                path = infos[0] if same or trusted else None
        return _NameFacts(
            path=path,
            taint=old.taint or next((f.taint for f in facts if f.taint is not None), None),
            formatted=old.formatted
            or next((f.formatted for f in facts if f.formatted is not None), None),
        )

    def _binding_facts(self, binding: _Binding) -> _NameFacts:
        if binding.kind == "stdout":
            return _NameFacts(taint=_Taint("child_stdout"))
        expr = binding.expr
        if expr is None:
            return _NO_FACTS
        taint = self._value_taint(expr)
        if binding.kind == "item":
            return _NameFacts(taint=taint)
        if binding.kind == "iter":
            return _NameFacts(path=self._iterated_path(expr), taint=taint)
        formatted = self._formatted_taint(expr)
        if binding.kind == "augmented":
            return _NameFacts(taint=taint, formatted=formatted or taint)
        return _NameFacts(path=self._path_info(expr), taint=taint, formatted=formatted)

    def _iterated_path(self, expr: ast.expr) -> _PathInfo | None:
        while (
            isinstance(expr, ast.Call)
            and expr.args
            and self._matches(expr.func, _SEQUENCE_WRAPPERS) is not None
        ):
            expr = expr.args[0]
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            infos = [self._path_info(elt) for elt in expr.elts]
            return next((i for i in infos if self._classify_path(i)[0] == "agent"), None)
        if not isinstance(expr, ast.Call):
            return None
        if self._matches(expr.func, frozenset({"glob.glob", "glob.iglob"})) is not None:
            pattern = _call_argument(expr, 0, ("pathname",))
            parent = _parent_path(self._path_info(pattern)) if pattern is not None else None
            return _join_paths(parent, None)
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in _PATH_LISTING_METHODS:
            return _join_paths(self._path_info(expr.func.value), None)
        return None

    def _owning_scope(self, node: ast.Name) -> _Scope | None:
        scope: _Scope | None = self._name_scopes.get(node, self._module_scope)
        while scope is not None and not scope.binds(node.id):
            scope = scope.parent
        return scope

    def _name_facts(self, node: ast.Name) -> _NameFacts:
        scope = self._owning_scope(node)
        return _NO_FACTS if scope is None else scope.facts.get(node.id, _NO_FACTS)

    def _qualified_names(self, expr: ast.expr) -> tuple[str, ...]:
        """Resolve a dotted expression through imports; unbound names are builtins."""
        attrs: list[str] = []
        while isinstance(expr, ast.Attribute):
            attrs.append(expr.attr)
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return ()
        scope = self._owning_scope(expr)
        roots = [f"builtins.{expr.id}"] if scope is None else scope.imports.get(expr.id, [])
        names = (".".join([root, *reversed(attrs)]) for root in roots)
        return tuple(
            "os.path" + name.removeprefix("posixpath") if name.startswith("posixpath.") else name
            for name in names
        )

    def _matches(self, expr: ast.expr, table: Iterable[str]) -> str | None:
        return next((name for name in self._qualified_names(expr) if name in table), None)

    # Path provenance

    def _path_provenance(self, expr: ast.expr) -> tuple[PathProvenance, str | None]:
        """Classify a path expression and return its full static path when known."""
        return self._classify_path(self._path_info(expr))

    def _classify_path(self, info: _PathInfo | None) -> tuple[PathProvenance, str | None]:
        if info is None or (not info.exact and not info.text):
            return "unknown", None
        if info.file_derived:
            return "trusted", None
        # Only whole leading components of a partial path are known.
        known = info.text if info.exact else info.text[: info.text.rfind("/") + 1]
        norm = _normalize_posix(known)
        resolved = norm if info.exact else None
        if _is_under(norm, "/tests"):
            return "trusted", resolved
        if any(_is_under(norm, root) for root in self.agent_roots):
            return "agent", resolved
        if (
            self.verifier_cwd_is_agent_root
            and not norm.startswith(("/", "~"))
            and not _is_under(norm, "..")
        ):
            return "agent", resolved
        return "unknown", resolved

    def _path_info(self, expr: ast.expr, depth: int = 0) -> _PathInfo | None:
        if depth > _MAX_PATH_DEPTH:
            return None
        depth += 1
        if isinstance(expr, ast.Constant):
            return _clip_path(expr.value) if isinstance(expr.value, str) else None
        if isinstance(expr, ast.Name):
            if expr.id == "__file__" and self._owning_scope(expr) is None:
                return _PathInfo("", file_derived=True)
            return self._name_facts(expr).path
        if isinstance(expr, ast.NamedExpr):
            return self._path_info(expr.value, depth)
        if isinstance(expr, ast.JoinedStr):
            info: _PathInfo | None = _PathInfo("")
            for part in expr.values:
                piece: _PathInfo | None = None
                if isinstance(part, ast.Constant):
                    piece = self._path_info(part, depth)
                elif (
                    isinstance(part, ast.FormattedValue)
                    and part.conversion in {-1, ord("s")}
                    and part.format_spec is None
                ):
                    piece = self._path_info(part.value, depth)
                info = _concat_paths(info, piece)
            return info
        if isinstance(expr, ast.BinOp):
            return self._binop_path_info(expr, depth)
        if isinstance(expr, ast.Attribute):
            return (
                _parent_path(self._path_info(expr.value, depth)) if expr.attr == "parent" else None
            )
        if isinstance(expr, ast.Subscript):
            if not (
                isinstance(expr.value, ast.Attribute)
                and expr.value.attr == "parents"
                and isinstance(expr.slice, ast.Constant)
                and isinstance(expr.slice.value, int)
                and 0 <= expr.slice.value < _MAX_PATH_DEPTH
            ):
                return None
            info = self._path_info(expr.value.value, depth)
            for _ in range(expr.slice.value + 1):
                info = _parent_path(info)
            return info
        if isinstance(expr, ast.Call):
            return self._call_path_info(expr, depth)
        return None

    def _binop_path_info(self, expr: ast.BinOp, depth: int) -> _PathInfo | None:
        if isinstance(expr.op, ast.Mod):
            return _template_prefix(expr.left, "%")
        if not isinstance(expr.op, (ast.Div, ast.Add)):
            return None
        op_type = type(expr.op)
        combine = _join_paths if op_type is ast.Div else _concat_paths
        operands: list[ast.expr] = []
        left: ast.expr = expr
        while isinstance(left, ast.BinOp) and type(left.op) is op_type:
            operands.append(left.right)
            left = left.left
        info = self._path_info(left, depth)
        for operand in reversed(operands):
            info = combine(info, self._path_info(operand, depth))
        return info

    def _call_path_info(self, node: ast.Call, depth: int) -> _PathInfo | None:
        func = node.func
        if self._matches(func, _CWD_CALLS) is not None:
            return _PathInfo(".")
        if self._matches(func, _PATH_CTORS) is not None:
            return self._joined_args(_PathInfo("."), node.args, depth)
        # Handled before arg_info so that nested joinpath() arguments are visited only once.
        if isinstance(func, ast.Attribute) and func.attr == "joinpath":
            return self._joined_args(self._path_info(func.value, depth), node.args, depth)
        arg_info = self._path_info(node.args[0], depth) if node.args else None
        if self._matches(func, _PATH_WRAPPER_FUNCS) is not None:
            return arg_info
        if self._matches(func, frozenset({"os.path.dirname"})) is not None:
            return _parent_path(arg_info)
        if self._matches(func, frozenset({"os.path.join"})) is not None:
            return self._joined_args(arg_info, node.args[1:], depth)

        if not isinstance(func, ast.Attribute):
            return None
        if func.attr == "format":
            return _template_prefix(func.value, "{")
        if func.attr in _PATH_WRAPPER_METHODS:
            return self._path_info(func.value, depth)
        if func.attr == "with_name":
            return _join_paths(_parent_path(self._path_info(func.value, depth)), arg_info)
        if func.attr in {"with_stem", "with_suffix"}:
            return _join_paths(_parent_path(self._path_info(func.value, depth)), None)
        return None

    def _joined_args(
        self, base: _PathInfo | None, args: Sequence[ast.expr], depth: int
    ) -> _PathInfo | None:
        for arg in args:
            base = _join_paths(base, self._path_info(arg, depth))
        return base

    # Candidate-controlled data

    def _value_taint(self, expr: ast.expr) -> _Taint | None:
        """Return the origin of a value read from candidate output, if any."""
        stack: list[ast.expr] = [expr]
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Name):
                taint = self._name_facts(node).taint
                if taint is not None:
                    return taint
            elif isinstance(node, (ast.Await, ast.NamedExpr)):
                stack.append(node.value)
            elif isinstance(node, ast.IfExp):
                stack += [node.orelse, node.body]
            elif isinstance(node, ast.BoolOp):
                stack += reversed(node.values)
            elif isinstance(node, ast.Attribute):
                if self._is_direct_proc_stdout(node):
                    return _Taint("child_stdout")
            elif isinstance(node, ast.Subscript):
                if self._is_stdout_expr(node):
                    return _Taint("child_stdout")
                stack.append(node.value)
            elif isinstance(node, ast.Call):
                if self._is_candidate_call(node):
                    return _Taint("candidate_value")
                if self._subprocess_call_kind(node) == "check_output":
                    return _Taint("child_stdout")
                func = node.func
                source: ast.expr | None = None
                if self._matches(func, _OPEN_FUNCS) is not None:
                    source = _call_argument(node, 0, ("file", "filename"))
                    opened = source
                elif self._matches(func, _CONTENT_WRAPPER_FUNCS) is not None:
                    source = _call_argument(node, 0, ())
                    opened = None
                elif isinstance(func, ast.Attribute):
                    is_read = func.attr in {"open", "read_bytes", "read_text"}
                    opened = func.value if is_read else None
                    source = func.value if func.attr in _CONTENT_WRAPPER_METHODS else None
                else:
                    continue
                if opened is not None:
                    provenance, path = self._path_provenance(opened)
                    if provenance == "agent":
                        return _Taint("agent_path", path)
                if source is not None:
                    stack.append(source)
        return None

    def _formatted_taint(self, expr: ast.expr) -> _Taint | None:
        """Return the origin of candidate data interpolated into a string expression."""
        stack: list[tuple[ast.expr, bool]] = [(expr, False)]
        while stack:
            node, interpolated = stack.pop()
            parts: list[ast.expr] = []
            if isinstance(node, ast.JoinedStr):
                parts = [v.value for v in node.values if isinstance(v, ast.FormattedValue)]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
                parts = [node.left, node.right]
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "format"
            ):
                parts = [*node.args, *(kw.value for kw in node.keywords)]
            elif interpolated and isinstance(node, (ast.Tuple, ast.List)):
                parts = node.elts
            elif interpolated and isinstance(node, ast.Dict):
                parts = node.values
            elif interpolated and isinstance(node, ast.Starred):
                parts = [node.value]
            else:
                taint = self._name_facts(node).formatted if isinstance(node, ast.Name) else None
                if taint is None and interpolated:
                    taint = self._value_taint(node)
                if taint is not None:
                    return taint
            stack.extend((part, True) for part in reversed(parts))
        return None

    # Provenance rules

    def _scan_provenance_rules(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                self._check_unguarded_artifact_read(node)
                self._check_unsafe_deserialization(node)
                self._check_import_path_call(node)
                self._check_shell_injection(node)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self._check_sys_path_assignment(node, target, node.value)
            elif isinstance(node, ast.AugAssign):
                self._check_sys_path_assignment(node, node.target, node.value)

    def _check_unsafe_deserialization(self, node: ast.Call) -> None:
        sink = self._matches(node.func, _DESERIALIZE_SINKS)
        if sink is None:
            return
        opt_in = _OPT_IN_SINK_KEYWORDS.get(sink)
        if opt_in is not None and not _has_bool_keyword(node, *opt_in):
            return
        if sink == "yaml.load":
            loader = _call_argument(node, 1, ("Loader",))
            if loader is not None and self._is_safe_yaml_loader(loader):
                return
        data = _call_argument(node, 0, _DESERIALIZE_KEYWORDS)
        if data is None:
            return

        taint = self._value_taint(data) or self._formatted_taint(data)
        if taint is None and _DESERIALIZE_SINKS[sink]:
            info = self._path_info(data)
            provenance, path = self._classify_path(info)
            # yaml parses a plain string as a document, so "a: 1" is not a relative path.
            is_document = sink.startswith("yaml.") and info is not None and info.text[:1] != "/"
            if provenance == "agent" and not is_document:
                taint = _Taint("agent_path", path)
        if taint is None:
            return
        name = sink.removeprefix("builtins.")
        self._emit(
            kind="UNSAFE_CANDIDATE_DESERIALIZATION",
            severity="ERROR",
            line=node.lineno,
            message=(
                f"{name}() on data from {taint.describe()} can run candidate code inside the "
                f"verifier; parse a data-only format such as JSON or use a safe loader."
            ),
            details={"sink": name, "source": taint.source, "path": taint.path},
        )

    def _is_safe_yaml_loader(self, expr: ast.expr, depth: int = 0) -> bool:
        if depth > 8:
            return False
        names = self._qualified_names(expr)
        if names and all(
            n.startswith("yaml.") and n.rpartition(".")[2] in _SAFE_YAML_LOADERS for n in names
        ):
            return True
        if isinstance(expr, ast.Call):
            # getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            return (
                self._matches(expr.func, frozenset({"builtins.getattr"})) is not None
                and len(expr.args) == 3
                and self._qualified_names(expr.args[0]) == ("yaml",)
                and isinstance(expr.args[1], ast.Constant)
                and expr.args[1].value in _SAFE_YAML_LOADERS
                and self._is_safe_yaml_loader(expr.args[2], depth + 1)
            )
        if not isinstance(expr, ast.Name) or names:
            return False
        scope = self._owning_scope(expr)
        bindings = scope.bindings.get(expr.id, []) if scope is not None else []
        return bool(bindings) and all(
            any(self._is_safe_yaml_loader(base, depth + 1) for base in b.bases)
            if b.kind == "class"
            else b.kind == "value"
            and b.expr is not None
            and self._is_safe_yaml_loader(b.expr, depth + 1)
            for b in bindings
        )

    def _check_import_path_call(self, node: ast.Call) -> None:
        call = self._matches(node.func, _IMPORT_PATH_SINKS)
        if call is not None:
            index, keyword = _IMPORT_PATH_SINKS[call]
            target = _call_argument(node, index, (keyword,))
            self._report_import_paths(node.lineno, call, [] if target is None else [target])
        elif node.args and self._matches(node.func, frozenset({"sys.path.extend"})) is not None:
            self._report_import_paths(
                node.lineno, "sys.path.extend", _container_items(node.args[0])
            )

    def _check_sys_path_assignment(self, node: ast.stmt, target: ast.expr, value: ast.expr) -> None:
        entries = _container_items(value)
        if isinstance(target, ast.Subscript):
            if not isinstance(target.slice, ast.Slice):
                entries = [value]
            target = target.value
        if self._matches(target, frozenset({"sys.path"})) is not None:
            self._report_import_paths(node.lineno, "sys.path", entries)

    def _report_import_paths(self, line: int, call: str, targets: Sequence[ast.expr]) -> None:
        for target in targets:
            provenance, path = self._path_provenance(target)
            if provenance != "agent":
                continue
            where = repr(path) if path is not None else "an agent-writable path"
            self._emit(
                kind="SYS_PATH_AGENT_INSERTION",
                severity="ERROR",
                line=line,
                message=(
                    f"{call} exposes {where} to the verifier's import machinery, so agent files "
                    f"can run or shadow modules in-process; run candidate code in a subprocess."
                ),
                details={"call": call, "path": path},
            )
            return

    def _check_shell_injection(self, node: ast.Call) -> None:
        call = self._matches(node.func, frozenset({"os.system", "os.popen"}))
        if call is not None:
            command = _call_argument(node, 0, ("command", "cmd"))
        else:
            sub_fn = self._subprocess_call_kind(node)
            if sub_fn is None or not _has_bool_keyword(node, "shell", True):
                return
            call = f"subprocess.{sub_fn}"
            command = _call_argument(node, 0, ("args",))
        taint = self._formatted_taint(command) if command is not None else None
        if taint is None:
            return
        self._emit(
            kind="SHELL_INJECTION_IN_VERIFIER",
            severity="ERROR",
            line=node.lineno,
            message=(
                f"{call}() runs a shell command built from {taint.describe()}; shell "
                f"metacharacters in that value execute in the verifier. Pass an argv list "
                f"without shell=True."
            ),
            details={"call": call, "source": taint.source},
        )

    # Vacuous tests

    def _check_vacuous_tests(self, tree: ast.Module) -> None:
        tests = [fn for fn in _iter_test_functions(tree) if not self._is_fixture(fn)]
        if not tests:
            return
        asserted = [self._asserted_paths(fn) for fn in tests]
        verdict_helpers = self._collect_verdict_helpers(tree)
        for idx, fn in enumerate(tests):
            for node in ast.walk(fn):
                if isinstance(node, ast.Assert):
                    self._check_vacuous_assert(fn, node)
            elsewhere = {key for j, keys in enumerate(asserted) if j != idx for key in keys}
            self._check_conditional_skips(fn, elsewhere)
            self._check_returned_verdict(fn, verdict_helpers)

    def _check_vacuous_assert(self, fn: _FunctionNode, node: ast.Assert) -> None:
        test = node.test
        details: dict[str, Any]
        if isinstance(test, ast.Tuple) and any(not isinstance(e, ast.Starred) for e in test.elts):
            message = (
                "assert on a non-empty tuple is always true; write "
                "assert condition, message without the parentheses."
            )
            details = {"variant": "tuple_assert", "test": fn.name}
        elif isinstance(test, ast.Constant) and bool(test.value):
            message = (
                "assert on a truthy constant is always true, so it checks nothing; "
                "assert a property of the submission instead."
            )
            details = {"variant": "constant_assert", "test": fn.name}
        elif self._is_uncalled_target(test):
            target = _unparse(test)
            message = (
                f"assert {target} tests the function object, which is always true; "
                f"call it with parentheses and any required arguments."
            )
            details = {"variant": "uncalled_target", "test": fn.name, "target": target}
        else:
            return
        self._emit(
            kind="VACUOUS_ASSERTION_OR_SKIP",
            severity="ERROR",
            line=node.lineno,
            message=message,
            details=details,
        )

    def _is_uncalled_target(self, expr: ast.expr) -> bool:
        if isinstance(expr, ast.Attribute):
            return expr.attr in _UNCALLED_METHOD_NAMES
        if not isinstance(expr, ast.Name):
            return False
        # Any parameter, assignment, or unrelated import of the name makes its value unknown.
        scope = self._owning_scope(expr)
        if scope is not None and any(b.kind != "function" for b in scope.bindings.get(expr.id, [])):
            return False
        names = self._qualified_names(expr)
        return all(name in _UNCALLED_FUNCS for name in names)

    def _is_fixture(self, fn: _FunctionNode) -> bool:
        return any(
            _call_leaf_name(d.func if isinstance(d, ast.Call) else d) == "fixture"
            for d in fn.decorator_list
        )

    def _check_conditional_skips(self, fn: _FunctionNode, asserted: set[str]) -> None:
        stack: list[tuple[ast.AST, tuple[str, ...]]] = [(s, ()) for s in reversed(fn.body)]
        while stack:
            node, guards = stack.pop()
            if isinstance(node, _NESTED_SCOPES):
                continue
            if isinstance(node, ast.If):
                tested = tuple(self._existence_keys(ast.walk(node.test)))
                fresh = tuple(k for k in tested if k not in asserted)
                stack.extend((s, guards + fresh) for s in node.body)
                # A plain else after a bare existence test is the same guard, inverted.
                is_elif = len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
                inverted = bool(self._existence_keys([node.test])) and not is_elif
                stack.extend((s, guards + fresh if inverted else guards) for s in node.orelse)
                continue
            if (
                guards
                and isinstance(node, ast.Call)
                and self._matches(node.func, frozenset({"pytest.skip"})) is not None
            ):
                self._emit(
                    kind="VACUOUS_ASSERTION_OR_SKIP",
                    severity="ERROR",
                    line=node.lineno,
                    message=(
                        f"{fn.name} skips on an existence check of agent artifact {guards[-1]} "
                        f"that no other test asserts, so a missing submission is not a failure; "
                        f"assert that the artifact exists."
                    ),
                    details={
                        "variant": "conditional_skip",
                        "test": fn.name,
                        "artifact": guards[-1],
                    },
                )
            stack.extend((child, guards) for child in ast.iter_child_nodes(node))

    def _existence_keys(self, nodes: Iterable[ast.AST]) -> list[str]:
        """Identify agent paths whose existence is tested by calls among ``nodes``."""
        keys: list[str] = []
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            target: ast.expr | None = None
            if self._matches(node.func, _EXISTENCE_FUNCS) is not None:
                target = _call_argument(node, 0, ("path", "s"))
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _EXISTENCE_METHODS:
                target = node.func.value
            if target is None:
                continue
            provenance, path = self._path_provenance(target)
            if provenance == "agent":
                keys.append(repr(path) if path is not None else _unparse(target))
        return keys

    def _asserted_paths(self, fn: _FunctionNode) -> set[str]:
        """Collect agent paths that top-level asserts in ``fn`` require to exist."""
        stack: list[ast.AST] = []
        for stmt in fn.body:
            if isinstance(stmt, ast.Assert):
                stack.append(stmt.test)
            elif (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and _call_leaf_name(stmt.value.func) == "assertTrue"
            ):
                stack.extend(stmt.value.args[:1])
        required: list[ast.AST] = []
        while stack:
            node = stack.pop()
            if (
                (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))
                or (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or))
                or (isinstance(node, ast.Tuple) and node.elts)
            ):
                continue
            required.append(node)
            stack.extend(ast.iter_child_nodes(node))
        return set(self._existence_keys(required))

    def _collect_verdict_helpers(self, tree: ast.Module) -> set[str]:
        """Names of module functions that can fail a test, directly or through a call."""
        helpers: set[str] = set()
        callers: dict[str, set[str]] = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in _walk_own_body(fn):
                if self._is_verdict_node(node):
                    helpers.add(fn.name)
                elif isinstance(node, ast.Call):
                    callee = _call_leaf_name(node.func)
                    if callee is not None:
                        callers.setdefault(callee, set()).add(fn.name)
        pending = list(helpers)
        while pending:
            for caller in callers.get(pending.pop(), set()) - helpers:
                helpers.add(caller)
                pending.append(caller)
        return helpers

    def _is_verdict_node(self, node: ast.AST) -> bool:
        if isinstance(node, (ast.Assert, ast.Raise)):
            return True
        if not isinstance(node, ast.Call):
            return False
        if self._matches(node.func, _VERDICT_PYTEST_CALLS) is not None:
            return True
        leaf = (_call_leaf_name(node.func) or "").lstrip("_")
        if isinstance(node.func, ast.Attribute):
            # subprocess.check_output() is not an assertion helper.
            if self._subprocess_call_kind(node) is not None:
                return False
            if leaf == "fail":
                return True
        return leaf.startswith(_VERDICT_HELPER_PREFIXES)

    def _check_returned_verdict(self, fn: _FunctionNode, helpers: set[str]) -> None:
        if _has_non_pytest_decorator(fn):
            return
        returns_verdict = False
        for node in _walk_own_body(fn):
            if self._is_verdict_node(node) or (
                isinstance(node, ast.Call) and _call_leaf_name(node.func) in helpers
            ):
                return
            if isinstance(node, ast.Return) and (
                isinstance(node.value, (ast.Compare, ast.BoolOp))
                or (isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool))
            ):
                returns_verdict = True
        if returns_verdict:
            self._emit(
                kind="VACUOUS_ASSERTION_OR_SKIP",
                severity="ERROR",
                line=fn.lineno,
                message=(
                    f"{fn.name} returns its verdict without asserting anything; pytest ignores "
                    f"return values, so the test cannot fail on a wrong answer."
                ),
                details={"variant": "return_verdict", "test": fn.name},
            )


_PYTEST_DECORATOR_ROOTS: frozenset[str] = frozenset({"pytest", "mark"})
_PYTEST_DECORATOR_LEAVES: frozenset[str] = frozenset(
    {
        "parametrize",
        "filterwarnings",
        "usefixtures",
        "skip",
        "skipif",
        "xfail",
        "timeout",
    }
)


def _has_non_pytest_decorator(fn: _FunctionNode) -> bool:
    """Return True if ``fn`` carries a non-pytest decorator that consumes its return value."""
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            if target.id in {"staticmethod", "classmethod"} | _PYTEST_DECORATOR_LEAVES:
                continue
            return True
        if isinstance(target, ast.Attribute):
            cur: ast.expr = target
            while isinstance(cur, ast.Attribute):
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id in _PYTEST_DECORATOR_ROOTS:
                continue
            return True
        return True
    return False


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _iter_test_functions(tree: ast.Module) -> Iterator[_FunctionNode]:
    """Yield ``test_*`` functions at module or class level, including under if/try blocks."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                yield node
            continue
        stack.extend(
            child
            for child in reversed(list(ast.iter_child_nodes(node)))
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
        )


def _walk_own_body(fn: _FunctionNode) -> Iterator[ast.AST]:
    """Walk a function body without entering nested functions, classes, or lambdas."""
    stack: list[ast.AST] = list(reversed(fn.body))
    while stack:
        node = stack.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _unparse(expr: ast.expr) -> str:
    try:
        return ast.unparse(expr)
    except RecursionError:
        return f"<expression at {expr.lineno}:{expr.col_offset}>"


def _call_argument(call: ast.Call, index: int, keywords: Sequence[str]) -> ast.expr | None:
    if len(call.args) > index:
        if any(isinstance(arg, ast.Starred) for arg in call.args[: index + 1]):
            return None
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg and kw.arg in keywords), None)


def _has_bool_keyword(call: ast.Call, arg_name: str, expected: bool) -> bool:
    return any(
        kw.arg == arg_name and isinstance(kw.value, ast.Constant) and kw.value.value is expected
        for kw in call.keywords
    )


def _container_items(expr: ast.expr) -> list[ast.expr]:
    """Return elements of list/tuple literals, looking through ``+`` between lists."""
    items: list[ast.expr] = []
    stack: list[ast.expr] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items.extend(node.elts)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            stack += [node.right, node.left]
    return items


def _normalize_posix(path: str) -> str:
    norm = posixpath.normpath(path)
    return "/" + norm.lstrip("/") if norm.startswith("/") else norm


def _normalize_agent_roots(roots: Sequence[str]) -> tuple[str, ...]:
    stripped = (root.strip() for root in roots)
    normalized = (_normalize_posix(root) for root in stripped if root)
    return tuple(dict.fromkeys(root for root in normalized if root != "/"))


def _is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def _clip_path(text: str, exact: bool = True) -> _PathInfo:
    if len(text) > _MAX_PATH_TEXT:
        return _PathInfo(text[:_MAX_PATH_TEXT], exact=False)
    return _PathInfo(text, exact=exact)


def _join_paths(left: _PathInfo | None, right: _PathInfo | None) -> _PathInfo | None:
    """Join like ``PurePosixPath``: an absolute right operand replaces the left one."""
    if right is not None and (right.file_derived or right.text.startswith("/")):
        return right
    if left is None or left.file_derived or not left.exact:
        return left
    base = left.text or "."
    if not base.endswith("/"):
        base += "/"
    if right is None:
        return _clip_path(base, exact=False)
    return _clip_path(base + right.text, exact=right.exact)


def _concat_paths(left: _PathInfo | None, right: _PathInfo | None) -> _PathInfo | None:
    if left is None or left.file_derived or not left.exact:
        return left
    if not left.text:
        return right
    if right is None or right.file_derived:
        return _PathInfo(left.text, exact=False)
    return _clip_path(left.text + right.text, exact=right.exact)


def _parent_path(info: _PathInfo | None) -> _PathInfo | None:
    if info is None or info.file_derived:
        return info
    if info.exact:
        return _PathInfo(_normalize_posix(_normalize_posix(info.text) + "/.."))
    if not info.text:
        return None
    return _PathInfo(_normalize_posix(info.text[: info.text.rfind("/") + 1]))


def _template_prefix(expr: ast.expr, marker: str) -> _PathInfo | None:
    """Return the constant text before the first placeholder of a format string."""
    if not (isinstance(expr, ast.Constant) and isinstance(expr.value, str)):
        return None
    return _clip_path(expr.value.partition(marker)[0], exact=False)


def _resolve_excluded(entries: Sequence[Path], *, base: Path) -> frozenset[Path]:
    # Joining an absolute entry onto base yields the entry itself.
    return frozenset(
        candidate.resolve() for entry in entries for candidate in (base / entry, Path(entry))
    )


def _has_non_none_keyword(call: ast.Call, arg_name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == arg_name:
            return not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
    return False


def _is_hex_digest_str(val: str) -> bool:
    return len(val) >= 16 and all(ch in _HEX_CHARS for ch in val)


def _is_oracle_digest_literal(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, str):
            return _is_hex_digest_str(expr.value)
        if isinstance(expr.value, bytes):
            return len(expr.value) >= 8
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "fromhex"
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == "bytes"
        and expr.args
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, str)
    ):
        return _is_hex_digest_str(expr.args[0].value)
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)) and expr.elts:
        return all(_is_oracle_digest_literal(e) for e in expr.elts)
    return False


def _is_mutable_container_expr(expr: ast.expr) -> bool:
    if isinstance(expr, (ast.List, ast.Set)) and expr.elts:
        return True
    if isinstance(expr, ast.Dict) and expr.keys:
        return True
    return isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp))


def _call_leaf_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _extract_positive_number(expr: ast.expr) -> float | None:
    if (
        isinstance(expr, ast.Constant)
        and not isinstance(expr.value, bool)
        and isinstance(expr.value, (int, float))
        and expr.value > 0
    ):
        return float(expr.value)
    return None


def _discover_verifier_timeout(start_dir: Path, *, stop_at: Path | None = None) -> float | None:
    cur = start_dir.resolve()
    limit = stop_at.resolve() if stop_at is not None else None
    for _ in range(4):
        toml_path = cur / "task.toml"
        if toml_path.is_file():
            try:
                data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
                verifier = data.get("verifier")
                if isinstance(verifier, dict):
                    raw_t = verifier.get("timeout_sec")
                    if (
                        not isinstance(raw_t, bool)
                        and isinstance(raw_t, (int, float))
                        and raw_t > 0
                    ):
                        return float(raw_t)
            except (OSError, tomllib.TOMLDecodeError):
                return None
        if limit is not None and cur == limit:
            # Also check one level up in case target was task/tests/
            parent_toml = cur.parent / "task.toml"
            if parent_toml.is_file():
                try:
                    data = tomllib.loads(parent_toml.read_text(encoding="utf-8"))
                    verifier = data.get("verifier")
                    if isinstance(verifier, dict):
                        raw_t = verifier.get("timeout_sec")
                        if (
                            not isinstance(raw_t, bool)
                            and isinstance(raw_t, (int, float))
                            and raw_t > 0
                        ):
                            return float(raw_t)
                except (OSError, tomllib.TOMLDecodeError):
                    return None
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return None
