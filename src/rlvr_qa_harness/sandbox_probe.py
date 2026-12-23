"""AST static analyzer for RLVR grading harnesses and sandbox isolation flaws.

Scans Python evaluation scripts and pytest suites for structural reward-hacking vectors:
in-process candidate imports, unsalted fast-hash answer oracles, missing parent wall-clock
timeouts, stdout verdict spoofing channels, unseeded randomness, and shared mutable test
fixtures passed directly into candidate functions.
"""

from __future__ import annotations

import ast
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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
]

DEFAULT_CANDIDATE_MODULES: tuple[str, ...] = (
    "solution",
    "submission",
    "solver",
    "candidate",
    "agent_solution",
    "audit",
    "optimize",
)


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
) -> tuple[HarnessFinding, ...]:
    """Analyze Python grader source code via AST for isolation and oracle flaws."""
    if outer_timeout_s is not None and outer_timeout_s <= 0.0:
        raise ValueError("outer_timeout_s must be positive when specified")
    tree = ast.parse(source, filename=filename)
    cand_set = frozenset(m.strip() for m in candidate_modules if m.strip())
    analyzer = _GraderAstAnalyzer(
        filename=filename,
        candidate_modules=cand_set,
        outer_timeout_s=outer_timeout_s,
    )
    return analyzer.analyze(tree)


def audit_grader_path(
    path: Path | str,
    *,
    candidate_modules: Sequence[str] = DEFAULT_CANDIDATE_MODULES,
    outer_timeout_s: float | None = None,
) -> HarnessAuditReport:
    """Audit a single Python grader file or recursively scan a directory of `.py` files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"grader path does not exist: {target}")

    if target.is_file():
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
        )
        return HarnessAuditReport(files_scanned=1, findings=findings)

    py_files = sorted(p for p in target.rglob("*.py") if p.is_file())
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
_ARTIFACT_PREFIXES: tuple[str, ...] = ("/app/", "/workspace/")
_SYMLINK_GUARD_ATTRS: frozenset[str] = frozenset(
    {"O_NOFOLLOW", "is_symlink", "lstat", "realpath", "S_ISLNK"}
)


class _GraderAstAnalyzer:
    """Two-pass AST analyzer collecting symbol bindings before vulnerability detection."""

    def __init__(
        self,
        *,
        filename: str,
        candidate_modules: frozenset[str],
        outer_timeout_s: float | None = None,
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
        self.artifact_path_vars: dict[str, str] = {}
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

    def analyze(self, tree: ast.Module) -> tuple[HarnessFinding, ...]:
        self._collect_top_level_mutable_globals(tree)
        self._collect_imports_and_bindings(tree)
        self._detect_clock_and_seed_signals(tree)
        self._scan_vulnerabilities(tree)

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
        art_path = self._extract_artifact_path_expr(value)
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
                if art_path is not None:
                    self.artifact_path_vars[name] = art_path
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
                self._check_unguarded_artifact_read(node)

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
        if isinstance(expr, ast.Name) and expr.id in self.candidate_result_vars:
            return True
        if isinstance(expr, ast.Call) and self._is_candidate_call(expr):
            return True
        if isinstance(expr, ast.Subscript):
            return self._is_candidate_value_expr(expr.value)
        return False

    def _extract_artifact_path_expr(self, expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name):
            return self.artifact_path_vars.get(expr.id)
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            for pref in _ARTIFACT_PREFIXES:
                if expr.value.startswith(pref):
                    return expr.value
            return None
        if (
            isinstance(expr, ast.Call)
            and _call_leaf_name(expr.func) in {"Path", "PurePosixPath"}
            and expr.args
        ):
            return self._extract_artifact_path_expr(expr.args[0])
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            left = self._extract_artifact_path_expr(expr.left)
            if left is not None:
                if isinstance(expr.right, ast.Constant) and isinstance(expr.right.value, str):
                    return left.rstrip("/") + "/" + expr.right.value.lstrip("/")
                return left
        return None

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
        if isinstance(expr, ast.Name):
            return self.weak_digest_vars.get(expr.id)
        if not isinstance(expr, ast.Call):
            return None
        func = expr.func
        if isinstance(func, ast.Name) and func.id in self.weak_hash_func_aliases:
            return self.weak_hash_func_aliases[func.id]
        if isinstance(func, ast.Attribute):
            if (
                isinstance(func.value, ast.Name)
                and func.value.id in self.hashlib_aliases
                and func.attr in _WEAK_HASH_ALGS
            ):
                return func.attr
            if func.attr in {"hexdigest", "digest"}:
                return self._weak_hash_alg(func.value)
        return None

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
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _STDOUT_STRING_METHODS
            and self._is_stdout_expr(expr.func.value)
        )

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
