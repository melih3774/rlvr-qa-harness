"""Dockerfile instruction parser and stage graph used by the task-bundle audit.

The parser reads logical instructions (parser directives, line continuations, comments,
heredocs), evaluates ``WORKDIR`` / ``ENV`` / ``ARG`` per stage, and records ``COPY`` / ``ADD`` /
``RUN`` operations in order. It never builds or pulls an image.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field

_ESCAPE_DIRECTIVE_RE = re.compile(r"^#\s*escape\s*=\s*(\S)\s*$", re.IGNORECASE)
_PARSER_DIRECTIVE_RE = re.compile(r"^#\s*[A-Za-z]+\s*=")
_HEREDOC_RE = re.compile(r"<<(-?)(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
_MAX_EXPAND_CHARS = 8192
_VAR_RE = re.compile(
    r"\\\$"
    r"|\$\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?:(?P<op>:?[-+])(?P<alt>[^}]*))?\}"
    r"|\$(?P<plain>[A-Za-z_][A-Za-z0-9_]*)"
)


@dataclass(frozen=True, slots=True)
class DockerInstruction:
    """One logical Dockerfile instruction with its physical line span."""

    keyword: str
    args: str
    line: int
    end_line: int


@dataclass(frozen=True, slots=True)
class CopyOp:
    """Evaluated ``COPY`` / ``ADD`` instruction."""

    keyword: str
    line: int
    end_line: int
    sources: tuple[str, ...]
    dest: str
    dest_is_dir: bool
    from_ref: str | None
    workdir: str | None


@dataclass(frozen=True, slots=True)
class RunOp:
    """Evaluated ``RUN`` instruction (shell text, not executed)."""

    line: int
    end_line: int
    command: str
    workdir: str | None
    mounts: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EnvSet:
    """One ``ENV`` or ``ARG`` binding. ``build_arg`` marks a value supplied at build time."""

    kind: str
    name: str
    value: str
    line: int
    end_line: int
    build_arg: bool


@dataclass(slots=True)
class DockerStage:
    """One build stage with its evaluated final state."""

    index: int
    name: str | None
    base: str
    parent: int | None
    line: int
    final_workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    known_dirs: set[str] = field(default_factory=set)
    ops: list[CopyOp | RunOp] = field(default_factory=list)
    env_sets: list[EnvSet] = field(default_factory=list)
    arg_sets: list[EnvSet] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.name if self.name is not None else str(self.index)


@dataclass(slots=True)
class DockerfileModel:
    """Parsed Dockerfile: instructions, stages, and global ``ARG`` bindings."""

    instructions: tuple[DockerInstruction, ...]
    stages: list[DockerStage]
    global_args: list[EnvSet]

    def ancestry(self, index: int) -> list[int]:
        """Return stage indexes from the root ``FROM`` ancestor down to ``index``."""
        chain: list[int] = []
        cur: int | None = index
        while cur is not None and cur not in chain:
            chain.append(cur)
            cur = self.stages[cur].parent
        chain.reverse()
        return chain

    def resolve_stage(self, ref: str, before: int) -> int | None:
        """Resolve a ``--from=`` / ``FROM`` reference to an earlier stage index."""
        key = ref.strip().lower()
        for stage in reversed(self.stages[:before]):
            if stage.name is not None and stage.name == key:
                return stage.index
        if key.isascii() and key.isdigit() and len(key) <= 6 and int(key) < before:
            return int(key)
        return None

    def reachable(self) -> set[int]:
        """Stages that feed the final stage through ``FROM`` or ``COPY --from``."""
        if not self.stages:
            return set()
        seen: set[int] = set()
        todo = [len(self.stages) - 1]
        while todo:
            idx = todo.pop()
            if idx in seen:
                continue
            seen.add(idx)
            stage = self.stages[idx]
            if stage.parent is not None:
                todo.append(stage.parent)
            for op in stage.ops:
                if isinstance(op, CopyOp) and op.from_ref is not None:
                    src = self.resolve_stage(op.from_ref, idx)
                    if src is not None:
                        todo.append(src)
        return seen


def split_instructions(text: str) -> tuple[DockerInstruction, ...]:
    """Split Dockerfile text into logical instructions."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    escape = "\\"
    for raw in lines:
        stripped = raw.strip()
        match = _ESCAPE_DIRECTIVE_RE.match(stripped)
        if match is not None:
            escape = match.group(1)
            continue
        if not _PARSER_DIRECTIVE_RE.match(stripped):
            break

    out: list[DockerInstruction] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        start = i + 1
        chunks: list[str] = []
        while i < n:
            cur = lines[i].rstrip()
            i += 1
            if cur.endswith(escape):
                chunks.append(cur[: -len(escape)])
                while i < n and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
                    i += 1
                continue
            chunks.append(cur)
            break
        logical = "".join(chunks).strip()
        keyword, _, args = logical.partition(" ")
        if "\t" in keyword:
            keyword, _, tail = logical.partition("\t")
            args = tail
        keyword = keyword.upper()
        args = args.strip()
        if keyword in {"RUN", "COPY", "ADD"}:
            bodies: list[str] = []
            for strip_tabs, delim in _heredoc_markers(args):
                body: list[str] = []
                while i < n:
                    cur = lines[i]
                    i += 1
                    probe = cur.lstrip("\t") if strip_tabs else cur
                    if probe.rstrip() == delim:
                        break
                    body.append(cur)
                bodies.append("\n".join(body))
            if bodies and keyword == "RUN":
                args = args + "\n" + "\n".join(bodies)
        out.append(DockerInstruction(keyword=keyword, args=args, line=start, end_line=i))
    return tuple(out)


def _heredoc_markers(args: str) -> list[tuple[bool, str]]:
    """Find ``<<EOF`` / ``<<-EOF`` / ``<<'EOF'`` markers that sit outside quotes."""
    markers: list[tuple[bool, str]] = []
    quote = ""
    i = 0
    n = len(args)
    while i < n:
        ch = args[i]
        if quote:
            if ch == "\\" and quote == '"':
                i += 1
            elif ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "\\":
            i += 1
        elif args.startswith("<<", i):
            if args.startswith("<<<", i):
                i += 3
                continue
            starts_word = i == 0 or args[i - 1] in " \t"
            match = _HEREDOC_RE.match(args, i) if starts_word else None
            if match is not None:
                markers.append((match.group(1) == "-", match.group(3)))
                i = match.end()
                continue
            i += 1
        i += 1
    return markers


def expand_vars(text: str, scope: Mapping[str, str | None]) -> tuple[str, bool]:
    """Expand ``$NAME`` / ``${NAME}`` / ``${NAME:-x}`` the way the Dockerfile frontend does.

    Returns the expanded text and whether it references an ``ARG`` declared without a default
    (a value supplied only at build time). Such references are kept verbatim.
    """
    uses_build_arg = False
    if len(text) > _MAX_EXPAND_CHARS or "$" not in text:
        return text, False

    def repl(match: re.Match[str]) -> str:
        nonlocal uses_build_arg
        if match.group(0) == "\\$":
            return "$"
        name = match.group("braced") or match.group("plain") or ""
        op = match.group("op")
        alt = match.group("alt") or ""
        declared = name in scope
        value = scope.get(name)
        if declared and value is None:
            uses_build_arg = True
            return "${" + name + "}"
        if op is None:
            return value or ""
        if op.endswith("-"):
            unset = (not value) if op.startswith(":") else (not declared)
            return alt if unset else (value or "")
        is_set = bool(value) if op.startswith(":") else declared
        return alt if is_set else ""

    return _VAR_RE.sub(repl, text)[:_MAX_EXPAND_CHARS], uses_build_arg


def parse_dockerfile(text: str) -> DockerfileModel:
    """Parse Dockerfile text into a stage graph with evaluated per-stage state."""
    instructions = split_instructions(text)
    model = DockerfileModel(instructions=instructions, stages=[], global_args=[])
    global_scope: dict[str, str | None] = {}
    stage: DockerStage | None = None
    scope: dict[str, str | None] = {}

    for ins in instructions:
        if ins.keyword == "FROM":
            tokens = [t for t in _split_words(ins.args) if not t.startswith("--")]
            image_raw = tokens[0] if tokens else ""
            image, _ = expand_vars(image_raw, global_scope)
            name: str | None = None
            if len(tokens) >= 3 and tokens[1].lower() == "as":
                name = tokens[2].lower()
            index = len(model.stages)
            parent = model.resolve_stage(image, index) if image and not image.isdigit() else None
            stage = DockerStage(index=index, name=name, base=image, parent=parent, line=ins.line)
            scope = {}
            if parent is not None:
                src = model.stages[parent]
                stage.final_workdir = src.final_workdir
                stage.env = dict(src.env)
                stage.known_dirs = set(src.known_dirs)
                scope.update(src.env)
            model.stages.append(stage)
            continue

        if ins.keyword == "ARG":
            for token in _split_words(ins.args):
                arg_name, has_default, default = token.partition("=")
                arg_name = arg_name.strip()
                if not arg_name:
                    continue
                value: str | None
                if has_default:
                    value, _ = expand_vars(default, scope if stage is not None else global_scope)
                elif stage is not None and arg_name in global_scope:
                    value = global_scope[arg_name]
                else:
                    value = None
                record = EnvSet(
                    kind="ARG",
                    name=arg_name,
                    value=value or "",
                    line=ins.line,
                    end_line=ins.end_line,
                    build_arg=value is None,
                )
                if stage is None:
                    global_scope[arg_name] = value
                    model.global_args.append(record)
                else:
                    if arg_name not in stage.env:
                        scope[arg_name] = value
                    stage.arg_sets.append(record)
            continue

        if stage is None:
            continue

        if ins.keyword == "ENV":
            for env_name, env_raw in _parse_env_pairs(ins.args):
                env_value, from_build_arg = expand_vars(env_raw, scope)
                stage.env[env_name] = env_value
                scope[env_name] = env_value
                stage.env_sets.append(
                    EnvSet(
                        kind="ENV",
                        name=env_name,
                        value=env_value,
                        line=ins.line,
                        end_line=ins.end_line,
                        build_arg=from_build_arg,
                    )
                )
        elif ins.keyword == "WORKDIR":
            words = _split_words(ins.args)
            raw_dir = words[0] if len(words) == 1 else ins.args.strip()
            target, _ = expand_vars(raw_dir, scope)
            if target:
                stage.final_workdir = _join_posix(stage.final_workdir, target)
                stage.known_dirs.add(stage.final_workdir)
        elif ins.keyword in {"COPY", "ADD"}:
            op = _parse_copy(ins, scope, stage)
            if op is not None:
                stage.ops.append(op)
        elif ins.keyword == "RUN":
            command, mounts = _parse_run(ins.args)
            stage.ops.append(
                RunOp(
                    line=ins.line,
                    end_line=ins.end_line,
                    command=command,
                    workdir=stage.final_workdir,
                    mounts=mounts,
                    env=dict(stage.env),
                )
            )
    return model


def _split_words(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


def _join_posix(base: str | None, target: str) -> str:
    if target.startswith("/"):
        return posixpath.normpath(target)
    return posixpath.normpath(posixpath.join(base or "/", target))


def _parse_env_pairs(args: str) -> list[tuple[str, str]]:
    tokens = _split_words(args)
    if not tokens:
        return []
    if "=" not in tokens[0]:
        return [(tokens[0], " ".join(tokens[1:]))]
    pairs: list[tuple[str, str]] = []
    for token in tokens:
        key, sep, value = token.partition("=")
        if sep and key:
            pairs.append((key, value))
    return pairs


def _parse_copy(
    ins: DockerInstruction,
    scope: Mapping[str, str | None],
    stage: DockerStage,
) -> CopyOp | None:
    rest = ins.args.strip()
    flags: dict[str, str] = {}
    while rest.startswith("--"):
        token, _, rest = rest.partition(" ")
        key, _, value = token[2:].partition("=")
        flags[key.lower()] = value
        rest = rest.lstrip()

    tokens: list[str]
    if rest.startswith("["):
        try:
            parsed = json.loads(rest)
        except (ValueError, RecursionError):
            parsed = None
        tokens = [str(t) for t in parsed] if isinstance(parsed, list) else _split_words(rest)
    else:
        tokens = _split_words(rest)
    tokens = [expand_vars(t, scope)[0] for t in tokens]
    if len(tokens) < 2:
        return None

    raw_dest = tokens[-1]
    sources = tuple(t for t in tokens[:-1] if not t.startswith("<<"))
    dest = _join_posix(stage.final_workdir, raw_dest)
    dest_is_dir = (
        raw_dest.endswith("/")
        or raw_dest in {".", ".."}
        or len(sources) > 1
        or dest in stage.known_dirs
        or dest == "/"
    )
    if dest_is_dir:
        stage.known_dirs.add(dest)
    from_ref = flags.get("from")
    return CopyOp(
        keyword=ins.keyword,
        line=ins.line,
        end_line=ins.end_line,
        sources=sources,
        dest=dest,
        dest_is_dir=dest_is_dir,
        from_ref=from_ref.lower() if from_ref else None,
        workdir=stage.final_workdir,
    )


def _parse_run(args: str) -> tuple[str, tuple[str, ...]]:
    rest = args.lstrip()
    mounts: list[str] = []
    while rest.startswith("--"):
        token, _, rest = rest.partition(" ")
        if token.startswith("--mount="):
            mounts.append(token[len("--mount=") :])
        rest = rest.lstrip()
    if rest.startswith("["):
        try:
            parsed = json.loads(rest.split("\n", 1)[0])
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, list):
            rest = shlex.join(str(t) for t in parsed)
    return rest, tuple(mounts)
