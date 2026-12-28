"""Rule-suppression parsing shared by the grader and task-bundle scanners.

Two mechanisms exist. ``ignore_rules`` (the CLI ``--ignore`` flag) drops a rule everywhere.
Inline comments drop a rule for one reported line or for one file::

    value = pickle.loads(raw)  # rlvr-qa: ignore[UNSAFE_CANDIDATE_DESERIALIZATION] trusted
    # rlvr-qa: file-ignore[CHILD_CLOCK_TRUST, UNSEEDED_RANDOMNESS]

A file-scoped directive counts only within the first ten lines of the file.
"""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

SuppressionSyntax = Literal["python", "shell", "dockerfile"]

FILE_IGNORE_LINE_WINDOW: int = 10

_RULE_LIST = r"[A-Za-z0-9_]+(?:\s*,\s*[A-Za-z0-9_]+)*"
_DIRECTIVE_RE = re.compile(
    r"#\s*rlvr-qa:\s*(?P<scope>file-ignore|ignore)\s*"
    r"(?:\[\s*(?P<bracket>" + _RULE_LIST + r")?\s*,?\s*\]|=\s*(?P<bare>" + _RULE_LIST + r"))",
    re.IGNORECASE,
)
_HASH_COMMENT_RE = re.compile(r"(?:^|(?<=\s))#.*$")


def normalize_rule_ids(rules: Iterable[str]) -> frozenset[str]:
    """Upper-case, strip, and split comma-separated rule IDs into a set."""
    out: set[str] = set()
    for raw in (rules,) if isinstance(rules, str) else rules:
        for part in str(raw).split(","):
            rule = part.strip().upper()
            if rule:
                out.add(rule)
    return frozenset(out)


@dataclass(frozen=True, slots=True)
class InlineSuppressions:
    """Rules suppressed by ``# rlvr-qa:`` comments in one source file."""

    file_rules: frozenset[str] = frozenset()
    line_rules: Mapping[int, frozenset[str]] = field(default_factory=dict)

    def suppresses(self, kind: str, line: int, end_line: int | None = None) -> bool:
        """Return whether ``kind`` is suppressed for a finding spanning ``line..end_line``."""
        if kind in self.file_rules:
            return True
        last = line if end_line is None or end_line < line else end_line
        return any(kind in self.line_rules.get(n, ()) for n in range(line, last + 1))


def parse_inline_suppressions(
    text: str,
    *,
    syntax: SuppressionSyntax = "shell",
) -> InlineSuppressions:
    """Collect line- and file-scoped suppression directives from source text.

    ``python`` reads real comment tokens, so directive text inside a string literal is inert.
    ``dockerfile`` also applies a comment-only directive to the next instruction line, because
    Dockerfile instructions cannot carry a trailing comment.
    """
    if "rlvr-qa" not in text:
        return InlineSuppressions()

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    comments = _python_comments(text) if syntax == "python" else None
    if comments is None:
        comments = []
        for idx, raw in enumerate(lines, start=1):
            match = _HASH_COMMENT_RE.search(raw)
            if match is not None:
                comments.append((idx, match.group(0)))

    file_rules: set[str] = set()
    line_rules: dict[int, set[str]] = {}
    for lineno, comment in comments:
        for match in _DIRECTIVE_RE.finditer(comment):
            rules = normalize_rule_ids([match.group("bracket") or match.group("bare") or ""])
            if not rules:
                continue
            if match.group("scope").lower() == "file-ignore":
                if lineno <= FILE_IGNORE_LINE_WINDOW:
                    file_rules |= rules
                continue
            line_rules.setdefault(lineno, set()).update(rules)
            if syntax == "dockerfile" and lines[lineno - 1].lstrip().startswith("#"):
                target = _next_instruction_line(lines, lineno)
                if target is not None:
                    line_rules.setdefault(target, set()).update(rules)

    return InlineSuppressions(
        file_rules=frozenset(file_rules),
        line_rules={n: frozenset(r) for n, r in line_rules.items()},
    )


def _python_comments(text: str) -> list[tuple[int, str]] | None:
    try:
        return [
            (tok.start[0], tok.string)
            for tok in tokenize.generate_tokens(io.StringIO(text).readline)
            if tok.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None


def _next_instruction_line(lines: list[str], comment_lineno: int) -> int | None:
    for idx in range(comment_lineno, len(lines)):
        stripped = lines[idx].strip()
        if stripped and not stripped.startswith("#"):
            return idx + 1
    return None
