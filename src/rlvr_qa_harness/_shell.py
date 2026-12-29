"""Bounded shell tokenizer, parser, and clause interpreter for ``tests/test.sh``.

The analyzer never executes anything. It tokenizes the script (quotes, comments, line
continuations, heredocs, command substitutions), parses lists, pipelines and the common compound
commands, then walks the tree once while tracking ``set`` options, the working directory,
exported variables and traps. The result is a flat sequence of simple commands, each annotated
with the context it runs in.

The model is deliberately small. Unknown expansions are kept as an ``UNKNOWN`` marker instead
of being guessed, and scripts that use ``eval`` or a dynamic command name are reported as
partially covered.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

UNKNOWN: str = "\x00"
UNKNOWN_CWD: str = "?"

_OPERATORS: tuple[str, ...] = (
    ";;&",
    "&>>",
    "<<<",
    "<<-",
    ";;",
    ";&",
    "&&",
    "||",
    "|&",
    "&>",
    ">>",
    ">&",
    ">|",
    "<<",
    "<&",
    "<>",
    ";",
    "&",
    "|",
    "(",
    ")",
    "<",
    ">",
)
_REDIR_OPS: frozenset[str] = frozenset(
    {">", ">>", "<", "<<", "<<-", "<<<", ">&", "<&", ">|", "&>", "&>>", "<>"}
)
_CASE_BREAKS: frozenset[str] = frozenset({";;", ";&", ";;&"})
_CMD_POS_KEYWORDS: frozenset[str] = frozenset(
    {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "time"}
)
_BLOCK_WORDS: frozenset[str] = frozenset({"then", "fi", "else", "elif", "do", "done", "esac", "}"})
_SHELL_NAMES: frozenset[str] = frozenset({"bash", "sh", "dash", "ash", "zsh", "ksh"})
_NOOP_COMMANDS: frozenset[str] = frozenset({"true", ":", "echo", "printf"})
_OUTPUT_REDIRS: frozenset[str] = frozenset({">", ">>", ">|", "&>", "&>>"})
_MAX_PARSE_DEPTH = 60
_MAX_NESTED_SCRIPTS = 3
_MAX_CALL_DEPTH = 8
_MAX_FUNCTION_CALLS = 200
_MAX_ARITH_PROBES = 64
_MAX_WORD_CHARS = 4096
_MAX_PATH_ENTRIES = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(\+?)=")
_VAR_PAYLOAD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*|[0-9?#@*$!-])(\[[^\]]*\])?(.*)", re.DOTALL)
_DURATION_RE = re.compile(r"(\d{1,9}(?:\.\d{0,9})?|\.\d{1,9})([smhd]?)")
_DURATION_UNITS: dict[str, int] = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}

_SIMPLE_WRAPPERS: dict[str, frozenset[str]] = {
    "exec": frozenset({"-a"}),
    "command": frozenset(),
    "builtin": frozenset(),
    "nohup": frozenset(),
    "setsid": frozenset(),
    "time": frozenset({"-o", "-f"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset({"-c", "-n", "-p"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U", "-D"}),
    "unbuffer": frozenset(),
    "xvfb-run": frozenset({"-s", "--server-args", "-n", "--server-num", "-e", "-f", "-w"}),
    "chronic": frozenset(),
    "catchsegv": frozenset(),
}


# --------------------------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Part:
    """One piece of a shell word: literal text or an unexpanded substitution."""

    kind: str
    text: str


@dataclass(frozen=True, slots=True)
class Word:
    """A shell word after quote removal, with substitutions kept symbolic."""

    parts: tuple[Part, ...]
    raw: str
    line: int
    quoted: bool
    end_line: int = 0

    @property
    def literal(self) -> str | None:
        if all(p.kind == "lit" for p in self.parts):
            return "".join(p.text for p in self.parts)
        return None

    @property
    def bare(self) -> str | None:
        return None if self.quoted else self.literal


@dataclass(frozen=True, slots=True)
class Op:
    """A control or redirection operator."""

    text: str
    line: int
    fd: int | None = None
    index: int = -1


Token = Word | Op


class _WordBuilder:
    def __init__(self) -> None:
        self.parts: list[Part] = []
        self.buf: list[str] = []
        self.quoted = False

    def add(self, text: str) -> None:
        self.buf.append(text)

    def part(self, kind: str, text: str) -> None:
        self.flush()
        self.parts.append(Part(kind, text))

    def flush(self) -> None:
        if self.buf:
            self.parts.append(Part("lit", "".join(self.buf)))
            self.buf.clear()


class _Lexer:
    def __init__(self, text: str) -> None:
        self.text = text.replace("\r\n", "\n").replace("\r", "\n")
        self.n = len(self.text)
        self.pos = 0
        self.line = 1
        self.tokens: list[Token] = []
        self.heredocs: dict[int, str] = {}
        self.ok = True
        self._pending: list[tuple[int, str, bool]] = []
        self._await: tuple[int, bool] | None = None
        self._io_fd: int | None = None
        self._cmd_pos = True
        self._cond = False
        self._arith_probes = 0

    def run(self) -> None:
        text = self.text
        while self.pos < self.n:
            ch = text[self.pos]
            if ch in " \t":
                self.pos += 1
            elif ch == "\\" and text.startswith("\\\n", self.pos):
                self.pos += 2
                self.line += 1
            elif ch == "\n":
                self.tokens.append(Op("\n", self.line))
                self.pos += 1
                self.line += 1
                self._cmd_pos = True
                self._cond = False
                self._read_heredocs()
            elif ch == "#":
                end = text.find("\n", self.pos)
                self.pos = self.n if end < 0 else end
            elif self._cond:
                self._word(cond=True)
            elif ch in "<>" and text.startswith("(", self.pos + 1):
                self._process_substitution()
            elif ch == "(" and self._cmd_pos and self._at_arith_command():
                self._arith_command()
            elif ch in ";&|()<>":
                self._operator()
            else:
                self._word(cond=False)

    def _operator(self) -> None:
        op = next(o for o in _OPERATORS if self.text.startswith(o, self.pos))
        fd = self._io_fd
        self._io_fd = None
        index = len(self.tokens)
        is_redir = op in _REDIR_OPS
        self.tokens.append(Op(op, self.line, fd if is_redir else None, index))
        self.pos += len(op)
        if op in {"<<", "<<-"}:
            self._await = (index, op == "<<-")
        if not is_redir:
            self._cmd_pos = op != ")"

    def _push_word(self, word: Word) -> None:
        bare = word.bare
        if (
            bare is not None
            and bare.isascii()
            and bare.isdigit()
            and len(bare) <= 3
            and self.pos < self.n
            and self.text[self.pos] in "<>"
            and not self._cond
        ):
            self._io_fd = int(bare)
            return
        self.tokens.append(word)
        if self._await is not None:
            op_index, strip_tabs = self._await
            self._await = None
            literal = word.literal
            self._pending.append((op_index, word.raw if literal is None else literal, strip_tabs))
            return
        if self._cmd_pos and bare == "[[":
            self._cond = True
        elif bare == "]]":
            self._cond = False
        self._cmd_pos = bare in _CMD_POS_KEYWORDS

    def _word(self, *, cond: bool) -> None:
        text = self.text
        start = self.pos
        line = self.line
        b = _WordBuilder()
        while self.pos < self.n:
            ch = text[self.pos]
            if ch in " \t\n;":
                break
            if not cond and ch in "&|()<>":
                break
            if ch == "\\":
                if text.startswith("\\\n", self.pos):
                    self.pos += 2
                    self.line += 1
                    continue
                if self.pos + 1 < self.n:
                    b.add(text[self.pos + 1])
                self.pos += 2
                b.quoted = True
            elif ch == "'":
                end = text.find("'", self.pos + 1)
                if end < 0:
                    self.ok = False
                    end = self.n
                segment = text[self.pos + 1 : end]
                b.add(segment)
                self.line += segment.count("\n")
                self.pos = min(end + 1, self.n)
                b.quoted = True
            elif ch == '"':
                b.quoted = True
                self.pos += 1
                self._dquote(b)
            elif ch == "$":
                self._dollar(b, in_dquote=False)
            elif ch == "`":
                self._backtick(b)
            else:
                b.add(ch)
                self.pos += 1
        if self.pos == start:
            # A lone separator the main loop did not consume (for example ';' in [[ ]] mode).
            self.pos += 1
            self.tokens.append(Op(text[start], line))
            self._cmd_pos = True
            self._cond = False
            return
        b.flush()
        if not b.parts:
            b.parts.append(Part("lit", ""))
        self._push_word(Word(tuple(b.parts), text[start : self.pos], line, b.quoted, self.line))

    def _dquote(self, b: _WordBuilder) -> None:
        text = self.text
        while self.pos < self.n:
            ch = text[self.pos]
            if ch == '"':
                self.pos += 1
                return
            if ch == "\\" and self.pos + 1 < self.n:
                nxt = text[self.pos + 1]
                if nxt == "\n":
                    self.line += 1
                elif nxt in '$`"\\':
                    b.add(nxt)
                else:
                    b.add("\\" + nxt)
                self.pos += 2
            elif ch == "$":
                self._dollar(b, in_dquote=True)
            elif ch == "`":
                self._backtick(b)
            else:
                if ch == "\n":
                    self.line += 1
                b.add(ch)
                self.pos += 1
        self.ok = False

    def _dollar(self, b: _WordBuilder, *, in_dquote: bool) -> None:
        text = self.text
        pos = self.pos
        nxt = text[pos + 1] if pos + 1 < self.n else ""
        if nxt == "(":
            end = self._match(pos + 1, "(", ")")
            if text.startswith("$((", pos):
                b.part("arith", text[pos + 3 : max(end - 1, pos + 3)])
            else:
                b.part("cmd", text[pos + 2 : end])
            self.line += text.count("\n", pos, end)
            self.pos = min(end + 1, self.n)
        elif nxt == "{":
            end = self._match(pos + 1, "{", "}")
            b.part("var", text[pos + 2 : end])
            self.line += text.count("\n", pos, end)
            self.pos = min(end + 1, self.n)
        elif nxt == "'" and not in_dquote:
            i = pos + 2
            while i < self.n and text[i] != "'":
                i += 2 if text[i] == "\\" else 1
            segment = text[pos + 2 : min(i, self.n)]
            b.add(segment.replace("\\n", "\n").replace("\\t", "\t").replace("\\'", "'"))
            b.quoted = True
            self.line += segment.count("\n")
            self.pos = min(i + 1, self.n)
        elif nxt.isalpha() or nxt == "_":
            j = pos + 1
            while j < self.n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            b.part("var", text[pos + 1 : j])
            self.pos = j
        elif nxt and nxt in "?#@*$!-0123456789":
            b.part("var", nxt)
            self.pos = pos + 2
        else:
            b.add("$")
            self.pos = pos + 1

    def _backtick(self, b: _WordBuilder) -> None:
        text = self.text
        i = self.pos + 1
        while i < self.n and text[i] != "`":
            i += 2 if text[i] == "\\" else 1
        if i >= self.n:
            self.ok = False
        inner = text[self.pos + 1 : min(i, self.n)]
        b.part("cmd", inner.replace("\\`", "`"))
        self.line += inner.count("\n")
        self.pos = min(i + 1, self.n)

    def _match(self, open_pos: int, opener: str, closer: str) -> int:
        """Return the index of the delimiter closing the one at ``open_pos``."""
        text = self.text
        depth = 0
        i = open_pos
        while i < self.n:
            ch = text[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                end = text.find("'", i + 1)
                i = self.n if end < 0 else end + 1
                continue
            if ch == '"':
                i = self._skip_dquote(i)
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        self.ok = False
        return self.n

    def _skip_dquote(self, i: int) -> int:
        text = self.text
        i += 1
        while i < self.n:
            ch = text[i]
            if ch == "\\":
                i += 2
            elif ch == '"':
                return i + 1
            elif ch == "$" and text.startswith("$(", i):
                i = self._match(i + 1, "(", ")") + 1
            elif ch == "`":
                end = text.find("`", i + 1)
                i = self.n if end < 0 else end + 1
            else:
                i += 1
        self.ok = False
        return self.n

    def _process_substitution(self) -> None:
        start = self.pos
        end = self._match(start + 1, "(", ")")
        inner = self.text[start + 2 : end]
        stop = min(end + 1, self.n)
        word = Word((Part("cmd", inner),), self.text[start:stop], self.line, True)
        self.line += self.text.count("\n", start, stop)
        self.pos = stop
        self._push_word(word)

    def _at_arith_command(self) -> bool:
        """Tell ``(( expr ))`` from two nested subshells, which close with ``) ... )``."""
        if not self.text.startswith("((", self.pos) or self._arith_probes >= _MAX_ARITH_PROBES:
            return False
        self._arith_probes += 1
        was_ok = self.ok
        end = self._match(self.pos, "(", ")")
        self.ok = was_ok
        return end < self.n and self.text[end - 1] == ")"

    def _arith_command(self) -> None:
        start = self.pos
        end = self._match(start, "(", ")")
        stop = min(end + 1, self.n)
        raw = self.text[start:stop]
        word = Word((Part("lit", raw),), raw, self.line, True)
        self.line += raw.count("\n")
        self.pos = stop
        self._push_word(word)

    def _read_heredocs(self) -> None:
        text = self.text
        for op_index, delim, strip_tabs in self._pending:
            body: list[str] = []
            while self.pos < self.n:
                end = text.find("\n", self.pos)
                if end < 0:
                    end = self.n
                raw = text[self.pos : end]
                self.pos = min(end + 1, self.n)
                self.line += 1
                probe = raw.lstrip("\t") if strip_tabs else raw
                if probe == delim:
                    break
                body.append(raw)
            self.heredocs[op_index] = "\n".join(body)
        self._pending.clear()


# --------------------------------------------------------------------------------------------
# Syntax tree
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Redirect:
    op: str
    fd: int | None
    target: Word | None
    heredoc: str | None


@dataclass(slots=True)
class SimpleCommand:
    assigns: list[tuple[str, Word | None]]
    words: list[Word]
    redirects: list[Redirect]
    line: int
    end_line: int


@dataclass(slots=True)
class CompoundCommand:
    kind: str
    conditions: list[list[AndOrList]]
    bodies: list[list[AndOrList]]
    has_else: bool
    line: int
    redirects: list[Redirect] = field(default_factory=list)
    name: str = ""
    loop_words: list[Word] = field(default_factory=list)


@dataclass(slots=True)
class Pipeline:
    negated: bool
    commands: list[SimpleCommand | CompoundCommand]


@dataclass(slots=True)
class AndOrList:
    pipelines: list[Pipeline]
    operators: list[str]


_NO_WORDS: frozenset[str] = frozenset()


class _Parser:
    def __init__(self, tokens: list[Token], heredocs: dict[int, str]) -> None:
        self.toks = tokens
        self.heredocs = heredocs
        self.i = 0
        self.partial = False
        self.depth = 0

    def _peek(self) -> Token | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _peek_op(self) -> str | None:
        tok = self._peek()
        return tok.text if isinstance(tok, Op) else None

    def _peek_bare(self) -> str | None:
        tok = self._peek()
        return tok.bare if isinstance(tok, Word) else None

    def _line(self) -> int:
        tok = self._peek()
        if tok is not None:
            return tok.line
        return self.toks[-1].line if self.toks else 1

    def _skip_newlines(self) -> None:
        while self._peek_op() == "\n":
            self.i += 1

    def _accept_word(self, word: str) -> bool:
        if self._peek_bare() == word:
            self.i += 1
            return True
        self.partial = True
        return False

    def parse_list(self, stop_words: frozenset[str], stop_ops: frozenset[str]) -> list[AndOrList]:
        items: list[AndOrList] = []
        while self.i < len(self.toks):
            tok = self.toks[self.i]
            if isinstance(tok, Op):
                if tok.text in stop_ops:
                    break
                if tok.text in {"\n", ";", "&"}:
                    self.i += 1
                    continue
                if tok.text == ")" or tok.text in _CASE_BREAKS:
                    self.partial = True
                    self.i += 1
                    continue
            else:
                bare = tok.bare
                if bare in stop_words:
                    break
                if bare in _BLOCK_WORDS:
                    self.partial = True
                    self.i += 1
                    continue
            before = self.i
            items.append(self.parse_and_or())
            if self.i == before:
                self.partial = True
                self.i += 1
        return items

    def parse_and_or(self) -> AndOrList:
        pipelines = [self.parse_pipeline()]
        operators: list[str] = []
        while True:
            op = self._peek_op()
            if op not in {"&&", "||"}:
                break
            self.i += 1
            self._skip_newlines()
            operators.append(str(op))
            pipelines.append(self.parse_pipeline())
        return AndOrList(pipelines, operators)

    def parse_pipeline(self) -> Pipeline:
        negated = False
        while self._peek_bare() == "!":
            negated = not negated
            self.i += 1
        if self._peek_bare() == "time":
            self.i += 1
            if self._peek_bare() == "-p":
                self.i += 1
        commands = [self.parse_command()]
        while self._peek_op() in {"|", "|&"}:
            self.i += 1
            self._skip_newlines()
            commands.append(self.parse_command())
        return Pipeline(negated, commands)

    def parse_command(self) -> SimpleCommand | CompoundCommand:
        tok = self._peek()
        line = self._line()
        if tok is None:
            return SimpleCommand([], [], [], line, line)
        if self.depth >= _MAX_PARSE_DEPTH:
            self.partial = True
            self.i = len(self.toks)
            return SimpleCommand([], [], [], line, line)
        self.depth += 1
        try:
            node: CompoundCommand
            if isinstance(tok, Op):
                if tok.text != "(":
                    return self.parse_simple()
                self.i += 1
                body = self.parse_list(_NO_WORDS, frozenset({")"}))
                if self._peek_op() == ")":
                    self.i += 1
                else:
                    self.partial = True
                node = CompoundCommand("subshell", [], [body], False, line)
            else:
                bare = tok.bare
                if bare == "if":
                    node = self._parse_if(line)
                elif bare in {"while", "until"}:
                    self.i += 1
                    cond = self.parse_list(frozenset({"do"}), _NO_WORDS)
                    node = CompoundCommand("loop", [cond], [self._do_body()], False, line)
                elif bare in {"for", "select"}:
                    node = self._parse_for(line)
                elif bare == "case":
                    node = self._parse_case(line)
                elif bare == "{":
                    self.i += 1
                    body = self.parse_list(frozenset({"}"}), _NO_WORDS)
                    self._accept_word("}")
                    node = CompoundCommand("group", [], [body], False, line)
                elif bare == "function" or self._is_funcdef():
                    node = self._parse_function(line)
                else:
                    return self.parse_simple()
            node.redirects = self._parse_redirects()
            return node
        finally:
            self.depth -= 1

    def _parse_redirects(self) -> list[Redirect]:
        out: list[Redirect] = []
        while True:
            tok = self._peek()
            if not isinstance(tok, Op) or tok.text not in _REDIR_OPS:
                return out
            self.i += 1
            target: Word | None = None
            nxt = self._peek()
            if isinstance(nxt, Word):
                target = nxt
                self.i += 1
            out.append(Redirect(tok.text, tok.fd, target, self.heredocs.get(tok.index)))

    def parse_simple(self) -> SimpleCommand:
        assigns: list[tuple[str, Word | None]] = []
        words: list[Word] = []
        redirects: list[Redirect] = []
        start_line = self._line()
        end_line = start_line
        while self.i < len(self.toks):
            tok = self.toks[self.i]
            if isinstance(tok, Op):
                if tok.text in _REDIR_OPS:
                    end_line = max(end_line, tok.line)
                    redirects.extend(self._parse_redirects())
                    continue
                if tok.text == "(" and assigns and not words and self._is_array_literal():
                    self._skip_array_literal()
                    assigns[-1] = (assigns[-1][0], None)
                    continue
                break
            self.i += 1
            end_line = max(end_line, tok.line, tok.end_line)
            if not words:
                split = _split_assignment(tok)
                if split is not None:
                    assigns.append(split)
                    continue
            words.append(tok)
        return SimpleCommand(assigns, words, redirects, start_line, end_line)

    def _is_array_literal(self) -> bool:
        prev = self.toks[self.i - 1] if self.i > 0 else None
        return isinstance(prev, Word) and prev.raw.endswith("=")

    def _skip_array_literal(self) -> None:
        depth = 0
        while self.i < len(self.toks):
            tok = self.toks[self.i]
            self.i += 1
            if isinstance(tok, Op):
                if tok.text == "(":
                    depth += 1
                elif tok.text == ")":
                    depth -= 1
                    if depth == 0:
                        return
        self.partial = True

    def _parse_if(self, line: int) -> CompoundCommand:
        self.i += 1
        conditions: list[list[AndOrList]] = []
        bodies: list[list[AndOrList]] = []
        has_else = False
        while True:
            conditions.append(self.parse_list(frozenset({"then"}), _NO_WORDS))
            if not self._accept_word("then"):
                bodies.append([])
                break
            bodies.append(self.parse_list(frozenset({"elif", "else", "fi"}), _NO_WORDS))
            nxt = self._peek_bare()
            if nxt == "elif":
                self.i += 1
                continue
            if nxt == "else":
                self.i += 1
                bodies.append(self.parse_list(frozenset({"fi"}), _NO_WORDS))
                has_else = True
            self._accept_word("fi")
            break
        return CompoundCommand("if", conditions, bodies, has_else, line)

    def _do_body(self) -> list[AndOrList]:
        if not self._accept_word("do"):
            return []
        body = self.parse_list(frozenset({"done"}), _NO_WORDS)
        self._accept_word("done")
        return body

    def _parse_for(self, line: int) -> CompoundCommand:
        self.i += 1
        var = ""
        loop_words: list[Word] = []
        tok = self._peek()
        if isinstance(tok, Word) and tok.bare is not None and _NAME_RE.fullmatch(tok.bare):
            var = tok.bare
            self.i += 1
            if self._peek_bare() == "in":
                self.i += 1
                while True:
                    nxt = self._peek()
                    if not isinstance(nxt, Word):
                        break
                    loop_words.append(nxt)
                    self.i += 1
        while self.i < len(self.toks):
            tok = self.toks[self.i]
            prev = self.toks[self.i - 1]
            if isinstance(tok, Word) and tok.bare == "do" and isinstance(prev, Op):
                break
            self.i += 1
        node = CompoundCommand("loop", [[]], [self._do_body()], False, line)
        node.name = var
        node.loop_words = loop_words
        return node

    def _parse_case(self, line: int) -> CompoundCommand:
        self.i += 1
        while self.i < len(self.toks) and self._peek_bare() != "in":
            self.i += 1
        self.i += 1
        bodies: list[list[AndOrList]] = []
        has_default = False
        while True:
            self._skip_newlines()
            tok = self._peek()
            if tok is None:
                self.partial = True
                break
            if isinstance(tok, Word) and tok.bare == "esac":
                self.i += 1
                break
            if isinstance(tok, Op) and tok.text == "(":
                self.i += 1
            pattern_start = self.i
            while self.i < len(self.toks) and self._peek_op() != ")":
                self.i += 1
            if self.i >= len(self.toks):
                self.partial = True
                break
            pattern = self.toks[pattern_start : self.i]
            if len(pattern) == 1 and isinstance(pattern[0], Word) and pattern[0].raw == "*":
                has_default = True
            self.i += 1
            bodies.append(self.parse_list(frozenset({"esac"}), _CASE_BREAKS))
            if self._peek_op() in _CASE_BREAKS:
                self.i += 1
        return CompoundCommand("case", [], bodies, has_default, line)

    def _is_funcdef(self) -> bool:
        tok = self._peek()
        if not isinstance(tok, Word) or tok.bare is None or not _NAME_RE.fullmatch(tok.bare):
            return False
        if self.i + 2 >= len(self.toks):
            return False
        first, second = self.toks[self.i + 1], self.toks[self.i + 2]
        return (
            isinstance(first, Op)
            and first.text == "("
            and isinstance(second, Op)
            and second.text == ")"
        )

    def _parse_function(self, line: int) -> CompoundCommand:
        if self._peek_bare() == "function":
            self.i += 1
        name_tok = self._peek()
        name = name_tok.raw if isinstance(name_tok, Word) else ""
        self.i += 1
        if self._peek_op() == "(":
            self.i += 1
            if self._peek_op() == ")":
                self.i += 1
        self._skip_newlines()
        body = self.parse_command()
        wrapped = [AndOrList([Pipeline(False, [body])], [])]
        node = CompoundCommand("function", [], [wrapped], False, line)
        node.name = name
        return node


def _split_assignment(word: Word) -> tuple[str, Word | None] | None:
    first = word.parts[0]
    if first.kind != "lit":
        return None
    match = _ASSIGN_RE.match(first.text)
    if match is None or not word.raw.startswith(match.group(0)):
        return None
    if match.group(2):
        return match.group(1), None
    rest = first.text[match.end() :]
    parts = ((Part("lit", rest),) if rest or len(word.parts) == 1 else ()) + word.parts[1:]
    value = Word(parts, word.raw[match.end() :], word.line, word.quoted)
    return match.group(1), value


# --------------------------------------------------------------------------------------------
# Interpreter output
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShellRedirect:
    """An evaluated redirection. ``target`` may contain the ``UNKNOWN`` marker."""

    op: str
    fd: int | None
    target: str
    raw: str
    heredoc: str | None


@dataclass(frozen=True, slots=True)
class ShellCommand:
    """One simple command with the shell state it would run in."""

    argv: tuple[str, ...]
    line: int
    end_line: int
    order: int
    cwds: frozenset[str]
    env: Mapping[str, str]
    errexit: bool
    errexit_maybe: bool
    pipefail: bool
    in_condition: bool
    guarded: bool
    status_swallowed: bool
    conditional: bool
    pipeline: int
    pipe_index: int
    pipe_len: int
    depth: int
    nested: bool
    redirects: tuple[ShellRedirect, ...]
    raw: tuple[str, ...] = ()
    # 0 in the main shell, else an id unique to one subshell or one function call. `exit`
    # leaves only its subshell and `return` only its function call.
    subshell: int = 0
    call: int = 0

    @property
    def name(self) -> str:
        return posixpath.basename(self.argv[0]) if self.argv else ""


@dataclass(frozen=True, slots=True)
class ShellTrap:
    """A registered ``trap`` handler."""

    line: int
    order: int
    handler: str
    signals: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShellAnalysis:
    """Flat command sequence and script-level facts for one shell script."""

    commands: tuple[ShellCommand, ...]
    traps: tuple[ShellTrap, ...]
    partial: bool
    partial_reasons: tuple[str, ...]
    mentions_pipestatus: bool
    status_reads: tuple[int, ...] = ()
    function_names: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class TimeoutUse:
    """One ``timeout DURATION`` wrapper. ``seconds`` is ``None`` when not a literal."""

    text: str
    seconds: Fraction | None


@dataclass(frozen=True, slots=True)
class WrapperInfo:
    """A command line with ``env`` / ``timeout`` / ``exec``-style wrappers removed."""

    argv: tuple[str, ...]
    timeouts: tuple[TimeoutUse, ...]
    env_set: tuple[tuple[str, str], ...]
    env_unset: frozenset[str]
    env_clear: bool
    chdir: str | None


def is_known(text: str) -> bool:
    """Return whether an expanded word is free of unresolved substitutions."""
    return UNKNOWN not in text


def parse_duration(text: str) -> Fraction | None:
    """Parse a GNU ``timeout`` duration (``90``, ``1.5m``, ``2h``) into exact seconds."""
    match = _DURATION_RE.fullmatch(text)
    if match is None:
        return None
    number = match.group(1)
    if number.startswith("."):
        number = "0" + number
    if number.endswith("."):
        number += "0"
    return Fraction(number) * _DURATION_UNITS[match.group(2)]


def strip_wrappers(argv: Sequence[str]) -> WrapperInfo:
    """Peel ``env``, ``timeout`` and similar prefix commands off a command line."""
    args = list(argv)
    timeouts: list[TimeoutUse] = []
    env_set: list[tuple[str, str]] = []
    env_unset: set[str] = set()
    env_clear = False
    chdir: str | None = None

    for _ in range(16):
        if not args:
            break
        name = posixpath.basename(args[0])
        i = 1
        if name == "env":
            while i < len(args):
                a = args[i]
                if a in {"-i", "--ignore-environment", "-"}:
                    env_clear = True
                elif a in {"-u", "--unset"} and i + 1 < len(args):
                    env_unset.add(args[i + 1])
                    i += 1
                elif a.startswith("--unset="):
                    env_unset.add(a[len("--unset=") :])
                elif a in {"-C", "--chdir"} and i + 1 < len(args):
                    chdir = args[i + 1]
                    i += 1
                elif a.startswith("--chdir="):
                    chdir = a[len("--chdir=") :]
                elif a == "--":
                    i += 1
                    break
                elif a in {"-S", "--split-string"}:
                    break
                elif a.startswith("-u") and not a.startswith("--") and len(a) > 2:
                    env_unset.add(a[2:])
                elif a.startswith("-C") and len(a) > 2:
                    chdir = a[2:]
                elif a.startswith("-") and len(a) > 1:
                    pass
                elif _ASSIGN_RE.match(a):
                    key, _, value = a.partition("=")
                    env_set.append((key, value))
                else:
                    break
                i += 1
            args = args[i:]
        elif name == "timeout":
            while i < len(args):
                a = args[i]
                if a == "--":
                    i += 1
                    break
                if a in {"-k", "--kill-after", "-s", "--signal"}:
                    i += 2
                elif a.startswith("-") and len(a) > 1 and parse_duration(a) is None:
                    i += 1
                else:
                    break
            if i < len(args):
                timeouts.append(TimeoutUse(args[i], parse_duration(args[i])))
            args = args[i + 1 :]
        elif name in _SIMPLE_WRAPPERS:
            if name == "command" and len(args) > 1 and args[1] in {"-v", "-V"}:
                break
            valued = _SIMPLE_WRAPPERS[name]
            while i < len(args) and args[i].startswith("-") and args[i] != "-":
                if args[i] == "--":
                    i += 1
                    break
                i += 2 if args[i] in valued else 1
            while name == "sudo" and i < len(args) and _ASSIGN_RE.match(args[i]):
                key, _, value = args[i].partition("=")
                env_set.append((key, value))
                i += 1
            args = args[i:]
        else:
            break

    return WrapperInfo(
        argv=tuple(args),
        timeouts=tuple(timeouts),
        env_set=tuple(env_set),
        env_unset=frozenset(env_unset),
        env_clear=env_clear,
        chdir=chdir,
    )


def resolve_paths(path: str, cwds: frozenset[str]) -> frozenset[str]:
    """Resolve a possibly relative path against every known working directory."""
    if not path or not is_known(path) or path.startswith("~"):
        return frozenset()
    if path.startswith("/"):
        return frozenset({posixpath.normpath(path)})
    return frozenset(
        posixpath.normpath(posixpath.join(cwd, path)) for cwd in cwds if cwd != UNKNOWN_CWD
    )


# --------------------------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _State:
    cwds: frozenset[str]
    errexit: bool
    errexit_maybe: bool
    pipefail: bool
    variables: dict[str, str]
    exported: set[str]
    dirstack: list[frozenset[str]]
    dead: bool = False

    def copy(self) -> _State:
        return _State(
            cwds=self.cwds,
            errexit=self.errexit,
            errexit_maybe=self.errexit_maybe,
            pipefail=self.pipefail,
            variables=dict(self.variables),
            exported=set(self.exported),
            dirstack=list(self.dirstack),
            dead=self.dead,
        )

    def assign(self, other: _State) -> None:
        self.cwds = other.cwds
        self.errexit = other.errexit
        self.errexit_maybe = other.errexit_maybe
        self.pipefail = other.pipefail
        self.variables = dict(other.variables)
        self.exported = set(other.exported)
        self.dirstack = list(other.dirstack)
        self.dead = other.dead

    def join(self, other: _State) -> None:
        """Merge the state of an alternative control-flow path into this one.

        A path that ended in ``exit`` contributes nothing.
        """
        if other.dead:
            return
        if self.dead:
            self.assign(other)
            return
        self.cwds = self.cwds | other.cwds
        self.errexit = self.errexit and other.errexit
        self.errexit_maybe = self.errexit_maybe or other.errexit_maybe
        self.pipefail = self.pipefail or other.pipefail
        merged: dict[str, str] = {}
        for key in self.variables.keys() | other.variables.keys():
            mine = self.variables.get(key)
            theirs = other.variables.get(key)
            if mine == theirs and mine is not None:
                merged[key] = mine
            elif key == "PYTHONPATH":
                merged[key] = _merge_path_lists(mine, theirs)
            elif key != "PYTHONSAFEPATH":
                merged[key] = UNKNOWN
        self.variables = merged
        self.exported = (self.exported | other.exported) & merged.keys()


def _merge_path_lists(first: str | None, second: str | None) -> str:
    entries: list[str] = []
    for value in (first, second):
        for entry in (value or "").split(":") if value else ():
            if entry not in entries:
                entries.append(entry)
    return ":".join(entries[:_MAX_PATH_ENTRIES])


@dataclass(frozen=True, slots=True)
class _Ctx:
    in_condition: bool = False
    depth: int = 0
    nested: bool = False
    tail_swallowed: bool = False
    outer_pipe: tuple[int, int, int] | None = None
    conditional: bool = False
    subshell: int = 0
    call: int = 0


class _Interpreter:
    def __init__(self, script_path: str) -> None:
        self.script_path = script_path
        self.script_dir = posixpath.dirname(script_path) or "/"
        self.records: list[ShellCommand] = []
        self.traps: list[ShellTrap] = []
        self.partial_reasons: list[str] = []
        self._order = 0
        self._pipelines = 0
        self._nest = 0
        self._line_override: tuple[int, int] | None = None
        self.functions: dict[str, list[list[AndOrList]]] = {}
        self.status_reads: list[int] = []
        self._call_depth = 0
        self._calls = 0
        self._scopes = 0

    def _new_scope(self) -> int:
        self._scopes += 1
        return self._scopes

    def note_partial(self, reason: str) -> None:
        if reason not in self.partial_reasons:
            self.partial_reasons.append(reason)

    def run_list(self, items: list[AndOrList], st: _State, ctx: _Ctx) -> None:
        last = len(items) - 1
        for idx, item in enumerate(items):
            tail = ctx.tail_swallowed and idx == last
            self.run_and_or(item, st, replace(ctx, tail_swallowed=tail))

    def run_and_or(self, item: AndOrList, st: _State, ctx: _Ctx) -> None:
        last = len(item.pipelines) - 1
        for idx, pipeline in enumerate(item.pipelines):
            guarded = idx < last
            swallowed = (
                guarded and item.operators[idx] == "||" and _is_noop(item.pipelines[idx + 1])
            ) or (ctx.tail_swallowed and idx == last)
            before = st.copy() if idx > 0 else None
            self.run_pipeline(pipeline, st, ctx, guarded, swallowed, idx > 0)
            # After `a && b` assume both ran. After `a || b`, or when b exits, keep the
            # state from before b as a possible outcome.
            if before is not None and (item.operators[idx - 1] == "||" or st.dead):
                st.join(before)

    def run_pipeline(
        self,
        pipeline: Pipeline,
        st: _State,
        ctx: _Ctx,
        guarded: bool,
        swallowed: bool,
        conditional: bool,
    ) -> None:
        count = len(pipeline.commands)
        self._pipelines += 1
        pid = self._pipelines
        inner_ctx = replace(ctx, in_condition=ctx.in_condition or pipeline.negated)
        for idx, command in enumerate(pipeline.commands):
            target = st.copy() if count > 1 else st
            if count > 1:
                # Each stage of a pipeline runs in its own subshell.
                inner_ctx = replace(inner_ctx, subshell=self._new_scope())
            pipe = (pid, idx, count)
            if count == 1 and ctx.outer_pipe is not None:
                pipe = ctx.outer_pipe
            is_last = idx == count - 1
            if isinstance(command, SimpleCommand):
                self.run_simple(
                    command,
                    target,
                    inner_ctx,
                    pipe,
                    guarded,
                    swallowed and (is_last or st.pipefail),
                    conditional,
                    count > 1,
                )
            else:
                # The body of `a && { ...; }` runs only when `a` allows it.
                self.run_compound(
                    command,
                    target,
                    replace(inner_ctx, conditional=inner_ctx.conditional or conditional),
                    pipe,
                    guarded,
                    swallowed and is_last,
                    count > 1,
                )

    def run_compound(
        self,
        node: CompoundCommand,
        st: _State,
        ctx: _Ctx,
        pipe: tuple[int, int, int],
        guarded: bool,
        swallowed: bool,
        in_pipeline: bool,
    ) -> None:
        body_ctx = replace(
            ctx,
            in_condition=ctx.in_condition or guarded,
            tail_swallowed=False,
            outer_pipe=pipe if in_pipeline else ctx.outer_pipe,
        )
        cond_ctx = replace(body_ctx, in_condition=True)
        deeper = replace(body_ctx, depth=ctx.depth + 1)

        if node.kind == "if":
            results: list[_State] = []
            for idx, cond in enumerate(node.conditions):
                self.run_list(cond, st, cond_ctx)
                branch = st.copy()
                if idx < len(node.bodies):
                    self.run_list(node.bodies[idx], branch, deeper)
                results.append(branch)
            if node.has_else:
                branch = st.copy()
                self.run_list(node.bodies[-1], branch, deeper)
                results.append(branch)
            else:
                results.append(st.copy())
            st.assign(results[0])
            for other in results[1:]:
                st.join(other)
        elif node.kind == "loop":
            if node.name:
                words = node.loop_words
                st.variables[node.name] = self.expand(words[0], st) if len(words) == 1 else UNKNOWN
            for cond in node.conditions:
                self.run_list(cond, st, cond_ctx)
            branch = st.copy()
            for body in node.bodies:
                self.run_list(body, branch, deeper)
            st.join(branch)
        elif node.kind == "case":
            results = []
            for body in node.bodies:
                branch = st.copy()
                self.run_list(body, branch, deeper)
                results.append(branch)
            if node.has_else and results:
                st.assign(results[0])
                results = results[1:]
            for other in results:
                st.join(other)
        elif node.kind == "group":
            for body in node.bodies:
                self.run_list(body, st, replace(body_ctx, tail_swallowed=swallowed))
        elif node.kind == "subshell":
            scoped = st.copy()
            sub_ctx = replace(body_ctx, tail_swallowed=swallowed, subshell=self._new_scope())
            for body in node.bodies:
                self.run_list(body, scoped, sub_ctx)
        elif node.kind == "function" and node.name:
            # A definition runs nothing. The body is interpreted at each call site.
            self.functions[node.name] = node.bodies

    def run_simple(
        self,
        cmd: SimpleCommand,
        st: _State,
        ctx: _Ctx,
        pipe: tuple[int, int, int],
        guarded: bool,
        swallowed: bool,
        conditional: bool,
        in_pipeline: bool,
    ) -> None:
        words: list[Word] = [w for _, w in cmd.assigns if w is not None]
        words.extend(cmd.words)
        words.extend(r.target for r in cmd.redirects if r.target is not None)
        if any("$?" in word.raw or "${?}" in word.raw for word in words):
            # `$?` is read after this many commands have run.
            self.status_reads.append(self._order)
        for word in words:
            for part in word.parts:
                if part.kind == "cmd":
                    self.run_nested(part.text, st.copy(), ctx, (cmd.line, cmd.end_line))

        assigns = [
            (name, UNKNOWN if word is None else self.expand(word, st)) for name, word in cmd.assigns
        ]
        argv = tuple(self.expand(w, st) for w in cmd.words)
        redirects = tuple(
            ShellRedirect(
                op=r.op,
                fd=r.fd,
                target="" if r.target is None else self.expand(r.target, st),
                raw="" if r.target is None else r.target.raw,
                heredoc=r.heredoc,
            )
            for r in cmd.redirects
        )
        if not argv:
            for name, value in assigns:
                st.variables[name] = value
            if not redirects:
                return

        env = {k: st.variables[k] for k in st.exported if k in st.variables}
        if argv:
            env.update(assigns)
        line, end_line = self._line_override or (cmd.line, cmd.end_line)
        self._order += 1
        record = ShellCommand(
            argv=argv,
            line=line,
            end_line=end_line,
            order=self._order,
            cwds=st.cwds,
            env=env,
            errexit=st.errexit,
            errexit_maybe=st.errexit_maybe,
            pipefail=st.pipefail,
            in_condition=ctx.in_condition,
            guarded=guarded,
            status_swallowed=swallowed,
            conditional=conditional or ctx.conditional,
            pipeline=pipe[0],
            pipe_index=pipe[1],
            pipe_len=pipe[2],
            depth=ctx.depth,
            nested=ctx.nested,
            redirects=redirects,
            raw=tuple(w.raw for w in cmd.words),
            subshell=ctx.subshell,
            call=ctx.call,
        )
        self.records.append(record)
        if not argv:
            return
        self._apply_builtin(record, st, in_pipeline)
        self._run_inner_script(record, st, ctx)
        body = self.functions.get(argv[0])
        if (
            body is not None
            and self._call_depth < _MAX_CALL_DEPTH
            and self._calls < _MAX_FUNCTION_CALLS
        ):
            self._calls += 1
            self._call_depth += 1
            call_ctx = replace(
                ctx,
                in_condition=ctx.in_condition or guarded,
                tail_swallowed=swallowed,
                outer_pipe=pipe if in_pipeline else ctx.outer_pipe,
                conditional=ctx.conditional or conditional,
                call=self._new_scope(),
            )
            try:
                for items in body:
                    self.run_list(items, st, call_ctx)
            finally:
                self._call_depth -= 1

    # -- expansion ---------------------------------------------------------------------------

    def expand(self, word: Word, st: _State) -> str:
        out: list[str] = []
        for part in word.parts:
            if part.kind == "lit":
                out.append(part.text)
            elif part.kind == "var":
                out.append(self._expand_var(part.text, st))
            elif part.kind == "cmd":
                out.append(self._expand_cmd(part.text, st))
            else:
                out.append(UNKNOWN)
        text = "".join(out)
        return text if len(text) <= _MAX_WORD_CHARS else UNKNOWN

    def _expand_var(self, payload: str, st: _State) -> str:
        match = _VAR_PAYLOAD_RE.fullmatch(payload)
        if match is None:
            return UNKNOWN
        name, index, rest = match.group(1), match.group(2), match.group(3)
        if name in {"0", "BASH_SOURCE"} and index in {None, "[0]"}:
            if not rest:
                return self.script_path
            return self.script_dir if rest == "%/*" else UNKNOWN
        if index is not None:
            return UNKNOWN
        value = st.variables.get(name)
        if value is None and name == "PWD":
            known = [c for c in st.cwds if c != UNKNOWN_CWD]
            if len(known) == 1 and len(st.cwds) == 1:
                value = known[0]
        if not rest:
            return UNKNOWN if value is None else value
        colon = rest.startswith(":")
        op = rest[1:2] if colon else rest[:1]
        if op in {"-", "="}:
            default = rest[2:] if colon else rest[1:]
            if value is not None and (value or not colon):
                return value
            if "$" in default or "`" in default:
                return UNKNOWN
            if len(default) >= 2 and default[0] == default[-1] and default[0] in "'\"":
                default = default[1:-1]
            return default
        return UNKNOWN

    def _expand_cmd(self, inner: str, st: _State) -> str:
        text = inner.strip()
        if text == "pwd":
            known = [c for c in st.cwds if c != UNKNOWN_CWD]
            return known[0] if len(known) == 1 and len(st.cwds) == 1 else UNKNOWN
        refers_to_script = "$0" in text or "${0}" in text or "BASH_SOURCE" in text
        if refers_to_script and ".." not in text:
            hops = len(re.findall(r"\bdirname\b", text))
            if hops == 0 and re.fullmatch(r"(?:realpath|readlink\s+-f)\s+\S+", text):
                return self.script_path
            if hops > 0:
                path = self.script_path
                for _ in range(hops):
                    path = posixpath.dirname(path) or "/"
                return path
        return UNKNOWN

    # -- nested scripts ----------------------------------------------------------------------

    def run_nested(self, text: str, st: _State, ctx: _Ctx, lines: tuple[int, int]) -> None:
        if self._nest >= _MAX_NESTED_SCRIPTS or not text.strip():
            return
        lexer = _Lexer(text)
        lexer.run()
        parser = _Parser(lexer.tokens, lexer.heredocs)
        items = parser.parse_list(_NO_WORDS, _NO_WORDS)
        saved = self._line_override
        self._nest += 1
        self._line_override = saved or lines
        nested_ctx = _Ctx(in_condition=ctx.in_condition, depth=ctx.depth, nested=True)
        try:
            self.run_list(items, st, nested_ctx)
        finally:
            self._nest -= 1
            self._line_override = saved

    def _run_inner_script(self, record: ShellCommand, st: _State, ctx: _Ctx) -> None:
        info = strip_wrappers(record.argv)
        inner = info.argv
        if not inner or posixpath.basename(inner[0]) not in _SHELL_NAMES:
            return
        flags = ""
        options: list[str] = []
        script: str | None = None
        i = 1
        while i < len(inner):
            arg = inner[i]
            if arg in {"-o", "+o"} and i + 1 < len(inner):
                if arg == "-o":
                    options.append(inner[i + 1])
                i += 2
                continue
            if not arg.startswith("-") or arg == "-" or arg.startswith("--"):
                break
            flags += arg[1:]
            i += 1
            if "o" in arg[1:] and i < len(inner):
                options.append(inner[i])
                i += 1
            if "c" in arg[1:]:
                script = inner[i] if i < len(inner) else None
                break
        if script is None and i >= len(inner):
            script = next(
                (r.heredoc for r in record.redirects if r.op in {"<<", "<<-"} and r.heredoc),
                None,
            )
        if script is None or not is_known(script):
            return
        sub = st.copy()
        sub.errexit = sub.errexit_maybe = "e" in flags or "errexit" in options
        sub.pipefail = "pipefail" in options
        if info.chdir is not None:
            resolved = resolve_paths(info.chdir, sub.cwds)
            sub.cwds = resolved or frozenset({UNKNOWN_CWD})
        if info.env_clear:
            sub.exported.clear()
        for key in info.env_unset:
            sub.exported.discard(key)
            sub.variables.pop(key, None)
        for key, value in info.env_set:
            sub.variables[key] = value
            sub.exported.add(key)
        for key, value in record.env.items():
            sub.variables[key] = value
            sub.exported.add(key)
        self.run_nested(script, sub, ctx, (record.line, record.end_line))

    # -- builtins ----------------------------------------------------------------------------

    def _apply_builtin(self, record: ShellCommand, st: _State, in_pipeline: bool) -> None:
        argv = record.argv
        name = argv[0]
        args = argv[1:]
        while name in {"command", "builtin"} and args and not args[0].startswith("-"):
            name, args = args[0], args[1:]
        if not is_known(posixpath.basename(name)):
            self.note_partial("dynamic command name")
            return
        if name == "eval":
            self.note_partial("eval")
        elif name == "exit":
            if not in_pipeline:
                st.dead = True
        elif name == "set":
            self._apply_set(args, st)
        elif name in {"cd", "pushd"}:
            if in_pipeline:
                return
            operands = [a for a in args if a == "-" or not a.startswith("-")]
            if name == "pushd":
                st.dirstack.append(st.cwds)
            if not operands or operands[0] == "-":
                st.cwds = frozenset({UNKNOWN_CWD})
            else:
                resolved = resolve_paths(operands[0], st.cwds)
                st.cwds = resolved or frozenset({UNKNOWN_CWD})
        elif name == "popd":
            if not in_pipeline:
                st.cwds = st.dirstack.pop() if st.dirstack else frozenset({UNKNOWN_CWD})
        elif name in {"export", "declare", "typeset", "local", "readonly"}:
            flags = "".join(a[1:] for a in args if a.startswith("-"))
            exporting = name == "export" or "x" in flags
            unexport = name == "export" and "n" in flags
            for arg in args:
                if arg.startswith("-") or not is_known(arg.partition("=")[0]):
                    continue
                key, has_value, value = arg.partition("=")
                if not _NAME_RE.fullmatch(key):
                    continue
                if has_value:
                    st.variables[key] = value
                if unexport:
                    st.exported.discard(key)
                elif exporting:
                    st.exported.add(key)
        elif name == "unset":
            for arg in args:
                if not arg.startswith("-"):
                    st.variables.pop(arg, None)
                    st.exported.discard(arg)
        elif name == "read":
            for arg in args:
                if _NAME_RE.fullmatch(arg):
                    st.variables[arg] = UNKNOWN
        elif name == "trap":
            self._apply_trap(record)

    @staticmethod
    def _apply_set(args: tuple[str, ...], st: _State) -> None:
        i = 0
        while i < len(args):
            arg = args[i]
            i += 1
            if len(arg) < 2 or arg[0] not in "+-" or arg == "--":
                break
            enable = arg[0] == "-"
            for ch in arg[1:]:
                if ch == "e":
                    st.errexit = st.errexit_maybe = enable
                elif ch == "o" and i < len(args):
                    option = args[i]
                    i += 1
                    if option == "errexit":
                        st.errexit = st.errexit_maybe = enable
                    elif option == "pipefail":
                        st.pipefail = enable

    def _apply_trap(self, record: ShellCommand) -> None:
        args = [a for a in record.argv[1:] if a not in {"--", "-p", "-l"}]
        if len(args) < 2:
            return
        handler = args[0]
        signals = tuple(
            "EXIT" if s in {"0", "EXIT"} else s.upper().removeprefix("SIG") for s in args[1:]
        )
        if handler in {"-", ""}:
            self.traps = [t for t in self.traps if not set(t.signals) & set(signals)]
            return
        self.traps.append(ShellTrap(record.line, record.order, handler, signals))


def _is_noop(pipeline: Pipeline) -> bool:
    if pipeline.negated or len(pipeline.commands) != 1:
        return False
    command = pipeline.commands[0]
    if not isinstance(command, SimpleCommand) or not command.words:
        return False
    if any(r.op in _OUTPUT_REDIRS for r in command.redirects):
        return False
    return posixpath.basename(command.words[0].bare or "") in _NOOP_COMMANDS


def analyze_shell(
    text: str,
    *,
    initial_cwd: str = "/",
    initial_env: Mapping[str, str] | None = None,
    script_path: str = "/tests/test.sh",
) -> ShellAnalysis:
    """Tokenize, parse and abstractly interpret a shell script without running it."""
    interp = _Interpreter(script_path)
    env = dict(initial_env or {})
    state = _State(
        cwds=frozenset({posixpath.normpath(initial_cwd) if initial_cwd else UNKNOWN_CWD}),
        errexit=False,
        errexit_maybe=False,
        pipefail=False,
        variables=env,
        exported=set(env),
        dirstack=[],
    )
    try:
        lexer = _Lexer(text)
        lexer.run()
        parser = _Parser(lexer.tokens, lexer.heredocs)
        items = parser.parse_list(_NO_WORDS, _NO_WORDS)
        if not lexer.ok:
            interp.note_partial("unbalanced quoting")
        if parser.partial:
            interp.note_partial("unrecognized block structure")
        interp.run_list(items, state, _Ctx())
    except RecursionError:
        interp.note_partial("nesting too deep")
    return ShellAnalysis(
        commands=tuple(interp.records),
        traps=tuple(interp.traps),
        partial=bool(interp.partial_reasons),
        partial_reasons=tuple(interp.partial_reasons),
        mentions_pipestatus="PIPESTATUS" in text,
        status_reads=tuple(interp.status_reads),
        function_names=frozenset(interp.functions),
    )
