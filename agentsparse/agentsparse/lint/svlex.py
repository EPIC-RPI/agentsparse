"""SystemVerilog tokenizer with a small preprocessor.

Comments and strings are stripped from the token stream (comments are kept separately,
with their lines, for the header and ``lint_off`` checks). Conditional compilation is
evaluated with ``SYNTHESIS`` defined, plus every macro the file ``define``s and every macro
an included file it can find ``define``s; the inactive branch of an ``ifdef`` contributes
no tokens. So the rules see the default synthesizable configuration of the file, the one
Verilator and the synthesis tools see with no ``-D`` flags.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

# Preprocessor directives that consume the rest of their line.
LINE_DIRECTIVES = {
    "include", "timescale", "default_nettype", "resetall", "celldefine", "endcelldefine",
    "line", "pragma", "begin_keywords", "end_keywords", "undefineall", "unconnected_drive",
    "nounconnected_drive", "undef", "define",
}
COND_DIRECTIVES = {"ifdef", "ifndef", "elsif", "else", "endif"}
PREDEFINED = frozenset({"SYNTHESIS"})

OPERATORS = sorted(
    [
        "<<<=", ">>>=", "===", "!==", "==?", "!=?", "<<<", ">>>", "<<=", ">>=", "<->", "|->",
        "|=>", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "**", "+:", "-:", "::", "++",
        "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "->", "~&", "~|", "~^", "^~",
        "##", ".*", ".",
    ],
    key=len,
    reverse=True,
)
SINGLE = set("()[]{};:,.?=<>+-*/%&|^~!#@'$")

_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_BASED = re.compile(r"\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]+")
_UNBASED = re.compile(r"'[01xXzZ](?![A-Za-z0-9_])")
_DEC = re.compile(r"[0-9][0-9_]*(\.[0-9_]+)?([eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Tok:
    kind: str  # id, sys, macro, num, str, op, attr
    text: str
    line: int

    def is_(self, *texts: str) -> bool:
        return self.text in texts and self.kind in ("id", "op")


@dataclass
class Comment:
    line: int
    end_line: int
    text: str  # without the comment markers
    standalone: bool  # no code before it on its first line


@dataclass
class Lexed:
    tokens: list[Tok]
    comments: list[Comment]
    code_lines: set[int]  # lines holding any non-comment text, active branch or not
    includes: list[tuple[str, int]] = field(default_factory=list)
    defines: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)


def number_value(tok: Tok) -> tuple[int | None, int | None]:
    """(width, value) of a number token; width None when unsized, value None when not a
    plain decimal or not parseable."""
    text = tok.text.replace("_", "")
    m = re.fullmatch(r"([0-9]*)\s*'([sS]?)([bBoOdDhH])\s*([0-9a-fA-F]+)", text)
    if m:
        width = int(m.group(1)) if m.group(1) else None
        base = {"b": 2, "o": 8, "d": 10, "h": 16}[m.group(3).lower()]
        try:
            return width, int(m.group(4), base)
        except ValueError:
            return width, None
    if re.fullmatch(r"[0-9]+", text):
        return None, int(text)
    return None, None


def lex(text: str, include_defines: Callable[[str], set[str]] | None = None) -> Lexed:
    """Tokenize ``text``. ``include_defines(name)`` returns the macros an included file
    defines (or an empty set when it cannot be found)."""
    tokens: list[Tok] = []
    comments: list[Comment] = []
    code_lines: set[int] = set()
    includes: list[tuple[str, int]] = []
    defines: set[str] = set(PREDEFINED)
    errors: list[str] = []
    # Conditional stack: (this branch active, some branch already taken, parent active).
    stack: list[tuple[bool, bool, bool]] = []
    i, n, line = 0, len(text), 1
    last_code_line = 0

    def active() -> bool:
        return all(level[0] for level in stack)

    def emit(kind: str, value: str, at: int) -> None:
        if active():
            tokens.append(Tok(kind, value, at))

    def mark(start_line: int, end_line: int) -> None:
        nonlocal last_code_line
        code_lines.update(range(start_line, end_line + 1))
        last_code_line = end_line

    def rest_of_line(pos: int) -> int:
        """End of a directive line, honouring backslash continuations."""
        while pos < n and text[pos] != "\n":
            if text[pos] == "\\" and pos + 1 < n and text[pos + 1] == "\n":
                pos += 2
                continue
            if text.startswith("//", pos):
                break
            pos += 1
        return pos

    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            comments.append(Comment(line, line, text[i + 2 : end], last_code_line != line))
            i = end
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end
            body = text[i + 2 : end]
            comments.append(Comment(line, line + body.count("\n"), body, last_code_line != line))
            line += body.count("\n")
            i = end + 2
            continue
        start_line = line
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                if text[j] == "\\":
                    j += 1
                j += 1
            value = text[i : j + 1]
            line += value.count("\n")
            mark(start_line, line)
            emit("str", value, start_line)
            i = j + 1
            continue
        if c == "`":
            m = _ID.match(text, i + 1)
            if not m:
                mark(line, line)
                emit("op", "`", line)
                i += 1
                continue
            name = m.group(0)
            j = m.end()
            if name in COND_DIRECTIVES:
                mark(line, line)
                arg = ""
                if name in ("ifdef", "ifndef", "elsif"):
                    am = re.compile(r"[ \t]*([A-Za-z_][A-Za-z0-9_$]*)").match(text, j)
                    if am:
                        arg, j = am.group(1), am.end()
                if name in ("ifdef", "ifndef"):
                    parent = active()
                    cond = (arg in defines) == (name == "ifdef")
                    stack.append((cond, cond, parent))
                elif name == "elsif":
                    if not stack:
                        errors.append(f"line {line}: `elsif without `ifdef")
                    else:
                        _, taken, parent = stack[-1]
                        cond = (not taken) and arg in defines
                        stack[-1] = (cond, taken or cond, parent)
                elif name == "else":
                    if not stack:
                        errors.append(f"line {line}: `else without `ifdef")
                    else:
                        _, taken, parent = stack[-1]
                        stack[-1] = (not taken, True, parent)
                elif stack:
                    stack.pop()
                else:
                    errors.append(f"line {line}: `endif without `ifdef")
                i = j
                continue
            if name in LINE_DIRECTIVES:
                end = rest_of_line(j)
                body = text[j:end]
                mark(line, line + body.count("\n"))
                if active():
                    if name == "define":
                        dm = _ID.search(body)
                        if dm:
                            defines.add(dm.group(0))
                    elif name == "undef":
                        dm = _ID.search(body)
                        if dm:
                            defines.discard(dm.group(0))
                    elif name == "include":
                        im = re.search(r'["<]([^">]+)[">]', body)
                        if im:
                            includes.append((im.group(1), line))
                            if include_defines:
                                defines.update(include_defines(im.group(1)))
                line += body.count("\n")
                i = end
                continue
            mark(line, line)
            emit("macro", "`" + name, line)
            i = j
            continue
        if text.startswith("(*", i) and not re.match(r"\(\*\s*\)", text[i:]):
            end = text.find("*)", i + 2)
            end = n if end < 0 else end
            body = text[i + 2 : end]
            line += body.count("\n")
            mark(start_line, line)
            emit("attr", body.strip(), start_line)
            i = end + 2
            continue
        if c.isdigit():
            m = _DEC.match(text, i)
            assert m
            j = m.end()
            bm = _BASED.match(text, j)
            if bm and not m.group(1) and not m.group(2):
                j = bm.end()
            mark(line, line)
            emit("num", text[i:j], line)
            i = j
            continue
        if c == "'":
            bm = _BASED.match(text, i)
            um = _UNBASED.match(text, i)
            if bm:
                mark(line, line)
                emit("num", bm.group(0).strip(), line)
                i = bm.end()
                continue
            if um:
                mark(line, line)
                emit("num", um.group(0), line)
                i = um.end()
                continue
        if c == "$":
            m = _ID.match(text, i + 1)
            if m:
                mark(line, line)
                emit("sys", "$" + m.group(0), line)
                i = m.end()
                continue
        if c == "\\":
            m = re.compile(r"\\\S+").match(text, i)
            assert m
            mark(line, line)
            emit("id", m.group(0), line)
            i = m.end()
            continue
        m = _ID.match(text, i)
        if m:
            mark(line, line)
            emit("id", m.group(0), line)
            i = m.end()
            continue
        for op in OPERATORS:
            if text.startswith(op, i):
                break
        else:
            op = c
        mark(line, line)
        emit("op", op, line)
        i += len(op)
    if stack:
        errors.append("unterminated `ifdef")
    return Lexed(tokens, comments, code_lines, includes, defines, errors)


# -- outline: modules, ports, parameters and declarations, from the tokens --------------------
#
# What the header checks (S2), the literal checks (S8), the line count (S10), the cone check's
# port lines, the header records and the design pages need without running a tool: where
# each module starts and ends, its ports and parameters as written, its declarations, its
# instances, and which tokens are statements. No statement is parsed: a process body is only
# skipped over (the rules on statements read Verilator's tree, vtree.py).

TYPE_WORDS = {
    "logic", "bit", "reg", "wire", "var", "int", "integer", "byte", "shortint", "longint",
    "tri", "wand", "wor", "uwire", "supply0", "supply1", "signed", "unsigned", "enum",
    "struct", "union", "packed", "time", "real", "shortreal", "string",
}
KEYWORDS = TYPE_WORDS | {
    "module", "endmodule", "input", "output", "inout", "ref", "parameter", "localparam",
    "assign", "always", "always_ff", "always_comb", "always_latch", "initial", "final",
    "begin", "end", "if", "else", "case", "casez", "casex", "endcase", "default", "for",
    "foreach", "while", "repeat", "forever", "do", "generate", "endgenerate", "genvar",
    "function", "endfunction", "task", "endtask", "typedef", "posedge", "negedge", "or",
    "unique", "unique0", "priority", "return", "break", "continue", "automatic", "static",
    "import", "export", "package", "endpackage", "interface", "endinterface", "modport",
    "assert", "assume", "cover", "property", "endproperty", "sequence", "endsequence",
    "inside", "fork", "join", "join_any", "join_none", "disable", "void", "const",
}
PROCESS_WORDS = ("always_ff", "always_comb", "always_latch", "always", "initial", "final")
OPEN = {"(": ")", "[": "]", "{": "}"}


class OutlineError(Exception):
    pass


@dataclass
class Port:
    name: str
    direction: str
    line: int
    type_tokens: list[Tok]


@dataclass
class Param:
    name: str
    line: int
    first_line: int
    last_line: int
    value: list[Tok]
    local: bool
    in_header: bool


@dataclass
class Decl:
    name: str
    line: int
    dims: list[Tok]  # tokens inside every [...] of the declaration


@dataclass
class Instance:
    type_name: str
    name: str
    line: int
    tokens: list[Tok]


@dataclass
class Process:
    kind: str  # always_ff, always_comb, always, always_latch, initial, final
    line: int
    tokens: list[Tok]  # the body, declarations inside it left out


@dataclass
class Module:
    name: str
    line: int
    end_line: int
    ports: list[Port] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    decls: list[Decl] = field(default_factory=list)
    processes: list[Process] = field(default_factory=list)
    assigns: list[tuple[int, list[Tok]]] = field(default_factory=list)  # (line, right side)
    instances: list[Instance] = field(default_factory=list)
    enum_members: set[str] = field(default_factory=set)
    expr_tokens: list[list[Tok]] = field(default_factory=list)  # assigns, generate conditions
    tokens: list[Tok] = field(default_factory=list)
    # `module` to the `;` after the port list (parameters and ports): S10 counts it as one
    header_tokens: list[Tok] = field(default_factory=list)
    has_subprogram: bool = False  # a function or task

    @property
    def port_names(self) -> dict[str, Port]:
        return {p.name: p for p in self.ports}


def split_top(tokens: list[Tok], sep: str = ",") -> list[list[Tok]]:
    """Split on ``sep`` at bracket depth 0."""
    out: list[list[Tok]] = [[]]
    depth = 0
    for t in tokens:
        if t.kind == "op" and t.text in OPEN:
            depth += 1
        elif t.kind == "op" and t.text in OPEN.values():
            depth -= 1
        if depth == 0 and t.kind == "op" and t.text == sep:
            out.append([])
        else:
            out[-1].append(t)
    return [part for part in out if part]


def depth0(tokens: list[Tok]) -> list[Tok]:
    """Tokens outside every bracket."""
    out, depth = [], 0
    for t in tokens:
        if t.kind == "op" and t.text in OPEN:
            depth += 1
        elif t.kind == "op" and t.text in OPEN.values():
            depth -= 1
        elif depth == 0:
            out.append(t)
    return out


def bracket_contents(tokens: list[Tok]) -> list[Tok]:
    """Tokens inside any [...] (at any depth)."""
    out, depth = [], 0
    for t in tokens:
        if t.kind == "op" and t.text == "[":
            depth += 1
        elif t.kind == "op" and t.text == "]":
            depth -= 1
        elif depth > 0:
            out.append(t)
    return out


def _names(left: list[Tok]) -> list[Tok]:
    return [t for t in depth0(left) if t.kind == "id" and t.text not in KEYWORDS]


def _split_eq(item: list[Tok]) -> tuple[list[Tok], list[Tok]]:
    depth = 0
    for k, t in enumerate(item):
        if t.kind == "op" and t.text in OPEN:
            depth += 1
        elif t.kind == "op" and t.text in OPEN.values():
            depth -= 1
        elif depth == 0 and t.is_("="):
            return item[:k], item[k + 1:]
    return item, []


class _Cursor:
    def __init__(self, tokens: list[Tok]):
        self.t = [t for t in tokens if t.kind != "attr"]  # attributes carry no structure
        self.i = 0

    def peek(self, k: int = 0) -> Tok | None:
        return self.t[self.i + k] if self.i + k < len(self.t) else None

    def at(self, *texts: str, k: int = 0) -> bool:
        tok = self.peek(k)
        return tok is not None and tok.kind in ("id", "op") and tok.text in texts

    def next(self) -> Tok:
        tok = self.peek()
        if tok is None:
            raise OutlineError("unexpected end of file")
        self.i += 1
        return tok

    def balanced(self) -> list[Tok]:
        """A bracketed group at the cursor; its inner tokens."""
        if not self.at(*OPEN):
            tok = self.peek()
            raise OutlineError(f"line {tok.line if tok else '?'}: expected a bracket")
        self.next()
        depth, inner = 1, []
        while True:
            tok = self.next()
            if tok.kind == "op" and tok.text in OPEN:
                depth += 1
            elif tok.kind == "op" and tok.text in OPEN.values():
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(tok)

    def until(self, *stops: str) -> list[Tok]:
        """Up to (and past) the first depth-0 stop token; the tokens before it."""
        out, depth = [], 0
        while True:
            tok = self.next()
            if tok.kind == "op" and tok.text in OPEN:
                depth += 1
            elif tok.kind == "op" and tok.text in OPEN.values():
                depth -= 1
            elif depth == 0 and tok.text in stops and tok.kind in ("id", "op"):
                return out
            out.append(tok)

    def skip_to(self, end: str, start: str) -> None:
        """Past the ``end`` matching an already consumed ``start`` (nesting counted)."""
        depth = 1
        while depth:
            tok = self.next()
            depth += tok.is_(start) - tok.is_(end)

    def label(self) -> None:
        if self.at(":") and self.peek(1) is not None and self.peek(1).kind == "id":
            self.i += 2

    def statement(self, keep: list[Tok]) -> None:
        """Skip one procedural statement; its tokens go to ``keep``, declarations left out."""
        tok = self.peek()
        if tok is None:
            raise OutlineError("unexpected end of file in a statement")
        start = self.i
        if tok.kind == "id" and tok.text not in KEYWORDS and self.at(":", k=1):
            self.i += 2  # a statement label
            return self.statement(keep)
        if tok.is_("begin", "fork"):
            end = {"begin": ("end",), "fork": ("join", "join_any", "join_none")}[tok.text]
            self.next()
            self.label()
            while not self.at(*end):
                self.statement(keep)
            self.next()
            self.label()
            return None
        if tok.is_("unique", "unique0", "priority"):
            self.next()
            return self.statement(keep)
        if tok.is_("if"):
            self.next()
            keep += self.balanced()
            self.statement(keep)
            if self.at("else"):
                self.next()
                self.statement(keep)
            return None
        if tok.is_("case", "casez", "casex"):
            self.next()
            self._case(keep)
            return None
        if tok.is_("for", "foreach", "while", "repeat"):
            self.next()
            keep += self.balanced()
            return self.statement(keep)
        if tok.is_("forever"):
            self.next()
            return self.statement(keep)
        if tok.is_("do"):
            self.next()
            self.statement(keep)
            self.next()  # while
            keep += self.balanced()
            self.until(";")
            return None
        if tok.is_("#", "@"):
            self.next()
            self.balanced() if self.at("(") else self.next()
            return self.statement(keep)
        body = self.until(";")
        top = depth0(body)
        decl = bool(body) and body[0].kind == "id" and (
            body[0].text in TYPE_WORDS or body[0].text in ("automatic", "static", "const"))
        if not decl and len(top) >= 2 and top[0].kind == "id" and top[1].kind == "id":
            decl = top[0].text not in KEYWORDS
        if not decl:
            keep += self.t[start:self.i - 1]
        return None

    def _case(self, keep: list[Tok]) -> None:
        keep += self.balanced()
        if self.at("inside"):
            self.next()
        while not self.at("endcase"):
            if self.at("default"):
                self.next()
                if self.at(":"):
                    self.next()
            else:
                keep += self.until(":")
            self.statement(keep)
        self.next()


def outline(tokens: list[Tok]) -> list[Module]:
    """The modules of a token stream. Raises OutlineError on what it cannot follow."""
    c = _Cursor(tokens)
    out = []
    while c.peek() is not None:
        if c.at("module", "macromodule"):
            out.append(_module(c))
        else:
            c.next()
    return out


def _module(c: _Cursor) -> Module:
    start_i = c.i
    start = c.next()
    if c.at("automatic", "static"):
        c.next()
    name = c.next()
    if name.kind != "id":
        raise OutlineError(f"line {name.line}: expected a module name")
    mod = Module(name.text, start.line, start.line)
    body_start = c.i
    while c.at("import"):
        c.until(";")
    if c.at("#"):
        c.next()
        for item in split_top(c.balanced()):
            _param(mod, item, item[0].is_("localparam"), True)
    if c.at("("):
        _ports(mod, c.balanced())
    c.until(";")
    mod.header_tokens = c.t[start_i:c.i]
    while not c.at("endmodule"):
        if c.peek() is None:
            raise OutlineError(f"module {mod.name}: no endmodule")
        _item(c, mod)
    mod.end_line = c.next().line
    c.label()
    mod.tokens = c.t[body_start:c.i]
    return mod


def _param(mod: Module, item: list[Tok], local: bool, in_header: bool) -> None:
    left, value = _split_eq(item)
    names = _names(left)
    if names:
        mod.params.append(Param(names[-1].text, names[-1].line, item[0].line, item[-1].line,
                                value, local, in_header))


def _ports(mod: Module, inner: list[Tok]) -> None:
    direction = ""
    for item in split_top(inner):
        if item[0].is_("input", "output", "inout", "ref"):
            direction = item[0].text
            item = item[1:]
        left, _ = _split_eq(item)
        names = _names(left)
        if names:
            mod.ports.append(Port(names[-1].text, direction, names[-1].line, left[:-1]))


def _enum_members(mod: Module, toks: list[Tok]) -> None:
    for k, t in enumerate(toks):
        if t.is_("enum"):
            j = next((j for j in range(k, len(toks)) if toks[j].is_("{")), None)
            if j is None:
                return
            depth, inner = 0, []
            for u in toks[j:]:
                depth += u.is_("{") - u.is_("}")
                if depth == 0:
                    break
                inner.append(u)
            for part in split_top(inner[1:]):
                if part[0].kind == "id":
                    mod.enum_members.add(part[0].text)
            return


def _declare(mod: Module, toks: list[Tok]) -> None:
    """A data declaration statement (without its ';')."""
    _enum_members(mod, toks)
    parts = split_top(toks)
    first_left, _ = _split_eq(parts[0]) if parts else ([], [])
    top = [t for t in depth0(first_left) if t.kind == "id"]
    if not top:
        return
    type_dims = bracket_contents(first_left[:first_left.index(top[-1])])
    for k, part in enumerate(parts):
        left, _ = _split_eq(part)
        names = [top[-1]] if k == 0 else [t for t in depth0(left) if t.kind == "id"][:1]
        if names:
            rest = left[left.index(names[0]) + 1:]
            mod.decls.append(Decl(names[0].text, names[0].line,
                                  type_dims + bracket_contents(rest)))


def _item(c: _Cursor, mod: Module) -> None:
    tok = c.peek()
    assert tok is not None
    if tok.is_(*PROCESS_WORDS):
        c.next()
        if c.at("@"):
            c.next()
            c.balanced() if c.at("(") else c.next()
        body: list[Tok] = []
        c.statement(body)
        mod.processes.append(Process(tok.text, tok.line, body))
    elif tok.is_("assign"):
        c.next()
        toks = c.until(";")
        for part in split_top(toks):
            mod.assigns.append((part[0].line, _split_eq(part)[1]))
        mod.expr_tokens.append(toks)
    elif tok.is_("function", "task"):
        end = "endfunction" if tok.text == "function" else "endtask"
        mod.has_subprogram = True
        while not c.at(end):
            c.next()
        c.next()
        c.label()
    elif tok.is_("typedef"):
        c.next()
        _enum_members(mod, c.until(";"))
    elif tok.is_("localparam", "parameter"):
        c.next()
        for part in split_top(c.until(";")):
            _param(mod, part, tok.text == "localparam", False)
    elif tok.is_("genvar"):
        c.next()
        c.until(";")
    elif tok.is_("for", "if", "case"):
        c.next()
        mod.expr_tokens.append(c.balanced())
    elif tok.is_("begin", "end"):
        c.next()
        c.label()
    elif tok.is_("input", "output", "inout"):
        c.next()
        _ports(mod, [tok, *c.until(";")])
    elif tok.is_("import", "export", "assert", "assume", "cover", "modport"):
        c.until(";")
    elif tok.is_("property", "sequence"):
        c.next()
        c.skip_to("end" + tok.text, tok.text)
    elif tok.kind == "id" and tok.text in TYPE_WORDS:
        _declare(mod, c.until(";"))
    elif tok.kind == "id" and tok.text not in KEYWORDS:
        _instance_or_decl(c, mod, tok)
    else:
        c.next()


def _instance_or_decl(c: _Cursor, mod: Module, tok: Tok) -> None:
    """``type [#(...)] name [range] (...);`` is an instance; ``type name ...;`` (a user
    type) a declaration."""
    j = 3 if c.at("::", k=1) else 1
    start = c.i
    if c.at("#", k=j):
        c.i += j + 1
        c.balanced()
        name = c.next()
        toks = c.t[start:c.i] + c.until(";")
        mod.instances.append(Instance(tok.text, name.text, tok.line, toks))
        mod.expr_tokens.append(toks)
        return
    name = c.peek(j)
    k = j + 1
    while c.at("[", k=k):  # an instance array: type name [range] (...)
        depth = 0
        while (t := c.peek(k)) is not None:
            depth += t.is_("[") - t.is_("]")
            k += 1
            if depth == 0:
                break
    if name is not None and name.kind == "id" and c.at("(", k=k):
        toks = c.until(";")
        mod.instances.append(Instance(tok.text, name.text, tok.line, toks))
        mod.expr_tokens.append(c.t[start:c.i])
    elif name is not None and name.kind == "id":
        _declare(mod, c.until(";"))
    else:
        c.next()
