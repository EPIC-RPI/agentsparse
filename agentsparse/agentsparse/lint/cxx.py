"""HLS C++ rules H1-H6 (H7, compiling with plain g++ and passing the testbench, is the
regression's job).

A C++ tokenizer that keeps preprocessor lines as single tokens, a function-definition
finder (brace depth, with ``namespace`` and ``extern "C"`` blocks transparent), and a loop
finder that knows C labels. Stage functions are the functions defined in the portable core
headers; the top function is the study's ``top`` (or, without a study, any function holding
an ``INTERFACE`` pragma).

Limits (lexical, no compiler front end): ``#if`` / ``#ifdef`` branches are not evaluated
(both are read), macros are not expanded (a macro that opens a brace or hides a loop
misleads the finders), and types are not resolved (H5 sees ``int`` written out, not an alias
of it). No installed tool gives a C++ syntax tree here: Vitis HLS 2023.2 ships clang 3.9,
which has no JSON AST dump, and the clang 22 in the Allo LLVM build is a sandbox build, not
an install. The route is clang from conda-forge in a dedicated env
(``clang -Xclang -ast-dump=json``: FunctionDecl, LabelStmt and ForStmt carry exactly what
H1, H4 and H6 read), with this finder kept for headers and pragmas, which are lexical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import headers as hdrs
from .report import Violation

CXX_OPS = sorted(
    [
        "<<=", ">>=", "...", "->", "::", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&",
        "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "##",
    ],
    key=len,
    reverse=True,
)
CXX_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "return", "break",
    "continue", "goto", "sizeof", "static_assert", "alignof", "decltype", "typeid", "new",
    "delete", "throw", "catch", "try",
}
WIDTH_TYPES = {"int", "long", "short", "unsigned", "signed", "char"}
VENDOR_INCLUDE = re.compile(r"^(ap_\w+|hls_\w+|etc/autopilot\w*|autopilot\w*|ap_axi_sdata)"
                            r"(\.h|\.hpp)?$")
PRAGMA_HLS = re.compile(r"^#\s*pragma\s+HLS\b\s*(\w*)", re.IGNORECASE)
FUNC_LIMIT = 80


@dataclass(frozen=True)
class CTok:
    kind: str  # id, num, str, chr, op, pp
    text: str
    line: int


@dataclass
class CLexed:
    tokens: list[CTok]
    comments: list[tuple[int, int, str]]  # (line, end_line, text)
    code_lines: set[int]
    comment_only: set[int]


def lex(text: str) -> CLexed:
    tokens: list[CTok] = []
    comments: list[tuple[int, int, str]] = []
    code_lines: set[int] = set()
    i, n, line = 0, len(text), 1
    line_start = True
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
            line_start = True
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            comments.append((line, line, text[i + 2 : end]))
            i = end
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end
            body = text[i + 2 : end]
            comments.append((line, line + body.count("\n"), body))
            line += body.count("\n")
            i = end + 2
            continue
        start = line
        if c == "#" and line_start:
            j = i
            while j < n and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n and text[j + 1] == "\n":
                    j += 2
                    line += 1
                    continue
                if text.startswith("//", j):
                    break
                j += 1
            tokens.append(CTok("pp", text[i:j].strip(), start))
            code_lines.update(range(start, line + 1))
            i = j
            line_start = False
            continue
        line_start = False
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\\":
                    j += 1
                j += 1
            tokens.append(CTok("str" if c == '"' else "chr", text[i : j + 1], start))
            code_lines.add(start)
            i = j + 1
            continue
        m = re.compile(r"[A-Za-z_][A-Za-z0-9_]*").match(text, i)
        if m:
            tokens.append(CTok("id", m.group(0), line))
            code_lines.add(line)
            i = m.end()
            continue
        m = re.compile(r"(0[xX][0-9a-fA-F']+|[0-9][0-9.']*([eE][+-]?[0-9]+)?)[uUlLfF]*").match(
            text, i)
        if m:
            tokens.append(CTok("num", m.group(0), line))
            code_lines.add(line)
            i = m.end()
            continue
        op = next((o for o in CXX_OPS if text.startswith(o, i)), c)
        tokens.append(CTok("op", op, line))
        code_lines.add(line)
        i += len(op)
    comment_only: set[int] = set()
    for first, last, _ in comments:
        comment_only.update(k for k in range(first, last + 1) if k not in code_lines)
    return CLexed(tokens, comments, code_lines, comment_only)


@dataclass
class Loop:
    keyword: str
    line: int
    label: str | None
    start: int  # token index of the keyword
    end: int  # token index past the body
    nested: bool = False
    unrolled: bool = False


@dataclass
class Function:
    name: str
    file: str
    decl_line: int  # first line of the declaration
    end_line: int
    sig: tuple[int, int]  # token range of the declaration (before the body brace)
    body: tuple[int, int]  # token range inside the braces
    header: hdrs.Header
    has_header: bool
    loops: list[Loop] = field(default_factory=list)


@dataclass
class CxxFile:
    path: Path
    rel: str
    lexed: CLexed
    functions: list[Function]

    @property
    def is_compat(self) -> bool:
        return "compat" in self.path.name


def _match(tokens: list[CTok], k: int, open_: str, close: str) -> int:
    depth = 0
    for j in range(k, len(tokens)):
        if tokens[j].kind == "op" and tokens[j].text == open_:
            depth += 1
        elif tokens[j].kind == "op" and tokens[j].text == close:
            depth -= 1
            if depth == 0:
                return j
    return len(tokens) - 1


def load(path: Path, rel: str) -> CxxFile:
    lexed = lex(path.read_text(errors="replace"))
    toks = lexed.tokens
    functions: list[Function] = []
    stmt_start = 0
    k = 0
    while k < len(toks):
        t = toks[k]
        if t.kind == "pp" or t.kind == "op" and t.text in (";", "}"):
            stmt_start = k + 1
        elif t.kind == "op" and t.text == "{":
            head = toks[stmt_start:k]
            words = [h.text for h in head if h.kind == "id"]
            if (head and head[0].text == "namespace") or (
                len(head) == 2 and head[0].text == "extern" and head[1].kind == "str"
            ):
                stmt_start = k + 1  # transparent scope
            else:
                close = _match(toks, k, "{", "}")
                fn = _function(head, words, toks, stmt_start, k, close, lexed, rel)
                if fn:
                    functions.append(fn)
                k = close
                stmt_start = close + 1
        k += 1
    return CxxFile(path, rel, lexed, functions)


def _function(head, words, toks, start, open_k, close, lexed: CLexed, rel: str):
    if not head or any(w in ("struct", "class", "union", "enum", "typedef") for w in words):
        return None
    if any(h.kind == "op" and h.text == "=" for h in head):
        return None
    # name ( ... ) [const|noexcept|override]* {
    j = len(head) - 1
    while j >= 0 and head[j].kind == "id" and head[j].text in ("const", "noexcept", "override"):
        j -= 1
    if j < 0 or head[j].text != ")":
        return None
    depth = 0
    while j >= 0:
        if head[j].text == ")":
            depth += 1
        elif head[j].text == "(":
            depth -= 1
            if depth == 0:
                break
        j -= 1
    if j < 1 or head[j - 1].kind != "id" or head[j - 1].text in CXX_KEYWORDS:
        return None
    name = head[j - 1].text
    decl_line = head[0].line
    above = []
    line = decl_line - 1
    while line in lexed.comment_only:
        above.append(line)
        line -= 1
    lines: list[tuple[int, str]] = []
    for first, _last, text in lexed.comments:
        if first in above:
            for off, part in enumerate(text.split("\n")):
                lines.append((first + off, part))
    hdr = hdrs.parse(sorted(lines))
    fn = Function(name, rel, decl_line, toks[close].line, (start, open_k), (open_k + 1, close),
                  hdr, bool(lines))
    fn.loops = _loops(toks, open_k + 1, close)
    return fn


_SPECIFIERS = {"static", "inline", "constexpr", "extern", "virtual"}


def port_infos(f: CxxFile, fn: Function) -> list[hdrs.PortInfo] | None:
    """The stage's "ports" for the ``Interfaces:`` check: its parameters (by value or
    ``const``: inputs; a non-const pointer or reference: direction unknown) and, for a
    non-void function, ``return`` (an output). None when the signature does not parse."""
    head = f.lexed.tokens[fn.sig[0] : fn.sig[1]]
    j = len(head) - 1
    while j >= 0 and head[j].kind == "id" and head[j].text in ("const", "noexcept", "override"):
        j -= 1
    if j < 0 or head[j].text != ")":
        return None
    close, depth = j, 0
    while j >= 0:
        depth += head[j].text == ")"
        depth -= head[j].text == "("
        if depth == 0:
            break
        j -= 1
    if j < 1:
        return None
    ret = [t.text for t in head[: j - 1] if t.text not in _SPECIFIERS]
    pieces: list[list[CTok]] = [[]]
    depth = paren = 0  # template-argument depth; () and [] depth (a > inside is an operator)
    for t in head[j + 1 : close]:
        if t.text in ("(", "["):
            paren += 1
        elif t.text in (")", "]"):
            paren -= 1
        elif paren == 0 and t.text == "<":
            depth += 1
        elif paren == 0 and t.text in (">", ">>"):
            depth -= len(t.text)
        if t.text == "," and depth == 0 and paren == 0:
            pieces.append([])
            continue
        pieces[-1].append(t)
    out: list[hdrs.PortInfo] = []
    for piece in pieces:
        texts = [t.text for t in piece]
        if "=" in texts:
            piece = piece[: texts.index("=")]
        if "[" in [t.text for t in piece]:
            piece = piece[: [t.text for t in piece].index("[")]
        ids = [t for t in piece if t.kind == "id"]
        if not piece or texts == ["void"]:
            continue
        if len(ids) < 2:  # an unnamed parameter, or a parse we do not follow
            return None
        by_ref = any(t.text in ("*", "&", "&&") for t in piece)
        const = any(t.text == "const" for t in piece)
        out.append(hdrs.PortInfo(ids[-1].text, "input" if const or not by_ref else ""))
    if ret and ret != ["void"]:
        out.append(hdrs.PortInfo("return", "output"))
    return out


def stream_params(f: CxxFile, fn: Function) -> set[str]:
    """Names of the parameters of ``fn`` declared ``hls::stream<...>`` (by reference)."""
    head = f.lexed.tokens[fn.sig[0] : fn.sig[1]]
    try:
        open_k = next(k for k in range(len(head) - 1, 0, -1)
                      if head[k].text == "(" and head[k - 1].text == fn.name)
    except StopIteration:
        return set()
    out: set[str] = set()
    piece: list[CTok] = []
    depth = 0
    for t in [*head[open_k + 1 :], CTok("op", ",", 0)]:
        depth += (t.text in ("(", "[", "<")) - (t.text in (")", "]", ">")) - 2 * (t.text == ">>")
        if (t.text == "," and depth == 0) or depth < 0:
            texts = [q.text for q in piece]
            ids = [q for q in piece if q.kind == "id"]
            if "stream" in texts and ids:
                out.add(ids[-1].text)
            piece = []
            if depth < 0:
                break
            continue
        piece.append(t)
    return out


def _loops(toks: list[CTok], lo: int, hi: int) -> list[Loop]:
    loops: list[Loop] = []
    skip_while: set[int] = set()
    for k in range(lo, hi):
        t = toks[k]
        if t.kind != "id" or t.text not in ("for", "while", "do") or k in skip_while:
            continue
        label = None
        if k - 2 >= lo and toks[k - 1].text == ":" and toks[k - 2].kind == "id" and (
            toks[k - 2].text not in CXX_KEYWORDS
        ):
            before = toks[k - 3] if k - 3 >= lo else None
            if before is None or before.kind == "pp" or before.text in (";", "{", "}", ")"):
                label = toks[k - 2].text
        j = k + 1
        if t.text != "do" and j < hi and toks[j].text == "(":
            j = _match(toks, j, "(", ")") + 1
        if j < hi and toks[j].text == "{":
            end = _match(toks, j, "{", "}") + 1
        else:
            end = j
            while end < hi and toks[end].text != ";":
                end += 1
            end += 1
        if t.text == "do" and end < hi and toks[end].text == "while":
            skip_while.add(end)
        loops.append(Loop(t.text, t.line, label, k, end))
    for loop in loops:
        loop.nested = any(o is not loop and o.start < loop.start < o.end for o in loops)
        inner = [o for o in loops if o is not loop and loop.start < o.start < loop.end]
        for k in range(loop.start, loop.end):
            if any(o.start <= k < o.end for o in inner):
                continue
            tok = toks[k]
            if (tok.kind == "id" and tok.text == "HLS_UNROLL") or (
                tok.kind == "pp" and re.search(r"pragma\s+HLS\s+unroll", tok.text, re.I)
            ):
                loop.unrolled = True
                break
    return loops


# -- rules ----------------------------------------------------------------------------------------


def check(files: list[CxxFile], top: str | None, directives: list[Path], rel_of,
          params: set[str] | None = None) -> tuple[list[Violation], list[Function], list[Function]]:
    """All HLS rules over the core files. Returns (violations, stages, tops)."""
    out: list[Violation] = []

    def v(file: str, line: int, rule: str, msg: str) -> None:
        out.append(Violation(file, line, rule, msg))

    headers_ = [f for f in files if f.path.suffix in (".h", ".hpp", ".hh") and not f.is_compat]
    sources = [f for f in files if f.path.suffix in (".cpp", ".cc", ".cxx")]
    stages = [fn for f in headers_ for fn in f.functions]
    tops: list[Function] = []
    for f in sources:
        for fn in f.functions:
            is_top = fn.name == top if top else any(
                t.kind == "pp" and re.search(r"pragma\s+HLS\s+interface", t.text, re.I)
                for t in f.lexed.tokens[fn.body[0] : fn.body[1]]
            )
            if is_top:
                tops.append(fn)
            else:
                v(f.rel, fn.decl_line, "H1", f"function `{fn.name}` is defined outside the "
                                             "portable core headers; stages live in hls/*.h")
    stage_names = {fn.name for fn in stages}
    by_file = {f.rel: f for f in files}
    for fn in stages:
        f = by_file[fn.file]
        loc = len([n for n in f.lexed.code_lines if fn.decl_line <= n <= fn.end_line])
        if loc > FUNC_LIMIT:
            v(fn.file, fn.decl_line, "H1", f"stage `{fn.name}` has {loc} lines of code "
                                           f"(ceiling {FUNC_LIMIT}); split it")
        _check_stage_header(fn, f, params, v)
        _check_loops(fn, v)
    for f in headers_:
        _check_core_file(f, v)
    for fn in tops:
        _check_top(fn, by_file[fn.file], stage_names, v)
    for f in headers_ + sources:
        if not f.is_compat:
            _check_widths(f, v)
    for path in directives:
        _check_directives(path, rel_of(path), stages + tops, v)
    return out, stages, tops


def _check_stage_header(fn: Function, f: CxxFile, params: set[str] | None, v) -> None:
    hdr = fn.header
    if not fn.has_header or not hdr.tags:
        v(fn.file, fn.decl_line, "H2", f"stage `{fn.name}` has no header comment with the tags "
                                       + ", ".join(hdrs.HLS_TAGS))
        return
    for tag, at in hdr.duplicates:
        v(fn.file, at, "H2", f"tag `{tag}:` appears twice")
    missing = [t for t in hdrs.HLS_TAGS if t not in hdr.tags and t != "Golden"]
    if missing:
        v(fn.file, fn.decl_line, "H2", f"header of `{fn.name}` is missing tag(s): "
                                       + ", ".join(f"{t}:" for t in missing))
    for tag in hdrs.HLS_TAGS:
        if tag in hdr.tags and tag != "Golden" and not hdr.value(tag):
            v(fn.file, hdr.lines[tag], "H2", f"tag `{tag}:` is empty")
    if hdr.value("Stage") and hdr.value("Stage").split()[0] != fn.name:
        v(fn.file, hdr.lines["Stage"], "H2", f"`Stage: {hdr.value('Stage')}` does not name the "
                                             f"function `{fn.name}`")
    if params is not None and "Parameters" in hdr.tags:
        for name in hdr.parameter_names():
            if re.fullmatch(r"[A-Z][A-Z0-9_]+", name) and name not in params:
                v(fn.file, hdr.lines["Parameters"], "H2", f"`Parameters:` lists {name}, which "
                                                          "model/config.py PARAMS does not define")
        used = sorted({t.text for t in f.lexed.tokens[fn.sig[0] : fn.body[1]] if t.kind == "id"}
                      & params)
        unlisted = [u for u in used if not hdr.mentions(u)]
        if unlisted:
            v(fn.file, hdr.lines["Parameters"], "H2", "`Parameters:` does not list "
              + ", ".join(unlisted) + " (used in this stage)")
    ports = port_infos(f, fn)
    tag = hdrs.parse_interfaces(hdr.value("Interfaces"))
    if "Interfaces" in hdr.tags:  # structured group grammar; a free-form tag is not checked
        # An `hls::stream` parameter is a whole valid/ready stream (Vitis makes the
        # handshake): a `[stream]` group of such parameters needs no `_valid`/`_ready` names.
        streams = stream_params(f, fn)
        exempt = {f"`Interfaces:` group `{g.label} [stream]` needs exactly one"
                  for g in tag.groups if g.kind == "stream" and g.names
                  and set(g.names) <= streams}
        for msg in hdrs.interface_problems(tag, ports):
            if not any(msg.startswith(e) for e in exempt):
                v(fn.file, hdr.lines["Interfaces"], "H2", msg)
    lat = hdrs.parse_latency(hdr.value("Latency")) if "Latency" in hdr.tags else None
    # A header with free-form Interfaces: keeps its latency text unjudged.
    if lat is not None and ports is not None and tag.style != "free":
        known = {p.name for p in ports if p.direction == "input"}
        bad = [n for n in lat.names if n not in known and not hdr.mentions(n)]
        if bad:
            v(fn.file, hdr.lines["Latency"], "H2", f"`Latency: {lat.expr} cycles` uses "
              + ", ".join(bad) + ", not a parameter of the stage (list it in `Parameters:`, "
              "or write the expression as prose)")
    for at, msg in hdrs.optional_tag_problems(hdr):
        v(fn.file, at, "G1", msg)
    if "Golden" not in hdr.tags:
        v(fn.file, fn.decl_line, "G1", f"stage `{fn.name}` has no `Golden:` tag")
    elif not (hdr.golden() or hdr.structural()):
        v(fn.file, hdr.lines["Golden"], "G1", f"`Golden: {hdr.value('Golden')}` is neither "
                                              "model/<file>.py::<function> nor "
                                              "`none (structural)`")


def _check_loops(fn: Function, v) -> None:
    text = [t for _, t in fn.header.text]
    for loop in fn.loops:
        if loop.label is None:
            if not loop.nested and not loop.unrolled:
                v(fn.file, loop.line, "H6", f"`{loop.keyword}` loop in `{fn.name}` has no label; "
                                            "label it so directives.tcl can target it")
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(loop.label)}(?![A-Za-z0-9_])")
        if not any(pat.search(s) and re.search(r"\bII\b", s) for s in text) and not loop.unrolled:
            v(fn.file, loop.line, "H6", f"loop `{loop.label}`: its target II is not stated in the "
                                        f"header of `{fn.name}` (e.g. `{loop.label}: II=1`)")


def _check_core_file(f: CxxFile, v) -> None:
    for t in f.lexed.tokens:
        if t.kind == "pp":
            m = re.match(r'#\s*include\s*[<"]([^>"]+)[>"]', t.text)
            if m and VENDOR_INCLUDE.match(Path(m.group(1)).name) and "compat" not in m.group(1):
                v(f.rel, t.line, "H3", f"vendor header <{m.group(1)}> in the portable core; "
                                       "include it through the compatibility header")
            pm = PRAGMA_HLS.match(t.text)
            if pm:
                what = "interface pragma" if pm.group(1).lower() == "interface" else "HLS pragma"
                v(f.rel, t.line, "H3", f"{what} in the portable core; tuning goes in "
                                       "directives.tcl by loop label, interfaces in the top")
    toks = f.lexed.tokens
    for k, t in enumerate(toks[:-2]):
        if t.kind == "id" and t.text == "_Pragma" and "HLS" in toks[k + 2].text:
            v(f.rel, t.line, "H3", "_Pragma(\"HLS ...\") in the portable core; use directives.tcl "
                                   "(or HLS_UNROLL() for a structural unroll)")


def _check_top(fn: Function, f: CxxFile, stage_names: set[str], v) -> None:
    toks = f.lexed.tokens
    k, hi = fn.body
    while k < hi:
        t = toks[k]
        if t.kind == "pp":
            pm = PRAGMA_HLS.match(t.text)
            if pm and pm.group(1).lower() != "interface":
                v(fn.file, t.line, "H4", f"`#pragma HLS {pm.group(1)}` in the top function; only "
                                         "interface pragmas belong here (tuning: directives.tcl)")
            k += 1
            continue
        if t.text in ("if", "for", "while", "do", "switch", "{"):
            v(fn.file, t.line, "H4", f"`{t.text}` in the top function; the top only declares "
                                     "streams and calls stages")
            end = k + 1
            if t.text != "{" and end < hi and toks[end].text == "(":
                end = _match(toks, end, "(", ")") + 1
            if end < hi and toks[end].text == "{":
                end = _match(toks, end, "{", "}") + 1
            else:
                while end < hi and toks[end].text != ";":
                    end += 1
                end += 1
            k = end
            continue
        end = k
        depth = 0
        while end < hi:
            if toks[end].text in "([{":
                depth += 1
            elif toks[end].text in ")]}":
                depth -= 1
            elif toks[end].text == ";" and depth == 0:
                break
            end += 1
        stmt = toks[k:end]
        k = end + 1
        if not stmt:
            continue
        if stmt[0].text == "return" and len(stmt) == 1:
            continue
        if stmt[0].kind == "id" and len(stmt) >= 3 and stmt[1].text == "(" and stmt[-1].text == ")":
            if stmt[0].text not in stage_names:
                v(fn.file, stmt[0].line, "H4", f"call to `{stmt[0].text}`, which is not a stage "
                                               "function of the portable core")
            continue
        if any(s.kind == "id" and "stream" in s.text.lower() for s in stmt[:4]):
            continue
        v(fn.file, stmt[0].line, "H4", "statement in the top function other than a stream "
                                       "declaration or a stage call")


def _template_end(toks: list[CTok], k: int) -> int:
    """Index of the ``>`` closing the template argument list that opens at ``toks[k]``
    (``<``). The lexer reads ``>>`` as one token, so ``hls::stream<ap_uint<8>>`` closes
    two lists with it; ``<``, ``>`` and ``>>`` inside parentheses (``N = (8 >> 1)``) are
    expressions, not brackets."""
    depth = paren = 0
    for j in range(k, len(toks)):
        text = toks[j].text
        if toks[j].kind != "op":
            continue
        if text in ("(", "["):
            paren += 1
        elif text in (")", "]"):
            paren -= 1
        elif paren == 0 and text in ("<", ">", ">>"):
            depth += 1 if text == "<" else -(len(text))
            if depth <= 0:
                return j
    return len(toks) - 1


def _check_widths(f: CxxFile, v) -> None:
    toks = f.lexed.tokens
    skip: set[int] = set()
    for k, t in enumerate(toks):
        nxt = toks[k + 1].text if k + 1 < len(toks) else ""
        if t.kind == "id" and t.text == "template" and nxt == "<":
            skip.update(range(k + 1, _template_end(toks, k + 1) + 1))
        if t.kind == "id" and t.text in ("static_assert", "sizeof") and k + 1 < len(toks) and (
            toks[k + 1].text == "("
        ):
            skip.update(range(k, _match(toks, k + 1, "(", ")") + 1))
        if t.kind == "id" and t.text == "for" and k + 2 < len(toks) and toks[k + 1].text == "(":
            skip.add(k + 2)  # for (int i = ...): a loop induction variable
            if toks[k + 2].text == "unsigned" and k + 3 < len(toks):
                skip.add(k + 3)
    seen: set[int] = set()
    for k, t in enumerate(toks):
        if t.kind == "id" and t.text in WIDTH_TYPES and k not in skip and t.line not in seen:
            seen.add(t.line)
            v(f.rel, t.line, "H5", f"`{t.text}` relies on the platform's integer width; use a "
                                   "fixed-width type (HLS_INT/HLS_UINT, intN_t)")


def _check_directives(path: Path, rel: str, functions: list[Function], v) -> None:
    """Loop locations (``func/label``) must name a real function and label. A bare word may
    be a function or a variable (array_partition takes both), so only ``a/b`` is checked."""
    labels = {fn.name: {lp.label for lp in fn.loops if lp.label} for fn in functions}
    for no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.lstrip().startswith("set_directive_"):
            continue
        for word in line.split()[1:]:
            parts = word.strip('"{}').split("/")
            if len(parts) < 2 or not all(re.fullmatch(r"[A-Za-z_]\w*", p) for p in parts):
                continue
            func, label = parts[0], parts[-1]
            if func not in labels:
                v(rel, no, "H3", f"directive targets `{word}`, but `{func}` is not a function of "
                                 "the core")
            elif label not in labels[func]:
                v(rel, no, "H3", f"directive targets loop `{word}`, but `{func}` has no loop "
                                 f"labelled `{label}`")
