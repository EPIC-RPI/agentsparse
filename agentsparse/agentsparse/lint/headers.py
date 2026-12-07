"""Header tag blocks (rules S2 and H2).

A header is a run of comment lines. A tag line starts with ``Tag:`` after the comment
marker; following untagged, non-empty comment lines continue the previous tag; an empty
comment line ends the tag. Text before the first tag and after a blank line is free prose.
``Interfaces:`` lists port groups separated by ``;`` outside parentheses; ``Parameters:``
lists config.py names separated by commas (a parenthetical note after a name is allowed).

Machine-readable forms (docs/contracts/hardware-style.md):

- ``Interfaces:`` in the group grammar ``<label> [<kind>]: <port>, <port>, <glob_*>
  [(<note>)]`` (:func:`parse_interfaces`, :func:`interface_problems`, and for a file
  :func:`interfaces`). A tag with no entry of that shape is free-form prose:
  still accepted, reported as deprecated (I5).
- ``Latency:`` with a leading expression over parameter names, ``2*N_IN + 4 cycles; ...``
  or ``0 (combinational)`` (:func:`parse_latency`, :func:`eval_latency`, and for a file
  :func:`latency`). Any other text is free prose, as before.
"""

from __future__ import annotations

import ast
import fnmatch
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

SV_TAGS = ("Module", "Function", "Golden", "Latency", "Interfaces", "Parameters")
HLS_TAGS = ("Stage", "Function", "Golden", "Latency", "Interfaces", "Parameters")
# Optional tags (hardware-style.md): a second golden function for
# timing, checked like Golden (G2); a shared testbench directory, checked by G3.
OPTIONAL_TAGS = ("Golden-timing", "Testbench")
ALL_TAGS = ("Module", "Stage", "Function", "Golden-timing", "Golden", "Latency", "Interfaces",
            "Parameters", "Testbench")
_TAG = re.compile(r"^(" + "|".join(re.escape(t) for t in ALL_TAGS) + r")\s*:\s*(.*)$")
_OTHER_TAG = re.compile(r"^[A-Z][A-Za-z]*( [A-Za-z]+)?\s*:(\s|$)")  # `Timing:`, `See also:`
GOLDEN_REF = re.compile(r"^(model/[A-Za-z0-9_./-]+\.py)::([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_]"
                        r"[A-Za-z0-9_]*)?)\s*\.?$")
GOLDEN_NONE = re.compile(r"^none\s*\(structural\)")
TESTBENCH_DIR = re.compile(r"^(tb/[A-Za-z0-9_][A-Za-z0-9_./-]*?)/?\s*\.?$")


@dataclass
class Header:
    tags: dict[str, list[str]] = field(default_factory=dict)  # tag -> lines (first = tag line)
    lines: dict[str, int] = field(default_factory=dict)  # tag -> source line
    duplicates: list[tuple[str, int]] = field(default_factory=list)
    text: list[tuple[int, str]] = field(default_factory=list)  # every header line

    def value(self, tag: str) -> str:
        return " ".join(s.strip() for s in self.tags.get(tag, [])).strip()

    def golden(self) -> dict | None:
        """``{"file": ..., "function": ...}`` for a well-formed reference, else None."""
        m = GOLDEN_REF.match(self.value("Golden"))
        return {"file": m.group(1), "function": m.group(2)} if m else None

    def golden_timing(self) -> dict | None:
        """The ``Golden-timing:`` reference (same form as ``Golden:``), else None."""
        m = GOLDEN_REF.match(self.value("Golden-timing"))
        return {"file": m.group(1), "function": m.group(2)} if m else None

    def testbench(self) -> str | None:
        """The ``Testbench: tb/<dir>`` directory (no trailing slash), else None."""
        m = TESTBENCH_DIR.match(self.value("Testbench"))
        return m.group(1) if m and ".." not in m.group(1).split("/") else None

    def structural(self) -> bool:
        return bool(GOLDEN_NONE.match(self.value("Golden")))

    def parameter_names(self) -> list[str]:
        """The names listed: the first word of each comma- or semicolon-separated item, with
        parenthetical notes removed (``DATA_W (element width), COUNT_W``)."""
        value = re.sub(r"\([^)]*\)", " ", self.value("Parameters"))
        if re.fullmatch(r"\s*(none|-|n/a)\.?\s*", value, re.IGNORECASE):
            return []
        names = []
        for piece in re.split(r"[,;]", value):
            m = re.search(r"[A-Za-z_][A-Za-z0-9_]*", piece)
            if m:
                names.append(m.group(0))
        return names

    def mentions(self, word: str) -> bool:
        return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])",
                         self.value("Parameters")) is not None


def optional_tag_problems(hdr: Header) -> list[tuple[int, str]]:
    """G1 findings on the optional tags: (line, message) for a malformed ``Golden-timing:``
    or ``Testbench:``, and for a timing function without a golden function."""
    out = []
    if "Golden-timing" in hdr.tags:
        at = hdr.lines["Golden-timing"]
        if not hdr.golden_timing():
            out.append((at, f"`Golden-timing: {hdr.value('Golden-timing')}` is not "
                            "model/<file>.py::<function>"))
        elif not hdr.golden():
            out.append((at, "`Golden-timing:` without a `Golden: model/<file>.py::<function>`"
                            "; a structural piece has no timing model"))
    if "Testbench" in hdr.tags and not hdr.testbench():
        out.append((hdr.lines["Testbench"], f"`Testbench: {hdr.value('Testbench')}` is not "
                                            "a directory tb/<dir> inside the study"))
    return out


def strip_marker(raw: str) -> str:
    """One comment line without its leading ``*`` decoration."""
    return re.sub(r"^\s*\*?\s?", "", raw.rstrip())


def parse(comment_lines: list[tuple[int, str]]) -> Header:
    """``comment_lines``: (line, text without the comment marker), in order."""
    hdr = Header()
    current: str | None = None
    tag_indent = 0  # the column the current tag's line starts at
    for line, raw in comment_lines:
        text = strip_marker(raw).strip()
        indent = len(raw) - len(raw.lstrip(" \t*"))
        hdr.text.append((line, text))
        m = _TAG.match(text)
        if m:
            tag = m.group(1)
            if tag in hdr.tags:
                hdr.duplicates.append((tag, line))
                current = None
                continue
            hdr.tags[tag] = [m.group(2)]
            hdr.lines[tag] = line
            current = tag
            tag_indent = indent
        elif not text or (_OTHER_TAG.match(text)
                          and (current is None or indent <= tag_indent)):
            # a blank line, or an unknown tag at the tags' column, ends the current tag; a
            # `Key side:` indented under it is its text
            current = None
        elif current is not None:
            hdr.tags[current].append(text)
    return hdr


def split_entries(text: str) -> list[str]:
    """``text`` split at ``;`` outside parentheses (a note may hold a ``;``)."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == ";" and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    out.append("".join(cur).strip())
    return [e for e in out if e]


# -- Interfaces: group grammar (hardware-style.md, I1-I5) ------------------------------------

# The kinds a group may declare, with what each means (docs/contracts/hardware-style.md).
KINDS: dict[str, str] = {
    "stream": "valid/ready handshake: a transfer when both are high (S6); `[stream x N]`: "
              "a bundle of N such streams, bit k of valid and ready and slice k of each "
              "payload port being stream k",
    "valid-only": "a qualifier (`_valid` or `_en`) and its payload, no back-pressure",
    "req/resp": "a request and its later response or completion (start ... done)",
    "pulse": "one-cycle event flags",
    "static": "configuration held constant while a job or stream runs",
    "memory": "address and data of a storage port (read or write), no handshake",
    "level": "a value meaningful every cycle, no handshake (operands, results, status)",
}
# Ports a module need not name: the clock and the reset (S5), and the vendor kernel's.
EXEMPT_PORTS = ("clk", "rst_n", "ap_clk", "ap_rst_n")
_ENTRY = re.compile(r"^(?P<label>[A-Za-z0-9_][A-Za-z0-9_ ./-]*?)\s*\[(?P<kind>[^\]]*)\]\s*:"
                    r"\s*(?P<rest>.*)$", re.S)
_LOOKS_GRAMMAR = re.compile(r"^[^\[\]():;]*\[(?:[A-Za-z/ -]*|stream\s*x\s*\w+)\]\s*:")
# a bundle of streams (2026-11-27): ``[stream x N]``, N a number or a parameter name
_BUNDLE = re.compile(r"^stream\s*x\s*(?P<count>[A-Za-z_][A-Za-z0-9_]*|[0-9]+)$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\*?$")


@dataclass
class IfaceGroup:
    label: str
    kind: str
    names: list[str]  # as written: port names and globs (``cfg_*``)
    note: str = ""  # the parenthetical notes, joined
    text: str = ""
    ports: list[str] | None = None  # the names with globs expanded (when ports are known)
    count: str = ""  # a bundle (``[stream x N]``): N as written, a number or a parameter

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class IfaceTag:
    style: str  # "grammar" (group grammar), "none" (`Interfaces: none`), "free" (free prose)
    groups: list[IfaceGroup] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # syntax findings (grammar style only)


def _outer_and_notes(text: str) -> tuple[str, list[str]]:
    """``text`` with parenthesised parts removed, and those parts (outermost level)."""
    outer, notes, depth, cur = [], [], 0, []
    for ch in text:
        if ch == "(":
            if depth == 0:
                cur = []
            else:
                cur.append(ch)
            depth += 1
            continue
        if ch == ")" and depth:
            depth -= 1
            if depth == 0:
                notes.append("".join(cur).strip())
                outer.append(" ")
            else:
                cur.append(ch)
            continue
        (cur if depth else outer).append(ch)
    return "".join(outer), [n for n in notes if n]


def parse_interfaces(value: str) -> IfaceTag:
    """The ``Interfaces:`` tag value in the group grammar, or ``style="free"`` for a tag
    written as free prose (I5). Syntax problems of a grammar tag are in ``problems``."""
    value = value.strip()
    if re.fullmatch(r"none\.?", value, re.IGNORECASE):
        return IfaceTag("none")
    entries = split_entries(value)
    if not any(_LOOKS_GRAMMAR.match(e) for e in entries):
        return IfaceTag("free")
    tag = IfaceTag("grammar")
    for entry in entries:
        m = _ENTRY.match(entry)
        if not m:
            tag.problems.append(f"`Interfaces:` entry `{entry}` is not "
                                "`<label> [<kind>]: <port>, ... (<note>)`")
            continue
        label, kind = m.group("label").strip(), m.group("kind").strip()
        count = ""
        b = _BUNDLE.match(kind)
        if b:
            kind, count = "stream", b.group("count")
            if count.isdigit() and int(count) < 1:
                tag.problems.append(f"`Interfaces:` group `{label}`: a bundle of {count} "
                                    "streams; `[stream x N]` needs N of at least 1")
        if kind not in KINDS:
            tag.problems.append(f"`Interfaces:` group `{label}` has kind `[{kind}]`; the kinds "
                                "are " + ", ".join(KINDS))
        outer, notes = _outer_and_notes(m.group("rest"))
        names: list[str] = []
        for piece in re.split(r",|->", outer.strip().rstrip(".")):
            piece = piece.strip()
            if not piece:
                continue
            if not _NAME.match(piece):
                tag.problems.append(f"`Interfaces:` group `{label}`: `{piece}` is not a port "
                                    "name or glob (put prose in a parenthetical note)")
                continue
            names.append(piece)
        if not names:
            tag.problems.append(f"`Interfaces:` group `{label}` names no port")
        tag.groups.append(IfaceGroup(label, kind, names, "; ".join(notes), entry,
                                     count=count))
    labels = [g.label for g in tag.groups]
    for dup in sorted({x for x in labels if labels.count(x) > 1}):
        tag.problems.append(f"`Interfaces:` label `{dup}` is used by two groups")
    return tag


@dataclass
class PortInfo:
    """What the interface checks need to know of one port."""

    name: str
    direction: str = ""  # "input", "output", "inout" or "" (unknown)


def expand(tag: IfaceTag, ports: list[str]) -> list[str]:
    """Fill ``ports`` of every group of ``tag`` (globs expanded over ``ports``, in port
    order; names that are no port are dropped). Returns the problems found: unknown
    names, globs matching nothing."""
    problems = []
    portset = set(ports)
    for g in tag.groups:
        got: list[str] = []
        for name in g.names:
            if name.endswith("*"):
                hits = [p for p in ports if fnmatch.fnmatchcase(p, name)]
                if not hits:
                    problems.append(f"`Interfaces:` group `{g.label}`: `{name}` matches no port")
                got += [h for h in hits if h not in got]
            elif name in portset:
                if name not in got:
                    got.append(name)
            else:
                problems.append(f"`Interfaces:` group `{g.label}` names `{name}`, which is not "
                                "a port of the module")
        g.ports = got
    return problems


def _handshake(name: str) -> str | None:
    """``"valid"`` / ``"ready"`` for a handshake name (``in_valid``, AXI ``m_arready``)."""
    for suffix in ("valid", "ready"):
        if name.endswith(suffix) and len(name) > len(suffix):
            return suffix
    return None


def _kind_problems(g: IfaceGroup, info: Mapping[str, PortInfo]) -> list[str]:
    members = g.ports or []
    where = f"`Interfaces:` group `{g.label} [{g.kind}]`"
    valids = [p for p in members if _handshake(p) == "valid"]
    readys = [p for p in members if _handshake(p) == "ready"]
    out = []
    if g.kind != "stream" and readys:
        out.append(f"{where} holds {', '.join(readys)}: a ready belongs to a `[stream]` group")
    if g.kind not in ("stream", "valid-only") and valids:
        out.append(f"{where} holds {', '.join(valids)}: a valid belongs to a `[stream]` or "
                   "`[valid-only]` group")
    if g.kind == "stream":
        stems = {p[: -len("valid")] for p in valids} & {p[: -len("ready")] for p in readys}
        if len(valids) != 1 or len(readys) != 1 or len(stems) != 1:
            out.append(f"{where} needs exactly one `<s>_valid` and one `<s>_ready` of the same "
                       f"stream (found valid: {valids or 'none'}, ready: {readys or 'none'})")
        else:
            stem = stems.pop()
            strays = [p for p in members if not p.startswith(stem)]
            if strays:
                out.append(f"{where}: payload {', '.join(strays)} does not start with the "
                           f"stream's name `{stem}` (S6: `<name>_<field>`)")
    elif g.kind == "valid-only":
        quals = [p for p in members if _handshake(p) == "valid" or p.endswith("_en")]
        if len(quals) != 1:
            out.append(f"{where} needs exactly one qualifier `_valid` or `_en` (found "
                       f"{quals or 'none'})")
    elif g.kind == "req/resp":
        dirs = {info[p].direction for p in members if p in info}
        if dirs and "" not in dirs and "inout" not in dirs and len(dirs) < 2:
            out.append(f"{where}: every port is an {dirs.pop()}; a request and its response "
                       "travel in opposite directions")
    return out


def interface_problems(tag: IfaceTag, ports: list[PortInfo] | None) -> list[str]:
    """Every finding on a grammar or ``none`` tag: syntax, then (with ``ports``) names that
    are no port, globs matching nothing, ports in two groups, ports in none (clk/rst
    exempt), and kinds that disagree with their ports. Free-form tags: none."""
    if tag.style == "free":
        return []
    out = list(tag.problems)
    if ports is None:
        return out
    names = [p.name for p in ports]
    info = {p.name: p for p in ports}
    out += expand(tag, names)
    owner: dict[str, str] = {}
    for g in tag.groups:
        for p in g.ports or []:
            if p in owner and owner[p] != g.label:
                out.append(f"`Interfaces:` port `{p}` is in two groups (`{owner[p]}`, "
                           f"`{g.label}`)")
            owner.setdefault(p, g.label)
    unlisted = [p for p in names if p not in owner and p not in EXEMPT_PORTS]
    if unlisted:
        out.append("`Interfaces:` does not name port(s) " + ", ".join(unlisted)
                   + " (every port is in exactly one group; clk and rst_n are exempt)")
    for g in tag.groups:
        if g.kind in KINDS:
            out += _kind_problems(g, info)
    return out


# -- Latency: leading expression (hardware-style.md, L1-L2) -----------------------------------

_LAT_EXPR = re.compile(r"^(?P<expr>[A-Za-z0-9_+\-*/() \t]*?[A-Za-z0-9_)])\s*cycles?\b")
_LAT_COMB = re.compile(r"^(0\s*)?\(?combinational\)?(?=\s*($|[;,.:(]))", re.IGNORECASE)
_ALLOWED_FUNCS = {"clog2"}


@dataclass
class LatencyExpr:
    expr: str  # the expression as written, ``"2*N_IN + 4"``; ``"0"`` for combinational
    names: list[str]  # the names it uses, in order of first use
    rest: str = ""  # the free text after it


def _expr_names(node: ast.AST) -> list[str] | None:
    """The names of a parsed expression, or None when it uses anything beyond integers,
    names, + - * / // ( ) and clog2()."""
    found: list[tuple[int, str]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Expression | ast.Load | ast.operator | ast.unaryop):
            continue
        if isinstance(sub, ast.BinOp):
            if not isinstance(sub.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv):
                return None
        elif isinstance(sub, ast.UnaryOp):
            if not isinstance(sub.op, ast.USub | ast.UAdd):
                return None
        elif isinstance(sub, ast.Call):
            if not (isinstance(sub.func, ast.Name) and sub.func.id in _ALLOWED_FUNCS
                    and len(sub.args) == 1 and not sub.keywords):
                return None
        elif isinstance(sub, ast.Name):
            if sub.id not in _ALLOWED_FUNCS:
                found.append((sub.col_offset, sub.id))
        elif isinstance(sub, ast.Constant):
            if not isinstance(sub.value, int) or isinstance(sub.value, bool):
                return None
        else:
            return None
    return list(dict.fromkeys(name for _, name in sorted(found)))


def parse_latency(value: str) -> LatencyExpr | None:
    """The leading expression of a ``Latency:`` value, or None for free text.

    Recognised: ``<expr> cycle[s] ...`` where ``<expr>`` uses integers, names,
    ``+ - * /`` (``/`` rounds down), parentheses and ``clog2(x)``; ``0 (combinational)``
    and a bare leading ``combinational`` (0 cycles)."""
    value = value.strip()
    m = _LAT_COMB.match(value)
    if m:
        return LatencyExpr("0", [], value[m.end():].strip(" ;,.:"))
    m = _LAT_EXPR.match(value)
    if not m:
        return None
    expr = m.group("expr").strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    names = _expr_names(tree)
    if names is None:
        return None
    return LatencyExpr(expr, names, value[m.end():].strip(" ;,.:"))


class LatencyError(ValueError):
    """A latency expression could not be evaluated (a name without a value)."""


def eval_latency(lat: LatencyExpr, params: Mapping[str, int]) -> int:
    """The value of ``lat`` with ``params`` for its names (``/`` rounds down)."""
    missing = [n for n in lat.names if n not in params]
    if missing:
        raise LatencyError(f"latency `{lat.expr}` needs a value for {', '.join(missing)}")

    def ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return int(node.value)
        if isinstance(node, ast.Name):
            return int(params[node.id])
        if isinstance(node, ast.UnaryOp):
            return -ev(node.operand) if isinstance(node.op, ast.USub) else ev(node.operand)
        if isinstance(node, ast.Call):  # clog2, the only function
            x = ev(node.args[0])
            return 0 if x <= 1 else math.ceil(math.log2(x))
        assert isinstance(node, ast.BinOp)
        a, b = ev(node.left), ev(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if b == 0:
            raise LatencyError(f"latency `{lat.expr}` divides by zero")
        return a // b

    return ev(ast.parse(lat.expr, mode="eval"))


# -- per-file entry points (``lint.headers.interfaces(path)``, ``lint.headers.latency``) -----


def _file_header(path: str | Path, name: str | None = None) -> tuple[Header, list[PortInfo] | None]:
    """The header of the module in an ``.sv`` file, or of the stage ``name`` (default: the
    first stage with a header) in a C++ file, with its ports (None when not parsed)."""
    from . import cxx, sv  # late: sv and cxx import this module

    path = Path(path)
    if path.suffix == ".sv":
        f = sv.load(path, path.name)
        ports = sv.port_infos(f.modules[0]) if f.modules else None
        return f.header, ports
    cf = cxx.load(path, path.name)
    fns = [fn for fn in cf.functions if fn.has_header and fn.header.tags]
    if name is not None:
        fns = [fn for fn in fns if fn.name == name]
    if not fns:
        raise LookupError(f"{path}: no {'stage ' + name if name else 'stage'} with a header")
    return fns[0].header, cxx.port_infos(cf, fns[0])


def interfaces(path: str | Path, stage: str | None = None) -> list[dict] | None:
    """The parsed ``Interfaces:`` groups of the module in ``path`` (an ``.sv`` file) or of
    one stage of a C++ header: ``[{label, kind, names, note, text, ports}]`` with ``ports``
    the names with globs expanded over the module's ports. ``[]`` for ``Interfaces:
    none``; None for a free-form tag, which carries no groups."""
    hdr, ports = _file_header(path, stage)
    tag = parse_interfaces(hdr.value("Interfaces"))
    if tag.style == "free":
        return None
    if ports is not None:
        expand(tag, [p.name for p in ports])
    return [g.as_dict() for g in tag.groups]


def latency(path: str | Path, params: Mapping[str, int] | None = None,
            stage: str | None = None) -> int | None:
    """The ``Latency:`` expression of the module in ``path`` evaluated at ``params``
    (``{name: value}`` for every name it uses), or None when the tag is free text.
    Raises :class:`LatencyError` for a name without a value."""
    hdr, _ = _file_header(path, stage)
    lat = parse_latency(hdr.value("Latency"))
    return None if lat is None else eval_latency(lat, params or {})


def as_record(hdr: Header, name: str, kind: str, file: str, line: int,
              ports: list[str] | None = None) -> dict:
    """The JSON-friendly structure ``lint.headers()`` returns for one module or stage.

    ``interfaces`` keeps the tag's entries as text (split at ``;`` outside parentheses);
    ``interface_groups`` is the parsed group grammar (None for a free-form tag), with each
    group's ``ports`` expanded when ``ports`` is given; ``latency_expr`` is the leading
    latency expression (None for free text) and ``latency_names`` the names it uses."""
    tag = parse_interfaces(hdr.value("Interfaces"))
    if ports is not None and tag.style != "free":
        expand(tag, ports)
    lat = parse_latency(hdr.value("Latency"))
    return {
        "kind": kind,  # "module" (SystemVerilog) or "stage" (HLS)
        "name": name,
        "file": file,
        "line": line,
        "function": hdr.value("Function"),
        "golden": hdr.value("Golden"),
        "golden_ref": hdr.golden(),
        "golden_timing_ref": hdr.golden_timing(),  # optional `Golden-timing:` tag
        "testbench": hdr.testbench(),  # optional `Testbench: tb/<dir>` (shared testbench)
        "structural": hdr.structural(),
        "latency": hdr.value("Latency"),
        "latency_expr": lat.expr if lat else None,  # L1: machine-readable leading expression
        "latency_names": lat.names if lat else [],
        "interfaces": split_entries(hdr.value("Interfaces")),
        # I1-I4 group grammar; None when the tag is free-form prose (I5, deprecated)
        "interface_groups": None if tag.style == "free" else [g.as_dict() for g in tag.groups],
        "parameters": hdr.parameter_names(),
    }
