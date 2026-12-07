"""Prose attached to structure: ``walkthrough.md`` rendered as HTML with every backticked
reference resolved against the elaborated design and the study's files.

What counts as a reference (and must resolve, or is shown as a warning and listed by
``asp doc --check``):

- an identifier, optionally dotted (``u_select.sel_en``), with a bit select (``acc[3]``) or
  call parentheses (``job_cycles()``): a module, an instance, a port, signal, register,
  parameter or enum state of a module, a ``model/config.py`` parameter, or a function
  or class of the golden model. A register's base name (``above`` for ``above_q``)
  resolves to the register;
- a list of such identifiers separated by ``/`` or ``,`` (``sel_en / sel_idx / sel_x``);
- a path (``model/topk_matvec.py``, ``hw/rtl/abs_mag.sv:20``, ``model/m.py::fn``): the
  file must exist, the line must be inside it, the function must be defined there.

Not references: expressions (operators or spaces between words, quotes), literals,
keywords of SystemVerilog or Python, and single letters. Identifiers inside an expression
are linked when they resolve; one that does not is left as code without a warning, since
it is often algebra (``above + count >= K``).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from .highlight import PY_KEYWORDS, SV_KEYWORDS, SV_TYPES

IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
REF = re.compile(rf"^{IDENT}(\.{IDENT})*(\[[^\]]*\])*(\(\))?$")
PATH = re.compile(r"^(?P<path>[A-Za-z0-9_.\-/]+\.(?:sv|svh|py|md|toml|json|tcl|cpp|h|hpp|txt)"
                  r")(?::(?P<line>\d+)(?:-\d+)?)?(?:::(?P<fn>[A-Za-z_][\w.]*))?$")
LIST_SEP = re.compile(r"\s*[/,]\s*")
NOT_REFS = SV_KEYWORDS | SV_TYPES | PY_KEYWORDS | {"self", "np", "numpy", "int", "float"}


@dataclass
class Target:
    href: str
    title: str


@dataclass
class Unresolved:
    where: str  # module name or "overview"
    text: str
    reason: str


@dataclass
class Resolver:
    """Everything a backticked name may refer to."""

    modules: dict[str, str] = field(default_factory=dict)  # module -> href
    # module -> name -> (href, title): ports, signals, registers, parameters, enum states
    names: dict[str, dict[str, Target]] = field(default_factory=dict)
    instances: dict[str, dict[str, str]] = field(default_factory=dict)  # module -> inst -> mod
    params: dict[str, Target] = field(default_factory=dict)  # config.py names
    python: dict[str, Target] = field(default_factory=dict)  # golden-model definitions
    files: dict[str, Path] = field(default_factory=dict)  # relative path -> file
    file_href: dict[str, str] = field(default_factory=dict)  # relative path -> page anchor

    def ident(self, text: str, ctx: str | None) -> Target | None:
        name = re.sub(r"(\[[^\]]*\])+$", "", text).removesuffix("()")
        parts = name.split(".")
        if len(parts) == 2:
            owners = ([ctx] if ctx else []) + sorted(self.instances)
            for owner in owners:
                child = self.instances.get(owner, {}).get(parts[0])
                hit = self.names.get(child, {}).get(parts[1]) if child else None
                if hit:
                    return Target(hit.href, f"{owner}.{parts[0]} ({child}): {hit.title}")
        if len(parts) == 2 and parts[0] in self.names:  # module.name: `spa_smax_ybuf.u_refs`
            hit = self.names[parts[0]].get(parts[1])
            mod = self.instances.get(parts[0], {}).get(parts[1])
            if hit:
                return Target(hit.href, f"{parts[0]}: {hit.title}")
            if mod:
                return Target(self.modules.get(mod, ""), f"{parts[0]}.{parts[1]} ({mod})")
        if len(parts) > 1:
            return self.python.get(name) or self.python.get(parts[-1])
        if ctx and name in self.names.get(ctx, {}):
            return self.names[ctx][name]
        if ctx and name in self.instances.get(ctx, {}):
            mod = self.instances[ctx][name]
            return Target(self.modules.get(mod, ""), f"instance of {mod}")
        if name in self.modules:
            return Target(self.modules[name], f"module {name}")
        if name in self.params:
            return self.params[name]
        if name in self.python:
            return self.python[name]
        for suffix in ("_q", "_d"):
            if ctx and name + suffix in self.names.get(ctx, {}):
                hit = self.names[ctx][name + suffix]
                return Target(hit.href, f"{hit.title} (named without {suffix})")
        owners = sorted(m for m, ns in self.names.items() if name in ns)
        if owners:
            hit = self.names[owners[0]][name]
            more = f" (also in {', '.join(owners[1:])})" if len(owners) > 1 else ""
            return Target(hit.href, f"{owners[0]}: {hit.title}{more}")
        for suffix in ("_q", "_d"):
            owners = sorted(m for m, ns in self.names.items() if name + suffix in ns)
            if owners:
                hit = self.names[owners[0]][name + suffix]
                return Target(hit.href, f"{owners[0]}: {hit.title} (named without {suffix})")
        owners = sorted(m for m, inst in self.instances.items() if name in inst)
        if owners:  # an instance of another module than the section's (or the overview)
            mod = self.instances[owners[0]][name]
            more = f" (also in {', '.join(owners[1:])})" if len(owners) > 1 else ""
            return Target(self.modules.get(mod, ""), f"{owners[0]}: instance of {mod}{more}")
        return None

    def path(self, m: re.Match[str]) -> tuple[Target | None, str]:
        rel = m.group("path")
        f = self.files.get(rel) or next((p for r, p in self.files.items()
                                         if r.endswith("/" + rel)), None)
        if f is None:
            return None, f"no file {rel} in the study"
        key = next((r for r, p in self.files.items() if p == f), rel)
        text = f.read_text(errors="replace")
        href = self.file_href.get(key, "")
        line = m.group("line")
        if line:
            n = int(line)
            if n < 1 or n > text.count("\n") + 1:
                return None, f"{key} has {text.count(chr(10)) + 1} lines, not {n}"
            if href:
                href = f"{href}-L{n}"
        fn = m.group("fn")
        if fn and key.endswith(".py"):
            names = py_defs(text)
            if fn.split(".")[-1] not in names:
                return None, f"{key} defines no {fn}"
            hit = self.python.get(fn.split(".")[-1])
            if hit and not href:
                href = hit.href
        return Target(href, key), ""


def py_defs(text: str) -> dict[str, int]:
    """Top-level functions, classes and assigned names of a Python file, with lines."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    out: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node.lineno
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        out.setdefault(sub.name, sub.lineno)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.lineno
    return out


def py_uses(text: str, local: set[str] | frozenset[str] = frozenset()
            ) -> dict[str, tuple[int, str]]:
    """Names a Python file takes from elsewhere, with the first line and how: what it
    imports by name (``from m import f``), and the attributes it reads of a name it
    imported that way or of a ``local`` module it imported (``sf.attend_frame`` with
    ``from spa_ref import frame`` and ``sf = frame``). Attributes of ``import numpy as np``
    and other plain imports of libraries are not taken."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    bound: set[str] = set()
    out: dict[str, tuple[int, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            bound |= {a.asname or a.name for a in node.names if a.name in local}
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                bound.add(a.asname or a.name)
                out.setdefault(a.asname or a.name, (node.lineno,
                                                    f"imported from {node.module}"))
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) \
                and node.value.id in bound:
            bound |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in bound and not node.attr.startswith("_"):
            out.setdefault(node.attr, (node.lineno, f"{node.value.id}.{node.attr}"))
    return out


# ── rendering ───────────────────────────────────────────────────────────────────────────


def _link(text: str, t: Target, cls: str = "ref") -> str:
    inner = escape(text)
    if t.href:
        inner = f'<a href="{escape(t.href)}">{inner}</a>'
    return f'<code class="{cls}" title="{escape(t.title)}">{inner}</code>'


def code_span(text: str, res: Resolver, ctx: str | None, where: str,
              problems: list[Unresolved], *, report_unresolved: bool = True) -> str:
    raw = text.strip()
    if not raw:
        return "<code></code>"
    pm = PATH.match(raw)
    if pm and ("/" in raw or "." in raw.split(":")[0]):
        t, why = res.path(pm)
        if t:
            return _link(raw, t)
        if not report_unresolved:
            return f"<code>{escape(raw)}</code>"
        problems.append(Unresolved(where, raw, why))
        return f'<code class="unresolved" title="{escape(why)}">{escape(raw)}</code>'
    if REF.match(raw):
        bare = re.sub(r"(\[[^\]]*\])+$", "", raw).removesuffix("()")
        if bare in NOT_REFS or len(bare) == 1:
            return f"<code>{escape(raw)}</code>"
        t = res.ident(raw, ctx)
        if t:
            return _link(raw, t)
        if not report_unresolved:
            return f"<code>{escape(raw)}</code>"
        why = "not a module, signal, parameter or golden-model name of this design"
        problems.append(Unresolved(where, raw, why))
        return f'<code class="unresolved" title="{escape(why)}">{escape(raw)}</code>'
    parts = LIST_SEP.split(raw)
    if len(parts) > 1 and all(REF.match(p) for p in parts):
        out = []
        for sep, p in zip(LIST_SEP.findall(raw) + [""], parts, strict=False):
            out.append(code_span(p, res, ctx, where, problems,
                                 report_unresolved=report_unresolved) + escape(sep))
        return "".join(out)
    # An expression: link what resolves, leave the rest.
    pieces = []
    pos = 0
    for m in re.finditer(IDENT, raw):
        pieces.append(escape(raw[pos:m.start()]))
        word = m.group(0)
        t = None if word in NOT_REFS or len(word) == 1 else res.ident(word, ctx)
        if t and t.href:
            pieces.append(f'<a href="{escape(t.href)}" title="{escape(t.title)}">'
                          f"{escape(word)}</a>")
        else:
            pieces.append(escape(word))
        pos = m.end()
    pieces.append(escape(raw[pos:]))
    return f'<code class="expr">{"".join(pieces)}</code>'


def inline(text: str, res: Resolver, ctx: str | None, where: str,
           problems: list[Unresolved], *, report_unresolved: bool = True) -> str:
    out = []
    pos = 0
    for m in re.finditer(r"(`+)(.+?)\1", text):
        out.append(_emphasis(escape(text[pos:m.start()])))
        out.append(code_span(m.group(2), res, ctx, where, problems,
                             report_unresolved=report_unresolved))
        pos = m.end()
    out.append(_emphasis(escape(text[pos:])))
    return "".join(out)


def _emphasis(html: str) -> str:
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    html = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", html)
    html = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', html)
    return html


def markdown(text: str, res: Resolver, ctx: str | None, where: str,
             problems: list[Unresolved], *, fence_note: str = "") -> str:
    """A small Markdown subset: paragraphs, lists, fenced code, ``###`` headings."""
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    para: list[str] = []

    def flush() -> None:
        if para:
            out.append("<p>" + inline(" ".join(s.strip() for s in para), res, ctx, where,
                                      problems) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            flush()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            pre = f"<pre>{escape(chr(10).join(body))}</pre>"
            if fence_note:
                pre = (f'<details><summary>{escape(fence_note)}</summary>{pre}</details>')
            out.append(pre)
            i += 1
            continue
        m = re.match(r"^(#{3,6})\s+(.*)$", line)
        if m:
            flush()
            out.append(f"<h4>{inline(m.group(2), res, ctx, where, problems)}</h4>")
            i += 1
            continue
        if re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", line):
            flush()
            ordered = bool(re.match(r"^\s*\d", line))
            items: list[str] = []
            while i < len(lines) and lines[i].strip():
                lm = re.match(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$", lines[i])
                if lm:
                    items.append(lm.group(1))
                elif items:
                    items[-1] += " " + lines[i].strip()
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(
                f"<li>{inline(it, res, ctx, where, problems)}</li>" for it in items)
                + f"</{tag}>")
            continue
        if not line.strip():
            flush()
        else:
            para.append(line)
        i += 1
    flush()
    return "\n".join(out)


def sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """``(preamble, [(heading, body), ...])`` of the ``##`` sections."""
    pre: list[str] = []
    secs: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*?)\s*$", line)
        if m and not line.startswith("###"):
            secs.append((m.group(1).strip().strip("`"), []))
        elif line.startswith("# ") and not secs and not pre:
            continue  # the title
        elif secs:
            secs[-1][1].append(line)
        else:
            pre.append(line)
    return "\n".join(pre).strip(), [(h, "\n".join(b).strip()) for h, b in secs]
