"""The library catalogue: one data sheet per module, ``catalogue/<module>.json``.

A data sheet holds what an agent needs to pick and instantiate a module without reading
its source first: ``function``, ``category``, ``keywords``, ``source`` (our file, or the
vendored upstream file with repository, tag and licence), ``parameters`` and ``ports``
(extracted from the source by :func:`refresh`, never typed by hand), ``handshake``,
``latency``, ``throughput``, ``reset``, ``notes`` (what we found running it in our flows),
``tested`` (the parameter points our benches pass) and ``measured`` (cost per point and
tool, written by :mod:`.measure`).

``asp lib list | find <words> | show <module> | snippet <module> [--set P=V] | verify``
reads it (:mod:`.cli`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agentsparse.harness import lib

CATALOGUE = Path(__file__).parent / "catalogue"
_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)


# Where a cell comes from (``origin`` in every data sheet; tests/test_lib_catalogue.py
# checks it against the pin for every vendored cell and against rtl/ for ours).
ORIGIN_BY = ("ours", "vendored")


def origin(sheet: dict[str, Any]) -> str:
    """One line saying where the cell comes from: ``ours (Apache-2.0)``, with what it is
    based on when it builds on someone else's work, or ``vendored, unmodified, from
    <repository> at <tag> (<commit>) under <licence>``."""
    o = sheet.get("origin")
    if not o:
        return "ORIGIN MISSING"
    if o["by"] == "ours":
        line = f"ours ({o['license']})"
        return line + (f"; {o['based_on']}" if o.get("based_on") else "")
    pin = (f"tag {o['tag']} (commit {o['commit'][:7]})" if o.get("tag")
           else f"commit {o['commit'][:7]} (no tag upstream)")
    return (f"vendored, {'modified' if o.get('modified') else 'unmodified'}, from "
            f"{o['repo']} at {pin} under {o['license']}; {o['credit']}")


def origin_short(sheet: dict[str, Any]) -> str:
    """``ours`` or ``<owner>/<repo>@<tag or commit> <licence>`` for one-line listings."""
    o = sheet.get("origin") or {}
    if o.get("by") == "ours":
        return "ours"
    if o.get("by") != "vendored":
        return "ORIGIN MISSING"
    repo = "/".join(o["repo"].rstrip("/").split("/")[-2:])
    return f"{repo}@{o.get('tag') or o['commit'][:7]} {o['license']}"


def origin_table() -> str:
    """The table of origins ``docs/library.md`` carries (one row per cell), in Markdown."""
    rows = ["| Cell | Origin | Licence | Pin | Credit or basis |", "|---|---|---|---|---|"]
    for s in all_sheets():
        o = s["origin"]
        if o["by"] == "ours":
            rows.append(f"| `{s['name']}` | ours | {o['license']} | this repository | "
                        f"{o.get('based_on') or '-'} |")
        else:
            pin = (f"`{o['tag']}` ({o['commit'][:7]})" if o.get("tag")
                   else f"commit {o['commit'][:7]} (no tag)")
            rows.append(f"| `{s['name']}` | vendored, unmodified: {o['repo']} | "
                        f"{o['license']} | {pin} | {o['credit']} |")
    return "\n".join(rows)


def names() -> list[str]:
    return sorted(p.stem for p in CATALOGUE.glob("*.json"))


def load(name: str) -> dict[str, Any]:
    path = CATALOGUE / f"{name}.json"
    if not path.is_file():
        raise KeyError(f"{name}: no data sheet (asp lib list shows the catalogue)")
    return json.loads(path.read_text())


def all_sheets() -> list[dict[str, Any]]:
    return [load(n) for n in names()]


def source_file(name: str) -> Path:
    """The file declaring module ``name``: ours (``rtl/``) or vendored."""
    if name in lib.SOURCES:
        return lib.SOURCES[name]
    hit = lib.vendored().get(name)
    if hit is None:
        raise KeyError(f"{name}: not a library module")
    return hit[1]


def _split_top(text: str) -> list[str]:
    """Split on commas at bracket depth 0."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return [" ".join(s.split()) for s in out if s.strip()]


def _balanced(text: str, start: int) -> tuple[str, int]:
    """The contents of the parenthesis opening at ``text[start]`` and the index after it."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced parentheses")


def extract(name: str, path: Path | None = None) -> dict[str, list[dict[str, str]]]:
    """Parameters and ports of module ``name`` from its ANSI header, in ``path`` (default:
    the library file declaring ``name``; a test fixture such as ``tbw_<cell>.sv`` is read
    by giving its path)."""
    path = path or source_file(name)
    text = path.read_text(errors="replace")
    text = _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", text))
    text = re.sub(r"`(ifn?def|else|endif)\b[^\n]*", "", text)
    m = re.search(rf"\bmodule\s+{re.escape(name)}\b", text)
    if not m:
        raise ValueError(f"module {name} not found in {path}")
    i = m.end()
    params: list[dict[str, str]] = []
    rest = text[i:].lstrip()
    j = i + (len(text[i:]) - len(rest))
    if rest.startswith("#"):
        k = text.index("(", j)
        body, j = _balanced(text, k)
        local = False  # an item without its own keyword continues the previous one
        for item in _split_top(body):
            kw = re.match(r"^(parameter|localparam)\s+", item)
            if kw:
                local = kw.group(1) == "localparam"
                item = item[kw.end():]
            lhs, _, default = item.partition("=")
            words = lhs.split()
            params.append({"name": words[-1], "type": " ".join(words[:-1]) or "untyped",
                           "default": default.strip(), **({"local": "yes"} if local else {})})
    k = text.index("(", j)
    body, _ = _balanced(text, k)
    ports: list[dict[str, str]] = []
    last_dir, last_type = "", ""
    for item in _split_top(body):
        mm = re.match(r"^(input|output|inout)?\s*(.*?)\s*(\w+)$", item)
        if not mm:
            continue
        direction, typ, pname = mm.groups()
        if direction:
            last_dir, last_type = direction, typ
        elif not typ:
            typ = last_type  # `input logic a, b` continues the previous declaration
        ports.append({"name": pname, "dir": direction or last_dir, "type": typ or "logic"})
    return {"parameters": params, "ports": ports}


def refresh(name: str) -> dict[str, Any]:
    """Rewrite the extracted ``parameters``/``ports`` of the data sheet from the source,
    keeping each parameter's hand-written ``note`` and ``legal``."""
    path = CATALOGUE / f"{name}.json"
    sheet = json.loads(path.read_text())
    got = extract(name)
    notes = {p["name"]: p for p in sheet.get("parameters", [])}
    for p in got["parameters"]:
        for key in ("note", "legal"):
            if key in notes.get(p["name"], {}):
                p[key] = notes[p["name"]][key]
    pnotes = {p["name"]: p.get("note") for p in sheet.get("ports", [])}
    for p in got["ports"]:
        if pnotes.get(p["name"]):
            p["note"] = pnotes[p["name"]]
    sheet.update(got)
    path.write_text(json.dumps(sheet, indent=2) + "\n")
    return sheet


def find(words: list[str]) -> list[tuple[int, dict[str, Any]]]:
    """Data sheets ranked by how many of ``words`` their name, function, category and
    keywords contain (case-insensitive); only sheets matching at least one word."""
    out = []
    for sheet in all_sheets():
        hay = " ".join([sheet["name"], sheet.get("function", ""), sheet.get("category", ""),
                        *sheet.get("keywords", [])]).lower()
        score = sum(1 for w in words if w.lower() in hay)
        if score:
            out.append((score, sheet))
    out.sort(key=lambda x: (-x[0], x[1]["name"]))
    return out


# rst_ni is an asynchronous reset pin: it must be driven by a register (lint S15), the
# rst_ni of the unit top's one asp_rst_bridge or the unit's own registered rst_ni input
# (harness/reset.py), never by the synchronous rst_n directly (docs/library.md)
_PORT_GUESS = {"clk_i": "clk", "rst_ni": "rst_ni", "clk": "clk", "rst_n": "rst_n",
               "rstn": "rst_n",  # fable5_llm cells: synchronous active low, as our rst_n
               "testmode_i": "1'b0", "clr_i": "1'b0", "flush_i": "1'b0"}
RST_NI_NOTE = ("// rst_ni: a register's output (lint S15), never rst_n itself. Once per unit "
               "top:\n//   asp_rst_bridge u_rst_bridge (.clk(clk), .rst_n(rst_n), "
               ".rst_ni(rst_ni));\n// or the unit's own rst_ni input, declared registered "
               "in its header (harness/reset.py)")


def check_params(name: str, overrides: dict[str, object]) -> None:
    """Refuse a parameter ``name`` does not have (a ``localparam`` cannot be set either):
    :class:`KeyError` naming the unknown ones and the module's parameters."""
    valid = [p["name"] for p in load(name).get("parameters", []) if not p.get("local")]
    unknown = [k for k in overrides if k not in valid]
    if unknown:
        raise KeyError(f"{name} has no parameter {', '.join(unknown)}; its parameters: "
                       + (", ".join(valid) or "none"))


def snippet(name: str, overrides: dict[str, str] | None = None) -> str:
    """A named-port instance of ``name`` to paste: every non-local parameter (its default,
    or the override; one whose default is computed from another is left out unless
    overridden), every port with its direction and type as a comment; clock tied to
    ``clk``, a synchronous reset to ``rst_n``, an asynchronous ``rst_ni`` to the registered
    ``rst_ni`` of an ``asp_rst_bridge`` (shown in a comment; lint S15), test and flush
    inputs to zero."""
    sheet = load(name)
    overrides = overrides or {}
    check_params(name, overrides)
    all_params = sheet.get("parameters", [])
    pnames = {p["name"] for p in all_params}

    def derived(p: dict[str, str]) -> bool:  # a default computed from another parameter
        return any(re.search(rf"\b{re.escape(n)}\b", p["default"]) for n in pnames - {p["name"]})

    params = [p for p in all_params if not p.get("local")
              and (p["name"] in overrides or not derived(p))]
    lines = [f"  {name}"]
    if params:
        lines[0] += " #("
        width = max(len(p["name"]) for p in params)
        for k, p in enumerate(params):
            value = overrides.get(p["name"], p["default"])
            sep = "," if k < len(params) - 1 else ""
            note = f"  // {p['note']}" if p.get("note") else ""
            lines.append(f"      .{p['name']:<{width}}({value}){sep}{note}")
        lines.append(f"  ) u_{name} (")
    else:
        lines[0] += f" u_{name} ("
    ports = sheet.get("ports", [])
    width = max((len(p["name"]) for p in ports), default=0)
    for k, p in enumerate(ports):
        sep = "," if k < len(ports) - 1 else ""
        conn = _PORT_GUESS.get(p["name"], "")
        lines.append(f"      .{p['name']:<{width}}({conn}){sep}  // {p['dir']} {p['type']}")
    lines.append("  );")
    head = [f"// {name}: {sheet.get('function', '')}"]
    if sheet.get("kind") == "vendored":
        src = sheet.get("source", {})
        pin = src.get("tag") or f"commit {str(src.get('commit', ''))[:7]}"
        head.append(f"// vendored, unmodified: {src.get('repo')} {pin} "
                    f"({src.get('license')}); needs no copy, the flows add it")
    if sheet.get("reset"):
        head.append(f"// reset: {sheet['reset']}")
    if name != "asp_rst_bridge" and any(p["name"] == "rst_ni" and p["dir"] == "input"
                                        for p in ports):
        head.append(RST_NI_NOTE)
    return "\n".join(head + lines)


def show(name: str) -> str:
    """The data sheet as text."""
    s = load(name)
    out = [f"{s['name']} ({s.get('kind')}, {s.get('category')}): {s.get('function')}",
           f"origin: {origin(s)}"]
    src = s.get("source", {})
    out.append("source: " + ", ".join(f"{k} {v}" for k, v in src.items()))
    for key in ("handshake", "latency", "throughput", "reset"):
        if s.get(key):
            out.append(f"{key}: {s[key]}")
    out.append("parameters:")
    for p in s.get("parameters", []):
        extra = "".join(f"; {k} {p[k]}" for k in ("legal", "note") if p.get(k))
        out.append(f"  {p['name']} ({p['type']}) = {p['default']}"
                   f"{' [local]' if p.get('local') else ''}{extra}")
    out.append("ports:")
    for p in s.get("ports", []):
        out.append(f"  {p['dir']:<6} {p['type']:<28} {p['name']}"
                   + (f"  ({p['note']})" if p.get("note") else ""))
    for n in s.get("notes", []):
        out.append(f"note: {n}")
    if s.get("tested"):
        out.append("tested (sim_rtl, random gaps and stalls): "
                   + "; ".join(json.dumps(t["point"]) for t in s["tested"]))
    if s.get("measured"):
        out.append("measured:")
        for m in s["measured"]:
            nums = {k: v for k, v in m.items() if k not in ("point", "tool", "tools", "ok",
                                                             "log_tail", "errors", "design",
                                                             "stale", "method_changed",
                                                             "wrapped")
                    and v is not None}
            out.append(f"  {m['tool']:<6} {json.dumps(m['point'])}"
                       f"{' between registers' if m.get('wrapped') else ''}: "
                       + ", ".join(f"{k} {v}" for k, v in nums.items())
                       + ("" if m.get("ok", True) else "  (FAILED)") + _stale_tag(name, m))
    mu = s.get("mutation")
    if mu:
        out.append(f"mutation {json.dumps(mu['point'])}: {mu.get('killed')} killed, "
                   f"{mu.get('survived')} survived, {mu.get('invalid')} invalid of "
                   f"{mu.get('sampled')}" + _stale_tag(name, mu, bench=True))
    return "\n".join(out)


def _stale_tag(name: str, entry: dict[str, Any], *, bench: bool = False) -> str:
    """How current an entry is, never silent: ``  (STALE: why)`` when its number is about
    other hardware (marked ``stale``, or its sources changed since); else
    ``  (measured by older tooling: what changed; re-measure: command)`` when the same
    sources were measured by older wrapper code (marked ``method_changed``, or its method
    digest differs); else nothing."""
    from agentsparse.harness.lib import measure

    why = entry.get("stale") or measure.design_reason(name, entry, bench=bench)
    if why:
        return f"  (STALE: {why})"
    older = entry.get("method_changed")
    if older or (not bench and measure.method_reason(name, entry)):
        if isinstance(older, dict):
            what = (f"{', '.join(older.get('changed') or [])} changed since commit "
                    f"{older.get('since')}")
            cmd = older.get("remeasure") or measure.remeasure_command(name, entry)
        else:
            what = older or measure.method_reason(name, entry)
            cmd = measure.remeasure_command(name, entry)
        return f"  (measured by older tooling: {what}; re-measure: {cmd})"
    return ""


def mark_stale(name: str, which: Any, reason: Any, *, kind: str = "stale") -> int:
    """Mark the ``measured`` entries of sheet ``name`` for which ``which(entry)`` holds,
    with ``reason``; returns how many. ``kind`` ``stale`` (the default): the number is
    about other hardware (the sources changed), ``reason`` says what changed and the
    command that measures it again. ``kind`` ``method_changed``: the same sources measured
    by older wrapper code, ``reason`` a dict (``since``, ``changed``, ``judged``,
    ``remeasure``). Only for an entry no tool here can re-measure (Vivado, ASAP7): it
    stays on the sheet, ``asp lib show`` says which kind it is, and the merge tier caps
    each count."""
    if kind not in ("stale", "method_changed"):
        raise ValueError(f"kind {kind!r}: stale or method_changed")
    path = CATALOGUE / f"{name}.json"
    sheet = json.loads(path.read_text())
    hits = [m for m in sheet.get("measured", []) if which(m)]
    for m in hits:
        m[kind] = reason
    path.write_text(json.dumps(sheet, indent=2) + "\n")
    return len(hits)
