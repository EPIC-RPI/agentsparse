"""``asp mutate``: plant one fault at a time in the RTL and check the testbenches notice.

A mutant is the study's RTL with a single-point change (an operator swapped, a constant
moved by one, a condition inverted or stuck, two operands swapped). Each mutant runs the
study's own cocotb testbenches through the flow's runner (the mutated module's testbench
first, then the others, children before the top) and is

- **killed** when a testbench fails or times out (the testbench can tell);
- **survived** when every testbench still passes: a finding about the testbenches, printed
  with file, line and the change;
- **equivalent** when it survived and yosys proves it equivalent to the original
  (``equiv_make`` / ``equiv_simple`` / ``equiv_induct``): no testbench could kill it;
- **invalid** when it does not build under the flow's Verilator ``-Wall`` gate (a width
  change, say); the regression would reject it before any testbench ran, so it says
  nothing about the testbenches and is not counted.

Sources are ``hw/rtl/*.sv`` (never ``gen/``); comments, strings, preprocessor lines and
the packed dimensions of declarations are never mutated. ``--max N`` samples N mutants
deterministically from ``--seed``. One ``sim_rtl`` record: ``mutants_total`` (killed +
survived + equivalent), ``mutants_killed`` and the counts of the other outcomes.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.flow import params, rtl
from agentsparse.flow.records import Recorder
from agentsparse.flow.records import recorder_kw as _as_kw
from agentsparse.flow.regress import _COMMENT, design_sources, module_closure, study_units
from agentsparse.hwtools import launch
from agentsparse.hwtools import proc as hw_proc
from agentsparse.hwtools.site import tool_path
from agentsparse.study import build_root

OPERATORS = ("rel", "eq", "logic", "bit", "arith", "const", "cond", "stuck", "swap", "unary")
REL = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}
EQ = {"==": "!=", "!=": "==", "===": "!==", "!==": "==="}
LOGIC = {"&&": "||", "||": "&&"}
BIT = {"&": "|", "|": "&", "^": "&"}
ARITH = {"+": "-", "-": "+"}
DECL_WORDS = {"logic", "wire", "reg", "bit", "signed", "unsigned", "input", "output", "inout",
              "integer", "int", "byte", "shortint", "longint", "genvar", "parameter",
              "localparam", "typedef", "enum", "struct", "packed", "var", "tri"}
OPS = sorted(["<<<=", ">>>=", "===", "!==", "<<<", ">>>", "<<=", ">>=", "==", "!=", "<=",
              ">=", "&&", "||", "<<", ">>", "**", "+:", "-:", "::", "++", "--", "+=", "-=",
              "->", "~&", "~|", "~^", "^~", ".*", "'{"], key=len, reverse=True)
_NUM = re.compile(r"(\d+)?\s*'[sS]?([bBoOdDhH])\s*([0-9a-fA-F_xXzZ?]+)|'[01xXzZ](?![\w])|\d[\d_]*")
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


@dataclass
class Tok:
    kind: str  # id, num, op, macro, sys
    text: str
    start: int
    end: int
    line: int
    depth: int = 0  # parenthesis depth
    in_decl_dim: bool = False  # inside the packed dimension of a declaration
    in_select: bool = False  # inside any [...] (a bit or part select)
    assign_ctx: bool = False  # a `<=` here would be a nonblocking assignment


@dataclass
class Mutant:
    id: str
    file: str  # path relative to the study root
    line: int
    op: str
    original: str
    replacement: str
    start: int
    end: int
    status: str = "pending"  # killed, survived, equivalent, invalid
    detail: str = ""
    seconds: float = 0.0
    timed_out: bool = False  # killed because a testbench did not finish in time
    benches: list[str] = field(default_factory=list)  # the testbenches it was given

    def describe(self) -> str:
        return f"{self.file}:{self.line} [{self.op}] `{self.original}` -> `{self.replacement}`"


def tokenize(text: str) -> list[Tok]:
    """Code tokens with offsets; comments, strings and preprocessor lines are skipped."""
    toks: list[Tok] = []
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            line += text.count("\n", i, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
        elif c == "`":
            m = _ID.match(text, i + 1)
            word = m.group(0) if m else ""
            if word in ("include", "define", "ifdef", "ifndef", "elsif", "else", "endif",
                        "timescale", "default_nettype", "undef", "resetall"):
                j = text.find("\n", i)
                i = n if j < 0 else j
            else:
                end = m.end() if m else i + 1
                toks.append(Tok("macro", text[i:end], i, end, line))
                i = end
        elif c == "$":
            m = _ID.match(text, i + 1)
            end = m.end() if m else i + 1
            toks.append(Tok("sys", text[i:end], i, end, line))
            i = end
        elif c.isdigit() or (c == "'" and i + 1 < n and text[i + 1] in "01xXzZsSbBoOdDhH"
                             and _NUM.match(text, i)):
            m = _NUM.match(text, i)
            assert m is not None
            toks.append(Tok("num", m.group(0), i, m.end(), line))
            i = m.end()
        elif _ID.match(text, i):
            m = _ID.match(text, i)
            assert m is not None
            toks.append(Tok("id", m.group(0), i, m.end(), line))
            i = m.end()
        else:
            op = next((o for o in OPS if text.startswith(o, i)), c)
            toks.append(Tok("op", op, i, i + len(op), line))
            i += len(op)
    _annotate(toks)
    return toks


def _annotate(toks: list[Tok]) -> None:
    """Parenthesis depth, declaration dimensions, and whether a `<=` would assign."""
    depth = 0
    seen_assign = False
    decl_stmt = False
    bracket: list[bool] = []  # per open '[': is it a declaration dimension
    prev: Tok | None = None
    for t in toks:
        if t.kind == "id" and t.text in DECL_WORDS:
            decl_stmt = True
        if t.text == "[":
            is_decl = bool(decl_stmt and depth == 0 and prev is not None
                           and (prev.text in DECL_WORDS or prev.text == "]"
                                or prev.kind == "macro"))
            if bracket and bracket[-1]:
                is_decl = True
            bracket.append(is_decl)
        t.depth = depth
        t.in_decl_dim = any(bracket)
        t.in_select = bool(bracket)
        t.assign_ctx = depth == 0 and not seen_assign
        if t.text == "]" and bracket:
            bracket.pop()
        if t.text == "(":
            depth += 1
        elif t.text == ")":
            depth = max(0, depth - 1)
        if t.text in ("=", "<=", "+=", "-=") and depth == 0:
            seen_assign = True
        if t.text in (";", "begin", "end", "else", "endcase", "always_ff", "always_comb",
                      "always", "assign") or (t.text == ")" and depth == 0) or (
                          t.text == ":" and depth == 0 and not bracket):
            seen_assign = False
        if t.text == ";":
            decl_stmt = False
        prev = t


def _binary(toks: list[Tok], k: int) -> bool:
    """Token k sits between two operands (so `&`, `-` are binary, not unary)."""
    if k == 0 or k + 1 >= len(toks):
        return False
    p = toks[k - 1]
    return p.kind in ("id", "num", "macro") or p.text in (")", "]", "}")


def _atom(toks: list[Tok], k: int) -> bool:
    t = toks[k]
    if t.kind not in ("id", "num"):
        return False
    nxt = toks[k + 1].text if k + 1 < len(toks) else ""
    prv = toks[k - 1].text if k > 0 else ""
    return nxt not in ("[", "(", "'", ".", "::") and prv not in (".", "'", "::")


def _num_mutations(text: str) -> list[str]:
    m = re.fullmatch(r"(\d+)?\s*'([sS]?)([bBoOdDhH])\s*([0-9a-fA-F_]+)", text)
    if m:
        width, sgn, base_c, digits = m.groups()
        base = {"b": 2, "o": 8, "d": 10, "h": 16}[base_c.lower()]
        value = int(digits.replace("_", ""), base)
        w = int(width) if width else None
        limit = (1 << w) if w else None
        out = []
        for v in (value + 1, value - 1):
            if v < 0 or (limit is not None and v >= limit):
                continue
            digs = format(v, {2: "b", 8: "o", 10: "d", 16: "x"}[base])
            out.append(f"{width or ''}'{sgn}{base_c}{digs}")
        return out
    if re.fullmatch(r"'[01]", text):
        return ["'1" if text == "'0" else "'0"]
    if re.fullmatch(r"\d[\d_]*", text):
        v = int(text.replace("_", ""))
        return [str(v + 1)] + ([str(v - 1)] if v > 0 else [])
    return []


def candidates(text: str, rel: str, ops: tuple[str, ...] = OPERATORS) -> list[Mutant]:
    """Every single-point mutant of one source file, in source order."""
    toks = tokenize(text)
    out: list[Mutant] = []
    body = False
    in_header_ports = False

    def add(op: str, start: int, end: int, line: int, repl: str) -> None:
        if op in ops:
            out.append(Mutant("", rel, line, op, text[start:end], repl, start, end))

    for k, t in enumerate(toks):
        if t.text == "module":
            body, in_header_ports = True, True
            continue
        if t.text == "endmodule":
            body = False
            continue
        if in_header_ports:
            if t.text == ";" and t.depth == 0:
                in_header_ports = False
            continue  # the port list: widths only
        if not body or t.in_decl_dim:
            continue
        s = t.text
        if t.kind == "op":
            if s in REL and not (s == "<=" and t.assign_ctx):
                add("rel", t.start, t.end, t.line, REL[s])
                if not t.in_select and _atom(toks, k - 1) and k + 1 < len(toks) \
                        and _atom(toks, k + 1):
                    a, b = toks[k - 1], toks[k + 1]
                    add("swap", a.start, b.end, t.line, f"{b.text} {s} {a.text}")
            elif s in EQ:
                add("eq", t.start, t.end, t.line, EQ[s])
            elif s in LOGIC:
                add("logic", t.start, t.end, t.line, LOGIC[s])
            elif s in BIT and _binary(toks, k):
                add("bit", t.start, t.end, t.line, BIT[s])
            elif s in ARITH and _binary(toks, k):
                add("arith", t.start, t.end, t.line, ARITH[s])
                if s == "-" and not t.in_select and _atom(toks, k - 1) and k + 1 < len(toks) \
                        and _atom(toks, k + 1):
                    a, b = toks[k - 1], toks[k + 1]
                    add("swap", a.start, b.end, t.line, f"{b.text} - {a.text}")
            elif s in ("!", "~") and k + 1 < len(toks) and toks[k + 1].text != "(" \
                    and not _binary(toks, k):
                add("unary", t.start, t.end, t.line, "")
        elif t.kind == "num":
            prev = toks[k - 1].text if k else ""
            if prev in ("#",) or t.in_select:
                continue  # a delay, or a bit index (off by one there is a width error)
            for repl in _num_mutations(s):
                add("const", t.start, t.end, t.line, repl)
        elif t.kind == "id" and s == "if" and k + 1 < len(toks) and toks[k + 1].text == "(":
            close = _matching(toks, k + 1)
            if close is None:
                continue
            lo, hi = toks[k + 1].end, toks[close].start
            cond = text[lo:hi]
            if not re.fullmatch(r"\s*!\s*[A-Za-z_][\w$]*\s*", cond):  # else `unary` covers it
                add("cond", lo, hi, t.line, f"!({cond})")
            add("stuck", lo, hi, t.line, "1'b1")
            add("stuck", lo, hi, t.line, "1'b0")
    return out


def _matching(toks: list[Tok], k: int) -> int | None:
    depth = 0
    for j in range(k, len(toks)):
        if toks[j].text == "(":
            depth += 1
        elif toks[j].text == ")":
            depth -= 1
            if depth == 0:
                return j
    return None


def population(root: Path, module: str | None = None,
               ops: tuple[str, ...] = OPERATORS) -> list[Mutant]:
    muts: list[Mutant] = []
    for src in rtl.sources(root):
        if module and src.stem != module:
            continue
        muts.extend(candidates(src.read_text(), src.relative_to(root).as_posix(), ops))
    for i, m in enumerate(muts):
        m.id = f"m{i:04d}"
    return muts


def sample(muts: list[Mutant], n: int | None, seed: int) -> list[Mutant]:
    if n is None or n >= len(muts):
        return list(muts)
    picked = random.Random(seed).sample(muts, n)
    return sorted(picked, key=lambda m: m.id)


def apply(text: str, m: Mutant) -> str:
    return text[: m.start] + m.replacement + text[m.end:]


# ── running ──────────────────────────────────────────────────────────────────────────────


def instantiators(rtl_dir: Path, first: str) -> set[str] | None:
    """``first`` and every module of ``rtl_dir`` whose hierarchy holds it, directly or
    through another, read from the sources (one module per file); ``None`` when that
    cannot be told with confidence: ``first`` is no module file (a package, an include), or
    a module on the way up mentions a child's name other than as an instance the scanner
    reads (a macro, a string, an unusual form), so every bench must run. Found in
    review (2026-11-27): an instance array (``leaf u_l [3:0] (...)``) was not read as an
    instance, and a mutant ran too few benches."""
    from agentsparse.flow.regress import INSTANCE_TAIL

    files = {p.stem: p for p in sorted(Path(rtl_dir).glob("*.sv"))}
    if first not in files:
        return None
    texts = {m: _COMMENT.sub(" ", p.read_text(errors="replace")) for m, p in files.items()}
    if _hidden_instances(Path(rtl_dir), texts):
        return None
    tail = re.compile(INSTANCE_TAIL)
    parents: dict[str, set[str]] = {}
    unread: set[str] = set()  # modules some file names other than as a readable instance
    for m, text in texts.items():
        for child in files:
            if child == m:
                continue
            hits = list(re.finditer(rf"(?<![\w$`.]){re.escape(child)}\b", text))
            if not hits:
                continue
            inst = [h for h in hits if tail.match(text, h.end())]
            if inst:
                parents.setdefault(child, set()).add(m)
            if len(inst) < len(hits):
                unread.add(child)
    seen, todo = {first}, [first]
    while todo:
        c = todo.pop()
        if c in unread:
            return None
        for p in parents.get(c, ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


_INCLUDE = re.compile(r'`include\s+"([^"]+)"')
# a name followed by an instance name or a parameter list: what an instance starts with
_INSTANCE_LIKE = re.compile(r"\b[A-Za-z_]\w*\s*(?:#\s*\(|[A-Za-z_]\w*\s*(?:\[[^\]]*\]\s*)*\()")


def _hidden_instances(rtl_dir: Path, texts: dict[str, str]) -> bool:
    """Whether an instance may sit where :func:`instantiators` does not read (found in
    review): a ``bind`` anywhere in the study's hardware sources (it instantiates into
    another module than the file it is in), or an `` `include `` of a header that cannot be
    found or holds anything instance-like (a parameter header with defines only is fine).
    Over-cautious by design: then every bench runs."""
    hw = rtl_dir.parent
    for path in sorted(hw.rglob("*.sv")) + sorted(hw.rglob("*.svh")) if hw.is_dir() else []:
        if re.search(r"\bbind\b", _COMMENT.sub(" ", path.read_text(errors="replace"))):
            return True
    dirs = [rtl_dir, rtl_dir / "gen", hw]
    for text in texts.values():
        for name in _INCLUDE.findall(text):
            header = next((d / name for d in dirs if (d / name).is_file()), None)
            if header is None:
                return True
            body = _COMMENT.sub(" ", header.read_text(errors="replace"))
            if _INSTANCE_LIKE.search(body):  # a function-like macro too: all benches
                return True
    return False


def _order(root: Path, top: str, first: str, *, all_benches: bool = False) -> list[str]:
    """The testbenches a mutant of ``hw/rtl/<first>.sv`` runs, its own first: the benches
    of the modules whose hierarchy holds it (:func:`instantiators`: the only ones that can
    see it) and the benches of modules outside ``hw/rtl``; every bench with
    ``all_benches`` or when the instantiators cannot be told with confidence. Before
    2026-11-27 every mutant ran every bench (about ten minutes for twelve
    mutants of one module)."""
    mods = rtl.testbenches(root, top)
    ordered = ([first] if first in mods else []) + [x for x in mods if x != first]
    if all_benches:
        return ordered
    rtl_dir = root / "hw" / "rtl"
    users = instantiators(rtl_dir, first)
    if users is None:
        return ordered
    local = {p.stem for p in rtl_dir.glob("*.sv")}
    return [m for m in ordered if m in users or m not in local]


def include_dirs(root: Path, gen_dir: Path) -> list[Path]:
    """The include path ``asp regress`` uses: the point's header directory first, then
    the committed ``hw/rtl/gen`` (which also holds headers not rendered per point, such
    as a harness's ``mp_params.svh``), then ``hw/rtl``."""
    committed = root / params.HEADER["rtl"].parent
    return [gen_dir, *([committed] if gen_dir != committed else []), root / "hw" / "rtl"]


def run_mutant(root: Path, m: Mutant, srcs: list[Path], gen_dir: Path, base: Path,
               values: dict[str, Any], order: list[str], timeout: int,
               extra: list[Path] | None = None) -> Mutant:
    started = time.monotonic()
    work = base / m.id
    if work.exists():
        shutil.rmtree(work)
    src_dir = work / "rtl"
    src_dir.mkdir(parents=True)
    for s in srcs:  # only the mutated file is copied (mutant_sources)
        if s.is_relative_to(root) and s.relative_to(root).as_posix() == m.file:
            (src_dir / s.name).write_text(apply(s.read_text(), m))
    mutated = mutant_sources(srcs, work)
    m.status, m.detail = "survived", f"{len(order)} testbench(es) pass"
    for mod in order:
        # the property files run as live assertions beside the mutant, never mutated
        r = rtl.run_cocotb(root, mod, mutated + list(extra or []), include_dirs(root, gen_dir),
                           work, values, timeout=timeout)
        if r.get("timed_out"):  # the testbench never finished: its whole group was killed
            m.status, m.detail = "killed", f"tb/{mod}: killed by timeout after {timeout} s"
            m.timed_out = True
            break
        if r.get("error", "").startswith("no results.xml"):
            m.status = "invalid"
            m.detail = f"tb/{mod}: does not build under Verilator -Wall: " + _first_error(r)
            break
        if r.get("report_error"):  # the bench's report() calls could not be folded: a
            # bench error, not a check that saw the mutant (found in review)
            m.status, m.detail = "invalid", f"{r['error']} (a bench error)"
            break
        if not r.get("ok"):
            fails = r.get("failures") or []
            why = fails[0]["test"] + ": " + fails[0]["message"][:160] if fails else "failed"
            m.status, m.detail = "killed", f"tb/{mod}: {why}"
            break
    m.seconds = round(time.monotonic() - started, 1)
    if m.status != "survived":
        shutil.rmtree(work / "sim", ignore_errors=True)  # keep the mutated sources only
    return m


def mutant_sources(srcs: list[Path], work: Path) -> list[Path]:
    """The design's sources with the mutated file (``<work>/rtl/<name>``) in place of its
    original. The other files are used where they are, so a vendored library cell is
    still recognised by its location (``harness.lib.is_vendored``) and brings its include
    directories and waivers."""
    return [work / "rtl" / s.name if (work / "rtl" / s.name).is_file() else s for s in srcs]


def _first_error(r: dict[str, Any]) -> str:
    for ln in str(r.get("log_tail", "")).splitlines():
        if "%Error" in ln or "%Warning" in ln:
            return ln.strip()[:200]
    return "build failed"


def equiv_top(root: Path, st: study_mod.Study, module: str) -> str:
    """The top whose hierarchy holds ``module``, for the equivalence check of a mutant
    in it: the first of the study's units (``[study] units``, else ``top``) that
    instantiates it, directly or through another module, else the module itself. Proving
    the mutant equivalent under a top that never instantiates the mutated module is
    trivially true (gold and gate are the same netlist)."""
    rtl_dir = root / "hw" / "rtl"
    for unit in study_units(st):
        try:
            if module in {p.stem for p in module_closure(rtl_dir, unit)}:
                return unit
        except FileNotFoundError:
            continue
    return module


def equivalent(root: Path, top: str, srcs: list[Path], mutated: list[Path], gen_dir: Path,
               workdir: Path) -> bool | None:
    """True when yosys proves the mutated design equivalent to the original; None when
    yosys is absent."""
    yosys = tool_path("yosys")
    if yosys is None:
        return None
    from agentsparse.hwtools.synth import yosys_reads

    def load(files: list[Path], name: str) -> str:
        # slang when a vendored cell is among them (yosys' parser rejects the cells)
        reads = yosys_reads(files, top, include_dirs(root, gen_dir))
        return (f"design -reset; {reads}; prep -flatten -top {top}; rename {top} {name}; "
                f"design -stash {name}")

    script = "; ".join([
        load(srcs, "gold"), load(mutated, "gate"), "design -reset",
        "design -copy-from gold -as gold gold", "design -copy-from gate -as gate gate",
        "equiv_make gold gate equiv", "hierarchy -top equiv", "async2sync",
        "equiv_simple -seq 5", "equiv_induct -seq 5", "equiv_status -assert"])
    proc = launch.yosys(["-q", "-p", script], exe=yosys, timeout=900,
                        log=workdir / "equiv.log")
    return proc.returncode == 0


def run(root: str | Path | None = None, *, overrides: dict[str, Any] | None = None,
        max_mutants: int | None = 40, seed: int = 1, jobs: int = 8, module: str | None = None,
        ops: tuple[str, ...] = OPERATORS, record: bool = True,
        echo: Callable[[str], None] | None = print,
        timeout: int | None = None, all_benches: bool = False,
        as_point: Any = None) -> dict[str, Any]:
    """Mutation-test the study's testbenches: each mutant runs the benches of the modules
    that instantiate its file (``all_benches``: every bench; :func:`_order`), and a line
    is printed as each one finishes. Each mutant's testbenches run under a
    wall-clock limit, ``timeout`` seconds (default five times the unmutated run, at least
    60 s); a mutant whose testbench is still running then is killed with its whole process
    group and counts as killed, by timeout (``mutants_killed_timeout``)."""
    say = echo or (lambda s: None)
    st = study_mod.load(root)
    if st.flavor != "rtl":
        return {"ok": False, "error": "asp mutate runs on rtl-flavor studies"}
    root_p = st.root
    overrides = dict(overrides or {})
    point = params.point_name(overrides)
    gen_dir = (root_p / params.HEADER["rtl"].parent if not overrides
               else build_root(root_p) / point / "gen")
    values = params.mirror_check(root_p, "rtl", overrides, gen_dir)
    tools = rtl.sim_tools()
    if not tools["ok"]:
        return {"ok": False, "skipped": True, "error": f"missing {tools['missing']}"}
    order = rtl.testbenches(root_p, st.top)
    if not order:
        return {"ok": False, "error": "no testbenches (tb/<module>/test_<module>.py)"}
    base = build_root(root_p) / point / "mutate"
    srcs = design_sources(root_p)  # hw/rtl/*.sv and the harness-library modules they use
    from agentsparse.verify import prove

    props = prove.sim_sources(srcs, root_p)  # live assertions in every run

    # the unmutated design must pass, and its time bounds a mutant's
    say(f"── mutate {st.name} point {point}: baseline run of {len(order)} testbench(es)")
    t0 = time.monotonic()
    for mod in order:
        r = rtl.run_cocotb(root_p, mod, srcs + props, include_dirs(root_p, gen_dir),
                           base / "baseline", values)
        if not r.get("ok"):
            why = f": {r['error']}" if r.get("report_error") else ""
            return {"ok": False, "error": f"baseline tb/{mod} fails{why}; asp regress must "
                    "pass before asp mutate", "log_tail": r.get("log_tail", "")}
    baseline_s = time.monotonic() - t0
    if timeout is None:
        timeout = int(max(60, 5 * baseline_s))

    pop = population(root_p, module, ops)
    picked = sample(pop, max_mutants, seed)
    say(f"── {len(pop)} mutants in {len(srcs)} source(s); running {len(picked)} "
        f"(seed {seed}, -j {jobs}, timeout {timeout}s each)")

    finished = [0]
    lock = threading.Lock()

    def one(m: Mutant) -> Mutant:
        mod = Path(m.file).stem
        benches = _order(root_p, st.top, mod, all_benches=all_benches)
        out = run_mutant(root_p, m, srcs, gen_dir, base, values, benches, timeout, props)
        out.benches = list(benches)
        with lock:  # a line per finished mutant (it was silent until the end)
            finished[0] += 1
            say(f"  [{finished[0]}/{len(picked)}] {out.status:<10} {out.describe()} "
                f"({out.seconds:g} s)")
        return out

    try:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            done = list(pool.map(one, picked))
    except BaseException:  # interrupted: no mutant simulation may outlive this run
        hw_proc.kill_all()
        raise
    for m in done:
        if m.status == "survived":
            mutated = mutant_sources(srcs, base / m.id)
            top = equiv_top(root_p, st, Path(m.file).stem)
            eq = equivalent(root_p, top, srcs, mutated, gen_dir, base / m.id)
            if eq:
                m.status, m.detail = ("equivalent",
                                      f"yosys equiv_induct proves it equivalent under {top}")
    counts = {s: sum(1 for m in done if m.status == s)
              for s in ("killed", "survived", "equivalent", "invalid")}
    total = counts["killed"] + counts["survived"] + counts["equivalent"]
    scored = counts["killed"] + counts["survived"]
    score = round(counts["killed"] / scored, 4) if scored else None
    for m in done:
        if m.status in ("survived", "equivalent", "invalid"):
            say(f"  {m.status.upper():<10} {m.describe()}  ({m.detail})")
    n_timeout = sum(1 for m in done if m.timed_out)
    say(f"MUTATION: {counts['killed']} killed"
        + (f" ({n_timeout} by timeout)" if n_timeout else "")
        + f", {counts['survived']} survived, "
        f"{counts['equivalent']} equivalent, {counts['invalid']} invalid of {len(done)} run "
        f"({len(pop)} possible); score {score if score is not None else '-'} "
        "(killed / (killed + survived))")
    if counts["survived"]:
        say("  a surviving mutant is a change no testbench notices: add a case that tells "
            "the original from the mutant, or justify it in decisions.md")
    rec = Recorder(root_p, values, enabled=record, **_as_kw(as_point))
    metrics: dict[str, Any] = {
        "mutants_total": (total, "count"), "mutants_killed": (counts["killed"], "count"),
        "mutants_killed_timeout": (n_timeout, "count"),
        "mutants_survived": (counts["survived"], "count"),
        "mutants_equivalent": (counts["equivalent"], "count"),
        "mutants_invalid": (counts["invalid"], "count"),
    }
    if score is not None:
        metrics["mutation_score"] = (score, "ratio")
    surv = [m.describe() for m in done if m.status == "survived"]
    per_file: dict[str, list[str]] = {}
    for m in done:  # the benches each mutated file's mutants ran (all of them alike)
        per_file.setdefault(m.file, m.benches)
    note = (f"seed {seed}, {len(done)} of {len(pop)} mutants sampled, operators "
            f"{','.join(ops)}; testbenches {','.join(order)}"
            + ("" if all_benches else "; benches per mutated file: " + "; ".join(
                f"{f}: {','.join(b)}" for f, b in sorted(per_file.items()))))
    base.mkdir(parents=True, exist_ok=True)
    listing = json.dumps([asdict(m) for m in done], indent=1) + "\n"
    (base / "mutants.json").write_text(listing)  # the last run's, for a person to read
    # the run's own list, never overwritten: named by its digest, which the record carries
    # (tools.mutants_sha256), so a reader takes per-mutant outcomes only from the list that
    # belongs to the record (2026-11-27: every run rewrote the one mutants.json, a
    # --no-record run included, and the dossier read whatever ran last)
    import hashlib

    digest = hashlib.sha256(listing.encode()).hexdigest()
    run_dir = base / "runs" / digest[:16]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "mutants.json").write_text(listing)
    if surv:
        note += "; survived: " + " | ".join(surv)
    # ok: the run produced its evidence (results.md: a mutation record is about
    # the testbench; survivors are counted in mutants_survived, and the exit code is 1)
    # the module mutated is part of the record's point (results.md, "Kinds and the clock"):
    # one record per module stands beside the others, never hides them
    rec.add(link="function", tier="sim_rtl", ok=True, unit=st.top,
            metrics=metrics, tools={"verilator": _verilator_version(),
                                    "mutants_sha256": digest}, note=note,
            artifacts=[run_dir], params_extra={"mutated": module or "all"})
    return {"ok": counts["survived"] == 0, "study": st.name, "point": point,
            "population": len(pop), "run": len(done), "seed": seed, "counts": counts,
            "score": score, "mutants": [asdict(m) for m in done],
            "records": [x["id"] for x in rec.written]}


def _verilator_version() -> str:
    from agentsparse.hwtools import sim as hw_sim

    return str(hw_sim.provenance().get("verilator") or "verilator")
