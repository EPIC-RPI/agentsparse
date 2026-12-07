"""Per-file SystemVerilog rules: S1-S10, the comment half of S11, and the header half of G1.

Two bases, both from tools rather than a parser of our own:

- Verilator's tree of the file after linking (:mod:`.vtree`): S1, S3-S7, S9 (instances,
  writes at a computed index, flip-flop memories) and S10's instance spans. Statements,
  declarations, types (through typedefs and packages) and instances as Verilator reads
  them, the synthesizable branch of an ``ifdef`` (``SYNTHESIS`` defined).
- the tokens (:mod:`.svlex`), for what the tree no longer has: the header comment (S2,
  G1), literals as written (S8: the tree folds ``8'd5`` into a constant, and a parameter
  default is a value, not a magic number), attributes (S9: Verilator drops most of them),
  ``reg``/``wire`` (S3), comments (S8's parameter comments, S11's ``lint_off``), and the
  lines S10 counts. A token outline of each module (ports, parameters, declarations,
  instances) serves the header checks, the header records and the design pages without
  running a tool.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import headers as hdrs
from . import responsibility as resp
from . import svlex, vtree
from .report import Violation
from .svlex import Lexed, Module, Tok, lex, number_value

ADVISORY_RULES = frozenset({"S16"})  # reported, never failing (hardware-style.md)
ALLOWED_LITERALS = {0, 1, 2}  # S8: 0, 1 and 2 are idioms (bit 0, +1, halving), not sizes
VENDOR_PRIMITIVE = re.compile(
    r"^(FD[CPRS]E?|LD[CP]E|LUT[1-6](_[DL])?|LUT6_2|CARRY(4|8)|MUXF[789]|DSP48(E[12])?|DSP58|"
    r"RAMB(18|36)(E[12])?|RAM(16|32|64|128|256)[XSDM]\w*|URAM288(_BASE)?|SRL16E|SRLC(16|32)E|"
    r"BUFG\w*|BUFH\w*|BUFR|IBUF\w*|OBUF\w*|IOBUF\w*|MMCME[2-5]\w*|PLLE[2-4]\w*|[IO]DELAYE[23]|"
    r"[IO]SERDESE[23]|STARTUPE[23]|xpm_\w+|altsyncram|altera_\w+|lpm_\w+|scfifo|dcfifo|"
    r"altdpram|fifo_generator_\w*|blk_mem_gen_\w*|dist_mem_gen_\w*|mult_gen_\w*|"
    r"c_(addsub|counter_binary|shift_ram)_\w*|xbip_\w+|axis_data_fifo\w*|clk_wiz\w*)$"
)
# S9 (v1.3): synthesis attributes. One that states intent (which element is meant) is
# allowed in study RTL with a reason comment on its line or the line above
# (`// why: <reason>`; the library's older `// asp-vendor: <reason>` counts too). One that
# steers the implementation stays a finding outside the harness library.
INTENT_ATTR = re.compile(
    r"^\s*(ram_style|rom_style|use_dsp|use_dsp48|srl_style|shreg_extract|async_reg|"
    r"fsm_encoding|ramstyle|romstyle|multstyle)\b", re.IGNORECASE)
STEERING_ATTR = re.compile(
    r"^\s*(dont_touch|keep_hierarchy|max_fanout|mark_debug|syn_\w+)\b", re.IGNORECASE)
REASON = re.compile(r"\b(?:why|asp-vendor)\s*:(.*)$", re.IGNORECASE)
STATE_NAME = re.compile(r"(^|_)(state|fsm)(_q|_d|_next)?$")
STREAM_BAD = re.compile(r"(_vld|_rdy)$|^(valid|ready)$|^(valid|ready)_(in|out|i|o)$")
# A reset's name: a part (between underscores) that is rst or reset, with an a/s prefix or
# an n suffix (`rst_n`, `ap_rst_n`, `aresetn`, `soft_reset`); `first_take` is no reset.
RESETISH = re.compile(r"(?:^|_)[as]?(?:rst|reset)n?(?:_|$)", re.IGNORECASE)
# A name that is a reset by S5's list: the contract writes the list as the grammar
# `[ap_|s_axi_][a|s](rst|reset)[n|_n|_ni|_b]`, and RESET_PARTS is that grammar (a test
# reads the contract's text and compares). A name that only contains a reset word
# (`rst_done`, `reset_req`, `soft_rst`) is an ordinary signal.
RESET_PARTS: tuple[tuple[str, ...], ...] = (
    ("", "ap_", "s_axi_"), ("", "a", "s"), ("rst", "reset"), ("", "n", "_n", "_ni", "_b"))
RESET_NAME = re.compile(
    "^" + "".join("(?:" + "|".join(re.escape(x) for x in part) + ")" for part in RESET_PARTS)
    + "$", re.IGNORECASE)
LINT_OFF = re.compile(r"\bverilator\s+lint_off\b\s*([A-Za-z0-9_]*)(.*)", re.DOTALL)
# The harness library (asp_ram_sdp, asp_fifo, ...): the package's own cells. A file is one
# of them when it holds the same bytes as a file of the installed package's
# harness/lib/rtl/ under the same name, wherever it is linted from (a git-archive copy, an
# exported tree); never by module name, so a study's own asp_* module, or an edited copy,
# is checked like any other file.
HARNESS_LIB_RTL = Path(__file__).resolve().parent.parent / "harness" / "lib" / "rtl"
STORAGE = "storage: "  # the start of every S9 storage message (the library is exempt)
# S9 (v1.3): storage of at most this many bits (an array written at an address, a register
# file) may sit in the module that uses it; above it, a memory module of its own.
STORAGE_BITS = 1024
BANK = re.compile(r"\bregister bank\b", re.IGNORECASE)  # S9: a declared register bank
# S9's library exemption: a library module may carry a steering attribute (mark_debug) or
# an xpm_* instance, each with a one-line reason: `// asp-vendor: <reason>`.
VENDOR_EXEMPT_ATTR = re.compile(r"^\s*(mark_debug)\b", re.IGNORECASE)
VENDOR_EXEMPT_PRIMITIVE = re.compile(r"^xpm_\w+$")
VENDOR_EXEMPTION = re.compile(r"\basp-vendor\s*:(.*)$", re.IGNORECASE)
_library_index: tuple[tuple, dict[str, str]] = ((), {})


def _library_digests() -> dict[str, str]:
    """file name -> sha256 of the bytes, for every source of HARNESS_LIB_RTL (memoised on
    the directory's listing, sizes and modification times)."""
    global _library_index
    try:
        files = sorted(HARNESS_LIB_RTL.glob("*.sv"))
        stamp = (str(HARNESS_LIB_RTL), *((f.name, f.stat().st_size, f.stat().st_mtime_ns)
                                          for f in files))
    except OSError:
        return {}
    if _library_index[0] != stamp:
        _library_index = (stamp, {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in files})
    return _library_index[1]


def in_harness_library(path: Path) -> bool:
    """``path`` is one of the package's harness library sources: the same name and the
    same bytes as a file of ``harness/lib/rtl/`` (decided by what the file is, not by where
    it was linted from)."""
    want = _library_digests().get(Path(path).name)
    if want is None:
        return False
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() == want
    except OSError:
        return False


@dataclass
class SvFile:
    path: Path
    rel: str
    lexed: Lexed
    modules: list[Module]  # the token outline (svlex.outline)
    header: hdrs.Header
    has_header: bool
    parse_error: str | None = None

    @property
    def source(self) -> list[str]:
        """The file's lines (for quoting what Verilator's tree points at)."""
        if not hasattr(self, "_source"):
            self._source = self.path.read_text(errors="replace").splitlines()
        return self._source


@dataclass
class Ctx:
    max_module_statements: int = 120  # S10 (v1.4): statements, not lines
    # S10 for a purely structural module (is_structural): wiring of children, no logic.
    max_structural_statements: int = 200
    params: set[str] | None = None  # config.PARAMS names when known (plus the harness's)
    notes: list[str] = field(default_factory=list)
    # header macro -> parameter name, for the used-parameter check; None: macro == name.
    # A harness study adds its harness's macros (``MP_BEAT_W -> BEAT_W``).
    macros: dict[str, str] | None = None
    # S16 (advisory): measure -> threshold, and how many signs make a finding
    responsibility: dict[str, int] = field(
        default_factory=lambda: dict(resp.THRESHOLDS))
    responsibility_signs: int = resp.SIGNALS
    _cohesion_checked: bool = False
    _study_tops: set[str] | None = None


def find_defines(path: Path, incdirs: list[Path]) -> Callable[[str], set[str]]:
    def lookup(name: str) -> set[str]:
        for d in [path.parent, path.parent / "gen", *incdirs]:
            cand = d / name
            if cand.is_file():
                return set(re.findall(r"`define\s+([A-Za-z_][A-Za-z0-9_$]*)", cand.read_text()))
        return set()

    return lookup


def load(path: Path, rel: str, incdirs: list[Path] | None = None) -> SvFile:
    text = path.read_text(errors="replace")
    lexed = lex(text, find_defines(path, incdirs or []))
    first_code = min(lexed.code_lines) if lexed.code_lines else 10**9
    top_comments = [c for c in lexed.comments if c.line < first_code]
    lines: list[tuple[int, str]] = []
    for c in top_comments:
        for k, part in enumerate(c.text.split("\n")):
            lines.append((c.line + k, part))
    header = hdrs.parse(lines)
    error = None
    try:
        modules = svlex.outline(lexed.tokens)
    except svlex.OutlineError as exc:
        modules, error = [], str(exc)
    if lexed.errors and not error:
        error = "; ".join(lexed.errors)
    return SvFile(path, rel, lexed, modules, header, bool(top_comments), error)


def bundle_unnamed(mod: Module, ports: list[str], count: str) -> list[str]:
    """The members of a ``[stream x <count>]`` group (``ports``) whose declared packed
    range does not name the count (``[NP-1:0]``, ``[`NP*W-1:0]``; for a numeric count the
    number). Every member of a bundle is N slices, element k at bit k or ``[k*W +: W]``;
    a port whose width merely happens to be a multiple of N (a tag shared by every
    element) would be sliced unseen, so the range must say it (2026-11-27, a review: an
    8-bit shared tag at N = 2 was split across the elements). Width and slicing are then
    proven where the values are known (the port checkers' elaboration, the export)."""
    want = {count, f"`{count}"}
    by = {pt.name: pt for pt in mod.ports}
    out = []
    for name in ports:
        pt = by.get(name)
        if pt is None:
            continue
        toks, inside, named = pt.type_tokens, False, False
        for t in toks:
            if t.kind == "op" and t.text == "[":
                inside = True
            elif t.kind == "op" and t.text == "]":
                break
            elif inside and t.text in want:
                named = True
        if not named:
            out.append(name)
    return out


def bundle_unnamed_message(label: str, count: str, ports: list[str]) -> str:
    return (f"`Interfaces:` group `{label} [stream x {count}]`: the declared range of "
            f"{', '.join(ports)} does not name {count}: every member of a bundle is {count} "
            f"slices (stream k at bit k, or [k*W +: W]), declared so (`[{count}-1:0]`, "
            f"`[{count}*W-1:0]`); a port every stream shares is not a member (move it to a "
            "group of its own)")


def port_infos(mod: Module) -> list[hdrs.PortInfo]:
    """Name and direction of every port (for the ``Interfaces:`` checks)."""
    return [hdrs.PortInfo(p.name, p.direction) for p in mod.ports]


def module_names_light(f: SvFile) -> list[tuple[str, int]]:
    """Module names even when the full parse failed (``module <name>`` token pairs)."""
    toks = f.lexed.tokens
    out = []
    for k, t in enumerate(toks[:-1]):
        if t.is_("module", "macromodule") and toks[k + 1].kind == "id":
            nxt = toks[k + 1]
            if nxt.text in ("automatic", "static") and k + 2 < len(toks):
                nxt = toks[k + 2]
            out.append((nxt.text, t.line))
    return out


def check(f: SvFile, ctx: Ctx, tree: list[vtree.Module] | None = None,
          final: vtree.TreeIndex | None = None) -> list[Violation]:
    """Every per-file rule. ``tree``: the modules of Verilator's link-stage tree of the file
    (vtree.py), on which S1, S3-S7, S9 and S10 are decided; None leaves those rules out (the
    caller reports them as a gap). ``final``: the width-resolved tree (array sizes)."""
    out: list[Violation] = []

    def v(line: int, rule: str, msg: str) -> None:
        out.append(Violation(f.rel, line, rule, msg, advisory=rule in ADVISORY_RULES))

    if tree is not None:
        check_tree(f, tree, ctx, final, v)
    names = [(m.name, m.line) for m in f.modules] or module_names_light(f)
    if f.parse_error:
        ctx.notes.append(f"{f.rel}: could not read the module outline ({f.parse_error}); the "
                         "header's port checks, S8 and S10 skipped for this file")
    _check_header(f, names, ctx, v)
    _check_lint_off(f, v)
    _check_text_rules(f, v)
    _check_imports(f, v, ctx.notes)
    for mod in f.modules:
        _check_magic(f, mod, v)
    _apply_vendor_exemptions(f, out)
    lib_file = in_harness_library(f.path)
    if not lib_file and f.path.name in _library_digests():
        ctx.notes.append(f"{f.rel}: same name as the library file harness/lib/rtl/"
                         f"{f.path.name}, different bytes: checked as this study's code")
    if lib_file:
        # The library memories are the one place an array written at a computed index is
        # the intent; vendor primitives and attributes stay S9 findings even there.
        out = [x for x in out if not (x.rule == "S9" and x.message.startswith(STORAGE))]
    elif not f.parse_error:
        check_cohesion(f, ctx)
    return out


def _study_root_for(f: SvFile) -> Path | None:
    if not f.rel.startswith("hw/rtl/"):
        return None
    depth = len(Path(f.rel).parts)
    resolved = f.path.resolve()
    if len(resolved.parts) <= depth:
        return None
    cand = resolved.parents[depth - 1]
    return cand if (cand / "study.toml").is_file() else None


def check_cohesion(f: SvFile, ctx: Ctx) -> None:
    """A non-blocking advisory (appended to ``ctx.notes``) when a study adds a non-top,
    logic-free structural module: lint cannot tell a functional block's wiring top (the
    shape the 150-line rule asks for) from a wrapper that only regroups
    children to fit the count, so the note asks the author which it is. There is no
    module-count target: a design has as many modules as it has jobs."""
    if not ctx._cohesion_checked:
        root = _study_root_for(f)
        if root is not None:
            ctx._cohesion_checked = True
            try:
                from agentsparse import study as study_mod
                from agentsparse.flow.regress import study_units

                ctx._study_tops = set(study_units(study_mod.load(root)))
            except Exception:  # noqa: BLE001 - advisory must never break lint
                ctx._study_tops = None
    if ctx._study_tops and f.modules:
        mod = f.modules[0]
        if ((f.header.structural() or is_structural(mod))
                and mod.instances and mod.name not in ctx._study_tops):
            tops = ", ".join(f"`{u}`" for u in sorted(ctx._study_tops))
            note = (
                f"cohesion advisory: {f.rel}: `{mod.name}` is a non-top structural module "
                "(no logic of its own). Keep it when its children are the parts of one "
                "functional block it names (a softmax of a key buffer, a reference and a "
                "weight pipeline); wire the children in the parent instead when it only "
                f"regroups them to fit the line count (tops: {tops})"
            )
            if note not in ctx.notes:
                ctx.notes.append(note)


# -- header (S2, G1) ---------------------------------------------------------------------------


def _check_header(f: SvFile, names, ctx: Ctx, v) -> None:
    if not names:
        return
    name, line = names[0]
    hdr = f.header
    if not f.has_header:
        v(1, "S2", "no header comment block at the top of the file (tags: "
                   + ", ".join(hdrs.SV_TAGS) + ")")
        return
    if not hdr.tags:
        v(1, "S2", "header comment has none of the tags " + ", ".join(hdrs.SV_TAGS))
        return
    for tag, at in hdr.duplicates:
        v(at, "S2", f"tag `{tag}:` appears twice")
    missing = [t for t in hdrs.SV_TAGS if t not in hdr.tags and t != "Golden"]
    if missing:
        v(1, "S2", "header is missing tag(s): " + ", ".join(f"{t}:" for t in missing))
    for tag in hdrs.SV_TAGS:
        if tag in hdr.tags and tag != "Golden" and not hdr.value(tag):
            v(hdr.lines[tag], "S2", f"tag `{tag}:` is empty")
    if "Module" in hdr.tags and hdr.value("Module") and hdr.value("Module").split()[0] != name:
        v(hdr.lines["Module"], "S2", f"`Module: {hdr.value('Module')}` does not name the "
                                     f"module `{name}`")
    if "Parameters" in hdr.tags and ctx.params is not None:
        _check_parameters_tag(f, hdr, ctx, v)
    _check_machine_tags(f, hdr, f.modules[0] if f.modules else None, ctx, v)
    # G1
    for at, msg in hdrs.optional_tag_problems(hdr):
        v(at, "G1", msg)
    if "Golden" not in hdr.tags:
        v(1, "G1", "header has no `Golden:` tag (model/<file>.py::<function>, or "
                   "`none (structural)`)")
    elif not (hdr.golden() or hdr.structural()):
        v(hdr.lines["Golden"], "G1", f"`Golden: {hdr.value('Golden')}` is neither "
                                     "model/<file>.py::<function> nor `none (structural)`")
    elif hdr.structural() and f.modules:
        logic = _logic_lines(f.modules[0])
        if logic:
            v(logic[0], "G1", "`Golden: none (structural)` but the module contains logic "
                              f"(line {logic[0]}); name its golden function")


def latency_name_ok(hdr: hdrs.Header, name: str, known: set[str],
                    macros: dict[str, str] | None) -> bool:
    """A name of a ``Latency:`` expression is a parameter of the module: listed in
    ``Parameters:`` (by name or by its macro), or in ``known`` (the module's own
    parameters and input ports)."""
    if name in known or hdr.mentions(name):
        return True
    for macro, param in (macros or {}).items():
        if name in (macro, param) and (hdr.mentions(macro) or hdr.mentions(param)):
            return True
    return False


def _check_machine_tags(f: SvFile, hdr: hdrs.Header, mod: Module | None, ctx: Ctx, v) -> None:
    """S2 on the machine-readable header tags (I1-I5, L1-L2): the ``Interfaces:`` group
    grammar and the leading ``Latency:`` expression. A free-form ``Interfaces:`` tag is not
    checked (the driver reports it as deprecated), and in such a header a latency expression
    naming something that is no parameter is a note, not a violation."""
    tag = hdrs.parse_interfaces(hdr.value("Interfaces"))
    if "Interfaces" in hdr.tags:
        ports = port_infos(mod) if mod is not None else None
        for msg in hdrs.interface_problems(tag, ports):
            v(hdr.lines["Interfaces"], "S2", msg)
        if mod is not None:  # a bundle's count: a number or a parameter of the module
            known = {p.name for p in mod.params}
            for g in tag.groups:
                if g.count and not g.count.isdigit() and not latency_name_ok(
                        hdr, g.count, known, ctx.macros):
                    v(hdr.lines["Interfaces"], "S2",
                      f"`Interfaces:` group `{g.label} [stream x {g.count}]`: {g.count} is "
                      "not a parameter of the module (list it in `Parameters:`)")
                if g.count and g.ports:
                    miss = bundle_unnamed(mod, g.ports, g.count)
                    if miss:
                        v(hdr.lines["Interfaces"], "S2", bundle_unnamed_message(
                            g.label, g.count, miss))
    lat = hdrs.parse_latency(hdr.value("Latency")) if "Latency" in hdr.tags else None
    if lat is None or mod is None:
        return
    known = {p.name for p in mod.params} | {p.name for p in mod.ports if p.direction == "input"}
    bad = [n for n in lat.names if not latency_name_ok(hdr, n, known, ctx.macros)]
    if not bad:
        return
    msg = (f"`Latency: {lat.expr} cycles` uses " + ", ".join(bad) + ", not a parameter of "
           "the module (list it in `Parameters:`, or write the expression as prose)")
    if tag.style == "free":
        ctx.notes.append(f"{f.rel}:{hdr.lines['Latency']}: {msg}; a note while the header's "
                         "`Interfaces:` is free-form, an S2 violation once it uses the "
                         "group grammar")
    else:
        v(hdr.lines["Latency"], "S2", msg)


def _check_parameters_tag(f: SvFile, hdr: hdrs.Header, ctx: Ctx, v) -> None:
    params = ctx.params or set()
    macros = ctx.macros if ctx.macros is not None else {p: p for p in params}
    listed = hdr.parameter_names()
    for name in listed:
        if re.fullmatch(r"[A-Z][A-Z0-9_]+", name) and name not in params and name not in macros:
            v(hdr.lines["Parameters"], "S2", f"`Parameters:` lists {name}, which "
                                             "model/config.py PARAMS does not define"
                                             + (" (nor the study's harness)" if ctx.macros
                                                is not None else ""))
    used = sorted({(macros[t.text[1:]], t.text[1:]) for t in f.lexed.tokens
                   if t.kind == "macro" and t.text[1:] in macros})
    unlisted = sorted({name for name, macro in used
                       if not (hdr.mentions(name) or hdr.mentions(macro))})
    if unlisted:
        via = sorted({f"`{macro}`" for name, macro in used if name in unlisted
                      and macro != name})  # a harness's header macro, not a study param
        v(hdr.lines["Parameters"], "S2", "`Parameters:` does not list " + ", ".join(unlisted)
          + (f" (used in this file through the harness macro {', '.join(via)}: a harness "
             "macro counts as a use; list the name or the macro)" if via
             else " (used in this file)"))


def _logic_lines(mod: Module) -> list[int]:
    lines = [p.line for p in mod.processes]
    lines += [line for line, rhs in mod.assigns if not _is_wire_expr(rhs)]
    return sorted(lines)


def _is_wire_expr(rhs: list[Tok]) -> bool:
    """A bare name, bit-select, constant or concatenation of those: no operators."""
    allowed = {"{", "}", ",", "[", "]", ":", "+:", "-:", "'", "(", ")"}
    return all(t.kind in ("id", "num", "macro") or (t.kind == "op" and t.text in allowed)
               for t in rhs)


def is_structural(mod: Module) -> bool:
    """No process, no function or task, and every continuous assign is wiring (a name,
    select, constant or concatenation: no operator); instances are allowed. Decided from
    the code, not from the header's `Golden: none (structural)` claim."""
    return not mod.processes and not mod.has_subprogram and not _logic_lines(mod)


# -- comment and token rules -------------------------------------------------------------------


def _check_lint_off(f: SvFile, v) -> None:
    by_line = {c.line: c for c in f.lexed.comments}
    for c in f.lexed.comments:
        m = LINT_OFF.search(c.text)
        if not m:
            continue
        reason = re.sub(r"^[\s:/*-]+", "", m.group(2)).strip()
        above = by_line.get(c.line - 1)
        if not reason and above and above.standalone and above.text.strip() and not LINT_OFF.search(
            above.text
        ):
            reason = above.text.strip()
        if not reason:
            v(c.line, "S11", f"`verilator lint_off {m.group(1)}` without a comment saying why")


def _comment_reason(f: SvFile, line: int, pattern: re.Pattern) -> str | None:
    """The reason of a ``// <marker>: <reason>`` comment (``pattern``) on ``line`` or the
    line above (``""`` when the comment gives none), or None when there is no such
    comment."""
    for c in f.lexed.comments:
        if c.line in (line, line - 1) or c.end_line == line - 1:
            m = pattern.search(c.text)
            if m:
                return m.group(1).strip()
    return None


def _vendor_exemption(f: SvFile, line: int) -> str | None:
    return _comment_reason(f, line, VENDOR_EXEMPTION)


def _apply_vendor_exemptions(f: SvFile, out: list[Violation]) -> None:
    """S9's library exemption: in a harness library source a steering attribute
    (``mark_debug``) or an xpm_* instance with an ``asp-vendor:`` reason is a waived finding
    (it is still listed, with its reason); anywhere else the comment exempts nothing."""
    lib = in_harness_library(f.path)
    for x in out:
        if x.rule != "S9" or x.waived:
            continue
        attr = re.match(r"vendor synthesis attribute \(\* (.*) \*\)", x.message)
        prim = re.match(r"vendor primitive or IP `([^`]+)`", x.message)
        exemptible = bool(attr and VENDOR_EXEMPT_ATTR.match(attr.group(1))) or bool(
            prim and VENDOR_EXEMPT_PRIMITIVE.match(prim.group(1)))
        reason = _vendor_exemption(f, x.line) if exemptible else None
        if reason is None:
            continue
        if not lib:
            x.message += ("; an `asp-vendor:` exemption applies only to the package's "
                          "harness library (a study's RTL stays portable)")
        elif not reason:
            x.message += "; its `asp-vendor:` comment gives no reason"
        else:
            x.waived, x.waiver_reason = True, f"asp-vendor (harness library): {reason}"


def _attr_items(text: str) -> list[str]:
    """The items of one attribute instance, ``(* a = "x", b *)``: split at commas outside
    quotes and parentheses."""
    items, depth, quote, cur = [], 0, False, ""
    for ch in text:
        if ch == '"':
            quote = not quote
        elif not quote and ch in "([{":
            depth += 1
        elif not quote and ch in ")]}":
            depth -= 1
        elif ch == "," and not quote and depth == 0:
            items.append(cur.strip())
            cur = ""
            continue
        cur += ch
    return [i for i in [*items, cur.strip()] if i]


def _check_text_rules(f: SvFile, v) -> None:
    seen: set[tuple[int, str]] = set()
    for t in f.lexed.tokens:
        if t.kind == "id" and t.text in ("reg", "wire") and (t.line, t.text) not in seen:
            seen.add((t.line, t.text))
            v(t.line, "S3", f"`{t.text}` declaration; use `logic`")
        if t.kind != "attr":
            continue
        for item in _attr_items(t.text):
            if INTENT_ATTR.match(item):
                if not _comment_reason(f, t.line, REASON):
                    v(t.line, "S9", f"synthesis attribute (* {item} *) without a reason; say "
                                    "why in a `// why: <reason>` comment on its line or the "
                                    "line above")
            elif STEERING_ATTR.match(item):
                v(t.line, "S9", f"vendor synthesis attribute (* {item} *) steers the "
                                "implementation; a study's RTL states intent only (ram_style, "
                                "use_dsp, ... with a reason)")


# -- magic numbers (S8), on the tokens as written ---------------------------------------------


IMPORT_REASON = (
    "the design browser draws a module's state machines from yosys's reading of it, and "
    "yosys's SystemVerilog reader rejects a package import (`import pkg::*` and "
    "`import pkg::name` alike), so the module would lose its state diagram")


def _check_imports(f: SvFile, v, notes: list[str] | None = None) -> None:
    """S17 (v1.4): a module that uses a package names its items as ``pkg::name``; an
    import of a package (wildcard or named) in a module's header or body is a finding.
    An import at the top of the file, outside every module, is a note: yosys's reader
    accepts it and resolves values through it, but not a type (``st_t`` imported that way
    is a syntax error), so types are written ``pkg::type`` (measured 2026-11-26). Packages
    may import; a DPI import (``import "DPI-C"``) is no package import."""
    toks = [t for t in f.lexed.tokens if t.kind != "attr"]
    in_package = in_module = 0
    for k, tok in enumerate(toks):
        if tok.is_("package"):
            in_package += 1
        elif tok.is_("endpackage"):
            in_package = max(in_package - 1, 0)
        elif tok.is_("module", "macromodule"):
            in_module += 1
        elif tok.is_("endmodule"):
            in_module = max(in_module - 1, 0)
        if in_package or not tok.is_("import") or k + 3 >= len(toks):
            continue
        if toks[k + 1].kind != "id" or not toks[k + 2].is_("::"):
            continue
        pkg, item = toks[k + 1].text, toks[k + 3].text
        form = f"import {pkg}::{item}"
        if not in_module:
            if notes is not None:
                notes.append(f"{f.rel}:{tok.line}: S17 note: `{form}` at the top of the file "
                             "is no finding (yosys reads it and resolves values through it, "
                             f"not a type: write types as `{pkg}::<type>`)")
            continue
        v(tok.line, "S17", f"`{form}`: name the package's items where they are used, "
                           f"`{pkg}::<name>` (`input {pkg}::job_t job`, `{pkg}::IDLE`), and "
                           f"import nothing; reason: {IMPORT_REASON} (revisited when the "
                           "browser draws state machines under slang)")


def _magic(tok: Tok) -> int | None:
    if tok.kind != "num":
        return None
    width, value = number_value(tok)
    if width is not None:
        return width if width not in ALLOWED_LITERALS else None
    if re.fullmatch(r"[0-9_]+", tok.text) and value is not None and value not in ALLOWED_LITERALS:
        return value
    return None


def _check_magic(f: SvFile, mod: Module, v) -> None:
    flagged: set[int] = set()
    for d in mod.decls:
        for t in d.dims:
            num = _magic(t) if t.kind == "num" and "'" not in t.text else None
            if num is not None and t.line not in flagged:
                flagged.add(t.line)
                v(t.line, "S8", f"literal {num} in the size of `{d.name}`; take sizes from "
                                "params.svh or a commented localparam")
    for p in mod.ports:
        for t in svlex.bracket_contents(p.type_tokens):
            num = _magic(t) if "'" not in t.text else None
            if num is not None and t.line not in flagged:
                flagged.add(t.line)
                v(t.line, "S8", f"literal {num} in the width of port `{p.name}`; take widths "
                                "from params.svh")
    # assigns, generate conditions, instances, and the statements of every process
    # (declarations inside a process left out by the outline)
    streams: list[list[Tok]] = [*mod.expr_tokens, *(p.tokens for p in mod.processes)]
    for toks in streams:
        for t in toks:
            num = _magic(t)
            if num is not None and t.line not in flagged:
                flagged.add(t.line)
                v(t.line, "S8", f"magic number {t.text}; name it (params.svh or a commented "
                                "localparam)")
    _check_param_comments(f, mod, v)


def _check_param_comments(f: SvFile, mod: Module, v) -> None:
    comment_lines: set[int] = set()
    standalone: set[int] = set()
    for c in f.lexed.comments:
        span = set(range(c.line, c.end_line + 1))
        comment_lines |= span
        if c.standalone:
            standalone |= span
    commented_lines: set[int] = set()
    for p in sorted(mod.params, key=lambda p: p.first_line):
        span = set(range(p.first_line, p.last_line + 1))
        ok = bool(span & comment_lines) or (p.first_line - 1) in standalone or (
            (p.first_line - 1) in commented_lines or p.first_line in commented_lines
        )
        if p.in_header and len(p.value) == 1 and p.value[0].kind == "macro":
            ok = True  # a parameter defaulting to a params.svh macro documents itself
        if ok:
            commented_lines |= span
        else:
            kind = "localparam" if p.local else "parameter"
            v(p.line, "S8", f"{kind} `{p.name}` has no comment saying what it is")


# -- rules on Verilator's tree (S1, S3-S7, S9, S10) ---------------------------------------------
#
# The statements, declarations and instances come from Verilator's tree after linking
# (vtree.py): every name resolved to its declaration, types followed through typedefs and
# packages, generate blocks and their contents as written. The source text quoted in a
# message is cut from the file at the node's location.

TREE_RULES = ("S1", "S3", "S4", "S5", "S6", "S7", "S9", "S10")
Node = vtree.Node
kid, kids = vtree.kid, vtree.kids


@dataclass
class St:
    """A procedural statement of the tree, blocks flattened, a ``for`` loop as one item."""

    kind: str  # assign, if, case, loop, decl, other
    line: int
    node: Node
    op: str = ""  # "<=" or "="
    lhs: Node | None = None
    rhs: Node | None = None
    cond: Node | None = None
    then: list[St] = field(default_factory=list)  # if-then, loop body
    els: list[St] | None = None  # None: no else
    arms: list[list[St]] = field(default_factory=list)  # case items
    var: str | None = None  # loop variable
    qual: str = ""  # loop: for / while


def statements(nodes: list[Node]) -> list[St]:
    out: list[St] = []
    for n in nodes:
        typ, at = n.get("type"), vtree.line(n)
        if typ == "BEGIN":
            out += statements(kids(n, "stmtsp"))
        elif typ == "VAR":
            if not n.get("isUsedLoopIdx"):
                out.append(St("decl", at, n))
        elif typ in ("ASSIGN", "ASSIGNDLY"):
            out.append(St("assign", at, n, "<=" if typ == "ASSIGNDLY" else "=",
                          kid(n, "lhsp"), kid(n, "rhsp")))
        elif typ == "IF":
            els = kids(n, "elsesp")
            out.append(St("if", at, n, cond=kid(n, "condp"), then=statements(kids(n, "thensp")),
                          els=statements(els) if els else None))
        elif typ == "CASE":
            out.append(St("case", at, n, cond=kid(n, "exprp"),
                          arms=[statements(kids(i, "stmtsp")) for i in kids(n, "itemsp")]))
        elif typ == "LOOP":
            body = kids(n, "stmtsp")
            test = next((b for b in body if b.get("type") == "LOOPTEST"), None)
            var = next((r.get("name") for r in vtree.walk(kid(test, "condp"))
                        if r.get("type") == "VARREF"), None) if test else None
            rest = [b for b in body if b.get("type") != "LOOPTEST"]
            while rest and rest[-1].get("type") == "ASSIGN" and target_names(
                    kid(rest[-1], "lhsp")) == [var]:
                rest.pop()  # the increment
            qual = "while"
            if out and out[-1].kind == "assign" and target_names(out[-1].lhs) == [var]:
                out.pop()  # the initialisation: a for loop
                qual = "for"
            out.append(St("loop", at, n, then=statements(rest), var=var, qual=qual))
        else:
            out.append(St("other", at, n))
    return out


def walk_st(items: list[St]):
    for s in items:
        yield s
        yield from walk_st(s.then)
        yield from walk_st(s.els or [])
        for arm in s.arms:
            yield from walk_st(arm)


def target_names(n: Node | None) -> list[str]:
    """Base names an assignment target writes: ``a``, ``a[i]``, ``{a, b}``, ``a.f``."""
    if n is None:
        return []
    typ = n.get("type")
    if typ in ("VARREF", "VARXREF"):
        return [n.get("name", "")]
    if typ == "CONCAT":
        return target_names(kid(n, "lhsp")) + target_names(kid(n, "rhsp"))
    if typ in ("SELBIT", "SELEXTRACT", "SELPLUS", "SELMINUS", "MEMBERSEL", "ARRAYSEL", "SEL"):
        return target_names(kid(n, "fromp"))[:1]
    return []


def _refs(n: Node | None) -> list[Node]:
    """The variable references under ``n``, in source order."""
    refs = [r for r in vtree.walk(n) if r.get("type") == "VARREF"] if n else []
    return sorted(refs, key=lambda r: (vtree.extent(r) or (0, 0, 0, 0))[:2])


def _cut(f: SvFile, l1: int, c1: int, l2: int, c2: int) -> str:
    lines = f.source
    if not 0 < l1 <= l2 <= len(lines):
        return "?"
    if l1 == l2:
        return lines[l1 - 1][c1 - 1:c2 - 1]
    return " ".join([lines[l1 - 1][c1 - 1:], *lines[l1:l2 - 1], lines[l2 - 1][:c2 - 1]])


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 60 else text[:57] + "..."


def _src(f: SvFile, n: Node | None) -> str:
    """The source text of an expression, shortened: its nodes' extent, closing brackets
    (which are no nodes) added back."""
    ext = vtree.extent(n) if n else None
    if ext is None:
        return "?"
    l1, c1, l2, c2 = ext
    text = _cut(f, l1, c1, l2, c2)
    rest = f.source[l2 - 1][c2 - 1:] if 0 < l2 <= len(f.source) else ""
    for close, opn in (("]", "["), (")", "("), ("}", "{")):
        while text.count(opn) > text.count(close) and rest.lstrip().startswith(close):
            rest = rest.lstrip()
            text, rest = text + close, rest[1:]
    return _short(text)


def _sides(f: SvFile, s: St) -> tuple[str, str]:
    """(target, value) of an assignment as written: from the target to the operator, and
    from the operator to the ``;`` (a macro's expansion has no columns of its own)."""
    op, lhs = vtree.extent(s.node), vtree.extent(s.lhs) if s.lhs else None
    loc = vtree._loc(s.node)
    if op is None or lhs is None or loc is None:
        return _src(f, s.lhs), _src(f, s.rhs)
    target = _cut(f, lhs[0], lhs[1], loc[1], loc[2])
    line = f.source[loc[3] - 1] if 0 < loc[3] <= len(f.source) else ""
    value = line[loc[4] - 1:]
    value = value[:value.index(";")] if ";" in value else value
    return _short(target), _short(value)


_ZERO = re.compile(r"^(?:\?\d+\?|\d*)'s?[bodh]0+$|^'0$", re.IGNORECASE)


def _tree_reset_cond(c: Node | None) -> tuple[str, bool] | None:
    """(signal, active_low) when ``c`` is a reset test."""
    if c is None:
        return None

    def reset_name(n: Node | None) -> str | None:
        name = n.get("name", "") if n and n.get("type") == "VARREF" else ""
        return name if name and (name.endswith("_n") or RESETISH.search(name)) else None

    typ = c.get("type")
    if typ in ("LOGNOT", "NOT"):
        name = reset_name(kid(c, "lhsp"))
        return (name, True) if name else None
    if typ in ("EQ", "EQCASE"):
        name, rhs = reset_name(kid(c, "lhsp")), kid(c, "rhsp")
        if name and rhs is not None and rhs.get("type") == "CONST" and _ZERO.match(
                rhs.get("name", "").replace("_", "")):
            return name, True
        return None
    if typ == "VARREF" and RESETISH.search(c.get("name", "")):
        return c["name"], False  # `if (rst_n)` tests the signal high: active-high
    return None


def _tree_plain(n: Node | None, loopvars: set[str]) -> bool:
    """``name``, ``name.field`` or ``name[loopvar]``."""
    typ = n.get("type") if n else None
    if typ in ("VARREF", "VARXREF"):  # a name, or a hierarchical one (g_blk.v)
        return True
    if typ == "MEMBERSEL":
        return _tree_plain(kid(n, "fromp"), loopvars)
    if typ == "SELBIT":
        bit = kid(n, "bitp")
        return (_tree_plain(kid(n, "fromp"), loopvars) and bit is not None
                and bit.get("type") == "VARREF" and bit.get("name") in loopvars)
    return False


# Named values (S3, v1.3): the nodes that only rewire bits. A select at a constant is a
# slice; a select at a signal is a read of storage, accepted where the base is storage.
_MOVE_NODES = {"CONCAT", "REPLICATE", "SELBIT", "SELEXTRACT", "SELPLUS", "SELMINUS",
               "MEMBERSEL", "SHIFTL", "SHIFTR", "SHIFTRS", "CASTPARSE", "CAST", "CASTSIZE",
               "SIGNED", "UNSIGNED", "PATTERN", "PATMEMBER"}
_SELECTS = ("SELBIT", "SELEXTRACT", "SELPLUS", "SELMINUS")


def _pkg_ref(r: Node) -> bool:
    """A reference into a package (``pkg::NAME``): the package's parameters are constants."""
    return r.get("classOrPackagep") not in (None, "", "UNLINKED")


def _tree_const_expr(n: Node | None, loopvars: set[str], consts: set[str]) -> bool:
    """An elaboration-time constant: literals, parameters (a package's too), genvars and
    loop variables under any operators (``W-2``, ``i-1``, ``$clog2(N)``)."""
    if n is None:
        return False
    for r in vtree.walk(n, stop=("ATTROF",)):
        typ = r.get("type")
        if typ == "VARXREF" or (typ == "VARREF" and r.get("name") not in loopvars | consts
                                and not _pkg_ref(r)):
            return False
    return True


def _select_indices(n: Node) -> list[Node]:
    """The index expressions of one select node (``[i]``, ``[a:b]``, ``[b+:w]``)."""
    keys = {"SELBIT": ("bitp",), "SELEXTRACT": ("leftp", "rightp"),
            "SELPLUS": ("bitp", "widthp"), "SELMINUS": ("bitp", "widthp")}.get(n.get("type"), ())
    return [kid(n, k) for k in keys if kid(n, k) is not None]


def _select_chain(n: Node | None) -> tuple[Node | None, list[Node]]:
    """(the variable, every index expression) of ``x``, ``x[i][j]``, ``x[a][7:0]``,
    ``x.f``; (None, []) when ``n`` is no select chain on a name."""
    idx: list[Node] = []
    while n is not None and n.get("type") in (*_SELECTS, "MEMBERSEL"):
        idx += _select_indices(n)
        n = kid(n, "fromp")
    if n is None or n.get("type") not in ("VARREF", "VARXREF"):
        return None, []
    return n, idx


def _tree_move(n: Node | None, loopvars: set[str], consts: set[str],
               reads: Callable[[Node], bool] | None = None) -> bool:
    """A named value: names, constant selects and fields of them, concatenations (with
    literal parts), replications, shifts by a constant, size and sign casts, struct
    literals; no arithmetic or logic operator. A select at a signal index is accepted only
    where ``reads`` accepts it (a read of storage)."""
    if n is None:
        return False
    typ = n.get("type")
    if typ in ("VARREF", "VARXREF", "CONST", "ENUMITEMREF"):
        return True
    if typ == "UNLINKEDREF":  # a name in a generate-block array, `g_l[LV].q`
        return all(r.get("type") != "VARREF" or r.get("name") in loopvars | consts
                   for r in vtree.walk(n))
    if typ not in _MOVE_NODES:
        return False
    if typ in _SELECTS:
        if all(_tree_const_expr(i, loopvars, consts) for i in _select_indices(n)):
            return _tree_move(kid(n, "fromp"), loopvars, consts, reads)
        return reads is not None and reads(n)
    if typ == "MEMBERSEL":
        return _tree_move(kid(n, "fromp"), loopvars, consts, reads)
    if typ == "REPLICATE":
        return _tree_move(kid(n, "srcp"), loopvars, consts, reads) and _tree_const_expr(
            kid(n, "countp"), loopvars, consts)
    if typ in ("SHIFTL", "SHIFTR", "SHIFTRS"):
        return _tree_move(kid(n, "lhsp"), loopvars, consts, reads) and _tree_const_expr(
            kid(n, "rhsp"), loopvars, consts)
    if typ in ("CASTPARSE", "CAST", "CASTSIZE", "SIGNED", "UNSIGNED"):
        return _tree_move(kid(n, "lhsp") or kid(n, "fromp"), loopvars, consts, reads)
    if typ == "CONCAT":
        parts = [kid(n, "lhsp"), kid(n, "rhsp")]
    elif typ == "PATTERN":
        parts = kids(n, "itemsp")
    else:  # PATMEMBER: the member's value; its key (`hi:`, `default:`) is no expression
        parts = kids(n, "lhssp")
    return bool(parts) and all(_tree_move(i, loopvars, consts, reads) for i in parts)


def _tree_condition(n: Node | None, loopvars: set[str], consts: set[str]) -> bool:
    """S3: a condition of a clocked block is a name, its negation, one bit of a signal at a
    constant index (``be[b]`` in a byte-enable loop), a field, or a constant."""
    if n is not None and n.get("type") in ("LOGNOT", "NOT"):
        n = kid(n, "lhsp")
    if n is None:
        return False
    if _tree_const_expr(n, loopvars, consts):
        return True
    typ = n.get("type")
    if typ in ("VARREF", "VARXREF"):
        return True
    if typ == "UNLINKEDREF":
        return _tree_move(n, loopvars, consts)
    if typ in ("SELBIT", "MEMBERSEL"):  # one bit, or a field, at constant selects
        base, idx = _select_chain(n)
        return base is not None and all(_tree_const_expr(i, loopvars, consts) for i in idx)
    return False


def _same_text(f: SvFile, a: Node | None, b: Node | None) -> bool:
    return a is not None and b is not None and \
        "".join(_src(f, a).split()) == "".join(_src(f, b).split())


def _tree_counter_step(t: _TreeCtx, s: St, loopvars: set[str]) -> bool:
    """A counter's step: ``x <= x + C`` / ``x <= x - C`` (``C + x`` too), C a constant."""
    rhs = s.rhs
    if rhs is None or rhs.get("type") not in ("ADD", "SUB"):
        return False
    a, b = kid(rhs, "lhsp"), kid(rhs, "rhsp")
    pairs = [(a, b)] + ([(b, a)] if rhs.get("type") == "ADD" else [])
    def counter(x: Node | None) -> bool:  # a name, a field or a constant slice of one
        base, idx = _select_chain(x)
        return _tree_plain(x, loopvars) or (base is not None and all(
            _tree_const_expr(i, loopvars, t.consts) for i in idx))

    return any(counter(x) and _same_text(t.f, x, s.lhs)
               and _tree_const_expr(c, loopvars, t.consts) for x, c in pairs)


def _tree_storage_read(t: _TreeCtx, n: Node, loopvars: set[str]) -> bool:
    """A word of storage read at a named address: ``mem[addr]``, ``mem[addr][7:0]``, of
    storage (a variable the module writes at an address, a table of flags too), of an array
    of words a clocked block registers (packed or unpacked), or of a constant table (a
    ROM). An input port or an array driven by assigns is not storage: selecting a word of it
    is a multiplexer. The address is a named value itself."""
    base, idx = _select_chain(n)
    if base is None:
        return False
    name = base.get("name")
    if not (name in t.consts or _pkg_ref(base) or name in t.storage
            or (name in t.arrays and name in t.registered)):
        return False
    return all(_tree_address(i, loopvars, t.consts) for i in idx)


def _tree_address(n: Node, loopvars: set[str], consts: set[str]) -> bool:
    """An index of storage: an elaboration-time constant (a byte lane ``8*b`` in a loop)
    or a named value (``waddr``, ``waddr[AW-1:0]``, ``{bank, row}``); an index that
    computes from a signal (``raddr + 1``, ``lane*B``) gets a name first."""
    return _tree_const_expr(n, loopvars, consts) or _tree_move(n, loopvars, consts)


def _tree_value_ok(t: _TreeCtx, s: St, loopvars: set[str]) -> bool:
    """S3: the value a clocked block loads is named: a signal, a constant, a slice or
    concatenation of those, a word of storage, or a counter's step by a constant."""
    if _tree_move(s.rhs, loopvars, t.consts, lambda n: _tree_storage_read(t, n, loopvars)):
        return True
    return _tree_counter_step(t, s, loopvars)


def _tree_target(t: _TreeCtx, n: Node | None, loopvars: set[str]) -> str:
    """What an assignment target of a clocked block is: ``reg`` (a name, a constant slice
    or field of one, a concatenation of those), ``storage`` (a word of storage at a named
    address, also a constant slice of the word: a byte lane), ``address`` (a word at a
    computed address), ``concat`` (a storage word inside a concatenation) or ``bad``."""
    if n is None:
        return "bad"
    if n.get("type") == "REPLICATE":  # the parser's wrapper of a concatenation target
        return _tree_target(t, kid(n, "srcp"), loopvars)
    if n.get("type") == "CONCAT":
        parts = [_tree_target(t, kid(n, k), loopvars) for k in ("lhsp", "rhsp")]
        if any(p in ("storage", "address", "concat") for p in parts):
            return "concat"
        return "reg" if all(p == "reg" for p in parts) else "bad"
    base, idx = _select_chain(n)
    if base is None:
        return "bad"
    if all(_tree_const_expr(i, loopvars, t.consts) for i in idx):
        return "reg"
    return "storage" if all(_tree_address(i, loopvars, t.consts) for i in idx) else "address"


def _tree_describe(s: St) -> str:
    if s.kind == "if":
        return "`if/else` (a multiplexer)" if s.els is not None else "`if` on an expression"
    if s.kind == "case":
        return "`case` statement"
    if s.kind == "loop":
        return f"`{s.qual}` loop"
    if s.kind == "decl":
        return "declaration"
    return "statement"


HINT = ("; a clocked block loads registers from named values under named conditions: "
        "compute it in always_comb or an assign and load the name")


@dataclass
class _TreeCtx:
    f: SvFile
    mod: vtree.Module
    v: Callable[[int, str, str], None]
    signals: set[str] = field(default_factory=set)
    consts: set[str] = field(default_factory=set)
    hint: str = HINT
    arrays: set[str] = field(default_factory=set)  # arrays of words, packed or unpacked
    storage: dict[str, int] = field(default_factory=dict)  # written at an address: line
    reset: set[str] = field(default_factory=set)  # names a reset branch assigns
    notes: list[str] = field(default_factory=list)  # the run's notes (Ctx.notes)
    registered: set[str] = field(default_factory=set)  # names an always_ff assigns


def check_tree(f: SvFile, mods: list[vtree.Module], ctx: Ctx, final: vtree.TreeIndex | None,
               v: Callable[[int, str, str], None]) -> None:
    """S1, S3-S7, S9 and S10 on the modules Verilator found in ``f``."""
    if len(mods) > 1:
        for m in mods[1:]:
            v(m.line, "S1", f"second module `{m.name}` in one file (one module per file)")
    if mods and mods[0].name != f.path.stem:
        v(mods[0].line, "S1", f"module `{mods[0].name}` lives in {f.path.name}; the file stem "
                              "must equal the module name")
    for mod in mods:
        t = _TreeCtx(f, mod, v, mod.signals - mod.constants, mod.constants)
        t.notes = ctx.notes
        t.arrays = {var.name for var in mod.vars if _word_array(var.node, final, mod.name)}
        _tree_storage_scan(t)
        t.registered = {n for p in mod.always("always_ff")
                        for st in walk_st(statements(kids(p, "stmtsp"))) if st.kind == "assign"
                        for n in target_names(st.lhs)}
        regs: dict[str, int] = {}
        for p in mod.processes:
            typ, kw, at = p.get("type"), p.get("keyword"), vtree.line(p)
            body = statements(kids(p, "stmtsp"))
            if typ in ("INITIAL", "FINAL") and not all(
                    b.get("type") == "ELABDISPLAY" for b in kids(p, "stmtsp")):
                v(at, "S3", f"`{typ.lower()}` block in synthesizable code")
            elif typ in ("INITIAL", "FINAL"):
                continue  # an elaboration-time $error / $fatal in a generate block
            elif kw == "always":
                v(at, "S3", "`always` block; use `always_comb` or `always_ff`")
            elif kw == "always_latch":
                v(at, "S3", "`always_latch`: latches are not allowed")
            elif kw == "always_ff":
                _tree_sensitivity(t, p, at)
                _tree_clocked(t, body, set(), top=True)
                _tree_one_write(t, body, set())
                for s in walk_st(body):
                    if s.kind == "assign":
                        for name in target_names(s.lhs):
                            regs.setdefault(name, s.line)
            elif kw == "always_comb":
                for s in walk_st(body):
                    if s.kind == "assign" and s.op == "<=":
                        v(s.line, "S3", "nonblocking `<=` in always_comb; use `=`")
        _tree_naming(t, regs)
        for port in mod.ports:
            if STREAM_BAD.search(port.name):
                v(port.line, "S6", f"port `{port.name}`: streams use <name>_valid / <name>_ready")
        _tree_fsm(t)
        for cell in mod.cells:
            if VENDOR_PRIMITIVE.match(cell.module):
                v(_cell_line(f, cell), "S9", f"vendor primitive or IP `{cell.module}`; use the "
                                             "harness library (asp_ram_sdp, asp_fifo), a "
                                             "memory module of the study's own, or plain logic")
        _tree_storage(t, final, ctx)
        om = next((m for m in f.modules if m.name == mod.name), None)
        if om is not None:
            _check_size(f, om, mod, ctx, v)
        if not mod.dead:
            _check_responsibility(f, mod, om, ctx, v)


def stream_count(f: SvFile, om: Module | None) -> int:
    """``[stream]`` groups of the header, else ``<p>valid`` / ``<p>ready`` port pairs."""
    tag = hdrs.parse_interfaces(f.header.value("Interfaces"))
    if tag.style != "free" and tag.groups:
        return sum(1 for g in tag.groups if g.kind == "stream")
    names = {p.name for p in om.ports} if om is not None else set()
    return sum(1 for n in names if n.endswith("valid") and n[:-5] + "ready" in names)


def measures(f: SvFile, mod: vtree.Module) -> resp.Measures:
    """S16's measures of one module of Verilator's tree (:mod:`.responsibility`)."""
    om = next((m for m in f.modules if m.name == mod.name), None)
    return resp.measure(mod, f.header.text, stream_count(f, om))


def _check_responsibility(f: SvFile, mod: vtree.Module, om: Module | None, ctx: Ctx,
                          v) -> None:
    """S16, advisory: a module showing several signs of more than one job."""
    m = resp.measure(mod, f.header.text, stream_count(f, om))
    signs = m.signs(ctx.responsibility)
    if len(signs) >= ctx.responsibility_signs:
        v(mod.line, "S16", resp.message(m, signs, ctx.responsibility))


def _tree_sensitivity(t: _TreeCtx, p: Node, at: int) -> None:
    for item in kids(kid(p, "sentreep"), "sensesp"):
        edge, ref = item.get("edgeType"), kid(item, "sensp")
        name = _src(t.f, ref) if ref else ""
        if edge == "POS" and name != "clk":
            t.v(at, "S5", f"clocked on `{name}`; the clock is `clk`")
        if edge == "NEG" and name == "rst_n":
            t.v(at, "S5", "asynchronous reset `negedge rst_n`; reset is synchronous only: "
                          "`always_ff @(posedge clk)` with `if (!rst_n)` inside (the ASAP7 "
                          "flow maps only synchronous-reset flops)")
        elif edge == "NEG":
            t.v(at, "S5", f"`negedge {name}`; always_ff is clocked on `posedge clk` only")


def _is_reset(c: Node | None) -> tuple[str, bool] | None:
    """A reset test (a name that is a reset by S5's list), as (signal, active_low)."""
    rc = _tree_reset_cond(c)
    return rc if rc is not None and RESET_NAME.match(rc[0]) else None


def _tree_clocked(t: _TreeCtx, items: list[St], loopvars: set[str], top: bool) -> None:
    """S3 (v1.3): a clocked block says when each register loads and from which named
    value. Its statements are register loads, ``if`` / ``else if`` chains of named
    conditions (nested too) and ``for`` loops of those; a reset is the first condition of
    a chain at the top of the block, and its branch loads constants."""
    for s in items:
        if s.kind == "assign":  # a blocking `=` is Verilator's BLKSEQ (S11)
            _tree_load(t, s, loopvars)
        elif s.kind == "if":
            rc = _is_reset(s.cond)
            if rc is not None and not top and rc[0] != "rst_n":
                rc = None  # a named condition (a soft reset, a clear) deeper in a chain
            if rc is not None:
                if not top:
                    t.v(s.line, "S3", f"reset test `{_src(t.f, s.cond)}` inside a chain; the "
                                      "reset is the first condition, at the top of the block")
                elif rc[0] == "rst_n" and not rc[1]:
                    t.v(s.line, "S5", f"reset test `{_src(t.f, s.cond)}` is active high; the "
                                      "reset is active low: `if (!rst_n)`")
                elif rc[0] != "rst_n" or not rc[1]:
                    t.v(s.line, "S5", f"reset is `{_src(t.f, s.cond)}`; use active-low `rst_n`")
                _tree_reset_branch(t, s.then, loopvars)
                _tree_clocked(t, s.els or [], loopvars, top=False)
                continue
            if not _tree_condition(s.cond, loopvars, t.consts):
                t.v(s.line, "S3", f"condition `{_src(t.f, s.cond)}` in always_ff is an "
                                  "expression; name it (an assign in front) and test the name")
            _tree_clocked(t, s.then, loopvars, top=False)
            _tree_clocked(t, s.els or [], loopvars, top=False)
        elif s.kind == "loop" and s.qual == "for":
            _tree_clocked(t, s.then, loopvars | ({s.var} if s.var else set()), top=False)
        elif s.kind == "case":
            t.v(s.line, "S3", "`case` statement inside always_ff selects a value; select it in "
                              "always_comb and load the name, or write the conditions as an "
                              "`if` / `else if` chain of names")
        else:
            t.v(s.line, "S3", f"{_tree_describe(s)} inside always_ff" + t.hint)


def _tree_load(t: _TreeCtx, s: St, loopvars: set[str]) -> None:
    lhs, rhs = _sides(t.f, s)
    kind = _tree_target(t, s.lhs, loopvars)
    if kind == "bad":
        t.v(s.line, "S3", f"register target `{lhs}` is not a name, a constant slice of one or "
                          "a word of storage at a named address" + t.hint)
    elif kind == "address":
        t.v(s.line, "S3", f"`{lhs} <= ...` writes storage at a computed address; name the "
                          "address in front (an assign) and write `x[name]`")
    elif kind == "concat":
        t.v(s.line, "S3", f"`{lhs} <= ...` writes a word of storage inside a concatenation; "
                          "write each word of storage on its own")
    elif not _tree_value_ok(t, s, loopvars):
        t.v(s.line, "S3", f"logic in always_ff: `{lhs} <= {rhs}`" + t.hint)


def _tree_reset_branch(t: _TreeCtx, items: list[St], loopvars: set[str]) -> None:
    for s in items:
        # a blocking `=` here is Verilator's BLKSEQ (S11), not checked twice
        if s.kind == "assign" and _tree_target(t, s.lhs, loopvars) == "reg":
            used = [r.get("name") for r in _refs(s.rhs) if r.get("name") in t.signals]
            if used:
                t.v(s.line, "S3", f"reset value of `{_sides(t.f, s)[0]}` depends on signal "
                                  f"`{used[0]}`; reset to a constant")
        elif s.kind == "loop" and s.qual == "for":
            _tree_reset_branch(t, s.then, loopvars | ({s.var} if s.var else set()))
        else:
            t.v(s.line, "S3", f"{_tree_describe(s)} in the reset branch of always_ff; reset "
                              "assignments only")


# -- S3: one assignment per register per path -------------------------------------------------


@dataclass(frozen=True)
class _Write:
    base: str
    cls: str  # "": the whole variable; "c": a constant select; "*": at a loop index;
    #           "#": at a signal (an address)
    text: str
    line: int


def _write_keys(t: _TreeCtx, n: Node | None, loopvars: set[str], line: int) -> list[_Write]:
    if n is None:
        return []
    if n.get("type") == "REPLICATE":
        return _write_keys(t, kid(n, "srcp"), loopvars, line)
    if n.get("type") == "CONCAT":
        return (_write_keys(t, kid(n, "lhsp"), loopvars, line)
                + _write_keys(t, kid(n, "rhsp"), loopvars, line))
    base, idx = _select_chain(n)
    if base is None:
        return []
    text = "".join(_src(t.f, n).split())
    if n is base:
        cls = ""
    elif any(not _tree_const_expr(i, loopvars, t.consts) for i in idx):
        cls = "#"
    elif any(not _tree_const_expr(i, set(), t.consts) for i in idx):
        cls = "*"
    else:
        cls = "c"
    return [_Write(base.get("name", ""), cls, text, line)]


def _overlap(a: _Write, b: _Write) -> bool:
    """Two writes may hit the same bits in one cycle: the same variable, and one of them
    whole, or at an address, or both at the same select (a write at a loop index and one
    at a constant, or two at different constant selects, are taken as apart)."""
    return a.base == b.base and ("" in (a.cls, b.cls) or "#" in (a.cls, b.cls)
                                 or a.text == b.text)


def _tree_one_write(t: _TreeCtx, items: list[St], loopvars: set[str]) -> list[_Write]:
    """S3: no two statements of one path write the same register: with two separate `if`s
    the later write wins, which the reader does not see. Branches of one `if` are apart.
    Returns the writes the statements may make."""
    seen: list[_Write] = []
    for s in items:
        if s.kind == "assign":
            mine = _write_keys(t, s.lhs, loopvars, s.line)
        elif s.kind == "if":
            mine = _tree_one_write(t, s.then, loopvars) + _tree_one_write(t, s.els or [],
                                                                          loopvars)
        elif s.kind == "loop":
            mine = _tree_one_write(t, s.then, loopvars | ({s.var} if s.var else set()))
        elif s.kind == "case":
            mine = [w for arm in s.arms for w in _tree_one_write(t, arm, loopvars)]
        else:
            mine = []
        for w in mine:
            first = next((a for a in seen if _overlap(a, w)), None)
            if first is not None:
                t.v(w.line, "S3", f"`{w.text}` is written again on the same path (line "
                                  f"{first.line} writes `{first.text}`); the later write wins "
                                  "unseen: write the priority as `if ... else if ...`, one "
                                  "assignment per register per path")
                break
        seen += mine
    return seen


# -- S4 and S7 ---------------------------------------------------------------------------------


def _tree_naming(t: _TreeCtx, regs: dict[str, int]) -> None:
    v = t.v
    for name, line in sorted(regs.items(), key=lambda kv: kv[1]):
        if not name.endswith("_q") and name not in t.storage:
            v(line, "S4", f"register `{name}` should end in `_q`")
        if name.endswith("_d"):
            v(line, "S4", f"`{name}` is assigned in always_ff; `_d` names a next-state signal")
    for p in t.mod.always("always_ff"):
        for s in walk_st(statements(kids(p, "stmtsp"))):
            if s.kind != "assign":
                continue
            lhs_parts, rhs_parts = _concat_names(s.lhs), _concat_names(s.rhs)
            if not (lhs_parts and rhs_parts and len(lhs_parts) == len(rhs_parts)):
                lhs_parts, rhs_parts = target_names(s.lhs)[:1], _concat_names(s.rhs) or [""]
                rhs_parts = rhs_parts[:1] if len(rhs_parts) == 1 else [""]
            for lq, rd in zip(lhs_parts, rhs_parts, strict=False):
                if rd.endswith("_d") and lq.endswith("_q") and lq[:-2] != rd[:-2]:
                    v(s.line, "S4", f"`{lq} <= {rd}`: the next state of `{lq}` is "
                                    f"`{lq[:-2]}_d`")
                    break
    comb: list[tuple[str, int]] = []
    for kw in ("cont_assign", "always_comb"):
        for p in t.mod.always(kw):
            for s in walk_st(statements(kids(p, "stmtsp"))):
                if s.kind == "assign":
                    comb += [(n, s.line) for n in target_names(s.lhs)]
            if kw == "cont_assign":
                for a in kids(p, "stmtsp"):
                    if a.get("type") == "ASSIGNW":
                        comb += [(n, vtree.line(a)) for n in target_names(kid(a, "lhsp"))]
    seen = set()
    for name, line in comb:
        if name.endswith("_q") and name not in seen:
            seen.add(name)
            v(line, "S4", f"`{name}` is driven combinationally; `_q` names a register")


def _concat_names(n: Node | None) -> list[str] | None:
    """The plain names of ``x`` or of a concatenation ``{a, b, c}``, in order (None when a
    part is no plain name)."""
    if n is None:
        return None
    typ = n.get("type")
    if typ == "VARREF":
        return [n.get("name", "")]
    if typ == "REPLICATE":
        count = kid(n, "countp")
        if count is not None and count.get("type") == "CONST" and re.search(
                r"h0*1$", str(count.get("name", ""))):
            return _concat_names(kid(n, "srcp"))
        return None
    if typ == "CONCAT":
        a, b = _concat_names(kid(n, "lhsp")), _concat_names(kid(n, "rhsp"))
        return a + b if a is not None and b is not None else None
    return None


_COMPARE = ("EQ", "NEQ", "EQCASE", "NEQCASE", "EQWILD", "NEQWILD", "LT", "LTE", "GT", "GTE")


def _tree_fsm(t: _TreeCtx) -> None:
    selectors: set[str] = set()
    compared: set[str] = set()
    for p in t.mod.processes:
        for n in vtree.walk(p):
            if n.get("type") == "CASE":
                selectors.update(r.get("name") for r in _refs(kid(n, "exprp")))
                _tree_reverse_case(t, n)
            elif n.get("type") in ("EQ", "NEQ"):
                a, b = kid(n, "lhsp"), kid(n, "rhsp")
                for x, y in ((a, b), (b, a)):
                    if x and y and x.get("type") == "VARREF" and (
                            y.get("type") == "ENUMITEMREF"
                            or (y.get("type") == "VARREF" and y.get("name") in t.consts)):
                        compared.add(x.get("name"))
    registers = {n for p in t.mod.always("always_ff")
                 for s in walk_st(statements(kids(p, "stmtsp"))) if s.kind == "assign"
                 for n in target_names(s.lhs)}
    for var in t.mod.vars:
        if var.kind not in ("VAR", "WIRE") or not STATE_NAME.search(var.name):
            continue
        if var.name not in selectors and var.name not in compared:
            continue
        if var.name.endswith("_q") and var.name in registers:
            _tree_state_case(t, var)
        if t.mod.tree.is_enum(var.node):
            continue
        dt = kid(var.node, "childDTypep")
        while dt is not None and dt.get("type") in ("PACKARRAYDTYPE", "UNPACKARRAYDTYPE",
                                                     "BRACKETARRAYDTYPE"):
            dt = kid(dt, "childDTypep")
        if dt is not None and dt.get("type") == "BASICDTYPE":
            t.v(var.line, "S7", f"state register `{var.name}` is `{dt.get('keyword')}`; "
                                "declare a typed enum with named states")


def _tree_reverse_case(t: _TreeCtx, n: Node) -> None:
    """S7 (v1.3): a reverse case, a constant selector (``unique case (1'b1)``) whose items
    test bits of a state register, is not one ``case`` on the state register."""
    sel = kid(n, "exprp")
    if sel is None or not _tree_const_expr(sel, set(), t.consts):
        return
    for item in kids(n, "itemsp"):
        names = {r.get("name") for c in kids(item, "condsp") for r in _refs(c)}
        state = sorted(x for x in names if x and STATE_NAME.search(x))
        if state:
            t.v(vtree.line(n), "S7", f"a reverse case `case ({_src(t.f, sel)})` over the bits of "
                                     f"`{state[0]}`; a state machine is one `case "
                                     f"({state[0]})` over an enum (one-hot codes and "
                                     "`fsm_encoding` with a reason if wanted)")
            return


def _tree_state_case(t: _TreeCtx, var: vtree.Var) -> None:
    """S7 (v1.3): a state machine is a register ``x_q`` loaded from ``x_d`` (and reset),
    and ``x_d`` is set in an always_comb holding one ``case (x_q)`` (``unique`` and a
    ``default`` arm are notes until round 2), and no ``if`` of that block tests ``x_q``
    (a decoded output, ``busy = state_q != IDLE``, is no test)."""
    q = var.name
    d = q[:-2] + "_d"
    for p in t.mod.always("always_ff"):
        body = statements(kids(p, "stmtsp"))
        resets = {id(r) for s in body if s.kind == "if" and _is_reset(s.cond)
                  for r in walk_st(s.then)}
        for s in walk_st(body):
            if s.kind != "assign" or q not in target_names(s.lhs) or id(s) in resets:
                continue
            if not (s.rhs is not None and s.rhs.get("type") == "VARREF"
                    and s.rhs.get("name") == d):
                t.v(s.line, "S7", f"state register `{q}` is loaded with `{_sides(t.f, s)[1]}`"
                                  f"; load it from `{d}` only, set in one `case ({q})` "
                                  "in always_comb")
    blocks = [p for p in t.mod.always("always_comb")
              if any(s.kind == "assign" and d in target_names(s.lhs)
                     for s in walk_st(statements(kids(p, "stmtsp"))))]
    if not blocks:
        if any(d == v.name for v in t.mod.vars):
            t.v(var.line, "S7", f"the next state `{d}` of `{q}` is not set in always_comb; "
                                f"write one `case ({q})` there")
        return
    for p in blocks:
        at = vtree.line(p)
        cases = [n for n in vtree.walk(p) if n.get("type") == "CASE"
                 and (kid(n, "exprp") or {}).get("type") == "VARREF"
                 and kid(n, "exprp").get("name") == q]
        if len(cases) != 1:
            t.v(at, "S7", f"the block that sets `{d}` holds {len(cases)} `case ({q})`; a state "
                          f"machine is one `case ({q})` with an item per state")
        else:
            c = cases[0]
            # the two keywords are notes (v1.3 S7; round 2, v1.4, deferred them)
            missing = ([] if c.get("unique") else ["`unique`"]) + (
                [] if any(not kids(i, "condsp") for i in kids(c, "itemsp"))
                else ["`default` arm"])
            if missing:
                t.notes.append(f"{t.f.rel}:{vtree.line(c)}: S7 note: `case ({q})` has no "
                               + " and no ".join(missing) + "; write `unique case` with a "
                               "`default` arm that returns to the reset state (a note: "
                               "round 2 left the two keywords as notes; deferred)")
        for i in vtree.walk(p):
            cond = kid(i, "condp") if i.get("type") == "IF" else None
            if cond is not None and any(n.get("type") == "VARREF" and n.get("name") == q
                                        for n in vtree.walk(cond)):
                t.v(vtree.line(i), "S7", f"`if ({_src(t.f, cond)})` tests the state in the "
                                         f"block that sets `{d}`; what a state does goes in "
                                         f"its item of `case ({q})`")
                break


# -- S9: storage, memories and register banks ----------------------------------------------------


def _final_var(final: vtree.TreeIndex | None, module: str, name: str) -> Node | None:
    if final is None:
        return None
    mod = next((m for m in kids(final.root, "modulesp") if m.get("type") == "MODULE"
                and (m.get("origName") or m.get("name")) == module), None)
    return next((n for n in vtree.walk(mod, stop=("ALWAYS", "FUNC", "TASK"))
                 if n.get("type") == "VAR" and (n.get("origName") or n.get("name")) == name),
                None) if mod else None


_KEYWORD_BITS = {"int": 32, "integer": 32, "shortint": 16, "longint": 64, "byte": 8,
                 "bit": 1, "logic": 1, "reg": 1}


def _dtype_bits(final: vtree.TreeIndex, dt: Node | None, depth: int = 0) -> int | None:
    """Bits of a final-tree data type: arrays (packed and unpacked), structs, enums,
    typedefs, basic types with their range."""
    if dt is None or depth > 32:
        return None
    typ = dt.get("type")
    sub = final.get(dt.get("refDTypep")) or final.get(dt.get("subDTypep")) or kid(
        dt, "childDTypep")
    if typ in ("UNPACKARRAYDTYPE", "PACKARRAYDTYPE"):
        m = re.fullmatch(r"\[(-?\d+):(-?\d+)\]", str(dt.get("declRange", "")))
        each = _dtype_bits(final, sub, depth + 1)
        return None if not m or each is None else (
            (abs(int(m.group(1)) - int(m.group(2))) + 1) * each)
    if typ == "BASICDTYPE":
        m = re.fullmatch(r"(-?\d+):(-?\d+)", str(dt.get("range", "")))
        if m:
            return abs(int(m.group(1)) - int(m.group(2))) + 1
        return _KEYWORD_BITS.get(str(dt.get("keyword", "")))
    if typ in ("STRUCTDTYPE", "UNIONDTYPE"):
        widths = [_dtype_bits(final, mm, depth + 1) for mm in kids(dt, "membersp")]
        if not widths or any(w is None for w in widths):
            return None
        return sum(widths) if typ == "STRUCTDTYPE" else max(widths)
    if typ in ("REFDTYPE", "ENUMDTYPE", "MEMBERDTYPE", "TYPEDEF"):
        return _dtype_bits(final, sub, depth + 1)
    return None


def _final_copies(final: vtree.TreeIndex | None, module: str, name: str) -> int:
    """How many variables of this name the width-resolved tree holds in the module: a
    generate loop unrolls one per iteration (1 when the tree is absent)."""
    if final is None:
        return 1
    mod = next((m for m in kids(final.root, "modulesp") if m.get("type") == "MODULE"
                and (m.get("origName") or m.get("name")) == module), None)
    n = sum(1 for v in vtree.walk(mod, stop=("ALWAYS", "FUNC", "TASK"))
            if v.get("type") == "VAR" and (v.get("origName") or v.get("name")) == name) \
        if mod else 0
    return max(n, 1)


def _in_generate_loop(t: _TreeCtx) -> set[str]:
    """Names declared inside a generate ``for`` loop of the module (link-stage tree)."""
    return {v.get("origName") or v.get("name", "") for g in vtree.walk(t.mod.node)
            if g.get("type") == "GENFOR" for v in vtree.walk(g) if v.get("type") == "VAR"}


def _decl_line(t: _TreeCtx, name: str) -> int:
    return next((v.line for v in t.mod.vars if v.name == name), 0)


def _final_bits(final: vtree.TreeIndex | None, module: str, name: str) -> int | None:
    var = _final_var(final, module, name)
    return _dtype_bits(final, final.get(var.get("dtypep"))) if var is not None else None


def _word_array(var: Node, final: vtree.TreeIndex | None, module: str) -> bool:
    """An array of words, packed (``logic [N-1:0][W-1:0] x``) or unpacked (``x[N]``); a
    vector of single bits is not one."""
    fv = _final_var(final, module, var.get("origName") or var.get("name", ""))
    if fv is not None and final is not None:
        dt = final.get(fv.get("dtypep"))
        for _ in range(16):
            if dt is None:
                return False
            if dt.get("type") in ("UNPACKARRAYDTYPE", "PACKARRAYDTYPE"):
                return True
            if dt.get("type") not in ("REFDTYPE", "TYPEDEF"):
                return False
            dt = final.get(dt.get("refDTypep")) or final.get(dt.get("subDTypep"))
        return False
    dt = kid(var, "childDTypep")
    return dt is not None and dt.get("type") in ("UNPACKARRAYDTYPE", "BRACKETARRAYDTYPE",
                                                 "PACKARRAYDTYPE")


def _addressed(n: Node | None, consts: set[str], loopvars: set[str]) -> str | None:
    """The variable a target writes at an address (an index holding a signal), also inside
    a concatenation; None when it writes none."""
    if n is None:
        return None
    if n.get("type") in ("REPLICATE", "CONCAT"):
        for k in ("srcp", "lhsp", "rhsp"):
            name = _addressed(kid(n, k), consts, loopvars)
            if name:
                return name
        return None
    base, idx = _select_chain(n)
    if base is None or all(_tree_const_expr(i, loopvars, consts) for i in idx):
        return None
    return base.get("name", "")


def _tree_storage_scan(t: _TreeCtx) -> None:
    """The module's storage (variables a clocked block writes at an address) and the names
    a reset branch assigns."""
    for p in t.mod.always("always_ff"):
        body = statements(kids(p, "stmtsp"))
        for s in walk_st(body):
            if s.kind == "if" and _is_reset(s.cond):
                t.reset.update(n for r in walk_st(s.then) if r.kind == "assign"
                               for n in target_names(r.lhs))
        for s, loopvars in _walk_loopvars(body, set()):
            if s.kind == "assign":
                name = _addressed(s.lhs, t.consts, loopvars)
                if name:
                    t.storage.setdefault(name, s.line)


def _comb_addressed(t: _TreeCtx) -> set[str]:
    """Variables combinational code writes at an address (``x_d[waddr] = wdata``)."""
    out: set[str] = set()
    for p in t.mod.always("always_comb", "cont_assign"):
        for s, loopvars in _walk_loopvars(statements(kids(p, "stmtsp")), set()):
            if s.kind == "assign":
                name = _addressed(s.lhs, t.consts, loopvars)
                if name:
                    out.add(name)
        for a in kids(p, "stmtsp"):
            if a.get("type") == "ASSIGNW":
                name = _addressed(kid(a, "lhsp"), t.consts, set())
                if name:
                    out.add(name)
    return out


def _tree_copies(t: _TreeCtx) -> list[tuple[str, int, str, str]]:
    """Arrays of words registered whole, or word by word over a loop or a generate loop,
    from another array: (array, line, its source arrays joined, the statement)."""
    out = []
    seen: set[str] = set()
    genvars = {var.name for var in t.mod.vars if var.kind == "GENVAR"}
    for p in t.mod.always("always_ff"):
        for s, loopvars in _walk_loopvars(statements(kids(p, "stmtsp")), set()):
            if s.kind != "assign" or s.op != "<=":
                continue
            name = _whole_or_by_word(s.lhs, loopvars | genvars)
            if name is None or name not in t.arrays or name in seen:
                continue
            refs = [r.get("name") for r in _refs(s.rhs)
                    if r.get("name") not in t.consts | loopvars]
            if not refs:
                continue  # a reset to a constant ('{default: '0}) is not the copy itself
            seen.add(name)
            out.append((name, s.line, ",".join(r for r in refs if r in t.arrays),
                        f"{_tree_text(s.lhs)} <= {_tree_text(s.rhs)}"))
    return out


_FOLLOWS = {"SELBIT", "ARRAYSEL", "SELEXTRACT", "SELPLUS", "SELMINUS", "MEMBERSEL"}


def _fixed_indices(t: _TreeCtx) -> set[str]:
    """Names an index may hold and still pick a fixed word: parameters, genvars and the
    variables of every procedural ``for`` loop of the module."""
    out = set(t.consts) | {v.name for v in t.mod.vars if v.kind == "GENVAR" or v.loop_index}
    for p in t.mod.processes:
        out |= {s.var for s in walk_st(statements(kids(p, "stmtsp")))
                if s.kind == "loop" and s.var}
    return out


_BRANCHES = {"IF": ("condp",), "COND": ("condp",), "CASE": ("exprp",),
             "CASEITEM": ("condsp",)}


_COMPARES = {"EQ", "NEQ", "EQCASE", "NEQCASE", "EQWILD", "NEQWILD", "LT", "LTE", "GT", "GTE",
             "LTS", "LTES", "GTS", "GTES"}
_STATEMENTS = {"ASSIGN", "ASSIGNW", "ASSIGNDLY"}
_SCOPES = {"ALWAYS", "INITIAL", "FINAL", "FUNC", "TASK", "MODULE", "CELL"}


def _read_whole(t: _TreeCtx, name: str, companions: frozenset[str] = frozenset()
                ) -> tuple[str, str]:
    """How the module reads the array ``name`` (S9 (e) and register banks, v1.4), decided
    from the code and on the safe side. ``("whole", "")`` only when every read is one of
    the forms that cannot choose between words:

    - the whole array assigned as it is (no select, no operator around it) to an output
      port of the module (``assign rec = rec_q;``), by an assignment under no ``if`` or
      ``case``: every word leaves the module at its own place. A word read at a fixed
      index is not exempt (yosys builds one word of an unpacked array read at a constant
      as a RAM when it is written by index, and as flip-flops from the copy);
    - the default copy into a next-state array ``companions`` (``rec_d = rec_q;``), when
      that next-state array is read only by the copy that registers it (``rec_q <=
      rec_d;``).

    ``("address", where)``: a read at an index holding a signal, or a word picked by
    comparing its loop index with a signal (an ``if`` decoder, an AND-OR decoder).
    ``("unknown", why)``: any other read (into another name, under a condition, into an
    expression, an instance's port, a function), which lint does not follow: the finding
    stays."""
    fixed = _fixed_indices(t)
    outputs = {p.name for p in t.mod.ports if p.direction == "OUTPUT"}
    found: list[tuple[str, str]] = []

    def chosen_by_index(chain: list[Node], k: int, child: Node, idx: list[Node]) -> str:
        """The condition or comparison around a loop-index read that compares the loop
        index with a signal ("" when there is none)."""
        loopvars = {r.get("name") for i in idx for r in _refs(i)} & (fixed - t.consts)
        if not loopvars:
            return ""
        for anc in reversed(chain[:k + 1]):
            if anc.get("type") in _SCOPES:
                break
            parts = [anc] if anc.get("type") in _STATEMENTS else [
                x for key in _BRANCHES.get(anc.get("type"), ()) for x in kids(anc, key)]
            for part in parts:
                for c in vtree.walk(part):
                    if c.get("type") in _COMPARES:
                        names = {r.get("name") for r in _refs(c)}
                        if names & loopvars and names - fixed:
                            return _src(t.f, c)
        return ""

    def sink(chain: list[Node], k: int, child: Node, whole: bool) -> str:
        """Why the read ``child`` (its parent ``chain[k]``) is not an exempt form, or ""."""
        parent = chain[k] if k >= 0 else None
        ptype = parent.get("type") if parent else None
        line = vtree.line(child)
        for anc in reversed(chain[:k + 1]):
            typ = anc.get("type")
            if typ in ("PIN", "CELL"):
                return f"it reaches an instance's port at line {vtree.line(anc)}"
            if typ in ("FUNCREF", "TASKREF"):
                return f"it is passed to `{anc.get('name', '?')}` at line {vtree.line(anc)}"
            if typ in _SCOPES:
                break
            if typ in ("IF", "CASE", "CASEITEM"):
                return (f"`{_src(t.f, child)}` at line {line} is read under a condition, "
                        "which may choose between words")
        if ptype not in ("ASSIGN", "ASSIGNW") or kid(parent, "rhsp") is not child:
            return (f"`{_src(t.f, child)}` at line {line} goes into an expression or a "
                    "selection")
        lhs = kid(parent, "lhsp")
        base, lidx = _select_chain(lhs)
        target = base.get("name") if base is not None else None
        if whole and not lidx and target in companions:
            return ""  # the default copy into the next-state array
        if not whole:  # one word: unpacked, yosys builds the two forms differently
            return (f"`{_src(t.f, child)}` at line {line} reads one word (only the whole "
                    "array, assigned to an output port, is exempt)")
        if target in outputs and all(_tree_const_expr(i, fixed, t.consts) for i in lidx):
            return ""
        return (f"`{_src(t.f, child)}` at line {line} goes to `{target or '?'}`, which is no "
                "output port (lint follows a read only into an output port)")

    def visit(n: Any, chain: list[Node]) -> None:
        if isinstance(n, list):
            for x in n:
                visit(x, chain)
            return
        if not isinstance(n, dict):
            return
        if n.get("type") == "VARREF" and n.get("access") != "WR" and (
                n.get("name") == name or n.get("name") in companions):
            child, k = n, len(chain) - 1
            idx: list[Node] = []
            while k >= 0 and chain[k].get("type") in _FOLLOWS and kid(chain[k], "fromp") is child:
                sel = chain[k]
                idx += (_select_indices(sel) if sel.get("type") != "ARRAYSEL"
                        else [i for i in [kid(sel, "bitp")] if i is not None])
                child, k = sel, k - 1
            if n.get("name") in companions:  # the next-state array: only its registering
                parent = chain[k] if k >= 0 else None
                base = _select_chain(kid(parent, "lhsp"))[0] if parent else None
                if not (parent is not None and parent.get("type") == "ASSIGNDLY"
                        and kid(parent, "rhsp") is child and base is not None
                        and base.get("name") == name):
                    found.append(("unknown", f"the next-state array `{n.get('name')}` is also "
                                             f"read at line {vtree.line(n)}, "
                                             f"`{_src(t.f, child)}`"))
                return
            if any(not _tree_const_expr(i, fixed, t.consts) for i in idx):
                found.append(("address", f"line {vtree.line(n)}, `{_src(t.f, child)}`"))
                return
            by = chosen_by_index(chain, k, child, idx)
            if by:
                found.append(("address", f"line {vtree.line(n)}, `{_src(t.f, child)}` chosen "
                                         f"by `{by}`"))
                return
            why = sink(chain, k, child, whole=not idx)
            if why:
                found.append(("unknown", why))
            return
        chain.append(n)
        for v in n.values():
            if isinstance(v, (list, dict)):
                visit(v, chain)
        chain.pop()

    visit(t.mod.node, [])
    for how in ("address", "unknown"):
        hit = next((w for h, w in found if h == how), None)
        if hit:
            return how, hit
    return "whole", ""


def _declared_bank(t: _TreeCtx, name: str) -> bool:
    var = next((v for v in t.mod.vars if v.name == name), None)
    if var is None:
        return False
    return any(BANK.search(c.text) for c in t.f.lexed.comments
               if c.line in (var.line, var.line - 1) or c.end_line == var.line - 1)


def _unpacked_array(t: _TreeCtx, name: str, final: vtree.TreeIndex | None) -> bool:
    """``name`` is declared with an unpacked dimension (``mem[WORDS]``): the shape synthesis
    infers RAM from (a packed ``[N-1:0][W-1:0]`` array written by index is flip-flops)."""
    fv = _final_var(final, t.mod.name, name)
    if fv is not None and final is not None:
        dt = final.get(fv.get("dtypep"))
        return dt is not None and dt.get("type") == "UNPACKARRAYDTYPE"
    var = next((v for v in t.mod.vars if v.name == name), None)
    dt = kid(var.node, "childDTypep") if var is not None else None
    return dt is not None and dt.get("type") in ("UNPACKARRAYDTYPE", "BRACKETARRAYDTYPE")


def _memory_module_problem(t: _TreeCtx, name: str, storage: set[str],
                           final: vtree.TreeIndex | None) -> str | None:
    """Why the module is not a memory module holding ``name``, or None when it is: one
    array, written by one assignment in a clocked block (under named conditions, a byte
    lane at a time if it likes), read by registers that load a word of it (under a read
    enable if it likes) or by assigns; no reset, no other register, no combinational
    block, no instance, no function."""
    if not _unpacked_array(t, name, final):
        return (f"declares `{name}` as a packed array, which synthesis builds from "
                f"flip-flops (declare it unpacked, `{name}[WORDS]`)")
    if t.mod.cells:
        return f"also instantiates `{t.mod.cells[0].module}`"
    other = sorted(storage - {name})
    if other:
        return f"also holds the array `{other[0]}`"
    return _template_problem(t, {name})


def _guarded(items: list[St], conds: tuple[Node | None, ...] = (),
             loopvars: frozenset = frozenset()):
    """Every statement with the ``if`` conditions around it and the loop variables in scope
    (the reset test included as a condition)."""
    for s in items:
        yield s, conds, loopvars
        sub = loopvars | ({s.var} if s.kind == "loop" and s.var else set())
        yield from _guarded(s.then, conds + ((s.cond,) if s.kind == "if" else ()), sub)
        yield from _guarded(s.els or [], conds + ((None,) if s.kind == "if" else ()), sub)
        for arm in s.arms:
            yield from _guarded(arm, conds + (None,), sub)


def _template_problem(t: _TreeCtx, arrays: set[str]) -> str | None:
    """Why the module holds more than the arrays ``arrays`` with their writes and reads
    (the body of a memory module: one write each at an address, registers loading a word,
    v1.4 (A5) an output register after a read register and read-valid flags, assigns
    connecting reads; no reset but a read-valid flag's, no other register, always_comb,
    instance or function), or None."""
    mod = t.mod
    if mod.cells:
        return f"also instantiates `{mod.cells[0].module}`"
    if any(n.get("type") in ("FUNC", "TASK") for n in vtree.walk(mod.node)):
        return "also defines a function"
    words = " or ".join(f"`{n}`" for n in sorted(arrays))

    def reads(n: Node | None) -> bool:
        base, idx = _select_chain(n)
        return base is not None and base.get("name") in arrays and bool(idx)

    def plain(n: Node | None) -> str | None:
        return n.get("name") if n is not None and n.get("type") == "VARREF" else None

    wires: set[str] = set()
    for p in mod.always("cont_assign"):
        for a in kids(p, "stmtsp"):
            lhs = target_names(kid(a, "lhsp"))
            if reads(kid(a, "rhsp")):
                wires.update(lhs)
    writes = dict.fromkeys(arrays, 0)
    loads: list[tuple[St, tuple]] = []  # register loads outside a reset branch
    reset_targets: dict[str, St] = {}
    for p in mod.processes:
        kw = p.get("keyword")
        if p.get("type") in ("INITIAL", "FINAL"):
            continue
        if kw == "always_comb":
            return "also has an always_comb block"
        if kw != "always_ff":
            continue
        body = statements(kids(p, "stmtsp"))
        for s, conds, loopvars in _guarded(body):
            if s.kind != "assign":
                continue
            hit = [n for n in target_names(s.lhs) if n in arrays]
            if hit:
                if _addressed(s.lhs, t.consts, set(loopvars)) != hit[0]:
                    return (f"writes `{hit[0]}` word by word over a loop, not at an address (a "
                            "decoder of flip-flops; a loop may only pick byte lanes of the "
                            "addressed word)")
                writes[hit[0]] += 1
                continue
            if any(c is not None and _is_reset(c) for c in conds):
                for n in target_names(s.lhs):
                    reset_targets.setdefault(n, s)
                continue
            loads.append((s, conds))
    # the read registers load a word; an output register loads a read register; a
    # read-valid flag loads a read register's enable (a condition name) or another flag
    read_regs = {n for s, _ in loads if reads(s.rhs) or plain(s.rhs) in wires
                 for n in target_names(s.lhs)}
    enables = {plain(c) for s, conds in loads if set(target_names(s.lhs)) & read_regs
               for c in conds if plain(c)}
    out_regs: set[str] = set()
    flags: set[str] = set()
    fed: set[str] = set()  # read registers that already feed an output register
    pending = [(s, conds) for s, conds in loads if not set(target_names(s.lhs)) & read_regs]
    progress = True
    while pending and progress:
        progress, rest = False, []
        for s, conds in pending:
            src, tgt = plain(s.rhs), target_names(s.lhs)
            if src in read_regs and src not in fed and len(tgt) == 1:
                out_regs.update(tgt)
                fed.add(src)
                enables |= {plain(c) for c in conds if plain(c)}
                progress = True
            elif (src in enables or src in flags) and len(tgt) == 1 and src not in read_regs:
                flags.update(tgt)
                progress = True
            else:
                rest.append((s, conds))
        pending = rest
    reset = sorted(n for n in reset_targets if n not in flags)
    if reset:
        return (f"has a reset of `{reset[0]}` (a memory, its read and output registers have "
                "none; only a read-valid flag may be reset)")
    if pending:
        return (f"also loads `{_sides(t.f, pending[0][0])[0]}` with something other than a word "
                f"of {words}, a read register (an output register) or a read enable (a "
                "read-valid flag)")
    for s in reset_targets.values():
        if s.rhs is None or s.rhs.get("type") != "CONST":
            return f"resets `{_sides(t.f, s)[0]}` to something other than a constant"
    registers = read_regs | out_regs | flags
    for p in mod.always("cont_assign"):
        for a in kids(p, "stmtsp"):
            rhs = kid(a, "rhsp")
            value = str(rhs.get("name", "")).replace("_", "") if rhs is not None else ""
            # an unused output tied to 0, a 1-bit flag tied to 0 or 1; not a data constant
            tie_off = rhs is not None and rhs.get("type") == "CONST" and bool(
                _ZERO.match(value) or value in ("1'h1", "1'b1", "'1"))
            if not (reads(rhs) or tie_off or (rhs is not None and rhs.get("type") == "VARREF"
                                              and rhs.get("name") in registers | wires)):
                lhs = ", ".join(target_names(kid(a, "lhsp")))
                return f"also computes `{lhs}` in an assign"
    for n, w in sorted(writes.items()):
        if w != 1:
            return f"writes `{n}` in {w} places (a memory module has one write)"
    return None


def _tree_storage(t: _TreeCtx, final: vtree.TreeIndex | None, ctx: Ctx) -> None:
    """S9 (v1.3), the memory rules, for arrays of words (a vector of single bits, flags or
    valid bits, is none at any size). (e) An array written whole through a next-state copy
    that combinational code writes at an address is never the form: write the word by
    index. (c) The storage of a module that does more than hold one memory (arrays written
    at an address, or registered word by word and addressed by a signal) is at most
    STORAGE_BITS bits in all; an array over it is a memory module of its own, in the
    inference template, unless it is a register bank declared as one. A packed array
    written at an address inside the allowance is a note (it becomes flip-flops)."""
    reported: set[str] = set()
    comb = _comb_addressed(t)
    flop: dict[str, int] = {}
    for name, line, sources, text in _tree_copies(t):
        bits = _final_bits(final, t.mod.name, name)
        size = f" ({bits} bits)" if bits else ""
        companions = [c for c in sources.split(",") if c and c in comb]
        if companions:
            how, where = _read_whole(t, name, frozenset(companions))
            if how == "whole":  # v1.4 (A3): read whole, the two forms give the same cells
                ctx.notes.append(f"{t.f.rel}:{line}: S9 note: `{name}`{size} is copied whole "
                                 f"from `{companions[0]}`, which always_comb writes at an "
                                 f"address, and read whole (every word at once): exempt from "
                                 "the whole-array copy finding (registers, not storage)")
                continue
            reported.add(name)
            more = (f"; over {STORAGE_BITS:,} bits it also belongs in a memory module of its "
                    "own" if bits and bits > STORAGE_BITS else "")
            why = (f"it is read at an address ({where}), so it is not exempt as an array "
                   "read whole" if how == "address" else
                   f"lint cannot tell whether it is read whole ({where}); an array the "
                   "module reads whole (the whole array, or words at constant or loop "
                   "indices that no condition chooses between) is exempt; otherwise declare "
                   "a register bank: `// register bank: <what the words are>` at its "
                   "declaration, each word written by index")
            t.v(line, "S9", f"storage: `{text}` registers the array `{name}`{size}, "
                            f"declared at line {_decl_line(t, name)}, whole "
                            f"after always_comb writes `{companions[0]}` at an address; "
                            f"{why}; write the word by index in the clocked block (`if (we) "
                            f"{name}[addr] <= data;`), which states which word changes; read "
                            "at an address, that form infers LUT RAM where the copy builds a "
                            f"flip-flop per bit and a multiplexer per word{more}")
        elif _tree_indexed_by_signal(t, {name, *sources.split(",")} - {""}):
            flop.setdefault(name, line)
    found = {n: ln for n, ln in {**flop, **t.storage}.items() if n in t.arrays}
    sizes: dict[str, int] = {}
    loops: dict[str, int] = {}  # copies of an array declared in a generate loop
    in_loop = _in_generate_loop(t)
    for name, line in sorted(found.items(), key=lambda kv: kv[1]):
        bits = _final_bits(final, t.mod.name, name)
        if bits is None:
            ctx.notes.append(f"{t.f.rel}:{line}: S9 could not size the storage `{name}` "
                             "(no width-resolved tree): the 1,024-bit limit is not checked")
            continue
        copies = _final_copies(final, t.mod.name, name)
        if name in in_loop and copies == 1:
            ctx.notes.append(f"{t.f.rel}:{line}: S9 note: storage `{name}` in a generate "
                             "loop counted once (its iterations could not be counted)")
        sizes[name] = bits * copies
        if copies > 1:
            loops[name] = copies
    if len(found) == 1 and not loops and _memory_module_problem(
            t, next(iter(found)), set(found), final) is None:
        return  # a memory module: one array in the template, of any size
    small: list[str] = []
    for name in sorted(sizes, key=lambda n: found[n]):
        bits, line = sizes[name], found[name]
        if name in reported:
            continue
        if name in t.reset and _declared_bank(t, name):
            ctx.notes.append(f"{t.f.rel}:{line}: register bank `{name}`: {bits} flip-flops "
                             "(S9)")
            continue
        if bits <= STORAGE_BITS:
            small.append(name)
            continue
        if _declared_bank(t, name):  # v1.4 (A3): a bank read whole need not be reset
            how, where = _read_whole(t, name)
            if how == "whole":
                ctx.notes.append(f"{t.f.rel}:{line}: register bank `{name}`: {bits} "
                                 "flip-flops, not reset, read whole (S9)")
                continue
            what = (f"is read at an address ({where})" if how == "address" else
                    f"lint cannot tell whether it is read whole ({where})")
            t.v(line, "S9", f"storage: `{name}`, declared a register bank at line "
                            f"{_decl_line(t, name)}, holds {bits} bits not reset, and {what}: "
                            "a register bank that is not reset must be read whole (every "
                            "word at once); reset each word in the reset branch, or put the "
                            "array in a memory module of its own")
            continue
        if name in t.reset:
            t.v(line, "S9", f"storage: `{name}`, declared at line {_decl_line(t, name)}, "
                            f"holds {bits} bits of flip-flops reset word by word; declare "
                            "it a register bank (a `// register bank: ...` comment at its "
                            "declaration), or drop the reset and put it in a memory module "
                            "of its own")
            continue
        why = _memory_module_problem(t, name, set(found), final)
        copies = f" ({loops[name]} copies in a generate loop)" if name in loops else ""
        why = why or "holds it once per iteration of a generate loop"
        whole = ("; it is read whole, so it may instead be declared a register bank "
                 "(`// register bank: <what the words are>` at its declaration; its words "
                 "need no reset) or give each word a named enable (registers, not storage)"
                 if _read_whole(t, name)[0] == "whole" else
                 "; an array read whole gives each word a named enable instead (registers, "
                 "not storage) or is declared a register bank")
        t.v(line, "S9", f"storage: `{name}`, declared at line {_decl_line(t, name)}, holds "
                        f"{bits} bits{copies} (more than {STORAGE_BITS:,}) in a module that "
                        f"{why}; put the array in a memory module of its own "
                        "(one clocked write, byte enables if wanted, registered or "
                        f"combinational reads, a read enable if wanted, nothing else) or use "
                        f"asp_ram_sdp{whole}")
    total = sum(sizes[n] for n in small)
    if total > STORAGE_BITS:
        names = ", ".join(f"`{n}` ({sizes[n]} bits, declared at line {_decl_line(t, n)})"
                          for n in small)
        if _template_problem(t, set(small)) is None:
            where = ("in a module that holds only arrays, which is no memory module by the "
                     "template (that holds one array); give each array a memory module of "
                     "its own")
        else:
            where = (f"more than the {STORAGE_BITS:,} bits a module may keep beside other "
                     "logic; put some of them in memory modules of their own")
        t.v(found[small[0]], "S9", f"storage: {names} hold {total} bits together, {where}")
    for name in small:
        if name in t.storage and not _unpacked_array(t, name, final):
            ctx.notes.append(f"{t.f.rel}:{found[name]}: S9 note: `{name}` is a packed array "
                             "written at an address; yosys builds it from flip-flops and a "
                             "wide multiplexer (a yosys measurement, 32 x 32 packed: 1,032 "
                             "flip-flops and about 3,000 LUTs, against 3 RAM32M16 unpacked; "
                             "Vivado not run: a vendor run on both forms decides whether "
                             "this becomes a finding); declare it unpacked "
                             f"(`{name}[WORDS]`) where it should become LUT RAM")


def _walk_loopvars(items: list[St], loopvars: set[str]):
    """Every statement with the loop variables of the ``for`` loops around it."""
    for s in items:
        yield s, loopvars
        sub = loopvars | ({s.var} if s.kind == "loop" and s.var else set())
        yield from _walk_loopvars(s.then, sub)
        yield from _walk_loopvars(s.els or [], sub)
        for arm in s.arms:
            yield from _walk_loopvars(arm, sub)


def _whole_or_by_word(n: Node | None, indices: set[str]) -> str | None:
    """The array a register assignment copies whole: ``mem_q <= ...``, or word by word,
    ``mem_q[i] <= ...`` (``mem_q[i][j]``, a field ``tab_q[i].hi``) with every word index a
    bare loop variable or genvar (``indices``): a ``for`` loop, or a generate loop of one
    ``always_ff`` a word, registers every word it visits, the same flip-flops as the whole
    copy. An index holding a signal is a write at an address (storage)."""
    while n is not None and n.get("type") == "MEMBERSEL":
        n = kid(n, "fromp")
    while n is not None and n.get("type") == "SELBIT":
        bit = kid(n, "bitp")
        if bit is None or bit.get("type") != "VARREF" or bit.get("name") not in indices:
            return None
        n = kid(n, "fromp")
    if n is None or n.get("type") != "VARREF":
        return None
    return n.get("name", "")


def _tree_text(n: Node | None) -> str:
    """A name, its word selects by name or number and its fields, from the tree (``mem_q[i]``,
    ``tab_q[i].hi``); anything else ``...``. Source columns are not used: a macro on the
    line moves them."""
    typ = n.get("type") if n else None
    if typ in ("VARREF", "VARXREF"):
        return str(n.get("name", ""))
    if typ == "MEMBERSEL":
        return f"{_tree_text(kid(n, 'fromp'))}.{n.get('name', '')}"
    if typ == "SELBIT":
        bit = kid(n, "bitp")
        idx = bit.get("name") if bit is not None and bit.get("type") == "VARREF" else None
        if idx is None and bit is not None and bit.get("type") == "CONST":
            m = re.search(r"'h([0-9a-fA-F]+)$", str(bit.get("name", "")))
            idx = str(int(m.group(1), 16)) if m else None
        base = _tree_text(kid(n, "fromp"))
        return f"{base}[{idx}]" if idx is not None and base != "..." else "..."
    return "..."


def _tree_indexed_by_signal(t: _TreeCtx, names: set[str]) -> bool:
    """Some array in ``names`` is read or written at an index that holds a signal of the
    module (``mem_d[waddr]``, ``mem_q[raddr]``): addressed storage, a memory. Indices of
    loop variables, genvars and parameters only (``prod_d[i]``) are lanes, not a memory."""
    for n in vtree.walk(t.mod.node):
        if n.get("type") not in ("SELBIT", "ARRAYSEL"):
            continue
        base = kid(n, "fromp")
        if base is None or base.get("type") != "VARREF" or base.get("name") not in names:
            continue
        if any(r.get("name") in t.signals and r.get("name") not in names
               for r in _refs(kid(n, "bitp"))):
            return True
    return False


def _cell_span(f: SvFile, om: Module | None, cell: vtree.Cell) -> list[Tok]:
    """The tokens of an instance, from its module name to the closing ``)`` of its port
    list, found from the instance name Verilator located (``[]`` when not found)."""
    toks = om.tokens if om is not None else [t for t in f.lexed.tokens if t.kind != "attr"]
    k = next((k for k, t in enumerate(toks) if t.line == cell.line and t.text == cell.name
              and t.kind == "id"), None)
    if k is None or k == 0:
        return []
    j = k - 1
    if toks[j].is_(")"):  # back over the parameter list #( ... )
        depth = 0
        while j >= 0:
            depth += toks[j].is_(")") - toks[j].is_("(")
            if depth == 0:
                break
            j -= 1
        j -= 1
        if j < 1 or not toks[j].is_("#"):
            return []
        j -= 1
    if j >= 2 and toks[j - 1].is_("::"):
        j -= 2
    m = k + 1
    for opener in ("[", "("):
        while m < len(toks) and toks[m].is_(opener):
            depth = 0
            while m < len(toks):
                depth += toks[m].is_(opener) - toks[m].is_(svlex.OPEN[opener])
                m += 1
                if depth == 0:
                    break
            if opener == "(":
                break
    return toks[j:m]


def _cell_line(f: SvFile, cell: vtree.Cell) -> int:
    om = next((m for m in f.modules if m.line <= cell.line <= m.end_line), None)
    span = _cell_span(f, om, cell)
    return span[0].line if span else cell.line


# S10 (v1.4): statement kinds that are no logic of the module (a simulation message, an
# immediate assertion, a comment node): not counted.
_NOT_STATEMENTS = {"DISPLAY", "ELABDISPLAY", "ASSERT", "ASSERTINTRINSIC", "COVER", "RESTRICT",
                   "STOP", "FINISH", "COMMENT", "FINISHFORK", "WAIT"}
UNUSED_SINK = re.compile(r"unused", re.IGNORECASE)  # Verilator's own UNUSED convention


@dataclass
class Statements:
    """S10's count of one module (hardware-style 1.4): assignments (each target of a
    concatenated one apart), branches (an ``if`` or ``else if``, a ``case`` item, a loop)
    and instances. Declarations, unused-signal sinks (every target named ``*unused*``),
    elaboration guards and simulation-only statements are not counted, nor is the shape
    of a generate block (its contents are, once, as written)."""

    assignments: int = 0
    branches: int = 0
    instances: int = 0

    @property
    def total(self) -> int:
        return self.assignments + self.branches + self.instances


def _count_assign(lhs: Node | None, out: Statements) -> None:
    names = target_names(lhs)
    if names and all(UNUSED_SINK.search(n) for n in names):
        return  # a sink that keeps Verilator's UNUSED quiet is no logic
    out.assignments += max(len(names), 1)


def _count_items(items: list[St], out: Statements) -> None:
    for s in items:
        if s.kind == "assign":
            _count_assign(s.lhs, out)
        elif s.kind == "if":
            out.branches += 1
        elif s.kind == "case":
            out.branches += len(s.arms)
        elif s.kind == "loop":
            out.branches += 1
        elif s.kind == "other":
            typ = s.node.get("type")
            if typ == "JUMPBLOCK":  # a body holding `return`, `break` or `continue`
                _count_items(statements(kids(s.node, "stmtsp")), out)
            elif typ == "ASSIGNW":
                _count_assign(kid(s.node, "lhsp"), out)
            elif typ not in _NOT_STATEMENTS:
                out.assignments += 1  # a task call, a return: one statement
        _count_items(s.then, out)
        _count_items(s.els or [], out)
        for arm in s.arms:
            _count_items(arm, out)


def statement_count(mod: vtree.Module) -> Statements:
    """S10's statements of ``mod`` on Verilator's link-stage tree (:class:`Statements`)."""
    out = Statements(instances=len(mod.cells))
    for p in mod.processes:
        body = kids(p, "stmtsp")
        if p.get("type") in ("INITIAL", "FINAL", "INITIALSTATIC") and all(
                b.get("type") == "ELABDISPLAY" for b in body):
            continue  # an elaboration guard
        _count_items(statements(body), out)
    for fn in vtree.walk(mod.node):
        if fn.get("type") in ("FUNC", "TASK"):
            _count_items(statements(kids(fn, "stmtsp")), out)
    return out


def _tree_structural(mod: vtree.Module) -> bool:
    """Verilator's tree agrees that the module only wires: no process but continuous
    assigns, no function or task, every assign a named value (logic arriving through an
    `include` or a macro is seen here, not in the text outline)."""
    consts = mod.constants
    for p in mod.processes:
        body = kids(p, "stmtsp")
        if p.get("type") in ("INITIAL", "FINAL", "INITIALSTATIC"):
            if all(b.get("type") == "ELABDISPLAY" for b in body):
                continue
            return False
        if p.get("keyword") != "cont_assign":
            return False
        if not all(b.get("type") == "ASSIGNW" and _tree_move(kid(b, "rhsp"), set(), consts)
                   for b in body):
            return False
    return not any(n.get("type") in ("FUNC", "TASK") for n in vtree.walk(mod.node))


def _check_size(f: SvFile, om: Module, mod: vtree.Module, ctx: Ctx, v) -> None:
    """S10 (v1.4): at most ``max_module_statements`` statements, or
    ``max_structural_statements`` for a purely structural module."""
    n = statement_count(mod)
    structural = is_structural(om) and _tree_structural(mod)
    ceiling = (max(ctx.max_module_statements, ctx.max_structural_statements) if structural
               else ctx.max_module_statements)
    if n.total <= ceiling:
        return
    kind = "structural module" if structural else "module"
    v(mod.line, "S10", f"{kind} `{mod.name}` has {n.total} statements ({n.assignments} "
                       f"assignments, {n.branches} branches, {n.instances} instances; "
                       f"ceiling {ceiling}"
                       + (" for a module with no process, function or operator" if structural
                          else "") + "); split it into named sub-units")
