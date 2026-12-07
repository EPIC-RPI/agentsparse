"""Stream checkers on the ports of the module under test, in every cocotb run of the flow.

The property files (``hw/fv/<module>_props.sv``, the library's ``harness/lib/fv/``) bind
the valid/ready checkers of ``verify/props/`` only where an author wrote one, so a bench
that withdraws ``valid`` before ``ready`` passed unless a library FIFO with a property
file happened to sit behind the port (four benches of one study did so for days). Every
simulation that ``flow.rtl.run_cocotb`` starts therefore also binds, on the ports of the
module the bench drives:

- ``asp_stream_in_chk`` on every stream the module receives: the bench is the source, and
  its half of the contract (valid held until the transfer, payload stable while stalled)
  is checked (``m_valid_held``, ``m_data_stable``; ``assume`` statements, which a
  simulation checks like assertions);
- ``asp_stream_out_chk`` on every stream it drives: valid held and payload stable while
  stalled (``a_valid_held``, ``a_data_stable``), valid low in the first cycle after reset
  (``a_reset_low``).

**Which streams.** The header's ``Interfaces:`` tag in the group grammar
(``docs/contracts/hardware-style.md`` I1-I4): every ``[stream]`` group, its one valid, its
one ready and the rest of the group as the payload. A header with a free-prose tag (I5) or
none: the valid/ready pairs of the port names, ``<s>valid`` with ``<s>ready`` of the
other direction (``in_valid``/``in_ready``, AXI ``m_arvalid``/``m_arready``), the payload
every other port that starts with ``<s>`` and belongs to no longer stream's name.
``Interfaces: none``: nothing.

**Bundles** (2026-11-27). A ``[stream x N]`` group is N streams in one packed port group:
bit k of its valid and ready, slice k (``[k*W +: W]``, ``W`` its width over N) of each
payload port, are stream k. One checker per element is bound, with the same rules as a
single stream (``u_asp_port_<name>.e[k].u``), inside a small generated wrapper; N is
the valid's width, every payload port's width must be N slices (an elaboration error
otherwise), and with a parameter's value at the run's point (``values``) N must equal it.
A failure names the element, ``stream 'lanes'[3]``. A waiver names the whole bundle.

A stream the module's own property file already checks
(``.valid(<s>valid)`` in ``hw/fv/<module>_props.sv``) is left to that file, with the
parameters its author chose.

**Waivers.** ``study.toml``::

    [sim]
    stream_waivers = [
      { module = "ag_in", stream = "in", reason = "..." },          # no checker on in
      { module = "pt", stream = "out", check = "reset_low", reason = "out_valid is a wire" },
    ]

``stream`` is the stream's name (the valid's name without ``valid`` and a trailing ``_``);
``check = "reset_low"`` keeps the checker and drops only its reset-low assertion (an output
valid that is a wire from an input). An entry without a ``reason``, or naming a stream the
module does not have, is not in force; the run's note says so. Every waiver in force is in
the run's record note and in the dossier's waivers section.

**Assertions wait for the first reset.** With a random initial state, a register that a
reset will clear can hold anything before that reset (a cell reset ``rst_ni`` that is a
synchronizer flop, a soft-reset register), and a checker armed by a
random ``rst_n`` low in cycle 0 judged it. The same bind file therefore holds
``asp_sim_assert_ctl`` (``verify/data/``): Verilator's assertions are off from time 0 until
the falling edge after the first rising edge that samples ``rst_n`` low, for every
assertion of the run (the study's, the library's, vendored cells' ``ASSERT`` macros); the
rest of that reset and the cycle after it are checked. A run in which no edge sampled
``rst_n`` low says so in its note: none of its assertions was checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import prove

BIND_FILE = "asp_port_checks.sv"
CTL_MODULE = "asp_sim_assert_ctl"
CTL_INSTANCE = "u_asp_sim_ctl"
INSTANCE_PREFIX = "u_asp_port_"
NEVER_ARMED = "asp_sim_assert_ctl: assertions stayed off"
CHECKS = ("reset_low",)  # what a waiver may drop from a checker short of the whole stream


@dataclass
class Stream:
    name: str  # the valid's name without "valid" and a trailing "_"
    direction: str  # "in" (the module receives) or "out"
    valid: str
    ready: str
    fields: list[str] = field(default_factory=list)
    count: str = ""  # a bundle: N as the header writes it ("" for one stream)
    count_value: int | None = None  # N at the run's point, when the header names a value
    unnamed: list[str] = field(default_factory=list)  # members whose range does not name N


@dataclass
class Plan:
    """What one run binds on the ports of ``module``, and why."""

    module: str
    source: str = ""  # "interfaces" (the header's [stream] groups), "ports" (port names), ""
    streams: list[Stream] = field(default_factory=list)  # checked here
    by_props: list[str] = field(default_factory=list)  # left to hw/fv/<module>_props.sv
    waived: list[dict[str, str]] = field(default_factory=list)  # {stream, check, reason}
    ignored: list[str] = field(default_factory=list)  # waiver entries not in force
    clock: str = "clk"
    reset: str = "rst_n"  # "!rst" for an active-high port
    missing: str = ""  # why nothing is bound (no clock or reset port)
    assert_ctl: bool = False
    no_reset_low: set[str] = field(default_factory=set)  # out streams without a_reset_low

    def note(self) -> str:
        if self.missing:
            return f"port stream checkers: none on {self.module} ({self.missing})"
        parts = []
        if self.streams:
            parts.append("port stream checkers on " + ", ".join(
                f"{s.name} ({s.direction}" + (f", a bundle of {_count(s)} streams: one "
                                              "checker each" if s.count else "") + ")"
                for s in self.streams))
        elif self.by_props or self.waived:
            parts.append("port stream checkers: none bound here")
        else:
            why = " (no [stream] group in its Interfaces: tag)" \
                if self.source == "interfaces" else ""
            parts.append(f"port stream checkers: {self.module} has no stream{why}")
        if self.by_props:
            parts.append("left to its property file: " + ", ".join(self.by_props))
        for w in self.waived:
            what = f"{w['stream']} {w['check']}" if w.get("check") else w["stream"]
            parts.append(f"WAIVED {what}: {w['reason']}")
        for i in self.ignored:
            parts.append(f"waiver not in force: {i}")
        if self.assert_ctl:
            parts.append("assertions on from the first reset edge")
        return "; ".join(parts)


def _count(s: Stream) -> str:
    """A bundle's count as the note gives it: ``NP = 2``, or ``4``."""
    if s.count_value is not None and not s.count.isdigit():
        return f"{s.count} = {s.count_value}"
    return s.count


def _stem(valid: str) -> str:
    return valid[: -len("valid")]


def _name(stem: str) -> str:
    return stem[:-1] if stem.endswith("_") else stem


def from_ports(ports: list[tuple[str, str]]) -> list[Stream]:
    """Valid/ready pairs of ``ports`` (``[(name, direction)]``): ``<s>valid`` with
    ``<s>ready`` of the other direction; the payload is every other port starting with
    ``<s>`` that no longer stream's stem claims."""
    names = [n for n, _ in ports]
    direction = dict(ports)
    pairs = []
    for n in names:
        if not n.endswith("valid") or len(n) == len("valid"):
            continue
        stem = _stem(n)
        ready = f"{stem}ready"
        if ready in direction and direction[ready] != direction[n] \
                and direction[n] in ("input", "output"):
            pairs.append((stem, n, ready))
    stems = [p[0] for p in pairs]
    out = []
    for stem, valid, ready in pairs:
        longer = [s for s in stems if s != stem and s.startswith(stem)]
        fields = [n for n in names if n.startswith(stem) and n not in (valid, ready)
                  and not any(n.startswith(s) for s in longer)]
        out.append(Stream(_name(stem), "in" if direction[valid] == "input" else "out",
                          valid, ready, fields))
    return out


def from_interfaces(groups: list[dict[str, Any]], ports: list[tuple[str, str]]) -> list[Stream]:
    """The ``[stream]`` groups of a parsed ``Interfaces:`` tag (``lint.headers``), with
    the directions of ``ports``. A group lint would reject (not one valid and one ready)
    is skipped: lint reports it."""
    direction = dict(ports)
    out = []
    for g in groups:
        if g.get("kind") != "stream":
            continue
        members = [p for p in (g.get("ports") or g.get("names") or []) if p in direction]
        valids = [p for p in members if p.endswith("valid") and len(p) > len("valid")]
        readys = [p for p in members if p.endswith("ready") and len(p) > len("ready")]
        if len(valids) != 1 or len(readys) != 1:
            continue
        valid, ready = valids[0], readys[0]
        if direction[valid] not in ("input", "output") or direction[ready] == direction[valid]:
            continue
        fields = [p for p in members if p not in (valid, ready)]
        out.append(Stream(_name(_stem(valid)), "in" if direction[valid] == "input" else "out",
                          valid, ready, fields, count=str(g.get("count") or "")))
    return out


def _source_of(root: Path, module: str, srcs: list[Path]) -> Path | None:
    own = root / "hw" / "rtl" / f"{module}.sv"
    if own.is_file():
        return own
    return next((Path(s) for s in srcs if Path(s).stem == module and Path(s).is_file()), None)


def waivers(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """``[sim] stream_waivers`` of a study's parsed ``study.toml`` (unchecked entries)."""
    table = raw.get("sim") or {}
    entries = table.get("stream_waivers") if isinstance(table, dict) else None
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def _study_raw(root: Path) -> dict[str, Any]:
    path = root / "study.toml"
    if not path.is_file():
        return {}
    import tomllib

    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def plan(root: Path, module: str, srcs: list[Path],
         raw: dict[str, Any] | None = None,
         values: dict[str, Any] | None = None) -> Plan:
    """What a run of ``module``'s bench binds (:class:`Plan`); ``values``: the run's
    parameter values (a bundle's count is checked against its parameter's)."""
    from agentsparse.lint import sv

    hdrs = sv.hdrs  # the module (the package's ``headers`` name is a function)

    root = Path(root)
    raw = _study_raw(root) if raw is None else raw
    pl = Plan(module)
    try:
        budget = prove.study_budget(raw)
    except prove.BudgetError:
        budget = {}
    pl.clock = str(budget.get("clock") or "clk")
    pl.reset = str(budget.get("reset") or "rst_n")
    src = _source_of(root, module, srcs)
    if src is None:
        pl.missing = f"no source of {module}"
        return pl
    f = sv.load(src, src.name)
    mod = next((m for m in f.modules if m.name == module), None)
    if mod is None:
        pl.missing = f"{src.name} defines no module {module} the light parser reads"
        return pl
    ports = [(p.name, p.direction) for p in mod.ports]
    names = {n for n, _ in ports}
    reset_port = pl.reset.lstrip("!")
    if pl.clock not in names:
        pl.missing = f"no clock port {pl.clock}"
        return pl
    if reset_port not in names:
        pl.missing = f"no reset port {reset_port}"
        return pl
    pl.assert_ctl = True
    tag = hdrs.parse_interfaces(f.header.value("Interfaces"))
    if tag.style == "grammar":
        hdrs.expand(tag, [n for n, _ in ports])
        found = from_interfaces([g.as_dict() for g in tag.groups], ports)
        pl.source = "interfaces"
    elif tag.style == "none":
        found = []
        pl.source = "interfaces"
    else:
        found = from_ports(ports)
        pl.source = "ports"
    props = root / prove.STUDY_FV / f"{module}{prove.SUFFIX}"
    have = set()
    if props.is_file():
        text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", props.read_text(errors="replace"), flags=re.S)
        have = set(re.findall(r"\.valid\(\s*(\w+)\s*\)", text))
    by_name = {s.name: s for s in found}
    drop_all, drop_reset = set(), set()
    for w in waivers(raw):
        if str(w.get("module", "")) != module:
            continue
        stream, reason = str(w.get("stream", "")), str(w.get("reason", "")).strip()
        check = str(w.get("check", "") or "")
        label = f"{module}.{stream}" + (f" {check}" if check else "")
        if not reason:
            pl.ignored.append(f"{label} has no reason")
        elif stream not in by_name:
            pl.ignored.append(f"{label}: {module} has no stream {stream!r} "
                              f"(streams: {', '.join(by_name) or 'none'})")
        elif check and check not in CHECKS:
            pl.ignored.append(f"{label}: check must be one of {', '.join(CHECKS)}")
        else:
            pl.waived.append({"stream": stream, "check": check, "reason": reason})
            (drop_reset if check == "reset_low" else drop_all).add(stream)
    for s in found:
        if s.count:
            s.unnamed = sv.bundle_unnamed(mod, [s.valid, s.ready, *s.fields], s.count)
            n = s.count if s.count.isdigit() else (values or {}).get(s.count)
            try:
                s.count_value = int(n) if n is not None else None
            except (TypeError, ValueError):
                s.count_value = None
        if s.valid in have:
            pl.by_props.append(s.name)
        elif s.name not in drop_all:
            pl.streams.append(s)
    pl.no_reset_low = drop_reset
    return pl


def _reset_expr(reset: str) -> str:
    return f"!{reset[1:]}" if reset.startswith("!") else reset


def bind_text(pl: Plan) -> str:
    """The bind lines of :class:`Plan` (empty when nothing is bound)."""
    if pl.missing:
        return ""
    rst = _reset_expr(pl.reset)
    lines = [f"// GENERATED by agentsparse.verify.portchk for {pl.module}: the stream "
             "checkers on its ports", "// and the assertion switch (off until the first "
             "reset release). Not a source of the study."]
    bundles = [s for s in pl.streams if s.count]
    for s in bundles:
        lines += _bundle_module(pl, s)
    for s in pl.streams:
        if s.count:
            lines.append(_bundle_bind(pl, s, rst))
            continue
        data = "{" + ", ".join(s.fields) + "}" if s.fields else "1'b0"
        width = f"$bits({data})" if s.fields else "1"
        if s.direction == "in":
            kind, params = "asp_stream_in_chk", f".W({width})"
        else:
            low = "1'b0" if s.name in pl.no_reset_low else "1'b1"
            kind, params = "asp_stream_out_chk", f".W({width}), .RESET_LOW({low})"
        lines.append(f"bind {pl.module} {kind} #({params}) {INSTANCE_PREFIX}{s.name} "
                     f"(.clk({pl.clock}), .rst_n({rst}), .valid({s.valid}), "
                     f".ready({s.ready}), .data({data}));")
    if pl.assert_ctl:
        lines.append(f"bind {pl.module} {CTL_MODULE} {CTL_INSTANCE} (.clk({pl.clock}), "
                     f".rst_n({rst}));")
    return "\n".join(lines) + "\n"


SEP = ",\n    "


def _bundle_mod_name(pl: Plan, s: Stream) -> str:
    return f"asp_bundle_{pl.module}_{s.name}"


def _bundle_module(pl: Plan, s: Stream) -> list[str]:
    """A wrapper with one stream checker per element of bundle ``s``: ``N`` the bundle's
    count (the valid's width), ``W_<k>`` each payload port's slice, ``T_<k>`` its whole
    width (``N * W_<k>``, an elaboration error otherwise), ``N_DECL`` the count at the
    run's point (-1: not known)."""
    m = _bundle_mod_name(pl, s)
    pw = ["parameter int N = 1", "parameter int N_DECL = -1",
          *(f"parameter int W_{i} = 1" for i in range(len(s.fields))),
          *(f"parameter int T_{i} = 1" for i in range(len(s.fields)))]
    ports = ["input logic clk", "input logic rst_n", "input logic [N-1:0] valid",
             "input logic [N-1:0] ready",
             *(f"input logic [T_{i}-1:0] p_{i}" for i in range(len(s.fields)))]
    if s.direction == "in":
        kind, params = "asp_stream_in_chk", ".W(W)"
    else:
        low = "1'b0" if s.name in pl.no_reset_low else "1'b1"
        kind, params = "asp_stream_out_chk", f".W(W), .RESET_LOW({low})"
    width = " + ".join(f"W_{i}" for i in range(len(s.fields))) or "1"
    data = ("{" + ", ".join(f"p_{i}[k*W_{i} +: W_{i}]" for i in range(len(s.fields))) + "}"
            if s.fields else "1'b0")
    out = [f"// the bundle {s.name} of {pl.module} ({s.count} streams): one checker per "
           "stream, bit k of valid and ready, slice k of each payload port "
           f"({', '.join(s.fields) or 'none'})",
           "/* verilator lint_off DECLFILENAME */",  # generated beside the binds
           f"module {m} #(", "    " + SEP.join(pw), ") (",
           "    " + SEP.join(ports), ");",
           f"  localparam int W = {width};"]
    for i, f in enumerate(s.fields):
        out += [f"  if (T_{i} != N * W_{i}) begin : g_bad_{i}",
                f'    $error("bundle {s.name} of {pl.module}: {f} is %0d bits, not %0d '
                f'streams of a slice (stream k is [k*W +: W])", T_{i}, N);', "  end"]
    if s.unnamed:  # its range does not say it is N slices: never sliced unseen
        from agentsparse.lint.sv import bundle_unnamed_message

        msg = bundle_unnamed_message(s.name, s.count, s.unnamed).replace('"', "'")
        out += ["  if (1) begin : g_unnamed", f'    $error("{pl.module}: {msg}");', "  end"]
    out += ["  if (N_DECL >= 0 && N_DECL != N) begin : g_bad_n",
            f'    $error("bundle {s.name} of {pl.module}: {s.valid} is %0d bits, the header '
            f'declares {s.count} = %0d streams", N, N_DECL);', "  end",
            "  for (genvar k = 0; k < N; k++) begin : e",
            f"    {kind} #({params}) u (.clk(clk), .rst_n(rst_n), .valid(valid[k]), "
            f".ready(ready[k]), .data({data}));", "  end", f"endmodule : {m}",
            "/* verilator lint_on DECLFILENAME */", ""]
    return out


def _bundle_bind(pl: Plan, s: Stream, rst: str) -> str:
    params = [f".N($bits({s.valid}))",
              f".N_DECL({s.count_value if s.count_value is not None else -1})",
              *(f".W_{i}($bits({f}) / $bits({s.valid}))" for i, f in enumerate(s.fields)),
              *(f".T_{i}($bits({f}))" for i, f in enumerate(s.fields))]
    pins = [f".clk({pl.clock})", f".rst_n({rst})", f".valid({s.valid})", f".ready({s.ready})",
            *(f".p_{i}({f})" for i, f in enumerate(s.fields))]
    return (f"bind {pl.module} {_bundle_mod_name(pl, s)} #({', '.join(params)}) "
            f"{INSTANCE_PREFIX}{s.name} ({', '.join(pins)});")


def ctl_source() -> Path:
    return Path(__file__).parent / "data" / f"{CTL_MODULE}.sv"


def prepare(root: Path, module: str, srcs: list[Path], work: Path,
            values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write ``work/asp_port_checks.sv`` for a run of ``module``'s bench and return
    ``{"sources": [...] to append to the run's sources, "note": str, "plan": Plan}``.
    The checker modules are added unless ``srcs`` holds them already. ``values``: the
    run's parameter values (:func:`plan`)."""
    pl = plan(root, module, srcs, values=values)
    text = bind_text(pl)
    path = Path(work) / BIND_FILE
    if not text:
        path.unlink(missing_ok=True)
        return {"sources": [], "note": pl.note(), "plan": pl}
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:  # unchanged: the build stays cached
        path.write_text(text)
    have = {Path(s).name for s in srcs}
    extra = [p for p in (*prove.checkers(), ctl_source()) if p.name not in have]
    return {"sources": [*extra, path], "note": pl.note(), "plan": pl}


_FAILED = re.compile(r"Assertion failed in (\S+?)\.(" + re.escape(INSTANCE_PREFIX)
                     + r"\w+?)(?:\.e\[(\d+)\]\.u)?\.(\w+)")
_TIME = re.compile(r"^\[(\d+)\]")
_MEANING = {
    "m_valid_held": "the bench (the stream's source) dropped valid before ready took the "
                    "element",
    "m_data_stable": "the bench changed the payload while valid waited for ready",
    "a_valid_held": "the module dropped valid before ready took the element",
    "a_data_stable": "the module changed the payload while valid waited for ready",
    "a_reset_low": "the module's valid was high in the first cycle after reset",
}


def explain(log: str, module: str) -> str | None:
    """A sentence for a run that a port checker stopped (None when none did)."""
    for line in log.splitlines():
        m = _FAILED.search(line)
        if not m:
            continue
        stream, what = m.group(2)[len(INSTANCE_PREFIX):], m.group(4)
        elem = f"[{m.group(3)}]" if m.group(3) is not None else ""
        t = _TIME.match(line.strip())
        when = f" at {int(t.group(1)) / 1000:.3f}".rstrip("0").rstrip(".") + " ns" if t else ""
        why = _MEANING.get(what, what)
        return (f"stream checker on port stream {stream!r}{elem} of {module}{when}: {what}: "
                f"{why} "
                "(verify/portchk; a bench must hold valid and the payload until ready, "
                "flow.tb.Bench.send does; a deliberate violation is waived in study.toml "
                "[sim] stream_waivers with a reason)")
    return None


def notes(prepared: dict[str, Any], log: str) -> list[str]:
    """The record notes of one run: what :func:`prepare` bound and, when no edge sampled
    the reset low, that the run's assertions stayed off."""
    out = [prepared["note"]]
    if NEVER_ARMED in log:
        out.append("NO ASSERTION CHECKED: no clock edge sampled rst_n low, so the run's "
                   "assertions stayed off (asp_sim_assert_ctl)")
    return out
