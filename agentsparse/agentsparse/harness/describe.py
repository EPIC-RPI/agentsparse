"""``asp harness describe [NAME]``: what a unit in a harness must look like, printed before
the contract's Interface section is written (the harness constrains the interface, and its
starter comes after the contract).

Built from the package, so it cannot drift: the ports are the harness baseline unit's (every
unit in the harness has the same ports), the parameters are the harness's own
``model/config.py`` (header macro, name, default; the settable ones are its ``PARAMS``), and
the baseline is the registered one. A few sentences per harness say what the code cannot
(width rules, how a study sets the parameters, the traffic and how the baseline compares);
the harness contract (``docs/contracts/harness.md``, one section per harness) is the full
text.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

from . import DEFAULT_BASELINES, harness_names, parameter_macros

HERE = Path(__file__).resolve().parent
# harness name -> its package directory under agentsparse/harness
PACKAGES = {"memory-path": "memory_path", "stream": "stream", "operator": "operator",
            "mem-ctrl": "mem_ctrl", "replay": "replay"}
# where each baseline's RTL is, relative to agentsparse/harness
BASELINE_RTL = {"replay": "cells/rtl"}


def _mem_ctrl_slots() -> list[tuple[str, str, str]]:
    from .mem_ctrl.model import config

    p = config.params()  # the slot modules the harness places (its RD_SLOT, REQ_SLOT)
    return [("a read-data slot unit (RD_SLOT)", "mem_ctrl/rtl", str(p["RD_SLOT"])),
            ("a request slot unit (REQ_SLOT)", "mem_ctrl/rtl", str(p["REQ_SLOT"]))]


# Harnesses with more than one kind of unit, each kind with the module whose ports it has:
# (kind, its RTL directory under agentsparse/harness, module). The others have one kind,
# the baseline's.
KINDS: dict[str, object] = {
    "mem-ctrl": _mem_ctrl_slots,
    "replay": lambda: [("a combinational cell (latency 0)", "cells/rtl", "mul_exact"),
                       ("a pipelined cell (latency: its LATENCY localparam)", "cells/rtl",
                        "mul_exact_p2")],
}

SETTING = ("A study sets them in its model/config.py PARAMS (the harness default, then the "
           "study's value of the same name, then --set for one run); `asp regress --regen "
           "--through mirror` rewrites the generated headers (hw/rtl/gen/) from it.")

NOTES: dict[str, list[str]] = {
    "stream": [
        "Width rule: IN_W and OUT_W are multiples of 8 in 8..1024, one dividing the other "
        "(the baseline re-cuts IN_W into OUT_W words with asp_width); CFG_W is 1..64. A unit "
        "whose output does not divide its input beat pads OUT_W up to the next width that "
        "does.",
        "A job is one frame and ends with the out_last handshake: every frame emits at "
        "least one output word. The unit has no SV parameters; its golden model provides "
        "job(point, p) and run(words, p).",
        "Traffic: source full | pattern (source_pattern) | random (source_prob); consumer "
        "sink (always ready: measure throughput here) | throttled (throttle) | check "
        "(ready_prob). The traffic is the workload of a run, not a design point.",
        "Baseline st_passthrough: the same input frame through a registered skid stage and "
        "asp_width, under the same traffic. It gives IN_W/OUT_W output words per input "
        "beat; a unit that gives another number per input beat (a reducer, a histogram, a "
        "filter) is not compared like for like by beats-per-cycle ratios: compare cycles "
        "per input beat (1 is the full input rate). `asp harness sim` and the dossier say "
        "so when it applies.",
    ],
    "memory-path": [
        "A unit whose output volume differs from what it reads states its baseline: "
        "study.toml [harness] baseline_job = \"model/<file>.py::<function>\".",
    ],
    "operator": [
        "Optional write port (a unit that writes its resident memory; op_passthrough has "
        "none): output wr_valid, input wr_ready, output wr_addr [ADDR_W], output wr_beats "
        "[BEATS_W], output wr_dvalid, input wr_dready, output wr_data [BEAT_W], optional "
        "output wr_dstrb [BEAT_BYTES], output wr_dlast, input wr_pending [`OP_WR_PEND_W] "
        "(op_wr_params.svh); the kernel adds op_wr_adapter on a write master.",
    ],
}


class DescribeError(ValueError):
    pass


_PORT = re.compile(r"^\s*(input|output|inout)\s+(?:wire\s+|logic\s+|reg\s+)?"
                   r"((?:\[[^\]]+\]\s*)*)([A-Za-z_]\w*)\s*,?\s*(?://.*)?$")


def ports(baseline: str, name: str, rel: str | None = None) -> list[tuple[str, str, str]]:
    """``(direction, width, port)`` of a module's ANSI port list (default: the harness's
    baseline unit, in the harness's rtl/)."""
    rel = rel or BASELINE_RTL.get(name, f"{PACKAGES[name]}/rtl")
    path = HERE / rel / f"{baseline}.sv"
    if not path.is_file():
        return []
    text = path.read_text(errors="replace")
    m = re.search(rf"\bmodule\s+{re.escape(baseline)}\b.*?\((.*?)\);", text, re.S)
    out = []
    for line in (m.group(1) if m else "").splitlines():
        p = _PORT.match(line)
        if p:
            out.append((p.group(1), " ".join(p.group(2).split()), p.group(3)))
    return out


def parameters(name: str) -> list[tuple[str, str, object, bool]]:
    """``(macro, name, default, settable)`` of the harness's generated header."""
    config = importlib.import_module(f"agentsparse.harness.{PACKAGES[name]}.model.config")
    values = config.params()
    settable = set(getattr(config, "PARAMS", {}))
    macros = parameter_macros(name) or {}
    out = [(macro, p, values.get(p), p in settable)
           for macro, p in sorted(macros.items(), key=lambda kv: (kv[1] not in settable, kv[0]))]
    # settable ones no header macro carries (a clock the flow reads): listed too
    unmacroed = sorted(settable - set(macros.values()))
    first_rest = next((i for i, x in enumerate(out) if not x[3]), len(out))
    return out[:first_rest] + [("-", p, values.get(p), True) for p in unmacroed] \
        + out[first_rest:]


def describe(name: str) -> str:
    if name not in PACKAGES:
        raise DescribeError(f"no harness {name!r}; harnesses: {', '.join(harness_names())}")
    baseline = DEFAULT_BASELINES.get(name, "")
    lines = [f"harness {name} (docs/contracts/harness.md, section {name}; "
             f"`asp harness init --harness {name}` writes the starter)",
             f"baseline: {baseline}", ""]
    kinds = KINDS.get(name)
    groups = ([(f"ports of {kind} (as `{module}`):", ports(module, name, rel))
               for kind, rel, module in kinds()] if callable(kinds) else
              [("ports (the baseline's; a unit in this harness has the same):",
                ports(baseline, name))])
    for head, ps in groups:
        if not ps:
            continue
        lines.append(head)
        w = max(len(p) for _, _, p in ps)
        lines += [f"  {d:<7} {p:<{w}} {width}".rstrip() for d, width, p in ps]
        lines.append("")
    params = parameters(name)
    own = [x for x in params if x[3]]
    if own:
        lines.append("parameters a study sets (header macro, name, harness default):")
        wm = max(len(m) for m, *_ in own)
        wn = max(len(p) for _, p, *_ in own)
        lines += [f"  {m:<{wm}}  {p:<{wn}}  {v}" for m, p, v, _ in own]
        lines.append("  " + SETTING)
    rest = list(dict.fromkeys(p for _, p, _, s in params if not s))
    if rest:
        lines.append("  derived or fixed by the harness (in the header, not set): "
                     + ", ".join(rest))
    if params:
        lines.append("")
    for note in NOTES.get(name, []):
        lines.append("- " + note)
    return "\n".join(lines).rstrip() + "\n"
