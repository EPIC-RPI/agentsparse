"""Keep the commands `asp next` prints within the brief's stop tier.

A hint is followed as printed. A command whose default climbs past the stop (``asp regress``
and ``asp sweep`` run through ``synth_fpga`` unless told otherwise) or that runs Vivado at
all (``asp synth``, ``asp fit``, ``asp gls``, ``asp deploy``) would start a vendor tool for
a brief that stops below it, on any host that has the tool. :func:`bound` gives such a
command an explicit ``--through`` at the stop's rung, or replaces it by a line saying the
step is above the stop. Every step's commands pass through it (``advice.steps``).
"""

from __future__ import annotations

import re
import shlex

from agentsparse.project.tiers import ladder_rank

# The lowest tier whose step runs Vivado (the stop must be at or above it for a command
# that reaches Vivado to be printed as it is).
VIVADO = "synth_fpga"
# regress/sweep --through values that run Vivado, by the tier they reach
_THROUGH_TIER = {"synth_fpga": "synth_fpga", "synth": "synth_fpga",
                 "route_fpga": "route_fpga", "route": "route_fpga", "impl": "route_fpga",
                 "seam": "synth_fpga"}  # the seam check follows synthesis
# (hls --through cosim runs no Vivado: Vitis' co-simulation comes before synthesis since
# 2026-11-29, flow/regress.py ORDER)
# the --through rung of a stop tier below Vivado, per flavor (None: no rung of its own)
RUNG = {"rtl": {"model": "golden", "sim_c": "sim_rtl", "est_hls": "sim_rtl",
                "sim_rtl": "sim_rtl", "cosim": "sim_rtl", "est_fpga": "est_fpga"},
        "hls": {"model": "golden", "sim_c": "sim_c", "est_hls": "hls", "sim_rtl": "sim_rtl",
                "cosim": "cosim"}}
OFF_LADDER = frozenset({"eval", "projection"})


def _parts(cmd: str) -> list[list[str]]:
    """The ``asp`` invocations of a printed command (its text before a `   (` comment),
    split at ``&&``; [] for prose such as ``(no harness yet: ...)``."""
    text = cmd.split("   (", 1)[0].strip()
    if not text.startswith("asp "):
        return []
    out = []
    for part in text.split("&&"):
        try:
            toks = shlex.split(part)
        except ValueError:
            toks = part.split()
        if toks and toks[0] == "asp":
            while len(toks) > 2 and toks[1] == "-C":
                toks = [toks[0], *toks[3:]]
            out.append(toks[1:])
    return out


def _arg(toks: list[str], flag: str) -> str | None:
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            return toks[i + 1]
        if t.startswith(flag + "="):
            return t.split("=", 1)[1]
    return None


def vendor_tier(cmd: str) -> str | None:
    """The tier at which ``cmd``, followed as printed, starts Vivado on a host that has it;
    None when it never does."""
    tiers: list[str] = []
    for toks in _parts(cmd):
        sub, rest = (toks[0], toks[1:]) if toks else ("", [])
        if sub in ("regress", "sweep"):
            t = _THROUGH_TIER.get(_arg(rest, "--through") or "synth_fpga")
        elif sub == "synth":
            t = None if "--est" in rest or (rest and rest[0] == "explain") else (
                "route_fpga" if "--impl" in rest else VIVADO)
        elif sub == "fit":
            t = "route_fpga"
        elif sub == "gls":
            # on the Vivado netlist where Vivado is installed, unless told yosys
            t = None if _arg(rest, "--synth") == "yosys" else "sim_gate"
        elif sub in ("deploy", "xclbin"):
            t = "fpga" if rest and rest[0] in ("build", "run") else None
        elif sub == "replay" and rest and rest[0] == "run":
            t = _THROUGH_TIER.get(_arg(rest, "--through") or "synth")
        else:
            t = None
        if t:
            tiers.append(t)
    return min(tiers, key=ladder_rank) if tiers else None


# the highest tier each flavor reaches without Vivado (rtl: the yosys estimate; hls: the
# csynth estimate, Vitis HLS being another tool than Vivado; an hls study that declares
# [cosim]: its Vitis co-simulation, NO_VIVADO_COSIM)
NO_VIVADO_STOP = {"rtl": "est_fpga", "hls": "est_hls"}
NO_VIVADO_COSIM = "cosim"
# an hls study that declares [stall]: the stall step, before sim_rtl in its order, whose
# record is sim_rtl's (harness.stall.step)
NO_VIVADO_STALL = "sim_rtl"
# regress/sweep --through values that reach a tier above a stop without running Vivado
# (the stall step: Verilator on the RTL csynth made, its record at sim_rtl)
_RUNG_TIER = {"cosim": "cosim", "stall": "sim_rtl"}


def rung_tier(cmd: str) -> str | None:
    """The tier an ``asp regress``/``asp sweep`` reaches without Vivado when its
    ``--through`` names such a rung (hls ``cosim``: Vitis' co-simulation; ``stall``: the
    stall step, at ``sim_rtl``), else None."""
    tiers = [_RUNG_TIER[t] for toks in _parts(cmd) if toks and toks[0] in ("regress", "sweep")
             and (t := _arg(toks[1:], "--through") or "") in _RUNG_TIER]
    return max(tiers, key=ladder_rank) if tiers else None


def bound(cmd: str, stop: str | None, flavor: str = "rtl", *, no_vivado: str = "",
          cosim: bool = False, stall: bool = False) -> str:
    """``cmd`` kept within the stop tier ``stop``: unchanged when it reaches no tier above
    the stop (a vendor tool's, or the hls co-simulation, :func:`rung_tier`); an ``asp
    regress``/``asp sweep`` given ``--through`` the stop's rung; else a line saying the
    step is above the stop. ``no_vivado`` (the Limits' words that exclude Vivado): no
    command that runs Vivado is printed, whatever the stop; such a command of an hls study
    that declares ``[cosim]`` (``cosim``) is kept to the co-simulation, not to csynth, and
    one that declares ``[stall]`` (``stall``) to ``sim_rtl``, which runs the stall step."""
    tier = vendor_tier(cmd)
    cap = (NO_VIVADO_COSIM if flavor == "hls" and cosim else
           NO_VIVADO_STALL if flavor == "hls" and stall else
           NO_VIVADO_STOP.get(flavor, "est_fpga"))
    parts = _parts(cmd)
    if no_vivado and tier == "sim_gate" and len(parts) == 1 and parts[0][0] == "gls":
        # gate-level simulation needs no Vivado: of the yosys netlist
        # (a --synth the command already gives is replaced, never followed by another)
        head, sep, comment = cmd.partition("   (")
        head = re.sub(r"\s--synth(?:(?:=|\s+)(?!-)\S+)?(?=\s|$)", "", head.rstrip())
        return bound(head + " --synth yosys" + sep + comment, stop, flavor)
    if no_vivado and tier is not None and ladder_rank(tier) > ladder_rank(cap) and (
            not stop or stop in OFF_LADDER or ladder_rank(stop) > ladder_rank(cap)):
        out = bound(cmd, cap, flavor)
        return out.replace(f"above the brief's stop tier {cap}",
                           f"the brief's Limits say '{no_vivado}'")
    if not stop or stop in OFF_LADDER:
        return cmd
    reach = tier or rung_tier(cmd)
    if reach is None or ladder_rank(reach) <= ladder_rank(stop):
        return cmd
    parts = _parts(cmd)
    rung = RUNG.get(flavor, {}).get(stop)
    if rung and len(parts) == 1 and parts[0][0] in ("regress", "sweep"):
        head, _, comment = cmd.partition("   (")
        toks = head.split()
        i = toks.index("--through") if "--through" in toks else -1
        if 0 <= i < len(toks) - 1:
            toks[i + 1] = rung
        elif i >= 0:
            toks.append(rung)
        else:
            toks.insert(2, f"--through {rung}")
        return " ".join(toks) + (f"   ({comment}" if comment else "")
    bare = cmd.split("   (", 1)[0].strip()
    why = (" (the hls flavor has no rung that stops at the yosys estimate)"
           if flavor == "hls" and stop == "est_fpga" else "")
    runs = ("runs Vivado" if tier else "runs the stall step"
            if rung_tier(cmd) == NO_VIVADO_STALL else "runs the co-simulation")
    return (f"(above the brief's stop tier {stop}: `{bare}` {runs}; not run in this "
            f"study{why})")
