"""Link-time memory binding of a placed plan: one ``sp=<cu>.<argument>:<MEMORY>`` line per
master (the format of the operator kernel's link configuration,
``harness/operator/fpga/build.py`` ``link_cfg``), and for the operator shell the
``asp deploy build`` engine options that bind an engine array the same way
(``harness/operator/engines.py``: engine k's master ``e<k>_mem`` on one pseudo-channel)."""

from __future__ import annotations

from .place import Placement
from .spec import Plan, PlanError, Point

OPERATOR_SHELL_PCS = "HBM[0:7]"  # the operator shell's own masters (engines.DEFAULT_FIRST_PC)


def connectivity(plan: Plan, pl: Placement) -> str:
    """The ``[connectivity]`` section binding every master of the plan to its memory."""
    if not pl.ok:
        raise PlanError("the plan was refused; there is nothing to bind")
    cu = f"{plan.kernel}_1"
    lines = []
    for m in pl.masters:
        lines.append(f"sp={cu}.{m.name}:{m.memory.name}")
        for a in sorted(set(m.assumed)):
            lines.append(f"# {m.name} shares {m.memory.name} by declaration: {a}")
    return "[connectivity]\n" + "\n".join(lines) + "\n"


def engine_options(plan: Plan, point: Point, pl: Placement) -> list[str]:
    """``--engines UNIT=N --engine-pcs ...`` for each unit marked ``engines`` (operator
    shell), checked with the engine array's own rules; a master of an engine on another
    memory than HBM has no port in today's shell and is named as a gap."""
    if plan.shell != "operator":
        return []
    from agentsparse.harness.operator.engines import EngineSpec  # numpy: only when asked

    out = []
    for u in point.units.values():
        if not u.engines:
            continue
        hbm = sorted((m for m in pl.masters if m.unit == u.name and m.key[2] == "HBM"),
                     key=lambda m: m.instance)
        if len(hbm) != u.count:
            raise PlanError(f"unit {u.name}: an engine array has one HBM master per engine; "
                            f"the plan gives {len(hbm)} for {u.count} engines")
        for k, m in enumerate(hbm):
            if m.name != f"e{k}_mem":
                raise PlanError(f"unit {u.name}: the operator shell names engine {k}'s "
                                f"argument e{k}_mem, the plan {m.name!r} (args = "
                                '{ HBM = "e{k}_mem" })')
        pcs = [m.memory.index for m in hbm]
        EngineSpec(unit=u.engines, n=u.count, slot=1, pcs=pcs)  # raises on what it refuses
        out.append(f"--engines {u.engines}={u.count} --engine-pcs {','.join(map(str, pcs))}")
        other = [m for m in pl.masters if m.unit == u.name and m.key[2] != "HBM"]
        if other:
            out.append(f"# gap: {len(other)} master(s) of {u.name} on "
                       f"{sorted({m.memory.name for m in other})} have no port in the "
                       "operator shell's engine array (one HBM master per engine today)")
    return out
