"""``asp memplan``: where a design's residents (weights, a KV cache, tables) go on the card's
memories, whether they fit, how many masters of what width that takes, the bytes a token
on each memory and the bandwidth-bound tokens-a-second ceiling with its binding
constraint (``docs/memplan.md``).

- :mod:`.card`: the card data file (``data/u280.toml``), each number with its source;
- :mod:`.spec`: the plan file (TOML), parameters, sweep, units and residents;
- :mod:`.place`: greedy placement, capacity refusal, bank-trap offsets;
- :mod:`.ceiling`: bytes a token and the ceiling;
- :mod:`.link`: ``sp=`` lines and the operator shell's engine options;
- :mod:`.report`: text and JSON.

Stdlib only (the operator engine check imports the harness when asked for).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import card as card_mod
from . import spec
from .ceiling import ceiling
from .link import OPERATOR_SHELL_PCS
from .place import place, summary


def run(plan_path: str | Path, fixed: dict[str, Any] | None = None,
        card: str | Path | None = None) -> tuple[spec.Plan, list[dict[str, Any]]]:
    """Every sweep point of the plan, placed and priced: ``(plan, results)``."""
    plan = spec.load(plan_path)
    c = card_mod.load(card or plan.card)
    reserve = [OPERATOR_SHELL_PCS] if plan.shell == "operator" else []
    results = []
    for pt in spec.points(plan, fixed):
        pl = place(pt, c, reserve)
        res = evaluate_placed(pt, c, pl)
        results.append(res)
    return plan, results


def evaluate_placed(pt: spec.Point, c: card_mod.Card, pl: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "values": pt.values, "ok": pl.ok, "refusals": pl.refusals, "warnings": pl.warnings,
        "card": c.name,
        "regions": [{"resident": r.resident, "shard": r.shard, "memory": r.memory,
                     "base": r.base, "bytes": r.bytes, "master": r.master,
                     "read_per_token": r.read} for r in pl.regions],
        "masters": [{"name": m.name, "unit": m.unit, "instance": m.instance,
                     "memory": m.memory.name, "width": pt.units[m.unit].width,
                     "clock_mhz": pt.units[m.unit].clock_mhz,
                     "residents": sorted({r.resident for r in m.regions}),
                     "assumed": list(m.assumed)}
                    for m in pl.masters],
        "capacity": summary(pl),
        "inputs": {k: {"kind": v[0], "source": v[1]} for k, v in pt.sources.items()},
        "_point": pt, "_placement": pl,
    }
    if pl.ok:
        out.update(ceiling(pt, c, pl))
    return out


def public(result: dict[str, Any]) -> dict[str, Any]:
    """A result without its in-memory objects (for JSON)."""
    return {k: v for k, v in result.items() if not k.startswith("_")}
