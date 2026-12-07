"""Negative-control runs and the separation line (``docs/system-check.md``, "Negative
controls").

Each control plants one fault of :mod:`.faults` in the emulator and re-runs the
teacher-forced check on the same run directory, stopping at the first judgment that fails
there and held in the clean run. It is **caught** when there is one; the record names the
step, layer and probe that caught it and the block error the fault left there after the
check's tie explanation. A control that is not caught is a **blind spot** at this
tolerance, reported with the largest error it produced, so a reader sees how far below
the rule it fell. A control that names an op or quantiser the
emulator does not have, or that never changed anything, could not be applied: a gap.

The **separation line** sets the clean run's largest block error after ties, the rule
(``block_rel``) and the smallest error among the controls caught side by side; a rule
that does not lie between the first and the third is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..errors import BridgeError
from .faults import Fault, library, parse
from .teacher import Driver, Result


@dataclass
class Control:
    spec: str
    status: str                  # "caught", "not caught", "not applied"
    where: dict[str, Any] | None
    error: float | None
    reason: str = ""
    blocks_judged: int = 0       # blocks the control run judged before it stopped
    error_ulp: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"control": self.spec, "status": self.status, "caught_at": self.where,
                "error": self.error, "error_ulp": self.error_ulp, "reason": self.reason,
                "blocks_judged": self.blocks_judged}


def _applicable(f: Fault, driver: Driver) -> str:
    ops = getattr(driver.emu, "OPS", {})
    if f.op is not None and f.op not in ops:
        return f"the emulator declares no op {f.op}"
    if f.quantiser is not None and f.quantiser not in driver.m.quantisers:
        return f"the manifest declares no quantiser {f.quantiser}"
    if f.layer is not None and not 0 <= f.layer < driver.m.layers:
        return f"layer {f.layer} is outside 0..{driver.m.layers - 1}"
    if driver.block is None:
        return "no block-input probe in the run"
    return ""


def specs(which: str, driver: Driver) -> list[str]:
    """The controls ``--controls default|all|none`` names."""
    if which == "none":
        return []
    if which == "default":
        return list(driver.m.controls)
    if which == "all":
        out = list(driver.m.controls)
        have = {s.split(":", 1)[0] for s in out}
        out += [s for s in library(driver.emu, driver.m) if s.split(":", 1)[0] not in have]
        return out
    raise BridgeError(f"--controls {which!r}: default, all or none")


def _max_err(res: Result) -> float:
    """The largest block error left after the check's tie explanation."""
    return max((b.err["inf_rel"] for b in res.blocks), default=0.0)


def _max_ulp(res: Result) -> int:
    return max((int(b.err["ulp"]) for b in res.blocks), default=0)


def _new_failure(res: Result, clean: Result) -> tuple[dict[str, Any], float, int] | None:
    """The first judgment that fails in the control run and held in the clean one: where,
    and the block error the fault produced there."""
    bad_b = {(b.step, b.layer) for b in clean.blocks if b.verdict == "fail"}
    blk = next((b for b in res.blocks if b.verdict == "fail" and (b.step, b.layer)
                not in bad_b), None)
    clean_s = {x.step: x for x in clean.steps}
    st = next((x for x in res.steps if (x.input == "differs" and clean_s[x.step].input !=
                                        "differs") or (x.token == "fail" and
                                                       clean_s[x.step].token != "fail")), None)
    if blk is not None and (st is None or blk.step <= st.step):
        return ({"step": blk.step, "layer": blk.layer, "probe": blk.failed, "why": blk.why},
                blk.err["inf_rel"], int(blk.err["ulp"]))
    if st is not None:
        what = "block input of layer 0" if st.input == "differs" else "token"
        return ({"step": st.step, "layer": None, "probe": what, "why": "differs"},
                _max_err(res), _max_ulp(res))
    over = {b["quantiser"] for b in clean.budgets if not b["ok"]}
    q = next((b for b in res.budgets if not b["ok"] and b["quantiser"] not in over), None)
    if q is not None:
        return ({"step": None, "layer": None, "probe": f"tie budget {q['quantiser']}",
                 "why": "tie rate above its bound"}, _max_err(res), _max_ulp(res))
    return None


def run(driver: Driver, steps: list[int], spec: str, clean: Result) -> Control:
    """One control (module docstring), judged against the clean run's result."""
    f = parse(spec)
    why = _applicable(f, driver)
    if why:
        return Control(spec, "not applied", None, None, why)
    try:
        res = driver.check(steps, [f], stop_after=clean)
    except BridgeError as exc:
        return Control(spec, "not applied", None, None, str(exc))
    if f.applied == 0:
        return Control(spec, "not applied", None, None, "the fault changed nothing in the "
                       "checked steps")
    hit = _new_failure(res, clean)
    if hit is not None:
        return Control(spec, "caught", hit[0], hit[1], blocks_judged=len(res.blocks),
                       error_ulp=hit[2])
    why = "every block met its rule with the fault planted"
    if f.kind == "round_rule":
        return _round_rule(driver, spec, f, res, clean, why)
    return Control(spec, "not caught", None, _max_err(res), why,
                   blocks_judged=len(res.blocks), error_ulp=_max_ulp(res))


def _round_rule(driver: Driver, spec: str, f: Fault, res: Result, clean: Result,
                why: str) -> Control:
    """A rounding-rule control the run's own data did not catch: the kernel's rule
    vector, where the run carries one, is the check of the rule."""
    from . import rules

    q = f.quantiser
    if q in driver.run.rule_vectors():
        vec = [r for r in rules.kernel_vectors(driver, [parse(spec)]) if r["quantiser"] == q]
        if vec and vec[0]["differ"]:
            return Control(spec, "caught", {"step": None, "layer": None,
                                            "probe": f"rule vector {q}",
                                            "why": f"{vec[0]['differ']} of "
                                                   f"{vec[0]['values']} codes differ"},
                           None, blocks_judged=len(res.blocks))
    h = clean.halves().get(q, {"seen": 0, "observed": 0})
    return Control(spec, "not caught", None, _max_err(res),
                   f"{why}; the two rules differ only at an exact k + 1/2: this run holds "
                   f"{h['seen']} exact halves at {q} ({h['observed']} where its codes were "
                   "compared) and no rule vector for it, so the kernel's rule is not "
                   "exercised (the emulator's rule self-test sees the fault)",
                   blocks_judged=len(res.blocks), error_ulp=_max_ulp(res))


def separation(clean: Result, controls: list[Control], cls: str = "fp-library",
               tol: Any = None, block_rel: float | None = None) -> dict[str, Any]:
    """The separation line (module docstring), in the block probe's own rule: the block
    error against ``block_rel`` for ``fp-library``, the ulp distance against the ulp bound
    for ``fp-basic``, bit-equality (rule 0) for ``exact``."""
    ok_blocks = [b for b in clean.blocks if b.verdict != "fail"]
    caught = [c for c in controls if c.status == "caught"]
    if cls == "fp-basic":
        rule = float(tol.ulp if tol is not None else 0)
        clean_max = float(max((b.err["ulp"] for b in ok_blocks), default=0))
        errs = [float(c.error_ulp) for c in caught if c.error_ulp is not None]
        unit = "ulp"
    else:
        rule = (float(block_rel) if block_rel is not None else tol.block_rel) \
            if cls == "fp-library" else 0.0
        clean_max = max((b.err["inf_rel"] for b in ok_blocks), default=0.0)
        errs = [c.error for c in caught if c.error is not None]
        unit = "relative" if cls == "fp-library" else "relative (rule: equal)"
    weakest = min(errs) if errs else None
    rel = [c.error for c in caught if c.error is not None]
    ulp = [float(c.error_ulp) for c in caught if c.error_ulp is not None]
    flag = ""
    if clean_max > rule:
        flag = "the clean run's largest error is above the rule"
    elif weakest is not None and weakest <= rule:
        flag = "a caught control's error is within the rule (caught by codes, not the rule)"
    return {"clean_max": clean_max, "rule": rule, "weakest_control": weakest,
            "flag": flag, "class": cls, "unit": unit,
            "weakest_control_rel": min(rel) if rel else None,
            "weakest_control_ulp": min(ulp) if ulp else None}


__all__ = ["Control", "run", "separation", "specs"]
