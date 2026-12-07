"""Golden model of ``rtl/mc_chan.sv``: the timings above one bank, now and predicted."""

from __future__ import annotations

from typing import Any

from .timers import Timer


class ChanModel:
    def __init__(self, p: dict[str, Any]) -> None:
        self.nbg = p["NBG"]
        self.ccd_s, self.rrd_s = Timer(p["T_CCD_S"]), Timer(p["T_RRD_S"])
        self.rfc = Timer(p["T_RFC"])
        self.ccd_l = [Timer(p["T_CCD_L"]) for _ in range(self.nbg)]
        self.rrd_l = [Timer(p["T_RRD_L"]) for _ in range(self.nbg)]
        self.faw = [Timer(p["T_FAW"]) for _ in range(p["FAW_ACTS"])]
        self.ptr = 0

    def outputs(self, x: dict[str, int]) -> dict[str, int]:
        act_p, rd_p = bool(x["act_pend"]), bool(x["rd_pend"])
        act_now = self.rrd_s.ok and self.faw[self.ptr].ok and self.rfc.ok
        act_nxt = (self.rrd_s.ok_next(act_p) and self.faw[self.ptr].ok_next(act_p)
                   and self.rfc.ok_next(False))  # a REF is never pending

        def mask(f: Any) -> int:
            return sum(1 << g for g in range(self.nbg) if f(g))

        return {
            "act_ok_bg": mask(lambda g: act_now and self.rrd_l[g].ok),
            "rd_ok_bg": mask(lambda g: self.ccd_s.ok and self.ccd_l[g].ok),
            "ref_ok": int(self.rfc.ok),
            "act_ok_bg_n": mask(lambda g: act_nxt and self.rrd_l[g].ok_next(
                act_p and x["act_bg"] == g)),
            "rd_ok_bg_n": mask(lambda g: self.ccd_s.ok_next(rd_p) and self.ccd_l[g].ok_next(
                rd_p and x["rd_bg"] == g)),
        }

    def step(self, x: dict[str, int]) -> None:
        act, rd = bool(x["act_fire"]), bool(x["rd_fire"])
        self.ccd_s.step(rd)
        self.rrd_s.step(act)
        self.rfc.step(bool(x["ref_fire"]))
        for g in range(self.nbg):
            self.ccd_l[g].step(rd and x["rd_bg"] == g)
            self.rrd_l[g].step(act and x["act_bg"] == g)
        for k, t in enumerate(self.faw):
            t.step(act and k == self.ptr)
        if act:
            self.ptr = (self.ptr + 1) % len(self.faw)


def chan_trace(inputs: list[dict[str, int]], p: dict[str, Any]) -> list[dict[str, int]]:
    """Outputs in each cycle for per-cycle inputs (``act_fire``, ``rd_fire``, ``ref_fire``,
    ``act_pend``, ``rd_pend``, ``act_bg``, ``rd_bg``); per-group outputs are
    bit masks."""
    m, out = ChanModel(p), []
    for x in inputs:
        out.append(m.outputs(x))
        m.step(x)
    return out
