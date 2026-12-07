"""Golden model of ``rtl/mc_bank.sv``: the controller's view of one bank, now and as it
will be next cycle if the pending commands issue."""

from __future__ import annotations

from typing import Any

from .timers import Timer


class BankModel:
    def __init__(self, p: dict[str, Any], b: int) -> None:
        self.b = b
        self.open, self.row = False, 0
        self.rcd, self.ras, self.rc = Timer(p["T_RCD"]), Timer(p["T_RAS"]), Timer(p["T_RC"])
        self.rp, self.rtp = Timer(p["T_RP"]), Timer(p["T_RTP"])

    def _mine(self, x: dict[str, int], kind: str) -> tuple[bool, bool, bool]:
        """(act, pre, rd) of this bank, issued (``kind="fire"``) or pending (``"pend"``)."""
        row_hit = x["row_bank"] == self.b
        rd = bool(x[f"rd_{kind}"]) and x["rd_bank"] == self.b
        if kind == "pend":  # a pending row pick may be an ACT or a PRE: predict both
            row = bool(x["row_pend"]) and row_hit
            return row, row, rd
        act = bool(x["act_fire"]) and row_hit
        pre = bool(x["prea_fire"]) or (bool(x["pre_fire"]) and row_hit)  # PREA: never pending
        return act, pre, rd

    def outputs(self, x: dict[str, int]) -> dict[str, int]:
        act_p, pre_p, rd_p = self._mine(x, "pend")
        open_n = act_p or (self.open and not pre_p)
        return {"open": int(self.open), "row": self.row,
                "act_ok": int(not self.open and self.rp.ok and self.rc.ok),
                "rd_ok": int(self.open and self.rcd.ok),
                "pre_ok": int(self.open and self.ras.ok and self.rtp.ok),
                "open_n": int(open_n),
                "act_ok_n": int(not open_n and self.rp.ok_next(pre_p)
                                and self.rc.ok_next(act_p)),
                "rd_ok_n": int(open_n and self.rcd.ok_next(act_p)),
                "pre_ok_n": int(open_n and self.ras.ok_next(act_p) and self.rtp.ok_next(rd_p))}

    def step(self, x: dict[str, int]) -> None:
        act, pre, rd = self._mine(x, "fire")
        for t in (self.rcd, self.ras, self.rc):
            t.step(act)
        self.rp.step(pre)
        self.rtp.step(rd)
        if act:
            self.open, self.row = True, x["act_row"]
        elif pre:
            self.open = False


def bank_trace(inputs: list[dict[str, int]], p: dict[str, Any], b: int = 0
               ) -> list[dict[str, int]]:
    """Outputs of bank ``b`` in each cycle for per-cycle inputs: issued commands
    (``act_fire``, ``pre_fire``, ``prea_fire``, ``rd_fire``), pending ones (``row_pend``:
    an ACT or a PRE on ``row_bank``; ``rd_pend``; a PREA is never pending: it issues while
    the scheduler waits)
    and ``row_bank``, ``act_row``, ``rd_bank``."""
    m, out = BankModel(p, b), []
    for x in inputs:
        out.append(m.outputs(x))
        m.step(x)
    return out
