"""Golden model of ``rtl/mc_cmd.sv``: stage I, the command generator (combinational)."""

from __future__ import annotations

from typing import Any


def arbitrate(x: dict[str, int], p: dict[str, Any]) -> dict[str, int]:
    """This cycle's bus commands, events and pending commands from the registered picks
    (``c_v``, ``c_bank``, ``c_col``, ``r_v``, ``r_bank``, ``r_row``), the state now
    (``bank_open``, ``bank_act_ok``, ``bank_rd_ok``, ``bank_pre_ok``, ``act_ok_bg``,
    ``rd_ok_bg``, masks) and the refresh request (``ref_valid``, ``ref_is_ref``, ``busy``)."""

    def bit(mask: int, i: int) -> bool:
        return bool(mask >> i & 1)

    ba = p["BA_W"]
    r_act = not bit(x["bank_open"], x["r_bank"])  # ACT on a closed bank, PRE on an open one
    col_legal = bit(x["bank_rd_ok"], x["c_bank"]) and bit(x["rd_ok_bg"], x["c_bank"] >> ba)
    row_legal = ((bit(x["bank_act_ok"], x["r_bank"]) and bit(x["act_ok_bg"], x["r_bank"] >> ba))
                 if r_act else bit(x["bank_pre_ok"], x["r_bank"]))
    busy, ref = bool(x["busy"]), bool(x["ref_valid"])
    col_go = bool(x["c_v"]) and not busy and col_legal
    row_go = (bool(x["r_v"]) and not busy and row_legal
              and not (col_go and x["c_bank"] == x["r_bank"])
              and (bool(p["DUAL_CMD"]) or not col_go))
    if ref:
        row_cmd = p["ROW_REF"] if x["ref_is_ref"] else p["ROW_PREA"]
        bank, addr = 0, 0
    else:
        row_cmd = p["ROW_ACT"] if r_act else p["ROW_PRE"]
        bank, addr = x["r_bank"], x["r_row"]
    ev = {"EV_ACT": row_go and r_act, "EV_PRE": row_go and not r_act,
          "EV_PREA": ref and not x["ref_is_ref"], "EV_REF": ref and x["ref_is_ref"],
          "EV_RD": col_go, "EV_ROW": row_go, "EV_BUSY": busy,
          "EV_DROP": not busy and ((x["c_v"] and not col_legal) or (x["r_v"] and not row_legal)),
          "EV_YIELD": bool(x["r_v"]) and not busy and row_legal and not row_go}
    return {"row_valid": int(ref or row_go), "row_cmd": row_cmd, "row_bank": bank,
            "row_addr": addr, "col_valid": int(col_go), "col_bank": x["c_bank"],
            "col_addr": x["c_col"],
            "cmd_ev": sum(int(bool(v)) << p[k] for k, v in ev.items()),
            "row_pend": int(bool(x["r_v"])), "act_pend": int(bool(x["r_v"])),
            "rd_pend": int(bool(x["c_v"]))}
