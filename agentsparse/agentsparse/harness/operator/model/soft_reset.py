"""Golden model of ``rtl/op_soft_reset.sv``: the slot's soft reset, cycle by cycle.

The host writes 1 to ``SOFT_RESET`` (``model/csr.py``). The module sees the write on the
AXI-Lite slave's handshakes (op_csr drops it) and walks the states

    IDLE -> QUIESCE (everything passes; the output is cut once no beat of it is pending,
            requests once none is pending or after QUIESCE_MAX cycles, the one pending
            then kept from a copy until taken)
         -> FLUSH (the unit held in reset, its input and responses taken and dropped;
            one zero beat with last for every output frame
            the call still owes; wait until the resident port and the feeder are quiet)
         -> ENDCALL (done to the shell if a call was running; unit still in reset)
         -> RELEASE (unit out of reset) -> IDLE

and keeps the shell busy (its drain-idle input low) from QUIESCE to RELEASE, so no START
is taken before the unit is back.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

IDLE, QUIESCE, FLUSH, ENDCALL, RELEASE = range(5)
QUIESCE_MAX = 256  # cycles a pending request may hold the cut
WORD = 0x018 >> 2  # SOFT_RESET's word index


def soft_reset(cycles: Iterable[dict[str, Any]], frames_bits: int = 32) -> list[dict[str, int]]:
    """Per cycle, the module's outputs for the inputs of that cycle (missing keys are 0;
    ``res_occ`` a count, ``awaddr`` a byte address, the rest bits): ``unit_rst_n``,
    ``u_start``, ``done``, ``drain_idle_sr``, ``in_ready``, ``u_in_valid``, ``rsp_ready``,
    ``u_rsp_valid``, ``req_valid`` (and, while it is valid, ``req_addr``, ``req_beats``,
    ``req_tag``), ``u_req_ready``, ``out_valid``, ``out_last``,
    ``out_zero`` (out_data is zero), ``u_out_ready`` and ``state``. A cycle with ``rst_n``
    0 resets the state at its end."""
    mask = (1 << frames_bits) - 1
    st = awaddr = wbit = req_cut = out_cut = call = seen = left = wait = 0
    owed, copy = 0, (0, 0, 0)  # after the cut: the request owed, its copy
    unit_rst = 0  # unit_rst_n is a register: low the cycle after a reset cycle
    out = []
    for ev in cycles:
        def g(k: str, d: Any = 0, ev: dict[str, Any] = ev) -> Any:
            return ev.get(k, d)  # a missing input is 0 (or the default named)

        if not g("rst_n", 1):
            out.append({"state": st, "unit_rst_n": unit_rst})
            st = awaddr = wbit = req_cut = out_cut = call = seen = left = wait = 0
            owed, copy = 0, (0, 0, 0)
            unit_rst = 0
            continue
        do_write = (not g("s_awready", 1)) and (not g("s_wready", 1)) and (
            not g("s_bvalid") or g("s_bready"))
        request = do_write and awaddr == WORD and wbit
        quiet = (not owed and not g("res_arvalid") and g("res_occ", 0) == 0
                 and not g("rsp_valid") and g("feed_idle", 1))
        sr = st != IDLE
        drop = sr and st != QUIESCE
        give_up = st == QUIESCE and wait == QUIESCE_MAX - 1
        o: dict[str, int] = {"state": st}
        o["unit_rst_n"] = unit_rst
        o["u_start"] = int(bool(g("start")) and not sr)
        o["done"] = int(bool(g("u_done")) or (st == ENDCALL and bool(call)))
        o["drain_idle_sr"] = int(bool(g("drain_idle", 1)) and not sr)
        o["in_ready"] = 1 if drop else int(bool(g("u_in_ready")))
        o["u_in_valid"] = int(bool(g("in_valid")) and not drop)
        o["rsp_ready"] = 1 if drop else int(bool(g("u_rsp_ready")))
        o["u_rsp_valid"] = int(bool(g("rsp_valid")) and not drop)
        unit_req = (g("u_req_addr", 0), g("u_req_beats", 0), g("u_req_tag", 0))
        o["req_valid"] = owed if req_cut else int(bool(g("u_req_valid")))
        if o["req_valid"]:
            o["req_addr"], o["req_beats"], o["req_tag"] = copy if req_cut else unit_req
        o["u_req_ready"] = int(bool(g("req_ready")) and not req_cut)
        if out_cut:
            o["out_valid"] = int(st == FLUSH and left != 0)
            o["out_last"], o["out_zero"] = 1, 1
        else:
            o["out_valid"], o["out_last"] = int(bool(g("u_out_valid"))), int(bool(g("u_out_last")))
            o["out_zero"] = int(not g("u_out_data"))
        o["u_out_ready"] = int(bool(g("out_ready")) and not out_cut)
        out.append(o)
        # next state
        fire_out = o["out_valid"] and g("out_ready")
        n_awaddr = (g("s_awaddr", 0) >> 2) if (g("s_awvalid") and g("s_awready", 1)) else awaddr
        n_wbit = (g("s_wdata", 0) & 1) if (g("s_wvalid") and g("s_wready", 1)) else wbit
        n_req_cut = req_cut or give_up or (st == QUIESCE and (not g("u_req_valid")
                                                              or g("req_ready")))
        n_out_cut = out_cut or (st == QUIESCE and (not g("u_out_valid") or g("out_ready")))
        n_owed = (int(owed and not g("req_ready")) if req_cut
                  else int(bool(g("u_req_valid")) and not g("req_ready")))
        n_copy = unit_req if (not req_cut and g("u_req_valid")) else copy
        n_wait = (wait + 1) % QUIESCE_MAX if st == QUIESCE else 0  # (an 8-bit count)
        n_call = int(bool(call or g("start")) and not o["done"])
        n_seen = 0 if g("start") else (seen + int(bool(fire_out and o["out_last"]))) & mask
        n_left, n_st = left, st
        if st == IDLE and request:
            n_st = QUIESCE
        elif st == QUIESCE and n_req_cut and n_out_cut:
            owed = g("frames", 0) - n_seen  # counting a frame ending in this very cycle
            n_st, n_left = FLUSH, (owed if n_call and owed > 0 else 0)
        elif st == FLUSH:
            if fire_out:
                n_left = (left - 1) & mask
            if n_left == 0 and quiet:
                n_st = ENDCALL
        elif st == ENDCALL:
            n_st = RELEASE
        elif st == RELEASE:
            n_st, n_req_cut, n_out_cut = IDLE, 0, 0
        st, awaddr, wbit, req_cut, out_cut = n_st, n_awaddr, n_wbit, int(n_req_cut), int(n_out_cut)
        call, seen, left, wait = n_call, n_seen, n_left, n_wait
        owed, copy = n_owed, n_copy
        unit_rst = int(st not in (FLUSH, ENDCALL))  # from the next state, registered
    return out


def eng_gate(cycles: list[dict[str, int]]) -> list[dict[str, int]]:
    """Golden of ``rtl/op_eng_sr_gate.sv`` (one engine's read port during a soft reset),
    cycle by cycle: inputs ``hold``, ``u_req_valid``, ``u_req_addr``, ``u_req_beats``,
    ``u_req_tag``, ``req_ready``, ``rsp_valid``, ``u_rsp_ready``, ``occupancy``,
    ``arvalid`` (absent: 0; ``rst_n`` 0 resets); outputs the adapter-side request, the
    two readies, ``u_rsp_valid`` and ``quiet``."""
    out = []
    pend, copy = 0, (0, 0, 0)
    for c in cycles:
        def g(k: str, d: int = 0, c: dict[str, int] = c) -> int:
            return int(c.get(k, d))

        if not g("rst_n", 1):
            pend, copy = 0, (0, 0, 0)
            out.append({"req_valid": 0, "u_req_ready": 0, "rsp_ready": 1, "u_rsp_valid": 0,
                        "quiet": 1})
            continue
        hold = g("hold")
        req = copy if hold else (g("u_req_addr"), g("u_req_beats"), g("u_req_tag"))
        o = {"req_valid": pend if hold else g("u_req_valid"), "req_addr": req[0],
             "req_beats": req[1], "req_tag": req[2],
             "u_req_ready": int(g("req_ready") and not hold),
             "rsp_ready": 1 if hold else g("u_rsp_ready"),
             "u_rsp_valid": int(g("rsp_valid") and not hold),
             "quiet": int(not pend and g("occupancy") == 0 and not g("arvalid")
                          and not g("rsp_valid"))}
        out.append(o)
        if hold:
            pend = int(pend and not g("req_ready"))
        else:
            pend = int(g("u_req_valid") and not g("req_ready"))
            if g("u_req_valid"):
                copy = (g("u_req_addr"), g("u_req_beats"), g("u_req_tag"))
    return out


def wr_gate(cycles: list[dict[str, int]], max_pend: int = 32) -> list[dict[str, int]]:
    """Golden of ``rtl/op_wr_sr_gate.sv`` (a unit's write port during a soft reset), cycle
    by cycle. Inputs: ``hold``; the unit's request ``u_wr_valid``, ``u_wr_addr``,
    ``u_wr_beats``; the adapter's ``wr_ready``; the unit's beat ``u_wr_dvalid``,
    ``u_wr_data``, ``u_wr_dstrb``, ``u_wr_dlast``; the adapter's ``wr_dready`` and
    ``wr_pending`` (absent: 0; ``rst_n`` 0 resets). Outputs: the adapter-side request and
    beat, the unit-side readies and ``quiet``.

    What the hold does to a write in flight (the write channel stays legal):

    - a request the unit was showing, untaken, when the hold began stays on the adapter's
      input with its payload until taken (as the read gate's), no other request passes;
    - every burst the adapter took (``bursts``: its beat count, in order) gets all its
      beats: a beat the unit was showing, untaken, is kept with its data until taken;
      every beat the unit no longer gives is a filler with no byte enabled (data 0,
      strobe 0: written to no byte), ``wr_dlast`` on the burst's last beat by count;
    - a beat the unit showed with no burst taken or requested for it was never on the
      AXI channel (the adapter passes a beat only after its burst's AW) and is dropped;
      outside a hold a beat is shown to the adapter only once its burst was taken, so the
      adapter is never shown a beat the hold would withdraw;
    - ``quiet``: no request or beat owed, no burst short of beats and every burst
      acknowledged (``wr_pending`` 0: every B taken, the adapter takes each at once)."""
    out = []
    rq, rq_copy = 0, (0, 0)
    bt, bt_copy = 0, (0, 0, 0)
    bursts: list[int] = []  # beats of each burst taken and not yet given all its beats
    sent = 0  # beats given of the front burst
    for c in cycles:
        def g(k: str, d: int = 0, c: dict[str, int] = c) -> int:
            return int(c.get(k, d))

        if not g("rst_n", 1):
            rq, rq_copy, bt, bt_copy, bursts, sent = 0, (0, 0), 0, (0, 0, 0), [], 0
            out.append({"wr_valid": 0, "u_wr_ready": 0, "wr_dvalid": 0, "u_wr_dready": 0,
                        "quiet": 1})
            continue
        hold, front = g("hold"), bool(bursts)
        o: dict[str, int] = {}
        if hold:
            o["wr_valid"], (o["wr_addr"], o["wr_beats"]) = rq, rq_copy
            o["wr_dvalid"] = int(front)  # the copy or a filler, for a taken burst only
            if bt:
                o["wr_data"], o["wr_dstrb"], o["wr_dlast"] = bt_copy
            else:
                o["wr_data"], o["wr_dstrb"] = 0, 0
                o["wr_dlast"] = int(front and sent + 1 == bursts[0])
        else:
            o["wr_valid"], o["wr_addr"], o["wr_beats"] = (g("u_wr_valid"), g("u_wr_addr"),
                                                          g("u_wr_beats"))
            # a beat reaches the adapter only once its burst was taken (it could not
            # take it before), so none it was shown is withdrawn when a hold begins
            o["wr_dvalid"], o["wr_data"] = int(bool(g("u_wr_dvalid")) and front), g("u_wr_data")
            o["wr_dstrb"], o["wr_dlast"] = g("u_wr_dstrb"), g("u_wr_dlast")
        o["u_wr_ready"] = int(g("wr_ready") and not hold)
        o["u_wr_dready"] = int(g("wr_dready") and not hold)
        o["quiet"] = int(not rq and not bt and not front and g("wr_pending") == 0)
        out.append(o)
        req_fire = o["wr_valid"] and g("wr_ready")
        beat_fire = o["wr_dvalid"] and g("wr_dready")
        if hold:
            rq = int(rq and not g("wr_ready"))
            bt = int(bt and not g("wr_dready") and (front or bool(o["wr_valid"])))
        else:
            rq = int(g("u_wr_valid") and not g("wr_ready"))
            bt = int(g("u_wr_dvalid") and not g("wr_dready"))
            if g("u_wr_valid"):
                rq_copy = (g("u_wr_addr"), g("u_wr_beats"))
            if g("u_wr_dvalid"):
                bt_copy = (g("u_wr_data"), g("u_wr_dstrb"), g("u_wr_dlast"))
        if beat_fire and front:
            sent += 1
            if sent == bursts[0]:
                bursts.pop(0)
                sent = 0
        if req_fire:
            if len(bursts) >= max_pend:
                raise AssertionError("more bursts than the adapter keeps pending")
            bursts.append(o["wr_beats"])
    return out
