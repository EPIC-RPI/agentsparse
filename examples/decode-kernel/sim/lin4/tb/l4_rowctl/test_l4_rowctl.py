"""cocotb test of hw/rtl/l4_rowctl.sv against model/l4.py::beat_plan: the weight frames
of every test point after their load, with random gaps on w and credit withheld at
random; the header check's verdict and the run's count driven as l4_hcheck and
l4_runctl give them (from their golden functions); per beat taken (and the virtual beat
of a run of no rows) the header, mantissa write, slice, RAM read and descriptor outputs,
and run_cut where a run ends before w_last (REVISED K1); a row header with d_in 0; a
vector offered while the run waits for its go starts another load (a review)."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, frames, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

OUTS = ("hdr_take", "mw_en", "mw_addr", "sl_valid", "sl_lo", "sl_zero", "xr_addr",
        "mr_addr", "d_first", "d_last", "d_end", "d_frm", "d_cnt", "d_shift", "d_msel",
        "d_head", "d_mrow", "row_done", "run_cut", "bt_data")
IDLE = {"go_valid": 1, "load_done": 0, "x_err": 0, "x_wait": 0, "credit_ok": 0, "count_on": 0, "last_row": 0,
        "empty": 0, "hdr_err": 0, "w_valid": 0, "w_data": 0, "w_last": 0}


def _expect(d, word):
    """What the bench must see for one planned beat (None: not read downstream)."""
    want = {"hdr_take": int(d["hdr"]), "mw_en": int(d["mw"] is not None),
            "mw_addr": d["mw"], "sl_valid": int(d["dp"]),
            "bt_data": 0 if d.get("bt0") else word}
    if d["dp"]:
        want.update(sl_lo=int(d["lo"]), sl_zero=int(d["zero"]), xr_addr=d["xr"],
                    mr_addr=d["mr"], d_first=int(d["first"]), d_last=int(d["last"]),
                    d_end=int(d["end"]), d_frm=int(d["frm"]), d_cnt=int(d["cnt"]),
                    d_shift=int(d["shift"]), d_msel=d["msel"], d_head=d["head"],
                    d_mrow=d["m_row"], row_done=int(d["last"]), run_cut=int(d["cut"]))
    return want


async def _run(dut, rng, xw, ww, rc, log):
    """One load and run, driven cycle by cycle; returns the beats the plan expects."""
    ld = l4.xload(xw)
    n = l4.parse_x(xw)["n"]
    plan = l4.beat_plan(ww, [True] * len(ww), rc.rows)       # where the headers are
    hdr_at = [k for k, d in enumerate(plan) if d["hdr"]]
    errs = {k: l4.hcheck(ww[k], ld["site"], l4.expected_row(rc.port, rc.nports, i),
                         rc.layer, n) for i, k in enumerate(hdr_at) if k < len(ww)}
    plan = l4.beat_plan(ww, [errs.get(k, True) or bool(ld["x_err"]) for k in hdr_at],
                        rc.rows)
    dut.x_err.value = ld["x_err"]
    dut.load_done.value = 1
    await FallingEdge(dut.clk)
    dut.load_done.value = 0
    on = rc.rows is not None
    n_take = len(plan)                     # a run of no rows takes one beat (REVISED K1)
    done, k, got, held = 0, 0, [], False
    for _ in range(20 * len(ww) + 50):
        dut.count_on.value = int(on)
        dut.last_row.value = int(on and done + 1 == rc.rows)
        dut.empty.value = int(on and rc.rows == 0)
        dut.credit_ok.value = int(rng.random() < 0.8)
        # an offer is held until taken; beats the run will not take are never offered
        offer = k < n_take and (held or rng.random() < 0.75)
        dut.w_valid.value = int(offer)
        dut.w_data.value = ww[k] if offer else rng.getrandbits(256)
        dut.w_last.value = int(k == len(ww) - 1) if offer else rng.getrandbits(1)
        dut.hdr_err.value = int(errs.get(k, False)) if offer else rng.getrandbits(1)
        await ReadOnly()
        took = offer and int(dut.w_ready.value)
        held = offer and not took
        if took or int(dut.hdr_take.value):
            got.append({o: int(getattr(dut, o).value) for o in OUTS})
            log.append((ww[k] if took else 0))
            done += int(dut.row_done.value)
            k += int(bool(took))
        stop = int(dut.load_en.value) and len(got) == len(plan)
        await FallingEdge(dut.clk)
        if stop:
            break
    dut.w_valid.value = 0
    assert len(got) == len(plan), (len(got), len(plan))
    return got, plan


@cocotb.test()
async def rowctl_matches_golden(dut):
    rng = random.Random(9)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    fr = frames()
    xw0, ww0, rc0 = fr[0]
    fr.append((xw0, [0], l4.RunCfg(rc0.port, rc0.nports, rc0.layer, rows=0)))  # no rows
    fr.append((xw0, ww0, l4.RunCfg(rc0.port, rc0.nports, rc0.layer, rows=0)))  # no rows
    fr.append((xw0, ww0, l4.RunCfg(rc0.port, rc0.nports, rc0.layer, rows=2)))  # by count
    fr.append((xw0, ww0, rc0))                         # a good run after the cut ones
    k = l4.row_length(l4.parse_header(ww0[0]))         # the second row's header: d_in 0,
    wd0 = list(ww0)                                    # a row it cannot lay out
    wd0[k] &= ~(l4.mask(P["DIN_W"]) << 96)
    fr.append((xw0, wd0, l4.RunCfg(rc0.port, rc0.nports, rc0.layer, rows=None)))
    n = 0
    for xw, ww, rc in fr:
        words = []
        got, plan = await _run(dut, rng, xw, ww, rc, words)
        for j, (g, d) in enumerate(zip(got, plan, strict=True)):
            want = _expect(d, words[j])
            bad = {o: (g[o], w) for o, w in want.items() if w is not None and g[o] != int(w)}
            assert not bad, (fr.index((xw, ww, rc)), j, bad, rc)
        n += len(plan)
        for _ in range(2):
            await FallingEdge(dut.clk)
        assert int(dut.load_en.value) == 1             # the run ended
    report(vectors=n)


@cocotb.test()
async def a_run_waits_for_its_go(dut):
    """REVISED K1 (run_go): after its vector is loaded the run waits for its command: no
    weight beat is taken and no run_start pulses while go is low; the go handshake is the
    run's start (run_start, once); then the run goes on as with go held high."""
    rng = random.Random(10)
    bench = Bench(dut)
    await bench.start(idle=dict(IDLE, go_valid=0))
    xw, ww, rc = frames()[0]
    ld = l4.xload(xw)
    dut.x_err.value = ld["x_err"]
    dut.load_done.value = 1
    await FallingEdge(dut.clk)
    dut.load_done.value = 0
    for _ in range(rng.randint(3, 9)):
        dut.w_valid.value = 1
        dut.w_data.value = ww[0]
        dut.w_last.value = 0
        dut.credit_ok.value = 1
        await ReadOnly()
        assert int(dut.w_ready.value) == 0 and int(dut.run_start.value) == 0
        assert int(dut.go_ready.value) == 1 and int(dut.load_en.value) == 0
        await FallingEdge(dut.clk)
    dut.go_valid.value = 1
    await ReadOnly()
    assert int(dut.run_start.value) == 1 and int(dut.go_ready.value) == 1
    await FallingEdge(dut.clk)
    dut.go_valid.value = 0
    await ReadOnly()
    assert int(dut.run_start.value) == 0 and int(dut.go_ready.value) == 0
    assert int(dut.hdr_take.value) == 1               # the header is taken now
    report(vectors=1)



@cocotb.test()
async def a_vector_before_the_go_is_loaded_again(dut):
    """A review (a second LOADX with no RUN between): while the run
    waits for its go, an activation word waiting at the loader sends row control back to
    its load phase (load_en high, no go taken, no weight beat taken); after that load the
    run waits again and its go starts it. A word and a go in the same cycle: the word goes
    first (its frame was sent before that go), in the wait and at a load's end."""
    rng = random.Random(11)
    bench = Bench(dut)
    await bench.start(idle=dict(IDLE, go_valid=0))
    xw, ww, rc = frames()[0]

    async def cyc(**drive):
        for k, v in {**IDLE, "go_valid": 0, "credit_ok": 1, "w_valid": 1, "w_data": ww[0],
                     **drive}.items():
            getattr(dut, k).value = v
        await ReadOnly()
        got = {o: int(getattr(dut, o).value) for o in
               ("load_en", "go_ready", "run_start", "w_ready", "hdr_take")}
        await FallingEdge(dut.clk)
        return got

    assert (await cyc())["load_en"] == 1                       # after reset: loading
    await cyc(load_done=1)
    for rounds in range(3):
        for _ in range(rng.randint(1, 4)):                     # waiting for go
            g = await cyc()
            assert g == {"load_en": 0, "go_ready": 1, "run_start": 0, "w_ready": 0,
                         "hdr_take": 0}, g
        g = await cyc(x_wait=1)                                # a word waits: reload
        assert g["load_en"] == 0 and g["run_start"] == 0
        for _ in range(rng.randint(1, 5)):                     # the second load
            g = await cyc(x_wait=rng.getrandbits(1))
            assert g == {"load_en": 1, "go_ready": 0, "run_start": 0, "w_ready": 0,
                         "hdr_take": 0}, g
        await cyc(load_done=1)
    g = await cyc(x_wait=1, go_valid=1)                        # a word and a go: the
    assert g["run_start"] == 0 and g["go_ready"] == 0          # word first, no go taken
    g = await cyc(go_valid=1)
    assert g["load_en"] == 1 and g["go_ready"] == 0            # loading again
    g = await cyc(load_done=1, x_wait=1, go_valid=1)           # a third vector waits at
    assert g["run_start"] == 0 and g["go_ready"] == 0          # the load's end: no go
    g = await cyc(go_valid=1)
    assert g["load_en"] == 1 and g["go_ready"] == 0
    g = await cyc(load_done=1, go_valid=1)                     # loaded, nothing waits:
    assert g["run_start"] == 1 and g["go_ready"] == 1          # the go is taken
    g = await cyc()
    assert g["hdr_take"] == 1 and g["load_en"] == 0            # the run has started
    report(vectors=3)
