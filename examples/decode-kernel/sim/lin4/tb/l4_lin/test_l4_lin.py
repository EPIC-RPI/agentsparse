"""cocotb test of hw/rtl/l4_lin.sv (NP lane groups and the collector) against
model/l4c.py::lin4_run, and so against the kernel emulator's own accumulation: runs back to
back without reset, each an activation frame broadcast to every group, NP weight frames
and a descriptor whose go starts every group's run; the configuration (layer, rows a port)
is put on the inputs only when the run's descriptor is offered and held until it is
taken; a run's vector is offered only after the run before has its go; a void run, a refused run, a stub weight frame and a malformed vector between good
ones; void runs on the producers' stubs (a stub vector, one-beat weight frames on every
lane or on some); random gaps on every input and stalls on the output and the done words. At NP = 2
and 3 the runs are the kernel emulator's own tensors packed by its packer for NP ports
(toy-B, toy-D; toy-B at 4); otherwise the job builder's rows at the kernel shapes."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Bundle, Source, U, l4, l4c, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"cfg_layer": 0, "cfg_rows": 0, "cfg_rows_en": 0, "x_valid": 0, "x_data": 0,
        "x_last": 0, "w_valid": 0, "w_data": 0, "w_last": 0, "r_valid": 0, "r_void": 0,
        "r_code": 0, "o_ready": 0, "d_ready": 0}
OUTS = ("x_ready", "w_ready", "r_ready", "o_valid", "o_data", "o_last", "d_valid",
        "d_status", "d_rows")


def _beats(ww):
    return [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]


def _engines():
    """Engine runs at this NP: the kernel's tensors where the kernel study is beside this
    one and its packer can stripe them for NP ports, else the job builder's."""
    out = []
    try:
        import kernel_frames as K
        if K.kernel_root() is None or NP not in (2, 3, 4):
            raise LookupError
        cfg = "toyD" if NP == 3 else "toyB"
        for name, layer in (("qkv", 1), ("head", 0), ("down", 1), ("o", 1)):
            out.append(K.engine_run(cfg, name, layer, None if NP in (2, 3) else NP))
    except LookupError:
        for k, (shape, rows) in enumerate([("toyB_qkv", 3 * NP + 1), ("toyB_head", 2 * NP),
                                           ("toyD_down", 2 * NP), ("toyB_o", 2 * NP + 1)]):
            out.append(U.engine_frames(shape, rows, seed=k, nports=NP))
    return out


def _runs(engines):
    """(xw, per port beats, layer, rows a port, code, void) with refusals between."""
    runs = []
    for i, r in enumerate(engines):
        good = (r["xw"], [_beats(p) for p in r["ports"]], r["layer"], r["stripe"], 0, False)
        runs.append(good)
        kind = i % 4
        if kind == 0:
            runs.append(good[:4] + (0, True))                      # void
        elif kind == 1:
            runs.append(good[:4] + (7, False))                     # refused
        elif kind == 2:
            ports = list(good[1])
            ports[NP - 1] = [(0, 1)]                               # a stub weight frame
            runs.append((good[0], ports) + good[2:])
        else:
            bad_x = U.frame({"shape": "toyB_qkv", "rows": 2, "bad": "x_magic"})[0]
            runs.append((bad_x,) + good[1:])                       # a malformed vector
    # void runs as the sequencer sends them after a refusal: the producers' stubs on the
    # inputs (a stub vector; one-beat weight frames on every lane, or on some)
    stub_x = [l4c.STUB_X]
    stubs = [[(0, 1)]] * NP
    junk = [[((0xA5 << (8 * k)) | (k + 1), 1)] for k in range(NP)]
    mixed = [p if k % 2 else [(0, 1)] for k, p in enumerate(good[1])]
    runs += [(stub_x, stubs) + good[2:4] + (0, True), (good[0], junk) + good[2:4] + (0, True),
             (stub_x, mixed) + good[2:4] + (0, True), (good[0], stubs) + good[2:4] + (0, False),
             good, (stub_x, stubs) + good[2:4] + (8, True), good]
    return runs


@cocotb.test()
async def engine_matches_golden(dut):
    rng = random.Random(51)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)       # the engine's sources are registered
    runs = _runs(_engines())
    want = l4c.lin4_run(runs)
    want_o = [w for words, _, _ in want for w in words]
    want_d = [(st, n) for _, st, n in want]
    xs = Source([b for xw, *_ in runs for b in _beats(xw)], rng, 0.8)
    x_run = [i for i, (xw, *_) in enumerate(runs) for _ in xw]   # the run of each x word
    ws = Bundle([[b for _, ports, *_ in runs for b in ports[k]] for k in range(NP)], rng,
                P["BEAT_W"], 0.8)
    desc = Source([(v, c, ly, rows) for _, _, ly, rows, c, v in runs], rng, 0.8)
    got_o, got_d = [], []
    for _ in range(200 * (len(want_o) + 50) * len(runs)):
        drive = ws.drive("w_valid", "w_data", "w_last")
        # run i's vector is offered once run i - 1 has its go, as the decoder does (one
        # frame a LOADX): a vector before the go would replace the one held (a review)
        on_x = (not xs.done) and x_run[xs.k] <= len(desc.taken) and xs.offer()
        xw, xl = xs.item() if on_x else (0, 0)
        on_r = desc.offer()
        v, c, ly, rows = desc.item() if on_r else (0, 0, 0, 0)
        o_rdy, d_rdy = stall(rng, 0.25), stall(rng, 0.25)
        drive.update(x_valid=int(on_x), x_data=xw, x_last=xl, r_valid=int(on_r),
                     r_void=int(v), r_code=c, o_ready=o_rdy, d_ready=d_rdy,
                     cfg_layer=ly if on_r else rng.getrandbits(8),
                     cfg_rows=(rows or 0) if on_r else rng.getrandbits(8),
                     cfg_rows_en=int(rows is not None) if on_r else rng.getrandbits(1))
        g = await bench.peek_many(drive, OUTS)
        ws.settle(g["w_ready"])
        if on_x and g["x_ready"]:
            xs.took()
        if on_r and g["r_ready"]:
            desc.took()
        if g["o_valid"] and o_rdy:
            got_o.append((g["o_data"], g["o_last"]))
        if g["d_valid"] and d_rdy:
            got_d.append((g["d_status"], g["d_rows"]))
        if len(got_d) == len(want_d):
            break
    bad = [(i, hex(a[0]), a[1], hex(b[0]), b[1]) for i, (a, b) in
           enumerate(zip(got_o, want_o)) if a != b]
    assert not bad and len(got_o) == len(want_o), (bad[:3], len(got_o), len(want_o))
    assert got_d == want_d, (got_d, want_d)
    report(vectors=len(runs))
