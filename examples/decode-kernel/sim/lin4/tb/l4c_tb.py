"""Shared pieces of the collector's testbenches: cycle-level sources and sinks for packed
stream bundles (NP streams in one port, stream k at bit k of its valid and ready and at
``[k*W +: W]`` of its data), driven after the falling edge and read at ReadOnly, with
random gaps and stalls. Expected values always come from model/l4c.py (rule G5)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in (ROOT / "model", ROOT / "tb"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import l4  # noqa: E402
import l4c  # noqa: E402
import l4_unit as U  # noqa: E402

P = l4.P


class Source:
    """One stream's items, offered with probability ``p`` a cycle, held until taken."""

    def __init__(self, items, rng, p=0.75):
        self.items, self.rng, self.p = list(items), rng, p
        self.k, self.held, self.taken = 0, False, []

    def offer(self) -> bool:
        if self.k >= len(self.items):
            return False
        self.held = self.held or self.rng.random() < self.p
        return self.held

    def item(self):
        return self.items[self.k]

    def took(self) -> None:
        self.taken.append(self.items[self.k])
        self.k += 1
        self.held = False

    @property
    def done(self) -> bool:
        return self.k >= len(self.items)


class Bundle:
    """NP sources on one packed port: ``fields`` name the data and last signals."""

    def __init__(self, frames_per_port, rng, width, p=0.75):
        self.src = [Source(items, rng, p) for items in frames_per_port]
        self.width = width

    def drive(self, valid: str, data: str, last: str) -> dict[str, int]:
        v = dl = 0
        dd = 0
        self.offered = []
        for k, s in enumerate(self.src):
            on = s.offer()
            self.offered.append(on)
            if on:
                w, la = s.item()
                v |= 1 << k
                dd |= w << (k * self.width)
                dl |= la << k
        return {valid: v, data: dd, last: dl}

    def settle(self, ready_bits: int) -> None:
        for k, s in enumerate(self.src):
            if self.offered[k] and (ready_bits >> k) & 1:
                s.took()

    @property
    def done(self) -> bool:
        return all(s.done for s in self.src)


def stall(rng, p):
    """A sink's ready this cycle (ready with probability 1 - p)."""
    return int(rng.random() >= p)


def runs_of(points, nports, rng, refuse=True):
    """Runs for the collector benches: each point's engine frames (U.engine_frames) as the
    lane words the golden lane groups write for them, and, with ``refuse``, a void run, a
    refused run (code 7), a run with a stub weight frame on one port and a run with a late
    flag between good ones. Returns ``[(lane frames per port, code, void)]``."""
    out = []
    for i, (shape, rows, seed) in enumerate(points):
        r = U.engine_frames(shape, rows, seed=seed, nports=nports)
        lanes = []
        for k in range(nports):
            rc = l4.RunCfg(port=k, nports=nports, layer=r["layer"], rows=r["stripe"])
            lanes.append(l4.lane_rows(r["xw"], r["ports"][k], rc))
        out.append((lanes, 0, False))
        if refuse and i % 2 == 0:
            kind = (i // 2) % 4
            if kind == 0:
                out.append((lanes, 0, True))                       # void
            elif kind == 1:
                out.append((lanes, 7, False))                      # refused
            elif kind == 2:                                        # a stub weight frame
                bad = list(lanes)
                rc = l4.RunCfg(port=1, nports=nports, layer=r["layer"], rows=r["stripe"])
                bad[1] = l4.lane_rows(r["xw"], [0], rc)
                out.append((bad, 0, False))
            else:                                                  # a late flag: on
                bad = list(lanes)                                  # a port's last word,
                w, la = bad[0][-1]                                 # then on a middle one
                bad[0] = bad[0][:-1] + [(w | (1 << l4c.HDR_BIT), la)]
                out.append((bad, 0, False))
                bad = list(lanes)
                j = len(bad[-1]) // 2
                bad[-1] = [(w | ((1 << l4c.FRM_BIT) if i == j else 0), la)
                           for i, (w, la) in enumerate(bad[-1])]
                out.append((bad, 0, False))
    return out


def _beats(ww):
    return [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]


def session(nports):
    """A token's lin4 commands in the kernel's order (contract 2.3: ATTN LOADX, RUN qkv,
    LOADX o_in; OPROJ RUN o; MLP LOADX, RUN gu, LOADX down_in; DOWN RUN down; HEAD LOADX,
    RUN head), then what only a defect sends (kernel contract 3.9, ``dk_graph``): a void
    LOADX and RUN; a stub LOADX and its RUN (8, 8); a RUN refused for an arg1 of 0 and one
    for an arg1 of 2^16 or more (7); a RUN with no LOADX (8); an opcode lin4 does not have
    (7); a one-word LOADX frame whose header has n != 0 (8); a frame one word short and a
    site above 8 bits (8 at the LOADX, 8 at its RUN); a LOADX whose arg0 is not the
    frame's n (8) and one whose arg0 is not a length (7); two LOADX with no RUN between
    (the second replaces the first); a run with a bad header in a port's final row (a
    late status 2: the frame's last word marked); void commands with the producers' stubs
    (a stub vector, one-beat weight frames on every lane or on some, of zeros or junk;
    after a void, a good and no LOADX: each answers 0 with one stub word); END; then LOADX, END, LOADX, RUN, END,
    END (a call's END counts that call only; the vector survives END).
    The kernel emulator's tensors (packed for ``nports`` ports) where the kernel
    study is beside this one and ``nports`` is 2, 3 or 4, else the job builder's rows.
    Returns ``(commands, activation frames, weight frames per RUN)``."""
    C = l4c.cmd_word
    engines = {}
    try:
        import kernel_frames as K
        if K.kernel_root() is None or nports not in (2, 3, 4):
            raise LookupError
        cfg = "toyD" if nports == 3 else "toyB"
        for name in ("qkv", "o", "gu", "down", "head"):
            engines[name] = K.engine_run(cfg, name, 1 if name != "head" else 0,
                                         None if nports in (2, 3) else nports)
    except LookupError:
        for k, (name, shape) in enumerate([("qkv", "toyB_qkv"), ("o", "toyB_o"),
                                           ("gu", "toyB_gu"), ("down", "toyB_down"),
                                           ("head", "toyB_head")]):
            engines[name] = U.engine_frames(shape, 2 * nports + 1, seed=k, nports=nports)
    cmds, xs, ws = [], [], []

    def loadx(name, phase, flags=0, frame=None, arg0=None):
        r = engines[name]
        cmds.append(C(1, phase, r["layer"], flags,
                      arg0=l4c.x_n(r["xw"]) if arg0 is None else arg0))
        xs.append(frame if frame is not None else r["xw"])

    def run(name, phase, flags=0, arg1=None, ports=None):
        r = engines[name]
        cmds.append(C(2, phase, r["layer"], flags, arg1=r["stripe"] if arg1 is None else arg1))
        ws.append([_beats(p) for p in (ports or r["ports"])])

    loadx("qkv", 1); run("qkv", 1); loadx("o", 1); run("o", 2)
    loadx("gu", 3); run("gu", 3); loadx("down", 3); run("down", 4)
    loadx("head", 5); run("head", 5)
    loadx("qkv", 1, flags=16); run("qkv", 1, flags=16)                # void
    loadx("o", 2, frame=[l4c.STUB_X]); run("o", 2)                    # a stub vector: 8
    loadx("gu", 3); run("gu", 3, arg1=0)                              # arg1 refused: 7
    run("down", 4)                                                    # no LOADX: 8
    cmds.append(C(9, 4, 1))                                           # not lin4's: 7
    loadx("head", 5); run("head", 5)                                  # and on again
    xq = engines["qkv"]["xw"]
    loadx("gu", 3)                                                    # arg1 of 2^16 or
    run("gu", 3, arg1=engines["gu"]["stripe"] + (1 << P["ROWS_W"]))   # more: 7
    loadx("qkv", 1, frame=xq[:1]); run("qkv", 1)                      # header alone, n set
    loadx("qkv", 1, frame=xq[:-1]); run("qkv", 1)                     # one word short
    loadx("qkv", 1, frame=[xq[0] | (1 << 56)] + xq[1:]); run("qkv", 1)  # site 0x01xx
    loadx("qkv", 1, arg0=l4c.x_n(xq) + 64); run("qkv", 1)             # not the frame's n
    loadx("qkv", 1, arg0=l4c.x_n(xq) + 32); run("qkv", 1)             # not a length: 7
    loadx("gu", 1); loadx("qkv", 1); run("qkv", 1)                    # the second replaces
    late = [list(p) for p in engines["o"]["ports"]]                   # a late row error:
    k = len(late[-1]) - l4.row_length(l4.parse_header(late[-1][0]))   # the last port's
    late[-1][k] ^= 1 << 80                                            # final row's magic
    loadx("o", 1); run("o", 2, ports=late)
    # what the sequencer sends after a refusal (every command VOID, the producers'
    # stubs on every input): one-beat weight frames on every lane, a zero word or junk
    stub = [[0]] * nports
    junk = [[(0xA5 << (8 * k)) | (k + 1)] for k in range(nports)]
    mixed = [p if k % 2 else [0] for k, p in enumerate(engines["qkv"]["ports"])]
    loadx("qkv", 1, flags=16, frame=[l4c.STUB_X]); run("qkv", 1, flags=16, ports=stub)
    loadx("o", 1, flags=16, frame=[l4c.STUB_X]); run("o", 2, flags=16, ports=junk)
    loadx("gu", 3); run("gu", 3, flags=16, ports=stub)                # void after a good load
    loadx("qkv", 1, flags=16); run("qkv", 1, flags=16, ports=mixed)   # stubs on some lanes
    run("down", 4, flags=16, ports=stub)                              # void, no LOADX
    run("down", 4, flags=16, ports=stub)                              # and again
    loadx("qkv", 1); run("qkv", 1, ports=stub)                        # not void: 8
    loadx("head", 5); run("head", 5)                                  # and on again
    cmds.append(C(0xFF, 15))
    loadx("gu", 3); cmds.append(C(0xFF, 15)); loadx("qkv", 1); run("qkv", 1)
    cmds.append(C(0xFF, 15)); cmds.append(C(0xFF, 15))
    return cmds, xs, ws


async def engine_session(dut, golden, seed, gap=None, stall_p=0.25, sessions=2):
    """The engine bench, for l4_eng and for l4_split (the same ports): ``sessions``
    sessions back to back without reset, commands, activation frames and the NP weight
    frames on offer with random gaps, random stalls on S11 and on the tokens; every S11
    word and every token against ``golden`` (model/l4c.py::engine). Returns ``(commands, cycles from
    the first command taken to the last token)``. ``gap`` None: the usual offer
    probabilities (0.7 commands, 0.8 frames); 0.0: everything on offer every cycle."""
    from agentsparse.flow.tb import Bench

    nports = P["NP"]
    idle = {"c_valid": 0, "c_data": 0, "t_ready": 0, "x_valid": 0, "x_data": 0, "x_last": 0,
            "w_valid": 0, "w_data": 0, "w_last": 0, "o_ready": 0}
    outs = ("c_ready", "t_valid", "t_data", "x_ready", "w_ready", "o_valid", "o_data",
            "o_last")
    rng = random.Random(seed)
    bench = Bench(dut)
    await bench.start(idle=idle)
    await bench.peek_many(idle, outs)
    cmds, xs, ws = session(nports)
    cmds, xs, ws = cmds * sessions, xs * sessions, ws * sessions
    want_o, want_t = golden(cmds, xs, ws)
    pc, pf = (0.7, 0.8) if gap is None else (1 - gap, 1 - gap)
    cs = Source(cmds, rng, pc)
    xsrc = Source([(w, int(i == len(f) - 1)) for f in xs for i, w in enumerate(f)], rng, pf)
    wsrc = Bundle([[b for run in ws for b in run[k]] for k in range(nports)], rng,
                  P["BEAT_W"], pf)
    got_o, got_t, t0, t1 = [], [], None, None
    for t in range(400 * (len(want_o) + len(cmds)) + 2000):
        drive = wsrc.drive("w_valid", "w_data", "w_last")
        on_c, on_x = cs.offer(), xsrc.offer()
        xw, xl = xsrc.item() if on_x else (0, 0)
        orr, tr = stall(rng, stall_p), stall(rng, stall_p)
        drive.update(c_valid=int(on_c), c_data=cs.item() if on_c else 0, x_valid=int(on_x),
                     x_data=xw, x_last=xl, o_ready=orr, t_ready=tr)
        o = await bench.peek_many(drive, outs)
        wsrc.settle(o["w_ready"])
        if on_c and o["c_ready"]:
            cs.took()
            t0 = t if t0 is None else t0
        if on_x and o["x_ready"]:
            xsrc.took()
        if o["o_valid"] and orr:
            got_o.append((o["o_data"], o["o_last"]))
        if o["t_valid"] and tr:
            got_t.append(o["t_data"])
            t1 = t
        if len(got_t) == len(want_t):
            break
    bad = [(i, hex(a[0]), a[1], hex(b[0]), b[1]) for i, (a, b) in
           enumerate(zip(got_o, want_o)) if a != b]
    assert not bad and len(got_o) == len(want_o), (bad[:3], len(got_o), len(want_o))
    assert got_t == want_t, [(i, hex(a), hex(b)) for i, (a, b) in
                             enumerate(zip(got_t, want_t)) if a != b][:3]
    assert xsrc.done and wsrc.done                   # every frame read, nothing left
    return len(cmds), t1 - t0 + 1
