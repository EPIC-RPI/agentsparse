"""cocotb test of hw/rtl/op_topk_matvec.sv (the whole unit): requests, output beats and
out_last per frame from model/tkm.py::call, and the call's cycles under the ideal memory
from model/tkm.py::call_cycles. Cases: several frames per call; K = 1, a middle K, K = 0
and K = N_IN (every column), the DENSE bit; ties everywhere; -128 and 127; input gaps,
stalled requests, random latency, response gaps and a throttled consumer; a call of zero
frames; two calls back to back; a reset in the middle of a frame followed by a clean call.
The protocol monitor checks in/out (valid/ready) and req/rsp (R1-R5) throughout."""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    Memory,
    P,
    Source,
    clock_and_reset,
    weight_memory,
)

BASE = 0x3_0000_0000
LAT = 6
IDLE = {"start": 0, "in_valid": 0, "req_ready": 0, "rsp_valid": 0, "out_ready": 0}


class Call:
    """Drives start in cycle 0 and the configuration; logs nothing else (Env does)."""

    def __init__(self, frames, cfg):
        self.frames, self.cfg = frames, cfg

    def drive(self, env):
        d = env.dut
        d.start.value = int(env.cycle == 0)
        d.cfg_user.value = self.cfg
        d.cfg_frames.value = self.frames
        bases = [0x7_0000_0000, BASE, 0, 0][:P["N_OPND"]]
        d.cfg_opnd_base.value = sum(b << (64 * i) for i, b in enumerate(bases))
        d.cfg_opnd_bytes.value = (P["N_IN"] * P["N_OUT"]) << (32 * P["W_OPND"])

    def sample(self, env):
        pass


def stream(xs):
    words, lasts = [], []
    for x in xs:
        w = tkm.stream_words(x, P)
        words += w
        lasts += [i == len(w) - 1 for i in range(len(w))]
    return Source(words, lasts)


async def run_call(dut, xs, w, cfg, seed, ideal=True, cycles=None):
    mem = Memory(weight_memory(w, BASE), LAT if ideal else (1, 40),
                 max_outstanding=None if ideal else 17)
    r = 1.0 if ideal else 0.6
    env = Env(dut, seed, source=stream(xs), memory=mem, p_in=r, p_req=r, p_rsp=r,
              p_out=1.0 if ideal else 0.5, hooks=[Call(len(xs), cfg)])
    budget = cycles or 400 * (len(xs) + 1) * P["N_IN"] * tkm.col_beats(P, MP) + 3000
    await env.run(budget, until=None if cycles else (lambda e: bool(e.dones)))
    return env


def check(env, xs, w, cfg, ideal, label):
    want = tkm.call(xs, w, cfg, BASE, P, MP)
    assert [(a, b) for a, b, _ in env.memory.reqs] == want["requests"], f"{label}: requests"
    assert {t for _, _, t in env.memory.reqs} <= {0}
    assert env.out == want["out"], f"{label}: output"
    assert env.lasts == want["lasts"], f"{label}: out_last"
    assert len(env.dones) == 1, f"{label}: done pulses {env.dones}"
    if ideal:
        cyc = tkm.call_cycles(xs, cfg, P, MP, LAT)
        assert env.dones[0] == cyc, f"{label}: done in cycle {env.dones[0]}, model {cyc}"


@cocotb.test()
async def unit_matches_golden(dut):
    await clock_and_reset(dut, IDLE)
    rng = np.random.default_rng(11)
    n, m = P["N_IN"], P["N_OUT"]
    w = rng.integers(-128, 128, (m, n))
    w[:, :2] = -128
    image = weight_memory(w, BASE)
    attach(dut, streams=["in", "out"], reqrsp={
        "max_burst": MP["MAX_BURST"], "page_bytes": MP["PAGE_BYTES"],
        "beat_bytes": MP["BEAT_BYTES"],
        "expect": lambda a: int.from_bytes(image[a], "little")})
    rand = [rng.integers(-128, 128, n) for _ in range(3)]
    ties = [rng.integers(-2, 3, n) for _ in range(3)]
    extreme = [np.resize([-128, 127, 0, -128, 1], n), np.full(n, -128)]
    cases = [(rand, n // 8, 0), (ties, n // 3, 0), (rand[:1], 1, 0), (ties[:2], 0, 0),
             (extreme, n, 0), (rand[:2], 5, 1), (extreme, 3, 0), (ties, n - 1, 0)]
    for c, (xs, k, dense) in enumerate(cases):
        cfg = tkm.cfg_user(k, dense, P)
        for ideal in (True, False):
            env = await run_call(dut, xs, w, cfg, seed=c, ideal=ideal)
            check(env, xs, w, cfg, ideal, f"case {c} k={k} dense={dense} ideal={ideal}")
            await RisingEdge(dut.clk)


@cocotb.test()
async def zero_frames_and_back_to_back_calls(dut):
    await clock_and_reset(dut, IDLE)
    rng = np.random.default_rng(12)
    n, m = P["N_IN"], P["N_OUT"]
    w = rng.integers(-128, 128, (m, n))
    env = await run_call(dut, [], w, tkm.cfg_user(4, 0, P), seed=0)
    assert env.dones == [tkm.call_cycles([], 0, P, MP, LAT)] and not env.out
    assert not env.memory.reqs
    for c in range(2):  # the second call starts the cycle after the first one's done
        xs = [rng.integers(-128, 128, n) for _ in range(2)]
        cfg = tkm.cfg_user(n // 4, 0, P)
        env = await run_call(dut, xs, w, cfg, seed=c)
        check(env, xs, w, cfg, True, f"call {c}")


@cocotb.test()
async def reset_mid_frame(dut):
    await clock_and_reset(dut, IDLE)
    rng = np.random.default_rng(13)
    n, m = P["N_IN"], P["N_OUT"]
    w = rng.integers(-128, 128, (m, n))
    xs = [rng.integers(-128, 128, n) for _ in range(3)]
    cfg = tkm.cfg_user(n // 5, 0, P)
    full = tkm.call_cycles(xs, cfg, P, MP, LAT)
    for cut in (n // 2, full // 2, full - 10):  # in the front, mid-fetch, in the drain
        await run_call(dut, xs, w, cfg, seed=cut, cycles=cut)
        for name, value in IDLE.items():
            getattr(dut, name).value = value
        dut.rst_n.value = 0
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        assert int(dut.out_valid.value) == 0 and int(dut.req_valid.value) == 0
        assert int(dut.in_ready.value) == 0 and int(dut.done.value) == 0
        dut.rst_n.value = 1
        await RisingEdge(dut.clk)
        env = await run_call(dut, xs, w, cfg, seed=cut + 1)
        check(env, xs, w, cfg, True, f"after a reset at cycle {cut}")
