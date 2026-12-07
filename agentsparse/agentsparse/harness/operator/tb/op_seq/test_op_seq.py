"""cocotb test of rtl/op_seq.sv (the whole sequencer) against model/seq.py::run: programs
loaded through the register window, run against a stand-in for the shell's registers (an
AXI-Lite slave with random handshake delays that runs each START as a call of random
length and answers STATUS and RESULT as op_control does) and a stand-in configuration
hash. Every register write the sequencer issues, in order, equals the golden program's;
the shell's configuration at each START equals the golden's (by its hash and word by
word); the trace (op_seq_trace) holds one entry per call with the golden's hash; and every
halt code is reached: HALT, a RESULT that differs, a bad index, opcode and unit, the
watchdog, ABORT (SOFT_RESET written, the call ended) and a dropped host write. Both AXI-Lite
ports under the protocol monitor.

Shared testbench of the sequencer's inner modules (``Testbench: tb/op_seq``): op_seq_step
(model/seq.py::run), op_seq_fetch (decode), op_seq_walk (config_walk), op_seq_compare,
op_seq_shadow, op_seq_issue and op_seq_ahead (expand: the writes of each record, compared
ahead while the call before it runs), op_seq_tokens (token_values) and op_seq_trace
(trace_entry)."""

from __future__ import annotations

import json
import os
import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster
from agentsparse.harness.operator.model import csr
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset

CFG = json.loads(os.environ.get("ASP_TB_SEQ", "{}"))
N_ENG = int(CFG.get("N_ENG", 0))
N_UNITS = int(CFG.get("N_UNITS", 3))
SP = S.params({k: v for k, v in CFG.items() if k in S.PARAMS})


class Shell:
    """The shell's register side as op_seq sees it (op_csr + op_control): words stored,
    START runs a call of ``dur()`` cycles (``None``: never ends), STATUS and RESULT read
    back, SOFT_RESET ends a running call; a configuration hash after each START."""

    def __init__(self, dut, rng: random.Random, result=None, dur=None, feed=True,
                 hash_delay=3, refuse=(), bad_write=None):
        self.dut, self.rng = dut, rng
        self.regs: dict[int, int] = {}
        self.writes: list[tuple[int, int]] = []
        self.states: list[dict[int, int]] = []
        self.busy, self.left, self.calls = False, 0, 0
        self.result = result or (lambda k: 0)
        self.dur = dur or (lambda k: rng.randint(3, 40))
        self.feed = feed
        self.hash_at: list[list[int]] = []  # [cycles until counted, hash] per START
        self.hashes: list[int] = []
        self.cycle = 0
        self.hash_delay = hash_delay  # cycles from START to its hash (op_cfg_hash: 19+)
        self.refuse = set(refuse)  # STARTs (by index) ignored as a busy shell ignores them
        self.n_start = 0
        self.bad_write = bad_write  # the write (by index) answered SLVERR
        self.bresp = 0
        self.no_hash = set()  # STARTs (by index) whose hash never comes (a missed hash)

    def _write(self, off: int, val: int) -> None:
        self.writes.append((off, val))
        if off == csr.CTRL:
            refused = self.n_start in self.refuse
            self.n_start += val & 1
            if val & 1 and not self.busy and not refused:
                self.states.append(dict(self.regs))
                d = self.dur(len(self.states) - 1)
                self.busy, self.left = True, (-1 if d is None else d)
                if len(self.states) - 1 not in self.no_hash:
                    self.hash_at.append([self.hash_delay, S.cfg_hash(self.regs, N_ENG, P)])
        elif off == csr.SOFT_RESET:
            if self.busy:
                self.left = 3
        else:
            self.regs[off] = val

    def _read(self, off: int) -> int:
        if off == csr.STATUS:
            return (int(self.busy) | (0 if self.busy else csr.DRAIN_IDLE)
                    | (csr.FEED_IDLE if self.feed else 0) | ((self.calls & 0xFFFF) << 16))
        if off == csr.RESULT:
            return self.result(len(self.states) - 1) & S.MASK32
        return self.regs.get(off, 0)

    async def run(self):
        d, rng = self.dut, self.rng
        aw = w = rd = None
        b_wait = r_wait = -1
        for s in ("m_awready", "m_wready", "m_bvalid", "m_arready", "m_rvalid"):
            getattr(d, s).value = 0
        d.m_bresp.value = d.m_rresp.value = d.m_rdata.value = 0
        d.hash.value = d.hash_acc.value = d.hash_count.value = d.overrun.value = 0
        while True:
            await ReadOnly()
            f_aw = int(d.m_awvalid.value) and int(d.m_awready.value)
            f_w = int(d.m_wvalid.value) and int(d.m_wready.value)
            f_b = int(d.m_bvalid.value) and int(d.m_bready.value)
            f_ar = int(d.m_arvalid.value) and int(d.m_arready.value)
            f_r = int(d.m_rvalid.value) and int(d.m_rready.value)
            a_aw = int(d.m_awaddr.value) if f_aw else None
            a_w = int(d.m_wdata.value) if f_w else None
            a_ar = int(d.m_araddr.value) if f_ar else None
            await RisingEdge(d.clk)
            self.cycle += 1
            if self.busy and self.left > 0:
                self.left -= 1
                if self.left == 0:
                    self.busy, self.calls = False, self.calls + 1
            for pend in self.hash_at:
                pend[0] -= 1
                if pend[0] == 0:
                    self.hashes.append(pend[1])
                    d.hash.value = self.hashes[-1]
                    d.hash_count.value = len(self.hashes)
                    d.hash_acc.value = S.hash_chain(self.hashes)
            if f_aw:
                aw = a_aw
            if f_w:
                w = a_w
            if f_b:
                b_wait = -1
            if aw is not None and w is not None and b_wait < 0:
                self.bresp = 2 if len(self.writes) == self.bad_write else 0
                self._write(aw, w)
                aw = w = None
                b_wait = rng.randint(0, 3)
            if f_ar:
                rd, r_wait = self._read(a_ar), rng.randint(0, 3)
            if f_r:
                rd, r_wait = None, -1
            d.m_awready.value = int(aw is None and rng.random() < 0.7)
            d.m_wready.value = int(w is None and rng.random() < 0.7)
            if b_wait > 0:
                b_wait -= 1
            d.m_bvalid.value = int(b_wait == 0)
            d.m_bresp.value = self.bresp
            d.m_arready.value = int(rd is None and rng.random() < 0.7)
            if r_wait > 0:
                r_wait -= 1
            d.m_rvalid.value = int(rd is not None and r_wait == 0)
            d.m_rdata.value = rd or 0


async def setup(dut, seed: int, **kw):
    rng = random.Random(seed)
    dut.host_drop.value = 0
    host = AxiLiteMaster(dut, prefix="s_", clk="clk")  # its valids low before the reset ends
    for s in ("m_awready", "m_wready", "m_bvalid", "m_arready", "m_rvalid"):
        getattr(dut, s).value = 0
    await start_clock_and_reset(dut)
    sh = Shell(dut, rng, **kw)
    cocotb.start_soon(sh.run())
    mon = attach(dut, axi=["s", "m"])
    return sh, host, mon


async def run_program(dut, host, records, table, n_tokens=1, entry=0, v_init=(0,) * 4,
                      v_stride=(0,) * 4, during=None, limit=200_000):
    for off, val in S.program_writes(records, table, SP):
        await host.write(off, val)
    for off, val in S.start_writes(n_tokens, entry, v_init, v_stride):
        await host.write(off, val)
    if during is not None:
        await during()
    for _ in range(limit):
        st = await host.read(S.STATUS)
        if not st & S.BUSY:
            break
    else:
        raise AssertionError("program did not halt")
    out = {"status": S.status_fields(st)}
    for name, off in (("calls", S.CALLS), ("token", S.TOKEN), ("count", S.TRACE_COUNT),
                      ("info", S.ERR_INFO), ("hash_count", S.HASH_COUNT)):
        out[name] = await host.read(off)
    await host.write(S.TRACE_ADDR, 0)
    words = [await host.read(S.TRACE_DATA) for _ in range(S.TRACE_WORDS * out["count"])]
    out["trace"] = S.parse_trace(words)
    return out


def check(sh, out, golden, records):
    if sh.writes != golden.writes:
        pairs = zip(sh.writes, golden.writes, strict=False)
        k = next((i for i, (a, b) in enumerate(pairs) if a != b),
                 min(len(sh.writes), len(golden.writes)))
        raise AssertionError(f"write {k} of {len(golden.writes)}: sequencer "
                             f"{[(hex(o), hex(v)) for o, v in sh.writes[k:k + 6]]}, golden "
                             f"{[(hex(o), hex(v)) for o, v in golden.writes[k:k + 6]]}")
    assert out["status"]["code"] == golden.err, (out["status"], golden.halted)
    assert out["status"]["done"] == (golden.err == S.ERR_NONE)
    assert out["calls"] == len(golden.calls) == len(out["trace"]) == out["count"]
    for k, (c, e) in enumerate(zip(golden.calls, out["trace"], strict=True)):
        state = sh.states[k]
        assert all(state.get(o) == v for o, v in c.regs.items()), k
        assert e["call"] == k and e["unit"] == c.rec.unit
        if e["err"] == S.ERR_NONE:
            assert e["hash"] == c.hash == S.cfg_hash(state, N_ENG, P), k
        assert e["t_start"] < e["t_done"]
        if k:
            assert e["t_start"] > out["trace"][k - 1]["t_done"]


def program(n_heads=3, eng=None, lead_write=True, mid_write=False):
    """t tokens x n_heads calls, stream and output moving with t (V0, V1), a WRITE first
    (``lead_write``; a compiled runtime program has none, so the run-start clear of the
    shadow is what makes the first call write every word), a WRITE after the first call
    (``mid_write``: the shadow forgets every word)."""
    table = [(0x10_0000, 64), (0x20_0000, 4096), (0x30_0000, 32), (0x40_0000, 128)]
    table += [(0x50_0000 + 0x1000 * k, 256 + k) for k in range(3 * N_ENG)]
    recs = [S.Record(S.OP_WRITE, offset=csr.SCRATCH, value=0x8000_0000, bind={"value": 2})]
    recs = recs if lead_write else []
    for h in range(n_heads):
        if mid_write and h == 1:
            recs.append(S.Record(S.OP_WRITE, offset=csr.SCRATCH, value=7))
        recs.append(S.Record(S.OP_CALL, unit=1 + h % 2, frames=1 + h, frame_bytes=64,
                             cfg_user=h, out=2, opnds=(0, 1, S.NONE if h else 3, S.NONE),
                             eng=4 if N_ENG and h == 1 else None, expected=32 * (1 + h),
                             bind={"stream": 0, "out": 1, "user": 3}))
    recs += [S.Record(S.OP_LOOP), S.Record(S.OP_HALT)]
    return recs, table


@cocotb.test()
async def program_matches_golden(dut):
    recs, table = program()
    v_init, v_stride = [0, 0, 5, 0xFFFF_FFFF], [64, 0x1_0000_0000, 1, 3]
    exp = {k: 32 * (1 + k % 3) for k in range(64)}
    sh, host, mon = await setup(dut, 1, result=lambda k: exp[k])
    out = await run_program(dut, host, recs, table, n_tokens=3, entry=1, v_init=v_init,
                            v_stride=v_stride)
    golden = S.run(recs, table, n_tokens=3, entry_pc=1, v_init=v_init, v_stride=v_stride,
                   n_eng=N_ENG, n_units=N_UNITS, p=SP)
    assert golden.halted == "done" and len(golden.calls) == 9
    check(sh, out, golden, recs)
    assert out["token"] == 3 and out["status"]["pc"] == len(recs) - 1
    assert await host.read(S.MAGIC) == S.MAGIC_VALUE
    assert await host.read(S.CAPS) == S.caps(SP, N_ENG)
    # the same program again: the shadow starts empty, so every word is written again;
    # the shell keeps the words the first run left (engine tables of calls without one)
    before = dict(sh.regs)
    sh.writes.clear()
    sh.states.clear()
    out = await run_program(dut, host, recs, table, n_tokens=3, entry=1, v_init=v_init,
                            v_stride=v_stride)
    golden = S.run(recs, table, n_tokens=3, entry_pc=1, v_init=v_init, v_stride=v_stride,
                   n_eng=N_ENG, n_units=N_UNITS, p=SP, initial_regs=before)
    check(sh, out, golden, recs)
    mon.check()


@cocotb.test()
async def halt_codes(dut):
    recs, table = program(2)
    sh, host, mon = await setup(dut, 2, result=lambda k: 99 if k == 1 else 32)
    seen = []

    def execute(c):  # the golden run with the shell's RESULTs: call 1 answers 99
        seen.append(c)
        return 99 if len(seen) == 2 else 32

    golden = S.run(recs, table, n_eng=N_ENG, n_units=N_UNITS, p=SP, execute=execute)
    out = await run_program(dut, host, recs, table)
    assert out["status"]["code"] == S.ERR_RESULT and out["trace"][-1]["err"] == S.ERR_RESULT
    assert out["info"] == 99 and out["calls"] == 2 and golden.err == S.ERR_RESULT
    cases = [([S.Record(S.OP_CALL, unit=1, out=1 << SP["SEQ_TAB_AW"])], S.ERR_INDEX),
             ([S.Record(7)], S.ERR_OP), ([S.Record(S.OP_CALL, unit=N_UNITS)], S.ERR_UNIT)]
    if N_ENG:  # an engine block past the table's end
        cases.append(([S.Record(S.OP_CALL, unit=1, eng=(1 << SP["SEQ_TAB_AW"]) - 3 * N_ENG + 1)],
                      S.ERR_INDEX))
    for bad, code in cases:
        sh.writes.clear()
        out = await run_program(dut, host, bad, table)
        assert out["status"]["code"] == code and out["calls"] == 0, (bad, out)
        assert sh.writes == [], sh.writes
        assert S.run(bad, table, n_eng=N_ENG, n_units=N_UNITS, p=SP).err == code
    mon.check()


@cocotb.test()
async def watchdog_abort_and_host_drop(dut):
    recs = [S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0, expected=0,
                     watchdog=6), S.Record(S.OP_HALT)]
    table = [(0x1000, 32)]
    sh, host, mon = await setup(dut, 3, dur=lambda k: None)  # calls never end by themselves
    out = await run_program(dut, host, recs, table)
    assert out["status"]["code"] == S.ERR_WATCHDOG and out["trace"][0]["err"] == S.ERR_WATCHDOG
    # ABORT: SOFT_RESET is written, the shell ends the call, the sequencer halts ABORTED
    recs[0].watchdog = 0
    sh.writes.clear()

    async def abort():
        for _ in range(40):
            await RisingEdge(dut.clk)
        await host.write(S.CTRL, S.ABORT)

    out = await run_program(dut, host, recs, table, during=abort)
    assert out["status"]["code"] == S.ERR_ABORT and (csr.SOFT_RESET, 1) in sh.writes
    assert not sh.busy
    # a dropped host write (op_seq_hostgate's pulse): the sequencer halts at the next record
    sh.dur = lambda k: 30
    recs2 = [S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0, expected=0)] * 3
    recs2 += [S.Record(S.OP_HALT)]

    async def drop():
        while await host.read(S.CALLS) < 1:  # reads pass while a program runs
            pass
        dut.host_drop.value = 1
        await RisingEdge(dut.clk)
        dut.host_drop.value = 0

    out = await run_program(dut, host, recs2, table, during=drop)
    assert out["status"]["code"] == S.ERR_HOST and out["status"]["dropped"]
    assert out["calls"] in (1, 2)
    mon.check()


@cocotb.test()
async def program_without_writes_twice(dut):
    """A program as the runtime compiles it (no leading WRITE), run twice: the run-start
    clear alone makes the second run write every word again; a WRITE between calls makes
    the next call write every word; a stream base that carries into its high word; the
    configuration hash arriving long after START (op_cfg_hash takes a cycle per word)."""
    recs, table = program(lead_write=False, mid_write=True)
    v_init, v_stride = [0xFFFF_FFC0, 0, 5, 0xFFFF_FFFF], [64, 0x1_0000_0000, 1, 3]
    exp = {k: 32 * (1 + k % 3) for k in range(64)}
    sh, host, mon = await setup(dut, 4, result=lambda k: exp[k], hash_delay=45,
                                dur=lambda k: random.Random(k).randint(3, 12))
    for run in range(2):
        before = dict(sh.regs)
        sh.writes.clear()
        sh.states.clear()
        out = await run_program(dut, host, recs, table, n_tokens=3, entry=0, v_init=v_init,
                                v_stride=v_stride)
        golden = S.run(recs, table, n_tokens=3, entry_pc=0, v_init=v_init,
                       v_stride=v_stride, n_eng=N_ENG, n_units=N_UNITS, p=SP,
                       initial_regs=before)
        assert golden.halted == "done" and len(golden.calls) == 9
        assert (csr.opnd_base(0) + 4, 1) in golden.writes  # the carry happened
        check(sh, out, golden, recs)
        assert len(golden.calls[0].writes) > 15, run  # every word again
    mon.check()


def raw(rec):
    """A record's words without the encoder's checks (it refuses protected WRITEs)."""
    if rec.op == S.OP_WRITE:
        return [S.OP_WRITE, rec.offset, rec.value, 0, 0, 0, 0, 0]
    return S.encode(rec)


async def run_raw(dut, host, records, table, limit=3000):
    """run_program with the records' words written as they are."""
    await host.write(S.PROG_ADDR, 0)
    for r in records:
        for w in raw(r):
            await host.write(S.PROG_DATA, w)
    if table:
        await host.write(S.PROG_ADDR, S.table_word0(SP))
        for w in S.table_words(table):
            await host.write(S.PROG_DATA, w)
    return await run_program(dut, host, [], [], limit=limit)


@cocotb.test()
async def protected_writes_halt(dut):
    """Package SQ4 item 1. A WRITE record to CTRL (it STARTs a call the waiter then takes
    for the next CALL's: on the card "done, no error" with wrong outputs), to SOFT_RESET
    (it ends whatever runs) or into the sequencer's own window (0xE00..0xEFF, its CTRL
    can ABORT the run) halts with ERR_PROT before anything is written, at the record (PC,
    ERR_INFO); an alias of CTRL above the bus's address bits and the word's other byte
    offsets are protected too. An ordinary WRITE still passes; a host write to N_TOKENS
    while a program runs is dropped and does not stop it."""
    table = [(0x1000, 64)]
    call = [S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=64, out=0, opnds=(0, S.NONE,
                     S.NONE, S.NONE), expected=32, cfg_user=u) for u in range(2)]
    sh, host, mon = await setup(dut, 8, result=lambda k: 32, dur=lambda k: 20)
    aw = int(P["AXIL_ADDR_W"])
    for off in (csr.CTRL, csr.SOFT_RESET, csr.SOFT_RESET + 2, S.CTRL, S.N_TOKENS, S.CFG_HASH,
                0xEFC, 1 << aw, (1 << aw) | csr.SOFT_RESET):
        assert S.protected(off), hex(off)
        recs = [call[0], S.Record(S.OP_WRITE, offset=off, value=7), call[1],
                S.Record(S.OP_HALT)]
        sh.writes.clear()
        sh.states.clear()
        golden = S.run(recs, table, n_eng=N_ENG, n_units=N_UNITS, p=SP,
                       initial_regs=dict(sh.regs))
        assert golden.err == S.ERR_PROT and golden.pc == 1 and len(golden.calls) == 1
        out = await run_raw(dut, host, recs, table)
        assert out["status"]["code"] == S.ERR_PROT, (hex(off), out["status"])
        assert out["status"]["pc"] == 1 and out["info"] == 1 and out["calls"] == 1, out
        assert sh.writes == golden.writes and sh.writes[-1] == (csr.CTRL, 1), hex(off)
        assert len(sh.states) == 1 and out["trace"][0]["err"] == S.ERR_NONE
    for off in (csr.USER, csr.SCRATCH, 0xDFC, 0xF00):  # not protected: written
        assert not S.protected(off), hex(off)
        recs = [S.Record(S.OP_WRITE, offset=off, value=5), call[1], S.Record(S.OP_HALT)]
        sh.writes.clear()
        out = await run_raw(dut, host, recs, table)
        assert out["status"]["done"] and sh.writes[0] == (off, 5), (hex(off), out)
    # the host's write of 7 to N_TOKENS (bit 1 set) during a run: dropped, no abort
    recs = [*call, S.Record(S.OP_HALT)]
    sh.dur = lambda k: 200

    async def poke():
        for _ in range(60):
            await RisingEdge(dut.clk)
        await host.write(S.N_TOKENS, 7)

    out = await run_program(dut, host, recs, table, during=poke)
    assert out["status"]["done"] and out["calls"] == 2, out
    mon.check()


@cocotb.test()
async def no_halt_leaves_the_shell_busy(dut):
    """A watchdog halt ends its call by SOFT_RESET, so the same program can
    run again; a program started while the shell is busy (a host call still running) is
    refused before it writes anything (ERR_BUSY); a START the shell does not take is
    ERR_START, not a wait for ever; FEED_IDLE low is ERR_FEED; an AXI error is ERR_AXI
    and the next run writes every word again; ABORT between records stops before the
    next START."""
    recs = [S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0, expected=32,
                     watchdog=5), S.Record(S.OP_HALT)]
    table = [(0x1000, 32)]
    sh, host, mon = await setup(dut, 7, result=lambda k: 32, dur=lambda k: 600)
    out = await run_program(dut, host, recs, table)
    assert out["status"]["code"] == S.ERR_WATCHDOG and (csr.SOFT_RESET, 1) in sh.writes
    assert out["trace"][0]["err"] == S.ERR_WATCHDOG
    for _ in range(10):
        await RisingEdge(dut.clk)
    assert not sh.busy  # the call was ended
    recs[0].watchdog = 0
    sh.dur = lambda k: 20
    out = await run_program(dut, host, recs, table, limit=3000)
    assert out["status"]["done"] and out["calls"] == 1
    # a busy shell at the start: nothing written
    sh.busy, sh.left = True, -1
    sh.writes.clear()
    out = await run_program(dut, host, recs, table, limit=3000)
    assert out["status"]["code"] == S.ERR_BUSY and sh.writes == [] and out["calls"] == 0
    assert out["info"] & csr.BUSY
    sh.busy, sh.left = False, 0
    # a START not taken
    sh.refuse = {sh.n_start + 1}
    recs2 = [S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0, expected=32,
                      cfg_user=u) for u in range(3)] + [S.Record(S.OP_HALT)]
    out = await run_program(dut, host, recs2, table, limit=3000)
    assert out["status"]["code"] == S.ERR_START and out["calls"] == 2
    assert out["trace"][1]["err"] == S.ERR_START
    # FEED_IDLE low after the call
    sh.feed = False
    out = await run_program(dut, host, recs2, table, limit=3000)
    assert out["status"]["code"] == S.ERR_FEED and out["calls"] == 1
    sh.feed = True
    # an AXI error on a configuration write, then the same program: every word again
    sh.writes.clear()
    sh.bad_write = 3
    out = await run_program(dut, host, recs2, table, limit=3000)
    assert out["status"]["code"] == S.ERR_AXI and len(sh.writes) == 4
    sh.bad_write = None
    sh.writes.clear()
    sh.states.clear()
    before = dict(sh.regs)
    out = await run_program(dut, host, recs2, table, limit=3000)
    golden = S.run(recs2, table, n_eng=N_ENG, n_units=N_UNITS, p=SP, initial_regs=before)
    check(sh, out, golden, recs2)
    # ABORT while the program is between calls (WRITE records): no START follows
    recs3 = [S.Record(S.OP_WRITE, offset=csr.SCRATCH, value=k) for k in range(200)]
    recs3 += recs2
    sh.writes.clear()

    async def abort():
        for _ in range(30):
            await RisingEdge(dut.clk)
        await host.write(S.CTRL, S.ABORT)

    out = await run_program(dut, host, recs3, table, during=abort, limit=3000)
    assert out["status"]["code"] == S.ERR_ABORT and (csr.CTRL, 1) not in sh.writes
    # a hash that never comes: the trace waits, and ABORT still ends the program
    sh.no_hash = {len(sh.states)}
    sh.dur = lambda k: 10

    async def abort_late():
        for _ in range(400):
            await RisingEdge(dut.clk)
        await host.write(S.CTRL, S.ABORT)

    out = await run_program(dut, host, recs2, table, during=abort_late, limit=3000)
    assert out["status"]["code"] == S.ERR_ABORT and out["calls"] == 1, out
    mon.check()
