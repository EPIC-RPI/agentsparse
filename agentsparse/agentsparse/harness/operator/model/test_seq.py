"""Tests of the sequencer's golden model (``model/seq.py``): records, expansion against the
runtime's own register functions and shadow, the configuration hash against zlib, the
host gate, the wait's checks, token values, the trace and register file, and whole
programs with loops, bindings and every halt code."""

import zlib

import pytest

from agentsparse.harness.operator import engines
from agentsparse.harness.operator.model import config, csr
from agentsparse.harness.operator.model import seq as S

P = config.params()


def test_records_round_trip():
    recs = [S.Record(S.OP_CALL, unit=2, frames=3, frame_bytes=544, cfg_user=0x10,
                     out=5, opnds=(1, 2, S.NONE, S.NONE), eng=9, expected=3 * 1056,
                     watchdog=20, bind={"out": 1, "stream": 3, "user": 0}),
            S.Record(S.OP_WRITE, offset=0x3C, value=0x8000_0001, bind={"value": 2}),
            S.Record(S.OP_LOOP), S.Record(S.OP_HALT)]
    for r in recs:
        w = S.encode(r)
        assert len(w) == S.REC_WORDS
        assert S.decode(w) == r
    assert S.encode(recs[0])[0] & 0xF == S.OP_CALL
    with pytest.raises(ValueError):
        S.encode(S.Record(S.OP_CALL, out=0x1000))
    with pytest.raises(ValueError):
        S.encode(S.Record(S.OP_CALL, bind={"user": 4}))
    assert S.table_words([(0x1_2345_6780, 96)]) == [0x2345_6780, 1, 96, 0]
    assert S.table_word0() == 8 * 512
    with pytest.raises(ValueError):
        S.params({"SEQ_TAB_AW": 13})
    assert "`define SEQ_REC_AW 9" in S.header_text(S.params())


def test_expand_is_the_runtimes_register_protocol():
    table = [(0x1000, 64), (0x4000_0000, 2048), (0x2_0000_0040, 4096), (0x900, 32),
             (0x9_0000, 640), (0xA_0000, 640), (0xB_0000, 640), (0xC_0000, 640),
             (0xD_0000, 640), (0xE_0000, 640)]
    rec = S.Record(S.OP_CALL, unit=1, frames=2, frame_bytes=32, cfg_user=7, out=2,
                   opnds=(0, 1, S.NONE, S.NONE), expected=64)
    want = csr.call_registers(unit_index=1, frames=2, frame_bytes=32, cfg_user=7,
                              out_base=0x2_0000_0040, out_bytes=4096,
                              operands=[(0x1000, 64), (0x4000_0000, 2048), (0, 0), (0, 0)])
    assert S.call_regs(rec, table, [0] * 4, 0) == want
    shadow: dict[int, int] = {}
    w = S.expand(rec, table, [0] * 4, 0, shadow)
    assert w[:-1] == list(want.items()) and w[-1] == (csr.CTRL, 1)
    # the same call again: START alone (the card runtime writes nothing else either)
    assert S.expand(rec, table, [0] * 4, 0, shadow) == [(csr.CTRL, 1)]
    # V bindings: the stream base and the output base move, cfg_user too (32-bit wrap)
    rec2 = S.Record(S.OP_CALL, unit=1, frames=2, frame_bytes=32, cfg_user=0xFFFF_FFFF,
                    out=2, opnds=(0, 1, S.NONE, S.NONE), expected=64,
                    bind={"stream": 0, "out": 1, "user": 2})
    v = [0xFFFF_F000, 0x1_0000_0000, 2, 0]
    w = dict(S.expand(rec2, table, v, 0, shadow))
    assert w[csr.opnd_base(0)] == 0xFFFF_F000 + 0x1000 - (1 << 32)
    assert w[csr.opnd_base(0) + 4] == 1  # the carry into the high word
    assert w[csr.OUT_BASE + 4] == 3 and w[csr.USER] == 1
    # an engine block: N x 3 entries from eng, engines.table_registers' words in order
    rec3 = S.Record(S.OP_CALL, unit=1, frames=4, frame_bytes=32, out=2,
                    opnds=(0, S.NONE, S.NONE, S.NONE), eng=4, expected=128)
    regs = S.call_regs(rec3, table, [0] * 4, 2)
    tab = engines.table_registers([[table[4], table[5], table[6]],
                                   [table[7], table[8], table[9]]])
    assert list(regs.items())[-len(tab):] == list(tab.items())
    with pytest.raises(IndexError):
        S.call_regs(S.Record(S.OP_CALL, out=99), table, [0] * 4, 0)
    sh = {csr.USER: 1}
    assert S.expand(S.Record(S.OP_WRITE, offset=csr.USER, value=5, bind={"value": 0}),
                    table, [3, 0, 0, 0], 0, sh) == [(csr.USER, 8)]
    assert sh == {}  # a WRITE: the next CALL writes every word


def test_walk_bus_route():
    for n_eng in (0, 1, 4):
        walk = S.config_walk(n_eng)
        table = [(0x1000 * (k + 1), 32 * (k + 1)) for k in range(4 + 3 * n_eng)]
        rec = S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0,
                       opnds=(1, 2, 3, S.NONE), eng=4 if n_eng else None)
        regs = S.call_regs(rec, table, [0] * 4, n_eng)
        assert [w["off"] for w in walk] == list(regs)
        assert len(walk) == S.n_cfg_words(n_eng, P)
        assert [w["sh_idx"] for w in walk] == list(range(len(walk)))
    assert [w["kind"] for w in S.config_walk(0)[:9]] == list(S.WALK_KINDS[:9])
    assert S.config_walk(2)[-1] == {"off": 0x400 + 0x40 + 24 + 8, "entry": ("eng", 1, 2),
                                    "word": 2, "kind": "table", "sh_idx": 19 + 17}
    assert S.bus_grant(True, True) == "ex" and S.bus_grant(False, True) == "wt"
    assert S.bus_grant(False, False) is None
    assert S.bus_transactions([("wt", False, 4, 9)]) == [("wt", False, 4, None)]
    assert S.route(0xE00) == 1 and S.route(0xEFC) == 1 and S.route(0xDFC) == 0
    assert S.route(0xF00) == 0 and S.route(0x10) == 0


def test_cfg_hash_is_crc32():
    words = [0, 1, 0xDEADBEEF, 0xFFFFFFFF, 0x80000000]
    st = 0xFFFFFFFF
    for w in words:
        st = S.crc32_word(st, w)
    assert st ^ 0xFFFFFFFF == zlib.crc32(b"".join(w.to_bytes(4, "little") for w in words))
    assert S.crc32_words(words) == st ^ 0xFFFFFFFF
    regs = csr.call_registers(unit_index=0x13, frames=1, frame_bytes=32, cfg_user=0,
                              out_base=0x1_0000_0000, out_bytes=32,
                              operands=[(0x40, 32), (0, 0), (0, 0), (0, 0)])
    cw = S.cfg_words(regs, 0, P)
    assert len(cw) == S.n_cfg_words(0, P) == 19
    assert cw[0] == 3 and cw[4:6] == [0, 1]  # SEL_W bits of the unit select
    assert len(S.cfg_words(regs, 4, P)) == 19 + 36
    assert S.cfg_hash(regs, 0, P) == S.crc32_words(cw)
    assert S.hash_chain([1, 2]) == zlib.crc32(b"\1\0\0\0\2\0\0\0")


def test_gate_wait_tokens_trace():
    assert S.gate(csr.USER, False) == "pass" and S.gate(csr.USER, True) == "drop"
    assert S.gate(csr.SOFT_RESET, True) == "pass" and S.gate(S.CTRL, True) == "pass"
    assert S.gate(0xEFC, True) == "pass" and S.gate(0xF00, True) == "drop"
    busy = 1 | (4 << 16)
    done = csr.FEED_IDLE | (5 << 16)
    assert S.wait_check([busy, busy, done], 96, 96, 4) == (S.ERR_NONE, 3)
    assert S.wait_check([busy, done], 64, 96, 4) == (S.ERR_RESULT, 2)
    assert S.wait_check([5 << 16], 96, 96, 4) == (S.ERR_FEED, 1)
    assert S.wait_check([6 << 16], 96, 96, 4) == (S.ERR_CALLS, 1)
    assert S.wait_check([busy] * 3, 96, 96, 4) == (S.ERR_WATCHDOG, 3)
    assert S.wait_check([csr.FEED_IDLE], 0, 0, 0xFFFF) == (S.ERR_NONE, 1)  # wraps
    # FEED_IDLE is checked before RESULT (the host's order): both wrong is ERR_FEED
    assert S.wait_check([busy, 5 << 16], 64, 96, 4) == (S.ERR_FEED, 2)
    # the count unchanged with busy low: the START was never taken
    assert S.wait_check([csr.FEED_IDLE | (4 << 16)], 96, 96, 4) == (S.ERR_START, 1)
    assert S.wait_check([busy, csr.FEED_IDLE | (4 << 16)], 96, 96, 4) == (S.ERR_START, 2)
    assert S.init_check(busy) == S.ERR_BUSY and S.init_check(done) == S.ERR_NONE
    regs = {off: 0x100 + k for k, off in enumerate(S.cfg_offsets(2, P))}
    assert S.cfg_words(regs, 2, P) == [v & (0xF if k == 0 else S.MASK32)
                                       for k, v in enumerate(regs.values())]
    assert S.token_values([5, S.MASK64], [3, 1], 2) == [11, 1]
    e = S.trace_entry(7, 2, 0, 100, 900, 0xABCD)
    assert S.parse_trace(e + [1]) == [{"call": 7, "unit": 2, "err": 0, "t_start": 100,
                                       "t_done": 900, "hash": 0xABCD}]


def test_register_file():
    rf = S.RegisterFile(n_eng=4)
    rf.write(S.N_TOKENS, 3)
    rf.write(S.V_INIT + 8, 0x10)
    rf.write(S.V_INIT + 12, 0x2)
    rf.write(S.V_STRIDE + 24, 0x40)
    rf.write(S.PROG_ADDR, 5)
    for w in (11, 12):
        rf.write(S.PROG_DATA, w)
    assert rf.store == {5: 11, 6: 12} and rf.read(S.PROG_ADDR) == 7
    assert rf.v() == ([0, 0x2_0000_0010, 0, 0], [0, 0, 0, 0x40])
    rf.write(S.N_TOKENS, 9, busy=True)  # dropped while a program runs
    assert rf.read(S.N_TOKENS) == 3
    rf.write(S.CTRL, S.START)
    rf.write(S.CTRL, S.ABORT, busy=True)
    assert (rf.starts, rf.aborts) == (1, 1)
    assert rf.read(S.MAGIC) == S.MAGIC_VALUE and rf.read(S.CAPS) == (9 | 10 << 8
                                                                       | 9 << 16 | 4 << 24)
    rf.write(S.TRACE_ADDR, 1)
    assert [rf.read(S.TRACE_DATA, trace=[4, 5, 6]) for _ in range(2)] == [5, 6]
    assert rf.read(S.CYCLES + 4, {"cycles": 3 << 32}) == 3 and rf.read(0xEFC) == 0


def _prog(n_heads: int = 3):
    """t tokens x n_heads calls, the stream and output moving with t through V[0], V[1]."""
    table = [(0x10_0000, 64), (0x20_0000, 4096), (0x30_0000, 32)]
    recs = [S.Record(S.OP_WRITE, offset=csr.SCRATCH, value=0x8000_0000)]
    for h in range(n_heads):
        recs.append(S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=64, cfg_user=h,
                             out=2, opnds=(0, 1, S.NONE, S.NONE), expected=32,
                             bind={"stream": 0, "out": 1}))
    recs += [S.Record(S.OP_LOOP), S.Record(S.OP_HALT)]
    return recs, table


def test_run_loops_and_halts():
    recs, table = _prog()
    r = S.run(recs, table, n_tokens=4, entry_pc=1, v_stride=[64, 32, 0, 0])
    assert r.halted == "done" and r.t == 4 and len(r.calls) == 12
    assert [c.t for c in r.calls] == [t for t in range(4) for _ in range(3)]
    assert r.calls[4].regs[csr.opnd_base(0)] == 0x10_0000 + 64
    assert r.calls[4].regs[csr.OUT_BASE] == 0x30_0000 + 32
    assert len(set(r.hashes)) == 12  # every call's configuration differs
    # the first call writes every word, a head change only USER, a token change the bases
    assert len(r.calls[0].writes) == 20 and r.calls[1].writes == [(csr.USER, 1),
                                                                  (csr.CTRL, 1)]
    assert {o for o, _ in r.calls[3].writes} == {csr.USER, csr.opnd_base(0), csr.OUT_BASE,
                                                csr.CTRL}
    assert r.writes[0] == (csr.SCRATCH, 0x8000_0000)
    assert S.run(recs, table, execute=lambda c: 0).halted == S.ERRORS[S.ERR_RESULT]
    assert S.run([S.Record(7)], table).err == S.ERR_OP
    assert S.run([S.Record(S.OP_CALL, unit=5)], table, n_units=3).err == S.ERR_UNIT
    assert S.run([S.Record(S.OP_CALL, out=7)], table).err == S.ERR_INDEX
    assert S.run([S.Record(S.OP_LOOP)], table, n_tokens=1).err == S.ERR_OP  # a zero word
    assert S.run([S.Record(S.OP_LOOP)] * 3, table, n_tokens=5, entry_pc=1,
                 p={"SEQ_REC_AW": 1}).err == S.ERR_PC
    listing = S.disassemble(recs, table, ["op_passthrough", "op_dense_small"])
    assert "CALL  op_dense_small" in listing and "LOOP" in listing and "+V0" in listing


def _ahead(records, table, v, n_eng, shadow):
    """The records as the sequencer runs them with compare ahead: the CALL after a CALL
    is compared (the shadow takes its words) once the first call's writes are issued,
    while it runs; its own writes are issued after it."""
    writes = []
    compared = None
    for k, rec in enumerate(records):
        if rec.op == S.OP_CALL and compared != k:
            S.compare(rec, table, v, n_eng, shadow)
        writes += S.issue(rec, v, shadow)
        nxt = records[k + 1] if k + 1 < len(records) else None
        if rec.op == S.OP_CALL and nxt is not None and nxt.op == S.OP_CALL:
            S.compare(nxt, table, v, n_eng, shadow)  # while this call runs
            compared = k + 1
    return writes


@pytest.mark.parametrize("n_eng", [0, 2])
def test_compare_ahead_issues_the_expanders_writes(n_eng):
    import random

    rng = random.Random(5 + n_eng)
    table = [(rng.choice([0, 0x1000 * k, 0x1_0000_0000 + 64 * k]), rng.choice([0, 32, 64]))
             for k in range(24)]
    v = [0xFFFF_FFC0, 0x1_0000_0000, 3, 0]
    for _ in range(50):
        recs = []
        for _ in range(rng.randint(1, 12)):
            if rng.random() < 0.15:
                recs.append(S.Record(S.OP_WRITE, offset=rng.choice([csr.USER, csr.SCRATCH]),
                                     value=rng.randint(0, 9), bind=rng.choice([{}, {"value": 2}])))
                continue
            recs.append(S.Record(
                S.OP_CALL, unit=rng.randint(0, 2), frames=rng.randint(1, 3),
                frame_bytes=rng.choice([32, 64]), cfg_user=rng.randint(0, 2),
                out=rng.randint(0, 23), opnds=tuple(rng.choice([S.NONE, rng.randint(0, 23)])
                                                    for _ in range(4)),
                eng=rng.choice([None, rng.randint(0, 18)]) if n_eng else None,
                bind=rng.choice([{}, {"stream": 0}, {"out": 1, "user": 2}])))
        want: list[tuple[int, int]] = []
        sh: dict[int, int] = {}
        for rec in recs:
            want += S.expand(rec, table, v, n_eng, sh)
        assert _ahead(recs, table, v, n_eng, S.Shadow(n_eng)) == want


def test_shadow_and_issue():
    sh = S.Shadow(0)
    table = [(0x1000, 64), (0x2000, 32)]
    rec = S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=1, opnds=(0, 1, S.NONE,
                                                                             S.NONE))
    assert S.compare(rec, table, [0] * 4, 0, sh) == 19  # 7 scalars + 4 x 3 operand words
    assert sh.first() == 0 and S.compare(rec, table, [0] * 4, 0, sh) == 0
    w = S.issue(rec, [0] * 4, sh)
    assert w == S.expand(rec, table, [0] * 4, 0, {}) and sh.first() is None
    rec.cfg_user = 5
    assert S.compare(rec, table, [0] * 4, 0, sh) == 1
    assert S.issue(rec, [0] * 4, sh) == [(csr.USER, 5), (csr.CTRL, 1)]
    assert S.issue(S.Record(S.OP_WRITE, offset=csr.USER, value=1, bind={"value": 0}),
                   [2, 0, 0, 0], sh) == [(csr.USER, 3)]
    assert S.compare(rec, table, [0] * 4, 0, sh) == 19  # forgotten: every word again
    sh.clear()
    assert sh.first() is None and S.issue(rec, [0] * 4, sh) == [(csr.CTRL, 1)]
    with pytest.raises(IndexError):
        S.compare(S.Record(S.OP_CALL, out=9), table, [0] * 4, 0, sh)
    assert sh.first() is None  # nothing queued on a bad index


def test_protected_writes():
    """Package SQ4 item 1: CTRL, SOFT_RESET and the sequencer's window, by the word the
    bus sees (low AXIL_ADDR_W bits, word aligned); the encoder refuses them and offsets
    outside the map; the walk halts with ERR_PROT at the record, nothing written; the
    issue writes nothing and keeps the shadow."""
    prot = [csr.CTRL, csr.CTRL + 3, csr.SOFT_RESET, csr.SOFT_RESET + 1, S.CTRL, S.N_TOKENS,
            S.HASH_COUNT, 0xEFF, 0x1000, 0x1018, 0x3E00]
    free = [csr.STATUS, csr.USER, csr.SCRATCH, csr.opnd_base(0), 0x01C, 0x014, 0xDFF, 0xF00,
            0x1020]
    assert all(S.protected(o) for o in prot) and not any(S.protected(o) for o in free)
    for off in (csr.CTRL, csr.SOFT_RESET, S.CTRL, S.V_INIT):
        with pytest.raises(ValueError, match="protected"):
            S.encode(S.Record(S.OP_WRITE, offset=off, value=1))
    with pytest.raises(ValueError, match="outside"):
        S.encode(S.Record(S.OP_WRITE, offset=0x1020, value=1))
    table = [(0x1000, 32)]
    call = S.Record(S.OP_CALL, unit=1, frames=1, frame_bytes=32, out=0, expected=32)
    for off in (csr.CTRL, csr.SOFT_RESET, S.CTRL, 0x1000):
        r = S.run([call, S.Record(S.OP_WRITE, offset=off, value=1), call,
                   S.Record(S.OP_HALT)], table)
        assert (r.err, r.pc, len(r.calls)) == (S.ERR_PROT, 1, 1), hex(off)
        assert r.writes == r.calls[0].writes  # the first call's words and START only
    sh = S.Shadow(0)
    S.compare(call, table, [0] * 4, 0, sh)
    assert S.issue(S.Record(S.OP_WRITE, offset=csr.SOFT_RESET, value=1), [0] * 4, sh) == []
    assert sh.first() == 0  # nothing forgotten or taken
    assert S.ERRORS[S.ERR_PROT].startswith("WRITE to a protected")
