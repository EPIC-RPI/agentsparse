"""Tests of the operator-harness golden models (one or more per golden function)."""

import numpy as np
import pytest

from agentsparse.harness.operator.model import (
    config,
    csr,
    dense_small,
    feed,
    passthrough,
    shell,
    unit_select,
)

P = config.params()


def test_params_and_headers():
    assert P["IN_W"] == P["OUT_W"] == P["BEAT_W"] == 256 and P["OUT_BEATS"] == 1
    assert P["DS_OUT_BEATS"] == 4 and P["N_OPND"] == 4 and len(config.COUNTERS) == 20
    assert config.check_committed()
    for bad in ({"OUT_BEATS": 2}, {"N_OPND": 5}, {"NOPE": 1}):
        with pytest.raises(ValueError):
            config.params(bad)


def test_register_file_and_call_registers():
    rf = csr.RegisterFile(P, 2)
    regs = csr.call_registers(unit_index=1, frames=3, frame_bytes=64, cfg_user=7,
                              out_base=0x2_0000_1000, out_bytes=4096,
                              operands=[(0x1000, 192), (0x4000_0000, 2048)])
    for off, v in regs.items():
        rf.write(off, v)
    assert rf.read(csr.opnd_base(1)) == 0x4000_0000 and rf.read(csr.OUT_BASE + 4) == 2
    assert rf.read(csr.STATUS, status=0xC, calls=5) == 0xC | (5 << 16)
    assert rf.read(csr.MAGIC) == csr.MAGIC_VALUE
    assert rf.read(csr.GEOMETRY) == csr.geometry(P, 2)
    rf.write(csr.CTRL, 1)
    assert rf.starts == 1 and rf.read(0x7F0) == 0
    c = dict.fromkeys(config.COUNTERS, 0) | {"in_beats": (1 << 33) + 5}
    off = csr.counter_offset("in_beats")
    assert rf.read(off, counters=c) == 5 and rf.read(off + 4, counters=c) == 2
    assert csr.COUNTERS_BASE + 8 * len(config.COUNTERS) == csr.CHECKSUM
    with pytest.raises(ValueError):
        csr.call_registers(unit_index=0, frames=1 << 32, frame_bytes=32, cfg_user=0,
                           out_base=0, out_bytes=0, operands=[])


def test_feed_frames_and_gate():
    stream = bytes(range(256)) * 1  # 8 beats
    beats = feed.frames(stream, 64, 32)
    assert [last for _, last in beats] == [False, True] * 4
    with pytest.raises(ValueError):
        feed.frames(stream, 48, 32)
    out = [(bytes([k]) * 32, k % 4 == 3) for k in range(8)]
    g = feed.gate(out, 2, 4096, 32)
    assert g["dropped"] == 0 and g["last_at"] == 7 and len(g["written"]) == 256
    g = feed.gate(out, 2, 96, 32)
    assert g["dropped"] == 5 and g["last_at"] == 2 and len(g["written"]) == 96


def test_unit_select():
    assert unit_select.select(1, 2) == 1 and unit_select.select(5, 2) == 0


def test_passthrough_copies():
    x = np.arange(12, dtype=np.int8).reshape(3, 4)
    y = passthrough.passthrough(x)
    assert np.array_equal(x, y) and y is not x


def test_dense_small_exact_and_wrap():
    rng = np.random.default_rng(0)
    x = rng.integers(-128, 128, (3, 64))
    w = rng.integers(-128, 128, (32, 64))
    b = rng.integers(-2**31, 2**31, 32)
    y = dense_small.dense_small(x, w, b)
    ref = (x.astype(np.int64) @ w.T.astype(np.int64) + b + 2**31) % 2**32 - 2**31
    assert y.dtype == np.int32 and np.array_equal(y, ref)
    worst = dense_small.dense_small(np.full((1, 64), -128), np.full((32, 64), -128))
    assert int(worst[0, 0]) == 64 * 16384
    with pytest.raises(ValueError):
        dense_small.dense_small(x, w[:16])
    assert dense_small.cfg_user(64, True, P) == 2 | (1 << 16)


def test_dense_small_requests():
    reqs = dense_small.requests(96, 2, True, 0x4000_0000 + 4096 - 64, 0x5000_0000, P)
    assert reqs[0] == (0x5000_0000, 4)
    w = reqs[1:]
    assert sum(n for _, n in w) == 2 * 96
    assert w[0] == (0x4000_0000 + 4096 - 64, 2)  # cut at the page end
    assert all((a % 4096) + n * 32 <= 4096 for a, n in w)
    assert dense_small.requests(64, 0, True, 0, 0, P) == []


def test_shell_control_and_judge():
    # a START while busy is ignored; busy is tested one cycle late, so the first cycle
    # after the drain went idle still ignores it, the next accepts it
    trace = shell.control([{"csr_start": 1}, {"csr_start": 1}, {"done": 1},
                           {"csr_start": 1, "drain_idle": 0}, {"csr_start": 1},
                           {"csr_start": 1}])
    assert [t["start"] for t in trace] == [1, 0, 0, 0, 0, 1]
    assert [t["calls"] for t in trace] == [0, 0, 0, 1, 1, 1]
    assert shell.read_requests(4096 - 64, 128, P) == [(4096 - 64, 2), (4096, 2)]
    call = shell.Call("u", 1, 32, 0, bytes(32), bytes(range(32)), 4096)
    want = shell.expected_counters(call, P)
    raw = {"counters": {**dict.fromkeys(config.COUNTERS, 0), **{k: v for k, v in want.items()
                                                                  if k in config.COUNTERS}},
           "result": 32, "checksum": want["checksum"], "status": 0xC}
    assert shell.judge(call, raw, P, bytes(range(32)))["bit_exact"]
    bad = shell.judge(call, raw, P, bytes(32))
    assert not bad["bit_exact"] and "byte 1" in bad["mismatches"][0]


def test_active_cycles():
    cyc = [{"clear": 1}, {"run": 1}, {"run": 1, "arvalid": 1}, {"run": 1, "occupancy": 3},
           {"run": 1, "rvalid": 1}, {"run": 0, "rvalid": 1}, {"run": 1}]
    assert shell.active_cycles(cyc) == 3
    assert shell.active_cycles(cyc + [{"clear": 1}, {"run": 1, "rvalid": 1}]) == 1
    rf = csr.RegisterFile(P, 1)
    assert rf.read(csr.ACTIVE, active=(5 << 32) | 9) == 9
    assert rf.read(csr.ACTIVE + 4, active=(5 << 32) | 9) == 5
    assert csr.ACTIVE == csr.CHECKSUM + 8 and csr.MAGIC_VALUE in csr.MAGIC_VALUES


def test_checksum_is_the_memory_path_one():
    from agentsparse.harness.memory_path.model.checksum import fletcher64

    beats = [bytes([k]) * 32 for k in range(5)]
    assert shell.checksum(beats, 32) == fletcher64(b"".join(beats), 32)
    assert shell.checksum([], 32) == 0
