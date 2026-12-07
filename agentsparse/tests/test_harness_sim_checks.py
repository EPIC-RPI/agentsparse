"""Planted failing cases for the memory-path kernel simulation's checks: a
record with protocol violations is not ok, unwritten output reads
POISON, and a write outside the output region is refused. Pure Python: the functions the
cocotb test uses, fed the case directly."""

import pytest

from agentsparse import results
from agentsparse.harness.memory_path import records as mp_records
from agentsparse.harness.memory_path.model import config, passthrough

# before sim.env, which imports cocotb itself (the skip came one import too late, and a
# runner without cocotb failed collection instead of skipping the file)
pytest.importorskip("cocotb")
from agentsparse.harness.memory_path.sim import test_mp_krnl as mpk  # noqa: E402
from agentsparse.harness.memory_path.sim.env import POISON, outside_reach  # noqa: E402

P = config.params()
BB = P["BEAT_BYTES"]


def test_a_unit_that_skips_a_zero_beat_does_not_pass_as_written():
    """The drain wrote beats 0 and 2 but not beat 1, whose golden value is all zero: read
    as zero, the region would equal the golden output."""
    expected = b"\x11" * BB + bytes(BB) + b"\x22" * BB
    base = 0x1000
    mem = {base: expected[:BB], base + 2 * BB: expected[2 * BB:]}  # beat 1 never written
    got = mpk.drained_region(mem, base, len(expected), BB)
    assert got != expected
    assert got[BB:2 * BB] == bytes([POISON]) * BB
    mem[base + BB] = bytes(BB)  # written, as zero: now it is output
    assert mpk.drained_region(mem, base, len(expected), BB) == expected


def test_a_write_outside_the_output_region_is_refused():
    base, n = 0x8000_0000, 3 * BB
    drain = mpk.write_reach("drain", base, n, BB)
    assert not outside_reach(drain, base, n)  # the region itself
    assert outside_reach(drain, base + n, BB)  # one beat past it
    assert outside_reach(drain, base - BB, BB)  # one beat before it
    for mode in ("sink", "throttled"):  # no write at all
        assert outside_reach(mpk.write_reach(mode, base, n, BB), base, BB)
    assert not outside_reach([], 0, BB)  # no binding: everything allowed (operator use)


def test_a_record_with_protocol_violations_is_not_ok(tmp_path):
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    job = passthrough.job({"beats": 8, "seed": 1}, P)
    counters = dict.fromkeys(config.COUNTERS, 0)
    counters.update(out_beats=job.out_beats(P), busy_cycles=100, beats_delivered=8)
    res = {"unit": "mp_passthrough", "role": "baseline", "mode": "sink", "point": job.point,
           "bit_exact": True, "mismatches": [], "counters": counters,
           "checksum": job.checksum(P), "port_efficiency": 0.08, "beats_per_request": 8,
           "gbps": 1.0, "occ_mean": 1.0,
           "memory_model": {"preset": "hbm_u280_banks2"},
           "protocol_violations": ["V1 cycle 10 dut.out: valid dropped without a transfer"]}
    mp_records.record_run(tmp_path, res, {"beats": 8, "mode": "sink"}, P, tier="sim_rtl",
                          tools={})
    clean = dict(res, protocol_violations=[])
    mp_records.record_run(tmp_path, clean, {"beats": 8, "mode": "sink"}, P, tier="sim_rtl",
                          tools={})
    bad, good = results.load(tmp_path)
    assert bad["ok"] is False and "1 protocol violations" in bad["note"]
    assert bad["metrics"]["protocol_violations"]["value"] == 1
    assert good["ok"] is True
