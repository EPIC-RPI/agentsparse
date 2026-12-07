"""Masters bound to one DDR bank share it in simulation (``memory_plan.DDR_SHARE``,
``memory_plan.share_model``, ``hwtools/sim.py::SharedBank`` and its C++ twin in
``fastsim/harness.cpp``): two plain readers (``op_rd_probe``) on DDR[0] read about 0.91,
0.31 and 0.135 beats per active cycle each with 16-, 4- and 1-beat bursts, as on the card
(CALIBRATION.md section 4: 0.938 / 0.882, 0.309, 0.135; the two-constant model gave 0.085
at one beat), where each had a bank of its own before (0.997); DDR[1] has its own
constants (its pair on the card: 0.568 / 0.311 / 0.084); a reader alone on a bank, and
one reader on each bank, are unchanged; fastsim and cocotb give the same counters."""

from __future__ import annotations

import numpy as np
import pytest

from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import engine_sim, fastsim, memory_plan
from agentsparse.harness.operator.model import rd_probe as rp
from agentsparse.hwtools.sim import SharedBank

FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_both = pytest.mark.skipif(not (FAST and COCOTB), reason=f"simulator absent: {WHY_C}")


def test_shared_bank_golden():
    b = SharedBank(0.5, 4.0)
    assert b.serve(0, 10, 16) == 10 and b.free == 18
    assert b.serve(0, 12, 4) == 18 and b.free == 20  # same master: no turn
    assert b.serve(1, 30, 4) == 30 and b.free == 36  # another master: turn cost
    assert (b.bursts, b.switches) == (3, 1)
    # a turn costs at most turn_beat cycles a beat; every burst at least floor cycles
    c = SharedBank(0.5, 4.0, turn_beat=1.5, floor=3.0)
    assert c.serve(0, 0, 1) == 0 and c.free == 3.0  # 0.5 lifted to the floor
    assert c.serve(1, 0, 1) == 3.0 and c.free == 6.0  # 0.5 + min(4, 1.5) = 2.0 -> 3.0
    assert c.serve(0, 0, 4) == 6.0 and c.free == 12.0  # 2.0 + min(4, 6) = 6.0
    assert memory_plan.share_model(32) == (0.194, 5.69, 3.48, 0.0)
    assert memory_plan.share_model(33)[0] == 0.655 and memory_plan.share_model(33)[3] == 5.95
    assert memory_plan.share_model(33)[2] == SharedBank.NO_CAP


def test_share_groups_only_for_a_shared_bank():
    from agentsparse.harness.operator import engines
    from agentsparse.harness.operator.model import config

    p = config.params()
    two = engines.EngineSpec("op_rd_probe", 2, 1, [32, 32])
    split = engines.EngineSpec("op_rd_probe", 2, 1, [32, 33])
    assert fastsim.ddr_share_groups(two, None, p) == [[3, 4]]
    assert fastsim.ddr_share_groups(split, None, p) == []
    assert fastsim.ddr_share_groups(None, None, p) == []
    # a shell master bound to the bank an engine uses shares it too
    assert fastsim.ddr_share_groups(engines.EngineSpec("op_rd_probe", 1, 1, [32]),
                                    {"res": "DDR[0]"}, p) == [[1, 3]]


def _two(pcs, backend="fastsim", span=1 << 17, beats=16, tmp=None):
    rng = np.random.default_rng(0)
    img = [[rng.integers(0, 256, span, dtype=np.uint8)] for _ in pcs]
    pat = rp.sequential(span // (16 // beats), beats=beats)
    r = engine_sim.run("op_rd_probe", len(pcs), np.stack([pat] * len(pcs)), img, pcs=pcs,
                       backend=backend, build_dir=tmp, checked=False, properties=False)
    assert r["bit_exact"], r
    return r


@needs_fast
@pytest.mark.sim
def test_two_readers_share_one_ddr_bank(tmp_path):
    shared = _two([32, 32], tmp=tmp_path)
    split = _two([32, 33], tmp=tmp_path)
    bpc = [e["beats_per_active_cycle"] for e in shared["engines"]]
    assert all(0.85 < v < 0.95 for v in bpc), bpc  # card 0.938 / 0.882
    alone = [e["beats_per_active_cycle"] for e in split["engines"]]
    assert all(v > 0.97 for v in alone), alone  # one bank each: the latency ramp only
    want = memory_plan.DDR_SHARE
    assert want["beat"] > 0 and want["switch"] > 0


@needs_fast
@pytest.mark.sim
def test_short_bursts_and_the_second_bank_follow_the_card(tmp_path):
    """The refit: the 1-beat point on DDR[0] (card 0.135; the two-constant model 0.085)
    and DDR[1]'s pair with its own constants (card 0.568 / 0.311 / 0.084), each within
    2 %, with both banks loaded at once as on the card (ddr_all4)."""
    card = {16: (0.910, 0.568), 4: (0.309, 0.311), 1: (0.135, 0.0838)}
    for beats, (d0, d1) in card.items():
        r = _two([32, 32, 33, 33], beats=beats, span=1 << 19, tmp=tmp_path)  # as fitted
        bpc = [e["beats_per_active_cycle"] for e in r["engines"]]
        for got, want in ((bpc[0], d0), (bpc[1], d0), (bpc[2], d1), (bpc[3], d1)):
            assert abs(got / want - 1) < 0.02, (beats, bpc)


@needs_both
@pytest.mark.sim
def test_shared_bank_cocotb_equals_fastsim(tmp_path):
    for pcs, beats in (([32, 32], 16), ([32, 32, 33, 33], 1)):  # each bank's own model
        a = _two(pcs, "fastsim", span=1 << 12, beats=beats, tmp=tmp_path / f"f{len(pcs)}")
        b = _two(pcs, "sim", span=1 << 12, beats=beats, tmp=tmp_path / f"s{len(pcs)}")
        assert a["busy_cycles"] == b["busy_cycles"]
        assert a["engines"] == b["engines"]
