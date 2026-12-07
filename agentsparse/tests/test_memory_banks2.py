"""The multi-stream bank sweep: its job builder, the hbm_u280_banks2 preset and the fit
script's plain-Python masters (no simulator needed)."""

import pytest

from agentsparse.harness.memory_path.example import bank_fit, bank_jobs
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config, zip2
from agentsparse.hwtools.sim import AxiReadMemory

P2 = config.params({"OUT_BEATS": 2})


def test_interleave_indices_take_turns_by_group():
    # 2 regions 4 blocks apart, groups of 2: a a b b a a b b
    assert bank_jobs.indices(2, 4 * 512, 16, 2, 8) == [0, 1, 4, 5, 2, 3, 6, 7]
    assert bank_jobs.indices(3, 1 << 20, 16, 1, 4) == [0, 2048, 4096, 1]
    with pytest.raises(ValueError):
        bank_jobs.indices(2, 100, 16, 1, 4)  # spacing not a whole block


def test_interleave_job_states_its_requests_and_knobs():
    job = protocol.build_job("mp_index_gather", {"regions": 4, "spacing": (1 << 20) + 512,
                                                 "block_beats": 16, "n": 64}, P2,
                             bank_fit.JOB_REF)
    assert job.requests[:3] == [(0, 16), ((1 << 20) + 512, 16), (2 * ((1 << 20) + 512), 16)]
    assert job.point["pattern"] == "interleave" and job.point["coalesce"] is False
    assert len(job.table) == 64


def _stride_period(preset, beats, n=120):
    """Cycles per request of a 16 KiB stride (one bank, a new row every request)."""
    reqs = [(k * 16384, beats) for k in range(n)]
    mem = {a + 32 * i: b"" for a, b in reqs for i in range(b)}
    m = AxiReadMemory.preset(preset, mem, jitter=0)
    bank_fit.replay_list(reqs, m)
    return (m.r_beat_cycles[-1] - m.r_beat_cycles[0]) / (n - 1)


def test_banks2_bank_busy_grows_with_the_burst():
    """Card: 15.9 cycles per request at 1-4 beats, 16.7 at 8, 22.3 at 16. hbm_u280_banks
    has 16 at every length; banks2 holds a re-opened bank max(16, 11.3 + beats x 2/3)."""
    assert _stride_period("hbm_u280_banks", 4) == pytest.approx(16, abs=0.3)
    assert _stride_period("hbm_u280_banks", 16) == pytest.approx(16, abs=0.3)
    assert _stride_period("hbm_u280_banks2", 4) == pytest.approx(16, abs=0.3)
    assert _stride_period("hbm_u280_banks2", 8) == pytest.approx(11.3 + 16 / 3, abs=0.3)
    assert _stride_period("hbm_u280_banks2", 16) == pytest.approx(11.3 + 32 / 3, abs=0.3)


def test_banks2_leaves_the_other_presets_unchanged():
    for name in ("hbm_u280", "hbm_u280_banks"):
        assert "row_open" not in AxiReadMemory.PRESETS[name]
    m = AxiReadMemory.preset("hbm_u280_banks", {0: b""})
    assert m.row_open == 0.0 and m.stats()["settings"]["row_open"] == 0.0


def test_zip_master_is_credit_bound_at_small_credit():
    """Two streams, one 16-beat request each in flight: about 32 beats per round trip."""
    job = zip2.job({"streams": 2, "beats": 2048, "stride_pages": 257, "credit": 16}, P2)
    reqs = job.all_requests()
    mem = {a: b"" for off, n in reqs for a in range(off, off + 32 * n, 32)}
    m = AxiReadMemory.preset("hbm_u280", mem, n_ids=4, seed=1)
    out = bank_fit.replay_zip(job.tag_requests, zip2.credit_limit(16, P2), 2, m)
    assert 0.2 < out["port_efficiency"] < 0.33
    assert len(m.ar_log) == len(reqs)


def test_declared_fit_points_and_sweep_membership():
    assert bank_fit.is_fit("mp_index_gather", "candidate",
                           {"pattern": "strided", "block_beats": 16, "stride": 32, "n": 2048,
                            "OUT_BEATS": 2})
    assert not bank_fit.is_fit("mp_index_gather", "baseline",
                               {"pattern": "strided", "block_beats": 16, "stride": 32,
                                "n": 2048})
    keys = bank_fit.sweep_keys()
    assert len(keys) == 57


def test_banks2_pricing_profile_prices_the_bank_busy_time():
    """axi3_hbm_pc_256_banks2: a 16 KiB stride of 16-beat requests is bank bound at
    11.3 + 16 x 2/3 cycles per request (card 22.3); the banks profile says 16 (port)."""
    from agentsparse.estimators import hbm_pricing

    reqs = [(k * 16384, 16) for k in range(64)]
    prof = hbm_pricing.PROFILES["axi3_hbm_pc_256_banks2"]
    busy = hbm_pricing.bank_busy_cycles(reqs, prof)
    assert busy == pytest.approx(64 * (11.3 + 16 * 2 / 3))
    port = {"name": "pc", "requests": [(64, 16)], "bank_busy": busy,
            "bank_activations": 64}
    r = hbm_pricing.hbm_pricing([{"ports": [port]}], profile="axi3_hbm_pc_256_banks2")
    assert r["phases"][0]["ports"][0]["binding"] == "bank"
    old = hbm_pricing.hbm_pricing([{"ports": [port]}], profile="axi3_hbm_pc_256_banks")
    assert old["cycles"] == pytest.approx(64 * 16)  # bank_busy ignored without row_open
