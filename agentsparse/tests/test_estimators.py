"""hbm_pricing: the request-pricing estimator against its two measured sources."""

import json
from pathlib import Path

import pytest

import agentsparse.estimators  # noqa: F401  (registers the model)
from agentsparse.estimate import estimate, list_models
from agentsparse.estimators.hbm_pricing import PROFILES, engine_runlength_mix, price_port

FIX = json.loads((Path(__file__).parent / "fixtures" / "hbm_pricing_silicon.json").read_text())


def test_registered_and_tagged_estimated():
    assert "hbm_pricing" in list_models()
    phases = [{"name": "p", "ports": [{"name": "a", "requests": [(4, 16)]}]}]
    r = estimate("hbm_pricing", phases=phases)
    assert r["estimated"] is True and r["profile"] == "axi3_hbm_pc_256"
    assert r["cycles"] == pytest.approx(64 * 1.02)
    assert r["phases"][0]["ports"][0]["binding"] == "port"
    assert r["port_ceiling_gbps"] == pytest.approx(9.6)


def test_engine_runlength_table_within_5pct():
    """The raw-AXI profile reproduces the fetch engine's run-length sweep (measured) within 5 %."""
    cal = FIX["engine_runlength"]
    for pt in cal["points"]:
        mix = [(c, b) for b, c in engine_runlength_mix(cal["n_vectors"], pt["runlen"], cal["seed"])]
        r = estimate("hbm_pricing", profile=cal["profile"],
                     phases=[{"name": "fetch", "ports": [{"name": "pc", "requests": mix}]}])
        eff = r["phases"][0]["ports"][0]["port_efficiency"]
        assert abs(eff / pt["port_efficiency"] - 1) < 0.05, (pt, eff)
    # the run-length-1 point is occupancy-bound, the long runs port-bound
    prof = PROFILES["axi3_hbm_pc_256"]
    r1 = price_port([(c, b) for b, c in engine_runlength_mix(32768, 1, 1)], prof)
    r8 = price_port([(c, b) for b, c in engine_runlength_mix(32768, 8, 1)], prof)
    assert r1["binding"] == "occupancy" and r8["binding"] == "port"


def test_vitis_silicon_points_within_15pct():
    """The Vitis profile reproduces Parts 1-3's silicon points from their request mixes,
    with one fixed (non-memory) term per kernel mode fitted from that mode's `fit` point."""
    fixed = {}
    clk = FIX["clock_mhz"]
    for pt in FIX["vitis_points"]:
        if pt.get("fit"):
            r = estimate("hbm_pricing", profile="vitis_maxi_512", phases=pt["phases"])
            fixed[pt["mode"]] = pt["us"] * clk - r["cycles"]
            assert fixed[pt["mode"]] >= 0
    fixed.setdefault("dense_inferred", fixed["dense_explicit"])  # same kernel structure
    worst = 0.0
    for pt in FIX["vitis_points"]:
        r = estimate("hbm_pricing", profile="vitis_maxi_512", phases=pt["phases"],
                     fixed_cycles=fixed[pt["mode"]])
        err = abs(r["us"] / pt["us"] - 1)
        worst = max(worst, err)
        assert err < 0.15, (pt["point"], r["us"], pt["us"])
    assert worst < 0.10  # measured 2026-09-08: 7 % worst case


def test_in_flight_scaling_and_errors():
    prof = PROFILES["vitis_maxi_512"]
    r16 = price_port([(128, 16)], prof, in_flight=16)
    r4 = price_port([(128, 16)], prof, in_flight=4)
    assert r4["cycles"] > r16["cycles"]  # PREFETCH 4 costs more than 16
    with pytest.raises(KeyError):
        estimate("hbm_pricing", phases=[], profile="nope")
    with pytest.raises(ValueError):
        price_port([(1, 32)], PROFILES["axi3_hbm_pc_256"])  # beyond the 16-beat AXI3 burst


def test_bank_profile_counts_locality_and_bank_openings():
    from agentsparse.estimators.hbm_pricing import PROFILES, locality_counts

    prof = PROFILES["axi3_hbm_pc_256_banks"]
    stride2 = [(k * 256, 4) for k in range(128)]  # 256 B apart: 64 per 16 KiB row
    local, acts = locality_counts(stride2, prof)
    assert local == 126 and acts == 2  # two row changes; each bank opened twice
    one_bank = [(k * 16384, 4) for k in range(10)]  # a new row of bank 0 every request
    assert locality_counts(one_bank, prof) == (0, 10)


def test_bank_profile_bounds():
    """The bank bound binds on a 16 KiB stride (4 beats per 16 cycles), the saving makes a
    local stream faster than a scattered one, and the plain profile is unchanged."""
    from agentsparse.estimators.hbm_pricing import hbm_pricing

    def pe(profile, local, acts, n=4096, beats=4):
        r = hbm_pricing([{"name": "j", "ports": [{"name": "pc", "requests": [(n, beats)],
                                                  "in_flight": 17, "local_requests": local,
                                                  "bank_activations": acts}]}],
                        profile=profile)
        return r["phases"][0]["ports"][0]

    bank = pe("axi3_hbm_pc_256_banks", 0, 4096)
    assert bank["binding"] == "bank" and abs(bank["port_efficiency"] - 0.25) < 1e-9
    near = pe("axi3_hbm_pc_256_banks", 4032, 64)["port_efficiency"]
    far = pe("axi3_hbm_pc_256_banks", 0, 300)["port_efficiency"]
    assert near > far and abs(far - 68 / 98.6) < 1e-6
    plain = pe("axi3_hbm_pc_256", 4032, 4096)  # ignores the locality inputs
    assert plain["binding"] == "occupancy" and abs(plain["port_efficiency"] - 68 / 86 / 1.02) < 1e-9
