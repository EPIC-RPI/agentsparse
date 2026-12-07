"""Two model-tier pricing records at one point on two memory-port profiles are two
points (``results.point_key``) and pair only with the baseline of their own profile
(``results.vs_baseline``). Numbers are made up."""

from __future__ import annotations

from agentsparse import results
from agentsparse.results.query import profile_of


def _rec(n: int, role: str, profile: str, cycles: float, *, estimator: bool = False) -> dict:
    tools = ({"estimator": f"hbm_pricing:{profile}"} if estimator
             else {"estimator": "hbm_pricing", "profile": profile})
    return {"schema": 1, "id": f"20261121T1200{n:02d}-{n:06x}",
            "ts": f"2026-11-21T12:00:{n:02d}-0500",
            "study": "s", "visibility": "open", "unit": "u", "role": role,
            "params": {"T": 16}, "harness": "operator", "link": "behaviour", "tier": "model",
            "estimated": True, "ok": True, "metrics": {"cycles": {"value": cycles,
                                                                  "unit": "cycles"}},
            "tools": tools, "source": {"commit": "x", "dirty": False, "package": "0"}}


def test_profile_is_part_of_the_point_and_of_pairing():
    a, b = _rec(1, "candidate", "axi3_hbm_pc_256", 100.0), _rec(2, "candidate", "ddr4", 300.0)
    ba, bb = _rec(3, "baseline", "axi3_hbm_pc_256", 50.0), _rec(4, "baseline", "ddr4", 100.0)
    assert results.point_key(a) != results.point_key(b)
    pairs = {p["candidate_id"]: p for p in results.vs_baseline([a, b, ba, bb], "cycles")}
    assert pairs[a["id"]]["baseline_id"] == ba["id"] and pairs[a["id"]]["ratio"] == 2.0
    assert pairs[b["id"]]["baseline_id"] == bb["id"] and pairs[b["id"]]["ratio"] == 3.0


def test_profile_read_from_the_estimator_form_and_absent_elsewhere():
    assert profile_of(_rec(5, "candidate", "ddr4", 1.0, estimator=True)) == "ddr4"
    assert profile_of({"tools": {"vivado": "2023.2"}}) == ""
