"""Loose ends of the "Boundary and state" section and of tier pairing: the gap threshold
printed with the question, an expectation about named points (``at NAME = V``), and the
untimed ``est_fpga`` record pairing across target clocks (a second case)."""

from __future__ import annotations

from agentsparse import results
from agentsparse.dossier import boundary, docs
from agentsparse.dossier.docs import Expectation

_N = iter(range(1, 1 << 20))


def _rec(tier: str, role: str, params: dict, metrics: dict, *, ts: str = "10:00:00",
         unit: str = "u") -> dict:
    return {"schema": 1, "id": f"20261121T100000-{next(_N):06x}",
            "ts": f"2026-11-21T{ts}-0500", "study": "s", "visibility": "open", "unit": unit,
            "role": role, "params": params, "harness": "none", "link": "cost", "tier": tier,
            "estimated": tier in ("est_fpga", "synth_asic"), "ok": True,
            "metrics": {k: {"value": v, "unit": "count"} for k, v in metrics.items()},
            "tools": {}, "source": {"commit": "x", "dirty": False, "package": "0"}}


def _section(body: str) -> docs.BoundaryState:
    doc = docs.Document(path=None, exists=True,  # type: ignore[arg-type]
                        sections={"boundary and state": body})
    bs = docs.boundary_state(doc)
    assert bs is not None
    return bs


def test_the_question_names_the_threshold():
    bs = _section("- acc: `N * W`\n")
    rec = _rec("synth_fpga", "candidate", {"N": 4, "W": 8, "clk_mhz": 300.0}, {"ff": 100})
    chk = boundary.check(bs, [rec], lambda r: True)
    q = chk.questions[0].question
    assert f"asked above {boundary.GAP:g}× or below 1/{boundary.GAP:g}" in q
    assert "3.12×" in q


def test_expectation_at_named_points():
    bs = _section("- Expectation: about 3 times the baseline in `ff` at K = 704, because "
                  "N = 4 lanes\n- Expectation: about 2 times the baseline in `lut` at K = "
                  "1056, 1408 and N = 4\n- Expectation: about 1.5 times the baseline in "
                  "`dsp`\n")
    e1, e2, e3 = bs.expectations
    assert (e1.factor, e1.metric, e1.where) == (3.0, "ff", {"K": [704]})
    assert e1.because == "N = 4 lanes"  # the because clause names no point
    assert e2.where == {"K": [1056, 1408], "N": [4]}
    assert e3.where == {} and "where" not in e3.to_dict()
    assert bs.problems == []


def test_measured_ratios_keep_the_expectations_points():
    rows = []
    for k, ff in ((704, 300), (1056, 200)):
        rows.append(_rec("synth_fpga", "candidate", {"K": k, "clk_mhz": 300.0}, {"ff": ff}))
        rows.append(_rec("synth_fpga", "baseline", {"K": k, "clk_mhz": 300.0}, {"ff": 100}))
    every = boundary.measured_ratios("ff", rows, lambda r: True)
    assert sorted(m.ratio for m in every) == [2.0, 3.0]
    exp = Expectation("x", 3.0, "ff", where={"K": [704]})
    only = boundary.measured_ratios("ff", rows, lambda r: True, where=exp.where)
    assert [m.ratio for m in only] == [3.0]


def test_untimed_est_fpga_pairs_with_each_clock_and_its_latest_record():
    p = {"K": 8}
    rows = [
        _rec("est_fpga", "candidate", dict(p), {"lut": 90}),  # yosys: no clock
        _rec("synth_fpga", "candidate", {**p, "clk_mhz": 300.0}, {"lut": 100}, ts="10:00:00"),
        _rec("synth_fpga", "candidate", {**p, "clk_mhz": 300.0}, {"lut": 120}, ts="11:00:00"),
        _rec("synth_fpga", "candidate", {**p, "clk_mhz": 400.0}, {"lut": 150}),
        # another design point and another role never pair with it
        _rec("synth_fpga", "candidate", {"K": 16, "clk_mhz": 300.0}, {"lut": 999}),
        _rec("synth_fpga", "baseline", {**p, "clk_mhz": 300.0}, {"lut": 50}),
    ]
    pairs = results.fidelity(rows, "lut", "est_fpga", "synth_fpga")
    got = sorted((r["params"]["clk_mhz"], r["high_value"], r["ratio"]) for r in pairs)
    assert got == [(300.0, 120, 0.75), (400.0, 150, 0.6)]
    # a clocked est_fpga record pairs only at its own clock
    timed = [{**rows[0], "id": "20261121T100000-ffff01",
              "params": {**p, "clk_mhz": 400.0}}, *rows[1:]]
    pairs = results.fidelity(timed, "lut", "est_fpga", "synth_fpga")
    assert [(r["params"]["clk_mhz"], r["high_value"]) for r in pairs] == [(400.0, 150)]
