"""``harness.operator.cli.run_points``: memory checked before the first point, records
written point by point, one session per unit for a candidate and its baseline (a
run-time parameter apart), the reference unit's run-time parameters declared."""

from __future__ import annotations

import pytest

from agentsparse.harness.operator import cli, units

TKM = {"N_IN": 64, "N_OUT": 128, "K": 8, "DENSE": 0}


def test_the_reference_unit_declares_its_run_time_parameters():
    u = units.get("topk_matvec")
    assert u.per_call == ("K", "DENSE")
    assert "K" not in u.build_keys and "N_IN" in u.build_keys


def test_candidate_and_baseline_share_one_session(monkeypatch):
    opened = []
    real = cli._Sessions.get

    def spy(self, unit, params):
        s = real(self, unit, params)
        opened.append(id(s))
        return s

    monkeypatch.setattr(cli._Sessions, "get", spy)
    pts = [{"unit": "topk_matvec", "params": TKM, "frames": 3, "with_baseline": True,
            "baseline_params": {"DENSE": 1}},
           {"unit": "topk_matvec", "params": {**TKM, "K": 4}, "frames": 2, "seed": 1}]
    runs = cli.run_points(pts, "golden", None, {})
    assert [r["role"] for r in runs] == ["candidate", "baseline", "candidate"]
    assert all(r["bit_exact"] for r in runs)
    assert len(set(opened)) == 1  # K and DENSE are per call: one build serves all three


def test_points_that_do_not_fit_stop_before_the_first_runs(monkeypatch):
    done = []
    big = {"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 1_500_000}
    small = {"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 4}
    with pytest.raises(SystemExit,
                       match=r"(?s)do not fit in memory .nothing was run.*point 1: op_dense"):
        cli.run_points([small, big], "golden", None, {}, on_point=done.append)
    assert done == []  # the small first point did not run either


def test_each_point_is_handed_on_when_it_ends(monkeypatch):
    done = []
    real = cli.call_of
    calls = {"n": 0}

    def flaky(unit, pt, params, root=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("the card hung on the second point")
        return real(unit, pt, params, root)

    monkeypatch.setattr(cli, "call_of", flaky)
    pts = [{"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 4},
           {"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 4, "seed": 2}]
    with pytest.raises(RuntimeError, match="second point"):
        cli.run_points(pts, "golden", None, {}, on_point=done.append)
    assert len(done) == 1 and done[0][0]["bit_exact"]  # the first point's runs survive


def test_the_cli_records_each_point_before_a_later_one_fails(tmp_path, monkeypatch):
    import argparse
    import json

    from agentsparse import results

    real = cli.call_of
    calls = {"n": 0}

    def flaky(unit, pt, params, root=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("second point failed")
        return real(unit, pt, params, root)

    monkeypatch.setattr(cli, "call_of", flaky)
    real_init = cli._Sessions.__init__
    monkeypatch.setattr(cli._Sessions, "__init__",  # golden takes no build directory
                        lambda self, backend, options: real_init(self, backend, {}))
    pts = tmp_path / "points.json"
    pts.write_text(json.dumps([{"unit": "op_dense_small", "params": {"N_IN": 256},
                                "frames": 4},
                               {"unit": "op_dense_small", "params": {"N_IN": 256},
                                "frames": 4, "seed": 2}]))
    (tmp_path / "results").mkdir()
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    args = argparse.Namespace(points=str(pts), unit=None, set=None, build_dir=str(tmp_path / "b"),
                              backend="golden", json=False, level=None)
    with pytest.raises(RuntimeError):
        cli.sim(args, None, (None, None), tmp_path)
    recs = results.load(tmp_path)
    assert len(recs) == 1 and recs[0]["unit"] == "op_dense_small"


@pytest.mark.parametrize("backend", ["sim", "fastsim"])
def test_a_simulator_record_carries_the_simulator_versions(tmp_path, monkeypatch, backend):
    """A record of an RTL-simulation backend names the Verilator and cocotb it
    ran on (the golden backend, a test-only path the CLI does not offer, names none). The
    session runs the golden model here; the versions are stubbed."""
    import argparse
    import json

    from agentsparse import results
    from agentsparse.hwtools import sim as hw_sim

    monkeypatch.setattr(hw_sim, "provenance",
                        lambda: {"verilator": "Verilator 9.9", "cocotb-config": "9.9"})
    real_init = cli._Sessions.__init__
    monkeypatch.setattr(cli._Sessions, "__init__",
                        lambda self, b, options: real_init(self, "golden", {}))
    pts = tmp_path / "points.json"
    pts.write_text(json.dumps([{"unit": "op_dense_small", "params": {"N_IN": 256},
                                "frames": 2}]))
    (tmp_path / "results").mkdir()
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    args = argparse.Namespace(points=str(pts), unit=None, set=None,
                              build_dir=str(tmp_path / "b"), backend=backend, json=False,
                              level=None)
    cli.sim(args, None, (None, None), tmp_path)
    recs = results.load(tmp_path)
    assert recs and all(r["tools"].get("verilator") == "Verilator 9.9"
                        and r["tools"].get("cocotb-config") == "9.9"
                        and r["tools"].get("backend") == backend for r in recs), recs
