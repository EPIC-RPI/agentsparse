"""Record conventions of results.md (bands, sizing metrics, spot keys, power activity, memory
model), enforced when a record is appended and reported as warnings by ``asp results validate``;
and the cell catalogue's magnitude bias and ``asp replay cells`` (harness.md, replay)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.cells import catalogue
from agentsparse.harness.replay import cli as replay_cli
from agentsparse.results import conventions

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"


def _rec(metrics, *, link="projection", tier="projection", tools=None, workload=None):
    return results.record(None, study="s", visibility="open", unit="u", link=link, tier=tier,
                          metrics=metrics, tools=tools or {}, workload=workload)


# ── bands and inconclusive ──────────────────────────────────────────────────────────────


def test_a_band_needs_both_ends_and_holds_its_nominal():
    ok = _rec({"speedup": (2.0, "x"), "speedup_low": (1.5, "x"), "speedup_high": (3.0, "x"),
               "inconclusive": False})
    assert conventions.problems(ok) == []
    assert conventions.bands(ok) == {"speedup": (1.5, 2.0, 3.0)}
    half = _rec({"speedup": (2.0, "x"), "speedup_low": (1.5, "x")})
    assert "needs both" in conventions.problems(half)[0]
    outside = _rec({"time_us": (9.0, "us"), "time_us_low": (1.0, "us"),
                    "time_us_high": (5.0, "us")})
    assert "outside its band" in conventions.problems(outside)[0]
    upside = _rec({"time_us_low": (5.0, "us"), "time_us_high": (1.0, "us")})
    assert "low 5.0 > high 1.0" in conventions.problems(upside)[0]


def test_inconclusive_agrees_with_the_ratio_band():
    wrong = _rec({"speedup": (2.0, "x"), "speedup_low": (0.9, "x"),
                  "speedup_high": (3.0, "x"), "inconclusive": False})
    assert "contains 1" in conventions.problems(wrong)[0]
    touching = _rec({"speedup": (2.0, "x"), "speedup_low": (1.0, "x"),
                     "speedup_high": (3.0, "x"), "inconclusive": True})
    assert conventions.problems(touching) == []  # touching 1 is inconclusive
    not_bool = _rec({"inconclusive": (1, "count")})
    assert "boolean" in conventions.problems(not_bool)[0]


# ── sizing statistics ───────────────────────────────────────────────────────────────────


def test_sizing_metrics_have_their_units_and_are_whole():
    good = _rec({"acc_bits": 20, "acc_abs_sum_bits": 23, "saturated": 31}, link="accuracy",
                tier="eval")
    assert good["metrics"]["acc_bits"]["unit"] == "bits"  # default unit (results.md)
    assert good["metrics"]["saturated"]["unit"] == "count"
    assert conventions.problems(good) == []
    bad = _rec({"acc_bits": (20.5, "bits"), "saturated": (3, "events")}, link="accuracy",
               tier="eval")
    found = " ".join(conventions.problems(bad))
    assert "acc_bits: must be a whole number" in found and "saturated: unit must be" in found


# ── landing-spot tools keys ─────────────────────────────────────────────────────────────


def test_spot_keys_belong_to_projections_and_are_well_formed():
    tools = {"spot": "hbm3_controller", "spot_ref": "hbm3_controller[latency=120]",
             "spot_status": "provisional", "projection_fidelity": "low",
             "spot_band": json.dumps({"metric": "speedup"})}
    assert conventions.problems(_rec({"speedup": (2.0, "x")}, tools=tools)) == []
    wrong = _rec({"lut": 3}, link="cost", tier="synth_fpga", tools=tools)
    assert "belong to projection records" in conventions.problems(wrong)[0]
    bad = dict(tools, spot_status="maybe", spot_ref="ddr5_controller", spot_band="{")
    found = " ".join(conventions.problems(_rec({"speedup": (2.0, "x")}, tools=bad)))
    assert "spot_status" in found and "spot_ref" in found and "spot_band must be JSON" in found


# ── power activity ──────────────────────────────────────────────────────────────────────


def test_power_activity_source_and_coverage():
    gate = _rec({"power_dyn_w": (1e-3, "W"), "activity_coverage": 0.97}, link="cost",
                tier="route_asic", workload="gate:tb/x")
    assert conventions.problems(gate) == []
    assert conventions.power_source(gate) == ("gate", "tb/x")
    default = _rec({"power_dyn_w": (1e-3, "W"), "activity_coverage": 0.5}, link="cost",
                   tier="route_asic", workload="default-activity")
    assert "belongs to an rtl: or gate:" in conventions.problems(default)[0]
    unstated = _rec({"power_dyn_w": (0.031, "W"), "lut": 430}, link="cost", tier="route_fpga")
    assert conventions.power_source(unstated) == ("unstated", "")
    assert "power without an activity source" in conventions.problems(unstated)[0]
    unnamed = _rec({"power_dyn_w": (1e-3, "W")}, link="cost", tier="route_asic",
                   workload="rtl:")
    assert "name the vector set" in conventions.problems(unnamed)[0]


def test_append_refuses_a_broken_record_and_load_reads_old_files(tmp_path):
    target = tmp_path / "records.jsonl"
    bad = _rec({"speedup": (2.0, "x"), "speedup_low": (0.9, "x"),
                "speedup_high": (3.0, "x"), "inconclusive": False})
    with pytest.raises(results.RecordError, match="contains 1"):
        results.append(target, bad)
    assert not target.exists()
    # a record written directly to disk still loads (load checks schema only)
    target.write_text(json.dumps(bad) + "\n")
    assert results.load(target)[0]["id"] == bad["id"]


def test_validate_reports_conventions_as_warnings(tmp_path, capsys):
    from agentsparse.results import cli as results_cli

    parser = argparse.ArgumentParser()
    results_cli.register(parser.add_subparsers(dest="command"))
    # the fixture itself is 1.0 clean: its only warnings are its card runs written before
    # card runs named their bitstream (results.md, "Conventions": a card run names its
    # bitstream, whenever written; no date condition)
    args = parser.parse_args(["results", "validate", "--records",
                              str(FIXTURE / "results" / "records.jsonl")])
    assert args.func(args) == 0
    warned = [ln for ln in capsys.readouterr().out.splitlines() if "warning:" in ln]
    assert warned and all(ln.endswith("card run that names no bitstream (no "
                                      "tools.xclbin_sha256 and no identity_unverified saying "
                                      "why; results.md, Card runs)") for ln in warned)
    # a convention-breaking record written on disk is reported as a warning
    target = tmp_path / "records.jsonl"
    unstated = _rec({"power_dyn_w": (0.031, "W")}, link="cost", tier="route_fpga")
    target.write_text(json.dumps(unstated) + "\n")
    args = parser.parse_args(["results", "validate", "--records", str(target)])
    assert args.func(args) == 0  # warnings never fail validation
    out = capsys.readouterr().out
    assert "warning: power without an activity source" in out
    assert "with convention warnings (results.md)" in out


STUDIES_ENV = "ASP_TEST_STUDIES_DIR"


def study_record_files() -> list[Path]:
    """The records files of the open studies under ``$ASP_TEST_STUDIES_DIR``; none when it
    is unset (no directory above the checkout is searched)."""
    where = os.environ.get(STUDIES_ENV, "").strip()
    if not where:
        return []
    return sorted(p for p in Path(where).glob("*/results/records.jsonl")
                  if "private" not in p.parts[-3])


def test_the_studies_come_from_the_variable_only(tmp_path, monkeypatch):
    for name in ("open-x", "private-y"):
        (tmp_path / name / "results").mkdir(parents=True)
        (tmp_path / name / "results" / "records.jsonl").write_text("")
    monkeypatch.delenv(STUDIES_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert study_record_files() == []
    monkeypatch.setenv(STUDIES_ENV, str(tmp_path))
    assert study_record_files() == [tmp_path / "open-x" / "results" / "records.jsonl"]


def test_shipped_case_records_meet_the_hard_rules():
    """Every record the open studies hold still loads and breaks no refused convention.
    The studies are named by ``$ASP_TEST_STUDIES_DIR`` (a directory holding study
    directories), never searched for above the checkout: a ``cases/`` directory above a
    clone may be anything."""
    if not os.environ.get(STUDIES_ENV, "").strip():
        pytest.skip(f"no studies named ({STUDIES_ENV} unset)")
    files = study_record_files()
    if not files:
        pytest.skip(f"no study records under {STUDIES_ENV}")
    for f in files:
        for r in results.load(f):
            assert conventions.problems(r) == [], (f, r["id"])


# ── item 8: magnitude bias and the catalogue command ─────────────────────────────────────


def test_magnitude_bias_sees_a_cell_that_always_shrinks():
    ch = cells.characterize("mul_bam")  # broken-array: drops low partial products
    assert ch["bias"] == pytest.approx(0.0)  # positive and negative errors cancel
    assert ch["mag_bias"] < 0 and ch["mag_bias"] == pytest.approx(-ch["med"])
    assert ch["mag_bias_rel"] < 0
    exact = cells.characterize("mul_exact")
    assert exact["mag_bias"] == 0 and exact["mag_bias_rel"] == 0
    # two's-complement truncation floors: large negative bias, small magnitude bias
    t6 = cells.characterize("mul_trunc6")
    assert t6["bias"] < -80 and abs(t6["mag_bias"]) < 2


def test_mag_bias_by_hand():
    a, b = np.array([3, -3]), np.array([5, 5])
    y = np.array([14, -14])  # both shrink by one
    assert float(np.mean(np.abs(y) - np.abs(a * b))) == -1.0
    assert float(np.mean(y - a * b)) == 0.0


def _cells_cmd(argv, capsys):
    parser = argparse.ArgumentParser()
    replay_cli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["replay", "cells", *argv])
    code = args.func(args)
    return code, capsys.readouterr().out


def test_replay_cells_prints_the_catalogue(capsys, tmp_path):
    code, out = _cells_cmd(["--errors"], capsys)
    assert code == 0
    head = out.splitlines()[0]
    assert "mag bias" in head and "LUT" not in head
    assert len(out.splitlines()) == 1 + len(catalogue.entries())
    code, out = _cells_cmd(["--markdown"], capsys)
    assert out.startswith("| cell | class | op | params |") and "| LUT |" in out
    row = next(ln for ln in out.splitlines() if ln.startswith("| mul_exact |"))
    assert row.split("|")[-5].strip() == "65"  # cost read from catalogue.jsonl
    empty = tmp_path / "none.jsonl"
    empty.write_text("")
    code, out = _cells_cmd(["--records", str(empty)], capsys)
    mul = next(ln for ln in out.splitlines() if ln.startswith("mul_exact "))
    assert mul.split()[-4:] == ["-", "-", "-", "-"]
    code, out = _cells_cmd([], capsys)  # the plain list and drift check, as before
    assert "latency" in out and code == 0
