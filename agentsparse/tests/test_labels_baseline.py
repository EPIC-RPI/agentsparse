"""Role and variant from the command line, the baseline as a point of the same unit, the
harness library on a study's source path, and what ``asp check`` says is installed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse import study as study_mod
from agentsparse.flow import check, params, records, regress, sweep
from agentsparse.harness import lib

PKG_ROOT = Path(__file__).resolve().parents[1]

CONFIG = '''PARAMS = {"N": 8, "K": 2, "DENSE": 0, "ACC_W": 2}


def derive(p):
    return {"ACC_W": p["K"].bit_length()}


from agentsparse.flow.params import finalize

finalize(globals())
'''

TEST = '''from config import PARAMS


def test_point():
    assert PARAMS["K"] <= PARAMS["N"]
'''

STUDY = '''[study]
name   = "tiny"
flavor = "rtl"
top    = "unit"
'''


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY)
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "model" / "test_unit.py").write_text(TEST)
    for name in (params.ENV, records.ENV_ROLE, records.ENV_VARIANT):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(PKG_ROOT), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]))
    return root


def _declare_baseline(root: Path, body: str = 'params = {DENSE = 1, K = "@N"}') -> None:
    with (root / "study.toml").open("a") as fh:
        fh.write(f"\n[baseline]\n{body}\nvariant = \"dense\"\n")


# ── labels ──────────────────────────────────────────────────────────────────────────────


def test_labels_reach_every_record(study, monkeypatch):
    monkeypatch.setenv(records.ENV_ROLE, "baseline")
    monkeypatch.setenv(records.ENV_VARIANT, "v2")
    out = regress.Run(study, through="golden", echo=None).run()
    assert out["ok"] and (out["role"], out["variant"]) == ("baseline", "v2")
    rec = results.load(study)[-1]
    assert (rec["role"], rec["variant"]) == ("baseline", "v2")
    # explicit arguments win over the environment
    regress.Run(study, through="golden", echo=None, role="candidate", variant="v3").run()
    rec = results.load(study)[-1]
    assert (rec["role"], rec["variant"]) == ("candidate", "v3")


def test_label_errors_and_parsers(monkeypatch):
    monkeypatch.setenv(records.ENV_ROLE, "reference")
    with pytest.raises(records.LabelError):
        records.labels()
    parser = cli.build_parser()
    for argv in (["regress", "--role", "baseline", "--variant", "x"],
                 ["synth", "--role", "baseline"], ["sweep", "--grid", "K=1", "--role",
                                                   "baseline", "--baseline-set", "DENSE=1"],
                 ["gls", "--variant", "x"], ["mutate", "--role", "baseline"],
                 ["equiv", "m", "--variant", "x"]):
        args = parser.parse_args(argv)
        assert getattr(args, "role", None) or getattr(args, "variant", None)
    with pytest.raises(SystemExit):
        parser.parse_args(["regress", "--role", "reference"])


def test_recorder_writes_one_record_per_candidate_point(tmp_path, study):
    rec = records.Recorder(study, {"K": 99}, role="baseline",
                           as_params=[{"K": 2}, {"K": 4}], as_note="stands for two")
    rec.add(link="cost", tier="synth_fpga", metrics={"lut": 7}, ok=True)
    rows = results.load(study)
    assert [r["params"] for r in rows] == [{"K": 2}, {"K": 4}]
    assert all(r["role"] == "baseline" and r["note"] == "stands for two" for r in rows)


# ── the baseline as a point of the same unit ────────────────────────────────────────────


def test_baseline_overrides_and_study_section(study):
    values = params.effective(study, {"K": 4})
    assert params.baseline_overrides({"K": 4}, {"DENSE": 1, "K": "@N"}, values) == {
        "K": 8, "DENSE": 1}
    with pytest.raises(params.ParamError, match="does not define"):
        params.baseline_overrides({}, {"NOPE": 1}, values)
    with pytest.raises(params.ParamError, match="no parameter"):
        params.baseline_overrides({}, {"K": "@NOPE"}, values)
    _declare_baseline(study)
    st = study_mod.load(study)
    assert st.baseline_params == {"DENSE": 1, "K": "@N"} and st.baseline["variant"] == "dense"
    (study / "study.toml").write_text(STUDY + "\n[baseline]\nparam = 1\n")
    with pytest.raises(study_mod.StudyError, match=r"\[baseline\]"):
        study_mod.load(study)


def test_regress_role_baseline_runs_the_baseline_point(study):
    _declare_baseline(study)
    out = regress.Run(study, overrides={"K": 4}, through="golden", echo=None,
                      role="baseline").run()
    # it ran at the baseline point (K = N, DENSE = 1) ...
    assert out["ok"] and out["point"] == "DENSE-1_K-8" and out["params"]["K"] == 8
    rec = results.load(study)[-1]
    # ... and is recorded with the candidate's parameters, derived widths included
    assert rec["params"] == {"N": 8, "K": 4, "DENSE": 0, "ACC_W": 3}
    assert (rec["role"], rec["variant"]) == ("baseline", "dense")
    assert "baseline: this unit at DENSE=1, K=@N" in rec["note"]
    regress.Run(study, overrides={"K": 4}, through="golden", echo=None).run()
    pairs = results.vs_baseline(results.load(study), "passed", tier="model")
    assert len(pairs) == 1 and pairs[0]["baseline_id"] == rec["id"]


def test_sweep_runs_the_baseline_once_per_remaining_point(study):
    pts = sweep.points({"K": [2, 4]}, {})
    jobs = sweep.baseline_jobs(study, pts, {"DENSE": 1, "K": "@N"}, "dense")
    assert len(jobs) == 1 and jobs[0].overrides == {"K": 8, "DENSE": 1}
    assert [p["K"] for p in jobs[0].record_as] == [2, 4]
    # another N is another remaining-parameter combination
    jobs = sweep.baseline_jobs(study, sweep.points({"K": [2], "N": [8, 16]}, {}),
                               {"DENSE": 1, "K": "@N"}, None)
    assert sorted(j.overrides["K"] for j in jobs) == [8, 16]


def test_sweep_end_to_end_pairs_candidates_with_the_baseline(study):
    _declare_baseline(study)
    env = {**os.environ, "PYTHONPATH": str(PKG_ROOT)}
    proc = subprocess.run([sys.executable, "-m", "agentsparse.cli", "-C", str(study), "sweep",
                           "--grid", "K=2,4", "--through", "golden", "--variant", "sel",
                           "--json"], capture_output=True, text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    out = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert [r["role"] for r in out["rows"]] == ["candidate", "candidate", "baseline"]
    rows = results.load(study)
    base = [r for r in rows if r["role"] == "baseline"]
    assert len(base) == 2 and {r["variant"] for r in base} == {"dense"}
    assert {r["variant"] for r in rows if r["role"] == "candidate"} == {"sel"}
    pairs = results.vs_baseline(rows, "passed", tier="model")
    assert len(pairs) == 2 and all(p["baseline_id"] for p in pairs)


# ── harness library on the source path ──────────────────────────────────────────────────


def test_library_sources_are_added_when_instantiated(tmp_path):
    user = tmp_path / "user.sv"
    user.write_text("// asp_fifo is mentioned in a comment only\nmodule user;\n"
                    "  asp_ram_sdp #(.AW(4), .DW(8)) u_ram (.clk(clk));\nendmodule\n")
    plain = tmp_path / "plain.sv"
    plain.write_text("module plain; /* asp_ram_sdp */ endmodule\n")
    assert lib.used_by([user]) == [lib.SOURCES["asp_ram_sdp"]]
    assert lib.used_by([plain]) == []
    assert lib.with_library([user, lib.SOURCES["asp_ram_sdp"]]) == [
        user, lib.SOURCES["asp_ram_sdp"]]  # never twice
    (tmp_path / "hw" / "rtl").mkdir(parents=True)
    (tmp_path / "hw" / "rtl" / "user.sv").write_text(user.read_text())
    assert regress.design_sources(tmp_path)[-1] == lib.SOURCES["asp_ram_sdp"]


# ── asp check ───────────────────────────────────────────────────────────────────────────


def test_check_names_subpackages_and_their_commands():
    cmds = check.commands()
    assert cmds["flow"] == ["check", "depends check|pin", "slots run", "new", "regress",
                            "sweep", "synth", "sim", "trace", "fit"]
    assert "gls" in cmds["verify"] and any(c.startswith("results ") for c in cmds["results"])
    assert any(c.startswith("regress --replay") for c in cmds["bridge"])
    text = check.render({"site_config": None, "part": None, "template": None, "steps": {},
                         "subpackages": {**cmds, "missing": None}})
    assert "asp regress" in text and "missing" in text and "NOT INSTALLED" in text
