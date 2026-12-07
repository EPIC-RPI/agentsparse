"""The bridge inside the flow: --replay, the agreement step and its record, results import."""

from __future__ import annotations

import getpass
import json
import os
import shutil
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.bridge import agreement, replay
from agentsparse.bridge.evidence import from_document, import_documents
from agentsparse.flow import regress

FIX = Path(__file__).parent / "fixtures" / "bridge"
CAP = FIX / "l10_subset"

CONFIG = '''PARAMS = {"K": 8, "N_IN": 16, "N_OUT": 4}

from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
'''

GOLDEN = '''import numpy as np
from config import PARAMS


def topk(x, k):
    return np.argsort(-np.abs(np.asarray(x, dtype=np.int64)), kind="stable")[:k]


def test_select():
    assert list(topk([0, 3, -3, 1], 2)) == [1, 2]
'''

AGREE = '''import sys

import numpy as np
from config import PARAMS
from test_golden import topk

from agentsparse.bridge import agreement

rp, res = agreement.start(PARAMS, tie_rule="low_index", rows=PARAMS["N_OUT"])
if rp is None:
    sys.exit(0)
w = rp["weight_int"].astype(np.int64)
for vec in rp:
    res.vector()
    x = vec["input_int"].astype(np.int64)
    sel = topk(x, PARAMS["K"])
    xm = np.zeros_like(x)
    xm[sel] = x[sel]
    res.selection(vec["index"], sel, vec["selected"], x)
    res.values(vec["index"], "output_int", w @ xm, vec["output_int"])
sys.exit(agreement.finish(res))
'''


@pytest.fixture
def study(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\nflavor = "rtl"\n')
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "model" / "test_golden.py").write_text(GOLDEN)
    (root / "model" / "check_agreement.py").write_text(AGREE)
    shutil.copy(FIX / "spec.json", root / "spec.json")
    for name in (replay.ENV, replay.ENV_VECTORS, replay.ENV_SEED):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(root)
    return root


def _regress(root: Path) -> dict:
    return regress.Run(root, through="golden", echo=None).run()


def test_parsers_carry_replay_options():
    parser = cli.build_parser()
    args = parser.parse_args(["regress", "--replay", "x", "--replay-vectors", "3"])
    assert args.replay == "x" and args.replay_vectors == 3
    assert parser.parse_args(["sweep", "--grid", "K=1", "--replay", "y"]).replay == "y"
    assert parser.parse_args(["bridge", "check", "c"]).capture == "c"


def test_agreement_step_records_with_workload(study, monkeypatch):
    out = _regress(study)  # no capture: the script reports a skip, the step passes
    assert out["ok"], out
    assert "agreement skipped: no capture" in out["steps"][1]["detail"]
    monkeypatch.setenv(replay.ENV, str(CAP))
    monkeypatch.setenv(replay.ENV_VECTORS, "3")
    out = _regress(study)
    assert out["ok"], out
    assert "agreement PASS: 3 vectors, 0 mismatching" in out["steps"][1]["detail"]
    rows = results.load(study)
    agree = [r for r in rows if "agree" in r["metrics"]]
    assert len(agree) == 1
    rec = agree[0]
    assert (rec["link"], rec["tier"], rec["ok"]) == ("function", "model", True)
    assert rec["metrics"]["vectors"] == {"value": 3, "unit": "count"}
    assert rec["metrics"]["mismatches"] == {"value": 0, "unit": "count"}
    assert rec["workload"] == "TinyLlama/TinyLlama-1.1B-Chat-v1.0:l10_subset:3vec:seed0"
    assert "3 of 4 vectors (seed 0)" in rec["note"]


def test_agreement_failure_fails_the_step(study, monkeypatch):
    monkeypatch.setenv(replay.ENV, str(CAP))
    # the point's K (from spec.json) differs from the capture's policy k: a problem
    (study / "spec.json").write_text(json.dumps({**json.loads((FIX / "spec.json").read_text()),
                                                 "params": {"K": 700}}))
    out = _regress(study)
    assert not out["ok"] and out["failed_step"] == "golden"
    rec = [r for r in results.load(study) if "agree" in r["metrics"]][0]
    assert rec["ok"] is False and "k=704 but this point has K=700" in rec["note"]


def test_cost_records_carry_no_workload(study, monkeypatch):
    monkeypatch.setenv(replay.ENV, str(CAP))
    rec = replay.recorder(study, {"K": 8})
    assert isinstance(rec, replay.ReplayRecorder)
    rec.add(link="cost", tier="est_fpga", metrics={"lut": 1}, ok=True, estimated=True)
    rec.add(link="function", tier="sim_rtl", metrics={"bit_exact": True}, ok=True)
    cost, func = rec.written
    assert "workload" not in cost and func["workload"].endswith(":l10_subset:4vec")


def test_cli_replay_option_exports_env(study, monkeypatch, capsys):
    monkeypatch.setattr("agentsparse.bridge.cli.START", FIX)
    for name in (replay.ENV, replay.ENV_VECTORS, replay.ENV_SEED):
        monkeypatch.setenv(name, "")  # restored (removed) after the test; the CLI sets them
    code = cli.main(["regress", "--through", "golden", "--no-record", "--replay", "l10_subset",
                     "--replay-vectors", "2", "--replay-seed", "5"])
    assert code == 0
    assert os.environ[replay.ENV] == str(CAP)
    assert "agreement PASS: 2 vectors" in capsys.readouterr().out
    assert cli.main(["regress", "--replay", "nowhere"]) == 2


def test_cli_bridge_check(capsys):
    spec = str(FIX / "spec.json")
    assert cli.main(["bridge", "check", str(CAP), "--spec", spec]) == 0
    assert "scale_rounding=reciprocal" in capsys.readouterr().out
    assert cli.main(["bridge", "check", str(CAP), "--spec", spec, "--scale-rounding",
                     "div"]) == 1
    assert "first at [3, 2144]" in capsys.readouterr().err
    assert cli.main(["bridge", "info", str(CAP)]) == 0


# ── results import ──────────────────────────────────────────────────────────────────────


def test_import_fills_study_fields_and_aligns_names(study):
    rec = from_document(study, FIX / "eval_topk704_fxp.json")
    assert (rec["study"], rec["unit"], rec["link"], rec["tier"]) == ("s", "u", "accuracy", "eval")
    assert rec["params"] == {"K": 704, "N_IN": 5632}  # policy k takes the study's spelling
    assert rec["metrics"]["ppl"] == {"value": 26.308841833045275, "unit": "ppl"}
    assert rec["estimated"] is False and rec["variant"] == "topk_activation-k704-fxp-spec"
    # the imported file by its path, without the host's home directory (results.md,
    # "Host paths"): ~/... under the home directory, else the absolute path
    src, home = str((FIX / "eval_topk704_fxp.json").resolve()), str(Path.home())
    shown = "~" + src[len(home):] if src.startswith(home + "/") else src
    assert rec["note"].endswith("imported from " + shown.replace(getpass.getuser(), "<user>"))
    assert home + "/" not in rec["note"]


def test_a_record_imported_from_a_temp_document_names_no_machine(study, tmp_path,
                                                                 monkeypatch):
    """A result document written in a temporary directory (absolute artifact paths, the
    host name in ``_run_meta``) and imported into a study there: the record carries no
    path of the temporary root and no host name (results.md, "Host paths")."""
    import socket

    from agentsparse.results import records as rec_mod

    home = tmp_path / "home"  # the run's outputs under its home directory
    monkeypatch.setenv("HOME", str(home))
    hosts = rec_mod.host_names()
    out = home / "runs" / "fxp"
    out.mkdir(parents=True)
    doc = json.loads((FIX / "eval_topk704_fxp.json").read_text())
    doc["record"]["artifacts"] = [str(home / "inj" / "spec.json"),
                                  str(out / "topk_activation-k704-fxp-spec.json")]
    doc["_run_meta"] = {"host": socket.getfqdn()}
    src = out / "topk_activation-k704-fxp-spec.json"
    src.write_text(json.dumps(doc))
    text = json.dumps(from_document(study, src))
    assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text
    for name in hosts:
        assert name not in text, name
    assert "imported from ~/runs/fxp/topk_activation-k704-fxp-spec.json" in text


def test_import_cli_refuses_and_dedupes(study, tmp_path, capsys):
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"results": {}}))
    docs = [str(FIX / "eval_topk704_fxp.json"), str(FIX / "eval_baseline.json"), str(bare)]
    assert cli.main(["results", "import", *docs]) == 1
    out = capsys.readouterr().out
    assert "refused" in out and "no 'record' block" in out and "appended 2 record(s)" in out
    assert cli.main(["results", "import", docs[0]]) == 0
    first = results.load(study)[0]["id"]
    out = capsys.readouterr().out
    assert "duplicate" in out and f"already recorded as {first}" in out
    assert f"asp results retract {first}" in out
    assert cli.main(["results", "import", "--json", docs[0]]) == 0
    assert json.loads(capsys.readouterr().out)[0]["matches"] == [first]
    rows = results.load(study)
    assert [r["role"] for r in rows] == ["candidate", "baseline"]
    assert cli.main(["results", "table", "--link", "accuracy", "--columns",
                     "variant,params.K,ppl"]) == 0
    assert "| topk_activation-k704-fxp-spec | 704 | 26.3088 |" in capsys.readouterr().out


def test_import_dry_run(study):
    done = import_documents(study, [FIX / "eval_baseline.json"], dry_run=True)
    assert done[0]["status"] == "imported" and results.load(study) == []


# ── agreement against the point's effective parameters (bridge.md) ──────────────────────


def _capture_with_spec(tmp_path: Path, k: int) -> Path:
    """The fixture capture, re-pointed at a spec file of its own with params.K = k (as a
    capture taken with ``tmi capture --spec`` at that K records it)."""
    from agentsparse.bridge.spec import load_spec

    spec = json.loads((FIX / "spec.json").read_text())
    spec["params"]["K"] = k
    spec_file = tmp_path / f"spec_k{k}.json"
    spec_file.write_text(json.dumps(spec))
    out = tmp_path / "cap"
    out.mkdir()
    shutil.copy(CAP.with_suffix(".npz"), out / "l10_subset.npz")
    manifest = json.loads(CAP.with_name("l10_subset.capture.json").read_text())
    manifest["spec"] = {**manifest["spec"], "path": str(spec_file),
                        "sha256": load_spec(spec_file).sha256}
    (out / "l10_subset.capture.json").write_text(json.dumps(manifest))
    return out / "l10_subset"


def test_agreement_accepts_a_set_override_matching_the_capture(study, tmp_path, monkeypatch):
    from agentsparse import bridge

    # spec.json says K=700; the capture was taken with K=704 (policy k=704, spec K=704)
    (study / "spec.json").write_text(json.dumps({**json.loads((FIX / "spec.json").read_text()),
                                                 "params": {"K": 700, "N_IN": 5632}}))
    cap = _capture_with_spec(tmp_path, 704)
    monkeypatch.setenv(replay.ENV, str(cap))
    monkeypatch.setenv(replay.ENV_VECTORS, "2")
    out = regress.Run(study, overrides={"K": 704}, through="golden", echo=None).run()
    assert out["ok"], out["steps"]
    rec = [r for r in results.load(study) if "agree" in r["metrics"]][-1]
    assert rec["ok"] and "problems" not in rec["note"]
    # without the override the point is K=700: the point disagrees with the capture
    out = regress.Run(study, through="golden", echo=None).run()
    assert not out["ok"]
    note = [r for r in results.load(study) if "agree" in r["metrics"]][-1]["note"]
    assert "params.K: capture spec 704 != this point 700" in note
    # asp bridge check stays the strict, whole-study comparison
    problems = bridge.check_spec(bridge.load(cap), bridge.load_spec(study / "spec.json"))
    assert any(p.startswith("params.K: capture spec 704 != study 700") for p in problems)


# ── a baseline replaying a candidate's capture (bridge.md) ──────────────────────────────


def test_baseline_replaying_a_candidates_capture_is_a_clear_skip(study, tmp_path,
                                                                 monkeypatch):
    with (study / "study.toml").open("a") as f:
        f.write('\n[baseline]\nparams = {K = "@N_IN"}\nvariant = "dense"\n')
    cap = _capture_with_spec(tmp_path, 704)  # policy topk_activation k=704
    monkeypatch.setenv(replay.ENV, str(cap))
    monkeypatch.setenv(replay.ENV_VECTORS, "2")
    # the baseline (K = N_IN = 5632) standing for the candidate K=704 the capture was taken at
    out = regress.Run(study, overrides={"K": 704}, role="baseline", through="golden",
                      echo=None).run()
    assert out["ok"], out["steps"]
    detail = out["steps"][1]["detail"]
    assert "agreement skipped: baseline run standing for the candidate point K=704" in detail
    assert "checked against its golden model on the capture's inputs" in detail
    assert out["recorded_as"][0]["K"] == 704 and out["overrides"]["K"] == 5632
    assert not [r for r in results.load(study) if "agree" in r["metrics"]]  # no ok: false
    golden = [r for r in results.load(study) if r["tier"] == "model"]
    assert golden and all(r["ok"] and r["role"] == "baseline" and r["params"]["K"] == 704
                          for r in golden)
    # standing for another point: the capture is not a valid input for this baseline
    out = regress.Run(study, overrides={"K": 1408}, role="baseline", through="golden",
                      echo=None).run()
    assert out["ok"], out["steps"]
    detail = out["steps"][1]["detail"]
    assert "NOT a valid input for this baseline" in detail and "K=1408" in detail
    assert not [r for r in results.load(study) if "agree" in r["metrics"]]


def test_candidate_runs_are_unchanged_by_the_baseline_rule(study, tmp_path, monkeypatch):
    cap = _capture_with_spec(tmp_path, 704)
    monkeypatch.setenv(replay.ENV, str(cap))
    monkeypatch.setenv(replay.ENV_VECTORS, "2")
    monkeypatch.delenv(agreement.ENV_STANDS_FOR, raising=False)
    out = regress.Run(study, overrides={"K": 1408}, through="golden", echo=None).run()
    assert not out["ok"]  # a candidate at another point than the capture still fails
    rec = [r for r in results.load(study) if "agree" in r["metrics"]][-1]
    assert rec["ok"] is False and "k=704 but this point has K=1408" in rec["note"]


def test_stands_for_reads_a_list_or_one_point():
    assert agreement.stands_for({}) is None
    assert agreement.stands_for({agreement.ENV_STANDS_FOR: '{"K": 4}'}) == [{"K": 4}]
    assert agreement.stands_for({agreement.ENV_STANDS_FOR: '[{"K": 4}, {"K": 8}]'}) == [
        {"K": 4}, {"K": 8}]
