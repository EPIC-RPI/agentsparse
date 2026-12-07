"""``asp replay eval``: the injector options it forwards, streaming statistics as an artifact
and sizing metrics, the unit golden model in the loop (``--unit``), core parameters kept
off the cell path, and records that name the module (results.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.replay import accuracy, cli, starter
from agentsparse.harness.replay import run as rr
from agentsparse.results import records as rec_mod

STUDY_TOML = """[study]
name = "rp-unit"
visibility = "open"
flavor = "rtl"
top = "x"
package = "0"

[target]
clk_mhz = 300

[harness]
name     = "replay"
baseline = "none"
"""

CONFIG = '''PARAMS = {"W": 8, "T": 2}
from agentsparse.flow.params import finalize  # noqa: E402
finalize(globals())
'''

# A stand-in injector: writes the result document (and, with --stream-stats, the stream
# statistics) and records its argv, so the tests see exactly what asp passed.
FAKE_TMI = '''import json, os, sys
args = sys.argv[1:]
label = args[args.index("--label") + 1]
out = args[args.index("--output-dir") + 1]
specs = [args[i + 1] for i, a in enumerate(args) if a == "--spec"]
policy = json.loads(specs[0])
ppl = 10.0
sat = 0
if policy["policy"] == "unit_model":
    acc_w = policy["config"]["params"].get("ACC_W", 32)
    ppl += (32 - acc_w) / 10
    sat = 7 if acc_w < 20 else 0
os.makedirs(out, exist_ok=True)
stream = None
if "--stream-stats" in args:
    stream = os.path.join(out, label + ".stream.json")
    tgt = {"acc": {"bits": 20, "abs_sum_bits": 23}}
    if policy["policy"] == "unit_model":
        tgt["unit"] = {"saturated": sat, "acc_bound_bits": 22}
    json.dump({"format": 1, "kind": "stream-stats", "targets": {"a": tgt, "b": tgt}},
              open(stream, "w"))
doc = {"results": {"wikitext": {"word_perplexity,none": ppl}},
       "_run_meta": {"model": "m", "limit": 2, "max_length": 64, "torch_model_injector": "x",
                     "softmax_dtype": "float32"},
       "injector": {"shared_spec": {"stream_stats": stream}},
       "argv": args}
json.dump(doc, open(os.path.join(out, label + ".json"), "w"))
'''


def _fake_rtl_check(c, build_dir, **kw):
    """A passing twin-against-RTL verdict without a simulator: these tests are about what
    the eval forwards and records; the check itself is tested in test_replay_exact_label.py
    (the accuracy link requires one)."""
    from agentsparse.harness.cells import rtlcheck

    return {"ok": True, "digest": rtlcheck.check_digest(c), "tools": {},
            "summary": {"vectors": 65536, "mismatches": 0}}


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / "st"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    (root / "walkthrough.md").write_text("# Walkthrough\n")
    starter.init(root, "mul_lsb")
    (root / "model" / "config.py").write_text(CONFIG)
    fake = tmp_path / "fake_tmi.py"
    fake.write_text(FAKE_TMI)
    monkeypatch.setenv("ASP_TMI", f"{sys.executable} {fake}")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(cells, "rtl_check", _fake_rtl_check)
    monkeypatch.chdir(root)
    return root


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


def _rows(root: Path) -> list[dict]:
    return [r for r in results.load(root) if r["link"] == "accuracy"]


# ── item 1: options, all layers, streaming statistics ──────────────────────────────────


def test_eval_forwards_injector_options_and_records_stream_stats(study, tmp_path):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    args = _parse(["replay", "eval", "--cell", str(side), "-m", "m", "--include", "*lin",
                   "--cell-mode", "table", "--check-rows", "3", "--stream-stats",
                   "--out", str(tmp_path / "ev")])
    assert args.func(args) == 0
    rows = _rows(study)
    assert {r["role"] for r in rows} == {"candidate", "baseline"}
    for r in rows:
        assert r["params"]["LAYERS"] == "all"  # the default: every included target
        assert r["metrics"]["acc_bits"] == {"value": 20, "unit": "bits"}
        assert r["metrics"]["acc_abs_sum_bits"]["value"] == 23
        assert any(a.endswith(".stream.json") for a in r["artifacts"])
        assert "--cell-mode table --check-rows 3 --stream-stats" in r["note"]
        doc = json.loads(rec_mod.local_path(r["artifacts"][1], study).read_text())
        argv = doc["argv"]
        assert argv[argv.index("--cell-mode") + 1] == "table"
        assert argv[argv.index("--check-rows") + 1] == "3" and "--stream-stats" in argv
        assert "--cell-target" not in argv
    # unit is the module (results.md), the variant the cell, in a study too
    assert {(r["unit"], r["variant"]) for r in rows} == {("mul_lsb", "mul_lsb"),
                                                         ("mul_exact", "mul_exact")}
    assert results.vs_baseline(rows, "ppl", tier="eval")[0]["baseline_id"]


def test_options_change_the_document_key(study, tmp_path):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    a = accuracy.evaluate(rr.Recorder(study), [side], [{}], model="m", include=["*lin"],
                          out_dir=tmp_path / "ev", echo=None, dry_run=True)
    b = accuracy.evaluate(rr.Recorder(study), [side], [{}], model="m", include=["*lin"],
                          out_dir=tmp_path / "ev", echo=None, dry_run=True,
                          extra=["--stream-stats"])
    assert a["runs"][0]["label"] != b["runs"][0]["label"]


def test_sizing_metrics_from_unit_stats_and_summary():
    stream = {"targets": {"a": {"acc": {"bits": 19}, "unit": {"saturated": 3,
                                                              "acc_hwm_bits": 21}},
                          "b": {"acc": {"bits": 20}, "unit": {"saturated": 4}}}}
    m = accuracy.sizing_metrics(stream)
    assert m == {"acc_bits": (20, "bits"), "acc_hwm_bits": (21, "bits"),
                 "saturated": (7, "count")}
    doc = {"injector": {"summary": {"total_saturated": 31.0}}}
    assert accuracy.sizing_metrics(None, doc) == {"saturated": (31, "count")}


# ── item 1/6: the unit golden model in the loop ─────────────────────────────────────────


def test_unit_runs_the_replay_core_golden_model_with_acc_w_from_the_grid(study, tmp_path):
    args = _parse(["replay", "eval", "--unit", accuracy.REPLAY_UNIT, "--grid", "ACC_W=32,18",
                   "-m", "m", "--include", "*lin", "--stream-stats", "--check-rows", "4",
                   "--out", str(tmp_path / "ev")])
    assert args.func(args) == 0
    rows = _rows(study)
    cand = {r["params"]["ACC_W"]: r for r in rows if r["role"] == "candidate"}
    base = {r["params"]["ACC_W"]: r for r in rows if r["role"] == "baseline"}
    assert set(cand) == set(base) == {32, 18}
    for acc_w, r in cand.items():
        # the cell: --cell, else the study's [harness] cell (the starter set mul_lsb)
        assert r["unit"] == "replay_core" and r["variant"] == "mul_lsb"
        assert r["params"] == {"SCOPE": "unit", "LAYERS": "all", "LANES": 16, "ACC_W": acc_w,
                               "T": 2}
        doc = json.loads(rec_mod.local_path(r["artifacts"][1], study).read_text())
        policy = json.loads(doc["argv"][doc["argv"].index("--spec") + 1])
        assert policy["policy"] == "unit_model"
        assert policy["config"]["model"] == accuracy.REPLAY_UNIT
        assert {k: v for k, v in policy["config"]["params"].items() if k != "CELL"} == {
            "LANES": 16, "ACC_W": acc_w, "T": 2}
        assert policy["config"]["check_rows"] == 4
        assert policy["config"]["path"] == str(study)
        shared = json.loads(rec_mod.local_path(r["artifacts"][0], study).read_text())
        assert shared["arithmetic"] == {"cell": "exact"}  # the unit owns its products
    assert cand[18]["metrics"]["saturated"]["value"] == 14
    assert cand[32]["metrics"]["saturated"]["value"] == 0
    assert base[18]["params"] == cand[18]["params"]  # pairs at the unit's point
    pairs = {p["params"]["ACC_W"]: p for p in results.vs_baseline(rows, "ppl", tier="eval")}
    assert pairs[18]["ratio"] == pytest.approx(11.4 / 10)
    # the baseline ran once (one document) and stands for both unit points
    assert len({r["artifacts"][1] for r in base.values()}) == 1


def test_unit_with_a_cell_passes_it_as_CELL_with_its_parameters(study, tmp_path):  # noqa: N802
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    out = accuracy.evaluate_unit(
        rr.Recorder(study), accuracy.REPLAY_UNIT, [{"T": 3, "ACC_W": 20}], cells_=[side],
        model="m", include=["*lin"], out_dir=tmp_path / "ev", study_root=study, echo=None)
    assert out["ok"], out["runs"]
    run = next(r for r in out["runs"] if r["kind"] == "unit")
    params = run["policy"]["config"]["params"]
    assert params["CELL"] == str(side.resolve()) and params["T"] == 3
    assert params["ACC_W"] == 20
    cand = next(r for r in out["records"] if r["role"] == "candidate")
    assert cand["variant"] == "mul_lsb" and "CELL" not in cand["params"]
    assert cand["params"]["T"] == 3
    assert str(study / "hw" / "rtl") in run["pythonpath"]  # the twin's directory


def test_a_study_golden_model_gets_only_its_named_parameters(study, tmp_path):
    (study / "model" / "my_unit.py").write_text(
        "def matvec(x, w, T=1, ACC_W=32):\n    return x @ w.T\n")
    out = accuracy.evaluate_unit(
        rr.Recorder(study), "my_unit:matvec", [{"T": 2, "W": 8}], model="m",
        include=["*lin"], out_dir=tmp_path / "ev", study_root=study, echo=None)
    assert out["ok"], out["runs"]
    run = next(r for r in out["runs"] if r["kind"] == "unit")
    assert run["policy"]["config"]["params"] == {"T": 2}
    cand = next(r for r in out["records"] if r["role"] == "candidate")
    assert cand["unit"] == "mul_lsb"  # a study's own unit: the study's top (the starter set it)
    assert cand["variant"] == "matvec"


def test_core_parameters_are_refused_on_the_cell_path(study, tmp_path, capsys):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    args = _parse(["replay", "eval", "--cell", str(side), "--set", "ACC_W=18", "-m", "m",
                   "--include", "*lin", "--out", str(tmp_path / "ev")])
    assert args.func(args) == 2
    assert "--unit agentsparse.harness.replay.model.replay:matvec" in capsys.readouterr().out
    args = _parse(["replay", "eval", "--unit", accuracy.REPLAY_UNIT, "--layers", "3", "-m",
                   "m", "--include", "*lin", "--out", str(tmp_path / "ev")])
    assert args.func(args) == 2
    assert not _rows(study)


def test_core_parameters_split_from_the_study_point(study):
    args = _parse(["replay", "run", "--set", "ACC_W=20", "--grid", "T=1,2"])
    pts = cli.points(args, cli._study())
    assert [p["ACC_W"] for p in pts] == [20, 20] and [p["T"] for p in pts] == [1, 2]
    groups = cli.core_groups(pts)
    assert len(groups) == 1 and groups[0][0] == {"ACC_W": 20}
    assert all("ACC_W" not in p for p in groups[0][1])


def test_cli_core_settable_is_the_config_tuple():
    from agentsparse.harness.replay.model import config

    assert cli.CORE_SETTABLE == config.CORE_SETTABLE


# ── item 7: records name the module ─────────────────────────────────────────────────────


def test_replay_records_in_a_study_name_the_module(study, tmp_path):
    from agentsparse.harness.replay import capture as cap

    capture = cap.write_synthetic(tmp_path / "cap", "lin", samples=2, n_in=64, n_out=8, seed=2)
    rr.run(study / "hw" / "rtl" / "mul_lsb.toml", capture, build_dir=tmp_path / "b",
           study_dir=study, through="model", points=[{"T": 2}])
    rows = [r for r in results.load(study) if r["link"] == "function"]
    by_scope = {(r["params"]["SCOPE"], r["role"]): r["unit"] for r in rows}
    assert by_scope[("cell", "candidate")] == "mul_lsb"
    assert by_scope[("cell", "baseline")] == "mul_exact"
    assert by_scope[("core", "candidate")] == "replay_core"
    assert not hasattr(results, "module_of")


def test_accuracy_records_name_the_injectors_linear_law():
    """A result document records the law it ran (injector.shared_spec.law, 2026-11-24);
    a document without it ran div, whose variants stay those written before."""
    from agentsparse.harness.replay import accuracy as acc

    assert acc.law_suffix({"injector": {"shared_spec": {"law": "vllm"}}}) == ".vllm"
    assert acc.law_suffix({"injector": {"shared_spec": {"law": "div"}}}) == ""
    assert acc.law_suffix({"injector": {"shared_spec": {}}}) == ""
    assert acc.law_of({}) == "div"


def test_stream_stats_named_relative_to_the_document(tmp_path, monkeypatch):
    """The injector names its stream statistics relative to the result document since
    2026-12-02 (absolute before): resolved against the document's directory, never the
    working directory. Before: a relative name was looked up from the working directory."""
    out = tmp_path / "ev"
    (out / "side").mkdir(parents=True)
    stats = out / "side" / "s.stream.json"
    stats.write_text("{}")
    monkeypatch.chdir(tmp_path)
    rel = {"injector": {"shared_spec": {"stream_stats": "side/s.stream.json"}}}
    assert accuracy.stream_stats_path(rel, out / "r.json") == stats.resolve()
    old = {"injector": {"shared_spec": {"stream_stats": str(stats)}}}
    assert accuracy.stream_stats_path(old, out / "r.json") == stats.resolve()
