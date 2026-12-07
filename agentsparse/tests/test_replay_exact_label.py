"""A cell's ``class = "exact"`` label never sends it down the exact path on its own: an
approximate cell relabelled exact fails the drift check, is not
evaluated as exact, and every accuracy record says which arithmetic produced its numbers
and cites the twin-against-RTL check they rest on."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import accuracy
from agentsparse.harness.replay import run as rr
from agentsparse.harness.replay.model import replay as golden

LIB = cells.RTL_DIR


def _relabel(tmp_path: Path, name: str, cls: str = "exact") -> Path:
    """A copy of library cell ``name`` whose sidecar says ``class = <cls>``."""
    d = tmp_path / "cells"
    d.mkdir(exist_ok=True)
    shutil.copy(LIB / f"{name}.sv", d / f"{name}.sv")
    text = (LIB / f"{name}.toml").read_text()
    lines = [f'class = "{cls}"' if ln.startswith("class") else ln for ln in text.splitlines()]
    (d / f"{name}.toml").write_text("\n".join(lines) + "\n")
    return d / f"{name}.toml"


def test_an_approximate_cell_labelled_exact_fails_the_drift_check(tmp_path):
    side = _relabel(tmp_path, "mul_trunc6")
    c = cells.load(side)
    assert c.cls == "exact"
    problems = cells.check(c)
    assert any("class 'exact' but the twin differs from the exact mul" in p
               for p in problems), problems
    # the expected count from the exact product itself: mul_trunc6 errs where any of the
    # six low product bits is set
    a, b = cells.all_pairs(c)
    want = int(((a * b) & 0x3F != 0).sum())
    assert cells.exactness(c)["mismatches"] == want and want > 0
    assert not cells.proven_exact(c)


def test_a_relabelled_cell_takes_its_twin_not_the_exact_path(tmp_path):
    side = _relabel(tmp_path, "mul_trunc6")
    assert not accuracy.is_exact(side)
    assert accuracy.spec_for(side)["arithmetic"]["cell"] != "exact"
    assert not golden.float_shortcut(cells.load(side))


def test_truly_exact_cells_are_proven_and_keep_the_shortcut():
    for name in ("mul_exact", "mul_exact_p2"):
        assert cells.proven_exact(name) and accuracy.is_exact(name), name
        assert cells.exactness(name)["exhaustive"]
        assert cells.check(name) == []
    assert golden.float_shortcut(cells.load("mul_exact"))
    # an exact cell labelled approximate is simply evaluated on its twin
    assert not cells.proven_exact("mul_trunc6")


def test_eval_refuses_a_relabelled_cell_and_runs_nothing_for_it(tmp_path):
    side = _relabel(tmp_path, "mul_trunc6")
    out = accuracy.evaluate(rr.Recorder(), [side], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", dry_run=True, echo=None)
    assert not out["ok"]
    bad = [r for r in out["runs"] if r["cell"] == "mul_trunc6"]
    assert len(bad) == 1 and "drift check failed" in bad[0]["error"] and "cmd" not in bad[0]
    # the exact baseline still runs, and says which arithmetic produced it
    base = [r for r in out["runs"] if r.get("baseline")]
    assert base and base[0]["products"].startswith("injector exact path")


# ── the record says what produced the numbers and cites the twin check ─────────────────

FAKE_TMI = '''import json, os, sys
args = sys.argv[1:]
label = args[args.index("--label") + 1]
out = args[args.index("--output-dir") + 1]
os.makedirs(out, exist_ok=True)
doc = {"results": {"wikitext": {"word_perplexity,none": 10.0}},
       "_run_meta": {"model": "m", "limit": 2, "max_length": 64, "torch_model_injector": "x",
                     "softmax_dtype": "float32"}}
json.dump(doc, open(os.path.join(out, label + ".json"), "w"))
'''


@pytest.fixture
def fake_tmi(tmp_path, monkeypatch):
    fake = tmp_path / "fake_tmi.py"
    fake.write_text(FAKE_TMI)
    monkeypatch.setenv("ASP_TMI", f"{sys.executable} {fake}")
    monkeypatch.delenv("PYTHONPATH", raising=False)


def _seed_check(rec: rr.Recorder, cell: str, ok: bool, digest: str | None = None) -> dict:
    """A twin-against-RTL record of ``cell`` on its current sources (or on ``digest``)."""
    c = cells.load(cell)
    verdict = {"ok": ok, "digest": digest or rtlcheck.check_digest(c),
               "summary": {"vectors": 65536, "mismatches": 0 if ok else 3}}
    return accuracy.record_twin_check(rec, c, verdict)


def test_accuracy_records_name_their_arithmetic_and_cite_the_twin_check(tmp_path, fake_tmi):
    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    check = _seed_check(rec, "mul_trunc6", True)
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", echo=None)
    assert out["ok"], out["runs"]
    rows = [r for r in results.load(tmp_path / "records.jsonl") if r["link"] == "accuracy"]
    cand = next(r for r in rows if r["role"] == "candidate")
    base = next(r for r in rows if r["role"] == "baseline")
    assert cand["tools"]["products"] == \
        "twin agentsparse.harness.cells.model.mul_trunc6:numerical"
    assert f"record:{check['id']}" in cand["artifacts"]
    assert check["id"] in cand["note"] and "products by the twin" in cand["note"]
    assert base["tools"]["products"].startswith("injector exact path (cell proven exact")
    assert not any(a.startswith("record:") for a in base["artifacts"])


def test_a_failing_twin_check_stops_the_candidate(tmp_path, fake_tmi):
    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    _seed_check(rec, "mul_trunc6", True)
    bad = _seed_check(rec, "mul_trunc6", False)  # newer, failing: it is the one that counts
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", echo=None)
    cand = next(r for r in out["runs"] if not r["baseline"])
    assert not out["ok"] and "cmd" not in cand
    assert f"failed (record {bad['id']})" in cand["error"]
    assert not [r for r in out["records"] if r["role"] == "candidate"]


def test_a_check_of_other_sources_does_not_count(tmp_path, fake_tmi, monkeypatch):
    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    _seed_check(rec, "mul_trunc6", True, digest="0" * 12)  # a check of an older RTL
    monkeypatch.setattr(cells, "rtl_check",
                        lambda c, d, **k: {"ok": None, "skipped": "no simulator (test)"})
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", echo=None)
    cand = next(r for r in out["runs"] if not r["baseline"])
    assert not out["ok"] and "cannot check the twin against its RTL here" in cand["error"]


AVAILABLE, WHY = rtlcheck.sim_available()


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_without_a_check_on_record_the_check_runs_and_is_cited(tmp_path, fake_tmi):
    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", echo=None)
    assert out["ok"], out["runs"]
    rows = results.load(tmp_path / "records.jsonl")
    (chk,) = [r for r in rows if r["tier"] == "sim_rtl"]
    assert chk["metrics"]["bit_exact"]["value"] is True
    assert chk["tools"]["cell_digest"] == rtlcheck.check_digest(cells.load("mul_trunc6"))
    cand = next(r for r in rows if r["link"] == "accuracy" and r["role"] == "candidate")
    assert f"record:{chk['id']}" in cand["artifacts"]
    spec = results.records.local_path(cand["artifacts"][0], tmp_path)
    assert json.loads(spec.read_text())["arithmetic"]["cell"] != "exact"


# ── a cell too wide to check on every pair ──────────────────────────────────────────────

W12_SV = """module mul_w12 #(
    parameter int W = 12,
    localparam int OUT_W = 2 * W
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [OUT_W-1:0] y
);
  assign y = a * b;
endmodule
"""
W12_TOML = """name = "mul_w12"
op = "mul"
class = "exact"
signed = false
widths = { a = 12, b = 12, y = 24 }
latency = 0
twin = "w12twin:numerical"
description = "probe"
source = "probe"
references = []
"""
W12_TWIN = '''import numpy as np
NAME = "mul_w12"
def numerical(a, b):
    a = np.asarray(a, dtype=np.int64); b = np.asarray(b, dtype=np.int64)
    y = a * b
    bad = (WRONG & ((a >> 11) & 1).astype(bool) & ((b >> 11) & 1).astype(bool)
           & ((a & 0x3FF) == 0x2A5) & ((b & 0x3FF) == 0x15A))
    return np.where(bad, y ^ 1, y)
'''


def _w12(tmp_path, wrong: bool) -> Path:
    d = tmp_path / ("w12_wrong" if wrong else "w12_exact")
    d.mkdir()
    (d / "mul_w12.sv").write_text(W12_SV)
    (d / "mul_w12.toml").write_text(W12_TOML)
    (d / "w12twin.py").write_text(f"WRONG = {wrong}\n" + W12_TWIN)
    return d / "mul_w12.toml"


@pytest.mark.parametrize("wrong", [True, False])
def test_a_wide_cell_labelled_exact_runs_on_its_own_twin(tmp_path, wrong):
    """The reviewer's 12x12 probe: wrong on 4 of 16.8 M pairs, which the sampled check
    passes in most seeds. Whether or not the twin is in fact exact, the cell never takes
    the exact path, and its record says it ran on its twin because it is too wide."""
    import sys

    sys.modules.pop("w12twin", None)
    side = _w12(tmp_path, wrong)
    c = cells.load(side)
    a, b = np.meshgrid(np.arange(4096), np.arange(4096), indexing="ij")
    errs = int((c.numerical(a.ravel(), b.ravel()) != a.ravel() * b.ravel()).sum())
    assert errs == (4 if wrong else 0)  # by construction, counted on every pair here
    ex = cells.exactness(c)
    assert not ex["exhaustive"]
    assert not cells.proven_exact(c) and not accuracy.is_exact(c)
    assert accuracy.spec_for(c)["arithmetic"]["cell"] == "w12twin:numerical"
    assert "too wide to prove on every pair" in accuracy.products_path(c)
    assert not golden.float_shortcut(c)
    sys.modules.pop("w12twin", None)


# ── which checks count, and who needs one ────────────────────────────────────────────────

def test_a_retracted_twin_check_does_not_count(tmp_path, fake_tmi, monkeypatch):
    from agentsparse.results import retracts

    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    chk = _seed_check(rec, "mul_trunc6", True)
    results.append(tmp_path / "records.jsonl", retracts.retraction(chk, "test: wrong bench"))
    monkeypatch.setattr(cells, "rtl_check",
                        lambda c, d, **k: {"ok": None, "skipped": "no simulator (test)"})
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", echo=None)
    cand = next(r for r in out["runs"] if not r["baseline"])
    assert "cannot check the twin against its RTL here" in cand["error"]


def test_a_study_cell_named_like_the_exact_baseline_is_checked(tmp_path):
    side = _relabel(tmp_path, "mul_exact", cls="exact")  # a study's own mul_exact
    assert not accuracy.library_baseline(cells.load(side))
    assert accuracy.library_baseline(cells.load("mul_exact"))
    out = accuracy.evaluate(rr.Recorder(), ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", dry_run=True, echo=None,
                            baseline_cell=side)
    base = next(r for r in out["runs"] if r["baseline"])
    assert base["cell"] == "mul_exact" and "would run first" in base["twin_check"]
    lib = accuracy.evaluate(rr.Recorder(), ["mul_trunc6"], [{}], model="m",
                            include=["*lin"], out_dir=tmp_path / "ev2", dry_run=True,
                            echo=None)
    assert "twin_check" not in next(r for r in lib["runs"] if r["baseline"])
