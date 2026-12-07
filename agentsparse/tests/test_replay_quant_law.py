"""``asp replay eval`` with a spec whose ``quant`` states the linear law (``"law"``, a key
the bridge contract allows beside the ``input`` and ``weight`` entries): the block is read
by its operand entries only, and the law reaches the written specification and the
records unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.bridge.spec import quant_operands
from agentsparse.harness.replay import accuracy
from agentsparse.harness.replay import run as rr

ROW8 = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
ROW16 = {"dtype": "int16", "scheme": "symmetric", "scale": "per_row_absmax"}
LAW_DIV = {"input": ROW8, "weight": ROW8, "law": "div"}

# A stand-in for the injector: writes a result document naming the law of the spec it
# was given (as the injector's ``injector.shared_spec.law`` does).
FAKE_TMI = '''import json, os, sys
args = sys.argv[1:]
label = args[args.index("--label") + 1]
out = args[args.index("--output-dir") + 1]
spec = json.load(open(args[len(args) - 1 - args[::-1].index("--spec") + 1]))  # the shared one
os.makedirs(out, exist_ok=True)
doc = {"results": {"wikitext": {"word_perplexity,none": 10.0}},
       "injector": {"shared_spec": {"law": spec["quant"].get("law", "vllm")}},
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


def test_operands_of_a_quant_block_leave_the_law_out():
    assert quant_operands(LAW_DIV) == {"input": ROW8, "weight": ROW8}
    assert quant_operands({"input": ROW16, "weight": ROW8}) == \
        {"input": ROW16, "weight": ROW8}
    assert quant_operands(None) == {}
    assert quant_operands({"law": "vllm"}) == {}


def test_eval_dry_run_takes_a_quant_block_with_the_law(tmp_path):
    out = accuracy.evaluate(rr.Recorder(), ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", quant=LAW_DIV, dry_run=True, echo=None)
    runs = [r for r in out["runs"] if "spec_content" in r]
    assert len(runs) == 2, out["runs"]  # the candidate and the exact baseline
    assert all(r["spec_content"]["quant"] == LAW_DIV for r in runs)


def test_eval_widest_operand_ignores_the_law(tmp_path, monkeypatch):
    """The operand width that chooses the netlist path is read from the operand entries
    (a 16-bit input with the law stated still asks for the netlist)."""
    from agentsparse.harness.cells import emu

    seen: list[int] = []

    def spy(mode, bits=8):
        seen.append(bits)
        return False

    monkeypatch.setattr(emu, "needs_netlist", spy)
    accuracy.evaluate(rr.Recorder(), ["mul_trunc6"], [{}], model="m", include=["*lin"],
                      out_dir=tmp_path / "ev", quant={**LAW_DIV, "input": ROW16},
                      dry_run=True, echo=None)
    assert seen and set(seen) == {16}


def test_eval_writes_the_law_into_specs_and_records(tmp_path, fake_tmi, monkeypatch):
    monkeypatch.setattr(accuracy, "twin_check",
                        lambda c, rec, d, **k: {"ok": True, "state": "checked (test)"})
    rec = rr.Recorder(records_file=tmp_path / "records.jsonl")
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", quant=LAW_DIV, echo=None)
    assert out["ok"], out["runs"]
    for run in out["runs"]:
        assert json.loads(Path(run["spec"]).read_text())["quant"] == LAW_DIV
    rows = [r for r in results.load(tmp_path / "records.jsonl") if r["link"] == "accuracy"]
    assert len(rows) == 2
    for r in rows:
        assert "linear law div" in r["note"], r["note"]
        assert not str(r["variant"]).endswith(".vllm"), r["variant"]
