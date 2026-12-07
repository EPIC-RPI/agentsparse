"""Staleness compares the EFFECTIVE linear law (spec.json ``quant.law``): a
fixed-point spec without a law meant ``div`` until the injector's default became ``vllm``
(2026-11-24, :data:`staleness.LAW_DEFAULT_SINCE`), so a record made before that from such a
spec ran ``div``. Writing ``"law": "div"`` into the spec stales nothing; a real change of law
stales exactly the records that ran on data; an injector-made record (one citing a result
document) is compared through the law its document names (``injector.shared_spec.law``;
absent = ``div``) and reported as "old law"."""

import json
import os
import shutil
import subprocess

import pytest

from agentsparse import results
from agentsparse.dossier import staleness

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

STUDY = """[study]
name = "s"
top = "top"
package = "0.1"

[target]
clk_mhz = 300

[harness]
name = "none"

[style]
waivers = []
"""
CONFIG = 'PARAMS = {"N": 8}\n'
TOP = "module top (input logic clk, output logic y);\n  assign y = 1'b0;\nendmodule\n"
GOLDEN = "def top(x):\n    return x\n"
OPERAND = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
BEFORE = "2026-11-20T06:50:22-0500"  # a record made while a lawless spec meant div


def spec(law=None, **quant):
    q = {"input": OPERAND, "weight": OPERAND, **quant}
    if law is not None:
        q["law"] = law
    return json.dumps({"format": 1, "quant": q, "arithmetic": {"cell": "exact"}},
                      indent=1) + "\n"


def doc(law="absent", spec_path="eval/spec_eval.json", fixed=True):
    """An injector result document (the shape ``tmi eval`` writes)."""
    shared = {"path": f"/somewhere/else/s/{spec_path}", "sha256": "0" * 64,
              "content": json.loads(spec()), "fixed_point": fixed,
              "numerics": "input int8 per_row_absmax, weight int8 per_row_absmax"}
    if law != "absent":
        shared["law"] = law
    return json.dumps({"schema_version": 1, "results": {}, "injector": {
        "spec": {"policy": "identity"}, "shared_spec": shared if fixed is not None else None}})


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


def write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commit(root, msg="c"):
    git(root, "add", "-A")
    git(root, "commit", "-qm", msg)


def make(tmp_path, monkeypatch, *, ts=BEFORE, study_spec=None, eval_spec=None,
         document=None):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "s"
    files = {"study.toml": STUDY, "model/config.py": CONFIG, "hw/rtl/top.sv": TOP,
             "model/top.py": GOLDEN, "spec.json": study_spec or spec(),
             "eval/spec_eval.json": eval_spec or spec(),
             "eval/out/doc.json": document or doc()}
    for rel, text in files.items():
        write(root, rel, text)
    git(root, "init", "-q")
    commit(root, "a")
    recs = {}

    def add(name, **kw):
        kw.setdefault("params", {"N": 8})
        kw.setdefault("tools", {"t": "1"})
        rec = results.record(root, **kw)
        if ts is not None:
            rec["ts"] = ts
        results.append(root, rec)
        recs[name] = rec

    add("synth", link="cost", tier="synth_fpga", metrics={"lut": 1})
    add("sim", link="function", tier="sim_rtl", metrics={"bit_exact": True})
    add("golden", link="function", tier="model", metrics={"passed": (1, "count")})
    add("eval", link="accuracy", tier="eval", params={}, metrics={"ppl": (10.0, "ppl")},
        artifacts=[str(root / "eval" / "spec_eval.json"),
                   str(root / "eval" / "out" / "doc.json")])
    add("evalspec", link="accuracy", tier="eval", params={}, metrics={"ppl": (10.0, "ppl")},
        artifacts=[str(root / "eval" / "spec_eval.json")])
    commit(root, "records")
    return root, recs


def findings(root):
    rows = results.load(root)
    check = staleness.Checker(root, rows)
    out = {r["id"]: check.check(r) for r in rows}
    check.close()
    return out


def stale_names(root, recs):
    f = findings(root)
    return {n for n, r in recs.items() if f[r["id"]].stale}


def law_entries(root, rec):
    return [(w, k) for w, k in findings(root)[rec["id"]].real if w == staleness.LAW_INPUT]


# --- the effective law of a spec object --------------------------------------------------


def test_effective_law_rules():
    lawless = json.loads(spec())
    assert staleness.effective_law(lawless, made_before=True) == "div"
    assert staleness.effective_law(lawless, made_before=False) == "vllm"
    assert staleness.effective_law(json.loads(spec("div")), made_before=False) == "div"
    assert staleness.effective_law(json.loads(spec("vllm")), made_before=True) == "vllm"
    # not fixed point (no weight operand): no law at all
    assert staleness.effective_law({"format": 1, "quant": {"input": OPERAND}},
                                   made_before=True) is None
    assert staleness.effective_law(None, made_before=True) is None


def test_made_before_the_default_changed():
    assert staleness.made_before_law_default({"ts": BEFORE})
    assert not staleness.made_before_law_default({"ts": "2026-11-24T13:00:00-0500"})
    assert not staleness.made_before_law_default({"ts": "not a time"})


# --- study spec.json -------------------------------------------------------------------------


def test_writing_div_into_a_lawless_spec_stales_nothing(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, document=doc(), eval_spec=spec("div"))
    write(root, "spec.json", spec("div"))
    commit(root)
    assert stale_names(root, recs) == set()


def test_lawless_spec_read_now_is_the_new_law(tmp_path, monkeypatch):
    """Nothing changed in the text, but a lawless spec now means vllm: the records that ran
    on data before the change (div) are reported as old law; synthesis is not."""
    root, recs = make(tmp_path, monkeypatch, eval_spec=spec("div"))
    write(root, "notes.txt", "unrelated\n")
    commit(root)
    assert stale_names(root, recs) == {"sim", "golden"}
    (what, kind), = law_entries(root, recs["sim"])
    assert "old law" in kind and "'div'" in kind and "'vllm'" in kind
    assert staleness.cause(findings(root)[recs["sim"]["id"]]) == staleness.CAUSE_LAW


def test_records_made_after_the_change_ran_the_new_default(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, ts=None, document=doc("vllm"))
    write(root, "spec.json", spec("vllm"))
    write(root, "eval/spec_eval.json", spec("vllm"))
    commit(root)
    assert stale_names(root, recs) == set()
    write(root, "spec.json", spec("div"))
    commit(root)
    assert stale_names(root, recs) == {"sim", "golden"}


def test_a_real_change_of_law_stales_the_data_records_only(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"), eval_spec=spec("div"))
    write(root, "spec.json", spec("vllm"))
    commit(root)
    assert stale_names(root, recs) == {"sim", "golden"}
    (what, kind), = law_entries(root, recs["golden"])
    assert kind.startswith("old law")


def test_another_quant_change_with_the_law_is_a_settings_change(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, eval_spec=spec("div"))
    write(root, "spec.json", spec("div", input={**OPERAND, "dtype": "int4"}))
    commit(root)
    assert stale_names(root, recs) == {"sim", "golden"}
    f = findings(root)[recs["sim"]["id"]]
    assert f.real == [("spec.json", "quant changed")]
    assert staleness.cause(f) == staleness.CAUSE_SETTINGS


# --- injector-made records (a cited result document) ----------------------------------------


def test_injector_record_without_a_law_is_old_law(tmp_path, monkeypatch):
    """The 37 live records of two studies (top-k, approximate multiplier): a document naming no
    law (div) against a spec file without one, which now means vllm."""
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"))
    write(root, "notes.txt", "unrelated\n")
    commit(root)
    assert stale_names(root, recs) == {"eval", "evalspec"}
    (what, kind), = law_entries(root, recs["eval"])
    assert kind == ("old law: ran under 'div' (its result document), its spec "
                    "eval/spec_eval.json now means 'vllm'")


def test_injector_record_whose_spec_states_its_law_is_current(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"))
    write(root, "eval/spec_eval.json", spec("div"))  # adding what it ran: no change
    commit(root)
    assert stale_names(root, recs) == set()


def test_injector_record_under_the_new_law_is_current(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, ts=None, study_spec=spec("vllm"),
                      document=doc("vllm"))
    write(root, "notes.txt", "unrelated\n")
    commit(root)
    assert stale_names(root, recs) == set()


def test_document_law_beats_the_era_of_the_record(tmp_path, monkeypatch):
    """A document that names vllm, recorded with an old timestamp, ran vllm."""
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"), document=doc("vllm"),
                      eval_spec=spec("vllm"))
    write(root, "notes.txt", "unrelated\n")
    commit(root)
    assert "eval" not in stale_names(root, recs)


def test_float_document_has_no_law(tmp_path, monkeypatch):
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"), eval_spec=spec("div"),
                      document=doc(fixed=None))
    write(root, "notes.txt", "unrelated\n")
    commit(root)
    assert stale_names(root, recs) == set()


def test_old_law_shows_in_the_dossier_split():
    from agentsparse.dossier import brief as brief_mod

    class B:
        stale_causes = {"a": staleness.CAUSE_LAW, "b": "source"}
        older_fresh = 0

    bb = brief_mod.BriefBuilder.__new__(brief_mod.BriefBuilder)
    bb.b = B()
    assert "1 after a change to the linear law their data was quantized by (old law)" in \
        bb._stale_split()


def test_config_importing_a_sibling_model_file_is_evaluated(tmp_path, monkeypatch):
    """A config.py whose derive() imports a sibling module of model/ (an approximate-multiplier
    study's does: ``from approx_mul import correction``) is evaluated at HEAD with the model
    files of HEAD beside it; before, a spec.json edit staled every record with a parameter as
    "model/config.py: cannot be evaluated at HEAD (ModuleNotFoundError ...)"."""
    config = '''import sys
from pathlib import Path

PARAMS = {"N": 8, "M": 9}


def derive(p):
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from helper import plus_one

    return {"M": plus_one(p["N"])}
'''
    monkeypatch.chdir(tmp_path)
    root, recs = make(tmp_path, monkeypatch, study_spec=spec("div"), eval_spec=spec("div"),
                      document=doc("div"))
    write(root, "model/config.py", config)
    write(root, "model/helper.py", "def plus_one(n):\n    return n + 1\n")
    commit(root)
    rec = results.record(root, link="function", tier="sim_rtl", params={"N": 8, "M": 9},
                         metrics={"bit_exact": True}, tools={"t": "1"})
    results.append(root, rec)
    commit(root, "rec")
    write(root, "spec.json", spec("div").replace('"exact"', '"exact" '))
    write(root, "notes.txt", "x\n")
    commit(root)
    f = findings(root)
    assert not [x for x in f[rec["id"]].real if "cannot be evaluated" in x[1]]
    assert not f[rec["id"]].stale
    write(root, "model/helper.py", "def plus_one(n):\n    return n + 2\n")
    write(root, "spec.json", spec("div").replace("{", "{ ", 1))  # re-evaluates the point
    commit(root)
    f = findings(root)
    assert ("model/config.py", "at this point M is now 10, was 9") in f[rec["id"]].real
