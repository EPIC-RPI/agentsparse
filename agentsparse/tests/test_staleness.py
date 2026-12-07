"""Staleness follows what a record consumed (results contract, "Staleness"): its point's
parameters, the study.toml keys its tier reads, the files of its design. Both directions
are tested: an unrelated change leaves records fresh, a related one stales them."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.dossier import staleness

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

DOCS = Path(__file__).resolve().parent.parent / "docs" / "contracts"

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

CONFIG = """PARAMS = {"N": 8, "W": 4, "AW": 3}


def derive(p):
    return {"AW": (p["N"] - 1).bit_length()}


from agentsparse.flow.params import finalize

finalize(globals())
"""

TOP = """module top #(parameter int N = 8) (input logic clk, output logic y);
  sub u_sub (.clk(clk), .y(y));
endmodule
"""
SUB = "module sub (input logic clk, output logic y);\n  assign y = 1'b0;\nendmodule\n"
OTHER = "module other (input logic a, output logic y);\n  assign y = a;\nendmodule\n"
TB = """import cocotb
import numpy as np
from config import PARAMS
from helpers import drive


@cocotb.test()
async def test_top(dut):
    await drive(dut, PARAMS["N"])
"""
HELPERS = "async def drive(dut, n):\n    return n\n"
GOLDEN = "def top(x):\n    return x\n"
GOLDEN_TEST = "from top import top\n\n\ndef test_top():\n    assert top(1) == 1\n"
SPEC = '{"format": 1, "quant": {"input": {"dtype": "int8"}}}\n'
P = {"N": 8, "W": 4, "AW": 3}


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


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "s"
    for rel, text in {"study.toml": STUDY, "model/config.py": CONFIG, "spec.json": SPEC,
                      "hw/rtl/top.sv": TOP, "hw/rtl/sub.sv": SUB, "hw/rtl/other.sv": OTHER,
                      "tb/top/test_top.py": TB, "tb/helpers.py": HELPERS,
                      "tb/other/test_other.py": "import cocotb\n",
                      "model/top.py": GOLDEN, "model/test_top.py": GOLDEN_TEST,
                      "eval/spec_eval.json": SPEC}.items():
        write(root, rel, text)
    git(root, "init", "-q")
    commit(root, "a")
    recs = {}

    def add(name, **kw):
        kw.setdefault("params", P)
        kw.setdefault("tools", {"t": "1"})
        kw.setdefault("metrics", {"lut": 1})
        rec = results.record(root, **kw)
        results.append(root, rec)
        recs[name] = rec

    add("synth", link="cost", tier="synth_fpga")
    add("asic", link="cost", tier="synth_asic", metrics={"area_um2": 1.0})
    add("sim", link="function", tier="sim_rtl", metrics={"bit_exact": True})
    add("golden", link="function", tier="model", metrics={"passed": (1, "count")})
    add("base", link="cost", tier="synth_fpga", role="baseline", variant="dense")
    add("eval", link="accuracy", tier="eval", params={}, metrics={"ppl": (10.0, "ppl")},
        artifacts=[str(root / "eval" / "spec_eval.json")])
    add("proj", link="projection", tier="projection", estimated=True,
        metrics={"speedup": (2.0, "x")}, artifacts=[f"record:{recs['synth']['id']}"])
    commit(root, "records")
    return root, recs


def stale(root):
    rows = results.load(root)
    check = staleness.Checker(root, rows)
    names = {r["id"]: r for r in rows}
    out = {rid for rid, r in names.items() if check.check(r).stale}
    check.close()
    return out


def names_of(recs, ids):
    return {n for n, r in recs.items() if r["id"] in ids}


# --- unrelated changes: nothing goes stale ----------------------------------------------


def test_adding_baseline_section_stales_nothing(study):
    root, recs = study
    write(root, "study.toml", STUDY + '\n[baseline]\nparams = {N = 16}\nvariant = "dense"\n')
    commit(root)
    assert stale(root) == set()  # the baseline record ran before [baseline] existed


def test_unrelated_new_files_stale_nothing(study):
    root, recs = study
    write(root, "hw/rtl/cell_x.sv", "module cell_x (input logic a, output logic y);\n"
                                    "  assign y = a;\nendmodule\n")
    write(root, "hw/rtl/cell_x.toml", 'name = "cell_x"\ntwin = "cell_x:numerical"\n')
    write(root, "model/cell_x.py", "def numerical(a, b):\n    return a\n")
    write(root, "tb/other/test_other.py", "import cocotb\nimport os\n")  # another unit's tb
    write(root, "hw/rtl/other.sv", OTHER.replace("= a", "= ~a"))  # not instantiated by top
    write(root, "docs.md", "notes\n")
    commit(root)
    assert stale(root) == set()


def test_docs_keys_and_default_changes_stale_nothing(study):
    root, recs = study
    text = (STUDY.replace('package = "0.1"', 'package = "0.3"\nvisibility = "open"')
            .replace("waivers = []", 'waivers = [{file = "x", rule = ["S1"], reason = "r"}]')
            + '\n[docs]\nnote = "x"\n\n[harness_extra]\ncell = "x"\n')
    write(root, "study.toml", text)
    # a changed default describes another point; the records carry N = 8
    write(root, "model/config.py", CONFIG.replace('"N": 8', '"N": 16').replace('"AW": 3',
                                                                               '"AW": 4'))
    write(root, "spec.json", SPEC.replace('"format": 1', '"format": 1, "params": {"N": 16}'))
    write(root, "tb/top/test_top.py", TB.replace("import numpy as np\n", ""))  # F401 fix
    commit(root)
    assert stale(root) == set()


# --- related changes: exactly the consumers go stale ------------------------------------


def test_target_clock_stales_implementation_records(study):
    root, recs = study
    write(root, "study.toml", STUDY.replace("clk_mhz = 300", "clk_mhz = 250"))
    commit(root)
    assert names_of(recs, stale(root)) == {"synth", "asic", "base", "proj"}


def test_instantiated_module_change_stales_hardware_records(study):
    root, recs = study
    write(root, "hw/rtl/sub.sv", SUB.replace("1'b0", "1'b1"))
    commit(root)
    assert names_of(recs, stale(root)) == {"synth", "asic", "sim", "base", "proj"}
    check = staleness.Checker(root, results.load(root))
    real = check.check(recs["sim"]).real
    assert real == [("hw/rtl/sub.sv", "code changed")]


def test_new_instance_counts_at_head(study):
    root, recs = study
    write(root, "hw/rtl/extra.sv", "module extra (input logic a);\nendmodule\n")
    commit(root)
    assert stale(root) == set()  # not instantiated yet
    write(root, "hw/rtl/top.sv", TOP.replace("endmodule", "  extra u_extra (.a(clk));\n"
                                                          "endmodule"))
    commit(root)
    assert {"synth", "sim"} <= names_of(recs, stale(root))


def test_testbench_helper_change_stales_simulation_only(study):
    root, recs = study
    write(root, "tb/helpers.py", HELPERS.replace("return n", "return n + 1"))
    commit(root)
    assert names_of(recs, stale(root)) == {"sim"}


def test_golden_model_change_stales_model_and_simulation(study):
    root, recs = study
    write(root, "model/top.py", GOLDEN.replace("return x", "return -x"))
    commit(root)
    # the golden test imports model/top.py; the testbench does not
    assert names_of(recs, stale(root)) == {"golden"}


def test_derived_parameter_change_stales_the_point(study):
    root, recs = study
    write(root, "model/config.py", CONFIG.replace('(p["N"] - 1).bit_length()',
                                                  'p["N"].bit_length()'))
    commit(root)
    got = names_of(recs, stale(root))
    assert got == {"synth", "asic", "sim", "golden", "base", "proj"}  # eval has no params
    check = staleness.Checker(root, results.load(root))
    assert check.check(recs["synth"]).real == [
        ("model/config.py", "at this point AW is now 4, was 3")]


def test_baseline_params_change_stales_baseline_records_run_through_it(study):
    root, recs = study
    write(root, "study.toml", STUDY + '\n[baseline]\nparams = {N = 16}\n')
    commit(root)
    rec = results.record(root, link="cost", tier="synth_fpga", role="baseline",
                         params=P, metrics={"lut": 2}, tools={"t": "1"})
    results.append(root, rec)
    commit(root)
    write(root, "study.toml", STUDY + '\n[baseline]\nparams = {N = 32}\n')
    commit(root)
    ids = stale(root)
    assert rec["id"] in ids and names_of(recs, ids) == set()


def test_spec_numerics_stale_data_records_not_synthesis(study):
    root, recs = study
    write(root, "spec.json", SPEC.replace("int8", "int4"))
    commit(root)
    assert names_of(recs, stale(root)) == {"sim", "golden"}


def test_cited_file_change_stales_evaluation(study):
    root, recs = study
    write(root, "eval/spec_eval.json", SPEC.replace("int8", "int4"))
    commit(root)
    assert names_of(recs, stale(root)) == {"eval"}


def test_projection_of_retracted_record_is_stale(study):
    root, recs = study
    results.retract(root, [recs["synth"]["id"]], "wrong clock")
    commit(root)
    rows = results.load(root)
    check = staleness.Checker(root, rows, set(results.retractions(rows)))
    assert check.check(recs["proj"]).real == [(f"record {recs['synth']['id']}", "retracted")]


def test_model_file_of_the_golden_tests_stales_only_the_records_that_used_it(study):
    """A study model file the golden tests import stales the golden-test runs and the
    records made from it (a cell's twin), not every model record; a model record that
    names no producer only shares it, reported once."""
    root, recs = study
    write(root, "model/util.py", "def scale(x):\n    return x\n")
    write(root, "model/twins.py", "def c1(a, b):\n    return a * b\n")
    write(root, "model/price.py", "def price(n):\n    return n\n")
    write(root, "model/test_top.py", "import twins\nimport util\n" + GOLDEN_TEST)
    write(root, "cells/gen/c1.sv", "module c1 (input logic a, output logic y);\n"
                                   "  assign y = a;\nendmodule\n")
    write(root, "cells/gen/c1.toml", 'name = "c1"\ntwin = "../../model/twins.py:c1"\n')
    commit(root, "cells")
    built = root / "build" / "golden"
    for name, kw in {
        "tests_run": {"artifacts": [str(built / "golden.log")], "tools": {"python": "3"}},
        "cell": {"unit": "c1", "variant": "c1"},  # a harness characterised the cell
        "package": {"unit": "replay_core", "variant": "mul_exact"},  # package code only
        "script": {"tools": {"script": "model/price.py"}},
        "anon": {"unit": "nowhere"},  # names no producer
    }.items():
        kw.setdefault("tools", {"t": "1"})
        rec = results.record(root, link="function", tier="model", params=P,
                             metrics={"passed": (1, "count")}, **kw)
        results.append(root, rec)
        recs[name] = rec
    commit(root, "records")

    write(root, "model/util.py", "def scale(x):\n    return 2 * x\n")
    commit(root)
    assert names_of(recs, stale(root)) == {"tests_run"}
    check = staleness.Checker(root, results.load(root))
    assert check.check(recs["anon"]).shared == [("model/util.py", "code changed")]
    # the fixture's golden record (no log cited) shares every test-side change since
    assert ("model/util.py", "added") in check.check(recs["golden"]).shared
    assert not check.check(recs["golden"]).stale
    assert not check.check(recs["anon"]).stale
    for name in ("cell", "package", "script"):
        f = check.check(recs[name])
        assert not f.real and not f.shared, name
    check.close()

    write(root, "model/twins.py", "def c1(a, b):\n    return a * b + 1\n")
    commit(root)
    assert names_of(recs, stale(root)) == {"tests_run", "cell"}  # the twin, ../../ resolved


# --- every documented study.toml key is classified --------------------------------------


def _documented_keys() -> set[str]:
    text = (DOCS / "study.md").read_text()
    block = text.split("## `study.toml`", 1)[1].split("```toml", 1)[1].split("```", 1)[0]
    keys, section = set(), ""
    for line in block.splitlines():
        m = re.match(r"\[\[?(\w+)\]\]?", line.strip())  # [table] or [[array of tables]]
        if m:
            section = m.group(1)
            continue
        m = re.match(r"(\w+)\s*=", line.strip())
        if m:
            keys.add(f"{section}.{m.group(1)}")
    harness = (DOCS / "harness.md").read_text().split("**Study keys**", 1)[1].split("\n\n")[0]
    keys |= {f"harness.{k}" for k in re.findall(r"`(\w+)`", harness)
             if k not in ("name", "replay")}
    return keys


def test_every_documented_study_key_is_classified():
    consumed = {f"{s}.{k}" for s, k in staleness.STUDY_KEYS}
    ignored = set(staleness.NOT_CONSUMED)
    keys = _documented_keys()
    assert {"target.clk_mhz", "baseline.params", "harness.eval_model", "target.io_delay_ns",
            "negative_control.variant", "depends.commit"} <= keys
    wild = [k[:-1] for k in ignored if k.endswith("*")]
    for key in keys:
        assert key in consumed or key in ignored or any(key.startswith(w) for w in wild), \
            f"study.toml key {key} is in neither STUDY_KEYS nor NOT_CONSUMED"


def test_projection_of_superseded_record_says_by_what(study):
    """A projection citing a record superseded by a later design revision is not told it
    cites a retracted record: the checker names the revision, and
    ``asp next`` says "superseded by REV" with the command that lists the replacement."""
    from agentsparse.guide import advice
    from agentsparse.guide import state as guide_state

    root, recs = study
    sid = recs["synth"]["id"]
    write(root, "docs.md", "the datapath changed\n")
    commit(root)
    git(root, "tag", "rev2")
    results.supersede(root, [sid], by="rev2", reason="the datapath changed")
    # stored as the commit the tag names (a tag or HEAD moves)
    rev2_commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "rev2"],
                                 capture_output=True, text=True, check=True).stdout.strip()
    commit(root)
    rows = results.load(root)
    sup = {rid: str(by[0]["tools"]["superseded_by"])
           for rid, by in results.superseded(rows).items()}
    check = staleness.Checker(root, rows, set(results.withdrawn(rows)), superseded=sup)
    assert check.check(recs["proj"]).real == [(f"record {sid}", f"superseded by {rev2_commit}")]
    st = guide_state.read(root, lint=False)
    assert st.stale == []
    assert [(p["id"], rid, rev) for p, rid, rev in st.cites_superseded] == [
        (recs["proj"]["id"], sid, rev2_commit)]
    assert st.to_dict()["evidence"]["cites_superseded"] == [[recs["proj"]["id"], sid, rev2_commit]]
    (step,) = [s for s in advice._evidence(st) if "superseded" in s.title]
    assert "retracted" not in step.title + step.why and f"superseded by {rev2_commit}" in step.why
    assert step.commands[0] == ("asp results table --unit top --link cost "
                                "--tier synth_fpga")
    # a retraction proper of the same record still reads as retracted
    results.retract(root, [sid], "wrong clock")
    commit(root)
    st = guide_state.read(root, lint=False)
    assert st.cites_superseded == []
    assert [(r["id"], why) for r, why in st.stale] == [
        (recs["proj"]["id"], f"record {sid}: retracted")]
