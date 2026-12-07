"""``asp prove`` on real pipelines (road B, item 4): budgets from study.toml [prove] and
``// prove:`` lines, the cover depth that follows ``--depth``, variable part-selects
(``asp_rom`` proves), clock and reset names, the engines, the fairness pass (FAIR no
longer masks back-pressure bugs), the cell reset in the same cycle as ``follow``, covers
checked by bmc3, and one ``formal`` record per verdict."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.flow import params
from agentsparse.flow.records import Recorder
from agentsparse.verify import prove

FIX = Path(__file__).parent / "fixtures" / "prove"
TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")


def _props(tmp_path: Path, text: str, name: str = "m_props.sv") -> prove.PropFile:
    p = tmp_path / name
    p.write_text(text)
    return prove.parse(p)


def test_budget_lines_are_not_points(tmp_path):
    pf = _props(tmp_path, "// prove: timeout=900 cover_depth=30\n// prove: W=4\n"
                "// prove: W=8 depth=12\n")
    assert pf.points == [{"W": "4"}, {"W": "8"}]
    assert pf.budget == {"timeout": 900, "cover_depth": 30}
    assert pf.budget_of(0) == {"timeout": 900, "cover_depth": 30}
    assert pf.budget_of(1) == {"timeout": 900, "cover_depth": 30, "depth": 12}
    only = _props(tmp_path, "// prove: engine=smtbmc\n", "n_props.sv")
    assert only.points == [] and only.budget == {"engine": "smtbmc"}  # the default point


@pytest.mark.parametrize("line,why", [("timeout=0", "at least 1"), ("depth=x", "whole number"),
                                      ("engine=bitwuzla", "known"), ("jobs=4", "study.toml")])
def test_bad_budget_values_are_refused(tmp_path, line, why):
    with pytest.raises(ValueError, match=why):
        _props(tmp_path, f"// prove: {line}\n")


def test_study_budget_and_precedence():
    raw = {"prove": {"timeout": 900, "depth": 40, "jobs": 3, "reset": "!rst"}}
    sb = prove.study_budget(raw)
    assert sb == {"timeout": 900, "depth": 40, "jobs": 3, "reset": "!rst"}
    with pytest.raises(prove.BudgetError, match="unknown key"):
        prove.study_budget({"prove": {"time": 3}})
    base = prove.Budget(timeout=120).over({k: v for k, v in sb.items() if k != "jobs"})
    file_level = base.over({"cover_depth": 60})
    flags = file_level.over({"timeout": 30})
    assert (base.timeout, base.depth, base.cover) == (900, 40, 40)  # cover follows depth
    assert (file_level.cover, flags.timeout, flags.depth) == (60, 30, 40)


def test_sby_config_follows_the_budget():
    text, bind = prove.sby_config("m", [Path("m.sv")], [], {"W": "4"}, depth=40, timeout=9,
                                  cover_depth=40, engine="portfolio", reset="!rst",
                                  clock="aclk", defines=(prove.FAIR_DEFINE,))
    assert "bmc: depth 40" in text and "prove: depth 40" in text
    assert "cover: depth 40" in text  # was min(depth, 12)
    assert "prove: abc pdr" in text and "prove: smtbmc z3" in text
    assert "-D FORMAL -D ASP_PROVE_FAIR" in text
    assert "techmap t:$shiftx" in text and "setundef -anyseq" in text
    assert ".clk(aclk), .rst_n(!rst)" in bind
    _, nobind = prove.sby_config("rom", [Path("rom.sv")], [], {}, depth=5, timeout=9,
                                 has_reset=False)
    assert prove.RESET_CHECKER not in nobind.split("\n", 1)[1].split("//")[0]


def test_xfill_selects_from_a_dump():
    dump = ('  attribute \\src "/x/asp_rom.sv:27.19-27.39"\n  cell $shiftx $1\n'
            "    parameter \\A_SIGNED 0\n    parameter \\A_WIDTH 1088\n"
            "    parameter \\B_SIGNED 0\n    parameter \\B_WIDTH 11\n"
            "    parameter \\Y_WIDTH 17\n  end\n"
            '  attribute \\src "/x/ok.sv:3.1-3.9"\n  cell $shiftx $2\n'
            "    parameter \\A_WIDTH 32\n    parameter \\B_SIGNED 0\n"
            "    parameter \\B_WIDTH 2\n    parameter \\Y_WIDTH 8\n  end\n")
    assert prove.xfill_selects(dump) == ["asp_rom.sv:27"]


def test_the_cell_reset_checker_agrees_with_follow():
    """harness/reset.py::follow drives rst_ni equal to rst_n in the same cycle; the proof's
    assumption is now the same (it was rst_n of the cycle before)."""
    text = (prove.PROPS_DIR / "asp_prove_rst_ni.sv").read_text()
    assert "assume (rst_ni == rst_n)" in text and "prev_q" not in text


def test_fairness_is_compiled_only_in_the_fairness_pass():
    for name in ("asp_stream_out_chk.sv", "asp_stream_in_chk.sv"):
        text = (prove.PROPS_DIR / name).read_text()
        assert "`ifdef ASP_PROVE_FAIR" in text
    assert prove.parse(prove.LIB_FV_DIR / "asp_fifo_props.sv").fair  # it has .WAIT(
    assert not prove.parse(FIX / "kept_counter_props.sv").fair


@needs_sby
def test_a_back_pressure_bug_past_two_stalls_is_found(tmp_path):
    """late_stall overwrites its held word on the third stall cycle in a row. Under the
    FAIR = 2 assumption every proof used to carry it is proven; now it is a counterexample
    (the fairness pass is not run: the file has no bounded-acceptance check)."""
    props = prove.parse(FIX / "late_stall_props.sv")
    design = [FIX / "late_stall" / "late_stall.sv"]
    got = prove.prove_one("late_stall", props, design, [], {}, tmp_path / "now", timeout=60)
    assert got.status == "counterexample", got
    assert any(f.endswith("u_out_chk.a_data_stable") for f in got.failed), got.failed
    assert got.trace_cmd.startswith("asp trace ") and got.trace_cmd.endswith("--around end")
    masked = prove._prove_one("late_stall", props, design, [], {}, tmp_path / "fair",
                              budget=prove.Budget(timeout=60), tool=None, module_params={},
                              defines=(prove.FAIR_DEFINE,))
    assert masked.status == "proven", masked  # what the old assumption made of it


@needs_sby
def test_rst_ni_in_the_same_cycle_proves_and_the_old_lag_does_not(tmp_path, monkeypatch):
    props = prove.parse(FIX / "rstni_pair_props.sv")
    design = [FIX / "rstni" / "rstni_pair.sv"]
    now = prove.prove_one("rstni_pair", props, design, [], {}, tmp_path / "now", timeout=60)
    assert now.status == "proven", now
    old = tmp_path / "old_props"
    shutil.copytree(prove.PROPS_DIR, old)
    (old / "asp_prove_rst_ni.sv").write_text(
        "/* verilator lint_off PROCASSINIT */\nmodule asp_prove_rst_ni (input logic clk, "
        "input logic rst_n, input logic rst_ni);\n  logic prev_q = 1'b0;\n"
        "  always_ff @(posedge clk) prev_q <= rst_n;\n"
        "  always_comb m_rst_ni : assume (rst_ni == prev_q);\nendmodule\n")
    monkeypatch.setattr(prove, "PROPS_DIR", old)
    lag = prove.prove_one("rstni_pair", props, design, [], {}, tmp_path / "lag", timeout=60)
    assert lag.status == "counterexample", lag


@needs_sby
def test_asp_rom_proves_with_a_word_width_that_is_not_a_power_of_two(tmp_path):
    """INIT[rd_addr*DW +: DW] at DW = 17 is an x-filled select; it used to stop the
    proof with "Design contains 'x' or 'z' bits"."""
    out = prove.run(library=True, module="asp_rom", echo=None, workdir=tmp_path, timeout=120)
    assert out["ok"] and not out["unknown"], out
    assert {p["status"] for p in out["proofs"]} == {"proven"}
    wide = next(p for p in out["proofs"] if "DW=17" in p["point"])
    assert any(x.startswith("asp_rom.sv:") for x in wide["xfill"]), wide


def _tiny_study(tmp_path: Path, prove_table: str = "") -> Path:
    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "hw" / "fv").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "tiny"\nvisibility = "open"\nflavor = "rtl"\ntop = "kept_counter"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        f'baseline = "none"\n{prove_table}')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"COUNT_W": 8}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    shutil.copy(FIX / "ok" / "kept_counter.sv", root / "hw" / "rtl")
    (root / "hw" / "fv" / "kept_counter_props.sv").write_text(
        "// prove: timeout=60\n" + (FIX / "kept_counter_props.sv").read_text().replace(
            "// prove:      COUNT_W=8\n", ""))
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"],
                   cwd=root, check=True)
    return root


@needs_sby
def test_a_formal_record_per_verdict_with_the_study_budget(tmp_path):
    root = _tiny_study(tmp_path, "\n[prove]\ndepth = 15\ntimeout = 200\n")
    rec = Recorder(root, params.effective(root))
    out = prove.run(root, echo=None, recorder=rec)
    assert out["ok"] and out["counts"]["proven"] == 1, out
    rows = [r for r in results.load(root) if r["tier"] == "formal"]
    assert len(rows) == 1 and rows[0]["id"] in out["records"]
    r = rows[0]
    assert r["link"] == "function" and r["unit"] == "kept_counter" and r["ok"]
    m = {k: v["value"] for k, v in r["metrics"].items()}
    # study depth 15, the file's own timeout 60 over the study's 200
    assert (m["proven"], m["unknown"], m["depth"], m["cover_depth"], m["timeout_s"]) == \
        (1, 0, 15, 15, 60)
    assert r["tools"]["engine"] == "pdr" and r["tools"]["sby"].startswith("SBY")
    summary = json.loads(Path(out["summary"]).read_text())
    assert summary["budget"]["depth"] == 15


def test_regress_prove_step_passes_its_default_and_recorder(monkeypatch):
    from types import SimpleNamespace

    from agentsparse.flow import regress

    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return {"ok": True, "unknown": [], "summary": "s.json", "proofs": [],
                "counts": {"proven": 1, "counterexample": 0, "unknown": 0, "error": 0}}

    monkeypatch.setattr(prove, "run", fake)
    run = SimpleNamespace(root=FIX, overrides={}, unit=None, incdirs=[FIX], rec="REC")
    step = regress.Step("prove")
    regress.Run.step_prove(run, step)
    assert step.status == "pass"
    assert seen["default_timeout"] == regress.PROVE_TIMEOUT and seen["recorder"] == "REC"
    assert "timeout" not in seen  # the study's budget is not overridden by the step
