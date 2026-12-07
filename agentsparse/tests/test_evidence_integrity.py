"""Evidence integrity: each test failed before its fix."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.hwtools.site import tool_path
from agentsparse.results import records as rec_mod

CONFIG = '''PARAMS = {"N": 8, "K": 2}

from agentsparse.flow.params import finalize

finalize(globals())
'''

# yosys from the site config, else PATH (never a path of one machine)
_YOSYS = tool_path("yosys") or shutil.which("yosys")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c",
                           "user.name=t", *args], check=True, capture_output=True,
                          text=True).stdout


@pytest.fixture
def study(tmp_path: Path) -> Path:
    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "tiny"\nflavor = "rtl"\ntop = "unit"\n')
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    for name in ("brief.md", "contract.md", "decisions.md", "dossier.md"):
        (root / name).write_text("prose\n")
    (root / ".gitignore").write_text("build/\n__pycache__/\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    return root


# ── 1. dirty tracking: untracked sources count, prose does not ────────────────────────────


def test_an_untracked_source_makes_a_record_dirty(study):
    # Before: git status --untracked-files=no, so a new RTL file nobody committed gave
    # source.dirty false although the run compiled it.
    (study / "hw" / "rtl" / "helper.sv").write_text("module helper; endmodule\n")
    assert results.source(study)["dirty"] is True
    assert "hw/rtl/helper.sv" in (rec_mod.changed_paths(study) or [])
    # git-ignored output is no source, and build/ is scratch even where nothing ignores it
    (study / "hw" / "rtl" / "helper.sv").unlink()
    (study / "build").mkdir()
    (study / "build" / "x.sv").write_text("// scratch\n")
    assert results.source(study)["dirty"] is False
    (study / ".gitignore").write_text("__pycache__/\n")
    _git(study, "commit", "-qam", "build no longer ignored")
    assert results.source(study)["dirty"] is False


def test_prose_edited_before_or_during_a_run_does_not_dirty_its_records(study):
    # Before: dirt was whole-tree, so editing decisions.md while an 8-minute synthesis ran
    # marked its record dirty.
    from agentsparse.flow import records as flow_records

    (study / "decisions.md").write_text("prose, edited\n")
    (study / "notes.md").write_text("an untracked note\n")
    (study / "hw" / "rtl" / "README.md").write_text("module notes\n")
    rec = flow_records.Recorder(study, {"N": 8})
    assert rec.start_source["dirty"] is False
    (study / "contract.md").write_text("edited mid-run\n")
    row = rec.add(link="function", tier="model", metrics={"passed": (1, "count")}, ok=True)
    assert row["source"]["dirty"] is False
    # committing prose mid-run moves the commit but changes no source: still clean, and
    # the record names the commit the run began from
    start_commit = rec.start_source["commit"]
    _git(study, "add", "-A")
    _git(study, "commit", "-qm", "prose")
    row = rec.add(link="function", tier="model", metrics={"passed": (1, "count")}, ok=True)
    assert row["source"] == {**row["source"], "commit": start_commit, "dirty": False}


def test_a_source_edited_during_the_run_still_dirties(study):
    from agentsparse.flow import records as flow_records

    rec = flow_records.Recorder(study, {"N": 8})
    (study / "hw" / "rtl" / "unit.sv").write_text("module unit; logic a; endmodule\n")
    row = rec.add(link="function", tier="model", metrics={"passed": (1, "count")}, ok=True)
    assert row["source"]["dirty"] is True
    # edited and committed during the run: the commit moved over a source
    _git(study, "commit", "-qam", "rtl")
    row = rec.add(link="function", tier="model", metrics={"passed": (1, "count")}, ok=True)
    assert row["source"]["dirty"] is True


def test_start_run_gives_every_record_of_the_process_its_start(study, monkeypatch):
    # A CLI run that writes its records at the end (asp harness run) is judged by the
    # tree as it began, not as it ended.
    monkeypatch.setattr(rec_mod, "_RUN_START", {})
    (study / "hw" / "rtl" / "unit.sv").write_text("module unit; logic a; endmodule\n")
    start = rec_mod.start_run(study / "hw")
    assert start is not None and start["dirty"] is True
    _git(study, "commit", "-qam", "rtl")  # committed before the record is written
    r = results.record(study, link="cost", tier="synth_fpga", metrics={})
    assert r["source"]["dirty"] is True and r["source"]["commit"] == start["commit"]
    assert rec_mod.start_run(study) is start  # once per root and process


def test_asp_next_asks_to_commit_sources_not_prose(study):
    from agentsparse.guide import advice, state

    (study / "decisions.md").write_text("edited\n")
    found = advice._evidence(state.read(study, lint=False))
    assert not any("Commit your work" in s.title for s in found)
    (study / "hw" / "rtl" / "new.sv").write_text("module new_one; endmodule\n")
    found = advice._evidence(state.read(study, lint=False))
    assert any("Commit your work (1 changed" in s.title for s in found)


def test_affects_records_rule():
    for p in ("brief.md", "hw/rtl/README.md", "results/records.jsonl", "results/eval/x.json",
              "build/synth/x.rpt", "dossier.html", ".claude/settings.json", "tour.toml", "LICENSE"):
        assert not rec_mod.affects_records(p), p
    for p in ("hw/rtl/unit.sv", "model/config.py", "study.toml", "harness_points.json",
              "tb/unit/test_unit.py", "hw/rtl/gen/params.svh", "spec.json"):
        assert rec_mod.affects_records(p), p


def test_licence_and_citation_files_are_not_sources(study):
    """A study's ``NOTICE`` (the Apache-2.0 companion of ``LICENSE``) and ``CITATION.cff``
    are repository housekeeping: untracked or edited, they do not mark a record dirty.
    Before: only ``LICENSE`` was exempt, so adding ``NOTICE`` dirtied every record."""
    for name in ("LICENSE", "NOTICE", "CITATION.cff"):
        assert not rec_mod.affects_records(name), name
        (study / name).write_text("added after the commit\n")  # untracked
        assert results.source(study)["dirty"] is False, name
        _git(study, "add", name)
        _git(study, "commit", "-qm", name)
        (study / name).write_text("edited\n")  # tracked and modified
        assert results.source(study)["dirty"] is False, name
    (study / "NOTICE.txt").write_text("not the housekeeping file\n")  # exact names only
    assert results.source(study)["dirty"] is True


@pytest.mark.parametrize("name", ["NOTICE", "LICENSE", "CITATION.cff", "tour.toml",
                                  "dossier.html"])
def test_a_directory_named_like_a_housekeeping_file_holds_sources(study, name):
    """The housekeeping names are FILES at the study root: a directory of that name holds
    sources, for the dirty check as for ``affects_records`` (git
    pathspec excludes a directory's contents too, so ``NOTICE/x.v`` was exempt)."""
    (study / name).mkdir()
    (study / name / "x.sv").write_text("module x; endmodule\n")
    assert rec_mod.affects_records(f"{name}/x.sv")
    assert results.source(study)["dirty"] is True
    assert f"{name}/x.sv" in (rec_mod.changed_paths(study) or [])
    old = _git(study, "rev-parse", "HEAD").strip()
    _git(study, "add", "-A")
    _git(study, "commit", "-qm", "a source in the directory")
    new = _git(study, "rev-parse", "HEAD").strip()
    assert rec_mod.sources_differ(study, old, new) is True


@pytest.mark.parametrize("name", ["NOTICE", "tour.toml"])
def test_a_source_renamed_onto_a_housekeeping_file_is_a_source_change(study, name):
    """A source moved onto a root housekeeping name: git would report a rename under the
    new name only, and the exempt name would hide the deleted source. Read without rename
    detection, the deletion is a source change (committed, or staged as the run goes)."""
    old = _git(study, "rev-parse", "HEAD").strip()
    _git(study, "mv", "hw/rtl/unit.sv", name)
    staged = rec_mod.changed_paths(study) or []
    assert "hw/rtl/unit.sv" in staged and results.source(study)["dirty"] is True
    _git(study, "commit", "-qm", "moved")
    new = _git(study, "rev-parse", "HEAD").strip()
    assert rec_mod.sources_differ(study, old, new) is True
    start = {"commit": old[:7], "dirty": False}
    assert rec_mod.during(start, results.source(study), study)["dirty"] is True


def test_housekeeping_files_are_matched_in_a_study_below_the_repository_root(tmp_path):
    """A study in a subdirectory of its repository: its own NOTICE is housekeeping, a
    source in a directory named NOTICE is not."""
    top = tmp_path / "repo"
    st = top / "studies" / "s"
    (st / "model").mkdir(parents=True)
    (st / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    _git(top, "init", "-q")
    _git(top, "add", "-A")
    _git(top, "commit", "-qm", "c")
    (st / "NOTICE").write_text("n\n")
    (top / "NOTICE").write_text("the repository's, outside the study\n")
    assert results.source(st)["dirty"] is False
    (st / "NOTICE").unlink()
    (st / "NOTICE").mkdir()
    (st / "NOTICE" / "x.sv").write_text("module x; endmodule\n")
    assert results.source(st)["dirty"] is True


def test_generated_headers_dirty_only_when_a_committed_one_is_edited(study):
    gen = study / "hw" / "rtl" / "gen"
    gen.mkdir()
    (gen / "params.svh").write_text("`define N 8\n")  # first render, never committed
    assert results.source(study)["dirty"] is False
    _git(study, "add", "-A")
    _git(study, "commit", "-qm", "header")
    (gen / "params.svh").write_text("`define N 9\n")  # a committed header edited
    assert results.source(study)["dirty"] is True


# ── 2. package RTL staleness: records name the package HDL their run used ───────────────


def test_records_carry_the_package_sources_the_run_handed_to_a_tool(study, monkeypatch):
    from agentsparse.harness import lib
    from agentsparse.results import pkgsrc

    monkeypatch.setattr(pkgsrc, "_used", {})
    r = results.record(study, link="cost", tier="synth_fpga", metrics={})
    assert "package_sources" not in r["source"]  # nothing used yet: as before
    top = study / "hw" / "rtl" / "unit.sv"
    top.write_text("module unit(input logic clk);\n  asp_fifo #(.W(8)) f ();\nendmodule\n")
    srcs = lib.with_library([top])
    assert any(p.name == "asp_fifo.sv" for p in srcs)
    r = results.record(study, link="cost", tier="synth_fpga", metrics={})
    used = r["source"]["package_sources"]
    assert "harness/lib/rtl/asp_fifo.sv" in used and all(len(d) == 16 for d in used.values())
    assert not any(k.startswith(("/", "hw/")) for k in used)  # package files only
    results.validate(r)


def test_rtlcheck_run_cocotb_registers_the_package_hdl_it_compiles(study, tmp_path,
                                                                    monkeypatch):
    # Before: the cell check and the replay harness ran their Makefiles
    # through rtlcheck.run_cocotb, which registered nothing, so their records carried no
    # package_sources and never went stale when the replay core or a library cell changed.
    from agentsparse.harness.cells import rtlcheck
    from agentsparse.results import pkgsrc

    monkeypatch.setattr(pkgsrc, "_used", {})
    monkeypatch.setattr(rtlcheck.sim, "run_testbench", lambda run_dir, timeout: {"ok": True})
    fifo = pkgsrc.PACKAGE_ROOT / "harness" / "lib" / "rtl" / "asp_fifo.sv"
    gen = pkgsrc.PACKAGE_ROOT / "harness" / "memory_path" / "rtl" / "gen"
    study_src = study / "hw" / "rtl" / "unit.sv"
    run_dir = tmp_path / "run"
    rtlcheck.write_makefile(run_dir, top="unit", sources=[fifo, study_src],
                            test_module="test_unit", test_dirs=[tmp_path],
                            include_dirs=[gen])
    assert rtlcheck.run_cocotb(run_dir, timeout=10)["ok"]
    used = results.record(study, link="function", tier="sim_rtl", metrics={})["source"][
        "package_sources"]
    assert "harness/lib/rtl/asp_fifo.sv" in used
    assert not any(k.startswith(("/", "hw/")) for k in used)  # the study's file is not one
    assert "harness/memory_path/rtl/gen/mp_params.svh" in used  # a header of an +incdir+


def test_a_changed_package_cell_stales_the_records_that_used_it(study, tmp_path, monkeypatch):
    # Before: records carried the package version only; a change to a library cell or a
    # harness shell under the study made nothing stale.
    from agentsparse.dossier import staleness
    from agentsparse.results import pkgsrc

    pkg = tmp_path / "pkg"
    (pkg / "harness" / "lib" / "rtl").mkdir(parents=True)
    cell = pkg / "harness" / "lib" / "rtl" / "cell.sv"
    cell.write_text("module cell(input logic a, output logic y);\n  assign y = a;\nendmodule\n")
    monkeypatch.setattr(pkgsrc, "PACKAGE_ROOT", pkg)
    monkeypatch.setattr(pkgsrc, "_used", {})
    pkgsrc.use([cell])
    r = results.record(study, link="cost", tier="synth_fpga", metrics={})
    assert list(r["source"]["package_sources"]) == ["harness/lib/rtl/cell.sv"]
    checker = staleness.Checker(study, [r])
    assert not checker.check(r).stale
    cell.write_text("// a comment\nmodule cell(input logic a, output logic y);\n"
                    "  assign y = a;  // same tokens\nendmodule\n")
    assert not staleness.Checker(study, [r]).check(r).stale  # comments only
    cell.write_text("module cell(input logic a, output logic y);\n  assign y = ~a;\nendmodule\n")
    f = staleness.Checker(study, [r]).check(r)
    assert f.stale and f.real == [("package harness/lib/rtl/cell.sv", "package source changed")]
    assert staleness.cause(f) == staleness.CAUSE_SOURCE
    cell.unlink()
    f = staleness.Checker(study, [r]).check(r)
    assert f.real[0][1] == "removed from the package"
    # a record from before the list existed is compared on study files only
    old = {**r, "id": "20261101T000000-aaaaaa",
           "source": {k: v for k, v in r["source"].items() if k != "package_sources"}}
    assert not staleness.Checker(study, [old]).check(old).stale


# ── 3. asp mutate proves equivalence under the unit that holds the mutated module ───────

A_TOP = """module a_top(input logic clk, input logic [3:0] x, output logic [3:0] y);
  always_ff @(posedge clk) y <= x;
endmodule
"""
B_TOP = """module b_top(input logic clk, input logic [3:0] x, output logic [3:0] y);
  b_inc u_inc (.x(x), .y(y));
endmodule
"""
B_INC = """module b_inc(input logic [3:0] x, output logic [3:0] y);
  assign y = x + 4'd1;
endmodule
"""


def _two_unit_study(tmp_path: Path) -> Path:
    root = tmp_path / "two"
    rtl_dir = root / "hw" / "rtl"
    rtl_dir.mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "two"\nflavor = "rtl"\ntop = "a_top"\n'
                                     'units = ["a_top", "b_top"]\n')
    for name, text in (("a_top", A_TOP), ("b_top", B_TOP), ("b_inc", B_INC)):
        (rtl_dir / f"{name}.sv").write_text(text)
    (rtl_dir / "gen").mkdir()
    return root


def test_mutate_equivalence_top_is_the_unit_holding_the_module(tmp_path):
    from agentsparse import study as study_mod
    from agentsparse.verify import mutate

    root = _two_unit_study(tmp_path)
    st = study_mod.load(root)
    assert mutate.equiv_top(root, st, "a_top") == "a_top"
    assert mutate.equiv_top(root, st, "b_inc") == "b_top"  # before: always st.top (a_top)
    (root / "hw" / "rtl" / "lonely.sv").write_text("module lonely; endmodule\n")
    assert mutate.equiv_top(root, st, "lonely") == "lonely"


@pytest.mark.skipif(_YOSYS is None, reason="yosys absent")
def test_a_mutant_outside_st_top_was_proven_equivalent_trivially(tmp_path, monkeypatch):
    from agentsparse.verify import mutate

    monkeypatch.setenv("PATH", str(Path(_YOSYS).parent) + ":"
                       + __import__("os").environ.get("PATH", ""))
    root = _two_unit_study(tmp_path)
    srcs = sorted((root / "hw" / "rtl").glob("*.sv"))
    work = tmp_path / "m0"
    (work / "rtl").mkdir(parents=True)
    (work / "rtl" / "b_inc.sv").write_text(B_INC.replace("x + 4'd1", "x - 4'd1"))
    mutated = mutate.mutant_sources(srcs, work)
    gen = root / "hw" / "rtl" / "gen"
    # the bug: under a_top, which never instantiates b_inc, gold == gate trivially
    assert mutate.equivalent(root, "a_top", srcs, mutated, gen, work) is True
    # under the unit that holds it the mutant is told apart
    assert mutate.equivalent(root, "b_top", srcs, mutated, gen, work) is False


# ── 7. yosys utilization: block RAM is not LUT memory; bram_tiles as the schema says ────


def test_yosys_cell_counts_split_block_ram_from_lut_memory():
    from agentsparse.hwtools import synth

    cells = {"LUT6": 10, "RAMB36E2": 2, "RAMB18E2": 1, "RAM32M": 1, "RAM64X1D": 2,
             "SRLC32E": 3, "URAM288": 1}
    # before: count("RAM") gave 6 (block RAMs included) and the key was "bram"
    assert synth.lut_as_memory(cells) == 4 + 2 * 2 + 3
    assert synth.bram_tiles(cells) == 2.5
    assert synth.bram_tiles({"RAMB18E2": 2}) == 1 and synth.bram_tiles({}) == 0


RAMS = """module rams(input logic clk, input logic we, input logic [9:0] wa, ra,
            input logic [31:0] wd, output logic [31:0] rd,
            input logic [3:0] la, input logic [7:0] ld, output logic [7:0] lq);
  logic [31:0] big [1024];
  logic [7:0] small [16];
  always_ff @(posedge clk) begin
    if (we) big[wa] <= wd;
    rd <= big[ra];
    if (we) small[la] <= ld;
  end
  assign lq = small[ra[3:0]];
endmodule
"""


@pytest.mark.skipif(_YOSYS is None, reason="yosys absent")
def test_yosys_xilinx_reports_bram_tiles_and_lutram_apart(tmp_path, monkeypatch):
    from agentsparse.hwtools import synth

    monkeypatch.setenv("PATH", str(Path(_YOSYS).parent) + ":"
                       + __import__("os").environ.get("PATH", ""))
    src = tmp_path / "rams.sv"
    src.write_text(RAMS)
    y = synth.yosys_xilinx([src], "rams")
    assert y["ok"], y.get("log_tail")
    u = y["utilization"]
    # yosys 0.5x maps this to one RAMB36E2 and one RAM32M16 (8 LUTs); before, the block
    # RAM was counted as LUT memory (RAMB36E2 + RAM32M16 = 2 "RAM" cells) under "bram"
    assert y["cell_counts"].get("RAMB36E2") == 1 and y["cell_counts"].get("RAM32M16") == 1
    assert "bram" not in u and u["bram_tiles"] == 1 and u["lut_as_memory"] == 8


# ── 6. NaN and infinities never reach records.jsonl ─────────────────────────────────────


def test_nan_and_infinity_are_refused(study):
    import json

    from agentsparse.results.validate import problems

    good = results.record(study, link="cost", tier="synth_fpga", metrics={"lut": 5})
    for bad in (float("nan"), float("inf"), -float("inf")):
        r = json.loads(json.dumps(good))
        r["metrics"]["wns_ns"] = {"value": bad, "unit": "ns"}
        found = problems(r)
        assert found and "not JSON" in found[0] and len(found) == 1, found
        with pytest.raises(results.RecordError):
            results.append(study, r)
        r = json.loads(json.dumps(good))
        r["params"]["K"] = bad  # anywhere in the record, not only metrics
        with pytest.raises(results.RecordError, match="not JSON"):
            results.validate(r)
    assert not (study / "results" / "records.jsonl").exists()  # nothing was written
    # a record read back with a bare NaN is refused too
    path = study / "results" / "records.jsonl"
    path.parent.mkdir(exist_ok=True)
    line = json.dumps({**good, "metrics": {"wns_ns": {"value": float("nan"), "unit": "ns"}}})
    assert "NaN" in line
    path.write_text(line + "\n")
    with pytest.raises(results.RecordError, match="not JSON"):
        results.load(study)


# ── 8. small sharp bugs: zero budget, unit-count field, dense-small check ──────────────


def test_a_zero_budget_is_a_verdict_not_a_crash():
    from agentsparse import arch

    a = {"name": "x", "platform": {"part": "p", "clk_mhz": 300},
         "slots": {"cu": {"budget": {"lut": 100, "dsp": 0}}}}
    y = {"estimated": True, "utilization": {"lut": 50, "ff": 1, "dsp": 0}}
    v = arch.check(y, a, "cu")  # before: ZeroDivisionError on dsp
    assert v["ok"] and v["resources"]["dsp"] == {"used": 0, "budget": 0, "ok": True,
                                                 "fraction": None}
    y["utilization"]["dsp"] = 2
    v = arch.check(y, a, "cu")
    assert v["ok"] is False and v["resources"]["dsp"]["ok"] is False


def test_memory_path_kernel_refuses_a_unit_count_its_register_cannot_hold():
    from agentsparse.harness.memory_path import kernel
    from agentsparse.harness.memory_path.model import config, csr

    p = config.params()
    with pytest.raises(ValueError, match="1..15 units"):
        kernel.generate_top("k", ["mp_passthrough"] * 16, p)  # before: accepted
    with pytest.raises(ValueError, match="GEOMETRY"):
        csr.geometry(p, 16)  # before: 16 << 20 spilled into N_COUNTERS
    assert (csr.geometry(p, 15) >> 20) & 0xF == 15


def test_operator_params_take_another_beat_width_without_dense_small():
    from agentsparse.harness.operator import kernel
    from agentsparse.harness.operator.model import config

    p = config.params({"BEAT_W": 512})  # before: ValueError (op_dense_small's rule)
    assert p["BEAT_W"] == 512
    with pytest.raises(ValueError, match="DS_LANES"):
        kernel.generate_top("op_krnl", ["op_passthrough", "op_dense_small"], p)
    config.check_dense_small({**p, "DS_LANES": 64})


# ── 9. asp lib: local parameters kept apart; rst_ni from a register, as S15 asks ────────


def test_catalogue_extract_marks_local_parameters(tmp_path, monkeypatch):
    from agentsparse.harness.lib import catalogue

    src = tmp_path / "m.sv"
    src.write_text("module m #(parameter int A = 4, B = 2,\n"
                   "           localparam int C = A * B, D = C + 1) (input logic clk);\n"
                   "endmodule\n")
    monkeypatch.setattr(catalogue, "source_file", lambda name: src)
    got = {p["name"]: p.get("local") for p in catalogue.extract("m")["parameters"]}
    # before: the keyword was stripped first, so no parameter was ever local
    assert got == {"A": None, "B": None, "C": "yes", "D": "yes"}
    assert catalogue.load("asp_burst_cut")["parameters"][-1] == {
        "name": "BEATS_W", "type": "int unsigned", "default": "$clog2(MAX_BURST + 1)",
        "local": "yes"}


def test_snippets_drive_rst_ni_from_a_register():
    from agentsparse.harness.lib import catalogue

    for name in catalogue.names():
        snip = catalogue.snippet(name)
        ports = {p["name"] for p in catalogue.load(name).get("ports", [])}
        # before: .rst_ni(rst_n), which lint S15 rejects on every vendored cell
        assert not re_rst_ni_to_rst_n(snip), name
        if "rst_ni" in ports and name != "asp_rst_bridge":
            assert "asp_rst_bridge u_rst_bridge" in snip and ".rst_ni" in snip, name
        assert "connect the design's synchronous rst_n" not in catalogue.show(name), name


def re_rst_ni_to_rst_n(snip: str) -> bool:
    import re

    return re.search(r"\.rst_ni\s*\(\s*rst_n\s*\)", snip) is not None


# ── 10. replay quantizes through the bridge: float32 as the injector, any intN ─────────


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_replay_quantize_is_the_bridge_quantize():
    import numpy as np

    from agentsparse.bridge import quant as bq
    from agentsparse.harness.replay import capture as rcap

    # x / scale lands on a half in float64 but not in float32 (scale = 1/127): before, the
    # replay's float64 arithmetic gave 1 where the injector (float32) gives 2
    x = np.array([[1.0, 0.011811023578047752]], dtype=np.float32)
    w = np.array([[1.0, 0.5]], dtype=np.float32)
    q = rcap.quantize({"input": x, "weight": w})
    assert q["x"].tolist() == [[127, 2]]
    sp = rcap.study_spec(None)
    ref = bq.quantize({"input": x, "weight": w}, sp)
    assert q["x"].tolist() == ref["input_int"].tolist()
    assert q["w"].tolist() == ref["weight_int"].tolist()
    # int16 (before: "quantized dtype 'int16' not supported")
    spec16 = {"quant": {"input": {"dtype": "int16"}, "weight": {"dtype": "int16"}}}
    q16 = rcap.quantize({"input": x, "weight": w}, spec16)
    assert q16["x"][0, 0] == 32767 and q16["x"].dtype == np.int64


def test_each_asp_command_takes_its_own_start(study, monkeypatch):
    # a process running several commands (tests, a driver) must not judge the second by
    # the tree the first began from
    from agentsparse import cli

    monkeypatch.setattr(rec_mod, "_RUN_START", {})
    monkeypatch.chdir(study)  # -C changes the directory; restored after the test
    (study / "hw" / "rtl" / "unit.sv").write_text("module unit; logic a; endmodule\n")
    cli.main(["-C", str(study), "results", "table"])
    assert rec_mod.run_start(study)["dirty"] is True
    _git(study, "commit", "-qam", "rtl")
    cli.main(["-C", str(study), "results", "table"])
    assert rec_mod.run_start(study)["dirty"] is False
