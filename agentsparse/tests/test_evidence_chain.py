"""Can a wrong number look right? Repairs after an outside review. Each test failed before its
fix; the expected values come from the results contract (docs/contracts/results.md,
bridge.md), the xclbin header layout (XRT's ``struct axlf``) or the synthetic study each
test builds, never from the code under test."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from agentsparse import results
from agentsparse.dossier import brief as brief_mod
from agentsparse.dossier import doc as doc_mod
from agentsparse.dossier import report, staleness
from agentsparse.results import card_identity, retracts

FIXED_SPEC = {"quant": {"input": {"dtype": "int8", "scheme": "symmetric",
                                  "scale": "per_row_absmax"},
                        "weight": {"dtype": "int8", "scheme": "symmetric",
                                   "scale": "per_row_absmax"}}}


MEM = {"memory": "hbm_u280_banks2"}  # an operator simulation names its memory preset


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c",
                           "user.name=t", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def make_study(tmp_path: Path, name: str = "unit_study") -> Path:
    """A tiny operator-harness study in its own git repository, one commit."""
    root = tmp_path / name
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "study.toml").write_text(
        f'[study]\nname = "{name}"\nvisibility = "open"\nflavor = "rtl"\ntop = "my_unit"\n'
        '[target]\nclk_mhz = 300\npart = "xcu280"\nasic = "none"\n'
        '[harness]\nname = "operator"\nbaseline = "op_passthrough"\nunit = "my_unit"\n')
    (root / "brief.md").write_text("# Brief\n\n## Unit\nTest unit.\n\n## Questions\n"
                                   "1. What is the LUT cost?\n2. How fast is it?\n")
    (root / "contract.md").write_text("# Contract\n\nStatus: approved\n\n## Evidence plan\n"
                                      "- Q1: cost at `synth_fpga` (`lut`)\n"
                                      "- Q2: behaviour at `fpga` (`cycles`)\n")
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = clk;\nendmodule\n")
    (root / "model" / "config.py").write_text("PARAMS = {'K': 16}\nSCALE = 1.0\n")
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE\n")
    (root / "spec.json").write_text(json.dumps(FIXED_SPEC))
    (root / ".gitignore").write_text("build/\n__pycache__/\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "start")
    return root


def commit(root: Path, msg: str = "change") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-qm", msg)
    return git(root, "rev-parse", "--short", "HEAD")


def add(root: Path, **kw) -> dict:
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def build(root: Path):
    """The audit builder after its build, the brief's and the audit's Markdown."""
    b = report.Builder(root, lint=False)
    audit = b.build()
    page = brief_mod.BriefBuilder(b).build()
    return b, doc_mod.markdown(page), doc_mod.markdown(audit)


def health(page: str) -> str:
    return next((ln for ln in page.splitlines() if ln.startswith("**Health:**")), "")


# -- 01 #4: est_fpga is an estimate -------------------------------------------------------------


def test_a_yosys_estimate_is_estimated_by_default_and_never_measured(tmp_path):
    # contract results.md, `estimated`: "always for model, est_fpga, est_hls, ..."
    root = make_study(tmp_path)
    rec = results.record(root, link="cost", tier="est_fpga", metrics={"lut": 12345},
                         tools={"yosys": "0.68"}, params={"K": 16})
    assert rec["estimated"] is True
    measured = {**rec, "estimated": False}
    assert any("estimated must be true" in p for p in results.problems(measured))


# -- 01 #10: supersede takes any iterable --------------------------------------------------------


def test_supersede_with_a_generator_supersedes(tmp_path):
    root = make_study(tmp_path)
    rec = add(root, link="cost", tier="synth_fpga", metrics={"lut": 5000},
              tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0})
    (root / "notes.md").write_text("v2\n")
    later = commit(root, "v2")
    out = retracts.supersede(root, (r for r in [rec["id"]]), later, "newer revision")
    assert [o["status"] for o in out] == ["retracted"]
    assert rec["id"] in results.superseded(results.load(root))


# -- 10 #5: every cited result document's law is checked --------------------------------------


def test_an_old_law_document_after_a_current_one_is_still_found(tmp_path):
    repo = make_study(tmp_path)
    ok_spec = {**FIXED_SPEC, "quant": {**FIXED_SPEC["quant"], "law": "vllm"}}
    (repo / "spec_ok.json").write_text(json.dumps(ok_spec))
    (repo / "spec_old.json").write_text(json.dumps(FIXED_SPEC))  # no law: vllm now
    for name, spec, law in (("doc1.json", "spec_ok.json", "vllm"),
                            ("doc2.json", "spec_old.json", None)):
        shared = {"path": str(repo / spec), "fixed_point": True,
                  "content": json.loads((repo / spec).read_text())}
        if law:
            shared["law"] = law
        (repo / name).write_text(json.dumps({"injector": {"shared_spec": shared}}))
    head = commit(repo, "docs")
    both = {"id": "20261124T130000-aaaa01", "tier": "eval", "link": "accuracy",
            "ts": "2026-11-24T13:00:00-05:00", "source": {"commit": head},
            "artifacts": ["doc1.json", "doc2.json"]}
    alone = {**both, "id": "20261124T130000-aaaa02", "artifacts": ["doc2.json"]}
    check = staleness.Checker(repo, [both, alone])
    try:
        # doc2 ran without a law: div (shared_spec without one was made under div); its
        # spec means vllm now, so the record is old-law whatever document precedes it
        assert check._law_changes(alone, head, [])
        assert check._law_changes(both, head, []), "the second document was never read"
    finally:
        check.close()


# -- 01 #3.1: a .xclbin.info that is not the bitstream's ----------------------------------------


def _xclbin(path: Path, uuid_hex: str) -> Path:
    """A file with an xclbin2 header carrying ``uuid_hex`` at byte 416 (struct axlf: magic
    8, signature length 4, reserved 28, key block 256, unique id 8; axlf_header: length,
    time stamp, feature ROM time stamp 8 each, version patch 2, major 1, minor 1, mode 2,
    action mask 2, interface UUID 16, platform VBNV 64, then the UUID)."""
    head = bytearray(512)
    head[:8] = b"xclbin2\0"
    head[416:432] = bytes.fromhex(uuid_hex)
    path.write_bytes(bytes(head) + b"payload")
    return path


def _info(path: Path, uuid_dashed: str) -> None:
    path.with_name(path.name + ".info").write_text(
        "xclbin Information\n------------------\n"
        f"   UUID (xclbin):   {uuid_dashed}\n"
        "   UUID (IINTF):    11111111222233334444555555555555\n")


def test_an_info_file_of_another_bitstream_leaves_the_identity_unverified(tmp_path):
    real = "63db0ca9eb87001ed0e7ff796ce63763"
    x = _xclbin(tmp_path / "op_krnl.xclbin", real)
    _info(x, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")  # left from another link
    ident = card_identity.card_identity(x, loaded={"device": "0000:41:00.1",
                                                   "uuid": "aaaaaaaabbbbccccddddeeeeeeeeeeee"})
    assert ident["identity_verified"] == "false"
    assert ident["xclbin_uuid"] == real  # the file's own, not the sidecar's
    assert ident["card_xclbin_check"] == "MISMATCH"  # the card held the sidecar's xclbin
    # the same file with its own info file: verified, and the card check matches
    _info(x, "63db0ca9-eb87-001e-d0e7-ff796ce63763")
    good = card_identity.card_identity(x, loaded={"device": "0000:41:00.1", "uuid": real})
    assert good["identity_verified"] == "true" and good["card_xclbin_check"] == "match"


# -- 01 #1: HEAD records, no commit, superseded citations ---------------------------------------


def test_records_of_head_are_checked_for_what_needs_no_diff(tmp_path):
    root = make_study(tmp_path)
    cost = add(root, link="cost", tier="synth_fpga", metrics={"lut": 5000},
               tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0})
    retracts.retract(root, [cost["id"]], "bad synthesis")
    proj = add(root, link="projection", tier="projection", estimated=True,
               metrics={"speedup": (2.5, "x")}, params={"K": 16},
               tools={"projection": "toy", "projection_of": "cost"},
               artifacts=[f"record:{cost['id']}"])
    pkg = results.record(root, link="cost", tier="route_fpga",
                         metrics={"lut": 4900, "wns_ns": 0.1}, tools={"vivado": "2023.2"},
                         params={"K": 16, "clk_mhz": 300.0})
    pkg["source"]["package_sources"] = {"harness/lib/rtl/asp_fifo.sv": "0" * 16}
    results.append(root, pkg)
    other = add(root, link="behaviour", tier="fpga", metrics={"cycles": (100, "cycles")},
                params={"K": 16, "clk_mhz": 300.0},
                tools={"engine_run": "1", "backend": "card",
                       "unit_matches_study": "false: hw/rtl/my_unit.sv"})
    law = results.record(root, link="function", tier="sim_rtl", metrics={"bit_exact": True},
                         tools={"verilator": "5.0"}, params={"K": 16})
    law["ts"] = "2026-11-23T10:00:00-0500"  # before the default law became vllm
    results.append(root, law)
    nocommit = results.record(root, link="behaviour", tier="sim_rtl",
                              metrics={"cycles": (90, "cycles")}, tools={"verilator": "5.0"},
                              params={"K": 16, **MEM})
    nocommit["source"]["commit"] = None
    results.append(root, nocommit)
    b, page, audit = build(root)
    assert (cost["source"]["commit"] or "")[:7] == git(root, "rev-parse", "--short", "HEAD")
    for rec in (proj, pkg, other, law):
        assert rec["id"] in b.shown
        assert rec["id"] in b.stale_ids, rec["link"]
    assert nocommit["id"] in b.unknown_ids
    assert "carry no commit" in audit
    assert "may be stale" in health(page) and "whose commit cannot be checked" in health(page)


def test_a_projection_citing_a_superseded_record_is_stale(tmp_path):
    root = make_study(tmp_path)
    old = add(root, link="cost", tier="synth_fpga", metrics={"lut": 8000},
              tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0})
    proj = add(root, link="projection", tier="projection", estimated=True,
               metrics={"speedup": (3.0, "x")}, params={"K": 16},
               tools={"projection": "toy", "projection_of": "cost"},
               artifacts=[f"record:{old['id']}"])
    (root / "notes.md").write_text("prose only\n")
    later = commit(root, "later")
    retracts.supersede(root, [old["id"]], later, "superseded by the later revision")
    b, _, audit = build(root)
    assert proj["id"] in b.stale_ids
    assert f"superseded by {later}" in audit


# -- 01 #2: card identity and the frozen unit match --------------------------------------------


def _engine_run(root: Path, **tools) -> dict:
    return add(root, link="function", tier="fpga", role="candidate",
               metrics={"frames_checked": (1000, "count"), "mismatches": (0, "count"),
                        "cycles": (500, "cycles")},
               params={"K": 16, "clk_mhz": 300.0},
               tools={"engine_run": "1", "backend": "card", "bitstream": "/x/op_krnl.xclbin",
                      "bitstream_build": "opk9", "clk_mhz": "300", "identity_read": "run",
                      **tools})


def test_a_card_run_that_held_another_bitstream_is_in_no_cell_and_counted(tmp_path):
    root = make_study(tmp_path)
    bad = add(root, link="behaviour", tier="fpga", metrics={"cycles": (500, "cycles")},
              params={"K": 16, "clk_mhz": 300.0},
              tools={"engine_run": "1", "backend": "card", "bitstream": "/x/wrong.xclbin",
                     "xclbin_sha256": "a" * 64, "card_xclbin_check": "MISMATCH",
                     "identity_verified": "false",
                     "identity_unverified": "the card held xclbin dead, not 1111",
                     "unit_matches_study": "true"})
    b, page, audit = build(root)
    assert bad["id"] not in (b.tradeoff.ids() if b.tradeoff else [])
    assert "UNVERIFIED" in health(page)
    assert "No record is stale, failed or retracted." not in audit
    assert "the card held xclbin dead, not 1111" in audit


def test_an_engine_run_imported_as_a_match_is_an_earlier_revision_after_the_rtl_changed(
        tmp_path):
    root = make_study(tmp_path)
    run = _engine_run(root, unit_matches_study="true",
                      unit_study_commit=git(root, "rev-parse", "--short", "HEAD"))
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = ~clk;\nendmodule\n")
    commit(root, "the RTL is rewritten")
    b, page, audit = build(root)
    assert "matches this study: true" not in page
    assert "Engine runs of other revisions of the unit" in page
    assert "hw/rtl/my_unit.sv" in page
    assert run["id"] not in (b.tradeoff.ids() if b.tradeoff else [])
    assert run["id"] in b.unit_rechecked
    # at the commit it ran, nothing changed: still this study's design
    fresh = make_study(tmp_path, "fresh")
    _engine_run(fresh, unit_matches_study="true")
    _, page2, _ = build(fresh)
    assert "matches this study: true" in page2


def test_an_engine_run_whose_match_is_unknown_is_not_this_design(tmp_path):
    root = make_study(tmp_path)
    run = _engine_run(root, unit_matches_study="unknown: no build.json beside the bitstream")
    b, page, _ = build(root)
    assert run["id"] not in (b.tradeoff.ids() if b.tradeoff else [])
    assert "matches this study: unknown" not in page  # never the scope line's check
    assert "no build.json beside the bitstream" in page  # listed under the table


# -- 01 #5: failed runs on Page 1, asp fit ok ----------------------------------------------------


def test_every_failed_run_is_counted_on_page_one(tmp_path):
    root = make_study(tmp_path)
    uncited = add(root, link="function", tier="sim_rtl", ok=False,
                  metrics={"bit_exact": False}, tools={"verilator": "5.0"}, params={"K": 16})
    cited = add(root, link="function", tier="formal", ok=False, metrics={"bit_exact": False},
                tools={"sby": "0.40"}, params={"K": 16})
    (root / "decisions.md").write_text(f"# Decisions\n\n## 2026-11-24: formal\n"
                                       f"`{cited['id']}` failed.\n")
    later = commit(root, "note the failure")
    retracts.supersede(root, [uncited["id"]], later, "moved on", force=True)
    b, page, audit = build(root)
    line = health(page)
    assert "1 failed run(s)" in line and "1 cited by the author" in line
    assert "1 of them failed runs" in line  # the superseded one
    assert uncited["id"] in audit and "failed run(s) were superseded" in audit


def test_a_routed_fit_that_misses_timing_is_not_ok(tmp_path, monkeypatch):
    # results contract, ok: false when "timing missed"
    from agentsparse.flow import fitcli

    root = make_study(tmp_path)
    work = tmp_path / "fitwork"
    work.mkdir()
    monkeypatch.setattr(fitcli, "unit_share", lambda *a, **k: {})
    res = {"verdict": {"routed": True, "wns_ns": -0.019, "clock_mhz": 300.0,
                       "call": "routed", "why": "x", "link_class": "edge"},
           "synth_utilization": {"lut": 72180, "ff": 55900, "dsp": 484, "bram_tiles": 7},
           "workdir": str(work), "top": "op_krnl", "region": "SLR0 region", "stage": "done",
           "uncertainty_ns": 0.3, "clk_mhz": 300.0}
    assert fitcli.record(root, res)["ok"] is False
    res["verdict"]["wns_ns"] = 0.007
    assert fitcli.record(root, res)["ok"] is True


# -- 01 #7: a modified injector tree is a modified tree ----------------------------------------


def test_a_record_from_a_dirty_injector_is_marked_dirty(tmp_path):
    root = make_study(tmp_path)
    rec = add(root, link="cost", tier="synth_fpga", metrics={"lut": 900},
              tools={"vivado": "2023.2", "injector_dirty": "true"},
              params={"K": 16, "clk_mhz": 300.0})
    b, page, _ = build(root)
    assert rec["id"] in b.shown and rec["id"] in b.dirty_ids
    assert "from a modified working tree" in health(page)


# -- 12 #3: tier fidelity within one revision --------------------------------------------------


def _two_revision_cycles(tmp_path: Path) -> tuple[Path, dict, dict]:
    root = make_study(tmp_path)
    sim = add(root, link="behaviour", tier="sim_rtl", metrics={"cycles": (13985, "cycles")},
              tools={"verilator": "5.0"}, params={"K": 16, "clk_mhz": 300.0, **MEM})
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = !clk;\nendmodule\n")
    commit(root, "another revision")
    card = add(root, link="behaviour", tier="fpga", metrics={"cycles": (17534, "cycles")},
               tools={"xrt": "2.16"}, params={"K": 16, "clk_mhz": 300.0})
    return root, sim, card


def test_tier_fidelity_never_pairs_two_revisions_of_the_design(tmp_path, capsys,
                                                                monkeypatch):
    from agentsparse import cli

    root, sim, card = _two_revision_cycles(tmp_path)
    # the pairing itself (no revisions told) pairs them: the point is the same
    assert len(results.fidelity(results.load(root), "cycles", "sim_rtl", "fpga")) == 1
    _, _, audit = build(root)
    section = audit.split("Tier fidelity in this study", 1)[1].split("\n## ", 1)[0]
    rows = [ln for ln in section.splitlines() if ln.startswith("| cycles")]
    assert rows == []  # no ratio
    assert "1 design point(s) measured at two tiers are not paired" in section  # but said
    monkeypatch.chdir(tmp_path)
    # no pair: exit 1 (an empty answer is not a pass)
    assert cli.main(["-C", str(root), "results", "fidelity", "--metric", "cycles",
                     "--low", "sim_rtl", "--high", "fpga", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["n"] == 0


def test_tier_fidelity_still_pairs_one_revision_across_commits(tmp_path, capsys,
                                                               monkeypatch):
    from agentsparse import cli

    root = make_study(tmp_path)
    add(root, link="behaviour", tier="sim_rtl", metrics={"cycles": (100, "cycles")},
        tools={"verilator": "5.0"}, params={"K": 16, "clk_mhz": 300.0, **MEM})
    (root / "notes.md").write_text("prose\n")
    commit(root, "prose only")
    add(root, link="behaviour", tier="fpga", metrics={"cycles": (110, "cycles")},
        tools={"xrt": "2.16"}, params={"K": 16, "clk_mhz": 300.0})
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(root), "results", "fidelity", "--metric", "cycles",
                     "--low", "sim_rtl", "--high", "fpga", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 1


# -- 01 #9: declared tables ------------------------------------------------------------------


def test_a_declared_table_does_not_average_re_runs_and_checks_its_records(tmp_path):
    root = make_study(tmp_path)
    old = [add(root, link="accuracy", tier="eval", role="baseline", variant="dense",
               metrics={"ppl": 10.0 + k}, tools={"injector": "1"}, params={})
           for k in range(3)]
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '[[dossier.tables]]\ntitle = "ppl"\nmetrics = ["ppl"]\nrows = ["K"]\n'
        'link = "accuracy"\nreplicates = ["seed"]\n'))
    commit(root, "declare a table")
    b, page, audit = build(root)
    assert "mean of 3" not in audit and "mean of 3" not in page
    latest = old[-1]["id"]
    assert latest in b.shown
    assert "| **Baseline:** dense | 12" in page  # the latest run's number, not the mean 11


# -- bridge import: a baseline equal to its candidate is kept ----------------------------------


def test_a_baseline_with_its_candidates_numbers_is_not_a_duplicate():
    from agentsparse.bridge import evidence as br

    a = {"link": "behaviour", "tier": "fpga", "role": "candidate", "workload": "w",
         "params": {"K": 16}, "metrics": {"cycles": {"value": 100, "unit": "cycles"}},
         "artifacts": ["doc.json"]}
    assert br._same(a, dict(a))
    assert not br._same(a, {**a, "role": "baseline"})


# -- 01 #8: directive comments, config helpers -------------------------------------------------


def test_a_synthesis_directive_comment_is_code_and_a_note_is_not():
    a = "module m; assign y = x; endmodule\n"
    off = ("module m;\n// synopsys translate_off\nassign y = x;\n"
           "// synopsys translate_on\nendmodule\n")
    note = "module m; // a note\nassign y = x; endmodule\n"
    waiver = "module m; // verilator lint_off WIDTH\nassign y = x; endmodule\n"
    assert staleness.change_kind("hw/rtl/m.sv", a, off) is not None
    assert staleness.change_kind("hw/rtl/m.sv", a, note) is None
    assert staleness.change_kind("hw/rtl/m.sv", a, waiver) is None


def test_a_constant_of_config_py_the_model_imports_stales_its_records(tmp_path):
    root = make_study(tmp_path)
    rec = add(root, link="function", tier="model", metrics={"bit_exact": True},
              tools={"script": "model/my_unit.py"}, params={"K": 16})
    (root / "model" / "config.py").write_text("PARAMS = {'K': 16}\nSCALE = 999.0\n")
    commit(root, "the scale the model multiplies by")
    check = staleness.Checker(root, results.load(root))
    try:
        assert check.check(rec).stale
    finally:
        check.close()
    # a PARAMS default it does not run at describes another point: not stale (by design)
    root2 = make_study(tmp_path, "two")
    rec2 = add(root2, link="function", tier="model", metrics={"bit_exact": True},
               tools={"script": "model/my_unit.py"}, params={"K": 16})
    (root2 / "model" / "config.py").write_text("PARAMS = {'K': 16, 'D': 4}\nSCALE = 1.0\n")
    commit(root2, "a new parameter")
    check = staleness.Checker(root2, results.load(root2))
    try:
        assert not check.check(rec2).stale
    finally:
        check.close()


# -- 01 #9.2: a range over records some of which are stale says so -----------------------------


def test_an_answer_over_stale_and_fresh_points_says_how_many_may_be_stale(tmp_path):
    root = make_study(tmp_path)
    add(root, link="cost", tier="synth_fpga", metrics={"lut": 62923},
        tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0, "OLD": 1})
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = ~clk;\nendmodule\n")
    commit(root, "rewritten")
    add(root, link="cost", tier="synth_fpga", metrics={"lut": 106871},
        tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0})
    _, page, _ = build(root)
    q1 = next(ln for ln in page.splitlines() if ln.startswith("| Q1"))
    assert "over 2 points" in q1 and "1 of the 2 may be stale" in q1


def test_an_engine_run_from_a_dirty_unit_study_is_marked_dirty(tmp_path):
    # bridge.md: unit_study_dirty says the unit study's tree was modified when it ran
    root = make_study(tmp_path)
    rec = _engine_run(root, unit_matches_study="true", unit_study_dirty="true")
    rec_row = next(r for r in results.load(root) if r["id"] == rec["id"])
    assert rec_row["source"]["dirty"] is False  # the importing study's tree is clean
    b, _, _ = build(root)
    assert rec["id"] in b.shown and rec["id"] in b.dirty_ids


def test_an_evaluation_with_the_engine_in_the_loop_goes_stale_with_its_engine_run(tmp_path):
    root = make_study(tmp_path)
    doc = {"document_sha256": "e3" * 32}
    _engine_run(root, unit_matches_study="false: model/op_spa.py", **doc)
    acc = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.5},
              params={"K": 16, "engine": {"backend": "card"}},
              tools={"injector": "1", "engine_backend": "card", **doc})
    plain = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.4},
                params={"K": 16}, tools={"injector": "1", "document_sha256": "aa" * 32})
    check = staleness.Checker(root, results.load(root))
    try:
        assert check.check(acc).stale
        assert not check.check(plain).stale
    finally:
        check.close()


# -- tier fidelity and unverified card runs -----------------------------------------------------


def _fidelity_rows(audit: str) -> list[str]:
    section = audit.split("Tier fidelity in this study", 1)[1].split("\n## ", 1)[0]
    return [ln for ln in section.splitlines() if ln.startswith("| cycles")]


def test_tier_fidelity_pairs_one_old_design_measured_at_two_commits(tmp_path):
    # review item 1: the same hw/ at commits A and B is one revision, whatever came after
    root = make_study(tmp_path)
    sim = add(root, link="behaviour", tier="sim_rtl", metrics={"cycles": (100, "cycles")},
              tools={"verilator": "5.0"}, params={"K": 16, "clk_mhz": 300.0, **MEM})
    a = git(root, "rev-parse", "HEAD")
    (root / "notes.md").write_text("prose only\n")
    b_commit = commit(root, "prose")
    card = add(root, link="behaviour", tier="fpga", metrics={"cycles": (101, "cycles")},
               tools={"xrt": "2.16"}, params={"K": 16, "clk_mhz": 300.0})
    assert git(root, "rev-parse", f"{a}:hw") == git(root, "rev-parse", f"{b_commit}:hw")
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = !clk;\nendmodule\n")
    commit(root, "the RTL moves on")
    b, _, audit = build(root)
    assert sim["id"] in b.stale_ids and card["id"] in b.stale_ids  # both an old design
    rows = _fidelity_rows(audit)
    assert len(rows) == 1 and sim["id"][-6:] in rows[0] and card["id"][-6:] in rows[0]
    assert "not paired" not in audit


def _bad_card(root: Path, cycles: int = 900) -> dict:
    return add(root, link="behaviour", tier="fpga", role="candidate",
               metrics={"cycles": (cycles, "cycles")}, params={"K": 16, "clk_mhz": 300.0},
               tools={"backend": "card", "bitstream": "/x/wrong.xclbin", "xrt": "2.16",
                      "xclbin_sha256": "a" * 64, "card_xclbin_check": "MISMATCH",
                      "identity_verified": "false",
                      "identity_unverified": "the card held xclbin dead, not 1111"})


def test_an_unverified_card_run_answers_no_question_pairs_nothing_fills_no_table(tmp_path):
    # review item 2
    root = make_study(tmp_path)
    add(root, link="behaviour", tier="sim_rtl", role="candidate",
        metrics={"cycles": (500, "cycles")}, tools={"verilator": "5.0"},
        params={"K": 16, "clk_mhz": 300.0, **MEM})
    bad = _bad_card(root)
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '[[dossier.tables]]\ntitle = "cyc"\nmetrics = ["cycles"]\nrows = ["K"]\n'
        'link = "behaviour"\n'))
    commit(root, "a table")
    b, page, audit = build(root)
    short = bad["id"][-6:]
    q2 = next(ln for ln in page.splitlines() if ln.startswith("| Q2"))
    assert short not in q2 and "900" not in q2
    assert _fidelity_rows(audit) == []
    declared_audit = audit.split("Declared tables", 1)[1].split("\n## ", 1)[0]
    assert short not in declared_audit and short not in page.split("Health", 1)[0]
    assert all(r["id"] != bad["id"] for r in b.ok) and b.unverified


def test_an_engine_run_whose_commit_is_not_in_the_history_is_not_a_match(tmp_path):
    # review item 3
    root = make_study(tmp_path)
    run = _engine_run(root, unit_matches_study="true", unit_study_commit="deadbee")
    p = results.records_path(root)
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[0]["source"]["commit"] = "deadbee"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    b, page, _ = build(root)
    assert "matches this study: true" not in page
    assert run["id"] in b.unit_rechecked
    assert run["id"] not in (b.tradeoff.ids() if b.tradeoff else [])


def test_an_engine_in_the_loop_eval_with_an_untold_engine_run_is_stale(tmp_path):
    root = make_study(tmp_path)
    doc = {"document_sha256": "e3" * 32}
    _engine_run(root, unit_matches_study="unknown: no build.json", **doc)
    acc = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.5},
              params={"K": 16, "engine": {"backend": "card"}},
              tools={"injector": "1", "engine_backend": "card", **doc})
    check = staleness.Checker(root, results.load(root))
    try:
        assert check.check(acc).stale
    finally:
        check.close()


def test_an_engine_in_the_loop_eval_goes_stale_with_a_stale_engine_run(tmp_path):
    # survivor M29: the sibling says true, but the RTL it ran changed since
    root = make_study(tmp_path)
    doc = {"document_sha256": "e4" * 32}
    _engine_run(root, unit_matches_study="true", **doc)
    acc = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.5},
              params={"K": 16, "engine": {"backend": "card"}},
              tools={"injector": "1", "engine_backend": "card", **doc})
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        "module my_unit (input logic clk, output logic y);\n  assign y = ~clk;\nendmodule\n")
    commit(root, "the RTL moves on")
    check = staleness.Checker(root, results.load(root))
    try:
        assert check.check(acc).stale
    finally:
        check.close()


def test_prose_that_mentions_synthesis_is_a_comment():
    # review item 4
    a = "module m; assign y = x; endmodule\n"
    prose = "module m; // the synthesis result: 40 LUT\nassign y = x; endmodule\n"
    prose2 = "module m; /* see the pragma notes and verilator docs */\nassign y = x; endmodule\n"
    full = "module m; /* synthesis full_case */ assign y = x; endmodule\n"
    public = "module m; /*verilator public*/ assign y = x; endmodule\n"
    assert staleness.change_kind("hw/rtl/m.sv", a, prose) is None
    assert staleness.change_kind("hw/rtl/m.sv", a, prose2) is None
    assert staleness.change_kind("hw/rtl/m.sv", a, full) is not None
    assert staleness.change_kind("hw/rtl/m.sv", a, public) is not None


def test_audit_declared_tables_mark_and_check_their_records(tmp_path):
    # review item 5 and survivors M22, M23: the audit's declared table (no brief built)
    root = make_study(tmp_path)
    old = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.1},
              tools={"injector": "1", "script": "model/my_unit.py"}, params={"K": 8})
    dirty = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.2},
                tools={"injector": "1", "injector_dirty": "true"}, params={"K": 16})
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE * 2\n")
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '[[dossier.tables]]\ntitle = "ppl"\nmetrics = ["ppl"]\nrows = ["K"]\n'
        'link = "accuracy"\nmax_rows = 1\n'))
    commit(root, "the model changes; a table")
    b = report.Builder(root, lint=False)
    audit = doc_mod.markdown(b.build())
    assert old["id"] in b.stale_ids  # checked though the brief shows only one row
    table = audit.split("Declared tables", 1)[1].split("\n## ", 1)[0]
    row_old = next(ln for ln in table.splitlines() if old["id"][-6:] in ln)
    row_dirty = next(ln for ln in table.splitlines() if dirty["id"][-6:] in ln)
    assert "†" in row_old and "°" in row_dirty
    page = doc_mod.markdown(brief_mod.BriefBuilder(b).build())
    shown = next(ln for ln in page.splitlines() if old["id"][-6:] in ln
                 and ln.startswith("|"))  # the brief's declared row (it names its records)
    assert "†" in shown


def test_a_clean_record_wins_over_a_dirty_rerun_of_its_point(tmp_path):
    from agentsparse.dossier import declared

    spec = declared.TableSpec("ppl", ["ppl"], ["K"], link="accuracy")
    base = {"schema": 1, "study": "s", "visibility": "open", "unit": "u",
            "role": "candidate", "params": {"K": 8}, "harness": "none",
            "link": "accuracy", "tier": "eval", "estimated": False, "ok": True,
            "source": {"commit": "abc1234", "dirty": False}}
    clean = {**base, "id": "20261124T000000-aaaa01", "ts": "2026-11-24T00:00:00-0500",
             "metrics": {"ppl": {"value": 10.0, "unit": "1"}}, "tools": {}}
    dirty = {**base, "id": "20261124T000001-aaaa02", "ts": "2026-11-24T00:00:01-0500",
             "metrics": {"ppl": {"value": 11.0, "unit": "1"}},
             "tools": {"injector_dirty": "true"}}
    t = declared.build_table(spec, [clean, dirty])
    assert [r.ids for r in t.rows] == [[clean["id"]]]


def test_a_cost_record_that_missed_timing_is_not_ok_to_any_query(tmp_path):
    # review item 5: an asp fit record written before the fix (ok: true, WNS < 0)
    root = make_study(tmp_path)
    late = add(root, link="cost", tier="route_fpga", ok=True,
               metrics={"lut": 72180, "wns_ns": -0.019}, tools={"vivado": "2023.2"},
               params={"K": 16, "clk_mhz": 300.0})
    met = add(root, link="cost", tier="route_fpga", ok=True,
              metrics={"lut": 70000, "wns_ns": 0.0}, tools={"vivado": "2023.2"},
              params={"K": 32, "clk_mhz": 300.0})
    every = results.load(root)
    ids = {r["id"] for r in results.select(every, ok=True)}
    assert late["id"] not in ids and met["id"] in ids  # WNS 0 met timing
    assert late["id"] in {r["id"] for r in results.select(every, ok=False)}


def test_page_one_says_when_no_check_of_the_current_design_exists(tmp_path):
    root = make_study(tmp_path)
    add(root, link="cost", tier="synth_fpga", metrics={"lut": 900},
        tools={"vivado": "2023.2"}, params={"K": 16, "clk_mhz": 300.0})
    _engine_run(root, unit_matches_study="false: hw/rtl/my_unit.sv")
    _, page, _ = build(root)
    scope_line = next(ln for ln in page.splitlines() if ln.startswith("**Scope"))
    assert "no `fpga` or `sim_rtl` check of the current design" in scope_line


def test_a_fit_at_exactly_zero_slack_met_timing(tmp_path, monkeypatch):
    # survivor M9: WNS = 0 is timing met (a negative slack is "timing missed")
    from agentsparse.flow import fitcli

    root = make_study(tmp_path)
    (tmp_path / "w").mkdir()
    monkeypatch.setattr(fitcli, "unit_share", lambda *a, **k: {})
    res = {"verdict": {"routed": True, "wns_ns": 0.0, "clock_mhz": 300.0, "call": "routed",
                       "why": "x", "link_class": "edge"},
           "synth_utilization": {"lut": 1, "ff": 1, "dsp": 0, "bram_tiles": 0},
           "workdir": str(tmp_path / "w"), "top": "op_krnl", "region": "SLR0 region",
           "stage": "done", "uncertainty_ns": 0.3, "clk_mhz": 300.0}
    assert fitcli.record(root, res)["ok"] is True


def test_a_record_off_the_framework_pin_is_said(tmp_path):
    # survivor M24
    root = make_study(tmp_path)
    rec = add(root, link="cost", tier="synth_fpga", metrics={"lut": 900},
              tools={"vivado": "2023.2", "framework_pin": "abc1234",
                     "framework_off_pin": "def5678"},
              params={"K": 16, "clk_mhz": 300.0})
    b, page, audit = build(root)
    assert rec["id"] in b.off_pin_ids
    assert "made off the framework pin" in health(page)
    assert "a framework other than the one study.toml pins" in audit


def test_the_scope_line_never_cites_an_unverified_card_check(tmp_path):
    # survivor M25
    root = make_study(tmp_path)
    run = _engine_run(root, unit_matches_study="true", identity_verified="false",
                      identity_unverified="the card held xclbin dead")
    _, page, _ = build(root)
    scope_line = next((ln for ln in page.splitlines() if ln.startswith("**Scope")), "")
    assert run["id"][-6:] not in scope_line and "IDENTITY UNVERIFIED" not in scope_line


def test_config_py_constants_stale_only_the_records_whose_python_imports_it(tmp_path):
    # survivor M28: a script that does not import model.config is not stale
    root = make_study(tmp_path)
    (root / "model" / "other.py").write_text("def run(x):\n    return x + 1\n")
    commit(root, "another script")
    rec = add(root, link="function", tier="model", metrics={"bit_exact": True},
              tools={"script": "model/other.py"}, params={"K": 16}, unit="other")
    (root / "model" / "config.py").write_text("PARAMS = {'K': 16}\nSCALE = 999.0\n")
    commit(root, "a constant other.py does not read")
    check = staleness.Checker(root, results.load(root))
    try:
        assert not check.check(rec).stale
    finally:
        check.close()


def test_a_card_check_that_could_not_be_made_says_so_and_link_time_unknown_is_said(tmp_path):
    # review item 7 (01#3.2)
    x = _xclbin(tmp_path / "op_krnl.xclbin", "63db0ca9eb87001ed0e7ff796ce63763")
    _info(x, "63db0ca9-eb87-001e-d0e7-ff796ce63763")
    blind = card_identity.card_identity(x, loaded={"error": "sysfs unreadable"})
    assert blind["identity_verified"] == "false"
    timed = card_identity.card_identity(x, started="2026-11-24T10:00:00-05:00")
    assert timed["identity_verified"] == "true"  # no link_finished.txt: said, not failed
    assert timed["link_check"].startswith("not made")


def _formal(root: Path) -> dict:
    return add(root, link="function", tier="formal", metrics={"proven": True},
               tools={"sby": "0.40"}, params={"K": 16})


def test_stream_waivers_stale_a_simulation_s_function_records_not_its_behaviour(tmp_path):
    """[sim] stream_waivers choose which stream checkers a simulation binds (verify/
    portchk): what a function run checked changes, what a behaviour run measured (cycles,
    bytes) does not (mutant M-PY-4: the rule without its link clause)."""
    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '[sim]\nstream_waivers = [{ module = "my_unit", stream = "in", reason = "r" }]\n'))
    commit(root, "a waiver")
    fn = add(root, link="function", tier="sim_rtl", metrics={"bit_exact": True},
             tools={"verilator": "5.0"}, params={"K": 16})
    beh = add(root, link="behaviour", tier="sim_rtl", metrics={"cycles": (100, "cycles")},
              tools={"verilator": "5.0"}, params={"K": 16, "clk_mhz": 300.0, **MEM})
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'stream = "in"', 'stream = "out"'))
    commit(root, "another waiver")
    check = staleness.Checker(root, results.load(root))
    try:
        f = check.check(fn)
        assert f.stale and any("[sim] stream_waivers" in k for _, k in f.real), f.real
        assert not check.check(beh).stale, check.check(beh).real
    finally:
        check.close()


def test_a_formal_record_goes_stale_when_the_prove_clock_or_reset_changes(tmp_path):
    # review item 8
    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + '[prove]\nclock = "clk"\njobs = 2\n')
    commit(root, "prove budget")
    rec = _formal(root)
    (root / "study.toml").write_text((root / "study.toml").read_text().replace("jobs = 2",
                                                                               "jobs = 8"))
    commit(root, "more jobs")
    check = staleness.Checker(root, results.load(root))
    try:
        assert not check.check(rec).stale  # how many run at once proves nothing new
    finally:
        check.close()
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'clock = "clk"', 'clock = "aclk"'))
    commit(root, "another clock")
    check = staleness.Checker(root, results.load(root))
    try:
        f = check.check(rec)
        assert f.stale and any("[prove] clock" in k for _, k in f.real)
    finally:
        check.close()


def test_package_files_are_digested_once_per_checker(tmp_path, monkeypatch):
    # review item 9: the same lists, read once per file
    from agentsparse.results import pkgsrc

    root = make_study(tmp_path)
    used = {"harness/lib/rtl/asp_fifo.sv": "0" * 16}
    recs = []
    for k in range(3):
        r = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 9 + k},
                           tools={"vivado": "2023.2"}, params={"K": k, "clk_mhz": 300.0})
        r["source"]["package_sources"] = dict(used)
        results.append(root, r)
        recs.append(r)
    calls = []
    real = pkgsrc.digest
    monkeypatch.setattr(pkgsrc, "digest", lambda p: calls.append(p) or real(p))
    check = staleness.Checker(root, results.load(root))
    try:
        finds = [check.check(r).real for r in recs]
    finally:
        check.close()
    assert len(calls) == 1
    assert finds[0] == [("package harness/lib/rtl/asp_fifo.sv", "package source changed")]
    assert finds[0] == finds[1] == finds[2]


def test_a_record_only_a_declared_table_shows_is_checked_for_staleness(tmp_path):
    # survivor M22: the clean run a declared table prefers over a later dirty re-run of its
    # point is in no other table; it is still checked (and marked) in the audit
    root = make_study(tmp_path)
    clean = add(root, link="accuracy", tier="eval", metrics={"ppl": 10.1},
                tools={"injector": "1", "script": "model/my_unit.py"}, params={"K": 8})
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE * 2\n")
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '[[dossier.tables]]\ntitle = "ppl"\nmetrics = ["ppl"]\nrows = ["K"]\n'
        'link = "accuracy"\n'))
    commit(root, "the model changes; a table")
    add(root, link="accuracy", tier="eval", metrics={"ppl": 10.3},
        tools={"injector": "1", "script": "model/my_unit.py", "injector_dirty": "true"},
        params={"K": 8})
    b = report.Builder(root, lint=False)
    b.build()
    assert clean["id"] in b.shown and clean["id"] in b.stale_ids


# -- the design key ---------------------------------------------------------------------------


def _sim(root: Path, cyc: int) -> dict:
    return add(root, link="behaviour", tier="sim_rtl", metrics={"cycles": (cyc, "cycles")},
               tools={"verilator": "5.0"}, params={"K": 16, "clk_mhz": 300.0, **MEM})


def _card(root: Path, cyc: int) -> dict:
    return add(root, link="behaviour", tier="fpga", metrics={"cycles": (cyc, "cycles")},
               tools={"xrt": "2.16"}, params={"K": 16, "clk_mhz": 300.0})


def _rtl(root: Path, body: str) -> None:
    (root / "hw" / "rtl" / "my_unit.sv").write_text(
        f"module my_unit (input logic clk, output logic y);\n  assign y = {body};\nendmodule\n")


def _set_commit(root: Path, ids: set[str], c: str) -> None:
    p = results.records_path(root)
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    for r in rows:
        if r["id"] in ids:
            r["source"]["commit"] = c
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_records_whose_commits_are_not_in_the_history_pair_with_nothing(tmp_path):
    # second review item 1 (B1)
    root = make_study(tmp_path)
    s, c = _sim(root, 100), _card(root, 300)
    _set_commit(root, {s["id"]}, "deadbee")
    _set_commit(root, {c["id"]}, "badc0de")
    _, _, audit = build(root)
    assert _fidelity_rows(audit) == []


def test_a_record_stale_only_by_package_hdl_does_not_pair_with_a_later_card_run(tmp_path):
    # second review item 2 (B2): hw/ equals HEAD's, but the harness cell it used changed
    root = make_study(tmp_path)
    r = results.record(root, link="behaviour", tier="sim_rtl",
                       metrics={"cycles": (100, "cycles")}, tools={"verilator": "5.0"},
                       params={"K": 16, "clk_mhz": 300.0, **MEM})
    r["source"]["package_sources"] = {"harness/lib/rtl/asp_fifo.sv": "0" * 16}
    results.append(root, r)
    _card(root, 150)
    b, _, audit = build(root)
    assert r["id"] in b.stale_ids
    assert _fidelity_rows(audit) == []
    assert "not paired" in audit


def test_a_record_stale_only_by_a_package_property_file_pairs_with_a_card_run(tmp_path):
    """A package property or checker file (bound only as
    assertions) changed under a simulation: the record is stale as "checker changed",
    and it still pairs with a card run of the same hw/ (the check changed, not the
    design). Its counterpart with a package RTL file is the B2 test above."""
    props = "harness/lib/fv/asp_fifo_props.sv"
    root = make_study(tmp_path)
    r = results.record(root, link="behaviour", tier="sim_rtl",
                       metrics={"cycles": (100, "cycles")}, tools={"verilator": "5.0"},
                       params={"K": 16, "clk_mhz": 300.0, **MEM})
    r["source"]["package_sources"] = {props: "0" * 16}
    results.append(root, r)
    c = _card(root, 150)
    b, brief, audit = build(root)
    rows = _fidelity_rows(audit)
    assert len(rows) == 1 and r["id"][-6:] in rows[0] and c["id"][-6:] in rows[0], rows
    assert r["id"] in b.stale_ids
    assert b.stale_causes[r["id"]] == staleness.CAUSE_CHECKER
    check = staleness.Checker(root, results.load(root))
    try:
        assert check.check(r).real == [(f"checker {props}", "property or checker file changed")]
        assert staleness.revisions(check)(r) == staleness.CURRENT
    finally:
        check.close()
    assert "only because a property or checker file changed" in brief
    from agentsparse.verify import prove

    assert props in prove.checker_sources()  # bound by sim_sources, as assertions only
    assert "harness/lib/rtl/asp_fifo.sv" not in prove.checker_sources()


def test_a_change_to_property_files_only_keeps_one_design(tmp_path):
    # second review item 3, mutant D1 (B5): hw/fv is not the design
    root = make_study(tmp_path)
    (root / "hw" / "fv").mkdir()
    (root / "hw" / "fv" / "my_unit_props.sv").write_text("module p; endmodule\n")
    commit(root, "props")
    s = _sim(root, 100)
    (root / "hw" / "fv" / "my_unit_props.sv").write_text(
        "module p; initial assert (1); endmodule\n")
    commit(root, "props changed")
    c = _card(root, 101)
    _rtl(root, "~clk")
    commit(root, "the RTL moves on")
    _, _, audit = build(root)
    rows = _fidelity_rows(audit)
    assert len(rows) == 1 and s["id"][-6:] in rows[0] and c["id"][-6:] in rows[0]


def test_two_model_records_of_two_golden_models_are_two_designs(tmp_path):
    # mutant D2: model/ is part of the design of a model record
    root = make_study(tmp_path)
    a = add(root, link="function", tier="model", metrics={"bit_exact": True},
            tools={"script": "model/my_unit.py"}, params={"K": 16})
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE + 1\n")
    commit(root, "model v2")
    b_rec = add(root, link="function", tier="model", metrics={"bit_exact": True},
                tools={"script": "model/my_unit.py"}, params={"K": 16})
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE + 2\n")
    commit(root, "model v3")
    check = staleness.Checker(root, results.load(root))
    try:
        rev = staleness.revisions(check)
        assert check.check(a).stale and check.check(b_rec).stale
        assert rev(a) != rev(b_rec)
    finally:
        check.close()


def test_another_unit_and_an_unverified_card_run_pair_with_nothing(tmp_path):
    # mutant D4: fresh at HEAD, yet no revision of this design
    root = make_study(tmp_path)
    fresh = _sim(root, 100)
    other = _engine_run(root, unit_matches_study="false: hw/rtl/my_unit.sv")
    untold = _engine_run(root, unit_matches_study="unknown: no build.json")  # not stale
    bad = _bad_card(root)
    check = staleness.Checker(root, results.load(root))
    try:
        rev = staleness.revisions(check)
        assert rev(fresh) == staleness.CURRENT and not check.check(untold).stale
        assert len({rev(fresh), rev(other), rev(untold), rev(bad)}) == 4
    finally:
        check.close()


def test_the_design_digest_names_the_paths_of_its_files(tmp_path):
    # mutant D5: the same blob moved to another path is another design
    root = make_study(tmp_path)
    a = git(root, "rev-parse", "HEAD")
    (root / "hw" / "rtl" / "sub").mkdir()
    git(root, "mv", "hw/rtl/my_unit.sv", "hw/rtl/sub/my_unit.sv")
    b_commit = commit(root, "moved")
    check = staleness.Checker(root, [])
    try:
        assert check.design(a) != check.design(b_commit)
        assert check.design(a) == check.design(a)
    finally:
        check.close()


def test_fidelity_reports_what_it_left_apart_in_one_call():
    # second review item 4: the unpaired points come from the same call
    def rec(i, tier, cyc, rev):
        return {"schema": 1, "id": f"20261124T00000{i}-aaaa0{i}",
                "ts": f"2026-11-24T00:00:0{i}-0500", "study": "s", "visibility": "open",
                "unit": "u", "role": "candidate", "params": {"K": 1}, "harness": "none",
                "link": "behaviour", "tier": tier, "estimated": False, "ok": True,
                "metrics": {"cycles": {"value": cyc, "unit": "cycles"}}, "tools": {},
                "source": {"commit": rev}}
    rows = [rec(1, "sim_rtl", 100, "a"), rec(2, "fpga", 110, "b")]
    apart: list = []
    got = results.fidelity(rows, "cycles", "sim_rtl", "fpga",
                           revision=lambda r: r["source"]["commit"], apart=apart)
    assert got == [] and [(p["low_id"], p["high_id"]) for p in apart] == [
        (rows[0]["id"], rows[1]["id"])]


def test_one_checker_serves_the_whole_build(tmp_path, monkeypatch):
    # second review item 4: the fidelity section reuses the checker the rest of the build has
    made = []
    real = staleness.Checker.__init__

    def init(self, *a, **k):
        made.append(1)
        real(self, *a, **k)

    root, _, _ = _two_revision_cycles(tmp_path)
    monkeypatch.setattr(staleness.Checker, "__init__", init)
    b = report.Builder(root, lint=False)
    b.build()
    brief_mod.BriefBuilder(b).build()
    assert len(made) == 1 and b._check is None  # one, released at the end


def test_the_audit_pack_reads_a_timing_miss_as_failed(tmp_path, capsys, monkeypatch):
    # second review item 5: one ok rule
    from agentsparse import cli

    root = make_study(tmp_path)
    late = add(root, link="cost", tier="synth_fpga", ok=True,
               metrics={"lut": 72180, "wns_ns": -0.019}, tools={"vivado": "2023.2"},
               params={"K": 16, "clk_mhz": 300.0})
    (root / "decisions.md").write_text(f"# Decisions\n\n`{late['id']}` missed timing.\n")
    commit(root, "cite the timing miss: a negative result, shown marked on Page 1")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(root), "results", "audit-pack", "--json"]) == 0
    pack = json.loads(capsys.readouterr().out)
    assert late["id"] in {r["id"] for r in pack["failed_records"]}
    page1 = [r for r in pack["page1_records"] if r["id"] == late["id"]]
    assert page1 and page1[0]["ok"] is False
    assert pack["counts"]["ok_active_records"] == 0


def test_a_stale_input_outside_the_design_keeps_two_records_of_one_design_apart(tmp_path):
    # a mutation survivor: same hw/ at both commits, but the sim also used package HDL changed since
    root = make_study(tmp_path)
    r = results.record(root, link="behaviour", tier="sim_rtl",
                       metrics={"cycles": (100, "cycles")}, tools={"verilator": "5.0"},
                       params={"K": 16, "clk_mhz": 300.0, **MEM})
    r["source"]["package_sources"] = {"harness/lib/rtl/asp_fifo.sv": "0" * 16}
    results.append(root, r)
    (root / "notes.md").write_text("prose\n")
    commit(root, "prose")
    _card(root, 101)
    _rtl(root, "~clk")
    commit(root, "the RTL moves on")
    _, _, audit = build(root)
    assert _fidelity_rows(audit) == []


def test_a_card_run_stale_only_by_the_golden_model_pairs_with_the_current_simulation(tmp_path):
    # the live pattern of the second review: each tier consumes its own study Python (the
    # card run all of model/, a simulation its testbench); a change there is not the design
    root = make_study(tmp_path)
    c = _card(root, 101)
    (root / "model" / "my_unit.py").write_text(
        "from model.config import SCALE\n\n\ndef run(x):\n    return x * SCALE * 3\n")
    commit(root, "the golden model changes, the RTL does not")
    s = _sim(root, 100)
    b, _, audit = build(root)
    assert c["id"] in b.stale_ids and s["id"] not in b.stale_ids
    rows = _fidelity_rows(audit)
    assert len(rows) == 1 and s["id"][-6:] in rows[0] and c["id"][-6:] in rows[0]
