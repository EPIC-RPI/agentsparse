"""The library catalogue and `asp lib`, offline: every data sheet loads with its required
fields, its ports and parameters are the ones in the source, a vendored sheet points at a
pinned file, `find` ranks, `snippet` names every port; and the plumbing a study relies on:
yosys reads a design with a vendored cell through slang, directory lint skips the vendored
tree, a Bench driver refuses to start off its clock grid."""

import json
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.flow.tb import Bench
from agentsparse.harness import lib
from agentsparse.harness.lib import catalogue, vendor
from agentsparse.hwtools.synth import yosys_reads

REQUIRED = ("name", "kind", "category", "function", "keywords", "source", "origin",
            "handshake", "latency", "reset", "parameters", "ports", "tested", "measured")


@pytest.mark.parametrize("name", catalogue.names())
def test_sheet_is_complete_and_matches_source(name):
    s = catalogue.load(name)
    assert all(k in s for k in REQUIRED), [k for k in REQUIRED if k not in s]
    got = catalogue.extract(name)
    assert [p["name"] for p in s["ports"]] == [p["name"] for p in got["ports"]]
    assert [p["name"] for p in s["parameters"]] == [p["name"] for p in got["parameters"]]
    if s["kind"] == "vendored":
        repo = s["source"]["file"].split("/")[1]
        rel = s["source"]["file"].split("/", 2)[2]
        assert rel in vendor.load_pin()["repos"][repo]["files"]
        assert s["source"]["license"] == vendor.load_pin()["repos"][repo]["license"]
    snip = catalogue.snippet(name)
    assert all(f".{p['name']}" in snip for p in s["ports"])


@pytest.mark.parametrize("name", catalogue.names())
def test_every_sheet_says_where_the_cell_comes_from(name):
    """Provenance (clear about what comes from where):
    ours under the repository's licence with its file in rtl/, or vendored unmodified
    with the repository, tag, commit and licence of the pin the files are checked
    against."""
    s = catalogue.load(name)
    o = s["origin"]
    assert o["by"] in catalogue.ORIGIN_BY
    if o["by"] == "ours":
        assert s["kind"] == "own" and o["license"] == "Apache-2.0"
        assert (lib.RTL_DIR.parent / s["source"]["file"]).is_file()
        assert set(o) <= {"by", "license", "based_on"}
    else:
        assert s["kind"] == "vendored"
        pin = vendor.load_pin()["repos"][s["source"]["file"].split("/")[1]]
        assert pin["url"].removesuffix(".git") == o["repo"] == s["source"]["repo"]
        assert (o["tag"], o["commit"], o["license"]) == (pin["tag"], pin["commit"],
                                                         pin["license"])
        assert o["modified"] is False and o["credit"]
    assert "MISSING" not in catalogue.origin(s) + catalogue.origin_short(s)


def test_lib_list_and_show_print_the_origin(capsys):
    assert cli.main(["lib", "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(catalogue.names())
    shorts = {s["name"]: catalogue.origin_short(s) for s in catalogue.all_sheets()}
    assert all(line.split()[1] == shorts[line.split()[0]].split()[0] for line in lines)
    assert any("coreyhahn/fable5_llm@5da450c MIT" in line for line in lines)
    assert cli.main(["lib", "show", "fx_silu"]) == 0
    out = capsys.readouterr().out
    assert ("origin: vendored, unmodified, from https://github.com/coreyhahn/fable5_llm at "
            "commit 5da450c (no tag upstream) under MIT") in out
    assert cli.main(["lib", "show", "asp_silu"]) == 0
    assert "origin: ours (Apache-2.0); the method of the vendored fx_silu" in (
        capsys.readouterr().out)


def test_library_doc_carries_the_table_of_origins():
    """docs/library.md holds catalogue.origin_table() as it is now (regenerate the table
    there after adding a cell)."""
    doc = (Path(__file__).parents[1] / "docs" / "library.md").read_text()
    assert catalogue.origin_table() in doc


def test_catalogue_covers_the_own_modules_and_the_adopted_cells():
    names = set(catalogue.names())
    assert set(lib.OWN_MODULES) <= names
    assert {"spill_register", "stream_fifo", "rr_arb_tree", "cdc_fifo_gray", "axi_cut",
            "axi_dw_converter", "axi_lite_regs", "fx_recip", "fx_rsqrt", "fx_silu"} <= names


def test_find_ranks_and_cli_runs(capsys):
    hits = catalogue.find(["skid", "timing"])
    assert hits[0][1]["name"] == "spill_register"
    assert cli.main(["lib", "find", "arbiter"]) == 0
    assert "stream_arbiter" in capsys.readouterr().out
    assert cli.main(["lib", "show", "no_such_module"]) == 2
    assert cli.main(["lib", "snippet", "asp_mac_lanes", "--set", "N=40"]) == 0
    assert ".N    (40)" in capsys.readouterr().out
    assert cli.main(["lib", "verify"]) == 0


def test_yosys_reads_vendored_designs_through_slang(tmp_path):
    own = yosys_reads([lib.SOURCES["asp_fifo"]], "asp_fifo")
    assert own.startswith("read_verilog -sv")
    srcs = lib.with_library([lib.TB_DIR / "third_party" / "rtl" / "tbw_spill_register.sv"])
    vend = yosys_reads(srcs, "tbw_spill_register")
    assert vend.startswith("read_slang") and "--top tbw_spill_register" in vend
    assert str(lib.VENDOR_INCLUDE_DIRS[0]) in vend


def test_directory_lint_skips_the_vendored_tree():
    from agentsparse.lint import core

    svs, _, _, _ = core._expand([lib.RTL_DIR.parent])
    assert svs and not any(lib.is_vendored(p) for p in svs)


class _Sig:
    def __init__(self, v):
        self.value = v


class _Dut:
    clk = _Sig(1)
    rst_n = _Sig(1)


def test_bench_driver_refuses_to_start_while_the_clock_is_high():
    bench = Bench(_Dut(), protocol=False)
    with pytest.raises(RuntimeError, match="clock is high"):
        bench._check_grid("send")  # send() and receive() call it first
    _Dut.clk.value = 0
    bench._check_grid("send")
    assert json.loads(json.dumps(catalogue.load("asp_rom")))["kind"] == "own"


# ── what a data sheet's numbers describe ──────────────────────────────────────────────


def _entries(name):
    """(label, entry, bench) for every measured entry and the mutation record."""
    s = catalogue.load(name)
    out = [(f"measured[{k}] {m['tool']} {json.dumps(m['point'])}", m, False)
           for k, m in enumerate(s.get("measured", []))]
    if s.get("mutation"):
        out.append((f"mutation {json.dumps(s['mutation']['point'])}", s["mutation"], True))
    return out


def entry_problems(name, label, e, bench):
    """What is wrong with one entry's marks against its sources and method now."""
    from agentsparse.harness.lib import measure

    design = measure.design_reason(name, e, bench=bench)
    method = None if bench else measure.method_reason(name, e)
    fix = (measure.remeasure_command(name, e) if not bench else
           f"python -m agentsparse.harness.lib.mutate_rerun {name} '<what changed>' "
           "(the sheet's own point; written only when counts and survivors are the same, "
           "hand-written fields kept; else measure afresh with --write)")
    exception = (". Only where no tool here can (a vendor tool, no slot), mark it "
                 "(catalogue.mark_stale, kind {}); each count is capped")
    problems = []
    if design and not e.get("stale"):
        problems.append(f"{label}: {design}. Re-measure it: {fix}"
                        + (" (a mutation record's digest is over the files' bytes: an edit "
                           "to a comment changes it too)" if bench else "")
                        + exception.format("'stale'"))
    elif method and not (e.get("method_changed") or e.get("stale")):
        problems.append(f"{label}: {method}. Re-measure it: {fix}"
                        + exception.format("'method_changed'"))
    if e.get("stale") and not design:
        problems.append(
            f"{label}: marked stale but its sources are the ones it measured"
            + (f" and only the method differs ({method}): change the mark's kind to "
               "method_changed (catalogue.mark_stale(..., kind='method_changed'))"
               if method else ": it is current, drop the mark"))
    if e.get("method_changed") and not method:
        problems.append(f"{label}: marked method_changed but today's code measured it: "
                        "drop the mark")
    if not bench and e.get("design", {}).get("params") is not None:
        assert e["design"]["params"] == measure.effective_params(name, e["point"]), label
    return problems


@pytest.mark.parametrize("name", catalogue.names())
def test_every_entry_describes_the_sources_as_they_are(name):
    """Every cost entry and mutation record names the design it measured (a digest of its
    sources, the effective parameters, the tool's version and the code that measured it)
    and that design is the one on disk now; an entry of a changed design is re-measured
    (``measure --write`` replaces it) or marked ``stale`` with the reason, one measured
    by older wrapper code is re-measured or marked ``method_changed``; never kept looking
    current beside fresh ones, and never marked with the wrong kind."""
    problems = [p for label, e, bench in _entries(name)
                for p in entry_problems(name, label, e, bench)]
    assert not problems, "\n".join(problems)


def test_a_stale_mark_must_be_of_the_right_kind():
    """A ``stale`` mark on an entry whose sources match again, with only the method
    changed, fails and says to change the kind; an entry that is both kinds
    passes with its ``stale`` mark; a ``stale`` mark on a current entry fails."""
    e = next(m for m in catalogue.load("asp_fifo")["measured"] if m["tool"] == "yosys")
    older = {**e, "design": {**e["design"], "method_sha256": "1" * 64}, "stale": "old RTL"}
    got = entry_problems("asp_fifo", "x", older, False)
    assert len(got) == 1 and "change the mark's kind to method_changed" in got[0], got
    both = {**older, "design": {**older["design"], "sources_sha256": "0" * 64}}
    assert entry_problems("asp_fifo", "x", both, False) == []
    assert "drop the mark" in entry_problems("asp_fifo", "x", {**e, "stale": "x"}, False)[0]


@pytest.mark.parametrize("name", catalogue.names())
def test_one_entry_per_effective_point_tool_and_wrapping(name):
    """``{DSP: 1}`` and ``{DSP: 1, PIPE: 0}`` are one design when PIPE defaults to 0: a
    sheet holds one entry for it per tool (the asp_mac_lanes sheet held two Vivado FF
    counts, 2570 and 3875, for one design)."""
    from agentsparse.harness.lib import measure

    keys = [measure.entry_key(name, m) for m in catalogue.load(name).get("measured", [])]
    assert len(keys) == len(set(keys)), [k for k in keys if keys.count(k) > 1]


def _sheet_copy(tmp_path, monkeypatch, name):
    cat = tmp_path / "catalogue"
    cat.mkdir()
    (cat / f"{name}.json").write_text((catalogue.CATALOGUE / f"{name}.json").read_text())
    monkeypatch.setattr(catalogue, "CATALOGUE", cat)
    return cat / f"{name}.json"


def test_write_replaces_an_entry_of_the_same_effective_point(tmp_path, monkeypatch):
    from agentsparse.harness.lib import measure

    path = _sheet_copy(tmp_path, monkeypatch, "asp_mac_lanes")
    point = {"N": 40, "AW": 8, "BW": 8, "ACC_W": 32, "DSP": 1}
    sheet = json.loads(path.read_text())
    sheet["measured"] = [{"point": {**point, "PIPE": 0}, "tool": "yosys", "lut": 1},
                         {"point": point, "tool": "vivado", "lut": 2},
                         {"point": point, "tool": "yosys", "lut": 3, "wrapped": "x"}]
    path.write_text(json.dumps(sheet))
    new = {"ok": True, "lut": 4, "design": measure.identity("asp_mac_lanes", point, "yosys",
                                                            "v")}
    measure.write({"module": "asp_mac_lanes", "point": {**point, "DSP": "1'b1"},
                   "results": {"yosys": new}})
    got = json.loads(path.read_text())["measured"]
    # the unwrapped yosys entry of the same design is replaced; Vivado's and the wrapped
    # one are other entries
    assert sorted((m["tool"], m["lut"]) for m in got) == [("vivado", 2), ("yosys", 3),
                                                          ("yosys", 4)]


def test_the_digest_follows_the_design_not_its_comments():
    from agentsparse.harness.lib import measure

    a = {"rtl/m.sv": b"module m; // one\n  assign x = 1;\nendmodule\n"}
    comment = {"rtl/m.sv": b"// header rewritten\nmodule m;\n assign   x = 1; /* c */\n"
                           b"endmodule\n"}
    code = {"rtl/m.sv": b"module m; // one\n  assign x = 0;\nendmodule\n"}
    assert measure.digest(a) == measure.digest(comment) != measure.digest(code)
    # a mutation record names line numbers: there a comment line counts
    assert measure.digest(a, text_only=False) != measure.digest(comment, text_only=False)
    assert measure.digest({"x.hex": b"01\n"}) != measure.digest({"x.hex": b"01 \n"})
    # a tool directive is read by the tools: wrapping the array write of asp_fifo in
    # translate_off/on took yosys from 29 LUT to 11; it counts, a plain
    # comment beside it does not
    body = b"module m;\n  always_ff @(posedge c) q <= d;\nendmodule\n"
    off = body.replace(b"  always_ff", b"  // synthesis translate_off\n  always_ff").replace(
        b"endmodule", b"// synthesis translate_on\nendmodule")
    for directive in (off, body.replace(b"module m;", b"module m; /* pragma keep */")):
        assert measure.digest({"rtl/m.sv": directive}) != measure.digest({"rtl/m.sv": body})
    assert measure.digest({"rtl/m.sv": off}) == measure.digest(
        {"rtl/m.sv": off.replace(b"translate_off", b"translate_off  ").replace(
            b"module m;", b"module m; // a note")})


def test_show_marks_a_stale_entry(tmp_path, monkeypatch, capsys):
    from agentsparse.harness.lib import measure

    path = _sheet_copy(tmp_path, monkeypatch, "asp_fifo")
    sheet = json.loads(path.read_text())
    entry = {"point": {"WIDTH": 8, "DEPTH": 4}, "tool": "yosys", "lut": 7,
             "design": measure.identity("asp_fifo", {"WIDTH": 8, "DEPTH": 4}, "yosys", "v")}
    changed = {**entry, "lut": 8, "design": {**entry["design"], "sources_sha256": "0" * 64}}
    sheet["measured"] = [entry, changed]
    path.write_text(json.dumps(sheet))
    text = catalogue.show("asp_fifo")
    assert "lut 7" in text and "lut 7  (STALE" not in text
    assert "lut 8  (STALE: the sources it measured have changed since)" in text
    catalogue.mark_stale("asp_fifo", lambda m: m["lut"] == 8, "the RTL changed")
    assert "(STALE: the RTL changed)" in catalogue.show("asp_fifo")
    # the method kind: the same sources measured by older wrapper code, never silent
    older = {**entry, "lut": 9, "design": {**entry["design"], "method_sha256": "1" * 64}}
    sheet = json.loads(path.read_text())
    sheet["measured"] = [older]
    path.write_text(json.dumps(sheet))
    text = catalogue.show("asp_fifo")
    assert "lut 9  (measured by older tooling: the code that measured it" in text
    assert "re-measure: python -m agentsparse.harness.lib.measure asp_fifo" in text
    assert "STALE" not in text
    catalogue.mark_stale("asp_fifo", lambda m: True, {"since": "abc1234", "changed": [
        "synth.py (yosys_xilinx)"], "judged": "x", "remeasure": "cmd"}, kind="method_changed")
    assert ("(measured by older tooling: synth.py (yosys_xilinx) changed since commit "
            "abc1234; re-measure: cmd)") in catalogue.show("asp_fifo")
    with pytest.raises(ValueError):
        catalogue.mark_stale("asp_fifo", lambda m: True, "x", kind="other")
    # both kinds at once: the number is about other hardware, and that is what it shows
    both = {**older, "lut": 10, "design": {**older["design"], "sources_sha256": "0" * 64},
            "method_changed": {"since": "abc1234", "changed": ["x"], "remeasure": "cmd"}}
    sheet = json.loads(path.read_text())
    sheet["measured"] = [both]
    path.write_text(json.dumps(sheet))
    text = catalogue.show("asp_fifo")
    assert "lut 10  (STALE: the sources it measured have changed since)" in text
    assert "older tooling" not in text


def _header_latency(name):
    import re

    text = (lib.RTL_DIR / f"{name}.sv").read_text()
    m = re.search(r"^// Latency:(.*?)(?=^// \w[\w ]*:|^//\s*$|^[^/])", text, re.S | re.M)
    return " ".join(re.sub(r"^//", "", m.group(1), flags=re.M).split()) if m else None


@pytest.mark.parametrize("name", lib.OWN_MODULES)
def test_sheet_latency_is_the_header_latency(name):
    """``asp lib show`` prints the sheet's latency: it is the RTL header's Latency tag,
    word for word (asp_fifo's sheet read "0 cycles"; the header, walkthrough and golden
    say 1)."""
    head = _header_latency(name)
    assert head, f"rtl/{name}.sv has no Latency tag"
    assert " ".join(catalogue.load(name)["latency"].split()) == head


def _params_of(test, names):
    for mark in getattr(test, "pytestmark", []):
        if mark.name == "parametrize" and mark.args[0] == names:
            return list(mark.args[1])
    raise LookupError(names)


def bench_points() -> dict[str, list[tuple[dict, str]]]:
    """Every parameter point a library test runs, per module: (point, test file)."""
    import test_harness_sim as hs
    import test_lib_own as own
    import test_lib_rtl as rtl
    import test_lib_third_party as tp

    out: dict[str, list[tuple[dict, str]]] = {}
    for m, pts in own.POINTS.items():
        out.setdefault(own.ALIAS.get(m, m), []).extend((p, "tests/test_lib_own.py")
                                                       for p in pts)
    for cell, first, second in tp.POINTS:
        out.setdefault(cell, []).extend((p, "tests/test_lib_third_party.py")
                                        for p in (first, second))
    for top, p in _params_of(hs.test_library, ("top", "params")):
        out.setdefault(top, []).append((p, "tests/test_harness_sim.py"))
    for w in _params_of(hs.test_width_adapter_shapes, "widths"):
        out.setdefault("asp_width", []).append((w, "tests/test_harness_sim.py"))
    for i, o in _params_of(rtl.test_rewritten_asp_width_matches_the_reference, "widths"):
        out["asp_width"].append(({"IN_W": i, "OUT_W": o}, "tests/test_lib_rtl.py"))
    return out


@pytest.mark.parametrize("name", catalogue.names())
def test_tested_points_are_the_points_the_tests_run(name):
    """A sheet's ``tested`` list is what its tests run, both ways (the axi_lite_regs
    sheet listed RO 15 while the test runs RO 0x80FF)."""
    runs: dict[str, set[str]] = {}
    for p, f in bench_points().get(name, []):
        runs.setdefault(json.dumps(p, sort_keys=True), set()).add(f)
    tested = catalogue.load(name)["tested"]
    got = [json.dumps(t["point"], sort_keys=True) for t in tested]
    assert len(got) == len(set(got)) and set(got) == set(runs), (sorted(set(got) - set(runs)),
                                                                 sorted(set(runs) - set(got)))
    for t, key in zip(tested, got, strict=True):
        assert t["test"].split()[0] in runs[key], t


# The marks on the sheets today (the two kinds of mark: 2026-11-25).
# A mark keeps a number visible with its reason; it is no way to keep an entry: each
# count may only go down, and raising a limit is an explicit edit a reviewer sees.
# Re-measure, then lower it.
# - design kind (``stale``: the number is about other hardware): 9 on 2026-11-25, the
#   eight Vivado/ASAP7 entries of asp_burst_cut and asp_mac_lanes measured on older RTL,
#   and asp_rom's mutation record (what it ran is unknown, mutate_lib cannot re-run it);
# - method kind (``method_changed``: these sources, measured by older wrapper code): 113,
#   every other Vivado and ASAP7 entry.
STALE_LIMIT = 9
METHOD_CHANGED_LIMIT = 113


def test_marks_only_go_down(capsys):
    stale = [(n, label) for n in catalogue.names() for label, m, _ in _entries(n)
             if m.get("stale")]
    older = [(n, label) for n in catalogue.names() for label, m, _ in _entries(n)
             if m.get("method_changed") and not m.get("stale")]
    with capsys.disabled():
        print(f"\ndata-sheet entries: {len(stale)} stale (limit {STALE_LIMIT}), "
              f"{len(older)} measured by older tooling (limit {METHOD_CHANGED_LIMIT})")
    for kind, marked, limit in (("stale", stale, STALE_LIMIT),
                                ("method_changed", older, METHOD_CHANGED_LIMIT)):
        assert len(marked) <= limit, (
            f"{len(marked)} entries marked {kind}, above the limit of {limit}: re-measure "
            "them (the command is in each mark); a mark is for an entry no tool here can "
            "re-measure, and raising the limit needs a reason in the commit: "
            + "; ".join(" ".join(m) for m in marked))


def test_design_files_hold_the_includes_and_the_named_files():
    """The closure the digest covers, checked against what the files say (not against a
    recorded digest): a fixture's vendored cell and the headers it includes, directly
    and through another header; a ROM file a parameter names; for a mutation record the
    bench, the golden model, the property file and the bench helpers."""
    from agentsparse.harness.lib import measure

    regs = measure.design_files("axi_lite_regs", {})
    names = {measure._rel(p) for p in regs}
    assert {"tb/third_party/rtl/tbw_axi_lite_regs.sv", "third_party/axi/src/axi_lite_regs.sv",
            "third_party/axi/include/axi/typedef.svh",  # the fixture's include
            "third_party/common_cells/include/common_cells/registers.svh",  # the cell's
            "third_party/common_cells/include/common_cells/assertions.svh",  # via registers
            } <= names, sorted(names)
    rom = "lib:third_party/fable5_llm/rtl/roms/recip_rom.hex"
    fx = {measure._rel(p) for p in measure.design_files("asp_fx_stream", {"ROM_FILE": rom})}
    assert "third_party/fable5_llm/rtl/roms/recip_rom.hex" in fx
    assert "third_party/fable5_llm/rtl/roms/rsqrt_rom.hex" not in fx
    mac = {measure._rel(p) for p in measure.design_files("asp_mac_lanes", {}, bench=True)}
    assert {"rtl/asp_mac_lanes.sv", "tb/asp_mac_lanes/test_asp_mac_lanes.py",
            "model/asp_mac_lanes.py", "fv/asp_mac_lanes_props.sv",
            "agentsparse/verify/props/asp_stream_in_chk.sv", "agentsparse/flow/tb.py"} <= mac
    assert "fv/asp_mac_lanes_props.sv" not in {
        measure._rel(p) for p in measure.design_files("asp_mac_lanes", {})}


def test_the_seeded_rom_point_is_the_tests_draw_and_its_contents_count():
    """The asp_rom point names the benches' seeded draw: measure rebuilds the same words
    (tests/test_lib_own.py rom_contents), the digest holds them, and the re-measure
    command is one the CLI takes."""
    import shlex

    import test_lib_own

    from agentsparse.harness.lib import measure

    p = {"AW": 9, "DW": 13, "SEED": 3}
    assert measure.seeded_contents(9, 13, 3) == test_lib_own.rom_contents(p)
    entry = next(m for m in catalogue.load("asp_rom")["measured"] if m["tool"] == "yosys")
    point = entry["point"]
    assert measure.SEEDED.match(point["INIT"])
    lit = measure.resolve_point("asp_rom", point)["INIT"]
    assert lit.startswith("6656'h") and "seed" not in lit
    other = {**point, "INIT": point["INIT"].replace("seed 3", "seed 4")}
    assert measure.sources_digest("asp_rom", point) != measure.sources_digest("asp_rom", other)
    cmd = shlex.split(measure.remeasure_command("asp_rom", entry))
    sets = dict(a.split("=", 1) for a in cmd[cmd.index("--set") + 1::2] if "=" in a)
    assert sets["INIT"] == point["INIT"] and cmd[2] == "agentsparse.harness.lib.measure"


def test_the_method_digest_follows_the_wrapper_code_not_its_docstrings():
    """How a number was measured is part of its identity: a change to the
    code that runs the tool or reads its reports, or to the Tcl, changes the method
    digest; a docstring or comment does not; code the wrapper does not reach does not."""
    from agentsparse.harness.lib import measure

    files = {}
    for rel in ("agentsparse/hwtools/synth.py", "agentsparse/hwtools/vivado.py",
                "agentsparse/hwtools/tcl/vivado_ooc.tcl", "agentsparse/harness/lib/measure.py"):
        files[rel] = measure._read_now(rel)
    base = measure.method_digest("yosys", read=files.get)
    assert base == measure.method_digest("yosys")
    synth = files["agentsparse/hwtools/synth.py"]
    edits = {
        "used helper": synth.replace("def bram_tiles(cells: dict[str, int])",
                                     "def bram_tiles(cells: dict[str, int], _x: int = 0)", 1),
        "entry": synth.replace('"bram_tiles": bram_tiles(cells),',
                               '"bram_tiles": 2 * bram_tiles(cells),', 1),
    }
    for what, text in edits.items():
        assert text != synth, what
        assert measure.method_digest("yosys", read={**files, "agentsparse/hwtools/synth.py":
                                                    text}.get) != base, what
    quiet = synth.replace('"""Block-RAM tiles', '"""Block RAM tiles', 1) + "\n# a note\n"
    unrelated = synth + "\n\ndef unrelated_helper():\n    return 1\n"
    for text in (quiet, unrelated):
        assert measure.method_digest("yosys", read={**files, "agentsparse/hwtools/synth.py":
                                                    text}.get) == base
    tcl = files["agentsparse/hwtools/tcl/vivado_ooc.tcl"] + "\nset_param x 1\n"
    vivado = measure.method_digest("vivado", read=files.get)
    assert measure.method_digest("vivado", read={**files, "agentsparse/hwtools/tcl/"
                                                 "vivado_ooc.tcl": tcl}.get) != vivado
    assert measure.method_digest("vivado", wrapped=True, read=files.get) != vivado


def test_an_entry_measured_by_other_code_is_stale():
    from agentsparse.harness.lib import measure

    e = next(m for m in catalogue.load("asp_fifo")["measured"] if m["tool"] == "yosys")
    assert measure.stale_reason("asp_fifo", e) is None
    other = {**e, "design": {**e["design"], "method_sha256": "0" * 64}}
    assert "the code that measured it" in measure.stale_reason("asp_fifo", other)
    none = {**e, "design": {k: v for k, v in e["design"].items() if k != "method_sha256"}}
    assert "no method digest" in measure.stale_reason("asp_fifo", none)


# a fixed source text and the sha256 of its method dump, the same under Python 3.11.15,
# 3.12.14 and 3.14.6 on one host
FIXED_SOURCE = ('def f(x):\n    """doc"""\n    return g(x) + K\n\n\ndef g(y):\n    return y\n\n\n'
                'K = 1\n')
FIXED_DIGEST = "9024ec69e76f33a4cc44a3445bfdf66ab1914d24dfdf2ba08e76578d21274eae"


def test_the_method_digest_does_not_depend_on_the_python_version():
    """The method digest hashes a dump of the AST that leaves out None and empty fields
    (``ast.dump`` differs on 3.11, 3.12 and 3.13), so a fixed text has one
    pinned digest on every version."""
    import hashlib

    from agentsparse.harness.lib import measure

    got = hashlib.sha256(measure._closure(FIXED_SOURCE, ("f",)).encode()).hexdigest()
    assert got == FIXED_DIGEST, got


def test_snippet_refuses_an_unknown_parameter_naming_the_valid_ones(capsys):
    # a cold-start user wrote DATA_W for asp_fifo's WIDTH: the snippet said .WIDTH(32)
    sheet = catalogue.load("asp_fifo")
    valid = [p["name"] for p in sheet["parameters"] if not p.get("local")]
    assert "WIDTH" in valid and "DATA_W" not in valid
    with pytest.raises(KeyError, match=r"DATA_W"):
        catalogue.snippet("asp_fifo", {"DATA_W": "16", "DEPTH": "4"})
    capsys.readouterr()
    assert cli.main(["lib", "snippet", "asp_fifo", "--set", "DATA_W=16",
                     "--set", "DEPTH=4"]) == 2
    out = capsys.readouterr().out
    assert "DATA_W" in out and all(name in out for name in valid), out
    assert "u_asp_fifo" not in out  # no instance printed
    # a known name still works
    assert ".DEPTH(4)" in catalogue.snippet("asp_fifo", {"DEPTH": "4"}).replace(" ", "")



def test_snippet_set_without_a_value_is_a_message_not_a_traceback(capsys):
    # --set DEPTH (no '=') ended in a ValueError traceback
    assert cli.main(["lib", "snippet", "asp_fifo", "--set", "DEPTH"]) == 2
    out = capsys.readouterr().out
    assert "--set expects NAME=VALUE, got 'DEPTH'" in out, out
    assert "u_asp_fifo" not in out


def test_measure_refuses_an_unknown_parameter_naming_the_valid_ones(capsys, tmp_path):
    # an unknown name ended in point_copy's ValueError traceback
    from agentsparse.harness.lib import measure

    sheet = catalogue.load("asp_fifo")
    valid = [p["name"] for p in sheet["parameters"] if not p.get("local")]
    assert measure.main(["asp_fifo", "--set", "DATA_W=16", "--workdir", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "asp_fifo: no parameter DATA_W" in out and all(n in out for n in valid), out
    assert measure.main(["asp_fifo", "--set", "DEPTH", "--workdir", str(tmp_path)]) == 2
    assert "--set expects NAME=VALUE, got 'DEPTH'" in capsys.readouterr().out
    assert measure.main(["no_such_module", "--workdir", str(tmp_path)]) == 2
    assert "no rtl/no_such_module.sv" in capsys.readouterr().out
