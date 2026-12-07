"""``asp doc``: connectivity from the elaborated netlist (a generate loop, a parameterised
width, a library FIFO), interface folding, reference resolution and ``--check``, the
private/public rule, and determinism (same commit -> byte-identical page)."""

from __future__ import annotations

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from agentsparse import cli, hwdoc
from agentsparse.browser import diagram, layout
from agentsparse.browser.page import PRIVATE_STAMP
from agentsparse.hwdoc import elab, interfaces, refs

HERE = Path(__file__).parent / "fixtures" / "hwdoc"
FIXTURE = HERE / "study"
NETLIST = HERE / "netlist.json"
YOSYS = elab.yosys_binary()
needs_yosys = pytest.mark.skipif(not YOSYS, reason="yosys not installed")


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _study(tmp_path: Path, *, git: bool = True, edit=None) -> Path:
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    if edit:
        edit(dst)
    if git:
        run = {"cwd": dst, "check": True, "capture_output": True}
        subprocess.run(["git", "init", "-q"], **run)
        subprocess.run(["git", "add", "-A"], **run)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm",
                        "fixture"], **run)
    return dst


def _design() -> elab.Design:
    return elab.from_json(json.loads(NETLIST.read_text()), "fx_top")


# ── connectivity from the netlist (no tool needed: the netlist is a fixture) ─────────────


def test_hierarchy_generate_loop_and_parameterised_width():
    d = _design()
    top = d.modules[d.top]
    lanes = [i for i in top.instances if i.module == "fx_lane"]
    assert sorted(i.name for i in lanes) == [f"g_lane[{k}].u_lane" for k in range(3)]
    assert all(i.params == {"WIDTH": 6} for i in lanes)
    lane = d.modules[lanes[0].key]
    assert lane.name == "fx_lane" and lane.port("in_data").width == 6
    assert d.order() == ["fx_top", "asp_fifo", "fx_lane"]
    assert d.parents("fx_lane") == [("fx_top", f"g_lane[{k}].u_lane") for k in range(3)]


def test_edges_registers_constants_and_unused_outputs():
    top = _design().modules[_design().top]
    fifo = next(i for i in top.instances if i.module == "asp_fifo")
    assert fifo.consts == {"pop_ready": "1"}
    assert fifo.unused == ["count"]
    reg = next(r for r in top.registers if r.name == "count_q")
    assert (reg.width, reg.count, reg.reset, reg.reset_kind) == (8, 1, "0", "sync")
    edges = {(e.src, e.dst): e for e in top.edges}
    for k in range(3):
        e = edges[(("inst:u_fifo", "pop_data"), (f"inst:g_lane[{k}].u_lane", "in_data"))]
        assert (e.width, e.kind) == (6, "wire")
        e = edges[((f"inst:g_lane[{k}].u_lane", "acc"), ("port:sums", "sums"))]
        assert (e.width, e.kind) == (6, "wire")  # each lane drives its slice of sums
    e = edges[(("inst:u_fifo", "pop_valid"), ("reg:count_q", "d"))]
    assert e.kind == "logic"  # count_q + pop_valid goes through an adder
    assert (("reg:count_q", "q"), ("port:count_out", "count_out")) in edges
    assert not any(e.src == e.dst for e in top.edges)


def test_library_fifo_is_a_memory_with_depth_and_width():
    d = _design()
    fifo = next(i for i in d.modules[d.top].instances if i.module == "asp_fifo")
    view = d.modules[fifo.key]
    assert diagram.is_library(view)
    assert diagram.memory_shape(view) == "4 × 6"


def _headers() -> dict:
    from agentsparse.lint import sv as lint_sv
    from agentsparse.lint.headers import as_record

    out = {}
    for f in sorted((FIXTURE / "hw" / "rtl").glob("*.sv")):
        parsed = lint_sv.load(f, f.name)
        out[parsed.modules[0].name] = as_record(parsed.header, parsed.modules[0].name,
                                                "module", f.name, 1)
    from agentsparse.harness import lib

    parsed = lint_sv.load(lib.SOURCES["asp_fifo"], "asp_fifo.sv")
    out["asp_fifo"] = as_record(parsed.header, "asp_fifo", "module", "asp_fifo.sv", 1)
    return out


def test_interface_group_folds_only_when_the_netlist_agrees():
    d = _design()
    dg = diagram.build(d, d.top, _headers())
    ids = {n.id for n in dg.nodes}
    # push_valid/push_ready/push_data all go to u_fifo's push group: one boundary node,
    # one two-way edge into one row of the FIFO.
    assert "port:g:push" in ids and "port:push_valid" not in ids
    push = [e for e in dg.edges if "port:g:push" in (e.src[0], e.dst[0])]
    assert len(push) == 1 and push[0].group and push[0].bidir
    fifo = dg.node("inst:u_fifo")
    assert fifo.kind == "libmem" and "4 × 6" in fifo.subtitle
    assert [r.port for r in fifo.rows if r.members] == ["g:push"]
    # pop_valid goes to three lanes and a register: never folded
    assert fifo.row("pop_valid") is not None
    assert "clk →" in dg.globals_note and "u_fifo" in dg.globals_note
    assert not any(e.src[1] in ("clk", "rst_n") for e in dg.edges)


def test_both_layouts_place_every_node_and_edge():
    d = _design()
    dg = diagram.build(d, d.top, _headers())
    engines = ["layered"] + (["dot"] if layout.dot_binary() else [])
    for engine in engines:
        pl = layout.place(dg, engine)
        assert set(pl.pos) == {n.id for n in dg.nodes}
        assert set(pl.paths) == {e.id for e in dg.edges}
        for n in dg.nodes:  # inside the canvas
            x, y = pl.pos[n.id]
            assert x >= 0 and x + n.w <= pl.width + 0.5 and 0 <= y <= pl.height


def test_diagram_legend_lists_the_glyphs_the_diagram_draws():
    """The filtered legend keeps an entry exactly when its glyph is drawn: the through-logic
    dash and the clock wedge are styled by page.css, so the test is on the SVG classes."""
    import re

    from agentsparse.browser import page, svg

    def legend(dg):
        text = svg.render(dg, layout.place(dg, "layered"), title="t")
        return text, re.findall(r"</svg>([^<]+)</span>", page._diagram_legend(text))

    d = _design()
    text, items = legend(diagram.build(d, d.top, _headers()))
    assert 'class="clk"' in text and re.search(r'class="edge[^"]*\blogic\b', text)
    assert 'class="stack"' in text  # the library FIFO is drawn as a memory stack
    assert {"through logic", "clocked", "register", "memory", "wire", "bus"} <= set(items)
    # The same module without its register, its FIFO, its clocked boxes and its
    # through-logic edges.
    dg = diagram.build(d, d.top, _headers())
    dg.nodes = [n for n in dg.nodes if n.kind not in ("reg", "mem", "libmem")]
    for n in dg.nodes:
        n.clocked = False
    keep = {n.id for n in dg.nodes}
    dg.edges = [e for e in dg.edges
                if e.kind == "wire" and e.src[0] in keep and e.dst[0] in keep]
    text, items = legend(dg)
    assert 'class="clk"' not in text and not re.search(r'class="edge[^"]*\blogic\b', text)
    assert "through logic" not in items and "clocked" not in items
    assert "register" not in items and "memory" not in items
    assert "bus" not in page._diagram_legend('<g class="node inst"><title>busy</title></g>')


def test_interfaces_tag_grammar():
    ports = ["req_valid", "req_ready", "req_addr", "m_arvalid", "m_araddr", "cfg_chunks",
             "start", "done", "sel_en", "sel_idx"]
    chk = interfaces.parse(
        ["req_valid/req_ready/req_addr (requests out", " tag 0)",  # lint split at ';'
         "m_ar* (AXI read address)", "control start/done (rows r*cfg_chunks + c)",
         "sel (sel_en, sel_idx)", "ghost_port out"], ports)
    names = {g.name: g.ports for g in chk.groups}
    assert names["req"] == ["req_valid", "req_ready", "req_addr"]
    assert names["m_ar*"] == ["m_arvalid", "m_araddr"]
    assert names["control"] == ["start", "done"]  # cfg_chunks only named in a note
    assert names["sel"] == ["sel_en", "sel_idx"]  # a note is all there is: it counts
    assert chk.unknown == ["ghost_port"]
    assert chk.unlisted == ["cfg_chunks"]


def test_interfaces_note_prose_is_not_read_as_port_names():
    ports = ["room", "grp_valid", "grp_ready", "sel_en", "sel_idx"]
    chk = interfaces.parse(["grp_valid/grp_ready (groups in)",
                            "room (free entries per buffer, from credit_bank)",
                            "sel (sel_en, sel_idx, sel_ghost)"], ports)
    assert {g.name: g.ports for g in chk.groups}["room"] == ["room"]
    assert chk.unknown == ["sel_ghost"]  # a note that is the port list is still checked


# ── the page from a study (needs yosys) ─────────────────────────────────────────────────


@needs_yosys
def test_elaboration_follows_the_parameter_point(tmp_path):
    root = _study(tmp_path, git=False)
    site = hwdoc.build_study(root, {"LANES": 2, "W": 5}, check_stale=False)
    top = site.modules["fx_top"].views[0][1]
    assert len([i for i in top.instances if i.module == "fx_lane"]) == 2
    assert site.modules["fx_lane"].views[0][1].port("in_data").width == 5
    assert (root / "hw" / "rtl" / "gen" / "params.svh").read_text() == (
        FIXTURE / "hw" / "rtl" / "gen" / "params.svh").read_text()  # committed one untouched


@needs_yosys
def test_references_resolve_or_are_reported(tmp_path):
    root = _study(tmp_path, git=False)
    site = hwdoc.build_study(root, check_stale=False)
    bad = sorted((p.where, p.text) for p in site.problems if p.text)
    assert bad == [("fx_top", "missing.sv:3"), ("fx_top", "no_such_signal")]
    html = site.modules["fx_top"].prose_html
    assert 'href="#src-fx_top-L20"' in html  # hw/rtl/fx_top.sv:20
    assert 'href="#gold-fx_top"' in html  # model/fx.py::top
    assert 'class="unresolved"' in html
    lane = site.modules["fx_lane"].prose_html
    assert "g_lane[0].u_lane" not in lane and "u_lane.acc" in lane
    assert 'class="unresolved"' not in lane


@needs_yosys
def test_check_exit_code(tmp_path, capsys):
    root = _study(tmp_path, git=False)
    assert cli.main(["-C", str(root), "doc", "--check", "--no-stale"]) == 1
    out = capsys.readouterr().out
    assert "no_such_signal" in out and not (root / "design.html").exists()
    # a cold-start user ran --waves --check and looked for the page: the line says so
    summary = [ln for ln in out.splitlines() if ln.startswith("asp doc --check:")][-1]
    assert "nothing written" in summary and "without --check" in summary, summary

    walk = root / "walkthrough.md"
    walk.write_text(walk.read_text().replace(
        "The ghost signal `no_such_signal` is not in the design, nor is `missing.sv:3`.\n",
        ""))
    assert cli.main(["-C", str(root), "doc", "--check", "--no-stale"]) == 0


@needs_yosys
def test_private_study_is_stamped_and_public_refused(tmp_path):
    def private(d: Path) -> None:
        p = d / "study.toml"
        p.write_text(p.read_text().replace('visibility = "open"', 'visibility = "private"'))

    root = _study(tmp_path, git=False, edit=private)
    with pytest.raises(hwdoc.DocError, match="private"):
        hwdoc.build_study(root, public=True, check_stale=False)
    page = hwdoc.render(hwdoc.build_study(root, check_stale=False))
    assert page.count(PRIVATE_STAMP) >= 1 + 3  # banner and every module
    assert cli.main(["-C", str(root), "doc", "--public"]) == 1


@needs_yosys
def test_private_record_in_open_study_is_private(tmp_path):
    def private_record(d: Path) -> None:
        p = d / "results" / "records.jsonl"
        p.write_text(p.read_text().replace('"visibility": "open"', '"visibility": "private"', 1))

    root = _study(tmp_path, git=False, edit=private_record)
    with pytest.raises(hwdoc.DocError):
        hwdoc.build_study(root, public=True, check_stale=False)


@needs_yosys
def test_same_commit_gives_byte_identical_page_and_dirty_is_marked(tmp_path):
    root = _study(tmp_path)
    a = hwdoc.write_study(root, "design.html").read_bytes()
    b = hwdoc.render(hwdoc.build_study(root, out=root / "design.html")).encode()
    assert a == b
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=root,
                            capture_output=True, text=True).stdout.strip()
    assert f"<code>{commit}</code>" in a.decode() and "uncommitted" not in a.decode()
    src = root / "hw" / "rtl" / "fx_lane.sv"
    src.write_text(src.read_text() + "\n")
    page = hwdoc.render(hwdoc.build_study(root, out=root / "design.html"))
    assert "uncommitted changes: hw/rtl/fx_lane.sv" in page


class _Strict(HTMLParser):
    VOID = {"meta", "br", "link", "img", "input", "hr", "col", "path", "polygon", "polyline",
            "rect", "circle", "line"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.ids: list[str] = []
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])
        if a.get("href"):
            self.hrefs.append(a["href"])
        for k in ("src", "href"):
            assert not str(a.get(k, "")).startswith(("http:", "https:", "//")), (tag, a)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        assert self.stack and self.stack[-1] == tag, (tag, self.stack[-5:])
        self.stack.pop()


@needs_yosys
def test_page_is_self_contained_and_links_resolve(tmp_path):
    root = _study(tmp_path, git=False)
    site = hwdoc.build_study(root, check_stale=False)
    page = hwdoc.render(site)
    p = _Strict()
    p.feed(page)
    assert not p.stack
    assert len(p.ids) == len(set(p.ids)), "duplicate ids"
    missing = sorted({h[1:] for h in p.hrefs if h.startswith("#")} - set(p.ids))
    assert missing == []
    # evidence: fx_lane has a hardware run of its own, fx_top does not
    assert site.modules["fx_lane"].evidence.tested_alone
    assert site.modules["fx_top"].evidence is not None
    assert not site.modules["fx_top"].evidence.tested_alone
    assert "not tested alone" in page
    assert "<svg" in page and "Block diagram of fx_top" in page


@needs_yosys
def test_loose_sources_outside_a_study(tmp_path, capsys):
    from agentsparse.harness import lib

    srcs = [FIXTURE / "hw/rtl/fx_top.sv", FIXTURE / "hw/rtl/fx_lane.sv",
            lib.SOURCES["asp_fifo"]]
    out = tmp_path / "doc.html"
    rc = cli.main(["doc", "--sources", *map(str, srcs), "--top", "fx_top", "-I",
                   str(FIXTURE / "hw/rtl/gen"), "--out", str(out)])
    assert rc == 0 and out.is_file()
    assert 'id="m-fx_lane"' in out.read_text()


def test_resolver_rules():
    res = refs.Resolver(modules={"m": "#m-m"},
                        names={"m": {"cnt_q": refs.Target("#src-m-L3", "register cnt_q of m"),
                                     "go": refs.Target("#src-m-L2", "signal go of m")}},
                        params={"K": refs.Target("", "parameter K")})
    probs: list[refs.Unresolved] = []
    assert refs.code_span("x", res, "m", "m", probs) == "<code>x</code>"  # one letter
    assert refs.code_span("logic", res, "m", "m", probs) == "<code>logic</code>"
    assert "#src-m-L3" in refs.code_span("cnt_q[3]", res, "m", "m", probs)
    base = refs.code_span("cnt", res, "m", "m", probs)
    assert "#src-m-L3" in base and "named without _q" in base
    assert refs.code_span("go / cnt_q", res, "m", "m", probs).count("<a ") == 2
    expr = refs.code_span("go && K > count", res, "m", "m", probs)
    assert 'class="expr"' in expr and "#src-m-L2" in expr  # `count` unresolved, silent
    assert probs == []
    refs.code_span("nothing_here", res, "m", "m", probs)
    refs.code_span("m.sv:3", res, "m", "m", probs)
    assert [p.text for p in probs] == ["nothing_here", "m.sv:3"]


def test_hls_study_reduced_page(tmp_path):
    root = tmp_path / "hls"
    (root / "hw" / "hls").mkdir(parents=True)
    (root / "model").mkdir()
    for f in (Path(__file__).parent / "fixtures" / "lint" / "good_hls").iterdir():
        shutil.copy(f, root / "hw" / "hls" / f.name)
    (root / "study.toml").write_text('[study]\nname = "h"\ntop = "sparsify_hls"\n'
                                     'flavor = "hls"\n')
    (root / "model" / "config.py").write_text('PARAMS = {"N": 8}\n')
    site = hwdoc.build_study(root, check_stale=False)
    assert site.flavor == "hls" and "gate_stage" in site.modules
    md = site.modules["gate_stage"]
    assert md.header["kind"] == "stage" and "gate_loop" in md.header["loops"]
    page = hwdoc.render(site)
    assert "HLS stage" in page and "no block diagram" in page


VCD = """$timescale 1ps $end
$scope module TOP $end
$var wire 1 ! clk $end
$scope module dut $end
$var wire 1 ! clk $end
$var wire 1 " in_valid $end
$var wire 1 # in_ready $end
$var wire 4 $ in_data $end
$var wire 1 % inner_q $end
$upscope $end
$upscope $end
$enddefinitions $end
#0
0!
0"
1#
b0000 $
#5
1!
#10
0!
1"
b1010 $
#15
1!
#20
0!
0"
#25
1!
#30
0!
#35
1!
"""


def test_waveform_reader_samples_before_each_rising_edge(tmp_path):
    from agentsparse.hwdoc import vcd

    path = tmp_path / "dump.vcd"
    path.write_text(VCD)
    tr = vcd.read(path, "dut", lambda p: p != "inner_q")
    assert set(tr.vars) == {"clk", "in_valid", "in_ready", "in_data"}  # not inner_q
    edges = vcd.rising_edges(tr)
    assert edges == [5, 15, 25, 35]
    valid = vcd.per_cycle(tr.changes[tr.vars["in_valid"][0]], edges)
    assert [vcd.value_at(valid, k) for k in range(4)] == ["0", "1", "0", "0"]
    assert vcd.value_at(vcd.per_cycle(tr.changes["$"], edges), 1) == "1010"
    assert vcd.read(path, "dut", max_changes=3).truncated


# ── second pass: control/data split, state machines, sidecars, dossier links ────────────

FSM_DIR = HERE / "fsm"
FSM_BY_HAND = [  # fx_fsm.sv, read by hand
    ("S_IDLE", "S_IDLE", "!go"), ("S_IDLE", "S_RUN", "go"),
    ("S_RUN", "S_RUN", "!last"), ("S_RUN", "S_DONE", "last"),
    ("S_DONE", "S_IDLE", "always"),
]


def _fsm_machines() -> dict:
    from agentsparse.browser import fsm

    return {"fx_fsm": [fsm.Machine("fx_fsm", "state_q", ["S_IDLE", "S_RUN", "S_DONE"],
                                   {"S_IDLE": "00", "S_RUN": "01", "S_DONE": "10"})]}


def test_state_machine_from_the_extracted_table():
    from agentsparse.browser import fsm

    machines = _fsm_machines()
    fsm.read_extracted(json.loads((FSM_DIR / "extracted.json").read_text()), machines)
    m = machines["fx_fsm"][0]
    assert m.derived and m.reset == "S_IDLE" and m.inputs == ["go", "last"]
    assert [(t.src, t.dst, t.condition) for t in m.transitions] == FSM_BY_HAND


def test_state_machine_refuses_a_mismatched_encoding():
    from agentsparse.browser import fsm

    machines = _fsm_machines()
    machines["fx_fsm"][0].codes = {"S_IDLE": "11", "S_RUN": "01", "S_DONE": "10"}
    fsm.read_extracted(json.loads((FSM_DIR / "extracted.json").read_text()), machines)
    m = machines["fx_fsm"][0]
    assert not m.derived and m.transitions == [] and "encodings" in m.why_not


@needs_yosys
def test_state_machines_derived_or_states_only(tmp_path):
    from agentsparse.browser import fsm

    srcs = [FSM_DIR / "fx_fsm.sv", FSM_DIR / "fx_tog.sv"]
    d = elab.elaborate(srcs, "fx_fsm", [], tmp_path)
    reg = next(r for r in d.modules[d.top].registers if r.name == "state_q")
    assert reg.states == {"00": "S_IDLE", "01": "S_RUN", "10": "S_DONE"}
    plain = _design().modules[_design().top].registers
    assert all(not r.states for r in plain)  # count_q is no state machine
    ms = fsm.derive(srcs, "fx_fsm", [], tmp_path, d)
    m = ms["fx_fsm"][0]
    assert m.derived
    assert [(t.src, t.dst, t.condition) for t in m.transitions] == FSM_BY_HAND
    tog = ms["fx_tog"][0]  # a one-bit state register: states only, and why
    assert not tog.derived and tog.transitions == [] and tog.states == ["P_EVEN", "P_ODD"]
    assert "one-bit" in tog.why_not


@needs_yosys
def test_control_edges_are_derived_and_counted(tmp_path):
    srcs = [FSM_DIR / "fx_fsm.sv", FSM_DIR / "fx_tog.sv"]
    d = elab.elaborate(srcs, "fx_fsm", [], tmp_path)
    dg = diagram.build(d, d.top, {})
    for e in dg.edges:  # every edge from the state register or a one-bit source is control
        src_is_state = e.src[0] == "reg:state_q"
        assert e.ctl == (src_is_state or (e.src_width or e.width) <= 1), e
    assert dg.control_count == len(dg.edges)  # a pure control module
    top = _design()
    fx = diagram.build(top, top.top, _headers())
    data = [e for e in fx.edges if not e.ctl]
    assert any(e.src == ("inst:u_fifo", "pop_data") for e in data)  # the 6-bit data path
    assert all(e.ctl for e in fx.edges if e.src == ("inst:u_fifo", "pop_valid"))
    dot, _ = layout.to_dot(fx)
    assert dot.count("minlen=0") == fx.control_count  # control never sets the ranks


def test_generate_scope_is_one_frame():
    d = _design()
    dg = diagram.build(d, d.top, _headers())
    assert dg.clusters == [("g_lane[0..2]", [f"inst:g_lane[{k}].u_lane" for k in range(3)])]
    if layout.dot_binary():
        pl = layout.place(dg, "dot")
        assert [c[0] for c in pl.clusters] == ["g_lane[0..2]"]


def test_cell_variant_records_map_through_the_sidecar(tmp_path):
    from agentsparse.browser import evidence

    root = tmp_path / "s"
    (root / "cells" / "gen").mkdir(parents=True)
    cell = 'op = "mul"\ntwin = "cells:numerical"\n'  # a sidecar: name, op, twin
    (root / "cells" / "gen" / "mul_k4.toml").write_text(
        f'name = "mul_k4"\n{cell}[params]\nK = 4\n')
    (root / "cells" / "gen" / "mul_k4.sv").write_text(
        "// GENERATED by model/cells.py from hw/rtl/mul.sv (K = 4); never edit by hand.\n")
    (root / "cells" / "gen" / "other.toml").write_text(
        f'name = "other"\n{cell}source = "Study x: hw/rtl/mul.sv with K as a parameter"\n')
    (root / "cells" / "gen" / "stray.toml").write_text(f'name = "stray"\n{cell}')
    # not sidecars: no op/twin, or under a build directory at any depth
    (root / "cells" / "gen" / "named.toml").write_text(
        'name = "named"\nsource = "hw/rtl/mul.sv"\n')
    (root / "cells" / "build").mkdir()
    (root / "cells" / "build" / "old.toml").write_text(
        f'name = "old"\n{cell}source = "hw/rtl/mul.sv"\n')
    al = evidence.sidecar_aliases(root, {"mul", "top"})
    assert al["mul_k4"][0] == "mul" and "K=4" in al["mul_k4"][1]
    assert al["other"][0] == "mul" and "stray" not in al
    assert "named" not in al and "old" not in al


@needs_yosys
def test_state_diagram_and_dossier_links_on_the_page(tmp_path):
    def add_fsm(d: Path) -> None:
        for f in ("fx_fsm.sv", "fx_tog.sv"):
            shutil.copy(FSM_DIR / f, d / "hw" / "rtl" / f)
        (d / "dossier.html").write_text("<html><body id='r-20261120T000001-aaaa01'></body>"
                                        "</html>")

    root = _study(tmp_path, git=False, edit=add_fsm)
    site = hwdoc.build_study(root, check_stale=False)
    md = site.modules["fx_fsm"]  # not instantiated by fx_top: elaborated on its own
    assert [m.register for m, _ in md.machines] == ["state_q"]
    page = hwdoc.render(site)
    assert 'class="blk fsm"' in page and "S_RUN" in page and "not derived" in page
    assert 'href="dossier.html#r-20261120T000001-aaaa01"' in page
    assert 'href="dossier.html#tradeoff"' in page  # the numbers' page, from the overview


def test_unnamed_control_inputs_are_written_as_expressions():
    from agentsparse.browser import fsm

    assert fsm._expr("logic_and", ["last_chunk", "last_row"]) == "(last_chunk && last_row)"
    assert fsm._expr("logic_not", ["drain_q"]) == "!drain_q"
    assert fsm._negate("!drain_q") == "drain_q"
    assert fsm._negate("(a && b)") == "!(a && b)"
    assert fsm._expr("shiftx", ["a", "b"]) == "shiftx(a, b)"  # unknown cells keep their name


# ── orthogonal routing ──────────────────────────────────────────────────────────────────


def _segments(pts):
    return list(zip(pts, pts[1:], strict=False))


def test_router_draws_schematic_connections():
    from agentsparse.browser import route

    d = _design()
    dg = diagram.build(d, d.top, _headers())
    pl = layout.place(dg, "layered")  # no Graphviz needed; dot is checked below
    assert pl.ortho
    nodes = {n.id: n for n in dg.nodes}
    for e in dg.edges:
        pts = pl.paths[e.id]
        for a, b in _segments(pts):  # horizontal and vertical segments only
            assert a[0] == b[0] or a[1] == b[1], (e.id, pts)
        # leaves its source port and enters its target port horizontally, at the port
        sx, sy = pl.pos[e.src[0]]
        ox, oy, side = nodes[e.src[0]].anchor(e.src[1])
        assert pts[0] == (round(sx + ox, 1), round(sy + oy, 1)) and pts[1][1] == pts[0][1]
        dx, dy = pl.pos[e.dst[0]]
        ox, oy, side = nodes[e.dst[0]].anchor(e.dst[1])
        assert pts[-1] == (round(dx + ox, 1), round(dy + oy, 1)) and pts[-2][1] == pts[-1][1]
        assert (pts[-2][0] < pts[-1][0]) == (side == "l")
    # pop_data fans out to the three lanes: one shared trunk, with junction dots
    fan = [e for e in dg.edges if e.src == ("inst:u_fifo", "pop_data")]
    trunks = {pl.paths[e.id][1][0] for e in fan}
    assert len(fan) == 3 and len(trunks) == 1
    assert any(set(ids) >= {e.id for e in fan} for _, ids in pl.junctions)
    # different nets never share a vertical track over overlapping rows
    verticals = []
    for e in dg.edges:
        for a, b in _segments(pl.paths[e.id]):
            if a[0] == b[0] and a[1] != b[1]:
                verticals.append((a[0], min(a[1], b[1]), max(a[1], b[1]), e.src, e.dst))
    for i, (x, lo, hi, s1, d1) in enumerate(verticals):
        for x2, lo2, hi2, s2, d2 in verticals[i + 1:]:
            if x == x2 and lo < hi2 and lo2 < hi:
                assert s1 == s2 or d1 == d2  # one fan-out or one fan-in
    assert route.columns([(0, 0, 10, 10), (5, 20, 12, 30), (40, 0, 50, 5)]) == [
        (0, 12), (40, 50)]


@pytest.mark.skipif(not layout.dot_binary(), reason="Graphviz dot not installed")
def test_router_on_dot_placement_and_labels_on_horizontal_segments():
    d = _design()
    dg = diagram.build(d, d.top, _headers())
    pl = layout.place(dg, "dot")
    assert pl.ortho
    for e in dg.edges:
        for a, b in _segments(pl.paths[e.id]):
            assert a[0] == b[0] or a[1] == b[1]
        if e.id in pl.labels:
            lx, ly = pl.labels[e.id]
            assert any(a[1] == b[1] and min(a[0], b[0]) < lx < max(a[0], b[0])
                       and abs(ly - a[1]) < 6 for a, b in _segments(pl.paths[e.id]))
    curved = layout.place(dg, "dot", ortho=False)
    assert not curved.ortho


# ── third pass: waveforms per test, time tied to structure ──────────────────────────────

# A parent ``fx_par`` with one child ``u_c`` (a stream sink) and an enum state register,
# traced over two tests and a skipped one. Read by hand (clock rises at 5, 15, 25, ...;
# a cycle's value is the one before its rising edge):
#   test_idle  0..40 ns, cycles 0..3: nothing moves.
#   test_burst 40..80 ns, cycles 0..3 of the test: in_valid 1 in cycles 0-1, in_ready 1 in
#   cycle 0 only (a transfer in 0, a stall in 1); state_q S_IDLE -> S_RUN at the edge of
#   45 (seen from cycle 1), -> S_DONE at 65 (cycle 3); done 1 from cycle 3.
TRACE = """$timescale 1ns $end
$scope module fx_par $end
$var wire 1 ! clk $end
$var wire 1 & rst_n $end
$var wire 1 " in_valid $end
$var wire 1 # in_ready $end
$var wire 4 $ in_data [3:0] $end
$var wire 1 % done $end
$var wire 2 ' state_q [1:0] $end
$scope module u_c $end
$var wire 1 " in_valid $end
$var wire 1 # in_ready $end
$var wire 4 $ in_data [3:0] $end
$upscope $end
$upscope $end
$enddefinitions $end
#0
0!
1&
0"
0#
b0000 $
0%
b00 '
"""
_AT = {41: ['1"', "1#", "b1010 $"], 45: ["b01 '"], 51: ["0#"], 61: ['0"'], 65: ["b10 '", "1%"]}
for _t in range(5, 85, 5):  # the clock: rises at 5, 15, ..., falls at 10, 20, ...
    for _x in sorted(k for k in _AT if _t - 5 < k < _t):
        TRACE += f"#{_x}\n" + "\n".join(_AT[_x]) + "\n"
    TRACE += f"#{_t}\n" + ("1!" if _t % 10 == 5 else "0!") + "\n"
    TRACE += "".join(v + "\n" for v in _AT.get(_t, []))

RESULTS = """<testsuites><testsuite name="t">
<testcase name="test_idle"><properties><property name="random_seed" value="1"/>
<property name="sim_time_start" value="0.0"/><property name="sim_time_stop" value="40.0"/>
</properties></testcase>
<testcase name="test_burst"><properties><property name="sim_time_start" value="40.0"/>
<property name="sim_time_stop" value="80.0"/></properties></testcase>
<testcase name="test_later"><skipped/></testcase>
</testsuite></testsuites>"""

TB = '''"""Fixture testbench: two short tests."""
import cocotb


@cocotb.test()
async def test_idle(dut):
    """Nothing happens.

    More text."""


@cocotb.test()
async def test_burst(dut):
    """One transfer, one stall, then done."""


@cocotb.test(skip=True)
async def test_later(dut):
    assert n == cycles, "cycle count"
'''


def _traced_module(latency: str = "3 cycles from in_valid to done"):
    from types import SimpleNamespace

    from agentsparse.hwdoc import interfaces as ifc

    child = elab.ModuleView("fx_c", "fx_c", {}, [
        elab.Port("clk", "input", 1), elab.Port("in_valid", "input", 1),
        elab.Port("in_ready", "output", 1), elab.Port("in_data", "input", 4)], [], [], [], [])
    ports = [elab.Port("clk", "input", 1), elab.Port("rst_n", "input", 1),
             elab.Port("in_valid", "input", 1), elab.Port("in_ready", "output", 1),
             elab.Port("in_data", "input", 4), elab.Port("done", "output", 1),
             elab.Port("go", "input", 1)]
    state = elab.Register("state_q", 2, reset="0", reset_kind="sync",
                          states={"00": "S_IDLE", "01": "S_RUN", "10": "S_DONE"})
    edges = [elab.Edge(("port:in_valid", "in_valid"), ("inst:u_c", "in_valid"), 1, "wire"),
             elab.Edge(("inst:u_c", "in_ready"), ("port:in_ready", "in_ready"), 1, "wire"),
             elab.Edge(("port:in_data", "in_data"), ("inst:u_c", "in_data"), 4, "wire"),
             elab.Edge(("port:go", "go"), ("reg:state_q", "d"), 1, "logic"),
             elab.Edge(("reg:state_q", "q"), ("port:done", "done"), 1, "logic")]
    par = elab.ModuleView("fx_par", "fx_par", {}, ports,
                          [elab.Instance("u_c", "fx_c", "fx_c")], [state], [], edges)
    design = elab.Design("fx_par", {"fx_par": par, "fx_c": child})
    stream = ["in_valid, in_ready, in_data (stream)"]
    headers = {"fx_par": {"interfaces": stream + ["done", "go"], "latency": latency},
               "fx_c": {"interfaces": stream}}
    dg = diagram.build(design, "fx_par", headers)
    chk = ifc.parse(headers["fx_par"]["interfaces"], [p.name for p in ports],
                    ignore={"clk", "rst_n"})
    from agentsparse.browser import fsm

    machine = fsm.Machine("fx_par", "state_q", ["S_IDLE", "S_RUN", "S_DONE"],
                          {"S_IDLE": "00", "S_RUN": "01", "S_DONE": "10"}, "S_IDLE")
    return SimpleNamespace(
        name="fx_par", views=[("at this point", par)], diagram=dg,
        header=headers["fx_par"], interfaces=[{"name": g.name, "ports": g.ports,
                                               "text": g.text} for g in chk.groups],
        machines=[(machine, "")], golden_timing=None)


def _extract(tmp_path, md, keep=None, marks=()):
    from agentsparse.browser import wave
    from agentsparse.hwdoc import vcd

    (tmp_path / "dump.vcd").write_text(TRACE)
    (tmp_path / "results.xml").write_text(RESULTS)
    tr = vcd.read(tmp_path / "dump.vcd", "fx_par", wave.wanted(md))
    kw = {"keep": keep} if keep else {}
    return wave.extract(md, tr, wave.read_results(tmp_path / "results.xml"), TB, list(marks),
                        seed="1", point={}, **kw)


def test_trace_is_split_per_test_and_named_by_the_testbench(tmp_path):
    from agentsparse.browser import wave

    tests = wave.tb_tests(TB)
    assert [(t.name, t.doc.split("\n")[0], t.skip) for t in tests] == [
        ("test_idle", "Nothing happens.", ""), ("test_burst", "One transfer, one stall, then "
                                                "done.", ""), ("test_later", "", "True")]
    assert wave.tb_summary(TB) == "Fixture testbench: two short tests."
    assert wave.timing_checks(TB)[0][1].startswith("assert n == cycles")
    mw = _extract(tmp_path, _traced_module())
    assert [t.name for t in mw.tests] == ["test_idle", "test_burst"]
    assert mw.skipped == ["test_later"]
    idle, burst = mw.tests
    assert (idle.cycles, burst.cycles) == (4, 4)
    assert burst.doc.startswith("One transfer") and burst.t0_ns == 45 and burst.period_ns == 10
    sigs = [s.path for s in mw.signals.sigs]
    assert sigs[:5] == ["rst_n", "in_valid", "in_ready", "in_data", "done"]  # group order
    assert "state_q" in sigs and "u_c.in_valid" in sigs  # state register, child's port
    i = sigs.index("in_valid")
    assert wave.decode_changes(burst.vals[i]) == [(0, 1), (2, 0)]  # renumbered from 0
    assert wave.decode_changes(idle.vals[i]) == [(0, 0)]
    st = mw.signals.sigs[sigs.index("state_q")]
    assert st.states["01"] == "S_RUN" and st.kind == "state"
    labels = [(e[0], e[1]) for e in burst.events]
    assert (0, "in transfer") in labels and (1, "state_q → S_RUN") in labels
    assert (3, "state_q → S_DONE") in labels and (3, "done high") in labels
    # a bench.mark() line of tb_report.jsonl, stamped half a period after a falling edge
    (tmp_path / "tb_report.jsonl").write_text(
        '{"cycles": 4}\n{"mark": "stall", "cycle": 5, "time_ns": 50.0, "period_ns": 10}\n')
    marks = wave.read_marks(tmp_path / "tb_report.jsonl")
    assert [m["mark"] for m in marks] == ["stall"]
    burst = _extract(tmp_path, _traced_module(), marks=marks).tests[1]
    assert burst.marks == [(1, "stall")]  # the edge at 55 ns is cycle 1 of test_burst
    assert (1, "stall", "mark") in burst.events


def test_latency_measured_against_the_tag(tmp_path):
    mw = _extract(tmp_path, _traced_module())
    lat = mw.tests[1].latency
    assert lat["from"] == [0, "in_valid"] and lat["to"] == [3, "done"]
    assert (lat["measured"], lat["expected"], lat["agree"]) == (3, 3, True)
    lat = _extract(tmp_path, _traced_module("2 cycles from in_valid to done")).tests[1].latency
    assert lat["agree"] is False and lat["expected"] == 2
    lat = _extract(tmp_path, _traced_module("N + 1 cycles")).tests[1].latency
    assert "expected" not in lat and "`N` has no value" in lat["why"]
    lat = _extract(tmp_path, _traced_module("a few cycles")).tests[1].latency
    assert "expr" not in lat and lat["measured"] == 3  # prose: measured only
    from agentsparse.browser import wave

    assert wave.latency_expr({"latency_expr": "K + 1", "latency_names": ["K"]}) == (
        "K + 1", ["K"])  # the 0.5 header record, when lint provides it
    assert wave.eval_expr("2*N + clog2(M) - 1", {"N": 4, "M": 9}) == 11


def test_a_long_latency_from_the_first_input_hints_at_dropped_leading_beats(tmp_path):
    # a stream unit that drops leading beats (a filter) is measured from the first input
    # transfer, so the trace shows more cycles than the tag; the warning says what to do
    from agentsparse.browser import wave

    lat = _extract(tmp_path, _traced_module("2 cycles")).tests[1].latency
    assert (lat["measured"], lat["expected"], lat["agree"]) == (3, 2, False)
    text = wave.latency_problem("test_burst", lat)
    assert text.startswith("latency: `Latency:` gives 2 cycles at this point; test "
                           "`test_burst` measures 3 (in at cycle 0 to done at cycle 3)")
    assert "drops leading beats" in text and "from <input> to <output>" in text
    assert "bench.mark" in text
    # endpoints named in the tag, or a shorter measurement: the plain sentence only
    named = _extract(tmp_path, _traced_module("2 cycles from in_valid to done")).tests[1]
    assert "drops leading" not in wave.latency_problem("test_burst", named.latency)
    short = _extract(tmp_path, _traced_module("4 cycles")).tests[1].latency
    assert short["agree"] is False
    assert "drops leading" not in wave.latency_problem("test_burst", short)


def test_cycle_to_structure_on_a_hand_checkable_trace(tmp_path):
    from agentsparse.browser import bind

    md = _traced_module()
    mw = _extract(tmp_path, md)
    burst = mw.tests[1]
    grp = next(e for e in md.diagram.edges if e.group)
    assert mw.binding["edges"][grp.id][0] == "h"  # the stream edge is a handshake
    s0 = bind.structure_at(mw, burst, 0)
    assert s0["edges"][grp.id] == "xfer"
    assert s0["states"]["state_q"] == ("S_IDLE", "S_RUN")  # taking IDLE -> RUN
    s1 = bind.structure_at(mw, burst, 1)
    assert s1["edges"][grp.id] == "stall" and s1["states"]["state_q"] == ("S_RUN", "S_RUN")
    s2 = bind.structure_at(mw, burst, 2)
    assert grp.id not in s2["edges"] and s2["states"]["state_q"] == ("S_RUN", "S_DONE")
    assert s2["regs"]["state_q"] == 1
    done = next(e for e in md.diagram.edges if e.dst[0] == "port:done")
    assert mw.binding["edges"][done.id] == ["d", mw.signals.index()["state_q"]]
    assert bind.structure_at(mw, burst, 3)["edges"][done.id] == "chg"  # state_q changed


def test_long_tests_keep_windows_and_count_the_gaps():
    from agentsparse.browser import wave

    evs = [wave.Event(1000, "start high", "in", 1), wave.Event(5000, "s → B", "state", 2),
           wave.Event(9000, "done high", "out", 3)]
    segs = wave.windows(evs, 20000, 120)
    assert segs[0] == (1000 - wave.LEAD, 1000 + wave.FIRST_TAIL)
    assert sum(b - a for a, b in segs) <= 120 and any(a <= 5000 < b for a, b in segs)
    assert wave.windows(evs, 100, 120) == [(0, 100)]  # short: everything
    cyc = [[(0, "0"), (3000, "1"), (3001, "0")], [(0, "1")]]
    assert wave.gap_counts(cyc, 1040, 4994) == [0, 2]
    flat = wave.encode_changes([(0, "0"), (5, "1"), (50, "0")], 1, [(0, 10), (40, 60)])
    assert wave.decode_changes(flat) == [(0, 0), (5, 1), (40, 1), (50, 0)]


def test_value_encoding_and_decoding():
    from agentsparse.browser import wave

    assert wave.encode_value("1010", 4) == 10
    assert wave.encode_value("10x0", 4) == "x" and wave.encode_value("z", 1) == "x"
    wide = "1" + "0" * 59
    assert wave.encode_value(wide, 60) == "0x800000000000000"
    assert wave.decode_value("0x800000000000000") == 1 << 59
    sig = wave.Sig("state_q", "state_q", 2, 0, "state", {"10": "S_DONE"})
    assert wave._fmt(2, sig) == "S_DONE"
    assert wave._fmt(26, wave.Sig("d", "d", 8, 0, "in")) == "1a"


def test_viewer_on_the_page(tmp_path):
    from agentsparse.browser import behaviour

    md = _traced_module()
    mw = _extract(tmp_path, md)
    from types import SimpleNamespace

    md.wave, md.wave_note, md.origin = mw, "", "study"
    md.testbench = {"text": TB, "rel": "tb/fx_par/test_fx_par.py"}
    from agentsparse.browser import wave

    md.tests = wave.tb_tests(TB)
    html = behaviour.viewer(md, SimpleNamespace(root=tmp_path))
    data = json.loads(html.split('class="wv-data">')[1].split("</script>")[0])
    assert data["module"] == "fx_par" and [t["name"] for t in data["tests"]] == [
        "test_idle", "test_burst"]
    assert 'role="tablist"' in html and "COCOTB_RANDOM_SEED=1" in html
    assert "data-truncated" not in html
    mw.truncated = True  # the script then never says a state "does not occur"
    assert '<div class="wv" data-mod="fx_par" data-truncated="">' in behaviour.viewer(
        md, SimpleNamespace(root=tmp_path))
    mw.truncated = False
    card = behaviour.tests_card(md)
    assert "#wave-fx_par/1" in card and "One transfer, one stall" in card
    assert "skipped" in card and "line 17" in card  # the skipped test, its source line
    svg = wave.static_svg(mw, mw.tests[1])
    assert svg.startswith("<svg") and "test_burst" in svg


@needs_yosys
def test_page_has_search_signal_facts_and_test_list(tmp_path):
    root = _study(tmp_path)
    site = hwdoc.build_study(root)
    page = hwdoc.render(site)
    index = json.loads(page.split('id="search-index">')[1].split("</script>")[0])
    kinds = {(e[0], e[1]) for e in index}
    assert ("fx_lane", "module") in kinds and ("u_lane", "instance of fx_lane") in {
        (e[0].split(".")[-1], e[1]) for e in index}
    facts = json.loads(page.split('id="sf-fx_lane" class="sf-data">')[1].split("</script>")[0])
    assert facts["acc_q"][0] == "register" and "in_data (logic)" in facts["acc_q"][3]
    assert 'data-e="e0"' in page and 'class="card start"' in page
    assert "asp doc --waves" in page  # no trace: says how to get one


def test_group_grammar_label_drops_the_kind():
    """``in [stream]: in_valid, ...`` (hardware-style group grammar) names the group ``in``,
    not ``in stream``: the kind in brackets is not part of the label."""
    from agentsparse.hwdoc import interfaces

    ports = ["in_valid", "in_ready", "in_data", "count"]
    chk = interfaces.parse(["in [stream]: in_valid, in_ready, in_data; count [level]: count"],
                           ports)
    assert [g.name for g in chk.groups] == ["in", "count"]


def test_waveform_viewer_behaviour_in_chrome(tmp_path):
    """End-to-end headless-Chrome check of waveform filter, pin, per-signal/bin radix (W2),
    real-change-only n/p stepping across windows (W1), tour suspend/restore (W3),
    modifier-safe Ctrl+P/Ctrl+N (W4), A/B delta cursor, strict go-to, and arrow keys on a
    test tab switching only the test. Key events bubble, as real ones do."""
    import re
    import shutil
    import subprocess
    from importlib import resources

    chrome = (shutil.which("google-chrome") or shutil.which("chromium")
              or shutil.which("chromium-browser"))
    if not chrome:
        pytest.skip("no headless Chrome to run the page's script")

    from agentsparse.browser import behaviour

    js = resources.files("agentsparse.browser").joinpath("data", "page.js").read_text()
    css = resources.files("agentsparse.browser").joinpath("data", "page.css").read_text()
    # Two kept windows [0, 6) and [100, 104) with an elided gap [6, 100).
    # Signal 0 (rst_n): 0 at cyc 0, 1 at cyc 2, repeated 1 at cyc 100 (NOT a change), 0 at 102.
    # Signal 1 (val): 8-bit bus: 0x0a at cyc 0, 0xff at cyc 3, 0x0a at cyc 100.
    wv_data = {
        "module": "m",
        "unit": "cycle",
        "groups": [{"l": "ports", "k": "stream", "o": True}],
        "sigs": [
            {"p": "rst_n", "w": 1, "g": 0, "k": "reset"},
            {"p": "val", "w": 8, "g": 0, "k": "data"},
        ],
        "bind": {"edges": {}, "regs": {}, "ports": {}, "fsm": {}},
        "tests": [{
            "name": "t0",
            "doc": "",
            "n": 104,
            "t0": 0,
            "period": 10,
            "segs": [[0, 6], [100, 104]],
            "gaps": [[6, 100, [0, 0, 1, 0]]],
            "events": [[2, "rst_n=1", "in"]],
            "marks": [],
            "vals": [
                [0, 0, 2, 1, 98, 1, 2, 0],     # ks=[0,2,100,102], vs=[0,1,1,0]
                [0, 10, 3, 255, 97, 10],       # ks=[0,3,100], vs=[10,255,10]
            ],
        }],
    }
    wv_data["tests"].append(dict(wv_data["tests"][0], name="t1"))
    tour_data = [{"id": "s1", "mod": "m", "view": "waveform", "t": 0, "k": 3, "win": [2, 2],
                  "sigs": ["val"]}]
    probe = r"""
    var TEXTS = [], fillText = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (t) {
      TEXTS.push(String(t)); return fillText.apply(this, arguments);
    };
    window.addEventListener("load", function () {
      try {
      location.hash = "#m-m";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
      var res = {};
      var wv = document.querySelector("#m-m .wv"), v = wv._viewer;
      var cv = wv.querySelector("canvas");
      // ArrowRight on a focused test tab switches the test and drops no cursor
      var tab0 = wv.querySelector('.wv-tests [data-t="0"]');
      wv.querySelector('[data-w="clear"]').click();
      tab0.focus();
      tab0.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true,
                                                        cancelable: true }));
      res.f2_test = v.t; res.f2_cursor = v.cursor; res.f2_linked = v.linked;
      tab0.click();
      // W1: select rst_n (sig 0), step next-change from cyc 0 -> must hit 2 then 102 (skip 100!)
      wv.querySelector('.wv-s[data-i="0"]').click();
      v.setCursor(0);
      var seq = [];
      for (var k = 0; k < 4; k++) {
        wv.querySelector('[data-w="next-chg"]').click(); seq.push(v.cursor);
      }
      res.w1_seq = seq;

      // W4: Ctrl+P and Ctrl+N on canvas must NOT be defaultPrevented or move cursor
      var before = v.cursor;
      var evP = new KeyboardEvent("keydown", { key: "p", ctrlKey: true, bubbles: true,
                                               cancelable: true });
      cv.dispatchEvent(evP);
      var evN = new KeyboardEvent("keydown", { key: "n", metaKey: true, bubbles: true,
                                               cancelable: true });
      cv.dispatchEvent(evN);
      res.w4_ctrlP_prevented = evP.defaultPrevented;
      res.w4_metaN_prevented = evN.defaultPrevented;
      res.w4_cursor_unchanged = (v.cursor === before);
      // control: the same key without a modifier does step (the events reach the handler)
      var evPlain = new KeyboardEvent("keydown", { key: "p", bubbles: true, cancelable: true });
      cv.dispatchEvent(evPlain);
      res.w4_plain_prevented = evPlain.defaultPrevented;
      res.w4_plain_moved = (v.cursor !== before);
      v.setCursor(before);

      // W2: per-signal radix override on val (sig 1) -> visible .rtag even with no cursor
      v.setCursor(3);
      TEXTS = [];
      wv.querySelector('.wv-s[data-i="1"] .v').click(); // null -> hex
      res.w2_plot_hex = TEXTS.slice();
      TEXTS = [];
      wv.querySelector('.wv-s[data-i="1"] .v').click(); // hex -> dec
      res.w2_val_dec = wv.querySelector('.wv-s[data-i="1"] .v').textContent;
      res.w2_plot_texts = TEXTS.slice();
      wv.querySelector('[data-w="clear"]').click();
      var rtag = wv.querySelector('.wv-s[data-i="1"] .rtag');
      res.w2_rtag_nocursor = rtag ? rtag.textContent : null;

      // W6 + W3: filter to "zzz" -> empty notice; then open tour -> filter & override suspended!
      var flt = wv.querySelector(".wv-filter");
      flt.value = "zzz"; flt.dispatchEvent(new Event("input"));
      res.w6_empty_msg = !!wv.querySelector(".wv-empty");
      res.w6_rows_filtered = wv.querySelectorAll(".wv-s").length;
      location.hash = "#tour/s1";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
      res.w3_tour_rows = wv.querySelectorAll(".wv-s").length;
      res.w3_tour_override_cleared = !v.sigRadix[1];
      res.w3_tour_val_dec = wv.querySelector('.wv-s[data-i="1"] .v').textContent;
      // leave tour -> filter, override & global radix restored
      location.hash = "#m-m";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
      res.w3_restored_filter = v.filter;
      res.w3_restored_override = v.sigRadix[1] || null;
      res.w3_restored_radix = v.radix;
      // clear filter for remaining checks
      flt.value = ""; flt.dispatchEvent(new Event("input"));

      // A/B delta + W9 strict go-to
      v.setCursor(2); wv.querySelector('[data-w="mark"]').click();
      v.setCursor(5);
      res.ab_delta = (wv.querySelector(".wv-delta") || {}).textContent || "";
      var gt = wv.querySelector(".wv-goto");
      gt.value = "1abc";
      gt.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", cancelable: true }));
      res.w9_bad_rejected = gt.classList.contains("bad") && v.cursor === 5;
      gt.value = "50";  // in the elided gap: snaps to a kept cycle and says so
      gt.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", cancelable: true }));
      res.w9_snap = wv.querySelector(".wv-read").textContent;
      gt.value = "102";
      gt.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", cancelable: true }));
      res.w9_valid_jump = v.cursor;

      document.getElementById("out").textContent = JSON.stringify(res);
      } catch (err) {
        document.getElementById("out").textContent = JSON.stringify(
          {err: String(err), stack: err.stack});
      }
    });
    """
    html = (
        f"<!doctype html><html><head><style>{css}</style></head><body>"
        f'<section class="view module active" id="m-m"><div class="wv">'
        f'<div class="wv-tests"><button type="button" role="tab" data-t="0"'
        f' aria-selected="true">t0</button><button type="button" role="tab" data-t="1"'
        f' aria-selected="false">t1</button></div>'
        f'<p class="wv-doc" hidden></p>{behaviour.VIEWER_BAR}'
        f'<div class="wv-body"><div class="wv-names-col">'
        f'<input type="search" class="wv-filter"><div class="wv-names"></div></div>'
        f'<div class="wv-plot"><canvas class="wv-canvas" tabindex="0"></canvas></div></div>'
        f'<div class="wv-read"></div><div class="wv-lat"></div>'
        f'<script type="application/json" class="wv-data">{json.dumps(wv_data)}</script>'
        f"</div></section>"
        f'<section class="view" id="tour"><div class="tour-step" data-step="0"></div>'
        f'<div id="tour-stage"></div>'
        f'<script type="application/json" id="tour-data">{json.dumps(tour_data)}</script>'
        f'</section><pre id="out"></pre>'
        f"<script>{js}</script><script>{probe}</script></body></html>"
    )
    page = tmp_path / "wave_test.html"
    page.write_text(html)
    p = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                        "--dump-dom", f"file://{page}"], capture_output=True, text=True, timeout=60)
    mm = re.search(r'<pre id="out">(.*?)</pre>', p.stdout, re.S)
    assert mm, p.stderr[-400:]
    got = json.loads(mm.group(1).replace("&quot;", '"'))
    assert "err" not in got, got
    assert got["w1_seq"] == [2, 102, 102, 102], got
    assert not got["w4_ctrlP_prevented"] and not got["w4_metaN_prevented"], got
    assert got["w4_cursor_unchanged"] and got["w4_plain_prevented"], got
    assert got["w4_plain_moved"], got
    assert got["f2_test"] == 1 and got["f2_cursor"] is None and not got["f2_linked"], got
    assert got["w2_val_dec"] == "255" and got["w2_rtag_nocursor"] == "dec", got
    assert "0xff" in got["w2_plot_hex"] and "ff" not in got["w2_plot_hex"], got
    assert "d:255" in got["w2_plot_texts"] and "255" not in got["w2_plot_texts"], got
    assert got["w6_empty_msg"] and got["w6_rows_filtered"] == 0, got
    assert got["w3_tour_rows"] == 2 and got["w3_tour_override_cleared"], got
    assert got["w3_tour_val_dec"] == "255", got
    assert got["w3_restored_filter"] == "zzz" and got["w3_restored_override"] == "dec", got
    assert got["w3_restored_radix"] == "hex", got
    assert "+3 cycles (+30 ns)" in got["ab_delta"], got
    assert got["w9_bad_rejected"] and got["w9_valid_jump"] == 102, got
    assert got["w9_snap"].endswith(" · (snapped from 50)"), got


def test_fsm_jump_and_net_focus_behaviour_in_chrome(tmp_path):
    """End-to-end headless-Chrome check of N1 (data-ends highlights both endpoint nodes),
    N2 (focused control edge overrides ctl-dim opacity), N3 (FSM state/transition
    click jumps waveform and warns about elided gaps rather than claiming absence), and the
    review's later items: the control button keeps its count, net focus works inside a
    spotlit tour figure, a truncated trace is not "does not occur", and printing opens the
    collapsed sections (restored afterwards)."""
    import re
    import shutil
    import subprocess
    from importlib import resources

    chrome = (shutil.which("google-chrome") or shutil.which("chromium")
              or shutil.which("chromium-browser"))
    if not chrome:
        pytest.skip("no headless Chrome to run the page's script")

    from agentsparse.browser import behaviour, page

    js = resources.files("agentsparse.browser").joinpath("data", "page.js").read_text()
    css = resources.files("agentsparse.browser").joinpath("data", "page.css").read_text()
    ctl_fig = page.figure('<svg class="blk" viewBox="0 0 10 10"></svg>', "", control=(1, 2))
    wv_data = {
        "module": "m",
        "unit": "cycle",
        "groups": [{"l": "state", "k": "state", "o": True}],
        "sigs": [{
            "p": "state_q",
            "w": 2,
            "g": 0,
            "k": "state",
            "st": {"00": "S_IDLE", "01": "S_RUN", "10": "S_DONE"},
        }],
        "bind": {"edges": {}, "regs": {}, "ports": {}, "fsm": {"state_q": 0}},
        "tests": [{
            "name": "t0",
            "doc": "",
            "n": 100,
            "t0": 0,
            "period": 10,
            "segs": [[0, 5]],
            "gaps": [[5, 100, [0, 2]]],
            "events": [],
            "marks": [],
            "vals": [[0, 0, 2, 1]],  # cyc 0..1: S_IDLE, cyc 2..4: S_RUN; S_DONE only in gap
        }],
    }
    probe = r"""
    window.addEventListener("load", function () {
      try {
        var res = {};
        var blk = document.querySelector("svg.blk");
        var eCtl = blk.querySelector('g.edge.ctl[data-e="e0"]');
        eCtl.dispatchEvent(new MouseEvent("click", { bubbles: true, shiftKey: true }));
        var qn = function (id) {
          return blk.querySelector('.node[data-node="' + id + '"]').classList.contains("focused");
        };
        res.n1_src_focused = qn("inst:u_a");
        res.n1_dst_focused = qn("inst:u_b");
        res.n1_other_dim = !qn("inst:u_c");
        res.n2_ctl_opacity = getComputedStyle(eCtl).opacity;

        var fsm = document.querySelector("svg.fsm");
        var v = document.querySelector(".wv")._viewer;
        fsm.querySelector('.node.state[data-state="S_RUN"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.n3_state_cyc = v.cursor;
        // Repeated click stays on entry cycle 2 (only one entry into S_RUN) instead of 3!
        fsm.querySelector('.node.state[data-state="S_RUN"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.n3_entry_wrap = v.cursor;
        fsm.querySelector('.edge.tr[data-tr="S_IDLE>S_RUN"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.n3_tr_cyc = v.cursor;
        fsm.querySelector('.node.state[data-state="S_DONE"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.n3_gap_msg = document.querySelector(".fsm-msg").textContent;

        // Spotlight on/off: BOTH node and edge un-dim when .spot-off is toggled
        var stg = document.getElementById("tour-stage");
        var sn = stg.querySelector(".node.dimme"), se = stg.querySelector(".edge.dimme");
        res.spot_on_node_op = getComputedStyle(sn).opacity;
        res.spot_on_edge_op = getComputedStyle(se).opacity;
        stg.classList.add("spot-off");
        res.spot_off_node_op = getComputedStyle(sn).opacity;
        res.spot_off_edge_op = getComputedStyle(se).opacity;
        // Shift+click net focus on a dimmed edge inside the spotlight
        stg.classList.remove("spot-off");
        var sEdge = stg.querySelector('.edge[data-e="s0"]');
        sEdge.dispatchEvent(new MouseEvent("click", { bubbles: true, shiftKey: true }));
        res.spot_focus_ops = [sEdge, stg.querySelector('[data-node="inst:sa"]'),
          stg.querySelector('[data-node="inst:sb"]')].map(function (e) {
            return getComputedStyle(e).opacity; });

        // the control button keeps its (n/total) through its three states
        var cb = document.querySelector("#ctlfig [data-act='ctl']"), labels = [cb.textContent];
        for (var c = 0; c < 3; c++) { cb.click(); labels.push(cb.textContent); }
        res.ctl_labels = labels;

        // a truncated trace with no gaps: the state may be past the shown end
        var wvEl = document.querySelector(".wv");
        v.test.gaps = [];
        wvEl.setAttribute("data-truncated", "");
        fsm.querySelector('.node.state[data-state="S_DONE"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.trunc_msg = document.querySelector(".fsm-msg").textContent;
        wvEl.removeAttribute("data-truncated");
        fsm.querySelector('.node.state[data-state="S_DONE"]').dispatchEvent(
          new MouseEvent("click", { bubbles: true }));
        res.whole_msg = document.querySelector(".fsm-msg").textContent;

        // print: collapsed sections open for printing, closed again afterwards
        var pd = document.getElementById("pd"), po = document.getElementById("po");
        window.dispatchEvent(new Event("beforeprint"));
        res.print_open = [pd.open, po.open];
        window.dispatchEvent(new Event("afterprint"));
        res.after_print_open = [pd.open, po.open];

        document.getElementById("out").textContent = JSON.stringify(res);
      } catch (err) {
        document.getElementById("out").textContent = JSON.stringify(
          {err: String(err), stack: err.stack});
      }
    });
    """
    html = (
        f"<!doctype html><html><head><style>{css}</style></head><body>"
        f'<section class="view module active" id="m-m">'
        f'<div class="figure ctl-dim"><svg class="blk" viewBox="0 0 100 100">'
        f'<g class="node" data-node="inst:u_a"><rect width="10" height="10"/></g>'
        f'<g class="node" data-node="inst:u_b"><rect width="10" height="10"/></g>'
        f'<g class="node" data-node="inst:u_c"><rect width="10" height="10"/></g>'
        f'<g class="edge ctl" data-e="e0" data-src="u_a.done" data-ends="inst:u_a inst:u_b">'
        f'<path class="line" d="M0 0 L10 10"/></g></svg></div>'
        f'<div class="figure"><svg class="fsm" data-reg="state_q" viewBox="0 0 100 100">'
        f'<g class="node state" data-state="S_IDLE"><rect width="10" height="10"/></g>'
        f'<g class="node state" data-state="S_RUN"><rect width="10" height="10"/></g>'
        f'<g class="node state" data-state="S_DONE"><rect width="10" height="10"/></g>'
        f'<g class="edge tr" data-tr="S_IDLE>S_RUN"><path d="M0 0 L10 10"/></g></svg></div>'
        f'<div class="wv"><div class="wv-tests"><button type="button" role="tab" data-t="0"'
        f' aria-selected="true">t0</button></div><p class="wv-doc" hidden></p>'
        f'{behaviour.VIEWER_BAR}<div class="wv-body"><div class="wv-names-col">'
        f'<input type="search" class="wv-filter"><div class="wv-names"></div></div>'
        f'<div class="wv-plot"><canvas class="wv-canvas" tabindex="0"></canvas></div></div>'
        f'<div class="wv-read"></div><div class="wv-lat"></div>'
        f'<script type="application/json" class="wv-data">{json.dumps(wv_data)}</script>'
        f'</div></section>'
        f'<div id="ctlfig">{ctl_fig}</div>'
        f'<details id="pd"><summary>closed</summary><p>netlist</p></details>'
        f'<details id="po" open><summary>open</summary><p>kept open</p></details>'
        f'<div id="tour-stage"><svg class="blk spotting" viewBox="0 0 10 10">'
        f'<g class="node dimme"><rect width="5" height="5"/></g>'
        f'<g class="edge dimme"><path class="line" d="M0 0 L5 5"/></g>'
        f'<g class="node" data-node="inst:sa"><rect width="5" height="5"/></g>'
        f'<g class="node" data-node="inst:sb"><rect width="5" height="5"/></g>'
        f'<g class="edge" data-e="s0" data-ends="inst:sa inst:sb">'
        f'<path class="line" d="M0 0 L5 5"/></g></svg></div>'
        f'<pre id="out"></pre>'
        f"<script>{js}</script><script>{probe}</script></body></html>"
    )
    page = tmp_path / "nav_test.html"
    page.write_text(html)
    p = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                        "--dump-dom", f"file://{page}"], capture_output=True, text=True, timeout=60)
    mm = re.search(r'<pre id="out">(.*?)</pre>', p.stdout, re.S)
    assert mm, p.stderr[-400:]
    got = json.loads(mm.group(1).replace("&quot;", '"'))
    assert "err" not in got, got
    assert got["n1_src_focused"] and got["n1_dst_focused"] and got["n1_other_dim"], got
    assert got["n2_ctl_opacity"] == "1", got
    assert got["n3_state_cyc"] == 2 and got["n3_entry_wrap"] == 2 and got["n3_tr_cyc"] == 1, got
    assert "kept windows" in got["n3_gap_msg"] and "does not occur" not in got["n3_gap_msg"], got
    assert got["spot_on_node_op"] == "0.32" and got["spot_on_edge_op"] == "0.32", got
    assert got["spot_off_node_op"] == "1" and got["spot_off_edge_op"] == "1", got
    assert got["spot_focus_ops"] == ["1", "1", "1"], got
    assert got["ctl_labels"] == ["control: dimmed (1/2)", "control: shown (1/2)",
                                 "control: hidden (1/2)", "control: dimmed (1/2)"], got
    assert "does not occur" not in got["trunc_msg"] and "end" in got["trunc_msg"], got
    assert "does not occur in test t0" in got["whole_msg"], got
    assert got["print_open"] == [True, True] and got["after_print_open"] == [False, True], got
