"""``asp doc`` logic views: the operator netlist (cell coverage, folds, drawing), the
evaluator (against yosys's own ``eval`` on every input of a fixture, against a trace, and
the page's script against the Python), gate cones, and the page fragments."""

from __future__ import annotations

import itertools
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentsparse.browser import arith, gates, logic, opview, symbols
from agentsparse.hwdoc import elab

HERE = Path(__file__).parent / "fixtures" / "hwdoc" / "logic"
YOSYS = elab.yosys_binary()
needs_yosys = pytest.mark.skipif(not YOSYS, reason="yosys not installed")
CHROME = shutil.which("google-chrome") or shutil.which("chromium")


def _nets(top: str, tmp_path: Path) -> dict[str, dict[str, logic.Module]]:
    raw = logic.run([HERE / f"{top}.sv"], top, [], tmp_path / "logic")
    return {k: logic.read(v) for k, v in raw.items()}


# ── no tool needed ──────────────────────────────────────────────────────────────────────


def test_pack_round_trip_and_fold_patterns():
    bits = [5, 6, 7, 8, "0", 9, 9, 9, 12, 13, "x"]
    assert opview.pack(bits) == [5, -3, "0", 9, 9, 9, 12, -1, "x"]
    assert opview.unpack(opview.pack(bits)) == bits
    assert opview.pattern(["row[0][7:4]", "row[1][8:4]", "row[2][9:4]"]) == "row[0..2][7..9:4]"
    assert opview.pattern(["g[0].s", "g[1].s", "g[2].s", "g[4].s"]) == "g[0,1,2,4].s"
    assert opview.pattern(["acc", "acc"]) == "acc"


def test_every_cell_family_has_a_symbol():
    for t in ("$add", "$sub", "$mul", "$eq", "$lt", "$shl", "$sshr", "$neg"):
        assert symbols.shape_of(t)[0] == "circle"
    for t, shape in (("$and", "and"), ("$or", "or"), ("$xor", "xor"), ("$not", "not"),
                     ("$reduce_or", "or"), ("$logic_and", "and"), ("$mux", "mux"),
                     ("$pmux", "mux"), ("$_NAND_", "nand")):
        assert symbols.shape_of(t)[0] == shape


def test_error_map_png_is_a_valid_image():
    import base64
    import zlib

    err = np.array([[0, -3], [5, 0]])
    uri = arith.png_uri(err)
    data = base64.b64decode(uri.split(",", 1)[1])
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and b"IHDR" in data and b"IEND" in data
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    raw = zlib.decompress(idat)
    assert len(raw) == 2 * (1 + 2 * 4)  # two rows: filter byte + RGBA per pixel
    assert raw[1 + 3] == 0  # a zero error is transparent


# ── with yosys ──────────────────────────────────────────────────────────────────────────


@needs_yosys
def test_operator_netlist_draws_and_evaluates_every_cell(tmp_path):
    n = _nets("fx_ops", tmp_path)
    m = n["op"]["fx_ops"]
    types = {c.type for c in m.cells if c.kind == "comb"}
    want = {"$add", "$sub", "$mul", "$div", "$mod", "$neg", "$and", "$or", "$xor", "$not",
            "$reduce_and", "$reduce_or", "$reduce_xor", "$logic_not", "$eq", "$lt", "$le",
            "$gt", "$ge", "$mux", "$pmux", "$shl", "$shr", "$sshr", "$shiftx"}
    assert want <= types, want - types
    assert logic.unevaluated(m) == {}
    ov = opview.build(m, "fx_ops", {}, {})
    assert ov.diagram is not None and not ov.folds
    drawn = {nd.id for nd in ov.diagram.nodes if nd.id.startswith("op:")}
    assert drawn == {f"op:{c.id}" for c in m.comb}  # no fold: every cell drawn once
    labels = {e.text for e in ov.diagram.edges}
    assert {"a /4", "b[3:2]", "{2{s[1]}}", "y_arith /8"} <= labels, labels
    for nd in ov.diagram.nodes:  # each cell links to its source line
        if nd.id.startswith("op:"):
            assert re.fullmatch(r"#src-fx_ops-L\d+", nd.href), nd.href


def _yosys_eval(vectors: list[dict[str, int]], outs: list[str]) -> list[dict[str, int]]:
    show = " ".join(f"-show {o}" for o in outs)
    cmds = "; ".join("eval " + " ".join(f"-set {k} {v}" for k, v in vec.items()) + f" {show}"
                     for vec in vectors)
    p = subprocess.run([YOSYS, "-p", f"read_verilog -sv {HERE / 'fx_ops.sv'}; hierarchy -top "
                        f"fx_ops; proc; {cmds}"], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-400:]
    res = re.findall(r"Eval result: \\(\w+) = \d+'([01xz]+)\.", p.stdout)
    out = []
    for k in range(len(vectors)):
        chunk = res[k * len(outs):(k + 1) * len(outs)]
        out.append({name: (int(v, 2) if set(v) <= {"0", "1"} else None) for name, v in chunk})
    return out


@needs_yosys
def test_evaluator_matches_yosys_eval_on_every_input(tmp_path):
    """The evaluator against yosys's own constant evaluator (an independent implementation
    of the cell semantics) on all 1,024 inputs of the fixture."""
    m = _nets("fx_ops", tmp_path)["op"]["fx_ops"]
    outs = [p.name for p in m.ports if p.direction == "output"]
    vectors = [{"a": a, "b": b, "s": s} for a, b, s in itertools.product(range(16), range(16),
                                                                       range(4))]
    ref = _yosys_eval(vectors, outs)
    order = logic.topo(m)
    known = 0
    for vec, want in zip(vectors, ref, strict=True):
        vals = logic.new_values(m)
        for k, v in vec.items():
            vals.set_word(m.port(k).bits, v)
        logic.evaluate(m, vals, order)
        for o in outs:
            got = vals.word(m.port(o).bits)
            if want[o] is None:  # yosys has x bits (a part-select out of range): no value
                assert got is None, (vec, o)
                known += 0
            else:
                assert got is not None and int(got[0]) == want[o], (vec, o)
                known += 1
    assert known > 0.95 * len(vectors) * len(outs)


@needs_yosys
def test_vector_evaluation_equals_one_at_a_time(tmp_path):
    m = _nets("fx_ops", tmp_path)["op"]["fx_ops"]
    a = np.repeat(np.arange(16), 16)
    b = np.tile(np.arange(16), 16)
    vals = logic.new_values(m, a.size)
    vals.set_word(m.port("a").bits, a)
    vals.set_word(m.port("b").bits, b)
    vals.set_word(m.port("s").bits, 2)
    logic.evaluate(m, vals)
    for k in (0, 17, 100, 255):
        one = logic.new_values(m)
        one.set_word(m.port("a").bits, int(a[k]))
        one.set_word(m.port("b").bits, int(b[k]))
        one.set_word(m.port("s").bits, 2)
        logic.evaluate(m, one)
        for o in ("y_bits", "y_cmp", "y_case", "y_shift"):
            assert int(vals.word(m.port(o).bits)[k]) == int(one.word(m.port(o).bits)[0])


@needs_yosys
def test_fold_draws_a_loop_once_and_the_odd_slice_apart(tmp_path):
    n = _nets("fx_fold", tmp_path)
    m = n["op"]["fx_fold"]
    ov = opview.build(m, "fx_fold", {}, {})
    assert ov.absorbed == 12  # a reset and a hold multiplexer per register
    folds = " | ".join(ov.folds)
    assert "5 × `add`" in folds and "5 × `dff`" in folds, folds
    assert "g_lane[0,1,2,4,5]" in folds
    regs = [nd for nd in ov.diagram.nodes if nd.shape == "reg"]
    assert sorted(nd.badge for nd in regs) == ["", "×5"]
    lone = next(nd for nd in regs if not nd.badge)
    assert lone.title == "sum_q[3]" and "rst 0" in lone.subtitle
    assert [r.port for r in lone.rows] == ["D", "EN", "Q"]
    adds = [nd for nd in ov.diagram.nodes if nd.glyph == "+"]
    alt_edges = [e for e in ov.diagram.edges if e.src == ("port:alt", "alt")]
    assert len(adds) == 2 and len(alt_edges) == 1
    assert next(nd for nd in adds if nd.id == alt_edges[0].dst[0]).badge == ""
    unfolded = opview.build(m, "fx_fold", {}, {}, fold_on=False)
    assert len([nd for nd in unfolded.diagram.nodes if nd.glyph == "+"]) == 6


@needs_yosys
def test_cones_stop_at_named_nets_and_count_gates(tmp_path):
    n = _nets("fx_ops", tmp_path)
    gv = gates.analyse(n["gate"]["fx_ops"], n["abc"]["fx_ops"], ["y_bits", "sa", "sum4"],
                       "fx_ops")
    cmp_cone = gv.cones["y_bits"]
    assert "sum4" in cmp_cone.inputs and "a" in cmp_cone.inputs
    assert 0 < cmp_cone.gates < cmp_cone.full_gates
    assert cmp_cone.depth <= cmp_cone.full_depth
    assert sum(cmp_cone.counts.values()) == cmp_cone.gates
    assert cmp_cone.svg.startswith("<svg") and "logic gates" in cmp_cone.svg
    assert "sa" not in gv.cones  # {a[3], a}: wires from an input, nothing computes it
    assert gv.total == sum(gv.counts.values()) and gv.abc_total > 0


@needs_yosys
def test_trace_check_finds_a_disagreement(tmp_path):
    from agentsparse.browser import wave

    m = _nets("fx_ops", tmp_path)["op"]["fx_ops"]
    rng = random.Random(3)
    steps = [{"a": rng.randrange(16), "b": rng.randrange(16), "s": rng.randrange(4)}
             for _ in range(20)]
    ys = []
    for st in steps:
        vals = logic.new_values(m)
        for k, v in st.items():
            vals.set_word(m.port(k).bits, v)
        logic.evaluate(m, vals)
        ys.append(int(vals.word(m.port("y_bits").bits)[0]))
    sigs = [wave.Sig(p, p, w, 0, "in") for p, w in (("a", 4), ("b", 4), ("s", 2))]
    sigs.append(wave.Sig("y_bits", "y_bits", 4, 0, "out"))

    def changes(seq: list[int]) -> list[int | str]:
        out: list[int | str] = []
        last = 0
        for k, v in enumerate(seq):
            out += [k - last, v]
            last = k
        return out

    def test_wave(y: list[int]) -> wave.TestWave:
        vals = [changes([st[p] for st in steps]) for p in ("a", "b", "s")] + [changes(y)]
        return wave.TestWave("t", "", 0, "pass", "", len(steps), 0.0, 0.0, [(0, len(steps))],
                             vals, [], [], [])

    ok = opview.check_trace(m, sigs, [test_wave(ys)])
    assert ok["compared"] == 20 and not ok["mismatches"] and ok["signals"] == ["y_bits"]
    bad = list(ys)
    bad[7] ^= 1
    res = opview.check_trace(m, sigs, [test_wave(bad)])
    assert [(t, k, s) for t, k, s, _, _ in res["mismatches"]] == [("t", 7, "y_bits")]


@needs_yosys
@pytest.mark.skipif(not CHROME, reason="no headless Chrome to run the page's script")
def test_page_script_evaluator_agrees_with_python(tmp_path):
    """The page's BigInt evaluator (page.js) against the Python one, in a real browser."""
    from importlib import resources

    m = _nets("fx_ops", tmp_path)["op"]["fx_ops"]
    ov = opview.build(m, "fx_ops", {}, {})
    rng = random.Random(5)
    vecs = [[rng.randrange(16), rng.randrange(16), rng.randrange(4)] for _ in range(150)]
    srcs = [s.label for s in logic.sources(m)]
    outs = [p for p in m.ports if p.direction == "output"]
    js = resources.files("agentsparse.browser").joinpath("data", "page.js").read_text()
    data = json.dumps(ov.data)
    outbits = json.dumps({p.name: p.bits for p in outs})
    page = tmp_path / "t.html"
    page.write_text(
        "<!doctype html><html><body><pre id='out'></pre><script>" + js + "</script><script>"
        f"var d = aspLogic.load({data}), vecs = {json.dumps(vecs)}, srcs = {json.dumps(srcs)},"
        f" outs = {outbits}; var res = vecs.map(function (v) {{"
        " var sv = srcs.map(function (n) { var i = ['a','b','s'].indexOf(n);"
        " return i < 0 ? null : BigInt(v[i]); });"
        " var vals = aspLogic.evaluate(d, sv), r = {};"
        " Object.keys(outs).forEach(function (o) { var w = aspLogic.word(vals, outs[o]);"
        " r[o] = w === null ? null : Number(w); }); return r; });"
        " document.getElementById('out').textContent = JSON.stringify(res);"
        "</script></body></html>")
    p = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
                        "--dump-dom", f"file://{page}"], capture_output=True, text=True,
                       timeout=120)
    mm = re.search(r"<pre id=\"out\">(.*?)</pre>", p.stdout, re.S)
    assert mm, p.stderr[-400:]
    got = json.loads(mm.group(1).replace("&quot;", '"'))
    order = logic.topo(m)
    for v, g in zip(vecs, got, strict=True):
        vals = logic.new_values(m)
        for name, x in zip("abs", v, strict=True):
            vals.set_word(m.port(name).bits, x)
        logic.evaluate(m, vals, order)
        for o in outs:
            w = vals.word(o.bits)
            assert g[o.name] == (None if w is None else int(w[0])), (v, o.name)


@needs_yosys
def test_arithmetic_view_detected_by_structure_not_name(tmp_path):
    n = _nets("fx_ops", tmp_path)
    assert arith.detect(n["op"]["fx_ops"], []) == ""  # three inputs, 10 bits: not a cell
    f = _nets("fx_fold", tmp_path)["op"]["fx_fold"]
    assert arith.detect(f, []) == ""  # registers
    assert arith.detect(f, [Path("x.toml")]).startswith("a cell sidecar")
    prof = gates.profile(n["gate"]["fx_ops"], "y_cmp", {})
    assert len(prof["bits"]) == 6 and all(b["gates"] > 0 for b in prof["bits"])
    assert all(d.startswith(("a[", "b[")) for b in prof["bits"] for d in b["deps"])
    svg = arith.heat_svg(prof, [])
    assert svg.startswith("<svg") and "column profile of y_cmp" in svg


@needs_yosys
def test_study_page_has_the_logic_views(tmp_path):
    from test_hwdoc import _study

    from agentsparse import hwdoc

    root = _study(tmp_path)
    site = hwdoc.build_study(root, check_stale=False)
    page = hwdoc.render(site)
    with_logic = [n for n, md in site.modules.items() if md.logic is not None]
    assert with_logic
    for name in with_logic:
        assert f'class="lviews" data-mod="{name}"' in page
    assert 'class="lg-data"' in page and "yosys's generic gate mapping" in page
    assert hwdoc.render(hwdoc.build_study(root, check_stale=False)) == page  # deterministic
