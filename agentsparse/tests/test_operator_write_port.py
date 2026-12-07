"""A unit that writes its resident memory in the plain operator kernel (the slot's write
port, ``kernel.write_port``; ``rtl/op_wr_adapter.sv`` on ``m_axi_res``): the port's
declaration checked with a message that names what is wrong, the kernel built and run in
both simulators, the written memory returned as named resident ranges and judged against
the unit's ``golden_resident`` (``asp harness sim``'s run_points and its records), byte
strobes end to end, the adapter's golden model, its property file proven (and a mutation
caught), the unit bench's :class:`WritePort`.

Test units: ``tests/data/op_kv_append`` (whole-beat appends) and ``tests/data/op_kv_strb``
(the same with byte enables: a masked append writes only the enabled bytes of a beat)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import fastsim, kernel, units
from agentsparse.harness.operator.model import config, wr_port
from agentsparse.verify import prove

DATA = Path(__file__).parent / "data"
KV_SRC = DATA / "op_kv_append" / "op_kv_append.sv"
STRB_SRC = DATA / "op_kv_strb" / "op_kv_strb.sv"
FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"cocotb absent: {WHY_C}")
TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
P = config.params()
BB = P["BEAT_BYTES"]
FULL = (1 << BB) - 1


# ── the test unit's golden model (tests/data/op_kv_strb/kv_strb_model.py) ──────────────

sys.path.insert(0, str(DATA / "op_kv_strb"))
import kv_strb_model as ksm  # noqa: E402

_run, strb_golden, strb_resident, _frame = ksm.run, ksm.golden, ksm.golden_resident, ksm.frame


def _workload(point: dict, params: dict) -> dict:
    """Appends (whole and masked: one token's bytes into part of a beat), a read that sees
    them, the whole image and two named ranges read back after the call."""
    rng = np.random.default_rng(int(point.get("seed", 0)))
    img = rng.integers(0, 256, 64 * BB, dtype=np.uint8)
    masked = bool(point.get("masked", True))
    rows = []
    for k in range(int(point.get("appends", 3))):
        tok = rng.integers(0, 256, BB, dtype=np.uint8).tobytes()
        strb = (0x0000FFFF << (8 * (k % 3))) & FULL if masked else None
        rows.append(_frame(0, 40 + k, data=tok, strb=strb))
    rows.append(_frame(1, 40, 4))
    rows.append(_frame(0, 5, data=bytes(range(BB))))
    return {"operands": [np.stack(rows), img], "workload": "kv_strb",
            "readback": {"image": ("img", 0, img.size), "tail": ("img", 40 * BB, 4 * BB)}}


def _unit(name: str = "op_kv_strb", resident=strb_resident) -> units.OperatorUnit:
    sig = {"unit": name, "golden": "kv_strb_model:golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", 2 * BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    src = STRB_SRC if name == "op_kv_strb" else KV_SRC
    u = units.OperatorUnit(name=name, signature=sig, golden=strb_golden, param_defaults={},
                           cfg_user=lambda up, sp, present: 0, sources=[src],
                           workload=_workload, golden_resident=resident)
    units.register(u)
    return u


# ── the declaration ──────────────────────────────────────────────────────────────────────


def _variant(tmp: Path, old: str, new: str) -> Path:
    text = STRB_SRC.read_text()
    assert old in text, old
    path = tmp / "op_kv_strb.sv"
    path.write_text(text.replace(old, new))
    return path


@pytest.mark.parametrize("old,new,why", [
    ("    output logic                      wr_dlast,\n", "", "wr_dlast missing"),
    ("    input  logic                      wr_ready,",
     "    output logic                      wr_ready,",
     "wr_ready is an output, the port's is an input"),
    ("input  logic [ `OP_WR_PEND_W-1:0] wr_pending", "input  logic [4:0] wr_pending",
     "wr_pending is 5 bits, the slot gives 6"),
    ("    output logic                      wr_dlast,\n",
     "    output logic                      wr_dlast,\n    output logic wr_foo,\n",
     "wr_foo is not a net of the write port"),
])
def test_a_wrong_write_port_is_refused_with_its_reason(tmp_path, old, new, why):
    src = _variant(tmp_path, old, new)
    with pytest.raises(kernel.WritePortError, match=why) as exc:
        kernel.write_build(tmp_path / "b", ["op_passthrough", "op_kv_strb"],
                           extra_sources=[src])
    assert "The write port is (from the unit)" in str(exc.value)
    assert "op_wr_params.svh" in str(exc.value)


def test_write_port_declared(tmp_path):
    assert kernel.write_port("op_kv_strb", [STRB_SRC]) == {"strb": True}
    assert kernel.write_port("op_kv_append", [KV_SRC]) == {"strb": False}
    assert kernel.write_port("op_dense_small", kernel.unit_sources(["op_dense_small"])) is None
    g = kernel.write_build(tmp_path, ["op_passthrough", "op_dense_small", "op_kv_strb"],
                           extra_sources=[STRB_SRC])
    assert g["writer"] == "op_kv_strb"
    top = (tmp_path / "gen" / "op_krnl.sv").read_text()
    assert "op_wr_adapter u_res_wr" in top and ".m_wstrb(m_axi_res_wstrb)" in top
    assert "assign m_axi_res_awvalid" not in top and "assign wr_dstrb" not in top
    assert (tmp_path / "gen" / "op_wr_params.svh").read_text().count("`define OP_WR_PEND_W 6")
    # whole-beat writer: strobes tied to all ones; refusals
    g = kernel.write_build(tmp_path / "kv", ["op_passthrough", "op_kv_append"],
                           extra_sources=[KV_SRC])
    assert "assign wr_dstrb = '1;" in (tmp_path / "kv" / "gen" / "op_krnl.sv").read_text()
    with pytest.raises(kernel.WritePortError, match="a kernel connects one"):
        kernel.write_build(tmp_path / "two", ["op_passthrough", "op_kv_append", "op_kv_strb"],
                           extra_sources=[KV_SRC, STRB_SRC])
    # soft reset with a write port: built since 2026-11-24 (op_wr_sr_gate,
    # tests/test_operator_wr_sr_gate.py), no longer refused
    g = kernel.write_build(tmp_path / "sr", ["op_passthrough", "op_kv_strb"],
                           extra_sources=[STRB_SRC], soft_reset=True)
    assert "op_wr_sr_gate u_res_wr_gate" in Path(g["top_file"]).read_text()


def test_pend_width_comes_from_the_header():
    assert P["WR_PEND_W"] == 6 and P["WR_MAX_PEND"] == 32
    text = (kernel.RTL_DIR / "op_wr_adapter.sv").read_text()
    assert "`OP_WR_PEND_W-1:0] wr_pending" in text and "`OP_WR_MAX_PEND" in text
    assert config.check_committed()


@needs_fast
@pytest.mark.sim
def test_writer_kernel_lints_clean(tmp_path):
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path

    g = kernel.write_build(tmp_path, ["op_passthrough", "op_kv_strb"], extra_sources=[STRB_SRC])
    args = ["--lint-only", "-Wall", f"+incdir+{g['include_dir']}", "--top-module", "op_krnl",
            *(str(s) for s in g["sources"])]
    proc = launch.verilator(args, exe=tool_path("verilator") or "verilator")
    assert proc.ok, proc.tail(30)


# ── the adapter's golden model ───────────────────────────────────────────────────────────


def test_write_bursts_golden():
    r = wr_port.write_bursts([(4096, 2), (0, 1)], [(1, FULL), (2, 0x0F), 3], P)
    assert r["aw"] == [(4096, 1), (0, 0)]
    assert r["w"] == [(4096, 1, FULL, False), (4096 + BB, 2, 0x0F, True), (0, 3, FULL, True)]
    for bad in ([(4096 - BB, 2)], [(16, 1)], [(0, 0)], [(0, 17)]):
        with pytest.raises(ValueError):
            wr_port.write_bursts(bad, [0] * max(1, bad[0][1]), P)
    with pytest.raises(ValueError, match="beyond"):
        wr_port.write_bursts([(0, 1)], [0, 0], P)
    old = bytes(range(BB))
    assert wr_port.store(old, bytes(BB), 0b101) == bytes([0, 1, 0]) + old[3:]
    img = np.arange(4 * BB, dtype=np.uint8)
    out = wr_port.apply(img, 0x1000, [(0x1000 + BB, (1 << (8 * BB)) - 1, 0x3)])
    assert list(out[BB:BB + 3]) == [255, 255, BB + 2] and list(out[:BB]) == list(img[:BB])


# ── the kernel on both simulators, the written memory judged ─────────────────────────────


@needs_fast
@pytest.mark.sim
def test_writer_runs_and_its_memory_is_judged_on_fastsim(tmp_path):
    _unit()
    pts = [{"unit": "op_kv_strb", "seed": 1}, {"unit": "op_kv_strb", "seed": 2, "masked": False}]
    runs = op_cli.run_points(pts, "fastsim", None, {"build_dir": tmp_path})
    for r in runs:
        assert r["bit_exact"], r
        assert set(r["resident"]) == {"image", "tail"}
        assert all(v["bit_exact"] for v in r["resident"].values()), r["resident"]
        m = op_cli.kernel_metrics(r, "sim_rtl")
        assert m["resident_bit_exact"] is True
        assert m["resident_bytes_checked"] == (68 * BB, "bytes")
    # the record says so
    st = tmp_path / "study"
    (st / "results").mkdir(parents=True)
    (st / "study.toml").write_text('[study]\nname = "s"\ntop = "op_kv_strb"\n'
                                   'visibility = "open"\n')
    recs: list[dict] = []
    op_cli.record(st, runs[:1], "sim_rtl", {}, (None, None), written=recs)
    assert "compared with golden_resident: bit-exact" in recs[0]["note"]
    assert recs[0]["metrics"]["resident_bit_exact"]["value"] is True


@needs_fast
@pytest.mark.sim
def test_a_wrong_image_is_caught(tmp_path):
    """The same unit judged against a golden image that ignores the byte enables (the
    whole beat written): the read-back differs and the run is not bit-exact, though every
    output frame agrees."""
    def whole_beats(x, img, **_):
        x = np.array(x).copy()
        x[:, 0] &= 1  # unmasked
        return {"img": _run(x, img)[1]}

    _unit(resident=whole_beats)
    runs = op_cli.run_points([{"unit": "op_kv_strb", "seed": 1}], "fastsim", None,
                             {"build_dir": tmp_path})
    r = runs[0]
    assert not r["bit_exact"]
    assert not r["resident"]["image"]["bit_exact"] and not r["resident"]["tail"]["bit_exact"]
    assert "DIFFERS" in op_cli.summary(runs)


@needs_fast
@pytest.mark.sim
def test_readback_on_the_runtime_and_its_refusals(tmp_path):
    u = _unit()
    w = _workload({"seed": 3}, {})
    x, img = w["operands"]
    with runtime.open("fastsim", u, build_dir=tmp_path) as sess, \
            runtime.open("golden", u) as gold:
        t = sess.to(img, name="img")
        y = sess.call(x, t, readback=["img"])
        got = sess.last_readback["img"]
        gold.call(x, img, readback={"img": ("img", 0, img.size)})
        assert got == gold.last_readback["img"]
        assert np.array_equal(y, strb_golden(x, img))
        assert got != img.tobytes()  # it wrote something
        y = sess.call(x, t)
        assert sess.last_readback == {}  # nothing asked: nothing read
        with pytest.raises(runtime.RuntimeCallError, match="no operand"):
            sess.call(x, t, readback=["w"])
        with pytest.raises(runtime.RuntimeCallError, match="not a resident"):
            sess.call(x, t, readback={"s": ("x", 0, 32)})
        with pytest.raises(runtime.RuntimeCallError, match="outside"):
            sess.call(x, t, readback={"s": ("img", img.size - 16, 32)})


@needs_fast
@needs_cocotb
@pytest.mark.sim
def test_cocotb_kernel_equals_fastsim(tmp_path):
    _unit()
    pts = [{"unit": "op_kv_strb", "seed": 4, "appends": 2}]
    a = op_cli.run_points(pts, "fastsim", None, {"build_dir": tmp_path / "f"})[0]
    b = op_cli.run_points(pts, "sim", None, {"build_dir": tmp_path / "s"})[0]
    assert a["bit_exact"] and b["bit_exact"], (a, b)
    assert a["resident"] == b["resident"]
    assert a["counters"]["busy_cycles"] == b["counters"]["busy_cycles"]


# ── the unit bench's write port ──────────────────────────────────────────────────────────


@needs_cocotb
@pytest.mark.sim
def test_unit_bench_write_port(tmp_path):
    """tests/data/op_kv_strb/test_op_kv_strb.py: the unit alone in OperatorUnitEnv with a
    FixedMemory and a WritePort (gaps, late acknowledgements), every output frame and the
    image after the call against the golden model; a dropped wr_dlast is caught."""
    from agentsparse.harness import lib

    gen = tmp_path / "gen"
    config.emit(gen)
    r = cocotb_run.run(top="op_kv_strb", sources=lib.with_library([STRB_SRC]),
                       test_module="test_op_kv_strb", test_dir=STRB_SRC.parent,
                       build_dir=tmp_path / "b", include_dirs=[gen],
                       env={"ASP_TB_OP_PARAMS": json.dumps({})})
    assert r["ok"], r.get("log_tail")
    bad = _variant(tmp_path, "  assign wr_dlast  = 1'b1;", "  assign wr_dlast  = 1'b0;")
    r = cocotb_run.run(top="op_kv_strb", sources=lib.with_library([bad]),
                       test_module="test_op_kv_strb", test_dir=STRB_SRC.parent,
                       build_dir=tmp_path / "bad", include_dirs=[gen],
                       env={"ASP_TB_OP_PARAMS": json.dumps({})})
    assert r["ok"] is False and "wr_dlast" in (r.get("log_tail") or "")


# ── the adapter's property file ──────────────────────────────────────────────────────────

ADAPTER = kernel.RTL_DIR / "op_wr_adapter.sv"
PROPS = kernel.FV_DIR / "op_wr_adapter_props.sv"
MUTATIONS = {
    "full_strobes": ("assign m_wstrb    = wr_dstrb;", "assign m_wstrb    = '1;"),
    "w_before_aw": ("assign w_open     = wcred_q != '0;", "assign w_open     = 1'b1;"),
    "lost_ack": ("PEND_W'(req_fire) - PEND_W'(b_fire);", "PEND_W'(req_fire);"),
}


def _prove(tmp: Path, rtl: Path) -> prove.Proof:
    gen = tmp / "gen"
    config.emit(gen)
    pf = prove.parse(PROPS)  # the file's budget: k-induction (engine=smtbmc)
    return prove.prove_one("op_wr_adapter", pf, [rtl], [gen], {}, tmp / "run",
                           budget=prove.Budget(timeout=600).over(pf.budget))


@needs_sby
def test_adapter_proves(tmp_path):
    r = _prove(tmp_path, ADAPTER)
    assert r.status == "proven", r


@needs_sby
@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_adapter_mutation_is_caught(tmp_path, name):
    old, new = MUTATIONS[name]
    text = ADAPTER.read_text()
    assert old in text, name
    bad = tmp_path / "op_wr_adapter.sv"
    bad.write_text(text.replace(old, new))
    r = _prove(tmp_path, bad)
    assert r.status == "counterexample", (name, r)


# ── a study with a writing unit: asp harness sim (--engines), the regress harness step ───

DESCRIPTOR = '''"""Descriptor of op_kv_strb (the write-port test unit) in a throwaway study."""
import numpy as np

from kv_strb_model import BB, FULL, frame, golden, golden_resident  # noqa: F401

SIGNATURE = {"unit": "op_kv_strb", "golden": "kv_strb_model:golden",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                           "shape": ["frames", 2 * BB], "layout": "row"},
                          {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                           "shape": ["n"], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                     "layout": "row"}}


def cfg_user(params):
    return 0


def workload(point, params):
    rng = np.random.default_rng(int(point.get("seed", 0)))
    img = rng.integers(0, 256, 32 * BB, dtype=np.uint8)
    rows = [frame(0, 3 + k, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes(),
                  strb=0xFF << (8 * k)) for k in range(4)]
    rows.append(frame(1, 3, 4))
    return {"operands": [np.stack(rows), img], "workload": "kv_strb",
            "readback": {"tokens": ("img", 3 * BB, 4 * BB)}}
'''


def _writer_study(tmp: Path) -> Path:
    import shutil

    root = tmp / "wstudy"
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "results").mkdir()
    shutil.copy(STRB_SRC, root / "hw" / "rtl" / "op_kv_strb.sv")
    config.emit(root / "hw" / "rtl" / "gen")
    shutil.copy(STRB_SRC.parent / "kv_strb_model.py", root / "model" / "kv_strb_model.py")
    (root / "model" / "op_kv_strb.py").write_text(DESCRIPTOR)
    (root / "model" / "config.py").write_text('"""none"""\nPARAMS = {}\n')
    (root / "study.toml").write_text(
        '[study]\nname = "w"\nvisibility = "open"\nflavor = "rtl"\ntop = "op_kv_strb"\n\n'
        '[harness]\nname = "operator"\nbaseline = "none"\nunit = "op_kv_strb"\n')
    (root / "harness_points.json").write_text(json.dumps([{"unit": "op_kv_strb", "seed": 5}]))
    return root


@needs_fast
@pytest.mark.sim
def test_study_harness_sim_with_engines_is_recorded(tmp_path):
    import subprocess
    import sys as _sys

    from agentsparse import results

    root = _writer_study(tmp_path)
    r = subprocess.run([_sys.executable, "-m", "agentsparse.cli", "-C", str(root), "harness",
                        "sim", "--backend", "fastsim", "--engines", "op_kv_strb=2",
                        "--build-dir", str(tmp_path / "b")], capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "read back tokens@e0" in r.stdout and "read back tokens@e1" in r.stdout
    rows = [x for x in results.load(root) if x["link"] == "behaviour"]
    assert len(rows) == 1 and rows[0]["params"]["engines"] == 2
    assert rows[0]["metrics"]["engines"]["value"] == 2
    assert rows[0]["metrics"]["resident_bit_exact"]["value"] is True
    assert "tokens@e0, tokens@e1 read back" in rows[0]["note"]
    # the regress harness step on the plain kernel (one unit, write port on m_axi_res);
    # the study's unit, though a test unit of the same name is registered (units.resolve)
    from agentsparse.harness.operator import regress

    _unit()
    out = regress.run(root, build=tmp_path / "rb", record=False)
    assert out["status"] == "pass", out
    assert "written memory judged in 1 resident ranges" in out["detail"]
