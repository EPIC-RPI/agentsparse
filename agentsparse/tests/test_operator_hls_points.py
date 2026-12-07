"""An hls study's unit at a point whose build parameters differ from the default runs the
RTL Vitis generated for that point (``units.from_study``: ``sources_at``), never the
default point's: a ``[baseline] params`` point of another build parameter (a KV writer's
one-lane baseline ran the eight-lane candidate's RTL before) and a ``--set`` point of the
regress harness step. A point with no generated RTL is refused with the command that
makes it.

No Vitis here: a throwaway hls study whose "generated" RTL is written by hand for two
points and exported as csynth's would be (``flow.hls.export_rtl``, manifest included):
the default point is the framework's pass-through, the ``LANES = 2`` point the same
taking an input beat every other cycle, so the two points' cycles differ."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse.flow import hls as flow_hls
from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import fastsim, units
from agentsparse.harness.operator import regress as op_regress
from agentsparse.harness.operator.model import config
from agentsparse.hwtools.site import load_site

FAST, WHY = fastsim.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
PASS = Path(units.__file__).resolve().parent.parent / "rtl" / "op_passthrough.sv"
TOP = "hpt"
GEN = flow_hls.module_prefix(TOP) + TOP

DESCRIPTOR = '''"""Descriptor of the throwaway hls unit hpt (a pass-through)."""
SIGNATURE = {"unit": "hpt", "golden": "hpt:golden",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                           "shape": ["frames", 32], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "int8", "shape": ["frames", 32],
                     "layout": "row"}}


def golden(x, **params):
    return x


def cfg_user(params):
    return 0
'''

HALF_RATE = ("  assign in_ready  = (state_q == RUN) && out_ready;\n"
             "  assign out_valid = (state_q == RUN) && in_valid;\n",
             "  logic tick_q;\n"
             "  always_ff @(posedge clk) tick_q <= !rst_n ? 1'b0 : ~tick_q;\n"
             "  assign in_ready  = (state_q == RUN) && out_ready && tick_q;\n"
             "  assign out_valid = (state_q == RUN) && in_valid && tick_q;\n")


def _wrapper() -> str:
    """hw/rtl/hpt.sv: the slot's ports around the generated top (op_passthrough's)."""
    text = PASS.read_text()
    start = text.index("module op_passthrough")
    head = text[start:text.index("\n);", start) + 3]
    ports = [ln.split()[-1].rstrip(",") for ln in head.splitlines()[1:-1]
             if ln.strip().startswith(("input", "output"))]
    conn = ",\n".join(f"      .{p}({p})" for p in ports)
    return ("// Module:     hpt\n// Function:   wrapper of the generated top\n"
            '`include "mp_params.svh"\n`include "op_params.svh"\n\n'
            + head.replace("module op_passthrough", "module hpt")
            + f"\n\n  {GEN} u_gen (\n{conn}\n  );\n\nendmodule\n")


def _export(root: Path, point: str, half: bool) -> None:
    """``build/<point>/hls/rtl`` as csynth would leave it, with its manifest."""
    build = root / "build" / point
    syn = build / "hls" / f"proj_{TOP}" / "sol" / "syn" / "verilog"
    syn.mkdir(parents=True)
    text = PASS.read_text().replace("op_passthrough", GEN)
    if half:
        assert HALF_RATE[0] in text
        text = text.replace(*HALF_RATE)
    (syn / f"{GEN}.v").write_text(text)
    gen_dir = root / "hw" / "hls" / "gen" if point == "default" else build / "gen"
    flow_hls.export_rtl(root, TOP, build, gen_dir, load_site().get("part") or "", 300.0,
                        "fake")


def _study(tmp: Path, points: tuple[str, ...] = ("default", "LANES-2")) -> Path:
    root = tmp / "hstudy"
    for d in ("hw/rtl", "hw/hls/gen", "model", "results"):
        (root / d).mkdir(parents=True)
    config.emit(root / "hw" / "rtl" / "gen")
    (root / "hw" / "rtl" / "hpt.sv").write_text(_wrapper())
    (root / "hw" / "hls" / "hpt.cpp").write_text("void hpt() {}\n")
    (root / "hw" / "hls" / "gen" / "params.h").write_text("#define LANES 1\n")
    (root / "model" / "hpt.py").write_text(DESCRIPTOR)
    (root / "model" / "config.py").write_text('"""p"""\nPARAMS = {"LANES": 1}\n')
    (root / "study.toml").write_text(
        '[study]\nname = "h"\nvisibility = "open"\nflavor = "hls"\ntop = "hpt"\n\n'
        '[target]\nclk_mhz = 300\n\n'
        '[harness]\nname = "operator"\nunit = "hpt"\n\n'
        '[baseline]\nparams = { LANES = 2 }\n')
    (root / "harness_points.json").write_text(json.dumps(
        [{"unit": "hpt", "frames": 16, "seed": 1, "with_baseline": True}]))
    for pt in points:
        _export(root, pt, half=pt != "default")
    units._REGISTERED.pop("hpt", None)
    return root


def test_each_point_has_its_own_generated_rtl(tmp_path):
    root = _study(tmp_path)
    u = units.from_study(root, "hpt")
    default = {p.name for p in u.sources_for({"LANES": 1})}
    other = u.sources_for({"LANES": 2})
    assert f"{GEN}.v" in default and set(map(str, u.sources)) == set(
        map(str, u.sources_for({"LANES": 1})))
    assert any("LANES-2" in str(p) for p in other)
    assert not any("LANES-2" in str(p) for p in u.sources)
    assert u.origin_at({"LANES": 2})["hls_rtl_sha256"] != \
        u.origin_at({"LANES": 1})["hls_rtl_sha256"]


def test_a_point_without_its_rtl_is_refused_with_the_command(tmp_path):
    root = _study(tmp_path, points=("default",))
    u = units.from_study(root, "hpt")
    with pytest.raises(flow_hls.GeneratedRtlError,
                       match=r"asp regress --set LANES=2 --through hls.*--role baseline"):
        u.sources_for({"LANES": 2})


@needs_fast
@pytest.mark.sim
def test_the_baseline_point_runs_its_own_rtl(tmp_path):
    """The candidate (LANES 1, full rate) and its baseline (LANES 2, half rate) through
    the kernel on fastsim: the baseline's cycles are its own RTL's, and its record names
    that RTL."""
    root = _study(tmp_path)
    runs = op_cli.run_points(json.loads((root / "harness_points.json").read_text()),
                             "fastsim", root, {"build_dir": tmp_path / "b"})
    cand, base = runs
    assert cand["bit_exact"] and base["bit_exact"]
    c, b = cand["counters"]["busy_cycles"], base["counters"]["busy_cycles"]
    assert b > c + 12, (c, b)  # 16 frames, each beat waits a cycle in the baseline
    assert base["rtl_tools"]["hls_rtl_sha256"] != cand["rtl_tools"]["hls_rtl_sha256"]
    recs: list[dict] = []
    op_cli.record(root, runs, "sim_rtl", {}, (None, None), written=recs)
    assert recs[1]["role"] == "baseline"
    assert recs[1]["tools"]["hls_rtl_sha256"] == base["rtl_tools"]["hls_rtl_sha256"]


@needs_fast
@pytest.mark.sim
def test_the_regress_step_at_a_set_point_runs_that_points_rtl(tmp_path):
    root = _study(tmp_path)
    pts = [{"unit": "hpt", "frames": 16, "seed": 1}]
    (root / "harness_points.json").write_text(json.dumps(pts))
    one = op_regress.run(root, build=root / "build" / "default", record=False)
    two = op_regress.run(root, overrides={"LANES": 2}, build=root / "build" / "LANES-2",
                         record=False)
    assert one["status"] == two["status"] == "pass", (one, two)
    assert two["data"]["runs"][0]["cycles"] > one["data"]["runs"][0]["cycles"] + 12
