"""The study-level operator harness: a study's units in the slot (``units.from_study``,
RTL closure, parameters from ``model/config.py``, the ``workload`` hook), the behaviour
metrics in the canonical names, the baseline modes and the pass-through refusal, unit-level
traffic records, ``asp harness init`` (new and adopted units, two-unit studies) and unit
selection in the flow. The simulation tests at the end run only with the simulator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse import study as study_mod
from agentsparse.flow import regress, tb
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import starter, units
from agentsparse.harness.operator.kernel import RTL_DIR

LEAF = "module {name} (input logic clk);\nendmodule\n"


def _study(tmp: Path, *, top: str = "u_a", extra_toml: str = "", config: str | None = None
           ) -> Path:
    """A study with two units: u_a (instantiates leaf_a and the library FIFO) and u_b
    (instantiates leaf_b), and a descriptor for u_a."""
    rtl = tmp / "hw" / "rtl"
    (rtl / "gen").mkdir(parents=True)
    (rtl / "leaf_a.sv").write_text(LEAF.format(name="leaf_a"))
    (rtl / "leaf_b.sv").write_text(LEAF.format(name="leaf_b"))
    (rtl / "u_a.sv").write_text("// leaf_b mentioned in a comment only\nmodule u_a (input "
                                "logic clk);\n  leaf_a u_leaf (.clk(clk));\n  asp_fifo #(.W(8)) "
                                "u_f ();\nendmodule\n")
    (rtl / "u_b.sv").write_text("module u_b (input logic clk);\n  leaf_b u_l (.clk(clk));\n"
                                "endmodule\n")
    (tmp / "model").mkdir()
    (tmp / "model" / "config.py").write_text(config or textwrap.dedent('''
        PARAMS = {"N": 32, "SELECT": 1, "B": 4, "N_BLK": 16, "TB_MEM": 1}
        PER_CALL = ("B", "N")
    '''))
    (tmp / "model" / "u_a.py").write_text(textwrap.dedent('''
        import numpy as np
        SIGNATURE = {"unit": "u_a", "golden": "u_a:golden",
                     "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                                   "shape": ["frames", "N"], "layout": "row"},
                                  {"name": "w", "role": "resident", "opnd": 1,
                                   "dtype": "int8", "shape": ["N_BLK", "N"],
                                   "layout": "row"}],
                     "out": {"name": "y", "role": "out", "dtype": "int8",
                             "shape": ["frames", "N"], "layout": "row"}}
        def cfg_user(p):
            return p["B"]
        def golden(x, w, **p):
            return x
        def workload(point, params):
            x = np.zeros((int(point.get("frames", 2)), params["N"]), dtype=np.int8)
            w = np.ones((params["N_BLK"], params["N"]), dtype=np.int8)
            return {"operands": [x, w], "useful_bytes": 64, "elems": 7, "workload": "wl"}
    '''))
    (tmp / "study.toml").write_text(textwrap.dedent(f'''
        [study]
        name = "s"
        top = "{top}"
        units = ["u_a", "u_b"]
        [harness]
        name = "operator"
        baseline = "op_passthrough"
    ''') + extra_toml)
    return tmp


def test_study_units_and_closure(tmp_path):
    root = _study(tmp_path)
    st = study_mod.load(root)
    assert regress.study_units(st) == ["u_a", "u_b"] == units.study_units(st)
    closure = [p.name for p in regress.module_closure(root / "hw" / "rtl", "u_a")]
    assert closure == ["leaf_a.sv", "u_a.sv"]  # leaf_b only in a comment: not instantiated
    assert [p.name for p in units.rtl_closure(root / "hw" / "rtl", "u_b")] == \
        ["leaf_b.sv", "u_b.sv"]
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "x"\nunits = ["u_a"]\n')
    with pytest.raises(regress.FlowError, match="not in"):
        regress.study_units(study_mod.load(root))
    with pytest.raises(ValueError, match="not in"):
        units.study_units(study_mod.load(root))


def test_from_study_uses_config_closure_and_workload(tmp_path):
    root = _study(tmp_path)
    u = units.from_study(root, "u_a")
    names = [p.name for p in u.sources]
    assert names == ["leaf_a.sv", "u_a.sv", "asp_fifo.sv"]  # no sibling, the library FIFO
    assert u.param_defaults["N_BLK"] == 16 and u.per_call == ("B", "N")
    assert "B" not in u.build_keys and "SELECT" in u.build_keys
    assert u.cfg_user({"B": 3}, {}, set()) == 3
    call = op_cli.call_of(u, {"frames": 3}, u.params())
    assert call.elems == 7 and call.useful_bytes == 64 and call.workload == "wl"
    assert op_cli.resident_operands(u) == ["w"]
    # a build parameter away from the committed point renders the study header
    inc = u.headers(tmp_path / "b", {**u.params(), "SELECT": 0})
    assert (inc[0] / "params.svh").read_text().count("SELECT") >= 1
    assert u.headers(tmp_path / "b", {**u.params(), "B": 9}) == [root / "hw" / "rtl" / "gen"]


def test_operator_call_forms():
    assert units.OperatorCall.of([1, 2]).operands == [1, 2]
    assert units.OperatorCall.of({"operands": [1], "elems": 3}).elems == 3
    with pytest.raises(ValueError, match="operands"):
        units.OperatorCall.of({"elems": 3})


def test_baseline_modes_and_the_passthrough_refusal(tmp_path):
    root = _study(tmp_path, extra_toml='[baseline]\nparams = {SELECT = 0, B = "@N_BLK"}\n'
                  'variant = "dense"\n')
    st = study_mod.load(root)
    values = {"N": 32, "SELECT": 1, "B": 4, "N_BLK": 16}
    plan = op_cli.baseline_plan(st, "u_a", values, ["w"])
    assert plan == {"mode": "params", "params": {"SELECT": 0, "B": 16}, "variant": "dense"}
    assert op_cli.baseline_plan(st, "u_a", values, ["w"], {"B": 2})["params"] == {"B": 2}
    plain = study_mod.load(_study(tmp_path / "p"))
    with pytest.raises(op_cli.BaselineError, match="op_passthrough.*bytes_read 0") as exc:
        op_cli.baseline_plan(plain, "u_a", values, ["w"])
    assert exc.value.code == 2 and "[baseline] params" in str(exc.value)
    assert op_cli.baseline_plan(plain, "u_a", values, []) == {"mode": "passthrough",
                                                             "variant": None}
    ref = study_mod.load(_study(tmp_path / "r", extra_toml=""))
    ref.harness["baseline"] = "op_dense_ref"
    assert op_cli.baseline_plan(ref, "u_a", values, ["w"])["unit"] == "op_dense_ref"
    ref.harness["baseline"] = "none"
    assert op_cli.baseline_plan(ref, "u_a", values, ["w"]) is None
    with pytest.raises(op_cli.BaselineError, match="no parameter"):
        op_cli._resolve_at({"B": "@NOPE"}, values, "[baseline] params")


def _run(**counters):
    c = {"busy_cycles": 1000, "res_requests": 10, "res_beats_delivered": 160,
         "res_occ_sum": 5000, "res_occ_max": 17, "in_beats": 8, "out_beats": 8,
         "in_stall_cycles": 1, "out_stall_cycles": 2, **counters}
    return {"counters": c, "frames": 4, "elems": 8, "useful_bytes": 4096, "bit_exact": True,
            "clk_mhz": 300.0, "timing": {"kernel_s": 1e-5}}


def test_kernel_metrics_are_canonical():
    m = op_cli.kernel_metrics(_run(res_active_cycles=200), "sim_rtl", beat_bytes=32)
    assert m["bytes_read"] == 160 * 32 and m["requests"] == 10
    assert m["beats_per_request"] == 16 and m["port_efficiency"] == 0.16
    assert m["cycles"] == 1000 and m["cycles_per_elem"] == 125 and m["elems"] == (8, "count")
    assert m["res_active_cycles"] == (200, "cycles")
    assert m["active_port_efficiency"] == (0.8, "fraction")
    assert m["preamble_cycles"] == (800, "cycles")
    assert m["useful_bytes"] == (4096, "bytes") and m["gbps"][1] == "GB/s"
    assert not any(k.startswith("res_port") or k == "res_beats" for k in m)
    legacy = op_cli.kernel_metrics(_run(), "fpga", beat_bytes=32)  # an OPS1 bitstream
    assert "res_active_cycles" not in legacy and legacy["time_us"] == pytest.approx(1000 / 300)
    assert legacy["wall_kernel_s"] == (pytest.approx(10.0), "us")


def test_kernel_records_pair_and_feed_the_projections(tmp_path):
    root = _study(tmp_path)
    (root / "results").mkdir()
    cand = {**_run(res_active_cycles=300), "unit": "u_a", "role": "candidate",
            "params": {"N": 32}, "seed": 0, "omit": [], "variant": None}
    base = {**_run(res_active_cycles=900, busy_cycles=1200, res_beats_delivered=640,
                   res_requests=40), "unit": "u_a", "role": "baseline", "params": {"N": 64},
            "seed": 0, "omit": [], "variant": "dense", "paired": True}
    assert op_cli.record(root, [cand, base], "sim_rtl", {"verilator": "5"}, (None, None)) == 2
    rows = results.load(root)
    assert rows[0]["params"] == rows[1]["params"] and rows[1]["variant"] == "dense"
    assert rows[0]["params"]["memory"] == "hbm_u280_banks2"
    pairs = results.vs_baseline(rows, "bytes_read")
    assert len(pairs) == 1 and pairs[0]["baseline_id"] == rows[1]["id"]
    from agentsparse.project import registry, runner

    for name in ("memory_bound_stream", "request_pricing"):
        model = registry.get(name)
        pts = runner.points(model, rows, {"fixed_from": "preamble_cycles"})
        assert pts and pts[0].candidate is not None and pts[0].baseline is not None, name


def test_traffic_lines_fold_and_refusals():
    lines = [{"memory": "hbm_u280", "metrics": {"cycles": 100, "elems": 4,
                                                "bytes_read": [512.0, "bytes"]}},
             {"memory": "hbm_u280", "metrics": {"cycles": 300, "elems": 4,
                                                "bytes_read": [256.0, "bytes"]}}]
    # per-item counts that disagree across the calls: refused (contract harness.md, the
    # report fold adopted 2026-11-27; before, the last call's was kept)
    with pytest.raises(tb.ReportError, match="disagree on bytes_read"):
        op_cli._traffic_metrics(lines)
    lines[1]["metrics"]["bytes_read"] = [512.0, "bytes"]
    m = op_cli._traffic_metrics(lines)
    assert m["cycles"] == 400 and m["elems"] == (8, "count") and m["cycles_per_elem"] == 50
    assert m["bytes_read"] == (512.0, "bytes")  # the value the calls agree on
    assert "no traffic" in op_cli._check_lines("u", [])
    assert "FixedMemory" in op_cli._check_lines("u", [{"memory": "fixed", "metrics": {}}])
    assert op_cli._check_lines("u", lines) is None


def test_unit_env_traffic_metrics():
    pytest.importorskip("cocotb")
    from agentsparse.harness.operator.tb import common

    class Mem:
        name = "hbm_u280"

        def stats(self):
            return {"beats": 64, "requests": 4}

    env = type("E", (), {"memory": Mem(), "active_cycles": 80})()
    m = common.traffic(env, 100, elems=2, beat_bytes=32, per_elem=True)
    assert m["bytes_read"] == (1024.0, "bytes") and m["requests"] == (2.0, "count")
    assert m["port_efficiency"] == (0.64, "fraction")
    assert m["active_port_efficiency"] == (0.8, "fraction")
    assert m["preamble_cycles"] == (10.0, "cycles") and m["res_active_cycles"] == (40.0,
                                                                                  "cycles")
    assert common.Env is common.OperatorUnitEnv and common.CardMemory is common.OperandMemory


def _template_study(tmp: Path) -> Path:
    """A study as `asp new --harness operator` leaves it (the worked example present)."""
    for rel in starter.WORKED_EXAMPLE:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_text("// worked example\n")
    (tmp / "model" / "config.py").write_text('PARAMS = {"DATA_W": 16}\n')
    (tmp / "hw" / "rtl" / "gen").mkdir(parents=True, exist_ok=True)
    (tmp / "walkthrough.md").write_text("# Walkthrough\n\n## sparsify_unit\n")
    (tmp / "study.toml").write_text('[study]\nname = "toy"\ntop = "sparsify_unit"\n\n'
                                    '[harness]\nname = "operator"\n'
                                    'baseline = "op_passthrough"\n')
    return tmp


def test_init_new_unit_replaces_the_worked_example(tmp_path):
    root = _template_study(tmp_path)
    out = starter.init(root, "toy")
    assert not (root / "hw" / "rtl" / "sparsify_unit.sv").exists() and out["removed"]
    st = study_mod.load(root)
    assert st.top == "toy" and st.harness["unit"] == "toy" and st.harness["name"] == "operator"
    assert "PER_CALL" in (root / "model" / "config.py").read_text()
    tb = (root / "tb" / "toy" / "test_toy.py").read_text()
    assert "OperatorUnitEnv" in tb and "attach_monitors" in tb and "sys.path" not in tb
    u = units.from_study(root, "toy")
    assert u.param_defaults["N"] == 32 and u.workload is not None
    assert [p.name for p in u.sources] == ["toy.sv"]
    # a second new unit joins [study] units beside the first
    starter.init(root, "toy2")
    st = study_mod.load(root)
    assert regress.study_units(st) == ["toy", "toy2"] and st.top == "toy"


def test_init_adopts_an_existing_unit(tmp_path):
    root = _study(tmp_path / "s")
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u_a"\n\n[harness]\n'
                                     'name     = "none"\nbaseline = "none"\n')
    before = {p: p.read_text() for p in (root / "model").glob("*.py")}
    out = starter.init(root, "u_a")
    assert out["adopted"] and out["written"] == []
    assert {p: p.read_text() for p in (root / "model").glob("*.py")} == before
    out = starter.init(root, "u_b")
    st = study_mod.load(root)
    assert out["units"] == ["u_a", "u_b"] == regress.study_units(st)
    assert st.harness["unit"] == "u_a" and st.harness["baseline"] == "op_passthrough"


def test_regress_unit_selection(tmp_path):
    root = _study(tmp_path)
    run = regress.Run(root, unit="u_b", record=False, echo=None)
    assert run.top == "u_b" and run.units == ["u_a", "u_b"]
    with pytest.raises(regress.FlowError, match="not a unit"):
        regress.Run(root, unit="leaf_a", record=False, echo=None)
    from agentsparse import cli

    args = cli.build_parser().parse_args(["synth", "--unit", "u_b", "--impl"])
    assert args.unit == "u_b"
    assert cli.build_parser().parse_args(["regress", "--unit", "u_a"]).unit == "u_a"


# ── simulation ───────────────────────────────────────────────────────────────────────────

AVAILABLE, WHY = cocotb_run.available()


def _asp(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("ASP_ROLE", "ASP_VARIANT")}
    return subprocess.run([sys.executable, "-m", "agentsparse.cli", *args], env=env, cwd=cwd,
                          capture_output=True, text=True, timeout=1800)


DS_TB = '''"""op_dense_small in a study, unit level: the card memory model and report_traffic."""
import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb import common

W_BASE = 0x1_0000_0000


@cocotb.test()
async def point(dut):
    await common.start(dut, common.IDLE)
    p, bb = common.P, common.P["BEAT_BYTES"]
    n_in, frames = PARAMS["N_IN"], PARAMS["FRAMES"]
    rng = np.random.default_rng(3)
    x = rng.integers(-128, 128, (frames, n_in), dtype=np.int8)
    w = rng.integers(-128, 128, (ds.N_OUT, n_in), dtype=np.int8)
    img = w.T.copy().tobytes()  # column-major: column j = w[:, j], as the unit reads it
    image = {W_BASE + i: img[i:i + bb] for i in range(0, len(img), bb)}
    beats = feed.frames(x.tobytes(), n_in, bb)
    src = common.StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    mem = common.OperandMemory([(W_BASE, image)], common.PRESETS[PARAMS["TB_MEM"]])
    env = common.OperatorUnitEnv(dut, 1, source=src, memory=mem, out_bytes=p["OUT_W"] // 8)
    mon = env.attach_monitors()
    cycles = await env.call(frames, ds.cfg_user(n_in, False, p), [0, W_BASE, 0, 0],
                            [0, len(img), 0, 0])
    assert b"".join(env.out) == ds.dense_small(x, w).astype("<i4").tobytes()
    mon.check()
    common.report_traffic(env, cycles, elems=frames)
'''


def _ds_study(tmp: Path, baseline_toml: str) -> Path:
    root = tmp / "ds"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    for name in ("op_dense_small", "op_ds_fetch", "op_ds_mac"):
        (root / "hw" / "rtl" / f"{name}.sv").write_text((RTL_DIR / f"{name}.sv").read_text())
    for hdr in ("op_params.svh", "mp_params.svh"):
        (root / "hw" / "rtl" / "gen" / hdr).write_text((RTL_DIR / "gen" / hdr).read_text())
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text(
        'PARAMS = {"N_IN": 64, "FRAMES": 2, "TB_MEM": 1}\n\n'
        "from agentsparse.flow.params import finalize\n\nfinalize(globals())\n")
    (root / "tb" / "op_dense_small").mkdir(parents=True)
    (root / "tb" / "op_dense_small" / "test_op_dense_small.py").write_text(DS_TB)
    (root / "study.toml").write_text('[study]\nname = "ds"\ntop = "op_dense_small"\n\n'
                                     '[harness]\nname = "operator"\n' + baseline_toml)
    from agentsparse.flow import params as flow_params

    flow_params.write_header(root / "hw" / "rtl" / "gen" / "params.svh",
                             flow_params.render("rtl", flow_params.effective(root)))
    return root


@pytest.mark.hardware
def test_unit_level_behaviour_records_and_refusal(tmp_path):
    if not AVAILABLE:
        pytest.skip(f"simulator absent: {WHY}")
    root = _ds_study(tmp_path, 'baseline = "op_passthrough"\n')
    r = _asp("-C", str(root), "harness", "sim", "--level", "unit")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "op_passthrough" in r.stdout and "[baseline] params" in r.stdout
    rows = results.load(root)
    assert [x["role"] for x in rows] == ["candidate"]  # the candidate stands; no baseline
    rec = rows[0]
    assert rec["link"] == "behaviour" and rec["tier"] == "sim_rtl" and rec["ok"]
    assert rec["params"]["memory"] == "hbm_u280"
    m = {k: v["value"] for k, v in rec["metrics"].items()}
    assert m["bytes_read"] > 0 and m["requests"] > 0 and 0 < m["port_efficiency"] <= 1
    assert m["res_active_cycles"] <= m["cycles"] and m["preamble_cycles"] >= 0
    # [baseline] params: the same unit at another point, recorded with the candidate's
    toml = (root / "study.toml").read_text() + '\n[baseline]\nparams = {N_IN = 128}\n' \
        'variant = "dense"\n'
    (root / "study.toml").write_text(toml)
    r = _asp("-C", str(root), "harness", "sim", "--level", "unit")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = results.load(root)[1:]
    assert [x["role"] for x in rows] == ["candidate", "baseline"]
    assert rows[0]["params"] == rows[1]["params"] and rows[1]["variant"] == "dense"
    assert rows[1]["metrics"]["bytes_read"]["value"] == 2 * rows[0]["metrics"]["bytes_read"][
        "value"]



@pytest.mark.hardware
def test_toy_from_new_to_records(tmp_path):
    """`asp new --harness operator` -> `asp harness init` (worked example removed) ->
    `asp regress --through sim_rtl` (OperatorUnitEnv, monitors) -> `asp harness sim`
    (the shell): canonical behaviour records."""
    if not AVAILABLE:
        pytest.skip(f"simulator absent: {WHY}")
    from agentsparse.flow.new import NewError, template_dir

    try:
        template_dir(None)
    except NewError as exc:
        pytest.skip(f"no study template: {exc}")
    study = tmp_path / "toy"
    assert _asp("new", str(study), "--flavor", "rtl", "--harness", "operator",
                "--no-git").returncode == 0
    r = _asp("-C", str(study), "harness", "init")
    assert r.returncode == 0 and "removed" in r.stdout, r.stdout + r.stderr
    r = _asp("-C", str(study), "regress", "--through", "sim_rtl")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _asp("-C", str(study), "harness", "sim", "--build-dir", str(tmp_path / "b"))
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [x for x in results.load(study) if x["link"] == "behaviour"]
    assert [x["role"] for x in rows] == ["candidate", "baseline", "candidate"]
    for x in rows:
        assert {"bytes_read", "requests", "port_efficiency", "elems", "cycles_per_elem",
                "res_active_cycles", "preamble_cycles"} <= set(x["metrics"])
        assert x["metrics"]["port_efficiency"]["unit"] == "fraction"
    assert json.loads(json.dumps(rows))  # plain JSON
    assert np.isfinite(rows[0]["metrics"]["cycles"]["value"])


MONITOR_TB = '''"""The unit environment's stepped monitor: a clean call, then a dropped valid."""
import cocotb

from agentsparse.harness.lib.protocol import ProtocolError
from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb import common


class Drop:
    """Stall the output in cycle 2 (the stream offered, not taken), drop in_valid in 3."""

    def drive(self, env):
        if env.cycle == 2:
            env.dut.out_ready.value = 0
        if env.cycle == 3:
            env.dut.in_valid.value = 0

    def sample(self, env):
        pass


async def _call(dut, hooks):
    bb = common.P["BEAT_BYTES"]
    beats = feed.frames(bytes(range(64)), 64, bb)
    src = common.StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    env = common.OperatorUnitEnv(dut, 0, source=src, memory=common.FixedMemory({}, bb),
                                 hooks=hooks, out_bytes=common.P["OUT_W"] // 8)
    mon = env.attach_monitors()
    await env.call(1, 0, [0] * 4, [64, 0, 0, 0])
    mon.check()
    return env


@cocotb.test()
async def clean_then_dropped(dut):
    await common.start(dut, common.IDLE)
    env = await _call(dut, [])
    assert b"".join(env.out) == bytes(range(64))
    try:
        await _call(dut, [Drop()])
    except ProtocolError as exc:
        assert "V1" in str(exc) and ".in" in str(exc), str(exc)
    else:
        raise AssertionError("the dropped valid was not reported")
'''


@pytest.mark.hardware
def test_unit_env_monitor_steps_at_the_settled_point(tmp_path):
    if not AVAILABLE:
        pytest.skip(f"simulator absent: {WHY}")
    from agentsparse.harness.lib import cocotb_run as run

    tb = tmp_path / "tb"
    tb.mkdir()
    (tb / "test_mon.py").write_text(MONITOR_TB)
    r = run.run(top="op_passthrough", sources=[RTL_DIR / "op_passthrough.sv"],
                test_module="test_mon", test_dir=tb, build_dir=tmp_path / "b",
                include_dirs=[RTL_DIR / "gen"])
    assert r["ok"], r.get("log_tail") or r
