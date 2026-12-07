"""Netlist emulation of a cell (cells.emu): declaration, vectors, RTL simulation, the
equivalence check through the injector, and asp replay eval's use of it."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness import cells
from agentsparse.harness.cells import emu
from agentsparse.harness.replay import accuracy
from agentsparse.harness.replay.run import Recorder
from agentsparse.hwtools.site import tool_path

LIB = cells.RTL_DIR
HAVE_YOSYS = bool(tool_path("yosys") or shutil.which("yosys"))
HAVE_VERILATOR = bool(tool_path("verilator") or shutil.which("verilator"))
needs_tools = pytest.mark.skipif(not (HAVE_YOSYS and HAVE_VERILATOR),
                                 reason="yosys and verilator needed")


def _tmi_has_emu() -> bool:
    try:
        proc = subprocess.run([*accuracy.tmi_command(), "emu", "--help"], capture_output=True,
                              text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def copy_cell(tmp: Path, name: str, extra: str = "", twin: str | None = None) -> Path:
    """A library cell copied out of the library (so it is a 'study' cell with its own
    sidecar), optionally with extra sidecar lines or another twin."""
    shutil.copy(LIB / f"{name}.sv", tmp / f"{name}.sv")
    text = (LIB / f"{name}.toml").read_text()
    if twin is not None:
        text = "\n".join(f'twin = "{twin}"' if line.startswith("twin") else line
                         for line in text.splitlines()) + "\n"
    head, sep, rest = text.partition("[params]")
    (tmp / f"{name}.toml").write_text(head + extra + ("\n" if extra else "") + sep + rest)
    return tmp / f"{name}.toml"


def test_accumulation_is_declared_and_refused_unless_exact(tmp_path):
    ok = cells.load(copy_cell(tmp_path, "mul_trunc6"))
    assert emu.accumulate_of(ok) == "exact"
    sat = tmp_path / "sat"
    sat.mkdir()
    c = cells.load(copy_cell(sat, "mul_trunc6", 'accumulate = "saturating"'))
    with pytest.raises(emu.EmuError, match="saturating.*unit golden model"):
        emu.accumulate_of(c)
    fused = tmp_path / "fused"
    fused.mkdir()
    with pytest.raises(emu.EmuError, match="stateless cells only"):
        emu.accumulate_of(cells.load(copy_cell(fused, "mul_trunc6", 'accumulate = "fused"')))


def test_check_vectors():
    a, b, exhaustive = emu.check_vectors(cells.load("mul_trunc6"))
    assert exhaustive and a.size == 65536
    wide = cells.load("mul_trunc6")
    import dataclasses

    wide = dataclasses.replace(wide, w_a=16, w_b=16, w_y=32)
    a, b, exhaustive = emu.check_vectors(wide, samples=500, seed=3)
    corners = emu.corner_values(16, True)
    assert not exhaustive and a.size == corners.size ** 2 + 500
    assert {-32768, 32767, 0, -1, 1, 16384}.issubset(set(corners.tolist()))


def test_needs_netlist():
    assert not emu.needs_netlist(None, 8) and not emu.needs_netlist("auto", 8)
    assert emu.needs_netlist(None, 16) and emu.needs_netlist("bitslice", 8)
    assert emu.needs_netlist("correction", 8) and not emu.needs_netlist("table", 16)


def test_testbench_forms():
    comb = emu._tb_source(cells.load("mul_trunc6"), 10)
    assert "$readmemh" in comb and "mul_trunc6 dut" in comb and "clk" not in comb
    pipe = emu._tb_source(cells.load("mul_exact_p2"), 10)
    assert "out_valid" in pipe and "always #5 clk" in pipe


@needs_tools
def test_synthesis_and_rtl_simulation(tmp_path):
    c = cells.load("mul_exact_p2")
    net, script = emu.synthesize(c, tmp_path / "net.json")
    doc = json.loads(net.read_text())
    types = {cell["type"] for m in doc["modules"].values() for cell in m["cells"].values()}
    assert any("DFF" in t for t in types) and "$_XOR_" in types
    a, b, _ = emu.check_vectors(c)
    sel = np.arange(0, a.size, 97)
    y = emu.simulate_rtl(c, a[sel], b[sel], tmp_path / "rtl")
    assert np.array_equal(y, a[sel] * b[sel])


@needs_tools
@pytest.mark.skipif(not _tmi_has_emu(), reason="the injector CLI has no 'tmi emu' (ASP_TMI)")
def test_equivalence_passes_and_a_planted_mismatch_is_caught(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    rec = Recorder(None, tmp_path / "records.jsonl", "emu-test")
    res = emu.prepare(copy_cell(good, "mul_trunc6"), good / "emu", rec, echo=None)
    assert res["ok"] and res["record"]["link"] == "function"
    assert res["record"]["tier"] == "sim_gate" and res["record"]["ok"]
    man = json.loads(Path(res["manifest"]).read_text())
    assert man["equivalence"]["ok"] and man["equivalence"]["record"] == res["record"]["id"]
    assert man["equivalence"]["exhaustive"] and man["equivalence"]["vectors"] == 65536
    again = emu.prepare(good / "mul_trunc6.toml", good / "emu", rec, echo=None)
    assert again["reused"]

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "wrong_twin.py").write_text(
        "import numpy as np\n"
        "from agentsparse.harness.cells.model.mul_trunc6 import numerical as _n\n"
        "def numerical(a, b):\n"
        "    y = _n(a, b)\n"
        "    return y + ((np.asarray(a) == 77) & (np.asarray(b) == -3))\n")
    res = emu.prepare(copy_cell(bad, "mul_trunc6", twin="wrong_twin:numerical"), bad / "emu",
                      rec, echo=None)
    assert not res["ok"] and not res["record"]["ok"]
    assert res["mismatches"]["twin_vs_rtl"] == 1
    assert res["mismatches"]["numpy_vs_rtl"] == 0 and res["mismatches"]["numpy_vs_twin"] == 1
    assert res["examples"]["twin_vs_rtl"][0]["a"] == 77
    man = json.loads(Path(res["manifest"]).read_text())
    assert man["equivalence"]["ok"] is False


def test_eval_stops_a_cell_whose_check_failed(tmp_path, monkeypatch):
    calls: list[object] = []
    monkeypatch.setattr(emu, "prepare", lambda *a, **k: {
        "ok": False, "record": {"id": "20261120T000000-dead00"}})
    from agentsparse.hwtools import launch

    monkeypatch.setattr(launch, "run", lambda *a, **k: calls.append(a) or (_ for _ in ())
                        .throw(AssertionError("no model run after a failed check")))
    q16 = {"dtype": "int16", "scheme": "symmetric", "scale": "per_row_absmax"}
    out = accuracy.evaluate(Recorder(), ["mul_trunc6"], [{}], model="m", include=["*"],
                            out_dir=tmp_path, quant={"input": q16, "weight": q16},
                            baseline=False, echo=None)
    assert not out["ok"] and not calls
    assert "equivalence check failed (record 20261120T000000-dead00)" in out["runs"][0]["error"]


def test_eval_passes_the_manifest_to_the_injector(tmp_path):
    q16 = {"dtype": "int16", "scheme": "symmetric", "scale": "per_row_absmax"}
    out = accuracy.evaluate(Recorder(), ["mul_trunc6"], [{}], model="m", include=["*"],
                            out_dir=tmp_path, quant={"input": q16, "weight": q16},
                            baseline=False, dry_run=True, echo=None)
    cmd = out["runs"][0]["cmd"]
    assert "--cell-netlist" in cmd
    assert cmd[cmd.index("--cell-netlist") + 1].endswith("mul_trunc6.emu.json")


def test_netlist_fields_from_an_injector_document():
    doc = {"injector": {"shared_spec": {
        "cell_netlist": {"manifest": "/x/c.emu.json", "netlist_sha256": "ab" * 32,
                         "gates": 99, "equivalence_record": "20261120T000000-abc123"},
        "per_target": {"t0": {"mode": "bitslice", "netlist": {}},
                       "t1": {"mode": "exact"}}}}}
    tools: dict[str, str] = {}
    art, note = accuracy.netlist_fields(doc, tools)
    assert tools == {"cell_mode": "bitslice", "cell_netlist": "ab" * 32}
    assert art == ["/x/c.emu.json", "record:20261120T000000-abc123"] and "99-gate" in note


def test_cli_registers_emu():
    import argparse

    from agentsparse.harness.replay import cli

    p = argparse.ArgumentParser()
    cli.register(p.add_subparsers())
    args = p.parse_args(["replay", "emu", "--cell", "mul_trunc6", "--samples", "10"])
    assert args.func is cli._emu and args.samples == 10
    args = p.parse_args(["replay", "eval", "--cell-mode", "bitslice"])
    assert args.cell_mode == "bitslice"

