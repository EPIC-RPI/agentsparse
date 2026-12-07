"""Each of fastsim's own checks, planted with a fault only it can see, and the check named
in the failure (before 2026-11-25 two checks could be removed with every
test still passing, because the planted-fault tests asserted only ``not ok``; and two of
the cocotb test's checks were missing in fastsim).

- the reset-quiet check (``sim/test_op_krnl.py::_quiet_after_reset``, in fastsim since
  2026-11-25): a feeder that offers a beat on the first edge after the reset release;
- the stream rules V2 and V3 (payload, last changed while stalled), and an engine array's
  own in/out streams under them (cocotb attaches the rules to every engine's ports;
  fastsim watched only their request/response ports before): an engine that changes its
  output while the collector or the drain holds it;
- the end-of-call "writes settled" check: a shell whose STATUS goes idle before the
  write port's last B (the shell before STATUS waited for the write port).

Each fault, in a kernel that otherwise passes, is reported by the check under test and by
nothing else (the other fastsim tests show the clean kernels pass the same checks).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness.operator import engines, fastsim, kernel
from agentsparse.harness.operator.model import config, csr

FAST, WHY = fastsim.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
P = config.params()
BB = P["BEAT_BYTES"]
DATA = Path(__file__).parent / "data"
STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 20, "b_jitter": 40, "seed": 7}
SLOW_WRITES = {**STRESS, "aw_ready_p": 0.2, "w_ready_p": 0.2}  # the drain holds its input


def _edit(text: str, edits: dict[str, str]) -> str:
    for a, b in edits.items():
        assert a in text, a
        text = text.replace(a, b)
    return text


def _stream_call(frames: int, beats: int, unit_index: int, tables: dict | None = None):
    rng = np.random.default_rng(11)
    x = rng.integers(0, 256, (frames, beats * BB), dtype=np.uint8)
    src, out = 0x0010_0000, 0x2000_0000
    regs = csr.call_registers(unit_index=unit_index, frames=frames, frame_bytes=beats * BB,
                              cfg_user=0, out_base=out, out_bytes=x.nbytes,
                              operands=[(src, x.nbytes), (0, 0), (0, 0), (0, 0)])
    regs.update(tables or {})
    mem = [(src, x.tobytes()), (out, bytes(x.nbytes))]
    return x, mem, [{"regs": regs, "out_base": out, "out_bytes": x.nbytes}]


@pytest.mark.sim
@needs_fast
def test_a_beat_offered_on_the_edge_after_reset_is_caught(tmp_path, monkeypatch):
    """The feeder with a flop that is set in reset and offers in_valid for one cycle after
    the release (before any call: the unit is idle and takes nothing). Only the
    reset-quiet check sees it: every call afterwards is right."""
    rtl = tmp_path / "rtl"
    shutil.copytree(kernel.RTL_DIR, rtl)
    feed = rtl / "op_feed.sv"
    feed.write_text(_edit(feed.read_text(), {
        "      .out_valid(in_valid),": "      .out_valid(pt_valid),",
        "  assign fire = in_valid && in_ready;":
        "  logic pt_valid, boot_q;  // planted: valid on the first edge after the reset\n"
        "  always_ff @(posedge clk) boot_q <= !rst_n;\n"
        "  assign in_valid = pt_valid || boot_q;\n"
        "  assign fire = in_valid && in_ready;"}))
    monkeypatch.setattr(kernel, "RTL_DIR", rtl)
    x, mem, calls = _stream_call(2, 2, 0)
    out = fastsim.simulate(units=["op_passthrough"], mem=mem, calls=calls,
                           build_dir=tmp_path / "b", checked=True)
    assert not out["ok"]
    assert "a unit input is valid on the edge after the reset release" in out["error"], out
    assert "in_valid=1" in out["error"] and not out["results"]


def _top_with_a_late_response(write_build):
    """kernel.write_build, then the top's resident response valid (``rsp_valid``, the
    read adapter's) also high on the second edge after the reset release, and only then
    (two flops set in reset: the first falls one edge after the release, the second one
    edge later)."""
    head = ("  mp_rd_adapter u_res_port (\n      .clk,\n      .rst_n,\n      .req_valid,\n"
            "      .req_ready,\n      .req_addr,\n      .req_beats,\n      .req_tag,\n"
            "      .rsp_valid,")
    planted = ("  logic pt_rsp_valid, boot1_q, boot2_q;  // planted: valid on the second edge\n"
               "  always_ff @(posedge clk) begin\n    boot1_q <= !rst_n;\n"
               "    boot2_q <= boot1_q || !rst_n;\n  end\n"
               "  assign rsp_valid = pt_rsp_valid || (boot2_q && !boot1_q);\n\n"
               + head.replace(".rsp_valid,", ".rsp_valid(pt_rsp_valid),"))

    def patched(*a, **kw):
        gen = write_build(*a, **kw)
        top = next(Path(x) for x in gen["sources"] if Path(x).stem == gen["name"])
        top.write_text(_edit(top.read_text(), {head: planted}))
        return gen
    return patched


@pytest.mark.sim
@needs_fast
def test_a_response_offered_on_the_second_edge_after_reset_is_caught(tmp_path, monkeypatch):
    """The second input the check watches (rsp_valid) and its second edge: a check of
    in_valid alone, or of the first edge alone, passes this kernel."""
    monkeypatch.setattr(fastsim.kernel, "write_build",
                        _top_with_a_late_response(kernel.write_build))
    x, mem, calls = _stream_call(2, 2, 0)
    out = fastsim.simulate(units=["op_passthrough"], mem=mem, calls=calls,
                           build_dir=tmp_path / "b", checked=True)
    assert not out["ok"]
    assert "a unit input is valid on the edge after the reset release" in out["error"], out
    assert "edge 2 of 2" in out["error"] and "rsp_valid=1" in out["error"], out["error"]


def _changing_unit(tmp: Path) -> Path:
    """op_passthrough, except that a beat held back (valid, not ready) changes in the next
    cycle: its data inverted and its last flipped (V2 and V3 at once)."""
    src = kernel.RTL_DIR / "op_passthrough.sv"
    text = _edit(src.read_text(), {
        "module op_passthrough (": "module op_vbad (",
        "endmodule : op_passthrough": "endmodule : op_vbad",
        "  assign out_data  = `MP_OUT_W'(in_data);":
        "  assign out_data  = `MP_OUT_W'(in_data) ^ {`MP_OUT_W{stall_q}};",
        "  assign out_last  = in_last;": "  assign out_last  = in_last ^ stall_q;",
        "  logic frame_end;":
        "  logic frame_end;\n  logic stall_q;  // planted: the held beat changes\n"
        "  always_ff @(posedge clk) stall_q <= rst_n && out_valid && !out_ready;"})
    path = tmp / "op_vbad.sv"
    path.write_text(text)
    return path


@pytest.mark.sim
@needs_fast
def test_an_engine_that_changes_a_held_beat_is_caught_on_its_own_stream(tmp_path):
    """Two engines of the changing unit behind the collector, the drain back-pressured by
    the card-like write side: the engine's own out stream breaks V2 and V3, which only the
    engine stream rules see first (the slot's out stream is the collector's)."""
    unit = _changing_unit(tmp_path)
    tables = engines.table_registers([[(0, 0), (0, 0), (0, 0)]] * 2)
    x, mem, calls = _stream_call(4, 64, 1, tables)  # long frames: the drain's buffer fills
    out = fastsim.simulate(units=["op_passthrough", "op_vbad"], mem=mem, calls=calls,
                           extra_sources=[unit], build_dir=tmp_path / "b", checked=True,
                           engines={"op_vbad": {"n": 2}}, write=SLOW_WRITES,
                           max_cycles=200_000)
    assert not out["ok"]
    err = out["error"]
    assert "ProtocolError" in err and "V2" in err and "V3" in err, err
    # measured: "V2 cycle 295 op_krnl.e1.out: payload changed while stalled" (the slot's
    # out stream, behind the collector's register, is not the first to break)
    assert ("op_krnl.e0.out" in err or "op_krnl.e1.out" in err), err


def _top_idle_before_b(write_build):
    """kernel.write_build, then the top's STATUS idle no longer waiting for the write port
    (``drain_idle && wr_idle`` -> ``drain_idle``; wr_idle still read for the lint)."""
    def patched(*a, **kw):
        gen = write_build(*a, **kw)
        top = next(Path(s) for s in gen["sources"] if Path(s).stem == gen["name"])
        top.write_text(_edit(top.read_text(), {
            "drain_idle(drain_idle && wr_idle)":
            "drain_idle(drain_idle && (wr_idle || 1'b1))"}))
        return gen
    return patched


@pytest.mark.sim
@needs_fast
def test_a_call_ending_with_a_write_unacknowledged_is_caught(tmp_path, monkeypatch):
    """A writer that raises done before its last B (tests/test_operator_write_timing.py's
    early-done op_wr_burst) under the stressed write side, on a shell whose STATUS no longer
    waits for the B: the call ends with bursts owed. Only the end-of-call check sees it
    (the bytes reach memory later, before the image is read back)."""
    from test_operator_write_timing import _calls, _early_done, _job

    monkeypatch.setattr(fastsim.kernel, "write_build", _top_idle_before_b(kernel.write_build))
    img, xs = _job()
    mem, calls = _calls(xs, img)
    out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=[_early_done(tmp_path)], build_dir=tmp_path / "b",
                           write=STRESS)
    assert not out["ok"]
    assert "a call ended with port res's writes unsettled" in out["error"], out["error"]
