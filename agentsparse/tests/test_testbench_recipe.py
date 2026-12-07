"""``Bench.peek`` (the recipe of docs/testbench.md): a combinational read on the
falling-edge grid keeps the next pulse visible; reading with Timer steps loses it."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from agentsparse.flow import rtl
from agentsparse.flow.tb import Bench

DOC = Path(__file__).resolve().parents[1] / "docs" / "testbench.md"

BINS = """module bin_counts (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       clear,
    input  logic       inc,
    input  logic [3:0] rd_bin,
    output logic [3:0] rd_count
);
  logic [3:0] count_q[16];
  always_ff @(posedge clk) begin
    for (int i = 0; i < 16; i++) begin
      if (!rst_n || clear) count_q[i] <= '0;
      else if (inc) count_q[i] <= count_q[i] + 4'(i);
    end
  end
  assign rd_count = count_q[rd_bin];
endmodule
"""

TB = '''import cocotb
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, Timer


async def _fill(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "inc": 0, "rd_bin": 0})
    dut.inc.value = 1
    await FallingEdge(dut.clk)
    dut.inc.value = 0
    await FallingEdge(dut.clk)
    return bench


async def _clear(dut):
    dut.clear.value = 1
    await FallingEdge(dut.clk)
    dut.clear.value = 0
    await FallingEdge(dut.clk)


@cocotb.test()
async def test_peek_keeps_the_grid(dut):
    bench = await _fill(dut)
    got = [await bench.peek({"rd_bin": b}, "rd_count") for b in range(9)]
    assert got == list(range(9))
    await _clear(dut)
    assert [await bench.peek({"rd_bin": b}, "rd_count") for b in range(9)] == [0] * 9
    both = await bench.peek_many({"rd_bin": 3}, ["rd_count", "rd_bin"])
    assert both == {"rd_count": 0, "rd_bin": 3}


@cocotb.test()
async def test_timer_steps_lose_the_clear(dut):
    await _fill(dut)
    for b in range(9):  # 9 ns of 1 ns steps: past the rising edge, before the falling one
        dut.rd_bin.value = b
        await Timer(1, unit="ns")
    await _clear(dut)
    dut.rd_bin.value = 8
    await Timer(1, unit="ns")
    assert int(dut.rd_count.value) == 8  # the clear was never sampled
'''


def test_doc_names_the_helper_as_it_is():
    text = DOC.read_text()
    assert "bench.peek(" in text and "async def peek" not in text  # no copy to drift
    sig = inspect.signature(Bench.peek)
    assert list(sig.parameters) == ["self", "drive", "read", "signed"]
    assert "peek_many" in text and hasattr(Bench, "peek_many")


@pytest.mark.skipif(not rtl.sim_tools()["ok"], reason="verilator / cocotb not available")
def test_recipe_in_simulation(tmp_path):
    root = tmp_path / "s"
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "tb" / "bin_counts").mkdir(parents=True)
    src = root / "hw" / "rtl" / "bin_counts.sv"
    src.write_text(BINS)
    (root / "tb" / "bin_counts" / "test_bin_counts.py").write_text(TB)
    r = rtl.run_cocotb(root, "bin_counts", [src], [], root / "build", {})
    assert r["ok"], (r.get("failures"), r.get("log_tail"))
    assert r["tests"] == 2
