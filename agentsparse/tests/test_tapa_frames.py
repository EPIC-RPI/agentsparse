"""``--wrap tapa --call frames`` over several calls without a reset between them, in a
Verilator bench of the generated wrapper (what a joined task meets on the card: TAPA
resets a task once, at the kernel's reset, not per call; its software simulation and its
co-simulation both start each call from reset, so neither shows this).

2026-11-27 (found in the frames form): the wrapper read inputs for as long as the call
ran and ended the call on the cfg_frames-th output last. A one-register unit called for 2
frames took a fifth input word into its register in the call's last cycle; the next call
emitted that word first and did not end; the call after it was not accepted. A unit whose
output frame ends before its input frame's last left input words for the next call.
Now each input is read up to its cfg_frames-th last and the call ends when every input
and the output have their frames.

The bench: a TAPA-style FIFO source (first-word fall-through, every word there from the
start, one frame more than the calls take), a sink, ``ap_start`` held until ``ap_ready``
then dropped, calls back to back with no reset, seeded gaps on both FIFOs."""

from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.export import rtl as export_rtl
from agentsparse.hwtools.site import tool_path

DATA = Path(__file__).parent / "data" / "tapa_flow"
VERILATOR = tool_path("verilator")
pytestmark = [pytest.mark.eda,
              pytest.mark.skipif(VERILATOR is None, reason="verilator not found")]

PER = 4  # input words a frame


def study(tmp_path: Path, *units: str) -> Path:
    """A study holding test units of ``tests/data/tapa_flow`` (modules with no start/done)."""
    from agentsparse.flow import params as fp

    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    for u in units:
        shutil.copyfile(DATA / f"{u}.sv", root / "hw" / "rtl" / f"{u}.sv")
    (root / "model" / "config.py").write_text(
        "PARAMS = {}\n\nfrom agentsparse.flow.params import finalize\n\nfinalize(globals())\n")
    (root / "study.toml").write_text(f'[study]\nname = "s"\ntop = "{units[0]}"\n')
    (root / fp.HEADER["rtl"]).write_text(fp.render("rtl", fp.base(root)))
    return root


BENCH = """`timescale 1ns/1ps
module tb;
  logic clk = 0;
  always #1 clk = ~clk;
  logic rst_n = 0, start = 0, done, idle, ready;
  logic [33:0] in_dout;
  logic in_empty_n, in_read, in_peek_read;
  logic [33:0] out_din;
  logic out_full_n, out_write;
  logic [31:0] frames;
  logic [32:0] src [0:NSRC-1];
  logic [31:0] calls [0:NCALL-1];
  int unsigned rd = 0, wr = 0, ndone = 0, nacc = 0, stall = 0;
  logic [31:0] rng = 32'h1234567;
  logic gap_in = 0, gap_out = 0;
  TASK dut (.ap_clk(clk), .ap_rst_n(rst_n), .ap_start(start), .ap_done(done),
    .ap_idle(idle), .ap_ready(ready), .in_s_dout(in_dout), .in_s_empty_n(in_empty_n),
    .in_s_read(in_read), .in_peek_dout(in_dout), .in_peek_empty_n(in_empty_n),
    .in_peek_read(in_peek_read), .out_s_din(out_din), .out_s_full_n(out_full_n),
    .out_s_write(out_write), .out_peek(34'b0), .cfg_frames(frames));
  initial begin
    $readmemh("src.hex", src);
    $readmemh("calls.hex", calls);
    if (!$value$plusargs("stall=%d", stall)) stall = 0;
  end
  assign in_empty_n = rd < NSRC && !gap_in;
  assign in_dout = {1'b0, src[rd < NSRC ? rd : 0]};
  assign out_full_n = !gap_out;
  always @(posedge clk) begin
    rng <= rng ^ (rng << 13) ^ (rng >> 17) ^ (rng << 5);
    gap_in <= stall != 0 && rng[7:0] < stall;
    gap_out <= stall != 0 && rng[15:8] < stall;
    if (in_read && !in_empty_n) $display("BAD read on empty");
    if (out_write && !out_full_n) $display("BAD write on full");
    if (in_read && in_empty_n) rd <= rd + 1;
    if (out_write && out_full_n) begin
      $display("OUT %0d %0d", out_din[31:0], out_din[32]);
      wr <= wr + 1;
    end
    if (start && ready) begin  // TAPA's ap_ctrl_hs: the call taken at this edge
      $display("CALL %0d frames %0d", nacc, frames);
      nacc <= nacc + 1;
    end
    if (done) begin
      $display("DONE %0d rd %0d wr %0d", ndone, rd, wr + (out_write && out_full_n));
      ndone <= ndone + 1;
    end
  end
  initial begin
    int unsigned waited;
    repeat (4) @(negedge clk);
    rst_n = 1;
    repeat (2) @(negedge clk);
    for (int k = 0; k < NCALL; k++) begin
      frames = calls[k];
      start = 1;  // held until ap_ready, then dropped
      while (nacc <= k) @(negedge clk);
      start = 0;
      waited = 0;
      while (ndone <= k) begin
        @(negedge clk);
        waited++;
        if (waited > 5000) begin
          $display("HANG %0d rd %0d wr %0d", k, rd, wr);
          $finish;
        end
      end
      repeat (k % 3) @(negedge clk);  // the next call 0, 1 or 2 cycles after done
    end
    repeat (50) @(negedge clk);
    $display("END rd %0d wr %0d", rd, wr);
    $finish;
  end
endmodule
"""


def bench(tmp_path: Path, unit: str, root: Path) -> tuple[Path, list[int]]:
    """Export ``unit`` as task ``t`` in the frames form and build the bench; the binary and
    the source's words (data; last on every ``PER``-th)."""
    exp = tmp_path / f"exp_{unit}"
    m = export_rtl.export_rtl(unit, exp, root=root, wrap="tapa", task="t", wrap_mode="frames",
                              check=False)
    d = tmp_path / f"tb_{unit}"
    d.mkdir()
    r = random.Random(7)
    data = [r.getrandbits(30) for _ in range(PER * 12)]
    (d / "src.hex").write_text("".join(
        f"{((i % PER == PER - 1) << 32) | w:x}\n" for i, w in enumerate(data)))
    (d / "tb.sv").write_text(BENCH.replace("TASK", "t").replace("NSRC", str(len(data)))
                             .replace("NCALL", "4"))
    srcs = [str(exp / f) for f in m["compile_order"]]
    b = subprocess.run([VERILATOR, "--binary", "--timing", "-Wno-fatal", "-Wno-lint",
                        "-Wno-style", "--top-module", "tb", "-Mdir", "obj", "-o", "tbx",
                        "tb.sv", *srcs], cwd=d, capture_output=True, text=True, timeout=600)
    assert b.returncode == 0, b.stdout[-2000:] + b.stderr[-2000:]
    return d, data


def run(d: Path, calls: list[int], stall: int) -> str:
    (d / "calls.hex").write_text("".join(f"{c:x}\n" for c in calls))
    r = subprocess.run([str(d / "obj" / "tbx"), f"+stall={stall}"], cwd=d,
                       capture_output=True, text=True, timeout=300)
    return r.stdout


def per_call(log: str) -> list[dict]:
    """The calls of a bench log: per call its output words and the counts at its done."""
    calls, cur = [], None
    for line in log.splitlines():
        if line.startswith("CALL"):
            cur = {"out": [], "done": None}
            calls.append(cur)
        elif line.startswith("OUT") and cur is not None:
            _, v, last = line.split()
            cur["out"].append((int(v), int(last)))
        elif line.startswith("DONE") and cur is not None:
            n = re.findall(r"\d+", line)
            cur["done"] = (int(n[1]), int(n[2]))
    return calls


CALLS = [2, 1, 3, 0]  # back to back: two, then three more calls, one of 0 frames


def expect(unit: str, data: list[int]) -> list[list[tuple[int, int]]]:
    frames = [data[i:i + PER] for i in range(0, len(data), PER)]
    out, k = [], 0
    for n in CALLS:
        fs = frames[k:k + n]
        k += n
        if unit == "tst_inc":
            out.append([(w + 1, int(j == PER - 1)) for f in fs for j, w in enumerate(f)])
        else:  # tst_head: the first word of each frame, last set
            out.append([(f[0], 1) for f in fs])
    return out


@pytest.mark.parametrize("unit", ["tst_inc", "tst_head"])
def test_frames_calls_back_to_back_without_reset_read_and_write_their_own_frames(
        tmp_path, unit):
    root = study(tmp_path, unit)
    d, data = bench(tmp_path, unit, root)
    want = expect(unit, data)
    outs_per_frame = PER if unit == "tst_inc" else 1
    for stall in (0, 90):
        log = run(d, CALLS, stall)
        assert "BAD" not in log and "HANG" not in log, log[-3000:]
        calls = per_call(log)
        assert len(calls) == len(CALLS), log[-3000:]
        taken = 0
        for k, (n, c) in enumerate(zip(CALLS, calls, strict=True)):
            taken += n
            assert c["out"] == want[k], (stall, k, log[-3000:])
            # at its done the call has read exactly its frames' words, and written its own
            assert c["done"] == (PER * taken, outs_per_frame * taken), (stall, k, c)
        # the source's last frames (one more than the calls take) are left unread
        assert f"END rd {PER * sum(CALLS)} " in log, log[-500:]


def test_frames_form_refuses_what_it_cannot_bound():
    def ports(*streams):
        ps = [{"name": "clk", "direction": "input", "width": 1},
              {"name": "rst_n", "direction": "input", "width": 1}]
        for d, lbl, last in streams:
            o = "output" if d == "input" else "input"
            ps += [{"name": f"{lbl}_valid", "direction": d, "width": 1},
                   {"name": f"{lbl}_ready", "direction": o, "width": 1},
                   {"name": f"{lbl}_data", "direction": d, "width": 8}]
            if last:
                ps.append({"name": f"{lbl}_last", "direction": d, "width": 1})
        return ps

    from agentsparse.export import tapa

    ok = tapa.plan(ports(("input", "a", True), ("input", "b", True), ("output", "y", True)),
                   "u", mode="frames")
    assert ok["frames_on"] == "y" and ok["frames_in"] == ["a", "b"]
    for streams, msg in (
            ([("input", "a", True), ("output", "y", True), ("output", "z", True)],
             "exactly one output stream"),
            ([("input", "a", True), ("output", "y", True), ("output", "s", False)],
             "exactly one output stream"),
            ([("input", "a", True), ("output", "y", False)], "no last field"),
            ([("input", "a", False), ("output", "y", True)], "input streams without last")):
        with pytest.raises(export_rtl.ExportUsage, match=msg):
            tapa.plan(ports(*streams), "u", mode="frames")


@pytest.mark.parametrize("unit", ["tst_inc", "tst_head"])
def test_the_stall_harness_runs_frames_calls_back_to_back(tmp_path, unit):
    """The same property under asp harness stall: three calls of 2 frames with no reset,
    every call's input there from the start, at stall 0 and under stalls."""
    from agentsparse.harness.stall import run as stall

    root = study(tmp_path, unit)
    exp = tmp_path / "exp"
    m = export_rtl.export_rtl(unit, exp, root=root, wrap="tapa", task="t", wrap_mode="frames",
                              check=False)
    r = random.Random(5)
    data = [r.getrandbits(30) for _ in range(2 * PER)]
    last = [int(i % PER == PER - 1) for i in range(len(data))]
    ins = [(lst << 32) | w for w, lst in zip(data, last, strict=True)]
    if unit == "tst_inc":
        outs = [(lst << 32) | (w + 1) for w, lst in zip(data, last, strict=True)]
    else:
        outs = [(1 << 32) | data[i] for i in range(0, len(data), PER)]
    (tmp_path / "i.hex").write_text("".join(f"{w:x}\n" for w in ins))
    (tmp_path / "o.hex").write_text("".join(f"{w:x}\n" for w in outs))
    rec = stall.check([exp / f for f in m["compile_order"]], "t",
                      stream_files={"in": tmp_path / "i.hex", "out": tmp_path / "o.hex"},
                      scalar_values={"cfg_frames": 2}, out=tmp_path / "stall", seeds=[1, 2],
                      watchdog=300, calls=3)
    assert rec["ok"], rec["runs"]
    assert all(x["calls_done"] == 3 for x in rec["runs"])
