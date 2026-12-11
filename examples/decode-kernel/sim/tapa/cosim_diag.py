#!/usr/bin/env python3
"""TAPA's co-simulation bench of a kernel .xo with progress lines: a DIAGNOSTIC run.

TAPA's generated bench (tapa-fast-cosim, xsim) prints nothing until the kernel is done, so a
kernel that has stopped and one that is slow look the same for hours (a framework limitation noted by the study). This
script generates the same bench from a call TAPA already prepared, adds a monitor to the
copy, and runs it:

  - every --every cycles: the AXI address handshakes so far, per memory (AR/AW);
  - when no FIFO of the top has moved a word for --quiet cycles: "STALL", then every FIFO
    that carried a word or is not empty (words written, words read, empty_n, full_n), and
    the simulation ends;
  - with --trace: every word of dk_seq's command and done buses (cycle, port tag, word).

  sim/tapa/cosim_diag.py CALL_DIR XO OUT [--every N] [--quiet N] [--max N] [--trace]

CALL_DIR is the directory a host run left for the call (the host with DK_BITSTREAM=<xo>
prints it: /tmp/tapa-fast-cosim.XXXX; it holds config.json and the buffers' .bin files).
It is copied, never written. The result is a script run, not a record, and the bench is a
modified copy: a pass here does not replace TAPA's own co-simulation through the host.
Run it under a vendor slot: asp slots run --kind synth --mem-gb 4 -- sim/tapa/cosim_diag.py ...
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def fifo_names(xo: Path, top: str) -> list[str]:
    with zipfile.ZipFile(xo) as z:
        name = next(n for n in z.namelist() if n.endswith(f"/src/{top}.v"))
        text = z.read(name).decode()
    # a FIFO between floorplan slots is a relay_station (AutoBridge), with the same port names
    return re.findall(r"^(?:fifo|relay_station)\n#\(\n(?:.*\n)*?\)\n(\w+)\n\(", text, re.M)


def fsm_states(vcd: Path) -> list[str]:
    """Every `ap_CS_fsm` of the dump whose first value is not one-hot state 1 (idle)."""
    scope, ids, out = [], {}, []
    with open(vcd) as f:
        for ln in f:
            t = ln.split()
            if not t:
                continue
            if t[0] == "$scope":
                scope.append(t[2])
            elif t[0] == "$upscope":
                scope.pop()
            elif t[0] == "$var" and t[4].startswith("ap_CS_fsm") and t[4] == "ap_CS_fsm":
                ids.setdefault(t[3], "/".join(scope[-3:]))
            elif t[0].startswith("b") and len(t) == 2 and t[1] in ids:
                name = ids.pop(t[1])
                v = t[0][1:]
                if v.strip("0") != "1" or len(v) - len(v.rstrip("0")) != 0:
                    out.append(f"DIAG state {name}: bit {len(v) - 1 - v.find('1')} of {v}"
                               if v.count("1") == 1 else f"DIAG state {name}: {v}")
            elif len(t) == 1 and t[0][0] in "01xz" and t[0][1:] in ids:
                ids.pop(t[0][1:])   # a one-bit machine: one state
    return out


def monitor(tb: str, fifos: list[str], a) -> str:
    mems = sorted(set(re.findall(r"wire\s+axi_(\w+)_arvalid;", tb)))
    m = ["  // DIAGNOSTIC (dk-seq sim/tapa/cosim_diag.py): not part of TAPA's bench",
         "  integer dg_cyc = 0; integer dg_quiet = 0; reg dg_moved;"]
    m += [f"  integer dg_ar_{n} = 0; integer dg_aw_{n} = 0;" for n in mems]
    m += [f"  integer dw_{n} = 0; integer dr_{n} = 0;" for n in fifos]
    m += ["  always @(*) begin", "    dg_moved = 0;"]
    m += [f"    if ((dut.{n}__write && dut.{n}__full_n) || (dut.{n}__read && dut.{n}__empty_n)) "
          "dg_moved = 1;" for n in fifos]
    m += ["  end", "  reg dg_done = 0;", "  always @(posedge ap_clk) begin",
          '    if (kernel_started && dut.ap_done && !dg_done) begin dg_done <= 1; '
          '$display("DIAG ap_done at cycle %0d", dg_cyc); end',
          "    if (kernel_started) dg_cyc <= dg_cyc + 1;",
          "    dg_quiet <= (dg_moved || !kernel_started) ? 0 : dg_quiet + 1;"]
    for n in mems:
        m.append(f"    if (axi_{n}_arvalid && axi_{n}_arready) dg_ar_{n} <= dg_ar_{n} + 1;")
        m.append(f"    if (axi_{n}_awvalid && axi_{n}_awready) dg_aw_{n} <= dg_aw_{n} + 1;")
    for n in fifos:
        m.append(f"    if (dut.{n}__write && dut.{n}__full_n) dw_{n} <= dw_{n} + 1;")
        m.append(f"    if (dut.{n}__read && dut.{n}__empty_n) dr_{n} <= dr_{n} + 1;")
    if a.trace and "cmd_bus" in fifos:
        m.append('    if (dut.cmd_bus__write && dut.cmd_bus__full_n) $display("DIAG %0d cmd port %0d '
                 'word %h", dg_cyc, dut.cmd_bus__din[135:128], dut.cmd_bus__din[127:0]);')
        m.append('    if (dut.done_bus__write && dut.done_bus__full_n) $display("DIAG %0d done port '
                 '%0d word %h", dg_cyc, dut.done_bus__din[135:128], dut.done_bus__din[127:0]);')
    fmt = " ".join(f"{n}=%0d/%0d" for n in mems)
    args = ", ".join(f"dg_ar_{n}, dg_aw_{n}" for n in mems)
    m.append(f'    if (kernel_started && dg_cyc % {a.every} == 0) $display("DIAG cyc=%0d AR/AW '
             f'{fmt}", dg_cyc, {args});')
    m.append(f"    if (kernel_started && (dg_quiet == {a.quiet} || dg_cyc == {a.max})) begin")
    m.append(f'      $display("DIAG %s at cycle %0d", dg_quiet == {a.quiet} ? "STALL: no FIFO moved '
             f'for {a.quiet} cycles" : "the cycle limit", dg_cyc);')
    for n in fifos:
        m.append(f'      if (dw_{n} != 0 || dut.{n}__empty_n || !dut.{n}__full_n) $display("DIAG fifo '
                 f'{n}: wrote %0d read %0d empty_n %b full_n %b", dw_{n}, dr_{n}, '
                 f'dut.{n}__empty_n, dut.{n}__full_n);')
    if a.dump:   # a snapshot of one task's signals at the stall, for its state machines
        m += [f'      $dumpfile("{a.out.resolve()}/stall.vcd");', f"      $dumpvars(0, dut.{a.dump});",
              "      #(CLOCK_PERIOD*4);"]
    m += ["      $finish;", "    end", "  end"]
    i = tb.rindex("endmodule")
    return tb[:i] + "\n".join(m) + "\n" + tb[i:]


AR_SIGS = r"s_axi_ar(id|addr|len|size|burst|valid|ready)\b"


def axi_latency(f: Path, lat: int) -> None:
    """Hold every read burst's address `lat` cycles before TAPA's AXI RAM model sees it:
    a fixed read latency with any number of bursts in flight (256 queued), as a pipelined
    memory has, in place of the model's next-cycle answer. Only the read channel; a bench
    for whether a design keeps its read rate across a latency, not a model of HBM."""
    t = f.read_text()
    i = t.index(");", t.index("module "))  + 2       # the end of the port list
    body = re.sub(AR_SIGS, r"q_axi_ar\1", t[i:])
    q = f"""
// cosim_diag --axi-lat {lat}: the read address held {lat} cycles (not part of TAPA's model)
wire [ID_WIDTH-1:0] q_axi_arid; wire [ADDR_WIDTH-1:0] q_axi_araddr; wire [7:0] q_axi_arlen;
wire [2:0] q_axi_arsize; wire [1:0] q_axi_arburst; wire q_axi_arvalid; wire q_axi_arready;
reg [ID_WIDTH+ADDR_WIDTH+12:0] dg_q [0:255]; reg [31:0] dg_t [0:255];
reg [8:0] dg_wp = 0; reg [8:0] dg_rp = 0; reg [31:0] dg_now = 0;
wire [8:0] dg_n = dg_wp - dg_rp;
assign s_axi_arready = dg_n != 9'd256;
assign q_axi_arvalid = dg_n != 9'd0 && (dg_now - dg_t[dg_rp[7:0]]) >= {lat};
assign {{q_axi_arid, q_axi_araddr, q_axi_arlen, q_axi_arsize, q_axi_arburst}} = dg_q[dg_rp[7:0]];
always @(posedge clk) begin
  dg_now <= dg_now + 1;
  if (s_axi_arvalid && s_axi_arready) begin
    dg_q[dg_wp[7:0]] <= {{s_axi_arid, s_axi_araddr, s_axi_arlen, s_axi_arsize, s_axi_arburst}};
    dg_t[dg_wp[7:0]] <= dg_now; dg_wp <= dg_wp + 1;
  end
  if (q_axi_arvalid && q_axi_arready) dg_rp <= dg_rp + 1;
end
"""
    f.write_text(t[:i] + q + body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("call_dir", type=Path)
    ap.add_argument("xo", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--top", default="dk_top")
    ap.add_argument("--every", type=int, default=5000)
    ap.add_argument("--quiet", type=int, default=20000)
    ap.add_argument("--max", type=int, default=5_000_000)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--axi-lat", type=int, default=0, help="a read latency in cycles on every "
                    "AXI RAM of the bench (axi_latency); 0: TAPA's model as it is")
    ap.add_argument("--dump", help="a task instance of the top (d_qkv_0): at the stall its "
                    "signals go to OUT/stall.vcd and every state machine not in state 1 is listed")
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    cfg = json.loads((a.call_dir / "config.json").read_text())
    for k, f in cfg["axi_to_data_file"].items():
        shutil.copy(f if Path(f).is_file() else a.call_dir / Path(f).name, a.out / Path(f).name)
        cfg["axi_to_data_file"][k] = str(a.out / Path(f).name)
    cfg["xo_path"] = str(a.xo.resolve())
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1))
    tbd = a.out / "output"
    subprocess.run(["tapa-fast-cosim", "--config-path", str(a.out / "config.json"),
                    "--tb-output-dir", str(tbd), "--no-launch-simulation"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tb = tbd / "tb.sv"
    text = tb.read_text()
    # TAPA's bench queues every register write (two a 64-bit argument, one a 32-bit one,
    # then ap_start) in two FIFOs of 64 words whose full flags it leaves unconnected: a
    # kernel with more register words than that (l1b: 95 and the start) loses the last
    # ones, ap_start among them, and never starts (a framework limitation noted by the study). This copy's FIFOs are made
    # deep enough; TAPA's own bench through the host is not, so such a kernel can only be
    # co-simulated here.
    n_wr = len(re.findall(r"s_axi_aw_write <= 1;", text))
    text, n_fix = re.subn(r"\.ADDR_WIDTH\(6\),(\s*)\.DEPTH\(64\)(\s*\) s_axi_(?:aw|w)\()",
                          r".ADDR_WIDTH(10),\1.DEPTH(1024)\2", text)
    if n_wr > 60:
        print(f"cosim_diag: {n_wr} register writes; the bench's two write FIFOs deepened "
              f"({n_fix} of 2): a MODIFIED bench (TAPA's own drops writes past 64)")
        if n_fix != 2:
            print("cosim_diag: the write FIFOs were not found: the kernel may never start")
    else:
        text = tb.read_text()
    tb.write_text(monitor(text, fifo_names(a.xo, a.top), a))
    if a.axi_lat:
        rams = sorted(tbd.glob("axi_ram_*.v"))
        for f in rams:
            axi_latency(f, a.axi_lat)
        print(f"cosim_diag: read latency {a.axi_lat} cycles on {len(rams)} AXI RAM(s): a MODIFIED bench")
    with open(a.out / "diag.log", "w") as log:
        rc = subprocess.run(["vivado", "-mode", "batch", "-source", "run_cosim.tcl"],
                            cwd=tbd / "run", stdout=log, stderr=subprocess.STDOUT).returncode
    lines = [ln for ln in (a.out / "diag.log").read_text().splitlines() if ln.startswith("DIAG")]
    ended = any("$finish called" in ln for ln in (a.out / "diag.log").read_text().splitlines())
    stall = [ln for ln in lines if "STALL" in ln or "cycle limit" in ln]
    print("\n".join(lines[-3:] if not stall else lines[lines.index(stall[0]) - 1:]))
    print("\n".join(ln for ln in lines if "ap_done at cycle" in ln))
    if stall and a.dump and (a.out / "stall.vcd").is_file():
        print("\n".join(fsm_states(a.out / "stall.vcd")))
    if stall:
        print("cosim_diag: the kernel did not finish")
        return 1
    print(f"cosim_diag: the kernel finished (vivado exit {rc}); buffers in {a.out}"
          if ended and rc == 0 else f"cosim_diag: vivado exit {rc}, see {a.out}/diag.log")
    return 0 if ended and rc == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
