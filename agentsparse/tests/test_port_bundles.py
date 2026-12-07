"""A bundle of streams, ``[stream x N]``: N valid/ready streams in one packed port group
(bit k of valid and ready, slice k of each payload port), in the header grammar, lint, the
port checkers of every cocotb run and the TAPA wrap.

2026-11-27 (found by a linear engine's study): a group of NP lane streams declared
``[stream]`` got one checker with a 1-bit valid, and the bench did not build (``Input port
connection 'valid' expects 1 bits ... generates 2 bits``); declared ``[level]`` lint refused
its ready, and the only way to build was to switch the checkers off. Now one checker per
element is bound, and the TAPA wrap makes one FIFO per element."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.flow import params, rtl
from agentsparse.lint.sv import hdrs  # the module (the package's `headers` is a function)
from agentsparse.verify import portchk

HAVE_SIM = rtl.sim_tools()["ok"]
needs_sim = pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb simulator absent")

HEADER = """// Module:     bd
// Function:   N lanes, one register stage each.
// Golden:     none (structural)
// Latency:    1 cycle
// Interfaces: lanes [stream x N]: l_valid, l_ready, l_data, l_last (stream k: bit k of
//               l_valid, l_ready, l_last, [k*8 +: 8] of l_data);
//             outs [stream x N]: m_valid, m_ready, m_data, m_last
// Parameters: N
"""
MODULE = """
`include "params.svh"

module bd (
    input  logic            clk,
    input  logic            rst_n,
    input  logic [  `N-1:0] l_valid,
    output logic [  `N-1:0] l_ready,
    input  logic [`N*8-1:0] l_data,
    input  logic [  `N-1:0] l_last,
    output logic [  `N-1:0] m_valid,
    input  logic [  `N-1:0] m_ready,
    output logic [`N*8-1:0] m_data,
    output logic [  `N-1:0] m_last
);
  for (genvar k = 0; k < `N; k++) begin : g_lane
    logic [7:0] d_q;
    logic       l_q;
    assign l_ready[k] = !m_valid[k] || m_ready[k];
    // BUG on lane 1: the payload follows ready while the lane is stalled
    assign m_data[k*8+:8] = (BUG && k == 1 && !m_ready[k]) ? 8'd0 : d_q;
    assign m_last[k] = l_q;
    always_ff @(posedge clk) begin
      if (!rst_n) m_valid[k] <= 1'b0;
      else if (l_ready[k]) m_valid[k] <= l_valid[k];
      if (l_ready[k] && l_valid[k]) begin
        d_q <= l_data[k*8+:8];
        l_q <= l_last[k];
      end
    end
  end
endmodule
"""
BENCH = '''
import os
import random

import cocotb

from agentsparse.flow.tb import Bench

N = int(os.environ.get("BD_N", "3"))
IDLE = {"l_valid": 0, "l_data": 0, "l_last": 0, "m_ready": 0}
WITHDRAW = int(os.environ.get("BD_WITHDRAW", "-1"))  # a lane whose source drops valid


@cocotb.test()
async def lanes(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = random.Random(5)
    items = [[(rng.randrange(256), int(i % 4 == 3)) for i in range(16)] for _ in range(N)]
    k_at, held, got = [0] * N, [False] * N, [[] for _ in range(N)]
    for _ in range(400):
        v = d = la = 0
        for k in range(N):
            if k_at[k] < len(items[k]):
                held[k] = (rng.random() < 0.6) if k == WITHDRAW else (
                    held[k] or rng.random() < 0.6)
                if held[k]:
                    w, last = items[k][k_at[k]]
                    v |= 1 << k
                    d |= w << (8 * k)
                    la |= last << k
        mr = rng.randrange(1 << N)
        o = await bench.peek_many({"l_valid": v, "l_data": d, "l_last": la, "m_ready": mr},
                                  ("l_ready", "m_valid", "m_data", "m_last"))
        for k in range(N):
            if (v >> k) & 1 and (o["l_ready"] >> k) & 1:
                k_at[k] += 1
                held[k] = False
            if (o["m_valid"] >> k) & 1 and (mr >> k) & 1:
                got[k].append(((o["m_data"] >> (8 * k)) & 0xFF, (o["m_last"] >> k) & 1))
        if all(len(g) == len(i) for g, i in zip(got, items)):
            break
    assert got == items
'''


def _study(tmp_path: Path, *, n: int = 3, bug: int = 0, header: str = HEADER) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "bd").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "bd"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n')
    (root / "model" / "config.py").write_text(
        f'PARAMS = {{"N": {n}}}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    (root / "hw" / "rtl" / "bd.sv").write_text(header + MODULE.replace("BUG &&", f"{bug} &&"))
    (root / "tb" / "bd" / "test_bd.py").write_text(BENCH)
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    return root


def _run(root: Path, *, n: int = 3, env: dict[str, str] | None = None,
         values: dict | None = None, build: str = "build") -> dict:
    return rtl.run_cocotb(root, "bd", rtl.sources(root), [root / "hw" / "rtl" / "gen"],
                          root / build, {"N": n} if values is None else values,
                          extra_env={"BD_N": str(n), **(env or {})})


# ── the grammar and lint ────────────────────────────────────────────────────────────────


def test_the_header_declares_a_bundle_with_its_count():
    tag = hdrs.parse_interfaces("lanes [stream x NP]: l_valid, l_ready, l_data; "
                                "w [stream x 4]: w_valid, w_ready, w_data; "
                                "one [stream]: o_valid, o_ready")
    assert not tag.problems
    assert [(g.label, g.kind, g.count) for g in tag.groups] == [
        ("lanes", "stream", "NP"), ("w", "stream", "4"), ("one", "stream", "")]
    assert hdrs.parse_interfaces("a [stream x 0]: a_valid, a_ready").problems
    assert hdrs.parse_interfaces("a [stream x]: a_valid, a_ready").problems


@pytest.mark.eda  # lint reads the closure with Verilator
def test_lint_takes_a_bundle_and_wants_its_count_to_be_a_parameter(tmp_path):
    from agentsparse import lint

    rep = lint.lint_study(_study(tmp_path / "a"), run_tools=False)
    found = [v for v in rep.violations if v.rule in ("S2", "S6") and not v.waived]
    assert not found, [v.message for v in found]
    bad = HEADER.replace("[stream x N]: m_valid", "[stream x M]: m_valid")
    rep = lint.lint_study(_study(tmp_path / "b", header=bad), run_tools=False)
    msgs = [v.message for v in rep.violations if v.rule == "S2"]
    assert any("M is not a parameter of the module" in m for m in msgs), msgs


# ── what is bound ───────────────────────────────────────────────────────────────────────


def test_a_bundle_binds_one_checker_per_element(tmp_path):
    root = _study(tmp_path)
    pl = portchk.plan(root, "bd", rtl.sources(root), values={"N": 3})
    assert [(s.name, s.direction, s.count, s.count_value) for s in pl.streams] == [
        ("l", "in", "N", 3), ("m", "out", "N", 3)]
    text = portchk.bind_text(pl)
    assert "for (genvar k = 0; k < N; k++) begin : e" in text
    assert ("bind bd asp_bundle_bd_l #(.N($bits(l_valid)), .N_DECL(3), "
            ".W_0($bits(l_data) / $bits(l_valid))") in text
    assert "asp_stream_out_chk #(.W(W), .RESET_LOW(1'b1)) u" in text
    assert "l (in, a bundle of N = 3 streams: one checker each)" in pl.note()
    log = ("[55000] %Error: asp_stream_in_chk.sv:58: Assertion failed in "
           "bd.u_asp_port_l.e[2].u.m_valid_held: 'assert' failed.")
    assert "port stream 'l'[2] of bd at 55 ns: m_valid_held" in portchk.explain(log, "bd")


@needs_sim
def test_each_element_is_checked_on_its_own(tmp_path):
    root = _study(tmp_path)
    ok = _run(root)
    assert ok["ok"], ok.get("log_tail") or ok.get("error")
    assert any("a bundle of N = 3 streams" in n for n in ok["notes"]), ok["notes"]
    bad = _run(root, env={"BD_WITHDRAW": "2"}, build="b2")
    assert not bad["ok"] and "port stream 'l'[2] of bd" in bad["error"] \
        and "m_valid_held" in bad["error"], bad.get("error")


@needs_sim
def test_the_modules_half_is_checked_per_element(tmp_path):
    r = _run(_study(tmp_path, bug=1))
    assert not r["ok"] and "port stream 'm'[1] of bd" in r["error"] \
        and "a_data_stable" in r["error"], r.get("error")


@needs_sim
def test_the_count_at_the_point_must_be_the_ports(tmp_path):
    """The header's N is the parameter; a run whose value differs from the ports' (here
    the bench's point says 4, the RTL was built for 3) stops at elaboration."""
    r = _run(_study(tmp_path), values={"N": 4})
    assert not r["ok"]
    log = Path(r["log"]).read_text()
    assert "the header declares N = 4 streams" in log, log[-2000:]


# ── the TAPA wrap: one FIFO per element ─────────────────────────────────────────────────


def _bundle_ports(n: int = 3, data: int = 8) -> list[dict]:
    ps = [{"name": "clk", "direction": "input", "width": 1},
          {"name": "rst_n", "direction": "input", "width": 1}]
    for d, s in (("input", "l"), ("output", "m")):
        o = "output" if d == "input" else "input"
        ps += [{"name": f"{s}_valid", "direction": d, "width": n},
               {"name": f"{s}_ready", "direction": o, "width": n},
               {"name": f"{s}_data", "direction": d, "width": n * data},
               {"name": f"{s}_last", "direction": d, "width": n}]
    return ps


def test_the_tapa_wrap_makes_one_fifo_per_element():
    from agentsparse.export import rtl as export_rtl
    from agentsparse.export import tapa

    p = tapa.plan(_bundle_ports(), "bd", task="t", mode="detached", names={"l": "wb"},
                  bundles={"l_valid": "N", "m_valid": "N"})
    assert [(f["fifo"], f["kind"], f["width"]) for f in p["fifos"]] == [
        ("wb_0", "istream", 9), ("wb_1", "istream", 9), ("wb_2", "istream", 9),
        ("m_0", "ostream", 9), ("m_1", "ostream", 9), ("m_2", "ostream", 9)]
    core = tapa.render(p)
    assert ".l_valid (({u_l_2_valid, u_l_1_valid, u_l_0_valid}))" not in core
    assert "({u_l_2_valid, u_l_1_valid, u_l_0_valid})" in core
    assert "({u_l_data_2, u_l_data_1, u_l_data_0})" in core
    assert "assign u_l_data_1 = wb_1_s_dout[7:0];" in core
    assert "assign u_l_last_1 = wb_1_s_dout[8];" in core
    sh = tapa.shell(p)
    assert "input [9:0] wb_2_s_dout;" in sh and "output m_0_s_write;" in sh
    assert "tapa::istream<ap_uint<9>>& wb_0, tapa::istream<ap_uint<9>>& wb_1" \
        in tapa.task_header(p)
    with pytest.raises(export_rtl.ExportUsage, match="not 3 slices of one width"):
        ports = _bundle_ports()
        ports[4]["width"] = 25  # l_data
        tapa.plan(ports, "bd", mode="detached", bundles={"l_valid": "N"})
    # frames: N output streams are not one output to count frames on
    with pytest.raises(export_rtl.ExportUsage, match="exactly one output stream"):
        tapa.plan(_bundle_ports(), "bd", mode="frames",
                  bundles={"l_valid": "N", "m_valid": "N"})


@pytest.mark.eda
@needs_sim
def test_the_exported_bundle_runs_detached_under_the_stall_harness(tmp_path):
    """The study's module exported ``--wrap tapa --detached`` (N = 3 FIFOs each way), under
    ``asp harness stall --detached --calls 2``: every element stalled on its own seed, two
    batches with no reset; a word of element 1 wrong is a mismatch on that stream only."""
    import random

    from agentsparse.export import rtl as export_rtl
    from agentsparse.harness.stall import run as stall

    root = _study(tmp_path)
    exp = tmp_path / "exp"
    m = export_rtl.export_rtl("bd", exp, root=root, wrap="tapa", task="t",
                              wrap_mode="detached", inline_includes=True)
    assert m["check"]["ok"], m["check"]
    assert [f["fifo"] for f in __import__("json").loads((exp / "wrap.json").read_text())
            ["fifos"]] == ["l_0", "l_1", "l_2", "m_0", "m_1", "m_2"]
    r = random.Random(3)
    files = {}
    for k in range(3):
        ws = [(int(i % 4 == 3) << 8) | r.randrange(256) for i in range(12)]
        for side in ("l", "m"):
            f = tmp_path / f"{side}_{k}.hex"
            f.write_text("".join(f"{w:x}\n" for w in ws))
            files[f"{side}_{k}"] = f
    srcs = [exp / f for f in m["compile_order"]]
    rec = stall.check(srcs, "t", stream_files=files, scalar_values={}, out=tmp_path / "st",
                      seeds=[1, 2], watchdog=300, detached=True, calls=2)
    assert rec["ok"], rec["runs"]
    assert {s["name"] for s in rec["spec"]["streams"]} == set(files)
    bad = tmp_path / "bad.hex"
    words = files["m_1"].read_text().split()
    bad.write_text("\n".join([words[0], f"{int(words[1], 16) ^ 1:x}", *words[2:]]) + "\n")
    rec = stall.check(srcs, "t", stream_files={**files, "m_1": bad}, scalar_values={},
                      out=tmp_path / "bad", seeds=[1], watchdog=300, detached=True, calls=2)
    run0 = rec["runs"][0]
    assert not rec["ok"] and run0["verdict"] == "mismatch"
    assert [n for n, s in run0["streams"].items() if s.get("first_mismatch")] == ["m_1"]


# ── S6 across the hierarchy: a bundle is one vector ─────────────────────────────────────


CROSS = """// Module:     cx
// Function:   Two output lanes; lane 1's valid waits for lane 0's ready (CROSS = 1).
// Golden:     none (structural)
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data;
//             outs [stream x 2]: m_valid, m_ready, m_data
// Parameters: none
module cx (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [ 7:0] in_data,
    output logic [ 1:0] m_valid,
    input  logic [ 1:0] m_ready,
    output logic [15:0] m_data
);
  logic [1:0] v_q;
  logic [7:0] d_q;
  assign in_ready   = !(|v_q) || (&m_ready);
  assign m_valid[0] = v_q[0];
  assign m_valid[1] = v_q[1] && (CROSS ? m_ready[0] : 1'b1);
  assign m_data     = {d_q, d_q};
  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= '0;
    else if (in_ready) v_q <= {2{in_valid}};
    if (in_ready && in_valid) d_q <= in_data;
  end
endmodule
"""


@pytest.mark.eda
@pytest.mark.skipif(__import__("agentsparse.hwtools.site", fromlist=["x"]).tool_path("yosys")
                    is None, reason="yosys not found")
@pytest.mark.parametrize("cross", [0, 1])
def test_s6_takes_a_bundle_as_one_vector(tmp_path, cross):
    """A lane's valid that depends combinationally on another lane's ready is an S6
    finding (S6 reads every bit of the valid against every bit of the ready)."""
    from agentsparse.lint import cone

    f = tmp_path / "cx.sv"
    f.write_text(CROSS.replace("CROSS ?", f"{cross} ?"))
    lines = [(i + 1, ln[2:]) for i, ln in enumerate(CROSS.splitlines()) if ln.startswith("//")]
    found, note = cone.check_module([f], "cx", hdrs.parse(lines), [], workdir=tmp_path)
    assert note is None, note
    s6 = [(x.port, x.ready) for x in found if x.rule == "S6"]
    assert s6 == ([("m_valid", "m_ready")] if cross else []), found


# ── review of 2026-11-27: what a bundle may not be ──────────────────────────────────────

SHARED = HEADER.replace("l_valid, l_ready, l_data, l_last (stream k: bit k of\n"
                        "//               l_valid, l_ready, l_last, [k*8 +: 8] of l_data);",
                        "l_valid, l_ready, l_data, l_last, l_tag (stream k: bit k of\n"
                        "//               l_valid, l_ready, l_last, [k*8 +: 8] of l_data);")


def _shared_study(tmp_path: Path) -> Path:
    """The lanes study with an 8-bit tag every lane shares, declared in the bundle group:
    at N = 2 its width is a multiple of N, so it would be sliced unseen."""
    root = _study(tmp_path, n=2, header=SHARED)
    rtl_f = root / "hw" / "rtl" / "bd.sv"
    rtl_f.write_text(rtl_f.read_text().replace(
        "    input  logic [  `N-1:0] l_last,",
        "    input  logic [  `N-1:0] l_last,\n    input  logic [     7:0] l_tag,"))
    return root


@pytest.mark.eda  # lint and the export read the closure with Verilator
@pytest.mark.skipif(__import__("agentsparse.hwtools.site", fromlist=["x"]).tool_path(
    "verilator") is None, reason="verilator not found: the export needs it")
def test_a_port_whose_range_does_not_name_n_is_no_member(tmp_path):
    from agentsparse import lint
    from agentsparse.export import rtl as export_rtl

    root = _shared_study(tmp_path)
    rep = lint.lint_study(root, run_tools=False)
    msgs = [v.message for v in rep.violations if v.rule == "S2"]
    assert any("the declared range of l_tag does not name N" in m for m in msgs), msgs
    pl = portchk.plan(root, "bd", rtl.sources(root), values={"N": 2})
    (lanes,) = [s for s in pl.streams if s.name == "l"]
    assert lanes.unnamed == ["l_tag"]
    assert "the declared range of l_tag does not name N" in portchk.bind_text(pl)
    with pytest.raises(export_rtl.ExportUsage, match="range of l_tag does not name N"):
        export_rtl.export_rtl("bd", tmp_path / "exp", root=root, wrap="tapa", task="t",
                              wrap_mode="detached", inline_includes=True, check=False)


@needs_sim
def test_a_shared_port_in_a_bundle_stops_the_build(tmp_path):
    r = _run(_shared_study(tmp_path), n=2)
    assert not r["ok"]
    assert "the declared range of l_tag does not name N" in Path(r["log"]).read_text()


def test_the_wrap_refuses_what_it_cannot_split_or_name():
    from agentsparse.export import rtl as export_rtl
    from agentsparse.export import tapa

    with pytest.raises(export_rtl.ExportUsage, match="l_valid, l_ready are 3 bits"):
        tapa.plan(_bundle_ports(), "bd", mode="detached", bundles={"m_valid": "N"})
    with pytest.raises(export_rtl.ExportUsage,
                       match="l_valid is 3 bits, the header declares 2 = 2 streams"):
        tapa.plan(_bundle_ports(), "bd", mode="detached",
                  bundles={"l_valid": "2", "m_valid": "N"})
    with pytest.raises(export_rtl.ExportUsage,
                       match="l_valid is 3 bits, the header declares NP = 4 streams"):
        tapa.plan(_bundle_ports(), "bd", mode="detached",
                  bundles={"l_valid": {"count": "NP", "value": 4}, "m_valid": "N"})
    with pytest.raises(export_rtl.ExportUsage, match="two FIFOs named q_1"):
        tapa.plan(_bundle_ports(), "bd", mode="detached", names={"l": "q", "m_1": "q_1"},
                  bundles={"l_valid": "N", "m_valid": "N"})
    ports = [{**q, "name": q["name"].replace("l_", "rsp_").replace("m_", "req_")}
             for q in _bundle_ports()]
    with pytest.raises(export_rtl.ExportUsage, match="cannot be a bundle"):
        tapa.plan(ports + [{"name": "start", "direction": "input", "width": 1},
                           {"name": "done", "direction": "output", "width": 1}], "bd",
                  bundles={"rsp_valid": "N", "req_valid": "N"})


@pytest.mark.eda
@needs_sim
def test_the_stall_harness_reads_an_export_that_keeps_its_headers(tmp_path):
    """The export directory as RTL: its compile order and include directories (2026-11-27:
    an export without --inline could not be read, no include directory was passed)."""
    import random

    from agentsparse.export import rtl as export_rtl
    from agentsparse.harness.stall import run as stall

    root = _study(tmp_path)
    exp = tmp_path / "exp"
    m = export_rtl.export_rtl("bd", exp, root=root, wrap="tapa", task="t",
                              wrap_mode="detached")
    assert m["check"]["ok"] and m["include_dirs"] == ["include"]
    r = random.Random(4)
    files = {}
    for k in range(3):
        ws = [(int(i % 4 == 3) << 8) | r.randrange(256) for i in range(8)]
        for side in ("l", "m"):
            f = tmp_path / f"{side}_{k}.hex"
            f.write_text("".join(f"{w:x}\n" for w in ws))
            files[f"{side}_{k}"] = f
    rec = stall.check([exp], "t", stream_files=files, scalar_values={}, out=tmp_path / "st",
                      seeds=[1], watchdog=300, detached=True)
    assert rec["ok"], rec["runs"]
