"""`asp harness stall` without tools: the interface description derived from port lists of
the three dialects (port lists as Vitis HLS 2023.2 and TAPA 0.1.20250815 generate them),
its checks, the FIFO finder, the tree reader on a canned Verilator tree, stream files,
binding, the generated bench's text and the report parser and text on canned report
lines. The simulations are in test_stall_sim.py (canned RTL, Verilator) and
test_stall_hls.py (Vitis HLS's RTL of tests/data/stall/pair)."""

import json

import pytest

from agentsparse import cli
from agentsparse.harness.stall import bench, fifos, ports, report, run, spec, words
from agentsparse.harness.stall.ports import Design, Instance, Port, StallError


def P(name, d, w=1):
    return Port(name, d, w)


# pair_top's ports as Vitis HLS 2023.2 writes them (tests/data/stall/pair)
HLS_PORTS = [P("a_dout", "in", 32), P("a_empty_n", "in"), P("a_read", "out"),
             P("b_dout", "in", 32), P("b_empty_n", "in"), P("b_read", "out"),
             P("out_r_din", "out", 32), P("out_r_full_n", "in"), P("out_r_write", "out"),
             P("groups", "in", 32), P("ap_clk", "in"), P("ap_rst", "in"),
             P("ap_start", "in"), P("ap_done", "out"), P("ap_ready", "out"),
             P("ap_idle", "out")]
# a TAPA leaf task's ports (FpNb of tests/data/floorplan/tapa_real as TAPA compiles it)
TAPA_PORTS = [P("ap_clk", "in"), P("ap_rst_n", "in"), P("ap_start", "in"),
              P("ap_done", "out"), P("ap_idle", "out"), P("ap_ready", "out"),
              P("in_s_dout", "in", 33), P("in_s_empty_n", "in"), P("in_s_read", "out"),
              P("in_peek_dout", "in", 33), P("in_peek_empty_n", "in"),
              P("in_peek_read", "out"), P("out_s_din", "out", 33), P("out_s_full_n", "in"),
              P("out_s_write", "out"), P("out_peek", "in", 33), P("n", "in", 32)]
AXIS_PORTS = [P("ap_clk", "in"), P("ap_rst_n", "in"), P("s_TDATA", "in", 16),
              P("s_TLAST", "in"), P("s_TVALID", "in"), P("s_TREADY", "out"),
              P("m_TDATA", "out", 16), P("m_TLAST", "out"), P("m_TVALID", "out"),
              P("m_TREADY", "in"), P("k", "in", 16)]


def fifo_inst(path, module, depth=None, count=True):
    ps = [P("clk", "in"), P("if_full_n", "out"), P("if_empty_n", "out"),
          P("if_din", "in", 32)] + ([P("if_num_data_valid", "out", 3)] if count else [])
    return Instance(path, module, ps, {"DEPTH": depth} if depth is not None else {})


def by_name(sp):
    return {s["name"]: s for s in sp["streams"]}


def test_vitis_hls_ap_fifo_ports_give_three_streams_a_scalar_and_ap_ctrl_hs():
    sp = spec.derive(Design("pair_top", HLS_PORTS, []))
    s = by_name(sp)
    assert set(s) == {"a", "b", "out_r"}
    assert s["a"] == {"name": "a", "dir": "in", "dialect": "ap_fifo", "width": 32,
                      "data": ["a_dout"], "valid": "a_empty_n", "ready": "a_read",
                      "drive": {}}
    assert (s["out_r"]["dir"], s["out_r"]["valid"], s["out_r"]["ready"]) == (
        "out", "out_r_write", "out_r_full_n")
    assert sp["reset"] == {"port": "ap_rst", "active_low": False}
    assert sp["control"]["style"] == "ap_ctrl_hs" and sp["control"]["ready"] == "ap_ready"
    assert sp["scalars"] == [{"name": "groups", "port": "groups", "width": 32}]
    assert sp["unused_outputs"] == ["ap_idle"]
    spec.check(sp, Design("pair_top", HLS_PORTS, []))
    # the C name of a renamed keyword argument finds the stream
    assert spec.stream_named(sp, "out")["name"] == "out_r"


def test_ap_fifo_arguments_ending_in_s_keep_their_names():
    """A Vitis HLS argument named ``kv_s`` has ports ``kv_s_dout`` ..., TAPA's naming of a
    stream ``kv``; without TAPA's peek copies it is the ap_fifo stream ``kv_s``."""
    ports = [P("kv_s_dout", "in", 24), P("kv_s_empty_n", "in"), P("kv_s_read", "out"),
             P("sum_s_din", "out", 18), P("sum_s_full_n", "in"), P("sum_s_write", "out"),
             P("frames", "in", 32), P("ap_clk", "in"), P("ap_rst", "in"),
             P("ap_start", "in"), P("ap_done", "out"), P("ap_ready", "out"),
             P("ap_idle", "out")]
    sp = spec.derive(Design("t_gen_t", ports, []))
    assert {s["name"]: s["dialect"] for s in sp["streams"]} == {"kv_s": "ap_fifo",
                                                                "sum_s": "ap_fifo"}
    spec.check(sp, Design("t_gen_t", ports, []))
    # one peek copy marks the whole top as TAPA
    sp = spec.derive(Design("FpNb", TAPA_PORTS, []))
    assert {s["name"]: s["dialect"] for s in sp["streams"]} == {"in": "tapa", "out": "tapa"}


def test_tapa_ports_give_streams_with_their_peek_copies_driven():
    sp = spec.derive(Design("FpNb", TAPA_PORTS, []))
    s = by_name(sp)
    assert s["in"]["dialect"] == "tapa" and s["in"]["width"] == 33
    assert s["in"]["drive"] == {"in_peek_dout": "data", "in_peek_empty_n": "valid"}
    assert s["out"]["drive"] == {"out_peek": 0}
    assert (s["out"]["valid"], s["out"]["ready"]) == ("out_s_write", "out_s_full_n")
    assert sp["reset"] == {"port": "ap_rst_n", "active_low": True}
    assert [x["name"] for x in sp["scalars"]] == ["n"]
    assert sp["unused_outputs"] == ["ap_idle", "in_peek_read"]  # listed as not checked
    spec.check(sp, Design("FpNb", TAPA_PORTS, []))


def test_axis_ports_give_a_word_of_the_side_channels_then_tdata():
    sp = spec.derive(Design("cn_axis_add", AXIS_PORTS, []))
    s = by_name(sp)
    assert s["s"]["data"] == ["s_TLAST", "s_TDATA"] and s["s"]["width"] == 17
    assert s["m"]["dir"] == "out" and s["m"]["valid"] == "m_TVALID"
    assert sp["control"] == {"style": "none"}
    spec.check(sp, Design("cn_axis_add", AXIS_PORTS, []))


def test_derive_refuses_what_it_cannot_read():
    with pytest.raises(StallError, match="no stream interface"):
        spec.derive(Design("t", [P("ap_clk", "in"), P("x", "in", 8), P("y", "out", 8)], []))
    with pytest.raises(StallError, match="no clock"):
        spec.derive(Design("t", [P("a_dout", "in", 8), P("a_empty_n", "in"),
                                 P("a_read", "out")], []))
    with pytest.raises(StallError, match="inout"):
        spec.derive(Design("t", [P("ap_clk", "in"), P("pad", "inout")], []))


def test_check_names_each_port_that_does_not_fit():
    d = Design("pair_top", HLS_PORTS, [])
    sp = spec.derive(d)
    bad = json.loads(json.dumps(sp))
    a = by_name(bad)["a"]
    a["valid"] = "a_read"  # an output where the task needs an input
    a["width"] = 31
    bad["scalars"] = []  # groups no longer driven
    with pytest.raises(StallError) as e:
        spec.check(bad, d)
    msg = str(e.value)
    assert "a_read is an output" in msg and "width 31" in msg
    assert "does not drive: a_empty_n, groups" in msg


def test_fifos_are_found_by_their_ports_with_depth_from_the_parameter_or_the_name():
    d = Design("t", [], [
        fifo_inst("fa_U", "pair_top_fifo_w32_d2_S", depth=2),
        fifo_inst("x.fb_U", "pair_top_fifo_w32_d16_S", count=False),
        fifo_inst("start_for_c_U", "pair_top_start_for_c_U0", depth=2),
        Instance("feed_U0", "pair_top_feed", [P("ap_clk", "in")])])
    got = {f.path: f for f in fifos.find(d)}
    assert set(got) == {"fa_U", "x.fb_U", "start_for_c_U"}
    assert got["fa_U"].depth == 2 and got["fa_U"].has_count and got["fa_U"].width == 32
    assert got["x.fb_U"].depth == 16 and not got["x.fb_U"].has_count
    assert got["start_for_c_U"].start and not got["fa_U"].start


def test_a_block_ram_fifo_is_as_deep_as_its_name_says():
    """Vitis HLS's block-RAM FIFO of a depth-1,000 stream has DEPTH = 999 and holds DEPTH +
    1 words: the name's _d1000 is its depth, so a full one reads "1000 of 1000"."""
    d = Design("t", [], [fifo_inst("val_s_U", "t_fifo_w16_d1000_A", depth=999),
                         fifo_inst("u_f", "fifo", depth=4)])
    got = {f.path: f.depth for f in fifos.find(d)}
    assert got == {"val_s_U": 1000, "u_f": 4}


def _var(name, direction, rng=None, vtype="PORT", addr="(T)"):
    return {"type": "VAR", "name": name, "origName": name, "varType": vtype,
            "direction": direction, "dtypep": addr}


def test_the_tree_reader_takes_ports_cells_generate_blocks_and_parameters():
    tree = {"type": "NETLIST", "modulesp": [
        {"type": "MODULE", "name": "top", "origName": "top", "level": 1, "stmtsp": [
            _var("ap_clk", "INPUT"), _var("d", "INPUT", addr="(W)"),
            _var("q", "OUTPUT", addr="(W)"), _var("w", "NONE", vtype="WIRE"),
            {"type": "CELL", "name": "u_f", "origName": "u_f", "modp": "(F)"},
            {"type": "BEGIN", "name": "g", "stmtsp": [
                {"type": "CELL", "name": "___05Fx", "origName": "__x", "modp": "(F)"}]}]},
        {"type": "MODULE", "name": "fifo__D4", "origName": "fifo", "level": 2,
         "addr": "(F)", "stmtsp": [
             _var("if_full_n", "OUTPUT", vtype="WIRE"),  # an ANSI port
             _var("if_empty_n", "OUTPUT", vtype="WIRE"),
             {"type": "VAR", "name": "DEPTH", "varType": "GPARAM", "direction": "NONE",
              "valuep": [{"type": "CONST", "name": "32'sh4"}]}]}],
        "typeTablep": [{"type": "BASICDTYPE", "addr": "(T)", "range": None},
                       {"type": "BASICDTYPE", "addr": "(W)", "range": "32:0"}]}
    d = ports.from_tree(tree, "top", stop=fifos.is_fifo)
    assert [(p.name, p.direction, p.width) for p in d.ports] == [
        ("ap_clk", "in", 1), ("d", "in", 33), ("q", "out", 33)]
    assert [(i.path, i.module, i.params) for i in d.instances] == [
        ("u_f", "fifo", {"DEPTH": 4}), ("g.__x", "fifo", {"DEPTH": 4})]
    assert [f.depth for f in fifos.find(d)] == [4, 4]
    assert ports.const_value({"type": "CONST", "name": "8'hff"}) == 255
    assert ports.const_value({"type": "CONST", "name": "1'bx"}) is None
    with pytest.raises(StallError, match="top module nope"):
        ports.from_tree(tree, "nope")


def test_stream_files_are_read_checked_and_normalised(tmp_path):
    f = tmp_path / "s.hex"
    f.write_text("# a comment\n0x1f\n\n  2a \n// another\n1_0000\n")
    assert words.read(f, 17, "s") == [0x1F, 0x2A, 0x10000]
    with pytest.raises(StallError, match="does not fit 16 bits"):
        words.read(f, 16, "s")
    f.write_text("zz\n")
    with pytest.raises(StallError, match="not a hex word"):
        words.read(f, 8, "s")
    out = tmp_path / "n.hex"
    words.write(out, [1, 0x1FFFF], 17)
    assert out.read_text() == "00001\n1ffff\n"


def test_binding_wants_every_stream_and_scalar_once_and_in_range(tmp_path):
    sp = spec.derive(Design("pair_top", HLS_PORTS, []))
    for n in ("a", "b", "o"):
        (tmp_path / f"{n}.hex").write_text("1\n2\n")
    files = {"a": tmp_path / "a.hex", "b": tmp_path / "b.hex"}
    with pytest.raises(StallError, match="missing: out_r"):
        run.bind(sp, files, {"groups": 1}, tmp_path / "o1")
    files["out"] = tmp_path / "o.hex"  # the C name of out_r
    with pytest.raises(StallError, match="--stream zz: no such stream"):
        run.bind(sp, {**files, "zz": tmp_path / "a.hex"}, {"groups": 1}, tmp_path / "o2")
    with pytest.raises(StallError, match=r"scalars without a value .*: groups"):
        run.bind(sp, files, {}, tmp_path / "o3")
    with pytest.raises(StallError, match="does not fit 32 bits"):
        run.bind(sp, files, {"groups": 1 << 32}, tmp_path / "o4")
    counts, norm, values, entries = run.bind(sp, files, {"groups": 3}, tmp_path / "o5")
    assert counts == {"a": 2, "b": 2, "out_r": 2} and values == {"groups": 3}
    assert norm["out_r"].endswith("streams/out_r.hex")
    assert [e["words"] for e in entries] == [2, 2, 2]


def _bench(ports_, top, found=(), counts=None):
    d = Design(top, ports_, list(found))
    sp = spec.derive(d)
    counts = counts or {s["name"]: 3 for s in sp["streams"]}
    files = {s["name"]: f"/x/{s['name']}.hex" for s in sp["streams"]}
    values = {sc["port"]: 7 for sc in sp["scalars"]}
    widths = {p.name: p.width for p in ports_}
    return bench.generate(sp, widths, counts, files, values, fifos.find(d))


def test_the_bench_drives_every_port_and_reads_fifos_by_hierarchical_name():
    sv = _bench(HLS_PORTS, "pair_top", [fifo_inst("u_core.fa_U", "f_d2_S", 2),
                                         fifo_inst("fb_U", "f_d2_S", 2, count=False)])
    assert "pair_top dut (" in sv and ".a_dout(a_dout)" in sv
    assert "assign ap_rst = asp_rst;" in sv and "assign groups = 32'd7;" in sv
    assert "assign ap_start = asp_start_q;" in sv
    assert '$readmemh("/x/a.hex", asp_mem_0);' in sv
    assert "dut.u_core.fa_U.if_full_n, dut.u_core.fa_U.if_empty_n, " \
           "dut.u_core.fa_U.if_num_data_valid" in sv
    assert "dut.fb_U.if_full_n, dut.fb_U.if_empty_n, -1" in sv
    assert "assign out_r_full_n = asp_r_2;" in sv
    assert "asp_finish((asp_done_seen ? \"missing\" : \"deadlock\"));" in sv


def test_the_bench_of_tapa_and_axis_tasks():
    sv = _bench(TAPA_PORTS, "FpNb")
    assert "assign ap_rst_n = !asp_rst;" in sv
    assert "assign in_peek_dout = asp_word_0;" in sv
    assert "assign in_peek_empty_n = asp_v_0;" in sv
    assert "assign out_peek = 33'd0;" in sv
    sv = _bench(AXIS_PORTS, "cn_axis_add", counts={"m": 0, "s": 2})
    assert "assign {s_TLAST, s_TDATA} = asp_word_0;" in sv
    assert "wire [16:0] asp_word_1 = {m_TLAST, m_TDATA};" in sv
    assert "asp_start_q <= 1'b0;" in sv and "assign ap_start" not in sv
    assert '"deadlock"' in sv and '"missing"' not in sv
    assert "asp_mem_1 [0:0]" in sv and "/x/m.hex" not in sv  # no words: no $readmemh
    assert "ctx->traceEverOn(true);" in bench.main_cpp(True)
    assert "traceEverOn" not in bench.main_cpp(False)


DEADLOCK_LINES = """verdict deadlock
cycle 516
start 10
done -1
quiet 500
thr 19661
seed 1
in a 2 32 15 1 1 3
in b 0 32 -1 1 1 1
out out_r 0 32 -1 0 0 0 0 -1 00000000 00000000 120
fifo fa_U 0 1 2
fifo fb_U 1 0 0
fifo start_for_combine_U0_U 1 1 -1
"""


def test_report_lines_give_what_each_stream_waits_on_and_the_fifo_states(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text(DEADLOCK_LINES)
    r = report.parse(f)
    assert r["verdict"] == "deadlock" and r["cycles"] is None
    assert r["streams"]["a"] == {"dir": "in", "beats": 2, "total": 32,
                                 "last_handshake": 15, "waits": "ready", "stall_cycles": 3}
    assert r["streams"]["out_r"]["waits"] == "valid"
    assert r["fifos"][0] == {"path": "fa_U", "full": True, "empty": False, "count": 2}
    assert r["fifos"][2]["count"] is None
    r.update(rate=0.3, seed=1)
    info = {"fa_U": {"depth": 2, "module": "m_d2_S"}, "fb_U": {"depth": 2},
            "start_for_combine_U0_U": {"depth": 2, "start": True}}
    text = "\n".join(report.run_text(r, info, 500))
    assert "DEADLOCK at cycle 516: no handshake for 500 cycles (started at cycle 10; " \
           "ap_done not seen)" in text
    assert "ready: the task does not read it" in text
    assert "valid: the task does not write it" in text
    assert "FULL (2 of 2)" in text and "hint: FULL fa_U beside EMPTY fb_U:" in text
    assert "start_for" not in text.split("hint:")[1]  # a start FIFO is no data channel


def test_report_lines_of_a_mismatch_and_of_a_pass(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("verdict mismatch\ncycle 99\nstart 10\ndone 60\nquiet 0\nthr 0\nseed 1\n"
                 "out o 8 8 58 0 0 1 2 3 0000002a 0000002b 0\n")
    r = report.parse(f)
    assert r["cycles"] == 50
    assert r["streams"]["o"]["first_mismatch"] == {"index": 3, "got": 42, "want": 43}
    r.update(rate=0.0, seed=1)
    text = "\n".join(report.run_text(r, {}, 100))
    assert "first mismatch at word 3: got 0x2a, want 0x2b (2 words differ)" in text
    assert "1 words more than expected" in text
    f.write_text("verdict pass\ncycle 99\nstart 10\ndone -1\nquiet 0\nthr 0\nseed 1\n"
                 "out o 8 8 50 0 0 0 0 -1 xxxxxxxx 00000000 0\n")
    r = report.parse(f)
    assert r["cycles"] == 40  # ap_ctrl_none: to the last output word
    rec = {"top": "t", "ok": True, "watchdog": 100, "fifos": [],
           "runs": [{**r, "rate": 0.0, "seed": 1}]}
    assert report.text(rec).splitlines()[-1].endswith("stall 0.00 seed 1: 40")
    f.write_text("cycle 3\n")
    with pytest.raises(StallError, match="no verdict"):
        report.parse(f)


def test_arguments_are_refused_before_any_tool_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run.threshold(0.3) == 19661 and run.threshold(0) == 0
    with pytest.raises(StallError, match="a probability"):
        run.check([tmp_path], "t", stream_files={}, scalar_values={}, out=tmp_path,
                  stall=1.0)
    with pytest.raises(StallError, match="no .v or .sv"):
        run.check([tmp_path], "t", stream_files={}, scalar_values={}, out=tmp_path / "o")
    assert cli.main(["harness", "stall", str(tmp_path), "--top", "t", "--stream", "a",
                     "--out", str(tmp_path / "o")]) == 2
    assert "expected NAME=VALUE" in capsys.readouterr().err
    assert cli.main(["harness", "stall", str(tmp_path), "--top", "t"]) == 2
    assert "--out DIR is required" in capsys.readouterr().err


# ── fixes found by a review: each test below failed before its fix ──────────────────────


def test_asp_trace_says_no_signal_matched_instead_of_failing():
    from agentsparse.flow import trace

    t = {"file": "x.vcd", "scope": "TOP", "clock": "clk", "cycles": [3, 4, 5], "focus": 4,
         "last_cycle": 9, "signals": [], "omitted": 0, "truncated": False, "globs": []}
    lines = trace.render(t)
    assert any("no signal matched" in ln for ln in lines)


def test_the_printed_trace_command_names_the_bench_scope(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text(DEADLOCK_LINES)
    r = {**report.parse(f), "rate": 0.0, "seed": 1, "vcd": "/x/run.vcd"}
    line = next(ln for ln in report.run_text(r, {}, 500) if "trace:" in ln)
    assert f"asp trace /x/run.vcd --scope {bench.TB} --around 15" in line


def test_scalar_results_and_occupancy_ports_are_refused_without_a_description():
    with_result = HLS_PORTS + [P("res", "out", 32), P("res_ap_vld", "out")]
    with pytest.raises(StallError) as e:
        spec.derive(Design("pair_top", with_result, []))
    assert "res, res_ap_vld" in str(e.value) and "--spec" in str(e.value)
    with_occ = HLS_PORTS + [P("a_num_data_valid", "in", 2), P("a_fifo_cap", "in", 2)]
    with pytest.raises(StallError) as e:
        spec.derive(Design("pair_top", with_occ, []))
    assert "a_num_data_valid, a_fifo_cap" in str(e.value)
    # given in a description, with the values the designer chose, they run
    sp = spec.derive(Design("pair_top", HLS_PORTS, []))
    sp["unused_outputs"] += ["res", "res_ap_vld"]
    by_name(sp)["a"]["drive"] = {"a_num_data_valid": 1, "a_fifo_cap": 2}
    spec.check(sp, Design("pair_top", with_result + with_occ[len(HLS_PORTS):], []))


def test_check_refuses_a_task_output_the_description_does_not_place():
    d = Design("pair_top", HLS_PORTS + [P("res", "out", 32)], [])
    sp = spec.derive(Design("pair_top", HLS_PORTS, []))
    with pytest.raises(StallError, match="task outputs the description does not place: res"):
        spec.check(sp, d)


def test_the_report_names_what_is_not_checked_and_the_constants_driven():
    sp = spec.derive(Design("pair_top", HLS_PORTS, []))
    by_name(sp)["a"]["drive"] = {"a_fifo_cap": 2}
    rec = {"top": "pair_top", "ok": True, "watchdog": 100, "fifos": [], "spec": sp,
           "runs": []}
    text = report.text(rec)
    assert "outputs not checked: ap_idle" in text
    assert "inputs held constant: a_fifo_cap = 2" in text


def test_an_empty_expected_file_is_refused_without_block_control(tmp_path):
    sp = spec.derive(Design("cn_axis_add", AXIS_PORTS, []))
    (tmp_path / "s.hex").write_text("1\n")
    (tmp_path / "m.hex").write_text("")
    with pytest.raises(StallError, match="no expected words"):
        run.bind(sp, {"s": tmp_path / "s.hex", "m": tmp_path / "m.hex"}, {"k": 1},
                 tmp_path / "o")


def test_cycles_of_a_free_running_pass_ignore_streams_without_a_handshake(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("verdict pass\ncycle 99\nstart 10\ndone -1\nquiet 0\nthr 0\nseed 1\n"
                 "out o 3 3 50 0 0 0 0 -1 0 0 0\nout p 0 0 -1 0 0 0 0 -1 0 0 0\n")
    assert report.parse(f)["cycles"] == 40
    f.write_text("verdict pass\ncycle 99\nstart 10\ndone -1\nquiet 0\nthr 0\nseed 1\n"
                 "out p 0 0 -1 0 0 0 0 -1 0 0 0\n")
    assert report.parse(f)["cycles"] is None  # no output word at all: no length, not -11


def test_the_hint_leaves_out_scalar_copies_and_the_report_suggests_the_watchdog(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text(DEADLOCK_LINES + "fifo groups_c_U 1 0 0\n")
    r = {**report.parse(f), "rate": 0.0, "seed": 1}
    info = {"fa_U": {"depth": 2}, "fb_U": {"depth": 2},
            "groups_c_U": {"depth": 2, "scalar": True}}
    text = "\n".join(report.run_text(r, info, 500))
    hint = text.split("hint:")[1]
    assert "fb_U" in hint and "groups_c_U" not in hint
    assert "--watchdog" in text
    found = fifos.find(Design("pair_top", HLS_PORTS,
                              [fifo_inst("groups_c_U", "f_d2_S", 2), fifo_inst("fa_U", "f", 2)]))
    assert [(f.path, f.scalar) for f in found] == [("groups_c_U", True), ("fa_U", False)]


def test_a_tdata_only_file_of_a_stream_with_side_channels_is_noted(tmp_path):
    sp = spec.derive(Design("cn_axis_add", AXIS_PORTS, []))
    (tmp_path / "s.hex").write_text("1\n2\n")
    (tmp_path / "m.hex").write_text("1\n")
    widths = {p.name: p.width for p in AXIS_PORTS}
    *_, entries = run.bind(sp, {"s": tmp_path / "s.hex", "m": tmp_path / "m.hex"},
                           {"k": 1}, tmp_path / "o", widths)
    note = {e["name"]: e.get("note") for e in entries}
    assert "{s_TLAST, s_TDATA}" in note["s"] and "no word sets" in note["s"]
