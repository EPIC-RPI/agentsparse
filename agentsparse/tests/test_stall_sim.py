"""`asp harness stall` on canned RTL with Verilator (tests/data/stall/canned, written for
these tests with the port names Vitis HLS and TAPA generate): the shallow-FIFO deadlock
fails with the blocked streams and the full and empty FIFOs named; its fixed variant
passes at stall 0 and under back-pressure, the same cycles for the same seed; a task that
ignores back-pressure passes at full rate and fails under stalls; wrong, extra and
unconsumed words are told apart; a TAPA task (end-of-transaction bit) and an AXI-Stream
task without block control pass; the command's exit codes and its VCD option."""

import random
import shlex
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.harness.stall import bench, report, run
from agentsparse.hwtools.site import tool_path

CANNED = Path(__file__).parent / "data" / "stall" / "canned"
pytestmark = pytest.mark.skipif(not tool_path("verilator"),
                                reason="simulator absent: verilator not found")
G = 4  # the canned pair's group size


def hexfile(path: Path, ws) -> Path:
    path.write_text("".join(f"{w:x}\n" for w in ws))
    return path


def pair_streams(d: Path, groups: int = 4, extra_in: int = 0, seed: int = 5):
    r = random.Random(seed)
    n = groups * G
    a = [r.getrandbits(16) for _ in range(n + extra_in)]
    b = [r.getrandbits(16) for _ in range(n + extra_in)]
    o = [(3 * x + y) & 0xFFFFFFFF for x, y in zip(a[:n], b[:n], strict=True)]
    return {"a": hexfile(d / "a.hex", a), "b": hexfile(d / "b.hex", b),
            "out": hexfile(d / "o.hex", o)}, o


def check(tmp, top, streams, scalars, **kw):
    return run.check([CANNED], top, stream_files=streams, scalar_values=scalars,
                     out=tmp / f"run_{top}", **kw)


def test_the_shallow_fifo_deadlock_names_the_blocked_streams_and_fifos(tmp_path):
    streams, _ = pair_streams(tmp_path)
    rec = check(tmp_path, "cn_pair", streams, {"groups": 4}, watchdog=300)
    assert not rec["ok"]
    assert [r["verdict"] for r in rec["runs"]] == ["deadlock", "deadlock"]
    assert [(r["rate"], r["seed"]) for r in rec["runs"]] == [(0.0, 1), (0.3, 1)]
    r = rec["runs"][0]
    s = r["streams"]
    assert (s["a"]["beats"], s["a"]["waits"]) == (2, "ready")  # fa (2 deep) took two
    assert (s["b"]["beats"], s["b"]["waits"]) == (0, "ready")
    assert (s["out_r"]["beats"], s["out_r"]["waits"]) == (0, "valid")
    assert r["cycle"] - s["a"]["last_handshake"] == 301  # the watchdog, then the report
    fifo = {f["path"]: f for f in r["fifos"]}
    assert fifo["u_core.fa_U"] == {"path": "u_core.fa_U", "full": True, "empty": False,
                                   "count": 2}
    assert fifo["u_core.fb_U"]["empty"]
    assert {f["path"]: f["depth"] for f in rec["fifos"]} == {"u_core.fa_U": 2,
                                                             "u_core.fb_U": 2}
    text = (tmp_path / "run_cn_pair" / "stall.txt").read_text()
    assert "FAIL" in text and "DEADLOCK" in text
    assert "hint: FULL u_core.fa_U beside EMPTY u_core.fb_U" in text


def test_the_fixed_variant_passes_and_reports_cycles_at_stall_0_and_under_stalls(tmp_path):
    streams, _ = pair_streams(tmp_path)
    rec = check(tmp_path, "cn_pair_deep", streams, {"groups": 4}, seeds=[1, 2, 1])
    assert rec["ok"], rec["runs"]
    cyc = [r["cycles"] for r in rec["runs"]]
    assert cyc[0] > 0 and min(cyc[1:]) > cyc[0]  # back-pressure costs cycles
    assert cyc[1] == cyc[3]  # a seed reproduces its run
    for r in rec["runs"][1:]:  # the stall rate was applied to the inputs
        assert r["streams"]["a"]["stall_cycles"] > 0 and r["streams"]["b"]["stall_cycles"] > 0
    assert all(s["stall_cycles"] == 0 for s in rec["runs"][0]["streams"].values())
    assert {f["path"]: f["depth"] for f in rec["fifos"]}["u_core.fa_U"] == 4


def test_a_task_that_ignores_back_pressure_passes_at_full_rate_and_fails_under_stalls(
        tmp_path):
    streams, _ = pair_streams(tmp_path)
    rec = check(tmp_path, "cn_pair_drop", streams, {"groups": 4}, watchdog=200)
    v = [r["verdict"] for r in rec["runs"]]
    assert v == ["pass", "missing"], v
    out = rec["runs"][1]["streams"]["out_r"]
    assert out["beats"] < out["total"] and out["first_mismatch"]["index"] >= 0


def test_wrong_extra_and_unconsumed_words_are_told_apart(tmp_path):
    streams, o = pair_streams(tmp_path)
    bad = list(o)
    bad[5] ^= 1
    streams["out"] = hexfile(tmp_path / "bad.hex", bad)
    rec = check(tmp_path, "cn_pair_deep", streams, {"groups": 4}, stall=0.0)
    r = rec["runs"][0]
    assert r["verdict"] == "mismatch" and len(rec["runs"]) == 1
    assert r["streams"]["out_r"]["first_mismatch"] == {"index": 5, "got": o[5],
                                                       "want": bad[5]}
    streams["out"] = hexfile(tmp_path / "short.hex", o[:-2])
    rec = check(tmp_path, "cn_pair_deep", streams, {"groups": 4}, stall=0.0)
    assert rec["runs"][0]["verdict"] == "mismatch"
    assert rec["runs"][0]["streams"]["out_r"]["extra"] == 2
    streams, o = pair_streams(tmp_path, groups=3, extra_in=4)
    rec = check(tmp_path, "cn_pair_deep", streams, {"groups": 3}, stall=0.0)
    assert rec["runs"][0]["verdict"] == "unconsumed"
    assert rec["runs"][0]["streams"]["a"]["beats"] == 12


def test_a_tapa_task_with_its_end_of_transaction_bit(tmp_path):
    r = random.Random(9)
    words = [r.getrandbits(32) for _ in range(20)]
    words[-1] |= 1 << 32  # eot on the last word
    expect = [(w & (1 << 32)) | ((3 * w) & 0xFFFFFFFF) for w in words]
    rec = run.check([CANNED / "cn_tapa_scale.v"], "cn_tapa_scale",
                    stream_files={"in": hexfile(tmp_path / "i.hex", words),
                                  "out": hexfile(tmp_path / "o.hex", expect)},
                    scalar_values={"n": 20}, out=tmp_path / "tapa", seeds=[3])
    assert rec["ok"], rec["runs"]
    assert {s["name"]: s["dialect"] for s in rec["spec"]["streams"]} == {"in": "tapa",
                                                                         "out": "tapa"}
    assert rec["fifos"] == []


def test_an_axis_task_without_block_control(tmp_path):
    r = random.Random(4)
    data = [r.getrandbits(16) for _ in range(24)]
    ins = [((i == 23) << 16) | d for i, d in enumerate(data)]
    outs = [((i == 23) << 16) | ((d + 5) & 0xFFFF) for i, d in enumerate(data)]
    rec = run.check([CANNED / "cn_axis_add.v"], "cn_axis_add",
                    stream_files={"s": hexfile(tmp_path / "s.hex", ins),
                                  "m": hexfile(tmp_path / "m.hex", outs)},
                    scalar_values={"k": 5}, out=tmp_path / "axis", stall=0.5)
    assert rec["ok"], rec["runs"]
    assert rec["spec"]["control"] == {"style": "none"}
    assert rec["runs"][0]["cycles"] < rec["runs"][1]["cycles"]


def test_the_command_exit_codes_and_its_vcd(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    streams, _ = pair_streams(tmp_path)
    args = ["harness", "stall", str(CANNED), "--stream", f"a={streams['a']}",
            "--stream", f"b={streams['b']}", "--stream", f"out={streams['out']}",
            "--scalar", "groups=4", "--stall", "0"]
    assert cli.main([*args, "--top", "cn_pair", "--watchdog", "100",
                     "--out", str(tmp_path / "f")]) == 1
    assert "DEADLOCK" in capsys.readouterr().out
    assert cli.main([*args, "--top", "cn_pair_deep", "--vcd",
                     "--out", str(tmp_path / "p")]) == 0
    assert "PASS" in capsys.readouterr().out
    assert (tmp_path / "p" / "runs" / "stall0.00_seed1.vcd").stat().st_size > 0
    assert cli.main([*args, "--top", "cn_pair", "--scalar", "nope=1",
                     "--out", str(tmp_path / "e")]) == 2
    assert "no such scalar" in capsys.readouterr().err
    assert cli.main(["harness", "stall", str(CANNED), "--top", "cn_pair",
                     "--describe"]) == 0
    assert '"fifos_found"' in capsys.readouterr().out


# ── review fixes ────────────────────────────────────────────────────────────────────────


def copy_files(d: Path, n: int = 24, seed: int = 3):
    r = random.Random(seed)
    w = [r.getrandbits(32) for _ in range(n)]
    return {"in": hexfile(d / "ci.hex", w), "out": hexfile(d / "co.hex", w)}


def test_the_printed_trace_command_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    streams, _ = pair_streams(tmp_path)
    rec = check(tmp_path, "cn_pair", streams, {"groups": 4}, watchdog=100, stall=0.0,
                vcd=True)
    line = next(ln for ln in report.text(rec).splitlines() if "trace: asp trace" in ln)
    args = shlex.split(line.split("trace: asp ", 1)[1])
    assert cli.main(args) == 0  # as printed
    out = capsys.readouterr().out
    assert "scope TOP.asp_stall_tb" in out and "\na_read " in out and "\na_empty_n " in out


def test_a_late_extra_word_without_block_control_is_seen(tmp_path):
    r = random.Random(6)
    data = [r.getrandbits(12) for _ in range(20)]
    ins = [((i == 19) << 16) | d for i, d in enumerate(data)]
    outs = list(data) + [(1 << 16) | (sum(data) & 0xFFFF)]
    src = [CANNED / "cn_free.v"]
    full = run.check(src, "cn_axis_late", stream_files={
        "s": hexfile(tmp_path / "s.hex", ins), "m": hexfile(tmp_path / "m.hex", outs)},
        scalar_values={}, out=tmp_path / "full", stall=0.3, watchdog=300)
    assert full["ok"], full["runs"]
    assert all(r["cycles"] > 100 for r in full["runs"])
    short = run.check(src, "cn_axis_late", stream_files={
        "s": tmp_path / "s.hex", "m": hexfile(tmp_path / "ms.hex", outs[:-1])},
        scalar_values={}, out=tmp_path / "short", stall=0.0, watchdog=300)
    assert short["runs"][0]["verdict"] == "mismatch"
    assert short["runs"][0]["streams"]["m"]["extra"] == 1


def test_a_pass_needs_ap_done(tmp_path):
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_nodone",
                    stream_files=copy_files(tmp_path), scalar_values={"n": 24},
                    out=tmp_path / "r", stall=0.0, watchdog=100)
    r = rec["runs"][0]
    assert r["verdict"] == "deadlock" and r["done"] == -1
    assert r["streams"]["out_r"]["beats"] == 24  # every word arrived; ap_done did not


def test_input_gaps_are_inserted_and_only_under_stalls(tmp_path):
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_noempty",
                    stream_files=copy_files(tmp_path), scalar_values={"n": 24},
                    out=tmp_path / "r", stall=0.3)
    zero, stalled = rec["runs"]
    assert zero["verdict"] == "pass"  # no gap at stall 0: reading blind works
    assert zero["streams"]["in"]["stall_cycles"] == 0
    assert zero["streams"]["out_r"]["stall_cycles"] == 0
    assert stalled["verdict"] == "mismatch"  # a gap: it read the poison word
    assert stalled["streams"]["in"]["stall_cycles"] > 0
    got = stalled["streams"]["out_r"]["first_mismatch"]["got"]
    assert got == bench.poison(32)


def test_an_offered_input_is_never_withdrawn(tmp_path):
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_lateread",
                    stream_files=copy_files(tmp_path, n=40), scalar_values={"n": 40},
                    out=tmp_path / "r", stall=0.5, seeds=[1, 2, 3])
    assert rec["ok"], rec["runs"]


def test_output_back_pressure_is_what_a_fifo_gives(tmp_path):
    # full_n falls only after a write: a task that writes from full_n of the cycle before,
    # at most every other cycle, is right against any FIFO and must pass
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_regfull",
                    stream_files=copy_files(tmp_path, n=40), scalar_values={"n": 40},
                    out=tmp_path / "r", stall=0.5, seeds=[1, 2])
    assert rec["ok"], rec["runs"]
    assert all(r["streams"]["out_r"]["stall_cycles"] > 0 for r in rec["runs"][1:])


def test_streams_draw_independent_stalls(tmp_path):
    w = [random.Random(8).getrandbits(32) for _ in range(40)]
    files = {n: hexfile(tmp_path / f"{n}.hex", w) for n in ("x_in", "x_out", "y_in", "y_out")}
    rec = run.check([CANNED / "cn_free.v"], "cn_two_copy", stream_files=files,
                    scalar_values={}, out=tmp_path / "r", stall=0.5, seeds=[1, 2])
    assert rec["ok"], rec["runs"]
    for r in rec["runs"][1:]:
        s = r["streams"]
        assert (s["x_in"]["stall_cycles"], s["x_out"]["stall_cycles"]) != (
            s["y_in"]["stall_cycles"], s["y_out"]["stall_cycles"])


def test_ap_ctrl_chain_runs_with_ap_continue_held_high(tmp_path):
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_chain",
                    stream_files=copy_files(tmp_path), scalar_values={"n": 24},
                    out=tmp_path / "r", stall=0.3)
    assert rec["spec"]["control"]["style"] == "ap_ctrl_chain"
    assert rec["ok"], rec["runs"]


def test_a_run_leaves_nothing_in_the_current_directory(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    rec = run.check([CANNED / "cn_copy.v"], "cn_copy_chain",
                    stream_files=copy_files(tmp_path), scalar_values={"n": 24},
                    out=tmp_path / "r", stall=0.3, vcd=True)
    assert rec["ok"]
    assert list(cwd.iterdir()) == []


def test_a_detached_tapa_task_is_driven_as_tapa_drives_it(tmp_path):
    """2026-11-27: an exported detached task (``--wrap tapa --detached``: ap_ready =
    ap_start, no done) read nothing under the one-call bench, which drops ap_start at
    ap_ready; ``detached`` holds ap_start from reset and ends after the last word."""
    from agentsparse.export import rtl as export_rtl

    exp = tmp_path / "exp"
    m = export_rtl.export_rtl("asp_fifo", exp, wrap="tapa", task="t", wrap_mode="detached",
                              check=False)
    srcs = [exp / f for f in m["compile_order"]]
    r = random.Random(4)
    words = [r.getrandbits(32) for _ in range(40)]
    streams = {"push": hexfile(tmp_path / "i.hex", words),
               "pop": hexfile(tmp_path / "o.hex", words)}
    one_call = run.check(srcs, "t", stream_files=streams, scalar_values={},
                         out=tmp_path / "c", seeds=[1], watchdog=200)
    assert not one_call["ok"]  # the bench's one call: the task never reads
    rec = run.check(srcs, "t", stream_files=streams, scalar_values={}, out=tmp_path / "d",
                    seeds=[1, 2], watchdog=200, detached=True, calls=2)
    assert rec["ok"], rec["runs"]
    assert rec["spec"]["control"]["style"] == "detached"
    assert {"ap_done", "ap_ready"} <= set(rec["spec"]["unused_outputs"])
    bad = hexfile(tmp_path / "b.hex", [words[0] ^ 1, *words[1:]])
    rec = run.check(srcs, "t", stream_files={**streams, "pop": bad}, scalar_values={},
                    out=tmp_path / "f", seeds=[1], watchdog=200, detached=True)
    assert not rec["ok"] and rec["runs"][0]["verdict"] == "mismatch"


def test_a_detached_task_that_stops_after_one_batch_fails_on_the_second(tmp_path):
    """2026-11-27 (review): one batch let a detached task that stops reading after the
    expected words pass; TAPA gives it the next kernel call's words with no reset."""
    words = list(range(1, 17))
    streams = {"in": hexfile(tmp_path / "i.hex", words),
               "out": hexfile(tmp_path / "o.hex", words)}
    src = [CANNED / "cn_tapa_once.v"]
    one = run.check(src, "cn_tapa_once", stream_files=streams, scalar_values={"n": 16},
                    out=tmp_path / "one", seeds=[1], watchdog=200, detached=True)
    assert one["ok"], one["runs"]
    two = run.check(src, "cn_tapa_once", stream_files=streams, scalar_values={"n": 16},
                    out=tmp_path / "two", seeds=[1], watchdog=200, detached=True, calls=2)
    assert not two["ok"] and two["runs"][0]["verdict"] == "deadlock", two["runs"]
    assert two["runs"][0]["streams"]["in"]["beats"] == 16


def test_calls_back_to_back_must_each_move_their_own_words(tmp_path):
    """Several calls without a reset (2026-11-27): ap_start again after each ap_done, every
    call's input there from the start; a call that reads short (or ahead) of its own words
    is told even when the stream as a whole comes out right."""
    r = random.Random(2)
    words = [r.getrandbits(32) for _ in range(20)]
    expect = [(3 * w) & 0xFFFFFFFF for w in words]
    streams = {"in": hexfile(tmp_path / "i.hex", words),
               "out": hexfile(tmp_path / "o.hex", expect)}
    src = [CANNED / "cn_tapa_scale.v"]
    rec = run.check(src, "cn_tapa_scale", stream_files=streams, scalar_values={"n": 20},
                    out=tmp_path / "ok", seeds=[3], calls=3)
    assert rec["ok"] and rec["calls"] == 3, rec["runs"]
    assert all(x["calls_done"] == 3 for x in rec["runs"])
    # each call reads 10 words of its 20 (and the whole stream still comes out in 6 calls'
    # worth of reads): at the first done the input has moved 10, not 20
    rec = run.check(src, "cn_tapa_scale", stream_files=streams, scalar_values={"n": 10},
                    out=tmp_path / "short", seeds=[3], calls=2)
    r0 = rec["runs"][0]
    assert not rec["ok"] and r0["verdict"] == "crossed", r0
    assert r0["crossed"] == {"call": 0, "stream_index": 0, "words": 10}, r0
    assert "CALLS CROSSED" in report.text(rec)
    assert "call 1 ended (ap_done) with 10 words moved on stream in" in report.text(rec)


def test_each_call_can_have_its_own_words(tmp_path):
    """--stream NAME=FILE once per call (2026-11-27: a unit whose output depends on the
    calls before it, the linear engine's token count, cannot be given one call's words
    repeated)."""
    r = random.Random(8)
    calls = [[r.getrandbits(32) for _ in range(10)] for _ in range(2)]
    ins = [hexfile(tmp_path / f"i{j}.hex", c) for j, c in enumerate(calls)]
    outs = [hexfile(tmp_path / f"o{j}.hex", [(3 * w) & 0xFFFFFFFF for w in c])
            for j, c in enumerate(calls)]
    src = [CANNED / "cn_tapa_scale.v"]
    rec = run.check(src, "cn_tapa_scale", stream_files={"in": ins, "out": outs},
                    scalar_values={"n": 10}, out=tmp_path / "ok", seeds=[2], calls=2)
    assert rec["ok"], rec["runs"]
    assert [e["words"] for e in rec["streams"][0]["files"]] == [10, 10]
    rec = run.check(src, "cn_tapa_scale", stream_files={"in": ins, "out": outs[::-1]},
                    scalar_values={"n": 10}, out=tmp_path / "swap", seeds=[2], calls=2)
    assert not rec["ok"] and rec["runs"][0]["verdict"] == "mismatch"
    with pytest.raises(run.StallError, match="3 files for 2 calls"):
        run.check(src, "cn_tapa_scale", stream_files={"in": [*ins, ins[0]], "out": outs},
                  scalar_values={"n": 10}, out=tmp_path / "x", calls=2)


# ── gates: an input's next frame only after the output frame it waits for (2026-11-28) ──


def _hold_files(tmp_path, n=6):
    cmds = [10 * i for i in range(n)]
    cmds[-1] |= 1 << 31  # the last command
    return {"cmd": hexfile(tmp_path / "c.hex", cmds),
            "done": hexfile(tmp_path / "d.hex", [(c + 1) & 0xFFFFFFFF for c in cmds])}


def _with(tmp_path, src: Path, fixed: int) -> Path:
    f = tmp_path / f"{src.stem}_{fixed}.v"
    f.write_text(src.read_text().replace("#(parameter FIXED = 0)",
                                         f"#(parameter FIXED = {fixed})"))
    return f


def test_a_task_that_holds_a_word_until_the_next_command_fails_under_the_gate(tmp_path):
    """Class 1 (a stall-style pipeline over commands): with every command offered from
    the start it passes (the next command releases the held done word); offered after the
    previous done, it stalls, and the report names the held stream."""
    files = _hold_files(tmp_path)
    src = _with(tmp_path, CANNED / "cn_tapa_hold.v", 0)
    rec = run.check([src], "cn_tapa_hold", stream_files=files, scalar_values={},
                    out=tmp_path / "free", seeds=[1], watchdog=200)
    assert rec["ok"], rec["runs"]  # the blind spot: the bench offers every command at once
    rec = run.check([src], "cn_tapa_hold", stream_files=files, scalar_values={},
                    out=tmp_path / "gated", seeds=[1], watchdog=200, gates=["cmd:done"])
    assert not rec["ok"] and rec["runs"][0]["verdict"] == "deadlock"
    text = report.text(rec)
    assert "held: cmd frame 2 waits for done frame 1; the task has written 0" in text
    fixed = run.check([_with(tmp_path, CANNED / "cn_tapa_hold.v", 1)], "cn_tapa_hold",
                      stream_files=files, scalar_values={}, out=tmp_path / "fixed",
                      seeds=[1, 2], watchdog=200, gates=["auto"])
    assert fixed["ok"], fixed["runs"]
    assert fixed["gates"] == [{"in": "cmd", "out": "done", "k": 1, "how": "auto",
                               "in_last": None, "out_last": None}]
    assert "  gates: cmd->done k1 (auto)\n" in report.text(fixed)
    assert "  gates: none (every input offered from the start)" in report.text(
        run.check([src], "cn_tapa_hold", stream_files=files, scalar_values={},
                  out=tmp_path / "free2", seeds=[1], watchdog=200))
    # an explicit gate on auto's pair replaces it: two commands may run ahead, so the held
    # word is released and the run passes (the system's K, not the task's)
    rec = run.check([src], "cn_tapa_hold", stream_files=files, scalar_values={},
                    out=tmp_path / "k2", seeds=[1], watchdog=200, gates=["auto", "cmd:done:2"])
    assert rec["ok"] and [(g["k"], g["how"]) for g in rec["gates"]] == [(2, "given")]


def test_a_task_that_reads_the_answer_before_its_request_fails_under_the_gate(tmp_path):
    """Class 2 (the read scheduled before the write): with the answers offered from the
    start it passes; offered after their requests (--gate rsp:req:0), it stalls."""
    cmds = [3, 5, 9, 17]
    rsps = [100 + c for c in cmds]
    files = {"cmd": hexfile(tmp_path / "c.hex", cmds), "req": hexfile(tmp_path / "q.hex", cmds),
             "rsp": hexfile(tmp_path / "r.hex", rsps),
             "done": hexfile(tmp_path / "d.hex", [c ^ r for c, r in zip(cmds, rsps,
                                                                         strict=True)])}
    src = _with(tmp_path, CANNED / "cn_tapa_ask.v", 0)
    rec = run.check([src], "cn_tapa_ask", stream_files=files, scalar_values={},
                    out=tmp_path / "free", seeds=[1], watchdog=200)
    assert rec["ok"], rec["runs"]
    rec = run.check([src], "cn_tapa_ask", stream_files=files, scalar_values={},
                    out=tmp_path / "gated", seeds=[1], watchdog=200, gates=["rsp:req:0"])
    assert not rec["ok"] and rec["runs"][0]["verdict"] == "deadlock"
    assert "held: rsp frame 1 waits for req frame 1" in report.text(rec)
    fixed = run.check([_with(tmp_path, CANNED / "cn_tapa_ask.v", 1)], "cn_tapa_ask",
                      stream_files=files, scalar_values={}, out=tmp_path / "fixed",
                      seeds=[1, 2], watchdog=200, gates=["auto"])
    assert fixed["ok"], fixed["runs"]
    assert {(g["in"], g["out"], g["k"]) for g in fixed["gates"]} == {("cmd", "done", 1),
                                                                      ("rsp", "req", 0)}


def test_gate_arguments_are_checked(tmp_path):
    files = _hold_files(tmp_path)
    src = [CANNED / "cn_tapa_hold.v"]
    for gates, why in ((["done:cmd"], "must be an input stream"), (["cmd"], "IN:OUT"),
                       (["cmd:done:-1"], "0 or more")):
        with pytest.raises(run.StallError, match=why):
            run.check(src, "cn_tapa_hold", stream_files=files, scalar_values={},
                      out=tmp_path / "x", gates=gates)
    with pytest.raises(run.StallError, match="not a bit"):
        run.check(src, "cn_tapa_hold", stream_files=files, scalar_values={},
                  out=tmp_path / "y", gates=["cmd:done"], frames={"cmd": 40})
    with pytest.raises(run.StallError, match="gated twice"):
        run.check(src, "cn_tapa_hold", stream_files=files, scalar_values={},
                  out=tmp_path / "z", gates=["cmd:done", "cmd:done:2"])
    with pytest.raises(run.StallError, match="--frame without --gate"):
        run.check(src, "cn_tapa_hold", stream_files=files, scalar_values={},
                  out=tmp_path / "w", frames={"cmd": 31})


def test_gate_auto_pairs_indexed_and_suffixed_names_and_warns_of_the_rest():
    sp = {"streams": [{"name": n, "dir": d, "width": 32} for n, d in (
        ("cmd", "in"), ("done", "out"), ("kv_ack_0", "in"), ("kv_ack_1", "in"),
        ("kv_tok_0", "out"), ("kv_tok_1", "out"), ("qkv_r", "in"), ("sb_rsp", "in"),
        ("cmds_in", "in"), ("dones_out", "out"), ("x_rsp_2", "in"), ("x_req_3", "out"))]}
    gates, warn = run.parse_gates(sp, ["auto"], {"kv_tok_0": 31, "kv_tok_1": 31})
    assert {(g["in"], g["out"], g["k"], g["out_last"]) for g in gates} == {
        ("cmd", "done", 1, None), ("kv_ack_0", "kv_tok_0", 0, 31),
        ("kv_ack_1", "kv_tok_1", 0, 31), ("cmds_in", "dones_out", 1, None)}
    # the index must match (x_rsp_2 is not x_req_3's answer); qkv_r does not look like one
    assert [w.split()[4] for w in warn] == ["sb_rsp", "x_rsp_2"]
    assert run.gates_line(gates[:1]) == "cmd->done k1 (auto)"


def test_bad_frame_and_gate_values_exit_2(tmp_path, capsys):
    from agentsparse import cli

    files = _hold_files(tmp_path)
    base = ["harness", "stall", str(CANNED / "cn_tapa_hold.v"), "--top", "cn_tapa_hold",
            "--stream", f"cmd={files['cmd']}", "--stream", f"done={files['done']}",
            "--out", str(tmp_path / "o")]
    assert cli.main([*base, "--gate", "cmd:done", "--frame", "cmd=abc"]) == 2
    assert "not a bit number" in capsys.readouterr().err
    assert cli.main([*base, "--frame", "cmd=31"]) == 2


def test_a_roms_dat_file_beside_the_rtl_reaches_the_simulator(tmp_path):
    """Vitis HLS writes a ROM's contents to a .dat file beside the RTL and reads it with
    $readmemh relative to the simulator's working directory; the harness copies those files
    into its run directory (2026-11-28: a fused task's stall check read X from its ROM)."""
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    for f in ("cn_rom.v", "cn_rom_tbl.dat"):
        (rtl / f).write_text((CANNED / f).read_text())
    words = [5, 6, 7, 8, 9]
    rom = [0x10, 0x20, 0x30, 0x40]
    files = {"in": hexfile(tmp_path / "i.hex", words),
             "out": hexfile(tmp_path / "o.hex", [w + rom[w & 3] for w in words])}
    rec = run.check([rtl], "cn_rom", stream_files=files, scalar_values={},
                    out=tmp_path / "o", seeds=[1], watchdog=200)
    assert rec["ok"], rec["runs"]
    assert rec["roms"] == ["cn_rom_tbl.dat"]
    dat = rtl / "cn_rom_tbl.dat"

    def hashed(r):
        return {s["path"]: s["sha256"] for s in r["sources"]}.get(str(dat))
    assert hashed(rec) == run.words.sha256(dat)
    # a changed ROM in the same --out is the one simulated, and its new hash is recorded
    # (2026-11-28, a review: the run directory kept the first copy, silently)
    rom2 = [0x1, 0x2, 0x3, 0x4]
    dat.write_text("".join(f"{v:08x}\n" for v in rom2))
    files["out"] = hexfile(tmp_path / "o2.hex", [w + rom2[w & 3] for w in words])
    rec2 = run.check([rtl], "cn_rom", stream_files=files, scalar_values={},
                     out=tmp_path / "o", seeds=[1], watchdog=200)
    assert rec2["ok"], rec2["runs"]
    assert hashed(rec2) == run.words.sha256(dat) != hashed(rec)
    # an RTL directory without the ROM, in the same --out: the earlier copy is removed, not
    # simulated in its place (2026-11-28, a review: the check passed with roms=[])
    bare = tmp_path / "rtl_bare"
    bare.mkdir()
    (bare / "cn_rom.v").write_text((rtl / "cn_rom.v").read_text())
    rec3 = run.check([bare], "cn_rom", stream_files=files, scalar_values={},
                     out=tmp_path / "o", seeds=[1], watchdog=200)
    assert rec3["roms"] == [] and not (tmp_path / "o" / "runs" / "cn_rom_tbl.dat").exists()
    assert not rec3["ok"]
    # one name in two source directories: refused
    other = tmp_path / "rtl2"
    other.mkdir()
    (other / "cn_rom_tbl.dat").write_text("00000000\n" * 4)
    (other / "cn_pad.v").write_text("module cn_pad; endmodule\n")
    with pytest.raises(run.StallError, match="two ROM files named cn_rom_tbl.dat"):
        run.check([rtl, other], "cn_rom", stream_files=files, scalar_values={},
                  out=tmp_path / "o3", seeds=[1], watchdog=200)
