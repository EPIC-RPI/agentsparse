"""The stall step of `asp regress` on Verilator: an hls study whose generated RTL is the
canned pair (tests/data/stall/canned/cn_pair.v, ap_fifo ports as Vitis HLS names them)
stands in for csynth's output, with the words a C testbench writes through hls_tb_stall.h.
The shallow FIFO deadlocks: its record is a failed run (`ok` false, `deadlock_free` false)
naming the full FIFO, and the regression fails at the step; the deep FIFO passes and records
`deadlock_free` true; a wrong expected word fails the record as a mismatch; one producer
feeding both inputs in turn into channels two words deep deadlocks the pair, whose feeder
reads a group of a before any b, the record naming the stream the producer is blocked
writing. A task that reads b before a runs behind such a producer, and deadlocks only with
channels that hold no word. Also: the testbench helper writes the files the step reads and
refuses what it cannot write."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest
from test_stall_step import CANNED, G, make, regress_stall

from agentsparse.flow import hls
from agentsparse.harness.stall import run
from agentsparse.hwtools.site import tool_path

HLS_INC = Path(hls.HLS_INC)
pytestmark = pytest.mark.skipif(not tool_path("verilator"),
                                reason="simulator absent: verilator not found")


def test_the_shallow_fifo_fails_the_step_with_a_failed_record_naming_the_fifo(tmp_path):
    root = make(tmp_path, "cn_pair", "[stall]\nwatchdog = 300\n")
    out, recs = regress_stall(root)
    assert not out["ok"] and out["failed_step"] == "stall"
    [rec] = recs
    assert (rec["link"], rec["tier"], rec["harness"], rec["ok"]) == (
        "function", "sim_rtl", "stall", False)
    assert rec["metrics"]["deadlock_free"]["value"] is False
    assert rec["metrics"]["runs"]["value"] == 2 and rec["metrics"]["stall_p"]["value"] == 0.3
    assert "DEADLOCK" in rec["note"] and "FULL FIFO u_core.fa_U (2 of 2)" in rec["note"]
    assert rec["tools"]["rtl_origin"].startswith("generated (flavor hls")
    assert any(a.endswith("stall/c1/stall.json") for a in rec["artifacts"])
    assert "FULL FIFO u_core.fa_U" in out["steps"][-1]["detail"]


def test_the_deep_fifo_passes_and_records_deadlock_free(tmp_path):
    root = make(tmp_path, "cn_pair_deep", "[stall]\nseeds = [1, 2]\n")
    out, [rec] = regress_stall(root)
    assert out["ok"], out["steps"]
    assert rec["ok"] and rec["metrics"]["deadlock_free"]["value"] is True
    assert rec["metrics"]["runs"]["value"] == 3 and rec["metrics"]["max_cycles_seen"]["value"] > 0


def test_a_wrong_expected_word_fails_the_record_though_nothing_hangs(tmp_path):
    root = make(tmp_path, "cn_pair_deep", "[stall]\nstall = 0.0\n", want_bad=True)
    out, [rec] = regress_stall(root)
    assert not out["ok"] and not rec["ok"]
    assert rec["metrics"]["deadlock_free"]["value"] is True  # a mismatch, not a hang
    assert "MISMATCH" in rec["note"] and "first mismatch: out_r word 5" in rec["note"]


def test_one_producer_into_two_deep_channels_still_deadlocks_the_pair(tmp_path):
    """The pair's feeder reads G words of a, then G of b. One writer taking turns into
    channels two words deep fills b's channel while the feeder still wants a: the record
    names the stream the producer is blocked writing and its full channel. Channels a
    group deep, or the feeder's own order, pass."""
    root = make(tmp_path, "cn_pair_deep", '[stall]\nwatchdog = 300\nproducers = [["a", "b"]]\n')
    out, [rec] = regress_stall(root)
    assert not out["ok"] and not rec["ok"]
    assert "blocked writing b (its channel full, 2 of 2 words" in rec["note"]
    assert "producers: a, b (round robin, channels 2 words deep)" in rec["note"]
    root = make(tmp_path / "d", "cn_pair_deep",
                f'[stall]\nproducers = [{{ streams = ["a", "b"], depth = {G} }}]\n')
    out, [rec] = regress_stall(root)
    assert out["ok"] and rec["ok"], rec["note"]
    order = "".join(("a\n" * G + "b\n" * G) * 4)
    root = make(tmp_path / "o", "cn_pair_deep",
                '[stall]\nproducers = [{ streams = ["a", "b"], order = "order.txt" }]\n')
    (root / "build" / "default" / "vectors" / "stall" / "c1" / "order.txt").write_text(order)
    out, [rec] = regress_stall(root)
    assert out["ok"] and rec["ok"], rec["note"]


def _ba(tmp_path: Path, depth: int) -> dict:
    """cn_ba (reads b's word before a's) fed by one writer of a then b (round robin)."""
    r = random.Random(3)
    a, b = [r.getrandbits(16) for _ in range(6)], [r.getrandbits(16) for _ in range(6)]
    files = {}
    for name, ws in (("a", a), ("b", b), ("out", [x + y for x, y in zip(a, b, strict=True)])):
        files[name] = tmp_path / f"{name}.hex"
        files[name].write_text("".join(f"{w:x}\n" for w in ws))
    return run.check([CANNED / "cn_ba.v"], "cn_ba", stream_files=files,
                     scalar_values={"n": 6}, out=tmp_path / f"d{depth}", seeds=[1, 2],
                     watchdog=300, producers=[(["a", "b"], None, depth)])


def test_a_task_that_reads_b_first_runs_behind_a_real_channel(tmp_path):
    """A blocking write returns when the channel takes the word, and every Vitis HLS
    channel holds one or more: a task that reads b before a runs behind a writer of a then
    b at depth 1 and 2, and deadlocks only with channels that hold none (the first
    version modelled those alone)."""
    for depth in (1, 2):
        rec = _ba(tmp_path, depth)
        assert rec["ok"], (depth, [r["verdict"] for r in rec["runs"]])
        assert rec["producers"][0]["depth"] == depth
    rec = _ba(tmp_path, 0)
    assert not rec["ok"] and rec["runs"][0]["verdict"] == "deadlock"
    text = (tmp_path / "d0" / "stall.txt").read_text()
    assert "channels that hold no word" in text and "blocked on a" in text


@pytest.mark.skipif(not tool_path("g++"), reason="needs g++ (the C testbench helper)")
def test_the_testbench_helper_writes_the_files_the_step_reads(tmp_path):
    def build(body: str) -> subprocess.CompletedProcess:
        src = tmp_path / "tb.cpp"
        src.write_text('#include "hls_tb_stall.h"\nint main() {\n' + body
                       + "  return 0;\n}\n")
        subprocess.run([tool_path("g++"), "-std=c++17", f"-I{HLS_INC}", str(src), "-o",
                        str(tmp_path / "tb")], check=True)
        return subprocess.run([str(tmp_path / "tb")], capture_output=True, text=True)

    (tmp_path / "vec" / "edge").mkdir(parents=True)
    case = f"{tmp_path}/vec/edge"
    p = build('  std::vector<int> v = {1, -2, 300};\n'
              f'  hls_tb::stall_stream("{case}", "sum_s", v, 10);\n'
              f'  hls_tb::stall_scalar("{case}", "frames", 8);\n')
    assert p.returncode == 0, p.stderr
    out = tmp_path / "vec" / "stall" / "edge"
    assert (out / "sum_s.hex").read_text().split() == ["1", "3fe", "12c"]  # 10 bits
    assert (out / "frames.scalar").read_text().strip() == "8"
    # never cut to fit: a word over the width, or a width over 64 bits, stops the testbench
    p = build('  std::vector<int> v = {1, 1024};\n'
              f'  hls_tb::stall_stream("{case}", "x", v, 10);\n')
    assert p.returncode == 2 and "word 1 (0x400) does not fit 10 bits" in p.stderr
    p = build('  std::vector<unsigned long long> v = {5};\n'
              f'  hls_tb::stall_stream("{case}", "w", v, 100);\n')
    assert p.returncode == 2 and "width 100: from 1 to 64 bits" in p.stderr


@pytest.mark.parametrize("top, bad", [("cn_pair", False), ("cn_pair_deep", True)])
def test_a_planted_hang_or_wrong_word_caught_by_the_stall_step_reads_caught(tmp_path, top,
                                                                            bad):
    """A declared negative control whose planted fault the stall step finds (the shallow
    FIFO's deadlock; a wrong word with no hang) read NOT CAUGHT: its record carries
    deadlock_free and no bit_exact, which the control's rule did not count."""
    from agentsparse import results
    from agentsparse.flow import regress
    from agentsparse.results import controls

    extra = "[stall]\nwatchdog = 300\n" if not bad else "[stall]\nstall = 0.0\n"
    root = make(tmp_path, top, extra + '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\n',
                want_bad=bad)
    out = regress.Run(root, through="stall", only=["stall"], variant="m", echo=None).run()
    assert not out["ok"]
    [rec] = results.load(root)
    assert rec["variant"] == "m" and rec["harness"] == "stall" and not rec["ok"]
    assert controls.check_failure(rec)
    (v,) = controls.verdicts([rec], controls.declared_quiet({"negative_control": [
        {"variant": "m", "why": "w"}]}))
    assert v.state == "caught"
