"""The regression of `asp harness stall` on RTL Vitis HLS generated: the two variants of
tests/data/stall/pair (pair.cpp, written for this test: two input streams into a consumer
through internal FIFOs; fa 2 deep deadlocks in RTL, fa 8 deep is the fix), built with C
simulation and C synthesis by build.py. C simulation passes both; the harness must FAIL
the first, at stall 0 and under stalls, naming the blocked streams and fa FULL beside fb
EMPTY, and PASS the second with its cycles at both rates. Also, when the floorplan
check's TAPA work directory is at hand (ASP_FP_TAPA_WORK, tests/test_floorplan_tapa.py),
a real TAPA leaf task (FpNb) under stalls.

The tests run Verilator only (tier: sim, merge gate) on RTL built beforehand; building it
needs Vitis HLS in a host slot (build.py, about a minute), and the tests skip when it is
not at hand. The output carries Vitis HLS's generated RTL and is never committed: build
it into scratch and point the test at it::

    python tests/data/stall/pair/build.py <scratch>/pair
    ASP_STALL_HLS_WORK=<scratch>/pair python -m pytest tests/test_stall_hls.py
"""

import json
import os
import random
from pathlib import Path

import pytest

from agentsparse.harness.stall import run
from agentsparse.hwtools.site import tool_path

WORK = Path(os.environ["ASP_STALL_HLS_WORK"]) if os.environ.get("ASP_STALL_HLS_WORK") else None
READY = WORK is not None and all((WORK / v / "rtl" / "pair_top.v").is_file()
                                 for v in ("shallow", "deep"))
TAPA = Path(os.environ["ASP_FP_TAPA_WORK"]) if os.environ.get("ASP_FP_TAPA_WORK") else None
needs_sim = pytest.mark.skipif(not tool_path("verilator"),
                               reason="simulator absent: verilator not found")
# the reasons name no vendor tool: these tests start none (the RTL is built beforehand)
needs_hls = pytest.mark.skipif(not READY, reason="needs the pair task's generated RTL "
                               "(tests/data/stall/pair/build.py; ASP_STALL_HLS_WORK)")
pytestmark = pytest.mark.sim


def _check(variant: str, tmp: Path) -> dict:
    s = WORK / variant / "streams"
    return run.check([WORK / variant / "rtl"], "pair_top",
                     stream_files={"a": s / "a.hex", "b": s / "b.hex", "out": s / "out.hex"},
                     scalar_values={"groups": 4}, out=tmp / variant, stall=0.3,
                     seeds=[1, 2], watchdog=1000)


@needs_sim
@needs_hls
def test_c_simulation_passes_both_variants():
    for v in ("shallow", "deep"):
        assert json.loads((WORK / v / "csim.json").read_text())["ok"], v


@needs_sim
@needs_hls
def test_the_shallow_fifo_fails_with_the_blocked_streams_and_fifos_named(tmp_path):
    rec = _check("shallow", tmp_path)
    assert not rec["ok"]
    assert [(r["rate"], r["verdict"]) for r in rec["runs"]] == [
        (0.0, "deadlock"), (0.3, "deadlock"), (0.3, "deadlock")]
    fifo = {f["path"]: f for f in rec["fifos"]}
    assert fifo["fa_U"]["depth"] == 2 and fifo["fb_U"]["depth"] == 2
    for r in rec["runs"]:
        s = r["streams"]
        assert s["a"]["waits"] == "ready" and s["a"]["beats"] < s["a"]["total"]
        assert s["b"]["waits"] == "ready" and s["b"]["beats"] == 0
        assert s["out_r"]["waits"] == "valid" and s["out_r"]["beats"] == 0
        state = {f["path"]: f for f in r["fifos"]}
        assert state["fa_U"]["full"] and state["fb_U"]["empty"]
    text = (tmp_path / "shallow" / "stall.txt").read_text()
    assert "hint: FULL fa_U beside EMPTY fb_U:" in text  # not the scalar copy groups_c_U
    assert fifo["groups_c_U"]["scalar"] and fifo["start_for_combine_U0_U"]["start"]


@needs_sim
@needs_hls
def test_the_deep_fifo_passes_with_its_cycles_at_both_rates(tmp_path):
    rec = _check("deep", tmp_path)
    assert rec["ok"], rec["runs"]
    cyc = [r["cycles"] for r in rec["runs"]]
    assert all(c > 0 for c in cyc) and min(cyc[1:]) > cyc[0]
    assert {f["path"]: f["depth"] for f in rec["fifos"]}["fa_U"] == 8


@needs_sim
@pytest.mark.skipif(TAPA is None or not (TAPA / "rtl" / "hdl" / "FpNb.v").is_file(),
                    reason="needs the floorplan check's TAPA work directory "
                    "(tests/data/floorplan/tapa_real/build.py; ASP_FP_TAPA_WORK)")
def test_a_real_tapa_leaf_task_under_stalls(tmp_path):
    hdl = TAPA / "rtl" / "hdl"
    srcs = [hdl / "FpNb.v", *sorted(hdl.glob("FpNb_*.v"))]
    r = random.Random(2)
    words = [r.getrandbits(32) for _ in range(40)]
    (tmp_path / "i.hex").write_text("".join(f"{w:x}\n" for w in words))
    (tmp_path / "o.hex").write_text("".join(f"{(3 * w) & 0xFFFFFFFF:x}\n" for w in words))
    rec = run.check(srcs, "FpNb", stream_files={"in": tmp_path / "i.hex",
                                                "out": tmp_path / "o.hex"},
                    scalar_values={"n": 40}, out=tmp_path / "fpnb", stall=0.4)
    assert rec["ok"], rec["runs"]
    assert {s["dialect"] for s in rec["spec"]["streams"]} == {"tapa"}


# ── the gate on a real request/answer task (2026-11-28) ──────────────────────────────────
#
# A decode kernel's d_qkv task (its study, built with `asp regress --through
# sim_rtl` in a scratch clone with ASP_BUILD_DIR set) read each acknowledgement before it
# had written the token it acknowledges; the study's first RTL bench offered every input
# at once and passed, the kernel's co-simulation hung. ASP_STALL_GATE_PRE / _POST: the
# build's ``default`` directory (``hls/rtl``, ``vectors/trace``) before and after its fix.

GATE_PTS = {p: Path(os.environ[f"ASP_STALL_GATE_{p.upper()}"]) for p in ("pre", "post")
            if os.environ.get(f"ASP_STALL_GATE_{p.upper()}")}


def _dqkv(build: Path, out: Path, gates: list[str] | None) -> dict:
    v = build / "vectors" / "trace"
    files = {n: v / f"{n}.hex" for n in ("cmd", "done", "qkv_r", "kvtab_rd", "asig", "pr_q")}
    for j in (0, 1):
        files |= {f"kv_ack_{j}": v / f"kv_ack{j}.hex", f"kv_tok_{j}": v / f"kv_tok{j}.hex",
                  f"frame_{j}": v / f"frame{j}.hex"}
    return run.check([build / "hls" / "rtl"], "d_qkv_gen_d_qkv", stream_files=files,
                     scalar_values={}, out=out, seeds=[1], watchdog=20000, gates=gates,
                     frames={"kv_tok_0": 256, "kv_tok_1": 256} if gates else None)


@needs_sim
@pytest.mark.skipif(len(GATE_PTS) < 2, reason="needs a request/answer task's generated RTL "
                    "before and after its fix (ASP_STALL_GATE_PRE, ASP_STALL_GATE_POST)")
def test_gate_auto_fails_a_real_early_acknowledgement_and_passes_its_fix(tmp_path):
    from agentsparse.harness.stall import report

    assert _dqkv(GATE_PTS["pre"], tmp_path / "free", None)["ok"]  # the blind spot
    rec = _dqkv(GATE_PTS["pre"], tmp_path / "pre", ["auto"])
    assert not rec["ok"] and {r["verdict"] for r in rec["runs"]} == {"deadlock"}
    assert {(g["in"], g["out"]) for g in rec["gates"]} == {
        ("cmd", "done"), ("kv_ack_0", "kv_tok_0"), ("kv_ack_1", "kv_tok_1")}
    assert "held: kv_ack_0 frame 1 waits for kv_tok_0 frame 1" in report.text(rec)
    assert _dqkv(GATE_PTS["post"], tmp_path / "post", ["auto"])["ok"]
