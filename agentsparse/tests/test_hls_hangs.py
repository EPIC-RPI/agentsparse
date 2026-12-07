"""The two co-simulation-only hang classes on RTL TAPA and Vitis HLS generate
(``tests/data/hlsscan/probe/kernel.cpp``: ``Hold``, a loop over commands pipelined in
stall style; ``Ask``, a request and its answer in straight-line code), built twice with
``tapa compile``: ``-DFIXED=0`` as written, ``-DFIXED=1`` with the fixes
``docs/verification.md`` gives. 2026-11-28: three command loops and two request/answer
tasks of a decode kernel hung in RTL co-simulation after software simulation, C
simulation and the stall harness had passed.

Each class must be caught twice, and its fix pass both:

- ``asp lint --hls-build`` reports HS1 on ``Hold`` and HS2a or HS2b on ``Ask`` as built,
  nothing on the fixed build;
- ``asp harness stall`` passes each task as built when every input is offered from the
  start (the blind spot), fails it under ``--gate auto`` naming the held stream, and passes
  the fixed task under the gate.

The two compiles take about two minutes each in a host slot of kind hls (a vendor test,
nightly tier); the stall runs take Verilator only."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.harness.stall import report, run
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import hlsscan

KERNEL = Path(__file__).parent / "data" / "hlsscan" / "probe" / "kernel.cpp"
TAPA = tool_path("tapa")
pytestmark = [
    pytest.mark.skipif(TAPA is None or tool_path("verilator") is None,
                       reason="TAPA (site tools.tapa, with Vitis HLS) and Verilator are needed"),
    pytest.mark.vendor,
]
M = 0xFFFFFFFF
CMDS = [5, 17, 99, 1234, 7 | 1 << 31]  # bit 31: the last command


@pytest.fixture(scope="module")
def builds(tmp_path_factory) -> dict[int, Path]:
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.slots import vendor_slot

    out = {}
    for fixed in (0, 1):
        work = tmp_path_factory.mktemp(f"fixed{fixed}") / "work"
        with vendor_slot("tapa", kind="hls", procs=4):
            r = launch.run("tapa", ["-w", str(work), "compile", "--top", "HangTop",
                                    "--part-num", "xcu280-fsvh2892-2L-e", "--clock-period",
                                    "3.33", "-j", "4", "-f", str(KERNEL), "--cflags",
                                    f"-DFIXED={fixed}", "-o", str(work / "k.xo")],
                           exe=TAPA, cwd=work.parent, timeout=1800)
        assert r.returncode == 0, (r.stdout or "")[-3000:] + (r.stderr or "")[-3000:]
        out[fixed] = work
    return out


def _hex(path: Path, words: list[int]) -> Path:
    path.write_text("".join(f"{w & M:x}\n" for w in words))
    return path


def _task(work: Path, name: str) -> list[Path]:
    hdl = work / "hdl"
    return [hdl / f"{name}.v", *sorted(hdl.glob(f"{name}_*.v"))]


def _hold(work: Path, tmp: Path, gates: list[str] | None) -> dict:
    files = {"hold_cmd": _hex(tmp / "hc.hex", CMDS),
             "hold_done": _hex(tmp / "hd.hex", [c * 2654435761 + 1 for c in CMDS])}
    return run.check(_task(work, "Hold"), "Hold", stream_files=files, scalar_values={},
                     out=tmp / f"hold_{bool(gates)}", seeds=[1, 2], watchdog=400, gates=gates)


def _ask(work: Path, tmp: Path, gates: list[str] | None) -> dict:
    files = {"ask_cmd": _hex(tmp / "ac.hex", CMDS), "ask_req": _hex(tmp / "aq.hex", CMDS),
             "ask_rsp": _hex(tmp / "ar.hex", [c + 7 for c in CMDS]),
             "ask_done": _hex(tmp / "ad.hex", [c ^ (c + 7) for c in CMDS])}
    return run.check(_task(work, "Ask"), "Ask", stream_files=files, scalar_values={},
                     out=tmp / f"ask_{bool(gates)}", seeds=[1, 2], watchdog=400, gates=gates)


def test_the_scan_reports_each_class_as_built_and_nothing_once_fixed(builds):
    found = {(f.rule, f.module) for f in hlsscan.scan(builds[0]).findings}
    assert ("HS1", "Hold") in found
    assert {("HS2a", "Ask"), ("HS2b", "Ask")} & found, found
    assert {m for _, m in found} == {"Hold", "Ask"}, found
    assert hlsscan.scan(builds[1]).findings == []


def test_the_gate_fails_the_held_word_and_passes_its_fix(builds, tmp_path):
    assert _hold(builds[0], tmp_path, None)["ok"]  # every command offered at once
    rec = _hold(builds[0], tmp_path, ["auto"])
    assert not rec["ok"], rec["runs"]
    assert "held: hold_cmd frame" in report.text(rec)
    assert _hold(builds[1], tmp_path, ["auto"])["ok"]


def test_the_gate_fails_the_early_read_and_passes_its_fix(builds, tmp_path):
    assert _ask(builds[0], tmp_path, None)["ok"]  # every answer offered at once
    rec = _ask(builds[0], tmp_path, ["auto"])
    assert not rec["ok"], rec["runs"]
    assert "held: ask_rsp frame 1 waits for ask_req frame 1" in report.text(rec)
    assert _ask(builds[1], tmp_path, ["auto"])["ok"]

