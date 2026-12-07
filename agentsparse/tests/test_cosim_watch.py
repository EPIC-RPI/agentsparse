"""The hls co-simulation as a rung before Vivado, and its progress watchdog
(``flow.cosim_watch``). No test here needs Vitis: a stalled co-simulation is a stand-in
child process (and a stand-in ``vitis_hls``) that keeps printing the testbench's repeated
progress line and writes nothing else, as a deadlocked design does."""

from __future__ import annotations

import contextlib
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from agentsparse.flow import cosim_watch, hls, regress
from agentsparse.guide import bounds
from agentsparse.hwtools import launch

HEARTBEAT = '// RTL Simulation : 1 / 3 [0.00%] @ "10000000"'


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


# ── the order: co-simulation before every Vivado step ────────────────────────────────────


def _hls_study(tmp_path: Path, extra: str = "") -> Path:
    root = tmp_path / "s"
    (root / "hw" / "hls").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\nflavor = "hls"\ntop = "top"\n'
                                     '[target]\nclk_mhz = 300\npart = "p"\n' + extra)
    return root


def test_through_cosim_runs_no_vivado_step(tmp_path):
    order = regress.ORDER["hls"]
    assert order.index("sim_rtl") < order.index("cosim") < order.index("prove") < \
        order.index("synth_fpga")
    planned = regress.Run(_hls_study(tmp_path), through="cosim", record=False,
                          echo=None).planned()
    assert planned[-3:] == ["hls", "sim_rtl", "cosim"]
    assert not {"synth_fpga", "route_fpga", "seam", "prove"} & set(planned)


def test_a_seam_study_through_cosim_runs_no_seam_check(tmp_path):
    root = _hls_study(tmp_path, '[cosim]\n[seam]\nmanifest = "model/arch.json"\nslot = "cu"\n')
    assert "seam" not in regress.Run(root, through="cosim", record=False,
                                     echo=None).planned()
    # the seam check still follows synthesis, after the co-simulation
    planned = regress.Run(root, through="synth_fpga", record=False, echo=None).planned()
    assert planned.index("cosim") < planned.index("synth_fpga") < planned.index("seam")


# the plans of the framework before the co-simulation moved, for an hls study without
# [cosim]: a default regression and a sweep point (both --through synth_fpga) plan these
OLD_PLANS = {
    (False, None): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                    "synth_fpga"],
    (False, "synth_fpga"): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                            "synth_fpga"],
    (False, "route_fpga"): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                            "synth_fpga"],
    (False, "prove"): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove"],
    (True, None): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                   "synth_fpga", "seam"],
    (True, "route_fpga"): ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                           "synth_fpga", "seam"],
}


@pytest.mark.parametrize("seam,through", sorted(OLD_PLANS, key=str))
def test_without_a_cosim_section_the_plans_are_the_old_ones(tmp_path, seam, through):
    root = _hls_study(tmp_path, '[seam]\nmanifest = "model/arch.json"\nslot = "cu"\n'
                      if seam else "")
    assert regress.Run(root, through=through, record=False, echo=None).planned() == \
        OLD_PLANS[(seam, through)]


def test_an_empty_cosim_section_puts_cosim_on_the_default_path(tmp_path):
    root = _hls_study(tmp_path, "[cosim]\n")
    assert regress.Run(root, record=False, echo=None).planned() == [
        "mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "cosim", "prove", "synth_fpga"]


def test_a_sweep_point_plans_cosim_only_with_the_section(tmp_path):
    """asp sweep runs one regression per point through --through (default synth_fpga)."""
    from agentsparse.flow import sweep

    assert "def _regress_point" in Path(sweep.__file__).read_text()  # one Run per point
    plain = _hls_study(tmp_path / "a")
    declared = _hls_study(tmp_path / "b", "[cosim]\nwatchdog_s = 300\n")
    point = {"N": 4}
    assert "cosim" not in regress.Run(plain, overrides=point, record=False,
                                      echo=None).planned()
    assert "cosim" in regress.Run(declared, overrides=point, record=False,
                                  echo=None).planned()


def test_the_c_simulation_step_leaves_the_co_simulation_to_its_own_step(tmp_path):
    root = _hls_study(tmp_path)
    for through in ("cosim", "synth_fpga", "route_fpga"):
        run = regress.Run(root, through=through, record=False, echo=None)
        assert run._vitis_steps() == ["csim", "csynth"]


def test_asp_next_bounds_a_cosim_stop_to_the_cosim_rung():
    assert bounds.vendor_tier("asp regress --through cosim") is None  # no Vivado
    assert bounds.bound("asp regress", "cosim", "hls") == "asp regress --through cosim"
    assert bounds.bound("asp regress --through cosim", "cosim", "hls") == \
        "asp regress --through cosim"


@pytest.mark.parametrize("stop,rung", [("sim_rtl", "sim_rtl"), ("sim_c", "sim_c"),
                                       ("est_hls", "hls"), ("model", "golden")])
def test_a_stop_below_cosim_is_not_offered_the_co_simulation(stop, rung):
    assert bounds.bound("asp regress --through cosim", stop, "hls") == \
        f"asp regress --through {rung}"
    assert bounds.bound("asp sweep --through cosim --grid K=1,2", stop, "hls") == \
        f"asp sweep --through {rung} --grid K=1,2"


def test_a_no_vivado_brief_is_offered_the_co_simulation_when_the_study_declares_it():
    words = "no Vivado"
    assert bounds.bound("asp regress", None, "hls", no_vivado=words) == \
        "asp regress --through hls"  # without [cosim]: csynth's estimate, as before
    assert bounds.bound("asp regress", None, "hls", no_vivado=words, cosim=True) == \
        "asp regress --through cosim"
    assert bounds.bound("asp synth", None, "hls", no_vivado=words, cosim=True).startswith(
        "(the brief's Limits say 'no Vivado'")
    # a lower stop still wins
    assert bounds.bound("asp regress", "sim_rtl", "hls", no_vivado=words, cosim=True) == \
        "asp regress --through sim_rtl"


def _guided(tmp_path, limits: str, declared: bool):
    from test_guide import BRIEF, SIM_OK, add, make_study

    from agentsparse import guide

    root = make_study(tmp_path, git=False, brief=BRIEF.replace(
        "Stop at `synth_fpga`. No bitstream, no card. Open.", limits))
    toml = (root / "study.toml").read_text().replace('flavor = "rtl"', 'flavor = "hls"')
    (root / "study.toml").write_text(toml + ("\n[cosim]\n" if declared else ""))
    for tier in ("model", "sim_c", "sim_rtl"):  # every rung below the co-simulation
        add(root, "function", tier, SIM_OK if tier != "model" else {"passed": (1, "count")})
    return [c for s in guide.steps(guide.read(root, lint=False)) for c in s.commands]


@pytest.mark.parametrize("limits,declared,offered", [
    ("No Vivado, no card, no GPU; ASAP7 is fine.", True, True),  # no Vivado, no lower stop
    ("No Vivado, no card, no GPU; ASAP7 is fine.", False, False),  # undeclared: as before
    ("Stop at `synth_fpga`. No card.", True, True),
    ("Simulation only.", True, False),  # sim_rtl: the co-simulation is above the stop
])
def test_asp_next_offers_co_simulation_where_the_brief_allows_it(tmp_path, limits,
                                                                  declared, offered):
    cmds = _guided(tmp_path, limits, declared)
    assert ("asp regress --through cosim" in cmds) is offered, cmds
    assert not any("--through cosim" in c for c in cmds) or offered


# ── the silence allowed ──────────────────────────────────────────────────────────────────


def test_default_silence_follows_csynth_latency_with_a_floor():
    assert cosim_watch.default_silence_s(2063) == cosim_watch.FLOOR_S
    assert cosim_watch.default_silence_s(None) == cosim_watch.FLOOR_S
    assert cosim_watch.default_silence_s("undef") == cosim_watch.FLOOR_S
    big = 1_000_000
    assert cosim_watch.default_silence_s(big) == \
        cosim_watch.MARGIN * big / cosim_watch.SIM_CYCLES_PER_S > cosim_watch.FLOOR_S


def test_study_settings_override_the_default_and_refuse_bad_values():
    assert cosim_watch.settings(None, 2063)[:2] == (cosim_watch.FLOOR_S, cosim_watch.TIMEOUT_S)
    silence, timeout, source = cosim_watch.settings({"watchdog_s": 900, "timeout": 300}, 1)
    assert (silence, timeout) == (900, 300) and "[cosim] watchdog_s" in source
    assert cosim_watch.settings({"watchdog_s": 0}, 1)[0] == 0  # no watchdog
    with pytest.raises(ValueError, match="unknown"):
        cosim_watch.settings({"watchdog": 5}, 1)
    with pytest.raises(ValueError, match="watchdog_s"):
        cosim_watch.settings({"watchdog_s": -1}, 1)
    with pytest.raises(ValueError, match="timeout"):  # never "no limit" read as 7200
        cosim_watch.settings({"timeout": 0}, 1)


# ── what counts as progress ──────────────────────────────────────────────────────────────


def test_the_repeated_progress_line_is_not_progress_but_a_finished_call_is(tmp_path):
    clock = Clock()
    w = cosim_watch.Watch(tmp_path / "sim", 10, clock=clock)
    w.line('// RTL Simulation : 0 / 3 [0.00%] @ "105000"')
    clock.t = 8
    w.line('// RTL Simulation : 0 / 3 [n/a] @ "10105000"')  # same count: a hang prints it
    clock.t = 11
    assert w() is not None and w.fired  # silent since t = 0
    w2 = cosim_watch.Watch(tmp_path / "sim", 10, clock=clock)
    clock.t = 19
    w2.line(HEARTBEAT)  # one call finished
    clock.t = 25
    assert w2() is None and w2.done == 1 and w2.calls == 3


def test_a_transaction_file_that_grows_is_progress_and_the_simulator_log_is_filtered(tmp_path):
    clock = Clock()
    sim = tmp_path / "sim"
    (sim / "tv" / "rtldatafile").mkdir(parents=True)
    (sim / "verilog").mkdir(parents=True)
    log = sim / "verilog" / "xsim.log"
    log.write_text("source top.tcl\n" + HEARTBEAT + "\n")
    w = cosim_watch.Watch(sim, 10, clock=clock)
    assert w() is None and w.done == 1
    clock.t = 9
    with log.open("a") as fh:  # the same count again: no progress
        fh.write(HEARTBEAT + "\n")
    assert w() is None
    clock.t = 12
    assert w() is not None and w.quiet_s == 12  # silent since the finished call at 0
    out = sim / "tv" / "rtldatafile" / "rtl.top.autotvout_y.dat"
    w = cosim_watch.Watch(sim, 10, clock=clock)
    w()
    clock.t = 21
    out.write_text("[[transaction]] 1\n0x1\n[[/transaction]]\n")
    assert w() is None and w.last_what.endswith("autotvout_y.dat")
    clock.t = 30
    assert w() is None
    clock.t = 32
    assert w() is not None


def test_every_log_under_sim_is_read_by_line(tmp_path):
    """xsim copies its output to temp.log beside xsim.log; read as a plain file, its
    repeated progress lines kept a deadlocked co-simulation running (2026-11-29)."""
    clock = Clock()
    sim = tmp_path / "sim"
    (sim / "verilog").mkdir(parents=True)
    w = cosim_watch.Watch(sim, 10, clock=clock)
    for t in range(0, 30, 3):
        clock.t = t
        for name in ("xsim.log", "temp.log"):
            with (sim / "verilog" / name).open("a") as fh:
                fh.write('// RTL Simulation : 0 / 3 [n/a] @ "10000000"\n')
        if w() is not None:
            break
    assert w.fired and 10 <= w.quiet_s < 13


def test_no_watchdog_with_a_zero_limit(tmp_path):
    clock = Clock()
    w = cosim_watch.Watch(tmp_path, 0, clock=clock)
    clock.t = 1e6
    assert w() is None and not w.fired


# ── a stalled child is ended, whole group ────────────────────────────────────────────────


STALLED = textwrap.dedent('''
    import os, subprocess, sys, time
    sim = sys.argv[1]
    os.makedirs(os.path.join(sim, "verilog"), exist_ok=True)
    child = subprocess.Popen(["sleep", "300"])        # a simulator below the tool
    open(os.path.join(sim, "..", "grandchild.pid"), "w").write(str(child.pid))
    print("INFO: compiling", flush=True)
    while True:                                       # deadlocked: the clock runs on
        print('// RTL Simulation : 0 / 3 [n/a] @ "10000000"', flush=True)
        with open(os.path.join(sim, "verilog", "xsim.log"), "a") as fh:
            fh.write('// RTL Simulation : 0 / 3 [n/a] @ "10000000"\\n')
        time.sleep(0.1)
''')

PROGRESSING = textwrap.dedent('''
    import os, sys, time
    sim = sys.argv[1]
    out = os.path.join(sim, "tv", "rtldatafile")
    os.makedirs(out, exist_ok=True)
    for k in range(1, 9):                             # a call finishes every 0.3 s
        time.sleep(0.3)
        with open(os.path.join(out, "rtl.top.autotvout_y.dat"), "a") as fh:
            fh.write(f"[[transaction]] {k}\\n0x{k}\\n[[/transaction]]\\n")
''')


def _gone(pid: int, within_s: float = 10.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        with contextlib.suppress(OSError):  # a zombie waiting for init counts as gone
            if Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z":
                return True
        time.sleep(0.1)
    return False


def test_a_stalled_child_is_ended_by_its_process_group(tmp_path):
    script = tmp_path / "stalled.py"
    script.write_text(STALLED)
    sim = tmp_path / "sim"
    watch = cosim_watch.Watch(sim, 1.5)
    t0 = time.monotonic()
    r = launch.watch("python", [str(script), str(sim)], exe=sys.executable, timeout=120,
                     on_line=watch.line, stop=watch, stop_poll_s=0.2)
    assert time.monotonic() - t0 < 30
    assert r.stopped and "no progress" in r.stopped and "asp harness stall" in r.stopped
    assert r.returncode is None and not r.timed_out and "stopped" in r.why()
    assert watch.verdict()["fired"] and watch.verdict()["calls"] == 3
    assert _gone(int((tmp_path / "grandchild.pid").read_text()))


def test_a_child_that_keeps_finishing_calls_is_left_to_finish(tmp_path):
    script = tmp_path / "ok.py"
    script.write_text(PROGRESSING)
    watch = cosim_watch.Watch(tmp_path / "sim", 1.0)
    r = launch.watch("python", [str(script), str(tmp_path / "sim")], exe=sys.executable,
                     timeout=60, on_line=watch.line, stop=watch, stop_poll_s=0.1)
    assert r.returncode == 0 and r.stopped is None and not watch.fired


# ── through the flow: the step fails with the watchdog's verdict ─────────────────────────


FAKE_VITIS = textwrap.dedent('''\
    #!{python}
    # a stand-in vitis_hls whose co-simulation deadlocks
    import os, time
    proj = os.environ["HLS_PROJ"]
    assert os.environ.get("HLS_REOPEN") == "1" and os.environ["HLS_STEPS"] == "cosim"
    os.makedirs(os.path.join(proj, "sol", "sim", "verilog"), exist_ok=True)
    print("INFO: [COSIM 212-47] Using XSIM for RTL simulation.", flush=True)
    while True:
        print('// RTL Simulation : 1 / 3 [n/a] @ "20000000"', flush=True)
        time.sleep(0.1)
''')


def _fake_vitis(tmp_path, monkeypatch) -> Path:
    exe = tmp_path / "vitis_hls"
    exe.write_text(FAKE_VITIS.format(python=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setattr(hls, "tool_path", lambda name: str(exe))
    monkeypatch.setattr(hls, "vendor_slot", lambda job, **kw: contextlib.nullcontext())
    monkeypatch.setattr(hls, "vitis_version", lambda: "2023.2.2")
    monkeypatch.setattr(cosim_watch, "POLL_S", 0.2)
    return exe


def test_hls_cosim_ends_a_deadlocked_cosimulation_and_says_so(tmp_path, monkeypatch):
    _fake_vitis(tmp_path, monkeypatch)
    root = _hls_study(tmp_path)
    build = tmp_path / "b"
    sol = build / "hls" / "proj_top" / "sol"
    (sol / "syn").mkdir(parents=True)
    old = sol / "sim" / "report"
    old.mkdir(parents=True)
    (old / "top_gen_top_cosim.rpt").write_text("|   Verilog|      Pass|  1|  1|  1|\n")
    t0 = time.monotonic()
    res = hls.cosim(root, "top", root / "hw" / "hls" / "gen", build / "vectors", build, 300,
                    "p", silence_s=1.5, timeout=120)
    assert time.monotonic() - t0 < 30
    assert res["ok"] is False and res["cosim"]["status"] == "stopped"
    assert res["watchdog"]["fired"] and res["watchdog"]["calls_done"] == 1
    assert "asp harness stall" in res["cosim"]["error"]
    assert not (old / "top_gen_top_cosim.rpt").exists()  # an old Pass cannot vouch


def test_hls_cosim_needs_the_csynth_project(tmp_path, monkeypatch):
    _fake_vitis(tmp_path, monkeypatch)
    root = _hls_study(tmp_path)
    res = hls.cosim(root, "top", root, tmp_path, tmp_path / "b", 300, "p", silence_s=1)
    assert res["ok"] is False and "no csynth result" in res["error"]


class Rec:
    def __init__(self) -> None:
        self.added: list[dict] = []

    def add(self, **kw):
        self.added.append(kw)


def _step_run(tmp_path, extra: str = "") -> regress.Run:
    run = regress.Run(_hls_study(tmp_path, extra), through="cosim", record=False, echo=None)
    run.rec = Rec()
    run.ctx = {"vitis": {"tools": {"vitis_hls": "2023.2.2"}},
               "csynth": {"latency_cycles": {"worst": 2063}}, "cases": [{"n": 4}]}
    return run


def test_the_cosim_step_records_a_fired_watchdog_as_a_failure(tmp_path, monkeypatch):
    seen = {}

    def fake(*a, silence_s, timeout, **kw):
        seen.update(silence_s=silence_s, timeout=timeout)
        w = {"fired": True, "silence_s": silence_s, "quiet_s": 121.0, "calls_done": 0,
             "calls": 3, "last_progress": "sim/verilog/xelab.log",
             "reason": "co-simulation made no progress for 121 s (...): "
                       + cosim_watch.SUGGESTION}
        return {"ok": False, "cosim": {"ok": False, "status": "stopped", "error": w["reason"]},
                "watchdog": w, "tools": {"vitis_hls": "2023.2.2"}, "log": "x.txt"}

    monkeypatch.setattr(hls, "cosim", fake)
    monkeypatch.setattr(hls, "write_result", lambda *a, **k: None)
    run = _step_run(tmp_path)
    step = regress.Step("cosim")
    run.step_cosim(step)
    assert seen == {"silence_s": cosim_watch.FLOOR_S, "timeout": cosim_watch.TIMEOUT_S}
    assert step.status == "fail" and "asp harness stall" in step.detail
    (rec,) = run.rec.added
    assert rec["link"] == "function" and rec["tier"] == "cosim" and rec["ok"] is False
    m = rec["metrics"]
    # nothing was compared: no bit_exact, rather than a false one that reads as a mismatch
    assert "bit_exact" not in m and m["watchdog_fired"] is True
    assert m["watchdog_s"] == (cosim_watch.FLOOR_S, "s") and m["calls_done"] == (0, "count")
    assert "WATCHDOG FIRED" in rec["note"]


def test_the_cosim_step_records_the_latency_range_and_reads_the_study_limit(tmp_path,
                                                                           monkeypatch):
    seen = {}

    def fake(*a, silence_s, timeout, **kw):
        seen.update(silence_s=silence_s, timeout=timeout)
        w = {"fired": False, "silence_s": silence_s, "quiet_s": 2.0, "calls_done": 3,
             "calls": 3, "last_progress": "Vitis output"}
        return {"ok": True, "watchdog": w, "tools": {}, "log": "x.txt",
                "cosim": {"ok": True, "status": "Pass", "latency_min": 142,
                          "latency_avg": 946, "latency_max": 2063}}

    monkeypatch.setattr(hls, "cosim", fake)
    monkeypatch.setattr(hls, "write_result", lambda *a, **k: None)
    run = _step_run(tmp_path, "[cosim]\nwatchdog_s = 900\n")
    step = regress.Step("cosim")
    run.step_cosim(step)
    assert seen["silence_s"] == 900 and step.status == "pass"
    m = run.rec.added[0]["metrics"]
    assert m["latency_min_cycles"] == (142, "cycles") and m["latency_max_cycles"] == \
        (2063, "cycles") and m["latency_avg_cycles"] == (946, "cycles")
    assert m["bit_exact"] is True and m["watchdog_fired"] is False and m["calls"] == (3, "count")
    assert "[cosim] watchdog_s" in run.rec.added[0]["note"]


# ── the slot wait is not silence ─────────────────────────────────────────────────────────


HEALTHY_VITIS = textwrap.dedent('''\
    #!{python}
    # a stand-in vitis_hls: quiet for 1 s, then a call finishes every 0.3 s
    import os, time
    sim = os.path.join(os.environ["HLS_PROJ"], "sol", "sim")
    time.sleep(1.0)
    for k in range(1, 6):
        time.sleep(0.3)
        print(f'// RTL Simulation : {{k}} / 5 [100.00%] @ "{{k}}000"', flush=True)
    rep = os.path.join(sim, "report")
    os.makedirs(rep, exist_ok=True)
    with open(os.path.join(rep, "top_gen_top_cosim.rpt"), "w") as fh:
        fh.write("|   Verilog|      Pass|   10|   12|   14|   10|   12|   14|   70|\\n")
''')


def test_time_waiting_for_the_vendor_slot_is_not_counted_as_silence(tmp_path, monkeypatch):
    exe = tmp_path / "vitis_hls"
    exe.write_text(HEALTHY_VITIS.format(python=sys.executable))
    exe.chmod(0o755)

    @contextlib.contextmanager
    def slow_slot(job, **kw):
        time.sleep(3.0)  # another job holds the slot longer than the silence allowed
        yield

    monkeypatch.setattr(hls, "tool_path", lambda name: str(exe))
    monkeypatch.setattr(hls, "vendor_slot", slow_slot)
    monkeypatch.setattr(hls, "vitis_version", lambda: "2023.2.2")
    monkeypatch.setattr(cosim_watch, "POLL_S", 0.2)
    root = _hls_study(tmp_path)
    build = tmp_path / "b"
    (build / "hls" / "proj_top" / "sol" / "syn").mkdir(parents=True)
    res = hls.cosim(root, "top", root / "hw" / "hls" / "gen", build / "vectors", build, 300,
                    "p", silence_s=2.0, timeout=60)
    assert not res["watchdog"]["fired"], res["watchdog"]
    assert res["ok"] and res["cosim"]["status"] == "Pass" and res["watchdog"]["calls_done"] == 5


# ── the reopen path, with Vitis ──────────────────────────────────────────────────────────


TINY_TOP = """#include "top.h"
void top(int a, int b, int *c) { *c = a + b; }
"""
TINY_TB = """#include <cstdio>
#include "top.h"
int main() {
  int bad = 0;
  for (int i = 0; i < 4; i++) { int c = 0; top(i, 2 * i, &c); bad += (c != 3 * i); }
  std::printf(bad ? "TB FAIL\\n" : "TB PASS\\n");
  return bad;
}
"""


@pytest.mark.skipif(not __import__("agentsparse.hwtools.site", fromlist=["tool_path"])
                    .tool_path("vitis_hls"), reason="vitis_hls absent")
def test_vitis_cosimulates_a_reopened_csynth_project(tmp_path):
    """csim and csynth in one run, then the co-simulation in a second on the same project
    (vitis_run.tcl HLS_REOPEN), as the cosim step does."""
    from agentsparse.hwtools.site import load_site

    root = tmp_path / "t"
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / "tb" / "hls").mkdir(parents=True)
    (root / "hw" / "hls" / "top.h").write_text("void top(int a, int b, int *c);\n")
    (root / "hw" / "hls" / "top.cpp").write_text(TINY_TOP)
    (root / "tb" / "hls" / "tb_top.cpp").write_text(TINY_TB)
    (root / "hw" / "hls" / "gen" / "params.h").write_text("// GENERATED\n#define N 1\n")
    gen, vec, build = root / "hw" / "hls" / "gen", tmp_path / "vec", tmp_path / "b"
    vec.mkdir()
    part = load_site().get("part") or "xcu280-fsvh2892-2L-e"
    first = hls.vitis(root, "top", gen, vec, build, ["csim", "csynth"], 300, part=part)
    assert first["ok"], first.get("log_tail")
    res = hls.cosim(root, "top", gen, vec, build, 300, part, silence_s=300, timeout=1200)
    assert res["ok"], res.get("log_tail")
    assert res["cosim"]["status"] == "Pass" and isinstance(res["cosim"]["latency_max"], int)
    assert not res["watchdog"]["fired"] and res["watchdog"]["calls_done"] == 4


def test_sweep_columns_keep_the_rtl_simulation_figures(tmp_path):
    """The co-simulation's record now comes after sim_rtl's: the sweep's cycles_per_elem and
    latency_cycles stay sim_rtl's, the co-simulation's have columns of their own."""
    from agentsparse.flow import sweep

    def rec(rid, tier, cpe, lat):
        return {"id": rid, "link": "function", "tier": tier, "unit": "u", "estimated": False,
                "metrics": {"cycles_per_elem": {"value": cpe, "unit": "cycles/elem"},
                            "latency_cycles": {"value": lat, "unit": "count"}}}

    rows = {"r1": rec("r1", "sim_rtl", 1.0039, 7), "r2": rec("r2", "cosim", 1.88, 218)}
    row = sweep.summarize({"overrides": {"K": 8}, "ok": True, "records": ["r1", "r2"],
                           "wall_seconds": 3.0}, rows, "u")
    assert (row["cycles_per_elem"], row["latency_cycles"]) == (1.0039, 7)
    assert (row["cycles_per_elem_cosim"], row["latency_cycles_cosim"]) == (1.88, 218)
    only = sweep.summarize({"overrides": {}, "ok": True, "records": ["r2"]}, rows, "u")
    assert "cycles_per_elem" not in only and only["cycles_per_elem_cosim"] == 1.88
