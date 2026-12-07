"""rtl flavor: cocotb + Verilator per module, Vivado out-of-context and yosys feedback.

Layout read here (contract ``study.md``): sources ``hw/rtl/*.sv`` (one module per file),
the committed header ``hw/rtl/gen/params.svh``, and one testbench per module
``tb/<module>/test_<module>.py``. The testbench directories hold no Makefile: the shared
fragment ``flow/data/cocotb.mk`` is run by path with a per-point build directory, so
points can simulate in parallel and nothing in the study tree is written.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch, sim_init, vivado
from agentsparse.hwtools import sim as hw_sim
from agentsparse.hwtools import synth as hw_synth
from agentsparse.hwtools.site import subprocess_env, tool_path
from agentsparse.results.conventions import DEFAULT_ACTIVITY
from agentsparse.results.query import IO_SOURCE_OPTION, IO_SOURCE_STUDY

from . import DATA, params, tb

COCOTB_MK = DATA / "cocotb.mk"
LOG_TAIL_LINES = 30


def sources(root: Path) -> list[Path]:
    return sorted((root / "hw" / "rtl").glob("*.sv"))


def testbenches(root: Path, top: str) -> list[str]:
    """Modules with a testbench, children first and the top last (cheapest first)."""
    mods = sorted(p.parent.name for p in (root / "tb").glob("*/test_*.py")
                  if p.name == f"test_{p.parent.name}.py" and p.parent.name != "hls")
    return [m for m in mods if m != top] + ([top] if top in mods else [])


def sim_tools() -> dict[str, Any]:
    missing = [t for t in ("verilator", "cocotb-config", "make") if tool_path(t) is None]
    return {"ok": not missing, "missing": missing}


SIM_TIMEOUT_ENV = "ASP_SIM_TIMEOUT"  # seconds for one testbench (default 1800)
HEARTBEAT_S = 60.0  # a progress line this often while a testbench runs
_RUNNING = re.compile(r"running (\S+) \((\d+)/(\d+)\)")


def _run_watched(cmd: list[str], cwd: Path, env: dict[str, str], timeout: float,
                 echo: Callable[[str], None] | None, label: str,
                 heartbeat_s: float = HEARTBEAT_S) -> tuple[int | None, str, str | None]:
    """Run ``cmd`` (its own process group, ``hwtools.launch.watch``), print a heartbeat
    every ``heartbeat_s`` with the elapsed time and the cocotb test running, and kill the
    whole group at ``timeout``. Returns (returncode or None on timeout, combined output,
    last test seen)."""
    last: list[str | None] = [None]

    def on_line(line: str) -> None:
        m = _RUNNING.search(line)
        if m:
            last[0] = f"{m.group(1)} ({m.group(2)}/{m.group(3)})"

    def beat(elapsed: float) -> None:
        if echo:
            echo(f"   ... {label}: {elapsed:.0f} s, "
                 + (f"running {last[0]}" if last[0] else "building or starting"))

    # own process group under a wall-clock limit that outlives this process
    # (hwtools.proc): a stopped or interrupted run leaves no Vtop behind
    r = launch.watch(Path(cmd[0]).name, cmd[1:], exe=cmd[0], timeout=timeout, cwd=cwd,
                     env=env, on_line=on_line, heartbeat=beat, heartbeat_s=heartbeat_s)
    return r.returncode, r.stdout if r.ran or r.timed_out else r.why(), last[0]


def run_cocotb(root: Path, module: str, srcs: list[Path], incdirs: list[Path],
               build: Path, values: dict[str, Any], *, timeout: int | None = None,
               echo: Callable[[str], None] | None = None,
               coverage: bool = False, test_filter: str | None = None,
               trace: Path | None = None, extra_env: dict[str, str] | None = None,
               port_checks: bool = True) -> dict[str, Any]:
    """One cocotb testbench; verdict from results.xml (cocotb's make can exit 0 on a
    failing test), throughput from the testbench's ``report()`` lines.

    ``timeout`` (default ``ASP_SIM_TIMEOUT`` or 1800 s) bounds the whole testbench; with
    ``echo`` a heartbeat line (elapsed time, the test running) is printed every minute, so
    a hung testbench is told apart from a slow one.

    Extension point (verify): report lines carrying a ``note`` (the seeded-case helper
    ``agentsparse.verify.cases`` writes its seed that way) are returned in ``notes``
    instead of being folded into the metrics, where text is not a valid value.

    ``coverage``: build with Verilator's line, toggle and cover-statement coverage (in its
    own ``sim_build_cov``, so the plain build stays cached) and return the data file as
    ``coverage``.

    ``test_filter``: a regular expression on test names (cocotb's ``COCOTB_TEST_FILTER``;
    any characters, the makefile quotes it). ``trace``: write a VCD of the run there (a
    build of its own, ``sim_build_trace``). ``extra_env``: more environment (a seed).

    ``port_checks`` (verify): the stream checkers on ``module``'s ports and the switch that
    holds assertions off until the first reset edge (:mod:`agentsparse.verify.portchk`),
    named in ``notes``."""
    if not srcs:  # an empty list would let make reuse a model compiled from older sources
        return {"ok": False, "module": module, "error": "no RTL sources for the simulation"}
    work = build / "sim" / module
    work.mkdir(parents=True, exist_ok=True)
    results = work / "results.xml"
    report_file = work / "tb_report.jsonl"
    cov_file = work / "coverage.dat"
    for stale in (results, report_file, cov_file):  # a stale file must never vouch for this run
        stale.unlink(missing_ok=True)
    from agentsparse.harness import lib

    # Vendored cells among the sources bring their include directories and the Verilator
    # waiver file for warnings inside vendored files (agentsparse.harness.lib).
    incdirs = [*incdirs, *(d for d in lib.include_dirs(srcs) if d not in incdirs)]
    vlt = lib.verilator_config(srcs)
    port: dict[str, Any] | None = None
    if port_checks:  # verify: checkers on the module's own ports, assertions from reset
        from agentsparse.verify import portchk

        port = portchk.prepare(root, module, srcs, work, values=values)
        srcs = [*srcs, *port["sources"]]
    env = params.run_env(root, values, extra_paths=[root / "tb" / module],
                         base_env=subprocess_env())
    env[tb.ENV] = str(report_file)
    env.update(extra_env or {})
    env.pop("COCOTB_TEST_FILTER", None)  # a filter left in the caller's environment
    if test_filter:
        env["COCOTB_TEST_FILTER"] = test_filter
    init = sim_init.initial_state(env)
    sim_build = work / ("sim_build_cov" if coverage else
                        "sim_build_trace" if trace else "sim_build")
    sim_init.invalidate_stale_build(sim_build, COCOTB_MK, init, [*vlt, *srcs], incdirs)
    cmd = ["make", "-s", "-f", str(COCOTB_MK), f"ASP_TOP={module}",
           f"ASP_TEST_MODULE=test_{module}", f"ASP_SOURCES={' '.join(map(str, srcs))}",
           f"ASP_INCDIRS={' '.join(map(str, incdirs))}", f"SIM_BUILD={sim_build}",
           f"COCOTB_RESULTS_FILE={results}", *init["make_vars"],
           *([f"ASP_VERILATOR_CONFIG={' '.join(map(str, vlt))}"] if vlt else []),
           *([f"ASP_COVERAGE_FILE={cov_file}"] if coverage else []),
           *([f"ASP_TRACE_FILE={Path(trace).resolve()}"] if trace else [])]
    if timeout is None:
        timeout = int(os.environ.get(SIM_TIMEOUT_ENV, "1800") or 1800)
    started = time.monotonic()
    code, log, last = _run_watched(cmd, work, env, timeout, echo, f"sim {module}")
    (work / "sim.log").write_text(log)
    if code is None:
        where = f" in test {last}" if last else " before any test started (build or start-up)"
        return {"ok": False, "module": module, "log": str(work / "sim.log"),
                "timed_out": True,
                "error": f"simulation of {module} did not finish within {timeout} s; it was "
                f"stopped{where}. A testbench waiting for a signal that never comes looks "
                f"like this; raise the limit with {SIM_TIMEOUT_ENV}=<seconds> only if the "
                "run is merely long",
                "log_tail": "\n".join(log.splitlines()[-LOG_TAIL_LINES:])}
    out: dict[str, Any] = {"module": module, "duration_s": round(time.monotonic() - started, 1),
                           "log": str(work / "sim.log")}
    if not results.exists():
        out.update(ok=False, error="no results.xml (build failure?)",
                   log_tail="\n".join(log.splitlines()[-LOG_TAIL_LINES:]))
        return out
    verdict = hw_sim.parse_results_xml(results)
    out.update(verdict)
    out["ok"] = verdict["ok"] and code == 0
    lines = tb.read(report_file)
    out["notes"] = sorted({str(e.pop("note")) for e in lines if "note" in e}  # verify
                          | {init["note"]})
    if port is not None:  # verify: what the port checkers covered, or why it failed
        out["notes"] = sorted({*out["notes"], *portchk.notes(port, log)})
        if not out["ok"] and (why := portchk.explain(log, module)):
            out["error"] = why
    out["marks"] = tb.marks(lines)  # bench.mark(): named cycles for windowing a waveform
    try:
        out["throughput"], fold_notes = tb.fold([e for e in lines if e])
        out["notes"] = sorted({*out["notes"], *fold_notes})
    except tb.ReportError as exc:  # a fold would record a wrong number: no record at all
        out.update(ok=False, throughput={}, report_error=True,
                   error=f"tb/{module}: {exc}")
    if coverage and cov_file.is_file():
        out["coverage"] = str(cov_file)
    if not out["ok"]:
        out["log_tail"] = "\n".join(log.splitlines()[-LOG_TAIL_LINES:])
    return out


def vivado_tools() -> bool:
    return tool_path("vivado") is not None


YOSYS_USE_DSP_NOTE = ("a source carries a use_dsp attribute, which yosys synth_xilinx "
                      "ignores (it maps every multiplier it can to a DSP): the DSP and LUT "
                      "counts here are not what Vivado builds; quote the Vivado records")
_USE_DSP = re.compile(r"\(\*[^)]*\buse_dsp(48)?\b", re.IGNORECASE)


def uses_dsp_attribute(srcs: list[Path]) -> bool:
    """Any source has a ``(* use_dsp = ... *)`` attribute (honoured by Vivado only)."""
    for src in srcs:
        try:
            if _USE_DSP.search(src.read_text(errors="replace")):
                return True
        except OSError:
            continue
    return False


def yosys_estimate(srcs: list[Path], top: str, incdirs: list[Path]) -> dict[str, Any]:
    if tool_path("yosys") is None:
        return {"ok": False, "skipped": True, "error": "yosys not found"}
    return hw_synth.yosys_xilinx(srcs, top, include_dirs=incdirs)


def vivado_run(srcs: list[Path], top: str, incdirs: list[Path], clk_mhz: float,
               workdir: Path, *, impl: bool = False, fmax: bool = False,
               part: str | None = None, io: dict[str, Any] | None = None,
               timeout: float | None = None) -> dict[str, Any]:
    """``part`` is the study's ``[target] part`` (None: the site config's); ``io``: the
    shell's I/O timing (:data:`SHELL_IO`) as input and output delays on the ports."""
    delays = (float(io["input_ns"]), float(io["output_ns"])) if io else None
    if fmax:
        return vivado.find_fmax(srcs, top, "clk", clk_mhz, include_dirs=incdirs,
                                impl=impl, workdir=workdir, max_runs=6, part=part,
                                io_delay_ns=delays, timeout=timeout)
    return vivado.ooc(srcs, top, "clk", clk_mhz, impl=impl, include_dirs=incdirs,
                      workdir=workdir, part=part, io_delay_ns=delays, timeout=timeout)


def cost_metrics(stage: dict[str, Any], *, power: bool = False) -> dict[str, Any]:
    """Area and timing metrics from one Vivado stage (``synth`` or ``impl``).

    ``power=False`` (the default) leaves power out: results.md records power in its own
    record, with the activity source as ``workload`` (:func:`power_metrics`)."""
    util = stage.get("utilization") or {}
    m: dict[str, Any] = {k: util.get(k) for k in ("lut", "ff", "dsp", "bram_tiles", "uram",
                                                   "lut_as_memory")}
    if util.get("carry8") is not None:
        m["carry8"] = (util["carry8"], "count")
    m["wns_ns"] = stage.get("wns_ns")
    if power:
        m.update(power_metrics(stage))
    cp = stage.get("critical_path") or {}
    if cp.get("logic_levels") is not None:
        m["logic_levels"] = (cp["logic_levels"], "count")
    return m


# Vivado's report_power without a switching-activity file: its vectorless default.
POWER_WORKLOAD = DEFAULT_ACTIVITY


def power_metrics(stage: dict[str, Any]) -> dict[str, Any]:
    """The power metrics of one Vivado stage (``power_dyn_w``), empty when it reported
    none. They are recorded apart from the area and timing record, with ``workload``
    :data:`POWER_WORKLOAD` (results.md: a power record names its activity source; the
    area record keeps ``workload`` empty so tier fidelity pairs stay intact)."""
    if stage.get("dynamic_power_w") is None:
        return {}
    return {"power_dyn_w": (stage["dynamic_power_w"], "W")}


HIER_RESOURCES = ("lut", "ff", "bram_tiles", "uram", "dsp")


def hierarchy_metrics(stage: dict[str, Any]) -> dict[str, Any]:
    """Per-instance cost of the top's direct children from the same Vivado run, as record
    metrics ``<resource>__<instance>`` (``lut__u_mac``, ``ff__g_topk_u_select``): LUT and
    FF always, BRAM tiles, URAM and DSP when the top uses any. Deeper levels are in the
    hierarchy artifact (:func:`write_hierarchy`), not in the metrics."""
    hier = stage.get("hierarchy") or {}
    total = hier.get("total") or {}
    used = [r for r in HIER_RESOURCES if r in ("lut", "ff") or (total.get(r) or 0) > 0]
    out: dict[str, Any] = {}
    for inst in hier.get("instances", []):
        if inst["depth"] != 1:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", inst["path"].lower()).strip("_")
        for r in used:
            if inst.get(r) is not None:
                out[f"{r}__{slug}"] = (inst[r], "count")
    return out


def write_hierarchy(stage: dict[str, Any], path: Path, *, tier: str) -> Path | None:
    """The hierarchy of one Vivado stage as an artifact JSON (None when the run has no
    hierarchical report): the top's totals and own logic, and every instance two levels
    deep with its share of the top's LUT and FF."""
    hier = stage.get("hierarchy")
    if not hier:
        return None
    total = hier.get("total") or {}
    instances = []
    for inst in hier["instances"]:
        share = {f"{r}_share": round(inst[r] / total[r], 4) for r in ("lut", "ff")
                 if inst.get(r) is not None and total.get(r)}
        instances.append({**inst, **share})
    doc = {"tier": tier, "top": hier["top"], "total": total, "own": hier.get("own"),
           "max_depth": hier.get("max_depth"), "instances": instances}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


# Out-of-context slack is not a bound for a unit a shell links (asp synth says so for the
# harnesses below). What the U280 Vitis links at 300 MHz have taken back so far: kernels of
# 1.9k to 12k LUT lost 0.35 to 0.47 ns (a 7,074-LUT operator kernel +0.397 -> +0.012 ns;
# another operator unit +0.129 -> -0.224 ns; a 1,884-LUT memory-path kernel +0.488 ->
# +0.016 ns); a unit of about 102k LUT lost 3.8 ns (+0.165 ns out of context, -3.657 ns
# routed in the link, the bitstream runs at 143 MHz). The loss grows with the unit: no
# fixed margin stands for it.
SHELL_HARNESSES = ("operator", "memory-path", "stream")
LINKS_MEASURED = ("U280 links at 300 MHz so far: kernels of 1.9k to 12k LUT lost 0.35 to "
                  "0.47 ns of out-of-context slack; a ~102k-LUT unit lost 3.8 ns (+0.165 ns "
                  "out of context, -3.657 ns linked: 143 MHz)")

# The operator shell's timing at a unit's ports, as one link of a ~102k-LUT unit routed it
# (the 100 worst setup paths through the unit's input and output pins, from the routed
# checkpoint with report_timing -through): the shell drives a unit's inputs from LUTRAM
# FIFO reads (u_res_port's response FIFO: read pointer register -> RAMD -> op_unit_select)
# and takes its outputs into LUTRAM writes (u_out_port's drain buffer), so a port is not a
# register on the shell's side. Inputs arrive a median 1.5 ns (worst 2.9 ns) after the
# clock edge; outputs leave a median 2.2 ns (worst 2.7 ns) of the period to the shell.
# Both include the link's routing of a 100k-LUT unit: a smaller unit sees less. The
# medians are what --shell-io constrains (set_input_delay / set_output_delay on every
# port but the clock).
SHELL_IO: dict[str, dict[str, Any]] = {
    "operator": {"input_ns": 1.5, "output_ns": 2.2,
                 "source": "a ~102k-LUT unit's link, medians of the 100 worst paths "
                           "through the unit's "
                           "ports (worst: inputs 2.9 ns, outputs 2.7 ns)"},
}


# the sources results.query reads back (a timed record naming neither is the shell's)
STUDY_IO_SOURCE = IO_SOURCE_STUDY


def stated_io(io_delay_ns: tuple[float, float], *,
              source: str = IO_SOURCE_OPTION) -> dict[str, Any]:
    """The I/O timing ``asp synth --io-delay IN,OUT`` (or, without the option, the study's
    ``[target] io_delay_ns``, ``source`` :data:`STUDY_IO_SOURCE`) applies: what the user
    stated, for any study (stream, memory-path, a unit with no harness), on every port but
    the clock."""
    inp, out = (float(x) for x in io_delay_ns)
    if not (math.isfinite(inp) and math.isfinite(out)) or inp < 0 or out < 0:
        raise ValueError(f"--io-delay {inp:g},{out:g}: delays are finite ns >= 0")
    return {"input_ns": inp, "output_ns": out, "source": source}


def parse_io_delay(text: str) -> tuple[float, float]:
    """``IN,OUT`` in ns (``1.5,2.2``) for ``--io-delay``."""
    parts = [p.strip() for p in str(text).split(",")]
    try:
        inp, out = (float(p) for p in parts)
    except ValueError:
        raise ValueError(f"--io-delay {text!r}: give IN,OUT in ns, e.g. 1.5,2.2") from None
    stated_io((inp, out))
    return inp, out


UNTIMED_PORTS = ("ports untimed: no input or output delay was set, so the WNS covers paths "
                 "that start and end at registers inside the unit, not an unregistered "
                 "port's (asp synth --io-delay IN,OUT or study.toml [target] io_delay_ns "
                 "times them; operator: --shell-io)")


def io_timing(io: dict[str, Any] | None) -> str:
    """How a synthesis record's ports were timed, for its ``tools.io_timing``: ``untimed``
    or ``in <x> ns / out <y> ns (<source>)``."""
    if not io:
        return "untimed"
    return f"in {io['input_ns']:g} ns / out {io['output_ns']:g} ns ({io['source']})"


def io_note(io: dict[str, Any] | None) -> str:
    """The note of a synthesis record on its ports: :data:`UNTIMED_PORTS`, or the delays."""
    if not io:
        return UNTIMED_PORTS
    return (f"ports timed: inputs {io['input_ns']:g} ns after the clock edge, outputs "
            f"{io['output_ns']:g} ns before it ({io['source']})")


def shell_io(harness: str | None) -> dict[str, Any] | None:
    """The I/O timing ``--shell-io`` applies for a study of ``harness`` (None: not
    measured for that shell)."""
    return SHELL_IO.get(str(harness or ""))


def io_whose(io: dict[str, Any] | None, harness: str | None) -> str:
    """What the delays a run applied are: "the shell's I/O timing" only for the shell's
    measured figures (``--shell-io``); delays a person stated (``--io-delay``, study.toml)
    are "the stated I/O delays", with "not measured for this harness" where no link
    measured any (2026-11-27: a stream study's ``--io-delay`` run said "the shell's")."""
    if not io:
        return ""
    known = shell_io(harness)
    if known and io.get("source") == known.get("source"):
        return "the shell's I/O timing"
    return "the stated I/O delays" + ("" if known else " (not measured for this harness)")


def shell_note(stage: dict[str, Any] | None, clk_mhz: float, harness: str | None, *,
               io: dict[str, Any] | None = None, short: bool = False) -> str:
    """For a unit a shell links (``harness`` in :data:`SHELL_HARNESSES`) whose
    out-of-context run met timing: that this is no bound, with the unit's size, what links
    have cost, and the closer estimate (``""`` for other studies, or a failed run)."""
    if str(harness or "") not in SHELL_HARNESSES:
        return ""
    stage = stage or {}
    if vivado.timing_verdict(stage) != "met":
        return ""
    u = stage.get("utilization") or {}
    lut, avail = u.get("lut"), (u.get("available") or {}).get("lut")
    size = (f"{lut:,} LUT" + (f" ({100 * lut / avail:.1f} % of the part)" if avail else "")
            if isinstance(lut, int | float) else "size unknown")
    head = (f"out-of-context WNS +{stage.get('wns_ns')} ns at {clk_mhz:g} MHz is not a bound "
            f"for this unit linked into the {harness} shell ({size})")
    whose = io_whose(io, harness)
    if short:
        return head + (f"; with {whose} ({io['input_ns']} ns in, "
                       f"{io['output_ns']} ns out)" if io else "")
    known = shell_io(harness)
    if io:
        offer = (f"this run applied {whose} (inputs {io['input_ns']} ns after "
                 f"the clock edge, outputs {io['output_ns']} ns before it; {io['source']}); "
                 "congestion and the platform's placement are still missing")
    elif known:
        offer = ("closer estimate: asp synth --impl --shell-io (out-of-context place and "
                 f"route with the shell's I/O timing: inputs arrive {known['input_ns']} ns "
                 f"after the clock edge and outputs are needed {known['output_ns']} ns before "
                 "it, recorded at route_fpga); the bound is the link itself "
                 "(asp deploy build, then asp synth explain --from-link); before it, "
                 "asp fit: the kernel in the platform's region (docs/fit.md)")
    else:
        offer = ("closer estimate: asp synth --impl (out-of-context place and route, "
                 "recorded at route_fpga; no I/O timing measured for this shell); the bound "
                 "is the link itself (asp deploy build, then asp synth explain --from-link)")
    return f"{head}. {LINKS_MEASURED}. {offer}"


def console(stage: dict[str, Any], clk_mhz: float, label: str,
            harness: str | None = None, io: dict[str, Any] | None = None) -> str:
    u = stage.get("utilization") or {}
    wns = stage.get("wns_ns")
    verdict = {"met": "TIMING MET", "failed": "TIMING FAILED",
               "n/a": "timing n/a (no register-to-register path)"}[vivado.timing_verdict(stage)]
    shown = f"WNS {wns} ns @ {clk_mhz} MHz" if wns is not None else f"no timed path @ {clk_mhz} MHz"
    warn = shell_note(stage, clk_mhz, harness, io=io)
    cover = vivado.clock_coverage(stage)
    if cover["ok"] is False:  # a second clock domain: WNS covers part of the design
        warn = f"timing not verified: {cover['why']}" + (f"; {warn}" if warn else "")
    return (f"{label}: LUT {u.get('lut')} FF {u.get('ff')} DSP {u.get('dsp')} "
            f"BRAM {u.get('bram_tiles')} URAM {u.get('uram')}  {shown} -> {verdict}"
            + (f"\n  NOTE: {warn}" if warn else ""))
