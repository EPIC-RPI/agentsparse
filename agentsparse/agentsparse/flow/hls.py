"""hls flavor: golden vectors, the portable g++ build, Vitis csim / csynth / cosim, and the
generated RTL the rtl flavor's downstream steps then run on.

Layout read here (contract ``study.md``): design sources ``hw/hls/*.cpp`` (top
``<top>.cpp`` with interface pragmas only, stage headers beside it), tuning in
``hw/hls/directives.tcl``, the committed header ``hw/hls/gen/params.h``, the C testbench
``tb/hls/*.cpp`` and the vector writer ``model/gen_vectors.py``. The compatibility and
testbench headers and the Vitis Tcl come from the package (``flow/data``) by path.

Pitfalls encoded here: a stale result never vouches for a run (outputs are deleted first);
Vitis strips quotes from ``-cflags`` so ``VEC_DIR`` goes in unquoted; csim passing is read
from the testbench's ``TB PASS`` line, not Vitis's exit code alone; vendor IP in the
emitted RTL is reported (``portable_rtl``), since it does not map to ASAP7.

**Generated RTL.** csynth's Verilog is copied to ``build/<point>/hls/rtl/`` with a
manifest (``generated.json``: tool and version, the digest of every input, of the
directives and of every generated file, before and after :func:`normalize`). The copy is
normalized once so that every tool downstream reads it as it reads house RTL: no
`` `timescale`` (the house has none, and a mix makes Verilator stop), no ``#0`` in the
power-on ``initial`` blocks (Verilator, slang and yosys refuse timing controls without a
flag), and Verilator ``lint_off`` metacomments for the style warnings of
:data:`GENERATED_STYLE_WARNINGS` around each file; nothing else changes. A study of
this flavor may hold a hand-written wrapper ``hw/rtl/<top>.sv`` (house style, house port
names ``clk``/``rst_n``/``<s>_valid``...) around the generated top, which Vitis names
``<top>_gen_<top>`` (:func:`module_prefix`); the wrapper plus the generated files are the
design the rtl flavor's steps simulate, prove, replay and synthesize
(:func:`rtl_sources`). Generated code is not hand style: it is linted with the semantic
checks only (:func:`lint_generated`), the wrapper with every rule.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import load_site, subprocess_env, tool_path
from agentsparse.hwtools.slots import job_pool, vendor_slot
from agentsparse.study import StudyError, build_root

from . import DATA, params, vectors

HLS_INC = DATA / "hls"
VITIS_TCL = DATA / "vitis_run.tcl"
LOG_TAIL_LINES = 30
GXX_FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wno-unused-label", "-Wno-unknown-pragmas"]


def _tail(text: str) -> str:
    return "\n".join(text.splitlines()[-LOG_TAIL_LINES:])


def design_sources(root: Path) -> list[Path]:
    return sorted((root / "hw" / "hls").glob("*.cpp"))


def tb_sources(root: Path) -> list[Path]:
    return sorted((root / "tb" / "hls").glob("*.cpp"))


def include_flags(root: Path, gen_dir: Path) -> list[str]:
    """The point's generated header first, then the committed ``hw/hls/gen`` (other
    generated headers live there and are not rendered per point)."""
    committed = root / "hw" / "hls" / "gen"
    extra = [f"-I{committed}"] if gen_dir.resolve() != committed.resolve() else []
    return [f"-I{root / 'hw' / 'hls'}", f"-I{gen_dir}", *extra, f"-I{HLS_INC}"]


def gen_vectors(root: Path, values: dict[str, Any], out: Path) -> dict[str, Any]:
    script = root / "model" / "gen_vectors.py"
    if not script.is_file():
        return {"ok": False, "error": "model/gen_vectors.py missing (the C testbench reads "
                "golden vectors it writes)"}
    if out.exists():
        for f in sorted(out.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
    proc = launch.python([str(script), "--out", str(out)], exe=sys.executable, cwd=root,
                         env=params.run_env(root, values), timeout=600)
    cases = vectors.read_cases(out)
    ok = proc.returncode == 0 and bool(cases)
    res: dict[str, Any] = {"ok": ok, "cases": cases, "dir": str(out)}
    if not ok:
        res["error"] = "gen_vectors.py failed or wrote no cases"
        res["log_tail"] = _tail(proc.output or proc.why())
    return res


def gxx_version() -> str | None:
    gxx = tool_path("g++")
    if gxx is None:
        return None
    out = launch.tool("g++", ["--version"], exe=gxx, timeout=60).stdout
    return out.splitlines()[0].strip() if out else None


def portable(root: Path, gen_dir: Path, vec: Path, build: Path) -> dict[str, Any]:
    """Rule H7: the core and testbench build and pass with plain g++, no vendor header."""
    gxx = tool_path("g++")
    if gxx is None:
        return {"ok": False, "skipped": True, "error": "g++ not found"}
    exe = build / "hls" / "tb_portable"
    exe.parent.mkdir(parents=True, exist_ok=True)
    _use_package(sorted(HLS_INC.glob("*.h")))  # the g++ shim and testbench header
    exe.unlink(missing_ok=True)
    cmd = [gxx, *GXX_FLAGS, *include_flags(root, gen_dir), f"-DVEC_DIR={vec}",
           *map(str, tb_sources(root)), *map(str, design_sources(root)), "-o", str(exe)]
    proc = launch.tool("g++", cmd[1:], exe=gxx, cwd=build, timeout=600)
    if proc.returncode != 0:
        return {"ok": False, "stage": "compile", "error": "g++ build failed",
                "log_tail": _tail(proc.output or proc.why())}
    run = launch.program(exe, cwd=build, timeout=600, env=dict(os.environ))
    log = run.output if run.ran else run.why()
    (build / "hls" / "tb_portable.txt").write_text(log)
    ok = run.returncode == 0 and "TB PASS" in log.splitlines()
    out: dict[str, Any] = {"ok": ok, **tb_verdict(log), "tools": {"g++": gxx_version()}}
    if not ok:
        out.update(error="portable testbench did not print TB PASS", log_tail=_tail(log))
    return out


def tb_verdict(log: str) -> dict[str, Any]:
    """What a C testbench printed under the ``hls_tb.h`` protocol: ``cases`` (the cases it
    compared, one ``TB case=`` line each), ``mismatched`` (those whose mismatch count is not
    0) and ``verdict`` (its last ``TB PASS`` or ``TB FAIL`` line, or None)."""
    lines = log.splitlines()
    bad = {c for c, n in re.findall(r"^TB case=(\S+) mismatches=(-?\d+)", log, re.M)
           if int(n) != 0}
    return {"cases": len(set(re.findall(r"^TB case=(\S+)", log, re.M))),
            "mismatched": len(bad),
            "verdict": next((ln for ln in reversed(lines) if ln in ("TB PASS", "TB FAIL")),
                            None)}


def tb_metrics(res: dict[str, Any]) -> dict[str, Any]:
    """A ``sim_c`` record's metrics from :func:`portable`'s or the Vitis csim result:
    ``vectors`` (the cases the bench compared) and ``bit_exact`` only when it compared:
    true when it passed with cases compared, false when a case mismatched or it printed
    ``TB FAIL`` after comparing cases. A bench that did not build, could not open its
    vectors, stopped before its verdict with no case mismatched, or passed naming no case
    compared nothing, so ``bit_exact`` is left
    out (as the cosim step leaves it out of a run that compared nothing): such a record is
    a failed run, never a check's failure (results.md, "Declared negative controls")."""
    cases = int(res.get("cases") or 0)
    m: dict[str, Any] = {"vectors": cases}
    if res.get("ok") and cases > 0:  # a pass that named no case compared nothing either
        m["bit_exact"] = True
    elif cases > 0 and (res.get("mismatched") or res.get("verdict") == "TB FAIL"):
        m["bit_exact"] = False
    return m


def vitis_version() -> str | None:
    from agentsparse.hwtools._probe import probe

    return probe("vitis_hls", ["-version"], pattern=r"Vitis HLS").get("version")


def _use_package(paths: list[Path]) -> None:
    """Register the package files a tool reads, so the records of this run carry them in
    ``source.package_sources`` and go stale when one changes (``results.pkgsrc``)."""
    from agentsparse.results import pkgsrc

    pkgsrc.use(paths)


def module_prefix(top: str) -> str:
    """Prefix Vitis gives every module it generates for ``top`` (``config_rtl
    -module_prefix``): the generated top is ``<top>_gen_<top>``, so the hand-written
    wrapper can be named ``<top>`` and two units' generated helpers never collide."""
    return f"{top}_gen_"


_DEFINE = re.compile(r"^#define\s+([A-Za-z_]\w*)\s+(-?\w+)\s*$", re.M)


def write_params_tcl(header: Path, out: Path) -> Path | None:
    """The point's parameters (its rendered ``params.h``) as the Tcl array ``P`` the
    directives may read (``$P(DOT_II)``): a directive that follows a parameter changes with
    ``--set`` and ``asp sweep``, and the header (its digest) already makes a point's RTL
    stale. None without a header."""
    if not header.is_file():
        return None
    pairs = _DEFINE.findall(header.read_text(errors="replace"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# GENERATED by asp from the point's params.h: the directives read P(NAME)\n"
                   + "".join(f"set P({k}) {v}\n" for k, v in pairs if not k.endswith("_H")))
    return out


def _vitis_env(root: Path, top: str, gen_dir: Path, vec: Path, work: Path,
               steps: list[str], clk_mhz: float, part: str) -> dict[str, str]:
    proj = work / f"proj_{top}"
    directives = root / "hw" / "hls" / "directives.tcl"
    params_tcl = write_params_tcl(gen_dir / "params.h", work / "params.tcl")
    return {**subprocess_env(),
            "HLS_PROJ": str(proj), "HLS_TOP": top,
            "HLS_SRCS": " ".join(map(str, design_sources(root))),
            "HLS_TB": " ".join(map(str, tb_sources(root))),
            "HLS_CFLAGS": " ".join(include_flags(root, gen_dir)),
            "HLS_TBFLAGS": f"-DVEC_DIR={vec}",
            "HLS_STEPS": ",".join(steps), "HLS_PART": part, "HLS_CLK_MHZ": str(clk_mhz),
            "HLS_RESET_ASYNC": "0", "HLS_MODULE_PREFIX": module_prefix(top),
            "HLS_FLOW_TARGET": "vivado",
            "HLS_DIRECTIVES": str(directives) if directives.is_file() else "",
            "HLS_PARAMS_TCL": str(params_tcl) if params_tcl else ""}


def vitis(root: Path, top: str, gen_dir: Path, vec: Path, build: Path, steps: list[str],
          clk_mhz: float, part: str | None = None, timeout: int = 7200) -> dict[str, Any]:
    """One Vitis run of ``steps`` (``csim``, ``csynth``, ``cosim``) in a fresh project
    ``build/hls/proj_<top>``. ``asp regress`` runs csim and csynth here and the
    co-simulation as a step of its own (:func:`cosim`, on this project)."""
    exe = tool_path("vitis_hls")
    if exe is None:
        return {"ok": False, "skipped": True, "error": "vitis_hls not found (site config)"}
    part = part or load_site().get("part")
    if not part:
        return {"ok": False,
                "error": "no FPGA part: set [target] part or 'part' in the site config"}
    work = build / "hls"
    work.mkdir(parents=True, exist_ok=True)
    _use_package([HLS_INC / "hls_compat.h", HLS_INC / "hls_tb.h", HLS_INC / "hls_tb_stall.h",
                  VITIS_TCL])
    proj = work / f"proj_{top}"
    env = _vitis_env(root, top, gen_dir, vec, work, steps, clk_mhz, part)
    job = "vitis_hls " + "+".join(steps)
    # host-wide limit on concurrent vendor jobs; csim and csynth alone take a light slot
    with vendor_slot(job, pool=job_pool(job)):
        started = time.monotonic()
        proc = launch.vitis_hls(["-f", str(VITIS_TCL)], exe=exe, cwd=work, env=env,
                                timeout=timeout)
    if proc.timed_out:
        return {"ok": False, "error": f"vitis_hls timed out after {timeout}s"}
    log = proc.output if proc.ran else proc.why()
    (work / "vitis_hls_stdout.txt").write_text(log)
    res: dict[str, Any] = {"wall_seconds": round(time.monotonic() - started, 1),
                           "part": part, "steps": steps, "log": str(work / "vitis_hls_stdout.txt"),
                           "tools": {"vitis_hls": vitis_version()}}
    sol = proj / "sol"
    if "csim" in steps:
        res["csim"] = {"ok": "TB PASS" in log.splitlines(), **tb_verdict(log)}
    if "csynth" in steps:
        res["csynth"] = parse_csynth_dir(sol, top)
        if "HLS 200-1603" in log:  # "Design has inferred MAXI bursts and missed bursts"
            # the line names no access; the synthesis summary's burst table does
            res["csynth"]["missed_bursts"] = True
            res["csynth"]["bursts"] = parse_bursts(sol / "syn" / "report" / "csynth.rpt")
    if "cosim" in steps:
        res["cosim"] = parse_cosim(cosim_report(sol, top))
    res["ok"] = proc.returncode == 0 and all(
        (res.get(s) or {}).get("ok") for s in steps)
    if not res["ok"]:
        res["errors"] = [ln for ln in log.splitlines() if ln.startswith("ERROR")][:10]
        res["log_tail"] = _tail(log)
    return res


def cosim(root: Path, top: str, gen_dir: Path, vec: Path, build: Path, clk_mhz: float,
          part: str | None = None, *, silence_s: float, timeout: float = 7200,
          echo: Any = None) -> dict[str, Any]:
    """Vitis co-simulation of the project :func:`vitis` synthesized (``build/hls/
    proj_<top>``, reopened: no csynth again), under the progress watchdog
    (:mod:`.cosim_watch`, ``silence_s``; 0: none) and the wall limit ``timeout``. The result
    is :func:`vitis`'s, its ``cosim`` the parsed report, plus ``watchdog`` (the verdict)."""
    from . import cosim_watch

    exe = tool_path("vitis_hls")
    if exe is None:
        return {"ok": False, "skipped": True, "error": "vitis_hls not found (site config)"}
    part = part or load_site().get("part")
    work = build / "hls"
    sol = work / f"proj_{top}" / "sol"
    if not (sol / "syn").is_dir():
        return {"ok": False, "error": f"no csynth result in {sol} to co-simulate (the hls "
                "step runs csynth first)"}
    _use_package([HLS_INC / "hls_compat.h", HLS_INC / "hls_tb.h", VITIS_TCL])
    # a stale result never vouches for a run: the last co-simulation's files go first
    shutil.rmtree(sol / "sim", ignore_errors=True)
    env = {**_vitis_env(root, top, gen_dir, vec, work, ["cosim"], clk_mhz, part or ""),
           "HLS_REOPEN": "1"}

    def beat(elapsed: float) -> None:
        if echo:
            echo(f"   ... cosim: {elapsed:.0f} s, {max(watch.done, 0)} of "
                 f"{watch.calls if watch.calls is not None else '?'} call(s) finished, "
                 f"last progress {watch.quiet_s:.0f} s ago ({watch.last_what})")

    job = "vitis_hls cosim"
    with vendor_slot(job, pool=job_pool(job)):
        # the silence is counted from here: time spent waiting for the slot is not the
        # co-simulation's (a slot held by another job was read as a hang)
        watch = cosim_watch.Watch(sol / "sim", silence_s)
        started = time.monotonic()
        proc = launch.watch("vitis_hls", ["-f", str(VITIS_TCL)], exe=exe, cwd=work, env=env,
                            timeout=timeout, on_line=watch.line, heartbeat=beat,
                            heartbeat_s=cosim_watch.HEARTBEAT_S,
                            stop=watch if silence_s > 0 else None,
                            stop_poll_s=cosim_watch.POLL_S)
    log = proc.output
    if not proc.ran:
        log += f"\n# {proc.why()}\n"
    (work / "vitis_hls_cosim_stdout.txt").write_text(log)
    res: dict[str, Any] = {"wall_seconds": round(time.monotonic() - started, 1),
                           "part": part, "steps": ["cosim"],
                           "log": str(work / "vitis_hls_cosim_stdout.txt"),
                           "tools": {"vitis_hls": vitis_version()},
                           "watchdog": watch.verdict()}
    if proc.stopped:
        res["cosim"] = {"ok": False, "status": "stopped", "error": proc.stopped}
    elif proc.timed_out:
        res["cosim"] = {"ok": False, "status": "timed out",
                        "error": f"vitis_hls co-simulation timed out after {timeout:g} s "
                                 "(study.toml [cosim] timeout)"}
    else:
        res["cosim"] = parse_cosim(cosim_report(sol, top))
    res["ok"] = proc.returncode == 0 and bool(res["cosim"].get("ok"))
    if not res["ok"]:
        res["errors"] = [ln for ln in log.splitlines() if ln.startswith("ERROR")][:10]
        res["log_tail"] = _tail(log)
    return res


# ── report parsers (moved from the template's flavors/hls/ci/parse_reports.py) ────────────


def _text(root: ET.Element | None, path: str) -> str | None:
    if root is None:
        return None
    e = root.find(path)
    return e.text.strip() if e is not None and e.text else None


def _num(s: str | None) -> Any:
    if s is None:
        return None
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def parse_csynth(xml_path: Path) -> dict[str, Any]:
    r = ET.parse(xml_path).getroot()
    res = r.find("AreaEstimates/Resources")
    lat = r.find("PerformanceEstimates/SummaryOfOverallLatency")
    return {
        "tool_version": _text(r, "ReportVersion/Version"),
        "part": _text(r, "UserAssignments/Part"),
        "target_clock_ns": _num(_text(r, "UserAssignments/TargetClockPeriod")),
        "estimated_clock_ns": _num(_text(
            r, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod")),
        "latency_cycles": {"best": _num(_text(lat, "Best-caseLatency")),
                           "worst": _num(_text(lat, "Worst-caseLatency"))},
        "interval_cycles": {"min": _num(_text(lat, "Interval-min")),
                            "max": _num(_text(lat, "Interval-max"))},
        "resources": {k: _num(_text(res, k)) for k in ("LUT", "FF", "DSP", "BRAM_18K", "URAM")},
    }


LOOP_ROW = re.compile(r"^\s*\|-\s*([\w<>:]+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|"
                      r"\s*(\S+)\s*\|\s*(\S+)\s*\|")


def parse_loops(rpt_dir: Path) -> list[dict[str, Any]]:
    """Per-loop II rows from every ``*_csynth.rpt`` (``|- label | lat | lat | iter | II |``)."""
    rows = []
    for rpt in sorted(rpt_dir.glob("*_csynth.rpt")):
        for line in rpt.read_text().splitlines():
            m = LOOP_ROW.match(line)
            if m:
                rows.append({"loop": m.group(1), "module": rpt.stem.replace("_csynth", ""),
                             "latency_min": _num(m.group(2)), "latency_max": _num(m.group(3)),
                             "iteration_latency": _num(m.group(4)),
                             "achieved_II": _num(m.group(5)), "target_II": _num(m.group(6))})
    return rows


def cosim_report(sol: Path, top: str) -> Path:
    """The co-simulation report of ``top`` in solution ``sol``: Vitis names it after the
    generated top, ``<prefix><top>_cosim.rpt`` under the flow's ``-module_prefix``
    (:func:`module_prefix`), else ``<top>_cosim.rpt`` (2026-11-29: only the second was
    looked for, so a passing co-simulation read as "no cosim report")."""
    report = sol / "sim" / "report"
    for name in (f"{module_prefix(top)}{top}_cosim.rpt", f"{top}_cosim.rpt"):
        if (report / name).exists():
            return report / name
    return report / f"{module_prefix(top)}{top}_cosim.rpt"


def parse_cosim(rpt: Path) -> dict[str, Any]:
    """Status plus min/avg/max latency over every top-level call the testbench made."""
    if not rpt.exists():
        return {"ok": False, "error": f"no cosim report {rpt.name}"}
    for line in rpt.read_text().splitlines():
        if line.strip().startswith("|") and "Verilog" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            lat = [(_num(c) if c != "NA" else None) for c in cells[2:5]]
            return {"ok": cells[1] == "Pass", "status": cells[1], "latency_min": lat[0],
                    "latency_avg": lat[1], "latency_max": lat[2]}
    return {"ok": False, "error": "cosim report has no Verilog row"}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_bursts(rpt: Path) -> dict[str, Any] | None:
    """The "M_AXI Burst Information" section of ``csynth.rpt``, which the log's HLS
    200-1603 line ("inferred MAXI bursts and missed bursts, see ... synthesis summary")
    points to without naming an access: ``{"inferred": [...], "missed": [...], "covered":
    [...], "widen": [...]}``, each access ``{"where" (file:line), "direction", "loop",
    "loop_where", "length", "code", "problem"}``. A *covered* failure is an outer loop that
    does not burst across iterations of an access that bursts in an inner loop (214-232 on
    ``frame_loop`` while ``raw_loop`` bursts): no request is lost. *Widen* failures
    (214-353) are a width Vitis did not widen, not a missed burst. None when the report has
    no such section."""
    if not rpt.is_file():
        return None
    lines = rpt.read_text(errors="replace").splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if "All M_AXI Variable Accesses" in ln)
    except StopIteration:
        return None
    head: list[str] | None = None
    rows: list[dict[str, str]] = []
    for ln in lines[start + 1:]:
        if ln.startswith("=") or (ln.startswith("*") and head):
            break
        if not ln.strip().startswith("|"):
            continue
        cells = _cells(ln)
        if head is None:
            head = cells
            continue
        if len(cells) == len(head):
            rows.append(dict(zip(head, cells, strict=True)))

    def short(loc: str) -> str:
        m = re.match(r".*?([^/:]+:\d+)(?::\d+)?$", loc)
        return m.group(1) if m else loc

    out: dict[str, Any] = {"inferred": [], "missed": [], "covered": [], "widen": []}
    for r in rows:
        acc = {"where": short(r.get("Access Location", "")), "direction": r.get("Direction", ""),
               "loop": r.get("Loop", ""), "loop_where": short(r.get("Loop Location", "")),
               "length": r.get("Length", ""), "code": r.get("Resolution", ""),
               "problem": r.get("Problem", "")}
        status = r.get("Burst Status", "")
        if status == "Inferred":
            out["inferred"].append(acc)
        elif status == "Widen Fail":
            out["widen"].append(acc)
        elif status:
            out["missed"].append(acc)
    bursting = {(a["where"], a["direction"]): a["loop"] for a in out["inferred"]}
    for a in list(out["missed"]):
        inner = bursting.get((a["where"], a["direction"]))
        if inner and inner != a["loop"]:
            out["missed"].remove(a)
            out["covered"].append({**a, "bursts_in": inner})
    return out


def burst_note(b: dict[str, Any] | None) -> str:
    """One line for the regression's ``hls`` step about HLS 200-1603, naming the accesses."""
    if b is None:
        return ("Vitis reports missed m_axi bursts (HLS 200-1603) and csynth.rpt has no M_AXI "
                "burst table to name them: check that every streamed array bursts")
    if b["missed"]:
        return ("Vitis reports missed m_axi bursts (HLS 200-1603): " + "; ".join(
            f"{a['direction']} at {a['where']} in {a['loop'] or '?'} ({a['code']}: "
            f"{a['problem']})" for a in b["missed"][:4])
            + (f"; {len(b['missed']) - 4} more" if len(b["missed"]) > 4 else "")
            + " (csynth.rpt, M_AXI Burst Information)")
    covered = sorted({f"{a['loop']} ({a['code']})" for a in b["covered"]})
    inner = sorted({a["bursts_in"] for a in b["covered"]})
    parts = []
    if covered:
        parts.append(f"only outer loops do not burst across iterations ({', '.join(covered)}); "
                     f"the same accesses burst in {', '.join(inner)}")
    if b["widen"]:
        parts.append(f"{len(b['widen'])} access(es) not widened (214-353), which is no miss")
    return ("Vitis reports missed m_axi bursts (HLS 200-1603), none of them a lost burst: "
            + "; ".join(parts or ["no failed access listed"]))


def vendor_ip(sol: Path) -> dict[str, Any]:
    """Vitis writes ``*_ip.tcl`` beside the RTL for every Xilinx IP it instantiates
    (floating-point cores, some dividers); portable RTL has none."""
    files = sorted(p.name for p in (sol / "syn" / "verilog").glob("*_ip.tcl"))
    return {"portable_rtl": not files, "vendor_ip_tcl": files}


def parse_csynth_dir(sol: Path, top: str) -> dict[str, Any]:
    xml = sol / "syn" / "report" / f"{top}_csynth.xml"
    if not xml.exists():
        return {"ok": False, "error": f"no {xml.name}"}
    out = {"ok": True, **parse_csynth(xml), "loops": parse_loops(sol / "syn" / "report"),
           **vendor_ip(sol)}
    return out


def csynth_metrics(cs: dict[str, Any], clk_mhz: float,
                   warnings: list[str] | None = None) -> dict[str, Any]:
    """The metrics of csynth's ``est_hls`` record (results.md): its resource estimate under
    the resource names, its clock and latency under names of their own
    (``results.records.CSYNTH_METRICS``): the latency and interval are the worst case at the
    loops' trip-count maximum (``set_directive_loop_tripcount``), not a latency of the unit;
    the clock is the estimated one."""
    r = cs.get("resources") or {}
    bram18 = r.get("BRAM_18K")
    est = cs.get("estimated_clock_ns")
    target = cs.get("target_clock_ns") or round(1000.0 / clk_mhz, 3)
    m: dict[str, Any] = {"lut": r.get("LUT"), "ff": r.get("FF"), "dsp": r.get("DSP"),
                         "uram": r.get("URAM"),
                         "bram_tiles": None if bram18 is None else bram18 / 2,
                         "latency_max_cycles": ((cs.get("latency_cycles") or {}).get("worst"),
                                                "cycles"),
                         "interval_max_cycles": ((cs.get("interval_cycles") or {}).get("max"),
                                                 "cycles")}
    if isinstance(est, (int, float)):
        m["est_wns_ns"] = (round(target - est, 3), "ns")
        m["est_fmax_mhz"] = (round(1000.0 / est, 1), "MHz")
    out: dict[str, Any] = {}
    for k, v in m.items():
        x = v[0] if isinstance(v, tuple) else v
        if x is None or _is_number(x):
            if x is not None:
                out[k] = v
        elif k in UNDEFINED_OK:
            # a latency csynth leaves undefined ("undef": a loop bounded at run time with
            # no trip count): the metric is left out, not the record (latency_undefined)
            continue
        else:  # any other value that is no number: left out, and said (never silently)
            if warnings is not None:
                warnings.append(f"csynth reported {k} as {x!r}, not a number: left out of "
                                "the record")
            else:
                raise ValueError(f"csynth reported {k} as {x!r}, not a number")
    return out


# the csynth metrics an undefined value may leave out (no trip count on a loop)
UNDEFINED_OK = ("latency_max_cycles", "interval_max_cycles")


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def latency_undefined(cs: dict[str, Any]) -> str:
    """What to do when csynth's latency or interval is not a number (2026-11-29: the
    estimate record was refused, the step failing with no hint), else ``""``."""
    lat = (cs.get("latency_cycles") or {}).get("worst")
    ii = (cs.get("interval_cycles") or {}).get("max")
    if all(v is None or _is_number(v) for v in (lat, ii)):
        return ""
    return (f"csynth's latency is undefined (latency {lat}, interval {ii}): a loop bounded "
            "at run time has no trip count, so the record carries no latency metric; give "
            "each such loop set_directive_loop_tripcount (or a #pragma HLS loop_tripcount) "
            "with its maximum")


def write_result(build: Path, doc: dict[str, Any]) -> Path:
    """``build/<point>/hls_result.json``: the structured result the seam check and
    ``hwtools.hls.result`` read."""
    path = build / "hls_result.json"
    path.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    return path


# ── generated RTL: export, manifest, the rtl view of an hls study ───────────────────────

GEN_DIR = Path("hls") / "rtl"  # under build/<point>/
MANIFEST = "generated.json"
GEN_SUFFIXES = (".v", ".sv")
# Verilator warnings Vitis' Verilog raises by construction (style, not behaviour): its
# files hold several modules, it zero-extends on purpose, keeps unused pipeline wires.
# Every other warning (combinational loops UNOPTFLAT, MULTIDRIVEN, LATCH, UNDRIVEN,
# SELRANGE, PINMISSING, ...) stays on: the semantic checks.
GENERATED_STYLE_WARNINGS = ("DECLFILENAME", "UNUSEDSIGNAL", "UNUSEDPARAM", "UNUSEDGENVAR",
                            "WIDTHEXPAND", "WIDTHTRUNC", "WIDTHCONCAT", "WIDTHXZEXPAND",
                            "CASEINCOMPLETE", "PINCONNECTEMPTY", "STMTDLY", "INITIALDLY",
                            "VARHIDDEN", "PROCASSINIT", "GENUNNAMED", "EOFNEWLINE",
                            "TIMESCALEMOD", "SYNCASYNCNET", "BLKSEQ",
                            # Vitis' AXI master adapter: zero-width vectors of the
                            # features it leaves out ([-1:0]), and `<=` in its always @*
                            # blocks (Verilator schedules it as `=`; Vitis' cosim checks it)
                            "ASCRANGE", "COMBDLY")
# Vitis' own stream FIFOs (``<prefix>fifo_w<W>_d<D>_S|A``, the dataflow start FIFOs
# ``<prefix>start_for_<proc>``): their shift register declares a ``reset`` the FIFO leaves
# unconnected, by construction, in every dataflow design with an internal FIFO. In those
# files PINMISSING is a property of the vendor's library, not of the design: it is off
# there too; elsewhere (the user's processes, the dataflow top) it stays a semantic check
# (2026-11-29: every dataflow study's hls step failed on it).
# Anchored to the vendor's names: the flow's own module prefix (module_prefix), then
# fifo_w<W>_d<D>_S|A or start_for_<process>_U0, so a user module such as
# restart_for_loop, <prefix>start_for_my_task or <prefix>my_fifo_w8_d2_S keeps the check
# (2026-11-29, two review rounds).
VENDOR_FIFO_NAME = r"(?:fifo_w\d+_d\d+_[SA]|start_for_\w+_U0)\b"


def vendor_fifo(prefix: str = "") -> re.Pattern[str]:
    """A ``module`` line of one of Vitis' own FIFO modules under ``prefix``."""
    return re.compile(rf"^\s*module\s+{re.escape(prefix)}{VENDOR_FIFO_NAME}", re.M)

VENDOR_FIFO_WARNINGS = ("PINMISSING",)


class GeneratedRtlError(StudyError):
    """The generated RTL of an hls study is missing or older than its inputs."""


class GeneratedRtlEdited(GeneratedRtlError):
    """A generated file was changed or removed after generation: never a tool's absence."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files_digest(paths: list[Path], base: Path | None = None) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: q.name if base is None else str(q)):
        name = p.name if base is None else p.relative_to(base).as_posix() \
            if p.is_relative_to(base) else p.name
        h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def input_files(root: Path, gen_dir: Path) -> dict[str, list[Path]]:
    """Every file csynth reads: the study's C++ (``hw/hls``, the point's ``params.h``
    instead of the committed one), its directives, and the package's header and Tcl."""
    hls_dir = root / "hw" / "hls"
    own = sorted(p for p in hls_dir.rglob("*") if p.is_file() and p.suffix in
                 (".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx")
                 and "gen" not in p.relative_to(hls_dir).parts[:-1])
    gen = sorted(p for p in gen_dir.glob("*.h"))
    committed = hls_dir / "gen"
    if committed.resolve() != gen_dir.resolve():  # headers not rendered per point
        gen += sorted(p for p in committed.glob("*.h") if not (gen_dir / p.name).is_file())
    # what Vitis reads of the package: the compat header (its Vitis branch) and the Tcl;
    # the g++ shim and the testbench header never reach csynth
    package = [HLS_INC / "hls_compat.h", VITIS_TCL]
    directives = [p for p in [hls_dir / "directives.tcl"] if p.is_file()]
    return {"sources": own + gen, "directives": directives, "package": package, "own": own}


def inputs_digest(root: Path, top: str, gen_dir: Path, part: str, clk_mhz: float) -> str:
    files = input_files(root, gen_dir)
    h = hashlib.sha256()
    for group in ("sources", "directives", "package"):
        h.update(group.encode() + _files_digest(files[group]).encode())
    h.update(json.dumps({"top": top, "part": part, "clk_mhz": float(clk_mhz),
                         "prefix": module_prefix(top)}, sort_keys=True).encode())
    return h.hexdigest()


def rtl_dir(build: Path) -> Path:
    return build / GEN_DIR


def export_rtl(root: Path, top: str, build: Path, gen_dir: Path, part: str, clk_mhz: float,
               tool_version: str | None) -> dict[str, Any]:
    """Copy csynth's Verilog (and the memory images beside it) to ``build/<point>/hls/rtl``
    and write the manifest and the Verilator waiver file. Returns the manifest."""
    src = build / "hls" / f"proj_{top}" / "sol" / "syn" / "verilog"
    files = sorted(p for p in src.glob("*") if p.is_file() and p.suffix in
                   (*GEN_SUFFIXES, ".dat"))
    if not any(p.suffix in GEN_SUFFIXES for p in files):
        raise GeneratedRtlError(f"csynth wrote no Verilog under {src}")
    dest = rtl_dir(build)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    original: dict[str, str] = {}
    for p in files:
        data = p.read_bytes()
        original[p.name] = _sha(data)
        if p.suffix in GEN_SUFFIXES:
            (dest / p.name).write_text(normalize(data.decode(errors="replace"),
                                                 module_prefix(top)))
        else:
            shutil.copy2(p, dest / p.name)
    copied = sorted(dest.glob("*"))
    ins = input_files(root, gen_dir)
    gen_top = module_prefix(top) + top
    manifest = {
        "generated_by": "vitis_hls", "tool_version": tool_version or "unknown",
        "flavor": "hls", "top_function": top, "module": gen_top,
        "module_prefix": module_prefix(top), "flow_target": "vivado", "part": part,
        "clk_mhz": float(clk_mhz),
        "inputs_sha256": inputs_digest(root, top, gen_dir, part, clk_mhz),
        "directives_sha256": _files_digest(ins["directives"]) if ins["directives"] else "none",
        "sources_sha256": _files_digest(ins["sources"]),
        # the design a reader means by "the same design": the study's own C++ and its
        # directives, without the point's generated headers (every point's params.h differs)
        "design_sha256": _files_digest(ins["own"] + ins["directives"]),
        "rtl_sha256": _files_digest(copied),
        "files": {p.name: _sha(p.read_bytes()) for p in copied},
        "files_as_generated": original,
        "normalized": NORMALIZED,
    }
    if not any(f"module {gen_top}" in p.read_text(errors="replace") for p in copied
               if p.suffix in GEN_SUFFIXES):
        raise GeneratedRtlError(f"no module {gen_top} in the generated RTL ({dest})")
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


NORMALIZED = ("`timescale removed; #0 removed from power-on initial assignments; Verilator "
              "lint_off/lint_on metacomments for the generated code's style warnings added "
              "at the file's start and end, and in Vitis' own stream FIFO files for "
              "PINMISSING too (agentsparse.flow.hls.normalize)")
_TIMESCALE = re.compile(r"^\s*`timescale\b.*$", re.M)
_ZERO_DELAY = re.compile(r"^(\s*)#0\s+(?=\w)", re.M)


def normalize(text: str, prefix: str = "") -> str:
    """The generated Verilog as every downstream tool can read it (module doc): only the
    `` `timescale`` line and the ``#0`` of power-on initialisation go, and the style
    warnings are turned off for this file alone (turned on again at its end); in a file of
    Vitis' own stream FIFOs (:func:`vendor_fifo` under the flow's module ``prefix``)
    PINMISSING as well."""
    body = _ZERO_DELAY.sub(r"\1", _TIMESCALE.sub("", text))
    rules = GENERATED_STYLE_WARNINGS + (VENDOR_FIFO_WARNINGS
                                        if vendor_fifo(prefix).search(body) else ())
    off = " ".join(f"/* verilator lint_off {r} */" for r in rules)
    on = " ".join(f"/* verilator lint_on {r} */" for r in rules)
    head = ("// GENERATED by Vitis HLS; normalized by asp (agentsparse.flow.hls.normalize): "
            "style warnings off in this file only\n")
    return f"{head}{off}\n{body.rstrip()}\n{on}\n"


def read_manifest(build: Path) -> dict[str, Any] | None:
    path = rtl_dir(build) / MANIFEST
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def generated_files(build: Path) -> list[Path]:
    return sorted(p for p in rtl_dir(build).glob("*") if p.suffix in GEN_SUFFIXES)


def check_generated(root: Path, top: str, build: Path, gen_dir: Path, part: str | None,
                    clk_mhz: float) -> dict[str, Any]:
    """The manifest of the generated RTL in ``build``, or :class:`GeneratedRtlError` when
    it is missing, edited, or older than the C++, the directives, the point's parameters,
    the part or the clock."""
    m = read_manifest(build)
    hint = "run `asp regress --through hls` (Vitis csynth) to generate it"
    if m is None:
        raise GeneratedRtlError(f"no generated RTL under {rtl_dir(build)}: {hint}")
    part = part or load_site().get("part") or ""
    if m.get("inputs_sha256") != inputs_digest(root, top, gen_dir, part, clk_mhz):
        raise GeneratedRtlError(f"generated RTL under {rtl_dir(build)} is stale (C++, "
                                f"directives, parameters, part or clock changed): {hint}")
    for name, sha in (m.get("files") or {}).items():
        p = rtl_dir(build) / name
        if not p.is_file() or _sha(p.read_bytes()) != sha:
            raise GeneratedRtlEdited(f"generated file {p} was changed or removed after "
                                     f"generation: {hint}")
    return m


def wrapper_sources(root: Path) -> list[Path]:
    """The hand-written RTL of an hls study (``hw/rtl/*.sv``): the wrapper around the
    generated top and anything else written by hand."""
    return sorted((root / "hw" / "rtl").glob("*.sv"))


def has_rtl_view(root: Path) -> bool:
    """An hls study whose generated RTL the rtl steps can run on: it has a wrapper."""
    return bool(wrapper_sources(root))


def rtl_sources(root: Path, build: Path | None = None, *, check: bool = True) -> list[Path]:
    """The design an rtl step builds for an hls study: the wrapper(s) and the generated
    files of ``build`` (default ``build/default``), checked current unless ``check`` is
    False."""
    from agentsparse import study as study_mod

    from . import params

    build = build or build_root(root) / "default"
    if check:
        st = study_mod.load(root)
        gen_dir = (root / params.HEADER["hls"].parent if build.name == "default"
                   else build / "gen")
        part = st.target.get("part", "site")
        check_generated(root, st.top, build, gen_dir,
                        None if part in (None, "", "site") else str(part),
                        float(st.target.get("clk_mhz", 300)))
    return [*wrapper_sources(root), *generated_files(build)]


def record_tools(manifest: dict[str, Any] | None) -> dict[str, str]:
    """What every record of a step on the generated RTL carries in ``tools``: that the RTL
    is generated, by which tool and version, from which directives and sources."""
    if not manifest:
        return {}
    return {"rtl_origin": f"generated (flavor hls, {manifest.get('generated_by')} "
                          f"{manifest.get('tool_version')}, module {manifest.get('module')})",
            "hls_tool": f"{manifest.get('generated_by')} {manifest.get('tool_version')}",
            "hls_directives_sha256": str(manifest.get("directives_sha256")),
            "hls_sources_sha256": str(manifest.get("sources_sha256")),
            **({"hls_design_sha256": str(manifest["design_sha256"])}
               if manifest.get("design_sha256") else {}),
            "hls_rtl_sha256": str(manifest.get("rtl_sha256"))}


def lint_generated(root: Path, build: Path, incdirs: list[Path]) -> dict[str, Any]:
    """The generated RTL with the semantic checks only (Verilator -Wall less
    :data:`GENERATED_STYLE_WARNINGS`), and the hand-written wrapper with every rule
    (``agentsparse.lint.lint_files``: house style, Verilator, the hierarchy checks S6 and
    S14 through the generated core, S13)."""
    from agentsparse.lint import core, tools

    out: dict[str, Any] = {"violations": [], "notes": []}
    m = read_manifest(build) or {}
    gen = generated_files(build)
    exe = tools.find("verilator", "verilator")
    if exe is None:
        out.update(skipped=True, ok=False, error="verilator not found")
        return out
    cmd = ["--lint-only", "-Wall", "--top-module", str(m.get("module")),
           *[f"-I{d}" for d in incdirs], *map(str, gen)]
    proc = launch.verilator(cmd, exe=exe, timeout=300, cwd=rtl_dir(build))
    text = proc.output if proc.ran else proc.why()
    for ln in text.splitlines():
        if ln.startswith("%Warning") or (ln.startswith("%Error") and "Exiting due" not in ln):
            out["violations"].append(f"generated: {ln.strip()}")
    if proc.returncode != 0 and not out["violations"]:
        out["violations"].append(f"generated: verilator exit {proc.returncode}: "
                                 + _tail(text)[-400:])
    wrappers = wrapper_sources(root)
    if wrappers:
        rep = core.lint_files(wrappers, include_dirs=[rtl_dir(build), *incdirs])
        gen_dir = rtl_dir(build).resolve()
        for v in rep.violations:
            path = Path(v.file) if Path(v.file).is_absolute() else Path.cwd() / v.file
            if v.waived or path.resolve().parent == gen_dir:
                continue  # a generated file: judged by the semantic run above
            out["violations"].append(f"{v.file}:{v.line}: {v.rule} {v.message}")
        out["notes"] += [n for n in rep.notes if "S6 (hierarchy) not checked" not in n]
        out["hierarchy"] = _hierarchy_checks(wrappers, gen, incdirs, out)
        out["gaps"] = list(rep.gaps)
    out["ok"] = not out["violations"]
    out["checked"] = {"generated": [p.name for p in gen],
                      "wrapper": [p.name for p in wrappers]}
    return out


def _hierarchy_checks(wrappers: list[Path], gen: list[Path], incdirs: list[Path],
                      out: dict[str, Any]) -> list[str]:
    """S6 (no path from a stream's ready to its valid or payload), S14 and S15 of every
    wrapper, through the generated core (``lint.cone`` on the wrapper and the generated
    files together; ``lint_files`` alone cannot see the generated modules)."""
    from agentsparse.lint import cone, sv

    checked = []
    for w in wrappers:
        f = sv.load(w, w.name, [])
        if not f.modules:
            continue
        found, note = cone.check_module([*wrappers, *gen], f.modules[0].name, f.header,
                                        incdirs)
        if note:
            out["violations"].append(f"{w.name}: {note} (a gap, not a pass)")
            continue
        checked.append(f.modules[0].name)
        for x in found:
            out["violations"].append(f"{w.name}: {x.rule} {cone.message(x)}")
    return checked


NO_WRAPPER = ("no hand-written wrapper hw/rtl/<top>.sv around the generated RTL: the rtl "
              "steps (simulation, prove, gls) need one with the house port names")
