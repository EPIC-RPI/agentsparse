"""Bitstream build for the memory-path harness: package the kernel (.xo, about a minute)
and link it for the site card (v++, 45 to 90 minutes), parameterised by the kernel's unit
list and the unit sources. Nothing is copied into the study: the build directory holds the
generated top, the header, the kernel descriptor, the link configuration and the outputs.

    prep = prepare(build_dir, units=["mp_passthrough", "mp_index_gather"])
    package_xo(prep)                  # synchronous
    start_link(prep)                  # detached (setsid): survives the calling process
    status(build_dir)                 # running / done / failed, WNS, achieved clock

Site keys (``~/.config/agentsparse/site.json``): ``part``, ``tools.vivado``; optional
``platform`` (default: the one platform directory under the Xilinx root matching the
part's card), ``vitis_settings`` (default: derived from the Vivado path). No machine path
is hard-coded here.

Pitfalls encoded:
- user-managed RTL kernels with AXI masters are not routed to memory automatically: the
  link configuration always carries ``sp=<kernel>_1.gmem:HBM[n]`` (without it the link
  succeeds and every buffer allocation on the card returns NULL);
- the IP is staged before Vivado sees it (:func:`stage_ip`): sources flat in ``ip/src``,
  every header at its path below one include root ``ip/include`` (``include
  "common_cells/assertions.svh"`` resolves there), so the packaged core holds every header
  at a path its includes resolve; ``-import_files`` flattened headers next to the sources
  and dropped the include roots (absolute paths outside the IP), and the first link of a
  kernel with vendored PULP cells failed 13 minutes in;
- the packaged .xo is elaborated the way the link synthesises it (``check_kernel_ip.tcl``:
  the core instantiated from the .xo's IP repository, ``synth_design -rtl -mode
  out_of_context``, about a minute) and checked for its kernel descriptor, every RTL
  source and every header (a missing file otherwise fails 13 to 40 minutes in);
- ``--save-temps`` keeps the routed checkpoint, so a silicon-only failure can be traced;
  after a successful link the script deletes the rest of ``_x`` (``hwtools.linkkeep``:
  the routed checkpoint, the reports, ``runme.log`` and the instance names stay, about
  250 MB of the ~1 GB; ``link_keep.log`` says what went; ``ASP_LINK_KEEP=all`` keeps it
  whole);
- the Vitis settings script is sourced before ``set -u`` (it reads unset variables);
- the link runs detached with its exit code written to a file, so a finished link is
  detected from the file, never by matching a process command line.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.hwtools import launch
from agentsparse.hwtools.site import load_site, tool_path
from agentsparse.hwtools.slots import handoff, vendor_slot
from agentsparse.hwtools.vivado import parse_timing_summary

from .. import kernel

HERE = Path(__file__).parent
PACKAGE_TCL = HERE / "package_kernel.tcl"
CHECK_TCL = HERE / "check_kernel_ip.tcl"
HEADER_SUFFIXES = (".svh", ".vh")
IP_VENDOR, IP_LIBRARY = "agentsparse.org", "harness"
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_INCLUDE = re.compile(r'^[ \t]*`include[ \t]+"([^"]+)"', re.M)
DEFAULT_BANK = 0
MAX_LINK_THREADS = 16


def vendor_paths() -> dict[str, Any]:
    """Vivado, Vitis settings, platform and part from the site configuration."""
    site = load_site()
    vivado = tool_path("vivado")
    out: dict[str, Any] = {"vivado": vivado, "part": site.get("part")}
    settings = site.get("vitis_settings")
    platform = site.get("platform")
    if vivado:
        vroot = Path(vivado).resolve().parents[1]  # .../Vivado/<version>
        xroot = vroot.parents[1]  # the Xilinx install root
        if not settings:
            cand = xroot / "Vitis" / vroot.name / "settings64.sh"
            settings = str(cand) if cand.exists() else None
        if not platform and out["part"]:
            card = re.search(r"xc(u\d+)", out["part"])
            plats = sorted((xroot / "platforms").glob(f"*{card.group(1)}*")) if card else []
            platform = plats[0].name if len(plats) == 1 else None
    out["vitis_settings"] = settings
    out["platform"] = platform
    return out


def kernel_xml(name: str, p: dict[str, Any]) -> str:
    """The Vitis kernel descriptor. The ``gmem`` argument is synthetic: it exists only so
    the link's ``sp=`` directive can bind the master to a memory bank; its register offset
    0x800 is outside the harness's register map, so a host write there is dropped."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<root versionMajor="1" versionMinor="6">
  <kernel name="{name}" language="ip" vlnv="agentsparse.org:harness:{name}:1.0"
          attributes="" preferredWorkGroupSizeMultiple="0" workGroupSize="1"
          interrupt="false" hwControlProtocol="user_managed">
    <ports>
      <port name="s_axi_control" mode="slave" range="0x1000" dataWidth="32"
            portType="addressable" base="0x0"/>
      <port name="m_axi_gmem" mode="master" range="0xFFFFFFFFFFFFFFFF"
            dataWidth="{p['BEAT_W']}" portType="addressable" base="0x0"/>
      <port name="ap_clk" mode="slave" dataWidth="1" portType="clock"/>
      <port name="ap_rst_n" mode="slave" dataWidth="1" portType="reset"/>
    </ports>
    <args>
      <arg name="gmem" addressQualifier="1" id="0" port="m_axi_gmem" size="0x8"
           offset="0x800" hostOffset="0x0" hostSize="0x8" type="ulong*"/>
    </args>
  </kernel>
</root>
"""


def link_cfg(name: str, bank: int) -> str:
    return (
        f"# v++ link configuration for {name} (generated).\n"
        "[connectivity]\n"
        f"sp={name}_1.gmem:HBM[{bank}]\n\n"
        "[advanced]\n"
        f"param=general.maxThreads={MAX_LINK_THREADS}\n"
    )


def prepare(build_dir: str | Path, *, units: list[str], name: str = "mp_krnl",
            extra_sources: list[str | Path] = (), include_dirs: list[str | Path] = (),
            overrides: dict[str, Any] | None = None,
            bank: int = DEFAULT_BANK, clk_mhz: int | None = None,
            study_params: dict[str, Any] | None = None,
            study_units: dict[str, Any] | None = None,
            unit_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the generated sources, kernel descriptor and link configuration.
    ``study_params`` (study parameters the build overrode) are kept in build.json, so the
    card's records carry them. What identifies the build (since 2026-11-25, as the
    operator build writes it: ``operator.fpga.build.provenance``): ``build_id``,
    ``requested_mhz``, the package's and each study's commit; ``study_units`` (unit ->
    ``{"study", "sources_sha256"}``) and ``unit_params`` (unit -> the study's parameters
    at its default point when built), which a card run compares with the study then
    (``bridge.engine_run.files_match``: ``tools.unit_matches_bitstream``)."""
    if units[0] != kernel.BASELINE:
        raise ValueError(f"unit 0 must be the baseline {kernel.BASELINE}")
    build = Path(build_dir).resolve()
    gen = kernel.write_build(build, name, units, overrides, extra_sources)
    p = gen["params"]
    # the library cells the units use too (the harness's own are in harness_sources):
    # a unit's spill_register or lzc, and the packages they import, compiled first
    sources = lib.with_library([*kernel.harness_sources(),
                                *kernel.unit_sources(units, list(extra_sources)),
                                gen["top_file"]])
    for src in sources:
        if not Path(src).is_file():
            raise FileNotFoundError(src)
    (build / "sources.txt").write_text("\n".join(str(s) for s in sources) + "\n")
    (build / "kernel.xml").write_text(kernel_xml(name, p))
    (build / "link.cfg").write_text(link_cfg(name, bank))
    prep = {"build_dir": str(build), "name": name, "units": units, "bank": bank,
            "params": p, "clk_mhz": clk_mhz or p["CLK_MHZ"],
            "sources": [str(s) for s in sources], "include_dir": ",".join([str(gen["include_dir"]),
                                       *(str(Path(i).resolve()) for i in include_dirs)]),
            "xo": str(build / f"{name}.xo"), "xclbin": str(build / f"{name}.xclbin")}
    if study_params:
        prep["study_params"] = dict(study_params)
    if study_units:
        prep["study_units"] = {k: dict(v) for k, v in study_units.items()}
    if unit_params:
        prep["unit_params"] = {k: dict(v) for k, v in unit_params.items()}
    from agentsparse.harness.operator.fpga.build import provenance

    prep.update(provenance(prep, study_units))
    (build / "build.json").write_text(json.dumps(prep, indent=1))
    return prep


def include_roots(prep: dict[str, Any]) -> list[Path]:
    """The kernel's include directories in search order: the build's (generated headers
    first), then the vendored cells' (``lib.VENDOR_INCLUDE_DIRS``), always, so every
    harness kernel (memory-path, stream, operator) gets them whatever its prepare step
    passed, and a unit that includes ``axi/typedef.svh`` without instantiating a vendored
    cell finds it too (only the headers the sources include are packaged)."""
    roots = [Path(d).resolve() for d in prep["include_dir"].split(",") if d]
    for d in lib.VENDOR_INCLUDE_DIRS:
        if Path(d).resolve() not in roots:
            roots.append(Path(d).resolve())
    return roots


def _includes(path: Path) -> list[str]:
    return _INCLUDE.findall(_COMMENT.sub(" ", path.read_text(errors="replace")))


def stage_ip(prep: dict[str, Any], work_dir: str | Path) -> dict[str, Any]:
    """Lay the kernel's files out as the packaged IP will hold them, under
    ``work_dir/ip``: every source flat in ``src/`` (in compile order) and every header the
    sources include, directly or through another header, in ``include/`` at the path the
    ``include names (``include/op_params.svh``, ``include/common_cells/assertions.svh``).
    An include is looked up in the include roots in order (:func:`include_roots`), then
    in the including file's own directory.

    Vivado's synthesis of a packaged core searches the directory of every include file
    of its file group and ignores the include roots the packager records (warning
    IP_Flow 19-4656 says so; tried: a core whose only top-level header was moved one
    level down failed exactly like the first link). ``include "common_cells/x.svh"``
    therefore resolves only while some header sits directly in ``include/``; every
    harness kernel has one (the generated ``mp_params.svh``), and a layout without one
    is refused here. Refused too: two sources of one name (one directory holds them) and
    a bare ``include "x.svh"`` two staged headers could answer (which one Vivado takes
    is not defined).

    Writes ``sources.txt`` and ``headers.txt`` (staged paths) beside ``ip/``; returns the
    layout, with includes no file answers under ``unresolved`` (the elaboration check
    decides whether they matter: ``uvm_macros.svh`` in ``assertions.svh`` sits under
    ```ifdef UVM``)."""
    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    ip = work / "ip"
    src_dir, inc_dir = ip / "src", ip / "include"
    sources = list(dict.fromkeys(Path(s).resolve() for s in prep["sources"]))
    by_name: dict[str, Path] = {}
    for src in sources:
        if src.name in by_name:
            raise ValueError(f"two sources named {src.name}: {by_name[src.name]} and {src} "
                             "(the packaged IP holds its sources in one directory)")
        by_name[src.name] = src
    roots = include_roots(prep)
    headers: dict[str, Path] = {}  # path below include/ -> origin
    unresolved: list[str] = []
    bare: set[str] = set()
    todo, done = list(sources), set()
    while todo:
        f = todo.pop(0)
        if f in done:
            continue
        done.add(f)
        for inc in _includes(f):
            if "/" not in inc:
                bare.add(inc)
            if inc in headers:
                continue
            hit = next((r / inc for r in roots if (r / inc).is_file()), None)
            if hit is None and (f.parent / inc).is_file():
                hit = f.parent / inc
            if hit is None:
                unresolved.append(f"{f.name}: {inc}")
                continue
            headers[inc] = hit.resolve()
            todo.append(hit.resolve())
    basenames: dict[str, list[str]] = {}
    for rel in headers:
        basenames.setdefault(Path(rel).name, []).append(rel)
    clash = sorted(n for n in bare if len(basenames.get(n, [])) > 1)
    if clash:
        raise ValueError(f"`include of {clash} is ambiguous in the packaged IP: "
                         + "; ".join(f"{n} at {basenames[n]}" for n in clash))
    if any("/" in rel for rel in headers) and not any("/" not in rel for rel in headers):
        raise ValueError("the sources include only headers in subdirectories "
                         f"({sorted(headers)}): Vivado's synthesis of the packaged core "
                         "searches only the directories that hold an include file, so "
                         "include/ itself would not be searched")
    src_dir.mkdir(parents=True)
    inc_dir.mkdir()
    staged_src = []
    for src in sources:
        shutil.copy2(src, src_dir / src.name)
        staged_src.append(src_dir / src.name)
    staged_hdr = []
    for rel, origin in headers.items():
        dst = inc_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dst)
        staged_hdr.append(dst)
    (work / "sources.txt").write_text("".join(f"{p}\n" for p in staged_src))
    (work / "headers.txt").write_text("".join(f"{p}\n" for p in staged_hdr))
    return {"ip_dir": str(ip), "sources": [str(p) for p in staged_src],
            "headers": {rel: str(origin) for rel, origin in headers.items()},
            "unresolved": sorted(set(unresolved))}


def check_xo(xo: str | Path, name: str, sources: list[str],
             headers: list[str] = ()) -> list[str]:
    """Problems with a packaged .xo: missing kernel descriptor, kernel, RTL source or
    header (``headers``: paths below the core's ``include/`` root)."""
    problems = []
    with zipfile.ZipFile(xo) as z:
        names = z.namelist()
        xmls = [n for n in names if n.endswith("kernel.xml")]
        if not xmls:
            problems.append("no kernel.xml in the .xo")
        elif f'name="{name}"' not in z.read(xmls[0]).decode():
            problems.append(f"kernel.xml does not describe {name}")
        for src in sources:
            if not any(n.endswith("/src/" + Path(src).name) for n in names):
                problems.append(f"RTL source {Path(src).name} missing from the .xo")
        for rel in headers:
            if not any(n.endswith("/include/" + rel) for n in names):
                problems.append(f"header include/{rel} missing from the .xo")
    return problems


def check_ip(xo: str | Path, name: str, work_dir: str | Path, *, part: str, vivado: str,
             timeout: int = 1800) -> dict[str, Any]:
    """Elaborate the packaged core from the .xo as the platform linker's out-of-context
    synthesis of it does (``check_kernel_ip.tcl``): a missing include, an undefined macro,
    a package compiled after its user or a missing module fails here, in about a minute,
    instead of 13 minutes into the link. The caller holds the vendor slot."""
    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    unz = work / "xo"
    with zipfile.ZipFile(xo) as z:
        z.extractall(unz)
    comps = sorted(unz.glob("ip_repo/*/component.xml"))
    if len(comps) != 1:
        return {"ok": False, "problems": [f"the .xo holds {len(comps)} packaged cores"]}
    started = time.monotonic()
    proc = launch.vivado(CHECK_TCL, [part, comps[0].parent,
                                     f"{IP_VENDOR}:{IP_LIBRARY}:{name}:1.0", work / "elab"],
                         log=work / "check_kernel_ip.log", exe=vivado, cwd=work,
                         timeout=timeout)
    text = proc.output or proc.why()
    verdict = [ln for ln in text.splitlines() if ln.startswith("check_kernel_ip:")]
    errors = sorted(set(re.findall(r"^ERROR: .*$", text, re.M)))
    out = {"ok": proc.returncode == 0 and bool(verdict) and "PASS" in verdict[-1],
           "duration_s": round(time.monotonic() - started, 1),
           "log": str(work / "check_kernel_ip.log")}
    if not out["ok"]:
        out["problems"] = (verdict[-1:] or ["check_kernel_ip: no verdict"]) + errors[:20]
    return out


def package_xo(prep: dict[str, Any], timeout: int = 1800, *,
               masters: tuple[str, ...] = ("m_axi_gmem",),
               description: str = "memory-path harness kernel",
               check: bool = True) -> dict[str, Any]:
    """Stage 1: the IP is staged (:func:`stage_ip`), Vivado packages it, the .xo is
    checked for every file and (``check``, the default) elaborated as the link will
    synthesise it (:func:`check_ip`). ``masters``: the kernel's AXI4 master interfaces
    (each gets its clock association); the operator kernel packages through here with
    its three (``package_kernel.tcl``, one script)."""
    tools = vendor_paths()
    if not tools["vivado"] or not tools["part"]:
        return {"ok": None, "skipped": "Vivado or the site part is not configured"}
    build = Path(prep["build_dir"])
    work = build / "kernel_pkg"
    try:
        staged = stage_ip(prep, work)
    except ValueError as exc:
        return {"ok": False, "problems": [str(exc)], "xo": prep["xo"]}
    tclargs = [tools["part"], prep["xo"], work, prep["name"], build / "kernel.xml",
               ",".join(masters), description]
    with vendor_slot("vivado"):  # host-wide limit on concurrent vendor jobs
        started = time.monotonic()
        proc = launch.vivado(PACKAGE_TCL, tclargs, log=build / "package_kernel.log",
                             exe=tools["vivado"], cwd=build, timeout=timeout)
        out: dict[str, Any] = {"ok": proc.returncode == 0 and Path(prep["xo"]).exists(),
                               "duration_s": round(time.monotonic() - started, 1),
                               "xo": prep["xo"], "headers": sorted(staged["headers"])}
        if staged["unresolved"]:
            out["unresolved_includes"] = staged["unresolved"]
        if out["ok"]:
            problems = check_xo(prep["xo"], prep["name"], prep["sources"],
                                sorted(staged["headers"]))
            out["ok"] = not problems
            out["problems"] = problems
        if out["ok"] and check:
            out["check"] = check_ip(prep["xo"], prep["name"], build / "kernel_check",
                                    part=tools["part"], vivado=tools["vivado"],
                                    timeout=timeout)
            out["ok"] = out["check"]["ok"]
            out["problems"] = out["check"].get("problems", [])
    if not out["ok"] and "check" not in out:
        out["log_tail"] = "\n".join((proc.output or proc.why()).splitlines()[-40:])
    return out


def link_script(prep: dict[str, Any], tools: dict[str, Any]) -> str:
    from agentsparse.hwtools import linkkeep

    b = shlex.quote(prep["build_dir"])
    return f"""#!/usr/bin/env bash
# Generated by agentsparse.harness.memory_path.fpga.build: v++ link of {prep['name']}.
# The settings script is sourced before set -u on purpose (it reads unset variables).
source {shlex.quote(tools['vitis_settings'])}
set -euo pipefail
cd {b}
date -Is > link_started.txt
rm -f link_exit.txt
set +e
v++ --link --target hw --platform {shlex.quote(tools['platform'])} \\
    --kernel_frequency {prep['clk_mhz']} --config link.cfg --save-temps \\
    --temp_dir _x --log_dir link_logs --report_dir reports \\
    -o {shlex.quote(prep['xclbin'])} {shlex.quote(prep['xo'])} > link.log 2>&1
rc=$?
set -e
# the bitstream's digest beside build.json (harness.cli.not_this_build): written whole or
# not at all, and never a reason to fail a link that succeeded
if [ $rc -eq 0 ] && [ -f {shlex.quote(prep['xclbin'])} ]; then
    {{ sha256sum {shlex.quote(prep['xclbin'])} > xclbin.sha256.tmp \
        && mv -f xclbin.sha256.tmp xclbin.sha256; }} \
        || {{ rm -f xclbin.sha256.tmp; echo "xclbin.sha256 not written" >&2; }}
fi
{linkkeep.link_script_lines(prep["build_dir"])}date -Is > link_finished.txt
echo $rc > link_exit.txt
"""


def start_link(prep: dict[str, Any], detach: bool = True) -> dict[str, Any]:
    """Stage 2: the v++ link, detached by default (``setsid``: it outlives the caller)."""
    tools = vendor_paths()
    missing = [k for k in ("vitis_settings", "platform") if not tools.get(k)]
    if missing:
        return {"ok": None, "skipped": f"site does not resolve {missing}"}
    if not Path(prep["xo"]).exists():
        return {"ok": False, "error": f"no .xo at {prep['xo']}: run package_xo first"}
    build = Path(prep["build_dir"])
    script = build / "link.sh"
    script.write_text(link_script(prep, tools))
    script.chmod(0o755)
    if detach:
        # The detached link inherits the slot's fd, so the host-wide vendor slot stays
        # held until the link exits (or crashes), long after this process returned: the
        # slot the caller holds (asp deploy build, from packaging on), else a new one; its
        # holder line names the link's pid
        slot = handoff("v++ link", kind="link")
        pid = None
        try:
            pid = launch.detach("v++", script, cwd=build, pass_fds=tuple(slot.fds))
        finally:
            slot.detach(pid)
        if pid is None:
            return {"ok": False, "error": f"the link script {script} could not be started"}
        (build / "link_pid.txt").write_text(str(pid))
        return {"ok": True, "detached": True, "pid": pid, "log": str(build / "link.log")}
    with vendor_slot("v++ link", kind="link"):
        rc = launch.program(script, cwd=build, timeout=launch.LONG_TIMEOUT_S).returncode
    return {"ok": rc == 0, **status(build)}


def _achieved_mhz(xclbin: Path) -> float | None:
    """The kernel clock the bitstream actually carries (the link scales it down when timing
    fails): the ``.xclbin.info`` v++ writes beside it, else ``xclbinutil --info``."""
    from agentsparse.hwtools.vivado import kernel_clock, parse_xclbin_clocks

    info = xclbin.with_name(xclbin.name + ".info")
    text = info.read_text(errors="replace") if info.is_file() else ""
    if not text:
        tool = tool_path("xclbinutil")
        if not tool and tool_path("xbutil"):  # XRT ships it next to xbutil
            cand = Path(tool_path("xbutil")).parent / "xclbinutil"
            tool = str(cand) if cand.exists() else None
        if not tool:
            return None
        text = launch.tool("xclbinutil", ["--info", "--input", str(xclbin)], exe=tool,
                           timeout=300).stdout
    kc = kernel_clock([c for c in parse_xclbin_clocks(text) if c["achieved_mhz"] is not None])
    if kc:
        return kc["achieved_mhz"]
    m = re.search(r"DATA_CLK.*?Frequency:\s+(\d+)\s*MHz", text, re.S)
    return float(m.group(1)) if m else None


def _requested_mhz(build: Path, prep: dict[str, Any]) -> float | None:
    """The kernel clock the link was asked for: ``--kernel_frequency`` of the link script,
    else the build's ``CLK_MHZ``."""
    script = build / "link.sh"
    if script.is_file():
        m = re.search(r"--kernel_frequency[ =](\d+(?:\.\d+)?)", script.read_text())
        if m:
            return float(m.group(1))
    v = (prep.get("params") or {}).get("CLK_MHZ")
    return float(v) if v else None


def _clock_statement(requested: float | None, achieved: float | None,
                     wns: float | None) -> str:
    """One sentence on the clock the bitstream runs at."""
    if achieved is None:
        return "achieved kernel clock unknown (no .xclbin.info and no xclbinutil)"
    a = f"{achieved:g} MHz"
    if requested is None:
        return f"kernel clock {a} (achieved)"
    if achieved < requested:
        return (f"kernel clock {a} achieved of {requested:g} MHz requested: v++ scaled it "
                f"down because routed timing failed (WNS {wns} ns at {requested:g} MHz); "
                f"cycle counts convert to time at {a}")
    return f"kernel clock {a} achieved as requested"


def status(build_dir: str | Path) -> dict[str, Any]:
    """State of a build: ``packaged``, ``linking``, ``done`` or ``failed``, with the routed
    WNS and the achieved kernel clock once linked."""
    build = Path(build_dir)
    prep = json.loads((build / "build.json").read_text()) if (build / "build.json").exists() \
        else {}
    xclbin = Path(prep.get("xclbin", build / "missing.xclbin"))
    out: dict[str, Any] = {"build_dir": str(build), "xclbin": str(xclbin)}
    exit_file = build / "link_exit.txt"
    if exit_file.exists():
        rc = int(exit_file.read_text().strip() or 1)
        out["state"] = "done" if rc == 0 and xclbin.exists() else "failed"
        out["link_exit"] = rc
    elif (build / "link_started.txt").exists():
        out["state"] = "linking"
        out["started"] = (build / "link_started.txt").read_text().strip()
    else:
        out["state"] = "packaged" if Path(prep.get("xo", "")).exists() else "prepared"
    rpts = sorted(build.glob("reports/**/*timing_summary_routed.rpt")) \
        + sorted(build.glob("_x/**/*timing_summary_routed.rpt"))
    if rpts:
        out["timing"] = parse_timing_summary(rpts[0].read_text(errors="replace"))
        out["timing_report"] = str(rpts[0])
    if out.get("state") == "done":
        out["achieved_mhz"] = _achieved_mhz(xclbin)
        out["requested_mhz"] = _requested_mhz(build, prep)
        out["clock"] = _clock_statement(out["requested_mhz"], out["achieved_mhz"],
                                        (out.get("timing") or {}).get("wns_ns"))
        for name in ("link_started.txt", "link_finished.txt"):
            if (build / name).exists():
                out[name[:-4]] = (build / name).read_text().strip()
    if out.get("state") == "failed" and (build / "link.log").exists():
        out["log_tail"] = "\n".join((build / "link.log").read_text(errors="replace")
                                    .splitlines()[-30:])
    return out
