"""Run one cocotb testbench on Verilator from any Python environment.

The caller's interpreter does not need cocotb: the run is ``make`` on a Makefile written
into the build directory, with the site's ``path_prepend`` (the simulation env's ``bin``)
ahead of ``PATH``, so cocotb-config, Verilator and the simulation Python all come from the
site configuration. The verdict is read from ``results.xml``, never from the exit code
alone (cocotb's make can exit 0 with failing tests).

Pitfall encoded here: cocotb's ``sim_build`` is not rebuilt when only a parameter or an
included header changes. The compiled model therefore lives in a directory named after a
hash of the sources' contents, the include directories' headers, the parameters and the
defines, so a changed configuration always compiles afresh and points can run in parallel.

Like the flow's runner, every run starts from a seeded random state (registers, memories
and ``'x`` assignments; :mod:`agentsparse.hwtools.sim_init`): the seed is ``ASP_SEED``
from ``env`` or the caller's environment (default 1) and is returned as ``sim_seed`` and
``note``; the compile flags are part of the build directory's hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch, sim_init
from agentsparse.hwtools.sim import parse_results_xml, provenance
from agentsparse.hwtools.site import subprocess_env, tool_path

LOG_TAIL_LINES = 60
PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # the directory holding agentsparse/


def available() -> tuple[bool, str]:
    """Whether a cocotb + Verilator run is possible on this host, and why not."""
    for tool in ("verilator", "cocotb-config", "make"):
        if not tool_path(tool):
            return False, f"{tool} not found (site config or PATH)"
    return True, ""


def _digest(
    sources: Sequence[Path],
    include_dirs: Sequence[Path],
    parameters: Mapping[str, Any],
    defines: Mapping[str, Any],
    top: str,
) -> str:
    h = hashlib.sha1()
    h.update(top.encode())
    for src in sources:
        h.update(str(src).encode())
        h.update(Path(src).read_bytes())
    for inc in include_dirs:
        for hdr in sorted(Path(inc).glob("*.svh")) + sorted(Path(inc).glob("*.vh")):
            h.update(hdr.name.encode())
            h.update(hdr.read_bytes())
    h.update(json.dumps(dict(parameters), sort_keys=True).encode())
    h.update(json.dumps(dict(defines), sort_keys=True).encode())
    return h.hexdigest()[:12]


def run(
    *,
    top: str,
    sources: Sequence[str | Path],
    test_module: str,
    test_dir: str | Path,
    build_dir: str | Path,
    include_dirs: Sequence[str | Path] = (),
    parameters: Mapping[str, Any] | None = None,
    defines: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    timeout: int = 1800,
    waves: bool = False,
    properties: bool = True,
) -> dict[str, Any]:
    """Compile ``sources`` with ``top`` as the toplevel and run ``test_module`` (a cocotb
    module in ``test_dir``). Returns the verdict dict of
    :func:`agentsparse.hwtools.sim.parse_results_xml` plus ``duration_s``, ``build_dir``,
    ``tools`` and, on failure, ``log_tail``. With ``properties`` (the default) the
    property files of the library modules among ``sources`` (``harness/lib/fv``) are
    compiled in as live assertions. ``{"ok": None, "skipped": why}`` when the
    simulator is absent."""
    ok, why = available()
    if not ok:
        return {"ok": None, "skipped": why}
    from agentsparse.harness import lib

    # the library sources the design uses and does not list (a vendored cell and the
    # packages it imports, first), as every other flow reads it (lib.with_library)
    srcs = [Path(s).resolve() for s in lib.with_library(sources)]
    if properties:  # library property files as live assertions (verify/prove.py)
        from agentsparse.verify import prove

        srcs += [p.resolve() for p in prove.sim_sources(srcs) if p.resolve() not in srcs]
    from agentsparse.results import pkgsrc  # records name the package files a run used

    pkgsrc.use(srcs)
    # Vendored cells bring their include directories and their Verilator waiver file
    # (warnings inside vendored files only; agentsparse.harness.lib.verilator_config).
    incs = [Path(i).resolve() for i in [*include_dirs, *lib.include_dirs(srcs)]]
    vlt = lib.verilator_config(srcs)
    parameters = dict(parameters or {})
    defines = dict(defines or {})
    build_dir = Path(build_dir).resolve()
    run_env = subprocess_env()
    run_env.update(env or {})
    init = sim_init.initial_state(run_env)
    key = _digest([*vlt, *srcs], incs, parameters,
                  {**defines, "__x_init": init["compile_args"]}, top)
    sim_build = build_dir / f"sim_build_{top}_{key}"
    sim_build.mkdir(parents=True, exist_ok=True)
    results = build_dir / f"results_{test_module}_{key}.xml"
    if results.exists():
        results.unlink()

    extra = ["-Wall", "--assert"]  # warnings are fatal: hardware-style rule S11
    extra += [str(v) for v in vlt]
    extra += init["compile_args"]
    extra += [f"+incdir+{i}" for i in incs]
    # Shell-quoted: the Makefile hands EXTRA_ARGS to a shell, and a sized literal
    # (-GINIT=16'h0321) carries a quote.
    extra += [shlex.quote(f"-G{k}={v}") for k, v in parameters.items()]
    extra += [f"+define+{k}={v}" for k, v in defines.items()]
    if waves:
        extra += ["--trace-fst", "--trace-structs"]
    makefile = sim_build / "Makefile"
    makefile.write_text(
        "SIM ?= verilator\n"
        "TOPLEVEL_LANG = verilog\n"
        f"VERILOG_SOURCES = {' '.join(str(s) for s in srcs)}\n"
        f"COCOTB_TOPLEVEL = {top}\n"
        f"COCOTB_TEST_MODULES = {test_module}\n"
        f"SIM_BUILD = {sim_build}\n"
        f"COCOTB_RESULTS_FILE = {results}\n"
        f"EXTRA_ARGS += {' '.join(extra)}\n"
        f"COCOTB_PLUSARGS += {' '.join(init['plusargs'])}\n"
        "include $(shell cocotb-config --makefiles)/Makefile.sim\n"
    )
    paths = [str(Path(test_dir).resolve()), str(PACKAGE_ROOT)]
    if run_env.get("PYTHONPATH"):
        paths.append(run_env["PYTHONPATH"])
    run_env["PYTHONPATH"] = os.pathsep.join(paths)
    if waves:
        run_env["WAVES"] = "1"
    run_env["ASP_SOURCES"] = " ".join(str(s) for s in srcs)  # monitor.module_ports reads it
    started = time.monotonic()
    # the whole process group (make, Vtop) is killed at the limit and on any
    # interruption, never only make (hwtools.launch, hwtools.proc)
    proc = launch.make(["-s", "-f", str(makefile)], cwd=sim_build, timeout=timeout,
                       env=run_env)
    if proc.timed_out:
        return {"ok": False, "error": f"simulation timed out after {timeout}s",
                "build_dir": str(sim_build)}
    if not proc.ran:
        return {"ok": False, "error": proc.why(), "build_dir": str(sim_build)}
    duration = round(time.monotonic() - started, 2)
    log = proc.stdout + proc.stderr
    (sim_build / "run.log").write_text(log)
    tail = "\n".join(log.splitlines()[-LOG_TAIL_LINES:])
    if not results.exists():
        return {"ok": False, "error": "no results.xml produced (compile failure?)",
                "returncode": proc.returncode, "duration_s": duration,
                "build_dir": str(sim_build), "log_tail": tail}
    verdict = parse_results_xml(results)
    verdict.update({
        "ok": verdict["ok"] and proc.returncode == 0,
        "duration_s": duration,
        "build_dir": str(sim_build),
        "tools": provenance(),
        "sim_seed": init["seed"],
        "note": init["note"],
    })
    if not verdict["ok"]:
        verdict["log_tail"] = tail
    return verdict
