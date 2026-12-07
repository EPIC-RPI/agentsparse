"""Run calls through the operator kernel against the calibrated memory model (tier
``sim_rtl``), from any Python environment.

    from agentsparse.harness.operator.sim.run import simulate
    out = simulate(units=["op_passthrough", "op_dense_small"],
                   mem=[(0x1000_0000, stream_bytes), (0x4000_0000, weight_bytes)],
                   calls=[{"regs": csr.call_registers(...), "out_base": ..., "out_bytes": ...}])

Every call runs through the generated kernel top (the same RTL as the card) with the
protocol monitors attached on the three AXI ports, the AXI-Lite port, the unit's streams
and its request/response port. Returns ``{"ok", "results": [...]}`` with each call's
counters, result word, checksum, status, the output region (``written``, bytes) and the
resident read requests the memory saw (``ar_res``); judging is the caller's
(``model/shell.py::judge``). ``{"ok": None, "skipped": why}`` without a simulator.

The compiled model is cached by content (``lib/cocotb_run.py``), so the first call of a
kernel compiles (about a minute) and later runs only simulate. The memory model runs
about 20 k cycles per second: a call of a few thousand beats takes seconds.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness.lib import cocotb_run

from .. import kernel

SIM_DIR = Path(__file__).parent


def simulate(*, units: list[str], mem: list[tuple[int, bytes]], calls: list[dict[str, Any]],
             overrides: dict[str, Any] | None = None, extra_sources: list[str | Path] = (),
             include_dirs: list[str | Path] = (), build_dir: str | Path | None = None,
             monitor: bool = True, timeout: int = 3600, soft_reset: bool = False,
             engines: dict[str, Any] | None = None,
             memory: dict[str, str] | None = None,
             write: dict[str, Any] | None = None) -> dict[str, Any]:
    """``soft_reset``: the kernel with ``op_soft_reset``; a call may then carry
    ``"abort_after": N`` (cycles after its START: the host writes SOFT_RESET and waits for
    the call to end), and its result says ``"aborted": true``. ``engines``: the kernel
    with that engine array (``engines.py``): one memory model per engine master, the
    monitors on every master and every engine's ports, the engine counters read after
    ACTIVE. ``memory``: shell masters bound to other memory (``memory_plan.py``); a
    DDR-bound master, an engine's too, gets the DDR read model. ``write``: the write
    side's timing (``memory_path/sim/env.py::AxiMemory``; as fastsim's, same cycles)."""
    build = Path(build_dir or tempfile.mkdtemp(prefix="asp_op_sim_"))
    build.mkdir(parents=True, exist_ok=True)
    gen = kernel.write_build(build, units, overrides, extra_sources=extra_sources,
                             soft_reset=soft_reset, engines=engines)
    spec = gen.get("engines")
    eng: dict[str, Any] = {}
    if spec is not None:
        from .. import engines as eng_mod

        eng = {"ports": [*kernel.PORTS, *spec.masters], "engine_slot": spec.slot,
               "engines": spec.n,
               "extra_counters": [list(x) for x in eng_mod.counter_reads(spec.n)]}
    from ..fastsim import check_write as fastsim_write
    from ..fastsim import ddr_port_indices, ddr_share_banks, reach_ranges

    ddr_ports = ddr_port_indices(spec, memory, gen["params"])
    reach = reach_ranges(spec, memory, gen["params"])
    share = ddr_share_banks(spec, memory, gen["params"])
    if share:  # masters bound to one DDR bank share it (memory_plan.share_model)
        from .. import memory_plan

        eng["ddr_share"] = [ports for _, ports in share]
        eng["ddr_share_model"] = [list(memory_plan.share_model(ch)) for ch, _ in share]
    if ddr_ports or reach:
        eng["ddr_ports"] = ddr_ports
        eng["reach"] = [list(r) for r in reach]  # a read outside fails the call
        eng.setdefault("ports", [*kernel.PORTS, *(spec.masters if spec is not None else ())])
    images = build / "images"
    images.mkdir(exist_ok=True)
    mem_files = []
    for k, (addr, blob) in enumerate(mem):
        path = images / f"region{k}.bin"
        path.write_bytes(blob)
        mem_files.append([addr, str(path)])
    out = build / "results.json"
    if out.exists():
        out.unlink()
    spec = build / "spec.json"
    spec.write_text(json.dumps({
        "params": overrides or {}, "units": units, "mem": mem_files, "out": str(out),
        "monitor": monitor, **eng, **({"write": fastsim_write(write)} if write else {}),
        "calls": [{**c, "regs": {str(k): v for k, v in c["regs"].items()}} for c in calls],
    }, indent=1))
    verdict = cocotb_run.run(
        top=gen["name"], sources=gen["sources"], test_module="test_op_krnl",
        test_dir=SIM_DIR, build_dir=build, include_dirs=[gen["include_dir"], *include_dirs],
        env={"ASP_OP_SPEC": str(spec)}, timeout=timeout)
    if verdict.get("ok") is None:
        return verdict
    result: dict[str, Any] = {"ok": bool(verdict.get("ok")), "build_dir": str(build),
                              "verdict": verdict, "params": gen["params"], "units": units}
    if out.exists():
        data = json.loads(out.read_text())
        for r in data["results"]:
            r["written"] = bytes.fromhex(r["written"])
            r["readback"] = [bytes.fromhex(x) for x in r.get("readback", [])]
            r["ar_res"] = [tuple(x) for x in r["ar_res"]]
            r["ar_ports"] = [[tuple(x) for x in port] for port in r.get("ar_ports", [])]
        result["results"] = data["results"]
        result["geometry"] = data["geometry"]
    else:
        result["ok"] = False
        result["results"] = []
    return result
