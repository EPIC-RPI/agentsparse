"""Per-instance cost of the stream kernel inside its routed bitstream (``asp deploy cost``
in a stream study). The memory-path cost step opens the routed checkpoint and writes the
kernel's hierarchical utilisation (``memory_path.fpga.cost.measure``, used as it is); this
reads one level deeper: for each slot ``u_unit<k>``, the stream unit (``u_unit``), the
feed (``u_feed``) and the unit-side counters (``u_wrap``).

Records (``cost``, tier ``fpga``): every stream unit but the pass-through as
``candidate`` and ``st_passthrough`` as their ``baseline`` (scope ``unit``), each slot's
overhead (feed + counters, variant ``slot``) and the memory-path wrapper with the status
split (the kernel minus its units, variant ``wrapper``) as ``baseline`` rows of their own
scope, so ``asp results vs-baseline --metric lut --tier fpga`` reads unit / pass-through.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.fpga.cost import (
    _clk_of,
    _metrics,
    columns_of,
    routed_checkpoint,
)
from agentsparse.hwtools.vivado import hier_table

BASELINE = "st_passthrough"
HERE = Path(__file__).parent
SLOT_TCL = HERE / "slot_util.tcl"
SLOT_REPORT = "slot_util_hier_routed.rpt"
PARTS = ("unit", "feed", "wrap")  # u_unit, u_feed, u_wrap inside each slot


def _rows(text: str) -> list[tuple[int, str, dict[str, float]]]:
    """(depth, instance, metrics) of every row of a hierarchical utilisation report
    (``hwtools.vivado.hier_table``), the ``(name)`` rows left out."""
    return [(depth, name, columns_of(cells)) for depth, name, _, cells in hier_table(text)
            if not name.startswith("(")]


def slot_costs(text: str, units: list[str]) -> dict[str, dict[str, Any]]:
    """``{stream unit: {"unit", "feed", "wrap", "slot"}}`` for every slot of the kernel."""
    rows = _rows(text)
    out: dict[str, dict[str, Any]] = {}
    for k, kunit in enumerate(units):
        if not kunit.startswith("st_slot_"):
            continue
        at = next((i for i, (_, n, _) in enumerate(rows) if n == f"u_unit{k}"), None)
        if at is None:
            raise ValueError(f"no instance u_unit{k} ({kunit}) in the utilisation hierarchy")
        depth = rows[at][0]
        parts = {"slot": _metrics(rows[at][2])}
        for d, name, vals in rows[at + 1:]:
            if d <= depth:
                break
            if d == depth + 1 and name in ("u_unit", "u_feed", "u_wrap"):
                parts[name[2:]] = _metrics(vals)
        missing = [p for p in PARTS if p not in parts]
        if missing:
            raise ValueError(f"u_unit{k} ({kunit}): no {missing} below it in the report; it "
                             f"is not deep enough (use {SLOT_REPORT}, slot_util.tcl)")
        out[kunit[len("st_slot_"):]] = parts
    return out


def slot_report(build_dir: str | Path, info: dict[str, Any], *, dcp: str | Path | None = None,
                rerun: bool = False, timeout: int = 7200) -> dict[str, Any]:
    """The deep slot report of a linked stream kernel (``cost/slot_util_hier_routed.rpt``):
    opens the routed checkpoint (about 10 minutes, one vendor-job slot) unless the report
    is already there."""
    import time

    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path
    from agentsparse.hwtools.slots import vendor_slot

    out = Path(build_dir) / "cost"
    report = out / SLOT_REPORT
    if report.is_file() and not rerun:
        return {"ok": True, "report": str(report), "reused": True}
    vivado = tool_path("vivado")
    if not vivado:
        return {"ok": None, "skipped": "vivado not found"}
    ckpt = Path(dcp) if dcp else routed_checkpoint(build_dir)
    if ckpt is None or not ckpt.is_file():
        return {"ok": False, "error": f"no routed checkpoint under {build_dir}/_x"}
    out.mkdir(parents=True, exist_ok=True)
    from agentsparse.flow.fit import checkpoint_mem_gb

    # a routed link checkpoint: the memory its size needs (as asp fit link), not impl's 16 GB
    with vendor_slot("vivado", kind="impl", mem_gb=checkpoint_mem_gb(ckpt)):
        started = time.monotonic()
        proc = launch.vivado(SLOT_TCL, [str(ckpt), str(out), f"{info['name']}_1"],
                             log=out / "slot_util.log", exe=vivado, cwd=out, timeout=timeout)
    ok = proc.returncode == 0 and report.is_file()
    res = {"ok": ok, "report": str(report), "duration_s": round(time.monotonic() - started, 1)}
    if not ok:
        res["log_tail"] = "\n".join((proc.output or proc.why()).splitlines()[-30:])
    return res


def table(costs: dict[str, Any], slots: dict[str, dict[str, Any]]) -> str:
    rows = ["instance                    lut     lut_mem  ff      bram   uram  dsp"]

    def row(name: str, m: dict[str, Any]) -> str:
        return (f"{name:<27} {m['lut']:<7} {m['lut_as_memory']:<8} {m['ff']:<7} "
                f"{m['bram_tiles']:<6} {m['uram']:<5} {m['dsp']}")

    for unit, parts in slots.items():
        for part in ("unit", "feed", "wrap", "slot"):
            if part in parts:
                rows.append(row(f"{unit}.{part}", parts[part]))
    for name in costs["units"]:
        if not name.startswith("st_slot_"):
            rows.append(row(name, costs["units"][name]))
    rows += [row("wrapper", costs["wrapper"]), row("kernel", costs["kernel"])]
    return "\n".join(rows)


def record(study_dir: str | Path, info: dict[str, Any], costs: dict[str, Any],
           slots: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    from agentsparse import results

    from ..records import HARNESS

    st, mp = info["stream_params"], info["params"]
    clk = _clk_of(info)
    base: dict[str, Any] = {"IN_W": st["IN_W"], "OUT_W": st["OUT_W"], "BEAT_W": mp["BEAT_W"],
                            "kernel": info["name"]}
    if clk is not None:
        base["clk_mhz"] = clk
    xclbin = Path(info.get("xclbin", "")).name
    tools = {"vivado": "routed checkpoint, report_utilization", "bitstream": xclbin}
    arts = [costs["report"]]
    where = f"inside the routed kernel {info['name']} ({xclbin}; units {info['units']})"
    out = []
    cands = [u for u in slots if u != BASELINE]
    for unit in cands:
        out.append(results.record(
            study_dir, link="cost", tier="fpga", role="candidate", unit=unit,
            params={**base, "scope": "unit"}, metrics=slots[unit]["unit"], tools=tools,
            harness=HARNESS, artifacts=arts, note=f"stream unit instance {where}"))
    if BASELINE in slots:
        out.append(results.record(
            study_dir, link="cost", tier="fpga", role="baseline", unit=BASELINE,
            params={**base, "scope": "unit"}, metrics=slots[BASELINE]["unit"], tools=tools,
            harness=HARNESS, artifacts=arts, note=f"pass-through instance {where}; "
            f"stands for {cands}"))
    for unit, parts in slots.items():
        over = {k: parts["slot"][k] - parts.get("unit", {}).get(k, 0) for k in parts["slot"]}
        out.append(results.record(
            study_dir, link="cost", tier="fpga", role="baseline", variant="slot", unit=unit,
            params={**base, "scope": "slot"}, metrics=over, tools=tools, harness=HARNESS,
            artifacts=arts, note=f"slot of {unit} minus the unit (st_mp_feed + st_wrap) "
            f"{where}"))
    wrapper = dict(costs["wrapper"])
    out.append(results.record(
        study_dir, link="cost", tier="fpga", role="baseline", variant="wrapper",
        unit=info["name"], params={**base, "scope": "wrapper"}, metrics=wrapper, tools=tools,
        harness=HARNESS, artifacts=arts, note=f"memory-path wrapper and the status split "
        f"(kernel minus its units) {where}; kernel total {costs['kernel']['lut']} LUT / "
        f"{costs['kernel']['ff']} FF, worst kernel path slack "
        f"{costs['kernel'].get('wns_ns')} ns"))
    for rec in out:
        results.append(study_dir, rec)
    return out
