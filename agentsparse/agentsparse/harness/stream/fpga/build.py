"""The stream kernel on the FPGA flow: the memory-path kernel with stream units in its
slots (``kernel.write_kernel``), synthesized out of context by Vivado at the kernel clock
(``ap_clk``), recorded as ``cost`` at tier ``synth_fpga``.

    prep = prepare(build_dir, units=["st_passthrough", "st_rle"])
    res = synth(prep)                        # Vivado OOC synthesis, one vendor-job slot
    record(study_dir, prep, res)             # one cost record (the whole kernel)

**The card:** :func:`card_prepare` writes the memory-path card build's files for the
stream kernel (``memory_path.fpga.build.prepare`` with the slots as units, the stream
sources and header as extra sources and include directory, and the stream top in place of
the plain one); ``asp deploy build|status|run|cost`` in a study with ``[harness] name =
"stream"`` package, link, run (``host/run_point.py``) and cost it.

    python -m agentsparse.harness.stream.fpga.build --units st_passthrough st_rle \\
        --set IN_W=32 --set OUT_W=64 --build-dir build/st_synth [--record STUDY]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .. import kernel

CLK_PORT = "ap_clk"


def prepare(build_dir: str | Path, *, units: list[str],
            overrides: dict[str, Any] | None = None,
            mp_overrides: dict[str, Any] | None = None,
            extra_sources: list[str | Path] = ()) -> dict[str, Any]:
    """Generate the kernel and write ``build.json`` (units, parameters, sources)."""
    build = Path(build_dir).resolve()
    gen = kernel.write_kernel(build, units, overrides, mp_overrides, extra_sources)
    prep = {"build_dir": str(build), "name": gen["name"], "stream_units": list(units),
            "units": gen["units"], "params": gen["params"], "mp_params": gen["mp_params"],
            "overrides": dict(overrides or {}), "mp_overrides": dict(mp_overrides or {}),
            "sources": [str(s) for s in gen["sources"]],
            "slot_sources": [str(s) for s in gen["slot_sources"]],
            "include_dirs": [str(d) for d in gen["include_dirs"]]}
    (build / "build.json").write_text(json.dumps(prep, indent=1))
    return prep


def synth(prep: dict[str, Any], clk_mhz: float | None = None, *, impl: bool = False
          ) -> dict[str, Any]:
    """Vivado out-of-context synthesis (``impl``: and place and route) of the kernel."""
    from agentsparse.hwtools import vivado
    from agentsparse.hwtools.site import tool_path

    if tool_path("vivado") is None:
        return {"ok": None, "skipped": "vivado not found"}
    clk = clk_mhz or prep["mp_params"]["CLK_MHZ"]
    return vivado.ooc(prep["sources"], prep["name"], CLK_PORT, clk, impl=impl,
                      include_dirs=prep["include_dirs"],
                      workdir=Path(prep["build_dir"]) / "vivado")


def record(study_dir: str | Path, prep: dict[str, Any], res: dict[str, Any]
           ) -> dict[str, Any]:
    """The ``cost`` record of the whole kernel at ``synth_fpga`` (wrapper, slots, units),
    and, when Vivado reported power, a companion record with ``power_dyn_w`` at the same
    point naming its activity source (``default-activity``: results.md records power
    apart from area and timing). Returns the area and timing record."""
    from agentsparse.flow.rtl import POWER_WORKLOAD, cost_metrics, power_metrics
    from agentsparse.hwtools import vivado

    from ..records import record_cost

    stage = res["synth"]
    params = {**prep["overrides"], **prep["mp_overrides"], "IN_W": prep["params"]["IN_W"],
              "OUT_W": prep["params"]["OUT_W"], "BEAT_W": prep["mp_params"]["BEAT_W"],
              "scope": "kernel", "units": "+".join(prep["stream_units"])}
    tools = {"vivado": str(res.get("vivado_version") or "unknown"), "part": res["part"],
             "clk_mhz": str(res["clk_mhz"])}
    artifacts = [str(Path(res["workdir"]) / "vivado.log")]
    rec = record_cost(
        study_dir, metrics=cost_metrics(stage), unit=prep["name"], params=params,
        tools=tools, artifacts=artifacts,
        note=f"out-of-context synthesis of the stream kernel ({', '.join(prep['units'])}); "
             f"timing {vivado.timing_verdict(stage)} at {res['clk_mhz']} MHz; the card's "
             "link adds the platform shell, not counted here")
    power = power_metrics(stage)
    if power:
        record_cost(study_dir, metrics=power, unit=prep["name"], params=params, tools=tools,
                    artifacts=artifacts, workload=POWER_WORKLOAD,
                    note=f"out-of-context synthesis power of the stream kernel at "
                         f"{res['clk_mhz']} MHz, Vivado vectorless default activity")
    return rec


def card_prepare(build_dir: str | Path, *, units: list[str],
                 overrides: dict[str, Any] | None = None,
                 mp_overrides: dict[str, Any] | None = None,
                 extra_sources: list[str | Path] = (), bank: int = 0,
                 study_units: dict[str, Any] | None = None,
                 unit_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The card build's files for the stream kernel, through the memory-path build
    (``memory_path.fpga.build.prepare``: kernel descriptor, link configuration, sources,
    the build's identity and ``study_units`` / ``unit_params``) with the stream top
    (``kernel.generate_kernel_top``) in place of the plain memory-path one. Packaging and
    the link are the memory-path build's ``package_xo`` / ``start_link`` on the returned
    ``prep``."""
    from agentsparse.harness.memory_path.fpga import build as mp_build

    build = Path(build_dir).resolve()
    gen = kernel.write_kernel(build / "stream", units, overrides, mp_overrides, extra_sources)
    prep = mp_build.prepare(build, units=gen["units"], name=gen["name"],
                            extra_sources=gen["slot_sources"],
                            include_dirs=[gen["include_dirs"][1]], overrides=mp_overrides,
                            bank=bank, study_params={"stream_units": "+".join(units)},
                            study_units=study_units, unit_params=unit_params)
    top = build / "gen" / f"{gen['name']}.sv"
    top.write_text(kernel.generate_kernel_top(gen["name"], gen["units"], prep["params"],
                                              set(gen["rst_ni_units"])))
    prep.update(stream_units=list(units), stream_overrides=dict(overrides or {}),
                stream_params=gen["params"], harness="stream")
    (build / "build.json").write_text(json.dumps(prep, indent=1))
    return prep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize the stream kernel (Vivado OOC).")
    ap.add_argument("--units", nargs="+", default=["st_passthrough", "st_rle"])
    ap.add_argument("--src", action="append", default=[], help="a study unit's RTL file")
    ap.add_argument("--set", action="append", default=[], metavar="K=V",
                    help="stream (IN_W, OUT_W, CFG_W) or memory-path (BEAT_W, ...) parameter")
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--clk-mhz", type=float)
    ap.add_argument("--impl", action="store_true", help="also place and route")
    ap.add_argument("--record", metavar="STUDY", help="append the cost record to this study")
    args = ap.parse_args(argv)
    from agentsparse import study as _study
    from agentsparse.harness.memory_path.model import config as mp_config

    from ..model import config

    sets = _study.parse_sets(args.set)
    st = {k: v for k, v in sets.items() if k in config.PARAMS}
    mp = {k: v for k, v in sets.items() if k in mp_config.PARAMS and k not in config.PARAMS}
    unknown = sorted(set(sets) - set(st) - set(mp))
    if unknown:
        raise SystemExit(f"--set {unknown}: neither a stream nor a memory-path parameter")
    prep = prepare(args.build_dir, units=args.units, overrides=st or None,
                   mp_overrides=mp or None, extra_sources=args.src)
    res = synth(prep, args.clk_mhz, impl=args.impl)
    if not res.get("ok"):
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1,
                         default=str))
        print(res.get("log_tail", ""))
        return 0 if res.get("ok") is None else 1
    s = res["synth"]
    u = s.get("utilization") or {}
    print(f"{prep['name']} ({', '.join(prep['units'])}): LUT {u.get('lut')} FF {u.get('ff')} "
          f"BRAM {u.get('bram_tiles')} DSP {u.get('dsp')}  WNS {s.get('wns_ns')} ns @ "
          f"{res['clk_mhz']} MHz -> {res['timing']}  ({res['wall_seconds']} s)")
    if args.record:
        rec = record(args.record, prep, res)
        print(f"recorded {rec['id']}")
    return 0 if res.get("timing_met") else 1


if __name__ == "__main__":
    sys.exit(main())
