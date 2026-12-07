"""``asp gls``: simulate the synthesized netlist on the regression's own vectors.

1. Synthesize the top: Vivado ``synth_design`` out of context and ``write_verilog -mode
   funcsim`` (yosys ``synth -flatten`` when Vivado is absent, or with ``--synth yosys``).
2. Run the top's cocotb testbench on the RTL through the same runner and parameters as
   ``asp regress``, with the top's ports captured at every clock edge (:mod:`.replay`).
3. Replay the recorded port values against the netlist cycle by cycle (``xsim`` with the
   UNISIM library for a Vivado netlist, Verilator for a yosys one) and compare every
   output on every cycle, except the cycles with reset held (asynchronous-reset flops
   clear before the edge the capture samples at; :func:`.replay.write`).

One ``sim_gate`` record: ``bit_exact`` (no output differs on any compared cycle),
``vectors`` (as the testbench reported them, else its test count), ``cycles_replayed``,
``mismatched_cycles``, ``reset_cycles_skipped`` (replayed with reset held, not compared).
Why this exists: the one silicon-only failure of the 2026 case studies was a
synthesis/simulation mismatch on a RAM write path that RTL simulation could not see and a
gate-level simulation of the synthesized netlist reproduced.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.flow import params, rtl
from agentsparse.flow.records import Recorder
from agentsparse.flow.records import recorder_kw as _as_kw
from agentsparse.flow.regress import design_sources
from agentsparse.study import build_root

from . import netlist as nl
from . import replay

SYNTH = ("auto", "vivado", "yosys")


def run(root: str | Path | None = None, *, overrides: dict[str, Any] | None = None,
        synth: str = "auto", clock: str = "clk", reset: str | None = "rst_n",
        record: bool = True,
        echo: Callable[[str], None] | None = print, as_point: Any = None) -> dict[str, Any]:
    say = echo or (lambda s: None)
    st = study_mod.load(root)
    from agentsparse.flow.hls import has_rtl_view

    if st.flavor != "rtl" and not has_rtl_view(st.root):  # hls: wrapper + generated RTL
        return {"ok": False, "error": "asp gls runs on rtl-flavor studies and on hls "
                "studies with a wrapper hw/rtl/<top>.sv"}
    if synth not in SYNTH:
        return {"ok": False, "error": f"--synth must be one of {SYNTH}"}
    root_p = st.root
    overrides = dict(overrides or {})
    point = params.point_name(overrides)
    build = build_root(root_p) / point / "gls"
    gen_dir = (root_p / params.HEADER["rtl"].parent if not overrides
               else build_root(root_p) / point / "gen")
    values = params.mirror_check(root_p, "rtl", overrides, gen_dir)
    top = st.top
    out: dict[str, Any] = {"study": st.name, "point": point, "top": top, "build": str(build)}

    tools = rtl.sim_tools()
    if not tools["ok"]:
        out.update(ok=False, skipped=True, error=f"RTL simulation tools missing {tools['missing']}")
        return out
    if not (root_p / "tb" / top / f"test_{top}.py").is_file():
        out.update(ok=False, error=f"no testbench tb/{top}/test_{top}.py for the top")
        return out

    srcs = design_sources(root_p)  # hw/rtl/*.sv and the harness-library modules they use
    # 1. netlist (its port list shapes the capture wrapper and the replay)
    chosen = synth
    if synth == "auto":
        chosen = "vivado" if rtl.vivado_tools() else "yosys"
    say(f"── gls {st.name} point {point}: synthesizing {top} with {chosen}")
    part = st.target.get("part", "site")
    part = None if part in (None, "", "site") else str(part)
    if chosen == "vivado":  # vendored cells bring their include directories
        from agentsparse.harness import lib

        n = nl.vivado_netlist(srcs, top, [gen_dir, *lib.include_dirs(srcs)],
                              build / "vivado", part=part)
    else:
        n = nl.yosys_netlist(srcs, top, [gen_dir], build / "yosys")
    out["netlist"] = n
    if not n.get("ok"):
        out.update(ok=False, skipped=bool(n.get("skipped")), error=f"{chosen}: {n.get('error')}",
                   log_tail=n.get("log_tail", ""))
        return out
    netlist_path = Path(n["netlist"])
    port_list = nl.ports(netlist_path.read_text(), top)
    ins, outs = replay.split(port_list, clock)

    # 2. the study's testbench on the RTL, with the top's ports captured at every edge
    cap_dir = build / "capture"
    cap_srcs = replay.capture_sources(srcs, top, port_list, cap_dir / "src", clock)
    say(f"── RTL run of tb/{top} with its ports captured")
    r = rtl.run_cocotb(root_p, top, cap_srcs, [gen_dir, root_p / "hw" / "rtl"], cap_dir,
                       values)
    if r.get("report_error"):  # the bench's report() calls, not the wrapper or the design
        out.update(ok=False, error=f"{r['error']} (a bench error: fix the bench's report() "
                   "calls; asp regress refuses it too)")
        return out
    if not r.get("ok"):
        out.update(ok=False, error=f"the RTL testbench fails under the capture wrapper "
                   f"({r.get('error') or 'see ' + str(r.get('log'))}); asp regress must pass "
                   "first, and the testbench may only touch the top's ports",
                   log_tail=r.get("log_tail", ""))
        return out
    rows = replay.read_capture(cap_dir / "src")
    start = replay.first_compared(rows, ins, reset)

    # 3. replay on the netlist
    work = build / f"replay_{chosen}"
    info = replay.write(work, top, port_list, rows, start, clock, reset)
    say(f"── replaying {info['cycles']} cycles on the {chosen} netlist "
        f"({'xsim' if chosen == 'vivado' else 'verilator'}), compared from cycle {start}")
    sim = (replay.run_xsim(work, netlist_path) if chosen == "vivado"
           else replay.run_verilator(work, netlist_path))
    if not sim.get("ok"):
        out.update(ok=False, skipped=bool(sim.get("skipped")), error=sim.get("error"),
                   log_tail=sim.get("log_tail", ""))
        return out
    v = replay.verdict(sim["output"], outs)
    if "error" in v:
        out.update(ok=False, error=v["error"])
        return out

    tp = r.get("throughput") or {}
    vectors = tp.get("vectors") or r.get("tests", 0)
    sim_name = sim["sim"]
    tool_versions = {chosen: n.get("version") or chosen}
    if sim_name == "verilator":
        from agentsparse.hwtools import sim as hw_sim

        tool_versions["verilator"] = hw_sim.provenance().get("verilator") or "verilator"
    else:
        tool_versions["xsim"] = n.get("version") or "xsim"
    prims = n.get("primitives") or {}
    prim_txt = ", ".join(f"{k} {c}" for k, c in prims.items()) if prims else "generic gates"
    how = ("synth_design OOC, write_verilog -mode funcsim" if chosen == "vivado"
           else "synth -flatten")
    note = (f"netlist: {chosen} ({how}"
            f"; {prim_txt}); simulator {sim_name}; replay of the captured RTL run of tb/{top} "
            f"({r.get('tests', 0)} tests, {info['cycles']} cycles; every output compared on "
            f"every cycle from {start}, the one after the first {reset} edge"
            + (f", except the {v['skipped']} cycles with {reset} asserted, which are "
               "counted, not compared: an asynchronous-reset flop in the netlist clears "
               "before the edge the RTL capture samples at" if v.get("skipped") else "")
            + ")")
    if r.get("notes"):
        note += "; " + "; ".join(r["notes"])
    metrics = {"bit_exact": bool(v["ok"]), "vectors": vectors,
               "cycles_replayed": (v["cycles"], "count"),
               "mismatched_cycles": (v["mismatched_cycles"], "count"),
               "reset_cycles_skipped": (v.get("skipped", 0), "count")}
    rec = Recorder(root_p, values, enabled=record, **_as_kw(as_point))
    if st.flavor == "hls":  # the records say the RTL is generated
        from agentsparse.flow import hls

        rec.tools.update(hls.record_tools(hls.read_manifest(build_root(root_p) / "default")))
    rec.add(link="function", tier="sim_gate", ok=bool(v["ok"]), unit=top, metrics=metrics,
            tools=tool_versions, artifacts=[netlist_path, work / "replay.log"], note=note)
    out.update(ok=bool(v["ok"]), synth=chosen, sim=sim_name, metrics=metrics,
               mismatches=v["mismatches"], note=note,
               records=[x["id"] for x in rec.written])
    if v["ok"]:
        skipped = (f", {v['skipped']} cycles with {reset} asserted not compared"
                   if v.get("skipped") else "")
        say(f"GLS PASSED: {chosen} netlist of {top} matches the RTL on all {v['cycles']} "
            f"cycles ({vectors} vectors{skipped}); {prim_txt}")
    else:
        say(f"GLS FAILED: {v['mismatched_cycles']} of {v['cycles']} cycles differ "
            f"between the RTL and the {chosen} netlist of {top}")
        for m in v["mismatches"][:10]:
            diffs = "; ".join(f"{d['port']} netlist {d['got']} rtl {d['want']}"
                              for d in m["ports"])
            say(f"  cycle {m['cycle']}: {diffs}")
        t = trace_mismatch(work, netlist_path, chosen, v, clock)
        out["trace"] = t
        say(f"  {t['command']}" if t.get("vcd") else f"  no trace: {t.get('error')}")
    return out


def trace_mismatch(work: Path, netlist: Path, chosen: str, v: dict[str, Any],
                   clock: str = "clk", window: int = 16) -> dict[str, Any]:
    """Replay once more with a VCD around the first mismatch (the replay's ports, ``out_v``
    and the RTL's ``want_v``) and the ``asp trace`` command that shows it."""
    if not v.get("mismatches"):
        return {"error": "no mismatch to trace"}
    first = int(v["mismatches"][0]["cycle"])
    vcd = (work / "mismatch.vcd").resolve()
    vcd.unlink(missing_ok=True)
    args = replay.trace_args(vcd, first, window)
    sim = (replay.run_xsim(work, netlist, plusargs=args) if chosen == "vivado"
           else replay.run_verilator(work, netlist, plusargs=args))
    if not sim.get("ok") or not vcd.is_file():
        return {"error": sim.get("error") or "the replay wrote no VCD", "cycle": first}
    at = replay.sample_time_ns(first)
    return {"vcd": str(vcd), "cycle": first, "time_ns": at,
            "command": f"asp trace {vcd} --around {at}ns --scope {replay.TB_TOP} "
                       f"--clock {clock} --signals 'out_v,want_v,*'"}
