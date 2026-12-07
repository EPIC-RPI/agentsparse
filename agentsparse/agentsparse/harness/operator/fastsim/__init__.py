"""Compiled simulation of the operator kernel (tier ``sim_rtl``): the generated ``op_krnl``
(the card's RTL: shell, unit select, units) under Verilator with a C++ testbench
(``harness.cpp``), no Python in the cycle loop.

    from agentsparse.harness.operator import fastsim
    out = fastsim.simulate(units=["op_passthrough", "op_dense_small"], mem=[...],
                           calls=[{"regs": ..., "out_base": ..., "out_bytes": ..., "seed": 0}])

Same arguments and the same result as :func:`agentsparse.harness.operator.sim.run.
simulate` (``{"ok", "results": [{"counters", "result", "checksum", "status", "written",
"sim_cycles", "ar_res"}], "geometry", ...}``), and, by construction, the same numbers:
the C++ testbench reproduces the cocotb one cycle for cycle (``harness.cpp`` header): the
selected HBM preset per port with Python's random generator, the AXI-Lite master's
timing, the register-write and read-back sequence. Every counter, ``sim_cycles`` and
``ar_res`` therefore equal the ``sim`` backend's (``tests/test_operator_fastsim.py``).

What differs from ``sim``:

- **Protocol monitors** are the C++ twin of ``lib/protocol.py`` (V1..V3 on every AXI
  channel, AXI-Lite and the unit's streams, R1..R4 on its request/response port, and an
  engine array's own in/out streams under V1..V3 with its request/response ports under
  R1..R4, as the cocotb test attaches them to every engine; the same signals the cocotb
  monitor watches), on by default (``checked=True``; measured 0 to 45 % slower);
  ``checked=False`` drops them and every result says which (``"monitor"``). The cocotb
  test's reset check runs in every run, checked or not: the unit's input streams idle
  on the first two edges after the shell's reset release (``_quiet_after_reset``; in
  fastsim since 2026-11-25, before it only ticked through the reset).
- **No poll limit by default** here: the cocotb test gives up after 400,000 STATUS polls
  (2 cycles per poll: about 0.8 M cycles); here ``max_polls`` defaults to none and
  ``max_cycles`` bounds a call instead (opt-in; the runtime's ``fastsim`` backend passes
  neither by default: ``runtime/fastsim.py``).
- **The write side** is the ideal slave of ``memory_path/sim/env.py::AxiMemory`` by
  default (ready every cycle, B the cycle after WLAST, bytes written as the beats
  arrive), the timing every earlier record ran on; ``write={...}`` (``WRITE_KEYS``, as
  ``AxiMemory``'s) gives AWREADY/WREADY back-pressure, B latency and jitter, and bytes
  that reach memory only with their B, the same in both simulators (seeded). Whatever
  the setting, every call must end with its writes settled (each AW given its beats,
  each B taken) and a write outside the memory its master is bound to fails as a read
  does.
- **Bytes nobody wrote read ``env.POISON`` (0xA5), not zero, by default** (since
  2026-11-24; before, zeros): the rest of a beat a strobed write maps, and read-back
  ranges outside every image. Card memory is not zeroed. Host images are written in
  full, so only a write or read-back outside them sees it; cycles are unchanged.
- The Verilator model is compiled once per kernel configuration (cached by content in
  ``build_dir``), with the flow's flags (``-Wall --assert``, seeded random initial state
  from ``ASP_SEED``) plus ``-O3``; a run is a subprocess on a spec file.

:func:`simulate_many` runs independent jobs (each its own memory image and calls) over N
processes on one compiled model.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.sim.memory import selected_preset
from agentsparse.hwtools import launch, sim_init
from agentsparse.hwtools.sim import AxiReadMemory
from agentsparse.hwtools.site import subprocess_env, tool_path

from .. import kernel
from ..model import config, csr

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "harness.cpp"
# Ports the generated top has per AXI master (kernel._axi_rows), and the internal nets the
# checked mode watches (the cocotb monitor's streams and request/response port).
INTERNAL = ("in_valid", "in_ready", "in_data", "in_last", "out_valid", "out_ready",
            "out_data", "out_last", "req_valid", "req_ready", "req_addr", "req_beats",
            "req_tag", "rsp_valid", "rsp_ready", "rsp_data", "rsp_tag", "rsp_last")
# Read every cycle for the per-frame timeline (``frames`` in each call's result): the
# unit's start pulse besides the stream and request/response nets above; the shell's
# synchronised reset for the reset-quiet check (sim/test_op_krnl.py::_quiet_after_reset).
PROBE = ("start", "rst_n")
# An engine array's own streams (the wrapper's nets, engine k's bit or slice), under the
# stream rules as the cocotb test attaches them to every engine's in/out.
ENG_STREAMS = ("u_in_valid", "u_in_ready", "u_in_data", "u_in_last", "u_out_valid",
               "u_out_ready", "u_out_data", "u_out_last")
WRITE_KEYS = ("aw_ready_p", "w_ready_p", "b_latency", "b_jitter", "seed")  # env.AxiMemory
MEM_KEYS = ("beat_bytes", "latency", "jitter", "max_outstanding", "ar_ready_p", "r_offer_p",
            "interleave_p", "max_burst_beats", "page_bytes", "row_bytes", "row_hit_saving",
            "bank_page_bytes", "banks", "bank_cycle", "row_open", "dram_beat")
# Which coroutine resumes first after a clock edge in the cocotb test: the AXI port
# drivers (0) or the test (1). It decides on which cycle a call's fresh memory model
# starts, hence its random draws. Measured: with 1 every counter of the kernel's edge
# cases equals the sim backend's; with 0 busy_cycles differ by 2 to 6 (test file).
CORE_ORDER = 1
OPT = ["-O3"]
# Verilator's makefile compiles the model -Os and puts OPT_FAST before CXXFLAGS; -O2 for
# the model and the testbench measured 380 k -> 640 k cycles/s on the reference unit.
MAKE_OPT = "OPT_FAST=-O2 OPT_GLOBAL=-O2 OPT_SLOW=-O1"


def available() -> tuple[bool, str]:
    for tool in ("verilator", "make"):
        if not tool_path(tool):
            return False, f"{tool} not found (site config or PATH)"
    return True, ""


def _eng_net(k: int, name: str, gated: bool) -> str:
    """Engine k's request/response net as the adapter sees it: with soft reset the gate's
    adapter side (``e<k>_g_<name>``), whose stream contract holds through a reset; the
    engine side drops a request when its reset cuts it, as intended."""
    from .. import engines as eng

    return f"e{k}_g_{name}" if gated and name in eng.GATED else f"e{k}_{name}"


def _eng_nets(spec: Any, gated: bool = False) -> list[str]:
    """An engine array's per-engine request/response nets in the kernel top (watched by
    the checker's R rules and the frame timeline)."""
    if spec is None:
        return []
    return [_eng_net(k, n, gated) for k in range(spec.n) for n in (
        "req_valid", "req_ready", "req_addr", "req_beats", "req_tag", "rsp_valid",
        "rsp_ready", "rsp_data", "rsp_tag", "rsp_last")]


def _pins_header(top: str, p: dict[str, Any], spec: Any = None, gated: bool = False) -> str:
    """Port bindings of the generated top for this build's widths (``fastsim_pins.h``);
    ``spec``: an engine array (its masters after the shell's three, its request ports
    under the checker's R rules)."""
    words = p["BEAT_W"] // 32
    strb = "uint64_t"

    def port(k: int, name: str) -> str:
        m = f"top->m_axi_{name}_"
        rows = [f'  d[{k}].pin.name = "{name}";']
        for s in ("arvalid", "arready", "arlen", "arid", "arsize", "arburst", "araddr",
                  "rvalid", "rready", "rid", "rlast", "awvalid", "awready", "awlen", "awid",
                  "awsize", "awburst", "awaddr", "wvalid", "wready", "wlast", "bvalid",
                  "bready"):
            rows.append(f"  d[{k}].pin.{s} = &{m}{s};")
        rows.append(f"  d[{k}].pin.rdata = {m}rdata.data();")
        rows.append(f"  d[{k}].pin.wdata = {m}wdata.data();")
        rows.append(f"  d[{k}].pin.wstrb_fn = [] () -> {strb} {{ return {m}wstrb; }};")
        return "\n".join(rows)

    r = f"r->{top}__DOT__"
    wide = (lambda n: f"wide({r}{n}.data(), BEAT_WORDS)") if words > 2 else \
        (lambda n: f"Payload{{(uint64_t){r}{n}}}")
    ports = [*kernel.PORTS, *(spec.masters if spec is not None else ())]
    n_eng = spec.n if spec is not None else 0
    def e(k: int, name: str) -> str:
        return r + _eng_net(k, name, gated)

    e_rules = "".join(
        f"  n += err[{k}].step(cycle, {e(k, 'req_valid')}, {e(k, 'req_ready')}, "
        f"{e(k, 'req_addr')}, {e(k, 'req_beats')}, {e(k, 'req_tag')},\n               "
        f"{e(k, 'rsp_valid')}, {e(k, 'rsp_ready')}, {e(k, 'rsp_tag')}, {e(k, 'rsp_last')}, "
        f"{wide(f'e{k}_rsp_data')});\n" for k in range(n_eng))
    e_probe = "".join(
        f"  if ({e(k, 'req_valid')} && {e(k, 'req_ready')}) f.req({e(k, 'req_beats')});\n"
        f"  if ({e(k, 'rsp_valid')} && {e(k, 'rsp_ready')}) f.rsp();\n" for k in range(n_eng))
    # engine k's in/out streams inside the wrapper (its bit of each flag, its slice of the
    # data); with soft reset they follow the units' held reset unit_rst_n, as in cocotb
    w = f"{r}u_unit{spec.slot}__DOT__" if spec is not None else ""
    bits = n_eng * p["BEAT_W"]

    def eslice(net: str, k: int) -> str:
        if bits > 64:
            return f"Checker::wide({w}{net}.data() + {k * words}, BEAT_WORDS)"
        mask = (1 << p["BEAT_W"]) - 1 if p["BEAT_W"] < 64 else (1 << 64) - 1
        return f"Payload{{((uint64_t){w}{net} >> {k * p['BEAT_W']}) & {mask:#x}ULL}}"

    def ebit(net: str, k: int) -> str:
        return f"(int)(({w}{net} >> {k}) & 1)"

    e_streams = "".join(
        f"  n += erules[{2 * k}].step(cycle, {ebit('u_in_valid', k)}, {ebit('u_in_ready', k)}, "
        f"{eslice('u_in_data', k)}, {ebit('u_in_last', k)});\n"
        f"  n += erules[{2 * k + 1}].step(cycle, {ebit('u_out_valid', k)}, "
        f"{ebit('u_out_ready', k)}, {eslice('u_out_data', k)}, {ebit('u_out_last', k)});\n"
        for k in range(n_eng))
    e_rst = f"{r}unit_rst_n" if gated else "1"
    return f"""// GENERATED by agentsparse.harness.operator.fastsim; never edit by hand.
#ifndef FASTSIM_CHECKER_IMPL
#include "V{top}.h"
#include "V{top}___024root.h"
using TOP = V{top};
#define BEAT_WORDS {words}
#define N_PORTS {len(ports)}
#define N_ENG {n_eng}
struct PortDriver;
static void bind_ports(PortDriver* d);
#else
static void bind_ports(PortDriver* d) {{
{chr(10).join(port(k, n) for k, n in enumerate(ports))}
}}
int Checker::step_internal(int k) {{
  auto* r = top->rootp;
  int n = 0;
  n += rules[k++].step(cycle, {r}in_valid, {r}in_ready, {wide("in_data")}, {r}in_last);
  n += rules[k++].step(cycle, {r}out_valid, {r}out_ready, {wide("out_data")}, {r}out_last);
  n += rr.step(cycle, {r}req_valid, {r}req_ready, {r}req_addr, {r}req_beats, {r}req_tag,
               {r}rsp_valid, {r}rsp_ready, {r}rsp_tag, {r}rsp_last, {wide("rsp_data")});
{e_rules}  return n;
}}
// an engine array's own in/out streams (V1..V3), reset with the engines' reset
int Checker::step_engines() {{
  auto* r = top->rootp;
  (void)r;
  if (!({e_rst})) {{
    for (auto& e : erules) e.reset();
    return 0;
  }}
  int n = 0;
{e_streams}  return n;
}}
// the shell's synchronised reset and the unit's two input streams' valids
static void quiet_nets(int* rst, int* in_valid, int* rsp_valid) {{
  auto* r = top->rootp;
  *rst = {r}rst_n;
  *in_valid = {r}in_valid;
  *rsp_valid = {r}rsp_valid;
}}
// the per-frame timeline: events at the unit's ports, every cycle at the settled point
static void probe_frames(FrameLog& f) {{
  auto* r = top->rootp;
  if ({r}start) f.begin(g_cycle);
  if ({r}req_valid && {r}req_ready) f.req({r}req_beats);
  if ({r}rsp_valid && {r}rsp_ready) f.rsp();
  if ({r}in_valid && {r}in_ready && {r}in_last) f.in_end(g_cycle);
  if ({r}out_valid && {r}out_ready && {r}out_last) f.out_end(g_cycle);
{e_probe}}}
#endif
"""


def _vlt(top: str, spec: Any = None, gated: bool = False) -> str:
    rows = ["`verilator_config"]
    rows += [f'public_flat_rd -module "{top}" -var "{n}"'
             for n in (*INTERNAL, *PROBE, *_eng_nets(spec, gated))]
    if spec is not None:  # the engines' own streams, in the array's wrapper
        from .. import engines as eng

        rows += [f'public_flat_rd -module "{eng.array_name(top)}" -var "{n}"'
                 for n in ENG_STREAMS]
        if gated:
            rows.append(f'public_flat_rd -module "{top}" -var "unit_rst_n"')
    return "\n".join(rows) + "\n"



def _key(parts: Sequence[bytes]) -> str:
    h = hashlib.sha1()
    for b in parts:
        h.update(hashlib.sha1(b).digest())
    return h.hexdigest()[:12]


def build(build_dir: str | Path, units: list[str], overrides: dict[str, Any] | None = None,
          extra_sources: Sequence[str | Path] = (), include_dirs: Sequence[str | Path] = (),
          jobs: int = 8, timeout: int = 1800, soft_reset: bool = False,
          engines: dict[str, Any] | None = None, program: bool = False) -> dict[str, Any]:
    """Compile the kernel with ``units`` and the C++ testbench (cached by content:
    sources, headers, parameters, flags, testbench, Verilator version). Returns
    ``{"exe", "params", "dir", "compiled": bool, "compile_s"}``; raises on failure."""
    build = Path(build_dir).resolve()
    build.mkdir(parents=True, exist_ok=True)
    gen = kernel.write_build(build / "fastsim_gen", units, overrides,
                             extra_sources=extra_sources, soft_reset=soft_reset,
                             engines=engines, sequencer=program)
    spec = gen.get("engines")
    p = gen["params"]
    top = gen["name"]
    from agentsparse.harness import lib

    # vendored cells (PULP common_cells) bring their include directories and waiver file,
    # as in the cocotb runner (harness/lib/cocotb_run.py)
    incs = [Path(gen["include_dir"]).resolve(), *(Path(i).resolve() for i in include_dirs),
            *(Path(i).resolve() for i in lib.include_dirs(gen["sources"]))]
    vendor_vlt = [str(Path(v).resolve()) for v in lib.verilator_config(gen["sources"])]
    init = sim_init.initial_state(subprocess_env())
    flags = ["-Wall", "--assert", *init["compile_args"], *OPT]
    gated = bool(soft_reset and spec is not None)
    pins = _pins_header(top, p, spec, gated)
    vlt = _vlt(top, spec, gated)
    if program:  # program mode on a kernel with the sequencer (program.py, program.h)
        from . import program as prog

        vlt, pins = vlt + prog.vlt_lines(top), pins + prog.pins_text(top)
    verilator = tool_path("verilator") or "verilator"
    parts = [top.encode(), json.dumps([*flags, MAKE_OPT, *vendor_vlt]).encode(), pins.encode(),
             vlt.encode(),
             HARNESS.read_bytes(), str(verilator).encode()]
    for src in gen["sources"]:
        parts += [str(Path(src).resolve()).encode(), Path(src).read_bytes()]
    for inc in incs:
        for hdr in sorted(inc.glob("*.svh")) + sorted(inc.glob("*.vh")):
            parts += [hdr.name.encode(), hdr.read_bytes()]
    key = _key(parts)
    d = build / f"fastsim_{top}_{key}"
    exe = d / "obj" / f"V{top}"
    d.mkdir(exist_ok=True)
    with open(d / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one compile per configuration, others wait
        if exe.exists():
            return {"exe": exe, "params": p, "dir": d, "compiled": False, "compile_s": 0.0,
                    "init": init, "engines": spec}
        (d / "fastsim_pins.h").write_text(pins)
        if program:
            (d / "fastsim_prog_pins.h").write_text(prog.probe_header(top))
        (d / "public.vlt").write_text(vlt)
        args = ["--cc", "--exe", "--build", "-j", str(jobs), *flags,
               *(f"+incdir+{i}" for i in incs), "--top-module", top, "-Mdir", str(d / "obj"),
               "-CFLAGS", f"-std=c++17 -I{d}" + (" -DFASTSIM_PROGRAM" if program else ""),
               "-MAKEFLAGS", MAKE_OPT, *vendor_vlt,
               str(d / "public.vlt"),
               *(str(Path(s).resolve()) for s in gen["sources"]), str(HARNESS)]
        t0 = time.perf_counter()
        proc = launch.verilator(args, exe=verilator, timeout=timeout)
        (d / "build.log").write_text(proc.output if proc.ran else proc.why())
        if not proc.ok or not exe.exists():
            tail = proc.tail(40) if proc.ran else proc.why()
            raise RuntimeError(f"fastsim compile failed ({d / 'build.log'}):\n{tail}")
        return {"exe": exe, "params": p, "dir": d, "compiled": True,
                "compile_s": round(time.perf_counter() - t0, 2), "init": init,
                "engines": spec}


def memory_settings(preset: str | None = None, n_ids: int = 4) -> dict[str, Any]:
    """Every parameter of the memory model the ``sim`` backend would build (the selected
    preset, ``ASP_MP_MEMORY``), read off an instance so defaults are the model's own."""
    m = AxiReadMemory.preset(preset or selected_preset(), {}, n_ids=n_ids)
    if type(m) is not AxiReadMemory:
        raise ValueError("fastsim models AxiReadMemory presets only")
    return {k: getattr(m, k) for k in MEM_KEYS}


def ddr_settings(n_ids: int = 4) -> dict[str, Any]:
    """The read model of a DDR-bound master (``memory_plan.DDR_U280``: fitted on
    the card, one master per bank), every parameter as :func:`memory_settings` gives them."""
    from .. import memory_plan

    kw = {k: v for k, v in memory_plan.DDR_U280.items() if k != "calibration"}
    m = AxiReadMemory({}, n_ids=n_ids, **kw)
    return {k: getattr(m, k) for k in MEM_KEYS}


def reach_ranges(spec: Any, memory: dict[str, str] | None, p: dict[str, Any]
                 ) -> list[tuple[int, int, int]]:
    """``(port index, lo, hi)`` address ranges each master reaches in the host stand-in's
    layout, for a kernel with ``memory`` binds or an engine array (each engine on its own
    channel even without a bind; neither: nothing is checked, as before), reads and
    writes alike."""
    if not memory and spec is None:
        return []
    from .. import memory_plan

    plan = memory_plan.plan(spec, memory, p)
    order = [*kernel.PORTS, *(spec.masters if spec is not None else ())]
    out = []
    for k, port in enumerate(order):
        for c in plan.channels(port):
            lo = memory_plan.sim_base(c)
            out.append((k, lo, lo + memory_plan.capacity(c)))
    return out


def ddr_port_indices(spec: Any, memory: dict[str, str] | None, p: dict[str, Any]
                     ) -> list[int]:
    """Indices (in the kernel's master order: in, res, out, e0..) of the masters bound to
    a DDR bank."""
    from .. import memory_plan

    plan = memory_plan.plan(spec, memory, p)
    kinds = plan.kinds()
    order = [*kernel.PORTS, *(spec.masters if spec is not None else ())]
    return [k for k, port in enumerate(order) if kinds[port] == "ddr"]


def ddr_share_groups(spec: Any, memory: dict[str, str] | None, p: dict[str, Any]
                     ) -> list[list[int]]:
    """The DDR banks two or more masters are bound to: per bank, the masters' indices (in
    the kernel's master order). Those masters share the bank's bandwidth in simulation
    (``memory_plan.DDR_SHARE``, ``hwtools/sim.py::SharedBank``)."""
    return [ports for _, ports in ddr_share_banks(spec, memory, p)]


def ddr_share_banks(spec: Any, memory: dict[str, str] | None, p: dict[str, Any]
                    ) -> list[tuple[int, list[int]]]:
    """:func:`ddr_share_groups` with each group's bank: ``[(channel, master indices)]``,
    in bank order (the model of each: ``memory_plan.share_model(channel)``)."""
    from .. import memory_plan

    plan = memory_plan.plan(spec, memory, p)
    order = [*kernel.PORTS, *(spec.masters if spec is not None else ())]
    by: dict[int, list[int]] = {}
    for k, port in enumerate(order):
        chans = plan.channels(port)
        if len(chans) == 1 and memory_plan.is_ddr(chans[0]):
            by.setdefault(chans[0], []).append(k)
    return [(ch, v) for ch, v in sorted(by.items()) if len(v) > 1]


def share_lines(banks: Sequence[tuple[int, Sequence[int]]]) -> list[str]:
    """The fastsim spec lines of the shared banks: per group its model (``gshare``) and
    its masters (``pshare``)."""
    from .. import memory_plan

    lines = []
    for g, (ch, ports) in enumerate(banks):
        m = memory_plan.share_model(ch)
        lines.append(f"gshare {g} " + " ".join(repr(float(v)) for v in m))
        lines += [f"pshare {k} {g}" for k in ports]
    return lines


def check_write(write: dict[str, Any] | None) -> dict[str, Any]:
    """The write-side setting, its keys checked (``WRITE_KEYS``); ``{}``: the ideal slave."""
    w = dict(write or {})
    bad = sorted(set(w) - set(WRITE_KEYS))
    if bad:
        raise ValueError(f"write: unknown key(s) {bad}; known: {list(WRITE_KEYS)}")
    if w and int(w.get("b_latency", 1)) < 1:
        raise ValueError("write: b_latency is at least 1 (B after its burst's last beat)")
    return w


def _num(v: Any) -> str:
    if v is None:
        return "none"
    if isinstance(v, float):
        return repr(v)
    return str(int(v))


class _Images:
    """Memory images by content in one directory (a batch's jobs share a weight)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.known: dict[bytes, Path] = {}
        self.used: set[Path] = set()  # files the jobs since the last prune() named

    def prune(self) -> None:
        """Delete the files no job named since the last prune (a resident tensor that
        changed leaves its old image behind otherwise)."""
        for h, path in list(self.known.items()):
            if path not in self.used:
                path.unlink(missing_ok=True)
                del self.known[h]
        self.used = set()

    def path(self, blob: bytes) -> Path:
        h = hashlib.blake2b(blob, digest_size=16).digest()
        path = self.known.get(h)
        if path is None:
            path = self.root / f"{h.hex()}.bin"
            path.write_bytes(blob)
            self.known[h] = path
        self.used.add(path)
        return path


def _spec(run: Path, images: _Images, mem: list[tuple[int, bytes]],
          calls: list[dict[str, Any]], p: dict[str, Any], checked: bool,
          max_polls: int | None, max_cycles: int | None, inject: int,
          preset: str | None, engines: Any = None, ddr_ports: Sequence[int] = (),
          reach: Sequence[tuple[int, int, int]] = (),
          share: Sequence[tuple[int, Sequence[int]]] = (),
          write: dict[str, Any] | None = None) -> Path:
    # the read model's beat is the slot's: a 512-bit slot read 32-byte preset beats
    # (wrong bytes, ok true; the cocotb test failed on an unmapped address)
    mset = {**memory_settings(preset, 1 << p["TAG_W"]), "beat_bytes": p["BEAT_BYTES"]}
    lines = [f"memory {k} {_num(v)}" for k, v in mset.items()]
    if ddr_ports:  # a DDR-bound master: its own read model (memory_plan.DDR_U280)
        ddr = {**ddr_settings(1 << p["TAG_W"]), "beat_bytes": p["BEAT_BYTES"]}
        lines += [f"pmemory {k} {key} {_num(v)}" for k in ddr_ports for key, v in ddr.items()]
    lines += [f"n_ids {1 << p['TAG_W']}", f"beat_bytes {p['BEAT_BYTES']}",
              f"max_burst {p['MAX_BURST']}", f"page_bytes {p['PAGE_BYTES']}",
              f"monitor {int(bool(checked))}", f"core_order {CORE_ORDER}",
              f"max_polls {int(max_polls or 0)}", f"max_cycles {int(max_cycles or 0)}",
              f"inject {int(inject)}", f"magic {csr.MAGIC_VALUE}",
              f"active {csr.ACTIVE}", f"checksum {csr.CHECKSUM}",
              f"soft_reset_reg {csr.SOFT_RESET}"]
    lines += [f"preach {k} {lo} {hi}" for k, lo, hi in reach]
    lines += [f"write {k} {_num(v)}" for k, v in check_write(write).items()]
    if share:  # masters bound to one DDR bank share it (memory_plan.share_model)
        lines += share_lines(share)
    lines += [f"counter {n} {csr.counter_offset(n)}" for n in config.COUNTERS]
    if engines is not None:  # per-engine counters, read after ACTIVE
        from .. import engines as eng

        lines += [f"xcounter {n} {off}" for n, off in eng.counter_reads(engines.n)]
    for addr, blob in mem:
        lines.append(f"image {int(addr)} {images.path(bytes(blob))}")
    for k, c in enumerate(calls):
        regs = sorted((int(o), int(v)) for o, v in c["regs"].items())
        flat = " ".join(f"{o} {v}" for o, v in regs)
        lines.append(f"call {int(c.get('seed', 0))} {int(c['out_base'])} "
                     f"{int(c['out_bytes'])} {run / f'out{k}.bin'} {len(regs)} {flat}")
        if c.get("abort_after") is not None:  # a kernel with soft reset: the host aborts
            lines.append(f"abort {int(c['abort_after'])}")
        for j, (addr, n) in enumerate(c.get("readback") or []):  # resident bytes after it
            lines.append(f"readback {int(addr)} {int(n)} {run / f'rb{k}_{j}.bin'}")
    lines.append(f"results {run / 'results.json'}")
    spec = run / "spec.txt"
    spec.write_text("\n".join(lines) + "\n")
    return spec


def _run_one(exe: Path, run: Path, spec: Path, init: dict[str, Any], timeout: float
             ) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = launch.program(exe, [str(spec), *init["plusargs"]], timeout=timeout)
    if proc.timed_out:
        return {"ok": False, "error": f"fastsim timed out after {timeout} s", "results": []}
    wall = time.perf_counter() - t0
    res = run / "results.json"
    if not res.exists():
        return {"ok": False, "results": [], "error": f"no results (exit {proc.returncode})",
                "log_tail": (proc.output if proc.ran else proc.why())[-4000:]}
    data = json.loads(res.read_text())
    for r in data["results"]:
        r["written"] = Path(r["written"]).read_bytes()
        r["readback"] = [Path(x).read_bytes() for x in r.get("readback", [])]
        r["ar_res"] = [tuple(x) for x in r["ar_res"]]
        r["ar_ports"] = [[tuple(x) for x in port] for port in r.get("ar_ports", [])]
    data["ok"] = bool(data["ok"]) and proc.returncode == 0
    data["wall_s"] = round(wall, 4)
    if not data["ok"]:
        data["log_tail"] = (proc.stdout + proc.stderr)[-4000:] or data.get("error", "")
    return data


def simulate(*, units: list[str], mem: list[tuple[int, bytes]], calls: list[dict[str, Any]],
             overrides: dict[str, Any] | None = None, extra_sources: Sequence[str | Path] = (),
             include_dirs: Sequence[str | Path] = (), build_dir: str | Path | None = None,
             checked: bool = True, timeout: int = 3600, max_polls: int | None = None,
             max_cycles: int | None = None, inject: int = 0, preset: str | None = None,
             keep: bool = False, engines: dict[str, Any] | None = None,
             memory: dict[str, str] | None = None, soft_reset: bool = False,
             write: dict[str, Any] | None = None) -> dict[str, Any]:
    """One simulation of ``calls`` on ``mem`` (as :func:`sim.run.simulate`). ``checked``:
    the protocol rules on; ``inject=1`` (tests): the resident port's first response beat
    carries a tag never requested; ``engines``: the kernel with that engine array
    (``engines.py``; its counters are in each result's ``counters``); ``memory``: shell
    masters bound to other memory (``memory_plan.py``; a DDR-bound master, an engine's
    too, gets the DDR read model); ``write``: the write side's timing (``WRITE_KEYS``,
    module docstring)."""
    return simulate_many(units=units, jobs=[{"mem": mem, "calls": calls}], procs=1,
                         overrides=overrides, extra_sources=extra_sources,
                         include_dirs=include_dirs, build_dir=build_dir, checked=checked,
                         engines=engines, memory=memory, soft_reset=soft_reset, write=write,
                         timeout=timeout, max_polls=max_polls, max_cycles=max_cycles,
                         inject=inject, preset=preset, keep=keep)[0]


class Runner:
    """One compiled kernel and ``procs`` simulation processes: :meth:`submit` writes a
    job's spec and starts it as soon as a process is free (so a caller can prepare the
    next job meanwhile); :meth:`close` waits for nothing and removes the run files."""

    def __init__(self, *, units: list[str], procs: int = 1,
                 overrides: dict[str, Any] | None = None,
                 extra_sources: Sequence[str | Path] = (),
                 include_dirs: Sequence[str | Path] = (), build_dir: str | Path | None = None,
                 timeout: float = 3600, max_polls: int | None = None,
                 max_cycles: int | None = None, inject: int = 0, preset: str | None = None,
                 keep: bool = False, soft_reset: bool = False,
                 engines: dict[str, Any] | None = None,
                 memory: dict[str, str] | None = None,
                 write: dict[str, Any] | None = None) -> None:
        root = Path(build_dir or tempfile.mkdtemp(prefix="asp_fastsim_"))
        self.b = build(root, units, overrides, extra_sources, include_dirs,
                       soft_reset=soft_reset, engines=engines)
        self.memory = dict(memory or {})
        self.write = check_write(write)
        self.ddr_ports = ddr_port_indices(self.b.get("engines"), self.memory, self.b["params"])
        self.reach = reach_ranges(self.b.get("engines"), self.memory, self.b["params"])
        self.share = ddr_share_banks(self.b.get("engines"), self.memory, self.b["params"])
        self.units, self.timeout, self.keep = list(units), timeout, keep
        self.extra = [str(x) for x in extra_sources]
        self.incs = [str(x) for x in include_dirs]
        self.opts = (max_polls, max_cycles, inject, preset)
        self.preset = preset
        self.batch = Path(tempfile.mkdtemp(prefix="run_", dir=self.b["dir"]))
        self.images = _Images(self.batch / "images")
        self.procs = max(1, min(procs, os.cpu_count() or 1))
        self.pool = ThreadPoolExecutor(max_workers=self.procs)
        self.jobs = 0

    def submit(self, mem: list[tuple[int, bytes]], calls: list[dict[str, Any]],
               checked: bool = True, timeout: float | None = None) -> Future[dict[str, Any]]:
        """Start one job; ``timeout``: its own wall-clock limit in seconds (default: the
        runner's), so the calls of one batch keep their own ``timeout_s``."""
        run = self.batch / f"job{self.jobs}"
        self.jobs += 1
        run.mkdir()
        mp, mc, inj, pre = self.opts
        spec = _spec(run, self.images, mem, calls, self.b["params"], checked, mp, mc, inj, pre,
                     self.b.get("engines"), self.ddr_ports, self.reach, self.share,
                     self.write)
        return self.pool.submit(self._one, run, spec,
                                self.timeout if timeout is None else timeout)

    def prune(self) -> None:
        """Drop the memory images no job since the last prune named (between sequential
        calls of a session: what a call no longer reads is not kept on disk)."""
        self.images.prune()

    def matches(self, units: list[str], extra_sources: Sequence[str | Path],
                include_dirs: Sequence[str | Path], max_cycles: int | None,
                timeout: float | None = None, max_polls: int | None = None) -> bool:
        """This runner serves a call with these build inputs and limits (the wall-clock
        ``timeout`` is per job, :meth:`submit`, and not compared)."""
        return (self.units == list(units) and self.extra == [str(x) for x in extra_sources]
                and self.incs == [str(x) for x in include_dirs]
                and self.opts[1] == max_cycles and self.opts[0] == max_polls)

    def _one(self, run: Path, spec: Path, timeout: float) -> dict[str, Any]:
        o = _run_one(self.b["exe"], run, spec, self.b["init"], timeout)
        b = self.b
        o.update({"build_dir": str(b["dir"]), "params": b["params"], "units": self.units,
                  "compiled": b["compiled"], "compile_s": b["compile_s"],
                  "memory": self.preset or selected_preset(), "sim_seed": b["init"]["seed"],
                  **({"write": dict(self.write)} if self.write else {}),
                  **({"ddr_ports": list(self.ddr_ports), "ddr_model": "DDR_U280"}
                     if self.ddr_ports else {}),
                  **({"ddr_shared": [list(g) for _, g in self.share]} if self.share else {}),
                  "note": b["init"]["note"], "procs": self.procs})
        if not self.keep:
            shutil.rmtree(run, ignore_errors=True)
        return o

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        if not self.keep:
            shutil.rmtree(self.batch, ignore_errors=True)


def simulate_many(*, units: list[str], jobs: list[dict[str, Any]], procs: int | None = None,
                  checked: bool | Sequence[bool] = True, **kw: Any) -> list[dict[str, Any]]:
    """Independent simulations (``jobs``: ``{"mem", "calls"}`` each) of one kernel over
    ``procs`` processes (default: one per job, at most the CPUs), in job order. ``checked``
    may be one flag per job; ``kw`` as :class:`Runner`."""
    ok, why = available()
    if not ok:
        return [{"ok": None, "skipped": why} for _ in jobs]
    flags = list(checked) if isinstance(checked, list | tuple) else [bool(checked)] * len(jobs)
    runner = Runner(units=units, procs=procs or len(jobs) or 1, **kw)
    try:
        futures = [runner.submit(j["mem"], j["calls"], flags[k]) for k, j in enumerate(jobs)]
        return [f.result() for f in futures]
    finally:
        runner.close()


def rng_selftest(exe: str | Path, seed: int) -> list[float]:
    """The compiled generator's first draws for ``seed`` (random() x3, randbelow(9) x3,
    randbelow(3) x3), to compare with Python's ``random.Random(seed)``."""
    out = launch.program(exe, ["--rng", str(seed)]).check().stdout.split()
    return [float(x) for x in out]
