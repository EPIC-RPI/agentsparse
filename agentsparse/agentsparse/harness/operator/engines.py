"""Engine arrays in the operator kernel: N instances of one unit, each on an AXI4 master of
its own (its own HBM pseudo-channel), fed by the call's frame queue in rotation and drained
in frame order (operator README, *Engine arrays*).

Opt-in: ``kernel.write_build(..., engines={"op_spa": 4})`` replaces the unit ``op_spa``
behind the unit select by a generated wrapper ``<top>_eng`` holding four copies of it, and
adds the masters ``m_axi_e0..e3``, their read adapters, per-engine counters and the
register bank ``op_eng_regs``. Without ``engines`` nothing here is used and the generated
files are those of a plain kernel, byte for byte (``tests/test_operator_engines.py``).

- **Dispatch** (``rtl/op_eng_dispatch.sv``): frame f of a call goes to engine f mod N;
  engine k is started with its own frame count, :func:`frame_counts`.
- **Collection** (``rtl/op_eng_collect.sv``): output frame f is engine f mod N's next one,
  so results come back in input order; the array's done waits for every engine.
- **Registers** (``rtl/op_eng_regs.sv``, :data:`ENG_BASE`): engine k's operand entries
  1..3 (a base and bytes each) and its counters; entry 0 (the frame stream) is the shell's.
- **Placement**: engine k's master is bound to ``HBM[pcs[k]]`` alone (default 8 + k).

The engine unit is unchanged: it sees an ordinary slot (``cfg_frames`` = its share,
``cfg_opnd_base`` = the shell's entry 0 and its own entries 1..3, its own request port).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .model import config as _wr_config

MAX_ENGINES = 32  # banks 0x400 + 0x40 k: 32 engines fill 0x400..0xBFF
RTL_MODULES = ("op_eng_dispatch", "op_eng_collect", "op_eng_count", "op_eng_regs")
LL_MODULES = ("op_eng_lldispatch", "op_eng_llcollect", "op_eng_count", "op_eng_regs")
DISPATCH = ("rotation", "least-loaded")
WR_MODULES = ("op_wr_adapter",)
ENG_INFO, ENG_MAGIC = 0x200, 0x204
ENG_MAGIC_VALUE = 0x4F504531  # "OPE1"
ENG_BASE, ENG_STRIDE = 0x400, 0x40
RW_WORDS = 9  # entries 1..3 x (base low, base high, bytes)
# read-only words of an engine's bank (word index within it): 64-bit pairs low first
CNT_WORDS = {"beats": 10, "active": 12, "requests_occ": 14}
DEFAULT_FIRST_PC = 8  # HBM[0:7] stay the shell's (in 0, out 2, resident pools 4..7)
UNIT_PORTS_REQ = ("req_valid", "req_ready", "req_addr", "req_beats", "req_tag",
                  "rsp_valid", "rsp_ready", "rsp_data", "rsp_tag", "rsp_last")
# op_wr_adapter: write bursts not yet acknowledged (0..WR_MAX_PEND), model/config.py WRITE
WR_PEND_W = int(_wr_config.WRITE["WR_PEND_W"])
WR_PORTS = ("wr_valid", "wr_ready", "wr_addr", "wr_beats", "wr_dvalid", "wr_dready",
            "wr_data", "wr_dlast", "wr_pending")
WR_STRB = "wr_dstrb"  # optional on the unit (kernel.WR_OPTIONAL); the adapter always has it


@dataclass
class EngineSpec:
    """One engine array: ``unit`` replicated ``n`` times (a power of two, 1..32) at unit
    index ``slot`` of the kernel; engine k's master on pseudo-channel ``pcs[k]``;
    ``rst_ni``: the unit takes the registered cell reset; ``wr``: it has a write port;
    ``dispatch``: ``rotation`` (frame f to engine f mod n, each engine started once with
    its share) or ``least-loaded`` (each frame to the lowest idle engine, started for that
    frame; every engine must hold the same resident operands)."""

    unit: str
    n: int
    slot: int
    pcs: list[int] = field(default_factory=list)
    rst_ni: bool = False
    wr: bool = False
    wr_dstrb: bool = False  # the unit drives wr_dstrb (else whole beats: tied to all ones)
    dispatch: str = "rotation"
    obuf: int = 256  # least-loaded: output beats buffered per engine (one output frame)
    ibuf: int = 32  # least-loaded: input beats buffered per engine (one input frame)
    # the channels the shell's own masters reach (HBM[0:7] unless --bind moved them):
    # no engine may sit on one of them
    shell: tuple[int, ...] = tuple(range(8))

    def __post_init__(self) -> None:
        if self.dispatch not in DISPATCH:
            raise ValueError(f"engines of {self.unit}: dispatch {self.dispatch!r}, one of "
                             f"{DISPATCH}")
        for what, v in (("obuf", self.obuf), ("ibuf", self.ibuf)):
            if v < 2 or v & (v - 1):
                raise ValueError(f"engines of {self.unit}: {what} = {v}, a power of two")
        if self.dispatch == "least-loaded" and self.wr:
            raise ValueError(f"engines of {self.unit}: a unit with a write port appends what "
                             "a later frame on the same engine reads; least-loaded dispatch "
                             "puts that frame on any engine: rotation only")
        if not 1 <= self.n <= MAX_ENGINES or self.n & (self.n - 1):
            raise ValueError(f"engines of {self.unit}: n = {self.n}, a power of two 1..32")
        if not self.pcs:
            self.pcs = [DEFAULT_FIRST_PC + k for k in range(self.n)]
        from .memory_plan import DDR_BANKS, DDR_CHANNEL, HBM_CHANNELS, is_ddr

        hbm = [c for c in self.pcs if not is_ddr(c)]  # a DDR bank may serve several engines
        if len(self.pcs) != self.n or len(set(hbm)) != len(hbm):
            raise ValueError(f"engines of {self.unit}: {self.n} distinct pseudo-channels "
                             f"needed, got {self.pcs}")

        if any(not (0 <= c < HBM_CHANNELS or is_ddr(c)) for c in self.pcs):
            ddr = ", ".join(str(DDR_CHANNEL + i) for i in range(DDR_BANKS))
            raise ValueError(f"pseudo-channels are 0..{HBM_CHANNELS - 1} (DDR banks {ddr}), "
                             f"got {self.pcs}")
        if any(c in self.shell and not is_ddr(c) for c in self.pcs):  # a DDR bank is shared
            what = "HBM[0:7]" if self.shell == tuple(range(8)) else f"channels {list(self.shell)}"
            raise ValueError(f"{what} belong to the shell's masters; engines got {self.pcs}")
        if self.dispatch == "least-loaded" and self.n > 16:
            raise ValueError(f"engines of {self.unit}: least-loaded dispatch up to 16 engines")

    @property
    def masters(self) -> list[str]:
        return [f"e{k}" for k in range(self.n)]

    @property
    def modules(self) -> tuple[str, ...]:
        """The engine modules the kernel's sources take for this array."""
        return LL_MODULES if self.dispatch == "least-loaded" else RTL_MODULES

    def to_json(self) -> dict[str, Any]:
        out = {"unit": self.unit, "n": self.n, "slot": self.slot, "pcs": list(self.pcs),
               "wr": self.wr}
        if self.wr_dstrb:  # a build without strobes records as before
            out["wr_dstrb"] = True
        if self.dispatch != "rotation":  # a rotation build's record is as before
            out["dispatch"] = self.dispatch
            out["obuf"], out["ibuf"] = self.obuf, self.ibuf
        return out


def spec_for(units: list[str], engines: dict[str, Any] | None, rst_ni_units: Any = (),
             wr_units: Any = (), strb_units: Any = ()) -> EngineSpec | None:
    """The :class:`EngineSpec` of ``engines`` (``{unit: n}`` or ``{unit: {"n", "pcs"}}``,
    one unit), or None."""
    if not engines:
        return None
    if len(engines) != 1:
        raise ValueError("one engine array per kernel (one replicated unit)")
    (unit, how), = engines.items()
    if unit not in units:
        raise ValueError(f"engines: {unit} is not among the kernel's units {units}")
    if units.index(unit) == 0:
        raise ValueError("unit 0 is the baseline; it cannot be an engine array")
    n, pcs = (how, []) if isinstance(how, int) else (int(how["n"]), list(how.get("pcs") or []))
    dispatch = "rotation" if isinstance(how, int) else str(how.get("dispatch") or "rotation")
    obuf = 256 if isinstance(how, int) else int(how.get("obuf") or 256)
    ibuf = 32 if isinstance(how, int) else int(how.get("ibuf") or 32)
    shell = tuple(range(8)) if isinstance(how, int) or not how.get("shell") else \
        tuple(int(c) for c in how["shell"])
    return EngineSpec(unit=unit, n=n, slot=units.index(unit), pcs=pcs,
                      rst_ni=unit in set(rst_ni_units), wr=unit in set(wr_units),
                      wr_dstrb=unit in set(strb_units), dispatch=dispatch, obuf=obuf,
                      ibuf=ibuf, shell=shell)


def frame_counts(frames: int, n: int) -> list[int]:
    """Engine k's share of a call's ``frames`` (rotation: frame f to engine f mod n)."""
    return [frames // n + (1 if k < frames % n else 0) for k in range(n)]


def engine_of(frame: int, n: int) -> int:
    return frame % n


def dispatch(frames: list[Any], n: int) -> list[list[Any]]:
    """Golden of ``op_eng_dispatch``: the frames each engine receives, in order."""
    return [frames[k::n] for k in range(n)]


def collect(per_engine: list[list[Any]]) -> list[Any]:
    """Golden of ``op_eng_collect``: output frames back in input order."""
    n = len(per_engine)
    total = sum(len(e) for e in per_engine)
    return [per_engine[f % n][f // n] for f in range(total)]


def dispatch_least_loaded(costs: list[int], n: int, handout: int = 2) -> list[int]:
    """Golden of ``op_eng_lldispatch`` at the level of frames: the engine of each frame
    when frame f takes ``costs[f]`` cycles on an engine and each engine holds one frame
    at a time; frames are handed out in input order, each to the lowest idle engine, the
    next one ``handout`` cycles after the previous (its choice and its start). Engine
    timings in the RTL differ from ``costs`` (memory, the input stream), so the RTL's
    assignment is checked by its outcome (every frame bit-exact, in order), and this model
    by the balance it predicts."""
    free = [0] * n  # cycle each engine is next idle
    t, out = 0, []
    for c in costs:
        k = min(range(n), key=lambda j: (max(free[j], t), j))
        t = max(free[k], t)
        out.append(k)
        free[k] = t + handout + int(c)
        t += handout
    return out


def collect_ordered(per_engine: list[list[Any]], order: list[int]) -> list[Any]:
    """Golden of ``op_eng_llcollect``: output frame f is the next frame of engine
    ``order[f]`` (the order queue)."""
    taken = [0] * len(per_engine)
    out = []
    for k in order:
        out.append(per_engine[k][taken[k]])
        taken[k] += 1
    return out


def table_offset(engine: int, entry: int) -> int:
    """Byte offset of engine ``engine``'s operand entry ``entry`` (1..3) base, low word;
    the high word follows, then the bytes word."""
    if not 1 <= entry <= 3:
        raise ValueError("engine operand entries are 1..3 (entry 0 is the shell's stream)")
    return ENG_BASE + ENG_STRIDE * engine + 12 * (entry - 1)


def table_registers(tables: list[list[tuple[int, int]]]) -> dict[int, int]:
    """Register writes for per-engine operand tables: ``tables[k]`` lists engine k's
    entries 1.. as ``(base, bytes)``."""
    regs: dict[int, int] = {}
    for k, entries in enumerate(tables):
        for j, (base, nbytes) in enumerate(entries, start=1):
            off = table_offset(k, j)
            regs[off] = base & 0xFFFFFFFF
            regs[off + 4] = base >> 32
            regs[off + 8] = nbytes
    return regs


def counter_reads(n: int) -> list[tuple[str, int]]:
    """``(name, offset)`` of the 64-bit reads that return every engine's counters."""
    out = []
    for k in range(n):
        base = ENG_BASE + ENG_STRIDE * k
        out += [(f"e{k}_beats", base + 4 * CNT_WORDS["beats"]),
                (f"e{k}_active", base + 4 * CNT_WORDS["active"]),
                (f"e{k}_requests_occ", base + 4 * CNT_WORDS["requests_occ"])]
    return out


def decode_counters(raw: dict[str, int], n: int) -> list[dict[str, int]]:
    """Per-engine counters from :func:`counter_reads`' values. ``res_requests`` (32 bits)
    and ``wr_acks`` (16 bits) saturate in the RTL (op_eng_count): all ones means that many
    or more, not an exact count. Read once the call is over (STATUS not busy): each 64-bit
    word is two 32-bit reads with no latch between them."""
    out = []
    for k in range(n):
        ro = int(raw[f"e{k}_requests_occ"])
        out.append({"res_beats_delivered": int(raw[f"e{k}_beats"]),
                    "res_active_cycles": int(raw[f"e{k}_active"]),
                    "res_requests": ro & 0xFFFFFFFF, "res_occ_max": (ro >> 32) & 0xFFFF,
                    "wr_acks": (ro >> 48) & 0xFFFF})
    return out


def engine_counters(raw: dict[str, int], n: int) -> list[dict[str, Any]]:
    """Per-engine counters (:func:`decode_counters`) with beats per active cycle, from a
    call's raw counter words (``e<k>_beats`` ...): what ``Session.counters()["engines"]``
    holds on every backend."""
    per: list[dict[str, Any]] = list(decode_counters(raw, n))
    for e in per:
        e["beats_per_active_cycle"] = (round(e["res_beats_delivered"] / e["res_active_cycles"],
                                             4) if e["res_active_cycles"] else None)
    return per


class RegisterBank:
    """Golden of ``op_eng_regs``: what a write stores and what a read returns."""

    def __init__(self, n: int, unit_idx: int, wr: bool = False) -> None:
        self.n, self.unit_idx, self.wr = n, unit_idx, wr
        self.words = [[0] * RW_WORDS for _ in range(n)]

    def write(self, off: int, value: int) -> None:
        k, w = divmod(off - ENG_BASE, ENG_STRIDE)
        if ENG_BASE <= off < ENG_BASE + ENG_STRIDE * MAX_ENGINES and k < self.n \
                and w // 4 < RW_WORDS and off % 4 == 0:
            self.words[k][w // 4] = value & 0xFFFFFFFF

    def read(self, off: int, counters: list[dict[str, int]] | None = None) -> int:
        if off == ENG_INFO:
            return self.n | (self.unit_idx << 8) | (int(self.wr) << 16)
        if off == ENG_MAGIC:
            return ENG_MAGIC_VALUE
        k, w = divmod(off - ENG_BASE, ENG_STRIDE)
        if not (ENG_BASE <= off < ENG_BASE + ENG_STRIDE * MAX_ENGINES and k < self.n):
            return 0
        w //= 4
        if w < RW_WORDS:
            return self.words[k][w]
        c = (counters or [{}] * self.n)[k]
        vals = {10: c.get("res_beats_delivered", 0), 12: c.get("res_active_cycles", 0)}
        if w in (10, 11, 12, 13):
            v = vals[w & ~1]
            return (v >> 32) & 0xFFFFFFFF if w & 1 else v & 0xFFFFFFFF
        if w == 14:
            return c.get("res_requests", 0) & 0xFFFFFFFF
        if w == 15:
            return (c.get("res_occ_max", 0) & 0xFFFF) | ((c.get("wr_acks", 0) & 0xFFFF) << 16)
        return 0


def count(cycles: list[dict[str, int]]) -> dict[str, int]:
    """Golden of ``op_eng_count`` over a call's cycles (``run``, ``req_fire``,
    ``rsp_fire``, ``b_fire``, ``occupancy``, ``arvalid``, ``rvalid`` per cycle; the
    first cycle is the start): requests, beats, active cycles (op_active counts a cycle
    one cycle late), occupancy maximum, while ``run``; write acknowledgements from the
    start on, run or not (the last may come after the done). Requests and
    acknowledgements saturate (32 and 16 bits)."""
    req = beats = acks = occ = act = 0
    prev = False
    for c in cycles[1:]:
        run = bool(c.get("run"))
        req = min(req + (run and bool(c.get("req_fire"))), 0xFFFFFFFF)  # saturating
        beats += run and bool(c.get("rsp_fire"))
        # every acknowledgement from the start on: the call's last ones may come after its
        # done (STATUS stays busy until then, kernel.py wr_idle)
        acks = min(acks + bool(c.get("b_fire")), 0xFFFF)
        if run:
            occ = max(occ, int(c.get("occupancy", 0)))
        act += prev
        prev = run and (c.get("occupancy", 0) != 0 or bool(c.get("arvalid"))
                        or bool(c.get("rvalid")))
    return {"res_requests": req, "res_beats_delivered": beats, "res_active_cycles": act,
            "res_occ_max": occ, "wr_acks": acks}


# ── generated RTL ──────────────────────────────────────────────────────────────────────


def _unit_wr(spec: EngineSpec) -> tuple[str, ...]:
    """The write-port nets the engine unit has."""
    return (*WR_PORTS, WR_STRB) if spec.wr_dstrb else WR_PORTS


def array_name(top: str) -> str:
    return f"{top}_eng"


def _eng_port_rows(spec: EngineSpec) -> list[str]:
    rows = []
    for k in range(spec.n):
        e = f"e{k}_"
        rows += [f"output logic                   {e}req_valid",
                 f"input  logic                   {e}req_ready",
                 f"output logic [ `MP_ADDR_W-1:0] {e}req_addr",
                 f"output logic [`MP_BEATS_W-1:0] {e}req_beats",
                 f"output logic [  `MP_TAG_W-1:0] {e}req_tag",
                 f"input  logic                   {e}rsp_valid",
                 f"output logic                   {e}rsp_ready",
                 f"input  logic [ `MP_BEAT_W-1:0] {e}rsp_data",
                 f"input  logic [  `MP_TAG_W-1:0] {e}rsp_tag",
                 f"input  logic                   {e}rsp_last"]
        if spec.wr:
            rows += [f"output logic                   {e}wr_valid",
                     f"input  logic                   {e}wr_ready",
                     f"output logic [ `MP_ADDR_W-1:0] {e}wr_addr",
                     f"output logic [`MP_BEATS_W-1:0] {e}wr_beats",
                     f"output logic                   {e}wr_dvalid",
                     f"input  logic                   {e}wr_dready",
                     f"output logic [ `MP_BEAT_W-1:0] {e}wr_data",
                     f"output logic                   {e}wr_dlast",
                     f"input  logic [{WR_PEND_W - 1}:0] {e}wr_pending"]
            if spec.wr_dstrb:
                rows.append(f"output logic [`MP_BEAT_BYTES-1:0] {e}wr_dstrb")
    return rows


def generate_array(top: str, spec: EngineSpec) -> str:
    """The wrapper ``<top>_eng``: ``spec.n`` instances of ``spec.unit`` behind the
    dispatcher and the collector, in the slot interface (its own request port idle) plus
    one request/response port per engine (and a write port with ``spec.wr``)."""
    n, u = spec.n, spec.unit
    name = array_name(top)
    ll = spec.dispatch == "least-loaded"
    ports = ["input  logic clk", "input  logic rst_n", "input  logic rst_ni",
             "input  logic start", "output logic done",
             "input  logic [`MP_CFG_W-1:0] cfg_user",
             "input  logic [`OP_FRAMES_W-1:0] cfg_frames",
             "input  logic [`OP_N_OPND*`MP_ADDR_W-1:0] cfg_opnd_base",
             "input  logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] cfg_opnd_bytes",
             f"input  logic [{n}*3*`MP_ADDR_W-1:0] e_opnd_base",
             f"input  logic [{n}*3*`OP_OPND_BYTES_W-1:0] e_opnd_bytes",
             "input  logic in_valid", "output logic in_ready",
             "input  logic [`MP_BEAT_W-1:0] in_data", "input  logic in_last",
             "output logic req_valid", "input  logic req_ready",
             "output logic [`MP_ADDR_W-1:0] req_addr",
             "output logic [`MP_BEATS_W-1:0] req_beats",
             "output logic [`MP_TAG_W-1:0] req_tag",
             "input  logic rsp_valid", "output logic rsp_ready",
             "input  logic [`MP_BEAT_W-1:0] rsp_data", "input  logic [`MP_TAG_W-1:0] rsp_tag",
             "input  logic rsp_last",
             "output logic out_valid", "input  logic out_ready",
             "output logic [`MP_OUT_W-1:0] out_data", "output logic out_last",
             *_eng_port_rows(spec)]
    insts = []
    for k in range(n):
        e = f"e{k}_"
        conns = ["      .clk", "      .rst_n"]
        if spec.rst_ni:
            conns.append("      .rst_ni")
        conns += ["      .start" if not ll else f"      .start(u_start[{k}])",
                  f"      .done(u_done[{k}])", "      .cfg_user",
                  f"      .cfg_frames(u_frames[`OP_FRAMES_W*{k}+:`OP_FRAMES_W])",
                  f"      .cfg_opnd_base(u_base[{k}])", f"      .cfg_opnd_bytes(u_bytes[{k}])",
                  f"      .in_valid(u_in_valid[{k}])", f"      .in_ready(u_in_ready[{k}])",
                  f"      .in_data(u_in_data[`MP_BEAT_W*{k}+:`MP_BEAT_W])",
                  f"      .in_last(u_in_last[{k}])"]
        conns += [f"      .{s}({e}{s})" for s in UNIT_PORTS_REQ]
        if spec.wr:
            conns += [f"      .{s}({e}{s})" for s in _unit_wr(spec)]
        conns += [f"      .out_valid(u_out_valid[{k}])", f"      .out_ready(u_out_ready[{k}])",
                  f"      .out_data(u_out_data[`MP_OUT_W*{k}+:`MP_OUT_W])",
                  f"      .out_last(u_out_last[{k}])"]
        insts.append(f"  {u} u_e{k} (\n" + ",\n".join(conns) + "\n  );\n")
    tables = "\n".join(
        f"  assign u_base[{k}] = {{e_opnd_base[`MP_ADDR_W*{3 * k}+:3*`MP_ADDR_W], "
        f"cfg_opnd_base[0+:`MP_ADDR_W]}};\n"
        f"  assign u_bytes[{k}] = {{e_opnd_bytes[`OP_OPND_BYTES_W*{3 * k}+:3*`OP_OPND_BYTES_W], "
        f"cfg_opnd_bytes[0+:`OP_OPND_BYTES_W]}};" for k in range(n))
    body = ",\n".join(f"    {r}" for r in ports)
    if ll:
        head = ("//             call's frames go to the lowest idle engine, started for each "
                "frame\n//             (op_eng_lldispatch), output frames come back in input "
                "order\n//             (op_eng_llcollect, by the order queue). Engine k gets "
                "its frames,")
        golden = "engines.py::dispatch_least_loaded, engines.py::collect_ordered"
        latency = "op_eng_lldispatch and op_eng_llcollect"
    else:
        latency = "op_eng_dispatch and op_eng_collect"
        head = (f"//             call's frames go to engine f mod {n} (op_eng_dispatch), "
                "output frames come\n//             back in input order (op_eng_collect). "
                "Engine k gets its share of the frames,")
        golden = "engines.py::dispatch, engines.py::collect"
    return f"""// GENERATED by agentsparse.harness.operator.engines; never edit by hand.
// Module:     {name}
// Function:   Engine array: {n} instances of {u} behind one slot of the unit select; the
{head}
//             the shell's operand entry 0 and its own entries 1..3, and its own request
//             port (e<k>_req/rsp, an AXI master of its own in the kernel top); the slot's
//             own request port stays idle.
// Golden:     {golden} (structural otherwise)
// Latency:    as {latency}, 1 cycle each way
// Interfaces: the operator slot (start, done, cfg_*, in, req/rsp, out); e_opnd_base,
//             e_opnd_bytes (op_eng_regs); e<k>_req/rsp per engine;
//             cell reset [level]: rst_ni (registered, active low)
// Parameters: literal engine count
`include "mp_params.svh"
`include "op_params.svh"

module {name} (
{body}
);

  localparam int unsigned N_ENG = {n};

  logic [N_ENG-1:0] u_done, u_in_valid, u_in_ready, u_in_last, u_out_valid, u_out_ready;
  logic [N_ENG-1:0] u_out_last;
  logic [N_ENG*`OP_FRAMES_W-1:0] u_frames;
  logic [N_ENG*`MP_BEAT_W-1:0] u_in_data;
  logic [N_ENG*`MP_OUT_W-1:0] u_out_data;
  logic [N_ENG-1:0][`OP_N_OPND*`MP_ADDR_W-1:0] u_base;
  logic [N_ENG-1:0][`OP_N_OPND*`OP_OPND_BYTES_W-1:0] u_bytes;

  if (`OP_N_OPND != 4) begin : gen_check
    $error("{name}: engine operand tables hold entries 1..3 (N_OPND = 4)");
  end

  assign req_valid = 1'b0;  // the engines read through their own ports
  assign req_addr  = '0;
  assign req_beats = '0;
  assign req_tag   = '0;
  assign rsp_ready = 1'b1;

{tables}

{_ll_blocks("".join(insts), spec) if ll else _rotation_blocks("".join(insts))}  logic unused;
  assign unused = &{{1'b0, req_ready, rsp_valid, rsp_data, rsp_tag, rsp_last,
                    cfg_opnd_base[`OP_N_OPND*`MP_ADDR_W-1:`MP_ADDR_W],
                    cfg_opnd_bytes[`OP_N_OPND*`OP_OPND_BYTES_W-1:`OP_OPND_BYTES_W]}};

endmodule : {name}
"""


def _rotation_blocks(insts: str) -> str:
    """The wrapper's dispatch, engines and collection in rotation (as every build before
    the least-loaded option: these files are unchanged)."""
    return ("""  op_eng_dispatch #(
      .N_ENG(N_ENG)
  ) u_dispatch (
      .clk,
      .rst_n,
      .rst_ni,
      .start,
      .frames(cfg_frames),
      .e_frames(u_frames),
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .e_valid(u_in_valid),
      .e_ready(u_in_ready),
      .e_data(u_in_data),
      .e_last(u_in_last)
  );

""" + insts + """
  op_eng_collect #(
      .N_ENG(N_ENG)
  ) u_collect (
      .clk,
      .rst_n,
      .rst_ni,
      .start,
      .e_done(u_done),
      .done,
      .e_valid(u_out_valid),
      .e_ready(u_out_ready),
      .e_data(u_out_data),
      .e_last(u_out_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

""")


def _ll_blocks(insts: str, spec: EngineSpec) -> str:
    """The wrapper's least-loaded dispatch, engines (each started per frame, a count of
    one) and the collection by the order queue."""
    return ("""  logic [N_ENG-1:0] u_start;
  logic ll_idle, ord_valid, ord_ready;
  logic [((N_ENG > 1) ? $clog2(N_ENG) : 1)-1:0] ord_id;

  for (genvar k = 0; k < N_ENG; k++) begin : gen_count
    assign u_frames[`OP_FRAMES_W*k+:`OP_FRAMES_W] = `OP_FRAMES_W'(1);  // one frame a start
  end

  op_eng_lldispatch #(
      .N_ENG(N_ENG),
      .IBUF(""" + str(spec.ibuf) + """)
  ) u_dispatch (
      .clk,
      .rst_n,
      .rst_ni,
      .start,
      .frames(cfg_frames),
      .e_start(u_start),
      .e_done(u_done),
      .idle(ll_idle),
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .e_valid(u_in_valid),
      .e_ready(u_in_ready),
      .e_data(u_in_data),
      .e_last(u_in_last),
      .ord_valid,
      .ord_ready,
      .ord_id
  );

""" + insts + """
  op_eng_llcollect #(
      .N_ENG(N_ENG),
      .OBUF(""" + str(spec.obuf) + """)
  ) u_collect (
      .clk,
      .rst_n,
      .rst_ni,
      .start,
      .idle(ll_idle),
      .done,
      .ord_valid,
      .ord_ready,
      .ord_id,
      .e_valid(u_out_valid),
      .e_ready(u_out_ready),
      .e_data(u_out_data),
      .e_last(u_out_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

""")


def top_ports(spec: EngineSpec) -> list[str]:
    """AXI master names (``m_axi_<name>``) the engines add to the kernel top."""
    return spec.masters


SR_MODULES = ("op_eng_sr_gate",)  # an engine array with soft reset: one gate per engine
WR_SR_MODULES = ("op_wr_sr_gate",)  # ... and one per engine write port
GATED = ("req_valid", "req_ready", "req_addr", "req_beats", "req_tag", "rsp_valid",
         "rsp_ready")  # the adapter-side nets a gate sits on (e<k>_g_<name>)


def top_block(top: str, spec: EngineSpec, sliced: dict[str, Any], soft_reset: bool = False
              ) -> str:
    """The kernel top's engine section: op_eng_regs on the AXI-Lite bus, per engine its
    request nets, its read adapter (and write adapter) on m_axi_e<k> and its counters.
    ``soft_reset``: an ``op_eng_sr_gate`` between each engine and its adapter (the engines
    sit in op_soft_reset's unit reset; their ports quiet before the call ends)."""
    n = spec.n
    lines = [f"  // engine array of {n} x {spec.unit} (unit {spec.slot}): engines.py",
             f"  logic [{n}*3*`MP_ADDR_W-1:0] e_opnd_base;",
             f"  logic [{n}*3*`OP_OPND_BYTES_W-1:0] e_opnd_bytes;",
             f"  logic [{n}*32-1:0] e_requests;",
             f"  logic [{n}*`MP_CNT_W-1:0] e_beats, e_active;",
             f"  logic [{n}*16-1:0] e_occ_max, e_wr_acks;",
             "  logic [`MP_AXIL_DATA_W-1:0] csr_rdata, eng_rdata;", ""]
    for k in range(n):
        e = f"e{k}_"
        lines += [f"  logic {e}req_valid, {e}req_ready, {e}rsp_valid, {e}rsp_ready, {e}rsp_last;",
                  f"  logic [`MP_ADDR_W-1:0] {e}req_addr;",
                  f"  logic [`MP_BEATS_W-1:0] {e}req_beats;",
                  f"  logic [`MP_TAG_W-1:0] {e}req_tag, {e}rsp_tag;",
                  f"  logic [`MP_BEAT_W-1:0] {e}rsp_data;",
                  f"  logic [`MP_OCC_W-1:0] {e}occ;"]
        if soft_reset:
            lines += [f"  logic {e}g_req_valid, {e}g_req_ready, {e}g_rsp_valid, {e}g_rsp_ready, "
                      f"{e}quiet;",
                      f"  logic [`MP_ADDR_W-1:0] {e}g_req_addr;",
                      f"  logic [`MP_BEATS_W-1:0] {e}g_req_beats;",
                      f"  logic [`MP_TAG_W-1:0] {e}g_req_tag;"]
        if spec.wr:
            lines += [f"  logic {e}wr_valid, {e}wr_ready, {e}wr_dvalid, {e}wr_dready, {e}wr_dlast;",
                      f"  logic [`MP_ADDR_W-1:0] {e}wr_addr;",
                      f"  logic [`MP_BEATS_W-1:0] {e}wr_beats;",
                      f"  logic [`MP_BEAT_W-1:0] {e}wr_data;",
                      f"  logic [`MP_BEAT_BYTES-1:0] {e}wr_dstrb;",
                      f"  logic [{WR_PEND_W - 1}:0] {e}wr_pending;"]
            if not spec.wr_dstrb:
                lines.append(f"  assign {e}wr_dstrb = '1;  // the engine writes whole beats")
            if soft_reset:  # the adapter side of the engine's op_wr_sr_gate
                lines += [f"  logic {e}gw_valid, {e}gw_ready, {e}gw_dvalid, {e}gw_dready, "
                          f"{e}gw_dlast, {e}wquiet;",
                          f"  logic [`MP_ADDR_W-1:0] {e}gw_addr;",
                          f"  logic [`MP_BEATS_W-1:0] {e}gw_beats;",
                          f"  logic [`MP_BEAT_W-1:0] {e}gw_data;",
                          f"  logic [`MP_BEAT_BYTES-1:0] {e}gw_dstrb;"]
    if spec.wr:  # the slot busy until every engine's writes are acknowledged (kernel.py)
        lines += ["  assign wr_idle = &{" + ", ".join(
            f"e{k}_wr_pending == '0" for k in range(n)) + "};"]
    lines += ["", "  assign s_axi_control_rdata = csr_rdata | eng_rdata;", "",
              "  op_eng_regs #(", f"      .N_ENG({n}),", f"      .UNIT_IDX({spec.slot}),",
              f"      .WR_PORT(1'b{int(spec.wr)})", "  ) u_eng_regs (", "      .clk,",
              "      .rst_n,"]
    for s in ("awvalid", "awready", "awaddr", "wvalid", "wready", "wdata", "bvalid", "bready",
              "arvalid", "arready", "araddr"):
        lines.append(f"      .s_{s}(s_axi_control_{s}),")
    lines += ["      .rdata(eng_rdata),", "      .e_opnd_base,", "      .e_opnd_bytes,",
              "      .e_requests,", "      .e_beats,", "      .e_active,", "      .e_occ_max,",
              "      .e_wr_acks", "  );", ""]
    if soft_reset:
        lines += ["  logic eng_quiet;  // every engine's port quiet (op_soft_reset's feed_idle)",
                  "  assign eng_quiet = &{" + ", ".join(
                      f"e{k}_quiet" + (f", e{k}_wquiet" if spec.wr else "") for k in range(n))
                  + "};",
                  ""]
    for k in range(n):
        e, m = f"e{k}_", f"m_axi_e{k}_"
        g = f"e{k}_g_" if soft_reset else e  # the adapter side of the request port
        if soft_reset:
            gc = ["      .clk", "      .rst_n", "      .hold(!unit_rst_n)"]
            gc += [f"      .u_{s}({e}{s})" for s in ("req_valid", "req_ready", "req_addr",
                                                     "req_beats", "req_tag")]
            gc += [f"      .{s}({g}{s})" for s in ("req_valid", "req_ready", "req_addr",
                                                   "req_beats", "req_tag", "rsp_valid",
                                                   "rsp_ready")]
            gc += [f"      .u_rsp_valid({e}rsp_valid)", f"      .u_rsp_ready({e}rsp_ready)",
                   f"      .occupancy({e}occ)", f"      .arvalid({m}arvalid)",
                   f"      .quiet({e}quiet)"]
            lines += [f"  op_eng_sr_gate u_e{k}_gate (", ",\n".join(gc), "  );", ""]
        conns = ["      .clk", "      .rst_n"]
        conns += [f"      .{s}({(g if s in GATED else e)}{s})" for s in UNIT_PORTS_REQ]
        conns += [f"      .m_{s}({m}{s})" for s in ("arvalid", "arready", "araddr", "arlen",
                                                     "arid", "arsize", "arburst", "rvalid",
                                                     "rready", "rdata", "rid", "rlast")]
        conns.append(f"      .occupancy({e}occ)")
        lines += [f"  mp_rd_adapter u_e{k}_rd (", ",\n".join(conns), "  );", ""]
        if spec.wr:
            wg = {s: f"{e}gw_{s[3:]}" for s in (*WR_PORTS, WR_STRB) if s != "wr_pending"}
            if soft_reset:  # the engine's write port legal in a soft reset
                gc = ["      .clk", "      .rst_n", "      .hold(!unit_rst_n)"]
                gc += [f"      .u_{s}({e}{s})" for s in wg] + [f"      .{s}({wg[s]})" for s in wg]
                gc += [f"      .wr_pending({e}wr_pending)", f"      .quiet({e}wquiet)"]
                lines += [f"  op_wr_sr_gate u_e{k}_wr_gate (", ",\n".join(gc), "  );", ""]
            wc = ["      .clk", "      .rst_n"]
            wc += [f"      .{s}({wg[s] if soft_reset and s in wg else e + s})"
                   for s in (*WR_PORTS, WR_STRB)]
            wc += [f"      .m_{s}({m}{s})" for s in ("awvalid", "awready", "awaddr", "awlen",
                                                     "awsize", "awburst", "wvalid",
                                                     "wready", "wdata", "wstrb", "wlast",
                                                     "bvalid", "bready")]
            lines += [f"  op_wr_adapter u_e{k}_wr (", ",\n".join(wc), "  );", ""]
        b_fire = f"{m}bvalid && {m}bready" if spec.wr else "1'b0"
        lines += [f"  op_eng_count u_e{k}_count (", "      .clk,", "      .rst_n,",
                  "      .start,", "      .run,",
                  f"      .req_fire({g}req_valid && {g}req_ready),",
                  # beats the engine took: a soft reset's dropped beats are not counted
                  f"      .rsp_fire({e}rsp_valid && {e}rsp_ready),",
                  f"      .b_fire({b_fire}),", f"      .occupancy({e}occ),",
                  f"      .arvalid({m}arvalid),", f"      .rvalid({m}rvalid),",
                  f"      .requests(e_requests[32*{k}+:32]),",
                  f"      .beats(e_beats[`MP_CNT_W*{k}+:`MP_CNT_W]),",
                  f"      .active(e_active[`MP_CNT_W*{k}+:`MP_CNT_W]),",
                  f"      .occ_max(e_occ_max[16*{k}+:16]),",
                  f"      .wr_acks(e_wr_acks[16*{k}+:16])", "  );", ""]
    return "\n".join(lines) + "\n"


def tie_offs(spec: EngineSpec) -> str:
    lines = []
    for k in range(spec.n):
        m = f"m_axi_e{k}_"
        if not spec.wr:
            lines += [f"  assign {m}awvalid = 1'b0;", f"  assign {m}awaddr = '0;",
                      f"  assign {m}awlen = '0;", f"  assign {m}awsize = '0;",
                      f"  assign {m}awburst = '0;", f"  assign {m}wvalid = 1'b0;",
                      f"  assign {m}wdata = '0;", f"  assign {m}wstrb = '0;",
                      f"  assign {m}wlast = 1'b0;", f"  assign {m}bready = 1'b1;"]
        lines.append(f"  assign {m}awid = '0;")
    return "\n".join(lines)


def unused_inputs(spec: EngineSpec) -> list[str]:
    out = []
    for k in range(spec.n):
        m = f"m_axi_e{k}_"
        out += [f"{m}awready", f"{m}wready", f"{m}bvalid"] if not spec.wr else []
    return out


def array_instance(k: int, top: str, spec: EngineSpec, sliced: dict[str, Any],
                   ports: tuple[str, ...], soft_reset: bool = False) -> str:
    """The wrapper's instance at unit index ``k`` of the kernel top (``soft_reset``: held
    in op_soft_reset's unit reset, as a plain slot's unit)."""
    conns = []
    for port in ports:
        if port in sliced:
            w = sliced[port]
            sig = f"u_{port}[{k}]" if w == 1 else f"u_{port}[{w}*{k}+:{w}]"
        elif port == "rst_n" and soft_reset:
            sig = "unit_rst_n"
        else:
            sig = port
        conns.append(f"      .{port}({sig})")
        if port == "rst_n":
            conns.append(f"      .rst_ni({'unit_rst_ni' if soft_reset else 'rst_ni'})")
    conns += ["      .e_opnd_base", "      .e_opnd_bytes"]
    for j in range(spec.n):
        e = f"e{j}_"
        conns += [f"      .{e}{s}" for s in UNIT_PORTS_REQ]
        if spec.wr:
            conns += [f"      .{e}{s}" for s in _unit_wr(spec)]
    return f"  {array_name(top)} u_unit{k} (\n" + ",\n".join(conns) + "\n  );\n"


def check_image_channels(spec: EngineSpec, addresses: list[list[int]],
                         pc_bytes: int | None = None) -> list[str]:
    """Warnings for engine images outside their engine's pseudo-channel (``addresses[k]``:
    the bases of engine k's resident operands, card addresses; PC c spans
    ``[c * pc_bytes, (c + 1) * pc_bytes)``, ``pc_bytes`` by default the card's
    pseudo-channel, ``memory_plan.HBM_PC_BYTES``)."""
    from .memory_plan import HBM_PC_BYTES, name_of, outside, sim_channel

    card = pc_bytes is None or pc_bytes == HBM_PC_BYTES
    out = []
    for k, bases in enumerate(addresses):
        for b in bases:
            c = sim_channel(b) if card else b // (pc_bytes or HBM_PC_BYTES)
            if b and c != spec.pcs[k]:
                where = (outside(b) if card else None) or f"on channel {c}"
                out.append(f"engine {k}: operand at {b:#x} is {where}, its master "
                           f"reaches {name_of(spec.pcs[k])} only")
    return out


def per_engine_golden(golden: Any, frames: np.ndarray, images: list[Any], n: int,
                      **params: Any) -> np.ndarray:
    """The call's expected output: engine k's frames (k, k + n, ...) through the golden
    function in their order against engine k's operands (``images[k]``, signature
    order), the outputs back in frame order. One golden call per engine, so a unit with
    state across frames (a write port: an append a later frame reads) is modelled."""
    frames = np.asarray(frames)
    nf = len(frames)
    if nf == 0:
        return np.zeros((0,))
    outs = [np.asarray(golden(frames[k::n], *images[k], **params)) if k < nf else None
            for k in range(n)]
    return np.stack([outs[f % n][f // n] for f in range(nf)])
