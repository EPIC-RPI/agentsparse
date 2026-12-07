"""Memories in the ASAP7 flows: the harness library RAM ``asp_ram_sdp`` as a black-box
macro, or as flops with its area reported separately.

The interface is the one ``harness/lib/rtl/asp_ram_sdp.sv`` defines (harness.md):
parameters ``AW`` (address bits, ``2**AW`` words) and ``DW`` (data bits), ports ``clk``,
``wr_en``, ``wr_addr``, ``wr_data``, ``rd_addr``, ``rd_data``; registered read (one cycle),
reads every cycle, no read enable. ``find_memories`` elaborates the design with yosys and
lists every ``asp_ram_sdp`` instance with its shape, and every ``asp_fifo`` instance.

``macro`` mode generates one FakeRAM2.0 dual-port macro (LEF, Liberty, behavioural
Verilog) per distinct RAM shape, and a replacement ``asp_ram_sdp`` that instantiates the
macro of its shape: port A writes, port B reads. Like the library RAM the macro reads
every cycle with a registered output. Its Liberty is characterized at 0.70 V only, so at
the SS corner its timing and power are the nominal ones; FakeRAM numbers are a
generator's, not a foundry's.

``asp_fifo`` always stays flops: it reads its array combinationally at the read pointer
(first word fall-through), which a registered-read macro cannot implement.

``flops`` mode synthesizes every memory as written (a flop array). In both modes each
flop-array shape (RAMs in ``flops`` mode, FIFOs always) is also synthesized alone by the
same ORFS synthesis at the same corner, so its pre-layout area can be reported next to
the unit's even though the flattened, routed netlist no longer separates it.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..hwtools import launch
from ..hwtools.site import subprocess_env
from ..hwtools.synth import reader_yosys, yosys_reads
from .design import Design

RAM_MODULE = "asp_ram_sdp"
FIFO_MODULE = "asp_fifo"
# The fixed asp_ram_sdp interface (harness.md); checked against the elaborated module.
RAM_PORTS = ("clk", "wr_en", "wr_addr", "wr_data", "rd_addr", "rd_data")
RAM_PARAMS = ("AW", "DW")
MODES = ("macro", "flops", "stub")
MAX_MACRO_AW = 16
MAX_MACRO_BITS = 1 << 22

# FakeRAM2.0 process description for ASAP7: the generator's 7 nm dual-port example
# values (pins on M4, 48 nm track pitch), unchanged.
FAKERAM_PROCESS: dict[str, Any] = {
    "tech_nm": 7, "voltage": 0.7, "metal_prefix": "M", "metal_layer": "M4",
    "pin_width_nm": 24, "pin_pitch_nm": 48, "metal_track_pitch_nm": 48,
    "manufacturing_grid_nm": 1, "contacted_poly_pitch_nm": 54, "column_mux_factor": 1,
    "fin_pitch_nm": 27, "snap_width_nm": 190, "snap_height_nm": 1400,
    "memory_type": "RAM", "port_configuration": "DP",
}


@dataclass(frozen=True)
class RamShape:
    aw: int  # address bits
    dw: int  # data bits

    @property
    def depth(self) -> int:
        return 1 << self.aw

    @property
    def macro(self) -> str:
        return f"asp_sram_{self.depth}x{self.dw}"


@dataclass
class Memories:
    """Memory instances of one design, as elaborated."""

    rams: list[dict[str, Any]] = field(default_factory=list)  # path, aw, dw
    fifos: list[dict[str, Any]] = field(default_factory=list)  # path, params
    ram_ports: list[str] = field(default_factory=list)
    # module (by kind) -> {"params": {...}, "ports": {name: (direction, width)}} per shape
    shapes: dict[str, dict[str, Any]] = field(default_factory=dict)


def _param(value: Any) -> int:
    if isinstance(value, int):
        return value
    text = str(value)
    return int(text, 2) if set(text) <= {"0", "1"} else int(text, 0)


def elaborate(design: Design, yosys: str, *, timeout: int = 600) -> dict[str, Any]:
    """yosys ``hierarchy`` + ``proc`` of the design, as its JSON module dictionary. The
    design is read by ``hwtools.synth.yosys_reads`` (``read_slang``, with the site yosys,
    when it holds a vendored library cell)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "h.json"
        reads = yosys_reads(design.sources, design.top, design.include_dirs, defer=True)
        script = f"{reads}; hierarchy -check -top {design.top}; proc; write_json {out}"
        proc = launch.yosys(["-q", "-p", script], exe=reader_yosys(design.sources, yosys),
                            timeout=timeout, cwd=design.sources[0].parent)
        if proc.returncode != 0 or not out.is_file():
            text = proc.output if proc.ran else proc.why()
            raise RuntimeError(f"yosys elaboration failed:\n{text[-2000:]}")
        return json.loads(out.read_text())["modules"]


def find_memories(design: Design, yosys: str) -> Memories:
    modules = elaborate(design, yosys)

    def kind(name: str, mod: dict[str, Any]) -> str | None:
        base = mod.get("attributes", {}).get("hdlname", name)
        return base if base in (RAM_MODULE, FIFO_MODULE) else None

    mems = Memories()

    def walk(mod: str, prefix: str) -> None:
        for cname, cell in modules[mod]["cells"].items():
            ctype = cell["type"]
            path = f"{prefix}{cname.lstrip(chr(92))}"
            if ctype not in modules:
                continue
            k = kind(ctype, modules[ctype])
            if k is None:
                walk(ctype, f"{path}.")
                continue
            m = modules[ctype]
            pv = {p: _param(v) for p, v in m.get("parameter_default_values", {}).items()}
            ports = {p: (d["direction"], len(d["bits"])) for p, d in m["ports"].items()}
            mems.shapes[ctype] = {"kind": k, "params": pv, "ports": ports}
            if k == RAM_MODULE:
                mems.rams.append({"path": path, "aw": pv.get("AW", 0), "dw": pv.get("DW", 0),
                                  "module": ctype})
                mems.ram_ports = list(m["ports"])
            else:
                mems.fifos.append({"path": path, "params": pv, "module": ctype})

    walk(design.top, "")
    return mems


def check_ports(ports: list[str]) -> None:
    missing = [p for p in RAM_PORTS if p not in ports]
    extra = [p for p in ports if p not in RAM_PORTS]
    if missing or extra:
        raise ValueError(f"{RAM_MODULE} ports {ports} differ from the fixed interface "
                         f"{list(RAM_PORTS)} (missing {missing}, extra {extra})")


def shapes(rams: list[dict[str, Any]]) -> list[RamShape]:
    return sorted({RamShape(r["aw"], r["dw"]) for r in rams}, key=lambda s: (s.aw, s.dw))


# Widest macro generated: a wider RAM is bit-sliced into several macros side by side (same
# address and enable, data split). Measured: FakeRAM2.0 cannot pin out a 2**7 x 256
# dual-port macro (1042 pins against 873 tracks); a 2**7 x 128 one generates.
MAX_SLICE_DW = 128


def slices(shape: RamShape) -> list[tuple[int, int]]:
    """``(lsb, width)`` of each macro of a logical RAM shape, low bits first."""
    n = -(-shape.dw // MAX_SLICE_DW)
    base, extra = divmod(shape.dw, n)
    out, lsb = [], 0
    for k in range(n):
        w = base + (1 if k < extra else 0)
        out.append((lsb, w))
        lsb += w
    return out


def macro_shapes(logical: list[RamShape]) -> list[RamShape]:
    """The physical macro shapes the logical RAM shapes need."""
    return sorted({RamShape(s.aw, w) for s in logical for _, w in slices(s)},
                  key=lambda s: (s.aw, s.dw))


def _fakeram_try(fakeram: Path, shape: RamShape, out_dir: Path, banks: int, cmux: int,
                 extra_um: float) -> tuple[str, tuple[float, float] | None]:
    cfg = dict(FAKERAM_PROCESS, column_mux_factor=cmux)
    sram: dict[str, Any] = {"name": shape.macro, "width": shape.dw, "depth": shape.depth,
                            "banks": banks}
    if extra_um:
        sram["additional_height"] = round(extra_um, 3)
    cfg["srams"] = [sram]
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / f"{shape.macro}.cfg"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    env = {**subprocess_env(), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = launch.python(["-B", str(fakeram / "run.py"), str(cfg_path), "--output_dir",
                          str(out_dir)], cwd=out_dir, timeout=600, env=env)
    lef = out_dir / shape.macro / f"{shape.macro}.lef"
    size = None
    if lef.is_file():
        m = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", lef.read_text())
        size = (float(m.group(1)), float(m.group(2))) if m else None
    return proc.stdout + proc.stderr, size


PIN_TRACKS = 3  # M4 tracks per macro signal pin (measured: 1-2 gave routing DRCs)


def pin_edge_um(shape: RamShape) -> float:
    """Pin-edge height a dual-port macro needs: FakeRAM puts every signal pin of both
    ports (write enable, address, data in, data out, clock) on its left edge."""
    pins = 2 * (2 + shape.aw + 2 * shape.dw)
    return pins * PIN_TRACKS * FAKERAM_PROCESS["metal_track_pitch_nm"] / 1000.0 + 2.0


def _fakeram_fit(fakeram: Path, shape: RamShape, out_dir: Path, banks: int,
                 cmux: int) -> tuple[str, tuple[float, float] | None, float]:
    """One organisation, made tall enough for its pins: FakeRAM packs the pins at whatever
    pitch the bit-cell height allows, down to one track (measured: a 2**6 x 32 macro
    11.2 um tall with 144 pins gave 30 routing DRCs; 21 um tall, 0), and refuses with
    "not enough tracks" below that. Missing height goes in as ``additional_height``."""
    need = pin_edge_um(shape)
    extra = 0.0
    for _ in range(4):
        log, size = _fakeram_try(fakeram, shape, out_dir, banks, cmux, extra)
        short = None
        m = re.search(r"not enough tracks .*num pins: (\d+), available tracks: (\d+)", log)
        if m:
            short = need if extra == 0.0 else need * 0.25
        elif size is not None and size[1] < need - 1e-6:
            short = need - size[1]
        if short is None:
            return log, size, extra
        extra += short + 0.5
    return log, None, extra


MAX_ASPECT = 4.0


def _fakeram_one(fakeram: Path, shape: RamShape, out_dir: Path) -> str:
    """Generate one macro with the bank count and column-mux factor that give the smallest
    area once it is tall enough for its pins, penalising slivers. FakeRAM's default
    organisation is one column of bit cells per word bit, so a deep RAM comes out as a
    sliver (measured: 4096 x 32 is 4.18 x 1327 um), which forces a core over a millimetre
    on a side for a few hundred um2 of logic; a wide organisation of a small RAM, on the
    other hand, needs extra height for its pins and grows tenfold."""
    best: tuple[float, int, int] | None = None
    trial = out_dir / ".trial"
    for banks in (1, 2, 4):
        for cmux in (1, 2, 4, 8, 16):
            if shape.depth % (banks * cmux) or shape.depth // (banks * cmux) < 4:
                continue
            _, size, _ = _fakeram_fit(fakeram, shape, trial, banks, cmux)
            if size is None:
                continue
            # Smallest area, with aspect ratios beyond 4:1 penalised in proportion.
            score = size[0] * size[1] * max(1.0, max(size) / min(size) / MAX_ASPECT)
            if best is None or score < best[0] - 1e-6:
                best = (score, banks, cmux)
    shutil.rmtree(trial, ignore_errors=True)
    if best is None:
        return "no organisation of this shape fits FakeRAM2.0's pin tracks"
    log, _, _ = _fakeram_fit(fakeram, shape, out_dir, best[1], best[2])
    return log


def fit_pins(lef: Path, snap_um: float = 1.4) -> float | None:
    """Grow the macro's SIZE (and its obstructions) to cover all its pins.

    Measured: FakeRAM2.0 spreads pins over multiples of the track pitch and can place the
    last ones past the macro's SIZE (4096 x 128: pins up to 177.2 um on a 166.6 um macro;
    2**6 x 128 with added height: 122.3 on 99.4), which fails global routing (GRT-0039,
    pin outside the die) when the macro sits near the core's top. Returns the new height,
    or None when the pins already fit."""
    text = lef.read_text()
    m = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)\s*;", text)
    if not m:
        raise ValueError(f"{lef}: no SIZE statement")
    w, h = float(m.group(1)), float(m.group(2))
    pins = text.split("\n  OBS", 1)[0]  # pin shapes only, not the obstructions
    tops = [float(t) for t in re.findall(r"RECT\s+\S+\s+\S+\s+\S+\s+([\d.]+)\s*;", pins)]
    need = max(tops, default=0.0) + 2 * FAKERAM_PROCESS["pin_pitch_nm"] / 1000.0
    if need <= h + 1e-6:
        return None
    new_h = round(-(-need // snap_um) * snap_um, 4)
    text = text.replace(m.group(0), f"SIZE {w:.4f} BY {new_h:.4f} ;", 1)
    text = re.sub(rf"(RECT\s+0(?:\.0+)?\s+0(?:\.0+)?\s+{re.escape(m.group(1))}0*\s+)"
                  rf"{re.escape(m.group(2))}0*(\s*;)",
                  lambda mm: f"{mm.group(1)}{new_h:.5f}{mm.group(2)}", text)
    lef.write_text(text)
    return new_h


def generate_macros(fakeram: Path, shape_list: list[RamShape], out_dir: Path) -> dict[str, Any]:
    """Run FakeRAM2.0 (read-only checkout) into ``out_dir``, one shape at a time; return
    LEF and Liberty paths. Shapes already generated with the same settings are kept."""
    for s in shape_list:  # FakeRAM allocates per bit; a wrong shape can take the host down
        if s.aw > MAX_MACRO_AW or s.depth * s.dw > MAX_MACRO_BITS:
            raise ValueError(f"{s.macro}: {s.depth} x {s.dw} is beyond the macro generator's "
                             f"range (AW <= {MAX_MACRO_AW}, <= {MAX_MACRO_BITS} bits)")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lefs, libs = [], []
    # The stamp covers the organisation policy too, so a policy change regenerates.
    stamp_text = json.dumps({**FAKERAM_PROCESS, "pin_tracks": PIN_TRACKS,
                             "max_aspect": MAX_ASPECT, "policy": 3}, sort_keys=True)
    for s in shape_list:
        lef, lib = out_dir / s.macro / f"{s.macro}.lef", out_dir / s.macro / f"{s.macro}.lib"
        stamp = out_dir / s.macro / "fakeram.done"
        if not (lef.is_file() and lib.is_file() and stamp.is_file()
                and stamp.read_text() == stamp_text):
            log = _fakeram_one(fakeram, s, out_dir)
            if not (lef.is_file() and lib.is_file()):
                raise RuntimeError(f"FakeRAM2.0 produced no {s.macro}: {log[-1500:]}")
            fit_pins(lef)
            stamp.write_text(stamp_text)
        lefs.append(lef)
        libs.append(lib)
    return {"lefs": lefs, "libs": libs}


def wrapper_text(shape_list: list[RamShape]) -> str:
    """A drop-in ``asp_ram_sdp`` (same parameters and ports) that instantiates the macro
    of its shape."""
    lines = [
        "// GENERATED by agentsparse.asic.memory: asp_ram_sdp mapped onto FakeRAM macros.",
        "// Port A writes, port B reads every cycle; both the macro and the library RAM",
        "// register the read data.",
        f"module {RAM_MODULE} #(",
        "    parameter int unsigned AW = 10,",
        "    parameter int unsigned DW = 32",
        ") (",
        "    input  logic          clk,",
        "    input  logic          wr_en,",
        "    input  logic [AW-1:0] wr_addr,",
        "    input  logic [DW-1:0] wr_data,",
        "    input  logic [AW-1:0] rd_addr,",
        "    output logic [DW-1:0] rd_data",
        ");",
        "  generate",
    ]
    for n, s in enumerate(shape_list):
        kw = "if" if n == 0 else "else if"
        lines.append(f"    {kw} (AW == {s.aw} && DW == {s.dw}) begin : g_{s.macro}")
        parts = slices(s)
        for k, (lsb, w) in enumerate(parts):
            m = RamShape(s.aw, w).macro
            inst = "u_macro" if len(parts) == 1 else f"u_macro_{k}"
            d = "" if len(parts) == 1 else f"[{lsb + w - 1}:{lsb}]"
            lines += [
                f"      {m} {inst} (",
                f"          .clk_a(clk), .we_a(wr_en), .addr_a(wr_addr), .din_a(wr_data{d}),"
                " .dout_a(),",
                f"          .clk_b(clk), .we_b(1'b0), .addr_b(rd_addr), .din_b('0),"
                f" .dout_b(rd_data{d})",
                "      );",
            ]
        lines.append("    end")
    lines += [
        "    else begin : g_no_macro",
        "      initial $error(\"asp_ram_sdp: no macro generated for this AW/DW\");",
        "    end",
        "  endgenerate",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def defines(path: Path, module: str) -> bool:
    try:
        return f"module {module}" in path.read_text(errors="replace")
    except OSError:
        return False


def apply_macros(design: Design, fakeram: Path, rams: list[dict[str, Any]],
                 out_dir: Path) -> dict[str, Any]:
    """Generate macros and swap the RAM source for the wrapper; returns LEFs and libs."""
    shape_list = shapes(rams)
    gen = generate_macros(fakeram, macro_shapes(shape_list), out_dir)
    wrapper = out_dir / f"{RAM_MODULE}_macro.sv"
    text = wrapper_text(shape_list)
    if not wrapper.is_file() or wrapper.read_text() != text:
        wrapper.write_text(text)
    design.sources = [s for s in design.sources if not defines(s, RAM_MODULE)] + [wrapper]
    return {"lefs": gen["lefs"], "libs": gen["libs"],
            "macros": [s.macro for s in macro_shapes(shape_list)],
            "sliced": {s.macro: len(slices(s)) for s in shape_list if len(slices(s)) > 1},
            "wrapper": str(wrapper)}


STUB_TEXT = """// GENERATED by agentsparse.asic.memory: asp_ram_sdp as a register stub, for
// costing the logic around a RAM whose macro implementation failed. rd_data is a
// register of a mix of the write data and both addresses, so the logic driving the
// RAM's inputs and using its output stays in the netlist; the stub's own area is
// reported (area_flop_mem_um2).
module asp_ram_sdp #(
    parameter int unsigned AW = 10,
    parameter int unsigned DW = 32
) (
    input  logic          clk,
    input  logic          wr_en,
    input  logic [AW-1:0] wr_addr,
    input  logic [DW-1:0] wr_data,
    input  logic [AW-1:0] rd_addr,
    output logic [DW-1:0] rd_data
);
  always_ff @(posedge clk) begin
    rd_data <= wr_data ^ DW'(rd_addr) ^ DW'(wr_addr) ^ {DW{wr_en}};
  end
endmodule
"""


def apply_stub(design: Design, out_dir: Path) -> str:
    """Swap the RAM source for the register stub; returns the stub's path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stub = out_dir / f"{RAM_MODULE}_stub.sv"
    if not stub.is_file() or stub.read_text() != STUB_TEXT:
        stub.write_text(STUB_TEXT)
    design.sources = [s for s in design.sources if not defines(s, RAM_MODULE)] + [stub]
    return str(stub)


def shape_top(module: str, shape: dict[str, Any]) -> tuple[str, str]:
    """A wrapper top for one parameterized memory shape: (name, SystemVerilog)."""
    base = shape["kind"]
    tag = "_".join(f"{k}{v}" for k, v in sorted(shape["params"].items()))
    name = f"{base}_alone_{tag}"
    ports = ", ".join(
        f"{'input' if d == 'input' else 'output'} logic [{w - 1}:0] {p}"
        for p, (d, w) in shape["ports"].items())
    params = ", ".join(f".{k}({v})" for k, v in sorted(shape["params"].items()))
    return name, f"module {name} ({ports});\n  {base} #({params}) u_mem (.*);\nendmodule\n"


def flop_shapes(mems: Memories, mode: str) -> dict[str, dict[str, Any]]:
    """Shapes that stay flop arrays: FIFOs always, RAMs only in ``flops`` mode."""
    out = {}
    for module, shape in mems.shapes.items():
        if shape["kind"] == FIFO_MODULE or mode in ("flops", "stub"):
            count = sum(1 for i in [*mems.rams, *mems.fifos] if i["module"] == module)
            out[module] = {**shape, "instances": count}
    return out


__all__ = ["FIFO_MODULE", "MODES", "Memories", "RAM_MODULE", "RAM_PORTS", "RamShape",
           "apply_macros", "apply_stub", "check_ports", "defines", "elaborate", "find_memories",
           "flop_shapes",
           "generate_macros", "macro_shapes", "shape_top", "shapes", "slices", "wrapper_text"]
