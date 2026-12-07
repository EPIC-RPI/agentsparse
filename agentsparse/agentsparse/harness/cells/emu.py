"""Model-scale emulation of a cell, generated from its synthesized netlist, and its check.

A cell (``cells.load``) at its parameter point becomes, in three steps:

1. **Netlist** (:func:`synthesize`): yosys flattens the RTL and maps it to its generic
   gates (``synth -flatten``, then ``abc -g`` with the two-input gates and the mux), written
   as JSON. Deterministic for a given source, parameter point and yosys version.
2. **Manifest** (:func:`write_manifest`, ``<slug>.emu.json``): the netlist file and its
   sha256, the cell's widths, signedness, latency, twin and parameters, and the declared
   accumulation (sidecar key ``accumulate``, default ``exact``; ``saturating`` and ``fused``
   are refused with the reason, never approximated). The injector reads it
   (``tmi eval --cell-netlist``) and generates the evaluation: a CUDA kernel or a torch
   fallback (``torch_model_injector.netlist``).
3. **Equivalence** (:func:`check`), mandatory before any model-scale run: the injector's
   generated evaluations (``tmi emu check``: NumPy reference, torch fallback, CUDA kernel,
   and the correction form when it is proved) on the check vectors, against the cell's
   NumPy twin and against Verilator simulation of the cell's RTL. Every pair when the
   operands have at most 20 bits; otherwise every pair of corner values plus ``samples``
   uniform random pairs (the count is recorded). One ``function`` record (tier
   ``sim_gate``: a simulation of the synthesized netlist) is written, and its id and verdict
   go into the manifest's ``equivalence``; the injector refuses a manifest whose check did
   not pass, so a failed check stops the run.

:func:`prepare` does all three, reusing a manifest whose sources, point and netlist are
unchanged and whose check passed. ``asp replay emu`` is the command; ``asp replay eval``
calls :func:`prepare` for a cell too wide for a table (or when ``--cell-mode`` names a
netlist mode) and passes ``--cell-netlist`` to the injector.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path

from . import Cell, include_dirs, load, twin_import

MANIFEST_FORMAT = 1
ACCUMULATE = ("exact",)
REFUSED_ACCUMULATE = {
    "saturating": "a saturating accumulator depends on the order of the adds, so the "
    "products of a dot product cannot be summed in any order; model it as a unit golden "
    "model (asp replay eval --unit) with this cell inside",
    "fused": "a fused multiply-accumulate carries the running sum through the cell (state "
    "from product to product); netlist emulation covers stateless cells only",
}
EXHAUSTIVE_MAX_BITS = 20
DEFAULT_SAMPLES = 1 << 20
ABC_GATES = "AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX"
SYNTH = ("{read}; {chparam}synth -flatten -top {top}; "
         "abc -g {gates}; opt_clean; write_json {out}")


class EmuError(RuntimeError):
    """The emulation cannot be generated or checked (a tool missing, a refused cell)."""


# ── the declaration ─────────────────────────────────────────────────────────────────────


def accumulate_of(cell: Cell) -> str:
    """The cell's declared accumulation (sidecar ``accumulate``, default ``exact``);
    anything this version does not support is refused with the reason."""
    raw = tomllib.loads(cell.meta_path.read_text()).get("accumulate", "exact")
    if raw in ACCUMULATE:
        return str(raw)
    why = REFUSED_ACCUMULATE.get(str(raw), "unknown accumulation")
    raise EmuError(f"{cell.name}: accumulate = {raw!r} is not supported by netlist emulation "
                   f"(version 1: {', '.join(ACCUMULATE)}): {why}")


def source_digest(cell: Cell) -> str:
    """sha256 over the RTL, its headers, the sidecar and the parameter point."""
    h = hashlib.sha256()
    for p in [cell.sv, cell.meta_path,
              *(f for d in include_dirs(cell) for f in sorted(d.glob("*.svh")))]:
        h.update(str(p.name).encode())
        h.update(p.read_bytes())
    h.update(json.dumps(cell.point, sort_keys=True).encode())
    return h.hexdigest()


# ── 1. the netlist ──────────────────────────────────────────────────────────────────────


def yosys() -> str:
    found = tool_path("yosys") or shutil.which("yosys")
    if not found:
        raise EmuError("yosys not found (site config or PATH)")
    return found


def tool_version(binary: str, flag: str = "-V") -> str:
    out = launch.run(Path(binary).name, [flag], exe=binary, timeout=60)
    return (out.stdout or out.stderr or out.why()).strip().splitlines()[0].split(" (")[0]


def synthesize(cell: Cell, out: Path) -> tuple[Path, str]:
    """The cell's flattened generic-gate netlist at its parameter point, as yosys JSON in
    ``out``; returns ``(path, yosys script)``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    chparam = "".join(f"chparam -set {k} {int(v)} {cell.name}; " for k, v in cell.point.items())
    from agentsparse.hwtools.synth import yosys_reads

    read = yosys_reads([cell.sv], cell.name, include_dirs(cell), defines={"SYNTHESIS": None})
    script = SYNTH.format(read=read, chparam=chparam, top=cell.name, gates=ABC_GATES, out=out)
    proc = launch.yosys(["-q", "-p", script], exe=yosys(), timeout=1800)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or proc.why()).strip().splitlines()[-10:])
        raise EmuError(f"yosys could not synthesize {cell.label}:\n{tail}")
    return out, script


# ── 2. the manifest ─────────────────────────────────────────────────────────────────────


def manifest_path(cell: Cell, out_dir: Path) -> Path:
    return Path(out_dir) / f"{cell.slug}.emu.json"


def write_manifest(cell: Cell, netlist: Path, script: str, out_dir: Path) -> Path:
    """``<slug>.emu.json`` for the netlist (no equivalence yet)."""
    twin, _ = twin_import(cell)
    doc = {
        "format": MANIFEST_FORMAT,
        "cell": cell.name,
        "twin": twin,
        "params": cell.point,
        "widths": {"a": cell.w_a, "b": cell.w_b, "y": cell.w_y},
        "signed": cell.signed,
        "latency": cell.latency,
        "accumulate": accumulate_of(cell),
        "netlist": os.path.relpath(netlist, out_dir),
        "netlist_sha256": hashlib.sha256(netlist.read_bytes()).hexdigest(),
        "top": cell.name,
        "tools": {"yosys": tool_version(yosys())},
        "source": {"rtl": str(cell.sv), "sidecar": str(cell.meta_path),
                   "sha256": source_digest(cell), "script": script},
    }
    path = manifest_path(cell, out_dir)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


# ── 3. equivalence ──────────────────────────────────────────────────────────────────────


def corner_values(bits: int, signed: bool) -> np.ndarray:
    """0, ±1, the extremes, every power of two and its neighbours, alternating patterns."""
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    vals = {0, 1, hi, lo, hi - 1, lo + 1}
    if signed:
        vals |= {-1, -2}
    for i in range(bits):
        for v in (1 << i, (1 << i) - 1, (1 << i) + 1):
            vals |= {v, -v} if signed else {v}
    m = (1 << bits) - 1
    for pat in (0x5555555555555555 & m, 0xAAAAAAAAAAAAAAAA & m):
        vals.add(pat - (1 << bits) if signed and pat >> (bits - 1) else pat)
    return np.array(sorted(v for v in vals if lo <= v <= hi), dtype=np.int64)


def check_vectors(cell: Cell, samples: int = DEFAULT_SAMPLES, seed: int = 0
                  ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Every pair (operands of at most 20 bits), else every pair of corner values plus
    ``samples`` uniform random pairs. Returns ``(a, b, exhaustive)``."""
    (lo_a, hi_a), (lo_b, hi_b) = cell.input_range("a"), cell.input_range("b")
    if cell.w_a + cell.w_b <= EXHAUSTIVE_MAX_BITS:
        a = np.arange(lo_a, hi_a + 1, dtype=np.int64)
        b = np.arange(lo_b, hi_b + 1, dtype=np.int64)
        return np.repeat(a, b.size), np.tile(b, a.size), True
    ca, cb = corner_values(cell.w_a, cell.signed), corner_values(cell.w_b, cell.signed)
    rng = np.random.default_rng(seed)
    a = np.concatenate([np.repeat(ca, cb.size), rng.integers(lo_a, hi_a + 1, samples)])
    b = np.concatenate([np.tile(cb, ca.size), rng.integers(lo_b, hi_b + 1, samples)])
    return a.astype(np.int64), b.astype(np.int64), False


def _signed(u: np.ndarray, bits: int, signed: bool) -> np.ndarray:
    u = np.asarray(u, dtype=np.int64) & ((1 << bits) - 1)
    return u - ((u >> (bits - 1)) << bits) if signed else u


def _tb_source(cell: Cell, n: int) -> str:
    """A Verilator testbench driving ``n`` pairs from ``a.hex``/``b.hex`` and writing every
    result to ``y.hex`` (pipelined cells: one pair per cycle, results on ``out_valid``)."""
    params = ", ".join(f".{k}({int(v)})" for k, v in cell.point.items())
    inst = f"{cell.name} {'#(' + params + ') ' if params else ''}dut"
    head = f"""module emu_tb;
  localparam int N = {n};
  logic [{cell.w_a - 1}:0] a;
  logic [{cell.w_b - 1}:0] b;
  logic [{cell.w_y - 1}:0] y;
  logic [{cell.w_a - 1}:0] va[N];
  logic [{cell.w_b - 1}:0] vb[N];
  int fd;
"""
    if cell.combinational:
        return head + f"""  {inst} (.a(a), .b(b), .y(y));
  initial begin
    $readmemh("a.hex", va);
    $readmemh("b.hex", vb);
    fd = $fopen("y.hex", "w");
    for (int i = 0; i < N; i++) begin
      a = va[i];
      b = vb[i];
      #1;
      $fwrite(fd, "%h\\n", y);
    end
    $fclose(fd);
    $finish;
  end
endmodule
"""
    return head + f"""  logic clk = 1'b0, rst_n = 1'b0, in_valid = 1'b0, out_valid;
  int got = 0;
  {inst} (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .a(a), .b(b),
           .out_valid(out_valid), .y(y));
  always #5 clk = ~clk;
  always @(posedge clk) begin
    if (rst_n && out_valid) begin
      $fwrite(fd, "%h\\n", y);
      got = got + 1;
      if (got == N) begin
        $fclose(fd);
        $finish;
      end
    end
  end
  initial begin
    $readmemh("a.hex", va);
    $readmemh("b.hex", vb);
    fd = $fopen("y.hex", "w");
    a = '0;
    b = '0;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    for (int i = 0; i < N; i++) begin
      @(negedge clk);
      in_valid = 1'b1;
      a = va[i];
      b = vb[i];
    end
    @(negedge clk);
    in_valid = 1'b0;
  end
endmodule
"""


def simulate_rtl(cell: Cell, a: np.ndarray, b: np.ndarray, work: Path,
                 timeout: int = 3600) -> np.ndarray:
    """The RTL's ``y`` for every pair, by Verilator (``--binary``)."""
    verilator = tool_path("verilator") or shutil.which("verilator")
    if not verilator:
        raise EmuError("verilator not found (site config or PATH): the equivalence check "
                       "needs RTL simulation")
    work.mkdir(parents=True, exist_ok=True)
    for name, v, w in (("a", a, cell.w_a), ("b", b, cell.w_b)):
        (work / f"{name}.hex").write_text(
            "\n".join(f"{x:x}" for x in (np.asarray(v, np.int64) & ((1 << w) - 1)).tolist())
            + "\n")
    (work / "emu_tb.sv").write_text(_tb_source(cell, int(a.size)))
    incs = [f"-I{d}" for d in include_dirs(cell)]
    build = ["--binary", "-Wno-fatal", "-Wno-lint", "-Wno-style", "--top-module",
             "emu_tb", "-o", "emu_tb", "--Mdir", "obj", *incs, str(work / "emu_tb.sv"),
             str(cell.sv)]
    proc = launch.verilator(build, exe=verilator, cwd=work, timeout=timeout)
    if proc.returncode != 0:
        raise EmuError(f"verilator could not build the testbench of {cell.label}:\n"
                       f"{(proc.stderr or proc.stdout or proc.why())[-2000:]}")
    proc = launch.program(work / "obj" / "emu_tb", cwd=work, timeout=timeout)
    if proc.returncode != 0:
        raise EmuError(f"the testbench of {cell.label} failed:\n{proc.stdout[-1000:]}"
                       f"{proc.stderr[-1000:]}")
    lines = (work / "y.hex").read_text().split()
    if len(lines) != a.size:
        raise EmuError(f"RTL simulation wrote {len(lines)} results for {a.size} pairs")
    if any(set(x) - set("0123456789abcdef") for x in lines):
        raise EmuError("RTL simulation produced unknown (x/z) output bits")
    return _signed(np.array([int(x, 16) for x in lines], dtype=np.int64), cell.w_y, cell.signed)


def tmi_emu(manifest: Path, a: np.ndarray, b: np.ndarray, work: Path
            ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run the injector's generated evaluations on the pairs (``tmi emu check``)."""
    from agentsparse.harness.replay.accuracy import tmi_command

    work.mkdir(parents=True, exist_ok=True)
    vin, vout = work / "vectors.npz", work / "emu_out.npz"
    np.savez(vin, a=a, b=b)
    cmd = [*tmi_command(), "emu", "check", str(manifest), "--vectors", str(vin),
           "--out", str(vout)]
    proc = launch.run("tmi", cmd[1:], exe=cmd[0], timeout=7200, env=dict(os.environ))
    if proc.missing or proc.error:
        raise EmuError(f"the injector's CLI is not runnable ({cmd[0]}): {proc.why()}")
    if proc.returncode != 0:
        raise EmuError(f"tmi emu check failed:\n{(proc.stderr or proc.stdout)[-2000:]}")
    info = json.loads(proc.stdout)
    with np.load(vout) as f:
        outs = {k.removeprefix("y_"): f[k].astype(np.int64) for k in f.files}
    return outs, info


def _first(bad: np.ndarray, a: np.ndarray, b: np.ndarray, got: np.ndarray,
           want: np.ndarray) -> list[dict[str, int]]:
    return [{"a": int(a[i]), "b": int(b[i]), "got": int(got[i]), "want": int(want[i])}
            for i in np.flatnonzero(bad)[:5]]


def check(cell: Cell, manifest: Path, recorder: Any, *, samples: int = DEFAULT_SAMPLES,
          seed: int = 0, work: Path | None = None) -> dict[str, Any]:
    """The equivalence check of the manifest's generated evaluations against the twin and
    the RTL; writes the ``function`` / ``sim_gate`` record and the manifest's
    ``equivalence``. Returns the summary (``ok``, mismatch counts, the record)."""
    work = work or manifest.parent / f"{cell.slug}.check"
    a, b, exhaustive = check_vectors(cell, samples, seed)
    twin = np.asarray(cell.numerical(a, b), dtype=np.int64)
    rtl = simulate_rtl(cell, a, b, work / "rtl")
    outs, info = tmi_emu(manifest, a, b, work)
    mism: dict[str, int] = {"twin_vs_rtl": int(np.count_nonzero(twin != rtl))}
    examples: dict[str, Any] = {}
    if mism["twin_vs_rtl"]:
        examples["twin_vs_rtl"] = _first(twin != rtl, a, b, twin, rtl)
    for path, y in outs.items():
        for ref_name, ref in (("twin", twin), ("rtl", rtl)):
            bad = y != ref
            mism[f"{path}_vs_{ref_name}"] = int(np.count_nonzero(bad))
            if bad.any():
                examples[f"{path}_vs_{ref_name}"] = _first(bad, a, b, y, ref)
    layer = info.get("layer_check") or {}
    layer_bad = {k: v for k, v in layer.items() if k.startswith("mm_") and v not in (0,)
                 and not str(v).startswith("skipped")}
    ok = all(v == 0 for v in mism.values()) and not layer_bad and "numpy" in outs
    workload = ("uniform-exhaustive" if exhaustive else
                f"corners+uniform{samples}:seed{seed}")
    metrics: dict[str, Any] = {
        "bit_exact": (ok, "bool"), "vectors": (int(a.size), "count"),
        "gates": (int(info.get("gates", 0)), "count"),
        "mismatches": (max(mism.values()), "count"),
        **{f"mismatches_{k}": (v, "count") for k, v in mism.items()},
    }
    tools = {"yosys": tool_version(yosys()),
             "verilator": tool_version(tool_path("verilator") or "verilator", "--version"),
             "emu_paths": ",".join(sorted(outs)),
             "cell_mode": str(info.get("wide_operand_mode")),
             "cell_netlist": str(info.get("netlist_sha256"))}
    if isinstance(info.get("cuda_kernel"), dict):
        tools["nvcc"] = str(info["cuda_kernel"].get("nvcc"))
    how = "every pair" if exhaustive else f"corners + {samples} random, seed {seed}"
    kernels = {k: v for k, v in layer.items() if k != "shape"}
    summary = (f"{max(mism.values())} mismatches over {a.size} pairs"
               + (f"; accumulation kernels disagree: {layer_bad}" if layer_bad else ""))
    rec = recorder.add(
        unit=cell.name, link="function", tier="sim_gate", variant=cell.name,
        role="candidate", params={"SCOPE": "cell", "W": cell.w_a, **cell.point},
        workload=workload, metrics=metrics, tools=tools, ok=ok,
        artifacts=[str(manifest), str(manifest.parent / json.loads(
            manifest.read_text())["netlist"])],
        note=(f"netlist emulation equivalence: generated evaluations ({', '.join(sorted(outs))})"
              f" of the {info.get('gates')}-gate netlist against the NumPy twin and Verilator "
              f"RTL simulation on {a.size} pairs ({how}); accumulation kernels on a random "
              f"{layer.get('shape')} layer: {kernels}; {summary}"))
    doc = json.loads(manifest.read_text())
    doc["equivalence"] = {
        "ok": ok, "record": rec["id"], "vectors": int(a.size), "exhaustive": exhaustive,
        "seed": None if exhaustive else seed, "paths": sorted(outs),
        "netlist_sha256": doc["netlist_sha256"], "summary": summary,
        "wide_operand_mode": info.get("wide_operand_mode"),
        "mode_reason": info.get("mode_reason"),
    }
    doc["gates"] = info.get("gates")
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    return {"ok": ok, "record": rec, "mismatches": mism, "examples": examples,
            "layer_check": layer, "info": info, "manifest": str(manifest),
            "vectors": int(a.size), "exhaustive": exhaustive}


def prepare(cell: str | Path | Cell, out_dir: str | Path, recorder: Any, *,
            samples: int = DEFAULT_SAMPLES, seed: int = 0, force: bool = False,
            echo: Any = print) -> dict[str, Any]:
    """Netlist, manifest and equivalence check of ``cell``, reusing a passing manifest
    whose sources, point and netlist are unchanged (``force`` regenerates)."""
    c = load(cell)
    accumulate_of(c)  # refuse before any tool runs
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifest_path(c, out_dir)
    if mpath.is_file() and not force:
        doc = json.loads(mpath.read_text())
        npath = out_dir / doc.get("netlist", "")
        eq = doc.get("equivalence") or {}
        fresh = ((doc.get("source") or {}).get("sha256") == source_digest(c)
                 and npath.is_file()
                 and hashlib.sha256(npath.read_bytes()).hexdigest() == doc.get("netlist_sha256")
                 and eq.get("netlist_sha256") == doc.get("netlist_sha256"))
        if fresh and eq.get("ok") is True:
            if echo:
                echo(f"   {c.label}: netlist emulation checked (record {eq.get('record')}, "
                     f"{eq.get('vectors')} pairs), reusing {mpath}")
            return {"ok": True, "manifest": str(mpath), "reused": True,
                    "record": {"id": eq.get("record")}}
    netlist, script = synthesize(c, out_dir / f"{c.slug}.gates.json")
    mpath = write_manifest(c, netlist, script, out_dir)
    res = check(c, mpath, recorder, samples=samples, seed=seed)
    if echo:
        verdict = "bit-exact" if res["ok"] else "FAILED"
        how = "every pair" if res["exhaustive"] else "sampled"
        echo(f"   {res['record']['id']} {c.label}: netlist emulation {verdict} against twin "
             f"and RTL on {res['vectors']} pairs ({how}), {res['info'].get('gates')} gates, "
             "wide-operand mode "
             f"{res['info'].get('wide_operand_mode')}")
        if not res["ok"]:
            echo(f"   mismatches: {res['mismatches']}; first: {json.dumps(res['examples'])[:600]}")
    return {**res, "reused": False}


def needs_netlist(cell_mode: str | None, quant_bits: int = 8) -> bool:
    """Whether ``asp replay eval`` evaluates the cell from its netlist: a netlist mode was
    asked for, or the quantized operands are wider than the injector's table path takes
    (8 bits; it tabulates the twin over the quantized range, whatever the cell's width)."""
    if cell_mode in ("correction", "bitslice"):
        return True
    if cell_mode in ("table", "gather", "direct"):
        return False
    return quant_bits > 8


__all__ = [
    "EmuError",
    "accumulate_of",
    "check",
    "check_vectors",
    "manifest_path",
    "needs_netlist",
    "prepare",
    "simulate_rtl",
    "synthesize",
    "write_manifest",
]
