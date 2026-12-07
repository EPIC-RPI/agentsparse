"""Study-facing entry point of the replay harness.

``run(cell, capture, ...)`` gives a study that supplies only a cell (a library name or the
path of its sidecar) the function and cost evidence for it, always next to the baseline
(the exact cell of the same operation) at the same parameters:

| Step | Link / tier | Scope |
|---|---|---|
| drift check (module, sidecar, twin agree) | refuses to run otherwise | cell |
| error characterisation, exhaustive at 8x8 | ``function`` / ``model`` | cell |
| twin against RTL on every input pair | ``function`` / ``sim_rtl`` | cell |
| dot-product error on the capture, predicted cycles | ``function`` / ``model`` | core |
| replay core bit-exact on the capture, cycles | ``function`` / ``sim_rtl`` | core |
| Vivado out-of-context synthesis | ``cost`` / ``synth_fpga`` | cell and core |
| yosys + OpenSTA on ASAP7 (pre-layout) | ``cost`` / ``synth_asic`` | cell and core |

Records follow docs/contracts/results.md; ``params`` carry ``SCOPE`` (``cell`` or ``core``)
so a cell's numbers and the core's never pair with each other in ``vs_baseline``.
Tools that are absent are reported as skipped, not failed.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness import lib as hlib
from agentsparse.harness.cells import rtlcheck
from agentsparse.hwtools import slots, synth, vivado
from agentsparse.hwtools.site import tool_path
from agentsparse.results import conventions

from . import capture as cap
from .model import config
from .model import replay as golden

HERE = Path(__file__).resolve().parent
RTL_DIR = HERE / "rtl"
TB_DIR = HERE / "tb"
# replay_core instantiates replay_datapath (lanes + reduction); the datapath scope costs it alone.
CORE_MODULES = ("replay_ctrl", "replay_lanes", "replay_reduce", "replay_datapath", "replay_core")
# Harness-library modules the core instantiates (agentsparse/harness/lib/rtl/).
LIB_MODULES = ("asp_ram_sdp", "asp_adder_tree")
# Cheapest first: golden model, simulation, Vivado synthesis, Vivado place and route,
# ASAP7 pre-layout (yosys + OpenSTA), ASAP7 post-route (OpenROAD, agentsparse.asic).
THROUGH = ("model", "sim", "synth", "impl", "asic", "asic-route")
ONLY = THROUGH[2:]  # the cost steps, each of which ``run(only=...)`` runs alone
# The ASIC flow maps RAM arrays to flops; the core is costed there with small RAMs.
ASIC_CORE_OVERRIDES = {"ACT_AW": 4, "WT_AW": 6, "RES_AW": 4}


# ── sources ─────────────────────────────────────────────────────────────────────────────

# The datapath scope: the lanes and the reduction without RAMs or control.
DATAPATH_MODULES = ("replay_lanes", "replay_reduce", "replay_datapath")
SCOPES = ("cell", "datapath", "core")


def core_sources(cell: cells.Cell, gen_dir: Path) -> list[Path]:
    """RTL of the core with ``cell`` in its slot, after :func:`gen` wrote ``gen_dir``."""
    return [cell.sv, gen_dir / "replay_cell.sv", *(hlib.SOURCES[m] for m in LIB_MODULES),
            *(RTL_DIR / f"{m}.sv" for m in CORE_MODULES)]


def datapath_sources(cell: cells.Cell, gen_dir: Path) -> list[Path]:
    """RTL of ``replay_datapath`` (lanes + reduction) with ``cell`` in the lanes."""
    return [cell.sv, gen_dir / "replay_cell.sv", hlib.SOURCES["asp_adder_tree"],
            *(RTL_DIR / f"{m}.sv" for m in DATAPATH_MODULES)]


def include_dirs(cell: cells.Cell, gen_dir: Path) -> list[Path]:
    """The run's generated headers first, then what the cell's own RTL includes."""
    return [gen_dir, *cells.include_dirs(cell)]


def gen(cell: cells.Cell, out_dir: Path, overrides: dict[str, Any] | None = None
        ) -> tuple[dict[str, Any], Path]:
    """Effective parameters and a ``gen/`` directory with the header and cell wrapper (the
    cell's parameters at its point go into the wrapper's instance)."""
    p = config.params({**(overrides or {}), "CELL": str(cell.meta_path)})
    if cell.op != "mul":
        raise cells.CellError(f"{cell.name}: the replay core is a multiply-accumulate array; "
                              f"an {cell.op!r} cell is characterised and costed on its own")
    if cell.w_a != int(p["W"]) or cell.w_b != int(p["W"]) or cell.w_y != int(p["PW"]):
        raise cells.CellError(f"{cell.name}: widths {cell.w_a}x{cell.w_b}->{cell.w_y} do not "
                              f"fit the core (W={p['W']}, PW={p['PW']})")
    key = rtlcheck.digest(p, cell.name, cell.latency, cell.point)
    gen_dir = out_dir / f"gen_{cell.slug}_{key}"
    config.write_gen(gen_dir, p, cell.name, cell.latency, cell.point)
    return p, gen_dir


def cell_ooc_wrapper(cell: cells.Cell, out_dir: Path) -> Path:
    """``<cell>_ooc``: the cell between input and output registers, so out-of-context timing
    sees register-to-register paths through it (a bare combinational cell has none)."""
    pipelined = "" if cell.combinational else (
        ".clk(clk), .rst_n(rst_n), .in_valid(1'b1), .out_valid(), ")
    rst = "    input  logic rst_n,\n" if not cell.combinational else ""
    overrides = "".join(f", .{k}({int(v)})" for k, v in cell.point.items())
    text = (
        "// Generated by agentsparse.harness.replay.run for out-of-context costing"
        + (f" ({cell.label})" if cell.point else "") + ".\n"
        f"module {cell.name}_ooc (\n"
        "    input  logic clk,\n"
        f"{rst}"
        f"    input  logic [{cell.w_a - 1}:0] a,\n"
        f"    input  logic [{cell.w_b - 1}:0] b,\n"
        f"    output logic [{cell.w_y - 1}:0] y\n"
        ");\n"
        f"  logic [{cell.w_a - 1}:0] a_q;\n  logic [{cell.w_b - 1}:0] b_q;\n"
        f"  logic [{cell.w_y - 1}:0] y_q, y_d;\n"
        f"  {cell.name} #(.W({cell.w_a}){overrides}) u_cell ({pipelined}.a(a_q), .b(b_q), "
        ".y(y_d));\n"
        "  always_ff @(posedge clk) begin\n"
        "    a_q <= a;\n    b_q <= b;\n    y_q <= y_d;\n  end\n"
        "  assign y = y_q;\nendmodule\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cell.name}_ooc.sv"
    path.write_text(text)
    return path


def scope_design(cell: cells.Cell, scope: str, work: Path, overrides: dict[str, Any] | None,
                 *, asic: bool = False) -> tuple[list[Path], str, list[Path], dict[str, Any]]:
    """``(sources, top, include_dirs, core parameters)`` of one cost scope. The ASIC core is
    built with small RAMs (:data:`ASIC_CORE_OVERRIDES`)."""
    if scope == "cell":
        return ([cell.sv, cell_ooc_wrapper(cell, work / "src")], f"{cell.name}_ooc",
                cells.include_dirs(cell), {})
    over = {**ASIC_CORE_OVERRIDES, **(overrides or {})} if asic and scope == "core" else overrides
    p, gen_dir = gen(cell, work.parent, over)
    if scope == "core":
        return core_sources(cell, gen_dir), "replay_core", include_dirs(cell, gen_dir), p
    return datapath_sources(cell, gen_dir), "replay_datapath", include_dirs(cell, gen_dir), p


# ── steps ───────────────────────────────────────────────────────────────────────────────


def simulate_core(cell: cells.Cell, job: dict[str, np.ndarray], build_dir: Path,
                  overrides: dict[str, Any] | None = None, *, timeout: int = 3600
                  ) -> dict[str, Any]:
    """The core with ``cell`` on ``job`` (``xs``, ``w``) in Verilator; bit-exact against
    model/replay.py and cycle count against its timing model."""
    ok, why = rtlcheck.sim_available()
    if not ok:
        return {"ok": None, "skipped": why}
    build_dir = build_dir.resolve()
    p, gen_dir = gen(cell, build_dir, overrides)
    sources = core_sources(cell, gen_dir)
    key = rtlcheck.digest(*sources, *(TB_DIR / "replay_core").glob("*.py"),
                          HERE / "sim" / "env.py", p, cell.point,
                          {"xs": job["xs"].tobytes().hex()[:64], "w": job["w"].tobytes().hex()[:64],
                           "shape": [list(job["xs"].shape), list(job["w"].shape)]})
    run_dir = build_dir / f"core_{cell.slug}_{key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez(run_dir / "job.npz", xs=job["xs"], w=job["w"])
    (run_dir / "params.json").write_text(json.dumps({**p, "CELL_PARAMS": cell.point}))
    rtlcheck.write_makefile(
        run_dir, top="replay_core", sources=sources, test_module="test_replay_core",
        test_dirs=[TB_DIR / "replay_core"], include_dirs=include_dirs(cell, gen_dir),
        env={"ASP_REPLAY_JOB": str(run_dir / "job.npz"),
             "ASP_REPLAY_PARAMS": str(run_dir / "params.json"),
             "ASP_TB_OUT": str(run_dir / "summary.json")},
    )
    verdict = rtlcheck.run_cocotb(run_dir, timeout=timeout)
    summ = verdict.get("summary") or {}
    verdict["ok"] = bool(verdict.get("ok")) and summ.get("mismatches") == 0
    verdict["params"] = p
    return verdict


# The library RAM is tested by its own testbench (harness/lib/tb/asp_ram_sdp/).
MODULE_TBS = ("replay_ctrl", "replay_lanes", "replay_reduce", "replay_core")


def simulate_module(module: str, cell: cells.Cell, build_dir: Path,
                    overrides: dict[str, Any] | None = None, *, timeout: int = 1800
                    ) -> dict[str, Any]:
    """The module testbench ``tb/<module>/`` with ``cell`` in the slot (seeded random
    stimulus; ``replay_core`` is exercised on captures by :func:`simulate_core`)."""
    if module not in MODULE_TBS[:-1]:
        raise ValueError(f"module testbenches: {MODULE_TBS[:-1]}; the core runs on a capture")
    ok, why = rtlcheck.sim_available()
    if not ok:
        return {"ok": None, "skipped": why}
    build_dir = build_dir.resolve()
    p, gen_dir = gen(cell, build_dir, overrides)
    sources = core_sources(cell, gen_dir)
    tb = TB_DIR / module
    key = rtlcheck.digest(*sources, *tb.glob("*.py"), p, cell.point)
    run_dir = build_dir / f"{module}_{cell.slug}_{key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.json").write_text(json.dumps({**p, "CELL_PARAMS": cell.point}))
    rtlcheck.write_makefile(run_dir, top=module, sources=sources, test_module=f"test_{module}",
                            test_dirs=[tb], include_dirs=include_dirs(cell, gen_dir),
                            env={"ASP_REPLAY_PARAMS": str(run_dir / "params.json")})
    return rtlcheck.run_cocotb(run_dir, timeout=timeout)


def _work(build_dir: Path, tool: str, scope: str, cell: cells.Cell) -> Path:
    return (build_dir / f"{tool}_{scope}_{cell.slug}").resolve()


def fpga_cost(cell: cells.Cell, scope: str, build_dir: Path, clk_mhz: float,
              overrides: dict[str, Any] | None = None, *, impl: bool = False
              ) -> dict[str, Any]:
    """Vivado out of context for one scope (``cell``, ``datapath``, ``core``); with
    ``impl`` through place and route (one run gives both stages)."""
    if tool_path("vivado") is None:
        return {"ok": None, "skipped": "vivado not found"}
    work = _work(build_dir, "vivado", scope, cell)
    srcs, top, incs, p = scope_design(cell, scope, work, overrides)
    out = synth.vivado_ooc(srcs, top, "clk", clk_mhz, impl=impl, include_dirs=incs,
                           workdir=work)
    out["params"] = p
    return out


def _asic_ready() -> str | None:
    if tool_path("sta") is None or (tool_path("yosys_asic") or tool_path("yosys")) is None:
        return "yosys or sta not found"
    return None


def asic_synth_cost(cell: cells.Cell, scope: str, build_dir: Path, clk_mhz: float,
                    overrides: dict[str, Any] | None = None, *, corner: str | None = None
                    ) -> dict[str, Any]:
    """yosys + OpenSTA on ASAP7 (pre-layout) for one scope, mapped, its area taken and
    timed at one ``corner`` (default ``asic.platform.DEFAULT_CORNER``); ``liberty`` in the
    result names the libraries (``hwtools.synth.asap7_libraries``). The merged mapping
    library is built once per build directory (``<build>/asap7_lib``)."""
    why = _asic_ready()
    if why:
        return {"ok": None, "skipped": why}
    work = _work(build_dir, "asap7", scope, cell)
    srcs, top, incs, p = scope_design(cell, scope, work, overrides, asic=True)
    with slots.vendor_slot("yosys+sta asap7", pool="asic"):  # host-wide ASIC-job limit
        out = synth.asap7_sta(srcs, top, "clk", clk_mhz, include_dirs=incs, workdir=work,
                              corner=corner, vt=ASIC_VT,
                              lib_dir=Path(build_dir).resolve() / "asap7_lib")
    out["params"] = p
    return out


# ── which ASAP7 libraries the pre-layout step used ────────────────────────────────────
# Pitfall, measured on this host 2026-11-21: the pre-layout step used to map, and take its
# area from, the site's ``asap7_merged_lib`` (the ORFS gcd example's FF merge, 0.77 V,
# 0 C) and time at TT. ``hwtools.synth.asap7_sta`` now maps, takes area and times at one
# corner and says which libraries; the records copy that (``liberty_fields``).

ASIC_VT = "RVT"


def _site_relative(path: str) -> str:
    """``path`` without the host's prefix: from the ORFS ``flow/`` directory on when the
    path has one (``flow/platforms/asap7/lib/...``), else the file name. Records travel
    into study repositories; a site path does not belong in them."""
    parts = Path(path).parts
    if "flow" in parts:
        i = len(parts) - 1 - parts[::-1].index("flow")
        return str(Path(*parts[i:]))
    return Path(path).name


def liberty_fields(lib: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, str], str]:
    """``(params, tools, note)`` naming the libraries of a ``synth_asic`` record from the
    ``liberty`` of ``hwtools.synth.asap7_sta``: ``params.corner`` (the one corner that
    mapped, gave the area and timed), ``tools.liberty`` (the per-category files and the
    merge) and a note saying so; nothing when the run did not get that far."""
    if not lib or "corner" not in lib:
        return {}, {}, ""
    sta = [Path(p) for p in lib.get("sta") or []]
    corrected = [p.name for p in sta if p.parent.name.startswith("corrected_")]
    shipped = [p for p in sta if not p.parent.name.startswith("corrected_")]
    where = f" in {_site_relative(str(shipped[0].parent))}" if shipped else ""
    tools = {"liberty": f"{Path(lib['map']).name} (merge of "
                        f"{', '.join(lib.get('files') or [])}{where}"
                        + (f"; {', '.join(corrected)} with corrected cell areas" if corrected
                           else "") + "; platform dont-use cells marked)"}
    note = f"; mapped, area taken and timed at one corner: {synth.liberty_text(lib)}"
    return {"corner": lib["corner"]}, tools, note


def asic_route_cost(cell: cells.Cell, scope: str, build_dir: Path, clk_mhz: float,
                    overrides: dict[str, Any] | None = None, *, jobs: int = 8,
                    corner: str | None = None) -> dict[str, Any]:
    """OpenROAD post-route on ASAP7 through :func:`agentsparse.asic.route` (records are
    returned, not written: the caller labels them). The core's RAMs are routed as flops
    at the small ASIC sizes; when the package refuses the library RAM there, the run is
    reported as failed with the reason and the cell and datapath scopes stand alone."""
    from agentsparse import asic

    work = _work(build_dir, "orfs", scope, cell)
    srcs, top, incs, p = scope_design(cell, scope, work, overrides, asic=True)
    design = asic.Design(sources=srcs, top=top, include_dirs=incs, unit=top,
                         variant=cell.name, harness="replay")
    try:  # asic.route takes its asic slot itself, once the platform is found
        out = asic.route(design, clk_mhz=clk_mhz, corner=synth.asap7_corner(corner).name,
                         workdir=work,
                         write_records=False, jobs=jobs,
                         memory_mode="flops" if scope == "core" else "macro")
    except Exception as exc:  # noqa: BLE001 (any refusal of the flow is reported, not raised)
        return {"ok": False, "error": f"asic.route refused the {scope}: {exc}"}
    if out.get("skipped"):
        return {"ok": None, "skipped": out.get("error", "ASAP7 platform not found")}
    out["params"] = p
    return out


def dot_error(cell: cells.Cell, base: cells.Cell, job: dict[str, np.ndarray],
              p: dict[str, Any]) -> dict[str, float]:
    """How far the cell's dot products on the capture are from the exact cell's."""
    return dot_metrics(golden.replay(cell.numerical, job["xs"], job["w"], p),
                       golden.replay(base.numerical, job["xs"], job["w"], p))


def dot_metrics(y: np.ndarray, y0: np.ndarray) -> dict[str, float]:
    """Error of dot products ``y`` against the baseline's ``y0``. ``dot_bias_rel`` is the
    signed bias, mean error over mean ``|y0|`` (a two's-complement cell that rounds down);
    ``dot_gain_rel`` the gain of the error on ``y0`` with both means removed,
    ``cov(err, y0) / var(y0)``: a bias of magnitude whatever the sign convention (a
    sign-magnitude cell that shrinks every product has ``dot_bias_rel`` near 0 and a negative
    gain), into which a constant offset does not leak."""
    y, y0 = np.asarray(y, dtype=np.float64), np.asarray(y0, dtype=np.float64)
    err = y - y0
    noise = float(np.mean(err**2))
    var = float(np.mean((y0 - y0.mean()) ** 2))
    return {
        "dot_mismatch_rate": float(np.mean(err != 0)),
        "dot_rel_err": float(np.mean(np.abs(err)) / max(np.mean(np.abs(y0)), 1e-30)),
        "dot_bias_rel": float(np.mean(err) / max(np.mean(np.abs(y0)), 1e-30)),
        "dot_gain_rel": float(np.mean((err - err.mean()) * (y0 - y0.mean())) / var)
        if var else 0.0,
        "dot_sqnr_db": float("inf") if noise == 0 else
        float(10 * np.log10(np.mean(y0**2) / noise)),
    }


CHECK_TOL = 0.01  # capture_check: |dot_bias_rel|, |dot_gain_rel| reported beyond this


def _bits(v: int) -> int:
    """Signed bits holding ``-v .. v``."""
    return int(v).bit_length() + 1


def capture_check(cell: cells.Cell, base: cells.Cell, q: dict[str, np.ndarray],
                  p: dict[str, Any], *, rows: int | None = None, tol: float = CHECK_TOL,
                  strict: bool = False, agreement: dict[str, Any] | None = None
                  ) -> dict[str, Any]:
    """The cell on whole captured rows before a model-scale run (``asp replay
    characterize --capture``). ``q`` is :func:`capture.quantize`'s output; every weight row
    and every feature (cut to a multiple of ``LANES``, said in ``notes``) of every
    activation row, or of the first ``rows``.

    Hazards (``ok`` false): overflow (a vector whose accumulation in the core's order,
    :func:`golden.accumulate` at ``p["ACC_W"]``, saturates) and ``agreement``
    (:func:`capture_agreement`) not bit-exact: defects of the set-up. Warnings: drift
    (``|dot_bias_rel| > tol``) and gain (``|dot_gain_rel| > tol``): they describe the cell,
    whose cost in accuracy the model-scale evaluation measures; with ``strict`` they are
    hazards too. Returns the metrics, ``hazards``, ``warnings``, ``notes`` and ``ok``."""
    if cell.op != "mul":
        raise cells.CellError(f"{cell.name}: the capture check needs a mul cell")
    lanes, acc_w = int(p["LANES"]), int(p["ACC_W"])
    total = int(q["x"].shape[0])
    xs, w = q["x"][:rows], q["w"]
    n = xs.shape[1] - xs.shape[1] % lanes
    notes = []
    if len(xs) < total:
        notes.append(f"on the first {len(xs)} of {total} activation rows")
    if n < xs.shape[1]:
        notes.append(f"features cut from {xs.shape[1]} to {n} (a multiple of LANES = {lanes})")
    w = w[:, :n]
    y, y0, sat, hwm, bound = [], [], [], [], []
    for x in xs[:, :n]:  # one row at a time: memory stays M x N
        prods = np.asarray(cell.numerical(x[None, :], w), dtype=np.int64)
        y.append(prods.sum(axis=1))
        y0.append(np.asarray(base.numerical(x[None, :], w), dtype=np.int64).sum(axis=1))
        sums = prods.reshape(w.shape[0], n // lanes, lanes).sum(axis=2)
        sat.append(golden.accumulate(sums, acc_w)[1])
        hwm.append(np.abs(np.cumsum(sums, axis=1)).max(axis=1))
        bound.append(np.abs(prods).sum(axis=1))
    s = np.stack(sat)
    out: dict[str, Any] = {
        "cell": cell.label, "baseline": base.label, "rows": len(xs), "rows_captured": total,
        "vectors": int(s.size), "dot_len": n,
        **dot_metrics(np.stack(y), np.stack(y0)), "tol": tol, "acc_w": acc_w,
        "saturated_vectors": int(np.count_nonzero(s)), "saturating_adds": int(s.sum()),
        "acc_hwm_bits": _bits(int(np.max(hwm))), "acc_abs_sum_bits": _bits(int(np.max(bound))),
    }
    warn, hz = [], []
    for key, what in (("dot_bias_rel", "drift (signed bias)"),
                      ("dot_gain_rel", "gain (magnitude bias)")):
        if abs(out[key]) > tol:
            warn.append(f"{what}: {key} = {out[key]:+.4f}, beyond +-{tol} of the baseline")
    if out["saturated_vectors"]:
        hz.append(f"overflow: {out['saturated_vectors']} of {out['vectors']} vectors saturate "
                  f"at ACC_W = {acc_w} ({out['saturating_adds']} adds); the exact partial "
                  f"sums need {out['acc_hwm_bits']} bits in this order, "
                  f"{out['acc_abs_sum_bits']} in any order")
    if agreement is not None:
        out["agreement"] = agreement
        if not agreement["bit_exact"]:
            hz.append(f"agreement: the exact golden core differs from the capture's "
                      f"output_int on {agreement['mismatches']} of {agreement['vectors']}")
    if strict:
        hz, warn = warn + hz, []
    return {**out, "hazards": hz, "warnings": warn, "notes": notes, "ok": not hz}


def capture_agreement(arrays: dict[str, np.ndarray]) -> dict[str, Any] | None:
    """The exact-cell golden model over the whole capture (every feature and weight row)
    against the injector's exact integer accumulator ``output_int``; ``None`` when the
    capture has no integers. Integer NumPy throughout (a float32 matmul is not exact at
    these lengths)."""
    if not {"input_int", "weight_int", "output_int"} <= set(arrays):
        return None
    x = np.asarray(arrays["input_int"], dtype=np.int64).reshape(-1, arrays["input_int"].shape[-1])
    w = np.asarray(arrays["weight_int"], dtype=np.int64)
    want = np.asarray(arrays["output_int"], dtype=np.int64).reshape(x.shape[0], w.shape[0])
    if "selected" in arrays:  # a policy was active: the unit saw only the selected inputs
        sel = np.asarray(arrays["selected"], dtype=np.int64).reshape(x.shape[0], -1)
        kept = np.zeros_like(x)
        np.put_along_axis(kept, sel, np.take_along_axis(x, sel, axis=1), axis=1)
        x = kept
    got = x @ w.T  # int64 matmul: exact
    return {"bit_exact": bool((got == want).all()), "vectors": int(want.size),
            "mismatches": int(np.count_nonzero(got != want)),
            "selected_only": "selected" in arrays}


# ── records ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Recorder:
    """Where records go: a study (``study_dir`` with a study.toml), or a bare records file
    with the study fields given explicitly. ``None`` for both keeps them in memory only."""

    study_dir: Path | None = None
    records_file: Path | None = None
    study: str = "replay-library"
    visibility: str = "open"
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def in_study(self) -> bool:
        return self.study_dir is not None and _has_study(self.study_dir)

    def add(self, *, unit: str | None, **kw: Any) -> dict[str, Any]:
        """Append one record. ``unit`` is the module the record is about (the cell's module,
        ``replay_core``, ``replay_datapath``), in a study too (results.md). ``None`` takes
        the study's top (a study's own unit)."""
        if self.in_study:
            rec = results.record(self.study_dir, harness="replay", unit=unit, **kw)
        else:
            rec = results.record(None, study=self.study, visibility=self.visibility,
                                 unit=unit, harness="replay", **kw)
        return self._append(rec)

    def add_built(self, rec: dict[str, Any], **fields: Any) -> dict[str, Any]:
        """Append a record another package built (``agentsparse.asic``), with the study
        fields of this recorder and ``fields`` (``params``, ``variant``, ``role``) set, under
        a fresh id."""
        from agentsparse import study as study_mod

        out = dict(rec, **fields)
        if self.in_study:
            st = study_mod.load(self.study_dir)
            # The study's provenance rule (results.source), not the asic package's own: one
            # rule for every record of the run.
            out.update(study=st.name, visibility=st.visibility,
                       source=results.source(st.root))
        else:
            out.update(study=self.study, visibility=self.visibility)
        out["harness"] = "replay"
        now = datetime.now().astimezone()
        from agentsparse.results.records import _new_id

        out["id"] = _new_id(now)  # minted here: append mints it again on a collision
        out["ts"] = now.strftime("%Y-%m-%dT%H:%M:%S%z")
        return self._append(out)

    def _append(self, rec: dict[str, Any]) -> dict[str, Any]:
        target = self.study_dir if self.in_study else self.records_file
        if target is not None:
            results.append(target, rec)
        else:
            results.validate(rec)
        self.rows.append(rec)
        return rec


def _has_study(d: Path) -> bool:
    from agentsparse import study

    try:
        study.find_root(d)
    except study.StudyError:
        return False
    return True


def _fpga_metrics(s: dict[str, Any], *, routed: bool = False) -> dict[str, Any]:
    """Metrics of one Vivado stage (``synth`` or ``impl``)."""
    u = s["utilization"]
    out = {"lut": u["lut"], "ff": u["ff"], "dsp": u["dsp"], "bram_tiles": u["bram_tiles"],
           "uram": u.get("uram", 0),
           "carry8": (u.get("carry8", 0), "count"), "wns_ns": s["wns_ns"],
           "logic_levels": ((s.get("critical_path") or {}).get("logic_levels"), "count")}
    if routed:
        out["route_ok"] = bool(s.get("route_ok"))
    return out


def fpga_timing(s: dict[str, Any], clk_mhz: float, *, routed: bool = False
                ) -> tuple[bool, str]:
    """``(met, note)`` of one Vivado stage, the rule ``flow/regress`` applies
    (:func:`vivado.timing_verdict`, harness.md "Timing verdict, one rule"): ``failed`` is
    not met, ``n/a`` (no register-to-register path) is; a routed stage must also have
    routed completely. ``note`` starts with ``"; "`` or is empty."""
    if not s:
        return False, ""
    verdict = vivado.timing_verdict(s)
    msgs = []
    if verdict == "failed":
        wns, whs = s.get("wns_ns"), s.get("whs_ns")
        if wns is not None and wns < 0:
            msgs.append(f"TIMING MISSED at {clk_mhz:g} MHz: WNS {wns} ns")
        elif whs is not None and whs < 0:
            msgs.append(f"TIMING MISSED at {clk_mhz:g} MHz: WHS {whs} ns")
        else:
            msgs.append(f"TIMING FAILED at {clk_mhz:g} MHz")
    extra = vivado.timing_note(s)
    if extra and not (verdict == "failed" and extra.startswith("hold violated")):
        msgs.append(extra)
    met = verdict != "failed"
    if routed and not s.get("route_ok"):
        met = False
        msgs.append("routing incomplete")
    return met, "".join(f"; {m}" for m in msgs)


def _fpga_power(s: dict[str, Any]) -> dict[str, Any]:
    """Post-route power of a Vivado stage, recorded apart from its area and timing (with
    the activity source as ``workload``, results.md), empty when none was reported."""
    if s.get("dynamic_power_w") is None:
        return {}
    return {"power_dyn_w": (s["dynamic_power_w"], "W")}


def _asic_metrics(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if res.get("area_um2") is not None:
        out["area_um2"] = res["area_um2"]
    if res.get("cells") is not None:
        out["cells"] = res["cells"]
    if res.get("worst_slack_ps") is not None:
        out["wns_ps"] = res["worst_slack_ps"]
    for key in ("async_flops", "recovery_ps", "removal_ps"):  # async-reset flops only
        if res.get(key) is not None:
            out[key] = res[key]
    return out


# ── the entry point ─────────────────────────────────────────────────────────────────────


TWIN_CHECK_NOTE = "twin against RTL on every input pair"


def twin_check_fields(rc: dict[str, Any]) -> dict[str, Any]:
    """The record fields of a twin-against-RTL check (:func:`cells.rtl_check` verdict)
    other than unit, link, tier and params: one shape for ``asp replay run`` and the
    accuracy link (which looks the check up by ``tools.cell_digest``)."""
    summ = rc.get("summary") or {}
    tools = dict(rc.get("tools") or {})
    if rc.get("digest"):
        tools["cell_digest"] = str(rc["digest"])
    return {"workload": "exhaustive", "ok": bool(rc["ok"]), "tools": tools,
            "metrics": {"bit_exact": bool(rc["ok"]), "vectors": summ.get("vectors", 0),
                        "mismatches": (summ.get("mismatches", -1), "count")},
            "note": TWIN_CHECK_NOTE}


def recorded_point(c: cells.Cell) -> dict[str, Any]:
    """What every record of ``c`` carries in ``params`` (harness.md, "Cell parameters"):
    its settable parameters at their values (:attr:`cells.Cell.point`) and its fixed
    constants, the other scalar ``[params]`` entries of the sidecar (a cell generated at
    ``K = 4`` whose module does not take ``K`` still says ``K = 4``). ``W`` is left out:
    the cell scope records it as the operand width."""
    fixed = {k: v for k, v in c.params.items()
             if k not in c.tunable and k != "W" and isinstance(v, int | float | str | bool)}
    return {**fixed, **c.point}


def instances(cand: list[str | Path | cells.Cell], points: list[dict[str, Any]] | None,
              baseline: bool = True, baseline_cell: str | Path | None = None
              ) -> tuple[list[cells.Cell], dict[str, list[dict[str, Any]]]]:
    """The cells to run, each bound to every parameter point (duplicates dropped), with the
    exact baseline of each operation once; and, per baseline name, the candidate points it
    stands for (its records are written once per point, so ``vs_baseline`` pairs each)."""
    todo: list[cells.Cell] = []
    seen: set[tuple[str, str]] = set()

    def add(c: cells.Cell) -> None:
        key = (str(c.meta_path), json.dumps(c.point, sort_keys=True))
        if key not in seen:
            seen.add(key)
            todo.append(c)

    stands: dict[str, list[dict[str, Any]]] = {}
    bases: dict[str, cells.Cell] = {}
    for ref in cand:
        for pt in points or [{}]:
            c = cells.load(ref, pt)
            add(c)
            if baseline:
                b = base_of(c, baseline_cell)
                bases.setdefault(b.name, b)
                if b.name != c.name:
                    pts = stands.setdefault(b.name, [])
                    if recorded_point(c) not in pts:
                        pts.append(recorded_point(c))
    for b in bases.values():
        add(b)
    return todo, stands


def base_of(c: cells.Cell, baseline_cell: str | Path | None = None) -> cells.Cell:
    """The baseline of ``c``: ``baseline_cell`` when it has the same operation, else the
    library's exact cell of ``c``'s operation."""
    if baseline_cell is not None:
        b = cells.load(baseline_cell)
        if b.op == c.op:
            return b
    return cells.load(c.baseline)


def run(
    cell: str | Path | cells.Cell | list[str | Path | cells.Cell],
    capture: str | Path,
    *,
    build_dir: str | Path,
    study_dir: str | Path | None = None,
    records_file: str | Path | None = None,
    study: str = "replay-library",
    spec: dict[str, Any] | None = None,
    samples: int = 8,
    n: int = 256,
    m: int = 64,
    through: str = "synth",
    clk_mhz: float = 300,
    asic: bool = True,
    only: str | None = None,
    asic_corner: str | None = None,
    baseline: bool = True,
    overrides: dict[str, Any] | None = None,
    points: list[dict[str, Any]] | None = None,
    baseline_cell: str | Path | None = None,
    scopes: tuple[str, ...] = SCOPES,
) -> dict[str, Any]:
    """Evidence for ``cell`` (one or a list) and the exact baseline of each cell's
    operation, on ``capture``; a baseline shared by several cells runs once.

    ``points``: parameter sets (a study's effective ``config.PARAMS`` per ``--set`` /
    ``--grid`` point); each cell is bound to each (:meth:`cells.Cell.bind`; a cell without
    settable parameters runs once) and its records carry its parameters in ``params``.
    The baseline runs once and is recorded once per candidate point it stands for.
    ``through`` is the last step (:data:`THROUGH`): ``model``, ``sim``, ``synth`` (Vivado
    synthesis), ``impl`` (Vivado place and route), ``asic`` (+ ASAP7 pre-layout),
    ``asic-route`` (+ OpenROAD post-route). The steps are cumulative: ``asic`` also runs
    Vivado synthesis and place and route; ``asic=False`` skips both ASAP7 steps. ``only``
    (one of :data:`ONLY`) runs that one cost step alone, without the function steps and
    the other cost steps (``impl`` is one Vivado run, so it writes the synthesis records
    too): ``only="asic"`` is the ASAP7 pre-layout step and nothing else; ``through`` is
    then ignored. ``asic_corner`` is the ASAP7 corner of both ASAP7 steps (``tt``, ``ss``,
    ``ff``; default ``asic.platform.DEFAULT_CORNER``).
    ``scopes`` are the cost scopes: ``cell`` (between registers), ``datapath`` (lanes and
    reduction, no RAMs), ``core`` (everything, RAMs included). ``samples``, ``n``, ``m`` cut
    the capture to what the core's RAMs hold (first rows, features and weight rows).
    Returns ``{"cells": {label: {step: result}}, "records": [...], "ok": bool}``.
    """
    if through not in THROUGH:
        raise ValueError(f"through must be one of {THROUGH}")
    bad = [sc for sc in scopes if sc not in SCOPES]
    if bad:
        raise ValueError(f"cost scopes are {SCOPES}, not {bad}")
    if only is not None:
        if only not in ONLY:
            raise ValueError(f"only must be one of {ONLY}")
        if only.startswith("asic") and not asic:
            raise ValueError(f"only={only!r} with asic=False runs nothing")
        through = only
    depth = THROUGH.index(through)
    synth.asap7_corner(asic_corner)  # an unknown corner fails here, before any run
    build = Path(build_dir).resolve()
    build.mkdir(parents=True, exist_ok=True)
    todo, stands = instances(cell if isinstance(cell, list) else [cell], points, baseline,
                             baseline_cell)
    for c in todo:
        problems = cells.check(c)
        if problems:
            raise cells.CellError("drift check failed: " + "; ".join(problems))
    rec = Recorder(Path(study_dir).resolve() if study_dir else None,
                   Path(records_file).resolve() if records_file else None, study)
    arrays, manifest = cap.load(capture)
    workload = cap.paths(capture)[2]
    p0 = config.params(overrides)
    job = cap.cut(cap.quantize(arrays, spec), samples=samples, n=n, m=m,
                  lanes=int(p0["LANES"]), limits=golden.limits(p0))
    core_params = {"SCOPE": "core", "LANES": p0["LANES"], "ACC_W": p0["ACC_W"],
                   "N": int(job["xs"].shape[1]), "M": int(job["w"].shape[0]),
                   "SAMPLES": int(job["xs"].shape[0])}
    out: dict[str, Any] = {"cells": {}, "records": rec.rows, "job": core_params,
                           "capture": manifest.get("module")}
    np_tools = {"numpy": np.__version__}
    agree = capture_agreement(arrays) if only is None else None
    if agree is not None:
        out["capture_agreement"] = agree
        rec.add(unit="replay_core", link="function", tier="model", variant="mul_exact",
                role="baseline", params={"SCOPE": "capture"}, workload=workload,
                ok=agree["bit_exact"], tools=np_tools,
                metrics={"bit_exact": agree["bit_exact"], "vectors": agree["vectors"]},
                note="integer golden model of the exact cell over the whole capture against "
                     "the injector's output_int"
                     + (" (inputs masked to the policy's selected indices)"
                        if agree["selected_only"] else ""))

    def labels(c: cells.Cell) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Variant and role of ``c``'s records, and the cell points they are written at."""
        is_base = c.name in stands or c.name == c.baseline
        # A baseline without parameters of its own stands for every candidate point.
        own = recorded_point(c)
        pts = (stands.get(c.name) or [own]) if is_base and not c.point else [own]
        return {"variant": c.name, "role": "baseline" if is_base else "candidate"}, pts

    def add(c: cells.Cell, params: dict[str, Any], **kw: Any) -> None:
        common, pts = labels(c)
        stand_note = (f"; the baseline, recorded once per candidate point ({len(pts)})"
                      if len(pts) > 1 else "")
        for pt in pts:
            kw2 = dict(kw)
            if stand_note:
                kw2["note"] = (kw2.get("note") or "") + stand_note
            rec.add(params={**params, **pt}, **common, **kw2)

    for c in todo:
        base = base_of(c, baseline_cell)
        cell_params = {"SCOPE": "cell", "OP": c.op, "W": c.w_a}
        res: dict[str, Any] = {}
        out["cells"][c.label] = res
        if only is not None:
            continue  # one cost step alone: no function steps

        ch = cells.characterize(c)
        res["characterize"] = ch
        add(c, cell_params, unit=c.name, link="function", tier="model",
            workload="uniform-exhaustive" if ch["exhaustive"] else "uniform-sampled",
            tools=np_tools, metrics={
                "error_rate": (ch["error_rate"], "fraction"), "med": (ch["med"], "lsb"),
                "nmed": (ch["nmed"], "fraction"), "mred": (ch["mred"], "fraction"),
                "wce": (ch["wce"], "lsb"), "bias": (ch["bias"], "lsb"),
                "mag_bias": (ch["mag_bias"], "lsb"),
                "mag_bias_rel": (ch["mag_bias_rel"], "fraction"),
                "vectors": ch["vectors"]})
        if c.op == "mul":
            p_core = config.params({**(overrides or {}), "CELL": str(c.meta_path)})
            de = dot_error(c, base, job, p_core)
            res["dot_error"] = de
            n_chunks = golden.chunks(core_params["N"], int(p0["LANES"]))
            cyc = golden.job_cycles(core_params["M"], n_chunks, c.latency)
            add(c, core_params, unit="replay_core", link="function", tier="model",
                workload=workload, tools=np_tools, metrics={
                    **{k: (v, "fraction" if k != "dot_sqnr_db" else "dB")
                       for k, v in de.items() if np.isfinite(v)},
                    "cycles": cyc,
                    "cycles_per_elem": cyc / (core_params["M"] * core_params["N"])},
                note="cycles: model/replay.py::job_cycles; dot_*: against the exact cell "
                     "on the same quantized capture")
        if depth < 1:
            continue

        rc = cells.rtl_check(c, build / "cells")
        res["rtl_check"] = rc
        if rc.get("ok") is not None:
            add(c, cell_params, unit=c.name, link="function", tier="sim_rtl",
                **twin_check_fields(rc))
        if c.op == "mul":
            sc = simulate_core(c, job, build / "core", overrides)
            res["core_sim"] = sc
            if sc.get("ok") is not None:
                summ = sc.get("summary") or {}
                cycles = summ.get("cycles") or [0]
                add(c, core_params, unit="replay_core", link="function", tier="sim_rtl",
                    workload=workload, ok=bool(sc["ok"]), tools=sc.get("tools", {}),
                    metrics={"bit_exact": bool(sc["ok"]), "vectors": summ.get("vectors", 0),
                             "cycles": max(cycles),
                             "cycles_per_elem": max(cycles) / (core_params["M"] *
                                                               core_params["N"])},
                    note="cycles per job (one activation row against M weight rows)")

    if depth >= 2:
        _cost(todo, build, clk_mhz, overrides, out, core_params, add, rec, labels,
              depth=depth, asic=asic, scopes=scopes, only=only, corner=asic_corner)
    out["ok"] = all(r.get("ok", True) is not False for c in out["cells"].values()
                    for r in c.values() if isinstance(r, dict))
    return out


ROUTED_ASIC = ("area_um2", "area_logic_um2", "area_ram_flops_um2", "cells", "seq_cells",
               "wns_ps", "whs_ps", "fmax_mhz", "power_dyn_w", "power_leak_w",
               "power_total_w", "drc_violations", "hold_buffers")


def _cost(todo: list[cells.Cell], build: Path, clk_mhz: float,
          overrides: dict[str, Any] | None, out: dict[str, Any], core_params: dict[str, Any],
          add: Any, rec: Recorder, labels: Any, *, depth: int, asic: bool,
          scopes: tuple[str, ...], only: str | None = None, corner: str | None = None
          ) -> None:
    impl = depth >= THROUGH.index("impl")
    pre = asic and depth >= THROUGH.index("asic")
    route = asic and depth >= THROUGH.index("asic-route")
    fpga = True
    if only is not None:  # that step alone
        fpga, impl = only in ("synth", "impl"), only == "impl"
        pre, route = only == "asic", only == "asic-route"
    jobs: dict[tuple[str, str, str], Any] = {}

    def want(c: cells.Cell) -> tuple[str, ...]:
        return tuple(sc for sc in scopes if sc == "cell" or c.op == "mul")

    # Vivado and the ASIC flows side by side, each pool as wide as its host-wide limit
    # (agentsparse.hwtools.slots: ASP_VENDOR_JOBS / vendor_jobs, ASP_ASIC_JOBS / asic_jobs);
    # every job also takes a host-wide slot, so other commands on the host count too.
    n_jobs = sum(len(want(c)) for c in todo)
    with ThreadPoolExecutor(slots.workers("vendor", n_jobs)) as vpool, \
            ThreadPoolExecutor(slots.workers("asic", n_jobs)) as apool:
        for c in todo:
            for sc in want(c):
                if fpga:
                    jobs[(c.label, sc, "fpga")] = vpool.submit(fpga_cost, c, sc, build,
                                                               clk_mhz, overrides, impl=impl)
                if pre:
                    jobs[(c.label, sc, "asic")] = apool.submit(asic_synth_cost, c, sc, build,
                                                               clk_mhz, overrides,
                                                               corner=corner)
                if route:
                    jobs[(c.label, sc, "route")] = apool.submit(asic_route_cost, c, sc,
                                                                build, clk_mhz, overrides,
                                                                corner=corner)
    by_label = {c.label: c for c in todo}
    for (label, sc, step), fut in jobs.items():
        res = fut.result()
        out["cells"][label][f"{step}_{sc}"] = res
        if res.get("ok") is None:
            continue
        c = by_label[label]
        ok = bool(res.get("ok"))
        params = _scope_params(c, sc, core_params, res.get("params") or {})
        unit = {"cell": c.name, "datapath": "replay_datapath", "core": "replay_core"}[sc]
        where = {"cell": "; cell between input and output registers",
                 "datapath": "; lanes and reduction only (no RAMs, no control)",
                 "core": ""}[sc]
        if step == "fpga":
            stages = [("synth_fpga", "synth")] + ([("route_fpga", "impl")] if impl else [])
            for tier, key in stages:
                st = (res.get(key) or {}) if ok else {}
                dsp = (st.get("utilization") or {}).get("dsp", 0)
                # Pitfall: Vivado may move a product into DSP slices; the LUT ratio against
                # an exact cell then compares different fabrics. Say so in the record.
                dsp_note = (f"; WARNING {dsp} DSP slices in use: LUT counts are not "
                            "comparable" if dsp else "")
                met, timing = fpga_timing(st, clk_mhz, routed=key == "impl")
                rec_ok = ok and bool(st) and met  # timing missed is ok: false (results.md)
                add(c, {**params, "clk_mhz": clk_mhz}, unit=unit, link="cost", tier=tier,
                    ok=rec_ok, tools={"vivado": str(res.get("vivado_version"))},
                    metrics=_fpga_metrics(st, routed=key == "impl") if ok and st else {},
                    artifacts=[res.get("workdir", "")],
                    note=("out of context" + (", placed and routed" if key == "impl" else "")
                          + where + dsp_note + (timing if ok and st else "")
                          + ("" if ok else f"; FAILED {res.get('errors') or res.get('error')}")))
                power = _fpga_power(st) if ok and key == "impl" else {}
                if power:  # its own record, naming the activity source (results.md)
                    add(c, {**params, "clk_mhz": clk_mhz}, unit=unit, link="cost", tier=tier,
                        ok=rec_ok, tools={"vivado": str(res.get("vivado_version"))},
                        metrics=power, workload=conventions.DEFAULT_ACTIVITY,
                        artifacts=[res.get("workdir", "")],
                        note="post-route power, Vivado vectorless default activity" + where
                        + (timing if not rec_ok else ""))
        elif step == "asic":
            lib_params, lib_tools, lib_note = liberty_fields(res.get("liberty"))
            met = res.get("timing_met") is not False  # absent on a failed run
            slack = res.get("worst_slack_ps")
            add(c, {**params, "clk_mhz": clk_mhz, **lib_params}, unit=unit, link="cost",
                tier="synth_asic", estimated=True, ok=ok and met,
                tools={**{k: str(v) for k, v in (res.get("tools") or {}).items()},
                       **lib_tools},
                metrics=_asic_metrics(res) if ok else {}, artifacts=[res.get("workdir", "")],
                note="ASAP7 pre-layout, zero wire load: relative comparisons only" + where
                + ("; RAMs as flops at small sizes" if sc == "core" else "") + lib_note
                + (f"; SETUP VIOLATED at {clk_mhz:g} MHz: WNS {slack} ps"
                   if ok and not met else "")
                + ("" if ok else f"; FAILED {res.get('stage', '')} {res.get('error')}"))
        else:
            built = res.get("records") or []
            if not ok or not built:
                add(c, {**params, "clk_mhz": clk_mhz}, unit=unit, link="cost",
                    tier="route_asic", ok=False, metrics={}, tools={},
                    note=f"ASAP7 post-route FAILED: {res.get('error', 'no record')}" + where)
                continue
            common, pts = labels(c)
            for b in built:
                for pt in pts:
                    rec.add_built(b, unit=unit, params={**params, "clk_mhz": clk_mhz,
                                                         "corner": b["params"].get("corner"),
                                                         **pt}, **common,
                                  note=(b.get("note") or "") + where
                                  + (f"; the baseline, recorded once per candidate point "
                                     f"({len(pts)})" if len(pts) > 1 else ""))


def _scope_params(c: cells.Cell, scope: str, core_params: dict[str, Any],
                  p: dict[str, Any]) -> dict[str, Any]:
    """The ``params`` of a cost record of one scope (without the cell point)."""
    if scope == "cell":
        return {"SCOPE": "cell", "OP": c.op, "W": c.w_a}
    out = {"SCOPE": scope, "LANES": core_params["LANES"], "ACC_W": core_params["ACC_W"]}
    if scope == "core":
        out.update({k: p[k] for k in ("ACT_AW", "WT_AW", "RES_AW") if k in p})
    return out


def clean(build_dir: str | Path) -> None:
    """Remove a build directory made by :func:`run`."""
    shutil.rmtree(build_dir, ignore_errors=True)
